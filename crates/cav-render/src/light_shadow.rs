//! What the light volume's shadow rays need from the host (TASK-S21-11): the window of occupancy
//! bits each level's rays march through, the per-frame **ray cap** that throttles the fill, the
//! read-back of what the rays cost, and the notes (badges) that say when the cap or the range
//! changed what is shown. `docs/research/emissive-light.md` §3.3 and §8 (T5, T11).
//!
//! **The windows** ([`ShadowWindows`]). One [`BlockGrid`] a level: 256 blocks a side, toroidal,
//! the level's clipmap box (64 cells of 2 blocks) with [`RANGE`]` + 1` blocks spare on every side,
//! which is as far as a ray may go (`cav_sim::world::light::shadow`). Where the camera moves a
//! box, only the blocks that entered the window are asked of the world: the **source** (a
//! closure from a box of voxels to the solid voxels in it, the world's occupancy; a sparse
//! world costs what it holds, never what it spans) and rewritten. A block's bit is where the world
//! is modulo 256, whatever the camera did, so a cell's rays see the same world from any camera.
//!
//! **The cap** ([`RayCap`]). The rays a cell casts are not known before it is computed (a
//! penumbra costs four times a lit or dark cell), so the cap cannot be a rule of the shader without
//! making a cell's value depend on the order the cells were filled in. It is a rule of the *plan*:
//! the shader counts the rays it casts and the cells it fills (one atomic add a thread, at its
//! end); the counts come back two or three frames later through a ring of read-backs that never
//! waits ([`StatsReadback`]); the plan for a frame is then at most `cap / (the largest rays a cell
//! cost in the last few frames)` cells. A cell is always computed at the full quality of the
//! adaptive rule, so its bytes are the same whatever the cap was: the cap changes *when* a cell
//! is filled, never what it holds, and the badge says "still filling" while cells wait. Before
//! the first count arrives the estimate is the prior [`PRIOR_RAYS_PER_CELL`], which is high.
//!
//! **The time cap** ([`RayCap::set_time_cap`]). Rays are not time: on the build PC a frame of
//! 3 000 cells under a cap of 29 000 rays took from 5 to 15 ms (long rays, cache, other work on the
//! card). The fill's pass is timed with timestamps; the time of a frame is modelled as a floor (the
//! least time any frame took) plus the cells times the largest time-above-the-floor a cell of the
//! last [`TIME_HISTORY`] frames, and a frame is planned to [`TIME_MARGIN`] of the cap on that. The
//! times come back with the counts, a few frames late, so the margin is also the room for a cost
//! that grew in between (held in a model to 3 times; a cost 3.3 times dearer at once is not held).
//! A device without timestamp queries gives no time and the cap does nothing.
//!
//! **The ceiling** ([`MAX_SUBMISSION_WORK`]). Whatever the cap, no submission is planned to do
//! more work than the ceiling, counted in *work units* ([`Measured::work`]: a march step is one, a
//! ray [`WORK_PER_RAY`] for its set-up and its light, a cell [`WORK_PER_CELL`] for walking the tree),
//! with a margin ([`CEILING_MARGIN`]) on the estimate: a driver loses the device of a submission
//! that runs for about two seconds (Windows' TDR). The ceiling is set for a card ten times slower
//! than a modest one. Rays alone were not enough (a ray is anything from a few steps to 190), and
//! an estimate from nothing is not safe, so the plan **ramps**: with no count yet a frame is
//! [`PROBE_CELLS`] cells, and it never grows past [`GROWTH`] times the largest frame counted.
//! `LightVolume::update` is one submission a call; a caller fills a volume with many calls and a
//! poll between them, never one call for a whole level. The loops of the shader have hard bounds
//! (`MAX_MARCH`, `MAX_VISITS`) that a test checks.
//!
//! **The notes** ([`notes`]): `emitter light filling` while the cap, not the budget of cells, is
//! what left cells waiting; `emitter shadows clipped at the range` while rays ended at the range
//! (the light beyond it is not asked about: the one rule that keeps a cell's value a function of
//! the world).
//!
//! Frames and units: blocks and voxels are integer indices from the grid's origin; rays and
//! cells are counts.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use cav_gpu::Gpu;
use cav_sim::world::light::shadow::{BlockGrid, RANGE, WINDOW};

use crate::light_volume::{Box3, LEVELS};
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer};

/// What a cell of the light volume is expected to cost, in rays, before any is measured: three
/// colours, a cut of about 120 nodes of which a tenth are split, four rays each, and then some: measured
/// at 1 100 on a scene of 150 lamps with six walls, so the prior is twice that.
pub const PRIOR_RAYS_PER_CELL: f64 = 2048.0;

/// The hard ceiling on the work one submission may be planned to do (one frame's
/// `LightVolume::update`), in work units ([`Measured::work`]). A driver kills a submission that
/// runs for about two seconds. Taking a modest card to do 500 million units a second (a march
/// step is a memory read and some tens of instructions, and rays diverge), a card ten times
/// slower does 50 million, 100 million would reach the limit, and the ceiling is 32 million: 0.64 s
/// there at the very worst, and a plan expects a third of that ([`CEILING_MARGIN`]).
pub const MAX_SUBMISSION_WORK: u64 = 32_000_000;

/// The work units one ray is counted as, besides its steps (set-up, the face's light).
pub const WORK_PER_RAY: u64 = 32;

/// The work units one cell is counted as (walking the emitter tree, the cube's write).
pub const WORK_PER_CELL: u64 = 128;

/// The cells of a frame while no count has come back: a probe.
pub const PROBE_CELLS: u64 = 4;

/// A frame is at most this many times the cells of the largest frame counted lately.
pub const GROWTH: u64 = 2;

/// The ceiling plans against this many times the estimated work a cell costs, so that a frame of
/// cells dearer than any lately counted (a penumbra costs four times a lit or dark cell) still fits.
pub const CEILING_MARGIN: f64 = 3.0;

/// A frame is planned to take this fraction of the time cap on the cost lately measured: the rest
/// is the room for a cost that grew since (a dearer region, a burst of other work on the GPU: the
/// build PC's frames of equal cells varied 3 times in time).
pub const TIME_MARGIN: f64 = 0.3;

/// How many recent frames' times the time cap's estimate is the largest of.
pub const TIME_HISTORY: usize = 8;

/// How many recent frames' counts the cap's estimate is the largest of.
pub const HISTORY: usize = 4;

/// Frames of read-back resources: a count arrives up to two frames after it is made.
pub const SLOTS: usize = 4;

/// The solid voxels (indices from the grid's origin) in a box of voxels `lo..hi`, half-open.
pub type VoxelSource = Box<dyn Fn([i64; 3], [i64; 3]) -> Vec<[i64; 3]> + Send + Sync>;

/// Directly marks solid blocks inside `block_box` (at `block_shift` resolution) into `grid`
/// without allocating an intermediate `Vec<[i64; 3]>` voxel list.
pub type DirectVoxelSource = Box<dyn Fn(u32, Box3, &mut BlockGrid) + Send + Sync>;

/// The blocks a window holds for a level whose clipmap box is `cells` (cells of 2 blocks).
#[must_use]
pub fn window_of(cells: &Box3) -> Box3 {
    let margin = i64::from(RANGE) + 1;
    Box3 { lo: cells.lo.map(|c| 2 * c - margin), hi: cells.hi.map(|c| 2 * c + margin) }
}

/// The levels' windows of occupancy bits ([module documentation](self)).
pub struct ShadowWindows {
    grids: [BlockGrid; LEVELS],
    resident: [Option<Box3>; LEVELS],
    dirty: [bool; LEVELS],
    /// Whether the GPU occupancy buffer for `level` may contain stale non-zero bits from before
    /// `resident[level]` was reset to `None`.
    full_dirty: [bool; LEVELS],
    /// Disjoint or recently modified block boxes per level since the last [`Self::clean`].
    touched_boxes: [Vec<Box3>; LEVELS],
    /// True when `touched_boxes[level]` cannot bound all modifications (reset or unscoped edit).
    full_scan: [bool; LEVELS],
    source: Option<VoxelSource>,
    direct_source: Option<DirectVoxelSource>,
    /// Blocks asked of the source since the last [`Self::take_asked`], for a counter.
    asked: u64,
}

impl Default for ShadowWindows {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowWindows {
    /// Windows with no source: shadows are off.
    #[must_use]
    pub fn new() -> Self {
        Self::with_levels([0, 1, 2])
    }

    /// Windows for explicit coarse occupancy shifts `levels` (`2^levels[k]` voxels per block).
    #[must_use]
    pub fn with_levels(levels: [u32; LEVELS]) -> Self {
        Self {
            grids: std::array::from_fn(|k| BlockGrid::new(levels[k])),
            resident: [None; LEVELS],
            dirty: [false; LEVELS],
            full_dirty: [false; LEVELS],
            touched_boxes: Default::default(),
            full_scan: [false; LEVELS],
            source: None,
            direct_source: None,
            asked: 0,
        }
    }

    /// Changes the coarse occupancy shifts of the three windows, clearing any resident blocks.
    pub fn set_levels(&mut self, levels: [u32; LEVELS]) {
        if self.grids.iter().enumerate().all(|(k, g)| g.level() == levels[k]) {
            return;
        }
        self.resident = [None; LEVELS];
        for (k, g) in self.grids.iter_mut().enumerate() {
            *g = BlockGrid::new(levels[k]);
            g.mark_all_z_dirty();
        }
        self.dirty = [true; LEVELS];
        self.full_dirty = [true; LEVELS];
        for b in &mut self.touched_boxes {
            b.clear();
        }
        self.full_scan = [true; LEVELS];
    }

    /// Whether shadows are on (there is a source).
    #[must_use]
    pub fn on(&self) -> bool {
        self.source.is_some() || self.direct_source.is_some()
    }

    /// Sets the world the rays see (or `None`: shadows off) and forgets every window.
    pub fn set_source(&mut self, source: Option<VoxelSource>) {
        self.source = source;
        self.direct_source = None;
        self.invalidate();
    }

    /// Sets a direct [`BlockGrid`] filler for the world the rays see (or `None`: shadows off) and
    /// forgets every window, avoiding intermediate `Vec<[i64; 3]>` allocations.
    pub fn set_direct_source(&mut self, source: Option<DirectVoxelSource>) {
        self.direct_source = source;
        self.source = None;
        self.invalidate();
    }

    /// Forgets every cached occupancy window while keeping the current voxel source.
    pub fn invalidate(&mut self) {
        let on = self.on();
        self.resident = [None; LEVELS];
        for g in &mut self.grids {
            *g = BlockGrid::new(g.level());
            if on {
                g.mark_all_z_dirty();
            }
        }
        self.dirty = [on; LEVELS];
        self.full_dirty = [true; LEVELS];
        for b in &mut self.touched_boxes {
            b.clear();
        }
        self.full_scan = [on; LEVELS];
    }

    /// Synchronises `level`'s `256^3` block window directly to `want`, calling `fill` with the
    /// newly entering boxes (`want.minus(have)`) after clearing them.
    ///
    /// # Panics
    /// When `want` is wider than [`WINDOW`] along any axis.
    pub fn sync_box_with(
        &mut self,
        level: usize,
        want: Box3,
        fill: impl FnOnce(&mut BlockGrid, &[Box3]),
    ) -> bool {
        assert!(
            (0..3).all(|a| want.hi[a] - want.lo[a] <= i64::from(WINDOW)),
            "a level box of {want:?} is wider than the window"
        );
        if self.resident[level] == Some(want) {
            return false;
        }
        let (entering, fresh) = match &self.resident[level] {
            Some(have) => (want.minus(have), false),
            None => {
                self.grids[level] = BlockGrid::new(self.grids[level].level());
                (vec![want], true)
            }
        };
        let grid = &mut self.grids[level];
        if fresh {
            if self.full_dirty[level] {
                grid.mark_all_z_dirty();
                self.full_dirty[level] = false;
            }
            self.full_scan[level] = true;
            self.touched_boxes[level].clear();
        } else if !self.full_scan[level] {
            self.touched_boxes[level].extend_from_slice(&entering);
        }
        for e in &entering {
            if !fresh {
                grid.clear_box(e.lo, e.hi);
            }
            self.asked += e.cells();
        }
        fill(grid, &entering);
        self.resident[level] = Some(want);
        self.dirty[level] = true;
        true
    }

    /// Resident block box of `level`, if initialised.
    #[must_use]
    pub fn resident(&self, level: usize) -> Option<Box3> {
        self.resident[level]
    }

    /// Mutable access to `level`'s [`BlockGrid`] and marks it dirty (for incremental resident
    /// chunk/brick updates inside the current window).
    pub fn grid_mut_dirty(&mut self, level: usize) -> &mut BlockGrid {
        self.dirty[level] = true;
        self.full_scan[level] = true;
        self.touched_boxes[level].clear();
        &mut self.grids[level]
    }

    /// Mutable access to `level`'s [`BlockGrid`] scoped to `region` (in `level` block coords),
    /// enabling bounded delta-patch uploads without scanning the entire window.
    pub fn grid_mut_dirty_box(&mut self, level: usize, region: Box3) -> &mut BlockGrid {
        self.dirty[level] = true;
        if !self.full_scan[level] {
            self.touched_boxes[level].push(region);
        }
        &mut self.grids[level]
    }

    /// Modified block boxes of `level` since the last [`Self::clean`], or `None` when a full scan
    /// is required.
    #[must_use]
    pub fn touched_boxes(&self, level: usize) -> Option<&[Box3]> {
        if self.full_scan[level] { None } else { Some(&self.touched_boxes[level]) }
    }

    /// Makes `level`'s window hold the blocks its rays may meet for a clipmap box `cells`: the
    /// blocks that entered are cleared and rewritten from the source. Returns whether anything
    /// changed (then [`Self::words`] is new).
    ///
    /// # Panics
    /// When the box (with the range) is wider than the window.
    pub fn sync(&mut self, level: usize, cells: &Box3) -> bool {
        if self.source.is_none() && self.direct_source.is_none() {
            return false;
        }
        let want = window_of(cells);
        assert!(
            (0..3).all(|a| want.hi[a] - want.lo[a] <= i64::from(WINDOW)),
            "a level box of {cells:?} with the range is wider than the window"
        );
        if self.resident[level] == Some(want) {
            return false;
        }
        // A window with nothing in it starts empty: only the blocks that entered an old one are
        // cleared (they sit where blocks that left were).
        let block_shift = self.grids[level].level();
        let (entering, fresh) = match &self.resident[level] {
            Some(have) => (want.minus(have), false),
            None => {
                self.grids[level] = BlockGrid::new(block_shift);
                (vec![want], true)
            }
        };
        let grid = &mut self.grids[level];
        if fresh {
            if self.full_dirty[level] {
                grid.mark_all_z_dirty();
                self.full_dirty[level] = false;
            }
            self.full_scan[level] = true;
            self.touched_boxes[level].clear();
        } else if !self.full_scan[level] {
            self.touched_boxes[level].extend_from_slice(&entering);
        }
        for e in entering {
            if !fresh {
                grid.clear_box(e.lo, e.hi);
            }
            self.asked += e.cells();
            if let Some(direct) = &self.direct_source {
                direct(block_shift, e, grid);
            } else if let Some(source) = &self.source {
                for v in source(e.lo.map(|b| b << block_shift), e.hi.map(|b| b << block_shift)) {
                    grid.mark_voxel(v);
                }
            }
        }
        self.resident[level] = Some(want);
        self.dirty[level] = true;
        true
    }

    /// The window of `level` as the shader reads it.
    #[must_use]
    pub fn words(&self, level: usize) -> &[u32] {
        self.grids[level].words()
    }

    /// The window of `level`.
    #[must_use]
    pub fn grid(&self, level: usize) -> &BlockGrid {
        &self.grids[level]
    }

    /// Whether `level`'s words changed since the last [`Self::clean`].
    #[must_use]
    pub fn is_dirty(&self, level: usize) -> bool {
        self.dirty[level]
    }

    /// Dirty Z-slice bitmask of `level` since the last [`Self::clean`].
    #[must_use]
    pub fn dirty_z(&self, level: usize) -> [u64; 4] {
        self.grids[level].dirty_z()
    }

    /// Dirty macro-occupancy Z-slab bitmask of `level` since the last [`Self::clean`], plus the
    /// up-to-date `64^3`-bit (`8,192 u32`) macro-occupancy bitset.
    pub fn sync_macro(&mut self, level: usize) -> (&[u32], u64) {
        self.grids[level].sync_macro()
    }

    /// Marks `level`'s words uploaded.
    pub fn clean(&mut self, level: usize) {
        self.dirty[level] = false;
        self.full_scan[level] = false;
        self.touched_boxes[level].clear();
        self.grids[level].clear_dirty_z();
    }

    /// The blocks asked of the source since the last call, and zero.
    pub fn take_asked(&mut self) -> u64 {
        std::mem::take(&mut self.asked)
    }
}

/// What a frame's fill cost, as the shader counted it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Measured {
    /// Rays cast.
    pub rays: u64,
    /// Blocks the rays visited.
    pub steps: u64,
    /// Rays that ended at the range.
    pub clipped: u64,
    /// Cells filled.
    pub cells: u64,
    /// Milliseconds the fill's compute pass took on the GPU's clock (timestamps around the pass),
    /// or 0 where the device has no timestamp queries.
    pub ms: f64,
}

impl Measured {
    /// The work, in units a march step is one of ([`WORK_PER_RAY`], [`WORK_PER_CELL`]).
    #[must_use]
    pub fn work(&self) -> u64 {
        self.steps + WORK_PER_RAY * self.rays + WORK_PER_CELL * self.cells
    }
}

/// The per-frame cap on the rays of the fill, and the ceiling on the work of a submission
/// ([module documentation](self)).
#[derive(Clone, Debug)]
pub struct RayCap {
    /// Rays a frame may cast (`None`: no cap, the control).
    cap: Option<u64>,
    /// Rays a cell cost in each of the last frames counted, most recent last.
    history: Vec<f64>,
    /// Work units a cell cost in each of those frames.
    work_history: Vec<f64>,
    /// Cells of each of those frames.
    cells_history: Vec<u64>,
    /// Frames counted that had clipped rays, of the last [`HISTORY`].
    clipped_recent: Vec<bool>,
    /// The most work a submission may be planned to do ([`MAX_SUBMISSION_WORK`]).
    ceiling: u64,
    /// Whether frames start as a probe and grow by [`GROWTH`] (off only in a control).
    ramp: bool,
    /// Fallback estimate of rays per cell before any GPU readback count has arrived.
    prior_rays_per_cell: f64,
    /// The time a frame may take on the GPU, milliseconds (`None`: no time cap).
    time_cap: Option<f64>,
    /// The time and the cells of the last frames timed, most recent last.
    times: Vec<(f64, u64)>,
    /// Slowly decayed peak time-slope (ms above floor per cell) so 8 tiny cheap batches cannot
    /// completely erase an expensive batch on the 9th frame and trigger a sudden spike.
    decayed_slope_ms: f64,
    /// Slowly decayed peak ray-per-cell estimate for the same reason.
    decayed_rays_per_cell: f64,
    /// Slowly decayed peak work-per-cell estimate.
    decayed_work_per_cell: f64,
    /// The least time any frame timed took (a frame's own fixed cost: one thread's longest cell).
    floor_ms: f64,
    /// Most recent non-zero GPU pass duration (ms) observed for a non-empty air-cell batch.
    last_ms: Option<f64>,
    /// Whether the last plan was cut short by the cap or the ceiling.
    limited: bool,
}

impl RayCap {
    /// A cap of `rays` a frame (`None` for none).
    #[must_use]
    pub fn new(cap: Option<u64>) -> Self {
        Self {
            cap,
            history: Vec::new(),
            work_history: Vec::new(),
            cells_history: Vec::new(),
            clipped_recent: Vec::new(),
            ceiling: MAX_SUBMISSION_WORK,
            ramp: true,
            prior_rays_per_cell: PRIOR_RAYS_PER_CELL,
            time_cap: None,
            times: Vec::new(),
            decayed_slope_ms: 0.0,
            decayed_rays_per_cell: 0.0,
            decayed_work_per_cell: 0.0,
            floor_ms: f64::MAX,
            last_ms: None,
            limited: false,
        }
    }

    /// The time cap, milliseconds a frame on the GPU.
    #[must_use]
    pub fn time_cap(&self) -> Option<f64> {
        self.time_cap
    }

    /// Sets the time cap. The plan then keeps a frame to [`TIME_MARGIN`] of it on the cost the
    /// GPU's timestamps lately showed: the time of a frame is `floor + cells × k`, the floor the
    /// least time a frame took and `k` the largest of the last [`TIME_HISTORY`] frames' time above
    /// the floor, a cell. No time is known before the first count: the probe and the growth limit
    /// bound those frames.
    pub fn set_time_cap(&mut self, ms: Option<f64>) {
        self.time_cap = ms;
    }

    /// The milliseconds a frame of `cells` is expected to take, if any frame has been timed.
    #[must_use]
    pub fn expected_ms(&self, cells: u64) -> Option<f64> {
        self.slope().map(|k| self.floor_ms + cells as f64 * k)
    }

    /// Milliseconds a cell adds to a frame: the largest, over the last frames timed (and decayed
    /// recent peaks), of the time above the floor a cell (`None` before any frame is timed).
    fn slope(&self) -> Option<f64> {
        if self.times.is_empty() {
            return None;
        }
        let window_max = self
            .times
            .iter()
            .map(|&(ms, n)| (ms - self.floor_ms).max(0.0) / n.max(1) as f64)
            .fold(0.0, f64::max);
        Some(window_max.max(self.decayed_slope_ms))
    }

    /// The cap, rays a frame.
    #[must_use]
    pub fn cap(&self) -> Option<u64> {
        self.cap
    }

    /// Sets the cap.
    pub fn set_cap(&mut self, cap: Option<u64>) {
        self.cap = cap;
    }

    /// The rays a cell is expected to cost: the largest of the last [`HISTORY`] frames' counts
    /// (and slowly decayed peak), or the prior before any.
    #[must_use]
    pub fn rays_per_cell(&self) -> f64 {
        largest(&self.history).map_or(self.prior_rays_per_cell, |v| v.max(self.decayed_rays_per_cell))
    }

    /// The work a cell is expected to cost: the largest of the last [`HISTORY`] frames' counts
    /// (and slowly decayed peak), or the prior before any.
    #[must_use]
    pub fn work_per_cell(&self) -> f64 {
        largest(&self.work_history).map_or(self.prior_rays_per_cell * (WORK_PER_RAY + 64) as f64, |v| {
            v.max(self.decayed_work_per_cell)
        })
    }

    /// Sets the fallback rays-per-cell prior used before any GPU readback count arrives.
    pub fn set_prior_rays_per_cell(&mut self, prior: f64) {
        self.prior_rays_per_cell = if prior.is_finite() && prior >= 1.0 { prior } else { 1.0 };
    }

    /// Enables or disables the initial [`PROBE_CELLS`] ramp while preserving `cap`, `time_cap`,
    /// and the [`MAX_SUBMISSION_WORK`] ceiling.
    pub fn set_ramp(&mut self, on: bool) {
        self.ramp = on;
    }

    /// The hard ceiling on the work of a submission, work units.
    #[must_use]
    pub fn ceiling(&self) -> u64 {
        self.ceiling
    }

    /// Sets the ceiling (tests plant a small one).
    pub fn set_ceiling(&mut self, work: u64) {
        self.ceiling = work;
    }

    /// For the controls only: lifts the ceiling, the probe and the growth limit, so that a plan is
    /// the cap's alone. The application never does.
    pub fn set_guards(&mut self, on: bool) {
        self.ramp = on;
        self.ceiling = if on { MAX_SUBMISSION_WORK } else { u64::MAX };
    }

    /// The most rays a frame is planned to cast: the cap or the work ceiling's share, the lesser.
    #[must_use]
    pub fn limit(&self) -> u64 {
        let by_ceiling =
            (self.ceiling as f64 / (CEILING_MARGIN * self.work_per_cell()) * self.rays_per_cell()) as u64;
        self.cap.map_or(by_ceiling, |c| c.min(by_ceiling))
    }

    /// The cells a frame may fill: `requested`, or fewer so that the expected rays are within the
    /// cap, [`CEILING_MARGIN`] times the expected work is within the ceiling, and (until counts
    /// have come back) the frame is a probe, never more than [`GROWTH`] times the largest frame
    /// counted. At least one: the plan rounds up to its rows.
    #[must_use]
    pub fn cells_allowed(&mut self, requested: u64) -> u64 {
        let by_cap =
            self.cap.map_or(u64::MAX, |cap| (cap as f64 / self.rays_per_cell()).floor().max(1.0) as u64);
        let by_ceiling =
            (self.ceiling as f64 / (CEILING_MARGIN * self.work_per_cell())).floor().max(1.0) as u64;
        let by_ramp = if let Some(&most) = self.cells_history.iter().max() {
            if self.ramp {
                most.saturating_mul(GROWTH).max(PROBE_CELLS)
            } else if self.time_cap.is_some() {
                // Keep time-capped interactive filling from jumping instantaneously by 100x+
                // after a short streak of cheap cells while preserving high initial throughput.
                most.saturating_mul(GROWTH).max(64)
            } else {
                u64::MAX
            }
        } else if self.ramp {
            PROBE_CELLS
        } else {
            u64::MAX
        };
        let by_time = match (self.time_cap, self.slope()) {
            (Some(cap), Some(k)) if k > 0.0 => {
                ((cap * TIME_MARGIN - self.floor_ms) / k).floor().max(1.0) as u64
            }
            _ => u64::MAX,
        };
        let mut allowed = requested.min(by_cap).min(by_ceiling).min(by_ramp).min(by_time);
        // While uncalibrated on solid-only slices (`history.is_empty()`), keep probing at
        // `PROBE_CELLS` (4) instead of crawling 1 solid cell per async readback roundtrip.
        if self.ramp && self.history.is_empty() && self.ceiling > 0 && self.cap != Some(0) {
            allowed = allowed.max(requested.min(PROBE_CELLS));
        }
        self.limited = allowed < requested;
        allowed
    }

    /// Records what a past frame cost.
    ///
    /// Batches with `m.cells == 0` (including 100%-solid early-out dispatches where zero air cells
    /// were shaded) are ignored so zero-ray dispatches never poison `RayCap` estimates or lower
    /// `floor_ms`.
    pub fn observe(&mut self, m: &Measured) {
        if m.cells == 0 {
            return;
        }
        let rpc = m.rays as f64 / m.cells as f64;
        let wpc = m.work() as f64 / m.cells as f64;
        // Tiny batches (< 128 cells) are noisy and must not quickly wash out prior spike costs.
        let batch_weight = (m.cells as f64 / 512.0).clamp(0.0, 1.0);
        let decay = 0.97 - 0.09 * batch_weight;
        self.decayed_rays_per_cell = (self.decayed_rays_per_cell * decay).max(rpc);
        self.decayed_work_per_cell = (self.decayed_work_per_cell * decay).max(wpc);
        self.history.push(rpc);
        self.work_history.push(wpc);
        self.cells_history.push(m.cells);
        self.clipped_recent.push(m.clipped > 0);
        if m.ms > 0.0 {
            self.last_ms = Some(m.ms);
            if m.ms < self.floor_ms {
                self.floor_ms = m.ms;
                for &(ms, cells) in &self.times {
                    let adj = (ms - self.floor_ms).max(0.0) / cells.max(1) as f64;
                    self.decayed_slope_ms = self.decayed_slope_ms.max(adj);
                }
            }
            self.times.push((m.ms, m.cells));
            let k = (m.ms - self.floor_ms).max(0.0) / m.cells.max(1) as f64;
            self.decayed_slope_ms = (self.decayed_slope_ms * decay).max(k);
            if self.times.len() > TIME_HISTORY {
                let (old_ms, old_cells) = self.times.remove(0);
                let evicted_slope = (old_ms - self.floor_ms).max(0.0) / old_cells.max(1) as f64;
                self.decayed_slope_ms = self.decayed_slope_ms.max(evicted_slope);
            }
        }
        if self.history.len() > HISTORY {
            self.history.remove(0);
            self.work_history.remove(0);
            self.cells_history.remove(0);
            self.clipped_recent.remove(0);
        }
    }

    /// Whether the last plan was cut short by the cap or the ceiling (cells wait because of it).
    #[must_use]
    pub fn limited(&self) -> bool {
        self.limited
    }

    /// Whether rays ended at the range in any of the last frames counted.
    #[must_use]
    pub fn clipped(&self) -> bool {
        self.clipped_recent.iter().any(|&c| c)
    }

    /// Whether interactive dispatch should wait for an in-flight GPU stats readback before
    /// submitting another `cs_fill` pass.
    ///
    /// - Before the first air-cell readback lands (`history.is_empty()`), any in-flight pass
    ///   (`in_flight >= 1`) holds off further dispatches so the GPU queue never stacks blind
    ///   probe work.
    /// - If the last timed pass exceeded `time_cap`, `in_flight >= 1` waits so `RayCap` can adapt
    ///   before more work is queued.
    /// - Even when calibrated and fast, caps in-flight readbacks to `<= 2`.
    #[must_use]
    pub fn should_wait_for_readback(&self, in_flight: usize) -> bool {
        if in_flight == 0 {
            return false;
        }
        if in_flight >= 2 {
            return true;
        }
        if self.history.is_empty() {
            return true;
        }
        match (self.time_cap, self.last_ms) {
            (Some(cap_ms), Some(last_ms)) => last_ms > cap_ms,
            _ => false,
        }
    }
}

fn largest(v: &[f64]) -> Option<f64> {
    v.iter().copied().fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))))
}

/// The badges: what the cap and the range changed. `pending` is the cells still to fill.
#[must_use]
pub fn notes(cap: &RayCap, pending: u64) -> Vec<String> {
    notes_with_clip(cap, pending, false, 0.0, 0.0)
}

/// As [`notes`], also reporting the far-emitter clip rule badge (`"emitter light clipped: ..."`)
/// when the brightest emitter's cut-off radius exceeds the outer clipmap level's radius past its
/// shift cap.
#[must_use]
pub fn notes_with_clip(
    cap: &RayCap,
    pending: u64,
    far_clipped: bool,
    max_r_cut: f64,
    outer_radius: f64,
) -> Vec<String> {
    let mut out = Vec::new();
    if cap.limited() && pending > 0 {
        let rays = cap.limit();
        let time = cap.time_cap().map_or(String::new(), |ms| format!(" and about {ms} ms"));
        out.push(format!(
            "emitter light filling: {pending} cells to go, at most {rays} shadow rays{time} a frame"
        ));
    }
    if cap.clipped() {
        out.push(format!(
            "emitter shadows reach {RANGE} blocks: light from farther is not shadowed (clipped at the range)"
        ));
    }
    if far_clipped {
        out.push(format!(
            "emitter light clipped: brightest emitter reaches {max_r_cut:.1} m past the {outer_radius:.1} m outer volume"
        ));
    }
    out
}

/// The shader's counters and their read-back ring ([module documentation](self)).
pub struct StatsReadback {
    /// The counters the shader adds to: rays, steps, clipped, cells (four `u32`).
    pub counters: TrackedBuffer,
    staging: Vec<TrackedBuffer>,
    /// 0 free, 1 mapping asked, 2 mapped, 3 failed.
    signals: Vec<Arc<AtomicU8>>,
    /// The slot this frame's copy went to, if any.
    current: Option<usize>,
    next: usize,
    /// The timestamps around the fill's pass, where the device has them.
    clock: Option<PassClock>,
}

/// Two timestamps around the fill's compute pass and where they are resolved to.
struct PassClock {
    set: wgpu::QuerySet,
    resolve: TrackedBuffer,
    /// Milliseconds a tick of the queue's clock is.
    ms_per_tick: f64,
}

impl StatsReadback {
    /// The buffers (a few bytes each).
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        use wgpu::BufferUsages as U;
        let counters =
            tracked::buffer(gpu, K::Other, "light ray counters", 16, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let staging = (0..SLOTS)
            .map(|i| {
                tracked::buffer(
                    gpu,
                    K::Readback,
                    &format!("light ray read-back {i}"),
                    32,
                    U::COPY_DST | U::MAP_READ,
                )
            })
            .collect();
        let clock = gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| PassClock {
            set: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("light fill clock"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: tracked::buffer(
                gpu,
                K::Other,
                "light fill clock resolve",
                16,
                U::QUERY_RESOLVE | U::COPY_SRC,
            ),
            ms_per_tick: gpu.timestamp_quantum_ms(),
        });
        Self {
            counters,
            staging,
            signals: (0..SLOTS).map(|_| Arc::new(AtomicU8::new(0))).collect(),
            current: None,
            next: 0,
            clock,
        }
    }

    /// Whether the fill's pass is timed (the device has timestamp queries): the time cap has a
    /// clock to follow.
    #[must_use]
    pub fn timed(&self) -> bool {
        self.clock.is_some()
    }

    /// The timestamps for the fill's compute pass, if the device has them.
    #[must_use]
    pub fn pass_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.clock.as_ref().map(|c| wgpu::ComputePassTimestampWrites {
            query_set: &c.set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }

    /// Before the fill's pass: zeroes the counters. Picks a free slot for this frame's copy (none
    /// if all are still waiting: the frame is not counted).
    pub fn begin(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.counters, 0, None);
        self.current = (0..SLOTS)
            .map(|k| (self.next + k) % SLOTS)
            .find(|&i| self.signals[i].load(Ordering::Acquire) == 0);
    }

    /// After the fill's pass: copies the counters to this frame's slot.
    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(c) = &self.clock {
            encoder.resolve_query_set(&c.set, 0..2, &c.resolve, 0);
        }
        if let Some(i) = self.current {
            encoder.copy_buffer_to_buffer(&self.counters, 0, &self.staging[i], 0, 16);
            if let Some(c) = &self.clock {
                encoder.copy_buffer_to_buffer(&c.resolve, 0, &self.staging[i], 16, 16);
            }
        }
    }

    /// Right after `queue.submit`: asks for the slot's map and returns at once.
    pub fn submitted(&mut self) {
        let Some(i) = self.current.take() else { return };
        self.signals[i].store(1, Ordering::Release);
        let signal = Arc::clone(&self.signals[i]);
        self.staging[i].slice(..).map_async(wgpu::MapMode::Read, move |r| {
            signal.store(if r.is_ok() { 2 } else { 3 }, Ordering::Release);
        });
        self.next = (i + 1) % SLOTS;
    }

    /// Number of read-back slots currently awaiting GPU `map_async` completion.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.signals.iter().filter(|s| s.load(Ordering::Acquire) == 1).count()
    }

    /// The counts that have arrived, oldest slot first; never waits (a non-blocking poll).
    pub fn harvest(&mut self, gpu: &Gpu) -> Vec<Measured> {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        let mut out = Vec::new();
        for k in 0..SLOTS {
            let i = (self.next + k) % SLOTS;
            match self.signals[i].load(Ordering::Acquire) {
                2 => {
                    if let Ok(data) = self.staging[i].slice(..).get_mapped_range() {
                        let w: Vec<u32> =
                            data.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
                        let ticks = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
                        let ms = self.clock.as_ref().map_or(0.0, |c| {
                            ticks(w[6], w[7]).saturating_sub(ticks(w[4], w[5])) as f64 * c.ms_per_tick
                        });
                        out.push(Measured {
                            rays: u64::from(w[0]),
                            steps: u64::from(w[1]),
                            clipped: u64::from(w[2]),
                            cells: u64::from(w[3]),
                            ms,
                        });
                    }
                    self.staging[i].unmap();
                    self.signals[i].store(0, Ordering::Release);
                }
                3 => self.signals[i].store(0, Ordering::Release),
                _ => {}
            }
        }
        out
    }

    /// Waits for every count in flight and returns them (tests and tools only).
    ///
    /// # Errors
    /// When the device is lost.
    pub fn drain(&mut self, gpu: &Gpu) -> Result<Vec<Measured>, String> {
        gpu.wait_idle()?;
        Ok(self.harvest(gpu))
    }
}

#[cfg(test)]
#[path = "light_shadow_tests.rs"]
mod tests;
