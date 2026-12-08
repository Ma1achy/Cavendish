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
//! **The ceiling** ([`MAX_SUBMISSION_RAYS`]). Whatever the cap, no submission is planned to cast more
//! than the ceiling's rays (with a margin on the estimate): a driver loses the device of a submission
//! that runs for about two seconds. `LightVolume::update` is one submission a call; a caller fills a
//! volume with many calls and a non-blocking poll between them, never one call for a whole level.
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

/// The hard ceiling on the shadow rays one submission may be planned to cast (one frame's
/// `LightVolume::update`). A driver kills a submission that runs for about two seconds (Windows'
/// TDR: the device is lost); this is the work, in rays, one is allowed to ask of it, however the
/// cap is set (or not). A ray is some tens of block visits: a million is a few tens of
/// milliseconds on a modest card, a fortieth of the limit, which leaves room for a cell dearer than
/// the estimate ([`CEILING_MARGIN`]).
pub const MAX_SUBMISSION_RAYS: u64 = 1_000_000;

/// The ceiling plans against this many times the estimated rays a cell costs, so that a frame of
/// cells dearer than any lately counted still fits (measured: a frame's mean varied by under 1.5 times).
pub const CEILING_MARGIN: f64 = 2.0;

/// How many recent frames' counts the cap's estimate is the largest of.
pub const HISTORY: usize = 4;

/// Frames of read-back resources: a count arrives up to two frames after it is made.
pub const SLOTS: usize = 4;

/// The solid voxels (indices from the grid's origin) in a box of voxels `lo..hi`, half-open.
pub type VoxelSource = Box<dyn Fn([i64; 3], [i64; 3]) -> Vec<[i64; 3]> + Send + Sync>;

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
    source: Option<VoxelSource>,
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
        Self {
            grids: std::array::from_fn(|k| BlockGrid::new(k as u32)),
            resident: [None; LEVELS],
            dirty: [false; LEVELS],
            source: None,
            asked: 0,
        }
    }

    /// Whether shadows are on (there is a source).
    #[must_use]
    pub fn on(&self) -> bool {
        self.source.is_some()
    }

    /// Sets the world the rays see (or `None`: shadows off) and forgets every window.
    pub fn set_source(&mut self, source: Option<VoxelSource>) {
        self.source = source;
        self.resident = [None; LEVELS];
        for (k, g) in self.grids.iter_mut().enumerate() {
            *g = BlockGrid::new(k as u32);
        }
        self.dirty = [self.source.is_some(); LEVELS];
    }

    /// Makes `level`'s window hold the blocks its rays may meet for a clipmap box `cells`: the
    /// blocks that entered are cleared and rewritten from the source. Returns whether anything
    /// changed (then [`Self::words`] is new).
    ///
    /// # Panics
    /// When the box (with the range) is wider than the window.
    pub fn sync(&mut self, level: usize, cells: &Box3) -> bool {
        let Some(source) = &self.source else { return false };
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
        let (entering, fresh) = match &self.resident[level] {
            Some(have) => (want.minus(have), false),
            None => {
                self.grids[level] = BlockGrid::new(level as u32);
                (vec![want], true)
            }
        };
        let grid = &mut self.grids[level];
        for e in entering {
            if !fresh {
                grid.clear_box(e.lo, e.hi);
            }
            self.asked += e.cells();
            for v in source(e.lo.map(|b| b << level), e.hi.map(|b| b << level)) {
                grid.mark_voxel(v);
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

    /// Marks `level`'s words uploaded.
    pub fn clean(&mut self, level: usize) {
        self.dirty[level] = false;
    }

    /// The blocks asked of the source since the last call, and zero.
    pub fn take_asked(&mut self) -> u64 {
        std::mem::take(&mut self.asked)
    }
}

/// What a frame's fill cost, as the shader counted it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Measured {
    /// Rays cast.
    pub rays: u64,
    /// Blocks the rays visited.
    pub steps: u64,
    /// Rays that ended at the range.
    pub clipped: u64,
    /// Cells filled.
    pub cells: u64,
}

/// The per-frame cap on the rays of the fill ([module documentation](self)).
#[derive(Clone, Debug)]
pub struct RayCap {
    /// Rays a frame may cast (`None`: no cap, the control).
    cap: Option<u64>,
    /// Rays a cell cost in each of the last frames counted, most recent last.
    history: Vec<f64>,
    /// Frames counted that had clipped rays, of the last [`HISTORY`].
    clipped_recent: Vec<bool>,
    /// The most rays a submission may be planned to cast ([`MAX_SUBMISSION_RAYS`]).
    ceiling: u64,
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
            clipped_recent: Vec::new(),
            ceiling: MAX_SUBMISSION_RAYS,
            limited: false,
        }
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

    /// The rays a cell is expected to cost: the largest of the last [`HISTORY`] frames' counts, or
    /// the prior before any.
    #[must_use]
    pub fn rays_per_cell(&self) -> f64 {
        self.history
            .iter()
            .copied()
            .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))))
            .unwrap_or(PRIOR_RAYS_PER_CELL)
    }

    /// The hard ceiling on the rays of a submission.
    #[must_use]
    pub fn ceiling(&self) -> u64 {
        self.ceiling
    }

    /// Sets the ceiling (tests plant a small one, or `u64::MAX` as the control that has none).
    pub fn set_ceiling(&mut self, rays: u64) {
        self.ceiling = rays;
    }

    /// The rays a frame is planned to stay under: the cap or the ceiling, the lesser.
    #[must_use]
    pub fn limit(&self) -> u64 {
        self.cap.map_or(self.ceiling, |c| c.min(self.ceiling))
    }

    /// The cells a frame may fill: `requested`, or fewer so that the expected rays are within the
    /// cap, and so that [`CEILING_MARGIN`] times them are within the ceiling, which holds whatever
    /// the cap (at least one row of the plan's: the plan rounds up to its rows).
    #[must_use]
    pub fn cells_allowed(&mut self, requested: u64) -> u64 {
        let per_cell = self.rays_per_cell();
        let by_cap = self.cap.map_or(u64::MAX, |cap| (cap as f64 / per_cell).floor().max(1.0) as u64);
        let by_ceiling = (self.ceiling as f64 / (CEILING_MARGIN * per_cell)).floor().max(1.0) as u64;
        let allowed = requested.min(by_cap).min(by_ceiling);
        self.limited = allowed < requested;
        allowed
    }

    /// Records what a past frame cost.
    pub fn observe(&mut self, m: &Measured) {
        if m.cells == 0 {
            return;
        }
        self.history.push(m.rays as f64 / m.cells as f64);
        self.clipped_recent.push(m.clipped > 0);
        if self.history.len() > HISTORY {
            self.history.remove(0);
            self.clipped_recent.remove(0);
        }
    }

    /// Whether the last plan was cut short by the cap (cells wait because of it).
    #[must_use]
    pub fn limited(&self) -> bool {
        self.limited
    }

    /// Whether rays ended at the range in any of the last frames counted.
    #[must_use]
    pub fn clipped(&self) -> bool {
        self.clipped_recent.iter().any(|&c| c)
    }
}

/// The badges: what the cap and the range changed. `pending` is the cells still to fill.
#[must_use]
pub fn notes(cap: &RayCap, pending: u64) -> Vec<String> {
    let mut out = Vec::new();
    if cap.limited() && pending > 0 {
        let rays = cap.limit();
        out.push(format!("emitter light filling: {pending} cells to go, at most {rays} shadow rays a frame"));
    }
    if cap.clipped() {
        out.push(format!(
            "emitter shadows reach {RANGE} blocks: light from farther is not shadowed (clipped at the range)"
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
                    16,
                    U::COPY_DST | U::MAP_READ,
                )
            })
            .collect();
        Self {
            counters,
            staging,
            signals: (0..SLOTS).map(|_| Arc::new(AtomicU8::new(0))).collect(),
            current: None,
            next: 0,
        }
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
        if let Some(i) = self.current {
            encoder.copy_buffer_to_buffer(&self.counters, 0, &self.staging[i], 0, 16);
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
                        out.push(Measured {
                            rays: u64::from(w[0]),
                            steps: u64::from(w[1]),
                            clipped: u64::from(w[2]),
                            cells: u64::from(w[3]),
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
