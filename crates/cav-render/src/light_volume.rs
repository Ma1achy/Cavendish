//! The light volume on the GPU (TASK-S21-10, `docs/research/emissive-light.md` §5, §7, §8 T6, T6b,
//! T13): a camera-centred, **world-snapped clipmap of ambient-cube irradiance**, filled by a
//! compute pass from the emitter tree and sampled by the near meshes and the far march.
//!
//! **The volume.** Three levels, cells of 2, 4 and 8 voxels ([`cell_voxels`]); each a 3D
//! `rgba16float` texture of 64 × 64 × 64 cells with the six axis faces stacked along z (face `f`'s
//! cell `(x, y, z)` is the texel `(x, y, 64 f + z)`, `f` in `Lobe::FACES` order: +x, −x, +y, −y,
//! +z, −z), 12 MiB a level. The alpha of a texel is 1 where the cell is solid. A level holds the
//! 64³ cells around the camera, **snapped to whole cells of the world** (cell `i` covers
//! `[i, i + 1)` cells of its level from the grid's origin): nothing about a cell's place depends
//! on where the camera is, so its value is a function of the world and the cell's index alone
//! ([`cav_sim::world::light::flat`]; `T6`). Cells are stored **toroidally** (cell `i` at texel
//! `i mod 64`): a camera step into the next cell rewrites one slab of 4 096 cells and nothing else.
//!
//! **Filling** ([`Clipmap`], [`LightVolume::fill`]). The clipmap says which boxes of cells to
//! compute ([`Fill`]): the whole box of a level the first time (coarsest level first, a few layers
//! a frame under a budget) and the cells that entered the box when it moved. The compute pass
//! (`light_volume.wgsl`) makes one cell a thread: the cut of the emitter tree by the rigorous gate
//! and the leaf evaluator, in `f32`; with a world to see ([`LightVolume::set_shadows`], TASK-S21-11) each face is asked
//! by a shadow ray and each node it would use whole by the adaptive four-ray rule ([`crate::light_shadow`]).
//!
//! **Reading** (`light_fetch.wgsl`, [`Fetch`] its twin). Eight `textureLoad`s and a trilinear mix
//! in the shader (a hardware filter cannot wrap a toroid): at the surface point moved half a cell
//! along its normal, solid cells' weights taken out and renormalised (a dilated fill), and the three
//! levels blended **at fetch time** over each level's outer eighth, never stored (a stored blend
//! would make a cell's value depend on the camera). The world's shaders read it through
//! [`fetch_layout`] at bind group 1; with no volume bound a dummy ([`LightVolume::dummy_group`])
//! with `on = 0` makes the draw what it was.
//!
//! **Frames and units.** Cell indices are the grid's: metres from `LightParams::origin` over the
//! cell's side; irradiance is in the unit of the materials' `glow.radiance`, per colour channel
//! (`π` for a white diffuse surface under a hemisphere of radiance 1).
//!
//! **Limits.** Positions are `f32` from the grid's origin (a world within a few kilometres of it
//! keeps the cut's `0.1 %`); the scene's cut may stack at most [`MAX_STACK`] groups (checked);
//! with no shadows set the volume lights a point through walls; with them, a ray sees at most 63 blocks
//! of its level (`light_shadow`), and light from farther is not shadowed.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cav_gpu::Gpu;
use cav_sim::world::light::flat::{FlatLight, NODE_VECS};

use crate::light_shadow::{DirectVoxelSource, Measured, RayCap, ShadowWindows, StatsReadback, VoxelSource};
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};
use cav_sim::world::light::shadow::{MACRO_WINDOW, OCC_TOTAL_WORDS, RANGE, WINDOW, WINDOW_WORDS};

/// Levels in the clipmap.
pub const LEVELS: usize = 3;
/// Default voxel shift of the outermost clipmap level (`2 << 2 = 8` voxels per cell).
pub const DEFAULT_OUTER_SHIFT: u32 = 2;
/// Maximum voxel shift of the outermost clipmap level under the far-emitter clip rule
/// (`2 << 5 = 64` voxels per cell: 8× the default outer radius).
pub const MAX_OUTER_SHIFT: u32 = 5;
/// Cells a side of a level (a power of two: the toroid's address is a mask).
pub const SIDE: i64 = 64;
/// Faces stacked in a level's texture.
pub const FACES: u32 = 6;
/// Boxes of one level a frame's fill may carry (all of a level's go in one dispatch and one uniform slot).
pub const FILL_SLOTS: usize = 64;
/// Bytes of one level's fill uniform slot (a multiple of the 256-byte alignment of a dynamic uniform offset).
const SLOT: u64 = 2304;

/// The most cells of a frame without shadows (no rays: a cell is a walk of the emitter tree, bounded
/// by the nodes a point's cut may use).
const UNSHADOWED_CELLS: u64 = 32_768;
/// The deepest the shader's stack can hold (`light_volume.wgsl`): a scene that needs more is refused.
pub const MAX_STACK: usize = 128;
/// A level's blend starts here, in cells from its box's centre: the outer eighth of [`RAMP_END`].
pub const RAMP_START: f32 = 26.25;
/// A level's blend ends here: eight-tap footprints within it are surely inside the box.
pub const RAMP_END: f32 = 30.0;

/// The side of a level's cells in voxels: 2, 4, 8.
#[must_use]
pub const fn cell_voxels(level: usize) -> i64 {
    2 << level
}

/// The side of a level's cells, metres, for a grid of voxels `pitch` metres across.
#[must_use]
pub fn cell_metres(pitch: f64, level: usize) -> f64 {
    pitch * cell_voxels(level) as f64
}

/// The compute shader's source.
#[must_use]
pub fn compute_source() -> &'static str {
    include_str!("light_volume.wgsl")
}

/// The fetch functions' source, to be appended to a render module's (`world::render_source`).
#[must_use]
pub fn fetch_source() -> &'static str {
    include_str!("light_fetch.wgsl")
}

/// The interactive relight-fade blend compute shader's source (`TASK-S21-13`).
#[must_use]
pub fn fade_source() -> &'static str {
    include_str!("light_fade.wgsl")
}

/// Default fade window for intended interactive relight edits (`150 ms`,
/// `docs/research/emissive-light.md` §5).
pub const DEFAULT_RELIGHT_FADE_SECS: f64 = 0.150;

/// Short smooth blend window for intended interactive relight edits (`TASK-S21-13`).
///
/// While active (`alpha < 1.0`), display output blends smoothly from the pre-edit snapshot to the
/// settled post-edit irradiance over `duration_s` (`150 ms` by default). Calling [`Self::settle`]
/// (used by `complete = true` draws) or letting `duration_s` elapse restores `alpha == 1.0` for
/// exact fresh-build bit-identity.
#[derive(Clone, Debug, PartialEq)]
pub struct RelightFade {
    duration_s: f64,
    elapsed_s: f64,
    active: bool,
}

impl Default for RelightFade {
    fn default() -> Self {
        Self::new(DEFAULT_RELIGHT_FADE_SECS)
    }
}

impl RelightFade {
    /// Creates a relight fade helper with `duration_s` seconds (`<= 0` or non-finite disables fading).
    #[must_use]
    pub fn new(duration_s: f64) -> Self {
        let d = if duration_s.is_finite() && duration_s > 0.0 { duration_s } else { 0.0 };
        Self { duration_s: d, elapsed_s: d, active: false }
    }

    /// Creates a disabled relight fade (`alpha == 1.0` immediately).
    #[must_use]
    pub const fn disabled() -> Self {
        Self { duration_s: 0.0, elapsed_s: 0.0, active: false }
    }

    /// Configured fade duration in seconds.
    #[must_use]
    pub const fn duration_s(&self) -> f64 {
        self.duration_s
    }

    /// Updates the fade duration in seconds (settling immediately if `duration_s <= 0`).
    pub fn set_duration_s(&mut self, duration_s: f64) {
        self.duration_s = if duration_s.is_finite() && duration_s > 0.0 { duration_s } else { 0.0 };
        if self.duration_s == 0.0 {
            self.settle();
        }
    }

    /// Whether a fade blend is currently in progress (`alpha < 1.0`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Starts (or restarts) a fade window when `duration_s > 0.0`.
    pub fn trigger(&mut self) {
        if self.duration_s > 0.0 {
            self.elapsed_s = 0.0;
            self.active = true;
        } else {
            self.settle();
        }
    }

    /// Advances elapsed time by `dt_s` seconds, settling at `1.0` once `duration_s` completes.
    pub fn advance(&mut self, dt_s: f64) -> f32 {
        if !self.active {
            return 1.0;
        }
        if dt_s.is_finite() && dt_s > 0.0 {
            self.elapsed_s += dt_s;
        }
        if self.elapsed_s >= self.duration_s || self.duration_s <= 0.0 {
            self.settle();
        }
        self.alpha()
    }

    /// Immediately settles the fade (`alpha == 1.0`, inactive).
    pub fn settle(&mut self) {
        self.elapsed_s = self.duration_s;
        self.active = false;
    }

    /// Current smoothstep blend factor in `[0.0, 1.0]` (`1.0` when settled or disabled).
    #[must_use]
    pub fn alpha(&self) -> f32 {
        if !self.active || self.duration_s <= 0.0 {
            return 1.0;
        }
        let t = (self.elapsed_s / self.duration_s).clamp(0.0, 1.0);
        (t * t * (3.0 - 2.0 * t)) as f32
    }

    /// Blends `prev` towards `curr` using [`Self::alpha`].
    #[must_use]
    pub fn blend(&self, prev: [f32; 3], curr: [f32; 3]) -> [f32; 3] {
        let a = self.alpha();
        [0, 1, 2].map(|c| prev[c] + (curr[c] - prev[c]) * a)
    }
}

// ---- boxes of cells ----------------------------------------------------------------------------

/// A box of cells, `lo` inclusive and `hi` exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box3 {
    /// The first cell on each axis.
    pub lo: [i64; 3],
    /// One past the last.
    pub hi: [i64; 3],
}

impl Box3 {
    /// The cells inside.
    #[must_use]
    pub fn cells(&self) -> u64 {
        (0..3).map(|a| (self.hi[a] - self.lo[a]).max(0) as u64).product()
    }

    /// Whether it holds no cell.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells() == 0
    }

    /// The cells both hold, `None` when there are none.
    #[must_use]
    pub fn intersect(&self, o: &Self) -> Option<Self> {
        let b = Self {
            lo: [0, 1, 2].map(|a| self.lo[a].max(o.lo[a])),
            hi: [0, 1, 2].map(|a| self.hi[a].min(o.hi[a])),
        };
        (!b.is_empty()).then_some(b)
    }

    /// Whether `cell` is inside.
    #[must_use]
    pub fn contains(&self, cell: [i64; 3]) -> bool {
        (0..3).all(|a| self.lo[a] <= cell[a] && cell[a] < self.hi[a])
    }

    /// The cells of `self` that `o` does not hold, as at most six disjoint boxes.
    #[must_use]
    pub fn minus(&self, o: &Self) -> Vec<Self> {
        let Some(mid) = self.intersect(o) else { return vec![*self] };
        let mut out = Vec::new();
        let mut rest = *self;
        for a in 0..3 {
            if rest.lo[a] < mid.lo[a] {
                let mut part = rest;
                part.hi[a] = mid.lo[a];
                out.push(part);
                rest.lo[a] = mid.lo[a];
            }
            if rest.hi[a] > mid.hi[a] {
                let mut part = rest;
                part.lo[a] = mid.hi[a];
                out.push(part);
                rest.hi[a] = mid.hi[a];
            }
        }
        out
    }
}

/// One box of cells of one level to compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    /// The level, 0 (the finest) to 2.
    pub level: u8,
    /// The cells.
    pub cells: Box3,
}

/// Where each level's box is and which of its cells still wait to be computed. A pure state
/// machine: nothing here touches a GPU, so the scrolling is testable (T6).
#[derive(Clone, Debug)]
pub struct Clipmap {
    /// Cells a side (64; the tests use a smaller toroid).
    side: i64,
    /// The side of a finest cell, metres.
    pitch: f64,
    /// Per-level voxel shift (`2 << shifts[k]` voxels per cell): `[0, 1, 2..=MAX_OUTER_SHIFT]`.
    shifts: [u32; LEVELS],
    /// Each level's resident box and the cells in it that are not computed yet.
    levels: [Option<(Box3, Vec<Box3>)>; LEVELS],
    /// When true, fills finest-to-coarsest levels and slices closest to the box's target plane first.
    finest_first: bool,
    /// A control for the tests, never set by the application: keeps the pending cells that left a
    /// box in the list, so that [`Self::plan`] computes cells it should not.
    #[doc(hidden)]
    pub keep_left: bool,
}

impl Clipmap {
    /// A clipmap of [`SIDE`]-cell levels for a grid of voxels `pitch` metres across.
    #[must_use]
    pub fn new(pitch: f64) -> Self {
        Self::with_side(pitch, SIDE)
    }

    /// As [`Self::new`] with levels of `side` cells (a power of two; for tests).
    ///
    /// # Panics
    /// When `side` is not a power of two.
    #[must_use]
    pub fn with_side(pitch: f64, side: i64) -> Self {
        assert!(side > 0 && side & (side - 1) == 0, "the toroid's side must be a power of two");
        Self {
            side,
            pitch,
            shifts: [0, 1, DEFAULT_OUTER_SHIFT],
            levels: [None, None, None],
            finest_first: false,
            keep_left: false,
        }
    }

    /// Voxel shift per level (`2 << shifts[k]` voxels per cell).
    #[must_use]
    pub const fn shifts(&self) -> [u32; LEVELS] {
        self.shifts
    }

    /// Voxel shift of the outermost clipmap level (`level == 2`).
    #[must_use]
    pub const fn outer_shift(&self) -> u32 {
        self.shifts[LEVELS - 1]
    }

    /// Side of `level`'s cells in voxels (`2 << shifts[level]`).
    #[must_use]
    pub const fn cell_voxels(&self, level: usize) -> i64 {
        2i64 << self.shifts[level]
    }

    /// Raises or restores the outermost level's voxel shift (`DEFAULT_OUTER_SHIFT..=MAX_OUTER_SHIFT`
    /// normally), resetting that level's resident box when changed so it fills freshly.
    ///
    /// # Panics
    /// When `shift` is outside [`DEFAULT_OUTER_SHIFT`]..=[`MAX_OUTER_SHIFT`].
    pub fn set_outer_shift(&mut self, shift: u32) {
        assert!(
            (DEFAULT_OUTER_SHIFT..=MAX_OUTER_SHIFT).contains(&shift),
            "outer shift {shift} out of bounds"
        );
        if self.shifts[LEVELS - 1] != shift {
            self.shifts[LEVELS - 1] = shift;
            self.levels[LEVELS - 1] = None;
        }
    }

    /// Configures whether [`Self::plan`] fills finest-to-coarsest levels and slices nearest the
    /// target's `z` plane first (used by interactive `AutoLightVolume` so the view around the
    /// camera target lights immediately).
    pub fn set_finest_first(&mut self, on: bool) {
        self.finest_first = on;
    }

    /// The box a level holds when the camera is at `eye` (metres from the grid's origin): the cells
    /// around the one the camera is in, whole cells of the world.
    #[must_use]
    pub fn box_at(&self, level: usize, eye: [f64; 3]) -> Box3 {
        let cell = self.pitch * self.cell_voxels(level) as f64;
        let lo = eye.map(|e| (e / cell).floor() as i64 - self.side / 2);
        Box3 { lo, hi: lo.map(|v| v + self.side) }
    }

    /// The resident box of `level`, if it has one.
    #[must_use]
    pub fn resident(&self, level: usize) -> Option<Box3> {
        self.levels[level].as_ref().map(|(b, _)| *b)
    }

    /// The cells of `level`'s box still to be computed.
    #[must_use]
    pub fn pending(&self, level: usize) -> u64 {
        self.levels[level].as_ref().map_or(0, |(_, p)| p.iter().map(Box3::cells).sum())
    }

    /// Forgets every cell's value: the whole of every box is to be computed again (the scene
    /// changed). The boxes stay.
    pub fn invalidate(&mut self) {
        for (b, pending) in self.levels.iter_mut().flatten() {
            *pending = vec![*b];
        }
    }

    /// Marks cells inside `region` in `level`'s resident box pending again without discarding the
    /// rest of the clipmap. Pending boxes remain disjoint.
    pub fn invalidate_box(&mut self, level: usize, region: Box3) {
        let Some((have, pending)) = &mut self.levels[level] else { return };
        let Some(inv) = region.intersect(have) else { return };
        if inv == *have {
            *pending = vec![*have];
            return;
        }
        if pending.is_empty() {
            pending.push(inv);
            return;
        }
        let mut to_add = vec![inv];
        for existing in pending.iter() {
            let mut next_add = Vec::with_capacity(to_add.len());
            for a in to_add {
                next_add.extend(a.minus(existing));
            }
            to_add = next_add;
            if to_add.is_empty() {
                return;
            }
        }
        pending.extend(to_add);
        if pending.len() > 64 {
            let mut merged = pending[0];
            for b in &pending[1..] {
                for a in 0..3 {
                    merged.lo[a] = merged.lo[a].min(b.lo[a]);
                    merged.hi[a] = merged.hi[a].max(b.hi[a]);
                }
            }
            *pending = vec![merged];
        }
    }

    /// Marks clipmap cells across all levels intersecting `voxel_boxes` (`[lo, hi)` finest-voxel
    /// bounds) pending again using each level's current voxel shift (`2 << shifts[k]`).
    pub fn invalidate_voxel_boxes(&mut self, voxel_boxes: &[([i64; 3], [i64; 3])]) {
        for &(vlo, vhi) in voxel_boxes {
            if (0..3).any(|a| vhi[a] <= vlo[a]) {
                continue;
            }
            for k in 0..LEVELS {
                let cell_vox = self.cell_voxels(k);
                let clo = vlo.map(|v| v.div_euclid(cell_vox));
                let chi = vhi.map(|v| v.saturating_sub(1).div_euclid(cell_vox).saturating_add(1));
                self.invalidate_box(k, Box3 { lo: clo, hi: chi });
            }
        }
    }

    /// Moves every level's box to follow `eye`, and returns up to `budget` cells of work (at least
    /// four cells when anything is pending), coarsest level first, at most [`FILL_SLOTS`] boxes.
    /// The cells that entered a box are pending; those that left are dropped from the list; cells
    /// still in the box keep their value (their texel is the same one).
    pub fn plan(&mut self, eye: [f64; 3], budget: u64) -> Vec<Fill> {
        let keep_left = self.keep_left;
        for level in 0..LEVELS {
            let want = self.box_at(level, eye);
            match &mut self.levels[level] {
                slot @ None => *slot = Some((want, vec![want])),
                Some((have, pending)) if *have != want => {
                    let mut next: Vec<Box3> = if keep_left {
                        pending.clone()
                    } else {
                        pending.iter().filter_map(|p| p.intersect(&want)).collect()
                    };
                    next.extend(want.minus(have));
                    *have = want;
                    *pending = next;
                }
                Some(_) => {}
            }
        }
        let mut out = Vec::new();
        let mut left = budget;
        let finest_first = self.finest_first;
        for step in 0..LEVELS {
            let level = if finest_first { step } else { LEVELS - 1 - step };
            let Some((have, pending)) = &mut self.levels[level] else { continue };
            let center_z = have.lo[2] + self.side / 2;
            while !pending.is_empty() {
                let b = if finest_first {
                    let best_idx = pending
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, box3)| {
                            if box3.lo[2] <= center_z && center_z < box3.hi[2] {
                                0
                            } else if center_z < box3.lo[2] {
                                box3.lo[2] - center_z
                            } else {
                                center_z - (box3.hi[2] - 1)
                            }
                        })
                        .map_or(0, |(idx, _)| idx);
                    pending.swap_remove(best_idx)
                } else {
                    pending.pop().expect("non-empty pending")
                };
                if out.len() >= FILL_SLOTS || (left == 0 && !out.is_empty()) {
                    pending.push(b);
                    break;
                }
                let (dx, dy, dz) = (b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]);
                let layer = (dx * dy).max(1) as u64;
                let mut now = b;
                if left >= layer {
                    // Whole layers.
                    let layers = ((left / layer) as i64).min(dz);
                    if finest_first && layers < dz {
                        let z0 = (center_z - layers / 2).clamp(b.lo[2], b.hi[2] - layers);
                        let z1 = z0 + layers;
                        now.lo[2] = z0;
                        now.hi[2] = z1;
                        if z0 > b.lo[2] {
                            let mut below = b;
                            below.hi[2] = z0;
                            pending.push(below);
                        }
                        if z1 < b.hi[2] {
                            let mut above = b;
                            above.lo[2] = z1;
                            pending.push(above);
                        }
                    } else {
                        now.hi[2] = b.lo[2] + layers;
                        if layers < dz {
                            let mut rest = b;
                            rest.lo[2] = now.hi[2];
                            pending.push(rest);
                        }
                    }
                } else {
                    // Less than a layer left of the budget (a ray cap can make it so): whole rows
                    // of one z-slice, or under a row a run of cells of its first row.
                    let z_slice = if finest_first { center_z.clamp(b.lo[2], b.hi[2] - 1) } else { b.lo[2] };
                    now.lo[2] = z_slice;
                    now.hi[2] = z_slice + 1;
                    let mut rows_left = None;
                    if left >= dx.max(1) as u64 {
                        let rows = ((left / dx.max(1) as u64) as i64).min(dy);
                        now.hi[1] = b.lo[1] + rows;
                        if rows < dy {
                            let mut rest = b;
                            rest.lo[2] = z_slice;
                            rest.hi[2] = z_slice + 1;
                            rest.lo[1] = now.hi[1];
                            rows_left = Some(rest);
                        }
                    } else {
                        let run = (left.max(1) as i64).min(dx);
                        now.hi[1] = b.lo[1] + 1;
                        now.hi[0] = b.lo[0] + run;
                        if run < dx {
                            let mut rest = b;
                            rest.lo[2] = z_slice;
                            rest.hi[2] = z_slice + 1;
                            rest.hi[1] = b.lo[1] + 1;
                            rest.lo[0] = now.hi[0];
                            pending.push(rest);
                        }
                        if dy > 1 {
                            let mut rest = b;
                            rest.lo[2] = z_slice;
                            rest.hi[2] = z_slice + 1;
                            rest.lo[1] = b.lo[1] + 1;
                            rows_left = Some(rest);
                        }
                    }
                    if let Some(rest) = rows_left {
                        pending.push(rest);
                    }
                    if z_slice > b.lo[2] {
                        let mut below = b;
                        below.hi[2] = z_slice;
                        pending.push(below);
                    }
                    if z_slice + 1 < b.hi[2] {
                        let mut above = b;
                        above.lo[2] = z_slice + 1;
                        pending.push(above);
                    }
                }
                left = left.saturating_sub(now.cells());
                out.push(Fill { level: level as u8, cells: now });
            }
        }
        out
    }
}

/// The toroidal texel of `cell` in a level of `side` cells, as `(x, y, z)` of one face's slab.
#[must_use]
pub fn texel_of(cell: [i64; 3], side: i64) -> [u32; 3] {
    cell.map(|c| (c & (side - 1)) as u32)
}

/// Coalesces strictly overlapping `Box3` regions so redundant multi-LOD chunk/brick updates
/// covering the same shadow-window blocks are cleared and filled once.
fn coalesce_overlapping_boxes(mut boxes: Vec<Box3>) -> Vec<Box3> {
    if boxes.len() <= 1 {
        return boxes;
    }
    let mut changed = true;
    while changed && boxes.len() > 1 {
        changed = false;
        let mut i = 0;
        while i < boxes.len() {
            let mut j = i + 1;
            while j < boxes.len() {
                let a = boxes[i];
                let b = boxes[j];
                let overlaps = (0..3).all(|axis| a.lo[axis] < b.hi[axis] && b.lo[axis] < a.hi[axis]);
                if overlaps {
                    boxes[i] = Box3 {
                        lo: [0, 1, 2].map(|axis| a.lo[axis].min(b.lo[axis])),
                        hi: [0, 1, 2].map(|axis| a.hi[axis].max(b.hi[axis])),
                    };
                    boxes.swap_remove(j);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }
    boxes
}

/// Updates resident `ShadowWindows` for `voxel_boxes` using per-level `shifts` and a direct
/// `BlockGrid` filler `(block_shift, block_box, grid)`, optionally coalescing overlapping
/// block boxes per level.
fn update_shadow_windows_boxes_impl(
    windows: &mut ShadowWindows,
    shifts: [u32; LEVELS],
    voxel_boxes: &[([i64; 3], [i64; 3])],
    coalesce: bool,
    mut fill_block_box: impl FnMut(u32, Box3, &mut cav_sim::world::light::shadow::BlockGrid),
) {
    let mut level_boxes = Vec::with_capacity(voxel_boxes.len().min(64));
    for (k, &block_shift) in shifts.iter().enumerate() {
        let Some(win_box) = windows.resident(k) else { continue };
        level_boxes.clear();
        for &(vlo, vhi) in voxel_boxes {
            if vhi[0] <= vlo[0] || vhi[1] <= vlo[1] || vhi[2] <= vlo[2] {
                continue;
            }
            let blo = vlo.map(|c| c >> block_shift);
            let bhi = vhi.map(|c| (c.saturating_sub(1) >> block_shift).saturating_add(1));
            if let Some(b) = (Box3 { lo: blo, hi: bhi }).intersect(&win_box) {
                level_boxes.push(b);
            }
        }
        if level_boxes.is_empty() {
            continue;
        }
        if coalesce {
            level_boxes = coalesce_overlapping_boxes(std::mem::take(&mut level_boxes));
        }
        let grid = windows.grid(k);
        let _ = grid;
        for &b in &level_boxes {
            let grid = windows.grid_mut_dirty_box(k, b);
            grid.clear_box(b.lo, b.hi);
            fill_block_box(block_shift, b, grid);
        }
    }
}

/// Updates all resident `ShadowWindows` for `voxel_boxes` using per-level `shifts` and a direct
/// `BlockGrid` filler `(block_shift, block_box, grid)`, coalescing overlapping block boxes.
pub(crate) fn update_shadow_windows_boxes_direct(
    windows: &mut ShadowWindows,
    shifts: [u32; LEVELS],
    voxel_boxes: &[([i64; 3], [i64; 3])],
    fill_block_box: impl FnMut(u32, Box3, &mut cav_sim::world::light::shadow::BlockGrid),
) {
    update_shadow_windows_boxes_impl(windows, shifts, voxel_boxes, true, fill_block_box);
}

// ---- the fetch's twin --------------------------------------------------------------------------

/// What the fetch needs of the frame: where the view's target is in each level's cells and which
/// box each level holds (`light_fetch.wgsl`'s `LightFetch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fetch {
    /// Whether the light is read at all.
    pub on: bool,
    /// For a control: switch level at the blend's start instead of blending (T6b's hard switch).
    pub hard_switch: bool,
    /// Each level's box's first cell.
    pub lo: [[i64; 3]; LEVELS],
    /// The target in each level's cells: the whole part ...
    pub base: [[i64; 3]; LEVELS],
    /// ... the fraction ...
    pub frac: [[f32; 3]; LEVELS],
    /// ... and the level's cell side, metres.
    pub cell: [f32; LEVELS],
}

impl Fetch {
    /// The frame for a view whose target is at `target` (metres from the grid's origin) with each
    /// level holding the box `boxes`, on a grid of voxels `pitch` metres across.
    #[must_use]
    pub fn new(pitch: f64, target: [f64; 3], boxes: [Box3; LEVELS]) -> Self {
        Self::new_with_shifts(pitch, target, boxes, [0, 1, DEFAULT_OUTER_SHIFT])
    }

    /// As [`Self::new`], with explicit per-level voxel shifts (`2 << shifts[k]` voxels per cell).
    #[must_use]
    pub fn new_with_shifts(
        pitch: f64,
        target: [f64; 3],
        boxes: [Box3; LEVELS],
        shifts: [u32; LEVELS],
    ) -> Self {
        let mut out = Self {
            on: true,
            hard_switch: false,
            lo: boxes.map(|b| b.lo),
            base: [[0; 3]; LEVELS],
            frac: [[0.0; 3]; LEVELS],
            cell: [0.0; LEVELS],
        };
        for k in 0..LEVELS {
            let cell = pitch * (2i64 << shifts[k]) as f64;
            for a in 0..3 {
                let c = target[a] / cell;
                let whole = c.floor();
                out.base[k][a] = whole as i64;
                out.frac[k][a] = (c - whole) as f32;
            }
            out.cell[k] = cell as f32;
        }
        out
    }

    /// One level's irradiance of `face` at `pos` (metres from the target): the trilinear mix of
    /// eight cells, `texel(level, cell, face)` giving a cell's `[r, g, b, solid]` (the stored
    /// texel); solid cells' weights taken out and the rest renormalised.
    #[must_use]
    pub fn level(
        &self,
        level: usize,
        pos: [f32; 3],
        face: usize,
        texel: &dyn Fn(usize, [i64; 3], usize) -> [f32; 4],
    ) -> [f32; 3] {
        let cell = self.cell[level];
        let at: [f32; 3] = std::array::from_fn(|a| self.frac[level][a] + pos[a] / cell - 0.5);
        let f = at.map(f32::floor);
        let t: [f32; 3] = std::array::from_fn(|a| at[a] - f[a]);
        let c0: [i64; 3] = std::array::from_fn(|a| self.base[level][a] + f[a] as i64);
        let (mut masked, mut plain, mut kept) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
        for i in 0..8usize {
            let o = [(i & 1) as i64, ((i >> 1) & 1) as i64, ((i >> 2) & 1) as i64];
            let w = (0..3).map(|a| if o[a] == 1 { t[a] } else { 1.0 - t[a] }).product::<f32>();
            let v = texel(level, [c0[0] + o[0], c0[1] + o[1], c0[2] + o[2]], face);
            for c in 0..3 {
                plain[c] += w * v[c];
            }
            if v[3] < 0.5 {
                for c in 0..3 {
                    masked[c] += w * v[c];
                }
                kept += w;
            }
        }
        if kept > 1.0e-4 { masked.map(|m| m / kept) } else { plain }
    }

    /// The irradiance on a surface at `pos` facing `normal` (an axis normal) whose lobe face is
    /// `face`: the levels read at the point moved half a cell along the normal, blended over
    /// each level's outer eighth.
    #[must_use]
    pub fn irradiance(
        &self,
        pos: [f32; 3],
        normal: [f32; 3],
        face: usize,
        texel: &dyn Fn(usize, [i64; 3], usize) -> [f32; 4],
    ) -> [f32; 3] {
        let mut result = [0.0f32; 3];
        let mut share = 1.0f32;
        for k in 0..LEVELS {
            let cell = self.cell[k];
            let p: [f32; 3] = std::array::from_fn(|a| pos[a] + normal[a] * (0.5 * cell));
            let q = (0..3)
                .map(|a| {
                    let centre = self.lo[k][a] + 32;
                    ((self.base[k][a] - centre) as f32 + self.frac[k][a] + p[a] / cell).abs()
                })
                .fold(0.0f32, f32::max);
            let t = if self.hard_switch {
                if q >= RAMP_START { 1.0 } else { 0.0 }
            } else {
                ((q - RAMP_START) / (RAMP_END - RAMP_START)).clamp(0.0, 1.0)
            };
            let mine = share * (1.0 - t);
            if mine > 0.0 {
                let v = self.level(k, p, face, texel);
                for c in 0..3 {
                    result[c] += mine * v[c];
                }
            }
            share *= t;
            if share <= 0.0 {
                break;
            }
        }
        result
    }
}

/// `LightFetch` as the shader's uniform holds it.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct FetchUniform {
    pub(crate) on: [u32; 4],
    pub(crate) lo: [[i32; 4]; LEVELS],
    pub(crate) base: [[i32; 4]; LEVELS],
    pub(crate) frac: [[f32; 4]; LEVELS],
}

impl From<&Fetch> for FetchUniform {
    fn from(f: &Fetch) -> Self {
        let c = |v: [i64; 3]| [v[0] as i32, v[1] as i32, v[2] as i32, 0];
        Self {
            on: [u32::from(f.on), u32::from(f.hard_switch), 0, 0],
            lo: f.lo.map(c),
            base: f.base.map(c),
            frac: std::array::from_fn(|k| [f.frac[k][0], f.frac[k][1], f.frac[k][2], f.cell[k]]),
        }
    }
}

/// One box of a level's fill (`light_volume.wgsl`'s `FillBox`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FillBoxUniform {
    lo: [i32; 4],
    /// The box's size in cells; the fourth is the first workgroup of the dispatch that is in it.
    size: [u32; 4],
}

/// One level's fill (`light_volume.wgsl`'s `Fill`): every box of that level in a frame, filled
/// by one dispatch. One to a [`SLOT`], the slot of the level.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FillUniform {
    /// The level, how many boxes, how many workgroups in all, and the level's voxel shift.
    head: [u32; 4],
    scene: [f32; 4],
    shift: [f32; 4],
    caps: [u32; 4],
    roots: [[u32; 4]; 3],
    shadow: [u32; 4],
    /// Previous camera eye `(x, y, z, valid)` for the `fault == 4` camera-history control.
    history_eye: [f32; 4],
    boxes: [FillBoxUniform; FILL_SLOTS],
}

/// Workgroups in a row of a fill's dispatch (`WG_ROW` in the shader).
const WG_ROW: u32 = 4096;

/// Cells a workgroup of the fill shader fills.
const WG_CELLS: u64 = 64;

// ---- the GPU's side ----------------------------------------------------------------------------

/// The layout of bind group 1 of the world's render pipelines: the fetch's uniform and the three
/// levels (`light_fetch.wgsl`).
#[must_use]
pub fn fetch_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    // Fragment for the world's draws; compute so that a test shader can read it (`gpu_light`).
    let stages = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    let texture = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("light fetch"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: stages,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture(1),
            texture(2),
            texture(3),
        ],
    })
}

fn level_texture(gpu: &Gpu, label: &str, side: u32) -> TrackedTexture {
    level_texture_with_usage(
        gpu,
        label,
        side,
        wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    )
}

fn level_texture_with_usage(gpu: &Gpu, label: &str, side: u32, usage: wgpu::TextureUsages) -> TrackedTexture {
    tracked::texture(
        gpu,
        K::Other,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: side * FACES },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage,
            view_formats: &[],
        },
    )
}

/// The scene's numbers the compute pass is told.
#[derive(Clone, Copy, Debug)]
struct SceneNumbers {
    pitch: f32,
    epsilon: f32,
    max_nodes: u32,
    roots: [[u32; 2]; 3],
    has_unloaded: bool,
}

/// Why a scene cannot be given to the volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LightError {
    /// The cut may stack more groups than the shader's stack holds.
    TooDeep(usize),
}

impl std::fmt::Display for LightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooDeep(n) => {
                write!(f, "the emitter tree needs a stack of {n}, the shader has {MAX_STACK}")
            }
        }
    }
}

impl std::error::Error for LightError {}

/// The stack the depth-first cut of `flat` needs at most.
#[must_use]
pub fn stack_depth(flat: &FlatLight) -> usize {
    fn below(flat: &FlatLight, g: usize) -> usize {
        let w = |word: usize| flat.nodes[g * NODE_VECS + word / 4][word % 4];
        let (total, first, kids, flags) = (w(33) as usize, w(39) as usize, w(43) as usize, w(53));
        if (flags & 1) != 0 || ((flags & 2) == 0 && total <= 4) || kids == 0 {
            return 1;
        }
        let deepest = (first..first + kids).map(|k| below(flat, k)).max().unwrap_or(0);
        kids - 1 + deepest
    }
    (0..3)
        .map(|c| {
            let [first, count] = flat.roots[c];
            // The shader (`cut` / `cut_root`) pushes one root at a time onto `stack`, so stack
            // usage is bounded by the deepest single root subtree regardless of `count`.
            (first..first + count).map(|g| below(flat, g as usize)).max().unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

pub(crate) const OCC_PATCH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> patches: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> occ: array<u32>;
@group(0) @binding(2) var<uniform> range: vec4<u32>;

@compute @workgroup_size(64)
fn cs_patch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= range.y {
        return;
    }
    let p = patches[range.x + i];
    occ[p.x] = p.y;
}
"#;

const MAX_OCC_PATCH_PAIRS: usize = 65_536;
const OCC_PATCH_UNIFORM_STRIDE: u64 = 256;

/// Shared compute pipelines and bind group layouts for [`LightVolume`] so scene switches reuse
/// compiled `light_volume.wgsl` and `light_fade.wgsl` pipelines without shader recompilation.
#[derive(Clone)]
pub struct LightVolumePipelines {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    fetch_layout: wgpu::BindGroupLayout,
    fade_pipeline: wgpu::ComputePipeline,
    fade_layout: wgpu::BindGroupLayout,
    occ_patch_pipeline: wgpu::ComputePipeline,
    occ_patch_layout: wgpu::BindGroupLayout,
}

impl LightVolumePipelines {
    /// Compiles the `light_volume` and `light_fade` compute pipelines and bind group layouts.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light volume"),
            source: wgpu::ShaderSource::Wgsl(compute_source().into()),
        });
        let buffer_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: binding == 0, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light volume"),
            entries: &[
                buffer_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light volume"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light volume"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("cs_fill"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let fetch_layout = fetch_layout(device);
        let fade_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light fade"),
            source: wgpu::ShaderSource::Wgsl(fade_source().into()),
        });
        let fade_tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let fade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light fade"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                fade_tex_entry(1),
                fade_tex_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let fade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light fade"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light fade"),
                bind_group_layouts: &[Some(&fade_layout)],
                immediate_size: 0,
            })),
            module: &fade_module,
            entry_point: Some("cs_fade"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let occ_patch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light occ patch"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let occ_patch_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light occ patch"),
            source: wgpu::ShaderSource::Wgsl(OCC_PATCH_WGSL.into()),
        });
        let occ_patch_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light occ patch"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light occ patch"),
                bind_group_layouts: &[Some(&occ_patch_layout)],
                immediate_size: 0,
            })),
            module: &occ_patch_module,
            entry_point: Some("cs_patch"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            layout,
            fetch_layout,
            fade_pipeline,
            fade_layout,
            occ_patch_pipeline,
            occ_patch_layout,
        }
    }
}

/// The light volume's GPU resources and the clipmap that drives them ([module documentation](self)).
pub struct LightVolume {
    pipelines: Arc<LightVolumePipelines>,
    textures: [TrackedTexture; LEVELS],
    views: [wgpu::TextureView; LEVELS],
    uniforms: TrackedBuffer,
    fetch_uniform: TrackedBuffer,
    solid: [TrackedBuffer; LEVELS],
    solid_bits: [Vec<u32>; LEVELS],
    /// The windows of occupancy bits the shadow rays march through, and their GPU buffers.
    occ: [TrackedBuffer; LEVELS],
    occ_uploaded: Option<[Vec<u32>; LEVELS]>,
    occ_patch_count_buf: Option<TrackedBuffer>,
    occ_patch_buf: Option<TrackedBuffer>,
    occ_patch_cap_pairs: usize,
    occ_patch_groups: Option<[wgpu::BindGroup; LEVELS]>,
    pending_occ_patches: Vec<u32>,
    windows: ShadowWindows,
    cap: RayCap,
    stats: StatsReadback,
    /// Windows uploaded so far (2 MiB each; a level's box moved or it was first filled).
    uploads: u64,
    /// Rays and cells counted so far, for tests and the counters.
    totals: Measured,
    nodes: TrackedBuffer,
    faces: TrackedBuffer,
    groups: [wgpu::BindGroup; LEVELS],
    fetch_group: wgpu::BindGroup,
    scene: Option<SceneNumbers>,
    clipmap: Clipmap,
    /// For the controls: 0 none, 1 a wrong cosine on +x, 2 a per-frame dither.
    fault: u32,
    /// For the control of an unsnapped volume: metres added to every cell's point.
    shift: [f32; 3],
    frame: u32,
    /// Rays a lobe in the adaptive rule: 4, the reference's (1 is a control).
    strata: u32,
    /// When true, partially-lit usable nodes use `lit / asked` weighting instead of splitting
    /// into child subtrees (keeps shadows and soft penumbra while avoiding leaf-ray explosion
    /// on large multi-building towns).
    fast_partial_vis: bool,
    /// When true, [`Self::update`] / [`Self::update_lazy`] apply interactive in-flight stats
    /// backpressure so Chrome's GPU queue cannot stack multiple blind or over-budget `cs_fill`
    /// dispatches (default `false` so headless/sync callers never stall).
    interactive_backpressure: bool,
    /// True when the most recent [`Self::update`] / [`Self::update_lazy`] skipped planning
    /// because [`Self::should_wait_for_readback`] returned `true`.
    last_update_waited: bool,
    /// Analytic near-field emitter cores extracted from the active [`FlatLight`] scene (`TASK-S21-23`).
    haze_cores: Vec<crate::haze::HazeCore>,
    /// Upper cap on the outermost level's voxel shift (default [`MAX_OUTER_SHIFT`]).
    max_outer_shift: u32,
    /// Largest cut-off radius (metres) seen in the active scene (`FlatLight::max_cut_off_radius`).
    max_r_cut: f64,
    /// Whether the brightest emitter's `r_cut` exceeds the outer level's radius at `max_outer_shift`.
    clipped_far: bool,
    /// Previous camera eye for the `fault == 4` camera-history cut control (never used when `fault == 0`).
    history_eye: Option<[f32; 3]>,
    /// Short interactive relight fade state (`TASK-S21-13`).
    relight_fade: RelightFade,
    fade_uniform: TrackedBuffer,
    fade_prev: Option<[TrackedTexture; LEVELS]>,
    fade_prev_views: Option<[wgpu::TextureView; LEVELS]>,
    fade_display: Option<[TrackedTexture; LEVELS]>,
    fade_display_views: Option<[wgpu::TextureView; LEVELS]>,
    fade_groups: Option<[wgpu::BindGroup; LEVELS]>,
    fetch_uses_fade: bool,
}

impl LightVolume {
    /// The volume for a grid of voxels `pitch` metres across: the textures, the pipeline and an
    /// empty scene (every cell reads as dark until [`Self::set_scene`] and [`Self::fill`]).
    #[must_use]
    pub fn new(gpu: &Gpu, pitch: f64) -> Self {
        Self::new_with_pipelines(gpu, pitch, Arc::new(LightVolumePipelines::new(gpu)))
    }

    /// As [`Self::new`], reusing precompiled [`LightVolumePipelines`] across scene loads.
    #[must_use]
    pub fn new_with_pipelines(gpu: &Gpu, pitch: f64, pipelines: Arc<LightVolumePipelines>) -> Self {
        let textures = std::array::from_fn(|k| level_texture(gpu, &format!("light level {k}"), SIDE as u32));
        let views =
            std::array::from_fn(|k| textures[k].raw().create_view(&wgpu::TextureViewDescriptor::default()));
        use wgpu::BufferUsages as U;
        let uniforms =
            tracked::buffer(gpu, K::Globals, "light fills", SLOT * LEVELS as u64, U::UNIFORM | U::COPY_DST);
        let fetch_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "light fetch",
            size_of::<FetchUniform>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let words = (SIDE * SIDE * SIDE / 32) as usize;
        let solid = std::array::from_fn(|k| {
            tracked::buffer(
                gpu,
                K::Globals,
                &format!("light solid {k}"),
                words as u64 * 4,
                U::STORAGE | U::COPY_DST,
            )
        });
        let empty = |label: &str| tracked::buffer(gpu, K::Other, label, 64, U::STORAGE | U::COPY_DST);
        let (nodes, faces) = (empty("light nodes"), empty("light faces"));
        let occ = std::array::from_fn(|k| {
            tracked::buffer(
                gpu,
                K::Other,
                &format!("light occupancy {k}"),
                OCC_TOTAL_WORDS as u64 * 4,
                U::STORAGE | U::COPY_DST,
            )
        });
        let stats = StatsReadback::new(gpu);
        let groups = Self::groups(
            gpu,
            &pipelines.layout,
            &uniforms,
            &nodes,
            &faces,
            &solid,
            &occ,
            &stats.counters,
            &views,
        );
        let fetch_group = Self::fetch_group_of(gpu, &pipelines.fetch_layout, &fetch_uniform, &views);
        let fade_uniform = tracked::buffer_init(
            gpu,
            K::Globals,
            "light fade uniform",
            bytemuck::bytes_of(&[1.0f32, 0.0, 0.0, 0.0]),
            U::UNIFORM | U::COPY_DST,
        );
        Self {
            pipelines,
            textures,
            views,
            uniforms,
            fetch_uniform,
            solid,
            solid_bits: std::array::from_fn(|_| vec![0; words]),
            occ,
            occ_uploaded: None,
            occ_patch_count_buf: None,
            occ_patch_buf: None,
            occ_patch_cap_pairs: 0,
            occ_patch_groups: None,
            pending_occ_patches: Vec::new(),
            windows: ShadowWindows::new(),
            cap: RayCap::new(None),
            stats,
            totals: Measured::default(),
            uploads: 0,
            nodes,
            faces,
            groups,
            fetch_group,
            scene: None,
            clipmap: Clipmap::new(pitch),
            fault: 0,
            shift: [0.0; 3],
            frame: 0,
            strata: 4,
            fast_partial_vis: false,
            interactive_backpressure: false,
            last_update_waited: false,
            haze_cores: Vec::new(),
            max_outer_shift: MAX_OUTER_SHIFT,
            max_r_cut: 0.0,
            clipped_far: false,
            history_eye: None,
            relight_fade: RelightFade::default(),
            fade_uniform,
            fade_prev: None,
            fade_prev_views: None,
            fade_display: None,
            fade_display_views: None,
            fade_groups: None,
            fetch_uses_fade: false,
        }
    }

    #[allow(clippy::too_many_arguments)] // one buffer or view for each binding of the layout
    fn groups(
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        uniforms: &TrackedBuffer,
        nodes: &TrackedBuffer,
        faces: &TrackedBuffer,
        solid: &[TrackedBuffer; LEVELS],
        occ: &[TrackedBuffer; LEVELS],
        counters: &TrackedBuffer,
        views: &[wgpu::TextureView; LEVELS],
    ) -> [wgpu::BindGroup; LEVELS] {
        std::array::from_fn(|k| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light volume"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniforms,
                            offset: 0,
                            size: wgpu::BufferSize::new(size_of::<FillUniform>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: nodes.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: faces.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: solid[k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: occ[k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: counters.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&views[k]),
                    },
                ],
            })
        })
    }

    pub(crate) fn fetch_group_of(
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        uniform: &TrackedBuffer,
        views: &[wgpu::TextureView; LEVELS],
    ) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light fetch"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
            ],
        })
    }

    /// A bind group 1 for a world draw with no light: three 1-cell textures and `on = 0`, so that
    /// the world's shaders read nothing and the picture is what it was without the volume.
    #[must_use]
    pub fn dummy_group(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        let views: [wgpu::TextureView; LEVELS] = std::array::from_fn(|k| {
            let t = tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some(&format!("light dummy {k}")),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            );
            t.raw().create_view(&wgpu::TextureViewDescriptor::default())
        });
        let uniform = tracked::buffer_init(
            gpu,
            K::Globals,
            "light fetch off",
            bytemuck::bytes_of(&FetchUniform::zeroed()),
            wgpu::BufferUsages::UNIFORM,
        );
        Self::fetch_group_of(gpu, layout, &uniform, &views)
    }

    /// The bind group the world's render pipelines read at group 1 ([`fetch_layout`]).
    #[must_use]
    pub fn fetch_group(&self) -> &wgpu::BindGroup {
        &self.fetch_group
    }

    /// The layout [`Self::fetch_group`] has.
    #[must_use]
    pub fn fetch_layout(&self) -> &wgpu::BindGroupLayout {
        &self.pipelines.fetch_layout
    }

    /// Makes each level's box `side` cells across instead of [`SIDE`] (a power of two, at most
    /// [`SIDE`]; the textures stay as they are and a cell keeps its texel): a smaller box is
    /// filled in a smaller number of frames, so a test of a property of a cell (not of the
    /// whole 786 432-cell volume) costs seconds. Call before the first [`Self::update`]; every
    /// level's cells are then pending again.
    ///
    /// # Panics
    /// When `side` is not a power of two in `4..=`[`SIDE`].
    pub fn set_extent(&mut self, side: i64) {
        assert!((4..=SIDE).contains(&side), "an extent of {side} cells");
        let outer_shift = self.clipmap.outer_shift();
        self.clipmap = Clipmap::with_side(self.clipmap.pitch, side);
        self.clipmap.set_outer_shift(outer_shift);
    }

    /// The clipmap, for tests and tools.
    #[must_use]
    pub fn clipmap(&self) -> &Clipmap {
        &self.clipmap
    }

    /// Sets the cap on how far the outer clipmap level's voxel shift may be raised (clamped to
    /// [`DEFAULT_OUTER_SHIFT`]..=[`MAX_OUTER_SHIFT`]).
    pub fn set_max_outer_shift(&mut self, cap: u32) {
        self.max_outer_shift = cap.clamp(DEFAULT_OUTER_SHIFT, MAX_OUTER_SHIFT);
    }

    /// The outermost clipmap level's active voxel shift (`DEFAULT_OUTER_SHIFT..=max_outer_shift`).
    #[must_use]
    pub const fn outer_shift(&self) -> u32 {
        self.clipmap.outer_shift()
    }

    /// The outer clipmap level's effective blend radius (`RAMP_END` outer cells, metres).
    #[must_use]
    pub fn outer_radius(&self) -> f64 {
        f64::from(RAMP_END) * self.clipmap.pitch * self.clipmap.cell_voxels(LEVELS - 1) as f64
    }

    /// Whether the brightest emitter's cut-off radius extends beyond the capped outer level radius.
    #[must_use]
    pub const fn is_far_clipped(&self) -> bool {
        self.clipped_far
    }

    /// Side of `level`'s cells in voxels (`2 << shifts[level]`).
    #[must_use]
    pub const fn cell_voxels(&self, level: usize) -> i64 {
        self.clipmap.cell_voxels(level)
    }

    /// Sets the previous camera eye (metres from grid origin) used only when `fault == 4`
    /// (the camera-history cut control).
    pub fn set_history_eye(&mut self, eye: Option<[f32; 3]>) {
        self.history_eye = eye;
    }

    /// Plants a fault for a control arm (T6, T13): 1 a wrong cosine on +x, 2 a per-frame dither.
    pub fn set_fault(&mut self, fault: u32) {
        self.fault = fault;
    }

    /// For the control of an unsnapped volume: every cell's point is moved by `shift` metres.
    pub fn set_shift(&mut self, shift: [f32; 3]) {
        self.shift = shift;
    }

    fn upload_flat_scene(&mut self, gpu: &Gpu, flat: &FlatLight) -> Result<u32, LightError> {
        let depth = stack_depth(flat);
        if depth > MAX_STACK {
            return Err(LightError::TooDeep(depth));
        }
        use wgpu::BufferUsages as U;
        let rows = |v: &[[u32; 4]]| -> Vec<u8> {
            let mut bytes = bytemuck::cast_slice(v).to_vec();
            bytes.resize(bytes.len().max(64), 0);
            bytes
        };
        self.nodes =
            tracked::buffer_init(gpu, K::Other, "light nodes", &rows(&flat.nodes), U::STORAGE | U::COPY_DST);
        self.faces =
            tracked::buffer_init(gpu, K::Other, "light faces", &rows(&flat.faces), U::STORAGE | U::COPY_DST);
        self.groups = Self::groups(
            gpu,
            &self.pipelines.layout,
            &self.uniforms,
            &self.nodes,
            &self.faces,
            &self.solid,
            &self.occ,
            &self.stats.counters,
            &self.views,
        );
        self.fault = flat.fault;
        let has_unloaded =
            (0..flat.nodes.len() / NODE_VECS).any(|g| flat.nodes[g * NODE_VECS + 53 / 4][53 % 4] != 0);
        self.scene = Some(SceneNumbers {
            pitch: flat.pitch as f32,
            epsilon: flat.epsilon,
            max_nodes: flat.max_nodes,
            roots: flat.roots,
            has_unloaded,
        });
        let max_r_cut = flat.max_cut_off_radius();
        self.max_r_cut = max_r_cut;
        let cap_shift = self.max_outer_shift.max(DEFAULT_OUTER_SHIFT);
        let radius_for = |shift: u32| f64::from(RAMP_END) * self.clipmap.pitch * (2u64 << shift) as f64;
        let chosen_shift =
            (DEFAULT_OUTER_SHIFT..=cap_shift).find(|&s| radius_for(s) >= max_r_cut).unwrap_or(cap_shift);
        self.clipped_far = max_r_cut > radius_for(chosen_shift);
        self.haze_cores = crate::haze::extract_cores_from_flat(flat);
        Ok(chosen_shift)
    }

    /// Gives the volume a scene: uploads its tree and asks for every cell to be computed again.
    ///
    /// # Errors
    /// [`LightError::TooDeep`] when the cut could stack more groups than the shader's stack.
    pub fn set_scene(&mut self, gpu: &Gpu, flat: &FlatLight) -> Result<(), LightError> {
        let chosen_shift = self.upload_flat_scene(gpu, flat)?;
        self.settle_fade(gpu);
        self.clipmap.set_outer_shift(chosen_shift);
        self.windows.set_levels([0, 1, chosen_shift]);
        self.clipmap.invalidate();
        Ok(())
    }

    /// Incrementally updates the uploaded flat scene and marks only `dirty_voxel_boxes` pending
    /// across clipmap levels (keeping unaffected cells warm unless `outer_shift` changed).
    ///
    /// # Errors
    /// [`LightError::TooDeep`] when the cut could stack more groups than the shader's stack.
    pub fn update_scene_incremental(
        &mut self,
        gpu: &Gpu,
        flat: &FlatLight,
        dirty_voxel_boxes: &[([i64; 3], [i64; 3])],
    ) -> Result<(), LightError> {
        let chosen_shift = self.upload_flat_scene(gpu, flat)?;
        let prev_shift = self.clipmap.outer_shift();
        if chosen_shift != prev_shift {
            self.clipmap.set_outer_shift(chosen_shift);
            self.windows.set_levels([0, 1, chosen_shift]);
            for &(vlo, vhi) in dirty_voxel_boxes {
                if (0..3).any(|a| vhi[a] <= vlo[a]) {
                    continue;
                }
                for k in 0..LEVELS - 1 {
                    let cell_vox = self.clipmap.cell_voxels(k);
                    let clo = vlo.map(|v| v.div_euclid(cell_vox));
                    let chi = vhi.map(|v| v.saturating_sub(1).div_euclid(cell_vox).saturating_add(1));
                    self.clipmap.invalidate_box(k, Box3 { lo: clo, hi: chi });
                }
            }
        } else {
            self.clipmap.invalidate_voxel_boxes(dirty_voxel_boxes);
        }
        Ok(())
    }

    /// Analytic near-field emitter cores extracted from the current light scene (`TASK-S21-23`).
    #[must_use]
    pub fn haze_cores(&self) -> &[crate::haze::HazeCore] {
        &self.haze_cores
    }

    /// Base voxel side length in metres of this light volume's clipmap.
    #[must_use]
    pub const fn pitch(&self) -> f64 {
        self.clipmap.pitch
    }

    /// Gives the volume the world its shadow rays see, or `None` to switch the shadows off (the
    /// light then passes through everything, as before S21-11). `source(lo, hi)` lists the solid
    /// voxels in the half-open box of voxels `lo..hi` (indices from the grid's origin). Every cell
    /// is computed again.
    pub fn set_shadows(&mut self, source: Option<VoxelSource>) {
        self.windows.set_source(source);
        self.clipmap.invalidate();
    }

    /// Gives the volume a direct [`BlockGrid`] shadow filler (avoiding `Vec<[i64; 3]>` voxel
    /// allocations during initial fills and camera scrolling) and recomputes every cell.
    pub fn set_shadows_direct(&mut self, source: Option<DirectVoxelSource>) {
        self.windows.set_direct_source(source);
        self.clipmap.invalidate();
    }

    /// Forgets every cached shadow occupancy window (keeping the source) and invalidates all
    /// clipmap cells so they are recomputed against updated occupancy.
    pub fn invalidate_shadows(&mut self) {
        self.windows.invalidate();
        self.clipmap.invalidate();
    }

    fn update_shadow_windows_boxes(
        &mut self,
        voxel_boxes: &[([i64; 3], [i64; 3])],
        collect: &impl Fn([i64; 3], [i64; 3]) -> Vec<[i64; 3]>,
    ) {
        let shifts = self.clipmap.shifts();
        update_shadow_windows_boxes_impl(
            &mut self.windows,
            shifts,
            voxel_boxes,
            false,
            |block_shift, b, grid| {
                let r_vlo = b.lo.map(|x| x << block_shift);
                let r_vhi = b.hi.map(|x| x << block_shift);
                for v in collect(r_vlo, r_vhi) {
                    grid.mark_voxel(v);
                }
            },
        );
    }

    /// Marks all clipmap cells pending while leaving cached shadow windows intact.
    pub fn invalidate_all(&mut self) {
        self.clipmap.invalidate();
    }

    /// Marks only clipmap cells intersecting `light_voxel_boxes` (`[lo, hi)` finest voxels) pending.
    pub fn invalidate_light_boxes(&mut self, light_voxel_boxes: &[([i64; 3], [i64; 3])]) {
        self.clipmap.invalidate_voxel_boxes(light_voxel_boxes);
    }

    /// Incrementally updates resident shadow occupancy windows for `occ_voxel_boxes` while marking
    /// only clipmap cells inside `light_voxel_boxes` (`r_cut`-bounded emitter dirty boxes) pending.
    pub fn invalidate_occupancy_with_light_boxes(
        &mut self,
        occ_voxel_boxes: &[([i64; 3], [i64; 3])],
        light_voxel_boxes: &[([i64; 3], [i64; 3])],
        collect: impl Fn([i64; 3], [i64; 3]) -> Vec<[i64; 3]>,
    ) {
        if !occ_voxel_boxes.is_empty() {
            self.update_shadow_windows_boxes(occ_voxel_boxes, &collect);
        }
        if !light_voxel_boxes.is_empty() {
            self.clipmap.invalidate_voxel_boxes(light_voxel_boxes);
        }
    }

    /// Direct block-grid variant of [`Self::invalidate_occupancy_with_light_boxes`] that avoids
    /// materialising intermediate `Vec<[i64; 3]>` voxel lists during streaming arrivals.
    pub(crate) fn invalidate_occupancy_with_block_filler(
        &mut self,
        occ_voxel_boxes: &[([i64; 3], [i64; 3])],
        light_voxel_boxes: &[([i64; 3], [i64; 3])],
        fill: impl FnMut(u32, Box3, &mut cav_sim::world::light::shadow::BlockGrid),
    ) {
        if !occ_voxel_boxes.is_empty() {
            let shifts = self.clipmap.shifts();
            update_shadow_windows_boxes_direct(&mut self.windows, shifts, occ_voxel_boxes, fill);
        }
        if !light_voxel_boxes.is_empty() {
            self.clipmap.invalidate_voxel_boxes(light_voxel_boxes);
        }
    }

    /// Incrementally updates only the resident shadow windows and clipmap cells within shadow
    /// range of `voxel_boxes` (`[lo, hi)` finest-voxel bounds), leaving distant levels/windows warm.
    pub fn invalidate_boxes(
        &mut self,
        voxel_boxes: &[([i64; 3], [i64; 3])],
        collect: impl Fn([i64; 3], [i64; 3]) -> Vec<[i64; 3]>,
    ) {
        if voxel_boxes.is_empty() {
            return;
        }
        self.update_shadow_windows_boxes(voxel_boxes, &collect);
        let margin = i64::from(RANGE);
        for k in 0..LEVELS {
            let block_shift = self.clipmap.shifts()[k];
            let Some(clip_box) = self.clipmap.resident(k) else { continue };
            for &(vlo, vhi) in voxel_boxes {
                if vhi[0] <= vlo[0] || vhi[1] <= vlo[1] || vhi[2] <= vlo[2] {
                    continue;
                }
                let blo = vlo.map(|c| c >> block_shift);
                let bhi = vhi.map(|c| (c.saturating_sub(1) >> block_shift).saturating_add(1));
                let b_cell_lo = blo.map(|x| (x - margin - 2).div_euclid(2));
                let b_cell_hi = bhi.map(|x| (x + margin + 1).div_euclid(2) + 1);
                let region = Box3 { lo: b_cell_lo, hi: b_cell_hi };
                if clip_box.intersect(&region).is_some() {
                    self.clipmap.invalidate_box(k, region);
                }
            }
        }
    }

    /// Whether shadow rays are cast.
    #[must_use]
    pub fn shadows_on(&self) -> bool {
        self.windows.on()
    }

    /// Enables or disables fast partial-visibility weighting for partially-shadowed usable nodes.
    pub fn set_fast_partial_vis(&mut self, on: bool) {
        self.fast_partial_vis = on;
    }

    /// Enables or disables interactive in-flight read-back backpressure on
    /// [`Self::update`] / [`Self::update_lazy`].
    pub fn set_interactive_backpressure(&mut self, on: bool) {
        self.interactive_backpressure = on;
    }

    /// Whether interactive in-flight read-back backpressure is enabled.
    #[must_use]
    pub const fn interactive_backpressure(&self) -> bool {
        self.interactive_backpressure
    }

    /// Number of stats read-back slots currently awaiting GPU `map_async` completion.
    #[must_use]
    pub fn stats_in_flight(&self) -> usize {
        self.stats.in_flight()
    }

    /// Whether interactive dispatch should skip encoding another `cs_fill` pass this frame to
    /// wait for an in-flight GPU stats read-back to land.
    #[must_use]
    pub fn should_wait_for_readback(&self) -> bool {
        self.interactive_backpressure
            && self.windows.on()
            && self.cap.should_wait_for_readback(self.stats.in_flight())
    }

    /// Whether the most recent [`Self::update`] / [`Self::update_lazy`] skipped planning to wait
    /// for an in-flight GPU stats read-back.
    #[must_use]
    pub const fn last_update_waited(&self) -> bool {
        self.last_update_waited
    }

    /// Configures whether [`Self::update`] fills finest-to-coarsest levels and slices nearest the
    /// target's `z` plane first.
    pub fn set_finest_first(&mut self, on: bool) {
        self.clipmap.set_finest_first(on);
    }

    /// Enables or disables the initial `PROBE_CELLS` ramp while keeping ray/time/ceiling caps.
    pub fn set_ramp(&mut self, on: bool) {
        self.cap.set_ramp(on);
    }

    /// Sets the fallback rays-per-cell prior used before any GPU readback count arrives.
    pub fn set_prior_rays_per_cell(&mut self, prior: f64) {
        self.cap.set_prior_rays_per_cell(prior);
    }

    /// Sets the cap on the shadow rays a frame's fill may cast (`None`: no cap, the control of
    /// T11). See [`crate::light_shadow`].
    pub fn set_ray_cap(&mut self, cap: Option<u64>) {
        self.cap.set_cap(cap);
    }

    /// The cap, rays a frame.
    #[must_use]
    pub fn ray_cap(&self) -> Option<u64> {
        self.cap.cap()
    }

    /// Sets the hard ceiling on the work one `update` may be planned to do, work units
    /// ([`crate::light_shadow::MAX_SUBMISSION_WORK`] by default).
    pub fn set_ceiling(&mut self, work: u64) {
        self.cap.set_ceiling(work);
    }

    /// For the controls only: `false` lifts the ceiling, the probe frame and the growth limit
    /// ([`crate::light_shadow::RayCap::set_guards`]); the application never does.
    pub fn set_guards(&mut self, on: bool) {
        self.cap.set_guards(on);
    }

    /// Sets the time cap: the most milliseconds the fill's pass of a frame may take on the GPU
    /// (`None`: none). The plan follows the pass's own timestamps, which come back with the ray
    /// counts, a few frames late ([`crate::light_shadow::RayCap::set_time_cap`]); a device
    /// without timestamp queries ([`Self::timed`]) gives the plan no time, so the cap does nothing.
    pub fn set_time_cap(&mut self, ms: Option<f64>) {
        self.cap.set_time_cap(ms);
    }

    /// How many occupancy windows have been uploaded (`2 MiB` fine + `32 KiB` macro per level:
    /// a level's box moved, or it was first filled), for tests and tools that look for what a slow
    /// frame did besides the fill.
    #[must_use]
    pub fn window_uploads(&self) -> u64 {
        self.uploads
    }

    /// Whether the fill's pass is timed on the GPU, so that a time cap has a clock.
    #[must_use]
    pub fn timed(&self) -> bool {
        self.stats.timed()
    }

    /// The learned cost of a cell, rays (the prior before any count).
    #[must_use]
    pub fn rays_per_cell(&self) -> f64 {
        self.cap.rays_per_cell()
    }

    /// For the controls: rays a lobe in the adaptive rule (4 is the reference's; 1 is one ray a
    /// lobe, which the penumbra criterion refuses).
    pub fn set_strata(&mut self, strata: u32) {
        self.strata = strata.max(1);
    }

    /// The badges for the application to show: what the cap, the range, or the far-emitter clip
    /// rule changed ([`crate::light_shadow::notes_with_clip`]).
    #[must_use]
    pub fn notes(&self) -> Vec<String> {
        let pending = (0..LEVELS).map(|k| self.clipmap.pending(k)).sum();
        crate::light_shadow::notes_with_clip(
            &self.cap,
            pending,
            self.clipped_far,
            self.max_r_cut,
            self.outer_radius(),
        )
    }

    /// The rays, steps, clipped rays and cells the shader has counted so far (the counts that
    /// have come back).
    #[must_use]
    pub fn totals(&self) -> Measured {
        self.totals
    }

    /// Takes in the counts that have come back from the GPU, never waiting.
    fn harvest(&mut self, gpu: &Gpu) {
        for m in self.stats.harvest(gpu) {
            self.cap.observe(&m);
            self.totals.rays += m.rays;
            self.totals.steps += m.steps;
            self.totals.clipped += m.clipped;
            self.totals.cells += m.cells;
            self.totals.ms += m.ms;
            cav_prof::count!(work, "light.gpu_rays", m.rays);
            cav_prof::count!(work, "light.gpu_rays_clipped", m.clipped);
        }
    }

    /// Call right after the encoder given to [`Self::update`] or [`Self::fill`] is submitted: asks
    /// for the frame's ray counts (they arrive two or three frames later and never block).
    pub fn submitted(&mut self) {
        self.stats.submitted();
    }

    /// Waits for every count in flight and takes it in (tests and tools only).
    ///
    /// # Errors
    /// When the device is lost.
    pub fn drain_stats(&mut self, gpu: &Gpu) -> Result<(), String> {
        for m in self.stats.drain(gpu)? {
            self.cap.observe(&m);
            self.totals.rays += m.rays;
            self.totals.steps += m.steps;
            self.totals.clipped += m.clipped;
            self.totals.cells += m.cells;
            self.totals.ms += m.ms;
        }
        Ok(())
    }

    /// Moves the clipmap to follow `eye` (metres from the grid's origin) and computes up to
    /// `budget` cells of what is pending (fewer if the ray cap says so), recording the work into
    /// `encoder`. `solid(level, cell)` says whether the cell's centre is inside matter (its
    /// texel's alpha). Call [`Self::submitted`] after the encoder is submitted. Returns the fills
    /// made.
    /// Plans fills for `eye` under `budget` and records the compute pass into `encoder` if any
    /// fills are pending. Returns the planned fills (empty when up to date).
    pub fn update(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        eye: [f64; 3],
        budget: u64,
        solid: &dyn Fn(usize, [i64; 3]) -> bool,
    ) -> Vec<Fill> {
        self.harvest(gpu);
        if self.should_wait_for_readback() {
            self.last_update_waited = true;
            return Vec::new();
        }
        self.last_update_waited = false;
        let allowed =
            if self.windows.on() { self.cap.cells_allowed(budget) } else { budget.min(UNSHADOWED_CELLS) };
        let fills = self.clipmap.plan(eye, allowed);
        self.fill(gpu, encoder, &fills, solid);
        self.history_eye = Some(eye.map(|v| v as f32));
        fills
    }

    /// Like [`Self::update`], but allocates and submits a `wgpu::CommandEncoder` only when
    /// `clipmap.plan` produces non-empty fills, skipping encoder churn on steady idle frames.
    pub fn update_lazy(
        &mut self,
        gpu: &Gpu,
        eye: [f64; 3],
        budget: u64,
        solid: &dyn Fn(usize, [i64; 3]) -> bool,
    ) -> Vec<Fill> {
        self.harvest(gpu);
        if self.should_wait_for_readback() {
            self.last_update_waited = true;
            return Vec::new();
        }
        self.last_update_waited = false;
        let allowed =
            if self.windows.on() { self.cap.cells_allowed(budget) } else { budget.min(UNSHADOWED_CELLS) };
        let fills = self.clipmap.plan(eye, allowed);
        if !fills.is_empty() {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("auto light volume frame"),
            });
            self.fill(gpu, &mut encoder, &fills, solid);
            gpu.queue.submit([encoder.finish()]);
            self.submitted();
        }
        self.history_eye = Some(eye.map(|v| v as f32));
        fills
    }

    /// Records the compute pass for `fills` (at most [`FILL_SLOTS`]); a scene must have been set.
    pub fn fill(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        fills: &[Fill],
        solid: &dyn Fn(usize, [i64; 3]) -> bool,
    ) {
        let Some(scene) = self.scene else { return };
        if fills.is_empty() {
            return;
        }
        assert!(fills.len() <= FILL_SLOTS, "more fills than a frame has slots");
        let mut touched = [false; LEVELS];
        let mut solid_min = [usize::MAX; LEVELS];
        let mut solid_max = [0usize; LEVELS];
        for fill in fills {
            let k = usize::from(fill.level);
            for z in fill.cells.lo[2]..fill.cells.hi[2] {
                for y in fill.cells.lo[1]..fill.cells.hi[1] {
                    for x in fill.cells.lo[0]..fill.cells.hi[0] {
                        let t = texel_of([x, y, z], SIDE);
                        let bit = (t[0] + 64 * (t[1] + 64 * t[2])) as usize;
                        let w_idx = bit / 32;
                        let old = self.solid_bits[k][w_idx];
                        let mask = 1u32 << (bit % 32);
                        let new = if solid(k, [x, y, z]) { old | mask } else { old & !mask };
                        if new != old {
                            self.solid_bits[k][w_idx] = new;
                            solid_min[k] = solid_min[k].min(w_idx);
                            solid_max[k] = solid_max[k].max(w_idx);
                        }
                    }
                }
            }
            touched[k] = true;
        }
        for (k, &t) in touched.iter().enumerate() {
            if t && solid_min[k] <= solid_max[k] {
                let slice = &self.solid_bits[k][solid_min[k]..=solid_max[k]];
                tracked::write_buffer(
                    gpu,
                    &self.solid[k],
                    solid_min[k] as u64 * 4,
                    bytemuck::cast_slice(slice),
                );
            }
        }
        // The shadow windows hold the blocks the level's rays may meet: the level's box (or, for
        // fills made without a plan, the box the fills lie in).
        let shadows = self.windows.on();
        if shadows {
            const Z_SLICE_WORDS: usize = (WINDOW as usize) * (WINDOW as usize / 32);
            const Z_SLICE_BYTES: u64 = (Z_SLICE_WORDS * size_of::<u32>()) as u64;
            const WORDS_PER_ROW: usize = WINDOW as usize / 32;
            const MACRO_Z_SLICE_WORDS: usize = (MACRO_WINDOW as usize) * (MACRO_WINDOW as usize / 32);
            const MACRO_Z_SLICE_BYTES: u64 = (MACRO_Z_SLICE_WORDS * size_of::<u32>()) as u64;
            const MACRO_BYTE_BASE: u64 = (WINDOW_WORDS * size_of::<u32>()) as u64;
            let occ_uploaded =
                self.occ_uploaded.get_or_insert_with(|| std::array::from_fn(|_| vec![0u32; OCC_TOTAL_WORDS]));
            self.pending_occ_patches.clear();
            let mut level_patch_ranges = [(0u32, 0u32); LEVELS];
            for (k, &t) in touched.iter().enumerate().filter(|(_, t)| **t) {
                debug_assert!(t);
                let cells = self.clipmap.resident(k).unwrap_or_else(|| {
                    fills
                        .iter()
                        .filter(|f| usize::from(f.level) == k)
                        .map(|f| f.cells)
                        .reduce(|a, b| Box3 {
                            lo: [0, 1, 2].map(|d| a.lo[d].min(b.lo[d])),
                            hi: [0, 1, 2].map(|d| a.hi[d].max(b.hi[d])),
                        })
                        .expect("touched implies at least one fill at level k")
                });
                self.windows.sync(k, &cells);
                if self.windows.is_dirty(k) {
                    let dirty_z = self.windows.dirty_z(k);
                    let (_, dirty_mz) = self.windows.sync_macro(k);
                    let macro_words = self.windows.grid(k).macro_words();
                    let words = self.windows.words(k);
                    let uploaded_occ = &mut occ_uploaded[k];
                    if dirty_z == [u64::MAX; 4] {
                        tracked::write_buffer(gpu, &self.occ[k], 0, bytemuck::cast_slice(words));
                        uploaded_occ[..WINDOW_WORDS].copy_from_slice(words);
                        tracked::write_buffer(
                            gpu,
                            &self.occ[k],
                            MACRO_BYTE_BASE,
                            bytemuck::cast_slice(macro_words),
                        );
                        uploaded_occ[WINDOW_WORDS..].copy_from_slice(macro_words);
                        self.uploads += 1;
                    } else {
                        let level_patch_start = self.pending_occ_patches.len();
                        let mut z_min = WINDOW as usize;
                        let mut z_max = 0usize;
                        for (wi, &w_mask) in dirty_z.iter().enumerate() {
                            let mut bits = w_mask;
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let z = wi * 64 + b;
                                z_min = z_min.min(z);
                                z_max = z_max.max(z + 1);
                            }
                        }
                        let mut overflowed = false;
                        let use_touched_boxes = self.windows.touched_boxes(k).is_some_and(|boxes| {
                            !boxes.is_empty()
                                && boxes.iter().map(Box3::cells).sum::<u64>() < (WINDOW_WORDS as u64 * 16)
                        });
                        if use_touched_boxes {
                            let boxes = self.windows.touched_boxes(k).expect("checked above");
                            let mask_i64 = i64::from(WINDOW - 1);
                            let w_i64 = i64::from(WINDOW);
                            'outer_boxes: for e in boxes {
                                if (0..3).any(|a| e.hi[a] <= e.lo[a]) {
                                    continue;
                                }
                                let len_x = (e.hi[0] - e.lo[0]).min(w_i64) as usize;
                                let len_y = (e.hi[1] - e.lo[1]).min(w_i64);
                                let len_z = (e.hi[2] - e.lo[2]).min(w_i64);
                                let x0 = (e.lo[0] & mask_i64) as usize;
                                let mut x_wspans = [(0usize, 0usize); 2];
                                let n_wspans = if x0 + len_x <= WINDOW as usize {
                                    x_wspans[0] = (x0 / 32, (x0 + len_x - 1) / 32);
                                    1
                                } else {
                                    x_wspans[0] = (x0 / 32, WORDS_PER_ROW - 1);
                                    x_wspans[1] = (0, (x0 + len_x - WINDOW as usize - 1) / 32);
                                    2
                                };
                                for dz in 0..len_z {
                                    let z = ((e.lo[2] + dz) & mask_i64) as usize;
                                    if (dirty_z[z >> 6] >> (z & 63)) & 1 == 0 {
                                        continue;
                                    }
                                    let z_off = z * Z_SLICE_WORDS;
                                    for dy in 0..len_y {
                                        let y = ((e.lo[1] + dy) & mask_i64) as usize;
                                        let row_base = z_off + y * WORDS_PER_ROW;
                                        for &(w0, w1) in &x_wspans[..n_wspans] {
                                            for w in w0..=w1 {
                                                let word_idx = row_base + w;
                                                let s_val = words[word_idx];
                                                let d_val = &mut uploaded_occ[word_idx];
                                                if s_val != *d_val {
                                                    if (self.pending_occ_patches.len() / 2)
                                                        >= MAX_OCC_PATCH_PAIRS
                                                    {
                                                        overflowed = true;
                                                        break 'outer_boxes;
                                                    }
                                                    *d_val = s_val;
                                                    self.pending_occ_patches.push(word_idx as u32);
                                                    self.pending_occ_patches.push(s_val);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if dirty_z != [0; 4] {
                            'outer_slices: for (wi, &w_mask) in dirty_z.iter().enumerate() {
                                let mut bits = w_mask;
                                while bits != 0 {
                                    let b = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let z = wi * 64 + b;
                                    let z_off = z * Z_SLICE_WORDS;
                                    let src = &words[z_off..z_off + Z_SLICE_WORDS];
                                    let dst = &mut uploaded_occ[z_off..z_off + Z_SLICE_WORDS];
                                    for (idx, (&s_val, d_val)) in src.iter().zip(dst.iter_mut()).enumerate() {
                                        if s_val != *d_val {
                                            if (self.pending_occ_patches.len() / 2) >= MAX_OCC_PATCH_PAIRS {
                                                overflowed = true;
                                                break 'outer_slices;
                                            }
                                            *d_val = s_val;
                                            self.pending_occ_patches.push((z_off + idx) as u32);
                                            self.pending_occ_patches.push(s_val);
                                        }
                                    }
                                }
                            }
                        }
                        if overflowed && z_min < z_max {
                            self.pending_occ_patches.truncate(level_patch_start);
                            let mut z = z_min;
                            while z < z_max {
                                if ((dirty_z[z >> 6] >> (z & 63)) & 1) == 0 {
                                    z += 1;
                                    continue;
                                }
                                let z0 = z;
                                while z < z_max && ((dirty_z[z >> 6] >> (z & 63)) & 1) == 1 {
                                    z += 1;
                                }
                                let w0 = z0 * Z_SLICE_WORDS;
                                let w1 = z * Z_SLICE_WORDS;
                                tracked::write_buffer(
                                    gpu,
                                    &self.occ[k],
                                    z0 as u64 * Z_SLICE_BYTES,
                                    bytemuck::cast_slice(&words[w0..w1]),
                                );
                                uploaded_occ[w0..w1].copy_from_slice(&words[w0..w1]);
                            }
                        }
                        let macro_patch_start = self.pending_occ_patches.len();
                        let mut macro_overflow = overflowed;
                        if !macro_overflow && dirty_mz != 0 {
                            let mut mz_bits = dirty_mz;
                            'outer_macro: while mz_bits != 0 {
                                let mz = mz_bits.trailing_zeros() as usize;
                                mz_bits &= mz_bits - 1;
                                let w0 = mz * MACRO_Z_SLICE_WORDS;
                                let w1 = w0 + MACRO_Z_SLICE_WORDS;
                                let m_src = &macro_words[w0..w1];
                                let m_dst = &mut uploaded_occ[WINDOW_WORDS + w0..WINDOW_WORDS + w1];
                                for (idx, (&ms, md)) in m_src.iter().zip(m_dst.iter_mut()).enumerate() {
                                    if ms != *md {
                                        if (self.pending_occ_patches.len() / 2) >= MAX_OCC_PATCH_PAIRS {
                                            macro_overflow = true;
                                            break 'outer_macro;
                                        }
                                        *md = ms;
                                        self.pending_occ_patches.push((WINDOW_WORDS + w0 + idx) as u32);
                                        self.pending_occ_patches.push(ms);
                                    }
                                }
                            }
                        }
                        if macro_overflow && dirty_mz != 0 {
                            self.pending_occ_patches.truncate(macro_patch_start);
                            let mut mz = 0usize;
                            let macro_z = MACRO_WINDOW as usize;
                            while mz < macro_z {
                                if ((dirty_mz >> mz) & 1) == 0 {
                                    mz += 1;
                                    continue;
                                }
                                let mz0 = mz;
                                while mz < macro_z && ((dirty_mz >> mz) & 1) == 1 {
                                    mz += 1;
                                }
                                let w0 = mz0 * MACRO_Z_SLICE_WORDS;
                                let w1 = mz * MACRO_Z_SLICE_WORDS;
                                tracked::write_buffer(
                                    gpu,
                                    &self.occ[k],
                                    MACRO_BYTE_BASE + mz0 as u64 * MACRO_Z_SLICE_BYTES,
                                    bytemuck::cast_slice(&macro_words[w0..w1]),
                                );
                                uploaded_occ[WINDOW_WORDS + w0..WINDOW_WORDS + w1]
                                    .copy_from_slice(&macro_words[w0..w1]);
                            }
                        }
                        let pair_start = (level_patch_start / 2) as u32;
                        let pair_end = (self.pending_occ_patches.len() / 2) as u32;
                        level_patch_ranges[k] = (pair_start, pair_end - pair_start);
                        self.uploads += 1;
                    }
                    self.windows.clean(k);
                }
            }
            let total_pairs = self.pending_occ_patches.len() / 2;
            if total_pairs > 0 {
                let count_buf = self.occ_patch_count_buf.get_or_insert_with(|| {
                    tracked::buffer(
                        gpu,
                        K::Globals,
                        "light occ patch counts",
                        OCC_PATCH_UNIFORM_STRIDE * LEVELS as u64,
                        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    )
                });
                if total_pairs > self.occ_patch_cap_pairs || self.occ_patch_groups.is_none() {
                    let new_cap = total_pairs.next_power_of_two().max(4096);
                    let patch_buf = tracked::buffer(
                        gpu,
                        K::Other,
                        "light occ patches",
                        (new_cap * 8) as u64,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    );
                    let groups = std::array::from_fn(|k| {
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("light occ patch"),
                            layout: &self.pipelines.occ_patch_layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: patch_buf.as_entire_binding() },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: self.occ[k].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: count_buf,
                                        offset: 0,
                                        size: wgpu::BufferSize::new(16),
                                    }),
                                },
                            ],
                        })
                    });
                    self.occ_patch_buf = Some(patch_buf);
                    self.occ_patch_cap_pairs = new_cap;
                    self.occ_patch_groups = Some(groups);
                }
                let patch_buf = self.occ_patch_buf.as_ref().expect("allocated above");
                tracked::write_buffer(gpu, patch_buf, 0, bytemuck::cast_slice(&self.pending_occ_patches));
                for (k, &(start, count)) in level_patch_ranges.iter().enumerate() {
                    if count > 0 {
                        let range_u = [start, count, 0, 0];
                        tracked::write_buffer(
                            gpu,
                            count_buf,
                            k as u64 * OCC_PATCH_UNIFORM_STRIDE,
                            bytemuck::bytes_of(&range_u),
                        );
                    }
                }
                let groups = self.occ_patch_groups.as_ref().expect("allocated above");
                let mut patch_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("light occ patch"),
                    timestamp_writes: None,
                });
                patch_pass.set_pipeline(&self.pipelines.occ_patch_pipeline);
                for (k, &(_, count)) in level_patch_ranges.iter().enumerate() {
                    if count > 0 {
                        patch_pass.set_bind_group(
                            0,
                            &groups[k],
                            &[(k as u64 * OCC_PATCH_UNIFORM_STRIDE) as u32],
                        );
                        patch_pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
                    }
                }
            }
            cav_prof::count!(work, "light.shadow_blocks", self.windows.take_asked());
        }
        // One dispatch a level, of every box of that level in the frame: a dispatch costs its
        // latency (the longest cell's, a dependent chain) however few cells it holds, and the
        // dispatches of a pass wait for one another, so a frame of many small boxes cost many.
        let mut dispatches: [Option<u32>; LEVELS] = [None; LEVELS];
        let shifts = self.clipmap.shifts();
        let history_eye = match self.history_eye {
            Some(e) => [e[0], e[1], e[2], 1.0],
            None => [0.0; 4],
        };
        for (level, dispatch) in dispatches.iter_mut().enumerate() {
            let longest =
                (cav_sim::world::light::shadow::LONGEST >> (shifts[level].saturating_sub(2)).min(6)) as u32;
            let mut u = FillUniform {
                head: [level as u32, 0, 0, shifts[level]],
                scene: [scene.pitch, scene.epsilon, 0.0, 0.0],
                shift: [self.shift[0], self.shift[1], self.shift[2], 0.0],
                caps: [scene.max_nodes, self.fault, self.frame, u32::from(scene.has_unloaded)],
                roots: scene.roots.map(|r| [r[0], r[1], 0, 0]),
                shadow: [u32::from(shadows), self.strata, u32::from(self.fast_partial_vis), longest],
                history_eye,
                boxes: [FillBoxUniform::zeroed(); FILL_SLOTS],
            };
            let mut workgroups = 0u32;
            for fill in fills.iter().filter(|f| usize::from(f.level) == level) {
                let size: [u32; 3] = std::array::from_fn(|a| (fill.cells.hi[a] - fill.cells.lo[a]) as u32);
                let n = u.head[1] as usize;
                u.boxes[n] = FillBoxUniform {
                    lo: [fill.cells.lo[0] as i32, fill.cells.lo[1] as i32, fill.cells.lo[2] as i32, 0],
                    size: [size[0], size[1], size[2], workgroups],
                };
                u.head[1] += 1;
                workgroups += fill.cells.cells().div_ceil(WG_CELLS) as u32;
            }
            if u.head[1] > 0 {
                u.head[2] = workgroups;
                *dispatch = Some(workgroups);
                tracked::write_buffer(gpu, &self.uniforms, level as u64 * SLOT, bytemuck::bytes_of(&u));
            }
        }
        self.frame = self.frame.wrapping_add(1);
        cav_prof::count!(work, "light.volume_fills", fills.len() as u64);
        cav_prof::count!(work, "light.volume_cells", fills.iter().map(|f| f.cells.cells()).sum::<u64>());
        if shadows {
            self.stats.begin(encoder);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("light volume"),
                timestamp_writes: if shadows { self.stats.pass_writes() } else { None },
            });
            pass.set_pipeline(&self.pipelines.pipeline);
            for level in (0..LEVELS).rev() {
                let Some(workgroups) = dispatches[level] else { continue };
                pass.set_bind_group(0, &self.groups[level], &[(level as u64 * SLOT) as u32]);
                pass.dispatch_workgroups(workgroups.min(WG_ROW), workgroups.div_ceil(WG_ROW), 1);
            }
        }
        if shadows {
            self.stats.end(encoder);
        }
    }

    /// Returns the interactive relight fade helper.
    #[must_use]
    pub const fn relight_fade(&self) -> &RelightFade {
        &self.relight_fade
    }

    /// Replaces the interactive relight fade configuration, settling back to the exact
    /// settled clipmap textures when the new fade is inactive.
    pub fn set_relight_fade(&mut self, gpu: &Gpu, fade: RelightFade) {
        self.relight_fade = fade;
        if !self.relight_fade.is_active() {
            self.settle_fade(gpu);
        }
    }

    fn ensure_fade_resources(&mut self, gpu: &Gpu) {
        if self.fade_groups.is_some() {
            return;
        }
        let side = SIDE as u32;
        let prev = std::array::from_fn(|k| {
            level_texture_with_usage(
                gpu,
                &format!("light fade prev {k}"),
                side,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
            )
        });
        let display = std::array::from_fn(|k| level_texture(gpu, &format!("light fade display {k}"), side));
        let prev_views =
            std::array::from_fn(|k| prev[k].raw().create_view(&wgpu::TextureViewDescriptor::default()));
        let display_views =
            std::array::from_fn(|k| display[k].raw().create_view(&wgpu::TextureViewDescriptor::default()));
        let groups = std::array::from_fn(|k| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light fade"),
                layout: &self.pipelines.fade_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.fade_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&prev_views[k]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.views[k]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&display_views[k]),
                    },
                ],
            })
        });
        self.fade_prev = Some(prev);
        self.fade_prev_views = Some(prev_views);
        self.fade_display = Some(display);
        self.fade_display_views = Some(display_views);
        self.fade_groups = Some(groups);
    }

    fn dispatch_fade_blend(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, alpha: f32) {
        let Some(groups) = &self.fade_groups else { return };
        tracked::write_buffer(gpu, &self.fade_uniform, 0, bytemuck::bytes_of(&[alpha, 0.0f32, 0.0, 0.0]));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light fade blend"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipelines.fade_pipeline);
        let side_wg = (SIDE as u32).div_ceil(4);
        let depth_wg = (SIDE as u32 * FACES).div_ceil(4);
        for group in groups {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(side_wg, side_wg, depth_wg);
        }
    }

    /// Snapshots current displayed clipmap textures before an interactive edit so subsequent
    /// frames fade smoothly over [`RelightFade::duration_s`]. When a fade is already active,
    /// snapshots the current blended display textures (`fade_display`) so a second edit fades
    /// smoothly from the visible blend rather than popping. Does nothing when fading is disabled.
    pub fn begin_fade(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) {
        if self.relight_fade.duration_s() <= 0.0 {
            self.settle_fade(gpu);
            return;
        }
        self.ensure_fade_resources(gpu);
        let src_textures = if self.fetch_uses_fade {
            self.fade_display.as_ref().unwrap_or(&self.textures)
        } else {
            &self.textures
        };
        if let Some(prev) = &self.fade_prev {
            for k in 0..LEVELS {
                encoder.copy_texture_to_texture(
                    src_textures[k].raw().as_image_copy(),
                    prev[k].raw().as_image_copy(),
                    src_textures[k].raw().size(),
                );
            }
        }
        self.relight_fade.trigger();
        let alpha = self.relight_fade.alpha();
        self.dispatch_fade_blend(gpu, encoder, alpha);
        if !self.fetch_uses_fade
            && let Some(display_views) = &self.fade_display_views
        {
            self.fetch_group =
                Self::fetch_group_of(gpu, &self.pipelines.fetch_layout, &self.fetch_uniform, display_views);
            self.fetch_uses_fade = true;
        }
    }

    /// Advances an active interactive relight fade by `dt_s` seconds and refreshes the display
    /// textures; switches back to the exact settled textures and releases fade VRAM once
    /// `alpha == 1.0`.
    pub fn step_fade(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, dt_s: f64) -> f32 {
        if !self.relight_fade.is_active() {
            return 1.0;
        }
        let alpha = self.relight_fade.advance(dt_s);
        if !self.relight_fade.is_active() {
            self.settle_fade(gpu);
            return 1.0;
        }
        self.dispatch_fade_blend(gpu, encoder, alpha);
        if !self.fetch_uses_fade
            && let Some(display_views) = &self.fade_display_views
        {
            self.fetch_group =
                Self::fetch_group_of(gpu, &self.pipelines.fetch_layout, &self.fetch_uniform, display_views);
            self.fetch_uses_fade = true;
        }
        alpha
    }

    /// Like [`Self::step_fade`], but allocates and submits a `wgpu::CommandEncoder` only when
    /// the fade stays active after advancing `dt_s` seconds, avoiding an empty submission on settle.
    pub fn step_fade_lazy(&mut self, gpu: &Gpu, dt_s: f64) -> f32 {
        if !self.relight_fade.is_active() {
            return 1.0;
        }
        let alpha = self.relight_fade.advance(dt_s);
        if !self.relight_fade.is_active() {
            self.settle_fade(gpu);
            return 1.0;
        }
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("auto light fade step") });
        self.dispatch_fade_blend(gpu, &mut encoder, alpha);
        if !self.fetch_uses_fade
            && let Some(display_views) = &self.fade_display_views
        {
            self.fetch_group =
                Self::fetch_group_of(gpu, &self.pipelines.fetch_layout, &self.fetch_uniform, display_views);
            self.fetch_uses_fade = true;
        }
        gpu.queue.submit([encoder.finish()]);
        alpha
    }

    /// Immediately ends any active interactive fade so `fetch_group` reads the settled textures
    /// (`alpha == 1.0`) and releases the temporary fade textures (`fade_prev` / `fade_display`).
    pub fn settle_fade(&mut self, gpu: &Gpu) {
        self.relight_fade.settle();
        if self.fetch_uses_fade {
            self.fetch_group =
                Self::fetch_group_of(gpu, &self.pipelines.fetch_layout, &self.fetch_uniform, &self.views);
            self.fetch_uses_fade = false;
        }
        self.fade_groups = None;
        self.fade_prev_views = None;
        self.fade_display_views = None;
        self.fade_prev = None;
        self.fade_display = None;
    }

    /// Total GPU VRAM currently allocated by this clipmap light volume and shadow windows.
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let tex_bytes_of = |set: &[TrackedTexture; LEVELS]| -> u64 {
            set.iter()
                .map(|t| {
                    let s = t.raw().size();
                    u64::from(s.width) * u64::from(s.height) * u64::from(s.depth_or_array_layers) * 8
                })
                .sum()
        };
        let tex_bytes = tex_bytes_of(&self.textures)
            + self.fade_prev.as_ref().map_or(0, tex_bytes_of)
            + self.fade_display.as_ref().map_or(0, tex_bytes_of);
        let buf_bytes = self.uniforms.size()
            + self.fetch_uniform.size()
            + self.fade_uniform.size()
            + self.nodes.size()
            + self.faces.size()
            + self.solid.iter().map(|b| b.size()).sum::<u64>()
            + self.occ.iter().map(|b| b.size()).sum::<u64>();
        tex_bytes + buf_bytes
    }

    /// The level-`level` toroidal shadow-occupancy buffer (`256³` fine bits + `64³` macro bits =
    /// `2 MiB + 32 KiB`; `TopKGpu` reads the first `2 MiB`).
    #[must_use]
    pub(crate) fn occ_buffer(&self, level: usize) -> &wgpu::Buffer {
        self.occ[level].raw()
    }

    /// Resident block box of shadow window `level`, if initialised (`2^level` voxel blocks).
    #[must_use]
    pub(crate) fn occ_window_box(&self, level: usize) -> Option<Box3> {
        self.windows.resident(level)
    }

    /// Sets the frame the world's shaders read: where the target is and which box each level
    /// holds (`light_fetch.wgsl`). Call after [`Self::update`], before the frame is drawn.
    pub fn set_fetch(&self, gpu: &Gpu, fetch: &Fetch) {
        tracked::write_buffer(gpu, &self.fetch_uniform, 0, bytemuck::bytes_of(&FetchUniform::from(fetch)));
    }

    /// The fetch frame for a view whose target is at `target`, with the boxes the clipmap holds.
    #[must_use]
    pub fn fetch_for(&self, target: [f64; 3]) -> Fetch {
        let boxes =
            std::array::from_fn(|k| self.clipmap.resident(k).unwrap_or(Box3 { lo: [0; 3], hi: [0; 3] }));
        let mut f = Fetch::new_with_shifts(self.clipmap.pitch, target, boxes, self.clipmap.shifts());
        f.on = self.scene.is_some();
        f
    }

    /// The bytes of `level`'s settled texture, `64 × 64 × 384` texels of `[r, g, b, a]` half floats,
    /// rows then layers then the six faces (waits for the GPU: tests and tools only).
    ///
    /// # Errors
    /// When the device is lost or the buffer cannot be mapped.
    pub fn read_level(&self, gpu: &Gpu, level: usize) -> Result<Vec<u8>, String> {
        Self::read_texture_level(gpu, &self.textures[level])
    }

    /// Reads the currently displayed texture for `level` (blended fade texture when a fade is
    /// active, otherwise the settled texture).
    ///
    /// # Errors
    /// When the device is lost or the buffer cannot be mapped.
    pub fn read_display_level(&self, gpu: &Gpu, level: usize) -> Result<Vec<u8>, String> {
        if self.fetch_uses_fade
            && let Some(display) = &self.fade_display
        {
            return Self::read_texture_level(gpu, &display[level]);
        }
        Self::read_texture_level(gpu, &self.textures[level])
    }

    fn read_texture_level(gpu: &Gpu, tex: &TrackedTexture) -> Result<Vec<u8>, String> {
        let side = SIDE as u32;
        let (row, rows) = (side * 8, side * FACES * side);
        let buffer = tracked::buffer(
            gpu,
            K::Readback,
            "light read-back",
            u64::from(row) * u64::from(rows),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            tex.raw().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(side),
                },
            },
            tex.raw().size(),
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        gpu.wait_idle()?;
        receiver
            .recv()
            .map_err(|e| format!("the read-back never completed: {e}"))?
            .map_err(|e| format!("mapping the read-back buffer: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("reading the mapped buffer: {e}"))?;
        Ok(data.to_vec())
    }
}

#[cfg(test)]
mod tests;
