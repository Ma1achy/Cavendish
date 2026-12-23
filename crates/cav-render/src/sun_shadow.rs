//! Direct sun cast shadows through a camera-centred 3-level coarse occupancy volume
//! (`TASK-S21-03`, `docs/research/voxel-lighting.md` §5.2): the Rust `f32` CPU twin, per-frame
//! budget planner ([`SunShadowBudget`]), `WorldFrame` -> [`ShadowWindows`] sync, and `@group(3)`
//! GPU bind-group state for `sun_shadow.wgsl`.
//!
//! ## Occupancy and coordinates
//! Reuses [`ShadowWindows`] and [`BlockGrid`] (`TASK-S21-11`): three toroidal `256^3` bit-grids
//! (`WINDOW = 256`, `524 288` `u32` words = `2 MiB` per level, `6 MiB` total) at block shifts
//! `[base, base + 2, base + 4]` (`2^shift` finest voxels per block), centred on the view's target
//! (`view.target`). Rays start in target-relative metres (`in.local`) offset along the face's
//! outward normal (`0.5 * cell_m + 0.05 * block_m`) with the hit cell's own block skipped so sunlit
//! flat faces have zero self-shadowing acne on both `level == 0` chunks and `level >= 1` coarse
//! bricks.
//!
//! When `ResolvedLook::sun_shadows` is `false` (the data look, non-`Shaded` draw styles, or a
//! custom look with `sun_shadows: false`), [`SunShadowGpu`] is never allocated (`0` bytes in
//! `GpuLedger`) and [`SunShadowDummy`] binds an all-zero uniform (`params.x = 0`) so the shader
//! returns `1.0` immediately.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cav_core::voxel::morton;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::{Gpu, wgpu};
use cav_sim::world::clipmap::{WorldFrame, ancestor};
use cav_sim::world::light::shadow::{BlockGrid, WINDOW, WINDOW_WORDS};

use crate::light_shadow::ShadowWindows;
use crate::light_volume::{Box3, LEVELS};
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};
use crate::world::{FastHashMap, FastHashSet, KeyHasher};

/// Number of hierarchical coarse occupancy levels (`256^3` toroidal bit-grids each).
pub const SUN_SHADOW_LEVELS: usize = LEVELS;
/// Hard per-ray DDA step ceiling (`MAX_SUN_SHADOW_STEPS` in `sun_shadow.wgsl`).
pub const MAX_SUN_SHADOW_STEPS: u32 = 128;
/// Maximum DDA steps spent in a finer level before promoting to the next coarser level
/// (`MAX_LEVEL_STEPS` in `sun_shadow.wgsl`).
pub const MAX_LEVEL_STEPS: u32 = 64;
/// Outer fade band width in blocks of the coarsest occupancy level (`EDGE_FADE_BLOCKS` in
/// `sun_shadow.wgsl`).
pub const EDGE_FADE_BLOCKS: f32 = 16.0;
/// `u32` words per `256^3` occupancy window (`SUN_OCC_WORDS_PER_LEVEL` in `sun_shadow.wgsl`).
pub const SUN_OCC_WORDS_PER_LEVEL: u32 = WINDOW_WORDS as u32;
/// `u32` words per `32^3` empty-macroblock summary (`8×8×8` blocks per bit = `4 KiB` per level).
pub const SUN_MACRO_WORDS_PER_LEVEL: u32 = 1024;
/// Word offset of the `32^3` macroblock summary inside `sun_occ` (`3 × 524 288`).
pub const SUN_MACRO_WORD_OFFSET: u32 = (SUN_SHADOW_LEVELS as u32) * SUN_OCC_WORDS_PER_LEVEL;
/// Total GPU occupancy + macroblock summary buffer size across all 3 levels (`6.00 MiB + 12 KiB`).
pub const SUN_SHADOW_BUFFER_BYTES: u64 =
    (SUN_SHADOW_LEVELS * (WINDOW_WORDS + SUN_MACRO_WORDS_PER_LEVEL as usize) * size_of::<u32>()) as u64;
/// Default per-frame shadow ray budget (`1920 * 1080` = 1080p at 1 ray/pixel).
pub const DEFAULT_MAX_FRAME_SHADOW_RAYS: u64 = 1920 * 1080;
/// Default per-frame shadow step budget (`1920 * 1080 * 128`).
pub const DEFAULT_MAX_FRAME_SHADOW_STEPS: u64 = DEFAULT_MAX_FRAME_SHADOW_RAYS * (MAX_SUN_SHADOW_STEPS as u64);

/// WGSL source appended to [`crate::world::render_source`].
#[must_use]
pub fn fetch_source() -> &'static str {
    include_str!("sun_shadow.wgsl")
}

/// Test-only planted fault controls for `SS-2`..`SS-6`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SunShadowControl {
    /// Production behaviour.
    #[default]
    None,
    /// `SS-4` control: disables the normal/cell offset and self-block skip (`params.w = 1`).
    ZeroOffset,
    /// `SS-5` control: disables the outer 16-block edge fade (`params.w = 2`).
    HardEdgeClip,
    /// `SS-3` control: omits `frame.bricks` when populating `ShadowWindows`.
    OmitCoarseBricks,
    /// `SS-3` control: shifts the occupancy window origin by `+1` block along `+X`.
    ShiftWindowOneBlock,
    /// `SS-6` control: ignores `SunShadowBudget` clamping and emits no cap badge.
    IgnoreBudgetCap,
    /// `SS-2` control: forces sun shadows active even when `ResolvedLook::sun_shadows` is `false`.
    ForceOnDataLook,
}

/// Per-frame ray and step budget configuration for direct sun cast shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunShadowBudget {
    /// Maximum DDA steps per shadow ray (`<= MAX_SUN_SHADOW_STEPS`).
    pub max_steps_per_ray: u32,
    /// Maximum primary shadow rays budgeted per frame (pixel count threshold before throttling).
    pub max_rays_per_frame: u64,
    /// Maximum total DDA steps budgeted per frame across all pixels.
    pub max_steps_per_frame: u64,
    /// Optional camera distance cutoff in metres (`None` = trace across the full volume).
    pub max_distance_m: Option<f32>,
    /// Test-only planted control fault.
    pub control: SunShadowControl,
}

impl Default for SunShadowBudget {
    fn default() -> Self {
        Self {
            max_steps_per_ray: MAX_SUN_SHADOW_STEPS,
            max_rays_per_frame: DEFAULT_MAX_FRAME_SHADOW_RAYS,
            max_steps_per_frame: DEFAULT_MAX_FRAME_SHADOW_STEPS,
            max_distance_m: None,
            control: SunShadowControl::None,
        }
    }
}

/// Resolved per-frame plan produced by [`SunShadowBudget::plan`].
#[derive(Clone, Debug, PartialEq)]
pub struct SunShadowPlan {
    /// Effective per-ray step bound uploaded to `SunShadowUniform::params.y`.
    pub max_steps: u32,
    /// Effective per-level promotion step bound uploaded to `SunShadowUniform::params.z`.
    pub level_steps: u32,
    /// Camera distance cutoff in metres (`0.0` = unlimited).
    pub max_distance_m: f32,
    /// Whether the per-frame budget bound clipped the requested ray/step budget.
    pub capped: bool,
    /// User-visible cap badge when [`Self::capped`] is `true`.
    pub note: Option<String>,
}

impl SunShadowBudget {
    /// Computes the deterministic per-frame shadow step plan for a pane of `pixels` (`[w, h]`).
    #[must_use]
    pub fn plan(&self, pixels: [u32; 2]) -> SunShadowPlan {
        let req_steps = self.max_steps_per_ray.min(MAX_SUN_SHADOW_STEPS);
        let max_distance_m = self.max_distance_m.unwrap_or(0.0).max(0.0);
        if self.control == SunShadowControl::IgnoreBudgetCap {
            return SunShadowPlan {
                max_steps: req_steps,
                level_steps: MAX_LEVEL_STEPS,
                max_distance_m,
                capped: false,
                note: None,
            };
        }
        let pixel_count = u64::from(pixels[0].max(1)) * u64::from(pixels[1].max(1));
        if self.max_rays_per_frame == 0 || self.max_steps_per_frame == 0 || req_steps == 0 {
            return SunShadowPlan {
                max_steps: 0,
                level_steps: MAX_LEVEL_STEPS,
                max_distance_m,
                capped: true,
                note: Some(format!(
                    "sun shadows capped: 0 steps/ray ({pixel_count} px vs {} rays/frame budget)",
                    self.max_rays_per_frame
                )),
            };
        }
        let by_steps = (self.max_steps_per_frame / pixel_count).min(u64::from(req_steps));
        let by_rays = if pixel_count > self.max_rays_per_frame {
            (u64::from(req_steps) * self.max_rays_per_frame) / pixel_count
        } else {
            u64::from(req_steps)
        };
        let effective = by_steps.min(by_rays) as u32;
        let capped = effective < req_steps || pixel_count > self.max_rays_per_frame;
        let note = capped.then(|| {
            format!(
                "sun shadows capped: {effective} steps/ray ({pixel_count} px vs {} rays/frame budget)",
                self.max_rays_per_frame
            )
        });
        SunShadowPlan { max_steps: effective, level_steps: MAX_LEVEL_STEPS, max_distance_m, capped, note }
    }
}

/// 128-byte uniform block bound at `@group(3) @binding(0)` of `sun_shadow.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SunShadowUniform {
    /// `[on (0|1), max_steps, level_steps, control_flags]`.
    pub params: [u32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, max_distance_m]`.
    pub sun_dir: [f32; 4],
    /// Per-level `[target_block - window_lo, packed_toroid_origin]`.
    pub base_toroid: [[i32; 4]; SUN_SHADOW_LEVELS],
    /// Per-level `[target_frac.x, target_frac.y, target_frac.z, block_m]`.
    pub frac_scale: [[f32; 4]; SUN_SHADOW_LEVELS],
}

impl SunShadowUniform {
    /// All-zero uniform (`params.x = 0`) bound when sun shadows are off.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            params: [0; 4],
            sun_dir: [0.0; 4],
            base_toroid: [[0; 4]; SUN_SHADOW_LEVELS],
            frac_scale: [[0.0; 4]; SUN_SHADOW_LEVELS],
        }
    }
}

/// Packs `(lo[0] & 255, lo[1] & 255, lo[2] & 255)` into an `i32` bit-pattern for `sun_shadow.wgsl`.
#[must_use]
const fn pack_toroid(lo: [i64; 3]) -> i32 {
    let lx = (lo[0] & 255) as u32;
    let ly = (lo[1] & 255) as u32;
    let lz = (lo[2] & 255) as u32;
    (lx | (ly << 8) | (lz << 16)) as i32
}

const fn unpack_toroid(packed: i32) -> [i32; 3] {
    let u = packed as u32;
    [(u & 255) as i32, ((u >> 8) & 255) as i32, ((u >> 16) & 255) as i32]
}

/// Chooses the 3 hierarchical occupancy shifts `[base, base + 2, base + 4]` so the coarsest level
/// spans at least `0.75 * view_distance` around the view's target.
#[must_use]
pub fn choose_shadow_levels(pitch: f64, view_distance: f64) -> [u32; SUN_SHADOW_LEVELS] {
    let min_half_m = (view_distance * 0.75).max(0.0);
    let mut base = 0u32;
    while base < 6 {
        let coarsest_half = 128.0 * pitch * f64::from(1u32 << (base + 4));
        if coarsest_half >= min_half_m {
            break;
        }
        base += 1;
    }
    [base, base + 2, base + 4]
}

/// CPU twin and [`ShadowWindows`] manager for direct sun cast shadows.
pub struct SunShadowWindows {
    windows: ShadowWindows,
    levels: [u32; SUN_SHADOW_LEVELS],
    last_world: Option<u64>,
    last_world_rev: Option<u64>,
    last_omit_coarse: bool,
    last_occ_fp: Option<u64>,
    force_full_upload: [bool; SUN_SHADOW_LEVELS],
    prev_chunks: FastHashMap<ChunkKey, usize>,
    prev_bricks: FastHashMap<(u8, ChunkKey), (usize, usize)>,
    cached_lookup: Option<StampLookup>,
    stamp_cache: FastHashMap<(usize, u32), ChunkBitStamp>,
    entering_boxes: [Vec<Box3>; SUN_SHADOW_LEVELS],
    pure_entering_only: [bool; SUN_SHADOW_LEVELS],
    dirty_macro_wx: [[u8; 1024]; SUN_SHADOW_LEVELS],
    macro_occ: [[u32; SUN_MACRO_WORDS_PER_LEVEL as usize]; SUN_SHADOW_LEVELS],
}

impl Default for SunShadowWindows {
    fn default() -> Self {
        Self::new()
    }
}

impl SunShadowWindows {
    /// Creates an empty 3-level sun-shadow window set (`[0, 2, 4]`).
    #[must_use]
    pub fn new() -> Self {
        let levels = [0, 2, 4];
        Self {
            windows: ShadowWindows::with_levels(levels),
            levels,
            last_world: None,
            last_world_rev: None,
            last_omit_coarse: false,
            last_occ_fp: None,
            force_full_upload: [false; SUN_SHADOW_LEVELS],
            prev_chunks: FastHashMap::default(),
            prev_bricks: FastHashMap::default(),
            cached_lookup: None,
            stamp_cache: FastHashMap::default(),
            entering_boxes: Default::default(),
            pure_entering_only: [false; SUN_SHADOW_LEVELS],
            dirty_macro_wx: [[0; 1024]; SUN_SHADOW_LEVELS],
            macro_occ: [[0; SUN_MACRO_WORDS_PER_LEVEL as usize]; SUN_SHADOW_LEVELS],
        }
    }

    /// Underlying [`ShadowWindows`] holding the three toroidal [`BlockGrid`]s.
    #[must_use]
    pub fn windows(&self) -> &ShadowWindows {
        &self.windows
    }

    /// `32^3` empty-macroblock summary words (`4 KiB` per level) for `level`.
    #[must_use]
    pub fn macro_words(&self, level: usize) -> &[u32; SUN_MACRO_WORDS_PER_LEVEL as usize] {
        &self.macro_occ[level]
    }

    /// Current occupancy shifts `[s0, s1, s2]` (`2^s_k` voxels per block).
    #[must_use]
    pub const fn levels(&self) -> [u32; SUN_SHADOW_LEVELS] {
        self.levels
    }

    /// Updates all three `256^3` toroidal windows from `frame` centred at `target` (world metres).
    pub fn sync_world_frame(
        &mut self,
        frame: &WorldFrame,
        target: [f64; 3],
        view_distance: f64,
        omit_coarse_bricks: bool,
    ) {
        let Some(grid) = frame.grid else { return };
        let levels = choose_shadow_levels(grid.pitch, view_distance);
        let reset = self.last_world != Some(frame.world)
            || self.last_omit_coarse != omit_coarse_bricks
            || self.levels != levels;
        if reset {
            if self.last_world.is_some() {
                self.force_full_upload = [true; SUN_SHADOW_LEVELS];
            }
            self.levels = levels;
            self.windows = ShadowWindows::with_levels(levels);
            self.prev_chunks.clear();
            self.prev_bricks.clear();
            self.cached_lookup = None;
            self.stamp_cache.clear();
            self.last_world = Some(frame.world);
            self.last_world_rev = None;
            self.last_omit_coarse = omit_coarse_bricks;
            self.last_occ_fp = None;
            self.dirty_macro_wx = [[0xFF; 1024]; SUN_SHADOW_LEVELS];
            self.macro_occ = [[0; SUN_MACRO_WORDS_PER_LEVEL as usize]; SUN_SHADOW_LEVELS];
        }
        let occ_changed = if !reset && frame.revision != 0 && self.last_world_rev == Some(frame.revision) {
            false
        } else {
            let occ_fp = frame_occ_fingerprint(frame, omit_coarse_bricks);
            let changed = reset || self.last_occ_fp != Some(occ_fp);
            self.last_occ_fp = Some(occ_fp);
            changed
        };
        self.last_world_rev = (frame.revision != 0).then_some(frame.revision);

        let mut new_chunks: Vec<(ChunkKey, &Arc<ChunkCells>)> = Vec::new();
        let mut new_bricks: Vec<(u8, ChunkKey, &Arc<Brick>)> = Vec::new();
        let mut removed_chunks: Vec<ChunkKey> = Vec::new();
        let mut removed_bricks: Vec<(u8, ChunkKey)> = Vec::new();
        if occ_changed {
            self.cached_lookup = None;
            if !reset {
                let stamp_cache = &mut self.stamp_cache;
                self.prev_chunks.retain(|ck, ptr| {
                    let keep = frame.chunks.get(ck).is_some_and(|c| Arc::as_ptr(c) as usize == *ptr);
                    if !keep {
                        purge_stamp_ptr(stamp_cache, *ptr);
                        removed_chunks.push(*ck);
                    }
                    keep
                });
                if !omit_coarse_bricks {
                    self.prev_bricks.retain(|bk, (b_ptr, c_ptr)| {
                        let keep = frame.bricks.get(bk).is_some_and(|b| Arc::as_ptr(b) as usize == *b_ptr);
                        if !keep {
                            purge_stamp_ptr(stamp_cache, *b_ptr);
                            purge_stamp_ptr(stamp_cache, *c_ptr);
                            removed_bricks.push(*bk);
                        }
                        keep
                    });
                } else {
                    for (bk, (b_ptr, c_ptr)) in self.prev_bricks.drain() {
                        purge_stamp_ptr(stamp_cache, b_ptr);
                        purge_stamp_ptr(stamp_cache, c_ptr);
                        removed_bricks.push(bk);
                    }
                }
                for (&ck, cells) in frame.chunks.iter() {
                    let ptr = Arc::as_ptr(cells) as usize;
                    if self.prev_chunks.get(&ck).copied() != Some(ptr) {
                        new_chunks.push((ck, cells));
                    }
                }
                if !omit_coarse_bricks {
                    for (&(lvl, bk), brick) in frame.bricks.iter() {
                        if lvl > 0 {
                            let ptr = Arc::as_ptr(brick) as usize;
                            if self.prev_bricks.get(&(lvl, bk)).map(|&(bp, _)| bp) != Some(ptr) {
                                new_bricks.push((lvl, bk, brick));
                            }
                        }
                    }
                }
            }
            if self.stamp_cache.len() > 8192 {
                self.stamp_cache.clear();
            }
        }

        let grid_origin = grid.origin.to_array();
        let windows = &mut self.windows;
        let cached_lookup = &mut self.cached_lookup;
        let stamp_cache = &mut self.stamp_cache;
        for k in 0..SUN_SHADOW_LEVELS {
            self.entering_boxes[k].clear();
            self.pure_entering_only[k] = false;
            let shift = levels[k];
            let block_m = grid.pitch * f64::from(1u32 << shift);
            let c = [0, 1, 2].map(|a| ((target[a] - grid_origin[a]) / block_m).floor() as i64);
            let want =
                Box3 { lo: c.map(|v| v - i64::from(WINDOW) / 2), hi: c.map(|v| v + i64::from(WINDOW) / 2) };
            let entering_slot = &mut self.entering_boxes[k];
            let dirty_wx = &mut self.dirty_macro_wx[k];
            let _moved = windows.sync_box_with(k, want, |block_grid, entering| {
                entering_slot.extend_from_slice(entering);
                if !reset {
                    for &b in entering {
                        mark_macro_box(dirty_wx, b);
                    }
                }
                let lkp = cached_lookup.get_or_insert_with(|| StampLookup::build(frame, omit_coarse_bricks));
                stamp_boxes(block_grid, entering, frame, omit_coarse_bricks, lkp, stamp_cache);
            });
            if occ_changed && !reset {
                let max_prev_brick_lvl = self.prev_bricks.keys().map(|&(lvl, _)| lvl).max().unwrap_or(0);
                let mut restamp_boxes: Vec<Box3> = Vec::new();
                for &ck in &removed_chunks {
                    if let Some(clipped) = chunk_clipped_box(ck, shift, want) {
                        restamp_boxes.push(clipped);
                    }
                }
                for &(lvl, bk) in &removed_bricks {
                    if let Some(clipped) = brick_clipped_box(lvl, bk, shift, want) {
                        restamp_boxes.push(clipped);
                    }
                }
                for &(ck, cells) in &new_chunks {
                    let Some(clipped) = chunk_clipped_box(ck, shift, want) else { continue };
                    let needs_clear = removed_chunks.contains(&ck)
                        || (1..=max_prev_brick_lvl)
                            .any(|lvl| self.prev_bricks.contains_key(&(lvl, ancestor(0, ck, lvl))));
                    if needs_clear {
                        restamp_boxes.push(clipped);
                    } else {
                        let grid = windows.grid_mut_dirty(k);
                        stamp_chunk(grid, want, ck, cells, stamp_cache);
                        self.entering_boxes[k].push(clipped);
                        mark_macro_box(&mut self.dirty_macro_wx[k], clipped);
                    }
                }
                if !omit_coarse_bricks && !new_bricks.is_empty() {
                    let lkp =
                        cached_lookup.get_or_insert_with(|| StampLookup::build(frame, omit_coarse_bricks));
                    for &(lvl, bk, brick) in &new_bricks {
                        let Some(clipped) = brick_clipped_box(lvl, bk, shift, want) else { continue };
                        let has_coarser_ancestor = ((lvl + 1)..=max_prev_brick_lvl)
                            .any(|lvl2| self.prev_bricks.contains_key(&(lvl2, ancestor(lvl, bk, lvl2))));
                        if removed_bricks.contains(&(lvl, bk)) || has_coarser_ancestor {
                            restamp_boxes.push(clipped);
                        } else {
                            let grid = windows.grid_mut_dirty(k);
                            stamp_brick(grid, want, lvl, bk, brick, lkp, stamp_cache);
                            self.entering_boxes[k].push(clipped);
                            mark_macro_box(&mut self.dirty_macro_wx[k], clipped);
                        }
                    }
                }
                if !restamp_boxes.is_empty() {
                    let grid = windows.grid_mut_dirty(k);
                    for &b in &restamp_boxes {
                        grid.clear_box(b.lo, b.hi);
                        self.entering_boxes[k].push(b);
                        mark_macro_box(&mut self.dirty_macro_wx[k], b);
                    }
                    let lkp =
                        cached_lookup.get_or_insert_with(|| StampLookup::build(frame, omit_coarse_bricks));
                    stamp_boxes(grid, &restamp_boxes, frame, omit_coarse_bricks, lkp, stamp_cache);
                }
            }
            if !reset && windows.is_dirty(k) {
                self.pure_entering_only[k] = true;
            }
            if windows.is_dirty(k) {
                rebuild_dirty_macro_slabs(
                    windows.words(k),
                    windows.dirty_z(k),
                    &mut self.dirty_macro_wx[k],
                    &mut self.macro_occ[k],
                );
            }
        }

        if occ_changed {
            if reset {
                for (&ck, cells) in frame.chunks.iter() {
                    self.prev_chunks.insert(ck, Arc::as_ptr(cells) as usize);
                }
                if !omit_coarse_bricks {
                    for (&(lvl, bk), brick) in frame.bricks.iter() {
                        if lvl > 0 {
                            self.prev_bricks.insert(
                                (lvl, bk),
                                (Arc::as_ptr(brick) as usize, (&raw const brick.cells) as usize),
                            );
                        }
                    }
                }
            } else {
                for (ck, cells) in new_chunks {
                    self.prev_chunks.insert(ck, Arc::as_ptr(cells) as usize);
                }
                for (lvl, bk, brick) in new_bricks {
                    self.prev_bricks
                        .insert((lvl, bk), (Arc::as_ptr(brick) as usize, (&raw const brick.cells) as usize));
                }
            }
        }
    }

    /// Lowers the current windows, `grid`, `target`, `sun_dir`, and `plan` into a [`SunShadowUniform`].
    #[must_use]
    pub fn lower_uniform(
        &self,
        grid: &WorldGrid,
        target: [f64; 3],
        sun_dir: [f32; 3],
        plan: &SunShadowPlan,
        control: SunShadowControl,
    ) -> SunShadowUniform {
        let len = (sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2]).sqrt();
        let dir = if len > 1.0e-7 { sun_dir.map(|v| v / len) } else { [0.0, 0.0, 1.0] };
        let origin = grid.origin.to_array();
        let mut base_toroid = [[0i32; 4]; SUN_SHADOW_LEVELS];
        let mut frac_scale = [[0.0f32; 4]; SUN_SHADOW_LEVELS];
        let shift_x = i32::from(control == SunShadowControl::ShiftWindowOneBlock);
        for k in 0..SUN_SHADOW_LEVELS {
            let shift = self.levels[k];
            let block_m = grid.pitch * f64::from(1u32 << shift);
            let lo = self.windows.resident(k).map_or([0; 3], |b| b.lo);
            let mut base_delta = [0i32; 3];
            let mut frac = [0.0f32; 3];
            for a in 0..3 {
                let t_blocks = (target[a] - origin[a]) / block_m;
                let whole = t_blocks.floor();
                base_delta[a] = (whole as i64 - lo[a]) as i32;
                frac[a] = (t_blocks - whole) as f32;
            }
            base_delta[0] += shift_x;
            base_toroid[k] = [base_delta[0], base_delta[1], base_delta[2], pack_toroid(lo)];
            frac_scale[k] = [frac[0], frac[1], frac[2], block_m as f32];
        }
        let ctrl_flag = match control {
            SunShadowControl::ZeroOffset => 1,
            SunShadowControl::HardEdgeClip => 2,
            _ => 0,
        };
        SunShadowUniform {
            params: [1, plan.max_steps, plan.level_steps, ctrl_flag],
            sun_dir: [dir[0], dir[1], dir[2], plan.max_distance_m],
            base_toroid,
            frac_scale,
        }
    }

    /// Exact `f32` CPU twin of `sun_shadow.wgsl`'s `sun_shadow_visibility`.
    #[must_use]
    pub fn trace_cpu(
        &self,
        uniform: &SunShadowUniform,
        pos: [f32; 3],
        normal: [f32; 3],
        cell_m: f32,
        eye: [f32; 3],
    ) -> f32 {
        self.trace_cpu_impl(uniform, pos, normal, cell_m, eye, true).0
    }

    /// Evaluates [`Self::trace_cpu`] and also returns the DDA loop iteration count (for Wave 8B
    /// macroblock skip parity & step-reduction benchmarks).
    #[must_use]
    pub fn trace_cpu_with_steps(
        &self,
        uniform: &SunShadowUniform,
        pos: [f32; 3],
        normal: [f32; 3],
        cell_m: f32,
        eye: [f32; 3],
        use_macro_skip: bool,
    ) -> (f32, u32) {
        self.trace_cpu_impl(uniform, pos, normal, cell_m, eye, use_macro_skip)
    }

    fn trace_cpu_impl(
        &self,
        uniform: &SunShadowUniform,
        pos: [f32; 3],
        normal: [f32; 3],
        cell_m: f32,
        eye: [f32; 3],
        use_macro_skip: bool,
    ) -> (f32, u32) {
        if uniform.params[0] == 0 || uniform.params[1] == 0 {
            return (1.0, 0);
        }
        let dir = [uniform.sun_dir[0], uniform.sun_dir[1], uniform.sun_dir[2]];
        if normal[0] * dir[0] + normal[1] * dir[1] + normal[2] * dir[2] <= 0.0 {
            return (1.0, 0);
        }
        let max_dist = uniform.sun_dir[3];
        if max_dist > 0.0 {
            let d = [pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]];
            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() >= max_dist {
                return (1.0, 0);
            }
        }
        let ctrl = uniform.params[3];
        let zero_offset = ctrl == 1;
        let hard_edge = ctrl == 2;
        let block_pos = |level: usize, p: [f32; 3]| -> [f32; 3] {
            let b = uniform.base_toroid[level];
            let f = uniform.frac_scale[level];
            [
                b[0] as f32 + f[0] + p[0] / f[3],
                b[1] as f32 + f[1] + p[1] / f[3],
                b[2] as f32 + f[2] + p[2] / f[3],
            ]
        };

        let mut start_k = 3usize;
        for (k, scale) in uniform.frac_scale.iter().enumerate() {
            let block_m = scale[3];
            if block_m >= cell_m * 0.5 || k == 2 {
                let off = if zero_offset { 0.0 } else { 0.05 * block_m + 0.01 * cell_m };
                let p_try = [pos[0] + normal[0] * off, pos[1] + normal[1] * off, pos[2] + normal[2] * off];
                let pb = block_pos(k, p_try);
                if pb.iter().all(|&v| (0.5..255.5).contains(&v)) {
                    start_k = k;
                    break;
                }
            }
        }
        if start_k >= SUN_SHADOW_LEVELS {
            return (1.0, 0);
        }

        let pb2 = block_pos(2, pos);
        let edge_dist = pb2.iter().map(|&v| (v - 128.0).abs()).fold(0.0f32, f32::max);
        let edge_fade = if hard_edge {
            if edge_dist < 128.0 { 1.0 } else { 0.0 }
        } else {
            ((128.0 - edge_dist) / EDGE_FADE_BLOCKS).clamp(0.0, 1.0)
        };
        if edge_fade <= 0.0 {
            return (1.0, 0);
        }

        let step_dir = dir.map(|d| if d > 0.0 { 1i32 } else { -1i32 });
        let active_axes = dir.map(|d| d.abs() > 1.0e-7);
        let inv_dir = [0, 1, 2].map(|a| if active_axes[a] { (1.0 / dir[a]).abs() } else { 1.0e30 });

        let occ_get = |level: usize, idx: [i32; 3], toroid: [i32; 3]| -> bool {
            let m = [0, 1, 2].map(|a| (idx[a] + toroid[a]) & 255);
            let bit = (m[0] + 256 * (m[1] + 256 * m[2])) as usize;
            let words = self.windows.words(level);
            ((words[bit >> 5] >> (bit & 31)) & 1) == 1
        };
        let macro_is_nonempty = |level: usize, idx: [i32; 3], toroid: [i32; 3]| -> bool {
            let m = [0, 1, 2].map(|a| ((idx[a] + toroid[a]) & 255) as u32);
            let mm = m.map(|v| v >> 3);
            let word = (mm[1] + 32 * mm[2]) as usize;
            ((self.macro_occ[level][word] >> mm[0]) & 1) != 0
        };

        let mut k = start_k;
        let mut block_m = uniform.frac_scale[k][3];
        let mut toroid = unpack_toroid(uniform.base_toroid[k][3]);
        let p_hit_inside = [
            pos[0] - normal[0] * (0.25 * cell_m),
            pos[1] - normal[1] * (0.25 * cell_m),
            pos[2] - normal[2] * (0.25 * cell_m),
        ];
        let init_off = if zero_offset { 0.0 } else { 0.05 * block_m + 0.01 * cell_m };
        let mut p_cur =
            [pos[0] + normal[0] * init_off, pos[1] + normal[1] * init_off, pos[2] + normal[2] * init_off];
        let init_dda = |k: usize, p_c: [f32; 3]| {
            let pb = block_pos(k, p_c);
            let idx = pb.map(|v| v.floor() as i32);
            let sb = block_pos(k, p_hit_inside).map(|v| v.floor() as i32);
            let tmax = [0, 1, 2].map(|a| {
                if !active_axes[a] {
                    1.0e30
                } else if dir[a] > 0.0 {
                    ((idx[a] + 1) as f32 - pb[a]) * inv_dir[a]
                } else {
                    (pb[a] - idx[a] as f32) * inv_dir[a]
                }
            });
            (idx, sb, tmax)
        };
        let (mut idx, mut self_block, mut t_max) = init_dda(k, p_cur);
        let mut t_blocks = 0.0f32;
        let mut level_steps = 0u32;
        let mut logical_steps = 0u32;
        let mut loop_iters = 0u32;
        let max_steps = uniform.params[1].min(MAX_SUN_SHADOW_STEPS);
        let max_level_steps = uniform.params[2];

        for _ in 0..MAX_SUN_SHADOW_STEPS {
            if logical_steps >= max_steps {
                break;
            }
            loop_iters += 1;
            let out_of_bounds = idx.iter().any(|&v| !(0..256).contains(&v));
            let mut skipped_macro = false;
            if !out_of_bounds {
                if use_macro_skip && !macro_is_nonempty(k, idx, toroid) {
                    let local = [0, 1, 2].map(|a| (idx[a] + toroid[a]) & 7);
                    let rem = [0, 1, 2].map(|a| {
                        let m_rem = if step_dir[a] > 0 { 8 - local[a] } else { local[a] + 1 };
                        let b_rem = if step_dir[a] > 0 { 256 - idx[a] } else { idx[a] + 1 };
                        m_rem.min(b_rem)
                    });
                    let tx_exit =
                        if active_axes[0] { t_max[0] + ((rem[0] - 1) as f32) * inv_dir[0] } else { 1.0e30 };
                    let ty_exit =
                        if active_axes[1] { t_max[1] + ((rem[1] - 1) as f32) * inv_dir[1] } else { 1.0e30 };
                    let tz_exit =
                        if active_axes[2] { t_max[2] + ((rem[2] - 1) as f32) * inv_dir[2] } else { 1.0e30 };
                    let t_exit = tx_exit.min(ty_exit.min(tz_exit));
                    let tie_eps = 1.0e-5;
                    let abs_d = [dir[0].abs(), dir[1].abs(), dir[2].abs()];
                    let sx = macro_axis_steps(
                        active_axes[0],
                        rem[0],
                        t_max[0],
                        inv_dir[0],
                        abs_d[0],
                        t_exit,
                        tie_eps,
                    );
                    let sy = macro_axis_steps(
                        active_axes[1],
                        rem[1],
                        t_max[1],
                        inv_dir[1],
                        abs_d[1],
                        t_exit,
                        tie_eps,
                    );
                    let sz = macro_axis_steps(
                        active_axes[2],
                        rem[2],
                        t_max[2],
                        inv_dir[2],
                        abs_d[2],
                        t_exit,
                        tie_eps,
                    );
                    let dda_steps = macro_dda_steps([sx, sy, sz], t_max, inv_dir, abs_d, tie_eps);
                    if dda_steps > 0
                        && (logical_steps + dda_steps <= max_steps)
                        && (k == 2 || level_steps + dda_steps <= max_level_steps)
                    {
                        if sx > 0 {
                            idx[0] += step_dir[0] * sx;
                            t_max[0] += (sx as f32) * inv_dir[0];
                        }
                        if sy > 0 {
                            idx[1] += step_dir[1] * sy;
                            t_max[1] += (sy as f32) * inv_dir[1];
                        }
                        if sz > 0 {
                            idx[2] += step_dir[2] * sz;
                            t_max[2] += (sz as f32) * inv_dir[2];
                        }
                        t_blocks = t_exit;
                        level_steps += dda_steps;
                        logical_steps += dda_steps;
                        skipped_macro = true;
                    }
                }
                if !skipped_macro {
                    let along_normal = (idx[0] - self_block[0]) as f32 * normal[0]
                        + (idx[1] - self_block[1]) as f32 * normal[1]
                        + (idx[2] - self_block[2]) as f32 * normal[2];
                    let skip_self = !zero_offset && along_normal <= 0.5;
                    if !skip_self && occ_get(k, idx, toroid) {
                        return (1.0 - edge_fade, loop_iters);
                    }
                }
            }
            if skipped_macro {
                continue;
            }
            if out_of_bounds || (k < 2 && level_steps >= max_level_steps) {
                k += 1;
                if k >= SUN_SHADOW_LEVELS {
                    return (1.0, loop_iters);
                }
                let adv = t_blocks * block_m + 0.02 * block_m;
                p_cur = [p_cur[0] + dir[0] * adv, p_cur[1] + dir[1] * adv, p_cur[2] + dir[2] * adv];
                block_m = uniform.frac_scale[k][3];
                toroid = unpack_toroid(uniform.base_toroid[k][3]);
                (idx, self_block, t_max) = init_dda(k, p_cur);
                t_blocks = 0.0;
                level_steps = 0;
                logical_steps += 1;
                continue;
            }
            let t_next = t_max[0].min(t_max[1]).min(t_max[2]);
            let tie_eps = 1.0e-5;
            for a in 0..3 {
                if active_axes[a] && t_max[a] <= t_next + tie_eps {
                    idx[a] += step_dir[a];
                    t_max[a] += inv_dir[a];
                }
            }
            t_blocks = t_next;
            level_steps += 1;
            logical_steps += 1;
        }
        (1.0, loop_iters)
    }
}

#[allow(clippy::too_many_arguments)]
fn macro_pair_ties(
    sa: i32,
    ta: f32,
    da: f32,
    abs_da: f32,
    sb: i32,
    tb: f32,
    db: f32,
    abs_db: f32,
    tie_eps: f32,
) -> i32 {
    if sa <= 0 || sb <= 0 {
        return 0;
    }
    if (ta - tb).abs() <= tie_eps && (da - db).abs() * (sa.max(sb) as f32) <= tie_eps {
        return sa.min(sb);
    }
    if sa == 1 {
        let j = ((ta - tb) * abs_db).round() as i32;
        return i32::from(j >= 0 && j < sb && (ta - (tb + (j as f32) * db)).abs() <= tie_eps);
    }
    if sb == 1 {
        let i = ((tb - ta) * abs_da).round() as i32;
        return i32::from(i >= 0 && i < sa && ((ta + (i as f32) * da) - tb).abs() <= tie_eps);
    }
    let mut ties = 0;
    for i in 0..sa {
        let t = ta + (i as f32) * da;
        let j = ((t - tb) * abs_db).round() as i32;
        if j >= 0 && j < sb && (t - (tb + (j as f32) * db)).abs() <= tie_eps {
            ties += 1;
        }
    }
    ties
}

fn macro_yz_extra_ties(
    s: [i32; 3],
    t_max: [f32; 3],
    inv_dir: [f32; 3],
    abs_d: [f32; 3],
    tie_eps: f32,
) -> i32 {
    let [sx, sy, sz] = s;
    if sy <= 0 || sz <= 0 {
        return 0;
    }
    if sx > 0
        && (t_max[0] - t_max[1]).abs() <= tie_eps
        && (inv_dir[0] - inv_dir[1]).abs() * (sx.max(sy) as f32) <= tie_eps
    {
        return 0;
    }
    if (t_max[1] - t_max[2]).abs() <= tie_eps
        && (inv_dir[1] - inv_dir[2]).abs() * (sy.max(sz) as f32) <= tie_eps
        && sx == 0
    {
        return sy.min(sz);
    }
    let tied_x_at = |t: f32| -> bool {
        if sx <= 0 {
            return false;
        }
        let jx = ((t - t_max[0]) * abs_d[0]).round() as i32;
        jx >= 0 && jx < sx && (t - (t_max[0] + (jx as f32) * inv_dir[0])).abs() <= tie_eps
    };
    if sy == 1 {
        let t = t_max[1];
        let jz = ((t - t_max[2]) * abs_d[2]).round() as i32;
        if jz >= 0 && jz < sz && (t - (t_max[2] + (jz as f32) * inv_dir[2])).abs() <= tie_eps {
            return i32::from(!tied_x_at(t));
        }
        return 0;
    }
    if sz == 1 {
        let t = t_max[2];
        let i = ((t - t_max[1]) * abs_d[1]).round() as i32;
        if i >= 0 && i < sy && ((t_max[1] + (i as f32) * inv_dir[1]) - t).abs() <= tie_eps {
            return i32::from(!tied_x_at(t));
        }
        return 0;
    }
    let mut ties = 0;
    for i in 0..sy {
        let t = t_max[1] + (i as f32) * inv_dir[1];
        let jz = ((t - t_max[2]) * abs_d[2]).round() as i32;
        if jz >= 0 && jz < sz && (t - (t_max[2] + (jz as f32) * inv_dir[2])).abs() <= tie_eps && !tied_x_at(t)
        {
            ties += 1;
        }
    }
    ties
}

fn macro_dda_steps(s: [i32; 3], t_max: [f32; 3], inv_dir: [f32; 3], abs_d: [f32; 3], tie_eps: f32) -> u32 {
    let raw = s[0] + s[1] + s[2];
    let active_cnt = usize::from(s[0] > 0) + usize::from(s[1] > 0) + usize::from(s[2] > 0);
    if active_cnt <= 1 {
        return raw.max(0) as u32;
    }
    let t_xy =
        macro_pair_ties(s[0], t_max[0], inv_dir[0], abs_d[0], s[1], t_max[1], inv_dir[1], abs_d[1], tie_eps);
    let t_xz =
        macro_pair_ties(s[0], t_max[0], inv_dir[0], abs_d[0], s[2], t_max[2], inv_dir[2], abs_d[2], tie_eps);
    let t_yz = macro_yz_extra_ties(s, t_max, inv_dir, abs_d, tie_eps);
    (raw - t_xy - t_xz - t_yz).max(1) as u32
}

fn macro_axis_steps(
    active: bool,
    rem: i32,
    tmax: f32,
    inv_d: f32,
    abs_d: f32,
    t_exit: f32,
    tie_eps: f32,
) -> i32 {
    if !active || tmax > t_exit + tie_eps {
        return 0;
    }
    let mut s = (((t_exit + tie_eps - tmax) * abs_d).floor() as i32 + 1).min(rem);
    if s < rem && (tmax + (s as f32) * inv_d) <= t_exit + tie_eps {
        s += 1;
    }
    if s > 0 && (tmax + ((s - 1) as f32) * inv_d) > t_exit + tie_eps {
        s -= 1;
    }
    s
}

fn mark_macro_box(dirty_wx: &mut [u8; 1024], b: Box3) {
    if (0..3).any(|a| b.hi[a] <= b.lo[a]) {
        return;
    }
    let w_i64 = i64::from(WINDOW);
    let mask_i64 = w_i64 - 1;
    let len_x = (b.hi[0] - b.lo[0]).min(w_i64) as usize;
    let len_y = (b.hi[1] - b.lo[1]).min(w_i64);
    let len_z = (b.hi[2] - b.lo[2]).min(w_i64);
    let x0 = (b.lo[0] & mask_i64) as usize;
    let mut wx_mask = 0u8;
    if x0 + len_x <= WINDOW as usize {
        let w0 = x0 >> 5;
        let w1 = (x0 + len_x - 1) >> 5;
        for w in w0..=w1 {
            wx_mask |= 1u8 << w;
        }
    } else {
        let w0 = x0 >> 5;
        let w1 = (x0 + len_x - WINDOW as usize - 1) >> 5;
        for w in w0..8 {
            wx_mask |= 1u8 << w;
        }
        for w in 0..=w1 {
            wx_mask |= 1u8 << w;
        }
    }
    let mut my_mask = 0u32;
    for dy in 0..len_y {
        let y = ((b.lo[1] + dy) & mask_i64) as usize;
        my_mask |= 1u32 << (y >> 3);
    }
    let mut mz_mask = 0u32;
    for dz in 0..len_z {
        let z = ((b.lo[2] + dz) & mask_i64) as usize;
        mz_mask |= 1u32 << (z >> 3);
    }
    let mut mzs = mz_mask;
    while mzs != 0 {
        let mz = mzs.trailing_zeros() as usize;
        mzs &= mzs - 1;
        let row_base = mz * 32;
        let mut mys = my_mask;
        while mys != 0 {
            let my = mys.trailing_zeros() as usize;
            mys &= mys - 1;
            dirty_wx[row_base + my] |= wx_mask;
        }
    }
}

fn rebuild_dirty_macro_slabs(
    words: &[u32],
    dirty_z: [u64; 4],
    dirty_wx: &mut [u8; 1024],
    macro_words: &mut [u32; SUN_MACRO_WORDS_PER_LEVEL as usize],
) {
    const WORDS_PER_ROW: usize = WINDOW as usize / 32;
    const Z_SLICE_WORDS: usize = (WINDOW as usize) * WORDS_PER_ROW;
    for mz in 0..32usize {
        let z_mask = (dirty_z[mz >> 3] >> ((mz & 7) * 8)) & 0xFF;
        let m_base = mz * 32;
        if z_mask == 0 {
            dirty_wx[m_base..m_base + 32].fill(0);
            continue;
        }
        let z0 = mz * 8;
        for my in 0..32usize {
            let mut wx_mask = dirty_wx[m_base + my];
            if wx_mask == 0 {
                continue;
            }
            dirty_wx[m_base + my] = 0;
            let y0 = my * 8;
            let mut m_word = macro_words[m_base + my];
            while wx_mask != 0 {
                let wx = wx_mask.trailing_zeros() as usize;
                wx_mask &= wx_mask - 1;
                let mut acc = 0u32;
                for dz in 0..8usize {
                    let z_off = (z0 + dz) * Z_SLICE_WORDS + y0 * WORDS_PER_ROW + wx;
                    for dy in 0..8usize {
                        acc |= words[z_off + dy * WORDS_PER_ROW];
                    }
                }
                let mut nibble = 0u32;
                if acc != 0 {
                    for lane in 0..4usize {
                        if ((acc >> (lane * 8)) & 0xFF) != 0 {
                            nibble |= 1u32 << lane;
                        }
                    }
                }
                let shift = wx * 4;
                m_word = (m_word & !(0xFu32 << shift)) | (nibble << shift);
            }
            macro_words[m_base + my] = m_word;
        }
    }
}

fn chunk_clipped_box(key: ChunkKey, shift: u32, box_blocks: Box3) -> Option<Box3> {
    let vox_lo = [key.x * 32, key.y * 32, key.z * 32];
    let vox_hi = [vox_lo[0] + 32, vox_lo[1] + 32, vox_lo[2] + 32];
    let lo = [0, 1, 2].map(|a| (vox_lo[a] >> shift).max(box_blocks.lo[a]));
    let hi = [0, 1, 2].map(|a| (((vox_hi[a] - 1) >> shift) + 1).min(box_blocks.hi[a]));
    (0..3).all(|a| hi[a] > lo[a]).then_some(Box3 { lo, hi })
}

fn brick_clipped_box(level: u8, key: ChunkKey, shift: u32, box_blocks: Box3) -> Option<Box3> {
    let side_vox = 32i64 << level;
    let vox_lo = [key.x * side_vox, key.y * side_vox, key.z * side_vox];
    let vox_hi = [vox_lo[0] + side_vox, vox_lo[1] + side_vox, vox_lo[2] + side_vox];
    let lo = [0, 1, 2].map(|a| (vox_lo[a] >> shift).max(box_blocks.lo[a]));
    let hi = [0, 1, 2].map(|a| (((vox_hi[a] - 1) >> shift) + 1).min(box_blocks.hi[a]));
    (0..3).all(|a| hi[a] > lo[a]).then_some(Box3 { lo, hi })
}

fn chunk_overlaps_box(key: ChunkKey, shift: u32, box_blocks: Box3) -> bool {
    let vox_lo = [key.x * 32, key.y * 32, key.z * 32];
    let vox_hi = [vox_lo[0] + 32, vox_lo[1] + 32, vox_lo[2] + 32];
    (0..3).all(|a| {
        let blo = vox_lo[a] >> shift;
        let bhi = ((vox_hi[a] - 1) >> shift) + 1;
        bhi > box_blocks.lo[a] && blo < box_blocks.hi[a]
    })
}

fn brick_overlaps_box(level: u8, key: ChunkKey, shift: u32, box_blocks: Box3) -> bool {
    let side_vox = 32i64 << level;
    let vox_lo = [key.x * side_vox, key.y * side_vox, key.z * side_vox];
    let vox_hi = [vox_lo[0] + side_vox, vox_lo[1] + side_vox, vox_lo[2] + side_vox];
    (0..3).all(|a| {
        let blo = vox_lo[a] >> shift;
        let bhi = ((vox_hi[a] - 1) >> shift) + 1;
        bhi > box_blocks.lo[a] && blo < box_blocks.hi[a]
    })
}

type ChunkXyBuckets = FastHashMap<(i64, i64), Vec<(ChunkKey, Arc<ChunkCells>)>>;
type BrickXyBuckets = FastHashMap<(i64, i64), Vec<(ChunkKey, Arc<Brick>)>>;

#[derive(Default)]
struct StampLookup {
    covered_l0: FastHashSet<ChunkKey>,
    has_finer: FastHashSet<(u8, ChunkKey)>,
    chunk_xy: ChunkXyBuckets,
    brick_xy_by_level: Vec<BrickXyBuckets>,
    brick_counts: Vec<usize>,
    max_brick_level: u8,
}

impl StampLookup {
    fn build(frame: &WorldFrame, omit_coarse_bricks: bool) -> Self {
        let mut covered_l0: FastHashSet<ChunkKey> = FastHashSet::default();
        covered_l0.reserve(frame.chunks.len() + frame.empty.len());
        let mut has_finer: FastHashSet<(u8, ChunkKey)> = FastHashSet::default();
        let max_brick_level =
            if omit_coarse_bricks { 0 } else { frame.bricks.keys().map(|&(l, _)| l).max().unwrap_or(0) };
        if max_brick_level > 0 {
            has_finer.reserve(frame.chunks.len() + frame.bricks.len());
        }
        let mut chunk_xy = ChunkXyBuckets::default();
        for (&ck, cells) in frame.chunks.iter() {
            covered_l0.insert(ck);
            chunk_xy.entry((ck.x, ck.y)).or_default().push((ck, Arc::clone(cells)));
            for lvl in 1..=max_brick_level {
                has_finer.insert((lvl, ancestor(0, ck, lvl)));
            }
        }
        for &(l, k) in &frame.empty {
            if l == 0 {
                covered_l0.insert(k);
                for lvl in 1..=max_brick_level {
                    has_finer.insert((lvl, ancestor(0, k, lvl)));
                }
            }
        }
        let n_levels = usize::from(max_brick_level) + 1;
        let mut brick_xy_by_level: Vec<BrickXyBuckets> =
            (0..n_levels).map(|_| BrickXyBuckets::default()).collect();
        let mut brick_counts = vec![0usize; n_levels];
        if !omit_coarse_bricks && max_brick_level > 0 {
            for (&(lvl, bk), brick) in frame.bricks.iter() {
                if lvl > 0 && lvl <= max_brick_level {
                    brick_counts[usize::from(lvl)] += 1;
                    brick_xy_by_level[usize::from(lvl)]
                        .entry((bk.x, bk.y))
                        .or_default()
                        .push((bk, Arc::clone(brick)));
                }
            }
        }
        Self { covered_l0, has_finer, chunk_xy, brick_xy_by_level, brick_counts, max_brick_level }
    }
}

fn frame_occ_fingerprint(frame: &WorldFrame, omit_coarse_bricks: bool) -> u64 {
    let mut h = KeyHasher::default();
    frame.chunks.len().hash(&mut h);
    frame.bricks.len().hash(&mut h);
    frame.empty.len().hash(&mut h);
    for (&ck, c) in frame.chunks.iter() {
        ck.hash(&mut h);
        (Arc::as_ptr(c) as usize).hash(&mut h);
    }
    if !omit_coarse_bricks {
        for (&(lvl, bk), b) in frame.bricks.iter() {
            lvl.hash(&mut h);
            bk.hash(&mut h);
            (Arc::as_ptr(b) as usize).hash(&mut h);
        }
    }
    // `frame.empty` is a `HashSet` (random iteration order): combine with order-independent XOR.
    let mut empty_xor = 0u64;
    for &(l, k) in &frame.empty {
        let mut eh = KeyHasher::default();
        l.hash(&mut eh);
        k.hash(&mut eh);
        empty_xor ^= eh.finish();
    }
    empty_xor.hash(&mut h);
    h.finish()
}

enum ChunkBitStamp {
    S4(u8),
    S3(u64),
    S2([u8; 64]),
    S1(Box<[u16; 256]>),
    S0(Box<[u32; 1024]>),
}

impl ChunkBitStamp {
    fn build(cells: &ChunkCells, eff_shift: u32) -> Self {
        match eff_shift {
            4 => {
                let mut mask = 0u8;
                for leaf in &cells.leaves {
                    let p = morton::decode(leaf.key);
                    let side = 1u32 << leaf.level;
                    let lx0 = p[0] >> 4;
                    let lx1 = ((p[0] + side - 1) >> 4) + 1;
                    let ly0 = p[1] >> 4;
                    let ly1 = ((p[1] + side - 1) >> 4) + 1;
                    let lz0 = p[2] >> 4;
                    let lz1 = ((p[2] + side - 1) >> 4) + 1;
                    let x_bits = (!0u8 >> (8 - (lx1 - lx0))) << lx0;
                    for lz in lz0..lz1 {
                        for ly in ly0..ly1 {
                            mask |= x_bits << ((lz * 2 + ly) * 2);
                        }
                    }
                }
                Self::S4(mask)
            }
            3 => {
                let mut mask = 0u64;
                for leaf in &cells.leaves {
                    let p = morton::decode(leaf.key);
                    let side = 1u32 << leaf.level;
                    let lx0 = p[0] >> 3;
                    let lx1 = ((p[0] + side - 1) >> 3) + 1;
                    let ly0 = p[1] >> 3;
                    let ly1 = ((p[1] + side - 1) >> 3) + 1;
                    let lz0 = p[2] >> 3;
                    let lz1 = ((p[2] + side - 1) >> 3) + 1;
                    let x_bits = u64::from((!0u32 >> (32 - (lx1 - lx0))) << lx0);
                    for lz in lz0..lz1 {
                        for ly in ly0..ly1 {
                            mask |= x_bits << ((lz * 4 + ly) * 4);
                        }
                    }
                }
                Self::S3(mask)
            }
            2 => {
                let mut rows = [0u8; 64];
                for leaf in &cells.leaves {
                    let p = morton::decode(leaf.key);
                    let side = 1u32 << leaf.level;
                    let lx0 = p[0] >> 2;
                    let lx1 = ((p[0] + side - 1) >> 2) + 1;
                    let ly0 = p[1] >> 2;
                    let ly1 = ((p[1] + side - 1) >> 2) + 1;
                    let lz0 = p[2] >> 2;
                    let lz1 = ((p[2] + side - 1) >> 2) + 1;
                    let x_bits = (!0u8 >> (8 - (lx1 - lx0))) << lx0;
                    for lz in lz0..lz1 {
                        let base = (lz * 8) as usize;
                        for ly in ly0..ly1 {
                            rows[base + ly as usize] |= x_bits;
                        }
                    }
                }
                Self::S2(rows)
            }
            1 => {
                let mut rows = Box::new([0u16; 256]);
                for leaf in &cells.leaves {
                    let p = morton::decode(leaf.key);
                    let side = 1u32 << leaf.level;
                    let lx0 = p[0] >> 1;
                    let lx1 = ((p[0] + side - 1) >> 1) + 1;
                    let ly0 = p[1] >> 1;
                    let ly1 = ((p[1] + side - 1) >> 1) + 1;
                    let lz0 = p[2] >> 1;
                    let lz1 = ((p[2] + side - 1) >> 1) + 1;
                    let x_bits = (!0u16 >> (16 - (lx1 - lx0))) << lx0;
                    for lz in lz0..lz1 {
                        let base = (lz * 16) as usize;
                        for ly in ly0..ly1 {
                            rows[base + ly as usize] |= x_bits;
                        }
                    }
                }
                Self::S1(rows)
            }
            _ => {
                let mut rows = Box::new([0u32; 1024]);
                for leaf in &cells.leaves {
                    let p = morton::decode(leaf.key);
                    let side = 1u32 << leaf.level;
                    let lx0 = p[0];
                    let lx1 = p[0] + side;
                    let ly0 = p[1];
                    let ly1 = p[1] + side;
                    let lz0 = p[2];
                    let lz1 = p[2] + side;
                    let x_bits = (!0u32 >> (32 - (lx1 - lx0))) << lx0;
                    for lz in lz0..lz1 {
                        let base = (lz * 32) as usize;
                        for ly in ly0..ly1 {
                            rows[base + ly as usize] |= x_bits;
                        }
                    }
                }
                Self::S0(rows)
            }
        }
    }

    fn as_s0_words(&self) -> Option<&[u32; 1024]> {
        match self {
            Self::S0(w) => Some(w),
            _ => None,
        }
    }

    fn stamp_clipped(&self, grid: &mut BlockGrid, clip: Box3, base_b: [i64; 3], n: i64) {
        let lx0 = (clip.lo[0] - base_b[0]).max(0);
        let lx1 = (clip.hi[0] - base_b[0]).min(n);
        if lx1 <= lx0 {
            return;
        }
        let ly0 = (clip.lo[1] - base_b[1]).max(0);
        let ly1 = (clip.hi[1] - base_b[1]).min(n);
        if ly1 <= ly0 {
            return;
        }
        let lz0 = (clip.lo[2] - base_b[2]).max(0);
        let lz1 = (clip.hi[2] - base_b[2]).min(n);
        if lz1 <= lz0 {
            return;
        }
        let local_x_mask = (!0u32 >> (32 - (lx1 - lx0) as u32)) << (lx0 as u32);
        let word_bit_off = (base_b[0] & 31) as u32;
        match self {
            Self::S4(mask) => {
                let m = u32::from(*mask);
                for lz in lz0..lz1 {
                    for ly in ly0..ly1 {
                        let row = ((m >> ((lz * 2 + ly) * 2)) & 0b11) & local_x_mask;
                        if row != 0 {
                            grid.set_word_mask(
                                base_b[0],
                                base_b[1] + ly,
                                base_b[2] + lz,
                                row << word_bit_off,
                            );
                        }
                    }
                }
            }
            Self::S3(mask) => {
                for lz in lz0..lz1 {
                    for ly in ly0..ly1 {
                        let row = (((*mask >> ((lz * 4 + ly) * 4)) & 0b1111) as u32) & local_x_mask;
                        if row != 0 {
                            grid.set_word_mask(
                                base_b[0],
                                base_b[1] + ly,
                                base_b[2] + lz,
                                row << word_bit_off,
                            );
                        }
                    }
                }
            }
            Self::S2(rows) => {
                for lz in lz0..lz1 {
                    let base = (lz as usize) * 8;
                    for ly in ly0..ly1 {
                        let row = u32::from(rows[base + ly as usize]) & local_x_mask;
                        if row != 0 {
                            grid.set_word_mask(
                                base_b[0],
                                base_b[1] + ly,
                                base_b[2] + lz,
                                row << word_bit_off,
                            );
                        }
                    }
                }
            }
            Self::S1(rows) => {
                for lz in lz0..lz1 {
                    let base = (lz as usize) * 16;
                    for ly in ly0..ly1 {
                        let row = u32::from(rows[base + ly as usize]) & local_x_mask;
                        if row != 0 {
                            grid.set_word_mask(
                                base_b[0],
                                base_b[1] + ly,
                                base_b[2] + lz,
                                row << word_bit_off,
                            );
                        }
                    }
                }
            }
            Self::S0(rows) => {
                stamp_s0_words(grid, clip, base_b, rows.as_slice());
            }
        }
    }

    fn from_s0_bits(words: &[u32], eff_shift: u32) -> Self {
        match eff_shift {
            4 => {
                let mut mask = 0u8;
                for lz in 0..2u32 {
                    let z0 = (lz * 16) as usize;
                    for ly in 0..2u32 {
                        let y0 = (ly * 16) as usize;
                        let mut combined = 0u32;
                        for dz in 0..16 {
                            let row_base = (z0 + dz) * 32 + y0;
                            for dy in 0..16 {
                                combined |= words[row_base + dy];
                            }
                        }
                        let mut x_bits = 0u8;
                        if (combined & 0x0000_FFFF) != 0 {
                            x_bits |= 1;
                        }
                        if (combined >> 16) != 0 {
                            x_bits |= 2;
                        }
                        mask |= x_bits << ((lz * 2 + ly) * 2);
                    }
                }
                Self::S4(mask)
            }
            3 => {
                let mut mask = 0u64;
                for lz in 0..4u32 {
                    let z0 = (lz * 8) as usize;
                    for ly in 0..4u32 {
                        let y0 = (ly * 8) as usize;
                        let mut combined = 0u32;
                        for dz in 0..8 {
                            let row_base = (z0 + dz) * 32 + y0;
                            for dy in 0..8 {
                                combined |= words[row_base + dy];
                            }
                        }
                        let mut x_bits = 0u64;
                        for kx in 0..4 {
                            if ((combined >> (kx * 8)) & 0xFF) != 0 {
                                x_bits |= 1u64 << kx;
                            }
                        }
                        mask |= x_bits << ((lz * 4 + ly) * 4);
                    }
                }
                Self::S3(mask)
            }
            2 => {
                let mut rows = [0u8; 64];
                for lz in 0..8usize {
                    let z0 = lz * 4;
                    let out_base = lz * 8;
                    for ly in 0..8usize {
                        let y0 = ly * 4;
                        let mut combined = 0u32;
                        for dz in 0..4 {
                            let row_base = (z0 + dz) * 32 + y0;
                            combined |= words[row_base]
                                | words[row_base + 1]
                                | words[row_base + 2]
                                | words[row_base + 3];
                        }
                        if combined != 0 {
                            let mut w = combined | (combined >> 1);
                            w = (w | (w >> 2)) & 0x1111_1111;
                            w |= w >> 3;
                            w &= 0x0303_0303;
                            w |= w >> 6;
                            w &= 0x000F_000F;
                            w |= w >> 12;
                            rows[out_base + ly] = (w & 0xFF) as u8;
                        }
                    }
                }
                Self::S2(rows)
            }
            1 => {
                let mut rows = Box::new([0u16; 256]);
                for lz in 0..16usize {
                    let z0 = lz * 2;
                    let out_base = lz * 16;
                    for ly in 0..16usize {
                        let y0 = ly * 2;
                        let r0 = (z0) * 32 + y0;
                        let r1 = (z0 + 1) * 32 + y0;
                        let combined = words[r0] | words[r0 + 1] | words[r1] | words[r1 + 1];
                        if combined != 0 {
                            let mut x = (combined | (combined >> 1)) & 0x5555_5555;
                            x = (x | (x >> 1)) & 0x3333_3333;
                            x = (x | (x >> 2)) & 0x0F0F_0F0F;
                            x = (x | (x >> 4)) & 0x00FF_00FF;
                            rows[out_base + ly] = ((x | (x >> 8)) & 0xFFFF) as u16;
                        }
                    }
                }
                Self::S1(rows)
            }
            _ => {
                let mut rows = Box::new([0u32; 1024]);
                rows.copy_from_slice(&words[..1024]);
                Self::S0(rows)
            }
        }
    }
}

fn stamp_s0_words(grid: &mut BlockGrid, clip: Box3, base_b: [i64; 3], rows: &[u32]) {
    let lx0 = (clip.lo[0] - base_b[0]).max(0);
    let lx1 = (clip.hi[0] - base_b[0]).min(32);
    if lx1 <= lx0 {
        return;
    }
    let ly0 = (clip.lo[1] - base_b[1]).max(0);
    let ly1 = (clip.hi[1] - base_b[1]).min(32);
    if ly1 <= ly0 {
        return;
    }
    let lz0 = (clip.lo[2] - base_b[2]).max(0);
    let lz1 = (clip.hi[2] - base_b[2]).min(32);
    if lz1 <= lz0 {
        return;
    }
    let local_x_mask = (!0u32 >> (32 - (lx1 - lx0) as u32)) << (lx0 as u32);
    for lz in lz0..lz1 {
        let base = (lz as usize) * 32;
        for ly in ly0..ly1 {
            let row = rows[base + ly as usize] & local_x_mask;
            if row != 0 {
                grid.set_word_mask(base_b[0], base_b[1] + ly, base_b[2] + lz, row);
            }
        }
    }
}

fn purge_stamp_ptr(stamp_cache: &mut FastHashMap<(usize, u32), ChunkBitStamp>, ptr: usize) {
    for shift in 0..=4u32 {
        stamp_cache.remove(&(ptr, shift));
    }
}

fn stamp_boxes(
    grid: &mut BlockGrid,
    boxes: &[Box3],
    frame: &WorldFrame,
    omit_coarse_bricks: bool,
    lookup: &StampLookup,
    stamp_cache: &mut FastHashMap<(usize, u32), ChunkBitStamp>,
) {
    let Some(union) = boxes.iter().copied().reduce(|a, b| Box3 {
        lo: [0, 1, 2].map(|d| a.lo[d].min(b.lo[d])),
        hi: [0, 1, 2].map(|d| a.hi[d].max(b.hi[d])),
    }) else {
        return;
    };
    let shift = grid.level();
    let vox_lo = union.lo.map(|c| c << shift);
    let vox_hi = union.hi.map(|c| c << shift);
    if !frame.chunks.is_empty() && (0..3).all(|a| vox_hi[a] > vox_lo[a]) {
        let k_lo = vox_lo.map(|c| c.div_euclid(32));
        let k_hi = vox_hi.map(|c| (c - 1).div_euclid(32));
        let xy_area = (k_hi[0] - k_lo[0] + 1).saturating_mul(k_hi[1] - k_lo[1] + 1);
        if xy_area >= 0 && (xy_area as usize) <= frame.chunks.len() {
            for cx in k_lo[0]..=k_hi[0] {
                for cy in k_lo[1]..=k_hi[1] {
                    if let Some(col) = lookup.chunk_xy.get(&(cx, cy)) {
                        for (ck, cells) in col {
                            if ck.z < k_lo[2] || ck.z > k_hi[2] {
                                continue;
                            }
                            for &b in boxes {
                                if chunk_overlaps_box(*ck, shift, b) {
                                    stamp_chunk(grid, b, *ck, cells, stamp_cache);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (&ck, cells) in frame.chunks.iter() {
                if !chunk_overlaps_box(ck, shift, union) {
                    continue;
                }
                for &b in boxes {
                    if chunk_overlaps_box(ck, shift, b) {
                        stamp_chunk(grid, b, ck, cells, stamp_cache);
                    }
                }
            }
        }
    }
    if !omit_coarse_bricks && (0..3).all(|a| vox_hi[a] > vox_lo[a]) {
        for lvl in 1u8..=lookup.max_brick_level {
            let count = lookup.brick_counts[usize::from(lvl)];
            if count == 0 {
                continue;
            }
            let side_vox = 32i64 << lvl;
            let b_lo = vox_lo.map(|c| c.div_euclid(side_vox));
            let b_hi = vox_hi.map(|c| (c - 1).div_euclid(side_vox));
            let xy_area = (b_hi[0] - b_lo[0] + 1).saturating_mul(b_hi[1] - b_lo[1] + 1);
            let by_xy = &lookup.brick_xy_by_level[usize::from(lvl)];
            if xy_area >= 0 && (xy_area as usize) <= count {
                for bx in b_lo[0]..=b_hi[0] {
                    for by in b_lo[1]..=b_hi[1] {
                        if let Some(col) = by_xy.get(&(bx, by)) {
                            for (bk, brick) in col {
                                if bk.z < b_lo[2] || bk.z > b_hi[2] {
                                    continue;
                                }
                                for &b in boxes {
                                    if brick_overlaps_box(lvl, *bk, shift, b) {
                                        stamp_brick(grid, b, lvl, *bk, brick, lookup, stamp_cache);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for col in by_xy.values() {
                    for (bk, brick) in col {
                        if !brick_overlaps_box(lvl, *bk, shift, union) {
                            continue;
                        }
                        for &b in boxes {
                            if brick_overlaps_box(lvl, *bk, shift, b) {
                                stamp_brick(grid, b, lvl, *bk, brick, lookup, stamp_cache);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn stamp_leaves(grid: &mut BlockGrid, clip: Box3, origin_vox: [i64; 3], scale_log2: u32, cells: &ChunkCells) {
    let s = grid.level();
    for leaf in &cells.leaves {
        let p = morton::decode(leaf.key);
        let side_vox = 1i64 << (u32::from(leaf.level) + scale_log2);
        let mut blo = [0i64; 3];
        let mut bhi = [0i64; 3];
        let mut visible = true;
        for a in 0..3 {
            let vlo = origin_vox[a] + (i64::from(p[a]) << scale_log2);
            let vhi = vlo + side_vox;
            blo[a] = (vlo >> s).max(clip.lo[a]);
            bhi[a] = (((vhi - 1) >> s) + 1).min(clip.hi[a]);
            if bhi[a] <= blo[a] {
                visible = false;
                break;
            }
        }
        if visible {
            if blo[0] + 1 == bhi[0] && blo[1] + 1 == bhi[1] && blo[2] + 1 == bhi[2] {
                grid.set(blo, true);
            } else {
                grid.set_box(blo, bhi);
            }
        }
    }
}

fn stamp_cells_cached(
    grid: &mut BlockGrid,
    clip: Box3,
    origin_vox: [i64; 3],
    scale_log2: u32,
    cells: &ChunkCells,
    cells_ptr: usize,
    stamp_cache: &mut FastHashMap<(usize, u32), ChunkBitStamp>,
) {
    if cells.leaves.is_empty() {
        return;
    }
    let s = grid.level();
    if s >= scale_log2 + 5 {
        let b = origin_vox.map(|v| v >> s);
        if (0..3).all(|a| b[a] >= clip.lo[a] && b[a] < clip.hi[a]) {
            grid.set(b, true);
        }
        return;
    }
    if s >= scale_log2 {
        let eff_shift = s - scale_log2;
        let n = 32i64 >> eff_shift;
        let base_b = origin_vox.map(|v| v >> s);
        let entry = stamp_cache
            .entry((cells_ptr, eff_shift))
            .or_insert_with(|| ChunkBitStamp::build(cells, eff_shift));
        entry.stamp_clipped(grid, clip, base_b, n);
        return;
    }
    stamp_leaves(grid, clip, origin_vox, scale_log2, cells);
}

fn stamp_chunk(
    grid: &mut BlockGrid,
    clip: Box3,
    key: ChunkKey,
    cells: &Arc<ChunkCells>,
    stamp_cache: &mut FastHashMap<(usize, u32), ChunkBitStamp>,
) {
    let origin_vox = [key.x * 32, key.y * 32, key.z * 32];
    stamp_cells_cached(grid, clip, origin_vox, 0, cells, Arc::as_ptr(cells) as usize, stamp_cache);
}

fn brick_cell_words<'a>(
    brick: &'a Brick,
    stamp_cache: &'a mut FastHashMap<(usize, u32), ChunkBitStamp>,
) -> Option<&'a [u32]> {
    // Prefer pre-computed 32^3 occupancy bits (populated by both `CoarseBrick::to_brick()` in
    // PR #513 and `Brick::of_chunk`/`brick_of_pieces`) to skip decoding `brick.cells.leaves`.
    if brick.mask != 0 && brick.bits.len() >= 1024 {
        return Some(&brick.bits[..1024]);
    }
    if !brick.cells.leaves.is_empty() {
        let ptr = (&raw const brick.cells) as usize;
        let stamp = stamp_cache.entry((ptr, 0)).or_insert_with(|| ChunkBitStamp::build(&brick.cells, 0));
        return stamp.as_s0_words().map(|w| w.as_slice());
    }
    None
}

fn stamp_brick(
    grid: &mut BlockGrid,
    clip: Box3,
    brick_level: u8,
    key: ChunkKey,
    brick: &Arc<Brick>,
    lookup: &StampLookup,
    stamp_cache: &mut FastHashMap<(usize, u32), ChunkBitStamp>,
) {
    let s = grid.level();
    let scale_log2 = u32::from(brick_level);
    let side_vox = 32i64 << scale_log2;
    let origin_vox = [key.x * side_vox, key.y * side_vox, key.z * side_vox];
    let has_finer = scale_log2 > s && lookup.has_finer.contains(&(brick_level, key));
    if !has_finer {
        if brick.mask != 0 && brick.bits.len() >= 1024 {
            if s >= scale_log2 + 5 {
                let b = origin_vox.map(|v| v >> s);
                if (0..3).all(|a| b[a] >= clip.lo[a] && b[a] < clip.hi[a]) {
                    grid.set(b, true);
                }
                return;
            }
            if s == scale_log2 {
                stamp_s0_words(grid, clip, origin_vox.map(|v| v >> s), &brick.bits[..1024]);
                return;
            }
            if s > scale_log2 {
                let eff_shift = s - scale_log2;
                let n = 32i64 >> eff_shift;
                let base_b = origin_vox.map(|v| v >> s);
                let ptr = Arc::as_ptr(brick) as usize;
                let entry = stamp_cache
                    .entry((ptr, eff_shift))
                    .or_insert_with(|| ChunkBitStamp::from_s0_bits(&brick.bits[..1024], eff_shift));
                entry.stamp_clipped(grid, clip, base_b, n);
                return;
            }
            stamp_brick_s0_uncovered(grid, clip, origin_vox, scale_log2, &brick.bits[..1024]);
            return;
        }
        if !brick.cells.leaves.is_empty() {
            if s >= scale_log2 {
                stamp_cells_cached(
                    grid,
                    clip,
                    origin_vox,
                    scale_log2,
                    &brick.cells,
                    (&raw const brick.cells) as usize,
                    stamp_cache,
                );
                return;
            }
            if let Some(words) = brick_cell_words(brick, stamp_cache) {
                stamp_brick_s0_uncovered(grid, clip, origin_vox, scale_log2, words);
                return;
            }
        }
        return;
    }

    // Brick overlaps finer resident chunks/bricks (`scale_log2 > s`): skip chunks covered by L0
    // before reading the brick's `32^3` cell bitmap so only uncovered sub-regions are stamped.
    if let Some(words) = brick_cell_words(brick, stamp_cache) {
        let clip_vox_lo = clip.lo.map(|v| v << s);
        let clip_vox_hi = clip.hi.map(|v| v << s);
        let b_vlo = [0, 1, 2].map(|a| origin_vox[a].max(clip_vox_lo[a]));
        let b_vhi = [0, 1, 2].map(|a| (origin_vox[a] + side_vox).min(clip_vox_hi[a]));
        if (0..3).any(|a| b_vhi[a] <= b_vlo[a]) {
            return;
        }
        let cell_shift = scale_log2;
        let shift_diff = cell_shift - s;
        let cell_blocks = 1i64 << shift_diff;
        let base_blocks = origin_vox.map(|v| v >> s);
        if scale_log2 <= 4 {
            let ck_lo = b_vlo.map(|v| v.div_euclid(32));
            let ck_hi = b_vhi.map(|v| (v - 1).div_euclid(32));
            for cz in ck_lo[2]..=ck_hi[2] {
                for cy in ck_lo[1]..=ck_hi[1] {
                    for cx in ck_lo[0]..=ck_hi[0] {
                        let ck = ChunkKey::new(cx, cy, cz);
                        if lookup.covered_l0.contains(&ck) {
                            continue;
                        }
                        let c_lo = [cx * 32, cy * 32, cz * 32];
                        let sub_lo = [0, 1, 2].map(|a| b_vlo[a].max(c_lo[a]));
                        let sub_hi = [0, 1, 2].map(|a| b_vhi[a].min(c_lo[a] + 32));
                        let lx0 = ((sub_lo[0] - origin_vox[0]) >> cell_shift).max(0);
                        let lx1 = (((sub_hi[0] - 1 - origin_vox[0]) >> cell_shift) + 1).min(32);
                        let ly0 = ((sub_lo[1] - origin_vox[1]) >> cell_shift).max(0);
                        let ly1 = (((sub_hi[1] - 1 - origin_vox[1]) >> cell_shift) + 1).min(32);
                        let lz0 = ((sub_lo[2] - origin_vox[2]) >> cell_shift).max(0);
                        let lz1 = (((sub_hi[2] - 1 - origin_vox[2]) >> cell_shift) + 1).min(32);
                        if lx1 <= lx0 || ly1 <= ly0 || lz1 <= lz0 {
                            continue;
                        }
                        let x_mask = (!0u32 >> (32 - (lx1 - lx0) as u32)) << (lx0 as u32);
                        for lz in lz0..lz1 {
                            let z_base = (lz as usize) * 32;
                            let bz0 = (base_blocks[2] + (lz << shift_diff)).max(clip.lo[2]);
                            let bz1 = (base_blocks[2] + (lz << shift_diff) + cell_blocks).min(clip.hi[2]);
                            if bz1 <= bz0 {
                                continue;
                            }
                            let mut ly = ly0;
                            while ly < ly1 {
                                let row_orig = words[z_base + ly as usize] & x_mask;
                                if row_orig == 0 {
                                    ly += 1;
                                    continue;
                                }
                                let mut ly_end = ly + 1;
                                while ly_end < ly1 && (words[z_base + ly_end as usize] & x_mask) == row_orig {
                                    ly_end += 1;
                                }
                                let by0 = (base_blocks[1] + (ly << shift_diff)).max(clip.lo[1]);
                                let by1 = (base_blocks[1] + (ly_end << shift_diff)).min(clip.hi[1]);
                                ly = ly_end;
                                if by1 <= by0 {
                                    continue;
                                }
                                let mut row = row_orig;
                                while row != 0 {
                                    let lx = i64::from(row.trailing_zeros());
                                    let run = i64::from((row >> lx).trailing_ones());
                                    row &= !((((1u64 << run) - 1) << lx) as u32);
                                    let bx0 = (base_blocks[0] + (lx << shift_diff)).max(clip.lo[0]);
                                    let bx1 = (base_blocks[0] + ((lx + run) << shift_diff)).min(clip.hi[0]);
                                    if bx1 > bx0 {
                                        grid.set_box([bx0, by0, bz0], [bx1, by1, bz1]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let lx0 = ((b_vlo[0] - origin_vox[0]) >> cell_shift).max(0);
            let lx1 = (((b_vhi[0] - 1 - origin_vox[0]) >> cell_shift) + 1).min(32);
            let ly0 = ((b_vlo[1] - origin_vox[1]) >> cell_shift).max(0);
            let ly1 = (((b_vhi[1] - 1 - origin_vox[1]) >> cell_shift) + 1).min(32);
            let lz0 = ((b_vlo[2] - origin_vox[2]) >> cell_shift).max(0);
            let lz1 = (((b_vhi[2] - 1 - origin_vox[2]) >> cell_shift) + 1).min(32);
            if lx1 <= lx0 || ly1 <= ly0 || lz1 <= lz0 {
                return;
            }
            let x_mask = (!0u32 >> (32 - (lx1 - lx0) as u32)) << (lx0 as u32);
            let cell_side_vox = 1i64 << cell_shift;
            for lz in lz0..lz1 {
                let z_base = (lz as usize) * 32;
                let cv_zlo = (origin_vox[2] + (lz << cell_shift)).max(clip_vox_lo[2]);
                let cv_zhi = (origin_vox[2] + (lz << cell_shift) + cell_side_vox).min(clip_vox_hi[2]);
                if cv_zhi <= cv_zlo {
                    continue;
                }
                let ck_zlo = cv_zlo.div_euclid(32);
                let ck_zhi = (cv_zhi - 1).div_euclid(32);
                for ly in ly0..ly1 {
                    let mut row = words[z_base + ly as usize] & x_mask;
                    if row == 0 {
                        continue;
                    }
                    let cv_ylo = (origin_vox[1] + (ly << cell_shift)).max(clip_vox_lo[1]);
                    let cv_yhi = (origin_vox[1] + (ly << cell_shift) + cell_side_vox).min(clip_vox_hi[1]);
                    if cv_yhi <= cv_ylo {
                        continue;
                    }
                    let ck_ylo = cv_ylo.div_euclid(32);
                    let ck_yhi = (cv_yhi - 1).div_euclid(32);
                    while row != 0 {
                        let lx = i64::from(row.trailing_zeros());
                        row &= row - 1;
                        let cv_xlo = (origin_vox[0] + (lx << cell_shift)).max(clip_vox_lo[0]);
                        let cv_xhi = (origin_vox[0] + (lx << cell_shift) + cell_side_vox).min(clip_vox_hi[0]);
                        if cv_xhi <= cv_xlo {
                            continue;
                        }
                        let ck_xlo = cv_xlo.div_euclid(32);
                        let ck_xhi = (cv_xhi - 1).div_euclid(32);
                        for cz in ck_zlo..=ck_zhi {
                            let c_zlo = cz * 32;
                            let bz0 = (cv_zlo.max(c_zlo) >> s).max(clip.lo[2]);
                            let bz1 = (((cv_zhi.min(c_zlo + 32) - 1) >> s) + 1).min(clip.hi[2]);
                            if bz1 <= bz0 {
                                continue;
                            }
                            for cy in ck_ylo..=ck_yhi {
                                let c_ylo = cy * 32;
                                let by0 = (cv_ylo.max(c_ylo) >> s).max(clip.lo[1]);
                                let by1 = (((cv_yhi.min(c_ylo + 32) - 1) >> s) + 1).min(clip.hi[1]);
                                if by1 <= by0 {
                                    continue;
                                }
                                for cx in ck_xlo..=ck_xhi {
                                    if lookup.covered_l0.contains(&ChunkKey::new(cx, cy, cz)) {
                                        continue;
                                    }
                                    let c_xlo = cx * 32;
                                    let bx0 = (cv_xlo.max(c_xlo) >> s).max(clip.lo[0]);
                                    let bx1 = (((cv_xhi.min(c_xlo + 32) - 1) >> s) + 1).min(clip.hi[0]);
                                    if bx1 > bx0 {
                                        if bx0 + 1 == bx1 && by0 + 1 == by1 && bz0 + 1 == bz1 {
                                            grid.set([bx0, by0, bz0], true);
                                        } else {
                                            grid.set_box([bx0, by0, bz0], [bx1, by1, bz1]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    let eff = brick.effective_cells();
    let clip_vox_lo = clip.lo.map(|v| v << s);
    let clip_vox_hi = clip.hi.map(|v| v << s);
    for leaf in &eff.leaves {
        let p = morton::decode(leaf.key);
        let leaf_side = 1i64 << (u32::from(leaf.level) + scale_log2);
        let vlo = [0, 1, 2].map(|a| origin_vox[a] + (i64::from(p[a]) << scale_log2));
        let vhi = vlo.map(|v| v + leaf_side);
        if (0..3).any(|a| vhi[a] <= clip_vox_lo[a] || vlo[a] >= clip_vox_hi[a]) {
            continue;
        }
        let c_vlo = [0, 1, 2].map(|a| vlo[a].max(clip_vox_lo[a]));
        let c_vhi = [0, 1, 2].map(|a| vhi[a].min(clip_vox_hi[a]));
        let ck_lo = c_vlo.map(|v| v.div_euclid(32));
        let ck_hi = c_vhi.map(|v| (v - 1).div_euclid(32));
        for cz in ck_lo[2]..=ck_hi[2] {
            for cy in ck_lo[1]..=ck_hi[1] {
                for cx in ck_lo[0]..=ck_hi[0] {
                    let ck = ChunkKey::new(cx, cy, cz);
                    if lookup.covered_l0.contains(&ck) {
                        continue;
                    }
                    let mut blo = [0i64; 3];
                    let mut bhi = [0i64; 3];
                    let mut visible = true;
                    let c_lo = [cx * 32, cy * 32, cz * 32];
                    for a in 0..3 {
                        let slo = c_vlo[a].max(c_lo[a]);
                        let shi = c_vhi[a].min(c_lo[a] + 32);
                        blo[a] = (slo >> s).max(clip.lo[a]);
                        bhi[a] = (((shi - 1) >> s) + 1).min(clip.hi[a]);
                        if bhi[a] <= blo[a] {
                            visible = false;
                            break;
                        }
                    }
                    if visible {
                        if blo[0] + 1 == bhi[0] && blo[1] + 1 == bhi[1] && blo[2] + 1 == bhi[2] {
                            grid.set(blo, true);
                        } else {
                            grid.set_box(blo, bhi);
                        }
                    }
                }
            }
        }
    }
}

fn stamp_brick_s0_uncovered(
    grid: &mut BlockGrid,
    clip: Box3,
    origin_vox: [i64; 3],
    cell_shift: u32,
    words: &[u32],
) {
    let s = grid.level();
    let shift_diff = cell_shift - s;
    let cell_blocks = 1i64 << shift_diff;
    let base_blocks = origin_vox.map(|v| v >> s);
    let lx0 = (((clip.lo[0] << s) - origin_vox[0]).div_euclid(1 << cell_shift)).max(0);
    let lx1 = ((((clip.hi[0] << s) - 1 - origin_vox[0]).div_euclid(1 << cell_shift)) + 1).min(32);
    let ly0 = (((clip.lo[1] << s) - origin_vox[1]).div_euclid(1 << cell_shift)).max(0);
    let ly1 = ((((clip.hi[1] << s) - 1 - origin_vox[1]).div_euclid(1 << cell_shift)) + 1).min(32);
    let lz0 = (((clip.lo[2] << s) - origin_vox[2]).div_euclid(1 << cell_shift)).max(0);
    let lz1 = ((((clip.hi[2] << s) - 1 - origin_vox[2]).div_euclid(1 << cell_shift)) + 1).min(32);
    if lx1 <= lx0 || ly1 <= ly0 || lz1 <= lz0 {
        return;
    }
    let x_mask = (!0u32 >> (32 - (lx1 - lx0) as u32)) << (lx0 as u32);
    for lz in lz0..lz1 {
        let z_base = (lz as usize) * 32;
        let bz0 = (base_blocks[2] + (lz << shift_diff)).max(clip.lo[2]);
        let bz1 = (base_blocks[2] + (lz << shift_diff) + cell_blocks).min(clip.hi[2]);
        if bz1 <= bz0 {
            continue;
        }
        let mut ly = ly0;
        while ly < ly1 {
            let row_orig = words[z_base + ly as usize] & x_mask;
            if row_orig == 0 {
                ly += 1;
                continue;
            }
            let mut ly_end = ly + 1;
            while ly_end < ly1 && (words[z_base + ly_end as usize] & x_mask) == row_orig {
                ly_end += 1;
            }
            let by0 = (base_blocks[1] + (ly << shift_diff)).max(clip.lo[1]);
            let by1 = (base_blocks[1] + (ly_end << shift_diff)).min(clip.hi[1]);
            ly = ly_end;
            if by1 <= by0 {
                continue;
            }
            let mut row = row_orig;
            while row != 0 {
                let lx = i64::from(row.trailing_zeros());
                let run = i64::from((row >> lx).trailing_ones());
                row &= !((((1u64 << run) - 1) << lx) as u32);
                let bx0 = (base_blocks[0] + (lx << shift_diff)).max(clip.lo[0]);
                let bx1 = (base_blocks[0] + ((lx + run) << shift_diff)).min(clip.hi[0]);
                if bx1 > bx0 {
                    grid.set_box([bx0, by0, bz0], [bx1, by1, bz1]);
                }
            }
        }
    }
}

/// 96-byte uniform block bound at `@group(3) @binding(6)` of `sun_shadow.wgsl` for the directional
/// `Pieces` sun shadow map (`vs_piece_shadow`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PieceShadowUniform {
    /// Reversed-Z orthographic sun view-projection matrix (`mat4x4<f32>`).
    pub sun_view_proj: [[f32; 4]; 4],
    /// `[active (1.0 | 0.0), normal_bias_m, texel_size, depth_bias]`.
    pub params: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, 0.0]`.
    pub sun_dir: [f32; 4],
}

impl PieceShadowUniform {
    /// Disabled piece shadow uniform (`params[0] = 0.0`).
    #[must_use]
    pub const fn off() -> Self {
        Self { sun_view_proj: [[0.0; 4]; 4], params: [0.0; 4], sun_dir: [0.0; 4] }
    }
}

/// Bind group layout for `@group(3)` (`sun_shadow.wgsl` + `clouds_shadow.wgsl` + piece shadow map).
#[must_use]
pub fn fetch_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sun shadow"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        size_of::<crate::clouds::CloudShadowUniform>() as u64
                    ),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<PieceShadowUniform>() as u64),
                },
                count: None,
            },
        ],
    })
}

/// Minimal `@group(3)` binding (`0` shadow-volume bytes) bound when sun shadows and clouds are off.
#[derive(Debug)]
pub struct SunShadowDummy {
    /// Zeroed uniform (`params.x == 0`).
    pub uniform: TrackedBuffer,
    /// Single 4-byte placeholder storage word.
    pub occ: TrackedBuffer,
    /// Placeholder `1 × 1` `R8Unorm` cloud coverage texture.
    pub cloud_tex: TrackedTexture,
    /// View of [`Self::cloud_tex`].
    pub cloud_view: wgpu::TextureView,
    /// Zeroed cloud shadow uniform (`params.x == 0`).
    pub cloud_uniform: TrackedBuffer,
    /// Placeholder `1 × 1` `Depth32Float` piece shadow texture.
    pub piece_shadow_tex: TrackedTexture,
    /// View of [`Self::piece_shadow_tex`].
    pub piece_shadow_view: wgpu::TextureView,
    /// Comparison sampler for the piece shadow map.
    pub piece_shadow_cmp: wgpu::Sampler,
    /// Zeroed piece shadow uniform (`params[0] == 0.0`).
    pub piece_shadow_uniform: TrackedBuffer,
    /// Bind group bound at `@group(3)` when `sun_shadows` and clouds are off.
    pub bind_group: wgpu::BindGroup,
}

impl SunShadowDummy {
    /// Creates the off bind group (`128 + 4` bytes + `1×1` cloud/piece placeholders, zero shadow volume).
    #[must_use]
    pub fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> Self {
        use wgpu::BufferUsages as U;
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "sun shadow dummy uniform",
            size_of::<SunShadowUniform>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        tracked::write_buffer(gpu, &uniform, 0, bytemuck::bytes_of(&SunShadowUniform::off()));
        let occ = tracked::buffer(gpu, K::Globals, "sun shadow dummy occ", 4, U::STORAGE | U::COPY_DST);
        tracked::write_buffer(gpu, &occ, 0, &[0u8; 4]);
        let cloud_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("cloud shadow dummy tex"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let cloud_view = cloud_tex.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let cloud_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "cloud shadow dummy uniform",
            size_of::<crate::clouds::CloudShadowUniform>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        tracked::write_buffer(
            gpu,
            &cloud_uniform,
            0,
            bytemuck::bytes_of(&crate::clouds::CloudShadowUniform::off()),
        );
        let piece_shadow_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("piece shadow dummy tex"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let piece_shadow_view = piece_shadow_tex.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let piece_shadow_cmp = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("piece shadow dummy cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });
        let piece_shadow_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "piece shadow dummy uniform",
            size_of::<PieceShadowUniform>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        tracked::write_buffer(gpu, &piece_shadow_uniform, 0, bytemuck::bytes_of(&PieceShadowUniform::off()));
        let bind_group = make_group_with_clouds_and_pieces(
            &gpu.device,
            layout,
            &uniform,
            &occ,
            &cloud_view,
            &cloud_uniform,
            &piece_shadow_view,
            &piece_shadow_cmp,
            &piece_shadow_uniform,
        );
        Self {
            uniform,
            occ,
            cloud_tex,
            cloud_view,
            cloud_uniform,
            piece_shadow_tex,
            piece_shadow_view,
            piece_shadow_cmp,
            piece_shadow_uniform,
            bind_group,
        }
    }
}

/// Builds a `@group(3)` bind group pairing sun-shadow buffers, cloud-shadow resources, and piece shadow map.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn make_group_with_clouds_and_pieces(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sun_uniform: &TrackedBuffer,
    sun_occ: &TrackedBuffer,
    cloud_view: &wgpu::TextureView,
    cloud_uniform: &TrackedBuffer,
    piece_shadow_view: &wgpu::TextureView,
    piece_shadow_cmp: &wgpu::Sampler,
    piece_shadow_uniform: &TrackedBuffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sun & cloud & piece shadow"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: sun_uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: sun_occ.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(cloud_view) },
            wgpu::BindGroupEntry { binding: 3, resource: cloud_uniform.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(piece_shadow_view),
            },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(piece_shadow_cmp) },
            wgpu::BindGroupEntry { binding: 6, resource: piece_shadow_uniform.as_entire_binding() },
        ],
    })
}

/// Builds a `@group(3)` bind group pairing sun-shadow buffers with cloud-shadow resources.
#[must_use]
pub fn make_group_with_clouds(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sun_uniform: &TrackedBuffer,
    sun_occ: &TrackedBuffer,
    cloud_view: &wgpu::TextureView,
    cloud_uniform: &TrackedBuffer,
    dummy: &SunShadowDummy,
) -> wgpu::BindGroup {
    make_group_with_clouds_and_pieces(
        device,
        layout,
        sun_uniform,
        sun_occ,
        cloud_view,
        cloud_uniform,
        &dummy.piece_shadow_view,
        &dummy.piece_shadow_cmp,
        &dummy.piece_shadow_uniform,
    )
}

const SUN_SHADOW_PATCH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> patches: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> occ: array<u32>;
@group(0) @binding(2) var<uniform> count: vec4<u32>;

@compute @workgroup_size(64)
fn cs_patch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= count.x {
        return;
    }
    let p = patches[i];
    occ[p.x] = p.y;
}
"#;

const MAX_DELTA_PATCH_PAIRS: usize = 65_536;

/// Lazily allocated GPU state for direct sun cast shadows (`6 MiB` occupancy buffer + `128 B` uniform).
pub struct SunShadowGpu {
    windows: SunShadowWindows,
    uniform_buf: TrackedBuffer,
    occ_buf: TrackedBuffer,
    bind_group: wgpu::BindGroup,
    last_uniform: SunShadowUniform,
    uploaded_words: Vec<u32>,
    uploaded_macro_words: Vec<u32>,
    patch_layout: wgpu::BindGroupLayout,
    patch_pipeline: wgpu::ComputePipeline,
    patch_count_buf: TrackedBuffer,
    patch_buf: Option<TrackedBuffer>,
    patch_cap_pairs: usize,
    patch_bg: Option<wgpu::BindGroup>,
    pending_patches: Vec<u32>,
    pending_patch_count: u32,
}

impl SunShadowGpu {
    /// Allocates the `6 MiB` 3-level occupancy buffer and uniform on the first shaded frame with
    /// `sun_shadows: true`.
    #[must_use]
    pub fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout, dummy: &SunShadowDummy) -> Self {
        use wgpu::BufferUsages as U;
        cav_prof::count!(work, "gpu.buffers_created", 3);
        let uniform_buf = tracked::buffer(
            gpu,
            K::Globals,
            "sun shadow uniform",
            size_of::<SunShadowUniform>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let occ_buf = tracked::buffer(
            gpu,
            K::Other,
            "sun shadow occupancy",
            SUN_SHADOW_BUFFER_BYTES,
            U::STORAGE | U::COPY_DST,
        );
        let bind_group = make_group_with_clouds(
            &gpu.device,
            layout,
            &uniform_buf,
            &occ_buf,
            &dummy.cloud_view,
            &dummy.cloud_uniform,
            dummy,
        );
        let patch_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sun shadow patch"),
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
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let patch_shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sun shadow patch"),
            source: wgpu::ShaderSource::Wgsl(SUN_SHADOW_PATCH_WGSL.into()),
        });
        let patch_pipeline_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sun shadow patch"),
            bind_group_layouts: &[Some(&patch_layout)],
            immediate_size: 0,
        });
        let patch_pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sun shadow patch"),
            layout: Some(&patch_pipeline_layout),
            module: &patch_shader,
            entry_point: Some("cs_patch"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let patch_count_buf =
            tracked::buffer(gpu, K::Globals, "sun shadow patch count", 16, U::UNIFORM | U::COPY_DST);
        Self {
            windows: SunShadowWindows::new(),
            uniform_buf,
            occ_buf,
            bind_group,
            last_uniform: SunShadowUniform::off(),
            uploaded_words: vec![0u32; SUN_SHADOW_LEVELS * WINDOW_WORDS],
            uploaded_macro_words: vec![0u32; SUN_SHADOW_LEVELS * SUN_MACRO_WORDS_PER_LEVEL as usize],
            patch_layout,
            patch_pipeline,
            patch_count_buf,
            patch_buf: None,
            patch_cap_pairs: 0,
            patch_bg: None,
            pending_patches: Vec::new(),
            pending_patch_count: 0,
        }
    }

    /// Underlying `SunShadowUniform` GPU buffer.
    #[must_use]
    pub const fn uniform_buf(&self) -> &TrackedBuffer {
        &self.uniform_buf
    }

    /// Underlying `sun_occ` GPU occupancy buffer.
    #[must_use]
    pub const fn occ_buf(&self) -> &TrackedBuffer {
        &self.occ_buf
    }

    /// Synchronises `ShadowWindows` from `frame`, stages changed `u32` occupancy words (falling
    /// back to direct `write_buffer` on full resets or large updates) and updated uniform, and
    /// returns the bytes uploaded.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        frame: &WorldFrame,
        target: [f64; 3],
        view_distance: f64,
        sun_dir: [f32; 3],
        plan: &SunShadowPlan,
        control: SunShadowControl,
    ) -> u64 {
        let Some(grid) = frame.grid else { return 0 };
        let omit_coarse = control == SunShadowControl::OmitCoarseBricks;
        self.windows.sync_world_frame(frame, target, view_distance, omit_coarse);
        let mut uploaded = 0u64;
        let level_bytes = (WINDOW_WORDS * size_of::<u32>()) as u64;
        const MACRO_WORDS_PER_LVL: usize = SUN_MACRO_WORDS_PER_LEVEL as usize;
        let macro_level_bytes = (MACRO_WORDS_PER_LVL * size_of::<u32>()) as u64;
        let macro_byte_base = u64::from(SUN_MACRO_WORD_OFFSET) * (size_of::<u32>() as u64);
        const Z_SLICE_WORDS: usize = (WINDOW as usize) * (WINDOW as usize / 32);
        const Z_SLICE_BYTES: u64 = (Z_SLICE_WORDS * size_of::<u32>()) as u64;
        if self.pending_patch_count != 0 {
            // A prior prepare() staged GPU patches without a matching encode_patch(); force a full
            // CPU->GPU upload so `occ_buf` and `uploaded_words` stay in sync.
            self.windows.force_full_upload = [true; SUN_SHADOW_LEVELS];
        }
        self.pending_patches.clear();
        self.pending_patch_count = 0;

        for k in 0..SUN_SHADOW_LEVELS {
            if self.windows.windows.is_dirty(k) || self.windows.force_full_upload[k] {
                let full = std::mem::take(&mut self.windows.force_full_upload[k]);
                let words = self.windows.windows.words(k);
                let macro_words = self.windows.macro_words(k);
                let level_base = k * WINDOW_WORDS;
                let macro_base = k * MACRO_WORDS_PER_LVL;
                if full {
                    let bytes: &[u8] = bytemuck::cast_slice(words);
                    tracked::write_buffer(gpu, &self.occ_buf, k as u64 * level_bytes, bytes);
                    self.uploaded_words[level_base..level_base + WINDOW_WORDS].copy_from_slice(words);
                    uploaded += level_bytes;

                    let m_bytes: &[u8] = bytemuck::cast_slice(macro_words);
                    tracked::write_buffer(
                        gpu,
                        &self.occ_buf,
                        macro_byte_base + k as u64 * macro_level_bytes,
                        m_bytes,
                    );
                    self.uploaded_macro_words[macro_base..macro_base + MACRO_WORDS_PER_LVL]
                        .copy_from_slice(macro_words);
                    uploaded += macro_level_bytes;
                } else {
                    let dirty_z = self.windows.windows.dirty_z(k);
                    let level_patch_start = self.pending_patches.len();
                    let mut z_min = WINDOW as usize;
                    let mut z_max = 0usize;
                    let mut overflowed = false;
                    let use_entering_bounds = self.windows.pure_entering_only[k]
                        && !self.windows.entering_boxes[k].is_empty()
                        && self.windows.entering_boxes[k].iter().map(Box3::cells).sum::<u64>()
                            < (WINDOW_WORDS as u64 * 16);
                    if use_entering_bounds {
                        for (wi, &w_mask) in dirty_z.iter().enumerate() {
                            if w_mask == 0 {
                                continue;
                            }
                            let mut bits = w_mask;
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let z = wi * 64 + b;
                                z_min = z_min.min(z);
                                z_max = z_max.max(z + 1);
                            }
                        }
                        let mask_i64 = i64::from(WINDOW - 1);
                        let w_i64 = i64::from(WINDOW);
                        const WORDS_PER_ROW: usize = WINDOW as usize / 32;
                        'outer_boxes: for e in &self.windows.entering_boxes[k] {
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
                                            let word_in_slice = row_base + w;
                                            let s_val = words[word_in_slice];
                                            let d_val = &mut self.uploaded_words[level_base + word_in_slice];
                                            if s_val != *d_val {
                                                if (self.pending_patches.len() / 2) >= MAX_DELTA_PATCH_PAIRS {
                                                    overflowed = true;
                                                    break 'outer_boxes;
                                                }
                                                *d_val = s_val;
                                                self.pending_patches
                                                    .push((level_base + word_in_slice) as u32);
                                                self.pending_patches.push(s_val);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (wi, &w_mask) in dirty_z.iter().enumerate() {
                            if w_mask == 0 {
                                continue;
                            }
                            let mut bits = w_mask;
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let z = wi * 64 + b;
                                z_min = z_min.min(z);
                                z_max = z_max.max(z + 1);
                                if overflowed {
                                    continue;
                                }
                                let z_off = z * Z_SLICE_WORDS;
                                let src = &words[z_off..z_off + Z_SLICE_WORDS];
                                let dst = &mut self.uploaded_words
                                    [level_base + z_off..level_base + z_off + Z_SLICE_WORDS];
                                for (pair_idx, (sp, dp)) in src
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .zip(dst.as_chunks_mut::<2>().0.iter_mut())
                                    .enumerate()
                                {
                                    let s64 = u64::from(sp[0]) | (u64::from(sp[1]) << 32);
                                    let d64 = u64::from(dp[0]) | (u64::from(dp[1]) << 32);
                                    if s64 != d64 {
                                        let i0 = pair_idx * 2;
                                        if sp[0] != dp[0] {
                                            if (self.pending_patches.len() / 2) >= MAX_DELTA_PATCH_PAIRS {
                                                overflowed = true;
                                                break;
                                            }
                                            dp[0] = sp[0];
                                            self.pending_patches.push((level_base + z_off + i0) as u32);
                                            self.pending_patches.push(sp[0]);
                                        }
                                        if sp[1] != dp[1] {
                                            if (self.pending_patches.len() / 2) >= MAX_DELTA_PATCH_PAIRS {
                                                overflowed = true;
                                                break;
                                            }
                                            dp[1] = sp[1];
                                            self.pending_patches.push((level_base + z_off + i0 + 1) as u32);
                                            self.pending_patches.push(sp[1]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if overflowed && z_min < z_max {
                        self.pending_patches.truncate(level_patch_start);
                        let w0 = z_min * Z_SLICE_WORDS;
                        let w1 = z_max * Z_SLICE_WORDS;
                        let slice = &words[w0..w1];
                        let bytes: &[u8] = bytemuck::cast_slice(slice);
                        tracked::write_buffer(
                            gpu,
                            &self.occ_buf,
                            k as u64 * level_bytes + (z_min as u64) * Z_SLICE_BYTES,
                            bytes,
                        );
                        self.uploaded_words[level_base + w0..level_base + w1].copy_from_slice(slice);
                        uploaded += bytes.len() as u64;
                    }
                    let m_dst = &mut self.uploaded_macro_words[macro_base..macro_base + MACRO_WORDS_PER_LVL];
                    if overflowed {
                        if m_dst != macro_words.as_slice() {
                            let m_bytes: &[u8] = bytemuck::cast_slice(macro_words);
                            tracked::write_buffer(
                                gpu,
                                &self.occ_buf,
                                macro_byte_base + k as u64 * macro_level_bytes,
                                m_bytes,
                            );
                            m_dst.copy_from_slice(macro_words);
                            uploaded += macro_level_bytes;
                        }
                    } else {
                        let macro_patch_start = self.pending_patches.len();
                        let mut macro_overflow = false;
                        for (mi, (&ms, md)) in macro_words.iter().zip(m_dst.iter_mut()).enumerate() {
                            if ms != *md {
                                if (self.pending_patches.len() / 2) >= MAX_DELTA_PATCH_PAIRS {
                                    macro_overflow = true;
                                    break;
                                }
                                *md = ms;
                                self.pending_patches.push(SUN_MACRO_WORD_OFFSET + (macro_base + mi) as u32);
                                self.pending_patches.push(ms);
                            }
                        }
                        if macro_overflow {
                            self.pending_patches.truncate(macro_patch_start);
                            let m_bytes: &[u8] = bytemuck::cast_slice(macro_words);
                            tracked::write_buffer(
                                gpu,
                                &self.occ_buf,
                                macro_byte_base + k as u64 * macro_level_bytes,
                                m_bytes,
                            );
                            m_dst.copy_from_slice(macro_words);
                            uploaded += macro_level_bytes;
                        }
                    }
                }
                self.windows.windows.clean(k);
            }
        }
        let n_pairs = self.pending_patches.len() / 2;
        if n_pairs > 0 {
            if n_pairs > self.patch_cap_pairs {
                let new_cap = n_pairs.next_power_of_two().max(4096);
                cav_prof::count!(work, "gpu.buffers_created", 1);
                let buf = tracked::buffer(
                    gpu,
                    K::Other,
                    "sun shadow patches",
                    (new_cap * 8) as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sun shadow patch"),
                    layout: &self.patch_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.occ_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.patch_count_buf.as_entire_binding(),
                        },
                    ],
                });
                self.patch_buf = Some(buf);
                self.patch_cap_pairs = new_cap;
                self.patch_bg = Some(bg);
            }
            let patch_buf = self.patch_buf.as_ref().expect("allocated above");
            let bytes: &[u8] = bytemuck::cast_slice(&self.pending_patches);
            tracked::write_buffer(gpu, patch_buf, 0, bytes);
            let count_u = [n_pairs as u32, 0, 0, 0];
            tracked::write_buffer(gpu, &self.patch_count_buf, 0, bytemuck::bytes_of(&count_u));
            self.pending_patch_count = n_pairs as u32;
            uploaded += bytes.len() as u64 + 16;
        }
        let uniform = self.windows.lower_uniform(&grid, target, sun_dir, plan, control);
        if uniform != self.last_uniform {
            tracked::write_buffer(gpu, &self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            self.last_uniform = uniform;
            uploaded += size_of::<SunShadowUniform>() as u64;
        }
        uploaded
    }

    /// Dispatches the GPU compute patch pass applying any staged [`Self::prepare`] word deltas
    /// into `occ_buf`. Returns `true` when a compute pass was encoded.
    pub fn encode_patch(&mut self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let count = std::mem::take(&mut self.pending_patch_count);
        if count == 0 {
            return false;
        }
        let Some(bg) = self.patch_bg.as_ref() else { return false };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sun shadow patch"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.patch_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        true
    }

    /// Bind group to bind at `@group(3)` during shaded world draws with `sun_shadows: true`.
    #[must_use]
    pub const fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Underlying CPU [`SunShadowWindows`] twin (for inspection / tests).
    #[must_use]
    pub const fn windows(&self) -> &SunShadowWindows {
        &self.windows
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cav_core::Vec3;
    use cav_core::voxel::Leaf;
    use cav_core::voxel::ray::Occupancy;

    use super::*;

    fn build_frame_from_voxels(
        pitch: f64,
        voxels: &[[i64; 3]],
        chunk_keys: &[ChunkKey],
        coarse_bricks: &[(u8, ChunkKey)],
    ) -> (WorldFrame, Occupancy) {
        let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
        let mut by_chunk: BTreeMap<ChunkKey, Vec<Leaf>> = BTreeMap::new();
        for &[vx, vy, vz] in voxels {
            let ck = ChunkKey::new(vx.div_euclid(32), vy.div_euclid(32), vz.div_euclid(32));
            let lx = vx.rem_euclid(32) as u32;
            let ly = vy.rem_euclid(32) as u32;
            let lz = vz.rem_euclid(32) as u32;
            by_chunk.entry(ck).or_default().push(Leaf {
                key: morton::encode([lx, ly, lz]),
                level: 0,
                count: 1,
                material: 0,
            });
        }

        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[200, 180, 160], [160, 140, 120]],
            ring: 16,
            levels: 4,
            world: 777,
            ..WorldFrame::default()
        };

        let mut occ_bricks = Vec::new();
        for (ck, mut leaves) in by_chunk {
            leaves.sort_by_key(|l| l.key);
            let cells = Arc::new(ChunkCells { key: ck, leaves, palette: vec![1] });
            occ_bricks.push(Brick::of_cells(&cells));
            if chunk_keys.contains(&ck) {
                frame.chunks_mut().insert(ck, cells);
            }
        }
        for &(lvl, bk) in coarse_bricks {
            let side_vox = 32i64 << lvl;
            let mut b = Brick::empty(lvl, bk);
            let lo = [bk.x * side_vox, bk.y * side_vox, bk.z * side_vox];
            for &[vx, vy, vz] in voxels {
                if (lo[0]..lo[0] + side_vox).contains(&vx)
                    && (lo[1]..lo[1] + side_vox).contains(&vy)
                    && (lo[2]..lo[2] + side_vox).contains(&vz)
                {
                    let lx = ((vx - lo[0]) >> lvl) as u32;
                    let ly = ((vy - lo[1]) >> lvl) as u32;
                    let lz = ((vz - lo[2]) >> lvl) as u32;
                    b.set([lx, ly, lz]);
                }
            }
            frame.bricks_mut().insert((lvl, bk), Arc::new(b));
        }

        let occupancy = Occupancy::new(grid, occ_bricks);
        (frame, occupancy)
    }

    #[test]
    fn ss1_ss2_off_uniform_is_zero_and_returns_full_lit() {
        assert_eq!(size_of::<SunShadowUniform>(), 128);
        let off = SunShadowUniform::off();
        assert!(bytemuck::bytes_of(&off).iter().all(|&b| b == 0));
        let win = SunShadowWindows::new();
        assert!((win.trace_cpu(&off, [1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 0.1, [0.0; 3]) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn ss3_wall_and_overhang_match_occupancy_cast_and_coarse_bricks_cast_without_smearing() {
        // Floor on `z = 0` (`x in 0..32`, `y in 0..32`) plus solid wall at `x = 12..14, y = 4..28, z = 1..11`
        // (height H = 10 voxels = 1.0 m above floor `z = 1` top face) plus overhang eave at
        // `x = 14..18, y = 4..28, z = 10..12`, AND a remote coarse wall in brick `(1, (2, 0, 0))` at `x = 136..140`.
        let mut voxels = Vec::new();
        for y in 0..32 {
            for x in 0..32 {
                voxels.push([x, y, 0]);
            }
        }
        for z in 1..=10 {
            for y in 4..28 {
                for x in 12..=13 {
                    voxels.push([x, y, z]);
                }
            }
        }
        for z in 10..=11 {
            for y in 4..28 {
                for x in 14..=17 {
                    voxels.push([x, y, z]);
                }
            }
        }
        // Coarse distant pillar at `x = 128..136, y = 8..24, z = 0..40` (inside L1 brick (2, 0, 0)).
        for z in 0..40 {
            for y in 8..24 {
                for x in 128..136 {
                    voxels.push([x, y, z]);
                }
            }
        }
        let pitch = 0.1;
        let (frame, occupancy) = build_frame_from_voxels(
            pitch,
            &voxels,
            &[ChunkKey::new(0, 0, 0)],
            &[(1, ChunkKey::new(2, 0, 0))],
        );
        let target = [1.6, 1.6, 0.1];
        let view_dist = 20.0;
        let mut windows = SunShadowWindows::new();
        windows.sync_world_frame(&frame, target, view_dist, false);
        assert_eq!(windows.levels(), [0, 2, 4]);

        let sun_dir = [1.0f32, 0.0, 1.0]; // 45 deg elevation from +X,+Z: shadow along -X matches wall height H
        let plan = SunShadowBudget::default().plan([1280, 720]);
        let uni = windows.lower_uniform(
            frame.grid.as_ref().unwrap(),
            target,
            sun_dir,
            &plan,
            SunShadowControl::None,
        );

        // 1) Wall shadow length on floor (`z = 0.1`, `y = 1.6`): wall extends `z = 0.1..1.1` (`H = 1.0 m`) at
        //    `x = 1.2..1.4`. Under 45 deg sun from +X, shadow reaches `x = 0.2..1.2` (`10` voxels).
        let dir64 = Vec3::new(1.0, 0.0, 1.0).normalised();
        for vx in 0..30 {
            if (12..=17).contains(&vx) {
                continue;
            }
            let world_x = (vx as f64 + 0.5) * pitch;
            let pos = [(world_x - target[0]) as f32, 0.0, 0.0];
            let vis = windows.trace_cpu(&uni, pos, [0.0, 0.0, 1.0], pitch as f32, [0.0, 0.0, 5.0]);
            let cast = occupancy.cast(Vec3::new(world_x, 1.6, 0.12), dir64, 30.0);
            let ref_vis = if cast.hit.is_some() { 0.0 } else { 1.0 };
            assert!(
                (vis - ref_vis).abs() < 1.0e-5,
                "vx={vx} world_x={world_x:.2}: shadow={vis}, occupancy_hit={:?}",
                cast.hit
            );
        }
        // Check overhang eave shadow right beneath overhang (`x = 1.45`, `z = 0.8` -> hits eave `[1.4, 1.8)` at `z = 1.0`).
        let under_overhang = windows.trace_cpu(
            &uni,
            [1.45 - target[0] as f32, 0.0, 0.7],
            [0.0, 0.0, 1.0],
            0.1,
            [0.0, 0.0, 5.0],
        );
        assert!(under_overhang < 0.01, "floor under overhang must be shadowed, got {under_overhang}");

        // 2) Verify `chunks` + `bricks` did NOT smear when sharing space, and coarse L1 brick at x=128..136
        //    casts shadow onto x=104 (outside L0 chunk 0, inside L1 brick shadow reach).
        let at_coarse = windows.trace_cpu(
            &uni,
            [(10.4 - target[0]) as f32, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.2,
            [0.0, 0.0, 5.0],
        );
        assert!(at_coarse < 0.05, "coarse brick pillar must cast shadow, got {at_coarse}");

        // 3) Failing control A: `OmitCoarseBricks` loses the coarse brick shadow completely.
        let mut windows_no_coarse = SunShadowWindows::new();
        windows_no_coarse.sync_world_frame(&frame, target, view_dist, true);
        let uni_no_coarse = windows_no_coarse.lower_uniform(
            frame.grid.as_ref().unwrap(),
            target,
            sun_dir,
            &plan,
            SunShadowControl::OmitCoarseBricks,
        );
        let missing_coarse = windows_no_coarse.trace_cpu(
            &uni_no_coarse,
            [(10.4 - target[0]) as f32, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.2,
            [0.0, 0.0, 5.0],
        );
        assert!((missing_coarse - 1.0).abs() < 1.0e-5, "control OmitCoarseBricks must leave coarse spot lit");

        // 4) Failing control B: `ShiftWindowOneBlock` disagrees cleanly at wall shadow edge.
        let uni_shifted = windows.lower_uniform(
            frame.grid.as_ref().unwrap(),
            target,
            sun_dir,
            &plan,
            SunShadowControl::ShiftWindowOneBlock,
        );
        let edge_ok =
            windows.trace_cpu(&uni, [(0.15 - target[0]) as f32, 0.0, 0.0], [0.0, 0.0, 1.0], 0.1, [0.0; 3]);
        let edge_shifted = windows.trace_cpu(
            &uni_shifted,
            [(0.15 - target[0]) as f32, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.1,
            [0.0; 3],
        );
        assert!(
            (edge_ok - edge_shifted).abs() > 0.5,
            "control ShiftWindowOneBlock must move the shadow boundary (ok={edge_ok}, shifted={edge_shifted})"
        );
    }

    #[test]
    fn ss4_sunlit_flat_faces_across_all_six_normals_and_levels_have_zero_acne() {
        // Test across all 6 faces (`-X, +X, -Y, +Y, -Z, +Z`), fine L0 (`cell=0.1, shift=0`),
        // overview L0 (`cell=0.1, shift=1`), and coarse L2 brick (`cell=0.4, shift=2`), with both
        // steep (60 deg) and grazing (10 deg) sun elevations (> 10,000 samples total).
        let normals = [
            [-1.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ];
        // Build a large solid slab centred around origin in world coordinates `[-8, 8)^3` voxels.
        let mut voxels = Vec::new();
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    voxels.push([x, y, z]);
                }
            }
        }
        let pitch = 0.1;
        let ck = ChunkKey::new(0, 0, 0);
        let (frame, _) = build_frame_from_voxels(pitch, &voxels, &[ck], &[]);
        let target = [0.4, 0.4, 0.4];
        let plan = SunShadowBudget::default().plan([1280, 720]);

        let mut samples = 0usize;
        let mut acne = 0usize;
        let mut zero_off_acne = 0usize;
        let mut zero_off_samples = 0usize;

        for (view_dist, cell_m) in [(20.0f64, 0.1f32), (280.0, 0.1), (280.0, 0.4)] {
            let mut windows = SunShadowWindows::new();
            windows.sync_world_frame(&frame, target, view_dist, false);
            for normal in normals {
                for elev_deg in [10.0f32, 60.0] {
                    let elev = elev_deg.to_radians();
                    let tang_a = [normal[1], normal[2], normal[0]];
                    let sun_dir = [
                        normal[0] * elev.sin() + tang_a[0] * elev.cos(),
                        normal[1] * elev.sin() + tang_a[1] * elev.cos(),
                        normal[2] * elev.sin() + tang_a[2] * elev.cos(),
                    ];
                    let uni = windows.lower_uniform(
                        frame.grid.as_ref().unwrap(),
                        target,
                        sun_dir,
                        &plan,
                        SunShadowControl::None,
                    );
                    let uni_zero = windows.lower_uniform(
                        frame.grid.as_ref().unwrap(),
                        target,
                        sun_dir,
                        &plan,
                        SunShadowControl::ZeroOffset,
                    );
                    let axis = normal.iter().position(|&v| v != 0.0).unwrap();
                    let sign = normal[axis];
                    let face_coord =
                        if sign > 0.0 { 0.8 - target[axis] as f32 } else { 0.0 - target[axis] as f32 };
                    for u in 0..17 {
                        for v in 0..17 {
                            let mut pos = [0.0f32; 3];
                            pos[axis] = face_coord;
                            pos[(axis + 1) % 3] = -0.35 + 0.04375 * u as f32;
                            pos[(axis + 2) % 3] = -0.35 + 0.04375 * v as f32;
                            let vis = windows.trace_cpu(&uni, pos, normal, cell_m, [0.0; 3]);
                            samples += 1;
                            if vis < 0.99 {
                                acne += 1;
                            }
                            let vis_zero = windows.trace_cpu(&uni_zero, pos, normal, cell_m, [0.0; 3]);
                            zero_off_samples += 1;
                            if vis_zero < 0.99 {
                                zero_off_acne += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(samples > 10_000, "expected >= 10,000 samples, got {samples}");
        assert_eq!(acne, 0, "expected 0 acne across {samples} sunlit flat samples, got {acne}");
        assert!(
            zero_off_acne * 4 > zero_off_samples,
            "control ZeroOffset must trigger substantial self-shadow acne ({zero_off_acne}/{zero_off_samples})"
        );
    }

    fn validate_wgsl(src: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).map_err(|e| e.emit_to_string_with_path(src, "render_source.wgsl"))?;
        Ok(())
    }

    fn wgsl_constants_match(wgsl: &str) -> bool {
        wgsl.contains(&format!("const MAX_SUN_SHADOW_STEPS: u32 = {MAX_SUN_SHADOW_STEPS}u;"))
            && wgsl.contains(&format!("const MAX_LEVEL_STEPS: u32 = {MAX_LEVEL_STEPS}u;"))
            && wgsl.contains(&format!("const EDGE_FADE_BLOCKS: f32 = {EDGE_FADE_BLOCKS:.1};"))
            && wgsl.contains(&format!("const SUN_OCC_WORDS_PER_LEVEL: u32 = {SUN_OCC_WORDS_PER_LEVEL}u;"))
            && wgsl.contains(&format!("const SUN_MACRO_WORDS_PER_LEVEL: u32 = {SUN_MACRO_WORDS_PER_LEVEL}u;"))
            && wgsl.contains(&format!("const SUN_MACRO_WORD_OFFSET: u32 = {SUN_MACRO_WORD_OFFSET}u;"))
    }

    #[test]
    fn ss5_wgsl_validates_constants_match_loops_bounded_and_edge_fade_smooth() {
        let full = crate::world::render_source();
        assert_eq!(validate_wgsl(&full), Ok(()));

        let wgsl = fetch_source();
        assert!(wgsl_constants_match(wgsl));
        let without = full.replace(wgsl, "");
        assert!(validate_wgsl(&without).is_err(), "removing sun_shadow.wgsl must break validation");

        let drifted = wgsl.replace(
            &format!("const MAX_SUN_SHADOW_STEPS: u32 = {MAX_SUN_SHADOW_STEPS}u;"),
            "const MAX_SUN_SHADOW_STEPS: u32 = 64u;",
        );
        assert_ne!(drifted, wgsl);
        assert!(!wgsl_constants_match(&drifted));

        // Bounded traversal check: zero `loop` / `while` in `sun_shadow.wgsl` and bounded `for` loop.
        assert!(!wgsl.contains("loop {"), "unbounded loop forbidden in sun_shadow.wgsl");
        assert!(!wgsl.contains("while "), "while loop forbidden in sun_shadow.wgsl");
        assert!(wgsl.contains("for (var iter: u32 = 0u; iter < MAX_SUN_SHADOW_STEPS; iter = iter + 1u)"));

        // Edge fade monotonicity across the outer 16 blocks of level 2 (blocks -128..-112 from target).
        // `pitch = 0.1`, `levels = [0, 2, 4]`, so coarsest block_m = 1.6 m (16 voxels).
        // Brick `(2, (-14, 0, 0))` spans x = -1792..-1664 voxels = -179.2..-166.4 m = blocks -112..-104.
        // Putting a wall at local brick cell x = 8 (`-176.0..-175.6 m`, block -110) and testing at
        // x = -120 blocks (-192.0 m, midpoint of the 16-block fade band) casts a half-faded shadow.
        let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.1, supersample: 1 };
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[200, 200, 200]],
            ring: 16,
            levels: 4,
            world: 901,
            ..WorldFrame::default()
        };
        let mut brick_neg = Brick::empty(2, ChunkKey::new(-14, 0, 0));
        for lz in 0..12 {
            for ly in 0..32 {
                brick_neg.set([8, ly, lz]);
            }
        }
        frame.bricks_mut().insert((2, ChunkKey::new(-14, 0, 0)), Arc::new(brick_neg));
        let target = [0.0, 0.0, 0.0];
        let mut windows = SunShadowWindows::new();
        windows.sync_world_frame(&frame, target, 20.0, false);
        let plan = SunShadowBudget::default().plan([1280, 720]);
        let uni = windows.lower_uniform(&grid, target, [1.0, 0.0, 0.2], &plan, SunShadowControl::None);
        let uni_hard =
            windows.lower_uniform(&grid, target, [1.0, 0.0, 0.2], &plan, SunShadowControl::HardEdgeClip);

        // Wait: brick y spans 0..12.8 m (`ly = 0..32`), z spans 0..4.8 m (`lz = 0..12`).
        let pos_mid = [-120.0 * 1.6, 6.4, 0.0];
        let vis_mid = windows.trace_cpu(&uni, pos_mid, [0.0, 0.0, 1.0], 0.4, [0.0; 3]);
        assert!(
            (0.4..0.6).contains(&vis_mid),
            "smooth edge fade halfway through outer 16 blocks should lie around 0.5, got {vis_mid}"
        );
        let vis_hard = windows.trace_cpu(&uni_hard, pos_mid, [0.0, 0.0, 1.0], 0.4, [0.0; 3]);
        assert!(vis_hard < 0.01, "control HardEdgeClip stays binary 0 until volume boundary, got {vis_hard}");
    }

    #[test]
    fn ss6_budget_plan_clamps_rays_and_steps_emits_cap_badge_and_respects_control() {
        let def = SunShadowBudget::default();
        let p_1080 = def.plan([1920, 1080]);
        assert!(!p_1080.capped);
        assert_eq!(p_1080.max_steps, MAX_SUN_SHADOW_STEPS);
        assert!(p_1080.note.is_none());

        // Over 1080p ray budget (e.g. 1440p): steps scale down deterministically and cap badge is emitted.
        let p_1440 = def.plan([2560, 1440]);
        assert!(p_1440.capped);
        assert!(p_1440.max_steps < MAX_SUN_SHADOW_STEPS);
        assert!(p_1440.note.as_deref().is_some_and(|n| n.starts_with("sun shadows capped:")));

        // Explicit tight step/ray budget:
        let tight = SunShadowBudget {
            max_steps_per_ray: 64,
            max_rays_per_frame: 1000,
            max_steps_per_frame: 20_000,
            ..SunShadowBudget::default()
        };
        let p_tight = tight.plan([200, 100]); // 20,000 px => step limit = 1
        assert!(p_tight.capped);
        assert_eq!(p_tight.max_steps, 1);
        assert!(p_tight.note.as_deref().is_some_and(|n| n.starts_with("sun shadows capped:")));

        // Failing control: IgnoreBudgetCap ignores frame cap and emits no note.
        let ignored =
            SunShadowBudget { control: SunShadowControl::IgnoreBudgetCap, ..tight }.plan([200, 100]);
        assert!(!ignored.capped);
        assert_eq!(ignored.max_steps, 64);
        assert!(ignored.note.is_none());
    }

    #[test]
    fn sun_shadow_patch_wgsl_validates_and_s0_brick_stamp_matches_leaves() {
        assert_eq!(validate_wgsl(SUN_SHADOW_PATCH_WGSL), Ok(()));

        // Build synthetic L1 and L2 bricks via `Brick::set` (`cells.leaves` empty) and verify that
        // direct `brick.bits` / `ChunkBitStamp::from_s0_bits` stamping matches `smeared_subblock_cells`
        // + `stamp_leaves` across shifts `0..=5`.
        let mut l1 = Brick::empty(1, ChunkKey::new(1, 0, -1));
        for z in [0u32, 3, 7, 15, 22, 31] {
            for y in [0u32, 5, 16, 17, 30] {
                for x in [0u32, 1, 14, 15, 16, 31] {
                    l1.set([x, y, z]);
                }
            }
        }
        let mut l5 = Brick::empty(5, ChunkKey::new(0, 0, 0));
        l5.set([0, 0, 0]);
        l5.set([1, 2, 3]);
        l5.set([31, 15, 7]);

        let eff1 = l1.smeared_subblock_cells();
        let eff5 = l5.smeared_subblock_cells();
        let empty_lookup = StampLookup::default();

        for shift in 0..=5u32 {
            let b1_arc = Arc::new(l1.clone());
            let mut g_fast = BlockGrid::new(shift);
            let mut g_ref = BlockGrid::new(shift);
            let clip = Box3 { lo: [-1000, -1000, -1000], hi: [1000, 1000, 1000] };
            let mut cache = FastHashMap::default();
            stamp_brick(&mut g_fast, clip, 1, b1_arc.key, &b1_arc, &empty_lookup, &mut cache);
            stamp_leaves(
                &mut g_ref,
                clip,
                [b1_arc.key.x * 64, b1_arc.key.y * 64, b1_arc.key.z * 64],
                1,
                &eff1,
            );
            assert_eq!(g_fast.words(), g_ref.words(), "L1 brick mismatch at shift {shift}");

            let b5_arc = Arc::new(l5.clone());
            let mut g5_fast = BlockGrid::new(shift);
            let mut g5_ref = BlockGrid::new(shift);
            stamp_brick(&mut g5_fast, clip, 5, b5_arc.key, &b5_arc, &empty_lookup, &mut cache);
            stamp_leaves(&mut g5_ref, clip, [0, 0, 0], 5, &eff5);
            assert_eq!(g5_fast.words(), g5_ref.words(), "L5 brick mismatch at shift {shift}");
        }
    }

    #[test]
    fn sync_world_frame_revision_fast_path_matches_full_fingerprint() {
        use cav_core::voxel::Leaf;
        use cav_core::voxel::world::{ChunkCells, WorldGrid};
        let mut frame = WorldFrame {
            grid: Some(WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.25, supersample: 1 }),
            world: 42,
            revision: 1,
            ..WorldFrame::default()
        };
        let k0 = ChunkKey::new(0, 0, 0);
        frame.chunks_mut().insert(
            k0,
            Arc::new(ChunkCells {
                key: k0,
                leaves: vec![Leaf { key: 0, level: 3, count: 1, material: 0 }],
                palette: vec![0],
            }),
        );

        let mut fast = SunShadowWindows::new();
        let mut full = SunShadowWindows::new();

        for step in 0..4 {
            let target = [f64::from(step) * 0.5, 0.0, 0.0];
            fast.sync_world_frame(&frame, target, 60.0, false);
            let mut unversioned = frame.clone();
            unversioned.revision = 0;
            full.sync_world_frame(&unversioned, target, 60.0, false);
            for lvl in 0..SUN_SHADOW_LEVELS {
                assert_eq!(
                    fast.windows.words(lvl),
                    full.windows.words(lvl),
                    "step {step} level {lvl} mismatch"
                );
            }
        }

        // Bumping revision on a new chunk arrival must sync the new chunk identically.
        let k1 = ChunkKey::new(1, 0, 0);
        frame.chunks_mut().insert(
            k1,
            Arc::new(ChunkCells {
                key: k1,
                leaves: vec![Leaf { key: 0, level: 2, count: 1, material: 0 }],
                palette: vec![0],
            }),
        );
        frame.revision = 2;
        fast.sync_world_frame(&frame, [1.5, 0.0, 0.0], 60.0, false);
        let mut unversioned = frame.clone();
        unversioned.revision = 0;
        full.sync_world_frame(&unversioned, [1.5, 0.0, 0.0], 60.0, false);
        for lvl in 0..SUN_SHADOW_LEVELS {
            assert_eq!(fast.windows.words(lvl), full.windows.words(lvl), "post-bump level {lvl} mismatch");
        }
    }

    #[test]
    fn sun_shadow_macroblock_skip_matches_voxel_dda_bit_for_bit_across_rays_and_patches() {
        let mut voxels = Vec::new();
        for y in 0..32 {
            for x in 0..32 {
                voxels.push([x, y, 0]);
            }
        }
        // Wall + narrow pillar + overhanging ledge to create grazing, solid, and empty rays.
        for z in 1..=14 {
            for y in 6..20 {
                for x in 14..=15 {
                    voxels.push([x, y, z]);
                }
            }
        }
        for z in 1..=20 {
            voxels.push([24, 24, z]);
        }
        for z in 12..=13 {
            for y in 8..16 {
                for x in 16..=22 {
                    voxels.push([x, y, z]);
                }
            }
        }
        let pitch = 0.25;
        let (mut frame, _) = build_frame_from_voxels(
            pitch,
            &voxels,
            &[ChunkKey::new(0, 0, 0)],
            &[(1, ChunkKey::new(1, 0, 0))],
        );
        frame.revision = 1;

        let mut windows = SunShadowWindows::new();
        let target = [2.0, 2.0, 0.25];
        windows.sync_world_frame(&frame, target, 40.0, false);

        // Verify macro_occ bitset matches exhaustive 8×8×8 scan on every level.
        for lvl in 0..SUN_SHADOW_LEVELS {
            let words = windows.windows().words(lvl);
            let macro_w = windows.macro_words(lvl);
            for mz in 0..32usize {
                for my in 0..32usize {
                    let mut expected = 0u32;
                    for mx in 0..32usize {
                        let mut any_solid = false;
                        for dz in 0..8usize {
                            for dy in 0..8usize {
                                let w = words[(mz * 8 + dz) * 256 * 8 + (my * 8 + dy) * 8 + (mx >> 2)];
                                if ((w >> ((mx & 3) * 8)) & 0xFF) != 0 {
                                    any_solid = true;
                                }
                            }
                        }
                        if any_solid {
                            expected |= 1u32 << mx;
                        }
                    }
                    assert_eq!(
                        macro_w[mz * 32 + my],
                        expected,
                        "macro_occ mismatch at lvl={lvl} my={my} mz={mz}"
                    );
                }
            }
        }

        let plan = SunShadowBudget::default().plan([1280, 720]);
        let dirs = [
            [1.0f32, 0.0, 1.0],  // exact 45-degree diagonal
            [1.0, 0.0, 0.2],     // grazing low sun
            [-0.7, 0.4, 0.8],    // arbitrary oblique
            [0.0, 1.0, 0.001],   // nearly horizontal
            [0.35, -0.85, 0.42], // negative y
        ];
        let normals = [[0.0f32, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];

        let check_parity = |win: &SunShadowWindows, tgt: [f64; 3], label: &str| {
            let uni =
                win.lower_uniform(frame.grid.as_ref().unwrap(), tgt, dirs[0], &plan, SunShadowControl::None);
            let _ = uni;
            let mut total_voxel_steps = 0u64;
            let mut total_macro_steps = 0u64;
            for &dir in &dirs {
                let u =
                    win.lower_uniform(frame.grid.as_ref().unwrap(), tgt, dir, &plan, SunShadowControl::None);
                for &n in &normals {
                    for ix in -6..=10 {
                        for iy in -6..=10 {
                            let pos = [ix as f32 * 0.5, iy as f32 * 0.5, 0.25];
                            let (vis_m, steps_m) =
                                win.trace_cpu_with_steps(&u, pos, n, 0.25, [0.0, 0.0, 10.0], true);
                            let (vis_v, steps_v) =
                                win.trace_cpu_with_steps(&u, pos, n, 0.25, [0.0, 0.0, 10.0], false);
                            assert_eq!(
                                vis_m.to_bits(),
                                vis_v.to_bits(),
                                "{label}: macro vs voxel bit mismatch at pos={pos:?} dir={dir:?} n={n:?}: {vis_m} vs {vis_v}"
                            );
                            total_macro_steps += u64::from(steps_m);
                            total_voxel_steps += u64::from(steps_v);
                        }
                    }
                }
            }
            assert!(
                total_macro_steps < total_voxel_steps,
                "{label}: macroblock skip must reduce DDA steps ({total_macro_steps} vs {total_voxel_steps})"
            );
        };

        check_parity(&windows, target, "initial");

        // Incremental patch 1: add a distant chunk + pan target by > 1 block (incremental window shift).
        let k_new = ChunkKey::new(1, 1, 0);
        let leaves = (0..16u32)
            .map(|z| Leaf { key: morton::encode([4, 4, z]), level: 0, count: 1, material: 0 })
            .collect();
        Arc::make_mut(&mut frame.chunks)
            .insert(k_new, Arc::new(ChunkCells { key: k_new, leaves, palette: vec![1] }));
        frame.revision = 2;
        let target2 = [3.25, 2.75, 0.25];
        windows.sync_world_frame(&frame, target2, 40.0, false);
        check_parity(&windows, target2, "post-patch-add");

        // Incremental patch 2: remove `k_new` chunk (`(1, 1, 0)`) and pan across empty space; verify macro bits clear.
        Arc::make_mut(&mut frame.chunks).remove(&k_new);
        frame.revision = 3;
        let target3 = [6.5, 6.0, 0.25];
        windows.sync_world_frame(&frame, target3, 40.0, false);
        check_parity(&windows, target3, "post-patch-clear");
    }

    #[test]
    fn sun_shadow_clear_box_partial_and_final_voxel_updates_macro_occ() {
        let mut grid = BlockGrid::new(0);
        let mut macro_occ = [0u32; SUN_MACRO_WORDS_PER_LEVEL as usize];
        let mut dirty_wx = [0u8; 1024];
        // Both blocks reside inside macroblock (mx=1, my=2, mz=3) spanning [8..16, 16..24, 24..32].
        let b0 = [9i64, 17, 25];
        let b1 = [14i64, 22, 30];
        grid.set(b0, true);
        grid.set(b1, true);
        mark_macro_box(&mut dirty_wx, Box3 { lo: b0, hi: [b0[0] + 1, b0[1] + 1, b0[2] + 1] });
        mark_macro_box(&mut dirty_wx, Box3 { lo: b1, hi: [b1[0] + 1, b1[1] + 1, b1[2] + 1] });
        rebuild_dirty_macro_slabs(grid.words(), grid.dirty_z(), &mut dirty_wx, &mut macro_occ);
        grid.clear_dirty_z();
        let bit_set = |occ: &[u32; SUN_MACRO_WORDS_PER_LEVEL as usize]| ((occ[3 * 32 + 2] >> 1) & 1) == 1;
        assert!(bit_set(&macro_occ), "macroblock bit must be set when b0 & b1 are solid");

        // Partial clear: remove b0 only; b1 remains inside the same macroblock -> bit MUST stay 1.
        let b0_box = Box3 { lo: b0, hi: [b0[0] + 1, b0[1] + 1, b0[2] + 1] };
        grid.clear_box(b0_box.lo, b0_box.hi);
        mark_macro_box(&mut dirty_wx, b0_box);
        rebuild_dirty_macro_slabs(grid.words(), grid.dirty_z(), &mut dirty_wx, &mut macro_occ);
        grid.clear_dirty_z();
        assert!(bit_set(&macro_occ), "partial clear leaving b1 must keep macroblock bit = 1");

        // Final clear: remove last remaining voxel b1 -> macroblock bit MUST drop to 0.
        let b1_box = Box3 { lo: b1, hi: [b1[0] + 1, b1[1] + 1, b1[2] + 1] };
        grid.clear_box(b1_box.lo, b1_box.hi);
        mark_macro_box(&mut dirty_wx, b1_box);
        rebuild_dirty_macro_slabs(grid.words(), grid.dirty_z(), &mut dirty_wx, &mut macro_occ);
        grid.clear_dirty_z();
        assert!(!bit_set(&macro_occ), "clearing final voxel must drop macroblock bit to 0");
    }

    #[test]
    fn sun_shadow_macroblock_skip_preserves_step_caps_and_diagonal_ties() {
        // 1. Exact step cap test (`max_steps = 10`, empty x=128..139, solid x=140):
        //    In world block coords around target [0.5, 0.5, 0.5] (pitch=1.0), idx[0]=128 sits at target block 0.
        //    Place a solid wall at world voxel x = 12 (idx[0] = 140), leaving 128..139 empty air.
        let mut voxels = Vec::new();
        for z in -4..=12 {
            for y in -4..=12 {
                voxels.push([12, y, z]);
            }
        }
        // Also place an obstacle reachable under production caps crossing k=0 -> k=1 -> k=2 (at x=76, z=76).
        for z in -4..=80 {
            for y in -8..=8 {
                voxels.push([76, y, z]);
            }
        }
        // Build across affected chunks: x=0 (0..31) and x=2 (64..95), with L1 brick for coarse coverage.
        let (frame, _) = build_frame_from_voxels(
            1.0,
            &voxels,
            &[
                ChunkKey::new(0, 0, 0),
                ChunkKey::new(0, -1, 0),
                ChunkKey::new(0, 0, -1),
                ChunkKey::new(2, 0, 0),
                ChunkKey::new(2, 0, 2),
            ],
            &[(1, ChunkKey::new(1, 0, 0))],
        );
        let mut windows = SunShadowWindows::new();
        let target = [0.5, 0.5, 0.5];
        windows.sync_world_frame(&frame, target, 180.0, false);

        // Case A: max_steps=10 with solid wall at +12 blocks (idx 140, empty 128..139).
        let cap10 = SunShadowPlan {
            max_steps: 10,
            level_steps: MAX_LEVEL_STEPS,
            max_distance_m: 0.0,
            capped: true,
            note: None,
        };
        let u10_zero = windows.lower_uniform(
            frame.grid.as_ref().unwrap(),
            target,
            [1.0, 0.0, 0.0],
            &cap10,
            SunShadowControl::ZeroOffset,
        );
        let (vm10, sm10) =
            windows.trace_cpu_with_steps(&u10_zero, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0, [0.0; 3], true);
        let (vv10, sv10) =
            windows.trace_cpu_with_steps(&u10_zero, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0, [0.0; 3], false);
        assert_eq!(vm10.to_bits(), vv10.to_bits(), "max_steps=10 cap parity failed");
        assert_eq!(vm10, 1.0, "10-step cap must not reach solid wall at +12 blocks");
        assert!(
            sm10 < sv10,
            "macro skip must still save iterations before hitting cap=10 ({sm10} vs {sv10})"
        );

        // Case B: production caps (128, 64) crossing k=0 -> k=1 -> k=2 & diagonal tie rays.
        let prod = SunShadowBudget::default().plan([1280, 720]);
        assert_eq!(prod.max_steps, MAX_SUN_SHADOW_STEPS);
        assert_eq!(prod.level_steps, MAX_LEVEL_STEPS);
        for dir in [
            [1.0_f32, 0.0, 0.0],
            [1.0, 1.0, 0.0],   // exact 45-degree XY tie
            [1.0, 1.0, 1.0],   // exact 3-axis XYZ tie
            [2.0, 1.0, 0.0],   // rational 2:1 interior tie
            [1.0, 0.12, 0.05], // shallow grazing crossing level boundary k=0 -> 1 -> 2
        ] {
            for ctrl in [SunShadowControl::ZeroOffset, SunShadowControl::None] {
                let u = windows.lower_uniform(frame.grid.as_ref().unwrap(), target, dir, &prod, ctrl);
                for &n in &[[1.0_f32, 0.0, 0.0], [0.0, 0.0, 1.0]] {
                    for &pos in
                        &[[0.0_f32, 0.0, 0.0], [-4.0, -3.5, 0.0], [-10.0, 0.0, 1.0], [-52.0, 0.0, 0.0]]
                    {
                        let (vm, _) = windows.trace_cpu_with_steps(&u, pos, n, 1.0, [0.0; 3], true);
                        let (vv, _) = windows.trace_cpu_with_steps(&u, pos, n, 1.0, [0.0; 3], false);
                        assert_eq!(
                            vm.to_bits(),
                            vv.to_bits(),
                            "dir={dir:?} ctrl={ctrl:?} pos={pos:?}: {vm} vs {vv}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sun_shadow_scene_macroblock_step_reduction_parity() {
        let plan = SunShadowBudget::default().plan([1280, 720]);
        for (scene_name, target, sun_dir) in [
            ("alpine-valley", [-6.0_f64, 14.0, 20.0], [0.55_f32, -0.45, 0.70]),
            ("aegean-village", [0.0_f64, 10.0, 14.0], [0.60_f32, -0.35, 0.72]),
        ] {
            let spec = cav_sim::load(scene_name).expect("load library scene");
            let world_spec = spec.world.as_ref().expect("world scene");
            let world = cav_sim::world::World::new(world_spec);
            let cell = world.grid.pitch * 32.0;
            let cx0 = (target[0] / cell).floor() as i64;
            let cy0 = (target[1] / cell).floor() as i64;
            let cz0 = (target[2] / cell).floor() as i64;
            let mut chunks = BTreeMap::new();
            let mut bricks = BTreeMap::new();
            for z in (cz0 - 1)..=(cz0 + 1) {
                for y in (cy0 - 1)..=(cy0 + 1) {
                    for x in (cx0 - 1)..=(cx0 + 1) {
                        let key = ChunkKey::new(x, y, z);
                        if let Some(chunk) = world.chunk(key).expect("voxelise chunk") {
                            let cells = Arc::new(ChunkCells::of(&chunk));
                            if let Some(b) = world.brick(1, key.parent()) {
                                bricks.insert((1, key.parent()), Arc::new(b));
                            } else {
                                bricks.insert((1, key.parent()), Arc::new(Brick::of_cells(&cells)));
                            }
                            chunks.insert(key, cells);
                        }
                    }
                }
            }
            let frame = WorldFrame {
                grid: Some(world.grid),
                ring: cav_sim::world::clipmap::ring(world_spec.lod.error_px),
                levels: 2,
                chunks: Arc::new(chunks),
                bricks: Arc::new(bricks),
                world: world_spec.hash(),
                revision: 1,
                ..WorldFrame::default()
            };
            let mut windows = SunShadowWindows::new();
            windows.sync_world_frame(&frame, target, 120.0, false);
            let uni = windows.lower_uniform(
                frame.grid.as_ref().unwrap(),
                target,
                sun_dir,
                &plan,
                SunShadowControl::None,
            );
            let pitch = world.grid.pitch as f32;
            let mut macro_steps = 0u64;
            let mut voxel_steps = 0u64;
            let mut rays = 0u64;
            for ix in -6..=6 {
                for iy in -6..=6 {
                    for iz in [-4, 0, 4] {
                        let pos = [ix as f32 * 2.5, iy as f32 * 2.5, iz as f32 * 1.5];
                        let (vm, sm) = windows.trace_cpu_with_steps(
                            &uni,
                            pos,
                            [0.0, 0.0, 1.0],
                            pitch,
                            [0.0, 0.0, 40.0],
                            true,
                        );
                        let (vv, sv) = windows.trace_cpu_with_steps(
                            &uni,
                            pos,
                            [0.0, 0.0, 1.0],
                            pitch,
                            [0.0, 0.0, 40.0],
                            false,
                        );
                        assert_eq!(
                            vm.to_bits(),
                            vv.to_bits(),
                            "{scene_name}: macro vs voxel mismatch at pos={pos:?}"
                        );
                        macro_steps += u64::from(sm);
                        voxel_steps += u64::from(sv);
                        rays += 1;
                    }
                }
            }
            let pct = 100.0 * (1.0 - (macro_steps as f64 / voxel_steps.max(1) as f64));
            eprintln!(
                "SUN_SHADOW_PERF scene={scene_name} rays={rays} macro_steps={macro_steps} voxel_steps={voxel_steps} reduction={pct:.2}%"
            );
            assert!(
                macro_steps < voxel_steps,
                "{scene_name}: expected macro_steps ({macro_steps}) < voxel_steps ({voxel_steps})"
            );
        }
    }

    #[test]
    fn sun_shadow_macro_skip_wgsl_validates_in_naga_and_hoisted_ties_match_reference() {
        // Validate the combined sun_shadow + world render WGSL source with Naga.
        let world_src = crate::world::render_source();
        let module =
            naga::front::wgsl::parse_str(&world_src).map_err(|e| e.emit_to_string(&world_src)).unwrap();
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).unwrap();

        // Verify hoisted `abs_d` and `sa == 1 || sb == 1` O(1) fast paths match the brute-force
        // division loop across all step counts `0..=8` and tie offsets.
        let ref_pair = |sa: i32, ta: f32, da: f32, sb: i32, tb: f32, db: f32, eps: f32| -> i32 {
            if sa <= 0 || sb <= 0 {
                return 0;
            }
            if (ta - tb).abs() <= eps && (da - db).abs() * (sa.max(sb) as f32) <= eps {
                return sa.min(sb);
            }
            let mut ties = 0;
            for i in 0..sa {
                let t = ta + (i as f32) * da;
                let j = ((t - tb) / db).round() as i32;
                if j >= 0 && j < sb && (t - (tb + (j as f32) * db)).abs() <= eps {
                    ties += 1;
                }
            }
            ties
        };
        let dirs = [[0.55_f32, -0.45, 0.70], [0.70710677, -0.70710677, 0.01], [0.3, 0.6, 0.74]];
        for d in dirs {
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let dir = [d[0] / len, d[1] / len, d[2] / len];
            let abs_d = [dir[0].abs(), dir[1].abs(), dir[2].abs()];
            let inv_dir = [1.0 / abs_d[0], 1.0 / abs_d[1], 1.0 / abs_d[2]];
            let t_max = [0.37 * inv_dir[0], 0.37 * inv_dir[1], 0.81 * inv_dir[2]];
            let eps = 1.0e-5;
            for sx in 0..=5 {
                for sy in 0..=5 {
                    for sz in 0..=5 {
                        let got = macro_dda_steps([sx, sy, sz], t_max, inv_dir, abs_d, eps);
                        let raw = sx + sy + sz;
                        let active = usize::from(sx > 0) + usize::from(sy > 0) + usize::from(sz > 0);
                        let want = if active <= 1 {
                            raw.max(0) as u32
                        } else {
                            let t_xy = ref_pair(sx, t_max[0], inv_dir[0], sy, t_max[1], inv_dir[1], eps);
                            let t_xz = ref_pair(sx, t_max[0], inv_dir[0], sz, t_max[2], inv_dir[2], eps);
                            let mut t_yz = 0;
                            if sy > 0
                                && sz > 0
                                && !(sx > 0
                                    && (t_max[0] - t_max[1]).abs() <= eps
                                    && (inv_dir[0] - inv_dir[1]).abs() * (sx.max(sy) as f32) <= eps)
                            {
                                if (t_max[1] - t_max[2]).abs() <= eps
                                    && (inv_dir[1] - inv_dir[2]).abs() * (sy.max(sz) as f32) <= eps
                                    && sx == 0
                                {
                                    t_yz = sy.min(sz);
                                } else {
                                    for i in 0..sy {
                                        let t = t_max[1] + (i as f32) * inv_dir[1];
                                        let jz = ((t - t_max[2]) / inv_dir[2]).round() as i32;
                                        if jz >= 0
                                            && jz < sz
                                            && (t - (t_max[2] + (jz as f32) * inv_dir[2])).abs() <= eps
                                        {
                                            let jx = ((t - t_max[0]) / inv_dir[0]).round() as i32;
                                            let tx = sx > 0
                                                && jx >= 0
                                                && jx < sx
                                                && (t - (t_max[0] + (jx as f32) * inv_dir[0])).abs() <= eps;
                                            if !tx {
                                                t_yz += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            (raw - t_xy - t_xz - t_yz).max(1) as u32
                        };
                        assert_eq!(
                            got,
                            want,
                            "macro_dda_steps mismatch for s={:?} dir={dir:?}",
                            [sx, sy, sz]
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "paired Wave 8G release CPU microbenchmark"]
    fn opt_wave8g_bench_sun_shadow_macro() {
        use std::hint::black_box;
        use std::time::Instant;

        let ref_pair = |sa: i32, ta: f32, da: f32, sb: i32, tb: f32, db: f32, eps: f32| -> i32 {
            if sa <= 0 || sb <= 0 {
                return 0;
            }
            if (ta - tb).abs() <= eps && (da - db).abs() * (sa.max(sb) as f32) <= eps {
                return sa.min(sb);
            }
            let mut ties = 0;
            for i in 0..sa {
                let t = ta + (i as f32) * da;
                let j = ((t - tb) / db).round() as i32;
                if j >= 0 && j < sb && (t - (tb + (j as f32) * db)).abs() <= eps {
                    ties += 1;
                }
            }
            ties
        };
        let ref_yz = |s: [i32; 3], t_max: [f32; 3], inv_dir: [f32; 3], eps: f32| -> i32 {
            let [sx, sy, sz] = s;
            if sy <= 0 || sz <= 0 {
                return 0;
            }
            if sx > 0
                && (t_max[0] - t_max[1]).abs() <= eps
                && (inv_dir[0] - inv_dir[1]).abs() * (sx.max(sy) as f32) <= eps
            {
                return 0;
            }
            if (t_max[1] - t_max[2]).abs() <= eps
                && (inv_dir[1] - inv_dir[2]).abs() * (sy.max(sz) as f32) <= eps
                && sx == 0
            {
                return sy.min(sz);
            }
            let mut ties = 0;
            for i in 0..sy {
                let t = t_max[1] + (i as f32) * inv_dir[1];
                let jz = ((t - t_max[2]) / inv_dir[2]).round() as i32;
                if jz >= 0 && jz < sz && (t - (t_max[2] + (jz as f32) * inv_dir[2])).abs() <= eps {
                    let jx = ((t - t_max[0]) / inv_dir[0]).round() as i32;
                    let tx = sx > 0
                        && jx >= 0
                        && jx < sx
                        && (t - (t_max[0] + (jx as f32) * inv_dir[0])).abs() <= eps;
                    if !tx {
                        ties += 1;
                    }
                }
            }
            ties
        };
        let ref_dda = |s: [i32; 3], t_max: [f32; 3], inv_dir: [f32; 3], eps: f32| -> u32 {
            let raw = s[0] + s[1] + s[2];
            let active = usize::from(s[0] > 0) + usize::from(s[1] > 0) + usize::from(s[2] > 0);
            if active <= 1 {
                return raw.max(0) as u32;
            }
            let t_xy = ref_pair(s[0], t_max[0], inv_dir[0], s[1], t_max[1], inv_dir[1], eps);
            let t_xz = ref_pair(s[0], t_max[0], inv_dir[0], s[2], t_max[2], inv_dir[2], eps);
            let t_yz = ref_yz(s, t_max, inv_dir, eps);
            (raw - t_xy - t_xz - t_yz).max(1) as u32
        };

        let d = [0.55_f32, -0.45, 0.70];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let abs_d = [(d[0] / len).abs(), (d[1] / len).abs(), (d[2] / len).abs()];
        let inv_dir = [1.0 / abs_d[0], 1.0 / abs_d[1], 1.0 / abs_d[2]];
        let t_max = [0.37 * inv_dir[0], 0.37 * inv_dir[1], 0.81 * inv_dir[2]];
        let eps = 1.0e-5;
        let cases: Vec<[i32; 3]> =
            (0..1000).map(|k| [1 + (k % 8), 1 + ((k / 8) % 8), 1 + ((k / 64) % 8)]).collect();

        let t0 = Instant::now();
        let mut acc_before = 0u64;
        for _ in 0..1000 {
            for &s in &cases {
                acc_before += u64::from(ref_dda(black_box(s), t_max, inv_dir, eps));
            }
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mut acc_after = 0u64;
        for _ in 0..1000 {
            for &s in &cases {
                acc_after += u64::from(macro_dda_steps(black_box(s), t_max, inv_dir, abs_d, eps));
            }
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(acc_before, acc_after);
        eprintln!(
            "WAVE8G_BENCH sun_macro_dda_1m before_ms={before_ms:.2} after_ms={after_ms:.2} sum={acc_after}"
        );
    }

    #[test]
    fn incremental_sun_shadow_scroll_macro_and_streaming_match_full_rebuild() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let sim_world = cav_sim::world::World::new(world_spec);

        let mut all_chunks = std::collections::BTreeMap::new();
        for kz in -1..=1 {
            for ky in -2..=2 {
                for kx in -2..=2 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Ok(Some(c)) = sim_world.chunk(key) {
                        all_chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                    }
                }
            }
        }
        let mut all_bricks = std::collections::BTreeMap::new();
        for lvl in 1u8..=2 {
            for kz in -1..=0 {
                for ky in -1..=0 {
                    for kx in -1..=0 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Some(b) = sim_world.brick(lvl, key) {
                            all_bricks.insert((lvl, key), Arc::new(b));
                        }
                    }
                }
            }
        }
        // Start with half the chunks/bricks so subsequent steps exercise streaming arrivals (`occ_changed`).
        let split = all_chunks.len() / 2;
        let initial_chunks: std::collections::BTreeMap<_, _> =
            all_chunks.iter().take(split).map(|(k, v)| (*k, Arc::clone(v))).collect();
        let initial_bricks: std::collections::BTreeMap<_, _> =
            all_bricks.iter().take(1).map(|(k, v)| (*k, Arc::clone(v))).collect();
        let mut frame = WorldFrame {
            grid: Some(sim_world.grid),
            chunks: Arc::new(initial_chunks),
            bricks: Arc::new(initial_bricks),
            world: 77,
            revision: 1,
            ..Default::default()
        };

        let mut inc = SunShadowWindows::new();
        let mut target = [0.0, 0.0, 0.0];
        let view_dist = 120.0;
        inc.sync_world_frame(&frame, target, view_dist, false);
        for k in 0..SUN_SHADOW_LEVELS {
            inc.windows.clean(k);
        }

        // Step 1..3: 1-block X, Y, Z scrolls with stationary occupancy (`occ_changed == false`).
        let pitch = sim_world.grid.pitch;
        for step_delta in [[pitch, 0.0, 0.0], [0.0, pitch, 0.0], [0.0, 0.0, pitch]] {
            for a in 0..3 {
                target[a] += step_delta[a];
            }
            inc.sync_world_frame(&frame, target, view_dist, false);
            assert!(inc.windows().is_dirty(0), "level 0 must scroll by 1 block");
            for k in 0..SUN_SHADOW_LEVELS {
                if inc.windows().is_dirty(k) {
                    assert!(inc.pure_entering_only[k], "dirty level {k} must stay in pure_entering_only");
                    inc.windows.clean(k);
                }
            }
        }

        // Step 4: streaming arrival of remaining chunks/bricks + simultaneous 1-block X scroll (`occ_changed == true`).
        frame.chunks = Arc::new(all_chunks);
        frame.bricks = Arc::new(all_bricks);
        frame.revision = 2;
        target[0] += pitch;
        inc.sync_world_frame(&frame, target, view_dist, false);
        assert!(inc.windows().is_dirty(0), "level 0 must be dirty on streaming + X scroll");
        for (k, &pure) in inc.pure_entering_only.iter().enumerate() {
            if inc.windows().is_dirty(k) {
                assert!(
                    pure,
                    "level {k}: streaming arrival without reset must keep pure_entering_only active"
                );
            }
        }

        let assert_parity = |inc_win: &SunShadowWindows, f: &WorldFrame, tgt: [f64; 3], label: &str| {
            let mut fresh_win = SunShadowWindows::new();
            fresh_win.sync_world_frame(f, tgt, view_dist, false);
            for k in 0..SUN_SHADOW_LEVELS {
                assert_eq!(
                    inc_win.windows().words(k),
                    fresh_win.windows().words(k),
                    "{label} level {k}: incremental sun-shadow fine words must match fresh rebuild"
                );
                assert_eq!(
                    inc_win.macro_words(k),
                    fresh_win.macro_words(k),
                    "{label} level {k}: incremental sun-shadow macro_occ must match fresh rebuild"
                );
            }
        };
        assert_parity(&inc, &frame, target, "step4-scroll-stream");

        // Step 5: Finer L1 brick arriving under an existing coarser L2 brick whose solid cells
        // become air in L1 must clear ghost solid bits via `restamp_boxes`.
        let mut l2_solid = Brick::empty(2, ChunkKey::new(0, 0, 0));
        l2_solid.set([12, 0, 0]);
        l2_solid.set([13, 0, 0]);
        Arc::make_mut(&mut frame.bricks).insert((2, ChunkKey::new(0, 0, 0)), Arc::new(l2_solid));
        frame.revision += 1;
        inc.sync_world_frame(&frame, target, view_dist, false);
        for k in 0..SUN_SHADOW_LEVELS {
            inc.windows.clean(k);
        }
        let mut l1_mostly_air = Brick::empty(1, ChunkKey::new(1, 0, 0));
        // Only `[15, 0, 0]` is solid; L2 cells `[12,0,0]` / `[13,0,0]` become air and must clear.
        l1_mostly_air.set([15, 0, 0]);
        Arc::make_mut(&mut frame.bricks).insert((1, ChunkKey::new(1, 0, 0)), Arc::new(l1_mostly_air));
        frame.revision += 1;
        inc.sync_world_frame(&frame, target, view_dist, false);
        assert_parity(&inc, &frame, target, "step5-l1-under-l2");
        for k in 0..SUN_SHADOW_LEVELS {
            inc.windows.clean(k);
        }

        // Step 6: L0 chunk arriving under a level-5 coarse brick with solid cells that are air in L0
        // must clear ghost solid bits via `max_prev_brick_lvl`.
        let mut l5_solid = Brick::empty(5, ChunkKey::new(0, 0, 0));
        l5_solid.set([0, 3, 0]);
        Arc::make_mut(&mut frame.bricks).insert((5, ChunkKey::new(0, 0, 0)), Arc::new(l5_solid));
        frame.revision += 1;
        inc.sync_world_frame(&frame, target, view_dist, false);
        for k in 0..SUN_SHADOW_LEVELS {
            inc.windows.clean(k);
        }
        let l0_key = ChunkKey::new(0, 3, 0);
        let l0_air_except_one = ChunkCells {
            key: l0_key,
            leaves: vec![Leaf { key: morton::encode([15, 15, 15]), level: 0, count: 1, material: 0 }],
            palette: vec![1],
        };
        Arc::make_mut(&mut frame.chunks).insert(l0_key, Arc::new(l0_air_except_one));
        frame.revision += 1;
        inc.sync_world_frame(&frame, target, view_dist, false);
        assert_parity(&inc, &frame, target, "step6-l0-under-l5");
        for k in 0..SUN_SHADOW_LEVELS {
            inc.windows.clean(k);
        }

        // Step 7: Evicting the L0 chunk exposes the underlying L5 coarse brick (`restamp_boxes`).
        Arc::make_mut(&mut frame.chunks).remove(&l0_key);
        frame.revision += 1;
        inc.sync_world_frame(&frame, target, view_dist, false);
        assert_parity(&inc, &frame, target, "step7-evict-l0-expose-l5");
    }
}
