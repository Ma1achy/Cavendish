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

use std::collections::HashSet;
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
/// Total GPU occupancy buffer size across all 3 levels (`6.00 MiB`).
pub const SUN_SHADOW_BUFFER_BYTES: u64 = (SUN_SHADOW_LEVELS * WINDOW_WORDS * size_of::<u32>()) as u64;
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
    last_omit_coarse: bool,
    stamped_chunks: [HashSet<(ChunkKey, usize)>; SUN_SHADOW_LEVELS],
    stamped_bricks: [HashSet<((u8, ChunkKey), usize)>; SUN_SHADOW_LEVELS],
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
            last_omit_coarse: false,
            stamped_chunks: Default::default(),
            stamped_bricks: Default::default(),
        }
    }

    /// Underlying [`ShadowWindows`] holding the three toroidal [`BlockGrid`]s.
    #[must_use]
    pub fn windows(&self) -> &ShadowWindows {
        &self.windows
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
            self.levels = levels;
            self.windows = ShadowWindows::with_levels(levels);
            for s in &mut self.stamped_chunks {
                s.clear();
            }
            for s in &mut self.stamped_bricks {
                s.clear();
            }
            self.last_world = Some(frame.world);
            self.last_omit_coarse = omit_coarse_bricks;
        }
        let grid_origin = grid.origin.to_array();
        for k in 0..SUN_SHADOW_LEVELS {
            let shift = levels[k];
            let block_m = grid.pitch * f64::from(1u32 << shift);
            let c = [0, 1, 2].map(|a| ((target[a] - grid_origin[a]) / block_m).floor() as i64);
            let want =
                Box3 { lo: c.map(|v| v - i64::from(WINDOW) / 2), hi: c.map(|v| v + i64::from(WINDOW) / 2) };
            let moved = self.windows.sync_box_with(k, want, |block_grid, entering| {
                stamp_boxes(block_grid, entering, frame, omit_coarse_bricks, None);
            });
            if moved {
                // Keep tracked pointers only for items that still exist so newly streamed items
                // arriving in subsequent frames are detected cleanly.
                self.stamped_chunks[k].retain(|(ck, ptr)| {
                    frame.chunks.get(ck).is_some_and(|c_arc| Arc::as_ptr(c_arc) as usize == *ptr)
                });
                self.stamped_bricks[k].retain(|(bk, ptr)| {
                    frame.bricks.get(bk).is_some_and(|b_arc| Arc::as_ptr(b_arc) as usize == *ptr)
                });
                record_overlapping_items(
                    want,
                    shift,
                    frame,
                    omit_coarse_bricks,
                    &mut self.stamped_chunks[k],
                    &mut self.stamped_bricks[k],
                );
            } else {
                // Check for any newly resident chunks/bricks inside `want` not yet stamped.
                let new_chunks: Vec<(ChunkKey, &Arc<ChunkCells>)> = frame
                    .chunks
                    .iter()
                    .filter(|(ck, c_arc)| {
                        chunk_overlaps_box(**ck, shift, want)
                            && !self.stamped_chunks[k].contains(&(**ck, Arc::as_ptr(*c_arc) as usize))
                    })
                    .map(|(ck, c_arc)| (*ck, c_arc))
                    .collect();
                let new_bricks: Vec<((u8, ChunkKey), &Arc<Brick>)> = if omit_coarse_bricks {
                    Vec::new()
                } else {
                    frame
                        .bricks
                        .iter()
                        .filter(|((lvl, bk), b_arc)| {
                            *lvl > 0
                                && brick_overlaps_box(*lvl, *bk, shift, want)
                                && !self.stamped_bricks[k]
                                    .contains(&((*lvl, *bk), Arc::as_ptr(*b_arc) as usize))
                        })
                        .map(|(k_b, b_arc)| (*k_b, b_arc))
                        .collect()
                };
                if !new_chunks.is_empty() || !new_bricks.is_empty() {
                    let block_grid = self.windows.grid_mut_dirty(k);
                    for &(ck, cells) in &new_chunks {
                        stamp_chunk(block_grid, want, ck, cells);
                        self.stamped_chunks[k].insert((ck, Arc::as_ptr(cells) as usize));
                    }
                    for &(bk, brick) in &new_bricks {
                        stamp_brick(block_grid, want, bk.0, bk.1, brick, frame);
                        self.stamped_bricks[k].insert((bk, Arc::as_ptr(brick) as usize));
                    }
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
        if uniform.params[0] == 0 || uniform.params[1] == 0 {
            return 1.0;
        }
        let dir = [uniform.sun_dir[0], uniform.sun_dir[1], uniform.sun_dir[2]];
        if normal[0] * dir[0] + normal[1] * dir[1] + normal[2] * dir[2] <= 0.0 {
            return 1.0;
        }
        let max_dist = uniform.sun_dir[3];
        if max_dist > 0.0 {
            let d = [pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]];
            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() >= max_dist {
                return 1.0;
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
            return 1.0;
        }

        let pb2 = block_pos(2, pos);
        let edge_dist = pb2.iter().map(|&v| (v - 128.0).abs()).fold(0.0f32, f32::max);
        let edge_fade = if hard_edge {
            if edge_dist < 128.0 { 1.0 } else { 0.0 }
        } else {
            ((128.0 - edge_dist) / EDGE_FADE_BLOCKS).clamp(0.0, 1.0)
        };
        if edge_fade <= 0.0 {
            return 1.0;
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
        let max_steps = uniform.params[1].min(MAX_SUN_SHADOW_STEPS);
        let max_level_steps = uniform.params[2];

        for _ in 0..max_steps {
            let out_of_bounds = idx.iter().any(|&v| !(0..256).contains(&v));
            if !out_of_bounds {
                let along_normal = (idx[0] - self_block[0]) as f32 * normal[0]
                    + (idx[1] - self_block[1]) as f32 * normal[1]
                    + (idx[2] - self_block[2]) as f32 * normal[2];
                let skip_self = !zero_offset && along_normal <= 0.5;
                if !skip_self && occ_get(k, idx, toroid) {
                    return 1.0 - edge_fade;
                }
            }
            if out_of_bounds || (k < 2 && level_steps >= max_level_steps) {
                k += 1;
                if k >= SUN_SHADOW_LEVELS {
                    return 1.0;
                }
                let adv = t_blocks * block_m + 0.02 * block_m;
                p_cur = [p_cur[0] + dir[0] * adv, p_cur[1] + dir[1] * adv, p_cur[2] + dir[2] * adv];
                block_m = uniform.frac_scale[k][3];
                toroid = unpack_toroid(uniform.base_toroid[k][3]);
                (idx, self_block, t_max) = init_dda(k, p_cur);
                t_blocks = 0.0;
                level_steps = 0;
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
        }
        1.0
    }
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

fn record_overlapping_items(
    want: Box3,
    shift: u32,
    frame: &WorldFrame,
    omit_coarse_bricks: bool,
    stamped_chunks: &mut HashSet<(ChunkKey, usize)>,
    stamped_bricks: &mut HashSet<((u8, ChunkKey), usize)>,
) {
    for (&ck, cells) in &frame.chunks {
        if chunk_overlaps_box(ck, shift, want) {
            stamped_chunks.insert((ck, Arc::as_ptr(cells) as usize));
        }
    }
    if !omit_coarse_bricks {
        for (&(lvl, bk), brick) in &frame.bricks {
            if lvl > 0 && brick_overlaps_box(lvl, bk, shift, want) {
                stamped_bricks.insert(((lvl, bk), Arc::as_ptr(brick) as usize));
            }
        }
    }
}

fn stamp_boxes(
    grid: &mut BlockGrid,
    boxes: &[Box3],
    frame: &WorldFrame,
    omit_coarse_bricks: bool,
    _unused: Option<()>,
) {
    for &b in boxes {
        for (&ck, cells) in &frame.chunks {
            if chunk_overlaps_box(ck, grid.level(), b) {
                stamp_chunk(grid, b, ck, cells);
            }
        }
        if !omit_coarse_bricks {
            for (&(lvl, bk), brick) in &frame.bricks {
                if lvl > 0 && brick_overlaps_box(lvl, bk, grid.level(), b) {
                    stamp_brick(grid, b, lvl, bk, brick, frame);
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
            grid.set_box(blo, bhi);
        }
    }
}

fn stamp_chunk(grid: &mut BlockGrid, clip: Box3, key: ChunkKey, cells: &ChunkCells) {
    let origin_vox = [key.x * 32, key.y * 32, key.z * 32];
    stamp_leaves(grid, clip, origin_vox, 0, cells);
}

fn has_finer_child(brick_level: u8, brick_key: ChunkKey, frame: &WorldFrame) -> bool {
    let has_chunk = frame.chunks.keys().any(|&ck| ancestor(0, ck, brick_level) == brick_key)
        || frame.empty.iter().any(|&(l, k)| l == 0 && ancestor(0, k, brick_level) == brick_key);
    if has_chunk {
        return true;
    }
    frame.bricks.keys().any(|&(l, k)| l > 0 && l < brick_level && ancestor(l, k, brick_level) == brick_key)
}

fn stamp_brick(
    grid: &mut BlockGrid,
    clip: Box3,
    brick_level: u8,
    key: ChunkKey,
    brick: &Brick,
    frame: &WorldFrame,
) {
    let s = grid.level();
    let scale_log2 = u32::from(brick_level);
    let side_vox = 32i64 << scale_log2;
    let origin_vox = [key.x * side_vox, key.y * side_vox, key.z * side_vox];
    let eff = brick.effective_cells();
    if u32::from(brick_level) <= s || !has_finer_child(brick_level, key, frame) {
        stamp_leaves(grid, clip, origin_vox, scale_log2, &eff);
        return;
    }
    // Brick overlaps finer resident chunks/bricks: only stamp leaf sub-cells not covered by a
    // finer level-0 chunk so coarse bricks never smear fine geometry.
    for leaf in &eff.leaves {
        let p = morton::decode(leaf.key);
        let leaf_side = 1i64 << (u32::from(leaf.level) + scale_log2);
        let vlo = [0, 1, 2].map(|a| origin_vox[a] + (i64::from(p[a]) << scale_log2));
        let vhi = vlo.map(|v| v + leaf_side);
        let ck_lo = vlo.map(|v| v.div_euclid(32));
        let ck_hi = vhi.map(|v| (v - 1).div_euclid(32));
        for cz in ck_lo[2]..=ck_hi[2] {
            for cy in ck_lo[1]..=ck_hi[1] {
                for cx in ck_lo[0]..=ck_hi[0] {
                    let ck = ChunkKey::new(cx, cy, cz);
                    if frame.chunks.contains_key(&ck) || frame.empty.contains(&(0, ck)) {
                        continue;
                    }
                    let mut blo = [0i64; 3];
                    let mut bhi = [0i64; 3];
                    let mut visible = true;
                    let c_lo = [cx * 32, cy * 32, cz * 32];
                    for a in 0..3 {
                        let slo = vlo[a].max(c_lo[a]);
                        let shi = vhi[a].min(c_lo[a] + 32);
                        blo[a] = (slo >> s).max(clip.lo[a]);
                        bhi[a] = (((shi - 1) >> s) + 1).min(clip.hi[a]);
                        if bhi[a] <= blo[a] {
                            visible = false;
                            break;
                        }
                    }
                    if visible {
                        grid.set_box(blo, bhi);
                    }
                }
            }
        }
    }
}

/// Bind group layout for `@group(3)` (`sun_shadow.wgsl` + `clouds_shadow.wgsl`).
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
    /// Bind group bound at `@group(3)` when `sun_shadows` and clouds are off.
    pub bind_group: wgpu::BindGroup,
}

impl SunShadowDummy {
    /// Creates the off bind group (`128 + 4` bytes + `1×1` cloud placeholder, zero shadow volume).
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
        let bind_group =
            make_group_with_clouds(&gpu.device, layout, &uniform, &occ, &cloud_view, &cloud_uniform);
        Self { uniform, occ, cloud_tex, cloud_view, cloud_uniform, bind_group }
    }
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
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sun & cloud shadow"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: sun_uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: sun_occ.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(cloud_view) },
            wgpu::BindGroupEntry { binding: 3, resource: cloud_uniform.as_entire_binding() },
        ],
    })
}

/// Lazily allocated GPU state for direct sun cast shadows (`6 MiB` occupancy buffer + `128 B` uniform).
pub struct SunShadowGpu {
    windows: SunShadowWindows,
    uniform_buf: TrackedBuffer,
    occ_buf: TrackedBuffer,
    bind_group: wgpu::BindGroup,
    last_uniform: SunShadowUniform,
}

impl SunShadowGpu {
    /// Allocates the `6 MiB` 3-level occupancy buffer and uniform on the first shaded frame with
    /// `sun_shadows: true`.
    #[must_use]
    pub fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout, dummy: &SunShadowDummy) -> Self {
        use wgpu::BufferUsages as U;
        cav_prof::count!(work, "gpu.buffers_created", 2);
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
        );
        Self {
            windows: SunShadowWindows::new(),
            uniform_buf,
            occ_buf,
            bind_group,
            last_uniform: SunShadowUniform::off(),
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

    /// Synchronises `ShadowWindows` from `frame`, uploads dirty `2 MiB` windows and the updated
    /// uniform, and returns the bytes uploaded.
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
        for k in 0..SUN_SHADOW_LEVELS {
            if self.windows.windows.is_dirty(k) {
                let bytes: &[u8] = bytemuck::cast_slice(self.windows.windows.words(k));
                tracked::write_buffer(gpu, &self.occ_buf, k as u64 * level_bytes, bytes);
                self.windows.windows.clean(k);
                uploaded += level_bytes;
            }
        }
        let uniform = self.windows.lower_uniform(&grid, target, sun_dir, plan, control);
        if uniform != self.last_uniform {
            tracked::write_buffer(gpu, &self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            self.last_uniform = uniform;
            uploaded += size_of::<SunShadowUniform>() as u64;
        }
        uploaded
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
                frame.chunks.insert(ck, cells);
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
            frame.bricks.insert((lvl, bk), Arc::new(b));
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
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).map_err(|e| e.emit_to_string_with_path(src, "render_source.wgsl"))?;
        Ok(())
    }

    fn wgsl_constants_match(wgsl: &str) -> bool {
        wgsl.contains(&format!("const MAX_SUN_SHADOW_STEPS: u32 = {MAX_SUN_SHADOW_STEPS}u;"))
            && wgsl.contains(&format!("const MAX_LEVEL_STEPS: u32 = {MAX_LEVEL_STEPS}u;"))
            && wgsl.contains(&format!("const EDGE_FADE_BLOCKS: f32 = {EDGE_FADE_BLOCKS:.1};"))
            && wgsl.contains(&format!("const SUN_OCC_WORDS_PER_LEVEL: u32 = {SUN_OCC_WORDS_PER_LEVEL}u;"))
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
        frame.bricks.insert((2, ChunkKey::new(-14, 0, 0)), Arc::new(brick_neg));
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
}
