//! The world volume on the GPU (S4, `plan/REBUILD.md` §5): the near field as greedy-meshed
//! chunks, culled by a compute pass and drawn with indirect draws; the far field as the clipmap's
//! bricks, each ray-marched inside its box. What is drawn is what the camera's clipmap wants of
//! what the engine has made resident ([`WorldFrame`]); this module keeps the GPU copies.
//!
//! **Kernels and their CPU twins.** The culling test is [`visible`], the march is [`march`]: the
//! same steps in `f32` as `world_cull.wgsl` and `world_common.wgsl`, held to the GPU by
//! `gpu_world_culling_matches_the_cpu` and `gpu_brick_march_matches_the_cpu`.
//!
//! **In a page.** Everything here is core WebGPU: storage buffers read in the vertex and fragment
//! stages, one `draw_indexed_indirect` a chunk (no multi-draw, no `first_instance`, neither of which
//! is core), a dynamic-free bind group, `frag_depth`. The largest binding is the brick store,
//! [`MAX_BRICK_SLOTS`] × [`BRICK_WORDS`] × 4 bytes = 34 MB, under WebGPU's 128 MiB default.
//!
//! **Bounded** (`docs/slices/S4.md` §3.1, rows W7 to W9): at most [`MAX_CHUNK_SLOTS`] meshes and
//! [`MAX_WORLD_VERTICES`] vertices on the GPU, [`MAX_BRICK_SLOTS`] bricks, [`MAX_MARCH_STEPS`] steps
//! a ray, [`MAX_MESHES_PER_DRAW`] meshes made a frame in a window (all of them for a picture taken
//! once), each held to a [`GpuCaps`]. What does not fit is not drawn (the nearest are), and
//! [`WorldGpu::notes`] says so: the application shows each note as a badge in the scene view's
//! header and logs it once. At a mesh cap nothing more is meshed until what is wanted changes.
//! The far field's work a frame is [`MAX_BRICK_OVERDRAW`] times the pane's pixels, spent on the
//! bricks in the camera's frustum, nearest first ([`choose_bricks`]).
//!
//! **The handover** (TASK-S4-26). When the camera moves, part of the world changes level: chunks
//! leave level 0 for a brick of level 1, bricks give way to finer ones. The streaming drops what is
//! no longer wanted at once and makes the rest over later frames (a few a frame in a page), and the
//! meshes are made a few a frame, so the region would be a hole until they are: the owner saw
//! chunks go black and come back. So a GPU copy whose source the streaming let go is kept,
//! retired, and drawn in place of what is wanted there but not ready
//! ([`cav_sim::world::clipmap::stand_ins`]); it goes when it has stood in for nothing for
//! [`RETIRED_PREPARES`] prepares, or first when its room is needed. Held by
//! `gpu_a_moving_camera_never_loses_what_it_drew` (control: [`WorldGpu::without_stand_ins`]).
//!
//! **No holes while moving** (TASK-S25-17, the owner's report of 28 Nov 2026). Three things more
//! close what the camera saw through while a region waited for its new level: only the finest
//! held brick over something unready stands in, not every coarser one over it too (they drew
//! over each other and spent the far field's budget, so its farthest bricks were cut, leaving
//! holes: [`stand_ins`]); a brick the streaming holds stands in here even when this renderer
//! never drew it (it came into view as the camera turned), uploaded when chosen; and a stand-in
//! brick, or one holding something of this camera's not yet ready, is drawn whole, never
//! dithered by the seams' band (inside the finer ring it stands in for, the band's dither would
//! draw none of it). Held by `gpu_no_holes_while_flying_*` (`crates/cav/tests/gpu_holes.rs`:
//! zero background pixels inside the world's silhouette in every frame), with control arms
//! ([`WorldGpu::without_resident_stand_ins`], [`WorldGpu::stand_ins_dithered`]).
//!
//! **No stand-in over what is ready** (TASK-S25-21, the owner's z-fighting while moving). A
//! stand-in is drawn whole, and its coarse surface stood above the finer chunks and bricks already
//! ready inside it, by turns as the camera moved. So the frame draws what is ready first, each
//! sample it draws marked in the stencil ([`STAND_IN_STENCIL`]), and the stand-ins after, only on
//! samples left unmarked: a stand-in fills what is not ready and nothing else. Two masks of a
//! stand-in's march by sub-block were tried first and dropped (`docs/slices/S25.md` §7.12): the
//! levels' surfaces do not agree sub-block by sub-block. Held by
//! `gpu_no_stand_in_over_what_is_ready` (control [`WorldGpu::stand_ins_over_the_ready`]).
//!
//! **A stand-in in front of what is ready elsewhere** (TASK-S25-23). With one stencil value, a
//! stand-in was left out wherever anything ready drew, so a ready item farther away showed through
//! it while its region waited. Now each stand-in region ([`stand_in_groups`]: stand-ins and the
//! ready items that overlap them, joined) has its own stencil value: a ready item writes its
//! region's ([`READY_STENCIL`] when it overlaps no stand-in), and a stand-in draws where the stencil is not its
//! own, so over its own region's ready items never and in front of any other's by depth. Held by
//! the same test (`missing`; control [`WorldGpu::one_stencil_value`]). What remains: inside one
//! region a stand-in is still left out wherever a ready item of the region drew, also where it is
//! in front of it (a coarse building over finer ground that is ready); the region is the finest
//! unit the stencil can tell apart without the levels' surfaces agreeing.
//!
//! **The seams' band only over what is drawn** (TASK-S25-27). The band dithers a coarse level
//! over the finer one drawn whole under it; where the finer level draws nothing (a coarse
//! silhouette's surplus, its bigger cells past the finer one's edge, against the sky) the dither's
//! gaps were background pixels inside the world. So the ready pass leaves out every sample in a
//! brick's band, and a pass after it (`brick_band`, the band's bricks only, drawn last among the
//! ready ones) draws them, dithered, only where the stencil is not 0, that is where something
//! ready drew; the surplus is then drawn only past the band's end. The fade is measured at the
//! middle of the hit cell's column, so that a column, one dither threshold, is kept or given way
//! whole. Held by `gpu_the_band_is_drawn_only_over_what_is_drawn` (control
//! [`WorldGpu::band_in_one_pass`]) and by G1.
//!
//! **The band's limit on the march** (TASK-S25-29). Each pass marches only what it can draw: from
//! the ray's stretch in the brick, where its hit can lie, the band's pass skips a ray that never
//! meets the band and stops one where it leaves the band's end, and the ready pass skips a ray
//! that stays inside the band's end ([`BandSkip`]). Conservative, so no pixel changes:
//! `gpu_the_band_skip_changes_no_pixel`, with three planted faults as its control.

use std::collections::HashMap as StdHashMap;
use std::hash::BuildHasherDefault;

/// The maps a frame looks into thousands of times, keyed by chunk keys: hashed by [`KeyHasher`],
/// not SipHash (TASK-S25-11: a tenth of the frame's CPU). The keys are the world's own, never an
/// adversary's, so a hasher that is fast and not keyed is enough.
type HashMap<K, V> = StdHashMap<K, V, BuildHasherDefault<KeyHasher>>;
/// See [`HashMap`].
type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<KeyHasher>>;

/// A small multiplicative hasher for chunk keys and levels (integers): each word mixed in by a
/// multiply and a rotate.
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        let h = self.0 ^ (self.0 >> 29);
        h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (h >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.write_u64(u64::from(*b));
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v));
    }
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(26) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cav_core::maths::Mat4;
use cav_core::voxel::world::{BRICK_SIDE, Brick, CHUNK_CELLS, CHUNK_SIDE, ChunkCells, ChunkKey, cell_index};
use cav_gpu::Gpu;
use cav_gpu::wgpu;
use cav_sim::ViewSpec;
use cav_sim::world::clipmap::{WorldFrame, levels, lod_centre, stand_in_groups, stand_ins};

use crate::camera::Camera;

#[cfg(not(target_arch = "wasm32"))]
#[path = "world/mesher_native.rs"]
mod mesher;
#[cfg(target_arch = "wasm32")]
#[path = "world/mesher_web.rs"]
mod mesher;

/// The most chunk meshes on the GPU at once.
pub const MAX_CHUNK_SLOTS: usize = 8192;
/// The most bricks on the GPU at once.
pub const MAX_BRICK_SLOTS: usize = 8192;
/// The most vertices of chunk meshes on the GPU at once (12 bytes each).
pub const MAX_WORLD_VERTICES: usize = 12 << 20;
/// The most quads of chunk meshes the world's one quad buffer holds (8 bytes each, 48 MiB): twice
/// the quads of [`MAX_WORLD_VERTICES`], for the arena's blocks are rounded up to a power of two.
pub const MAX_WORLD_QUADS: usize = MAX_WORLD_VERTICES / 2;
/// How many prepares a retired GPU copy (of a chunk or brick the streaming has let go) is kept
/// while it stands in for nothing ([`stand_ins`]): a few frames of every pane sharing it, so
/// that one pane's frame does not let go what another's is drawing.
pub const RETIRED_PREPARES: u32 = 8;
/// The most chunk meshes made in one frame of a window (a picture taken once makes them all).
pub const MAX_MESHES_PER_DRAW: usize = 96;
/// The longest a frame of a window spends making chunk meshes, milliseconds: it makes no new
/// batch past it (eight meshes a thread a batch; at least one batch). A mesh is about 0.08 ms on
/// one thread of the build PC since TASK-S4-27, so natively [`MAX_MESHES_PER_DRAW`] binds first;
/// in a page, which has one thread, this does (`docs/slices/S4.md` §7.10).
pub const MESH_MILLISECONDS: f64 = 4.0;
/// The most sub-blocks and cells one ray visits: 10 sub-blocks and 22 cells in each, and a margin.
pub const MAX_MARCH_STEPS: u32 = 256;
/// The words of one brick on the GPU: 32 768 occupancy bits, the 64-bit sub-block mask, and 64
/// sub-block materials four to a word.
pub const BRICK_WORDS: usize = 1042;

/// The most pixels of bricks' boxes one frame marches, over the pane's own pixels. Every pixel of
/// a box runs the march (it writes its own depth, so the GPU cannot skip hidden ones), so this is
/// what bounds one submission's far-field work: a frame that would march more draws its nearest
/// visible bricks (those in the camera's frustum: bricks behind it are never counted) and leaves
/// the farthest out, saying so. Chosen from the flythrough over `stress-1e10` (`docs/slices/S4.md`
/// §7.4) so that a typical frame stays well under the ~50 ms after which Windows' desktop stops
/// answering a busy GPU. Since the frustum fix it no longer binds in that flythrough (10× the
/// pane marched on average): the median frame is 30 ms, but 1% of frames pass 59–64 ms (worst 68
/// ms on the build PC's GTX 1660 SUPER), and nothing but the bench's 250 ms alarm bounds them. A
/// cap of 6 saved 1–2 ms, and the draw's time follows the pixels this estimate counts only weakly
/// (correlation 0.13–0.17 over the flythrough's frames): where the time goes is not yet measured
/// (`plan/IDEAS.md`, early depth for the bricks). The bench's `--max-frame-ms 250` is not this limit: it is the alarm that stops a
/// run whose frames have gone far past it, before the desktop freezes (TDR is at 2 s).
///
/// The budget is a multiple of the pane's own pixels, so a 1440p pane marches up to four times
/// what a 720p one does; per pixel the work is the same, which is what keeps the picture alike at
/// every size, and the frame's time grows with the pane as any fill-bound pass does.
pub const MAX_BRICK_OVERDRAW: f64 = 12.0;

/// About how many pixels a brick of side `side` metres at `distance` metres from the eye covers
/// in a pane `height` pixels high: its side over the pane's height at that distance, squared, and
/// twice that for the box's visible faces. In an orthographic view the distance does not matter.
#[must_use]
pub fn brick_pixels(side: f64, distance: f64, camera: &Camera, view: &ViewSpec, height: u32) -> f64 {
    let across = match view.projection {
        cav_sim::Projection::Perspective => {
            let slope = camera.half_height / camera.eye.length().max(1e-9);
            2.0 * slope * distance.max(side)
        }
        cav_sim::Projection::Orthographic => 2.0 * camera.half_height,
    };
    let span = side / across.max(1e-9) * f64::from(height);
    2.0 * span * span
}

/// How many of `areas` (pixels, nearest first) fit `budget` pixels together: the longest prefix
/// whose sum is within it (none when the first alone is over).
#[must_use]
pub fn within_budget(areas: &[f64], budget: f64) -> usize {
    let mut sum = 0.0;
    areas
        .iter()
        .take_while(|a| {
            sum += **a;
            sum <= budget
        })
        .count()
}

/// A brick the far field might march this frame: its distance from the eye (metres), the pixels
/// its box covers ([`brick_pixels`]) and whether its box is in the camera's frustum ([`visible`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrickCandidate {
    /// From the eye to the brick's centre, metres.
    pub distance: f64,
    /// About how many pixels its box covers.
    pub pixels: f64,
    /// Whether its box is in the camera's frustum.
    pub visible: bool,
}

/// Which of `candidates` to march within `budget` pixels: the visible ones only, nearest first,
/// the longest prefix that fits ([`within_budget`]). Returns their indices in that order, and how
/// many visible ones were left out. A brick outside the frustum is never drawn, so it never takes
/// a visible one's place in the budget.
#[must_use]
pub fn choose_bricks(candidates: &[BrickCandidate], budget: f64) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..candidates.len()).filter(|&i| candidates[i].visible).collect();
    order.sort_by(|&a, &b| candidates[a].distance.total_cmp(&candidates[b].distance).then(a.cmp(&b)));
    let areas: Vec<f64> = order.iter().map(|&i| candidates[i].pixels).collect();
    let keep = within_budget(&areas, budget);
    let left = order.len() - keep;
    order.truncate(keep);
    (order, left)
}

/// The caps a [`WorldGpu`] holds itself to: the constants unless a test asks for smaller
/// ([`WorldGpu::with_caps`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCaps {
    /// The most chunk meshes on the GPU ([`MAX_CHUNK_SLOTS`]).
    pub meshes: usize,
    /// The most mesh vertices on the GPU ([`MAX_WORLD_VERTICES`]).
    pub vertices: usize,
    /// The most bricks on the GPU ([`MAX_BRICK_SLOTS`]).
    pub bricks: usize,
}

impl Default for GpuCaps {
    fn default() -> Self {
        Self { meshes: MAX_CHUNK_SLOTS, vertices: MAX_WORLD_VERTICES, bricks: MAX_BRICK_SLOTS }
    }
}

/// The colour palette as the GPU's buffer holds it: 256 rows of linear RGB and 1, by world material,
/// black past `colours`. The data look's whole colour input; it is a function of `colours` alone,
/// so a world's glow cannot reach it (TASK-S21-07).
#[must_use]
pub fn colour_palette(colours: &[[u8; 3]]) -> [[f32; 4]; 256] {
    let mut palette = [[0f32; 4]; 256];
    for (i, c) in colours.iter().enumerate().take(256) {
        palette[i] = [linear(c[0]), linear(c[1]), linear(c[2]), 1.0];
    }
    palette
}

/// The glow palette as the GPU's buffer holds it: 256 rows of `[r, g, b, kind]` (linear RGB
/// radiance relative to the look's reference white; `kind` 0 none, 1 surface, 2 volume), a row
/// of zeros for every material past `glow` (TASK-S21-07). A pure function of `glow`, so a test
/// holds the upload without a GPU.
#[must_use]
pub fn glow_palette(glow: &[[f32; 4]]) -> [[f32; 4]; 256] {
    let mut out = [[0f32; 4]; 256];
    for (row, g) in out.iter_mut().zip(glow) {
        *row = *g;
    }
    out
}

/// One vertex of a chunk's mesh: its corner in cells from the chunk's origin and the chunk's
/// slot (for its origin), then the face it is on and its world material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct ChunkVertex {
    /// `[x, y, z, slot]`: cells from the chunk's corner (0 to 32), and the chunk's slot.
    pub cell: [u16; 4],
    /// `[face, material, glow, 0]`: the face (0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z), the world
    /// material, and the cell's glow scale (TASK-S21-07: 0 to 255 for 0 to 1 of the material's
    /// radiance; 0 for matter that does not shine, and always 0 from the unscaled meshers).
    pub attributes: [u8; 4],
}

/// A chunk's mesh: its vertices, and its triangles as indices into them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mesh {
    /// The vertices.
    pub vertices: Vec<ChunkVertex>,
    /// Three a triangle.
    pub indices: Vec<u32>,
}

/// A mesh's quads as the world's one buffer holds them (TASK-S25-11), 8 bytes a quad, pulled by
/// the vertex shader (`vs_quad`): word 0 the quad's plane (6 bits, 0 to 32 cells along its face's
/// axis), its corner along the two other axes (5 bits each, `u = (axis + 1) % 3` then
/// `v = (axis + 2) % 3`), its width and height less one (5 bits each) and its face (3 bits); word 1
/// its world material (8 bits), its chunk's slot (16 bits) and the quad's glow scale (8 bits,
/// TASK-S21-07; 0 for matter that does not shine, so a world without glow packs the bytes it
/// always did). Its four corners are
/// [`greedy_mesh`]'s, in its order, so the two triangles are the same: [`unpack_quad`] gives them
/// back (held by `quads_pack_the_mesh_s_corners`).
///
/// # Panics
/// When `mesh` is not [`greedy_mesh`]'s: four vertices a quad, in its order.
#[must_use]
pub fn pack_quads(mesh: &Mesh, slot: u32) -> Vec<[u32; 2]> {
    let (quads, rest) = mesh.vertices.as_chunks::<4>();
    assert!(rest.is_empty(), "not greedy_mesh's: four vertices a quad");
    quads
        .iter()
        .map(|v| {
            let face = u32::from(v[0].attributes[0]);
            let axis = (face / 2) as usize;
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let [a, b] = [u32::from(v[0].cell[u]), u32::from(v[0].cell[w])];
            let width = u32::from(v[1].cell[u]) - a;
            let height = u32::from(v[2].cell[w]) - b;
            assert!(width >= 1 && height >= 1 && a < 32 && b < 32, "not greedy_mesh's quad");
            let plane = u32::from(v[0].cell[axis]);
            [
                plane | a << 6 | b << 11 | (width - 1) << 16 | (height - 1) << 21 | face << 26,
                u32::from(v[0].attributes[1]) | slot << 8 | u32::from(v[0].attributes[2]) << 24,
            ]
        })
        .collect()
}

/// The four corners of a packed quad ([`pack_quads`]), in [`greedy_mesh`]'s order, with its slot,
/// face and material: the CPU twin of `vs_quad`'s unpacking.
#[must_use]
pub fn unpack_quad(quad: [u32; 2]) -> [ChunkVertex; 4] {
    let [q, m] = quad;
    let plane = q & 63;
    let (a, b) = ((q >> 6) & 31, (q >> 11) & 31);
    let (width, height) = (((q >> 16) & 31) + 1, ((q >> 21) & 31) + 1);
    let face = (q >> 26) & 7;
    let axis = (face / 2) as usize;
    let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
    let corner = |du: u32, dv: u32| {
        let mut p = [0u16; 4];
        p[axis] = plane as u16;
        p[u] = (a + du) as u16;
        p[w] = (b + dv) as u16;
        p[3] = ((m >> 8) & 0xFFFF) as u16;
        ChunkVertex { cell: p, attributes: [face as u8, (m & 255) as u8, (m >> 24) as u8, 0] }
    };
    [corner(0, 0), corner(width, 0), corner(width, height), corner(0, height)]
}

/// The world's one buffer of quads, as blocks of a power of two quads each, each aligned to its
/// size (a buddy allocator): a block is cut from a free block of its class, else split from a
/// larger free one, else from the top; a block given back merges with its free buddy, and the
/// top comes down when the highest blocks are free (the S25 interim review's M2: without
/// merging, a long session whose meshes change size only fragmented the buffer).
#[derive(Debug, Default)]
struct QuadArena {
    /// The first quad above every block given out or free.
    top: u32,
    /// The free blocks, by size class (a block of class `c` holds `2^c` quads), by first quad.
    free: Vec<std::collections::BTreeSet<u32>>,
}

impl QuadArena {
    fn class_list(&mut self, class: usize) -> &mut std::collections::BTreeSet<u32> {
        if self.free.len() <= class {
            self.free.resize(class + 1, std::collections::BTreeSet::new());
        }
        &mut self.free[class]
    }

    /// A block for `quads` quads: its first quad and size class, or none when the buffer
    /// (`capacity` quads) has no room.
    fn take(&mut self, quads: u32, capacity: u32) -> Option<(u32, u8)> {
        let class = quads.max(1).next_power_of_two().trailing_zeros() as usize;
        if let Some(at) = self.class_list(class).pop_first() {
            return Some((at, class as u8));
        }
        // Split the smallest larger free block, the halves not taken freed.
        if let Some(k) = (class + 1..self.free.len()).find(|&k| !self.free[k].is_empty()) {
            let at = self.free[k].pop_first().expect("not empty");
            for kk in (class..k).rev() {
                self.class_list(kk).insert(at + (1 << kk));
            }
            return Some((at, class as u8));
        }
        // From the top, aligned to its size; the gap below it freed as aligned blocks.
        let size = 1u32 << class;
        let aligned = self.top.checked_add(size - 1)? & !(size - 1);
        if aligned.checked_add(size)? > capacity {
            return None;
        }
        while self.top < aligned {
            let j = (0..=31)
                .rev()
                .find(|&j| self.top.is_multiple_of(1 << j) && self.top + (1 << j) <= aligned)
                .unwrap_or(0);
            let at = self.top;
            self.top += 1 << j;
            // Aligned pieces of the gap, free as they are (no merging: their buddies are below).
            self.class_list(j).insert(at);
        }
        self.top = aligned + size;
        Some((aligned, class as u8))
    }

    /// Takes again exactly the block `(at, class)` (given back, perhaps merged since): true when
    /// it was free. What else of a merged block it was part of stays free.
    fn take_exact(&mut self, (at, class): (u32, u8)) -> bool {
        let class = usize::from(class);
        for k in class..self.free.len() {
            let base = at & !((1u32 << k) - 1);
            if self.free[k].remove(&base) {
                // Split back down, freeing each half that does not hold `at`.
                for kk in (class..k).rev() {
                    let half = 1u32 << kk;
                    let lo = at & !((half << 1) - 1);
                    let other = if at & half == 0 { lo + half } else { lo };
                    self.class_list(kk).insert(other);
                }
                return true;
            }
        }
        false
    }

    /// Gives a block back, merged with its buddy while that is free; the top lowered while the
    /// block below it is free.
    fn give(&mut self, (at, class): (u32, u8)) {
        let (mut at, mut class) = (at, usize::from(class));
        loop {
            let buddy = at ^ (1u32 << class);
            if buddy + (1 << class) <= self.top && self.class_list(class).remove(&buddy) {
                at = at.min(buddy);
                class += 1;
            } else {
                break;
            }
        }
        if at + (1 << class) == self.top {
            self.top = at;
            // Free blocks now at the top come down too.
            while let Some((c, a)) = (0..self.free.len())
                .find_map(|c| self.free[c].last().filter(|a| **a + (1 << c) == self.top).map(|a| (c, *a)))
            {
                self.free[c].remove(&a);
                self.top = a;
            }
        } else {
            self.class_list(class).insert(at);
        }
    }
}

/// The world's buffers that live as long as its renderer (TASK-S25-11): written each frame with
/// `queue.write_buffer`, their bind groups made once (with the brick store and the quad buffer).
struct Persistent {
    uniform: crate::tracked::TrackedBuffer,
    palette: crate::tracked::TrackedBuffer,
    /// Each material's glow (`[r, g, b, kind]`, linear, [`glow_palette`]), beside the colour
    /// palette and bound by no shader yet: the data look's passes cannot read it (TASK-S21-07).
    glow_palette: crate::tracked::TrackedBuffer,
    origins: crate::tracked::TrackedBuffer,
    draws: crate::tracked::TrackedBuffer,
    indirect: crate::tracked::TrackedBuffer,
    cull_uniform: crate::tracked::TrackedBuffer,
    instances: crate::tracked::TrackedBuffer,
    /// Each brick slot's six neighbours' slots (`WorldGpu::around`), 16 bytes a slot.
    around: crate::tracked::TrackedBuffer,
    bind_group: wgpu::BindGroup,
    cull_group: wgpu::BindGroup,
}

/// The unit step along axis `axis` (0 x, 1 y, 2 z): the reference mesher's.
const fn along(axis: usize) -> [i32; 3] {
    let mut v = [0; 3];
    v[axis] = 1;
    v
}

/// Reusable per-thread buffers for bitwise binary greedy meshing (`TASK-S25-46`, `WL-M1`).
///
/// Allocated once per thread (boxed so unoptimised debug and `wasm32` call stacks stay tiny) and
/// reused across every [`greedy_mesh`], [`greedy_mesh_into`] and [`greedy_mesh_chunk_into`] call
/// with zero warm heap allocations.
struct MesherScratch {
    /// Expanded `32³` chunk materials (`material + 1`, 0 empty) for [`greedy_mesh_chunk_into`],
    /// kept in its own field so `&self.cells` and `&mut self.state` borrow disjointly.
    cells: Box<[u8; CHUNK_CELLS]>,
    state: MesherState,
}

struct MesherState {
    /// Padded occupancy columns: `occ[z][y]` (`y, z` in `0..34`, interior `1..=32`) holds bit
    /// `x + 1` when chunk cell `(x, y - 1, z - 1)` is occupied, with `-x` rim at bit 0 and `+x`
    /// rim at bit 33.
    occ: Box<[[u64; 34]; 34]>,
    /// Exposed cells of the active face: `exposed[z][y]` has bit `x` (`0..32`) set.
    exposed: Box<[[u32; 32]; 32]>,
    /// Bitwise transpose of `exposed` per `z`-layer for `±x` faces: `exposed_t[z][x]` has bit `y`.
    exposed_t: Box<[[u32; 32]; 32]>,
    /// Exposed row bitmasks in the active `(u, v)` slice (`bit a` along `u`, index `b` along `v`).
    active_rows: [u32; 32],
    /// Local palette index (`0..palette_len`) for each exposed `(a, b)` cell in the active slice.
    slice_mat: Box<[[u8; 32]; 32]>,
    /// Maps non-zero `material + 1` (`1..=255`) to its local palette index (`u16::MAX` = absent).
    mat_to_local: [u16; 256],
    /// Distinct `material + 1` values present in the active slice (`0..palette_len`).
    used_mats: [u8; 256],
    /// Per-local-material `u32` row bitmasks in the active slice.
    mat_rows: Box<[[u32; 32]; 256]>,
    /// Number of active entries in `used_mats` for the current slice.
    palette_len: usize,
}

impl MesherScratch {
    fn new() -> Self {
        Self {
            cells: vec![0u8; CHUNK_CELLS].into_boxed_slice().try_into().expect("CHUNK_CELLS"),
            state: MesherState {
                occ: vec![[0u64; 34]; 34].into_boxed_slice().try_into().expect("34 rows"),
                exposed: vec![[0u32; 32]; 32].into_boxed_slice().try_into().expect("32 rows"),
                exposed_t: vec![[0u32; 32]; 32].into_boxed_slice().try_into().expect("32 rows"),
                active_rows: [0u32; 32],
                slice_mat: vec![[0u8; 32]; 32].into_boxed_slice().try_into().expect("32 rows"),
                mat_to_local: [u16::MAX; 256],
                used_mats: [0u8; 256],
                mat_rows: vec![[0u32; 32]; 256].into_boxed_slice().try_into().expect("256 materials"),
                palette_len: 0,
            },
        }
    }
}

impl MesherState {
    #[inline]
    fn local_material(&mut self, m: u8) -> usize {
        let idx = usize::from(m);
        let existing = self.mat_to_local[idx];
        if existing != u16::MAX {
            return usize::from(existing);
        }
        let next = self.palette_len;
        self.mat_to_local[idx] = next as u16;
        self.used_mats[next] = m;
        self.mat_rows[next] = [0u32; 32];
        self.palette_len = next + 1;
        next
    }

    #[inline]
    fn reset_slice_palette(&mut self) {
        for i in 0..self.palette_len {
            self.mat_to_local[usize::from(self.used_mats[i])] = u16::MAX;
        }
        self.palette_len = 0;
    }
}

std::thread_local! {
    static MESHER_SCRATCH: std::cell::RefCell<MesherScratch> =
        std::cell::RefCell::new(MesherScratch::new());
}

/// Packs the 8 non-zero-byte flags of little-endian `w` into bits `0..8` (`bit i = 1` iff byte
/// `i != 0`) using carry-free SWAR byte-MSB detection and a bijection multiply.
#[inline]
fn pack_u64_nz(w: u64) -> u32 {
    let mask01 = ((((w & 0x7F7F_7F7F_7F7F_7F7F) + 0x7F7F_7F7F_7F7F_7F7F) | w) & 0x8080_8080_8080_8080) >> 7;
    (mask01.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32
}

/// [`pack_u64_nz`] that also updates `uniform` (`0` = empty so far, `1..=255` = single material+1,
/// `u16::MAX` = more than one non-zero material byte seen).
#[inline]
fn pack_u64_nz_uniform(w: u64, uniform: &mut u16) -> u32 {
    if w == 0 {
        return 0;
    }
    let mask01 = ((((w & 0x7F7F_7F7F_7F7F_7F7F) + 0x7F7F_7F7F_7F7F_7F7F) | w) & 0x8080_8080_8080_8080) >> 7;
    let u = *uniform;
    if u != u16::MAX {
        let m = if u == 0 {
            let first = ((w >> (w.trailing_zeros() & !7)) & 0xFF) as u16;
            *uniform = first;
            first
        } else {
            u
        };
        if w != mask01.wrapping_mul(u64::from(m)) {
            *uniform = u16::MAX;
        }
    }
    (mask01.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32
}

/// Packs 32 contiguous material bytes (`0` empty, non-zero occupied) into a 32-bit occupancy mask.
#[inline]
fn pack_row32(row: &[u8; 32]) -> u32 {
    let w0 = u64::from_le_bytes([row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]]);
    let w1 = u64::from_le_bytes([row[8], row[9], row[10], row[11], row[12], row[13], row[14], row[15]]);
    let w2 = u64::from_le_bytes([row[16], row[17], row[18], row[19], row[20], row[21], row[22], row[23]]);
    let w3 = u64::from_le_bytes([row[24], row[25], row[26], row[27], row[28], row[29], row[30], row[31]]);
    if (w0 | w1 | w2 | w3) == 0 {
        return 0;
    }
    pack_u64_nz(w0) | (pack_u64_nz(w1) << 8) | (pack_u64_nz(w2) << 16) | (pack_u64_nz(w3) << 24)
}

/// [`pack_row32`] while tracking whether all non-zero bytes equal one material (`uniform`).
#[inline]
fn pack_row32_uniform(row: &[u8; 32], uniform: &mut u16) -> u32 {
    let w0 = u64::from_le_bytes([row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]]);
    let w1 = u64::from_le_bytes([row[8], row[9], row[10], row[11], row[12], row[13], row[14], row[15]]);
    let w2 = u64::from_le_bytes([row[16], row[17], row[18], row[19], row[20], row[21], row[22], row[23]]);
    let w3 = u64::from_le_bytes([row[24], row[25], row[26], row[27], row[28], row[29], row[30], row[31]]);
    if (w0 | w1 | w2 | w3) == 0 {
        return 0;
    }
    let u = *uniform;
    if u != u16::MAX {
        let cand = if u != 0 { u } else { (w0 & 0xFF) as u16 };
        if cand != 0 {
            let rep = u64::from(cand) * 0x0101_0101_0101_0101;
            if ((w0 ^ rep) | (w1 ^ rep) | (w2 ^ rep) | (w3 ^ rep)) == 0 {
                *uniform = cand;
                return u32::MAX;
            }
        }
    }
    let b0 = pack_u64_nz_uniform(w0, uniform);
    let b1 = pack_u64_nz_uniform(w1, uniform);
    let b2 = pack_u64_nz_uniform(w2, uniform);
    let b3 = pack_u64_nz_uniform(w3, uniform);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

/// Transposes a `32 × 32` bit matrix in 5 log-steps (Warren, *Hacker's Delight* §7-3): bit `c` of
/// `m[r]` becomes bit `r` of the returned `[u32; 32][c]`.
#[inline]
fn transpose32(mut m: [u32; 32]) -> [u32; 32] {
    for (k, mask) in
        [(16usize, 0x0000_FFFFu32), (8, 0x00FF_00FF), (4, 0x0F0F_0F0F), (2, 0x3333_3333), (1, 0x5555_5555)]
    {
        let mut base = 0usize;
        while base < 32 {
            for i in 0..k {
                let r = base + i;
                let (x, y) = (m[r], m[r + k]);
                let t = ((x >> k) ^ y) & mask;
                m[r + k] = y ^ t;
                m[r] = x ^ (t << k);
            }
            base += 2 * k;
        }
    }
    m
}

/// Appends one greedy-merged quad (`4` [`ChunkVertex`]es and `6` indices) to `out`.
///
/// Corner order matches [`pack_quads`] and [`unpack_quad`] (`TASK-S25-48` flips negative-axis
/// winding across `emit_quad`, `pack_quads`, `unpack_quad`, `vs_chunk` and `vs_quad` together).
#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_quad(
    out: &mut Mesh,
    face: usize,
    axis: usize,
    u: usize,
    v: usize,
    plane: u16,
    a: u16,
    b: u16,
    width: u16,
    height: u16,
    material: u8,
    slot: u16,
) {
    let corner = |du: u16, dv: u16| {
        let mut p = [0u16; 4];
        p[axis] = plane;
        p[u] = a + du;
        p[v] = b + dv;
        p[3] = slot;
        ChunkVertex { cell: p, attributes: [face as u8, material, 0, 0] }
    };
    let first = out.vertices.len() as u32;
    out.vertices.extend([corner(0, 0), corner(width, 0), corner(width, height), corner(0, height)]);
    out.indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
}

/// Core 32-bit bitwise binary greedy mesher over `scratch.occ` and `materials` (`material + 1`).
///
/// `occ_z_mask` marks which `z` planes (`0..32`) hold at least one occupied cell; `face_skip` marks
/// faces (`0..6`) occluded across their entire `32 × 32` rim by a solid neighbour chunk.
/// When `uniform_mat` is `Some(m_plus_1)`, every occupied cell in the chunk carries `m_plus_1`, so
/// exposed slices merge directly on their `u32` bitmasks without per-cell material scatter.
/// `CLEAR_HEIGHT` is `true` in production; `false` is `WL-M1`'s test control arm, which omits
/// clearing `rows[b + height] &= !w_mask` and therefore emits duplicate overlapping quads.
fn mesh_from_occ<const CLEAR_HEIGHT: bool>(
    materials: &[u8; CHUNK_CELLS],
    uniform_mat: Option<u8>,
    occ_z_mask: u32,
    face_skip: u8,
    scratch: &mut MesherState,
    slot: u16,
    out: &mut Mesh,
) -> u64 {
    let mut ops = 0u64;
    for face in 0..6usize {
        if (face_skip >> face) & 1 != 0 {
            continue;
        }
        let axis = face / 2;
        let positive = face % 2 == 1;
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut any = 0u32;
        let mut z_mask = 0u32;
        let mut oz = occ_z_mask;
        while oz != 0 {
            let z = oz.trailing_zeros() as usize;
            oz &= oz - 1;
            let mut z_any = 0u32;
            let row_here = &scratch.occ[z + 1];
            let exp_z = &mut scratch.exposed[z];
            match (axis, positive) {
                (0, true) => {
                    for y in 0..32usize {
                        ops += 1;
                        let h = row_here[y + 1];
                        let bits = ((h & !(h >> 1)) >> 1) as u32;
                        exp_z[y] = bits;
                        z_any |= bits;
                    }
                }
                (0, false) => {
                    for y in 0..32usize {
                        ops += 1;
                        let h = row_here[y + 1];
                        let bits = ((h & !(h << 1)) >> 1) as u32;
                        exp_z[y] = bits;
                        z_any |= bits;
                    }
                }
                (1, true) => {
                    for y in 0..32usize {
                        ops += 1;
                        let bits = ((row_here[y + 1] & !row_here[y + 2]) >> 1) as u32;
                        exp_z[y] = bits;
                        z_any |= bits;
                    }
                }
                (1, false) => {
                    for y in 0..32usize {
                        ops += 1;
                        let bits = ((row_here[y + 1] & !row_here[y]) >> 1) as u32;
                        exp_z[y] = bits;
                        z_any |= bits;
                    }
                }
                (_, true) => {
                    let row_beyond = &scratch.occ[z + 2];
                    for y in 0..32usize {
                        ops += 1;
                        let bits = ((row_here[y + 1] & !row_beyond[y + 1]) >> 1) as u32;
                        exp_z[y] = bits;
                        z_any |= bits;
                    }
                }
                (_, false) => {
                    let row_beyond = &scratch.occ[z];
                    for y in 0..32usize {
                        ops += 1;
                        let bits = ((row_here[y + 1] & !row_beyond[y + 1]) >> 1) as u32;
                        exp_z[y] = bits;
                        z_any |= bits;
                    }
                }
            }
            any |= z_any;
            z_mask |= u32::from(z_any != 0) << z;
        }
        if any == 0 {
            continue;
        }
        if axis == 0 {
            let mut zm = z_mask;
            while zm != 0 {
                let z = zm.trailing_zeros() as usize;
                zm &= zm - 1;
                scratch.exposed_t[z] = transpose32(scratch.exposed[z]);
            }
        }
        for slice in 0..32usize {
            let rows_b: [u32; 32] = match axis {
                0 => {
                    if (any >> slice) & 1 == 0 {
                        continue;
                    }
                    let mut rows = [0u32; 32];
                    let mut zm = z_mask;
                    while zm != 0 {
                        let b = zm.trailing_zeros() as usize;
                        zm &= zm - 1;
                        rows[b] = scratch.exposed_t[b][slice];
                    }
                    rows
                }
                1 => {
                    let mut col = [0u32; 32];
                    let mut slice_any = 0u32;
                    let mut zm = z_mask;
                    while zm != 0 {
                        let a = zm.trailing_zeros() as usize;
                        zm &= zm - 1;
                        let w = scratch.exposed[a][slice];
                        col[a] = w;
                        slice_any |= w;
                    }
                    if slice_any == 0 {
                        continue;
                    }
                    transpose32(col)
                }
                _ => {
                    if (z_mask >> slice) & 1 == 0 {
                        continue;
                    }
                    scratch.exposed[slice]
                }
            };
            scratch.active_rows = rows_b;
            let plane = (slice + usize::from(positive)) as u16;
            if let Some(m_plus_1) = uniform_mat {
                let material = m_plus_1 - 1;
                for b in 0..32usize {
                    let mut row = scratch.active_rows[b];
                    while row != 0 {
                        ops += 1;
                        let a = row.trailing_zeros() as usize;
                        let width = (row >> a).trailing_ones() as usize;
                        let w_mask = (u32::MAX >> (32 - width)) << a;
                        row &= !w_mask;
                        scratch.active_rows[b] = row;
                        let mut height = 1usize;
                        while b + height < 32 && (scratch.active_rows[b + height] & w_mask) == w_mask {
                            ops += 1;
                            if CLEAR_HEIGHT {
                                scratch.active_rows[b + height] &= !w_mask;
                            }
                            height += 1;
                        }
                        emit_quad(
                            out,
                            face,
                            axis,
                            u,
                            v,
                            plane,
                            a as u16,
                            b as u16,
                            width as u16,
                            height as u16,
                            material,
                            slot,
                        );
                    }
                }
                continue;
            }
            for (b, &row_bits) in rows_b.iter().enumerate() {
                let mut bits = row_bits;
                if bits != 0 {
                    ops += 1;
                }
                while bits != 0 {
                    ops += 1;
                    let a = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = match axis {
                        0 => slice + 32 * (a + 32 * b),
                        1 => b + 32 * (slice + 32 * a),
                        _ => a + 32 * (b + 32 * slice),
                    };
                    let m = materials[idx];
                    let p = scratch.local_material(m);
                    scratch.mat_rows[p][b] |= 1u32 << a;
                    scratch.slice_mat[b][a] = p as u8;
                }
            }
            if scratch.palette_len == 0 {
                continue;
            }
            if scratch.palette_len == 1 {
                let material = scratch.used_mats[0] - 1;
                for b in 0..32usize {
                    let mut row = scratch.active_rows[b];
                    while row != 0 {
                        ops += 1;
                        let a = row.trailing_zeros() as usize;
                        let width = (row >> a).trailing_ones() as usize;
                        let w_mask = (u32::MAX >> (32 - width)) << a;
                        row &= !w_mask;
                        scratch.active_rows[b] = row;
                        let mut height = 1usize;
                        while b + height < 32 && (scratch.active_rows[b + height] & w_mask) == w_mask {
                            ops += 1;
                            if CLEAR_HEIGHT {
                                scratch.active_rows[b + height] &= !w_mask;
                            }
                            height += 1;
                        }
                        emit_quad(
                            out,
                            face,
                            axis,
                            u,
                            v,
                            plane,
                            a as u16,
                            b as u16,
                            width as u16,
                            height as u16,
                            material,
                            slot,
                        );
                    }
                }
            } else {
                for b in 0..32usize {
                    let mut rem = scratch.active_rows[b];
                    while rem != 0 {
                        ops += 1;
                        let a = rem.trailing_zeros() as usize;
                        let p = usize::from(scratch.slice_mat[b][a]);
                        let material = scratch.used_mats[p] - 1;
                        let m_rows = &mut scratch.mat_rows[p];
                        let width = (m_rows[b] >> a).trailing_ones() as usize;
                        let w_mask = (u32::MAX >> (32 - width)) << a;
                        m_rows[b] &= !w_mask;
                        rem &= !w_mask;
                        let mut height = 1usize;
                        while b + height < 32 && (m_rows[b + height] & w_mask) == w_mask {
                            ops += 1;
                            if CLEAR_HEIGHT {
                                m_rows[b + height] &= !w_mask;
                                scratch.active_rows[b + height] &= !w_mask;
                            }
                            height += 1;
                        }
                        emit_quad(
                            out,
                            face,
                            axis,
                            u,
                            v,
                            plane,
                            a as u16,
                            b as u16,
                            width as u16,
                            height as u16,
                            material,
                            slot,
                        );
                    }
                    scratch.active_rows[b] = 0;
                }
            }
            scratch.reset_slice_palette();
        }
    }
    ops
}

/// Populates `scratch.occ` from `materials` (`32³` bytes, `x` fastest) and `neighbours` (`-x, +x,
/// -y, +y, -z, +z`). Returns `None` when the chunk has no occupied cells, or `Some((uniform_mat,
/// occ_z_mask))` where `occ_z_mask` marks non-empty `z` planes.
fn populate_occ_from_slices(
    materials: &[u8; CHUNK_CELLS],
    neighbours: [Option<&[u8]>; 6],
    scratch: &mut MesherState,
) -> Option<(Option<u8>, u32)> {
    for nb in neighbours.iter().flatten() {
        assert!(nb.len() >= CHUNK_CELLS, "neighbour slice shorter than CHUNK_CELLS");
    }
    let mut any_occ = 0u32;
    let mut occ_z_mask = 0u32;
    let mut touch_neg_y_z = 0u32;
    let mut touch_pos_y_z = 0u32;
    let mut uniform = 0u16;
    for z in 0..32usize {
        let mut z_occ = 0u32;
        for y in 0..32usize {
            let at = (y + 32 * z) * 32;
            let row: &[u8; 32] = materials[at..at + 32].try_into().expect("32 cells");
            let bits = pack_row32_uniform(row, &mut uniform);
            z_occ |= bits;
            scratch.occ[z + 1][y + 1] = u64::from(bits) << 1;
        }
        if z_occ != 0 {
            any_occ |= z_occ;
            occ_z_mask |= 1u32 << z;
            touch_neg_y_z |= u32::from(scratch.occ[z + 1][1] != 0) << z;
            touch_pos_y_z |= u32::from(scratch.occ[z + 1][32] != 0) << z;
        }
    }
    if any_occ == 0 {
        return None;
    }
    // Note: if `z + 1` is non-empty, `-z` or `+z` faces inside `z` may inspect `scratch.occ[z]` or
    // `scratch.occ[z + 2]`. Ensure interior empty `z` planes adjacent to occupied `z` planes were
    // zeroed above (they were: every `z in 0..32` wrote `scratch.occ[z + 1][1..=32]`).
    if (any_occ & 1) != 0
        && let Some(nb) = neighbours[0]
    {
        let mut zm = occ_z_mask;
        while zm != 0 {
            let z = zm.trailing_zeros() as usize;
            zm &= zm - 1;
            for y in 0..32usize {
                if (scratch.occ[z + 1][y + 1] & 2) != 0 {
                    scratch.occ[z + 1][y + 1] |= u64::from(nb[31 + 32 * (y + 32 * z)] != 0);
                }
            }
        }
    }
    if (any_occ & (1 << 31)) != 0
        && let Some(nb) = neighbours[1]
    {
        let mut zm = occ_z_mask;
        while zm != 0 {
            let z = zm.trailing_zeros() as usize;
            zm &= zm - 1;
            for y in 0..32usize {
                if (scratch.occ[z + 1][y + 1] & (1u64 << 32)) != 0 {
                    scratch.occ[z + 1][y + 1] |= u64::from(nb[32 * (y + 32 * z)] != 0) << 33;
                }
            }
        }
    }
    if touch_neg_y_z != 0 {
        let mut zm = touch_neg_y_z;
        match neighbours[2] {
            Some(nb) => {
                while zm != 0 {
                    let z = zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    let at = (31 + 32 * z) * 32;
                    let row: &[u8; 32] = nb[at..at + 32].try_into().expect("32 cells");
                    scratch.occ[z + 1][0] = u64::from(pack_row32(row)) << 1;
                }
            }
            None => {
                while zm != 0 {
                    let z = zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    scratch.occ[z + 1][0] = 0;
                }
            }
        }
    }
    if touch_pos_y_z != 0 {
        let mut zm = touch_pos_y_z;
        match neighbours[3] {
            Some(nb) => {
                while zm != 0 {
                    let z = zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    let at = (32 * z) * 32;
                    let row: &[u8; 32] = nb[at..at + 32].try_into().expect("32 cells");
                    scratch.occ[z + 1][33] = u64::from(pack_row32(row)) << 1;
                }
            }
            None => {
                while zm != 0 {
                    let z = zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    scratch.occ[z + 1][33] = 0;
                }
            }
        }
    }
    if (occ_z_mask & 1) != 0 {
        match neighbours[4] {
            Some(nb) => {
                for y in 0..32usize {
                    if scratch.occ[1][y + 1] != 0 {
                        let at = (y + 32 * 31) * 32;
                        let row: &[u8; 32] = nb[at..at + 32].try_into().expect("32 cells");
                        scratch.occ[0][y + 1] = u64::from(pack_row32(row)) << 1;
                    }
                }
            }
            None => {
                scratch.occ[0] = [0u64; 34];
            }
        }
    }
    if (occ_z_mask & (1 << 31)) != 0 {
        match neighbours[5] {
            Some(nb) => {
                for y in 0..32usize {
                    if scratch.occ[32][y + 1] != 0 {
                        let at = y * 32;
                        let row: &[u8; 32] = nb[at..at + 32].try_into().expect("32 cells");
                        scratch.occ[33][y + 1] = u64::from(pack_row32(row)) << 1;
                    }
                }
            }
            None => {
                scratch.occ[33] = [0u64; 34];
            }
        }
    }
    Some(((uniform != u16::MAX).then_some(uniform as u8), occ_z_mask))
}

/// [`greedy_mesh`] writing into a caller-supplied [`Mesh`] (clearing its vectors while keeping
/// their capacity), using thread-local [`MesherScratch`] so a warm call makes **zero** heap
/// allocations (`WL-M1`).
///
/// # Panics
/// When `materials` or any present neighbour slice has fewer than [`CHUNK_CELLS`] bytes.
pub fn greedy_mesh_into(materials: &[u8], neighbours: [Option<&[u8]>; 6], slot: u16, out: &mut Mesh) {
    out.vertices.clear();
    out.indices.clear();
    let materials: &[u8; CHUNK_CELLS] = materials
        .get(..CHUNK_CELLS)
        .and_then(|s| s.try_into().ok())
        .expect("materials must hold CHUNK_CELLS");
    MESHER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if let Some((uniform_mat, occ_z_mask)) =
            populate_occ_from_slices(materials, neighbours, &mut scratch.state)
        {
            let _ =
                mesh_from_occ::<true>(materials, uniform_mat, occ_z_mask, 0, &mut scratch.state, slot, out);
        }
    });
}

/// [`greedy_mesh_into`] with a glow scale for each cell (TASK-S21-07): quads merge only across
/// cells of equal material **and** equal scale, and each quad's vertices carry the scale in
/// `attributes[2]`.
///
/// `scales` is one byte a cell, laid out as `materials` (0 to 255 for 0 to 1 of the material's
/// radiance); `emits[m]` says whether material + 1 `m` glows (a cell of one that does not has its
/// scale taken as 0, so matter that does not shine never splits a quad). With no emitting cell
/// the result is [`greedy_mesh_into`]'s, byte for byte.
///
/// The mesher runs on each cell's *merge key* (its material and scale made one id), so the
/// merge rule is the unscaled mesher's and its hot path is untouched. A chunk has at most 255
/// keys; if more are present the scales are quantised, dropping the fewest low bits that fit
/// (error below `2^k` of 256 for `k` bits dropped, recorded in the S21-07 report).
///
/// # Panics
/// When `materials` or `scales` has fewer than [`CHUNK_CELLS`] bytes, or a neighbour does.
pub fn greedy_mesh_scaled_into(
    materials: &[u8],
    scales: &[u8],
    emits: &[bool],
    neighbours: [Option<&[u8]>; 6],
    slot: u16,
    out: &mut Mesh,
) {
    assert!(materials.len() >= CHUNK_CELLS && scales.len() >= CHUNK_CELLS, "CHUNK_CELLS bytes");
    let scale_of = |i: usize| {
        let m = usize::from(materials[i]);
        if m != 0 && emits.get(m).copied().unwrap_or(false) { scales[i] } else { 0 }
    };
    if (0..CHUNK_CELLS).all(|i| scale_of(i) == 0) {
        greedy_mesh_into(materials, neighbours, slot, out);
        return;
    }
    // The fewest low bits to drop so that the (material, scale) keys fit in 1..=255.
    let keys_at = |drop: u32| {
        let mut seen = std::collections::BTreeSet::new();
        for (i, &m) in materials[..CHUNK_CELLS].iter().enumerate() {
            if m != 0 {
                seen.insert((m, scale_of(i) >> drop));
            }
        }
        seen
    };
    let (drop, keys) = (0..=8)
        .map(|d| (d, keys_at(d)))
        .find(|(_, k)| k.len() <= 255)
        .expect("at 8 bits dropped there is one key a material, at most 255");
    let keys: Vec<(u8, u8)> = keys.into_iter().collect();
    let mut remapped = vec![0u8; CHUNK_CELLS];
    for (i, &m) in materials[..CHUNK_CELLS].iter().enumerate() {
        if m != 0 {
            let key = (m, scale_of(i) >> drop);
            remapped[i] = 1 + keys.binary_search(&key).expect("every key was collected") as u8;
        }
    }
    greedy_mesh_into(&remapped, neighbours, slot, out);
    for v in &mut out.vertices {
        let (m, s) = keys[usize::from(v.attributes[1])];
        // The mesher stored `id - 1`; the material it means is `m - 1`.
        v.attributes[1] = m - 1;
        v.attributes[2] = if drop >= 8 { 0 } else { s << drop };
    }
}

/// The chunk's exposed faces as rectangles, merged greedily per slice and material: a face of an
/// occupied cell is exposed when the cell beyond it is empty, looked up in the neighbouring chunk
/// across the chunk's side (`neighbours`, in face order −x, +x, −y, +y, −z, +z; a missing one is
/// air; only its layer against this chunk is read, so [`ChunkCells::materials_layer`] will do).
/// `materials` is the chunk's cells as [`ChunkCells::materials`] gives them (material + 1, 0
/// empty); every vertex carries `slot`.
///
/// Exposed faces are culled 32 cells at a time via `u64` occupancy columns and merged per slice
/// via `u32::trailing_zeros` / `trailing_ones` bit-run height masks on thread-local scratch
/// (`TASK-S25-46`, `WL-M1`), emitting the exact same rectangles in the exact same order as the
/// cell-by-cell reference mesher (`the_bit_mesher_is_the_cell_mesher`).
///
/// # Panics
/// When `materials` or any present neighbour slice has fewer than [`CHUNK_CELLS`] bytes.
#[must_use]
pub fn greedy_mesh(materials: &[u8], neighbours: [Option<&[u8]>; 6], slot: u16) -> Mesh {
    let mut mesh = Mesh::default();
    greedy_mesh_into(materials, neighbours, slot, &mut mesh);
    mesh
}

/// Whether `cells` is a single wholly solid `32³` chunk leaf (`level == 5` at `[0, 0, 0]`).
#[inline]
fn is_solid_chunk(cells: &ChunkCells) -> bool {
    cells.leaves.len() == 1 && cells.leaves[0].key == 0 && cells.leaves[0].level >= 5
}

/// [`greedy_mesh_into`] directly over [`ChunkCells`] and its six [`ChunkCells`] neighbours,
/// expanding leaves into thread-local [`MesherScratch`] without allocating `32 KiB` material
/// vectors per chunk or neighbour (`TASK-S25-46`, `WL-M1`).
pub fn greedy_mesh_chunk_into(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    slot: u16,
    out: &mut Mesh,
) {
    out.vertices.clear();
    out.indices.clear();
    if cells.leaves.is_empty() {
        return;
    }
    let mut face_skip = 0u8;
    for (face, nb) in neighbours.iter().enumerate() {
        if nb.is_some_and(is_solid_chunk) {
            face_skip |= 1u8 << face;
        }
    }
    if face_skip == 0b0011_1111 && is_solid_chunk(cells) {
        return;
    }
    MESHER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let MesherScratch { cells: cells_buf, state } = &mut *scratch;
        let uniform_mat = (cells.palette.len() == 1).then(|| cells.palette[0].saturating_add(1));
        state.occ.fill([0u64; 34]);
        let mut occ_z_mask = 0u32;
        let mut touch_rim = [false; 6];
        if uniform_mat.is_some() {
            for leaf in &cells.leaves {
                let [cx, cy, cz] = cav_core::voxel::morton::decode(leaf.key);
                let side = (1u32 << leaf.level).min(CHUNK_SIDE - cx.max(cy).max(cz));
                if side == 0 {
                    continue;
                }
                touch_rim[0] |= cx == 0;
                touch_rim[1] |= cx + side == CHUNK_SIDE;
                touch_rim[2] |= cy == 0;
                touch_rim[3] |= cy + side == CHUNK_SIDE;
                touch_rim[4] |= cz == 0;
                touch_rim[5] |= cz + side == CHUNK_SIDE;
                occ_z_mask |= (u32::MAX >> (32 - side)) << cz;
                let x_bits = (u64::MAX >> (64 - side)) << (cx + 1);
                for z in cz..cz + side {
                    for y in cy..cy + side {
                        state.occ[(z + 1) as usize][(y + 1) as usize] |= x_bits;
                    }
                }
            }
        } else {
            for leaf in &cells.leaves {
                let [cx, cy, cz] = cav_core::voxel::morton::decode(leaf.key);
                let side = (1u32 << leaf.level).min(CHUNK_SIDE - cx.max(cy).max(cz));
                if side == 0 {
                    continue;
                }
                touch_rim[0] |= cx == 0;
                touch_rim[1] |= cx + side == CHUNK_SIDE;
                touch_rim[2] |= cy == 0;
                touch_rim[3] |= cy + side == CHUNK_SIDE;
                touch_rim[4] |= cz == 0;
                touch_rim[5] |= cz + side == CHUNK_SIDE;
                occ_z_mask |= (u32::MAX >> (32 - side)) << cz;
                let m = cells.palette[usize::from(leaf.material)].saturating_add(1);
                let x_bits = (u64::MAX >> (64 - side)) << (cx + 1);
                for z in cz..cz + side {
                    for y in cy..cy + side {
                        state.occ[(z + 1) as usize][(y + 1) as usize] |= x_bits;
                        let base = cell_index([cx, y, z]);
                        cells_buf[base..base + side as usize].fill(m);
                    }
                }
            }
        }
        if occ_z_mask == 0 {
            return;
        }
        for (face, nb) in neighbours.iter().enumerate() {
            if !touch_rim[face] || (face_skip >> face) & 1 != 0 {
                continue;
            }
            let Some(nb) = nb else { continue };
            let axis = face / 2;
            let layer = facing_layer(face);
            for leaf in &nb.leaves {
                let lo = cav_core::voxel::morton::decode(leaf.key);
                let side = 1u32 << leaf.level;
                if layer < lo[axis] || layer >= lo[axis] + side {
                    continue;
                }
                match axis {
                    0 => {
                        let bit = if face == 0 { 1u64 } else { 1u64 << 33 };
                        for z in lo[2]..(lo[2] + side).min(CHUNK_SIDE) {
                            for y in lo[1]..(lo[1] + side).min(CHUNK_SIDE) {
                                state.occ[(z + 1) as usize][(y + 1) as usize] |= bit;
                            }
                        }
                    }
                    1 => {
                        let rim_y = if face == 2 { 0usize } else { 33 };
                        let span_x = side.min(CHUNK_SIDE - lo[0]);
                        let x_bits = (u64::MAX >> (64 - span_x)) << (lo[0] + 1);
                        for z in lo[2]..(lo[2] + side).min(CHUNK_SIDE) {
                            state.occ[(z + 1) as usize][rim_y] |= x_bits;
                        }
                    }
                    _ => {
                        let rim_z = if face == 4 { 0usize } else { 33 };
                        let span_x = side.min(CHUNK_SIDE - lo[0]);
                        let x_bits = (u64::MAX >> (64 - span_x)) << (lo[0] + 1);
                        for y in lo[1]..(lo[1] + side).min(CHUNK_SIDE) {
                            state.occ[rim_z][(y + 1) as usize] |= x_bits;
                        }
                    }
                }
            }
        }
        let _ = mesh_from_occ::<true>(cells_buf, uniform_mat, occ_z_mask, face_skip, state, slot, out);
    });
}

/// [`greedy_mesh_chunk_into`] returning a new [`Mesh`].
#[must_use]
pub fn greedy_mesh_chunk(cells: &ChunkCells, neighbours: [Option<&ChunkCells>; 6], slot: u16) -> Mesh {
    let mut mesh = Mesh::default();
    greedy_mesh_chunk_into(cells, neighbours, slot, &mut mesh);
    mesh
}

/// [`greedy_mesh`] as it was before TASK-S4-27, cell by cell: the reference its test holds it to.
/// The chunk's exposed faces as rectangles, merged greedily per slice and material: a face of an
/// occupied cell is exposed when the cell beyond it is empty, looked up in the neighbouring chunk
/// across the chunk's side (`neighbours`, in face order −x, +x, −y, +y, −z, +z; a missing one is
/// air). `materials` is the chunk's cells as [`ChunkCells::materials`] gives them (material + 1,
/// 0 empty); every vertex carries `slot`.
#[must_use]
fn greedy_mesh_by_cells(materials: &[u8], neighbours: [Option<&[u8]>; 6], slot: u16) -> Mesh {
    greedy_mesh_by_cells_counted(materials, neighbours, slot).0
}

#[must_use]
fn greedy_mesh_by_cells_counted(materials: &[u8], neighbours: [Option<&[u8]>; 6], slot: u16) -> (Mesh, u64) {
    let n = CHUNK_SIDE as i32;
    const P: i32 = CHUNK_SIDE as i32 + 2;
    let mut padded = vec![0u8; (P * P * P) as usize];
    let pad = |c: [i32; 3]| ((c[0] + 1) + P * ((c[1] + 1) + P * (c[2] + 1))) as usize;
    for z in 0..n {
        for y in 0..n {
            let row = cell_index([0, y as u32, z as u32]);
            let at = pad([0, y, z]);
            padded[at..at + n as usize].copy_from_slice(&materials[row..row + n as usize]);
        }
    }
    for (face, cells) in neighbours.iter().enumerate() {
        let Some(cells) = cells else { continue };
        let axis = face / 2;
        let (inside, outside) = if face % 2 == 1 { (0, n) } else { (n - 1, -1) };
        for b in 0..n {
            for a in 0..n {
                let (mut from, mut to) = ([0; 3], [0; 3]);
                from[axis] = inside;
                to[axis] = outside;
                from[(axis + 1) % 3] = a;
                to[(axis + 1) % 3] = a;
                from[(axis + 2) % 3] = b;
                to[(axis + 2) % 3] = b;
                padded[pad(to)] = cells[cell_index(from.map(|v| v as u32))];
            }
        }
    }
    let at = |c: [i32; 3]| -> u8 { padded[pad(c)] };
    let mut mesh = Mesh::default();
    let mut ops = 0u64;
    let mut mask = vec![0u8; (n * n) as usize];
    for face in 0..6usize {
        let axis = face / 2;
        let positive = face % 2 == 1;
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let step = along(axis);
        for slice in 0..n {
            // Which faces of this slice are exposed, by material.
            for b in 0..n {
                for a in 0..n {
                    ops += 1;
                    let mut c = [0; 3];
                    c[axis] = slice;
                    c[u] = a;
                    c[v] = b;
                    let here = at(c);
                    let sign = if positive { 1 } else { -1 };
                    let beyond = [c[0] + sign * step[0], c[1] + sign * step[1], c[2] + sign * step[2]];
                    mask[(a + n * b) as usize] = if here != 0 && at(beyond) == 0 { here } else { 0 };
                }
            }
            // Greedy rectangles: widest first along u, then as tall as the row allows along v.
            for b in 0..n {
                let mut a = 0;
                while a < n {
                    ops += 1;
                    let m = mask[(a + n * b) as usize];
                    if m == 0 {
                        a += 1;
                        continue;
                    }
                    let mut width = 1;
                    while a + width < n && mask[(a + width + n * b) as usize] == m {
                        ops += 1;
                        width += 1;
                    }
                    let mut height = 1;
                    'grow: while b + height < n {
                        for k in 0..width {
                            ops += 1;
                            if mask[(a + k + n * (b + height)) as usize] != m {
                                break 'grow;
                            }
                        }
                        height += 1;
                    }
                    for h in 0..height {
                        for k in 0..width {
                            mask[(a + k + n * (b + h)) as usize] = 0;
                        }
                    }
                    let plane = slice + i32::from(positive);
                    let corner = |du: i32, dv: i32| {
                        let mut p = [0u16; 4];
                        p[axis] = plane as u16;
                        p[u] = (a + du) as u16;
                        p[v] = (b + dv) as u16;
                        p[3] = slot;
                        ChunkVertex { cell: p, attributes: [face as u8, m - 1, 0, 0] }
                    };
                    let first = mesh.vertices.len() as u32;
                    mesh.vertices.extend([
                        corner(0, 0),
                        corner(width, 0),
                        corner(width, height),
                        corner(0, height),
                    ]);
                    mesh.indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
                    a += width;
                }
            }
        }
    }
    (mesh, ops)
}

#[cfg(test)]
fn greedy_mesh_bitwise_counted<const CLEAR_HEIGHT: bool>(
    materials: &[u8],
    neighbours: [Option<&[u8]>; 6],
    slot: u16,
) -> (Mesh, u64) {
    let mut out = Mesh::default();
    let materials: &[u8; CHUNK_CELLS] = materials[..CHUNK_CELLS].try_into().expect("CHUNK_CELLS");
    let ops = MESHER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if let Some((uniform_mat, occ_z_mask)) =
            populate_occ_from_slices(materials, neighbours, &mut scratch.state)
        {
            mesh_from_occ::<CLEAR_HEIGHT>(
                materials,
                uniform_mat,
                occ_z_mask,
                0,
                &mut scratch.state,
                slot,
                &mut out,
            )
        } else {
            0
        }
    });
    (out, ops)
}

/// The frustum's six planes, `[a, b, c, d]` with `a x + b y + c z + d ≥ 0` inside, in the frame
/// `view_proj` takes (offsets from the view's target), each normalised; from the matrix's rows
/// (Gribb and Hartmann), for wgpu's `[0, 1]` clip depth (`TASK-S25-47`, `WL-R1`: under infinite
/// Reversed-Z, `r2` is the degenerate infinite far plane `[0, 0, 0, near]` whose spatial normal
/// has zero length, normalised here to finite `[0, 0, 0, ±1]` instead of overflowing `f32`).
#[must_use]
pub fn frustum_planes(view_proj: &Mat4) -> [[f64; 4]; 6] {
    let row = |r: usize| [view_proj.m[0][r], view_proj.m[1][r], view_proj.m[2][r], view_proj.m[3][r]];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let add = |a: [f64; 4], b: [f64; 4], s: f64| {
        [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2], a[3] + s * b[3]]
    };
    let planes =
        [add(r3, r0, 1.0), add(r3, r0, -1.0), add(r3, r1, 1.0), add(r3, r1, -1.0), r2, add(r3, r2, -1.0)];
    planes.map(|p| {
        let norm_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if norm_sq <= 1e-60 {
            [0.0, 0.0, 0.0, if p[3] >= 0.0 { 1.0 } else { -1.0 }]
        } else {
            let inv = 1.0 / norm_sq.sqrt();
            p.map(|v| v * inv)
        }
    })
}

/// Whether the box from `lo` of side `side` (metres from the target) is on the inner side of every
/// plane: its corner farthest along each plane's normal is tested. Conservative (a box near a
/// frustum's corner may be kept). The CPU twin of `world_cull.wgsl`'s `box_visible`, in `f32`.
#[must_use]
pub fn visible(planes: &[[f32; 4]; 6], lo: [f32; 3], side: f32) -> bool {
    planes.iter().all(|p| {
        let far = [0, 1, 2].map(|a| lo[a] + if p[a] > 0.0 { side } else { 0.0 });
        p[0] * far[0] + p[1] * far[1] + p[2] * far[2] + p[3] >= 0.0
    })
}

/// A brick as the GPU holds it: [`BRICK_WORDS`] words.
#[must_use]
pub fn brick_words(brick: &Brick) -> Vec<u32> {
    let mut out = Vec::with_capacity(BRICK_WORDS);
    out.extend_from_slice(&brick.bits);
    out.push(brick.mask as u32);
    out.push((brick.mask >> 32) as u32);
    for four in brick.materials.chunks(4) {
        out.push(u32::from_le_bytes([four[0], four[1], four[2], four[3]]));
    }
    out
}

/// What a ray found in a brick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarchHit {
    /// Whether it met an occupied cell.
    pub hit: bool,
    /// Where, in units of `dir` from `start`.
    pub t: f32,
    /// The cell it met, `[x, y, z]` from 0 to 31.
    pub cell: [i32; 3],
    /// The face it came in through (0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z).
    pub face: u32,
    /// Sub-blocks and cells visited.
    pub steps: u32,
}

fn face_of(axis: usize, step: i32) -> u32 {
    axis as u32 * 2 + u32::from(step <= 0)
}

fn least(v: [f32; 3]) -> usize {
    if v[0] <= v[1] && v[0] <= v[2] {
        0
    } else if v[1] <= v[2] {
        1
    } else {
        2
    }
}

fn floor_i(v: f32) -> i32 {
    v.floor() as i32
}

/// The least a ray direction's component may be, in magnitude: a zero one (a ray along an
/// axis, as in an orthographic named view) is taken as this, its sign positive. Twin of
/// `MIN_DIR` in `world_common.wgsl`.
pub const MIN_DIR: f32 = 1e-6;

/// `v` with each component at least [`MIN_DIR`] from zero, its sign kept (zero as positive).
#[must_use]
pub fn nonzero(v: [f32; 3]) -> [f32; 3] {
    v.map(|c| if c >= 0.0 { c.max(MIN_DIR) } else { c.min(-MIN_DIR) })
}

/// Marches `words` (one brick, [`brick_words`]) from `start` (cells, inside `[0, 32]³`) along
/// `dir` (cells per unit of t; a zero component is taken as [`MIN_DIR`], see [`nonzero`]),
/// entering through `entry_face`: sub-block by sub-block over the 4³ mask, cell by cell inside an
/// occupied one, at most [`MAX_MARCH_STEPS`] visits. The CPU twin of `march` in
/// `world_common.wgsl`, step for step in `f32`.
#[must_use]
pub fn march(words: &[u32], start: [f32; 3], dir: [f32; 3], entry_face: u32) -> MarchHit {
    let dir = nonzero(dir);
    let cell_set = |c: [i32; 3]| {
        let i = (c[0] + 32 * c[1] + 1024 * c[2]) as usize;
        (words[i / 32] >> (i % 32)) & 1 == 1
    };
    let sub_set = |s: [i32; 3]| {
        let i = (s[0] + 4 * s[1] + 16 * s[2]) as usize;
        (words[1024 + i / 32] >> (i % 32)) & 1 == 1
    };
    let mut out = MarchHit { hit: false, t: 0.0, cell: [0; 3], face: entry_face, steps: 0 };
    let step = dir.map(|d| if d > 0.0 { 1 } else { -1 });
    let inv = dir.map(|d| 1.0 / d);
    let p0 = start.map(|v| v.clamp(0.0, 31.9999));
    let mut s = p0.map(|v| floor_i(v / 8.0));
    let mut t = 0.0f32;
    let mut face = entry_face;
    let mut coarse_next =
        [0, 1, 2].map(|a| ((s[a] * 8 + if dir[a] > 0.0 { 8 } else { 0 }) as f32 - start[a]) * inv[a]);
    let coarse_delta = inv.map(|v| (8.0 * v).abs());
    for _ in 0..MAX_MARCH_STEPS {
        out.steps += 1;
        if sub_set(s) {
            let here = [0, 1, 2]
                .map(|a| (start[a] + dir[a] * t).clamp((s[a] * 8) as f32, (s[a] * 8) as f32 + 7.9999));
            let mut c = here.map(floor_i);
            let mut fine_next =
                [0, 1, 2].map(|a| ((c[a] + i32::from(dir[a] > 0.0)) as f32 - start[a]) * inv[a]);
            let fine_delta = inv.map(f32::abs);
            let (mut tf, mut ff) = (t, face);
            for _ in 0..24 {
                out.steps += 1;
                if cell_set(c) {
                    return MarchHit { hit: true, t: tf, cell: c, face: ff, steps: out.steps };
                }
                let a = least(fine_next);
                tf = fine_next[a];
                fine_next[a] += fine_delta[a];
                c[a] += step[a];
                ff = face_of(a, step[a]);
                if c[a] < s[a] * 8 || c[a] >= s[a] * 8 + 8 {
                    break;
                }
            }
        }
        let a = least(coarse_next);
        t = coarse_next[a];
        coarse_next[a] += coarse_delta[a];
        s[a] += step[a];
        face = face_of(a, step[a]);
        if s[a] < 0 || s[a] >= 4 {
            return out;
        }
    }
    out
}

/// A brick drawn this frame: its corner from the target and its cell (metres), its slot and level.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct BrickInstance {
    origin: [f32; 4],
    info: [u32; 4],
}

/// A neighbour's slot in the `around` table with no brick resident there (TASK-S25-20: for each
/// slot, the slots of the brick's six neighbours at its level, −x, +x, −y, +y, −z, +z, two to a
/// word, so the shader can follow a ray from brick to brick).
const NO_NEIGHBOUR: u32 = 0xFFFF;
const _: () = assert!(MAX_BRICK_SLOTS < NO_NEIGHBOUR as usize, "a brick's slot fits in 16 bits");

/// What the world shaders read each frame.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WorldUniform {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    params: [f32; 4],
    /// The camera's continuous place for the clipmap relative to the target (xyz, metres); w: the
    /// seams' mode (0 cut, 1 dithered, 2 the control's band on the snapped edge).
    seams: [f32; 4],
    /// The band (`seam_band`): x its start and y its width, in the finer level's bricks; z the
    /// ring's half-width `n`.
    band: [f32; 4],
    /// For each level k from 1, the snapped middle of level k − 1's box relative to the target
    /// (xyz, metres): where the control measures from.
    rings: [[f32; 4]; 12],
    /// x: how many chunk draws this frame (the quad buffer's draw list).
    draws: [u32; 4],
    /// x: the band's limit on the march ([`BandSkip`] as a number); y, z, w unused.
    tests: [u32; 4],
}

/// How the bricks' shader limits the march of a fragment by the seams' band (TASK-S25-29,
/// `band_march_limit` in `world_render.wgsl`): in the band's pass, a ray whose samples in the
/// brick are all outside the band is not marched, and one that leaves the band's end is marched
/// only until it does; in the ready pass, a ray whose samples are all inside the band's end is
/// not marched. Only tests choose other than [`BandSkip::AsBuilt`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BandSkip {
    /// Limited where the ray's stretch in the brick (widened for the hit cell's column, and for
    /// a hit followed back from a buried face) cannot be drawn: changes no pixel.
    #[default]
    AsBuilt = 0,
    /// Never limited (every fragment marched to the brick's far side, as before TASK-S25-29):
    /// what the test compares with.
    Never = 1,
    /// A planted fault, a control of the test: in the band's pass, the band's start moved out by
    /// half its width in the skip, so samples with α in (0, ½) are lost.
    FaultInTheBand = 2,
    /// A planted fault: in the ready pass, the band's end moved out by half its width, so samples
    /// just past the band's end (α 1, drawn whole) are lost.
    FaultInTheReady = 3,
    /// A planted fault: in the band's pass, the band's end moved in by half its width in the
    /// march's limit, so samples with α in (½, 1) are lost.
    FaultAtTheBandEnd = 4,
}

/// What the cull shader reads.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct CullUniform {
    planes: [[f32; 4]; 6],
    sizes: [f32; 4],
}

/// One chunk's mesh on the GPU.
struct GpuMesh {
    slot: u32,
    /// Its own vertex and index buffers: only for the per-chunk draw (`WorldGpu::per_chunk_draw`).
    buffers: Option<(crate::tracked::TrackedBuffer, crate::tracked::TrackedBuffer)>,
    /// Its block of the quad buffer (first quad, size class), and how many quads it has.
    block: Option<(u32, u8)>,
    quads: u32,
    /// Its index count: six a quad.
    count: u32,
    vertex_count: usize,
    source: Arc<ChunkCells>,
    /// Which of its six neighbours were resident when it was made (a missing one is air): a
    /// mesh is made again when that changes, so faces a neighbour buries are not drawn.
    around: [bool; 6],
}

/// Which layer of a neighbour across face `face` (face order) lies against the chunk: its first
/// along the face's axis on a + face, its last on a − face.
fn facing_layer(face: usize) -> u32 {
    if face % 2 == 1 { 0 } else { CHUNK_SIDE - 1 }
}

/// The six neighbours of a chunk, in face order (−x, +x, −y, +y, −z, +z).
const AROUND: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

/// Which of `key`'s neighbours are resident in `frame`, in face order.
fn around(frame: &WorldFrame, key: ChunkKey) -> [bool; 6] {
    AROUND.map(|d| {
        frame.chunks.contains_key(&ChunkKey::new(
            key.x + i64::from(d[0]),
            key.y + i64::from(d[1]),
            key.z + i64::from(d[2]),
        ))
    })
}

/// The one stencil value every ready item and stand-in is given under the control
/// [`WorldGpu::one_stencil_value`] (the rule of TASK-S25-21). As built, each stand-in region has
/// its own value ([`stand_in_groups`], TASK-S25-23). The pane's depth format carries the stencil
/// ([`crate::renderer::depth_format`]).
pub const STAND_IN_STENCIL: u32 = 1;

/// The stencil value a ready item near no stand-in writes (TASK-S25-27): not 0, so that 0 says a
/// sample nothing ready drew, where the seams' band pass ([`WorldPipelines`]' `brick_band`)
/// draws nothing; stand-in regions are 1 to [`cav_sim::world::clipmap::MAX_STAND_IN_GROUPS`].
pub const READY_STENCIL: u32 = 255;

/// The pipelines of the world: made once per device with the renderer's.
#[derive(Debug)]
pub struct WorldPipelines {
    layout: wgpu::BindGroupLayout,
    /// Bind group 1 of the render pipelines: the light volume's fetch (`light_fetch.wgsl`).
    light_layout: wgpu::BindGroupLayout,
    /// What group 1 is when no light volume is set: `on = 0`, so nothing is read.
    light_dummy: wgpu::BindGroup,
    chunk: wgpu::RenderPipeline,
    quads: wgpu::RenderPipeline,
    brick: wgpu::RenderPipeline,
    /// The same three for the stand-ins (TASK-S25-21): drawn after everything ready, only on
    /// the samples whose stencil is not the stand-in's own region (TASK-S25-23).
    chunk_stand_in: wgpu::RenderPipeline,
    quads_stand_in: wgpu::RenderPipeline,
    brick_stand_in: wgpu::RenderPipeline,
    /// The seams' band (TASK-S25-27): the band's bricks again, after everything ready, drawing
    /// only their samples in the band, dithered, and only where something ready drew (the
    /// stencil not 0); the ready pass leaves those samples out. So a coarse silhouette's surplus
    /// past the finer level's is never dithered against the sky.
    brick_band: wgpu::RenderPipeline,
    /// Around the band's pass, over the whole pane and only where the stencil is 0 (nothing
    /// drawn): the depth set to the nearest, so that no band sample passes there, and back to
    /// the cleared farthest after it. Nothing else draws a sample's depth without marking its
    /// stencil (`renderer`: the ground and bodies mark it), so the restore is exact.
    depth_near: wgpu::RenderPipeline,
    /// See `depth_near`.
    depth_far: wgpu::RenderPipeline,
    cull_layout: wgpu::BindGroupLayout,
    cull: wgpu::ComputePipeline,
}

/// The colours the world is tinted in by level (`overlay level`, `overlay bands`), linear light:
/// level `k` (0 a chunk's mesh, `k` a brick of level `k`) in `BANDS[k % 8]`, Okabe and Ito's
/// categorical set so that neighbouring levels differ in hue. The shader's `band` holds the same
/// numbers (`world_render.wgsl`; `the_band_colours_are_the_shader_s` holds them equal): a legend
/// of the tint reads them here.
pub const BANDS: [[f32; 3]; 8] = [
    [0.91, 0.62, 0.0],
    [0.0, 0.29, 0.69],
    [0.0, 0.42, 0.25],
    [0.79, 0.15, 0.0],
    [0.47, 0.13, 0.36],
    [0.08, 0.53, 0.84],
    [0.83, 0.79, 0.04],
    [0.62, 0.25, 0.09],
];

/// The tint of world level `level` ([`BANDS`]), linear light.
#[must_use]
pub const fn band_colour(level: u8) -> [f32; 3] {
    BANDS[(level % 8) as usize]
}

/// The render module's source: its own part and the march it shares with the parity kernel.
#[must_use]
pub fn render_source() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("world_render.wgsl"),
        include_str!("world_common.wgsl"),
        crate::light_volume::fetch_source()
    )
}

/// The parity kernel's source: the march in a compute shader.
#[must_use]
pub fn march_source() -> String {
    format!("{}\n{}", include_str!("world_march.wgsl"), include_str!("world_common.wgsl"))
}

impl WorldPipelines {
    /// The layout of bind group 1, which the light volume's fetch group must have.
    #[must_use]
    pub fn light_layout(&self) -> &wgpu::BindGroupLayout {
        &self.light_layout
    }

    /// Compiles the world's shaders for targets of `format`, `samples` samples and depth
    /// `depth`.
    #[must_use]
    pub fn new(gpu: &Gpu, format: wgpu::TextureFormat, samples: u32, depth: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world"),
            source: wgpu::ShaderSource::Wgsl(render_source().into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, storage),
                entry(3, storage),
                entry(4, storage),
                entry(5, storage),
                entry(6, storage),
                entry(7, storage),
            ],
        });
        let light_layout = crate::light_volume::fetch_layout(device);
        let light_dummy = crate::light_volume::LightVolume::dummy_group(gpu, &light_layout);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world"),
            bind_group_layouts: &[Some(&layout), Some(&light_layout)],
            immediate_size: 0,
        });
        // What is ready writes its region in the stencil; a stand-in draws only where it is not its own.
        let face = |compare, pass_op| wgpu::StencilFaceState {
            compare,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op,
        };
        let marks = {
            let f = face(wgpu::CompareFunction::Always, wgpu::StencilOperation::Replace);
            wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0xff }
        };
        let unmarked = {
            let f = face(wgpu::CompareFunction::NotEqual, wgpu::StencilOperation::Keep);
            wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0 }
        };
        // The band's pass marks as the ready items do; where nothing drew it fails the depth test
        // (`depth_near`, drawn only where the stencil is 0).
        let unwritten = {
            let f = face(wgpu::CompareFunction::Equal, wgpu::StencilOperation::Keep);
            wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0 }
        };
        let pipeline = |label: &str,
                        vs: &str,
                        fs: &str,
                        buffer: Option<wgpu::VertexBufferLayout<'_>>,
                        cull: Option<wgpu::Face>,
                        stencil: &wgpu::StencilState,
                        depth_compare: wgpu::CompareFunction,
                        colour: wgpu::ColorWrites| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[buffer],
                },
                primitive: wgpu::PrimitiveState { cull_mode: cull, ..wgpu::PrimitiveState::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(depth_compare),
                    stencil: stencil.clone(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: colour,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let vertex_attributes = wgpu::vertex_attr_array![0 => Uint16x4, 1 => Uint8x4];
        let vertices = || wgpu::VertexBufferLayout {
            array_stride: size_of::<ChunkVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attributes,
        };
        let (greater_equal, all) = (wgpu::CompareFunction::GreaterEqual, wgpu::ColorWrites::ALL);
        let chunk = pipeline(
            "world chunks",
            "vs_chunk",
            "fs_chunk",
            Some(vertices()),
            None,
            &marks,
            greater_equal,
            all,
        );
        let chunk_stand_in = pipeline(
            "world chunks, stand-ins",
            "vs_chunk",
            "fs_chunk",
            Some(vertices()),
            None,
            &unmarked,
            greater_equal,
            all,
        );
        // The chunks from the one quad buffer (TASK-S25-11): no vertex buffer, the corners pulled.
        let quads = pipeline("world quads", "vs_quad", "fs_chunk", None, None, &marks, greater_equal, all);
        let quads_stand_in = pipeline(
            "world quads, stand-ins",
            "vs_quad",
            "fs_chunk",
            None,
            None,
            &unmarked,
            greater_equal,
            all,
        );
        // Back faces: the march starts where the ray enters the box, or at the eye inside it.
        let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Uint32x4];
        let instances = || wgpu::VertexBufferLayout {
            array_stride: size_of::<BrickInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &attributes,
        };
        let brick = pipeline(
            "world bricks",
            "vs_brick",
            "fs_brick",
            Some(instances()),
            Some(wgpu::Face::Front),
            &marks,
            greater_equal,
            all,
        );
        let brick_stand_in = pipeline(
            "world bricks, stand-ins",
            "vs_brick",
            "fs_brick",
            Some(instances()),
            Some(wgpu::Face::Front),
            &unmarked,
            greater_equal,
            all,
        );
        // Greater or equal in Reversed-Z, as the ready pass (a coarse level's flat ground at the
        // finer one's depth is dithered over it); never over `depth_near`'s 1.0, as the band's
        // samples are clamped at or below `MAX_BAND_DEPTH < 1.0`.
        let brick_band = pipeline(
            "world bricks, the seams' band",
            "vs_brick",
            "fs_brick_band",
            Some(instances()),
            Some(wgpu::Face::Front),
            &marks,
            greater_equal,
            all,
        );
        let (none, always) = (wgpu::ColorWrites::empty(), wgpu::CompareFunction::Always);
        let depth_near =
            pipeline("world depth near", "vs_full", "fs_depth_near", None, None, &unwritten, always, none);
        let depth_far =
            pipeline("world depth far", "vs_full", "fs_depth_far", None, None, &unwritten, always, none);

        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world cull"),
            source: wgpu::ShaderSource::Wgsl(include_str!("world_cull.wgsl").into()),
        });
        let compute = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world cull"),
            entries: &[
                compute(0, uniform),
                compute(1, storage),
                compute(2, storage),
                compute(
                    3,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });
        let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world cull"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("world cull"),
                bind_group_layouts: &[Some(&cull_layout)],
                immediate_size: 0,
            })),
            module: &cull_module,
            entry_point: Some("cs_cull"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            layout,
            light_layout,
            light_dummy,
            chunk,
            quads,
            brick,
            chunk_stand_in,
            quads_stand_in,
            brick_stand_in,
            brick_band,
            depth_near,
            depth_far,
            cull_layout,
            cull,
        }
    }
}

/// The world's GPU copies: chunk meshes and the brick store, keyed by what they were made from.
///
/// One is shared by every pane of a renderer: [`Self::notes`], [`Self::incomplete`] and
/// [`Self::marched`] describe the last pane prepared.
#[derive(Default)]
pub struct WorldGpu {
    /// The light volume's fetch group, when the frame has one ([`Self::set_light`]).
    light: Option<wgpu::BindGroup>,
    caps: GpuCaps,
    world: u64,
    meshes: HashMap<ChunkKey, GpuMesh>,
    /// Chunks whose mesh is empty (buried whole), by what they were made from and which
    /// neighbours were resident then.
    empty: HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])>,
    free_meshes: Vec<u32>,
    /// When a mesh cap stopped the meshing: a fingerprint of what was wanted then (the chunks
    /// to mesh, the vertices and slots in use) and the note said. While the same is wanted,
    /// nothing is meshed again (the meshes would be thrown away again); a freed slot, fewer
    /// vertices or another set of chunks starts it again.
    full: Option<(u64, Vec<String>)>,
    /// How many chunk meshes have been made (for tests: a frame at a cap makes none).
    pub meshed: u64,
    /// How long the last prepare spent making meshes and their buffers, milliseconds (for the
    /// flythrough's trace).
    pub mesh_ms: f64,
    vertices: usize,
    bricks: HashMap<(u8, ChunkKey), (u32, Arc<Brick>)>,
    /// True when `bricks` has changed since the neighbours' table was last written.
    around_stale: bool,
    /// True while the glow palette buffer holds a frame's glow (TASK-S21-07): a frame with none
    /// then clears it once; a scene that never glows never writes it.
    glow_uploaded: bool,
    free_bricks: Vec<u32>,
    store: Option<crate::tracked::TrackedBuffer>,
    /// The world's one buffer of quads ([`pack_quads`], [`MAX_WORLD_QUADS`]) and its blocks.
    arena: Option<crate::tracked::TrackedBuffer>,
    quads: QuadArena,
    /// The buffers written each frame and their bind groups.
    persistent: Option<Persistent>,
    /// What the frame looked like when it last had nothing to mesh (a fingerprint of its resident
    /// chunks, its near set and the meshes held), and how many meshes have been let go.
    idle: Option<u64>,
    dropped: u64,
    /// True to draw each chunk from its own buffers with its own indirect draw, as S4 to S25-10
    /// did: the reference of `gpu_the_world_draws_the_same_from_one_buffer` (TASK-S25-11). Set
    /// before anything is drawn; never in the application.
    pub per_chunk_draw: bool,
    /// True to build chunk meshes with the cell-by-cell reference mesher (`greedy_mesh_by_cells`)
    /// instead of [`greedy_mesh_chunk`], for `gpu_wl_m1_bitwise_greedy_mesh_six_axis_views`
    /// (`WL-M1`). Set before anything is drawn; never in the application.
    pub cell_mesher_reference: bool,
    /// What could not be drawn this frame, and why (at most a line each).
    pub notes: Vec<String>,
    /// Whether meshes wanted this frame were left for later frames ([`MAX_MESHES_PER_DRAW`]).
    pub incomplete: bool,
    /// The bricks' boxes marched last frame, in pixels over the pane's pixels (at most
    /// [`MAX_BRICK_OVERDRAW`]).
    pub marched: f64,
    /// What the last frame drew of the world, by `(level, key)`: the near chunks with a mesh (or
    /// meshed empty, buried whole: ready, with nothing to show), then the bricks marched. The
    /// chunks are drawn whether or not they are in the frustum (the GPU culls them); the bricks
    /// only when they are. For tests of what a moving camera keeps on screen and for the level tint's
    /// legend (its levels); not for drawing.
    pub drawn: Vec<(u8, ChunkKey)>,
    /// GPU copies of what the streaming no longer holds, by `(level, key)` (they stay in
    /// `meshes` and `bricks`), and for how many prepares each has not stood in for anything
    /// ([`stand_ins`]).
    retired: HashMap<(u8, ChunkKey), u32>,
    /// True to measure the seams' band from each finer ring's snapped middle and end it at the
    /// snapped edge: the control arm of `gpu_ring_seams_are_hidden` (the band then jumps when the
    /// ring snaps). Never set it otherwise.
    pub seams_on_the_snapped_edge: bool,
    /// True to draw no stand-ins: the handover as it was before TASK-S4-26, for the control arm
    /// of the test that holds it (`gpu_a_moving_camera_never_loses_what_it_drew`). Never set it
    /// otherwise.
    pub without_stand_ins: bool,
    /// True to draw in stand-in only what this renderer already has a copy of, as before
    /// TASK-S25-17, not a brick the streaming holds that was never drawn here (one that comes
    /// into view as the camera turns): a control arm of `gpu_no_holes_while_flying`. Never set it
    /// otherwise.
    pub without_resident_stand_ins: bool,
    /// True to dither a stand-in brick in the seams' band like any other, as before
    /// TASK-S25-17, so that inside the finer ring it stands in for it is not drawn at all: a
    /// control arm of `gpu_no_holes_while_flying`. Never set it otherwise.
    pub stand_ins_dithered: bool,
    /// When set, a frame makes at most this many meshes (and at most [`MAX_MESHES_PER_DRAW`])
    /// with no limit of time, so that what is drawn does not depend on the machine's speed: for
    /// tests that fly a camera (`gpu_no_holes_while_flying_*`). Never set it in the application,
    /// whose frame is held to [`MESH_MILLISECONDS`].
    pub meshes_a_frame: Option<usize>,
    /// True to take in a mesh made off the frame whatever its chunk and neighbours are now: the
    /// control of `gpu_a_mesh_made_from_old_neighbours_is_made_again` (the S25 interim review's
    /// M3). Never set it otherwise.
    pub accept_stale_meshes: bool,
    /// True to read every chunk's quads one quad on in the quad buffer in the one-buffer draw: the
    /// control of `gpu_the_world_draws_the_same_from_one_buffer` (the S25 interim review's M5).
    /// Never set it otherwise.
    pub draw_offsets_off_by_one: bool,
    /// True to fix the seams' dither in the screen (S5's 4×4 pattern) rather than on the world's
    /// cells: the control of `gpu_the_seams_dither_does_not_crawl` (TASK-S25-19). Never set it
    /// otherwise.
    pub dither_in_the_screen: bool,
    /// True to dither a brick in the seams' band even where nothing finer is drawn under it, as
    /// before TASK-S25-19: the control of the climbing and diving flights. Never set it
    /// otherwise.
    pub band_dithered_without_finer: bool,
    /// True to dither the seams' band in the one pass of the ready bricks, as before TASK-S25-27:
    /// a coarse brick's dithered samples drawn wherever they fall, also where nothing finer is
    /// drawn (a silhouette's surplus against the sky). The control of the band's own pass (G1 at
    /// the world's edge, `gpu_the_band_is_drawn_only_over_what_is_drawn`). Never set it otherwise.
    pub band_in_one_pass: bool,
    /// True to leave the seams' band pass out: the band's samples then drawn by no pass. What
    /// `gpu_the_band_is_drawn_only_over_what_is_drawn` compares a frame with. Never set it
    /// otherwise.
    pub band_pass_skipped: bool,
    /// How the bricks' shader limits a fragment's march by the seams' band (TASK-S25-29,
    /// `band_march_limit` in `world_render.wgsl`). [`BandSkip::AsBuilt`] but in the test
    /// that holds the skip changes no pixel (`gpu_the_band_skip_changes_no_pixel`) and its control.
    pub band_skip: BandSkip,
    /// True to draw a face a neighbouring brick buries, as before TASK-S25-20: the control of
    /// `gpu_no_lines_at_the_bricks_edges` (thin dark lines where two bricks meet). Never set it
    /// otherwise.
    pub buried_faces_drawn: bool,
    /// True to leave the stand-ins out of the frame's drawn bricks: what the detector of
    /// `gpu_no_stand_in_over_what_is_ready` compares a frame with. Never set it otherwise.
    pub stand_ins_hidden: bool,
    /// True to draw the stand-ins over what is ready, as before TASK-S25-21 (their samples not
    /// tested against the ready items' stencil): the control of
    /// `gpu_no_stand_in_over_what_is_ready`. Never set it otherwise.
    pub stand_ins_over_the_ready: bool,
    /// True to give every ready item and every stand-in one stencil value, as from TASK-S25-21
    /// to TASK-S25-23: a stand-in then draws nowhere a ready item drew, not even in front of a
    /// ready item far behind it. The control of `gpu_a_stand_in_in_front_of_the_ready_is_drawn`.
    /// Never set it otherwise.
    pub one_stencil_value: bool,
    /// For tests: 1 or 2 to draw every world item flat in a colour that says its stand-in region
    /// and whether it stands in ([`region_tag`], [`tag_colour`]; two codings, the second each
    /// level inverted, so that a pixel blended from two items is told by the codings disagreeing).
    /// 0, the default, draws the world. Never set it otherwise.
    pub tint_by_region: u32,
    /// For tests: with [`WorldGpu::tint_by_region`] at 1 to 4, each item is tagged by its index in
    /// [`WorldGpu::items`] instead of its region (codings 1 and 2 the index's low nine bits, 3 and
    /// 4 the next nine; [`tag_colour`]), so that a test can judge the stand-in rule by the items'
    /// own boxes rather than the regions this renderer gave them (S25's second interim review,
    /// I3). Never set it otherwise.
    pub tint_by_item: bool,
    /// For tests: the far bricks left out of the stand-in regions ([`stand_in_groups`] given only
    /// the near chunks as ready), a wiring fault that lets a coarse stand-in draw over a finer
    /// ready brick of its region: the control of `gpu_no_stand_in_over_what_is_ready`'s judging
    /// by boxes. Never set it otherwise.
    pub far_left_out_of_regions: bool,
    /// The last prepared frame's drawn items, in the order [`WorldGpu::tint_by_item`] numbers
    /// them: each item's level, key, and whether it stands in. For tests.
    pub items: Vec<(u8, ChunkKey, bool)>,
    /// For tests that draw one frame several ways: true to leave the retired copies' ages as they
    /// are, so that the extra prepares do not age them faster than the application would. Never
    /// set it otherwise.
    pub retired_held: bool,
    /// The last prepared frame's stand-in regions ([`stand_in_groups`]): how many, and how many
    /// share the last stencil value.
    pub regions: (usize, usize),
    /// The swap log (`TASK-S25-55`): when set (`Some`), each prepared frame's drawn items
    /// ([`WorldGpu::drawn`], stand-ins included) are given to it, so that it holds which node
    /// changed level, in which frame, from what to what. Off (`None`) in the application; a
    /// test or a capture sets it to a new [`cav_sim::world::swap_log::SwapLog`] before the first
    /// frame. Frames are counted by the log, one a prepare: a test that prepares a frame twice
    /// counts it twice.
    pub swap_log: Option<Box<cav_sim::world::swap_log::SwapLog>>,
    /// Whether chunk meshes are made on threads of their own ([`WorldGpu::set_background`]).
    background: bool,
    /// Those threads (natively, when `background`).
    mesher: Option<mesher::Mesher>,
}

impl std::fmt::Debug for WorldGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldGpu")
            .field("meshes", &self.meshes.len())
            .field("vertices", &self.vertices)
            .field("bricks", &self.bricks.len())
            .finish_non_exhaustive()
    }
}

/// One frame's world: what to cull and draw (the buffers that say it are the renderer's, written
/// for this frame: draw it before the next pane is prepared).
pub struct WorldDraw {
    /// The chunks drawn, in the order of their draws: the ready ones, then the stand-ins.
    chunks: Vec<ChunkKey>,
    /// The bricks marched: the ready ones, then the stand-ins.
    bricks: u32,
    /// `chunks` in runs of one stand-in region and one kind (ready, then standing in), in order.
    chunk_runs: Vec<Run>,
    /// The bricks in runs the same way (`quads` the instances).
    brick_runs: Vec<Run>,
    /// The instances drawn again by the seams' band pass (TASK-S25-27): the last of the ready
    /// bricks, those whose box reaches into their band, in runs by region as `brick_runs`. Empty
    /// with the band in one pass.
    band_runs: Vec<Run>,
    /// Whether the pane's look binds the light volume (`crate::look::ResolvedLook::emitter_light`).
    emitter_light: bool,
}

/// A run of a frame's chunks or bricks drawn with one stencil value (TASK-S25-23): ready items
/// write it on every sample they draw; stand-ins draw only where the stencil is not it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Run {
    /// Whether the run stands in.
    stand_in: bool,
    /// The stencil value: the run's stand-in region ([`stand_in_groups`]), 0 for ready items near
    /// no stand-in.
    stencil: u32,
    /// Its chunks, by index into [`WorldDraw::chunks`] (empty for bricks).
    chunks: std::ops::Range<usize>,
    /// Its quads in the frame's one draw, or its brick instances.
    quads: std::ops::Range<u32>,
}

/// Splits a list of `(region, stand_in)` into runs of equal values: the ranges of indices.
fn runs_of(items: impl IntoIterator<Item = (u8, bool)>) -> Vec<((u8, bool), std::ops::Range<usize>)> {
    let mut runs: Vec<((u8, bool), std::ops::Range<usize>)> = Vec::new();
    for (i, item) in items.into_iter().enumerate() {
        match runs.last_mut() {
            Some((last, range)) if *last == item => range.end = i + 1,
            _ => runs.push((item, i..i + 1)),
        }
    }
    runs
}

/// The tag an item is drawn with under [`WorldGpu::tint_by_region`]: twice its stand-in region
/// ([`stand_in_groups`]; 0 for a ready item near no stand-in), plus one when it stands in. At most
/// 511.
#[must_use]
pub const fn region_tag(region: u8, stand_in: bool) -> u32 {
    region as u32 * 2 + stand_in as u32
}

/// The sRGB bytes of `tag` drawn under [`WorldGpu::tint_by_region`] = `coding` (1 to 4): three
/// octal digits of it, low first, as red, green and blue at the levels `round(d × 255 / 7)`; the
/// tag's bits 0–8 in codings 1 and 2, bits 9–17 in 3 and 4; the even codings invert each digit
/// (`7 − d`). The shader's `region_colour` draws the same.
#[must_use]
pub fn tag_colour(tag: u32, coding: u32) -> [u8; 3] {
    let tag = if coding > 2 { tag >> 9 } else { tag };
    std::array::from_fn(|i| {
        let d = (tag >> (3 * i)) & 7;
        let d = if coding.is_multiple_of(2) { 7 - d } else { d };
        (f64::from(d) * 255.0 / 7.0).round() as u8
    })
}

/// The nine bits of a tag a pixel's sRGB bytes say, drawn under `tint_by_region` = `coding` (bits
/// 0–8 in codings 1 and 2, 9–17 in 3 and 4), when each channel is within 3 of a level
/// ([`tag_colour`]); `None` otherwise (the background, or a blend).
#[must_use]
pub fn colour_tag(rgb: [u8; 3], coding: u32) -> Option<u32> {
    let mut tag = 0;
    for (i, &c) in rgb.iter().enumerate() {
        let d = (f64::from(c) * 7.0 / 255.0).round() as u32;
        if (f64::from(c) - f64::from(d) * 255.0 / 7.0).abs() > 3.0 {
            return None;
        }
        tag |= (if coding.is_multiple_of(2) { 7 - d } else { d }) << (3 * i);
    }
    Some(tag)
}

/// sRGB to linear light, for the palette.
fn linear(c: u8) -> f32 {
    let v = f32::from(c) / 255.0;
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

impl WorldGpu {
    /// Sets the light volume's fetch group the world's draws read (`None`: no light, the
    /// picture is what it was without the volume). From [`crate::light_volume::LightVolume::fetch_group`].
    pub fn set_light(&mut self, group: Option<wgpu::BindGroup>) {
        self.light = group;
    }

    /// Whether chunk meshes are made on threads of their own, natively (the application's
    /// window): a frame then hands out what is to be meshed and uploads what is done, never
    /// waiting for a mesh (TASK-S25-10). Off by default and always in a page (one thread), and a
    /// picture taken once (`complete`) or a frame held to [`WorldGpu::meshes_a_frame`] meshes on
    /// its own thread as before, so that what it draws is the same on every machine.
    pub fn set_background(&mut self, on: bool) {
        self.background = on && mesher::AVAILABLE;
        if !self.background {
            self.mesher = None;
        }
    }

    /// A world's GPU copies held to `caps`, each at most its constant: for tests that reach the
    /// caps with a small world. The renderer's own is [`WorldGpu::default`]. Must not be used to
    /// raise a cap.
    #[must_use]
    pub fn with_caps(caps: GpuCaps) -> Self {
        let most = GpuCaps::default();
        let caps = GpuCaps {
            meshes: caps.meshes.min(most.meshes),
            vertices: caps.vertices.min(most.vertices),
            bricks: caps.bricks.min(most.bricks),
        };
        Self { caps, ..Self::default() }
    }

    /// Lets chunk `key`'s mesh go: its slot and vertices given back.
    fn drop_mesh(&mut self, key: ChunkKey) {
        if let Some(mesh) = self.meshes.remove(&key) {
            self.dropped += 1;
            self.vertices -= mesh.vertex_count;
            self.free_meshes.push(mesh.slot);
            if let Some(block) = mesh.block {
                self.quads.give(block);
            }
        }
        self.retired.remove(&(0, key));
    }

    /// Lets brick `key` go: its slot given back.
    fn drop_brick(&mut self, key: (u8, ChunkKey)) {
        if let Some((slot, _)) = self.bricks.remove(&key) {
            self.around_stale = true;
            self.free_bricks.push(slot);
        }
        self.retired.remove(&key);
    }

    /// Lets the retired mesh (`level` 0) or brick (`level` above 0) that has stood idle longest
    /// go, to make room. False when none is retired.
    fn retire_one(&mut self, level: u8) -> bool {
        let pick = self
            .retired
            .iter()
            .filter(|((l, _), _)| (*l == 0) == (level == 0))
            .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
            .map(|(k, _)| *k);
        match pick {
            Some((0, key)) => self.drop_mesh(key),
            Some(item) => self.drop_brick(item),
            None => return false,
        }
        true
    }

    /// Chunk meshes and bricks held, and vertices of the meshes.
    #[must_use]
    pub fn counts(&self) -> [usize; 3] {
        [self.meshes.len(), self.bricks.len(), self.vertices]
    }

    /// Resident CPU heap bytes held by this `WorldGpu` (hash maps, free slot lists, quad buddy
    /// arena, notes, drawn/item lists, and any `ChunkCells`/`Brick` `Arc`s uniquely retained here).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::{btreemap_heap_bytes, hashmap_heap_bytes, hashset_heap_bytes};
        let unique_mesh_cells: usize = self
            .meshes
            .values()
            .filter(|m| Arc::strong_count(&m.source) == 1)
            .map(|m| 16 + size_of::<ChunkCells>() + m.source.resident_bytes())
            .sum();
        let unique_empty_cells: usize = self
            .empty
            .values()
            .filter(|(c, _)| Arc::strong_count(c) == 1)
            .map(|(c, _)| 16 + size_of::<ChunkCells>() + c.resident_bytes())
            .sum();
        let unique_bricks: usize = self
            .bricks
            .values()
            .filter(|(_, b)| Arc::strong_count(b) == 1)
            .map(|(_, b)| 16 + size_of::<Brick>() + b.resident_bytes())
            .sum();
        let quad_arena_bytes = self.quads.free.capacity() * size_of::<std::collections::BTreeSet<u32>>()
            + self.quads.free.iter().map(|s| btreemap_heap_bytes::<u32, ()>(s.len())).sum::<usize>();
        let full_bytes = self.full.as_ref().map_or(0, |(_, notes)| {
            notes.capacity() * size_of::<String>() + notes.iter().map(String::capacity).sum::<usize>()
        });
        let notes_bytes = self.notes.capacity() * size_of::<String>()
            + self.notes.iter().map(String::capacity).sum::<usize>();
        let mesher_bytes =
            self.mesher.as_ref().map_or(0, |m| hashset_heap_bytes::<ChunkKey>(m.in_flight.capacity()));
        hashmap_heap_bytes::<ChunkKey, GpuMesh>(self.meshes.capacity())
            + hashmap_heap_bytes::<ChunkKey, (Arc<ChunkCells>, [bool; 6])>(self.empty.capacity())
            + hashmap_heap_bytes::<(u8, ChunkKey), (u32, Arc<Brick>)>(self.bricks.capacity())
            + hashmap_heap_bytes::<(u8, ChunkKey), u32>(self.retired.capacity())
            + (self.free_meshes.capacity() + self.free_bricks.capacity()) * size_of::<u32>()
            + self.drawn.capacity() * size_of::<(u8, ChunkKey)>()
            + self.items.capacity() * size_of::<(u8, ChunkKey, bool)>()
            + quad_arena_bytes
            + full_bytes
            + notes_bytes
            + mesher_bytes
            + unique_mesh_cells
            + unique_empty_cells
            + unique_bricks
    }

    /// Reports resident CPU metadata bytes of this `WorldGpu` into `ledger` under `"mesh_cache.world"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("mesh_cache.world", self.resident_bytes() as u64, None);
    }

    /// The near chunks whose meshes are to be made: `(stale, distance from the eye, key, cells)`,
    /// the missing first, then those whose neighbours changed since their mesh was made or that
    /// the streaming has made again (each drawn with its old mesh until then), each nearest first.
    fn to_mesh<'f>(
        &self,
        near: &[(ChunkKey, &'f Arc<ChunkCells>)],
        frame: &WorldFrame,
        eye: cav_core::Vec3,
    ) -> Vec<(bool, f64, ChunkKey, &'f Arc<ChunkCells>)> {
        let Some(grid) = frame.grid else { return Vec::new() };
        let mut todo: Vec<(bool, f64, ChunkKey, &'f Arc<ChunkCells>)> = near
            .iter()
            .filter_map(|&(key, cells)| {
                let now = around(frame, key);
                let stale = match (self.meshes.get(&key), self.empty.get(&key)) {
                    (Some(mesh), _) => mesh.around != now || !Arc::ptr_eq(&mesh.source, cells),
                    (None, Some((made, then))) if Arc::ptr_eq(made, cells) => *then != now,
                    _ => false,
                };
                let missing = !self.meshes.contains_key(&key)
                    && self.empty.get(&key).is_none_or(|(made, _)| !Arc::ptr_eq(made, cells));
                (missing || stale).then(|| (stale, (grid.chunk_box(key).centre() - eye).length(), key, cells))
            })
            .collect();
        todo.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        todo
    }

    /// The chunks of `frame` waiting to be meshed for the camera of `view` (`camera` is its
    /// renderer camera), in the order the next frame would mesh them: for tests that the order a
    /// moving camera changes is not what stops the meshing at a cap.
    #[must_use]
    pub fn waiting(&self, frame: &WorldFrame, view: &ViewSpec, camera: &Camera) -> Vec<ChunkKey> {
        let Some(grid) = frame.grid else { return Vec::new() };
        let levels = levels(&grid, lod_centre(view), frame.ring, frame.levels.max(1));
        let near: Vec<(ChunkKey, &Arc<ChunkCells>)> =
            frame.chunks.iter().filter(|(k, _)| levels[0].contains(**k)).map(|(k, c)| (*k, c)).collect();
        self.to_mesh(&near, frame, camera.origin + camera.eye).into_iter().map(|(_, _, key, _)| key).collect()
    }

    /// What identifies a frame's meshing at a cap: the chunks to mesh and what is in use.
    /// Free of the order the chunks are listed in (nearest the eye first, which changes as the
    /// camera moves: S4's second review, J3), so a camera moving at a cap does not mesh again.
    fn fingerprint(&self, todo: &[(bool, f64, ChunkKey, &Arc<ChunkCells>)]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let mut entries: Vec<(ChunkKey, bool, usize)> =
            todo.iter().map(|(stale, _, key, cells)| (*key, *stale, Arc::as_ptr(cells) as usize)).collect();
        entries.sort_unstable();
        for entry in &entries {
            entry.hash(&mut hasher);
        }
        (self.vertices, self.free_meshes.len()).hash(&mut hasher);
        hasher.finish()
    }

    #[allow(clippy::too_many_arguments)] // each is one thing the frame is made from
    /// Brings the GPU copies up to `frame` for the camera of `view` (`camera` is its renderer
    /// camera) and makes this frame's buffers. `complete`: make every mesh wanted now (a picture
    /// taken once), else at most [`MAX_MESHES_PER_DRAW`].
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        view: &ViewSpec,
        camera: &Camera,
        pixels: [u32; 2],
        complete: bool,
    ) -> Option<WorldDraw> {
        self.prepare_list(gpu, pipelines, frame, view, camera, pixels, complete, None)
    }

    /// Starts over for a new world (its identity `world`): everything made from the old one is
    /// dropped; the stores, the caps and every test knob and instrument (the swap log) are kept.
    /// A field left out of this list is reset to its default, which for a knob set before the
    /// first frame means the knob never took effect (`TASK-S25-55`'s `swap_log` was lost this way).
    fn reset_for_world(&mut self, world: u64) {
        *self = Self {
            world,
            store: self.store.take(),
            arena: self.arena.take(),
            persistent: self.persistent.take(),
            per_chunk_draw: self.per_chunk_draw,
            cell_mesher_reference: self.cell_mesher_reference,
            caps: self.caps,
            without_stand_ins: self.without_stand_ins,
            without_resident_stand_ins: self.without_resident_stand_ins,
            stand_ins_dithered: self.stand_ins_dithered,
            meshes_a_frame: self.meshes_a_frame,
            background: self.background,
            accept_stale_meshes: self.accept_stale_meshes,
            draw_offsets_off_by_one: self.draw_offsets_off_by_one,
            dither_in_the_screen: self.dither_in_the_screen,
            band_dithered_without_finer: self.band_dithered_without_finer,
            band_in_one_pass: self.band_in_one_pass,
            band_pass_skipped: self.band_pass_skipped,
            band_skip: self.band_skip,
            buried_faces_drawn: self.buried_faces_drawn,
            stand_ins_hidden: self.stand_ins_hidden,
            stand_ins_over_the_ready: self.stand_ins_over_the_ready,
            one_stencil_value: self.one_stencil_value,
            tint_by_region: self.tint_by_region,
            tint_by_item: self.tint_by_item,
            far_left_out_of_regions: self.far_left_out_of_regions,
            retired_held: self.retired_held,
            // The instrument rides over a world change (the first frame of a run is one: the
            // renderer's starts with no world); dropped here it is `None` when the test reads it.
            swap_log: self.swap_log.take(),
            seams_on_the_snapped_edge: self.seams_on_the_snapped_edge,
            ..Self::default()
        };
    }

    #[allow(clippy::too_many_arguments)] // each is one thing the frame is made from
    /// [`Self::prepare`] drawing `list` (a LOD view's draw list, `(level, key)`: a chunk's mesh at
    /// level 0, a brick above; `cav_sim::world::lod_view`) in place of the camera's clipmap when
    /// it is given. An entry neither resident nor waiting to be made is drawn by the nearest
    /// coarser brick that is resident, and [`Self::notes`] counts them.
    pub fn prepare_list(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        view: &ViewSpec,
        camera: &Camera,
        pixels: [u32; 2],
        complete: bool,
        list: Option<&[(u8, ChunkKey)]>,
    ) -> Option<WorldDraw> {
        let grid = frame.grid?;
        self.notes.clear();
        if self.world != frame.world {
            self.reset_for_world(frame.world);
        }
        if self.free_meshes.is_empty() && self.meshes.is_empty() {
            self.free_meshes = (0..self.caps.meshes as u32).rev().collect();
        }
        if self.free_bricks.is_empty() && self.bricks.is_empty() {
            self.free_bricks = (0..self.caps.bricks as u32).rev().collect();
        }
        // A handle (wgpu's buffers are shared references), so `self` stays free to borrow.
        let store = self
            .store
            .get_or_insert_with(|| {
                cav_prof::count!(work, "gpu.buffers_created", 1);
                crate::tracked::buffer(
                    gpu,
                    crate::tracked::GpuMemoryKind::WorldBricks,
                    "world bricks",
                    (MAX_BRICK_SLOTS * BRICK_WORDS * 4) as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                )
            })
            .clone();
        let store = &store;
        let arena = self
            .arena
            .get_or_insert_with(|| {
                cav_prof::count!(work, "gpu.buffers_created", 1);
                crate::tracked::buffer(
                    gpu,
                    crate::tracked::GpuMemoryKind::ChunkMeshes,
                    "world quads",
                    (MAX_WORLD_QUADS * 8) as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                )
            })
            .clone();
        let arena = &arena;
        if self.persistent.is_none() {
            self.persistent = Some(Persistent::new(gpu, pipelines, store, arena));
            self.around_stale = true;
        }
        // What this camera's clipmap draws of what is resident, or what the LOD view's list names
        // (with, for an entry not resident and not on its way, its nearest resident ancestor).
        let levels = levels(&grid, lod_centre(view), frame.ring, frame.levels.max(1));
        // The seams' cross-fade: the camera's rings (not a LOD view's list), a ring wide enough.
        let blend = list.is_none()
            && view.seams == cav_sim::world::clipmap::Seams::Dither
            && cav_sim::world::clipmap::seam_band(frame.ring).is_some();
        let centre_at = lod_centre(view);
        let wanted: Option<HashSet<(u8, ChunkKey)>> = list.map(|list| {
            let mut set: HashSet<(u8, ChunkKey)> = list.iter().copied().collect();
            let mut by_ancestor = 0usize;
            for &(level, key) in list {
                let resident = if level == 0 {
                    frame.chunks.contains_key(&key)
                } else {
                    frame.bricks.contains_key(&(level, key))
                };
                if resident || frame.waiting.contains(&(level, key)) {
                    continue;
                }
                let found = (level + 1..cav_sim::world::clipmap::MAX_LEVELS)
                    .map(|to| (to, cav_sim::world::clipmap::ancestor(level, key, to)))
                    .find(|item| frame.bricks.contains_key(item));
                if let Some(item) = found {
                    set.insert(item);
                    by_ancestor += 1;
                }
            }
            if by_ancestor > 0 {
                self.notes.push(format!(
                    "LOD view: {by_ancestor} nodes not resident are drawn by a coarser brick that is"
                ));
            }
            set
        });
        let selected = |level: u8, key: ChunkKey| match &wanted {
            Some(set) => set.contains(&(level, key)),
            None => levels.get(usize::from(level)).is_some_and(|l| {
                l.contains(key)
                    || (blend
                        && l.blends(key, frame.ring)
                        && l.reaches_band(&grid, key, centre_at, frame.ring))
            }),
        };
        let near: Vec<(ChunkKey, &Arc<ChunkCells>)> =
            frame.chunks.iter().filter(|(k, _)| selected(0, **k)).map(|(k, c)| (*k, c)).collect();
        // Nearest the camera first, so that a full brick store keeps the nearest.
        let eye_at = camera.origin + camera.eye;
        let mut far: Vec<(&(u8, ChunkKey), &Arc<Brick>)> =
            frame.bricks.iter().filter(|((level, key), _)| *level > 0 && selected(*level, *key)).collect();
        let distance = |k: &(u8, ChunkKey)| (grid.brick_box(k.0, k.1).centre() - eye_at).length();
        far.sort_by(|a, b| distance(a.0).total_cmp(&distance(b.0)).then(a.0.cmp(b.0)));
        // What the streaming no longer holds is kept, retired: drawn only in place of what is not
        // yet ready where it was ([`stand_ins`]), and let go when it has not been needed for
        // RETIRED_PREPARES prepares or its room is. What it has made again keeps its old copy,
        // drawn, until the new one is made (a mesh below; a brick is written over in its slot).
        for key in self.meshes.keys() {
            if frame.chunks.contains_key(key) {
                self.retired.remove(&(0, *key));
            } else {
                self.retired.entry((0, *key)).or_insert(0);
            }
        }
        self.empty.retain(|k, (c, _)| frame.chunks.get(k).is_some_and(|now| Arc::ptr_eq(now, c)));
        for key in self.bricks.keys() {
            if frame.bricks.contains_key(key) {
                self.retired.remove(key);
            } else {
                self.retired.entry(*key).or_insert(0);
            }
        }
        // Make the meshes wanted: the missing first, then those whose neighbours have come or
        // gone since they were made (kept drawn until their new mesh is made), nearest the camera
        // first (at most MAX_MESHES_PER_DRAW a frame unless complete), on as many threads as the
        // read uses (one in a page); the buffers are made here in the same order, so slots do not
        // depend on the thread count.
        let eye = camera.origin + camera.eye;
        // Nothing to mesh last frame and nothing changed since (the resident chunks, by key and by
        // the cells they hold; the near set; the meshes held): nothing to mesh now, without
        // looking at every near chunk's neighbours again (TASK-S25-11: a quarter of the frame).
        let print = {
            let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
            let key = |k: &ChunkKey| {
                (k.x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (k.y as u64).rotate_left(21)
                    ^ (k.z as u64).rotate_left(42)
            };
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (k, c) in &frame.chunks {
                h = mix(mix(h, key(k)), Arc::as_ptr(c) as usize as u64);
            }
            for (k, _) in &near {
                h = mix(h, key(k));
            }
            mix(
                mix(mix(h, self.meshes.len() as u64), self.empty.len() as u64),
                self.meshed ^ self.dropped.rotate_left(32),
            )
        };
        let mut todo = if self.idle == Some(print) { Vec::new() } else { self.to_mesh(&near, frame, eye) };
        let nothing_to_mesh = todo.is_empty();
        // At a cap with the same wanted as when it was reached: nothing is meshed (it would be
        // thrown away again), and the cap is said again.
        let fingerprint = self.fingerprint(&todo);
        match &self.full {
            Some((at, notes)) if *at == fingerprint => {
                // Every cap that bound, not only the last (S4's third review, minor 7).
                self.notes.extend(notes.iter().cloned());
                todo.clear();
            }
            _ => self.full = None,
        }
        let most = self.meshes_a_frame.map_or(MAX_MESHES_PER_DRAW, |n| n.min(MAX_MESHES_PER_DRAW));
        // Off the frame the threads take everything wanted, a bounded number at a time; in the
        // frame at most `most` are made.
        let off_frame = self.background && !complete && self.meshes_a_frame.is_none();
        let mut skipped = if complete || off_frame { 0 } else { todo.len().saturating_sub(most) };
        todo.truncate(todo.len() - skipped);
        // Each neighbour of `key`, and of each only the layer against it.
        let neighbours_of = |key: ChunkKey| -> [Option<Arc<ChunkCells>>; 6] {
            std::array::from_fn(|face| {
                let d = AROUND[face];
                frame
                    .chunks
                    .get(&ChunkKey::new(
                        key.x + i64::from(d[0]),
                        key.y + i64::from(d[1]),
                        key.z + i64::from(d[2]),
                    ))
                    .cloned()
            })
        };
        let use_cell_ref = self.cell_mesher_reference;
        let mesh_of = |key: ChunkKey, cells: &ChunkCells| {
            cav_prof::span!(L2, "chunk.mesh");
            let around = neighbours_of(key);
            if use_cell_ref {
                let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                    around[face].as_ref().map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
                });
                greedy_mesh_by_cells(&cells.materials(), layers.each_ref().map(Option::as_deref), 0)
            } else {
                greedy_mesh_chunk(cells, around.each_ref().map(Option::as_deref), 0)
            }
        };
        let meshing = web_time::Instant::now();
        // What is meshed this frame: each chunk with its cells and its neighbours as they were.
        let mut ready: Vec<(ChunkKey, Arc<ChunkCells>, [bool; 6], Mesh)> = Vec::new();
        if off_frame {
            // Off the frame (TASK-S25-10): what the threads have done is taken in when its
            // chunk and neighbours are still the ones it was made from (else it is made again
            // below); the rest of what is wanted is handed out, nearest first, a bounded
            // number in flight. Nothing here waits.
            let threads = cav_sim::read::threads().max(1);
            let mesher = self.mesher.get_or_insert_with(|| mesher::Mesher::new(threads));
            let near_now: HashMap<ChunkKey, &Arc<ChunkCells>> = near.iter().map(|(k, c)| (*k, *c)).collect();
            for (key, cells, then, mesh) in mesher.done() {
                let current = near_now.get(&key).is_some_and(|c| Arc::ptr_eq(c, &cells));
                if self.accept_stale_meshes || (current && around(frame, key) == then) {
                    ready.push((key, cells, then, mesh));
                }
            }
            let taken: HashSet<ChunkKey> = ready.iter().map(|r| r.0).collect();
            for (_, _, key, cells) in &todo {
                if taken.contains(key) || mesher.in_flight.contains(key) {
                    continue;
                }
                if mesher.in_flight.len() >= mesher::IN_FLIGHT_PER_THREAD * threads {
                    break;
                }
                mesher.send(
                    *key,
                    Arc::clone(cells),
                    neighbours_of(*key),
                    around(frame, *key),
                    cav_prof::context(),
                );
            }
            // Left for later frames: what is wanted and not taken in this frame (handed out or
            // waiting to be).
            skipped = todo.iter().filter(|t| !taken.contains(&t.2)).count();
        } else {
            // In batches (eight a thread), until MESH_MILLISECONDS have gone (at least one
            // batch; all of them for a picture taken once): what keeps a page's frame, which has
            // one thread, from meshing for tens of milliseconds (TASK-S4-27).
            let threads = cav_sim::read::threads().max(1);
            let mesh_batch = |part: &[(bool, f64, ChunkKey, &Arc<ChunkCells>)]| -> Vec<Mesh> {
                let threads = threads.min(part.len()).max(1);
                if threads == 1 {
                    return part.iter().map(|(_, _, key, cells)| mesh_of(*key, cells)).collect();
                }
                let per = part.len().div_ceil(threads);
                let prof_ctx = cav_prof::context();
                std::thread::scope(|scope| {
                    let handles: Vec<_> = part
                        .chunks(per)
                        .map(|share| {
                            let mesh_of = &mesh_of;
                            scope.spawn(move || {
                                let _adopted = cav_prof::adopt(prof_ctx);
                                share
                                    .iter()
                                    .map(|(_, _, key, cells)| mesh_of(*key, cells))
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                })
            };
            let mut meshes: Vec<Mesh> = Vec::with_capacity(todo.len());
            for part in todo.chunks(threads * 8) {
                let late = self.meshes_a_frame.is_none()
                    && meshing.elapsed().as_secs_f64() * 1e3 > MESH_MILLISECONDS;
                if !complete && !meshes.is_empty() && late {
                    break;
                }
                meshes.extend(mesh_batch(part));
            }
            skipped += todo.len() - meshes.len();
            todo.truncate(meshes.len());
            ready = todo
                .iter()
                .zip(meshes)
                .map(|((_, _, key, cells), mesh)| (*key, Arc::clone(cells), around(frame, *key), mesh))
                .collect();
        }
        if !ready.is_empty() {
            let verts: u64 = ready.iter().map(|r| r.3.vertices.len() as u64).sum();
            cav_prof::count!(work, "mesh.chunks_meshed", ready.len() as u64);
            cav_prof::count!(work, "mesh.vertices", verts);
        }
        let mut uploaded_bytes: u64 = 0;
        self.meshed += ready.len() as u64;
        for (key, cells, now, mut mesh) in ready {
            let (key, cells) = (&key, &cells);
            // A mesh made again replaces the old one: its slot and vertices are given back first.
            let old = self.meshes.remove(key);
            if let Some(old) = &old {
                self.vertices -= old.vertex_count;
            }
            if mesh.indices.is_empty() {
                // Buried whole: nothing to draw, and nothing to make again while it stays.
                if let Some(old) = old {
                    self.free_meshes.push(old.slot);
                    if let Some(block) = old.block {
                        self.quads.give(block);
                    }
                }
                self.empty.insert(*key, (Arc::clone(cells), now));
                continue;
            }
            self.empty.remove(key);
            // Room made from retired meshes first: they stand in only until what replaces them
            // is drawn, which this mesh is part of.
            while (self.vertices + mesh.vertices.len() > self.caps.vertices
                || (old.is_none() && self.free_meshes.is_empty()))
                && self.retire_one(0)
            {}
            let reached = if self.vertices + mesh.vertices.len() > self.caps.vertices {
                Some(format!(
                    "near field vertices: meshes past {} vertices are not drawn (the nearest are)",
                    self.caps.vertices
                ))
            } else if old.is_none() && self.free_meshes.is_empty() {
                Some(format!(
                    "near field chunks: chunks past {} are not drawn (the nearest are)",
                    self.caps.meshes
                ))
            } else {
                None
            };
            if let Some(note) = reached {
                // A chunk already drawn keeps its old mesh (a hole where a neighbour left is
                // better than the chunk gone); one not yet drawn waits. The rest are still tried:
                // a smaller mesh further down may fit (S4's second review, J3).
                if let Some(old) = old {
                    self.vertices += old.vertex_count;
                    self.meshes.insert(*key, old);
                }
                if !self.notes.contains(&note) {
                    self.notes.push(note.clone());
                }
                // Remembered against what is wanted after this frame's meshes are kept.
                match &mut self.full {
                    Some((_, notes)) if !notes.contains(&note) => notes.push(note),
                    Some(_) => {}
                    None => self.full = Some((0, vec![note])),
                }
                continue;
            }
            // Its block of the quad buffer (when the world is drawn from it); none free: the cap.
            let quads = (mesh.indices.len() / 6) as u32;
            // A block for the new mesh: tried with the old mesh's block held, then with it given
            // back (this mesh replaces it); if none fits even so, the old block is taken back
            // exactly (its quads are still the old mesh's) and the cap is said and remembered.
            let old_block = old.as_ref().and_then(|o| o.block);
            let room = (self.caps.vertices / 2) as u32;
            let block = if self.per_chunk_draw {
                None
            } else {
                let mut got = self.quads.take(quads, room);
                let mut old_given = false;
                if got.is_none()
                    && let Some(b) = old_block
                {
                    self.quads.give(b);
                    old_given = true;
                    got = self.quads.take(quads, room);
                    if got.is_none() {
                        let again = self.quads.take_exact(b);
                        debug_assert!(again, "the old block is taken back");
                        old_given = false;
                    }
                }
                match got {
                    Some(block) => {
                        if !old_given && let Some(b) = old_block {
                            self.quads.give(b);
                        }
                        Some(block)
                    }
                    None => {
                        let note = format!(
                            "near field quads: the world's quad buffer is full ({room} quads); meshes past it are not drawn"
                        );
                        if let Some(old) = old {
                            self.vertices += old.vertex_count;
                            self.meshes.insert(*key, old);
                        }
                        if !self.notes.contains(&note) {
                            self.notes.push(note.clone());
                        }
                        // Remembered, as the other caps are, so the same is not meshed again.
                        match &mut self.full {
                            Some((_, notes)) if !notes.contains(&note) => notes.push(note),
                            Some(_) => {}
                            None => self.full = Some((0, vec![note])),
                        }
                        continue;
                    }
                }
            };
            let slot = match &old {
                Some(old) => old.slot,
                None => self.free_meshes.pop().expect("a free slot, checked above"),
            };
            let buffers = if self.per_chunk_draw {
                for vertex in &mut mesh.vertices {
                    vertex.cell[3] = slot as u16;
                }
                let buffer = |label, contents: &[u8], usage| {
                    cav_prof::count!(work, "gpu.buffers_created", 1);
                    crate::tracked::buffer_init(
                        gpu,
                        crate::tracked::GpuMemoryKind::ChunkMeshes,
                        label,
                        contents,
                        usage,
                    )
                };
                uploaded_bytes += (mesh.vertices.len() * size_of::<ChunkVertex>()
                    + mesh.indices.len() * size_of::<u32>()) as u64;
                Some((
                    buffer(
                        "chunk vertices",
                        bytemuck::cast_slice(&mesh.vertices),
                        wgpu::BufferUsages::VERTEX,
                    ),
                    buffer("chunk indices", bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
                ))
            } else {
                None
            };
            if let Some((at, _)) = block {
                let packed = pack_quads(&mesh, slot);
                let quad_bytes: &[u8] = bytemuck::cast_slice(&packed);
                uploaded_bytes += quad_bytes.len() as u64;
                crate::tracked::write_buffer(gpu, arena, u64::from(at) * 8, quad_bytes);
            }
            self.vertices += mesh.vertices.len();
            self.meshes.insert(
                *key,
                GpuMesh {
                    slot,
                    buffers,
                    block,
                    quads,
                    count: mesh.indices.len() as u32,
                    vertex_count: mesh.vertices.len(),
                    source: Arc::clone(cells),
                    around: now,
                },
            );
        }
        self.mesh_ms = meshing.elapsed().as_secs_f64() * 1e3;
        // Remembered only when nothing was to be made (so nothing was made, and `print` holds).
        self.idle = nothing_to_mesh.then_some(print);
        // The fingerprint of what will be wanted next frame if nothing changes: what this frame
        // left (the same chunks as would be listed then), so that the next frame skips them.
        if self.full.is_some() {
            let left = self.to_mesh(&near, frame, eye);
            let at = self.fingerprint(&left);
            if let Some((then, _)) = &mut self.full {
                *then = at;
            }
        }
        self.incomplete = skipped > 0 && self.full.is_none();
        // Upload the bricks wanted, in the frustum and missing, nearest first. At the slot cap a
        // brick held but outside the frustum gives its slot up, so that "the nearest are" drawn
        // stays true after the camera turns (S4's second review, minor 15).
        let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|v| v as f32));
        let seen = |key: &(u8, ChunkKey)| {
            let lo = grid.brick_lo_from(key.0, key.1, camera.origin);
            visible(&planes, [lo.x as f32, lo.y as f32, lo.z as f32], grid.brick_side(key.0) as f32)
        };
        let mut unseen: Vec<(u8, ChunkKey)> = self.bricks.keys().filter(|k| !seen(k)).copied().collect();
        for (key, brick) in &far {
            if let Some((slot, held)) = self.bricks.get_mut(*key) {
                // Made again: written over in its slot, this frame (the old one drawn till now).
                if !Arc::ptr_eq(held, brick) {
                    *held = Arc::clone(brick);
                    crate::tracked::write_buffer(
                        gpu,
                        store,
                        (*slot as usize * BRICK_WORDS * 4) as u64,
                        bytemuck::cast_slice(&brick_words(brick)),
                    );
                    uploaded_bytes += (BRICK_WORDS * 4) as u64;
                }
                continue;
            }
            if !seen(key) {
                continue;
            }
            if self.free_bricks.is_empty() {
                self.retire_one(1);
            }
            if self.free_bricks.is_empty()
                && let Some(out) = unseen.pop()
            {
                self.drop_brick(out);
            }
            let Some(slot) = self.free_bricks.pop() else {
                self.notes.push(format!(
                    "far field: bricks past {} are not drawn (the nearest are)",
                    self.caps.bricks
                ));
                break;
            };
            crate::tracked::write_buffer(
                gpu,
                store,
                (slot as usize * BRICK_WORDS * 4) as u64,
                bytemuck::cast_slice(&brick_words(brick)),
            );
            uploaded_bytes += (BRICK_WORDS * 4) as u64;
            self.bricks.insert(**key, (slot, Arc::clone(brick)));
            self.around_stale = true;
        }
        // The handover (TASK-S4-26): what this camera's clipmap draws but cannot yet (waiting in
        // the streaming's queue, resident but not yet meshed, or a brick in view not uploaded),
        // and what is held but not drawn by it (retired, or resident for another camera or a
        // tower). Of the held, those over something not ready are drawn in its place this frame.
        let ready = |key: &ChunkKey, cells: &Arc<ChunkCells>| {
            self.meshes.contains_key(key)
                || self.empty.get(key).is_some_and(|(made, _)| Arc::ptr_eq(made, cells))
        };
        let selected = |(level, key): (u8, ChunkKey)| selected(level, key);
        let unready: Vec<(u8, ChunkKey)> = frame
            .waiting
            .iter()
            .copied()
            .filter(|item| selected(*item))
            .chain(near.iter().filter(|(k, c)| !ready(k, c)).map(|(k, _)| (0, *k)))
            .chain(far.iter().filter(|(k, _)| !self.bricks.contains_key(*k) && seen(k)).map(|(k, _)| **k))
            .collect();
        let near_keys: HashSet<ChunkKey> = near.iter().map(|(k, _)| *k).collect();
        let held = self
            .meshes
            .keys()
            .filter(|k| !near_keys.contains(k))
            .map(|k| (0, *k))
            // A retired brick the camera selects again stands in for itself while it is made again.
            .chain(self.bricks.keys().filter(|k| !selected(**k) || self.retired.contains_key(*k)).copied())
            // And a brick the streaming still holds (standing in, or for another camera) that this
            // camera has no copy of yet, when it is in view: uploaded below if it stands in.
            .chain(
                frame
                    .bricks
                    .keys()
                    .filter(|k| {
                        !self.without_resident_stand_ins
                            && k.0 > 0
                            && !selected(**k)
                            && !self.bricks.contains_key(*k)
                            && seen(k)
                    })
                    .copied(),
            );
        let unready_items = unready;
        let standing =
            if self.without_stand_ins { Vec::new() } else { stand_ins(unready_items.iter().copied(), held) };
        for item in &standing {
            if item.0 == 0 || self.bricks.contains_key(item) {
                continue;
            }
            let Some(brick) = frame.bricks.get(item) else { continue };
            if self.free_bricks.is_empty()
                && let Some(out) = unseen.pop()
            {
                self.drop_brick(out);
            }
            let Some(slot) = self.free_bricks.pop() else { break };
            crate::tracked::write_buffer(
                gpu,
                store,
                (slot as usize * BRICK_WORDS * 4) as u64,
                bytemuck::cast_slice(&brick_words(brick)),
            );
            uploaded_bytes += (BRICK_WORDS * 4) as u64;
            self.bricks.insert(*item, (slot, Arc::clone(brick)));
            self.around_stale = true;
        }
        if !self.retired_held {
            for idle in self.retired.values_mut() {
                *idle = idle.saturating_add(1);
            }
        }
        for item in &standing {
            if let Some(idle) = self.retired.get_mut(item) {
                *idle = 0;
            }
        }
        let stale: Vec<(u8, ChunkKey)> =
            self.retired.iter().filter(|(_, idle)| **idle > RETIRED_PREPARES).map(|(k, _)| *k).collect();
        for item in stale {
            if item.0 == 0 {
                self.drop_mesh(item.1);
            } else {
                self.drop_brick(item);
            }
        }
        // This frame's buffers: the chunks' origins by slot, the draws, the brick instances.
        let origin = camera.origin;
        let mut origins = vec![[0f32; 4]; MAX_CHUNK_SLOTS];
        // Each drawn chunk: its slot, index count, first quad in the quad buffer, and its first
        // quad in the frame's one draw (the quads of the chunks before it).
        let mut draws: Vec<[u32; 4]> = Vec::new();
        let mut total_quads = 0u32;
        let mut chunks = Vec::new();
        self.drawn.clear();
        // The stand-in regions (TASK-S25-23): a stand-in draws only where the stencil is not its
        // own region, so never over a ready item inside it, and in front of any other.
        let far_ready = far.iter().map(|(k, _)| **k).filter(|_| !self.far_left_out_of_regions);
        let regions = stand_in_groups(&standing, near.iter().map(|(k, _)| (0u8, *k)).chain(far_ready));
        self.items.clear();
        self.regions = (regions.regions, regions.shared);
        if regions.shared > 0 {
            self.notes.push(format!(
                "{} stand-in regions share one stencil value (at most {} told apart)",
                regions.shared,
                cav_sim::world::clipmap::MAX_STAND_IN_GROUPS
            ));
        }
        let region_of_standing: HashMap<(u8, ChunkKey), u8> =
            standing.iter().copied().zip(regions.standing.iter().copied()).collect();
        // Ready chunks first, then the stand-ins, each by region (stable: with no stand-in, the
        // order is the near list's).
        let mut chunk_order: Vec<(u8, bool, ChunkKey)> =
            near.iter().map(|(k, _)| (regions.of_ready((0, *k)), false, *k)).collect();
        chunk_order.sort_by_key(|(region, _, _)| *region);
        let mut standing_chunks: Vec<(u8, bool, ChunkKey)> = standing
            .iter()
            .filter(|(level, _)| *level == 0 && !self.stand_ins_hidden)
            .map(|item| (region_of_standing[item], true, item.1))
            .collect();
        standing_chunks.sort_by_key(|(region, _, _)| *region);
        chunk_order.extend(standing_chunks);
        // Where each item's run starts in `chunks` and in the quads.
        let mut chunk_marks: Vec<(usize, u32)> = Vec::with_capacity(chunk_order.len() + 1);
        for &(region, stand_in, key) in &chunk_order {
            chunk_marks.push((chunks.len(), total_quads));
            if let Some(mesh) = self.meshes.get(&key) {
                let lo = grid.brick_lo_from(0, key, origin);
                let tag = if self.tint_by_item {
                    self.items.len() as f32
                } else {
                    region_tag(region, stand_in) as f32
                };
                self.items.push((0, key, stand_in));
                origins[mesh.slot as usize] = [lo.x as f32, lo.y as f32, lo.z as f32, tag];
                // (The control's fault: every draw reading its quads one quad on in the buffer.)
                let offset = mesh.block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
                draws.push([mesh.slot, mesh.count, offset, total_quads]);
                total_quads += mesh.quads;
                chunks.push(key);
                self.drawn.push((0, key));
            } else if self.empty.contains_key(&key) && near_keys.contains(&key) {
                self.drawn.push((0, key));
            }
        }
        // The bricks to march: those in the camera's frustum, nearest first, as many as the
        // frame's budget of pixels allows (MAX_BRICK_OVERDRAW times the pane): what bounds one
        // submission's far-field work. Bricks behind the camera are never counted against it.
        let eye_world = camera.origin + camera.eye;
        let held: Vec<((u8, ChunkKey), u32)> = far
            .iter()
            .map(|(key, _)| **key)
            .chain(standing.iter().filter(|(level, _)| *level > 0).copied())
            .filter_map(|key| self.bricks.get(&key).map(|(slot, _)| (key, *slot)))
            .collect();
        let candidates: Vec<BrickCandidate> = held
            .iter()
            .map(|(key, _)| {
                let b = grid.brick_box(key.0, key.1);
                let side = grid.brick_side(key.0);
                let distance = (b.centre() - eye_world).length();
                let lo = grid.brick_lo_from(key.0, key.1, origin);
                BrickCandidate {
                    distance,
                    pixels: brick_pixels(side, distance, camera, view, pixels[1]),
                    visible: visible(&planes, [lo.x as f32, lo.y as f32, lo.z as f32], side as f32),
                }
            })
            .collect();
        let pane = (f64::from(pixels[0]) * f64::from(pixels[1])).max(1.0);
        let (chosen, left) = choose_bricks(&candidates, MAX_BRICK_OVERDRAW * pane);
        if left > 0 {
            self.notes.push(format!(
                "far field cut: its {left} farthest visible bricks are not drawn (a frame marches at most \
                 {MAX_BRICK_OVERDRAW} times the pane's pixels)"
            ));
        }
        self.marched = chosen.iter().map(|&i| candidates[i].pixels).sum::<f64>() / pane;
        chunk_marks.push((chunks.len(), total_quads));
        // What is ready near no stand-in marks READY_STENCIL, not 0: 0 is left to the samples
        // nothing ready drew, where the seams' band pass draws nothing (TASK-S25-27).
        let stencil = |region: u8| match (self.one_stencil_value, region) {
            (true, _) => STAND_IN_STENCIL,
            (false, 0) => READY_STENCIL,
            (false, r) => u32::from(r),
        };
        let chunk_runs: Vec<Run> =
            runs_of(chunk_order.iter().map(|(region, stand_in, _)| (*region, *stand_in)))
                .into_iter()
                .map(|((region, stand_in), range)| Run {
                    stand_in,
                    stencil: stencil(region),
                    chunks: chunk_marks[range.start].0..chunk_marks[range.end].0,
                    quads: chunk_marks[range.start].1..chunk_marks[range.end].1,
                })
                .collect();
        // The ready bricks first, then the stand-ins: drawn in that order (TASK-S25-21), each by
        // region (TASK-S25-23; stable, so nearest first within one).
        let standing_set: HashSet<(u8, ChunkKey)> = standing.iter().copied().collect();
        type Chosen = Vec<((u8, ChunkKey), u32)>;
        let (mut order, mut standing_order): (Chosen, Chosen) =
            chosen.iter().map(|&i| held[i]).partition(|(key, _)| !standing_set.contains(key));
        order.sort_by_key(|(key, _)| regions.of_ready(*key));
        standing_order.sort_by_key(|(key, _)| region_of_standing[key]);
        let ready_bricks = order.len();
        if !self.stand_ins_hidden {
            order.extend(standing_order);
        }
        let brick_region = |i: usize, key: &(u8, ChunkKey)| {
            if i < ready_bricks { (regions.of_ready(*key), false) } else { (region_of_standing[key], true) }
        };
        self.drawn.extend(order.iter().map(|(key, _)| *key));
        if let Some(log) = &mut self.swap_log {
            log.observe(&self.drawn);
        }

        // Drawn whole, never dithered by the seams' band: a brick standing in, and one holding
        // something of this camera's not yet ready (its finer partner in the band is missing).
        let whole_set: HashSet<(u8, ChunkKey)> = if self.stand_ins_dithered {
            HashSet::default()
        } else {
            let mut set: HashSet<(u8, ChunkKey)> = standing.iter().copied().collect();
            for &(level, key) in &unready_items {
                for to in level + 1..cav_sim::world::clipmap::MAX_LEVELS {
                    set.insert((to, cav_sim::world::clipmap::ancestor(level, key, to)));
                }
            }
            // A brick under which nothing finer is drawn this frame is drawn whole too
            // (TASK-S25-19): the seams' band dithers a coarse level over the finer one, and where
            // the finer level draws nothing (the camera high above its box's ground, or diving)
            // the dither's gaps were holes.
            if !self.band_dithered_without_finer {
                let mut under: HashSet<(u8, ChunkKey)> = HashSet::default();
                for &(level, key) in chunks
                    .iter()
                    .map(|k| (0u8, *k))
                    .chain(order.iter().map(|(k, _)| *k))
                    .collect::<Vec<_>>()
                    .iter()
                {
                    for to in level + 1..cav_sim::world::clipmap::MAX_LEVELS {
                        if !under.insert((to, cav_sim::world::clipmap::ancestor(level, key, to))) {
                            break;
                        }
                    }
                }
                set.extend(order.iter().map(|(k, _)| *k).filter(|k| !under.contains(k)));
            }
            set
        };
        // The seams' band in a pass of its own (TASK-S25-27): the ready bricks whose band samples
        // it draws go last among the ready ones (stable, so nearest first still), and are drawn
        // again after everything ready. A brick is in it when it is dithered (level 1 or more, not
        // whole) and its box, with the half brick a hit followed back from a buried face can move
        // (`MAX_BURIED_STEPS`), reaches across into its band, measured as the shader does.
        let split = blend && !self.band_in_one_pass;
        let band = cav_sim::world::clipmap::seam_band(frame.ring).unwrap_or((0.0, 1.0));
        let centre_world = lod_centre(view);
        let in_band = |key: &(u8, ChunkKey)| {
            if !split || key.0 == 0 || whole_set.contains(key) {
                return false;
            }
            if self.seams_on_the_snapped_edge {
                return true;
            }
            let b = grid.brick_box(key.0, key.1);
            let finer = grid.brick_side(key.0 - 1);
            let margin = 0.5 * grid.brick_side(key.0) + 1e-3 * finer;
            let (mut near, mut far) = (0f64, 0f64);
            for (c, lo, hi) in [(centre_world.x, b.lo.x, b.hi.x), (centre_world.y, b.lo.y, b.hi.y)] {
                near = near.max((lo - c).max(c - hi).max(0.0) - margin);
                far = far.max((c - lo).abs().max((hi - c).abs()) + margin);
            }
            near < (band.0 + band.1) * finer && far > band.0 * finer
        };
        let (mut ready_order, rest) = (order[..ready_bricks].to_vec(), order[ready_bricks..].to_vec());
        ready_order.sort_by_key(|(key, _)| in_band(key));
        let band_bricks = ready_order.iter().filter(|(key, _)| in_band(key)).count();
        order = ready_order;
        order.extend(rest);
        let band_range = (ready_bricks - band_bricks) as u32..ready_bricks as u32;
        let brick_runs: Vec<Run> =
            runs_of(order.iter().enumerate().map(|(i, (key, _))| brick_region(i, key)))
                .into_iter()
                .map(|((region, stand_in), range)| Run {
                    stand_in,
                    stencil: stencil(region),
                    chunks: 0..0,
                    quads: range.start as u32..range.end as u32,
                })
                .collect();
        let mut instances: Vec<BrickInstance> = Vec::new();
        for (i, (key, slot)) in order.iter().enumerate() {
            let (region, stand_in) = brick_region(i, key);
            let tag = if self.tint_by_item { self.items.len() as u32 } else { region_tag(region, stand_in) };
            self.items.push((key.0, key.1, stand_in));
            let lo = grid.brick_lo_from(key.0, key.1, origin);
            let cell = grid.brick_side(key.0) / f64::from(BRICK_SIDE);
            instances.push(BrickInstance {
                origin: [lo.x as f32, lo.y as f32, lo.z as f32, cell as f32],
                info: [
                    *slot,
                    u32::from(key.0),
                    // Bit 0: drawn whole; above it, its tag for `tint_by_region`.
                    u32::from(whole_set.contains(key)) | (tag << 1),
                    // The brick's own number for the seams' dither (stable as it moves slots).
                    (key.1.x as u32).wrapping_mul(0x9E37_79B9)
                        ^ (key.1.y as u32).wrapping_mul(0x85EB_CA6B)
                        ^ (key.1.z as u32).wrapping_mul(0xC2B2_AE35)
                        ^ u32::from(key.0).wrapping_mul(0x27D4_EB2F),
                ],
            });
        }
        let eye = camera.eye.to_f32();
        let forward = camera.forward.to_f32();
        let ortho = f32::from(u8::from(view.projection == cav_sim::Projection::Orthographic));
        let look = crate::look::ResolvedLook::of(view);
        let lit = f32::from(u8::from(look.key_light));
        // The world tinted by level: `overlay bands`, or `overlay level` (S5).
        let by_level =
            view.overlay.bands || view.overlay.world == cav_sim::world::lod_view::WorldOverlay::Level;
        // The seams' band (`seam_band`, in the finer level's bricks) and where it is measured from:
        // the camera's continuous place, or (the control) each finer ring's snapped middle.
        let mode = match (blend, self.seams_on_the_snapped_edge) {
            (false, _) => 0.0,
            (true, false) => 1.0,
            (true, true) => 2.0,
        };
        let centre = (lod_centre(view) - origin).to_f32();
        let mut rings = [[0f32; 4]; 12];
        for (k, ring) in rings.iter_mut().enumerate().skip(1) {
            if let Some(finer) = levels.get(k - 1) {
                let side = grid.brick_side(finer.level);
                let mid = |a: usize| 0.5 * (finer.lo[a] + finer.hi[a]) as f64 * side;
                let at = (grid.origin - origin) + cav_core::Vec3::new(mid(0), mid(1), mid(2));
                *ring = [at.x as f32, at.y as f32, at.z as f32, 0.0];
            }
        }
        let uniform = WorldUniform {
            view_proj: camera.view_proj.to_f32(),
            eye: [eye[0], eye[1], eye[2], ortho],
            forward: [forward[0], forward[1], forward[2], 0.0],
            params: [grid.pitch as f32, f32::from(u8::from(by_level)), lit, grid.chunk_side() as f32],
            seams: [centre[0], centre[1], centre[2], mode],
            band: [band.0 as f32, band.1 as f32, frame.ring as f32, f32::from(u8::from(split))],
            rings,
            draws: [
                draws.len() as u32,
                u32::from(self.dither_in_the_screen),
                u32::from(self.buried_faces_drawn),
                self.tint_by_region,
            ],
            tests: [self.band_skip as u32, 0, 0, 0],
        };
        let palette = colour_palette(&frame.colours);
        // Written into the buffers that live as long as the renderer (TASK-S25-11): no buffer
        // and no bind group is made a frame.
        let p = self.persistent.as_ref().expect("made above");
        crate::tracked::write_buffer(gpu, &p.uniform, 0, bytemuck::bytes_of(&uniform));
        crate::tracked::write_buffer(gpu, &p.palette, 0, bytemuck::cast_slice(&palette));
        // The glow goes in a buffer of its own, only when the world has any (or to clear what a
        // world that had some left): the colour palette above is the same bytes either way.
        if !frame.glow.is_empty() || self.glow_uploaded {
            let glow = glow_palette(&frame.glow);
            crate::tracked::write_buffer(gpu, &p.glow_palette, 0, bytemuck::cast_slice(&glow));
            uploaded_bytes += size_of_val(&glow) as u64;
            self.glow_uploaded = !frame.glow.is_empty();
        }
        let slots = draws.iter().map(|d| d[0] as usize + 1).max().unwrap_or(0);
        crate::tracked::write_buffer(gpu, &p.origins, 0, bytemuck::cast_slice(&origins[..slots]));
        uploaded_bytes +=
            (size_of::<WorldUniform>() + size_of_val(&palette) + slots * size_of::<[f32; 4]>()) as u64;
        if !draws.is_empty() {
            let cull =
                CullUniform { planes, sizes: [grid.chunk_side() as f32, draws.len() as f32, 0.0, 0.0] };
            crate::tracked::write_buffer(gpu, &p.cull_uniform, 0, bytemuck::bytes_of(&cull));
            crate::tracked::write_buffer(gpu, &p.draws, 0, bytemuck::cast_slice(&draws));
            uploaded_bytes += (size_of::<CullUniform>() + draws.len() * size_of::<[u32; 4]>()) as u64;
        }
        if !instances.is_empty() {
            crate::tracked::write_buffer(gpu, &p.instances, 0, bytemuck::cast_slice(&instances));
            uploaded_bytes += (instances.len() * size_of::<BrickInstance>()) as u64;
        }
        if self.around_stale {
            let mut table = vec![[NO_NEIGHBOUR | (NO_NEIGHBOUR << 16); 4]; MAX_BRICK_SLOTS];
            for (key, (slot, _)) in &self.bricks {
                table[*slot as usize] = self.around(*key);
            }
            crate::tracked::write_buffer(gpu, &p.around, 0, bytemuck::cast_slice(&table));
            uploaded_bytes += (table.len() * size_of::<[u32; 4]>()) as u64;
            self.around_stale = false;
        }
        cav_prof::count!(work, "gpu.bytes_uploaded", uploaded_bytes);
        let band_runs: Vec<Run> = brick_runs
            .iter()
            .filter(|r| !r.stand_in)
            .map(|r| Run {
                quads: r.quads.start.max(band_range.start)..r.quads.end.min(band_range.end),
                ..r.clone()
            })
            .filter(|r| !r.quads.is_empty())
            .collect();
        Some(WorldDraw {
            chunks,
            bricks: instances.len() as u32,
            chunk_runs,
            brick_runs,
            band_runs,
            emitter_light: look.emitter_light,
        })
    }

    /// The cull pass: one thread a drawn chunk, writing whether it is in the frustum (as its
    /// indirect draw: index count, and one instance or none).
    pub fn cull(
        &self,
        pipelines: &WorldPipelines,
        encoder: &mut wgpu::CommandEncoder,
        draw: &WorldDraw,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let Some(p) = &self.persistent else { return };
        if draw.chunks.is_empty() {
            return;
        }
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("world cull"), timestamp_writes });
        pass.set_pipeline(&pipelines.cull);
        pass.set_bind_group(0, &p.cull_group, &[]);
        pass.dispatch_workgroups((draw.chunks.len() as u32).div_ceil(64), 1, 1);
    }

    /// The slots of `key`'s six neighbours at its level, packed for the `around` table.
    fn around(&self, key: (u8, ChunkKey)) -> [u32; 4] {
        let (level, k) = key;
        let slot = |dx: i64, dy: i64, dz: i64| {
            let n = ChunkKey::new(k.x + dx, k.y + dy, k.z + dz);
            self.bricks.get(&(level, n)).map_or(NO_NEIGHBOUR, |(slot, _)| *slot)
        };
        let pair = |a: u32, b: u32| a | (b << 16);
        [
            pair(slot(-1, 0, 0), slot(1, 0, 0)),
            pair(slot(0, -1, 0), slot(0, 1, 0)),
            pair(slot(0, 0, -1), slot(0, 0, 1)),
            0,
        ]
    }

    /// Draws the frame's chunks and bricks into `pass`: the chunks as one draw of every drawn
    /// chunk's quads from the one quad buffer (the culled ones' corners collapsed in the vertex
    /// stage), or, for the reference (`per_chunk_draw`), each by its own indirect draw.
    ///
    /// What is ready (this camera's chunks and bricks) is drawn first, each run writing its stand-in
    /// region as the stencil of every sample it draws; the stand-ins are drawn after it, each run
    /// only where the stencil is not its own region, so that a stand-in fills what is not ready,
    /// never draws its coarse surface over a finer one of its region that is (TASK-S25-21), and
    /// is drawn in front of what is ready elsewhere (TASK-S25-23; held by
    /// `gpu_no_stand_in_over_what_is_ready`, its controls [`WorldGpu::stand_ins_over_the_ready`]
    /// and [`WorldGpu::one_stencil_value`]). The pass's depth attachment must have a stencil
    /// cleared to 0 ([`crate::renderer::depth_format`]).
    ///
    /// Returns the query index of the mark written between the chunks and the bricks (`None`
    /// where `timing` is inert or the adapter cannot write inside a pass), for the caller to
    /// close the inner scopes with ([`crate::gpu_time::FrameTiming::between`]).
    pub fn draw<'a>(
        &'a self,
        pipelines: &'a WorldPipelines,
        pass: &mut wgpu::RenderPass<'a>,
        draw: &'a WorldDraw,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> Option<u32> {
        let Some(p) = &self.persistent else { return None };
        pass.set_bind_group(0, &p.bind_group, &[]);
        // The light volume is bound only where the pane's look has emitter light (S21-06): the data
        // look binds the off group, so its bytes are those of a world without emitters.
        let light = self.light.as_ref().filter(|_| draw.emitter_light);
        pass.set_bind_group(1, light.unwrap_or(&pipelines.light_dummy), &[]);
        let over = self.stand_ins_over_the_ready;
        // One pipeline (and the bricks' vertex buffer) a kind; a run sets only its stencil value
        // and draws (TASK-S25-23: a frame may have a few hundred runs while regions wait).
        let chunk_runs = |pass: &mut wgpu::RenderPass<'a>, stand_in: bool| {
            let mut runs =
                draw.chunk_runs.iter().filter(|r| r.stand_in == stand_in && !r.chunks.is_empty()).peekable();
            if runs.peek().is_none() {
                return;
            }
            let pipeline = match (self.per_chunk_draw, stand_in && !over) {
                (true, true) => &pipelines.chunk_stand_in,
                (true, false) => &pipelines.chunk,
                (false, true) => &pipelines.quads_stand_in,
                (false, false) => &pipelines.quads,
            };
            pass.set_pipeline(pipeline);
            for run in runs {
                pass.set_stencil_reference(run.stencil);
                if self.per_chunk_draw {
                    for i in run.chunks.clone() {
                        let Some((vertices, indices)) =
                            self.meshes.get(&draw.chunks[i]).and_then(|m| m.buffers.as_ref())
                        else {
                            continue;
                        };
                        pass.set_vertex_buffer(0, vertices.slice(..));
                        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed_indirect(&p.indirect, (i * 20) as u64);
                    }
                } else if !run.quads.is_empty() {
                    pass.draw(6 * run.quads.start..6 * run.quads.end, 0..1);
                }
            }
        };
        let brick_runs = |pass: &mut wgpu::RenderPass<'a>, stand_in: bool| {
            let mut runs =
                draw.brick_runs.iter().filter(|r| r.stand_in == stand_in && !r.quads.is_empty()).peekable();
            if runs.peek().is_none() {
                return;
            }
            pass.set_pipeline(if stand_in && !over { &pipelines.brick_stand_in } else { &pipelines.brick });
            pass.set_vertex_buffer(
                0,
                p.instances.slice(..u64::from(draw.bricks) * size_of::<BrickInstance>() as u64),
            );
            for run in runs {
                pass.set_stencil_reference(run.stencil);
                pass.draw(0..36, run.quads.clone());
            }
        };
        chunk_runs(pass, false);
        // (The chunks' time ends here: the stand-in chunks, few, are timed with the bricks.)
        let chunks_end = timing.mark(pass);
        brick_runs(pass, false);
        // The seams' band: its dithered samples, only where something ready drew (TASK-S25-27).
        // Where nothing drew (the stencil 0) the depth is made the nearest for the band's pass and
        // given back after it; the band's samples mark their region as the ready items do, so a
        // stand-in of their region is not drawn over them.
        if !draw.band_runs.is_empty() && !self.band_pass_skipped {
            pass.set_stencil_reference(0);
            pass.set_pipeline(&pipelines.depth_near);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&pipelines.brick_band);
            pass.set_vertex_buffer(
                0,
                p.instances.slice(..u64::from(draw.bricks) * size_of::<BrickInstance>() as u64),
            );
            for run in &draw.band_runs {
                pass.set_stencil_reference(run.stencil);
                pass.draw(0..36, run.quads.clone());
            }
            pass.set_stencil_reference(0);
            pass.set_pipeline(&pipelines.depth_far);
            pass.draw(0..3, 0..1);
        }
        chunk_runs(pass, true);
        brick_runs(pass, true);
        chunks_end
    }

    /// For tests: the cull pass's output (its indirect draws, 20 bytes a chunk) and the chunks
    /// of `draw`, in order.
    #[must_use]
    pub fn indirect<'a>(&'a self, draw: &'a WorldDraw) -> (Option<&'a wgpu::Buffer>, &'a [ChunkKey]) {
        (self.persistent.as_ref().filter(|_| !draw.chunks.is_empty()).map(|p| p.indirect.raw()), &draw.chunks)
    }

    /// Counts `(chunks_drawn, bricks_marched)` in `draw`.
    pub(crate) fn item_counts(draw: &WorldDraw) -> (u64, u64) {
        (draw.chunks.len() as u64, u64::from(draw.bricks))
    }

    /// Counts `(draw_calls, indirect_draws)` issued by [`Self::draw`] for `draw`.
    pub(crate) fn draw_counts(&self, draw: &WorldDraw) -> (u64, u64) {
        if self.persistent.is_none() {
            return (0, 0);
        }
        let mut draws: u64 = 0;
        let mut indirect: u64 = 0;
        for stand_in in [false, true] {
            for run in draw.chunk_runs.iter().filter(|r| r.stand_in == stand_in && !r.chunks.is_empty()) {
                if self.per_chunk_draw {
                    for i in run.chunks.clone() {
                        if self.meshes.get(&draw.chunks[i]).and_then(|m| m.buffers.as_ref()).is_some() {
                            draws += 1;
                            indirect += 1;
                        }
                    }
                } else if !run.quads.is_empty() {
                    draws += 1;
                }
            }
            draws += draw.brick_runs.iter().filter(|r| r.stand_in == stand_in && !r.quads.is_empty()).count()
                as u64;
        }
        if !draw.band_runs.is_empty() && !self.band_pass_skipped {
            draws += 2 + draw.band_runs.len() as u64;
        }
        (draws, indirect)
    }
}

impl Persistent {
    /// The buffers, at their largest, and their bind groups over `store` and `arena`.
    fn new(gpu: &Gpu, pipelines: &WorldPipelines, store: &wgpu::Buffer, arena: &wgpu::Buffer) -> Self {
        use crate::tracked::GpuMemoryKind as K;
        let buffer = |kind, label, size: usize, usage| {
            cav_prof::count!(work, "gpu.buffers_created", 1);
            crate::tracked::buffer(gpu, kind, label, size as u64, usage | wgpu::BufferUsages::COPY_DST)
        };
        use wgpu::BufferUsages as U;
        let uniform = buffer(K::Globals, "world", size_of::<WorldUniform>(), U::UNIFORM);
        let palette = buffer(K::Globals, "world palette", 256 * 16, U::UNIFORM);
        let glow_palette = buffer(K::Globals, "world glow palette", 256 * 16, U::UNIFORM);
        let origins = buffer(K::ChunkMeshes, "world origins", MAX_CHUNK_SLOTS * 16, U::STORAGE);
        let draws = buffer(K::ChunkMeshes, "world draws", MAX_CHUNK_SLOTS * 16, U::STORAGE);
        let indirect = buffer(
            K::Indirect,
            "world indirect",
            MAX_CHUNK_SLOTS * 20,
            U::STORAGE | U::INDIRECT | U::COPY_SRC,
        );
        let cull_uniform = buffer(K::Globals, "world cull", size_of::<CullUniform>(), U::UNIFORM);
        let instances = buffer(
            K::WorldBricks,
            "world bricks drawn",
            MAX_BRICK_SLOTS * size_of::<BrickInstance>(),
            U::VERTEX,
        );
        let around = buffer(K::WorldBricks, "world bricks' neighbours", MAX_BRICK_SLOTS * 16, U::STORAGE);
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world"),
            layout: &pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: origins.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: store.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: arena.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: indirect.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: around.as_entire_binding() },
            ],
        });
        let cull_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world cull"),
            layout: &pipelines.cull_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cull_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: origins.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: indirect.as_entire_binding() },
            ],
        });
        Self {
            uniform,
            palette,
            glow_palette,
            origins,
            draws,
            indirect,
            cull_uniform,
            instances,
            around,
            bind_group,
            cull_group,
        }
    }
}

#[cfg(test)]
mod tests {
    /// `TASK-S25-55` fix: a world change keeps the swap log (and its frames), as it keeps the other
    /// knobs. Before, `gpu_lod_swaps` read `None` at the end of its first flight. Control: the log
    /// is lost if the line that carries it is removed (checked by hand, then restored).
    #[test]
    fn a_world_change_keeps_the_swap_log() {
        use cav_sim::world::swap_log::SwapLog;
        let mut gpu = super::WorldGpu::default();
        let mut log = SwapLog::new();
        log.observe(&[(0, cav_core::voxel::world::ChunkKey::new(0, 0, 0))]);
        gpu.swap_log = Some(Box::new(log));
        gpu.meshes_a_frame = Some(7);
        gpu.reset_for_world(42);
        assert_eq!(gpu.meshes_a_frame, Some(7), "a knob was lost");
        let kept = gpu.swap_log.as_ref().expect("the swap log was dropped by a world change");
        assert_eq!(kept.frames(), 1, "the log was replaced, not kept");
    }

    use super::*;

    #[test]
    fn the_band_colours_are_the_shader_s() {
        // The legend's colours are the shader's: every `vec3<f32>(…)` of `band`, in order.
        let source = include_str!("world_render.wgsl");
        let body = &source[source.find("fn band(").expect("the shader's band")..];
        let body = &body[..body.find("return").expect("its end")];
        let shader: Vec<[f32; 3]> = body
            .split("vec3<f32>(")
            .skip(1) // what comes before the first colour
            .map(|c| {
                let v: Vec<f32> =
                    c[..c.find(')').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect();
                [v[0], v[1], v[2]]
            })
            .collect();
        assert_eq!(shader, BANDS.to_vec());
        // Control: a colour changed is seen.
        let mut changed = BANDS.to_vec();
        changed[3][1] += 0.01;
        assert_ne!(shader, changed);
    }

    fn unit(seed: u64, n: u64) -> f64 {
        let mut z = seed.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A chunk of random cells (half full, three materials), material + 1 per cell.
    fn random_cells(seed: u64, fill: f64) -> Vec<u8> {
        (0..32 * 32 * 32u64)
            .map(|i| if unit(seed, i) < fill { 1 + (unit(seed + 1, i) * 3.0) as u8 } else { 0 })
            .collect()
    }

    #[test]
    fn a_greedy_mesh_covers_the_exposed_faces() {
        let cells = random_cells(3, 0.5);
        let east = random_cells(4, 0.7);
        let neighbours = [None, Some(&east[..]), None, None, None, None];
        let mesh = greedy_mesh(&cells, neighbours, 9);
        // The exposed faces, counted cell by cell: per face direction and material.
        let mut want = HashMap::default();
        let occupied = |c: [i32; 3]| -> bool {
            if c.iter().all(|v| (0..32).contains(v)) {
                cells[cell_index(c.map(|v| v as u32))] != 0
            } else if c[0] == 32 && (0..32).contains(&c[1]) && (0..32).contains(&c[2]) {
                east[cell_index([0, c[1] as u32, c[2] as u32])] != 0
            } else {
                false
            }
        };
        let mut buried = 0;
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let m = cells[cell_index([x as u32, y as u32, z as u32])];
                    if m == 0 {
                        continue;
                    }
                    for face in 0..6usize {
                        let mut c = [x, y, z];
                        c[face / 2] += if face % 2 == 1 { 1 } else { -1 };
                        if occupied(c) {
                            buried += 1;
                        } else {
                            *want.entry((face as u8, m - 1)).or_insert(0u32) += 1;
                        }
                    }
                }
            }
        }
        let mut got = HashMap::default();
        for quad in mesh.vertices.chunks(4) {
            let [a, _, c, _] = [quad[0], quad[1], quad[2], quad[3]];
            let face = a.attributes[0];
            let axis = usize::from(face / 2);
            let area: u32 =
                (0..3).filter(|&k| k != axis).map(|k| u32::from(c.cell[k].abs_diff(a.cell[k]))).product();
            assert!(quad.iter().all(|v| v.cell[3] == 9 && v.attributes == a.attributes));
            *got.entry((face, a.attributes[1])).or_insert(0u32) += area;
        }
        assert_eq!(got, want);
        // It merged: far fewer quads than faces.
        let faces: u32 = want.values().sum();
        assert!((mesh.vertices.len() / 4) < faces as usize);
        assert_eq!(mesh.indices.len(), mesh.vertices.len() / 4 * 6);
        // Control: counting the buried faces too would not match.
        assert!(buried > 0);
        let mut with_buried = want.clone();
        *with_buried.get_mut(&(1, 0)).unwrap() += 1;
        assert_ne!(got, with_buried);
        // A full chunk with full neighbours has no faces; alone it has its six sides, one quad each.
        let full = vec![1u8; 32 * 32 * 32];
        assert!(greedy_mesh(&full, [Some(&full[..]); 6], 0).indices.is_empty());
        assert_eq!(greedy_mesh(&full, [None; 6], 0).vertices.len(), 6 * 4);
    }

    /// A chunk with a floor of material 1 (z < 3) and, on it, a row of eight cells of material 2
    /// (z = 3, y = 5, x = 4..12) with the given scales. Returns materials, scales, `emits`.
    fn glow_row(row: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<bool>) {
        let at = |x: usize, y: usize, z: usize| x + 32 * (y + 32 * z);
        let mut materials = vec![0u8; CHUNK_CELLS];
        let mut scales = vec![0u8; CHUNK_CELLS];
        for z in 0..3 {
            for y in 0..32 {
                for x in 0..32 {
                    materials[at(x, y, z)] = 1;
                }
            }
        }
        for (k, &s) in row.iter().enumerate() {
            materials[at(4 + k, 5, 3)] = 2;
            scales[at(4 + k, 5, 3)] = s;
        }
        (materials, scales, vec![false, false, true])
    }

    /// Each quad's scale, over every cell of its face: the scale a cell was given.
    fn quad_scales_match(mesh: &Mesh, scales: &[u8]) -> bool {
        mesh.vertices.chunks(4).filter(|q| q[0].attributes[1] == 1).all(|q| {
            let axis = usize::from(q[0].attributes[0] / 2);
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let (a, c) = (q[0], q[2]);
            let sign = q[0].attributes[0] % 2;
            (a.cell[u]..c.cell[u]).all(|i| {
                (a.cell[w]..c.cell[w]).all(|j| {
                    let mut p = [0usize; 3];
                    p[axis] = usize::from(a.cell[axis]) - usize::from(sign == 1);
                    p[u] = usize::from(i);
                    p[w] = usize::from(j);
                    scales[p[0] + 32 * (p[1] + 32 * p[2])] == a.attributes[2]
                })
            })
        })
    }

    #[test]
    fn glow_never_reaches_the_data_look_s_inputs() {
        // TASK-S21-07's CPU half of "the data look renders the same bytes with glow materials
        // present as without". Criteria (written first): (1) the colour palette uploaded for a
        // frame is the same bytes whether the world's materials glow or not; (2) the world's
        // shader source never names the glow buffer (it is bound to no shader: the data look
        // cannot read it) ; (3) the glow palette is its own buffer, zero past the materials and
        // all zero for a world with none. Controls: the glow palette of the glowing world is not
        // zero (so (1) is not vacuous), and a source that did name `glow` would fail (2).
        use cav_sim::world::{BaseSpec, LodSpec, StreamSpec, WorldReadSpec, WorldSpec};
        let mut spec = WorldSpec {
            pitch: 0.25,
            supersample: 2,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![cav_sim::MaterialSpec::plain("stone", 2600.0, "#7c7c7c")],
            pieces: Vec::new(),
            stream: StreamSpec::default(),
            read: WorldReadSpec::default(),
            lod: LodSpec::default(),
            base: BaseSpec::Patch,
            recipe: None,
        };
        let plain = cav_sim::world::World::new(&spec);
        spec.materials[0].glow = Some(cav_sim::GlowSpec {
            colour: "#ff6a20".into(),
            radiance: 40.0,
            mode: cav_sim::GlowMode::Surface,
        });
        let lit = cav_sim::world::World::new(&spec);
        assert_eq!(colour_palette(&plain.colours), colour_palette(&lit.colours));
        let shader = include_str!("world_render.wgsl");
        assert!(!shader.to_lowercase().contains("glow"));
        assert!("a glow palette".contains("glow"), "control: the check sees the word");
        assert_eq!(glow_palette(&plain.glow), [[0f32; 4]; 256]);
        let rows = glow_palette(&lit.glow);
        assert!(rows[0][..3].iter().any(|v| *v > 1.0) && rows[0][3] == 1.0);
        assert!(rows[1..].iter().all(|r| *r == [0.0; 4]));
    }

    #[test]
    fn a_glow_scale_splits_the_merge_and_rides_the_vertex() {
        // TASK-S21-07: quads merge only on equal material and scale, and carry the scale.
        // Criteria (written first): (1) a row of eight emitter cells of one scale is one top quad
        // as before, with that scale; (2) a row of 3 + 5 cells of two scales is two top quads and
        // every quad's scale equals the scale of each cell it covers; (3) with no scale anywhere
        // the mesh is the unscaled mesher's, byte for byte, and its attributes[2] are 0; (4)
        // control: the unscaled mesher merges the two-scale row into one top quad, so (2)
        // fails when the scale is not part of the key.
        let top = |mesh: &Mesh| {
            mesh.vertices.chunks(4).filter(|q| q[0].attributes[1] == 1 && q[0].attributes[0] == 5).count()
        };
        let none = std::array::from_fn(|_| None);
        let mut out = Mesh::default();
        let (m, s, e) = glow_row(&[200; 8]);
        greedy_mesh_scaled_into(&m, &s, &e, none, 7, &mut out);
        assert_eq!(top(&out), 1);
        assert!(out.vertices.iter().filter(|v| v.attributes[1] == 1).all(|v| v.attributes[2] == 200));
        assert!(quad_scales_match(&out, &s));

        let (m, s, e) = glow_row(&[40, 40, 40, 90, 90, 90, 90, 90]);
        greedy_mesh_scaled_into(&m, &s, &e, none, 7, &mut out);
        assert_eq!(top(&out), 2, "two scales, two top quads");
        assert!(quad_scales_match(&out, &s));
        assert_eq!(top(&greedy_mesh(&m, none, 7)), 1, "control: unscaled merges across the scales");

        // No emitting cell (all scales 0, or the material does not emit): the plain mesh.
        let plain = greedy_mesh(&m, none, 7);
        greedy_mesh_scaled_into(&m, &vec![0; CHUNK_CELLS], &e, none, 7, &mut out);
        assert_eq!(out, plain);
        greedy_mesh_scaled_into(&m, &s, &[false; 3], none, 7, &mut out);
        assert_eq!(out, plain);
        assert!(plain.vertices.iter().all(|v| v.attributes[2] == 0 && v.attributes[3] == 0));
    }

    #[test]
    fn more_glow_keys_than_ids_are_quantised_within_a_bound() {
        // A chunk of 255 emitter scales on one material plus the floor is 256 keys: one over, so
        // one low bit is dropped (the quantisation of greedy_mesh_scaled_into). Criteria: the
        // scales come back within 1 of those given, and none exceeds 255. Control: with 254
        // scales (255 keys) nothing is dropped and the scales come back exactly.
        let at = |x: usize, y: usize, z: usize| x + 32 * (y + 32 * z);
        let build = |n: usize| {
            let mut materials = vec![0u8; CHUNK_CELLS];
            let mut scales = vec![0u8; CHUNK_CELLS];
            for z in 0..3 {
                for y in 0..32 {
                    for x in 0..32 {
                        materials[at(x, y, z)] = 1;
                    }
                }
            }
            for k in 0..n {
                materials[at(k % 32, 8 + k / 32, 5)] = 2;
                scales[at(k % 32, 8 + k / 32, 5)] = (k + 1) as u8;
            }
            (materials, scales)
        };
        let none = std::array::from_fn(|_| None);
        let worst = |n: usize| {
            let (m, s) = build(n);
            let mut out = Mesh::default();
            greedy_mesh_scaled_into(&m, &s, &[false, false, true], none, 0, &mut out);
            let mut worst = 0u8;
            for q in out.vertices.chunks(4).filter(|q| q[0].attributes[1] == 1 && q[0].attributes[0] == 5) {
                for i in q[0].cell[0]..q[2].cell[0] {
                    for j in q[0].cell[1]..q[2].cell[1] {
                        let want = s[at(usize::from(i), usize::from(j), 5)];
                        worst = worst.max(want.abs_diff(q[0].attributes[2]));
                    }
                }
            }
            worst
        };
        assert_eq!(worst(253), 0, "control: 253 scales + the floor is 254 keys and exact");
        assert!((1..=1).contains(&worst(255)), "255 scales + the floor is 256 keys: one bit dropped");
    }

    #[test]
    fn a_packed_quad_carries_its_glow_scale_and_a_world_without_glow_packs_as_before() {
        // The scale takes the free top byte of word 1: a quad with scale 0 packs word 1 as
        // material | slot << 8 (as before TASK-S21-07), a scaled quad round-trips, and the slot
        // is not disturbed. Control: a scale put in word 1 changes it.
        let (m, s, e) = glow_row(&[40, 40, 40, 90, 90, 90, 90, 90]);
        let none = std::array::from_fn(|_| None);
        let mut scaled = Mesh::default();
        greedy_mesh_scaled_into(&m, &s, &e, none, 0xBEEF, &mut scaled);
        let plain = greedy_mesh(&m, none, 0xBEEF);
        for q in pack_quads(&plain, 0xBEEF) {
            assert_eq!(q[1] >> 24, 0, "no glow, nothing above the slot");
        }
        let packed = pack_quads(&scaled, 0xBEEF);
        assert!(packed.iter().any(|q| q[1] >> 24 == 40) && packed.iter().any(|q| q[1] >> 24 == 90));
        for (q, v) in packed.iter().zip(scaled.vertices.chunks(4)) {
            assert_eq!(unpack_quad(*q).as_slice(), v);
            assert_eq!((q[1] >> 8) & 0xFFFF, 0xBEEF);
        }
        let q = packed[0];
        assert_ne!(unpack_quad([q[0], q[1] ^ (1 << 24)]), unpack_quad(q));
    }

    #[test]
    fn quads_pack_the_mesh_s_corners() {
        // E7's format (TASK-S25-11): every quad of meshes at several fills, a ground and a full
        // chunk alone (32-cell quads), packed and unpacked, is the mesh's four vertices, the slot
        // put in; and the index pattern `vs_quad` draws is the mesh's. Control: one bit of a
        // packed quad changed is a different quad.
        let ground: Vec<u8> = (0..32 * 32 * 32usize)
            .map(|i| {
                let [x, y, z] = [i % 32, (i / 32) % 32, i / 1024];
                u8::from(z < 10 + (x / 5 + y / 7) % 4) * (1 + u8::from(x > 20))
            })
            .collect();
        let mut meshes = vec![
            greedy_mesh(&ground, std::array::from_fn(|_| None), 0),
            greedy_mesh(&[3; 32 * 32 * 32], std::array::from_fn(|_| None), 0),
        ];
        for (seed, fill) in [(4, 0.1), (5, 0.6)] {
            meshes.push(greedy_mesh(&random_cells(seed, fill), std::array::from_fn(|_| None), 0));
        }
        let slot = 8191;
        let mut quads = 0;
        for mesh in &meshes {
            let packed = pack_quads(mesh, slot);
            assert_eq!(packed.len() * 4, mesh.vertices.len());
            for (k, q) in packed.iter().enumerate() {
                let mut want: [ChunkVertex; 4] = mesh.vertices[4 * k..4 * k + 4].try_into().unwrap();
                for v in &mut want {
                    v.cell[3] = slot as u16;
                }
                assert_eq!(unpack_quad(*q), want, "quad {k}");
                let first = (4 * k) as u32;
                assert_eq!(
                    mesh.indices[6 * k..6 * k + 6],
                    [first, first + 1, first + 2, first, first + 2, first + 3]
                );
            }
            quads += packed.len();
        }
        assert!(quads > 2000 && meshes[1].vertices.len() == 24, "{quads}");
        let q = pack_quads(&meshes[0], slot)[7];
        for bit in 0..29 {
            assert_ne!(unpack_quad([q[0] ^ (1 << bit), q[1]]), unpack_quad(q), "bit {bit}");
        }
    }

    #[test]
    fn the_quad_arena_gives_blocks_that_do_not_overlap() {
        // TASK-S25-11: blocks of a power of two, none overlapping another held, none past the
        // capacity; a block given back is given again for its size class. Control: past the
        // capacity, none is given.
        let mut arena = QuadArena::default();
        let mut held: Vec<(u32, u32, (u32, u8))> = Vec::new();
        for (i, n) in [1u32, 3, 4, 5, 70, 1000, 2, 9, 64, 65].iter().enumerate() {
            let block = arena.take(*n, 4096).expect("room");
            assert!((1u32 << block.1) >= *n, "{i}");
            held.push((block.0, 1 << block.1, block));
        }
        for (a, x) in held.iter().enumerate() {
            assert!(x.0 + x.1 <= 4096);
            for y in &held[a + 1..] {
                assert!(x.0 + x.1 <= y.0 || y.0 + y.1 <= x.0, "{x:?} overlaps {y:?}");
            }
        }
        let given = held[5].2;
        arena.give(given);
        assert_eq!(arena.take(600, 4096), Some(given), "the block given back is given again");
        assert_eq!(arena.take(4096, 4096), None, "past the capacity");
        // Every block aligned to its size (a buddy's address is the block's with one bit flipped).
        assert!(held.iter().all(|(at, size, _)| at % size == 0));
        // The S25 interim review's M2: after many small blocks come and go, the whole buffer is
        // one block again (merged, the top come down), so a mesh the size of all of it fits.
        let mut small = QuadArena::default();
        let blocks: Vec<(u32, u8)> = (0..).map_while(|k| small.take(1 + k % 7, 1024)).collect();
        assert!(blocks.len() > 150 && small.take(1024, 1024).is_none(), "full of small blocks");
        for b in blocks.iter().step_by(2).chain(blocks.iter().skip(1).step_by(2)) {
            small.give(*b);
        }
        assert_eq!(small.top, 0, "everything given back: nothing held");
        assert_eq!(small.take(1024, 1024), Some((0, 10)), "the whole buffer in one block");
        // A block given back and merged is taken back exactly.
        let mut exact = QuadArena::default();
        let a = exact.take(4, 64).unwrap();
        let b = exact.take(4, 64).unwrap();
        let _c = exact.take(8, 64).unwrap();
        exact.give(a);
        exact.give(b);
        assert!(exact.take_exact(b));
        assert_eq!(exact.take(4, 64), Some(a), "the rest of the merged block stays free");
    }

    #[test]
    fn the_bit_mesher_is_the_cell_mesher() {
        // The same rectangles in the same order (TASK-S4-27): random chunks at several fills, with
        // and without neighbours; a ground (a half-space with steps); full and empty.
        // A chunk's cells and its six neighbours'.
        type Case = (Vec<u8>, [Option<Vec<u8>>; 6]);
        let mut cases: Vec<Case> = Vec::new();
        for (seed, fill) in [(1, 0.05), (2, 0.5), (3, 0.95)] {
            let around =
                std::array::from_fn(|f| (f % 3 != 0).then(|| random_cells(seed * 10 + f as u64, fill)));
            cases.push((random_cells(seed, fill), around));
            cases.push((random_cells(seed + 100, fill), std::array::from_fn(|_| None)));
        }
        let ground: Vec<u8> = (0..32 * 32 * 32usize)
            .map(|i| {
                let [x, y, z] = [i % 32, (i / 32) % 32, i / 1024];
                u8::from(z < 10 + (x / 5 + y / 7) % 4) * (1 + u8::from(x > 20))
            })
            .collect();
        cases.push((ground.clone(), std::array::from_fn(|f| (f != 5).then(|| ground.clone()))));
        cases.push((vec![1; 32 * 32 * 32], std::array::from_fn(|_| Some(vec![1; 32 * 32 * 32]))));
        cases.push((vec![2; 32 * 32 * 32], std::array::from_fn(|_| None)));
        cases.push((vec![0; 32 * 32 * 32], std::array::from_fn(|_| None)));
        let mesh = |cells: &[u8], around: &[Option<Vec<u8>>; 6], by_cells: bool| {
            let around = around.each_ref().map(|n| n.as_deref());
            if by_cells { greedy_mesh_by_cells(cells, around, 7) } else { greedy_mesh(cells, around, 7) }
        };
        let mut quads = 0;
        for (i, (cells, around)) in cases.iter().enumerate() {
            let want = mesh(cells, around, true);
            assert_eq!(mesh(cells, around, false), want, "case {i}");
            quads += want.vertices.len() / 4;
        }
        assert!(quads > 10_000, "the cases have faces to merge: {quads}");
        // Control: a chunk one cell different meshes differently, so equal meshes are not a given.
        let (cells, around) = &cases[1];
        let mut changed = cells.clone();
        changed[cell_index([16, 16, 16])] = if changed[cell_index([16, 16, 16])] == 0 { 1 } else { 0 };
        assert_ne!(mesh(&changed, around, false), mesh(cells, around, true));
    }

    #[test]
    fn the_march_meets_the_first_occupied_cell() {
        // A brick with one cell set, and a ray at it from outside along x.
        let mut brick = Brick::empty(1, ChunkKey::new(0, 0, 0));
        brick.set([20, 5, 9]);
        let words = brick_words(&brick);
        let hit = march(&words, [0.0, 5.5, 9.5], [1.0, 1e-7, 1e-7], 0);
        assert!(hit.hit && hit.cell == [20, 5, 9] && hit.face == 0, "{hit:?}");
        assert!((hit.t - 20.0).abs() < 1e-3, "{}", hit.t);
        // From the other side, it comes in through +x.
        let back = march(&words, [31.9, 5.5, 9.5], [-1.0, 1e-7, 1e-7], 1);
        assert!(back.hit && back.face == 1 && (back.t - 10.9).abs() < 1e-3, "{back:?}");
        // A ray beside it misses, within its steps.
        let miss = march(&words, [0.0, 6.5, 9.5], [1.0, 0.013, 0.007], 0);
        assert!(!miss.hit && miss.steps <= MAX_MARCH_STEPS);
        // Every ray through a full brick stops at once; through a random one, at the first cell a
        // dense walk of the same line meets.
        let mut random = Brick::empty(1, ChunkKey::new(0, 0, 0));
        for i in 0..32 * 32 * 32u64 {
            if unit(11, i) < 0.02 {
                random.set([(i % 32) as u32, (i / 32 % 32) as u32, (i / 1024) as u32]);
            }
        }
        let words = brick_words(&random);
        let mut agree = 0;
        for r in 0..200u64 {
            let start = [0.0f32, (32.0 * unit(r, 1)) as f32, (32.0 * unit(r, 2)) as f32];
            let dir = [1.0f32, (unit(r, 3) - 0.5) as f32, (unit(r, 4) - 0.5) as f32];
            let hit = march(&words, start, dir, 0);
            assert!(hit.steps <= 230, "{} steps", hit.steps);
            // The dense walk: small steps along the line, the first occupied cell.
            let mut first = None;
            for k in 0..64_000 {
                let t = k as f32 * 0.0005;
                let p = [start[0] + dir[0] * t, start[1] + dir[1] * t, start[2] + dir[2] * t];
                if p.iter().any(|v| *v < 0.0 || *v >= 32.0) {
                    break;
                }
                let c = p.map(|v| v.floor() as u32);
                if random.get(c) {
                    first = Some(c.map(|v| v as i32));
                    break;
                }
            }
            assert_eq!(hit.hit, first.is_some(), "ray {r}");
            if let Some(c) = first {
                assert_eq!(hit.cell, c, "ray {r}");
                agree += 1;
            }
        }
        assert!(agree > 40, "{agree}");
    }

    #[test]
    fn the_far_field_work_a_frame_is_capped() {
        let view = ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        let camera = Camera::new(&view, 1.6);
        // A brick filling the view, and one under a pixel, by the estimate.
        let near = brick_pixels(10.0, 1.0, &camera, &view, 900);
        let tiny = brick_pixels(0.01, 1000.0, &camera, &view, 900);
        assert!(near > 900.0 * 900.0 && tiny < 1.0, "{near} {tiny}");
        // Many large bricks: only as many as the budget holds, nearest first; the sum within it.
        let budget = MAX_BRICK_OVERDRAW * 1440.0 * 900.0;
        let areas = vec![near; 1000];
        let keep = within_budget(&areas, budget);
        assert!(keep < 1000 && areas[..keep].iter().sum::<f64>() <= budget);
        assert!(areas[..=keep].iter().sum::<f64>() > budget, "one more would pass it");
        // Control: small bricks all fit.
        assert_eq!(within_budget(&vec![tiny; 1000], budget), 1000);
        assert_eq!(within_budget(&[budget * 2.0, 1.0], budget), 0);
    }

    #[test]
    fn bricks_behind_the_camera_never_take_the_budget() {
        // The review's I6: a row of bricks behind the eye (the nearest of all) and a row in
        // front; the budget holds the front row and no more.
        let mut view = ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        view.distance = 30.0;
        let camera = Camera::new(&view, 1.6);
        let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|v| v as f32));
        let eye = camera.eye;
        let toward = (-eye).normalised();
        let side = 4.0;
        let mut candidates = Vec::new();
        for k in 0..20 {
            // Behind: from 8 m to 27 m behind the eye; in front: from 10 m to 29 m ahead of it.
            for (ahead, from) in [(false, -8.0), (true, 10.0)] {
                let centre = eye + toward * (from + if ahead { 1.0 } else { -1.0 } * f64::from(k));
                let lo = centre - cav_core::Vec3::new(0.5 * side, 0.5 * side, 0.5 * side);
                let distance = (centre - eye).length();
                candidates.push(BrickCandidate {
                    distance,
                    pixels: brick_pixels(side, distance, &camera, &view, 900),
                    visible: visible(&planes, [lo.x as f32, lo.y as f32, lo.z as f32], side as f32),
                });
            }
        }
        let front: Vec<usize> = (0..candidates.len()).filter(|&i| i % 2 == 1).collect();
        assert!(front.iter().all(|&i| candidates[i].visible), "the front row is seen");
        assert!((0..candidates.len()).step_by(2).all(|i| !candidates[i].visible), "the back row is not");
        let budget: f64 = front.iter().map(|&i| candidates[i].pixels).sum::<f64>() * 1.0001;
        let (chosen, left) = choose_bricks(&candidates, budget);
        assert_eq!(left, 0);
        let mut sorted = chosen.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, front, "every brick in front is marched, and none behind");
        assert!(chosen.windows(2).all(|w| candidates[w[0]].distance <= candidates[w[1]].distance));
        // Control: counted without the frustum (as the first version did), the bricks behind
        // take the budget and push out some in front.
        let blind: Vec<BrickCandidate> =
            candidates.iter().map(|c| BrickCandidate { visible: true, ..*c }).collect();
        let (chosen, left) = choose_bricks(&blind, budget);
        assert!(left > 0 && front.iter().any(|i| !chosen.contains(i)));
    }

    #[test]
    fn a_ray_along_an_axis_marches() {
        // The review's I9: rays with components exactly zero (an orthographic named view), from a
        // start on a sub-block's plane, meet the first occupied cell of their row.
        let mut brick = Brick::empty(1, ChunkKey::new(0, 0, 0));
        brick.set([20, 8, 16]);
        brick.set([8, 24, 3]);
        let words = brick_words(&brick);
        // Along +x at y = 8, z = 16 exactly: both on sub-block planes.
        let hit = march(&words, [0.0, 8.0, 16.0], [1.0, 0.0, 0.0], 0);
        assert!(hit.hit && hit.cell == [20, 8, 16] && (hit.t - 20.0).abs() < 1e-3, "{hit:?}");
        // Down −z through (8.5, 24.5): starts on the top face.
        let down = march(&words, [8.5, 24.5, 32.0], [0.0, 0.0, -1.0], 5);
        assert!(down.hit && down.cell == [8, 24, 3] && (down.t - 28.0).abs() < 1e-3, "{down:?}");
        // Along −y with x and z zero-component, missing everything.
        let miss = march(&words, [8.0, 32.0, 8.0], [0.0, -1.0, 0.0], 3);
        assert!(!miss.hit && miss.steps <= MAX_MARCH_STEPS, "{miss:?}");
        assert!(nonzero([0.0, -0.0, 1.0]).iter().all(|c| c.abs() >= MIN_DIR && c.is_finite()));
        assert_eq!(nonzero([0.5, -0.25, -1e-9]), [0.5, -0.25, -MIN_DIR]);
    }

    #[test]
    fn culling_keeps_what_the_camera_sees() {
        let mut view = ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        view.distance = 30.0;
        let camera = Camera::new(&view, 1.5);
        let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|v| v as f32));
        // A box at the target is seen; one far behind the camera is not.
        assert!(visible(&planes, [-1.0, -1.0, -1.0], 2.0));
        let behind = camera.eye * 3.0;
        assert!(!visible(&planes, [behind.x as f32, behind.y as f32, behind.z as f32], 1.0));
        // Every box whose centre projects inside the picture is kept (conservative).
        for i in 0..2000u64 {
            let c = cav_core::Vec3::new(
                80.0 * (unit(i, 0) - 0.5),
                80.0 * (unit(i, 1) - 0.5),
                40.0 * (unit(i, 2) - 0.5),
            );
            let clip = camera.view_proj.transform(c);
            let inside = clip[3] > 0.0
                && (0..2).all(|k| (clip[k] / clip[3]).abs() < 0.99)
                && (0.0..1.0).contains(&(clip[2] / clip[3]));
            if inside {
                let lo = [c.x as f32 - 0.5, c.y as f32 - 0.5, c.z as f32 - 0.5];
                assert!(visible(&planes, lo, 1.0), "box at {c:?}");
            }
        }
    }

    #[test]
    fn wl_r1_frustum_planes_guard_infinite_far_and_cull_accurately() {
        // WL-R1 (`docs/research/world-lod-and-town.md` §4.1 item 3, §6):
        // Under Infinite Reversed-Z, row `r2` of `view_proj` is `[0, 0, 0, near]` (spatial normal
        // length `0`). `frustum_planes` must emit finite `f64` and `f32` planes (`[0, 0, 0, 1]` on
        // the infinite far plane), cull boxes behind `near` and outside the side/top/bottom
        // planes, and retain boxes out to `10,000 km` (`1.0e7 m`).
        // Control: unguarded `.max(1e-300)` normalisation yields `near * 1e300`, overflowing `f32`
        // to `f32::INFINITY`.
        for projection in [cav_sim::Projection::Perspective, cav_sim::Projection::Orthographic] {
            let mut view = ViewSpec::framing(
                &cav_sim::SceneSpec::room(),
                cav_sim::NamedView::Iso,
                projection,
                cav_sim::DrawStyle::Shaded,
            );
            view.distance = 25.0;
            let camera = Camera::new(&view, 16.0 / 9.0);
            let planes_f64 = frustum_planes(&camera.view_proj);
            let planes = planes_f64.map(|p| p.map(|v| v as f32));
            assert!(
                planes.iter().flatten().all(|v| v.is_finite()),
                "{projection:?}: non-finite f32 frustum plane in {planes:?}"
            );

            let box_at = |along_m: f64, right_m: f64, up_m: f64, side: f64| -> ([f32; 3], f32) {
                let centre =
                    camera.eye + camera.forward * along_m + camera.right * right_m + camera.up * up_m;
                let half = 0.5 * side;
                (
                    [
                        centre.x as f32 - half as f32,
                        centre.y as f32 - half as f32,
                        centre.z as f32 - half as f32,
                    ],
                    side as f32,
                )
            };

            match projection {
                cav_sim::Projection::Perspective => {
                    assert_eq!(planes[4], [0.0, 0.0, 0.0, 1.0], "infinite far plane");
                    // Strictly behind near plane (`camera.near = 0.25 m`) -> culled.
                    let (lo_behind_eye, s) = box_at(-5.0, 0.0, 0.0, 1.0);
                    assert!(!visible(&planes, lo_behind_eye, s));
                    let (lo_before_near, s) = box_at(0.10, 0.0, 0.0, 0.05);
                    assert!(!visible(&planes, lo_before_near, s));
                    // Ahead of near plane all the way to planetary horizon (`10,000 km`) -> kept!
                    for d in [0.5, 25.0, 5_000.0, 100_000.0, 10_000_000.0] {
                        let (lo_on_axis, s) = box_at(d, 0.0, 0.0, (d * 1e-3).max(0.2));
                        assert!(visible(&planes, lo_on_axis, s), "falsely culled at d={d} m");
                    }
                    // Far outside side / top planes -> culled.
                    let (lo_side, s) = box_at(20.0, 80.0, 0.0, 1.0);
                    assert!(!visible(&planes, lo_side, s));
                    let (lo_top, s) = box_at(20.0, 0.0, -80.0, 1.0);
                    assert!(!visible(&planes, lo_top, s));
                }
                cav_sim::Projection::Orthographic => {
                    let (lo_target, s) = box_at(25.0, 0.0, 0.0, 1.0);
                    assert!(visible(&planes, lo_target, s));
                    let (lo_past_far, s) = box_at(camera.far + 50.0, 0.0, 0.0, 1.0);
                    assert!(!visible(&planes, lo_past_far, s), "ortho box past +far must be culled");
                    let (lo_before_near, s) = box_at(-camera.far - 50.0, 0.0, 0.0, 1.0);
                    assert!(!visible(&planes, lo_before_near, s), "ortho box behind -far must be culled");
                }
            }
        }

        // Control: pre-S25-47 `.max(1e-300)` normalisation on Infinite Reversed-Z `r2` overflows `f32`.
        let persp = Camera::new(&ViewSpec::home(&cav_sim::SceneSpec::room()), 1.5);
        let r2 = [
            persp.view_proj.m[0][2],
            persp.view_proj.m[1][2],
            persp.view_proj.m[2][2],
            persp.view_proj.m[3][2],
        ];
        let unguarded_len = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt().max(1e-300);
        let unguarded_f32 = r2.map(|v| (v / unguarded_len) as f32);
        assert!(unguarded_f32[3].is_infinite(), "control expected f32::INFINITY, got {unguarded_f32:?}");
    }

    #[test]
    fn transpose32_is_involutory_and_transposes_every_bit() {
        for seed in 0..16u64 {
            let m: [u32; 32] =
                std::array::from_fn(|r| ((unit(seed, r as u64) * f64::from(u32::MAX)) as u32) ^ (r as u32));
            let t = transpose32(m);
            for (r, &mr) in m.iter().enumerate() {
                for (c, &tc) in t.iter().enumerate() {
                    assert_eq!((tc >> r) & 1, (mr >> c) & 1, "seed {seed}, ({r}, {c})");
                }
            }
            assert_eq!(transpose32(t), m);
        }
        // Control: flipping one input bit flips the transposed bit.
        let mut m = [0u32; 32];
        m[7] = 1 << 23;
        let t = transpose32(m);
        assert_eq!(t[23], 1 << 7);
        assert_ne!(t, m);

        // SWAR non-zero byte packing and uniform-material detection across boundary byte values.
        for &val in &[0u8, 1, 2, 0x7F, 0x80, 0xFE, 0xFF] {
            for mask8 in 0..=255u32 {
                let mut bytes = [0u8; 8];
                for (i, b) in bytes.iter_mut().enumerate() {
                    if (mask8 >> i) & 1 != 0 {
                        *b = val;
                    }
                }
                let w = u64::from_le_bytes(bytes);
                let want = if val == 0 { 0 } else { mask8 };
                let mut uniform = 0u16;
                assert_eq!(pack_u64_nz(w), want);
                assert_eq!(pack_u64_nz_uniform(w, &mut uniform), want);
                assert_eq!(uniform, if want == 0 { 0 } else { u16::from(val) });
            }
        }
        let mixed = u64::from_le_bytes([0, 3, 0, 3, 0, 4, 0, 0]);
        let mut uniform = 0u16;
        assert_eq!(pack_u64_nz_uniform(mixed, &mut uniform), 0b0010_1010);
        assert_eq!(uniform, u16::MAX);
    }

    #[test]
    fn wl_m1_bitwise_greedy_mesh_matches_by_cells_on_town_and_catches_height_clear_fault() {
        // WL-M1 (`docs/research/world-lod-and-town.md` §2.3, §6):
        // 1. Exact bit-for-bit vertex, index and `pack_quads` identity against `greedy_mesh_by_cells`
        //    across `town`'s L0 terrain/road/building chunks (both `greedy_mesh` and
        //    `greedy_mesh_chunk`), guaranteeing 0 differing colour or depth pixels across all views.
        // 2. Deterministic inner-loop work reduction >= 20× (`scalar_ops / bitwise_ops`).
        // 3. Control arm: omitting `rows[b + height] &= !w_mask` (`CLEAR_HEIGHT = false`) emits
        //    duplicate overlapping quads whose summed quad area exceeds the exposed face count.
        let spec = cav_sim::dev::town();
        let world = cav_sim::world::World::new(spec.world.as_ref().expect("town world"));
        // Sample a 6×6×2 block of L0 chunks covering terrain, road and building 3.
        let mut chunk_map: HashMap<ChunkKey, ChunkCells> = HashMap::default();
        for kz in -1..=1 {
            for ky in -18..=-12 {
                for kx in 9..=16 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Some(c) = world.chunk(key).expect("voxelise") {
                        chunk_map.insert(key, ChunkCells { key, leaves: c.tree.leaves, palette: c.palette });
                    }
                }
            }
        }
        assert!(chunk_map.len() >= 20, "sampled {} non-empty town chunks", chunk_map.len());

        let mut total_scalar_ops = 0u64;
        let mut total_bitwise_ops = 0u64;
        let mut total_quads = 0usize;
        let mut control_extra_quads = 0usize;
        let mut control_overlaps = 0usize;

        let keys: Vec<ChunkKey> = chunk_map.keys().copied().collect();
        for (idx, &key) in keys.iter().enumerate() {
            let cells = &chunk_map[&key];
            let nb_cells: [Option<&ChunkCells>; 6] = std::array::from_fn(|face| {
                let d = AROUND[face];
                chunk_map.get(&ChunkKey::new(
                    key.x + i64::from(d[0]),
                    key.y + i64::from(d[1]),
                    key.z + i64::from(d[2]),
                ))
            });
            let nb_layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                nb_cells[face].map(|c| c.materials_layer(face / 2, facing_layer(face)))
            });
            let nb_slices = nb_layers.each_ref().map(Option::as_deref);
            let mats = cells.materials();
            let slot = (idx % 1024) as u16;

            let (want, s_ops) = greedy_mesh_by_cells_counted(&mats, nb_slices, slot);
            let (got_slice, b_ops) = greedy_mesh_bitwise_counted::<true>(&mats, nb_slices, slot);
            let got_chunk = greedy_mesh_chunk(cells, nb_cells, slot);

            assert_eq!(got_slice, want, "slice mesher mismatch at {key:?}");
            assert_eq!(got_chunk, want, "chunk mesher mismatch at {key:?}");
            assert_eq!(pack_quads(&got_chunk, u32::from(slot)), pack_quads(&want, u32::from(slot)));

            total_scalar_ops += s_ops;
            total_bitwise_ops += b_ops;
            total_quads += want.vertices.len() / 4;

            // Control arm (`CLEAR_HEIGHT = false`): check duplicate quad count & unit-face overlap.
            let (broken, _) = greedy_mesh_bitwise_counted::<false>(&mats, nb_slices, slot);
            if broken.vertices.len() > want.vertices.len() {
                control_extra_quads += (broken.vertices.len() - want.vertices.len()) / 4;
            }
            let quad_area = |mesh: &Mesh| -> u32 {
                mesh.vertices
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|q| {
                        let axis = usize::from(q[0].attributes[0] / 2);
                        (0..3)
                            .filter(|&k| k != axis)
                            .map(|k| u32::from(q[2].cell[k].abs_diff(q[0].cell[k])))
                            .product::<u32>()
                    })
                    .sum()
            };
            if quad_area(&broken) > quad_area(&want) {
                control_overlaps += (quad_area(&broken) - quad_area(&want)) as usize;
            }
        }

        let op_ratio = total_scalar_ops as f64 / total_bitwise_ops.max(1) as f64;
        eprintln!(
            "WL-M1 ({} town L0 chunks, {total_quads} quads): scalar_ops={total_scalar_ops}, \
             bitwise_ops={total_bitwise_ops}, op_ratio={op_ratio:.1}x; control extra_quads={control_extra_quads}, \
             overdrawn_unit_faces={control_overlaps}",
            keys.len()
        );
        assert!(total_quads >= 50, "expected >= 50 quads, got {total_quads}");
        assert!(op_ratio >= 20.0, "expected >= 20x fewer inner ops, got {op_ratio:.2}x");
        assert!(
            control_extra_quads > 0 && control_overlaps > 0,
            "WL-M1 control failed to emit duplicate overlapping quads"
        );
    }

    /// Pre-`TASK-S25-46` heap-allocating hybrid mesher (`world.rs` at `origin/main` `00a3dd6e`),
    /// kept in tests to measure `WL-M1`'s release wall-clock speedup on `town` L0 chunks.
    fn legacy_heap_greedy_mesh(materials: &[u8], neighbours: [Option<&[u8]>; 6], slot: u16) -> Mesh {
        let n = CHUNK_SIDE as i32;
        let nu = CHUNK_SIDE as usize;
        const P: i32 = CHUNK_SIDE as i32 + 2;
        const PU: usize = P as usize;
        let mut padded = vec![0u8; PU * PU * PU];
        let pad = |c: [i32; 3]| ((c[0] + 1) + P * ((c[1] + 1) + P * (c[2] + 1))) as usize;
        for z in 0..n {
            for y in 0..n {
                let row = cell_index([0, y as u32, z as u32]);
                let at = pad([0, y, z]);
                padded[at..at + nu].copy_from_slice(&materials[row..row + nu]);
            }
        }
        for (face, cells) in neighbours.iter().enumerate() {
            let Some(cells) = cells else { continue };
            let axis = face / 2;
            let (inside, outside) = if face % 2 == 1 { (0, n) } else { (n - 1, -1) };
            for b in 0..n {
                for a in 0..n {
                    let (mut from, mut to) = ([0; 3], [0; 3]);
                    from[axis] = inside;
                    to[axis] = outside;
                    from[(axis + 1) % 3] = a;
                    to[(axis + 1) % 3] = a;
                    from[(axis + 2) % 3] = b;
                    to[(axis + 2) % 3] = b;
                    padded[pad(to)] = cells[cell_index(from.map(|v| v as u32))];
                }
            }
        }
        let mut occupied = vec![0u64; PU * PU];
        for (at, bits) in occupied.iter_mut().enumerate() {
            let cells = &padded[at * PU..at * PU + PU];
            *bits = cells.iter().enumerate().fold(0u64, |acc, (x, &m)| acc | (u64::from(m != 0) << x));
        }
        let row = |y: usize, z: usize| occupied[y + PU * z];
        const INSIDE: u64 = 0xFFFF_FFFF << 1;
        let mut mesh = Mesh::default();
        let mut mask = vec![0u8; nu * nu];
        let mut exposed = vec![0u64; PU * PU];
        for face in 0..6usize {
            let axis = face / 2;
            let positive = face % 2 == 1;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut any = 0u64;
            for z in 1..=nu {
                for y in 1..=nu {
                    let here = row(y, z);
                    let beyond = match (axis, positive) {
                        (0, true) => here >> 1,
                        (0, false) => here << 1,
                        (1, true) => row(y + 1, z),
                        (1, false) => row(y - 1, z),
                        (_, true) => row(y, z + 1),
                        (_, false) => row(y, z - 1),
                    };
                    let bits = here & !beyond & INSIDE;
                    exposed[y + PU * z] = bits;
                    any |= bits;
                }
            }
            if any == 0 {
                continue;
            }
            let bit = |x: usize, y: usize, z: usize| (exposed[(y + 1) + PU * (z + 1)] >> (x + 1)) & 1 == 1;
            let material = |x: usize, y: usize, z: usize| padded[(x + 1) + PU * ((y + 1) + PU * (z + 1))];
            for slice in 0..nu {
                let mut rows = [false; CHUNK_SIDE as usize];
                match axis {
                    0 => {
                        if (any >> (slice + 1)) & 1 == 0 {
                            continue;
                        }
                        for b in 0..nu {
                            for a in 0..nu {
                                if bit(slice, a, b) {
                                    mask[a + nu * b] = material(slice, a, b);
                                    rows[b] = true;
                                }
                            }
                        }
                    }
                    1 => {
                        for a in 0..nu {
                            let mut bits = exposed[(slice + 1) + PU * (a + 1)] >> 1;
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                mask[a + nu * b] = material(b, slice, a);
                                rows[b] = true;
                            }
                        }
                    }
                    _ => {
                        for (b, filled) in rows.iter_mut().enumerate() {
                            let mut bits = exposed[(b + 1) + PU * (slice + 1)] >> 1;
                            *filled = bits != 0;
                            while bits != 0 {
                                let a = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                mask[a + nu * b] = material(a, b, slice);
                            }
                        }
                    }
                }
                if !rows.contains(&true) {
                    continue;
                }
                let slice = slice as i32;
                for b in 0..n {
                    if !rows[b as usize] {
                        continue;
                    }
                    let mut a = 0;
                    while a < n {
                        let m = mask[(a + n * b) as usize];
                        if m == 0 {
                            a += 1;
                            continue;
                        }
                        let mut width = 1;
                        while a + width < n && mask[(a + width + n * b) as usize] == m {
                            width += 1;
                        }
                        let mut height = 1;
                        'grow: while b + height < n {
                            for k in 0..width {
                                if mask[(a + k + n * (b + height)) as usize] != m {
                                    break 'grow;
                                }
                            }
                            height += 1;
                        }
                        for h in 0..height {
                            for k in 0..width {
                                mask[(a + k + n * (b + h)) as usize] = 0;
                            }
                        }
                        emit_quad(
                            &mut mesh,
                            face,
                            axis,
                            u,
                            v,
                            (slice + i32::from(positive)) as u16,
                            a as u16,
                            b as u16,
                            width as u16,
                            height as u16,
                            m - 1,
                            slot,
                        );
                        a += width;
                    }
                }
            }
        }
        mesh
    }

    #[test]
    #[ignore = "release throughput measurement for WL-M1"]
    fn measure_wl_m1_town_meshing_throughput() {
        let spec = cav_sim::dev::town();
        let world = cav_sim::world::World::new(spec.world.as_ref().expect("town world"));
        // Sample a 3D column block of 128 non-empty `town` L0 chunks spanning subterranean
        // ground (`kz = -1`), terrain + roads (`kz = 0`) and buildings (`kz = 1..=3`), fitting
        // within L3 cache so the measurement reflects CPU meshing throughput rather than DRAM bus.
        let mut chunk_map: HashMap<ChunkKey, ChunkCells> = HashMap::default();
        for ky in -18..=18 {
            for kx in -18..=18 {
                for kz in -1..=3 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Some(c) = world.chunk(key).expect("voxelise") {
                        chunk_map.insert(key, ChunkCells { key, leaves: c.tree.leaves, palette: c.palette });
                    }
                    if chunk_map.len() >= 128 {
                        break;
                    }
                }
                if chunk_map.len() >= 128 {
                    break;
                }
            }
            if chunk_map.len() >= 128 {
                break;
            }
        }
        type ExpandedChunk = (Vec<u8>, [Option<Vec<u8>>; 6]);
        let keys: Vec<ChunkKey> = chunk_map.keys().copied().collect();
        let expanded: Vec<ExpandedChunk> = keys
            .iter()
            .map(|&key| {
                let c = &chunk_map[&key];
                let layers = std::array::from_fn(|face| {
                    let d = AROUND[face];
                    chunk_map
                        .get(&ChunkKey::new(
                            key.x + i64::from(d[0]),
                            key.y + i64::from(d[1]),
                            key.z + i64::from(d[2]),
                        ))
                        .map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
                });
                (c.materials(), layers)
            })
            .collect();

        let mut out = Mesh { vertices: Vec::with_capacity(4096), indices: Vec::with_capacity(6144) };
        // Warm up
        for (mats, nbs) in &expanded {
            greedy_mesh_into(mats, nbs.each_ref().map(Option::as_deref), 0, &mut out);
        }

        // Alternate 7 rounds to cancel host load drift:
        // (a) legacy `cells.materials()` + `materials_layer` + `legacy_heap_greedy_mesh` (full WorldGpu path)
        // (b) new `greedy_mesh_chunk_into` (full WorldGpu path)
        // (c) legacy `legacy_heap_greedy_mesh` on pre-expanded slices
        // (d) new `greedy_mesh_into` on pre-expanded slices
        let mut t_legacy_full = Vec::new();
        let mut t_bitwise_chunk = Vec::new();
        let mut t_legacy_slice = Vec::new();
        let mut t_bitwise_slice = Vec::new();
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            let mut q0 = 0usize;
            for &key in &keys {
                let c = &chunk_map[&key];
                let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                    let d = AROUND[face];
                    chunk_map
                        .get(&ChunkKey::new(
                            key.x + i64::from(d[0]),
                            key.y + i64::from(d[1]),
                            key.z + i64::from(d[2]),
                        ))
                        .map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
                });
                let m = legacy_heap_greedy_mesh(&c.materials(), layers.each_ref().map(Option::as_deref), 0);
                q0 += m.vertices.len();
            }
            t_legacy_full.push(t0.elapsed().as_secs_f64());

            let t1 = std::time::Instant::now();
            let mut q1 = 0usize;
            for &key in &keys {
                let c = &chunk_map[&key];
                let nbs: [Option<&ChunkCells>; 6] = std::array::from_fn(|face| {
                    let d = AROUND[face];
                    chunk_map.get(&ChunkKey::new(
                        key.x + i64::from(d[0]),
                        key.y + i64::from(d[1]),
                        key.z + i64::from(d[2]),
                    ))
                });
                greedy_mesh_chunk_into(c, nbs, 0, &mut out);
                q1 += out.vertices.len();
            }
            t_bitwise_chunk.push(t1.elapsed().as_secs_f64());
            assert_eq!(q0, q1);

            let t2 = std::time::Instant::now();
            let mut q2 = 0usize;
            for (mats, nbs) in &expanded {
                let m = legacy_heap_greedy_mesh(mats, nbs.each_ref().map(Option::as_deref), 0);
                q2 += m.vertices.len();
            }
            t_legacy_slice.push(t2.elapsed().as_secs_f64());

            let t3 = std::time::Instant::now();
            let mut q3 = 0usize;
            for (mats, nbs) in &expanded {
                greedy_mesh_into(mats, nbs.each_ref().map(Option::as_deref), 0, &mut out);
                q3 += out.vertices.len();
            }
            t_bitwise_slice.push(t3.elapsed().as_secs_f64());
            assert_eq!(q2, q3);
        }
        t_legacy_full.sort_by(f64::total_cmp);
        t_bitwise_chunk.sort_by(f64::total_cmp);
        t_legacy_slice.sort_by(f64::total_cmp);
        t_bitwise_slice.sort_by(f64::total_cmp);
        let slice_gain = t_legacy_slice[3] / t_bitwise_slice[3];
        let full_gain = t_legacy_full[3] / t_bitwise_chunk[3];
        eprintln!(
            "WL-M1 release ({} town L0 chunks): slice {:.3} ms -> {:.3} ms ({slice_gain:.2}x); \
             full ChunkCells {:.3} ms -> {:.3} ms ({full_gain:.2}x)",
            keys.len(),
            t_legacy_slice[3] * 1e3,
            t_bitwise_slice[3] * 1e3,
            t_legacy_full[3] * 1e3,
            t_bitwise_chunk[3] * 1e3,
        );
        assert!(
            slice_gain >= 3.0 && full_gain >= 3.0,
            "expected >= 3.0x speedup on both slice ({slice_gain:.2}x) and ChunkCells ({full_gain:.2}x)"
        );
    }
}
