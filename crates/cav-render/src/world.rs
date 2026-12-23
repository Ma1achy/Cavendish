//! The world volume on the GPU (S4, `TASK-S25-48`, `TASK-S25-57`, `TASK-S25-59`): level-0 chunks
//! are greedy-meshed on the CPU into 8-byte [`QuadArena`] quads (`WL-M2`), while coarse LOD bricks
//! (`level >= 1`) are meshed on the CPU into smooth dual-contouring surfaces (`SurfaceArena`) with
//! CDLOD per-vertex geomorph (`LT-6`, `LT-8`). Every draw is frustum-culled on the GPU by
//! `world_cull.wgsl` and rasterised with hardware backface culling (`Face::Back`, counter-clockwise
//! outward winding), Reversed-Z hardware Early-Z (`0` occurrences of `@builtin(frag_depth)`),
//! no-op stencil state (`0` `set_stencil_reference` calls), and `0` `discard` tokens across all
//! world WGSL sources.
//!
//! **Kernels and their CPU twins.** The culling test is [`visible`] (`world_cull.wgsl`), held to
//! the GPU by `gpu_world_culling_matches_the_cpu`; the standalone ray-march reference kernel
//! [`march`] (`world_march.wgsl` + `world_common.wgsl`) is held to the GPU by
//! `gpu_brick_march_matches_the_cpu`; and `vs_surface`'s CDLOD geomorph evaluator is held to
//! [`cav_core::voxel::coarse::mesh::evaluate_packed_vertex`].
//!
//! **In a page.** Everything here is core WebGPU: storage buffers read in the vertex and fragment
//! stages (six read-only storage buffers in `@group(0)`, within WebGPU's eight-buffer default),
//! one `draw` over `QuadArena` and one `draw` over `SurfaceArena` (or one `draw_indexed_indirect`
//! per item under [`WorldGpu::per_chunk_draw`], with no multi-draw and no non-zero
//! `first_instance`).
//!
//! **Bounded** (`docs/slices/S4.md` §3.1, rows W7 to W9): at most [`MAX_CHUNK_SLOTS`] level-0
//! meshes and [`MAX_WORLD_VERTICES`] level-0 vertices on the GPU, [`MAX_BRICK_SLOTS`] coarse
//! bricks (`levels 1..11`), [`MAX_WORLD_QUADS`] quads in [`QuadArena`], [`MAX_SURFACE_VERTICES`]
//! vertices and [`MAX_SURFACE_INDICES`] indices in `SurfaceArena` (grown on demand from
//! [`INITIAL_SURFACE_VERTICES`] / [`INITIAL_SURFACE_INDICES`]), and [`MAX_MESHES_PER_DRAW`]
//! level-0 meshes made a frame in a window (all of them for a picture taken once), each held to a
//! [`GpuCaps`]. What does not fit is not drawn (the nearest are), and [`WorldGpu::notes`] says so.
//! At a mesh cap nothing more is meshed until what is wanted changes.
//!
//! **The handover** (`TASK-S25-60`, `TASK-S25-64`, `TASK-S25-59`). On the cut path
//! ([`WorldGpu::prepare_handover`]), what is drawn is a `2:1`-balanced octree partition maintained
//! by [`cav_sim::world::handover::Handover`]: a node refines atomically only when every non-empty
//! child is resident, meshed, and uploaded to [`QuadArena`] / `SurfaceArena` (and `2:1` balance
//! holds), and coarsens atomically only when its parent is ready and every non-empty child is
//! drawn. Across `2:1` steps, boundary vertices facing a coarser neighbour pin to `m = 1` (with
//! residual non-manifold stitch triangles), and `L1` boundaries facing `L0` greedy chunks emit
//! matter-clamped inward skirts (`LT-6`). No stand-in pipelines, seam-band passes, stencil masks,
//! or `discard` shaders exist (`LT-8`).

use std::collections::{HashMap as StdHashMap, VecDeque};
use std::hash::BuildHasherDefault;

/// The maps a frame looks into thousands of times, keyed by chunk keys: hashed by [`KeyHasher`],
/// not SipHash (TASK-S25-11: a tenth of the frame's CPU). The keys are the world's own, never an
/// adversary's, so a hasher that is fast and not keyed is enough.
type HashMap<K, V> = StdHashMap<K, V, BuildHasherDefault<KeyHasher>>;
/// See [`HashMap`].
type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<KeyHasher>>;
/// Fast deterministic hash set exported within `cav-render`.
pub(crate) type FastHashSet<K> = HashSet<K>;
/// Fast deterministic hash map exported within `cav-render`.
pub(crate) type FastHashMap<K, V> = HashMap<K, V>;

/// A small multiplicative hasher for chunk keys and levels (integers): each word mixed in by a
/// multiply and a rotate.
#[derive(Default, Clone, Copy)]
pub(crate) struct KeyHasher(u64);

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
use cav_core::voxel::world::{Brick, CHUNK_CELLS, CHUNK_SIDE, ChunkCells, ChunkKey, WorldGrid, cell_index};
use cav_gpu::Gpu;
use cav_gpu::wgpu;
use cav_sim::ViewSpec;
use cav_sim::world::clipmap::{WorldFrame, levels, lod_centre};
use cav_sim::world::handover::{Handover, HandoverOptions};
use cav_sim::world::lod_view::CutHandover;

use crate::camera::Camera;
use crate::sway::{SwayKind, SwayRule, pack_sway_byte};

static NEXT_WORLD_GPU_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Maximum simultaneous live per-pane handover streams tracked on one [`WorldGpu`].
const MAX_HANDOVER_STREAMS: usize = 16;

/// Smooth 60 FPS interactive `AutoLightVolume` budget (`OPT-8I`). `complete == true` lifts caps.
const INTERACTIVE_LIGHT_CELLS_BUDGET: u64 = 64;
const INTERACTIVE_LIGHT_RAY_CAP: u64 = 8_000;
const INTERACTIVE_LIGHT_CEILING: u64 = 600_000;
const INTERACTIVE_LIGHT_TIME_CAP_MS: f64 = 3.0;
const INTERACTIVE_LIGHT_PRIOR_RAYS_PER_CELL: f64 = 512.0;

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReadyReportKey {
    epoch: u64,
    per_chunk: bool,
}

struct LastReported {
    gpu_id: u64,
    key: ReadyReportKey,
    drawn: Vec<(u8, ChunkKey)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FarReadyKey {
    world: u64,
    revision: u64,
    seal_epoch: u64,
    sway_rules_hash: u64,
    surface_min_level: u8,
    flags: u16,
    effective_complete: bool,
    meshes_a_frame: Option<usize>,
    bricks_cap: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct L0TodoEmptyCache {
    world: u64,
    revision: u64,
    seal_epoch: u64,
    handover_drawn_epoch: u64,
    sway_rules_hash: u64,
    flags: u16,
    effective_complete: bool,
    wanted: Vec<(u8, ChunkKey)>,
    needed: Vec<(u8, ChunkKey)>,
    initial: Vec<(u8, ChunkKey)>,
}

#[derive(Clone, PartialEq, Eq)]
struct HandoverStepCache {
    world: u64,
    revision: u64,
    seal_epoch: u64,
    options: HandoverOptions,
    per_chunk: bool,
    tree: cav_sim::world::live_cut::CutTree,
    wanted: Vec<(u8, ChunkKey)>,
    needed: Vec<(u8, ChunkKey)>,
    waiting_non_empty: bool,
    drawn: Vec<(u8, ChunkKey)>,
}

/// Renderer-side [`Handover`] state for one camera pane's [`CutHandover`] stream (`TASK-S25-64`).
struct PaneHandover {
    handover: Handover,
    ready: cav_sim::world::lod_view::WeakGpuReady,
    last_prepare: u64,
    swap_log: Option<cav_sim::world::swap_log::SwapLog>,
    /// Last readiness report sent to `gpu_ready` for this stream.
    last_reported: Option<LastReported>,
    drawn_epoch: u64,
    l0_todo_empty: Option<L0TodoEmptyCache>,
    step_cache: Option<HandoverStepCache>,
}

#[path = "world/ao_mesh.rs"]
pub mod ao_mesh;
#[path = "world/mesh_wire.rs"]
pub mod mesh_wire;
#[cfg(not(target_arch = "wasm32"))]
#[path = "world/mesher_native.rs"]
mod mesher;
#[cfg(target_arch = "wasm32")]
#[path = "world/mesher_web.rs"]
mod mesher;
#[cfg(test)]
#[path = "world/mesher_web.rs"]
mod mesher_web_test;

type SentBrickEntry = (Arc<Brick>, [bool; 6], bool, bool, u64);
type ReadyBrickEntry = (Arc<Brick>, [bool; 6], bool, bool, u64, ChunkMeshData);

pub(super) enum ChunkMeshData {
    Mesh { mesh: Mesh, sway_bytes: Vec<u8> },
    Packed { quads: Vec<[u32; 2]>, ao: bool },
}

pub(super) enum DoneEvent {
    Ready {
        item: (u8, ChunkKey),
        cells: Arc<ChunkCells>,
        around: [bool; 6],
        data: ChunkMeshData,
    },
    #[allow(dead_code)]
    Refused {
        item: (u8, ChunkKey),
        cells: Arc<ChunkCells>,
        why: String,
    },
}

#[cfg(not(target_arch = "wasm32"))]
#[path = "world/auto_light_native.rs"]
mod auto_light_worker;
#[cfg(target_arch = "wasm32")]
#[path = "world/auto_light_web.rs"]
mod auto_light_worker;

/// Cross-thread remote interface for off-thread initial [`AutoLightVolume`] emitter-tree
/// construction in browser builds (`cav-app/src/platform/web.rs`).
pub mod auto_light_wire {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use std::sync::Arc;

    use cav_core::voxel::world::{ChunkCells, ChunkKey};
    use cav_sim::world::WorldSpec;
    use cav_sim::world::emitters::EmitterTree;
    use cav_sim::world::light::LightParams;
    use cav_sim::world::light::flat::FlatLight;

    /// Result of building an initial `(EmitterTree, FlatLight)` off-thread.
    pub type BuildOutput = Result<Option<(EmitterTree, FlatLight)>, String>;

    /// Remote Web Worker runner installed by `cav-app` in browser pages.
    pub trait Remote {
        /// Dispatches an initial emitter-tree build and returns a ticket for [`Self::take`].
        fn send(
            &self,
            world_hash: u64,
            world_spec: &WorldSpec,
            params: LightParams,
            resident: &BTreeMap<ChunkKey, Arc<ChunkCells>>,
        ) -> u64;
        /// Polls `ticket` non-blockingly, consuming the result once ready.
        fn take(&self, ticket: u64) -> Option<BuildOutput>;
        /// Discards a superseded in-flight ticket.
        fn cancel(&self, _ticket: u64) {}
    }

    thread_local! {
        static REMOTE: RefCell<Option<Rc<dyn Remote>>> = const { RefCell::new(None) };
    }

    /// Installs the browser remote runner for initial [`super::AutoLightVolume`] builds.
    pub fn install(remote: Rc<dyn Remote>) {
        REMOTE.with_borrow_mut(|slot| *slot = Some(remote));
    }

    /// Returns the currently installed remote runner, if any.
    #[must_use]
    pub fn remote() -> Option<Rc<dyn Remote>> {
        REMOTE.with_borrow(Clone::clone)
    }
}

/// The most chunk meshes on the GPU at once.
pub const MAX_CHUNK_SLOTS: usize = 16_384;
/// Default minimum coarse LOD level (`L4+`) rendered via smooth Dual Contouring (`SurfaceArena`);
/// finer levels (`L0..L3`) render as crisp greedy-meshed voxel cubes (`QuadArena`).
pub const DEFAULT_SURFACE_MIN_LEVEL: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SurfaceMinLevel(u8);

impl Default for SurfaceMinLevel {
    fn default() -> Self {
        Self(DEFAULT_SURFACE_MIN_LEVEL)
    }
}
/// The most coarse LOD bricks (`level >= 1`) on the GPU at once.
pub const MAX_BRICK_SLOTS: usize = 16_384;
/// Total GPU slot capacity across level-0 chunks (`0..MAX_CHUNK_SLOTS`) and coarse bricks
/// (`MAX_CHUNK_SLOTS..MAX_WORLD_SLOTS`), fitting inside `u16` (`< 65_536`).
pub const MAX_WORLD_SLOTS: usize = MAX_CHUNK_SLOTS + MAX_BRICK_SLOTS;
const _: () = assert!(MAX_WORLD_SLOTS <= u16::MAX as usize + 1, "world slot indices fit in u16");
/// The most vertices of chunk meshes on the GPU at once (12 bytes each).
pub const MAX_WORLD_VERTICES: usize = 12 << 20;
/// The most quads of chunk and coarse brick meshes the world's one quad buffer holds (8 bytes
/// each, 48 MiB): twice the quads of [`MAX_WORLD_VERTICES`], for the arena's blocks are rounded up
/// to a power of two.
pub const MAX_WORLD_QUADS: usize = MAX_WORLD_VERTICES / 2;
/// Initial smooth coarse surface vertex capacity (`65,536 * 44 B = 2.75 MiB`), grown by `2×` on
/// demand up to [`MAX_SURFACE_VERTICES`].
pub const INITIAL_SURFACE_VERTICES: usize = 65_536;
/// Maximum smooth coarse surface vertex capacity (`3,047,424 * 44 B = 127.875 MiB <= 128 MiB`
/// WebGPU storage binding limit).
pub const MAX_SURFACE_VERTICES: usize = 744 * 4096;
/// Initial smooth coarse surface index capacity (`393,216 * 4 B = 1.5 MiB`), grown by `2×` on
/// demand up to [`MAX_SURFACE_INDICES`].
pub const INITIAL_SURFACE_INDICES: usize = 393_216;
/// Maximum smooth coarse surface index capacity (`33,554,432 * 4 B = 128 MiB <= 128 MiB` WebGPU
/// storage binding limit).
pub const MAX_SURFACE_INDICES: usize = 32 << 20;
/// Bytes per GPU-packed smooth surface vertex (`11 * u32 = 44 B`).
const SURFACE_VERTEX_BYTES: usize = cav_core::voxel::coarse::mesh::GPU_PACKED_WORDS * 4;
const _: () = assert!(SURFACE_VERTEX_BYTES == 44, "GPU_PACKED_WORDS is 11 u32 words (44 B)");
const _: () = assert!(
    MAX_SURFACE_VERTICES * SURFACE_VERTEX_BYTES <= (128 << 20),
    "MAX_SURFACE_VERTICES fits in WebGPU 128 MiB max_storage_buffer_binding_size"
);
const _: () = assert!(
    MAX_SURFACE_INDICES * size_of::<u32>() <= (128 << 20),
    "MAX_SURFACE_INDICES fits in WebGPU 128 MiB max_storage_buffer_binding_size"
);
/// The most chunk meshes made in one frame of a window (a picture taken once makes them all).
pub const MAX_MESHES_PER_DRAW: usize = 96;
/// The longest a frame of a window spends making chunk meshes, milliseconds: it makes no new
/// batch past it (eight meshes a thread a batch; at least one batch). A mesh is about 0.08 ms on
/// one thread of the build PC since TASK-S4-27, so natively [`MAX_MESHES_PER_DRAW`] binds first;
/// in a page, which has one thread, this does (`docs/slices/S4.md` §7.10).
pub const MESH_MILLISECONDS: f64 = 4.0;
/// The most sub-blocks and cells one ray visits in [`march`]: 10 sub-blocks and 22 cells in each,
/// and a margin.
pub const MAX_MARCH_STEPS: u32 = 256;
/// The words of one brick for [`brick_words`] / [`march`]: 32 768 occupancy bits, the 64-bit
/// sub-block mask, and 64 sub-block materials four to a word.
pub const BRICK_WORDS: usize = 1042;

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

fn hash_pod_slice<T: bytemuck::Pod>(slice: &[T]) -> u64 {
    use std::hash::Hasher;
    let mut h = KeyHasher::default();
    h.write_u64(slice.len() as u64);
    let bytes: &[u8] = bytemuck::cast_slice(slice);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        h.write_u64(u64::from_le_bytes(*c));
    }
    for &b in rem {
        h.write_u8(b);
    }
    h.finish()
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

fn glow_mask_of(glow: &[[f32; 4]]) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for (i, g) in glow.iter().enumerate().take(256) {
        if g[3] >= 0.5 && (g[0] > 0.0 || g[1] > 0.0 || g[2] > 0.0) {
            mask[i >> 6] |= 1u64 << (i & 63);
        }
    }
    mask
}

fn palette_has_glow(palette: &[u8], mask: &[u64; 4]) -> bool {
    *mask != [0; 4]
        && palette.iter().any(|&m| {
            let idx = usize::from(m);
            (mask[idx >> 6] & (1u64 << (idx & 63))) != 0
        })
}

fn extract_glow_quads_from_packed(packed: &[[u32; 2]], mask: &[u64; 4]) -> Vec<[u32; 2]> {
    if *mask == [0; 4] {
        return Vec::new();
    }
    packed
        .iter()
        .copied()
        .filter(|&[_, w1]| {
            let idx = (w1 & 255) as usize;
            (mask[idx >> 6] & (1u64 << (idx & 63))) != 0
        })
        .collect()
}

/// The colour rules as the GPU's buffer holds them: 512 rows (two a material, 256 materials), zero
/// past `rules` (TASK-S21-05; [`cav_sim::materials::colour_rules`]). A pure function of `rules`,
/// so a test holds the upload without a GPU.
#[must_use]
pub fn colour_rules_table(rules: &[[f32; 4]]) -> [[f32; 4]; 512] {
    let mut out = [[0f32; 4]; 512];
    for (row, r) in out.iter_mut().zip(rules) {
        *row = *r;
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
    /// Whether the mesh has ambient occlusion baked in (TASK-S21-01, [`ao_mesh::greedy_mesh_chunk_ao`]):
    /// its quads' vertices carry their AO byte in `attributes[3]` and were merged by the AO rule.
    /// A mesh made without it has the byte 0 everywhere, which reads as open.
    pub ao: bool,
}

/// A mesh's quads as the world's one buffer holds them (TASK-S25-11), 8 bytes a quad, pulled by
/// the vertex shader (`vs_quad`): word 0 the quad's plane (6 bits, 0 to 32 cells along its face's
/// axis), its corner along the two other axes (5 bits each, `u = (axis + 1) % 3` then
/// `v = (axis + 2) % 3`), its width and height less one (5 bits each) and its face (3 bits); word 1
/// its world material (8 bits, bits 0 to 7), its ambient-occlusion byte (bits 8 to 15,
/// TASK-S21-01, [`crate::ao`]; 0 for a mesh made without AO, which reads as open), bits 16 to 23
/// free, and the quad's glow scale (8 bits, TASK-S21-07; 0 for matter that does not shine). The
/// chunk's slot, which word 1 held in bits 8 to 23 until TASK-S21-01, is not in the quad: the
/// shader never read it (a draw's record says the slot), so the AO byte took its place, and
/// [`unpack_quad`] is given the slot. Its four corners are
/// [`greedy_mesh`]'s, in its order, so the two triangles are the same: [`unpack_quad`] gives them
/// back (held by `quads_pack_the_mesh_s_corners`).
///
/// # Panics
/// When `mesh` is not [`greedy_mesh`]'s: four vertices a quad, in its order.
/// [`pack_quads`] with an optional per-quad 8-bit visual-sway sidecar (`TASK-S6-34`,
/// [`crate::sway`]): packs `sway_bytes[i]` into bits `16..23` of `word.y` (`0` when `sway_bytes`
/// is empty or shorter than the quad count), keeping each quad strictly `8` bytes (`0` `QuadArena`
/// memory bloat).
///
/// # Panics
/// When `mesh` is not [`greedy_mesh`]'s: four vertices a quad, in its order.
#[must_use]
pub fn pack_quads_with_sway(mesh: &Mesh, sway_bytes: &[u8]) -> Vec<[u32; 2]> {
    let (quads, rest) = mesh.vertices.as_chunks::<4>();
    assert!(rest.is_empty(), "not greedy_mesh's: four vertices a quad");
    quads
        .iter()
        .enumerate()
        .map(|(qi, v)| {
            let face = u32::from(v[0].attributes[0]);
            let axis = (face / 2) as usize;
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let [a, b] = [u32::from(v[0].cell[u]), u32::from(v[0].cell[w])];
            let width = u32::from(v[2].cell[u]) - a;
            let height = u32::from(v[2].cell[w]) - b;
            assert!(width >= 1 && height >= 1 && a < 32 && b < 32, "not greedy_mesh's quad");
            let plane = u32::from(v[0].cell[axis]);
            let sway = u32::from(sway_bytes.get(qi).copied().unwrap_or(0));
            [
                plane | a << 6 | b << 11 | (width - 1) << 16 | (height - 1) << 21 | face << 26,
                u32::from(v[0].attributes[1])
                    | u32::from(v[0].attributes[3]) << 8
                    | sway << 16
                    | u32::from(v[0].attributes[2]) << 24,
            ]
        })
        .collect()
}

/// Extracts the 8-bit visual-sway sidecar packed in bits `16..23` of `word.y` ([`pack_quads_with_sway`]).
#[must_use]
pub const fn unpack_quad_sway(quad: [u32; 2]) -> u8 {
    ((quad[1] >> 16) & 255) as u8
}

/// Packs a [`Mesh`] into `QuadArena` `word.x`/`word.y` pairs with zeroed sway sidecars (`0`).
#[must_use]
pub fn pack_quads(mesh: &Mesh) -> Vec<[u32; 2]> {
    pack_quads_with_sway(mesh, &[])
}

/// The four corners of a packed quad ([`pack_quads`]), in [`greedy_mesh`]'s counter-clockwise
/// (`FrontFace::Ccw`) order, with `slot`, its face and material: the CPU twin of `vs_quad`'s
/// unpacking (`WL-M2`).
#[must_use]
pub fn unpack_quad(quad: [u32; 2], slot: u16) -> [ChunkVertex; 4] {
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
        p[3] = slot;
        ChunkVertex {
            cell: p,
            attributes: [face as u8, (m & 255) as u8, (m >> 24) as u8, ((m >> 8) & 255) as u8],
        }
    };
    if face & 1 == 0 {
        [corner(0, 0), corner(0, height), corner(width, height), corner(width, 0)]
    } else {
        [corner(0, 0), corner(width, 0), corner(width, height), corner(0, height)]
    }
}

/// The world's one buffer of quads, as blocks of a power of two quads each, each aligned to its
/// size (a buddy allocator): a block is cut from a free block of its class, else split from a
/// larger free one, else from the top; a block given back merges with its free buddy, and the
/// top comes down when the highest blocks are free (the S25 interim review's M2: without
/// merging, a long session whose meshes change size only fragmented the buffer).
#[derive(Clone, Debug, Default)]
pub(crate) struct QuadArena {
    /// The first quad above every block given out or free.
    pub(crate) top: u32,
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
    pub(crate) fn take(&mut self, quads: u32, capacity: u32) -> Option<(u32, u8)> {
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
    pub(crate) fn give(&mut self, (at, class): (u32, u8)) {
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

/// Coalescing `64`-element-aligned interval allocator for `SurfaceArena` vertex and index storage
/// buffers (`TASK-S25-59`), avoiding power-of-two `2,178 -> 4,096` buddy rounding waste so full
/// `885+`-surface `town` cuts fit comfortably inside WebGPU's `128 MiB` storage binding limit.
#[derive(Clone, Debug, Default)]
struct RangeArena {
    top: u32,
    free: std::collections::BTreeMap<u32, u32>,
}

impl RangeArena {
    const ALIGN: u32 = 64;

    fn take(&mut self, count: u32, capacity: u32) -> Option<(u32, u32)> {
        let need = count.max(1).div_ceil(Self::ALIGN).checked_mul(Self::ALIGN)?;
        if let Some((&at, &len)) = self.free.iter().find(|&(_, &len)| len >= need) {
            self.free.remove(&at);
            if len > need {
                self.free.insert(at + need, len - need);
            }
            return Some((at, need));
        }
        if self.top.checked_add(need)? > capacity {
            return None;
        }
        let at = self.top;
        self.top += need;
        Some((at, need))
    }

    fn give(&mut self, (mut at, mut len): (u32, u32)) {
        if len == 0 {
            return;
        }
        if let Some((&prev_at, &prev_len)) = self.free.range(..=at).next_back()
            && prev_at + prev_len == at
        {
            self.free.remove(&prev_at);
            at = prev_at;
            len += prev_len;
        }
        if let Some(next_len) = self.free.remove(&(at + len)) {
            len += next_len;
        }
        if at + len == self.top {
            self.top = at;
        } else {
            self.free.insert(at, len);
        }
    }

    fn heap_bytes(&self) -> usize {
        cav_prof::memory::btreemap_heap_bytes::<u32, u32>(self.free.len())
    }
}

/// Initial GPU visible-cluster compaction capacity (`16,384 * 8 B = 128 KiB`), grown by `2×`
/// on demand for dense scenes.
const INITIAL_VISIBLE_CLUSTERS: u32 = 16_384;

/// The world's buffers that live as long as its renderer (`TASK-S25-11`, `TASK-S25-48`): written
/// each frame with `queue.write_buffer`, their bind groups made once over the unified `QuadArena`
/// (with zero GPU brick voxel `store` or `around` buffers).
struct Persistent {
    uniform: crate::tracked::TrackedBuffer,
    palette: crate::tracked::TrackedBuffer,
    /// Each material's colour rule (`colour_rules_table`), read by the beauty look's voxel colour.
    colour_rules: crate::tracked::TrackedBuffer,
    /// Each material's visual-sway rule (`sway::sway_rules_table`, `TASK-S6-34`).
    sway_rules: crate::tracked::TrackedBuffer,
    slots: crate::tracked::TrackedBuffer,
    /// Each material's glow (`[r, g, b, kind]`, linear, [`glow_palette`]), beside the colour
    /// palette and bound by no shader yet: the data look's passes cannot read it (TASK-S21-07).
    glow_palette: crate::tracked::TrackedBuffer,
    draws: crate::tracked::TrackedBuffer,
    indirect: crate::tracked::TrackedBuffer,
    compact_indirect: crate::tracked::TrackedBuffer,
    dispatch_indirect: crate::tracked::TrackedBuffer,
    visible_draws: crate::tracked::TrackedBuffer,
    draw_clusters: crate::tracked::TrackedBuffer,
    visible_clusters: crate::tracked::TrackedBuffer,
    visible_clusters_cap: u32,
    cull_uniform: crate::tracked::TrackedBuffer,
    last_uniform: Option<[u8; size_of::<WorldUniform>()]>,
    last_cull_uniform: Option<[u8; size_of::<CullUniform>()]>,
    bind_group_lit: wgpu::BindGroup,
    bind_group_data: wgpu::BindGroup,
    cull_group: wgpu::BindGroup,
    dispatch_group: wgpu::BindGroup,
    stamp: crate::renderer::ResourceStamp,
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
    let corners = if face & 1 == 0 {
        [corner(0, 0), corner(0, height), corner(width, height), corner(width, 0)]
    } else {
        [corner(0, 0), corner(width, 0), corner(width, height), corner(0, height)]
    };
    out.vertices.extend(corners);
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
    let skirts =
        std::array::from_fn(|face| mesh_wire::NeighbourSkirt::from_cells(neighbours[face], face, &[], false));
    greedy_mesh_chunk_skirts_into(cells, &skirts, slot, out);
}

pub(crate) fn greedy_mesh_chunk_skirts_into(
    cells: &ChunkCells,
    skirts: &[mesh_wire::NeighbourSkirt; 6],
    slot: u16,
    out: &mut Mesh,
) {
    out.vertices.clear();
    out.indices.clear();
    if cells.leaves.is_empty() {
        return;
    }
    let mut face_skip = 0u8;
    for (face, skirt) in skirts.iter().enumerate() {
        if skirt.is_solid() {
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
        for (face, skirt) in skirts.iter().enumerate() {
            if touch_rim[face] && (face_skip >> face) & 1 == 0 {
                skirt.apply_total(&mut state.occ, face);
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

/// Returns `true` when `sb` permits greedy merging across adjacent cells (`rigid` or
/// interior all-free `Foliage`/`Grass` cells; `ClothSail`/`RopeCable`/`RopeHanging` and
/// rigid-boundary swaying cells stay `1x1` to eliminate curved T-junction bowing gaps).
#[inline]
pub(crate) fn sway_byte_allows_merge(sb: u8) -> bool {
    sb == 0 || ((sb & 7) < 3 && ((sb & 0x80) == 0 || (sb & 0xF8) == 0xF8))
}

/// Canonicalises `sway_rules` so all materials sharing the same active [`SwayKind`] (`1..=5`)
/// evaluate identical amplitude/frequency/stiffness/wavenumber parameters on the GPU.
/// Prevents shared-edge tearing between adjacent swaying materials (e.g. striped flags or
/// hanging lanterns attached to chains).
#[must_use]
pub fn canonical_sway_rules(rules: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let mut out = rules.to_vec();
    let mut first_by_kind: [Option<([f32; 4], [f32; 4])>; 6] = [None; 6];
    for pair in rules.as_chunks::<2>().0 {
        let tag = (pair[0][0] + 0.5).floor().clamp(0.0, 255.0) as usize;
        if (1..=5).contains(&tag) && first_by_kind[tag].is_none() {
            first_by_kind[tag] = Some((pair[0], pair[1]));
        }
    }
    for pair in out.as_chunks_mut::<2>().0 {
        let tag = (pair[0][0] + 0.5).floor().clamp(0.0, 255.0) as usize;
        if (1..=5).contains(&tag)
            && let Some((r0, r1)) = first_by_kind[tag]
        {
            pair[0] = r0;
            pair[1] = r1;
        }
    }
    out
}

/// Converts a flat `WorldGpu::sway_rules` table (`2 × vec4<f32>` per material) into per-material
/// [`SwayKind`] tags.
#[must_use]
pub fn sway_kinds_from_rules(rules: &[[f32; 4]]) -> Arc<[SwayKind]> {
    if rules.is_empty() {
        return Arc::from([]);
    }
    let count = rules.len() / 2;
    let kinds: Vec<SwayKind> = (0..count).map(|i| SwayRule::of(rules, i).kind()).collect();
    if kinds.iter().all(|&k| k == SwayKind::None) { Arc::from([]) } else { Arc::from(kinds) }
}

fn palette_has_sway(palette: &[u8], kinds: &[SwayKind]) -> bool {
    !kinds.is_empty()
        && palette
            .iter()
            .any(|&m| kinds.get(usize::from(m)).copied().unwrap_or(SwayKind::None) != SwayKind::None)
}

fn sway_hash_for_palette(palette: &[u8], kinds: &[SwayKind]) -> u64 {
    if !palette_has_sway(palette, kinds) {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &m in palette {
        let k = kinds.get(usize::from(m)).copied().unwrap_or(SwayKind::None);
        if k != SwayKind::None {
            h ^= u64::from(m) | (u64::from(k.as_u8()) << 8);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h | 1
}

/// Computes per-voxel quantized sway bytes (`32³` slice indexed by `cell_index([x, y, z])`)
/// for a chunk/brick containing swaying materials (`Grass`, `Foliage`, `ClothSail`, `RopeCable`,
/// `RopeHanging`). Returns `None` with zero allocations when no material in `cells.palette` sways.
#[must_use]
pub fn compute_chunk_sway_bytes(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    kinds: &[SwayKind],
) -> Option<Vec<u8>> {
    if cells.leaves.is_empty() || !palette_has_sway(&cells.palette, kinds) {
        return None;
    }
    let mut has_kind = [false; 6];
    for &m in &cells.palette {
        let k = kinds.get(usize::from(m)).copied().unwrap_or(SwayKind::None);
        if k != SwayKind::None {
            has_kind[usize::from(k.as_u8())] = true;
        }
    }
    let padded = ao_mesh::Padded::new(cells, neighbours);
    let kind_at = |p: [i32; 3]| -> SwayKind {
        let m = padded.material(p);
        if m == 0 { SwayKind::None } else { kinds.get(usize::from(m - 1)).copied().unwrap_or(SwayKind::None) }
    };
    let solid_non_kind = |p: [i32; 3], target: SwayKind| -> bool {
        let m = padded.material(p);
        m != 0 && kinds.get(usize::from(m - 1)).copied().unwrap_or(SwayKind::None) != target
    };

    const DIRS6: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
    let in_pad =
        |p: [i32; 3]| (-1..=32).contains(&p[0]) && (-1..=32).contains(&p[1]) && (-1..=32).contains(&p[2]);
    let in_chunk =
        |p: [i32; 3]| (0..32).contains(&p[0]) && (0..32).contains(&p[1]) && (0..32).contains(&p[2]);

    let mut out = vec![0u8; CHUNK_CELLS];

    // 1. Grass: local height above nearest non-grass solid floor voxel below (0.0 -> 1.0).
    if has_kind[usize::from(SwayKind::Grass.as_u8())] {
        for z in 0..32i32 {
            for y in 0..32i32 {
                for x in 0..32i32 {
                    if kind_at([x, y, z]) != SwayKind::Grass {
                        continue;
                    }
                    let mut z_lo = z - 1;
                    while z_lo >= -1 && kind_at([x, y, z_lo]) == SwayKind::Grass {
                        z_lo -= 1;
                    }
                    let mut z_hi = z + 1;
                    while z_hi <= 32 && kind_at([x, y, z_hi]) == SwayKind::Grass {
                        z_hi += 1;
                    }
                    let weight = if z_lo >= -1 && padded.solid([x, y, z_lo]) {
                        let base_z = z_lo + 1;
                        let top_z = z_hi - 1;
                        let span = top_z - base_z;
                        if span <= 0 { 0.0 } else { ((z - base_z) as f32 / span as f32).clamp(0.0, 1.0) }
                    } else if z_lo < -1 {
                        let top_z = z_hi - 1;
                        let span = (top_z + 1).max(1);
                        (((z + 1) as f32) / (span as f32)).clamp(0.2, 1.0)
                    } else {
                        1.0
                    };
                    out[cell_index([x as u32, y as u32, z as u32])] = pack_sway_byte(SwayKind::Grass, weight);
                }
            }
        }
    }

    // 2. Foliage: smooth canopy edge weight (0.35..1.0) from nearest solid non-foliage wood neighbour.
    if has_kind[usize::from(SwayKind::Foliage.as_u8())] {
        let mut dist = vec![u8::MAX; 34 * 34 * 34];
        let mut queue = VecDeque::new();
        for z in -1..=32i32 {
            for y in -1..=32i32 {
                for x in -1..=32i32 {
                    let p = [x, y, z];
                    if kind_at(p) != SwayKind::Foliage {
                        continue;
                    }
                    let touches_wood = DIRS6.iter().any(|d| {
                        let q = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                        in_pad(q) && solid_non_kind(q, SwayKind::Foliage)
                    });
                    if touches_wood {
                        dist[ao_mesh::Padded::at(x, y, z)] = 1;
                        queue.push_back(p);
                    }
                }
            }
        }
        while let Some(p) = queue.pop_front() {
            let d = dist[ao_mesh::Padded::at(p[0], p[1], p[2])];
            if d >= 4 {
                continue;
            }
            for step in DIRS6 {
                let q = [p[0] + step[0], p[1] + step[1], p[2] + step[2]];
                if in_pad(q) && kind_at(q) == SwayKind::Foliage {
                    let at = ao_mesh::Padded::at(q[0], q[1], q[2]);
                    if dist[at] == u8::MAX {
                        dist[at] = d + 1;
                        queue.push_back(q);
                    }
                }
            }
        }
        for z in 0..32i32 {
            for y in 0..32i32 {
                for x in 0..32i32 {
                    if kind_at([x, y, z]) != SwayKind::Foliage {
                        continue;
                    }
                    let d = dist[ao_mesh::Padded::at(x, y, z)];
                    let weight = if d == u8::MAX {
                        1.0
                    } else {
                        (0.35 + 0.65 * (f32::from(d.saturating_sub(1)) / 3.0)).clamp(0.35, 1.0)
                    };
                    out[cell_index([x as u32, y as u32, z as u32])] =
                        pack_sway_byte(SwayKind::Foliage, weight);
                }
            }
        }
    }

    // Shared 26-connected component + multi-source BFS helper for ClothSail, RopeCable, RopeHanging.
    let collect_components = |target: SwayKind| -> Vec<Vec<[i32; 3]>> {
        let mut visited = vec![false; 34 * 34 * 34];
        let mut comps = Vec::new();
        for z in -1..=32i32 {
            for y in -1..=32i32 {
                for x in -1..=32i32 {
                    let seed = [x, y, z];
                    let s_at = ao_mesh::Padded::at(x, y, z);
                    if visited[s_at] || kind_at(seed) != target {
                        continue;
                    }
                    visited[s_at] = true;
                    let mut comp = Vec::new();
                    let mut q = VecDeque::new();
                    q.push_back(seed);
                    while let Some(p) = q.pop_front() {
                        comp.push(p);
                        for dz in -1..=1i32 {
                            for dy in -1..=1i32 {
                                for dx in -1..=1i32 {
                                    if dx == 0 && dy == 0 && dz == 0 {
                                        continue;
                                    }
                                    let n = [p[0] + dx, p[1] + dy, p[2] + dz];
                                    if !in_pad(n) {
                                        continue;
                                    }
                                    let n_at = ao_mesh::Padded::at(n[0], n[1], n[2]);
                                    if !visited[n_at] && kind_at(n) == target {
                                        visited[n_at] = true;
                                        q.push_back(n);
                                    }
                                }
                            }
                        }
                    }
                    if comp.iter().any(|&p| in_chunk(p)) {
                        comps.push(comp);
                    }
                }
            }
        }
        comps
    };

    let run_bfs_in_comp = |target: SwayKind, seeds: &[[i32; 3]], dist: &mut [u16]| {
        let mut q = VecDeque::new();
        for &s in seeds {
            let at = ao_mesh::Padded::at(s[0], s[1], s[2]);
            if dist[at] != 0 {
                dist[at] = 0;
                q.push_back(s);
            }
        }
        while let Some(p) = q.pop_front() {
            let d = dist[ao_mesh::Padded::at(p[0], p[1], p[2])];
            for dz in -1..=1i32 {
                for dy in -1..=1i32 {
                    for dx in -1..=1i32 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let n = [p[0] + dx, p[1] + dy, p[2] + dz];
                        if !in_pad(n) || kind_at(n) != target {
                            continue;
                        }
                        let at = ao_mesh::Padded::at(n[0], n[1], n[2]);
                        if dist[at] > d + 1 {
                            dist[at] = d + 1;
                            q.push_back(n);
                        }
                    }
                }
            }
        }
    };

    let touches_solid_non_kind = |p: [i32; 3], target: SwayKind, diag: bool| -> bool {
        if !diag {
            return DIRS6.iter().any(|d| {
                let q = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                in_pad(q) && solid_non_kind(q, target)
            });
        }
        for dz in -1..=1i32 {
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let q = [p[0] + dx, p[1] + dy, p[2] + dz];
                    if in_pad(q) && solid_non_kind(q, target) {
                        return true;
                    }
                }
            }
        }
        false
    };

    // 3. ClothSail: distance from nearest solid non-cloth pole/mast/yard (0.0 -> 1.0).
    if has_kind[usize::from(SwayKind::ClothSail.as_u8())] {
        let mut dist = vec![u16::MAX; 34 * 34 * 34];
        for comp in collect_components(SwayKind::ClothSail) {
            let mut anchors: Vec<[i32; 3]> = comp
                .iter()
                .copied()
                .filter(|&p| touches_solid_non_kind(p, SwayKind::ClothSail, false))
                .collect();
            if anchors.is_empty() {
                anchors = comp
                    .iter()
                    .copied()
                    .filter(|&p| touches_solid_non_kind(p, SwayKind::ClothSail, true))
                    .collect();
            }
            if anchors.is_empty() {
                for &p in &comp {
                    if in_chunk(p) {
                        out[cell_index([p[0] as u32, p[1] as u32, p[2] as u32])] =
                            pack_sway_byte(SwayKind::ClothSail, 1.0);
                    }
                }
                continue;
            }
            for &p in &comp {
                dist[ao_mesh::Padded::at(p[0], p[1], p[2])] = u16::MAX;
            }
            run_bfs_in_comp(SwayKind::ClothSail, &anchors, &mut dist);
            let d_max = comp
                .iter()
                .map(|&p| dist[ao_mesh::Padded::at(p[0], p[1], p[2])])
                .filter(|&d| d < u16::MAX)
                .max()
                .unwrap_or(0);
            for &p in &comp {
                if !in_chunk(p) {
                    continue;
                }
                let d = dist[ao_mesh::Padded::at(p[0], p[1], p[2])];
                let w = if d_max == 0 || d == u16::MAX {
                    0.0
                } else {
                    (f32::from(d) / f32::from(d_max)).clamp(0.0, 1.0)
                };
                out[cell_index([p[0] as u32, p[1] as u32, p[2] as u32])] =
                    pack_sway_byte(SwayKind::ClothSail, w);
            }
        }
    }

    // 4. RopeCable: normalized span parameter t in [0.0, 1.0] between solid anchor endpoints.
    if has_kind[usize::from(SwayKind::RopeCable.as_u8())] {
        let mut dist_a = vec![u16::MAX; 34 * 34 * 34];
        let mut dist_b = vec![u16::MAX; 34 * 34 * 34];
        for comp in collect_components(SwayKind::RopeCable) {
            let mut anchors: Vec<[i32; 3]> = comp
                .iter()
                .copied()
                .filter(|&p| touches_solid_non_kind(p, SwayKind::RopeCable, false))
                .collect();
            if anchors.len() < 2 {
                anchors = comp
                    .iter()
                    .copied()
                    .filter(|&p| touches_solid_non_kind(p, SwayKind::RopeCable, true))
                    .collect();
            }
            if anchors.is_empty() {
                for &p in &comp {
                    if in_chunk(p) {
                        out[cell_index([p[0] as u32, p[1] as u32, p[2] as u32])] =
                            pack_sway_byte(SwayKind::RopeCable, 0.5);
                    }
                }
                continue;
            }
            for &p in &comp {
                let at = ao_mesh::Padded::at(p[0], p[1], p[2]);
                dist_a[at] = u16::MAX;
                dist_b[at] = u16::MAX;
            }
            let mut best_pair = (anchors[0], anchors[0]);
            let mut best_d2 = 0i32;
            for i in 0..anchors.len() {
                for j in (i + 1)..anchors.len() {
                    let a = anchors[i];
                    let b = anchors[j];
                    let dx = b[0] - a[0];
                    let dy = b[1] - a[1];
                    let dz = b[2] - a[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > best_d2 {
                        best_d2 = d2;
                        best_pair = (a, b);
                    }
                }
            }
            if best_d2 == 0 {
                run_bfs_in_comp(SwayKind::RopeCable, &anchors, &mut dist_a);
                let d_max = comp
                    .iter()
                    .map(|&p| dist_a[ao_mesh::Padded::at(p[0], p[1], p[2])])
                    .filter(|&d| d < u16::MAX)
                    .max()
                    .unwrap_or(1)
                    .max(1);
                for &p in &comp {
                    if !in_chunk(p) {
                        continue;
                    }
                    let d = dist_a[ao_mesh::Padded::at(p[0], p[1], p[2])];
                    let t = if d == u16::MAX {
                        0.5
                    } else {
                        (f32::from(d) / (2.0 * f32::from(d_max))).clamp(0.0, 0.5)
                    };
                    out[cell_index([p[0] as u32, p[1] as u32, p[2] as u32])] =
                        pack_sway_byte(SwayKind::RopeCable, t);
                }
            } else {
                let (end_a, end_b) = best_pair;
                let span = [end_b[0] - end_a[0], end_b[1] - end_a[1], end_b[2] - end_a[2]];
                let mut seeds_a = Vec::new();
                let mut seeds_b = Vec::new();
                for &anc in &anchors {
                    let dot = (anc[0] - end_a[0]) * span[0]
                        + (anc[1] - end_a[1]) * span[1]
                        + (anc[2] - end_a[2]) * span[2];
                    if dot * 2 <= best_d2 {
                        seeds_a.push(anc);
                    } else {
                        seeds_b.push(anc);
                    }
                }
                run_bfs_in_comp(SwayKind::RopeCable, &seeds_a, &mut dist_a);
                run_bfs_in_comp(SwayKind::RopeCable, &seeds_b, &mut dist_b);
                for &p in &comp {
                    if !in_chunk(p) {
                        continue;
                    }
                    let at = ao_mesh::Padded::at(p[0], p[1], p[2]);
                    let da = dist_a[at];
                    let db = dist_b[at];
                    let t = if da == 0 {
                        0.0
                    } else if db == 0 {
                        1.0
                    } else if da < u16::MAX && db < u16::MAX {
                        f32::from(da) / f32::from(da + db)
                    } else {
                        0.5
                    };
                    out[cell_index([p[0] as u32, p[1] as u32, p[2] as u32])] =
                        pack_sway_byte(SwayKind::RopeCable, t);
                }
            }
        }
    }

    // 5. RopeHanging: distance below nearest solid upper bracket/support (0.0 at top -> 1.0 at bottom).
    if has_kind[usize::from(SwayKind::RopeHanging.as_u8())] {
        let mut dist = vec![u16::MAX; 34 * 34 * 34];
        for comp in collect_components(SwayKind::RopeHanging) {
            let mut pins: Vec<[i32; 3]> = comp
                .iter()
                .copied()
                .filter(|&p| {
                    let up = [p[0], p[1], p[2] + 1];
                    in_pad(up) && solid_non_kind(up, SwayKind::RopeHanging)
                })
                .collect();
            if pins.is_empty()
                && let Some(z_top) = comp.iter().map(|p| p[2]).max()
            {
                pins = comp
                    .iter()
                    .copied()
                    .filter(|&p| p[2] == z_top && touches_solid_non_kind(p, SwayKind::RopeHanging, false))
                    .collect();
                if pins.is_empty() {
                    pins = comp.iter().copied().filter(|&p| p[2] == z_top).collect();
                }
            }
            for &p in &comp {
                dist[ao_mesh::Padded::at(p[0], p[1], p[2])] = u16::MAX;
            }
            run_bfs_in_comp(SwayKind::RopeHanging, &pins, &mut dist);
            let d_max = comp
                .iter()
                .map(|&p| dist[ao_mesh::Padded::at(p[0], p[1], p[2])])
                .filter(|&d| d < u16::MAX)
                .max()
                .unwrap_or(0);
            for &p in &comp {
                if !in_chunk(p) {
                    continue;
                }
                let d = dist[ao_mesh::Padded::at(p[0], p[1], p[2])];
                let w = if d_max == 0 || d == u16::MAX {
                    0.0
                } else {
                    (f32::from(d) / f32::from(d_max)).clamp(0.0, 1.0)
                };
                out[cell_index([p[0] as u32, p[1] as u32, p[2] as u32])] =
                    pack_sway_byte(SwayKind::RopeHanging, w);
            }
        }
    }

    Some(out)
}

/// [`greedy_mesh_chunk_into`] that also includes an optional per-cell `sway_byte` (`32³` slice
/// indexed by `cell_index([x, y, z])`) in the greedy merge key for swaying materials, filling
/// `sway_out` with one byte per quad (empty when `sway_grid` is `None`).
pub fn greedy_mesh_chunk_with_sway_into(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    slot: u16,
    sway_grid: Option<&[u8]>,
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    let skirts =
        std::array::from_fn(|face| mesh_wire::NeighbourSkirt::from_cells(neighbours[face], face, &[], false));
    greedy_mesh_chunk_with_sway_skirts_into(cells, &skirts, slot, sway_grid, out, sway_out);
}

pub(crate) fn greedy_mesh_chunk_with_sway_skirts_into(
    cells: &ChunkCells,
    skirts: &[mesh_wire::NeighbourSkirt; 6],
    slot: u16,
    sway_grid: Option<&[u8]>,
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    sway_out.clear();
    let Some(sway) = sway_grid else {
        greedy_mesh_chunk_skirts_into(cells, skirts, slot, out);
        return;
    };
    assert!(sway.len() >= CHUNK_CELLS, "sway_grid must hold CHUNK_CELLS bytes");
    out.vertices.clear();
    out.indices.clear();
    if cells.leaves.is_empty() {
        return;
    }
    let mut face_skip = 0u8;
    for (face, skirt) in skirts.iter().enumerate() {
        if skirt.is_solid() {
            face_skip |= 1u8 << face;
        }
    }
    if face_skip == 0b0011_1111 && is_solid_chunk(cells) {
        return;
    }
    MESHER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let MesherScratch { cells: cells_buf, state } = &mut *scratch;
        state.occ.fill([0u64; 34]);
        let mut occ_z_mask = 0u32;
        let mut touch_rim = [false; 6];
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
        if occ_z_mask == 0 {
            return;
        }
        let quantize_sway = |sb: u8, drop: u32| -> u8 {
            if sb == 0 || drop == 0 { sb } else { (sb & 7) | (((sb >> 3) >> drop) << 3) }
        };
        let keys_at = |drop: u32, cells_slice: &[u8]| {
            let mut seen = std::collections::BTreeSet::new();
            for z in 0..32u32 {
                for y in 0..32u32 {
                    if (occ_z_mask >> z) & 1 == 0 {
                        continue;
                    }
                    let row_bits = (state.occ[(z + 1) as usize][(y + 1) as usize] >> 1) as u32;
                    let mut b = row_bits;
                    while b != 0 {
                        let x = b.trailing_zeros();
                        b &= b - 1;
                        let idx = cell_index([x, y, z]);
                        let m = cells_slice[idx];
                        if m != 0 {
                            seen.insert((m, quantize_sway(sway[idx], drop)));
                        }
                    }
                }
            }
            seen
        };
        let (drop, keys) = (0..=5)
            .map(|d| (d, keys_at(d, cells_buf.as_slice())))
            .find(|(_, k)| k.len() <= 255)
            .expect("at 5 weight bits dropped there is at most one key per (material, kind)");
        let keys: Vec<(u8, u8)> = keys.into_iter().collect();
        for z in 0..32u32 {
            if (occ_z_mask >> z) & 1 == 0 {
                continue;
            }
            for y in 0..32u32 {
                let mut b = (state.occ[(z + 1) as usize][(y + 1) as usize] >> 1) as u32;
                while b != 0 {
                    let x = b.trailing_zeros();
                    b &= b - 1;
                    let idx = cell_index([x, y, z]);
                    let m = cells_buf[idx];
                    if m != 0 {
                        let k = (m, quantize_sway(sway[idx], drop));
                        cells_buf[idx] = 1 + keys.binary_search(&k).expect("key collected") as u8;
                    }
                }
            }
        }
        for (face, skirt) in skirts.iter().enumerate() {
            if touch_rim[face] && (face_skip >> face) & 1 == 0 {
                skirt.apply_total(&mut state.occ, face);
            }
        }
        let _ = mesh_from_occ::<true>(cells_buf, None, occ_z_mask, face_skip, state, slot, out);
        sway_out.reserve(out.vertices.len() / 4);
        let mut needs_split = false;
        for quad in out.vertices.as_chunks_mut::<4>().0 {
            let (m, s) = keys[usize::from(quad[0].attributes[1])];
            for v in &mut *quad {
                v.attributes[1] = m - 1;
            }
            let restored = if s == 0 || drop == 0 { s } else { (s & 7) | (((s >> 3) << drop) << 3) };
            if !sway_byte_allows_merge(restored) {
                let face = usize::from(quad[0].attributes[0]);
                let axis = face / 2;
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                if quad[2].cell[u] - quad[0].cell[u] > 1 || quad[2].cell[w] - quad[0].cell[w] > 1 {
                    needs_split = true;
                }
            }
            sway_out.push(restored);
        }
        if needs_split {
            let old_verts = std::mem::take(&mut out.vertices);
            let old_sway = std::mem::take(sway_out);
            out.indices.clear();
            for (quad, sb) in old_verts.as_chunks::<4>().0.iter().zip(old_sway) {
                let face = usize::from(quad[0].attributes[0]);
                let axis = face / 2;
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let plane = quad[0].cell[axis];
                let a = quad[0].cell[u];
                let b = quad[0].cell[v];
                let width = quad[2].cell[u] - a;
                let height = quad[2].cell[v] - b;
                let mat = quad[0].attributes[1];
                if sway_byte_allows_merge(sb) || (width == 1 && height == 1) {
                    emit_quad(out, face, axis, u, v, plane, a, b, width, height, mat, slot);
                    sway_out.push(sb);
                } else {
                    for dv in 0..height {
                        for du in 0..width {
                            emit_quad(out, face, axis, u, v, plane, a + du, b + dv, 1, 1, mat, slot);
                            sway_out.push(sb);
                        }
                    }
                }
            }
        }
    });
}

struct WorldSwayScratch {
    rigid_occ: Box<[[u64; 34]; 34]>,
    free_verts: Box<[[u64; 33]; 33]>,
    sway_grid: Box<[u8; CHUNK_CELLS]>,
    sway_occ: Box<[[u32; 32]; 32]>,
    prev_sway_z_mask: u32,
}

impl WorldSwayScratch {
    fn new() -> Self {
        Self {
            rigid_occ: vec![[0u64; 34]; 34].into_boxed_slice().try_into().expect("34 rows"),
            free_verts: vec![[0u64; 33]; 33].into_boxed_slice().try_into().expect("33 rows"),
            sway_grid: vec![0u8; CHUNK_CELLS].into_boxed_slice().try_into().expect("CHUNK_CELLS"),
            sway_occ: vec![[0u32; 32]; 32].into_boxed_slice().try_into().expect("32 rows"),
            prev_sway_z_mask: 0,
        }
    }
}

thread_local! {
    static WORLD_SWAY_SCRATCH: std::cell::RefCell<WorldSwayScratch> =
        std::cell::RefCell::new(WorldSwayScratch::new());
}

/// Meshes `cells` for [`WorldGpu`] and populates `sway_out` with per-quad watertight corner-pin
/// sway sidecars (`kind | (free_4bits << 3) | 0x80`). Zero allocations on rigid chunks.
pub fn mesh_with_world_sway_into(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    want_ao: bool,
    sway_kinds: &[SwayKind],
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    if cells.leaves.is_empty() || !palette_has_sway(&cells.palette, sway_kinds) {
        let skirts = std::array::from_fn(|face| {
            mesh_wire::NeighbourSkirt::from_cells(neighbours[face], face, &[], false)
        });
        mesh_with_world_sway_skirts_into(cells, &skirts, want_ao, sway_kinds, out, sway_out);
        return;
    }
    let skirts = std::array::from_fn(|face| {
        mesh_wire::NeighbourSkirt::from_cells(neighbours[face], face, sway_kinds, true)
    });
    mesh_with_world_sway_skirts_into(cells, &skirts, want_ao, sway_kinds, out, sway_out);
}

pub(crate) fn mesh_with_world_sway_skirts_into(
    cells: &ChunkCells,
    skirts: &[mesh_wire::NeighbourSkirt; 6],
    want_ao: bool,
    sway_kinds: &[SwayKind],
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    if cells.leaves.is_empty() || !palette_has_sway(&cells.palette, sway_kinds) {
        sway_out.clear();
        if want_ao {
            ao_mesh::greedy_mesh_chunk_ao_with_sway_skirts_into(cells, skirts, 0, None, out, sway_out);
        } else {
            greedy_mesh_chunk_skirts_into(cells, skirts, 0, out);
            out.ao = false;
        }
        return;
    }
    WORLD_SWAY_SCRATCH.with(|scratch_cell| {
        let mut sc = scratch_cell.borrow_mut();
        let WorldSwayScratch { rigid_occ, free_verts, sway_grid, sway_occ, prev_sway_z_mask } = &mut *sc;
        let mut prev = *prev_sway_z_mask;
        while prev != 0 {
            let z = prev.trailing_zeros() as usize;
            prev &= prev - 1;
            sway_occ[z].fill(0);
            let base = z * 1024;
            sway_grid[base..base + 1024].fill(0);
        }
        rigid_occ.fill([0u64; 34]);

        let mut sway_z_mask = 0u32;
        let mut touch_sway_rim = [false; 6];
        for leaf in &cells.leaves {
            let mat = cells.palette.get(usize::from(leaf.material)).copied().unwrap_or(0);
            let kind = sway_kinds.get(usize::from(mat)).copied().unwrap_or(SwayKind::None);
            let [cx, cy, cz] = cav_core::voxel::morton::decode(leaf.key);
            let side = (1u32 << leaf.level).min(CHUNK_SIDE - cx.max(cy).max(cz));
            if side == 0 {
                continue;
            }
            if kind == SwayKind::None {
                let x_bits = (u64::MAX >> (64 - side)) << (cx + 1);
                for z in cz..cz + side {
                    for y in cy..cy + side {
                        rigid_occ[(z + 1) as usize][(y + 1) as usize] |= x_bits;
                    }
                }
            } else {
                touch_sway_rim[0] |= cx == 0;
                touch_sway_rim[1] |= cx + side == CHUNK_SIDE;
                touch_sway_rim[2] |= cy == 0;
                touch_sway_rim[3] |= cy + side == CHUNK_SIDE;
                touch_sway_rim[4] |= cz == 0;
                touch_sway_rim[5] |= cz + side == CHUNK_SIDE;
                sway_z_mask |= (u32::MAX >> (32 - side)) << cz;
                let sx_bits = (u32::MAX >> (32 - side)) << cx;
                let k = kind.as_u8();
                for z in cz..cz + side {
                    for y in cy..cy + side {
                        sway_occ[z as usize][y as usize] |= sx_bits;
                        let base = cell_index([cx, y, z]);
                        sway_grid[base..base + side as usize].fill(k);
                    }
                }
            }
        }

        for (face, skirt) in skirts.iter().enumerate() {
            if touch_sway_rim[face] {
                skirt.apply_rigid(rigid_occ, face);
            }
        }

        let mut vz_mask = u64::from(sway_z_mask) | (u64::from(sway_z_mask) << 1);
        while vz_mask != 0 {
            let vz = vz_mask.trailing_zeros() as usize;
            vz_mask &= vz_mask - 1;
            for vy in 0..=32usize {
                let pair = rigid_occ[vz][vy]
                    | rigid_occ[vz][vy + 1]
                    | rigid_occ[vz + 1][vy]
                    | rigid_occ[vz + 1][vy + 1];
                let pinned = pair | (pair >> 1);
                free_verts[vz][vy] = (!pinned) & ((1u64 << 33) - 1);
            }
        }

        let mut sz = sway_z_mask;
        while sz != 0 {
            let z = sz.trailing_zeros() as usize;
            sz &= sz - 1;
            for y in 0..32usize {
                let mut sx = sway_occ[z][y];
                if sx == 0 {
                    continue;
                }
                let row_free =
                    free_verts[z][y] & free_verts[z][y + 1] & free_verts[z + 1][y] & free_verts[z + 1][y + 1];
                let two_free = (row_free & (row_free >> 1)) as u32;
                let row_base = (z * 32 + y) * 32;
                while sx != 0 {
                    let x = sx.trailing_zeros() as usize;
                    sx &= sx - 1;
                    let k = sway_grid[row_base + x];
                    let all_free = k < 3 && (((two_free >> x) & 1) != 0);
                    sway_grid[row_base + x] = if all_free { k | 0xF8 } else { k | 0x80 };
                }
            }
        }
        *prev_sway_z_mask = sway_z_mask;

        if want_ao {
            ao_mesh::greedy_mesh_chunk_ao_with_sway_skirts_into(
                cells,
                skirts,
                0,
                Some(&sway_grid[..]),
                out,
                sway_out,
            );
        } else {
            greedy_mesh_chunk_with_sway_skirts_into(cells, skirts, 0, Some(&sway_grid[..]), out, sway_out);
            out.ao = false;
        }

        for (qi, quad) in out.vertices.as_chunks::<4>().0.iter().enumerate() {
            let s = sway_out[qi];
            if s == 0 || (s & 0xF8) == 0xF8 {
                continue;
            }
            let face = usize::from(quad[0].attributes[0]);
            let axis = face / 2;
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let plane = quad[0].cell[axis];
            let a = quad[0].cell[u];
            let b = quad[0].cell[w];
            let width = quad[2].cell[u] - a;
            let height = quad[2].cell[w] - b;
            let free_at = |du: u16, dv: u16| -> u8 {
                let mut c = [0usize; 3];
                c[axis] = usize::from(plane);
                c[u] = usize::from(a + du);
                c[w] = usize::from(b + dv);
                ((free_verts[c[2]][c[1]] >> c[0]) & 1) as u8
            };
            let mask = free_at(0, 0)
                | (free_at(width, 0) << 1)
                | (free_at(0, height) << 2)
                | (free_at(width, height) << 3);
            sway_out[qi] = (s & 7) | (mask << 3) | 0x80;
        }
    });
}

/// [`greedy_mesh_chunk_with_sway_into`] returning `(Mesh, Vec<u8>)`.
#[must_use]
pub fn greedy_mesh_chunk_with_sway(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    slot: u16,
    sway_grid: Option<&[u8]>,
) -> (Mesh, Vec<u8>) {
    let mut mesh = Mesh::default();
    let mut sway = Vec::new();
    greedy_mesh_chunk_with_sway_into(cells, neighbours, slot, sway_grid, &mut mesh, &mut sway);
    (mesh, sway)
}

fn mesh_chunk_for_world(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    want_ao: bool,
    use_cell_ref: bool,
    sway_kinds: &[SwayKind],
) -> (Mesh, Vec<u8>) {
    if use_cell_ref {
        let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
            neighbours[face].map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
        });
        return (
            greedy_mesh_by_cells(&cells.materials(), layers.each_ref().map(Option::as_deref), 0),
            Vec::new(),
        );
    }
    let mut mesh = Mesh::default();
    let mut sway = Vec::new();
    mesh_with_world_sway_into(cells, neighbours, want_ao, sway_kinds, &mut mesh, &mut sway);
    (mesh, sway)
}

pub(crate) fn mesh_chunk_for_world_with_skirts(
    cells: &ChunkCells,
    skirts: &[mesh_wire::NeighbourSkirt; 6],
    want_ao: bool,
    use_cell_ref: bool,
    sway_kinds: &[SwayKind],
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    if use_cell_ref {
        let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
            if matches!(skirts[face], mesh_wire::NeighbourSkirt::Empty) {
                return None;
            }
            let rows = skirts[face].total_rows();
            let mut layer = vec![0u8; CHUNK_CELLS];
            let axis = face / 2;
            let near = facing_layer(face);
            for (r_idx, &row) in rows.iter().enumerate() {
                let mut b = row;
                while b != 0 {
                    let bit = b.trailing_zeros();
                    b &= b - 1;
                    let mut c = [0u32; 3];
                    c[axis] = near;
                    match axis {
                        0 => {
                            c[1] = bit;
                            c[2] = r_idx as u32;
                        }
                        1 => {
                            c[0] = bit;
                            c[2] = r_idx as u32;
                        }
                        _ => {
                            c[0] = bit;
                            c[1] = r_idx as u32;
                        }
                    }
                    layer[cell_index(c)] = 1;
                }
            }
            Some(layer)
        });
        *out = greedy_mesh_by_cells(&cells.materials(), layers.each_ref().map(Option::as_deref), 0);
        sway_out.clear();
        return;
    }
    mesh_with_world_sway_skirts_into(cells, skirts, want_ao, sway_kinds, out, sway_out);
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
                    emit_quad(
                        &mut mesh,
                        face,
                        axis,
                        u,
                        v,
                        plane as u16,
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
/// Whether the box `[lo, lo + side]` inflated by `inflate` metres along every face is on the
/// inner side of every frustum plane (the CPU twin of `world_cull.wgsl`'s `box_visible`).
#[must_use]
pub fn visible_inflated(planes: &[[f32; 4]; 6], lo: [f32; 3], side: f32, inflate: f32) -> bool {
    planes.iter().all(|p| {
        let far = [0, 1, 2].map(|a| lo[a] + if p[a] > 0.0 { side + inflate } else { -inflate });
        p[0] * far[0] + p[1] * far[1] + p[2] * far[2] + p[3] >= 0.0
    })
}

/// Whether the axis-aligned box `[lo, lo + side]` is inside all six frustum planes.
#[must_use]
pub fn visible(planes: &[[f32; 4]; 6], lo: [f32; 3], side: f32) -> bool {
    visible_inflated(planes, lo, side, 0.0)
}

/// Inflates a brick's axis-aligned bounds `(lo, hi)` by visual-sway `amplitude` metres
/// (`sway.md` §4.2, `TASK-S6-34`), matching `inflate_brick_bounds` in `world_common.wgsl`.
#[must_use]
pub fn inflate_brick_bounds(lo: [f32; 3], hi: [f32; 3], amplitude: f32) -> ([f32; 3], [f32; 3]) {
    let pad = amplitude.max(0.0);
    ([lo[0] - pad, lo[1] - pad, lo[2] - pad], [hi[0] + pad, hi[1] + pad, hi[2] + pad])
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

/// One GPU slot (`0..MAX_WORLD_SLOTS`) shared by `world_render.wgsl` and `world_cull.wgsl`:
/// camera-relative lower and upper box corners in `f32` (computed in `f64` on CPU so adjacent
/// chunks and coarse bricks share bit-exact boundary vertices with zero `f32` ULP drift), cell
/// pitch `pitch * 2^level`, LOD `level`, region/item `tag`, `whole` flag, and stable brick hash.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct GpuSlot {
    lo_cell: [f32; 4],
    hi_pad: [f32; 4],
    info: [u32; 4],
}

/// Stable 32-bit hash of a `(level, key)` brick or chunk for world-locked seam dithering, and the
/// seed of its cells' colour jitter (`voxel_colour.wgsl`, TASK-S21-05), so public for the GPU test
/// that holds the shader to its Rust twin.
#[inline]
#[must_use]
pub fn slot_brick_hash(level: u8, key: ChunkKey) -> u32 {
    (key.x as u32).wrapping_mul(0x9E37_79B9)
        ^ (key.y as u32).wrapping_mul(0x85EB_CA6B)
        ^ (key.z as u32).wrapping_mul(0xC2B2_AE35)
        ^ u32::from(level).wrapping_mul(0x27D4_EB2F)
}

/// What the world shaders read each frame (`struct World` in `world_render.wgsl`).
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct WorldUniform {
    pub(crate) view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    params: [f32; 4],
    /// Camera LOD centre relative to the target (xyz, metres); w: CDLOD morph view scale
    /// `κ · s / τ_eff` (`0.0` in orthographic views or when geomorph is disabled).
    seams: [f32; 4],
    /// x: fixed morph factor override when `y > 0.5`; y: `1.0` when [`WorldGpu::fixed_morph`] is
    /// set, else `0.0`; z, w: unused (`0.0`).
    band: [f32; 4],
    /// x: quad draw end (`0..x` are `QuadArena` draws); y: total draw count (`x..y` are
    /// `SurfaceArena` draws); z: `1` to expose buried brick boundary faces; w: packed emitter-splat
    /// viewport `width | (height << 16)`.
    draws: [u32; 4],
    /// x: `1` to force `m = 0` on `2:1` boundary faces (`LT-6` seam-crack control);
    /// y: `1` to leave negative-axis quad faces CW (`WL-M2` control);
    /// z, w: viewport width and height in pixels (`thin_face_offset`).
    tests: [u32; 4],
    /// The pane's look (TASK-S21-01, `ao.wgsl`): x the ambient-occlusion strength, 0 for none;
    /// y: 1 for the test control that never flips an AO quad's cut.
    look: [f32; 4],
    /// The beauty look's daylight layer ([`crate::daylight::Daylight::uniform`]); all zero in the
    /// data look.
    daylight: [[f32; 4]; 6],
    /// x: 1 to vary each cell's colour by its material's rule (TASK-S21-05, `voxel_colour.wgsl`);
    /// y: the target's height above the world's origin plane, metres; z, w: 0.
    colour: [f32; 4],
    /// Visual-only wind sway uniforms (`sway.wgsl`, `TASK-S6-34`), all zero in the data look.
    wind: [[f32; 4]; 3],
    /// Ground wetness BRDF (`rain.rs`, `TASK-S21-39`), all zero when dry or in the data look.
    rain: [f32; 4],
    /// Wrapped camera origin `(origin.x % 256, origin.y % 256, origin.z, 0)` for world-locked
    /// per-vertex colour gradients (`voxel_colour.wgsl`), preserving `f32` precision at any world scale.
    origin_mod: [f32; 4],
}

/// One brick or chunk of a frame's dump (`WorldGpu::dump_frame`): where it is (`lo`, `side`: the
/// shader's view-relative space, metres) and how the frame treated it.
#[derive(Clone, Debug, PartialEq)]
pub struct DumpItem {
    /// `C` a drawn level-0 chunk, `B` a brick the GPU holds, `U` an item wanted and not ready.
    pub kind: char,
    /// The level (0 for a chunk).
    pub level: u8,
    /// The key at that level.
    pub key: ChunkKey,
    /// The brick's low corner in view-relative metres.
    pub lo: [f32; 3],
    /// The brick's side in metres.
    pub side: f32,
    /// Bricks: wanted this frame (`selected`).
    pub selected: bool,
    /// Bricks: in the draw order (`order`), so drawn if `quads > 0`.
    pub in_order: bool,
    /// Bricks: the band mode, as `Debug` says it.
    pub mode: String,
    /// Quads of its mesh (`None`: no mesh yet).
    pub quads: Option<u32>,
    /// Bricks: the octant mask the shader reads.
    pub octants: u32,
}

/// What a frame drew, for `WorldGpu::dump_frame`: the camera and every item of the draw lists.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameDump {
    /// The shader's `view_proj` (columns, Reversed-Z).
    pub view_proj: [[f32; 4]; 4],
    /// The items.
    pub items: Vec<DumpItem>,
}

impl FrameDump {
    /// The dump as text, one item a line, for a file a test can read back with
    /// [`FrameDump::from_text`].
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::from("V");
        for v in self.view_proj.iter().flatten() {
            out += &format!(" {v:e}");
        }
        out.push('\n');
        for i in &self.items {
            out += &format!(
                "{} {} {} {} {} {:e} {:e} {:e} {:e} {} {} {} {} {}\n",
                i.kind,
                i.level,
                i.key.x,
                i.key.y,
                i.key.z,
                i.lo[0],
                i.lo[1],
                i.lo[2],
                i.side,
                u8::from(i.selected),
                u8::from(i.in_order),
                i.mode,
                i.quads.map_or(-1, i64::from),
                i.octants,
            );
        }
        out
    }

    /// The inverse of [`FrameDump::to_text`]; `None` if a line does not parse.
    #[must_use]
    pub fn from_text(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let first = lines.next()?.strip_prefix("V ")?;
        let v: Vec<f32> = first.split(' ').map(str::parse).collect::<Result<_, _>>().ok()?;
        let mut view_proj = [[0f32; 4]; 4];
        for (n, x) in v.iter().take(16).enumerate() {
            view_proj[n / 4][n % 4] = *x;
        }
        let mut items = Vec::new();
        for line in lines {
            let f: Vec<&str> = line.split(' ').collect();
            if f.len() != 14 {
                return None;
            }
            let n = |i: usize| f[i].parse::<f32>().ok();
            let b = |i: usize| f[i] == "1";
            let quads = f[12].parse::<i64>().ok()?;
            items.push(DumpItem {
                kind: f[0].chars().next()?,
                level: f[1].parse().ok()?,
                key: ChunkKey::new(f[2].parse().ok()?, f[3].parse().ok()?, f[4].parse().ok()?),
                lo: [n(5)?, n(6)?, n(7)?],
                side: n(8)?,
                selected: b(9),
                in_order: b(10),
                mode: f[11].to_string(),
                quads: u32::try_from(quads).ok(),
                octants: f[13].parse().ok()?,
            });
        }
        Some(Self { view_proj, items })
    }

    /// The items whose boxes the ray through the centre of pixel `(px, py)` of a `size` picture
    /// crosses, nearest entry first, with the ray parameter of the entry (0 at the near plane, 1
    /// at the far end of the ray). Reversed-Z: NDC depth 1 is the near plane. The ray goes
    /// through the pixel's centre; a face a fraction of a pixel wide is crossed by a neighbour's
    /// ray, so `margin` metres grow every box (use a few cells of the finest level).
    #[must_use]
    pub fn covering(&self, size: [u32; 2], px: u32, py: u32, margin: f32) -> Vec<(f64, &DumpItem)> {
        let ndc_x = (f64::from(px) + 0.5) / f64::from(size[0]) * 2.0 - 1.0;
        let ndc_y = 1.0 - (f64::from(py) + 0.5) / f64::from(size[1]) * 2.0;
        let m = self.view_proj.map(|c| c.map(f64::from));
        let Some(inverse) = invert_columns(m) else { return Vec::new() };
        let point = |z: f64| {
            let clip = [ndc_x, ndc_y, z, 1.0];
            let mut p = [0.0; 4];
            for (r, p) in p.iter_mut().enumerate() {
                *p = (0..4).map(|c| inverse[c][r] * clip[c]).sum();
            }
            [p[0] / p[3], p[1] / p[3], p[2] / p[3]]
        };
        let (a, b) = (point(1.0), point(1e-4));
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let mut hits = Vec::new();
        for item in &self.items {
            let (mut t0, mut t1) = (0.0f64, 1.0f64);
            let mut inside = true;
            for k in 0..3 {
                let lo = f64::from(item.lo[k] - margin);
                let hi = f64::from(item.lo[k] + item.side + margin);
                if d[k].abs() < 1e-12 {
                    inside &= a[k] >= lo && a[k] <= hi;
                } else {
                    let (u, v) = ((lo - a[k]) / d[k], (hi - a[k]) / d[k]);
                    t0 = t0.max(u.min(v));
                    t1 = t1.min(u.max(v));
                }
            }
            if inside && t0 <= t1 {
                hits.push((t0, item));
            }
        }
        hits.sort_by(|x, y| x.0.total_cmp(&y.0));
        hits
    }
}

/// The inverse of a 4 by 4 matrix given as columns (Gauss-Jordan, partial pivoting), as columns.
pub(crate) fn invert_columns(cols: [[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = cols[c][r];
        }
        a[r][4 + r] = 1.0;
    }
    for i in 0..4 {
        let pivot = (i..4).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        if a[pivot][i].abs() < 1e-300 {
            return None;
        }
        a.swap(i, pivot);
        let p = a[i][i];
        for v in &mut a[i] {
            *v /= p;
        }
        for r in 0..4 {
            if r != i {
                let f = a[r][i];
                for c in 0..8 {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
    }
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[c][r] = a[r][4 + c];
        }
    }
    Some(out)
}

/// Screen-space AABB padding (pixels) added before Hi-Z mip selection to cover tangential quad
/// padding (`8e-3..2e-2 * cell`) and `thin_face_offset` (`1.05 px`).
pub const HIZ_SCREEN_PAD_PX: f32 = 1.5;

const HIZ_FLAG_ENABLE: u32 = 1;
const HIZ_FLAG_BEHIND_NEAR_BYPASS: u32 = 2;
const HIZ_FLAG_OFFSCREEN_BYPASS: u32 = 4;
const HIZ_FLAG_ORTHO: u32 = 8;

/// Number of mip levels in the `R32Float` Hi-Z pyramid for a viewport of `size` (`[w, h]`),
/// reducing down to `1×1` at the coarsest mip.
#[must_use]
pub const fn hiz_mip_count(size: [u32; 2]) -> u32 {
    let w = if size[0] > 1 { size[0] } else { 1 };
    let h = if size[1] > 1 { size[1] } else { 1 };
    let max_dim = if w > h { w } else { h };
    if max_dim <= 1 { 1 } else { max_dim.ilog2() + 1 }
}

/// Dimensions `[width, height]` of mip `mip` in a Hi-Z pyramid whose mip `0` has `size` pixels.
#[must_use]
pub const fn hiz_mip_size(size: [u32; 2], mip: u32) -> [u32; 2] {
    if mip >= 32 {
        return [1, 1];
    }
    let base_w = if size[0] > 1 { size[0] } else { 1 };
    let base_h = if size[1] > 1 { size[1] } else { 1 };
    let w = base_w >> mip;
    let h = base_h >> mip;
    [if w < 1 { 1 } else { w }, if h < 1 { 1 } else { h }]
}

/// Pure CPU twin of `world_hiz.wgsl::cs_hiz_downsample`: reduces a `src_size` Reversed-Z min-depth
/// image by `2×` using conservative `min`, sampling `3` texels along any odd source axis on the
/// border texel (`2×2`, `3×2`, `2×3`, or `3×3`) so no far-depth border texel is ever dropped.
#[must_use]
pub fn hiz_downsample_cpu(src: &[f32], src_size: [u32; 2]) -> ([u32; 2], Vec<f32>) {
    let dst_size = hiz_mip_size(src_size, 1);
    let mut dst = vec![0.0f32; (dst_size[0] as usize) * (dst_size[1] as usize)];
    let max_x = (src_size[0] as usize).saturating_sub(1);
    let max_y = (src_size[1] as usize).saturating_sub(1);
    let at = |x: usize, y: usize| src[y * (src_size[0] as usize) + x];
    for dy in 0..dst_size[1] as usize {
        for dx in 0..dst_size[0] as usize {
            let sx0 = dx * 2;
            let sy0 = dy * 2;
            let sx1 = (sx0 + 1).min(max_x);
            let sy1 = (sy0 + 1).min(max_y);
            let mut d = at(sx0, sy0).min(at(sx1, sy0)).min(at(sx0, sy1).min(at(sx1, sy1)));
            let odd_x = (src_size[0] & 1) != 0 && (dx + 1 == dst_size[0] as usize) && (sx0 + 2 <= max_x);
            let odd_y = (src_size[1] & 1) != 0 && (dy + 1 == dst_size[1] as usize) && (sy0 + 2 <= max_y);
            if odd_x {
                let sx2 = sx0 + 2;
                d = d.min(at(sx2, sy0).min(at(sx2, sy1)));
            }
            if odd_y {
                let sy2 = sy0 + 2;
                d = d.min(at(sx0, sy2).min(at(sx1, sy2)));
            }
            if odd_x && odd_y {
                d = d.min(at(sx0 + 2, sy0 + 2));
            }
            dst[dy * (dst_size[0] as usize) + dx] = d;
        }
    }
    (dst_size, dst)
}

/// Pure CPU twin of the mip selection and `<= 2×2` footprint calculation in
/// `world_cull.wgsl::hiz_box_occluded` for mip-`0` integer bounds `[p0, p1]`.
#[must_use]
pub fn hiz_select_mip_and_footprint(
    p0: [i32; 2],
    p1: [i32; 2],
    mip0_size: [u32; 2],
) -> (u32, [i32; 2], [i32; 2]) {
    let max_mip = hiz_mip_count(mip0_size).saturating_sub(1);
    let span = ((p1[0] - p0[0]).max(p1[1] - p0[1]).max(0)) as u32;
    let mip = if span > 1 { 32 - (span - 1).leading_zeros() } else { 0 }.min(max_mip);
    let [mip_w, mip_h] = hiz_mip_size(mip0_size, mip);
    let t0 = [(p0[0] >> mip).min(mip_w as i32 - 1), (p0[1] >> mip).min(mip_h as i32 - 1)];
    let t1 = [(p1[0] >> mip).min(mip_w as i32 - 1), (p1[1] >> mip).min(mip_h as i32 - 1)];
    (mip, t0, t1)
}

/// Shifts a previous-frame `view_proj` matrix (operating on `prev_origin`-relative coordinates)
/// into `curr_origin`-relative coordinates in `f64` (`delta = curr_origin - prev_origin`), then
/// rounds to `f32` for GPU Hi-Z Phase-1 reprojection.
#[must_use]
pub fn shift_view_proj_to_origin(prev_vp: &Mat4, delta_origin: cav_core::Vec3) -> [[f32; 4]; 4] {
    let mut shifted = *prev_vp;
    for r in 0..4 {
        shifted.m[3][r] = prev_vp.m[0][r] * delta_origin.x
            + prev_vp.m[1][r] * delta_origin.y
            + prev_vp.m[2][r] * delta_origin.z
            + prev_vp.m[3][r];
    }
    shifted.to_f32()
}

/// GPU-recorded Two-Phase Hi-Z occlusion culling and cluster compaction telemetry read back from
/// `compact_indirect` (`TASK-S25-51`, `WL-O1`, `WL-O2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HizCullStats {
    /// Total draw slots submitted in the last draw.
    pub total_slots: u32,
    /// Slots passing the frustum cull in Phase 1.
    pub frustum_visible_slots: u32,
    /// Frustum-visible slots rejected by Phase-1 Hi-Z (queued for Phase-2 re-test).
    pub phase1_hiz_culled_slots: u32,
    /// Slots rescued in Phase 2 against the current-frame Phase-1 Hi-Z pyramid.
    pub phase2_rescued_slots: u32,
    /// Slots remaining occluded after Phase 2 (`phase1_hiz_culled - phase2_rescued`).
    pub occluded_culled_slots: u32,
    /// Compacted 64-item clusters emitted for Pass 1a.
    pub phase1_clusters: u32,
    /// Compacted 64-item clusters emitted for Pass 1b (rescued draws).
    pub phase2_clusters: u32,
}

/// Per-frame Hi-Z history and target dimensions passed by [`crate::renderer::Renderer`] into
/// [`WorldGpu`] prepare helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HizCullFrame {
    pub(crate) prev_view_proj: [[f32; 4]; 4],
    pub(crate) prev_hiz_size: [u32; 2],
    pub(crate) prev_hiz_valid: bool,
    pub(crate) prev_near: f32,
    pub(crate) curr_hiz_size: [u32; 2],
}

/// What the cull shader reads (`world_cull.wgsl::Cull`).
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct CullUniform {
    planes: [[f32; 4]; 6],
    counts: [u32; 4],
    prev_view_proj: [[f32; 4]; 4],
    curr_view_proj: [[f32; 4]; 4],
    prev_hiz: [u32; 4],
    curr_hiz: [u32; 4],
    hiz_params: [f32; 4],
}

/// One level-0 chunk's mesh on the GPU.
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
    /// Which of its six level-0 neighbours were drawn when it was made: re-meshed when that
    /// changes, so faces a same-level drawn neighbour buries are not drawn while LOD step rims
    /// stay sealed (`WL-M2`).
    around: [bool; 6],
    /// Whether it has ambient occlusion baked in ([`Mesh::ao`], TASK-S21-01): re-meshed when a pane's
    /// look wants AO and it has none.
    ao: bool,
    /// Sway-rule fingerprint for swaying materials in `source.palette` (`0` when rigid).
    sway_hash: u64,
    /// Active glow material bitmask this mesh's cached `glow_quads` were extracted against.
    glow_mask: [u64; 4],
    /// Packed `[word0, word1]` quads carrying glowing materials in this chunk.
    glow_quads: Vec<[u32; 2]>,
}

/// One coarse brick's (`level >= 1`) fallback cubic greedy mesh on the GPU (`TASK-S25-48`, `WL-M2`, `WL-M3`).
struct GpuBrick {
    slot: u32,
    buffers: Option<(crate::tracked::TrackedBuffer, crate::tracked::TrackedBuffer)>,
    block: Option<(u32, u8)>,
    quads: u32,
    count: u32,
    source: Arc<Brick>,
    around: [bool; 6],
    smeared: bool,
    cell_ref: bool,
    per_chunk: bool,
    /// As [`GpuMesh::ao`].
    ao: bool,
    /// As [`GpuMesh::sway_hash`].
    sway_hash: u64,
    /// Active glow material bitmask this brick's cached `glow_quads` were extracted against.
    glow_mask: [u64; 4],
    /// Packed `[word0, word1]` quads carrying glowing materials in this brick.
    glow_quads: Vec<[u32; 2]>,
}

/// One coarse brick's (`level >= 1`) smooth dual-contouring [`SurfaceMesh`] on the GPU
/// (`TASK-S25-57`, `TASK-S25-59`, `LT-6`).
struct GpuSurface {
    slot: u32,
    /// Per-item vertex (`48 B/vert`: 11 packed words + `slot`) and index (`u32`) buffers for
    /// [`WorldGpu::per_chunk_draw`].
    buffers: Option<(crate::tracked::TrackedBuffer, crate::tracked::TrackedBuffer)>,
    /// Allocated range `(vert_base, len)` in `surface_verts_buf` (`44 B/vert`).
    vert_block: Option<(u32, u32)>,
    /// Allocated range `(idx_base, len)` in `surface_indices_buf` (`4 B/index`).
    idx_block: Option<(u32, u32)>,
    /// Active index count (`0` when empty, `u32::MAX` before first upload).
    count: u32,
    source: Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>,
    /// Whether `vert_block` currently holds `source.pack_gpu()`.
    verts_uploaded: bool,
    /// `(coarse_face_mask, finer_face_mask, finer_27_mask, stitches_on, skirts_on, per_chunk)` of the active index list.
    index_key: (u8, u8, u32, bool, bool, bool),
}

/// Which layer of a neighbour across face `face` (face order) lies against the chunk: its first
/// along the face's axis on a + face, its last on a − face.
fn facing_layer(face: usize) -> u32 {
    if face % 2 == 1 { 0 } else { CHUNK_SIDE - 1 }
}

/// The six neighbours of a chunk, in face order (−x, +x, −y, +y, −z, +z).
const AROUND: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

/// Which of level-0 `key`'s six neighbours should occlude boundary faces (`WL-M2`):
/// only neighbours in `occluders` (drawn at level 0 in the current or synchronous batch), unless
/// a test fault overrides it.
fn around_l0(
    frame: &WorldFrame,
    occluders: &HashSet<ChunkKey>,
    key: ChunkKey,
    buried_drawn: bool,
    cull_undrawn_resident: bool,
) -> [bool; 6] {
    if buried_drawn {
        return [false; 6];
    }
    AROUND.map(|d| {
        let nb = ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
        if cull_undrawn_resident { frame.chunks.contains_key(&nb) } else { occluders.contains(&nb) }
    })
}

/// Level-0 chunks in `near` that already hold an up-to-date GPU mesh (or verified-empty entry).
fn ready_l0_keys(
    near: &[(ChunkKey, &Arc<ChunkCells>)],
    meshes: &HashMap<ChunkKey, GpuMesh>,
    empty: &HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])>,
) -> HashSet<ChunkKey> {
    near.iter()
        .filter_map(|&(key, cells)| {
            let ready = meshes.contains_key(&key)
                || empty.get(&key).is_some_and(|(made, _)| Arc::ptr_eq(made, cells));
            ready.then_some(key)
        })
        .collect()
}

/// True when an existing GPU mesh (or `empty` entry) for `key` has changed `cells` or culled a
/// boundary face (`around[f] == true`) against a neighbour that is not in `valid_l0` — meaning
/// drawing its old GPU mesh would expose a missing boundary wall (`WL-M2`).
fn is_unsealed_l0(
    meshes: &HashMap<ChunkKey, GpuMesh>,
    empty: &HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])>,
    key: ChunkKey,
    cells: &Arc<ChunkCells>,
    valid_l0: &HashSet<ChunkKey>,
    accept_stale_meshes: bool,
    cull_undrawn_resident: bool,
) -> bool {
    if accept_stale_meshes || cull_undrawn_resident {
        return false;
    }
    let has_missing_wall = |around: &[bool; 6]| {
        (0..6).any(|f| {
            around[f] && {
                let d = AROUND[f];
                let nb =
                    ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
                !valid_l0.contains(&nb)
            }
        })
    };
    match (meshes.get(&key), empty.get(&key)) {
        (Some(mesh), _) => !Arc::ptr_eq(&mesh.source, cells) || has_missing_wall(&mesh.around),
        (None, Some((made, then))) if Arc::ptr_eq(made, cells) => has_missing_wall(then),
        _ => false,
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn to_mesh_with<'f>(
    meshes: &HashMap<ChunkKey, GpuMesh>,
    empty: &HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])>,
    near: &[(ChunkKey, &'f Arc<ChunkCells>)],
    occluders: &HashSet<ChunkKey>,
    frame: &WorldFrame,
    eye: cav_core::Vec3,
    buried_drawn: bool,
    cull_undrawn_resident: bool,
    want_ao: bool,
) -> Vec<(bool, f64, ChunkKey, &'f Arc<ChunkCells>)> {
    to_mesh_with_sway(
        meshes,
        empty,
        near,
        occluders,
        frame,
        eye,
        buried_drawn,
        cull_undrawn_resident,
        want_ao,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
fn to_mesh_with_sway<'f>(
    meshes: &HashMap<ChunkKey, GpuMesh>,
    empty: &HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])>,
    near: &[(ChunkKey, &'f Arc<ChunkCells>)],
    occluders: &HashSet<ChunkKey>,
    frame: &WorldFrame,
    eye: cav_core::Vec3,
    buried_drawn: bool,
    cull_undrawn_resident: bool,
    want_ao: bool,
    sway_kinds: &[SwayKind],
) -> Vec<(bool, f64, ChunkKey, &'f Arc<ChunkCells>)> {
    let Some(grid) = frame.grid else { return Vec::new() };
    let mut todo: Vec<(bool, f64, ChunkKey, &'f Arc<ChunkCells>)> = near
        .iter()
        .filter_map(|&(key, cells)| {
            let now = around_l0(frame, occluders, key, buried_drawn, cull_undrawn_resident);
            let want_sway = sway_hash_for_palette(&cells.palette, sway_kinds);
            let stale = match (meshes.get(&key), empty.get(&key)) {
                (Some(mesh), _) => {
                    mesh.around != now
                        || !Arc::ptr_eq(&mesh.source, cells)
                        || (want_ao && !mesh.ao)
                        || mesh.sway_hash != want_sway
                }
                (None, Some((made, then))) if Arc::ptr_eq(made, cells) => *then != now,
                _ => false,
            };
            let missing = !meshes.contains_key(&key)
                && empty.get(&key).is_none_or(|(made, _)| !Arc::ptr_eq(made, cells));
            (missing || stale).then(|| (stale, (grid.chunk_box(key).centre() - eye).length(), key, cells))
        })
        .collect();
    todo.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
    todo
}

type StagedChunk = (Arc<ChunkCells>, [bool; 6], ChunkMeshData);
type ReadyChunk = (ChunkKey, Arc<ChunkCells>, [bool; 6], ChunkMeshData);

impl ChunkMeshData {
    fn quad_count(&self) -> u32 {
        match self {
            Self::Mesh { mesh, .. } => (mesh.indices.len() / 6) as u32,
            Self::Packed { quads, .. } => quads.len() as u32,
        }
    }

    fn vertex_count(&self) -> usize {
        (self.quad_count() as usize) * 4
    }

    const fn ao(&self) -> bool {
        match self {
            Self::Mesh { mesh, .. } => mesh.ao,
            Self::Packed { ao, .. } => *ao,
        }
    }
}

fn unpack_quads_to_mesh(quads: &[[u32; 2]], ao: bool, slot: u16) -> Mesh {
    let mut vertices = Vec::with_capacity(quads.len() * 4);
    let mut indices = Vec::with_capacity(quads.len() * 6);
    for (qi, &q) in quads.iter().enumerate() {
        let first = (qi * 4) as u32;
        vertices.extend(unpack_quad(q, slot));
        indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
    }
    Mesh { vertices, indices, ao }
}

/// Computes the maximal subset of `staged` whose `then[f] == true` neighbours all lie in
/// `ready_now ∪ promotable`, so background-meshed L0 waves commit atomically without ever drawing
/// an unbacked culled wall.
fn promotable_staged_keys(
    staged: &HashMap<ChunkKey, StagedChunk>,
    ready_now: &HashSet<ChunkKey>,
) -> Vec<ChunkKey> {
    let mut promotable: HashSet<ChunkKey> = staged.keys().copied().collect();
    loop {
        let before = promotable.len();
        let snap = promotable.clone();
        promotable.retain(|key| {
            let (_, then, _) = &staged[key];
            (0..6).all(|f| {
                if !then[f] {
                    return true;
                }
                let d = AROUND[f];
                let nb =
                    ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
                ready_now.contains(&nb) || snap.contains(&nb)
            })
        });
        if promotable.len() == before {
            break;
        }
    }
    let mut keys: Vec<ChunkKey> = promotable.into_iter().collect();
    keys.sort_unstable();
    keys
}

/// The pipelines of the world: made once per device with the renderer's (`TASK-S25-48`,
/// `TASK-S25-59`, `WL-M2`, `LT-8`).
#[derive(Debug)]
pub struct WorldPipelines {
    layout: wgpu::BindGroupLayout,
    /// Zeroed 4 KiB emitter palette bound at `@group(0) @binding(8)` in data-look / unlit draws.
    emitter_dummy: Arc<crate::tracked::TrackedBuffer>,
    /// Bind group 1 of the render pipelines: the light volume's fetch (`light_fetch.wgsl`).
    light_layout: wgpu::BindGroupLayout,
    /// What group 1 is when no light volume is set: `on = 0`, so nothing is read.
    light_dummy: wgpu::BindGroup,
    /// Bind group 2 of the render pipelines: aerial perspective (`aerial.wgsl`, `TASK-S21-29`).
    aerial_layout: wgpu::BindGroupLayout,
    /// What group 2 is when `aerial_perspective` is off (the data look): `on = 0`, nothing read.
    aerial_dummy: Arc<crate::aerial::AerialDummy>,
    /// Bind group 3 of the render pipelines: direct sun cast shadows (`sun_shadow.wgsl`, `TASK-S21-03`).
    sun_shadow_layout: wgpu::BindGroupLayout,
    /// What group 3 is when `sun_shadows` is off: `params.x = 0`, `0` shadow-volume bytes.
    sun_shadow_dummy: Arc<crate::sun_shadow::SunShadowDummy>,
    chunk: wgpu::RenderPipeline,
    quads: wgpu::RenderPipeline,
    quad_cluster_indices: Arc<crate::tracked::TrackedBuffer>,
    surface: wgpu::RenderPipeline,
    surface_chunk: wgpu::RenderPipeline,
    pub(crate) piece_group0_layout: wgpu::BindGroupLayout,
    pub(crate) piece: wgpu::RenderPipeline,
    cull_layout: wgpu::BindGroupLayout,
    dispatch_layout: wgpu::BindGroupLayout,
    hiz_cull_layout: wgpu::BindGroupLayout,
    _hiz_dummy_tex: Arc<crate::tracked::TrackedTexture>,
    hiz_dummy_group: wgpu::BindGroup,
    hiz_downsample_layouts: [wgpu::BindGroupLayout; 4],
    hiz_downsample_pipelines: [Arc<wgpu::ComputePipeline>; 4],
    hiz_resolve_msaa_layout: wgpu::BindGroupLayout,
    hiz_resolve_single_layout: wgpu::BindGroupLayout,
    hiz_resolve_msaa: Arc<wgpu::ComputePipeline>,
    hiz_resolve_single: Arc<wgpu::ComputePipeline>,
    hiz_stamp: crate::renderer::ResourceStamp,
    cull: Arc<wgpu::ComputePipeline>,
    cull_phase2: Arc<wgpu::ComputePipeline>,
    scan: Arc<wgpu::ComputePipeline>,
    scan_phase2: Arc<wgpu::ComputePipeline>,
    scatter: Arc<wgpu::ComputePipeline>,
    cull_mode: Option<wgpu::Face>,
    stencil_state: wgpu::StencilState,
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

/// Static `768 B` `Uint16` index buffer for one 64-quad cluster (`4` vertices/quad, `6` indices/quad):
/// `[0,1,2, 0,2,3, 4,5,6, 4,6,7, ...]`. Shared by `world` (`vs_quad`) and `rig` (`vs_rig`).
#[must_use]
pub const fn quad_cluster_index_array() -> [u16; 384] {
    let mut out = [0u16; 384];
    let mut q = 0usize;
    while q < 64 {
        let b = (q * 4) as u16;
        out[q * 6] = b;
        out[q * 6 + 1] = b + 1;
        out[q * 6 + 2] = b + 2;
        out[q * 6 + 3] = b;
        out[q * 6 + 4] = b + 2;
        out[q * 6 + 5] = b + 3;
        q += 1;
    }
    out
}

/// The tint of world level `level` ([`BANDS`]), linear light.
#[must_use]
pub const fn band_colour(level: u8) -> [f32; 3] {
    BANDS[(level % 8) as usize]
}

/// Half-width of the in-plane micro-skirt, in cells (`8e-3`): `pad_quad_tangent` in
/// `world_render.wgsl` moves each quad corner this far outwards along the quad's own plane, so
/// the `16.8` fixed-point snapping of a T-junction cannot open a crack. A test reads the WGSL
/// literal and checks it equals this constant, so the two cannot drift apart.
pub const TANGENT_PAD: f32 = 8.0e-3;

/// A quad thinner than this many pixels across (and at least [`THIN_LONG_MIN`] long) is widened to
/// it: `THIN_TARGET` in `world_render.wgsl` (a test reads the literal).
pub const THIN_TARGET: f32 = 1.05;
/// The shortest, in pixels, a thin quad is widened: `THIN_LONG_MIN` in the shader.
pub const THIN_LONG_MIN: f32 = 1.5;
/// The relative depth a widened quad is moved back, so a real surface beside it wins:
/// `THIN_PUSH` in the shader.
pub const THIN_PUSH: f32 = 5.0e-5;

/// The Rust twin of `thin_face_offset` in `world_render.wgsl`: the screen offset, pixels, of corner
/// `(cx, cy)` (`px[cx + 2 cy]`, the quad's four corners in pixels) that widens a quad seen nearly
/// edge-on to [`THIN_TARGET`] pixels across its long axis. A face nearly edge-on is thinner than a
/// pixel and can fall between the pixel centres, which leaves a hole where nothing is behind it
/// (a silhouette, a level's interface). Zero for a quad that is wide enough or too short.
#[must_use]
pub fn thin_face_offset(px: [[f32; 2]; 4], cx: u32, cy: u32) -> [f32; 2] {
    let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
    let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
    let eu = sub(px[1], px[0]);
    let ev = sub(px[2], px[0]);
    let mut long_axis = eu;
    if dot(ev, ev) > dot(long_axis, long_axis) {
        long_axis = ev;
    }
    let long_length = dot(long_axis, long_axis).sqrt();
    if long_length < THIN_LONG_MIN {
        return [0.0, 0.0];
    }
    let dir = [long_axis[0] / long_length, long_axis[1] / long_length];
    let perp = [-dir[1], dir[0]];
    let across = {
        let t: Vec<f32> = px.iter().map(|p| dot(*p, perp)).collect();
        t.iter().copied().fold(f32::MIN, f32::max) - t.iter().copied().fold(f32::MAX, f32::min)
    };
    if across >= THIN_TARGET {
        return [0.0, 0.0];
    }
    let mid = |a: [f32; 2], b: [f32; 2]| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    let u_long = dot(eu, eu) >= dot(ev, ev);
    let gap = if u_long {
        sub(mid(px[2], px[3]), mid(px[0], px[1]))
    } else {
        sub(mid(px[1], px[3]), mid(px[0], px[2]))
    };
    let mut side = if u_long { cy as f32 * 2.0 - 1.0 } else { cx as f32 * 2.0 - 1.0 };
    if dot(gap, perp) < 0.0 {
        side = -side;
    }
    let k = side * 0.5 * (THIN_TARGET - across);
    [perp[0] * k, perp[1] * k]
}

/// Writes `vertex.attributes[2]` of the four corners of one quad of a [`greedy_mesh`] mesh: bit 0
/// is set where the corner lies at the larger `u` of the quad, bit 1 where it lies at the larger
/// `v` (`u`, `v` the two axes after the face's own, in cyclic order). `vs_chunk` reads it to push
/// each corner out by [`TANGENT_PAD`]; `vs_quad` derives the same bits from the packed quad. The
/// per-chunk path (`make_buffers`) and the tests both call this one function.
pub fn set_corner_bits(quad: &mut [ChunkVertex]) {
    let face = quad[0].attributes[0];
    let axis = usize::from(face / 2);
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let (u0, v0) = (quad[0].cell[u], quad[0].cell[v]);
    for vertex in quad {
        vertex.attributes[2] = u8::from(vertex.cell[u] > u0) | (u8::from(vertex.cell[v] > v0) << 1);
    }
}

/// The unified world render module's WGSL source: `world_render.wgsl` (`0` `frag_depth`, `0`
/// ray-marched brick shaders, so no `world_common.wgsl` march helpers) plus the light volume's
/// fetch (bind group 1, `light_fetch.wgsl`).
#[must_use]
pub fn render_source() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        include_str!("world_render.wgsl"),
        include_str!("ao.wgsl"),
        include_str!("tone.wgsl"),
        include_str!("daylight.wgsl"),
        crate::light_volume::fetch_source(),
        include_str!("voxel_colour.wgsl"),
        crate::aerial::fetch_source(),
        crate::sun_shadow::fetch_source(),
        crate::clouds::shadow_source(),
        crate::emitter_splat::world_fetch_source(),
        include_str!("sway.wgsl"),
    )
}

/// The parity kernel's source: the march in a compute shader.
#[must_use]
pub fn march_source() -> String {
    format!("{}\n{}", include_str!("world_march.wgsl"), include_str!("world_common.wgsl"))
}

impl WorldPipelines {
    pub(crate) const fn hiz_cull_layout(&self) -> &wgpu::BindGroupLayout {
        &self.hiz_cull_layout
    }

    pub(crate) const fn hiz_dummy_group(&self) -> &wgpu::BindGroup {
        &self.hiz_dummy_group
    }

    pub(crate) fn hiz_downsample_layout(&self, mips: usize) -> &wgpu::BindGroupLayout {
        &self.hiz_downsample_layouts[mips - 1]
    }

    pub(crate) fn hiz_downsample(&self, mips: usize) -> &wgpu::ComputePipeline {
        &self.hiz_downsample_pipelines[mips - 1]
    }

    pub(crate) const fn hiz_resolve_msaa_layout(&self) -> &wgpu::BindGroupLayout {
        &self.hiz_resolve_msaa_layout
    }

    pub(crate) const fn hiz_resolve_single_layout(&self) -> &wgpu::BindGroupLayout {
        &self.hiz_resolve_single_layout
    }

    pub(crate) fn hiz_resolve_msaa(&self) -> &wgpu::ComputePipeline {
        &self.hiz_resolve_msaa
    }

    pub(crate) fn hiz_resolve_single(&self) -> &wgpu::ComputePipeline {
        &self.hiz_resolve_single
    }

    pub(crate) const fn hiz_stamp(&self) -> &crate::renderer::ResourceStamp {
        &self.hiz_stamp
    }

    /// Hardware face-culling mode configured on all world quad, chunk, and smooth-surface pipelines
    /// (`WL-M2`).
    #[must_use]
    pub const fn world_cull_mode(&self) -> Option<wgpu::Face> {
        self.cull_mode
    }

    /// Stencil state configured on all world render pipelines (`LT-8`).
    #[must_use]
    pub const fn world_stencil_state(&self) -> &wgpu::StencilState {
        &self.stencil_state
    }

    /// Default no-op stencil state used by every world render pipeline (`LT-8`): zero stencil reads,
    /// zero stencil writes, `CompareFunction::Always`, `StencilOperation::Keep`.
    #[must_use]
    pub const fn world_noop_stencil() -> wgpu::StencilState {
        let ignore = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Keep,
        };
        wgpu::StencilState { front: ignore, back: ignore, read_mask: 0, write_mask: 0 }
    }

    /// True when `stencil` performs zero stencil level-selection comparisons or stencil writes
    /// (`LT-8`).
    #[must_use]
    pub fn is_noop_stencil(stencil: &wgpu::StencilState) -> bool {
        let noop_face = |f: &wgpu::StencilFaceState| {
            f.compare == wgpu::CompareFunction::Always
                && f.fail_op == wgpu::StencilOperation::Keep
                && f.depth_fail_op == wgpu::StencilOperation::Keep
                && f.pass_op == wgpu::StencilOperation::Keep
        };
        stencil.read_mask == 0
            && stencil.write_mask == 0
            && noop_face(&stencil.front)
            && noop_face(&stencil.back)
    }

    /// The layout of bind group 1, which the light volume's fetch group must have.
    #[must_use]
    pub fn light_layout(&self) -> &wgpu::BindGroupLayout {
        &self.light_layout
    }

    /// The layout of bind group 2, which the aerial-perspective froxel group must have.
    #[must_use]
    pub fn aerial_layout(&self) -> &wgpu::BindGroupLayout {
        &self.aerial_layout
    }

    /// The off-state bind group (`on = 0`) for bind group 2 when aerial perspective is disabled.
    #[must_use]
    pub(crate) fn aerial_dummy_group(&self) -> &wgpu::BindGroup {
        &self.aerial_dummy.bind_group
    }

    /// The layout of bind group 3, which the direct sun and cloud shadow group must have.
    #[must_use]
    pub fn sun_shadow_layout(&self) -> &wgpu::BindGroupLayout {
        &self.sun_shadow_layout
    }

    /// Compiles the world's shaders for targets of `format`, `samples` samples and depth
    /// `depth`.
    #[must_use]
    pub fn new(gpu: &Gpu, format: wgpu::TextureFormat, samples: u32, depth: wgpu::TextureFormat) -> Self {
        Self::new_inner(gpu, format, samples, depth, None)
    }

    /// Compiles HDR-route world pipelines while sharing `@group(1..=3)` [`wgpu::BindGroupLayout`]
    /// handles (`light`, `aerial`, `sun_shadow`) from `shared` for strict WebGPU handle identity.
    #[must_use]
    pub(crate) fn new_sharing_layouts(
        &self,
        gpu: &Gpu,
        format: wgpu::TextureFormat,
        samples: u32,
        depth: wgpu::TextureFormat,
    ) -> Self {
        Self::new_inner(gpu, format, samples, depth, Some(self))
    }

    fn new_inner(
        gpu: &Gpu,
        format: wgpu::TextureFormat,
        samples: u32,
        depth: wgpu::TextureFormat,
        shared: Option<&Self>,
    ) -> Self {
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
                entry(6, uniform),
                entry(7, uniform),
                entry(8, uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: storage,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: storage,
                    count: None,
                },
            ],
        });
        let emitter_dummy = shared.map_or_else(
            || {
                cav_prof::count!(work, "gpu.buffers_created", 1);
                Arc::new(crate::tracked::buffer(
                    gpu,
                    crate::tracked::GpuMemoryKind::Globals,
                    "world emitter palette off",
                    256 * 16,
                    wgpu::BufferUsages::UNIFORM,
                ))
            },
            |s| Arc::clone(&s.emitter_dummy),
        );
        let light_layout =
            shared.map_or_else(|| crate::light_volume::fetch_layout(device), |s| s.light_layout.clone());
        let light_dummy = shared.map_or_else(
            || crate::light_volume::LightVolume::dummy_group(gpu, &light_layout),
            |s| s.light_dummy.clone(),
        );
        let aerial_layout =
            shared.map_or_else(|| crate::aerial::fetch_layout(device), |s| s.aerial_layout.clone());
        let aerial_dummy = shared.map_or_else(
            || Arc::new(crate::aerial::AerialDummy::new(gpu, &aerial_layout)),
            |s| Arc::clone(&s.aerial_dummy),
        );
        let sun_shadow_layout =
            shared.map_or_else(|| crate::sun_shadow::fetch_layout(device), |s| s.sun_shadow_layout.clone());
        let sun_shadow_dummy = shared.map_or_else(
            || Arc::new(crate::sun_shadow::SunShadowDummy::new(gpu, &sun_shadow_layout)),
            |s| Arc::clone(&s.sun_shadow_dummy),
        );
        let quad_cluster_indices = shared.map_or_else(
            || {
                cav_prof::count!(work, "gpu.buffers_created", 1);
                let indices = quad_cluster_index_array();
                Arc::new(crate::tracked::buffer_init(
                    gpu,
                    crate::tracked::GpuMemoryKind::Indirect,
                    "world quad cluster indices",
                    bytemuck::cast_slice(&indices),
                    wgpu::BufferUsages::INDEX,
                ))
            },
            |s| Arc::clone(&s.quad_cluster_indices),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world"),
            bind_group_layouts: &[
                Some(&layout),
                Some(&light_layout),
                Some(&aerial_layout),
                Some(&sun_shadow_layout),
            ],
            immediate_size: 0,
        });
        let stencil_state = Self::world_noop_stencil();
        let world_cull = Some(wgpu::Face::Back);
        let zero_bias = wgpu::DepthBiasState::default();
        let pipeline = |label: &str, vs: &str, fs: &str, buffer: Option<wgpu::VertexBufferLayout<'_>>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[buffer],
                },
                primitive: wgpu::PrimitiveState { cull_mode: world_cull, ..wgpu::PrimitiveState::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: stencil_state.clone(),
                    bias: zero_bias,
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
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
        let surface_vertex_attributes = wgpu::vertex_attr_array![0 => Uint32x4, 1 => Uint32x4, 2 => Uint32x4];
        let surface_vertices = || wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &surface_vertex_attributes,
        };
        let chunk = pipeline("world chunks", "vs_chunk", "fs_chunk", Some(vertices()));
        let quads = pipeline("world quads", "vs_quad", "fs_chunk", None);
        let surface = pipeline("world smooth surfaces", "vs_surface", "fs_surface", None);
        let surface_chunk = pipeline(
            "world smooth surface chunks",
            "vs_surface_chunk",
            "fs_surface",
            Some(surface_vertices()),
        );
        let piece_group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world pieces uniform"),
            entries: &[entry(0, uniform)],
        });
        let piece_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world pieces"),
            bind_group_layouts: &[
                Some(&piece_group0_layout),
                Some(&light_layout),
                Some(&aerial_layout),
                Some(&sun_shadow_layout),
            ],
            immediate_size: 0,
        });
        let piece_vert_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32
        ];
        let piece_inst_attrs = wgpu::vertex_attr_array![
            4 => Float32x3,
            5 => Float32,
            6 => Float32x4,
            7 => Uint32
        ];
        let piece_vert_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<crate::pieces::PieceVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &piece_vert_attrs,
        };
        let piece_inst_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<crate::pieces::PieceInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &piece_inst_attrs,
        };
        let piece = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("world pieces"),
            layout: Some(&piece_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_piece"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(piece_vert_layout), Some(piece_inst_layout)],
            },
            primitive: wgpu::PrimitiveState { cull_mode: world_cull, ..wgpu::PrimitiveState::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: stencil_state.clone(),
                bias: zero_bias,
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_piece"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let (
            cull_layout,
            dispatch_layout,
            hiz_cull_layout,
            _hiz_dummy_tex,
            hiz_dummy_group,
            hiz_downsample_layouts,
            hiz_downsample_pipelines,
            hiz_resolve_msaa_layout,
            hiz_resolve_single_layout,
            hiz_resolve_msaa,
            hiz_resolve_single,
            hiz_stamp,
            cull,
            cull_phase2,
            scan,
            scan_phase2,
            scatter,
        ) = if let Some(s) = shared {
            (
                s.cull_layout.clone(),
                s.dispatch_layout.clone(),
                s.hiz_cull_layout.clone(),
                Arc::clone(&s._hiz_dummy_tex),
                s.hiz_dummy_group.clone(),
                s.hiz_downsample_layouts.clone(),
                s.hiz_downsample_pipelines.clone(),
                s.hiz_resolve_msaa_layout.clone(),
                s.hiz_resolve_single_layout.clone(),
                Arc::clone(&s.hiz_resolve_msaa),
                Arc::clone(&s.hiz_resolve_single),
                s.hiz_stamp.clone(),
                Arc::clone(&s.cull),
                Arc::clone(&s.cull_phase2),
                Arc::clone(&s.scan),
                Arc::clone(&s.scan_phase2),
                Arc::clone(&s.scatter),
            )
        } else {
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
            let storage_rw = wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            };
            let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("world cull"),
                entries: &[
                    compute(0, uniform),
                    compute(1, storage),
                    compute(2, storage),
                    compute(3, storage_rw),
                    compute(4, storage_rw),
                    compute(5, storage_rw),
                    compute(6, storage_rw),
                    compute(7, storage_rw),
                ],
            });
            let dispatch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("world cull dispatch"),
                entries: &[compute(0, storage_rw)],
            });
            let hiz_cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("world cull hiz"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
            let hiz_dummy_tex = Arc::new(crate::tracked::texture(
                gpu,
                crate::tracked::GpuMemoryKind::Targets,
                &wgpu::TextureDescriptor {
                    label: Some("world hiz dummy"),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
            ));
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: hiz_dummy_tex.raw(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &0.0f32.to_le_bytes(),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            let hiz_dummy_view = hiz_dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let hiz_dummy_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("world hiz dummy"),
                layout: &hiz_cull_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hiz_dummy_view),
                }],
            });
            let hiz_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("world hiz"),
                source: wgpu::ShaderSource::Wgsl(include_str!("world_hiz.wgsl").into()),
            });
            let dst_storage_entry = |binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::R32Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            };
            let src_mip_entry = wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            };
            let make_downsample_stage = |mips: usize, entry_point: &str| {
                let mut entries = vec![src_mip_entry, dst_storage_entry(1)];
                for extra in 1..mips {
                    entries.push(dst_storage_entry((3 + extra) as u32));
                }
                let bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(&format!("world hiz downsample {mips}")),
                    entries: &entries,
                });
                let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(&format!("world hiz downsample {mips}")),
                    bind_group_layouts: &[Some(&bg_layout)],
                    immediate_size: 0,
                });
                let pipeline = Arc::new(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("world hiz downsample {mips}")),
                    layout: Some(&pipe_layout),
                    module: &hiz_module,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }));
                (bg_layout, pipeline)
            };
            let (l1, p1) = make_downsample_stage(1, "cs_hiz_downsample");
            let (l2, p2) = make_downsample_stage(2, "cs_hiz_downsample_2");
            let (l3, p3) = make_downsample_stage(3, "cs_hiz_downsample_3");
            let (l4, p4) = make_downsample_stage(4, "cs_hiz_downsample_4");
            let hiz_downsample_layouts = [l1, l2, l3, l4];
            let hiz_downsample_pipelines = [p1, p2, p3, p4];
            let make_resolve_layout = |label, depth_binding, multisampled| {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::R32Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: depth_binding,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled,
                            },
                            count: None,
                        },
                    ],
                })
            };
            let hiz_resolve_msaa_layout = make_resolve_layout("world hiz resolve msaa", 2, true);
            let hiz_resolve_single_layout = make_resolve_layout("world hiz resolve single", 3, false);
            let make_resolve_pipe = |label, bg_layout: &wgpu::BindGroupLayout, entry| {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(bg_layout)],
                    immediate_size: 0,
                });
                Arc::new(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: &hiz_module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }))
            };
            let hiz_resolve_msaa =
                make_resolve_pipe("world hiz resolve msaa", &hiz_resolve_msaa_layout, "cs_hiz_resolve_msaa");
            let hiz_resolve_single = make_resolve_pipe(
                "world hiz resolve single",
                &hiz_resolve_single_layout,
                "cs_hiz_resolve_single",
            );
            let cull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("world cull"),
                bind_group_layouts: &[Some(&cull_layout), Some(&dispatch_layout), Some(&hiz_cull_layout)],
                immediate_size: 0,
            });
            let scan_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("world scan"),
                bind_group_layouts: &[Some(&cull_layout), Some(&dispatch_layout)],
                immediate_size: 0,
            });
            let scatter_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("world cull scatter"),
                bind_group_layouts: &[Some(&cull_layout)],
                immediate_size: 0,
            });
            let cull_compute = |label, layout: &wgpu::PipelineLayout, entry_point| {
                Arc::new(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &cull_module,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }))
            };
            let cull = cull_compute("world cull", &cull_pipeline_layout, "cs_cull");
            let cull_phase2 = cull_compute("world cull phase2", &cull_pipeline_layout, "cs_cull_phase2");
            let scan = cull_compute("world scan draws", &scan_pipeline_layout, "cs_scan_draws");
            let scan_phase2 =
                cull_compute("world scan draws phase2", &scan_pipeline_layout, "cs_scan_draws_phase2");
            let scatter =
                cull_compute("world scatter clusters", &scatter_pipeline_layout, "cs_scatter_clusters");
            (
                cull_layout,
                dispatch_layout,
                hiz_cull_layout,
                hiz_dummy_tex,
                hiz_dummy_group,
                hiz_downsample_layouts,
                hiz_downsample_pipelines,
                hiz_resolve_msaa_layout,
                hiz_resolve_single_layout,
                hiz_resolve_msaa,
                hiz_resolve_single,
                crate::renderer::ResourceStamp::new(),
                cull,
                cull_phase2,
                scan,
                scan_phase2,
                scatter,
            )
        };
        Self {
            layout,
            emitter_dummy,
            light_layout,
            light_dummy,
            aerial_layout,
            aerial_dummy,
            sun_shadow_layout,
            sun_shadow_dummy,
            chunk,
            quads,
            quad_cluster_indices,
            surface,
            surface_chunk,
            piece_group0_layout,
            piece,
            cull_layout,
            dispatch_layout,
            hiz_cull_layout,
            _hiz_dummy_tex,
            hiz_dummy_group,
            hiz_downsample_layouts,
            hiz_downsample_pipelines,
            hiz_resolve_msaa_layout,
            hiz_resolve_single_layout,
            hiz_resolve_msaa,
            hiz_resolve_single,
            hiz_stamp,
            cull,
            cull_phase2,
            scan,
            scan_phase2,
            scatter,
            cull_mode: world_cull,
            stencil_state,
        }
    }
}

type ChunkMap = std::collections::BTreeMap<ChunkKey, Arc<ChunkCells>>;
type BrickMap = std::collections::BTreeMap<(u8, ChunkKey), Arc<cav_core::voxel::world::Brick>>;
type ShadowChunkXyBuckets = FastHashMap<(i64, i64), Vec<(ChunkKey, Arc<ChunkCells>)>>;
type ShadowBrickXyBuckets = FastHashMap<(i64, i64), Vec<(ChunkKey, Arc<cav_core::voxel::world::Brick>)>>;

struct ShadowSpatialIndex {
    chunk_xy: ShadowChunkXyBuckets,
    chunk_set: FastHashSet<ChunkKey>,
    brick_xy_by_level: Vec<ShadowBrickXyBuckets>,
    brick_sets: Vec<FastHashSet<ChunkKey>>,
    has_finer: FastHashSet<(u8, ChunkKey)>,
    max_brick_level: u8,
}

impl ShadowSpatialIndex {
    fn build(chunks: &ChunkMap, bricks: &BrickMap) -> Self {
        let max_brick_level = bricks.keys().next_back().map_or(0, |&(l, _)| l);
        let mut chunk_xy = ShadowChunkXyBuckets::default();
        let mut chunk_set = FastHashSet::default();
        chunk_set.reserve(chunks.len());
        let mut has_finer = FastHashSet::default();
        if max_brick_level > 0 {
            has_finer.reserve(chunks.len() + bricks.len());
        }
        for (&ck, cells) in chunks {
            chunk_set.insert(ck);
            chunk_xy.entry((ck.x, ck.y)).or_default().push((ck, Arc::clone(cells)));
            for lvl in 1..=max_brick_level {
                has_finer.insert((lvl, cav_sim::world::clipmap::ancestor(0, ck, lvl)));
            }
        }
        let n_levels = usize::from(max_brick_level) + 1;
        let mut brick_xy_by_level: Vec<ShadowBrickXyBuckets> =
            (0..n_levels).map(|_| ShadowBrickXyBuckets::default()).collect();
        let mut brick_sets: Vec<FastHashSet<ChunkKey>> =
            (0..n_levels).map(|_| FastHashSet::default()).collect();
        for (&(lvl, bk), brick) in bricks {
            if lvl == 0 || lvl > max_brick_level {
                continue;
            }
            brick_sets[usize::from(lvl)].insert(bk);
            brick_xy_by_level[usize::from(lvl)]
                .entry((bk.x, bk.y))
                .or_default()
                .push((bk, Arc::clone(brick)));
            for anc_l in (lvl + 1)..=max_brick_level {
                has_finer.insert((anc_l, cav_sim::world::clipmap::ancestor(lvl, bk, anc_l)));
            }
        }
        Self { chunk_xy, chunk_set, brick_xy_by_level, brick_sets, has_finer, max_brick_level }
    }
}

#[derive(Default)]
struct ShadowOccupancy {
    chunks: Arc<ChunkMap>,
    bricks: Arc<BrickMap>,
    spatial: std::sync::OnceLock<ShadowSpatialIndex>,
}

impl ShadowOccupancy {
    fn new(chunks: Arc<ChunkMap>, bricks: Arc<BrickMap>) -> Self {
        Self { chunks, bricks, spatial: std::sync::OnceLock::new() }
    }

    fn spatial(&self) -> &ShadowSpatialIndex {
        self.spatial.get_or_init(|| ShadowSpatialIndex::build(&self.chunks, &self.bricks))
    }
}

type ShadowOccupancyLock = Arc<std::sync::RwLock<Arc<ShadowOccupancy>>>;

fn empty_l0_keys(empty: &std::collections::HashSet<(u8, ChunkKey)>) -> std::collections::HashSet<ChunkKey> {
    empty.iter().filter_map(|&(lvl, key)| (lvl == 0).then_some(key)).collect()
}

struct AutoLightCpu {
    occ: ShadowOccupancyLock,
    occ_print: u64,
    last_occ_ptrs: Option<(usize, usize)>,
    glow_print: u64,
    spec_key: u64,
    last_spec: Option<Box<cav_sim::world::WorldSpec>>,
    known_empty_l0: std::collections::HashSet<ChunkKey>,
    empty_l0_journal_state: Option<(u64, u64, usize)>,
    full_world_tree: bool,
    last_frame_rev: Option<(u64, u64)>,
    sim_world: Option<Arc<cav_sim::world::World>>,
    emitter_tree: cav_sim::world::emitters::EmitterTree,
    light_params: cav_sim::world::light::LightParams,
}

enum AutoLightOccStep {
    NoBoxes,
    Overflow,
    Boxes {
        boxes: Vec<([i64; 3], [i64; 3])>,
        light_boxes: Vec<([i64; 3], [i64; 3])>,
        next_snapshot: Arc<ShadowOccupancy>,
        has_interactive_chunk_edit: bool,
        #[cfg_attr(not(test), allow(dead_code))]
        need_emitter_update: bool,
        updated_flat: Option<cav_sim::world::light::flat::FlatLight>,
    },
}

impl AutoLightCpu {
    fn sync_known_empty_l0(&mut self, frame: &WorldFrame, changed_keys: &[ChunkKey]) {
        let j = &frame.empty_l0_journal;
        if frame.revision != 0 && j.tracked_rev == frame.revision && j.tracked_len == frame.empty.len() {
            if let Some((w, epoch, cursor)) = self.empty_l0_journal_state
                && w == frame.world
                && epoch == j.epoch
                && cursor <= j.entries.len()
            {
                self.known_empty_l0.extend(j.entries[cursor..].iter().copied());
                for k in changed_keys {
                    if frame.chunks.contains_key(k) {
                        self.known_empty_l0.remove(k);
                    }
                }
                self.empty_l0_journal_state = Some((frame.world, j.epoch, j.entries.len()));
                return;
            }
            self.known_empty_l0.clear();
            self.known_empty_l0.extend(j.entries.iter().copied());
            self.empty_l0_journal_state = Some((frame.world, j.epoch, j.entries.len()));
            return;
        }
        self.known_empty_l0.clear();
        self.known_empty_l0.extend(frame.empty.iter().filter_map(|&(lvl, key)| (lvl == 0).then_some(key)));
        self.empty_l0_journal_state = None;
    }

    fn check_frame_changes(&mut self, frame: &WorldFrame) -> (bool, bool, u64, u64) {
        let occ_ptrs = (Arc::as_ptr(&frame.chunks) as usize, Arc::as_ptr(&frame.bricks) as usize);
        let res = if frame.revision != 0 && self.last_frame_rev == Some((frame.world, frame.revision)) {
            (false, false, self.occ_print, self.glow_print)
        } else {
            let (occ_changed, now_print) = if self.last_occ_ptrs == Some(occ_ptrs) {
                (false, self.occ_print)
            } else {
                let p = occupancy_fingerprint(&frame.chunks, &frame.bricks);
                (self.occ_print != p, p)
            };
            let glow_print = glow_fingerprint(&frame.glow);
            (occ_changed, self.glow_print != glow_print, now_print, glow_print)
        };
        self.last_frame_rev = (frame.revision != 0).then_some((frame.world, frame.revision));
        res
    }

    fn spec_hash_if_changed(&mut self, world_spec: &cav_sim::world::WorldSpec) -> Option<u64> {
        if self.last_spec.as_deref() == Some(world_spec) {
            return None;
        }
        let cur_spec_key = world_spec.full_spec_hash();
        if self.spec_key == cur_spec_key {
            self.last_spec = Some(Box::new(world_spec.clone()));
            None
        } else {
            Some(cur_spec_key)
        }
    }

    fn update_glow(
        &mut self,
        world_spec: &cav_sim::world::WorldSpec,
        frame: &WorldFrame,
        glow_print: u64,
    ) -> Result<Option<cav_sim::world::light::flat::FlatLight>, ()> {
        self.glow_print = glow_print;
        self.spec_key = world_spec.full_spec_hash();
        self.last_spec = Some(Box::new(world_spec.clone()));
        self.sync_known_empty_l0(frame, &[]);
        // Always rebuild `World` on glow/material changes (`WorldSpec::hash` omits appearance).
        let sim_world = Arc::new(cav_sim::world::World::new(world_spec));
        self.sim_world = Some(Arc::clone(&sim_world));
        match sim_world.build_flat_light_and_tree(self.light_params, Some(&frame.chunks)) {
            Ok(Some((tree, flat))) => {
                self.emitter_tree = tree;
                self.full_world_tree = true;
                Ok(Some(flat))
            }
            Ok(None) => {
                self.emitter_tree = cav_sim::world::emitters::EmitterTree::default();
                Ok(None)
            }
            Err(_) => Err(()),
        }
    }

    fn update_occupancy(
        &mut self,
        world_spec: &cav_sim::world::WorldSpec,
        frame: &WorldFrame,
        now_print: u64,
        glow_changed: bool,
        max_block_shift: u8,
    ) -> AutoLightOccStep {
        let prev_snapshot = Arc::clone(&self.occ.read().unwrap_or_else(std::sync::PoisonError::into_inner));
        let (changed_boxes, diff_keys) =
            diff_occupancy_voxel_boxes_with_keys(&prev_snapshot, &frame.chunks, &frame.bricks, 512);
        let next_spec_key = self.spec_hash_if_changed(world_spec);
        let spec_changed = next_spec_key.is_some();
        if let Some(cur_spec_key) = next_spec_key {
            self.spec_key = cur_spec_key;
            self.last_spec = Some(Box::new(world_spec.clone()));
            self.sim_world = None;
        }
        let is_chunk_edit = |k: &ChunkKey| -> bool {
            (prev_snapshot.chunks.contains_key(k)
                && (frame.chunks.contains_key(k) || frame.empty.contains(&(0, *k))))
                || (self.known_empty_l0.contains(k) && frame.chunks.contains_key(k))
        };
        let (changed_keys, has_chunk_edit) = if matches!(&changed_boxes, Some(b) if !b.is_empty()) {
            let has_edit = diff_keys.iter().any(is_chunk_edit);
            (diff_keys, has_edit)
        } else {
            (Vec::new(), false)
        };
        let next_snapshot =
            Arc::new(ShadowOccupancy::new(Arc::clone(&frame.chunks), Arc::clone(&frame.bricks)));
        if let Ok(mut guard) = self.occ.write() {
            *guard = Arc::clone(&next_snapshot);
        }
        self.occ_print = now_print;
        self.last_occ_ptrs = Some((Arc::as_ptr(&frame.chunks) as usize, Arc::as_ptr(&frame.bricks) as usize));
        let mut sync_changed_keys: Vec<ChunkKey> = Vec::new();
        let step = match changed_boxes {
            Some(boxes) if boxes.is_empty() => AutoLightOccStep::NoBoxes,
            None => AutoLightOccStep::Overflow,
            Some(boxes) => {
                let pad = (1i64 << max_block_shift.min(30)) + 2;
                let mut light_boxes = cav_sim::world::light::relight::dirty_boxes_from_tree_and_occ_boxes(
                    &self.emitter_tree,
                    self.light_params,
                    &boxes,
                    pad,
                    max_block_shift,
                );
                let need_emitter_update =
                    !self.full_world_tree || has_chunk_edit || spec_changed || self.emitter_tree.is_empty();
                let mut updated_flat = None;
                let mut emitter_updated = false;
                if !glow_changed && need_emitter_update {
                    // Collect 7-chunk neighbourhoods around changed chunks that hold or border
                    // emitters so cover/uncover edits across chunk borders stay exact (`T10`).
                    // When `emitter_tree` was built from the full `world_spec` (`full_world_tree`)
                    // and `world_spec` did not change, pure streaming arrivals/evictions were
                    // generated from the same `world_spec` and cannot alter `emitter_tree`.
                    let filter_to_edits =
                        self.full_world_tree && !spec_changed && !self.emitter_tree.is_empty();
                    let mut emitter_dirty_chunks = Vec::new();
                    for &k in &changed_keys {
                        if filter_to_edits && !is_chunk_edit(&k) {
                            continue;
                        }
                        let dirs =
                            [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
                        let has_local_glow =
                            frame.chunks.get(&k).is_some_and(|c| chunk_cells_has_glow(c, &frame.glow))
                                || prev_snapshot
                                    .chunks
                                    .get(&k)
                                    .is_some_and(|c| chunk_cells_has_glow(c, &frame.glow));
                        for d in dirs {
                            let nb = ChunkKey::new(k.x + d[0], k.y + d[1], k.z + d[2]);
                            if has_local_glow
                                || self.emitter_tree.get(cav_sim::world::octree::NodeKey::chunk(nb)).is_some()
                            {
                                emitter_dirty_chunks.push(nb);
                            }
                        }
                    }
                    emitter_dirty_chunks.sort_unstable();
                    emitter_dirty_chunks.dedup();
                    if !emitter_dirty_chunks.is_empty() {
                        let sim_world = self
                            .sim_world
                            .get_or_insert_with(|| Arc::new(cav_sim::world::World::new(world_spec)));
                        if self.emitter_tree.is_empty() {
                            if let Ok(Some((tree, flat))) =
                                sim_world.build_flat_light_and_tree(self.light_params, Some(&frame.chunks))
                            {
                                self.emitter_tree = tree;
                                emitter_updated = true;
                                let post_boxes =
                                    cav_sim::world::light::relight::dirty_boxes_from_tree_and_occ_boxes(
                                        &self.emitter_tree,
                                        self.light_params,
                                        &boxes,
                                        pad,
                                        max_block_shift,
                                    );
                                light_boxes.extend(post_boxes);
                                light_boxes =
                                    cav_sim::world::light::relight::coalesce_voxel_boxes(light_boxes, 32);
                                updated_flat = Some(flat);
                            }
                        } else {
                            let field = cav_sim::world::emitters::WorldEmitters::from_world_with_resident(
                                sim_world.as_ref(),
                                &frame.chunks,
                            );
                            if let Ok((next_tree, _)) = self.emitter_tree.update_chunks(
                                &field,
                                &emitter_dirty_chunks,
                                cav_sim::read::threads(),
                            ) {
                                self.emitter_tree = next_tree;
                                emitter_updated = true;
                                let post_boxes =
                                    cav_sim::world::light::relight::dirty_boxes_from_tree_and_occ_boxes(
                                        &self.emitter_tree,
                                        self.light_params,
                                        &boxes,
                                        pad,
                                        max_block_shift,
                                    );
                                light_boxes.extend(post_boxes);
                                light_boxes =
                                    cav_sim::world::light::relight::coalesce_voxel_boxes(light_boxes, 32);
                                if let Ok(scene) = cav_sim::world::light::LightScene::new(
                                    &field,
                                    &self.emitter_tree,
                                    None,
                                    self.light_params,
                                ) {
                                    updated_flat = Some(scene.flatten());
                                }
                            }
                        }
                    }
                }
                sync_changed_keys = changed_keys;
                let has_interactive_chunk_edit = has_chunk_edit || (spec_changed && emitter_updated);
                AutoLightOccStep::Boxes {
                    boxes,
                    light_boxes,
                    next_snapshot,
                    has_interactive_chunk_edit,
                    need_emitter_update,
                    updated_flat,
                }
            }
        };
        self.sync_known_empty_l0(frame, &sync_changed_keys);
        step
    }
}

struct AutoLightVolume {
    volume: crate::light_volume::LightVolume,
    cpu: AutoLightCpu,
    last_target: Option<[f64; 3]>,
    last_fade_tick: Option<web_time::Instant>,
}

/// Applies post-update `last_target` tracking and computes `auto_light_pending`. When
/// `waited == true` (backpressure skipped `clipmap.plan`), preserves `last_target` and keeps
/// `auto_light_pending == true` so settled camera moves are never dropped and `harvest()` keeps
/// polling until the in-flight readback lands.
fn finish_auto_light_target(
    last_target: &mut Option<[f64; 3]>,
    target_rel: [f64; 3],
    waited: bool,
    has_pending: bool,
    fade_active: bool,
) -> bool {
    if !waited {
        *last_target = Some(target_rel);
    }
    fade_active || waited || has_pending
}

#[cfg(test)]
fn diff_chunk_keys(prev: &ChunkMap, next: &ChunkMap) -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    let mut it_a = prev.iter().peekable();
    let mut it_b = next.iter().peekable();
    loop {
        match (it_a.peek(), it_b.peek()) {
            (None, None) => break,
            (Some(&(ka, _)), None) => {
                keys.push(*ka);
                it_a.next();
            }
            (None, Some(&(kb, _))) => {
                keys.push(*kb);
                it_b.next();
            }
            (Some(&(ka, ca)), Some(&(kb, cb))) => match ka.cmp(kb) {
                std::cmp::Ordering::Less => {
                    keys.push(*ka);
                    it_a.next();
                }
                std::cmp::Ordering::Greater => {
                    keys.push(*kb);
                    it_b.next();
                }
                std::cmp::Ordering::Equal => {
                    if !Arc::ptr_eq(ca, cb) {
                        keys.push(*ka);
                    }
                    it_a.next();
                    it_b.next();
                }
            },
        }
    }
    keys
}

fn chunk_cells_has_glow(cells: &ChunkCells, glow: &[[f32; 4]]) -> bool {
    cells.leaves.iter().any(|leaf| {
        if leaf.count == 0 {
            return false;
        }
        let mat = usize::from(cells.palette[usize::from(leaf.material)]);
        glow.get(mat).is_some_and(|g| g[3] >= 0.5 && (g[0] > 0.0 || g[1] > 0.0 || g[2] > 0.0))
    })
}

struct AutoLightUpdateOutcome {
    any_invalidated: bool,
    begin_fade: bool,
    step_fade_dt: Option<f64>,
}

struct PendingAutoLight {
    world: u64,
    begin_fade: bool,
    step_fade_dt: Option<f64>,
    update: Option<([f64; 3], Arc<ShadowOccupancy>, [i64; crate::light_volume::LEVELS])>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AutoLightPrepareMode {
    Complete,
    #[cfg(test)]
    InteractiveDirect,
    InteractiveDeferred,
}

impl AutoLightVolume {
    /// Incrementally updates shadow occupancy, emitter summaries, and `r_cut`-bounded clipmap
    /// dirty regions from streamed or edited `frame.chunks` / `frame.bricks`, avoiding full-clipmap
    /// rebuilds (`TASK-S21-13`).
    fn update_from_chunks(
        &mut self,
        gpu: &Gpu,
        world_spec: &cav_sim::world::WorldSpec,
        frame: &WorldFrame,
        complete: bool,
        defer_encoder: bool,
    ) -> AutoLightUpdateOutcome {
        let (occ_changed, glow_changed, now_print, glow_print) = self.cpu.check_frame_changes(frame);

        if !occ_changed && !glow_changed {
            let mut step_fade_dt = None;
            if complete {
                self.volume.settle_fade(gpu);
                self.last_fade_tick = None;
            } else if self.volume.relight_fade().is_active() {
                let now = web_time::Instant::now();
                let dt = self
                    .last_fade_tick
                    .map_or(1.0 / 60.0, |prev| now.duration_since(prev).as_secs_f64().clamp(0.0, 0.05));
                if defer_encoder {
                    step_fade_dt = Some(dt);
                } else {
                    self.volume.step_fade_lazy(gpu, dt);
                    self.last_fade_tick =
                        if self.volume.relight_fade().is_active() { Some(now) } else { None };
                }
            } else {
                self.last_fade_tick = None;
            }
            return AutoLightUpdateOutcome { any_invalidated: false, begin_fade: false, step_fade_dt };
        }

        let mut began_fade = false;
        if glow_changed {
            match self.cpu.update_glow(world_spec, frame, glow_print) {
                Ok(Some(flat)) => {
                    if !complete {
                        if !defer_encoder {
                            let mut encoder =
                                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("auto light glow fade begin"),
                                });
                            self.volume.begin_fade(gpu, &mut encoder);
                            gpu.queue.submit([encoder.finish()]);
                        }
                        self.last_fade_tick = Some(web_time::Instant::now());
                        began_fade = true;
                        let _ = self.volume.update_scene_incremental(gpu, &flat, &[]);
                        self.volume.invalidate_all();
                    } else {
                        let _ = self.volume.set_scene(gpu, &flat);
                    }
                }
                Ok(None) => {
                    let empty_flat = cav_sim::world::light::flat::FlatLight {
                        pitch: self.cpu.light_params.pitch,
                        epsilon: self.cpu.light_params.epsilon as f32,
                        max_nodes: self.cpu.light_params.max_nodes as u32,
                        nodes: Vec::new(),
                        faces: Vec::new(),
                        fault: 0,
                        roots: [[0, 0]; 3],
                    };
                    let _ = self.volume.set_scene(gpu, &empty_flat);
                }
                Err(()) => {}
            }
        }

        let mut any_invalidated = glow_changed;
        if occ_changed {
            let max_block_shift = u8::try_from(self.volume.outer_shift()).unwrap_or(u8::MAX);
            match self.cpu.update_occupancy(world_spec, frame, now_print, glow_changed, max_block_shift) {
                AutoLightOccStep::NoBoxes => {}
                AutoLightOccStep::Overflow => {
                    self.volume.invalidate_shadows();
                    any_invalidated = true;
                }
                AutoLightOccStep::Boxes {
                    boxes,
                    light_boxes,
                    next_snapshot,
                    has_interactive_chunk_edit,
                    need_emitter_update: _,
                    updated_flat,
                } => {
                    if let Some(flat) = updated_flat {
                        let _ = self.volume.update_scene_incremental(gpu, &flat, &[]);
                    }
                    if !complete && !began_fade && has_interactive_chunk_edit && !light_boxes.is_empty() {
                        if !defer_encoder {
                            let mut encoder =
                                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("auto light fade begin"),
                                });
                            self.volume.begin_fade(gpu, &mut encoder);
                            gpu.queue.submit([encoder.finish()]);
                        }
                        began_fade = true;
                        self.last_fade_tick = Some(web_time::Instant::now());
                    }
                    self.volume.invalidate_occupancy_with_block_filler(
                        &boxes,
                        &light_boxes,
                        |block_shift, b, grid| {
                            fill_shadow_block_grid_from_occupancy(&next_snapshot, block_shift, b, grid);
                        },
                    );
                    any_invalidated |= !light_boxes.is_empty();
                }
            }
        }
        if complete {
            self.volume.settle_fade(gpu);
            self.last_fade_tick = None;
        }
        AutoLightUpdateOutcome { any_invalidated, begin_fade: began_fade, step_fade_dt: None }
    }
}

enum AutoLightState {
    Empty,
    AwaitingEmissiveChunks { occ_print: u64, glow_print: u64, last_frame_rev: Option<(u64, u64)> },
    Active(Box<AutoLightVolume>),
}

/// Frame snapshot captured when an off-thread `AutoLightJob` begins so mid-flight glow or chunk
/// edits/arrivals before completion are reconciled in `AutoLightVolume::update_from_chunks`.
struct AutoLightLaunch {
    occ: ShadowOccupancyLock,
    occ_print: u64,
    occ_ptrs: (usize, usize),
    glow_print: u64,
    known_empty_l0: std::collections::HashSet<ChunkKey>,
    empty_l0_journal_state: Option<(u64, u64, usize)>,
    last_frame_rev: Option<(u64, u64)>,
}

impl AutoLightLaunch {
    fn from_frame(frame: &WorldFrame) -> Self {
        let occ = Arc::new(std::sync::RwLock::new(Arc::new(ShadowOccupancy::new(
            Arc::clone(&frame.chunks),
            Arc::clone(&frame.bricks),
        ))));
        let j = &frame.empty_l0_journal;
        let (known_empty_l0, empty_l0_journal_state) =
            if frame.revision != 0 && j.tracked_rev == frame.revision && j.tracked_len == frame.empty.len() {
                (j.entries.iter().copied().collect(), Some((frame.world, j.epoch, j.entries.len())))
            } else {
                (empty_l0_keys(&frame.empty), None)
            };
        Self {
            occ,
            occ_print: occupancy_fingerprint(&frame.chunks, &frame.bricks),
            occ_ptrs: (Arc::as_ptr(&frame.chunks) as usize, Arc::as_ptr(&frame.bricks) as usize),
            glow_print: glow_fingerprint(&frame.glow),
            known_empty_l0,
            empty_l0_journal_state,
            last_frame_rev: (frame.revision != 0).then_some((frame.world, frame.revision)),
        }
    }
}

struct AutoFloodVolume {
    volume: crate::light_flood::FloodLightVolume,
    occ: Arc<ShadowOccupancy>,
    occ_print: u64,
    glow_print: u64,
    last_frame_rev: Option<(u64, u64)>,
    last_target: Option<[f64; 3]>,
}

fn glow_fingerprint(glow: &[[f32; 4]]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for g in glow {
        for v in g {
            h ^= u64::from(v.to_bits());
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// The world's GPU copies: level-0 chunk meshes in [`QuadArena`] and `level >= 1` smooth
/// dual-contouring coarse surfaces in `SurfaceArena` (`TASK-S25-48`, `TASK-S25-57`, `TASK-S25-59`).
///
/// One is shared by every pane of a renderer: [`Self::notes`], [`Self::incomplete`] and
/// [`Self::marched`] describe the last pane prepared.
#[derive(Default)]
pub struct WorldGpu {
    /// The light volume's fetch group, when the frame has one ([`Self::set_light`]).
    light: Option<wgpu::BindGroup>,
    /// True when a caller attached `light` manually via [`Self::set_light`] /
    /// [`Self::set_light_volume`]; skips scene auto-light derivation.
    manual_light: bool,
    /// Lazily compiled & streamed scene [`crate::light_volume::LightVolume`] keyed by `frame.world`.
    auto_light: Option<(u64, AutoLightState)>,
    /// Precompiled [`crate::light_volume::LightVolumePipelines`] cached across scene loads so
    /// switching worlds never recompiles `light_volume.wgsl` / `light_fade.wgsl`.
    light_volume_pipelines: Option<Arc<crate::light_volume::LightVolumePipelines>>,
    /// In-flight off-thread `(World::new + build_flat_light_and_tree)` build for frame 0.
    auto_light_job: Option<auto_light_worker::AutoLightJob>,
    /// Launch-time occupancy/glow snapshot paired with [`Self::auto_light_job`].
    auto_light_launch: Option<AutoLightLaunch>,
    /// Whether interactive frames offload initial `AutoLightVolume` emitter-tree builds.
    background_auto_light: bool,
    /// Lazily allocated CPU incremental two-queue flood-fill volume (`EmissiveQuality::FloodFill`).
    auto_flood: Option<(u64, Box<AutoFloodVolume>)>,
    /// Failing-control toggle (`T15`) disabling the flood-fill removal queue so lamp removal
    /// leaves ghost light.
    add_only_flood_control: bool,
    /// True when the last `prepare_auto_light` left clipmap cells pending for the active world.
    auto_light_pending: bool,
    /// Pending GPU work for `AutoLightVolume` to fuse into the main frame `CommandEncoder`.
    pending_auto_light: Option<PendingAutoLight>,
    /// True once `encode_auto_light` recorded fills into the frame encoder awaiting `submitted()`.
    auto_light_needs_submit: bool,
    /// Analytic near-field emitter cores paired with `light` (`TASK-S21-23`).
    haze_cores: Vec<crate::haze::HazeCore>,
    /// World grid origin in metres for [`Self::haze_cores`] (`TASK-S21-23`).
    haze_grid_origin: cav_core::Vec3,
    /// Finest clipmap cell side in metres for [`Self::light`] (`TASK-S21-23`).
    haze_cell0_m: Option<f32>,
    caps: GpuCaps,
    world: u64,
    meshes: HashMap<ChunkKey, GpuMesh>,
    /// Chunks whose mesh is empty (buried whole), by what they were made from and which
    /// same-level drawn neighbours were present then.
    empty: HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])>,
    free_meshes: Vec<u32>,
    /// When a mesh cap stopped the meshing: a fingerprint of what was wanted then (the chunks
    /// to mesh, the vertices and slots in use) and the note said.
    full: Option<(u64, Vec<String>)>,
    /// How many level-0 chunk meshes have been made (for tests: a frame at a cap makes none).
    pub meshed: u64,
    /// How long the last prepare spent making meshes and their buffers, milliseconds (for the
    /// flythrough's trace).
    pub mesh_ms: f64,
    vertices: usize,
    bricks: HashMap<(u8, ChunkKey), GpuBrick>,
    surfaces: HashMap<(u8, ChunkKey), GpuSurface>,
    /// True while the glow palette buffer holds a frame's glow (TASK-S21-07): a frame with none
    /// then clears it once; a scene that never glows never writes it.
    glow_uploaded: bool,
    /// Hash of the colour palette currently uploaded to `Persistent::palette`.
    uploaded_palette_hash: Option<u64>,
    /// `(world, revision)` of the colour palette currently uploaded to `Persistent::palette`.
    uploaded_palette_rev: Option<(u64, u64)>,
    /// Hash of the glow palette currently uploaded to `Persistent::glow_palette`.
    uploaded_glow_hash: Option<u64>,
    /// `(world, revision, pre_exposure_bits)` of the glow palette currently uploaded.
    uploaded_glow_rev: Option<(u64, u64, u32)>,
    /// Hash of the colour rules currently uploaded to `Persistent::colour_rules`.
    uploaded_colour_rules_hash: Option<u64>,
    /// `(world, revision)` of the colour rules currently uploaded.
    uploaded_colour_rules_rev: Option<(u64, u64)>,
    /// Hash of the sway rules currently uploaded to `Persistent::sway_rules`.
    uploaded_sway_rules_hash: Option<u64>,
    free_bricks: Vec<u32>,
    /// The world's one buffer of quads ([`pack_quads`], [`MAX_WORLD_QUADS`]) and its blocks.
    arena: Option<crate::tracked::TrackedBuffer>,
    quads: QuadArena,
    /// Grow-on-demand smooth coarse surface vertex storage buffer (`44 B/vert`, `@binding(7)`).
    surface_verts_buf: Option<crate::tracked::TrackedBuffer>,
    surface_verts_cap: u32,
    surface_vert_arena: RangeArena,
    /// Grow-on-demand smooth coarse surface index storage buffer (`4 B/index`, `@binding(8)`).
    surface_indices_buf: Option<crate::tracked::TrackedBuffer>,
    surface_indices_cap: u32,
    surface_idx_arena: RangeArena,
    /// The buffers written each frame and their bind groups.
    persistent: Option<Persistent>,
    /// What the frame looked like when it last had nothing to mesh (a fingerprint of its resident
    /// chunks, its near set and the meshes held), and how many meshes have been let go.
    idle: Option<u64>,
    dropped: u64,
    /// True to draw each chunk and coarse brick from its own buffers with its own indirect draw,
    /// as S4 to S25-10 did: the reference of `gpu_the_world_draws_the_same_from_one_buffer`.
    pub per_chunk_draw: bool,
    /// True to build meshes with the cell-by-cell reference mesher (`greedy_mesh_by_cells`)
    /// instead of [`greedy_mesh_chunk`], for `gpu_wl_m1_bitwise_greedy_mesh_six_axis_views`.
    pub cell_mesher_reference: bool,
    /// True once any pane's look has asked for baked ambient occlusion (TASK-S21-01, `ao_mesh`).
    pub bake_ao: bool,
    /// True to cut every AO quad along its usual diagonal, never through its odd corner
    /// (`gpu_the_ao_is_symmetric_about_a_cube` control).
    pub ao_diagonal_unflipped: bool,
    /// What could not be drawn this frame, and why (at most a line each).
    pub notes: Vec<String>,
    /// User-visible light-volume notes/badges (e.g. far-emitter clip rule or fill/ray caps).
    pub light_notes: Vec<String>,
    /// Whether meshes wanted this frame were left for later frames ([`MAX_MESHES_PER_DRAW`]).
    pub incomplete: bool,
    /// Legacy ray-marched overdraw metric (`0.0` since `TASK-S25-48`).
    pub marched: f64,
    /// What the last frame drew of the world, by `(level, key)`.
    pub drawn: Vec<(u8, ChunkKey)>,
    /// Unique non-zero ID of this [`WorldGpu`] for claiming [`cav_sim::world::lod_view::GpuReady`].
    id: u64,
    /// Rule switches applied to every per-pane [`Handover`] on this [`WorldGpu`] (`TASK-S25-64`).
    handover_options: HandoverOptions,
    /// Per-pane renderer-side [`Handover`]s keyed by [`cav_sim::world::lod_view::GpuReady::stream_id`].
    handovers: std::collections::BTreeMap<u64, PaneHandover>,
    /// Monotonic counter of [`Self::prepare_handover`] calls for LRU bounding.
    prepare_seq: u64,
    /// Stream ID currently feeding [`Self::swap_log`] so multi-pane frames never interleave two
    /// distinct cameras' partitions into false swaps.
    swap_log_stream: Option<u64>,
    /// The numbers of the beauty look's daylight layer, used by any pane whose look has it.
    pub daylight: crate::daylight::Daylight,
    /// True while [`crate::renderer::Renderer`] prepares a pane drawn through the `Rgba16Float`
    /// HDR route (`TASK-S21-17`), deferring `neutral_tone` from `daylight.wgsl` to the final pass.
    pub(crate) hdr_linear: bool,
    /// Linear pre-exposure scale (`P = 2^e_p`, `0.0` defaults to `1.0`) applied to uploaded glow
    /// palettes and `light_irradiance` (`TASK-S21-40`).
    pub(crate) pre_exposure: f32,
    /// Active `< 6 px` emitter splat threshold in pixels (`0.0` disables splat exclusion, e.g. under
    /// `SplatControl::NoRule` or on the display route; `TASK-S21-20`).
    pub(crate) splat_threshold_px: f32,
    /// Shader uniform control code for `WorldUniform.colour.z` (`TASK-S21-20`).
    pub(crate) splat_control_code: f32,
    /// True when chunk/brick packed quads carry explicit per-cell glow scales in `word1 >> 24`
    /// (`false` on standard unscaled world meshes, where glowing materials emit at scale `1.0`).
    pub(crate) use_cell_glow_scale: bool,
    /// For tests (`AP-3` seam control in `gpu_aerial.rs`): true to bind the off `aerial_dummy`
    /// group on coarse-brick (`level >= 1`) runs while keeping aerial perspective on near `level == 0`
    /// chunk runs, reproducing the join seam of a build that forgot far-level aerial perspective.
    pub aerial_near_only: bool,
    /// When set, a frame makes at most this many level-0 meshes with no limit of time.
    pub meshes_a_frame: Option<usize>,
    /// True to take in a mesh made off the frame whatever its chunk and neighbours are now
    /// (`gpu_a_mesh_made_from_old_neighbours_is_made_again` control).
    pub accept_stale_meshes: bool,
    /// True to read every draw's quads or indices one item on in the arena buffer
    /// (`gpu_the_world_draws_the_same_from_one_buffer` control).
    pub draw_offsets_off_by_one: bool,
    /// True to force `m = 0.0` on `2:1` boundary vertices facing coarser neighbours (`LT-6` GPU
    /// T-junction seam-crack control).
    pub force_face_morph_zero: bool,
    /// True to omit `2:1` residual stitch triangles on smooth coarse surfaces (`LT-6` control).
    pub disable_coarse_stitches: bool,
    /// True to omit matter-clamped inward `L1 -> L0` transition skirts (`LT-6` GPU hole control).
    pub disable_finer_skirts: bool,
    /// Minimum coarse LOD level (`>= 1`) drawn via smooth Dual Contouring (`SurfaceArena`);
    /// levels below it draw via blocky greedy-meshed cubes (`QuadArena`).
    surface_min_level: SurfaceMinLevel,
    /// True to force `morph_scale = 0.0` so interior vertices snap at level swaps without CDLOD
    /// geomorph (`gpu_ring_seams_are_hidden` control).
    pub disable_geomorph: bool,
    /// Optional deterministic fixed morph override `m ∈ [0, 1]` for unpinned vertices in tests.
    pub fixed_morph: Option<f32>,
    /// Optional override for `w.seams.w` (`morph_scale`) when a test drives [`Self::prepare_list`]
    /// at a custom pixel-error threshold `τ`.
    pub morph_scale_override: Option<f32>,
    /// True to perturb `morph_scale` by `±4 %` on alternating frames (`LT-6` / still-camera
    /// single-variable temporal determinism failing control, `I2`).
    pub plant_temporal_morph_jitter: bool,
    /// True to scale visual sway displacement by `1 + level` on coarse LOD bricks (`TASK-S25-65`
    /// `LevelDependentSwayControl` failing control, `0.0` in production).
    pub level_dependent_sway_control: bool,
    jitter_phase: u32,
    /// True to draw faces a neighbouring brick buries (`gpu_no_lines_at_the_bricks_edges` control).
    pub buried_faces_drawn: bool,
    /// True to leave negative-axis (`-X`, `-Y`, `-Z`) faces clockwise in `vs_quad`, causing
    /// `Face::Back` to cull all negative-axis walls (`WL-M2` control).
    pub cw_negative_faces: bool,
    /// True to cull boundary faces against resident-but-undrawn chunks/bricks across LOD steps,
    /// leaking T-junction cracks (`WL-M2` control).
    pub cull_against_undrawn_resident: bool,
    /// For tests: true to record the next prepared frame's draw lists in [`WorldGpu::frame_dump`].
    pub dump_frame: bool,
    /// The last frame's draw lists, when [`WorldGpu::dump_frame`] was set for it.
    pub frame_dump: Option<FrameDump>,
    /// True to leave faces seen nearly edge-on as they are, thinner than a pixel (control of
    /// `thin_face_offset`: the holes `gpu_holes` found along a silhouette on the owner's GPU).
    pub thin_faces_unwidened: bool,
    /// True to mesh fallback cubic coarse bricks (`level >= 1`) from their `4×4×4` (`8³`-cell)
    /// sub-block material table (`brick.materials`) instead of exact per-cell `brick.cells` (`WL-M3` control).
    pub smear_coarse_subblock_materials: bool,
    /// True to disable Two-Phase Reversed-Z Hi-Z occlusion culling (falling back to frustum culling
    /// only, `TASK-S25-51`).
    pub hiz_culling_disabled: bool,
    /// Paired failing control (`WL-O2`): disables Phase-2 disocclusion rescue so Phase-1 Hi-Z
    /// rejections are never re-tested against the current-frame depth pyramid.
    pub hiz_disable_phase2_rescue: bool,
    /// Paired failing control (`WL-O2`): disables the Phase-1 `clip.w <= near` bypass on
    /// near-plane-straddling cluster AABBs.
    pub hiz_disable_behind_near_bypass: bool,
    /// Paired failing control (`WL-O2`): disables the Phase-1 off-screen UV bypass when a
    /// previous-frame projected AABB extends outside `[0, 1]^2`.
    pub hiz_disable_offscreen_bypass: bool,
    /// The swap log (`TASK-S25-55`, `TASK-S25-64`).
    pub swap_log: Option<Box<cav_sim::world::swap_log::SwapLog>>,
    /// Whether level-0 chunk meshes are made on threads of their own ([`WorldGpu::set_background`]).
    background: bool,
    /// Those threads (natively, when `background`).
    mesher: Option<mesher::Mesher>,
    /// For each in-flight background L0 job, which of its 6 neighbours were in `near_keys` when
    /// it was handed out (`gpu_a_mesh_made_from_old_neighbours_is_made_again`).
    sent_near: HashMap<ChunkKey, [bool; 6]>,
    /// In-flight off-thread coarse brick (`level >= 1`) meshing metadata.
    sent_bricks: HashMap<(u8, ChunkKey), SentBrickEntry>,
    /// Completed off-thread coarse brick meshes awaiting upload in `ensure_coarse_brick`.
    ready_bricks: HashMap<(u8, ChunkKey), ReadyBrickEntry>,
    /// Chunks whose worker mesh failed or was refused, keyed by `ChunkKey` and `Arc` identity so
    /// the frame loop never re-queues the same failing chunk indefinitely.
    refused_meshes: HashMap<ChunkKey, Arc<ChunkCells>>,
    /// Coarse bricks whose worker mesh failed or was refused, preventing infinite re-queueing.
    refused_bricks: HashMap<(u8, ChunkKey), Arc<Brick>>,
    /// Completed background L0 meshes waiting for same-wave `then[f] == true` partners before
    /// promoting together to `meshes` / `empty`.
    staged: HashMap<ChunkKey, StagedChunk>,
    /// Reusable CPU staging table for `Persistent::slots`, avoiding a `1.5 MiB` zeroed allocation
    /// on every `prepare_list` call.
    slots_buf: Vec<GpuSlot>,
    /// Lazily allocated 3-level coarse occupancy volume and uniform for direct sun cast shadows
    /// (`TASK-S21-03`). Remains `None` (`0` bytes allocated) until a shaded pane enables `sun_shadows`.
    sun_shadow: Option<crate::sun_shadow::SunShadowGpu>,
    /// Per-frame ray/step budget and test control knobs for direct sun cast shadows (`TASK-S21-03`).
    pub sun_shadow_budget: crate::sun_shadow::SunShadowBudget,
    /// Cached `@group(3)` bind group pairing sun-shadow, cloud-shadow, and piece-shadow resources.
    group3_cache: Option<(Group3Key, wgpu::BindGroup)>,
    /// Whether the current draw binds [`Self::group3_cache`] at `@group(3)`.
    active_group3: bool,
    /// Per-frame visual wind state (`sway.wgsl`, `TASK-S6-34`), zeroed in `LookSpec::data()`.
    wind_state: crate::sway::WindFrameState,
    /// Cached coarse far-field readiness key when all surfaces/bricks are allocated & uploaded.
    far_ready_key: Option<FarReadyKey>,
    /// Per-material visual sway rules (`cav_sim::materials::sway_rules`), uploaded when active.
    sway_rules: Vec<[f32; 4]>,
    /// Content hash of [`Self::sway_rules`].
    sway_rules_hash: u64,
    /// `(any_sway, raw_hash)` of the `MaterialSpec::sway` table passed to [`Self::sync_visual_sway_from_materials`].
    sway_materials_hash: Option<(bool, u64)>,
    /// Content hash of the raw `rules` slice last passed to [`Self::set_visual_sway`].
    raw_sway_rules_hash: Option<u64>,
    /// Cached maximum world sway vertex inflation amplitude in metres across [`Self::sway_rules`].
    max_sway_inflate: f32,
    /// Cached per-material [`SwayKind`] tags derived from [`Self::sway_rules`].
    sway_kinds: Arc<[SwayKind]>,
    /// Whether `Persistent::sway_rules` currently holds non-zero rows on the GPU.
    sway_rules_uploaded: bool,
    /// Ground wetness fraction in `[0, 1]` (`TASK-S21-39`), zero in `LookSpec::data()`.
    ground_wetness: f32,
    /// Test-only failing control (`RainControl::DryAlbedo`): keeps diffuse albedo dry (`1.0×`).
    rain_dry_control: bool,
    /// Lightweight `@group(0)` uniform buffer + bind group for `WorldPipelines::piece`.
    piece_uniform: Option<(crate::tracked::TrackedBuffer, wgpu::BindGroup)>,
    /// Cached L0-sealing and coarse-surface mask outputs for steady frames where nothing changed.
    seal_cache: Option<SealCache>,
    /// Incremented whenever any L0 mesh, coarse surface, or coarse brick state changes.
    seal_cache_epoch: u64,
    /// Cached `GpuReady` readiness set key `(seal_cache_epoch, per_chunk)` and set.
    ready_report_key: Option<ReadyReportKey>,
    ready_report_cache: Arc<std::collections::BTreeSet<(u8, ChunkKey)>>,
    /// Last `(frame.world, frame.revision)` processed by `prepare_handover_with_hiz` eviction.
    last_evict_rev: Option<(u64, u64)>,
    /// True when a handover stream was removed/evicted since the last eviction sweep.
    handover_evict_dirty: bool,
    /// Mirrors of the uploaded `Persistent::slots` (L0 & brick ranges) and `Persistent::draws`
    /// slices so steady/orbit frames skip redundant multi-hundred-KB GPU buffer writes.
    uploaded_mesh_slots: Vec<GpuSlot>,
    uploaded_brick_slots: Vec<GpuSlot>,
    uploaded_draws: Vec<[u32; 4]>,
    /// Reusable per-frame collections for `prepare_handover` and `prepare_list`.
    scratch: PrepareScratch,
}

#[derive(Default)]
struct PrepareScratch {
    evict_meshes: Vec<ChunkKey>,
    evict_surfaces: Vec<(u8, ChunkKey)>,
    evict_bricks: Vec<(u8, ChunkKey)>,
    candidate_l0: HashSet<ChunkKey>,
    near_keys: HashSet<ChunkKey>,
    ready_now: HashSet<ChunkKey>,
    drawn_l0_before: HashSet<ChunkKey>,
    far_keys: Vec<(u8, ChunkKey)>,
    drawn_coarse_before: HashSet<(u8, ChunkKey)>,
    coarse_order: Vec<((u8, ChunkKey), f64)>,
    unseen: Vec<(u8, ChunkKey)>,
    partition_set: HashSet<(u8, ChunkKey)>,
    drawn_ready_coarse: HashSet<(u8, ChunkKey)>,
    draws: Vec<[u32; 4]>,
    drawn_tmp: Vec<(u8, ChunkKey)>,
    coarse_mesh_buf: Mesh,
    coarse_sway_buf: Vec<u8>,
    near_ptr: HashMap<ChunkKey, usize>,
    taken: HashSet<ChunkKey>,
    stale_sent: Vec<ChunkKey>,
    refused_notes: Vec<String>,
    batch_occluders: HashSet<ChunkKey>,
    drawn_set: HashSet<(u8, ChunkKey)>,
    drawn_l0_seal: HashSet<ChunkKey>,
    drawn_coarse_seal: HashSet<(u8, ChunkKey)>,
    has_finer_set: HashSet<(u8, ChunkKey)>,
    to_seal: Vec<(ChunkKey, Arc<ChunkCells>, [bool; 6])>,
    surface_masks: HashMap<(u8, ChunkKey), (u32, u32)>,
}

fn upload_diff_slice<T: Copy + bytemuck::Pod>(
    gpu: &Gpu,
    buf: &crate::tracked::TrackedBuffer,
    base_offset: u64,
    current: &[T],
    cached: &mut Vec<T>,
) -> u64 {
    if current.is_empty() {
        return 0;
    }
    if cached.len() == current.len() {
        let Some(first) =
            cached.iter().zip(current).position(|(a, b)| bytemuck::bytes_of(a) != bytemuck::bytes_of(b))
        else {
            return 0;
        };
        let last = cached
            .iter()
            .zip(current)
            .rposition(|(a, b)| bytemuck::bytes_of(a) != bytemuck::bytes_of(b))
            .expect("first mismatch implies last mismatch");
        let slice = &current[first..=last];
        let byte_off = base_offset + (first * size_of::<T>()) as u64;
        crate::tracked::write_buffer(gpu, buf, byte_off, bytemuck::cast_slice(slice));
        cached[first..=last].copy_from_slice(slice);
        std::mem::size_of_val(slice) as u64
    } else {
        crate::tracked::write_buffer(gpu, buf, base_offset, bytemuck::cast_slice(current));
        cached.clear();
        cached.extend_from_slice(current);
        std::mem::size_of_val(current) as u64
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SealCacheKey {
    stream_id: u64,
    world: u64,
    frame_fp: u64,
    frame_rev: u64,
    seal_epoch: u64,
    sway_rules_hash: u64,
    surface_min_level: u8,
    flags: u16,
    clean: bool,
}

#[derive(Default)]
struct SealCache {
    key: Option<SealCacheKey>,
    drawn: Vec<(u8, ChunkKey)>,
    drawn_l0: HashSet<ChunkKey>,
    surface_masks: HashMap<(u8, ChunkKey), (u32, u32)>,
}

fn frame_seal_fingerprint(frame: &WorldFrame) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = KeyHasher::default();
    frame.chunks.len().hash(&mut h);
    frame.surfaces.len().hash(&mut h);
    frame.bricks.len().hash(&mut h);
    frame.empty.len().hash(&mut h);
    frame.glow.len().hash(&mut h);
    for (&ck, c) in frame.chunks.iter() {
        ck.hash(&mut h);
        (Arc::as_ptr(c) as usize).hash(&mut h);
    }
    for (&(lvl, k), s) in &frame.surfaces {
        lvl.hash(&mut h);
        k.hash(&mut h);
        (Arc::as_ptr(s) as usize).hash(&mut h);
    }
    for (&(lvl, k), b) in frame.bricks.iter() {
        lvl.hash(&mut h);
        k.hash(&mut h);
        (Arc::as_ptr(b) as usize).hash(&mut h);
    }
    let mut empty_xor = 0u64;
    for &(l, k) in &frame.empty {
        let mut eh = KeyHasher::default();
        l.hash(&mut eh);
        k.hash(&mut eh);
        empty_xor ^= eh.finish();
    }
    empty_xor.hash(&mut h);
    for &g in &frame.glow {
        for f in g {
            f.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Group3Key {
    layout_addr: usize,
    sun_uniform_addr: usize,
    sun_occ_addr: usize,
    cloud_view_addr: usize,
    cloud_uniform_addr: usize,
    cloud_gen: u64,
    piece_uniform_addr: usize,
    piece_stamp_id: u64,
}

impl WorldDraw {
    /// The colour the pane is cleared to, linear light, when its look has the daylight layer.
    #[must_use]
    pub fn sky(&self, daylight: &crate::daylight::Daylight) -> Option<[f32; 3]> {
        self.daylight.then_some(daylight.horizon)
    }
}

impl std::fmt::Debug for WorldGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldGpu")
            .field("meshes", &self.meshes.len())
            .field("vertices", &self.vertices)
            .field("bricks", &self.bricks.len())
            .field("surfaces", &self.surfaces.len())
            .finish_non_exhaustive()
    }
}

/// One frame's world: what to cull and draw (the buffers that say it are the renderer's, written
/// for this frame: draw it before the next pane is prepared).
pub struct WorldDraw {
    /// Level-0 chunks drawn, in the order of their draws (`0..chunks.len()`).
    chunks: Vec<ChunkKey>,
    /// Every draw entry in `draws` / `indirect` (`(level, key)`), for `cs_cull` and `per_chunk_draw`.
    draw_items: Vec<(u8, ChunkKey)>,
    /// Level-0 chunk `QuadArena` runs.
    chunk_runs: Vec<Run>,
    /// Fallback cubic coarse brick `QuadArena` runs (`level >= 1` when `frame.surfaces` has no entry).
    brick_runs: Vec<Run>,
    /// Smooth dual-contouring coarse surface `SurfaceArena` runs (`level >= 1`, `TASK-S25-59`).
    surface_runs: Vec<SurfaceRun>,
    /// Whether the pane's look enables emissive surfaces (`crate::look::ResolvedLook::emitter_light`).
    emitter_light: bool,
    /// Whether the pane's look binds a light volume (`Off`/`GlowOnly` keep this false, `0 B` light VRAM).
    light_volume: bool,
    /// Whether the pane's look has the daylight layer (`crate::look::ResolvedLook::daylight`).
    daylight: bool,
    /// Whether the pane's look binds the direct sun cast-shadow occupancy volume (`TASK-S21-03`).
    pub(crate) sun_shadows: bool,
    /// Visible `[draw_idx, word0, word1, 0]` emitter quads for the compute splat pass (`TASK-S21-20`).
    pub(crate) emitter_quads: Vec<[u32; 4]>,
    /// Base splat uniform matching the world uniform for this draw (`TASK-S21-20`).
    pub(crate) splat_uniform: crate::emitter_splat::SplatUniform,
}

impl WorldDraw {
    /// Whether this draw list submits at least one chunk or coarse brick to `cs_cull`.
    #[must_use]
    pub fn has_items(&self) -> bool {
        !self.draw_items.is_empty()
    }
}

/// A contiguous run of `QuadArena` draws (`L0` chunks or fallback cubic coarse bricks).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Run {
    draws: std::ops::Range<usize>,
    quads: std::ops::Range<u32>,
}

/// A contiguous run of `SurfaceArena` draws (`level >= 1` smooth coarse surfaces).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SurfaceRun {
    draws: std::ops::Range<usize>,
    indices: std::ops::Range<u32>,
}

/// Checks whether Morton finest cell `key` inside `cells` is occupied (`O(log N)`).
fn chunk_cells_contains(cells: &ChunkCells, key: u32) -> bool {
    let at = cells.leaves.partition_point(|leaf| leaf.end() <= u64::from(key));
    cells.leaves.get(at).is_some_and(|leaf| leaf.key <= key)
}

#[cfg(test)]
const MAX_SHADOW_VOXELS: usize = 2_000_000;

type VoxelBoxList = Vec<([i64; 3], [i64; 3])>;

/// Fingerprints `frame.chunks` and `frame.bricks` by key + `Arc` pointer without allocating so we
/// avoid re-cloning on idle frames.
fn occupancy_fingerprint(chunks: &ChunkMap, bricks: &BrickMap) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (chunks.len() as u64) ^ ((bricks.len() as u64) << 32);
    for (k, c) in chunks {
        let kh = (k.x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k.y as u64).rotate_left(21)
            ^ (k.z as u64).rotate_left(42);
        h = (h ^ kh).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
        h = (h ^ (Arc::as_ptr(c) as usize as u64)).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
    }
    for (&(lvl, k), b) in bricks {
        let kh = (u64::from(lvl) << 56)
            ^ (k.x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k.y as u64).rotate_left(21)
            ^ (k.z as u64).rotate_left(42);
        h = (h ^ kh).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
        h = (h ^ (Arc::as_ptr(b) as usize as u64)).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
    }
    h
}

fn any_nonempty_brick_covers(bricks: &BrickMap, key: ChunkKey) -> bool {
    if bricks.is_empty() {
        return false;
    }
    let p = [key.x * 32, key.y * 32, key.z * 32];
    for lvl in 1u8..=cav_sim::world::clipmap::MAX_LEVELS {
        let span = 32i64 << lvl;
        let bk = ChunkKey::new(p[0].div_euclid(span), p[1].div_euclid(span), p[2].div_euclid(span));
        if bricks.get(&(lvl, bk)).is_some_and(|b| b.mask != 0) {
            return true;
        }
    }
    false
}

/// Collects finest-voxel `[lo, hi)` boxes whose shadow/solid occupancy changed between `prev` and
/// `next` snapshots, along with differing `L0` chunk keys in a single lockstep merge scan.
/// Returns `(None, Vec::new())` if more than `max_boxes` distinct boxes changed.
fn diff_occupancy_voxel_boxes_with_keys(
    prev: &ShadowOccupancy,
    next_chunks: &ChunkMap,
    next_bricks: &BrickMap,
    max_boxes: usize,
) -> (Option<VoxelBoxList>, Vec<ChunkKey>) {
    let mut boxes = Vec::new();
    let mut diff_keys = Vec::new();
    let mut push_box = |lo: [i64; 3], hi: [i64; 3]| -> bool {
        if boxes.len() >= max_boxes {
            return false;
        }
        boxes.push((lo, hi));
        true
    };

    // Merge scan over sorted ChunkMap.
    let mut it_a = prev.chunks.iter().peekable();
    let mut it_b = next_chunks.iter().peekable();
    loop {
        match (it_a.peek(), it_b.peek()) {
            (None, None) => break,
            (Some(&(ka, ca)), None) => {
                diff_keys.push(*ka);
                let empty_uncovered = ca.leaves.is_empty()
                    && !any_nonempty_brick_covers(&prev.bricks, *ka)
                    && !any_nonempty_brick_covers(next_bricks, *ka);
                if !empty_uncovered {
                    let vlo = [ka.x * 32, ka.y * 32, ka.z * 32];
                    if !push_box(vlo, [vlo[0] + 32, vlo[1] + 32, vlo[2] + 32]) {
                        return (None, Vec::new());
                    }
                }
                it_a.next();
            }
            (None, Some(&(kb, cb))) => {
                diff_keys.push(*kb);
                let empty_uncovered = cb.leaves.is_empty()
                    && !any_nonempty_brick_covers(&prev.bricks, *kb)
                    && !any_nonempty_brick_covers(next_bricks, *kb);
                if !empty_uncovered {
                    let vlo = [kb.x * 32, kb.y * 32, kb.z * 32];
                    if !push_box(vlo, [vlo[0] + 32, vlo[1] + 32, vlo[2] + 32]) {
                        return (None, Vec::new());
                    }
                }
                it_b.next();
            }
            (Some(&(ka, ca)), Some(&(kb, cb))) => match ka.cmp(kb) {
                std::cmp::Ordering::Less => {
                    diff_keys.push(*ka);
                    let empty_uncovered = ca.leaves.is_empty()
                        && !any_nonempty_brick_covers(&prev.bricks, *ka)
                        && !any_nonempty_brick_covers(next_bricks, *ka);
                    if !empty_uncovered {
                        let vlo = [ka.x * 32, ka.y * 32, ka.z * 32];
                        if !push_box(vlo, [vlo[0] + 32, vlo[1] + 32, vlo[2] + 32]) {
                            return (None, Vec::new());
                        }
                    }
                    it_a.next();
                }
                std::cmp::Ordering::Greater => {
                    diff_keys.push(*kb);
                    let empty_uncovered = cb.leaves.is_empty()
                        && !any_nonempty_brick_covers(&prev.bricks, *kb)
                        && !any_nonempty_brick_covers(next_bricks, *kb);
                    if !empty_uncovered {
                        let vlo = [kb.x * 32, kb.y * 32, kb.z * 32];
                        if !push_box(vlo, [vlo[0] + 32, vlo[1] + 32, vlo[2] + 32]) {
                            return (None, Vec::new());
                        }
                    }
                    it_b.next();
                }
                std::cmp::Ordering::Equal => {
                    if !Arc::ptr_eq(ca, cb) {
                        diff_keys.push(*ka);
                        if !(ca.leaves.is_empty() && cb.leaves.is_empty()) {
                            let vlo = [ka.x * 32, ka.y * 32, ka.z * 32];
                            if !push_box(vlo, [vlo[0] + 32, vlo[1] + 32, vlo[2] + 32]) {
                                return (None, Vec::new());
                            }
                        }
                    }
                    it_a.next();
                    it_b.next();
                }
            },
        }
    }

    // Merge scan over sorted BrickMap.
    let mut ba = prev.bricks.iter().peekable();
    let mut bb = next_bricks.iter().peekable();
    loop {
        match (ba.peek(), bb.peek()) {
            (None, None) => break,
            (Some(&(ka, b1)), None) => {
                if b1.mask != 0 {
                    let span = 32i64 << ka.0;
                    let vlo = [ka.1.x * span, ka.1.y * span, ka.1.z * span];
                    if !push_box(vlo, [vlo[0] + span, vlo[1] + span, vlo[2] + span]) {
                        return (None, Vec::new());
                    }
                }
                ba.next();
            }
            (None, Some(&(kb, b2))) => {
                if b2.mask != 0 {
                    let span = 32i64 << kb.0;
                    let vlo = [kb.1.x * span, kb.1.y * span, kb.1.z * span];
                    if !push_box(vlo, [vlo[0] + span, vlo[1] + span, vlo[2] + span]) {
                        return (None, Vec::new());
                    }
                }
                bb.next();
            }
            (Some(&(ka, b1)), Some(&(kb, b2))) => match ka.cmp(kb) {
                std::cmp::Ordering::Less => {
                    if b1.mask != 0 {
                        let span = 32i64 << ka.0;
                        let vlo = [ka.1.x * span, ka.1.y * span, ka.1.z * span];
                        if !push_box(vlo, [vlo[0] + span, vlo[1] + span, vlo[2] + span]) {
                            return (None, Vec::new());
                        }
                    }
                    ba.next();
                }
                std::cmp::Ordering::Greater => {
                    if b2.mask != 0 {
                        let span = 32i64 << kb.0;
                        let vlo = [kb.1.x * span, kb.1.y * span, kb.1.z * span];
                        if !push_box(vlo, [vlo[0] + span, vlo[1] + span, vlo[2] + span]) {
                            return (None, Vec::new());
                        }
                    }
                    bb.next();
                }
                std::cmp::Ordering::Equal => {
                    if !Arc::ptr_eq(b1, b2) && (b1.mask != 0 || b2.mask != 0) {
                        let span = 32i64 << ka.0;
                        let vlo = [ka.1.x * span, ka.1.y * span, ka.1.z * span];
                        if !push_box(vlo, [vlo[0] + span, vlo[1] + span, vlo[2] + span]) {
                            return (None, Vec::new());
                        }
                    }
                    ba.next();
                    bb.next();
                }
            },
        }
    }

    (Some(boxes), diff_keys)
}

fn diff_occupancy_voxel_boxes(
    prev: &ShadowOccupancy,
    next_chunks: &ChunkMap,
    next_bricks: &BrickMap,
    max_boxes: usize,
) -> Option<Vec<([i64; 3], [i64; 3])>> {
    diff_occupancy_voxel_boxes_with_keys(prev, next_chunks, next_bricks, max_boxes).0
}

/// Checks whether any brick in `bricks` covers finest voxel `p` (`L1..=L6`, finest first).
fn brick_cell_contains(
    bricks: &BrickMap,
    cached: &mut Option<(u8, ChunkKey, Arc<cav_core::voxel::world::Brick>)>,
    p: [i64; 3],
) -> bool {
    if let Some((lvl, bk, brick)) = cached.as_ref() {
        let scale = 1i64 << *lvl;
        let span = 32 * scale;
        if p.map(|c| c.div_euclid(span)) == [bk.x, bk.y, bk.z] {
            let local = p.map(|c| c.div_euclid(scale).rem_euclid(32) as u32);
            return brick.get(local);
        }
    }
    for lvl in 1u8..=cav_sim::world::clipmap::MAX_LEVELS {
        let scale = 1i64 << lvl;
        let span = 32 * scale;
        let bk = ChunkKey::new(p[0].div_euclid(span), p[1].div_euclid(span), p[2].div_euclid(span));
        if let Some(brick) = bricks.get(&(lvl, bk)) {
            let local = p.map(|c| c.div_euclid(scale).rem_euclid(32) as u32);
            let hit = brick.get(local);
            *cached = Some((lvl, bk, Arc::clone(brick)));
            return hit;
        }
    }
    false
}

/// Returns whether finest voxel `p` has a finer representation (`L0` chunk or finer brick `< level`)
/// already resident in `chunks` / `bricks`, so coarse brick fallback never duplicates finer data.
fn has_finer_resident(chunks: &ChunkMap, bricks: &BrickMap, level: u8, p: [i64; 3]) -> bool {
    let ck = ChunkKey::new(p[0].div_euclid(32), p[1].div_euclid(32), p[2].div_euclid(32));
    if chunks.contains_key(&ck) {
        return true;
    }
    for fl in 1..level {
        let fspan = 32i64 << fl;
        let fk = ChunkKey::new(p[0].div_euclid(fspan), p[1].div_euclid(fspan), p[2].div_euclid(fspan));
        if bricks.contains_key(&(fl, fk)) {
            return true;
        }
    }
    false
}

#[inline]
fn has_finer_resident_spatial(sp: &ShadowSpatialIndex, level: u8, p: [i64; 3]) -> bool {
    let ck = ChunkKey::new(p[0].div_euclid(32), p[1].div_euclid(32), p[2].div_euclid(32));
    if sp.chunk_set.contains(&ck) {
        return true;
    }
    for fl in 1..level {
        let fspan = 32i64 << fl;
        let fk = ChunkKey::new(p[0].div_euclid(fspan), p[1].div_euclid(fspan), p[2].div_euclid(fspan));
        if sp.brick_sets[usize::from(fl)].contains(&fk) {
            return true;
        }
    }
    false
}

/// Marks a finest-voxel box `[vlo, vhi)` directly into `grid` at `block_shift` resolution.
#[inline]
fn mark_shadow_block_box(
    grid: &mut cav_sim::world::light::shadow::BlockGrid,
    block_shift: u32,
    vlo: [i64; 3],
    vhi: [i64; 3],
) {
    let blo = vlo.map(|c| c >> block_shift);
    let bhi = vhi.map(|c| ((c - 1) >> block_shift) + 1);
    if blo[0] + 1 == bhi[0] && blo[1] + 1 == bhi[1] && blo[2] + 1 == bhi[2] {
        grid.set(blo, true);
    } else {
        grid.set_box(blo, bhi);
    }
}

#[inline]
fn stamp_chunk_leaves_into_block_grid(
    grid: &mut cav_sim::world::light::shadow::BlockGrid,
    block_shift: u32,
    lo: [i64; 3],
    hi: [i64; 3],
    key: ChunkKey,
    cells: &ChunkCells,
) {
    let base = [key.x * 32, key.y * 32, key.z * 32];
    let l_lo = [0, 1, 2].map(|a| (lo[a] - base[a]).clamp(0, 32));
    let l_hi = [0, 1, 2].map(|a| (hi[a] - base[a]).clamp(0, 32));
    for leaf in &cells.leaves {
        if leaf.count == 0 {
            continue;
        }
        let [lx, ly, lz] = cav_core::voxel::morton::decode(leaf.key);
        let s = 1i64 << leaf.level;
        let x0 = i64::from(lx).max(l_lo[0]);
        let x1 = (i64::from(lx) + s).min(l_hi[0]);
        let y0 = i64::from(ly).max(l_lo[1]);
        let y1 = (i64::from(ly) + s).min(l_hi[1]);
        let z0 = i64::from(lz).max(l_lo[2]);
        let z1 = (i64::from(lz) + s).min(l_hi[2]);
        if x0 >= x1 || y0 >= y1 || z0 >= z1 {
            continue;
        }
        mark_shadow_block_box(
            grid,
            block_shift,
            [base[0] + x0, base[1] + y0, base[2] + z0],
            [base[0] + x1, base[1] + y1, base[2] + z1],
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn stamp_brick_into_block_grid(
    grid: &mut cav_sim::world::light::shadow::BlockGrid,
    block_shift: u32,
    lo: [i64; 3],
    hi: [i64; 3],
    level: u8,
    key: ChunkKey,
    brick: &cav_core::voxel::world::Brick,
    has_finer_at: &impl Fn([i64; 3]) -> bool,
) {
    let scale = 1i64 << level;
    let bspan = 32 * scale;
    let base = [key.x * bspan, key.y * bspan, key.z * bspan];
    let c_lo = [0, 1, 2].map(|a| (lo[a] - base[a]).div_euclid(scale).clamp(0, 32));
    let c_hi = [0, 1, 2].map(|a| ((hi[a] - base[a] - 1).div_euclid(scale) + 1).clamp(0, 32));
    for sz in 0..4i64 {
        let z0 = (sz * 8).max(c_lo[2]);
        let z1 = ((sz + 1) * 8).min(c_hi[2]);
        if z0 >= z1 {
            continue;
        }
        for sy in 0..4i64 {
            let y0 = (sy * 8).max(c_lo[1]);
            let y1 = ((sy + 1) * 8).min(c_hi[1]);
            if y0 >= y1 {
                continue;
            }
            for sx in 0..4i64 {
                if (brick.mask >> (sx + 4 * sy + 16 * sz)) & 1 == 0 {
                    continue;
                }
                let x0 = (sx * 8).max(c_lo[0]);
                let x1 = ((sx + 1) * 8).min(c_hi[0]);
                if x0 >= x1 {
                    continue;
                }
                for bz in z0..z1 {
                    let vz = base[2] + bz * scale;
                    let vz0 = vz.max(lo[2]);
                    let vz1 = (vz + scale).min(hi[2]);
                    for by in y0..y1 {
                        let vy = base[1] + by * scale;
                        let vy0 = vy.max(lo[1]);
                        let vy1 = (vy + scale).min(hi[1]);
                        for bx in x0..x1 {
                            if !brick.get([bx as u32, by as u32, bz as u32]) {
                                continue;
                            }
                            let vx = base[0] + bx * scale;
                            if has_finer_at([vx, vy, vz]) {
                                continue;
                            }
                            let vx0 = vx.max(lo[0]);
                            let vx1 = (vx + scale).min(hi[0]);
                            if vx0 < vx1 && vy0 < vy1 && vz0 < vz1 {
                                mark_shadow_block_box(grid, block_shift, [vx0, vy0, vz0], [vx1, vy1, vz1]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Fills `grid` directly for `block_box` using a cached [`ShadowSpatialIndex`] inside `occ`.
fn fill_shadow_block_grid_from_occupancy(
    occ: &ShadowOccupancy,
    block_shift: u32,
    block_box: crate::light_volume::Box3,
    grid: &mut cav_sim::world::light::shadow::BlockGrid,
) {
    fill_shadow_block_grid_with_index(
        &occ.chunks,
        &occ.bricks,
        Some(occ.spatial()),
        block_shift,
        block_box,
        grid,
    );
}

/// Fills `grid` directly for `block_box` (block coordinates at `block_shift`) strictly from
/// already-resident `L0` chunks and coarse `Brick` bitgrids without allocating an intermediate
/// voxel coordinate list.
#[cfg(test)]
fn fill_shadow_block_grid_from_maps(
    chunks: &ChunkMap,
    bricks: &BrickMap,
    block_shift: u32,
    block_box: crate::light_volume::Box3,
    grid: &mut cav_sim::world::light::shadow::BlockGrid,
) {
    fill_shadow_block_grid_with_index(chunks, bricks, None, block_shift, block_box, grid);
}

fn fill_shadow_block_grid_with_index(
    chunks: &ChunkMap,
    bricks: &BrickMap,
    spatial: Option<&ShadowSpatialIndex>,
    block_shift: u32,
    block_box: crate::light_volume::Box3,
    grid: &mut cav_sim::world::light::shadow::BlockGrid,
) {
    let lo = block_box.lo.map(|x| x << block_shift);
    let hi = block_box.hi.map(|x| x << block_shift);
    if (0..3).any(|a| hi[a] <= lo[a]) {
        return;
    }
    let k_lo = lo.map(|c| c.div_euclid(32));
    let k_hi = hi.map(|c| (c - 1).div_euclid(32));
    if let Some(sp) = spatial {
        let xy_area = (k_hi[0] - k_lo[0] + 1).saturating_mul(k_hi[1] - k_lo[1] + 1);
        if xy_area >= 0 && (xy_area as usize) <= chunks.len() {
            for cx in k_lo[0]..=k_hi[0] {
                for cy in k_lo[1]..=k_hi[1] {
                    if let Some(col) = sp.chunk_xy.get(&(cx, cy)) {
                        for (key, cells) in col {
                            if key.z >= k_lo[2] && key.z <= k_hi[2] {
                                stamp_chunk_leaves_into_block_grid(grid, block_shift, lo, hi, *key, cells);
                            }
                        }
                    }
                }
            }
        } else {
            for (&key, cells) in chunks
                .range(ChunkKey::new(k_lo[0], k_lo[1], k_lo[2])..=ChunkKey::new(k_hi[0], k_hi[1], k_hi[2]))
            {
                if key.y < k_lo[1] || key.y > k_hi[1] || key.z < k_lo[2] || key.z > k_hi[2] {
                    continue;
                }
                stamp_chunk_leaves_into_block_grid(grid, block_shift, lo, hi, key, cells);
            }
        }
    } else {
        let start_key = ChunkKey::new(k_lo[0], k_lo[1], k_lo[2]);
        let end_key = ChunkKey::new(k_hi[0], k_hi[1], k_hi[2]);
        for (&key, cells) in chunks.range(start_key..=end_key) {
            if key.y < k_lo[1] || key.y > k_hi[1] || key.z < k_lo[2] || key.z > k_hi[2] {
                continue;
            }
            stamp_chunk_leaves_into_block_grid(grid, block_shift, lo, hi, key, cells);
        }
    }
    if bricks.is_empty() {
        return;
    }
    if let Some(sp) = spatial {
        for level in 1u8..=sp.max_brick_level {
            let by_xy = &sp.brick_xy_by_level[usize::from(level)];
            if by_xy.is_empty() {
                continue;
            }
            let scale = 1i64 << level;
            let bspan = 32 * scale;
            let b_lo = lo.map(|c| c.div_euclid(bspan));
            let b_hi = hi.map(|c| (c - 1).div_euclid(bspan));
            let xy_area = (b_hi[0] - b_lo[0] + 1).saturating_mul(b_hi[1] - b_lo[1] + 1);
            if xy_area >= 0 && (xy_area as usize) <= sp.brick_sets[usize::from(level)].len() {
                for bx in b_lo[0]..=b_hi[0] {
                    for by in b_lo[1]..=b_hi[1] {
                        if let Some(col) = by_xy.get(&(bx, by)) {
                            for (key, brick) in col {
                                if brick.mask == 0 || key.z < b_lo[2] || key.z > b_hi[2] {
                                    continue;
                                }
                                let check_finer = sp.has_finer.contains(&(level, *key));
                                stamp_brick_into_block_grid(
                                    grid,
                                    block_shift,
                                    lo,
                                    hi,
                                    level,
                                    *key,
                                    brick,
                                    &|p| check_finer && has_finer_resident_spatial(sp, level, p),
                                );
                            }
                        }
                    }
                }
            } else {
                for (&(_, key), brick) in bricks.range(
                    (level, ChunkKey::new(b_lo[0], b_lo[1], b_lo[2]))
                        ..=(level, ChunkKey::new(b_hi[0], b_hi[1], b_hi[2])),
                ) {
                    if brick.mask == 0
                        || key.y < b_lo[1]
                        || key.y > b_hi[1]
                        || key.z < b_lo[2]
                        || key.z > b_hi[2]
                    {
                        continue;
                    }
                    let check_finer = sp.has_finer.contains(&(level, key));
                    stamp_brick_into_block_grid(grid, block_shift, lo, hi, level, key, brick, &|p| {
                        check_finer && has_finer_resident_spatial(sp, level, p)
                    });
                }
            }
        }
    } else {
        let max_level = bricks.keys().next_back().map_or(0, |&(l, _)| l);
        for level in 1u8..=max_level {
            let scale = 1i64 << level;
            let bspan = 32 * scale;
            let b_lo = lo.map(|c| c.div_euclid(bspan));
            let b_hi = hi.map(|c| (c - 1).div_euclid(bspan));
            for (&(_, key), brick) in bricks.range(
                (level, ChunkKey::new(b_lo[0], b_lo[1], b_lo[2]))
                    ..=(level, ChunkKey::new(b_hi[0], b_hi[1], b_hi[2])),
            ) {
                if brick.mask == 0 || key.y < b_lo[1] || key.y > b_hi[1] || key.z < b_lo[2] || key.z > b_hi[2]
                {
                    continue;
                }
                stamp_brick_into_block_grid(grid, block_shift, lo, hi, level, key, brick, &|p| {
                    has_finer_resident(chunks, bricks, level, p)
                });
            }
        }
    }
}

/// Enumerates occupied representative voxel coordinates in half-open box `lo..hi` strictly from
/// the already-resident `L0` chunks and coarse `Brick` bitgrids (`step` matches the `256³` block
/// granularity `1, 2, 4` for levels `0, 1, 2`).
#[cfg(test)]
fn collect_solid_voxels_from_maps(
    chunks: &ChunkMap,
    bricks: &BrickMap,
    lo: [i64; 3],
    hi: [i64; 3],
) -> Vec<[i64; 3]> {
    let mut out = Vec::new();
    if (0..3).any(|a| hi[a] <= lo[a]) {
        return out;
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
    let step = (span / 256).max(1);
    let k_lo = lo.map(|c| c.div_euclid(32));
    let k_hi = hi.map(|c| (c - 1).div_euclid(32));
    let start_key = ChunkKey::new(k_lo[0], k_lo[1], k_lo[2]);
    let end_key = ChunkKey::new(k_hi[0], k_hi[1], k_hi[2]);
    'outer: for (&key, cells) in chunks.range(start_key..=end_key) {
        if key.y < k_lo[1] || key.y > k_hi[1] || key.z < k_lo[2] || key.z > k_hi[2] {
            continue;
        }
        let base = [key.x * 32, key.y * 32, key.z * 32];
        let l_lo = [0, 1, 2].map(|a| (lo[a] - base[a]).clamp(0, 32));
        let l_hi = [0, 1, 2].map(|a| (hi[a] - base[a]).clamp(0, 32));
        for leaf in &cells.leaves {
            if leaf.count == 0 {
                continue;
            }
            let [lx, ly, lz] = cav_core::voxel::morton::decode(leaf.key);
            let s = 1i64 << leaf.level;
            let x0 = i64::from(lx).max(l_lo[0]);
            let x1 = (i64::from(lx) + s).min(l_hi[0]);
            let y0 = i64::from(ly).max(l_lo[1]);
            let y1 = (i64::from(ly) + s).min(l_hi[1]);
            let z0 = i64::from(lz).max(l_lo[2]);
            let z1 = (i64::from(lz) + s).min(l_hi[2]);
            if x0 >= x1 || y0 >= y1 || z0 >= z1 {
                continue;
            }
            let mut z = z0;
            while z < z1 {
                let next_z = (z + step - (base[2] + z).rem_euclid(step)).min(z1);
                let mut y = y0;
                while y < y1 {
                    let next_y = (y + step - (base[1] + y).rem_euclid(step)).min(y1);
                    let mut x = x0;
                    while x < x1 {
                        let next_x = (x + step - (base[0] + x).rem_euclid(step)).min(x1);
                        out.push([base[0] + x, base[1] + y, base[2] + z]);
                        if out.len() >= MAX_SHADOW_VOXELS {
                            break 'outer;
                        }
                        x = next_x;
                    }
                    y = next_y;
                }
                z = next_z;
            }
        }
    }
    if bricks.is_empty() || out.len() >= MAX_SHADOW_VOXELS {
        return out;
    }
    let max_level = bricks.keys().next_back().map_or(0, |&(l, _)| l);
    'bricks: for level in 1u8..=max_level {
        let scale = 1i64 << level;
        let bspan = 32 * scale;
        let b_lo = lo.map(|c| c.div_euclid(bspan));
        let b_hi = hi.map(|c| (c - 1).div_euclid(bspan));
        let cell_step = (step >> level).max(1);
        for (&(_, key), brick) in bricks.range(
            (level, ChunkKey::new(b_lo[0], b_lo[1], b_lo[2]))
                ..=(level, ChunkKey::new(b_hi[0], b_hi[1], b_hi[2])),
        ) {
            if brick.mask == 0 || key.y < b_lo[1] || key.y > b_hi[1] || key.z < b_lo[2] || key.z > b_hi[2] {
                continue;
            }
            let base = [key.x * bspan, key.y * bspan, key.z * bspan];
            let c_lo = [0, 1, 2].map(|a| (lo[a] - base[a]).div_euclid(scale).clamp(0, 32));
            let c_hi = [0, 1, 2].map(|a| ((hi[a] - base[a] - 1).div_euclid(scale) + 1).clamp(0, 32));
            for sz in 0..4i64 {
                let z0 = (sz * 8).max(c_lo[2]);
                let z1 = ((sz + 1) * 8).min(c_hi[2]);
                if z0 >= z1 {
                    continue;
                }
                for sy in 0..4i64 {
                    let y0 = (sy * 8).max(c_lo[1]);
                    let y1 = ((sy + 1) * 8).min(c_hi[1]);
                    if y0 >= y1 {
                        continue;
                    }
                    for sx in 0..4i64 {
                        if (brick.mask >> (sx + 4 * sy + 16 * sz)) & 1 == 0 {
                            continue;
                        }
                        let x0 = (sx * 8).max(c_lo[0]);
                        let x1 = ((sx + 1) * 8).min(c_hi[0]);
                        if x0 >= x1 {
                            continue;
                        }
                        let mut cz = z0;
                        while cz < z1 {
                            let cz_end = (cz + cell_step).min(z1);
                            let mut cy = y0;
                            while cy < y1 {
                                let cy_end = (cy + cell_step).min(y1);
                                let mut cx = x0;
                                while cx < x1 {
                                    let cx_end = (cx + cell_step).min(x1);
                                    'cell: for bz in cz..cz_end {
                                        for by in cy..cy_end {
                                            for bx in cx..cx_end {
                                                if !brick.get([bx as u32, by as u32, bz as u32]) {
                                                    continue;
                                                }
                                                let vx = base[0] + bx * scale;
                                                let vy = base[1] + by * scale;
                                                let vz = base[2] + bz * scale;
                                                if has_finer_resident(chunks, bricks, level, [vx, vy, vz]) {
                                                    continue;
                                                }
                                                if step >= scale {
                                                    out.push([vx, vy, vz]);
                                                    if out.len() >= MAX_SHADOW_VOXELS {
                                                        break 'bricks;
                                                    }
                                                } else {
                                                    let sz_lo = (lo[2] - vz).max(0);
                                                    let sz_hi = (hi[2] - vz).min(scale);
                                                    let sy_lo = (lo[1] - vy).max(0);
                                                    let sy_hi = (hi[1] - vy).min(scale);
                                                    let sx_lo = (lo[0] - vx).max(0);
                                                    let sx_hi = (hi[0] - vx).min(scale);
                                                    let mut dz = sz_lo
                                                        + ((step - (vz + sz_lo).rem_euclid(step)) % step);
                                                    while dz < sz_hi {
                                                        let mut dy = sy_lo
                                                            + ((step - (vy + sy_lo).rem_euclid(step)) % step);
                                                        while dy < sy_hi {
                                                            let mut dx = sx_lo
                                                                + ((step - (vx + sx_lo).rem_euclid(step))
                                                                    % step);
                                                            while dx < sx_hi {
                                                                out.push([vx + dx, vy + dy, vz + dz]);
                                                                if out.len() >= MAX_SHADOW_VOXELS {
                                                                    break 'bricks;
                                                                }
                                                                dx += step;
                                                            }
                                                            dy += step;
                                                        }
                                                        dz += step;
                                                    }
                                                }
                                                break 'cell;
                                            }
                                        }
                                    }
                                    cx = cx_end;
                                }
                                cy = cy_end;
                            }
                            cz = cz_end;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
fn collect_solid_voxels_in_box(
    chunks_lock: &std::sync::RwLock<Arc<ChunkMap>>,
    lo: [i64; 3],
    hi: [i64; 3],
) -> Vec<[i64; 3]> {
    let chunks = Arc::clone(&chunks_lock.read().unwrap_or_else(std::sync::PoisonError::into_inner));
    collect_solid_voxels_from_maps(&chunks, &BrickMap::new(), lo, hi)
}

/// Returns whether a `LightVolume` cell (`2 << level` voxels per side) should be marked solid
/// (`alpha == 1`) by checking the 8 central voxels surrounding the cell's sample centre (`>= 4`
/// solid), falling back to coarse `bricks` whenever no `L0` chunk covers the cell.
fn light_cell_is_solid_in_occupancy_with_step(
    occ: &ShadowOccupancy,
    cached_chunk: &mut Option<(ChunkKey, Arc<ChunkCells>)>,
    cached_brick: &mut Option<(u8, ChunkKey, Arc<cav_core::voxel::world::Brick>)>,
    step: i64,
    cell: [i64; 3],
) -> bool {
    let base = cell.map(|c| c * step + step / 2 - 1);
    let key = ChunkKey::new(base[0].div_euclid(32), base[1].div_euclid(32), base[2].div_euclid(32));
    let chunk = if let Some((cached_key, cached_cells)) = cached_chunk.as_ref()
        && *cached_key == key
    {
        Some(Arc::clone(cached_cells))
    } else if let Some(found) = occ.chunks.get(&key) {
        let arc = Arc::clone(found);
        *cached_chunk = Some((key, Arc::clone(&arc)));
        Some(arc)
    } else {
        None
    };
    if let Some(cells) = chunk {
        let lo = base.map(|c| c.rem_euclid(32) as u32);
        let mut solid_count = 0u32;
        for dz in 0..2u32 {
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let morton_key = cav_core::voxel::morton::encode([lo[0] + dx, lo[1] + dy, lo[2] + dz]);
                    if chunk_cells_contains(&cells, morton_key) {
                        solid_count += 1;
                        if solid_count >= 4 {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }
    if occ.bricks.is_empty() {
        return false;
    }
    let mut solid_count = 0u32;
    for dz in 0..2i64 {
        for dy in 0..2i64 {
            for dx in 0..2i64 {
                if brick_cell_contains(&occ.bricks, cached_brick, [base[0] + dx, base[1] + dy, base[2] + dz])
                {
                    solid_count += 1;
                    if solid_count >= 4 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[cfg(test)]
fn light_cell_is_solid_in_occupancy(
    occ: &ShadowOccupancy,
    cached_chunk: &mut Option<(ChunkKey, Arc<ChunkCells>)>,
    cached_brick: &mut Option<(u8, ChunkKey, Arc<cav_core::voxel::world::Brick>)>,
    level: usize,
    cell: [i64; 3],
) -> bool {
    light_cell_is_solid_in_occupancy_with_step(
        occ,
        cached_chunk,
        cached_brick,
        crate::light_volume::cell_voxels(level),
        cell,
    )
}

#[cfg(test)]
fn light_cell_is_solid(
    snapshot: &ChunkMap,
    cached: &mut Option<(ChunkKey, Arc<ChunkCells>)>,
    level: usize,
    cell: [i64; 3],
) -> bool {
    let step = crate::light_volume::cell_voxels(level);
    let base = cell.map(|c| c * step + step / 2 - 1);
    let key = ChunkKey::new(base[0].div_euclid(32), base[1].div_euclid(32), base[2].div_euclid(32));
    let cells = if let Some((cached_key, cached_cells)) = cached.as_ref()
        && *cached_key == key
    {
        Arc::clone(cached_cells)
    } else if let Some(found) = snapshot.get(&key) {
        let arc = Arc::clone(found);
        *cached = Some((key, Arc::clone(&arc)));
        arc
    } else {
        return false;
    };
    let lo = base.map(|c| c.rem_euclid(32) as u32);
    let mut solid_count = 0u32;
    for dz in 0..2u32 {
        for dy in 0..2u32 {
            for dx in 0..2u32 {
                let morton_key = cav_core::voxel::morton::encode([lo[0] + dx, lo[1] + dy, lo[2] + dz]);
                if chunk_cells_contains(&cells, morton_key) {
                    solid_count += 1;
                    if solid_count >= 4 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// sRGB to linear light, for the palette.
fn linear(c: u8) -> f32 {
    let v = f32::from(c) / 255.0;
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

impl WorldGpu {
    /// Bytes held in GPU brick voxel `store` or `around` buffers (`0` since `TASK-S25-48`, `WL-M2`).
    #[must_use]
    pub const fn brick_store_bytes(&self) -> usize {
        0
    }

    /// High-water quad count (`QuadArena::top`) currently spanning the world's `QuadArena` (`WL-M2`).
    #[must_use]
    pub const fn quad_arena_quads(&self) -> u32 {
        self.quads.top
    }

    /// Sets the light volume's fetch group the world's draws read (`None`: no light, the
    /// picture is what it was without the volume). From [`crate::light_volume::LightVolume::fetch_group`].
    pub fn set_light(&mut self, group: Option<wgpu::BindGroup>) {
        self.manual_light = group.is_some();
        self.auto_light = None;
        self.auto_flood = None;
        self.auto_light_pending = false;
        self.pending_auto_light = None;
        self.auto_light_needs_submit = false;
        self.light_notes.clear();
        self.light = group;
        if self.light.is_none() {
            self.haze_cores.clear();
            self.haze_cell0_m = None;
        }
    }

    /// Attaches `volume` (both its S21-10 fetch group and its S21-23 analytic near-field haze
    /// cores and finest cell size) at `grid_origin`, or clears both when `None`.
    pub fn set_light_volume(
        &mut self,
        volume: Option<&crate::light_volume::LightVolume>,
        grid_origin: cav_core::Vec3,
    ) {
        self.set_light(volume.map(|v| v.fetch_group().clone()));
        if let Some(v) = volume {
            self.light_notes = v.notes();
            self.haze_cores = v.haze_cores().to_vec();
            self.haze_grid_origin = grid_origin;
            self.haze_cell0_m = Some(crate::light_volume::cell_metres(v.pitch(), 0) as f32);
        }
    }

    /// Overrides the analytic near-field haze cores and finest clipmap cell size paired with
    /// [`Self::set_light`] (`TASK-S21-23`).
    pub fn set_haze_cores(
        &mut self,
        grid_origin: cav_core::Vec3,
        cell0_m: f32,
        cores: Vec<crate::haze::HazeCore>,
    ) {
        self.haze_grid_origin = grid_origin;
        self.haze_cell0_m = Some(cell0_m.max(1.0e-3));
        self.haze_cores = cores;
    }

    pub(crate) fn light_group(&self) -> Option<&wgpu::BindGroup> {
        self.light.as_ref()
    }

    pub(crate) fn haze_cores(&self) -> &[crate::haze::HazeCore] {
        &self.haze_cores
    }

    pub(crate) fn haze_grid_origin(&self) -> cav_core::Vec3 {
        self.haze_grid_origin
    }

    pub(crate) fn haze_cell0_m(&self) -> f32 {
        self.haze_cell0_m.unwrap_or(0.5)
    }

    /// Total GPU VRAM bytes currently allocated by automatic emissive light volumes (`FloodFill` or
    /// `LightVolume`; `0` on `Off` and `GlowOnly`).
    #[must_use]
    pub fn active_emissive_light_bytes(&self) -> u64 {
        let vol_bytes = match &self.auto_light {
            Some((_, AutoLightState::Active(active))) => active.volume.vram_bytes(),
            _ => 0,
        };
        let flood_bytes = match &self.auto_flood {
            Some((_, active)) => active.volume.vram_bytes(),
            _ => 0,
        };
        vol_bytes + flood_bytes
    }

    /// Active CPU+GPU incremental two-queue flood-fill volume, if `EmissiveQuality::FloodFill` ran.
    #[must_use]
    pub fn flood_volume(&self) -> Option<&crate::light_flood::FloodLightVolume> {
        match &self.auto_flood {
            Some((_, active)) => Some(&active.volume),
            _ => None,
        }
    }

    /// Test-only failing-control switch (`T15`): disables the flood-fill removal queue so lamp
    /// removal leaves ghost light.
    pub fn set_flood_add_only_control(&mut self, on: bool) {
        self.add_only_flood_control = on;
        if let Some((_, active)) = &mut self.auto_flood {
            active.volume.add_only_control = on;
        }
    }

    /// Level-0 `occ0` shadow buffer and resident block box of the active `LightVolume`, for `TopKGpu`.
    #[must_use]
    pub(crate) fn topk_occ0(&self) -> Option<(&wgpu::Buffer, crate::light_volume::Box3)> {
        let (_, AutoLightState::Active(active)) = self.auto_light.as_ref()? else {
            return None;
        };
        let box0 = active.volume.occ_window_box(0)?;
        Some((active.volume.occ_buffer(0), box0))
    }

    /// Sets the visual-only wind uniform state and per-material sway rules (`TASK-S6-34`) for the
    /// next prepared frame.
    pub fn set_visual_sway(&mut self, wind: crate::sway::WindFrameState, rules: Vec<[f32; 4]>) {
        self.wind_state = wind;
        let raw_hash = hash_pod_slice(&rules);
        if self.raw_sway_rules_hash == Some(raw_hash) {
            return;
        }
        self.raw_sway_rules_hash = Some(raw_hash);
        self.sway_materials_hash = None;
        let canonical = canonical_sway_rules(&rules);
        if self.sway_rules != canonical {
            self.sway_rules_hash = hash_pod_slice(&canonical);
            self.sway_kinds = sway_kinds_from_rules(&canonical);
            self.max_sway_inflate = canonical.as_chunks::<2>().0.iter().fold(0.0f32, |m, pair| {
                m.max(crate::sway::SwayRule { row0: pair[0], row1: pair[1] }.max_amplitude_m())
            });
            self.sway_rules = canonical;
            self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        }
    }

    /// Computes and caches per-material visual sway rules from `materials` without heap
    /// allocations when the sway specs have not changed since the last frame, returning the
    /// maximum world-space sway vertex inflation amplitude in metres (`0.0` when rigid).
    pub(crate) fn sync_visual_sway_from_materials(
        &mut self,
        materials: &[cav_sim::materials::MaterialSpec],
    ) -> f32 {
        use std::hash::{Hash, Hasher};
        let mut h = KeyHasher::default();
        h.write_usize(materials.len());
        let mut any_sway = false;
        for m in materials {
            match &m.sway {
                None => h.write_u8(0),
                Some(s) => {
                    any_sway = true;
                    h.write_u8(s.kind.as_u8().wrapping_add(1));
                    (s.amplitude_m as f32).to_bits().hash(&mut h);
                    (s.frequency_hz as f32).to_bits().hash(&mut h);
                    (s.stiffness as f32).to_bits().hash(&mut h);
                    (s.wavenumber_rad_per_m as f32).to_bits().hash(&mut h);
                    (s.flutter_amplitude_m as f32).to_bits().hash(&mut h);
                    (s.flutter_frequency_hz as f32).to_bits().hash(&mut h);
                    (s.fade_distance_m as f32).to_bits().hash(&mut h);
                    (s.height_scale_m as f32).to_bits().hash(&mut h);
                }
            }
        }
        let mat_key = (any_sway, if any_sway { h.finish() } else { 0 });
        if self.sway_materials_hash == Some(mat_key) {
            return self.max_sway_inflate;
        }
        let rules = if any_sway { cav_sim::materials::sway_rules(materials) } else { Vec::new() };
        self.set_visual_sway(self.wind_state, rules);
        self.sway_materials_hash = Some(mat_key);
        self.max_sway_inflate
    }

    /// Returns the maximum active world-space visual sway displacement across cached sway rules
    /// for `(speed_mps, gust)` in metres (`0.0` when rigid, zero heap allocations).
    pub(crate) fn max_sway_displacement_m(&self, speed_mps: f32, gust: f32) -> f32 {
        self.sway_rules.as_chunks::<2>().0.iter().fold(0.0f32, |m, pair| {
            m.max(crate::sway::SwayRule { row0: pair[0], row1: pair[1] }.max_displacement_m(speed_mps, gust))
        })
    }

    /// Sets the visual-only wind uniform state without re-evaluating per-material sway rules.
    pub(crate) fn set_wind_state(&mut self, wind: crate::sway::WindFrameState) {
        self.wind_state = wind;
    }

    /// Sets the photometric pre-exposure linear scale (`P = 2^e_p`, `TASK-S21-40`) applied to
    /// emitter glow palettes and light-volume irradiance on GPU upload/shading.
    pub fn set_pre_exposure(&mut self, scale: f32) {
        self.pre_exposure = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    }

    pub(crate) fn effective_pre_exposure(&self) -> f32 {
        if self.pre_exposure > 0.0 && self.pre_exposure.is_finite() { self.pre_exposure } else { 1.0 }
    }

    /// Sets surface wetness fraction and `DryAlbedo` failing-control flag (`TASK-S21-39`).
    pub fn set_rain(&mut self, ground_wetness: f32, dry_albedo_control: bool) {
        self.ground_wetness = ground_wetness.clamp(0.0, 1.0);
        self.rain_dry_control = dry_albedo_control;
    }

    /// Whether chunk meshes are made on threads of their own, natively (the application's
    /// window).
    pub fn set_background(&mut self, on: bool) {
        self.background = on && mesher::AVAILABLE;
        self.background_auto_light = on;
        if !self.background {
            self.mesher = None;
            self.sent_near.clear();
            self.sent_bricks.clear();
            self.ready_bricks.clear();
            self.staged.clear();
            self.refused_meshes.clear();
            self.refused_bricks.clear();
        }
        if !self.background_auto_light {
            self.auto_light_job = None;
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

    fn gpu_id(&mut self) -> u64 {
        if self.id == 0 {
            self.id = NEXT_WORLD_GPU_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.id
    }

    /// Rule switches of the renderer-side [`Handover`]s (`TASK-S25-64`).
    #[must_use]
    pub const fn handover_options(&self) -> HandoverOptions {
        self.handover_options
    }

    /// Sets the rule switches of the renderer-side [`Handover`]s (for test control arms: e.g.
    /// non-atomic refine or impatient handover). Preserved across world changes.
    pub fn set_handover_options(&mut self, options: HandoverOptions) {
        self.handover_options = options;
        for pane in self.handovers.values_mut() {
            pane.handover.set_options(options);
        }
    }

    /// The drawn partition of pane `stream_id`'s renderer-side [`Handover`], or `None` when that
    /// stream has not been prepared on this [`WorldGpu`].
    #[must_use]
    pub fn pane_drawn(&self, stream_id: u64) -> Option<Vec<(u8, ChunkKey)>> {
        self.handovers.get(&stream_id).map(|p| p.handover.drawn())
    }

    /// Per-pane [`cav_sim::world::swap_log::SwapLog`] recorded for `stream_id` while
    /// [`Self::swap_log`] is enabled (`Some`).
    #[must_use]
    pub fn pane_swap_log(&self, stream_id: u64) -> Option<&cav_sim::world::swap_log::SwapLog> {
        self.handovers.get(&stream_id).and_then(|p| p.swap_log.as_ref())
    }

    /// Cumulative count of level-0 chunk meshes evicted from this [`WorldGpu`].
    #[must_use]
    pub const fn dropped_meshes(&self) -> u64 {
        self.dropped
    }

    fn any_handover_contains(&self, node: (u8, ChunkKey)) -> bool {
        self.handovers.values().any(|p| p.handover.contains(node))
    }

    /// Minimum coarse LOD level (`>= 1`) rendered via smooth Dual Contouring (`SurfaceArena`).
    #[must_use]
    pub const fn surface_min_level(&self) -> u8 {
        self.surface_min_level.0
    }

    /// Sets the minimum coarse LOD level (`>= 1`) rendered via smooth Dual Contouring
    /// (`SurfaceArena`). Levels below it render as crisp blocky `QuadArena` cubes when `frame.bricks`
    /// provides them.
    pub fn set_surface_min_level(&mut self, level: u8) {
        let clamped = level.max(1);
        if self.surface_min_level.0 != clamped {
            self.surface_min_level = SurfaceMinLevel(clamped);
            self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
            self.handover_evict_dirty = true;
        }
    }

    const fn effective_surface_min_level(&self, frame: &WorldFrame) -> u8 {
        if frame.surface_min_level > 0 { frame.surface_min_level } else { self.surface_min_level.0 }
    }

    fn use_surface_for(&self, frame: &WorldFrame, key: &(u8, ChunkKey)) -> bool {
        let min_level = self.effective_surface_min_level(frame);
        frame.surfaces.contains_key(key) && (key.0 >= min_level || !frame.bricks.contains_key(key))
    }

    /// Whether octree node `node` (`(level, key)`) is ready to draw on the GPU for `frame`:
    /// verified empty by streaming (`frame.empty`), or meshed and uploaded into [`QuadArena`] /
    /// `SurfaceArena` (or per-chunk vertex/index buffers under [`Self::per_chunk_draw`], or
    /// verified 0-triangle empty).
    #[must_use]
    pub fn is_node_ready(&self, frame: &WorldFrame, node: (u8, ChunkKey)) -> bool {
        if frame.empty.contains(&node) {
            return true;
        }
        if node.0 == 0 {
            self.meshes
                .get(&node.1)
                .is_some_and(|m| if self.per_chunk_draw { m.buffers.is_some() } else { m.block.is_some() })
                || self.empty.contains_key(&node.1)
        } else if let Some(gs) = self.surfaces.get(&node) {
            gs.count != u32::MAX
                && (gs.count == 0
                    || if self.per_chunk_draw {
                        gs.buffers.is_some()
                    } else {
                        gs.vert_block.is_some() && gs.idx_block.is_some()
                    })
        } else {
            self.bricks.get(&node).is_some_and(|gb| {
                gb.count != u32::MAX
                    && (gb.quads == 0
                        || if self.per_chunk_draw { gb.buffers.is_some() } else { gb.block.is_some() })
            })
        }
    }

    /// Lets chunk `key`'s mesh go: its slot, arena block and vertices given back.
    fn drop_mesh(&mut self, key: ChunkKey) {
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        if let Some(mesh) = self.meshes.remove(&key) {
            self.dropped += 1;
            self.vertices -= mesh.vertex_count;
            self.free_meshes.push(mesh.slot);
            if let Some(block) = mesh.block {
                self.quads.give(block);
            }
        }
        self.empty.remove(&key);
        self.sent_near.remove(&key);
        self.staged.remove(&key);
        self.refused_meshes.remove(&key);
        if let Some(mesher) = &mut self.mesher {
            mesher.cancel_stale((0, key), None);
        }
    }

    /// Lets fallback cubic coarse brick `key` go: its slot and `QuadArena` block given back.
    fn drop_brick(&mut self, key: (u8, ChunkKey)) {
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        if let Some(brick) = self.bricks.remove(&key) {
            self.free_bricks.push(brick.slot);
            if let Some(block) = brick.block {
                self.quads.give(block);
            }
        }
        self.sent_bricks.remove(&key);
        self.ready_bricks.remove(&key);
        self.refused_bricks.remove(&key);
        if let Some(mesher) = &mut self.mesher {
            mesher.cancel_stale(key, None);
        }
    }

    /// Lets smooth coarse surface `key` go: its slot and `SurfaceArena` blocks given back.
    fn drop_surface(&mut self, key: (u8, ChunkKey)) {
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        if let Some(surface) = self.surfaces.remove(&key) {
            self.free_bricks.push(surface.slot);
            if let Some(vb) = surface.vert_block {
                self.surface_vert_arena.give(vb);
            }
            if let Some(ib) = surface.idx_block {
                self.surface_idx_arena.give(ib);
            }
        }
    }

    /// Chunk meshes and coarse bricks/surfaces held, and vertices of the level-0 meshes.
    #[must_use]
    pub fn counts(&self) -> [usize; 3] {
        [self.meshes.len(), self.bricks.len() + self.surfaces.len(), self.vertices]
    }

    /// Resident level-0 chunk meshes, coarse cubic bricks, smooth coarse surfaces, and level-0 vertices.
    #[must_use]
    pub fn counts_detailed(&self) -> [usize; 4] {
        [self.meshes.len(), self.bricks.len(), self.surfaces.len(), self.vertices]
    }

    /// Resident GPU geometry arena bytes held for currently uploaded level-0 chunks (`QuadArena`),
    /// fallback bricks (`QuadArena`), and smooth coarse surfaces (`SurfaceArena`).
    #[must_use]
    pub fn resident_geometry_gpu_bytes(&self) -> usize {
        let quad_bytes: usize = self
            .meshes
            .values()
            .filter_map(|m| m.block.map(|(_, class)| (1usize << class) * 8))
            .chain(self.bricks.values().filter_map(|gb| gb.block.map(|(_, class)| (1usize << class) * 8)))
            .sum();
        let surf_bytes: usize = self
            .surfaces
            .values()
            .map(|gs| {
                gs.vert_block.map_or(0, |(_, len)| len as usize * SURFACE_VERTEX_BYTES)
                    + gs.idx_block.map_or(0, |(_, len)| len as usize * size_of::<u32>())
            })
            .sum();
        quad_bytes + surf_bytes
    }

    /// Resident CPU heap bytes held by this `WorldGpu` (hash maps, free slot lists, quad & surface
    /// buddy arenas, handover, notes, drawn list, staging slots, and any `ChunkCells`/`Brick`/
    /// `SurfaceMesh` `Arc`s uniquely retained here).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_core::voxel::coarse::mesh::SurfaceMesh;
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
            .filter(|gb| Arc::strong_count(&gb.source) == 1)
            .map(|gb| 16 + size_of::<Brick>() + gb.source.resident_bytes())
            .sum();
        let unique_surfaces: usize = self
            .surfaces
            .values()
            .filter(|gs| Arc::strong_count(&gs.source) == 1)
            .map(|gs| 16 + size_of::<SurfaceMesh>() + gs.source.heap_bytes())
            .sum();
        let arena_bytes = |a: &QuadArena| {
            a.free.capacity() * size_of::<std::collections::BTreeSet<u32>>()
                + a.free.iter().map(|s| btreemap_heap_bytes::<u32, ()>(s.len())).sum::<usize>()
        };
        let quad_arena_bytes = arena_bytes(&self.quads)
            + self.surface_vert_arena.heap_bytes()
            + self.surface_idx_arena.heap_bytes();
        let full_bytes = self.full.as_ref().map_or(0, |(_, notes)| {
            notes.capacity() * size_of::<String>() + notes.iter().map(String::capacity).sum::<usize>()
        });
        let notes_bytes = self.notes.capacity() * size_of::<String>()
            + self.notes.iter().map(String::capacity).sum::<usize>();
        let mesher_bytes =
            self.mesher.as_ref().map_or(0, |m| hashset_heap_bytes::<(u8, ChunkKey)>(m.in_flight.capacity()));
        let handovers_bytes = btreemap_heap_bytes::<u64, PaneHandover>(self.handovers.len())
            + self.handovers.values().map(|p| p.handover.resident_bytes()).sum::<usize>();
        hashmap_heap_bytes::<ChunkKey, GpuMesh>(self.meshes.capacity())
            + hashmap_heap_bytes::<ChunkKey, (Arc<ChunkCells>, [bool; 6])>(self.empty.capacity())
            + hashmap_heap_bytes::<(u8, ChunkKey), GpuBrick>(self.bricks.capacity())
            + hashmap_heap_bytes::<(u8, ChunkKey), GpuSurface>(self.surfaces.capacity())
            + (self.free_meshes.capacity() + self.free_bricks.capacity()) * size_of::<u32>()
            + self.drawn.capacity() * size_of::<(u8, ChunkKey)>()
            + self.slots_buf.capacity() * size_of::<GpuSlot>()
            + handovers_bytes
            + quad_arena_bytes
            + full_bytes
            + notes_bytes
            + mesher_bytes
            + unique_mesh_cells
            + unique_empty_cells
            + unique_bricks
            + unique_surfaces
    }

    /// Reports resident CPU metadata bytes of this `WorldGpu` into `ledger` under `"mesh_cache.world"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("mesh_cache.world", self.resident_bytes() as u64, None);
    }

    /// The near chunks whose meshes are to be made: `(stale, distance from the eye, key, cells)`,
    /// the missing first, then those whose same-level drawn neighbours changed since their mesh
    /// was made or that the streaming has made again, each nearest first.
    fn to_mesh<'f>(
        &self,
        near: &[(ChunkKey, &'f Arc<ChunkCells>)],
        occluders: &HashSet<ChunkKey>,
        frame: &WorldFrame,
        eye: cav_core::Vec3,
    ) -> Vec<(bool, f64, ChunkKey, &'f Arc<ChunkCells>)> {
        to_mesh_with_sway(
            &self.meshes,
            &self.empty,
            near,
            occluders,
            frame,
            eye,
            self.buried_faces_drawn,
            self.cull_against_undrawn_resident,
            self.bake_ao && !self.cell_mesher_reference,
            &self.sway_kinds,
        )
    }

    /// The chunks of `frame` waiting to be meshed for the camera of `view` (`camera` is its
    /// renderer camera), in the order the next frame would mesh them.
    #[must_use]
    pub fn waiting(&self, frame: &WorldFrame, view: &ViewSpec, camera: &Camera) -> Vec<ChunkKey> {
        let Some(grid) = frame.grid else { return Vec::new() };
        let levels = levels(&grid, lod_centre(view), frame.ring, frame.levels.max(1));
        let near: Vec<(ChunkKey, &Arc<ChunkCells>)> =
            frame.chunks.iter().filter(|(k, _)| levels[0].contains(**k)).map(|(k, c)| (*k, c)).collect();
        let near_keys: HashSet<ChunkKey> = near.iter().map(|(k, _)| *k).collect();
        self.to_mesh(&near, &near_keys, frame, camera.origin + camera.eye)
            .into_iter()
            .map(|(_, _, key, _)| key)
            .collect()
    }

    /// What identifies a frame's meshing at a cap: the chunks to mesh and what is in use.
    fn fingerprint(&self, todo: &[(bool, f64, ChunkKey, &Arc<ChunkCells>)]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = KeyHasher::default();
        let mut entries: Vec<(ChunkKey, bool, usize)> =
            todo.iter().map(|(stale, _, key, cells)| (*key, *stale, Arc::as_ptr(cells) as usize)).collect();
        entries.sort_unstable();
        for entry in &entries {
            entry.hash(&mut hasher);
        }
        (self.vertices, self.free_meshes.len()).hash(&mut hasher);
        hasher.finish()
    }

    #[allow(clippy::too_many_arguments)]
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
        let keep_manual = self.manual_light;
        *self = Self {
            world,
            id: self.id,
            handover_options: self.handover_options,
            manual_light: keep_manual,
            light: if keep_manual { self.light.take() } else { None },
            light_notes: if keep_manual { std::mem::take(&mut self.light_notes) } else { Vec::new() },
            haze_cores: if keep_manual { std::mem::take(&mut self.haze_cores) } else { Vec::new() },
            haze_grid_origin: if keep_manual { self.haze_grid_origin } else { cav_core::Vec3::ZERO },
            haze_cell0_m: if keep_manual { self.haze_cell0_m } else { None },
            auto_light: None,
            light_volume_pipelines: self.light_volume_pipelines.take(),
            auto_light_job: None,
            auto_light_launch: None,
            background_auto_light: self.background_auto_light,
            auto_flood: None,
            add_only_flood_control: self.add_only_flood_control,
            arena: self.arena.take(),
            surface_verts_buf: self.surface_verts_buf.take(),
            surface_verts_cap: self.surface_verts_cap,
            surface_indices_buf: self.surface_indices_buf.take(),
            surface_indices_cap: self.surface_indices_cap,
            persistent: self.persistent.take(),
            slots_buf: std::mem::take(&mut self.slots_buf),
            per_chunk_draw: self.per_chunk_draw,
            cell_mesher_reference: self.cell_mesher_reference,
            bake_ao: self.bake_ao,
            ao_diagonal_unflipped: self.ao_diagonal_unflipped,
            caps: self.caps,
            meshes_a_frame: self.meshes_a_frame,
            background: self.background,
            accept_stale_meshes: self.accept_stale_meshes,
            draw_offsets_off_by_one: self.draw_offsets_off_by_one,
            force_face_morph_zero: self.force_face_morph_zero,
            disable_coarse_stitches: self.disable_coarse_stitches,
            disable_finer_skirts: self.disable_finer_skirts,
            surface_min_level: self.surface_min_level,
            disable_geomorph: self.disable_geomorph,
            fixed_morph: self.fixed_morph,
            morph_scale_override: self.morph_scale_override,
            plant_temporal_morph_jitter: self.plant_temporal_morph_jitter,
            level_dependent_sway_control: self.level_dependent_sway_control,
            buried_faces_drawn: self.buried_faces_drawn,
            cw_negative_faces: self.cw_negative_faces,
            cull_against_undrawn_resident: self.cull_against_undrawn_resident,
            thin_faces_unwidened: self.thin_faces_unwidened,
            smear_coarse_subblock_materials: self.smear_coarse_subblock_materials,
            hiz_culling_disabled: self.hiz_culling_disabled,
            hiz_disable_phase2_rescue: self.hiz_disable_phase2_rescue,
            hiz_disable_behind_near_bypass: self.hiz_disable_behind_near_bypass,
            hiz_disable_offscreen_bypass: self.hiz_disable_offscreen_bypass,
            // The instrument rides over a world change (the first frame of a run is one: the
            // renderer's starts with no world); dropped here it is `None` when the test reads it.
            swap_log: self.swap_log.take(),
            daylight: self.daylight,
            pre_exposure: self.pre_exposure,
            hdr_linear: self.hdr_linear,
            splat_threshold_px: self.splat_threshold_px,
            splat_control_code: self.splat_control_code,
            use_cell_glow_scale: self.use_cell_glow_scale,
            aerial_near_only: self.aerial_near_only,
            sun_shadow: self.sun_shadow.take(),
            sun_shadow_budget: self.sun_shadow_budget,
            wind_state: self.wind_state,
            glow_uploaded: self.glow_uploaded,
            uploaded_palette_hash: self.uploaded_palette_hash,
            uploaded_palette_rev: self.uploaded_palette_rev,
            uploaded_glow_hash: self.uploaded_glow_hash,
            uploaded_glow_rev: self.uploaded_glow_rev,
            uploaded_colour_rules_hash: self.uploaded_colour_rules_hash,
            uploaded_colour_rules_rev: self.uploaded_colour_rules_rev,
            uploaded_sway_rules_hash: self.uploaded_sway_rules_hash,
            sway_rules: std::mem::take(&mut self.sway_rules),
            sway_rules_hash: self.sway_rules_hash,
            sway_materials_hash: self.sway_materials_hash,
            raw_sway_rules_hash: self.raw_sway_rules_hash,
            max_sway_inflate: self.max_sway_inflate,
            sway_kinds: Arc::clone(&self.sway_kinds),
            sway_rules_uploaded: self.sway_rules_uploaded,
            ground_wetness: self.ground_wetness,
            rain_dry_control: self.rain_dry_control,
            ..Self::default()
        };
    }

    /// Initialises `QuadArena`, `SurfaceArena` (`surface_verts_buf`, `surface_indices_buf`), and
    /// `Persistent` if not yet created.
    fn ensure_arenas(&mut self, gpu: &Gpu, pipelines: &WorldPipelines) -> crate::tracked::TrackedBuffer {
        if self.free_meshes.is_empty() && self.meshes.is_empty() {
            self.free_meshes = (0..self.caps.meshes as u32).rev().collect();
        }
        if self.free_bricks.is_empty() && self.bricks.is_empty() && self.surfaces.is_empty() {
            let base = MAX_CHUNK_SLOTS as u32;
            self.free_bricks = (base..base + self.caps.bricks as u32).rev().collect();
        }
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
        if self.surface_verts_buf.is_none() {
            self.surface_verts_cap = INITIAL_SURFACE_VERTICES as u32;
            cav_prof::count!(work, "gpu.buffers_created", 1);
            self.surface_verts_buf = Some(crate::tracked::buffer(
                gpu,
                crate::tracked::GpuMemoryKind::ChunkMeshes,
                "world surface vertices",
                (INITIAL_SURFACE_VERTICES * SURFACE_VERTEX_BYTES) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
        }
        if self.surface_indices_buf.is_none() {
            self.surface_indices_cap = INITIAL_SURFACE_INDICES as u32;
            cav_prof::count!(work, "gpu.buffers_created", 1);
            self.surface_indices_buf = Some(crate::tracked::buffer(
                gpu,
                crate::tracked::GpuMemoryKind::ChunkMeshes,
                "world surface indices",
                (INITIAL_SURFACE_INDICES * size_of::<u32>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
        }
        if self.persistent.is_none() {
            let sv = self.surface_verts_buf.as_ref().expect("created above");
            let si = self.surface_indices_buf.as_ref().expect("created above");
            self.persistent = Some(Persistent::new(gpu, pipelines, &arena, sv, si));
        }
        arena
    }

    fn grow_surface_verts(&mut self, gpu: &Gpu, pipelines: &WorldPipelines, need: u32) -> (bool, u64) {
        let max_cap = MAX_SURFACE_VERTICES as u32;
        let mut new_cap = self.surface_verts_cap.max(INITIAL_SURFACE_VERTICES as u32);
        loop {
            if new_cap >= max_cap {
                return (false, 0);
            }
            new_cap = (new_cap.saturating_mul(2)).min(max_cap);
            if self.surface_vert_arena.clone().take(need, new_cap).is_some() {
                break;
            }
        }
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let new_buf = crate::tracked::buffer(
            gpu,
            crate::tracked::GpuMemoryKind::ChunkMeshes,
            "world surface vertices",
            (new_cap as usize * SURFACE_VERTEX_BYTES) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let mut uploaded = 0u64;
        for gs in self.surfaces.values() {
            if gs.verts_uploaded
                && let Some((at, _)) = gs.vert_block
            {
                let packed = gs.source.pack_gpu();
                let bytes: &[u8] = bytemuck::cast_slice(&packed);
                if !bytes.is_empty() {
                    uploaded += bytes.len() as u64;
                    crate::tracked::write_buffer(
                        gpu,
                        &new_buf,
                        u64::from(at) * SURFACE_VERTEX_BYTES as u64,
                        bytes,
                    );
                }
            }
        }
        self.surface_verts_buf = Some(new_buf);
        self.surface_verts_cap = new_cap;
        if let (Some(p), Some(arena), Some(sv), Some(si)) = (
            self.persistent.as_mut(),
            self.arena.as_ref(),
            self.surface_verts_buf.as_ref(),
            self.surface_indices_buf.as_ref(),
        ) {
            p.rebuild_bind_group(&gpu.device, pipelines, arena, sv, si);
        }
        (true, uploaded)
    }

    fn grow_surface_indices(&mut self, gpu: &Gpu, pipelines: &WorldPipelines, need: u32) -> (bool, u64) {
        let max_cap = MAX_SURFACE_INDICES as u32;
        let mut new_cap = self.surface_indices_cap.max(INITIAL_SURFACE_INDICES as u32);
        loop {
            if new_cap >= max_cap {
                return (false, 0);
            }
            new_cap = (new_cap.saturating_mul(2)).min(max_cap);
            if self.surface_idx_arena.clone().take(need, new_cap).is_some() {
                break;
            }
        }
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let new_buf = crate::tracked::buffer(
            gpu,
            crate::tracked::GpuMemoryKind::ChunkMeshes,
            "world surface indices",
            (new_cap as usize * size_of::<u32>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let mut uploaded = 0u64;
        for gs in self.surfaces.values() {
            if gs.count > 0
                && gs.count != u32::MAX
                && let Some((at, _)) = gs.idx_block
            {
                let (cf, ff, f27, st, sk, _) = gs.index_key;
                let active = gs.source.active_indices_with_pins(cf, ff, f27, st, sk);
                let bytes: &[u8] = bytemuck::cast_slice(&active);
                if !bytes.is_empty() {
                    uploaded += bytes.len() as u64;
                    crate::tracked::write_buffer(gpu, &new_buf, u64::from(at) * 4, bytes);
                }
            }
        }
        self.surface_indices_buf = Some(new_buf);
        self.surface_indices_cap = new_cap;
        if let (Some(p), Some(arena), Some(sv), Some(si)) = (
            self.persistent.as_mut(),
            self.arena.as_ref(),
            self.surface_verts_buf.as_ref(),
            self.surface_indices_buf.as_ref(),
        ) {
            p.rebuild_bind_group(&gpu.device, pipelines, arena, sv, si);
        }
        (true, uploaded)
    }

    /// Bytes currently allocated by the sun-shadow occupancy volume (`0` until a shaded pane
    /// enables `sun_shadows`).
    #[must_use]
    pub const fn sun_shadow_bytes(&self) -> u64 {
        if self.sun_shadow.is_some() { crate::sun_shadow::SUN_SHADOW_BUFFER_BYTES } else { 0 }
    }

    /// Underlying CPU sun-shadow windows twin when allocated.
    #[must_use]
    pub fn sun_shadow_windows(&self) -> Option<&crate::sun_shadow::SunShadowWindows> {
        self.sun_shadow.as_ref().map(crate::sun_shadow::SunShadowGpu::windows)
    }

    pub(crate) fn clear_auto_light_pending(&mut self) {
        self.auto_light_pending = false;
        self.pending_auto_light = None;
        self.auto_light_needs_submit = false;
        self.auto_light_job = None;
        self.auto_light_launch = None;
        self.light_notes.clear();
        if !self.manual_light {
            self.auto_light = None;
            self.auto_flood = None;
            self.light = None;
            self.haze_cores.clear();
            self.haze_cell0_m = None;
        }
    }

    /// Whether the scene's automatic light volume still has clipmap cells waiting to be filled.
    #[must_use]
    pub(crate) fn has_pending_auto_light(&self) -> bool {
        self.auto_light_pending
    }

    /// Total number of clipmap cells still pending fill across all levels of `auto_light`.
    #[must_use]
    pub(crate) fn pending_auto_light_cells(&self) -> u64 {
        match &self.auto_light {
            Some((_, AutoLightState::Active(active))) => {
                (0..crate::light_volume::LEVELS).map(|k| active.volume.clipmap().pending(k)).sum()
            }
            _ => 0,
        }
    }

    /// Starts or polls the initial `(EmitterTree, FlatLight)` build for `frame.world`.
    /// When `!complete && self.background_auto_light`, runs off-thread and returns `Pending`
    /// non-blockingly on frame 0; when `complete || !self.background_auto_light`, runs
    /// synchronously so offline renders and deterministic GPU tests are unchanged.
    fn poll_or_start_auto_light_build(
        &mut self,
        world_spec: &cav_sim::world::WorldSpec,
        params: cav_sim::world::light::LightParams,
        frame: &WorldFrame,
        complete: bool,
    ) -> (auto_light_worker::BuildPoll, Option<(AutoLightLaunch, bool)>) {
        if complete || !self.background_auto_light {
            self.auto_light_job = None;
            self.auto_light_launch = None;
            let launch = AutoLightLaunch::from_frame(frame);
            let sim_world = Arc::new(cav_sim::world::World::new(world_spec));
            let res = sim_world
                .build_flat_light_and_tree(params, Some(&frame.chunks))
                .map(|opt| opt.map(|(tree, flat)| (Some(sim_world), tree, flat)));
            return (auto_light_worker::BuildPoll::Ready(res), Some((launch, false)));
        }
        if self.auto_light_job.as_ref().is_some_and(|job| job.world() != frame.world) {
            self.auto_light_job = None;
            self.auto_light_launch = None;
        }
        let job = self.auto_light_job.get_or_insert_with(|| {
            self.auto_light_launch = Some(AutoLightLaunch::from_frame(frame));
            auto_light_worker::AutoLightJob::start(frame.world, world_spec, params, &frame.chunks)
        });
        match job.try_take() {
            auto_light_worker::BuildPoll::Pending => {
                self.auto_light_pending = true;
                (auto_light_worker::BuildPoll::Pending, None)
            }
            auto_light_worker::BuildPoll::Ready(res) => {
                let resident_only = job.is_resident_only();
                self.auto_light_job = None;
                let launch =
                    self.auto_light_launch.take().unwrap_or_else(|| AutoLightLaunch::from_frame(frame));
                (auto_light_worker::BuildPoll::Ready(res), Some((launch, resident_only)))
            }
        }
    }

    /// Lazily builds and updates the active automatic emissive light volume (`FloodFill` or
    /// `LightVolume`) from the scene according to `quality` when no manual light volume was
    /// attached (`Off` and `GlowOnly` keep `0 B` of light-volume VRAM).
    #[cfg(test)]
    pub(crate) fn prepare_auto_light(
        &mut self,
        gpu: &Gpu,
        scene: &cav_sim::SceneSpec,
        frame: &WorldFrame,
        camera: &Camera,
        quality: cav_sim::look::EmissiveQuality,
        complete: bool,
    ) {
        let mode =
            if complete { AutoLightPrepareMode::Complete } else { AutoLightPrepareMode::InteractiveDirect };
        self.prepare_auto_light_inner(gpu, scene, frame, camera, quality, mode);
    }

    /// Variant of [`Self::prepare_auto_light`] used by the main renderer pass: stages interactive
    /// `begin_fade`, `step_fade`, and `update` GPU passes into [`Self::pending_auto_light`] so
    /// [`Self::encode_auto_light`] records them directly into the frame's main `CommandEncoder`.
    pub(crate) fn prepare_auto_light_for_encoder(
        &mut self,
        gpu: &Gpu,
        scene: &cav_sim::SceneSpec,
        frame: &WorldFrame,
        camera: &Camera,
        quality: cav_sim::look::EmissiveQuality,
        complete: bool,
    ) {
        let mode =
            if complete { AutoLightPrepareMode::Complete } else { AutoLightPrepareMode::InteractiveDeferred };
        self.prepare_auto_light_inner(gpu, scene, frame, camera, quality, mode);
    }

    fn prepare_auto_light_inner(
        &mut self,
        gpu: &Gpu,
        scene: &cav_sim::SceneSpec,
        frame: &WorldFrame,
        camera: &Camera,
        quality: cav_sim::look::EmissiveQuality,
        mode: AutoLightPrepareMode,
    ) {
        let complete = mode == AutoLightPrepareMode::Complete;
        let defer_encoder = mode == AutoLightPrepareMode::InteractiveDeferred;
        self.pending_auto_light = None;
        self.auto_light_needs_submit = false;
        if self.manual_light {
            self.auto_light_pending = false;
            return;
        }
        if frame.glow.is_empty() || !quality.has_light_volume() {
            self.clear_auto_light_pending();
            return;
        }
        let Some(grid) = frame.grid else {
            self.clear_auto_light_pending();
            return;
        };
        if self.world != frame.world {
            self.reset_for_world(frame.world);
        }

        if quality == cav_sim::look::EmissiveQuality::FloodFill {
            self.auto_light = None;
            self.auto_light_pending = false;
            self.light_notes.clear();
            self.haze_cores.clear();
            self.haze_cell0_m = None;
            let target_rel = (camera.origin - grid.origin).to_array();
            if !matches!(&self.auto_flood, Some((w, _)) if *w == frame.world) {
                let glow_print = glow_fingerprint(&frame.glow);
                let now_print = occupancy_fingerprint(&frame.chunks, &frame.bricks);
                let mut vol = crate::light_flood::FloodLightVolume::new(gpu, grid.pitch);
                vol.add_only_control = self.add_only_flood_control;
                let snap =
                    Arc::new(ShadowOccupancy::new(Arc::clone(&frame.chunks), Arc::clone(&frame.bricks)));
                vol.update_from_chunks(gpu, target_rel, &snap.chunks, &frame.glow, None);
                self.auto_flood = Some((
                    frame.world,
                    Box::new(AutoFloodVolume {
                        volume: vol,
                        occ: snap,
                        occ_print: now_print,
                        glow_print,
                        last_frame_rev: (frame.revision != 0).then_some((frame.world, frame.revision)),
                        last_target: Some(target_rel),
                    }),
                ));
            } else if let Some((_, active)) = &mut self.auto_flood {
                active.volume.add_only_control = self.add_only_flood_control;
                let (occ_changed, glow_changed, now_print, glow_print) = if frame.revision != 0
                    && active.last_frame_rev == Some((frame.world, frame.revision))
                {
                    (false, false, active.occ_print, active.glow_print)
                } else {
                    let now_print = occupancy_fingerprint(&frame.chunks, &frame.bricks);
                    let glow_print = glow_fingerprint(&frame.glow);
                    (active.occ_print != now_print, active.glow_print != glow_print, now_print, glow_print)
                };
                active.last_frame_rev = (frame.revision != 0).then_some((frame.world, frame.revision));
                let target_moved = active.last_target != Some(target_rel);
                let changed_boxes = if occ_changed && !glow_changed {
                    diff_occupancy_voxel_boxes(&active.occ, &frame.chunks, &frame.bricks, 64)
                } else {
                    None
                };
                if occ_changed || glow_changed {
                    active.occ =
                        Arc::new(ShadowOccupancy::new(Arc::clone(&frame.chunks), Arc::clone(&frame.bricks)));
                    active.occ_print = now_print;
                    active.glow_print = glow_print;
                }
                if occ_changed || glow_changed || active.volume.resident().is_none() {
                    active.volume.update_from_chunks(
                        gpu,
                        target_rel,
                        &active.occ.chunks,
                        &frame.glow,
                        changed_boxes.as_deref(),
                    );
                    active.last_target = Some(target_rel);
                } else if target_moved {
                    active.volume.update_from_chunks(
                        gpu,
                        target_rel,
                        &active.occ.chunks,
                        &frame.glow,
                        Some(&[]),
                    );
                    active.last_target = Some(target_rel);
                }
            }
            if let Some((_, active)) = &self.auto_flood {
                self.light = Some(active.volume.fetch_group().clone());
            }
            return;
        }

        self.auto_flood = None;
        let Some(world_spec) = scene.world.as_ref() else {
            self.clear_auto_light_pending();
            return;
        };
        if let Some((w, AutoLightState::AwaitingEmissiveChunks { occ_print, glow_print, last_frame_rev })) =
            &mut self.auto_light
            && *w == frame.world
        {
            if complete {
                self.auto_light = None;
            } else {
                if frame.revision != 0 && *last_frame_rev == Some((frame.world, frame.revision)) {
                    self.auto_light_pending = false;
                    return;
                }
                let now_occ = occupancy_fingerprint(&frame.chunks, &frame.bricks);
                let now_glow = glow_fingerprint(&frame.glow);
                *last_frame_rev = (frame.revision != 0).then_some((frame.world, frame.revision));
                let any_glow_chunk = frame.chunks.values().any(|c| chunk_cells_has_glow(c, &frame.glow));
                if (*occ_print == now_occ && *glow_print == now_glow) || !any_glow_chunk {
                    *occ_print = now_occ;
                    *glow_print = now_glow;
                    self.auto_light_pending = false;
                    return;
                }
                // Emissive chunks have now arrived in resident fallback mode: trigger incremental build.
                self.auto_light = None;
            }
        }
        if !matches!(&self.auto_light, Some((w, _)) if *w == frame.world) {
            let mut params = cav_sim::world::light::LightParams::new(grid.pitch, grid.origin.to_array());
            params.epsilon = 0.5;
            params.max_nodes = 256;
            params.strata = 1;
            let (poll, meta) = self.poll_or_start_auto_light_build(world_spec, params, frame, complete);
            let built = match poll {
                auto_light_worker::BuildPoll::Pending => return,
                auto_light_worker::BuildPoll::Ready(res) => res,
            };
            let (launch, resident_only) = meta.unwrap_or_else(|| (AutoLightLaunch::from_frame(frame), false));
            let (sim_world, emitter_tree, flat) = match built {
                Ok(Some(triple)) => triple,
                Ok(None) => {
                    self.auto_light = Some((
                        frame.world,
                        if resident_only {
                            AutoLightState::AwaitingEmissiveChunks {
                                occ_print: launch.occ_print,
                                glow_print: launch.glow_print,
                                last_frame_rev: launch.last_frame_rev,
                            }
                        } else {
                            AutoLightState::Empty
                        },
                    ));
                    self.auto_light_pending = false;
                    self.light_notes.clear();
                    return;
                }
                Err(err) => {
                    self.auto_light = Some((frame.world, AutoLightState::Empty));
                    self.auto_light_pending = false;
                    self.light_notes.clear();
                    self.light_notes.push(format!("auto-light build failed: {err}"));
                    return;
                }
            };
            let light_pipelines = self
                .light_volume_pipelines
                .get_or_insert_with(|| Arc::new(crate::light_volume::LightVolumePipelines::new(gpu)))
                .clone();
            let mut vol =
                crate::light_volume::LightVolume::new_with_pipelines(gpu, grid.pitch, light_pipelines);
            vol.set_strata(1);
            vol.set_fast_partial_vis(true);
            vol.set_finest_first(true);
            vol.set_ramp(true);
            vol.set_prior_rays_per_cell(INTERACTIVE_LIGHT_PRIOR_RAYS_PER_CELL);
            vol.set_ray_cap(Some(INTERACTIVE_LIGHT_RAY_CAP));
            vol.set_ceiling(INTERACTIVE_LIGHT_CEILING);
            vol.set_time_cap(Some(INTERACTIVE_LIGHT_TIME_CAP_MS));
            vol.set_interactive_backpressure(true);
            if vol.set_scene(gpu, &flat).is_err() {
                self.auto_light = Some((frame.world, AutoLightState::Empty));
                self.auto_light_pending = false;
                self.light_notes.clear();
                return;
            }
            let source_occ = Arc::clone(&launch.occ);
            let direct_source: crate::light_shadow::DirectVoxelSource =
                Box::new(move |block_shift, block_box, grid| {
                    let snap =
                        Arc::clone(&source_occ.read().unwrap_or_else(std::sync::PoisonError::into_inner));
                    fill_shadow_block_grid_from_occupancy(&snap, block_shift, block_box, grid);
                });
            vol.set_shadows_direct(Some(direct_source));
            self.auto_light = Some((
                frame.world,
                AutoLightState::Active(Box::new(AutoLightVolume {
                    volume: vol,
                    cpu: AutoLightCpu {
                        occ: launch.occ,
                        occ_print: launch.occ_print,
                        last_occ_ptrs: Some(launch.occ_ptrs),
                        glow_print: launch.glow_print,
                        spec_key: world_spec.full_spec_hash(),
                        last_spec: Some(Box::new(world_spec.clone())),
                        known_empty_l0: launch.known_empty_l0,
                        empty_l0_journal_state: launch.empty_l0_journal_state,
                        full_world_tree: !resident_only,
                        last_frame_rev: launch.last_frame_rev,
                        sim_world,
                        emitter_tree,
                        light_params: params,
                    },
                    last_target: None,
                    last_fade_tick: None,
                })),
            ));
        }
        let Some((_, AutoLightState::Active(active))) = &mut self.auto_light else {
            self.auto_light_pending = false;
            self.light_notes.clear();
            return;
        };
        let target_rel = (camera.origin - grid.origin).to_array();
        let outcome = active.update_from_chunks(gpu, world_spec, frame, complete, defer_encoder);
        let any_pending = (0..crate::light_volume::LEVELS).any(|k| active.volume.clipmap().pending(k) > 0);
        let target_moved = active.last_target != Some(target_rel);
        let need_update = complete || any_pending || target_moved || outcome.any_invalidated;
        if defer_encoder && !complete {
            if outcome.begin_fade || outcome.step_fade_dt.is_some() || need_update {
                let update = if need_update {
                    let snapshot =
                        Arc::clone(&active.cpu.occ.read().unwrap_or_else(std::sync::PoisonError::into_inner));
                    let cell_steps: [i64; crate::light_volume::LEVELS] =
                        std::array::from_fn(|k| active.volume.cell_voxels(k));
                    Some((target_rel, snapshot, cell_steps))
                } else {
                    None
                };
                self.pending_auto_light = Some(PendingAutoLight {
                    world: frame.world,
                    begin_fade: outcome.begin_fade,
                    step_fade_dt: outcome.step_fade_dt,
                    update,
                });
            }
        } else if need_update {
            let snapshot =
                Arc::clone(&active.cpu.occ.read().unwrap_or_else(std::sync::PoisonError::into_inner));
            let last_chunk: std::cell::RefCell<Option<(ChunkKey, Arc<ChunkCells>)>> =
                std::cell::RefCell::new(None);
            let last_brick: std::cell::RefCell<Option<(u8, ChunkKey, Arc<cav_core::voxel::world::Brick>)>> =
                std::cell::RefCell::new(None);
            let cell_steps: [i64; crate::light_volume::LEVELS] =
                std::array::from_fn(|k| active.volume.cell_voxels(k));
            let solid = |level: usize, cell: [i64; 3]| -> bool {
                light_cell_is_solid_in_occupancy_with_step(
                    &snapshot,
                    &mut last_chunk.borrow_mut(),
                    &mut last_brick.borrow_mut(),
                    cell_steps[level],
                    cell,
                )
            };
            if complete {
                // Temporarily lift interactive ray/time caps and RayCap probe/ceiling guards
                // during blocking `complete` fills so emitter-rich towns drain in ~384 batches
                // of 2,048 cells instead of 3,500+ serial wait_idle round-trips.
                active.volume.set_ray_cap(None);
                active.volume.set_time_cap(None);
                active.volume.set_guards(false);
                active.volume.set_interactive_backpressure(false);
                let _ = gpu.checked(|| {
                    for _ in 0..200_000 {
                        let mut encoder =
                            gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("auto light volume"),
                            });
                        // Keep each GPU compute submit <= 2,048 cells so even all-air batches
                        // above dense emitter-rich towns stay well under Windows' 2 s TDR timeout.
                        let fills = active.volume.update(gpu, &mut encoder, target_rel, 2_048, &solid);
                        if fills.is_empty() {
                            break;
                        }
                        gpu.queue.submit([encoder.finish()]);
                        active.volume.submitted();
                        let _ = gpu.wait_idle();
                    }
                });
                active.volume.set_guards(true);
                active.volume.set_ramp(true);
                active.volume.set_prior_rays_per_cell(INTERACTIVE_LIGHT_PRIOR_RAYS_PER_CELL);
                active.volume.set_ray_cap(Some(INTERACTIVE_LIGHT_RAY_CAP));
                active.volume.set_ceiling(INTERACTIVE_LIGHT_CEILING);
                active.volume.set_time_cap(Some(INTERACTIVE_LIGHT_TIME_CAP_MS));
                active.volume.set_interactive_backpressure(true);
            } else {
                let _ = gpu.checked(|| {
                    active.volume.update_lazy(gpu, target_rel, INTERACTIVE_LIGHT_CELLS_BUDGET, &solid);
                });
            }
            let waited = active.volume.last_update_waited();
            if !waited && (target_moved || any_pending || outcome.any_invalidated) {
                active.volume.set_fetch(gpu, &active.volume.fetch_for(target_rel));
            }
            let has_pending =
                (0..crate::light_volume::LEVELS).any(|k| active.volume.clipmap().pending(k) > 0);
            self.auto_light_pending = finish_auto_light_target(
                &mut active.last_target,
                target_rel,
                waited,
                has_pending,
                outcome.begin_fade
                    || outcome.step_fade_dt.is_some()
                    || active.volume.relight_fade().is_active(),
            );
        } else {
            self.auto_light_pending = outcome.begin_fade
                || outcome.step_fade_dt.is_some()
                || active.volume.relight_fade().is_active()
                || (0..crate::light_volume::LEVELS).any(|k| active.volume.clipmap().pending(k) > 0);
        }
        self.light_notes = active.volume.notes();
        self.light = Some(active.volume.fetch_group().clone());
        self.haze_cores = active.volume.haze_cores().to_vec();
        self.haze_grid_origin = grid.origin;
        self.haze_cell0_m = Some(crate::light_volume::cell_metres(grid.pitch, 0) as f32);
    }

    /// Encodes deferred `AutoLightVolume` fade and incremental clipmap-fill passes into the main
    /// frame `encoder` before culling and scene drawing so streaming/editing avoids extra submits.
    pub(crate) fn encode_auto_light(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) {
        self.auto_light_needs_submit = false;
        let Some(pending) = self.pending_auto_light.take() else {
            return;
        };
        let Some((w, AutoLightState::Active(active))) = &mut self.auto_light else {
            return;
        };
        if *w != pending.world {
            return;
        }
        let mut submitted_fills = false;
        let mut waited_for_readback = false;
        let mut updated_target = None;
        let _ = gpu.checked(|| {
            if pending.begin_fade {
                active.volume.begin_fade(gpu, encoder);
            } else if let Some(dt) = pending.step_fade_dt {
                active.volume.step_fade(gpu, encoder, dt);
                active.last_fade_tick = if active.volume.relight_fade().is_active() {
                    Some(web_time::Instant::now())
                } else {
                    None
                };
            }
            if let Some((target_rel, snapshot, cell_steps)) = &pending.update {
                let last_chunk: std::cell::RefCell<Option<(ChunkKey, Arc<ChunkCells>)>> =
                    std::cell::RefCell::new(None);
                let last_brick: std::cell::RefCell<
                    Option<(u8, ChunkKey, Arc<cav_core::voxel::world::Brick>)>,
                > = std::cell::RefCell::new(None);
                let solid = |level: usize, cell: [i64; 3]| -> bool {
                    light_cell_is_solid_in_occupancy_with_step(
                        snapshot,
                        &mut last_chunk.borrow_mut(),
                        &mut last_brick.borrow_mut(),
                        cell_steps[level],
                        cell,
                    )
                };
                let fills =
                    active.volume.update(gpu, encoder, *target_rel, INTERACTIVE_LIGHT_CELLS_BUDGET, &solid);
                submitted_fills = !fills.is_empty();
                waited_for_readback = active.volume.last_update_waited();
                if !waited_for_readback {
                    active.volume.set_fetch(gpu, &active.volume.fetch_for(*target_rel));
                }
                updated_target = Some(*target_rel);
            }
        });
        self.auto_light_needs_submit = submitted_fills;
        let has_pending = (0..crate::light_volume::LEVELS).any(|k| active.volume.clipmap().pending(k) > 0);
        self.auto_light_pending = if let Some(target_rel) = updated_target {
            finish_auto_light_target(
                &mut active.last_target,
                target_rel,
                waited_for_readback,
                has_pending,
                active.volume.relight_fade().is_active(),
            )
        } else {
            active.volume.relight_fade().is_active() || has_pending
        };
        self.light_notes = active.volume.notes();
        self.light = Some(active.volume.fetch_group().clone());
    }

    /// Notifies `AutoLightVolume` ray-stat tracking after the fused frame `encoder` is submitted.
    pub(crate) fn finish_auto_light_submit(&mut self) {
        if !self.auto_light_needs_submit {
            return;
        }
        self.auto_light_needs_submit = false;
        if let Some((_, AutoLightState::Active(active))) = &mut self.auto_light {
            active.volume.submitted();
        }
    }

    /// Prepares the `@group(3)` bind group combining sun shadows, optional C1/C2 cloud shadows,
    /// and optional directional `Pieces` sun shadows.
    pub(crate) fn prepare_group3(
        &mut self,
        device: &wgpu::Device,
        pipelines: &WorldPipelines,
        sun_shadows_on: bool,
        clouds_shadow: Option<(&wgpu::TextureView, &crate::tracked::TrackedBuffer, u64)>,
        piece_shadow: Option<&crate::pieces::PieceShadowGpu>,
    ) {
        if clouds_shadow.is_none() && piece_shadow.is_none() {
            self.active_group3 = false;
            return;
        }
        let (sun_uniform, sun_occ) = match self.sun_shadow.as_ref().filter(|_| sun_shadows_on) {
            Some(ss) => (ss.uniform_buf(), ss.occ_buf()),
            None => (&pipelines.sun_shadow_dummy.uniform, &pipelines.sun_shadow_dummy.occ),
        };
        let (cloud_view, cloud_uniform, cloud_gen) = match clouds_shadow {
            Some((cv, cu, g)) => (cv, cu, g),
            None => (&pipelines.sun_shadow_dummy.cloud_view, &pipelines.sun_shadow_dummy.cloud_uniform, 0),
        };
        let (piece_view, piece_cmp, piece_uniform, piece_stamp_id) = match piece_shadow {
            Some(ps) => (ps.shadow_view(), ps.cmp_sampler(), ps.uniform_buf(), ps.stamp().id),
            None => (
                &pipelines.sun_shadow_dummy.piece_shadow_view,
                &pipelines.sun_shadow_dummy.piece_shadow_cmp,
                &pipelines.sun_shadow_dummy.piece_shadow_uniform,
                0,
            ),
        };
        let key = Group3Key {
            layout_addr: std::ptr::from_ref(&pipelines.sun_shadow_layout).addr(),
            sun_uniform_addr: std::ptr::from_ref(sun_uniform).addr(),
            sun_occ_addr: std::ptr::from_ref(sun_occ).addr(),
            cloud_view_addr: std::ptr::from_ref(cloud_view).addr(),
            cloud_uniform_addr: std::ptr::from_ref(cloud_uniform).addr(),
            cloud_gen,
            piece_uniform_addr: std::ptr::from_ref(piece_uniform).addr(),
            piece_stamp_id,
        };
        let hit = self.group3_cache.as_ref().is_some_and(|(k, _)| *k == key);
        if !hit {
            let bg = crate::sun_shadow::make_group_with_clouds_and_pieces(
                device,
                &pipelines.sun_shadow_layout,
                sun_uniform,
                sun_occ,
                cloud_view,
                cloud_uniform,
                piece_view,
                piece_cmp,
                piece_uniform,
            );
            self.group3_cache = Some((key, bg));
        }
        self.active_group3 = true;
    }

    fn prepare_sun_shadows_for_draw(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        view: &ViewSpec,
        pixels: [u32; 2],
        look: crate::look::ResolvedLook,
    ) -> (bool, u64) {
        let active = look.sun_shadows
            || self.sun_shadow_budget.control == crate::sun_shadow::SunShadowControl::ForceOnDataLook;
        if !active {
            return (false, 0);
        }
        let plan = self.sun_shadow_budget.plan(pixels);
        if let Some(note) = &plan.note {
            self.notes.push(note.clone());
        }
        let sun_dir = if look.daylight { self.daylight.sun_direction } else { [-0.45, -0.55, 0.70] };
        let ss = self.sun_shadow.get_or_insert_with(|| {
            crate::sun_shadow::SunShadowGpu::new(
                gpu,
                &pipelines.sun_shadow_layout,
                &pipelines.sun_shadow_dummy,
            )
        });
        let uploaded = ss.prepare(
            gpu,
            frame,
            view.target,
            view.distance,
            sun_dir,
            &plan,
            self.sun_shadow_budget.control,
        );
        (true, uploaded)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_coarse_surface(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        key: (u8, ChunkKey),
        coarse_face: u8,
        finer_face: u8,
        finer_27: u32,
    ) -> u64 {
        let Some(src) = frame
            .surfaces
            .get(&key)
            .cloned()
            .or_else(|| self.surfaces.get(&key).map(|gs| Arc::clone(&gs.source)))
        else {
            return 0;
        };
        let per_chunk = self.per_chunk_draw;
        let stitches_on = !self.disable_coarse_stitches;
        let skirts_on = !self.disable_finer_skirts && key.0 == self.effective_surface_min_level(frame);
        let want_key = (coarse_face, finer_face, finer_27, stitches_on, skirts_on, per_chunk);
        let up_to_date = self.surfaces.get(&key).is_some_and(|gs| {
            gs.count != u32::MAX
                && Arc::ptr_eq(&gs.source, &src)
                && gs.index_key == want_key
                && if per_chunk {
                    gs.buffers.is_some() || gs.count == 0
                } else {
                    gs.verts_uploaded || gs.count == 0
                }
        });
        if up_to_date {
            return 0;
        }
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        let Some((slot, same_src, was_verts_uploaded, old_vb, old_ib)) = self.surfaces.get(&key).map(|gs| {
            (gs.slot, Arc::ptr_eq(&gs.source, &src), gs.verts_uploaded, gs.vert_block, gs.idx_block)
        }) else {
            return 0;
        };
        let active = src.active_indices_with_pins(coarse_face, finer_face, finer_27, stitches_on, skirts_on);
        if active.is_empty() || (src.vertices.is_empty() && src.extra_vertices.is_empty()) {
            if let Some(vb) = old_vb {
                self.surface_vert_arena.give(vb);
            }
            if let Some(ib) = old_ib {
                self.surface_idx_arena.give(ib);
            }
            if let Some(gs) = self.surfaces.get_mut(&key) {
                gs.buffers = None;
                gs.vert_block = None;
                gs.idx_block = None;
                gs.count = 0;
                gs.source = src;
                gs.verts_uploaded = false;
                gs.index_key = want_key;
            }
            return 0;
        }
        let mut uploaded_bytes = 0u64;
        if per_chunk {
            if let Some(vb) = old_vb {
                self.surface_vert_arena.give(vb);
            }
            if let Some(ib) = old_ib {
                self.surface_idx_arena.give(ib);
            }
            let packed = src.pack_gpu();
            let verts_12: Vec<[u32; 12]> = packed
                .into_iter()
                .map(|w| [w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], slot])
                .collect();
            let v_bytes: &[u8] = bytemuck::cast_slice(&verts_12);
            let i_bytes: &[u8] = bytemuck::cast_slice(&active);
            cav_prof::count!(work, "gpu.buffers_created", 2);
            let vbuf = crate::tracked::buffer_init(
                gpu,
                crate::tracked::GpuMemoryKind::ChunkMeshes,
                "world surface slot vertices",
                v_bytes,
                wgpu::BufferUsages::VERTEX,
            );
            let ibuf = crate::tracked::buffer_init(
                gpu,
                crate::tracked::GpuMemoryKind::ChunkMeshes,
                "world surface slot indices",
                i_bytes,
                wgpu::BufferUsages::INDEX,
            );
            uploaded_bytes += (v_bytes.len() + i_bytes.len()) as u64;
            if let Some(gs) = self.surfaces.get_mut(&key) {
                gs.buffers = Some((vbuf, ibuf));
                gs.vert_block = None;
                gs.idx_block = None;
                gs.count = active.len() as u32;
                gs.source = src;
                gs.verts_uploaded = false;
                gs.index_key = want_key;
            }
            return uploaded_bytes;
        }

        // Arena vertex upload (reused across neighbour mask updates when `same_src && was_verts_uploaded`).
        let vert_block = if same_src && was_verts_uploaded && old_vb.is_some() {
            old_vb
        } else {
            if let Some(vb) = old_vb {
                self.surface_vert_arena.give(vb);
            }
            let packed = src.pack_gpu();
            let n_verts = packed.len() as u32;
            let mut got = self.surface_vert_arena.take(n_verts, self.surface_verts_cap);
            if got.is_none() {
                let (grew, up) = self.grow_surface_verts(gpu, pipelines, n_verts);
                uploaded_bytes += up;
                if grew {
                    got = self.surface_vert_arena.take(n_verts, self.surface_verts_cap);
                }
            }
            let Some(vb) = got else {
                if let Some(ib) = old_ib {
                    self.surface_idx_arena.give(ib);
                }
                if let Some(gs) = self.surfaces.get_mut(&key) {
                    gs.buffers = None;
                    gs.vert_block = None;
                    gs.idx_block = None;
                    gs.count = u32::MAX;
                    gs.verts_uploaded = false;
                }
                let note = format!(
                    "far field surfaces: vertex buffer is full ({MAX_SURFACE_VERTICES} vertices); surfaces past it are not drawn"
                );
                if !self.notes.contains(&note) {
                    self.notes.push(note);
                }
                return uploaded_bytes;
            };
            let v_bytes: &[u8] = bytemuck::cast_slice(&packed);
            uploaded_bytes += v_bytes.len() as u64;
            let sv_buf = self.surface_verts_buf.as_ref().expect("surface_verts_buf exists");
            crate::tracked::write_buffer(gpu, sv_buf, u64::from(vb.0) * SURFACE_VERTEX_BYTES as u64, v_bytes);
            Some(vb)
        };

        // Arena active index upload.
        if let Some(ib) = old_ib {
            self.surface_idx_arena.give(ib);
        }
        let n_idx = active.len() as u32;
        let mut got_ib = self.surface_idx_arena.take(n_idx, self.surface_indices_cap);
        if got_ib.is_none() {
            let (grew, up) = self.grow_surface_indices(gpu, pipelines, n_idx);
            uploaded_bytes += up;
            if grew {
                got_ib = self.surface_idx_arena.take(n_idx, self.surface_indices_cap);
            }
        }
        let Some(ib) = got_ib else {
            if let Some(vb) = vert_block {
                self.surface_vert_arena.give(vb);
            }
            if let Some(gs) = self.surfaces.get_mut(&key) {
                gs.buffers = None;
                gs.vert_block = None;
                gs.idx_block = None;
                gs.count = u32::MAX;
                gs.verts_uploaded = false;
            }
            let note = format!(
                "far field surfaces: index buffer is full ({MAX_SURFACE_INDICES} indices); surfaces past it are not drawn"
            );
            if !self.notes.contains(&note) {
                self.notes.push(note);
            }
            return uploaded_bytes;
        };
        let i_bytes: &[u8] = bytemuck::cast_slice(&active);
        uploaded_bytes += i_bytes.len() as u64;
        let si_buf = self.surface_indices_buf.as_ref().expect("surface_indices_buf exists");
        crate::tracked::write_buffer(gpu, si_buf, u64::from(ib.0) * 4, i_bytes);

        if let Some(gs) = self.surfaces.get_mut(&key) {
            gs.buffers = None;
            gs.vert_block = vert_block;
            gs.idx_block = Some(ib);
            gs.count = n_idx;
            gs.source = src;
            gs.verts_uploaded = true;
            gs.index_key = want_key;
        }
        uploaded_bytes
    }

    #[allow(clippy::too_many_arguments)]
    /// Prepares a camera pane's world draw list through [`Handover`] (`TASK-S25-60`, `TASK-S25-64`,
    /// `TASK-S25-59`): meshes and uploads resident level-0 chunks into [`QuadArena`] and smooth
    /// coarse bricks into `SurfaceArena` (or fallback [`QuadArena`]), steps the one-way handover
    /// with `ready` = resident, meshed and uploaded, seals `2:1` boundary masks and transition
    /// stitches/skirts against the final drawn partition, reports GPU readiness back to streaming,
    /// and feeds [`Self::swap_log`] the handover's drawn list.
    pub fn prepare_handover(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        view: &ViewSpec,
        camera: &Camera,
        pixels: [u32; 2],
        complete: bool,
        handover_in: &CutHandover,
    ) -> Option<WorldDraw> {
        self.prepare_handover_with_hiz(
            gpu,
            pipelines,
            frame,
            view,
            camera,
            pixels,
            complete,
            handover_in,
            None,
        )
    }

    fn handle_brick_ready(&mut self, item: (u8, ChunkKey), then: [bool; 6], data: ChunkMeshData) {
        if let Some((brick, sent_around, smear, cell_ref, sway_hash)) = self.sent_bricks.remove(&item)
            && sent_around == then
        {
            self.ready_bricks.insert(item, (brick, then, smear, cell_ref, sway_hash, data));
        }
    }

    fn handle_brick_refused(&mut self, item: (u8, ChunkKey), why: String, refused_notes: &mut Vec<String>) {
        if let Some((brick, ..)) = self.sent_bricks.remove(&item)
            && !self.refused_bricks.get(&item).is_some_and(|b| Arc::ptr_eq(b, &brick))
        {
            self.refused_bricks.insert(item, brick);
            refused_notes.push(why);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_handover_with_hiz(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        view: &ViewSpec,
        camera: &Camera,
        pixels: [u32; 2],
        complete: bool,
        handover_in: &CutHandover,
        hiz: Option<(&HizCullFrame, bool)>,
    ) -> Option<WorldDraw> {
        let grid = frame.grid?;
        self.notes.clear();
        self.marched = 0.0;
        if self.world != frame.world {
            self.reset_for_world(frame.world);
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        let look = crate::look::ResolvedLook::of(view);
        self.bake_ao |= look.ambient_occlusion;
        let want_ao = self.bake_ao && !self.cell_mesher_reference;
        let arena_buf = self.ensure_arenas(gpu, pipelines);
        let arena = &arena_buf;

        let stream_id = handover_in.gpu_ready.stream_id();
        self.prepare_seq = self.prepare_seq.wrapping_add(1);
        let seq = self.prepare_seq;
        let prev_handovers_len = self.handovers.len();
        self.handovers.retain(|&id, p| id == stream_id || p.ready.is_alive());
        if self.handovers.len() >= MAX_HANDOVER_STREAMS
            && !self.handovers.contains_key(&stream_id)
            && let Some(oldest_id) =
                self.handovers.iter().min_by_key(|(_, p)| p.last_prepare).map(|(&id, _)| id)
        {
            self.handovers.remove(&oldest_id);
        }
        if self.handovers.len() != prev_handovers_len {
            self.handover_evict_dirty = true;
        }
        let handover_options = self.handover_options;
        let stream_is_empty = {
            let entry = self.handovers.entry(stream_id).or_insert_with(|| PaneHandover {
                handover: Handover::with_options(handover_options),
                ready: handover_in.gpu_ready.downgrade(),
                last_prepare: seq,
                swap_log: None,
                last_reported: None,
                drawn_epoch: 0,
                l0_todo_empty: None,
                step_cache: None,
            });
            entry.handover.set_options(handover_options);
            entry.ready = handover_in.gpu_ready.downgrade();
            entry.last_prepare = seq;
            entry.handover.is_empty()
        };

        let effective_complete =
            complete || (stream_is_empty && frame.pending == 0 && self.meshes_a_frame.is_none());

        // Drop GPU copies that are neither drawn by any active pane's handover nor resident in `frame`.
        let need_top_evict = frame.revision == 0
            || self.last_evict_rev != Some((frame.world, frame.revision))
            || self.handover_evict_dirty;
        if need_top_evict {
            scratch.evict_meshes.clear();
            scratch.evict_meshes.extend(
                self.meshes
                    .keys()
                    .chain(self.empty.keys())
                    .copied()
                    .filter(|k| !self.any_handover_contains((0, *k)) && !frame.chunks.contains_key(k)),
            );
            for &k in &scratch.evict_meshes {
                self.drop_mesh(k);
            }
            scratch.evict_surfaces.clear();
            scratch.evict_surfaces.extend(
                self.surfaces
                    .keys()
                    .copied()
                    .filter(|item| !self.any_handover_contains(*item) && !self.use_surface_for(frame, item)),
            );
            for &item in &scratch.evict_surfaces {
                self.drop_surface(item);
            }
            scratch.evict_bricks.clear();
            scratch.evict_bricks.extend(self.bricks.keys().copied().filter(|item| {
                self.use_surface_for(frame, item)
                    || (!self.any_handover_contains(*item) && !frame.bricks.contains_key(item))
            }));
            for &item in &scratch.evict_bricks {
                self.drop_brick(item);
            }
            self.last_evict_rev = (frame.revision != 0).then_some((frame.world, frame.revision));
            self.handover_evict_dirty = false;
        }

        let eye = camera.origin + camera.eye;
        let buried_drawn = self.buried_faces_drawn;
        let cull_undrawn = self.cull_against_undrawn_resident;
        let accept_stale = self.accept_stale_meshes;
        let use_cell_ref = self.cell_mesher_reference;
        let per_chunk = self.per_chunk_draw;
        let most = self.meshes_a_frame.map_or(MAX_MESHES_PER_DRAW, |n| n.min(MAX_MESHES_PER_DRAW));
        let off_frame = self.background && !effective_complete && self.meshes_a_frame.is_none();
        let mut uploaded_bytes: u64 = 0;
        let arena_room = MAX_WORLD_QUADS as u32;
        let flags = u16::from(accept_stale)
            | (u16::from(buried_drawn) << 1)
            | (u16::from(cull_undrawn) << 2)
            | (u16::from(effective_complete) << 3)
            | (u16::from(want_ao) << 4)
            | (u16::from(use_cell_ref) << 5)
            | (u16::from(per_chunk) << 6)
            | (u16::from(self.disable_coarse_stitches) << 7)
            | (u16::from(self.disable_finer_skirts) << 8)
            | (u16::from(self.smear_coarse_subblock_materials) << 9)
            | (u16::from(self.ao_diagonal_unflipped) << 10);

        let l0_skip = frame.revision != 0
            && self.full.is_none()
            && self.sent_near.is_empty()
            && self.mesher.as_ref().is_none_or(|m| m.in_flight.iter().all(|k| k.0 != 0))
            && self
                .handovers
                .get(&stream_id)
                .and_then(|p| p.l0_todo_empty.as_ref().map(|c| (c, p.drawn_epoch)))
                .is_some_and(|(c, ep)| {
                    c.world == frame.world
                        && c.revision == frame.revision
                        && c.seal_epoch == self.seal_cache_epoch
                        && c.handover_drawn_epoch == ep
                        && c.sway_rules_hash == self.sway_rules_hash
                        && c.flags == flags
                        && c.effective_complete == effective_complete
                        && c.wanted == handover_in.wanted
                        && c.needed == handover_in.needed
                        && c.initial == handover_in.initial
                });

        let mut near: Vec<(ChunkKey, &Arc<ChunkCells>)> = Vec::new();
        let make_buffers = |mesh: &mut Mesh, slot: u32| {
            for quad in mesh.vertices.as_chunks_mut::<4>().0 {
                set_corner_bits(quad);
                for vertex in quad {
                    vertex.cell[3] = slot as u16;
                }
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
            (
                buffer(
                    "world slot vertices",
                    bytemuck::cast_slice(&mesh.vertices),
                    wgpu::BufferUsages::VERTEX,
                ),
                buffer("world slot indices", bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
            )
        };
        let glow_mask = glow_mask_of(&frame.glow);
        let sway_kinds = Arc::clone(&self.sway_kinds);

        let meshing = web_time::Instant::now();
        let mut skipped = 0usize;
        if l0_skip {
            if off_frame && self.mesher.as_ref().is_some_and(|m| !m.in_flight.is_empty()) {
                let events = self.mesher.as_mut().expect("checked above").done();
                scratch.refused_notes.clear();
                for event in events {
                    match event {
                        DoneEvent::Ready { item: (0, _), .. } | DoneEvent::Refused { item: (0, _), .. } => {}
                        DoneEvent::Ready { item: (lvl, key), around: then, data, .. } => {
                            self.handle_brick_ready((lvl, key), then, data);
                        }
                        DoneEvent::Refused { item: (lvl, key), why, .. } => {
                            self.handle_brick_refused((lvl, key), why, &mut scratch.refused_notes);
                        }
                    }
                }
                for why in scratch.refused_notes.drain(..) {
                    if !self.notes.contains(&why) {
                        self.notes.push(why);
                    }
                }
            }
        } else {
            scratch.candidate_l0.clear();
            for &(l, k) in handover_in.wanted.iter().chain(&handover_in.needed).chain(&handover_in.initial) {
                if l == 0 {
                    scratch.candidate_l0.insert(k);
                }
            }
            if let Some(pane_entry) = self.handovers.get(&stream_id) {
                for (l, k) in pane_entry.handover.drawn_iter() {
                    if l == 0 && frame.chunks.contains_key(&k) {
                        scratch.candidate_l0.insert(k);
                    }
                }
            }
            near.reserve(scratch.candidate_l0.len());
            scratch.near_keys.clear();
            if scratch.candidate_l0.len().saturating_mul(8) < frame.chunks.len() {
                for &k in &scratch.candidate_l0 {
                    if let Some(c) = frame.chunks.get(&k) {
                        near.push((k, c));
                        scratch.near_keys.insert(k);
                    }
                }
            } else {
                for (k, c) in frame.chunks.iter() {
                    if scratch.candidate_l0.contains(k) {
                        near.push((*k, c));
                        scratch.near_keys.insert(*k);
                    }
                }
            }

            scratch.drawn_l0_before.clear();
            if let Some(p) = self.handovers.get(&stream_id) {
                for &k in self.meshes.keys().chain(self.empty.keys()) {
                    if p.handover.contains((0, k)) {
                        scratch.drawn_l0_before.insert(k);
                    }
                }
            }
            let initial_occluders = if effective_complete || accept_stale {
                &scratch.near_keys
            } else {
                &scratch.drawn_l0_before
            };
            let mut todo = self.to_mesh(&near, initial_occluders, frame, eye);
            let fingerprint = self.fingerprint(&todo);
            match &self.full {
                Some((at, notes)) if *at == fingerprint => {
                    self.notes.extend(notes.iter().cloned());
                    todo.clear();
                }
                _ => self.full = None,
            }

            let neighbours_of_with =
                |occluders: &HashSet<ChunkKey>, key: ChunkKey| -> [Option<Arc<ChunkCells>>; 6] {
                    if buried_drawn {
                        return std::array::from_fn(|_| None);
                    }
                    std::array::from_fn(|face| {
                        let d = AROUND[face];
                        let nb = ChunkKey::new(
                            key.x + i64::from(d[0]),
                            key.y + i64::from(d[1]),
                            key.z + i64::from(d[2]),
                        );
                        if !cull_undrawn && !occluders.contains(&nb) {
                            return None;
                        }
                        frame.chunks.get(&nb).cloned()
                    })
                };
            let mesh_of_with = |occluders: &HashSet<ChunkKey>, key: ChunkKey, cells: &ChunkCells| {
                cav_prof::span!(L2, "chunk.mesh");
                let around = neighbours_of_with(occluders, key);
                mesh_chunk_for_world(
                    cells,
                    around.each_ref().map(Option::as_deref),
                    want_ao,
                    use_cell_ref,
                    &sway_kinds,
                )
            };

            if off_frame {
                let threads = cav_sim::read::threads().max(1);
                let mut ready: Vec<ReadyChunk> = Vec::new();
                scratch.near_ptr.clear();
                scratch.near_ptr.extend(near.iter().map(|(k, c)| (*k, Arc::as_ptr(*c) as usize)));
                let near_flags_of = |k: ChunkKey| -> [bool; 6] {
                    AROUND.map(|d| {
                        scratch.near_keys.contains(&ChunkKey::new(
                            k.x + i64::from(d[0]),
                            k.y + i64::from(d[1]),
                            k.z + i64::from(d[2]),
                        ))
                    })
                };
                let mut ready_now = ready_l0_keys(&near, &self.meshes, &self.empty);
                self.refused_meshes
                    .retain(|k, c| scratch.near_ptr.get(k).is_some_and(|&p| p == Arc::as_ptr(c) as usize));
                scratch.refused_notes.clear();
                {
                    let events = {
                        let mesher = self.mesher.get_or_insert_with(|| mesher::Mesher::new(threads));
                        mesher.done()
                    };
                    for event in events {
                        match event {
                            DoneEvent::Ready { item: (0, key), cells, around: then, data } => {
                                let was_near = self.sent_near.remove(&key);
                                if accept_stale {
                                    ready_now.insert(key);
                                    ready.push((key, cells, then, data));
                                    continue;
                                }
                                if was_near.is_none() {
                                    continue;
                                }
                                if scratch
                                    .near_ptr
                                    .get(&key)
                                    .is_some_and(|&p| p == Arc::as_ptr(&cells) as usize)
                                {
                                    ready_now.insert(key);
                                    ready.push((key, cells, then, data));
                                }
                            }
                            DoneEvent::Ready { item: (lvl, key), around: then, data, .. } => {
                                self.handle_brick_ready((lvl, key), then, data);
                            }
                            DoneEvent::Refused { item: (0, key), cells, why } => {
                                self.sent_near.remove(&key);
                                if !self.refused_meshes.get(&key).is_some_and(|c| Arc::ptr_eq(c, &cells)) {
                                    self.refused_meshes.insert(key, cells);
                                    scratch.refused_notes.push(why);
                                }
                            }
                            DoneEvent::Refused { item: (lvl, key), why, .. } => {
                                self.handle_brick_refused((lvl, key), why, &mut scratch.refused_notes);
                            }
                        }
                    }
                    let mesher = self.mesher.get_or_insert_with(|| mesher::Mesher::new(threads));
                    if !accept_stale && !self.sent_near.is_empty() {
                        scratch.stale_sent.clear();
                        scratch.stale_sent.extend(
                            self.sent_near.keys().copied().filter(|k| !scratch.near_ptr.contains_key(k)),
                        );
                        for &k in &scratch.stale_sent {
                            self.sent_near.remove(&k);
                            mesher.cancel_stale((0, k), None);
                        }
                    }
                }
                for why in scratch.refused_notes.drain(..) {
                    if !self.notes.contains(&why) {
                        self.notes.push(why);
                    }
                }
                scratch.taken.clear();
                scratch.taken.extend(ready.iter().map(|r| r.0));
                if !ready.is_empty() {
                    let verts: u64 = ready.iter().map(|r| r.3.vertex_count() as u64).sum();
                    cav_prof::count!(work, "mesh.chunks_meshed", ready.len() as u64);
                    cav_prof::count!(work, "mesh.vertices", verts);
                    self.meshed += ready.len() as u64;
                    for (key, cells, now, data) in ready {
                        let sway_hash = sway_hash_for_palette(&cells.palette, &sway_kinds);
                        uploaded_bytes += self.upload_l0_mesh(
                            gpu,
                            arena,
                            arena_room,
                            &make_buffers,
                            key,
                            &cells,
                            now,
                            data,
                            sway_hash,
                            &glow_mask,
                        );
                    }
                }
                let mesher = self.mesher.get_or_insert_with(|| mesher::Mesher::new(threads));
                if self.full.is_none() && !todo.is_empty() {
                    let in_flight_cap = mesher::IN_FLIGHT_PER_THREAD * mesher.workers();
                    let mut will_send: Vec<(ChunkKey, &Arc<ChunkCells>)> = Vec::new();
                    for (_, _, key, cells) in &todo {
                        if scratch.taken.contains(key)
                            || mesher.in_flight.contains(&(0, *key))
                            || self.refused_meshes.get(key).is_some_and(|c| Arc::ptr_eq(c, cells))
                        {
                            continue;
                        }
                        if mesher.in_flight.len() + will_send.len() >= in_flight_cap {
                            break;
                        }
                        will_send.push((*key, *cells));
                    }
                    if !will_send.is_empty() {
                        let mut wave_occluders = ready_now;
                        wave_occluders.extend(will_send.iter().map(|(k, _)| *k));
                        for (key, cells) in will_send {
                            let now = around_l0(frame, &wave_occluders, key, buried_drawn, cull_undrawn);
                            let neighbours = neighbours_of_with(&wave_occluders, key);
                            let need_rigid = !use_cell_ref && palette_has_sway(&cells.palette, &sway_kinds);
                            let skirts = std::array::from_fn(|face| {
                                mesh_wire::NeighbourSkirt::from_cells(
                                    neighbours[face].as_deref(),
                                    face,
                                    &sway_kinds,
                                    need_rigid,
                                )
                            });
                            self.sent_near.insert(key, near_flags_of(key));
                            mesher.send(
                                (0, key),
                                Arc::clone(cells),
                                skirts,
                                now,
                                want_ao,
                                use_cell_ref,
                                !per_chunk,
                                Arc::clone(&sway_kinds),
                                cav_prof::context(),
                            );
                        }
                    }
                }
                let l0_in_flight = mesher.in_flight.iter().filter(|k| k.0 == 0).count();
                skipped = todo
                    .iter()
                    .filter(|t| {
                        !scratch.taken.contains(&t.2)
                            && !self.refused_meshes.get(&t.2).is_some_and(|c| Arc::ptr_eq(c, t.3))
                    })
                    .count()
                    + l0_in_flight;
            } else {
                if !effective_complete && todo.len() > most {
                    skipped = todo.len() - most;
                    todo.truncate(most);
                }
                let mut processed = 0usize;
                if !todo.is_empty() {
                    let threads = cav_sim::read::threads().max(1);
                    scratch.batch_occluders.clear();
                    if effective_complete || accept_stale {
                        scratch.batch_occluders.extend(scratch.near_keys.iter().copied());
                    } else {
                        scratch.batch_occluders.extend(scratch.drawn_l0_before.iter().copied());
                    }
                    let chunk_batch = if threads == 1 && !effective_complete && self.meshes_a_frame.is_none()
                    {
                        2
                    } else {
                        threads * 8
                    };
                    for part in todo.chunks(chunk_batch) {
                        let late = self.meshes_a_frame.is_none()
                            && meshing.elapsed().as_secs_f64() * 1e3 > MESH_MILLISECONDS;
                        if !effective_complete && processed > 0 && late {
                            break;
                        }
                        if !effective_complete && !accept_stale {
                            scratch.batch_occluders.extend(part.iter().map(|t| t.2));
                        }
                        let occ_ref = &scratch.batch_occluders;
                        let part_meshes: Vec<(Mesh, Vec<u8>)> = {
                            let n_threads = threads.min(part.len()).max(1);
                            if n_threads == 1 {
                                part.iter()
                                    .map(|(_, _, key, cells)| mesh_of_with(occ_ref, *key, cells))
                                    .collect()
                            } else {
                                let per = part.len().div_ceil(n_threads);
                                let prof_ctx = cav_prof::context();
                                std::thread::scope(|scope| {
                                    let handles: Vec<_> = part
                                        .chunks(per)
                                        .map(|share| {
                                            let mesh_of_with = &mesh_of_with;
                                            scope.spawn(move || {
                                                let _adopted = cav_prof::adopt(prof_ctx);
                                                share
                                                    .iter()
                                                    .map(|(_, _, key, cells)| {
                                                        mesh_of_with(occ_ref, *key, cells)
                                                    })
                                                    .collect::<Vec<_>>()
                                            })
                                        })
                                        .collect();
                                    handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                })
                            }
                        };
                        let mut part_verts = 0u64;
                        let mut part_ready: Vec<ReadyChunk> = Vec::with_capacity(part.len());
                        for ((_, _, key, cells), (mesh, sway_bytes)) in part.iter().zip(part_meshes) {
                            part_verts += mesh.vertices.len() as u64;
                            let now = around_l0(frame, occ_ref, *key, buried_drawn, cull_undrawn);
                            part_ready.push((
                                *key,
                                Arc::clone(cells),
                                now,
                                ChunkMeshData::Mesh { mesh, sway_bytes },
                            ));
                        }
                        cav_prof::count!(work, "mesh.chunks_meshed", part_ready.len() as u64);
                        cav_prof::count!(work, "mesh.vertices", part_verts);
                        self.meshed += part_ready.len() as u64;
                        for (key, cells, now, data) in part_ready {
                            let sway_hash = sway_hash_for_palette(&cells.palette, &sway_kinds);
                            uploaded_bytes += self.upload_l0_mesh(
                                gpu,
                                arena,
                                arena_room,
                                &make_buffers,
                                key,
                                &cells,
                                now,
                                data,
                                sway_hash,
                                &glow_mask,
                            );
                        }
                        processed += part.len();
                        if self.full.is_some() {
                            break;
                        }
                    }
                }
                skipped += todo.len() - processed;
            }
            let seal_epoch_after_l0 = self.seal_cache_epoch;
            let cache_l0_empty = todo.is_empty()
                && skipped == 0
                && self.full.is_none()
                && frame.revision != 0
                && self.sent_near.is_empty();
            if let Some(p) = self.handovers.get_mut(&stream_id) {
                p.l0_todo_empty = if cache_l0_empty {
                    Some(L0TodoEmptyCache {
                        world: frame.world,
                        revision: frame.revision,
                        seal_epoch: seal_epoch_after_l0,
                        handover_drawn_epoch: p.drawn_epoch,
                        sway_rules_hash: self.sway_rules_hash,
                        flags,
                        effective_complete,
                        wanted: handover_in.wanted.clone(),
                        needed: handover_in.needed.clone(),
                        initial: handover_in.initial.clone(),
                    })
                } else {
                    None
                };
            }
        }

        // Reserve slots and upload all resident smooth coarse surfaces (`frame.surfaces`, `level >= 1`)
        // and any fallback cubic coarse bricks (`frame.bricks` without a `frame.surfaces` entry),
        // independent of frustum so `Handover::drawn` and `SwapLog` never depend on camera orientation.
        let surface_min_level = self.effective_surface_min_level(frame);
        let far_key = FarReadyKey {
            world: frame.world,
            revision: frame.revision,
            seal_epoch: self.seal_cache_epoch,
            sway_rules_hash: self.sway_rules_hash,
            surface_min_level,
            flags,
            effective_complete,
            meshes_a_frame: self.meshes_a_frame,
            bricks_cap: self.caps.bricks,
        };
        let deadline =
            (!effective_complete && self.meshes_a_frame.is_none()).then_some((meshing, MESH_MILLISECONDS));
        let mut deferred = false;
        if frame.revision == 0 || self.far_ready_key != Some(far_key) {
            scratch.far_keys.clear();
            scratch.far_keys.extend(
                frame
                    .surfaces
                    .keys()
                    .filter(|k| self.use_surface_for(frame, k))
                    .chain(frame.bricks.keys().filter(|k| !self.use_surface_for(frame, k)))
                    .copied()
                    .filter(|(level, _)| *level > 0),
            );
            scratch.far_keys.sort_by(|a, b| {
                let da = (grid.brick_box(a.0, a.1).centre() - eye).length();
                let db = (grid.brick_box(b.0, b.1).centre() - eye).length();
                da.total_cmp(&db).then(a.cmp(b))
            });
            scratch.far_keys.dedup();

            scratch.coarse_mesh_buf.vertices.clear();
            scratch.coarse_mesh_buf.indices.clear();
            scratch.coarse_sway_buf.clear();
            let mut brick_cap_hit = false;
            for &key in &scratch.far_keys {
                if self.use_surface_for(frame, &key)
                    && let Some(surface) = frame.surfaces.get(&key)
                {
                    if self.bricks.contains_key(&key) {
                        self.drop_brick(key);
                    }
                    if !self.surfaces.contains_key(&key) {
                        let Some(slot) = self.free_bricks.pop() else {
                            self.notes.push(format!(
                                "far field: bricks past {} are not drawn (the nearest are)",
                                self.caps.bricks
                            ));
                            brick_cap_hit = true;
                            break;
                        };
                        self.surfaces.insert(
                            key,
                            GpuSurface {
                                slot,
                                buffers: None,
                                vert_block: None,
                                idx_block: None,
                                count: u32::MAX,
                                source: Arc::clone(surface),
                                verts_uploaded: false,
                                index_key: (0, 0, 0, false, false, false),
                            },
                        );
                        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
                    }
                } else if let Some(brick) = frame.bricks.get(&key)
                    && !self.surfaces.contains_key(&key)
                    && !self.bricks.contains_key(&key)
                {
                    let Some(slot) = self.free_bricks.pop() else {
                        self.notes.push(format!(
                            "far field: bricks past {} are not drawn (the nearest are)",
                            self.caps.bricks
                        ));
                        brick_cap_hit = true;
                        break;
                    };
                    self.bricks.insert(
                        key,
                        GpuBrick {
                            slot,
                            buffers: None,
                            block: None,
                            quads: 0,
                            count: u32::MAX,
                            source: Arc::clone(brick),
                            around: [false; 6],
                            smeared: false,
                            cell_ref: false,
                            per_chunk: false,
                            ao: false,
                            sway_hash: 0,
                            glow_mask: [0; 4],
                            glow_quads: Vec::new(),
                        },
                    );
                    self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
                }
            }

            scratch.drawn_coarse_before.clear();
            if let Some(p) = self.handovers.get(&stream_id) {
                for &k in self.bricks.keys() {
                    if p.handover.contains(k) {
                        scratch.drawn_coarse_before.insert(k);
                    }
                }
            }
            let stitches_on = !self.disable_coarse_stitches;
            let skirts_off = self.disable_finer_skirts;
            let mut coarse_surface_uploads = 0usize;
            for &key in &scratch.far_keys {
                if let Some(gs) = self.surfaces.get(&key) {
                    let skirts_on = !skirts_off && key.0 == surface_min_level;
                    let source_matches =
                        frame.surfaces.get(&key).is_none_or(|src| Arc::ptr_eq(&gs.source, src));
                    let buffers_ready = gs.count == 0
                        || if per_chunk {
                            gs.buffers.is_some()
                        } else {
                            gs.verts_uploaded && gs.vert_block.is_some() && gs.idx_block.is_some()
                        };
                    let already_uploaded = gs.count != u32::MAX
                        && source_matches
                        && buffers_ready
                        && gs.index_key.3 == stitches_on
                        && gs.index_key.4 == skirts_on
                        && gs.index_key.5 == per_chunk;
                    if !already_uploaded {
                        if coarse_surface_uploads >= 4
                            && deadline
                                .is_some_and(|(start, limit)| start.elapsed().as_secs_f64() * 1e3 > limit)
                        {
                            deferred = true;
                            continue;
                        }
                        uploaded_bytes += self.ensure_coarse_surface(gpu, pipelines, frame, key, 0, 0, 0);
                        coarse_surface_uploads += 1;
                    }
                } else if let Some(gb) = self.bricks.get(&key) {
                    let source_matches =
                        frame.bricks.get(&key).is_none_or(|src| Arc::ptr_eq(&gb.source, src));
                    let buffers_ready =
                        gb.quads == 0 || if per_chunk { gb.buffers.is_some() } else { gb.block.is_some() };
                    let want_sway = sway_hash_for_palette(&gb.source.cells.palette, &sway_kinds);
                    let already_uploaded = gb.count != u32::MAX
                        && source_matches
                        && buffers_ready
                        && gb.smeared == self.smear_coarse_subblock_materials
                        && gb.cell_ref == use_cell_ref
                        && gb.per_chunk == per_chunk
                        && (gb.ao || !want_ao)
                        && gb.sway_hash == want_sway;
                    if !already_uploaded {
                        let (bytes, was_deferred) = self.ensure_coarse_brick(
                            gpu,
                            arena,
                            arena_room,
                            frame,
                            &scratch.drawn_coarse_before,
                            &make_buffers,
                            &mut scratch.coarse_mesh_buf,
                            &mut scratch.coarse_sway_buf,
                            &sway_kinds,
                            key,
                            stream_id,
                            want_ao,
                            deadline,
                            true,
                            off_frame,
                        );
                        uploaded_bytes += bytes;
                        deferred |= was_deferred;
                    }
                }
            }
            if frame.revision != 0 && !deferred && !brick_cap_hit {
                self.far_ready_key = Some(FarReadyKey { seal_epoch: self.seal_cache_epoch, ..far_key });
            } else {
                self.far_ready_key = None;
            }
        }

        // Step this pane's renderer `Handover` with GPU readiness (`resident, meshed and uploaded`).
        let (step_waiting_non_empty, drawn_changed, step_waiting) = {
            let skip_step = !self.dump_frame
                && frame.revision != 0
                && self
                    .handovers
                    .get(&stream_id)
                    .and_then(|p| p.step_cache.as_ref().filter(|_| !p.handover.is_empty()))
                    .is_some_and(|sc| {
                        sc.world == frame.world
                            && sc.revision == frame.revision
                            && sc.seal_epoch == self.seal_cache_epoch
                            && sc.options == self.handover_options
                            && sc.per_chunk == per_chunk
                            && sc.tree == handover_in.tree
                            && sc.wanted == handover_in.wanted
                            && sc.needed == handover_in.needed
                    });
            if skip_step {
                let p = self.handovers.get(&stream_id).expect("checked above");
                let sc = p.step_cache.as_ref().expect("checked above");
                scratch.drawn_tmp.clear();
                scratch.drawn_tmp.extend_from_slice(&sc.drawn);
                (sc.waiting_non_empty, false, None)
            } else {
                let mut handover = self
                    .handovers
                    .get_mut(&stream_id)
                    .map(|p| std::mem::take(&mut p.handover))
                    .unwrap_or_else(|| Handover::with_options(self.handover_options));
                handover.set_options(self.handover_options);
                let mut adopted = false;
                if handover.is_empty() {
                    let _ = handover
                        .adopt(&handover_in.tree, &handover_in.initial, &|n| self.is_node_ready(frame, n));
                    adopted = true;
                }
                let (step, drawn_changed) = handover.step_checking_change(
                    &handover_in.tree,
                    &handover_in.wanted,
                    &handover_in.needed,
                    &|n| self.is_node_ready(frame, n),
                );
                handover.drawn_into(&mut scratch.drawn_tmp);
                let waiting_non_empty = !step.waiting.is_empty();
                let step_capped = step.capped;
                let waiting_dump = self.dump_frame.then_some(step.waiting);
                if let Some(p) = self.handovers.get_mut(&stream_id) {
                    p.handover = handover;
                    if drawn_changed || adopted {
                        p.drawn_epoch = p.drawn_epoch.wrapping_add(1);
                    }
                    p.step_cache = (frame.revision != 0 && !step_capped).then(|| HandoverStepCache {
                        world: frame.world,
                        revision: frame.revision,
                        seal_epoch: self.seal_cache_epoch,
                        options: self.handover_options,
                        per_chunk,
                        tree: handover_in.tree.clone(),
                        wanted: handover_in.wanted.clone(),
                        needed: handover_in.needed.clone(),
                        waiting_non_empty,
                        drawn: scratch.drawn_tmp.clone(),
                    });
                }
                (waiting_non_empty, drawn_changed, waiting_dump)
            }
        };

        {
            let frame_fp = if frame.revision != 0 { frame.revision } else { frame_seal_fingerprint(frame) };
            let frame_rev = frame.revision;
            let epoch_before = self.seal_cache_epoch;
            let pre_deferred = deferred;
            let hit = self.seal_cache.as_ref().is_some_and(|c| {
                c.key
                    == Some(SealCacheKey {
                        stream_id,
                        world: frame.world,
                        frame_fp,
                        frame_rev,
                        seal_epoch: epoch_before,
                        sway_rules_hash: self.sway_rules_hash,
                        surface_min_level,
                        flags,
                        clean: !pre_deferred,
                    })
                    && c.drawn == scratch.drawn_tmp
            });
            if !hit {
                scratch.drawn_set.clear();
                scratch.drawn_set.extend(scratch.drawn_tmp.iter().copied());
                scratch.has_finer_set.clear();
                if !self.surfaces.is_empty() {
                    scratch.has_finer_set = build_has_finer_set(&scratch.drawn_set);
                }
                scratch.drawn_l0_seal.clear();
                scratch
                    .drawn_l0_seal
                    .extend(scratch.drawn_tmp.iter().filter_map(|&(l, k)| (l == 0).then_some(k)));
                scratch.drawn_coarse_seal.clear();
                scratch.drawn_coarse_seal.extend(scratch.drawn_tmp.iter().copied().filter(|&(l, _)| l > 0));

                if !accept_stale {
                    let l0_source = |this: &Self, k: ChunkKey| -> Option<Arc<ChunkCells>> {
                        frame
                            .chunks
                            .get(&k)
                            .cloned()
                            .or_else(|| this.meshes.get(&k).map(|m| Arc::clone(&m.source)))
                            .or_else(|| this.empty.get(&k).map(|(c, _)| Arc::clone(c)))
                    };
                    scratch.to_seal.clear();
                    for &key in &scratch.drawn_l0_seal {
                        let Some(cells) = l0_source(self, key) else { continue };
                        let desired: [bool; 6] = if buried_drawn {
                            [false; 6]
                        } else {
                            AROUND.map(|d| {
                                let nb = ChunkKey::new(
                                    key.x + i64::from(d[0]),
                                    key.y + i64::from(d[1]),
                                    key.z + i64::from(d[2]),
                                );
                                if cull_undrawn {
                                    l0_source(self, nb).is_some()
                                } else {
                                    scratch.drawn_l0_seal.contains(&nb) && l0_source(self, nb).is_some()
                                }
                            })
                        };
                        let want_sway = sway_hash_for_palette(&cells.palette, &sway_kinds);
                        let up_to_date = match (self.meshes.get(&key), self.empty.get(&key)) {
                            (Some(m), _) => {
                                Arc::ptr_eq(&m.source, &cells)
                                    && m.around == desired
                                    && (!effective_complete || m.ao || !want_ao)
                                    && m.sway_hash == want_sway
                            }
                            (None, Some((c, a))) => Arc::ptr_eq(c, &cells) && *a == desired,
                            _ => false,
                        };
                        if !up_to_date {
                            scratch.to_seal.push((key, cells, desired));
                        }
                    }
                    for (key, cells, desired) in scratch.to_seal.drain(..) {
                        let safe_to_defer = match (self.meshes.get(&key), self.empty.get(&key)) {
                            (Some(m), _) => {
                                Arc::ptr_eq(&m.source, &cells) && (0..6).all(|f| !m.around[f] || desired[f])
                            }
                            (None, Some((c, a))) => {
                                Arc::ptr_eq(c, &cells) && (0..6).all(|f| !a[f] || desired[f])
                            }
                            (None, None) => false,
                        };
                        if deadline.is_some_and(|(start, limit)| {
                            safe_to_defer && start.elapsed().as_secs_f64() * 1e3 > limit
                        }) {
                            deferred = true;
                            continue;
                        }
                        self.sent_near.remove(&key);
                        self.staged.remove(&key);
                        let nbs: [Option<Arc<ChunkCells>>; 6] = std::array::from_fn(|face| {
                            if !desired[face] {
                                return None;
                            }
                            let d = AROUND[face];
                            let nb = ChunkKey::new(
                                key.x + i64::from(d[0]),
                                key.y + i64::from(d[1]),
                                key.z + i64::from(d[2]),
                            );
                            l0_source(self, nb)
                        });
                        let (mesh, sway_bytes) = {
                            cav_prof::span!(L2, "chunk.mesh");
                            mesh_chunk_for_world(
                                &cells,
                                nbs.each_ref().map(Option::as_deref),
                                want_ao,
                                use_cell_ref,
                                &sway_kinds,
                            )
                        };
                        cav_prof::count!(work, "mesh.chunks_meshed", 1);
                        cav_prof::count!(work, "mesh.vertices", mesh.vertices.len() as u64);
                        let glow_mask = glow_mask_of(&frame.glow);
                        let sway_hash = sway_hash_for_palette(&cells.palette, &sway_kinds);
                        self.meshed += 1;
                        uploaded_bytes += self.upload_l0_mesh(
                            gpu,
                            arena,
                            arena_room,
                            &make_buffers,
                            key,
                            &cells,
                            desired,
                            ChunkMeshData::Mesh { mesh, sway_bytes },
                            sway_hash,
                            &glow_mask,
                        );
                    }
                }

                scratch.surface_masks.clear();
                for &key in &scratch.drawn_tmp {
                    if key.0 == 0 {
                        continue;
                    }
                    if self.surfaces.contains_key(&key) {
                        let (c27, f27, cf, ff) = surface_neighbour_masks(
                            &scratch.drawn_set,
                            &scratch.has_finer_set,
                            key.0,
                            key.1,
                            surface_min_level,
                        );
                        scratch.surface_masks.insert(key, (c27, f27));
                        uploaded_bytes += self.ensure_coarse_surface(gpu, pipelines, frame, key, cf, ff, f27);
                    } else {
                        let (bytes, was_deferred) = self.ensure_coarse_brick(
                            gpu,
                            arena,
                            arena_room,
                            frame,
                            &scratch.drawn_coarse_seal,
                            &make_buffers,
                            &mut scratch.coarse_mesh_buf,
                            &mut scratch.coarse_sway_buf,
                            &sway_kinds,
                            key,
                            stream_id,
                            want_ao,
                            deadline,
                            false,
                            false,
                        );
                        uploaded_bytes += bytes;
                        deferred |= was_deferred;
                    }
                }
                self.seal_cache = Some(SealCache {
                    key: (!deferred).then_some(SealCacheKey {
                        stream_id,
                        world: frame.world,
                        frame_fp,
                        frame_rev,
                        seal_epoch: self.seal_cache_epoch,
                        sway_rules_hash: self.sway_rules_hash,
                        surface_min_level,
                        flags,
                        clean: true,
                    }),
                    drawn: scratch.drawn_tmp.clone(),
                    drawn_l0: scratch.drawn_l0_seal.clone(),
                    surface_masks: scratch.surface_masks.clone(),
                });
            }
        }
        self.mesh_ms = meshing.elapsed().as_secs_f64() * 1e3;
        if self.full.is_some() {
            let empty_l0 = HashSet::default();
            let post_occ = if effective_complete || accept_stale {
                &scratch.near_keys
            } else {
                self.seal_cache.as_ref().map_or(&empty_l0, |c| &c.drawn_l0)
            };
            let left = self.to_mesh(&near, post_occ, frame, eye);
            let at = self.fingerprint(&left);
            if let Some((then, _)) = &mut self.full {
                *then = at;
            }
        }
        self.incomplete = (deferred || skipped > 0 || step_waiting_non_empty) && self.full.is_none();

        if frame.revision == 0 || drawn_changed || self.handover_evict_dirty {
            scratch.evict_meshes.clear();
            scratch.evict_meshes.extend(
                self.meshes
                    .keys()
                    .chain(self.empty.keys())
                    .copied()
                    .filter(|k| !self.any_handover_contains((0, *k)) && !frame.chunks.contains_key(k)),
            );
            for &k in &scratch.evict_meshes {
                self.drop_mesh(k);
            }
            scratch.evict_surfaces.clear();
            scratch.evict_surfaces.extend(
                self.surfaces
                    .keys()
                    .copied()
                    .filter(|item| !self.any_handover_contains(*item) && !self.use_surface_for(frame, item)),
            );
            for &item in &scratch.evict_surfaces {
                self.drop_surface(item);
            }
            scratch.evict_bricks.clear();
            scratch.evict_bricks.extend(self.bricks.keys().copied().filter(|item| {
                self.use_surface_for(frame, item)
                    || (!self.any_handover_contains(*item) && !frame.bricks.contains_key(item))
            }));
            for &item in &scratch.evict_bricks {
                self.drop_brick(item);
            }
            self.last_evict_rev = (frame.revision != 0).then_some((frame.world, frame.revision));
            self.handover_evict_dirty = false;
        }

        {
            let gpu_id = self.gpu_id();
            let ready_key = ReadyReportKey { epoch: self.seal_cache_epoch, per_chunk };
            let already_reported = self.handovers.get(&stream_id).is_some_and(|p| {
                p.last_reported
                    .as_ref()
                    .is_some_and(|r| r.gpu_id == gpu_id && r.key == ready_key && r.drawn == scratch.drawn_tmp)
            }) && handover_in.gpu_ready.is_claimed_by(gpu_id);
            if !already_reported {
                if self.ready_report_key != Some(ready_key) {
                    let cache = Arc::make_mut(&mut self.ready_report_cache);
                    cache.clear();
                    for (&k, m) in &self.meshes {
                        if if per_chunk { m.buffers.is_some() } else { m.block.is_some() } {
                            cache.insert((0, k));
                        }
                    }
                    for &k in self.empty.keys() {
                        cache.insert((0, k));
                    }
                    for (&item, gs) in &self.surfaces {
                        if gs.count != u32::MAX
                            && (gs.count == 0
                                || if per_chunk {
                                    gs.buffers.is_some()
                                } else {
                                    gs.vert_block.is_some() && gs.idx_block.is_some()
                                })
                        {
                            cache.insert(item);
                        }
                    }
                    for (&item, gb) in &self.bricks {
                        if gb.count != u32::MAX
                            && (gb.quads == 0
                                || if per_chunk { gb.buffers.is_some() } else { gb.block.is_some() })
                        {
                            cache.insert(item);
                        }
                    }
                    self.ready_report_key = Some(ready_key);
                }
                handover_in.gpu_ready.report_shared(gpu_id, &self.ready_report_cache, &scratch.drawn_tmp);
                if handover_in.gpu_ready.is_claimed_by(gpu_id)
                    && let Some(p) = self.handovers.get_mut(&stream_id)
                {
                    p.last_reported =
                        Some(LastReported { gpu_id, key: ready_key, drawn: scratch.drawn_tmp.clone() });
                }
            }
        }

        std::mem::swap(&mut self.drawn, &mut scratch.drawn_tmp);
        if self.swap_log.is_some() {
            if self.swap_log_stream.is_some_and(|sid| !self.handovers.contains_key(&sid)) {
                self.swap_log_stream = None;
            }
            let primary_sid = *self.swap_log_stream.get_or_insert(stream_id);
            if primary_sid == stream_id
                && let Some(log) = &mut self.swap_log
            {
                log.observe(&self.drawn);
            }
            if let Some(p) = self.handovers.get_mut(&stream_id) {
                p.swap_log.get_or_insert_with(cav_sim::world::swap_log::SwapLog::new).observe(&self.drawn);
            }
        } else {
            self.swap_log_stream = None;
        }

        // Emit draw tables for the handover's drawn partition: L0 chunks, fallback cubic bricks,
        // then smooth coarse surfaces (`SurfaceArena`).
        let origin = camera.origin;
        if self.slots_buf.len() < MAX_WORLD_SLOTS {
            self.slots_buf.resize(MAX_WORLD_SLOTS, GpuSlot::default());
        }
        scratch.draws.clear();
        let mut draw_items: Vec<(u8, ChunkKey)> = Vec::with_capacity(self.drawn.len());
        let mut total_quads = 0u32;
        let mut chunks = Vec::with_capacity(self.meshes.len().min(self.drawn.len()));
        let chunk_cell_f32 = (grid.chunk_side() as f32) / 32.0;
        let mut max_mesh_slot = 0usize;

        let inflate = if look.visual_sway { self.wind_state.wind2[3].max(0.0) } else { 0.0 };
        for &(level, key) in &self.drawn {
            if level != 0 {
                continue;
            }
            if let Some(mesh) = self.meshes.get(&key) {
                let lo = grid.brick_lo_from(0, key, origin);
                let hi = grid.brick_lo_from(0, ChunkKey::new(key.x + 1, key.y + 1, key.z + 1), origin);
                let slot_idx = mesh.slot as usize;
                max_mesh_slot = max_mesh_slot.max(slot_idx + 1);
                self.slots_buf[slot_idx] = GpuSlot {
                    lo_cell: [lo.x as f32, lo.y as f32, lo.z as f32, chunk_cell_f32],
                    hi_pad: [hi.x as f32, hi.y as f32, hi.z as f32, inflate],
                    info: [0, 0, slot_brick_hash(0, key), 0],
                };
                let offset = mesh.block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
                scratch.draws.push([mesh.slot, mesh.count, offset, total_quads]);
                draw_items.push((0, key));
                total_quads += mesh.quads;
                chunks.push(key);
            }
        }
        let chunk_draw_end = draw_items.len();
        let chunk_quad_end = total_quads;
        let chunk_runs = if chunk_draw_end > 0 {
            vec![Run { draws: 0..chunk_draw_end, quads: 0..chunk_quad_end }]
        } else {
            Vec::new()
        };

        scratch.coarse_order.clear();
        for &(l, k) in &self.drawn {
            if l > 0 {
                scratch.coarse_order.push(((l, k), (grid.brick_box(l, k).centre() - eye).length()));
            }
        }
        scratch.coarse_order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));

        let mut max_brick_slot = MAX_CHUNK_SLOTS;
        for (key, _) in &scratch.coarse_order {
            if self.surfaces.contains_key(key) {
                continue;
            }
            let Some(gb) = self.bricks.get(key) else { continue };
            if gb.quads == 0 || gb.count == u32::MAX {
                continue;
            }
            let side = grid.brick_side(key.0);
            let lo = grid.brick_lo_from(key.0, key.1, origin);
            let hi = grid.brick_lo_from(key.0, ChunkKey::new(key.1.x + 1, key.1.y + 1, key.1.z + 1), origin);
            let cell_f32 = (side as f32) / 32.0;
            let slot_idx = gb.slot as usize;
            max_brick_slot = max_brick_slot.max(slot_idx + 1);
            self.slots_buf[slot_idx] = GpuSlot {
                lo_cell: [lo.x as f32, lo.y as f32, lo.z as f32, cell_f32],
                hi_pad: [hi.x as f32, hi.y as f32, hi.z as f32, inflate],
                info: [u32::from(key.0), 0, slot_brick_hash(key.0, key.1), 0],
            };
            let offset = gb.block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
            scratch.draws.push([gb.slot, gb.count, offset, total_quads]);
            draw_items.push(*key);
            total_quads += gb.quads;
        }
        let quad_draw_end = draw_items.len();
        let brick_runs = if quad_draw_end > chunk_draw_end {
            vec![Run { draws: chunk_draw_end..quad_draw_end, quads: chunk_quad_end..total_quads }]
        } else {
            Vec::new()
        };

        let mut total_surface_indices = 0u32;
        for (key, _) in &scratch.coarse_order {
            let Some(gs) = self.surfaces.get(key) else { continue };
            if gs.count == 0 || gs.count == u32::MAX {
                continue;
            }
            let side = grid.brick_side(key.0);
            let lo = grid.brick_lo_from(key.0, key.1, origin);
            let hi = grid.brick_lo_from(key.0, ChunkKey::new(key.1.x + 1, key.1.y + 1, key.1.z + 1), origin);
            let cell_f32 = (side as f32) / 32.0;
            let vert_base = gs.vert_block.map_or(0, |b| b.0);
            let (c27, f27) =
                self.seal_cache.as_ref().and_then(|c| c.surface_masks.get(key).copied()).unwrap_or((0, 0));
            let slot_idx = gs.slot as usize;
            max_brick_slot = max_brick_slot.max(slot_idx + 1);
            self.slots_buf[slot_idx] = GpuSlot {
                lo_cell: [lo.x as f32, lo.y as f32, lo.z as f32, cell_f32],
                hi_pad: [hi.x as f32, hi.y as f32, hi.z as f32, f32::from_bits(vert_base)],
                info: [u32::from(key.0), c27, slot_brick_hash(key.0, key.1), f27],
            };
            let offset = gs.idx_block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
            scratch.draws.push([gs.slot, gs.count, offset, total_surface_indices]);
            draw_items.push(*key);
            total_surface_indices += gs.count;
        }
        let surface_runs = if draw_items.len() > quad_draw_end {
            vec![SurfaceRun { draws: quad_draw_end..draw_items.len(), indices: 0..total_surface_indices }]
        } else {
            Vec::new()
        };

        self.frame_dump = self.dump_frame.then(|| {
            let place = |level: u8, key: ChunkKey| {
                let lo = grid.brick_lo_from(level, key, origin);
                ([lo.x as f32, lo.y as f32, lo.z as f32], grid.brick_side(level) as f32)
            };
            let mut items = Vec::new();
            for &key in &chunks {
                let (lo, side) = place(0, key);
                let quads = self.meshes.get(&key).map(|m| m.quads);
                items.push(DumpItem {
                    kind: 'C',
                    level: 0,
                    key,
                    lo,
                    side,
                    selected: true,
                    in_order: true,
                    mode: String::new(),
                    quads,
                    octants: 0,
                });
            }
            for &(key, _) in &scratch.coarse_order {
                let (lo, side) = place(key.0, key.1);
                let quads = if let Some(gs) = self.surfaces.get(&key) {
                    (gs.count != u32::MAX && gs.count > 0).then_some(gs.count / 3)
                } else {
                    self.bricks.get(&key).and_then(|gb| (gb.count != u32::MAX).then_some(gb.quads))
                };
                items.push(DumpItem {
                    kind: 'B',
                    level: key.0,
                    key: key.1,
                    lo,
                    side,
                    selected: true,
                    in_order: true,
                    mode: "Opaque".to_string(),
                    quads,
                    octants: 0,
                });
            }
            if let Some(waiting) = &step_waiting {
                for &(level, key) in waiting {
                    let (lo, side) = place(level, key);
                    items.push(DumpItem {
                        kind: 'U',
                        level,
                        key,
                        lo,
                        side,
                        selected: true,
                        in_order: false,
                        mode: String::new(),
                        quads: None,
                        octants: 0,
                    });
                }
            }
            FrameDump { view_proj: camera.view_proj.to_f32(), items }
        });

        let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|v| v as f32));
        let mut morph_scale = if self.disable_geomorph || view.seams == cav_sim::world::clipmap::Seams::Off {
            0.0
        } else if let Some(ms) = self.morph_scale_override {
            ms
        } else if view.projection == cav_sim::Projection::Orthographic {
            0.0
        } else {
            handover_in.morph_scale
        };
        if self.plant_temporal_morph_jitter && morph_scale > 0.0 {
            self.jitter_phase ^= 1;
            morph_scale *= if self.jitter_phase != 0 { 1.08 } else { 0.92 };
        }
        let band_override = match self.fixed_morph {
            Some(m) => [m, 1.0, 0.0, 0.0],
            None => [0.0, 0.0, 0.0, 0.0],
        };
        let rules_on = look.voxel_colour && !frame.colour_rules.is_empty();
        let glow_mask = glow_mask_of(&frame.glow);
        let mut uniform = self.build_world_uniform(
            &grid,
            camera,
            view,
            pixels,
            look,
            quad_draw_end as u32,
            scratch.draws.len() as u32,
            morph_scale,
            band_override,
            rules_on,
            !frame.glow.is_empty(),
        );
        let emitter_quads =
            self.collect_emitter_quads(frame, &draw_items, &glow_mask, look.emitter_light, want_ao);
        let splat_uniform = self.build_splat_uniform(&uniform, pixels);
        let (sun_shadows_on, ss_bytes) =
            self.prepare_sun_shadows_for_draw(gpu, pipelines, frame, view, pixels, look);
        if let Some(note) = lod_budget_note(handover_in)
            && !self.notes.contains(&note)
        {
            self.notes.push(note);
        }
        let draws_slice = &scratch.draws;
        self.upload_frame_buffers(
            gpu,
            pipelines,
            frame,
            &mut uniform,
            &planes,
            draws_slice,
            chunk_draw_end,
            max_mesh_slot,
            max_brick_slot,
            rules_on,
            uploaded_bytes + ss_bytes,
            camera.near as f32,
            view.projection == cav_sim::Projection::Orthographic,
            hiz,
        );
        self.scratch = scratch;
        Some(WorldDraw {
            chunks,
            draw_items,
            chunk_runs,
            brick_runs,
            surface_runs,
            emitter_light: look.emitter_light,
            light_volume: look.emitter_light && look.emissive_quality.has_light_volume(),
            daylight: look.daylight,
            sun_shadows: sun_shadows_on,
            emitter_quads,
            splat_uniform,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_l0_mesh<F>(
        &mut self,
        gpu: &Gpu,
        arena: &wgpu::Buffer,
        arena_room: u32,
        make_buffers: &F,
        key: ChunkKey,
        cells: &Arc<ChunkCells>,
        now: [bool; 6],
        data: ChunkMeshData,
        sway_hash: u64,
        mesh_glow_mask: &[u64; 4],
    ) -> u64
    where
        F: Fn(&mut Mesh, u32) -> (crate::tracked::TrackedBuffer, crate::tracked::TrackedBuffer),
    {
        let mut uploaded_bytes = 0u64;
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        let old = self.meshes.remove(&key);
        if let Some(old) = &old {
            self.vertices -= old.vertex_count;
        }
        let quads = data.quad_count();
        if quads == 0 {
            if let Some(old) = old {
                self.free_meshes.push(old.slot);
                if let Some(block) = old.block {
                    self.quads.give(block);
                }
            }
            self.empty.insert(key, (Arc::clone(cells), now));
            return 0;
        }
        self.empty.remove(&key);
        let vertex_count = (quads as usize) * 4;
        let index_count = quads * 6;
        let reached = if self.vertices + vertex_count > self.caps.vertices {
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
            if let Some(old) = old {
                self.vertices += old.vertex_count;
                self.meshes.insert(key, old);
            }
            if !self.notes.contains(&note) {
                self.notes.push(note.clone());
            }
            match &mut self.full {
                Some((_, notes)) if !notes.contains(&note) => notes.push(note),
                Some(_) => {}
                None => self.full = Some((0, vec![note])),
            }
            return 0;
        }
        let old_block = old.as_ref().and_then(|o| o.block);
        let block = if self.per_chunk_draw {
            if let Some(b) = old_block {
                self.quads.give(b);
            }
            None
        } else {
            let mut got = self.quads.take(quads, arena_room);
            let mut old_given = false;
            if got.is_none()
                && let Some(b) = old_block
            {
                self.quads.give(b);
                old_given = true;
                got = self.quads.take(quads, arena_room);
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
                        "near field quads: the world's quad buffer is full ({arena_room} quads); meshes past it are not drawn"
                    );
                    if let Some(old) = old {
                        self.vertices += old.vertex_count;
                        self.meshes.insert(key, old);
                    }
                    if !self.notes.contains(&note) {
                        self.notes.push(note.clone());
                    }
                    match &mut self.full {
                        Some((_, notes)) if !notes.contains(&note) => notes.push(note),
                        Some(_) => {}
                        None => self.full = Some((0, vec![note])),
                    }
                    return 0;
                }
            }
        };
        let slot = match &old {
            Some(old) => old.slot,
            None => self.free_meshes.pop().expect("a free slot, checked above"),
        };
        let ao = data.ao();
        let has_glow = palette_has_glow(&cells.palette, mesh_glow_mask);
        let (buffers, packed_cache) = match data {
            ChunkMeshData::Packed { quads: packed, ao } => {
                if self.per_chunk_draw {
                    let mut mesh = unpack_quads_to_mesh(&packed, ao, slot as u16);
                    let bufs = make_buffers(&mut mesh, slot);
                    uploaded_bytes += (mesh.vertices.len() * size_of::<ChunkVertex>()
                        + mesh.indices.len() * size_of::<u32>()) as u64;
                    (Some(bufs), has_glow.then_some(packed))
                } else {
                    (None, (block.is_some() || has_glow).then_some(packed))
                }
            }
            ChunkMeshData::Mesh { mut mesh, sway_bytes } => {
                let packed = if block.is_some() || has_glow {
                    Some(pack_quads_with_sway(&mesh, &sway_bytes))
                } else {
                    None
                };
                let bufs = self.per_chunk_draw.then(|| make_buffers(&mut mesh, slot));
                if bufs.is_some() {
                    uploaded_bytes += (mesh.vertices.len() * size_of::<ChunkVertex>()
                        + mesh.indices.len() * size_of::<u32>()) as u64;
                }
                (bufs, packed)
            }
        };
        if let Some((at, _)) = block
            && let Some(packed) = packed_cache.as_deref()
        {
            let quad_bytes: &[u8] = bytemuck::cast_slice(packed);
            uploaded_bytes += quad_bytes.len() as u64;
            crate::tracked::write_buffer(gpu, arena, u64::from(at) * 8, quad_bytes);
        }
        let glow_quads = if has_glow {
            packed_cache
                .as_deref()
                .map(|p| extract_glow_quads_from_packed(p, mesh_glow_mask))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        self.vertices += vertex_count;
        self.meshes.insert(
            key,
            GpuMesh {
                slot,
                buffers,
                block,
                quads,
                count: index_count,
                vertex_count,
                source: Arc::clone(cells),
                around: now,
                ao,
                sway_hash,
                glow_mask: *mesh_glow_mask,
                glow_quads,
            },
        );
        uploaded_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_brick_data<F>(
        &mut self,
        gpu: &Gpu,
        arena: &wgpu::Buffer,
        arena_room: u32,
        frame: &WorldFrame,
        make_buffers: &F,
        key: (u8, ChunkKey),
        src_brick: Arc<Brick>,
        around_now: [bool; 6],
        smear: bool,
        use_cell_ref: bool,
        want_sway: u64,
        data: ChunkMeshData,
    ) -> u64
    where
        F: Fn(&mut Mesh, u32) -> (crate::tracked::TrackedBuffer, crate::tracked::TrackedBuffer),
    {
        let per_chunk = self.per_chunk_draw;
        let Some((slot, old_block)) = self.bricks.get(&key).map(|gb| (gb.slot, gb.block)) else {
            return 0;
        };
        let quads = data.quad_count();
        let data_ao = data.ao();
        if quads == 0 {
            if let Some(old_b) = old_block {
                self.quads.give(old_b);
            }
            if let Some(gb) = self.bricks.get_mut(&key) {
                gb.buffers = None;
                gb.block = None;
                gb.quads = 0;
                gb.count = 0;
                gb.source = src_brick;
                gb.around = around_now;
                gb.smeared = smear;
                gb.cell_ref = use_cell_ref;
                gb.per_chunk = per_chunk;
                gb.ao = data_ao;
                gb.sway_hash = want_sway;
            }
            return 0;
        }
        let block = if per_chunk {
            if let Some(old_b) = old_block {
                self.quads.give(old_b);
            }
            None
        } else {
            let mut got = self.quads.take(quads, arena_room);
            let mut old_given = false;
            if got.is_none()
                && let Some(b) = old_block
            {
                self.quads.give(b);
                old_given = true;
                got = self.quads.take(quads, arena_room);
                if got.is_none() {
                    let again = self.quads.take_exact(b);
                    debug_assert!(again, "the old coarse block is taken back");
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
                        "far field quads: the world's quad buffer is full ({arena_room} quads); bricks past it are not drawn"
                    );
                    if !self.notes.contains(&note) {
                        self.notes.push(note);
                    }
                    return 0;
                }
            }
        };
        let mut uploaded_bytes = 0u64;
        let brick_glow_mask = glow_mask_of(&frame.glow);
        let has_glow = palette_has_glow(&src_brick.cells.palette, &brick_glow_mask);
        let (buffers, packed_cache) = match data {
            ChunkMeshData::Packed { quads: packed, ao } => {
                if per_chunk {
                    let mut mesh = unpack_quads_to_mesh(&packed, ao, slot as u16);
                    let bufs = make_buffers(&mut mesh, slot);
                    uploaded_bytes += (mesh.vertices.len() * size_of::<ChunkVertex>()
                        + mesh.indices.len() * size_of::<u32>()) as u64;
                    (Some(bufs), has_glow.then_some(packed))
                } else {
                    (None, (block.is_some() || has_glow).then_some(packed))
                }
            }
            ChunkMeshData::Mesh { mut mesh, sway_bytes } => {
                let packed = if block.is_some() || has_glow {
                    Some(pack_quads_with_sway(&mesh, &sway_bytes))
                } else {
                    None
                };
                let bufs = per_chunk.then(|| make_buffers(&mut mesh, slot));
                if bufs.is_some() {
                    uploaded_bytes += (mesh.vertices.len() * size_of::<ChunkVertex>()
                        + mesh.indices.len() * size_of::<u32>()) as u64;
                }
                (bufs, packed)
            }
        };
        if let Some((at, _)) = block
            && let Some(packed) = packed_cache.as_deref()
        {
            let quad_bytes: &[u8] = bytemuck::cast_slice(packed);
            uploaded_bytes += quad_bytes.len() as u64;
            crate::tracked::write_buffer(gpu, arena, u64::from(at) * 8, quad_bytes);
        }
        let glow_quads = if has_glow {
            packed_cache
                .as_deref()
                .map(|p| extract_glow_quads_from_packed(p, &brick_glow_mask))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if let Some(gb) = self.bricks.get_mut(&key) {
            gb.buffers = buffers;
            gb.block = block;
            gb.quads = quads;
            gb.count = quads * 6;
            gb.source = src_brick;
            gb.around = around_now;
            gb.smeared = smear;
            gb.cell_ref = use_cell_ref;
            gb.per_chunk = per_chunk;
            gb.ao = data_ao;
            gb.sway_hash = want_sway;
            gb.glow_mask = brick_glow_mask;
            gb.glow_quads = glow_quads;
        }
        uploaded_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_coarse_brick<F>(
        &mut self,
        gpu: &Gpu,
        arena: &wgpu::Buffer,
        arena_room: u32,
        frame: &WorldFrame,
        drawn_coarse: &HashSet<(u8, ChunkKey)>,
        make_buffers: &F,
        coarse_mesh_buf: &mut Mesh,
        coarse_sway_bytes: &mut Vec<u8>,
        sway_kinds: &Arc<[SwayKind]>,
        key: (u8, ChunkKey),
        stream_id: u64,
        want_ao: bool,
        deadline: Option<(web_time::Instant, f64)>,
        allow_defer_unmeshed: bool,
        off_frame: bool,
    ) -> (u64, bool)
    where
        F: Fn(&mut Mesh, u32) -> (crate::tracked::TrackedBuffer, crate::tracked::TrackedBuffer),
    {
        let brick_source =
            |bricks: &HashMap<(u8, ChunkKey), GpuBrick>, k: &(u8, ChunkKey)| -> Option<Arc<Brick>> {
                frame.bricks.get(k).cloned().or_else(|| bricks.get(k).map(|gb| Arc::clone(&gb.source)))
            };
        let Some(src_brick) = brick_source(&self.bricks, &key) else { return (0, false) };
        let buried_drawn = self.buried_faces_drawn;
        let cull_undrawn = self.cull_against_undrawn_resident;
        let smear = self.smear_coarse_subblock_materials;
        let use_cell_ref = self.cell_mesher_reference;
        let per_chunk = self.per_chunk_draw;
        // Another active pane sharing `key` may not draw neighbour `nb` (e.g. a closer pane
        // refined `nb` to L0): keep that boundary face open so panes never ping-pong `around`.
        let other_pane_needs_open = |nb: (u8, ChunkKey)| -> bool {
            self.handovers
                .iter()
                .any(|(&sid, p)| sid != stream_id && p.handover.contains(key) && !p.handover.contains(nb))
        };
        let around_now: [bool; 6] = std::array::from_fn(|face| {
            if buried_drawn {
                return false;
            }
            let d = AROUND[face];
            let nb = (
                key.0,
                ChunkKey::new(
                    key.1.x + i64::from(d[0]),
                    key.1.y + i64::from(d[1]),
                    key.1.z + i64::from(d[2]),
                ),
            );
            if brick_source(&self.bricks, &nb).is_none() || other_pane_needs_open(nb) {
                return false;
            }
            cull_undrawn || drawn_coarse.contains(&nb)
        });
        let want_sway = sway_hash_for_palette(&src_brick.cells.palette, sway_kinds);
        let up_to_date = self.bricks.get(&key).is_some_and(|gb| {
            gb.count != u32::MAX
                && Arc::ptr_eq(&gb.source, &src_brick)
                && gb.around == around_now
                && gb.smeared == smear
                && gb.cell_ref == use_cell_ref
                && gb.per_chunk == per_chunk
                && (gb.ao || !want_ao)
                && gb.sway_hash == want_sway
        });
        if up_to_date {
            return (0, false);
        }
        if let Some((r_brick, r_around, r_smear, r_cell_ref, r_sway_hash, data)) =
            self.ready_bricks.remove(&key)
            && Arc::ptr_eq(&r_brick, &src_brick)
            && r_around == around_now
            && r_smear == smear
            && r_cell_ref == use_cell_ref
            && r_sway_hash == want_sway
            && (data.ao() || !want_ao)
        {
            self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
            let bytes = self.upload_brick_data(
                gpu,
                arena,
                arena_room,
                frame,
                make_buffers,
                key,
                src_brick,
                around_now,
                smear,
                use_cell_ref,
                want_sway,
                data,
            );
            return (bytes, false);
        }
        let unmeshed = self.bricks.get(&key).is_some_and(|gb| gb.count == u32::MAX);
        if off_frame && allow_defer_unmeshed && unmeshed {
            if self.refused_bricks.get(&key).is_some_and(|b| Arc::ptr_eq(b, &src_brick)) {
                return (0, false);
            }
            let nb_bricks: [Option<Arc<Brick>>; 6] = std::array::from_fn(|face| {
                if !around_now[face] {
                    return None;
                }
                let d = AROUND[face];
                let nb = (
                    key.0,
                    ChunkKey::new(
                        key.1.x + i64::from(d[0]),
                        key.1.y + i64::from(d[1]),
                        key.1.z + i64::from(d[2]),
                    ),
                );
                brick_source(&self.bricks, &nb)
            });
            if let Some(mesher) = self.mesher.as_mut() {
                let in_flight_cap = mesher::IN_FLIGHT_PER_THREAD * mesher.workers();
                if !mesher.in_flight.contains(&key) && mesher.in_flight.len() < in_flight_cap {
                    let own_cells: Arc<ChunkCells> = Arc::new(if smear {
                        src_brick.smeared_subblock_cells()
                    } else {
                        src_brick.effective_cells().into_owned()
                    });
                    let need_rigid = !use_cell_ref && palette_has_sway(&own_cells.palette, sway_kinds);
                    let skirts = std::array::from_fn(|face| {
                        let nb_cells = nb_bricks[face].as_deref().map(|b| {
                            if smear {
                                std::borrow::Cow::Owned(b.smeared_subblock_cells())
                            } else {
                                b.effective_cells()
                            }
                        });
                        mesh_wire::NeighbourSkirt::from_cells(
                            nb_cells.as_deref(),
                            face,
                            sway_kinds,
                            need_rigid,
                        )
                    });
                    self.sent_bricks
                        .insert(key, (Arc::clone(&src_brick), around_now, smear, use_cell_ref, want_sway));
                    mesher.send(
                        key,
                        own_cells,
                        skirts,
                        around_now,
                        want_ao,
                        use_cell_ref,
                        !per_chunk,
                        Arc::clone(sway_kinds),
                        cav_prof::context(),
                    );
                }
                return (0, true);
            }
        }
        let safe_to_defer = self.bricks.get(&key).is_some_and(|gb| {
            (allow_defer_unmeshed && gb.count == u32::MAX)
                || (gb.count != u32::MAX
                    && Arc::ptr_eq(&gb.source, &src_brick)
                    && (0..6).all(|f| !gb.around[f] || around_now[f]))
        });
        if deadline.is_some_and(|(start, limit)| safe_to_defer && start.elapsed().as_secs_f64() * 1e3 > limit)
        {
            return (0, true);
        }
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        let nb_bricks: [Option<Arc<Brick>>; 6] = std::array::from_fn(|face| {
            if !around_now[face] {
                return None;
            }
            let d = AROUND[face];
            let nb = (
                key.0,
                ChunkKey::new(
                    key.1.x + i64::from(d[0]),
                    key.1.y + i64::from(d[1]),
                    key.1.z + i64::from(d[2]),
                ),
            );
            brick_source(&self.bricks, &nb)
        });
        let own_cells: std::borrow::Cow<'_, ChunkCells> = if smear {
            std::borrow::Cow::Owned(src_brick.smeared_subblock_cells())
        } else {
            src_brick.effective_cells()
        };
        let nb_cells: [Option<std::borrow::Cow<'_, ChunkCells>>; 6] = std::array::from_fn(|face| {
            nb_bricks[face].as_deref().map(|b| {
                if smear { std::borrow::Cow::Owned(b.smeared_subblock_cells()) } else { b.effective_cells() }
            })
        });
        let nb_refs: [Option<&ChunkCells>; 6] = nb_cells.each_ref().map(|c| c.as_deref());
        coarse_sway_bytes.clear();
        if use_cell_ref {
            let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                nb_refs[face].map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
            });
            *coarse_mesh_buf =
                greedy_mesh_by_cells(&own_cells.materials(), layers.each_ref().map(Option::as_deref), 0);
        } else {
            mesh_with_world_sway_into(
                &own_cells,
                nb_refs,
                want_ao,
                sway_kinds,
                coarse_mesh_buf,
                coarse_sway_bytes,
            );
        }

        let Some((slot, old_block)) = self.bricks.get(&key).map(|gb| (gb.slot, gb.block)) else {
            return (0, false);
        };
        let quads = (coarse_mesh_buf.indices.len() / 6) as u32;
        if quads == 0 {
            if let Some(old_b) = old_block {
                self.quads.give(old_b);
            }
            if let Some(gb) = self.bricks.get_mut(&key) {
                gb.buffers = None;
                gb.block = None;
                gb.quads = 0;
                gb.count = 0;
                gb.source = src_brick;
                gb.around = around_now;
                gb.smeared = smear;
                gb.cell_ref = use_cell_ref;
                gb.per_chunk = per_chunk;
                gb.ao = want_ao;
                gb.sway_hash = want_sway;
            }
            return (0, false);
        }
        let block = if per_chunk {
            if let Some(old_b) = old_block {
                self.quads.give(old_b);
            }
            None
        } else {
            let mut got = self.quads.take(quads, arena_room);
            let mut old_given = false;
            if got.is_none()
                && let Some(b) = old_block
            {
                self.quads.give(b);
                old_given = true;
                got = self.quads.take(quads, arena_room);
                if got.is_none() {
                    let again = self.quads.take_exact(b);
                    debug_assert!(again, "the old coarse block is taken back");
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
                        "far field quads: the world's quad buffer is full ({arena_room} quads); bricks past it are not drawn"
                    );
                    if !self.notes.contains(&note) {
                        self.notes.push(note);
                    }
                    return (0, false);
                }
            }
        };
        let mut uploaded_bytes = 0u64;
        let brick_glow_mask = glow_mask_of(&frame.glow);
        let mut packed_cache =
            if block.is_some() || palette_has_glow(&src_brick.cells.palette, &brick_glow_mask) {
                Some(pack_quads_with_sway(coarse_mesh_buf, coarse_sway_bytes))
            } else {
                None
            };
        let buffers = per_chunk.then(|| make_buffers(coarse_mesh_buf, slot));
        if buffers.is_some() {
            uploaded_bytes += (coarse_mesh_buf.vertices.len() * size_of::<ChunkVertex>()
                + coarse_mesh_buf.indices.len() * size_of::<u32>()) as u64;
        }
        if let Some((at, _)) = block {
            let packed =
                packed_cache.get_or_insert_with(|| pack_quads_with_sway(coarse_mesh_buf, coarse_sway_bytes));
            let quad_bytes: &[u8] = bytemuck::cast_slice(packed);
            uploaded_bytes += quad_bytes.len() as u64;
            crate::tracked::write_buffer(gpu, arena, u64::from(at) * 8, quad_bytes);
        }
        let glow_quads = packed_cache
            .as_deref()
            .map(|p| extract_glow_quads_from_packed(p, &brick_glow_mask))
            .unwrap_or_default();
        if let Some(gb) = self.bricks.get_mut(&key) {
            gb.buffers = buffers;
            gb.block = block;
            gb.quads = quads;
            gb.count = coarse_mesh_buf.indices.len() as u32;
            gb.source = src_brick;
            gb.around = around_now;
            gb.smeared = smear;
            gb.cell_ref = use_cell_ref;
            gb.per_chunk = per_chunk;
            gb.ao = coarse_mesh_buf.ao;
            gb.sway_hash = want_sway;
            gb.glow_mask = brick_glow_mask;
            gb.glow_quads = glow_quads;
        }
        (uploaded_bytes, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cull_uniform(
        &self,
        planes: [[f32; 4]; 6],
        counts: [u32; 4],
        view_proj: [[f32; 4]; 4],
        curr_near: f32,
        is_ortho: bool,
        hiz: Option<(&HizCullFrame, bool)>,
    ) -> CullUniform {
        let Some((hiz, hiz_enabled)) = hiz else {
            return CullUniform {
                planes,
                counts,
                prev_view_proj: view_proj,
                curr_view_proj: view_proj,
                prev_hiz: [0; 4],
                curr_hiz: [0; 4],
                hiz_params: [curr_near, curr_near, HIZ_SCREEN_PAD_PX, 0.0],
            };
        };
        let mut flags = 0u32;
        if hiz_enabled && !self.hiz_culling_disabled && !self.per_chunk_draw {
            flags |= HIZ_FLAG_ENABLE;
        }
        if !self.hiz_disable_behind_near_bypass {
            flags |= HIZ_FLAG_BEHIND_NEAR_BYPASS;
        }
        if !self.hiz_disable_offscreen_bypass {
            flags |= HIZ_FLAG_OFFSCREEN_BYPASS;
        }
        if is_ortho {
            flags |= HIZ_FLAG_ORTHO;
        }
        let prev_max_mip = hiz_mip_count(hiz.prev_hiz_size).saturating_sub(1);
        let curr_max_mip = hiz_mip_count(hiz.curr_hiz_size).saturating_sub(1);
        CullUniform {
            planes,
            counts,
            prev_view_proj: hiz.prev_view_proj,
            curr_view_proj: view_proj,
            prev_hiz: [
                hiz.prev_hiz_size[0],
                hiz.prev_hiz_size[1],
                prev_max_mip,
                u32::from(hiz.prev_hiz_valid && (flags & HIZ_FLAG_ENABLE) != 0),
            ],
            curr_hiz: [hiz.curr_hiz_size[0], hiz.curr_hiz_size[1], curr_max_mip, flags],
            hiz_params: [hiz.prev_near, curr_near, HIZ_SCREEN_PAD_PX, 0.0],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_frame_buffers(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        uniform: &mut WorldUniform,
        planes: &[[f32; 4]; 6],
        draws: &[[u32; 4]],
        chunk_draw_end: usize,
        max_mesh_slot: usize,
        max_brick_slot: usize,
        rules_on: bool,
        mut uploaded_bytes: u64,
        curr_near: f32,
        is_ortho: bool,
        hiz: Option<(&HizCullFrame, bool)>,
    ) {
        let quad_draw_end = (uniform.draws[0] as usize).min(draws.len());
        let mut max_quad_clusters = 0u32;
        for d in &draws[..quad_draw_end] {
            let q = d[1] / 6;
            if q > 0 {
                max_quad_clusters += q.div_ceil(64);
            }
        }
        let mut max_surf_clusters = 0u32;
        for d in &draws[quad_draw_end..] {
            let tris = d[1] / 3;
            if tris > 0 {
                max_surf_clusters += tris.div_ceil(64);
            }
        }
        let total_possible_clusters = max_quad_clusters + max_surf_clusters;
        // Pack into `[1.0, 2.0)` normal `f32` bits so subnormal FTZ cannot zero `band[2]`.
        debug_assert!(max_quad_clusters < (1 << 23));
        uniform.band[2] = f32::from_bits(0x3F80_0000 | (max_quad_clusters & 0x007F_FFFF));

        let pre = self.effective_pre_exposure();
        let rev_key = (frame.revision != 0).then_some((frame.world, frame.revision));
        let (palette_hash, palette_dirty) = if rev_key.is_some() && self.uploaded_palette_rev == rev_key {
            (self.uploaded_palette_hash.unwrap_or(0), false)
        } else {
            let h = hash_pod_slice(&frame.colours);
            (h, self.uploaded_palette_hash != Some(h))
        };
        let glow_rev_key = (frame.revision != 0).then_some((frame.world, frame.revision, pre.to_bits()));
        let (glow_hash, glow_dirty) = if glow_rev_key.is_some() && self.uploaded_glow_rev == glow_rev_key {
            (self.uploaded_glow_hash, false)
        } else {
            let gh = (!frame.glow.is_empty()).then(|| {
                hash_pod_slice(&frame.glow) ^ u64::from(pre.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            });
            let dirty = match gh {
                Some(h) => !self.glow_uploaded || self.uploaded_glow_hash != Some(h),
                None => self.glow_uploaded,
            };
            (gh, dirty)
        };
        let (colour_rules_hash, rules_dirty) = if !rules_on {
            (None, false)
        } else if rev_key.is_some() && self.uploaded_colour_rules_rev == rev_key {
            (self.uploaded_colour_rules_hash, false)
        } else {
            let h = hash_pod_slice(&frame.colour_rules);
            (Some(h), self.uploaded_colour_rules_hash != Some(h))
        };
        let sway_on = !self.sway_rules.is_empty() && uniform.wind[0][0] > 0.5;
        let sway_hash = sway_on.then_some(self.sway_rules_hash);
        let sway_dirty = match sway_hash {
            Some(h) => !self.sway_rules_uploaded || self.uploaded_sway_rules_hash != Some(h),
            None => self.sway_rules_uploaded,
        };

        let palette_data = palette_dirty.then(|| colour_palette(&frame.colours));
        let glow_data = glow_dirty.then(|| {
            let mut glow = glow_palette(&frame.glow);
            if (pre - 1.0).abs() > 0.0 {
                for row in &mut glow {
                    if row[3] > 0.5 {
                        row[0] *= pre;
                        row[1] *= pre;
                        row[2] *= pre;
                    }
                }
            }
            glow
        });
        let rules_data = rules_dirty.then(|| colour_rules_table(&frame.colour_rules));
        let sway_data = sway_dirty.then(|| {
            if sway_on { crate::sway::sway_rules_table(&self.sway_rules) } else { [[0f32; 4]; 512] }
        });

        {
            if let (Some(p), Some(arena), Some(sv), Some(si)) = (
                self.persistent.as_mut(),
                self.arena.as_ref(),
                self.surface_verts_buf.as_ref(),
                self.surface_indices_buf.as_ref(),
            ) && total_possible_clusters > p.visible_clusters_cap
            {
                let mut new_cap = p.visible_clusters_cap.max(INITIAL_VISIBLE_CLUSTERS);
                while new_cap < total_possible_clusters {
                    new_cap = new_cap.saturating_mul(2);
                }
                p.grow_visible_clusters(gpu, pipelines, arena, sv, si, new_cap);
            }
            let p = self.persistent.as_mut().expect("made above");
            let uniform_bytes: &[u8; size_of::<WorldUniform>()] = bytemuck::cast_ref(uniform);
            if p.last_uniform.as_ref() != Some(uniform_bytes) {
                crate::tracked::write_buffer(gpu, &p.uniform, 0, uniform_bytes);
                p.last_uniform = Some(*uniform_bytes);
                uploaded_bytes += size_of::<WorldUniform>() as u64;
            }
            if let Some(palette) = &palette_data {
                crate::tracked::write_buffer(gpu, &p.palette, 0, bytemuck::cast_slice(palette));
                uploaded_bytes += size_of_val(palette) as u64;
            }
            if let Some(glow) = &glow_data {
                crate::tracked::write_buffer(gpu, &p.glow_palette, 0, bytemuck::cast_slice(glow));
                uploaded_bytes += size_of_val(glow) as u64;
            }
            if let Some(rules) = &rules_data {
                crate::tracked::write_buffer(gpu, &p.colour_rules, 0, bytemuck::cast_slice(rules));
                uploaded_bytes += size_of_val(rules) as u64;
            }
            if let Some(sway_table) = &sway_data {
                crate::tracked::write_buffer(gpu, &p.sway_rules, 0, bytemuck::cast_slice(sway_table));
                uploaded_bytes += size_of_val(sway_table) as u64;
            }
            if max_mesh_slot > 0 {
                uploaded_bytes += upload_diff_slice(
                    gpu,
                    &p.slots,
                    0,
                    &self.slots_buf[..max_mesh_slot],
                    &mut self.uploaded_mesh_slots,
                );
            }
            if max_brick_slot > MAX_CHUNK_SLOTS {
                uploaded_bytes += upload_diff_slice(
                    gpu,
                    &p.slots,
                    (MAX_CHUNK_SLOTS * size_of::<GpuSlot>()) as u64,
                    &self.slots_buf[MAX_CHUNK_SLOTS..max_brick_slot],
                    &mut self.uploaded_brick_slots,
                );
            }
            let cull_counts =
                [draws.len() as u32, chunk_draw_end as u32, quad_draw_end as u32, max_quad_clusters];
            if !draws.is_empty() {
                let mut cull = self.build_cull_uniform(
                    *planes,
                    cull_counts,
                    uniform.view_proj,
                    curr_near,
                    is_ortho,
                    hiz,
                );
                cull.hiz_params[3] = if sway_on { self.wind_state.wind2[3].max(0.0) } else { 0.0 };
                let cull_bytes: &[u8; size_of::<CullUniform>()] = bytemuck::cast_ref(&cull);
                let p = self.persistent.as_mut().expect("made above");
                if p.last_cull_uniform.as_ref() != Some(cull_bytes) {
                    crate::tracked::write_buffer(gpu, &p.cull_uniform, 0, cull_bytes);
                    p.last_cull_uniform = Some(*cull_bytes);
                    uploaded_bytes += size_of::<CullUniform>() as u64;
                }
                uploaded_bytes += upload_diff_slice(gpu, &p.draws, 0, draws, &mut self.uploaded_draws);
            }
            if palette_dirty {
                self.uploaded_palette_hash = Some(palette_hash);
            }
            if rev_key.is_some() {
                self.uploaded_palette_rev = rev_key;
            }
            if glow_dirty {
                self.glow_uploaded = glow_hash.is_some();
                self.uploaded_glow_hash = glow_hash;
            }
            if glow_rev_key.is_some() {
                self.uploaded_glow_rev = glow_rev_key;
            }
            if rules_dirty {
                self.uploaded_colour_rules_hash = colour_rules_hash;
            }
            if rules_on && rev_key.is_some() {
                self.uploaded_colour_rules_rev = rev_key;
            }
            if sway_dirty {
                self.sway_rules_uploaded = sway_hash.is_some();
                self.uploaded_sway_rules_hash = sway_hash;
            }
            cav_prof::count!(work, "gpu.bytes_uploaded", uploaded_bytes);
        }
    }

    #[allow(clippy::too_many_arguments)] // each is one thing the frame is made from
    /// [`Self::prepare`] drawing `list` (a LOD view's draw list, `(level, key)`: a chunk's mesh at
    /// level 0, a brick above; `cav_sim::world::lod_view`) in place of the camera's clipmap when
    /// it is given.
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
        self.prepare_list_with_hiz(gpu, pipelines, frame, view, camera, pixels, complete, list, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_list_with_hiz(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        frame: &WorldFrame,
        view: &ViewSpec,
        camera: &Camera,
        pixels: [u32; 2],
        complete: bool,
        list: Option<&[(u8, ChunkKey)]>,
        hiz: Option<(&HizCullFrame, bool)>,
    ) -> Option<WorldDraw> {
        let grid = frame.grid?;
        self.seal_cache = None;
        self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
        self.notes.clear();
        self.marched = 0.0;
        if self.world != frame.world {
            self.reset_for_world(frame.world);
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        let look = crate::look::ResolvedLook::of(view);
        self.bake_ao |= look.ambient_occlusion;
        let want_ao = self.bake_ao && !self.cell_mesher_reference;
        let arena_buf = self.ensure_arenas(gpu, pipelines);
        let arena = &arena_buf;
        let levels = levels(&grid, lod_centre(view), frame.ring, frame.levels.max(1));
        let wanted: Option<HashSet<(u8, ChunkKey)>> = list.map(|list| {
            let mut set: HashSet<(u8, ChunkKey)> = list.iter().copied().collect();
            let mut by_ancestor = 0usize;
            for &(level, key) in list {
                let resident = if level == 0 {
                    frame.chunks.contains_key(&key)
                } else {
                    frame.surfaces.contains_key(&(level, key)) || frame.bricks.contains_key(&(level, key))
                };
                if resident || frame.waiting.contains(&(level, key)) || frame.empty.contains(&(level, key)) {
                    continue;
                }
                let found = (level + 1..cav_sim::world::clipmap::MAX_LEVELS)
                    .map(|to| (to, cav_sim::world::clipmap::ancestor(level, key, to)))
                    .find(|item| frame.surfaces.contains_key(item) || frame.bricks.contains_key(item));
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
            None => levels.get(usize::from(level)).is_some_and(|l| l.contains(key)),
        };
        let mut near: Vec<(ChunkKey, &Arc<ChunkCells>)> = Vec::new();
        scratch.near_keys.clear();
        for (k, c) in frame.chunks.iter() {
            if selected(0, *k) {
                near.push((*k, c));
                scratch.near_keys.insert(*k);
            }
        }
        let eye_at = camera.origin + camera.eye;
        scratch.far_keys.clear();
        scratch.far_keys.extend(
            frame
                .surfaces
                .keys()
                .filter(|k| self.use_surface_for(frame, k))
                .chain(frame.bricks.keys().filter(|k| !self.use_surface_for(frame, k)))
                .copied()
                .filter(|&(level, key)| level > 0 && selected(level, key)),
        );
        let distance = |k: &(u8, ChunkKey)| (grid.brick_box(k.0, k.1).centre() - eye_at).length();
        scratch.far_keys.sort_by(|a, b| distance(a).total_cmp(&distance(b)).then(a.cmp(b)));
        scratch.far_keys.dedup();
        let prev_handovers_len = self.handovers.len();
        self.handovers.retain(|_, p| p.ready.is_alive());
        if self.handovers.len() != prev_handovers_len {
            self.handover_evict_dirty = true;
        }
        scratch.evict_meshes.clear();
        scratch.evict_meshes.extend(
            self.meshes
                .keys()
                .copied()
                .filter(|k| !self.any_handover_contains((0, *k)) && !frame.chunks.contains_key(k)),
        );
        for &key in &scratch.evict_meshes {
            self.drop_mesh(key);
        }
        let retained_handovers = &self.handovers;
        self.empty.retain(|k, (c, _)| {
            retained_handovers.values().any(|p| p.handover.contains((0, *k)))
                || frame.chunks.get(k).is_some_and(|now| Arc::ptr_eq(now, c))
        });
        scratch.evict_surfaces.clear();
        scratch.evict_surfaces.extend(
            self.surfaces
                .keys()
                .copied()
                .filter(|k| !self.any_handover_contains(*k) && !self.use_surface_for(frame, k)),
        );
        for &key in &scratch.evict_surfaces {
            self.drop_surface(key);
        }
        scratch.evict_bricks.clear();
        scratch.evict_bricks.extend(self.bricks.keys().copied().filter(|k| {
            self.use_surface_for(frame, k)
                || (!self.any_handover_contains(*k) && !frame.bricks.contains_key(k))
        }));
        for &key in &scratch.evict_bricks {
            self.drop_brick(key);
        }
        let eye = camera.origin + camera.eye;
        let fault_bits =
            u64::from(self.buried_faces_drawn) | (u64::from(self.cull_against_undrawn_resident) << 1);
        let print = {
            let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
            let key = |k: &ChunkKey| {
                (k.x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (k.y as u64).rotate_left(21)
                    ^ (k.z as u64).rotate_left(42)
            };
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ fault_bits;
            if frame.revision != 0 {
                h = mix(mix(h, frame.world), frame.revision);
            } else {
                for (k, c) in frame.chunks.iter() {
                    h = mix(mix(h, key(k)), Arc::as_ptr(c) as usize as u64);
                }
            }
            for (k, _) in &near {
                h = mix(h, key(k));
            }
            mix(
                mix(mix(h, self.meshes.len() as u64), self.empty.len() as u64),
                self.meshed ^ self.dropped.rotate_left(32),
            )
        };
        let buried_drawn = self.buried_faces_drawn;
        let cull_undrawn = self.cull_against_undrawn_resident;
        let accept_stale = self.accept_stale_meshes;
        let use_cell_ref = self.cell_mesher_reference;
        let most = self.meshes_a_frame.map_or(MAX_MESHES_PER_DRAW, |n| n.min(MAX_MESHES_PER_DRAW));
        let off_frame = self.background && !complete && self.meshes_a_frame.is_none();
        scratch.ready_now.clear();
        for &(key, cells) in &near {
            if self.meshes.contains_key(&key)
                || self.empty.get(&key).is_some_and(|(made, _)| Arc::ptr_eq(made, cells))
            {
                scratch.ready_now.insert(key);
            }
        }
        let mut ready_now = std::mem::take(&mut scratch.ready_now);
        let near_keys = &scratch.near_keys;
        let initial_occluders = if complete || accept_stale { near_keys } else { &ready_now };
        let mut todo = if self.idle == Some(print) {
            Vec::new()
        } else {
            self.to_mesh(&near, initial_occluders, frame, eye)
        };
        let fingerprint = self.fingerprint(&todo);
        match &self.full {
            Some((at, notes)) if *at == fingerprint => {
                self.notes.extend(notes.iter().cloned());
                todo.clear();
            }
            _ => self.full = None,
        }
        let neighbours_of_with = |occluders: &HashSet<ChunkKey>,
                                  key: ChunkKey|
         -> [Option<Arc<ChunkCells>>; 6] {
            if buried_drawn {
                return std::array::from_fn(|_| None);
            }
            std::array::from_fn(|face| {
                let d = AROUND[face];
                let nb =
                    ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
                if !cull_undrawn && !occluders.contains(&nb) {
                    return None;
                }
                frame.chunks.get(&nb).cloned()
            })
        };
        let sway_kinds = Arc::clone(&self.sway_kinds);
        let mesh_of_with =
            |occluders: &HashSet<ChunkKey>, key: ChunkKey, cells: &ChunkCells| -> (Mesh, Vec<u8>) {
                cav_prof::span!(L2, "chunk.mesh");
                let around = neighbours_of_with(occluders, key);
                mesh_chunk_for_world(
                    cells,
                    around.each_ref().map(Option::as_deref),
                    want_ao,
                    use_cell_ref,
                    &sway_kinds,
                )
            };
        let meshing = web_time::Instant::now();
        let mut skipped = 0usize;
        let mut ready: Vec<ReadyChunk> = Vec::new();
        if off_frame {
            let threads = cav_sim::read::threads().max(1);
            let near_now: HashMap<ChunkKey, &Arc<ChunkCells>> = near.iter().map(|(k, c)| (*k, *c)).collect();
            let near_flags_of = |k: ChunkKey| -> [bool; 6] {
                AROUND.map(|d| {
                    near_keys.contains(&ChunkKey::new(
                        k.x + i64::from(d[0]),
                        k.y + i64::from(d[1]),
                        k.z + i64::from(d[2]),
                    ))
                })
            };
            self.refused_meshes.retain(|k, c| near_now.get(k).is_some_and(|cur| Arc::ptr_eq(c, cur)));
            let mut refused_notes: Vec<String> = Vec::new();
            let events = {
                let mesher = self.mesher.get_or_insert_with(|| mesher::Mesher::new(threads));
                mesher.done()
            };
            for event in events {
                match event {
                    DoneEvent::Ready { item: (0, key), cells, around: then, data } => {
                        let was_near = self.sent_near.remove(&key);
                        if accept_stale {
                            ready_now.insert(key);
                            ready.push((key, cells, then, data));
                            continue;
                        }
                        let Some(was_near) = was_near else { continue };
                        let current = near_now.get(&key).is_some_and(|c| Arc::ptr_eq(c, &cells));
                        if !current {
                            continue;
                        }
                        let now_near = near_flags_of(key);
                        let culled_gone = (0..6).any(|f| then[f] && !now_near[f]);
                        let arrived_since_send = (0..6).any(|f| !was_near[f] && now_near[f]);
                        if !culled_gone && !arrived_since_send {
                            self.staged.insert(key, (cells, then, data));
                        }
                    }
                    DoneEvent::Ready { item: (lvl, key), around: then, data, .. } => {
                        self.handle_brick_ready((lvl, key), then, data);
                    }
                    DoneEvent::Refused { item: (0, key), cells, why } => {
                        self.sent_near.remove(&key);
                        if !self.refused_meshes.get(&key).is_some_and(|c| Arc::ptr_eq(c, &cells)) {
                            self.refused_meshes.insert(key, cells);
                            refused_notes.push(why);
                        }
                    }
                    DoneEvent::Refused { item: (lvl, key), why, .. } => {
                        self.handle_brick_refused((lvl, key), why, &mut refused_notes);
                    }
                }
            }
            for why in refused_notes {
                if !self.notes.contains(&why) {
                    self.notes.push(why);
                }
            }
            let mesher = self.mesher.get_or_insert_with(|| mesher::Mesher::new(threads));
            if !accept_stale {
                let stale_sent: Vec<ChunkKey> =
                    self.sent_near.keys().copied().filter(|k| !near_now.contains_key(k)).collect();
                for k in stale_sent {
                    self.sent_near.remove(&k);
                    mesher.cancel_stale((0, k), None);
                }
            }
            self.staged.retain(|key, (cells, _, _)| near_now.get(key).is_some_and(|c| Arc::ptr_eq(c, cells)));
            loop {
                let before = self.staged.len();
                let staged_keys: HashSet<ChunkKey> = self.staged.keys().copied().collect();
                self.staged.retain(|key, (_, then, _)| {
                    (0..6).all(|f| {
                        if !then[f] {
                            return true;
                        }
                        let d = AROUND[f];
                        let nb = ChunkKey::new(
                            key.x + i64::from(d[0]),
                            key.y + i64::from(d[1]),
                            key.z + i64::from(d[2]),
                        );
                        near_keys.contains(&nb)
                            && (ready_now.contains(&nb)
                                || staged_keys.contains(&nb)
                                || mesher.in_flight.contains(&(0, nb)))
                    })
                });
                if self.staged.len() == before {
                    break;
                }
            }
            for key in promotable_staged_keys(&self.staged, &ready_now) {
                if let Some((cells, then, data)) = self.staged.remove(&key) {
                    ready_now.insert(key);
                    ready.push((key, cells, then, data));
                }
            }
            // Synchronously seal any already-drawn L0 chunk whose cells changed or whose neighbour
            // left `ready_now` (`true -> false`), so no drawn L0 mesh ever exposes a missing wall.
            if !accept_stale && !cull_undrawn && self.full.is_none() {
                let mut sync_unsealed: Vec<(ChunkKey, &Arc<ChunkCells>)> = Vec::new();
                for &(key, cells) in &near {
                    if ready.iter().any(|r| r.0 == key) {
                        continue;
                    }
                    if is_unsealed_l0(
                        &self.meshes,
                        &self.empty,
                        key,
                        cells,
                        &ready_now,
                        accept_stale,
                        cull_undrawn,
                    ) {
                        sync_unsealed.push((key, cells));
                    }
                }
                for &(key, _) in &sync_unsealed {
                    ready_now.insert(key);
                    self.sent_near.remove(&key);
                    self.staged.remove(&key);
                }
                for (key, cells) in sync_unsealed {
                    let now = around_l0(frame, &ready_now, key, buried_drawn, cull_undrawn);
                    let (mesh, sway_bytes) = mesh_of_with(&ready_now, key, cells);
                    ready.push((key, Arc::clone(cells), now, ChunkMeshData::Mesh { mesh, sway_bytes }));
                }
            }
            // Refresh `todo` against updated `ready_now` so newly-arrived neighbours trigger
            // internal face-burying jobs on this same frame and keep `incomplete` accurate.
            if self.full.is_none() {
                todo = to_mesh_with_sway(
                    &self.meshes,
                    &self.empty,
                    &near,
                    &ready_now,
                    frame,
                    eye,
                    buried_drawn,
                    cull_undrawn,
                    want_ao,
                    &sway_kinds,
                );
            }
            let taken: HashSet<ChunkKey> = ready.iter().map(|r| r.0).collect();
            let in_flight_cap = mesher::IN_FLIGHT_PER_THREAD * mesher.workers();
            let mut will_send: Vec<(ChunkKey, &Arc<ChunkCells>)> = Vec::new();
            for (_, _, key, cells) in &todo {
                if taken.contains(key)
                    || self.staged.contains_key(key)
                    || mesher.in_flight.contains(&(0, *key))
                    || self.refused_meshes.get(key).is_some_and(|c| Arc::ptr_eq(c, cells))
                {
                    continue;
                }
                if mesher.in_flight.len() + will_send.len() >= in_flight_cap {
                    break;
                }
                will_send.push((*key, *cells));
            }
            let wave_occluders = if accept_stale {
                near_keys.clone()
            } else {
                let mut s = ready_now.clone();
                s.extend(will_send.iter().map(|(k, _)| *k));
                s
            };
            for (key, cells) in will_send {
                let now = around_l0(frame, &wave_occluders, key, buried_drawn, cull_undrawn);
                let neighbours = neighbours_of_with(&wave_occluders, key);
                let need_rigid = !use_cell_ref && palette_has_sway(&cells.palette, &sway_kinds);
                let skirts = std::array::from_fn(|face| {
                    mesh_wire::NeighbourSkirt::from_cells(
                        neighbours[face].as_deref(),
                        face,
                        &sway_kinds,
                        need_rigid,
                    )
                });
                self.sent_near.insert(key, near_flags_of(key));
                mesher.send(
                    (0, key),
                    Arc::clone(cells),
                    skirts,
                    now,
                    want_ao,
                    use_cell_ref,
                    !self.per_chunk_draw,
                    Arc::clone(&sway_kinds),
                    cav_prof::context(),
                );
            }
            skipped = todo
                .iter()
                .filter(|t| {
                    !taken.contains(&t.2)
                        && !self.refused_meshes.get(&t.2).is_some_and(|c| Arc::ptr_eq(c, t.3))
                })
                .count()
                + self.staged.len()
                + mesher.in_flight.len();
        } else {
            if !complete {
                let mut kept = Vec::with_capacity(todo.len().min(most + 32));
                let mut unsealed_extra = Vec::new();
                let mut dropped_count = 0usize;
                for item in todo {
                    if kept.len() < most {
                        kept.push(item);
                    } else if is_unsealed_l0(
                        &self.meshes,
                        &self.empty,
                        item.2,
                        item.3,
                        &ready_now,
                        accept_stale,
                        cull_undrawn,
                    ) {
                        unsealed_extra.push(item);
                    } else {
                        dropped_count += 1;
                    }
                }
                kept.extend(unsealed_extra);
                todo = kept;
                skipped = dropped_count;
            }
            let threads = cav_sim::read::threads().max(1);
            let mut batch_occluders =
                if complete || accept_stale { near_keys.clone() } else { ready_now.clone() };
            let mut done_items: Vec<ReadyChunk> = Vec::with_capacity(todo.len());
            let mut processed = 0usize;
            let chunk_batch =
                if threads == 1 && !complete && self.meshes_a_frame.is_none() { 2 } else { threads * 8 };
            for part in todo.chunks(chunk_batch) {
                let has_unsealed = !complete
                    && part.iter().any(|t| {
                        is_unsealed_l0(
                            &self.meshes,
                            &self.empty,
                            t.2,
                            t.3,
                            &ready_now,
                            accept_stale,
                            cull_undrawn,
                        )
                    });
                let late = self.meshes_a_frame.is_none()
                    && meshing.elapsed().as_secs_f64() * 1e3 > MESH_MILLISECONDS;
                if !complete && !done_items.is_empty() && late && !has_unsealed {
                    break;
                }
                if !complete && !accept_stale {
                    batch_occluders.extend(part.iter().map(|t| t.2));
                }
                let occ_ref = &batch_occluders;
                let part_meshes: Vec<(Mesh, Vec<u8>)> = {
                    let n_threads = threads.min(part.len()).max(1);
                    if n_threads == 1 {
                        part.iter().map(|(_, _, key, cells)| mesh_of_with(occ_ref, *key, cells)).collect()
                    } else {
                        let per = part.len().div_ceil(n_threads);
                        let prof_ctx = cav_prof::context();
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = part
                                .chunks(per)
                                .map(|share| {
                                    let mesh_of_with = &mesh_of_with;
                                    scope.spawn(move || {
                                        let _adopted = cav_prof::adopt(prof_ctx);
                                        share
                                            .iter()
                                            .map(|(_, _, key, cells)| mesh_of_with(occ_ref, *key, cells))
                                            .collect::<Vec<_>>()
                                    })
                                })
                                .collect();
                            handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                        })
                    }
                };
                for ((_, _, key, cells), (mesh, sway_bytes)) in part.iter().zip(part_meshes) {
                    let now = around_l0(frame, occ_ref, *key, buried_drawn, cull_undrawn);
                    done_items.push((*key, Arc::clone(cells), now, ChunkMeshData::Mesh { mesh, sway_bytes }));
                }
                processed += part.len();
            }
            skipped += todo.len() - processed;
            ready = done_items;
        }
        let nothing_to_mesh = skipped == 0
            && ready.is_empty()
            && self.staged.is_empty()
            && self.mesher.as_ref().is_none_or(|m| m.in_flight.is_empty());
        if !ready.is_empty() {
            let verts: u64 = ready.iter().map(|r| r.3.vertex_count() as u64).sum();
            cav_prof::count!(work, "mesh.chunks_meshed", ready.len() as u64);
            cav_prof::count!(work, "mesh.vertices", verts);
        }
        let mut uploaded_bytes: u64 = 0;
        self.meshed += ready.len() as u64;
        let arena_room = MAX_WORLD_QUADS as u32;
        let make_buffers = |mesh: &mut Mesh, slot: u32| {
            for quad in mesh.vertices.as_chunks_mut::<4>().0 {
                set_corner_bits(quad);
                for vertex in quad {
                    vertex.cell[3] = slot as u16;
                }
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
            (
                buffer(
                    "world slot vertices",
                    bytemuck::cast_slice(&mesh.vertices),
                    wgpu::BufferUsages::VERTEX,
                ),
                buffer("world slot indices", bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
            )
        };
        let list_glow_mask = glow_mask_of(&frame.glow);
        for (key, cells, now, data) in ready {
            let sway_hash = sway_hash_for_palette(&cells.palette, &sway_kinds);
            uploaded_bytes += self.upload_l0_mesh(
                gpu,
                arena,
                arena_room,
                &make_buffers,
                key,
                &cells,
                now,
                data,
                sway_hash,
                &list_glow_mask,
            );
        }
        if self.idle == Some(print) {
            self.idle = Some(print);
        } else {
            self.idle = nothing_to_mesh.then_some(print);
        }
        if self.full.is_some() {
            let post_occ = if complete || accept_stale {
                near_keys.clone()
            } else {
                ready_l0_keys(&near, &self.meshes, &self.empty)
            };
            let left = self.to_mesh(&near, &post_occ, frame, eye);
            let at = self.fingerprint(&left);
            if let Some((then, _)) = &mut self.full {
                *then = at;
            }
        }
        // When partial batches finished the last missing chunks, check if any older chunks now
        // want to bury newly-shared faces (`false -> true`) on a later frame (`world.incomplete`).
        if !complete && skipped == 0 && self.full.is_none() {
            let post_ready = ready_l0_keys(&near, &self.meshes, &self.empty);
            if !self.to_mesh(&near, &post_ready, frame, eye).is_empty() {
                skipped = 1;
            }
        }
        self.incomplete = skipped > 0 && self.full.is_none();
        scratch.ready_now = ready_now;

        // Reserve slots for visible coarse surfaces / bricks (`level >= 1`), nearest first.
        let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|v| v as f32));
        let inflate = if look.visual_sway { self.wind_state.wind2[3].max(0.0) } else { 0.0 };
        let seen = |key: &(u8, ChunkKey)| {
            let lo = grid.brick_lo_from(key.0, key.1, camera.origin);
            let side = grid.brick_side(key.0) as f32;
            let margin = if key.0 > 0 { 4.0 * (side / 32.0) + inflate } else { inflate };
            visible_inflated(&planes, [lo.x as f32, lo.y as f32, lo.z as f32], side, margin)
        };
        scratch.unseen.clear();
        scratch.unseen.extend(
            self.bricks
                .keys()
                .chain(self.surfaces.keys())
                .filter(|k| !seen(k) && !self.any_handover_contains(**k))
                .copied(),
        );
        for &key in &scratch.far_keys {
            let is_surface = self.use_surface_for(frame, &key);
            if is_surface {
                if self.bricks.contains_key(&key) {
                    self.drop_brick(key);
                }
                if self.surfaces.contains_key(&key) {
                    continue;
                }
            } else if self.bricks.contains_key(&key) {
                continue;
            }
            if !seen(&key) {
                continue;
            }
            if self.free_bricks.is_empty()
                && let Some(out) = scratch.unseen.pop()
            {
                self.drop_surface(out);
                self.drop_brick(out);
            }
            let Some(slot) = self.free_bricks.pop() else {
                self.notes.push(format!(
                    "far field: bricks past {} are not drawn (the nearest are)",
                    self.caps.bricks
                ));
                break;
            };
            if is_surface && let Some(surface) = frame.surfaces.get(&key) {
                self.surfaces.insert(
                    key,
                    GpuSurface {
                        slot,
                        buffers: None,
                        vert_block: None,
                        idx_block: None,
                        count: u32::MAX,
                        source: Arc::clone(surface),
                        verts_uploaded: false,
                        index_key: (0, 0, 0, false, false, false),
                    },
                );
            } else if let Some(brick) = frame.bricks.get(&key) {
                self.bricks.insert(
                    key,
                    GpuBrick {
                        slot,
                        buffers: None,
                        block: None,
                        quads: 0,
                        count: u32::MAX,
                        source: Arc::clone(brick),
                        around: [false; 6],
                        smeared: false,
                        cell_ref: false,
                        per_chunk: false,
                        ao: false,
                        sway_hash: 0,
                        glow_mask: [0; 4],
                        glow_quads: Vec::new(),
                    },
                );
                self.seal_cache_epoch = self.seal_cache_epoch.wrapping_add(1);
            }
        }

        let ready_chunk = |key: &ChunkKey, cells: &Arc<ChunkCells>| {
            self.meshes.contains_key(key)
                || self.empty.get(key).is_some_and(|(made, _)| Arc::ptr_eq(made, cells))
        };
        let selected = |(level, key): (u8, ChunkKey)| selected(level, key);
        let unready_items: Vec<(u8, ChunkKey)> =
            if self.dump_frame {
                frame
                    .waiting
                    .iter()
                    .copied()
                    .filter(|item| selected(*item))
                    .chain(near.iter().filter(|(k, c)| !ready_chunk(k, c)).map(|(k, _)| (0, *k)))
                    .chain(scratch.far_keys.iter().copied().filter(|k| {
                        !self.bricks.contains_key(k) && !self.surfaces.contains_key(k) && seen(k)
                    }))
                    .collect()
            } else {
                Vec::new()
            };

        let origin = camera.origin;
        if self.slots_buf.len() < MAX_WORLD_SLOTS {
            self.slots_buf.resize(MAX_WORLD_SLOTS, GpuSlot::default());
        }
        scratch.draws.clear();
        let mut draw_items: Vec<(u8, ChunkKey)> = Vec::new();
        let mut total_quads = 0u32;
        let mut chunks = Vec::new();
        self.drawn.clear();

        let chunk_cell_f32 = (grid.chunk_side() as f32) / 32.0;
        let mut max_mesh_slot = 0usize;
        for &(key, _) in &near {
            if let Some(mesh) = self.meshes.get(&key) {
                let lo = grid.brick_lo_from(0, key, origin);
                let hi = grid.brick_lo_from(0, ChunkKey::new(key.x + 1, key.y + 1, key.z + 1), origin);
                let slot_idx = mesh.slot as usize;
                max_mesh_slot = max_mesh_slot.max(slot_idx + 1);
                self.slots_buf[slot_idx] = GpuSlot {
                    lo_cell: [lo.x as f32, lo.y as f32, lo.z as f32, chunk_cell_f32],
                    hi_pad: [hi.x as f32, hi.y as f32, hi.z as f32, inflate],
                    info: [0, 0, slot_brick_hash(0, key), 0],
                };
                let offset = mesh.block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
                scratch.draws.push([mesh.slot, mesh.count, offset, total_quads]);
                draw_items.push((0, key));
                total_quads += mesh.quads;
                chunks.push(key);
                self.drawn.push((0, key));
            } else if self.empty.contains_key(&key) && scratch.near_keys.contains(&key) {
                self.drawn.push((0, key));
            }
        }
        let chunk_draw_end = draw_items.len();
        let chunk_quad_end = total_quads;
        let chunk_runs: Vec<Run> = if chunk_draw_end > 0 {
            vec![Run { draws: 0..chunk_draw_end, quads: 0..chunk_quad_end }]
        } else {
            Vec::new()
        };

        let eye_world = camera.origin + camera.eye;
        scratch.coarse_order.clear();
        for &key in &scratch.far_keys {
            if (self.bricks.contains_key(&key) || self.surfaces.contains_key(&key)) && seen(&key) {
                scratch
                    .coarse_order
                    .push((key, (grid.brick_box(key.0, key.1).centre() - eye_world).length()));
            }
        }
        scratch.coarse_order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));

        for &(k, _) in &scratch.coarse_order {
            self.drawn.push(k);
        }
        if let Some(log) = &mut self.swap_log {
            log.observe(&self.drawn);
        }

        // For neighbour masks on explicit LOD lists (or clipmap rings), include all selected items
        // (even off-frustum neighbours) so frustum edges never alter `2:1` boundary morph pinning.
        scratch.drawn_ready_coarse.clear();
        scratch.drawn_ready_coarse.extend(scratch.coarse_order.iter().map(|&(k, _)| k));
        let has_finer_set = if self.surfaces.is_empty() {
            HashSet::default()
        } else {
            scratch.partition_set.clear();
            match &wanted {
                Some(set) => scratch.partition_set.extend(set.iter().copied()),
                None => scratch.partition_set.extend(self.drawn.iter().copied()),
            }
            build_has_finer_set(&scratch.partition_set)
        };

        let smear = self.smear_coarse_subblock_materials;
        let per_chunk = self.per_chunk_draw;
        let brick_source =
            |bricks: &HashMap<(u8, ChunkKey), GpuBrick>, k: &(u8, ChunkKey)| -> Option<Arc<Brick>> {
                frame.bricks.get(k).cloned().or_else(|| bricks.get(k).map(|gb| Arc::clone(&gb.source)))
            };
        scratch.coarse_mesh_buf.vertices.clear();
        scratch.coarse_mesh_buf.indices.clear();
        scratch.coarse_sway_buf.clear();
        scratch.surface_masks.clear();
        let surface_min_level = self.effective_surface_min_level(frame);
        for &(key, _) in &scratch.coarse_order {
            if self.surfaces.contains_key(&key) {
                let (c27, f27, cf, ff) = surface_neighbour_masks(
                    &scratch.partition_set,
                    &has_finer_set,
                    key.0,
                    key.1,
                    surface_min_level,
                );
                scratch.surface_masks.insert(key, (c27, f27));
                uploaded_bytes += self.ensure_coarse_surface(gpu, pipelines, frame, key, cf, ff, f27);
                continue;
            }
            let Some(src_brick) = brick_source(&self.bricks, &key) else { continue };
            let around_now: [bool; 6] = std::array::from_fn(|face| {
                if buried_drawn {
                    return false;
                }
                let d = AROUND[face];
                let nb = (
                    key.0,
                    ChunkKey::new(
                        key.1.x + i64::from(d[0]),
                        key.1.y + i64::from(d[1]),
                        key.1.z + i64::from(d[2]),
                    ),
                );
                if brick_source(&self.bricks, &nb).is_none() {
                    return false;
                }
                cull_undrawn || scratch.drawn_ready_coarse.contains(&nb)
            });
            let want_sway = sway_hash_for_palette(&src_brick.cells.palette, &sway_kinds);
            let up_to_date = self.bricks.get(&key).is_some_and(|gb| {
                gb.count != u32::MAX
                    && Arc::ptr_eq(&gb.source, &src_brick)
                    && gb.around == around_now
                    && gb.smeared == smear
                    && gb.cell_ref == use_cell_ref
                    && gb.per_chunk == per_chunk
                    && (gb.ao || !want_ao)
                    && gb.sway_hash == want_sway
            });
            if up_to_date {
                continue;
            }
            let nb_bricks: [Option<Arc<Brick>>; 6] = std::array::from_fn(|face| {
                if !around_now[face] {
                    return None;
                }
                let d = AROUND[face];
                let nb = (
                    key.0,
                    ChunkKey::new(
                        key.1.x + i64::from(d[0]),
                        key.1.y + i64::from(d[1]),
                        key.1.z + i64::from(d[2]),
                    ),
                );
                brick_source(&self.bricks, &nb)
            });
            let own_cells: std::borrow::Cow<'_, ChunkCells> = if smear {
                std::borrow::Cow::Owned(src_brick.smeared_subblock_cells())
            } else {
                src_brick.effective_cells()
            };
            let nb_cells: [Option<std::borrow::Cow<'_, ChunkCells>>; 6] = std::array::from_fn(|face| {
                nb_bricks[face].as_deref().map(|b| {
                    if smear {
                        std::borrow::Cow::Owned(b.smeared_subblock_cells())
                    } else {
                        b.effective_cells()
                    }
                })
            });
            let nb_refs: [Option<&ChunkCells>; 6] = nb_cells.each_ref().map(|c| c.as_deref());
            scratch.coarse_sway_buf.clear();
            if use_cell_ref {
                let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                    nb_refs[face].map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
                });
                scratch.coarse_mesh_buf =
                    greedy_mesh_by_cells(&own_cells.materials(), layers.each_ref().map(Option::as_deref), 0);
            } else {
                mesh_with_world_sway_into(
                    &own_cells,
                    nb_refs,
                    want_ao,
                    &sway_kinds,
                    &mut scratch.coarse_mesh_buf,
                    &mut scratch.coarse_sway_buf,
                );
            }

            let slot = match self.bricks.get_mut(&key) {
                Some(gb) => {
                    if let Some(old_b) = gb.block.take() {
                        self.quads.give(old_b);
                    }
                    gb.slot
                }
                None => continue,
            };
            let quads = (scratch.coarse_mesh_buf.indices.len() / 6) as u32;
            if quads == 0 {
                if let Some(gb) = self.bricks.get_mut(&key) {
                    gb.buffers = None;
                    gb.quads = 0;
                    gb.count = 0;
                    gb.source = src_brick;
                    gb.around = around_now;
                    gb.smeared = smear;
                    gb.cell_ref = use_cell_ref;
                    gb.per_chunk = per_chunk;
                    gb.ao = want_ao;
                    gb.sway_hash = want_sway;
                }
                continue;
            }
            let block = if per_chunk {
                None
            } else {
                let mut got = self.quads.take(quads, arena_room);
                while got.is_none() {
                    let evict = std::iter::from_fn(|| scratch.unseen.pop()).find(|out| {
                        !scratch.drawn_ready_coarse.contains(out) && self.bricks.contains_key(out)
                    });
                    let Some(evict) = evict else { break };
                    self.drop_brick(evict);
                    got = self.quads.take(quads, arena_room);
                }
                if got.is_none() {
                    let note = format!(
                        "far field quads: the world's quad buffer is full ({arena_room} quads); bricks past it are not drawn"
                    );
                    if !self.notes.contains(&note) {
                        self.notes.push(note);
                    }
                    if let Some(gb) = self.bricks.get_mut(&key) {
                        gb.buffers = None;
                        gb.quads = 0;
                        gb.count = u32::MAX;
                    }
                    continue;
                }
                got
            };
            let brick_glow_mask = glow_mask_of(&frame.glow);
            let mut packed_cache =
                if block.is_some() || palette_has_glow(&src_brick.cells.palette, &brick_glow_mask) {
                    Some(pack_quads_with_sway(&scratch.coarse_mesh_buf, &scratch.coarse_sway_buf))
                } else {
                    None
                };
            let buffers = per_chunk.then(|| make_buffers(&mut scratch.coarse_mesh_buf, slot));
            if buffers.is_some() {
                uploaded_bytes += (scratch.coarse_mesh_buf.vertices.len() * size_of::<ChunkVertex>()
                    + scratch.coarse_mesh_buf.indices.len() * size_of::<u32>())
                    as u64;
            }
            if let Some((at, _)) = block {
                let packed = packed_cache.get_or_insert_with(|| {
                    pack_quads_with_sway(&scratch.coarse_mesh_buf, &scratch.coarse_sway_buf)
                });
                let quad_bytes: &[u8] = bytemuck::cast_slice(packed);
                uploaded_bytes += quad_bytes.len() as u64;
                crate::tracked::write_buffer(gpu, arena, u64::from(at) * 8, quad_bytes);
            }
            let glow_quads = packed_cache
                .as_deref()
                .map(|p| extract_glow_quads_from_packed(p, &brick_glow_mask))
                .unwrap_or_default();
            if let Some(gb) = self.bricks.get_mut(&key) {
                gb.buffers = buffers;
                gb.block = block;
                gb.quads = quads;
                gb.count = scratch.coarse_mesh_buf.indices.len() as u32;
                gb.source = src_brick;
                gb.around = around_now;
                gb.smeared = smear;
                gb.cell_ref = use_cell_ref;
                gb.per_chunk = per_chunk;
                gb.ao = scratch.coarse_mesh_buf.ao;
                gb.sway_hash = want_sway;
                gb.glow_mask = brick_glow_mask;
                gb.glow_quads = glow_quads;
            }
        }
        self.mesh_ms = meshing.elapsed().as_secs_f64() * 1e3;

        let mut max_brick_slot = MAX_CHUNK_SLOTS;
        for &(key, _) in &scratch.coarse_order {
            if self.surfaces.contains_key(&key) {
                continue;
            }
            let Some(gb) = self.bricks.get(&key) else { continue };
            if gb.quads == 0 || gb.count == u32::MAX {
                continue;
            }
            let side = grid.brick_side(key.0);
            let lo = grid.brick_lo_from(key.0, key.1, origin);
            let hi = grid.brick_lo_from(key.0, ChunkKey::new(key.1.x + 1, key.1.y + 1, key.1.z + 1), origin);
            let cell_f32 = (side as f32) / 32.0;
            let slot_idx = gb.slot as usize;
            max_brick_slot = max_brick_slot.max(slot_idx + 1);
            self.slots_buf[slot_idx] = GpuSlot {
                lo_cell: [lo.x as f32, lo.y as f32, lo.z as f32, cell_f32],
                hi_pad: [hi.x as f32, hi.y as f32, hi.z as f32, inflate],
                info: [u32::from(key.0), 0, slot_brick_hash(key.0, key.1), 0],
            };
            let offset = gb.block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
            scratch.draws.push([gb.slot, gb.count, offset, total_quads]);
            draw_items.push(key);
            total_quads += gb.quads;
        }
        let quad_draw_end = draw_items.len();
        let brick_runs = if quad_draw_end > chunk_draw_end {
            vec![Run { draws: chunk_draw_end..quad_draw_end, quads: chunk_quad_end..total_quads }]
        } else {
            Vec::new()
        };

        let mut total_surface_indices = 0u32;
        for &(key, _) in &scratch.coarse_order {
            let Some(gs) = self.surfaces.get(&key) else { continue };
            if gs.count == 0 || gs.count == u32::MAX {
                continue;
            }
            let side = grid.brick_side(key.0);
            let lo = grid.brick_lo_from(key.0, key.1, origin);
            let hi = grid.brick_lo_from(key.0, ChunkKey::new(key.1.x + 1, key.1.y + 1, key.1.z + 1), origin);
            let cell_f32 = (side as f32) / 32.0;
            let vert_base = gs.vert_block.map_or(0, |b| b.0);
            let (c27, f27) = scratch.surface_masks.get(&key).copied().unwrap_or((0, 0));
            let slot_idx = gs.slot as usize;
            max_brick_slot = max_brick_slot.max(slot_idx + 1);
            self.slots_buf[slot_idx] = GpuSlot {
                lo_cell: [lo.x as f32, lo.y as f32, lo.z as f32, cell_f32],
                hi_pad: [hi.x as f32, hi.y as f32, hi.z as f32, f32::from_bits(vert_base)],
                info: [u32::from(key.0), c27, slot_brick_hash(key.0, key.1), f27],
            };
            let offset = gs.idx_block.map_or(0, |b| b.0) + u32::from(self.draw_offsets_off_by_one);
            scratch.draws.push([gs.slot, gs.count, offset, total_surface_indices]);
            draw_items.push(key);
            total_surface_indices += gs.count;
        }
        let surface_runs = if draw_items.len() > quad_draw_end {
            vec![SurfaceRun { draws: quad_draw_end..draw_items.len(), indices: 0..total_surface_indices }]
        } else {
            Vec::new()
        };

        self.frame_dump = self.dump_frame.then(|| {
            let place = |level: u8, key: ChunkKey| {
                let lo = grid.brick_lo_from(level, key, origin);
                ([lo.x as f32, lo.y as f32, lo.z as f32], grid.brick_side(level) as f32)
            };
            let in_order = &scratch.drawn_ready_coarse;
            let mut items = Vec::new();
            for &key in &chunks {
                let (lo, side) = place(0, key);
                let quads = self.meshes.get(&key).map(|m| m.quads);
                items.push(DumpItem {
                    kind: 'C',
                    level: 0,
                    key,
                    lo,
                    side,
                    selected: true,
                    in_order: true,
                    mode: String::new(),
                    quads,
                    octants: 0,
                });
            }
            for (&key, gs) in &self.surfaces {
                let (lo, side) = place(key.0, key.1);
                items.push(DumpItem {
                    kind: 'B',
                    level: key.0,
                    key: key.1,
                    lo,
                    side,
                    selected: selected(key),
                    in_order: in_order.contains(&key),
                    mode: if in_order.contains(&key) { "Opaque".to_string() } else { String::new() },
                    quads: (gs.count != u32::MAX && gs.count > 0).then_some(gs.count / 3),
                    octants: 0,
                });
            }
            for (&key, gb) in &self.bricks {
                let (lo, side) = place(key.0, key.1);
                items.push(DumpItem {
                    kind: 'B',
                    level: key.0,
                    key: key.1,
                    lo,
                    side,
                    selected: selected(key),
                    in_order: in_order.contains(&key),
                    mode: if in_order.contains(&key) { "Opaque".to_string() } else { String::new() },
                    quads: (gb.buffers.is_some() || gb.quads > 0).then_some(gb.quads),
                    octants: 0,
                });
            }
            for &(level, key) in &unready_items {
                let (lo, side) = place(level, key);
                items.push(DumpItem {
                    kind: 'U',
                    level,
                    key,
                    lo,
                    side,
                    selected: true,
                    in_order: false,
                    mode: String::new(),
                    quads: None,
                    octants: 0,
                });
            }
            FrameDump { view_proj: camera.view_proj.to_f32(), items }
        });

        let mut morph_scale = if self.disable_geomorph || view.seams == cav_sim::world::clipmap::Seams::Off {
            0.0
        } else if let Some(ms) = self.morph_scale_override {
            ms
        } else if view.projection == cav_sim::Projection::Orthographic {
            0.0
        } else {
            nominal_morph_scale(&grid, view)
        };
        if self.plant_temporal_morph_jitter && morph_scale > 0.0 {
            self.jitter_phase ^= 1;
            morph_scale *= if self.jitter_phase != 0 { 1.08 } else { 0.92 };
        }
        let band_override = match self.fixed_morph {
            Some(m) => [m, 1.0, 0.0, 0.0],
            None => [0.0, 0.0, 0.0, 0.0],
        };
        let rules_on = look.voxel_colour && !frame.colour_rules.is_empty();
        let glow_mask = glow_mask_of(&frame.glow);
        let mut uniform = self.build_world_uniform(
            &grid,
            camera,
            view,
            pixels,
            look,
            quad_draw_end as u32,
            scratch.draws.len() as u32,
            morph_scale,
            band_override,
            rules_on,
            !frame.glow.is_empty(),
        );
        let emitter_quads =
            self.collect_emitter_quads(frame, &draw_items, &glow_mask, look.emitter_light, want_ao);
        let splat_uniform = self.build_splat_uniform(&uniform, pixels);
        let (sun_shadows_on, ss_bytes) =
            self.prepare_sun_shadows_for_draw(gpu, pipelines, frame, view, pixels, look);
        let draws_slice = &scratch.draws;
        self.upload_frame_buffers(
            gpu,
            pipelines,
            frame,
            &mut uniform,
            &planes,
            draws_slice,
            chunk_draw_end,
            max_mesh_slot,
            max_brick_slot,
            rules_on,
            uploaded_bytes + ss_bytes,
            camera.near as f32,
            view.projection == cav_sim::Projection::Orthographic,
            hiz,
        );
        self.scratch = scratch;
        Some(WorldDraw {
            chunks,
            draw_items,
            chunk_runs,
            brick_runs,
            surface_runs,
            emitter_light: look.emitter_light,
            light_volume: look.emitter_light && look.emissive_quality.has_light_volume(),
            daylight: look.daylight,
            sun_shadows: sun_shadows_on,
            emitter_quads,
            splat_uniform,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_world_uniform(
        &self,
        grid: &WorldGrid,
        camera: &Camera,
        view: &ViewSpec,
        pixels: [u32; 2],
        look: crate::look::ResolvedLook,
        quad_draw_end: u32,
        draw_count: u32,
        morph_scale: f32,
        band_override: [f32; 4],
        rules_on: bool,
        has_glow: bool,
    ) -> WorldUniform {
        let eye_f32 = camera.eye.to_f32();
        let forward = camera.forward.to_f32();
        let ortho = f32::from(u8::from(view.projection == cav_sim::Projection::Orthographic));
        let lit = f32::from(u8::from(look.key_light));
        let by_level =
            view.overlay.bands || view.overlay.world == cav_sim::world::lod_view::WorldOverlay::Level;
        let centre = (lod_centre(view) - camera.origin).to_f32();
        let emitter_on = look.emitter_light && has_glow;
        let vp_packed = (pixels[0].min(0xffff)) | (pixels[1].min(0xffff) << 16);
        let wind = if look.visual_sway { self.wind_state } else { crate::sway::WindFrameState::OFF };
        let wet_on = look.key_light && look.weather.is_some() && self.ground_wetness > 0.0;
        let rain = if wet_on {
            [
                self.ground_wetness.clamp(0.0, 1.0),
                crate::rain::WET_ALBEDO_FACTOR,
                1.0,
                if self.rain_dry_control { 1.0 } else { 0.0 },
            ]
        } else {
            [0.0; 4]
        };
        WorldUniform {
            view_proj: camera.view_proj.to_f32(),
            eye: [eye_f32[0], eye_f32[1], eye_f32[2], ortho],
            forward: [forward[0], forward[1], forward[2], self.effective_pre_exposure()],
            params: [grid.pitch as f32, f32::from(u8::from(by_level)), lit, grid.chunk_side() as f32],
            seams: [centre[0], centre[1], centre[2], morph_scale],
            band: [
                band_override[0],
                band_override[1],
                band_override[2],
                if self.level_dependent_sway_control { 1.0 } else { 0.0 },
            ],
            draws: [quad_draw_end, draw_count, u32::from(self.buried_faces_drawn), vp_packed],
            tests: [
                u32::from(self.force_face_morph_zero),
                u32::from(self.cw_negative_faces),
                if self.thin_faces_unwidened { 0 } else { pixels[0] },
                if self.thin_faces_unwidened { 0 } else { pixels[1] },
            ],
            look: [
                if look.ambient_occlusion { crate::ao::STRENGTH } else { 0.0 },
                f32::from(u8::from(self.ao_diagonal_unflipped)),
                if emitter_on { 1.0 } else { 0.0 },
                if emitter_on { self.splat_threshold_px } else { 0.0 },
            ],
            daylight: self.daylight.uniform_with_hdr(look.daylight, self.hdr_linear),
            colour: [
                f32::from(u8::from(rules_on)),
                camera.origin.z as f32,
                if emitter_on { self.splat_control_code } else { 0.0 },
                if emitter_on && self.use_cell_glow_scale { 1.0 } else { 0.0 },
            ],
            wind: [wind.wind0, wind.wind1, wind.wind2],
            rain,
            origin_mod: [
                camera.origin.x.rem_euclid(crate::sway::WIND_WRAP_M) as f32,
                camera.origin.y.rem_euclid(crate::sway::WIND_WRAP_M) as f32,
                camera.origin.z as f32,
                0.0,
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_piece_uniform(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        world_grid: Option<&WorldGrid>,
        camera: &Camera,
        view: &ViewSpec,
        pixels: [u32; 2],
        look: crate::look::ResolvedLook,
    ) {
        let default_grid = WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.25, supersample: 1 };
        let grid = world_grid.unwrap_or(&default_grid);
        let u = self.build_world_uniform(
            grid,
            camera,
            view,
            pixels,
            look,
            0,
            0,
            0.0,
            [0.0; 4],
            look.voxel_colour,
            false,
        );
        let (buf, _) = self.piece_uniform.get_or_insert_with(|| {
            cav_prof::count!(work, "gpu.buffers_created", 1);
            let buf = crate::tracked::buffer(
                gpu,
                crate::tracked::GpuMemoryKind::Globals,
                "world pieces uniform",
                size_of::<WorldUniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("world pieces uniform"),
                layout: &pipelines.piece_group0_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
            });
            (buf, bg)
        });
        crate::tracked::write_buffer(gpu, buf, 0, bytemuck::bytes_of(&u));
    }

    pub(crate) fn rig_bind_groups<'a>(
        &'a self,
        pipelines: &'a WorldPipelines,
        draw: Option<&WorldDraw>,
    ) -> (&'a wgpu::BindGroup, &'a wgpu::BindGroup) {
        let emitter_on = draw.is_some_and(|d| d.light_volume);
        let sun_on = draw.is_some_and(|d| d.sun_shadows);
        let bg1 = self.light.as_ref().filter(|_| emitter_on).unwrap_or(&pipelines.light_dummy);
        let bg3 = if self.active_group3
            && let Some((_, bg)) = &self.group3_cache
        {
            bg
        } else {
            self.sun_shadow
                .as_ref()
                .filter(|_| sun_on)
                .map_or(&pipelines.sun_shadow_dummy.bind_group, crate::sun_shadow::SunShadowGpu::bind_group)
        };
        (bg1, bg3)
    }

    pub(crate) fn piece_bind_groups<'a>(
        &'a self,
        pipelines: &'a WorldPipelines,
        draw: Option<&WorldDraw>,
    ) -> (&'a wgpu::BindGroup, &'a wgpu::BindGroup, &'a wgpu::BindGroup) {
        let bg0 = &self.piece_uniform.as_ref().expect("prepare_piece_uniform called").1;
        let (bg1, bg3) = self.rig_bind_groups(pipelines, draw);
        (bg0, bg1, bg3)
    }

    fn build_splat_uniform(&self, u: &WorldUniform, pixels: [u32; 2]) -> crate::emitter_splat::SplatUniform {
        let w = pixels[0].max(1) as f32;
        let h = pixels[1].max(1) as f32;
        crate::emitter_splat::SplatUniform {
            view_proj: u.view_proj,
            eye: u.eye,
            forward: u.forward,
            viewport: [w, h, 1.0 / w, 1.0 / h],
            counts: [0, 0, u32::from(u.colour[3] >= 0.5), 0],
            tests: [u.draws[2], u.tests[1], u.tests[2], u.tests[3]],
            splat_params: [u.look[3], 0.0, 1.0, cav_core::photometry::FRAMEBUFFER_CAP],
            daylight_params: [u.daylight[0][0], u.params[2], u.daylight[0][2], u.daylight[0][1]],
            sun_dir: u.daylight[1],
            sun_colour: u.daylight[2],
            sky_ambient: u.daylight[3],
            ground_ambient: u.daylight[4],
            horizon_colour: u.daylight[5],
            aerial: crate::aerial::AerialUniform::off(),
        }
    }

    fn collect_emitter_quads(
        &mut self,
        frame: &WorldFrame,
        draw_items: &[(u8, ChunkKey)],
        glow_mask: &[u64; 4],
        emitter_light: bool,
        want_ao: bool,
    ) -> Vec<[u32; 4]> {
        if !emitter_light || *glow_mask == [0; 4] || self.splat_threshold_px <= 0.0 {
            return Vec::new();
        }
        let smear = self.smear_coarse_subblock_materials;
        let use_cell_ref = self.cell_mesher_reference;
        let buried = self.buried_faces_drawn;
        let cull_undrawn = self.cull_against_undrawn_resident;
        let mut out = Vec::new();
        for (draw_idx, &(level, key)) in draw_items.iter().enumerate() {
            if level == 0 {
                if let Some(m) = self.meshes.get_mut(&key) {
                    if m.glow_mask != *glow_mask {
                        if !palette_has_glow(&m.source.palette, glow_mask) {
                            m.glow_mask = *glow_mask;
                            m.glow_quads.clear();
                        } else {
                            let cells = Arc::clone(&m.source);
                            let around = m.around;
                            let nbs: [Option<Arc<ChunkCells>>; 6] = std::array::from_fn(|face| {
                                if !around[face] && !buried && !cull_undrawn {
                                    return None;
                                }
                                let d = AROUND[face];
                                let nb = ChunkKey::new(
                                    key.x + i64::from(d[0]),
                                    key.y + i64::from(d[1]),
                                    key.z + i64::from(d[2]),
                                );
                                if around[face] { frame.chunks.get(&nb).cloned() } else { None }
                            });
                            let mesh = if use_cell_ref {
                                let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                                    nbs[face]
                                        .as_ref()
                                        .map(|nb| nb.materials_layer(face / 2, facing_layer(face)))
                                });
                                greedy_mesh_by_cells(
                                    &cells.materials(),
                                    layers.each_ref().map(Option::as_deref),
                                    0,
                                )
                            } else if want_ao && m.ao {
                                ao_mesh::greedy_mesh_chunk_ao(&cells, nbs.each_ref().map(Option::as_deref), 0)
                            } else {
                                greedy_mesh_chunk(&cells, nbs.each_ref().map(Option::as_deref), 0)
                            };
                            let packed = pack_quads(&mesh);
                            m.glow_quads = extract_glow_quads_from_packed(&packed, glow_mask);
                            m.glow_mask = *glow_mask;
                        }
                    }
                    for &[w0, w1] in &m.glow_quads {
                        out.push([draw_idx as u32, w0, w1, 0]);
                    }
                }
            } else if let Some(gb) = self.bricks.get_mut(&(level, key)) {
                if gb.glow_mask != *glow_mask {
                    if !palette_has_glow(&gb.source.cells.palette, glow_mask) {
                        gb.glow_mask = *glow_mask;
                        gb.glow_quads.clear();
                    } else {
                        let own = if smear {
                            std::borrow::Cow::Owned(gb.source.smeared_subblock_cells())
                        } else {
                            gb.source.effective_cells()
                        };
                        let around = gb.around;
                        let nbs: [Option<Arc<Brick>>; 6] = std::array::from_fn(|face| {
                            if !around[face] {
                                return None;
                            }
                            let d = AROUND[face];
                            let nb = (
                                level,
                                ChunkKey::new(
                                    key.x + i64::from(d[0]),
                                    key.y + i64::from(d[1]),
                                    key.z + i64::from(d[2]),
                                ),
                            );
                            frame.bricks.get(&nb).cloned()
                        });
                        let nb_cells: [Option<std::borrow::Cow<'_, ChunkCells>>; 6] =
                            std::array::from_fn(|face| {
                                nbs[face].as_deref().map(|b| {
                                    if smear {
                                        std::borrow::Cow::Owned(b.smeared_subblock_cells())
                                    } else {
                                        b.effective_cells()
                                    }
                                })
                            });
                        let nb_refs: [Option<&ChunkCells>; 6] = nb_cells.each_ref().map(|c| c.as_deref());
                        let mesh = if gb.ao {
                            ao_mesh::greedy_mesh_chunk_ao(&own, nb_refs, 0)
                        } else {
                            greedy_mesh_chunk(&own, nb_refs, 0)
                        };
                        let packed = pack_quads(&mesh);
                        gb.glow_quads = extract_glow_quads_from_packed(&packed, glow_mask);
                        gb.glow_mask = *glow_mask;
                    }
                }
                for &[w0, w1] in &gb.glow_quads {
                    out.push([draw_idx as u32, w0, w1, 0]);
                }
            }
        }
        out
    }

    pub(crate) fn emitter_buffers(&self) -> Option<crate::emitter_splat::EmitterWorldBuffers<'_>> {
        self.persistent.as_ref().map(|p| crate::emitter_splat::EmitterWorldBuffers {
            glow_palette: p.glow_palette.raw(),
            colour_palette: p.palette.raw(),
            slots: p.slots.raw(),
            draws: p.draws.raw(),
            culled: p.indirect.raw(),
            stamp: &p.stamp,
        })
    }

    /// Applies any staged sun-shadow occupancy word deltas on the GPU before culling/drawing.
    pub(crate) fn encode_sun_shadow_patch(&mut self, encoder: &mut wgpu::CommandEncoder) -> bool {
        self.sun_shadow.as_mut().is_some_and(|ss| ss.encode_patch(encoder))
    }

    /// The cull and cluster-compaction pass: culls every drawn chunk or coarse brick
    /// (`draw.draw_items`), populates `indirect[i]`, scans visible draws deterministically, and
    /// scatters compacted 64-item clusters for `draw_indirect`.
    pub fn cull(
        &self,
        pipelines: &WorldPipelines,
        encoder: &mut wgpu::CommandEncoder,
        draw: &WorldDraw,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.cull_phase1_with_hiz(pipelines, encoder, draw, &pipelines.hiz_dummy_group, timestamp_writes);
    }

    pub(crate) fn cull_phase1_with_hiz(
        &self,
        pipelines: &WorldPipelines,
        encoder: &mut wgpu::CommandEncoder,
        draw: &WorldDraw,
        hiz_group: &wgpu::BindGroup,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let Some(p) = &self.persistent else { return };
        if draw.draw_items.is_empty() {
            return;
        }
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("world cull"), timestamp_writes });
        pass.set_pipeline(&pipelines.cull);
        pass.set_bind_group(0, &p.cull_group, &[]);
        pass.set_bind_group(1, &p.dispatch_group, &[]);
        pass.set_bind_group(2, hiz_group, &[]);
        pass.dispatch_workgroups((draw.draw_items.len() as u32).div_ceil(64), 1, 1);
        pass.set_pipeline(&pipelines.scan);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&pipelines.scatter);
        pass.dispatch_workgroups_indirect(&p.dispatch_indirect, 0);
    }

    pub(crate) fn encode_cull_phase2_in_pass(
        &self,
        pipelines: &WorldPipelines,
        draw: &WorldDraw,
        hiz_group: &wgpu::BindGroup,
        pass: &mut wgpu::ComputePass<'_>,
    ) {
        let Some(p) = &self.persistent else { return };
        if draw.draw_items.is_empty() {
            return;
        }
        pass.set_pipeline(&pipelines.cull_phase2);
        pass.set_bind_group(0, &p.cull_group, &[]);
        pass.set_bind_group(1, &p.dispatch_group, &[]);
        pass.set_bind_group(2, hiz_group, &[]);
        pass.dispatch_workgroups((draw.draw_items.len() as u32).div_ceil(64), 1, 1);
        pass.set_pipeline(&pipelines.scan_phase2);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&pipelines.scatter);
        pass.dispatch_workgroups_indirect(&p.dispatch_indirect, 0);
    }

    /// Reads back the Two-Phase Hi-Z culling and cluster-compaction telemetry from the GPU's
    /// `compact_indirect` buffer (waits for the GPU: for tests only).
    ///
    /// # Errors
    /// When GPU buffer read-back fails.
    pub fn read_hiz_cull_stats(&self, gpu: &Gpu) -> Result<Option<HizCullStats>, String> {
        let Some(p) = &self.persistent else { return Ok(None) };
        let bytes = gpu.read_buffer(p.compact_indirect.raw())?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        if words.len() < 30 {
            return Ok(None);
        }
        let p1_hiz_culled = words[25];
        let p2_rescued = words[26];
        Ok(Some(HizCullStats {
            total_slots: self.drawn.len() as u32,
            frustum_visible_slots: words[24],
            phase1_hiz_culled_slots: p1_hiz_culled,
            phase2_rescued_slots: p2_rescued,
            occluded_culled_slots: p1_hiz_culled.saturating_sub(p2_rescued),
            phase1_clusters: words[28],
            phase2_clusters: words[29],
        }))
    }

    /// Returns the `compact_indirect` GPU buffer (`128` bytes, for `WL-O1`/`WL-O2` tests).
    #[must_use]
    pub fn compact_indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.persistent.as_ref().map(|p| p.compact_indirect.raw())
    }

    /// Returns the `dispatch_indirect` GPU buffer (words `[4..68]` hold per-mip Hi-Z indirect counts).
    #[must_use]
    pub(crate) fn hiz_dispatch_indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.persistent.as_ref().map(|p| p.dispatch_indirect.raw())
    }

    /// Draws the frame's level-0 chunks (`QuadArena`) and `level >= 1` smooth coarse surfaces
    /// (`SurfaceArena`, or fallback `QuadArena`) into `pass` with hardware `Face::Back` culling,
    /// zero `frag_depth`, zero `discard`, and no-op stencil (`TASK-S25-48`, `TASK-S25-59`).
    pub fn draw<'a>(
        &'a self,
        pipelines: &'a WorldPipelines,
        pass: &mut wgpu::RenderPass<'a>,
        draw: &'a WorldDraw,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> Option<u32> {
        self.draw_with_aerial(pipelines, pass, draw, None, timing)
    }

    /// [`Self::draw`] binding `aerial` (or `pipelines.aerial_dummy` when `None`) at `@group(2)`
    /// across both near `level == 0` chunk runs and far `level >= 1` smooth coarse surface runs.
    ///
    /// Returns the query index of the mark written between the chunks and the coarse surfaces
    /// (`None` where `timing` is inert or the adapter cannot write inside a pass).
    pub fn draw_with_aerial<'a>(
        &'a self,
        pipelines: &'a WorldPipelines,
        pass: &mut wgpu::RenderPass<'a>,
        draw: &'a WorldDraw,
        aerial: Option<&'a wgpu::BindGroup>,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> Option<u32> {
        let Some(p) = &self.persistent else { return None };
        let bg0 = if draw.emitter_light { &p.bind_group_lit } else { &p.bind_group_data };
        pass.set_bind_group(0, bg0, &[]);
        // The light volume is bound only where the pane's look has emitter light (S21-06): the data
        // look binds the off group, so its bytes are those of a world without emitters.
        let light = self.light.as_ref().filter(|_| draw.light_volume);
        pass.set_bind_group(1, light.unwrap_or(&pipelines.light_dummy), &[]);
        pass.set_bind_group(2, aerial.unwrap_or(&pipelines.aerial_dummy.bind_group), &[]);
        let sun_shadow_group = if self.active_group3
            && let Some((_, bg)) = &self.group3_cache
        {
            bg
        } else {
            self.sun_shadow
                .as_ref()
                .filter(|_| draw.sun_shadows)
                .map_or(&pipelines.sun_shadow_dummy.bind_group, crate::sun_shadow::SunShadowGpu::bind_group)
        };
        pass.set_bind_group(3, sun_shadow_group, &[]);

        let emit_quad_runs = |pass: &mut wgpu::RenderPass<'a>, runs: &'a [Run], indirect_offset: u64| {
            let mut active = runs.iter().filter(|r| !r.draws.is_empty()).peekable();
            if active.peek().is_none() {
                return;
            }
            pass.set_pipeline(if self.per_chunk_draw { &pipelines.chunk } else { &pipelines.quads });
            for run in active {
                if self.per_chunk_draw {
                    for i in run.draws.clone() {
                        let (level, key) = draw.draw_items[i];
                        let buffers = if level == 0 {
                            self.meshes.get(&key).and_then(|m| m.buffers.as_ref())
                        } else {
                            self.bricks.get(&(level, key)).and_then(|b| b.buffers.as_ref())
                        };
                        let Some((vertices, indices)) = buffers else { continue };
                        pass.set_vertex_buffer(0, vertices.slice(..));
                        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed_indirect(&p.indirect, (i * 20) as u64);
                    }
                } else if !run.quads.is_empty() {
                    debug_assert!(runs.len() <= 1, "compact_indirect covers all quad draws in one run");
                    pass.set_index_buffer(
                        pipelines.quad_cluster_indices.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    pass.draw_indexed_indirect(&p.compact_indirect, indirect_offset);
                }
            }
        };

        let emit_surface_runs = |pass: &mut wgpu::RenderPass<'a>, runs: &'a [SurfaceRun]| {
            let mut active = runs.iter().filter(|r| !r.draws.is_empty()).peekable();
            if active.peek().is_none() {
                return;
            }
            pass.set_pipeline(if self.per_chunk_draw {
                &pipelines.surface_chunk
            } else {
                &pipelines.surface
            });
            for run in active {
                if self.per_chunk_draw {
                    for i in run.draws.clone() {
                        let key = draw.draw_items[i];
                        let Some((vertices, indices)) =
                            self.surfaces.get(&key).and_then(|s| s.buffers.as_ref())
                        else {
                            continue;
                        };
                        pass.set_vertex_buffer(0, vertices.slice(..));
                        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed_indirect(&p.indirect, (i * 20) as u64);
                    }
                } else if !run.indices.is_empty() {
                    debug_assert!(runs.len() <= 1, "compact_indirect covers all surface draws in one run");
                    pass.draw_indirect(&p.compact_indirect, 40);
                }
            }
        };

        emit_quad_runs(pass, &draw.chunk_runs, 0);
        let chunks_end = timing.mark(pass);
        if self.aerial_near_only {
            pass.set_bind_group(2, &pipelines.aerial_dummy.bind_group, &[]);
        }
        emit_quad_runs(pass, &draw.brick_runs, 20);
        emit_surface_runs(pass, &draw.surface_runs);
        chunks_end
    }

    /// For tests: the cull pass's output (its indirect draws, 20 bytes per item) and the level-0
    /// chunks of `draw`, in order (`0..draw.chunks.len()`).
    #[must_use]
    pub fn indirect<'a>(&'a self, draw: &'a WorldDraw) -> (Option<&'a wgpu::Buffer>, &'a [ChunkKey]) {
        (self.persistent.as_ref().filter(|_| !draw.chunks.is_empty()).map(|p| p.indirect.raw()), &draw.chunks)
    }

    /// Counts `(chunks_drawn, bricks_marched)` in `draw`: level-0 chunks and coarse bricks
    /// (`level >= 1`) in the frame's draw list. The counter keeps its name in `docs/profile/spans.md`.
    pub(crate) fn item_counts(draw: &WorldDraw) -> (u64, u64) {
        let bricks = draw.draw_items.iter().filter(|(level, _)| *level > 0).count();
        (draw.chunks.len() as u64, bricks as u64)
    }

    /// Counts `(draw_calls, indirect_draws)` issued by [`Self::draw`] for `draw`.
    pub(crate) fn draw_counts(&self, draw: &WorldDraw) -> (u64, u64) {
        if self.persistent.is_none() {
            return (0, 0);
        }
        let mut draws: u64 = 0;
        let mut indirect: u64 = 0;
        for runs in [&draw.chunk_runs, &draw.brick_runs] {
            for run in runs.iter().filter(|r| !r.draws.is_empty()) {
                if self.per_chunk_draw {
                    for i in run.draws.clone() {
                        let (level, key) = draw.draw_items[i];
                        let buffers = if level == 0 {
                            self.meshes.get(&key).and_then(|m| m.buffers.as_ref())
                        } else {
                            self.bricks.get(&(level, key)).and_then(|b| b.buffers.as_ref())
                        };
                        if buffers.is_some() {
                            draws += 1;
                            indirect += 1;
                        }
                    }
                } else if !run.quads.is_empty() {
                    draws += 1;
                    indirect += 1;
                }
            }
        }
        for run in draw.surface_runs.iter().filter(|r| !r.draws.is_empty()) {
            if self.per_chunk_draw {
                for i in run.draws.clone() {
                    let key = draw.draw_items[i];
                    if self.surfaces.get(&key).and_then(|s| s.buffers.as_ref()).is_some() {
                        draws += 1;
                        indirect += 1;
                    }
                }
            } else if !run.indices.is_empty() {
                draws += 1;
                indirect += 1;
            }
        }
        (draws, indirect)
    }
}

fn nominal_morph_scale(grid: &WorldGrid, view: &ViewSpec) -> f32 {
    cav_sim::world::cut::View::perspective(
        grid,
        lod_centre(view),
        1080.0,
        cav_sim::FOV_Y_DEGREES,
        16.0 / 9.0,
        1.0,
    )
    .morph_scale_f32(1000)
}

fn build_has_finer_set(drawn_set: &HashSet<(u8, ChunkKey)>) -> HashSet<(u8, ChunkKey)> {
    let mut has_finer: HashSet<(u8, ChunkKey)> = HashSet::default();
    for &(level, key) in drawn_set {
        for to in level + 1..cav_sim::world::clipmap::MAX_LEVELS {
            if !has_finer.insert((to, cav_sim::world::clipmap::ancestor(level, key, to))) {
                break;
            }
        }
    }
    has_finer
}

fn surface_neighbour_masks(
    drawn_set: &HashSet<(u8, ChunkKey)>,
    has_finer_set: &HashSet<(u8, ChunkKey)>,
    level: u8,
    key: ChunkKey,
    surface_min_level: u8,
) -> (u32, u32, u8, u8) {
    cav_sim::world::coarse::surface_neighbour_masks_at(
        drawn_set,
        has_finer_set,
        level,
        key,
        surface_min_level,
    )
}

impl Persistent {
    #[allow(clippy::too_many_arguments)]
    fn make_bind_group(
        device: &wgpu::Device,
        pipelines: &WorldPipelines,
        label: &str,
        uniform: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        slots: &wgpu::Buffer,
        arena: &wgpu::Buffer,
        draws: &wgpu::Buffer,
        indirect: &wgpu::Buffer,
        colour_rules: &wgpu::Buffer,
        sway_rules: &wgpu::Buffer,
        emitter_buf: &wgpu::Buffer,
        surface_verts: &wgpu::Buffer,
        surface_indices: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: arena.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: indirect.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: colour_rules.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: sway_rules.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: emitter_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: surface_verts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: surface_indices.as_entire_binding() },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_cull_bind_group(
        device: &wgpu::Device,
        pipelines: &WorldPipelines,
        cull_uniform: &wgpu::Buffer,
        draws: &wgpu::Buffer,
        slots: &wgpu::Buffer,
        indirect: &wgpu::Buffer,
        compact_indirect: &wgpu::Buffer,
        visible_draws: &wgpu::Buffer,
        draw_clusters: &wgpu::Buffer,
        visible_clusters: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world cull"),
            layout: &pipelines.cull_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cull_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: indirect.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: compact_indirect.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: visible_draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: draw_clusters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: visible_clusters.as_entire_binding() },
            ],
        })
    }

    fn rebuild_bind_group(
        &mut self,
        device: &wgpu::Device,
        pipelines: &WorldPipelines,
        arena: &wgpu::Buffer,
        surface_verts: &wgpu::Buffer,
        surface_indices: &wgpu::Buffer,
    ) {
        self.bind_group_lit = Self::make_bind_group(
            device,
            pipelines,
            "world lit",
            &self.uniform,
            &self.palette,
            &self.slots,
            arena,
            &self.draws,
            &self.visible_clusters,
            &self.colour_rules,
            &self.sway_rules,
            self.glow_palette.raw(),
            surface_verts,
            surface_indices,
        );
        self.bind_group_data = Self::make_bind_group(
            device,
            pipelines,
            "world data",
            &self.uniform,
            &self.palette,
            &self.slots,
            arena,
            &self.draws,
            &self.visible_clusters,
            &self.colour_rules,
            &self.sway_rules,
            pipelines.emitter_dummy.raw(),
            surface_verts,
            surface_indices,
        );
    }

    fn grow_visible_clusters(
        &mut self,
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        arena: &wgpu::Buffer,
        surface_verts: &wgpu::Buffer,
        surface_indices: &wgpu::Buffer,
        new_cap: u32,
    ) {
        cav_prof::count!(work, "gpu.buffers_created", 1);
        self.visible_clusters = crate::tracked::buffer(
            gpu,
            crate::tracked::GpuMemoryKind::Indirect,
            "world visible clusters",
            u64::from(new_cap) * 8,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        self.visible_clusters_cap = new_cap;
        self.rebuild_bind_group(&gpu.device, pipelines, arena, surface_verts, surface_indices);
        self.cull_group = Self::make_cull_bind_group(
            &gpu.device,
            pipelines,
            &self.cull_uniform,
            &self.draws,
            &self.slots,
            &self.indirect,
            &self.compact_indirect,
            &self.visible_draws,
            &self.draw_clusters,
            &self.visible_clusters,
        );
    }

    /// The persistent world buffers and bind groups over `arena`, `surface_verts`, and
    /// `surface_indices` (zero `store` or `around` buffers).
    fn new(
        gpu: &Gpu,
        pipelines: &WorldPipelines,
        arena: &wgpu::Buffer,
        surface_verts: &wgpu::Buffer,
        surface_indices: &wgpu::Buffer,
    ) -> Self {
        use crate::tracked::GpuMemoryKind as K;
        let buffer = |kind, label, size: usize, usage| {
            cav_prof::count!(work, "gpu.buffers_created", 1);
            crate::tracked::buffer(gpu, kind, label, size as u64, usage | wgpu::BufferUsages::COPY_DST)
        };
        use wgpu::BufferUsages as U;
        let uniform = buffer(K::Globals, "world", size_of::<WorldUniform>(), U::UNIFORM);
        let palette = buffer(K::Globals, "world palette", 256 * 16, U::UNIFORM);
        let slots = buffer(K::ChunkMeshes, "world slots", MAX_WORLD_SLOTS * size_of::<GpuSlot>(), U::STORAGE);
        let glow_palette = buffer(K::Globals, "world glow palette", 256 * 16, U::UNIFORM);
        let colour_rules = buffer(K::Globals, "world colour rules", 512 * 16, U::UNIFORM);
        let sway_rules = buffer(K::Globals, "world sway rules", 512 * 16, U::UNIFORM);
        let draws = buffer(K::ChunkMeshes, "world draws", MAX_WORLD_SLOTS * 16, U::STORAGE);
        let indirect = buffer(
            K::Indirect,
            "world indirect",
            MAX_WORLD_SLOTS * 20,
            U::STORAGE | U::INDIRECT | U::COPY_SRC,
        );
        let compact_indirect =
            buffer(K::Indirect, "world compact indirect", 128, U::STORAGE | U::INDIRECT | U::COPY_SRC);
        let dispatch_indirect =
            buffer(K::Indirect, "world dispatch indirect", 16 + 16 * 16, U::STORAGE | U::INDIRECT);
        let visible_draws = buffer(K::Indirect, "world visible draws", MAX_WORLD_SLOTS * 16, U::STORAGE);
        let draw_clusters = buffer(K::Indirect, "world draw clusters", MAX_WORLD_SLOTS * 4, U::STORAGE);
        let visible_clusters_cap = INITIAL_VISIBLE_CLUSTERS;
        let visible_clusters =
            buffer(K::Indirect, "world visible clusters", visible_clusters_cap as usize * 8, U::STORAGE);
        let cull_uniform = buffer(K::Globals, "world cull", size_of::<CullUniform>(), U::UNIFORM);
        let bind_group_lit = Self::make_bind_group(
            &gpu.device,
            pipelines,
            "world lit",
            &uniform,
            &palette,
            &slots,
            arena,
            &draws,
            &visible_clusters,
            &colour_rules,
            &sway_rules,
            glow_palette.raw(),
            surface_verts,
            surface_indices,
        );
        let bind_group_data = Self::make_bind_group(
            &gpu.device,
            pipelines,
            "world data",
            &uniform,
            &palette,
            &slots,
            arena,
            &draws,
            &visible_clusters,
            &colour_rules,
            &sway_rules,
            pipelines.emitter_dummy.raw(),
            surface_verts,
            surface_indices,
        );
        let cull_group = Self::make_cull_bind_group(
            &gpu.device,
            pipelines,
            &cull_uniform,
            &draws,
            &slots,
            &indirect,
            &compact_indirect,
            &visible_draws,
            &draw_clusters,
            &visible_clusters,
        );
        let dispatch_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world cull dispatch"),
            layout: &pipelines.dispatch_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: dispatch_indirect.as_entire_binding() }],
        });
        Self {
            uniform,
            palette,
            colour_rules,
            sway_rules,
            slots,
            glow_palette,
            draws,
            indirect,
            compact_indirect,
            dispatch_indirect,
            visible_draws,
            draw_clusters,
            visible_clusters,
            visible_clusters_cap,
            cull_uniform,
            last_uniform: None,
            last_cull_uniform: None,
            bind_group_lit,
            bind_group_data,
            cull_group,
            dispatch_group,
            stamp: crate::renderer::ResourceStamp::new(),
        }
    }
}

/// Badge warning note emitted when budget or resolution limits raise `τ_eff` or `τ_app,eff`
/// (`lod-transitions.md` §10.7).
pub(crate) fn lod_budget_note(handover_in: &CutHandover) -> Option<String> {
    if handover_in.limited
        || handover_in.tau_eff_milli > handover_in.tau_milli
        || handover_in.tau_app_eff_milli > handover_in.tau_milli
    {
        let geom_px = handover_in.tau_eff_milli as f64 / 1000.0;
        let app_px = handover_in.tau_app_eff_milli as f64 / 1000.0;
        let reported_px = geom_px.max(app_px);
        Some(format!("LOD error {reported_px:.1} px, budget (geom {geom_px:.1} px, app {app_px:.1} px)"))
    } else {
        None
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
            prefabs: Default::default(),
            instances: Vec::new(),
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
        for q in pack_quads(&plain) {
            assert_eq!(q[1] >> 8, 0, "no glow and no AO: word 1 is the material alone");
        }
        let packed = pack_quads(&scaled);
        assert!(packed.iter().any(|q| q[1] >> 24 == 40) && packed.iter().any(|q| q[1] >> 24 == 90));
        for (q, v) in packed.iter().zip(scaled.vertices.chunks(4)) {
            assert_eq!(unpack_quad(*q, 0xBEEF).as_slice(), v);
            assert_eq!((q[1] >> 8) & 0xFFFF, 0, "the slot is not in the quad");
        }
        let q = packed[0];
        assert_ne!(unpack_quad([q[0], q[1] ^ (1 << 24)], 0xBEEF), unpack_quad(q, 0xBEEF));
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
            let packed = pack_quads(mesh);
            assert_eq!(packed.len() * 4, mesh.vertices.len());
            for (k, q) in packed.iter().enumerate() {
                let mut want: [ChunkVertex; 4] = mesh.vertices[4 * k..4 * k + 4].try_into().unwrap();
                for v in &mut want {
                    v.cell[3] = slot as u16;
                }
                assert_eq!(unpack_quad(*q, slot as u16), want, "quad {k}");
                let first = (4 * k) as u32;
                assert_eq!(
                    mesh.indices[6 * k..6 * k + 6],
                    [first, first + 1, first + 2, first, first + 2, first + 3]
                );
            }
            quads += packed.len();
        }
        assert!(quads > 2000 && meshes[1].vertices.len() == 24, "{quads}");
        let q = pack_quads(&meshes[0])[7];
        for bit in 0..29 {
            assert_ne!(unpack_quad([q[0] ^ (1 << bit), q[1]], 0), unpack_quad(q, 0), "bit {bit}");
        }
        // Word 1: the material (bits 0 to 7), the AO byte (8 to 15) and the glow scale (24 to 31)
        // are the quad's; the free bits 16 to 23 are read by nothing (control: flipping a used bit shows).
        for bit in (0..16).chain(24..32) {
            assert_ne!(unpack_quad([q[0], q[1] ^ (1 << bit)], 0), unpack_quad(q, 0), "word 1 bit {bit}");
        }
        for bit in 16..24 {
            assert_eq!(unpack_quad([q[0], q[1] ^ (1 << bit)], 0), unpack_quad(q, 0), "free bit {bit}");
        }
    }

    #[test]
    fn a_mesh_without_ao_is_made_again_when_a_look_wants_ao_and_not_otherwise() {
        // TASK-S21-01. Criteria, written before the run: a chunk whose mesh was made without AO
        // is stale (to be made again) exactly when AO is wanted; a mesh made with AO is never
        // stale for it, wanted or not (a world once baked stays baked); the data look's world,
        // never asking, is never made again for it. Control: a mesh with AO but wanting none is
        // left alone, and one without AO wanting it is not (the two differ).
        let key = ChunkKey::new(0, 0, 0);
        let cells = Arc::new(ChunkCells {
            key,
            leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
            palette: vec![0],
        });
        let mut frame = WorldFrame {
            grid: Some(WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.25, supersample: 1 }),
            ..WorldFrame::default()
        };
        frame.chunks_mut().insert(key, Arc::clone(&cells));
        let near = [(key, frame.chunks.get(&key).unwrap())];
        let occluders: HashSet<ChunkKey> = [key].into_iter().collect();
        let empty: HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])> = HashMap::default();
        let around = around_l0(&frame, &occluders, key, false, false);
        let stale = |ao: bool, want: bool| {
            let mut meshes: HashMap<ChunkKey, GpuMesh> = HashMap::default();
            meshes.insert(
                key,
                GpuMesh {
                    slot: 0,
                    buffers: None,
                    block: None,
                    quads: 6,
                    count: 36,
                    vertex_count: 24,
                    source: Arc::clone(&cells),
                    around,
                    ao,
                    sway_hash: 0,
                    glow_mask: [0; 4],
                    glow_quads: Vec::new(),
                },
            );
            let eye = cav_core::Vec3::new(1.0, 1.0, 1.0);
            to_mesh_with(&meshes, &empty, &near, &occluders, &frame, eye, false, false, want).len()
        };
        assert_eq!(stale(false, false), 0, "no AO made, none wanted: left alone");
        assert_eq!(stale(false, true), 1, "no AO made, AO wanted: made again");
        assert_eq!(stale(true, true), 0, "AO made, AO wanted: left alone");
        assert_eq!(stale(true, false), 0, "AO made, none wanted: left alone (the shader ignores the byte)");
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
            assert_eq!(pack_quads(&got_chunk), pack_quads(&want));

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

        let mut out =
            Mesh { vertices: Vec::with_capacity(4096), indices: Vec::with_capacity(6144), ao: false };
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

    #[test]
    fn wl_m2_zero_frag_depth_backface_cull_and_arena_footprint() {
        // WL-M2 (`docs/research/world-lod-and-town.md` §2.2, §6):
        // 1. `0` occurrences of `frag_depth`, `fs_brick`, `fs_brick_band`, `MAX_BURIED_STEPS`, or
        //    `MAX_BRICK_OVERDRAW` in `render_source()` (hardware Early-Z restored).
        // 2. `0` bytes in GPU brick voxel `store` or `around` (`WorldGpu::brick_store_bytes`).
        // 3. `8,192` mixed L0..L3 world slots (`town` + multi-material 3D buildings) fit inside
        //    `<= 20 MiB` of `QuadArena` (vs the retired `34.27 MB` `store + around` buffers).
        let wgsl = render_source();
        for forbidden in ["frag_depth", "fs_brick", "fs_brick_band", "MAX_BURIED_STEPS", "MAX_BRICK_OVERDRAW"]
        {
            assert!(!wgsl.contains(forbidden), "forbidden token `{forbidden}` still in world_render.wgsl");
        }
        // Control: scanner catches a planted `@builtin(frag_depth)`.
        let planted = format!("{wgsl}\n// @builtin(frag_depth)");
        assert!(planted.contains("frag_depth"));

        let world_gpu = WorldGpu::default();
        assert_eq!(world_gpu.brick_store_bytes(), 0);

        let spec = cav_sim::dev::town();
        let world = cav_sim::world::World::new(spec.world.as_ref().expect("town world"));
        let mut quad_counts = Vec::new();
        for kz in -1..=2 {
            for ky in -16..=15 {
                for kx in -16..=15 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Some(c) = world.chunk(key).expect("chunk") {
                        let cells = ChunkCells::of(&c);
                        let m = greedy_mesh_chunk(&cells, [None; 6], 0);
                        if !m.indices.is_empty() {
                            quad_counts.push((m.indices.len() / 6) as u32);
                        }
                    }
                    if quad_counts.len() >= 256 {
                        break;
                    }
                }
                if quad_counts.len() >= 256 {
                    break;
                }
            }
            if quad_counts.len() >= 256 {
                break;
            }
        }
        for level in [1u8, 2, 3] {
            for ky in -4..=3 {
                for kx in -4..=3 {
                    let key = ChunkKey::new(kx, ky, 0);
                    if let Some(b) = world.brick(level, key) {
                        let m = greedy_mesh_chunk(&b.cells, [None; 6], 0);
                        if !m.indices.is_empty() {
                            quad_counts.push((m.indices.len() / 6) as u32);
                        }
                    }
                }
            }
        }
        assert!(quad_counts.len() >= 64, "collected {} sample meshes", quad_counts.len());

        let mut arena = QuadArena::default();
        for slot in 0..8_192usize {
            let q = quad_counts[slot % quad_counts.len()];
            let got = arena.take(q, MAX_WORLD_QUADS as u32);
            assert!(got.is_some(), "8,192 slots exhausted QuadArena at slot {slot}");
        }
        let arena_bytes = (arena.top as usize) * 8;
        let twenty_mib = 20 * 1024 * 1024;
        eprintln!(
            "WL-M2 QuadArena 8,192 slots: top={} quads, bytes={arena_bytes} ({:.2} MiB) vs legacy brick store {} B ({:.2} MiB)",
            arena.top,
            arena_bytes as f64 / (1024.0 * 1024.0),
            8_192 * BRICK_WORDS * 4 + 8_192 * 16,
            (8_192 * BRICK_WORDS * 4 + 8_192 * 16) as f64 / (1024.0 * 1024.0)
        );
        assert!(arena_bytes <= twenty_mib, "8,192 slots took {arena_bytes} B (> 20 MiB = {twenty_mib} B)");
        // Control: retired 8,192-slot brick store + `around` table took 34,275,328 B (> 20 MiB).
        let legacy_brick_store_bytes = 8_192 * BRICK_WORDS * 4 + 8_192 * 16;
        assert!(legacy_brick_store_bytes > 34_000_000 && legacy_brick_store_bytes > twenty_mib);
    }

    #[test]
    fn wl_m2_all_six_faces_wind_ccw_and_cw_negative_control_culls_walls() {
        // WL-M2 (`docs/research/world-lod-and-town.md` §2.2, §6):
        // All 6 faces (`-X, +X, -Y, +Y, -Z, +Z`) across `greedy_mesh`, `greedy_mesh_chunk`,
        // `pack_quads` / `unpack_quad`, and `vs_quad` (at `pitch * 2^level` for levels `0..11`)
        // must wind counter-clockwise (`FrontFace::Ccw`) when viewed from outside:
        //   1. `(p1 - p0) x (p2 - p0) . outward_normal > 0` in right-handed world space.
        //   2. Projected 2D WebGPU NDC signed area is strictly positive when viewed from outside
        //      (both Perspective and Orthographic) and strictly negative from behind (`Face::Back`).
        // Control: leaving `-axis` (`(face & 1) == 0`) in legacy CW order yields negative outward
        // normal dot product and negative NDC signed area, culling 100% of `-X, -Y, -Z` walls!
        let mut cells_raw = vec![0u8; CHUNK_CELLS];
        for z in 4..20u32 {
            for y in 6..26u32 {
                for x in 5..25u32 {
                    cells_raw[cell_index([x, y, z])] = 2;
                }
            }
        }
        let mesh = greedy_mesh(&cells_raw, [None; 6], 42);
        assert_eq!(mesh.vertices.len(), 6 * 4, "box should merge to 6 quads (one per face)");
        let packed = pack_quads(&mesh);

        let normals: [[f64; 3]; 6] = [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ];
        let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };

        let ndc_signed_area = |cam: &Camera, p0: cav_core::Vec3, p1: cav_core::Vec3, p2: cav_core::Vec3| {
            let proj = |p: cav_core::Vec3| {
                let c = cam.view_proj.transform(p - cam.origin);
                assert!(c[3] > 0.0, "behind w=0: {c:?}");
                // WebGPU `FrontFace::Ccw` is defined in clip/NDC `(x/w, y/w)` (`+x` right, `+y` up).
                [c[0] / c[3], c[1] / c[3]]
            };
            let [q0, q1, q2] = [proj(p0), proj(p1), proj(p2)];
            (q1[0] - q0[0]) * (q2[1] - q0[1]) - (q1[1] - q0[1]) * (q2[0] - q0[0])
        };

        let vs_quad_pos = |word0: u32, vertex_mod_6: usize, flip_neg: bool, cell_m: f64| -> cav_core::Vec3 {
            let plane = word0 & 63;
            let a = (word0 >> 6) & 31;
            let b = (word0 >> 11) & 31;
            let width = ((word0 >> 16) & 31) + 1;
            let height = ((word0 >> 21) & 31) + 1;
            let face = (word0 >> 26) & 7;
            let corners = [(0u32, 0u32), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)];
            let raw = corners[vertex_mod_6];
            let c = if (face & 1 == 0) && flip_neg { (raw.1, raw.0) } else { raw };
            let axis = (face / 2) as usize;
            let mut p = [0u32; 3];
            p[axis] = plane;
            p[(axis + 1) % 3] = a + c.0 * width;
            p[(axis + 2) % 3] = b + c.1 * height;
            cav_core::Vec3::new(f64::from(p[0]) * cell_m, f64::from(p[1]) * cell_m, f64::from(p[2]) * cell_m)
        };

        let mut seen_faces = [false; 6];
        let mut cw_control_culled = 0usize;
        for &level in &[0u8, 1, 5, 11] {
            let cell_m = 0.1 * f64::from(1u32 << level);
            let centre = cav_core::Vec3::new(15.0 * cell_m, 16.0 * cell_m, 12.0 * cell_m);
            let dist = 80.0 * cell_m;

            for (qi, &q) in packed.iter().enumerate() {
                let unpacked = unpack_quad(q, 42);
                assert_eq!(&unpacked[..], &mesh.vertices[4 * qi..4 * qi + 4]);
                let face = usize::from(unpacked[0].attributes[0]);
                seen_faces[face] = true;

                // Both triangles `(0, 1, 2)` and `(0, 2, 3)` in `vs_quad` (`0..3` and `3..6`).
                for tri_base in [0usize, 3] {
                    let p0 = vs_quad_pos(q[0], tri_base, true, cell_m);
                    let p1 = vs_quad_pos(q[0], tri_base + 1, true, cell_m);
                    let p2 = vs_quad_pos(q[0], tri_base + 2, true, cell_m);
                    let e1 = (p1 - p0).to_array();
                    let e2 = (p2 - p0).to_array();
                    assert!(
                        dot(cross(e1, e2), normals[face]) > 0.0,
                        "L{level} face {face} tri {tri_base} not outward CCW"
                    );

                    // Camera looking straight at this face from outside vs from behind.
                    let named = match face {
                        0 => (cav_sim::NamedView::West, cav_sim::NamedView::East),
                        1 => (cav_sim::NamedView::East, cav_sim::NamedView::West),
                        2 => (cav_sim::NamedView::South, cav_sim::NamedView::North),
                        3 => (cav_sim::NamedView::North, cav_sim::NamedView::South),
                        4 => (cav_sim::NamedView::Bottom, cav_sim::NamedView::Top),
                        _ => (cav_sim::NamedView::Top, cav_sim::NamedView::Bottom),
                    };
                    for proj in [cav_sim::Projection::Perspective, cav_sim::Projection::Orthographic] {
                        let mut v_front = ViewSpec::framing(
                            &cav_sim::SceneSpec::room(),
                            named.0,
                            proj,
                            cav_sim::DrawStyle::Shaded,
                        );
                        v_front.target = centre.to_array();
                        v_front.distance = dist;
                        let cam_front = Camera::new(&v_front, 16.0 / 9.0);
                        assert!(
                            ndc_signed_area(&cam_front, p0, p1, p2) > 0.0,
                            "L{level} face {face} {proj:?}: front view was culled by Face::Back"
                        );

                        let mut v_back = ViewSpec::framing(
                            &cav_sim::SceneSpec::room(),
                            named.1,
                            proj,
                            cav_sim::DrawStyle::Shaded,
                        );
                        v_back.target = centre.to_array();
                        v_back.distance = dist;
                        let cam_back = Camera::new(&v_back, 16.0 / 9.0);
                        assert!(
                            ndc_signed_area(&cam_back, p0, p1, p2) < 0.0,
                            "L{level} face {face} {proj:?}: back view was NOT culled by Face::Back"
                        );

                        // Control: legacy unflipped (`flip_neg = false`) negative-axis faces wind CW
                        // and get culled from the front under `Face::Back`!
                        if face & 1 == 0 {
                            let c0 = vs_quad_pos(q[0], tri_base, false, cell_m);
                            let c1 = vs_quad_pos(q[0], tri_base + 1, false, cell_m);
                            let c2 = vs_quad_pos(q[0], tri_base + 2, false, cell_m);
                            assert!(ndc_signed_area(&cam_front, c0, c1, c2) < 0.0);
                            cw_control_culled += 1;
                        }
                    }
                }
            }
        }
        assert!(seen_faces.iter().all(|&s| s));
        assert_eq!(cw_control_culled, 4 * 3 * 2 * 2);
    }

    #[test]
    fn lt6_smooth_l1_to_l0_finer_skirts_block_grazing_rays_and_unskirted_control_leaks() {
        // LT-6 / LT-11 (`docs/research/lod-transitions.md` §4.4, §6): across a sloped `L0`
        // (greedy cubic `QuadArena`) to `L1` (smooth `SurfaceArena`) boundary at `x = 0`, where
        // smooth `L1` rises above `L0`'s discrete voxel step in a trough, matter-clamped inward
        // `finer_skirts` seal every grazing ray (`leaks == 0`), whereas disabling skirts
        // (`with_skirts = false`, paired failing control) leaks rays (`control_leaks > 0`).
        let mut cb = cav_core::voxel::coarse::CoarseBrick::empty(1, ChunkKey::new(-1, 0, 0));
        for z in 0..32usize {
            for y in 0..32usize {
                // Smooth trough at `y in 8..24` with fractional occupancy `0.85` at `z = 15` so
                // smooth `L1` sits ~`15.85 m` while an `L0` step sits at `15.50 m`.
                let f = if z < 15 {
                    1.0
                } else if z == 15 {
                    0.85
                } else {
                    0.0
                };
                for x in 0..32usize {
                    cb.fraction[x + 32 * (y + 32 * z)] = f;
                }
            }
        }
        let hood = cav_core::voxel::coarse::mesh::Neighbourhood::alone(&cb)
            .with([1, 0, 0], &cb)
            .with_empty_neg([false; 3]);
        let mut sm = cav_core::voxel::coarse::mesh::Mesher::new().mesh(&hood, &[[180, 170, 155]]);
        sm.build_finer_skirts(&cb);

        let hit = |tris: &[[cav_core::Vec3; 3]], orig: cav_core::Vec3, dir: cav_core::Vec3| {
            tris.iter().any(|&[v0, v1, v2]| {
                let (e1, e2) = (v1 - v0, v2 - v0);
                if dir.dot(e1.cross(e2)) >= -1e-12 {
                    return false;
                }
                let pvec = dir.cross(e2);
                let det = e1.dot(pvec);
                if det.abs() <= 1e-12 {
                    return false;
                }
                let tvec = orig - v0;
                let u = tvec.dot(pvec) / det;
                let qvec = tvec.cross(e1);
                let v = dir.dot(qvec) / det;
                (0.0..=1.0).contains(&u) && v >= 0.0 && u + v <= 1.0 && e2.dot(qvec) / det > 1e-6
            })
        };

        let build_world_tris = |with_skirts: bool| -> Vec<[cav_core::Vec3; 3]> {
            // `L1` brick `(-1, 0, 0)` spans `x in [-32, 0], y in [0, 32], z in [0, 32]` (`cell = 1 m`),
            // facing finer `L0` across `+X` (`face = 1`, `finer_face_mask = 1 << 1`).
            let indices = sm.active_indices(0, 1 << 1, true, with_skirts);
            let lo = cav_core::Vec3::new(-32.0, 0.0, 0.0);
            indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|idx| {
                    idx.map(|vi| {
                        let p = sm.vertex_at(vi).position;
                        lo + cav_core::Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
                    })
                })
                .collect()
        };

        let probe_leaks = |tris: &[[cav_core::Vec3; 3]]| -> usize {
            let mut leaked = 0;
            // Grazing rays from `(x = +4.0, y, z = 16.30)` aiming downward across `x = 0` at
            // `z_cross = 15.62` (above `L0` at `15.50 m`, below `L1` top at `~15.85 m`).
            let dir = cav_core::Vec3::new(-4.0, 0.0, 15.62 - 16.30).normalised();
            for yi in 4..28 {
                let orig = cav_core::Vec3::new(4.0, f64::from(yi) + 0.5, 16.30);
                if !hit(tris, orig, dir) {
                    leaked += 1;
                }
            }
            leaked
        };

        let skirted_leaks = probe_leaks(&build_world_tris(true));
        let unskirted_leaks = probe_leaks(&build_world_tris(false));
        assert_eq!(skirted_leaks, 0, "finer_skirts must seal grazing L1->L0 rays");
        assert!(
            unskirted_leaks > 0,
            "control: disabling finer_skirts must leak grazing rays under smooth L1"
        );
    }

    #[test]
    fn wl_m2_same_level_drawn_neighbour_culling_seals_lod_steps() {
        // WL-M2 (`docs/research/world-lod-and-town.md` §2.2, §6):
        // Across an `L0 | L1` LOD step (`x < 0` drawn at L1 `(-1, 0, 0)`, `x >= 0` drawn at L0
        // `(0, 0, 0)` and `(0, 1, 0)`, while L1 `(0, 0, 0)` is resident in memory but NOT drawn),
        // conservative `2x2x2` `cover` dilates L1 by 1 L0 cell along sloped ground / walls.
        // Same-level-drawn culling keeps L1 `(-1, 0, 0)`'s `+X` boundary riser (`0` leaked rays),
        // whereas culling against the resident-but-undrawn L1 `(0, 0, 0)` brick leaks T-junction
        // rays straight through the surface (`> 50` leaked rays).
        let grid =
            cav_core::voxel::world::WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.25, supersample: 1 };
        // Stepped terrain + ridge crossing `x = 0` whose height varies every 1 L0 cell along `y`
        // so L1's `2x2x2` conservative cover stands 1 L0 cell (`0.25 m`) proud of odd-`y` L0 columns.
        let mut boxes = Vec::new();
        for step in 0..32i32 {
            let y0 = f64::from(step) * 0.5;
            let h = 2.0 + 0.25 * f64::from((step * 3) % 5);
            boxes.push(cav_core::voxel::shape::Cuboid {
                centre: cav_core::Vec3::new(0.0, y0 + 0.125, 0.5 * h),
                half: cav_core::Vec3::new(16.0, 0.125, 0.5 * h),
            });
            boxes.push(cav_core::voxel::shape::Cuboid {
                centre: cav_core::Vec3::new(0.0, y0 + 0.375, 0.5 * (h - 0.25)),
                half: cav_core::Vec3::new(16.0, 0.125, 0.5 * (h - 0.25)),
            });
        }
        let pieces: Vec<cav_core::voxel::world::Piece<'_>> =
            boxes.iter().map(|b| cav_core::voxel::world::Piece { solid: b, material: 0 }).collect();

        let l1_west =
            cav_core::voxel::world::brick_of_pieces(&pieces, &grid, 1, ChunkKey::new(-1, 0, 0)).unwrap();
        let l1_east_resident =
            cav_core::voxel::world::brick_of_pieces(&pieces, &grid, 1, ChunkKey::new(0, 0, 0)).unwrap();
        let l0_a = ChunkCells::of(
            &cav_core::voxel::world::voxelise_chunk(&pieces, &grid, ChunkKey::new(0, 0, 0)).unwrap().unwrap(),
        );
        let l0_b = ChunkCells::of(
            &cav_core::voxel::world::voxelise_chunk(&pieces, &grid, ChunkKey::new(0, 1, 0)).unwrap().unwrap(),
        );

        let build_triangles = |cull_against_undrawn_l1: bool| -> Vec<[cav_core::Vec3; 3]> {
            let mut tris = Vec::new();
            let mut push_mesh = |mesh: &Mesh, lo: cav_core::Vec3, cell_m: f64| {
                for idx in mesh.indices.as_chunks::<3>().0 {
                    let pos = |vi: u32| {
                        let c = mesh.vertices[vi as usize].cell;
                        lo + cav_core::Vec3::new(
                            f64::from(c[0]) * cell_m,
                            f64::from(c[1]) * cell_m,
                            f64::from(c[2]) * cell_m,
                        )
                    };
                    tris.push([pos(idx[0]), pos(idx[1]), pos(idx[2])]);
                }
            };
            let l1_nbs: [Option<&ChunkCells>; 6] = if cull_against_undrawn_l1 {
                [None, Some(&l1_east_resident.cells), None, None, None, None]
            } else {
                [None; 6]
            };
            let m_l1 = greedy_mesh_chunk(&l1_west.cells, l1_nbs, 0);
            push_mesh(&m_l1, grid.brick_box(1, ChunkKey::new(-1, 0, 0)).lo, 0.5);

            let m_l0_a = greedy_mesh_chunk(&l0_a, [None, None, None, Some(&l0_b), None, None], 0);
            let m_l0_b = greedy_mesh_chunk(&l0_b, [None, None, Some(&l0_a), None, None, None], 0);
            push_mesh(&m_l0_a, grid.chunk_box(ChunkKey::new(0, 0, 0)).lo, 0.25);
            push_mesh(&m_l0_b, grid.chunk_box(ChunkKey::new(0, 1, 0)).lo, 0.25);
            tris
        };

        // Front-facing (`Face::Back` culled!) Möller-Trumbore ray-triangle intersection.
        let hits_front_surface = |tris: &[[cav_core::Vec3; 3]], orig: cav_core::Vec3, dir: cav_core::Vec3| {
            tris.iter().any(|&[v0, v1, v2]| {
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let n = e1.cross(e2);
                // Front-facing under `FrontFace::Ccw` iff `dir . n < 0`.
                if dir.dot(n) >= -1e-12 {
                    return false;
                }
                let pvec = dir.cross(e2);
                let det = e1.dot(pvec);
                if det.abs() <= 1e-12 {
                    return false;
                }
                let inv_det = 1.0 / det;
                let tvec = orig - v0;
                let u = tvec.dot(pvec) * inv_det;
                if !(0.0..=1.0).contains(&u) {
                    return false;
                }
                let qvec = tvec.cross(e1);
                let v = dir.dot(qvec) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    return false;
                }
                e2.dot(qvec) * inv_det > 1e-6
            })
        };

        let sealed_tris = build_triangles(false);
        let leaky_tris = build_triangles(true);
        let mut sealed_leaks = 0usize;
        let mut control_leaks = 0usize;
        // Aim 400 grazing rays from `x = +4.0 m` westward across the `x = 0` LOD step into the
        // `0.25 m` risers (blocking bottom `-Z` escape at `z > 0.1` by aiming slightly downward so
        // any hole through the `+X` riser exits out the open `-X` / `-Z` void or only hits backfaces).
        // Note: L1 `(-1, 0, 0)` has its `-Z` bottom at `z = 0` facing `-Z` (back-facing from above!),
        // and its `-X` wall at `x = -16 m` facing `-X` (back-facing to a westward ray!!). So ANY ray
        // from `+X` above `z = 0` that slips into L1 `(-1, 0, 0)` through a missing `+X` riser sees
        // ONLY back-faces inside `(-1, 0, 0)` and leaks straight through to sky (`false`)!
        for iy in 0..64 {
            let y = 0.375 + 0.25 * f64::from(iy);
            for iz in 0..8 {
                let target = cav_core::Vec3::new(0.0, y, 1.80 + 0.15 * f64::from(iz));
                let eye = cav_core::Vec3::new(3.5, y + 0.03, target.z + 0.35);
                let dir = (target - eye).normalised();
                if hits_front_surface(&sealed_tris, eye, dir) {
                    if !hits_front_surface(&leaky_tris, eye, dir) {
                        control_leaks += 1;
                    }
                } else {
                    sealed_leaks += 1;
                }
            }
        }
        eprintln!(
            "WL-M2 LOD step rays (512 total): same-level-drawn leaks={sealed_leaks}, resident-undrawn control leaks={control_leaks}"
        );
        assert_eq!(sealed_leaks, 0, "watertight same-level-drawn culling leaked {sealed_leaks} rays!");
        assert!(
            control_leaks >= 50,
            "WL-M2 control (culling against resident undrawn L1 brick) leaked only {control_leaks} rays"
        );
    }

    #[test]
    fn wl_m3_coarse_greedy_quads_match_per_cell_reference_without_subblock_smear() {
        // WL-M3 (`docs/research/world-lod-and-town.md` §2.1, §6):
        // Greedy meshing coarse bricks (`L1..L3`) from `brick.cells` emits unit faces with `0.0%`
        // material mismatch vs the per-cell `ChunkCells` reference, whereas meshing `4x4x4` (`8^3`)
        // smeared sub-blocks (`brick.smeared_subblock_cells()`) corrupts `>= 15%` of unit faces at
        // L2 and L3.
        let grid =
            cav_core::voxel::world::WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.1, supersample: 1 };
        let ground = cav_core::voxel::shape::Cuboid {
            centre: cav_core::Vec3::new(0.0, 0.0, -3.2),
            half: cav_core::Vec3::new(20.0, 20.0, 3.2),
        };
        let road = cav_core::voxel::shape::Cuboid {
            centre: cav_core::Vec3::new(0.0, 0.0, -0.1),
            half: cav_core::Vec3::new(20.0, 3.6, 0.2),
        };
        let mut facades = Vec::new();
        for bx in [-14.0f64, 2.0] {
            facades.push((
                cav_core::voxel::shape::Cuboid {
                    centre: cav_core::Vec3::new(bx + 4.8, 9.0, 5.2),
                    half: cav_core::Vec3::new(4.8, 4.4, 5.2),
                },
                2u8,
            ));
            for z in [0.3f64, 3.1, 5.9, 8.7] {
                facades.push((
                    cav_core::voxel::shape::Cuboid {
                        centre: cav_core::Vec3::new(bx + 4.8, 9.0, z),
                        half: cav_core::Vec3::new(4.9, 4.5, 0.3),
                    },
                    3u8,
                ));
            }
            for wx in [bx + 1.6, bx + 4.8, bx + 8.0] {
                for wz in [1.7f64, 4.5, 7.3] {
                    facades.push((
                        cav_core::voxel::shape::Cuboid {
                            centre: cav_core::Vec3::new(wx, 9.0, wz),
                            half: cav_core::Vec3::new(0.9, 4.55, 0.7),
                        },
                        4u8,
                    ));
                }
            }
        }
        let mut pieces: Vec<cav_core::voxel::world::Piece<'_>> = facades
            .iter()
            .rev()
            .map(|(s, m)| cav_core::voxel::world::Piece { solid: s, material: *m })
            .collect();
        pieces.push(cav_core::voxel::world::Piece { solid: &road, material: 1 });
        pieces.push(cav_core::voxel::world::Piece { solid: &ground, material: 0 });

        let expand_unit_faces = |mesh: &Mesh| -> HashMap<(u8, [u16; 3]), u8> {
            let mut map = HashMap::default();
            for q in mesh.vertices.as_chunks::<4>().0 {
                let face = q[0].attributes[0];
                let mat = q[0].attributes[1];
                let axis = usize::from(face / 2);
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let plane = q[0].cell[axis];
                let a0 = q[0].cell[u];
                let b0 = q[0].cell[v];
                let w = q[2].cell[u] - a0;
                let h = q[2].cell[v] - b0;
                for db in 0..h {
                    for da in 0..w {
                        let mut c = [0u16; 3];
                        c[axis] = plane;
                        c[u] = a0 + da;
                        c[v] = b0 + db;
                        map.insert((face, c), mat);
                    }
                }
            }
            map
        };

        for level in [1u8, 2, 3] {
            let mut total_faces = 0usize;
            let mut smeared_wrong = 0usize;
            for ky in -2..=1 {
                for kx in -2..=1 {
                    let key = ChunkKey::new(kx, ky, 0);
                    let Some(brick) = cav_core::voxel::world::brick_of_pieces(&pieces, &grid, level, key)
                    else {
                        continue;
                    };
                    let exact_mesh = greedy_mesh_chunk(&brick.cells, [None; 6], 0);
                    let ref_mesh = greedy_mesh_by_cells(&brick.cells.materials(), [None; 6], 0);
                    assert_eq!(exact_mesh, ref_mesh);

                    let smeared_mesh = greedy_mesh_chunk(&brick.smeared_subblock_cells(), [None; 6], 0);
                    let want_faces = expand_unit_faces(&exact_mesh);
                    let got_smeared = expand_unit_faces(&smeared_mesh);
                    assert_eq!(want_faces.len(), got_smeared.len());
                    for (k, &want_m) in &want_faces {
                        total_faces += 1;
                        if got_smeared[k] != want_m {
                            smeared_wrong += 1;
                        }
                    }
                }
            }
            assert!(total_faces > 500, "L{level}: only {total_faces} unit faces");
            let ratio = smeared_wrong as f64 / total_faces as f64;
            eprintln!(
                "WL-M3 L{level} greedy quads: exact mismatch=0/{total_faces} (0.0%), 8^3 sub-block control smeared={smeared_wrong}/{total_faces} ({:.1}%)",
                ratio * 100.0
            );
            if level >= 2 {
                assert!(
                    ratio >= 0.15,
                    "WL-M3 control L{level}: expected >= 15% smeared unit faces, got {:.1}%",
                    ratio * 100.0
                );
            }
        }
    }

    /// Strips `//` line comments and nested `/* ... */` WGSL block comments, replacing comment
    /// bytes with spaces so identifier token boundaries are preserved, then counts exact `target`
    /// identifier tokens (`LT-8`).
    fn count_wgsl_ident_tokens(source: &str, target: &str) -> usize {
        let bytes = source.as_bytes();
        let mut clean = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        let mut block_depth = 0usize;
        while i < bytes.len() {
            if block_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_depth += 1;
                    clean.extend_from_slice(b"  ");
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_depth -= 1;
                    clean.extend_from_slice(b"  ");
                    i += 2;
                } else {
                    clean.push(if bytes[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                clean.extend_from_slice(b"  ");
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    clean.push(b' ');
                    i += 1;
                }
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth = 1;
                clean.extend_from_slice(b"  ");
                i += 2;
            } else {
                clean.push(bytes[i]);
                i += 1;
            }
        }
        assert_eq!(block_depth, 0, "unclosed /* block comment in WGSL source");
        let stripped = String::from_utf8(clean).expect("valid UTF-8 WGSL");
        stripped
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|&tok| tok == target)
            .count()
    }

    #[test]
    fn lt8_world_shaders_contain_zero_discard_tokens_and_planted_control_fails() {
        let combined = render_source();
        assert_eq!(
            count_wgsl_ident_tokens(&combined, "discard"),
            0,
            "LT-8: combined world render_source() must contain 0 discard tokens"
        );
        assert_eq!(
            count_wgsl_ident_tokens(&combined, "frag_depth"),
            0,
            "world render_source() must contain 0 frag_depth tokens"
        );

        let modules = [
            ("world_render.wgsl", include_str!("world_render.wgsl")),
            ("world_common.wgsl", include_str!("world_common.wgsl")),
            ("world_cull.wgsl", include_str!("world_cull.wgsl")),
            ("ao.wgsl", include_str!("ao.wgsl")),
            ("tone.wgsl", include_str!("tone.wgsl")),
            ("daylight.wgsl", include_str!("daylight.wgsl")),
            ("voxel_colour.wgsl", include_str!("voxel_colour.wgsl")),
            ("light_fetch.wgsl", crate::light_volume::fetch_source()),
            ("aerial.wgsl", crate::aerial::fetch_source()),
        ];
        for (name, src) in modules {
            assert_eq!(count_wgsl_ident_tokens(src, "discard"), 0, "LT-8: {name} contained a discard token");
        }

        // Verify `surface_morph_raw` uses 0 transcendental WGSL builtins (`GM-2`).
        let morph_fn = {
            let s = include_str!("world_render.wgsl");
            let start = s.find("fn surface_morph_raw").expect("surface_morph_raw present");
            let end = s[start..].find("fn surface_morph_factor").expect("surface_morph_factor follows");
            &s[start..start + end]
        };
        for banned in [
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "atan2",
            "exp",
            "exp2",
            "log",
            "log2",
            "pow",
            "smoothstep",
        ] {
            assert_eq!(
                count_wgsl_ident_tokens(morph_fn, banned),
                0,
                "GM-2: surface_morph_raw must not call non-portable transcendental `{banned}`"
            );
        }

        // Comments mentioning `discard` (including nested `/* ... */`) must NOT trigger false positives.
        let with_comments = format!(
            "{combined}\n// discard;\n/* outer /* nested discard; */ discard */\nlet no_discard_ident = 1u;\n"
        );
        assert_eq!(count_wgsl_ident_tokens(&with_comments, "discard"), 0);

        // Paired failing control (i): planting `discard;` inside `fs_surface` MUST fail (`count == 1 > 0`).
        let planted = combined.replacen(
            "fn fs_surface(in: SurfaceOut) -> @location(0) vec4<f32> {",
            "fn fs_surface(in: SurfaceOut) -> @location(0) vec4<f32> { if in.clip.x < -9999.0 { discard; }",
            1,
        );
        assert_ne!(planted, combined, "planted discard must modify fs_surface");
        assert_eq!(
            count_wgsl_ident_tokens(&planted, "discard"),
            1,
            "LT-8 control: planted discard inside fs_surface must be detected"
        );
    }

    #[test]
    fn wl_m2_l0_rate_capped_and_off_frame_neighbours_never_leave_unsealed_walls() {
        // GPU verification fixes `(a)` and `(b)`:
        // When `Face::Back` culls hollow chunk interiors, no drawn L0 chunk `P` may ever hold
        // `around[f] == true` unless neighbour `nb = P + AROUND[f]` is ALSO ready and drawn at L0
        // in that same frame:
        // (a) Rate-capped (`most = 2`) and off-frame wave-staged (`promotable_staged_keys`)
        //     arrival never culls `P`'s boundary wall against a waiting neighbour `Q`.
        // (b) When a formerly-ready neighbour `Q` leaves `near` (clipmap ring shift) while `most`
        //     is saturated by closer `missing` chunks, `is_unsealed_l0` appends `P` synchronously
        //     so `P` never draws with a missing outer wall.
        let grid = WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.25, supersample: 1 };
        let full_chunk = |key: ChunkKey| -> Arc<ChunkCells> {
            Arc::new(ChunkCells {
                key,
                leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
                palette: vec![0],
            })
        };
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[180, 180, 180]],
            ring: 16,
            levels: 1,
            world: 77,
            ..WorldFrame::default()
        };
        for x in -3..=3 {
            let k = ChunkKey::new(x, 0, 0);
            frame.chunks_mut().insert(k, full_chunk(k));
        }

        let assert_watertight_drawn_l0 =
            |meshes: &HashMap<ChunkKey, GpuMesh>, near_keys: &HashSet<ChunkKey>| -> usize {
                let drawn: HashSet<ChunkKey> =
                    near_keys.iter().copied().filter(|k| meshes.contains_key(k)).collect();
                let mut unbacked = 0usize;
                for &k in &drawn {
                    let around = meshes[&k].around;
                    for (f, d) in AROUND.iter().enumerate() {
                        if around[f] {
                            let nb = ChunkKey::new(
                                k.x + i64::from(d[0]),
                                k.y + i64::from(d[1]),
                                k.z + i64::from(d[2]),
                            );
                            if !drawn.contains(&nb) {
                                unbacked += 1;
                            }
                        }
                    }
                }
                unbacked
            };

        let make_gpu_mesh = |slot: u32, cells: &Arc<ChunkCells>, around: [bool; 6]| GpuMesh {
            slot,
            buffers: None,
            block: None,
            quads: 6,
            count: 36,
            vertex_count: 24,
            source: Arc::clone(cells),
            around,
            ao: false,
            sway_hash: 0,
            glow_mask: [0; 4],
            glow_quads: Vec::new(),
        };

        // Part (a1): Rate-capped (`most = 2`) arrival across `(0,0,0)..(3,0,0)`.
        let eye = cav_core::Vec3::new(0.1, 0.0, 4.0);
        let near_initial: Vec<(ChunkKey, &Arc<ChunkCells>)> = (0..=3)
            .map(|x| {
                let k = ChunkKey::new(x, 0, 0);
                (k, frame.chunks.get(&k).unwrap())
            })
            .collect();
        let near_initial_keys: HashSet<ChunkKey> = near_initial.iter().map(|(k, _)| *k).collect();
        let mut meshes: HashMap<ChunkKey, GpuMesh> = HashMap::default();
        let empty: HashMap<ChunkKey, (Arc<ChunkCells>, [bool; 6])> = HashMap::default();

        // Pre-fix control (a): meshing the first 2 chunks against `near_keys` leaves `(1,0,0)`
        // with `around[+X] == true` while `(2,0,0)` is still unmeshed!
        let mut control_meshes: HashMap<ChunkKey, GpuMesh> = HashMap::default();
        for (slot, x) in [0i64, 1].into_iter().enumerate() {
            let k = ChunkKey::new(x, 0, 0);
            let old_around = around_l0(&frame, &near_initial_keys, k, false, false);
            control_meshes.insert(k, make_gpu_mesh(slot as u32, frame.chunks.get(&k).unwrap(), old_around));
        }
        assert_eq!(
            assert_watertight_drawn_l0(&control_meshes, &near_initial_keys),
            1,
            "control (a): pre-fix near_keys culling must leave (1,0,0) unbacked towards waiting (2,0,0)"
        );

        // Fixed step 1 (`most = 2`): only `(0,0,0)` and `(1,0,0)` are in `batch_occluders`.
        for step in 0..3 {
            let ready_now = ready_l0_keys(&near_initial, &meshes, &empty);
            let mut todo =
                to_mesh_with(&meshes, &empty, &near_initial, &ready_now, &frame, eye, false, false, false);
            todo.truncate(todo.len().min(2));
            let mut batch_occ = ready_now.clone();
            batch_occ.extend(todo.iter().map(|t| t.2));
            for (i, (_, _, k, cells)) in todo.into_iter().enumerate() {
                let now = around_l0(&frame, &batch_occ, k, false, false);
                meshes.insert(k, make_gpu_mesh((step * 4 + i) as u32, cells, now));
            }
            assert_eq!(
                assert_watertight_drawn_l0(&meshes, &near_initial_keys),
                0,
                "step {step}: drawn L0 set had an unbacked culled face"
            );
        }
        // After step 2 (all 4 ready + internal face buried), `(1,0,0)` and `(2,0,0)` bury their shared wall.
        assert!(meshes[&ChunkKey::new(1, 0, 0)].around[1]);
        assert!(meshes[&ChunkKey::new(2, 0, 0)].around[0]);

        // Part (a2): Off-frame wave staging (`promotable_staged_keys`).
        let ready_empty: HashSet<ChunkKey> = HashSet::default();
        let mut staged: HashMap<ChunkKey, StagedChunk> = HashMap::default();
        let k_a = ChunkKey::new(0, 0, 0);
        let k_b = ChunkKey::new(1, 0, 0);
        // `A` finishes first with `then[+X] = true` (waiting on `B`).
        staged.insert(
            k_a,
            (
                Arc::clone(frame.chunks.get(&k_a).unwrap()),
                [false, true, false, false, false, false],
                ChunkMeshData::Mesh { mesh: Mesh::default(), sway_bytes: Vec::new() },
            ),
        );
        assert!(
            promotable_staged_keys(&staged, &ready_empty).is_empty(),
            "staged chunk A must wait while partner B is still in flight"
        );
        // Once `B` (`then[-X] = true`) finishes, both promote together atomically.
        staged.insert(
            k_b,
            (
                Arc::clone(frame.chunks.get(&k_b).unwrap()),
                [true, false, false, false, false, false],
                ChunkMeshData::Mesh { mesh: Mesh::default(), sway_bytes: Vec::new() },
            ),
        );
        assert_eq!(promotable_staged_keys(&staged, &ready_empty), vec![k_a, k_b]);

        // Part (b): Ring shift drops `(3,0,0)` from `near` while adding 3 closer `missing` chunks
        // `(-3,0,0)..(-1,0,0)` under `most = 2`. `(2,0,0)` has `old_around[+X] == true` and MUST
        // be synchronously sealed (`is_unsealed_l0`).
        let eye_shifted = cav_core::Vec3::new(-20.0, 0.0, 4.0);
        let near_shifted: Vec<(ChunkKey, &Arc<ChunkCells>)> = (-3..=2)
            .map(|x| {
                let k = ChunkKey::new(x, 0, 0);
                (k, frame.chunks.get(&k).unwrap())
            })
            .collect();
        let near_shifted_keys: HashSet<ChunkKey> = near_shifted.iter().map(|(k, _)| *k).collect();
        let ready_shifted = ready_l0_keys(&near_shifted, &meshes, &empty);
        assert!(is_unsealed_l0(
            &meshes,
            &empty,
            ChunkKey::new(2, 0, 0),
            frame.chunks.get(&ChunkKey::new(2, 0, 0)).unwrap(),
            &ready_shifted,
            false,
            false,
        ));

        // Pre-fix control (b): plain `todo.truncate(2)` meshes only `(-3,0,0)` and `(-2,0,0)`,
        // leaving `(2,0,0)` drawn with `around[+X] == true` against departed `(3,0,0)`!
        let todo_all = to_mesh_with(
            &meshes,
            &empty,
            &near_shifted,
            &ready_shifted,
            &frame,
            eye_shifted,
            false,
            false,
            false,
        );
        let mut control_b: HashMap<ChunkKey, GpuMesh> =
            meshes.iter().map(|(&k, m)| (k, make_gpu_mesh(m.slot, &m.source, m.around))).collect();
        for (_, _, k, cells) in todo_all.iter().take(2) {
            let now = around_l0(&frame, &near_shifted_keys, *k, false, false);
            control_b.insert(*k, make_gpu_mesh(99, cells, now));
        }
        assert_eq!(
            assert_watertight_drawn_l0(&control_b, &near_shifted_keys),
            2,
            "control (b): truncate(2) without unsealed extra leaves unbacked boundary faces"
        );

        // Fixed step (b): `kept` (`most = 2`) + `unsealed_extra` seals `(2,0,0)` on the same frame!
        let mut kept = Vec::new();
        let mut unsealed_extra = Vec::new();
        for item in todo_all {
            if kept.len() < 2 {
                kept.push(item);
            } else if is_unsealed_l0(&meshes, &empty, item.2, item.3, &ready_shifted, false, false) {
                unsealed_extra.push(item);
            }
        }
        kept.extend(unsealed_extra);
        let mut batch_occ = ready_shifted.clone();
        batch_occ.extend(kept.iter().map(|t| t.2));
        for (_, _, k, cells) in kept {
            let now = around_l0(&frame, &batch_occ, k, false, false);
            meshes.insert(k, make_gpu_mesh(100, cells, now));
        }
        assert_eq!(
            assert_watertight_drawn_l0(&meshes, &near_shifted_keys),
            0,
            "fixed (b): synchronous unsealed sealing must leave 0 unbacked boundary faces"
        );
    }

    /// The literal `pad_quad_tangent` multiplies the cell size by in `source` (the WGSL text).
    fn wgsl_tangent_pad(source: &str) -> f32 {
        let body = &source[source.find("fn pad_quad_tangent").expect("pad_quad_tangent is in the shader")..];
        let line =
            body.lines().find(|l| l.trim_start().starts_with("let pad =")).expect("a `let pad =` line");
        let literal =
            line.split('=').nth(1).and_then(|r| r.split('*').next()).expect("`pad = <literal> * ...`");
        literal.trim().parse().expect("the pad is a float literal")
    }

    /// The corners of a sliver `length` pixels long and `thickness` across, at `angle`, one corner at
    /// `at`: `[cx + 2 cy]` as `thin_face_offset` takes them.
    fn sliver(at: [f32; 2], angle: f32, length: f32, thickness: f32) -> [[f32; 2]; 4] {
        let (d, n) = ([angle.cos(), angle.sin()], [-angle.sin(), angle.cos()]);
        let corner = |cx: f32, cy: f32| {
            [
                at[0] + d[0] * length * cx + n[0] * thickness * cy,
                at[1] + d[1] * length * cx + n[1] * thickness * cy,
            ]
        };
        [corner(0.0, 0.0), corner(1.0, 0.0), corner(0.0, 1.0), corner(1.0, 1.0)]
    }

    /// Whether the pixel centre `p` is inside the convex quad `px` (corners `[cx + 2 cy]`).
    fn centre_inside(px: &[[f32; 2]; 4], p: [f32; 2]) -> bool {
        let ring = [px[0], px[1], px[3], px[2]];
        let signs: Vec<f32> = (0..4)
            .map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % 4]);
                (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            })
            .collect();
        signs.iter().all(|s| *s >= 0.0) || signs.iter().all(|s| *s <= 0.0)
    }

    /// The columns (for a quad lying nearer to the x axis than to the y axis) between its ends with
    /// no pixel centre inside it, after `offsets` are applied.
    fn uncovered_columns(px: [[f32; 2]; 4], widen: bool) -> usize {
        let mut moved = px;
        if widen {
            for (k, corner) in moved.iter_mut().enumerate() {
                let o = thin_face_offset(px, (k % 2) as u32, (k / 2) as u32);
                *corner = [corner[0] + o[0], corner[1] + o[1]];
            }
        }
        let (lo, hi) = (px[0][0].min(px[1][0]).ceil() as i32 + 2, px[0][0].max(px[1][0]).floor() as i32 - 2);
        (lo..hi)
            .filter(|x| !(-4..120).any(|y| centre_inside(&moved, [*x as f32 + 0.5, y as f32 + 0.5])))
            .count()
    }

    #[test]
    fn a_face_seen_nearly_edge_on_covers_a_pixel_centre_in_every_column() {
        // A sliver thinner than a pixel falls between the pixel centres in some columns (the holes
        // along a silhouette the owner's GPU found); widened to a pixel it never does. Control: the
        // same slivers unwidened miss columns, so the check could fail.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let (mut missed_without, mut missed_with) = (0, 0);
        for i in 0..300 {
            let thickness = [0.0, 0.05, 0.2, 0.5, 0.9][i % 5];
            let angle = (next() - 0.5) * 1.2; // within +-34 degrees of the x axis
            let at = [10.0 + next() * 3.0, 40.0 + next() * 20.0];
            let px = sliver(at, angle, 25.0 + next() * 20.0, thickness);
            missed_without += uncovered_columns(px, false);
            missed_with += uncovered_columns(px, true);
        }
        assert_eq!(missed_with, 0, "a widened sliver left columns without a pixel centre");
        assert!(
            missed_without > 100,
            "control: unwidened slivers must miss columns, missed {missed_without}"
        );
    }

    #[test]
    fn a_face_wide_enough_or_too_short_is_left_alone() {
        let wide = sliver([20.0, 20.0], 0.3, 30.0, 2.0);
        let short = sliver([20.0, 20.0], 0.3, 1.0, 0.2);
        for px in [wide, short] {
            for k in 0..4 {
                assert_eq!(thin_face_offset(px, (k % 2) as u32, (k / 2) as u32), [0.0, 0.0]);
            }
        }
        // Control: a thin long one does move.
        let thin = sliver([20.0, 20.0], 0.3, 30.0, 0.2);
        assert_ne!(thin_face_offset(thin, 0, 0), [0.0, 0.0]);
    }

    fn wgsl_const(source: &str, name: &str) -> f32 {
        let line = source
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: f32 =")))
            .unwrap_or_else(|| panic!("const {name} in the shader"));
        line.split('=')
            .nth(1)
            .and_then(|r| r.trim().trim_end_matches(';').parse().ok())
            .expect("a float literal")
    }

    #[test]
    fn lt8_world_pipelines_use_noop_stencil_and_retired_ready_stencil_fails() {
        let noop = WorldPipelines::world_noop_stencil();
        assert!(WorldPipelines::is_noop_stencil(&noop), "LT-8: world_noop_stencil must pass is_noop_stencil");

        // Source scan across every `.rs` file in `crates/cav-render/src` (`M3`):
        //   1. `0` calls to `set_stencil_reference(` outside comments,
        //   2. Every `stencil:` initializer inside `WorldPipelines::new` uses `stencil_state` (`world_noop_stencil`).
        fn strip_rs_comments(src: &str) -> String {
            src.lines()
                .map(|line| match line.find("//") {
                    Some(idx) => &line[..idx],
                    None => line,
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        let needle = ["set_stencil", "_reference("].concat();
        let count_stencil_ref_calls =
            |src: &str| -> usize { strip_rs_comments(src).matches(&needle).count() };
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut rs_files = 0usize;
        let mut stack = vec![src_dir];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read cav-render/src").flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "rs") {
                    rs_files += 1;
                    let text = std::fs::read_to_string(&p).expect("read .rs");
                    assert_eq!(
                        count_stencil_ref_calls(&text),
                        0,
                        "LT-8: {} retains a set_stencil_reference call",
                        p.display()
                    );
                }
            }
        }
        assert!(rs_files >= 5, "expected >= 5 cav-render source files, scanned {rs_files}");
        let world_src = strip_rs_comments(include_str!("world.rs"));
        assert!(
            world_src.contains("let stencil_state = Self::world_noop_stencil();")
                && world_src.contains("stencil: stencil_state.clone(),"),
            "WorldPipelines::new must bind Self::world_noop_stencil() on every world render pipeline"
        );
        // Paired source-scan control (`M3`): a planted stencil-reference call is caught.
        let planted = format!("fn draw() {{ pass.{needle}1); }}\n");
        assert_eq!(
            count_stencil_ref_calls(&planted),
            1,
            "control: planted set_stencil_reference must be caught"
        );

        // Control (ii-a): retired `READY_STENCIL` writer (`StencilOperation::Replace`, `write_mask = 0xff`).
        let retired_marks = {
            let f = wgpu::StencilFaceState {
                compare: wgpu::CompareFunction::Always,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: wgpu::StencilOperation::Replace,
            };
            wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0xff }
        };
        assert!(
            !WorldPipelines::is_noop_stencil(&retired_marks),
            "LT-8 control: retired READY_STENCIL Replace state must fail is_noop_stencil"
        );

        // Control (ii-b): retired `depth_near` sky mask (`CompareFunction::Equal`, `read_mask = 0xff`).
        let retired_unwritten = {
            let f = wgpu::StencilFaceState {
                compare: wgpu::CompareFunction::Equal,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: wgpu::StencilOperation::Keep,
            };
            wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0 }
        };
        assert!(
            !WorldPipelines::is_noop_stencil(&retired_unwritten),
            "LT-8 control: retired stencil Equal mask must fail is_noop_stencil"
        );
    }

    #[test]
    fn lt6_surface_neighbour_masks_pin_coarser_and_finer_27_neighbours_and_preserve_knobs_across_reset() {
        use cav_core::voxel::coarse::mesh::neighbour_27_bit;
        let k = ChunkKey::new;
        let drawn: HashSet<(u8, ChunkKey)> =
            [(1, k(0, 0, 0)), (2, k(-1, 0, 0)), (0, k(2, 0, 0))].into_iter().collect();
        let has_finer = build_has_finer_set(&drawn);
        let (c27, f27, cf, ff) = surface_neighbour_masks(&drawn, &has_finer, 1, k(0, 0, 0), 1);
        let std_drawn: std::collections::HashSet<(u8, ChunkKey)> = drawn.iter().copied().collect();
        let std_finer = cav_sim::world::coarse::build_has_finer_set(&std_drawn);
        assert_eq!(
            (c27, f27, cf, ff),
            cav_sim::world::coarse::surface_neighbour_masks(&std_drawn, &std_finer, 1, k(0, 0, 0)),
            "KeyHasher surface_neighbour_masks must match cav_sim::world::coarse::surface_neighbour_masks identically"
        );
        assert_ne!(c27 & neighbour_27_bit([-1, 0, 0]), 0, "coarser -X neighbour must set coarser_27");
        assert_ne!(
            f27 & neighbour_27_bit([1, 0, 0]),
            0,
            "L1 facing cubic L0 must set finer_27 so L0|L1 + L1|L2 staircase corners stay pinned and bridged"
        );
        assert_eq!(cf, 1 << 0, "coarse_face must mark -X (bit 0)");
        assert_eq!(ff, 1 << 1, "finer_face at L1 must mark +X L0 step (bit 1)");

        // Control: at L2 facing smooth L1 (`nl == 1`), `finer_27` marks `+X` while `finer_face` (L1->L0 skirts) stays 0.
        let drawn_l2: HashSet<(u8, ChunkKey)> = [(2, k(0, 0, 0)), (1, k(2, 0, 0))].into_iter().collect();
        let has_finer_l2 = build_has_finer_set(&drawn_l2);
        let (_, f27_l2, _, ff_l2) = surface_neighbour_masks(&drawn_l2, &has_finer_l2, 2, k(0, 0, 0), 1);
        assert_ne!(f27_l2 & neighbour_27_bit([1, 0, 0]), 0);
        assert_eq!(ff_l2, 0, "L2 facing smooth L1 must not activate L1->L0 finer_skirts");

        // Verify `reset_for_world` preserves all TASK-S25-59 test controls.
        let mut gpu = WorldGpu {
            force_face_morph_zero: true,
            disable_coarse_stitches: true,
            disable_finer_skirts: true,
            disable_geomorph: true,
            fixed_morph: Some(0.5),
            morph_scale_override: Some(1234.0),
            plant_temporal_morph_jitter: true,
            ..WorldGpu::default()
        };
        gpu.reset_for_world(99);
        assert!(gpu.force_face_morph_zero);
        assert!(gpu.disable_coarse_stitches);
        assert!(gpu.disable_finer_skirts);
        assert!(gpu.disable_geomorph);
        assert_eq!(gpu.fixed_morph, Some(0.5));
        assert_eq!(gpu.morph_scale_override, Some(1234.0));
        assert!(gpu.plant_temporal_morph_jitter);
    }

    /// A measurement, not a guard: the two bricks of the dive's frame 151 (level 3 `(3, 3, -1)` and
    /// level 2 `(6, 7, -1)` of `town`), meshed as the renderer does; how much of the level-3 brick's
    /// surface in octant 6 (where the level-2 brick lies) has a level-2 face within it, at which
    /// block size (in level-3 cells).
    #[test]
    #[ignore = "a measurement of frame 151's two bricks; run by hand"]
    fn measure_frame_151_two_bricks() {
        let spec = cav_sim::dev::town();
        let world = cav_sim::world::World::new(spec.world.as_ref().expect("town world"));
        let quads_of = |level: u8, key: ChunkKey| -> Vec<([u32; 3], [u32; 3], usize)> {
            let brick = world.brick(level, key).expect("a brick");
            let mut mesh = Mesh::default();
            greedy_mesh_chunk_into(
                &brick.effective_cells(),
                [None, None, None, None, None, None],
                0,
                &mut mesh,
            );
            let (quads, _) = mesh.vertices.as_chunks::<4>();
            quads
                .iter()
                .map(|v| {
                    let face = usize::from(v[0].attributes[0]);
                    let axis = face / 2;
                    let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                    let mut lo = [0u32; 3];
                    let mut hi = [0u32; 3];
                    lo[axis] = u32::from(v[0].cell[axis]);
                    hi[axis] = lo[axis];
                    lo[u] = u32::from(v[0].cell[u]);
                    hi[u] = u32::from(v[2].cell[u]);
                    lo[w] = u32::from(v[0].cell[w]);
                    hi[w] = u32::from(v[2].cell[w]);
                    (lo, hi, face)
                })
                .collect()
        };
        let coarse = quads_of(3, ChunkKey::new(3, 3, -1));
        let fine = quads_of(2, ChunkKey::new(6, 7, -1));
        println!("MEASURE L3 quads {} L2 quads {}", coarse.len(), fine.len());
        for (lo, hi, face) in &coarse {
            println!("MEASURE L3 quad face {face} lo {lo:?} hi {hi:?}");
        }
        type Plane = (u32, [u32; 3], [u32; 3]);
        let mut fine_planes: std::collections::BTreeMap<(usize, u32), Plane> = Default::default();
        for (lo, hi, face) in &fine {
            let e = fine_planes.entry((*face, lo[face / 2])).or_insert((0, [99; 3], [0; 3]));
            e.0 += 1;
            for i in 0..3 {
                e.1[i] = e.1[i].min(lo[i]);
                e.2[i] = e.2[i].max(hi[i]);
            }
        }
        for ((face, plane), (n, lo, hi)) in &fine_planes {
            println!("MEASURE L2 face {face} plane {plane}: {n} quads, lo {lo:?} hi {hi:?}");
        }
        // Level-2 cell c lies in level-3 cell (c / 2 + offset): octant 6 is x 0, y 16, z 16.
        let off = [0u32, 16, 16];
        for block in [16u32, 8, 4, 2, 1] {
            let mut keys = std::collections::HashSet::new();
            for (lo, hi, _) in &fine {
                let a: [u32; 3] = std::array::from_fn(|i| (lo[i] / 2 + off[i]) / block);
                let b: [u32; 3] = std::array::from_fn(|i| (hi[i].div_ceil(2) + off[i]) / block);
                for x in a[0]..=b[0] {
                    for y in a[1]..=b[1] {
                        for z in a[2]..=b[2] {
                            keys.insert([x, y, z]);
                        }
                    }
                }
            }
            let (mut inside, mut covered) = (0u32, 0u32);
            for (lo, hi, _) in &coarse {
                let mid: [u32; 3] = std::array::from_fn(|i| (lo[i] + hi[i]) / 2);
                if mid[0] < 16 && mid[1] >= 16 && mid[2] >= 16 {
                    inside += 1;
                    if keys.contains(&std::array::from_fn(|i| mid[i] / block)) {
                        covered += 1;
                    }
                }
            }
            println!(
                "MEASURE block {block}: L3 quads in octant 6: {inside}, with an L2 face in their block: {covered}"
            );
        }
    }

    /// A measurement, not a guard: the surface error of a coarse brick against the level under it,
    /// on the real `town` and `terrain` bricks, as a swap would show it (the coordinator's design
    /// question on PR 370: a once-only swap at the one-pixel error bound, the coarse brick whole).
    /// For each pair of levels and each way of making a coarse brick, the columns of the coarse
    /// brick against the columns of its eight children: how far its top stands above theirs, in
    /// coarse cells (the overhang: a column whose children hold nothing), then at the swap today
    /// (11.4 finer bricks out, a coarse cell 9.4 px at 1080 rows and 35 degrees) the pixels, and how
    /// far out the swap would have to be for one pixel, as finer bricks (the ring is capped at 16).
    #[test]
    #[ignore = "a measurement of the swap error on town and terrain; run by hand"]
    fn measure_the_swap_error_of_coarse_bricks() {
        use cav_sim::world::coarse::CoarseMode;
        const FOCAL: f64 = 1713.0;
        for scene in ["town", "stress-1e10"] {
            let spec = cav_sim::load(scene).expect("a dev scene");
            for mode in [CoarseMode::AnyCover, CoarseMode::Fraction] {
                let world =
                    cav_sim::world::World::new(spec.world.as_ref().expect("a world")).with_coarse_mode(mode);
                let grid = world.grid;
                let extent = world.extent().expect("an extent");
                for fine in 0..4u8 {
                    let coarse = fine + 1;
                    // Top of each column (global column at its level -> top in that level's cells).
                    let tops = |level: u8| -> StdHashMap<(i64, i64), f64> {
                        let (lo, hi) = grid.bricks_of(level, &extent);
                        // A window of 24 coarse bricks (4 on stress-1e10) about the origin (`stress-1e10` is huge).
                        let reach = if scene == "town" { 24i64 } else { 4 } << (coarse - level);
                        let (lo, hi) = (
                            ChunkKey::new(lo.x.max(-reach), lo.y.max(-reach), lo.z.max(-reach)),
                            ChunkKey::new(hi.x.min(reach), hi.y.min(reach), hi.z.min(reach)),
                        );
                        let mut map: StdHashMap<(i64, i64), f64> = StdHashMap::default();
                        for kz in lo.z..=hi.z {
                            for ky in lo.y..=hi.y {
                                for kx in lo.x..=hi.x {
                                    let key = ChunkKey::new(kx, ky, kz);
                                    let Some(brick) = world.brick(level, key) else { continue };
                                    for cy in 0..32u32 {
                                        for cx in 0..32u32 {
                                            if let Some(cz) =
                                                (0..32u32).rev().find(|&cz| brick.get([cx, cy, cz]))
                                            {
                                                let top = (kz * 32 + i64::from(cz) + 1) as f64;
                                                let at = (kx * 32 + i64::from(cx), ky * 32 + i64::from(cy));
                                                let e = map.entry(at).or_insert(f64::MIN);
                                                *e = e.max(top);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        map
                    };
                    let (fine_tops, coarse_tops) = (tops(fine), tops(coarse));
                    let (mut n, mut sum, mut worst, mut over, mut above) =
                        (0usize, 0.0f64, 0.0f64, 0usize, 0usize);
                    let mut devs: Vec<f64> = Vec::new();
                    for (&(gx, gy), &top) in &coarse_tops {
                        let children = [(0, 0), (1, 0), (0, 1), (1, 1)]
                            .iter()
                            .filter_map(|(dx, dy)| fine_tops.get(&(2 * gx + dx, 2 * gy + dy)))
                            .fold(None, |m: Option<f64>, t| Some(m.map_or(*t, |m| m.max(*t))));
                        n += 1;
                        match children {
                            None => over += 1,
                            Some(t) => {
                                let dev = (top - t / 2.0).abs();
                                sum += dev;
                                devs.push(dev);
                                worst = worst.max(dev);
                                above += usize::from(dev > 0.5);
                            }
                        }
                    }
                    devs.sort_by(f64::total_cmp);
                    let p99 = devs.get(devs.len() * 99 / 100).copied().unwrap_or(0.0);
                    let cell = grid.brick_side(coarse) / 32.0;
                    let at_swap = 1713.0 / (11.4 * 32.0 * grid.brick_side(fine) / 32.0 / cell);
                    // One pixel: the distance at which `worst` cells (+ 1 cell where a column overhangs) is a pixel.
                    let metres = p99.max(if over > 0 { 1.0 } else { 0.0 }) * cell;
                    let d1 = metres * FOCAL;
                    println!(
                        "SWAP {scene} {mode:?} L{fine}->L{coarse}: {n} columns, mean dev {:.2} cells, 99th percentile {p99:.2} ({:.2} px at today's swap), worst {worst:.2}, >0.5 cell {above}, overhang {over} ({:.1} %); one pixel at the 99th percentile needs {d1:.0} m = {:.0} finer bricks out (ring cap 16)",
                        sum / (n - over).max(1) as f64,
                        p99 * at_swap,
                        100.0 * over as f64 / n as f64,
                        d1 / grid.brick_side(fine)
                    );
                }
            }
        }
    }

    /// `FrameDump::covering` and its text round trip: an orthographic Reversed-Z camera looking
    /// down +z (clip = (x, y, 1 - z/100, 1)), pixel (5, 4) of a 10 by 10 picture looks along
    /// (x, y) = (0.1, 0.1): the box over that point is hit at its entry depth, the box beside it
    /// is not (control), a box behind the first is hit after it, and the text survives.
    #[test]
    fn a_frame_dump_finds_the_boxes_on_a_pixels_ray() {
        let item = |x: f32, z: f32| DumpItem {
            kind: 'B',
            level: 2,
            key: ChunkKey::new(-1, 2, 3),
            lo: [x, 0.0, z],
            side: 1.0,
            selected: true,
            in_order: true,
            mode: "BandReadyOnly".to_string(),
            quads: Some(12),
            octants: 0b1010_0101,
        };
        let dump = FrameDump {
            view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -0.01, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
            items: vec![item(0.0, 20.0), item(0.0, 10.0), item(5.0, 10.0)],
        };
        let hits = dump.covering([10, 10], 5, 4, 0.0);
        assert_eq!(hits.len(), 2, "the box beside the ray was hit, or one over it missed: {hits:?}");
        assert!((hits[0].0 - 0.10).abs() < 1e-3, "entry of the nearer box: {}", hits[0].0);
        assert!(hits[0].0 < hits[1].0, "not nearest first");
        assert_eq!(hits[0].1.lo, [0.0, 0.0, 10.0]);
        assert!(dump.covering([10, 10], 9, 9, 0.0).is_empty(), "a pixel far from every box hit one");
        let back = FrameDump::from_text(&dump.to_text()).expect("the text parses");
        assert_eq!(back, dump, "the text lost something");
    }

    #[test]
    fn the_shader_s_thin_face_literals_are_the_constants_the_tests_use() {
        let source = render_source();
        assert_eq!(wgsl_const(&source, "THIN_TARGET").to_bits(), THIN_TARGET.to_bits());
        assert_eq!(wgsl_const(&source, "THIN_LONG_MIN").to_bits(), THIN_LONG_MIN.to_bits());
        assert_eq!(wgsl_const(&source, "THIN_PUSH").to_bits(), THIN_PUSH.to_bits());
        let planted = source.replace("const THIN_TARGET: f32 = 1.05;", "const THIN_TARGET: f32 = 0.5;");
        assert_ne!(wgsl_const(&planted, "THIN_TARGET").to_bits(), THIN_TARGET.to_bits());
    }

    #[test]
    fn wl_m2_the_shader_s_tangent_pad_is_the_constant_the_tests_use() {
        // The Rust twin in the T-junction test runs on `TANGENT_PAD`; the shader's own literal must
        // be that number, or the twin proves nothing about the GPU. Control: a shader whose pad is
        // `0` (the planted fault the GPU test catches by holes) reads as a different number.
        let source = render_source();
        assert_eq!(wgsl_tangent_pad(&source).to_bits(), TANGENT_PAD.to_bits());
        let planted = source.replace("let pad = 8.0e-3 * slot.lo_cell.w;", "let pad = 0.0 * slot.lo_cell.w;");
        assert_ne!(planted, source, "the planted fault must change the shader text");
        assert_ne!(wgsl_tangent_pad(&planted).to_bits(), TANGENT_PAD.to_bits());
    }

    #[test]
    fn wl_m2_tangential_pad_seals_16_8_subpixel_t_junctions_across_lod_step() {
        // GPU verification fix `(c)`:
        // Across a T-junction edge where a coarse `L1` quad spans `2` `L0` cells (`A` to `B`) and
        // two `L0` quads split that edge at midpoint `M`, hardware `16.8` (`1/256` px) fixed-point
        // vertex snapping rounds `A`, `B`, and `M` independently by up to `0.5 / 256` px. With
        // `Face::Back` culling, any subpixel sample inside `triangle(A_hat, M_hat, B_hat)` pierces
        // straight through the hollow mesh to sky (`depth == 0`).
        // Verify on an exact `f32` `view_proj` + `16.8` fixed-point rasteriser (including `eye`
        // coplanar with the `x = 0.0` seam plane and at the `416`-cell clipmap ring distance):
        // 1. `vs_chunk` (`attributes[2]` corner bits) and `vs_quad` produce bit-for-bit identical
        //    padded `f32` clip coordinates across all 6 faces.
        // 2. With `pad = 8.0e-3 * cell`, `0` subpixel samples leak across the T-junction seam.
        // 3. Control (`pad = 0.0`): `16.8` fixed-point snapping leaks `> 0` subpixel samples!
        let grid = WorldGrid { origin: cav_core::Vec3::ZERO, pitch: 0.05, supersample: 1 };
        let mut one_voxel = ChunkCells::empty(ChunkKey::new(0, 0, 0));
        let single_mesh = {
            one_voxel.leaves.push(cav_core::voxel::Leaf { key: 0, level: 0, count: 1, material: 0 });
            one_voxel.palette.push(0);
            greedy_mesh_chunk(&one_voxel, [None; 6], 0)
        };
        assert_eq!(single_mesh.vertices.len(), 24);

        // Check 1: bit-exact `vs_chunk` == `vs_quad` padded vertex positions on all 6 faces.
        let slot =
            GpuSlot { lo_cell: [-1.6, -1.6, 0.0, 0.05], hi_pad: [0.0, 0.0, 1.6, 0.0], info: [0, 1, 1, 0] };
        let mut chunk_verts = single_mesh.vertices.clone();
        for quad in chunk_verts.as_chunks_mut::<4>().0 {
            // The production function, not a copy: breaking it breaks this test (`make_buffers`
            // calls the same one).
            set_corner_bits(quad);
        }
        let packed = pack_quads(&single_mesh);
        let pad_pos = |cell: [u32; 3], axis: usize, c_uv: [u32; 2], pad_scale: f32| -> [f32; 3] {
            let mut p: [f32; 3] = std::array::from_fn(|i| {
                if cell[i] >= 32 {
                    slot.hi_pad[i]
                } else {
                    slot.lo_cell[i] + (cell[i] as f32) * slot.lo_cell[3]
                }
            });
            let pad = pad_scale * slot.lo_cell[3];
            let du = if c_uv[0] != 0 { pad } else { -pad };
            let dv = if c_uv[1] != 0 { pad } else { -pad };
            p[(axis + 1) % 3] += du;
            p[(axis + 2) % 3] += dv;
            p
        };
        let corners_6 = [[0u32, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]];
        let idx_map = [0usize, 1, 2, 0, 2, 3];
        let mut zeroed_bits_differ = 0usize;
        for (qi, &[w0, _]) in packed.iter().enumerate() {
            let plane = w0 & 63;
            let a = (w0 >> 6) & 31;
            let b = (w0 >> 11) & 31;
            let width = ((w0 >> 16) & 31) + 1;
            let height = ((w0 >> 21) & 31) + 1;
            let face = (w0 >> 26) & 7;
            let axis = (face / 2) as usize;
            let flip = (face & 1) == 0;
            for k in 0..6 {
                let raw = corners_6[k];
                let c = if flip { [raw[1], raw[0]] } else { raw };
                let mut q_cell = [0u32; 3];
                q_cell[axis] = plane;
                q_cell[(axis + 1) % 3] = a + c[0] * width;
                q_cell[(axis + 2) % 3] = b + c[1] * height;
                let from_quad = pad_pos(q_cell, axis, c, TANGENT_PAD);

                let cv = chunk_verts[qi * 4 + idx_map[k]];
                let c_chunk = [u32::from(cv.attributes[2] & 1), u32::from((cv.attributes[2] >> 1) & 1)];
                let from_chunk = pad_pos(
                    [u32::from(cv.cell[0]), u32::from(cv.cell[1]), u32::from(cv.cell[2])],
                    axis,
                    c_chunk,
                    TANGENT_PAD,
                );
                assert_eq!(
                    from_quad.map(f32::to_bits),
                    from_chunk.map(f32::to_bits),
                    "face {face} corner {k}: vs_quad != vs_chunk"
                );
                // Control: corner bits all zero (a broken `set_corner_bits`) would put this corner
                // somewhere else, so the equality above can fail.
                let zeroed = pad_pos(
                    [u32::from(cv.cell[0]), u32::from(cv.cell[1]), u32::from(cv.cell[2])],
                    axis,
                    [0, 0],
                    TANGENT_PAD,
                );
                zeroed_bits_differ += usize::from(zeroed.map(f32::to_bits) != from_quad.map(f32::to_bits));
            }
        }
        assert!(zeroed_bits_differ > 0, "the corner bits must matter: zeroing them moved no corner");

        // Check 2 & Control: `16.8` fixed-point T-junction rasteriser across `L1` (`x in [-3.2, 0]`,
        // `0.10 m` cell, single quad `y in [0.0, 1.6]`) meeting 32 split `L0` `0.05 m` quads on
        // `x in [0, 1.6]` (`y in [k*0.05, (k+1)*0.05]`), tested both with `eye.x == 0.0` (coplanar
        // with the `x = 0.0` seam!) and at the `416`-cell (`20.8 m`) clipmap seam distance!
        let count_16_8_seam_cracks = |pad_scale: f32| -> usize {
            let [w_px, h_px] = [480.0f32, 270.0f32];
            let mut leaked = 0usize;
            for step in 0..24u32 {
                let mut v = ViewSpec::framing(
                    &cav_sim::SceneSpec::room(),
                    cav_sim::NamedView::Top,
                    cav_sim::Projection::Perspective,
                    cav_sim::DrawStyle::Shaded,
                );
                // Half the views keep `eye.x == 0.0` (coplanar with `x = 0.0` seam!); half sweep
                // the `20.8 m` (`416`-cell) `stress-1e10-low` seam distance at `30°` pitch.
                if step < 12 {
                    v.target = [0.0, 0.8 + 0.013 * (step as f64), 0.0];
                    v.yaw = 270.0;
                    v.pitch = 28.0 + 0.37 * (step as f64);
                    v.distance = 6.5 + 1.1 * (step as f64);
                } else {
                    let s = (step - 12) as f64;
                    v.target = [0.003 * s, 0.8 + 0.017 * s, 0.0];
                    v.yaw = 195.0 + 3.1 * s;
                    v.pitch = 30.0;
                    v.distance = 20.8 + 0.09 * s;
                }
                let cam = Camera::new(&v, f64::from(w_px) / f64::from(h_px));
                let vp = cam.view_proj.to_f32();
                let org = cam.origin;

                // Snap vertices to hardware `16.8` (`1/256` px), then scale by 16 (`1/4096` px
                // exact integer grid) so MSAA / sub-`16.8` sample points inside T-junction slivers
                // are tested without floating-point ambiguity.
                let project_16_8 = |world: [f64; 3], cell_f32: f32, du_sign: f32, dv_sign: f32| -> [i64; 2] {
                    let pad = pad_scale * cell_f32;
                    let p = [
                        (world[0] - org.x) as f32 + du_sign * pad,
                        (world[1] - org.y) as f32 + dv_sign * pad,
                        (world[2] - org.z) as f32,
                    ];
                    let cx = vp[0][0] * p[0] + vp[1][0] * p[1] + vp[2][0] * p[2] + vp[3][0];
                    let cy = vp[0][1] * p[0] + vp[1][1] * p[1] + vp[2][1] * p[2] + vp[3][1];
                    let cw = vp[0][3] * p[0] + vp[1][3] * p[1] + vp[2][3] * p[2] + vp[3][3];
                    let sx = (cx / cw * 0.5 + 0.5) * w_px;
                    let sy = (cy / cw * 0.5 + 0.5) * h_px;
                    [((sx * 256.0).round() as i64) * 16, ((sy * 256.0).round() as i64) * 16]
                };
                // Top-left-aware inclusive CCW edge test (`+x` right, `+y` up, matching `FrontFace::Ccw`).
                let inside_tri = |a: [i64; 2], b: [i64; 2], c: [i64; 2], p: [i64; 2]| -> bool {
                    let edge = |u: [i64; 2], w: [i64; 2], q: [i64; 2]| -> bool {
                        let e = (w[0] - u[0]) * (q[1] - u[1]) - (w[1] - u[1]) * (q[0] - u[0]);
                        let top_left = (w[1] == u[1] && w[0] < u[0]) || (w[1] < u[1]);
                        e > 0 || (e == 0 && top_left)
                    };
                    let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    area > 0 && edge(a, b, p) && edge(b, c, p) && edge(c, a, p)
                };

                // Coarse L1 `+Z` quad (`x in [-3.2, 0.0], y in [0.0, 1.6], z = 0.0`, `cell = 0.10`).
                let c_l1 = (grid.brick_side(1) as f32) / 32.0;
                let l1_q = [
                    project_16_8([-3.2, 0.0, 0.0], c_l1, -1.0, -1.0),
                    project_16_8([0.0, 0.0, 0.0], c_l1, 1.0, -1.0),
                    project_16_8([0.0, 1.6, 0.0], c_l1, 1.0, 1.0),
                    project_16_8([-3.2, 1.6, 0.0], c_l1, -1.0, 1.0),
                ];

                // Interior T-junctions `k in 1..30` (`y1 in [0.10..1.50]`) along `x = 0.0`.
                let c_l0 = (grid.chunk_side() as f32) / 32.0;
                for k in 1..30u32 {
                    let y0 = f64::from(k) * 0.05;
                    let y1 = f64::from(k + 1) * 0.05;
                    let y2 = f64::from(k + 2) * 0.05;
                    let q0 = [
                        project_16_8([0.0, y0, 0.0], c_l0, -1.0, -1.0),
                        project_16_8([1.6, y0, 0.0], c_l0, 1.0, -1.0),
                        project_16_8([1.6, y1, 0.0], c_l0, 1.0, 1.0),
                        project_16_8([0.0, y1, 0.0], c_l0, -1.0, 1.0),
                    ];
                    let q1 = [
                        project_16_8([0.0, y1, 0.0], c_l0, -1.0, -1.0),
                        project_16_8([1.6, y1, 0.0], c_l0, 1.0, -1.0),
                        project_16_8([1.6, y2, 0.0], c_l0, 1.0, 1.0),
                        project_16_8([0.0, y2, 0.0], c_l0, -1.0, 1.0),
                    ];
                    // Probe a `±0.5` `16.8`-subpixel neighbourhood (`-8..=8` in `1/4096` px) around `(0, y1, 0)`.
                    let mid = project_16_8([0.0, y1, 0.0], 0.0, 0.0, 0.0);
                    for dy in [-6i64, -2, 0, 2, 6] {
                        for dx in [-6i64, -2, 0, 2, 6] {
                            let sample = [mid[0] + dx, mid[1] + dy];
                            let covered = inside_tri(l1_q[0], l1_q[1], l1_q[2], sample)
                                || inside_tri(l1_q[0], l1_q[2], l1_q[3], sample)
                                || inside_tri(q0[0], q0[1], q0[2], sample)
                                || inside_tri(q0[0], q0[2], q0[3], sample)
                                || inside_tri(q1[0], q1[1], q1[2], sample)
                                || inside_tri(q1[0], q1[2], q1[3], sample);
                            if !covered {
                                leaked += 1;
                            }
                        }
                    }
                }
            }
            leaked
        };

        let padded_leaks = count_16_8_seam_cracks(TANGENT_PAD);
        let unpadded_leaks = count_16_8_seam_cracks(0.0);
        eprintln!(
            "WL-M2 16.8 subpixel T-junction probes: padded (8e-3*cell) leaks={padded_leaks}, unpadded control leaks={unpadded_leaks}"
        );
        assert_eq!(padded_leaks, 0, "8e-3 * cell tangential pad left {padded_leaks} subpixel seam cracks");
        assert!(
            unpadded_leaks > 0,
            "control: unpadded 16.8 fixed-point T-junction rasterisation must exhibit subpixel cracks"
        );
    }

    #[test]
    fn gm1_coarse_cull_margin_keeps_morphed_boundary_vertices_and_leaves_l0_identical() {
        // GM-1 / M1 (`world_cull.wgsl`): a coarse boundary vertex can sit `0.5 * cell` outside the brick box
        // and morph up to `sqrt(12) ≈ 3.464 * cell` (`MAX_PARENT_DIST_SQ = 12`) to its parent vertex
        // (`0.5 + 3.464 = 3.964 * cell`), so `level >= 1` slots expand by `4.0 * cell` on each side while
        // `level == 0` chunks keep `margin == 0.0` bit-identically.
        let cull_wgsl = include_str!("world_cull.wgsl");
        assert!(
            cull_wgsl.contains("select(0.0, 4.0 * slot.lo_cell.w, slot.info.x > 0u)"),
            "world_cull.wgsl must expand level >= 1 boxes by 4.0 * cell and keep level == 0 at 0.0"
        );
        // Frustum plane `x >= 0`: a brick at `x in [-35.6, -3.6]` (`side = 32, cell = 1`, `3.6 * cell`
        // outside `x >= 0`) has a morphed boundary vertex reaching `x = -3.6 + 0.5 + 3.4 = +0.3 >= 0`.
        // `4.0 * cell` keeps it visible, while both `0.0` (`L0`) and the insufficient `2.0 * cell`
        // margin (failing control) cull it early!
        let planes = [
            [1.0f32, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 1000.0],
            [0.0, 1.0, 0.0, 1000.0],
            [0.0, -1.0, 0.0, 1000.0],
            [0.0, 0.0, 1.0, 1000.0],
            [0.0, 0.0, -1.0, 1000.0],
        ];
        let lo = [-35.6f32, -16.0, -16.0];
        let side = 32.0f32;
        let cell = side / 32.0;
        let coarse_margin = 4.0 * cell;
        assert!(
            visible(
                &planes,
                [lo[0] - coarse_margin, lo[1] - coarse_margin, lo[2] - coarse_margin],
                side + 2.0 * coarse_margin,
            ),
            "coarse brick within 3.964 * cell of the frustum must stay visible under 4.0 * cell margin"
        );
        let tight_margin = 2.0 * cell;
        assert!(
            !visible(
                &planes,
                [lo[0] - tight_margin, lo[1] - tight_margin, lo[2] - tight_margin],
                side + 2.0 * tight_margin,
            ),
            "control (M1): 2.0 * cell margin prematurely culls a 3.6-cell morphed boundary vertex"
        );
        assert!(
            !visible(&planes, lo, side),
            "control: unexpanded L0 box at [-35.6, -3.6] must be culled by x >= 0"
        );
    }

    #[test]
    fn range_arena_packs_without_power_of_two_waste_and_coalesces_freed_blocks() {
        // `town` settled at 150 m holds 885 resident dual-faced `SurfaceMesh`es (~2,200 verts each):
        // `RangeArena` (64-element granularity) fits all 885 inside `MAX_SURFACE_VERTICES` (`3,047,424`,
        // `127.875 MiB <= 128 MiB` WebGPU storage binding limit) with > 1,000,000 vertices to spare,
        // whereas power-of-two `QuadArena` (single-variable failing control) rounds `2,200 -> 4,096`
        // (`885 * 4,096 = 3,624,960 > MAX_SURFACE_VERTICES`) and overflows around surface #745.
        let cap = MAX_SURFACE_VERTICES as u32;
        let mut range = RangeArena::default();
        let mut buddy = QuadArena::default();
        let mut blocks = Vec::with_capacity(885);
        let mut buddy_succeeded = 0usize;
        for _ in 0..885 {
            blocks.push(range.take(2_200, cap).expect("RangeArena must fit all 885 dual-faced surfaces"));
            if buddy.take(2_200, cap).is_some() {
                buddy_succeeded += 1;
            }
        }
        assert!(range.top <= 2_100_000, "885 * 2240 = 1,982,400 <= 2.1M (got {})", range.top);
        assert!(
            buddy_succeeded < 885,
            "control: power-of-two QuadArena rounding 2,200 -> 4,096 must overflow MAX_SURFACE_VERTICES before 885"
        );

        // Freeing every even block, reusing gaps for 1,100-vert surfaces, and freeing all must coalesce
        // back to `top == 0` and `free.is_empty()` without fragmentation.
        let mut odd_blocks = Vec::new();
        for (i, blk) in blocks.into_iter().enumerate() {
            if i % 2 == 0 {
                range.give(blk);
            } else {
                odd_blocks.push(blk);
            }
        }
        let prev_top = range.top;
        let mut reused = Vec::new();
        for _ in 0..400 {
            reused.push(range.take(1_100, cap).expect("must reuse freed intervals without growing top"));
        }
        assert_eq!(range.top, prev_top, "first-fit interval reuse must not bump top");
        for blk in odd_blocks.into_iter().chain(reused) {
            range.give(blk);
        }
        assert_eq!(range.top, 0, "coalescing all freed intervals must lower top back to 0");
        assert!(range.free.is_empty(), "empty RangeArena must hold 0 free-list entries");
    }

    #[test]
    fn shadow_voxel_collection_steps_large_level2_boxes_and_caps_memory() {
        let key = ChunkKey::new(0, 0, 0);
        let solid_chunk = ChunkCells {
            key,
            leaves: vec![cav_core::voxel::tree::Leaf { key: 0, level: 5, count: 1, material: 0 }],
            palette: vec![0],
        };
        let mut map = ChunkMap::new();
        map.insert(key, Arc::new(solid_chunk));
        let lock = std::sync::RwLock::new(Arc::new(map));

        // Level-0 query (`<= 256` span -> step = 1): emits every voxel inside [0..8)³ = 512.
        let fine = collect_solid_voxels_in_box(&lock, [0, 0, 0], [8, 8, 8]);
        assert_eq!(fine.len(), 512);

        // Level-2 query (`1024³` span -> step = 4): emits 1 representative voxel per 4³ block = 8³ = 512
        // across the entire 32³ solid chunk instead of 32,768 voxels, skipping missing chunks cleanly.
        let coarse = collect_solid_voxels_in_box(&lock, [-512, -512, -512], [512, 512, 512]);
        assert_eq!(coarse.len(), 512);
        let mut blocks = std::collections::BTreeSet::new();
        for v in &coarse {
            assert!((0..32).contains(&v[0]) && (0..32).contains(&v[1]) && (0..32).contains(&v[2]));
            blocks.insert(v.map(|c| c >> 2));
        }
        assert_eq!(blocks.len(), 512, "every 4^3 block of the chunk must be represented once");
    }

    #[test]
    fn shadow_occupancy_falls_back_to_coarse_bricks_when_l0_chunks_absent() {
        let mut brick = cav_core::voxel::world::Brick::empty(1, ChunkKey::new(0, 0, 0));
        // Odd L1 brick cell [1, 0, 0] covers finest voxels [2..4, 0..2, 0..2).
        brick.set([1, 0, 0]);
        let mut bricks = BrickMap::new();
        bricks.insert((1, ChunkKey::new(0, 0, 0)), Arc::new(brick));
        let chunks = ChunkMap::new();

        // Level-2 shadow query (step = 4) must still detect an odd L1 brick cell inside [0..4)^3.
        let coarse = collect_solid_voxels_from_maps(&chunks, &bricks, [-512, -512, -512], [512, 512, 512]);
        assert!(
            coarse.iter().any(|v| (2..4).contains(&v[0]) && (0..2).contains(&v[1]) && (0..2).contains(&v[2])),
            "coarse level-2 shadow query must not skip odd L1 brick cells: {coarse:?}"
        );

        // Level-0 LightVolume cell [1, 0, 0] covers finest [2..4)^3 -> 8/8 octants solid via L1 brick.
        let occ = ShadowOccupancy::new(Arc::new(chunks), Arc::new(bricks));
        let mut cc = None;
        let mut bc = None;
        assert!(light_cell_is_solid_in_occupancy(&occ, &mut cc, &mut bc, 0, [1, 0, 0]));
        assert!(!light_cell_is_solid_in_occupancy(&occ, &mut cc, &mut bc, 0, [0, 0, 0]));
    }

    #[test]
    fn lt9_world_gpu_reports_lod_error_note_when_budget_limited() {
        let world = Arc::new(cav_sim::world::World::new(&cav_sim::dev::world_box().world.unwrap()));
        let live = cav_sim::world::live_cut::LiveCut::new(world).expect("live cut");
        let base = CutHandover {
            tree: live.tree(),
            wanted: Vec::new(),
            needed: Vec::new(),
            initial: Vec::new(),
            morph_scale: 0.0,
            tau_milli: 1000,
            tau_eff_milli: 1000,
            tau_app_eff_milli: 1000,
            limited: false,
            gpu_ready: cav_sim::world::lod_view::GpuReady::new(),
        };
        assert_eq!(
            lod_budget_note(&base),
            None,
            "control: unlimited cut at tau=1.0 px must emit no LOD error note"
        );

        let app_limited = CutHandover { tau_app_eff_milli: 1700, limited: true, ..base.clone() };
        let note = lod_budget_note(&app_limited).expect("budget-limited cut emits LOD error note");
        assert!(note.contains("LOD error") && note.contains("budget") && note.contains("1.7 px"), "{note}");

        let geom_limited =
            CutHandover { tau_eff_milli: 2300, tau_app_eff_milli: 2300, limited: true, ..base };
        let gnote = lod_budget_note(&geom_limited).expect("geometry budget-limited cut emits note");
        assert!(gnote.contains("LOD error 2.3 px, budget"), "{gnote}");
    }

    #[test]
    fn lt10_cpu_rendered_switch_matches_within_one_pixel() {
        use cav_core::voxel::coarse::CoarseCache;
        use cav_core::voxel::coarse::mesh::{Mesher, evaluate_packed_vertex};
        use cav_sim::world::{PieceKind, PieceSpec, WorldSpec, cut::View};

        // Construct a test world with rolling terrain and a concrete corner block across L2/L1.
        let world_spec = WorldSpec {
            pitch: 0.2,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![cav_sim::MaterialSpec::plain("stone", 2400.0, "#889098")],
            pieces: vec![
                PieceSpec {
                    label: "ground".into(),
                    material: 0,
                    kind: PieceKind::Terrain {
                        lo: [-40.0, -40.0],
                        hi: [40.0, 40.0],
                        bottom: -4.0,
                        level: 0.5,
                        relief: 1.8,
                        wavelength: 18.0,
                        seed: 7,
                    },
                },
                PieceSpec {
                    label: "wall".into(),
                    material: 0,
                    kind: PieceKind::Box { centre: [3.2, 3.2, 2.0], size: [3.6, 1.2, 2.4] },
                },
            ],
            stream: Default::default(),
            read: Default::default(),
            lod: cav_sim::world::LodSpec { error_px: 4.0, cut_error_px: Some(1.0) },
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let world = cav_sim::world::World::new(&world_spec);
        let mut cache = CoarseCache::new();
        let mut parents = std::collections::BTreeMap::new();
        let mut mesher = Mesher::new();

        // Build L2 parent at (0, 0, 0) and its L1 children with parent links.
        let parent_key = ChunkKey::new(0, 0, 0);
        let (p_brick, p_mesh) = world
            .coarse_surface_linked_cached(2, parent_key, &mut cache, &mut parents, &mut mesher)
            .expect("parent surface")
            .expect("non-empty L2 parent");
        let p_packed = p_mesh.pack_gpu();
        let p_verts: Vec<_> = p_mesh.vertices.iter().chain(&p_mesh.extra_vertices).cloned().collect();
        let p_err_m = f64::from(p_brick.error.total()).max(world.grid.pitch);

        let mut children_meshes = Vec::new();
        for o in 0..8i64 {
            let ck = ChunkKey::new(o & 1, (o >> 1) & 1, (o >> 2) & 1);
            if let Some((_, cm)) = world
                .coarse_surface_linked_cached(1, ck, &mut cache, &mut parents, &mut mesher)
                .expect("child surface")
            {
                let cp = cm.pack_gpu();
                let cv: Vec<_> = cm.vertices.iter().chain(&cm.extra_vertices).cloned().collect();
                children_meshes.push((ck, cp, cv, cm.indices));
            }
        }
        assert!(!children_meshes.is_empty());

        let width = 1280u32;
        let height = 720u32;
        let pane_view = View::perspective(
            &world.grid,
            cav_core::Vec3::ZERO,
            f64::from(height),
            cav_sim::FOV_Y_DEGREES,
            16.0 / 9.0,
            1.0,
        );
        let (kappa, s) = match pane_view.projection {
            cav_sim::world::cut::Projection::Perspective { focal_16, kappa_milli } => {
                (kappa_milli as f64 / 1000.0, focal_16 as f64 / 16.0)
            }
            _ => unreachable!(),
        };
        let d_star = kappa * p_err_m * s / 1.0;
        let parent_box = world.grid.brick_box(2, parent_key);
        let box_center = parent_box.centre();

        type MeshBatch<'a> = (
            u8,
            ChunkKey,
            &'a [[u32; cav_core::voxel::coarse::mesh::GPU_PACKED_WORDS]],
            &'a [cav_core::voxel::coarse::mesh::SurfaceVertex],
            &'a [u32],
        );

        // Software barycentric triangle rasteriser for `GpuPackedVertex` batches.
        let render_meshes = |items: &[MeshBatch<'_>],
                             eye: cav_core::Vec3,
                             morph_scale: f32|
         -> (Vec<[u8; 3]>, Vec<f32>, f32) {
            let to_eye = (eye - box_center).normalised();
            let yaw = to_eye.y.atan2(to_eye.x).to_degrees();
            let pitch = to_eye.z.clamp(-1.0, 1.0).asin().to_degrees();
            let mut spec_view = ViewSpec::framing(
                &cav_sim::dev::world_box(),
                cav_sim::NamedView::Top,
                cav_sim::Projection::Perspective,
                cav_sim::DrawStyle::Shaded,
            );
            spec_view.target = box_center.to_array();
            spec_view.yaw = yaw;
            spec_view.pitch = pitch;
            spec_view.distance = (box_center - eye).length();
            let cam = Camera::new(&spec_view, f64::from(width) / f64::from(height));
            let vp = cam.view_proj;
            let eye_rel = [cam.eye.x as f32, cam.eye.y as f32, cam.eye.z as f32];
            let mut rgb = vec![[12u8, 16, 22]; (width * height) as usize];
            let mut depth = vec![0.0f32; (width * height) as usize];
            let mut max_proj_disp = 0.0f32;
            let project = |p_rel: cav_core::Vec3| -> Option<[f32; 3]> {
                let ndc = vp.project(p_rel)?;
                Some([
                    (ndc.x as f32 * 0.5 + 0.5) * width as f32,
                    (0.5 - ndc.y as f32 * 0.5) * height as f32,
                    ndc.z as f32,
                ])
            };

            for &(lvl, key, words, verts, idx) in items {
                let side = world.grid.brick_side(lvl) as f32;
                let cell = side / 32.0;
                let lo = world.grid.brick_lo_from(lvl, key, cam.origin);
                let hi =
                    world.grid.brick_lo_from(lvl, ChunkKey::new(key.x + 1, key.y + 1, key.z + 1), cam.origin);
                let lo_cell = [lo.x as f32, lo.y as f32, lo.z as f32, cell];
                let hi_pad = [hi.x as f32, hi.y as f32, hi.z as f32];
                let mut proj_verts: Vec<Option<[f32; 3]>> = Vec::with_capacity(verts.len());
                let mut shades: Vec<[u8; 3]> = Vec::with_capacity(verts.len());
                for (w, v) in words.iter().zip(verts.iter()) {
                    let (pos_m, m) =
                        evaluate_packed_vertex(w, lo_cell, hi_pad, eye_rel, morph_scale, 0, 0, None, false);
                    let wp =
                        cav_core::Vec3::new(f64::from(pos_m[0]), f64::from(pos_m[1]), f64::from(pos_m[2]));
                    let s0 = project(wp);
                    let (parent_pos, _) = evaluate_packed_vertex(
                        w,
                        lo_cell,
                        hi_pad,
                        eye_rel,
                        morph_scale,
                        0,
                        0,
                        Some(1.0),
                        false,
                    );
                    let parent_wp = cav_core::Vec3::new(
                        f64::from(parent_pos[0]),
                        f64::from(parent_pos[1]),
                        f64::from(parent_pos[2]),
                    );
                    if let (Some(a), Some(b)) = (s0, project(parent_wp)) {
                        max_proj_disp = max_proj_disp.max((a[0] - b[0]).hypot(a[1] - b[1]));
                    }
                    proj_verts.push(s0);
                    let nc = cav_core::voxel::coarse::decode_normal(v.normal).unwrap_or([0.0, 0.0, 1.0]);
                    let np = cav_core::voxel::coarse::decode_normal(v.parent_normal).unwrap_or(nc);
                    let nx = nc[0] as f32 * (1.0 - m) + np[0] as f32 * m;
                    let ny = nc[1] as f32 * (1.0 - m) + np[1] as f32 * m;
                    let nz = nc[2] as f32 * (1.0 - m) + np[2] as f32 * m;
                    let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                    let lit = (0.35 + 0.65 * ((nz / nl) * 0.7 + (nx / nl) * 0.3).max(0.0)).clamp(0.0, 1.0);
                    let r = ((f32::from(v.colour[0]) * (1.0 - m) + f32::from(v.parent_colour[0]) * m) * lit)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let g = ((f32::from(v.colour[1]) * (1.0 - m) + f32::from(v.parent_colour[1]) * m) * lit)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let b = ((f32::from(v.colour[2]) * (1.0 - m) + f32::from(v.parent_colour[2]) * m) * lit)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    shades.push([r, g, b]);
                }
                for tri in idx.as_chunks::<3>().0 {
                    let [Some(a), Some(b), Some(c)] = [
                        proj_verts[tri[0] as usize],
                        proj_verts[tri[1] as usize],
                        proj_verts[tri[2] as usize],
                    ] else {
                        continue;
                    };
                    let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    if area.abs() < 1e-4 {
                        continue;
                    }
                    let x0 = (a[0].min(b[0]).min(c[0]).floor() as i32).max(0);
                    let y0 = (a[1].min(b[1]).min(c[1]).floor() as i32).max(0);
                    let x1 = (a[0].max(b[0]).max(c[0]).ceil() as i32).min(width as i32 - 1);
                    let y1 = (a[1].max(b[1]).max(c[1]).ceil() as i32).min(height as i32 - 1);
                    let ca = shades[tri[0] as usize];
                    let cb = shades[tri[1] as usize];
                    let cc = shades[tri[2] as usize];
                    for py in y0..=y1 {
                        for px in x0..=x1 {
                            let sx = px as f32 + 0.5;
                            let sy = py as f32 + 0.5;
                            let w0 = ((b[0] - sx) * (c[1] - sy) - (b[1] - sy) * (c[0] - sx)) / area;
                            let w1 = ((c[0] - sx) * (a[1] - sy) - (c[1] - sy) * (a[0] - sx)) / area;
                            let w2 = 1.0 - w0 - w1;
                            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                                let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                                let pi = (py as u32 * width + px as u32) as usize;
                                if z > depth[pi] {
                                    depth[pi] = z;
                                    rgb[pi] = [
                                        (w0 * f32::from(ca[0])
                                            + w1 * f32::from(cb[0])
                                            + w2 * f32::from(cc[0]))
                                        .round() as u8,
                                        (w0 * f32::from(ca[1])
                                            + w1 * f32::from(cb[1])
                                            + w2 * f32::from(cc[1]))
                                        .round() as u8,
                                        (w0 * f32::from(ca[2])
                                            + w1 * f32::from(cb[2])
                                            + w2 * f32::from(cc[2]))
                                        .round() as u8,
                                    ];
                                }
                            }
                        }
                    }
                }
            }
            (rgb, depth, max_proj_disp)
        };

        let edge_mask = |depth: &[f32]| -> Vec<bool> {
            let mut edges = vec![false; depth.len()];
            for y in 0..height as i32 {
                for x in 0..width as i32 {
                    let i = (y as u32 * width + x as u32) as usize;
                    let d = depth[i];
                    let mut is_edge = false;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = (x + dx).clamp(0, width as i32 - 1) as u32;
                            let ny = (y + dy).clamp(0, height as i32 - 1) as u32;
                            let nd = depth[(ny * width + nx) as usize];
                            if (d == 0.0) != (nd == 0.0) || (d - nd).abs() > 0.1 * d.max(nd) {
                                is_edge = true;
                            }
                        }
                    }
                    edges[i] = is_edge;
                }
            }
            edges
        };

        let count_interior_diffs =
            |rgb_a: &[[u8; 3]], d_a: &[f32], rgb_b: &[[u8; 3]], d_b: &[f32]| -> usize {
                let ea = edge_mask(d_a);
                let eb = edge_mask(d_b);
                let mut interior = 0usize;
                for y in 1..height - 1 {
                    for x in 1..width - 1 {
                        let i = (y * width + x) as usize;
                        let delta = (0..3).map(|c| rgb_a[i][c].abs_diff(rgb_b[i][c])).max().unwrap_or(0);
                        if delta <= 2 {
                            continue;
                        }
                        let near_edge = (-1i32..=1).any(|dy| {
                            (-1i32..=1).any(|dx| {
                                let ni = ((y as i32 + dy) as u32 * width + (x as i32 + dx) as u32) as usize;
                                ea[ni] || eb[ni]
                            })
                        });
                        if !near_edge {
                            interior += 1;
                        }
                    }
                }
                interior
            };

        let eye_dir = cav_core::Vec3::new(0.7, -0.6, 0.35).normalised();
        let half_ext = 0.5 * world.grid.brick_side(2) * (eye_dir.x.abs() + eye_dir.y.abs() + eye_dir.z.abs());
        let eye_1px = box_center + eye_dir * (d_star + half_ext);
        let ms_1px = pane_view.morph_scale_f32(1000);
        let parent_items: [MeshBatch<'_>; 1] =
            [(2u8, parent_key, p_packed.as_slice(), p_verts.as_slice(), p_mesh.indices.as_slice())];
        let child_items: Vec<MeshBatch<'_>> = children_meshes
            .iter()
            .map(|(k, v, cv, idx)| (1u8, *k, v.as_slice(), cv.as_slice(), idx.as_slice()))
            .collect();

        let (rgb_p, d_p, _) = render_meshes(&parent_items, eye_1px, 0.0);
        let (rgb_c, d_c, disp_c) = render_meshes(&child_items, eye_1px, ms_1px);
        let interior_1px = count_interior_diffs(&rgb_p, &d_p, &rgb_c, &d_c);
        assert_eq!(
            interior_1px, 0,
            "LT-10 (ii): {interior_1px} interior pixels differed by > 2/255 outside 1 px edge margin at d*"
        );
        assert!(
            disp_c <= 1.0,
            "LT-10 (iii): projected vertex displacement {disp_c:.3} px exceeded 1.0 px at d*"
        );

        // Paired control: unmorphed children (`morph_scale = 0.0`) drawn at legacy 4 px ring distance (`d* / 4`).
        let eye_4px = box_center + eye_dir * (d_star / 4.0 + half_ext);
        let (rgb_p4, d_p4, _) = render_meshes(&parent_items, eye_4px, 0.0);
        let (rgb_c4, d_c4, disp_c4) = render_meshes(&child_items, eye_4px, 0.0);
        let interior_4px = count_interior_diffs(&rgb_p4, &d_p4, &rgb_c4, &d_c4);
        assert!(
            interior_4px > 0 && disp_c4 > 1.0,
            "control: unmorphed switch at 4 px distance must produce > 0 interior diffs ({interior_4px}) and > 1.0 px disp ({disp_c4:.2})"
        );
    }

    #[test]
    fn light_cell_is_solid_marks_surface_straddling_cells_symmetrically() {
        let key = ChunkKey::new(0, 0, 0);
        // Wall at x = 0 (even voxel) and x = 3 (odd voxel) spanning y,z in 0..4.
        let mut leaves = Vec::new();
        for z in 0..4u32 {
            for y in 0..4u32 {
                for x in [0u32, 3u32] {
                    leaves.push(cav_core::voxel::tree::Leaf {
                        key: cav_core::voxel::morton::encode([x, y, z]),
                        level: 0,
                        count: 1,
                        material: 0,
                    });
                }
            }
        }
        leaves.sort_by_key(|l| l.key);
        let mut map = ChunkMap::new();
        map.insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
        let mut cache = None;

        // Level 0 cell [0,0,0] spans [0..2)^3 with wall at x=0 (4/8 center voxels solid -> solid).
        assert!(light_cell_is_solid(&map, &mut cache, 0, [0, 0, 0]));
        // Level 0 cell [1,0,0] spans [2..4)^3 with wall at x=3 (4/8 center voxels solid -> solid).
        assert!(light_cell_is_solid(&map, &mut cache, 0, [1, 0, 0]));
        // Level 0 cell [2,0,0] spans [4..6)^3 (pure air -> not solid).
        assert!(!light_cell_is_solid(&map, &mut cache, 0, [2, 0, 0]));
    }

    #[test]
    fn gpu_auto_light_enables_shadows_and_full_extent_for_large_emitter_sets() {
        let gpu = Gpu::new().expect("the GPU tier needs an adapter");
        let mut stone = cav_sim::world::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut lamp = cav_sim::world::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow = Some(cav_sim::GlowSpec {
            colour: "#ffb84d".into(),
            radiance: 20.0,
            mode: cav_sim::GlowMode::Surface,
        });
        let mut pieces = vec![cav_sim::world::PieceSpec {
            label: "wall".into(),
            material: 0,
            kind: cav_sim::world::PieceKind::Box { centre: [2.0, 0.0, 2.0], size: [1.0, 12.0, 6.0] },
        }];
        // > 256 emitter faces: 10 x 10 grid of separated 0.5 m lamp voxels = 600 exposed faces.
        for iy in 0..10 {
            for ix in 0..10 {
                pieces.push(cav_sim::world::PieceSpec {
                    label: "lamp".into(),
                    material: 1,
                    kind: cav_sim::world::PieceKind::Box {
                        centre: [-8.0 + f64::from(ix) * 1.0, -4.5 + f64::from(iy) * 1.0, 1.25],
                        size: [0.5, 0.5, 0.5],
                    },
                });
            }
        }
        let world_spec = cav_sim::world::WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![stone, lamp],
            pieces,
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let sim_world = cav_sim::world::World::new(&world_spec);
        let tree = sim_world.emitters().expect("emitters");
        let field = cav_sim::world::emitters::WorldEmitters::from_world(&sim_world);
        let light_scene = cav_sim::world::light::LightScene::new(
            &field,
            &tree,
            None,
            cav_sim::world::light::LightParams::new(0.5, [0.0; 3]),
        )
        .expect("light scene");
        assert!(light_scene.flatten().faces.len() > 256, "test must exceed the old 256-face shadow gate");

        let mut scene = cav_sim::SceneSpec::room();
        scene.room = None;
        scene.floor = None;
        scene.array.towers.clear();
        scene.world = Some(world_spec);

        let view = cav_sim::ViewSpec::framing(
            &scene,
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        let camera = crate::Camera::new(&view, 1.6);

        let mut frame = cav_sim::world::clipmap::WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            glow: sim_world.glow.clone(),
            world: 1,
            ..Default::default()
        };
        for cx in -1..=1 {
            for cy in -1..=1 {
                for cz in -1..=1 {
                    let key = ChunkKey::new(cx, cy, cz);
                    if let Some(chunk) = sim_world.chunk(key).expect("chunk") {
                        frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
                    }
                }
            }
        }

        let mut world_gpu = WorldGpu::default();
        world_gpu.prepare_auto_light(
            &gpu,
            &scene,
            &frame,
            &camera,
            cav_sim::look::EmissiveQuality::LightVolume,
            true,
        );
        assert!(world_gpu.light.is_some());
        let Some((_, AutoLightState::Active(active))) = &world_gpu.auto_light else {
            panic!("expected active auto_light volume");
        };
        assert!(active.volume.shadows_on(), "3D DDA shadows must be enabled for > 256 emitter faces");
        for k in 0..crate::light_volume::LEVELS {
            let box3 = active.volume.clipmap().resident(k).expect("resident level");
            for a in 0..3 {
                assert_eq!(
                    box3.hi[a] - box3.lo[a],
                    crate::light_volume::SIDE,
                    "level {k} axis {a} must have full 64-cell extent"
                );
            }
            assert_eq!(
                active.volume.clipmap().pending(k),
                0,
                "level {k} must finish draining in complete mode"
            );
        }
        assert!(!world_gpu.has_pending_auto_light(), "complete fill must leave no pending light cells");
    }

    #[test]
    fn has_pending_auto_light_tracks_state_and_resets_cleanly() {
        let mut world_gpu = WorldGpu::default();
        assert!(!world_gpu.has_pending_auto_light());
        world_gpu.auto_light_pending = true;
        assert!(world_gpu.has_pending_auto_light());
        world_gpu.clear_auto_light_pending();
        assert!(!world_gpu.has_pending_auto_light());
        world_gpu.auto_light_pending = true;
        world_gpu.reset_for_world(42);
        assert!(!world_gpu.has_pending_auto_light());
    }

    fn emissive_test_world_spec(radiance: f64, centre_x: f64) -> cav_sim::world::WorldSpec {
        let mut stone = cav_sim::world::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut lamp = cav_sim::world::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow =
            Some(cav_sim::GlowSpec { colour: "#ffb84d".into(), radiance, mode: cav_sim::GlowMode::Surface });
        cav_sim::world::WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![stone, lamp],
            pieces: vec![cav_sim::world::PieceSpec {
                label: "lamp".into(),
                material: 1,
                kind: cav_sim::world::PieceKind::Box { centre: [centre_x, 0.0, 1.0], size: [1.0, 1.0, 1.0] },
            }],
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        }
    }

    #[test]
    fn auto_light_interactive_frame0_is_nonblocking_and_discards_stale_world() {
        let alpine_scene = cav_sim::load("alpine-valley").expect("alpine-valley scene");
        let spec_a = alpine_scene.world.expect("alpine-valley world");
        let spec_b = emissive_test_world_spec(45.0, 2.5);
        let hash_a = spec_a.hash();
        let hash_b = spec_b.hash();
        assert_ne!(hash_a, hash_b);
        let mut frame_a = WorldFrame { world: hash_a, revision: 1, ..Default::default() };
        frame_a.glow.push([1.0, 1.0, 1.0, 1.0]);
        let mut frame_b = WorldFrame { world: hash_b, revision: 2, ..Default::default() };
        frame_b.glow.push([2.0, 1.0, 0.5, 1.0]);
        let mut params = cav_sim::world::light::LightParams::new(0.5, [0.0; 3]);
        params.epsilon = 0.5;
        params.max_nodes = 256;
        params.strata = 1;

        let mut world_gpu = WorldGpu::default();
        world_gpu.set_background(true);

        // Sync reference for world B (`complete = true`).
        let (auto_light_worker::BuildPoll::Ready(Ok(Some((_, ref_tree_b, ref_flat_b)))), _) =
            world_gpu.poll_or_start_auto_light_build(&spec_b, params, &frame_b, true)
        else {
            panic!("sync build for world B failed");
        };

        // Start async build for large world A (`!complete`), verify frame 0 returns Pending immediately
        // and captures the launch-time glow fingerprint even if `frame` mutates while in flight.
        let mut wg_async = WorldGpu::default();
        wg_async.set_background(true);
        let t0 = web_time::Instant::now();
        let (first, _) = wg_async.poll_or_start_auto_light_build(&spec_a, params, &frame_a, false);
        assert!(t0.elapsed().as_millis() < 50, "frame 0 blocked unexpectedly");
        assert!(matches!(first, auto_light_worker::BuildPoll::Pending));
        assert!(wg_async.has_pending_auto_light());
        assert_eq!(
            wg_async.auto_light_launch.as_ref().map(|l| l.glow_print),
            Some(glow_fingerprint(&frame_a.glow))
        );

        // Switch to world B while world A is still in flight; old A build must be superseded/discarded.
        wg_async.reset_for_world(hash_b);
        assert!(!wg_async.has_pending_auto_light());
        let mut settled = None;
        for _ in 0..10_000 {
            let (poll, meta) = wg_async.poll_or_start_auto_light_build(&spec_b, params, &frame_b, false);
            match poll {
                auto_light_worker::BuildPoll::Pending => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                auto_light_worker::BuildPoll::Ready(res) => {
                    settled = Some((res, meta));
                    break;
                }
            }
            // Mutate `frame_b.glow` mid-flight on iteration 0 to verify launch snapshot keeps frame 0's glow_print.
            if frame_b.revision == 2 {
                frame_b.glow[0] = [9.0, 9.0, 9.0, 1.0];
                frame_b.revision = 3;
            }
        }
        let Some((Ok(Some((sim_world_b, tree_b, flat_b))), Some((launch, _)))) = settled else {
            panic!("world B async build did not settle cleanly");
        };
        assert!(sim_world_b.is_some(), "native background build must retain cached Arc<World>");
        assert_eq!(tree_b, ref_tree_b, "async emitter tree must match sync build bit-for-bit");
        assert_eq!(flat_b, ref_flat_b, "async flat light must match sync build bit-for-bit");
        assert_ne!(
            launch.glow_print,
            glow_fingerprint(&frame_b.glow),
            "launch snapshot must preserve frame-0 glow_print so mid-flight glow edits trigger updates"
        );
    }

    #[test]
    fn auto_light_backpressure_preserves_settled_camera_move_until_readback_lands() {
        let mut clip = crate::light_volume::Clipmap::with_side(0.5, 8);
        let eye_a = [0.0, 0.0, 0.0];
        while !clip.plan(eye_a, 1 << 20).is_empty() {}
        assert_eq!((0..crate::light_volume::LEVELS).map(|k| clip.pending(k)).sum::<u64>(), 0);
        let mut last_target = Some(eye_a);

        // Settled volume receives a camera move while an earlier stats readback is still in flight.
        // Backpressure skips `clipmap.plan`, so `finish_auto_light_target` must preserve `last_target`
        // and keep `auto_light_pending == true` even though `clipmap.pending == 0`.
        let eye_b = [12.0, 0.0, 0.0];
        let pending_while_waited = finish_auto_light_target(&mut last_target, eye_b, true, false, false);
        assert!(pending_while_waited, "must stay pending while backpressure waits for readback");
        assert_eq!(last_target, Some(eye_a), "must not overwrite last_target when planning was skipped");
        assert_ne!(last_target, Some(eye_b), "camera move must remain detectable on the next frame");

        // Next frame: readback lands (`waited == false`), `target_moved` is still true, and `plan`
        // generates the cells for `eye_b` before updating `last_target`.
        let fills = clip.plan(eye_b, 4);
        assert!(!fills.is_empty(), "camera move to eye_b must be planned once readback lands");
        let has_pending = (0..crate::light_volume::LEVELS).any(|k| clip.pending(k) > 0);
        let pending_after = finish_auto_light_target(&mut last_target, eye_b, false, has_pending, false);
        assert!(pending_after, "remaining cells keep auto_light pending");
        assert_eq!(last_target, Some(eye_b));
    }

    #[test]
    #[ignore = "paired Wave 6 release CPU microbenchmark"]
    fn opt_wave6_bench_auto_light_frame0() {
        for scene_name in ["alpine-valley", "aegean-village"] {
            let spec = cav_sim::load(scene_name).unwrap();
            let world_spec = spec.world.as_ref().expect("world");
            let frame = WorldFrame { world: world_spec.hash(), revision: 1, ..Default::default() };
            let mut params = cav_sim::world::light::LightParams::new(world_spec.pitch, world_spec.origin);
            params.epsilon = 0.5;
            params.max_nodes = 256;
            params.strata = 1;

            let mut wg_sync = WorldGpu::default();
            let t_sync = web_time::Instant::now();
            let (sync_res, _) = wg_sync.poll_or_start_auto_light_build(world_spec, params, &frame, true);
            let before_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            assert!(matches!(sync_res, auto_light_worker::BuildPoll::Ready(Ok(Some(_)))));

            let mut wg_async = WorldGpu::default();
            wg_async.set_background(true);
            let t_async = web_time::Instant::now();
            let (frame0, _) = wg_async.poll_or_start_auto_light_build(world_spec, params, &frame, false);
            let after_us = t_async.elapsed().as_nanos() as f64 / 1e3;
            assert!(matches!(frame0, auto_light_worker::BuildPoll::Pending));
            // Drain background worker cleanly before exiting benchmark.
            for _ in 0..20_000 {
                if matches!(
                    wg_async.poll_or_start_auto_light_build(world_spec, params, &frame, false).0,
                    auto_light_worker::BuildPoll::Ready(_)
                ) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            eprintln!(
                "opt_wave6_bench_auto_light_frame0 ({scene_name}): before_sync={before_ms:.2} ms, \
                 after_frame0_nonblocking={after_us:.1} us"
            );
        }
    }

    #[test]
    fn gpu_auto_light_interactive_pending_and_occ_invalidation() {
        let gpu = Gpu::new().expect("the GPU tier needs an adapter");
        let mut stone = cav_sim::world::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut lamp = cav_sim::world::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow = Some(cav_sim::GlowSpec {
            colour: "#ffb84d".into(),
            radiance: 20.0,
            mode: cav_sim::GlowMode::Surface,
        });
        let world_spec = cav_sim::world::WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![stone, lamp],
            pieces: vec![cav_sim::world::PieceSpec {
                label: "lamp".into(),
                material: 1,
                kind: cav_sim::world::PieceKind::Box { centre: [0.0, 0.0, 1.0], size: [1.0, 1.0, 1.0] },
            }],
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let sim_world = cav_sim::world::World::new(&world_spec);
        let mut scene = cav_sim::SceneSpec::room();
        scene.room = None;
        scene.floor = None;
        scene.array.towers.clear();
        scene.world = Some(world_spec);
        let view = cav_sim::ViewSpec::framing(
            &scene,
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        let camera = crate::Camera::new(&view, 1.6);

        let mut frame = cav_sim::world::clipmap::WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            glow: sim_world.glow.clone(),
            world: 7,
            ..Default::default()
        };
        let mut world_gpu = WorldGpu::default();
        // Interactive frame 0 probes `PROBE_CELLS` (4) cells; subsequent frames after readback ramp past it.
        world_gpu.prepare_auto_light(
            &gpu,
            &scene,
            &frame,
            &camera,
            cav_sim::look::EmissiveQuality::LightVolume,
            false,
        );
        assert!(world_gpu.has_pending_auto_light());
        let total = 3 * (crate::light_volume::SIDE as u64).pow(3);
        let pending_after_one: u64 = {
            let Some((_, AutoLightState::Active(active))) = &world_gpu.auto_light else {
                panic!("expected active auto_light volume");
            };
            (0..crate::light_volume::LEVELS).map(|k| active.volume.clipmap().pending(k)).sum()
        };
        assert_eq!(
            total - pending_after_one,
            crate::light_shadow::PROBE_CELLS,
            "interactive frame 1 probe must start at PROBE_CELLS (filled {})",
            total - pending_after_one
        );
        for _ in 0..4 {
            let _ = gpu.wait_idle();
            world_gpu.prepare_auto_light(
                &gpu,
                &scene,
                &frame,
                &camera,
                cav_sim::look::EmissiveQuality::LightVolume,
                false,
            );
        }
        let Some((_, AutoLightState::Active(active))) = &world_gpu.auto_light else {
            panic!("expected active auto_light volume");
        };
        let pending_after_ramp: u64 =
            (0..crate::light_volume::LEVELS).map(|k| active.volume.clipmap().pending(k)).sum();
        assert!(
            total - pending_after_ramp > crate::light_shadow::PROBE_CELLS,
            "interactive fill must ramp beyond PROBE_CELLS once readback lands (filled {})",
            total - pending_after_ramp
        );

        // Drain via complete mode, then simulate a newly streamed chunk arriving (`occ_changed`).
        world_gpu.prepare_auto_light(
            &gpu,
            &scene,
            &frame,
            &camera,
            cav_sim::look::EmissiveQuality::LightVolume,
            true,
        );
        assert!(!world_gpu.has_pending_auto_light());
        let key = ChunkKey::new(0, 0, 0);
        if let Some(chunk) = sim_world.chunk(key).expect("chunk") {
            frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
        }
        world_gpu.prepare_auto_light(
            &gpu,
            &scene,
            &frame,
            &camera,
            cav_sim::look::EmissiveQuality::LightVolume,
            false,
        );
        assert!(
            world_gpu.has_pending_auto_light(),
            "streaming new occupancy must invalidate and resume pending fills"
        );
        let Some((_, AutoLightState::Active(active_after))) = &world_gpu.auto_light else {
            panic!("expected active auto_light volume");
        };
        let pending_after_stream: u64 =
            (0..crate::light_volume::LEVELS).map(|k| active_after.volume.clipmap().pending(k)).sum();
        assert!(
            pending_after_stream < total,
            "streaming chunk must only dirty affected r_cut region ({pending_after_stream} < {total})"
        );
    }

    #[test]
    fn default_surface_min_level_routes_mid_lods_to_quads_and_far_lods_to_surfaces() {
        let mut world_gpu = WorldGpu::default();
        assert_eq!(world_gpu.surface_min_level(), DEFAULT_SURFACE_MIN_LEVEL);
        assert_eq!(world_gpu.surface_min_level(), 4);

        let mut frame = WorldFrame::default();
        let k0 = ChunkKey::new(0, 0, 0);
        let brick = Arc::new(Brick::empty(1, k0));
        for lvl in 1..=5u8 {
            frame.bricks_mut().insert((lvl, k0), Arc::new(Brick::empty(lvl, k0)));
            let empty_cb = cav_core::voxel::coarse::CoarseBrick::empty(lvl, k0);
            let empty_sm = cav_core::voxel::coarse::mesh::surface_mesh(
                &cav_core::voxel::coarse::mesh::Neighbourhood::alone(&empty_cb),
                &[],
            );
            frame.surfaces.insert((lvl, k0), Arc::new(empty_sm));
        }
        // Under default surface_min_level = 4, L1..L3 route to QuadArena (bricks) while L4..L5 route
        // to SurfaceArena (surfaces).
        for lvl in 1..=3u8 {
            assert!(!world_gpu.use_surface_for(&frame, &(lvl, k0)), "L{lvl} must route to QuadArena");
        }
        for lvl in 4..=5u8 {
            assert!(world_gpu.use_surface_for(&frame, &(lvl, k0)), "L{lvl} must route to SurfaceArena");
        }
        // Manual surface-only frames (no `frame.bricks` entry) still render via SurfaceArena.
        frame.bricks_mut().remove(&(2, k0));
        assert!(world_gpu.use_surface_for(&frame, &(2, k0)));
        frame.bricks_mut().insert((2, k0), brick);

        // `frame.surface_min_level > 0` overrides `WorldGpu::surface_min_level` so Streaming and
        // WorldGpu stay in sync even without calling `WorldGpu::set_surface_min_level`.
        frame.surface_min_level = 1;
        assert!(world_gpu.use_surface_for(&frame, &(1, k0)));
        frame.surface_min_level = 0;
        assert!(!world_gpu.use_surface_for(&frame, &(1, k0)));

        // Switching `set_surface_min_level(1)` routes L1+ to SurfaceArena and preserves across world reset.
        world_gpu.set_surface_min_level(1);
        assert_eq!(world_gpu.surface_min_level(), 1);
        assert!(world_gpu.use_surface_for(&frame, &(1, k0)));
        world_gpu.reset_for_world(42);
        assert_eq!(world_gpu.surface_min_level(), 1);
    }

    #[test]
    fn wl_o1_world_shaders_use_cluster_compaction_with_zero_binary_search() {
        let cull_src = include_str!("world_cull.wgsl");
        assert!(
            cull_src.contains("const QUAD_CLUSTER_INDICES: u32 = 384u;")
                && cull_src.contains("const QUAD_CLUSTER_VERTS: u32 = 256u;")
                && cull_src.contains("const SURF_CLUSTER_VERTS: u32 = 192u;")
                && cull_src.contains("compact_indirect[1] = n_chunk_c;"),
            "WL-O1: world_cull.wgsl must compact 64-quad (256-vert / 384-idx) and 64-tri (192-vert) clusters"
        );

        let render_src = include_str!("world_render.wgsl");
        let vs_quad_start = render_src.find("fn vs_quad(").expect("vs_quad present");
        let vs_quad_end = render_src[vs_quad_start..].find("fn aerial_apply(").expect("aerial_apply follows");
        let vs_quad_body = &render_src[vs_quad_start..vs_quad_start + vs_quad_end];
        assert!(
            vs_quad_body.contains("visible_clusters[cluster_idx]")
                && !vs_quad_body.contains("while")
                && !vs_quad_body.contains("(lo + hi) / 2u")
                && !vs_quad_body.contains("draws[mid]"),
            "WL-O1: vs_quad must perform O(1) visible_clusters lookup with zero binary search"
        );

        let vs_surf_start = render_src.find("fn vs_surface(").expect("vs_surface present");
        let vs_surf_end =
            render_src[vs_surf_start..].find("fn vs_surface_chunk(").expect("vs_surface_chunk follows");
        let vs_surf_body = &render_src[vs_surf_start..vs_surf_start + vs_surf_end];
        assert!(
            vs_surf_body.contains("visible_clusters[")
                && !vs_surf_body.contains("while")
                && !vs_surf_body.contains("(lo + hi) / 2u")
                && !vs_surf_body.contains("draws[mid]"),
            "WL-O1: vs_surface must perform O(1) visible_clusters lookup with zero binary search"
        );

        // Paired failing control: a binary-search shader snippet is flagged.
        let control_binary_search = "while (hi - lo) > 1u { let mid = (lo + hi) / 2u; let d = draws[mid]; }";
        assert!(
            control_binary_search.contains("while")
                && control_binary_search.contains("(lo + hi) / 2u")
                && control_binary_search.contains("draws[mid]")
        );
    }

    #[test]
    fn hiz_multimip_wgsl_validates_in_naga_and_matches_cpu_downsample_on_odd_sizes() {
        let hiz_src = include_str!("world_hiz.wgsl");
        let hiz_mod = naga::front::wgsl::parse_str(hiz_src)
            .unwrap_or_else(|e| panic!("world_hiz.wgsl parse failed:\n{}", e.emit_to_string(hiz_src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&hiz_mod)
        .expect("world_hiz.wgsl core WebGPU Naga validate");

        let cull_src = include_str!("world_cull.wgsl");
        let cull_mod = naga::front::wgsl::parse_str(cull_src)
            .unwrap_or_else(|e| panic!("world_cull.wgsl parse failed:\n{}", e.emit_to_string(cull_src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&cull_mod)
            .expect("world_cull.wgsl core WebGPU Naga validate");

        let has_sampler = hiz_mod
            .global_variables
            .iter()
            .any(|(_, g)| matches!(hiz_mod.types[g.ty].inner, naga::TypeInner::Sampler { .. }));
        let has_rw_storage_tex = hiz_mod.global_variables.iter().any(|(_, g)| {
            matches!(
                hiz_mod.types[g.ty].inner,
                naga::TypeInner::Image {
                    class: naga::ImageClass::Storage { access, .. },
                    ..
                } if access.contains(naga::StorageAccess::LOAD)
            )
        });
        assert!(
            !has_sampler && !has_rw_storage_tex && !hiz_src.contains("textureSample"),
            "world_hiz.wgsl must stay unfilterable write-only core WebGPU"
        );
        // Verify <= 4 storage textures per dispatch & workgroup memory <= 4 KiB (1280 B).
        let storage_tex_count = hiz_mod
            .global_variables
            .iter()
            .filter(|(_, g)| {
                matches!(
                    hiz_mod.types[g.ty].inner,
                    naga::TypeInner::Image { class: naga::ImageClass::Storage { .. }, .. }
                )
            })
            .count();
        assert_eq!(
            storage_tex_count, 4,
            "world_hiz.wgsl declares exactly 4 storage textures (<= core limit 4)"
        );
        let wg_bytes: u32 = hiz_mod
            .global_variables
            .iter()
            .filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup)
            .map(|(_, g)| match hiz_mod.types[g.ty].inner {
                naga::TypeInner::Array { size: naga::ArraySize::Constant(n), stride, .. } => n.get() * stride,
                _ => panic!("unexpected workgroup var type in world_hiz.wgsl"),
            })
            .sum();
        assert!(
            wg_bytes <= 4096 && wg_bytes == 1280,
            "expected 1280 B workgroup tile (<= 4 KiB), got {wg_bytes}"
        );
        for entry in [
            "cs_hiz_resolve_msaa",
            "cs_hiz_resolve_single",
            "cs_hiz_downsample",
            "cs_hiz_downsample_2",
            "cs_hiz_downsample_3",
            "cs_hiz_downsample_4",
        ] {
            let idx = hiz_mod
                .entry_points
                .iter()
                .position(|e| e.name == entry)
                .unwrap_or_else(|| panic!("missing entry point {entry}"));
            let _ = info.get_entry_point(idx);
        }

        // Verify indirect dispatch pass count <= 3 for up to 13 mips (12 downsample mips).
        for base in [[5u32, 3], [47, 33], [1280, 720], [1920, 1080], [3840, 2160]] {
            let mips = hiz_mip_count(base);
            let passes = mips.saturating_sub(1).div_ceil(4);
            assert!(passes <= 3, "expected <= 3 fused Hi-Z dispatches for {base:?}, got {passes}");
        }

        // Pure-CPU mirror of `cs_hiz_downsample_2..4` workgroup reduction verified bit-for-bit
        // against sequential `hiz_downsample_cpu` across even and odd sizes.
        let cpu_reduce_wg = |tile: &[f32],
                             stride: usize,
                             lx: u32,
                             ly: u32,
                             gx: u32,
                             gy: u32,
                             src_lw: u32,
                             src_lh: u32,
                             src_full: [u32; 2],
                             dst_full: [u32; 2]|
         -> f32 {
            let sx0 = lx * 2;
            let sy0 = ly * 2;
            let max_lx = src_lw - 1;
            let max_ly = src_lh - 1;
            let sx1 = (sx0 + 1).min(max_lx);
            let sy1 = (sy0 + 1).min(max_ly);
            let at = |x: u32, y: u32| tile[(y as usize) * stride + (x as usize)];
            let mut d = at(sx0, sy0).min(at(sx1, sy0)).min(at(sx0, sy1).min(at(sx1, sy1)));
            let odd_x = (src_full[0] & 1) != 0 && (gx + 1 == dst_full[0]) && (sx0 + 2 <= max_lx);
            let odd_y = (src_full[1] & 1) != 0 && (gy + 1 == dst_full[1]) && (sy0 + 2 <= max_ly);
            if odd_x {
                d = d.min(at(sx0 + 2, sy0).min(at(sx0 + 2, sy1)));
            }
            if odd_y {
                d = d.min(at(sx0, sy0 + 2).min(at(sx1, sy0 + 2)));
            }
            if odd_x && odd_y {
                d = d.min(at(sx0 + 2, sy0 + 2));
            }
            d
        };

        for [w, h] in [[1u32, 1], [3, 1], [5, 3], [15, 11], [31, 29], [47, 33], [127, 75], [320, 180]] {
            let mut rng = (u64::from(w) << 32) | u64::from(h) | 0xA5A5_1234;
            let mip0: Vec<f32> = (0..(w * h))
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    ((rng & 0xffff) as f32) / 65535.0
                })
                .collect();

            let mips = hiz_mip_count([w, h]);
            let mut seq_mips = vec![mip0.clone()];
            let mut seq_sizes = vec![[w, h]];
            let mut cur_s = [w, h];
            while seq_mips.len() < mips as usize {
                let (ns, nm) = hiz_downsample_cpu(seq_mips.last().unwrap(), cur_s);
                seq_sizes.push(ns);
                seq_mips.push(nm);
                cur_s = ns;
            }

            let mut start = 1u32;
            while start < mips {
                let k = (mips - start).min(4);
                let src = &seq_mips[(start - 1) as usize];
                let s0 = seq_sizes[(start - 1) as usize];
                let d1 = seq_sizes[start as usize];
                let (_, ref1) = hiz_downsample_cpu(src, s0);
                if k == 1 {
                    assert_eq!(ref1.len(), seq_mips[start as usize].len());
                    start += 1;
                    continue;
                }
                let dk = seq_sizes[(start + k - 1) as usize];
                let mut fused: Vec<Vec<f32>> = (0..k)
                    .map(|off| {
                        vec![
                            0.0f32;
                            (seq_sizes[(start + off) as usize][0] * seq_sizes[(start + off) as usize][1])
                                as usize
                        ]
                    })
                    .collect();
                let scale1 = 1u32 << (k - 1);
                for wgy in 0..dk[1] {
                    for wgx in 0..dk[0] {
                        let base1 = [wgx * scale1, wgy * scale1];
                        let end1 = [
                            if wgx + 1 == dk[0] { d1[0] } else { (wgx + 1) * scale1 },
                            if wgy + 1 == dk[1] { d1[1] } else { (wgy + 1) * scale1 },
                        ];
                        let (lw1, lh1) = (end1[0] - base1[0], end1[1] - base1[1]);
                        let mut wg_a = [0.0f32; 256];
                        for ly in 0..lh1 {
                            for lx in 0..lw1 {
                                let gx = base1[0] + lx;
                                let gy = base1[1] + ly;
                                let v = ref1[(gy * d1[0] + gx) as usize];
                                wg_a[(ly * 16 + lx) as usize] = v;
                                fused[0][(gy * d1[0] + gx) as usize] = v;
                            }
                        }
                        if k == 2 {
                            let d2 = seq_sizes[(start + 1) as usize];
                            fused[1][(wgy * dk[0] + wgx) as usize] =
                                cpu_reduce_wg(&wg_a, 16, 0, 0, wgx, wgy, lw1, lh1, d1, d2);
                            continue;
                        }
                        let d2 = seq_sizes[(start + 1) as usize];
                        let scale2 = scale1 >> 1;
                        let base2 = [wgx * scale2, wgy * scale2];
                        let end2 = [
                            if wgx + 1 == dk[0] { d2[0] } else { (wgx + 1) * scale2 },
                            if wgy + 1 == dk[1] { d2[1] } else { (wgy + 1) * scale2 },
                        ];
                        let (lw2, lh2) = (end2[0] - base2[0], end2[1] - base2[1]);
                        let mut wg_b = [0.0f32; 64];
                        for ly in 0..lh2 {
                            for lx in 0..lw2 {
                                let gx2 = base2[0] + lx;
                                let gy2 = base2[1] + ly;
                                let v2 = cpu_reduce_wg(&wg_a, 16, lx, ly, gx2, gy2, lw1, lh1, d1, d2);
                                wg_b[(ly * 8 + lx) as usize] = v2;
                                fused[1][(gy2 * d2[0] + gx2) as usize] = v2;
                            }
                        }
                        if k == 3 {
                            let d3 = seq_sizes[(start + 2) as usize];
                            fused[2][(wgy * dk[0] + wgx) as usize] =
                                cpu_reduce_wg(&wg_b, 8, 0, 0, wgx, wgy, lw2, lh2, d2, d3);
                            continue;
                        }
                        let d3 = seq_sizes[(start + 2) as usize];
                        let base3 = [wgx * 2, wgy * 2];
                        let end3 = [
                            if wgx + 1 == dk[0] { d3[0] } else { (wgx + 1) * 2 },
                            if wgy + 1 == dk[1] { d3[1] } else { (wgy + 1) * 2 },
                        ];
                        let (lw3, lh3) = (end3[0] - base3[0], end3[1] - base3[1]);
                        let mut wg_c = [0.0f32; 256];
                        for ly in 0..lh3 {
                            for lx in 0..lw3 {
                                let gx3 = base3[0] + lx;
                                let gy3 = base3[1] + ly;
                                let v3 = cpu_reduce_wg(&wg_b, 8, lx, ly, gx3, gy3, lw2, lh2, d2, d3);
                                wg_c[(ly * 16 + lx) as usize] = v3;
                                fused[2][(gy3 * d3[0] + gx3) as usize] = v3;
                            }
                        }
                        let d4 = seq_sizes[(start + 3) as usize];
                        fused[3][(wgy * dk[0] + wgx) as usize] =
                            cpu_reduce_wg(&wg_c, 16, 0, 0, wgx, wgy, lw3, lh3, d3, d4);
                    }
                }
                for off in 0..k {
                    let got: Vec<u32> = fused[off as usize].iter().copied().map(f32::to_bits).collect();
                    let want: Vec<u32> =
                        seq_mips[(start + off) as usize].iter().copied().map(f32::to_bits).collect();
                    assert_eq!(got, want, "fused mip {} mismatch on {w}x{h} (k={k})", start + off);
                }
                start += k;
            }
        }
    }

    #[test]
    fn indexed_quad_ao_rotation_and_negative_swap_match_winding_on_all_six_faces() {
        let idx = quad_cluster_index_array();
        assert_eq!(idx.len(), 384);
        for q in 0..64u16 {
            let b = q * 4;
            assert_eq!(&idx[(q as usize) * 6..(q as usize + 1) * 6], &[b, b + 1, b + 2, b, b + 2, b + 3]);
        }

        let face_normal = |f: u32| -> [f32; 3] {
            match f {
                0 => [-1.0, 0.0, 0.0],
                1 => [1.0, 0.0, 0.0],
                2 => [0.0, -1.0, 0.0],
                3 => [0.0, 1.0, 0.0],
                4 => [0.0, 0.0, -1.0],
                _ => [0.0, 0.0, 1.0],
            }
        };
        let corner_pos = |face: u32, cu: u32, cv: u32| -> [f32; 3] {
            let axis = face / 2;
            let sign = if (face & 1) == 0 { 0.0_f32 } else { 1.0 };
            let mut p = [0.0_f32; 3];
            p[axis as usize] = sign;
            p[((axis + 1) % 3) as usize] = cu as f32;
            p[((axis + 2) % 3) as usize] = cv as f32;
            p
        };
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let base_corners = [[0u32, 0u32], [1, 0], [1, 1], [0, 1]];

        for face in 0..6u32 {
            let n = face_normal(face);
            let neg_axis = (face & 1) == 0;
            for ao_bits in 0..=255u8 {
                let flip = crate::ao::flips_diagonal(ao_bits);
                let map_corner = |c: usize| -> [u32; 2] {
                    let rot_c = if flip { (c + 1) & 3 } else { c };
                    let raw = base_corners[rot_c];
                    if neg_axis { [raw[1], raw[0]] } else { raw }
                };
                let verts: Vec<[u32; 2]> = [0usize, 1, 2, 0, 2, 3].into_iter().map(map_corner).collect();
                for tri in [&verts[0..3], &verts[3..6]] {
                    let p0 = corner_pos(face, tri[0][0], tri[0][1]);
                    let p1 = corner_pos(face, tri[1][0], tri[1][1]);
                    let p2 = corner_pos(face, tri[2][0], tri[2][1]);
                    let d = dot(cross(sub(p1, p0), sub(p2, p0)), n);
                    assert!(
                        (d - 1.0).abs() < 1e-6,
                        "face {face} ao={ao_bits} tri {tri:?}: expected outward CCW dot +1.0, got {d}"
                    );
                }
                // Shared diagonal vertices `(tri0[0], tri0[2])` must equal canonical `(0,0)-(1,1)` vs `(1,0)-(0,1)`.
                let mut diag = [verts[0], verts[2]];
                if neg_axis {
                    diag = [[diag[0][1], diag[0][0]], [diag[1][1], diag[1][0]]];
                }
                let expected = if flip { [[1, 0], [0, 1]] } else { [[0, 0], [1, 1]] };
                assert_eq!(diag, expected, "face {face} ao={ao_bits}: wrong diagonal");
            }
        }

        // Core WebGPU storage buffer limit check (<= 8 per shader stage).
        for (label, src) in
            [("world_render.wgsl", render_source()), ("rig.wgsl", crate::rig::render_source())]
        {
            let m = naga::front::wgsl::parse_str(&src).expect("parse shader");
            let max_storage = m
                .global_variables
                .iter()
                .filter(|(_, g)| matches!(g.space, naga::AddressSpace::Storage { .. }))
                .count();
            assert!(max_storage <= 8, "{label} exceeds core WebGPU 8 storage buffers: {max_storage}");
        }
    }

    #[test]
    fn hiz_odd_mip_dimensions_and_conservative_downsample_cover_every_texel() {
        assert_eq!(hiz_mip_count([1, 1]), 1);
        assert_eq!(hiz_mip_count([2, 1]), 2);
        assert_eq!(hiz_mip_count([5, 3]), 3);
        assert_eq!(hiz_mip_count([1280, 720]), 11);
        assert_eq!(hiz_mip_size([1280, 720], 0), [1280, 720]);
        assert_eq!(hiz_mip_size([1280, 720], 10), [1, 1]);
        assert_eq!(hiz_mip_size([5, 3], 1), [2, 1]);
        assert_eq!(hiz_mip_size([5, 3], 2), [1, 1]);

        // Odd-axis border far-depth preservation: a single 0.0 (sky) or 0.001 texel on ANY border
        // (right odd column, bottom odd row, or bottom-right odd corner) must propagate all the way
        // to the 1x1 top mip.
        for [w, h] in [[5u32, 3], [7, 5], [13, 9], [1, 3], [3, 1], [15, 11]] {
            for &(bx, by) in &[(w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
                let mut mip = vec![0.8f32; (w * h) as usize];
                mip[(by * w + bx) as usize] = 0.001;
                let mut size = [w, h];
                while size != [1, 1] {
                    let (next_size, next_mip) = hiz_downsample_cpu(&mip, size);
                    size = next_size;
                    mip = next_mip;
                }
                assert_eq!(
                    mip[0], 0.001,
                    "odd-mip border texel ({bx},{by}) in {w}x{h} dropped during conservative min downsample"
                );
            }
        }

        // Paired failing control: naive 2x2 downsample drops the far-depth border texel at (4, 2) in 5x3.
        let mut src = vec![0.8f32; 5 * 3];
        src[2 * 5 + 4] = 0.001;
        let naive_2x2 = |s: &[f32], [sw, sh]: [u32; 2]| -> f32 {
            let [dw, dh] = hiz_mip_size([sw, sh], 1);
            let mut min_v = 1.0f32;
            for dy in 0..dh as usize {
                for dx in 0..dw as usize {
                    for oy in 0..2 {
                        for ox in 0..2 {
                            min_v = min_v.min(s[(dy * 2 + oy) * sw as usize + (dx * 2 + ox)]);
                        }
                    }
                }
            }
            min_v
        };
        assert_eq!(naive_2x2(&src, [5, 3]), 0.8, "control: naive 2x2 drops odd border texel (4, 2)");
    }

    #[test]
    fn hiz_mip_selection_covers_aabb_within_two_by_two_texels() {
        for size in [[5u32, 3], [13, 11], [480, 270], [1279, 719]] {
            let [w, h] = size;
            let mip_count = hiz_mip_count(size);
            // Build per-mip bounding boxes in mip-0 coordinates so we can prove 100% coverage.
            let mut covers: Vec<Vec<([i32; 2], [i32; 2])>> = Vec::with_capacity(mip_count as usize);
            let mut m0 = Vec::with_capacity((w * h) as usize);
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    m0.push(([x, y], [x, y]));
                }
            }
            covers.push(m0);
            for m in 1..mip_count {
                let prev_size = hiz_mip_size(size, m - 1);
                let cur_size = hiz_mip_size(size, m);
                let prev = &covers[(m - 1) as usize];
                let mut cur = Vec::with_capacity((cur_size[0] * cur_size[1]) as usize);
                for dy in 0..cur_size[1] as usize {
                    for dx in 0..cur_size[0] as usize {
                        let sx0 = dx * 2;
                        let sy0 = dy * 2;
                        let sx_end = if (prev_size[0] & 1) != 0 && dx + 1 == cur_size[0] as usize {
                            prev_size[0] as usize - 1
                        } else {
                            (sx0 + 1).min(prev_size[0] as usize - 1)
                        };
                        let sy_end = if (prev_size[1] & 1) != 0 && dy + 1 == cur_size[1] as usize {
                            prev_size[1] as usize - 1
                        } else {
                            (sy0 + 1).min(prev_size[1] as usize - 1)
                        };
                        let mut lo = [i32::MAX; 2];
                        let mut hi = [i32::MIN; 2];
                        for sy in sy0..=sy_end {
                            for sx in sx0..=sx_end {
                                let (plo, phi) = prev[sy * prev_size[0] as usize + sx];
                                lo[0] = lo[0].min(plo[0]);
                                lo[1] = lo[1].min(plo[1]);
                                hi[0] = hi[0].max(phi[0]);
                                hi[1] = hi[1].max(phi[1]);
                            }
                        }
                        cur.push((lo, hi));
                    }
                }
                covers.push(cur);
            }

            let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
            let mut next_u32 = |bound: u32| -> i32 {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) % u64::from(bound)) as i32
            };
            for _ in 0..200 {
                let x0 = next_u32(w);
                let x1 = next_u32(w);
                let y0 = next_u32(h);
                let y1 = next_u32(h);
                let p0 = [x0.min(x1), y0.min(y1)];
                let p1 = [x0.max(x1), y0.max(y1)];
                let (mip, t0, t1) = hiz_select_mip_and_footprint(p0, p1, size);
                assert!(t1[0] - t0[0] <= 1 && t1[1] - t0[1] <= 1, "footprint exceeded 2x2: {t0:?}..{t1:?}");
                let [mw, _] = hiz_mip_size(size, mip);
                let mut cov_lo = [i32::MAX; 2];
                let mut cov_hi = [i32::MIN; 2];
                for ty in t0[1]..=t1[1] {
                    for tx in t0[0]..=t1[0] {
                        let (clo, chi) = covers[mip as usize][ty as usize * mw as usize + tx as usize];
                        cov_lo[0] = cov_lo[0].min(clo[0]);
                        cov_lo[1] = cov_lo[1].min(clo[1]);
                        cov_hi[0] = cov_hi[0].max(chi[0]);
                        cov_hi[1] = cov_hi[1].max(chi[1]);
                    }
                }
                assert!(
                    cov_lo[0] <= p0[0] && cov_lo[1] <= p0[1] && cov_hi[0] >= p1[0] && cov_hi[1] >= p1[1],
                    "size {size:?} mip {mip} footprint {t0:?}..{t1:?} covers {cov_lo:?}..{cov_hi:?}, missing {p0:?}..{p1:?}"
                );
            }
        }

        // Paired failing control: naive `uv * mip_size` indexing misses interior mip-0 texel 4 in 7x1 at mip 1 (3x1).
        let uv_4 = 4.5f32 / 7.0;
        let naive_t = (uv_4 * 3.0).floor() as i32; // = 1, covers only mip-0 {2, 3}!
        assert_eq!(naive_t, 1, "control: uv*w_1 maps mip-0 texel 4 to texel 1 (which only covers {{2, 3}})");
    }

    #[test]
    fn hiz_shift_view_proj_matches_previous_camera_origin() {
        let scene = cav_sim::SceneSpec::room();
        let mut prev_v = cav_sim::ViewSpec::framing(
            &scene,
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        prev_v.target = [10.0, 20.0, 2.0];
        let mut curr_v = prev_v.clone();
        curr_v.target = [13.5, 18.25, 2.75];
        curr_v.yaw += 12.0;

        let prev_cam = Camera::new(&prev_v, 16.0 / 9.0);
        let curr_cam = Camera::new(&curr_v, 16.0 / 9.0);
        let shifted = shift_view_proj_to_origin(&prev_cam.view_proj, curr_cam.origin - prev_cam.origin);

        for world_pt in [
            cav_core::Vec3::new(15.0, 25.0, 3.0),
            cav_core::Vec3::new(-4.0, 12.0, 0.5),
            cav_core::Vec3::new(40.0, -10.0, 18.0),
        ] {
            let p_prev = world_pt - prev_cam.origin;
            let p_curr = world_pt - curr_cam.origin;
            let want = prev_cam.view_proj.to_f32();
            let mul = |m: [[f32; 4]; 4], p: cav_core::Vec3| -> [f32; 4] {
                let v = [p.x as f32, p.y as f32, p.z as f32, 1.0];
                std::array::from_fn(|r| (0..4).map(|c| m[c][r] * v[c]).sum())
            };
            let a = mul(want, p_prev);
            let b = mul(shifted, p_curr);
            for k in 0..4 {
                assert!(
                    (a[k] - b[k]).abs() <= 1e-4,
                    "shifted prev_view_proj mismatch on component {k}: {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn hiz_wgsl_shaders_validate_with_naga_and_avoid_filterable_samplers() {
        let shaders = [
            ("world_cull.wgsl", include_str!("world_cull.wgsl").to_string()),
            ("world_hiz.wgsl", include_str!("world_hiz.wgsl").to_string()),
            ("depth_resolve.wgsl", include_str!("depth_resolve.wgsl").to_string()),
            ("world_render", render_source()),
        ];
        for (name, src) in &shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} failed naga parse:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed naga WebGPU core validation: {e:?}"));
        }

        // Core WebGPU limit checks: `world_cull.wgsl`, `world_hiz.wgsl`, and `depth_resolve.wgsl`
        // use zero samplers (`textureLoad` only on unfilterable `r32float`) and <= 8 storage buffers.
        for (name, src) in [
            ("world_cull.wgsl", include_str!("world_cull.wgsl")),
            ("world_hiz.wgsl", include_str!("world_hiz.wgsl")),
            ("depth_resolve.wgsl", include_str!("depth_resolve.wgsl")),
        ] {
            assert!(!src.contains("textureSample"), "{name} must not use textureSample on r32float");
            assert!(!src.contains(": sampler"), "{name} must not bind a filtering sampler");
        }
        let cull_src = include_str!("world_cull.wgsl");
        let cull_storage_count = cull_src.matches("var<storage,").count();
        assert!(
            cull_storage_count <= 8,
            "world_cull.wgsl uses {cull_storage_count} storage buffers, exceeding WebGPU's 8-buffer default"
        );
        // Browser WebGPU uniformity guard (Tint/Dawn & WebKit reject `workgroupBarrier()` after an
        // early `return` conditioned on a `read_write` storage buffer): neither `cs_scan_draws`
        // nor `cs_scan_draws_phase2` may return before calling `scan_category`.
        for entry in ["fn cs_scan_draws(", "fn cs_scan_draws_phase2("] {
            let start = cull_src.find(entry).unwrap_or_else(|| panic!("missing {entry}"));
            let tail = &cull_src[start..];
            let first_scan =
                tail.find("scan_category(").unwrap_or_else(|| panic!("missing scan_category in {entry}"));
            let has_code_return = tail[..first_scan]
                .lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .any(|code| code.contains("return"));
            assert!(
                !has_code_return,
                "{entry} must not early-return before scan_category (breaks WebGPU workgroupBarrier uniformity)"
            );
        }

        // Paired failing control: invalid WGSL fails naga parse.
        assert!(naga::front::wgsl::parse_str("fn bad() -> MissingType { return 0; }").is_err());
    }

    #[test]
    fn data_look_and_cleared_light_emit_no_light_notes() {
        let mut world = WorldGpu::default();
        world.light_notes.push("emitter light clipped: test badge".to_owned());
        world.clear_auto_light_pending();
        assert!(world.light_notes.is_empty(), "clearing auto-light (Data look) clears light notes");
        world.light_notes.push("emitter light clipped: test badge".to_owned());
        world.set_light(None);
        assert!(world.light_notes.is_empty(), "set_light(None) clears light notes");
        assert!(
            world.light.is_none()
                && world.auto_light.is_none()
                && world.auto_flood.is_none()
                && world.active_emissive_light_bytes() == 0,
            "Data look allocates 0 B for emissive light volume"
        );
    }

    #[test]
    fn diff_chunk_keys_and_chunk_glow_detection_track_streamed_chunks() {
        let mut prev = ChunkMap::new();
        let mut next = ChunkMap::new();
        let k0 = ChunkKey::new(0, 0, 0);
        let k1 = ChunkKey::new(1, 0, 0);
        let k2 = ChunkKey::new(2, 0, 0);
        let empty = Arc::new(ChunkCells::empty(k0));
        prev.insert(k0, Arc::clone(&empty));
        next.insert(k0, Arc::clone(&empty));
        next.insert(k1, Arc::new(ChunkCells::empty(k1)));
        assert_eq!(diff_chunk_keys(&prev, &next), vec![k1]);

        let lit_chunk = ChunkCells {
            key: k2,
            palette: vec![1],
            leaves: vec![cav_core::voxel::tree::Leaf { key: 0, level: 0, material: 0, count: 1 }],
        };
        let glow = vec![[0.0, 0.0, 0.0, 0.0], [10.0, 8.0, 4.0, 1.0]];
        assert!(!chunk_cells_has_glow(&empty, &glow));
        assert!(chunk_cells_has_glow(&lit_chunk, &glow));
    }

    #[test]
    fn sync_visual_sway_from_materials_matches_set_visual_sway_and_tracks_changes() {
        use cav_sim::materials::{MaterialSpec, SwayKind, SwayRuleSpec};
        let mut mats = vec![
            MaterialSpec::plain("stone", 2600.0, "#787878"),
            MaterialSpec::plain("oak", 700.0, "#285a23"),
        ];
        mats[1].sway = Some(SwayRuleSpec::oak_foliage());

        let mut via_sync = WorldGpu::default();
        let mut via_set = WorldGpu::default();
        let wind = crate::sway::WindFrameState::OFF;

        let inf_sync = via_sync.sync_visual_sway_from_materials(&mats);
        via_sync.set_wind_state(wind);
        let rules = cav_sim::materials::sway_rules(&mats);
        let inf_ref = rules.as_chunks::<2>().0.iter().fold(0.0f32, |m, pair| {
            m.max(crate::sway::SwayRule { row0: pair[0], row1: pair[1] }.max_amplitude_m())
        });
        via_set.set_visual_sway(wind, rules);

        assert_eq!(inf_sync.to_bits(), inf_ref.to_bits());
        assert_eq!(via_sync.sway_rules, via_set.sway_rules);
        assert_eq!(via_sync.sway_rules_hash, via_set.sway_rules_hash);
        assert_eq!(&*via_sync.sway_kinds, &*via_set.sway_kinds);

        // Steady frame hit preserves identical state.
        let epoch_before = via_sync.seal_cache_epoch;
        let inf_again = via_sync.sync_visual_sway_from_materials(&mats);
        assert_eq!(inf_again.to_bits(), inf_ref.to_bits());
        assert_eq!(via_sync.seal_cache_epoch, epoch_before);

        // Updating material sway amplitude updates rules & hash.
        mats[1].sway =
            Some(SwayRuleSpec { kind: SwayKind::Grass, amplitude_m: 0.45, ..SwayRuleSpec::oak_foliage() });
        let inf_updated = via_sync.sync_visual_sway_from_materials(&mats);
        assert!(inf_updated > inf_sync);
        assert!(via_sync.seal_cache_epoch > epoch_before);

        // Some -> None -> Some transition clears to rigid and restores sway identically.
        let saved_sway = mats[1].sway;
        mats[1].sway = None;
        let inf_rigid = via_sync.sync_visual_sway_from_materials(&mats);
        assert_eq!(inf_rigid, 0.0);
        assert!(via_sync.sway_rules.is_empty());
        assert_eq!(via_sync.sway_materials_hash, Some((false, 0)));
        mats[1].sway = saved_sway;
        let inf_restored = via_sync.sync_visual_sway_from_materials(&mats);
        assert_eq!(inf_restored.to_bits(), inf_updated.to_bits());

        // Interleaving `set_visual_sway` invalidates `sway_materials_hash` so `sync_visual_sway_from_materials`
        // re-establishes material rules cleanly instead of returning a stale cached amplitude.
        via_sync.set_visual_sway(wind, Vec::new());
        assert!(via_sync.sway_materials_hash.is_none());
        let inf_re_synced = via_sync.sync_visual_sway_from_materials(&mats);
        assert_eq!(inf_re_synced.to_bits(), inf_updated.to_bits());

        // Changing `set_surface_min_level` must mark `handover_evict_dirty` so stale surfaces evict
        // even without a `WorldFrame::revision` bump.
        via_sync.handover_evict_dirty = false;
        via_sync.set_surface_min_level(2);
        assert!(via_sync.handover_evict_dirty);
    }

    #[test]
    #[ignore = "a measurement: cargo test -p cav-render --release --lib opt_wave5_bench -- --ignored --nocapture"]
    fn opt_wave5_bench() {
        use cav_core::voxel::Leaf;
        let spec = cav_sim::dev::town();
        let sim_world = cav_sim::world::World::new(spec.world.as_ref().expect("town world"));
        let mut chunks = ChunkMap::new();
        for kz in -1..=1 {
            for ky in -18..=-12 {
                for kx in 9..=16 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Some(c) = sim_world.chunk(key).expect("voxelise") {
                        chunks.insert(
                            key,
                            Arc::new(ChunkCells { key, leaves: c.tree.leaves, palette: c.palette }),
                        );
                    }
                }
            }
        }
        // Pad up to ~512 chunks to mirror active town streaming resident set.
        for i in 0..384i64 {
            let key = ChunkKey::new(100 + (i % 16), (i / 16) % 16, i / 256);
            chunks.entry(key).or_insert_with(|| {
                Arc::new(ChunkCells {
                    key,
                    leaves: vec![Leaf { key: 0, level: 2, count: 1, material: 0 }],
                    palette: vec![0],
                })
            });
        }
        let mut frame = WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            glow: sim_world.glow.clone(),
            colour_rules: sim_world.colour_rules.clone(),
            world: 12345,
            chunks: Arc::new(chunks),
            revision: 1,
            ..WorldFrame::default()
        };
        let iters = 2_000u32;

        // 1. SunShadowWindows::sync_world_frame: baseline (revision = 0) vs fast-path (revision != 0).
        let mut ss_base = crate::sun_shadow::SunShadowWindows::new();
        let mut ss_fast = crate::sun_shadow::SunShadowWindows::new();
        let mut frame_zero = frame.clone();
        frame_zero.revision = 0;
        ss_base.sync_world_frame(&frame_zero, [0.0, 0.0, 0.0], 80.0, false);
        ss_fast.sync_world_frame(&frame, [0.0, 0.0, 0.0], 80.0, false);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            ss_base.sync_world_frame(&frame_zero, [0.1, 0.1, 0.0], 80.0, false);
        }
        let ss_base_ns = t0.elapsed().as_nanos() as f64 / f64::from(iters);
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            ss_fast.sync_world_frame(&frame, [0.1, 0.1, 0.0], 80.0, false);
        }
        let ss_fast_ns = t1.elapsed().as_nanos() as f64 / f64::from(iters);

        // 2. Per-frame occupancy + seal fingerprints (baseline) vs revision O(1) check.
        let t2 = std::time::Instant::now();
        let mut sink = 0u64;
        for _ in 0..iters {
            sink ^= occupancy_fingerprint(&frame.chunks, &frame.bricks);
            sink ^= glow_fingerprint(&frame.glow);
            sink ^= frame_seal_fingerprint(&frame);
        }
        let fp_base_ns = t2.elapsed().as_nanos() as f64 / f64::from(iters);

        // 3. Visual sway sync: baseline Vec alloc + canonicalize vs zero-alloc hash check (with active sway materials).
        let mut mats = spec.world.as_ref().unwrap().materials.clone();
        if let Some(m) = mats.first_mut() {
            m.sway = Some(cav_sim::materials::SwayRuleSpec::oak_foliage());
        }
        let mut wgpu_fast = WorldGpu::default();
        wgpu_fast.sync_visual_sway_from_materials(&mats);
        let t3 = std::time::Instant::now();
        for _ in 0..iters {
            let r = cav_sim::materials::sway_rules(&mats);
            let c = canonical_sway_rules(&r);
            sink ^= c.len() as u64;
        }
        let sway_base_ns = t3.elapsed().as_nanos() as f64 / f64::from(iters);
        let t4 = std::time::Instant::now();
        for _ in 0..iters {
            let inf = wgpu_fast.sync_visual_sway_from_materials(&mats);
            sink ^= u64::from(inf.to_bits());
        }
        let sway_fast_ns = t4.elapsed().as_nanos() as f64 / f64::from(iters);
        let _ = sink;
        frame.revision = 2;

        eprintln!(
            "OPT_WAVE5_BENCH chunks={} | sun_shadow_sync: base={ss_base_ns:.0}ns fast={ss_fast_ns:.0}ns ({:.1}x) | fingerprints_per_frame: {fp_base_ns:.0}ns->O(1) | sway_sync: base={sway_base_ns:.0}ns fast={sway_fast_ns:.0}ns ({:.1}x)",
            frame.chunks.len(),
            ss_base_ns / ss_fast_ns.max(1.0),
            sway_base_ns / sway_fast_ns.max(1.0),
        );
    }

    #[test]
    fn sway_and_ao_occ_y_optimizations_match_reference_bit_for_bit() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let sim_world = cav_sim::world::World::new(world_spec);
        let sway_kinds = sway_kinds_from_rules(&cav_sim::materials::sway_rules(&world_spec.materials));
        let mut checked_sway = 0usize;
        let mut checked_ao = 0usize;
        for kz in -1..=1 {
            for ky in -1..=1 {
                for kx in -1..=1 {
                    let key = ChunkKey::new(kx, ky, kz);
                    let Some(c) = sim_world.chunk(key).unwrap() else { continue };
                    let cells = ChunkCells::of(&c);
                    let nbs: [Option<ChunkCells>; 6] = std::array::from_fn(|face| {
                        let d = AROUND[face];
                        let nb = ChunkKey::new(
                            key.x + i64::from(d[0]),
                            key.y + i64::from(d[1]),
                            key.z + i64::from(d[2]),
                        );
                        sim_world.chunk(nb).unwrap().map(|nc| ChunkCells::of(&nc))
                    });
                    let nb_refs = nbs.each_ref().map(|o| o.as_ref());
                    let mut mesh = Mesh::default();
                    let mut sway = Vec::new();
                    mesh_with_world_sway_into(&cells, nb_refs, true, &sway_kinds, &mut mesh, &mut sway);
                    assert!(mesh.ao);
                    let padded = ao_mesh::Padded::new(&cells, nb_refs);
                    let has_sway = palette_has_sway(&cells.palette, &sway_kinds);
                    if has_sway {
                        checked_sway += 1;
                    }
                    checked_ao += 1;
                    for (qi, quad) in mesh.vertices.as_chunks::<4>().0.iter().enumerate() {
                        let face = usize::from(quad[0].attributes[0]);
                        let axis = face / 2;
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        let plane = i32::from(quad[0].cell[axis]) - i32::from(face % 2 == 1);
                        let a0 = i32::from(quad[0].cell[u]);
                        let b0 = i32::from(quad[0].cell[w_idx(u, v)]);
                        let mut cell_c = [0i32; 3];
                        cell_c[axis] = plane;
                        cell_c[u] = a0;
                        cell_c[v] = b0;
                        assert_eq!(
                            quad[0].attributes[3],
                            padded.face_ao(cell_c, face),
                            "AO mismatch on {key:?} face={face} quad={qi}"
                        );
                        if has_sway && sway[qi] != 0 {
                            assert_ne!(sway[qi] & 0x80, 0, "sway bit7 must be set on {key:?}");
                        }
                    }
                }
            }
        }
        assert!(checked_ao >= 6 && checked_sway >= 1, "checked_ao={checked_ao} checked_sway={checked_sway}");
    }

    const fn w_idx(_u: usize, v: usize) -> usize {
        v
    }

    #[test]
    fn mesher_web_dispatches_cancels_stale_and_handles_refusals() {
        use std::cell::RefCell;
        use std::collections::{BTreeMap, HashSet};
        use std::rc::Rc;

        struct MockRemote {
            next_ticket: RefCell<u64>,
            sent: RefCell<BTreeMap<u64, Vec<u8>>>,
            replies: RefCell<BTreeMap<u64, Vec<u8>>>,
            cancelled: RefCell<HashSet<u64>>,
            flushes: RefCell<usize>,
        }

        impl mesh_wire::Remote for MockRemote {
            fn send(&self, request: Vec<u8>) -> u64 {
                let mut t = self.next_ticket.borrow_mut();
                *t += 1;
                let ticket = *t;
                self.sent.borrow_mut().insert(ticket, request);
                ticket
            }

            fn flush(&self) {
                *self.flushes.borrow_mut() += 1;
            }

            fn take(&self, ticket: u64) -> Option<Vec<u8>> {
                self.replies.borrow_mut().remove(&ticket)
            }

            fn cancel(&self, ticket: u64) {
                self.cancelled.borrow_mut().insert(ticket);
                self.sent.borrow_mut().remove(&ticket);
                self.replies.borrow_mut().remove(&ticket);
            }

            fn workers(&self) -> usize {
                4
            }
        }

        let mock = Rc::new(MockRemote {
            next_ticket: RefCell::new(0),
            sent: RefCell::new(BTreeMap::new()),
            replies: RefCell::new(BTreeMap::new()),
            cancelled: RefCell::new(HashSet::new()),
            flushes: RefCell::new(0),
        });
        mesh_wire::install(Rc::clone(&mock) as _);

        let cells = Arc::new(ChunkCells {
            key: ChunkKey::new(0, 0, 0),
            leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
            palette: vec![0],
        });
        let cells_v2 = Arc::new(ChunkCells {
            key: ChunkKey::new(0, 0, 0),
            leaves: vec![cav_core::voxel::Leaf { key: 0, level: 3, count: 1, material: 0 }],
            palette: vec![0],
        });
        let skirts = [mesh_wire::NeighbourSkirt::Empty; 6];
        let sway: Arc<[SwayKind]> = Arc::from([]);

        let mut mesher = super::mesher_web_test::Mesher::new(1);
        assert_eq!(mesher.workers(), 4);

        // 1. Dispatch -> serve -> Ready bit-identical packed quads.
        let item0 = (0u8, ChunkKey::new(0, 0, 0));
        mesher.send(
            item0,
            Arc::clone(&cells),
            skirts,
            [false; 6],
            true,
            false,
            true,
            Arc::clone(&sway),
            cav_prof::context(),
        );
        assert!(mesher.in_flight.contains(&item0));
        let req0 = mock.sent.borrow_mut().remove(&1).expect("ticket 1 sent");
        mock.replies.borrow_mut().insert(1, mesh_wire::serve(&req0));
        let events = mesher.done();
        assert_eq!(*mock.flushes.borrow(), 1);
        assert!(!mesher.in_flight.contains(&item0));
        assert_eq!(events.len(), 1);
        match &events[0] {
            DoneEvent::Ready { item, data: ChunkMeshData::Packed { quads, ao }, .. } => {
                assert_eq!(*item, item0);
                assert!(*ao);
                let (m, s) = mesh_chunk_for_world(&cells, [None; 6], true, false, &sway);
                assert_eq!(*quads, pack_quads_with_sway(&m, &s));
            }
            _ => panic!("expected Ready packed mesh"),
        }

        // 2. Empty worker answer emits Refused carrying owning Arc, and WorldGpu clears refused caches on set_background(false).
        let item1 = (1u8, ChunkKey::new(1, 0, 0));
        mesher.send(
            item1,
            Arc::clone(&cells),
            skirts,
            [false; 6],
            true,
            false,
            true,
            Arc::clone(&sway),
            cav_prof::context(),
        );
        mock.replies.borrow_mut().insert(2, Vec::new());
        let refused_ev = mesher.done();
        assert!(!mesher.in_flight.contains(&item1));
        assert!(matches!(
            &refused_ev[..],
            [DoneEvent::Refused { item, cells: ev_cells, .. }] if *item == item1 && Arc::ptr_eq(ev_cells, &cells)
        ));

        let mut world_gpu = WorldGpu::default();
        world_gpu.refused_meshes.insert(ChunkKey::new(1, 0, 0), Arc::clone(&cells));
        assert!(
            world_gpu.refused_meshes.get(&ChunkKey::new(1, 0, 0)).is_some_and(|c| Arc::ptr_eq(c, &cells))
        );
        world_gpu.set_background(false);
        assert!(world_gpu.refused_meshes.is_empty());
        assert!(world_gpu.refused_bricks.is_empty());

        // 3. Superseding with stale check cancels ticket 3, and Drop cancels ticket 4.
        mesher.send(
            item1,
            Arc::clone(&cells_v2),
            skirts,
            [false; 6],
            true,
            false,
            true,
            Arc::clone(&sway),
            cav_prof::context(),
        );
        assert!(mesher.in_flight.contains(&item1));
        mesher.cancel_stale(item1, Some(&cells));
        assert!(mock.cancelled.borrow().contains(&3));
        assert!(!mesher.in_flight.contains(&item1));

        let item2 = (0u8, ChunkKey::new(2, 0, 0));
        mesher.send(
            item2,
            Arc::clone(&cells),
            skirts,
            [false; 6],
            true,
            false,
            true,
            Arc::clone(&sway),
            cav_prof::context(),
        );
        drop(mesher);
        assert!(mock.cancelled.borrow().contains(&4));
        mesh_wire::clear_remote();
    }

    #[test]
    #[ignore = "paired Wave 7 release CPU microbenchmark"]
    fn opt_wave7_bench() {
        for scene_name in ["alpine-valley", "aegean-village"] {
            let spec = cav_sim::load(scene_name).expect("scene");
            let world_spec = spec.world.as_ref().expect("world");
            let sim_world = cav_sim::world::World::new(world_spec);
            let sway_rules = cav_sim::materials::sway_rules(&world_spec.materials);
            let sway_kinds = sway_kinds_from_rules(&sway_rules);
            let mut chunks = ChunkMap::new();
            for kz in -1..=1 {
                for ky in -4..=4 {
                    for kx in -4..=4 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Ok(Some(c)) = sim_world.chunk(key) {
                            chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                        }
                    }
                }
            }
            let non_empty: Vec<ChunkKey> = chunks.keys().copied().collect();
            let sample = &non_empty[..non_empty.len().min(64)];
            let mut sway_chunks = 0usize;
            let mut total_quads = 0usize;
            let mut full_nb_bytes = 0usize;
            let mut skirt_req_bytes = 0usize;
            let mut packed_ans_bytes = 0usize;
            let mut raw_mesh_bytes = 0usize;

            let t_mesh = std::time::Instant::now();
            for &key in sample {
                let cells = &chunks[&key];
                if palette_has_sway(&cells.palette, &sway_kinds) {
                    sway_chunks += 1;
                }
                let nbs: [Option<&ChunkCells>; 6] = std::array::from_fn(|face| {
                    let d = AROUND[face];
                    let nb = ChunkKey::new(
                        key.x + i64::from(d[0]),
                        key.y + i64::from(d[1]),
                        key.z + i64::from(d[2]),
                    );
                    chunks.get(&nb).map(Arc::as_ref)
                });
                let (mesh, sway_bytes) = mesh_chunk_for_world(cells, nbs, true, false, &sway_kinds);
                let packed = pack_quads_with_sway(&mesh, &sway_bytes);
                total_quads += packed.len();
            }
            let mesh_ms = t_mesh.elapsed().as_secs_f64() * 1e3;

            let mut mesh_sway_ms = 0.0;
            let mut mesh_rigid_ms = 0.0;
            let mut reusable_mesh = Mesh::default();
            let mut reusable_sway = Vec::new();
            let t_reuse = std::time::Instant::now();
            for &key in sample {
                let cells = &chunks[&key];
                let nbs: [Option<&ChunkCells>; 6] = std::array::from_fn(|face| {
                    let d = AROUND[face];
                    let nb = ChunkKey::new(
                        key.x + i64::from(d[0]),
                        key.y + i64::from(d[1]),
                        key.z + i64::from(d[2]),
                    );
                    chunks.get(&nb).map(Arc::as_ref)
                });
                let t0 = std::time::Instant::now();
                mesh_with_world_sway_into(
                    cells,
                    nbs,
                    true,
                    &sway_kinds,
                    &mut reusable_mesh,
                    &mut reusable_sway,
                );
                let packed = pack_quads_with_sway(&reusable_mesh, &reusable_sway);
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                if palette_has_sway(&cells.palette, &sway_kinds) {
                    mesh_sway_ms += dt;
                } else {
                    mesh_rigid_ms += dt;
                }
                raw_mesh_bytes += reusable_mesh.vertices.len() * size_of::<ChunkVertex>()
                    + reusable_mesh.indices.len() * size_of::<u32>()
                    + reusable_sway.len();
                packed_ans_bytes += 7 + packed.len() * 8;
            }
            let reusable_ms = t_reuse.elapsed().as_secs_f64() * 1e3;

            let mut coarse_cache = cav_core::voxel::coarse::CoarseCache::new();
            let mut bricks = Vec::new();
            for kz in -1..=0 {
                for ky in -2..=1 {
                    for kx in -2..=1 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Ok(Some(cb)) = sim_world.coarse_brick(1, key, &mut coarse_cache)
                            && let Some(b) = cb.to_brick()
                        {
                            bricks.push(b);
                        }
                    }
                }
            }
            let t_brick = std::time::Instant::now();
            let mut brick_quads = 0usize;
            for b in &bricks {
                let eff = b.effective_cells();
                mesh_with_world_sway_into(
                    &eff,
                    [None; 6],
                    true,
                    &sway_kinds,
                    &mut reusable_mesh,
                    &mut reusable_sway,
                );
                let _ = pack_quads_with_sway(&reusable_mesh, &reusable_sway);
                brick_quads += reusable_mesh.indices.len() / 6;
            }
            let brick_ms = t_brick.elapsed().as_secs_f64() * 1e3;

            // Measure full wire codec round-trip (encode with 1-voxel skirts -> serve -> decode).
            let mut total_req_bytes = 0usize;
            let mut wire_quads = 0usize;
            let t_wire = std::time::Instant::now();
            for &key in sample {
                let cells = &chunks[&key];
                let nbs: [Option<&ChunkCells>; 6] = std::array::from_fn(|face| {
                    let d = AROUND[face];
                    let nb = ChunkKey::new(
                        key.x + i64::from(d[0]),
                        key.y + i64::from(d[1]),
                        key.z + i64::from(d[2]),
                    );
                    chunks.get(&nb).map(Arc::as_ref)
                });
                let need_rigid = palette_has_sway(&cells.palette, &sway_kinds);
                let skirts = std::array::from_fn(|face| {
                    mesh_wire::NeighbourSkirt::from_cells(nbs[face], face, &sway_kinds, need_rigid)
                });
                let req = mesh_wire::encode_request(cells, &skirts, true, false, &sway_kinds);
                let ans = mesh_wire::serve(&req);
                let dec = mesh_wire::decode_answer(&ans).unwrap().unwrap();
                total_req_bytes += req.len();
                let own_approx = 30 + cells.palette.len() + cells.leaves.len() * 7;
                skirt_req_bytes += req.len().saturating_sub(own_approx + sway_kinds.len() + 5);
                full_nb_bytes +=
                    nbs.iter().flatten().map(|c| 30 + c.palette.len() + c.leaves.len() * 7).sum::<usize>();
                wire_quads += dec.quads.len();
            }
            assert_eq!(wire_quads, total_quads, "{scene_name}: wire quad count mismatch");
            let wire_ms = t_wire.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "OPT_WAVE7_BENCH {scene_name}: sample={} (sway={sway_chunks}) quads={total_quads} | mesh+pack={mesh_ms:.2}ms ({:.3}ms/chunk; reusable={reusable_ms:.2}ms; sway={mesh_sway_ms:.2}ms rigid={mesh_rigid_ms:.2}ms) | bricks={} ({brick_quads} quads, {brick_ms:.2}ms) | wire_rt={wire_ms:.2}ms | nb_wire: full={full_nb_bytes}B skirt={skirt_req_bytes}B ({:.1}x) | ans_wire: raw={raw_mesh_bytes}B packed={packed_ans_bytes}B ({:.1}x) | avg_req={}B",
                sample.len(),
                mesh_ms / sample.len().max(1) as f64,
                bricks.len(),
                full_nb_bytes as f64 / skirt_req_bytes.max(1) as f64,
                raw_mesh_bytes as f64 / packed_ans_bytes.max(1) as f64,
                total_req_bytes / sample.len().max(1),
            );
        }
    }

    #[test]
    fn world_frame_cow_snapshot_preserves_shadow_occupancy_across_mutations() {
        let k0 = ChunkKey::new(0, 0, 0);
        let k1 = ChunkKey::new(1, 0, 0);
        let mut frame = WorldFrame { world: 42, revision: 1, ..Default::default() };
        frame.chunks_mut().insert(
            k0,
            Arc::new(ChunkCells {
                key: k0,
                leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
                palette: vec![0],
            }),
        );
        frame.bricks_mut().insert((1, k0), Arc::new(Brick::empty(1, k0)));

        // ShadowOccupancy takes an O(1) Arc snapshot.
        let snap = Arc::new(ShadowOccupancy::new(Arc::clone(&frame.chunks), Arc::clone(&frame.bricks)));
        assert!(Arc::ptr_eq(&snap.chunks, &frame.chunks));
        assert!(Arc::ptr_eq(&snap.bricks, &frame.bricks));

        // Streaming arrives with a new chunk/brick: `Arc::make_mut` splits CoW without mutating `snap`.
        frame.chunks_mut().insert(
            k1,
            Arc::new(ChunkCells {
                key: k1,
                leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
                palette: vec![0],
            }),
        );
        frame.bricks_mut().insert((2, k1), Arc::new(Brick::empty(2, k1)));
        frame.revision = 2;

        assert!(!Arc::ptr_eq(&snap.chunks, &frame.chunks));
        assert!(!Arc::ptr_eq(&snap.bricks, &frame.bricks));
        assert_eq!(snap.chunks.len(), 1);
        assert_eq!(snap.bricks.len(), 1);
        assert_eq!(frame.chunks.len(), 2);
        assert_eq!(frame.bricks.len(), 2);
    }

    #[test]
    #[ignore = "paired Wave 8C release CPU microbenchmark"]
    fn opt_wave8c_bench_shadow_occupancy_snapshot() {
        for scene_name in ["alpine-valley", "aegean-village"] {
            let spec = cav_sim::load(scene_name).expect("scene");
            let world_spec = spec.world.as_ref().expect("world");
            let sim_world = cav_sim::world::World::new(world_spec);
            let mut chunks = ChunkMap::new();
            for kz in -1..=1 {
                for ky in -4..=4 {
                    for kx in -4..=4 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Ok(Some(c)) = sim_world.chunk(key) {
                            chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                        }
                    }
                }
            }
            let mut bricks = BrickMap::new();
            for lvl in 1u8..=3 {
                for kz in -1..=1 {
                    for ky in -2..=2 {
                        for kx in -2..=2 {
                            let key = ChunkKey::new(kx, ky, kz);
                            if let Some(b) = sim_world.brick(lvl, key) {
                                bricks.insert((lvl, key), Arc::new(b));
                            }
                        }
                    }
                }
            }
            let frame = WorldFrame {
                chunks: Arc::new(chunks),
                bricks: Arc::new(bricks),
                world: world_spec.hash(),
                revision: 1,
                ..Default::default()
            };
            let iters = 500usize;
            let t0 = std::time::Instant::now();
            let mut sink = 0usize;
            for _ in 0..iters {
                let snap =
                    Arc::new(ShadowOccupancy::new(Arc::clone(&frame.chunks), Arc::clone(&frame.bricks)));
                sink ^= snap.chunks.len() + snap.bricks.len();
                std::hint::black_box(&snap);
            }
            let total_us = t0.elapsed().as_nanos() as f64 / 1e3;
            eprintln!(
                "OPT_WAVE8C_SHADOW_OCC scene={scene_name} chunks={} bricks={} iters={iters} sink={sink} \
                 total_us={total_us:.1} mean_us={:.3}",
                frame.chunks.len(),
                frame.bricks.len(),
                total_us / iters as f64
            );
        }
    }

    #[test]
    fn auto_light_streaming_arrival_skips_emitter_tree_rebuild_while_edit_updates_it() {
        let mut stone = cav_sim::world::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut lamp = cav_sim::world::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow = Some(cav_sim::GlowSpec {
            colour: "#ffb84d".into(),
            radiance: 20.0,
            mode: cav_sim::GlowMode::Surface,
        });
        let world_spec = cav_sim::world::WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![stone, lamp],
            pieces: vec![
                // Emitter in chunk (0, 0, 0) near the +x boundary.
                cav_sim::world::PieceSpec {
                    label: "lamp".into(),
                    material: 1,
                    kind: cav_sim::world::PieceKind::Box { centre: [15.0, 2.0, 2.0], size: [1.0, 1.0, 1.0] },
                },
                // Stone wall in chunk (1, 0, 0) within r_cut of the lamp.
                cav_sim::world::PieceSpec {
                    label: "wall".into(),
                    material: 0,
                    kind: cav_sim::world::PieceKind::Box { centre: [18.0, 2.0, 2.0], size: [1.0, 2.0, 2.0] },
                },
                // Distant stone pillar in chunk (4, 0, 0) to test streaming eviction.
                cav_sim::world::PieceSpec {
                    label: "pillar".into(),
                    material: 0,
                    kind: cav_sim::world::PieceKind::Box { centre: [66.0, 2.0, 2.0], size: [1.0, 2.0, 2.0] },
                },
            ],
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let sim_world = cav_sim::world::World::new(&world_spec);
        let mut params = cav_sim::world::light::LightParams::new(world_spec.pitch, world_spec.origin);
        params.epsilon = 0.5;
        params.max_nodes = 256;
        params.strata = 1;

        // 1. Web Remote full-world initial build (`sim_world == None`, `full_world_tree == true`).
        let frame0 = WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            glow: sim_world.glow.clone(),
            world: world_spec.hash(),
            revision: 1,
            ..Default::default()
        };
        let (full_tree, _) =
            sim_world.build_flat_light_and_tree(params, Some(&frame0.chunks)).unwrap().unwrap();
        let mut cpu = AutoLightCpu {
            occ: Arc::new(std::sync::RwLock::new(Arc::new(ShadowOccupancy::default()))),
            occ_print: occupancy_fingerprint(&frame0.chunks, &frame0.bricks),
            last_occ_ptrs: None,
            glow_print: glow_fingerprint(&frame0.glow),
            spec_key: world_spec.full_spec_hash(),
            last_spec: Some(Box::new(world_spec.clone())),
            known_empty_l0: empty_l0_keys(&frame0.empty),
            empty_l0_journal_state: None,
            full_world_tree: true,
            last_frame_rev: Some((frame0.world, frame0.revision)),
            sim_world: None,
            emitter_tree: full_tree.clone(),
            light_params: params,
        };

        // 1a. Pure streaming arrival of emitter chunk (0,0,0), emitter-adjacent wall (1,0,0), and distant (4,0,0):
        // must NOT trigger World::new / emitter_tree.update_chunks (`sim_world` remains None),
        // while updating occupancy and producing `r_cut`-bounded `light_boxes`.
        let k_lamp = ChunkKey::new(0, 0, 0);
        let k_wall = ChunkKey::new(1, 0, 0);
        let k_far = ChunkKey::new(4, 0, 0);
        let mut frame1 = frame0.clone();
        for k in [k_lamp, k_wall, k_far] {
            let c = sim_world.chunk(k).unwrap().expect("non-empty chunk");
            frame1.chunks_mut().insert(k, Arc::new(ChunkCells::of(&c)));
        }
        frame1.revision = 2;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame1);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&world_spec, &frame1, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                boxes,
                light_boxes,
                next_snapshot,
                has_interactive_chunk_edit,
                need_emitter_update,
                updated_flat,
            } => {
                assert_eq!(boxes.len(), 3);
                assert!(
                    !light_boxes.is_empty(),
                    "streaming arrival near emitter must invalidate light_boxes"
                );
                assert!(!has_interactive_chunk_edit, "pure streaming arrival must not look like an edit");
                assert!(!need_emitter_update, "full_world_tree streaming arrival must skip emitter rebuild");
                assert!(updated_flat.is_none(), "must not rebuild FlatLight on pure streaming arrival");
                assert!(next_snapshot.chunks.contains_key(&k_wall));
            }
            _ => panic!("expected Boxes on streaming arrival"),
        }
        assert!(cpu.sim_world.is_none(), "streaming arrival must never construct World::new on main thread");
        assert_eq!(cpu.emitter_tree, full_tree);

        // 1b. Camera-move streaming eviction of distant chunk (4,0,0) (not in `frame.empty`):
        // must NOT trigger `has_interactive_chunk_edit` or `need_emitter_update`.
        let mut frame2 = frame1.clone();
        frame2.chunks_mut().remove(&k_far);
        frame2.revision = 3;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame2);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&world_spec, &frame2, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit, need_emitter_update, updated_flat, ..
            } => {
                assert!(!has_interactive_chunk_edit, "streaming eviction must not trigger edit fade");
                assert!(!need_emitter_update, "streaming eviction must not rebuild emitter tree");
                assert!(updated_flat.is_none());
            }
            _ => panic!("expected Boxes on streaming eviction"),
        }
        assert!(cpu.sim_world.is_none(), "streaming eviction must keep sim_world None");

        // 1c. Interactive edit replacing resident chunk `k_wall` with a glowing block in a new Arc<ChunkCells>:
        // MUST set `has_interactive_chunk_edit == true`, `need_emitter_update == true`, and update `emitter_tree`.
        let mut frame3 = frame2.clone();
        let edited_cells = Arc::new(ChunkCells {
            key: k_wall,
            leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
            palette: vec![1],
        });
        frame3.chunks_mut().insert(k_wall, edited_cells);
        frame3.revision = 4;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame3);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&world_spec, &frame3, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit,
                need_emitter_update,
                updated_flat,
                light_boxes,
                ..
            } => {
                assert!(has_interactive_chunk_edit, "modifying a resident chunk Arc is an interactive edit");
                assert!(need_emitter_update, "interactive chunk edit must update emitter_tree");
                assert!(updated_flat.is_some(), "interactive emitter edit must emit updated FlatLight");
                assert!(!light_boxes.is_empty());
            }
            _ => panic!("expected Boxes on interactive chunk edit"),
        }
        assert!(
            cpu.emitter_tree.get(cav_sim::world::octree::NodeKey::chunk(k_wall)).is_some(),
            "emitter_tree must now include the newly placed glowing block in k_wall"
        );

        // 1d. Interactive carve of resident chunk `k_wall` to `frame.empty`:
        // MUST set `has_interactive_chunk_edit == true` and `need_emitter_update == true`.
        let mut frame4 = frame3.clone();
        frame4.chunks_mut().remove(&k_wall);
        frame4.empty.insert((0, k_wall));
        frame4.revision = 5;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame4);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&world_spec, &frame4, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit, need_emitter_update, updated_flat, ..
            } => {
                assert!(has_interactive_chunk_edit, "carving resident chunk to frame.empty is an edit");
                assert!(need_emitter_update);
                assert!(updated_flat.is_some());
            }
            _ => panic!("expected Boxes on carve to empty"),
        }
        assert!(
            cpu.emitter_tree.get(cav_sim::world::octree::NodeKey::chunk(k_wall)).is_none(),
            "carving k_wall to empty must remove its emitter summary from emitter_tree"
        );
        assert!(cpu.known_empty_l0.contains(&k_wall));

        // 1d-bis. Symmetric edit: placing a glowing block back into `k_wall` (previously `frame.empty`)
        // with unchanged `world_spec` MUST count as an interactive edit (`need_emitter_update == true`).
        let mut frame4_place = frame4.clone();
        frame4_place.empty.remove(&(0, k_wall));
        frame4_place.chunks_mut().insert(
            k_wall,
            Arc::new(ChunkCells {
                key: k_wall,
                leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
                palette: vec![1],
            }),
        );
        frame4_place.revision = 6;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame4_place);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&world_spec, &frame4_place, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit, need_emitter_update, updated_flat, ..
            } => {
                assert!(
                    has_interactive_chunk_edit,
                    "placing a block into a previously empty chunk must count as an interactive edit"
                );
                assert!(need_emitter_update);
                assert!(updated_flat.is_some());
            }
            _ => panic!("expected Boxes on empty -> resident edit"),
        }
        assert!(
            cpu.emitter_tree.get(cav_sim::world::octree::NodeKey::chunk(k_wall)).is_some(),
            "placing back into k_wall must restore its emitter summary in emitter_tree"
        );
        assert!(!cpu.known_empty_l0.contains(&k_wall));

        // 1e. Distant non-emitter spec edit (`emitter_dirty_chunks.is_empty()`):
        // must update `spec_key`/`last_spec` without constructing `World::new` or flashing `RelightFade`.
        let mut non_emitter_spec = world_spec.clone();
        non_emitter_spec.pieces.push(cav_sim::world::PieceSpec {
            label: "far_stone".into(),
            material: 0,
            kind: cav_sim::world::PieceKind::Box { centre: [160.0, 2.0, 2.0], size: [1.0, 1.0, 1.0] },
        });
        let k_far_stone = ChunkKey::new(10, 0, 0);
        let mut frame4_far = frame4_place.clone();
        frame4_far.chunks_mut().insert(
            k_far_stone,
            Arc::new(ChunkCells {
                key: k_far_stone,
                leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
                palette: vec![0],
            }),
        );
        frame4_far.revision = 7;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame4_far);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&non_emitter_spec, &frame4_far, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit, need_emitter_update, updated_flat, ..
            } => {
                assert!(
                    !has_interactive_chunk_edit,
                    "spec edit with no emitter update and no chunk edit must not trigger RelightFade"
                );
                assert!(need_emitter_update);
                assert!(updated_flat.is_none());
            }
            _ => panic!("expected Boxes on distant spec edit"),
        }
        assert_eq!(cpu.spec_key, non_emitter_spec.full_spec_hash());
        assert_eq!(cpu.last_spec.as_deref(), Some(&non_emitter_spec));
        assert!(cpu.sim_world.is_none(), "distant non-emitter spec edit must not build World::new");

        // 1f. Spec edit (`world_spec.full_spec_hash() != cpu.spec_key`) on a previously unstreamed chunk:
        // MUST set `has_interactive_chunk_edit == true` and `need_emitter_update == true`.
        let mut edited_spec = non_emitter_spec.clone();
        edited_spec.pieces.push(cav_sim::world::PieceSpec {
            label: "new_lamp".into(),
            material: 1,
            kind: cav_sim::world::PieceKind::Box { centre: [34.0, 2.0, 2.0], size: [1.0, 1.0, 1.0] },
        });
        let k_new_lamp = ChunkKey::new(2, 0, 0);
        let mut frame5 = frame4_far.clone();
        frame5.chunks_mut().insert(
            k_new_lamp,
            Arc::new(ChunkCells {
                key: k_new_lamp,
                leaves: vec![cav_core::voxel::Leaf { key: 0, level: 2, count: 1, material: 0 }],
                palette: vec![1],
            }),
        );
        frame5.revision = 8;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame5);
        assert!(occ_changed && !glow_changed);
        match cpu.update_occupancy(&edited_spec, &frame5, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit, need_emitter_update, updated_flat, ..
            } => {
                assert!(
                    has_interactive_chunk_edit,
                    "world_spec change updating emitters must count as an edit"
                );
                assert!(need_emitter_update);
                assert!(updated_flat.is_some());
            }
            _ => panic!("expected Boxes on spec edit"),
        }
        assert_eq!(cpu.spec_key, edited_spec.full_spec_hash());

        // 2. Resident-only fallback mode (`full_world_tree == false`, e.g. Node.js without Web Workers):
        // arriving glowing chunk `k_lamp` MUST trigger `need_emitter_update == true` and add `k_lamp`.
        let mut spec_stone_only = world_spec.clone();
        spec_stone_only.pieces.truncate(2);
        let mut resident_cpu = AutoLightCpu {
            occ: Arc::new(std::sync::RwLock::new(Arc::new(ShadowOccupancy::default()))),
            occ_print: occupancy_fingerprint(&frame0.chunks, &frame0.bricks),
            last_occ_ptrs: None,
            glow_print: glow_fingerprint(&frame0.glow),
            spec_key: spec_stone_only.full_spec_hash(),
            last_spec: Some(Box::new(spec_stone_only.clone())),
            known_empty_l0: empty_l0_keys(&frame0.empty),
            empty_l0_journal_state: None,
            full_world_tree: false,
            last_frame_rev: Some((frame0.world, frame0.revision)),
            sim_world: None,
            emitter_tree: cav_sim::world::emitters::EmitterTree::default(),
            light_params: params,
        };
        let mut frame_res = frame0.clone();
        let lamp_cells = Arc::new(ChunkCells::of(&sim_world.chunk(k_lamp).unwrap().unwrap()));
        frame_res.chunks_mut().insert(k_lamp, lamp_cells);
        frame_res.revision = 2;
        let (occ_changed, glow_changed, now_print, _) = resident_cpu.check_frame_changes(&frame_res);
        assert!(occ_changed && !glow_changed);
        match resident_cpu.update_occupancy(&spec_stone_only, &frame_res, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes {
                has_interactive_chunk_edit, need_emitter_update, updated_flat, ..
            } => {
                assert!(!has_interactive_chunk_edit, "resident-only chunk arrival is still not an edit");
                assert!(need_emitter_update, "resident-only mode must incrementally update emitter_tree");
                assert!(updated_flat.is_some());
            }
            _ => panic!("expected Boxes in resident-only mode"),
        }
        assert!(
            resident_cpu.emitter_tree.get(cav_sim::world::octree::NodeKey::chunk(k_lamp)).is_some(),
            "resident-only mode must add newly arrived glowing chunk to emitter_tree"
        );
    }

    #[test]
    #[ignore = "paired Wave 8E release CPU microbenchmark"]
    fn opt_wave8e_bench_autolight_stream_arrival() {
        for scene_name in ["alpine-valley", "aegean-village"] {
            let spec = cav_sim::load(scene_name).expect("scene");
            let world_spec = spec.world.as_ref().expect("world");
            let sim_world = Arc::new(cav_sim::world::World::new(world_spec));
            let mut params = cav_sim::world::light::LightParams::new(world_spec.pitch, world_spec.origin);
            params.epsilon = 0.5;
            params.max_nodes = 256;
            params.strata = 1;

            let mut all_chunks = ChunkMap::new();
            for kz in -1..=1 {
                for ky in -3..=3 {
                    for kx in -3..=3 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Ok(Some(c)) = sim_world.chunk(key) {
                            all_chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                        }
                    }
                }
            }
            let emitter_chunks = sim_world.emitter_chunks();
            let mut found_arrival = None;
            'find_arrival: for &ek in &emitter_chunks {
                for d in [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] {
                    let cand = ChunkKey::new(ek.x + d[0], ek.y + d[1], ek.z + d[2]);
                    if let Ok(Some(c)) = sim_world.chunk(cand) {
                        let cells = ChunkCells::of(&c);
                        if !cells.leaves.is_empty() {
                            found_arrival = Some((cand, Arc::new(cells)));
                            break 'find_arrival;
                        }
                    }
                }
            }
            let (arrival_key, arrival_cells) = found_arrival.expect("non-empty emitter-adjacent chunk");
            let mut base_chunks = all_chunks.clone();
            base_chunks.remove(&arrival_key);
            for d in [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] {
                base_chunks.remove(&ChunkKey::new(
                    arrival_key.x + d[0],
                    arrival_key.y + d[1],
                    arrival_key.z + d[2],
                ));
            }
            let (full_tree, _) =
                sim_world.build_flat_light_and_tree(params, Some(&base_chunks)).unwrap().unwrap();
            let base_frame = WorldFrame {
                grid: Some(sim_world.grid),
                colours: sim_world.colours.clone(),
                glow: sim_world.glow.clone(),
                world: world_spec.hash(),
                chunks: Arc::new(base_chunks),
                revision: 1,
                ..Default::default()
            };
            let mut arrival_frame = base_frame.clone();
            arrival_frame.chunks_mut().insert(arrival_key, Arc::clone(&arrival_cells));
            arrival_frame.revision = 2;

            // BEFORE (`b6339f5c` behaviour on Web Remote: `sim_world == None` + `emitter_tree.update_chunks` on arrival):
            let before_iters = 5usize;
            let mut before_total_ms = 0.0;
            for _ in 0..before_iters {
                let mut cpu = AutoLightCpu {
                    occ: Arc::new(std::sync::RwLock::new(Arc::new(ShadowOccupancy::new(
                        Arc::clone(&base_frame.chunks),
                        Arc::clone(&base_frame.bricks),
                    )))),
                    occ_print: occupancy_fingerprint(&base_frame.chunks, &base_frame.bricks),
                    last_occ_ptrs: None,
                    glow_print: glow_fingerprint(&base_frame.glow),
                    spec_key: world_spec.full_spec_hash(),
                    last_spec: Some(Box::new(world_spec.clone())),
                    known_empty_l0: empty_l0_keys(&base_frame.empty),
                    empty_l0_journal_state: None,
                    full_world_tree: false, // simulates pre-fix unconditional emitter update
                    last_frame_rev: Some((base_frame.world, base_frame.revision)),
                    sim_world: None,
                    emitter_tree: full_tree.clone(),
                    light_params: params,
                };
                let t0 = std::time::Instant::now();
                let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&arrival_frame);
                assert!(occ_changed && !glow_changed);
                let step = cpu.update_occupancy(world_spec, &arrival_frame, now_print, glow_changed, 4);
                assert!(matches!(step, AutoLightOccStep::Boxes { need_emitter_update: true, .. }));
                before_total_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
            let before_mean_ms = before_total_ms / before_iters as f64;

            // AFTER (`full_world_tree: true` skips `World::new` + `emitter_tree.update_chunks`):
            let after_iters = 200usize;
            let mut after_total_us = 0.0;
            for _ in 0..after_iters {
                let mut cpu = AutoLightCpu {
                    occ: Arc::new(std::sync::RwLock::new(Arc::new(ShadowOccupancy::new(
                        Arc::clone(&base_frame.chunks),
                        Arc::clone(&base_frame.bricks),
                    )))),
                    occ_print: occupancy_fingerprint(&base_frame.chunks, &base_frame.bricks),
                    last_occ_ptrs: None,
                    glow_print: glow_fingerprint(&base_frame.glow),
                    spec_key: world_spec.full_spec_hash(),
                    last_spec: Some(Box::new(world_spec.clone())),
                    known_empty_l0: empty_l0_keys(&base_frame.empty),
                    empty_l0_journal_state: None,
                    full_world_tree: true,
                    last_frame_rev: Some((base_frame.world, base_frame.revision)),
                    sim_world: None,
                    emitter_tree: full_tree.clone(),
                    light_params: params,
                };
                let t0 = std::time::Instant::now();
                let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&arrival_frame);
                assert!(occ_changed && !glow_changed);
                let step = cpu.update_occupancy(world_spec, &arrival_frame, now_print, glow_changed, 4);
                assert!(matches!(step, AutoLightOccStep::Boxes { need_emitter_update: false, .. }));
                after_total_us += t0.elapsed().as_nanos() as f64 / 1e3;
            }
            let after_mean_us = after_total_us / after_iters as f64;

            // Also measure `ShadowWindows` occupancy update cost for a 64-box batch
            // (up to 48 L0 chunks + up to 16 coarse bricks): BEFORE (per-box `collect_solid_voxels_from_maps`)
            // vs AFTER (`update_shadow_windows_boxes_direct` coalesced + `fill_shadow_block_grid_from_maps`).
            let mut batch_chunks = ChunkMap::new();
            for (k, c) in arrival_frame.chunks.iter().take(48) {
                batch_chunks.insert(*k, Arc::clone(c));
            }
            let mut bricks = BrickMap::new();
            for lvl in 1u8..=4 {
                for kz in -1..=0 {
                    for ky in -1..=0 {
                        for kx in -1..=0 {
                            let key = ChunkKey::new(kx, ky, kz);
                            if let Some(b) = sim_world.brick(lvl, key)
                                && bricks.len() < 16
                            {
                                bricks.insert((lvl, key), Arc::new(b));
                            }
                        }
                    }
                }
            }
            let prev_occ = ShadowOccupancy::default();
            let boxes =
                diff_occupancy_voxel_boxes(&prev_occ, &batch_chunks, &bricks, 64).expect("<= 64 boxes");
            let shifts = [0u32, 1, 4];
            let mut win_before = crate::light_shadow::ShadowWindows::with_levels(shifts);
            let mut win_after = crate::light_shadow::ShadowWindows::with_levels(shifts);
            for k in 0..crate::light_volume::LEVELS {
                let b = crate::light_volume::Box3 { lo: [-32, -32, -32], hi: [32, 32, 32] };
                win_before.sync_box_with(k, b, |_, _| {});
                win_after.sync_box_with(k, b, |_, _| {});
            }
            let t_win_before = std::time::Instant::now();
            let mut marked = 0usize;
            for (k, &block_shift) in shifts.iter().enumerate() {
                let Some(win_box) = win_before.resident(k) else { continue };
                for &(vlo, vhi) in &boxes {
                    let blo = vlo.map(|c| c >> block_shift);
                    let bhi = vhi.map(|c| (c.saturating_sub(1) >> block_shift).saturating_add(1));
                    if let Some(b) = (crate::light_volume::Box3 { lo: blo, hi: bhi }).intersect(&win_box) {
                        let grid = win_before.grid_mut_dirty(k);
                        grid.clear_box(b.lo, b.hi);
                        let r_vlo = b.lo.map(|x| x << block_shift);
                        let r_vhi = b.hi.map(|x| x << block_shift);
                        for v in collect_solid_voxels_from_maps(&batch_chunks, &bricks, r_vlo, r_vhi) {
                            grid.mark_voxel(v);
                            marked += 1;
                        }
                    }
                }
            }
            let win_before_ms = t_win_before.elapsed().as_secs_f64() * 1e3;

            let t_win_after = std::time::Instant::now();
            crate::light_volume::update_shadow_windows_boxes_direct(
                &mut win_after,
                shifts,
                &boxes,
                |block_shift, b, grid| {
                    fill_shadow_block_grid_from_maps(&batch_chunks, &bricks, block_shift, b, grid);
                },
            );
            let win_after_ms = t_win_after.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "OPT_WAVE8E_BENCH {scene_name}: before_mean={before_mean_ms:.2}ms | after_mean={after_mean_us:.1}us ({:.1}x) | shadow_windows({} boxes, marked={marked}): before={win_before_ms:.2}ms after={win_after_ms:.2}ms ({:.1}x)",
                (before_mean_ms * 1000.0) / after_mean_us.max(0.001),
                boxes.len(),
                win_before_ms / win_after_ms.max(0.001),
            );
        }
    }

    #[test]
    fn shadow_block_grid_direct_fill_matches_collect_solid_voxels_bit_for_bit() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let sim_world = cav_sim::world::World::new(world_spec);
        let mut chunks = ChunkMap::new();
        for kz in -1..=0 {
            for ky in -1..=0 {
                for kx in -1..=0 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Ok(Some(c)) = sim_world.chunk(key) {
                        chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                    }
                }
            }
        }
        // Leave chunk (0, 0, -1) absent from `chunks` so coarse bricks covering it are partially uncovered.
        chunks.remove(&ChunkKey::new(0, 0, -1));
        let mut bricks = BrickMap::new();
        for lvl in 1u8..=3 {
            for kz in -1..=0 {
                for ky in -1..=0 {
                    for kx in -1..=0 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Some(b) = sim_world.brick(lvl, key) {
                            bricks.insert((lvl, key), Arc::new(b));
                        }
                    }
                }
            }
        }
        // (a) Unaligned negative/positive bounds clipping mid-leaf and mid-brick-cell across all shifts
        // (0, 1, 2, 3, and MAX_OUTER_SHIFT=5), including uncovered coarse bricks at shifts 0 & 1.
        for block_shift in [0u32, 1, 2, 3, crate::light_volume::MAX_OUTER_SHIFT] {
            let block_box = match block_shift {
                0 | 1 => crate::light_volume::Box3 { lo: [-13, -7, -15], hi: [19, 11, 9] },
                2 | 3 => crate::light_volume::Box3 { lo: [-7, -5, -9], hi: [9, 7, 5] },
                _ => crate::light_volume::Box3 { lo: [-3, -1, -2], hi: [2, 2, 1] },
            };
            let r_vlo = block_box.lo.map(|x| x << block_shift);
            let r_vhi = block_box.hi.map(|x| x << block_shift);

            let voxels = collect_solid_voxels_from_maps(&chunks, &bricks, r_vlo, r_vhi);
            assert!(voxels.len() < MAX_SHADOW_VOXELS, "reference must not hit MAX_SHADOW_VOXELS cap");
            let mut grid_ref = cav_sim::world::light::shadow::BlockGrid::new(block_shift);
            for v in voxels {
                grid_ref.mark_voxel(v);
            }

            let mut grid_direct = cav_sim::world::light::shadow::BlockGrid::new(block_shift);
            fill_shadow_block_grid_from_maps(&chunks, &bricks, block_shift, block_box, &mut grid_direct);

            assert_eq!(
                grid_direct.words(),
                grid_ref.words(),
                "direct fill must match collect_solid_voxels_from_maps bit-for-bit at block_shift={block_shift}"
            );
            assert_eq!(
                grid_direct.dirty_z(),
                grid_ref.dirty_z(),
                "direct fill dirty_z must match at block_shift={block_shift}"
            );
        }

        // (b) Toroidal wrap + clear_box over pre-existing solid bits via `update_shadow_windows_boxes_direct`
        // + `coalesce_overlapping_boxes` vs uncoalesced per-box `collect_solid_voxels_from_maps` + `mark_voxel`.
        let shifts = [0u32, 1, crate::light_volume::MAX_OUTER_SHIFT];
        let mut win_ref = crate::light_shadow::ShadowWindows::with_levels(shifts);
        let mut win_direct = crate::light_shadow::ShadowWindows::with_levels(shifts);
        // Place the 256-wide toroidal window across the 0 / 256 wrap boundary (`[-16..16)` wraps `240..256, 0..16`).
        let wrap_window = crate::light_volume::Box3 { lo: [-16, -16, -16], hi: [16, 16, 16] };
        for k in 0..crate::light_volume::LEVELS {
            win_ref.sync_box_with(k, wrap_window, |grid, _| {
                grid.set_box([-15, -13, -15], [13, 11, 9]);
            });
            win_direct.sync_box_with(k, wrap_window, |grid, _| {
                grid.set_box([-15, -13, -15], [13, 11, 9]);
            });
            win_ref.clean(k);
            win_direct.clean(k);
        }
        // Overlapping voxel boxes spanning negative and positive coords (crossing toroidal wrap seam at 0).
        let overlapping_boxes: Vec<([i64; 3], [i64; 3])> =
            vec![([-15, -13, -15], [13, 11, 9]), ([-7, -5, -11], [13, 11, 9]), ([-15, -13, -15], [0, 0, 0])];
        for (k, &block_shift) in shifts.iter().enumerate() {
            let win_box = win_ref.resident(k).expect("resident window");
            for &(vlo, vhi) in &overlapping_boxes {
                let blo = vlo.map(|c| c >> block_shift);
                let bhi = vhi.map(|c| (c.saturating_sub(1) >> block_shift).saturating_add(1));
                if let Some(b) = (crate::light_volume::Box3 { lo: blo, hi: bhi }).intersect(&win_box) {
                    let grid = win_ref.grid_mut_dirty(k);
                    grid.clear_box(b.lo, b.hi);
                    let r_vlo = b.lo.map(|x| x << block_shift);
                    let r_vhi = b.hi.map(|x| x << block_shift);
                    let voxels = collect_solid_voxels_from_maps(&chunks, &bricks, r_vlo, r_vhi);
                    assert!(voxels.len() < MAX_SHADOW_VOXELS);
                    for v in voxels {
                        grid.mark_voxel(v);
                    }
                }
            }
        }
        crate::light_volume::update_shadow_windows_boxes_direct(
            &mut win_direct,
            shifts,
            &overlapping_boxes,
            |block_shift, b, grid| {
                fill_shadow_block_grid_from_maps(&chunks, &bricks, block_shift, b, grid);
            },
        );
        for k in 0..crate::light_volume::LEVELS {
            assert_eq!(
                win_direct.words(k),
                win_ref.words(k),
                "toroidal wrapped direct ShadowWindows update must match uncoalesced reference at level {k}"
            );
            assert_eq!(
                win_direct.dirty_z(k),
                win_ref.dirty_z(k),
                "toroidal wrapped direct ShadowWindows dirty_z must match at level {k}"
            );
        }
    }

    #[test]
    #[ignore = "paired Wave 8F release CPU microbenchmark"]
    fn opt_wave8f_bench_render_prep_and_shadow() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let sim_world = Arc::new(cav_sim::world::World::new(world_spec));
        let mut params = cav_sim::world::light::LightParams::new(world_spec.pitch, world_spec.origin);
        params.epsilon = 0.5;
        params.max_nodes = 256;
        params.strata = 1;

        let mut base_chunks = ChunkMap::new();
        for kz in -1..=1 {
            for ky in -3..=3 {
                for kx in -3..=3 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Ok(Some(c)) = sim_world.chunk(key) {
                        base_chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                    }
                }
            }
        }
        let mut bricks = BrickMap::new();
        for lvl in 1u8..=4 {
            for kz in -1..=0 {
                for ky in -1..=0 {
                    for kx in -1..=0 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Some(b) = sim_world.brick(lvl, key) {
                            bricks.insert((lvl, key), Arc::new(b));
                        }
                    }
                }
            }
        }

        // Populate 20,000 `frame.empty` keys (alpine-valley streaming scale) with EmptyL0Journal.
        let mut empty_set = std::collections::HashSet::with_capacity(20_050);
        let mut journal_entries = Vec::new();
        for i in 0..20_000i64 {
            let lvl = (i % 4) as u8;
            let k = ChunkKey::new(100 + (i % 50), (i / 50) % 50, i / 2500);
            empty_set.insert((lvl, k));
            if lvl == 0 {
                journal_entries.push(k);
            }
        }
        let (full_tree, _) =
            sim_world.build_flat_light_and_tree(params, Some(&base_chunks)).unwrap().unwrap();
        let mut arrival_key = ChunkKey::new(9, 0, 0);
        let mut arrival_cells = None;
        for kx in -4..=4 {
            let cand = ChunkKey::new(kx, 0, 0);
            if !base_chunks.contains_key(&cand)
                && let Ok(Some(c)) = sim_world.chunk(cand)
            {
                arrival_key = cand;
                arrival_cells = Some(Arc::new(ChunkCells::of(&c)));
                break;
            }
        }
        let arrival_cells = arrival_cells.unwrap_or_else(|| {
            let first = *base_chunks.keys().next().unwrap();
            let c = base_chunks.remove(&first).unwrap();
            arrival_key = first;
            c
        });

        let mut base_frame = WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            glow: sim_world.glow.clone(),
            world: world_spec.hash(),
            chunks: Arc::new(base_chunks),
            bricks: Arc::new(bricks),
            empty: empty_set,
            revision: 1,
            ..Default::default()
        };
        base_frame.empty_l0_journal = cav_sim::world::clipmap::EmptyL0Journal {
            tracked_rev: 1,
            tracked_len: base_frame.empty.len(),
            epoch: 0,
            entries: Arc::new(journal_entries),
        };

        // Pre-build 20 monotonically-streaming arrival frames (each adding 1 empty L0 + toggling 1 chunk).
        let empty_iters = 20usize;
        let mut stream_frames = Vec::with_capacity(empty_iters);
        let mut running = base_frame.clone();
        for i in 0..empty_iters {
            let mut f = running.clone();
            if i % 2 == 0 {
                f.chunks_mut().insert(arrival_key, Arc::clone(&arrival_cells));
            } else {
                f.chunks_mut().remove(&arrival_key);
            }
            let ek = ChunkKey::new(999, i as i64, 0);
            f.empty.insert((0, ek));
            Arc::make_mut(&mut f.empty_l0_journal.entries).push(ek);
            f.revision = (i as u64) + 2;
            f.empty_l0_journal.tracked_rev = f.revision;
            f.empty_l0_journal.tracked_len = f.empty.len();
            running = f.clone();
            stream_frames.push(f);
        }

        // 1. Measure `AutoLightCpu::update_occupancy` incremental journal `known_empty_l0` update on arrival.
        let mut cpu = AutoLightCpu {
            occ: Arc::new(std::sync::RwLock::new(Arc::new(ShadowOccupancy::new(
                Arc::clone(&base_frame.chunks),
                Arc::clone(&base_frame.bricks),
            )))),
            occ_print: occupancy_fingerprint(&base_frame.chunks, &base_frame.bricks),
            last_occ_ptrs: Some((
                Arc::as_ptr(&base_frame.chunks) as usize,
                Arc::as_ptr(&base_frame.bricks) as usize,
            )),
            glow_print: glow_fingerprint(&base_frame.glow),
            spec_key: world_spec.full_spec_hash(),
            last_spec: Some(Box::new(world_spec.clone())),
            known_empty_l0: empty_l0_keys(&base_frame.empty),
            empty_l0_journal_state: Some((
                base_frame.world,
                base_frame.empty_l0_journal.epoch,
                base_frame.empty_l0_journal.entries.len(),
            )),
            full_world_tree: true,
            last_frame_rev: Some((base_frame.world, base_frame.revision)),
            sim_world: None,
            emitter_tree: full_tree,
            light_params: params,
        };
        let t_empty = std::time::Instant::now();
        let mut empty_sink = 0usize;
        for f in &stream_frames {
            let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(f);
            assert!(occ_changed && !glow_changed);
            let _ = cpu.update_occupancy(world_spec, f, now_print, glow_changed, 4);
            empty_sink ^= cpu.known_empty_l0.len();
        }
        let empty_us = t_empty.elapsed().as_nanos() as f64 / 1e3 / empty_iters as f64;

        // 2. Measure `ShadowWindows::sync` initial fill + 3-cell camera scroll (`DirectVoxelSource`).
        let box0 = crate::light_volume::Box3 { lo: [-16, -16, -16], hi: [16, 16, 16] };
        let box1 = crate::light_volume::Box3 { lo: [-13, -16, -16], hi: [19, 16, 16] };
        let chunks_arc = Arc::clone(&base_frame.chunks);
        let bricks_arc = Arc::clone(&base_frame.bricks);
        let scroll_iters = 20usize;
        let t_scroll = std::time::Instant::now();
        let mut scroll_sink = 0u32;
        for _ in 0..scroll_iters {
            let mut win = crate::light_shadow::ShadowWindows::with_levels([0, 1, 4]);
            let c_arc = Arc::clone(&chunks_arc);
            let b_arc = Arc::clone(&bricks_arc);
            win.set_direct_source(Some(Box::new(move |block_shift, block_box, grid| {
                fill_shadow_block_grid_from_maps(&c_arc, &b_arc, block_shift, block_box, grid);
            })));
            for lvl in 0..crate::light_volume::LEVELS {
                win.sync(lvl, &box0);
                win.sync(lvl, &box1);
                scroll_sink ^= win.words(lvl)[0];
            }
        }
        let scroll_ms = t_scroll.elapsed().as_secs_f64() * 1e3 / scroll_iters as f64;

        eprintln!(
            "OPT_WAVE8F_RENDER_BENCH alpine-valley empty={} chunks={} bricks={} | \
             empty_l0_update={empty_us:.2}us | shadow_init_plus_scroll={scroll_ms:.2}ms \
             sinks=({empty_sink},{scroll_sink})",
            base_frame.empty.len(),
            base_frame.chunks.len(),
            base_frame.bricks.len(),
        );
    }

    #[test]
    fn incremental_known_empty_l0_handles_large_empty_and_carve_place_back() {
        let mut stone = cav_sim::world::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut lamp = cav_sim::world::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow = Some(cav_sim::GlowSpec {
            colour: "#ffb84d".into(),
            radiance: 20.0,
            mode: cav_sim::GlowMode::Surface,
        });
        let world_spec = cav_sim::world::WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![stone, lamp],
            pieces: vec![cav_sim::world::PieceSpec {
                label: "lamp".into(),
                material: 1,
                kind: cav_sim::world::PieceKind::Box { centre: [15.0, 2.0, 2.0], size: [1.0, 1.0, 1.0] },
            }],
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let sim_world = cav_sim::world::World::new(&world_spec);
        let mut params = cav_sim::world::light::LightParams::new(world_spec.pitch, world_spec.origin);
        params.epsilon = 0.5;
        params.max_nodes = 256;
        params.strata = 1;

        let mut empty = std::collections::HashSet::with_capacity(5_000);
        let mut journal = Vec::new();
        for i in 0..5_000i64 {
            let lvl = (i % 4) as u8;
            let k = ChunkKey::new(200 + (i % 40), (i / 40) % 40, i / 1600);
            empty.insert((lvl, k));
            if lvl == 0 {
                journal.push(k);
            }
        }
        let mut frame0 = WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            glow: sim_world.glow.clone(),
            world: world_spec.hash(),
            empty,
            revision: 1,
            ..Default::default()
        };
        frame0.empty_l0_journal = cav_sim::world::clipmap::EmptyL0Journal {
            tracked_rev: 1,
            tracked_len: frame0.empty.len(),
            epoch: 0,
            entries: Arc::new(journal),
        };
        let (full_tree, _) =
            sim_world.build_flat_light_and_tree(params, Some(&frame0.chunks)).unwrap().unwrap();
        let launch = AutoLightLaunch::from_frame(&frame0);
        let mut cpu = AutoLightCpu {
            occ: launch.occ,
            occ_print: launch.occ_print,
            last_occ_ptrs: Some(launch.occ_ptrs),
            glow_print: launch.glow_print,
            spec_key: world_spec.full_spec_hash(),
            last_spec: Some(Box::new(world_spec.clone())),
            known_empty_l0: launch.known_empty_l0,
            empty_l0_journal_state: launch.empty_l0_journal_state,
            full_world_tree: true,
            last_frame_rev: launch.last_frame_rev,
            sim_world: None,
            emitter_tree: full_tree,
            light_params: params,
        };
        assert_eq!(cpu.known_empty_l0, empty_l0_keys(&frame0.empty));

        // 1. Journal-tracked streaming arrival of empty L0 + occupied L0 chunk.
        let k_lamp = ChunkKey::new(0, 0, 0);
        let k_stream_empty = ChunkKey::new(99, 99, 0);
        let mut frame1 = frame0.clone();
        frame1
            .chunks_mut()
            .insert(k_lamp, Arc::new(ChunkCells::of(&sim_world.chunk(k_lamp).unwrap().unwrap())));
        frame1.empty.insert((0, k_stream_empty));
        Arc::make_mut(&mut frame1.empty_l0_journal.entries).push(k_stream_empty);
        frame1.empty_l0_journal.tracked_len = frame1.empty.len();
        frame1.empty_l0_journal.tracked_rev = 2;
        frame1.revision = 2;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame1);
        assert!(occ_changed && !glow_changed);
        let _ = cpu.update_occupancy(&world_spec, &frame1, now_print, glow_changed, 4);
        assert_eq!(cpu.known_empty_l0, empty_l0_keys(&frame1.empty));

        // 2. Carve-to-empty followed by place-back (untracked test mutation) must fall back seamlessly.
        let mut frame2 = frame1.clone();
        frame2.chunks_mut().remove(&k_lamp);
        frame2.empty.insert((0, k_lamp));
        frame2.revision = 3;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame2);
        assert!(occ_changed);
        let _ = cpu.update_occupancy(&world_spec, &frame2, now_print, glow_changed, 4);
        assert!(cpu.known_empty_l0.contains(&k_lamp));

        let mut frame3 = frame2.clone();
        frame3.empty.remove(&(0, k_lamp));
        frame3
            .chunks_mut()
            .insert(k_lamp, Arc::new(ChunkCells::of(&sim_world.chunk(k_lamp).unwrap().unwrap())));
        frame3.revision = 4;
        let (occ_changed, glow_changed, now_print, _) = cpu.check_frame_changes(&frame3);
        assert!(occ_changed);
        match cpu.update_occupancy(&world_spec, &frame3, now_print, glow_changed, 4) {
            AutoLightOccStep::Boxes { has_interactive_chunk_edit, .. } => {
                assert!(has_interactive_chunk_edit, "place-back into carved empty chunk must be edit");
            }
            _ => panic!("expected Boxes"),
        }
        assert!(!cpu.known_empty_l0.contains(&k_lamp));
        assert_eq!(cpu.known_empty_l0, empty_l0_keys(&frame3.empty));

        // 3. Unpinned Arc with identical fingerprint must NOT update `last_occ_ptrs`: an in-place
        // `Arc::make_mut` mutation on the following frame must still report `occ_changed == true`.
        let mut unpinned = frame3.clone();
        *unpinned.chunks_mut() = (*frame3.chunks).clone();
        unpinned.revision = 5;
        let (occ_changed, _, _, _) = cpu.check_frame_changes(&unpinned);
        assert!(!occ_changed);
        let k_extra = ChunkKey::new(1, 0, 0);
        let lamp_cells = Arc::clone(unpinned.chunks.get(&k_lamp).expect("k_lamp resident"));
        let ptr_before = Arc::as_ptr(&unpinned.chunks);
        unpinned.chunks_mut().insert(k_extra, lamp_cells);
        assert_eq!(
            Arc::as_ptr(&unpinned.chunks),
            ptr_before,
            "unpinned ChunkMap must mutate in place at the same Arc address"
        );
        unpinned.revision = 6;
        let (occ_changed_after, _, _, _) = cpu.check_frame_changes(&unpinned);
        assert!(occ_changed_after, "in-place mutation of previously unpinned Arc must still be detected");
    }

    #[test]
    fn shadow_windows_direct_source_matches_voxel_source_on_initial_and_scroll() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let sim_world = cav_sim::world::World::new(world_spec);
        let mut chunks = ChunkMap::new();
        for key in [ChunkKey::new(0, 0, 0), ChunkKey::new(-1, 0, 0)] {
            if let Ok(Some(c)) = sim_world.chunk(key) {
                chunks.insert(key, Arc::new(ChunkCells::of(&c)));
            }
        }
        let mut bricks = BrickMap::new();
        for key in [ChunkKey::new(-1, -1, 0), ChunkKey::new(0, 0, 0)] {
            if let Some(b) = sim_world.brick(1, key) {
                bricks.insert((1, key), Arc::new(b));
            }
        }
        let chunks = Arc::new(chunks);
        let bricks = Arc::new(bricks);

        let shifts = [0u32, 1, 3];
        let mut win_voxels = crate::light_shadow::ShadowWindows::with_levels(shifts);
        let mut win_direct = crate::light_shadow::ShadowWindows::with_levels(shifts);
        {
            let c = Arc::clone(&chunks);
            let b = Arc::clone(&bricks);
            win_voxels.set_source(Some(Box::new(move |lo, hi| {
                let voxels = collect_solid_voxels_from_maps(&c, &b, lo, hi);
                assert!(voxels.len() < MAX_SHADOW_VOXELS, "test fixture must stay below MAX_SHADOW_VOXELS");
                voxels
            })));
        }
        {
            let c = Arc::clone(&chunks);
            let b = Arc::clone(&bricks);
            win_direct.set_direct_source(Some(Box::new(move |block_shift, block_box, grid| {
                fill_shadow_block_grid_from_maps(&c, &b, block_shift, block_box, grid);
            })));
        }

        let box0 = crate::light_volume::Box3 { lo: [-12, -12, -12], hi: [12, 12, 12] };
        let box1 = crate::light_volume::Box3 { lo: [-9, -10, -11], hi: [15, 14, 13] };
        for step_box in [box0, box1] {
            for lvl in 0..crate::light_volume::LEVELS {
                assert!(win_voxels.sync(lvl, &step_box));
                assert!(win_direct.sync(lvl, &step_box));
                assert_eq!(
                    win_direct.words(lvl),
                    win_voxels.words(lvl),
                    "direct ShadowWindows::sync must match VoxelSource bit-for-bit at level {lvl}"
                );
                assert_eq!(
                    win_direct.dirty_z(lvl),
                    win_voxels.dirty_z(lvl),
                    "direct ShadowWindows::sync dirty_z must match at level {lvl}"
                );
                win_voxels.clean(lvl);
                win_direct.clean(lvl);
            }
        }
    }

    #[test]
    fn shadow_spatial_index_matches_brute_force_grid_and_fingerprint_is_deterministic() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let sim_world = cav_sim::world::World::new(world_spec);
        let mut chunks = ChunkMap::new();
        for kz in -1..=1 {
            for ky in -2..=2 {
                for kx in -2..=2 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Ok(Some(c)) = sim_world.chunk(key) {
                        chunks.insert(key, Arc::new(ChunkCells::of(&c)));
                    }
                }
            }
        }
        let mut bricks = BrickMap::new();
        for lvl in 1u8..=3 {
            for kz in -1..=0 {
                for ky in -1..=0 {
                    for kx in -1..=0 {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Some(b) = sim_world.brick(lvl, key) {
                            bricks.insert((lvl, key), Arc::new(b));
                        }
                    }
                }
            }
        }
        let occ = ShadowOccupancy::new(Arc::new(chunks), Arc::new(bricks));
        let query_boxes = [
            crate::light_volume::Box3 { lo: [-64, -64, -64], hi: [64, 64, 64] },
            crate::light_volume::Box3 { lo: [-64, 15, -64], hi: [64, 16, 64] }, // 1-block Y scroll
            crate::light_volume::Box3 { lo: [-32, -32, -1], hi: [32, 32, 0] },  // 1-block Z scroll
            crate::light_volume::Box3 { lo: [248, -8, -8], hi: [264, 8, 8] },   // toroidal wrap
        ];
        for block_shift in [0u32, 1, 2] {
            for &qbox in &query_boxes {
                let mut ref_grid = cav_sim::world::light::shadow::BlockGrid::new(block_shift);
                let mut idx_grid = cav_sim::world::light::shadow::BlockGrid::new(block_shift);
                fill_shadow_block_grid_from_maps(&occ.chunks, &occ.bricks, block_shift, qbox, &mut ref_grid);
                fill_shadow_block_grid_from_occupancy(&occ, block_shift, qbox, &mut idx_grid);
                assert_eq!(
                    idx_grid.words(),
                    ref_grid.words(),
                    "spatial index words mismatch at shift={block_shift} box={qbox:?}"
                );
                let (m_idx, d_idx) = idx_grid.sync_macro();
                let (m_ref, d_ref) = ref_grid.sync_macro();
                assert_eq!(m_idx, m_ref, "macro words mismatch at shift={block_shift}");
                assert_eq!(d_idx, d_ref, "dirty_macro_z mismatch at shift={block_shift}");
            }
        }
    }
}
