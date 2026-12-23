//! From a scene spec to things to draw, on the CPU: thick line segments, triangles and an optional
//! infinite ground.
//!
//! Positions are formed in `f64` as offsets from the view's target and only then rounded to `f32`
//! ([`local`]), so the GPU never sees a world coordinate (REBUILD §3.4).

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_core::time::Time;
use cav_sim::body_draw::BodyDraw;
use cav_sim::{DrawStyle, SceneSpec, Target};

/// One thick line segment, drawn as a screen-facing quad. `repr(C)`: this is the instance layout.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Line {
    /// Start: `[x, y, z]` (east, north, up), metres from the view's target.
    pub a: [f32; 3],
    /// Width, pixels.
    pub width: f32,
    /// End: `[x, y, z]` (east, north, up), metres from the view's target.
    pub b: [f32; 3],
    /// Padding that keeps `colour` on a 16-byte boundary, as WGSL lays the instance out. Always
    /// zero; it means nothing.
    pub _pad: f32,
    /// `[red, green, blue, alpha]`, each 0 to 1: linear light (not sRGB-encoded), alpha not
    /// premultiplied.
    pub colour: [f32; 4],
}

/// One triangle corner. `repr(C)`: this is the vertex layout.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    /// `[x, y, z]` (east, north, up), metres from the view's target.
    pub position: [f32; 3],
    /// The unit vector out of the surface at this corner, `[x, y, z]` in the world's axes.
    pub normal: [f32; 3],
    /// `[red, green, blue, alpha]`, each 0 to 1: linear light (not sRGB-encoded).
    pub colour: [f32; 4],
}

/// What a run of lines and triangles belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Tower `n`, from 0.
    Tower(usize),
    /// The room: its floor, its grid and its edges.
    Room,
    /// Body `n`, from 0.
    Body(usize),
    /// The overlays drawn over voxel bodies: leaf bounds, a cut.
    Overlay,
    /// The tree overlay: every node of the voxel bodies' trees, by depth.
    Tree,
    /// The world's base when it is a planet: its curved grid.
    Base,
}

/// An infinite horizontal floor, drawn as a grid that fades towards the horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    /// Height of the surface relative to the view's target, metres.
    pub height: f32,
    /// `[x, y]` (east, north): the target's world x and y modulo the 100 m grid period, metres, so
    /// the grid stays put as the camera moves without the shader ever seeing a large coordinate.
    pub phase: [f32; 2],
    /// The surface's colour: `[red, green, blue, alpha]`, linear light, each 0 to 1.
    pub surface: [f32; 4],
    /// The grid lines' colour: `[red, green, blue, alpha]`, linear light, each 0 to 1.
    pub line: [f32; 4],
}

/// Everything to draw for one view.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawables {
    /// Every line segment, part by part in the order of `parts`.
    pub lines: Vec<Line>,
    /// Every triangle corner, three to a triangle, part by part in the order of `parts`.
    pub triangles: Vec<Vertex>,
    /// The infinite floor, when the scene has one.
    pub ground: Option<Ground>,
    /// The background colour: `[red, green, blue]`, linear light, each 0 to 1.
    pub background: [f32; 3],
    /// `(part, lines end, corners end)`: each part with the index in `lines` and the index in
    /// `triangles` just past its last entry (a part's entries start where the previous part's
    /// ended, the first part's at 0).
    pub parts: Vec<(Part, usize, usize)>,
}

/// The colours of one draw style, as sRGB hex.
struct Palette {
    background: u32,
    towers: [u32; 5],
    room_edge: u32,
    grid: u32,
    grid_axis: u32,
    floor: u32,
    plate: u32,
    selection: u32,
    ground: u32,
    ground_line: u32,
    body: u32,
    trail: u32,
}

/// The mock-up's palette: near-black ground, five tower colours.
const DARK: Palette = Palette {
    background: 0x0a_0a0a,
    towers: [0xd6_a83c, 0xc4_677a, 0x4b_93a0, 0xb0_4a2c, 0x6d_7e35],
    room_edge: 0x5a_5a5a,
    grid: 0x24_2424,
    grid_axis: 0x3c_3c3c,
    floor: 0x12_1212,
    plate: 0x3c_3c3c,
    selection: 0x5a_b4ff,
    ground: 0x10_1010,
    ground_line: 0x38_3838,
    body: 0xe8_e2d0,
    trail: 0x6a_6658,
};

/// Ink on cream paper.
const PAPER: Palette = Palette {
    background: 0xf1_ede4,
    towers: [0x2b_2620; 5],
    room_edge: 0x2b_2620,
    grid: 0xd6_cfc0,
    grid_axis: 0xb8_ae9a,
    floor: 0xec_e7dc,
    plate: 0x9b_8f7c,
    selection: 0xb0_4a2c,
    ground: 0xec_e7dc,
    ground_line: 0x9b_8f7c,
    body: 0x2b_2620,
    trail: 0x9b_8f7c,
};

/// The background of the dark styles, `[red, green, blue]` as sRGB bytes: one of the colours the
/// tests look for in a picture.
pub const BACKGROUND_SRGB: [u8; 3] = [0x0a, 0x0a, 0x0a];
/// The background of the paper style, `[red, green, blue]` as sRGB bytes.
pub const PAPER_SRGB: [u8; 3] = [0xf1, 0xed, 0xe4];

/// A body's colour in the dark styles, `[red, green, blue]` as sRGB bytes.
pub const BODY_SRGB: [u8; 3] = [0xe8, 0xe2, 0xd0];

/// The smallest radius a body is drawn at, metres: a point mass has none of its own.
pub const BODY_RADIUS: f64 = 0.14;

/// Tower `n`'s colour (from 0; the five colours repeat) in the dark styles, `[red, green, blue]`
/// as sRGB bytes.
#[must_use]
pub fn tower_srgb(n: usize) -> [u8; 3] {
    let hex = DARK.towers[n % DARK.towers.len()];
    [(hex >> 16) as u8, (hex >> 8) as u8, hex as u8]
}

/// An sRGB hex colour as linear RGB with the given alpha.
pub(crate) fn linear(hex: u32, alpha: f32) -> [f32; 4] {
    let channel = |shift: u32| {
        let c = f32::from(((hex >> shift) & 0xff) as u8) / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    [channel(16), channel(8), channel(0), alpha]
}

pub(crate) const fn rig_fallback_rgb(paper: bool) -> [u8; 3] {
    let hex = if paper { PAPER.body } else { DARK.body };
    [(hex >> 16) as u8, ((hex >> 8) & 0xff) as u8, (hex & 0xff) as u8]
}

/// The colour a fraction `t` of the way from `a` to `b`.
fn mix(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// The radius the launch points are drawn at, metres: far larger than an atom cloud, so that they
/// can be seen from across the room.
pub const CLOUD_RADIUS: f64 = 0.16;

/// The most grid lines across a room, and the most ticks up a tower.
pub const MAX_MARKS: u32 = 200;

/// The spacing of marks along `extent` metres: one metre, or the smallest power of ten of metres
/// that needs no more than [`MAX_MARKS`] of them.
#[must_use]
pub fn mark_step(extent: f64) -> f64 {
    let mut step = 1.0;
    while extent / step > f64::from(MAX_MARKS) && step < 1.0e12 {
        step *= 10.0;
    }
    step
}

/// The marks at whole multiples of `step` from `lo` to `hi`: `(index, position)`, the index being
/// the multiple, so index 0 is the mark at the origin. Never more than `MAX_MARKS + 1` of them,
/// whatever the numbers, and none at all if they are not finite.
fn marks(lo: f64, hi: f64, step: f64) -> impl Iterator<Item = (i64, f64)> {
    let first = (lo / step).ceil();
    let last = (hi / step).floor();
    let count = if first.is_finite() && last.is_finite() && last >= first {
        ((last - first) as u32).min(MAX_MARKS) + 1
    } else {
        0
    };
    (0..count).map(move |k| {
        let index = first + f64::from(k);
        (index as i64, index * step)
    })
}

/// What is drawn coarser than a metre for `scene`, in words; empty when nothing is. The renderer
/// thins grid lines and ticks rather than drawing thousands; this says so, for a badge or a log.
#[must_use]
pub fn decimation(scene: &SceneSpec) -> Vec<String> {
    let mut notes = Vec::new();
    if let Some(room) = &scene.room {
        let step = mark_step(room.size[0].max(room.size[1]));
        if step > 1.0 {
            notes.push(format!("room grid every {step} m"));
        }
    }
    // The tallest tower's ticks are the coarsest (towers may have heights of their own).
    let tallest = scene.array.instruments().iter().map(|i| i.tower_height).fold(0.0, f64::max);
    let step = mark_step(tallest);
    if step > 1.0 {
        notes.push(format!("tower ticks every {step} m"));
    }
    // A body's path that met its cap of pieces is drawn coarser than its bound (`crate::path`).
    let (pieces, capped) = crate::path::allowance_and_capped(scene);
    match capped.as_slice() {
        [] => {}
        [one] => notes.push(format!("the path of `{one}` is drawn coarsely: {pieces} pieces, its cap")),
        many => notes.push(format!(
            "the paths of {} bodies are drawn coarsely: {pieces} pieces each, their cap",
            many.len()
        )),
    }
    notes
}

/// A world position as an `f32` offset from `origin`: `[x, y, z]` (east, north, up), metres.
/// Both arguments are in the world's frame. The subtraction is in `f64`; only the small result
/// is rounded.
#[must_use]
pub fn local(world: Vec3, origin: Vec3) -> [f32; 3] {
    (world - origin).to_f32()
}

/// Maximum number of body-local greedy meshes retained in the LRU cache (`TASK-S25-46`, `WL-M4`,
/// raised for multi-species articulated rigs in `TASK-S6-32`).
pub const MAX_BODY_MESH_CACHE_ENTRIES: usize = 192;

/// Maximum total byte footprint of cached body-local greedy meshes (`16 MiB`; `TASK-S25-46`).
pub const MAX_BODY_MESH_CACHE_BYTES: usize = 16 << 20;

/// Diagnostic counters for the body-local greedy mesh cache (`TASK-S25-46`, `WL-M4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BodyMeshCacheStats {
    /// Lookups served from the cache without re-meshing the body's leaves.
    pub hits: u64,
    /// Lookups that built a new body-local greedy mesh.
    pub misses: u64,
    /// Number of body-local meshes currently resident in the cache.
    pub entries: usize,
    /// Total bytes held by resident body-local meshes (at most [`MAX_BODY_MESH_CACHE_BYTES`]).
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodyMeshKey {
    grid_origin: [u64; 3],
    grid_pitch: u64,
    cut: u8,
    len: u32,
    hash_a: u64,
    hash_b: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BodyQuad {
    pub(crate) plane: u16,
    pub(crate) u0: u16,
    pub(crate) v0: u16,
    pub(crate) u1: u16,
    pub(crate) v1: u16,
    /// `0..6` in face order `-X, +X, -Y, +Y, -Z, +Z`.
    pub(crate) face: u8,
    /// Packed visual-sway sidecar byte (`crate::sway::pack_sway_byte`; `0` = rigid).
    pub(crate) sway: u8,
    /// Baked 4-corner voxel ambient occlusion byte (`crate::ao::pack`, `0` = open everywhere).
    pub(crate) ao: u8,
    pub(crate) colour: [f32; 4],
}

#[derive(Clone, Debug)]
pub(crate) struct BodyLocalMesh {
    /// Corner `[0, 0, 0]` of the shifted integer mesh lattice in the body's frame, metres.
    pub(crate) origin: Vec3,
    /// Lattice step of one integer unit in `quads`, metres (`grid.pitch * 2^min_level`).
    pub(crate) pitch: f64,
    pub(crate) quads: Vec<BodyQuad>,
}

impl BodyLocalMesh {
    fn bytes(&self) -> usize {
        size_of::<Self>() + self.quads.capacity() * size_of::<BodyQuad>()
    }
}

#[derive(Default)]
struct BodyMeshCache {
    /// Oldest-used first, most-recently-used last.
    entries: Vec<(BodyMeshKey, std::sync::Arc<BodyLocalMesh>)>,
    bytes: usize,
    hits: u64,
    misses: u64,
}

impl BodyMeshCache {
    fn stats(&self) -> BodyMeshCacheStats {
        BodyMeshCacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len(),
            bytes: self.bytes,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
        self.hits = 0;
        self.misses = 0;
    }

    fn get(&mut self, key: &BodyMeshKey) -> Option<std::sync::Arc<BodyLocalMesh>> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos);
        let mesh = std::sync::Arc::clone(&entry.1);
        self.entries.push(entry);
        self.hits += 1;
        Some(mesh)
    }

    fn insert(&mut self, key: BodyMeshKey, mesh: std::sync::Arc<BodyLocalMesh>) {
        self.misses += 1;
        let weight = mesh.bytes();
        if weight > MAX_BODY_MESH_CACHE_BYTES {
            return;
        }
        while (!self.entries.is_empty() && self.entries.len() >= MAX_BODY_MESH_CACHE_ENTRIES)
            || (!self.entries.is_empty() && self.bytes + weight > MAX_BODY_MESH_CACHE_BYTES)
        {
            let (_, evicted) = self.entries.remove(0);
            self.bytes = self.bytes.saturating_sub(evicted.bytes());
        }
        self.bytes += weight;
        self.entries.push((key, mesh));
    }
}

#[derive(Clone, Copy)]
struct BodyBlock {
    lo: [u16; 3],
    hi: [u16; 3],
    hex: u32,
}

/// Reusable thread-local scratch buffers for [`build_body_local_mesh`], avoiding temporary heap
/// allocations on cache misses when scrubbing dynamic fields (`Phase`) over time.
#[derive(Default)]
struct BodyMesherScratch {
    blocks: Vec<BodyBlock>,
    starts_next: Vec<u32>,
    ends_next: Vec<u32>,
    starts_head: Vec<u32>,
    ends_head: Vec<u32>,
    plane_entries: Vec<(u32, u32)>,
    occ_bits: Vec<u64>,
    mat_bits: Vec<u64>,
    dense_occ: Vec<u64>,
    ao_slice: Vec<u8>,
    coarse_cells: Vec<([u16; 3], u8, u32)>,
}

std::thread_local! {
    static BODY_MESH_CACHE: std::cell::RefCell<BodyMeshCache> =
        std::cell::RefCell::new(BodyMeshCache::default());
    static BODY_MESHER_SCRATCH: std::cell::RefCell<BodyMesherScratch> =
        std::cell::RefCell::new(BodyMesherScratch::default());
    static BODY_GREEDY_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Current hit, miss and memory statistics of the current thread's body-local greedy mesh cache.
#[must_use]
pub fn body_mesh_cache_stats() -> BodyMeshCacheStats {
    BODY_MESH_CACHE.with(|c| c.borrow().stats())
}

/// Clears the current thread's body-local greedy mesh cache and resets its counters.
pub fn clear_body_mesh_cache() {
    BODY_MESH_CACHE.with(|c| c.borrow_mut().clear());
}

/// Resident heap bytes currently held by the calling thread's body-local greedy mesh cache (and
/// its reusable mesher scratch buffers).
#[must_use]
pub fn body_mesh_cache_resident_bytes() -> usize {
    let cache_bytes = BODY_MESH_CACHE.with(|c| {
        let c = c.borrow();
        c.entries.capacity() * size_of::<(BodyMeshKey, std::sync::Arc<BodyLocalMesh>)>()
            + c.entries.iter().map(|(_, m)| 16 + m.bytes()).sum::<usize>()
    });
    let scratch_bytes = BODY_MESHER_SCRATCH.with(|s| {
        let s = s.borrow();
        s.blocks.capacity() * size_of::<BodyBlock>()
            + (s.starts_next.capacity()
                + s.ends_next.capacity()
                + s.starts_head.capacity()
                + s.ends_head.capacity())
                * size_of::<u32>()
            + s.plane_entries.capacity() * size_of::<(u32, u32)>()
            + (s.occ_bits.capacity() + s.mat_bits.capacity() + s.dense_occ.capacity()) * size_of::<u64>()
            + s.ao_slice.capacity() * size_of::<u8>()
            + s.coarse_cells.capacity() * size_of::<([u16; 3], u8, u32)>()
    });
    cache_bytes + scratch_bytes
}

/// Clears both the calling thread's body mesh cache and its reusable mesher scratch vectors
/// (`shrink_to_fit`), for isolated `PR-M2b` memory measurements.
pub fn reset_body_mesh_cache_heap() {
    BODY_MESH_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        c.clear();
        c.entries.shrink_to_fit();
    });
    BODY_MESHER_SCRATCH.with(|s| *s.borrow_mut() = BodyMesherScratch::default());
}

/// Reports the calling thread's body-local greedy mesh cache footprint and
/// [`MAX_BODY_MESH_CACHE_BYTES`] (`PR-M4`) into `ledger` under `"mesh_cache.body"`.
pub fn body_mesh_cache_memory(ledger: &mut cav_prof::memory::MemoryLedger) {
    ledger.record(
        "mesh_cache.body",
        body_mesh_cache_resident_bytes() as u64,
        Some(MAX_BODY_MESH_CACHE_BYTES as u64),
    );
}

/// For `WL-M4` tests: toggles body-local greedy meshing (`true`, default) against the pre-S25-46
/// naive per-leaf cuboid loop (`false`) on the calling thread. Never set `false` in the app.
#[doc(hidden)]
pub fn set_body_greedy_meshing_for_test(enabled: bool) {
    BODY_GREEDY_ENABLED.with(|flag| flag.set(enabled));
}

#[inline]
fn paint_span(plane: &mut [u64], words_per_row: usize, u0: usize, u1: usize, v0: usize, v1: usize) {
    let w0 = u0 >> 6;
    let w1 = (u1 - 1) >> 6;
    if w0 == w1 {
        let width = u1 - u0;
        let mask = (u64::MAX >> (64 - width)) << (u0 & 63);
        for r in v0..v1 {
            plane[r * words_per_row + w0] |= mask;
        }
    } else {
        let first_mask = u64::MAX << (u0 & 63);
        let last_bits = ((u1 - 1) & 63) + 1;
        let last_mask = u64::MAX >> (64 - last_bits);
        for r in v0..v1 {
            let row = &mut plane[r * words_per_row..(r + 1) * words_per_row];
            row[w0] |= first_mask;
            row[w0 + 1..w1].fill(u64::MAX);
            row[w1] |= last_mask;
        }
    }
}

#[inline]
fn has_span(row: &[u64], u0: usize, u1: usize) -> bool {
    let w0 = u0 >> 6;
    let w1 = (u1 - 1) >> 6;
    if w0 == w1 {
        let width = u1 - u0;
        let mask = (u64::MAX >> (64 - width)) << (u0 & 63);
        (row[w0] & mask) == mask
    } else {
        let first_mask = u64::MAX << (u0 & 63);
        let last_bits = ((u1 - 1) & 63) + 1;
        let last_mask = u64::MAX >> (64 - last_bits);
        (row[w0] & first_mask) == first_mask
            && row[w0 + 1..w1].iter().all(|&w| w == u64::MAX)
            && (row[w1] & last_mask) == last_mask
    }
}

#[inline]
fn clear_span(row: &mut [u64], u0: usize, u1: usize) {
    let w0 = u0 >> 6;
    let w1 = (u1 - 1) >> 6;
    if w0 == w1 {
        let width = u1 - u0;
        let mask = (u64::MAX >> (64 - width)) << (u0 & 63);
        row[w0] &= !mask;
    } else {
        let first_mask = u64::MAX << (u0 & 63);
        let last_bits = ((u1 - 1) & 63) + 1;
        let last_mask = u64::MAX >> (64 - last_bits);
        row[w0] &= !first_mask;
        row[w0 + 1..w1].fill(0);
        row[w1] &= !last_mask;
    }
}

fn hash_packed_leaf(hash_a: &mut u64, hash_b: &mut u64, packed: u64) {
    *hash_a = (*hash_a ^ packed).wrapping_mul(0x0000_0100_0000_01b3);
    let mut z = hash_b.wrapping_add(packed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
    *hash_b = z ^ (z >> 31);
}

fn compute_body_mesh_key(
    cubes: &cav_sim::voxel_view::BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
) -> BodyMeshKey {
    let mut hash_a = 0xcbf2_9ce4_8422_2325u64;
    let mut hash_b = 0x9e37_79b9_7f4a_7c15u64;
    for cube in &cubes.cubes {
        let rgb = cube.colour.unwrap_or_else(|| crate::colour::of_value(cube.value, range, diverging, dark));
        let packed = (u64::from(cube.key) << 32)
            | (u64::from(cube.level) << 24)
            | (u64::from(rgb[0]) << 16)
            | (u64::from(rgb[1]) << 8)
            | u64::from(rgb[2]);
        hash_packed_leaf(&mut hash_a, &mut hash_b, packed);
    }
    BodyMeshKey {
        grid_origin: cubes.grid.origin.to_array().map(f64::to_bits),
        grid_pitch: cubes.grid.pitch.to_bits(),
        cut: cubes.cut,
        len: cubes.cubes.len() as u32,
        hash_a,
        hash_b,
    }
}

fn compute_rig_bone_mesh_key(
    tree: &cav_core::voxel::VoxTree,
    palette: &[[u8; 3]],
    sway_palette: &[u8],
    fallback_rgb: [u8; 3],
    key_salt: u8,
    lod_shift: u8,
) -> BodyMeshKey {
    let mut hash_a = 0xcbf2_9ce4_8422_2325u64;
    let mut hash_b = 0x9e37_79b9_7f4a_7c15u64;
    hash_packed_leaf(&mut hash_a, &mut hash_b, u64::from(lod_shift));
    for leaf in &tree.leaves {
        let rgb = palette.get(usize::from(leaf.material)).copied().unwrap_or(fallback_rgb);
        let sway = sway_palette.get(usize::from(leaf.material)).copied().unwrap_or(0);
        let packed = (u64::from(leaf.key) << 32)
            | (u64::from(leaf.level) << 24)
            | (u64::from(sway) << 20)
                ^ ((u64::from(rgb[0]) << 16) | (u64::from(rgb[1]) << 8) | u64::from(rgb[2]));
        hash_packed_leaf(&mut hash_a, &mut hash_b, packed);
    }
    BodyMeshKey {
        grid_origin: tree.grid.origin.to_array().map(f64::to_bits),
        grid_pitch: tree.grid.pitch.to_bits(),
        cut: key_salt ^ (lod_shift.wrapping_mul(37)),
        len: tree.leaves.len() as u32,
        hash_a,
        hash_b,
    }
}

/// Looks up or greedy-meshes one bone's [`cav_core::voxel::VoxTree`] through the thread-local
/// `BODY_MESH_CACHE` (`TASK-S6-32`, `sway.md` §9), tinting each leaf by its material colour,
/// baking 4-corner voxel AO (`ao.rs`), and packing any per-material visual sway sidecar byte
/// (`TASK-S6-34`). `lod_shift` coarsens the lattice by `2^lod_shift` (`0` = full-res `L0`).
pub(crate) fn get_or_build_rig_bone_mesh(
    tree: &cav_core::voxel::VoxTree,
    palette: &[[u8; 3]],
    sway_palette: &[u8],
    fallback_rgb: [u8; 3],
    key_salt: u8,
    lod_shift: u8,
) -> std::sync::Arc<BodyLocalMesh> {
    if tree.leaves.is_empty() {
        return std::sync::Arc::new(BodyLocalMesh {
            origin: tree.grid.origin,
            pitch: tree.grid.pitch,
            quads: Vec::new(),
        });
    }
    let key = compute_rig_bone_mesh_key(tree, palette, sway_palette, fallback_rgb, key_salt, lod_shift);
    BODY_MESH_CACHE.with(|cache| {
        if let Some(hit) = cache.borrow_mut().get(&key) {
            return hit;
        }
        let built = std::sync::Arc::new(build_rig_bone_local_mesh(
            tree,
            palette,
            sway_palette,
            fallback_rgb,
            lod_shift,
        ));
        cache.borrow_mut().insert(key, std::sync::Arc::clone(&built));
        built
    })
}

fn build_rig_bone_local_mesh(
    tree: &cav_core::voxel::VoxTree,
    palette: &[[u8; 3]],
    sway_palette: &[u8],
    fallback_rgb: [u8; 3],
    lod_shift: u8,
) -> BodyLocalMesh {
    BODY_MESHER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let min_level = tree.leaves.iter().map(|l| l.level).min().unwrap_or(0).min(10);
        let target_level = min_level.saturating_add(lod_shift).min(10);
        let mut min_c = [u16::MAX; 3];
        let mut max_c = [0u16; 3];
        scratch.blocks.clear();
        let pack_hex = |mat: u8| -> u32 {
            let rgb = palette.get(usize::from(mat)).copied().unwrap_or(fallback_rgb);
            let sway = sway_palette.get(usize::from(mat)).copied().unwrap_or(0);
            (u32::from(sway) << 24) | (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2])
        };

        if target_level == min_level {
            scratch.blocks.reserve(tree.leaves.len());
            for leaf in &tree.leaves {
                let [rx, ry, rz] = cav_core::voxel::morton::decode(leaf.key);
                let lo = [(rx >> min_level) as u16, (ry >> min_level) as u16, (rz >> min_level) as u16];
                let span = 1u16 << (leaf.level.saturating_sub(min_level));
                let hi = [lo[0] + span, lo[1] + span, lo[2] + span];
                for k in 0..3 {
                    min_c[k] = min_c[k].min(lo[k]);
                    max_c[k] = max_c[k].max(hi[k]);
                }
                scratch.blocks.push(BodyBlock { lo, hi, hex: pack_hex(leaf.material) });
            }
        } else {
            // Coarsen onto `target_level`: aggregate fine leaf weights per coarse cell so the
            // dominant material wins deterministically with zero interior holes.
            scratch.coarse_cells.clear();
            scratch.coarse_cells.reserve(tree.leaves.len());
            for leaf in &tree.leaves {
                let [rx, ry, rz] = cav_core::voxel::morton::decode(leaf.key);
                let cx = (rx >> target_level) as u16;
                let cy = (ry >> target_level) as u16;
                let cz = (rz >> target_level) as u16;
                let span = 1u16 << (leaf.level.saturating_sub(target_level));
                let weight = 1u32 << (3 * u32::from(leaf.level.saturating_sub(min_level).min(9)));
                if span == 1 {
                    scratch.coarse_cells.push(([cx, cy, cz], leaf.material, weight));
                } else {
                    for dz in 0..span {
                        for dy in 0..span {
                            for dx in 0..span {
                                scratch.coarse_cells.push((
                                    [cx + dx, cy + dy, cz + dz],
                                    leaf.material,
                                    weight,
                                ));
                            }
                        }
                    }
                }
            }
            scratch.coarse_cells.sort_unstable_by_key(|&(c, mat, _)| (c[2], c[1], c[0], mat));
            let mut i = 0usize;
            while i < scratch.coarse_cells.len() {
                let cell_c = scratch.coarse_cells[i].0;
                let mut best_mat = scratch.coarse_cells[i].1;
                let mut best_w = 0u32;
                while i < scratch.coarse_cells.len() && scratch.coarse_cells[i].0 == cell_c {
                    let mat = scratch.coarse_cells[i].1;
                    let mut sum_w = 0u32;
                    while i < scratch.coarse_cells.len()
                        && scratch.coarse_cells[i].0 == cell_c
                        && scratch.coarse_cells[i].1 == mat
                    {
                        sum_w = sum_w.saturating_add(scratch.coarse_cells[i].2);
                        i += 1;
                    }
                    if sum_w > best_w {
                        best_w = sum_w;
                        best_mat = mat;
                    }
                }
                let hi = [cell_c[0] + 1, cell_c[1] + 1, cell_c[2] + 1];
                for k in 0..3 {
                    min_c[k] = min_c[k].min(cell_c[k]);
                    max_c[k] = max_c[k].max(hi[k]);
                }
                scratch.blocks.push(BodyBlock { lo: cell_c, hi, hex: pack_hex(best_mat) });
            }
        }
        greedy_mesh_blocks(&mut scratch, tree.grid, target_level, min_c, max_c, true)
    })
}

/// Bitwise plane-sweep greedy mesher over a voxel body's disjoint octree blocks (`cubes.cubes`,
/// any tree depth `0..=10`), culling 100 % of interior faces between adjacent octree blocks and
/// greedy-merging coplanar exposed rectangles of equal sRGB colour (`TASK-S25-46`, `WL-M4`).
fn build_body_local_mesh(
    cubes: &cav_sim::voxel_view::BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
) -> BodyLocalMesh {
    if cubes.cubes.is_empty() {
        return BodyLocalMesh { origin: cubes.grid.origin, pitch: cubes.grid.pitch, quads: Vec::new() };
    }
    BODY_MESHER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let min_level = cubes.cubes.iter().map(|c| c.level).min().unwrap_or(0).min(10);
        let mut min_c = [u16::MAX; 3];
        let mut max_c = [0u16; 3];
        scratch.blocks.clear();
        scratch.blocks.reserve(cubes.cubes.len());
        for cube in &cubes.cubes {
            let [rx, ry, rz] = cav_core::voxel::morton::decode(cube.key);
            let lo = [(rx >> min_level) as u16, (ry >> min_level) as u16, (rz >> min_level) as u16];
            let span = 1u16 << (cube.level - min_level);
            let hi = [lo[0] + span, lo[1] + span, lo[2] + span];
            for k in 0..3 {
                min_c[k] = min_c[k].min(lo[k]);
                max_c[k] = max_c[k].max(hi[k]);
            }
            let rgb =
                cube.colour.unwrap_or_else(|| crate::colour::of_value(cube.value, range, diverging, dark));
            let hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
            scratch.blocks.push(BodyBlock { lo, hi, hex });
        }
        greedy_mesh_blocks(&mut scratch, cubes.grid, min_level, min_c, max_c, false)
    })
}

fn greedy_mesh_blocks(
    scratch: &mut BodyMesherScratch,
    grid: cav_core::voxel::Grid,
    min_level: u8,
    min_c: [u16; 3],
    max_c: [u16; 3],
    compute_ao: bool,
) -> BodyLocalMesh {
    let unit_pitch = grid.pitch * f64::from(1u32 << min_level);
    let BodyMesherScratch {
        blocks,
        starts_next,
        ends_next,
        starts_head,
        ends_head,
        plane_entries,
        occ_bits,
        mat_bits,
        dense_occ,
        ao_slice,
        coarse_cells: _,
    } = scratch;
    for blk in blocks.iter_mut() {
        for k in 0..3 {
            blk.lo[k] -= min_c[k];
            blk.hi[k] -= min_c[k];
        }
    }
    let dim = [
        usize::from(max_c[0] - min_c[0]),
        usize::from(max_c[1] - min_c[1]),
        usize::from(max_c[2] - min_c[2]),
    ];
    let origin =
        grid.origin + Vec3::new(f64::from(min_c[0]), f64::from(min_c[1]), f64::from(min_c[2])) * unit_pitch;

    let total_cells = dim[0].saturating_mul(dim[1]).saturating_mul(dim[2]);
    let have_dense_ao = compute_ao && total_cells > 0 && total_cells <= 8_000_000;
    if have_dense_ao {
        let words = total_cells.div_ceil(64);
        if dense_occ.len() < words {
            dense_occ.resize(words, 0);
        }
        dense_occ[..words].fill(0);
        for blk in blocks.iter() {
            for z in usize::from(blk.lo[2])..usize::from(blk.hi[2]) {
                for y in usize::from(blk.lo[1])..usize::from(blk.hi[1]) {
                    let row_base = (z * dim[1] + y) * dim[0];
                    for x in usize::from(blk.lo[0])..usize::from(blk.hi[0]) {
                        let idx = row_base + x;
                        dense_occ[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
            }
        }
    }
    let is_solid_xyz = |dense: &[u64], x: i32, y: i32, z: i32| -> bool {
        if x < 0 || y < 0 || z < 0 {
            return false;
        }
        let (ux, uy, uz) = (x as usize, y as usize, z as usize);
        if ux >= dim[0] || uy >= dim[1] || uz >= dim[2] {
            return false;
        }
        let idx = (uz * dim[1] + uy) * dim[0] + ux;
        ((dense[idx >> 6] >> (idx & 63)) & 1) != 0
    };

    let n = blocks.len();
    starts_next.clear();
    starts_next.resize(n, u32::MAX);
    ends_next.clear();
    ends_next.resize(n, u32::MAX);
    let mut quads: Vec<BodyQuad> = Vec::new();

    for axis in 0..3usize {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let (na, nu, nv) = (dim[axis], dim[u], dim[v]);
        if na == 0 || nu == 0 || nv == 0 {
            continue;
        }
        let words_per_row = nu.div_ceil(64);
        let plane_words = nv * words_per_row;
        if occ_bits.len() < plane_words {
            occ_bits.resize(plane_words, 0);
        }
        if mat_bits.len() < plane_words {
            mat_bits.resize(plane_words, 0);
        }
        starts_head.clear();
        starts_head.resize(na + 1, u32::MAX);
        ends_head.clear();
        ends_head.resize(na + 1, u32::MAX);
        for i in (0..n).rev() {
            let s = usize::from(blocks[i].lo[axis]);
            starts_next[i] = starts_head[s];
            starts_head[s] = i as u32;
            let e = usize::from(blocks[i].hi[axis]);
            ends_next[i] = ends_head[e];
            ends_head[e] = i as u32;
        }
        for dir in 0..2usize {
            let face = (2 * axis + dir) as u8;
            for p in 0..=na {
                let emit_head = if dir == 0 { starts_head[p] } else { ends_head[p] };
                if emit_head == u32::MAX {
                    continue;
                }
                let occ_head = if dir == 0 { ends_head[p] } else { starts_head[p] };
                let mut occ_v_min = nv;
                let mut occ_v_max = 0usize;
                if occ_head != u32::MAX {
                    let mut cur = occ_head;
                    while cur != u32::MAX {
                        let b = &blocks[cur as usize];
                        occ_v_min = occ_v_min.min(usize::from(b.lo[v]));
                        occ_v_max = occ_v_max.max(usize::from(b.hi[v]));
                        cur = if dir == 0 { ends_next[cur as usize] } else { starts_next[cur as usize] };
                    }
                    occ_bits[occ_v_min * words_per_row..occ_v_max * words_per_row].fill(0);
                    let mut cur = occ_head;
                    while cur != u32::MAX {
                        let b = &blocks[cur as usize];
                        paint_span(
                            occ_bits,
                            words_per_row,
                            usize::from(b.lo[u]),
                            usize::from(b.hi[u]),
                            usize::from(b.lo[v]),
                            usize::from(b.hi[v]),
                        );
                        cur = if dir == 0 { ends_next[cur as usize] } else { starts_next[cur as usize] };
                    }
                }

                plane_entries.clear();
                let mut cur = emit_head;
                while cur != u32::MAX {
                    plane_entries.push((blocks[cur as usize].hex, cur));
                    cur = if dir == 0 { starts_next[cur as usize] } else { ends_next[cur as usize] };
                }
                if plane_entries.len() > 1 {
                    plane_entries.sort_unstable_by_key(|&(hex, idx)| (hex, idx));
                }

                let mut run_start = 0usize;
                while run_start < plane_entries.len() {
                    let hex = plane_entries[run_start].0;
                    let mut run_end = run_start + 1;
                    while run_end < plane_entries.len() && plane_entries[run_end].0 == hex {
                        run_end += 1;
                    }
                    let mut v_min = nv;
                    let mut v_max = 0usize;
                    for &(_, idx) in &plane_entries[run_start..run_end] {
                        let b = &blocks[idx as usize];
                        v_min = v_min.min(usize::from(b.lo[v]));
                        v_max = v_max.max(usize::from(b.hi[v]));
                    }
                    mat_bits[v_min * words_per_row..v_max * words_per_row].fill(0);
                    for &(_, idx) in &plane_entries[run_start..run_end] {
                        let b = &blocks[idx as usize];
                        paint_span(
                            mat_bits,
                            words_per_row,
                            usize::from(b.lo[u]),
                            usize::from(b.hi[u]),
                            usize::from(b.lo[v]),
                            usize::from(b.hi[v]),
                        );
                    }
                    if occ_head != u32::MAX {
                        let clip_lo = v_min.max(occ_v_min);
                        let clip_hi = v_max.min(occ_v_max);
                        if clip_lo < clip_hi {
                            for w in clip_lo * words_per_row..clip_hi * words_per_row {
                                mat_bits[w] &= !occ_bits[w];
                            }
                        }
                    }

                    let sway = (hex >> 24) as u8;
                    let colour = linear(hex & 0x00ff_ffff, 1.0);
                    let open_p = if dir == 1 { p as i32 } else { p as i32 - 1 };
                    let mut any_ao = false;
                    if have_dense_ao && open_p >= 0 && open_p < na as i32 {
                        let slice_cells = nu * nv;
                        if ao_slice.len() < slice_cells {
                            ao_slice.resize(slice_cells, 0);
                        }
                        let solid_uv = |pu: i32, pv: i32| -> bool {
                            let mut q = [0i32; 3];
                            q[axis] = open_p;
                            q[u] = pu;
                            q[v] = pv;
                            is_solid_xyz(dense_occ, q[0], q[1], q[2])
                        };
                        for r in v_min..v_max {
                            for w_idx in 0..words_per_row {
                                let mut bits = mat_bits[r * words_per_row + w_idx];
                                while bits != 0 {
                                    let bit = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let a = w_idx * 64 + bit;
                                    let mut c_ao = [0u8; 4];
                                    for cv in 0..2i32 {
                                        for cu in 0..2i32 {
                                            let (du, dv) = (2 * cu - 1, 2 * cv - 1);
                                            c_ao[(cu + 2 * cv) as usize] = crate::ao::vertex_occlusion(
                                                solid_uv(a as i32 + du, r as i32),
                                                solid_uv(a as i32, r as i32 + dv),
                                                solid_uv(a as i32 + du, r as i32 + dv),
                                            );
                                        }
                                    }
                                    let byte = crate::ao::pack(c_ao);
                                    ao_slice[r * nu + a] = byte;
                                    any_ao |= byte != 0;
                                }
                            }
                        }
                    }

                    if any_ao {
                        for r in v_min..v_max {
                            let mut w_idx = 0usize;
                            while w_idx < words_per_row {
                                let first_word = mat_bits[r * words_per_row + w_idx];
                                if first_word == 0 {
                                    w_idx += 1;
                                    continue;
                                }
                                let bit = first_word.trailing_zeros() as usize;
                                let a = w_idx * 64 + bit;
                                let byte = ao_slice[r * nu + a];
                                let mut max_w = (first_word >> bit).trailing_ones() as usize;
                                if bit + max_w == 64 {
                                    let mut nw = w_idx + 1;
                                    while nw < words_per_row {
                                        let more = mat_bits[r * words_per_row + nw].trailing_ones() as usize;
                                        max_w += more;
                                        if more < 64 {
                                            break;
                                        }
                                        nw += 1;
                                    }
                                }
                                let mut width = 1usize;
                                if crate::ao::constant_along_u(byte) {
                                    while width < max_w && ao_slice[r * nu + a + width] == byte {
                                        width += 1;
                                    }
                                }
                                clear_span(
                                    &mut mat_bits[r * words_per_row..(r + 1) * words_per_row],
                                    a,
                                    a + width,
                                );
                                let mut height = 1usize;
                                if crate::ao::constant_along_v(byte) {
                                    while r + height < v_max
                                        && has_span(
                                            &mat_bits[(r + height) * words_per_row
                                                ..(r + height + 1) * words_per_row],
                                            a,
                                            a + width,
                                        )
                                        && (a..a + width).all(|x| ao_slice[(r + height) * nu + x] == byte)
                                    {
                                        clear_span(
                                            &mut mat_bits[(r + height) * words_per_row
                                                ..(r + height + 1) * words_per_row],
                                            a,
                                            a + width,
                                        );
                                        height += 1;
                                    }
                                }
                                quads.push(BodyQuad {
                                    plane: p as u16,
                                    u0: a as u16,
                                    v0: r as u16,
                                    u1: (a + width) as u16,
                                    v1: (r + height) as u16,
                                    face,
                                    sway,
                                    ao: byte,
                                    colour,
                                });
                            }
                        }
                    } else if words_per_row == 1 {
                        for r in v_min..v_max {
                            let mut row = mat_bits[r];
                            while row != 0 {
                                let a = row.trailing_zeros() as usize;
                                let width = (row >> a).trailing_ones() as usize;
                                let w_mask = (u64::MAX >> (64 - width)) << a;
                                row &= !w_mask;
                                mat_bits[r] = row;
                                let mut height = 1usize;
                                while r + height < v_max && (mat_bits[r + height] & w_mask) == w_mask {
                                    mat_bits[r + height] &= !w_mask;
                                    height += 1;
                                }
                                quads.push(BodyQuad {
                                    plane: p as u16,
                                    u0: a as u16,
                                    v0: r as u16,
                                    u1: (a + width) as u16,
                                    v1: (r + height) as u16,
                                    face,
                                    sway,
                                    ao: 0,
                                    colour,
                                });
                            }
                        }
                    } else {
                        for r in v_min..v_max {
                            let mut w_idx = 0usize;
                            while w_idx < words_per_row {
                                let first_word = mat_bits[r * words_per_row + w_idx];
                                if first_word == 0 {
                                    w_idx += 1;
                                    continue;
                                }
                                let bit = first_word.trailing_zeros() as usize;
                                let a = w_idx * 64 + bit;
                                let mut width = (first_word >> bit).trailing_ones() as usize;
                                if bit + width == 64 {
                                    let mut nw = w_idx + 1;
                                    while nw < words_per_row {
                                        let more = mat_bits[r * words_per_row + nw].trailing_ones() as usize;
                                        width += more;
                                        if more < 64 {
                                            break;
                                        }
                                        nw += 1;
                                    }
                                }
                                clear_span(
                                    &mut mat_bits[r * words_per_row..(r + 1) * words_per_row],
                                    a,
                                    a + width,
                                );
                                let mut height = 1usize;
                                while r + height < v_max
                                    && has_span(
                                        &mat_bits
                                            [(r + height) * words_per_row..(r + height + 1) * words_per_row],
                                        a,
                                        a + width,
                                    )
                                {
                                    clear_span(
                                        &mut mat_bits
                                            [(r + height) * words_per_row..(r + height + 1) * words_per_row],
                                        a,
                                        a + width,
                                    );
                                    height += 1;
                                }
                                quads.push(BodyQuad {
                                    plane: p as u16,
                                    u0: a as u16,
                                    v0: r as u16,
                                    u1: (a + width) as u16,
                                    v1: (r + height) as u16,
                                    face,
                                    sway,
                                    ao: 0,
                                    colour,
                                });
                            }
                        }
                    }
                    run_start = run_end;
                }
            }
        }
    }
    quads.shrink_to_fit();
    BodyLocalMesh { origin, pitch: unit_pitch, quads }
}

fn emit_body_local_mesh(b: &mut Builder, at: Vec3, mesh: &BodyLocalMesh) {
    if mesh.quads.is_empty() {
        return;
    }
    const FACE_NORMALS: [Vec3; 6] = [
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let normals: [[f32; 3]; 6] = FACE_NORMALS.map(|n| b.turned_direction(n).to_f32());
    let pitch = mesh.pitch;
    b.out.triangles.reserve(mesh.quads.len() * 6);
    match b.turn {
        None => {
            // Subtract `b.origin` in f64 before adding body-local offsets so precision holds far
            // from the world origin (REBUILD §3.4).
            let base = ((at - b.origin) + mesh.origin).to_array();
            for q in &mesh.quads {
                let face = usize::from(q.face);
                let axis = face / 2;
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let normal = normals[face];
                let corner = |cu: u16, cv: u16| {
                    let mut p = [0.0f32; 3];
                    p[axis] = (base[axis] + pitch * f64::from(q.plane)) as f32;
                    p[u] = (base[u] + pitch * f64::from(cu)) as f32;
                    p[v] = (base[v] + pitch * f64::from(cv)) as f32;
                    Vertex { position: p, normal, colour: q.colour }
                };
                let (c0, c1, c2, c3) = if face & 1 == 1 {
                    (corner(q.u0, q.v0), corner(q.u1, q.v0), corner(q.u1, q.v1), corner(q.u0, q.v1))
                } else {
                    (corner(q.u0, q.v0), corner(q.u0, q.v1), corner(q.u1, q.v1), corner(q.u1, q.v0))
                };
                b.out.triangles.extend([c0, c1, c2, c0, c2, c3]);
            }
        }
        Some((about, rot)) => {
            let about_rel = about - b.origin;
            let body_from_about = ((at - about) + mesh.origin).to_array();
            for q in &mesh.quads {
                let face = usize::from(q.face);
                let axis = face / 2;
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let normal = normals[face];
                let corner = |cu: u16, cv: u16| {
                    let mut rel = [0.0f64; 3];
                    rel[axis] = body_from_about[axis] + pitch * f64::from(q.plane);
                    rel[u] = body_from_about[u] + pitch * f64::from(cu);
                    rel[v] = body_from_about[v] + pitch * f64::from(cv);
                    let world_rel = about_rel + rot.rotate(Vec3::from_array(rel));
                    Vertex { position: world_rel.to_f32(), normal, colour: q.colour }
                };
                let (c0, c1, c2, c3) = if face & 1 == 1 {
                    (corner(q.u0, q.v0), corner(q.u1, q.v0), corner(q.u1, q.v1), corner(q.u0, q.v1))
                } else {
                    (corner(q.u0, q.v0), corner(q.u0, q.v1), corner(q.u1, q.v1), corner(q.u1, q.v0))
                };
                b.out.triangles.extend([c0, c1, c2, c0, c2, c3]);
            }
        }
    }
}

/// How long the axes drawn on a turning body are, metres.
const AXES_LENGTH: f64 = 0.3;

/// The most knots of a turning body's path that carry its axes.
const AXES_AT_KNOTS: usize = 24;

struct Builder {
    origin: Vec3,
    out: Drawables,
    /// While a turned body is drawn (TASK-S6-09): the point it turns about (its position, metres,
    /// the world's frame) and how it is turned. Every vertex and normal drawn is turned by it
    /// about that point; `None` draws as given.
    turn: Option<(Vec3, cav_core::Quat)>,
}

impl Builder {
    /// `p` turned about the turned body's position, when a body is being drawn turned.
    fn turned(&self, p: Vec3) -> Vec3 {
        match self.turn {
            Some((about, turn)) => about + turn.rotate(p - about),
            None => p,
        }
    }

    /// A direction turned by the turned body's turn.
    fn turned_direction(&self, d: Vec3) -> Vec3 {
        match self.turn {
            Some((_, turn)) => turn.rotate(d),
            None => d,
        }
    }

    fn line(&mut self, a: Vec3, b: Vec3, width: f32, colour: [f32; 4]) {
        let (a, b) = (self.turned(a), self.turned(b));
        self.out.lines.push(Line {
            a: local(a, self.origin),
            width,
            b: local(b, self.origin),
            _pad: 0.0,
            colour,
        });
    }

    fn triangle(&mut self, corners: [Vec3; 3], normals: [Vec3; 3], colour: [f32; 4]) {
        for (corner, normal) in corners.into_iter().zip(normals) {
            let (corner, normal) = (self.turned(corner), self.turned_direction(normal));
            self.out.triangles.push(Vertex {
                position: local(corner, self.origin),
                normal: normal.to_f32(),
                colour,
            });
        }
    }

    /// A flat quad with corners in order around it.
    fn quad(&mut self, c: [Vec3; 4], colour: [f32; 4]) {
        let normal = (c[1] - c[0]).cross(c[3] - c[0]).normalised();
        self.triangle([c[0], c[1], c[2]], [normal; 3], colour);
        self.triangle([c[0], c[2], c[3]], [normal; 3], colour);
    }

    /// An axis-aligned box.
    fn cuboid(&mut self, lo: Vec3, hi: Vec3, colour: [f32; 4]) {
        let p = |x: bool, y: bool, z: bool| {
            Vec3::new(if x { hi.x } else { lo.x }, if y { hi.y } else { lo.y }, if z { hi.z } else { lo.z })
        };
        let (f, t) = (false, true);
        self.quad([p(f, f, t), p(t, f, t), p(t, t, t), p(f, t, t)], colour); // top
        self.quad([p(f, t, f), p(t, t, f), p(t, f, f), p(f, f, f)], colour); // bottom
        self.quad([p(f, f, f), p(t, f, f), p(t, f, t), p(f, f, t)], colour); // south
        self.quad([p(t, t, f), p(f, t, f), p(f, t, t), p(t, t, t)], colour); // north
        self.quad([p(t, f, f), p(t, t, f), p(t, t, t), p(t, f, t)], colour); // east
        self.quad([p(f, t, f), p(f, f, f), p(f, f, t), p(f, t, t)], colour); // west
    }

    /// The twelve edges of an axis-aligned box, as lines of `width` pixels.
    fn box_edges(&mut self, lo: Vec3, hi: Vec3, width: f32, colour: [f32; 4]) {
        let corner = |i: u32| {
            Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        };
        for i in 0..8u32 {
            for bit in [1, 2, 4] {
                if i & bit == 0 {
                    self.line(corner(i), corner(i | bit), width, colour);
                }
            }
        }
    }

    /// A vertical column with `SIDES` faces, smooth-shaded, capped at the top.
    fn column(&mut self, base: Vec3, height: f64, radius: f64, colour: [f32; 4]) {
        const SIDES: u32 = 12;
        let around = |k: u32| {
            let angle = TAU * f64::from(k) / f64::from(SIDES);
            Vec3::new(angle.cos(), angle.sin(), 0.0)
        };
        let top = base + Vec3::Z * height;
        for k in 0..SIDES {
            let (n0, n1) = (around(k), around(k + 1));
            let (a, b) = (base + n0 * radius, base + n1 * radius);
            let (c, d) = (top + n1 * radius, top + n0 * radius);
            self.triangle([a, b, c], [n0, n1, n1], colour);
            self.triangle([a, c, d], [n0, n1, n0], colour);
            self.triangle([top, d, c], [Vec3::Z; 3], colour);
        }
    }

    /// A sphere: an octahedron subdivided twice, smooth-shaded.
    fn sphere(&mut self, centre: Vec3, radius: f64, colour: [f32; 4]) {
        fn split(a: Vec3, b: Vec3, c: Vec3, depth: u32, out: &mut Vec<[Vec3; 3]>) {
            if depth == 0 {
                out.push([a, b, c]);
                return;
            }
            let (ab, bc, ca) = ((a + b).normalised(), (b + c).normalised(), (c + a).normalised());
            split(a, ab, ca, depth - 1, out);
            split(ab, b, bc, depth - 1, out);
            split(ca, bc, c, depth - 1, out);
            split(ab, bc, ca, depth - 1, out);
        }
        let mut faces = Vec::new();
        for z in [Vec3::Z, -Vec3::Z] {
            for k in 0..4 {
                let (x, y) =
                    ([Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y][k], [Vec3::Y, -Vec3::X, -Vec3::Y, Vec3::X][k]);
                // Keep the winding outward-facing on both hemispheres.
                if z.z > 0.0 { split(x, y, z, 2, &mut faces) } else { split(y, x, z, 2, &mut faces) }
            }
        }
        for face in faces {
            self.triangle(face.map(|n| centre + n * radius), face, colour);
        }
    }

    fn end_part(&mut self, part: Part) {
        self.turn = None;
        self.out.parts.push((part, self.out.lines.len(), self.out.triangles.len()));
    }
}

/// Builds what to draw for `scene` at time zero; see [`drawables_at`].
#[must_use]
pub fn drawables(scene: &SceneSpec, style: DrawStyle, highlight: Option<Target>, origin: Vec3) -> Drawables {
    drawables_at(scene, style, highlight, origin, 0.0)
}

/// Builds what to draw for `scene` in `style`, relative to `origin` (the view's target, metres,
/// the world's frame), with `highlight` drawn as the selection and every body where it is at
/// `time` on the scene's clock (seconds as an `f64`, or a [`Time`]).
#[must_use]
pub fn drawables_at(
    scene: &SceneSpec,
    style: DrawStyle,
    highlight: Option<Target>,
    origin: Vec3,
    time: impl Into<Time>,
) -> Drawables {
    drawables_with(scene, style, highlight, origin, time.into(), None)
}

/// The colours of the overlay boxes, by tree level (repeating): the dark styles' tower colours.
const LEVEL_COLOURS: [u32; 5] = DARK.towers;

/// A flat section cell (`lo` and `hi` equal along one axis) drawn a little inside its square,
/// [`SECTION_GAP`] of its side from each edge, so that neighbouring cells of one colour are told
/// apart and the quadtree's outlines over them show on the gap; any other box as it is.
fn inset(lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    let d = hi - lo;
    let side = d.x.max(d.y).max(d.z);
    if d.x.min(d.y).min(d.z) > 0.0 {
        return (lo, hi);
    }
    let g = SECTION_GAP * side;
    let step = Vec3::new(
        if d.x > 0.0 { g } else { 0.0 },
        if d.y > 0.0 { g } else { 0.0 },
        if d.z > 0.0 { g } else { 0.0 },
    );
    (lo + step, hi - step)
}

/// How much of its size a cut cell's piece is drawn at in `draw pieces`, about the mean of its
/// corners: shrunk a little so that neighbouring pieces stand apart.
pub const PIECE_SHRINK: f64 = 0.88;

/// The half-length of the cross marking a piece's centroid (`overlay centroids`), in its cell's
/// sides: long enough to show through the piece drawn round it.
pub const CENTROID_MARK: f64 = 0.45;

/// The gap round a flat section cell, as a fraction of its side.
const SECTION_GAP: f64 = 0.04;

/// How much of a tree node's colour its faces add in the x-ray style, times its opacity: nested
/// faces add up, so each is faint.
const TREE_FACE: f32 = 0.08;

/// The colour of a tree node at `depth` with the depths drawn `range`, linear light, opaque: the
/// sequential map ([`crate::colour::sequential`]) from the shallowest to the deepest, as
/// `colour depth` colours a leaf of that depth. `dark` for a dark surface.
#[must_use]
pub fn tree_colour(depth: u8, range: (u8, u8), dark: bool) -> [f32; 4] {
    let rgb =
        crate::colour::of_value(f64::from(depth), (f64::from(range.0), f64::from(range.1)), false, dark);
    linear((u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]), 1.0)
}

/// [`drawables_at`], with the voxel bodies of `voxels` drawn as their cubes (coloured by the
/// frame's field over the range it says) and its overlay boxes as lines. A voxel body the frame
/// does not hold is drawn as any body is.
#[must_use]
pub fn drawables_with(
    scene: &SceneSpec,
    style: DrawStyle,
    highlight: Option<Target>,
    origin: Vec3,
    time: impl Into<Time>,
    voxels: Option<&cav_sim::voxel_view::VoxelFrame>,
) -> Drawables {
    drawables_hiding(scene, style, highlight, origin, time.into(), voxels, &[])
}

/// [`drawables_with`] without the bodies whose labels are in `hidden` (a view's hidden bodies,
/// `ViewSpec::hidden`): they are not drawn at all, not even as an outline.
#[must_use]
pub fn drawables_hiding(
    scene: &SceneSpec,
    style: DrawStyle,
    highlight: Option<Target>,
    origin: Vec3,
    time: impl Into<Time>,
    voxels: Option<&cav_sim::voxel_view::VoxelFrame>,
    hidden: &[String],
) -> Drawables {
    drawables_hiding_scene(scene, style, highlight, origin, time, voxels, hidden, false, false)
}

/// [`drawables_hiding`] with `skip_filled_rigs` suppressing the CPU fallback cuboids when the GPU
/// instanced rig pass (`crate::rig`) draws filled per-bone voxel grids instead (`TASK-S6-32`), and
/// `skip_filled_pieces` suppressing CPU piece triangles when [`crate::pieces::PieceGpu`] draws
/// clipped polyhedra on the GPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drawables_hiding_scene(
    scene: &SceneSpec,
    style: DrawStyle,
    highlight: Option<Target>,
    origin: Vec3,
    time: impl Into<Time>,
    voxels: Option<&cav_sim::voxel_view::VoxelFrame>,
    hidden: &[String],
    skip_filled_rigs: bool,
    skip_filled_pieces: bool,
) -> Drawables {
    let time: Time = time.into();
    let paper = style == DrawStyle::Paper;
    let palette = if paper { &PAPER } else { &DARK };
    // Wireframe and paper draw edges; the other styles also fill surfaces.
    let filled = !matches!(style, DrawStyle::Wireframe);
    let mut b = Builder { origin, out: Drawables::default(), turn: None };
    let [r, g, bl, _] = linear(palette.background, 1.0);
    b.out.background = [r, g, bl];

    if let Some(room) = &scene.room {
        let lo = Vec3::from_array(room.origin);
        let size = Vec3::from_array(room.size);
        let hi = lo + size;
        let selected = highlight == Some(Target::Room);
        // The floor: a dark panel a hair below z so the grid lines on it win the depth test.
        if filled {
            let z = lo.z - 0.004;
            let colour = linear(palette.floor, 1.0);
            b.quad(
                [
                    Vec3::new(lo.x, lo.y, z),
                    Vec3::new(hi.x, lo.y, z),
                    Vec3::new(hi.x, hi.y, z),
                    Vec3::new(lo.x, hi.y, z),
                ],
                colour,
            );
        }
        // A grid on the floor (1 m unless the room is huge), the lines through the world axes stronger.
        let grid = linear(palette.grid, 1.0);
        let axis = linear(palette.grid_axis, 1.0);
        // Counted by whole index, never by adding to a float: a loop that adds 1.0 to 1e17 never ends.
        let step = mark_step(size.x.max(size.y));
        for (k, x) in marks(lo.x, hi.x, step) {
            b.line(Vec3::new(x, lo.y, lo.z), Vec3::new(x, hi.y, lo.z), 1.0, if k == 0 { axis } else { grid });
        }
        for (k, y) in marks(lo.y, hi.y, step) {
            b.line(Vec3::new(lo.x, y, lo.z), Vec3::new(hi.x, y, lo.z), 1.0, if k == 0 { axis } else { grid });
        }
        // The twelve edges of the box.
        let edge = linear(if selected { palette.selection } else { palette.room_edge }, 1.0);
        let width = if selected { 2.5 } else { 1.5 };
        let corner = |i: u32| {
            Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        };
        for i in 0..8u32 {
            for bit in [1, 2, 4] {
                if i & bit == 0 {
                    b.line(corner(i), corner(i | bit), width, edge);
                }
            }
        }
        b.end_part(Part::Room);
    }

    for (n, tower) in scene.array.towers.iter().enumerate() {
        // Each tower at its own height, with its own interferometers' launch points.
        let instrument = &scene.array.instrument_of(n);
        // Built in the view's local frame (TASK-S24-03): the tower's base is taken from the origin
        // in `f64` first and every tick, cylinder side and ring point added to that small offset,
        // so that nothing is rounded at the distance from the world's origin (at 2²⁴ m an `f64`
        // sum rounds at 3.7 nm, enough to move one vertex in a hundred by an `f32` ulp: four
        // pixels of the picture). The builder's origin is zero until the tower is done.
        let world_origin = std::mem::replace(&mut b.origin, Vec3::ZERO);
        let base = Vec3::from_array(tower.position) - world_origin;
        let top = base + Vec3::Z * instrument.tower_height;
        let selected = highlight == Some(Target::Tower(n + 1));
        let colour = linear(palette.towers[n % palette.towers.len()], 1.0);
        // The baseline, with a tick every metre (coarser on a very tall tower).
        b.line(base, top, if selected { 4.0 } else { 2.5 }, colour);
        let step = mark_step(instrument.tower_height);
        for (k, height) in marks(0.0, instrument.tower_height, step) {
            let at = base + Vec3::Z * height;
            let half = if k % 5 == 0 { 0.16 } else { 0.09 };
            b.line(at - Vec3::X * half, at + Vec3::X * half, 1.5, colour);
            b.line(at - Vec3::Y * half, at + Vec3::Y * half, 1.5, colour);
        }
        if filled {
            b.cuboid(
                base + Vec3::new(-0.3, -0.3, -0.003),
                base + Vec3::new(0.3, 0.3, 0.03),
                linear(palette.plate, 1.0),
            );
            b.column(base, instrument.tower_height, 0.035, colour);
            // The atom clouds at rest: one at each interferometer's launch point.
            for height in [0.0, instrument.ifo_separation] {
                b.sphere(base + Vec3::Z * height, CLOUD_RADIUS, colour);
            }
        }
        if selected {
            let ring = linear(palette.selection, 1.0);
            const STEPS: u32 = 48;
            for k in 0..STEPS {
                let at = |k: u32| {
                    let angle = TAU * f64::from(k) / f64::from(STEPS);
                    base + Vec3::new(0.55 * angle.cos(), 0.55 * angle.sin(), 0.01)
                };
                b.line(at(k), at(k + 1), 2.0, ring);
            }
        }
        b.origin = world_origin;
        b.end_part(Part::Tower(n));
    }

    let poses = cav_sim::Poses::new(scene);
    let path_pieces = crate::path::allowance_with(scene, &poses);
    for (n, body) in scene.bodies.iter().enumerate() {
        if hidden.contains(&body.label) {
            continue;
        }
        let selected = highlight == Some(Target::Body(n + 1));
        let pose = poses.pose(n, time);
        let at = pose.position;
        let radius = body.radius.max(BODY_RADIUS);
        let (from, until) = body.exists();
        let colour = linear(if selected { palette.selection } else { palette.body }, 1.0);
        // Its path, if it has one: cut by its curvature while the body exists, a repeating
        // motion over one period, within a cap of pieces (`crate::path`; S20: it was 96 pieces
        // across the timeline, which drew a quick circle as a square).
        let mut knots = Vec::new();
        if crate::path::has_path_with(scene, &poses, n) {
            let trail = linear(palette.trail, 1.0);
            let path = crate::path::path_with(scene, &poses, n, path_pieces);
            for piece in path.knots.windows(2) {
                b.line(piece[0].at, piece[1].at, 1.0, trail);
            }
            knots = path.knots;
        }
        // A body that turns carries its own axes (x red, y green, z blue) where it stands and at
        // up to AXES_AT_KNOTS knots of its path, so that its turning is seen on the path
        // (TASK-S6-09).
        if poses.is_turned(n) {
            let axes = |b: &mut Builder, centre: Vec3, turn: cav_core::Quat| {
                for (axis, rgb) in [(Vec3::X, 0xE05050), (Vec3::Y, 0x50C050), (Vec3::Z, 0x5080E0)] {
                    b.line(centre, centre + turn.rotate(axis) * AXES_LENGTH, 1.5, linear(rgb, 1.0));
                }
            };
            let every = knots.len().div_ceil(AXES_AT_KNOTS).max(1);
            for knot in knots.iter().step_by(every) {
                axes(&mut b, knot.at, poses.rotation(n, knot.t));
            }
            axes(&mut b, at, pose.rotation);
        }
        // Everything of the body from here is drawn turned, about its position.
        if !pose.rotation.is_identity() {
            b.turn = Some((at, pose.rotation));
        }
        // A body that does not exist at this moment is an outline of where it will be.
        let present = time >= from && time < until;
        let cubes = voxels.and_then(|v| v.bodies.iter().find(|c| c.body == n).map(|c| (v, c)));
        if let (Some((frame, cubes)), true) = (cubes, present) {
            let dark = !paper;
            let diverging = frame.colouring.field.diverging();
            let range = frame.range.unwrap_or((0.0, 1.0));
            // The draw mode: the voxels solid, as outlines under the surface, or not at all.
            let draw = frame.draw;
            let gpu_drawn_pieces = skip_filled_pieces && filled && cubes.pieces.is_some();
            let solid_cubes = filled && draw != BodyDraw::MeshOverVoxels;
            if draw.draws_voxels() && !gpu_drawn_pieces {
                if solid_cubes {
                    if !cubes.cubes.is_empty() {
                        if BODY_GREEDY_ENABLED.with(std::cell::Cell::get) {
                            let key = compute_body_mesh_key(cubes, range, diverging, dark);
                            let mesh = BODY_MESH_CACHE.with(|cache| {
                                if let Some(hit) = cache.borrow_mut().get(&key) {
                                    return hit;
                                }
                                let built =
                                    std::sync::Arc::new(build_body_local_mesh(cubes, range, diverging, dark));
                                cache.borrow_mut().insert(key, std::sync::Arc::clone(&built));
                                built
                            });
                            emit_body_local_mesh(&mut b, cubes.at, &mesh);
                        } else {
                            for cube in &cubes.cubes {
                                let rgb = cube.colour.unwrap_or_else(|| {
                                    crate::colour::of_value(cube.value, range, diverging, dark)
                                });
                                let hex =
                                    (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
                                let h = 0.5 * cube.side;
                                let d = Vec3::new(h, h, h);
                                b.cuboid(cube.centre - d, cube.centre + d, linear(hex, 1.0));
                            }
                        }
                    }
                } else {
                    for cube in &cubes.cubes {
                        let rgb = cube
                            .colour
                            .unwrap_or_else(|| crate::colour::of_value(cube.value, range, diverging, dark));
                        let hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
                        let h = 0.5 * cube.side;
                        let d = Vec3::new(h, h, h);
                        b.box_edges(cube.centre - d, cube.centre + d, 1.0, linear(hex, 1.0));
                    }
                }
            }
            // Each cut cell's piece, a little shrunk about its corners' mean so that each stands
            // apart, in the field's colour of its value (its fill).
            if let Some(pieces) = &cubes.pieces
                && !gpu_drawn_pieces
            {
                for &(i, value) in &pieces.drawn {
                    let piece = &pieces.surfaces[i];
                    let rgb = crate::colour::of_value(value, range, diverging, dark);
                    let hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
                    let tint = linear(hex, 1.0);
                    let count = (3 * piece.triangles.len()).max(1) as f64;
                    let mean =
                        piece.triangles.iter().flatten().fold(Vec3::ZERO, |m, p| m + *p) * (1.0 / count);
                    let place = |p: Vec3| cubes.at + piece.centre + mean + (p - mean) * PIECE_SHRINK;
                    for t in &piece.triangles {
                        let corners = t.map(place);
                        if filled {
                            let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
                            if normal.length() > 0.0 {
                                b.triangle(corners, [normal.normalised(); 3], tint);
                            }
                        } else {
                            for k in 0..3 {
                                b.line(corners[k], corners[(k + 1) % 3], 1.0, tint);
                            }
                        }
                    }
                }
            }
            // The shape's own triangles, moved to where the body is: solid and lit by their face
            // normals, or their edges in the styles that draw edges.
            if let Some(surface) = &cubes.surface {
                for t in &surface.triangles {
                    let corners = t.map(|p| cubes.at + p);
                    if filled {
                        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
                        if normal.length() > 0.0 {
                            b.triangle(corners, [normal.normalised(); 3], colour);
                        }
                    } else {
                        for k in 0..3 {
                            b.line(corners[k], corners[(k + 1) % 3], 1.0, colour);
                        }
                    }
                }
            }
            // What a section plane cuts: clipped blocks, or flat squares on a 2-D section, in the
            // field's colours like the cubes.
            for cell in &cubes.cells {
                let rgb = cell
                    .colour
                    .unwrap_or_else(|| crate::colour::of_value(cell.value, range, diverging, dark));
                let hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
                let (lo, hi) = inset(cell.lo, cell.hi);
                if filled {
                    b.cuboid(lo, hi, linear(hex, 1.0));
                } else {
                    b.box_edges(lo, hi, 1.0, linear(hex, 1.0));
                }
            }
            if selected {
                let (lo, hi) = cubes.cubes.iter().fold((at, at), |(lo, hi), c| {
                    let h = 0.5 * c.side;
                    (
                        Vec3::new(
                            lo.x.min(c.centre.x - h),
                            lo.y.min(c.centre.y - h),
                            lo.z.min(c.centre.z - h),
                        ),
                        Vec3::new(
                            hi.x.max(c.centre.x + h),
                            hi.y.max(c.centre.y + h),
                            hi.z.max(c.centre.z + h),
                        ),
                    )
                });
                b.box_edges(lo, hi, 2.0, linear(palette.selection, 1.0));
            }
            b.end_part(Part::Body(n));
            continue;
        }
        // A walker (TASK-S6-02): each bone's part as its box, at the bone's pose composed with the
        // body's, turned with it. (The voxels are the engine's and the read's; the picture of a
        // walker is its skeleton's boxes, which move with the gait.)
        if let Some(rig) = &body.rig {
            if !(skip_filled_rigs && filled && present) {
                let bone_poses = rig.transforms(time);
                for (bone, bone_pose) in rig.bones.iter().zip(&bone_poses) {
                    let rest_centre = Vec3::from_array(bone.centre);
                    let local = if bone_pose.rotation.is_identity() {
                        bone_pose.position + rest_centre
                    } else {
                        bone_pose.position + bone_pose.rotation.rotate(rest_centre)
                    };
                    let centre = if pose.rotation.is_identity() {
                        at + local
                    } else {
                        at + pose.rotation.rotate(local)
                    };
                    let (lo, hi) = bone
                        .part
                        .kind
                        .bounds()
                        .map_or((Vec3::new(-0.05, -0.05, -0.05), Vec3::new(0.05, 0.05, 0.05)), |a| {
                            (a.lo, a.hi)
                        });
                    b.turn = Some((centre, pose.rotation.mul(bone_pose.rotation)));
                    if filled && present {
                        b.cuboid(centre + lo, centre + hi, colour);
                    } else {
                        b.box_edges(centre + lo, centre + hi, if selected { 2.0 } else { 1.2 }, colour);
                    }
                }
            }
            b.end_part(Part::Body(n));
            continue;
        }
        if filled && present {
            b.sphere(at, radius, colour);
        }
        if !filled || !present || selected {
            const STEPS: u32 = 32;
            let ring = |axis: usize, k: u32| {
                let (sin, cos) = (TAU * f64::from(k) / f64::from(STEPS)).sin_cos();
                let reach = radius * if selected && filled && present { 1.6 } else { 1.0 };
                at + match axis {
                    0 => Vec3::new(cos, sin, 0.0),
                    1 => Vec3::new(cos, 0.0, sin),
                    _ => Vec3::new(0.0, cos, sin),
                } * reach
            };
            for axis in 0..3 {
                for k in 0..STEPS {
                    b.line(ring(axis, k), ring(axis, k + 1), if selected { 2.0 } else { 1.2 }, colour);
                }
            }
        }
        b.end_part(Part::Body(n));
    }

    // The overlays over voxel bodies: each box outlined in its level's colour.
    if let Some(frame) = voxels.filter(|v| !v.boxes.is_empty()) {
        for overlay in &frame.boxes {
            let colour = linear(LEVEL_COLOURS[usize::from(overlay.level) % LEVEL_COLOURS.len()], 1.0);
            b.box_edges(overlay.lo, overlay.hi, 1.0, colour);
        }
        b.end_part(Part::Overlay);
    }

    // Each cut cell's piece's centroid: a cross of [`CENTROID_MARK`] cells each way, in the
    // selection's colour.
    if let Some(frame) = voxels.filter(|v| !v.centroids.is_empty()) {
        let colour = linear(palette.selection, 1.0);
        for &(c, side) in &frame.centroids {
            let reach = CENTROID_MARK * side;
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                b.line(c - axis * reach, c + axis * reach, 1.5, colour);
            }
        }
        b.end_part(Part::Overlay);
    }

    // The whole tree: every node's box in the colour of its depth, on the sequential map over the
    // depths drawn, and as opaque as its depth's fade says.
    if let (Some(frame), Some(asked)) = (voxels, voxels.and_then(|v| v.tree_overlay)) {
        let xray = style == DrawStyle::XRay;
        let range = frame.depths.unwrap_or((0, 0));
        let background = linear(palette.background, 1.0);
        for node in &frame.tree {
            let alpha = cav_sim::voxel_view::opacity(node.depth, range, asked.fade) as f32;
            let colour = tree_colour(node.depth, range, !paper);
            // X-ray adds light scaled by alpha; the opaque styles have no blending, so a faint
            // line is drawn as that much of its colour over the background.
            let (edge, face) = if xray {
                (
                    [colour[0], colour[1], colour[2], alpha],
                    Some([colour[0], colour[1], colour[2], TREE_FACE * alpha]),
                )
            } else {
                (mix(background, colour, alpha), None)
            };
            b.box_edges(node.lo, node.hi, 1.0, edge);
            if let (true, Some(face)) = (asked.faces, face) {
                b.cuboid(node.lo, node.hi, face);
            }
        }
        b.end_part(Part::Tree);
    }

    if let Some(floor) = &scene.floor {
        let selected = highlight == Some(Target::Floor);
        let period = 100.0;
        b.out.ground = Some(Ground {
            height: (floor.height - origin.z) as f32,
            phase: [origin.x.rem_euclid(period) as f32, origin.y.rem_euclid(period) as f32],
            surface: linear(palette.ground, 1.0),
            // A selected floor is tinted, not lit up: its grid covers most of the picture.
            line: if selected {
                mix(linear(palette.ground_line, 1.0), linear(palette.selection, 1.0), 0.18)
            } else {
                linear(palette.ground_line, 1.0)
            },
        });
    }
    // The world's base (`world.base`, TASK-S5-13): the plane as the infinite floor is, a hair
    // below its surface so that what is cut flush into it (a ditch's top) wins the depth test;
    // the planet as a curved grid out to its equator. A scene's own floor, when it has one, is
    // the ground drawn.
    match scene.world.as_ref().map(|w| &w.base) {
        Some(cav_sim::world::BaseSpec::Plane { surface, .. }) if b.out.ground.is_none() => {
            let period = 100.0;
            b.out.ground = Some(Ground {
                height: (surface - origin.z - PLANE_BELOW) as f32,
                phase: [origin.x.rem_euclid(period) as f32, origin.y.rem_euclid(period) as f32],
                surface: linear(palette.ground, 1.0),
                line: linear(palette.ground_line, 1.0),
            });
        }
        Some(cav_sim::world::BaseSpec::Sphere { radius, .. }) => {
            planet_grid(&mut b, *radius, linear(palette.ground_line, 1.0));
        }
        _ => {}
    }
    if let (Some(Target::WorldPiece(n)), Some(world)) = (highlight, &scene.world)
        && let Some(piece) = n.checked_sub(1).and_then(|i| world.pieces.get(i))
    {
        let boxed = piece.bounds();
        b.box_edges(boxed.lo, boxed.hi, 2.0, linear(palette.selection, 1.0));
        b.end_part(Part::Overlay);
    }
    b.out
}

/// How far below a plane base's surface its ground is drawn, metres.
pub const PLANE_BELOW: f64 = 0.004;
/// Segments a planet's grid draws each of its circles of latitude with.
pub const PLANET_RING_SEGMENTS: u32 = 96;
/// Meridians a planet's grid draws.
pub const PLANET_MERIDIANS: u32 = 24;

/// The arc distances from the pole, metres, of a planet's circles of latitude: 1 to 9 times each
/// power of ten from 10 m up to a quarter of its circumference (the equator), so the grid is fine
/// near the array and reaches the horizon in about forty circles.
#[must_use]
pub fn planet_rings(radius: f64) -> Vec<f64> {
    let quarter = 0.5 * std::f64::consts::PI * radius;
    let mut out = Vec::new();
    let mut decade = 10.0;
    while decade < quarter && out.len() < 200 {
        for k in 1..10 {
            let arc = decade * f64::from(k);
            if arc >= quarter {
                break;
            }
            out.push(arc);
        }
        decade *= 10.0;
    }
    out.push(quarter);
    out
}

/// The point of a planet of `radius` (centre `(0, 0, −radius)`) at arc `arc` metres from its pole
/// towards the azimuth `phi` radians (from east, anticlockwise), the world's frame. Its height
/// below the pole is formed as `2R sin²(θ/2)`, without the cancellation of `R − R cos θ`.
#[must_use]
pub fn on_planet(radius: f64, arc: f64, phi: f64) -> Vec3 {
    let theta = arc / radius;
    let (s, c) = phi.sin_cos();
    let across = radius * theta.sin();
    let half = (0.5 * theta).sin();
    Vec3::new(across * c, across * s, -2.0 * radius * half * half)
}

/// A planet's grid: its circles of latitude ([`planet_rings`]) and [`PLANET_MERIDIANS`]
/// meridians, as lines of `colour`.
fn planet_grid(b: &mut Builder, radius: f64, colour: [f32; 4]) {
    let rings = planet_rings(radius);
    let azimuth = |k: u32, n: u32| std::f64::consts::TAU * f64::from(k) / f64::from(n);
    for &arc in &rings {
        for k in 0..PLANET_RING_SEGMENTS {
            let (p, q) = (azimuth(k, PLANET_RING_SEGMENTS), azimuth(k + 1, PLANET_RING_SEGMENTS));
            b.line(on_planet(radius, arc, p), on_planet(radius, arc, q), 1.0, colour);
        }
    }
    for m in 0..PLANET_MERIDIANS {
        let phi = azimuth(m, PLANET_MERIDIANS);
        let mut from = 0.0;
        for &arc in &rings {
            // Each piece at most a twentieth of a radian of arc, so its chord stays on the sphere.
            let pieces = ((arc - from) / (0.05 * radius)).ceil().max(1.0) as u32;
            for p in 0..pieces {
                let at = |q: u32| from + (arc - from) * f64::from(q) / f64::from(pieces);
                b.line(on_planet(radius, at(p), phi), on_planet(radius, at(p + 1), phi), 1.0, colour);
            }
            from = arc;
        }
    }
    b.end_part(Part::Base);
}

/// The colour of a world overlay's box (`overlay octree|level|tower|ledger`, linear light): by its
/// level on the sequential map over `levels` (the levels drawn); by its tower's colour; or by its
/// share of the ledger on the sequential map of its base-10 logarithm over `shares` (the least
/// and greatest drawn), an opened chunk (no share: read leaf by leaf) grey.
#[must_use]
pub fn lod_box_colour(
    b: &cav_sim::world::lod_view::LodBox,
    overlay: cav_sim::world::lod_view::WorldOverlay,
    levels: (i8, i8),
    shares: (f64, f64),
    dark: bool,
) -> [f32; 4] {
    use cav_sim::world::lod_view::WorldOverlay;
    let rgb = match overlay {
        WorldOverlay::Tower => b.tower.map_or([0x80; 3], tower_srgb),
        WorldOverlay::Ledger if b.share > 0.0 => {
            crate::colour::of_value(b.share.log10(), (shares.0.log10(), shares.1.log10()), false, dark)
        }
        WorldOverlay::Ledger => [0x6a; 3],
        _ => crate::colour::of_value(
            f64::from(b.level),
            (f64::from(levels.0), f64::from(levels.1)),
            false,
            dark,
        ),
    };
    linear((u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]), 1.0)
}

/// `things` with a world overlay's boxes (`lod`'s, [`cav_sim::world::lod_view::LodFrame`]) added as
/// outlines, relative to `origin`, as one more part.
#[must_use]
pub fn with_lod(
    mut things: Drawables,
    lod: Option<&cav_sim::world::lod_view::LodFrame>,
    origin: Vec3,
    style: DrawStyle,
) -> Drawables {
    let Some(lod) = lod.filter(|l| !l.boxes.is_empty()) else { return things };
    let dark = style != DrawStyle::Paper;
    let levels = (lod.levels.first().copied().unwrap_or(0), lod.levels.last().copied().unwrap_or(0));
    let shares = lod
        .boxes
        .iter()
        .map(|b| b.share)
        .filter(|s| *s > 0.0)
        .fold((f64::INFINITY, 0f64), |(a, b), s| (a.min(s), b.max(s)));
    let mut b = Builder { origin, out: std::mem::take(&mut things), turn: None };
    for item in &lod.boxes {
        let colour = lod_box_colour(item, lod.overlay, levels, shares, dark);
        b.box_edges(item.boxed.lo, item.boxed.hi, 1.0, colour);
    }
    b.end_part(Part::Overlay);
    b.out
}

/// Appends listener, source, ray, and reverberation-probe debug overlay lines onto `things`
/// (`TASK-S31-11`). When both `show_rays` and `show_probes` are `false`, or `audio` is `None`,
/// returns `things` untouched with zero added lines.
#[must_use]
pub fn with_audio_overlay(
    mut things: Drawables,
    audio: Option<&cav_sim::AudioOverlayFrame>,
    origin: Vec3,
    style: DrawStyle,
    show_rays: bool,
    show_probes: bool,
) -> Drawables {
    if !show_rays && !show_probes {
        return things;
    }
    let Some(audio) = audio else {
        return things;
    };
    let dark = style != DrawStyle::Paper;
    let mut b = Builder { origin, out: std::mem::take(&mut things), turn: None };
    let mut added = false;

    if audio.has_listener {
        let lp = Vec3::from_array(audio.listener_pos);
        let fwd = Vec3::from_array(audio.listener_forward);
        let right = Vec3::from_array(audio.listener_right);
        let up = right.cross(fwd).normalised();
        let head_colour = linear(if dark { 0xf5_f5f5 } else { 0x1b_1917 }, 1.0);
        let fwd_colour = linear(0x46_d17a, 1.0);
        let right_colour = linear(0xf0_962e, 1.0);
        let left_colour = linear(0x3d_9bff, 1.0);
        b.line(lp - up * 0.22, lp + up * 0.22, 2.0, head_colour);
        b.line(lp, lp + fwd * 0.55, 2.4, fwd_colour);
        b.line(lp, lp + right * 0.30, 2.2, right_colour);
        b.line(lp, lp - right * 0.30, 2.2, left_colour);
        added = true;
    }

    if show_rays {
        for src in audio.sources.iter().take(cav_sim::MAX_SCENE_EMITTERS) {
            let sp = Vec3::from_array(src.position);
            let hex = if src.culled {
                0x6a_6a6a
            } else if src.occluded {
                0xf0_962e
            } else {
                0x46_d17a
            };
            let colour = linear(hex, 1.0);
            let r = 0.20;
            let px = Vec3::new(r, 0.0, 0.0);
            let py = Vec3::new(0.0, r, 0.0);
            let pz = Vec3::new(0.0, 0.0, r);
            for (a, c) in [
                (sp + px, sp + py),
                (sp + py, sp - px),
                (sp - px, sp - py),
                (sp - py, sp + px),
                (sp + pz, sp + px),
                (sp + pz, sp - px),
                (sp + pz, sp + py),
                (sp + pz, sp - py),
                (sp - pz, sp + px),
                (sp - pz, sp - px),
                (sp - pz, sp + py),
                (sp - pz, sp - py),
            ] {
                b.line(a, c, 1.8, colour);
            }
            added = true;
        }

        for ray in audio.rays.iter().take(cav_sim::MAX_AUDIO_OVERLAY_RAYS) {
            let (hex, width) = match ray.kind {
                cav_sim::AudioRayKind::DirectClear => (0x46_d17a, 1.8),
                cav_sim::AudioRayKind::DirectOccluded => (0xe0_5252, 1.8),
                cav_sim::AudioRayKind::Diffraction => (0xf5_c542, 1.8),
                cav_sim::AudioRayKind::EchoReflection => (0x56_b4e9, 1.4),
                cav_sim::AudioRayKind::EchoFanHit => (0x3a_8f8f, 1.0),
            };
            b.line(Vec3::from_array(ray.start), Vec3::from_array(ray.end), width, linear(hex, 1.0));
            added = true;
        }
    }

    if show_probes {
        for probe in audio.probes.iter().take(cav_sim::MAX_AUDIO_OVERLAY_PROBES) {
            let p = Vec3::from_array(probe.position);
            let half = 0.12 * probe.cell_size_m.clamp(0.25, 4.0);
            let colour = if probe.in_solid {
                linear(0x55_5555, 0.7)
            } else {
                let rgb = crate::colour::of_value(probe.t60_mid_s.clamp(0.0, 4.0), (0.0, 4.0), false, dark);
                linear((u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]), 1.0)
            };
            let d = Vec3::new(half, half, half);
            b.box_edges(p - d, p + d, 1.2, colour);
            added = true;
        }
    }

    if added {
        b.end_part(Part::Overlay);
    }
    b.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::dev;

    fn towers(d: &Drawables) -> usize {
        d.parts.iter().filter(|(p, ..)| matches!(p, Part::Tower(_))).count()
    }

    fn has_room(d: &Drawables) -> bool {
        d.parts.iter().any(|(p, ..)| *p == Part::Room)
    }

    #[test]
    fn bodies_are_drawn_where_they_are_at_the_playhead() {
        let scene = dev::pass();
        let body = |d: &Drawables| {
            let n = d.parts.iter().position(|(p, ..)| *p == Part::Body(0)).expect("the body is a part");
            let (first, last) = (d.parts[n - 1].2, d.parts[n].2);
            d.triangles[first..last].to_vec()
        };
        // The centre of the body's sphere, from its triangles' corners.
        let centre = |d: &Drawables| {
            let corners = body(d);
            let sum = corners.iter().fold([0.0f64; 3], |s, v| {
                [
                    s[0] + f64::from(v.position[0]),
                    s[1] + f64::from(v.position[1]),
                    s[2] + f64::from(v.position[2]),
                ]
            });
            sum.map(|c| c / corners.len() as f64)
        };
        for time in [0.0, 4.0, 10.0] {
            let d = drawables_at(&scene, DrawStyle::Shaded, None, Vec3::ZERO, time);
            let [x, y, z] = centre(&d);
            let expected = [10.0, 0.0, -10.0 + 2.5 * time];
            assert!(
                (x - expected[0]).abs() < 1e-3 && y.abs() < 1e-3 && (z - expected[2]).abs() < 1e-3,
                "{time}: {x} {y} {z}"
            );
            assert_eq!(body(&d).len(), 8 * 16 * 3, "a sphere of 128 faces");
        }
        // Its path is drawn too: the void's lines, and the pass's one. (Rewritten in S20,
        // TASK-S20-08: this expected 96 lines, the pieces the old rule cut every path into
        // across the timeline. A path is now cut by its curvature, and a straight pass from its
        // start to its stop is one straight line.)
        let lines =
            |scene: &SceneSpec| drawables_at(scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0).lines.len();
        assert_eq!(lines(&scene) - lines(&dev::void()), 1);
        // A mass at rest has no trail; selected, it has rings round it and the selection's colour.
        let point = dev::point();
        assert_eq!(lines(&point), lines(&SceneSpec::room()));
        let selected = drawables_at(&point, DrawStyle::Shaded, Some(Target::Body(1)), Vec3::ZERO, 0.0);
        assert_eq!(selected.lines.len() - lines(&point), 3 * 32);
        assert_ne!(
            body(&selected)[0].colour,
            body(&drawables(&point, DrawStyle::Shaded, None, Vec3::ZERO))[0].colour
        );
        // A body that does not exist yet is an outline, not a solid.
        let flash = dev::flash();
        assert!(body(&drawables_at(&flash, DrawStyle::Shaded, None, Vec3::ZERO, 1.0)).is_empty());
        assert!(!body(&drawables_at(&flash, DrawStyle::Shaded, None, Vec3::ZERO, 4.5005)).is_empty());
        // Control: with no bodies there is no such part.
        let none = drawables(&dev::void(), DrawStyle::Shaded, None, Vec3::ZERO);
        assert!(!none.parts.iter().any(|(p, ..)| matches!(p, Part::Body(_))));
    }

    /// The rule a path was drawn by until S20, kept for the control arm of
    /// `a_drawn_path_follows_its_motion`: 96 straight pieces across the timeline (at most
    /// 10⁴ s of it), whatever the motion. The pieces' knots.
    fn old_rule(motion: &cav_sim::Motion, gravity: f64, duration: f64) -> Vec<crate::path::Knot> {
        (0..=96)
            .map(|k| {
                let t = duration.min(1.0e4) * f64::from(k) / 96.0;
                crate::path::Knot { t, at: Vec3::from_array(motion.position(t, gravity)) }
            })
            .collect()
    }

    /// The largest sag of the chords between `knots`: how far the path's point at the middle of
    /// each piece's time is from the piece's chord, metres.
    fn midpoint_sag(motion: &cav_sim::Motion, gravity: f64, knots: &[crate::path::Knot]) -> f64 {
        knots
            .windows(2)
            .map(|w| {
                let middle = Vec3::from_array(motion.position(0.5 * (w[0].t + w[1].t), gravity));
                let chord = w[1].at - w[0].at;
                let along = if chord.dot(chord) > 0.0 {
                    ((middle - w[0].at).dot(chord) / chord.dot(chord)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (middle - (w[0].at + chord * along)).length()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_drawn_path_follows_its_motion() {
        use crate::path;
        use cav_sim::{BodySpec, Motion};
        // D1 (`docs/slices/S20.md` §4). Criterion, written before measuring: a circle of radius
        // 2 m at 0.01, 1 and 50 Hz over 12 s is drawn with every vertex on the path to 1e-9 m
        // and every chord's sag at most 1 % of the radius; a body that appears at 3 s and
        // vanishes at 5 s draws no line outside those times. Controls: the old rule (96 pieces
        // across the timeline) has a sag of over 25 % of the radius at 50 Hz (the square); the
        // count of lines stays under the cap.
        let (radius, centre) = (2.0, [1.0, -1.0, 3.0]);
        let ring = |frequency: f64| Motion::Circular {
            centre,
            u: [radius, 0.0, 0.0],
            v: [0.0, radius, 0.0],
            frequency,
            phase: 0.0,
        };
        let scene_of = |body: BodySpec| {
            let mut scene = dev::void();
            scene.duration = 12.0;
            scene.bodies = vec![body];
            assert_eq!(scene.validate(), Ok(()));
            scene
        };
        let gravity = dev::void().array.instrument.gravity;
        let lines = |scene: &SceneSpec| drawables(scene, DrawStyle::Shaded, None, Vec3::ZERO).lines;
        let bare = lines(&dev::void()).len();
        for frequency in [0.01, 1.0, 50.0] {
            let motion = ring(frequency);
            let scene = scene_of(BodySpec::moving("ring", 10.0, motion.clone()));
            let drawn = path::path(&scene, 0, path::allowance(&scene));
            assert!(!drawn.capped, "{frequency} Hz: {} pieces", drawn.pieces());
            // Every vertex on the path: where the motion is at its time, and on the circle.
            let mut off: f64 = 0.0;
            for knot in &drawn.knots {
                assert!((0.0..=12.0).contains(&knot.t), "{frequency} Hz: a vertex at {} s", knot.t);
                let on = Vec3::from_array(motion.position(knot.t, gravity));
                let from_centre = (knot.at - Vec3::from_array(centre)).length();
                off = off.max((knot.at - on).length()).max((from_centre - radius).abs());
            }
            assert!(off <= 1e-9, "{frequency} Hz: a vertex {off} m off the path");
            // Every chord's sag: for a circle, r·(1 − cos(Δθ/2)) exactly; and as measured.
            let exact = drawn
                .knots
                .windows(2)
                .map(|w| radius * (1.0 - (std::f64::consts::PI * frequency * (w[1].t - w[0].t)).cos()))
                .fold(0.0, f64::max);
            let measured = midpoint_sag(&motion, gravity, &drawn.knots);
            assert!(exact <= 0.01 * radius, "{frequency} Hz: a sag of {exact} m");
            assert!((measured - exact).abs() < 1e-9, "{measured} against {exact}");
            // What is drawn: the whole circle once when a turn fits in the timeline, else the
            // arc the timeline covers.
            let turned = frequency * (drawn.knots[drawn.pieces()].t - drawn.knots[0].t);
            assert!((turned - (frequency * 12.0).min(1.0)).abs() < 1e-12, "{frequency} Hz: {turned} turns");
            // And these pieces are the lines the scene draws for it.
            let all = lines(&scene);
            assert_eq!(all.len() - bare, drawn.pieces(), "{frequency} Hz");
            for knot in &drawn.knots {
                let at = knot.at.to_f32();
                assert!(all.iter().any(|l| l.a == at || l.b == at), "{frequency} Hz: a vertex not drawn");
            }
            // Controls: the old rule at 50 Hz is the square; the lines are under the cap.
            let old = midpoint_sag(&motion, gravity, &old_rule(&motion, gravity, 12.0));
            println!(
                "{frequency} Hz: {} pieces, sag {:.4} % of the radius (the old rule: 96 pieces, {:.2} %)",
                drawn.pieces(),
                100.0 * exact / radius,
                100.0 * old / radius
            );
            if frequency == 50.0 {
                assert!(old > 0.25 * radius, "control: the old rule's sag is {old} m");
            }
            assert!(drawn.pieces() <= path::PATH_PIECES && drawn.pieces() >= 4);
        }
        // A body that appears at 3 s and vanishes at 5 s draws nothing outside: on a slow
        // circle, the arc of those two seconds; on a quick one, one turn from when it appears.
        for (frequency, until) in [(0.01, 5.0), (1.0, 4.0), (50.0, 3.02)] {
            let body = BodySpec {
                appears: Some(3.0),
                vanishes: Some(5.0),
                ..BodySpec::moving("ring", 10.0, ring(frequency))
            };
            let scene = scene_of(body);
            let drawn = path::path(&scene, 0, path::allowance(&scene));
            let times: Vec<f64> = drawn.knots.iter().map(|k| k.t).collect();
            assert!(times.iter().all(|t| (3.0..=5.0).contains(t)), "{frequency} Hz: {times:?}");
            assert_eq!(times[0], 3.0);
            assert!((times[times.len() - 1] - until).abs() < 1e-12, "{frequency} Hz: to {:?}", times.last());
            // (Not yet there at the playhead, the body itself is an outline of lines: the same
            // body at rest draws those and no path.)
            let mut still = scene.clone();
            still.bodies[0].motion = Motion::Static { position: centre };
            assert_eq!(lines(&scene).len() - lines(&still).len(), drawn.pieces());
        }
        // A body that is never there in the timeline has no path at all.
        let late = scene_of(BodySpec { appears: Some(20.0), ..BodySpec::moving("ring", 10.0, ring(1.0)) });
        let mut still = late.clone();
        still.bodies[0].motion = Motion::Static { position: centre };
        assert_eq!(lines(&late).len(), lines(&still).len());
        // The cap: a thousand quick circles share the scene's pieces and stay under them; a
        // path that cannot be drawn within its share is reported, never silently coarse.
        let mut crowd = dev::void();
        crowd.duration = 12.0;
        crowd.bodies = (0..1000).map(|n| BodySpec::moving(&format!("ring {n}"), 10.0, ring(50.0))).collect();
        assert_eq!(path::allowance(&crowd), path::SCENE_PATH_PIECES / 1000);
        let drawn = lines(&crowd).len() - bare;
        assert!((1000 * 16..=path::SCENE_PATH_PIECES).contains(&drawn), "{drawn} lines");
        assert!(decimation(&crowd).is_empty(), "each fits its share: {:?}", decimation(&crowd));
        let buzz = |tilt_frequency: f64| Motion::Sphere {
            centre,
            radius: 1.5,
            tilt: 60.0,
            tilt_frequency,
            spin_frequency: 0.073 * tilt_frequency,
        };
        let mut scene = scene_of(BodySpec::moving("buzz", 10.0, buzz(300.0)));
        assert_eq!(lines(&scene).len() - bare, path::PATH_PIECES, "drawn at its cap");
        assert_eq!(decimation(&scene), ["the path of `buzz` is drawn coarsely: 4096 pieces, its cap"]);
        // Control: the same body slow enough is drawn in full, and nothing is reported.
        scene.bodies[0].motion = buzz(0.3);
        assert!(lines(&scene).len() - bare < path::PATH_PIECES);
        assert!(decimation(&scene).is_empty());
    }

    #[test]
    fn a_path_of_ten_thousand_periods_is_built_within_its_cap() {
        use crate::path;
        use cav_sim::Motion;
        // S20 §6 (recorded, not gated): the time to cut the path of a body that goes round 10⁴
        // times in the timeline, within the cap of pieces. Two cases: a circle (one period is
        // drawn), and a motion that never repeats (it meets its cap). The times are printed;
        // the count of pieces is what is held.
        let ring = Motion::Circular {
            centre: [0.0; 3],
            u: [2.0, 0.0, 0.0],
            v: [0.0, 2.0, 0.0],
            frequency: 1000.0,
            phase: 0.0,
        };
        let buzz = Motion::Sphere {
            centre: [0.0; 3],
            radius: 1.5,
            tilt: 60.0,
            tilt_frequency: 1000.0,
            spin_frequency: 0.37,
        };
        for (name, motion, capped) in [("a circle", ring, false), ("a forced sphere", buzz, true)] {
            let mut one = dev::void();
            one.duration = 10.0;
            one.bodies = vec![cav_sim::BodySpec::moving("b", 1.0, motion)];
            let build = || path::path(&one, 0, path::PATH_PIECES);
            let drawn = build();
            assert_eq!(drawn.capped, capped, "{name}");
            assert!(
                drawn.pieces() >= 16 && drawn.pieces() <= path::PATH_PIECES,
                "{name}: {}",
                drawn.pieces()
            );
            // The median of 21 builds.
            let mut times: Vec<f64> = (0..21)
                .map(|_| {
                    let started = std::time::Instant::now();
                    std::hint::black_box(build());
                    started.elapsed().as_secs_f64()
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "path of 10^4 periods, {name}: {} pieces in {:.1} µs (the budget: 2000 µs)",
                drawn.pieces(),
                1.0e6 * times[10]
            );
        }
    }

    #[test]
    fn a_voxel_body_is_drawn_as_its_leaves() {
        use cav_sim::voxel_view::{Colouring, LeafField, Overlay, voxel_frame};
        let scene = dev::sphere();
        let trees: Vec<_> = scene
            .bodies
            .iter()
            .map(|b| b.shape.as_ref().map(|s| std::sync::Arc::new(s.tree(b.mass, &scene.materials).unwrap())))
            .collect();
        let leaves = trees[0].as_ref().unwrap().leaves.len();
        let body = |d: &Drawables, n: usize| {
            let at = d.parts.iter().position(|(p, ..)| *p == Part::Body(n)).unwrap();
            let (start, end) = (if at == 0 { 0 } else { d.parts[at - 1].2 }, d.parts[at].2);
            d.triangles[start..end].to_vec()
        };
        let frame = voxel_frame(
            &scene,
            &trees,
            Colouring { field: LeafField::Height, tower: 0 },
            Overlay::default(),
            0.0,
        );
        let d = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&frame));
        // Exposed faces only, greedy-merged (`TASK-S25-46`, `WL-M4`): strictly fewer than 12
        // triangles (36 corners) a leaf, at least 3× fewer on the sphere, and the analytic sphere
        // still a sphere.
        assert_eq!(body(&d, 0).len() % 3, 0);
        assert!(
            !body(&d, 0).is_empty() && body(&d, 0).len() * 3 <= 36 * leaves,
            "{} corners for {leaves} leaves",
            body(&d, 0).len()
        );
        assert_eq!(body(&d, 1).len(), 8 * 16 * 3);
        // Coloured by the field: the highest leaf and the lowest are not the same colour.
        let colours: std::collections::HashSet<[u32; 4]> =
            body(&d, 0).iter().map(|v| v.colour.map(f32::to_bits)).collect();
        assert!(colours.len() > 3, "{} colours", colours.len());
        // Overlays: twelve edges a box.
        let with = voxel_frame(
            &scene,
            &trees,
            Colouring::default(),
            Overlay { leaves: true, ..Overlay::default() },
            0.0,
        );
        let lines = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&with)).lines.len();
        let without =
            drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&frame)).lines.len();
        assert_eq!(lines - without, 12 * leaves);
        // Control: without the frame the voxel body is drawn as any body, a sphere.
        assert_eq!(body(&drawables(&scene, DrawStyle::Shaded, None, Vec3::ZERO), 0).len(), 8 * 16 * 3);
    }

    #[test]
    fn a_tree_node_is_drawn_in_its_depth_s_colour_and_opacity() {
        use cav_sim::voxel_view::{Colouring, Fade, Overlay, TreeOverlay, voxel_frame};
        let scene = dev::sphere();
        let trees: Vec<_> = scene
            .bodies
            .iter()
            .map(|b| b.shape.as_ref().map(|s| std::sync::Arc::new(s.tree(b.mass, &scene.materials).unwrap())))
            .collect();
        let tree_lines = |style: DrawStyle, fade: Fade, faces: bool| {
            let overlay = Overlay {
                tree: Some(TreeOverlay { fade, faces, ..TreeOverlay::default() }),
                ..Overlay::default()
            };
            let frame = voxel_frame(&scene, &trees, Colouring::default(), overlay, 0.0);
            let d = drawables_with(&scene, style, None, Vec3::ZERO, 0.0, Some(&frame));
            let at = d.parts.iter().position(|(p, ..)| *p == Part::Tree).expect("a tree part");
            let (l0, t0) = if at == 0 { (0, 0) } else { (d.parts[at - 1].1, d.parts[at - 1].2) };
            (
                frame,
                d.lines[l0..d.parts[at].1].to_vec(),
                d.triangles.len() - t0 - (d.triangles.len() - d.parts[at].2),
            )
        };
        let (frame, lines, faces) = tree_lines(DrawStyle::XRay, Fade::Off, false);
        let range = frame.depths.unwrap();
        assert!(range.1 >= 2, "a tree of several depths: {range:?}");
        assert_eq!((lines.len(), faces), (12 * frame.tree.len(), 0));
        // Each node's twelve edges are its depth's colour on the map, whole.
        for (node, edges) in frame.tree.iter().zip(lines.chunks(12)) {
            let want = tree_colour(node.depth, range, true);
            assert!(
                edges.iter().all(|e| e.colour == [want[0], want[1], want[2], 1.0]),
                "depth {}",
                node.depth
            );
        }
        // Control: the shallowest and the deepest are not one colour.
        assert_ne!(tree_colour(range.0, range, true), tree_colour(range.1, range, true));
        // Fading with depth in x-ray: alpha rises with depth, the deepest whole; faces when asked.
        let (frame, lines, faces) = tree_lines(DrawStyle::XRay, Fade::Deep, true);
        assert_eq!(faces, 36 * frame.tree.len());
        let alpha = |depth: u8| {
            let n = frame.tree.iter().position(|b| b.depth == depth).unwrap();
            lines[12 * n].colour[3]
        };
        for depth in range.0..range.1 {
            assert!(alpha(depth) < alpha(depth + 1), "{depth}");
        }
        assert_eq!(alpha(range.1), 1.0);
        // In an opaque style a faint line is that much of its colour over the background: the
        // shallowest is nearer the background than the deepest is, and no faces are drawn.
        let (frame, lines, faces) = tree_lines(DrawStyle::Shaded, Fade::Deep, true);
        assert_eq!(faces, 0);
        let bg = linear(DARK.background, 1.0);
        let off = |n: usize| {
            let c = lines[12 * n].colour;
            (0..3).map(|i| (c[i] - bg[i]).abs()).sum::<f32>()
        };
        let want = tree_colour(range.0, range, true);
        let shallow = (0..3).map(|i| (want[i] - bg[i]).abs()).sum::<f32>();
        assert!((off(0) - cav_sim::voxel_view::FAINTEST as f32 * shallow).abs() < 1e-4, "{}", off(0));
        assert_eq!(frame.tree[0].depth, range.0);
    }

    #[test]
    fn drawables_follow_the_spec() {
        let origin = Vec3::new(0.0, 0.0, 5.0);
        let room = drawables(&SceneSpec::room(), DrawStyle::Shaded, None, origin);
        let void = drawables(&dev::void(), DrawStyle::Shaded, None, origin);
        let floor = drawables(&dev::infinite_floor(), DrawStyle::Shaded, None, origin);
        assert_eq!((towers(&room), has_room(&room), room.ground.is_some()), (5, true, false));
        assert_eq!((towers(&void), has_room(&void), void.ground.is_some()), (5, false, false));
        assert_eq!((towers(&floor), has_room(&floor), floor.ground.is_some()), (5, false, true));
        // The room is exactly what the void lacks: 22 grid lines, 12 edges and a floor panel.
        assert_eq!(room.lines.len() - void.lines.len(), 11 + 11 + 12);
        assert_eq!(room.triangles.len() - void.triangles.len(), 6);
        // The towers are the same in every scene (the room part comes first, so compare the tails).
        assert_eq!(room.lines[34..], void.lines[..]);
        assert_eq!(floor.lines, void.lines);
        // Each tower: its baseline and 11 ticks of two strokes; a tower more is a part more.
        assert_eq!(void.lines.len(), 5 * (1 + 2 * 11));
        let mut six = dev::void();
        six.array.towers.push(cav_sim::TowerSpec::at("tower 6", [2.0, 2.0, 0.0]));
        assert_eq!(towers(&drawables(&six, DrawStyle::Shaded, None, origin)), 6);
        // The floor's surface is where the spec puts it, relative to the target.
        assert_eq!(floor.ground.unwrap().height, -5.0);
        // Nothing is NaN, and triangles come in threes.
        assert!(room.lines.iter().all(|l| l.a.iter().chain(&l.b).all(|v| v.is_finite())));
        assert!(room.triangles.iter().all(|v| v.position.iter().chain(&v.normal).all(|c| c.is_finite())));
        assert_eq!(room.triangles.len() % 3, 0);
    }

    #[test]
    fn a_world_s_base_is_drawn() {
        let origin = Vec3::new(1.0, 2.0, 5.0);
        let part = |d: &Drawables, p: Part| d.parts.iter().any(|(q, ..)| *q == p);
        // The plane: the ground a hair under its surface, and nothing else added.
        let plane = drawables(&dev::plane(), DrawStyle::Shaded, None, origin);
        let ground = plane.ground.expect("the plane is the ground");
        assert!((f64::from(ground.height) - (0.0 - 5.0 - PLANE_BELOW)).abs() < 1e-6);
        assert!(!part(&plane, Part::Base));
        // The planet: its grid, every line on the sphere (to the f32 of the target-relative
        // ends), the rings out to the equator, no flat ground.
        let planet = drawables(&dev::planet(), DrawStyle::Shaded, None, origin);
        assert!(planet.ground.is_none() && part(&planet, Part::Base));
        let radius = 2.0e4;
        let rings = planet_rings(radius);
        assert!(
            rings.len() < 60 && (rings[rings.len() - 1] - 0.5 * std::f64::consts::PI * radius).abs() < 1e-6
        );
        let grid: Vec<&Line> = planet.lines.iter().filter(|l| l.width == 1.0).collect();
        assert!(grid.len() >= rings.len() * PLANET_RING_SEGMENTS as usize);
        for line in &grid {
            for end in [line.a, line.b] {
                let p = origin + Vec3::new(f64::from(end[0]), f64::from(end[1]), f64::from(end[2]));
                let off = (p - Vec3::new(0.0, 0.0, -radius)).length() - radius;
                // f32 keeps 24 bits: 2e4 m to about 1 mm.
                assert!(off.abs() < 5e-3 * (1.0 + p.length() / 1e3), "{off} at {p:?}");
            }
        }
        // The pole is on the surface and a ring 10 m out drops by its sagitta.
        assert_eq!(on_planet(radius, 0.0, 0.3).z, 0.0);
        assert!((on_planet(radius, 10.0, 0.0).z + 100.0 / (2.0 * radius)).abs() < 1e-9);
        // Control: a patch draws neither.
        let mut patch = dev::planet();
        patch.world.as_mut().unwrap().base = cav_sim::world::BaseSpec::Patch;
        let patch = drawables(&patch, DrawStyle::Shaded, None, origin);
        assert!(patch.ground.is_none() && !part(&patch, Part::Base));
    }

    #[test]
    fn styles_and_selection_change_what_is_built() {
        let scene = SceneSpec::room();
        let build = |style, highlight| drawables(&scene, style, highlight, Vec3::ZERO);
        let shaded = build(DrawStyle::Shaded, None);
        // Wireframe has the same lines and no surfaces.
        let wire = build(DrawStyle::Wireframe, None);
        assert!(wire.triangles.is_empty() && !shaded.triangles.is_empty());
        assert_eq!(wire.lines, shaded.lines);
        // Paper is light with dark ink; the dark styles are the reverse.
        let paper = build(DrawStyle::Paper, None);
        assert!(paper.background[1] > 0.8 && shaded.background[1] < 0.01);
        assert!(paper.lines.iter().all(|l| l.colour[1] < paper.background[1]));
        // Selecting a tower adds its ring and nothing else; selecting nothing adds nothing.
        let selected = build(DrawStyle::Shaded, Some(Target::Tower(3)));
        assert_eq!(selected.lines.len(), shaded.lines.len() + 48);
        assert_eq!(selected.triangles, shaded.triangles);
        assert_eq!(build(DrawStyle::Shaded, None), shaded);
        // A highlight for something the scene lacks changes nothing.
        assert_eq!(build(DrawStyle::Shaded, Some(Target::Floor)), shaded);

        // Selecting a world piece adds its 12 selection-coloured box edges; `Target::World` or an
        // out-of-range piece adds none (controls).
        let world_scene = dev::world_box();
        let base_world = drawables(&world_scene, DrawStyle::Shaded, None, Vec3::ZERO);
        let piece_lit = drawables(&world_scene, DrawStyle::Shaded, Some(Target::WorldPiece(1)), Vec3::ZERO);
        assert_eq!(piece_lit.lines.len(), base_world.lines.len() + 12);
        assert_eq!(
            drawables(&world_scene, DrawStyle::Shaded, Some(Target::World), Vec3::ZERO).lines,
            base_world.lines
        );
        assert_eq!(
            drawables(&world_scene, DrawStyle::Shaded, Some(Target::WorldPiece(99)), Vec3::ZERO).lines,
            base_world.lines
        );
    }

    #[test]
    fn normals_face_outwards() {
        let scene = dev::void();
        let d = drawables(&scene, DrawStyle::Shaded, None, Vec3::ZERO);
        // Every triangle's winding agrees with its stored normals (counter-clockwise from outside).
        for corners in d.triangles.as_chunks::<3>().0 {
            let p: Vec<Vec3> = corners
                .iter()
                .map(|v| Vec3::new(v.position[0].into(), v.position[1].into(), v.position[2].into()))
                .collect();
            let geometric = (p[1] - p[0]).cross(p[2] - p[0]);
            if geometric.length() < 1e-9 {
                continue;
            }
            for v in corners {
                let stored = Vec3::new(v.normal[0].into(), v.normal[1].into(), v.normal[2].into());
                assert!((stored.length() - 1.0).abs() < 1e-5);
                assert!(geometric.normalised().dot(stored) > 0.2, "a triangle is wound inwards: {corners:?}");
            }
        }
    }

    /// The largest difference, in metres, between the vertices of the default scene built at the
    /// world origin and built `shift` away, each relative to its own target.
    fn worst_vertex_shift(shift: Vec3) -> f32 {
        let near = SceneSpec::room();
        let mut far = near.clone();
        for tower in &mut far.array.towers {
            tower.position = (Vec3::from_array(tower.position) + shift).to_array();
        }
        let room = far.room.as_mut().unwrap();
        room.origin = (Vec3::from_array(room.origin) + shift).to_array();
        let target = Vec3::new(0.3, -0.7, 5.1);
        let a = drawables(&near, DrawStyle::Shaded, Some(Target::Tower(2)), target);
        let b = drawables(&far, DrawStyle::Shaded, Some(Target::Tower(2)), target + shift);
        assert_eq!((a.lines.len(), a.triangles.len()), (b.lines.len(), b.triangles.len()));
        let mut worst = 0f32;
        for (p, q) in a.triangles.iter().zip(&b.triangles) {
            for axis in 0..3 {
                worst = worst.max((p.position[axis] - q.position[axis]).abs());
            }
        }
        for (p, q) in a.lines.iter().zip(&b.lines) {
            for axis in 0..3 {
                worst = worst.max((p.a[axis] - q.a[axis]).abs()).max((p.b[axis] - q.b[axis]).abs());
            }
        }
        worst
    }

    /// K2 (TASK-S24-03), the review of the GPU tier's failure (`gpu_town_draws_the_same_far_from_
    /// the_origin`: 4 pixels of 129,600 differed at 2²⁴ m). Criterion, written first: the town's
    /// scene (five towers, the selected one's ring, every tick, cylinder and cloud) built at
    /// the origin and moved by 2²⁴ m east and 2²³ m south (dyadic), each relative to its own target,
    /// has every vertex of every line and triangle the same `f32` bits; and moved by 1e7 m not
    /// dyadic, within 1e-6 m (one `f32` ulp of a few metres). Control (the mutant): the towers' loop
    /// building in absolute coordinates again (each point formed absolute in `f64`, then offset)
    /// differs in 564 vertex numbers at 2²⁴ m, measured before the fix.
    #[test]
    fn the_towers_are_the_same_bits_far_from_the_origin() {
        let near = cav_sim::dev::town();
        let by = [16_777_216.0, -8_388_608.0, 0.0];
        let far = near.shifted(by).unwrap();
        let target = Vec3::new(0.0, 0.0, 2.0);
        let shift = Vec3::from_array(by);
        let bits = |d: &Drawables| -> Vec<u32> {
            let mut out = Vec::new();
            for l in &d.lines {
                out.extend(l.a.iter().chain(&l.b).map(|v| v.to_bits()));
            }
            for t in &d.triangles {
                out.extend(t.position.iter().map(|v| v.to_bits()));
            }
            out
        };
        for highlight in [None, Some(Target::Tower(2))] {
            let a = drawables(&near, DrawStyle::Shaded, highlight, target);
            let b = drawables(&far, DrawStyle::Shaded, highlight, target + shift);
            assert!(!a.lines.is_empty() && !a.triangles.is_empty());
            assert_eq!(bits(&a).len(), bits(&b).len());
            let different = bits(&a).iter().zip(bits(&b)).filter(|(x, y)| **x != *y).count();
            assert_eq!(different, 0, "2^24 m away: {different} vertex numbers differ ({highlight:?})");
        }
        // 1e7 m, not dyadic: within an ulp.
        let planet_shift = [10_000_000.3, -7_000_000.7, 0.0];
        let planet = near.shifted(planet_shift).unwrap();
        let a = drawables(&near, DrawStyle::Shaded, Some(Target::Tower(2)), target);
        let b = drawables(
            &planet,
            DrawStyle::Shaded,
            Some(Target::Tower(2)),
            target + Vec3::from_array(planet_shift),
        );
        let worst = a
            .lines
            .iter()
            .zip(&b.lines)
            .flat_map(|(p, q)| p.a.iter().zip(&q.a).chain(p.b.iter().zip(&q.b)))
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1e-6, "1e7 m away: worst line vertex difference {worst:e} m");
    }

    cav_validate::case! {
        test: validation_vertices_are_local_10_km_from_the_origin,
        name: "render.local_frame_at_10_km",
        subsystem: "render",
        slice: "S0",
        reference: Exact,
        against: "CPU geometry only: the vertices of the same scene built at the world origin, each relative to its own target",
        unit: Metres,
        tolerance: 1e-5,
        measure: cav_validate::Measured::Error(f64::from(worst_vertex_shift(Vec3::new(10_000.0, -7_000.0, 300.0)))),
    }

    #[test]
    fn vertices_are_camera_relative_far_from_the_origin() {
        let shift = Vec3::new(10_000.0, -7_000.0, 300.0);
        let target = Vec3::new(0.3, -0.7, 5.1);
        let worst = worst_vertex_shift(shift);
        assert!(worst <= 1e-5, "10 km from the origin the vertices moved by {worst} m");
        // No shift at all is no difference at all: the measure is not noise.
        assert_eq!(worst_vertex_shift(Vec3::ZERO), 0.0);

        // Control arm: the shortcut this guards against. Rounding world positions to f32 before
        // subtracting loses over a tenth of a millimetre at 10 km, which the tolerance would catch.
        let point = Vec3::new(4.085, 0.035, 5.085) + shift;
        let origin = target + shift;
        let careful = local(point, origin);
        let naive = [
            point.x as f32 - origin.x as f32,
            point.y as f32 - origin.y as f32,
            point.z as f32 - origin.z as f32,
        ];
        let error = (0..3).map(|i| (careful[i] - naive[i]).abs()).fold(0f32, f32::max);
        assert!(error > 1e-4, "the naive path should be visibly worse at 10 km, but differs by {error} m");
    }

    #[test]
    fn marks_are_counted_and_capped_whatever_the_numbers() {
        let count = |lo: f64, hi: f64, step: f64| marks(lo, hi, step).count();
        // The default room: eleven lines a metre apart, the one through the origin with index 0.
        let room: Vec<(i64, f64)> = marks(-5.0, 5.0, 1.0).collect();
        assert_eq!(room.len(), 11);
        assert_eq!((room[0], room[5], room[10]), ((-5, -5.0), (0, 0.0), (5, 5.0)));
        assert_eq!(mark_step(10.0), 1.0, "a room of ordinary size is not thinned");
        assert_eq!(mark_step(200.0), 1.0);
        // Big extents are thinned to at most MAX_MARKS intervals.
        for extent in [201.0, 3.0e3, 1.0e4, 3.0e6, 1.0e10, 1.0e300] {
            let step = mark_step(extent);
            assert!(
                step > 1.0 && count(0.0, extent, step) <= MAX_MARKS as usize + 1,
                "{extent}: step {step}"
            );
        }
        assert_eq!(mark_step(3.0e6), 1.0e5);
        // The numbers that hung the old loops (S0 review, finding 1): 1e17 + 1.0 == 1e17, and a
        // tower of 3e6 m. Even with the wrong step, the count is capped; with odd numbers, empty.
        assert!(count(1.0e17, 1.0e17 + 10.0, 1.0) <= 17, "and the loop ends");
        assert_eq!(count(0.0, 1.0e10, 1.0), MAX_MARKS as usize + 1);
        assert_eq!(count(0.0, 3.0e6, 1.0), MAX_MARKS as usize + 1);
        assert_eq!(count(f64::NAN, 5.0, 1.0), 0);
        assert_eq!(count(0.0, f64::INFINITY, 1.0), 0);
        assert_eq!(count(5.0, -5.0, 1.0), 0);
    }

    #[test]
    fn the_largest_valid_scene_is_drawn_with_a_bounded_number_of_things() {
        use cav_sim::spec::limits;
        // Every range at its limit: the most towers, the tallest, in the biggest room, far away.
        let mut scene = SceneSpec::room();
        scene.array.instrument.tower_height = limits::TOWER_HEIGHT;
        scene.array.instrument.ifo_separation = 500.0;
        scene.array.towers = (0..limits::TOWERS)
            .map(|n| cav_sim::TowerSpec::at(&format!("t{n}"), [n as f64, 0.0, 0.0]))
            .collect();
        let room = scene.room.as_mut().unwrap();
        (room.origin, room.size) = ([limits::POSITION - limits::ROOM_SIZE; 3], [limits::ROOM_SIZE; 3]);
        assert_eq!(scene.validate(), Ok(()));
        let started = std::time::Instant::now();
        let d = drawables(&scene, DrawStyle::Shaded, Some(Target::Tower(7)), Vec3::ZERO);
        // Per tower: a baseline and at most MAX_MARKS + 1 ticks of two strokes; the room: two sets
        // of grid lines and twelve edges; one selection ring.
        let per_tower = 1 + 2 * (MAX_MARKS as usize + 1);
        assert!(
            d.lines.len() <= limits::TOWERS * per_tower + 2 * (MAX_MARKS as usize + 1) + 12 + 48,
            "{} lines",
            d.lines.len()
        );
        // 48 bytes a line, 40 a vertex: well inside a 256 MB buffer, the smallest limit wgpu promises.
        let bytes = d.lines.len() * size_of::<Line>() + d.triangles.len() * size_of::<Vertex>();
        assert!(bytes < 128 << 20, "{bytes} bytes of geometry");
        assert!(started.elapsed().as_secs() < 5, "building it took {:?}", started.elapsed());
        // It says what it thinned; the default scene thins nothing.
        assert_eq!(decimation(&scene), ["room grid every 100 m", "tower ticks every 10 m"]);
        assert!(decimation(&SceneSpec::room()).is_empty(), "the control: an ordinary scene is drawn in full");
    }

    #[test]
    fn each_tower_is_drawn_at_its_own_height_and_none_is_drawn_for_none() {
        // The lines of tower `n`: its baseline is the first.
        fn baseline(d: &Drawables, n: usize) -> Line {
            let part = d.parts.iter().position(|(p, ..)| *p == Part::Tower(n)).unwrap();
            let first = if part == 0 { 0 } else { d.parts[part - 1].1 };
            d.lines[first]
        }
        let mixed = dev::mixed_array();
        let d = drawables(&mixed, DrawStyle::Shaded, None, Vec3::ZERO);
        let height = |n: usize| f64::from(baseline(&d, n).b[2] - baseline(&d, n).a[2]);
        assert!(
            (height(0) - 10.1).abs() < 1e-4 && (height(1) - 140.0).abs() < 1e-3,
            "{} {}",
            height(0),
            height(1)
        );
        // Its upper launch point is drawn at its own separation: 70 m up, not 5.
        assert_eq!(towers(&d), 3);
        // A metre a tick up the 100 m tower: a hundred ticks, under the cap, so nothing is thinned.
        assert!(decimation(&mixed).is_empty());
        // Control: the same towers on the array's instrument are all 10.1 m.
        let mut plain = mixed.clone();
        plain.array.towers.iter_mut().for_each(|t| t.instrument = None);
        let p = drawables(&plain, DrawStyle::Shaded, None, Vec3::ZERO);
        assert!((f64::from(baseline(&p, 1).b[2] - baseline(&p, 1).a[2]) - 10.1).abs() < 1e-4);
        // No towers: no tower parts, nothing NaN, and the bodies and the room are still drawn.
        let none = dev::no_towers();
        let d = drawables(&none, DrawStyle::Shaded, Some(Target::Tower(1)), Vec3::ZERO);
        assert_eq!(towers(&d), 0);
        assert!(has_room(&d) && d.parts.iter().any(|(p, ..)| *p == Part::Body(0)));
        assert!(d.lines.iter().all(|l| l.a.iter().chain(&l.b).all(|v| v.is_finite())));
    }

    /// Pre-`TASK-S25-46` naive per-leaf `b.cuboid` triangle emitter: `WL-M4`'s control arm.
    fn naive_cuboid_body_triangles(
        cubes: &cav_sim::voxel_view::BodyCubes,
        range: (f64, f64),
        diverging: bool,
        dark: bool,
        origin: Vec3,
    ) -> Vec<Vertex> {
        let mut b = Builder { origin, out: Drawables::default(), turn: None };
        for cube in &cubes.cubes {
            let rgb =
                cube.colour.unwrap_or_else(|| crate::colour::of_value(cube.value, range, diverging, dark));
            let hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
            let h = 0.5 * cube.side;
            let d = Vec3::new(h, h, h);
            b.cuboid(cube.centre - d, cube.centre + d, linear(hex, 1.0));
        }
        b.out.triangles
    }

    #[test]
    fn wl_m4_voxel_body_greedy_mesh_reduces_triangles_and_preserves_exact_boundary() {
        use cav_sim::voxel_view::{Colouring, LeafField, Overlay, voxel_frame};
        let scene = dev::sphere();
        let trees: Vec<_> = scene
            .bodies
            .iter()
            .map(|b| b.shape.as_ref().map(|s| std::sync::Arc::new(s.tree(b.mass, &scene.materials).unwrap())))
            .collect();
        let body_verts = |d: &Drawables| -> Vec<Vertex> {
            let at = d.parts.iter().position(|(p, ..)| *p == Part::Body(0)).unwrap();
            let (start, end) = (if at == 0 { 0 } else { d.parts[at - 1].2 }, d.parts[at].2);
            d.triangles[start..end].to_vec()
        };

        // 1. Phase colouring (>= 3.0x triangle reduction) and Material colouring (>= 8.0x).
        for (field, min_gain) in [(LeafField::Phase, 3.0), (LeafField::Material, 8.0)] {
            let frame = voxel_frame(&scene, &trees, Colouring { field, tower: 0 }, Overlay::default(), 0.0);
            let cubes = &frame.bodies[0];
            let range = frame.range.unwrap_or((0.0, 1.0));
            let diverging = field.diverging();
            let d = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&frame));
            let greedy = body_verts(&d);
            let naive = naive_cuboid_body_triangles(cubes, range, diverging, true, Vec3::ZERO);

            let greedy_tris = greedy.len() / 3;
            let naive_tris = naive.len() / 3;
            let gain = naive_tris as f64 / greedy_tris.max(1) as f64;
            eprintln!(
                "WL-M4 sphere ({}): naive_tris={naive_tris}, greedy_tris={greedy_tris}, gain={gain:.2}x",
                field.name()
            );
            assert!(gain >= min_gain, "WL-M4 {} gain {gain:.2}x < {min_gain:.1}x", field.name());
            // Control arm: naive per-leaf `b.cuboid` gives 1.0x (< 3.0x) and includes buried faces.
            assert_eq!(naive_tris, 12 * cubes.cubes.len());
            assert!((naive_tris as f64 / naive_tris as f64) < min_gain);

            // Exact exposed-boundary bijective check: expand every octree cube onto finest unit
            // faces (cancelling opposite internal faces shared by adjacent cubes) and verify that
            // `build_body_local_mesh` covers the exact same unit faces with zero overlaps, zero
            // holes, and identical linear RGBA colours.
            let min_lvl = cubes.cubes.iter().map(|c| c.level).min().unwrap_or(0);
            let mut min_c = [u32::MAX; 3];
            for c in &cubes.cubes {
                let p = cav_core::voxel::morton::decode(c.key).map(|v| v >> min_lvl);
                for k in 0..3 {
                    min_c[k] = min_c[k].min(p[k]);
                }
            }
            let mut occupied = std::collections::HashSet::<[i32; 3]>::new();
            let mut cell_col = std::collections::HashMap::<[i32; 3], [u32; 4]>::new();
            for c in &cubes.cubes {
                let lo = cav_core::voxel::morton::decode(c.key).map(|v| (v >> min_lvl) as i32);
                let lo = [lo[0] - min_c[0] as i32, lo[1] - min_c[1] as i32, lo[2] - min_c[2] as i32];
                let s = 1i32 << (c.level - min_lvl);
                let rgb =
                    c.colour.unwrap_or_else(|| crate::colour::of_value(c.value, range, diverging, true));
                let hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
                let col = linear(hex, 1.0).map(f32::to_bits);
                for dz in 0..s {
                    for dy in 0..s {
                        for dx in 0..s {
                            let pt = [lo[0] + dx, lo[1] + dy, lo[2] + dz];
                            assert!(occupied.insert(pt), "overlapping octree leaves at {pt:?}");
                            cell_col.insert(pt, col);
                        }
                    }
                }
            }
            let mut want_faces = std::collections::HashMap::<(u8, i32, i32, i32), [u32; 4]>::new();
            let mut buried_faces = 0usize;
            for (&pt, &col) in &cell_col {
                for face in 0..6u8 {
                    let axis = usize::from(face / 2);
                    let pos = face & 1 == 1;
                    let mut nb = pt;
                    nb[axis] += if pos { 1 } else { -1 };
                    if occupied.contains(&nb) {
                        buried_faces += 1;
                    } else {
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        let plane = pt[axis] + i32::from(pos);
                        want_faces.insert((face, plane, pt[u], pt[v]), col);
                    }
                }
            }
            assert!(buried_faces > 1000, "sphere must have buried faces: {buried_faces}");

            let local_mesh = build_body_local_mesh(cubes, range, diverging, true);
            let mut got_faces = std::collections::HashMap::<(u8, i32, i32, i32), [u32; 4]>::new();
            for q in &local_mesh.quads {
                let col = q.colour.map(f32::to_bits);
                for cv in q.v0..q.v1 {
                    for cu in q.u0..q.u1 {
                        let key = (q.face, i32::from(q.plane), i32::from(cu), i32::from(cv));
                        assert!(got_faces.insert(key, col).is_none(), "overlapping greedy quad at {key:?}");
                    }
                }
            }
            assert_eq!(got_faces, want_faces, "greedy surface differs from exact exterior boundary");
        }

        // 2. Multi-word (> 64 cells wide) cuboid with a corner notch (`words_per_row = 2`).
        let mut wide_scene = dev::void();
        let mut shape =
            cav_sim::ShapeSpec::new(cav_sim::ShapeKind::Cuboid { size: [0.80, 0.40, 0.20] }, 0.01, 1);
        shape.material = Some("concrete".into());
        shape.parts = vec![cav_sim::shape::PartSpec {
            mode: cav_sim::shape::PartMode::Erase,
            material: None,
            at: [0.39, 0.19, 0.09],
            kind: cav_sim::shape::PartKind::Solid {
                shape: cav_sim::ShapeKind::Cuboid { size: [0.02, 0.02, 0.02] },
            },
        }];
        wide_scene.bodies = vec![cav_sim::BodySpec::shaped(
            "wide",
            100.0,
            shape,
            cav_sim::Motion::Static { position: [0.0, 0.0, 1.0] },
        )];
        let wide_trees = vec![Some(std::sync::Arc::new(
            wide_scene.bodies[0].shape.as_ref().unwrap().tree(100.0, &wide_scene.materials).unwrap(),
        ))];
        let wide_frame = voxel_frame(
            &wide_scene,
            &wide_trees,
            Colouring { field: LeafField::Material, tower: 0 },
            Overlay::default(),
            0.0,
        );
        let wide_d = drawables_with(&wide_scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&wide_frame));
        let wide_tris = body_verts(&wide_d).len() / 3;
        let wide_leaves = wide_frame.bodies[0].cubes.len();
        assert!(
            wide_leaves > 50 && wide_tris <= 36,
            "80x40x20 notched cuboid: {wide_tris} tris, {wide_leaves} leaves"
        );
    }

    /// TASK-S6-02. Criterion (written first): a walker is drawn as one box a bone (six bones, 12
    /// triangles each, in `Part::Body`), and the boxes move with the gait: the triangles at two times
    /// of a walk differ. Control: the same walker with `gait: Still` draws the same triangles at the
    /// two times.
    #[test]
    fn a_walker_is_drawn_bone_by_bone_and_moves_with_its_gait() {
        let mut scene = dev::void();
        let mut walker = cav_sim::starters::find("walker").unwrap().body.clone().unwrap();
        // Standing in one place, so that only the gait moves the boxes.
        walker.motion = cav_sim::Motion::Static { position: [0.0, 0.0, 1.0] };
        scene.bodies = vec![walker];
        let body_triangles = |scene: &SceneSpec, t: f64| {
            let d = drawables_with(scene, DrawStyle::Shaded, None, Vec3::ZERO, t, None);
            let at = d.parts.iter().position(|(p, ..)| *p == Part::Body(0)).unwrap();
            let (s0, e0) = (if at == 0 { 0 } else { d.parts[at - 1].2 }, d.parts[at].2);
            d.triangles[s0..e0].to_vec()
        };
        let (a, b) = (body_triangles(&scene, 0.0), body_triangles(&scene, 0.3));
        assert_eq!(a.len(), 6 * 12 * 3, "six boxes of twelve triangles, three vertices each");
        assert!(a != b, "a walking figure draws the same at two times");
        scene.bodies[0].rig.as_mut().unwrap().gait = cav_sim::Gait::Still;
        assert!(
            body_triangles(&scene, 0.0) == body_triangles(&scene, 0.3),
            "control: a figure at rest moves"
        );
    }

    #[test]
    fn wl_m4_body_mesh_cache_hits_on_rigid_poses_and_preserves_wireframe_and_section_insets() {
        use cav_sim::voxel_view::{
            BodyDraw, Colouring, Cutting, Extras, LeafField, Look, Overlay, Section, voxel_frame_drawn,
        };
        clear_body_mesh_cache();
        let mut scene = dev::void();
        let shape = cav_sim::ShapeSpec::new(cav_sim::ShapeKind::Sphere { radius: 0.35 }, 0.05, 2);
        let mut body = cav_sim::BodySpec::shaped(
            "orbiter",
            25.0,
            shape.clone(),
            cav_sim::Motion::Circular {
                centre: [2.0, -1.0, 3.0],
                u: [1.2, 0.0, 0.0],
                v: [0.0, 1.2, 0.0],
                frequency: 0.5,
                phase: 0.0,
            },
        );
        body.orientation = Some(cav_sim::Orientation::Spin {
            axis: [0.3, -0.4, 0.866_025_403_784_438_6],
            frequency: 0.8,
            phase: 0.1,
            pivot: [0.0; 3],
        });
        scene.bodies = vec![body];
        let tree = std::sync::Arc::new(shape.tree(25.0, &scene.materials).unwrap());
        let trees = vec![Some(std::sync::Arc::clone(&tree))];
        let look = Look {
            colouring: Colouring { field: LeafField::Material, tower: 0 },
            overlay: Overlay::default(),
            cutting: None,
            draw: BodyDraw::Voxels,
        };

        // 8 frames across rigid translation, spin rotation and camera shifts (including 10 km):
        // 1 cold miss + 7 warm cache hits, each bit-identical to a freshly built mesh.
        for (step, &(t, shift)) in [
            (0.0, Vec3::ZERO),
            (0.25, Vec3::new(1.0, 2.0, 0.5)),
            (0.6, Vec3::new(-3.0, 4.0, 2.0)),
            (1.1, Vec3::new(10_000.0, -7_000.0, 300.0)),
            (1.7, Vec3::ZERO),
            (2.3, Vec3::new(0.5, -0.5, 1.0)),
            (3.1, Vec3::ZERO),
            (4.0, Vec3::new(50.0, 50.0, 10.0)),
        ]
        .iter()
        .enumerate()
        {
            let frame = voxel_frame_drawn(&scene, &trees, &[], look, t);
            let warm = drawables_with(&scene, DrawStyle::Shaded, None, shift, t, Some(&frame));
            let stats = body_mesh_cache_stats();
            assert_eq!(stats.misses, 1, "step {step}: unexpected re-mesh");
            assert_eq!(stats.hits, step as u64, "step {step}: expected cache hit");
            assert!(stats.bytes <= MAX_BODY_MESH_CACHE_BYTES && stats.entries == 1);

            // Verify bit-for-bit equality against a cold build without perturbing `stats` after.
            let uncached =
                build_body_local_mesh(&frame.bodies[0], frame.range.unwrap_or((0.0, 1.0)), false, true);
            let mut b = Builder { origin: shift, out: Drawables::default(), turn: None };
            let pose = scene.bodies[0].pose(cav_core::time::Time::from(t), scene.array.instrument.gravity);
            if !pose.rotation.is_identity() {
                b.turn = Some((pose.position, pose.rotation));
            }
            emit_body_local_mesh(&mut b, frame.bodies[0].at, &uncached);
            let at = warm.parts.iter().position(|(p, ..)| *p == Part::Body(0)).unwrap();
            let (s0, e0) = (if at == 0 { 0 } else { warm.parts[at - 1].2 }, warm.parts[at].2);
            assert_eq!(&warm.triangles[s0..e0], &b.out.triangles[..], "step {step}");
        }

        // Control: changing `cut` level misses the cache cleanly rather than serving the old cut.
        let mut coarse_frame = voxel_frame_drawn(&scene, &trees, &[], look, 0.0);
        coarse_frame.bodies[0].cut = 1;
        let _ = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&coarse_frame));
        assert_eq!(body_mesh_cache_stats().misses, 2);

        // `MeshOverVoxels` and `DrawStyle::Wireframe` keep exact per-leaf `box_edges` (12 a cube).
        let surface = std::sync::Arc::new(cav_sim::body_draw::surface(&shape.kind).unwrap());
        let mov_frame = voxel_frame_drawn(
            &scene,
            &trees,
            &[Extras { surface: Some(surface), pieces: None, glow: None }],
            Look { draw: BodyDraw::MeshOverVoxels, ..look },
            0.0,
        );
        let base_lines = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, None).lines.len();
        let mov_d = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&mov_frame));
        assert_eq!(mov_d.lines.len() - base_lines, 12 * mov_frame.bodies[0].cubes.len());

        let vox_frame = voxel_frame_drawn(&scene, &trees, &[], look, 0.0);
        let wire_d = drawables_with(&scene, DrawStyle::Wireframe, None, Vec3::ZERO, 0.0, Some(&vox_frame));
        assert!(wire_d.triangles.is_empty());
        assert_eq!(wire_d.lines.len() - base_lines, 12 * vox_frame.bodies[0].cubes.len());

        // 3-D oblique `CutAway` (`!cubes.cubes.is_empty()` with cut-plane `cells` present) also
        // caches its remaining `cubes.cubes` mesh across camera orbits on the same side of the cut.
        let mut still = scene.clone();
        still.bodies[0].motion = cav_sim::Motion::Static { position: [0.0, 0.0, 2.0] };
        still.bodies[0].orientation = None;
        clear_body_mesh_cache();
        let cutaway_a = voxel_frame_drawn(
            &still,
            &trees,
            &[],
            Look {
                cutting: Some(Cutting {
                    section: Section { axis: cav_sim::shape::Axis::Z, offset: 2.0 },
                    eye: Vec3::new(1.0, 1.0, 1.0).normalised(),
                }),
                ..look
            },
            0.0,
        );
        let cutaway_b = voxel_frame_drawn(
            &still,
            &trees,
            &[],
            Look {
                cutting: Some(Cutting {
                    section: Section { axis: cav_sim::shape::Axis::Z, offset: 2.0 },
                    eye: Vec3::new(-1.0, 0.5, 1.2).normalised(),
                }),
                ..look
            },
            0.0,
        );
        assert!(!cutaway_a.bodies[0].cubes.is_empty() && !cutaway_a.bodies[0].cells.is_empty());
        let _ = drawables_with(&still, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&cutaway_a));
        assert_eq!((body_mesh_cache_stats().misses, body_mesh_cache_stats().hits), (1, 0));
        let _ =
            drawables_with(&still, DrawStyle::Shaded, None, Vec3::new(2.0, -1.0, 0.5), 0.0, Some(&cutaway_b));
        assert_eq!((body_mesh_cache_stats().misses, body_mesh_cache_stats().hits), (1, 1));

        // 2-D plan `Section` (`scene.rs:705`) keeps `SECTION_GAP` insets on `cubes.cells` and
        // leaves `BODY_MESH_CACHE` untouched because `cubes.cubes` is empty.
        let sec_frame = voxel_frame_drawn(
            &still,
            &trees,
            &[],
            Look {
                cutting: Some(Cutting {
                    section: Section { axis: cav_sim::shape::Axis::Z, offset: 2.0 },
                    eye: Vec3::Z,
                }),
                ..look
            },
            0.0,
        );
        assert!(sec_frame.bodies[0].cubes.is_empty() && !sec_frame.bodies[0].cells.is_empty());
        let sec_d = drawables_with(&still, DrawStyle::Flat, None, Vec3::ZERO, 0.0, Some(&sec_frame));
        assert_eq!((body_mesh_cache_stats().misses, body_mesh_cache_stats().hits), (1, 1));
        let at = sec_d.parts.iter().position(|(p, ..)| *p == Part::Body(0)).unwrap();
        let (s0, e0) = (if at == 0 { 0 } else { sec_d.parts[at - 1].2 }, sec_d.parts[at].2);
        assert_eq!(e0 - s0, 36 * sec_frame.bodies[0].cells.len());
        let c0 = &sec_frame.bodies[0].cells[0];
        let side = (c0.hi.x - c0.lo.x) as f32;
        let drawn_span = sec_d.triangles[s0 + 1].position[0] - sec_d.triangles[s0].position[0];
        assert!((drawn_span - side * (1.0 - 2.0 * SECTION_GAP as f32)).abs() < 1e-5);
    }

    #[test]
    fn wl_m4_body_mesh_cache_evicts_by_byte_budget_and_refuses_oversized_entry() {
        // S25 §3.1 X9 (`MAX_BODY_MESH_CACHE_BYTES = 16 MiB`, `MAX_BODY_MESH_CACHE_ENTRIES = 64`):
        // 1. Inserting 20 ~1.07 MiB meshes (~21.4 MiB total, well below 64 entries) evicts oldest
        //    meshes by byte weight so `bytes <= MAX_BODY_MESH_CACHE_BYTES` and `entries < 64`.
        // 2. Touching an older entry via `get` promotes it to MRU so it survives subsequent byte
        //    eviction while an unpromoted older sibling is evicted.
        // 3. A single mesh exceeding `MAX_BODY_MESH_CACHE_BYTES` is refused without evicting the
        //    already-cached meshes.
        let make_key = |id: u64| BodyMeshKey {
            grid_origin: [0; 3],
            grid_pitch: 1.0f64.to_bits(),
            cut: 0,
            len: id as u32,
            hash_a: id,
            hash_b: id.wrapping_mul(0x9e37_79b9_7f4a_7c15),
        };
        let make_mesh = |cap_quads: usize| {
            std::sync::Arc::new(BodyLocalMesh {
                origin: Vec3::ZERO,
                pitch: 0.125,
                quads: Vec::with_capacity(cap_quads),
            })
        };

        let mut cache = BodyMeshCache::default();
        let per_entry = make_mesh(40_000).bytes();
        assert!(per_entry > 1_000_000 && per_entry < 2_000_000, "per_entry={per_entry}");
        let mut unbounded_bytes = 0usize;
        for id in 0..20u64 {
            let mesh = make_mesh(40_000);
            unbounded_bytes += mesh.bytes();
            cache.insert(make_key(id), mesh);
            assert!(cache.stats().bytes <= MAX_BODY_MESH_CACHE_BYTES);
            assert!(cache.stats().entries < MAX_BODY_MESH_CACHE_ENTRIES);
        }
        // Control: without byte-budget eviction, 20 entries (< 64) exceed `MAX_BODY_MESH_CACHE_BYTES`.
        assert!(unbounded_bytes > MAX_BODY_MESH_CACHE_BYTES, "unbounded_bytes={unbounded_bytes}");

        let stats_after_20 = cache.stats();
        let expected_kept = MAX_BODY_MESH_CACHE_BYTES / per_entry;
        assert_eq!(stats_after_20.entries, expected_kept);
        assert!(stats_after_20.entries < 20);
        let first_surviving = 20 - expected_kept as u64;
        assert!(cache.get(&make_key(0)).is_none(), "oldest entry 0 should have been evicted");
        // Promote `first_surviving` to MRU, leaving `first_surviving + 1` as the oldest resident.
        assert!(cache.get(&make_key(first_surviving)).is_some());
        cache.insert(make_key(20), make_mesh(40_000));
        assert!(cache.stats().bytes <= MAX_BODY_MESH_CACHE_BYTES);
        assert!(cache.get(&make_key(first_surviving)).is_some(), "promoted MRU entry must survive");
        assert!(
            cache.get(&make_key(first_surviving + 1)).is_none(),
            "oldest unpromoted entry should have been evicted for byte room"
        );

        // Oversized entry (> 16 MiB) is refused cleanly without evicting resident entries.
        let before = cache.stats();
        let oversized = make_mesh(650_000);
        assert!(oversized.bytes() > MAX_BODY_MESH_CACHE_BYTES);
        cache.insert(make_key(999), oversized);
        assert!(cache.get(&make_key(999)).is_none());
        assert_eq!(cache.stats().entries, before.entries);
        assert_eq!(cache.stats().bytes, before.bytes);
        assert!(cache.get(&make_key(20)).is_some());
    }

    #[test]
    fn audio_overlay_draws_listener_sources_rays_and_probes_and_nothing_when_off() {
        let scene = SceneSpec::room();
        let base = drawables_at(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0);
        let overlay = cav_sim::AudioOverlayFrame {
            has_listener: true,
            listener_pos: [0.0, 0.0, 1.5],
            listener_forward: [0.0, 1.0, 0.0],
            listener_right: [1.0, 0.0, 0.0],
            sources: vec![cav_sim::AudioSourceMarker {
                position: [2.0, 3.0, 1.5],
                culled: false,
                occluded: true,
                power_watts: 0.02,
            }],
            rays: vec![
                cav_sim::AudioRayOverlay {
                    start: [2.0, 3.0, 1.5],
                    end: [0.0, 0.0, 1.5],
                    kind: cav_sim::AudioRayKind::DirectOccluded,
                },
                cav_sim::AudioRayOverlay {
                    start: [2.0, 3.0, 1.5],
                    end: [1.0, 1.5, 2.5],
                    kind: cav_sim::AudioRayKind::Diffraction,
                },
            ],
            probes: vec![cav_sim::AudioProbeOverlay {
                position: [0.0, 0.0, 1.0],
                cell_size_m: 2.0,
                t60_mid_s: 1.2,
                in_solid: false,
            }],
        };

        // Control: when both audio_rays and audio_probes are off, zero lines are added.
        let untouched =
            with_audio_overlay(base.clone(), Some(&overlay), Vec3::ZERO, DrawStyle::Shaded, false, false);
        assert_eq!(untouched, base);

        let with_rays =
            with_audio_overlay(base.clone(), Some(&overlay), Vec3::ZERO, DrawStyle::Shaded, true, false);
        // 4 listener lines + 12 source diamond edges + 2 rays = 18 lines.
        assert_eq!(with_rays.lines.len(), base.lines.len() + 18);

        let with_probes =
            with_audio_overlay(base.clone(), Some(&overlay), Vec3::ZERO, DrawStyle::Shaded, false, true);
        // 4 listener lines + 12 probe box edges = 16 lines.
        assert_eq!(with_probes.lines.len(), base.lines.len() + 16);

        let with_both =
            with_audio_overlay(base.clone(), Some(&overlay), Vec3::ZERO, DrawStyle::Shaded, true, true);
        assert_eq!(with_both.lines.len(), base.lines.len() + 30);
    }
}
