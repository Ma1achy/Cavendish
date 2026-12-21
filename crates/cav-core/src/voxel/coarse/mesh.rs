//! Smooth coarse surfaces (S25, `TASK-S25-57`; `docs/research/lod-transitions.md` §5.2 to §5.4, §11):
//! the mesh of a [`CoarseBrick`]'s iso-0.5 surface, one vertex a surface cell, in place of the cubic
//! quads of the greedy mesher.
//!
//! **The method.** Dual contouring of the fraction field with a manifold cell rule, surface nets
//! where the surface is smooth:
//!
//! - the *samples* are the cells' centres, each *inside* when its fraction is at least
//!   [`DRAW_FRACTION`]; a *dual cell* is the cube between eight neighbouring samples;
//! - a dual cell with both kinds of corner holds one vertex for each **connected piece of the
//!   surface in it** (Schaefer, Ju and Warren's manifold dual contouring: the crossing edges are
//!   joined face by face, and each piece, a loop, is a vertex). So a cell on a thin wall, on a
//!   saddle or on the junction of two sheets gets two or more vertices where the plain rule would
//!   pinch them into one; the mesh stays a manifold. On a face with two inside corners opposite
//!   each other (the ambiguous case) the inside corners are *separated*: matter does not bridge a
//!   diagonal, so a gap (the air under a bridge, the arch's opening) is never closed by the rule;
//! - a **crossing** on a grid edge is placed by the matter in its column: where four cells in a row run from matter
//!   to air (or back) the surface is as far along as their fractions sum to (exact for a plane at any tilt, since a cell's
//!   fraction is the mean height of the surface over its footprint), else by the linear crossing of the fraction at 0.5
//!   (off by up to 0.086 cell for a plane); its normal is the fraction's Sobel gradient, so it does not step with the cell grid;
//! - where a piece's crossing normals agree to [`FEATURE_COS`] it is a smooth surface and its vertex is the mass
//!   point of its crossings (a surface net); where they do not it holds a feature (a box's edge or corner) and the vertex
//!   is the minimiser of the quadratic error of its crossings' planes (a truncated eigen solve, pulled to the mass
//!   point where the planes leave a direction free) if that lies inside the dual cell, else the mass point. The planes
//!   are the crossings' own Hermite data, not the bricks' stored quadrics: those were tried and sharpened the corner no
//!   better, since a box edge's cell holds the blurred planes of the finest cells (`docs/slices/S25.md` §7);
//! - each edge of the sample grid where the inside changes gets one quad from the four dual cells around it, wound
//!   **counter-clockwise seen from outside** (the renderer's front face; `Face::Back` is culled),
//!   split along its shorter diagonal.
//!
//! **Bricks tile.** A brick owns the grid edges that start at its own samples, and so the quads over them; the
//! quads at its faces use vertices of the dual cells in the neighbouring bricks, made here again
//! from the same samples in the same order, so the two bricks put the same vertex in the same place to the bit
//! (a [`Neighbourhood`] holds the 26 neighbours that are made; an absent one is air). The window of samples is
//! `32 + 2 · 2` wide: two more on each side, for the gradient at the outermost corners.
//!
//! **A vertex** ([`SurfaceVertex`]) holds its place (cell units, from the brick's lowest corner), a normal
//! (octahedral, from the fraction's Sobel gradient at the crossings, so it does not step with the cell
//! grid), the colour of the mass-majority material of its inside corners, and **its parent's** place, normal
//! and colour: the vertex of the dual cell one level up that contains this one's cell (vertex clustering, Rossignac and
//! Borrel 1993; [`SurfaceMesh::link_parent`]). The geomorph of `TASK-S25-59` moves `p = mix(v, v_p, m)`.
//! A vertex whose parent cell holds no surface (a feature thinner than a coarse cell) is flagged
//! [`FLAG_NO_PARENT`] and is its own parent.
//!
//! Frames and units: positions are in the brick's **cell units** (one level-`k` cell is `2^k` finest cells), origin
//! the brick's lowest corner, axes the world's (x east, y north, z up); the first cell's centre is `(0.5, 0.5, 0.5)`.
//! Colours are sRGB bytes. Only `+ − × ÷ √` are used (no sine, logarithm or arc tangent), so the same samples
//! give the same bits on every platform. Allowed dependencies: `std` and the rest of `cav-core`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use super::{CoarseBrick, DRAW_FRACTION, SIDE, decode_normal, encode_normal};
use crate::voxel::world::ChunkKey;

/// How far the window of samples reaches past the brick on each side, cells.
pub const PAD: usize = 2;
/// The window's side, samples.
const WINDOW: usize = SIDE + 2 * PAD;
/// Samples in the window.
const WINDOW_CELLS: usize = WINDOW * WINDOW * WINDOW;
/// The dual cells of the window: `33` along each axis (their lowest corners run `−1..=31`).
const DUALS: usize = SIDE + 1;

/// A piece whose crossing normals all lie within the angle whose cosine this is (about 18°) of their
/// mean is a smooth surface and takes the mass point; otherwise it holds a feature and takes the
/// quadratic-error minimiser.
pub const FEATURE_COS: f64 = 0.95;
/// Eigenvalues of the quadratic error's matrix (unit normals, so they sum to the number of crossings)
/// below this are not inverted: the solve stays at the mass point along those directions.
const EIGEN_CUTOFF: f64 = 0.1;

/// The vertex has no parent vertex: its parent's dual cell holds no surface (`flags`).
pub const FLAG_NO_PARENT: u8 = 1;
/// The vertex was placed by the quadratic-error minimiser, not the mass point (`flags`).
pub const FLAG_FEATURE: u8 = 2;
/// The vertex is one of several in its dual cell (a thin wall, a saddle, a sheet junction) (`flags`).
pub const FLAG_SPLIT: u8 = 4;
/// Shift inside the GPU `flags` byte for the 3-bit `+axis` high-corner anchor mask (`cell[a] == 31`).
pub const ANCHOR_HI_SHIFT: u32 = 4;
/// Triangle area threshold below which a coarse-surface triangle counts as a sliver (`LT-6`), cell².
pub const SLIVER_AREA_CELL2: f64 = 1e-4;
/// Hysteresis coarsening multiplier (`5 / 4 = 1.25`).
pub const MORPH_END_FACTOR: f32 = 1.25;
/// Ratio `a_k / b_k` (`0.75`, giving a 25 % CDLOD morph band `[a_k, b_k]`).
pub const MORPH_START_RATIO: f32 = 0.75;
/// Cell-unit protrusion margin subtracted from `ms · E(P)` so dual-cell vertices protruding up to
/// `√3 / 2 ≈ 0.866` cells outside `P`'s AABB reach `m == 1.0` at the refine swap threshold (`I1`).
pub const MORPH_PROTRUSION_CELLS: f32 = 0.90;

/// Maximum squared fine-cell distance `(2√3)² = 12` for linking a vertex to a 26-neighbour parent cell.
const MAX_PARENT_DIST_SQ: f64 = 12.0;

const NONE: u32 = u32::MAX;

/// Six-bit boundary face mask of dual cell `cell` (`-1` on `-axis`, `31` on `+axis`):
/// `0 = -X`, `1 = +X`, `2 = -Y`, `3 = +Y`, `4 = -Z`, `5 = +Z`.
#[must_use]
pub const fn vertex_face_mask(cell: [i8; 3]) -> u8 {
    let hi = (SIDE - 1) as i8;
    let mut m = 0u8;
    if cell[0] == -1 {
        m |= 1 << 0;
    }
    if cell[0] == hi {
        m |= 1 << 1;
    }
    if cell[1] == -1 {
        m |= 1 << 2;
    }
    if cell[1] == hi {
        m |= 1 << 3;
    }
    if cell[2] == -1 {
        m |= 1 << 4;
    }
    if cell[2] == hi {
        m |= 1 << 5;
    }
    m
}

/// Bit index `(dx + 1) + 3 (dy + 1) + 9 (dz + 1)` (`0..27`, centre `13`) for a 26-neighbour offset.
#[must_use]
pub const fn neighbour_27_bit(d: [i32; 3]) -> u32 {
    1u32 << (((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1)) as u32)
}

/// Exact 27-bit mask of all brick offsets `d ∈ {-1, 0, 1}³` sharing a vertex with `face_mask`.
#[must_use]
pub const fn touch_27_mask(face_mask: u8) -> u32 {
    let f = face_mask as u32;
    let mx = 2u32 | (f & 1u32) | ((f & 2u32) << 1u32);
    let my = 2u32 | ((f >> 2u32) & 1u32) | (((f >> 3u32) & 1u32) << 2u32);
    let mz = 2u32 | ((f >> 4u32) & 1u32) | (((f >> 5u32) & 1u32) << 2u32);
    let x_bits = mx;
    let y_bits = (my & 1u32) | ((my & 2u32) << 2u32) | ((my & 4u32) << 4u32);
    let z_bits = (mz & 1u32) | ((mz & 2u32) << 8u32) | ((mz & 4u32) << 16u32);
    x_bits * y_bits * z_bits
}

/// CDLOD morph interval `(a_k, b_k)` in metres for coarse cell pitch `cell_metres` and view scale
/// `morph_scale = κ · focal_px / τ_eff_px` under unit error `E(P) = 1.25 · cell_metres`. Uses only IEEE-754 `*`.
#[must_use]
pub fn morph_range(cell_metres: f32, morph_scale: f32) -> (f32, f32) {
    let b = MORPH_END_FACTOR * morph_scale * cell_metres;
    (MORPH_START_RATIO * b, b)
}

/// CDLOD morph interval `(a, b)` in metres derived from the containing parent brick's cut error ratio
/// `morph_end_cells = min_{P ∋ g_k} (E_cut(P) / cell_k)`: `b = max(ms · cell · morph_end_cells − 0.90 · cell, 0)`
/// and `a = 0.75 · b`, guaranteeing `m == 1.0` at both the refine swap (`d_box = ms · E_cut(P)`) and the
/// coarsen swap (`d_box = 1.25 · ms · E_cut(P)`). Uses only IEEE-754 `+ - * max`.
#[must_use]
pub fn morph_range_for_end_cells(cell_metres: f32, morph_scale: f32, morph_end_cells: f32) -> (f32, f32) {
    let b = (morph_scale * cell_metres * morph_end_cells - MORPH_PROTRUSION_CELLS * cell_metres).max(0.0);
    (MORPH_START_RATIO * b, b)
}

/// Pure distance-based CDLOD morph factor `m ∈ [0, 1]` for cell-scaled range [`morph_range`], using
/// only IEEE-754 `+ - * / sqrt min max` (cubic Hermite `t² (3 − 2 t)`, zero transcendental calls).
#[must_use]
pub fn morph_factor_raw(pos: [f32; 3], eye: [f32; 3], cell_metres: f32, morph_scale: f32) -> f32 {
    if morph_scale <= 0.0 {
        return 0.0;
    }
    let dx = pos[0] - eye[0];
    let dy = pos[1] - eye[1];
    let dz = pos[2] - eye[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    let (a, b) = morph_range(cell_metres, morph_scale);
    let span = b - a;
    if span <= 0.0 {
        return 0.0;
    }
    let t = ((d - a) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Pure distance-based CDLOD morph factor `m ∈ [0, 1]` derived from `morph_end_cells = E_cut(P) / cell_k`,
/// op-for-op identical to `surface_morph_factor` in `world_render.wgsl` (`0` transcendental calls).
#[must_use]
pub fn morph_factor_for_end_cells(
    pos: [f32; 3],
    eye: [f32; 3],
    cell_metres: f32,
    morph_scale: f32,
    morph_end_cells: f32,
) -> f32 {
    if morph_scale <= 0.0 || morph_end_cells <= 0.0 {
        return 0.0;
    }
    let (a, b) = morph_range_for_end_cells(cell_metres, morph_scale, morph_end_cells);
    if b <= 0.0 {
        return 1.0;
    }
    let dx = pos[0] - eye[0];
    let dy = pos[1] - eye[1];
    let dz = pos[2] - eye[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    let span = b - a;
    if span <= 0.0 {
        return if d >= b { 1.0 } else { 0.0 };
    }
    let t = ((d - a) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CDLOD morph factor with **finer-first** `2:1` boundary pinning (`B1`): `0.0` where the vertex touches
/// any finer drawn neighbour (`finer_27_mask`), else `1.0` where it touches a coarser drawn neighbour
/// (`coarser_27_mask`). Finer-first ensures every coarse vertex facing a finer brick stays at `m = 0.0`
/// (matching [`SurfaceMesh::build_coarse_stitches`] even at staircase corners touching two levels), while
/// [`SurfaceMesh::active_indices_with_pins`] bridges fine staircase-corner vertices to their `m = 1.0`
/// stitch partners. `force_face_morph_zero` is the `LT-6` single-variable failing control.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn morph_factor_pinned(
    pos: [f32; 3],
    eye: [f32; 3],
    cell_metres: f32,
    morph_scale: f32,
    morph_end_cells: f32,
    face_mask: u8,
    coarser_27_mask: u32,
    finer_27_mask: u32,
    force_face_morph_zero: bool,
) -> f32 {
    let touch = touch_27_mask(face_mask);
    if (touch & finer_27_mask) != 0 {
        return 0.0;
    }
    if (touch & coarser_27_mask) != 0 {
        return if force_face_morph_zero { 0.0 } else { 1.0 };
    }
    morph_factor_for_end_cells(pos, eye, cell_metres, morph_scale, morph_end_cells)
}

/// Evaluates one GPU-packed surface vertex (`pack_gpu`) op-for-op identically to `vs_surface` in WGSL.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_packed_vertex(
    words: &[u32; GPU_PACKED_WORDS],
    lo_cell: [f32; 4],
    hi_pad: [f32; 3],
    eye: [f32; 3],
    morph_scale: f32,
    coarser_27_mask: u32,
    finer_27_mask: u32,
    fixed_morph: Option<f32>,
    force_face_morph_zero: bool,
) -> ([f32; 3], f32) {
    let v_rel = [f32::from_bits(words[0]), f32::from_bits(words[1]), f32::from_bits(words[2])];
    let flags = (words[4] >> 24) as u8;
    let anchor_hi = (flags >> ANCHOR_HI_SHIFT) & 7;
    let vp_rel = [f32::from_bits(words[5]), f32::from_bits(words[6]), f32::from_bits(words[7])];
    let face_mask = ((words[8] >> 24) & 0x3f) as u8;
    let morph_end_cells = f32::from_bits(words[10]);
    let anchor = [
        if (anchor_hi & 1) != 0 { hi_pad[0] } else { lo_cell[0] },
        if (anchor_hi & 2) != 0 { hi_pad[1] } else { lo_cell[1] },
        if (anchor_hi & 4) != 0 { hi_pad[2] } else { lo_cell[2] },
    ];
    let cell = lo_cell[3];
    let pos_0 = [anchor[0] + v_rel[0] * cell, anchor[1] + v_rel[1] * cell, anchor[2] + v_rel[2] * cell];
    let m = match fixed_morph {
        Some(fixed) => {
            let touch = touch_27_mask(face_mask);
            if (touch & finer_27_mask) != 0 {
                0.0
            } else if (touch & coarser_27_mask) != 0 {
                if force_face_morph_zero { 0.0 } else { 1.0 }
            } else if morph_end_cells <= 0.0 {
                0.0
            } else {
                fixed
            }
        }
        None => morph_factor_pinned(
            pos_0,
            eye,
            cell,
            morph_scale,
            morph_end_cells,
            face_mask,
            coarser_27_mask,
            finer_27_mask,
            force_face_morph_zero,
        ),
    };
    let one_minus_m = 1.0 - m;
    let rel_m = [
        v_rel[0] * one_minus_m + vp_rel[0] * m,
        v_rel[1] * one_minus_m + vp_rel[1] * m,
        v_rel[2] * one_minus_m + vp_rel[2] * m,
    ];
    let pos_m = [anchor[0] + rel_m[0] * cell, anchor[1] + rel_m[1] * cell, anchor[2] + rel_m[2] * cell];
    (pos_m, m)
}

/// Evaluates the morphed ambient occlusion `ao ∈ [0.0, 3.0]` and material index of a `pack_gpu` vertex
/// at morph factor `m`, matching `eval_surface_vertex` in `world_render.wgsl`.
#[must_use]
pub fn evaluate_packed_ao_material(words: &[u32; GPU_PACKED_WORDS], m: f32) -> (f32, u8) {
    let ao0 = (words[9] & 0xff) as f32 / 85.0;
    let ao1 = ((words[9] >> 8) & 0xff) as f32 / 85.0;
    let mat = ((words[9] >> 16) & 0xff) as u8;
    (ao0 * (1.0 - m) + ao1 * m, mat)
}

/// A vertex of a coarse surface. See the module's documentation for frames and units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceVertex {
    /// Where it is, brick cell units.
    pub position: [f32; 3],
    /// The outward unit normal, octahedral ([`encode_normal`]).
    pub normal: [u8; 2],
    /// The colour of the cell's mass-majority material, sRGB.
    pub colour: [u8; 3],
    /// The dual cell this vertex is in: the cell units of its lowest sample, from the brick's lowest cell
    /// (`−1..=31`).
    pub cell: [i8; 3],
    /// [`FLAG_NO_PARENT`], [`FLAG_FEATURE`], [`FLAG_SPLIT`].
    pub flags: u8,
    /// The parent vertex's place, in **this** brick's cell units (so the morph needs no frame change).
    pub parent_position: [f32; 3],
    /// The parent vertex's normal.
    pub parent_normal: [u8; 2],
    /// The parent vertex's colour.
    pub parent_colour: [u8; 3],
    /// Dual-cell ambient occlusion (`0..=255`, encoding `occlusion ∈ [0.0, 3.0]` as `round(occ * 85)`).
    pub ao: u8,
    /// The parent vertex's ambient occlusion (`0..=255`).
    pub parent_ao: u8,
    /// Mass-majority world material index of the dual cell's inside corners.
    pub material: u8,
    /// Minimum parent cut-error ratio `E_cut(P) / cell_k` over parent bricks containing this dual cell
    /// (`0.0` when unlinked, top-level, or `FLAG_NO_PARENT`).
    pub morph_end_cells: f32,
    /// Dual-cell-centred offset `(local_pos − 1.0) ∈ [−0.5, +0.5]³`: equals `position` when `cell == −1`
    /// and equals `position − 32` (without `f32` cancellation) when `cell == 31`.
    pub(crate) local_offset: [f32; 3],
    /// Parent vertex position relative to the brick's upper `32.0` corner, formed in `f64` so shared
    /// `+axis` (`cell == 31`) and `−axis` (`cell == −1`) faces have bit-identical `f32` offsets.
    pub(crate) parent_hi_position: [f32; 3],
}

/// Words per base vertex in [`SurfaceMesh::pack`]: nine words (36 B).
pub const PACKED_WORDS: usize = 9;
/// Words per GPU-packed vertex in [`SurfaceMesh::pack_gpu`] (`SurfaceArena`): eleven words (44 B).
pub const GPU_PACKED_WORDS: usize = 11;

/// Four vertex indices `(a0, a1, b0, b1)` plus perpendicular face index `0..6` for staircase-corner quads.
pub(crate) type StaircaseQuadEdge = (u32, u32, u32, u32, u8);
type FaceStitchLists = (Vec<u32>, Vec<(u32, u32, u32, u32)>, Vec<StaircaseQuadEdge>);

/// A coarse brick's surface: vertices and counter-clockwise triangles, plus conditional seam/skirt data.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceMesh {
    /// The brick's level (cells of `2^level` finest cells).
    pub level: u8,
    /// The brick's key, in bricks of its level.
    pub key: ChunkKey,
    /// The vertices, in the order of the dual cells (z, then y, then x) and of each cell's pieces.
    pub vertices: Vec<SurfaceVertex>,
    /// Three indices a triangle, counter-clockwise seen from outside.
    pub indices: Vec<u32>,
    /// Extra seam-stitch and `L1 -> L0` skirt vertices referenced by indices `>= vertices.len() as u32`.
    pub extra_vertices: Vec<SurfaceVertex>,
    /// Triangles closing `-X`, `-Y`, `-Z` faces when the `-axis` same-level neighbour is verified empty,
    /// drawn whenever no coarser brick covers `-axis`.
    pub neg_caps: [Vec<u32>; 3],
    /// Conditional `2:1` transition stitch triangles per face `0..6` (`-X, +X, -Y, +Y, -Z, +Z`), drawn
    /// when a coarser drawn neighbour covers that face.
    pub coarse_stitches: [Vec<u32>; 6],
    /// Open base-mesh directed edges `(v0, v1, b0, b1)` per face `0..6` pairing each base boundary edge
    /// with its `m = 1` pinned stitch vertices `(b0, b1)` so staircase corners touching both finer and
    /// coarser neighbours close with zero T-junctions (`B1`).
    pub fine_face_edges: [Vec<(u32, u32, u32, u32)>; 6],
    /// Conditional `L1 -> L0` matter-clamped inward face skirts per face `0..6`, drawn when `level == 1`
    /// borders drawn `level == 0` chunks across that face.
    pub finer_skirts: [Vec<u32>; 6],
    /// Exact open directed boundary edges `(u -> v)` on each brick face `0..6` (`-X, +X, -Y, +Y, -Z, +Z`).
    pub(crate) face_open_edges: [Vec<(u32, u32)>; 6],
    /// Per-edge flag aligned with `face_open_edges`: `false` only for flat `+axis` (`cell == 31`) sheet
    /// side-border edges claimed solely by a perpendicular face neighbour (`B1`).
    pub(crate) face_open_true: [Vec<bool>; 6],
    /// Raw 4-brick staircase-corner halo edges `(v0, v1, perp_face)` per negative face `0, 2, 4` where
    /// `L_k(F)` across `perp_face` and `L_k(P)` across `face` share a corner dual-cell edge (`B1`).
    pub(crate) raw_staircase_halo: [Vec<(u32, u32, u8)>; 6],
    /// Linked 4-brick staircase-corner bridge edges `(v0, v1, b0, b1, perp_face)` per face `0..6`, emitted
    /// when `face` borders a coarser brick `P(k+1)` and `perp_face` borders a finer brick `F(k-1)` (`B1`).
    pub(crate) staircase_halo_edges: [Vec<StaircaseQuadEdge>; 6],
    /// Pre-built `(perp_face, vertex_idx) -> skirt_vertex_idx` lookup on `level == 1` (`Q(1)`) so any
    /// net `L1 -> L0` boundary edge exposed by `fine_face_edges` or `staircase_halo_edges` emits an
    /// exact CCW matter-clamped inward skirt (`B1`, `LT-11`).
    pub(crate) corner_skirt_of: BTreeMap<(u8, u32), u32>,
}

impl SurfaceMesh {
    /// Triangles in the base surface mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Total vertex count packed for the GPU arena (`vertices.len() + extra_vertices.len()`).
    #[must_use]
    pub fn gpu_vertex_count(&self) -> usize {
        self.vertices.len() + self.extra_vertices.len()
    }

    /// Packed GPU vertex and index bytes required for this surface in `SurfaceArena` (`44 B/vert`, `4 B/idx`).
    #[must_use]
    pub fn gpu_arena_bytes(&self) -> usize {
        let idx_count = self.indices.len()
            + self.neg_caps.iter().map(Vec::len).sum::<usize>()
            + self.coarse_stitches.iter().map(Vec::len).sum::<usize>()
            + self.finer_skirts.iter().map(Vec::len).sum::<usize>();
        self.gpu_vertex_count() * 44 + idx_count * std::mem::size_of::<u32>()
    }

    /// Looks up a base or extra vertex by combined index.
    #[must_use]
    pub fn vertex_at(&self, index: u32) -> &SurfaceVertex {
        let idx = index as usize;
        if idx < self.vertices.len() {
            &self.vertices[idx]
        } else {
            &self.extra_vertices[idx - self.vertices.len()]
        }
    }

    /// Heap memory owned by this mesh's vectors, bytes (`PR-M2b`).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let mut bytes = self.vertices.capacity() * std::mem::size_of::<SurfaceVertex>()
            + self.indices.capacity() * std::mem::size_of::<u32>()
            + self.extra_vertices.capacity() * std::mem::size_of::<SurfaceVertex>();
        for c in &self.neg_caps {
            bytes += c.capacity() * std::mem::size_of::<u32>();
        }
        for s in &self.coarse_stitches {
            bytes += s.capacity() * std::mem::size_of::<u32>();
        }
        for e in &self.fine_face_edges {
            bytes += e.capacity() * std::mem::size_of::<(u32, u32, u32, u32)>();
        }
        for s in &self.finer_skirts {
            bytes += s.capacity() * std::mem::size_of::<u32>();
        }
        for o in &self.face_open_edges {
            bytes += o.capacity() * std::mem::size_of::<(u32, u32)>();
        }
        for t in &self.face_open_true {
            bytes += t.capacity() * std::mem::size_of::<bool>();
        }
        for r in &self.raw_staircase_halo {
            bytes += r.capacity() * std::mem::size_of::<(u32, u32, u8)>();
        }
        for h in &self.staircase_halo_edges {
            bytes += h.capacity() * std::mem::size_of::<StaircaseQuadEdge>();
        }
        bytes += self.corner_skirt_of.len()
            * (std::mem::size_of::<((u8, u32), u32)>() + 2 * std::mem::size_of::<usize>());
        bytes
    }

    /// Shrinks every internal buffer to fit its populated length before caching in `Streaming`.
    pub fn shrink_to_fit(&mut self) {
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.extra_vertices.shrink_to_fit();
        for c in &mut self.neg_caps {
            c.shrink_to_fit();
        }
        for s in &mut self.coarse_stitches {
            s.shrink_to_fit();
        }
        for e in &mut self.fine_face_edges {
            e.shrink_to_fit();
        }
        for s in &mut self.finer_skirts {
            s.shrink_to_fit();
        }
        for o in &mut self.face_open_edges {
            o.shrink_to_fit();
        }
        for t in &mut self.face_open_true {
            t.shrink_to_fit();
        }
        for r in &mut self.raw_staircase_halo {
            r.shrink_to_fit();
        }
        for h in &mut self.staircase_halo_edges {
            h.shrink_to_fit();
        }
    }

    /// Active index list for a brick given its 6-bit coarser face neighbour mask (`coarse_face_mask`),
    /// 6-bit finer face neighbour mask (`finer_face_mask`), and test switches (`with_stitches`,
    /// `with_skirts`), with `finer_27_mask = 0`.
    #[must_use]
    pub fn active_indices(
        &self,
        coarse_face_mask: u8,
        finer_face_mask: u8,
        with_stitches: bool,
        with_skirts: bool,
    ) -> Vec<u32> {
        self.active_indices_with_pins(coarse_face_mask, finer_face_mask, 0, with_stitches, with_skirts)
    }

    /// Active index list for a brick given its 6-bit coarser face neighbour mask (`coarse_face_mask`),
    /// 6-bit `L1 -> L0` finer face mask (`finer_face_mask`), 27-neighbour finer mask (`finer_27_mask`),
    /// and switches (`with_stitches`, `with_skirts`). When a `2:1` coarser-facing boundary vertex also
    /// touches a finer neighbour (`(touch_27_mask(face_mask) & finer_27_mask) != 0`, staircase corner `B1`),
    /// finer-first pinning holds that vertex at `m = 0.0`, and this method emits the pre-indexed corner-bridge
    /// triangles connecting it cleanly to its `m = 1.0` stitch partner with zero dynamic vertex uploads.
    #[must_use]
    pub fn active_indices_with_pins(
        &self,
        coarse_face_mask: u8,
        finer_face_mask: u8,
        finer_27_mask: u32,
        with_stitches: bool,
        with_skirts: bool,
    ) -> Vec<u32> {
        let mut extra_len = 0usize;
        for (axis, cap) in self.neg_caps.iter().enumerate() {
            let face = 2 * axis;
            if (coarse_face_mask >> face) & 1 == 0 {
                extra_len += cap.len();
            }
        }
        if with_stitches {
            for face in 0..6 {
                if (coarse_face_mask >> face) & 1 != 0 {
                    extra_len += self.coarse_stitches[face].len();
                    if finer_27_mask != 0 {
                        extra_len +=
                            6 * (self.fine_face_edges[face].len() + self.staircase_halo_edges[face].len());
                    }
                }
            }
        }
        let corner_l0 = if with_skirts
            && !self.finer_skirts.iter().all(Vec::is_empty)
            && coarse_face_mask != 0
            && finer_27_mask != 0
        {
            self.active_corner_l0_edges(coarse_face_mask, finer_27_mask)
        } else {
            Vec::new()
        };
        if with_skirts {
            for (face, skirt) in self.finer_skirts.iter().enumerate() {
                if (finer_face_mask >> face) & 1 != 0 || (finer_27_mask != 0 && !skirt.is_empty()) {
                    extra_len += skirt.len();
                }
            }
            extra_len += 6 * corner_l0.len();
        }
        let mut out = Vec::with_capacity(self.indices.len() + extra_len);
        out.extend_from_slice(&self.indices);
        for (axis, cap) in self.neg_caps.iter().enumerate() {
            let face = 2 * axis;
            if (coarse_face_mask >> face) & 1 == 0 {
                out.extend_from_slice(cap);
            }
        }
        if with_stitches {
            for (face, stitch) in self.coarse_stitches.iter().enumerate() {
                if (coarse_face_mask >> face) & 1 != 0 {
                    out.extend_from_slice(stitch);
                    if finer_27_mask != 0 {
                        for &(v0, v1, b0, b1) in &self.fine_face_edges[face] {
                            let f0 = (touch_27_mask(vertex_face_mask(self.vertex_at(v0).cell))
                                & finer_27_mask)
                                != 0;
                            let f1 = (touch_27_mask(vertex_face_mask(self.vertex_at(v1).cell))
                                & finer_27_mask)
                                != 0;
                            match (f0, f1) {
                                (false, false) => {}
                                (false, true) => {
                                    if v0 != b1 && b1 != v1 && v0 != v1 {
                                        out.extend_from_slice(&[v0, b1, v1]);
                                    }
                                }
                                (true, false) => {
                                    if b0 != v1 && v1 != v0 && b0 != v0 {
                                        out.extend_from_slice(&[b0, v1, v0]);
                                    }
                                }
                                (true, true) => {
                                    if b0 != b1 && b1 != v1 && b0 != v1 {
                                        out.extend_from_slice(&[b0, b1, v1]);
                                    }
                                    if b0 != v1 && v1 != v0 && b0 != v0 {
                                        out.extend_from_slice(&[b0, v1, v0]);
                                    }
                                }
                            }
                        }
                        const AROUND_6: [[i32; 3]; 6] =
                            [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
                        for &(v0, v1, b0, b1, perp_face) in &self.staircase_halo_edges[face] {
                            if (finer_27_mask & neighbour_27_bit(AROUND_6[perp_face as usize])) == 0 {
                                continue;
                            }
                            if b0 != b1 && b1 != v1 && b0 != v1 {
                                out.extend_from_slice(&[b0, b1, v1]);
                            }
                            if b0 != v1 && v1 != v0 && b0 != v0 {
                                out.extend_from_slice(&[b0, v1, v0]);
                            }
                        }
                    }
                }
            }
        }
        if with_skirts {
            for (face, skirt) in self.finer_skirts.iter().enumerate() {
                if (finer_face_mask >> face) & 1 != 0 {
                    out.extend_from_slice(skirt);
                } else if finer_27_mask != 0 && !skirt.is_empty() {
                    for (&(u, w), tri_pair) in self.face_open_edges[face].iter().zip(skirt.as_chunks::<6>().0)
                    {
                        let common_fm = vertex_face_mask(self.vertex_at(u).cell)
                            & vertex_face_mask(self.vertex_at(w).cell);
                        if (touch_27_mask(common_fm) & finer_27_mask) != 0 {
                            out.extend_from_slice(tri_pair);
                        }
                    }
                }
            }
            for (u, w, pf) in corner_l0 {
                if let (Some(&su), Some(&sw)) =
                    (self.corner_skirt_of.get(&(pf, u)), self.corner_skirt_of.get(&(pf, w)))
                    && u != w
                    && su != sw
                {
                    out.extend_from_slice(&[u, su, w, w, su, sw]);
                }
            }
        }
        out
    }

    /// The mesh packed for the vertex arena: per vertex [`PACKED_WORDS`] words —
    /// `position.xyz` (`f32` bits), `normal` and `parent_normal` (two bytes each, one word), `colour` and
    /// `flags` (three bytes and one), `parent_position.xyz`, `parent_colour` (three bytes, one spare).
    #[must_use]
    pub fn pack(&self) -> Vec<[u32; PACKED_WORDS]> {
        self.vertices
            .iter()
            .map(|v| {
                let n = u32::from(v.normal[0])
                    | u32::from(v.normal[1]) << 8
                    | u32::from(v.parent_normal[0]) << 16
                    | u32::from(v.parent_normal[1]) << 24;
                let c = u32::from(v.colour[0])
                    | u32::from(v.colour[1]) << 8
                    | u32::from(v.colour[2]) << 16
                    | u32::from(v.flags) << 24;
                let pc = u32::from(v.parent_colour[0])
                    | u32::from(v.parent_colour[1]) << 8
                    | u32::from(v.parent_colour[2]) << 16;
                [
                    v.position[0].to_bits(),
                    v.position[1].to_bits(),
                    v.position[2].to_bits(),
                    n,
                    c,
                    v.parent_position[0].to_bits(),
                    v.parent_position[1].to_bits(),
                    v.parent_position[2].to_bits(),
                    pc,
                ]
            })
            .collect()
    }

    /// Packs `vertices` followed by `extra_vertices` for the GPU `SurfaceArena` ([`GPU_PACKED_WORDS`] = 11
    /// `u32` words, 44 B/vertex), anchoring `+axis` boundary and upper-slab morphed vertices (`cell[a] == 31`
    /// or base `parent_position[a] >= 28.0`) relative to `slot.hi_pad` (`anchor_hi` in bits `4..7` of `flags`)
    /// for 0-ULP shared-face and `2:1` stitch parity, storing the 6-bit `vertex_face_mask` in the high byte of
    /// word 8, packing `ao | parent_ao << 8 | material << 16` in word 9, and storing `morph_end_cells.to_bits()`
    /// in word 10.
    #[must_use]
    pub fn pack_gpu(&self) -> Vec<[u32; GPU_PACKED_WORDS]> {
        let hi = (SIDE - 1) as i8;
        let hi_anchor_thresh = (SIDE - 4) as f32;
        let base_len = self.vertices.len();
        self.vertices
            .iter()
            .chain(&self.extra_vertices)
            .enumerate()
            .map(|(idx, v)| {
                let is_base = idx < base_len;
                let mut anchor_hi = 0u8;
                let mut pos = v.position;
                let mut ppos = v.parent_position;
                for a in 0..3 {
                    if v.cell[a] == hi || (is_base && v.parent_position[a] >= hi_anchor_thresh) {
                        anchor_hi |= 1u8 << a;
                        pos[a] = if v.cell[a] == hi {
                            v.local_offset[a]
                        } else {
                            (f64::from(i32::from(v.cell[a]) - SIDE as i32)
                                + (1.0 + f64::from(v.local_offset[a]))) as f32
                        };
                        ppos[a] = v.parent_hi_position[a];
                    }
                }
                let face_mask = vertex_face_mask(v.cell);
                let flags = (v.flags & 0x0f) | (anchor_hi << ANCHOR_HI_SHIFT);
                let n = u32::from(v.normal[0])
                    | u32::from(v.normal[1]) << 8
                    | u32::from(v.parent_normal[0]) << 16
                    | u32::from(v.parent_normal[1]) << 24;
                let c = u32::from(v.colour[0])
                    | u32::from(v.colour[1]) << 8
                    | u32::from(v.colour[2]) << 16
                    | u32::from(flags) << 24;
                let pc = u32::from(v.parent_colour[0])
                    | u32::from(v.parent_colour[1]) << 8
                    | u32::from(v.parent_colour[2]) << 16
                    | u32::from(face_mask) << 24;
                let ao_mat = u32::from(v.ao) | u32::from(v.parent_ao) << 8 | u32::from(v.material) << 16;
                [
                    pos[0].to_bits(),
                    pos[1].to_bits(),
                    pos[2].to_bits(),
                    n,
                    c,
                    ppos[0].to_bits(),
                    ppos[1].to_bits(),
                    ppos[2].to_bits(),
                    pc,
                    ao_mat,
                    v.morph_end_cells.to_bits(),
                ]
            })
            .collect()
    }

    /// Encodes this [`SurfaceMesh`] into a compact lossless little-endian byte stream for
    /// cross-worker transfer (`cav-engine::world::wire`).
    #[must_use]
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            64 + (self.vertices.len() + self.extra_vertices.len()) * 69 + self.indices.len() * 4,
        );
        let put_u32_slice = |out: &mut Vec<u8>, items: &[u32]| {
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for &v in items {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        let put_verts = |out: &mut Vec<u8>, verts: &[SurfaceVertex]| {
            out.extend_from_slice(&(verts.len() as u32).to_le_bytes());
            for v in verts {
                for f in v.position {
                    out.extend_from_slice(&f.to_bits().to_le_bytes());
                }
                out.extend_from_slice(&v.normal);
                out.extend_from_slice(&v.colour);
                out.extend_from_slice(&v.cell.map(|c| c as u8));
                out.push(v.flags);
                for f in v.parent_position {
                    out.extend_from_slice(&f.to_bits().to_le_bytes());
                }
                out.extend_from_slice(&v.parent_normal);
                out.extend_from_slice(&v.parent_colour);
                out.push(v.ao);
                out.push(v.parent_ao);
                out.push(v.material);
                out.extend_from_slice(&v.morph_end_cells.to_bits().to_le_bytes());
                for f in v.local_offset {
                    out.extend_from_slice(&f.to_bits().to_le_bytes());
                }
                for f in v.parent_hi_position {
                    out.extend_from_slice(&f.to_bits().to_le_bytes());
                }
            }
        };
        out.push(self.level);
        for k in self.key.to_array() {
            out.extend_from_slice(&k.to_le_bytes());
        }
        put_verts(&mut out, &self.vertices);
        put_u32_slice(&mut out, &self.indices);
        put_verts(&mut out, &self.extra_vertices);
        for cap in &self.neg_caps {
            put_u32_slice(&mut out, cap);
        }
        for stitch in &self.coarse_stitches {
            put_u32_slice(&mut out, stitch);
        }
        for edges in &self.fine_face_edges {
            out.extend_from_slice(&(edges.len() as u32).to_le_bytes());
            for &(a, b, c, d) in edges {
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
                out.extend_from_slice(&c.to_le_bytes());
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
        for skirt in &self.finer_skirts {
            put_u32_slice(&mut out, skirt);
        }
        for open in &self.face_open_edges {
            out.extend_from_slice(&(open.len() as u32).to_le_bytes());
            for &(u, v) in open {
                out.extend_from_slice(&u.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for flags in &self.face_open_true {
            out.extend_from_slice(&(flags.len() as u32).to_le_bytes());
            for &b in flags {
                out.push(u8::from(b));
            }
        }
        for raw in &self.raw_staircase_halo {
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            for &(a, b, f) in raw {
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
                out.push(f);
            }
        }
        for halo in &self.staircase_halo_edges {
            out.extend_from_slice(&(halo.len() as u32).to_le_bytes());
            for &(a, b, c, d, f) in halo {
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
                out.extend_from_slice(&c.to_le_bytes());
                out.extend_from_slice(&d.to_le_bytes());
                out.push(f);
            }
        }
        out.extend_from_slice(&(self.corner_skirt_of.len() as u32).to_le_bytes());
        for (&(f, v), &s) in &self.corner_skirt_of {
            out.push(f);
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Decodes a [`SurfaceMesh`] previously encoded with [`Self::to_wire_bytes`].
    ///
    /// # Errors
    /// Returns an error if `bytes` is truncated, malformed, or has trailing bytes.
    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = at.checked_add(n).ok_or_else(|| "surface wire overflow".to_owned())?;
            let slice = bytes.get(*at..end).ok_or_else(|| "surface wire truncated".to_owned())?;
            *at = end;
            Ok(slice)
        };
        let get_u8 = |at: &mut usize| -> Result<u8, String> { Ok(take(at, 1)?[0]) };
        let get_u32 = |at: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(at, 4)?.try_into().expect("4 bytes")))
        };
        let get_i64 = |at: &mut usize| -> Result<i64, String> {
            Ok(i64::from_le_bytes(take(at, 8)?.try_into().expect("8 bytes")))
        };
        let get_f32 = |at: &mut usize| -> Result<f32, String> { Ok(f32::from_bits(get_u32(at)?)) };
        let get_count = |at: &mut usize, item_bytes: usize| -> Result<usize, String> {
            let count = get_u32(at)? as usize;
            let need =
                count.checked_mul(item_bytes).ok_or_else(|| "surface wire count overflow".to_owned())?;
            if bytes.len().saturating_sub(*at) < need {
                return Err("surface wire count exceeds buffer".to_owned());
            }
            Ok(count)
        };
        let get_u32_vec = |at: &mut usize| -> Result<Vec<u32>, String> {
            let count = get_count(at, 4)?;
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(get_u32(at)?);
            }
            Ok(v)
        };
        let get_verts = |at: &mut usize| -> Result<Vec<SurfaceVertex>, String> {
            let count = get_count(at, 69)?;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let position = [get_f32(at)?, get_f32(at)?, get_f32(at)?];
                let normal = [get_u8(at)?, get_u8(at)?];
                let colour = [get_u8(at)?, get_u8(at)?, get_u8(at)?];
                let cell = [get_u8(at)? as i8, get_u8(at)? as i8, get_u8(at)? as i8];
                let flags = get_u8(at)?;
                let parent_position = [get_f32(at)?, get_f32(at)?, get_f32(at)?];
                let parent_normal = [get_u8(at)?, get_u8(at)?];
                let parent_colour = [get_u8(at)?, get_u8(at)?, get_u8(at)?];
                let ao = get_u8(at)?;
                let parent_ao = get_u8(at)?;
                let material = get_u8(at)?;
                let morph_end_cells = get_f32(at)?;
                let local_offset = [get_f32(at)?, get_f32(at)?, get_f32(at)?];
                let parent_hi_position = [get_f32(at)?, get_f32(at)?, get_f32(at)?];
                out.push(SurfaceVertex {
                    position,
                    normal,
                    colour,
                    cell,
                    flags,
                    parent_position,
                    parent_normal,
                    parent_colour,
                    ao,
                    parent_ao,
                    material,
                    morph_end_cells,
                    local_offset,
                    parent_hi_position,
                });
            }
            Ok(out)
        };
        let level = get_u8(&mut at)?;
        let key = ChunkKey::new(get_i64(&mut at)?, get_i64(&mut at)?, get_i64(&mut at)?);
        let vertices = get_verts(&mut at)?;
        let indices = get_u32_vec(&mut at)?;
        let extra_vertices = get_verts(&mut at)?;
        let neg_caps = [get_u32_vec(&mut at)?, get_u32_vec(&mut at)?, get_u32_vec(&mut at)?];
        let coarse_stitches = [
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
        ];
        let mut fine_face_edges: [Vec<(u32, u32, u32, u32)>; 6] = Default::default();
        for dst in &mut fine_face_edges {
            let n = get_count(&mut at, 16)?;
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                list.push((get_u32(&mut at)?, get_u32(&mut at)?, get_u32(&mut at)?, get_u32(&mut at)?));
            }
            *dst = list;
        }
        let finer_skirts = [
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
            get_u32_vec(&mut at)?,
        ];
        let mut face_open_edges: [Vec<(u32, u32)>; 6] = Default::default();
        for dst in &mut face_open_edges {
            let n = get_count(&mut at, 8)?;
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                list.push((get_u32(&mut at)?, get_u32(&mut at)?));
            }
            *dst = list;
        }
        let mut face_open_true: [Vec<bool>; 6] = Default::default();
        for dst in &mut face_open_true {
            let n = get_count(&mut at, 1)?;
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                let flag = match get_u8(&mut at)? {
                    0 => false,
                    1 => true,
                    other => return Err(format!("invalid surface face_open_true flag {other}")),
                };
                list.push(flag);
            }
            *dst = list;
        }
        let mut raw_staircase_halo: [Vec<(u32, u32, u8)>; 6] = Default::default();
        for dst in &mut raw_staircase_halo {
            let n = get_count(&mut at, 9)?;
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                list.push((get_u32(&mut at)?, get_u32(&mut at)?, get_u8(&mut at)?));
            }
            *dst = list;
        }
        let mut staircase_halo_edges: [Vec<StaircaseQuadEdge>; 6] = Default::default();
        for dst in &mut staircase_halo_edges {
            let n = get_count(&mut at, 17)?;
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                list.push((
                    get_u32(&mut at)?,
                    get_u32(&mut at)?,
                    get_u32(&mut at)?,
                    get_u32(&mut at)?,
                    get_u8(&mut at)?,
                ));
            }
            *dst = list;
        }
        let map_n = get_count(&mut at, 9)?;
        let mut corner_skirt_of = BTreeMap::new();
        for _ in 0..map_n {
            let f = get_u8(&mut at)?;
            let v = get_u32(&mut at)?;
            let s = get_u32(&mut at)?;
            corner_skirt_of.insert((f, v), s);
        }
        if at != bytes.len() {
            return Err("surface wire trailing bytes".to_owned());
        }
        Ok(Self {
            level,
            key,
            vertices,
            indices,
            extra_vertices,
            neg_caps,
            coarse_stitches,
            fine_face_edges,
            finer_skirts,
            face_open_edges,
            face_open_true,
            raw_staircase_halo,
            staircase_halo_edges,
            corner_skirt_of,
        })
    }

    /// The volume enclosed by the triangles, cell units³, by the divergence theorem about
    /// `origin` (added to every vertex first). A closed mesh has the same volume about any origin; the
    /// meshes of bricks that tile a closed surface sum to its volume when each is given its own brick
    /// corner as `origin`.
    #[must_use]
    pub fn signed_volume(&self, origin: [f64; 3]) -> f64 {
        let at = |i: u32| {
            let p = self.vertices[i as usize].position;
            [f64::from(p[0]) + origin[0], f64::from(p[1]) + origin[1], f64::from(p[2]) + origin[2]]
        };
        self.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let (a, b, c) = (at(t[0]), at(t[1]), at(t[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    /// The unit normal of triangle `t` (counter-clockwise), `None` for a zero-area one.
    #[must_use]
    pub fn face_normal(&self, t: usize) -> Option<[f64; 3]> {
        let p = |i: usize| self.vertices[self.indices[3 * t + i] as usize].position.map(f64::from);
        let (a, b, c) = (p(0), p(1), p(2));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        (l > 1e-12).then(|| n.map(|c| c / l))
    }

    /// Links every vertex to its parent vertex in `parent`, the mesh of the brick one level up that
    /// contains this one (`parent.level == self.level + 1`, its key this key halved, rounding down).
    ///
    /// # Panics
    /// When `parent` is not the next level up over this brick.
    pub fn link_parent(&mut self, parent: &Self) {
        assert_eq!(parent.level, self.level + 1, "the parent is one level up");
        let half = |k: i64| k.div_euclid(2);
        assert!(
            [self.key.x, self.key.y, self.key.z].map(half) == [parent.key.x, parent.key.y, parent.key.z],
            "the parent brick must contain this one"
        );
        self.link_parents(&[parent]);
    }

    /// Links every vertex (and extra vertex) to its parent vertex across `parents` (`level == self.level + 1`),
    /// assigning default unit parent error ratio `MORPH_END_FACTOR + MORPH_PROTRUSION_CELLS / 1024.0` when
    /// `CoarseError` is not supplied by the caller.
    ///
    /// # Panics
    /// When any mesh in `parents` does not have `level == self.level + 1`.
    pub fn link_parents(&mut self, parents: &[&Self]) {
        let entries: Vec<(ChunkKey, f32, Option<&Self>)> =
            parents.iter().map(|&p| (p.key, MORPH_END_FACTOR, Some(p))).collect();
        self.link_parents_with_errors(&entries);
    }

    /// Links every vertex (and extra vertex) to its parent vertex across `parents`
    /// (`(parent_key, parent_error_cells, parent_mesh)` at `level == self.level + 1`), setting
    /// [`SurfaceVertex::morph_end_cells`] to the minimum positive `parent_error_cells = E_cut(P) / cell_k`
    /// over all parent bricks `P` whose `[-1..=31]³` child dual-cell domain contains `g_k`. Because that
    /// owner set depends solely on global dual cell `g_k`, `morph_end_cells` is bit-identical across every
    /// `1:1` brick boundary (`GM-2`) while guaranteeing `m == 1.0` at both the refine swap and the coarsen
    /// swap (`I1`).
    ///
    /// # Panics
    /// When any mesh in `parents` does not have `level == self.level + 1`.
    pub fn link_parents_with_errors(&mut self, parents: &[(ChunkKey, f32, Option<&Self>)]) {
        for &(_, _, p_opt) in parents {
            if let Some(p) = p_opt {
                assert_eq!(p.level, self.level + 1, "every parent mesh must be one level up");
            }
        }
        let half = |k: i64| k.div_euclid(2);
        let side = SIDE as i64;
        let mut error_by_key: HashMap<[i64; 3], f32> = HashMap::with_capacity(parents.len());
        let mut meshes: Vec<&Self> = Vec::with_capacity(parents.len());
        // Map global parent dual cell -> singly-linked nodes of `(piece_ordinal, parent_mesh_idx, vertex_idx)`,
        // inserting a cell from its first seen parent mesh only so duplicate boundary cells across
        // adjacent parent bricks are never entered twice (without per-cell Vec allocations).
        let mut cell_nodes: Vec<((u8, usize, u32), u32)> = Vec::new();
        let mut by_cell: HashMap<[i64; 3], (usize, u32, u32, u8)> = HashMap::new();
        for &(pkey_ck, err_cells, p_opt) in parents {
            let pkey = [pkey_ck.x, pkey_ck.y, pkey_ck.z];
            if err_cells > 0.0 {
                error_by_key.entry(pkey).and_modify(|e| *e = (*e).min(err_cells)).or_insert(err_cells);
            }
            let Some(parent) = p_opt else { continue };
            let pi = meshes.len();
            meshes.push(parent);
            by_cell.reserve(parent.vertices.len());
            cell_nodes.reserve(parent.vertices.len());
            for (vi, pv) in parent.vertices.iter().enumerate() {
                let g = [0, 1, 2].map(|a| pkey[a] * side + i64::from(pv.cell[a]));
                match by_cell.entry(g) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let node_idx = cell_nodes.len() as u32;
                        cell_nodes.push(((0, pi, vi as u32), NONE));
                        e.insert((pi, node_idx, node_idx, 1));
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let entry = o.get_mut();
                        if entry.0 == pi {
                            let ord = entry.3;
                            let node_idx = cell_nodes.len() as u32;
                            cell_nodes.push(((ord, pi, vi as u32), NONE));
                            cell_nodes[entry.2 as usize].1 = node_idx;
                            entry.2 = node_idx;
                            entry.3 = ord.saturating_add(1);
                        }
                    }
                }
            }
        }
        let ckey = [self.key.x, self.key.y, self.key.z];
        for v in self.vertices.iter_mut().chain(&mut self.extra_vertices) {
            let g = [0, 1, 2].map(|a| ckey[a] * side + i64::from(v.cell[a]));
            let mut min_err = f32::INFINITY;
            let p_ranges: [[i64; 2]; 3] = [0, 1, 2].map(|a| {
                let c0 = g[a].div_euclid(side);
                let p0 = c0.div_euclid(2);
                let p1 = if g[a].rem_euclid(side) == side - 1 { (c0 + 1).div_euclid(2) } else { p0 };
                [p0, p1]
            });
            for &pz in &p_ranges[2] {
                for &py in &p_ranges[1] {
                    for &px in &p_ranges[0] {
                        if let Some(&e) = error_by_key.get(&[px, py, pz]) {
                            min_err = min_err.min(e);
                        }
                    }
                }
            }
            let end_cells = if min_err.is_finite() { min_err } else { 0.0 };
            let home = g.map(half);
            let v_local = v.local_offset.map(|o| 1.0 + f64::from(o));
            let dist_sq = |gp: [i64; 3], pv: &SurfaceVertex| -> f64 {
                let p_local = pv.local_offset.map(|o| 1.0 + f64::from(o));
                (0..3)
                    .map(|a| {
                        let d = ((g[a] - 2 * gp[a]) as f64) + (v_local[a] - 2.0 * p_local[a]);
                        d * d
                    })
                    .sum::<f64>()
            };
            type ParentMatch = (f64, ([i64; 3], u8), usize, u32);
            let mut best: Option<ParentMatch> = None;
            let consider = |best: &mut Option<ParentMatch>, cell: [i64; 3]| {
                if let Some(&(_, head, _, _)) = by_cell.get(&cell) {
                    let mut cur = head;
                    while cur != NONE {
                        let ((ord, pi, vi), next) = cell_nodes[cur as usize];
                        let d = dist_sq(cell, &meshes[pi].vertices[vi as usize]);
                        if d <= MAX_PARENT_DIST_SQ {
                            let tie = (cell, ord);
                            if best.is_none_or(|(bd, btie, _, _)| d < bd || (d == bd && tie < btie)) {
                                *best = Some((d, tie, pi, vi));
                            }
                        }
                        cur = next;
                    }
                }
            };
            consider(&mut best, home);
            if best.is_none() {
                let r =
                    [0, 1, 2].map(|a| if home[a].rem_euclid(side) == side - 1 { (0, 0) } else { (-1, 1) });
                for dz in r[2].0..=r[2].1 {
                    for dy in r[1].0..=r[1].1 {
                        for dx in r[0].0..=r[0].1 {
                            consider(&mut best, [home[0] + dx, home[1] + dy, home[2] + dz]);
                        }
                    }
                }
            }
            match best {
                Some((_, (gp, _), pi, vi)) => {
                    let p = &meshes[pi].vertices[vi as usize];
                    let p_local = p.local_offset.map(|o| 1.0 + f64::from(o));
                    v.parent_position =
                        [0, 1, 2].map(|a| ((2 * gp[a] - side * ckey[a]) as f64 + 2.0 * p_local[a]) as f32);
                    v.parent_hi_position = [0, 1, 2]
                        .map(|a| ((2 * gp[a] - side * (ckey[a] + 1)) as f64 + 2.0 * p_local[a]) as f32);
                    v.parent_normal = p.normal;
                    v.parent_colour = p.colour;
                    v.parent_ao = p.ao;
                    v.morph_end_cells = end_cells;
                    v.flags &= !FLAG_NO_PARENT;
                }
                None => {
                    v.parent_position = v.position;
                    v.parent_hi_position = [0, 1, 2].map(|a| {
                        if v.cell[a] == (SIDE - 1) as i8 {
                            v.local_offset[a]
                        } else {
                            (f64::from(v.cell[a] as i32 - SIDE as i32) + (1.0 + f64::from(v.local_offset[a])))
                                as f32
                        }
                    });
                    v.parent_normal = v.normal;
                    v.parent_colour = v.colour;
                    v.parent_ao = v.ao;
                    v.morph_end_cells = 0.0;
                    v.flags |= FLAG_NO_PARENT;
                }
            }
        }
    }

    /// Builds conditional `2:1` transition stitch triangles on outer octant face `face` (`0..6`)
    /// reconciling this fine mesh (pinned to `m = 1.0` on `face`, with staircase-corner pairs recorded
    /// in `fine_face_edges[face]` for `B1`) against the adjacent coarser neighbour mesh `coarse`
    /// (`coarse.level == self.level + 1`, `m = 0.0` everywhere on `face_opp` under finer-first pinning).
    pub fn build_coarse_stitches(&mut self, face: usize, coarse: Option<&Self>) {
        self.build_coarse_stitches_with_neighbours(face, coarse, &[]);
    }

    /// As [`Self::build_coarse_stitches`], also supplying transverse-adjacent parent meshes
    /// (`extra_coarse`, all at `self.level + 1` sharing `face_opp`) so cross-parent `31 | 0` seam
    /// crossings route along the exact same `face_opp` boundary edges on both fine bricks (`B1`).
    pub fn build_coarse_stitches_with_neighbours(
        &mut self,
        face: usize,
        coarse: Option<&Self>,
        extra_coarse: &[&Self],
    ) {
        let (stitches, edges, halo_bridges) = self.build_stitch_lists_for_face(face, coarse, extra_coarse);
        self.coarse_stitches[face] = stitches;
        self.fine_face_edges[face] = edges;
        self.staircase_halo_edges[face] = halo_bridges;
    }

    fn build_stitch_lists_for_face(
        &mut self,
        face: usize,
        coarse: Option<&Self>,
        extra_coarse: &[&Self],
    ) -> FaceStitchLists {
        let mut out_stitches = Vec::new();
        let mut out_fine_edges = Vec::new();
        let mut out_halo_bridges = Vec::new();
        let axis = face / 2;
        let side_bit = face % 2;
        let face_opp = 2 * axis + (1 - side_bit);
        let ckey = [self.key.x, self.key.y, self.key.z];
        if (ckey[axis].rem_euclid(2) as usize) != side_bit {
            // Interior octant face inside `P_own`: always borders a sibling at `<= self.level`.
            return (out_stitches, out_fine_edges, out_halo_bridges);
        }
        if let Some(cm) = coarse {
            assert_eq!(cm.level, self.level + 1);
        }
        for &cm in extra_coarse {
            assert_eq!(cm.level, self.level + 1);
        }
        if self.face_open_edges[face].is_empty()
            && coarse.is_none_or(|cm| cm.face_open_edges[face_opp].is_empty())
            && extra_coarse.iter().all(|cm| cm.face_open_edges[face_opp].is_empty())
        {
            return (out_stitches, out_fine_edges, out_halo_bridges);
        }
        let ob_all = ckey.map(|k| k.rem_euclid(2) != 0);
        let s = SIDE as i64;
        let grid_step = s * 16384;
        let quant_thresh = (SIDE - 6) as f32;
        // Quantize in global fine-cell units anchored to the canonical `[-6, 26)` window around each
        // fine brick origin (`0`-ULP identical between linked fine vertices in `[-4.04, 36.04]` and
        // `ckey`-independent coarse vertices across all four sibling quadrants and `31 | 0` seams).
        let quant_global = |p0: [f32; 3], phi: [f32; 3]| -> [i64; 3] {
            [0, 1, 2].map(|a| {
                if p0[a] >= quant_thresh {
                    (ckey[a] + 1) * grid_step + (f64::from(phi[a]) * 16384.0).round() as i64
                } else {
                    ckey[a] * grid_step + (f64::from(p0[a]) * 16384.0).round() as i64
                }
            })
        };
        let quant_coarse = |cm: &Self, cv: &SurfaceVertex| -> [i64; 3] {
            let pk = [cm.key.x, cm.key.y, cm.key.z];
            let gp = [0, 1, 2].map(|a| pk[a] * s + i64::from(cv.cell[a]));
            let pl = cv.local_offset.map(|o| 1.0 + f64::from(o));
            [0, 1, 2].map(|a| {
                let x_glob = (2 * gp[a]) as f64 + 2.0 * pl[a];
                let mut ak = ((x_glob + 6.0) / (SIDE as f64)).floor() as i64;
                let mut rel = ((2 * gp[a] - s * ak) as f64 + 2.0 * pl[a]) as f32;
                if rel >= quant_thresh {
                    ak += 1;
                    rel = ((2 * gp[a] - s * ak) as f64 + 2.0 * pl[a]) as f32;
                } else if rel < -6.0 {
                    ak -= 1;
                    rel = ((2 * gp[a] - s * ak) as f64 + 2.0 * pl[a]) as f32;
                }
                ak * grid_step + (f64::from(rel) * 16384.0).round() as i64
            })
        };
        let mut net_edges: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
        let mut rep_of: BTreeMap<[i64; 3], u32> = BTreeMap::new();
        let mut true_edges: BTreeSet<([i64; 3], [i64; 3])> = BTreeSet::new();
        let mut fine_side_only: BTreeSet<([i64; 3], [i64; 3])> = BTreeSet::new();

        // 1. Open boundary edges of `self` on `face`, evaluated at `m = 1.0` (`parent_position`),
        //    plus `(u, w, bu, bw)` pairs (`is_true` only) for finer-first staircase-corner bridging (`B1`).
        //    When a perpendicular-claimed (`!is_true`) brick-edge segment maps at `m = 1.0` to the
        //    exact reverse `(kw, ku)` of one of `self`'s own `is_true` open edges on `face` (a collapsed
        //    `[D, A, D]` ribbon whose `!is_true` side mates `1:1` across the perpendicular face), omit
        //    that `!is_true` reverse duplicate from `net_edges` so it never self-cancels `self`'s real
        //    `face` boundary (`B1`).
        let fine_open: Vec<(u32, u32, bool)> = self.face_open_edges[face]
            .iter()
            .copied()
            .zip(self.face_open_true[face].iter().copied())
            .map(|((u, w), t)| (u, w, t))
            .collect();
        let mut fine_true_counts: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
        for &(u, w, is_true) in &fine_open {
            if is_true {
                let vu = self.vertex_at(u);
                let vw = self.vertex_at(w);
                let ku = quant_global(vu.parent_position, vu.parent_hi_position);
                let kw = quant_global(vw.parent_position, vw.parent_hi_position);
                if ku != kw {
                    *fine_true_counts.entry((ku, kw)).or_insert(0) += 1;
                }
            }
        }
        for (u, w, is_true) in fine_open {
            let vu = *self.vertex_at(u);
            let vw = *self.vertex_at(w);
            let ku = quant_global(vu.parent_position, vu.parent_hi_position);
            let kw = quant_global(vw.parent_position, vw.parent_hi_position);
            let bu = *rep_of.entry(ku).or_insert_with(|| {
                self.push_pinned_stitch_vertex(
                    &vu,
                    vu.parent_position,
                    vu.parent_hi_position,
                    vu.parent_normal,
                    vu.parent_colour,
                    vu.parent_ao,
                )
            });
            let bw = *rep_of.entry(kw).or_insert_with(|| {
                self.push_pinned_stitch_vertex(
                    &vw,
                    vw.parent_position,
                    vw.parent_hi_position,
                    vw.parent_normal,
                    vw.parent_colour,
                    vw.parent_ao,
                )
            });
            if is_true {
                out_fine_edges.push((u, w, bu, bw));
            }
            if ku != kw {
                if is_true {
                    *net_edges.entry((ku, kw)).or_insert(0) += 1;
                    true_edges.insert((ku, kw));
                } else if let Some(opp) = fine_true_counts.get_mut(&(kw, ku))
                    && *opp > 0
                {
                    *opp -= 1;
                } else {
                    *net_edges.entry((ku, kw)).or_insert(0) += 1;
                    fine_side_only.insert((ku, kw));
                }
            }
        }

        // 2. Open boundary edges of `coarse` on `face_opp` inside `self`'s quadrant `(ob, oc)`.
        //    When `coarse` is `None` (an empty `iso-0.5` coarse brick still drawn in `cut.drawn`),
        //    steps 3 & 4 below still cap any sub-cell fine mound loop poking through `face`.
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let mid_b = (2 * ckey[b].div_euclid(2) + 1) * grid_step;
        let mid_c = (2 * ckey[c].div_euclid(2) + 1) * grid_step;
        let mut coarse_side_only: BTreeSet<([i64; 3], [i64; 3])> = BTreeSet::new();
        let prune_dead_end_side_chains =
            |net: &mut BTreeMap<([i64; 3], [i64; 3]), i32>,
             f_side: &BTreeSet<([i64; 3], [i64; 3])>,
             c_side: &BTreeSet<([i64; 3], [i64; 3])>,
             trues: &BTreeSet<([i64; 3], [i64; 3])>| {
                if f_side.is_empty() && c_side.is_empty() {
                    return;
                }
                let mid_tol = 2 * 16384 + 2048;
                let at_midline = |k: [i64; 3]| -> bool {
                    (k[b] - mid_b).abs() <= mid_tol || (k[c] - mid_c).abs() <= mid_tol
                };
                loop {
                    let mut in_deg: BTreeMap<[i64; 3], i32> = BTreeMap::new();
                    let mut out_deg: BTreeMap<[i64; 3], i32> = BTreeMap::new();
                    let mut pos_adj: BTreeMap<[i64; 3], Vec<[i64; 3]>> = BTreeMap::new();
                    for (&(a, b_k), &fwd) in net.iter() {
                        let rev = net.get(&(b_k, a)).copied().unwrap_or(0);
                        if fwd > rev {
                            let d = fwd - rev;
                            *out_deg.entry(a).or_insert(0) += d;
                            *in_deg.entry(b_k).or_insert(0) += d;
                            pos_adj.entry(a).or_default().push(b_k);
                        }
                    }
                    let can_reach = |start: [i64; 3], goal: [i64; 3]| -> bool {
                        let mut seen: BTreeSet<[i64; 3]> = BTreeSet::new();
                        let mut q = std::collections::VecDeque::new();
                        seen.insert(start);
                        q.push_back(start);
                        while let Some(cur) = q.pop_front() {
                            if cur == goal {
                                return true;
                            }
                            if let Some(nbrs) = pos_adj.get(&cur) {
                                for &nx in nbrs {
                                    if seen.insert(nx) {
                                        q.push_back(nx);
                                    }
                                }
                            }
                        }
                        false
                    };
                    let mut pruned = false;
                    for &(u_k, w_k) in f_side.iter().chain(c_side.iter()) {
                        if trues.contains(&(u_k, w_k)) {
                            continue;
                        }
                        let fwd = net.get(&(u_k, w_k)).copied().unwrap_or(0);
                        let rev = net.get(&(w_k, u_k)).copied().unwrap_or(0);
                        if fwd <= rev {
                            continue;
                        }
                        let od_u = out_deg.get(&u_k).copied().unwrap_or(0);
                        let id_u = in_deg.get(&u_k).copied().unwrap_or(0);
                        let od_w = out_deg.get(&w_k).copied().unwrap_or(0);
                        let id_w = in_deg.get(&w_k).copied().unwrap_or(0);
                        let is_c_only = !f_side.contains(&(u_k, w_k));
                        let dead_u = od_u > id_u && (!is_c_only || !at_midline(u_k));
                        let dead_w = id_w > od_w && (!is_c_only || !at_midline(w_k));
                        if (dead_u || dead_w) && !can_reach(w_k, u_k) {
                            if let Some(cnt) = net.get_mut(&(u_k, w_k)) {
                                *cnt -= 1;
                            }
                            pruned = true;
                            break;
                        }
                    }
                    if !pruned {
                        break;
                    }
                }
            };

        let face_opp = 2 * axis + (1 - side_bit);
        let face_opp_bit = 1u8 << face_opp;
        let to_fine_of = |cm: &Self, cv: &SurfaceVertex| -> ([f32; 3], [f32; 3]) {
            let pk = [cm.key.x, cm.key.y, cm.key.z];
            let gp = [0, 1, 2].map(|a| pk[a] * s + i64::from(cv.cell[a]));
            let pl = cv.local_offset.map(|o| 1.0 + f64::from(o));
            let p0 = [0, 1, 2].map(|a| ((2 * gp[a] - s * ckey[a]) as f64 + 2.0 * pl[a]) as f32);
            let p32 = [0, 1, 2].map(|a| ((2 * gp[a] - s * (ckey[a] + 1)) as f64 + 2.0 * pl[a]) as f32);
            (p0, p32)
        };
        type CoarseVertRef<'a> = (&'a SurfaceMesh, u32, [f32; 3], [f32; 3]);
        let mut all_coarse_open: Vec<([i64; 3], [i64; 3], u8)> = Vec::new();
        let mut coarse_meta: BTreeMap<[i64; 3], CoarseVertRef<'_>> = BTreeMap::new();
        let mut extra_meta: BTreeMap<[i64; 3], CoarseVertRef<'_>> = BTreeMap::new();
        let mut extra_open: BTreeMap<([i64; 3], [i64; 3]), u8> = BTreeMap::new();
        let mut extra_opp_counts: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
        for &cm in extra_coarse {
            for (&(j0, j1), &is_true) in
                cm.face_open_edges[face_opp].iter().zip(cm.face_open_true[face_opp].iter())
            {
                let cv0 = cm.vertex_at(j0);
                let cv1 = cm.vertex_at(j1);
                let (p0, hi0) = to_fine_of(cm, cv0);
                let (p1, hi1) = to_fine_of(cm, cv1);
                let k0 = quant_coarse(cm, cv0);
                let k1 = quant_coarse(cm, cv1);
                extra_meta.entry(k0).or_insert((cm, j0, p0, hi0));
                extra_meta.entry(k1).or_insert((cm, j1, p1, hi1));
                if k0 != k1 {
                    let tier = u8::from(is_true);
                    extra_open.entry((k0, k1)).and_modify(|t| *t = (*t).min(tier)).or_insert(tier);
                    *extra_opp_counts.entry((k0, k1)).or_insert(0) += 1;
                }
            }
        }

        if let Some(coarse) = coarse {
            let ob = usize::from(ob_all[b]);
            let oc = usize::from(ob_all[c]);
            let coarse_edges = &coarse.face_open_edges[face_opp];
            let coarse_flags = &coarse.face_open_true[face_opp];
            let mut coarse_true_counts: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
            for (&(j0, j1), &is_true) in coarse_edges.iter().zip(coarse_flags.iter()) {
                if !is_true {
                    continue;
                }
                let cv0 = coarse.vertex_at(j0);
                let cv1 = coarse.vertex_at(j1);
                let qb = usize::from(cv0.cell[b].max(cv1.cell[b]) > 15);
                let qc = usize::from(cv0.cell[c].max(cv1.cell[c]) > 15);
                if qb == ob && qc == oc {
                    let k0 = quant_coarse(coarse, cv0);
                    let k1 = quant_coarse(coarse, cv1);
                    if k0 != k1 {
                        *coarse_true_counts.entry((k0, k1)).or_insert(0) += 1;
                    }
                }
            }
            all_coarse_open.reserve(coarse_edges.len());
            for (&(j0, j1), &is_true) in coarse_edges.iter().zip(coarse_flags.iter()) {
                let cv0 = coarse.vertex_at(j0);
                let cv1 = coarse.vertex_at(j1);
                let (p0, hi0) = to_fine_of(coarse, cv0);
                let (p1, hi1) = to_fine_of(coarse, cv1);
                let k0 = quant_coarse(coarse, cv0);
                let k1 = quant_coarse(coarse, cv1);
                coarse_meta.entry(k0).or_insert((coarse, j0, p0, hi0));
                coarse_meta.entry(k1).or_insert((coarse, j1, p1, hi1));
                if k0 != k1 {
                    all_coarse_open.push((k0, k1, u8::from(is_true)));
                    if let Some(rem_opp) = extra_opp_counts.get_mut(&(k1, k0))
                        && *rem_opp > 0
                    {
                        *rem_opp -= 1;
                        continue;
                    }
                }
                let qb = usize::from(cv0.cell[b].max(cv1.cell[b]) > 15);
                let qc = usize::from(cv0.cell[c].max(cv1.cell[c]) > 15);
                if qb != ob || qc != oc {
                    continue;
                }
                if !is_true
                    && k0 != k1
                    && let Some(opp) = coarse_true_counts.get_mut(&(k1, k0))
                    && *opp > 0
                {
                    *opp -= 1;
                    continue;
                }
                rep_of.entry(k0).or_insert_with(|| {
                    self.push_pinned_stitch_vertex(cv0, p0, hi0, cv0.normal, cv0.colour, cv0.ao)
                });
                rep_of.entry(k1).or_insert_with(|| {
                    self.push_pinned_stitch_vertex(cv1, p1, hi1, cv1.normal, cv1.colour, cv1.ao)
                });
                if k0 != k1 {
                    *net_edges.entry((k0, k1)).or_insert(0) += 1;
                    if is_true {
                        true_edges.insert((k0, k1));
                    } else {
                        coarse_side_only.insert((k0, k1));
                    }
                }
            }
        }

        prune_dead_end_side_chains(&mut net_edges, &fine_side_only, &coarse_side_only, &true_edges);

        // 2b. Quadrant-midline, `(16, 16)` central-cross, and cross-parent `31 | 0` Eulerian closure (`B1`).
        if coarse.is_some() || !extra_coarse.is_empty() {
            let mut bal: BTreeMap<[i64; 3], i32> = BTreeMap::new();
            for (&(a, b_k), &cnt) in &net_edges {
                if cnt != 0 {
                    *bal.entry(a).or_insert(0) += cnt;
                    *bal.entry(b_k).or_insert(0) -= cnt;
                }
            }
            bal.retain(|_, &mut d| d != 0);
            if !bal.is_empty() {
                if let Some(cm) = coarse {
                    for (j, cv) in cm.vertices.iter().enumerate() {
                        if (vertex_face_mask(cv.cell) & face_opp_bit) != 0 {
                            let (p, hi) = to_fine_of(cm, cv);
                            let k = quant_coarse(cm, cv);
                            coarse_meta.entry(k).or_insert((cm, j as u32, p, hi));
                        }
                    }
                }
                for &cm in extra_coarse {
                    for (j, cv) in cm.vertices.iter().enumerate() {
                        if (vertex_face_mask(cv.cell) & face_opp_bit) != 0 {
                            let (p, hi) = to_fine_of(cm, cv);
                            let k = quant_coarse(cm, cv);
                            extra_meta.entry(k).or_insert((cm, j as u32, p, hi));
                        }
                    }
                }
                for (&k, &v) in &extra_meta {
                    coarse_meta.entry(k).or_insert(v);
                }
                all_coarse_open.extend(extra_open.iter().map(|(&(k0, k1), &tier)| (k0, k1, tier)));
                let meta_keys: Vec<[i64; 3]> = coarse_meta.keys().copied().collect();
                let seam = SeamBox {
                    axes: (b, c),
                    ckey_bc: (ckey[b], ckey[c]),
                    ob_bc: (ob_all[b], ob_all[c]),
                    grid_step,
                };
                balance_quadrant_stitch_edges(
                    &mut net_edges,
                    &mut true_edges,
                    &bal,
                    &meta_keys,
                    &all_coarse_open,
                    seam,
                );
                for (&(a, b_k), &fwd) in &net_edges {
                    let rev = net_edges.get(&(b_k, a)).copied().unwrap_or(0);
                    if fwd > rev {
                        for key in [a, b_k] {
                            if !rep_of.contains_key(&key)
                                && let Some(&(cm, j, p, hi)) =
                                    coarse_meta.get(&key).or_else(|| extra_meta.get(&key))
                            {
                                let cv = cm.vertex_at(j);
                                let idx =
                                    self.push_pinned_stitch_vertex(cv, p, hi, cv.normal, cv.colour, cv.ao);
                                rep_of.insert(key, idx);
                            }
                        }
                    }
                }
            }
        }

        // 3. Cancel opposing directed edges `(a -> b)` vs `(b -> a)`.
        let mut adj: BTreeMap<[i64; 3], Vec<[i64; 3]>> = BTreeMap::new();
        for (&(a, b_k), &fwd) in &net_edges {
            let rev = net_edges.get(&(b_k, a)).copied().unwrap_or(0);
            if fwd > rev && rep_of.contains_key(&a) && rep_of.contains_key(&b_k) {
                for _ in 0..(fwd - rev) {
                    adj.entry(a).or_default().push(b_k);
                }
            }
        }
        // 4. Decompose remaining directed edges into simple cycles and triangulate by 2D-projected
        //    Newell ear-clipping (`M6`), skipping pure flat-sheet side-perimeter loops (`!has_true`).
        if !adj.is_empty() {
            let starts: Vec<[i64; 3]> = adj.keys().copied().collect();
            for start in starts {
                while adj.get(&start).is_some_and(|v| !v.is_empty()) {
                    let mut stack: Vec<[i64; 3]> = vec![start];
                    while let Some(&curr) = stack.last() {
                        let next_opt = adj.get_mut(&curr).and_then(Vec::pop);
                        let Some(next) = next_opt else {
                            stack.pop();
                            continue;
                        };
                        if let Some(pos) = stack.iter().position(|&k| k == next) {
                            let cycle = &stack[pos..];
                            if cycle.len() >= 3 {
                                let has_true = (0..cycle.len())
                                    .any(|i| true_edges.contains(&(cycle[i], cycle[(i + 1) % cycle.len()])));
                                if has_true {
                                    self.triangulate_stitch_cycle_into(&mut out_stitches, cycle, &rep_of);
                                }
                            }
                            stack.truncate(pos + 1);
                        } else {
                            stack.push(next);
                        }
                    }
                }
            }
        }

        let raw_halo: Vec<(u32, u32, u8)> = self.raw_staircase_halo[face].clone();
        for (u, w, perp_face) in raw_halo {
            let vu = *self.vertex_at(u);
            let vw = *self.vertex_at(w);
            let ku = quant_global(vu.parent_position, vu.parent_hi_position);
            let kw = quant_global(vw.parent_position, vw.parent_hi_position);
            let bu = *rep_of.entry(ku).or_insert_with(|| {
                self.push_pinned_stitch_vertex(
                    &vu,
                    vu.parent_position,
                    vu.parent_hi_position,
                    vu.parent_normal,
                    vu.parent_colour,
                    vu.parent_ao,
                )
            });
            let bw = *rep_of.entry(kw).or_insert_with(|| {
                self.push_pinned_stitch_vertex(
                    &vw,
                    vw.parent_position,
                    vw.parent_hi_position,
                    vw.parent_normal,
                    vw.parent_colour,
                    vw.parent_ao,
                )
            });
            out_halo_bridges.push((u, w, bu, bw, perp_face));
        }

        (out_stitches, out_fine_edges, out_halo_bridges)
    }

    /// Ear-clips the reversed polygon of `cycle` onto its dominant Newell normal plane (`M6`),
    /// preserving 100 % of directed boundary edges while avoiding folded triangles under `Face::Back`.
    #[cfg(test)]
    fn triangulate_stitch_cycle(
        &mut self,
        face: usize,
        cycle: &[[i64; 3]],
        rep_of: &BTreeMap<[i64; 3], u32>,
    ) {
        let mut buf = std::mem::take(&mut self.coarse_stitches[face]);
        self.triangulate_stitch_cycle_into(&mut buf, cycle, rep_of);
        self.coarse_stitches[face] = buf;
    }

    fn triangulate_stitch_cycle_into(
        &self,
        out_stitches: &mut Vec<u32>,
        cycle: &[[i64; 3]],
        rep_of: &BTreeMap<[i64; 3], u32>,
    ) {
        let mut poly: Vec<u32> = Vec::with_capacity(cycle.len());
        poly.push(rep_of[&cycle[0]]);
        for i in (1..cycle.len()).rev() {
            let r = rep_of[&cycle[i]];
            if poly.last().copied() != Some(r) {
                poly.push(r);
            }
        }
        while poly.len() > 1 && poly.last() == poly.first() {
            poly.pop();
        }
        if poly.len() < 3 {
            return;
        }
        if poly.len() == 3 {
            if poly[0] != poly[1] && poly[1] != poly[2] && poly[0] != poly[2] {
                out_stitches.extend_from_slice(&[poly[0], poly[1], poly[2]]);
            }
            return;
        }
        let mut n_poly = [0.0f64; 3];
        for i in 0..poly.len() {
            let a = self.vertex_at(poly[i]).position.map(f64::from);
            let b = self.vertex_at(poly[(i + 1) % poly.len()]).position.map(f64::from);
            n_poly[0] += (a[1] - b[1]) * (a[2] + b[2]);
            n_poly[1] += (a[2] - b[2]) * (a[0] + b[0]);
            n_poly[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        let abs_n = n_poly.map(f64::abs);
        let dom = if abs_n[0] >= abs_n[1] && abs_n[0] >= abs_n[2] {
            0
        } else if abs_n[1] >= abs_n[2] {
            1
        } else {
            2
        };
        let (u_ax, v_ax) =
            if n_poly[dom] >= 0.0 { ((dom + 1) % 3, (dom + 2) % 3) } else { ((dom + 2) % 3, (dom + 1) % 3) };
        let mut pts: Vec<[f64; 2]> = poly
            .iter()
            .map(|&id| {
                let p = self.vertex_at(id).position.map(f64::from);
                [p[u_ax], p[v_ax]]
            })
            .collect();
        let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        let dist2 = |a: [f64; 2], b: [f64; 2]| -> f64 { (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) };
        while poly.len() > 3 {
            let len = poly.len();
            let mut best_ear: Option<(f64, usize)> = None;
            let mut best_fallback: Option<(f64, usize)> = None;
            for i in 0..len {
                let prev = (i + len - 1) % len;
                let next = (i + 1) % len;
                let (ia, ib, ic) = (poly[prev], poly[i], poly[next]);
                if ia == ib || ib == ic || ia == ic {
                    best_ear = Some((f64::INFINITY, i));
                    break;
                }
                let (pa, pb, pc) = (pts[prev], pts[i], pts[next]);
                let area2 = cross2(pa, pb, pc);
                let perim2 = (dist2(pa, pb) + dist2(pb, pc) + dist2(pc, pa)).max(1e-24);
                let quality = area2 / perim2;
                if best_fallback.is_none_or(|(bq, _)| quality > bq) {
                    best_fallback = Some((quality, i));
                }
                if area2 <= 1e-12 {
                    continue;
                }
                let contains_other = (0..len).any(|j| {
                    let pj_id = poly[j];
                    if pj_id == ia || pj_id == ib || pj_id == ic {
                        return false;
                    }
                    let pj = pts[j];
                    cross2(pa, pb, pj) >= -1e-12
                        && cross2(pb, pc, pj) >= -1e-12
                        && cross2(pc, pa, pj) >= -1e-12
                });
                if !contains_other && best_ear.is_none_or(|(bq, _)| quality > bq) {
                    best_ear = Some((quality, i));
                }
            }
            let pick = best_ear.or(best_fallback).map_or(1, |(_, idx)| idx);
            let prev = (pick + len - 1) % len;
            let next = (pick + 1) % len;
            let (ia, ib, ic) = (poly[prev], poly[pick], poly[next]);
            if ia != ib && ib != ic && ia != ic {
                out_stitches.extend_from_slice(&[ia, ib, ic]);
            }
            poly.remove(pick);
            pts.remove(pick);
        }
        if poly.len() == 3 && poly[0] != poly[1] && poly[1] != poly[2] && poly[0] != poly[2] {
            out_stitches.extend_from_slice(&[poly[0], poly[1], poly[2]]);
        }
    }

    fn push_pinned_stitch_vertex(
        &mut self,
        template: &SurfaceVertex,
        pos_0: [f32; 3],
        pos_hi: [f32; 3],
        normal: [u8; 2],
        colour: [u8; 3],
        ao: u8,
    ) -> u32 {
        let hi_i8 = (SIDE - 1) as i8;
        let hi_anchor_thresh = (SIDE - 4) as f32;
        // Anchor any upper-boundary coordinate in `[28, 36]` to `hi_pad` (`32.0`) and `[-4, 28)` to
        // `lo_cell` (`0.0`), matching `pack_gpu()` so both base `m = 1.0` vertices and adjacent bricks
        // sharing a `32.0 / 0.0` boundary evaluate `b` from the exact same world anchor to 0 ULP (`B1`, `GM-2`).
        let cell = [0, 1, 2].map(|a| if pos_0[a] >= hi_anchor_thresh { hi_i8 } else { 0 });
        let local_offset = [0, 1, 2].map(|a| if cell[a] == hi_i8 { pos_hi[a] } else { pos_0[a] });
        let idx = (self.vertices.len() + self.extra_vertices.len()) as u32;
        self.extra_vertices.push(SurfaceVertex {
            position: pos_0,
            normal,
            colour,
            cell,
            flags: template.flags & (FLAG_NO_PARENT | FLAG_FEATURE | FLAG_SPLIT),
            parent_position: pos_0,
            parent_normal: normal,
            parent_colour: colour,
            ao,
            parent_ao: ao,
            material: template.material,
            morph_end_cells: 0.0,
            local_offset,
            parent_hi_position: pos_hi,
        });
        idx
    }

    /// Exact open directed boundary edges `(u -> v)` of `self.indices` (plus perpendicular `neg_caps`)
    /// crossing `face` (`0..6`), partitioned against the 1-cell halo quads in [`Mesher`].
    #[must_use]
    pub fn open_face_edges(&self, face: usize) -> Vec<(u32, u32)> {
        self.face_open_edges[face].clone()
    }

    /// Active `(b0, b1)` pinned `m = 1.0` staircase-corner edges on `L1` (`self.level == 1`) where `face`
    /// borders a drawn `L2` brick (`(coarse_face_mask >> face) & 1 != 0`) and `perp_face` borders drawn `L0`
    /// Returns net exposed `L1 -> L0` directed boundary edges `(u -> w)` created on `self` (`level == 1`)
    /// by active `fine_face_edges` and `staircase_halo_edges` corner-bridge triangles facing drawn `L0`
    /// chunks (`l0_finer_27_mask`), covered on GPU by `corner_skirt_of` (`B1`, `LT-11`).
    #[must_use]
    pub fn active_staircase_l0_edges(&self, coarse_face_mask: u8, l0_finer_27_mask: u32) -> Vec<(u32, u32)> {
        self.active_corner_l0_edges(coarse_face_mask, l0_finer_27_mask)
            .into_iter()
            .map(|(u, w, _)| (u, w))
            .collect()
    }

    fn active_corner_l0_edges(&self, coarse_face_mask: u8, l0_finer_27_mask: u32) -> Vec<(u32, u32, u8)> {
        let mut out = Vec::new();
        if self.finer_skirts.iter().all(Vec::is_empty) || coarse_face_mask == 0 || l0_finer_27_mask == 0 {
            return out;
        }
        const AROUND_6: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
        let base_len = self.vertices.len() as u32;
        for face in 0..6 {
            if (coarse_face_mask >> face) & 1 == 0 {
                continue;
            }
            let mut bridge_tris: Vec<[u32; 3]> = Vec::new();
            for &(v0, v1, b0, b1) in &self.fine_face_edges[face] {
                let f0 = (touch_27_mask(vertex_face_mask(self.vertex_at(v0).cell)) & l0_finer_27_mask) != 0;
                let f1 = (touch_27_mask(vertex_face_mask(self.vertex_at(v1).cell)) & l0_finer_27_mask) != 0;
                match (f0, f1) {
                    (false, false) => {}
                    (false, true) => {
                        if v0 != b1 && b1 != v1 && v0 != v1 {
                            bridge_tris.push([v0, b1, v1]);
                        }
                    }
                    (true, false) => {
                        if b0 != v1 && v1 != v0 && b0 != v0 {
                            bridge_tris.push([b0, v1, v0]);
                        }
                    }
                    (true, true) => {
                        if b0 != b1 && b1 != v1 && b0 != v1 {
                            bridge_tris.push([b0, b1, v1]);
                        }
                        if b0 != v1 && v1 != v0 && b0 != v0 {
                            bridge_tris.push([b0, v1, v0]);
                        }
                    }
                }
            }
            for &(v0, v1, b0, b1, perp_face) in &self.staircase_halo_edges[face] {
                if (l0_finer_27_mask & neighbour_27_bit(AROUND_6[perp_face as usize])) == 0 {
                    continue;
                }
                if b0 != b1 && b1 != v1 && b0 != v1 {
                    bridge_tris.push([b0, b1, v1]);
                }
                if b0 != v1 && v1 != v0 && b0 != v0 {
                    bridge_tris.push([b0, v1, v0]);
                }
            }
            if bridge_tris.is_empty() {
                continue;
            }
            let mut net: BTreeMap<(u32, u32), i32> = BTreeMap::new();
            let mut add_edge = |a: u32, b: u32| {
                if a == b {
                    return;
                }
                if let Some(rev) = net.get_mut(&(b, a))
                    && *rev > 0
                {
                    *rev -= 1;
                    return;
                }
                *net.entry((a, b)).or_insert(0) += 1;
            };
            for tri in &bridge_tris {
                add_edge(tri[0], tri[1]);
                add_edge(tri[1], tri[2]);
                add_edge(tri[2], tri[0]);
            }
            for (u, w) in self.open_face_edges(face) {
                add_edge(u, w);
            }
            for st in self.coarse_stitches[face].as_chunks::<3>().0 {
                add_edge(st[0], st[1]);
                add_edge(st[1], st[2]);
                add_edge(st[2], st[0]);
            }
            let bridge_edges: BTreeSet<(u32, u32)> =
                bridge_tris.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).collect();
            let own_axis_bits = 3u8 << (2 * (face / 2));
            for ((u, w), cnt) in net {
                if cnt <= 0 || !bridge_edges.contains(&(u, w)) {
                    continue;
                }
                let raw_mask = match (u < base_len, w < base_len) {
                    (true, true) => {
                        vertex_face_mask(self.vertex_at(u).cell) & vertex_face_mask(self.vertex_at(w).cell)
                    }
                    (true, false) => vertex_face_mask(self.vertex_at(u).cell),
                    (false, true) => vertex_face_mask(self.vertex_at(w).cell),
                    (false, false) => 0,
                };
                let perp_mask = raw_mask & !own_axis_bits;
                for pf in 0..6u8 {
                    if (perp_mask >> pf) & 1 != 0
                        && (l0_finer_27_mask & neighbour_27_bit(AROUND_6[pf as usize])) != 0
                    {
                        for _ in 0..cnt {
                            out.push((u, w, pf));
                        }
                        break;
                    }
                }
            }
        }
        out
    }

    /// Builds conditional `L1 -> L0` matter-clamped inward face skirts on all 6 faces using the
    /// brick's occupancy `fraction` field so thin sheets/decks clamp inside matter without poking
    /// into air gaps (`LT-11`).
    pub fn build_finer_skirts(&mut self, centre: &CoarseBrick) {
        self.build_finer_skirts_with_clamp(centre, true);
    }

    /// Builds `finer_skirts` with matter clamping (`clamp_to_matter == true`) or fixed `1.10`-cell
    /// depth (`clamp_to_matter == false`, `LT-11` paired failing control).
    pub(crate) fn build_finer_skirts_with_clamp(&mut self, centre: &CoarseBrick, clamp_to_matter: bool) {
        let hi_i8 = (SIDE - 1) as i8;
        self.corner_skirt_of.clear();
        for face in 0..6 {
            self.finer_skirts[face].clear();
            let open = self.open_face_edges(face);
            if !open.is_empty() {
                let axis = face / 2;
                let side_bit = face % 2;
                let mut skirt_of: BTreeMap<u32, u32> = BTreeMap::new();
                for (u, w) in open {
                    let su = *skirt_of.entry(u).or_insert_with(|| {
                        let s = self.make_skirt_vertex(axis, side_bit, hi_i8, u, centre, clamp_to_matter);
                        self.corner_skirt_of.insert((face as u8, u), s);
                        s
                    });
                    let sw = *skirt_of.entry(w).or_insert_with(|| {
                        let s = self.make_skirt_vertex(axis, side_bit, hi_i8, w, centre, clamp_to_matter);
                        self.corner_skirt_of.insert((face as u8, w), s);
                        s
                    });
                    debug_assert!(u != w && u != su && su != w && w != sw && su != sw);
                    self.finer_skirts[face].extend_from_slice(&[u, su, w, w, su, sw]);
                }
            }
        }
        for face in 0..6 {
            let own_axis_bits = 3u8 << (2 * (face / 2));
            let fine_edges = self.fine_face_edges[face].clone();
            for (v0, v1, b0, b1) in fine_edges {
                for (v_base, b_st) in [(v0, b0), (v1, b1)] {
                    let perp_mask = vertex_face_mask(self.vertex_at(v_base).cell) & !own_axis_bits;
                    for pf in 0..6u8 {
                        if (perp_mask >> pf) & 1 == 0 {
                            continue;
                        }
                        let p_axis = usize::from(pf) / 2;
                        let p_side = usize::from(pf) % 2;
                        if !self.corner_skirt_of.contains_key(&(pf, v_base)) {
                            let sv = self.make_skirt_vertex(
                                p_axis,
                                p_side,
                                hi_i8,
                                v_base,
                                centre,
                                clamp_to_matter,
                            );
                            self.corner_skirt_of.insert((pf, v_base), sv);
                        }
                        if !self.corner_skirt_of.contains_key(&(pf, b_st)) {
                            let sb =
                                self.make_skirt_vertex(p_axis, p_side, hi_i8, b_st, centre, clamp_to_matter);
                            self.corner_skirt_of.insert((pf, b_st), sb);
                        }
                    }
                }
            }
            let halo = self.staircase_halo_edges[face].clone();
            for (v0, v1, b0, b1, perp_face) in halo {
                let p_axis = usize::from(perp_face) / 2;
                let p_side = usize::from(perp_face) % 2;
                for idx in [v0, v1, b0, b1] {
                    if !self.corner_skirt_of.contains_key(&(perp_face, idx)) {
                        let s = self.make_skirt_vertex(p_axis, p_side, hi_i8, idx, centre, clamp_to_matter);
                        self.corner_skirt_of.insert((perp_face, idx), s);
                    }
                }
            }
        }
    }

    fn make_skirt_vertex(
        &mut self,
        axis: usize,
        side_bit: usize,
        hi_i8: i8,
        idx: u32,
        centre: &CoarseBrick,
        clamp_to_matter: bool,
    ) -> u32 {
        let is_base = (idx as usize) < self.vertices.len();
        let v = *self.vertex_at(idx);
        let n = decode_normal(v.normal).unwrap_or([0.0, 0.0, 1.0]);
        let face_dir = |norm: [f64; 3]| -> [f64; 3] {
            let mut d = norm;
            d[axis] *= 0.25;
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if len > 0.15 { d.map(|c| c / len) } else { norm }
        };
        let dir = face_dir(n);
        // Probe both the mid-step (`0.65`) and the candidate full-skirt destination (`FULL_BETA = 1.05`)
        // along `-dir` inside `centre` so a skirt never lands inside an air cell (`LT-11`).
        const FULL_BETA: f64 = 1.05;
        let probe_at = |step: f64| -> [usize; 3] {
            [0, 1, 2].map(|a| {
                let c = (f64::from(v.position[a]) - step * dir[a]).floor() as i32;
                c.clamp(0, (SIDE - 1) as i32) as usize
            })
        };
        let near_cell = [0, 1, 2].map(|a| (v.cell[a] as i32).clamp(0, (SIDE - 1) as i32) as usize);
        let f_mid = centre.fraction[super::index(probe_at(0.65))];
        let f_dest = centre.fraction[super::index(probe_at(FULL_BETA))];
        let f_inward = f_mid.min(f_dest);
        let f_near = centre.fraction[super::index(near_cell)];
        let beta = if !clamp_to_matter || f_inward >= DRAW_FRACTION {
            FULL_BETA
        } else {
            (0.40 * f64::from(f_mid.max(f_near))).clamp(0.18, 0.45)
        };
        let np = decode_normal(v.parent_normal).unwrap_or(n);
        let dir_p = face_dir(np);
        let mut s_pos = [0, 1, 2].map(|a| (f64::from(v.position[a]) - beta * dir[a]) as f32);
        let mut s_ppos = if is_base {
            [0, 1, 2].map(|a| (f64::from(v.parent_position[a]) - beta * dir_p[a]) as f32)
        } else {
            s_pos
        };
        let nudge_target = if side_bit == 0 { -0.02f32 } else { SIDE as f32 + 0.02 };
        let wants_nudge = |cur: f32| if side_bit == 0 { cur > nudge_target } else { cur < nudge_target };
        if wants_nudge(s_pos[axis]) {
            let mut cand = s_pos;
            cand[axis] = nudge_target;
            let dot_n: f64 = (0..3).map(|a| (f64::from(cand[a]) - f64::from(v.position[a])) * n[a]).sum();
            if dot_n <= -0.05 * beta {
                s_pos = cand;
            }
        }
        if is_base && wants_nudge(s_ppos[axis]) {
            let mut cand = s_ppos;
            cand[axis] = nudge_target;
            let dot_np: f64 =
                (0..3).map(|a| (f64::from(cand[a]) - f64::from(v.parent_position[a])) * np[a]).sum();
            if dot_np <= -0.05 * beta {
                s_ppos = cand;
            }
        }
        if !is_base {
            s_ppos = s_pos;
        }
        let s_hi = [0, 1, 2].map(|a| (f64::from(s_pos[a]) - SIDE as f64) as f32);
        let s_phi = [0, 1, 2].map(|a| (f64::from(s_ppos[a]) - SIDE as f64) as f32);
        let cell = if is_base {
            let mut c = v.cell;
            c[axis] = if side_bit == 0 { -1 } else { hi_i8 };
            c
        } else {
            let hi_anchor_thresh = (SIDE - 4) as f32;
            [0, 1, 2].map(|a| if s_pos[a] >= hi_anchor_thresh { hi_i8 } else { 0 })
        };
        let local_offset = [0, 1, 2].map(|a| if cell[a] == hi_i8 { s_hi[a] } else { s_pos[a] });
        let out_idx = (self.vertices.len() + self.extra_vertices.len()) as u32;
        self.extra_vertices.push(SurfaceVertex {
            position: s_pos,
            normal: v.normal,
            colour: v.colour,
            cell,
            flags: v.flags,
            parent_position: s_ppos,
            parent_normal: v.parent_normal,
            parent_colour: v.parent_colour,
            ao: v.ao,
            parent_ao: v.parent_ao,
            material: v.material,
            morph_end_cells: if is_base { v.morph_end_cells } else { 0.0 },
            local_offset,
            parent_hi_position: s_phi,
        });
        out_idx
    }
}

/// The bricks around one: the brick itself and up to 26 neighbours of its level (an absent one is air).
#[derive(Clone, Copy, Debug)]
pub struct Neighbourhood<'a> {
    bricks: [Option<&'a CoarseBrick>; 27],
    /// Whether the `-X`, `-Y`, `-Z` face neighbours are verified empty in the world so `-axis` outer
    /// crossing quads (`w[axis] == PAD - 1`) are emitted into [`SurfaceMesh::neg_caps`].
    empty_neg: [bool; 3],
}

impl<'a> Neighbourhood<'a> {
    /// `brick` with no neighbour made: its faces' quads are made as if the air began there.
    #[must_use]
    pub fn alone(brick: &'a CoarseBrick) -> Self {
        let mut bricks = [None; 27];
        bricks[Self::slot([0, 0, 0])] = Some(brick);
        Self { bricks, empty_neg: [false; 3] }
    }

    /// This neighbourhood with `brick` as the neighbour at offset `d` (each `−1`, `0` or `1`; `[0, 0, 0]` is the
    /// brick itself).
    #[must_use]
    pub fn with(mut self, d: [i32; 3], brick: &'a CoarseBrick) -> Self {
        self.bricks[Self::slot(d)] = Some(brick);
        self
    }

    /// Marks which of the `-X`, `-Y`, `-Z` face neighbours are verified empty in the world so `-axis`
    /// outer world walls are emitted into [`SurfaceMesh::neg_caps`].
    #[must_use]
    pub const fn with_empty_neg(mut self, empty_neg: [bool; 3]) -> Self {
        self.empty_neg = empty_neg;
        self
    }

    fn slot(d: [i32; 3]) -> usize {
        ((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1)) as usize
    }

    /// The brick at the centre.
    fn centre(&self) -> &CoarseBrick {
        self.bricks[Self::slot([0, 0, 0])].expect("a neighbourhood holds its own brick")
    }
}

/// Routes quadrant-boundary imbalances `bal[v] = out_q(v) - in_q(v)` along a canonical single-tree
/// Kruskal MST built solely from `coarse`'s boundary-slab vertices (`coarse_meta`, prioritizing actual
#[derive(Clone, Copy)]
struct SeamBox {
    axes: (usize, usize),
    ckey_bc: (i64, i64),
    ob_bc: (bool, bool),
    grid_step: i64,
}

/// Routes boundary imbalances `bal[v] = out_q(v) - in_q(v)` in two stages (`B1`):
/// 1. Disjoint 1D outer-parent-wall segments (`outer_b` and `outer_c`, strictly interior to `self`'s
///    transverse span away from `15 | 16` midlines and 4-brick corners) pair connected wall imbalances
///    via canonical `minmax(u, v)` shortest paths so local `31 | 0` wall chains never detour around cycles.
/// 2. All remaining `15 | 16` quadrant-midline, `(16, 16)` central-cross, and multi-brick imbalances
///    route along the canonical Kruskal spanning tree over `nodes`, guaranteeing linear cancellation
///    (`∑_q bal_q[v] == 0`) across 3- and 4-brick junctions and eye-shaped boundary lenses.
fn balance_quadrant_stitch_edges(
    net_edges: &mut BTreeMap<([i64; 3], [i64; 3]), i32>,
    true_edges: &mut BTreeSet<([i64; 3], [i64; 3])>,
    bal: &BTreeMap<[i64; 3], i32>,
    nodes: &[[i64; 3]],
    all_coarse_open: &[([i64; 3], [i64; 3], u8)],
    seam: SeamBox,
) {
    if nodes.is_empty() {
        return;
    }
    let dist_sq = |a: [i64; 3], b: [i64; 3]| -> i128 {
        let dx = i128::from(a[0]) - i128::from(b[0]);
        let dy = i128::from(a[1]) - i128::from(b[1]);
        let dz = i128::from(a[2]) - i128::from(b[2]);
        dx * dx + dy * dy + dz * dz
    };
    let edge_len =
        |a: [i64; 3], b: [i64; 3]| -> i64 { ((dist_sq(a, b) as f64).sqrt().round() as i64).max(1) };

    let (b, c) = seam.axes;
    let b_lo = seam.ckey_bc.0 * seam.grid_step;
    let b_hi = (seam.ckey_bc.0 + 1) * seam.grid_step;
    let c_lo = seam.ckey_bc.1 * seam.grid_step;
    let c_hi = (seam.ckey_bc.1 + 1) * seam.grid_step;
    let outer_b = if seam.ob_bc.0 { b_hi } else { b_lo };
    let outer_c = if seam.ob_bc.1 { c_hi } else { c_lo };
    let wall_tol = 2 * 16384 + 2048;

    let mut rem_bal = bal.clone();
    let wall_nodes: Vec<[i64; 3]> = {
        let s: BTreeSet<[i64; 3]> = nodes.iter().copied().chain(rem_bal.keys().copied()).collect();
        s.into_iter().collect()
    };
    let wn = wall_nodes.len();
    for wall_id in 0..2 {
        let in_wall = |k: [i64; 3]| -> bool {
            if wall_id == 0 {
                (k[b] - outer_b).abs() <= wall_tol && k[c] > c_lo + wall_tol && k[c] < c_hi - wall_tol
            } else {
                (k[c] - outer_c).abs() <= wall_tol && k[b] > b_lo + wall_tol && k[b] < b_hi - wall_tol
            }
        };
        let mut pos: Vec<(usize, i32)> = Vec::new();
        let mut neg: Vec<(usize, i32)> = Vec::new();
        for (&k, &deg) in &rem_bal {
            if deg != 0
                && in_wall(k)
                && let Ok(idx) = wall_nodes.binary_search(&k)
            {
                if deg > 0 {
                    pos.push((idx, deg));
                } else {
                    neg.push((idx, -deg));
                }
            }
        }
        if pos.is_empty() || neg.is_empty() {
            continue;
        }
        let mut raw_wall: BTreeMap<(usize, usize), i64> = BTreeMap::new();
        for &(ka, kb, is_true_bit) in all_coarse_open {
            if in_wall(ka)
                && in_wall(kb)
                && let (Ok(ia), Ok(ib)) = (wall_nodes.binary_search(&ka), wall_nodes.binary_search(&kb))
                && ia != ib
            {
                let (u, v) = if ia < ib { (ia, ib) } else { (ib, ia) };
                let w = edge_len(wall_nodes[u], wall_nodes[v]) * 2 + i64::from(is_true_bit != 0);
                raw_wall.entry((u, v)).and_modify(|e| *e = (*e).min(w)).or_insert(w);
            }
        }
        if raw_wall.is_empty() {
            continue;
        }
        let mut w_adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); wn];
        for (&(u, v), &w) in &raw_wall {
            w_adj[u].push((v, w));
            w_adj[v].push((u, w));
        }
        let mut dijkstra_cache: BTreeMap<usize, (Vec<i64>, Vec<usize>)> = BTreeMap::new();
        let run_dijkstra = |lo: usize| -> (Vec<i64>, Vec<usize>) {
            let mut dist = vec![i64::MAX; wn];
            let mut prev = vec![usize::MAX; wn];
            let mut heap = std::collections::BinaryHeap::new();
            dist[lo] = 0;
            heap.push(std::cmp::Reverse((0_i64, wall_nodes[lo], lo)));
            while let Some(std::cmp::Reverse((d, _, u))) = heap.pop() {
                if d > dist[u] {
                    continue;
                }
                for &(nx, w) in &w_adj[u] {
                    let nd = d.saturating_add(w);
                    let better = if nd < dist[nx] {
                        true
                    } else if nd == dist[nx] && prev[nx] != usize::MAX {
                        wall_nodes[u] < wall_nodes[prev[nx]]
                    } else {
                        false
                    };
                    if better {
                        dist[nx] = nd;
                        prev[nx] = u;
                        heap.push(std::cmp::Reverse((nd, wall_nodes[nx], nx)));
                    }
                }
            }
            (dist, prev)
        };
        type WallPairKey = (i64, [i64; 3], [i64; 3], usize, usize);
        let mut pairs: Vec<WallPairKey> = Vec::new();
        for (pi, &(u, _)) in pos.iter().enumerate() {
            for (ni, &(v, _)) in neg.iter().enumerate() {
                if u == v {
                    continue;
                }
                let (lo, hi) = if wall_nodes[u] <= wall_nodes[v] { (u, v) } else { (v, u) };
                let (dists, _) = dijkstra_cache.entry(lo).or_insert_with(|| run_dijkstra(lo));
                if dists[hi] < i64::MAX {
                    pairs.push((dists[hi], wall_nodes[lo], wall_nodes[hi], pi, ni));
                }
            }
        }
        pairs.sort_unstable();
        let mut path_buf: Vec<usize> = Vec::new();
        for (_, _, _, pi, ni) in pairs {
            let take = pos[pi].1.min(neg[ni].1);
            if take <= 0 {
                continue;
            }
            let u_pos = pos[pi].0;
            let v_neg = neg[ni].0;
            let (lo, hi) =
                if wall_nodes[u_pos] <= wall_nodes[v_neg] { (u_pos, v_neg) } else { (v_neg, u_pos) };
            let (_, prev) = &dijkstra_cache[&lo];
            if prev[hi] == usize::MAX {
                continue;
            }
            pos[pi].1 -= take;
            neg[ni].1 -= take;
            *rem_bal.entry(wall_nodes[u_pos]).or_insert(0) -= take;
            *rem_bal.entry(wall_nodes[v_neg]).or_insert(0) += take;
            path_buf.clear();
            let mut cur = hi;
            while cur != lo {
                path_buf.push(cur);
                cur = prev[cur];
            }
            path_buf.push(lo);
            path_buf.reverse();
            if v_neg == lo {
                for i in 0..(path_buf.len() - 1) {
                    let (a_k, b_k) = (wall_nodes[path_buf[i]], wall_nodes[path_buf[i + 1]]);
                    *net_edges.entry((a_k, b_k)).or_insert(0) += take;
                    true_edges.insert((a_k, b_k));
                }
            } else {
                for i in (1..path_buf.len()).rev() {
                    let (a_k, b_k) = (wall_nodes[path_buf[i]], wall_nodes[path_buf[i - 1]]);
                    *net_edges.entry((a_k, b_k)).or_insert(0) += take;
                    true_edges.insert((a_k, b_k));
                }
            }
        }
    }
    rem_bal.retain(|_, &mut d| d != 0);
    if rem_bal.is_empty() {
        return;
    }

    let stays_in_one_quadrant = |ka: [i64; 3], kb: [i64; 3]| -> u8 {
        u8::from(
            ka[b].div_euclid(seam.grid_step) == kb[b].div_euclid(seam.grid_step)
                && ka[c].div_euclid(seam.grid_step) == kb[c].div_euclid(seam.grid_step),
        )
    };
    let n = nodes.len();
    let mut uf: Vec<usize> = (0..n).collect();
    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    type KruskalP0Edge = (u8, [i64; 3], [i64; 3], usize, usize);
    type KruskalP1Edge = (i128, u8, [i64; 3], [i64; 3], usize, usize);
    let mut tree_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut p0_edges: Vec<KruskalP0Edge> = Vec::with_capacity(all_coarse_open.len());
    for &(ka, kb, _) in all_coarse_open {
        if let (Ok(ia), Ok(ib)) = (nodes.binary_search(&ka), nodes.binary_search(&kb))
            && ia != ib
        {
            let (u, v) = if nodes[ia] < nodes[ib] { (ia, ib) } else { (ib, ia) };
            p0_edges.push((stays_in_one_quadrant(nodes[u], nodes[v]), nodes[u], nodes[v], u, v));
        }
    }
    p0_edges.sort_unstable();
    p0_edges.dedup();
    let mut components = n;
    for (_, _, _, u, v) in p0_edges {
        let (ru, rv) = (find(&mut uf, u), find(&mut uf, v));
        if ru != rv {
            let (lo, hi) = if ru < rv { (ru, rv) } else { (rv, ru) };
            uf[hi] = lo;
            tree_adj[u].push(v);
            tree_adj[v].push(u);
            components -= 1;
        }
    }
    if components > 1 {
        let mut p1_edges: Vec<KruskalP1Edge> = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                if find(&mut uf, u) != find(&mut uf, v) {
                    p1_edges.push((
                        dist_sq(nodes[u], nodes[v]),
                        stays_in_one_quadrant(nodes[u], nodes[v]),
                        nodes[u],
                        nodes[v],
                        u,
                        v,
                    ));
                }
            }
        }
        p1_edges.sort_unstable();
        for (_, _, _, _, u, v) in p1_edges {
            let (ru, rv) = (find(&mut uf, u), find(&mut uf, v));
            if ru != rv {
                let (lo, hi) = if ru < rv { (ru, rv) } else { (rv, ru) };
                uf[hi] = lo;
                tree_adj[u].push(v);
                tree_adj[v].push(u);
                components -= 1;
                if components == 1 {
                    break;
                }
            }
        }
    }

    let mut parent_of: Vec<Option<usize>> = vec![None; n];
    let mut visited = vec![false; n];
    let mut queue = std::collections::VecDeque::with_capacity(n);
    visited[0] = true;
    queue.push_back(0);
    while let Some(u) = queue.pop_front() {
        for &w in &tree_adj[u] {
            if !visited[w] {
                visited[w] = true;
                parent_of[w] = Some(u);
                queue.push_back(w);
            }
        }
    }

    let add_step = |net: &mut BTreeMap<([i64; 3], [i64; 3]), i32>,
                    trues: &mut BTreeSet<([i64; 3], [i64; 3])>,
                    child: [i64; 3],
                    par: [i64; 3],
                    d: i32| {
        if d > 0 {
            *net.entry((par, child)).or_insert(0) += d;
            trues.insert((par, child));
        } else if d < 0 {
            *net.entry((child, par)).or_insert(0) += -d;
            trues.insert((child, par));
        }
    };

    for (&k, &deg) in &rem_bal {
        let mut idx = match nodes.binary_search(&k) {
            Ok(i) => i,
            Err(_) => {
                let mut best = (i128::MAX, [i64::MAX; 3], 0usize);
                for (i, &nk) in nodes.iter().enumerate() {
                    let key = (dist_sq(k, nk), nk, i);
                    if (key.0, key.1) < (best.0, best.1) {
                        best = key;
                    }
                }
                add_step(net_edges, true_edges, k, nodes[best.2], deg);
                best.2
            }
        };
        while let Some(p) = parent_of[idx] {
            add_step(net_edges, true_edges, nodes[idx], nodes[p], deg);
            idx = p;
        }
    }
}

/// The corner `c` of a dual cell: bit `a` is its offset along axis `a`.
const fn corner_offset(c: usize) -> [usize; 3] {
    [c & 1, (c >> 1) & 1, (c >> 2) & 1]
}

/// The two corners of the dual cell's edge `e = 4 a + (db + 2 dc)` (along axis `a`, at offset `db` along
/// `(a + 1) mod 3` and `dc` along `(a + 2) mod 3`).
const fn edge_corners(e: usize) -> (usize, usize) {
    let a = e / 4;
    let r = e % 4;
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let c0 = ((r & 1) << b) | ((r >> 1) << c);
    (c0, c0 | (1 << a))
}

/// The edge joining corners `c0` and `c1`.
const fn edge_between(c0: usize, c1: usize) -> usize {
    let mut e = 0;
    while e < 12 {
        let (a, b) = edge_corners(e);
        if (a == c0 && b == c1) || (a == c1 && b == c0) {
            return e;
        }
        e += 1;
    }
    panic!("the corners share no edge")
}

/// The four corners of face `f` (axis `f / 2`, side `f % 2`) in cyclic order.
const fn face_corners(f: usize) -> [usize; 4] {
    let (a, s) = (f / 2, f % 2);
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let base = s << a;
    [base, base | (1 << u), base | (1 << u) | (1 << v), base | (1 << v)]
}

/// For each of the 256 sign patterns of a dual cell's corners: for each edge the piece of surface
/// it belongs to (`NO_PIECE` where the edge does not cross), and how many pieces there are.
#[derive(Clone, Copy)]
struct Pieces {
    of_edge: [u8; 12],
    count: u8,
}

const NO_PIECE: u8 = 0xFF;

fn piece_table() -> &'static [Pieces; 256] {
    static TABLE: OnceLock<Box<[Pieces; 256]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out: Vec<Pieces> = Vec::with_capacity(256);
        for mask in 0..256usize {
            let inside = |c: usize| (mask >> c) & 1 == 1;
            let crosses = |e: usize| {
                let (a, b) = edge_corners(e);
                inside(a) != inside(b)
            };
            // Union-find over the 12 edges.
            let mut parent: [u8; 12] = std::array::from_fn(|i| i as u8);
            fn find(parent: &mut [u8; 12], mut i: u8) -> u8 {
                while parent[i as usize] != i {
                    parent[i as usize] = parent[parent[i as usize] as usize];
                    i = parent[i as usize];
                }
                i
            }
            let join = |parent: &mut [u8; 12], a: usize, b: usize| {
                let (ra, rb) = (find(parent, a as u8), find(parent, b as u8));
                if ra != rb {
                    parent[ra.max(rb) as usize] = ra.min(rb);
                }
            };
            for f in 0..6 {
                let corners = face_corners(f);
                let edges: [usize; 4] =
                    std::array::from_fn(|i| edge_between(corners[i], corners[(i + 1) % 4]));
                let crossing: Vec<usize> = (0..4).filter(|&i| crosses(edges[i])).collect();
                match crossing.len() {
                    2 => join(&mut parent, edges[crossing[0]], edges[crossing[1]]),
                    4 => {
                        // Ambiguous: separate the inside corners, so each is cut off alone (the two
                        // edges at an inside corner are one piece) and the air stays joined.
                        for i in 0..4 {
                            if inside(corners[i]) {
                                join(&mut parent, edges[(i + 3) % 4], edges[i]);
                            }
                        }
                    }
                    _ => {}
                }
            }
            let mut of_edge = [NO_PIECE; 12];
            let mut labels: Vec<u8> = Vec::new();
            #[allow(clippy::needless_range_loop)]
            for e in 0..12 {
                if !crosses(e) {
                    continue;
                }
                let root = find(&mut parent, e as u8);
                let label = match labels.iter().position(|&l| l == root) {
                    Some(p) => p,
                    None => {
                        labels.push(root);
                        labels.len() - 1
                    }
                };
                of_edge[e] = label as u8;
            }
            out.push(Pieces { of_edge, count: labels.len() as u8 });
        }
        out.into_boxed_slice().try_into().ok().expect("256 patterns")
    })
}

/// One crossing of the surface with a grid edge: its parameter `t ∈ [0, 1]` along the edge, unit
/// outward shading normal, and sharp plateau-to-air wall sign (`-1`, `0`, or `+1`).
#[derive(Clone, Copy)]
struct Crossing {
    t: f64,
    normal: [f64; 3],
    wall_dir: i8,
}

/// What one dual cell holds: where its first vertex is and its sign pattern.
#[derive(Clone, Copy)]
struct Record {
    first: u32,
    slot: u32,
    /// The dual cell's lowest sample, window units.
    w: [u8; 3],
    mask: u8,
}

/// Makes surface meshes, keeping its working memory between bricks (a worker holds one).
pub struct Mesher {
    fraction: Vec<f32>,
    inside: Vec<u8>,
    gradient_slot: Vec<u32>,
    gradients: Vec<[f64; 3]>,
    gradient_keys: Vec<u32>,
    edge_slot: Vec<u32>,
    crossings: Vec<Crossing>,
    edge_keys: Vec<u32>,
    /// Per row of the window along x (`y + 36 z`): 0 all air, 1 all matter, 2 both.
    row_state: Vec<u8>,
    records: Vec<Record>,
    record_of: Vec<u32>,
    /// Control arms of the tests: one vertex a dual cell (plain dual contouring, which pinches).
    pub(crate) single_vertex: bool,
    /// Control arm of the tests: do not clear the working memory between bricks.
    pub(crate) skip_reset: bool,
    /// Control arm and switch: place a crossing by the matter in its column (on), or by the fraction's linear
    /// crossing of 0.5 alone (off).
    pub(crate) exact_columns: bool,
    /// Control arm for `LT-6`: skip sliver removal (`area < 1e-4 cell²`) when `true`.
    pub keep_slivers: bool,
}

impl Default for Mesher {
    fn default() -> Self {
        Self::new()
    }
}

impl Mesher {
    /// A mesher with empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fraction: vec![0.0; WINDOW_CELLS],
            inside: vec![0; WINDOW_CELLS],
            gradient_slot: vec![NONE; WINDOW_CELLS],
            gradients: Vec::new(),
            gradient_keys: Vec::new(),
            edge_slot: vec![NONE; 3 * WINDOW_CELLS],
            crossings: Vec::new(),
            edge_keys: Vec::new(),
            row_state: vec![0; WINDOW * WINDOW],
            records: Vec::new(),
            record_of: vec![NONE; DUALS * DUALS * DUALS],
            single_vertex: false,
            skip_reset: false,
            exact_columns: true,
            keep_slivers: false,
        }
    }

    /// The pieces of the dual cell with sign pattern `mask`.
    fn pieces_of(&self, mask: usize) -> Pieces {
        let table = piece_table();
        if !self.single_vertex {
            return table[mask];
        }
        let mut of_edge = table[mask].of_edge;
        for p in &mut of_edge {
            if *p != NO_PIECE {
                *p = 0;
            }
        }
        Pieces { of_edge, count: 1 }
    }

    /// The surface of `hood`'s own brick; `colours` are the world materials' sRGB.
    ///
    /// # Panics
    /// When `hood` holds no brick at its centre (it cannot: see [`Neighbourhood::alone`]).
    pub fn mesh(&mut self, hood: &Neighbourhood<'_>, colours: &[[u8; 3]]) -> SurfaceMesh {
        let brick = hood.centre();
        self.fill_window(hood);
        let mut mesh = SurfaceMesh {
            level: brick.level,
            key: brick.key,
            vertices: Vec::new(),
            indices: Vec::new(),
            extra_vertices: Vec::new(),
            neg_caps: std::array::from_fn(|_| Vec::new()),
            coarse_stitches: std::array::from_fn(|_| Vec::new()),
            fine_face_edges: std::array::from_fn(|_| Vec::new()),
            finer_skirts: std::array::from_fn(|_| Vec::new()),
            face_open_edges: std::array::from_fn(|_| Vec::new()),
            face_open_true: std::array::from_fn(|_| Vec::new()),
            raw_staircase_halo: std::array::from_fn(|_| Vec::new()),
            staircase_halo_edges: std::array::from_fn(|_| Vec::new()),
            corner_skirt_of: BTreeMap::new(),
        };
        self.make_vertices(hood, colours, &mut mesh);
        self.make_quads(hood.empty_neg, &mut mesh);
        let mut halo_edges = self.record_halo_edges(hood.empty_neg);
        mesh.raw_staircase_halo = self.record_staircase_corner_edges();
        if !self.keep_slivers {
            Self::remove_slivers(&mut mesh, &mut halo_edges);
        }
        Self::finalise_face_open_edges(&halo_edges, &mut mesh);
        self.reset();
        mesh
    }

    /// Copies the brick and its neighbours' fractions into the window, air where a neighbour is absent.
    fn fill_window(&mut self, hood: &Neighbourhood<'_>) {
        self.fraction.fill(0.0);
        // For each axis the three bands of the window: (neighbour offset, window range, cell range).
        let band = |d: i32| -> (usize, usize, usize) {
            match d {
                -1 => (0, PAD, SIDE - PAD),
                0 => (PAD, SIDE, 0),
                _ => (PAD + SIDE, PAD, 0),
            }
        };
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(b) = hood.bricks[Neighbourhood::slot([dx, dy, dz])] else { continue };
                    let ((wx, nx, cx), (wy, ny, cy), (wz, nz, cz)) = (band(dx), band(dy), band(dz));
                    for z in 0..nz {
                        for y in 0..ny {
                            let src = super::index([cx, cy + y, cz + z]);
                            let dst = wx + WINDOW * (wy + y + WINDOW * (wz + z));
                            self.fraction[dst..dst + nx].copy_from_slice(&b.fraction[src..src + nx]);
                        }
                    }
                }
            }
        }
        // A fraction that is not a number (a brick read from damaged data) is air, never a NaN vertex.
        for f in &mut self.fraction {
            if !f.is_finite() {
                *f = 0.0;
            }
        }
        for (s, &f) in self.inside.iter_mut().zip(&self.fraction) {
            *s = u8::from(f >= DRAW_FRACTION);
        }
        if self.exact_columns {
            // Promote partial-thickness slab cliff cells (`wx, wy, wz ∈ 1..WINDOW - 1`) whose raw
            // product fraction `x_fill * z_fill` fell below `0.5` only because the transverse slab
            // thickness `f_in ∈ [0.5, 1)` scaled `x_fill >= 0.5` down (`f >= 0.5 * f_in`), verified by
            // an empty outside column across `perp ± 1`. Reads only immutable `self.fraction` within
            // `±1` offsets (`0..WINDOW`), so it never cascades and is bit-identical across brick faces.
            let iso = f64::from(DRAW_FRACTION);
            const EDGE: f64 = 1e-3;
            let stride = [1usize, WINDOW, WINDOW * WINDOW];
            let mut promote = Vec::new();
            for wz in 1..WINDOW - 1 {
                for wy in 1..WINDOW - 1 {
                    let row_base = WINDOW * (wy + WINDOW * wz);
                    for wx in 1..WINDOW - 1 {
                        let idx = row_base + wx;
                        if self.inside[idx] != 0 {
                            continue;
                        }
                        let f = f64::from(self.fraction[idx]);
                        if f <= EDGE {
                            continue;
                        }
                        let mut hit = false;
                        'axes: for axis in 0..3 {
                            let st = stride[axis];
                            let (b_ax, c_ax) = ((axis + 1) % 3, (axis + 2) % 3);
                            let (bst, cst) = (stride[b_ax], stride[c_ax]);
                            for (in_idx, out_idx) in [(idx - st, idx + st), (idx + st, idx - st)] {
                                let f_in = f64::from(self.fraction[in_idx]);
                                let f_out = f64::from(self.fraction[out_idx]);
                                if !(iso..1.0 - EDGE).contains(&f_in) || f_out > EDGE || f < iso * f_in {
                                    continue;
                                }
                                // All 4 perpendicular neighbours of `out_idx` must be empty air (`2D` cliff
                                // plane), and `in_idx` must itself face air on at least one perpendicular side.
                                let out_plane_empty = f64::from(self.fraction[out_idx - bst]) <= EDGE
                                    && f64::from(self.fraction[out_idx + bst]) <= EDGE
                                    && f64::from(self.fraction[out_idx - cst]) <= EDGE
                                    && f64::from(self.fraction[out_idx + cst]) <= EDGE;
                                let in_slab_surface = f64::from(self.fraction[in_idx - bst]) <= EDGE
                                    || f64::from(self.fraction[in_idx + bst]) <= EDGE
                                    || f64::from(self.fraction[in_idx - cst]) <= EDGE
                                    || f64::from(self.fraction[in_idx + cst]) <= EDGE;
                                if out_plane_empty && in_slab_surface {
                                    hit = true;
                                    break 'axes;
                                }
                            }
                        }
                        if !hit {
                            // 2D horizontal cliff corner (`x_fill >= 0.5` and `y_fill >= 0.5` meeting at
                            // an outer vertical corner): `f = x_fill * y_fill * z_fill` can drop to
                            // `[0.125, 0.5)` even when both adjacent cliff edges are `>= 50 %` inside.
                            // Reads only immutable `±1` window offsets, so 0 cascading and face-invariant.
                            let (stx, sty, stz) = (stride[0] as isize, stride[1] as isize, stride[2]);
                            let col_empty = |c: usize| -> bool {
                                f64::from(self.fraction[c]) <= EDGE
                                    && f64::from(self.fraction[c - stz]) <= EDGE
                                    && f64::from(self.fraction[c + stz]) <= EDGE
                            };
                            'corners: for sx in [-1_isize, 1] {
                                for sy in [-1_isize, 1] {
                                    let base = idx as isize;
                                    let in_x = (base - sx * stx) as usize;
                                    let out_x = (base + sx * stx) as usize;
                                    let in_y = (base - sy * sty) as usize;
                                    let out_y = (base + sy * sty) as usize;
                                    let in_xy = (base - sx * stx - sy * sty) as usize;
                                    let out_xy = (base + sx * stx + sy * sty) as usize;
                                    if !col_empty(out_x) || !col_empty(out_y) || !col_empty(out_xy) {
                                        continue;
                                    }
                                    let f_xy = f64::from(self.fraction[in_xy]);
                                    let f_x = f64::from(self.fraction[in_x]);
                                    let f_y = f64::from(self.fraction[in_y]);
                                    if f_xy >= iso
                                        && f_x >= iso * f_xy
                                        && f_y >= iso * f_xy
                                        && f >= iso * f_x
                                        && f >= iso * f_y
                                    {
                                        hit = true;
                                        break 'corners;
                                    }
                                }
                            }
                        }
                        if hit {
                            promote.push(idx);
                        }
                    }
                }
            }
            for idx in promote {
                self.inside[idx] = 1;
            }
        }
        for (r, state) in self.row_state.iter_mut().enumerate() {
            let row = &self.inside[r * WINDOW..(r + 1) * WINDOW];
            let n: usize = row.iter().map(|&v| usize::from(v)).sum();
            *state = if n == 0 {
                0
            } else if n == WINDOW {
                1
            } else {
                2
            };
        }
    }

    /// Clears what a mesh's making set, for the next brick.
    fn reset(&mut self) {
        if self.skip_reset {
            return;
        }
        // Only the entries a mesh touched are cleared.
        for &i in &self.gradient_keys {
            self.gradient_slot[i as usize] = NONE;
        }
        for &i in &self.edge_keys {
            self.edge_slot[i as usize] = NONE;
        }
        for r in &self.records {
            self.record_of[r.slot as usize] = NONE;
        }
        self.gradient_keys.clear();
        self.edge_keys.clear();
        self.gradients.clear();
        self.crossings.clear();
        self.records.clear();
    }

    /// The Sobel gradient of the fraction at window sample `q` (1-2-1 weights across), cached.
    fn gradient(&mut self, q: [usize; 3]) -> [f64; 3] {
        let i = q[0] + WINDOW * (q[1] + WINDOW * q[2]);
        if self.gradient_slot[i] != NONE {
            return self.gradients[self.gradient_slot[i] as usize];
        }
        let g = {
            // The 27 fractions of the cell's neighbourhood, one slice a row along x.
            let mut v = [[[0.0f64; 3]; 3]; 3];
            for (b, plane) in v.iter_mut().enumerate() {
                for (c, row) in plane.iter_mut().enumerate() {
                    let at = (q[0] - 1) + WINDOW * ((q[1] + b - 1) + WINDOW * (q[2] + c - 1));
                    let s = &self.fraction[at..at + 3];
                    *row = [f64::from(s[0]), f64::from(s[1]), f64::from(s[2])];
                }
            }
            const W: [f64; 3] = [1.0, 2.0, 1.0];
            let mut g = [0.0f64; 3];
            for (j, wj) in W.iter().enumerate() {
                for (k, wk) in W.iter().enumerate() {
                    let w = wj * wk;
                    g[0] += w * (v[j][k][2] - v[j][k][0]);
                    g[1] += w * (v[2][k][j] - v[0][k][j]);
                    g[2] += w * (v[k][2][j] - v[k][0][j]);
                }
            }
            g
        };
        self.gradient_slot[i] = self.gradients.len() as u32;
        self.gradient_keys.push(i as u32);
        self.gradients.push(g);
        g
    }

    /// The crossing on the grid edge from window sample `q` along `axis` (the inside changes between
    /// its ends), made once.
    fn crossing(&mut self, q: [usize; 3], axis: usize) -> Crossing {
        let i = q[0] + WINDOW * (q[1] + WINDOW * q[2]) + axis * WINDOW_CELLS;
        if self.edge_slot[i] != NONE {
            return self.crossings[self.edge_slot[i] as usize];
        }
        let mut q1 = q;
        q1[axis] += 1;
        let idx0 = q[0] + WINDOW * (q[1] + WINDOW * q[2]);
        let idx1 = q1[0] + WINDOW * (q1[1] + WINDOW * q1[2]);
        let (in0, in1) = (self.inside[idx0] != 0, self.inside[idx1] != 0);
        let at = |s: &Self, p: [usize; 3]| f64::from(s.fraction[p[0] + WINDOW * (p[1] + WINDOW * p[2])]);
        let (f0, f1) = (at(self, q), at(self, q1));
        let iso = f64::from(DRAW_FRACTION);
        const CROSSING_EPS: f64 = 3.0e-3;
        let clamp_t = |v: f64| v.clamp(CROSSING_EPS, 1.0 - CROSSING_EPS);
        let mut t = clamp_t((iso - f0) / (f1 - f0));
        // Where the column through this edge runs from matter to air (or back) over four cells, the
        // matter in it says where the surface is (exact for a plane at any tilt: a cell's fraction is
        // its footprint's mean height); otherwise the linear crossing of the fraction (off by up to
        // 0.086 cell for a plane) stands.
        let mut wall_dir = 0i8;
        if self.exact_columns {
            let step = |k: i32| {
                let mut r = q;
                r[axis] = (q[axis] as i32 + k) as usize;
                f64::from(self.fraction[r[0] + WINDOW * (r[1] + WINDOW * r[2])])
            };
            let (a, b) = (step(-1), step(2));
            const EDGE: f64 = 1e-3;
            let is_cliff_out = |s: &Self, in_k: i32, out_k: i32| -> bool {
                let in_c = q[axis] as i32 + in_k;
                let out_c = q[axis] as i32 + out_k;
                if !(0..WINDOW as i32).contains(&in_c) || !(0..WINDOW as i32).contains(&out_c) {
                    return false;
                }
                let (b_ax, c_ax) = ((axis + 1) % 3, (axis + 2) % 3);
                if !(1..WINDOW - 1).contains(&q[b_ax]) || !(1..WINDOW - 1).contains(&q[c_ax]) {
                    return false;
                }
                let (mut r_in, mut r_out) = (q, q);
                r_in[axis] = in_c as usize;
                r_out[axis] = out_c as usize;
                if at(s, r_out) > EDGE {
                    return false;
                }
                for p_ax in [b_ax, c_ax] {
                    let (mut r_lo, mut r_hi) = (r_out, r_out);
                    r_lo[p_ax] -= 1;
                    r_hi[p_ax] += 1;
                    if at(s, r_lo) > EDGE || at(s, r_hi) > EDGE {
                        return false;
                    }
                }
                let back_c = in_c - (out_k - in_k).signum();
                [b_ax, c_ax].into_iter().any(|p_ax| {
                    [-1_i32, 1].into_iter().any(|dp| {
                        let mut p_in = r_in;
                        p_in[p_ax] = (p_in[p_ax] as i32 + dp) as usize;
                        if at(s, p_in) > EDGE {
                            return false;
                        }
                        if (0..WINDOW as i32).contains(&back_c) {
                            let mut p_back = p_in;
                            p_back[axis] = back_c as usize;
                            at(s, p_back) <= EDGE
                        } else {
                            true
                        }
                    })
                })
            };
            let promoted_slab_frac = |s: &Self, cell_q: [usize; 3], other_z: Option<usize>| -> Option<f64> {
                let f_cell = at(s, cell_q);
                let z_cap_empty = |s: &Self, mut c: [usize; 3]| -> bool {
                    other_z.is_none_or(|oz| {
                        c[2] = oz;
                        at(s, c) <= EDGE
                    })
                };
                let mut best = None::<f64>;
                for h_axis in 0..3 {
                    if h_axis == axis || !(1..WINDOW - 1).contains(&cell_q[h_axis]) {
                        continue;
                    }
                    let (mut q_lo, mut q_hi) = (cell_q, cell_q);
                    q_lo[h_axis] -= 1;
                    q_hi[h_axis] += 1;
                    let (flo, fhi) = (at(s, q_lo), at(s, q_hi));
                    if flo <= EDGE
                        && fhi >= iso
                        && fhi > f_cell + EDGE
                        && z_cap_empty(s, q_lo)
                        && z_cap_empty(s, q_hi)
                    {
                        best = Some(best.map_or(fhi, |cur| cur.max(fhi)));
                    } else if fhi <= EDGE
                        && flo >= iso
                        && flo > f_cell + EDGE
                        && z_cap_empty(s, q_hi)
                        && z_cap_empty(s, q_lo)
                    {
                        best = Some(best.map_or(flo, |cur| cur.max(flo)));
                    }
                }
                if best.is_none()
                    && axis == 2
                    && (1..WINDOW - 1).contains(&cell_q[0])
                    && (1..WINDOW - 1).contains(&cell_q[1])
                {
                    for sx in [-1_isize, 1] {
                        for sy in [-1_isize, 1] {
                            let ox = [(cell_q[0] as isize + sx) as usize, cell_q[1], cell_q[2]];
                            let oy = [cell_q[0], (cell_q[1] as isize + sy) as usize, cell_q[2]];
                            let in_xy = [
                                (cell_q[0] as isize - sx) as usize,
                                (cell_q[1] as isize - sy) as usize,
                                cell_q[2],
                            ];
                            let f_xy = at(s, in_xy);
                            if at(s, ox) <= EDGE
                                && at(s, oy) <= EDGE
                                && f_xy >= iso
                                && f_xy > f_cell + EDGE
                                && z_cap_empty(s, ox)
                                && z_cap_empty(s, oy)
                                && z_cap_empty(s, in_xy)
                            {
                                best = Some(best.map_or(f_xy, |cur| cur.max(f_xy)));
                            }
                        }
                    }
                }
                best
            };
            let sum = a + f0 + f1 + b;
            if in0 && f0 >= iso && a >= 1.0 - EDGE && b <= EDGE {
                // Matter below: its surface is `sum` above the start of cell `q − 1`; `t` from `q`'s centre.
                t = clamp_t(sum - 1.5);
                if axis != 2
                    && (((a - f0).abs() <= 0.05 && is_cliff_out(self, 0, 2))
                        || (f1 <= EDGE && is_cliff_out(self, -1, 1)))
                {
                    wall_dir = 2;
                }
            } else if in1 && f1 >= iso && a <= EDGE && b >= 1.0 - EDGE {
                // Matter above: the surface is `sum` below the end of cell `q + 2`.
                t = clamp_t(2.5 - sum);
                if axis != 2
                    && (((b - f1).abs() <= 0.05 && is_cliff_out(self, 1, -1))
                        || (f0 <= EDGE && is_cliff_out(self, 2, 0)))
                {
                    wall_dir = -2;
                }
            } else if in0
                && f0 >= iso
                && f0 < 1.0 - EDGE
                && (iso..1.0 - EDGE).contains(&a)
                && b <= EDGE
                && is_cliff_out(self, 0, 2)
            {
                // Partial-thickness slab (`a, f0 ∈ [0.5, 1)`) ending at a cliff wall (`q + 2` empty
                // across the perpendicular 2D plane): conservation of matter across `(q, q1)` normalised
                // by slab thickness `a` places the wall whether `q` or `q1` holds the cut face.
                t = if (a - f0).abs() <= 0.25 * a || f1 <= EDGE {
                    clamp_t((f0 + f1 + b) / a - 0.5)
                } else {
                    clamp_t(0.5 + (f1 + b) / f0)
                };
                wall_dir = 2;
            } else if in1
                && f1 >= iso
                && f1 < 1.0 - EDGE
                && (iso..1.0 - EDGE).contains(&b)
                && a <= EDGE
                && is_cliff_out(self, 1, -1)
            {
                t = if (b - f1).abs() <= 0.25 * b || f0 <= EDGE {
                    clamp_t(1.5 - (a + f0 + f1) / b)
                } else {
                    clamp_t(0.5 - (a + f0) / f1)
                };
                wall_dir = -2;
            } else if in0
                && f0 >= iso
                && f0 < 1.0 - EDGE
                && f1 > EDGE
                && b <= EDGE
                && is_cliff_out(self, 0, 2)
            {
                // Step-down from a thick structure (`a >= 1`) onto a 1-cell partial terrace `q` (`f1 > 0`).
                t = clamp_t(0.5 + (f1 + b) / f0);
                wall_dir = 2;
            } else if in1
                && f1 >= iso
                && f1 < 1.0 - EDGE
                && f0 > EDGE
                && a <= EDGE
                && is_cliff_out(self, 1, -1)
            {
                t = clamp_t(0.5 - (a + f0) / f1);
                wall_dir = -2;
            } else if in0
                && f0 < iso
                && (0.25 * iso..1.0 - EDGE).contains(&a)
                && f0 >= 0.95 * iso * a
                && f1 <= EDGE
                && is_cliff_out(self, -1, 1)
            {
                // Promoted partial-thickness cliff or 2D corner cell `q` (`f0 >= 0.5 * a`, `q1` outside).
                t = clamp_t((f0 + f1) / a - 0.5);
                wall_dir = 2;
            } else if in1
                && f1 < iso
                && (0.25 * iso..1.0 - EDGE).contains(&b)
                && f1 >= 0.95 * iso * b
                && f0 <= EDGE
                && is_cliff_out(self, 2, 0)
            {
                // Promoted partial-thickness cliff or 2D corner cell `q1` (`f1 >= 0.5 * b`, `q` outside).
                t = clamp_t(1.5 - (f0 + f1) / b);
                wall_dir = -2;
            } else if in0
                && (f0 < iso || (axis == 2 && f0 < 1.0 - EDGE && a <= EDGE && f1 <= EDGE))
                && let Some(f_slab) = promoted_slab_frac(self, q, (f0 >= iso).then_some(q1[2]))
            {
                t = clamp_t((iso - f_slab) / (f1 - f_slab));
            } else if in1
                && (f1 < iso || (axis == 2 && f1 < 1.0 - EDGE && b <= EDGE && f0 <= EDGE))
                && let Some(f_slab) = promoted_slab_frac(self, q1, (f1 >= iso).then_some(q[2]))
            {
                t = clamp_t((iso - f0) / (f_slab - f0));
            }
        }
        let (g0, g1) = (self.gradient(q), self.gradient(q1));
        let g = [0, 1, 2].map(|a| g0[a] + t * (g1[a] - g0[a]));
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        let normal = if l > 1e-9 {
            // Matter has the higher fraction, so the outward normal is the negative gradient.
            g.map(|c| -c / l)
        } else {
            // A flat neighbourhood (a one-cell sheet): across the edge, from the inside end.
            let mut n = [0.0; 3];
            n[axis] = if in0 { 1.0 } else { -1.0 };
            n
        };
        let c = Crossing { t, normal, wall_dir };
        self.edge_slot[i] = self.crossings.len() as u32;
        self.edge_keys.push(i as u32);
        self.crossings.push(c);
        c
    }

    /// Makes a vertex for every piece of surface of every dual cell.
    fn make_vertices(&mut self, hood: &Neighbourhood<'_>, colours: &[[u8; 3]], mesh: &mut SurfaceMesh) {
        // Dual cell lowest corners run window 1..=33 (cell units −1..=31). A row of cells whose four
        // rows of samples are all air or all matter holds no surface: skipped without a look.
        for wz in 1..=SIDE + 1 {
            for wy in 1..=SIDE + 1 {
                let rows = [
                    wy + WINDOW * wz,
                    wy + 1 + WINDOW * wz,
                    wy + WINDOW * (wz + 1),
                    wy + 1 + WINDOW * (wz + 1),
                ];
                let states = rows.map(|r| self.row_state[r]);
                if states[0] != 2 && states.iter().all(|&v| v == states[0]) {
                    continue;
                }
                for wx in 1..=SIDE + 1 {
                    let mut mask = 0usize;
                    for (k, &r) in rows.iter().enumerate() {
                        let base = r * WINDOW + wx;
                        mask |= usize::from(self.inside[base]) << (2 * k);
                        mask |= usize::from(self.inside[base + 1]) << (2 * k + 1);
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let pieces = self.pieces_of(mask);
                    let first = mesh.vertices.len() as u32;
                    for piece in 0..pieces.count {
                        let vertex = self.vertex(hood, [wx, wy, wz], mask, piece, &pieces, colours);
                        mesh.vertices.push(SurfaceVertex {
                            flags: vertex.flags | if pieces.count > 1 { FLAG_SPLIT } else { 0 },
                            ..vertex
                        });
                    }
                    let slot = (wx - 1) + DUALS * ((wy - 1) + DUALS * (wz - 1));
                    self.record_of[slot] = self.records.len() as u32;
                    self.records.push(Record {
                        first,
                        slot: slot as u32,
                        w: [wx as u8, wy as u8, wz as u8],
                        mask: mask as u8,
                    });
                }
            }
        }
    }

    /// The vertex of piece `piece` of the dual cell whose lowest sample is window `w`.
    /// Solved in dual-cell-local `[0.5, 1.5]³` coordinates so boundary dual cells (`cell == 31` vs
    /// neighbour `cell == −1`) produce bit-for-bit identical `f64` local coordinates.
    fn vertex(
        &mut self,
        hood: &Neighbourhood<'_>,
        w: [usize; 3],
        mask: usize,
        piece: u8,
        pieces: &Pieces,
        colours: &[[u8; 3]],
    ) -> SurfaceVertex {
        let mut points = [([0.0f64; 3], [0.0f64; 3]); 12];
        let mut edge_axes = [0usize; 12];
        let mut edge_walls = [0i8; 12];
        let mut axes_mask = 0u8;
        let mut wall_mask = 0u8;
        let mut count = 0;
        let mut partial_wall = false;
        #[allow(clippy::needless_range_loop)]
        for e in 0..12 {
            if pieces.of_edge[e] != piece {
                continue;
            }
            let (c0, _) = edge_corners(e);
            let o = corner_offset(c0);
            let axis = e / 4;
            let c = self.crossing([w[0] + o[0], w[1] + o[1], w[2] + o[2]], axis);
            let mut local = [0, 1, 2].map(|a| 0.5 + o[a] as f64);
            local[axis] += c.t;
            points[count] = (local, c.normal);
            edge_axes[count] = axis;
            edge_walls[count] = c.wall_dir.signum();
            axes_mask |= 1u8 << axis;
            if c.wall_dir != 0 {
                wall_mask |= 1u8 << axis;
                if c.wall_dir.abs() == 2 {
                    partial_wall = true;
                }
            }
            count += 1;
        }
        let points = &points[..count];
        let n = count as f64;
        let mut mass_point = [0.0f64; 3];
        let mut normal_sum = [0.0f64; 3];
        for (p_pos, p_norm) in points {
            for a in 0..3 {
                mass_point[a] += p_pos[a] / n;
                normal_sum[a] += p_norm[a];
            }
        }
        let l =
            (normal_sum[0] * normal_sum[0] + normal_sum[1] * normal_sum[1] + normal_sum[2] * normal_sum[2])
                .sqrt();
        let mean = if l > 1e-12 { normal_sum.map(|c| c / l) } else { [0.0, 0.0, 1.0] };
        let mut local_pos = mass_point;
        let mut flags = 0;
        let inside_cell = |x: [f64; 3]| (0..3).all(|a| (0.5..=1.5).contains(&x[a]));
        let mut min_pair_dot = 1.0f64;
        for i in 0..count {
            for j in (i + 1)..count {
                let (_, ni) = points[i];
                let (_, nj) = points[j];
                min_pair_dot = min_pair_dot.min(ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2]);
            }
        }
        // Partial-slab cliff crossings (`partial_wall`, `|wall_dir| == 2`) cannot occur on any single
        // tilted half-space plane; full-column cliffs (`|wall_dir| == 1`) additionally require
        // `min_pair_dot < 0.92` (`> 23°` normal disagreement) so steep smooth planes stay untouched.
        if wall_mask != 0 && (partial_wall || min_pair_dot < 0.92) {
            if axes_mask.count_ones() >= 2 {
                // Sharp multi-axis slab/box edge or corner: solve the QEF with uncontaminated wall planes
                // so 3×3×3 Sobel corner blur cannot bevel 90° slab rims inward by half a cell.
                let mut qef_points = [([0.0f64; 3], [0.0f64; 3]); 12];
                for idx in 0..count {
                    let (pos, mut pn) = points[idx];
                    let w_dir = edge_walls[idx];
                    if w_dir != 0 {
                        pn = [0.0; 3];
                        pn[edge_axes[idx]] = f64::from(w_dir);
                    } else {
                        for (a, pn_a) in pn.iter_mut().enumerate() {
                            if ((wall_mask >> a) & 1 != 0) || ((axes_mask >> a) & 1 == 0) {
                                *pn_a = 0.0;
                            }
                        }
                        let plen = (pn[0] * pn[0] + pn[1] * pn[1] + pn[2] * pn[2]).sqrt();
                        if plen > 1e-9 {
                            pn = pn.map(|v| v / plen);
                        } else {
                            pn = points[idx].1;
                        }
                    }
                    qef_points[idx] = (pos, pn);
                }
                let x = minimise(&qef_points[..count], mass_point);
                const FEATURE_INSET: f64 = 2.0e-2;
                local_pos = [0, 1, 2].map(|a| {
                    if (0.45..=1.55).contains(&x[a]) {
                        x[a].clamp(0.5 + FEATURE_INSET, 1.5 - FEATURE_INSET)
                    } else {
                        mass_point[a].clamp(0.5 + FEATURE_INSET, 1.5 - FEATURE_INSET)
                    }
                });
                flags |= FLAG_FEATURE;
            }
            // When `axes_mask.count_ones() == 1`, all crossings lie on a single flat cliff wall, so
            // `mass_point` sits on the wall plane without top/bottom Sobel tilt forming an outward beak.
        } else {
            // A feature: the crossings' normals disagree by more than `FEATURE_COS`.
            let feature = points
                .iter()
                .any(|(_, pn)| pn[0] * mean[0] + pn[1] * mean[1] + pn[2] * mean[2] < FEATURE_COS);
            if feature {
                let x = minimise(points, mass_point);
                // A solution outside the dual cell means the planes disagree too much to name one point (a
                // thin, strongly curved piece): keep the mass point, which is always inside. Inset accepted
                // feature points by `2e-2` cell from the dual cell walls so adjacent dual cells across a
                // grid-aligned sharp edge never collapse onto a zero-area duplicate boundary triangle.
                if inside_cell(x) {
                    const FEATURE_INSET: f64 = 2.0e-2;
                    local_pos = x.map(|c| c.clamp(0.5 + FEATURE_INSET, 1.5 - FEATURE_INSET));
                    flags |= FLAG_FEATURE;
                }
            }
        }
        // The volume-majority material of the inside corners (ties: mass, then lower index).
        let mut tally = [(0u8, 0.0f32, 0.0f32); 8];
        let mut kinds = 0;
        for c in 0..8 {
            if (mask >> c) & 1 == 0 {
                continue;
            }
            let o = corner_offset(c);
            let r = [0, 1, 2].map(|k| (w[k] + o[k]) as i64 - PAD as i64);
            let (brick, cell) = if r.iter().all(|&v| (0..SIDE as i64).contains(&v)) {
                (hood.centre(), super::index(r.map(|v| v as usize)))
            } else {
                let d = r.map(|v| v.div_euclid(SIDE as i64) as i32);
                let cell = super::index(r.map(|v| v.rem_euclid(SIDE as i64) as usize));
                let Some(brick) = hood.bricks[Neighbourhood::slot(d)] else { continue };
                (brick, cell)
            };
            let (m, score, vol) = (brick.material[cell], brick.mass[cell].abs() as f32, brick.fraction[cell]);
            match tally[..kinds].iter_mut().find(|t| t.0 == m) {
                Some(t) => {
                    t.1 += score;
                    t.2 += vol;
                }
                None => {
                    tally[kinds] = (m, score, vol);
                    kinds += 1;
                }
            }
        }
        let best = tally[..kinds]
            .iter()
            .fold(None::<&(u8, f32, f32)>, |b, t| match b {
                Some(x) if (x.2, x.1) > (t.2, t.1) || ((x.2, x.1) == (t.2, t.1) && x.0 <= t.0) => Some(x),
                _ => Some(t),
            })
            .map_or(0, |t| t.0);
        let mut sum_8 = 0.0f32;
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    sum_8 += self.fraction[(w[0] + dx) + WINDOW * ((w[1] + dy) + WINDOW * (w[2] + dz))];
                }
            }
        }
        let ao = ((sum_8 - 4.0).clamp(0.0, 3.0) * 85.0).round() as u8;
        let colour = colours.get(usize::from(best)).copied().unwrap_or([128; 3]);
        let normal = encode_normal(mean);
        let cell = [0, 1, 2].map(|a| (w[a] as i64 - PAD as i64) as i8);
        let local_offset = local_pos.map(|lp| (lp - 1.0) as f32);
        let position = [0, 1, 2].map(|a| (f64::from(cell[a]) + local_pos[a]) as f32);
        let parent_hi_position = [0, 1, 2].map(|a| {
            if cell[a] == (SIDE - 1) as i8 {
                local_offset[a]
            } else {
                (f64::from(cell[a] as i32 - SIDE as i32) + local_pos[a]) as f32
            }
        });
        SurfaceVertex {
            position,
            normal,
            colour,
            cell,
            flags,
            parent_position: position,
            parent_normal: normal,
            parent_colour: colour,
            ao,
            parent_ao: ao,
            material: best,
            morph_end_cells: 0.0,
            local_offset,
            parent_hi_position,
        }
    }

    /// The quads over every grid edge the brick owns (it starts at one of the brick's own samples) where the
    /// inside changes, plus `-axis` outer crossing quads (`w[axis] == PAD - 1`) into [`SurfaceMesh::neg_caps`]
    /// when `empty_neg[axis]` marks that negative neighbour verified empty in the world.
    fn make_quads(&mut self, empty_neg: [bool; 3], mesh: &mut SurfaceMesh) {
        let own = PAD..PAD + SIDE;
        for ri in 0..self.records.len() {
            let r = self.records[ri];
            let w = r.w.map(usize::from);
            let here = r.mask & 1;
            for axis in 0..3 {
                if (r.mask >> (1 << axis)) & 1 == here {
                    continue;
                }
                let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
                let is_own = w.iter().all(|v| own.contains(v));
                let is_neg_cap =
                    empty_neg[axis] && w[axis] == PAD - 1 && own.contains(&w[b]) && own.contains(&w[c]);
                if !is_own && !is_neg_cap {
                    continue;
                }
                let mut ids = [0u32; 4];
                for (k, (db, dc)) in [(0usize, 0usize), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                    let mut v = w;
                    v[b] -= db;
                    v[c] -= dc;
                    let slot = (v[0] - 1) + DUALS * ((v[1] - 1) + DUALS * (v[2] - 1));
                    let n = self.records[self.record_of[slot] as usize];
                    let piece = self.pieces_of(usize::from(n.mask)).of_edge[4 * axis + db + 2 * dc];
                    debug_assert_ne!(piece, NO_PIECE, "a crossing edge belongs to a piece");
                    ids[k] = n.first + u32::from(piece);
                }
                // Counter-clockwise about +axis; reversed when the inside is on the high side.
                if here == 0 {
                    ids.reverse();
                }
                let d = |i: usize, j: usize| {
                    let (p, q) =
                        (mesh.vertices[ids[i] as usize].position, mesh.vertices[ids[j] as usize].position);
                    (0..3).map(|a| (p[a] - q[a]) * (p[a] - q[a])).sum::<f32>()
                };
                let tris = if d(0, 2) <= d(1, 3) {
                    [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]]
                } else {
                    [[ids[1], ids[2], ids[3]], [ids[1], ids[3], ids[0]]]
                };
                let target = if is_own { &mut mesh.indices } else { &mut mesh.neg_caps[axis] };
                for t in tris {
                    if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                        target.extend_from_slice(&t);
                    }
                }
            }
        }
    }

    /// Collapses interior shortest edges of sliver triangles (`area < SLIVER_AREA_CELL2 = 1e-4 cell²`)
    /// without moving brick-boundary vertices (`LT-6`).
    fn remove_slivers(mesh: &mut SurfaceMesh, halo_edges: &mut [Vec<(u32, u32)>; 6]) {
        let has_sliver = |tris: &[u32], verts: &[SurfaceVertex]| -> bool {
            tris.as_chunks::<3>().0.iter().any(|t| {
                triangle_area(
                    verts[t[0] as usize].position,
                    verts[t[1] as usize].position,
                    verts[t[2] as usize].position,
                ) < SLIVER_AREA_CELL2
            })
        };
        if !has_sliver(&mesh.indices, &mesh.vertices)
            && !mesh.neg_caps.iter().any(|c| has_sliver(c, &mesh.vertices))
        {
            return;
        }
        let n = mesh.vertices.len();
        let mut remap: Vec<u32> = (0..n as u32).collect();
        fn find(remap: &mut [u32], mut i: u32) -> u32 {
            while remap[i as usize] != i {
                let p = remap[i as usize];
                remap[i as usize] = remap[p as usize];
                i = p;
            }
            i
        }
        let sq_dist =
            |a: [f32; 3], b: [f32; 3]| -> f64 { (0..3).map(|k| f64::from(a[k] - b[k]).powi(2)).sum::<f64>() };
        for _ in 0..8 {
            let mut changed = false;
            for pass in 0..4 {
                let tris = if pass == 0 { &mesh.indices } else { &mesh.neg_caps[pass - 1] };
                for raw in tris.as_chunks::<3>().0 {
                    let t = [find(&mut remap, raw[0]), find(&mut remap, raw[1]), find(&mut remap, raw[2])];
                    if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                        continue;
                    }
                    let (p0, p1, p2) = (
                        mesh.vertices[t[0] as usize].position,
                        mesh.vertices[t[1] as usize].position,
                        mesh.vertices[t[2] as usize].position,
                    );
                    if triangle_area(p0, p1, p2) >= SLIVER_AREA_CELL2 {
                        continue;
                    }
                    let candidates = [
                        (sq_dist(p0, p1), t[0], t[1]),
                        (sq_dist(p1, p2), t[1], t[2]),
                        (sq_dist(p2, p0), t[2], t[0]),
                    ];
                    // Collect directed collapses `(src -> dst)`:
                    //   tier 0: `src` is strictly interior (`f_src == 0`), preferring corner/edge
                    //           `dst` with more boundary face bits when distances are both tiny;
                    //   tier 1: coincident boundary vertices (`d <= 4e-10`, so every incident
                    //           triangle in every neighbour brick has `area < 3.5e-5 < 1e-4`),
                    //           where `f_src ⊆ f_dst` and `f_src == f_dst` ties break on
                    //           brick-invariant transverse cell coordinates.
                    let face_key = |idx: u32, fm: u8| {
                        [0, 1, 2].map(|a| {
                            if (fm >> (2 * a)) & 3 == 0 { mesh.vertices[idx as usize].cell[a] } else { 0 }
                        })
                    };
                    let mut best: Option<(u8, u8, std::cmp::Reverse<u32>, f64, u32, u32)> = None;
                    for &(d, a, b) in &candidates {
                        for (src, dst) in [(a, b), (b, a)] {
                            let f_src = vertex_face_mask(mesh.vertices[src as usize].cell);
                            let f_dst = vertex_face_mask(mesh.vertices[dst as usize].cell);
                            let cand = if f_src == 0 {
                                let tiny_bucket = u8::from(d > 1e-4);
                                Some((0u8, tiny_bucket, std::cmp::Reverse(f_dst.count_ones()), d, src, dst))
                            } else if d <= 1.2e-8 && (f_src & !f_dst) == 0 {
                                let allow = if f_src != f_dst {
                                    true
                                } else {
                                    (face_key(src, f_src), src) > (face_key(dst, f_dst), dst)
                                };
                                allow.then_some((
                                    1u8,
                                    0u8,
                                    std::cmp::Reverse(f_dst.count_ones()),
                                    d,
                                    src,
                                    dst,
                                ))
                            } else {
                                None
                            };
                            if let Some(c) = cand
                                && best.is_none_or(|cur| {
                                    (c.0, c.1, c.2)
                                        .cmp(&(cur.0, cur.1, cur.2))
                                        .then_with(|| c.3.total_cmp(&cur.3))
                                        == std::cmp::Ordering::Less
                                })
                            {
                                best = Some(c);
                            }
                        }
                    }
                    if let Some((_, _, _, _, src, dst)) = best {
                        remap[src as usize] = dst;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let compact = |tris: &mut Vec<u32>, remap: &mut [u32]| {
            let mut clean = Vec::with_capacity(tris.len());
            for raw in tris.as_chunks::<3>().0 {
                let t = [find(remap, raw[0]), find(remap, raw[1]), find(remap, raw[2])];
                if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                    clean.extend_from_slice(&t);
                }
            }
            *tris = clean;
        };
        compact(&mut mesh.indices, &mut remap);
        for cap in &mut mesh.neg_caps {
            compact(cap, &mut remap);
        }
        let mut used = vec![false; n];
        for &idx in mesh.indices.iter().chain(mesh.neg_caps.iter().flatten()) {
            used[idx as usize] = true;
        }
        let mut new_idx = vec![NONE; n];
        let mut new_verts = Vec::with_capacity(n);
        for (i, v) in mesh.vertices.drain(..).enumerate() {
            let root = find(&mut remap, i as u32);
            let keep_boundary = root == i as u32 && vertex_face_mask(v.cell) != 0;
            if used[i] || keep_boundary {
                new_idx[i] = new_verts.len() as u32;
                new_verts.push(v);
            }
        }
        mesh.vertices = new_verts;
        for idx in &mut mesh.indices {
            *idx = new_idx[*idx as usize];
        }
        for cap in &mut mesh.neg_caps {
            for idx in cap {
                *idx = new_idx[*idx as usize];
            }
        }
        Self::flip_sliver_diagonals(&mut mesh.indices, &mesh.vertices);
        for cap in &mut mesh.neg_caps {
            Self::flip_sliver_diagonals(cap, &mesh.vertices);
        }
        for edges in halo_edges {
            edges.retain_mut(|(u, v)| {
                let ru = find(&mut remap, *u);
                let rv = find(&mut remap, *v);
                let nu = new_idx[ru as usize];
                let nv = new_idx[rv as usize];
                if nu != NONE && nv != NONE && nu != nv {
                    *u = nu;
                    *v = nv;
                    true
                } else {
                    false
                }
            });
        }
        for edges in &mut mesh.raw_staircase_halo {
            edges.retain_mut(|(u, v, _)| {
                let ru = find(&mut remap, *u);
                let rv = find(&mut remap, *v);
                let nu = new_idx[ru as usize];
                let nv = new_idx[rv as usize];
                if nu != NONE && nv != NONE && nu != nv {
                    *u = nu;
                    *v = nv;
                    true
                } else {
                    false
                }
            });
        }
    }

    /// Records 4-brick staircase-corner edges `(v0, v1, perp_face)` on the `(+, +)` level-`k` brick `Q(k)`
    /// (`face = 2 * axis`, `perp_face = 2 * p_axis`) where `L_k(F)` across `perp_face` (`(+, -)`) and
    /// `L_k(P)` across `face` (`(-, +)`) share a direct corner dual-cell edge (`B1`).
    fn record_staircase_corner_edges(&self) -> [Vec<(u32, u32, u8)>; 6] {
        let mut out: [Vec<(u32, u32, u8)>; 6] = std::array::from_fn(|_| Vec::new());
        let vert_of = |v: [usize; 3], q_axis: usize, db: usize, dc: usize| -> u32 {
            let slot = (v[0] - 1) + DUALS * ((v[1] - 1) + DUALS * (v[2] - 1));
            let rec_idx = self.record_of[slot];
            debug_assert_ne!(rec_idx, NONE, "staircase corner dual cell must have a record");
            let n = self.records[rec_idx as usize];
            let piece = self.pieces_of(usize::from(n.mask)).of_edge[4 * q_axis + db + 2 * dc];
            debug_assert_ne!(piece, NO_PIECE, "a crossing edge belongs to a piece");
            n.first + u32::from(piece)
        };
        let inside_at = |p: [usize; 3]| -> u8 { self.inside[p[0] + WINDOW * (p[1] + WINDOW * p[2])] };
        for axis in 0..3 {
            let face = 2 * axis;
            let (bp, cp) = ((axis + 1) % 3, (axis + 2) % 3);
            for p_axis in 0..3 {
                if p_axis == axis {
                    continue;
                }
                let perp_face = 2 * p_axis;
                let t_axis = 3 - axis - p_axis;
                let (bf, cf) = ((p_axis + 1) % 3, (p_axis + 2) % 3);
                for wt in PAD..PAD + SIDE {
                    let mut w_q = [0usize; 3];
                    w_q[axis] = PAD;
                    w_q[p_axis] = PAD;
                    w_q[t_axis] = wt;
                    let mut w_p = w_q;
                    w_p[axis] = PAD - 1;
                    let mut w_f = w_q;
                    w_f[p_axis] = PAD - 1;
                    let s_q = inside_at(w_q);
                    if inside_at(w_p) == s_q || inside_at(w_f) == s_q {
                        continue;
                    }
                    let at_f = |db: usize, dc: usize| -> u32 {
                        let mut v = w_f;
                        v[bf] -= db;
                        v[cf] -= dc;
                        vert_of(v, p_axis, db, dc)
                    };
                    let here_f = inside_at(w_f);
                    let (v0, v1) = if bf == t_axis {
                        debug_assert_eq!(cf, axis);
                        let (i11, i01) = (at_f(1, 1), at_f(0, 1));
                        if here_f == 1 { (i11, i01) } else { (i01, i11) }
                    } else {
                        debug_assert_eq!(bf, axis);
                        debug_assert_eq!(cf, t_axis);
                        let (i10, i11) = (at_f(1, 0), at_f(1, 1));
                        if here_f == 1 { (i10, i11) } else { (i11, i10) }
                    };
                    let at_p = |db: usize, dc: usize| -> u32 {
                        let mut v = w_p;
                        v[bp] -= db;
                        v[cp] -= dc;
                        vert_of(v, axis, db, dc)
                    };
                    let here_p = inside_at(w_p);
                    let (v0_p, v1_p) = if bp == p_axis {
                        debug_assert_eq!(cp, t_axis);
                        let (i10, i11) = (at_p(1, 0), at_p(1, 1));
                        if here_p == 1 { (i11, i10) } else { (i10, i11) }
                    } else {
                        debug_assert_eq!(cp, p_axis);
                        debug_assert_eq!(bp, t_axis);
                        let (i01, i11) = (at_p(0, 1), at_p(1, 1));
                        if here_p == 1 { (i01, i11) } else { (i11, i01) }
                    };
                    if v0 != v1 && (v0, v1) == (v0_p, v1_p) {
                        out[face].push((v0, v1, perp_face as u8));
                    }
                }
            }
        }
        out
    }

    /// Records the directed edges `(u -> v)` of `mesh` whose mating dual-contouring quad lies in each
    /// of the 6 face-adjacent bricks (`w[f_axis] == PAD - 1` or `PAD + SIDE`).
    fn record_halo_edges(&self, empty_neg: [bool; 3]) -> [Vec<(u32, u32)>; 6] {
        let mut halo: [Vec<(u32, u32)>; 6] = std::array::from_fn(|_| Vec::new());
        let vert_of = |v: [usize; 3], q_axis: usize, db: usize, dc: usize| -> u32 {
            let slot = (v[0] - 1) + DUALS * ((v[1] - 1) + DUALS * (v[2] - 1));
            let rec_idx = self.record_of[slot];
            debug_assert_ne!(rec_idx, NONE, "halo crossing dual cell must have a record");
            let n = self.records[rec_idx as usize];
            let piece = self.pieces_of(usize::from(n.mask)).of_edge[4 * q_axis + db + 2 * dc];
            debug_assert_ne!(piece, NO_PIECE, "a crossing edge belongs to a piece");
            n.first + u32::from(piece)
        };
        let inside_at = |p: [usize; 3]| -> u8 { self.inside[p[0] + WINDOW * (p[1] + WINDOW * p[2])] };
        for f_axis in 0..3 {
            let (u1, u2) = ((f_axis + 1) % 3, (f_axis + 2) % 3);
            for f_side in 0..2 {
                let face = 2 * f_axis + f_side;
                let wf = if f_side == 0 { PAD - 1 } else { PAD + SIDE };
                for q_axis in 0..3 {
                    if f_side == 1 && q_axis == f_axis {
                        continue;
                    }
                    let lo1 = if q_axis == u1 && empty_neg[u1] { PAD - 1 } else { PAD };
                    let lo2 = if q_axis == u2 && empty_neg[u2] { PAD - 1 } else { PAD };
                    let (b, c) = ((q_axis + 1) % 3, (q_axis + 2) % 3);
                    for w1 in lo1..PAD + SIDE {
                        for w2 in lo2..PAD + SIDE {
                            let mut w = [0usize; 3];
                            w[f_axis] = wf;
                            w[u1] = w1;
                            w[u2] = w2;
                            let mut w_end = w;
                            w_end[q_axis] += 1;
                            let here = inside_at(w);
                            if here == inside_at(w_end) {
                                continue;
                            }
                            let at = |db: usize, dc: usize| -> u32 {
                                let mut v = w;
                                v[b] -= db;
                                v[c] -= dc;
                                vert_of(v, q_axis, db, dc)
                            };
                            if f_side == 0 {
                                if q_axis == f_axis {
                                    let mut ids = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
                                    if here == 0 {
                                        ids.reverse();
                                    }
                                    for k in 0..4 {
                                        halo[face].push((ids[(k + 1) % 4], ids[k]));
                                    }
                                } else if b == f_axis {
                                    let (i00, i01) = (at(0, 0), at(0, 1));
                                    halo[face].push(if here == 1 { (i00, i01) } else { (i01, i00) });
                                } else {
                                    debug_assert_eq!(c, f_axis);
                                    let (i00, i10) = (at(0, 0), at(1, 0));
                                    halo[face].push(if here == 1 { (i10, i00) } else { (i00, i10) });
                                }
                            } else if b == f_axis {
                                let (i10, i11) = (at(1, 0), at(1, 1));
                                halo[face].push(if here == 1 { (i11, i10) } else { (i10, i11) });
                            } else {
                                debug_assert_eq!(c, f_axis);
                                let (i11, i01) = (at(1, 1), at(0, 1));
                                halo[face].push(if here == 1 { (i01, i11) } else { (i11, i01) });
                            }
                        }
                    }
                }
            }
        }
        // Edge-diagonal `(-neg_ax, +pos_ax)` crossings (`w[neg_ax]: 1 -> 2` at `w[pos_ax] == 34`),
        // whose mating quad lies in the diagonal brick `d[neg_ax] = -1, d[pos_ax] = +1`.
        for neg_ax in 0..3 {
            for pos_ax in 0..3 {
                if neg_ax == pos_ax {
                    continue;
                }
                let third_ax = 3 - neg_ax - pos_ax;
                let (b, c) = ((neg_ax + 1) % 3, (neg_ax + 2) % 3);
                let face_neg = 2 * neg_ax;
                let face_pos = 2 * pos_ax + 1;
                for wt in PAD..PAD + SIDE {
                    let mut w = [0usize; 3];
                    w[neg_ax] = PAD - 1;
                    w[pos_ax] = PAD + SIDE;
                    w[third_ax] = wt;
                    let mut w_end = w;
                    w_end[neg_ax] += 1;
                    let here = inside_at(w);
                    if here == inside_at(w_end) {
                        continue;
                    }
                    let at = |db: usize, dc: usize| -> u32 {
                        let mut v = w;
                        v[b] -= db;
                        v[c] -= dc;
                        vert_of(v, neg_ax, db, dc)
                    };
                    let edge = if b == pos_ax {
                        let (i10, i11) = (at(1, 0), at(1, 1));
                        if here == 1 { (i11, i10) } else { (i10, i11) }
                    } else {
                        debug_assert_eq!(c, pos_ax);
                        let (i11, i01) = (at(1, 1), at(0, 1));
                        if here == 1 { (i01, i11) } else { (i11, i01) }
                    };
                    halo[face_neg].push(edge);
                    halo[face_pos].push(edge);
                }
            }
        }
        halo
    }

    /// Flips shared interior edges of any remaining collinear `< SLIVER_AREA_CELL2` triangles when the
    /// alternate quad diagonal yields larger, positively oriented triangles without altering a single
    /// boundary vertex or boundary directed edge (`LT-6`).
    fn flip_sliver_diagonals(tris: &mut [u32], verts: &[SurfaceVertex]) {
        let tri_cross = |a: u32, b: u32, c: u32| -> [f64; 3] {
            let pa = verts[a as usize].position.map(f64::from);
            let pb = verts[b as usize].position.map(f64::from);
            let pc = verts[c as usize].position.map(f64::from);
            let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        };
        let tri_area = |a: u32, b: u32, c: u32| -> f64 {
            triangle_area(verts[a as usize].position, verts[b as usize].position, verts[c as usize].position)
        };
        let dot = |a: [f64; 3], b: [f64; 3]| -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
        let num_tris = tris.len() / 3;
        if !(0..num_tris).any(|i| tri_area(tris[3 * i], tris[3 * i + 1], tris[3 * i + 2]) < SLIVER_AREA_CELL2)
        {
            return;
        }
        for _ in 0..4 {
            let mut flipped = false;
            for ti in 0..num_tris {
                let t1 = [tris[3 * ti], tris[3 * ti + 1], tris[3 * ti + 2]];
                let a1 = tri_area(t1[0], t1[1], t1[2]);
                if a1 >= SLIVER_AREA_CELL2 {
                    continue;
                }
                let mut best: Option<(f64, usize, [u32; 3], [u32; 3])> = None;
                for e1 in 0..3 {
                    let (u, w, x) = (t1[e1], t1[(e1 + 1) % 3], t1[(e1 + 2) % 3]);
                    let mut mate: Option<(usize, u32)> = None;
                    let mut multi = false;
                    for tj in 0..num_tris {
                        if tj == ti {
                            continue;
                        }
                        let t2 = [tris[3 * tj], tris[3 * tj + 1], tris[3 * tj + 2]];
                        for e2 in 0..3 {
                            if t2[e2] == w && t2[(e2 + 1) % 3] == u {
                                if mate.is_some() {
                                    multi = true;
                                } else {
                                    mate = Some((tj, t2[(e2 + 2) % 3]));
                                }
                            }
                        }
                    }
                    if multi {
                        continue;
                    }
                    let Some((tj, y)) = mate else { continue };
                    if y == x || y == u || y == w {
                        continue;
                    }
                    let a2 = tri_area(w, u, y);
                    let old_min = a1.min(a2);
                    let n1 = [x, u, y];
                    let n2 = [y, w, x];
                    let na1 = tri_area(n1[0], n1[1], n1[2]);
                    let na2 = tri_area(n2[0], n2[1], n2[2]);
                    let new_min = na1.min(na2);
                    if new_min <= old_min {
                        continue;
                    }
                    let c_old1 = tri_cross(u, w, x);
                    let c_old2 = tri_cross(w, u, y);
                    let c_sum = [c_old1[0] + c_old2[0], c_old1[1] + c_old2[1], c_old1[2] + c_old2[2]];
                    let cn1 = tri_cross(n1[0], n1[1], n1[2]);
                    let cn2 = tri_cross(n2[0], n2[1], n2[2]);
                    if dot(cn1, c_sum) <= 0.0 || dot(cn2, c_sum) <= 0.0 || dot(cn1, cn2) <= 0.0 {
                        continue;
                    }
                    if best.as_ref().is_none_or(|b| new_min > b.0) {
                        best = Some((new_min, tj, n1, n2));
                    }
                }
                if let Some((_, tj, n1, n2)) = best {
                    tris[3 * ti..3 * ti + 3].copy_from_slice(&n1);
                    tris[3 * tj..3 * tj + 3].copy_from_slice(&n2);
                    flipped = true;
                }
            }
            if !flipped {
                break;
            }
        }
    }

    /// Intersects `mesh`'s net open boundary edges with `halo_edges` to assign every open edge to the
    /// exact face(s) whose neighbour brick owns its mating quad (`B1`).
    fn finalise_face_open_edges(halo_edges: &[Vec<(u32, u32)>; 6], mesh: &mut SurfaceMesh) {
        let face_masks: Vec<u8> = mesh.vertices.iter().map(|v| vertex_face_mask(v.cell)).collect();
        let mut raw_base: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for t in mesh.indices.as_chunks::<3>().0 {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if (face_masks[a as usize] & face_masks[b as usize]) != 0 {
                    *raw_base.entry((a, b)).or_insert(0) += 1;
                }
            }
        }
        let mut base_net: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for (&(a, b), &fwd) in &raw_base {
            let net = fwd - raw_base.get(&(b, a)).copied().unwrap_or(0);
            if net != 0 {
                base_net.insert((a, b), net);
            }
        }
        let halo_nets: [BTreeMap<(u32, u32), i32>; 6] = std::array::from_fn(|f| {
            let mut m: BTreeMap<(u32, u32), i32> = BTreeMap::new();
            for &(a, b) in &halo_edges[f] {
                if a != b {
                    *m.entry((a, b)).or_insert(0) += 1;
                }
            }
            m
        });
        for face in 0..6 {
            let axis = face / 2;
            let bit = 1u8 << face;
            let mut net = base_net.clone();
            for (perp_axis, cap) in mesh.neg_caps.iter().enumerate() {
                if perp_axis != axis {
                    for t in cap.as_chunks::<3>().0 {
                        for k in 0..3 {
                            let (a, b) = (t[k], t[(k + 1) % 3]);
                            if (face_masks[a as usize] & face_masks[b as usize]) != 0 {
                                *net.entry((a, b)).or_insert(0) += 1;
                                *net.entry((b, a)).or_insert(0) -= 1;
                            }
                        }
                    }
                }
            }
            let mut out = Vec::new();
            let mut out_true = Vec::new();
            for (&(a, b), &rem) in &net {
                if rem <= 0 {
                    continue;
                }
                let common = face_masks[a as usize] & face_masks[b as usize];
                if (common & bit) == 0 {
                    continue;
                }
                let is_true = if common == bit {
                    true
                } else {
                    let hmap = &halo_nets[face];
                    let hf = (hmap.get(&(a, b)).copied().unwrap_or(0)
                        - hmap.get(&(b, a)).copied().unwrap_or(0))
                    .max(0);
                    if hf > 0 {
                        true
                    } else {
                        let claimed_elsewhere = (0..6).any(|f| {
                            f != face
                                && (common >> f) & 1 != 0
                                && (halo_nets[f].get(&(a, b)).copied().unwrap_or(0)
                                    - halo_nets[f].get(&(b, a)).copied().unwrap_or(0))
                                    > 0
                        });
                        !claimed_elsewhere
                    }
                };
                for _ in 0..rem {
                    out.push((a, b));
                    out_true.push(is_true);
                }
            }
            mesh.face_open_edges[face] = out;
            mesh.face_open_true[face] = out_true;
        }
    }
}

/// Area of triangle `(a, b, c)`, in cell².
#[must_use]
pub fn triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    let u = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let v = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let nx = u[1] * v[2] - u[2] * v[1];
    let ny = u[2] * v[0] - u[0] * v[2];
    let nz = u[0] * v[1] - u[1] * v[0];
    0.5 * (nx * nx + ny * ny + nz * nz).sqrt()
}

/// The point minimising `Σ (nᵢ · (x − pᵢ))²` over the crossings, near `mass_point` along the directions
/// the planes leave free (a truncated eigen solve: Ju et al., *Dual contouring of Hermite data*).
fn minimise(points: &[([f64; 3], [f64; 3])], mass_point: [f64; 3]) -> [f64; 3] {
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for (p_pos, p_norm) in points {
        let d = [0, 1, 2].map(|i| p_pos[i] - mass_point[i]);
        let nd = p_norm[0] * d[0] + p_norm[1] * d[1] + p_norm[2] * d[2];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += p_norm[i] * p_norm[j];
            }
            b[i] += p_norm[i] * nd;
        }
    }
    let (values, vectors) = eigen3(a);
    let mut x = mass_point;
    for k in 0..3 {
        if values[k] > EIGEN_CUTOFF {
            let v = [vectors[0][k], vectors[1][k], vectors[2][k]];
            let s = (v[0] * b[0] + v[1] * b[1] + v[2] * b[2]) / values[k];
            for i in 0..3 {
                x[i] += s * v[i];
            }
        }
    }
    x
}

/// The eigenvalues and eigenvectors (the columns of the second matrix) of a symmetric 3×3 matrix, by
/// cyclic Jacobi rotations (a fixed number of sweeps, so the same input gives the same bits).
#[allow(clippy::needless_range_loop)]
fn eigen3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The surface of `hood`'s brick with a fresh [`Mesher`] (a worker keeps one and calls
/// [`Mesher::mesh`]).
#[must_use]
pub fn surface_mesh(hood: &Neighbourhood<'_>, colours: &[[u8; 3]]) -> SurfaceMesh {
    Mesher::new().mesh(hood, colours)
}

#[cfg(test)]
mod tests;
