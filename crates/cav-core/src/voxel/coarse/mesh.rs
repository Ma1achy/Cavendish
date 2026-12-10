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

use std::collections::{BTreeMap, HashMap};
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
/// Hysteresis coarsening multiplier (`5 / 4 = 1.25`) scaling `b_k` so `m == 1` before coarsening swap.
pub const MORPH_END_FACTOR: f32 = 1.25;
/// Ratio `a_k / b_k` (`0.75`, giving a 25 % CDLOD morph band `[a_k, b_k]`).
pub const MORPH_START_RATIO: f32 = 0.75;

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
/// `morph_scale = κ · focal_px / τ_eff_px`. Uses only IEEE-754 `*`.
#[must_use]
pub fn morph_range(cell_metres: f32, morph_scale: f32) -> (f32, f32) {
    let b = MORPH_END_FACTOR * morph_scale * cell_metres;
    (MORPH_START_RATIO * b, b)
}

/// Pure distance-based CDLOD morph factor `m ∈ [0, 1]` using only IEEE-754 `+ - * / sqrt min max`
/// (cubic Hermite `t² (3 − 2 t)`, zero transcendental calls).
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

/// CDLOD morph factor with `2:1` boundary pinning: `1.0` where the vertex touches a coarser drawn
/// neighbour (`coarser_27_mask`), `0.0` where it touches a finer smooth neighbour (`finer_27_mask`).
/// `force_face_morph_zero` is the `LT-6` paired failing control forcing `m = 0.0` on `2:1` faces.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn morph_factor_pinned(
    pos: [f32; 3],
    eye: [f32; 3],
    cell_metres: f32,
    morph_scale: f32,
    face_mask: u8,
    coarser_27_mask: u32,
    finer_27_mask: u32,
    force_face_morph_zero: bool,
) -> f32 {
    let touch = touch_27_mask(face_mask);
    if (touch & coarser_27_mask) != 0 {
        return if force_face_morph_zero { 0.0 } else { 1.0 };
    }
    if (touch & finer_27_mask) != 0 {
        return 0.0;
    }
    morph_factor_raw(pos, eye, cell_metres, morph_scale)
}

/// Evaluates one GPU-packed surface vertex (`pack_gpu`) op-for-op identically to `vs_surface` in WGSL.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_packed_vertex(
    words: &[u32; PACKED_WORDS],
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
            if (touch & coarser_27_mask) != 0 {
                if force_face_morph_zero { 0.0 } else { 1.0 }
            } else if (touch & finer_27_mask) != 0 {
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
    /// Dual-cell-centred offset `(local_pos − 1.0) ∈ [−0.5, +0.5]³`: equals `position` when `cell == −1`
    /// and equals `position − 32` (without `f32` cancellation) when `cell == 31`.
    pub(crate) local_offset: [f32; 3],
    /// Parent vertex position relative to the brick's upper `32.0` corner, formed in `f64` so shared
    /// `+axis` (`cell == 31`) and `−axis` (`cell == −1`) faces have bit-identical `f32` offsets.
    pub(crate) parent_hi_position: [f32; 3],
}

/// The bytes a vertex takes on the GPU: nine words (36 B). See [`SurfaceMesh::pack`].
pub const PACKED_WORDS: usize = 9;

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
    /// Conditional `L1 -> L0` matter-clamped inward face skirts per face `0..6`, drawn when `level == 1`
    /// borders drawn `level == 0` chunks across that face.
    pub finer_skirts: [Vec<u32>; 6],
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
        for s in &self.finer_skirts {
            bytes += s.capacity() * std::mem::size_of::<u32>();
        }
        bytes
    }

    /// Active index list for a brick given its 6-bit coarser face neighbour mask (`coarse_face_mask`),
    /// 6-bit finer face neighbour mask (`finer_face_mask`), and test switches (`with_stitches`,
    /// `with_skirts`).
    #[must_use]
    pub fn active_indices(
        &self,
        coarse_face_mask: u8,
        finer_face_mask: u8,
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
            for (face, stitch) in self.coarse_stitches.iter().enumerate() {
                if (coarse_face_mask >> face) & 1 != 0 {
                    extra_len += stitch.len();
                }
            }
        }
        if with_skirts {
            for (face, skirt) in self.finer_skirts.iter().enumerate() {
                if (finer_face_mask >> face) & 1 != 0 {
                    extra_len += skirt.len();
                }
            }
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
                }
            }
        }
        if with_skirts {
            for (face, skirt) in self.finer_skirts.iter().enumerate() {
                if (finer_face_mask >> face) & 1 != 0 {
                    out.extend_from_slice(skirt);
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

    /// Packs `vertices` followed by `extra_vertices` for the GPU `SurfaceArena`, anchoring `+axis`
    /// boundary vertices (`cell[a] == 31`) relative to `slot.hi_pad` (`anchor_hi` in bits `4..7` of
    /// `flags`) for 0-ULP shared-face parity and storing the 6-bit `vertex_face_mask` in the spare high
    /// byte of word 8.
    #[must_use]
    pub fn pack_gpu(&self) -> Vec<[u32; PACKED_WORDS]> {
        let hi = (SIDE - 1) as i8;
        self.vertices
            .iter()
            .chain(&self.extra_vertices)
            .map(|v| {
                let mut anchor_hi = 0u8;
                let mut pos = v.position;
                let mut ppos = v.parent_position;
                for a in 0..3 {
                    if v.cell[a] == hi {
                        anchor_hi |= 1u8 << a;
                        pos[a] = v.local_offset[a];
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
                ]
            })
            .collect()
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
    /// covering both the containing parent brick and adjacent parent bricks so shared `1:1` boundary
    /// vertices across even/odd brick boundaries search the identical 26-neighbourhood of `home` with
    /// global `(cell, ordinal)` tie-breaking and `i64`-exact relative distances (`stress-1e10`-safe).
    ///
    /// # Panics
    /// When any mesh in `parents` does not have `level == self.level + 1`.
    pub fn link_parents(&mut self, parents: &[&Self]) {
        for p in parents {
            assert_eq!(p.level, self.level + 1, "every parent mesh must be one level up");
        }
        let half = |k: i64| k.div_euclid(2);
        let side = SIDE as i64;
        // Map global parent dual cell -> list of (piece_ordinal, parent_mesh_idx, vertex_idx),
        // inserting a cell from its first seen parent mesh only so duplicate boundary cells across
        // adjacent parent bricks are never entered twice.
        let mut by_cell: HashMap<[i64; 3], Vec<(u8, usize, u32)>> = HashMap::new();
        for (pi, parent) in parents.iter().enumerate() {
            let pkey = [parent.key.x, parent.key.y, parent.key.z];
            let mut local_cells: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
            for (vi, pv) in parent.vertices.iter().enumerate() {
                let g = [0, 1, 2].map(|a| pkey[a] * side + i64::from(pv.cell[a]));
                local_cells.entry(g).or_default().push(vi as u32);
            }
            for (g, list) in local_cells {
                by_cell.entry(g).or_insert_with(|| {
                    list.into_iter().enumerate().map(|(ord, vi)| (ord as u8, pi, vi)).collect()
                });
            }
        }
        let ckey = [self.key.x, self.key.y, self.key.z];
        for v in self.vertices.iter_mut().chain(&mut self.extra_vertices) {
            let g = [0, 1, 2].map(|a| ckey[a] * side + i64::from(v.cell[a]));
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
                if let Some(list) = by_cell.get(&cell) {
                    for &(ord, pi, vi) in list {
                        let d = dist_sq(cell, &parents[pi].vertices[vi as usize]);
                        if d > MAX_PARENT_DIST_SQ {
                            continue;
                        }
                        let tie = (cell, ord);
                        if best.is_none_or(|(bd, btie, _, _)| d < bd || (d == bd && tie < btie)) {
                            *best = Some((d, tie, pi, vi));
                        }
                    }
                }
            };
            consider(&mut best, home);
            if best.is_none() {
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            consider(&mut best, [home[0] + dx, home[1] + dy, home[2] + dz]);
                        }
                    }
                }
            }
            match best {
                Some((_, (gp, _), pi, vi)) => {
                    let p = &parents[pi].vertices[vi as usize];
                    let p_local = p.local_offset.map(|o| 1.0 + f64::from(o));
                    v.parent_position =
                        [0, 1, 2].map(|a| ((2 * gp[a] - side * ckey[a]) as f64 + 2.0 * p_local[a]) as f32);
                    v.parent_hi_position = [0, 1, 2]
                        .map(|a| ((2 * gp[a] - side * (ckey[a] + 1)) as f64 + 2.0 * p_local[a]) as f32);
                    v.parent_normal = p.normal;
                    v.parent_colour = p.colour;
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
                    v.flags |= FLAG_NO_PARENT;
                }
            }
        }
    }

    /// Builds conditional `2:1` transition stitch triangles on outer octant face `face` (`0..6`)
    /// reconciling this fine mesh (pinned to `m = 1.0` on `face`) against the adjacent coarser
    /// neighbour mesh `coarse` (`coarse.level == self.level + 1`, `m = 0.0`).
    pub fn build_coarse_stitches(&mut self, face: usize, coarse: Option<&Self>) {
        self.coarse_stitches[face].clear();
        let axis = face / 2;
        let side_bit = face % 2;
        let ckey = [self.key.x, self.key.y, self.key.z];
        if (ckey[axis].rem_euclid(2) as usize) != side_bit {
            // Interior octant face inside `P_own`: always borders a sibling at `<= self.level`.
            return;
        }
        let quant = |p: [f32; 3]| -> [i64; 3] { p.map(|x| (f64::from(x) * 16384.0).round() as i64) };
        let mut net_edges: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
        let mut rep_of: BTreeMap<[i64; 3], u32> = BTreeMap::new();

        // 1. Open boundary edges of `self` on `face`, evaluated at `m = 1.0` (`parent_position`).
        let fine_open = self.open_face_edges(face);
        for (u, w) in fine_open {
            let vu = *self.vertex_at(u);
            let vw = *self.vertex_at(w);
            let ku = quant(vu.parent_position);
            let kw = quant(vw.parent_position);
            rep_of.entry(ku).or_insert_with(|| {
                self.push_pinned_stitch_vertex(face, &vu, vu.parent_position, vu.parent_hi_position)
            });
            rep_of.entry(kw).or_insert_with(|| {
                self.push_pinned_stitch_vertex(face, &vw, vw.parent_position, vw.parent_hi_position)
            });
            if ku != kw {
                *net_edges.entry((ku, kw)).or_insert(0) += 1;
            }
        }

        // 2. Open boundary edges of `coarse` on `face_opp` inside `self`'s quadrant `(ob, oc)`.
        if let Some(coarse) = coarse {
            assert_eq!(coarse.level, self.level + 1);
            let face_opp = 2 * axis + (1 - side_bit);
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            let ob = ckey[b].rem_euclid(2) as usize;
            let oc = ckey[c].rem_euclid(2) as usize;
            let pkey = [coarse.key.x, coarse.key.y, coarse.key.z];
            let s = SIDE as i64;
            let to_fine = |cv: &SurfaceVertex| -> ([f32; 3], [f32; 3]) {
                let gp = [0, 1, 2].map(|a| pkey[a] * s + i64::from(cv.cell[a]));
                let pl = cv.local_offset.map(|o| 1.0 + f64::from(o));
                let p0 = [0, 1, 2].map(|a| ((2 * gp[a] - s * ckey[a]) as f64 + 2.0 * pl[a]) as f32);
                let p32 = [0, 1, 2].map(|a| ((2 * gp[a] - s * (ckey[a] + 1)) as f64 + 2.0 * pl[a]) as f32);
                (p0, p32)
            };
            for (j0, j1) in coarse.open_face_edges(face_opp) {
                let cv0 = coarse.vertex_at(j0);
                let cv1 = coarse.vertex_at(j1);
                let qb = usize::from(cv0.cell[b].max(cv1.cell[b]) > 15);
                let qc = usize::from(cv0.cell[c].max(cv1.cell[c]) > 15);
                if qb != ob || qc != oc {
                    continue;
                }
                let (p0, hi0) = to_fine(cv0);
                let (p1, hi1) = to_fine(cv1);
                let k0 = quant(p0);
                let k1 = quant(p1);
                rep_of.entry(k0).or_insert_with(|| self.push_pinned_stitch_vertex(face, cv0, p0, hi0));
                rep_of.entry(k1).or_insert_with(|| self.push_pinned_stitch_vertex(face, cv1, p1, hi1));
                if k0 != k1 {
                    *net_edges.entry((k0, k1)).or_insert(0) += 1;
                }
            }
        }

        // 3. Cancel opposing directed edges `(a -> b)` vs `(b -> a)`.
        let mut adj: BTreeMap<[i64; 3], Vec<[i64; 3]>> = BTreeMap::new();
        for (&(a, b), &fwd) in &net_edges {
            let rev = net_edges.get(&(b, a)).copied().unwrap_or(0);
            if fwd > rev {
                for _ in 0..(fwd - rev) {
                    adj.entry(a).or_default().push(b);
                }
            }
        }
        if adj.is_empty() {
            return;
        }

        // 4. Decompose remaining directed edges into simple cycles and emit opposing fan triangles.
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
                            let r0 = rep_of[&cycle[0]];
                            for i in 1..(cycle.len() - 1) {
                                let ra = rep_of[&cycle[i + 1]];
                                let rb = rep_of[&cycle[i]];
                                if r0 != ra && ra != rb && r0 != rb {
                                    self.coarse_stitches[face].extend_from_slice(&[r0, ra, rb]);
                                }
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

    fn push_pinned_stitch_vertex(
        &mut self,
        face: usize,
        template: &SurfaceVertex,
        pos_0: [f32; 3],
        pos_hi: [f32; 3],
    ) -> u32 {
        let axis = face / 2;
        let side_bit = face % 2;
        let hi_i8 = (SIDE - 1) as i8;
        let mut cell = [15i8; 3];
        cell[axis] = if side_bit == 0 { -1 } else { hi_i8 };
        for a in 0..3 {
            if a != axis {
                if pos_0[a] <= 0.5 {
                    cell[a] = -1;
                } else if pos_0[a] >= (SIDE as f32 - 0.5) {
                    cell[a] = hi_i8;
                }
            }
        }
        let local_offset = [0, 1, 2].map(|a| if cell[a] == hi_i8 { pos_hi[a] } else { pos_0[a] });
        let idx = (self.vertices.len() + self.extra_vertices.len()) as u32;
        self.extra_vertices.push(SurfaceVertex {
            position: pos_0,
            normal: template.parent_normal,
            colour: template.parent_colour,
            cell,
            flags: template.flags & (FLAG_NO_PARENT | FLAG_FEATURE | FLAG_SPLIT),
            parent_position: pos_0,
            parent_normal: template.parent_normal,
            parent_colour: template.parent_colour,
            local_offset,
            parent_hi_position: pos_hi,
        });
        idx
    }

    /// Open directed boundary edges `(u -> v)` of `self.indices` (plus perpendicular `neg_caps`)
    /// whose endpoints both lie on `face` (`0..6`).
    #[must_use]
    pub fn open_face_edges(&self, face: usize) -> Vec<(u32, u32)> {
        let axis = face / 2;
        let bit = 1u8 << face;
        let on_face = |idx: u32| (vertex_face_mask(self.vertex_at(idx).cell) & bit) != 0;
        let mut counts: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        let mut add_tris = |tris: &[u32]| {
            for t in tris.as_chunks::<3>().0 {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if on_face(a) && on_face(b) {
                        *counts.entry((a, b)).or_insert(0) += 1;
                    }
                }
            }
        };
        add_tris(&self.indices);
        for (perp_axis, cap) in self.neg_caps.iter().enumerate() {
            if perp_axis != axis {
                add_tris(cap);
            }
        }
        let mut out = Vec::new();
        for (&(a, b), &fwd) in &counts {
            let rev = counts.get(&(b, a)).copied().unwrap_or(0);
            for _ in 0..(fwd - rev).max(0) {
                out.push((a, b));
            }
        }
        out
    }

    /// Builds conditional `L1 -> L0` matter-clamped inward face skirts on all 6 faces using the
    /// brick's occupancy `fraction` field so thin sheets/decks clamp inside matter without poking
    /// into air gaps (`LT-11`).
    pub fn build_finer_skirts(&mut self, centre: &CoarseBrick) {
        for face in 0..6 {
            self.finer_skirts[face].clear();
            let open = self.open_face_edges(face);
            if open.is_empty() {
                continue;
            }
            let axis = face / 2;
            let side_bit = face % 2;
            let hi_i8 = (SIDE - 1) as i8;
            let mut skirt_of: BTreeMap<u32, u32> = BTreeMap::new();
            for (u, w) in open {
                let su = *skirt_of
                    .entry(u)
                    .or_insert_with(|| self.make_skirt_vertex(face, axis, side_bit, hi_i8, u, centre));
                let sw = *skirt_of
                    .entry(w)
                    .or_insert_with(|| self.make_skirt_vertex(face, axis, side_bit, hi_i8, w, centre));
                if u != su && su != w && u != w {
                    self.finer_skirts[face].extend_from_slice(&[u, su, w]);
                }
                if w != su && su != sw && w != sw {
                    self.finer_skirts[face].extend_from_slice(&[w, su, sw]);
                }
            }
        }
    }

    fn make_skirt_vertex(
        &mut self,
        _face: usize,
        axis: usize,
        side_bit: usize,
        hi_i8: i8,
        idx: u32,
        centre: &CoarseBrick,
    ) -> u32 {
        let v = *self.vertex_at(idx);
        let n = decode_normal(v.normal).unwrap_or([0.0, 0.0, 1.0]);
        // Probe local matter backing one step inward along `-n` inside `centre` to clamp skirt depth.
        let probe = [0, 1, 2].map(|a| {
            let c = (f64::from(v.position[a]) - 0.8 * n[a]).floor() as i32;
            c.clamp(0, (SIDE - 1) as i32) as usize
        });
        let near_cell = [0, 1, 2].map(|a| (v.cell[a] as i32).clamp(0, (SIDE - 1) as i32) as usize);
        let f_inward = centre.fraction[super::index(probe)];
        let f_near = centre.fraction[super::index(near_cell)];
        let beta = if f_inward >= DRAW_FRACTION {
            0.85f64
        } else {
            (0.40 * f64::from(f_inward.max(f_near))).clamp(0.18, 0.45)
        };
        let mut s_pos = [0, 1, 2].map(|a| (f64::from(v.position[a]) - beta * n[a]) as f32);
        if side_bit == 0 {
            s_pos[axis] = s_pos[axis].min(-0.02);
        } else {
            s_pos[axis] = s_pos[axis].max(SIDE as f32 + 0.02);
        }
        let s_hi = [0, 1, 2].map(|a| (f64::from(s_pos[a]) - SIDE as f64) as f32);
        let mut cell = v.cell;
        cell[axis] = if side_bit == 0 { -1 } else { hi_i8 };
        let local_offset = [0, 1, 2].map(|a| if cell[a] == hi_i8 { s_hi[a] } else { s_pos[a] });
        let out_idx = (self.vertices.len() + self.extra_vertices.len()) as u32;
        self.extra_vertices.push(SurfaceVertex {
            position: s_pos,
            normal: v.normal,
            colour: v.colour,
            cell,
            flags: v.flags,
            parent_position: s_pos,
            parent_normal: v.parent_normal,
            parent_colour: v.parent_colour,
            local_offset,
            parent_hi_position: s_hi,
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

/// One crossing of the surface with a grid edge: its parameter `t ∈ [0, 1]` along the edge and unit
/// outward normal.
#[derive(Clone, Copy)]
struct Crossing {
    t: f64,
    normal: [f64; 3],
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
            finer_skirts: std::array::from_fn(|_| Vec::new()),
        };
        self.make_vertices(hood, colours, &mut mesh);
        self.make_quads(hood.empty_neg, &mut mesh);
        if !self.keep_slivers {
            Self::remove_slivers(&mut mesh);
        }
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
        let at = |s: &Self, q: [usize; 3]| f64::from(s.fraction[q[0] + WINDOW * (q[1] + WINDOW * q[2])]);
        let (f0, f1) = (at(self, q), at(self, q1));
        let iso = f64::from(DRAW_FRACTION);
        const CROSSING_EPS: f64 = 3.0e-3;
        let clamp_t = |v: f64, keep: bool| {
            if keep { v.clamp(0.0, 1.0) } else { v.clamp(CROSSING_EPS, 1.0 - CROSSING_EPS) }
        };
        let keep = self.keep_slivers;
        let mut t = clamp_t((iso - f0) / (f1 - f0), keep);
        // Where the column through this edge runs from matter to air (or back) over four cells, the
        // matter in it says where the surface is (exact for a plane at any tilt: a cell's fraction is
        // its footprint's mean height); otherwise the linear crossing of the fraction (off by up to
        // 0.086 cell for a plane) stands.
        if self.exact_columns {
            let step = |k: i32| {
                let mut r = q;
                r[axis] = (q[axis] as i32 + k) as usize;
                f64::from(self.fraction[r[0] + WINDOW * (r[1] + WINDOW * r[2])])
            };
            let (a, b) = (step(-1), step(2));
            const EDGE: f64 = 1e-3;
            let sum = a + f0 + f1 + b;
            if f0 >= iso && a >= 1.0 - EDGE && b <= EDGE {
                // Matter below: its surface is `sum` above the start of cell `q − 1`; `t` from `q`'s centre.
                t = clamp_t(sum - 1.5, keep);
            } else if f0 < iso && a <= EDGE && b >= 1.0 - EDGE {
                // Matter above: the surface is `sum` below the end of cell `q + 2`.
                t = clamp_t(2.5 - sum, keep);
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
            n[axis] = if f0 >= f64::from(DRAW_FRACTION) { 1.0 } else { -1.0 };
            n
        };
        let c = Crossing { t, normal };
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
        let mut count = 0;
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
        // A feature: the crossings' normals disagree by more than `FEATURE_COS`.
        let feature =
            points.iter().any(|(_, pn)| pn[0] * mean[0] + pn[1] * mean[1] + pn[2] * mean[2] < FEATURE_COS);
        if feature {
            let x = minimise(points, mass_point);
            // A solution outside the dual cell means the planes disagree too much to name one point (a
            // thin, strongly curved piece): keep the mass point, which is always inside. Inset accepted
            // feature points by `2e-2` cell from the dual cell walls so adjacent dual cells across a
            // grid-aligned sharp edge never collapse onto a zero-area duplicate boundary triangle.
            if inside_cell(x) {
                const FEATURE_INSET: f64 = 2.0e-2;
                local_pos = if self.keep_slivers {
                    x
                } else {
                    x.map(|c| c.clamp(0.5 + FEATURE_INSET, 1.5 - FEATURE_INSET))
                };
                flags |= FLAG_FEATURE;
            }
        }
        // The mass-majority material of the inside corners.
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
                Some(x) if (x.1, x.2) > (t.1, t.2) || ((x.1, x.2) == (t.1, t.2) && x.0 <= t.0) => Some(x),
                _ => Some(t),
            })
            .map_or(0, |t| t.0);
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
    fn remove_slivers(mesh: &mut SurfaceMesh) {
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
                    let mut directed: Vec<(u8, u8, std::cmp::Reverse<u32>, f64, u32, u32)> =
                        Vec::with_capacity(6);
                    for &(d, a, b) in &candidates {
                        for (src, dst) in [(a, b), (b, a)] {
                            let f_src = vertex_face_mask(mesh.vertices[src as usize].cell);
                            let f_dst = vertex_face_mask(mesh.vertices[dst as usize].cell);
                            if f_src == 0 {
                                let tiny_bucket = u8::from(d > 1e-4);
                                directed.push((
                                    0,
                                    tiny_bucket,
                                    std::cmp::Reverse(f_dst.count_ones()),
                                    d,
                                    src,
                                    dst,
                                ));
                            } else if d <= 4e-10 && (f_src & !f_dst) == 0 {
                                let allow = if f_src != f_dst {
                                    true
                                } else {
                                    (face_key(src, f_src), src) > (face_key(dst, f_dst), dst)
                                };
                                if allow {
                                    directed.push((1, 0, std::cmp::Reverse(f_dst.count_ones()), d, src, dst));
                                }
                            }
                        }
                    }
                    directed.sort_by(|x, y| {
                        (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)).then_with(|| x.3.total_cmp(&y.3))
                    });
                    if let Some(&(_, _, _, _, src, dst)) = directed.first() {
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
