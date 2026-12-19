//! Clipped polyhedra (`Pieces`) Slice 1 meshing, continuous AO, and persistent GPU mesh cache.
//!
//! Each voxel body drawn with [`cav_sim::body_draw::BodyDraw::Pieces`] (`cubes.pieces.is_some()`)
//! is meshed in body-local coordinates into an indexed [`PieceLocalMesh`]:
//! 1. **Interior cell-wall culling:** cut-cell cap triangles on cell boundaries (`±x, ±y, ±z`)
//!    hidden by an adjacent full solid voxel or covered by an adjacent matching cut cell's
//!    opposite-wall cap are culled, and exposed full-cube faces are culled against adjacent full
//!    cubes and fully-covering cut cells.
//! 2. **26-neighbour continuous fill-fraction hemisphere AO:** each vertex computes smooth
//!    occlusion in `[0.0, 3.0]` from the continuous fill fractions and centroids of the 26
//!    surrounding cells lying in its outward normal hemisphere.
//! 3. **Indexed vertex welding & persistent GPU cache:** coplanar/shared-normal vertices are welded
//!    into indexed GPU vertex and index buffers cached per body in [`PieceGpu`], invalidating only
//!    when geometry or colour mapping changes so static clipped polyhedra cost zero CPU re-meshing
//!    and zero vertex/index GPU uploads on subsequent frames.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::{Arc, Weak};

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::cut::PieceSurface;
use cav_core::voxel::morton;
use cav_gpu::{Gpu, wgpu};
use cav_sim::voxel_view::{BodyCubes, VoxelFrame};
use cav_sim::{DrawStyle, Poses, SceneSpec, Target};

use crate::tracked::{self, GpuMemoryKind, TrackedBuffer};

/// Maximum number of body-local [`PieceLocalMesh`] GPU entries kept in [`PieceGpu`].
pub const MAX_PIECE_CACHE_ENTRIES: usize = 64;

/// Maximum resident GPU+CPU byte footprint of cached piece meshes (`64 MiB`).
pub const MAX_PIECE_CACHE_BYTES: usize = 64 << 20;

const FLAG_SELECTED: u32 = 1;
const FLAG_PAPER: u32 = 2;

const FACE_DIRS: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

const FACE_NORMALS_F32: [[f32; 3]; 6] =
    [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];

/// One vertex of a cached [`PieceLocalMesh`] (`44 B`), matching `vs_piece` in `world_render.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PieceVertex {
    /// Body-local position in metres (about the body's origin).
    pub position: [f32; 3],
    /// Unit outward normal in body-local space.
    pub normal: [f32; 3],
    /// Linear-light RGBA colour.
    pub colour: [f32; 4],
    /// Continuous 26-neighbour hemisphere occlusion in `[0.0, 3.0]`.
    pub ao: f32,
}

/// One per-frame instance transform (`48 B`) for drawing a cached [`PieceLocalMesh`] at its
/// body pose, matching `vs_piece` in `world_render.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PieceInstance {
    /// Body origin relative to the camera target (`body_at - camera.origin`, subtracted in `f64`).
    pub pos: [f32; 3],
    /// Finest cell pitch `grid.pitch` in metres.
    pub cell_m: f32,
    /// Body orientation quaternion `[x, y, z, w]`.
    pub rot: [f32; 4],
    /// Bit 0 = selected highlight, bit 1 = paper style.
    pub flags: u32,
    /// Explicit padding to 48 bytes (`16`-byte aligned).
    pub _pad: [u32; 3],
}

/// Continuous fill fraction and matter centroid of one voxel cell in cell coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellOcc {
    /// Continuous fill fraction in `[0.0, 1.0]`.
    pub fill: f32,
    /// Matter centroid in body-local cell coordinates `(pos - grid.origin) / pitch`.
    pub centroid: [f32; 3],
}

/// CPU-side indexed mesh of a body's clipped polyhedra and exposed interior solid cells.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PieceLocalMesh {
    /// Welded vertices in body-local coordinates (metres).
    pub vertices: Vec<PieceVertex>,
    /// Triangle indices into [`Self::vertices`].
    pub indices: Vec<u32>,
    /// Number of hidden interior cell-wall triangles culled during meshing.
    pub culled_wall_triangles: usize,
    /// Number of cut-cell surface triangles retained after culling.
    pub kept_piece_triangles: usize,
    /// Number of exposed full-cube triangles retained after culling.
    pub kept_cube_triangles: usize,
}

impl PieceLocalMesh {
    /// Heap bytes held by this CPU mesh.
    #[must_use]
    pub fn cpu_bytes(&self) -> usize {
        size_of::<Self>()
            + self.vertices.capacity() * size_of::<PieceVertex>()
            + self.indices.capacity() * size_of::<u32>()
    }

    /// GPU buffer bytes required for [`Self::vertices`] and [`Self::indices`].
    #[must_use]
    pub fn gpu_bytes(&self) -> usize {
        self.vertices.len() * size_of::<PieceVertex>() + self.indices.len() * size_of::<u32>()
    }
}

/// Diagnostic cache, culling, and upload counters for [`PieceGpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieceGpuStats {
    /// Number of body mesh lookups served directly from the persistent GPU cache.
    pub mesh_hits: u64,
    /// Number of body mesh lookups that required CPU meshing and GPU buffer upload.
    pub mesh_misses: u64,
    /// Number of persistent GPU vertex/index buffer set uploads performed.
    pub gpu_uploads: u64,
    /// Number of distinct piece meshes currently resident in the GPU cache.
    pub unique_meshes: usize,
    /// Total GPU vertex + index buffer bytes currently resident in the piece cache.
    pub cached_bytes: usize,
    /// Number of piece body instances drawn in the most recent frame.
    pub last_frame_instances: usize,
    /// Total triangles drawn across all piece bodies in the most recent frame.
    pub last_frame_triangles: u64,
    /// Total culled interior cell-wall triangles across the meshes used in the most recent frame.
    pub last_frame_culled_walls: u64,
}

/// GPU-ready batch referencing one cached body mesh and its contiguous instance slice in `instance_buffer`.
pub(crate) struct PieceDrawBatch<'a> {
    pub(crate) vertex_buffer: &'a wgpu::Buffer,
    pub(crate) index_buffer: &'a wgpu::Buffer,
    pub(crate) index_count: u32,
    pub(crate) instance_offset_bytes: u64,
    pub(crate) instance_count: u32,
}

/// GPU-ready piece draw batches for the current scene pass.
pub(crate) struct PieceDraw<'a> {
    pub(crate) instance_buffer: &'a wgpu::Buffer,
    pub(crate) batches: Vec<PieceDrawBatch<'a>>,
    pub(crate) bytes_uploaded: u64,
}

fn srgb_to_linear(channel: u8) -> f32 {
    let s = f32::from(channel) / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

fn linear_rgba(rgb: [u8; 3]) -> [f32; 4] {
    [srgb_to_linear(rgb[0]), srgb_to_linear(rgb[1]), srgb_to_linear(rgb[2]), 1.0]
}

fn linear_hex(rgb: [u8; 3]) -> u32 {
    (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2])
}

/// Computes smooth per-vertex ambient occlusion in `[0.0, 3.0]` from the continuous fill fractions
/// and centroids of the 26 cells surrounding `base_cell` lying in the outward normal hemisphere of
/// `(v_cell, normal)`.
///
/// A flat plane at any orientation produces `0.0` (every solid cell's centroid lies behind the
/// surface plane), while concave creases where cut cells meet voxels or other pieces darken
/// smoothly in proportion to the neighbours' continuous fill fractions.
#[must_use]
pub fn compute_hemisphere_ao(
    v_cell: [f32; 3],
    normal: [f32; 3],
    base_cell: [i32; 3],
    lookup: &impl Fn([i32; 3]) -> Option<CellOcc>,
) -> f32 {
    let mut w_sum = 0.0f32;
    let mut occ_sum = 0.0f32;

    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let nc = [base_cell[0] + dx, base_cell[1] + dy, base_cell[2] + dz];
                let empty_c = [nc[0] as f32 + 0.5, nc[1] as f32 + 0.5, nc[2] as f32 + 0.5];
                let de = [empty_c[0] - v_cell[0], empty_c[1] - v_cell[1], empty_c[2] - v_cell[2]];
                let de2 = de[0] * de[0] + de[1] * de[1] + de[2] * de[2];
                if de2 > 1.0e-8 {
                    let de_len = de2.sqrt();
                    let cos_e = (de[0] * normal[0] + de[1] * normal[1] + de[2] * normal[2]) / de_len;
                    if cos_e > 0.0 && de_len < 2.0 {
                        let atten_e = 2.0 - de_len;
                        w_sum += cos_e * atten_e / (de2 + 0.25);
                    }
                }

                let Some(occ) = lookup(nc) else { continue };
                if !occ.fill.is_finite() || occ.fill <= 0.0 {
                    continue;
                }
                let do_v =
                    [occ.centroid[0] - v_cell[0], occ.centroid[1] - v_cell[1], occ.centroid[2] - v_cell[2]];
                let do2 = do_v[0] * do_v[0] + do_v[1] * do_v[1] + do_v[2] * do_v[2];
                if do2 > 1.0e-8 {
                    let do_len = do2.sqrt();
                    let cos_o = (do_v[0] * normal[0] + do_v[1] * normal[1] + do_v[2] * normal[2]) / do_len;
                    if cos_o > 0.0 && do_len < 2.0 {
                        let atten_o = 2.0 - do_len;
                        let w_o = cos_o * atten_o / (do2 + 0.25);
                        occ_sum += w_o * occ.fill.clamp(0.0, 1.0);
                    }
                }
            }
        }
    }

    if !w_sum.is_finite() || !occ_sum.is_finite() || w_sum <= 1.0e-6 {
        return 0.0;
    }
    let occ_frac = (occ_sum / w_sum).clamp(0.0, 1.0);
    if !occ_frac.is_finite() {
        return 0.0;
    }
    (occ_frac * 4.0).clamp(0.0, 3.0)
}

#[inline]
fn area_2d(tri: &[[f64; 2]; 3]) -> f64 {
    0.5 * ((tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
        - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1]))
        .abs()
}

#[inline]
fn orient_ccw_2d(mut tri: [[f64; 2]; 3]) -> [[f64; 2]; 3] {
    let cross =
        (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1]);
    if cross < 0.0 {
        tri.swap(1, 2);
    }
    tri
}

/// Exact area of the 2D convex intersection of two triangles (`tri_a ∩ tri_b`) using
/// stack-allocated Sutherland–Hodgman clipping against `tri_b`'s three edges.
/// `pitch2` (`pitch * pitch`) scales the geometric edge and denominator tolerances.
fn intersect_tri_area_2d(tri_a: &[[f64; 2]; 3], tri_b: &[[f64; 2]; 3], pitch2: f64) -> f64 {
    let a = orient_ccw_2d(*tri_a);
    let b = orient_ccw_2d(*tri_b);
    let edge_eps = 1.0e-12 * pitch2.max(1.0e-12);
    let denom_eps = 1.0e-18 * pitch2.max(1.0e-12);

    let mut poly = [[0.0f64; 2]; 9];
    poly[0] = a[0];
    poly[1] = a[1];
    poly[2] = a[2];
    let mut len = 3usize;

    for edge_i in 0..3 {
        let p0 = b[edge_i];
        let p1 = b[(edge_i + 1) % 3];
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];

        let mut next = [[0.0f64; 2]; 9];
        let mut next_len = 0usize;
        if len < 3 {
            return 0.0;
        }
        let mut prev = poly[len - 1];
        let mut prev_d = ex * (prev[1] - p0[1]) - ey * (prev[0] - p0[0]);

        for &curr in &poly[..len] {
            let curr_d = ex * (curr[1] - p0[1]) - ey * (curr[0] - p0[0]);
            if curr_d >= -edge_eps {
                if prev_d < -edge_eps {
                    let denom = prev_d - curr_d;
                    let t = if denom.abs() > denom_eps { (prev_d / denom).clamp(0.0, 1.0) } else { 0.0 };
                    if next_len < next.len() {
                        next[next_len] =
                            [prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])];
                        next_len += 1;
                    }
                }
                if next_len < next.len() {
                    next[next_len] = curr;
                    next_len += 1;
                }
            } else if prev_d >= -edge_eps {
                let denom = prev_d - curr_d;
                let t = if denom.abs() > denom_eps { (prev_d / denom).clamp(0.0, 1.0) } else { 0.0 };
                if next_len < next.len() {
                    next[next_len] = [prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])];
                    next_len += 1;
                }
            }
            prev = curr;
            prev_d = curr_d;
        }
        poly = next;
        len = next_len;
        if len < 3 {
            return 0.0;
        }
    }

    let mut sum = 0.0f64;
    for i in 0..len {
        let p = poly[i];
        let q = poly[(i + 1) % len];
        sum += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * sum.abs()
}

fn triangle_wall_face(tri: &[Vec3; 3], normal: Vec3, half: f64) -> Option<(usize, [[f64; 2]; 3])> {
    let eps = 1.0e-4 * half;
    let na = normal.to_array();
    for face in 0..6usize {
        let axis = face / 2;
        let sign = if face % 2 == 1 { 1.0 } else { -1.0 };
        if na[axis] * sign < 0.999 {
            continue;
        }
        let plane = sign * half;
        if tri.iter().all(|p| (p.to_array()[axis] - plane).abs() <= eps) {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let proj = tri.map(|p| {
                let a = p.to_array();
                [a[u], a[v]]
            });
            return Some((face, proj));
        }
    }
    None
}

fn wall_cap_covered(tri_2d: &[[f64; 2]; 3], opp_caps: &[[[f64; 2]; 3]], pitch2: f64) -> bool {
    if opp_caps.is_empty() {
        return false;
    }
    let tri_area = area_2d(tri_2d);
    if tri_area <= 1.0e-18 * pitch2.max(1.0e-12) {
        return true;
    }
    let mut covered = 0.0f64;
    for cap in opp_caps {
        covered += intersect_tri_area_2d(tri_2d, cap, pitch2);
        if covered >= tri_area * (1.0 - 1.0e-3) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WeldKey {
    pos: [i64; 3],
    norm: [i32; 3],
    colour: u32,
}

struct VertexWelder {
    inv_pos_step: f64,
    map: HashMap<WeldKey, u32>,
    vertices: Vec<PieceVertex>,
    ao_sums: Vec<f32>,
    ao_counts: Vec<u32>,
    indices: Vec<u32>,
}

impl VertexWelder {
    fn new(pitch: f64) -> Self {
        let step = (pitch * 1.0e-5).max(1.0e-9);
        Self {
            inv_pos_step: 1.0 / step,
            map: HashMap::new(),
            vertices: Vec::new(),
            ao_sums: Vec::new(),
            ao_counts: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_vertex(&mut self, pos: [f32; 3], norm: [f32; 3], colour: [f32; 4], hex: u32, ao: f32) -> u32 {
        let key = WeldKey {
            pos: [
                (f64::from(pos[0]) * self.inv_pos_step).round() as i64,
                (f64::from(pos[1]) * self.inv_pos_step).round() as i64,
                (f64::from(pos[2]) * self.inv_pos_step).round() as i64,
            ],
            norm: [
                (norm[0] * 1.0e4).round() as i32,
                (norm[1] * 1.0e4).round() as i32,
                (norm[2] * 1.0e4).round() as i32,
            ],
            colour: hex,
        };
        if let Some(&idx) = self.map.get(&key) {
            self.ao_sums[idx as usize] += ao;
            self.ao_counts[idx as usize] += 1;
            idx
        } else {
            let idx = self.vertices.len() as u32;
            self.map.insert(key, idx);
            self.vertices.push(PieceVertex { position: pos, normal: norm, colour, ao });
            self.ao_sums.push(ao);
            self.ao_counts.push(1);
            idx
        }
    }

    fn finish(mut self) -> (Vec<PieceVertex>, Vec<u32>) {
        for (i, v) in self.vertices.iter_mut().enumerate() {
            let count = self.ao_counts[i].max(1) as f32;
            v.ao = self.ao_sums[i] / count;
        }
        (self.vertices, self.indices)
    }
}

/// Meshes a body's clipped polyhedra (`cubes.pieces`) and exposed full interior voxels
/// (`cubes.cubes`) into an indexed body-local [`PieceLocalMesh`] with interior cell-wall culling
/// and continuous 26-neighbour fill-fraction hemisphere AO.
#[must_use]
pub fn build_piece_local_mesh(
    cubes: &BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
) -> PieceLocalMesh {
    let Some(pieces) = &cubes.pieces else {
        return PieceLocalMesh::default();
    };
    if pieces.drawn.is_empty() && cubes.cubes.is_empty() {
        return PieceLocalMesh::default();
    }

    let pitch = cubes.grid.pitch;
    let half = 0.5 * pitch;
    let inv_pitch = 1.0 / pitch;

    let mut cell_occ: HashMap<[i32; 3], CellOcc> =
        HashMap::with_capacity(pieces.drawn.len() + cubes.cubes.len());
    let mut coarse_boxes: Vec<([i32; 3], [i32; 3])> = Vec::new();
    let mut full_cells: HashMap<[i32; 3], bool> = HashMap::with_capacity(cubes.cubes.len());

    for cube in &cubes.cubes {
        let [rx, ry, rz] = morton::decode(cube.key);
        let lo = [rx as i32, ry as i32, rz as i32];
        if cube.level == 0 {
            full_cells.insert(lo, true);
            cell_occ.insert(
                lo,
                CellOcc { fill: 1.0, centroid: [lo[0] as f32 + 0.5, lo[1] as f32 + 0.5, lo[2] as f32 + 0.5] },
            );
        } else {
            let span = 1i32 << cube.level;
            coarse_boxes.push((lo, [lo[0] + span, lo[1] + span, lo[2] + span]));
        }
    }

    let mut cut_cell_index: HashMap<[i32; 3], usize> = HashMap::with_capacity(pieces.drawn.len());
    let mut wall_caps: Vec<[Vec<[[f64; 2]; 3]>; 6]> = Vec::with_capacity(pieces.drawn.len());
    let mut wall_cap_areas: Vec<[f64; 6]> = Vec::with_capacity(pieces.drawn.len());
    let mut cut_coords: Vec<[i32; 3]> = Vec::with_capacity(pieces.drawn.len());

    for (slot, &(surf_idx, value)) in pieces.drawn.iter().enumerate() {
        let surf = &pieces.surfaces[surf_idx];
        let [cx, cy, cz] = morton::decode(surf.key);
        let coord = [cx as i32, cy as i32, cz as i32];
        cut_cell_index.insert(coord, slot);
        cut_coords.push(coord);

        let mut vol6 = 0.0f64;
        let mut c_sum = Vec3::ZERO;
        let mut caps: [Vec<[[f64; 2]; 3]>; 6] = Default::default();
        let mut areas = [0.0f64; 6];
        let degen_eps = 1.0e-12 * pitch * pitch;

        for tri in &surf.triangles {
            let [p0, p1, p2] = *tri;
            let v6 = p0.dot(p1.cross(p2));
            vol6 += v6;
            c_sum = c_sum + (p0 + p1 + p2) * v6;

            let raw_n = (p1 - p0).cross(p2 - p0);
            let len = raw_n.length();
            if len > degen_eps {
                let n = raw_n * (1.0 / len);
                if let Some((face, proj)) = triangle_wall_face(tri, n, half) {
                    areas[face] += area_2d(&proj);
                    caps[face].push(proj);
                }
            }
        }

        let vol_eps = 1.0e-18 * pitch.powi(3).max(1.0e-18);
        let fill_from_tris = if vol6.abs() > vol_eps {
            ((vol6 / 6.0).abs() / pitch.powi(3)).clamp(0.0, 1.0)
        } else {
            value.clamp(0.0, 1.0)
        };
        let local_centroid = if vol6.abs() > vol_eps { c_sum * (1.0 / (4.0 * vol6)) } else { Vec3::ZERO };
        let body_centroid = surf.centre + local_centroid;
        let cell_centroid = ((body_centroid - cubes.grid.origin) * inv_pitch).to_f32();
        cell_occ.insert(coord, CellOcc { fill: fill_from_tris as f32, centroid: cell_centroid });

        wall_caps.push(caps);
        wall_cap_areas.push(areas);
    }

    let is_full_cell = |c: [i32; 3]| -> bool {
        if full_cells.contains_key(&c) {
            return true;
        }
        coarse_boxes.iter().any(|&(lo, hi)| {
            c[0] >= lo[0] && c[0] < hi[0] && c[1] >= lo[1] && c[1] < hi[1] && c[2] >= lo[2] && c[2] < hi[2]
        })
    };

    let occ_lookup = |c: [i32; 3]| -> Option<CellOcc> {
        if let Some(&occ) = cell_occ.get(&c) {
            return Some(occ);
        }
        if coarse_boxes.iter().any(|&(lo, hi)| {
            c[0] >= lo[0] && c[0] < hi[0] && c[1] >= lo[1] && c[1] < hi[1] && c[2] >= lo[2] && c[2] < hi[2]
        }) {
            return Some(CellOcc {
                fill: 1.0,
                centroid: [c[0] as f32 + 0.5, c[1] as f32 + 0.5, c[2] as f32 + 0.5],
            });
        }
        None
    };

    let mut welder = VertexWelder::new(pitch);
    let mut culled_wall_triangles = 0usize;
    let mut kept_piece_triangles = 0usize;
    let mut kept_cube_triangles = 0usize;
    let degen_eps = 1.0e-12 * pitch * pitch;

    for (slot, &(surf_idx, value)) in pieces.drawn.iter().enumerate() {
        let surf = &pieces.surfaces[surf_idx];
        let coord = cut_coords[slot];
        let rgb = crate::colour::of_value(value, range, diverging, dark);
        let hex = linear_hex(rgb);
        let colour = linear_rgba(rgb);

        for tri in &surf.triangles {
            let raw_n = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
            let len = raw_n.length();
            if len <= degen_eps {
                continue;
            }
            let n = raw_n * (1.0 / len);
            if let Some((face, proj)) = triangle_wall_face(tri, n, half) {
                let d = FACE_DIRS[face];
                let nb = [coord[0] + d[0], coord[1] + d[1], coord[2] + d[2]];
                if is_full_cell(nb) {
                    culled_wall_triangles += 1;
                    continue;
                }
                if let Some(&nb_slot) = cut_cell_index.get(&nb)
                    && wall_cap_covered(&proj, &wall_caps[nb_slot][face ^ 1], pitch * pitch)
                {
                    culled_wall_triangles += 1;
                    continue;
                }
            }

            let n_f32 = n.to_f32();
            let mut tri_idx = [0u32; 3];
            for (k, &p_local) in tri.iter().enumerate() {
                let p_body = surf.centre + p_local;
                let v_cell = ((p_body - cubes.grid.origin) * inv_pitch).to_f32();
                let ao = compute_hemisphere_ao(v_cell, n_f32, coord, &occ_lookup);
                tri_idx[k] = welder.push_vertex(p_body.to_f32(), n_f32, colour, hex, ao);
            }
            welder.indices.extend_from_slice(&tri_idx);
            kept_piece_triangles += 1;
        }
    }

    let cell_area_threshold = pitch * pitch * (1.0 - 1.0e-3);
    for cube in &cubes.cubes {
        let [rx, ry, rz] = morton::decode(cube.key);
        let span = 1i32 << cube.level;
        let rgb = cube.colour.unwrap_or_else(|| crate::colour::of_value(cube.value, range, diverging, dark));
        let hex = linear_hex(rgb);
        let colour = linear_rgba(rgb);

        for (face, &n_f32) in FACE_NORMALS_F32.iter().enumerate() {
            let axis = face / 2;
            let positive = face % 2 == 1;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let d = FACE_DIRS[face];
            let base = [rx as i32, ry as i32, rz as i32];
            let boundary_a = if positive { base[axis] + span - 1 } else { base[axis] };
            let plane_a = if positive { boundary_a + 1 } else { boundary_a };

            for iv in 0..span {
                for iu in 0..span {
                    let mut c = base;
                    c[axis] = boundary_a;
                    c[u] += iu;
                    c[v] += iv;
                    let nb = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
                    if is_full_cell(nb) {
                        culled_wall_triangles += 2;
                        continue;
                    }
                    if let Some(&nb_slot) = cut_cell_index.get(&nb)
                        && wall_cap_areas[nb_slot][face ^ 1] >= cell_area_threshold
                    {
                        culled_wall_triangles += 2;
                        continue;
                    }

                    let corner_cell = |cu: i32, cv: i32| -> [f32; 3] {
                        let mut p = [0.0f32; 3];
                        p[axis] = plane_a as f32;
                        p[u] = (c[u] + cu) as f32;
                        p[v] = (c[v] + cv) as f32;
                        p
                    };
                    let cell_to_body = |vc: [f32; 3]| -> [f32; 3] {
                        (cubes.grid.origin
                            + Vec3::new(f64::from(vc[0]), f64::from(vc[1]), f64::from(vc[2])) * pitch)
                            .to_f32()
                    };
                    let vc = [corner_cell(0, 0), corner_cell(1, 0), corner_cell(1, 1), corner_cell(0, 1)];
                    let ao = vc.map(|pt| compute_hemisphere_ao(pt, n_f32, c, &occ_lookup));
                    let vi: [u32; 4] = std::array::from_fn(|k| {
                        welder.push_vertex(cell_to_body(vc[k]), n_f32, colour, hex, ao[k])
                    });

                    let flip = ao[0] + ao[2] < ao[1] + ao[3];
                    if positive {
                        if flip {
                            welder.indices.extend_from_slice(&[vi[0], vi[1], vi[3], vi[1], vi[2], vi[3]]);
                        } else {
                            welder.indices.extend_from_slice(&[vi[0], vi[1], vi[2], vi[0], vi[2], vi[3]]);
                        }
                    } else if flip {
                        welder.indices.extend_from_slice(&[vi[0], vi[3], vi[1], vi[1], vi[3], vi[2]]);
                    } else {
                        welder.indices.extend_from_slice(&[vi[0], vi[3], vi[2], vi[0], vi[2], vi[1]]);
                    }
                    kept_cube_triangles += 2;
                }
            }
        }
    }

    let (vertices, indices) = welder.finish();
    PieceLocalMesh { vertices, indices, culled_wall_triangles, kept_piece_triangles, kept_cube_triangles }
}

struct Digest128 {
    a: u64,
    b: u64,
}

impl Digest128 {
    const fn new() -> Self {
        Self { a: 0xcbf2_9ce4_8422_2325, b: 0x9e37_79b9_7f4a_7c15 }
    }

    fn u64(&mut self, v: u64) {
        self.a = (self.a ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        let mut z = self.b.wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        z = (z ^ (z >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.b = z ^ (z >> 31);
    }

    fn f64(&mut self, v: f64) {
        self.u64(if v == 0.0 { 0 } else { v.to_bits() });
    }

    fn finish(self) -> (u64, u64) {
        (self.a, self.b)
    }
}

fn fast_body_digest(cubes: &BodyCubes, range: (f64, f64), diverging: bool, dark: bool) -> FastKey {
    let mut h = Digest128::new();
    for v in cubes.grid.origin.to_array() {
        h.f64(v);
    }
    h.f64(cubes.grid.pitch);
    h.f64(range.0);
    h.f64(range.1);
    h.u64(u64::from(diverging));
    h.u64(u64::from(dark));

    let drawn = cubes.pieces.as_ref().map_or(&[][..], |p| p.drawn.as_slice());
    h.u64(drawn.len() as u64);
    for &(idx, val) in drawn {
        h.u64(idx as u64);
        h.f64(val);
    }

    h.u64(cubes.cubes.len() as u64);
    for c in &cubes.cubes {
        h.u64((u64::from(c.key) << 32) | (u64::from(c.level) << 24) | u64::from(c.glow));
        if let Some(rgb) = c.colour {
            h.u64(u64::from(linear_hex(rgb)) | (1u64 << 32));
        } else {
            h.f64(c.value);
        }
    }
    let (hash_a, hash_b) = h.finish();
    FastKey {
        drawn_len: drawn.len(),
        cubes_len: cubes.cubes.len(),
        range_bits: [range.0.to_bits(), range.1.to_bits()],
        diverging,
        dark,
        hash_a,
        hash_b,
    }
}

fn surfaces_content_digest(surfaces: &[PieceSurface]) -> (u64, u64) {
    let mut h = Digest128::new();
    h.u64(surfaces.len() as u64);
    for s in surfaces {
        h.u64(u64::from(s.key));
        for v in s.centre.to_array() {
            h.f64(v);
        }
        h.u64(s.triangles.len() as u64);
        for tri in &s.triangles {
            for p in tri {
                for v in p.to_array() {
                    h.f64(v);
                }
            }
        }
    }
    h.finish()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FastKey {
    drawn_len: usize,
    cubes_len: usize,
    range_bits: [u64; 2],
    diverging: bool,
    dark: bool,
    hash_a: u64,
    hash_b: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FullPieceKey {
    fast: FastKey,
    surfaces_hash: (u64, u64),
}

struct CachedPieceMesh {
    surfaces_weak: Weak<Vec<PieceSurface>>,
    surfaces_ptr: usize,
    key: FullPieceKey,
    last_used: u64,
    vertex_buffer: Option<TrackedBuffer>,
    index_buffer: Option<TrackedBuffer>,
    index_count: u32,
    culled_wall_triangles: usize,
    bytes: usize,
}

/// Persistent GPU vertex/index cache and instance staging buffer for clipped polyhedra (`Pieces`).
#[derive(Default)]
pub struct PieceGpu {
    /// Resident cached piece meshes (append-only during `prepare` so batch indices stay stable).
    entries: Vec<CachedPieceMesh>,
    /// Uncached oversized meshes (> `MAX_PIECE_CACHE_BYTES`) kept only for the current frame.
    transient: Vec<CachedPieceMesh>,
    cached_bytes: usize,
    tick: u64,
    instance_buffer: Option<TrackedBuffer>,
    instance_cap_bytes: u64,
    scratch_instances: Vec<PieceInstance>,
    scratch_sorted_instances: Vec<PieceInstance>,
    scratch_batch_indices: Vec<(bool, usize, usize)>,
    stats: PieceGpuStats,
}

impl std::fmt::Debug for PieceGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PieceGpu")
            .field("entries", &self.entries.len())
            .field("cached_bytes", &self.cached_bytes)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl PieceGpu {
    /// Current cache, upload, and last-frame diagnostics.
    #[must_use]
    pub const fn stats(&self) -> PieceGpuStats {
        self.stats
    }

    /// Drops all cached GPU piece meshes and instance staging buffers.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.transient.clear();
        self.cached_bytes = 0;
        self.tick = 0;
        self.instance_buffer = None;
        self.instance_cap_bytes = 0;
        self.stats = PieceGpuStats::default();
    }

    /// Evicts least-recently-used cached entries before a frame begins so `self.entries` stays
    /// append-only during `prepare()` and recorded `(false, entry_idx)` batch indices never shift.
    fn evict_lru_before_frame(&mut self) {
        while !self.entries.is_empty()
            && (self.entries.len() > MAX_PIECE_CACHE_ENTRIES || self.cached_bytes > MAX_PIECE_CACHE_BYTES)
        {
            let Some((oldest_idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let dropped = self.entries.swap_remove(oldest_idx);
            self.cached_bytes = self.cached_bytes.saturating_sub(dropped.bytes);
        }
    }

    /// Reports resident cached piece mesh bytes into `ledger` under `"mesh_cache.pieces"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("mesh_cache.pieces", self.cached_bytes as u64, Some(MAX_PIECE_CACHE_BYTES as u64));
    }

    fn lookup_or_build(
        &mut self,
        gpu: &Gpu,
        cubes: &BodyCubes,
        range: (f64, f64),
        diverging: bool,
        dark: bool,
    ) -> Option<(bool, usize)> {
        let pieces = cubes.pieces.as_ref()?;
        let fast = fast_body_digest(cubes, range, diverging, dark);
        let ptr = Arc::as_ptr(&pieces.surfaces) as usize;

        if let Some(pos) = self.entries.iter().position(|e| {
            e.surfaces_ptr == ptr
                && e.key.fast == fast
                && e.surfaces_weak.upgrade().is_some_and(|arc| Arc::ptr_eq(&arc, &pieces.surfaces))
        }) {
            self.entries[pos].last_used = self.tick;
            self.stats.mesh_hits += 1;
            return Some((false, pos));
        }

        let surfaces_hash = surfaces_content_digest(&pieces.surfaces);
        let full_key = FullPieceKey { fast, surfaces_hash };
        if let Some(pos) = self.entries.iter().position(|e| e.key == full_key) {
            let entry = &mut self.entries[pos];
            entry.surfaces_weak = Arc::downgrade(&pieces.surfaces);
            entry.surfaces_ptr = ptr;
            entry.last_used = self.tick;
            self.stats.mesh_hits += 1;
            return Some((false, pos));
        }

        self.stats.mesh_misses += 1;
        let mesh = build_piece_local_mesh(cubes, range, diverging, dark);
        let index_count = mesh.indices.len() as u32;
        let gpu_bytes = mesh.gpu_bytes();
        let (vertex_buffer, index_buffer) = if index_count > 0 {
            cav_prof::count!(work, "gpu.buffers_created", 2);
            let vb = tracked::buffer_init(
                gpu,
                GpuMemoryKind::ChunkMeshes,
                "piece vertices",
                bytemuck::cast_slice(&mesh.vertices),
                wgpu::BufferUsages::VERTEX,
            );
            let ib = tracked::buffer_init(
                gpu,
                GpuMemoryKind::ChunkMeshes,
                "piece indices",
                bytemuck::cast_slice(&mesh.indices),
                wgpu::BufferUsages::INDEX,
            );
            self.stats.gpu_uploads += 1;
            (Some(vb), Some(ib))
        } else {
            (None, None)
        };

        let cached = CachedPieceMesh {
            surfaces_weak: Arc::downgrade(&pieces.surfaces),
            surfaces_ptr: ptr,
            key: full_key,
            last_used: self.tick,
            vertex_buffer,
            index_buffer,
            index_count,
            culled_wall_triangles: mesh.culled_wall_triangles,
            bytes: gpu_bytes,
        };
        if gpu_bytes > MAX_PIECE_CACHE_BYTES {
            self.transient.push(cached);
            self.stats.unique_meshes = self.entries.len();
            self.stats.cached_bytes = self.cached_bytes;
            return Some((true, self.transient.len() - 1));
        }

        self.cached_bytes += gpu_bytes;
        self.entries.push(cached);
        self.stats.unique_meshes = self.entries.len();
        self.stats.cached_bytes = self.cached_bytes;
        Some((false, self.entries.len() - 1))
    }

    /// Prepares persistent GPU vertex/index meshes and per-frame instance transforms for all
    /// visible bodies with `cubes.pieces.is_some()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        gpu: &Gpu,
        scene: &SceneSpec,
        voxels: Option<&VoxelFrame>,
        origin: Vec3,
        style: DrawStyle,
        highlight: Option<Target>,
        hidden: &[String],
        time: Time,
    ) -> Option<PieceDraw<'_>> {
        self.transient.clear();
        self.evict_lru_before_frame();
        self.tick = self.tick.wrapping_add(1);
        self.stats.last_frame_instances = 0;
        self.stats.last_frame_triangles = 0;
        self.stats.last_frame_culled_walls = 0;

        let filled = !matches!(style, DrawStyle::Wireframe | DrawStyle::XRay);
        let voxels = voxels.filter(|_| filled)?;
        if !voxels.bodies.iter().any(|b| b.pieces.is_some()) {
            return None;
        }

        let range = voxels.range.unwrap_or((0.0, 1.0));
        let diverging = voxels.colouring.field.diverging();
        let dark = style != DrawStyle::Paper;
        let poses = Poses::new(scene);

        self.scratch_instances.clear();
        self.scratch_batch_indices.clear();

        let mut total_tris = 0u64;
        let mut total_culled = 0u64;

        for cubes in &voxels.bodies {
            if cubes.pieces.is_none() {
                continue;
            }
            let Some(body) = scene.bodies.get(cubes.body) else { continue };
            if hidden.contains(&body.label) {
                continue;
            }
            let (from, until) = body.exists();
            if time < from || time >= until {
                continue;
            }

            let Some((is_transient, entry_idx)) = self.lookup_or_build(gpu, cubes, range, diverging, dark)
            else {
                continue;
            };
            let entry = if is_transient { &self.transient[entry_idx] } else { &self.entries[entry_idx] };
            total_culled += entry.culled_wall_triangles as u64;
            if entry.index_count == 0 {
                continue;
            }

            let pose = poses.pose(cubes.body, time);
            let pos = (cubes.at - origin).to_f32();
            let rot = [
                pose.rotation.x as f32,
                pose.rotation.y as f32,
                pose.rotation.z as f32,
                pose.rotation.w as f32,
            ];
            let selected = highlight == Some(Target::Body(cubes.body + 1));
            let flags =
                (u32::from(selected) * FLAG_SELECTED) | (u32::from(style == DrawStyle::Paper) * FLAG_PAPER);

            let inst_idx = self.scratch_instances.len();
            self.scratch_instances.push(PieceInstance {
                pos,
                cell_m: cubes.grid.pitch as f32,
                rot,
                flags,
                _pad: [0; 3],
            });
            self.scratch_batch_indices.push((is_transient, entry_idx, inst_idx));
            total_tris += u64::from(entry.index_count) / 3;
        }

        self.stats.unique_meshes = self.entries.len();
        self.stats.cached_bytes = self.cached_bytes;

        if self.scratch_instances.is_empty() {
            return None;
        }

        // Group identical cached meshes into contiguous instanced draws (preserving body order
        // within each mesh via stable sort).
        self.scratch_batch_indices.sort_by_key(|&(is_transient, entry_idx, _)| (is_transient, entry_idx));
        let already_sorted =
            self.scratch_batch_indices.iter().enumerate().all(|(i, &(_, _, src_idx))| i == src_idx);
        let upload_slice: &[PieceInstance] = if already_sorted {
            &self.scratch_instances
        } else {
            self.scratch_sorted_instances.clear();
            self.scratch_sorted_instances.extend(
                self.scratch_batch_indices.iter().map(|&(_, _, src_idx)| self.scratch_instances[src_idx]),
            );
            &self.scratch_sorted_instances
        };

        let needed_bytes = std::mem::size_of_val(upload_slice) as u64;
        if self.instance_buffer.is_none() || needed_bytes > self.instance_cap_bytes {
            let new_cap = needed_bytes.next_power_of_two().max(256);
            cav_prof::count!(work, "gpu.buffers_created", 1);
            self.instance_buffer = Some(tracked::buffer(
                gpu,
                GpuMemoryKind::Other,
                "piece instances",
                new_cap,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            ));
            self.instance_cap_bytes = new_cap;
        }
        let inst_buf = self.instance_buffer.as_ref().expect("allocated above");
        tracked::write_buffer(gpu, inst_buf, 0, bytemuck::cast_slice(upload_slice));

        let mut batches: Vec<PieceDrawBatch<'_>> = Vec::new();
        let mut cursor = 0usize;
        while cursor < self.scratch_batch_indices.len() {
            let (is_transient, entry_idx, _) = self.scratch_batch_indices[cursor];
            let mut run = 1usize;
            while cursor + run < self.scratch_batch_indices.len()
                && self.scratch_batch_indices[cursor + run].0 == is_transient
                && self.scratch_batch_indices[cursor + run].1 == entry_idx
            {
                run += 1;
            }
            let e = if is_transient { &self.transient[entry_idx] } else { &self.entries[entry_idx] };
            if let (Some(vb), Some(ib)) = (e.vertex_buffer.as_ref(), e.index_buffer.as_ref()) {
                batches.push(PieceDrawBatch {
                    vertex_buffer: vb.raw(),
                    index_buffer: ib.raw(),
                    index_count: e.index_count,
                    instance_offset_bytes: (cursor * size_of::<PieceInstance>()) as u64,
                    instance_count: run as u32,
                });
            }
            cursor += run;
        }

        self.stats.last_frame_instances = upload_slice.len();
        self.stats.last_frame_triangles = total_tris;
        self.stats.last_frame_culled_walls = total_culled;

        Some(PieceDraw { instance_buffer: inst_buf.raw(), batches, bytes_uploaded: needed_bytes })
    }
}

/// Issues indexed GPU draw calls for prepared clipped polyhedra batches inside the `"scene"` pass.
pub(crate) fn draw_piece_batches<'a>(
    pipelines: &'a crate::world::WorldPipelines,
    bg0: &'a wgpu::BindGroup,
    bg1: &'a wgpu::BindGroup,
    bg2: &'a wgpu::BindGroup,
    bg3: &'a wgpu::BindGroup,
    pass: &mut wgpu::RenderPass<'a>,
    draw: PieceDraw<'a>,
) {
    if draw.batches.is_empty() {
        return;
    }
    pass.set_pipeline(&pipelines.piece);
    pass.set_bind_group(0, bg0, &[]);
    pass.set_bind_group(1, bg1, &[]);
    pass.set_bind_group(2, bg2, &[]);
    pass.set_bind_group(3, bg3, &[]);
    for batch in draw.batches {
        let inst_end =
            batch.instance_offset_bytes + u64::from(batch.instance_count) * size_of::<PieceInstance>() as u64;
        pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, draw.instance_buffer.slice(batch.instance_offset_bytes..inst_end));
        pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..batch.index_count, 0, 0..batch.instance_count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::voxel::{Grid, cut::PieceSurface};
    use cav_sim::voxel_view::{BodyCubes, Cube, DrawnPieces};

    fn make_box_triangles(lo: [f64; 3], hi: [f64; 3]) -> Vec<[Vec3; 3]> {
        let v = |ix: usize, iy: usize, iz: usize| {
            Vec3::new(
                if ix == 0 { lo[0] } else { hi[0] },
                if iy == 0 { lo[1] } else { hi[1] },
                if iz == 0 { lo[2] } else { hi[2] },
            )
        };
        vec![
            // -X
            [v(0, 0, 0), v(0, 0, 1), v(0, 1, 1)],
            [v(0, 0, 0), v(0, 1, 1), v(0, 1, 0)],
            // +X
            [v(1, 0, 0), v(1, 1, 0), v(1, 1, 1)],
            [v(1, 0, 0), v(1, 1, 1), v(1, 0, 1)],
            // -Y
            [v(0, 0, 0), v(1, 0, 0), v(1, 0, 1)],
            [v(0, 0, 0), v(1, 0, 1), v(0, 0, 1)],
            // +Y
            [v(0, 1, 0), v(0, 1, 1), v(1, 1, 1)],
            [v(0, 1, 0), v(1, 1, 1), v(1, 1, 0)],
            // -Z
            [v(0, 0, 0), v(0, 1, 0), v(1, 1, 0)],
            [v(0, 0, 0), v(1, 1, 0), v(1, 0, 0)],
            // +Z
            [v(0, 0, 1), v(1, 0, 1), v(1, 1, 1)],
            [v(0, 0, 1), v(1, 1, 1), v(0, 1, 1)],
        ]
    }

    fn make_wedge_triangles(half: f64) -> Vec<[Vec3; 3]> {
        // Right-triangular prism occupying x + z <= 0 in [-half, +half]^3:
        // vertices at (-h, ±h, -h), (+h, ±h, -h), (-h, ±h, +h).
        let h = half;
        let p00 = Vec3::new(-h, -h, -h);
        let p10 = Vec3::new(h, -h, -h);
        let p01 = Vec3::new(-h, -h, h);
        let q00 = Vec3::new(-h, h, -h);
        let q10 = Vec3::new(h, h, -h);
        let q01 = Vec3::new(-h, h, h);
        vec![
            // -Y triangle
            [p00, p10, p01],
            // +Y triangle
            [q00, q01, q10],
            // -X wall quad
            [p00, p01, q01],
            [p00, q01, q00],
            // -Z wall quad
            [p00, q00, q10],
            [p00, q10, p10],
            // Sloped hypotenuse face (+X/+Z normal)
            [p10, q10, q01],
            [p10, q01, p01],
        ]
    }

    #[test]
    fn interior_cell_wall_culling_removes_shared_solid_and_matching_cut_walls() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let half = 0.5;
        // Two adjacent half-filled boxes (x in [0, 1], y in [0, 2], z in [0, 0.5]) sharing wall y = 1,
        // plus one full cube at [0, 0, -1] (touching z = 0? No, let's put full cube at [1, 0, 0] touching x = 1!).
        let box_tris = make_box_triangles([-half, -half, -half], [half, half, 0.0]);
        let s0 = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.5, 0.5, 0.5),
            triangles: box_tris.clone(),
        };
        let s1 = PieceSurface {
            key: morton::encode([0, 1, 0]),
            centre: Vec3::new(0.5, 1.5, 0.5),
            triangles: box_tris,
        };
        let cubes = BodyCubes {
            body: 0,
            at: Vec3::ZERO,
            grid,
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::new(vec![s0, s1]), drawn: vec![(0, 0.5), (1, 0.5)] }),
            cubes: vec![Cube {
                centre: Vec3::new(1.5, 0.5, 0.5),
                side: 1.0,
                value: 1.0,
                key: morton::encode([1, 0, 0]),
                level: 0,
                colour: None,
                glow: 0,
            }],
            cells: Vec::new(),
            cut: 0,
        };

        let mesh = build_piece_local_mesh(&cubes, (0.0, 1.0), false, true);
        // s0 has +Y wall culled against s1 (2 tris) AND +X wall culled against full cube (2 tris) = 4 culled.
        // s1 has -Y wall culled against s0 (2 tris) = 2 culled.
        // Full cube at [1,0,0] has 0 walls fully covered by s0 (s0 only covers z in [0, 0.5], half of x=1 wall!).
        assert_eq!(mesh.culled_wall_triangles, 6, "expected 6 hidden cut-cell wall triangles culled");
        assert_eq!(mesh.kept_piece_triangles, 24 - 6);
        assert_eq!(mesh.kept_cube_triangles, 12);
        // Indexed mesh reuses shared corners within each cell face (fewer vertices than 3 * indices).
        assert!(mesh.vertices.len() < mesh.indices.len(), "expected indexed vertex sharing");
    }

    #[test]
    fn interior_wall_culling_culls_full_cube_face_against_fully_capped_cut_cell() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let half = 0.5;
        // Wedge in [0, 0, 0] covers 100% of -X wall and 100% of -Z wall.
        // Place a full cube at [0, 0, 0]? No, put wedge at [1, 0, 0] and full cube at [0, 0, 0]:
        // wedge's -X wall at x=1 covers 100% of full cube's +X wall!
        let wedge = PieceSurface {
            key: morton::encode([1, 0, 0]),
            centre: Vec3::new(1.5, 0.5, 0.5),
            triangles: make_wedge_triangles(half),
        };
        let cubes = BodyCubes {
            body: 0,
            at: Vec3::ZERO,
            grid,
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::new(vec![wedge]), drawn: vec![(0, 0.5)] }),
            cubes: vec![Cube {
                centre: Vec3::new(0.5, 0.5, 0.5),
                side: 1.0,
                value: 1.0,
                key: morton::encode([0, 0, 0]),
                level: 0,
                colour: None,
                glow: 0,
            }],
            cells: Vec::new(),
            cut: 0,
        };
        let mesh = build_piece_local_mesh(&cubes, (0.0, 1.0), false, true);
        // Wedge -X wall (2 tris) culled against full cube + full cube +X wall (2 tris) culled against wedge -X cap!
        assert_eq!(mesh.culled_wall_triangles, 4);
        assert_eq!(mesh.kept_piece_triangles, 8 - 2);
        assert_eq!(mesh.kept_cube_triangles, 12 - 2);
    }

    #[test]
    fn continuous_26_neighbour_ao_darkens_creases_and_scales_with_fill_fraction() {
        let base = [0, 0, 0];
        let v_crease = [1.0, 0.5, 0.0];
        let n_slope = [std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2];

        // Open wedge (no neighbours in +X/+Z hemisphere): AO must be 0.0.
        let ao_open = compute_hemisphere_ao(v_crease, n_slope, base, &|_| None);
        assert!(ao_open <= 1.0e-6, "open sloped face must have 0 AO, got {ao_open}");

        // Flat floor below (z = -1) with no wall in front: centroids have z < 0, behind sloped face -> 0 AO.
        let ao_floor_only = compute_hemisphere_ao([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], base, &|c| {
            (c[2] < 0).then_some(CellOcc {
                fill: 1.0,
                centroid: [c[0] as f32 + 0.5, c[1] as f32 + 0.5, c[2] as f32 + 0.5],
            })
        });
        assert!(ao_floor_only <= 1.0e-6, "flat open floor must have 0 AO, got {ao_floor_only}");

        // Partial wall at x = 1, z = 0 with fill = 0.4 vs full wall fill = 1.0:
        let ao_at_fill = |fill: f32| {
            compute_hemisphere_ao(v_crease, n_slope, base, &|c| {
                (c[0] == 1 && c[2] == 0).then_some(CellOcc {
                    fill,
                    centroid: [c[0] as f32 + 0.5, c[1] as f32 + 0.5, c[2] as f32 + 0.5],
                })
            })
        };
        let ao_half = ao_at_fill(0.4);
        let ao_full = ao_at_fill(1.0);
        assert!(ao_half > 0.1, "partial-fill crease must darken, got {ao_half}");
        assert!(
            ao_full > ao_half * 1.5,
            "full-fill crease ({ao_full}) must be darker than 0.4-fill ({ao_half})"
        );

        // Crease vertex near wall must be darker than crest vertex away from wall.
        let ao_crest = compute_hemisphere_ao([0.0, 0.5, 1.0], n_slope, base, &|c| {
            (c[0] == 1 && c[2] == 0).then_some(CellOcc {
                fill: 1.0,
                centroid: [c[0] as f32 + 0.5, c[1] as f32 + 0.5, c[2] as f32 + 0.5],
            })
        });
        assert!(
            ao_full > ao_crest,
            "crease vertex ({ao_full}) must be darker than crest vertex ({ao_crest})"
        );
    }

    #[test]
    fn welded_vertices_preserve_sharp_edges_and_share_coplanar_corners() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let s0 = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.5, 0.5, 0.5),
            triangles: make_box_triangles([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        };
        let cubes = BodyCubes {
            body: 0,
            at: Vec3::ZERO,
            grid,
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::new(vec![s0]), drawn: vec![(0, 1.0)] }),
            cubes: Vec::new(),
            cells: Vec::new(),
            cut: 0,
        };
        let mesh = build_piece_local_mesh(&cubes, (0.0, 1.0), false, true);
        // 6 faces * 4 corners = 24 unique (pos, normal) vertices, 12 triangles * 3 = 36 indices.
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
    }

    #[test]
    fn piece_mesh_key_hits_on_unchanged_revision_and_misses_on_geometry_change() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 0.5, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let s0 = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.25, 0.25, 0.25),
            triangles: make_wedge_triangles(0.25),
        };
        let surfaces = Arc::new(vec![s0]);
        let cubes = BodyCubes {
            body: 0,
            at: Vec3::new(1.0, 2.0, 3.0),
            grid,
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::clone(&surfaces), drawn: vec![(0, 0.5)] }),
            cubes: Vec::new(),
            cells: Vec::new(),
            cut: 0,
        };
        let k0 = fast_body_digest(&cubes, (0.0, 1.0), false, true);
        let h0 = surfaces_content_digest(&surfaces);

        // Moving body position `cubes.at` leaves the local mesh key identical.
        let moved = BodyCubes { at: Vec3::new(50.0, -20.0, 10.0), ..cubes.clone() };
        assert_eq!(fast_body_digest(&moved, (0.0, 1.0), false, true), k0);

        // Changing piece geometry changes the content digest.
        let s_alt = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.25, 0.25, 0.25),
            triangles: make_box_triangles([-0.25, -0.25, -0.25], [0.25, 0.25, 0.0]),
        };
        let h1 = surfaces_content_digest(&[s_alt]);
        assert_ne!(h0, h1);

        // Changing fill value changes fast_body_digest.
        let recoloured =
            BodyCubes { pieces: Some(DrawnPieces { surfaces, drawn: vec![(0, 0.75)] }), ..cubes };
        assert_ne!(fast_body_digest(&recoloured, (0.0, 1.0), false, true), k0);
    }
}
