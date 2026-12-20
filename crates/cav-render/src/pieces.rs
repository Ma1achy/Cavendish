//! Clipped polyhedra (`Pieces`) Slice 1 & 2 meshing, 3-tier angular-size LOD pyramid
//! (`Exact`, `Plic`, `Coarse`) with hysteresis, zero-allocation fast clipping, continuous
//! 26-neighbour AO, persistent GPU mesh cache, and directional sun shadow map support.
//!
//! Each voxel body drawn with [`cav_sim::body_draw::BodyDraw::Pieces`] (`cubes.pieces.is_some()`)
//! is meshed in body-local coordinates into an indexed [`PieceLocalMesh`]:
//! 1. **LOD 0 (`PieceLod::Exact`):** close range (`cell_px > 2.5 px` enter, `< 2.0 px` exit) —
//!    exact clipped polyhedron per boundary cell with interior cell-wall culling and welded vertices.
//! 2. **LOD 1 (`PieceLod::Plic`):** mid range (`0.75 px <= cell_px <= 2.5 px` with hysteresis) —
//!    single-plane PLIC half-space cut per boundary cell solving exact volume preservation
//!    (`|vol - fill| < 1e-5`) via Scardovelli–Zaleski analytical inversion and stack-allocated
//!    clipping, reducing surface triangle counts by 4–10× while retaining exact cell walls and AO.
//! 3. **LOD 2 (`PieceLod::Coarse`):** far range (`cell_px < 0.75 px` enter, `> 0.90 px` exit) —
//!    `2×2×2` coarsened cell grid combining fill fractions (`>= 0.5`) with culled interior faces,
//!    26-neighbour AO, and volume-weighted colours.
//! 4. **26-neighbour continuous fill-fraction hemisphere AO** & **persistent GPU cache** keyed by
//!    `(body_key, PieceLod)` within `64 MiB` / `128` entries.

use std::mem::size_of;
use std::sync::{Arc, Weak};

use bytemuck::{Pod, Zeroable};
use cav_core::time::Time;
use cav_core::voxel::cut::PieceSurface;
use cav_core::voxel::morton;
use cav_core::{Mat4, Vec3};
use cav_gpu::{Gpu, wgpu};
use cav_sim::voxel_view::{BodyCubes, VoxelFrame};
use cav_sim::{DrawStyle, FOV_Y_DEGREES, Poses, SceneSpec, Target};

use crate::camera::Camera;
use crate::sun_shadow::PieceShadowUniform;
use crate::tracked::{self, GpuMemoryKind, TrackedBuffer, TrackedTexture};
use crate::world::{FastHashMap, FastHashSet, WorldUniform};

/// Maximum number of body-local [`PieceLocalMesh`] GPU entries kept in [`PieceGpu`].
pub const MAX_PIECE_CACHE_ENTRIES: usize = 128;

/// Maximum resident GPU+CPU byte footprint of cached piece meshes (`64 MiB`).
pub const MAX_PIECE_CACHE_BYTES: usize = 64 << 20;

/// Projected finest-cell pixel size above which a body enters [`PieceLod::Exact`].
pub const PIECE_LOD_EXACT_ENTER_PX: f64 = 2.5;
/// Projected finest-cell pixel size below which a body exits [`PieceLod::Exact`] to [`PieceLod::Plic`].
pub const PIECE_LOD_EXACT_EXIT_PX: f64 = 2.0;
/// Projected finest-cell pixel size below which a body enters [`PieceLod::Coarse`].
pub const PIECE_LOD_COARSE_ENTER_PX: f64 = 0.75;
/// Projected finest-cell pixel size above which a body exits [`PieceLod::Coarse`] to [`PieceLod::Plic`].
pub const PIECE_LOD_COARSE_EXIT_PX: f64 = 0.90;

/// Resolution (`1024 × 1024`) of the directional depth-only sun shadow map for `Pieces`.
pub const PIECE_SHADOW_MAP_SIZE: u32 = 1024;

const FLAG_SELECTED: u32 = 1;
const FLAG_PAPER: u32 = 2;

const FACE_DIRS: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

const FACE_NORMALS_F32: [[f32; 3]; 6] =
    [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];

/// Visual level-of-detail tier for a [`cav_sim::body_draw::BodyDraw::Pieces`] body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PieceLod {
    /// Close range (`cell_px > 2.5 px`): exact clipped polyhedra from `PieceSurface`.
    #[default]
    Exact = 0,
    /// Mid range (`0.75 px <= cell_px <= 2.5 px`): single-plane PLIC half-space cut per cell.
    Plic = 1,
    /// Far range (`cell_px < 0.75 px`): `2×2×2` coarsened cell grid with culled outer faces.
    Coarse = 2,
}

/// Selects the visual [`PieceLod`] for a projected finest-cell screen size `cell_px` with
/// hysteresis around the `2.5 / 2.0 px` and `0.75 / 0.90 px` thresholds to prevent flicker.
#[must_use]
pub fn select_piece_lod(prev: Option<PieceLod>, cell_px: f64) -> PieceLod {
    if !cell_px.is_finite() || cell_px <= 0.0 {
        return PieceLod::Coarse;
    }
    match prev {
        None => {
            if cell_px > PIECE_LOD_EXACT_ENTER_PX {
                PieceLod::Exact
            } else if cell_px >= PIECE_LOD_COARSE_ENTER_PX {
                PieceLod::Plic
            } else {
                PieceLod::Coarse
            }
        }
        Some(PieceLod::Exact) => {
            if cell_px < PIECE_LOD_COARSE_ENTER_PX {
                PieceLod::Coarse
            } else if cell_px < PIECE_LOD_EXACT_EXIT_PX {
                PieceLod::Plic
            } else {
                PieceLod::Exact
            }
        }
        Some(PieceLod::Plic) => {
            if cell_px > PIECE_LOD_EXACT_ENTER_PX {
                PieceLod::Exact
            } else if cell_px < PIECE_LOD_COARSE_ENTER_PX {
                PieceLod::Coarse
            } else {
                PieceLod::Plic
            }
        }
        Some(PieceLod::Coarse) => {
            if cell_px > PIECE_LOD_EXACT_ENTER_PX {
                PieceLod::Exact
            } else if cell_px > PIECE_LOD_COARSE_EXIT_PX {
                PieceLod::Plic
            } else {
                PieceLod::Coarse
            }
        }
    }
}

/// Projects one finest cell of side `pitch` (metres) on a body whose bounding sphere `(centre_rel,
/// radius)` is in camera-target-relative space to screen-space height in pixels.
#[must_use]
pub fn projected_cell_px(
    pitch: f64,
    centre_rel: Vec3,
    radius: f64,
    camera: &Camera,
    viewport_h: u32,
    ortho: bool,
) -> f64 {
    if !pitch.is_finite() || pitch <= 0.0 {
        return 0.0;
    }
    let vh = f64::from(viewport_h.max(1));
    if ortho {
        return pitch * vh / (2.0 * camera.half_height.max(1.0e-9));
    }
    let eye_dist = camera.eye.length();
    let slope = if eye_dist > 1.0e-9 {
        (camera.half_height / eye_dist).max(1.0e-9)
    } else {
        (0.5 * FOV_Y_DEGREES).to_radians().tan().max(1.0e-9)
    };
    let dist_centre = (centre_rel - camera.eye).length();
    let d_near = (dist_centre - radius.max(0.0)).max(camera.near.max(1.0e-3));
    pitch * vh / (2.0 * d_near * slope)
}

/// Computes a conservative body-local bounding sphere `(centre, radius)` for `cubes`.
#[must_use]
pub fn body_local_bounding_sphere(cubes: &BodyCubes) -> (Vec3, f64) {
    let half = 0.5 * cubes.grid.pitch.max(0.0);
    let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut any = false;

    let mut expand = |p_lo: Vec3, p_hi: Vec3| {
        any = true;
        lo = Vec3::new(lo.x.min(p_lo.x), lo.y.min(p_lo.y), lo.z.min(p_lo.z));
        hi = Vec3::new(hi.x.max(p_hi.x), hi.y.max(p_hi.y), hi.z.max(p_hi.z));
    };

    if let Some(pieces) = &cubes.pieces {
        let h = Vec3::from_array([half; 3]);
        for &(surf_idx, _) in &pieces.drawn {
            let c = pieces.surfaces[surf_idx].centre;
            expand(c - h, c + h);
        }
    }
    for cube in &cubes.cubes {
        let h = Vec3::from_array([0.5 * cube.side.max(0.0); 3]);
        expand(cube.centre - h, cube.centre + h);
    }

    if !any {
        return (Vec3::ZERO, 0.0);
    }
    let centre = (lo + hi) * 0.5;
    let radius = (hi - lo).length() * 0.5;
    (centre, radius)
}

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
    /// Cell pitch (`grid.pitch` for LOD 0/1, `2 * grid.pitch` for LOD 2) in metres.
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

/// Diagnostic cache, culling, LOD, and upload counters for [`PieceGpu`].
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
    /// Instance counts per LOD (`[Exact, Plic, Coarse]`) in the most recent frame.
    pub last_frame_lod_counts: [usize; 3],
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
    /// Union bounding sphere `(centre, radius)` in target-relative coordinates of drawn instances.
    pub(crate) bounds: Option<(Vec3, f64)>,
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

fn quantise_linear_colour_key(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 1023.0).round() as u32;
    let g = (c[1].clamp(0.0, 1.0) * 1023.0).round() as u32;
    let b = (c[2].clamp(0.0, 1.0) * 1023.0).round() as u32;
    r | (g << 10) | (b << 20)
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

fn wall_cap_covered(
    tri_2d: &[[f64; 2]; 3],
    opp_caps: &[[[f64; 2]; 3]],
    pitch2: f64,
    min_coverage: f64,
) -> bool {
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
        if covered >= tri_area * min_coverage {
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
    map: FastHashMap<WeldKey, u32>,
    vertices: Vec<PieceVertex>,
    ao_sums: Vec<f32>,
    ao_counts: Vec<u32>,
    indices: Vec<u32>,
}

impl Default for VertexWelder {
    fn default() -> Self {
        Self {
            inv_pos_step: 1.0e5,
            map: FastHashMap::default(),
            vertices: Vec::new(),
            ao_sums: Vec::new(),
            ao_counts: Vec::new(),
            indices: Vec::new(),
        }
    }
}

impl VertexWelder {
    fn reset(&mut self, pitch: f64, est_verts: usize, est_tris: usize) {
        let step = (pitch * 1.0e-5).max(1.0e-9);
        self.inv_pos_step = 1.0 / step;
        self.map.clear();
        if self.map.capacity() < est_verts {
            self.map.reserve(est_verts - self.map.capacity());
        }
        self.vertices.clear();
        if self.vertices.capacity() < est_verts {
            self.vertices.reserve(est_verts - self.vertices.capacity());
        }
        self.ao_sums.clear();
        if self.ao_sums.capacity() < est_verts {
            self.ao_sums.reserve(est_verts - self.ao_sums.capacity());
        }
        self.ao_counts.clear();
        if self.ao_counts.capacity() < est_verts {
            self.ao_counts.reserve(est_verts - self.ao_counts.capacity());
        }
        self.indices.clear();
        let est_idx = est_tris * 3;
        if self.indices.capacity() < est_idx {
            self.indices.reserve(est_idx - self.indices.capacity());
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

    fn take_mesh(&mut self) -> (Vec<PieceVertex>, Vec<u32>) {
        for (i, v) in self.vertices.iter_mut().enumerate() {
            let count = self.ao_counts[i].max(1) as f32;
            v.ao = self.ao_sums[i] / count;
        }
        let mut vertices = Vec::with_capacity(self.vertices.len());
        vertices.extend_from_slice(&self.vertices);
        let mut indices = Vec::with_capacity(self.indices.len());
        indices.extend_from_slice(&self.indices);
        (vertices, indices)
    }
}

/// Exact volume of `{u in [0, 1]^3 : a*u0 + b*u1 + c*u2 <= alpha}` for `0 <= a <= b <= c`.
fn plic_unit_volume_sorted(a: f64, b: f64, c: f64, alpha: f64) -> f64 {
    if alpha <= 0.0 || c <= 0.0 {
        return 0.0;
    }
    let s = a + b + c;
    if alpha >= s {
        return 1.0;
    }
    if alpha > 0.5 * s {
        return 1.0 - plic_unit_volume_sorted(a, b, c, s - alpha);
    }
    if b <= 1.0e-12 * c {
        return ((alpha - 0.5 * (a + b)) / c).clamp(0.0, 1.0);
    }
    if a <= 1.0e-12 * c {
        let a_eff = (alpha - 0.5 * a).max(0.0);
        if a_eff <= b {
            return (0.5 * a_eff * a_eff / (b * c)).clamp(0.0, 1.0);
        }
        return ((a_eff - 0.5 * b) / c).clamp(0.0, 1.0);
    }
    if alpha < a {
        return (alpha * alpha * alpha) / (6.0 * a * b * c);
    }
    let quad = |u: f64| -> f64 { (3.0 * u * u - 3.0 * a * u + a * a) / (6.0 * b * c) };
    let mut v = quad(alpha);
    if alpha > b {
        let db = alpha - b;
        if db >= a {
            v -= quad(db);
        } else {
            v -= (db * db * db) / (6.0 * a * b * c);
        }
    }
    if alpha > c {
        let dc = alpha - c;
        v -= (dc * dc * dc) / (6.0 * a * b * c);
    }
    v.clamp(0.0, 1.0)
}

/// Solves the exact half-space plane offset `d` such that the clipped unit box
/// `{x in [0, 1]^3 : n·x <= d}` has volume equal to `fill` within `< 1e-10` using
/// Scardovelli–Zaleski (2000) analytical reduction plus safeguarded monotone bisection.
#[must_use]
pub fn plic_plane_offset_unit(normal: Vec3, fill: f64) -> f64 {
    let len = normal.length();
    let n = if len > 1.0e-12 && len.is_finite() { normal * (1.0 / len) } else { Vec3::Z };
    let v_clamped = if fill.is_finite() { fill.clamp(0.0, 1.0) } else { 0.5 };

    let na = n.to_array();
    let neg_sum: f64 = na.iter().filter(|&&x| x < 0.0).map(|&x| -x).sum();
    let mut m = na.map(f64::abs);
    m.sort_by(f64::total_cmp);
    let (a, b, c) = (m[0], m[1], m[2]);
    let s = a + b + c;

    if v_clamped <= 0.0 {
        return -neg_sum;
    }
    if v_clamped >= 1.0 {
        return s - neg_sum;
    }

    let (target_v, flipped) = if v_clamped > 0.5 { (1.0 - v_clamped, true) } else { (v_clamped, false) };

    let mut alpha = if b <= 1.0e-12 * c {
        (target_v * c + 0.5 * (a + b)).clamp(0.0, 0.5 * s)
    } else if a <= 1.0e-12 * c {
        let v_b = 0.5 * b / c;
        let a0 = if target_v <= v_b { (2.0 * b * c * target_v).sqrt() } else { target_v * c + 0.5 * b };
        (a0 + 0.5 * a).clamp(0.0, 0.5 * s)
    } else {
        let v_a = (a * a) / (6.0 * b * c);
        let v_b = (3.0 * b * b - 3.0 * a * b + a * a) / (6.0 * b * c);
        if target_v <= v_a {
            (6.0 * a * b * c * target_v).cbrt()
        } else if target_v <= v_b {
            0.5 * a + (2.0 * b * c * target_v - (a * a) / 12.0).max(0.0).sqrt()
        } else if a + b <= c && target_v >= (a + b) / (2.0 * c) && target_v <= (c - 0.5 * (a + b)) / c {
            target_v * c + 0.5 * (a + b)
        } else {
            let mut lo = b;
            let mut hi = 0.5 * s;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if plic_unit_volume_sorted(a, b, c, mid) < target_v {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }
    };

    if flipped {
        alpha = s - alpha;
    }
    alpha - neg_sum
}

/// Stack-allocated polygon on a unit-cube face or PLIC cut plane.
#[derive(Clone, Copy, Debug)]
struct StackPoly<const N: usize> {
    pts: [Vec3; N],
    len: usize,
}

impl<const N: usize> StackPoly<N> {
    fn clip_half_space(&mut self, normal: Vec3, offset: f64, eps: f64) {
        if self.len < 3 {
            self.len = 0;
            return;
        }
        let mut next = [Vec3::ZERO; N];
        let mut next_len = 0usize;
        let mut prev = self.pts[self.len - 1];
        let mut prev_sd = offset - normal.dot(prev);

        for &curr in self.pts.iter().take(self.len) {
            let curr_sd = offset - normal.dot(curr);
            if curr_sd >= -eps {
                if prev_sd < -eps {
                    let denom = prev_sd - curr_sd;
                    let t = if denom.abs() > 1.0e-18 { (prev_sd / denom).clamp(0.0, 1.0) } else { 0.0 };
                    debug_assert!(next_len < N, "StackPoly vertex capacity exceeded");
                    if next_len < N {
                        next[next_len] = prev + (curr - prev) * t;
                        next_len += 1;
                    }
                }
                debug_assert!(next_len < N, "StackPoly vertex capacity exceeded");
                if next_len < N {
                    next[next_len] = curr;
                    next_len += 1;
                }
            } else if prev_sd >= -eps {
                let denom = prev_sd - curr_sd;
                let t = if denom.abs() > 1.0e-18 { (prev_sd / denom).clamp(0.0, 1.0) } else { 0.0 };
                debug_assert!(next_len < N, "StackPoly vertex capacity exceeded");
                if next_len < N {
                    next[next_len] = prev + (curr - prev) * t;
                    next_len += 1;
                }
            }
            prev = curr;
            prev_sd = curr_sd;
        }
        self.pts = next;
        self.len = next_len;
    }

    fn dedup_collinear_tiny(&mut self, min_dist_sq: f64) {
        if self.len < 3 {
            self.len = 0;
            return;
        }
        let mut write = 0usize;
        for i in 0..self.len {
            let p = self.pts[i];
            let d = if write == 0 { Vec3::ZERO } else { p - self.pts[write - 1] };
            if write == 0 || d.dot(d) > min_dist_sq {
                self.pts[write] = p;
                write += 1;
            }
        }
        while write >= 3 {
            let d = self.pts[write - 1] - self.pts[0];
            if d.dot(d) > min_dist_sq {
                break;
            }
            write -= 1;
        }
        self.len = if write >= 3 { write } else { 0 };
    }
}

/// Stack-allocated output of clipping `[0, 1]^3` against `{x : n·x <= d}`:
/// one planar cut polygon (up to 6 vertices) and up to 6 clipped box faces (up to 5 vertices each).
#[derive(Clone, Copy, Debug)]
pub struct PlicUnitCell {
    /// Cut polygon vertices on `n·x = d` in CCW outward order (`cut_len` in `0..=6`).
    pub cut_poly: [Vec3; 12],
    /// Number of valid vertices in [`Self::cut_poly`].
    pub cut_len: usize,
    /// Outward unit normal of the PLIC cut plane.
    pub cut_normal: Vec3,
    /// Clipped box face polygons on the 6 cube faces (`face_lens[f]` in `0..=5`).
    pub face_polys: [[Vec3; 6]; 6],
    /// Vertex counts for each of the 6 clipped box faces.
    pub face_lens: [usize; 6],
}

/// Clips the unit cube `[0, 1]^3` against the half-space `{x : normal·x <= d}` using purely
/// stack-allocated fixed-size buffers (`0` heap allocations).
#[must_use]
pub fn clip_unit_cube_plic(normal: Vec3, d: f64) -> PlicUnitCell {
    let len = normal.length();
    let n = if len > 1.0e-12 && len.is_finite() { normal * (1.0 / len) } else { Vec3::Z };

    // Build orthonormal tangent basis `(t1, t2)` so `t1 × t2 = n` (CCW viewed from `+n`).
    let na = n.to_array();
    let ref_axis = if na[0].abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let t1 = ref_axis.cross(n).normalised();
    let t2 = n.cross(t1).normalised();
    let half_pt = Vec3::from_array([0.5; 3]);
    let centre_proj = half_pt + n * (d - n.dot(half_pt));
    let r = 2.0;

    let mut cut = StackPoly::<12> {
        pts: [
            centre_proj - t1 * r - t2 * r,
            centre_proj + t1 * r - t2 * r,
            centre_proj + t1 * r + t2 * r,
            centre_proj - t1 * r + t2 * r,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
        ],
        len: 4,
    };
    let eps = 1.0e-11;
    cut.clip_half_space(Vec3::new(-1.0, 0.0, 0.0), 0.0, eps); // x >= 0
    cut.clip_half_space(Vec3::new(1.0, 0.0, 0.0), 1.0, eps); // x <= 1
    cut.clip_half_space(Vec3::new(0.0, -1.0, 0.0), 0.0, eps); // y >= 0
    cut.clip_half_space(Vec3::new(0.0, 1.0, 0.0), 1.0, eps); // y <= 1
    cut.clip_half_space(Vec3::new(0.0, 0.0, -1.0), 0.0, eps); // z >= 0
    cut.clip_half_space(Vec3::new(0.0, 0.0, 1.0), 1.0, eps); // z <= 1
    cut.dedup_collinear_tiny(1.0e-16);

    let mut face_polys = [[Vec3::ZERO; 6]; 6];
    let mut face_lens = [0usize; 6];
    for face in 0..6usize {
        let axis = face / 2;
        let positive = face % 2 == 1;
        let plane = if positive { 1.0 } else { 0.0 };
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let corner = |cu: f64, cv: f64| -> Vec3 {
            let mut arr = [0.0f64; 3];
            arr[axis] = plane;
            arr[u] = cu;
            arr[v] = cv;
            Vec3::from_array(arr)
        };
        let quad = if positive {
            [corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0)]
        } else {
            [corner(0.0, 0.0), corner(0.0, 1.0), corner(1.0, 1.0), corner(1.0, 0.0)]
        };
        let mut fp =
            StackPoly::<6> { pts: [quad[0], quad[1], quad[2], quad[3], Vec3::ZERO, Vec3::ZERO], len: 4 };
        fp.clip_half_space(n, d, eps);
        fp.dedup_collinear_tiny(1.0e-16);
        face_polys[face] = fp.pts;
        face_lens[face] = fp.len;
    }

    PlicUnitCell { cut_poly: cut.pts, cut_len: cut.len, cut_normal: n, face_polys, face_lens }
}

struct CoarseCellAccum {
    fill_sum: f64,
    colour_sum: [f64; 3],
    weight_sum: f64,
    centroid_sum: [f64; 3],
}

type CoarseSolidBox = ([i32; 3], [i32; 3], [f32; 4], u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BoundsCacheKey {
    surfaces_ptr: usize,
    drawn_len: usize,
    cubes_len: usize,
    geom_hash: (u64, u64),
}
type BoundsCacheEntry = (Weak<Vec<PieceSurface>>, (Vec3, f64));

/// Reusable scratch buffers for zero-per-cell-allocation meshing across all three [`PieceLod`] tiers.
#[derive(Default)]
struct PieceMesherScratch {
    cell_occ: FastHashMap<[i32; 3], CellOcc>,
    full_cells: FastHashSet<[i32; 3]>,
    coarse_boxes: Vec<([i32; 3], [i32; 3])>,
    cut_cell_index: FastHashMap<[i32; 3], usize>,
    cut_coords: Vec<[i32; 3]>,
    wall_cap_tris: Vec<[[f64; 2]; 3]>,
    wall_cap_ranges: Vec<[(u32, u16); 6]>,
    wall_cap_areas: Vec<[f64; 6]>,
    plic_cells: Vec<(PlicUnitCell, f64, [u8; 3])>,
    coarse_accum: FastHashMap<[i32; 3], CoarseCellAccum>,
    coarse_solid: FastHashSet<[i32; 3]>,
    coarse_solid_boxes: Vec<CoarseSolidBox>,
    welder: VertexWelder,
}

impl PieceMesherScratch {
    fn clear_common(&mut self, pitch: f64, est_cells: usize, est_tris: usize) {
        self.cell_occ.clear();
        self.full_cells.clear();
        self.coarse_boxes.clear();
        self.cut_cell_index.clear();
        self.cut_coords.clear();
        self.wall_cap_tris.clear();
        self.wall_cap_ranges.clear();
        self.wall_cap_areas.clear();
        self.plic_cells.clear();
        self.coarse_accum.clear();
        self.coarse_solid.clear();
        self.coarse_solid_boxes.clear();
        self.welder.reset(pitch, est_cells * 6, est_tris);
    }
}

#[inline]
fn is_full_cell(
    c: [i32; 3],
    full_cells: &FastHashSet<[i32; 3]>,
    coarse_boxes: &[([i32; 3], [i32; 3])],
) -> bool {
    if full_cells.contains(&c) {
        return true;
    }
    coarse_boxes.iter().any(|&(lo, hi)| {
        c[0] >= lo[0] && c[0] < hi[0] && c[1] >= lo[1] && c[1] < hi[1] && c[2] >= lo[2] && c[2] < hi[2]
    })
}

#[inline]
fn occ_lookup(
    c: [i32; 3],
    cell_occ: &FastHashMap<[i32; 3], CellOcc>,
    coarse_boxes: &[([i32; 3], [i32; 3])],
) -> Option<CellOcc> {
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
}

fn populate_cubes_occupancy(cubes: &BodyCubes, scratch: &mut PieceMesherScratch) {
    for cube in &cubes.cubes {
        let [rx, ry, rz] = morton::decode(cube.key);
        let lo = [rx as i32, ry as i32, rz as i32];
        if cube.level == 0 {
            scratch.full_cells.insert(lo);
            scratch.cell_occ.insert(
                lo,
                CellOcc { fill: 1.0, centroid: [lo[0] as f32 + 0.5, lo[1] as f32 + 0.5, lo[2] as f32 + 0.5] },
            );
        } else {
            let span = 1i32 << cube.level;
            scratch.coarse_boxes.push((lo, [lo[0] + span, lo[1] + span, lo[2] + span]));
        }
    }
}

fn emit_exposed_full_cubes(
    cubes: &BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
    cell_area_threshold: f64,
    scratch: &mut PieceMesherScratch,
) -> (usize, usize) {
    let pitch = cubes.grid.pitch;
    let mut culled = 0usize;
    let mut kept = 0usize;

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
                    if is_full_cell(nb, &scratch.full_cells, &scratch.coarse_boxes) {
                        culled += 2;
                        continue;
                    }
                    if let Some(&nb_slot) = scratch.cut_cell_index.get(&nb)
                        && scratch.wall_cap_areas[nb_slot][face ^ 1] >= cell_area_threshold
                    {
                        culled += 2;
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
                    let ao = vc.map(|pt| {
                        compute_hemisphere_ao(pt, n_f32, c, &|q| {
                            occ_lookup(q, &scratch.cell_occ, &scratch.coarse_boxes)
                        })
                    });
                    let vi: [u32; 4] = std::array::from_fn(|k| {
                        scratch.welder.push_vertex(cell_to_body(vc[k]), n_f32, colour, hex, ao[k])
                    });

                    let flip = ao[0] + ao[2] < ao[1] + ao[3];
                    if positive {
                        if flip {
                            scratch
                                .welder
                                .indices
                                .extend_from_slice(&[vi[0], vi[1], vi[3], vi[1], vi[2], vi[3]]);
                        } else {
                            scratch
                                .welder
                                .indices
                                .extend_from_slice(&[vi[0], vi[1], vi[2], vi[0], vi[2], vi[3]]);
                        }
                    } else if flip {
                        scratch.welder.indices.extend_from_slice(&[vi[0], vi[3], vi[1], vi[1], vi[3], vi[2]]);
                    } else {
                        scratch.welder.indices.extend_from_slice(&[vi[0], vi[3], vi[2], vi[0], vi[2], vi[1]]);
                    }
                    kept += 2;
                }
            }
        }
    }
    (culled, kept)
}

fn build_exact_mesh_into(
    cubes: &BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
    scratch: &mut PieceMesherScratch,
) -> PieceLocalMesh {
    let Some(pieces) = &cubes.pieces else {
        return PieceLocalMesh::default();
    };
    let pitch = cubes.grid.pitch;
    let half = 0.5 * pitch;
    let inv_pitch = 1.0 / pitch;
    let est_cells = pieces.drawn.len() + cubes.cubes.len();
    let est_tris = pieces.drawn.len() * 12 + cubes.cubes.len() * 4;
    scratch.clear_common(pitch, est_cells, est_tris);
    scratch.cell_occ.reserve(est_cells);
    scratch.full_cells.reserve(cubes.cubes.len());
    scratch.cut_cell_index.reserve(pieces.drawn.len());
    scratch.cut_coords.reserve(pieces.drawn.len());
    scratch.wall_cap_ranges.reserve(pieces.drawn.len());
    scratch.wall_cap_areas.reserve(pieces.drawn.len());
    scratch.wall_cap_tris.reserve(pieces.drawn.len() * 6);

    populate_cubes_occupancy(cubes, scratch);

    let degen_eps = 1.0e-12 * pitch * pitch;
    let vol_eps = 1.0e-18 * pitch.powi(3).max(1.0e-18);

    for (slot, &(surf_idx, value)) in pieces.drawn.iter().enumerate() {
        let surf = &pieces.surfaces[surf_idx];
        let [cx, cy, cz] = morton::decode(surf.key);
        let coord = [cx as i32, cy as i32, cz as i32];
        scratch.cut_cell_index.insert(coord, slot);
        scratch.cut_coords.push(coord);

        let mut vol6 = 0.0f64;
        let mut c_sum = Vec3::ZERO;
        let mut areas = [0.0f64; 6];
        let mut face_projs: [[[[f64; 2]; 3]; 16]; 6] = [[[[0.0; 2]; 3]; 16]; 6];
        let mut face_overflow: [Vec<[[f64; 2]; 3]>; 6] = Default::default();
        let mut face_counts = [0usize; 6];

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
                    let cnt = face_counts[face];
                    if cnt < 16 {
                        face_projs[face][cnt] = proj;
                    } else {
                        face_overflow[face].push(proj);
                    }
                    face_counts[face] = cnt + 1;
                }
            }
        }

        let mut ranges = [(0u32, 0u16); 6];
        for face in 0..6usize {
            let start = scratch.wall_cap_tris.len() as u32;
            let total = face_counts[face];
            let inline_n = total.min(16);
            scratch.wall_cap_tris.extend_from_slice(&face_projs[face][..inline_n]);
            if total > 16 {
                scratch.wall_cap_tris.extend_from_slice(&face_overflow[face]);
            }
            ranges[face] = (start, total.min(usize::from(u16::MAX)) as u16);
        }
        scratch.wall_cap_ranges.push(ranges);
        scratch.wall_cap_areas.push(areas);

        let fill_from_tris = if vol6.abs() > vol_eps {
            ((vol6 / 6.0).abs() / pitch.powi(3)).clamp(0.0, 1.0)
        } else {
            value.clamp(0.0, 1.0)
        };
        let local_centroid = if vol6.abs() > vol_eps { c_sum * (1.0 / (4.0 * vol6)) } else { Vec3::ZERO };
        let body_centroid = surf.centre + local_centroid;
        let cell_centroid = ((body_centroid - cubes.grid.origin) * inv_pitch).to_f32();
        scratch.cell_occ.insert(coord, CellOcc { fill: fill_from_tris as f32, centroid: cell_centroid });
    }

    let mut culled_wall_triangles = 0usize;
    let mut kept_piece_triangles = 0usize;

    for (slot, &(surf_idx, value)) in pieces.drawn.iter().enumerate() {
        let surf = &pieces.surfaces[surf_idx];
        let coord = scratch.cut_coords[slot];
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
                if is_full_cell(nb, &scratch.full_cells, &scratch.coarse_boxes) {
                    culled_wall_triangles += 1;
                    continue;
                }
                if let Some(&nb_slot) = scratch.cut_cell_index.get(&nb) {
                    let (start, cnt) = scratch.wall_cap_ranges[nb_slot][face ^ 1];
                    let opp = &scratch.wall_cap_tris[start as usize..start as usize + usize::from(cnt)];
                    if wall_cap_covered(&proj, opp, pitch * pitch, 1.0 - 1.0e-3) {
                        culled_wall_triangles += 1;
                        continue;
                    }
                }
            }

            let n_f32 = n.to_f32();
            let mut tri_idx = [0u32; 3];
            for (k, &p_local) in tri.iter().enumerate() {
                let p_body = surf.centre + p_local;
                let v_cell = ((p_body - cubes.grid.origin) * inv_pitch).to_f32();
                let ao = compute_hemisphere_ao(v_cell, n_f32, coord, &|q| {
                    occ_lookup(q, &scratch.cell_occ, &scratch.coarse_boxes)
                });
                tri_idx[k] = scratch.welder.push_vertex(p_body.to_f32(), n_f32, colour, hex, ao);
            }
            scratch.welder.indices.extend_from_slice(&tri_idx);
            kept_piece_triangles += 1;
        }
    }

    let (culled_cubes, kept_cube_triangles) =
        emit_exposed_full_cubes(cubes, range, diverging, dark, pitch * pitch * (1.0 - 1.0e-3), scratch);
    culled_wall_triangles += culled_cubes;

    let (vertices, indices) = scratch.welder.take_mesh();
    PieceLocalMesh { vertices, indices, culled_wall_triangles, kept_piece_triangles, kept_cube_triangles }
}

fn build_plic_mesh_into(
    cubes: &BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
    scratch: &mut PieceMesherScratch,
) -> PieceLocalMesh {
    let Some(pieces) = &cubes.pieces else {
        return PieceLocalMesh::default();
    };
    let pitch = cubes.grid.pitch;
    let half = 0.5 * pitch;
    let inv_pitch = 1.0 / pitch;
    let est_cells = pieces.drawn.len() + cubes.cubes.len();
    let est_tris = pieces.drawn.len() * 4 + cubes.cubes.len() * 4;
    scratch.clear_common(pitch, est_cells, est_tris);
    scratch.cell_occ.reserve(est_cells);
    scratch.full_cells.reserve(cubes.cubes.len());
    scratch.cut_cell_index.reserve(pieces.drawn.len());
    scratch.cut_coords.reserve(pieces.drawn.len());
    scratch.wall_cap_ranges.reserve(pieces.drawn.len());
    scratch.wall_cap_areas.reserve(pieces.drawn.len());
    scratch.wall_cap_tris.reserve(pieces.drawn.len() * 6);
    scratch.plic_cells.reserve(pieces.drawn.len());

    populate_cubes_occupancy(cubes, scratch);

    let degen_eps = 1.0e-12 * pitch * pitch;
    let vol_eps = 1.0e-18 * pitch.powi(3).max(1.0e-18);

    for (slot, &(surf_idx, value)) in pieces.drawn.iter().enumerate() {
        let surf = &pieces.surfaces[surf_idx];
        let [cx, cy, cz] = morton::decode(surf.key);
        let coord = [cx as i32, cy as i32, cz as i32];
        scratch.cut_cell_index.insert(coord, slot);
        scratch.cut_coords.push(coord);

        let mut vol6 = 0.0f64;
        let mut c_sum = Vec3::ZERO;
        let mut surf_n_sum = Vec3::ZERO;

        for tri in &surf.triangles {
            let [p0, p1, p2] = *tri;
            let v6 = p0.dot(p1.cross(p2));
            vol6 += v6;
            c_sum = c_sum + (p0 + p1 + p2) * v6;

            let raw_n = (p1 - p0).cross(p2 - p0);
            let len = raw_n.length();
            if len > degen_eps {
                let n = raw_n * (1.0 / len);
                if triangle_wall_face(tri, n, half).is_none() {
                    surf_n_sum = surf_n_sum + raw_n;
                }
            }
        }

        let fill = if vol6.abs() > vol_eps {
            ((vol6 / 6.0).abs() / pitch.powi(3)).clamp(0.0, 1.0)
        } else {
            value.clamp(0.0, 1.0)
        };
        let local_centroid = if vol6.abs() > vol_eps { c_sum * (1.0 / (4.0 * vol6)) } else { Vec3::ZERO };
        let body_centroid = surf.centre + local_centroid;
        let cell_centroid = ((body_centroid - cubes.grid.origin) * inv_pitch).to_f32();
        scratch.cell_occ.insert(coord, CellOcc { fill: fill as f32, centroid: cell_centroid });

        // Area-weighted outward unit normal from interior surface triangles, falling back to
        // centroid-offset normal (from matter centroid toward cell centre) if degenerate.
        let n_unit = if surf_n_sum.length() > degen_eps {
            surf_n_sum.normalised()
        } else if local_centroid.length() > 1.0e-9 * pitch {
            (-local_centroid).normalised()
        } else {
            Vec3::Z
        };

        let plic = if fill >= 1.0 - 1.0e-6 {
            clip_unit_cube_plic(n_unit, 2.0) // Keep full cube faces, emit no duplicate cut polygon.
        } else if fill <= 1.0e-6 {
            PlicUnitCell {
                cut_poly: [Vec3::ZERO; 12],
                cut_len: 0,
                cut_normal: n_unit,
                face_polys: [[Vec3::ZERO; 6]; 6],
                face_lens: [0; 6],
            }
        } else {
            let d = plic_plane_offset_unit(n_unit, fill);
            clip_unit_cube_plic(n_unit, d)
        };

        let mut areas = [0.0f64; 6];
        let mut ranges = [(0u32, 0u16); 6];
        for face in 0..6usize {
            let flen = plic.face_lens[face];
            let start = scratch.wall_cap_tris.len() as u32;
            if flen >= 3 {
                let axis = face / 2;
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let p0 = plic.face_polys[face][0].to_array();
                let uv0 = [p0[u], p0[v]];
                for k in 1..(flen - 1) {
                    let p1 = plic.face_polys[face][k].to_array();
                    let p2 = plic.face_polys[face][k + 1].to_array();
                    let tri2d = [uv0, [p1[u], p1[v]], [p2[u], p2[v]]];
                    areas[face] += area_2d(&tri2d);
                    scratch.wall_cap_tris.push(tri2d);
                }
            }
            let tri_cnt = flen.saturating_sub(2) as u16;
            ranges[face] = (start, tri_cnt);
        }
        scratch.wall_cap_ranges.push(ranges);
        scratch.wall_cap_areas.push(areas);

        let rgb = crate::colour::of_value(value, range, diverging, dark);
        scratch.plic_cells.push((plic, fill, rgb));
    }

    let mut culled_wall_triangles = 0usize;
    let mut kept_piece_triangles = 0usize;

    for slot in 0..scratch.plic_cells.len() {
        let coord = scratch.cut_coords[slot];
        let (plic, fill, rgb) = scratch.plic_cells[slot];
        if fill <= 1.0e-6 {
            continue;
        }
        let hex = linear_hex(rgb);
        let colour = linear_rgba(rgb);
        let cell_base = Vec3::new(coord[0] as f64, coord[1] as f64, coord[2] as f64);

        // Emit the single planar PLIC cut polygon (3..6 vertices -> 1..4 triangles).
        if plic.cut_len >= 3 {
            let n_f32 = plic.cut_normal.to_f32();
            let mut v_idx = [0u32; 12];
            for k in 0..plic.cut_len {
                let u = plic.cut_poly[k];
                let vc = (cell_base + u).to_f32();
                let p_body = (cubes.grid.origin + (cell_base + u) * pitch).to_f32();
                let ao = compute_hemisphere_ao(vc, n_f32, coord, &|q| {
                    occ_lookup(q, &scratch.cell_occ, &scratch.coarse_boxes)
                });
                v_idx[k] = scratch.welder.push_vertex(p_body, n_f32, colour, hex, ao);
            }
            for k in 1..(plic.cut_len - 1) {
                scratch.welder.indices.extend_from_slice(&[v_idx[0], v_idx[k], v_idx[k + 1]]);
                kept_piece_triangles += 1;
            }
        }

        // Emit exposed clipped exterior box faces (respecting interior wall culling).
        for face in 0..6usize {
            let flen = plic.face_lens[face];
            if flen < 3 {
                continue;
            }
            let d = FACE_DIRS[face];
            let nb = [coord[0] + d[0], coord[1] + d[1], coord[2] + d[2]];
            if is_full_cell(nb, &scratch.full_cells, &scratch.coarse_boxes) {
                culled_wall_triangles += flen - 2;
                continue;
            }

            let axis = face / 2;
            let (u_ax, v_ax) = ((axis + 1) % 3, (axis + 2) % 3);
            let n_f32 = FACE_NORMALS_F32[face];
            let opp_slice = scratch.cut_cell_index.get(&nb).map(|&nb_slot| {
                let (s, c) = scratch.wall_cap_ranges[nb_slot][face ^ 1];
                (s as usize, s as usize + usize::from(c))
            });

            let mut v_idx = [u32::MAX; 6];
            for k in 1..(flen - 1) {
                let tri_u =
                    [plic.face_polys[face][0], plic.face_polys[face][k], plic.face_polys[face][k + 1]];
                if let Some((s, e)) = opp_slice {
                    let tri2d = tri_u.map(|p| {
                        let a = p.to_array();
                        [a[u_ax], a[v_ax]]
                    });
                    if wall_cap_covered(&tri2d, &scratch.wall_cap_tris[s..e], 1.0, 1.0 - 1.0e-3) {
                        culled_wall_triangles += 1;
                        continue;
                    }
                }
                let verts = [0usize, k, k + 1];
                let mut tri_idx = [0u32; 3];
                for (slot_i, &vi) in verts.iter().enumerate() {
                    if v_idx[vi] == u32::MAX {
                        let u = plic.face_polys[face][vi];
                        let vc = (cell_base + u).to_f32();
                        let p_body = (cubes.grid.origin + (cell_base + u) * pitch).to_f32();
                        let ao = compute_hemisphere_ao(vc, n_f32, coord, &|q| {
                            occ_lookup(q, &scratch.cell_occ, &scratch.coarse_boxes)
                        });
                        v_idx[vi] = scratch.welder.push_vertex(p_body, n_f32, colour, hex, ao);
                    }
                    tri_idx[slot_i] = v_idx[vi];
                }
                scratch.welder.indices.extend_from_slice(&tri_idx);
                kept_piece_triangles += 1;
            }
        }
    }

    // Full-cube exterior faces cull against PLIC cut-cell wall cap areas (unit-cell area = 1.0).
    let (culled_cubes, kept_cube_triangles) =
        emit_exposed_full_cubes(cubes, range, diverging, dark, 1.0 - 1.0e-3, scratch);
    culled_wall_triangles += culled_cubes;

    let (vertices, indices) = scratch.welder.take_mesh();
    PieceLocalMesh { vertices, indices, culled_wall_triangles, kept_piece_triangles, kept_cube_triangles }
}

fn build_coarse_mesh_into(
    cubes: &BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
    scratch: &mut PieceMesherScratch,
) -> PieceLocalMesh {
    let pitch = cubes.grid.pitch;
    let coarse_pitch = 2.0 * pitch;
    let inv_coarse_pitch = 1.0 / coarse_pitch;
    let drawn_len = cubes.pieces.as_ref().map_or(0, |p| p.drawn.len());
    let est_coarse = (drawn_len + cubes.cubes.len()).max(8);
    scratch.clear_common(coarse_pitch, est_coarse, est_coarse * 4);
    scratch.coarse_accum.reserve(est_coarse);

    let add_sample = |map: &mut FastHashMap<[i32; 3], CoarseCellAccum>,
                      bc: [i32; 3],
                      fill: f64,
                      lin: [f32; 4],
                      centroid_c: [f64; 3]| {
        let entry = map.entry(bc).or_insert(CoarseCellAccum {
            fill_sum: 0.0,
            colour_sum: [0.0; 3],
            weight_sum: 0.0,
            centroid_sum: [0.0; 3],
        });
        entry.fill_sum += fill;
        entry.colour_sum[0] += f64::from(lin[0]) * fill;
        entry.colour_sum[1] += f64::from(lin[1]) * fill;
        entry.colour_sum[2] += f64::from(lin[2]) * fill;
        entry.weight_sum += fill;
        entry.centroid_sum[0] += centroid_c[0] * fill;
        entry.centroid_sum[1] += centroid_c[1] * fill;
        entry.centroid_sum[2] += centroid_c[2] * fill;
    };

    if let Some(pieces) = &cubes.pieces {
        let vol_eps = 1.0e-18 * pitch.powi(3).max(1.0e-18);
        for &(surf_idx, value) in &pieces.drawn {
            let surf = &pieces.surfaces[surf_idx];
            let [cx, cy, cz] = morton::decode(surf.key);
            let coord = [cx as i32, cy as i32, cz as i32];
            let bc = [coord[0].div_euclid(2), coord[1].div_euclid(2), coord[2].div_euclid(2)];

            let mut vol6 = 0.0f64;
            let mut c_sum = Vec3::ZERO;
            for tri in &surf.triangles {
                let [p0, p1, p2] = *tri;
                let v6 = p0.dot(p1.cross(p2));
                vol6 += v6;
                c_sum = c_sum + (p0 + p1 + p2) * v6;
            }
            let fill = if vol6.abs() > vol_eps {
                ((vol6 / 6.0).abs() / pitch.powi(3)).clamp(0.0, 1.0)
            } else {
                value.clamp(0.0, 1.0)
            };
            let local_centroid = if vol6.abs() > vol_eps { c_sum * (1.0 / (4.0 * vol6)) } else { Vec3::ZERO };
            let body_centroid = surf.centre + local_centroid;
            let coarse_centroid = ((body_centroid - cubes.grid.origin) * inv_coarse_pitch).to_array();
            if fill > 0.0 {
                let lin = linear_rgba(crate::colour::of_value(value, range, diverging, dark));
                add_sample(&mut scratch.coarse_accum, bc, fill, lin, coarse_centroid);
            }
        }
    }

    for cube in &cubes.cubes {
        let [rx, ry, rz] = morton::decode(cube.key);
        let lo = [rx as i32, ry as i32, rz as i32];
        let rgb = cube.colour.unwrap_or_else(|| crate::colour::of_value(cube.value, range, diverging, dark));
        let lin = linear_rgba(rgb);
        let hex = quantise_linear_colour_key(lin);

        if cube.level == 0 {
            let bc = [lo[0].div_euclid(2), lo[1].div_euclid(2), lo[2].div_euclid(2)];
            let cc = [0.5 * (lo[0] as f64 + 0.5), 0.5 * (lo[1] as f64 + 0.5), 0.5 * (lo[2] as f64 + 0.5)];
            add_sample(&mut scratch.coarse_accum, bc, 1.0, lin, cc);
        } else {
            let span = 1i32 << cube.level;
            let aligned = (lo[0] & 1 == 0) && (lo[1] & 1 == 0) && (lo[2] & 1 == 0);
            if aligned && cube.level >= 2 {
                let c_lo = [lo[0] >> 1, lo[1] >> 1, lo[2] >> 1];
                let c_span = span >> 1;
                let c_hi = [c_lo[0] + c_span, c_lo[1] + c_span, c_lo[2] + c_span];
                scratch.coarse_boxes.push((c_lo, c_hi));
                scratch.coarse_solid_boxes.push((c_lo, c_hi, lin, hex));
            } else if aligned && cube.level == 1 {
                let bc = [lo[0] >> 1, lo[1] >> 1, lo[2] >> 1];
                let cc = [bc[0] as f64 + 0.5, bc[1] as f64 + 0.5, bc[2] as f64 + 0.5];
                add_sample(&mut scratch.coarse_accum, bc, 8.0, lin, cc);
            } else {
                let b_lo = [lo[0].div_euclid(2), lo[1].div_euclid(2), lo[2].div_euclid(2)];
                let b_hi = [
                    (lo[0] + span - 1).div_euclid(2),
                    (lo[1] + span - 1).div_euclid(2),
                    (lo[2] + span - 1).div_euclid(2),
                ];
                for bz in b_lo[2]..=b_hi[2] {
                    for by in b_lo[1]..=b_hi[1] {
                        for bx in b_lo[0]..=b_hi[0] {
                            let ox = ((bx * 2 + 2).min(lo[0] + span) - (bx * 2).max(lo[0])).max(0);
                            let oy = ((by * 2 + 2).min(lo[1] + span) - (by * 2).max(lo[1])).max(0);
                            let oz = ((bz * 2 + 2).min(lo[2] + span) - (bz * 2).max(lo[2])).max(0);
                            let count = f64::from(ox * oy * oz);
                            if count > 0.0 {
                                let cc = [bx as f64 + 0.5, by as f64 + 0.5, bz as f64 + 0.5];
                                add_sample(&mut scratch.coarse_accum, [bx, by, bz], count, lin, cc);
                            }
                        }
                    }
                }
            }
        }
    }

    scratch.coarse_solid.reserve(scratch.coarse_accum.len());
    scratch.cell_occ.reserve(scratch.coarse_accum.len());
    for (&bc, acc) in &scratch.coarse_accum {
        let avg_fill = (acc.fill_sum / 8.0).clamp(0.0, 1.0);
        let centroid = if acc.weight_sum > 1.0e-12 {
            [
                (acc.centroid_sum[0] / acc.weight_sum) as f32,
                (acc.centroid_sum[1] / acc.weight_sum) as f32,
                (acc.centroid_sum[2] / acc.weight_sum) as f32,
            ]
        } else {
            [bc[0] as f32 + 0.5, bc[1] as f32 + 0.5, bc[2] as f32 + 0.5]
        };
        scratch.cell_occ.insert(bc, CellOcc { fill: avg_fill as f32, centroid });
        if acc.fill_sum >= 4.0 {
            scratch.coarse_solid.insert(bc);
        }
    }

    // Preserve tiny single-cell / thin-shell bodies when no 2×2×2 block reaches 50% fill.
    if scratch.coarse_solid.is_empty() && scratch.coarse_solid_boxes.is_empty() {
        for (&bc, acc) in &scratch.coarse_accum {
            if acc.fill_sum > 0.0 {
                scratch.coarse_solid.insert(bc);
            }
        }
    }

    let mut culled_wall_triangles = 0usize;
    let mut kept_cube_triangles = 0usize;

    let emit_coarse_face = |welder: &mut VertexWelder,
                            cell_occ: &FastHashMap<[i32; 3], CellOcc>,
                            coarse_boxes: &[([i32; 3], [i32; 3])],
                            bc: [i32; 3],
                            face: usize,
                            colour: [f32; 4],
                            hex: u32| {
        let axis = face / 2;
        let positive = face % 2 == 1;
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let plane_a = if positive { bc[axis] + 1 } else { bc[axis] };
        let n_f32 = FACE_NORMALS_F32[face];
        let corner_cell = |cu: i32, cv: i32| -> [f32; 3] {
            let mut p = [0.0f32; 3];
            p[axis] = plane_a as f32;
            p[u] = (bc[u] + cu) as f32;
            p[v] = (bc[v] + cv) as f32;
            p
        };
        let cell_to_body = |vc: [f32; 3]| -> [f32; 3] {
            (cubes.grid.origin
                + Vec3::new(f64::from(vc[0]), f64::from(vc[1]), f64::from(vc[2])) * coarse_pitch)
                .to_f32()
        };
        let vc = [corner_cell(0, 0), corner_cell(1, 0), corner_cell(1, 1), corner_cell(0, 1)];
        let ao =
            vc.map(|pt| compute_hemisphere_ao(pt, n_f32, bc, &|q| occ_lookup(q, cell_occ, coarse_boxes)));
        let vi: [u32; 4] =
            std::array::from_fn(|k| welder.push_vertex(cell_to_body(vc[k]), n_f32, colour, hex, ao[k]));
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
    };

    for &bc in &scratch.coarse_solid {
        let acc = &scratch.coarse_accum[&bc];
        let colour = if acc.weight_sum > 1.0e-12 {
            [
                (acc.colour_sum[0] / acc.weight_sum) as f32,
                (acc.colour_sum[1] / acc.weight_sum) as f32,
                (acc.colour_sum[2] / acc.weight_sum) as f32,
                1.0,
            ]
        } else {
            [0.8, 0.8, 0.8, 1.0]
        };
        let hex = quantise_linear_colour_key(colour);
        for (face, &d) in FACE_DIRS.iter().enumerate() {
            let nb = [bc[0] + d[0], bc[1] + d[1], bc[2] + d[2]];
            if is_full_cell(nb, &scratch.coarse_solid, &scratch.coarse_boxes) {
                culled_wall_triangles += 2;
                continue;
            }
            emit_coarse_face(
                &mut scratch.welder,
                &scratch.cell_occ,
                &scratch.coarse_boxes,
                bc,
                face,
                colour,
                hex,
            );
            kept_cube_triangles += 2;
        }
    }

    for &(c_lo, c_hi, colour, hex) in &scratch.coarse_solid_boxes {
        for (face, &d) in FACE_DIRS.iter().enumerate() {
            let axis = face / 2;
            let positive = face % 2 == 1;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let boundary_a = if positive { c_hi[axis] - 1 } else { c_lo[axis] };
            for bv in c_lo[v]..c_hi[v] {
                for bu in c_lo[u]..c_hi[u] {
                    let mut bc = [0i32; 3];
                    bc[axis] = boundary_a;
                    bc[u] = bu;
                    bc[v] = bv;
                    let nb = [bc[0] + d[0], bc[1] + d[1], bc[2] + d[2]];
                    if is_full_cell(nb, &scratch.coarse_solid, &scratch.coarse_boxes) {
                        culled_wall_triangles += 2;
                        continue;
                    }
                    emit_coarse_face(
                        &mut scratch.welder,
                        &scratch.cell_occ,
                        &scratch.coarse_boxes,
                        bc,
                        face,
                        colour,
                        hex,
                    );
                    kept_cube_triangles += 2;
                }
            }
        }
    }

    let (vertices, indices) = scratch.welder.take_mesh();
    PieceLocalMesh { vertices, indices, culled_wall_triangles, kept_piece_triangles: 0, kept_cube_triangles }
}

fn build_piece_local_mesh_into(
    cubes: &BodyCubes,
    lod: PieceLod,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
    scratch: &mut PieceMesherScratch,
) -> PieceLocalMesh {
    let Some(pieces) = &cubes.pieces else {
        return PieceLocalMesh::default();
    };
    if (pieces.drawn.is_empty() && cubes.cubes.is_empty())
        || !cubes.grid.pitch.is_finite()
        || cubes.grid.pitch <= 0.0
    {
        return PieceLocalMesh::default();
    }
    match lod {
        PieceLod::Exact => build_exact_mesh_into(cubes, range, diverging, dark, scratch),
        PieceLod::Plic => build_plic_mesh_into(cubes, range, diverging, dark, scratch),
        PieceLod::Coarse => build_coarse_mesh_into(cubes, range, diverging, dark, scratch),
    }
}

/// Meshes a body's clipped polyhedra (`cubes.pieces`) and exposed full interior voxels
/// (`cubes.cubes`) at the requested [`PieceLod`] into an indexed body-local [`PieceLocalMesh`]
/// with interior cell-wall culling and continuous 26-neighbour fill-fraction hemisphere AO.
#[must_use]
pub fn build_piece_local_mesh_lod(
    cubes: &BodyCubes,
    lod: PieceLod,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
) -> PieceLocalMesh {
    let mut scratch = PieceMesherScratch::default();
    build_piece_local_mesh_into(cubes, lod, range, diverging, dark, &mut scratch)
}

/// Meshes a body's clipped polyhedra (`cubes.pieces`) and exposed full interior voxels
/// (`cubes.cubes`) at [`PieceLod::Exact`] into an indexed body-local [`PieceLocalMesh`].
#[must_use]
pub fn build_piece_local_mesh(
    cubes: &BodyCubes,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
) -> PieceLocalMesh {
    build_piece_local_mesh_lod(cubes, PieceLod::Exact, range, diverging, dark)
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

fn fast_body_digest(
    cubes: &BodyCubes,
    lod: PieceLod,
    range: (f64, f64),
    diverging: bool,
    dark: bool,
) -> FastKey {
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
        lod,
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

fn bounds_geometry_digest(cubes: &BodyCubes) -> (u64, u64) {
    let mut h = Digest128::new();
    for v in cubes.grid.origin.to_array() {
        h.f64(v);
    }
    h.f64(cubes.grid.pitch);
    let drawn = cubes.pieces.as_ref().map_or(&[][..], |p| p.drawn.as_slice());
    h.u64(drawn.len() as u64);
    for &(idx, _) in drawn {
        h.u64(idx as u64);
    }
    h.u64(cubes.cubes.len() as u64);
    for c in &cubes.cubes {
        h.u64((u64::from(c.key) << 32) | u64::from(c.level));
    }
    h.finish()
}

fn body_hysteresis_key_u128(cubes: &BodyCubes, label: &str, world_id: Option<u64>) -> u128 {
    let mut h = Digest128::new();
    h.u64(world_id.unwrap_or(0));
    h.u64(u64::from(world_id.is_some()));
    h.u64(cubes.body as u64);
    h.f64(cubes.grid.pitch);
    for v in cubes.grid.origin.to_array() {
        h.f64(v);
    }
    for &b in label.as_bytes() {
        h.u64(u64::from(b));
    }
    let (a, b) = h.finish();
    (u128::from(a) << 64) | u128::from(b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FastKey {
    lod: PieceLod,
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
    bounds: (Vec3, f64),
    last_used: u64,
    vertex_buffer: Option<TrackedBuffer>,
    index_buffer: Option<TrackedBuffer>,
    index_count: u32,
    culled_wall_triangles: usize,
    bytes: usize,
}

/// Persistent GPU vertex/index cache, per-body LOD hysteresis state, and instance staging buffer
/// for clipped polyhedra (`Pieces`).
#[derive(Default)]
pub struct PieceGpu {
    /// Resident cached piece meshes (append-only during `prepare` so batch indices stay stable).
    entries: Vec<CachedPieceMesh>,
    /// Uncached oversized meshes (> `MAX_PIECE_CACHE_BYTES`) kept only for the current frame.
    transient: Vec<CachedPieceMesh>,
    /// Cached body-local bounding spheres keyed by surface pointer and geometry content digest.
    bounds_cache: FastHashMap<BoundsCacheKey, BoundsCacheEntry>,
    /// Per-(pane, body) last selected [`PieceLod`] for hysteresis without threshold flicker.
    last_lod: FastHashMap<(u64, u128), PieceLod>,
    cached_bytes: usize,
    tick: u64,
    instance_buffer: Option<TrackedBuffer>,
    instance_cap_bytes: u64,
    scratch_instances: Vec<PieceInstance>,
    scratch_sorted_instances: Vec<PieceInstance>,
    scratch_batch_indices: Vec<(bool, usize, usize)>,
    mesher_scratch: PieceMesherScratch,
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
    /// Current cache, upload, LOD, and last-frame diagnostics.
    #[must_use]
    pub const fn stats(&self) -> PieceGpuStats {
        self.stats
    }

    /// Drops all cached GPU piece meshes, LOD hysteresis history, and instance staging buffers.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.transient.clear();
        self.bounds_cache.clear();
        self.last_lod.clear();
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

    fn bounds_for(&mut self, cubes: &BodyCubes) -> (Vec3, f64) {
        let Some(pieces) = &cubes.pieces else {
            return (Vec3::ZERO, 0.0);
        };
        let ptr = Arc::as_ptr(&pieces.surfaces) as usize;
        let bkey = BoundsCacheKey {
            surfaces_ptr: ptr,
            drawn_len: pieces.drawn.len(),
            cubes_len: cubes.cubes.len(),
            geom_hash: bounds_geometry_digest(cubes),
        };
        if let Some((weak, bounds)) = self.bounds_cache.get(&bkey)
            && weak.upgrade().is_some_and(|arc| Arc::ptr_eq(&arc, &pieces.surfaces))
        {
            return *bounds;
        }
        if self.bounds_cache.len() >= 1024 {
            self.bounds_cache.clear();
        }
        let bounds = body_local_bounding_sphere(cubes);
        self.bounds_cache.insert(bkey, (Arc::downgrade(&pieces.surfaces), bounds));
        bounds
    }

    fn resolve_body_lod(
        &mut self,
        pane_key: u64,
        world_id: Option<u64>,
        cubes: &BodyCubes,
        label: &str,
        cell_px: f64,
    ) -> PieceLod {
        if self.last_lod.len() > 4096 {
            self.last_lod.clear();
        }
        let h_key = (pane_key, body_hysteresis_key_u128(cubes, label, world_id));
        let lod = select_piece_lod(self.last_lod.get(&h_key).copied(), cell_px);
        self.last_lod.insert(h_key, lod);
        lod
    }

    fn lookup_or_build(
        &mut self,
        gpu: &Gpu,
        cubes: &BodyCubes,
        lod: PieceLod,
        range: (f64, f64),
        diverging: bool,
        dark: bool,
    ) -> Option<(bool, usize)> {
        let bounds = self.bounds_for(cubes);
        let pieces = cubes.pieces.as_ref()?;
        let fast = fast_body_digest(cubes, lod, range, diverging, dark);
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
        let mesh = build_piece_local_mesh_into(cubes, lod, range, diverging, dark, &mut self.mesher_scratch);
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
            bounds,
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

    /// Prepares persistent GPU vertex/index meshes (selecting LOD on demand with hysteresis) and
    /// per-frame instance transforms for all visible bodies with `cubes.pieces.is_some()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        gpu: &Gpu,
        pane_key: u64,
        world_id: Option<u64>,
        scene: &SceneSpec,
        voxels: Option<&VoxelFrame>,
        camera: &Camera,
        viewport: [u32; 2],
        ortho: bool,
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
        self.stats.last_frame_lod_counts = [0; 3];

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
        let mut lod_counts = [0usize; 3];
        let mut union_lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut union_hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut any_bounds = false;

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

            let bounds = self.bounds_for(cubes);
            let pose = poses.pose(cubes.body, time);
            let body_rel = cubes.at - camera.origin;
            let centre_rel = body_rel + pose.rotation.rotate(bounds.0);
            let cell_px =
                projected_cell_px(cubes.grid.pitch, centre_rel, bounds.1, camera, viewport[1], ortho);
            let lod = self.resolve_body_lod(pane_key, world_id, cubes, &body.label, cell_px);

            let Some((is_transient, entry_idx)) =
                self.lookup_or_build(gpu, cubes, lod, range, diverging, dark)
            else {
                continue;
            };
            let entry = if is_transient { &self.transient[entry_idx] } else { &self.entries[entry_idx] };
            total_culled += entry.culled_wall_triangles as u64;
            if entry.index_count == 0 {
                continue;
            }

            let r_vec = Vec3::from_array([entry.bounds.1; 3]);
            let b_lo = centre_rel - r_vec;
            let b_hi = centre_rel + r_vec;
            union_lo = Vec3::new(union_lo.x.min(b_lo.x), union_lo.y.min(b_lo.y), union_lo.z.min(b_lo.z));
            union_hi = Vec3::new(union_hi.x.max(b_hi.x), union_hi.y.max(b_hi.y), union_hi.z.max(b_hi.z));
            any_bounds = true;

            let pos = body_rel.to_f32();
            let rot = [
                pose.rotation.x as f32,
                pose.rotation.y as f32,
                pose.rotation.z as f32,
                pose.rotation.w as f32,
            ];
            let selected = highlight == Some(Target::Body(cubes.body + 1));
            let flags =
                (u32::from(selected) * FLAG_SELECTED) | (u32::from(style == DrawStyle::Paper) * FLAG_PAPER);
            let cell_m = if lod == PieceLod::Coarse {
                (cubes.grid.pitch * 2.0) as f32
            } else {
                cubes.grid.pitch as f32
            };

            let inst_idx = self.scratch_instances.len();
            self.scratch_instances.push(PieceInstance { pos, cell_m, rot, flags, _pad: [0; 3] });
            self.scratch_batch_indices.push((is_transient, entry_idx, inst_idx));
            total_tris += u64::from(entry.index_count) / 3;
            lod_counts[lod as usize] += 1;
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
        self.stats.last_frame_lod_counts = lod_counts;

        let bounds = any_bounds.then(|| {
            let c = (union_lo + union_hi) * 0.5;
            let r = (union_hi - union_lo).length() * 0.5;
            (c, r)
        });
        Some(PieceDraw { instance_buffer: inst_buf.raw(), batches, bytes_uploaded: needed_bytes, bounds })
    }
}

/// Depth-only directional sun shadow map for `BodyDraw::Pieces` (`vs_piece_shadow`, `1024×1024`
/// `Depth32Float` Reversed-Z orthographic projection centred on active piece bodies).
pub struct PieceShadowGpu {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: TrackedBuffer,
    world_uniform_buf: TrackedBuffer,
    world_bind_group: wgpu::BindGroup,
    _shadow_tex: TrackedTexture,
    shadow_view: wgpu::TextureView,
    cmp_sampler: wgpu::Sampler,
    stamp: crate::renderer::ResourceStamp,
    current_uniform: PieceShadowUniform,
}

impl std::fmt::Debug for PieceShadowGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PieceShadowGpu")
            .field("size", &PIECE_SHADOW_MAP_SIZE)
            .field("stamp", &self.stamp.id)
            .finish_non_exhaustive()
    }
}

impl PieceShadowGpu {
    /// Allocates the `1024 × 1024` `Depth32Float` piece shadow map, comparison sampler, uniform,
    /// and depth-only `vs_piece_shadow` render pipeline on demand.
    #[must_use]
    pub fn new(gpu: &Gpu, piece_group0_layout: &wgpu::BindGroupLayout) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("piece sun shadow"),
            source: wgpu::ShaderSource::Wgsl(crate::world::render_source().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("piece sun shadow"),
            bind_group_layouts: &[Some(piece_group0_layout)],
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
            array_stride: size_of::<PieceVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &piece_vert_attrs,
        };
        let piece_inst_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<PieceInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &piece_inst_attrs,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("piece sun shadow"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_piece_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(piece_vert_layout), Some(piece_inst_layout)],
            },
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: -2, slope_scale: -1.5, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        cav_prof::count!(work, "gpu.buffers_created", 2);
        let uniform_buf = tracked::buffer(
            gpu,
            GpuMemoryKind::Globals,
            "piece shadow uniform",
            size_of::<PieceShadowUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let world_uniform_buf = tracked::buffer(
            gpu,
            GpuMemoryKind::Globals,
            "piece shadow world uniform",
            size_of::<WorldUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let world_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("piece shadow world uniform"),
            layout: piece_group0_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: world_uniform_buf.as_entire_binding() }],
        });
        let shadow_tex = tracked::texture(
            gpu,
            GpuMemoryKind::Targets,
            &wgpu::TextureDescriptor {
                label: Some("piece shadow map"),
                size: wgpu::Extent3d {
                    width: PIECE_SHADOW_MAP_SIZE,
                    height: PIECE_SHADOW_MAP_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let shadow_view = shadow_tex.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("piece shadow cmp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });

        Self {
            pipeline,
            uniform_buf,
            world_uniform_buf,
            world_bind_group,
            _shadow_tex: shadow_tex,
            shadow_view,
            cmp_sampler,
            stamp: crate::renderer::ResourceStamp::new(),
            current_uniform: PieceShadowUniform::off(),
        }
    }

    /// Resource generation stamp for caching `@group(3)` bind groups.
    #[must_use]
    pub(crate) const fn stamp(&self) -> &crate::renderer::ResourceStamp {
        &self.stamp
    }

    /// Depth texture view bound at `@group(3) @binding(4)`.
    #[must_use]
    pub fn shadow_view(&self) -> &wgpu::TextureView {
        &self.shadow_view
    }

    /// Comparison sampler bound at `@group(3) @binding(5)`.
    #[must_use]
    pub fn cmp_sampler(&self) -> &wgpu::Sampler {
        &self.cmp_sampler
    }

    /// Uniform buffer bound at `@group(3) @binding(6)`.
    #[must_use]
    pub const fn uniform_buf(&self) -> &TrackedBuffer {
        &self.uniform_buf
    }

    /// Total GPU bytes allocated by this piece sun shadow map and its uniform buffers.
    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        (PIECE_SHADOW_MAP_SIZE as u64) * (PIECE_SHADOW_MAP_SIZE as u64) * 4
            + (size_of::<PieceShadowUniform>() + size_of::<WorldUniform>()) as u64
    }

    /// Updates the directional sun orthographic shadow matrix for `bounds` (`(centre, radius)` in
    /// target-relative metres) and `sun_dir`, returning bytes uploaded to the GPU.
    pub fn prepare(&mut self, gpu: &Gpu, bounds: (Vec3, f64), sun_dir: [f32; 3]) -> u64 {
        let sd = Vec3::new(f64::from(sun_dir[0]), f64::from(sun_dir[1]), f64::from(sun_dir[2]));
        let sun =
            if sd.length() > 1.0e-6 { sd.normalised() } else { Vec3::new(-0.45, -0.55, 0.70).normalised() };
        let half_extent = (bounds.1 * 1.25 + 1.0).max(2.0);
        let ref_up = if sun.z.abs() < 0.99 { Vec3::Z } else { Vec3::Y };
        let right = ref_up.cross(sun).normalised();
        let up = sun.cross(right).normalised();

        // Snap frustum centre to shadow-map texel grid in sun space to eliminate edge shimmer.
        let texel_m = (2.0 * half_extent) / f64::from(PIECE_SHADOW_MAP_SIZE);
        let cx = (bounds.0.dot(right) / texel_m).round() * texel_m;
        let cy = (bounds.0.dot(up) / texel_m).round() * texel_m;
        let cz = bounds.0.dot(sun);
        let snapped_centre = right * cx + up * cy + sun * cz;

        let depth_reach = (bounds.1 + 40.0).max(20.0);
        let sun_eye = snapped_centre + sun * depth_reach;
        let view = Mat4::look_at(sun_eye, snapped_centre, ref_up);
        let proj = Mat4::orthographic(half_extent, 1.0, 0.5, 2.0 * depth_reach + 40.0);
        let sun_view_proj = (proj * view).to_f32();

        let normal_bias_m = (texel_m * 1.0).max(0.002) as f32;
        let uniform = PieceShadowUniform {
            sun_view_proj,
            params: [1.0, normal_bias_m, 1.0 / (PIECE_SHADOW_MAP_SIZE as f32), 5.0e-5],
            sun_dir: [sun.x as f32, sun.y as f32, sun.z as f32, 0.0],
        };
        let mut uploaded = 0u64;
        if uniform != self.current_uniform {
            self.current_uniform = uniform;
            tracked::write_buffer(gpu, &self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            let mut world_u = WorldUniform::zeroed();
            world_u.view_proj = sun_view_proj;
            tracked::write_buffer(gpu, &self.world_uniform_buf, 0, bytemuck::bytes_of(&world_u));
            uploaded += (size_of::<PieceShadowUniform>() + size_of::<WorldUniform>()) as u64;
        }
        uploaded
    }

    /// Encodes the depth-only `"piece sun shadow"` pass rendering all active `Pieces` batches.
    pub(crate) fn encode_pass(&self, encoder: &mut wgpu::CommandEncoder, draw: &PieceDraw<'_>) {
        if draw.batches.is_empty() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("piece sun shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.world_bind_group, &[]);
        for batch in &draw.batches {
            let inst_end = batch.instance_offset_bytes
                + u64::from(batch.instance_count) * size_of::<PieceInstance>() as u64;
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, draw.instance_buffer.slice(batch.instance_offset_bytes..inst_end));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..batch.instance_count);
        }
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
            [v(0, 0, 0), v(0, 0, 1), v(0, 1, 1)],
            [v(0, 0, 0), v(0, 1, 1), v(0, 1, 0)],
            [v(1, 0, 0), v(1, 1, 0), v(1, 1, 1)],
            [v(1, 0, 0), v(1, 1, 1), v(1, 0, 1)],
            [v(0, 0, 0), v(1, 0, 0), v(1, 0, 1)],
            [v(0, 0, 0), v(1, 0, 1), v(0, 0, 1)],
            [v(0, 1, 0), v(0, 1, 1), v(1, 1, 1)],
            [v(0, 1, 0), v(1, 1, 1), v(1, 1, 0)],
            [v(0, 0, 0), v(0, 1, 0), v(1, 1, 0)],
            [v(0, 0, 0), v(1, 1, 0), v(1, 0, 0)],
            [v(0, 0, 1), v(1, 0, 1), v(1, 1, 1)],
            [v(0, 0, 1), v(1, 1, 1), v(0, 1, 1)],
        ]
    }

    fn make_wedge_triangles(half: f64) -> Vec<[Vec3; 3]> {
        let h = half;
        let p00 = Vec3::new(-h, -h, -h);
        let p10 = Vec3::new(h, -h, -h);
        let p01 = Vec3::new(-h, -h, h);
        let q00 = Vec3::new(-h, h, -h);
        let q10 = Vec3::new(h, h, -h);
        let q01 = Vec3::new(-h, h, h);
        vec![
            [p00, p10, p01],
            [q00, q01, q10],
            [p00, p01, q01],
            [p00, q01, q00],
            [p00, q00, q10],
            [p00, q10, p10],
            [p10, q10, q01],
            [p10, q01, p01],
        ]
    }

    fn plic_unit_polyhedron_volume(cell: &PlicUnitCell) -> f64 {
        let mut vol6 = 0.0f64;
        if cell.cut_len >= 3 {
            let p0 = cell.cut_poly[0];
            for k in 1..(cell.cut_len - 1) {
                let p1 = cell.cut_poly[k];
                let p2 = cell.cut_poly[k + 1];
                vol6 += p0.dot(p1.cross(p2));
            }
        }
        for face in 0..6usize {
            let flen = cell.face_lens[face];
            if flen >= 3 {
                let p0 = cell.face_polys[face][0];
                for k in 1..(flen - 1) {
                    let p1 = cell.face_polys[face][k];
                    let p2 = cell.face_polys[face][k + 1];
                    vol6 += p0.dot(p1.cross(p2));
                }
            }
        }
        vol6 / 6.0
    }

    #[test]
    fn interior_cell_wall_culling_removes_shared_solid_and_matching_cut_walls() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let half = 0.5;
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
        assert_eq!(mesh.culled_wall_triangles, 6, "expected 6 hidden cut-cell wall triangles culled");
        assert_eq!(mesh.kept_piece_triangles, 24 - 6);
        assert_eq!(mesh.kept_cube_triangles, 12);
        assert!(mesh.vertices.len() < mesh.indices.len(), "expected indexed vertex sharing");
    }

    #[test]
    fn interior_wall_culling_culls_full_cube_face_against_fully_capped_cut_cell() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let half = 0.5;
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
        assert_eq!(mesh.culled_wall_triangles, 4);
        assert_eq!(mesh.kept_piece_triangles, 8 - 2);
        assert_eq!(mesh.kept_cube_triangles, 12 - 2);
    }

    #[test]
    fn continuous_26_neighbour_ao_darkens_creases_and_scales_with_fill_fraction() {
        let base = [0, 0, 0];
        let v_crease = [1.0, 0.5, 0.0];
        let n_slope = [std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2];

        let ao_open = compute_hemisphere_ao(v_crease, n_slope, base, &|_| None);
        assert!(ao_open <= 1.0e-6, "open sloped face must have 0 AO, got {ao_open}");

        let ao_floor_only = compute_hemisphere_ao([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], base, &|c| {
            (c[2] < 0).then_some(CellOcc {
                fill: 1.0,
                centroid: [c[0] as f32 + 0.5, c[1] as f32 + 0.5, c[2] as f32 + 0.5],
            })
        });
        assert!(ao_floor_only <= 1.0e-6, "flat open floor must have 0 AO, got {ao_floor_only}");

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
        let k0 = fast_body_digest(&cubes, PieceLod::Exact, (0.0, 1.0), false, true);
        let k0_plic = fast_body_digest(&cubes, PieceLod::Plic, (0.0, 1.0), false, true);
        assert_ne!(k0, k0_plic, "LOD must distinguish cache keys");

        let h0 = surfaces_content_digest(&surfaces);
        let moved = BodyCubes { at: Vec3::new(50.0, -20.0, 10.0), ..cubes.clone() };
        assert_eq!(fast_body_digest(&moved, PieceLod::Exact, (0.0, 1.0), false, true), k0);

        let s_alt = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.25, 0.25, 0.25),
            triangles: make_box_triangles([-0.25, -0.25, -0.25], [0.25, 0.25, 0.0]),
        };
        let h1 = surfaces_content_digest(&[s_alt]);
        assert_ne!(h0, h1);

        let recoloured =
            BodyCubes { pieces: Some(DrawnPieces { surfaces, drawn: vec![(0, 0.75)] }), ..cubes };
        assert_ne!(fast_body_digest(&recoloured, PieceLod::Exact, (0.0, 1.0), false, true), k0);
    }

    #[test]
    fn plic_clip_preserves_volume_across_normals_and_fills() {
        let normals = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(0.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(0.3, 0.7, 1.9),
            Vec3::new(-1.2, 0.4, -0.8),
            Vec3::new(1.0e-7, 0.6, 0.8),
            Vec3::new(-1.0e-9, -1.0e-9, 1.0),
            Vec3::new(0.19, -0.83, 0.52),
        ];
        let fills = [0.05, 0.12, 0.25, 0.37, 0.50, 0.63, 0.78, 0.89, 0.95];

        for &n in &normals {
            for &fill in &fills {
                let d = plic_plane_offset_unit(n, fill);
                let cell = clip_unit_cube_plic(n, d);
                let vol = plic_unit_polyhedron_volume(&cell);
                assert!(
                    (vol - fill).abs() < 1.0e-5,
                    "PLIC volume mismatch for n={n:?}, fill={fill}: d={d}, vol={vol}"
                );
            }
        }
    }

    fn build_curved_torus_body(around: u32, across: u32, pitch: f64) -> BodyCubes {
        use cav_core::voxel::cut::piece_surfaces;
        use cav_sim::body_draw::{BodyDraw, MAX_DRAWN_TRIANGLES};
        use cav_sim::voxel_view::{Extras, Look, voxel_frame_drawn};

        let mut scene = cav_sim::dev::void();
        scene.floor = None;
        scene.array.towers.clear();
        let (vertices, triangles) = cav_core::voxel::mesh::torus_mesh(0.35, 0.15, around, across);
        let shape = cav_sim::ShapeSpec {
            representation: cav_sim::Representation::Second,
            ..cav_sim::ShapeSpec::new(
                cav_sim::ShapeKind::Triangles {
                    vertices: vertices.into_iter().map(|v| cav_sim::shape::Vertex(v.to_array())).collect(),
                    triangles: triangles.into_iter().map(cav_sim::shape::Corners).collect(),
                },
                pitch,
                4,
            )
        };
        scene.bodies.push(cav_sim::BodySpec::shaped(
            "torus",
            150.0,
            shape.clone(),
            cav_sim::Motion::Static { position: [0.0, 0.0, 0.0] },
        ));
        let tree = Arc::new(shape.tree(150.0, &scene.materials).unwrap());
        let all: Vec<usize> = (0..tree.cuts.len()).collect();
        let solid = shape.kind.solid().unwrap();
        let pieces = piece_surfaces(solid.as_ref(), &tree, &all, MAX_DRAWN_TRIANGLES).unwrap();
        let extras = vec![Extras { surface: None, pieces: Some(Arc::new(pieces)), glow: None }];
        let view = cav_sim::ViewSpec::home(&scene);
        let vf = voxel_frame_drawn(
            &scene,
            &[Some(tree)],
            &extras,
            Look { colouring: view.colour, overlay: view.overlay, cutting: None, draw: BodyDraw::Pieces },
            0.0,
        );
        vf.bodies.into_iter().next().unwrap()
    }

    #[test]
    fn plic_mid_lod_reduces_triangles_dramatically_vs_exact() {
        let body = build_curved_torus_body(128, 64, 0.05);
        assert!(body.pieces.is_some());

        let exact = build_piece_local_mesh_lod(&body, PieceLod::Exact, (0.0, 1.0), false, true);
        let plic = build_piece_local_mesh_lod(&body, PieceLod::Plic, (0.0, 1.0), false, true);
        let exact_tris = exact.indices.len() / 3;
        let plic_tris = plic.indices.len() / 3;
        assert!(exact_tris > 0 && plic_tris > 0, "Exact and PLIC meshes must be non-empty");
        assert!(
            plic_tris * 3 <= exact_tris,
            "expected PLIC LOD 1 ({plic_tris} tris) to reduce triangles by >= 3x vs Exact ({exact_tris} tris)"
        );
        assert!(plic.culled_wall_triangles > 0, "PLIC must cull interior cell walls");
    }

    #[test]
    fn coarse_far_lod_reduces_geometry_further_with_culled_interior_faces() {
        let body = build_curved_torus_body(24, 12, 0.05);
        assert!(body.pieces.is_some());

        let plic = build_piece_local_mesh_lod(&body, PieceLod::Plic, (0.0, 1.0), false, true);
        let coarse = build_piece_local_mesh_lod(&body, PieceLod::Coarse, (0.0, 1.0), false, true);
        let plic_tris = plic.indices.len() / 3;
        let coarse_tris = coarse.indices.len() / 3;
        assert!(plic_tris > 0 && coarse_tris > 0, "Coarse LOD 2 mesh must be non-empty");
        assert!(
            coarse_tris * 2 < plic_tris,
            "Coarse LOD 2 ({coarse_tris} tris) must reduce triangles further vs PLIC ({plic_tris} tris)"
        );
        assert!(coarse.culled_wall_triangles > 0, "Coarse LOD 2 must cull interior block faces");
    }

    #[test]
    fn piece_lod_selection_has_hysteresis_and_no_flicker() {
        // Cold selection thresholds:
        assert_eq!(select_piece_lod(None, 3.0), PieceLod::Exact);
        assert_eq!(select_piece_lod(None, 1.5), PieceLod::Plic);
        assert_eq!(select_piece_lod(None, 0.5), PieceLod::Coarse);

        // Hovering inside [2.0, 2.5] never flips between Exact and Plic:
        let mut lod = select_piece_lod(None, 2.6);
        assert_eq!(lod, PieceLod::Exact);
        for px in [2.49, 2.25, 2.05, 2.45, 2.01] {
            lod = select_piece_lod(Some(lod), px);
            assert_eq!(lod, PieceLod::Exact, "must hold Exact at {px} px");
        }
        // Drop below 2.0 -> enters Plic, then rising back to 2.45 holds Plic:
        lod = select_piece_lod(Some(lod), 1.95);
        assert_eq!(lod, PieceLod::Plic);
        for px in [2.05, 2.25, 2.49] {
            lod = select_piece_lod(Some(lod), px);
            assert_eq!(lod, PieceLod::Plic, "must hold Plic at {px} px");
        }

        // Hovering inside [0.75, 0.90] never flips between Plic and Coarse:
        for px in [0.88, 0.80, 0.76, 0.89] {
            lod = select_piece_lod(Some(lod), px);
            assert_eq!(lod, PieceLod::Plic, "must hold Plic at {px} px");
        }
        // Drop below 0.75 -> enters Coarse, then rising to 0.89 holds Coarse:
        lod = select_piece_lod(Some(lod), 0.72);
        assert_eq!(lod, PieceLod::Coarse);
        for px in [0.76, 0.82, 0.89] {
            lod = select_piece_lod(Some(lod), px);
            assert_eq!(lod, PieceLod::Coarse, "must hold Coarse at {px} px");
        }
        // Rising past 0.90 returns to Plic:
        lod = select_piece_lod(Some(lod), 0.92);
        assert_eq!(lod, PieceLod::Plic);
    }

    #[test]
    fn cross_pane_lod_hysteresis_remains_independent() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 0.5, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let s0 = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.25, 0.25, 0.25),
            triangles: make_wedge_triangles(0.25),
        };
        let cubes = BodyCubes {
            body: 0,
            at: Vec3::ZERO,
            grid,
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::new(vec![s0]), drawn: vec![(0, 0.5)] }),
            cubes: Vec::new(),
            cells: Vec::new(),
            cut: 0,
        };

        let mut pg = PieceGpu::default();
        let pane_close = 101;
        let pane_far = 202;

        // Pane 1 starts close (3.0 px -> Exact); Pane 2 starts mid/far (1.2 px -> Plic).
        assert_eq!(pg.resolve_body_lod(pane_close, Some(1), &cubes, "body", 3.0), PieceLod::Exact);
        assert_eq!(pg.resolve_body_lod(pane_far, Some(1), &cubes, "body", 1.2), PieceLod::Plic);

        // Both move into the `[2.0, 2.5]` hysteresis band: neither pane corrupts the other.
        assert_eq!(pg.resolve_body_lod(pane_close, Some(1), &cubes, "body", 2.25), PieceLod::Exact);
        assert_eq!(pg.resolve_body_lod(pane_far, Some(1), &cubes, "body", 2.25), PieceLod::Plic);

        // Pane 2 drops to Coarse and holds at 0.82 px while Pane 1 still holds Exact at 2.25 px.
        assert_eq!(pg.resolve_body_lod(pane_far, Some(1), &cubes, "body", 0.6), PieceLod::Coarse);
        assert_eq!(pg.resolve_body_lod(pane_far, Some(1), &cubes, "body", 0.82), PieceLod::Coarse);
        assert_eq!(pg.resolve_body_lod(pane_close, Some(1), &cubes, "body", 2.25), PieceLod::Exact);

        // Distinct world IDs on the same pane are also tracked independently.
        assert_eq!(pg.resolve_body_lod(pane_close, Some(2), &cubes, "body", 1.2), PieceLod::Plic);
        assert_eq!(pg.resolve_body_lod(pane_close, Some(1), &cubes, "body", 2.25), PieceLod::Exact);
    }

    #[test]
    fn bounds_for_invalidates_on_same_length_edit() {
        let grid = Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 };
        let s0 = PieceSurface {
            key: morton::encode([0, 0, 0]),
            centre: Vec3::new(0.5, 0.5, 0.5),
            triangles: make_wedge_triangles(0.5),
        };
        let s1 = PieceSurface {
            key: morton::encode([3, 3, 3]),
            centre: Vec3::new(3.5, 3.5, 3.5),
            triangles: make_wedge_triangles(0.5),
        };
        let surfaces = Arc::new(vec![s0, s1]);
        let cubes_a = BodyCubes {
            body: 0,
            at: Vec3::ZERO,
            grid,
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::clone(&surfaces), drawn: vec![(0, 0.5)] }),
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
        let cubes_b = BodyCubes {
            pieces: Some(DrawnPieces { surfaces: Arc::clone(&surfaces), drawn: vec![(1, 0.5)] }),
            cubes: vec![Cube {
                centre: Vec3::new(3.5, 3.5, 3.5),
                side: 1.0,
                value: 1.0,
                key: morton::encode([3, 3, 3]),
                level: 0,
                colour: None,
                glow: 0,
            }],
            ..cubes_a.clone()
        };

        let mut pg = PieceGpu::default();
        let ba = pg.bounds_for(&cubes_a);
        let bb = pg.bounds_for(&cubes_b);
        assert!((ba.0 - Vec3::new(0.5, 0.5, 0.5)).length() < 1.0e-6);
        assert!(
            (bb.0 - Vec3::new(3.5, 3.5, 3.5)).length() < 1.0e-6,
            "same-length edit must invalidate bounds_cache, got {bb:?}"
        );
    }
}
