//! Pure-Rust fluid free-surface mesh extraction and octree wireframe builder.
//!
//! Operates on generic uniform-grid slice inputs (`FluidDims`, `fill`, optional `level_set`,
//! optional `solid`) so it works identically across [`super::MacGrid`] and future CLSVOF/VOF
//! free-surface solvers without touching solver physics or gravity reads.
//!
//! Supports:
//! - [`FluidSurfaceMode::Voxel`]: exposed axis-aligned voxel faces for cells with `fill > 0.5`.
//! - [`FluidSurfaceMode::Smooth`]: projected Surface Nets on the `phi = 0` isosurface (`level_set`
//!   if supplied, else `0.5 - fill`) with smooth outward gradient normals.
//! - [`extract_octree_wireframe_lines`]: deterministic, capped wireframe edges for [`OctreeGrid`]
//!   leaves coloured by refinement level `0..=max_level`.

use super::octree::OctreeGrid;
use super::vis::{FluidColourMap, colormap_linear};
use super::{FluidDims, FluidError};

/// Default hard cap on leaf boxes emitted by [`extract_octree_wireframe_lines`].
pub const DEFAULT_MAX_OCTREE_WIRE_BOXES: usize = 20_000;

const INVALID_VERTEX: u32 = u32::MAX;

/// Visual extraction mode for a fluid free-surface mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidSurfaceMode {
    /// Smooth projected Surface Nets isosurface with interpolated gradient normals.
    #[default]
    Smooth,
    /// Discrete axis-aligned voxel quads with flat outward normals.
    Voxel,
}

/// One vertex of an extracted fluid free-surface mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceMeshVertex {
    /// World-space position `[x, y, z]`, metres.
    pub pos: [f32; 3],
    /// Unit outward surface normal `[nx, ny, nz]` (liquid towards air).
    pub normal: [f32; 3],
}

/// Indexed triangle mesh representing an extracted fluid free surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FluidSurfaceMesh {
    /// Mesh vertices with positions and outward normals.
    pub vertices: Vec<SurfaceMeshVertex>,
    /// Triangle index triples (CCW winding when viewed from outside the liquid).
    pub indices: Vec<u32>,
}

/// One endpoint vertex of an octree wireframe line segment (`LineList`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeWireVertex {
    /// World-space position `[x, y, z]`, metres.
    pub pos: [f32; 3],
    /// Linear-RGB colour `[r, g, b, a]` derived from refinement `level`.
    pub colour: [f32; 4],
    /// Refinement level in `0..=max_level` (`0` = finest).
    pub level: u8,
}

/// Generic uniform-grid free-surface scalar snapshot for visualisation.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidFreeSurfaceData {
    /// Grid dimensions and world placement.
    pub dims: FluidDims,
    /// Per-cell liquid fill fraction in `[0.0, 1.0]`, length `nx * ny * nz`.
    pub fill: Vec<f64>,
    /// Optional per-cell signed distance level set `phi` (`phi < 0` liquid, `phi > 0` air).
    pub level_set: Option<Vec<f64>>,
    /// Optional per-cell solid mask (`0` = fluid/air, non-zero = solid).
    pub solid: Option<Vec<u8>>,
}

impl FluidFreeSurfaceData {
    /// Constructs and validates a uniform-grid free-surface snapshot.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `fill`, `level_set`, or `solid` lengths do not
    /// match `dims.cell_count()`.
    pub fn new(
        dims: FluidDims,
        fill: Vec<f64>,
        level_set: Option<Vec<f64>>,
        solid: Option<Vec<u8>>,
    ) -> Result<Self, FluidError> {
        let count = dims.cell_count();
        if fill.len() != count {
            return Err(FluidError::MaskMismatch(format!("fill length {} != expected {count}", fill.len())));
        }
        if let Some(ls) = &level_set
            && ls.len() != count
        {
            return Err(FluidError::MaskMismatch(format!(
                "level_set length {} != expected {count}",
                ls.len()
            )));
        }
        if let Some(s) = &solid
            && s.len() != count
        {
            return Err(FluidError::MaskMismatch(format!("solid length {} != expected {count}", s.len())));
        }
        Ok(Self { dims, fill, level_set, solid })
    }

    /// Extracts a [`FluidSurfaceMesh`] in the requested [`FluidSurfaceMode`].
    #[must_use]
    pub fn extract_mesh(&self, mode: FluidSurfaceMode) -> FluidSurfaceMesh {
        extract_free_surface_mesh(
            self.dims,
            &self.fill,
            self.level_set.as_deref(),
            self.solid.as_deref(),
            mode,
        )
    }
}

/// Extracts a fluid free-surface triangle mesh from generic grid slices.
///
/// Returns an empty mesh if input slice lengths do not match `dims.cell_count()`.
/// - In [`FluidSurfaceMode::Voxel`], emits exposed axis-aligned quads (2 CCW triangles, exact flat
///   outward normals) for every non-solid cell with `fill[c] > 0.5` whose 6-neighbour is out of
///   bounds or non-solid with `fill <= 0.5`.
/// - In [`FluidSurfaceMode::Smooth`], runs projected Surface Nets on the `phi = 0` isosurface
///   (`level_set` when provided, otherwise `0.5 - fill`) with smooth outward gradient normals
///   `grad(phi) / |grad(phi)|`.
#[must_use]
pub fn extract_free_surface_mesh(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
    mode: FluidSurfaceMode,
) -> FluidSurfaceMesh {
    let count = dims.cell_count();
    if fill.len() != count {
        return FluidSurfaceMesh::default();
    }
    if level_set.is_some_and(|ls| ls.len() != count) {
        return FluidSurfaceMesh::default();
    }
    if solid.is_some_and(|s| s.len() != count) {
        return FluidSurfaceMesh::default();
    }

    match mode {
        FluidSurfaceMode::Voxel => extract_voxel_surface(dims, fill, solid),
        FluidSurfaceMode::Smooth => extract_smooth_surface_nets(dims, fill, level_set, solid),
    }
}

fn is_solid_cell(solid: Option<&[u8]>, idx: usize) -> bool {
    solid.is_some_and(|s| s[idx] != 0)
}

fn extract_voxel_surface(dims: FluidDims, fill: &[f64], solid: Option<&[u8]>) -> FluidSurfaceMesh {
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    let h = dims.h;
    let ox = dims.origin.x;
    let oy = dims.origin.y;
    let oz = dims.origin.z;

    let liquid_count = fill
        .iter()
        .enumerate()
        .filter(|&(idx, &f)| !is_solid_cell(solid, idx) && f.is_finite() && f > 0.5)
        .count();
    if liquid_count == 0 {
        return FluidSurfaceMesh::default();
    }

    let est_quads = liquid_count.min(16_384) * 3;
    let mut vertices = Vec::with_capacity(est_quads * 4);
    let mut indices = Vec::with_capacity(est_quads * 6);

    let is_exposed = |ni: isize, nj: isize, nk: isize| -> bool {
        if ni < 0 || nj < 0 || nk < 0 || ni >= nx as isize || nj >= ny as isize || nk >= nz as isize {
            return true;
        }
        let nidx = dims.cell_idx(ni as usize, nj as usize, nk as usize);
        if is_solid_cell(solid, nidx) {
            return false;
        }
        let nf = fill[nidx];
        !nf.is_finite() || nf <= 0.5
    };

    let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = vertices.len() as u32;
        for pos in corners {
            vertices.push(SurfaceMeshVertex { pos, normal });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    for k in 0..nz {
        let z0 = (oz + k as f64 * h) as f32;
        let z1 = (oz + (k + 1) as f64 * h) as f32;
        for j in 0..ny {
            let y0 = (oy + j as f64 * h) as f32;
            let y1 = (oy + (j + 1) as f64 * h) as f32;
            for i in 0..nx {
                let idx = dims.cell_idx(i, j, k);
                if is_solid_cell(solid, idx) {
                    continue;
                }
                let f = fill[idx];
                if !f.is_finite() || f <= 0.5 {
                    continue;
                }
                let x0 = (ox + i as f64 * h) as f32;
                let x1 = (ox + (i + 1) as f64 * h) as f32;
                let ii = i as isize;
                let jj = j as isize;
                let kk = k as isize;

                if is_exposed(ii - 1, jj, kk) {
                    push_quad([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0]);
                }
                if is_exposed(ii + 1, jj, kk) {
                    push_quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]);
                }
                if is_exposed(ii, jj - 1, kk) {
                    push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]);
                }
                if is_exposed(ii, jj + 1, kk) {
                    push_quad([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], [0.0, 1.0, 0.0]);
                }
                if is_exposed(ii, jj, kk - 1) {
                    push_quad([[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]], [0.0, 0.0, -1.0]);
                }
                if is_exposed(ii, jj, kk + 1) {
                    push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]);
                }
            }
        }
    }

    FluidSurfaceMesh { vertices, indices }
}

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7), // X edges
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7), // Y edges
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7), // Z edges
];

const CORNER_OFFSET: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

#[inline]
fn phi_at(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
    i: usize,
    j: usize,
    k: usize,
) -> f64 {
    let idx = dims.cell_idx(i, j, k);
    if is_solid_cell(solid, idx) {
        return 0.5 * dims.h;
    }
    let raw = match level_set {
        Some(ls) => ls[idx],
        None => {
            let f = fill[idx];
            if f.is_finite() { 0.5 - f } else { 0.5 }
        }
    };
    if raw.is_finite() { raw } else { 0.5 }
}

#[inline]
fn phi_grad_at(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
    i: usize,
    j: usize,
    k: usize,
) -> [f64; 3] {
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    let inv_h = 1.0 / dims.h;
    let c = phi_at(dims, fill, level_set, solid, i, j, k);

    let gx = {
        let has_m = i > 0 && !is_solid_cell(solid, dims.cell_idx(i - 1, j, k));
        let has_p = i + 1 < nx && !is_solid_cell(solid, dims.cell_idx(i + 1, j, k));
        match (has_m, has_p) {
            (true, true) => {
                0.5 * (phi_at(dims, fill, level_set, solid, i + 1, j, k)
                    - phi_at(dims, fill, level_set, solid, i - 1, j, k))
                    * inv_h
            }
            (false, true) => (phi_at(dims, fill, level_set, solid, i + 1, j, k) - c) * inv_h,
            (true, false) => (c - phi_at(dims, fill, level_set, solid, i - 1, j, k)) * inv_h,
            (false, false) => 0.0,
        }
    };
    let gy = {
        let has_m = j > 0 && !is_solid_cell(solid, dims.cell_idx(i, j - 1, k));
        let has_p = j + 1 < ny && !is_solid_cell(solid, dims.cell_idx(i, j + 1, k));
        match (has_m, has_p) {
            (true, true) => {
                0.5 * (phi_at(dims, fill, level_set, solid, i, j + 1, k)
                    - phi_at(dims, fill, level_set, solid, i, j - 1, k))
                    * inv_h
            }
            (false, true) => (phi_at(dims, fill, level_set, solid, i, j + 1, k) - c) * inv_h,
            (true, false) => (c - phi_at(dims, fill, level_set, solid, i, j - 1, k)) * inv_h,
            (false, false) => 0.0,
        }
    };
    let gz = {
        let has_m = k > 0 && !is_solid_cell(solid, dims.cell_idx(i, j, k - 1));
        let has_p = k + 1 < nz && !is_solid_cell(solid, dims.cell_idx(i, j, k + 1));
        match (has_m, has_p) {
            (true, true) => {
                0.5 * (phi_at(dims, fill, level_set, solid, i, j, k + 1)
                    - phi_at(dims, fill, level_set, solid, i, j, k - 1))
                    * inv_h
            }
            (false, true) => (phi_at(dims, fill, level_set, solid, i, j, k + 1) - c) * inv_h,
            (true, false) => (c - phi_at(dims, fill, level_set, solid, i, j, k - 1)) * inv_h,
            (false, false) => 0.0,
        }
    };
    [gx, gy, gz]
}

fn trilinear_eval_and_grad(c: &[f64; 8], u: f64, v: f64, w: f64) -> (f64, [f64; 3]) {
    let u0 = 1.0 - u;
    let v0 = 1.0 - v;
    let w0 = 1.0 - w;

    let val = c[0] * u0 * v0 * w0
        + c[1] * u * v0 * w0
        + c[2] * u0 * v * w0
        + c[3] * u * v * w0
        + c[4] * u0 * v0 * w
        + c[5] * u * v0 * w
        + c[6] * u0 * v * w
        + c[7] * u * v * w;

    let du =
        (c[1] - c[0]) * v0 * w0 + (c[3] - c[2]) * v * w0 + (c[5] - c[4]) * v0 * w + (c[7] - c[6]) * v * w;
    let dv =
        (c[2] - c[0]) * u0 * w0 + (c[3] - c[1]) * u * w0 + (c[6] - c[4]) * u0 * w + (c[7] - c[5]) * u * w;
    let dw =
        (c[4] - c[0]) * u0 * v0 + (c[5] - c[1]) * u * v0 + (c[6] - c[2]) * u0 * v + (c[7] - c[3]) * u * v;

    (val, [du, dv, dw])
}

fn trilinear_vec3(g: &[[f64; 3]; 8], u: f64, v: f64, w: f64) -> [f64; 3] {
    let u0 = 1.0 - u;
    let v0 = 1.0 - v;
    let w0 = 1.0 - w;
    let weights =
        [u0 * v0 * w0, u * v0 * w0, u0 * v * w0, u * v * w0, u0 * v0 * w, u * v0 * w, u0 * v * w, u * v * w];
    let mut out = [0.0; 3];
    for (idx, &wt) in weights.iter().enumerate() {
        out[0] += wt * g[idx][0];
        out[1] += wt * g[idx][1];
        out[2] += wt * g[idx][2];
    }
    out
}

fn extract_smooth_surface_nets(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
) -> FluidSurfaceMesh {
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    if nx < 2 || ny < 2 || nz < 2 {
        return FluidSurfaceMesh::default();
    }
    let dx = nx - 1;
    let dy = ny - 1;
    let dz = nz - 1;
    let dual_idx = |i: usize, j: usize, k: usize| (k * dy + j) * dx + i;

    let mut cell_vertex = vec![INVALID_VERTEX; dx * dy * dz];
    let mut vertices = Vec::with_capacity(dx * dy);

    let h = dims.h;
    let ox = dims.origin.x;
    let oy = dims.origin.y;
    let oz = dims.origin.z;

    for ck in 0..dz {
        for cj in 0..dy {
            for ci in 0..dx {
                let mut corners = [0.0_f64; 8];
                let mut mask = 0u8;
                let mut any_solid = false;

                for (bit, corner) in corners.iter_mut().enumerate() {
                    let gi = ci + (bit & 1);
                    let gj = cj + ((bit >> 1) & 1);
                    let gk = ck + ((bit >> 2) & 1);
                    if is_solid_cell(solid, dims.cell_idx(gi, gj, gk)) {
                        any_solid = true;
                        break;
                    }
                    let val = phi_at(dims, fill, level_set, solid, gi, gj, gk);
                    *corner = val;
                    if val < 0.0 {
                        mask |= 1u8 << bit;
                    }
                }

                if any_solid || mask == 0 || mask == 0xff {
                    continue;
                }

                let mut sum_u = 0.0_f64;
                let mut sum_v = 0.0_f64;
                let mut sum_w = 0.0_f64;
                let mut crossings = 0u32;

                for &(a, b) in &CUBE_EDGES {
                    let in_a = (mask >> a) & 1 != 0;
                    let in_b = (mask >> b) & 1 != 0;
                    if in_a == in_b {
                        continue;
                    }
                    let pa = corners[a];
                    let pb = corners[b];
                    let denom = pb - pa;
                    let t = if denom.abs() > 1.0e-30 { (-pa / denom).clamp(0.0, 1.0) } else { 0.5 };
                    let ca = CORNER_OFFSET[a];
                    let cb = CORNER_OFFSET[b];
                    sum_u += ca[0] + (cb[0] - ca[0]) * t;
                    sum_v += ca[1] + (cb[1] - ca[1]) * t;
                    sum_w += ca[2] + (cb[2] - ca[2]) * t;
                    crossings += 1;
                }

                if crossings == 0 {
                    continue;
                }
                let inv_c = 1.0 / f64::from(crossings);
                let mut u = sum_u * inv_c;
                let mut v = sum_v * inv_c;
                let mut w = sum_w * inv_c;

                // One damped Newton step onto the trilinear zero level set within [0, 1]^3.
                let (phi_val, local_grad) = trilinear_eval_and_grad(&corners, u, v, w);
                let g2 = local_grad[0] * local_grad[0]
                    + local_grad[1] * local_grad[1]
                    + local_grad[2] * local_grad[2];
                if g2 > 1.0e-24 {
                    let step = (phi_val / g2).clamp(-0.5, 0.5);
                    u = (u - step * local_grad[0]).clamp(0.0, 1.0);
                    v = (v - step * local_grad[1]).clamp(0.0, 1.0);
                    w = (w - step * local_grad[2]).clamp(0.0, 1.0);
                }

                let mut corner_grads = [[0.0_f64; 3]; 8];
                for (bit, dst) in corner_grads.iter_mut().enumerate() {
                    let gi = ci + (bit & 1);
                    let gj = cj + ((bit >> 1) & 1);
                    let gk = ck + ((bit >> 2) & 1);
                    *dst = phi_grad_at(dims, fill, level_set, solid, gi, gj, gk);
                }
                let grad = trilinear_vec3(&corner_grads, u, v, w);
                let glen = (grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]).sqrt();
                let normal = if glen > 1.0e-12 && glen.is_finite() {
                    [(grad[0] / glen) as f32, (grad[1] / glen) as f32, (grad[2] / glen) as f32]
                } else {
                    [0.0, 0.0, 1.0]
                };

                let pos = [
                    (ox + (ci as f64 + 0.5 + u) * h) as f32,
                    (oy + (cj as f64 + 0.5 + v) * h) as f32,
                    (oz + (ck as f64 + 0.5 + w) * h) as f32,
                ];

                let v_idx = vertices.len() as u32;
                vertices.push(SurfaceMeshVertex { pos, normal });
                cell_vertex[dual_idx(ci, cj, ck)] = v_idx;
            }
        }
    }

    if vertices.is_empty() {
        return FluidSurfaceMesh::default();
    }

    let mut indices = Vec::with_capacity(vertices.len() * 6);
    let dist_sq = |a: u32, b: u32| -> f32 {
        let pa = vertices[a as usize].pos;
        let pb = vertices[b as usize].pos;
        let dx = pa[0] - pb[0];
        let dy = pa[1] - pb[1];
        let dz = pa[2] - pb[2];
        dx * dx + dy * dy + dz * dz
    };

    let mut emit_quad = |v00: u32, v10: u32, v11: u32, v01: u32, flip: bool| {
        if v00 == INVALID_VERTEX || v10 == INVALID_VERTEX || v11 == INVALID_VERTEX || v01 == INVALID_VERTEX {
            return;
        }
        let split_00_11 = dist_sq(v00, v11) <= dist_sq(v10, v01);
        match (split_00_11, flip) {
            (true, false) => indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]),
            (true, true) => indices.extend_from_slice(&[v00, v11, v10, v00, v01, v11]),
            (false, false) => indices.extend_from_slice(&[v10, v11, v01, v10, v01, v00]),
            (false, true) => indices.extend_from_slice(&[v10, v01, v11, v10, v00, v01]),
        }
    };

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let phi_c = phi_at(dims, fill, level_set, solid, i, j, k);
                let in_c = phi_c < 0.0;

                // X-edge: (i, j, k) -> (i+1, j, k), shared by 4 dual cells around X.
                if i + 1 < nx && j >= 1 && j + 1 < ny && k >= 1 && k + 1 < nz {
                    let in_n = phi_at(dims, fill, level_set, solid, i + 1, j, k) < 0.0;
                    if in_c != in_n {
                        emit_quad(
                            cell_vertex[dual_idx(i, j - 1, k - 1)],
                            cell_vertex[dual_idx(i, j, k - 1)],
                            cell_vertex[dual_idx(i, j, k)],
                            cell_vertex[dual_idx(i, j - 1, k)],
                            !in_c,
                        );
                    }
                }

                // Y-edge: (i, j, k) -> (i, j+1, k), shared by 4 dual cells around Y.
                if j + 1 < ny && i >= 1 && i + 1 < nx && k >= 1 && k + 1 < nz {
                    let in_n = phi_at(dims, fill, level_set, solid, i, j + 1, k) < 0.0;
                    if in_c != in_n {
                        // (c10 - c00) x (c11 - c00) points along -Y, so +Y outward flips when in_c is true.
                        emit_quad(
                            cell_vertex[dual_idx(i - 1, j, k - 1)],
                            cell_vertex[dual_idx(i, j, k - 1)],
                            cell_vertex[dual_idx(i, j, k)],
                            cell_vertex[dual_idx(i - 1, j, k)],
                            in_c,
                        );
                    }
                }

                // Z-edge: (i, j, k) -> (i, j, k+1), shared by 4 dual cells around Z.
                if k + 1 < nz && i >= 1 && i + 1 < nx && j >= 1 && j + 1 < ny {
                    let in_n = phi_at(dims, fill, level_set, solid, i, j, k + 1) < 0.0;
                    if in_c != in_n {
                        emit_quad(
                            cell_vertex[dual_idx(i - 1, j - 1, k)],
                            cell_vertex[dual_idx(i, j - 1, k)],
                            cell_vertex[dual_idx(i, j, k)],
                            cell_vertex[dual_idx(i - 1, j, k)],
                            !in_c,
                        );
                    }
                }
            }
        }
    }

    FluidSurfaceMesh { vertices, indices }
}

/// Linear-RGB colour `[r, g, b, a]` for an octree refinement level `0..=max_level`.
#[must_use]
pub fn octree_level_colour(level: u8, max_level: u8) -> [f32; 4] {
    let t = if max_level == 0 { 1.0 } else { 1.0 - (f32::from(level.min(max_level)) / f32::from(max_level)) };
    let rgb = colormap_linear(FluidColourMap::Viridis, t);
    [rgb[0], rgb[1], rgb[2], 0.85]
}

/// Extracts wireframe line-list vertices (12 edges = 24 vertices per leaf box) for an
/// [`OctreeGrid`], capped deterministically at `max_boxes` leaves.
#[must_use]
pub fn extract_octree_wireframe_lines(grid: &OctreeGrid, max_boxes: usize) -> Vec<OctreeWireVertex> {
    let count = grid.leaves().len().min(max_boxes);
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count * 24);
    let h_min = grid.dims.finest_pitch();
    let ox = grid.dims.origin.x;
    let oy = grid.dims.origin.y;
    let oz = grid.dims.origin.z;
    let max_level = grid.dims.max_level;

    for &leaf in grid.leaves().iter().take(count) {
        let [ix, iy, iz] = leaf.coords();
        let span = f64::from(leaf.side_finest()) * h_min;
        let x0 = (ox + f64::from(ix) * h_min) as f32;
        let y0 = (oy + f64::from(iy) * h_min) as f32;
        let z0 = (oz + f64::from(iz) * h_min) as f32;
        let x1 = (ox + f64::from(ix) * h_min + span) as f32;
        let y1 = (oy + f64::from(iy) * h_min + span) as f32;
        let z1 = (oz + f64::from(iz) * h_min + span) as f32;

        let colour = octree_level_colour(leaf.level, max_level);
        let level = leaf.level;
        let corners = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x0, y1, z0],
            [x1, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x0, y1, z1],
            [x1, y1, z1],
        ];
        for &(a, b) in &CUBE_EDGES {
            out.push(OctreeWireVertex { pos: corners[a], colour, level });
            out.push(OctreeWireVertex { pos: corners[b], colour, level });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3;
    use crate::fluid::octree::{BalanceRule, OctreeControl, OctreeDims, RefinementRegion};

    #[test]
    fn voxel_mode_single_cell_emits_6_faces_and_12_triangles_with_unit_outward_normals() {
        let dims = FluidDims::new(1, 1, 1, 0.5, Vec3::new(1.0, 2.0, 3.0)).unwrap();
        let fill = [1.0];
        let mesh = extract_free_surface_mesh(dims, &fill, None, None, FluidSurfaceMode::Voxel);
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);

        let centre = [1.25_f32, 2.25_f32, 3.25_f32];
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            for v in [v0, v1, v2] {
                let len = (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                    .sqrt();
                assert!((len - 1.0).abs() < 1e-6, "unit normal expected, got {len}");
            }
            let e1 = [v1.pos[0] - v0.pos[0], v1.pos[1] - v0.pos[1], v1.pos[2] - v0.pos[2]];
            let e2 = [v2.pos[0] - v0.pos[0], v2.pos[1] - v0.pos[1], v2.pos[2] - v0.pos[2]];
            let cross =
                [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            let dot_n = cross[0] * v0.normal[0] + cross[1] * v0.normal[1] + cross[2] * v0.normal[2];
            assert!(dot_n > 0.0, "CCW winding must match outward normal: dot={dot_n}");
            let from_centre = [v0.pos[0] - centre[0], v0.pos[1] - centre[1], v0.pos[2] - centre[2]];
            let outward =
                from_centre[0] * v0.normal[0] + from_centre[1] * v0.normal[1] + from_centre[2] * v0.normal[2];
            assert!(outward > 0.0, "normal must point outward from cell centre");
        }
    }

    #[test]
    fn voxel_mode_2x2x2_block_culls_interior_faces_to_24_exposed_quads() {
        let dims = FluidDims::new(4, 4, 4, 0.25, Vec3::ZERO).unwrap();
        let mut fill = vec![0.0_f64; dims.cell_count()];
        for k in 1..=2 {
            for j in 1..=2 {
                for i in 1..=2 {
                    fill[dims.cell_idx(i, j, k)] = 1.0;
                }
            }
        }
        let mesh = extract_free_surface_mesh(dims, &fill, None, None, FluidSurfaceMode::Voxel);
        // 8 cells * 6 faces = 48 faces total; 12 shared interior faces * 2 = 24 culled -> 24 exposed quads.
        assert_eq!(mesh.vertices.len(), 24 * 4);
        assert_eq!(mesh.indices.len(), 24 * 6);
    }

    #[test]
    fn smooth_mode_flat_plane_matches_zero_level_set_and_upward_normal() {
        let dims = FluidDims::new(10, 10, 10, 0.2, Vec3::new(-1.0, -1.0, 0.0)).unwrap();
        let z_plane = 0.93_f64;
        let mut fill = vec![0.0_f64; dims.cell_count()];
        let mut level_set = vec![0.0_f64; dims.cell_count()];
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let c = dims.cell_centre(i, j, k);
                    let idx = dims.cell_idx(i, j, k);
                    let phi = c.z - z_plane;
                    level_set[idx] = phi;
                    fill[idx] = if phi < 0.0 { 1.0 } else { 0.0 };
                }
            }
        }

        let mesh = extract_free_surface_mesh(dims, &fill, Some(&level_set), None, FluidSurfaceMode::Smooth);
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        for v in &mesh.vertices {
            assert!(
                (f64::from(v.pos[2]) - z_plane).abs() < 1e-5,
                "vertex z={} must lie on plane {z_plane}",
                v.pos[2]
            );
            assert!(v.normal[0].abs() < 1e-5);
            assert!(v.normal[1].abs() < 1e-5);
            assert!((v.normal[2] - 1.0).abs() < 1e-5, "normal={:?}", v.normal);
        }
        // Check CCW winding matches +z normal on every triangle.
        for tri in mesh.indices.as_chunks::<3>().0 {
            let p0 = mesh.vertices[tri[0] as usize].pos;
            let p1 = mesh.vertices[tri[1] as usize].pos;
            let p2 = mesh.vertices[tri[2] as usize].pos;
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            assert!(cz > 0.0, "flat plane triangle winding must face +z: cz={cz}");
        }
    }

    #[test]
    fn smooth_mode_sphere_level_set_matches_radius_and_outward_normals() {
        let dims = FluidDims::new(16, 16, 16, 0.125, Vec3::new(-1.0, -1.0, -1.0)).unwrap();
        let radius = 0.55_f64;
        let mut fill = vec![0.0_f64; dims.cell_count()];
        let mut level_set = vec![0.0_f64; dims.cell_count()];
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let c = dims.cell_centre(i, j, k);
                    let idx = dims.cell_idx(i, j, k);
                    let phi = c.length() - radius;
                    level_set[idx] = phi;
                    fill[idx] = if phi < 0.0 { 1.0 } else { 0.0 };
                }
            }
        }

        let mesh = extract_free_surface_mesh(dims, &fill, Some(&level_set), None, FluidSurfaceMode::Smooth);
        assert!(mesh.vertices.len() > 100);
        assert!(mesh.indices.len() > 300);

        for v in &mesh.vertices {
            let r = (f64::from(v.pos[0]).powi(2) + f64::from(v.pos[1]).powi(2) + f64::from(v.pos[2]).powi(2))
                .sqrt();
            assert!(
                (r - radius).abs() < 0.3 * dims.h,
                "vertex radius {r} deviates too far from {radius} (h={})",
                dims.h
            );
            let radial = [v.pos[0] as f64 / r, v.pos[1] as f64 / r, v.pos[2] as f64 / r];
            let dot = radial[0] * f64::from(v.normal[0])
                + radial[1] * f64::from(v.normal[1])
                + radial[2] * f64::from(v.normal[2]);
            assert!(dot > 0.95, "sphere normal {:?} must align outward (dot={dot})", v.normal);
        }
        // Check consistent outward triangle orientation.
        for tri in mesh.indices.as_chunks::<3>().0 {
            let p0 = mesh.vertices[tri[0] as usize].pos;
            let p1 = mesh.vertices[tri[1] as usize].pos;
            let p2 = mesh.vertices[tri[2] as usize].pos;
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross =
                [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
            let dot = cross[0] * cx + cross[1] * cy + cross[2] * cz;
            assert!(dot > 0.0, "sphere triangle winding must be outward CCW: dot={dot}");
        }
    }

    #[test]
    fn octree_wireframe_respects_max_box_cap_and_encodes_levels() {
        let dims = OctreeDims::new(Vec3::new(-1.0, -1.0, 0.0), 2.0, 3).unwrap();
        let regions = [RefinementRegion::box_around(Vec3::new(0.0, 0.0, 1.0), 0.2, 0)];
        let grid = OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap();
        assert!(grid.leaf_count() > 8);

        let all = extract_octree_wireframe_lines(&grid, DEFAULT_MAX_OCTREE_WIRE_BOXES);
        assert_eq!(all.len(), grid.leaf_count() * 24);

        let levels_present: std::collections::BTreeSet<u8> = all.iter().map(|v| v.level).collect();
        assert!(levels_present.len() >= 2, "graded octree must encode multiple refinement levels");
        assert!(levels_present.contains(&0));
        for v in &all {
            assert_eq!(v.colour, octree_level_colour(v.level, dims.max_level));
            assert!(v.colour.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }

        let cap = 5usize;
        let capped = extract_octree_wireframe_lines(&grid, cap);
        assert_eq!(capped.len(), cap * 24);
        assert_eq!(capped, all[..cap * 24]);

        assert!(extract_octree_wireframe_lines(&grid, 0).is_empty());
    }
}
