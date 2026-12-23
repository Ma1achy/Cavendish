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

impl super::free_surface::ClsvofGrid {
    /// Extracts a purely visual [`FluidFreeSurfaceData`] snapshot from this CLSVOF grid without
    /// modifying solver state or physics.
    #[must_use]
    pub fn to_free_surface_data(&self) -> FluidFreeSurfaceData {
        FluidFreeSurfaceData {
            dims: self.dims,
            fill: self.fill.clone(),
            level_set: Some(self.phi_ls.clone()),
            solid: Some(self.mask.solid.clone()),
        }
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
fn is_cell_solid_or_oob(dims: FluidDims, solid: Option<&[u8]>, gi: isize, gj: isize, gk: isize) -> bool {
    if gi < 0
        || gj < 0
        || gk < 0
        || gi >= dims.nx as isize
        || gj >= dims.ny as isize
        || gk >= dims.nz as isize
    {
        return true;
    }
    is_solid_cell(solid, dims.cell_idx(gi as usize, gj as usize, gk as usize))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn phi_at_signed(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
    gi: isize,
    gj: isize,
    gk: isize,
    fallback_air: f64,
) -> f64 {
    if is_cell_solid_or_oob(dims, solid, gi, gj, gk) {
        return fallback_air;
    }
    let idx = dims.cell_idx(gi as usize, gj as usize, gk as usize);
    let raw = match level_set {
        Some(ls) => ls[idx],
        None => {
            let f = fill[idx];
            if f.is_finite() { 0.5 - f } else { fallback_air }
        }
    };
    if raw.is_finite() { raw } else { fallback_air }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn phi_grad_at_signed(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
    gi: isize,
    gj: isize,
    gk: isize,
    fallback_air: f64,
) -> [f64; 3] {
    let inv_h = 1.0 / dims.h;
    let c = phi_at_signed(dims, fill, level_set, solid, gi, gj, gk, fallback_air);

    let axis_grad = |di: isize, dj: isize, dk: isize| -> f64 {
        let has_m = !is_cell_solid_or_oob(dims, solid, gi - di, gj - dj, gk - dk);
        let has_p = !is_cell_solid_or_oob(dims, solid, gi + di, gj + dj, gk + dk);
        match (has_m, has_p) {
            (true, true) => {
                0.5 * (phi_at_signed(dims, fill, level_set, solid, gi + di, gj + dj, gk + dk, fallback_air)
                    - phi_at_signed(dims, fill, level_set, solid, gi - di, gj - dj, gk - dk, fallback_air))
                    * inv_h
            }
            (false, true) => {
                (phi_at_signed(dims, fill, level_set, solid, gi + di, gj + dj, gk + dk, fallback_air) - c)
                    * inv_h
            }
            (true, false) => {
                (c - phi_at_signed(dims, fill, level_set, solid, gi - di, gj - dj, gk - dk, fallback_air))
                    * inv_h
            }
            (false, false) => 0.0,
        }
    };

    [axis_grad(1, 0, 0), axis_grad(0, 1, 0), axis_grad(0, 0, 1)]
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

fn push_non_degenerate_tri(vertices: &[SurfaceMeshVertex], indices: &mut Vec<u32>, a: u32, b: u32, c: u32) {
    if a == b || b == c || a == c {
        return;
    }
    let p0 = vertices[a as usize].pos;
    let p1 = vertices[b as usize].pos;
    let p2 = vertices[c as usize].pos;
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cross = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let len2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if len2 > 1.0e-18 {
        indices.extend_from_slice(&[a, b, c]);
    }
}

#[allow(clippy::too_many_lines)]
fn extract_smooth_surface_nets(
    dims: FluidDims,
    fill: &[f64],
    level_set: Option<&[f64]>,
    solid: Option<&[u8]>,
) -> FluidSurfaceMesh {
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    if nx == 0 || ny == 0 || nz == 0 {
        return FluidSurfaceMesh::default();
    }
    // Pad by one virtual air/wall layer (-1..=nx-1 in dual coordinates) so liquid close to domain
    // boundaries and solid obstacles caps seamlessly without open holes or 0.5-1.5 cell gaps.
    let dx = nx + 1;
    let dy = ny + 1;
    let dz = nz + 1;
    let dual_idx = |di: usize, dj: usize, dk: usize| (dk * dy + dj) * dx + di;

    let mut cell_vertex = vec![INVALID_VERTEX; dx * dy * dz];
    let mut vertices = Vec::with_capacity(dx * dy);

    let h = dims.h;
    let fallback_air = if level_set.is_some() { 0.5 * h } else { 0.5 };
    let ox = dims.origin.x;
    let oy = dims.origin.y;
    let oz = dims.origin.z;

    for dk in 0..dz {
        let ck = dk as isize - 1;
        for dj in 0..dy {
            let cj = dj as isize - 1;
            for di in 0..dx {
                let ci = di as isize - 1;
                let mut corners = [0.0_f64; 8];
                let mut wall_flags = [false; 8];
                let mut mask = 0u8;
                let mut has_wall = false;

                for bit in 0..8 {
                    let gi = ci + (bit & 1) as isize;
                    let gj = cj + ((bit >> 1) & 1) as isize;
                    let gk = ck + ((bit >> 2) & 1) as isize;
                    let is_wall = is_cell_solid_or_oob(dims, solid, gi, gj, gk);
                    wall_flags[bit] = is_wall;
                    has_wall |= is_wall;
                    let val = phi_at_signed(dims, fill, level_set, solid, gi, gj, gk, fallback_air);
                    corners[bit] = val;
                    if !is_wall && val < 0.0 {
                        mask |= 1u8 << bit;
                    }
                }

                if mask == 0 || mask == 0xff {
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
                    let t = if wall_flags[a] || wall_flags[b] {
                        // Liquid-to-solid or liquid-to-domain-boundary crossing terminates at the cell face.
                        0.5
                    } else {
                        let pa = corners[a];
                        let pb = corners[b];
                        let denom = pb - pa;
                        if denom.abs() > 1.0e-30 { (-pa / denom).clamp(0.0, 1.0) } else { 0.5 }
                    };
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

                let grad = if !has_wall {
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
                        let gi = ci + (bit & 1) as isize;
                        let gj = cj + ((bit >> 1) & 1) as isize;
                        let gk = ck + ((bit >> 2) & 1) as isize;
                        *dst = phi_grad_at_signed(dims, fill, level_set, solid, gi, gj, gk, fallback_air);
                    }
                    trilinear_vec3(&corner_grads, u, v, w)
                } else {
                    // Derive outward boundary normal from liquid vs outside/wall corner occupancy so
                    // side/bottom walls point outward rather than tracking an unrelated top-surface phi.
                    let mut pseudo = [0.5_f64; 8];
                    for (bit, dst) in pseudo.iter_mut().enumerate() {
                        if (mask >> bit) & 1 != 0 {
                            *dst = -0.5;
                        }
                    }
                    trilinear_eval_and_grad(&pseudo, u, v, w).1
                };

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
                cell_vertex[dual_idx(di, dj, dk)] = v_idx;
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
        let dx_v = pa[0] - pb[0];
        let dy_v = pa[1] - pb[1];
        let dz_v = pa[2] - pb[2];
        dx_v * dx_v + dy_v * dy_v + dz_v * dz_v
    };

    let mut emit_quad = |v00: u32, v10: u32, v11: u32, v01: u32, flip: bool| {
        if v00 == INVALID_VERTEX || v10 == INVALID_VERTEX || v11 == INVALID_VERTEX || v01 == INVALID_VERTEX {
            return;
        }
        let split_00_11 = dist_sq(v00, v11) <= dist_sq(v10, v01);
        match (split_00_11, flip) {
            (true, false) => {
                push_non_degenerate_tri(&vertices, &mut indices, v00, v10, v11);
                push_non_degenerate_tri(&vertices, &mut indices, v00, v11, v01);
            }
            (true, true) => {
                push_non_degenerate_tri(&vertices, &mut indices, v00, v11, v10);
                push_non_degenerate_tri(&vertices, &mut indices, v00, v01, v11);
            }
            (false, false) => {
                push_non_degenerate_tri(&vertices, &mut indices, v10, v11, v01);
                push_non_degenerate_tri(&vertices, &mut indices, v10, v01, v00);
            }
            (false, true) => {
                push_non_degenerate_tri(&vertices, &mut indices, v10, v01, v11);
                push_non_degenerate_tri(&vertices, &mut indices, v10, v00, v01);
            }
        }
    };

    let is_liquid = |gi: isize, gj: isize, gk: isize| -> bool {
        !is_cell_solid_or_oob(dims, solid, gi, gj, gk)
            && phi_at_signed(dims, fill, level_set, solid, gi, gj, gk, fallback_air) < 0.0
    };

    for k in -1..(nz as isize) {
        for j in -1..(ny as isize) {
            for i in -1..(nx as isize) {
                let in_c = is_liquid(i, j, k);

                // X-edge: (i, j, k) -> (i+1, j, k), shared by 4 dual cells around X.
                if j >= 0 && k >= 0 {
                    let in_n = is_liquid(i + 1, j, k);
                    if in_c != in_n {
                        let di = (i + 1) as usize;
                        let dj = j as usize;
                        let dk = k as usize;
                        emit_quad(
                            cell_vertex[dual_idx(di, dj, dk)],
                            cell_vertex[dual_idx(di, dj + 1, dk)],
                            cell_vertex[dual_idx(di, dj + 1, dk + 1)],
                            cell_vertex[dual_idx(di, dj, dk + 1)],
                            !in_c,
                        );
                    }
                }

                // Y-edge: (i, j, k) -> (i, j+1, k), shared by 4 dual cells around Y.
                if i >= 0 && k >= 0 {
                    let in_n = is_liquid(i, j + 1, k);
                    if in_c != in_n {
                        let di = i as usize;
                        let dj = (j + 1) as usize;
                        let dk = k as usize;
                        // (c10 - c00) x (c11 - c00) points along -Y, so +Y outward flips when in_c is true.
                        emit_quad(
                            cell_vertex[dual_idx(di, dj, dk)],
                            cell_vertex[dual_idx(di + 1, dj, dk)],
                            cell_vertex[dual_idx(di + 1, dj, dk + 1)],
                            cell_vertex[dual_idx(di, dj, dk + 1)],
                            in_c,
                        );
                    }
                }

                // Z-edge: (i, j, k) -> (i, j, k+1), shared by 4 dual cells around Z.
                if i >= 0 && j >= 0 {
                    let in_n = is_liquid(i, j, k + 1);
                    if in_c != in_n {
                        let di = i as usize;
                        let dj = j as usize;
                        let dk = (k + 1) as usize;
                        emit_quad(
                            cell_vertex[dual_idx(di, dj, dk)],
                            cell_vertex[dual_idx(di + 1, dj, dk)],
                            cell_vertex[dual_idx(di + 1, dj + 1, dk)],
                            cell_vertex[dual_idx(di, dj + 1, dk)],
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

fn extract_octree_wireframe_lines_with_origin(
    grid: &OctreeGrid,
    max_boxes: usize,
    origin: [f64; 3],
) -> Vec<OctreeWireVertex> {
    let count = grid.leaves().len().min(max_boxes);
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count * 24);
    let h_min = grid.dims.finest_pitch();
    let [ox, oy, oz] = origin;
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

/// Extracts world-space wireframe line-list vertices (12 edges = 24 vertices per leaf box) for an
/// [`OctreeGrid`], capped deterministically at `max_boxes` leaves.
#[must_use]
pub fn extract_octree_wireframe_lines(grid: &OctreeGrid, max_boxes: usize) -> Vec<OctreeWireVertex> {
    let o = grid.dims.origin;
    extract_octree_wireframe_lines_with_origin(grid, max_boxes, [o.x, o.y, o.z])
}

/// Extracts local-origin (`[0, 0, 0]`-relative) wireframe line-list vertices for an
/// [`OctreeGrid`], preserving sub-millimetre `f32` precision at planetary origins before camera
/// translation in shaders.
#[must_use]
pub fn extract_octree_wireframe_lines_local(grid: &OctreeGrid, max_boxes: usize) -> Vec<OctreeWireVertex> {
    extract_octree_wireframe_lines_with_origin(grid, max_boxes, [0.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3;
    use crate::fluid::SolidMask;
    use crate::fluid::free_surface::{ClsvofGrid, FreeSurfaceParams};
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

        let min_x = dims.origin.x;
        let max_x = dims.origin.x + dims.nx as f64 * dims.h;
        let min_y = dims.origin.y;
        let max_y = dims.origin.y + dims.ny as f64 * dims.h;
        let mut interior_top_count = 0usize;
        for v in &mesh.vertices {
            assert!(
                f64::from(v.pos[0]) >= min_x - 1e-6 && f64::from(v.pos[0]) <= max_x + 1e-6,
                "vertex x={} escaped domain [{min_x}, {max_x}]",
                v.pos[0]
            );
            assert!(
                f64::from(v.pos[1]) >= min_y - 1e-6 && f64::from(v.pos[1]) <= max_y + 1e-6,
                "vertex y={} escaped domain [{min_y}, {max_y}]",
                v.pos[1]
            );
            let is_interior_xy = f64::from(v.pos[0]) > min_x + dims.h
                && f64::from(v.pos[0]) < max_x - dims.h
                && f64::from(v.pos[1]) > min_y + dims.h
                && f64::from(v.pos[1]) < max_y - dims.h;
            if is_interior_xy && f64::from(v.pos[2]) > dims.origin.z + 0.5 * dims.h {
                interior_top_count += 1;
                assert!(
                    (f64::from(v.pos[2]) - z_plane).abs() < 1e-5,
                    "top vertex z={} must lie on plane {z_plane}",
                    v.pos[2]
                );
                assert!(v.normal[0].abs() < 1e-5);
                assert!(v.normal[1].abs() < 1e-5);
                assert!((v.normal[2] - 1.0).abs() < 1e-5, "normal={:?}", v.normal);
            }
        }
        assert!(interior_top_count >= 16);

        // Check CCW winding agrees with vertex outward normals on every triangle.
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            let e1 = [v1.pos[0] - v0.pos[0], v1.pos[1] - v0.pos[1], v1.pos[2] - v0.pos[2]];
            let e2 = [v2.pos[0] - v0.pos[0], v2.pos[1] - v0.pos[1], v2.pos[2] - v0.pos[2]];
            let cross =
                [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            let nx = v0.normal[0] + v1.normal[0] + v2.normal[0];
            let ny = v0.normal[1] + v1.normal[1] + v2.normal[1];
            let nz = v0.normal[2] + v1.normal[2] + v2.normal[2];
            let dot = cross[0] * nx + cross[1] * ny + cross[2] * nz;
            assert!(dot > 0.0, "flat tank triangle winding must match outward normal: dot={dot}");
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
    fn smooth_mode_caps_domain_boundaries_on_liquid_box() {
        // Fill all cells in a 4x4x4 box touching all 6 domain walls: boundary padding must emit a closed
        // watertight hull rather than returning an empty or open-sided mesh.
        let dims = FluidDims::new(4, 4, 4, 0.25, Vec3::ZERO).unwrap();
        let fill = vec![1.0_f64; dims.cell_count()];
        let level_set = vec![-0.5 * dims.h; dims.cell_count()];
        let mesh = extract_free_surface_mesh(dims, &fill, Some(&level_set), None, FluidSurfaceMode::Smooth);
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());

        // Check all 6 boundary faces are represented and closed by Euler edge pairing (every directed
        // edge appears with an opposite twin in a closed manifold).
        let mut edges = std::collections::HashMap::<(u32, u32), usize>::new();
        for tri in mesh.indices.as_chunks::<3>().0 {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((a, b)).or_insert(0) += 1;
            }
        }
        for &(a, b) in edges.keys() {
            assert_eq!(edges.get(&(b, a)).copied().unwrap_or(0), 1, "open boundary edge ({a}, {b})");
        }
    }

    #[test]
    fn smooth_mode_meets_solid_wall_without_gaps() {
        // Solid wall for i < 2 (x <= 0.4), liquid for i >= 2 & z < 0.7 (h = 0.2).
        let dims = FluidDims::new(6, 6, 6, 0.2, Vec3::ZERO).unwrap();
        let mut fill = vec![0.0_f64; dims.cell_count()];
        let mut level_set = vec![0.5 * dims.h; dims.cell_count()];
        let mut solid = vec![0u8; dims.cell_count()];
        let z_plane = 0.7_f64;
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.cell_idx(i, j, k);
                    if i < 2 {
                        solid[idx] = 1;
                        continue;
                    }
                    let c = dims.cell_centre(i, j, k);
                    let phi = c.z - z_plane;
                    level_set[idx] = phi;
                    fill[idx] = if phi < 0.0 { 1.0 } else { 0.0 };
                }
            }
        }

        let mesh =
            extract_free_surface_mesh(dims, &fill, Some(&level_set), Some(&solid), FluidSurfaceMode::Smooth);
        assert!(!mesh.vertices.is_empty());
        let min_x = mesh.vertices.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min);
        assert!(
            (min_x - 0.4).abs() < 1e-5,
            "smooth surface must meet solid wall x=0.4 cleanly without 0.5-1.5 cell gap, got min_x={min_x}"
        );
        // Must have closed edges (every directed edge paired).
        let mut edges = std::collections::HashMap::<(u32, u32), usize>::new();
        for tri in mesh.indices.as_chunks::<3>().0 {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((a, b)).or_insert(0) += 1;
            }
        }
        for &(a, b) in edges.keys() {
            assert_eq!(
                edges.get(&(b, a)).copied().unwrap_or(0),
                1,
                "unpaired edge near solid wall ({a}, {b})"
            );
        }
    }

    #[test]
    fn smooth_mode_fill_only_without_level_set_and_empty_inputs() {
        let dims = FluidDims::new(4, 4, 4, 0.25, Vec3::ZERO).unwrap();
        // Empty all-air returns empty meshes in both modes.
        let air = vec![0.0_f64; dims.cell_count()];
        assert!(
            extract_free_surface_mesh(dims, &air, None, None, FluidSurfaceMode::Smooth).indices.is_empty()
        );
        assert!(
            extract_free_surface_mesh(dims, &air, None, None, FluidSurfaceMode::Voxel).indices.is_empty()
        );

        // Fill-only Smooth mode (`level_set = None`) around bottom half liquid.
        let mut fill = vec![0.0_f64; dims.cell_count()];
        for k in 0..2 {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    fill[dims.cell_idx(i, j, k)] = 1.0;
                }
            }
        }
        let mesh = extract_free_surface_mesh(dims, &fill, None, None, FluidSurfaceMode::Smooth);
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        // Interior top surface sits right at k = 1..2 boundary (z = 0.5).
        assert!(mesh.vertices.iter().any(|v| (v.pos[2] - 0.5).abs() < 1e-5 && v.normal[2] > 0.99));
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

    #[test]
    fn octree_wireframe_local_preserves_sub_mm_precision_at_large_origin() {
        // At 1e7 m planetary origin, f32 world positions lose ~1 m ULP; local extraction keeps exact mm.
        let dims = OctreeDims::new(Vec3::new(1.0e7, -2.0e7, 5.0e6), 0.008, 3).unwrap();
        let grid = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let local = extract_octree_wireframe_lines_local(&grid, DEFAULT_MAX_OCTREE_WIRE_BOXES);
        assert_eq!(local.len(), grid.leaf_count() * 24);
        let max_coord = local.iter().flat_map(|v| v.pos).fold(0.0_f32, |m, x| m.max(x.abs()));
        assert!((max_coord - 0.008).abs() < 1e-6, "local domain extent must stay 8 mm, got {max_coord}");
        let min_span = local
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[a, b]| {
                ((b.pos[0] - a.pos[0]).powi(2)
                    + (b.pos[1] - a.pos[1]).powi(2)
                    + (b.pos[2] - a.pos[2]).powi(2))
                .sqrt()
            })
            .fold(f32::INFINITY, f32::min);
        assert!(
            (min_span - dims.finest_pitch() as f32).abs() < 1e-6,
            "local edge length must preserve sub-mm pitch, got {min_span}"
        );
    }

    #[test]
    fn clsvof_grid_to_free_surface_data_extracts_smooth_and_voxel_meshes() {
        let dims = FluidDims::new(6, 6, 6, 0.2, Vec3::ZERO).unwrap();
        let mask = SolidMask::sealed_box(dims);
        let mut grid = ClsvofGrid::new(dims, mask, FreeSurfaceParams::default()).unwrap();
        grid.set_flat_surface(0.65).unwrap();
        let fs = grid.to_free_surface_data();
        assert_eq!(fs.dims, dims);
        assert_eq!(fs.fill.len(), dims.cell_count());
        assert!(fs.level_set.is_some());
        assert!(fs.solid.is_some());

        let smooth = fs.extract_mesh(FluidSurfaceMode::Smooth);
        let voxel = fs.extract_mesh(FluidSurfaceMode::Voxel);
        assert!(!smooth.indices.is_empty());
        assert!(!voxel.indices.is_empty());
    }
}
