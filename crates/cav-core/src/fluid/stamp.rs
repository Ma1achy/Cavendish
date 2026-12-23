//! Conservative cut-cell volume-fraction, face-aperture, and rigid-body velocity stamping
//! (`docs/research/fluids.md` §§1, 7, 12; `TASK-S8-02`).
//!
//! Maps moving rigid bodies ([`StampedBody`]) onto a uniform [`FluidDims`] MAC grid:
//! - Solid volume fractions `f_s in [0, 1]` and fluid fractions `vol_frac = 1 - f_s in [0, 1]`.
//! - Open-face apertures `ax, ay, az in [0, 1]`, keeping every face touching a `solid == 1` cell
//!   closed (`a_f = 0`) so the discrete Poisson–Helmholtz matrix remains symmetric positive
//!   semi-definite with homogeneous Neumann boundary conditions.
//! - Rigid-body face velocities `(u_body_x, u_body_y, u_body_z)` evaluated at the solid-face
//!   centroid (reducing to the face centre on fully occluded faces), guaranteeing exact discrete
//!   incompressibility `div((1 - a) u_body) == 0` for pure rotation of axisymmetric shapes and
//!   zero net sealed-box volume flux `sum_fluid div(a u* + (1 - a) u_body) == 0`.

use std::f64::consts::PI;

use super::{FluidDims, FluidError, SolidMask};
use crate::Vec3;

/// Threshold below which a cell's remaining fluid volume fraction or face-aperture sum is treated
/// as completely solid (`solid = 1`) for the pressure Poisson solver. Chosen well above
/// `f32::EPS_DIAG` (`1e-10`) so no non-solid cell in `FluidGridF32` is ever skipped by the
/// Red-Black smoother.
const SOLID_EPS: f64 = 1e-8;

/// 8-point Gauss–Legendre quadrature nodes and weights on `[-1, 1]`.
pub(crate) const GL8_NODES: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];

pub(crate) const GL8_WEIGHTS: [f64; 8] = [
    0.101_228_536_290_376_3,
    0.222_381_034_453_374_5,
    0.313_706_645_877_887_3,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

/// 16-point Gauss–Legendre nodes and weights on `[-1, 1]`.
pub(crate) const GL16_NODES: [f64; 16] = [
    -0.989_400_934_991_649_9,
    -0.944_575_023_073_232_6,
    -0.865_631_202_387_831_8,
    -0.755_404_408_355_003,
    -0.617_876_244_402_643_8,
    -0.458_016_777_657_227_4,
    -0.281_603_550_779_258_9,
    -0.095_012_509_837_637_4,
    0.095_012_509_837_637_4,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_4,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

pub(crate) const GL16_WEIGHTS: [f64; 16] = [
    0.027_152_459_411_754_1,
    0.062_253_523_938_647_9,
    0.095_158_511_682_492_8,
    0.124_628_971_255_533_9,
    0.149_595_988_816_576_7,
    0.169_156_519_395_002_5,
    0.182_603_415_044_923_6,
    0.189_450_610_455_068_5,
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_6,
    0.169_156_519_395_002_5,
    0.149_595_988_816_576_7,
    0.124_628_971_255_533_9,
    0.095_158_511_682_492_8,
    0.062_253_523_938_647_9,
    0.027_152_459_411_754_1,
];

/// Geometric primitive for conservative moving-body stamping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BodyShape {
    /// Solid sphere of radius `radius` (metres) centred at [`StampedBody::centre`].
    Sphere {
        /// Sphere radius, metres (`> 0.0`).
        radius: f64,
    },
    /// Axis-aligned rectangular box with half-extents `[hx, hy, hz]` (metres).
    Box {
        /// Half-extents along `x, y, z`, metres (all `> 0.0`).
        half_extents: Vec3,
    },
    /// Axis-aligned circular cylinder with symmetry axis along `+z`.
    Cylinder {
        /// Cylinder radius in the `xy`-plane, metres (`> 0.0`).
        radius: f64,
        /// Half-height along `z`, metres (`> 0.0`).
        half_height: f64,
    },
}

impl BodyShape {
    /// Validates shape dimensions for positivity and finiteness.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any dimension is non-positive or non-finite.
    pub fn validate(&self) -> Result<(), FluidError> {
        match *self {
            Self::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 || !(radius * radius).is_finite() {
                    return Err(FluidError::InvalidParams(format!(
                        "sphere radius must be positive, finite, and square-finite, got {radius}"
                    )));
                }
            }
            Self::Box { half_extents } => {
                let vol_finite = (half_extents.x * half_extents.y * half_extents.z).is_finite();
                if !half_extents.x.is_finite()
                    || !half_extents.y.is_finite()
                    || !half_extents.z.is_finite()
                    || !vol_finite
                    || half_extents.x <= 0.0
                    || half_extents.y <= 0.0
                    || half_extents.z <= 0.0
                {
                    return Err(FluidError::InvalidParams(format!(
                        "box half_extents must all be positive and finite, got {half_extents:?}"
                    )));
                }
            }
            Self::Cylinder { radius, half_height } => {
                if !radius.is_finite()
                    || radius <= 0.0
                    || !(radius * radius).is_finite()
                    || !half_height.is_finite()
                    || half_height <= 0.0
                    || !(radius * radius * half_height).is_finite()
                {
                    return Err(FluidError::InvalidParams(format!(
                        "cylinder radius and half_height must be positive and finite, got r={radius}, hh={half_height}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Analytic volume of the shape, cubic metres.
    #[must_use]
    pub fn analytic_volume(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => (4.0 / 3.0) * PI * radius * radius * radius,
            Self::Box { half_extents } => 8.0 * half_extents.x * half_extents.y * half_extents.z,
            Self::Cylinder { radius, half_height } => 2.0 * PI * radius * radius * half_height,
        }
    }

    /// Exact signed distance at body-local coordinates `local_pos` (`< 0` inside, `> 0` outside).
    #[must_use]
    pub fn sdf(&self, local_pos: Vec3) -> f64 {
        match *self {
            Self::Sphere { radius } => local_pos.length() - radius,
            Self::Box { half_extents } => {
                let qx = local_pos.x.abs() - half_extents.x;
                let qy = local_pos.y.abs() - half_extents.y;
                let qz = local_pos.z.abs() - half_extents.z;
                let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt();
                let inside = qx.max(qy.max(qz)).min(0.0);
                out + inside
            }
            Self::Cylinder { radius, half_height } => {
                let dr = local_pos.x.hypot(local_pos.y) - radius;
                let dz = local_pos.z.abs() - half_height;
                let out = (dr.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
                let inside = dr.max(dz).min(0.0);
                out + inside
            }
        }
    }

    /// Axis-aligned bounding half-extents around the body centre, metres.
    #[must_use]
    pub const fn bounding_half_extents(&self) -> Vec3 {
        match *self {
            Self::Sphere { radius } => Vec3::new(radius, radius, radius),
            Self::Box { half_extents } => half_extents,
            Self::Cylinder { radius, half_height } => Vec3::new(radius, radius, half_height),
        }
    }
}

/// Moving rigid body to stamp conservatively onto a [`super::MacGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StampedBody {
    /// Geometric shape of the rigid body.
    pub shape: BodyShape,
    /// World-space centre of mass, metres.
    pub centre: Vec3,
    /// Linear translational velocity, m/s.
    pub velocity: Vec3,
    /// Angular velocity around `centre`, rad/s.
    pub angular_velocity: Vec3,
    /// Uniform bulk mass density, `kg/m^3`.
    pub density_kg_m3: f64,
}

impl StampedBody {
    /// Validates shape, kinematics, and density.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is non-finite or out of range.
    pub fn validate(&self) -> Result<(), FluidError> {
        self.shape.validate()?;
        for (name, v) in [
            ("centre", self.centre),
            ("velocity", self.velocity),
            ("angular_velocity", self.angular_velocity),
        ] {
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                return Err(FluidError::InvalidParams(format!("{name} must be finite, got {v:?}")));
            }
        }
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "density_kg_m3 must be finite and >= 0, got {}",
                self.density_kg_m3
            )));
        }
        Ok(())
    }

    /// Evaluates rigid-body velocity `v + omega x (pos - centre)` at world position `pos`.
    #[must_use]
    #[inline]
    pub fn velocity_at(&self, pos: Vec3) -> Vec3 {
        let r = pos - self.centre;
        self.velocity + self.angular_velocity.cross(r)
    }

    /// Analytic total mass `V_body * density_kg_m3`, kg.
    #[must_use]
    pub fn mass_kg(&self) -> f64 {
        self.shape.analytic_volume() * self.density_kg_m3
    }
}

/// Control-arm selector for conservative stamping and moving-body projection tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StampControl {
    /// Production conservative cut-cell stamping and coupled moving-body projection.
    #[default]
    None,
    /// Deliberately broken control: naive binary cell-centre stamping (`f_s in {0, 1}`).
    BinaryStaircaseControl,
    /// Deliberately broken control: omits the moving-body flux term `div((1 - a) u_body)` in the
    /// pressure Poisson RHS.
    ZeroBodyFluxControl,
    /// Deliberately broken control: injects a non-divergence-free radial expanding body velocity,
    /// violating sealed-box Poisson compatibility.
    NonZeroNetFluxControl,
}

/// Stamped solid fractions, open-face apertures, and moving-body face velocities on a [`FluidDims`] grid.
#[derive(Clone, Debug, PartialEq)]
pub struct StampedField {
    /// Grid dimensions this stamped field matches.
    pub dims: FluidDims,
    /// Solid cell and open-face mask (`vol_frac = 1 - f_s`).
    pub mask: SolidMask,
    /// Solid volume fraction `f_s = 1 - vol_frac` in `[0.0, 1.0]`, length `nx * ny * nz`.
    pub solid_frac: Vec<f64>,
    /// Moving-body x-face velocity `u_body_x`, length `(nx + 1) * ny * nz`, m/s.
    pub u_body_x: Vec<f64>,
    /// Moving-body y-face velocity `u_body_y`, length `nx * (ny + 1) * nz`, m/s.
    pub u_body_y: Vec<f64>,
    /// Moving-body z-face velocity `u_body_z`, length `nx * ny * (nz + 1)`, m/s.
    pub u_body_z: Vec<f64>,
    /// Per-cell solid mass contribution `sum_bodies(f_s * density_kg_m3)`, `kg/m^3`.
    pub solid_density_kg_m3: Vec<f64>,
    /// Control arm used to produce this stamped field.
    pub control: StampControl,
}

impl StampedField {
    /// Total stamped solid volume `sum(f_s) * h^3`, cubic metres.
    #[must_use]
    pub fn total_solid_volume(&self) -> f64 {
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        self.solid_frac.iter().sum::<f64>() * h3
    }

    /// Total displaced air mass `-rho0 * sum(f_s) * h^3`, kg.
    #[must_use]
    pub fn displaced_air_mass_kg(&self, rho0: f64) -> f64 {
        -rho0 * self.total_solid_volume()
    }

    /// Total stamped solid mass `sum(solid_density_kg_m3) * h^3`, kg.
    #[must_use]
    pub fn total_solid_mass_kg(&self) -> f64 {
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        self.solid_density_kg_m3.iter().sum::<f64>() * h3
    }

    /// Stamped solid-volume-weighted centre of mass `sum(f_s * x_c) / sum(f_s)`, metres.
    /// Returns [`Vec3::ZERO`] when total solid volume is zero.
    #[must_use]
    pub fn solid_centre_of_mass(&self) -> Vec3 {
        let mut num = Vec3::ZERO;
        let mut den = 0.0;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let fs = self.solid_frac[self.dims.cell_idx(i, j, k)];
                    if fs > 0.0 {
                        num = num + self.dims.cell_centre(i, j, k) * fs;
                        den += fs;
                    }
                }
            }
        }
        if den > 0.0 { num * (1.0 / den) } else { Vec3::ZERO }
    }
}

/// Stamps moving rigid bodies onto a sealed domain grid (`SolidMask::sealed_box(dims)`).
///
/// # Errors
/// Returns [`FluidError::InvalidParams`] if any body fails validation.
pub fn stamp_bodies(
    dims: FluidDims,
    bodies: &[StampedBody],
    control: StampControl,
) -> Result<StampedField, FluidError> {
    stamp_bodies_with_base(dims, None, bodies, control)
}

/// Stamps moving rigid bodies onto `dims`, optionally preserving a static obstacle `base_mask`.
///
/// Multi-body overlap precedence: bodies are stamped sequentially in slice order; each body claims
/// up to the remaining unclaimed cell fluid volume (`vol_frac`) and open face aperture (`ax, ay, az`),
/// and overlapping closed faces take the area-weighted average of the contributing bodies.
///
/// # Errors
/// Returns [`FluidError::InvalidParams`] if any body fails validation or [`FluidError::MaskMismatch`]
/// if `base_mask` does not match `dims`.
pub fn stamp_bodies_with_base(
    dims: FluidDims,
    base_mask: Option<&SolidMask>,
    bodies: &[StampedBody],
    control: StampControl,
) -> Result<StampedField, FluidError> {
    for body in bodies {
        body.validate()?;
    }
    if let Some(base) = base_mask
        && base.dims != dims
    {
        return Err(FluidError::MaskMismatch("base SolidMask dimensions do not match FluidDims".into()));
    }

    let cell_count = dims.cell_count();
    let u_count = dims.u_count();
    let v_count = dims.v_count();
    let w_count = dims.w_count();

    let base_solid = base_mask.map(|m| m.solid.as_slice());
    let mut vol_frac = if let Some(m) = base_mask { m.vol_frac.clone() } else { vec![1.0; cell_count] };
    let mut solid_frac = if let Some(m) = base_mask {
        m.vol_frac.iter().map(|&vf| (1.0 - vf).clamp(0.0, 1.0)).collect()
    } else {
        vec![0.0; cell_count]
    };
    let mut solid_density_kg_m3 = vec![0.0; cell_count];

    let mut ax = if let Some(m) = base_mask {
        m.ax.clone()
    } else {
        let mut a = vec![1.0; u_count];
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                a[dims.u_idx(0, j, k)] = 0.0;
                a[dims.u_idx(dims.nx, j, k)] = 0.0;
            }
        }
        a
    };
    let mut ay = if let Some(m) = base_mask {
        m.ay.clone()
    } else {
        let mut a = vec![1.0; v_count];
        for k in 0..dims.nz {
            for i in 0..dims.nx {
                a[dims.v_idx(i, 0, k)] = 0.0;
                a[dims.v_idx(i, dims.ny, k)] = 0.0;
            }
        }
        a
    };
    let mut az = if let Some(m) = base_mask {
        m.az.clone()
    } else {
        let mut a = vec![1.0; w_count];
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                a[dims.w_idx(i, j, 0)] = 0.0;
                a[dims.w_idx(i, j, dims.nz)] = 0.0;
            }
        }
        a
    };

    let mut u_body_x = vec![0.0; u_count];
    let mut u_body_y = vec![0.0; v_count];
    let mut u_body_z = vec![0.0; w_count];

    let mut ux_weight = vec![0.0; u_count];
    let mut uy_weight = vec![0.0; v_count];
    let mut uz_weight = vec![0.0; w_count];
    let mut ux_body_count = vec![0u8; u_count];
    let mut uy_body_count = vec![0u8; v_count];
    let mut uz_body_count = vec![0u8; w_count];
    let mut ux_single_full = vec![false; u_count];
    let mut uy_single_full = vec![false; v_count];
    let mut uz_single_full = vec![false; w_count];

    let h = dims.h;
    let inv_h = 1.0 / h;
    let h2 = h * h;
    let h3 = h2 * h;
    let inv_h2 = 1.0 / h2;
    let inv_h3 = 1.0 / h3;

    let binary_mode = control == StampControl::BinaryStaircaseControl;

    for body in bodies {
        let he = body.shape.bounding_half_extents();
        let bmin = body.centre - he;
        let bmax = body.centre + he;

        let i0 = ((bmin.x - dims.origin.x) * inv_h).floor().max(0.0) as usize;
        let j0 = ((bmin.y - dims.origin.y) * inv_h).floor().max(0.0) as usize;
        let k0 = ((bmin.z - dims.origin.z) * inv_h).floor().max(0.0) as usize;
        let i1 = (((bmax.x - dims.origin.x) * inv_h).ceil() as isize).clamp(0, dims.nx as isize) as usize;
        let j1 = (((bmax.y - dims.origin.y) * inv_h).ceil() as isize).clamp(0, dims.ny as isize) as usize;
        let k1 = (((bmax.z - dims.origin.z) * inv_h).ceil() as isize).clamp(0, dims.nz as isize) as usize;

        if i0 >= i1 || j0 >= j1 || k0 >= k1 {
            continue;
        }

        // 1. Stamp cell volume fractions.
        for k in k0..k1 {
            let z0 = dims.origin.z + k as f64 * h;
            let z1 = z0 + h;
            for j in j0..j1 {
                let y0 = dims.origin.y + j as f64 * h;
                let y1 = y0 + h;
                for i in i0..i1 {
                    let c = dims.cell_idx(i, j, k);
                    if base_solid.is_some_and(|bs| bs[c] != 0) {
                        continue;
                    }
                    let x0 = dims.origin.x + i as f64 * h;
                    let x1 = x0 + h;

                    let fs_raw = if binary_mode {
                        let centre = dims.cell_centre(i, j, k);
                        if body.shape.sdf(centre - body.centre) <= 0.0 { 1.0 } else { 0.0 }
                    } else {
                        shape_cell_solid_volume(body, x0, x1, y0, y1, z0, z1) * inv_h3
                    }
                    .clamp(0.0, 1.0);
                    let fs_body = if fs_raw <= SOLID_EPS {
                        0.0
                    } else if fs_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        fs_raw
                    };

                    if fs_body > 0.0 {
                        let avail = vol_frac[c];
                        let added = fs_body.min(avail);
                        vol_frac[c] = (avail - added).max(0.0);
                        solid_frac[c] += added;
                        solid_density_kg_m3[c] += added * body.density_kg_m3;
                    }
                }
            }
        }

        if binary_mode {
            // BinaryStaircaseControl closes faces adjacent to solid cells after stamping all bodies.
            continue;
        }

        // 2. Stamp x-faces (i in 1..nx, interior only).
        let fi0 = i0.max(1);
        let fi1 = i1.min(dims.nx.saturating_sub(1));
        for k in k0..k1 {
            let z0 = dims.origin.z + k as f64 * h;
            let z1 = z0 + h;
            for j in j0..j1 {
                let y0 = dims.origin.y + j as f64 * h;
                let y1 = y0 + h;
                for i in fi0..=fi1 {
                    let idx = dims.u_idx(i, j, k);
                    if base_mask.is_some_and(|m| m.ax[idx] <= 0.0) {
                        continue;
                    }
                    let xf = dims.origin.x + i as f64 * h;
                    let (area, cy_s, cz_s) = shape_xface_solid_area_and_centroid(body, xf, y0, y1, z0, z1);
                    let f_raw = (area * inv_h2).clamp(0.0, 1.0);
                    let f_face = if f_raw <= SOLID_EPS {
                        0.0
                    } else if f_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        f_raw
                    };
                    if f_face > 0.0 {
                        let open = ax[idx];
                        let occ = f_face.min(open);
                        ax[idx] = (open - occ).max(0.0);
                        let vel_pos = Vec3::new(xf, cy_s, cz_s);
                        let vel = body_velocity_with_control(body, vel_pos, control).x;
                        let w_old = ux_weight[idx];
                        let w_new = w_old + occ;
                        if w_new > 0.0 {
                            u_body_x[idx] = (u_body_x[idx] * w_old + vel * occ) / w_new;
                            ux_weight[idx] = w_new;
                            ux_body_count[idx] = ux_body_count[idx].saturating_add(1);
                            if f_face >= 1.0 - SOLID_EPS && w_old == 0.0 {
                                ux_single_full[idx] = true;
                            }
                        }
                    }
                }
            }
        }

        // 3. Stamp y-faces (j in 1..ny, interior only).
        let fj0 = j0.max(1);
        let fj1 = j1.min(dims.ny.saturating_sub(1));
        for k in k0..k1 {
            let z0 = dims.origin.z + k as f64 * h;
            let z1 = z0 + h;
            for j in fj0..=fj1 {
                let yf = dims.origin.y + j as f64 * h;
                for i in i0..i1 {
                    let idx = dims.v_idx(i, j, k);
                    if base_mask.is_some_and(|m| m.ay[idx] <= 0.0) {
                        continue;
                    }
                    let x0 = dims.origin.x + i as f64 * h;
                    let x1 = x0 + h;
                    let (area, cx_s, cz_s) = shape_yface_solid_area_and_centroid(body, yf, x0, x1, z0, z1);
                    let f_raw = (area * inv_h2).clamp(0.0, 1.0);
                    let f_face = if f_raw <= SOLID_EPS {
                        0.0
                    } else if f_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        f_raw
                    };
                    if f_face > 0.0 {
                        let open = ay[idx];
                        let occ = f_face.min(open);
                        ay[idx] = (open - occ).max(0.0);
                        let vel_pos = Vec3::new(cx_s, yf, cz_s);
                        let vel = body_velocity_with_control(body, vel_pos, control).y;
                        let w_old = uy_weight[idx];
                        let w_new = w_old + occ;
                        if w_new > 0.0 {
                            u_body_y[idx] = (u_body_y[idx] * w_old + vel * occ) / w_new;
                            uy_weight[idx] = w_new;
                            uy_body_count[idx] = uy_body_count[idx].saturating_add(1);
                            if f_face >= 1.0 - SOLID_EPS && w_old == 0.0 {
                                uy_single_full[idx] = true;
                            }
                        }
                    }
                }
            }
        }

        // 4. Stamp z-faces (k in 1..nz, interior only).
        let fk0 = k0.max(1);
        let fk1 = k1.min(dims.nz.saturating_sub(1));
        for k in fk0..=fk1 {
            let zf = dims.origin.z + k as f64 * h;
            for j in j0..j1 {
                let y0 = dims.origin.y + j as f64 * h;
                let y1 = y0 + h;
                for i in i0..i1 {
                    let idx = dims.w_idx(i, j, k);
                    if base_mask.is_some_and(|m| m.az[idx] <= 0.0) {
                        continue;
                    }
                    let x0 = dims.origin.x + i as f64 * h;
                    let x1 = x0 + h;
                    let (area, cx_s, cy_s) = shape_zface_solid_area_and_centroid(body, zf, x0, x1, y0, y1);
                    let f_raw = (area * inv_h2).clamp(0.0, 1.0);
                    let f_face = if f_raw <= SOLID_EPS {
                        0.0
                    } else if f_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        f_raw
                    };
                    if f_face > 0.0 {
                        let open = az[idx];
                        let occ = f_face.min(open);
                        az[idx] = (open - occ).max(0.0);
                        let vel_pos = Vec3::new(cx_s, cy_s, zf);
                        let vel = body_velocity_with_control(body, vel_pos, control).z;
                        let w_old = uz_weight[idx];
                        let w_new = w_old + occ;
                        if w_new > 0.0 {
                            u_body_z[idx] = (u_body_z[idx] * w_old + vel * occ) / w_new;
                            uz_weight[idx] = w_new;
                            uz_body_count[idx] = uz_body_count[idx].saturating_add(1);
                            if f_face >= 1.0 - SOLID_EPS && w_old == 0.0 {
                                uz_single_full[idx] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Populate solid_frac for any base solid cells as 1.0 - vol_frac.
    if let Some(bs) = base_solid {
        for (c, &is_base_solid) in bs.iter().enumerate() {
            if is_base_solid != 0 {
                vol_frac[c] = 0.0;
                solid_frac[c] = 1.0;
            }
        }
    }

    let mut solid = vec![0u8; cell_count];
    if binary_mode {
        for c in 0..cell_count {
            if solid_frac[c] > 0.5 || base_solid.is_some_and(|bs| bs[c] != 0) {
                solid[c] = 1;
                vol_frac[c] = 0.0;
                solid_frac[c] = 1.0;
            } else {
                vol_frac[c] = 1.0;
                solid_frac[c] = 0.0;
            }
        }
        // Close any face touching a binary solid cell and evaluate body velocity on moved faces.
        stamp_binary_faces(
            dims,
            base_mask,
            bodies,
            &solid,
            &mut ax,
            &mut ay,
            &mut az,
            &mut u_body_x,
            &mut u_body_y,
            &mut u_body_z,
        );
    } else {
        // Clamp negligible slivers and maintain the SolidMask invariant:
        // solid[c] == 1 iff vol_frac[c] <= SOLID_EPS or all 6 faces are closed;
        // every face adjacent to a solid[c] == 1 cell has a_f == 0.0.
        for val in ax.iter_mut().chain(ay.iter_mut()).chain(az.iter_mut()) {
            if *val <= SOLID_EPS {
                *val = 0.0;
            } else if *val >= 1.0 - SOLID_EPS {
                *val = 1.0;
            }
        }

        for _pass in 0..2 {
            for k in 0..dims.nz {
                for j in 0..dims.ny {
                    for i in 0..dims.nx {
                        let c = dims.cell_idx(i, j, k);
                        let face_sum = ax[dims.u_idx(i, j, k)]
                            + ax[dims.u_idx(i + 1, j, k)]
                            + ay[dims.v_idx(i, j, k)]
                            + ay[dims.v_idx(i, j + 1, k)]
                            + az[dims.w_idx(i, j, k)]
                            + az[dims.w_idx(i, j, k + 1)];
                        if base_solid.is_some_and(|bs| bs[c] != 0)
                            || vol_frac[c] <= SOLID_EPS
                            || face_sum <= SOLID_EPS
                        {
                            solid[c] = 1;
                        }
                    }
                }
            }
            for k in 0..dims.nz {
                for j in 0..dims.ny {
                    for i in 1..dims.nx {
                        if solid[dims.cell_idx(i - 1, j, k)] != 0 || solid[dims.cell_idx(i, j, k)] != 0 {
                            ax[dims.u_idx(i, j, k)] = 0.0;
                        }
                    }
                }
            }
            for k in 0..dims.nz {
                for j in 1..dims.ny {
                    for i in 0..dims.nx {
                        if solid[dims.cell_idx(i, j - 1, k)] != 0 || solid[dims.cell_idx(i, j, k)] != 0 {
                            ay[dims.v_idx(i, j, k)] = 0.0;
                        }
                    }
                }
            }
            for k in 1..dims.nz {
                for j in 0..dims.ny {
                    for i in 0..dims.nx {
                        if solid[dims.cell_idx(i, j, k - 1)] != 0 || solid[dims.cell_idx(i, j, k)] != 0 {
                            az[dims.w_idx(i, j, k)] = 0.0;
                        }
                    }
                }
            }
        }

        // For fully closed moving-body faces (`a_f == 0.0`), evaluate `u_body` at the geometric
        // face centre when no body directly sampled the face (`weight == 0`, e.g. snapped solid) or
        // when a single body covered the face alone, while preserving multi-body area-weighted
        // averages when multiple bodies jointly closed the face.
        recompute_closed_face_velocities(
            dims,
            base_mask,
            bodies,
            control,
            &solid,
            &ax,
            &ay,
            &az,
            &ux_weight,
            &uy_weight,
            &uz_weight,
            &ux_body_count,
            &uy_body_count,
            &uz_body_count,
            &ux_single_full,
            &uy_single_full,
            &uz_single_full,
            &mut u_body_x,
            &mut u_body_y,
            &mut u_body_z,
        );
    }

    let mask = SolidMask { dims, solid, ax, ay, az, vol_frac };
    Ok(StampedField { dims, mask, solid_frac, u_body_x, u_body_y, u_body_z, solid_density_kg_m3, control })
}

#[allow(clippy::too_many_arguments)]
fn stamp_binary_faces(
    dims: FluidDims,
    base_mask: Option<&SolidMask>,
    bodies: &[StampedBody],
    solid: &[u8],
    ax: &mut [f64],
    ay: &mut [f64],
    az: &mut [f64],
    u_body_x: &mut [f64],
    u_body_y: &mut [f64],
    u_body_z: &mut [f64],
) {
    let h = dims.h;
    let body_vel = |pos: Vec3| -> Vec3 {
        if bodies.len() == 1 {
            return bodies[0].velocity_at(pos);
        }
        for b in bodies {
            if b.shape.sdf(pos - b.centre) <= 0.5 * h {
                return b.velocity_at(pos);
            }
        }
        Vec3::ZERO
    };

    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * h;
        for j in 0..dims.ny {
            let yc = dims.origin.y + (j as f64 + 0.5) * h;
            for i in 1..dims.nx {
                let idx = dims.u_idx(i, j, k);
                if base_mask.is_some_and(|m| m.ax[idx] <= 0.0) {
                    ax[idx] = 0.0;
                    continue;
                }
                if solid[dims.cell_idx(i - 1, j, k)] != 0 || solid[dims.cell_idx(i, j, k)] != 0 {
                    ax[idx] = 0.0;
                    u_body_x[idx] = body_vel(Vec3::new(dims.origin.x + i as f64 * h, yc, zc)).x;
                }
            }
        }
    }
    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * h;
        for j in 1..dims.ny {
            let yf = dims.origin.y + j as f64 * h;
            for i in 0..dims.nx {
                let idx = dims.v_idx(i, j, k);
                if base_mask.is_some_and(|m| m.ay[idx] <= 0.0) {
                    ay[idx] = 0.0;
                    continue;
                }
                if solid[dims.cell_idx(i, j - 1, k)] != 0 || solid[dims.cell_idx(i, j, k)] != 0 {
                    ay[idx] = 0.0;
                    let xc = dims.origin.x + (i as f64 + 0.5) * h;
                    u_body_y[idx] = body_vel(Vec3::new(xc, yf, zc)).y;
                }
            }
        }
    }
    for k in 1..dims.nz {
        let zf = dims.origin.z + k as f64 * h;
        for j in 0..dims.ny {
            let yc = dims.origin.y + (j as f64 + 0.5) * h;
            for i in 0..dims.nx {
                let idx = dims.w_idx(i, j, k);
                if base_mask.is_some_and(|m| m.az[idx] <= 0.0) {
                    az[idx] = 0.0;
                    continue;
                }
                if solid[dims.cell_idx(i, j, k - 1)] != 0 || solid[dims.cell_idx(i, j, k)] != 0 {
                    az[idx] = 0.0;
                    let xc = dims.origin.x + (i as f64 + 0.5) * h;
                    u_body_z[idx] = body_vel(Vec3::new(xc, yc, zf)).z;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn recompute_closed_face_velocities(
    dims: FluidDims,
    base_mask: Option<&SolidMask>,
    bodies: &[StampedBody],
    control: StampControl,
    solid: &[u8],
    ax: &[f64],
    ay: &[f64],
    az: &[f64],
    ux_weight: &[f64],
    uy_weight: &[f64],
    uz_weight: &[f64],
    ux_body_count: &[u8],
    uy_body_count: &[u8],
    uz_body_count: &[u8],
    ux_single_full: &[bool],
    uy_single_full: &[bool],
    uz_single_full: &[bool],
    u_body_x: &mut [f64],
    u_body_y: &mut [f64],
    u_body_z: &mut [f64],
) {
    if bodies.is_empty() {
        return;
    }
    let h = dims.h;
    let is_body_solid = |c: usize| -> bool { solid[c] != 0 && !base_mask.is_some_and(|m| m.solid[c] != 0) };
    let body_for_face = |pos: Vec3| -> Option<&StampedBody> {
        if bodies.len() == 1 {
            return Some(&bodies[0]);
        }
        bodies.iter().min_by(|a, b| {
            let da = a.shape.sdf(pos - a.centre);
            let db = b.shape.sdf(pos - b.centre);
            da.total_cmp(&db)
        })
    };

    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * h;
        for j in 0..dims.ny {
            let yc = dims.origin.y + (j as f64 + 0.5) * h;
            for i in 1..dims.nx {
                let idx = dims.u_idx(i, j, k);
                let touches_body_solid =
                    is_body_solid(dims.cell_idx(i - 1, j, k)) || is_body_solid(dims.cell_idx(i, j, k));
                let overwrite = ux_single_full[idx]
                    || (ux_weight[idx] == 0.0 && touches_body_solid)
                    || (ux_body_count[idx] == 1 && touches_body_solid);
                if ax[idx] == 0.0 && overwrite && !base_mask.is_some_and(|m| m.ax[idx] <= 0.0) {
                    let pos = Vec3::new(dims.origin.x + i as f64 * h, yc, zc);
                    if let Some(b) = body_for_face(pos) {
                        u_body_x[idx] = body_velocity_with_control(b, pos, control).x;
                    }
                }
            }
        }
    }
    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * h;
        for j in 1..dims.ny {
            let yf = dims.origin.y + j as f64 * h;
            for i in 0..dims.nx {
                let idx = dims.v_idx(i, j, k);
                let touches_body_solid =
                    is_body_solid(dims.cell_idx(i, j - 1, k)) || is_body_solid(dims.cell_idx(i, j, k));
                let overwrite = uy_single_full[idx]
                    || (uy_weight[idx] == 0.0 && touches_body_solid)
                    || (uy_body_count[idx] == 1 && touches_body_solid);
                if ay[idx] == 0.0 && overwrite && !base_mask.is_some_and(|m| m.ay[idx] <= 0.0) {
                    let pos = Vec3::new(dims.origin.x + (i as f64 + 0.5) * h, yf, zc);
                    if let Some(b) = body_for_face(pos) {
                        u_body_y[idx] = body_velocity_with_control(b, pos, control).y;
                    }
                }
            }
        }
    }
    for k in 1..dims.nz {
        let zf = dims.origin.z + k as f64 * h;
        for j in 0..dims.ny {
            let yc = dims.origin.y + (j as f64 + 0.5) * h;
            for i in 0..dims.nx {
                let idx = dims.w_idx(i, j, k);
                let touches_body_solid =
                    is_body_solid(dims.cell_idx(i, j, k - 1)) || is_body_solid(dims.cell_idx(i, j, k));
                let overwrite = uz_single_full[idx]
                    || (uz_weight[idx] == 0.0 && touches_body_solid)
                    || (uz_body_count[idx] == 1 && touches_body_solid);
                if az[idx] == 0.0 && overwrite && !base_mask.is_some_and(|m| m.az[idx] <= 0.0) {
                    let pos = Vec3::new(dims.origin.x + (i as f64 + 0.5) * h, yc, zf);
                    if let Some(b) = body_for_face(pos) {
                        u_body_z[idx] = body_velocity_with_control(b, pos, control).z;
                    }
                }
            }
        }
    }
}

#[inline]
fn body_velocity_with_control(body: &StampedBody, pos: Vec3, control: StampControl) -> Vec3 {
    let base = body.velocity_at(pos);
    if control == StampControl::NonZeroNetFluxControl {
        // Inject a non-divergence-free radial expanding field: div(k * r) = 3 * k != 0.
        base + (pos - body.centre) * 5.0
    } else {
        base
    }
}

#[inline]
fn overlap_1d(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    (a1.min(b1) - a0.max(b0)).max(0.0)
}

fn shape_cell_solid_volume(body: &StampedBody, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> f64 {
    let c = body.centre;
    match body.shape {
        BodyShape::Box { half_extents } => {
            overlap_1d(c.x - half_extents.x, c.x + half_extents.x, x0, x1)
                * overlap_1d(c.y - half_extents.y, c.y + half_extents.y, y0, y1)
                * overlap_1d(c.z - half_extents.z, c.z + half_extents.z, z0, z1)
        }
        BodyShape::Cylinder { radius, half_height } => {
            let dz = overlap_1d(c.z - half_height, c.z + half_height, z0, z1);
            if dz <= 0.0 {
                return 0.0;
            }
            let (area, _, _) = circle_rect_moments(c.x, c.y, radius, x0, x1, y0, y1);
            area * dz
        }
        BodyShape::Sphere { radius } => {
            sphere_cell_solid_volume(c.x, c.y, c.z, radius, x0, x1, y0, y1, z0, z1)
        }
    }
}

fn shape_xface_solid_area_and_centroid(
    body: &StampedBody,
    xf: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
) -> (f64, f64, f64) {
    let c = body.centre;
    match body.shape {
        BodyShape::Box { half_extents } => {
            if xf < c.x - half_extents.x || xf > c.x + half_extents.x {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            let ya = y0.max(c.y - half_extents.y);
            let yb = y1.min(c.y + half_extents.y);
            let za = z0.max(c.z - half_extents.z);
            let zb = z1.min(c.z + half_extents.z);
            if yb <= ya || zb <= za {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            ((yb - ya) * (zb - za), 0.5 * (ya + yb), 0.5 * (za + zb))
        }
        BodyShape::Cylinder { radius, half_height } => {
            let dx = (xf - c.x).abs();
            if dx >= radius {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            let za = z0.max(c.z - half_height);
            let zb = z1.min(c.z + half_height);
            if zb <= za {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            let half_chord = (radius * radius - dx * dx).max(0.0).sqrt();
            let ya = y0.max(c.y - half_chord);
            let yb = y1.min(c.y + half_chord);
            if yb <= ya {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            ((yb - ya) * (zb - za), 0.5 * (ya + yb), 0.5 * (za + zb))
        }
        BodyShape::Sphere { radius } => {
            let dx = xf - c.x;
            let r2 = radius * radius - dx * dx;
            if r2 <= 0.0 {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            let r_slice = r2.sqrt();
            let (area, my, mz) = circle_rect_moments(c.y, c.z, r_slice, y0, y1, z0, z1);
            if area <= 0.0 {
                return (0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1));
            }
            (area, (c.y + my / area).clamp(y0, y1), (c.z + mz / area).clamp(z0, z1))
        }
    }
}

fn shape_yface_solid_area_and_centroid(
    body: &StampedBody,
    yf: f64,
    x0: f64,
    x1: f64,
    z0: f64,
    z1: f64,
) -> (f64, f64, f64) {
    let c = body.centre;
    match body.shape {
        BodyShape::Box { half_extents } => {
            if yf < c.y - half_extents.y || yf > c.y + half_extents.y {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            let xa = x0.max(c.x - half_extents.x);
            let xb = x1.min(c.x + half_extents.x);
            let za = z0.max(c.z - half_extents.z);
            let zb = z1.min(c.z + half_extents.z);
            if xb <= xa || zb <= za {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            ((xb - xa) * (zb - za), 0.5 * (xa + xb), 0.5 * (za + zb))
        }
        BodyShape::Cylinder { radius, half_height } => {
            let dy = (yf - c.y).abs();
            if dy >= radius {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            let za = z0.max(c.z - half_height);
            let zb = z1.min(c.z + half_height);
            if zb <= za {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            let half_chord = (radius * radius - dy * dy).max(0.0).sqrt();
            let xa = x0.max(c.x - half_chord);
            let xb = x1.min(c.x + half_chord);
            if xb <= xa {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            ((xb - xa) * (zb - za), 0.5 * (xa + xb), 0.5 * (za + zb))
        }
        BodyShape::Sphere { radius } => {
            let dy = yf - c.y;
            let r2 = radius * radius - dy * dy;
            if r2 <= 0.0 {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            let r_slice = r2.sqrt();
            let (area, mx, mz) = circle_rect_moments(c.x, c.z, r_slice, x0, x1, z0, z1);
            if area <= 0.0 {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (z0 + z1));
            }
            (area, (c.x + mx / area).clamp(x0, x1), (c.z + mz / area).clamp(z0, z1))
        }
    }
}

fn shape_zface_solid_area_and_centroid(
    body: &StampedBody,
    zf: f64,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> (f64, f64, f64) {
    let c = body.centre;
    match body.shape {
        BodyShape::Box { half_extents } => {
            if zf < c.z - half_extents.z || zf > c.z + half_extents.z {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1));
            }
            let xa = x0.max(c.x - half_extents.x);
            let xb = x1.min(c.x + half_extents.x);
            let ya = y0.max(c.y - half_extents.y);
            let yb = y1.min(c.y + half_extents.y);
            if xb <= xa || yb <= ya {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1));
            }
            ((xb - xa) * (yb - ya), 0.5 * (xa + xb), 0.5 * (ya + yb))
        }
        BodyShape::Cylinder { radius, half_height } => {
            if zf < c.z - half_height || zf > c.z + half_height {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1));
            }
            let (area, mx, my) = circle_rect_moments(c.x, c.y, radius, x0, x1, y0, y1);
            if area <= 0.0 {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1));
            }
            (area, (c.x + mx / area).clamp(x0, x1), (c.y + my / area).clamp(y0, y1))
        }
        BodyShape::Sphere { radius } => {
            let dz = zf - c.z;
            let r2 = radius * radius - dz * dz;
            if r2 <= 0.0 {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1));
            }
            let r_slice = r2.sqrt();
            let (area, mx, my) = circle_rect_moments(c.x, c.y, r_slice, x0, x1, y0, y1);
            if area <= 0.0 {
                return (0.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1));
            }
            (area, (c.x + mx / area).clamp(x0, x1), (c.y + my / area).clamp(y0, y1))
        }
    }
}

/// Exact area and first moments `(area, int (x - cx) dA, int (y - cy) dA)` of a disk of radius
/// `r` centred at `(cx, cy)` intersected with rectangle `[x0, x1] x [y0, y1]`.
pub(crate) fn circle_rect_moments(
    cx: f64,
    cy: f64,
    r: f64,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> (f64, f64, f64) {
    if r <= 0.0 || x1 <= x0 || y1 <= y0 {
        return (0.0, 0.0, 0.0);
    }
    let lx0 = x0 - cx;
    let lx1 = x1 - cx;
    let ly0 = y0 - cy;
    let ly1 = y1 - cy;

    let mut x_parts = [(0.0_f64, 0.0_f64, 0.0_f64); 2];
    let mut nx = 0;
    if lx0 < 0.0 {
        let a = (-lx1).max(0.0);
        let b = -lx0;
        if b > a {
            x_parts[nx] = (a, b, -1.0);
            nx += 1;
        }
    }
    if lx1 > 0.0 {
        let a = lx0.max(0.0);
        let b = lx1;
        if b > a {
            x_parts[nx] = (a, b, 1.0);
            nx += 1;
        }
    }

    let mut y_parts = [(0.0_f64, 0.0_f64, 0.0_f64); 2];
    let mut ny = 0;
    if ly0 < 0.0 {
        let c = (-ly1).max(0.0);
        let d = -ly0;
        if d > c {
            y_parts[ny] = (c, d, -1.0);
            ny += 1;
        }
    }
    if ly1 > 0.0 {
        let c = ly0.max(0.0);
        let d = ly1;
        if d > c {
            y_parts[ny] = (c, d, 1.0);
            ny += 1;
        }
    }

    let mut total_a = 0.0;
    let mut total_mx = 0.0;
    let mut total_my = 0.0;
    for &(a, b, sx) in &x_parts[..nx] {
        for &(c, d, sy) in &y_parts[..ny] {
            let (m0, mx, my) = quadrant_circle_rect_moments(r, a, b, c, d);
            total_a += m0;
            total_mx += sx * mx;
            total_my += sy * my;
        }
    }
    (total_a, total_mx, total_my)
}

#[inline]
fn quadrant_circle_rect_moments(r: f64, a: f64, b: f64, c: f64, d: f64) -> (f64, f64, f64) {
    let r2 = r * r;
    if a * a + c * c >= r2 {
        return (0.0, 0.0, 0.0);
    }
    let x_c = (r2 - c * c).max(0.0).sqrt();
    let x_lo = a;
    let x_hi = b.min(x_c);
    if x_lo >= x_hi {
        return (0.0, 0.0, 0.0);
    }
    let x_d = (r2 - d * d).max(0.0).sqrt();
    let mid = x_hi.min(x_d).max(x_lo);

    let mut m0 = 0.0;
    let mut mx = 0.0;
    let mut my = 0.0;

    if mid > x_lo {
        let dx = mid - x_lo;
        m0 += (d - c) * dx;
        mx += 0.5 * (d - c) * (mid * mid - x_lo * x_lo);
        my += 0.5 * (d * d - c * c) * dx;
    }

    if x_hi > mid {
        let s_hi = (r2 - x_hi * x_hi).max(0.0).sqrt();
        let s_lo = (r2 - mid * mid).max(0.0).sqrt();
        let antideriv_arc = |x: f64, s: f64| -> f64 { 0.5 * (x * s + r2 * (x / r).clamp(-1.0, 1.0).asin()) };
        let arc_int = antideriv_arc(x_hi, s_hi) - antideriv_arc(mid, s_lo);
        let dx = x_hi - mid;
        m0 += (arc_int - c * dx).max(0.0);
        mx +=
            ((s_lo * s_lo * s_lo - s_hi * s_hi * s_hi) / 3.0 - 0.5 * c * (x_hi * x_hi - mid * mid)).max(0.0);
        my += (0.5 * ((r2 - c * c) * dx - (x_hi * x_hi * x_hi - mid * mid * mid) / 3.0)).max(0.0);
    }

    (m0, mx, my)
}

/// High-accuracy intersection volume of a sphere with an axis-aligned cell, integrating the exact
/// 2D cross-section area along `z` split at all edge/corner tangency breakpoints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sphere_cell_solid_volume(
    cx: f64,
    cy: f64,
    cz: f64,
    r: f64,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
) -> f64 {
    sphere_cell_solid_volume_and_centroid(cx, cy, cz, r, x0, x1, y0, y1, z0, z1).0
}

/// High-accuracy intersection volume and world centroid of a sphere with an axis-aligned cell.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sphere_cell_solid_volume_and_centroid(
    cx: f64,
    cy: f64,
    cz: f64,
    r: f64,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
) -> (f64, Vec3) {
    let cell_centre = Vec3::new(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1));
    let r2 = r * r;
    let dx_near = (cx.clamp(x0, x1) - cx).abs();
    let dy_near = (cy.clamp(y0, y1) - cy).abs();
    let dz_near = (cz.clamp(z0, z1) - cz).abs();
    if dx_near * dx_near + dy_near * dy_near + dz_near * dz_near >= r2 {
        return (0.0, cell_centre);
    }

    let dx_far = (x0 - cx).abs().max((x1 - cx).abs());
    let dy_far = (y0 - cy).abs().max((y1 - cy).abs());
    let dz_far = (z0 - cz).abs().max((z1 - cz).abs());
    let cell_vol = (x1 - x0) * (y1 - y0) * (z1 - z0);
    if dx_far * dx_far + dy_far * dy_far + dz_far * dz_far <= r2 {
        return (cell_vol, cell_centre);
    }

    let za = z0.max(cz - r);
    let zb = z1.min(cz + r);
    if zb <= za {
        return (0.0, cell_centre);
    }

    let dx0 = (x0 - cx).abs();
    let dx1 = (x1 - cx).abs();
    let dy0 = (y0 - cy).abs();
    let dy1 = (y1 - cy).abs();
    let crit_radii = [dx0, dx1, dy0, dy1, dx0.hypot(dy0), dx0.hypot(dy1), dx1.hypot(dy0), dx1.hypot(dy1)];

    let mut pts = [0.0_f64; 19];
    let mut n_pts = 0;
    pts[n_pts] = za;
    n_pts += 1;
    pts[n_pts] = zb;
    n_pts += 1;
    if cz > za && cz < zb {
        pts[n_pts] = cz;
        n_pts += 1;
    }
    for &d in &crit_radii {
        if d < r {
            let dz = (r2 - d * d).sqrt();
            let z_lo = cz - dz;
            let z_hi = cz + dz;
            if z_lo > za && z_lo < zb {
                pts[n_pts] = z_lo;
                n_pts += 1;
            }
            if z_hi > za && z_hi < zb {
                pts[n_pts] = z_hi;
                n_pts += 1;
            }
        }
    }

    let slice = &mut pts[..n_pts];
    slice.sort_by(f64::total_cmp);

    let tol = 1e-13 * (zb - za);
    let mut vol = 0.0;
    let mut mom_x = 0.0;
    let mut mom_y = 0.0;
    let mut mom_z = 0.0;
    let mut prev = slice[0];
    for &next in &slice[1..] {
        if next - prev <= tol {
            continue;
        }
        // Substitute dz = r * sin(theta) so r_slice = r * cos(theta) and the integrand is C^inf
        // smooth even at the sphere poles z = cz +- r (eliminating the sqrt singularity).
        let th_a = ((prev - cz) / r).clamp(-1.0, 1.0).asin();
        let th_b = ((next - cz) / r).clamp(-1.0, 1.0).asin();
        let half_th = 0.5 * (th_b - th_a);
        let mid_th = 0.5 * (th_a + th_b);
        let mut sub_vol = 0.0;
        let mut sub_mx = 0.0;
        let mut sub_my = 0.0;
        let mut sub_mz = 0.0;
        for (&node, &weight) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
            let th = mid_th + half_th * node;
            let (st, ct) = th.sin_cos();
            let dz = r * st;
            let jac_th = r * ct;
            let r_slice = (r * ct).max(0.0);
            let (area, mx, my) = circle_rect_moments(cx, cy, r_slice, x0, x1, y0, y1);
            let w = weight * jac_th;
            sub_vol += w * area;
            sub_mx += w * mx;
            sub_my += w * my;
            sub_mz += w * area * dz;
        }
        vol += half_th * sub_vol;
        mom_x += half_th * sub_mx;
        mom_y += half_th * sub_my;
        mom_z += half_th * sub_mz;
        prev = next;
    }

    let clamped_vol = vol.clamp(0.0, cell_vol);
    if clamped_vol <= 1e-18 * cell_vol {
        (0.0, cell_centre)
    } else {
        (clamped_vol, Vec3::new(cx + mom_x / clamped_vol, cy + mom_y / clamped_vol, cz + mom_z / clamped_vol))
    }
}
