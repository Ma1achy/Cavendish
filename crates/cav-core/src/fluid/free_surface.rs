//! Coupled Level-Set and Volume-of-Fluid (CLSVOF) free-surface liquid solver (`TASK-S10-01`).
//!
//! Implements the `f64` reference free-surface liquid solver (`docs/research/fluids.md` §6):
//! - **Authoritative mass state (Geometric PLIC VOF)**:
//!   - Cell fill fractions `fill` in `[0.0, 1.0]` with liquid mass `m_i = rho_w * f_i * h^3`.
//!   - Exact analytic cuboid-plane volume/offset relations (`Scardovelli & Zaleski 2000`) with
//!     machine-exact round-trip `|V(alpha(f)) - f| <= 1e-13` for all normals and `f in [0, 1]`.
//!   - 27-point Parker–Youngs + ELVIRA height-function + Gauss–Newton planar interface normal
//!     reconstruction on mixed cells (`0 < f < 1`).
//!   - Conservative 3-sweep operator-split advection (`Weymouth & Yue 2010`, eqs. 19–20) with
//!     fixed step indicator `c_tilde = (f > 0.5) as f64`, rotating sweep order, strict
//!     directional Courant limit `< 0.5`, conservative neighbour redistribution instead of silent
//!     clipping, and an explicit [`MassLedger`].
//! - **Derived signed-distance level set (`phi_ls`)**:
//!   - Seeded directly from the exact PLIC interface planes in mixed cells (and aligned `f=1/0`
//!     faces), extended via closest-point polygon distance and 8-octant Godunov Fast Sweeping
//!     (`phi_ls < 0` in liquid, `phi_ls > 0` in air, `||grad phi_ls|| ≈ 1`).
//! - **Hydrostatic-subtracted ghost-fluid pressure projection (`Gibou et al. 2002`)**:
//!   - Decomposes `p = p_ref(z) + p'` with `p_ref(z) = rho_w * g * (z_ref - z)`, enforcing
//!     `p'_Gamma = rho_w * g * (z_Gamma - z_ref)` at sub-cell interface fraction
//!     `theta = max(theta_min, |phi_L| / (|phi_L| + |phi_A|))` via an SPD symmetric matrix solved
//!     with Jacobi-preconditioned conjugate gradients (`PCG`) to `<= 1e-12`.

use std::collections::VecDeque;

use super::pressure::PressureStats;
use super::{DomainWallSlip, FluidDims, FluidError, MAX_DIRECTIONAL_COURANT, SolidMask, WallFace, nan_max};
use crate::Vec3;

/// Normal flow boundary condition applied on one outer domain face of [`ClsvofGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FaceFlowBc {
    /// Sealed impermeable wall (`u_n = 0`, homogeneous Neumann for perturbation pressure `p'`).
    #[default]
    Wall,
    /// Prescribed inward normal velocity `velocity_m_s >= 0` for cells below/crossing `surface_z_m`
    /// (`0` in air), with analytic ghost fill and homogeneous Neumann for `p'`.
    Inflow {
        /// Inward normal flow speed, `m/s` (`>= 0`).
        velocity_m_s: f64,
        /// Free-surface elevation at the inflow boundary, metres.
        surface_z_m: f64,
    },
    /// Matched outward normal velocity `velocity_m_s >= 0` on wet boundary faces
    /// (`fill > 0.0`, matching [`FaceFlowBc::Inflow`] fractional wet-cell gating), zero-gradient
    /// ghost fill (`f_ghost = f_adj`), and homogeneous Neumann for `p'`.
    OutflowMatchedVelocity {
        /// Outward normal flow speed, `m/s` (`>= 0`).
        velocity_m_s: f64,
    },
    /// Pressure-outlet boundary with Dirichlet perturbation kinematic pressure `p_kin_prime`
    /// (`p' / rho_w`), zero-gradient ghost fill (`f_ghost = f_adj`), and boundary pressure-gradient
    /// velocity projection `u_f -= dt * (p_kin_prime - p'_adj) / (0.5 * h)`.
    ///
    /// Boundary-face momentum advection uses a 1D inviscid upwind convective-outlet
    /// approximation (`du_n/dt + u_n ∂u_n/∂n = 0`, neglecting transverse advection and
    /// boundary viscous diffusion at the outlet face).
    OutflowPressure {
        /// Dirichlet kinematic perturbation pressure `p' / rho_w` at the boundary face, `m^2/s^2`.
        p_kin_prime: f64,
    },
}

impl FaceFlowBc {
    fn validate(self, face_name: &str) -> Result<(), FluidError> {
        match self {
            Self::Wall => {}
            Self::Inflow { velocity_m_s, surface_z_m } => {
                if !velocity_m_s.is_finite() || velocity_m_s < 0.0 {
                    return Err(FluidError::InvalidParams(format!(
                        "Inflow velocity_m_s on {face_name} must be finite and >= 0, got {velocity_m_s}"
                    )));
                }
                if !surface_z_m.is_finite() {
                    return Err(FluidError::InvalidParams(format!(
                        "Inflow surface_z_m on {face_name} must be finite, got {surface_z_m}"
                    )));
                }
            }
            Self::OutflowMatchedVelocity { velocity_m_s } => {
                if !velocity_m_s.is_finite() || velocity_m_s < 0.0 {
                    return Err(FluidError::InvalidParams(format!(
                        "OutflowMatchedVelocity velocity_m_s on {face_name} must be finite and >= 0, got {velocity_m_s}"
                    )));
                }
            }
            Self::OutflowPressure { p_kin_prime } => {
                if !p_kin_prime.is_finite() {
                    return Err(FluidError::InvalidParams(format!(
                        "OutflowPressure p_kin_prime on {face_name} must be finite, got {p_kin_prime}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Per-face normal flow boundary conditions on all six outer domain faces of [`ClsvofGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DomainFlowBcs {
    /// Boundary condition at `x = origin.x`.
    pub x_min: FaceFlowBc,
    /// Boundary condition at `x = origin.x + nx * h`.
    pub x_max: FaceFlowBc,
    /// Boundary condition at `y = origin.y`.
    pub y_min: FaceFlowBc,
    /// Boundary condition at `y = origin.y + ny * h`.
    pub y_max: FaceFlowBc,
    /// Boundary condition at `z = origin.z`.
    pub z_min: FaceFlowBc,
    /// Boundary condition at `z = origin.z + nz * h`.
    pub z_max: FaceFlowBc,
}

impl DomainFlowBcs {
    /// Sealed domain with impermeable [`FaceFlowBc::Wall`] on all six outer faces.
    #[must_use]
    pub const fn sealed() -> Self {
        Self {
            x_min: FaceFlowBc::Wall,
            x_max: FaceFlowBc::Wall,
            y_min: FaceFlowBc::Wall,
            y_max: FaceFlowBc::Wall,
            z_min: FaceFlowBc::Wall,
            z_max: FaceFlowBc::Wall,
        }
    }

    /// Returns `true` when every outer domain face is [`FaceFlowBc::Wall`].
    #[must_use]
    pub const fn is_all_wall(&self) -> bool {
        matches!(
            (self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max),
            (
                FaceFlowBc::Wall,
                FaceFlowBc::Wall,
                FaceFlowBc::Wall,
                FaceFlowBc::Wall,
                FaceFlowBc::Wall,
                FaceFlowBc::Wall,
            )
        )
    }

    /// Validates all six face boundary conditions for finiteness and non-negative flow speeds.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any face parameter is non-finite or negative.
    pub fn validate(&self) -> Result<(), FluidError> {
        self.x_min.validate("x_min")?;
        self.x_max.validate("x_max")?;
        self.y_min.validate("y_min")?;
        self.y_max.validate("y_max")?;
        self.z_min.validate("z_min")?;
        self.z_max.validate("z_max")?;
        Ok(())
    }
}

/// Paired failing control-arm selector for CLSVOF free-surface liquid simulation (`TASK-S10-01`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FreeSurfaceControl {
    /// Production CLSVOF: Scardovelli–Zaleski PLIC, Weymouth–Yue conservative 3-sweep advection,
    /// `MassLedger` accounting, PLIC-seeded Eikonal `phi_ls`, and hydrostatic-subtracted Gibou
    /// ghost-fluid pressure projection.
    #[default]
    None,
    /// `FS1`/`FS4` failing control: omits the Weymouth–Yue dilatation term and naively clamps
    /// `fill` to `[0, 1]` without conservative redistribution or ledger divergence accounting.
    ClipVofControl,
    /// `FS1`/`FS4` failing control: advects `phi_ls` directly with first-order upwind and
    /// Eikonal reinitialisation without VOF mass conservation.
    PureLevelSetControl,
    /// `FS2` failing control: omits hydrostatic subtraction (`p_ref`) and ghost-fluid sub-cell
    /// `theta` scaling (`theta = 1.0`, gravity applied directly to liquid-occupied faces).
    FullPressureControl,
}

/// Exact liquid mass conservation ledger (`docs/research/fluids.md` §6, `TASK-S10-01`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MassLedger {
    /// Initial total liquid mass `sum_i rho_w * f_i(0) * h^3`, kg.
    pub initial_kg: f64,
    /// Cumulative gross liquid mass moved conservatively between neighbours to resolve minor
    /// `[0, 1]` excursions without clipping, kg.
    pub redistributed_kg: f64,
    /// Cumulative dilatation mass account `sum_steps sum_i rho_w * c_tilde_i * (div u)_i * dt * h^3`, kg.
    pub divergence_account_kg: f64,
    /// Current total liquid mass `sum_i rho_w * f_i * h^3`, kg.
    pub current_kg: f64,
    /// Unaccounted mass discrepancy `current_kg - initial_kg - divergence_account_kg`, kg.
    pub remainder_kg: f64,
}

impl MassLedger {
    /// Relative total mass change `|current_kg - initial_kg| / initial_kg`.
    #[must_use]
    pub fn relative_mass_error(&self) -> f64 {
        if self.initial_kg <= 0.0 {
            self.current_kg.abs()
        } else {
            (self.current_kg - self.initial_kg).abs() / self.initial_kg
        }
    }

    /// Relative unaccounted ledger remainder `|remainder_kg| / initial_kg`.
    #[must_use]
    pub fn relative_remainder(&self) -> f64 {
        if self.initial_kg <= 0.0 {
            self.remainder_kg.abs()
        } else {
            self.remainder_kg.abs() / self.initial_kg
        }
    }
}

/// Physical and numerical parameters for [`ClsvofGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeSurfaceParams {
    /// Liquid reference density `rho_w`, `kg/m^3` (default `1000.0`).
    pub rho_water: f64,
    /// Liquid kinematic viscosity `nu`, `m^2/s` (default `1.0e-6`).
    pub nu: f64,
    /// Gravitational acceleration magnitude `g`, `m/s^2` (default `9.81`).
    pub gravity: f64,
    /// Unit (or non-zero) gravity direction vector (default `-Z`, `(0, 0, -1)`).
    pub gravity_dir: Vec3,
    /// Hydrostatic reference surface height `z_ref`, metres, defining
    /// `p_ref(z) = rho_water * gravity * (z_ref - z)` when `ref_point` is `None` (default `0.0`).
    pub z_ref: f64,
    /// Optional 3D reference free-surface point `x_ref` for tilted-gravity hydrostatic subtraction
    /// `p_ref(x) = rho_water * g_vec · (x - x_ref)` (when `None`, defaults to `(0, 0, z_ref)`).
    pub ref_point: Option<Vec3>,
    /// PCG stopping tolerance on liquid divergence / scaled residual (default `1e-12`).
    pub pressure_tol: f64,
    /// Maximum PCG iterations per pressure projection (default `500`).
    pub pressure_max_iters: usize,
    /// Lower bound `theta_min` on ghost-fluid sub-cell interface fraction (default `1e-3`).
    pub theta_min: f64,
    /// Narrow band width (in cell pitches `h`) for Eikonal `phi_ls` sweeping (default `4`).
    pub level_set_band_cells: usize,
    /// Default tangential wall no-slip (`true`) or free-slip (`false`, default).
    pub no_slip: bool,
    /// Per-face tangential velocity wall-slip overrides.
    pub wall_slip: DomainWallSlip,
    /// Per-face open-boundary flow conditions (`Wall` on all six faces by default).
    pub flow_bcs: DomainFlowBcs,
    /// Optional 2nd-order TVD van Leer momentum advection (`false` by default to preserve
    /// bit-identical `TASK-S10-01..03` behaviour; scoped to the 2D `x`/`z` slab components and
    /// derivatives used by the Martin & Moyce dam-break configuration, while `y`-advection and
    /// `v`-component remain first-order upwind).
    pub(crate) tvd_momentum: bool,
    /// Control-arm selector (`FreeSurfaceControl::None` in production).
    pub control: FreeSurfaceControl,
}

impl Default for FreeSurfaceParams {
    fn default() -> Self {
        Self {
            rho_water: 1000.0,
            nu: 1.0e-6,
            gravity: crate::constants::LOCAL_GRAVITY,
            gravity_dir: Vec3::new(0.0, 0.0, -1.0),
            z_ref: 0.0,
            ref_point: None,
            pressure_tol: 1e-12,
            pressure_max_iters: 500,
            theta_min: 1e-3,
            level_set_band_cells: 4,
            no_slip: false,
            wall_slip: DomainWallSlip::default(),
            flow_bcs: DomainFlowBcs::sealed(),
            tvd_momentum: false,
            control: FreeSurfaceControl::None,
        }
    }
}

impl FreeSurfaceParams {
    /// Validates physical and solver parameters.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is non-finite or out of range.
    pub fn validate(&self) -> Result<(), FluidError> {
        let finite = [
            ("rho_water", self.rho_water),
            ("nu", self.nu),
            ("gravity", self.gravity),
            ("z_ref", self.z_ref),
            ("pressure_tol", self.pressure_tol),
            ("theta_min", self.theta_min),
        ];
        for (name, val) in finite {
            if !val.is_finite() {
                return Err(FluidError::InvalidParams(format!("{name} must be finite, got {val}")));
            }
        }
        if !self.gravity_dir.x.is_finite()
            || !self.gravity_dir.y.is_finite()
            || !self.gravity_dir.z.is_finite()
            || self.gravity_dir.length() <= 1e-15
        {
            return Err(FluidError::InvalidParams("gravity_dir must be finite and non-zero".into()));
        }
        if let Some(rp) = self.ref_point
            && (!rp.x.is_finite() || !rp.y.is_finite() || !rp.z.is_finite())
        {
            return Err(FluidError::InvalidParams("ref_point must be finite".into()));
        }
        if self.rho_water <= 0.0 {
            return Err(FluidError::InvalidParams("rho_water must be > 0".into()));
        }
        if self.nu < 0.0 || self.gravity < 0.0 {
            return Err(FluidError::InvalidParams("nu and gravity must be >= 0".into()));
        }
        if self.pressure_tol < 0.0 || self.pressure_max_iters == 0 {
            return Err(FluidError::InvalidParams(
                "pressure_tol must be >= 0 and pressure_max_iters >= 1".into(),
            ));
        }
        if self.theta_min <= 0.0 || self.theta_min > 0.5 {
            return Err(FluidError::InvalidParams("theta_min must be in (0, 0.5]".into()));
        }
        if self.level_set_band_cells == 0 {
            return Err(FluidError::InvalidParams("level_set_band_cells must be >= 1".into()));
        }
        self.flow_bcs.validate()?;
        Ok(())
    }

    /// Returns the effective 3D gravity vector `g * gravity_dir.normalised()`, `m/s^2`.
    #[must_use]
    pub fn effective_gravity_vec(&self) -> Vec3 {
        self.gravity_dir.normalised() * self.gravity
    }

    /// Returns the effective 3D hydrostatic reference point `x_ref`, metres.
    #[must_use]
    pub fn effective_ref_point(&self) -> Vec3 {
        self.ref_point.unwrap_or_else(|| Vec3::new(0.0, 0.0, self.z_ref))
    }
}

/// Diagnostics returned from one [`ClsvofGrid::step`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FreeSurfaceStepReport {
    /// One-based step counter after advancing.
    pub step_index: usize,
    /// Directional Courant number measured at the start of the step.
    pub courant: f64,
    /// Ghost-fluid PCG pressure projection statistics.
    pub pressure: PressureStats,
    /// Maximum absolute discrete divergence `max |div u|` across liquid cells (`phi_ls < 0`), `1/s`.
    pub max_div_liquid: f64,
    /// Maximum velocity magnitude across all active liquid faces, `m/s`.
    pub max_speed: f64,
    /// Total liquid kinetic energy `0.5 * sum_i m_i |u_i|^2`, Joules.
    pub kinetic_energy_j: f64,
    /// Total liquid gravitational potential energy `sum_i m_i * g * (z_i - z_origin)`, Joules.
    pub potential_energy_j: f64,
    /// Mass ledger snapshot after the step.
    pub ledger: MassLedger,
}

/// Reconstructed PLIC planar interface inside one mixed cell (`0 < f < 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlicPlane {
    /// Outward unit normal pointing from liquid (`f = 1`) toward air (`f = 0`).
    pub normal: Vec3,
    /// Normalised Scardovelli–Zaleski plane offset `alpha` in `[0, 1]`.
    pub alpha: f64,
    /// Signed perpendicular distance from cell centre to the plane, metres (`< 0` when `f > 0.5`).
    pub signed_dist_centre_m: f64,
}

#[derive(Clone, Copy, Debug)]
enum Axis {
    X,
    Y,
    Z,
}

/// Canonicalises an outward unit normal into sorted non-negative L1-normalised weights
/// `0 <= m1 <= m2 <= m3` with `m1 + m2 + m3 = 1`.
#[inline]
fn canonical_weights(normal: Vec3) -> (f64, f64, f64, f64) {
    let ax = normal.x.abs();
    let ay = normal.y.abs();
    let az = normal.z.abs();
    let s1 = ax + ay + az;
    if s1 <= 1e-30 {
        return (0.0, 0.0, 1.0, 1.0);
    }
    let inv = 1.0 / s1;
    let mut m = [ax * inv, ay * inv, az * inv];
    if m[0] > m[1] {
        m.swap(0, 1);
    }
    if m[1] > m[2] {
        m.swap(1, 2);
    }
    if m[0] > m[1] {
        m.swap(0, 1);
    }
    (m[0], m[1], m[2], s1)
}

/// Exact Scardovelli–Zaleski (2000) volume fraction `V(alpha)` in `[0, 1]` for the unit cube
/// `[0, 1]^3` intersected with `m . x_tilde <= alpha`, given outward normal `normal`.
#[must_use]
pub fn plic_volume_unit(normal: Vec3, alpha: f64) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    if alpha >= 1.0 {
        return 1.0;
    }
    let (m1, m2, m3, _) = canonical_weights(normal);
    if alpha > 0.5 {
        return (1.0 - volume_sorted_half(m1, m2, m3, 1.0 - alpha)).clamp(0.0, 1.0);
    }
    volume_sorted_half(m1, m2, m3, alpha).clamp(0.0, 1.0)
}

/// Evaluates `V(alpha)` for sorted `0 <= m1 <= m2 <= m3`, `m1 + m2 + m3 = 1`, and `alpha in [0, 0.5]`.
#[inline]
fn volume_sorted_half(m1: f64, m2: f64, m3: f64, alpha: f64) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    if alpha >= 0.5 {
        return 0.5;
    }
    if m2 <= 1e-15 {
        // 1D: m1 = m2 = 0, m3 = 1.
        return alpha;
    }
    if m1 <= 1e-15 {
        // 2D: m1 = 0, m2 + m3 = 1, m2 <= 0.5 <= m3.
        if alpha <= m2 {
            return (alpha * alpha) / (2.0 * m2 * m3);
        }
        return (2.0 * alpha - m2) / (2.0 * m3);
    }
    // Full 3D: 0 < m1 <= m2 <= m3.
    let m12 = m1 + m2;
    if alpha <= m1 {
        return (alpha * alpha * alpha) / (6.0 * m1 * m2 * m3);
    }
    if alpha <= m2 {
        return (3.0 * alpha * alpha - 3.0 * m1 * alpha + m1 * m1) / (6.0 * m2 * m3);
    }
    if m3 >= 0.5 && alpha >= m12 {
        // Planar prism regime: linear in alpha (checked before cubic branch so alpha == m12 is exact).
        return (2.0 * alpha - m12) / (2.0 * m3);
    }
    // Factor alpha^3 - (alpha - m1)^3 = m1 * (3*alpha^2 - 3*m1*alpha + m1^2) to avoid
    // catastrophic cancellation when m1 << m2.
    let base = (3.0 * alpha * alpha - 3.0 * m1 * alpha + m1 * m1) / (6.0 * m2 * m3);
    let d2 = alpha - m2;
    let d2_term = (d2 * d2 * d2) / (6.0 * m1 * m2 * m3);
    if alpha <= m3 {
        return base - d2_term;
    }
    let d3 = alpha - m3;
    base - d2_term - (d3 * d3 * d3) / (6.0 * m1 * m2 * m3)
}

/// Exact Scardovelli–Zaleski (2000) analytical inverse `alpha(fill)` in `[0, 1]` such that
/// `|plic_volume_unit(normal, alpha) - fill| <= 1e-13` for all normals and `fill in [0, 1]`.
#[must_use]
pub fn plic_alpha_from_volume(normal: Vec3, fill: f64) -> f64 {
    if fill <= 0.0 {
        return 0.0;
    }
    if fill >= 1.0 {
        return 1.0;
    }
    let (m1, m2, m3, _) = canonical_weights(normal);
    if fill > 0.5 {
        return 1.0 - alpha_sorted_half(m1, m2, m3, 1.0 - fill);
    }
    alpha_sorted_half(m1, m2, m3, fill)
}

#[inline]
fn alpha_sorted_half(m1: f64, m2: f64, m3: f64, f: f64) -> f64 {
    if f <= 0.0 {
        return 0.0;
    }
    if (f - 0.5).abs() <= 0.0 {
        return 0.5;
    }
    if m2 <= 1e-15 {
        return f;
    }
    if m1 <= 1e-15 {
        let v1 = m2 / (2.0 * m3);
        let alpha = if f <= v1 { (2.0 * m2 * m3 * f).sqrt() } else { m3 * f + 0.5 * m2 };
        return alpha.clamp(0.0, 0.5);
    }

    let denom = 6.0 * m1 * m2 * m3;
    let v1 = (m1 * m1) / (6.0 * m2 * m3);
    let v2 = (3.0 * m2 * m2 - 3.0 * m1 * m2 + m1 * m1) / (6.0 * m2 * m3);
    let m12 = m1 + m2;
    let alpha_mid = m3.min(m12);
    let v_mid = volume_sorted_half(m1, m2, m3, alpha_mid);

    let mut alpha = if f <= v1 {
        (denom * f).cbrt()
    } else if f <= v2 {
        let disc = (2.0 * m2 * m3 * f - (m1 * m1) / 12.0).max(0.0);
        0.5 * m1 + disc.sqrt()
    } else if f <= v_mid {
        // Depressed cubic in t = alpha - (m1 + m2): t^3 - p * t + q = 0.
        let p = 6.0 * m1 * m2;
        let q = 3.0 * m1 * m2 * (2.0 * m3 * f - m12);
        let sqrt_p3 = (p / 3.0).sqrt();
        let r = (-q / (2.0 * (p / 3.0) * sqrt_p3)).clamp(-1.0, 1.0);
        let psi = r.acos();
        let theta = (2.0 * std::f64::consts::PI - psi) / 3.0;
        m12 + 2.0 * sqrt_p3 * theta.cos()
    } else if m3 >= 0.5 {
        m3 * f + 0.5 * m12
    } else {
        // Depressed cubic in t = alpha - 0.5: t^3 - p * t + q = 0.
        let p = 1.5 * (0.5 - (m1 * m1 + m2 * m2 + m3 * m3)).max(1e-30);
        let q = 3.0 * m1 * m2 * m3 * (f - 0.5);
        let sqrt_p3 = (p / 3.0).sqrt();
        let r = (-q / (2.0 * (p / 3.0) * sqrt_p3)).clamp(-1.0, 1.0);
        let psi = r.acos();
        let theta = (2.0 * std::f64::consts::PI - psi) / 3.0;
        0.5 + 2.0 * sqrt_p3 * theta.cos()
    };

    alpha = alpha.clamp(0.0, 0.5);

    // Guarded Newton-Raphson polish (at most 3 steps) eliminates catastrophic cancellation
    // when m1 << m2, guaranteeing |V(alpha) - f| <= 1e-15.
    let mut lo = 0.0_f64;
    let mut hi = 0.5_f64;
    for _ in 0..4 {
        let err = volume_sorted_half(m1, m2, m3, alpha) - f;
        if err.abs() <= 1e-15 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(alpha);
        } else {
            hi = hi.min(alpha);
        }
        let deriv = volume_deriv_sorted_half(m1, m2, m3, alpha);
        if deriv > 1e-15 {
            let cand = alpha - err / deriv;
            alpha = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
        } else {
            alpha = 0.5 * (lo + hi);
        }
    }
    alpha
}

#[inline]
fn volume_deriv_sorted_half(m1: f64, m2: f64, m3: f64, alpha: f64) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    let a = alpha.min(0.5);
    if a <= m1 {
        return (a * a) / (2.0 * m1 * m2 * m3);
    }
    // Factor a^2 - (a - m1)^2 = m1 * (2*a - m1) to eliminate cancellation when m1 << m2.
    let base = (2.0 * a - m1) / (2.0 * m2 * m3);
    let p2 = if a > m2 { (a - m2) * (a - m2) } else { 0.0 };
    let p3 = if a > m3 { (a - m3) * (a - m3) } else { 0.0 };
    let m12 = m1 + m2;
    let n3 = if a > m12 { (a - m12) * (a - m12) } else { 0.0 };
    base - (p2 + p3 - n3) / (2.0 * m1 * m2 * m3)
}

/// Exact liquid volume inside an axis-aligned sub-box `[lo, hi] <= [0, 1]^3` for the PLIC
/// plane `(normal, alpha)` in unit-cube coordinates.
#[must_use]
pub fn plic_subbox_volume(normal: Vec3, alpha: f64, lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = (hi[0] - lo[0]).max(0.0);
    let dy = (hi[1] - lo[1]).max(0.0);
    let dz = (hi[2] - lo[2]).max(0.0);
    let box_vol = dx * dy * dz;
    if box_vol <= 0.0 {
        return 0.0;
    }
    if alpha <= 0.0 {
        return 0.0;
    }
    if alpha >= 1.0 {
        return box_vol;
    }
    let s1 = normal.x.abs() + normal.y.abs() + normal.z.abs();
    if s1 <= 1e-30 {
        return if alpha >= 0.5 { box_vol } else { 0.0 };
    }
    // Convert canonical `m . x_tilde <= alpha` back to unit-cube coordinates `n . x <= s_unit`.
    let neg_sum = if normal.x < 0.0 { normal.x } else { 0.0 }
        + if normal.y < 0.0 { normal.y } else { 0.0 }
        + if normal.z < 0.0 { normal.z } else { 0.0 };
    let s_unit = alpha * s1 + neg_sum;

    // Rescale to sub-box coordinates xi in [0, 1]^3: x = lo + (hi - lo) * xi.
    let n_sub = Vec3::new(normal.x * dx, normal.y * dy, normal.z * dz);
    let s_sub = s_unit - (normal.x * lo[0] + normal.y * lo[1] + normal.z * lo[2]);
    let s1_sub = n_sub.x.abs() + n_sub.y.abs() + n_sub.z.abs();
    if s1_sub <= 1e-30 {
        return if s_sub >= 0.0 { box_vol } else { 0.0 };
    }
    let neg_sub = if n_sub.x < 0.0 { n_sub.x } else { 0.0 }
        + if n_sub.y < 0.0 { n_sub.y } else { 0.0 }
        + if n_sub.z < 0.0 { n_sub.z } else { 0.0 };
    let alpha_sub = (s_sub - neg_sub) / s1_sub;
    box_vol * plic_volume_unit(n_sub, alpha_sub)
}

/// Computes the exact clipped liquid volume fraction `V` and liquid centroid offset
/// `x_bar - (0.5, 0.5, 0.5)` in `[-0.5, 0.5]^3` (unit-cube coordinates) for the PLIC plane
/// `(normal, alpha)`, using stack-only convex-polyhedron clipping (`[Vec3; 12]`, zero heap
/// allocation) and divergence-theorem tetrahedra.
#[must_use]
pub(crate) fn plic_liquid_volume_and_centroid_offset(normal: Vec3, alpha: f64) -> (f64, Vec3) {
    if alpha <= 0.0 {
        return (0.0, Vec3::ZERO);
    }
    if alpha >= 1.0 {
        return (1.0, Vec3::ZERO);
    }
    let s1 = normal.x.abs() + normal.y.abs() + normal.z.abs();
    if !s1.is_finite() || s1 <= 1e-30 {
        return (if alpha >= 0.5 { 1.0 } else { 0.0 }, Vec3::ZERO);
    }

    let n = normal * (1.0 / s1);
    let neg_sum = if n.x < 0.0 { n.x } else { 0.0 }
        + if n.y < 0.0 { n.y } else { 0.0 }
        + if n.z < 0.0 { n.z } else { 0.0 };
    let s_unit = alpha + neg_sum;

    // Six faces of [0, 1]^3 ordered CCW when viewed from outside the unit cube.
    const CUBE_FACES: [[Vec3; 4]; 6] = [
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
        ],
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 0.0),
        ],
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ],
        [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
        ],
    ];

    let mut clipped = [[Vec3::ZERO; 12]; 6];
    let mut counts = [0usize; 6];
    let mut cut_sum = Vec3::ZERO;
    let mut cut_count = 0usize;

    for (f_idx, face) in CUBE_FACES.iter().enumerate() {
        let mut out = [Vec3::ZERO; 12];
        let mut len = 0usize;
        for e in 0..4 {
            let a = face[e];
            let b = face[(e + 1) & 3];
            let da = n.dot(a) - s_unit;
            let db = n.dot(b) - s_unit;
            let a_in = da <= 0.0;
            let b_in = db <= 0.0;
            if a_in && b_in {
                out[len] = b;
                len += 1;
            } else if a_in && !b_in {
                let denom = da - db;
                let t = if denom.abs() > 0.0 { (da / denom).clamp(0.0, 1.0) } else { 0.0 };
                let p = a + (b - a) * t;
                out[len] = p;
                len += 1;
                cut_sum = cut_sum + p;
                cut_count += 1;
            } else if !a_in && b_in {
                let denom = da - db;
                let t = if denom.abs() > 0.0 { (da / denom).clamp(0.0, 1.0) } else { 1.0 };
                let p = a + (b - a) * t;
                out[len] = p;
                len += 1;
                out[len] = b;
                len += 1;
                cut_sum = cut_sum + p;
                cut_count += 1;
            }
        }
        clipped[f_idx] = out;
        counts[f_idx] = len;
    }

    if cut_count == 0 {
        let inside = n.dot(Vec3::new(0.5, 0.5, 0.5)) <= s_unit;
        return (if inside { 1.0 } else { 0.0 }, Vec3::ZERO);
    }

    // Shift tetrahedron apex onto the cut plane so the cut face contributes zero and small-alpha
    // corner volumes avoid large-triangle cancellation.
    let v_ref = cut_sum * (1.0 / cut_count as f64);
    let mut vol6 = 0.0_f64;
    let mut moment24 = Vec3::ZERO;

    for f_idx in 0..6 {
        let len = counts[f_idx];
        if len < 3 {
            continue;
        }
        let poly = &clipped[f_idx];
        let p0 = poly[0] - v_ref;
        for m in 1..(len - 1) {
            let p1 = poly[m] - v_ref;
            let p2 = poly[m + 1] - v_ref;
            let v6 = p0.dot(p1.cross(p2));
            vol6 += v6;
            moment24 = moment24 + (p0 + p1 + p2) * v6;
        }
    }

    let vol = vol6 / 6.0;
    if !vol.is_finite() || vol <= 0.0 {
        return (0.0, Vec3::ZERO);
    }
    let x_bar = v_ref + moment24 * (1.0 / (4.0 * vol6));
    let offset = Vec3::new(
        (x_bar.x - 0.5).clamp(-0.5, 0.5),
        (x_bar.y - 0.5).clamp(-0.5, 0.5),
        (x_bar.z - 0.5).clamp(-0.5, 0.5),
    );
    (vol, offset)
}

/// Exact liquid centroid offset `x_bar - (0.5, 0.5, 0.5)` in `[-0.5, 0.5]^3` (unit-cube
/// coordinates) for a mixed cell with outward liquid-to-air normal `normal` and Scardovelli–Zaleski
/// plane constant `alpha` (`n · x <= s_unit`).
///
/// Returns [`Vec3::ZERO`] immediately for bulk cells (`alpha <= 0.0 || alpha >= 1.0`).
#[must_use]
pub fn plic_liquid_centroid_offset(normal: Vec3, alpha: f64) -> Vec3 {
    plic_liquid_volume_and_centroid_offset(normal, alpha).1
}

/// Evaluates the exact liquid volume in a neighbouring unit cube shifted by integer offset
/// `(di, dj, dk)` from the central cell `(0, 0, 0)` where plane `(normal, alpha_c)` holds.
#[inline]
fn plic_neighbour_volume(normal: Vec3, alpha_c: f64, di: f64, dj: f64, dk: f64) -> f64 {
    let s1 = normal.x.abs() + normal.y.abs() + normal.z.abs();
    if s1 <= 1e-30 {
        return if alpha_c >= 0.5 { 1.0 } else { 0.0 };
    }
    let neg_sum = if normal.x < 0.0 { normal.x } else { 0.0 }
        + if normal.y < 0.0 { normal.y } else { 0.0 }
        + if normal.z < 0.0 { normal.z } else { 0.0 };
    let s_c = alpha_c * s1 + neg_sum;
    // In neighbour cell: x_c = x_nb + (di, dj, dk), so n . x_nb <= s_c - n . (di, dj, dk).
    let s_nb = s_c - (normal.x * di + normal.y * dj + normal.z * dk);
    let alpha_nb = (s_nb - neg_sum) / s1;
    plic_volume_unit(normal, alpha_nb)
}

/// Coupled Level-Set and Volume-of-Fluid (`CLSVOF`) uniform 3D free-surface liquid solver.
#[derive(Clone, Debug)]
pub struct ClsvofGrid {
    /// Uniform grid dimensions and cell pitch `h`.
    pub dims: FluidDims,
    /// Physical and solver parameters.
    pub params: FreeSurfaceParams,
    /// Static solid obstacle occupancy and open-face mask (`0` = closed, `1` = open).
    pub mask: SolidMask,
    /// Authoritative liquid volume fill fraction `f_i in [0, 1]`, length `cell_count`.
    pub fill: Vec<f64>,
    /// Derived signed-distance level set `phi_ls`, metres (`< 0` liquid, `> 0` air).
    pub phi_ls: Vec<f64>,
    /// Staggered x-face velocities `u`, `m/s`, length `(nx + 1) * ny * nz`.
    pub u: Vec<f64>,
    /// Staggered y-face velocities `v`, `m/s`, length `nx * (ny + 1) * nz`.
    pub v: Vec<f64>,
    /// Staggered z-face velocities `w`, `m/s`, length `nx * ny * (nz + 1)`.
    pub w: Vec<f64>,
    /// Perturbation kinematic pressure `p' / rho_w` (or full `p / rho_w` in `FullPressureControl`).
    pub p_prime: Vec<f64>,
    /// Discrete velocity divergence `div u` on cells, `1/s`.
    pub div: Vec<f64>,
    /// Authoritative mass conservation ledger.
    pub ledger: MassLedger,
    /// Number of completed time steps.
    pub step_count: usize,
    /// Liquid volume (`m^3`) that entered across open outer boundaries during the latest VOF step.
    pub(crate) last_boundary_inflow_m3: f64,
    /// Liquid volume (`m^3`) that exited across open outer boundaries during the latest VOF step.
    pub(crate) last_boundary_outflow_m3: f64,
    // Pre-allocated scratch buffers.
    u_tmp: Vec<f64>,
    v_tmp: Vec<f64>,
    w_tmp: Vec<f64>,
    fill_tmp: Vec<f64>,
    phi_tmp: Vec<f64>,
    planes: Vec<Option<PlicPlane>>,
}

impl ClsvofGrid {
    /// Creates an empty (all-air) CLSVOF grid matching `dims` and `mask`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `params` validation fails or `mask.dims != dims`.
    pub fn new(dims: FluidDims, mask: SolidMask, params: FreeSurfaceParams) -> Result<Self, FluidError> {
        params.validate()?;
        if mask.dims != dims {
            return Err(FluidError::MaskMismatch("SolidMask dimensions do not match ClsvofGrid".into()));
        }
        let n_cells = dims.cell_count();
        let sentinel = 1e6 * dims.h;
        Ok(Self {
            dims,
            params,
            mask,
            fill: vec![0.0; n_cells],
            phi_ls: vec![sentinel; n_cells],
            u: vec![0.0; dims.u_count()],
            v: vec![0.0; dims.v_count()],
            w: vec![0.0; dims.w_count()],
            p_prime: vec![0.0; n_cells],
            div: vec![0.0; n_cells],
            ledger: MassLedger::default(),
            step_count: 0,
            last_boundary_inflow_m3: 0.0,
            last_boundary_outflow_m3: 0.0,
            u_tmp: vec![0.0; dims.u_count()],
            v_tmp: vec![0.0; dims.v_count()],
            w_tmp: vec![0.0; dims.w_count()],
            fill_tmp: vec![0.0; n_cells],
            phi_tmp: vec![0.0; n_cells],
            planes: vec![None; n_cells],
        })
    }

    /// Initialises a flat horizontal free surface at world height `z_surf` (liquid below `z_surf`,
    /// air above), updates `params.z_ref = z_surf`, rebuilds `phi_ls`, and resets [`MassLedger`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `z_surf` is non-finite.
    pub fn set_flat_surface(&mut self, z_surf: f64) -> Result<(), FluidError> {
        if !z_surf.is_finite() {
            return Err(FluidError::InvalidParams(format!("z_surf must be finite, got {z_surf}")));
        }
        self.params.z_ref = z_surf;
        self.params.ref_point = Some(Vec3::new(0.0, 0.0, z_surf));
        let h = self.dims.h;
        for k in 0..self.dims.nz {
            let z_lo = self.dims.origin.z + (k as f64) * h;
            let frac = ((z_surf - z_lo) / h).clamp(0.0, 1.0);
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    self.fill[c] = if self.mask.solid[c] != 0 { 0.0 } else { frac };
                }
            }
        }
        self.reset_state_after_fill();
        Ok(())
    }

    /// Initialises a tilted flat hydrostatic free surface passing through `plane_point` with
    /// outward liquid-to-air normal `outward_normal` (liquid where
    /// `outward_normal · (x - plane_point) <= 0`), aligns `params.gravity_dir = -normal`,
    /// sets `params.ref_point = Some(plane_point)`, computes exact analytical cell fill fractions,
    /// derives `phi_ls`, and resets [`MassLedger`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `plane_point` or `outward_normal` is non-finite or
    /// `outward_normal` is zero.
    pub fn set_hydrostatic_plane(
        &mut self,
        plane_point: Vec3,
        outward_normal: Vec3,
    ) -> Result<(), FluidError> {
        if !plane_point.x.is_finite() || !plane_point.y.is_finite() || !plane_point.z.is_finite() {
            return Err(FluidError::InvalidParams("plane_point must be finite".into()));
        }
        let norm_len = outward_normal.length();
        if !norm_len.is_finite() || norm_len <= 1e-15 {
            return Err(FluidError::InvalidParams("outward_normal must be finite and non-zero".into()));
        }
        let n = outward_normal * (1.0 / norm_len);
        self.params.gravity_dir = -n;
        self.params.ref_point = Some(plane_point);
        self.params.z_ref = plane_point.z;

        let h = self.dims.h;
        let s1 = n.x.abs() + n.y.abs() + n.z.abs();
        let neg_sum = if n.x < 0.0 { n.x } else { 0.0 }
            + if n.y < 0.0 { n.y } else { 0.0 }
            + if n.z < 0.0 { n.z } else { 0.0 };

        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        self.fill[c] = 0.0;
                        continue;
                    }
                    let cell_lo = Vec3::new(
                        self.dims.origin.x + i as f64 * h,
                        self.dims.origin.y + j as f64 * h,
                        self.dims.origin.z + k as f64 * h,
                    );
                    let s_unit = n.dot(plane_point - cell_lo) / h;
                    let alpha = (s_unit - neg_sum) / s1;
                    self.fill[c] = plic_volume_unit(n, alpha);
                }
            }
        }
        self.reset_state_after_fill();
        Ok(())
    }

    /// Initialises `fill` by exact sub-cell quadrature of an implicit signed-distance function
    /// `sdf(x)` (`sdf <= 0` liquid, `sdf > 0` air) with `subsamples^3` Gauss-midpoint samples in
    /// boundary cells, then derives `phi_ls` and resets [`MassLedger`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `subsamples == 0`.
    pub fn set_fill_from_sdf<F: Fn(Vec3) -> f64>(
        &mut self,
        sdf: F,
        subsamples: usize,
    ) -> Result<(), FluidError> {
        if subsamples == 0 {
            return Err(FluidError::InvalidParams("subsamples must be >= 1".into()));
        }
        let h = self.dims.h;
        let margin = 0.9 * h * 3.0_f64.sqrt();
        let inv_n = 1.0 / subsamples as f64;
        let total_pts = (subsamples * subsamples * subsamples) as f64;

        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        self.fill[c] = 0.0;
                        continue;
                    }
                    let centre = self.dims.cell_centre(i, j, k);
                    let d = sdf(centre);
                    if d <= -margin {
                        self.fill[c] = 1.0;
                    } else if d >= margin {
                        self.fill[c] = 0.0;
                    } else {
                        let x0 = self.dims.origin.x + (i as f64) * h;
                        let y0 = self.dims.origin.y + (j as f64) * h;
                        let z0 = self.dims.origin.z + (k as f64) * h;
                        let mut count = 0usize;
                        for sk in 0..subsamples {
                            let z = z0 + (sk as f64 + 0.5) * inv_n * h;
                            for sj in 0..subsamples {
                                let y = y0 + (sj as f64 + 0.5) * inv_n * h;
                                for si in 0..subsamples {
                                    let x = x0 + (si as f64 + 0.5) * inv_n * h;
                                    if sdf(Vec3::new(x, y, z)) <= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                        self.fill[c] = count as f64 / total_pts;
                    }
                }
            }
        }
        self.reset_state_after_fill();
        Ok(())
    }

    /// Sets cell fill fractions explicitly (clamped/validated to `[0.0, 1.0]`), derives `phi_ls`,
    /// and resets [`MassLedger`].
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on bad input.
    pub fn set_fill(&mut self, fill: &[f64]) -> Result<(), FluidError> {
        if fill.len() != self.dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "fill length {} != cell_count {}",
                fill.len(),
                self.dims.cell_count()
            )));
        }
        for (c, &f) in fill.iter().enumerate() {
            if !f.is_finite() || !(-1e-12..=1.0 + 1e-12).contains(&f) {
                return Err(FluidError::InvalidParams(format!(
                    "fill[{c}] must be finite in [0, 1], got {f}"
                )));
            }
            self.fill[c] = if self.mask.solid[c] != 0 { 0.0 } else { f.clamp(0.0, 1.0) };
        }
        self.reset_state_after_fill();
        Ok(())
    }

    fn reset_state_after_fill(&mut self) {
        self.u.fill(0.0);
        self.v.fill(0.0);
        self.w.fill(0.0);
        self.p_prime.fill(0.0);
        self.div.fill(0.0);
        self.step_count = 0;
        self.last_boundary_inflow_m3 = 0.0;
        self.last_boundary_outflow_m3 = 0.0;
        let m0 = self.liquid_mass_kg();
        self.ledger = MassLedger {
            initial_kg: m0,
            redistributed_kg: 0.0,
            divergence_account_kg: 0.0,
            current_kg: m0,
            remainder_kg: 0.0,
        };
        self.recompute_level_set();
    }

    /// Total liquid mass `sum_i rho_water * fill_i * vol_frac_i * h^3`, kg.
    #[must_use]
    pub fn liquid_mass_kg(&self) -> f64 {
        let cell_vol = self.dims.h * self.dims.h * self.dims.h;
        let sum: f64 = self.fill.iter().zip(self.mask.vol_frac.iter()).map(|(&f, &vf)| f * vf).sum();
        sum * self.params.rho_water * cell_vol
    }

    /// Liquid volume (`m^3`) that entered across open outer boundaries during the latest VOF step.
    #[must_use]
    pub const fn last_boundary_inflow_m3(&self) -> f64 {
        self.last_boundary_inflow_m3
    }

    /// Liquid volume (`m^3`) that exited across open outer boundaries during the latest VOF step.
    #[must_use]
    pub const fn last_boundary_outflow_m3(&self) -> f64 {
        self.last_boundary_outflow_m3
    }

    /// Per-cell liquid mass vector `rho_water * fill_i * vol_frac_i * h^3` (`kg`), ready for
    /// Cavendish gravitational response reads.
    #[must_use]
    pub fn cell_masses_kg(&self) -> Vec<f64> {
        let factor = self.params.rho_water * self.dims.h * self.dims.h * self.dims.h;
        self.fill.iter().zip(self.mask.vol_frac.iter()).map(|(&f, &vf)| f * vf * factor).collect()
    }

    /// Reconstructs PLIC planes on all mixed cells (`0 < fill < 1`) and derives the signed-distance
    /// level set `phi_ls` (`< 0` liquid, `> 0` air) across the narrow band via Fast Sweeping.
    pub fn recompute_level_set(&mut self) {
        self.reconstruct_all_plic_planes();
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let h = self.dims.h;
        let sentinel = 1e6 * h;
        let n_cells = self.dims.cell_count();
        let mut frozen = vec![false; n_cells];
        let mut best_abs = vec![sentinel; n_cells];

        for c in 0..n_cells {
            if self.mask.solid[c] != 0 {
                self.phi_ls[c] = sentinel;
                frozen[c] = true;
                continue;
            }
            let sign = if self.fill[c] > 0.5 { -1.0 } else { 1.0 };
            self.phi_ls[c] = sign * sentinel;
        }

        // Seed 1: exact PLIC plane signed distance in mixed cells + exact closest-point polygon
        // distance to their 3x3x3 neighbourhood, freezing mixed cells and immediate 26-neighbours.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    let Some(plane) = self.planes[c] else {
                        continue;
                    };
                    self.phi_ls[c] = plane.signed_dist_centre_m;
                    best_abs[c] = plane.signed_dist_centre_m.abs();
                    frozen[c] = true;

                    let centre_m = self.dims.cell_centre(i, j, k);
                    let i0 = i.saturating_sub(1);
                    let i1 = (i + 1).min(nx - 1);
                    let j0 = j.saturating_sub(1);
                    let j1 = (j + 1).min(ny - 1);
                    let k0 = k.saturating_sub(1);
                    let k1 = (k + 1).min(nz - 1);

                    for nk in k0..=k1 {
                        for nj in j0..=j1 {
                            for ni in i0..=i1 {
                                let nc = self.dims.cell_idx(ni, nj, nk);
                                if nc == c || self.mask.solid[nc] != 0 || self.planes[nc].is_some() {
                                    continue;
                                }
                                let p_nb = self.dims.cell_centre(ni, nj, nk);
                                let d = plic_polygon_distance(p_nb, centre_m, h, &plane);
                                if d < best_abs[nc] {
                                    best_abs[nc] = d;
                                    let sign = if self.fill[nc] > 0.5 { -1.0 } else { 1.0 };
                                    self.phi_ls[nc] = sign * d;
                                }
                                frozen[nc] = true;
                            }
                        }
                    }
                }
            }
        }

        // Seed 2: sharp cell-aligned liquid/air faces (f > 0.5 adjacent to f <= 0.5 with no mixed
        // cell, e.g. z_surf = 3.0 * h) lie at exact distance 0.5 * h from both cell centres.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        continue;
                    }
                    let liq_c = self.fill[c] > 0.5;
                    let nbs = [
                        (i > 0).then(|| self.dims.cell_idx(i - 1, j, k)),
                        (i + 1 < nx).then(|| self.dims.cell_idx(i + 1, j, k)),
                        (j > 0).then(|| self.dims.cell_idx(i, j - 1, k)),
                        (j + 1 < ny).then(|| self.dims.cell_idx(i, j + 1, k)),
                        (k > 0).then(|| self.dims.cell_idx(i, j, k - 1)),
                        (k + 1 < nz).then(|| self.dims.cell_idx(i, j, k + 1)),
                    ];
                    for nb_opt in nbs {
                        let Some(nb) = nb_opt else { continue };
                        if self.mask.solid[nb] != 0 {
                            continue;
                        }
                        if liq_c != (self.fill[nb] > 0.5)
                            && self.planes[c].is_none()
                            && self.planes[nb].is_none()
                        {
                            let d = 0.5 * h;
                            if d < best_abs[c] {
                                best_abs[c] = d;
                                self.phi_ls[c] = if liq_c { -d } else { d };
                                frozen[c] = true;
                            }
                        }
                    }
                }
            }
        }

        // 8-octant Godunov Eikonal Fast Sweeping (2 full passes) across the narrow band.
        self.fast_sweep_eikonal(&frozen, h);
    }

    fn fast_sweep_eikonal(&mut self, frozen: &[bool], h: f64) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let max_band = (self.params.level_set_band_cells as f64 + 2.0) * h;
        let sentinel = 1e5 * h;

        let dirs: [(bool, bool, bool); 8] = [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (true, true, false),
            (false, false, true),
            (true, false, true),
            (false, true, true),
            (true, true, true),
        ];

        for _pass in 0..2 {
            for &(rev_x, rev_y, rev_z) in &dirs {
                for kk in 0..nz {
                    let k = if rev_z { nz - 1 - kk } else { kk };
                    for jj in 0..ny {
                        let j = if rev_y { ny - 1 - jj } else { jj };
                        for ii in 0..nx {
                            let i = if rev_x { nx - 1 - ii } else { ii };
                            let c = self.dims.cell_idx(i, j, k);
                            if frozen[c] || self.mask.solid[c] != 0 {
                                continue;
                            }
                            let is_liq = self.fill[c] > 0.5;
                            let sign = if is_liq { -1.0 } else { 1.0 };

                            let ax = self.min_same_sign_nb_x(i, j, k, is_liq, sentinel);
                            let ay = self.min_same_sign_nb_y(i, j, k, is_liq, sentinel);
                            let az = self.min_same_sign_nb_z(i, j, k, is_liq, sentinel);
                            let d_new = godunov_eikonal_3d(ax, ay, az, h);
                            if d_new < max_band && d_new < self.phi_ls[c].abs() {
                                self.phi_ls[c] = sign * d_new;
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn min_same_sign_nb_x(&self, i: usize, j: usize, k: usize, is_liq: bool, sentinel: f64) -> f64 {
        let mut best = sentinel;
        if i > 0 {
            let nb = self.dims.cell_idx(i - 1, j, k);
            if self.mask.solid[nb] == 0 && (self.phi_ls[nb] < 0.0) == is_liq {
                best = best.min(self.phi_ls[nb].abs());
            }
        }
        if i + 1 < self.dims.nx {
            let nb = self.dims.cell_idx(i + 1, j, k);
            if self.mask.solid[nb] == 0 && (self.phi_ls[nb] < 0.0) == is_liq {
                best = best.min(self.phi_ls[nb].abs());
            }
        }
        best
    }

    #[inline]
    fn min_same_sign_nb_y(&self, i: usize, j: usize, k: usize, is_liq: bool, sentinel: f64) -> f64 {
        let mut best = sentinel;
        if j > 0 {
            let nb = self.dims.cell_idx(i, j - 1, k);
            if self.mask.solid[nb] == 0 && (self.phi_ls[nb] < 0.0) == is_liq {
                best = best.min(self.phi_ls[nb].abs());
            }
        }
        if j + 1 < self.dims.ny {
            let nb = self.dims.cell_idx(i, j + 1, k);
            if self.mask.solid[nb] == 0 && (self.phi_ls[nb] < 0.0) == is_liq {
                best = best.min(self.phi_ls[nb].abs());
            }
        }
        best
    }

    #[inline]
    fn min_same_sign_nb_z(&self, i: usize, j: usize, k: usize, is_liq: bool, sentinel: f64) -> f64 {
        let mut best = sentinel;
        if k > 0 {
            let nb = self.dims.cell_idx(i, j, k - 1);
            if self.mask.solid[nb] == 0 && (self.phi_ls[nb] < 0.0) == is_liq {
                best = best.min(self.phi_ls[nb].abs());
            }
        }
        if k + 1 < self.dims.nz {
            let nb = self.dims.cell_idx(i, j, k + 1);
            if self.mask.solid[nb] == 0 && (self.phi_ls[nb] < 0.0) == is_liq {
                best = best.min(self.phi_ls[nb].abs());
            }
        }
        best
    }

    /// Reconstructs PLIC planes (`normal`, `alpha`, `signed_dist_centre_m`) for all mixed cells.
    fn reconstruct_all_plic_planes(&mut self) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let h = self.dims.h;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    let f = self.fill[c];
                    if self.mask.solid[c] != 0 || f <= 1e-14 || f >= 1.0 - 1e-14 {
                        self.planes[c] = None;
                        continue;
                    }
                    let normal = self.reconstruct_mixed_normal(i, j, k, f);
                    let alpha = plic_alpha_from_volume(normal, f);
                    let s1 = normal.x.abs() + normal.y.abs() + normal.z.abs();
                    let signed_dist_centre_m = -(alpha - 0.5) * s1 * h;
                    self.planes[c] = Some(PlicPlane { normal, alpha, signed_dist_centre_m });
                }
            }
        }
    }

    /// Returns reconstructed PLIC planes (`Some` on mixed cells `0 < fill < 1`, `None` otherwise).
    #[must_use]
    pub fn plic_planes(&self) -> &[Option<PlicPlane>] {
        &self.planes
    }

    #[inline]
    fn sample_fill_for_normal(&self, i: isize, j: isize, k: isize, f_center: f64) -> f64 {
        let ci = i.clamp(0, self.dims.nx as isize - 1) as usize;
        let cj = j.clamp(0, self.dims.ny as isize - 1) as usize;
        let ck = k.clamp(0, self.dims.nz as isize - 1) as usize;
        let idx = self.dims.cell_idx(ci, cj, ck);
        if self.mask.solid[idx] != 0 { f_center } else { self.fill[idx] }
    }

    /// Computes the 27-point Parker–Youngs normal followed by 3D ELVIRA height-function selection
    /// and a short Gauss–Newton tangent polish so tilted planes recover their exact normal.
    fn reconstruct_mixed_normal(&self, i: usize, j: usize, k: usize, f_center: f64) -> Vec3 {
        let ii = i as isize;
        let jj = j as isize;
        let kk = k as isize;

        // Gather 3x3x3 stencil once.
        let mut stencil = [[[0.0_f64; 3]; 3]; 3];
        let mut is_fluid_nb = [[[true; 3]; 3]; 3];
        for (dk, dz) in (-1..=1).enumerate() {
            for (dj, dy) in (-1..=1).enumerate() {
                for (di, dx) in (-1..=1).enumerate() {
                    let gx = ii + dx;
                    let gy = jj + dy;
                    let gz = kk + dz;
                    stencil[dk][dj][di] = self.sample_fill_for_normal(gx, gy, gz, f_center);
                    if gx >= 0
                        && gx < self.dims.nx as isize
                        && gy >= 0
                        && gy < self.dims.ny as isize
                        && gz >= 0
                        && gz < self.dims.nz as isize
                    {
                        let idx = self.dims.cell_idx(gx as usize, gy as usize, gz as usize);
                        is_fluid_nb[dk][dj][di] = self.mask.solid[idx] == 0;
                    } else {
                        is_fluid_nb[dk][dj][di] = false;
                    }
                }
            }
        }

        // 27-point Parker-Youngs weighted gradient (-grad f).
        let mut gx = 0.0_f64;
        let mut gy = 0.0_f64;
        let mut gz = 0.0_f64;
        for (dk, dz) in (-1..=1_i32).enumerate() {
            for (dj, dy) in (-1..=1_i32).enumerate() {
                for (di, dx) in (-1..=1_i32).enumerate() {
                    let w = match dx.abs() + dy.abs() + dz.abs() {
                        0 => 0.0,
                        1 => 4.0,
                        2 => 2.0,
                        _ => 1.0,
                    };
                    let val = stencil[dk][dj][di];
                    gx -= w * f64::from(dx) * val;
                    gy -= w * f64::from(dy) * val;
                    gz -= w * f64::from(dz) * val;
                }
            }
        }
        let youngs_raw = Vec3::new(gx, gy, gz);
        let youngs_len = youngs_raw.length();
        let mut best_n = if youngs_len > 1e-15 { youngs_raw * (1.0 / youngs_len) } else { Vec3::Z };
        let mut best_err = stencil_plic_error(&stencil, &is_fluid_nb, best_n, f_center);
        if best_err <= 1e-26 {
            return best_n;
        }

        // 3D ELVIRA candidates: for each axis whose Youngs component is non-trivial, test
        // backward/central/forward 3-cell column height slopes in the two transverse axes.
        let mut candidates = Vec::with_capacity(28);
        for axis in 0..3 {
            let sign = match axis {
                0 => {
                    if gx >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                1 => {
                    if gy >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                _ => {
                    if gz >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
            };
            let mut h_col = [[0.0_f64; 3]; 3];
            for u in 0..3 {
                for v in 0..3 {
                    h_col[u][v] = match axis {
                        0 => stencil[v][u][0] + stencil[v][u][1] + stencil[v][u][2],
                        1 => stencil[v][0][u] + stencil[v][1][u] + stencil[v][2][u],
                        _ => stencil[0][v][u] + stencil[1][v][u] + stencil[2][v][u],
                    };
                }
            }
            let slopes_u =
                [h_col[1][1] - h_col[0][1], 0.5 * (h_col[2][1] - h_col[0][1]), h_col[2][1] - h_col[1][1]];
            let slopes_v =
                [h_col[1][1] - h_col[1][0], 0.5 * (h_col[1][2] - h_col[1][0]), h_col[1][2] - h_col[1][1]];
            for &su in &slopes_u {
                for &sv in &slopes_v {
                    let cand = match axis {
                        0 => Vec3::new(sign, -su, -sv),
                        1 => Vec3::new(-su, sign, -sv),
                        _ => Vec3::new(-su, -sv, sign),
                    };
                    let len = cand.length();
                    if len > 1e-15 {
                        candidates.push(cand * (1.0 / len));
                    }
                }
            }
        }
        // Also test symmetric sign flips on axis-aligned cases if Youngs was near zero.
        if youngs_len <= 1e-15 {
            candidates.push(Vec3::new(0.0, 0.0, -1.0));
        }

        for cand in candidates {
            let err = stencil_plic_error(&stencil, &is_fluid_nb, cand, f_center);
            if err < best_err {
                best_err = err;
                best_n = cand;
            }
        }

        // Tangent-space Gauss-Newton polish (LVIRA) when residual is small (planar/smooth) to
        // recover exact tilted-plane normals even if outer stencil cells saturate at 0 or 1.
        if best_err > 1e-24 && best_err < 0.1 {
            let mut n = best_n;
            let mut err = best_err;
            for _ in 0..5 {
                if err <= 1e-25 {
                    break;
                }
                let (t1, t2) = tangent_basis(n);
                let eps = 1e-6;
                let n1 = (n + t1 * eps).normalised();
                let n2 = (n + t2 * eps).normalised();
                let alpha0 = plic_alpha_from_volume(n, f_center);
                let alpha1 = plic_alpha_from_volume(n1, f_center);
                let alpha2 = plic_alpha_from_volume(n2, f_center);

                let mut jt_j = [[0.0_f64; 2]; 2];
                let mut jt_r = [0.0_f64; 2];
                let mut active_nb = 0usize;
                for (dk, dz) in (-1..=1_i32).enumerate() {
                    for (dj, dy) in (-1..=1_i32).enumerate() {
                        for (di, dx) in (-1..=1_i32).enumerate() {
                            if !is_fluid_nb[dk][dj][di] || (dx == 0 && dy == 0 && dz == 0) {
                                continue;
                            }
                            let target = stencil[dk][dj][di];
                            let v0 =
                                plic_neighbour_volume(n, alpha0, f64::from(dx), f64::from(dy), f64::from(dz));
                            let v1 = plic_neighbour_volume(
                                n1,
                                alpha1,
                                f64::from(dx),
                                f64::from(dy),
                                f64::from(dz),
                            );
                            let v2 = plic_neighbour_volume(
                                n2,
                                alpha2,
                                f64::from(dx),
                                f64::from(dy),
                                f64::from(dz),
                            );
                            let r = v0 - target;
                            let j1 = (v1 - v0) / eps;
                            let j2 = (v2 - v0) / eps;
                            jt_j[0][0] += j1 * j1;
                            jt_j[0][1] += j1 * j2;
                            jt_j[1][0] += j1 * j2;
                            jt_j[1][1] += j2 * j2;
                            jt_r[0] += j1 * r;
                            jt_r[1] += j2 * r;
                            active_nb += 1;
                        }
                    }
                }
                if active_nb < 3 {
                    break;
                }
                // Levenberg-Marquardt damping for ill-conditioned axis-aligned planes.
                let damp = 1e-12;
                let a00 = jt_j[0][0] + damp;
                let a01 = jt_j[0][1];
                let a11 = jt_j[1][1] + damp;
                let det = a00 * a11 - a01 * a01;
                if det <= 1e-28 {
                    break;
                }
                let d1 = -(a11 * jt_r[0] - a01 * jt_r[1]) / det;
                let d2 = -(a00 * jt_r[1] - a01 * jt_r[0]) / det;
                let step_norm = (d1 * d1 + d2 * d2).sqrt();
                if step_norm <= 1e-14 {
                    break;
                }
                let scale = if step_norm > 0.25 { 0.25 / step_norm } else { 1.0 };
                let mut accepted = false;
                let mut factor = scale;
                for _ in 0..4 {
                    let cand_step = n + (t1 * d1 + t2 * d2) * factor;
                    let cand = Vec3::new(
                        if self.dims.nx == 1 { 0.0 } else { cand_step.x },
                        if self.dims.ny == 1 { 0.0 } else { cand_step.y },
                        if self.dims.nz == 1 { 0.0 } else { cand_step.z },
                    )
                    .normalised();
                    let cand_err = stencil_plic_error(&stencil, &is_fluid_nb, cand, f_center);
                    if cand_err < err {
                        n = cand;
                        err = cand_err;
                        accepted = true;
                        break;
                    }
                    factor *= 0.5;
                }
                if !accepted {
                    break;
                }
            }
            best_n = n;
        }

        best_n
    }

    /// Checks the strict directional Courant condition (`dt * sum_d max(|u_-|, |u_+|) / h < 0.5`).
    ///
    /// # Errors
    /// Returns [`FluidError::CflExceeded`] if `dt <= 0`, non-finite, or `courant >= 0.5`.
    pub fn check_cfl(&self, dt: f64) -> Result<f64, FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::CflExceeded { courant: f64::NAN, limit: MAX_DIRECTIONAL_COURANT });
        }
        let inv_h = 1.0 / self.dims.h;
        let mut max_c = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        continue;
                    }
                    let u_max = self.u[self.dims.u_idx(i, j, k)]
                        .abs()
                        .max(self.u[self.dims.u_idx(i + 1, j, k)].abs());
                    let v_max = self.v[self.dims.v_idx(i, j, k)]
                        .abs()
                        .max(self.v[self.dims.v_idx(i, j + 1, k)].abs());
                    let w_max = self.w[self.dims.w_idx(i, j, k)]
                        .abs()
                        .max(self.w[self.dims.w_idx(i, j, k + 1)].abs());
                    let cell_c = dt * inv_h * (u_max + v_max + w_max);
                    max_c = nan_max(max_c, cell_c);
                }
            }
        }
        if !max_c.is_finite() || max_c >= MAX_DIRECTIONAL_COURANT {
            return Err(FluidError::CflExceeded { courant: max_c, limit: MAX_DIRECTIONAL_COURANT });
        }
        Ok(max_c)
    }

    /// Advects `fill` for one step `dt` using the current face velocities `(u, v, w)` without
    /// modifying velocity, updating [`MassLedger`] and reconstructing `phi_ls`.
    ///
    /// Dispatches according to [`FreeSurfaceParams::control`]:
    /// - `None` / `FullPressureControl`: conservative 3-sweep Weymouth–Yue (2010) PLIC advection
    ///   with fixed step indicator `c_tilde = (f > 0.5)` and conservative redistribution.
    /// - `ClipVofControl`: omits dilatation and naively clips `fill` to `[0, 1]`.
    /// - `PureLevelSetControl`: advects `phi_ls` directly by first-order upwind + Eikonal
    ///   reinitialisation without VOF mass conservation.
    ///
    /// # Errors
    /// Returns [`FluidError::CflExceeded`] if directional Courant `>= 0.5`.
    pub fn advect_vof_with_velocity(&mut self, dt: f64) -> Result<(), FluidError> {
        self.apply_flow_bc_velocities();
        let _ = self.check_cfl(dt)?;
        match self.params.control {
            FreeSurfaceControl::PureLevelSetControl => {
                self.advect_pure_level_set_control(dt);
                self.step_count += 1;
                return Ok(());
            }
            FreeSurfaceControl::ClipVofControl => {
                self.advect_wey_mouth_yue_internal(dt, true);
            }
            FreeSurfaceControl::None | FreeSurfaceControl::FullPressureControl => {
                self.advect_wey_mouth_yue_internal(dt, false);
            }
        }
        self.recompute_level_set();
        self.step_count += 1;
        Ok(())
    }

    fn advect_wey_mouth_yue_internal(&mut self, dt: f64, clip_control: bool) {
        let n_cells = self.dims.cell_count();
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let h = self.dims.h;
        let dt_over_h = dt / h;
        let cell_vol = h * h * h;
        let rho_w = self.params.rho_water;
        self.last_boundary_inflow_m3 = 0.0;
        self.last_boundary_outflow_m3 = 0.0;

        // Weymouth & Yue (2010) eq. (19): c_tilde fixed at start of step across all 3 sweeps.
        let mut c_tilde = vec![0.0_f64; n_cells];
        for c in 0..n_cells {
            if self.mask.solid[c] == 0 && self.fill[c] > 0.5 {
                c_tilde[c] = 1.0;
            }
        }

        // Accumulate divergence account before sweeps modify fill.
        if !clip_control {
            let mut div_acc = 0.0_f64;
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let c = self.dims.cell_idx(i, j, k);
                        if c_tilde[c] > 0.0 {
                            let div_c = self.cell_divergence(i, j, k);
                            div_acc += div_c * dt;
                        }
                    }
                }
            }
            self.ledger.divergence_account_kg += div_acc * rho_w * cell_vol;
        }

        let order = match self.step_count % 6 {
            0 => [Axis::X, Axis::Y, Axis::Z],
            1 => [Axis::Y, Axis::Z, Axis::X],
            2 => [Axis::Z, Axis::X, Axis::Y],
            3 => [Axis::Z, Axis::Y, Axis::X],
            4 => [Axis::Y, Axis::X, Axis::Z],
            _ => [Axis::X, Axis::Z, Axis::Y],
        };

        for axis in order {
            self.reconstruct_all_plic_planes();
            self.sweep_vof_axis(axis, dt_over_h, &c_tilde, clip_control);
        }

        if !clip_control {
            let redistributed_vol = self.redistribute_bounds_conservatively();
            self.ledger.redistributed_kg += redistributed_vol * rho_w * cell_vol;
        }

        self.ledger.current_kg = self.liquid_mass_kg();
        self.ledger.remainder_kg =
            self.ledger.current_kg - self.ledger.initial_kg - self.ledger.divergence_account_kg;
    }

    fn sweep_vof_axis(&mut self, axis: Axis, dt_over_h: f64, c_tilde: &[f64], clip_control: bool) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let h = self.dims.h;
        let cell_vol = h * h * h;
        let flow_bcs = self.params.flow_bcs;
        let has_open_bcs = !flow_bcs.is_all_wall();
        self.fill_tmp.copy_from_slice(&self.fill);

        match axis {
            Axis::X => {
                for k in 0..nz {
                    for j in 0..ny {
                        let mut prev_flux = 0.0_f64;
                        for i in 0..=nx {
                            let idx = self.dims.u_idx(i, j, k);
                            let flux = if i == 0 {
                                if has_open_bcs
                                    && flow_bcs.x_min != FaceFlowBc::Wall
                                    && self.mask.solid[self.dims.cell_idx(0, j, k)] == 0
                                {
                                    let cfl = self.u[idx] * dt_over_h;
                                    let f_vol = self.boundary_face_flux(
                                        flow_bcs.x_min,
                                        self.dims.cell_idx(0, j, k),
                                        Axis::X,
                                        false,
                                        k,
                                        cfl,
                                    );
                                    if f_vol > 0.0 {
                                        self.last_boundary_inflow_m3 += f_vol * cell_vol;
                                    } else if f_vol < 0.0 {
                                        self.last_boundary_outflow_m3 += (-f_vol) * cell_vol;
                                    }
                                    f_vol
                                } else {
                                    0.0
                                }
                            } else if i == nx {
                                if has_open_bcs
                                    && flow_bcs.x_max != FaceFlowBc::Wall
                                    && self.mask.solid[self.dims.cell_idx(nx - 1, j, k)] == 0
                                {
                                    let cfl = self.u[idx] * dt_over_h;
                                    let f_vol = self.boundary_face_flux(
                                        flow_bcs.x_max,
                                        self.dims.cell_idx(nx - 1, j, k),
                                        Axis::X,
                                        true,
                                        k,
                                        cfl,
                                    );
                                    if f_vol > 0.0 {
                                        self.last_boundary_outflow_m3 += f_vol * cell_vol;
                                    } else if f_vol < 0.0 {
                                        self.last_boundary_inflow_m3 += (-f_vol) * cell_vol;
                                    }
                                    f_vol
                                } else {
                                    0.0
                                }
                            } else if self.mask.ax[idx] <= 0.0 {
                                0.0
                            } else {
                                let cfl = self.u[idx] * dt_over_h;
                                self.face_flux_volume(
                                    self.dims.cell_idx(i - 1, j, k),
                                    self.dims.cell_idx(i, j, k),
                                    Axis::X,
                                    cfl,
                                )
                            };
                            if i > 0 {
                                let c = self.dims.cell_idx(i - 1, j, k);
                                if self.mask.solid[c] == 0 {
                                    let du = if clip_control {
                                        0.0
                                    } else {
                                        let u_l = self.face_vel_x(i - 1, j, k);
                                        let u_r = self.face_vel_x(i, j, k);
                                        c_tilde[c] * (u_r - u_l) * dt_over_h
                                    };
                                    let next_f = self.fill[c] - (flux - prev_flux) + du;
                                    self.fill_tmp[c] =
                                        if clip_control { next_f.clamp(0.0, 1.0) } else { next_f };
                                }
                            }
                            prev_flux = flux;
                        }
                    }
                }
            }
            Axis::Y => {
                for k in 0..nz {
                    for i in 0..nx {
                        let mut prev_flux = 0.0_f64;
                        for j in 0..=ny {
                            let idx = self.dims.v_idx(i, j, k);
                            let flux = if j == 0 {
                                if has_open_bcs
                                    && flow_bcs.y_min != FaceFlowBc::Wall
                                    && self.mask.solid[self.dims.cell_idx(i, 0, k)] == 0
                                {
                                    let cfl = self.v[idx] * dt_over_h;
                                    let f_vol = self.boundary_face_flux(
                                        flow_bcs.y_min,
                                        self.dims.cell_idx(i, 0, k),
                                        Axis::Y,
                                        false,
                                        k,
                                        cfl,
                                    );
                                    if f_vol > 0.0 {
                                        self.last_boundary_inflow_m3 += f_vol * cell_vol;
                                    } else if f_vol < 0.0 {
                                        self.last_boundary_outflow_m3 += (-f_vol) * cell_vol;
                                    }
                                    f_vol
                                } else {
                                    0.0
                                }
                            } else if j == ny {
                                if has_open_bcs
                                    && flow_bcs.y_max != FaceFlowBc::Wall
                                    && self.mask.solid[self.dims.cell_idx(i, ny - 1, k)] == 0
                                {
                                    let cfl = self.v[idx] * dt_over_h;
                                    let f_vol = self.boundary_face_flux(
                                        flow_bcs.y_max,
                                        self.dims.cell_idx(i, ny - 1, k),
                                        Axis::Y,
                                        true,
                                        k,
                                        cfl,
                                    );
                                    if f_vol > 0.0 {
                                        self.last_boundary_outflow_m3 += f_vol * cell_vol;
                                    } else if f_vol < 0.0 {
                                        self.last_boundary_inflow_m3 += (-f_vol) * cell_vol;
                                    }
                                    f_vol
                                } else {
                                    0.0
                                }
                            } else if self.mask.ay[idx] <= 0.0 {
                                0.0
                            } else {
                                let cfl = self.v[idx] * dt_over_h;
                                self.face_flux_volume(
                                    self.dims.cell_idx(i, j - 1, k),
                                    self.dims.cell_idx(i, j, k),
                                    Axis::Y,
                                    cfl,
                                )
                            };
                            if j > 0 {
                                let c = self.dims.cell_idx(i, j - 1, k);
                                if self.mask.solid[c] == 0 {
                                    let dv = if clip_control {
                                        0.0
                                    } else {
                                        let v_l = self.face_vel_y(i, j - 1, k);
                                        let v_r = self.face_vel_y(i, j, k);
                                        c_tilde[c] * (v_r - v_l) * dt_over_h
                                    };
                                    let next_f = self.fill[c] - (flux - prev_flux) + dv;
                                    self.fill_tmp[c] =
                                        if clip_control { next_f.clamp(0.0, 1.0) } else { next_f };
                                }
                            }
                            prev_flux = flux;
                        }
                    }
                }
            }
            Axis::Z => {
                for j in 0..ny {
                    for i in 0..nx {
                        let mut prev_flux = 0.0_f64;
                        for k in 0..=nz {
                            let idx = self.dims.w_idx(i, j, k);
                            let flux = if k == 0 {
                                if has_open_bcs
                                    && flow_bcs.z_min != FaceFlowBc::Wall
                                    && self.mask.solid[self.dims.cell_idx(i, j, 0)] == 0
                                {
                                    let cfl = self.w[idx] * dt_over_h;
                                    let f_vol = self.boundary_face_flux(
                                        flow_bcs.z_min,
                                        self.dims.cell_idx(i, j, 0),
                                        Axis::Z,
                                        false,
                                        0,
                                        cfl,
                                    );
                                    if f_vol > 0.0 {
                                        self.last_boundary_inflow_m3 += f_vol * cell_vol;
                                    } else if f_vol < 0.0 {
                                        self.last_boundary_outflow_m3 += (-f_vol) * cell_vol;
                                    }
                                    f_vol
                                } else {
                                    0.0
                                }
                            } else if k == nz {
                                if has_open_bcs
                                    && flow_bcs.z_max != FaceFlowBc::Wall
                                    && self.mask.solid[self.dims.cell_idx(i, j, nz - 1)] == 0
                                {
                                    let cfl = self.w[idx] * dt_over_h;
                                    let f_vol = self.boundary_face_flux(
                                        flow_bcs.z_max,
                                        self.dims.cell_idx(i, j, nz - 1),
                                        Axis::Z,
                                        true,
                                        nz - 1,
                                        cfl,
                                    );
                                    if f_vol > 0.0 {
                                        self.last_boundary_outflow_m3 += f_vol * cell_vol;
                                    } else if f_vol < 0.0 {
                                        self.last_boundary_inflow_m3 += (-f_vol) * cell_vol;
                                    }
                                    f_vol
                                } else {
                                    0.0
                                }
                            } else if self.mask.az[idx] <= 0.0 {
                                0.0
                            } else {
                                let cfl = self.w[idx] * dt_over_h;
                                self.face_flux_volume(
                                    self.dims.cell_idx(i, j, k - 1),
                                    self.dims.cell_idx(i, j, k),
                                    Axis::Z,
                                    cfl,
                                )
                            };
                            if k > 0 {
                                let c = self.dims.cell_idx(i, j, k - 1);
                                if self.mask.solid[c] == 0 {
                                    let dw = if clip_control {
                                        0.0
                                    } else {
                                        let w_l = self.face_vel_z(i, j, k - 1);
                                        let w_r = self.face_vel_z(i, j, k);
                                        c_tilde[c] * (w_r - w_l) * dt_over_h
                                    };
                                    let next_f = self.fill[c] - (flux - prev_flux) + dw;
                                    self.fill_tmp[c] =
                                        if clip_control { next_f.clamp(0.0, 1.0) } else { next_f };
                                }
                            }
                            prev_flux = flux;
                        }
                    }
                }
            }
        }

        std::mem::swap(&mut self.fill, &mut self.fill_tmp);
    }

    #[inline]
    fn inflow_ghost_fill(&self, surface_z_m: f64, axis: Axis, is_max_face: bool, k_coord: usize) -> f64 {
        let h = self.dims.h;
        match axis {
            Axis::X | Axis::Y => {
                let z_lo = self.dims.origin.z + (k_coord as f64) * h;
                ((surface_z_m - z_lo) / h).clamp(0.0, 1.0)
            }
            Axis::Z => {
                if !is_max_face {
                    if surface_z_m > self.dims.origin.z { 1.0 } else { 0.0 }
                } else {
                    let z_top = self.dims.origin.z + (self.dims.nz as f64) * h;
                    if surface_z_m >= z_top { 1.0 } else { 0.0 }
                }
            }
        }
    }

    #[inline]
    fn boundary_face_flux(
        &self,
        bc: FaceFlowBc,
        c_adj: usize,
        axis: Axis,
        is_max_face: bool,
        k_coord: usize,
        cfl: f64,
    ) -> f64 {
        if cfl == 0.0 {
            return 0.0;
        }
        // Flow is outward when (is_max_face && cfl > 0) or (!is_max_face && cfl < 0).
        let is_outward = (is_max_face && cfl > 0.0) || (!is_max_face && cfl < 0.0);
        if is_outward {
            let frac = cfl.abs();
            let f = self.fill[c_adj];
            let vol = if f <= 0.0 {
                0.0
            } else if f >= 1.0 {
                frac
            } else if let Some(plane) = self.planes[c_adj] {
                let (lo, hi) = match (axis, is_max_face) {
                    (Axis::X, true) => ([1.0 - frac, 0.0, 0.0], [1.0, 1.0, 1.0]),
                    (Axis::X, false) => ([0.0, 0.0, 0.0], [frac, 1.0, 1.0]),
                    (Axis::Y, true) => ([0.0, 1.0 - frac, 0.0], [1.0, 1.0, 1.0]),
                    (Axis::Y, false) => ([0.0, 0.0, 0.0], [1.0, frac, 1.0]),
                    (Axis::Z, true) => ([0.0, 0.0, 1.0 - frac], [1.0, 1.0, 1.0]),
                    (Axis::Z, false) => ([0.0, 0.0, 0.0], [1.0, 1.0, frac]),
                };
                plic_subbox_volume(plane.normal, plane.alpha, lo, hi)
            } else {
                f * frac
            };
            if is_max_face { vol } else { -vol }
        } else {
            let f_ghost = match bc {
                FaceFlowBc::Wall => 0.0,
                FaceFlowBc::Inflow { surface_z_m, .. } => {
                    self.inflow_ghost_fill(surface_z_m, axis, is_max_face, k_coord)
                }
                FaceFlowBc::OutflowMatchedVelocity { .. } | FaceFlowBc::OutflowPressure { .. } => {
                    self.fill[c_adj]
                }
            };
            f_ghost * cfl
        }
    }

    #[inline]
    fn face_flux_volume(&self, c_l: usize, c_r: usize, axis: Axis, cfl: f64) -> f64 {
        if cfl == 0.0 {
            return 0.0;
        }
        if cfl > 0.0 {
            let f = self.fill[c_l];
            if f <= 0.0 {
                return 0.0;
            }
            if f >= 1.0 {
                return cfl;
            }
            let Some(plane) = self.planes[c_l] else {
                return f * cfl;
            };
            let (lo, hi) = match axis {
                Axis::X => ([1.0 - cfl, 0.0, 0.0], [1.0, 1.0, 1.0]),
                Axis::Y => ([0.0, 1.0 - cfl, 0.0], [1.0, 1.0, 1.0]),
                Axis::Z => ([0.0, 0.0, 1.0 - cfl], [1.0, 1.0, 1.0]),
            };
            plic_subbox_volume(plane.normal, plane.alpha, lo, hi)
        } else {
            let frac = -cfl;
            let f = self.fill[c_r];
            if f <= 0.0 {
                return 0.0;
            }
            if f >= 1.0 {
                return -frac;
            }
            let Some(plane) = self.planes[c_r] else {
                return -f * frac;
            };
            let (lo, hi) = match axis {
                Axis::X => ([0.0, 0.0, 0.0], [frac, 1.0, 1.0]),
                Axis::Y => ([0.0, 0.0, 0.0], [1.0, frac, 1.0]),
                Axis::Z => ([0.0, 0.0, 0.0], [1.0, 1.0, frac]),
            };
            -plic_subbox_volume(plane.normal, plane.alpha, lo, hi)
        }
    }

    /// Conservatively redistributes any minor post-sweep `[0, 1]` fill overshoots/undershoots
    /// across valid fluid neighbours so net domain mass change from redistribution is zero.
    fn redistribute_bounds_conservatively(&mut self) -> f64 {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let mut total_moved = 0.0_f64;

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        continue;
                    }
                    if self.fill[c] > 1.0 {
                        let mut excess = self.fill[c] - 1.0;
                        self.fill[c] = 1.0;
                        // Prefer immediate 6-neighbours with capacity (1 - f_nb).
                        let nbs = self.fluid_six_neighbours(i, j, k);
                        let cap_sum: f64 = nbs.iter().map(|&nb| (1.0 - self.fill[nb]).max(0.0)).sum();
                        if cap_sum > 0.0 {
                            let scale = (excess / cap_sum).min(1.0);
                            for nb in nbs {
                                let cap = (1.0 - self.fill[nb]).max(0.0);
                                let take = cap * scale;
                                self.fill[nb] += take;
                                excess -= take;
                                total_moved += take;
                            }
                        }
                        if excess > 1e-16 {
                            let moved = self.bfs_redistribute(i, j, k, excess, true);
                            total_moved += moved;
                            let leftover = excess - moved;
                            if leftover > 0.0 {
                                // Only reachable if entire domain is >100% full; preserve exact sum.
                                self.fill[c] += leftover;
                            }
                        }
                    } else if self.fill[c] < 0.0 {
                        let mut deficit = -self.fill[c];
                        self.fill[c] = 0.0;
                        let nbs = self.fluid_six_neighbours(i, j, k);
                        let avail_sum: f64 = nbs.iter().map(|&nb| self.fill[nb].max(0.0)).sum();
                        if avail_sum > 0.0 {
                            let scale = (deficit / avail_sum).min(1.0);
                            for nb in nbs {
                                let avail = self.fill[nb].max(0.0);
                                let give = avail * scale;
                                self.fill[nb] -= give;
                                deficit -= give;
                                total_moved += give;
                            }
                        }
                        if deficit > 1e-16 {
                            let moved = self.bfs_redistribute(i, j, k, deficit, false);
                            total_moved += moved;
                            let leftover = deficit - moved;
                            if leftover > 0.0 {
                                self.fill[c] -= leftover;
                            }
                        }
                    }
                }
            }
        }
        total_moved
    }

    fn bfs_redistribute(&mut self, si: usize, sj: usize, sk: usize, mut amount: f64, is_excess: bool) -> f64 {
        let mut visited = vec![false; self.dims.cell_count()];
        let mut queue = VecDeque::new();
        let start = self.dims.cell_idx(si, sj, sk);
        visited[start] = true;
        queue.push_back((si, sj, sk));
        let mut moved_total = 0.0_f64;

        while let Some((i, j, k)) = queue.pop_front() {
            if amount <= 1e-16 {
                break;
            }
            for (ni, nj, nk) in self.fluid_six_neighbour_coords(i, j, k) {
                let nb = self.dims.cell_idx(ni, nj, nk);
                if visited[nb] {
                    continue;
                }
                visited[nb] = true;
                let room = if is_excess { (1.0 - self.fill[nb]).max(0.0) } else { self.fill[nb].max(0.0) };
                if room > 0.0 {
                    let take = room.min(amount);
                    if is_excess {
                        self.fill[nb] += take;
                    } else {
                        self.fill[nb] -= take;
                    }
                    amount -= take;
                    moved_total += take;
                    if amount <= 1e-16 {
                        break;
                    }
                }
                queue.push_back((ni, nj, nk));
            }
        }
        moved_total
    }

    #[inline]
    fn fluid_six_neighbours(&self, i: usize, j: usize, k: usize) -> Vec<usize> {
        self.fluid_six_neighbour_coords(i, j, k)
            .into_iter()
            .map(|(ni, nj, nk)| self.dims.cell_idx(ni, nj, nk))
            .collect()
    }

    #[inline]
    fn fluid_six_neighbour_coords(&self, i: usize, j: usize, k: usize) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::with_capacity(6);
        let candidates = [
            (i > 0).then(|| (i - 1, j, k)),
            (i + 1 < self.dims.nx).then(|| (i + 1, j, k)),
            (j > 0).then(|| (i, j - 1, k)),
            (j + 1 < self.dims.ny).then(|| (i, j + 1, k)),
            (k > 0).then(|| (i, j, k - 1)),
            (k + 1 < self.dims.nz).then(|| (i, j, k + 1)),
        ];
        for (ni, nj, nk) in candidates.into_iter().flatten() {
            let idx = self.dims.cell_idx(ni, nj, nk);
            if self.mask.solid[idx] == 0 {
                out.push((ni, nj, nk));
            }
        }
        out
    }

    /// `PureLevelSetControl`: advects `phi_ls` directly by first-order upwind without VOF
    /// conservation, reinitialises Eikonal distance, and maps `phi_ls` back into `fill`.
    fn advect_pure_level_set_control(&mut self, dt: f64) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let h = self.dims.h;
        let inv_h = 1.0 / h;
        self.phi_tmp.copy_from_slice(&self.phi_ls);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        continue;
                    }
                    let uc = 0.5 * (self.face_vel_x(i, j, k) + self.face_vel_x(i + 1, j, k));
                    let vc = 0.5 * (self.face_vel_y(i, j, k) + self.face_vel_y(i, j + 1, k));
                    let wc = 0.5 * (self.face_vel_z(i, j, k) + self.face_vel_z(i, j, k + 1));

                    let phi_c = self.phi_ls[c];
                    let dpx = if uc >= 0.0 {
                        let xm = if i > 0 && self.mask.ax[self.dims.u_idx(i, j, k)] > 0.0 {
                            self.phi_ls[self.dims.cell_idx(i - 1, j, k)]
                        } else {
                            phi_c
                        };
                        (phi_c - xm) * inv_h
                    } else {
                        let xp = if i + 1 < nx && self.mask.ax[self.dims.u_idx(i + 1, j, k)] > 0.0 {
                            self.phi_ls[self.dims.cell_idx(i + 1, j, k)]
                        } else {
                            phi_c
                        };
                        (xp - phi_c) * inv_h
                    };
                    let dpy = if vc >= 0.0 {
                        let ym = if j > 0 && self.mask.ay[self.dims.v_idx(i, j, k)] > 0.0 {
                            self.phi_ls[self.dims.cell_idx(i, j - 1, k)]
                        } else {
                            phi_c
                        };
                        (phi_c - ym) * inv_h
                    } else {
                        let yp = if j + 1 < ny && self.mask.ay[self.dims.v_idx(i, j + 1, k)] > 0.0 {
                            self.phi_ls[self.dims.cell_idx(i, j + 1, k)]
                        } else {
                            phi_c
                        };
                        (yp - phi_c) * inv_h
                    };
                    let dpz = if wc >= 0.0 {
                        let zm = if k > 0 && self.mask.az[self.dims.w_idx(i, j, k)] > 0.0 {
                            self.phi_ls[self.dims.cell_idx(i, j, k - 1)]
                        } else {
                            phi_c
                        };
                        (phi_c - zm) * inv_h
                    } else {
                        let zp = if k + 1 < nz && self.mask.az[self.dims.w_idx(i, j, k + 1)] > 0.0 {
                            self.phi_ls[self.dims.cell_idx(i, j, k + 1)]
                        } else {
                            phi_c
                        };
                        (zp - phi_c) * inv_h
                    };

                    self.phi_tmp[c] = phi_c - dt * (uc * dpx + vc * dpy + wc * dpz);
                }
            }
        }
        std::mem::swap(&mut self.phi_ls, &mut self.phi_tmp);

        // Re-anchor interface cells from zero-crossings and re-sweep Eikonal.
        let n_cells = self.dims.cell_count();
        let sentinel = 1e6 * h;
        let mut frozen = vec![false; n_cells];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        self.phi_ls[c] = sentinel;
                        frozen[c] = true;
                        continue;
                    }
                    let pc = self.phi_ls[c];
                    let has_cross = (i > 0 && pc * self.phi_ls[self.dims.cell_idx(i - 1, j, k)] <= 0.0)
                        || (i + 1 < nx && pc * self.phi_ls[self.dims.cell_idx(i + 1, j, k)] <= 0.0)
                        || (j > 0 && pc * self.phi_ls[self.dims.cell_idx(i, j - 1, k)] <= 0.0)
                        || (j + 1 < ny && pc * self.phi_ls[self.dims.cell_idx(i, j + 1, k)] <= 0.0)
                        || (k > 0 && pc * self.phi_ls[self.dims.cell_idx(i, j, k - 1)] <= 0.0)
                        || (k + 1 < nz && pc * self.phi_ls[self.dims.cell_idx(i, j, k + 1)] <= 0.0);
                    if has_cross {
                        frozen[c] = true;
                    } else {
                        self.phi_ls[c] = if pc < 0.0 { -sentinel } else { sentinel };
                    }
                    // Map level set directly to fill (no VOF conservation).
                    self.fill[c] = if pc <= -0.5 * h {
                        1.0
                    } else if pc >= 0.5 * h {
                        0.0
                    } else {
                        (0.5 - pc / h).clamp(0.0, 1.0)
                    };
                }
            }
        }
        self.fast_sweep_eikonal(&frozen, h);
        for c in 0..n_cells {
            if self.mask.solid[c] == 0 {
                let p = self.phi_ls[c];
                self.fill[c] = (0.5 - p / h).clamp(0.0, 1.0);
            }
        }
        self.ledger.current_kg = self.liquid_mass_kg();
        self.ledger.remainder_kg =
            self.ledger.current_kg - self.ledger.initial_kg - self.ledger.divergence_account_kg;
    }

    /// Advances the coupled free-surface Navier–Stokes + CLSVOF system by one step `dt`.
    ///
    /// Order of operations:
    /// 1. Check directional Courant `< 0.5` and viscous stability.
    /// 2. Extrapolate active liquid velocity into a narrow air band (`2` layers), advect + diffuse
    ///    momentum on active faces (`L-L` and `L-A`), applying direct `-g * dt` ONLY in
    ///    `FullPressureControl` (production removes `-grad p_ref + rho_w * g = 0` analytically).
    /// 3. Solve the SPD ghost-fluid Poisson system for `p' / rho_w` on liquid cells (`phi_ls < 0`)
    ///    with sub-cell Dirichlet BC `p'_Gamma = rho_w * g * (z_Gamma - z_ref)` and project active
    ///    liquid faces.
    /// 4. Extrapolate projected divergence-free velocity into the narrow air band for smooth PLIC
    ///    fluxing.
    /// 5. Advect `fill` with Weymouth & Yue 3-sweep PLIC, update [`MassLedger`], and derive
    ///    `phi_ls`.
    ///
    /// # Errors
    /// Returns [`FluidError`] on CFL violation, diffusive instability, or PCG validation error.
    pub fn step(&mut self, dt: f64) -> Result<FreeSurfaceStepReport, FluidError> {
        self.apply_flow_bc_velocities();
        let courant = self.check_cfl(dt)?;
        self.check_diffusion_stability(dt)?;

        // 1. Extrapolate existing velocity into narrow air band for momentum advection stencils.
        self.extrapolate_velocity_into_air(2);
        self.apply_flow_bc_velocities();

        // 2. Momentum advection + viscosity (+ raw gravity only in FullPressureControl).
        self.advect_diffuse_momentum(dt);
        self.apply_flow_bc_velocities();

        // 3. Hydrostatic-subtracted ghost-fluid pressure projection on liquid cells.
        let pressure = self.project_ghost_fluid_pressure(dt)?;
        self.apply_flow_bc_velocities();

        // 4. Extrapolate projected velocity into narrow air band for smooth free-surface advection.
        self.extrapolate_velocity_into_air(2);
        self.apply_flow_bc_velocities();

        // Compute discrete divergence on liquid cells (before VOF advection changes fill).
        let max_div_liquid = self.compute_liquid_divergence();

        // 5. Advect authoritative VOF fill (and derive updated phi_ls).
        let _ = self.check_cfl(dt)?;
        match self.params.control {
            FreeSurfaceControl::PureLevelSetControl => {
                self.advect_pure_level_set_control(dt);
            }
            FreeSurfaceControl::ClipVofControl => {
                self.advect_wey_mouth_yue_internal(dt, true);
                self.recompute_level_set();
            }
            FreeSurfaceControl::None | FreeSurfaceControl::FullPressureControl => {
                self.advect_wey_mouth_yue_internal(dt, false);
                self.recompute_level_set();
            }
        }
        self.step_count += 1;

        let max_speed = self.max_speed();
        let (kinetic_energy_j, potential_energy_j) = self.kinetic_and_potential_energy();

        Ok(FreeSurfaceStepReport {
            step_index: self.step_count,
            courant,
            pressure,
            max_div_liquid,
            max_speed,
            kinetic_energy_j,
            potential_energy_j,
            ledger: self.ledger,
        })
    }

    #[inline]
    fn eval_flow_bc_vel(
        &self,
        bc: FaceFlowBc,
        c_adj: usize,
        is_max_face: bool,
        axis: Axis,
        k: usize,
        current_vel: f64,
    ) -> f64 {
        if self.mask.solid[c_adj] != 0 {
            return 0.0;
        }
        match bc {
            FaceFlowBc::Wall => 0.0,
            FaceFlowBc::Inflow { velocity_m_s, surface_z_m } => {
                let f_in = self.inflow_ghost_fill(surface_z_m, axis, is_max_face, k);
                if f_in > 0.0 { if is_max_face { -velocity_m_s } else { velocity_m_s } } else { 0.0 }
            }
            FaceFlowBc::OutflowMatchedVelocity { velocity_m_s } => {
                if self.fill[c_adj] > 0.0 {
                    if is_max_face { velocity_m_s } else { -velocity_m_s }
                } else {
                    0.0
                }
            }
            FaceFlowBc::OutflowPressure { .. } => current_vel,
        }
    }

    fn apply_flow_bc_velocities(&mut self) {
        let flow_bcs = self.params.flow_bcs;
        if flow_bcs.is_all_wall() {
            return;
        }
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);

        for k in 0..nz {
            for j in 0..ny {
                if flow_bcs.x_min != FaceFlowBc::Wall {
                    let idx = self.dims.u_idx(0, j, k);
                    let c = self.dims.cell_idx(0, j, k);
                    self.u[idx] = self.eval_flow_bc_vel(flow_bcs.x_min, c, false, Axis::X, k, self.u[idx]);
                }
                if flow_bcs.x_max != FaceFlowBc::Wall {
                    let idx = self.dims.u_idx(nx, j, k);
                    let c = self.dims.cell_idx(nx - 1, j, k);
                    self.u[idx] = self.eval_flow_bc_vel(flow_bcs.x_max, c, true, Axis::X, k, self.u[idx]);
                }
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                if flow_bcs.y_min != FaceFlowBc::Wall {
                    let idx = self.dims.v_idx(i, 0, k);
                    let c = self.dims.cell_idx(i, 0, k);
                    self.v[idx] = self.eval_flow_bc_vel(flow_bcs.y_min, c, false, Axis::Y, k, self.v[idx]);
                }
                if flow_bcs.y_max != FaceFlowBc::Wall {
                    let idx = self.dims.v_idx(i, ny, k);
                    let c = self.dims.cell_idx(i, ny - 1, k);
                    self.v[idx] = self.eval_flow_bc_vel(flow_bcs.y_max, c, true, Axis::Y, k, self.v[idx]);
                }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                if flow_bcs.z_min != FaceFlowBc::Wall {
                    let idx = self.dims.w_idx(i, j, 0);
                    let c = self.dims.cell_idx(i, j, 0);
                    self.w[idx] = self.eval_flow_bc_vel(flow_bcs.z_min, c, false, Axis::Z, 0, self.w[idx]);
                }
                if flow_bcs.z_max != FaceFlowBc::Wall {
                    let idx = self.dims.w_idx(i, j, nz);
                    let c = self.dims.cell_idx(i, j, nz - 1);
                    self.w[idx] =
                        self.eval_flow_bc_vel(flow_bcs.z_max, c, true, Axis::Z, nz - 1, self.w[idx]);
                }
            }
        }
    }

    fn check_diffusion_stability(&self, dt: f64) -> Result<(), FluidError> {
        if self.params.nu <= 0.0 {
            return Ok(());
        }
        let h = self.dims.h;
        let diff = dt * self.params.nu / (h * h);
        let active_axes =
            usize::from(self.dims.nx > 1) + usize::from(self.dims.ny > 1) + usize::from(self.dims.nz > 1);
        let limit = 0.5 / (active_axes.max(1) as f64);
        if diff >= limit {
            return Err(FluidError::DiffusionLimitExceeded { diffusion: diff, limit });
        }
        Ok(())
    }

    #[inline]
    fn is_liquid(&self, c: usize) -> bool {
        self.mask.solid[c] == 0 && self.phi_ls[c] < 0.0
    }

    #[inline]
    pub(crate) fn is_liquid_cell(&self, c: usize) -> bool {
        self.is_liquid(c)
    }

    pub(crate) fn check_diffusion_cfl(&self, dt: f64) -> Result<(), FluidError> {
        self.check_diffusion_stability(dt)
    }

    pub(crate) fn advect_diffuse_momentum_step(&mut self, dt: f64) {
        self.advect_diffuse_momentum(dt);
    }

    pub(crate) fn extrapolate_velocity_into_air_band(&mut self, layers: usize) {
        self.extrapolate_velocity_into_air(layers);
    }

    pub(crate) fn reconstruct_plic_planes_now(&mut self) {
        self.reconstruct_all_plic_planes();
    }

    #[inline]
    fn face_vel_x(&self, i: usize, j: usize, k: usize) -> f64 {
        let idx = self.dims.u_idx(i, j, k);
        if i == 0 {
            if self.params.flow_bcs.x_min != FaceFlowBc::Wall
                && self.mask.solid[self.dims.cell_idx(0, j, k)] == 0
            {
                self.u[idx]
            } else {
                0.0
            }
        } else if i == self.dims.nx {
            if self.params.flow_bcs.x_max != FaceFlowBc::Wall
                && self.mask.solid[self.dims.cell_idx(self.dims.nx - 1, j, k)] == 0
            {
                self.u[idx]
            } else {
                0.0
            }
        } else if self.mask.ax[idx] <= 0.0 {
            0.0
        } else {
            self.u[idx]
        }
    }

    #[inline]
    fn face_vel_y(&self, i: usize, j: usize, k: usize) -> f64 {
        let idx = self.dims.v_idx(i, j, k);
        if j == 0 {
            if self.params.flow_bcs.y_min != FaceFlowBc::Wall
                && self.mask.solid[self.dims.cell_idx(i, 0, k)] == 0
            {
                self.v[idx]
            } else {
                0.0
            }
        } else if j == self.dims.ny {
            if self.params.flow_bcs.y_max != FaceFlowBc::Wall
                && self.mask.solid[self.dims.cell_idx(i, self.dims.ny - 1, k)] == 0
            {
                self.v[idx]
            } else {
                0.0
            }
        } else if self.mask.ay[idx] <= 0.0 {
            0.0
        } else {
            self.v[idx]
        }
    }

    #[inline]
    fn face_vel_z(&self, i: usize, j: usize, k: usize) -> f64 {
        let idx = self.dims.w_idx(i, j, k);
        if k == 0 {
            if self.params.flow_bcs.z_min != FaceFlowBc::Wall
                && self.mask.solid[self.dims.cell_idx(i, j, 0)] == 0
            {
                self.w[idx]
            } else {
                0.0
            }
        } else if k == self.dims.nz {
            if self.params.flow_bcs.z_max != FaceFlowBc::Wall
                && self.mask.solid[self.dims.cell_idx(i, j, self.dims.nz - 1)] == 0
            {
                self.w[idx]
            } else {
                0.0
            }
        } else if self.mask.az[idx] <= 0.0 {
            0.0
        } else {
            self.w[idx]
        }
    }

    #[inline]
    fn cell_divergence(&self, i: usize, j: usize, k: usize) -> f64 {
        let inv_h = 1.0 / self.dims.h;
        let du = self.face_vel_x(i + 1, j, k) - self.face_vel_x(i, j, k);
        let dv = self.face_vel_y(i, j + 1, k) - self.face_vel_y(i, j, k);
        let dw = self.face_vel_z(i, j, k + 1) - self.face_vel_z(i, j, k);
        (du + dv + dw) * inv_h
    }

    fn compute_liquid_divergence(&mut self) -> f64 {
        let mut max_div = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.is_liquid(c) {
                        let d = self.cell_divergence(i, j, k);
                        self.div[c] = d;
                        max_div = nan_max(max_div, d.abs());
                    } else {
                        self.div[c] = 0.0;
                    }
                }
            }
        }
        max_div
    }

    /// Maximum discrete divergence `max |div u|` over liquid cells (`phi_ls < 0`), `1/s`.
    #[must_use]
    pub fn max_liquid_divergence(&self) -> f64 {
        let mut max_div = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.is_liquid(c) {
                        max_div = nan_max(max_div, self.cell_divergence(i, j, k).abs());
                    }
                }
            }
        }
        max_div
    }

    /// Maximum velocity magnitude across all active fluid faces, `m/s`.
    #[must_use]
    pub fn max_speed(&self) -> f64 {
        let mut m = 0.0_f64;
        for (&v, &a) in self.u.iter().zip(self.mask.ax.iter()) {
            if a > 0.0 {
                m = nan_max(m, v.abs());
            }
        }
        for (&v, &a) in self.v.iter().zip(self.mask.ay.iter()) {
            if a > 0.0 {
                m = nan_max(m, v.abs());
            }
        }
        for (&v, &a) in self.w.iter().zip(self.mask.az.iter()) {
            if a > 0.0 {
                m = nan_max(m, v.abs());
            }
        }
        let flow_bcs = self.params.flow_bcs;
        if !flow_bcs.is_all_wall() {
            let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
            for k in 0..nz {
                for j in 0..ny {
                    if flow_bcs.x_min != FaceFlowBc::Wall && self.mask.solid[self.dims.cell_idx(0, j, k)] == 0
                    {
                        m = nan_max(m, self.u[self.dims.u_idx(0, j, k)].abs());
                    }
                    if flow_bcs.x_max != FaceFlowBc::Wall
                        && self.mask.solid[self.dims.cell_idx(nx - 1, j, k)] == 0
                    {
                        m = nan_max(m, self.u[self.dims.u_idx(nx, j, k)].abs());
                    }
                }
            }
            for k in 0..nz {
                for i in 0..nx {
                    if flow_bcs.y_min != FaceFlowBc::Wall && self.mask.solid[self.dims.cell_idx(i, 0, k)] == 0
                    {
                        m = nan_max(m, self.v[self.dims.v_idx(i, 0, k)].abs());
                    }
                    if flow_bcs.y_max != FaceFlowBc::Wall
                        && self.mask.solid[self.dims.cell_idx(i, ny - 1, k)] == 0
                    {
                        m = nan_max(m, self.v[self.dims.v_idx(i, ny, k)].abs());
                    }
                }
            }
            for j in 0..ny {
                for i in 0..nx {
                    if flow_bcs.z_min != FaceFlowBc::Wall && self.mask.solid[self.dims.cell_idx(i, j, 0)] == 0
                    {
                        m = nan_max(m, self.w[self.dims.w_idx(i, j, 0)].abs());
                    }
                    if flow_bcs.z_max != FaceFlowBc::Wall
                        && self.mask.solid[self.dims.cell_idx(i, j, nz - 1)] == 0
                    {
                        m = nan_max(m, self.w[self.dims.w_idx(i, j, nz)].abs());
                    }
                }
            }
        }
        m
    }

    /// Maximum velocity magnitude across active liquid faces (`L-L` and `L-A`), `m/s`.
    #[must_use]
    pub fn max_liquid_speed(&self) -> f64 {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let mut m = 0.0_f64;
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let idx = self.dims.u_idx(i, j, k);
                    if self.mask.ax[idx] > 0.0
                        && (self.is_liquid(self.dims.cell_idx(i - 1, j, k))
                            || self.is_liquid(self.dims.cell_idx(i, j, k)))
                    {
                        m = nan_max(m, self.u[idx].abs());
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let idx = self.dims.v_idx(i, j, k);
                    if self.mask.ay[idx] > 0.0
                        && (self.is_liquid(self.dims.cell_idx(i, j - 1, k))
                            || self.is_liquid(self.dims.cell_idx(i, j, k)))
                    {
                        m = nan_max(m, self.v[idx].abs());
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.dims.w_idx(i, j, k);
                    if self.mask.az[idx] > 0.0
                        && (self.is_liquid(self.dims.cell_idx(i, j, k - 1))
                            || self.is_liquid(self.dims.cell_idx(i, j, k)))
                    {
                        m = nan_max(m, self.w[idx].abs());
                    }
                }
            }
        }
        m
    }

    /// Computes `(kinetic_energy_j, potential_energy_j)` over all liquid mass cells.
    #[must_use]
    pub fn kinetic_and_potential_energy(&self) -> (f64, f64) {
        let h = self.dims.h;
        let cell_mass_full = self.params.rho_water * h * h * h;
        let g_vec = self.params.effective_gravity_vec();
        let mut ke = 0.0_f64;
        let mut pe = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 || self.fill[c] <= 0.0 {
                        continue;
                    }
                    let m = self.fill[c] * cell_mass_full;
                    let rel = self.dims.cell_centre(i, j, k) - self.dims.origin;
                    pe += m * (-g_vec.dot(rel));
                    let uc = 0.5 * (self.face_vel_x(i, j, k) + self.face_vel_x(i + 1, j, k));
                    let vc = 0.5 * (self.face_vel_y(i, j, k) + self.face_vel_y(i, j + 1, k));
                    let wc = 0.5 * (self.face_vel_z(i, j, k) + self.face_vel_z(i, j, k + 1));
                    ke += 0.5 * m * (uc * uc + vc * vc + wc * wc);
                }
            }
        }
        (ke, pe)
    }

    fn advect_diffuse_momentum(&mut self, dt: f64) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let h = self.dims.h;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let nu = self.params.nu;
        let no_slip = self.params.no_slip;
        let wall_slip = self.params.wall_slip;
        let flow_bcs = self.params.flow_bcs;
        let has_open_bcs = !flow_bcs.is_all_wall();
        let tvd_momentum = self.params.tvd_momentum;
        let full_pressure_ctrl = self.params.control == FreeSurfaceControl::FullPressureControl;
        let g_vec = self.params.effective_gravity_vec();
        let band_limit = 2.5 * h;

        // X-faces.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let idx = self.dims.u_idx(i, j, k);
                    if i == 0 || i == nx {
                        if !has_open_bcs {
                            self.u_tmp[idx] = 0.0;
                            continue;
                        }
                        let (bc, c_adj) = if i == 0 {
                            (flow_bcs.x_min, self.dims.cell_idx(0, j, k))
                        } else {
                            (flow_bcs.x_max, self.dims.cell_idx(nx - 1, j, k))
                        };
                        if self.mask.solid[c_adj] != 0 {
                            self.u_tmp[idx] = 0.0;
                            continue;
                        }
                        match bc {
                            FaceFlowBc::Wall => {
                                self.u_tmp[idx] = 0.0;
                            }
                            FaceFlowBc::Inflow { .. } | FaceFlowBc::OutflowMatchedVelocity { .. } => {
                                self.u_tmp[idx] = self.u[idx];
                            }
                            FaceFlowBc::OutflowPressure { .. } => {
                                let uc = self.u[idx];
                                let u_xm = if i == 0 { uc } else { self.u[self.dims.u_idx(i - 1, j, k)] };
                                let u_xp = if i == nx { uc } else { self.u[self.dims.u_idx(i + 1, j, k)] };
                                let dux = if uc >= 0.0 { uc - u_xm } else { u_xp - uc };
                                let adv = uc * dux * inv_h;
                                self.u_tmp[idx] = uc - dt * adv;
                            }
                        }
                        continue;
                    }
                    if self.mask.ax[idx] <= 0.0 {
                        self.u_tmp[idx] = 0.0;
                        continue;
                    }
                    let c_l = self.dims.cell_idx(i - 1, j, k);
                    let c_r = self.dims.cell_idx(i, j, k);
                    if self.phi_ls[c_l] >= band_limit && self.phi_ls[c_r] >= band_limit {
                        self.u_tmp[idx] = 0.0;
                        continue;
                    }
                    let uc = self.u[idx];
                    let wall = if no_slip { -uc } else { uc };
                    let wall_ym = if flow_bcs.y_min == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::YMin, no_slip)
                    {
                        -uc
                    } else {
                        uc
                    };
                    let wall_yp = if flow_bcs.y_max == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::YMax, no_slip)
                    {
                        -uc
                    } else {
                        uc
                    };
                    let wall_zm = if flow_bcs.z_min == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::ZMin, no_slip)
                    {
                        -uc
                    } else {
                        uc
                    };
                    let wall_zp = if flow_bcs.z_max == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::ZMax, no_slip)
                    {
                        -uc
                    } else {
                        uc
                    };

                    let u_xm = self.u[self.dims.u_idx(i - 1, j, k)];
                    let u_xp = self.u[self.dims.u_idx(i + 1, j, k)];
                    let u_ym = if j == 0 {
                        wall_ym
                    } else if self.mask.ax[self.dims.u_idx(i, j - 1, k)] > 0.0 {
                        self.u[self.dims.u_idx(i, j - 1, k)]
                    } else {
                        wall
                    };
                    let u_yp = if j + 1 >= ny {
                        wall_yp
                    } else if self.mask.ax[self.dims.u_idx(i, j + 1, k)] > 0.0 {
                        self.u[self.dims.u_idx(i, j + 1, k)]
                    } else {
                        wall
                    };
                    let u_zm = if k == 0 {
                        wall_zm
                    } else if self.mask.ax[self.dims.u_idx(i, j, k - 1)] > 0.0 {
                        self.u[self.dims.u_idx(i, j, k - 1)]
                    } else {
                        wall
                    };
                    let u_zp = if k + 1 >= nz {
                        wall_zp
                    } else if self.mask.ax[self.dims.u_idx(i, j, k + 1)] > 0.0 {
                        self.u[self.dims.u_idx(i, j, k + 1)]
                    } else {
                        wall
                    };

                    let v_avg = 0.25
                        * (self.v[self.dims.v_idx(i - 1, j, k)]
                            + self.v[self.dims.v_idx(i, j, k)]
                            + self.v[self.dims.v_idx(i - 1, j + 1, k)]
                            + self.v[self.dims.v_idx(i, j + 1, k)]);
                    let w_avg = 0.25
                        * (self.w[self.dims.w_idx(i - 1, j, k)]
                            + self.w[self.dims.w_idx(i, j, k)]
                            + self.w[self.dims.w_idx(i - 1, j, k + 1)]
                            + self.w[self.dims.w_idx(i, j, k + 1)]);

                    let dux = if !tvd_momentum {
                        if uc >= 0.0 { uc - u_xm } else { u_xp - uc }
                    } else if uc >= 0.0 {
                        let s_c = van_leer_slope(uc - u_xm, u_xp - uc);
                        let s_m = if i >= 2
                            && self.mask.ax[self.dims.u_idx(i - 1, j, k)] > 0.0
                            && self.mask.ax[self.dims.u_idx(i - 2, j, k)] > 0.0
                        {
                            let u_xmm = self.u[self.dims.u_idx(i - 2, j, k)];
                            van_leer_slope(u_xm - u_xmm, uc - u_xm)
                        } else {
                            0.0
                        };
                        (uc - u_xm) + 0.5 * (s_c - s_m)
                    } else {
                        let s_c = van_leer_slope(uc - u_xm, u_xp - uc);
                        let s_p = if i + 2 <= nx
                            && self.mask.ax[self.dims.u_idx(i + 1, j, k)] > 0.0
                            && self.mask.ax[self.dims.u_idx(i + 2, j, k)] > 0.0
                        {
                            let u_xpp = self.u[self.dims.u_idx(i + 2, j, k)];
                            van_leer_slope(u_xp - uc, u_xpp - u_xp)
                        } else {
                            0.0
                        };
                        (u_xp - uc) - 0.5 * (s_p - s_c)
                    };
                    let duy = if v_avg >= 0.0 { uc - u_ym } else { u_yp - uc };
                    let duz = if !tvd_momentum {
                        if w_avg >= 0.0 { uc - u_zm } else { u_zp - uc }
                    } else if w_avg >= 0.0 {
                        let s_c = van_leer_slope(uc - u_zm, u_zp - uc);
                        let s_m = if k >= 2
                            && self.mask.ax[self.dims.u_idx(i, j, k - 1)] > 0.0
                            && self.mask.ax[self.dims.u_idx(i, j, k - 2)] > 0.0
                        {
                            let u_zmm = self.u[self.dims.u_idx(i, j, k - 2)];
                            van_leer_slope(u_zm - u_zmm, uc - u_zm)
                        } else {
                            0.0
                        };
                        (uc - u_zm) + 0.5 * (s_c - s_m)
                    } else {
                        let s_c = van_leer_slope(uc - u_zm, u_zp - uc);
                        let s_p = if k + 2 < nz
                            && self.mask.ax[self.dims.u_idx(i, j, k + 1)] > 0.0
                            && self.mask.ax[self.dims.u_idx(i, j, k + 2)] > 0.0
                        {
                            let u_zpp = self.u[self.dims.u_idx(i, j, k + 2)];
                            van_leer_slope(u_zp - uc, u_zpp - u_zp)
                        } else {
                            0.0
                        };
                        (u_zp - uc) - 0.5 * (s_p - s_c)
                    };
                    let adv = (uc * dux + v_avg * duy + w_avg * duz) * inv_h;
                    let lap = (u_xm + u_xp + u_ym + u_yp + u_zm + u_zp - 6.0 * uc) * inv_h2;
                    let body_x = if full_pressure_ctrl && (self.is_liquid(c_l) || self.is_liquid(c_r)) {
                        g_vec.x
                    } else {
                        0.0
                    };
                    self.u_tmp[idx] = uc + dt * (nu * lap - adv + body_x);
                }
            }
        }

        // Y-faces.
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let idx = self.dims.v_idx(i, j, k);
                    if j == 0 || j == ny {
                        if !has_open_bcs {
                            self.v_tmp[idx] = 0.0;
                            continue;
                        }
                        let (bc, c_adj) = if j == 0 {
                            (flow_bcs.y_min, self.dims.cell_idx(i, 0, k))
                        } else {
                            (flow_bcs.y_max, self.dims.cell_idx(i, ny - 1, k))
                        };
                        if self.mask.solid[c_adj] != 0 {
                            self.v_tmp[idx] = 0.0;
                            continue;
                        }
                        match bc {
                            FaceFlowBc::Wall => {
                                self.v_tmp[idx] = 0.0;
                            }
                            FaceFlowBc::Inflow { .. } | FaceFlowBc::OutflowMatchedVelocity { .. } => {
                                self.v_tmp[idx] = self.v[idx];
                            }
                            FaceFlowBc::OutflowPressure { .. } => {
                                let vc = self.v[idx];
                                let v_ym = if j == 0 { vc } else { self.v[self.dims.v_idx(i, j - 1, k)] };
                                let v_yp = if j == ny { vc } else { self.v[self.dims.v_idx(i, j + 1, k)] };
                                let dvy = if vc >= 0.0 { vc - v_ym } else { v_yp - vc };
                                let adv = vc * dvy * inv_h;
                                self.v_tmp[idx] = vc - dt * adv;
                            }
                        }
                        continue;
                    }
                    if self.mask.ay[idx] <= 0.0 {
                        self.v_tmp[idx] = 0.0;
                        continue;
                    }
                    let c_l = self.dims.cell_idx(i, j - 1, k);
                    let c_r = self.dims.cell_idx(i, j, k);
                    if self.phi_ls[c_l] >= band_limit && self.phi_ls[c_r] >= band_limit {
                        self.v_tmp[idx] = 0.0;
                        continue;
                    }
                    let vc = self.v[idx];
                    let wall = if no_slip { -vc } else { vc };
                    let wall_xm = if flow_bcs.x_min == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::XMin, no_slip)
                    {
                        -vc
                    } else {
                        vc
                    };
                    let wall_xp = if flow_bcs.x_max == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::XMax, no_slip)
                    {
                        -vc
                    } else {
                        vc
                    };
                    let wall_zm = if flow_bcs.z_min == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::ZMin, no_slip)
                    {
                        -vc
                    } else {
                        vc
                    };
                    let wall_zp = if flow_bcs.z_max == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::ZMax, no_slip)
                    {
                        -vc
                    } else {
                        vc
                    };

                    let v_xm = if i == 0 {
                        wall_xm
                    } else if self.mask.ay[self.dims.v_idx(i - 1, j, k)] > 0.0 {
                        self.v[self.dims.v_idx(i - 1, j, k)]
                    } else {
                        wall
                    };
                    let v_xp = if i + 1 >= nx {
                        wall_xp
                    } else if self.mask.ay[self.dims.v_idx(i + 1, j, k)] > 0.0 {
                        self.v[self.dims.v_idx(i + 1, j, k)]
                    } else {
                        wall
                    };
                    let v_ym = self.v[self.dims.v_idx(i, j - 1, k)];
                    let v_yp = self.v[self.dims.v_idx(i, j + 1, k)];
                    let v_zm = if k == 0 {
                        wall_zm
                    } else if self.mask.ay[self.dims.v_idx(i, j, k - 1)] > 0.0 {
                        self.v[self.dims.v_idx(i, j, k - 1)]
                    } else {
                        wall
                    };
                    let v_zp = if k + 1 >= nz {
                        wall_zp
                    } else if self.mask.ay[self.dims.v_idx(i, j, k + 1)] > 0.0 {
                        self.v[self.dims.v_idx(i, j, k + 1)]
                    } else {
                        wall
                    };

                    let u_avg = 0.25
                        * (self.u[self.dims.u_idx(i, j - 1, k)]
                            + self.u[self.dims.u_idx(i + 1, j - 1, k)]
                            + self.u[self.dims.u_idx(i, j, k)]
                            + self.u[self.dims.u_idx(i + 1, j, k)]);
                    let w_avg = 0.25
                        * (self.w[self.dims.w_idx(i, j - 1, k)]
                            + self.w[self.dims.w_idx(i, j, k)]
                            + self.w[self.dims.w_idx(i, j - 1, k + 1)]
                            + self.w[self.dims.w_idx(i, j, k + 1)]);

                    let dvx = if u_avg >= 0.0 { vc - v_xm } else { v_xp - vc };
                    let dvy = if vc >= 0.0 { vc - v_ym } else { v_yp - vc };
                    let dvz = if w_avg >= 0.0 { vc - v_zm } else { v_zp - vc };
                    let adv = (u_avg * dvx + vc * dvy + w_avg * dvz) * inv_h;
                    let lap = (v_xm + v_xp + v_ym + v_yp + v_zm + v_zp - 6.0 * vc) * inv_h2;
                    let body_y = if full_pressure_ctrl && (self.is_liquid(c_l) || self.is_liquid(c_r)) {
                        g_vec.y
                    } else {
                        0.0
                    };
                    self.v_tmp[idx] = vc + dt * (nu * lap - adv + body_y);
                }
            }
        }

        // Z-faces.
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.dims.w_idx(i, j, k);
                    if k == 0 || k == nz {
                        if !has_open_bcs {
                            self.w_tmp[idx] = 0.0;
                            continue;
                        }
                        let (bc, c_adj) = if k == 0 {
                            (flow_bcs.z_min, self.dims.cell_idx(i, j, 0))
                        } else {
                            (flow_bcs.z_max, self.dims.cell_idx(i, j, nz - 1))
                        };
                        if self.mask.solid[c_adj] != 0 {
                            self.w_tmp[idx] = 0.0;
                            continue;
                        }
                        match bc {
                            FaceFlowBc::Wall => {
                                self.w_tmp[idx] = 0.0;
                            }
                            FaceFlowBc::Inflow { .. } | FaceFlowBc::OutflowMatchedVelocity { .. } => {
                                self.w_tmp[idx] = self.w[idx];
                            }
                            FaceFlowBc::OutflowPressure { .. } => {
                                let wc = self.w[idx];
                                let w_zm = if k == 0 { wc } else { self.w[self.dims.w_idx(i, j, k - 1)] };
                                let w_zp = if k == nz { wc } else { self.w[self.dims.w_idx(i, j, k + 1)] };
                                let dwz = if wc >= 0.0 { wc - w_zm } else { w_zp - wc };
                                let adv = wc * dwz * inv_h;
                                self.w_tmp[idx] = wc - dt * adv;
                            }
                        }
                        continue;
                    }
                    if self.mask.az[idx] <= 0.0 {
                        self.w_tmp[idx] = 0.0;
                        continue;
                    }
                    let c_l = self.dims.cell_idx(i, j, k - 1);
                    let c_r = self.dims.cell_idx(i, j, k);
                    if self.phi_ls[c_l] >= band_limit && self.phi_ls[c_r] >= band_limit {
                        self.w_tmp[idx] = 0.0;
                        continue;
                    }
                    let wc = self.w[idx];
                    let wall = if no_slip { -wc } else { wc };
                    let wall_xm = if flow_bcs.x_min == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::XMin, no_slip)
                    {
                        -wc
                    } else {
                        wc
                    };
                    let wall_xp = if flow_bcs.x_max == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::XMax, no_slip)
                    {
                        -wc
                    } else {
                        wc
                    };
                    let wall_ym = if flow_bcs.y_min == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::YMin, no_slip)
                    {
                        -wc
                    } else {
                        wc
                    };
                    let wall_yp = if flow_bcs.y_max == FaceFlowBc::Wall
                        && wall_slip.is_no_slip(WallFace::YMax, no_slip)
                    {
                        -wc
                    } else {
                        wc
                    };

                    let w_xm = if i == 0 {
                        wall_xm
                    } else if self.mask.az[self.dims.w_idx(i - 1, j, k)] > 0.0 {
                        self.w[self.dims.w_idx(i - 1, j, k)]
                    } else {
                        wall
                    };
                    let w_xp = if i + 1 >= nx {
                        wall_xp
                    } else if self.mask.az[self.dims.w_idx(i + 1, j, k)] > 0.0 {
                        self.w[self.dims.w_idx(i + 1, j, k)]
                    } else {
                        wall
                    };
                    let w_ym = if j == 0 {
                        wall_ym
                    } else if self.mask.az[self.dims.w_idx(i, j - 1, k)] > 0.0 {
                        self.w[self.dims.w_idx(i, j - 1, k)]
                    } else {
                        wall
                    };
                    let w_yp = if j + 1 >= ny {
                        wall_yp
                    } else if self.mask.az[self.dims.w_idx(i, j + 1, k)] > 0.0 {
                        self.w[self.dims.w_idx(i, j + 1, k)]
                    } else {
                        wall
                    };
                    let w_zm = self.w[self.dims.w_idx(i, j, k - 1)];
                    let w_zp = self.w[self.dims.w_idx(i, j, k + 1)];

                    let u_avg = 0.25
                        * (self.u[self.dims.u_idx(i, j, k - 1)]
                            + self.u[self.dims.u_idx(i + 1, j, k - 1)]
                            + self.u[self.dims.u_idx(i, j, k)]
                            + self.u[self.dims.u_idx(i + 1, j, k)]);
                    let v_avg = 0.25
                        * (self.v[self.dims.v_idx(i, j, k - 1)]
                            + self.v[self.dims.v_idx(i, j + 1, k - 1)]
                            + self.v[self.dims.v_idx(i, j, k)]
                            + self.v[self.dims.v_idx(i, j + 1, k)]);

                    let dwx = if !tvd_momentum {
                        if u_avg >= 0.0 { wc - w_xm } else { w_xp - wc }
                    } else if u_avg >= 0.0 {
                        let s_c = van_leer_slope(wc - w_xm, w_xp - wc);
                        let s_m = if i >= 2
                            && self.mask.az[self.dims.w_idx(i - 1, j, k)] > 0.0
                            && self.mask.az[self.dims.w_idx(i - 2, j, k)] > 0.0
                        {
                            let w_xmm = self.w[self.dims.w_idx(i - 2, j, k)];
                            van_leer_slope(w_xm - w_xmm, wc - w_xm)
                        } else {
                            0.0
                        };
                        (wc - w_xm) + 0.5 * (s_c - s_m)
                    } else {
                        let s_c = van_leer_slope(wc - w_xm, w_xp - wc);
                        let s_p = if i + 2 < nx
                            && self.mask.az[self.dims.w_idx(i + 1, j, k)] > 0.0
                            && self.mask.az[self.dims.w_idx(i + 2, j, k)] > 0.0
                        {
                            let w_xpp = self.w[self.dims.w_idx(i + 2, j, k)];
                            van_leer_slope(w_xp - wc, w_xpp - w_xp)
                        } else {
                            0.0
                        };
                        (w_xp - wc) - 0.5 * (s_p - s_c)
                    };
                    let dwy = if v_avg >= 0.0 { wc - w_ym } else { w_yp - wc };
                    let dwz = if !tvd_momentum {
                        if wc >= 0.0 { wc - w_zm } else { w_zp - wc }
                    } else if wc >= 0.0 {
                        let s_c = van_leer_slope(wc - w_zm, w_zp - wc);
                        let s_m = if k >= 2
                            && self.mask.az[self.dims.w_idx(i, j, k - 1)] > 0.0
                            && self.mask.az[self.dims.w_idx(i, j, k - 2)] > 0.0
                        {
                            let w_zmm = self.w[self.dims.w_idx(i, j, k - 2)];
                            van_leer_slope(w_zm - w_zmm, wc - w_zm)
                        } else {
                            0.0
                        };
                        (wc - w_zm) + 0.5 * (s_c - s_m)
                    } else {
                        let s_c = van_leer_slope(wc - w_zm, w_zp - wc);
                        let s_p = if k + 2 <= nz
                            && self.mask.az[self.dims.w_idx(i, j, k + 1)] > 0.0
                            && self.mask.az[self.dims.w_idx(i, j, k + 2)] > 0.0
                        {
                            let w_zpp = self.w[self.dims.w_idx(i, j, k + 2)];
                            van_leer_slope(w_zp - wc, w_zpp - w_zp)
                        } else {
                            0.0
                        };
                        (w_zp - wc) - 0.5 * (s_p - s_c)
                    };
                    let adv = (u_avg * dwx + v_avg * dwy + wc * dwz) * inv_h;
                    let lap = (w_xm + w_xp + w_ym + w_yp + w_zm + w_zp - 6.0 * wc) * inv_h2;
                    let body_z = if full_pressure_ctrl && (self.is_liquid(c_l) || self.is_liquid(c_r)) {
                        g_vec.z
                    } else {
                        0.0
                    };
                    self.w_tmp[idx] = wc + dt * (nu * lap - adv + body_z);
                }
            }
        }

        std::mem::swap(&mut self.u, &mut self.u_tmp);
        std::mem::swap(&mut self.v, &mut self.v_tmp);
        std::mem::swap(&mut self.w, &mut self.w_tmp);
    }

    /// Hydrostatic-subtracted Gibou et al. (2002) ghost-fluid pressure projection on liquid cells
    /// (`phi_ls < 0`) solved by Jacobi-PCG on the symmetric positive-definite scaled matrix.
    fn project_ghost_fluid_pressure(&mut self, dt: f64) -> Result<PressureStats, FluidError> {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let n_cells = self.dims.cell_count();
        let h = self.dims.h;
        let g_vec = self.params.effective_gravity_vec();
        let ref_point = self.params.effective_ref_point();
        let theta_min = self.params.theta_min;
        let flow_bcs = self.params.flow_bcs;
        let has_open_bcs = !flow_bcs.is_all_wall();
        let full_pressure_ctrl = self.params.control == FreeSurfaceControl::FullPressureControl;
        let h2_over_dt = (h * h) / dt;

        // Classify active liquid cells (phi_ls < 0) and compute RHS + symmetric diagonal.
        let mut active = vec![false; n_cells];
        let mut diag = vec![0.0_f64; n_cells];
        let mut rhs = vec![0.0_f64; n_cells];
        let mut has_dirichlet = vec![false; n_cells];
        let mut active_count = 0usize;

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if !self.is_liquid(c) {
                        self.p_prime[c] = 0.0;
                        continue;
                    }
                    active[c] = true;
                    active_count += 1;

                    let phi_c = self.phi_ls[c];
                    let x_c = self.dims.cell_centre(i, j, k);
                    let mut d_sum = 0.0_f64;
                    let mut dirichlet_rhs = 0.0_f64;

                    let check_nb = |cond: bool,
                                    open: f64,
                                    nb_idx: usize,
                                    x_nb: Vec3,
                                    d_sum: &mut f64,
                                    dirichlet_rhs: &mut f64,
                                    has_dir: &mut bool| {
                        if !cond || open <= 0.0 || self.mask.solid[nb_idx] != 0 {
                            return;
                        }
                        let phi_nb = self.phi_ls[nb_idx];
                        if phi_nb < 0.0 {
                            *d_sum += 1.0;
                        } else {
                            let theta = if full_pressure_ctrl {
                                1.0
                            } else {
                                let abs_l = phi_c.abs();
                                let abs_a = phi_nb.abs();
                                (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
                            };
                            let w = 1.0 / theta;
                            *d_sum += w;
                            *has_dir = true;
                            if !full_pressure_ctrl {
                                let x_gamma = x_c + (x_nb - x_c) * theta;
                                let p_gamma_kin = -g_vec.dot(x_gamma - ref_point);
                                *dirichlet_rhs += w * p_gamma_kin;
                            }
                        }
                    };

                    if i > 0 {
                        let nb = self.dims.cell_idx(i - 1, j, k);
                        check_nb(
                            true,
                            self.mask.ax[self.dims.u_idx(i, j, k)],
                            nb,
                            Vec3::new(x_c.x - h, x_c.y, x_c.z),
                            &mut d_sum,
                            &mut dirichlet_rhs,
                            &mut has_dirichlet[c],
                        );
                    }
                    if i + 1 < nx {
                        let nb = self.dims.cell_idx(i + 1, j, k);
                        check_nb(
                            true,
                            self.mask.ax[self.dims.u_idx(i + 1, j, k)],
                            nb,
                            Vec3::new(x_c.x + h, x_c.y, x_c.z),
                            &mut d_sum,
                            &mut dirichlet_rhs,
                            &mut has_dirichlet[c],
                        );
                    }
                    if j > 0 {
                        let nb = self.dims.cell_idx(i, j - 1, k);
                        check_nb(
                            true,
                            self.mask.ay[self.dims.v_idx(i, j, k)],
                            nb,
                            Vec3::new(x_c.x, x_c.y - h, x_c.z),
                            &mut d_sum,
                            &mut dirichlet_rhs,
                            &mut has_dirichlet[c],
                        );
                    }
                    if j + 1 < ny {
                        let nb = self.dims.cell_idx(i, j + 1, k);
                        check_nb(
                            true,
                            self.mask.ay[self.dims.v_idx(i, j + 1, k)],
                            nb,
                            Vec3::new(x_c.x, x_c.y + h, x_c.z),
                            &mut d_sum,
                            &mut dirichlet_rhs,
                            &mut has_dirichlet[c],
                        );
                    }
                    if k > 0 {
                        let nb = self.dims.cell_idx(i, j, k - 1);
                        check_nb(
                            true,
                            self.mask.az[self.dims.w_idx(i, j, k)],
                            nb,
                            Vec3::new(x_c.x, x_c.y, x_c.z - h),
                            &mut d_sum,
                            &mut dirichlet_rhs,
                            &mut has_dirichlet[c],
                        );
                    }
                    if k + 1 < nz {
                        let nb = self.dims.cell_idx(i, j, k + 1);
                        check_nb(
                            true,
                            self.mask.az[self.dims.w_idx(i, j, k + 1)],
                            nb,
                            Vec3::new(x_c.x, x_c.y, x_c.z + h),
                            &mut d_sum,
                            &mut dirichlet_rhs,
                            &mut has_dirichlet[c],
                        );
                    }

                    if has_open_bcs {
                        let mut apply_open_pressure_bc = |bc: FaceFlowBc| {
                            if let FaceFlowBc::OutflowPressure { p_kin_prime } = bc {
                                // Boundary face is at distance 0.5 * h (theta = 0.5 => weight 2.0).
                                d_sum += 2.0;
                                dirichlet_rhs += 2.0 * p_kin_prime;
                                has_dirichlet[c] = true;
                            }
                        };
                        if i == 0 {
                            apply_open_pressure_bc(flow_bcs.x_min);
                        }
                        if i + 1 == nx {
                            apply_open_pressure_bc(flow_bcs.x_max);
                        }
                        if j == 0 {
                            apply_open_pressure_bc(flow_bcs.y_min);
                        }
                        if j + 1 == ny {
                            apply_open_pressure_bc(flow_bcs.y_max);
                        }
                        if k == 0 {
                            apply_open_pressure_bc(flow_bcs.z_min);
                        }
                        if k + 1 == nz {
                            apply_open_pressure_bc(flow_bcs.z_max);
                        }
                    }

                    diag[c] = d_sum;
                    let div_star = self.cell_divergence(i, j, k);
                    rhs[c] = -h2_over_dt * div_star + dirichlet_rhs;
                }
            }
        }

        if active_count == 0 {
            return Ok(PressureStats::default());
        }

        // Identify purely enclosed liquid components (no Dirichlet free-surface face) so we can
        // project out their nullspace constant if any detached bubble exists.
        let mut comp_id = vec![usize::MAX; n_cells];
        let mut comp_has_dir = Vec::new();
        let mut comp_cells = Vec::new();
        let mut q = VecDeque::new();
        for c0 in 0..n_cells {
            if !active[c0] || comp_id[c0] != usize::MAX {
                continue;
            }
            let cid = comp_cells.len();
            let mut list = Vec::new();
            let mut any_dir = false;
            comp_id[c0] = cid;
            q.push_back(c0);
            while let Some(c) = q.pop_front() {
                list.push(c);
                any_dir |= has_dirichlet[c];
                let i = c % nx;
                let j = (c / nx) % ny;
                let k = c / (nx * ny);
                let nbs = [
                    (i > 0 && self.mask.ax[self.dims.u_idx(i, j, k)] > 0.0)
                        .then(|| self.dims.cell_idx(i - 1, j, k)),
                    (i + 1 < nx && self.mask.ax[self.dims.u_idx(i + 1, j, k)] > 0.0)
                        .then(|| self.dims.cell_idx(i + 1, j, k)),
                    (j > 0 && self.mask.ay[self.dims.v_idx(i, j, k)] > 0.0)
                        .then(|| self.dims.cell_idx(i, j - 1, k)),
                    (j + 1 < ny && self.mask.ay[self.dims.v_idx(i, j + 1, k)] > 0.0)
                        .then(|| self.dims.cell_idx(i, j + 1, k)),
                    (k > 0 && self.mask.az[self.dims.w_idx(i, j, k)] > 0.0)
                        .then(|| self.dims.cell_idx(i, j, k - 1)),
                    (k + 1 < nz && self.mask.az[self.dims.w_idx(i, j, k + 1)] > 0.0)
                        .then(|| self.dims.cell_idx(i, j, k + 1)),
                ];
                for nb in nbs.into_iter().flatten() {
                    if active[nb] && comp_id[nb] == usize::MAX {
                        comp_id[nb] = cid;
                        q.push_back(nb);
                    }
                }
            }
            comp_has_dir.push(any_dir);
            comp_cells.push(list);
        }

        let remove_enclosed_means = |buf: &mut [f64]| {
            for (cid, cells) in comp_cells.iter().enumerate() {
                if !comp_has_dir[cid] && !cells.is_empty() {
                    let mean = cells.iter().map(|&c| buf[c]).sum::<f64>() / cells.len() as f64;
                    for &c in cells {
                        buf[c] -= mean;
                    }
                }
            }
        };

        let apply_op = |x: &[f64], out: &mut [f64]| {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let c = self.dims.cell_idx(i, j, k);
                        if !active[c] {
                            out[c] = 0.0;
                            continue;
                        }
                        let mut sum_nb = 0.0_f64;
                        if i > 0 && self.mask.ax[self.dims.u_idx(i, j, k)] > 0.0 {
                            let nb = self.dims.cell_idx(i - 1, j, k);
                            if active[nb] {
                                sum_nb += x[nb];
                            }
                        }
                        if i + 1 < nx && self.mask.ax[self.dims.u_idx(i + 1, j, k)] > 0.0 {
                            let nb = self.dims.cell_idx(i + 1, j, k);
                            if active[nb] {
                                sum_nb += x[nb];
                            }
                        }
                        if j > 0 && self.mask.ay[self.dims.v_idx(i, j, k)] > 0.0 {
                            let nb = self.dims.cell_idx(i, j - 1, k);
                            if active[nb] {
                                sum_nb += x[nb];
                            }
                        }
                        if j + 1 < ny && self.mask.ay[self.dims.v_idx(i, j + 1, k)] > 0.0 {
                            let nb = self.dims.cell_idx(i, j + 1, k);
                            if active[nb] {
                                sum_nb += x[nb];
                            }
                        }
                        if k > 0 && self.mask.az[self.dims.w_idx(i, j, k)] > 0.0 {
                            let nb = self.dims.cell_idx(i, j, k - 1);
                            if active[nb] {
                                sum_nb += x[nb];
                            }
                        }
                        if k + 1 < nz && self.mask.az[self.dims.w_idx(i, j, k + 1)] > 0.0 {
                            let nb = self.dims.cell_idx(i, j, k + 1);
                            if active[nb] {
                                sum_nb += x[nb];
                            }
                        }
                        out[c] = diag[c] * x[c] - sum_nb;
                    }
                }
            }
        };

        // Jacobi-preconditioned Conjugate Gradients.
        remove_enclosed_means(&mut rhs);
        let mut r = vec![0.0_f64; n_cells];
        let mut z = vec![0.0_f64; n_cells];
        let mut d = vec![0.0_f64; n_cells];
        let mut q_vec = vec![0.0_f64; n_cells];

        apply_op(&self.p_prime, &mut q_vec);
        for c in 0..n_cells {
            r[c] = if active[c] { rhs[c] - q_vec[c] } else { 0.0 };
        }
        remove_enclosed_means(&mut r);

        let tol_div_scaled = self.params.pressure_tol * h2_over_dt;
        let tol_eff = self.params.pressure_tol.min(tol_div_scaled).max(1e-15);

        let mut res_inf =
            r.iter().zip(active.iter()).filter(|(_, a)| **a).map(|(v, _)| v.abs()).fold(0.0, nan_max);
        let mut iters = 0usize;

        if res_inf > tol_eff {
            for c in 0..n_cells {
                z[c] = if active[c] && diag[c] > 1e-30 { r[c] / diag[c] } else { 0.0 };
            }
            remove_enclosed_means(&mut z);
            d.copy_from_slice(&z);
            let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();

            for iter in 1..=self.params.pressure_max_iters {
                if rz.abs() <= 1e-30 {
                    break;
                }
                apply_op(&d, &mut q_vec);
                let dq: f64 = d.iter().zip(q_vec.iter()).map(|(a, b)| a * b).sum();
                if dq <= 1e-30 {
                    break;
                }
                let alpha = rz / dq;
                for c in 0..n_cells {
                    if active[c] {
                        self.p_prime[c] += alpha * d[c];
                        r[c] -= alpha * q_vec[c];
                    }
                }
                remove_enclosed_means(&mut r);
                iters = iter;
                res_inf =
                    r.iter().zip(active.iter()).filter(|(_, a)| **a).map(|(v, _)| v.abs()).fold(0.0, nan_max);
                if res_inf <= tol_eff {
                    break;
                }
                for c in 0..n_cells {
                    z[c] = if active[c] && diag[c] > 1e-30 { r[c] / diag[c] } else { 0.0 };
                }
                remove_enclosed_means(&mut z);
                let rz_next: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
                if rz_next.abs() <= 1e-30 {
                    break;
                }
                let beta = rz_next / rz;
                for c in 0..n_cells {
                    if active[c] {
                        d[c] = z[c] + beta * d[c];
                    }
                }
                rz = rz_next;
            }
        }
        remove_enclosed_means(&mut self.p_prime);

        // Project active faces (L-L and L-A).
        let dt_over_h = dt / h;
        let project_pair = |vel: f64, c_l: usize, c_r: usize, x_l: Vec3, x_r: Vec3| -> f64 {
            let act_l = active[c_l];
            let act_r = active[c_r];
            match (act_l, act_r) {
                (true, true) => vel - dt_over_h * (self.p_prime[c_r] - self.p_prime[c_l]),
                (true, false) => {
                    let theta = if full_pressure_ctrl {
                        1.0
                    } else {
                        let abs_l = self.phi_ls[c_l].abs();
                        let abs_a = self.phi_ls[c_r].abs();
                        (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
                    };
                    let p_gamma_kin = if full_pressure_ctrl {
                        0.0
                    } else {
                        let x_gamma = x_l + (x_r - x_l) * theta;
                        -g_vec.dot(x_gamma - ref_point)
                    };
                    vel - (dt_over_h / theta) * (p_gamma_kin - self.p_prime[c_l])
                }
                (false, true) => {
                    let theta = if full_pressure_ctrl {
                        1.0
                    } else {
                        let abs_l = self.phi_ls[c_r].abs();
                        let abs_a = self.phi_ls[c_l].abs();
                        (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
                    };
                    let p_gamma_kin = if full_pressure_ctrl {
                        0.0
                    } else {
                        let x_gamma = x_r + (x_l - x_r) * theta;
                        -g_vec.dot(x_gamma - ref_point)
                    };
                    vel - (dt_over_h / theta) * (self.p_prime[c_r] - p_gamma_kin)
                }
                (false, false) => 0.0,
            }
        };

        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let idx = self.dims.u_idx(i, j, k);
                    if self.mask.ax[idx] <= 0.0 {
                        self.u[idx] = 0.0;
                        continue;
                    }
                    self.u[idx] = project_pair(
                        self.u[idx],
                        self.dims.cell_idx(i - 1, j, k),
                        self.dims.cell_idx(i, j, k),
                        self.dims.cell_centre(i - 1, j, k),
                        self.dims.cell_centre(i, j, k),
                    );
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let idx = self.dims.v_idx(i, j, k);
                    if self.mask.ay[idx] <= 0.0 {
                        self.v[idx] = 0.0;
                        continue;
                    }
                    self.v[idx] = project_pair(
                        self.v[idx],
                        self.dims.cell_idx(i, j - 1, k),
                        self.dims.cell_idx(i, j, k),
                        self.dims.cell_centre(i, j - 1, k),
                        self.dims.cell_centre(i, j, k),
                    );
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.dims.w_idx(i, j, k);
                    if self.mask.az[idx] <= 0.0 {
                        self.w[idx] = 0.0;
                        continue;
                    }
                    self.w[idx] = project_pair(
                        self.w[idx],
                        self.dims.cell_idx(i, j, k - 1),
                        self.dims.cell_idx(i, j, k),
                        self.dims.cell_centre(i, j, k - 1),
                        self.dims.cell_centre(i, j, k),
                    );
                }
            }
        }

        if has_open_bcs {
            let inv_half_h_dt = dt / (0.5 * h);
            for k in 0..nz {
                for j in 0..ny {
                    if let FaceFlowBc::OutflowPressure { p_kin_prime } = flow_bcs.x_min {
                        let idx = self.dims.u_idx(0, j, k);
                        let c = self.dims.cell_idx(0, j, k);
                        if active[c] {
                            self.u[idx] -= inv_half_h_dt * (self.p_prime[c] - p_kin_prime);
                        } else {
                            self.u[idx] = 0.0;
                        }
                    }
                    if let FaceFlowBc::OutflowPressure { p_kin_prime } = flow_bcs.x_max {
                        let idx = self.dims.u_idx(nx, j, k);
                        let c = self.dims.cell_idx(nx - 1, j, k);
                        if active[c] {
                            self.u[idx] -= inv_half_h_dt * (p_kin_prime - self.p_prime[c]);
                        } else {
                            self.u[idx] = 0.0;
                        }
                    }
                }
            }
            for k in 0..nz {
                for i in 0..nx {
                    if let FaceFlowBc::OutflowPressure { p_kin_prime } = flow_bcs.y_min {
                        let idx = self.dims.v_idx(i, 0, k);
                        let c = self.dims.cell_idx(i, 0, k);
                        if active[c] {
                            self.v[idx] -= inv_half_h_dt * (self.p_prime[c] - p_kin_prime);
                        } else {
                            self.v[idx] = 0.0;
                        }
                    }
                    if let FaceFlowBc::OutflowPressure { p_kin_prime } = flow_bcs.y_max {
                        let idx = self.dims.v_idx(i, ny, k);
                        let c = self.dims.cell_idx(i, ny - 1, k);
                        if active[c] {
                            self.v[idx] -= inv_half_h_dt * (p_kin_prime - self.p_prime[c]);
                        } else {
                            self.v[idx] = 0.0;
                        }
                    }
                }
            }
            for j in 0..ny {
                for i in 0..nx {
                    if let FaceFlowBc::OutflowPressure { p_kin_prime } = flow_bcs.z_min {
                        let idx = self.dims.w_idx(i, j, 0);
                        let c = self.dims.cell_idx(i, j, 0);
                        if active[c] {
                            self.w[idx] -= inv_half_h_dt * (self.p_prime[c] - p_kin_prime);
                        } else {
                            self.w[idx] = 0.0;
                        }
                    }
                    if let FaceFlowBc::OutflowPressure { p_kin_prime } = flow_bcs.z_max {
                        let idx = self.dims.w_idx(i, j, nz);
                        let c = self.dims.cell_idx(i, j, nz - 1);
                        if active[c] {
                            self.w[idx] -= inv_half_h_dt * (p_kin_prime - self.p_prime[c]);
                        } else {
                            self.w[idx] = 0.0;
                        }
                    }
                }
            }
        }

        Ok(PressureStats { iterations: iters, residual_inf: res_inf })
    }

    /// Extrapolates projected liquid face velocities (`L-L` and `L-A`) outward into `layers` of
    /// open `A-A` air faces via breadth-first neighbour averaging, keeping solid wall faces at `0.0`.
    fn extrapolate_velocity_into_air(&mut self, layers: usize) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);

        // X-faces.
        let mut valid_u = vec![false; self.dims.u_count()];
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let idx = self.dims.u_idx(i, j, k);
                    if self.mask.ax[idx] > 0.0
                        && (self.is_liquid(self.dims.cell_idx(i - 1, j, k))
                            || self.is_liquid(self.dims.cell_idx(i, j, k)))
                    {
                        valid_u[idx] = true;
                    }
                }
            }
        }
        for _ in 0..layers {
            self.u_tmp.copy_from_slice(&self.u);
            let mut next_valid = valid_u.clone();
            for k in 0..nz {
                for j in 0..ny {
                    for i in 1..nx {
                        let idx = self.dims.u_idx(i, j, k);
                        if valid_u[idx] || self.mask.ax[idx] <= 0.0 {
                            continue;
                        }
                        let mut sum = 0.0_f64;
                        let mut cnt = 0usize;
                        let nbs = [
                            (i > 1).then(|| self.dims.u_idx(i - 1, j, k)),
                            (i + 1 < nx).then(|| self.dims.u_idx(i + 1, j, k)),
                            (j > 0).then(|| self.dims.u_idx(i, j - 1, k)),
                            (j + 1 < ny).then(|| self.dims.u_idx(i, j + 1, k)),
                            (k > 0).then(|| self.dims.u_idx(i, j, k - 1)),
                            (k + 1 < nz).then(|| self.dims.u_idx(i, j, k + 1)),
                        ];
                        for nb in nbs.into_iter().flatten() {
                            if valid_u[nb] {
                                sum += self.u[nb];
                                cnt += 1;
                            }
                        }
                        if cnt > 0 {
                            self.u_tmp[idx] = sum / cnt as f64;
                            next_valid[idx] = true;
                        }
                    }
                }
            }
            std::mem::swap(&mut self.u, &mut self.u_tmp);
            valid_u = next_valid;
        }

        // Y-faces.
        let mut valid_v = vec![false; self.dims.v_count()];
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let idx = self.dims.v_idx(i, j, k);
                    if self.mask.ay[idx] > 0.0
                        && (self.is_liquid(self.dims.cell_idx(i, j - 1, k))
                            || self.is_liquid(self.dims.cell_idx(i, j, k)))
                    {
                        valid_v[idx] = true;
                    }
                }
            }
        }
        for _ in 0..layers {
            self.v_tmp.copy_from_slice(&self.v);
            let mut next_valid = valid_v.clone();
            for k in 0..nz {
                for j in 1..ny {
                    for i in 0..nx {
                        let idx = self.dims.v_idx(i, j, k);
                        if valid_v[idx] || self.mask.ay[idx] <= 0.0 {
                            continue;
                        }
                        let mut sum = 0.0_f64;
                        let mut cnt = 0usize;
                        let nbs = [
                            (i > 0).then(|| self.dims.v_idx(i - 1, j, k)),
                            (i + 1 < nx).then(|| self.dims.v_idx(i + 1, j, k)),
                            (j > 1).then(|| self.dims.v_idx(i, j - 1, k)),
                            (j + 1 < ny).then(|| self.dims.v_idx(i, j + 1, k)),
                            (k > 0).then(|| self.dims.v_idx(i, j, k - 1)),
                            (k + 1 < nz).then(|| self.dims.v_idx(i, j, k + 1)),
                        ];
                        for nb in nbs.into_iter().flatten() {
                            if valid_v[nb] {
                                sum += self.v[nb];
                                cnt += 1;
                            }
                        }
                        if cnt > 0 {
                            self.v_tmp[idx] = sum / cnt as f64;
                            next_valid[idx] = true;
                        }
                    }
                }
            }
            std::mem::swap(&mut self.v, &mut self.v_tmp);
            valid_v = next_valid;
        }

        // Z-faces.
        let mut valid_w = vec![false; self.dims.w_count()];
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.dims.w_idx(i, j, k);
                    if self.mask.az[idx] > 0.0
                        && (self.is_liquid(self.dims.cell_idx(i, j, k - 1))
                            || self.is_liquid(self.dims.cell_idx(i, j, k)))
                    {
                        valid_w[idx] = true;
                    }
                }
            }
        }
        for _ in 0..layers {
            self.w_tmp.copy_from_slice(&self.w);
            let mut next_valid = valid_w.clone();
            for k in 1..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let idx = self.dims.w_idx(i, j, k);
                        if valid_w[idx] || self.mask.az[idx] <= 0.0 {
                            continue;
                        }
                        let mut sum = 0.0_f64;
                        let mut cnt = 0usize;
                        let nbs = [
                            (i > 0).then(|| self.dims.w_idx(i - 1, j, k)),
                            (i + 1 < nx).then(|| self.dims.w_idx(i + 1, j, k)),
                            (j > 0).then(|| self.dims.w_idx(i, j - 1, k)),
                            (j + 1 < ny).then(|| self.dims.w_idx(i, j + 1, k)),
                            (k > 1).then(|| self.dims.w_idx(i, j, k - 1)),
                            (k + 1 < nz).then(|| self.dims.w_idx(i, j, k + 1)),
                        ];
                        for nb in nbs.into_iter().flatten() {
                            if valid_w[nb] {
                                sum += self.w[nb];
                                cnt += 1;
                            }
                        }
                        if cnt > 0 {
                            self.w_tmp[idx] = sum / cnt as f64;
                            next_valid[idx] = true;
                        }
                    }
                }
            }
            std::mem::swap(&mut self.w, &mut self.w_tmp);
            valid_w = next_valid;
        }

        let flow_bcs = self.params.flow_bcs;
        if !flow_bcs.is_all_wall() {
            for k in 0..nz {
                for j in 0..ny {
                    if matches!(flow_bcs.x_min, FaceFlowBc::OutflowPressure { .. }) {
                        let c = self.dims.cell_idx(0, j, k);
                        if self.mask.solid[c] == 0 && !self.is_liquid(c) && self.fill[c] > 0.0 && nx > 1 {
                            self.u[self.dims.u_idx(0, j, k)] = self.u[self.dims.u_idx(1, j, k)];
                        }
                    }
                    if matches!(flow_bcs.x_max, FaceFlowBc::OutflowPressure { .. }) {
                        let c = self.dims.cell_idx(nx - 1, j, k);
                        if self.mask.solid[c] == 0 && !self.is_liquid(c) && self.fill[c] > 0.0 && nx > 1 {
                            self.u[self.dims.u_idx(nx, j, k)] = self.u[self.dims.u_idx(nx - 1, j, k)];
                        }
                    }
                }
            }
            for k in 0..nz {
                for i in 0..nx {
                    if matches!(flow_bcs.y_min, FaceFlowBc::OutflowPressure { .. }) {
                        let c = self.dims.cell_idx(i, 0, k);
                        if self.mask.solid[c] == 0 && !self.is_liquid(c) && self.fill[c] > 0.0 && ny > 1 {
                            self.v[self.dims.v_idx(i, 0, k)] = self.v[self.dims.v_idx(i, 1, k)];
                        }
                    }
                    if matches!(flow_bcs.y_max, FaceFlowBc::OutflowPressure { .. }) {
                        let c = self.dims.cell_idx(i, ny - 1, k);
                        if self.mask.solid[c] == 0 && !self.is_liquid(c) && self.fill[c] > 0.0 && ny > 1 {
                            self.v[self.dims.v_idx(i, ny, k)] = self.v[self.dims.v_idx(i, ny - 1, k)];
                        }
                    }
                }
            }
            for j in 0..ny {
                for i in 0..nx {
                    if matches!(flow_bcs.z_min, FaceFlowBc::OutflowPressure { .. }) {
                        let c = self.dims.cell_idx(i, j, 0);
                        if self.mask.solid[c] == 0 && !self.is_liquid(c) && self.fill[c] > 0.0 && nz > 1 {
                            self.w[self.dims.w_idx(i, j, 0)] = self.w[self.dims.w_idx(i, j, 1)];
                        }
                    }
                    if matches!(flow_bcs.z_max, FaceFlowBc::OutflowPressure { .. }) {
                        let c = self.dims.cell_idx(i, j, nz - 1);
                        if self.mask.solid[c] == 0 && !self.is_liquid(c) && self.fill[c] > 0.0 && nz > 1 {
                            self.w[self.dims.w_idx(i, j, nz)] = self.w[self.dims.w_idx(i, j, nz - 1)];
                        }
                    }
                }
            }
        }
    }

    /// Central-difference Euclidean gradient norm `||grad phi_ls||` at interior cell `(i, j, k)`.
    #[must_use]
    pub fn level_set_grad_norm(&self, i: usize, j: usize, k: usize) -> f64 {
        let h = self.dims.h;
        let gx = if i > 0 && i + 1 < self.dims.nx {
            (self.phi_ls[self.dims.cell_idx(i + 1, j, k)] - self.phi_ls[self.dims.cell_idx(i - 1, j, k)])
                / (2.0 * h)
        } else if i + 1 < self.dims.nx {
            (self.phi_ls[self.dims.cell_idx(i + 1, j, k)] - self.phi_ls[self.dims.cell_idx(i, j, k)]) / h
        } else if i > 0 {
            (self.phi_ls[self.dims.cell_idx(i, j, k)] - self.phi_ls[self.dims.cell_idx(i - 1, j, k)]) / h
        } else {
            0.0
        };
        let gy = if j > 0 && j + 1 < self.dims.ny {
            (self.phi_ls[self.dims.cell_idx(i, j + 1, k)] - self.phi_ls[self.dims.cell_idx(i, j - 1, k)])
                / (2.0 * h)
        } else if j + 1 < self.dims.ny {
            (self.phi_ls[self.dims.cell_idx(i, j + 1, k)] - self.phi_ls[self.dims.cell_idx(i, j, k)]) / h
        } else if j > 0 {
            (self.phi_ls[self.dims.cell_idx(i, j, k)] - self.phi_ls[self.dims.cell_idx(i, j - 1, k)]) / h
        } else {
            0.0
        };
        let gz = if k > 0 && k + 1 < self.dims.nz {
            (self.phi_ls[self.dims.cell_idx(i, j, k + 1)] - self.phi_ls[self.dims.cell_idx(i, j, k - 1)])
                / (2.0 * h)
        } else if k + 1 < self.dims.nz {
            (self.phi_ls[self.dims.cell_idx(i, j, k + 1)] - self.phi_ls[self.dims.cell_idx(i, j, k)]) / h
        } else if k > 0 {
            (self.phi_ls[self.dims.cell_idx(i, j, k)] - self.phi_ls[self.dims.cell_idx(i, j, k - 1)]) / h
        } else {
            0.0
        };
        (gx * gx + gy * gy + gz * gz).sqrt()
    }

    /// Extracts sub-cell `phi_ls == 0` zero-isosurface edge crossing points across all cell edges
    /// where `phi_ls` changes sign (for `Smooth` vs `Voxel`/PLIC surface parity).
    #[must_use]
    pub fn smooth_interface_crossings(&self) -> Vec<Vec3> {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let mut pts = Vec::new();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        continue;
                    }
                    let pc = self.phi_ls[c];
                    let xc = self.dims.cell_centre(i, j, k);
                    let mut check_edge = |ni: usize, nj: usize, nk: usize| {
                        let nb = self.dims.cell_idx(ni, nj, nk);
                        if self.mask.solid[nb] != 0 {
                            return;
                        }
                        let pn = self.phi_ls[nb];
                        if (pc < 0.0 && pn >= 0.0) || (pc >= 0.0 && pn < 0.0) {
                            let denom = pc.abs() + pn.abs();
                            let t = if denom > 1e-30 { pc.abs() / denom } else { 0.5 };
                            let xn = self.dims.cell_centre(ni, nj, nk);
                            pts.push(xc + (xn - xc) * t);
                        }
                    };
                    if i + 1 < nx {
                        check_edge(i + 1, j, k);
                    }
                    if j + 1 < ny {
                        check_edge(i, j + 1, k);
                    }
                    if k + 1 < nz {
                        check_edge(i, j, k + 1);
                    }
                }
            }
        }
        pts
    }

    /// Minimum Euclidean distance from world-space point `p` to the nearest reconstructed
    /// clipped PLIC interface polygon within a `3x3x3` cell neighbourhood (returns `f64::INFINITY`
    /// if no mixed cell lies nearby).
    #[must_use]
    pub fn nearest_plic_distance(&self, p: Vec3) -> f64 {
        let h = self.dims.h;
        let ci = ((p.x - self.dims.origin.x) / h).floor() as isize;
        let cj = ((p.y - self.dims.origin.y) / h).floor() as isize;
        let ck = ((p.z - self.dims.origin.z) / h).floor() as isize;
        let i0 = (ci - 1).clamp(0, self.dims.nx as isize - 1) as usize;
        let i1 = (ci + 1).clamp(0, self.dims.nx as isize - 1) as usize;
        let j0 = (cj - 1).clamp(0, self.dims.ny as isize - 1) as usize;
        let j1 = (cj + 1).clamp(0, self.dims.ny as isize - 1) as usize;
        let k0 = (ck - 1).clamp(0, self.dims.nz as isize - 1) as usize;
        let k1 = (ck + 1).clamp(0, self.dims.nz as isize - 1) as usize;
        let mut best = f64::INFINITY;
        for k in k0..=k1 {
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let c = self.dims.cell_idx(i, j, k);
                    if let Some(plane) = self.planes[c] {
                        let centre = self.dims.cell_centre(i, j, k);
                        best = best.min(plic_polygon_distance(p, centre, h, &plane));
                    }
                }
            }
        }
        best
    }

    /// Extracts the sub-cell `x` position of the advancing liquid surge front along the floor
    /// (`fill >= threshold`, or interpolated front edge from PLIC / `phi_ls`).
    #[must_use]
    pub fn water_front_x(&self, threshold: f64) -> f64 {
        let h = self.dims.h;
        let mut max_x = self.dims.origin.x;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        continue;
                    }
                    let f = self.fill[c];
                    if f >= threshold {
                        let x_cell = self.dims.origin.x + (i as f64 + f.clamp(0.0, 1.0)) * h;
                        max_x = max_x.max(x_cell);
                    }
                }
            }
        }
        max_x
    }
}

#[inline]
fn van_leer_slope(a: f64, b: f64) -> f64 {
    if a * b > 0.0 { (2.0 * a * b) / (a + b) } else { 0.0 }
}

#[inline]
pub(crate) fn stencil_plic_error(
    stencil: &[[[f64; 3]; 3]; 3],
    is_fluid: &[[[bool; 3]; 3]; 3],
    normal: Vec3,
    f_center: f64,
) -> f64 {
    let alpha_c = plic_alpha_from_volume(normal, f_center);
    let mut sum = 0.0_f64;
    for (dk, dz) in (-1..=1_i32).enumerate() {
        for (dj, dy) in (-1..=1_i32).enumerate() {
            for (di, dx) in (-1..=1_i32).enumerate() {
                if !is_fluid[dk][dj][di] || (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                let pred =
                    plic_neighbour_volume(normal, alpha_c, f64::from(dx), f64::from(dy), f64::from(dz));
                let diff = pred - stencil[dk][dj][di];
                sum += diff * diff;
            }
        }
    }
    sum
}

#[inline]
pub(crate) fn tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_v = if n.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
    let t1 = n.cross(ref_v).normalised();
    let t2 = n.cross(t1).normalised();
    (t1, t2)
}

#[inline]
pub(crate) fn godunov_eikonal_3d(ax: f64, ay: f64, az: f64, h: f64) -> f64 {
    let mut a = [ax, ay, az];
    if a[0] > a[1] {
        a.swap(0, 1);
    }
    if a[1] > a[2] {
        a.swap(1, 2);
    }
    if a[0] > a[1] {
        a.swap(0, 1);
    }
    let mut d = a[0] + h;
    if d > a[1] {
        let disc2 = (2.0 * h * h - (a[1] - a[0]) * (a[1] - a[0])).max(0.0);
        let d2 = 0.5 * (a[0] + a[1] + disc2.sqrt());
        if d2 > a[2] {
            let s = a[0] + a[1] + a[2];
            let s2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
            let disc3 = (s * s - 3.0 * (s2 - h * h)).max(0.0);
            d = (s + disc3.sqrt()) / 3.0;
        } else {
            d = d2;
        }
    }
    d
}

/// Exact Euclidean distance from point `p` to the PLIC polygon clipped inside cell `centre_m + [-h/2, h/2]^3`.
pub(crate) fn plic_polygon_distance(p: Vec3, centre_m: Vec3, h: f64, plane: &PlicPlane) -> f64 {
    let n = plane.normal;
    let rel = p - centre_m;
    // Plane equation in cell-centred coordinates: n . rel = d0 = -plane.signed_dist_centre_m.
    let d0 = -plane.signed_dist_centre_m;
    let d_plane = n.dot(rel) - d0;
    let q_proj = rel - n * d_plane;
    let half = 0.5 * h + 1e-12 * h;
    if q_proj.x.abs() <= half && q_proj.y.abs() <= half && q_proj.z.abs() <= half {
        return d_plane.abs();
    }

    // Outside cell box: minimum distance lies on one of the polygon boundary segments where the
    // plane n . x = d0 intersects the 6 faces of [-h/2, h/2]^3.
    let half_h = 0.5 * h;
    let mut min_d2 = f64::INFINITY;

    for axis in 0..3 {
        for &face_val in &[-half_h, half_h] {
            let mut endpoints = [Vec3::ZERO; 4];
            let mut count = 0usize;

            // The 4 edges of this square face in the remaining two coordinates (u, v in [-half_h, half_h]).
            let (na, nb, nc) = match axis {
                0 => (n.x, n.y, n.z),
                1 => (n.y, n.x, n.z),
                _ => (n.z, n.x, n.y),
            };
            let rhs = d0 - na * face_val;

            // Edges u = +-half_h, solve nb * u + nc * v = rhs for v.
            if nc.abs() > 1e-14 {
                for &u_val in &[-half_h, half_h] {
                    let v_val = (rhs - nb * u_val) / nc;
                    if v_val >= -half_h - 1e-12 * h && v_val <= half_h + 1e-12 * h && count < 4 {
                        let vc = v_val.clamp(-half_h, half_h);
                        endpoints[count] = match axis {
                            0 => Vec3::new(face_val, u_val, vc),
                            1 => Vec3::new(u_val, face_val, vc),
                            _ => Vec3::new(u_val, vc, face_val),
                        };
                        count += 1;
                    }
                }
            }
            // Edges v = +-half_h, solve nb * u + nc * v = rhs for u.
            if nb.abs() > 1e-14 {
                for &v_val in &[-half_h, half_h] {
                    let u_val = (rhs - nc * v_val) / nb;
                    if u_val >= -half_h - 1e-12 * h && u_val <= half_h + 1e-12 * h && count < 4 {
                        let uc = u_val.clamp(-half_h, half_h);
                        endpoints[count] = match axis {
                            0 => Vec3::new(face_val, uc, v_val),
                            1 => Vec3::new(uc, face_val, v_val),
                            _ => Vec3::new(uc, v_val, face_val),
                        };
                        count += 1;
                    }
                }
            }

            if count >= 2 {
                // Find the two most separated endpoints on this face segment.
                let mut best_pair = (endpoints[0], endpoints[1]);
                let d_init = endpoints[1] - endpoints[0];
                let mut max_sep2 = d_init.dot(d_init);
                for a in 0..count {
                    for b in (a + 1)..count {
                        let diff = endpoints[b] - endpoints[a];
                        let s2 = diff.dot(diff);
                        if s2 > max_sep2 {
                            max_sep2 = s2;
                            best_pair = (endpoints[a], endpoints[b]);
                        }
                    }
                }
                let d2 = point_segment_dist_sq(rel, best_pair.0, best_pair.1);
                min_d2 = min_d2.min(d2);
            }
        }
    }

    if min_d2.is_finite() { min_d2.sqrt() } else { d_plane.abs() }
}

#[inline]
fn point_segment_dist_sq(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let len2 = ab.dot(ab);
    if len2 <= 1e-30 {
        let pa = p - a;
        return pa.dot(pa);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    let d = p - (a + ab * t);
    d.dot(d)
}
