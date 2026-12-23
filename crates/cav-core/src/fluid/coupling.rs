//! Monolithic variational two-way coupling between CLSVOF free-surface water and rigid bodies
//! (`Batty, Bertails & Bridson 2007`, §3, eq. 13; `TASK-S10-03`).
//!
//! Solves the coupled liquid–rigid-body pressure projection monolithically:
//!
//! ```text
//! (A_fluid + (rho_w / h) * sum_b J_b M_b^{-1} J_b^T) p_kin
//!     = -(1 / (dt * h)) * (D_fluid u* + sum_b J_b V_b*) + sum_LA (a_f / theta_f) p_kin,Gamma
//! ```
//!
//! where `p_kin = p' / rho_w` (`m^2/s^2`), `M_b` is the consistent cut-cell `6x6` mass-inertia
//! matrix (`Batty 2007` §3.1), and `J_b` is the sparse wet boundary-patch volume-flux Jacobian.
//!
//! **Thick-body assumption (Batty et al. 2007, §3.1):** dynamic rigid bodies must span interior
//! grid cells with strictly positive cut-cell volume and positive-definite `6x6` inertia;
//! zero-thickness thin shells are explicitly out of scope and rejected by [`invert_6x6_spd`].

use std::collections::VecDeque;

use super::free_surface::{ClsvofGrid, FreeSurfaceStepReport, PlicPlane, plic_subbox_volume};
use super::stamp::{
    BodyShape, GL8_NODES, GL8_WEIGHTS, GL16_NODES, GL16_WEIGHTS, circle_rect_moments,
    sphere_cell_solid_volume_and_centroid,
};
use super::{FluidDims, FluidError, MAX_DIRECTIONAL_COURANT, SolidMask, nan_max};
use crate::{Quat, Vec3};

/// Solid volume fraction / aperture snap threshold matching [`super::stamp`].
const SOLID_EPS: f64 = 1e-8;

/// Tangential boundary condition between rigid bodies and surrounding liquid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CouplingSlip {
    /// Inviscid normal pressure coupling only (zero tangential shear traction from bodies).
    #[default]
    FreeSlip,
    /// No-slip tangential drag coupling between adjacent liquid faces and body surface velocity.
    NoSlip,
}

/// Paired failing control-arm selector for monolithic two-way rigid-body coupling (`TASK-S10-03`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CouplingControl {
    /// Production Batty et al. (2007) variational monolithic coupling with consistent cut-cell `M_b`
    /// and exact wet boundary-patch `J_b` / `F_ref`.
    #[default]
    None,
    /// `TC2`/`TC3` failing control (`Batty 2007` §3.1): uses analytic mass matrix paired with naive
    /// cell-centred `p_ref(x_i)` against MAC face-aperture `(1 - a_f)` weights.
    InconsistentMassMatrixControl,
    /// `TC4`/`TC5` failing control: explicit one-way staggered coupling (fluid projected with fixed
    /// `V_b^n` without `J_b M_b^{-1} J_b^T` on the LHS, then body updated explicitly from `p_kin`).
    OneWayExplicitControl,
    /// `TC1`/`TC3`/`TC5` failing control: omits rigid-body coupling (`J_b` omitted from both fluid
    /// projection and body velocity update).
    SkipCouplingControl,
    /// `TC3` failing control: perturbs effective body density by `+10%` during coupling.
    DensityPlus10PctControl,
    /// `TC1` failing control: breaks symmetry between `J_b` scatter and `J_b^T` gather in the
    /// coupled operator.
    NonSymmetricJacobianControl,
}

/// Dynamic rigid body coupled two-way with a [`ClsvofGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledRigidBody {
    /// Geometric shape of the rigid body.
    pub shape: BodyShape,
    /// World-space body origin / centre of geometry, metres.
    pub position: Vec3,
    /// Orientation quaternion taking body-frame vectors to world-frame vectors.
    pub orientation: Quat,
    /// World-space linear velocity of `position`, m/s.
    pub velocity: Vec3,
    /// World-space angular velocity around `position`, rad/s.
    pub angular_velocity: Vec3,
    /// Uniform bulk mass density, `kg/m^3` (`> 0.0`).
    pub density_kg_m3: f64,
    /// Optional linear viscous damping rate `1/s` (`>= 0.0`, default `0.0`).
    pub linear_damping: f64,
    /// Optional angular viscous damping rate `1/s` (`>= 0.0`, default `0.0`).
    pub angular_damping: f64,
}

impl CoupledRigidBody {
    /// Constructs a dynamic rigid body at rest with identity orientation.
    #[must_use]
    pub const fn new(shape: BodyShape, position: Vec3, density_kg_m3: f64) -> Self {
        Self {
            shape,
            position,
            orientation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            density_kg_m3,
            linear_damping: 0.0,
            angular_damping: 0.0,
        }
    }

    /// Validates shape, pose, velocities, density, and damping parameters.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is non-finite or out of range.
    pub fn validate(&self) -> Result<(), FluidError> {
        self.shape.validate()?;
        for (name, v) in [
            ("position", self.position),
            ("velocity", self.velocity),
            ("angular_velocity", self.angular_velocity),
        ] {
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                return Err(FluidError::InvalidParams(format!("{name} must be finite, got {v:?}")));
            }
        }
        let q = self.orientation;
        let q_len2 = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
        if !q_len2.is_finite() || q_len2 <= 1e-20 {
            return Err(FluidError::InvalidParams(
                "orientation quaternion must be finite and non-zero".into(),
            ));
        }
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 <= 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "density_kg_m3 must be finite and > 0, got {}",
                self.density_kg_m3
            )));
        }
        if !self.linear_damping.is_finite()
            || self.linear_damping < 0.0
            || !self.angular_damping.is_finite()
            || self.angular_damping < 0.0
        {
            return Err(FluidError::InvalidParams("damping rates must be finite and >= 0".into()));
        }
        Ok(())
    }

    /// World-space rigid-body velocity `v + omega × (world_pos - position)`.
    #[must_use]
    #[inline]
    pub fn velocity_at(&self, world_pos: Vec3) -> Vec3 {
        self.velocity + self.angular_velocity.cross(world_pos - self.position)
    }

    /// Exact signed distance at `world_pos` (`< 0` inside body, `> 0` outside).
    #[must_use]
    #[inline]
    pub fn sdf_world(&self, world_pos: Vec3) -> f64 {
        let local = self.orientation.rotate_inverse(world_pos - self.position);
        self.shape.sdf(local)
    }

    /// World-space axis-aligned bounding half-extents accounting for orientation.
    #[must_use]
    pub fn world_bounding_half_extents(&self) -> Vec3 {
        match self.shape {
            BodyShape::Box { half_extents } => {
                let r = self.orientation.to_matrix();
                Vec3::new(
                    r[0][0].abs() * half_extents.x
                        + r[0][1].abs() * half_extents.y
                        + r[0][2].abs() * half_extents.z,
                    r[1][0].abs() * half_extents.x
                        + r[1][1].abs() * half_extents.y
                        + r[1][2].abs() * half_extents.z,
                    r[2][0].abs() * half_extents.x
                        + r[2][1].abs() * half_extents.y
                        + r[2][2].abs() * half_extents.z,
                )
            }
            BodyShape::Sphere { radius } => Vec3::new(radius, radius, radius),
            BodyShape::Cylinder { radius, half_height } => {
                if self.orientation.is_identity() {
                    Vec3::new(radius, radius, half_height)
                } else {
                    let bound = radius.hypot(half_height);
                    Vec3::new(bound, bound, bound)
                }
            }
        }
    }

    /// Generalised velocity `[v; omega]`.
    #[must_use]
    #[inline]
    pub fn generalised_velocity(&self) -> [f64; 6] {
        [
            self.velocity.x,
            self.velocity.y,
            self.velocity.z,
            self.angular_velocity.x,
            self.angular_velocity.y,
            self.angular_velocity.z,
        ]
    }

    /// Sets linear and angular velocity from `[v; omega]`.
    #[inline]
    pub fn set_generalised_velocity(&mut self, vel: [f64; 6]) {
        self.velocity = Vec3::new(vel[0], vel[1], vel[2]);
        self.angular_velocity = Vec3::new(vel[3], vel[4], vel[5]);
    }
}

/// Consistent cut-cell `6x6` rigid-body mass-inertia matrix and its Cholesky inverse (`Batty 2007` §3.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutCellMassMatrix {
    /// Symmetric positive-definite `6x6` mass-inertia matrix `M_b` in world frame around `position`.
    pub matrix: [[f64; 6]; 6],
    /// Inverse `6x6` matrix `M_b^{-1}` computed via Cholesky `L L^T`.
    pub inv_matrix: [[f64; 6]; 6],
    /// Total integrated solid mass `m_b = rho_b * sum_c phi_s(c) * h^3`, kg.
    pub mass_kg: f64,
    /// Integrated solid centre of mass in world coordinates, metres.
    pub centre_of_mass: Vec3,
    /// Rotational inertia `3x3` sub-matrix around `position`, `kg·m^2`.
    pub inertia_tensor: [[f64; 3]; 3],
    /// Number of grid cells with `phi_{s,b}(c) > 0`.
    pub cell_count: usize,
}

impl CutCellMassMatrix {
    /// Evaluates `M_b^{-1} v` for `v in R^6`.
    #[must_use]
    #[inline]
    pub fn inv_mul(&self, v: &[f64; 6]) -> [f64; 6] {
        mat6_mul_vec6(&self.inv_matrix, v)
    }

    /// Evaluates `M_b v` for `v in R^6`.
    #[must_use]
    #[inline]
    pub fn mul(&self, v: &[f64; 6]) -> [f64; 6] {
        mat6_mul_vec6(&self.matrix, v)
    }

    /// Kinetic energy `0.5 * V^T M_b V`, Joules.
    #[must_use]
    #[inline]
    pub fn kinetic_energy(&self, vel: &[f64; 6]) -> f64 {
        let mv = self.mul(vel);
        0.5 * dot6(vel, &mv)
    }
}

/// Sparse volume-flux coupling Jacobian `J_b` (`N_cells x 6`) and wet hydrostatic reference wrench.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CouplingJacobian {
    /// Sparse rows `(cell_idx, j_row)` ordered uniquely per active liquid cell, units `[m^2; m^3]`.
    pub entries: Vec<(usize, [f64; 6])>,
    /// Hydrostatic buoyancy reference wrench `[F_ref; tau_ref]` integrated over wet boundary patches.
    pub f_ref: [f64; 6],
}

impl CouplingJacobian {
    /// Computes `J_b^T p` in `R^6` (`N` / `N·m` per `rho_w`).
    #[must_use]
    pub fn transpose_mul(&self, p: &[f64]) -> [f64; 6] {
        let mut out = [0.0_f64; 6];
        for &(cell, row) in &self.entries {
            let pc = p[cell];
            for k in 0..6 {
                out[k] += row[k] * pc;
            }
        }
        out
    }

    /// Clears stored entries and resets `f_ref` without releasing heap capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.f_ref = [0.0; 6];
    }
}

/// Result of stamping dynamic rigid bodies onto a [`FluidDims`] grid.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledStampResult {
    /// Combined [`SolidMask`] (`vol_frac = 1 - f_s`, open face apertures `ax, ay, az`).
    pub mask: SolidMask,
    /// Per-body consistent cut-cell `6x6` mass-inertia matrices.
    pub mass_matrices: Vec<CutCellMassMatrix>,
}

/// Configuration for [`CoupledFreeSurfaceSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingParams {
    /// Tangential slip mode at fluid–solid boundaries (`FreeSlip` default).
    pub slip: CouplingSlip,
    /// Paired failing control-arm selector (`CouplingControl::None` in production).
    pub control: CouplingControl,
    /// Whether to include Euler gyroscopic torque `omega × (I_b omega)` in the body predictor.
    pub include_gyroscopic: bool,
    /// Whether to advect fluid momentum (`u * grad u` + viscosity) before coupled projection.
    /// Defaults to `true`.
    pub advect_fluid_momentum: bool,
    /// Whether to advance CLSVOF fill and rigid-body poses at the end of each step.
    /// Defaults to `true`.
    pub advance_poses_and_vof: bool,
}

impl Default for CouplingParams {
    fn default() -> Self {
        Self {
            slip: CouplingSlip::FreeSlip,
            control: CouplingControl::None,
            include_gyroscopic: true,
            advect_fluid_momentum: true,
            advance_poses_and_vof: true,
        }
    }
}

/// Per-step diagnostics from [`CoupledFreeSurfaceSolver::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoupledStepReport {
    /// Underlying free-surface step diagnostics (`step_index`, `courant`, `ledger`, etc.).
    pub fluid_report: FreeSurfaceStepReport,
    /// Maximum absolute coupled divergence `max |D_fluid u + sum J_b V_b| / h^3` on liquid cells, `1/s`.
    pub max_coupled_div: f64,
    /// Number of monolithic Jacobi-PCG iterations executed.
    pub pcg_iterations: usize,
    /// Final PCG residual `||r||_inf`.
    pub pcg_residual_inf: f64,
    /// Staggered fluid kinetic energy `0.5 * rho_w * h^3 * (sum_LL a_f u^2 + sum_LA a_f theta_f u^2)`, J.
    pub fluid_kinetic_energy_j: f64,
    /// Total rigid-body kinetic energy `sum_b 0.5 * V_b^T M_b V_b`, J.
    pub body_kinetic_energy_j: f64,
    /// Total coupled kinetic energy `fluid_kinetic_energy_j + body_kinetic_energy_j`, J.
    pub total_kinetic_energy_j: f64,
    /// Change in staggered fluid linear momentum during the pressure projection step, `kg·m/s`.
    pub projection_fluid_delta_momentum: Vec3,
    /// Change in rigid-body linear momentum during the pressure projection step, `kg·m/s`.
    pub projection_body_delta_momentum: Vec3,
    /// Fixed-domain-wall pressure impulse during the pressure projection step, `N·s`.
    pub projection_wall_impulse: Vec3,
    /// Free-surface Dirichlet pressure impulse during the pressure projection step, `N·s`.
    pub projection_surface_impulse: Vec3,
    /// Pore-volume liquid mass redistributed conservatively across body motion, kg.
    pub pore_redistributed_kg: f64,
}

/// Monolithic two-way coupled free-surface water + rigid-body solver (`Batty, Bertails & Bridson 2007`).
#[derive(Clone, Debug)]
pub struct CoupledFreeSurfaceSolver {
    /// Authoritative CLSVOF free-surface liquid grid.
    pub fluid: ClsvofGrid,
    /// Optional static base obstacle mask (domain walls / fixed terrain) beneath moving bodies.
    pub base_mask: Option<SolidMask>,
    /// Dynamic rigid bodies coupled to the fluid.
    pub bodies: Vec<CoupledRigidBody>,
    /// Coupling configuration and control selector.
    pub params: CouplingParams,
    /// Latest per-body consistent cut-cell `6x6` mass-inertia matrices.
    pub mass_matrices: Vec<CutCellMassMatrix>,
    /// Latest per-body sparse coupling Jacobians and wet hydrostatic wrenches.
    pub jacobians: Vec<CouplingJacobian>,
    // Pre-allocated solver scratch buffers (zero allocations inside PCG loop).
    active: Vec<bool>,
    diag: Vec<f64>,
    rhs: Vec<f64>,
    has_dirichlet: Vec<bool>,
    p_kin: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    d: Vec<f64>,
    q_vec: Vec<f64>,
    comp_id: Vec<usize>,
    comp_has_dir: Vec<bool>,
    comp_cells: Vec<Vec<usize>>,
    bfs_queue: VecDeque<usize>,
    cell_j_scratch: Vec<[f64; 6]>,
    cell_j_seen: Vec<usize>,
    cell_j_epoch: usize,
    old_vol_frac: Vec<f64>,
    old_solid: Vec<u8>,
    old_ax: Vec<f64>,
    old_ay: Vec<f64>,
    old_az: Vec<f64>,
    excess_vol: Vec<f64>,
    visited_cells: Vec<bool>,
    body_vel_star: Vec<[f64; 6]>,
    body_vel_next: Vec<[f64; 6]>,
    body_drag_gamma: Vec<f64>,
}

impl CoupledFreeSurfaceSolver {
    /// Creates a new monolithic coupled solver from an existing [`ClsvofGrid`] and dynamic bodies.
    ///
    /// Immediately stamps the bodies onto `fluid.mask` (preserving `base_mask` if provided), computes
    /// consistent cut-cell `6x6` mass matrices, clears any fluid inside solid cells, and resets the
    /// fluid's [`super::MassLedger`] to the initial pore-volume water mass.
    ///
    /// # Errors
    /// Returns [`FluidError`] if any body fails validation, has singular/thin-shell mass, or if
    /// `base_mask` dimensions do not match `fluid.dims`.
    pub fn new(
        mut fluid: ClsvofGrid,
        base_mask: Option<SolidMask>,
        bodies: Vec<CoupledRigidBody>,
        params: CouplingParams,
    ) -> Result<Self, FluidError> {
        if let Some(ref bm) = base_mask
            && bm.dims != fluid.dims
        {
            return Err(FluidError::MaskMismatch("base_mask dimensions do not match fluid.dims".into()));
        }

        let stamp = stamp_coupled_bodies_with_control(
            fluid.dims,
            base_mask.as_ref(),
            &bodies,
            params.slip,
            params.control,
        )?;
        fluid.mask = stamp.mask;
        for c in 0..fluid.dims.cell_count() {
            if fluid.mask.solid[c] != 0 {
                fluid.fill[c] = 0.0;
            }
        }
        zero_closed_face_velocities(&mut fluid);
        let m0 = fluid.liquid_mass_kg();
        fluid.ledger.initial_kg = m0;
        fluid.ledger.current_kg = m0;
        fluid.ledger.redistributed_kg = 0.0;
        fluid.ledger.divergence_account_kg = 0.0;
        fluid.ledger.remainder_kg = 0.0;
        fluid.recompute_level_set();

        let n_cells = fluid.dims.cell_count();
        let u_cnt = fluid.dims.u_count();
        let v_cnt = fluid.dims.v_count();
        let w_cnt = fluid.dims.w_count();
        let k_bodies = bodies.len();
        let jacobians = vec![CouplingJacobian::default(); k_bodies];
        let body_vel_star: Vec<[f64; 6]> =
            bodies.iter().map(CoupledRigidBody::generalised_velocity).collect();

        let mut solver = Self {
            fluid,
            base_mask,
            bodies,
            params,
            mass_matrices: stamp.mass_matrices,
            jacobians,
            active: vec![false; n_cells],
            diag: vec![0.0; n_cells],
            rhs: vec![0.0; n_cells],
            has_dirichlet: vec![false; n_cells],
            p_kin: vec![0.0; n_cells],
            r: vec![0.0; n_cells],
            z: vec![0.0; n_cells],
            d: vec![0.0; n_cells],
            q_vec: vec![0.0; n_cells],
            comp_id: vec![usize::MAX; n_cells],
            comp_has_dir: Vec::new(),
            comp_cells: Vec::new(),
            bfs_queue: VecDeque::new(),
            cell_j_scratch: vec![[0.0; 6]; n_cells],
            cell_j_seen: vec![0; n_cells],
            cell_j_epoch: 0,
            old_vol_frac: vec![1.0; n_cells],
            old_solid: vec![0; n_cells],
            old_ax: vec![1.0; u_cnt],
            old_ay: vec![1.0; v_cnt],
            old_az: vec![1.0; w_cnt],
            excess_vol: vec![0.0; n_cells],
            visited_cells: vec![false; n_cells],
            body_vel_star,
            body_vel_next: vec![[0.0; 6]; k_bodies],
            body_drag_gamma: vec![0.0; k_bodies],
        };
        solver.rebuild_jacobians();
        Ok(solver)
    }

    /// Rebuilds consistent mass matrices and sparse wet boundary-patch Jacobians at current poses.
    ///
    /// # Errors
    /// Returns [`FluidError`] if stamping or `6x6` mass-matrix inversion fails.
    pub fn refresh_geometry(&mut self) -> Result<(), FluidError> {
        let stamp = stamp_coupled_bodies_with_control(
            self.fluid.dims,
            self.base_mask.as_ref(),
            &self.bodies,
            self.params.slip,
            self.params.control,
        )?;
        self.fluid.mask = stamp.mask;
        self.mass_matrices = stamp.mass_matrices;
        self.rebuild_jacobians();
        Ok(())
    }

    /// Rebuilds [`CouplingJacobian`] and hydrostatic `f_ref` for every body at current pose & `phi_ls`.
    pub fn rebuild_jacobians(&mut self) {
        if self.jacobians.len() != self.bodies.len() {
            self.jacobians.resize_with(self.bodies.len(), CouplingJacobian::default);
        }
        self.fluid.reconstruct_plic_planes_now();
        let control = self.params.control;
        let rho_w = self.fluid.params.rho_water;
        let g_vec = self.fluid.params.effective_gravity_vec();
        let ref_point = self.fluid.params.effective_ref_point();

        for (b_idx, body) in self.bodies.iter().enumerate() {
            let jac = &mut self.jacobians[b_idx];
            jac.clear();
            self.cell_j_epoch = self.cell_j_epoch.wrapping_add(1);
            if self.cell_j_epoch == 0 {
                self.cell_j_seen.fill(0);
                self.cell_j_epoch = 1;
            }
            let epoch = self.cell_j_epoch;

            if control == CouplingControl::InconsistentMassMatrixControl {
                accumulate_inconsistent_mac_jacobian(
                    &self.fluid,
                    body,
                    rho_w,
                    g_vec,
                    ref_point,
                    jac,
                    &mut self.cell_j_scratch,
                    &mut self.cell_j_seen,
                    epoch,
                );
            } else {
                accumulate_wet_patch_jacobian(
                    &self.fluid,
                    body,
                    rho_w,
                    g_vec,
                    ref_point,
                    jac,
                    &mut self.cell_j_scratch,
                    &mut self.cell_j_seen,
                    epoch,
                );
            }

            // Collect unique rows in deterministic cell order.
            for c in 0..self.fluid.dims.cell_count() {
                if self.cell_j_seen[c] == epoch {
                    let row = self.cell_j_scratch[c];
                    if row.iter().any(|&v| v != 0.0) {
                        jac.entries.push((c, row));
                    }
                }
            }
        }
    }

    /// Computes `(fluid_ke_j, body_ke_j, total_ke_j)` using the exact staggered MAC inner product
    /// (`a_f` on L-L faces, `a_f * theta_f` on L-A faces) and `0.5 * V_b^T M_b V_b`.
    #[must_use]
    pub fn total_kinetic_energy(&self) -> (f64, f64, f64) {
        let fluid_ke = self.staggered_fluid_kinetic_energy();
        let mut body_ke = 0.0_f64;
        for (body, mass) in self.bodies.iter().zip(self.mass_matrices.iter()) {
            let v = body.generalised_velocity();
            body_ke += mass.kinetic_energy(&v);
        }
        (fluid_ke, body_ke, fluid_ke + body_ke)
    }

    /// Computes staggered fluid kinetic energy `0.5 * rho_w * h^3 * (sum_LL a_f u^2 + sum_LA a_f theta_f u^2)`.
    #[must_use]
    pub fn staggered_fluid_kinetic_energy(&self) -> f64 {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let rho_w = self.fluid.params.rho_water;
        let theta_min = self.fluid.params.theta_min;
        let cell_vol = dims.h * dims.h * dims.h;
        let mut sum = 0.0_f64;

        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let idx = dims.u_idx(i, j, k);
                    let a = self.fluid.mask.ax[idx];
                    if a <= 0.0 {
                        continue;
                    }
                    let c_l = dims.cell_idx(i - 1, j, k);
                    let c_r = dims.cell_idx(i, j, k);
                    let w = face_ke_weight(&self.fluid, c_l, c_r, a, theta_min);
                    if w > 0.0 {
                        let u = self.fluid.u[idx];
                        sum += w * u * u;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let idx = dims.v_idx(i, j, k);
                    let a = self.fluid.mask.ay[idx];
                    if a <= 0.0 {
                        continue;
                    }
                    let c_l = dims.cell_idx(i, j - 1, k);
                    let c_r = dims.cell_idx(i, j, k);
                    let w = face_ke_weight(&self.fluid, c_l, c_r, a, theta_min);
                    if w > 0.0 {
                        let v = self.fluid.v[idx];
                        sum += w * v * v;
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = dims.w_idx(i, j, k);
                    let a = self.fluid.mask.az[idx];
                    if a <= 0.0 {
                        continue;
                    }
                    let c_l = dims.cell_idx(i, j, k - 1);
                    let c_r = dims.cell_idx(i, j, k);
                    let w = face_ke_weight(&self.fluid, c_l, c_r, a, theta_min);
                    if w > 0.0 {
                        let w_vel = self.fluid.w[idx];
                        sum += w * w_vel * w_vel;
                    }
                }
            }
        }
        0.5 * rho_w * cell_vol * sum
    }

    /// Computes total staggered fluid linear momentum `rho_w * h^3 * (sum_f w_f u_f)`, `kg·m/s`.
    #[must_use]
    pub fn staggered_fluid_momentum(&self) -> Vec3 {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let rho_w = self.fluid.params.rho_water;
        let theta_min = self.fluid.params.theta_min;
        let cell_vol = dims.h * dims.h * dims.h;

        let mut px = 0.0_f64;
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let idx = dims.u_idx(i, j, k);
                    let a = self.fluid.mask.ax[idx];
                    if a <= 0.0 {
                        continue;
                    }
                    let c_l = dims.cell_idx(i - 1, j, k);
                    let c_r = dims.cell_idx(i, j, k);
                    let w = face_ke_weight(&self.fluid, c_l, c_r, a, theta_min);
                    px += w * self.fluid.u[idx];
                }
            }
        }
        let mut py = 0.0_f64;
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let idx = dims.v_idx(i, j, k);
                    let a = self.fluid.mask.ay[idx];
                    if a <= 0.0 {
                        continue;
                    }
                    let c_l = dims.cell_idx(i, j - 1, k);
                    let c_r = dims.cell_idx(i, j, k);
                    let w = face_ke_weight(&self.fluid, c_l, c_r, a, theta_min);
                    py += w * self.fluid.v[idx];
                }
            }
        }
        let mut pz = 0.0_f64;
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = dims.w_idx(i, j, k);
                    let a = self.fluid.mask.az[idx];
                    if a <= 0.0 {
                        continue;
                    }
                    let c_l = dims.cell_idx(i, j, k - 1);
                    let c_r = dims.cell_idx(i, j, k);
                    let w = face_ke_weight(&self.fluid, c_l, c_r, a, theta_min);
                    pz += w * self.fluid.w[idx];
                }
            }
        }
        Vec3::new(px, py, pz) * (rho_w * cell_vol)
    }

    /// Computes total rigid-body linear momentum `sum_b m_b (v_b + omega_b × r_cm)`, `kg·m/s`.
    #[must_use]
    pub fn total_body_momentum(&self) -> Vec3 {
        let mut total = Vec3::ZERO;
        for (body, mass) in self.bodies.iter().zip(self.mass_matrices.iter()) {
            let mv = mass.mul(&body.generalised_velocity());
            total = total + Vec3::new(mv[0], mv[1], mv[2]);
        }
        total
    }

    /// Evaluates the matrix-free monolithic coupled operator `out = A_coupled * x` on active liquid
    /// cells without heap allocation.
    pub fn apply_coupled_operator(&self, x: &[f64], out: &mut [f64]) {
        apply_coupled_op_slices(
            &self.fluid,
            &self.mass_matrices,
            &self.jacobians,
            &self.active,
            &self.diag,
            self.params.control,
            x,
            out,
        );
    }

    /// Prepares the active liquid mask, `A_fluid` diagonal, Dirichlet BCs, and coupled rank-6
    /// Jacobi preconditioner diagonal for `dt`. Useful for both [`Self::step`] and operator tests.
    pub fn prepare_coupled_system(&mut self, dt: f64) -> usize {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let h = dims.h;
        let g_vec = self.fluid.params.effective_gravity_vec();
        let ref_point = self.fluid.params.effective_ref_point();
        let theta_min = self.fluid.params.theta_min;
        let control = self.params.control;
        let inv_dt_h = 1.0 / (dt * h);

        self.active.fill(false);
        self.diag.fill(0.0);
        self.rhs.fill(0.0);
        self.has_dirichlet.fill(false);

        let mut active_count = 0usize;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = dims.cell_idx(i, j, k);
                    if !self.fluid.is_liquid_cell(c) {
                        self.p_kin[c] = 0.0;
                        continue;
                    }
                    self.active[c] = true;
                    active_count += 1;

                    let phi_c = self.fluid.phi_ls[c];
                    let x_c = dims.cell_centre(i, j, k);
                    let mut d_sum = 0.0_f64;
                    let mut dir_rhs = 0.0_f64;

                    let mut check_nb = |open: f64, nb_idx: usize, x_nb: Vec3| {
                        if open <= 0.0 || self.fluid.mask.solid[nb_idx] != 0 {
                            return;
                        }
                        let phi_nb = self.fluid.phi_ls[nb_idx];
                        if phi_nb < 0.0 {
                            d_sum += open;
                        } else {
                            let abs_l = phi_c.abs();
                            let abs_a = phi_nb.abs();
                            let theta = (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0);
                            let w = open / theta;
                            d_sum += w;
                            self.has_dirichlet[c] = true;
                            let x_gamma = x_c + (x_nb - x_c) * theta;
                            let p_gamma_kin = -g_vec.dot(x_gamma - ref_point);
                            dir_rhs += w * p_gamma_kin;
                        }
                    };

                    if i > 0 {
                        check_nb(
                            self.fluid.mask.ax[dims.u_idx(i, j, k)],
                            dims.cell_idx(i - 1, j, k),
                            Vec3::new(x_c.x - h, x_c.y, x_c.z),
                        );
                    }
                    if i + 1 < nx {
                        check_nb(
                            self.fluid.mask.ax[dims.u_idx(i + 1, j, k)],
                            dims.cell_idx(i + 1, j, k),
                            Vec3::new(x_c.x + h, x_c.y, x_c.z),
                        );
                    }
                    if j > 0 {
                        check_nb(
                            self.fluid.mask.ay[dims.v_idx(i, j, k)],
                            dims.cell_idx(i, j - 1, k),
                            Vec3::new(x_c.x, x_c.y - h, x_c.z),
                        );
                    }
                    if j + 1 < ny {
                        check_nb(
                            self.fluid.mask.ay[dims.v_idx(i, j + 1, k)],
                            dims.cell_idx(i, j + 1, k),
                            Vec3::new(x_c.x, x_c.y + h, x_c.z),
                        );
                    }
                    if k > 0 {
                        check_nb(
                            self.fluid.mask.az[dims.w_idx(i, j, k)],
                            dims.cell_idx(i, j, k - 1),
                            Vec3::new(x_c.x, x_c.y, x_c.z - h),
                        );
                    }
                    if k + 1 < nz {
                        check_nb(
                            self.fluid.mask.az[dims.w_idx(i, j, k + 1)],
                            dims.cell_idx(i, j, k + 1),
                            Vec3::new(x_c.x, x_c.y, x_c.z + h),
                        );
                    }

                    self.diag[c] = d_sum;
                    let d_fluid_u = aperture_fluid_flux_div(&self.fluid, i, j, k);
                    self.rhs[c] = -inv_dt_h * d_fluid_u + dir_rhs;
                }
            }
        }

        // Accumulate rigid-body RHS flux `-(1/(dt*h)) * J_b V_b*` while keeping `self.diag` as
        // the pure `A_fluid` diagonal (the rank-6 Jacobi diagonal is built in `self.excess_vol`).
        if control != CouplingControl::SkipCouplingControl {
            for (b_idx, jac) in self.jacobians.iter().enumerate() {
                let v_star = if control == CouplingControl::OneWayExplicitControl {
                    self.bodies[b_idx].generalised_velocity()
                } else {
                    self.body_vel_star[b_idx]
                };
                for &(cell, row) in &jac.entries {
                    if self.active[cell] {
                        let flux = dot6(&row, &v_star);
                        self.rhs[cell] -= inv_dt_h * flux;
                    }
                }
            }
        }

        // Identify enclosed liquid components (no Dirichlet free-surface face) for nullspace projection.
        self.identify_enclosed_components();
        active_count
    }

    /// Advances the coupled free-surface water + rigid-body system by one time step `dt`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `dt` violates CFL / diffusion stability or if pose-updated mass
    /// matrices become singular.
    pub fn step(&mut self, dt: f64) -> Result<CoupledStepReport, FluidError> {
        let courant = self.check_coupled_cfl(dt)?;
        self.fluid.check_diffusion_cfl(dt)?;

        // 1. Rebuild consistent cut-cell mass matrices and wet boundary-patch Jacobians at pose n.
        // Stamp updated mask and mass matrices at pose n+1 before pore reconciliation;
        // Jacobians are rebuilt afterwards once reconciled `fill` and `phi_ls` are final.
        let stamp = stamp_coupled_bodies_with_control(
            self.fluid.dims,
            self.base_mask.as_ref(),
            &self.bodies,
            self.params.slip,
            self.params.control,
        )?;
        self.fluid.mask = stamp.mask;
        self.mass_matrices = stamp.mass_matrices;

        // 2. Fluid momentum advection + viscosity (and tangential no-slip drag if CouplingSlip::NoSlip).
        if self.params.advect_fluid_momentum {
            self.fluid.extrapolate_velocity_into_air_band(2);
            self.fluid.advect_diffuse_momentum_step(dt);
            zero_closed_face_velocities(&mut self.fluid);
        }

        // 3. Unconstrained rigid-body velocity predictor V_b*.
        self.compute_body_predictors(dt);

        if self.params.slip == CouplingSlip::NoSlip && self.params.advect_fluid_momentum {
            self.apply_noslip_tangential_drag(dt);
        }

        // Record pre-projection momenta for exact impulse ledger.
        let fluid_p_before = self.staggered_fluid_momentum();
        let body_p_before = if self.params.control == CouplingControl::OneWayExplicitControl {
            self.total_body_momentum()
        } else {
            self.total_body_momentum_from(&self.body_vel_star)
        };

        // 4. Prepare & solve monolithic coupled SPD system (zero allocation inside PCG loop).
        let active_count = self.prepare_coupled_system(dt);
        let (pcg_iterations, pcg_residual_inf) = self.solve_coupled_pcg(active_count);

        // 5. Simultaneous update of rigid-body velocities and fluid face velocities.
        self.apply_velocity_updates(dt);

        let fluid_p_after = self.staggered_fluid_momentum();
        let body_p_after = self.total_body_momentum();
        let (wall_impulse, surface_impulse) = self.compute_projection_impulses(dt);

        let max_coupled_div = self.compute_coupled_divergence();
        let (fluid_ke, body_ke, total_ke) = self.total_kinetic_energy();

        // 6. Advance CLSVOF fill and rigid-body poses conservatively, then rebuild level set & Jacobians.
        let mut pore_redistributed_kg = 0.0_f64;
        if self.params.advance_poses_and_vof {
            let _ = self.check_coupled_cfl(dt)?;
            self.fluid.extrapolate_velocity_into_air_band(2);
            zero_closed_face_velocities(&mut self.fluid);
            self.advect_pore_vof_conservative(dt);
            pore_redistributed_kg = self.advance_bodies_and_reconcile_pores(dt)?;
        }
        self.fluid.step_count += 1;

        let (_, potential_energy_j) = self.fluid.kinetic_and_potential_energy();
        let fluid_report = FreeSurfaceStepReport {
            step_index: self.fluid.step_count,
            courant,
            pressure: super::pressure::PressureStats {
                iterations: pcg_iterations,
                residual_inf: pcg_residual_inf,
            },
            max_div_liquid: max_coupled_div,
            max_speed: self.fluid.max_speed(),
            kinetic_energy_j: fluid_ke,
            potential_energy_j,
            ledger: self.fluid.ledger,
        };

        Ok(CoupledStepReport {
            fluid_report,
            max_coupled_div,
            pcg_iterations,
            pcg_residual_inf,
            fluid_kinetic_energy_j: fluid_ke,
            body_kinetic_energy_j: body_ke,
            total_kinetic_energy_j: total_ke,
            projection_fluid_delta_momentum: fluid_p_after - fluid_p_before,
            projection_body_delta_momentum: body_p_after - body_p_before,
            projection_wall_impulse: wall_impulse,
            projection_surface_impulse: surface_impulse,
            pore_redistributed_kg,
        })
    }

    /// Checks directional Courant limit across both fluid faces and rigid-body surface velocities.
    fn check_coupled_cfl(&self, dt: f64) -> Result<f64, FluidError> {
        let mut cfl = self.fluid.check_cfl(dt)?;
        let inv_h = 1.0 / self.fluid.dims.h;
        for body in &self.bodies {
            let r = body.world_bounding_half_extents().length();
            let v_max = body.velocity.length() + body.angular_velocity.length() * r;
            let body_cfl = dt * v_max * inv_h;
            cfl = nan_max(cfl, body_cfl);
        }
        if cfl >= MAX_DIRECTIONAL_COURANT {
            return Err(FluidError::CflExceeded { courant: cfl, limit: MAX_DIRECTIONAL_COURANT });
        }
        Ok(cfl)
    }

    /// Computes unconstrained body velocity predictors `V_b*` from gravity, hydrostatic `F_ref`,
    /// gyroscopic term, and optional linear/angular damping.
    fn compute_body_predictors(&mut self, dt: f64) {
        let g_vec = self.fluid.params.effective_gravity_vec();
        let control = self.params.control;
        let density_scale = if control == CouplingControl::DensityPlus10PctControl { 1.1 } else { 1.0 };
        self.body_vel_star.resize(self.bodies.len(), [0.0; 6]);
        self.body_vel_next.resize(self.bodies.len(), [0.0; 6]);

        for (b_idx, ((body, mass), jac)) in
            self.bodies.iter().zip(self.mass_matrices.iter()).zip(self.jacobians.iter()).enumerate()
        {
            let v_n = body.generalised_velocity();
            let f_ref = if control == CouplingControl::SkipCouplingControl { [0.0; 6] } else { jac.f_ref };
            let mut inv_m_f = mass.inv_mul(&f_ref);
            if density_scale != 1.0 {
                for val in &mut inv_m_f {
                    *val /= density_scale;
                }
            }
            let mut gyro = [0.0_f64; 6];
            if self.params.include_gyroscopic {
                let omega = body.angular_velocity;
                let i_mat = &mass.inertia_tensor;
                let iw = Vec3::new(
                    i_mat[0][0] * omega.x + i_mat[0][1] * omega.y + i_mat[0][2] * omega.z,
                    i_mat[1][0] * omega.x + i_mat[1][1] * omega.y + i_mat[1][2] * omega.z,
                    i_mat[2][0] * omega.x + i_mat[2][1] * omega.y + i_mat[2][2] * omega.z,
                );
                let cross = omega.cross(iw);
                let r_cm = mass.centre_of_mass - body.position;
                let cent = omega.cross(omega.cross(r_cm)) * mass.mass_kg;
                let t_gyro = [cent.x, cent.y, cent.z, cross.x, cross.y, cross.z];
                gyro = mass.inv_mul(&t_gyro);
                if density_scale != 1.0 {
                    for val in &mut gyro {
                        *val /= density_scale;
                    }
                }
            }

            let mut v_star = [
                v_n[0] + dt * (g_vec.x + inv_m_f[0] - gyro[0]),
                v_n[1] + dt * (g_vec.y + inv_m_f[1] - gyro[1]),
                v_n[2] + dt * (g_vec.z + inv_m_f[2] - gyro[2]),
                v_n[3] + dt * (inv_m_f[3] - gyro[3]),
                v_n[4] + dt * (inv_m_f[4] - gyro[4]),
                v_n[5] + dt * (inv_m_f[5] - gyro[5]),
            ];
            if body.linear_damping > 0.0 {
                let damp = (-body.linear_damping * dt).exp();
                v_star[0] *= damp;
                v_star[1] *= damp;
                v_star[2] *= damp;
            }
            if body.angular_damping > 0.0 {
                let damp = (-body.angular_damping * dt).exp();
                v_star[3] *= damp;
                v_star[4] *= damp;
                v_star[5] *= damp;
            }
            self.body_vel_star[b_idx] = v_star;
        }
    }

    /// Applies isotropic, momentum- and energy-consistent tangential viscous drag across `u`,
    /// `v`, and `w` faces adjacent to dynamic body cells when `CouplingSlip::NoSlip` is enabled.
    fn apply_noslip_tangential_drag(&mut self, dt: f64) {
        let nu = self.fluid.params.nu;
        let k_bodies = self.bodies.len();
        if nu <= 0.0 || k_bodies == 0 {
            return;
        }
        let dims = self.fluid.dims;
        let h = dims.h;
        let rho_w = self.fluid.params.rho_water;
        let theta_min = self.fluid.params.theta_min;
        let cell_vol = h * h * h;
        let alpha = (nu * dt / (h * h)).clamp(0.0, 0.25);
        let base_solid = self.base_mask.as_ref().map(|bm| bm.solid.as_slice());

        // Pass 1 (Jacobi reduced-mass bound): accumulate `sum_f m_f (c_f^T M_b^{-1} c_f)` per body
        // so `gamma_b = alpha / (1 + weight_sum_b)` guarantees unconditional KE monotonicity and
        // order-independent X/Y/Z isotropy.
        self.body_drag_gamma.resize(k_bodies, 0.0);
        self.body_drag_gamma.fill(0.0);
        {
            let mask = &self.fluid.mask;
            let phi_ls = &self.fluid.phi_ls;
            let bodies = &self.bodies;
            let masses = &self.mass_matrices;
            let gamma_acc = &mut self.body_drag_gamma;
            visit_noslip_faces_mut(
                dims,
                mask,
                phi_ls,
                base_solid,
                theta_min,
                &mut self.fluid.u,
                &mut self.fluid.v,
                &mut self.fluid.w,
                |axis, _u_face, pos, w_ke| {
                    let (b_idx, c_vec) = nearest_body_drag_dir(bodies, pos, axis);
                    let m_f = rho_w * cell_vol * w_ke;
                    let inv_m_c = masses[b_idx].inv_mul(&c_vec);
                    gamma_acc[b_idx] += m_f * dot6(&c_vec, &inv_m_c);
                },
            );
        }
        for g in &mut self.body_drag_gamma {
            *g = alpha / (1.0 + *g);
        }

        // Pass 2: apply synchronous tangential drag on fluid faces and accumulate opposite wrenches.
        self.body_vel_next.resize(k_bodies, [0.0; 6]);
        self.body_vel_next.fill([0.0; 6]);
        {
            let mask = &self.fluid.mask;
            let phi_ls = &self.fluid.phi_ls;
            let bodies = &self.bodies;
            let vel_star = &self.body_vel_star;
            let gamma_b = &self.body_drag_gamma;
            let wrenches = &mut self.body_vel_next;
            visit_noslip_faces_mut(
                dims,
                mask,
                phi_ls,
                base_solid,
                theta_min,
                &mut self.fluid.u,
                &mut self.fluid.v,
                &mut self.fluid.w,
                |axis, u_face, pos, w_ke| {
                    let (b_idx, c_vec) = nearest_body_drag_dir(bodies, pos, axis);
                    let u_body = dot6(&c_vec, &vel_star[b_idx]);
                    let du = gamma_b[b_idx] * (u_body - *u_face);
                    *u_face += du;
                    let impulse = -(rho_w * cell_vol * w_ke) * du;
                    for m in 0..6 {
                        wrenches[b_idx][m] += impulse * c_vec[m];
                    }
                },
            );
        }

        for b_idx in 0..k_bodies {
            let dv = self.mass_matrices[b_idx].inv_mul(&self.body_vel_next[b_idx]);
            for m in 0..6 {
                self.body_vel_star[b_idx][m] += dv[m];
            }
        }
    }

    fn total_body_momentum_from(&self, vels: &[[f64; 6]]) -> Vec3 {
        let mut total = Vec3::ZERO;
        for (vel, mass) in vels.iter().zip(self.mass_matrices.iter()) {
            let mv = mass.mul(vel);
            total = total + Vec3::new(mv[0], mv[1], mv[2]);
        }
        total
    }

    fn identify_enclosed_components(&mut self) {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let n_cells = dims.cell_count();
        self.comp_id.fill(usize::MAX);
        self.comp_has_dir.clear();
        for list in &mut self.comp_cells {
            list.clear();
        }
        self.bfs_queue.clear();
        let mut cid = 0usize;

        for c0 in 0..n_cells {
            if !self.active[c0] || self.comp_id[c0] != usize::MAX {
                continue;
            }
            if cid >= self.comp_cells.len() {
                self.comp_cells.push(Vec::new());
            }
            let mut any_dir = false;
            self.comp_id[c0] = cid;
            self.bfs_queue.push_back(c0);
            while let Some(c) = self.bfs_queue.pop_front() {
                self.comp_cells[cid].push(c);
                any_dir |= self.has_dirichlet[c];
                let i = c % nx;
                let j = (c / nx) % ny;
                let k = c / (nx * ny);
                let nbs = [
                    (i > 0 && self.fluid.mask.ax[dims.u_idx(i, j, k)] > 0.0)
                        .then(|| dims.cell_idx(i - 1, j, k)),
                    (i + 1 < nx && self.fluid.mask.ax[dims.u_idx(i + 1, j, k)] > 0.0)
                        .then(|| dims.cell_idx(i + 1, j, k)),
                    (j > 0 && self.fluid.mask.ay[dims.v_idx(i, j, k)] > 0.0)
                        .then(|| dims.cell_idx(i, j - 1, k)),
                    (j + 1 < ny && self.fluid.mask.ay[dims.v_idx(i, j + 1, k)] > 0.0)
                        .then(|| dims.cell_idx(i, j + 1, k)),
                    (k > 0 && self.fluid.mask.az[dims.w_idx(i, j, k)] > 0.0)
                        .then(|| dims.cell_idx(i, j, k - 1)),
                    (k + 1 < nz && self.fluid.mask.az[dims.w_idx(i, j, k + 1)] > 0.0)
                        .then(|| dims.cell_idx(i, j, k + 1)),
                ];
                for nb in nbs.into_iter().flatten() {
                    if self.active[nb] && self.comp_id[nb] == usize::MAX {
                        self.comp_id[nb] = cid;
                        self.bfs_queue.push_back(nb);
                    }
                }
            }
            self.comp_has_dir.push(any_dir);
            cid += 1;
        }
    }

    /// Matrix-free Jacobi-preconditioned Conjugate Gradient solver with ZERO heap allocation inside
    /// the PCG loop.
    fn solve_coupled_pcg(&mut self, active_count: usize) -> (usize, f64) {
        if active_count == 0 {
            return (0, 0.0);
        }
        let n_cells = self.fluid.dims.cell_count();
        let h = self.fluid.dims.h;

        // Build Jacobi preconditioner diagonal (fluid diagonal + rank-6 body diagonal) in `excess_vol`
        // (reused as pre-allocated `diag_precond` scratch, zero heap allocs).
        self.excess_vol.copy_from_slice(&self.diag);
        let control = self.params.control;
        if control != CouplingControl::SkipCouplingControl
            && control != CouplingControl::OneWayExplicitControl
        {
            let scale = self.fluid.params.rho_water / h;
            let density_scale = if control == CouplingControl::DensityPlus10PctControl { 1.1 } else { 1.0 };
            for (jac, mass) in self.jacobians.iter().zip(self.mass_matrices.iter()) {
                for &(cell, row) in &jac.entries {
                    if self.active[cell] {
                        let w = mass.inv_mul(&row);
                        self.excess_vol[cell] += scale * dot6(&row, &w) / density_scale;
                    }
                }
            }
        }

        // Project out enclosed nullspace means on RHS.
        for (cid, &has_dir) in self.comp_has_dir.iter().enumerate() {
            if !has_dir {
                let cells = &self.comp_cells[cid];
                if !cells.is_empty() {
                    let mean = cells.iter().map(|&c| self.rhs[c]).sum::<f64>() / cells.len() as f64;
                    for &c in cells {
                        self.rhs[c] -= mean;
                    }
                }
            }
        }

        // Start from zero guess for deterministic machine-precision convergence on light bodies.
        self.p_kin.fill(0.0);
        self.r.copy_from_slice(&self.rhs);
        for c in 0..n_cells {
            if !self.active[c] {
                self.r[c] = 0.0;
            }
        }

        let rhs_scale = self.r.iter().map(|v| v.abs()).fold(1.0_f64, nan_max);
        let tol_eff =
            (self.fluid.params.pressure_tol * rhs_scale).min(self.fluid.params.pressure_tol).max(1e-15);

        let mut res_inf = 0.0_f64;
        for c in 0..n_cells {
            if self.active[c] {
                res_inf = nan_max(res_inf, self.r[c].abs());
            }
        }
        if res_inf <= tol_eff {
            return (0, res_inf);
        }

        for c in 0..n_cells {
            self.z[c] = if self.active[c] && self.excess_vol[c] > 1e-30 {
                self.r[c] / self.excess_vol[c]
            } else {
                0.0
            };
        }
        // Remove enclosed means on z (borrow check friendly via inline loop).
        for (cid, &has_dir) in self.comp_has_dir.iter().enumerate() {
            if !has_dir {
                let cells = &self.comp_cells[cid];
                if !cells.is_empty() {
                    let mean = cells.iter().map(|&c| self.z[c]).sum::<f64>() / cells.len() as f64;
                    for &c in cells {
                        self.z[c] -= mean;
                    }
                }
            }
        }
        self.d.copy_from_slice(&self.z);

        let mut rz = 0.0_f64;
        for c in 0..n_cells {
            rz += self.r[c] * self.z[c];
        }

        let mut iters = 0usize;
        let max_iters = self.fluid.params.pressure_max_iters;

        for iter in 1..=max_iters {
            if rz.abs() <= 1e-300 {
                break;
            }
            // Matrix-free operator apply using `self.d` -> `self.q_vec` (zero heap allocation).
            apply_coupled_op_slices(
                &self.fluid,
                &self.mass_matrices,
                &self.jacobians,
                &self.active,
                &self.diag,
                self.params.control,
                &self.d,
                &mut self.q_vec,
            );
            let mut dq = 0.0_f64;
            for c in 0..n_cells {
                dq += self.d[c] * self.q_vec[c];
            }
            if dq <= 1e-300 {
                break;
            }
            let alpha = rz / dq;
            for c in 0..n_cells {
                if self.active[c] {
                    self.p_kin[c] += alpha * self.d[c];
                    self.r[c] -= alpha * self.q_vec[c];
                }
            }
            for (cid, &has_dir) in self.comp_has_dir.iter().enumerate() {
                if !has_dir {
                    let cells = &self.comp_cells[cid];
                    if !cells.is_empty() {
                        let mean = cells.iter().map(|&c| self.r[c]).sum::<f64>() / cells.len() as f64;
                        for &c in cells {
                            self.r[c] -= mean;
                        }
                    }
                }
            }
            iters = iter;
            res_inf = 0.0_f64;
            for c in 0..n_cells {
                if self.active[c] {
                    res_inf = nan_max(res_inf, self.r[c].abs());
                }
            }
            if res_inf <= tol_eff {
                break;
            }
            for c in 0..n_cells {
                self.z[c] = if self.active[c] && self.excess_vol[c] > 1e-30 {
                    self.r[c] / self.excess_vol[c]
                } else {
                    0.0
                };
            }
            for (cid, &has_dir) in self.comp_has_dir.iter().enumerate() {
                if !has_dir {
                    let cells = &self.comp_cells[cid];
                    if !cells.is_empty() {
                        let mean = cells.iter().map(|&c| self.z[c]).sum::<f64>() / cells.len() as f64;
                        for &c in cells {
                            self.z[c] -= mean;
                        }
                    }
                }
            }
            let mut rz_next = 0.0_f64;
            for c in 0..n_cells {
                rz_next += self.r[c] * self.z[c];
            }
            if rz_next.abs() <= 1e-300 {
                break;
            }
            let beta = rz_next / rz;
            for c in 0..n_cells {
                if self.active[c] {
                    self.d[c] = self.z[c] + beta * self.d[c];
                }
            }
            rz = rz_next;
        }

        for (cid, &has_dir) in self.comp_has_dir.iter().enumerate() {
            if !has_dir {
                let cells = &self.comp_cells[cid];
                if !cells.is_empty() {
                    let mean = cells.iter().map(|&c| self.p_kin[c]).sum::<f64>() / cells.len() as f64;
                    for &c in cells {
                        self.p_kin[c] -= mean;
                    }
                }
            }
        }
        self.fluid.p_prime.copy_from_slice(&self.p_kin);
        (iters, res_inf)
    }

    fn apply_velocity_updates(&mut self, dt: f64) {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let h = dims.h;
        let dt_over_h = dt / h;
        let rho_w = self.fluid.params.rho_water;
        let g_vec = self.fluid.params.effective_gravity_vec();
        let ref_point = self.fluid.params.effective_ref_point();
        let theta_min = self.fluid.params.theta_min;
        let control = self.params.control;

        // 1. Update rigid-body velocities: V_b^{n+1} = V_b* + (dt * rho_w) * M_b^{-1} (J_b^T p_kin).
        let density_scale = if control == CouplingControl::DensityPlus10PctControl { 1.1 } else { 1.0 };
        for (b_idx, ((body, mass), jac)) in
            self.bodies.iter_mut().zip(self.mass_matrices.iter()).zip(self.jacobians.iter()).enumerate()
        {
            let mut v_next = self.body_vel_star[b_idx];
            if control != CouplingControl::SkipCouplingControl {
                let jtp = jac.transpose_mul(&self.p_kin);
                let dv = mass.inv_mul(&jtp);
                let factor = dt * rho_w / density_scale;
                for m in 0..6 {
                    v_next[m] += factor * dv[m];
                }
            }
            self.body_vel_next[b_idx] = v_next;
            body.set_generalised_velocity(v_next);
        }

        // 2. Update fluid face velocities.
        let project_face = |vel: f64, c_l: usize, c_r: usize, x_l: Vec3, x_r: Vec3| -> f64 {
            let act_l = self.active[c_l];
            let act_r = self.active[c_r];
            match (act_l, act_r) {
                (true, true) => vel - dt_over_h * (self.p_kin[c_r] - self.p_kin[c_l]),
                (true, false) => {
                    let abs_l = self.fluid.phi_ls[c_l].abs();
                    let abs_a = self.fluid.phi_ls[c_r].abs();
                    let theta = (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0);
                    let x_gamma = x_l + (x_r - x_l) * theta;
                    let p_gamma_kin = -g_vec.dot(x_gamma - ref_point);
                    vel - (dt_over_h / theta) * (p_gamma_kin - self.p_kin[c_l])
                }
                (false, true) => {
                    let abs_l = self.fluid.phi_ls[c_r].abs();
                    let abs_a = self.fluid.phi_ls[c_l].abs();
                    let theta = (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0);
                    let x_gamma = x_r + (x_l - x_r) * theta;
                    let p_gamma_kin = -g_vec.dot(x_gamma - ref_point);
                    vel - (dt_over_h / theta) * (self.p_kin[c_r] - p_gamma_kin)
                }
                (false, false) => 0.0,
            }
        };

        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let idx = dims.u_idx(i, j, k);
                    if self.fluid.mask.ax[idx] <= 0.0 {
                        self.fluid.u[idx] = 0.0;
                        continue;
                    }
                    self.fluid.u[idx] = project_face(
                        self.fluid.u[idx],
                        dims.cell_idx(i - 1, j, k),
                        dims.cell_idx(i, j, k),
                        dims.cell_centre(i - 1, j, k),
                        dims.cell_centre(i, j, k),
                    );
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let idx = dims.v_idx(i, j, k);
                    if self.fluid.mask.ay[idx] <= 0.0 {
                        self.fluid.v[idx] = 0.0;
                        continue;
                    }
                    self.fluid.v[idx] = project_face(
                        self.fluid.v[idx],
                        dims.cell_idx(i, j - 1, k),
                        dims.cell_idx(i, j, k),
                        dims.cell_centre(i, j - 1, k),
                        dims.cell_centre(i, j, k),
                    );
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = dims.w_idx(i, j, k);
                    if self.fluid.mask.az[idx] <= 0.0 {
                        self.fluid.w[idx] = 0.0;
                        continue;
                    }
                    self.fluid.w[idx] = project_face(
                        self.fluid.w[idx],
                        dims.cell_idx(i, j, k - 1),
                        dims.cell_idx(i, j, k),
                        dims.cell_centre(i, j, k - 1),
                        dims.cell_centre(i, j, k),
                    );
                }
            }
        }
    }

    /// Computes exact fixed-wall and free-surface Dirichlet pressure impulses during the pressure
    /// projection step (`N·s`).
    fn compute_projection_impulses(&self, dt: f64) -> (Vec3, Vec3) {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let h = dims.h;
        let dt_rho_h2 = dt * self.fluid.params.rho_water * h * h;
        let g_vec = self.fluid.params.effective_gravity_vec();
        let ref_point = self.fluid.params.effective_ref_point();
        let theta_min = self.fluid.params.theta_min;

        let mut i_wall = Vec3::ZERO;
        let mut i_surf = Vec3::ZERO;

        let is_base_solid = |c: usize| -> bool { self.base_mask.as_ref().is_some_and(|bm| bm.solid[c] != 0) };

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = dims.cell_idx(i, j, k);
                    if !self.active[c] {
                        continue;
                    }
                    let pc = self.p_kin[c];
                    let x_c = dims.cell_centre(i, j, k);

                    // X- boundaries (domain walls or base static obstacles).
                    if i == 0 || is_base_solid(dims.cell_idx(i - 1, j, k)) {
                        i_wall.x += dt_rho_h2 * pc;
                    } else {
                        let nb = dims.cell_idx(i - 1, j, k);
                        let a = self.fluid.mask.ax[dims.u_idx(i, j, k)];
                        if a > 0.0 && self.fluid.mask.solid[nb] == 0 && !self.active[nb] {
                            let theta = (self.fluid.phi_ls[c].abs()
                                / (self.fluid.phi_ls[c].abs() + self.fluid.phi_ls[nb].abs()).max(1e-30))
                            .clamp(theta_min, 1.0);
                            let x_g = x_c + Vec3::new(-h * theta, 0.0, 0.0);
                            i_surf.x += dt_rho_h2 * a * (-g_vec.dot(x_g - ref_point));
                        }
                    }
                    if i + 1 == nx || is_base_solid(dims.cell_idx(i + 1, j, k)) {
                        i_wall.x -= dt_rho_h2 * pc;
                    } else {
                        let nb = dims.cell_idx(i + 1, j, k);
                        let a = self.fluid.mask.ax[dims.u_idx(i + 1, j, k)];
                        if a > 0.0 && self.fluid.mask.solid[nb] == 0 && !self.active[nb] {
                            let theta = (self.fluid.phi_ls[c].abs()
                                / (self.fluid.phi_ls[c].abs() + self.fluid.phi_ls[nb].abs()).max(1e-30))
                            .clamp(theta_min, 1.0);
                            let x_g = x_c + Vec3::new(h * theta, 0.0, 0.0);
                            i_surf.x -= dt_rho_h2 * a * (-g_vec.dot(x_g - ref_point));
                        }
                    }

                    // Y boundaries.
                    if j == 0 || is_base_solid(dims.cell_idx(i, j - 1, k)) {
                        i_wall.y += dt_rho_h2 * pc;
                    } else {
                        let nb = dims.cell_idx(i, j - 1, k);
                        let a = self.fluid.mask.ay[dims.v_idx(i, j, k)];
                        if a > 0.0 && self.fluid.mask.solid[nb] == 0 && !self.active[nb] {
                            let theta = (self.fluid.phi_ls[c].abs()
                                / (self.fluid.phi_ls[c].abs() + self.fluid.phi_ls[nb].abs()).max(1e-30))
                            .clamp(theta_min, 1.0);
                            let x_g = x_c + Vec3::new(0.0, -h * theta, 0.0);
                            i_surf.y += dt_rho_h2 * a * (-g_vec.dot(x_g - ref_point));
                        }
                    }
                    if j + 1 == ny || is_base_solid(dims.cell_idx(i, j + 1, k)) {
                        i_wall.y -= dt_rho_h2 * pc;
                    } else {
                        let nb = dims.cell_idx(i, j + 1, k);
                        let a = self.fluid.mask.ay[dims.v_idx(i, j + 1, k)];
                        if a > 0.0 && self.fluid.mask.solid[nb] == 0 && !self.active[nb] {
                            let theta = (self.fluid.phi_ls[c].abs()
                                / (self.fluid.phi_ls[c].abs() + self.fluid.phi_ls[nb].abs()).max(1e-30))
                            .clamp(theta_min, 1.0);
                            let x_g = x_c + Vec3::new(0.0, h * theta, 0.0);
                            i_surf.y -= dt_rho_h2 * a * (-g_vec.dot(x_g - ref_point));
                        }
                    }

                    // Z boundaries.
                    if k == 0 || is_base_solid(dims.cell_idx(i, j, k - 1)) {
                        i_wall.z += dt_rho_h2 * pc;
                    } else {
                        let nb = dims.cell_idx(i, j, k - 1);
                        let a = self.fluid.mask.az[dims.w_idx(i, j, k)];
                        if a > 0.0 && self.fluid.mask.solid[nb] == 0 && !self.active[nb] {
                            let theta = (self.fluid.phi_ls[c].abs()
                                / (self.fluid.phi_ls[c].abs() + self.fluid.phi_ls[nb].abs()).max(1e-30))
                            .clamp(theta_min, 1.0);
                            let x_g = x_c + Vec3::new(0.0, 0.0, -h * theta);
                            i_surf.z += dt_rho_h2 * a * (-g_vec.dot(x_g - ref_point));
                        }
                    }
                    if k + 1 == nz || is_base_solid(dims.cell_idx(i, j, k + 1)) {
                        i_wall.z -= dt_rho_h2 * pc;
                    } else {
                        let nb = dims.cell_idx(i, j, k + 1);
                        let a = self.fluid.mask.az[dims.w_idx(i, j, k + 1)];
                        if a > 0.0 && self.fluid.mask.solid[nb] == 0 && !self.active[nb] {
                            let theta = (self.fluid.phi_ls[c].abs()
                                / (self.fluid.phi_ls[c].abs() + self.fluid.phi_ls[nb].abs()).max(1e-30))
                            .clamp(theta_min, 1.0);
                            let x_g = x_c + Vec3::new(0.0, 0.0, h * theta);
                            i_surf.z -= dt_rho_h2 * a * (-g_vec.dot(x_g - ref_point));
                        }
                    }
                }
            }
        }
        (i_wall, i_surf)
    }

    /// Computes maximum coupled discrete divergence `|D_fluid u + sum_b J_b V_b| / h^3` across all
    /// active liquid cells, `1/s`.
    #[must_use]
    pub fn compute_coupled_divergence(&mut self) -> f64 {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let inv_h3 = 1.0 / (dims.h * dims.h * dims.h);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = dims.cell_idx(i, j, k);
                    if self.active[c] {
                        self.fluid.div[c] = aperture_fluid_flux_div(&self.fluid, i, j, k) * inv_h3;
                    } else {
                        self.fluid.div[c] = 0.0;
                    }
                }
            }
        }
        for (body, jac) in self.bodies.iter().zip(self.jacobians.iter()) {
            let v = body.generalised_velocity();
            for &(cell, row) in &jac.entries {
                if self.active[cell] {
                    self.fluid.div[cell] += dot6(&row, &v) * inv_h3;
                }
            }
        }

        let mut max_div = 0.0_f64;
        for c in 0..dims.cell_count() {
            if self.active[c] {
                max_div = nan_max(max_div, self.fluid.div[c].abs());
            }
        }
        max_div
    }

    /// Conservative pore-volume VOF advection on fixed `mask.vol_frac`, conserving
    /// `sum_c fill[c] * vol_frac[c] * h^3` identically across cut and bulk cells.
    fn advect_pore_vof_conservative(&mut self, dt: f64) {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let h = dims.h;
        let dt_over_h = dt / h;
        let cell_vol = h * h * h;
        let rho_w = self.fluid.params.rho_water;

        // Track pore liquid volume V_c = fill[c] * vol_frac[c] in `q_vec` (reused pre-allocated buffer).
        // Store fixed Weymouth-Yue step indicator c_tilde in `old_solid` (0 or 1) at start of step.
        self.old_solid.fill(0);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = dims.cell_idx(i, j, k);
                    if self.fluid.mask.solid[c] != 0 {
                        self.q_vec[c] = 0.0;
                    } else {
                        self.q_vec[c] = self.fluid.fill[c] * self.fluid.mask.vol_frac[c];
                        if self.fluid.is_liquid_cell(c)
                            && self.fluid.mask.vol_frac[c] >= 1.0 - SOLID_EPS
                            && self.fluid.fill[c] > 0.5
                            && all_faces_fully_open(&self.fluid, i, j, k)
                            && self.fluid.cell_div_aperture(i, j, k).abs() <= 1e-11
                        {
                            self.old_solid[c] = 1;
                        }
                    }
                }
            }
        }

        // Fixed Weymouth-Yue indicator on bulk cells (vol_frac >= 1 - SOLID_EPS) only, so cut-cell
        // mass stays strictly flux-conservative and exact `MassLedger` holds.
        let mut c_tilde_div_acc = 0.0_f64;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = dims.cell_idx(i, j, k);
                    if self.old_solid[c] != 0 && all_faces_fully_open(&self.fluid, i, j, k) {
                        c_tilde_div_acc += self.fluid.cell_div_aperture(i, j, k) * dt;
                    }
                }
            }
        }
        self.fluid.ledger.divergence_account_kg += c_tilde_div_acc * rho_w * cell_vol;

        let order = match self.fluid.step_count % 6 {
            0 => [0u8, 1, 2],
            1 => [1, 2, 0],
            2 => [2, 0, 1],
            3 => [2, 1, 0],
            4 => [1, 0, 2],
            _ => [0, 2, 1],
        };

        for axis in order {
            self.fluid.reconstruct_plic_planes_now();
            self.sweep_pore_vof_axis(axis, dt_over_h);
        }

        let moved_vol = self.redistribute_pore_bounds_conservatively();
        self.fluid.ledger.redistributed_kg += moved_vol * rho_w * cell_vol;
        self.fluid.ledger.current_kg = self.fluid.liquid_mass_kg();
        self.fluid.ledger.remainder_kg = self.fluid.ledger.current_kg
            - self.fluid.ledger.initial_kg
            - self.fluid.ledger.divergence_account_kg;
    }

    fn sweep_pore_vof_axis(&mut self, axis: u8, dt_over_h: f64) {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let planes = self.fluid.plic_planes();

        // Store updated V_c in `r` then copy back to `q_vec`.
        self.r.copy_from_slice(&self.q_vec);

        let face_flux = |c_l: usize, c_r: usize, a_f: f64, cfl: f64| -> f64 {
            if a_f <= 0.0 || cfl == 0.0 {
                return 0.0;
            }
            if cfl > 0.0 {
                let f = self.fluid.fill[c_l];
                if f <= 0.0 {
                    return 0.0;
                }
                let raw = if f >= 1.0 {
                    cfl
                } else if let Some(plane) = planes[c_l] {
                    let (lo, hi) = match axis {
                        0 => ([1.0 - cfl, 0.0, 0.0], [1.0, 1.0, 1.0]),
                        1 => ([0.0, 1.0 - cfl, 0.0], [1.0, 1.0, 1.0]),
                        _ => ([0.0, 0.0, 1.0 - cfl], [1.0, 1.0, 1.0]),
                    };
                    plic_subbox_volume(plane.normal, plane.alpha, lo, hi)
                } else {
                    f * cfl
                };
                a_f * raw
            } else {
                let frac = -cfl;
                let f = self.fluid.fill[c_r];
                if f <= 0.0 {
                    return 0.0;
                }
                let raw = if f >= 1.0 {
                    frac
                } else if let Some(plane) = planes[c_r] {
                    let (lo, hi) = match axis {
                        0 => ([0.0, 0.0, 0.0], [frac, 1.0, 1.0]),
                        1 => ([0.0, 0.0, 0.0], [1.0, frac, 1.0]),
                        _ => ([0.0, 0.0, 0.0], [1.0, 1.0, frac]),
                    };
                    plic_subbox_volume(plane.normal, plane.alpha, lo, hi)
                } else {
                    f * frac
                };
                -a_f * raw
            }
        };

        match axis {
            0 => {
                for k in 0..nz {
                    for j in 0..ny {
                        let mut prev_flux = 0.0_f64;
                        for i in 0..=nx {
                            let idx = dims.u_idx(i, j, k);
                            let a_f = self.fluid.mask.ax[idx];
                            let flux = if i == 0 || i == nx || a_f <= 0.0 {
                                0.0
                            } else {
                                face_flux(
                                    dims.cell_idx(i - 1, j, k),
                                    dims.cell_idx(i, j, k),
                                    a_f,
                                    self.fluid.u[idx] * dt_over_h,
                                )
                            };
                            if i > 0 {
                                let c = dims.cell_idx(i - 1, j, k);
                                if self.fluid.mask.solid[c] == 0 {
                                    let du = if self.old_solid[c] != 0
                                        && all_faces_fully_open(&self.fluid, i - 1, j, k)
                                    {
                                        let u_l = if i - 1 == 0 {
                                            0.0
                                        } else {
                                            self.fluid.mask.ax[dims.u_idx(i - 1, j, k)]
                                                * self.fluid.u[dims.u_idx(i - 1, j, k)]
                                        };
                                        let u_r = if i == nx { 0.0 } else { a_f * self.fluid.u[idx] };
                                        (u_r - u_l) * dt_over_h
                                    } else {
                                        0.0
                                    };
                                    self.r[c] = self.q_vec[c] - (flux - prev_flux) + du;
                                }
                            }
                            prev_flux = flux;
                        }
                    }
                }
            }
            1 => {
                for k in 0..nz {
                    for i in 0..nx {
                        let mut prev_flux = 0.0_f64;
                        for j in 0..=ny {
                            let idx = dims.v_idx(i, j, k);
                            let a_f = self.fluid.mask.ay[idx];
                            let flux = if j == 0 || j == ny || a_f <= 0.0 {
                                0.0
                            } else {
                                face_flux(
                                    dims.cell_idx(i, j - 1, k),
                                    dims.cell_idx(i, j, k),
                                    a_f,
                                    self.fluid.v[idx] * dt_over_h,
                                )
                            };
                            if j > 0 {
                                let c = dims.cell_idx(i, j - 1, k);
                                if self.fluid.mask.solid[c] == 0 {
                                    let dv = if self.old_solid[c] != 0
                                        && all_faces_fully_open(&self.fluid, i, j - 1, k)
                                    {
                                        let v_l = if j - 1 == 0 {
                                            0.0
                                        } else {
                                            self.fluid.mask.ay[dims.v_idx(i, j - 1, k)]
                                                * self.fluid.v[dims.v_idx(i, j - 1, k)]
                                        };
                                        let v_r = if j == ny { 0.0 } else { a_f * self.fluid.v[idx] };
                                        (v_r - v_l) * dt_over_h
                                    } else {
                                        0.0
                                    };
                                    self.r[c] = self.q_vec[c] - (flux - prev_flux) + dv;
                                }
                            }
                            prev_flux = flux;
                        }
                    }
                }
            }
            _ => {
                for j in 0..ny {
                    for i in 0..nx {
                        let mut prev_flux = 0.0_f64;
                        for k in 0..=nz {
                            let idx = dims.w_idx(i, j, k);
                            let a_f = self.fluid.mask.az[idx];
                            let flux = if k == 0 || k == nz || a_f <= 0.0 {
                                0.0
                            } else {
                                face_flux(
                                    dims.cell_idx(i, j, k - 1),
                                    dims.cell_idx(i, j, k),
                                    a_f,
                                    self.fluid.w[idx] * dt_over_h,
                                )
                            };
                            if k > 0 {
                                let c = dims.cell_idx(i, j, k - 1);
                                if self.fluid.mask.solid[c] == 0 {
                                    let dw = if self.old_solid[c] != 0
                                        && all_faces_fully_open(&self.fluid, i, j, k - 1)
                                    {
                                        let w_l = if k - 1 == 0 {
                                            0.0
                                        } else {
                                            self.fluid.mask.az[dims.w_idx(i, j, k - 1)]
                                                * self.fluid.w[dims.w_idx(i, j, k - 1)]
                                        };
                                        let w_r = if k == nz { 0.0 } else { a_f * self.fluid.w[idx] };
                                        (w_r - w_l) * dt_over_h
                                    } else {
                                        0.0
                                    };
                                    self.r[c] = self.q_vec[c] - (flux - prev_flux) + dw;
                                }
                            }
                            prev_flux = flux;
                        }
                    }
                }
            }
        }

        self.q_vec.copy_from_slice(&self.r);
        for c in 0..dims.cell_count() {
            let vf = self.fluid.mask.vol_frac[c];
            if self.fluid.mask.solid[c] != 0 || vf <= 0.0 {
                self.fluid.fill[c] = 0.0;
            } else {
                self.fluid.fill[c] = (self.q_vec[c] / vf).clamp(0.0, 1.0);
            }
        }
    }

    /// Resolves any pore-volume excursions `q_vec[c] not in [0, vol_frac[c]]` conservatively across
    /// open fluid neighbours, updating `fluid.fill[c] = q_vec[c] / vol_frac[c]`.
    fn redistribute_pore_bounds_conservatively(&mut self) -> f64 {
        let dims = self.fluid.dims;
        let n_cells = dims.cell_count();
        let mut total_moved = 0.0_f64;

        for c in 0..n_cells {
            if self.fluid.mask.solid[c] != 0 {
                self.q_vec[c] = 0.0;
                self.fluid.fill[c] = 0.0;
                continue;
            }
            let cap_max = self.fluid.mask.vol_frac[c];
            if self.q_vec[c] > cap_max {
                let excess = self.q_vec[c] - cap_max;
                self.q_vec[c] = cap_max;
                let moved = self.bfs_redistribute_pore(c, excess, true);
                total_moved += moved;
                let rem = excess - moved;
                if rem > 0.0 {
                    self.q_vec[c] += rem;
                }
            } else if self.q_vec[c] < 0.0 {
                let deficit = -self.q_vec[c];
                self.q_vec[c] = 0.0;
                let moved = self.bfs_redistribute_pore(c, deficit, false);
                total_moved += moved;
                let rem = deficit - moved;
                if rem > 0.0 {
                    self.q_vec[c] -= rem;
                }
            }
        }
        for c in 0..n_cells {
            let vf = self.fluid.mask.vol_frac[c];
            self.fluid.fill[c] = if self.fluid.mask.solid[c] != 0 || vf <= 0.0 {
                0.0
            } else {
                (self.q_vec[c] / vf).clamp(0.0, 1.0)
            };
        }
        total_moved
    }

    fn open_bfs_neighbours(
        &self,
        c: usize,
        start: usize,
        allow_solid_start_exit: bool,
    ) -> [Option<usize>; 6] {
        let dims = self.fluid.dims;
        let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
        let i = c % nx;
        let j = (c / nx) % ny;
        let k = c / (nx * ny);
        let solid_exit = allow_solid_start_exit && c == start && self.fluid.mask.solid[c] != 0;

        let open_x = |u_idx: usize| -> bool {
            self.fluid.mask.ax[u_idx] > 0.0
                || (solid_exit && self.base_mask.as_ref().is_none_or(|bm| bm.ax[u_idx] > 0.0))
        };
        let open_y = |v_idx: usize| -> bool {
            self.fluid.mask.ay[v_idx] > 0.0
                || (solid_exit && self.base_mask.as_ref().is_none_or(|bm| bm.ay[v_idx] > 0.0))
        };
        let open_z = |w_idx: usize| -> bool {
            self.fluid.mask.az[w_idx] > 0.0
                || (solid_exit && self.base_mask.as_ref().is_none_or(|bm| bm.az[w_idx] > 0.0))
        };

        [
            (i > 0 && open_x(dims.u_idx(i, j, k))).then(|| dims.cell_idx(i - 1, j, k)),
            (i + 1 < nx && open_x(dims.u_idx(i + 1, j, k))).then(|| dims.cell_idx(i + 1, j, k)),
            (j > 0 && open_y(dims.v_idx(i, j, k))).then(|| dims.cell_idx(i, j - 1, k)),
            (j + 1 < ny && open_y(dims.v_idx(i, j + 1, k))).then(|| dims.cell_idx(i, j + 1, k)),
            (k > 0 && open_z(dims.w_idx(i, j, k))).then(|| dims.cell_idx(i, j, k - 1)),
            (k + 1 < nz && open_z(dims.w_idx(i, j, k + 1))).then(|| dims.cell_idx(i, j, k + 1)),
        ]
    }

    fn bfs_redistribute_pore(&mut self, start: usize, mut amount: f64, is_excess: bool) -> f64 {
        self.visited_cells.fill(false);
        self.bfs_queue.clear();
        self.visited_cells[start] = true;
        self.bfs_queue.push_back(start);
        let mut moved = 0.0_f64;

        while let Some(c) = self.bfs_queue.pop_front() {
            if amount <= 1e-16 {
                break;
            }
            let nbs = self.open_bfs_neighbours(c, start, is_excess);
            for nb in nbs.into_iter().flatten() {
                if self.visited_cells[nb] || self.fluid.mask.solid[nb] != 0 {
                    continue;
                }
                self.visited_cells[nb] = true;
                let vf = self.fluid.mask.vol_frac[nb];
                let room = if is_excess { (vf - self.q_vec[nb]).max(0.0) } else { self.q_vec[nb].max(0.0) };
                if room > 0.0 {
                    let take = room.min(amount);
                    if is_excess {
                        self.q_vec[nb] += take;
                    } else {
                        self.q_vec[nb] -= take;
                    }
                    amount -= take;
                    moved += take;
                    if amount <= 1e-16 {
                        break;
                    }
                }
                self.bfs_queue.push_back(nb);
            }
        }
        moved
    }

    /// Advances body poses symplectically, updates `SolidMask`, scales opened face velocities to
    /// prevent spurious energy injection, and redistributes displaced pore liquid conservatively.
    fn advance_bodies_and_reconcile_pores(&mut self, dt: f64) -> Result<f64, FluidError> {
        let dims = self.fluid.dims;
        let n_cells = dims.cell_count();
        let h = dims.h;
        let cell_vol = h * h * h;
        let rho_w = self.fluid.params.rho_water;

        self.old_vol_frac.copy_from_slice(&self.fluid.mask.vol_frac);
        self.old_solid.copy_from_slice(&self.fluid.mask.solid);
        self.old_ax.copy_from_slice(&self.fluid.mask.ax);
        self.old_ay.copy_from_slice(&self.fluid.mask.ay);
        self.old_az.copy_from_slice(&self.fluid.mask.az);

        // Save pre-move pore liquid volume per cell.
        for c in 0..n_cells {
            self.q_vec[c] =
                if self.old_solid[c] != 0 { 0.0 } else { self.fluid.fill[c] * self.old_vol_frac[c] };
        }

        // Symplectic pose integration.
        for body in &mut self.bodies {
            body.position = body.position + body.velocity * dt;
            let omega_mag = body.angular_velocity.length();
            if omega_mag > 1e-15 {
                let dq = Quat::from_axis_angle(body.angular_velocity * (1.0 / omega_mag), omega_mag * dt);
                body.orientation = dq.mul(body.orientation).normalised();
            }
        }

        // Stamp updated mask and mass matrices at pose n+1 before pore reconciliation;
        // Jacobians are rebuilt afterwards once reconciled `fill` and `phi_ls` are final.
        let stamp = stamp_coupled_bodies_with_control(
            self.fluid.dims,
            self.base_mask.as_ref(),
            &self.bodies,
            self.params.slip,
            self.params.control,
        )?;
        self.fluid.mask = stamp.mask;
        self.mass_matrices = stamp.mass_matrices;

        // Maintain energy-monotone face velocity scaling when apertures expand behind moving bodies.
        for (u, (&a_old, &a_new)) in
            self.fluid.u.iter_mut().zip(self.old_ax.iter().zip(self.fluid.mask.ax.iter()))
        {
            if a_new <= 0.0 || a_old <= 0.0 {
                *u = 0.0;
            } else if a_new > a_old {
                *u *= a_old / a_new;
            }
        }
        for (v, (&a_old, &a_new)) in
            self.fluid.v.iter_mut().zip(self.old_ay.iter().zip(self.fluid.mask.ay.iter()))
        {
            if a_new <= 0.0 || a_old <= 0.0 {
                *v = 0.0;
            } else if a_new > a_old {
                *v *= a_old / a_new;
            }
        }
        for (w, (&a_old, &a_new)) in
            self.fluid.w.iter_mut().zip(self.old_az.iter().zip(self.fluid.mask.az.iter()))
        {
            if a_new <= 0.0 || a_old <= 0.0 {
                *w = 0.0;
            } else if a_new > a_old {
                *w *= a_old / a_new;
            }
        }

        // Reconcile pore liquid volumes against new `vol_frac` without silent clipping.
        self.excess_vol.fill(0.0);
        let mut total_excess = 0.0_f64;
        for c in 0..n_cells {
            if self.fluid.mask.solid[c] != 0 {
                self.excess_vol[c] = self.q_vec[c];
                total_excess += self.q_vec[c];
                self.q_vec[c] = 0.0;
            } else {
                let cap = self.fluid.mask.vol_frac[c];
                if self.q_vec[c] > cap {
                    let ex = self.q_vec[c] - cap;
                    self.excess_vol[c] = ex;
                    total_excess += ex;
                    self.q_vec[c] = cap;
                }
            }
        }

        let mut moved_vol = 0.0_f64;
        // Pass 1: Replenish newly vacated submerged wake cells (`vol_frac_new > vol_frac_old`)
        // first from `total_excess`, and if needed by conservatively drawing from the nearest
        // free-surface cells so no spurious air voids form beneath rising/moving submerged bodies.
        for c in 0..n_cells {
            if is_submerged_wake_cell(&self.fluid, &self.old_vol_frac, &self.q_vec, c) {
                let mut need = (self.fluid.mask.vol_frac[c] - self.q_vec[c]).max(0.0);
                if need > 1e-16 && total_excess > 1e-16 {
                    let take = need.min(total_excess);
                    self.q_vec[c] += take;
                    total_excess -= take;
                    need -= take;
                    moved_vol += take;
                }
                if need > 1e-16 {
                    let pulled = self.bfs_pull_from_free_surface(c, need);
                    self.q_vec[c] += pulled;
                    moved_vol += pulled;
                }
            }
        }
        if total_excess > 1e-16 {
            // Pass 2: Distribute remaining excess conservatively across nearest open fluid cells.
            let raw_sum: f64 = self.excess_vol.iter().sum();
            if raw_sum > 0.0 {
                let scale = total_excess / raw_sum;
                for c in 0..n_cells {
                    let amt = self.excess_vol[c] * scale;
                    if amt > 1e-16 {
                        let moved = self.bfs_redistribute_pore(c, amt, true);
                        moved_vol += moved;
                        let rem = amt - moved;
                        if rem > 0.0 && self.fluid.mask.solid[c] == 0 {
                            self.q_vec[c] += rem;
                        }
                    }
                }
            }
        }

        for c in 0..n_cells {
            let vf = self.fluid.mask.vol_frac[c];
            self.fluid.fill[c] = if self.fluid.mask.solid[c] != 0 || vf <= 0.0 {
                0.0
            } else {
                (self.q_vec[c] / vf).clamp(0.0, 1.0)
            };
        }
        let moved_kg = moved_vol * rho_w * cell_vol;
        self.fluid.ledger.redistributed_kg += moved_kg;
        self.fluid.ledger.current_kg = self.fluid.liquid_mass_kg();
        self.fluid.ledger.remainder_kg = self.fluid.ledger.current_kg
            - self.fluid.ledger.initial_kg
            - self.fluid.ledger.divergence_account_kg;
        self.fluid.recompute_level_set();
        self.rebuild_jacobians();

        Ok(moved_kg)
    }

    /// Pulls `amount` of pore liquid volume conservatively from the nearest free-surface cells
    /// (open liquid cells adjacent to a partially-filled or air cell) to keep submerged wakes wet.
    fn bfs_pull_from_free_surface(&mut self, start: usize, mut amount: f64) -> f64 {
        self.visited_cells.fill(false);
        self.bfs_queue.clear();
        self.visited_cells[start] = true;
        self.bfs_queue.push_back(start);
        let mut pulled = 0.0_f64;

        while let Some(c) = self.bfs_queue.pop_front() {
            if amount <= 1e-16 {
                break;
            }
            let nbs = self.open_bfs_neighbours(c, start, false);
            for nb in nbs.into_iter().flatten() {
                if self.visited_cells[nb] || self.fluid.mask.solid[nb] != 0 {
                    continue;
                }
                self.visited_cells[nb] = true;
                if self.q_vec[nb] > 0.0 && is_free_surface_donor(&self.fluid, &self.q_vec, nb) {
                    let take = self.q_vec[nb].min(amount);
                    self.q_vec[nb] -= take;
                    amount -= take;
                    pulled += take;
                    if amount <= 1e-16 {
                        break;
                    }
                }
                if self.q_vec[nb] > 1e-12 {
                    self.bfs_queue.push_back(nb);
                }
            }
        }
        pulled
    }
}

#[inline]
fn all_faces_fully_open(fluid: &ClsvofGrid, i: usize, j: usize, k: usize) -> bool {
    let dims = fluid.dims;
    let ax_l = if i == 0 { 1.0 } else { fluid.mask.ax[dims.u_idx(i, j, k)] };
    let ax_r = if i + 1 == dims.nx { 1.0 } else { fluid.mask.ax[dims.u_idx(i + 1, j, k)] };
    let ay_l = if j == 0 { 1.0 } else { fluid.mask.ay[dims.v_idx(i, j, k)] };
    let ay_r = if j + 1 == dims.ny { 1.0 } else { fluid.mask.ay[dims.v_idx(i, j + 1, k)] };
    let az_l = if k == 0 { 1.0 } else { fluid.mask.az[dims.w_idx(i, j, k)] };
    let az_r = if k + 1 == dims.nz { 1.0 } else { fluid.mask.az[dims.w_idx(i, j, k + 1)] };
    ax_l >= 1.0 - SOLID_EPS
        && ax_r >= 1.0 - SOLID_EPS
        && ay_l >= 1.0 - SOLID_EPS
        && ay_r >= 1.0 - SOLID_EPS
        && az_l >= 1.0 - SOLID_EPS
        && az_r >= 1.0 - SOLID_EPS
}

#[inline]
fn is_submerged_wake_cell(fluid: &ClsvofGrid, old_vf: &[f64], q_vec: &[f64], c: usize) -> bool {
    if fluid.mask.solid[c] != 0 || fluid.mask.vol_frac[c] <= old_vf[c] + 1e-12 {
        return false;
    }
    if q_vec[c] >= fluid.mask.vol_frac[c] - 1e-12 {
        return false;
    }
    let dims = fluid.dims;
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    let i = c % nx;
    let j = (c / nx) % ny;
    let k = c / (nx * ny);
    let nbs = [
        (i > 0).then(|| dims.cell_idx(i - 1, j, k)),
        (i + 1 < nx).then(|| dims.cell_idx(i + 1, j, k)),
        (j > 0).then(|| dims.cell_idx(i, j - 1, k)),
        (j + 1 < ny).then(|| dims.cell_idx(i, j + 1, k)),
        (k > 0).then(|| dims.cell_idx(i, j, k - 1)),
        (k + 1 < nz).then(|| dims.cell_idx(i, j, k + 1)),
    ];
    let mut has_full_liq = false;
    for nb in nbs.into_iter().flatten() {
        if fluid.mask.solid[nb] != 0 {
            continue;
        }
        let vf = fluid.mask.vol_frac[nb];
        if vf > 0.0 {
            let f_nb = q_vec[nb] / vf;
            if f_nb < 0.01 && vf > old_vf[nb] + 1e-12 {
                continue;
            }
            if f_nb < 0.01 {
                return false;
            }
            if f_nb > 0.99 {
                has_full_liq = true;
            }
        }
    }
    has_full_liq
}

#[inline]
fn is_free_surface_donor(fluid: &ClsvofGrid, q_vec: &[f64], c: usize) -> bool {
    let vf_c = fluid.mask.vol_frac[c];
    if vf_c <= 0.0 {
        return false;
    }
    if q_vec[c] / vf_c < 1.0 - 1e-9 {
        return true;
    }
    let dims = fluid.dims;
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    let i = c % nx;
    let j = (c / nx) % ny;
    let k = c / (nx * ny);
    let nbs = [
        (i > 0).then(|| dims.cell_idx(i - 1, j, k)),
        (i + 1 < nx).then(|| dims.cell_idx(i + 1, j, k)),
        (j > 0).then(|| dims.cell_idx(i, j - 1, k)),
        (j + 1 < ny).then(|| dims.cell_idx(i, j + 1, k)),
        (k > 0).then(|| dims.cell_idx(i, j, k - 1)),
        (k + 1 < nz).then(|| dims.cell_idx(i, j, k + 1)),
    ];
    nbs.into_iter().flatten().any(|nb| {
        fluid.mask.solid[nb] == 0
            && fluid.mask.vol_frac[nb] > 0.0
            && (q_vec[nb] / fluid.mask.vol_frac[nb]) < 1.0 - 1e-9
    })
}

/// Extension trait helper on [`ClsvofGrid`] for aperture-weighted cell divergence (`m^3/s`).
trait ClsvofApertureExt {
    fn cell_div_aperture(&self, i: usize, j: usize, k: usize) -> f64;
}

impl ClsvofApertureExt for ClsvofGrid {
    #[inline]
    fn cell_div_aperture(&self, i: usize, j: usize, k: usize) -> f64 {
        let dims = self.dims;
        let inv_h = 1.0 / dims.h;
        let u_l = if i == 0 { 0.0 } else { self.mask.ax[dims.u_idx(i, j, k)] * self.u[dims.u_idx(i, j, k)] };
        let u_r = if i + 1 == dims.nx {
            0.0
        } else {
            self.mask.ax[dims.u_idx(i + 1, j, k)] * self.u[dims.u_idx(i + 1, j, k)]
        };
        let v_l = if j == 0 { 0.0 } else { self.mask.ay[dims.v_idx(i, j, k)] * self.v[dims.v_idx(i, j, k)] };
        let v_r = if j + 1 == dims.ny {
            0.0
        } else {
            self.mask.ay[dims.v_idx(i, j + 1, k)] * self.v[dims.v_idx(i, j + 1, k)]
        };
        let w_l = if k == 0 { 0.0 } else { self.mask.az[dims.w_idx(i, j, k)] * self.w[dims.w_idx(i, j, k)] };
        let w_r = if k + 1 == dims.nz {
            0.0
        } else {
            self.mask.az[dims.w_idx(i, j, k + 1)] * self.w[dims.w_idx(i, j, k + 1)]
        };
        ((u_r - u_l) + (v_r - v_l) + (w_r - w_l)) * inv_h
    }
}

/// Returns `h^2 * sum_faces (+- a_f * u_f)` (`D_fluid u` in `m^3/s`).
#[inline]
fn aperture_fluid_flux_div(fluid: &ClsvofGrid, i: usize, j: usize, k: usize) -> f64 {
    let dims = fluid.dims;
    let h2 = dims.h * dims.h;
    let u_l = if i == 0 { 0.0 } else { fluid.mask.ax[dims.u_idx(i, j, k)] * fluid.u[dims.u_idx(i, j, k)] };
    let u_r = if i + 1 == dims.nx {
        0.0
    } else {
        fluid.mask.ax[dims.u_idx(i + 1, j, k)] * fluid.u[dims.u_idx(i + 1, j, k)]
    };
    let v_l = if j == 0 { 0.0 } else { fluid.mask.ay[dims.v_idx(i, j, k)] * fluid.v[dims.v_idx(i, j, k)] };
    let v_r = if j + 1 == dims.ny {
        0.0
    } else {
        fluid.mask.ay[dims.v_idx(i, j + 1, k)] * fluid.v[dims.v_idx(i, j + 1, k)]
    };
    let w_l = if k == 0 { 0.0 } else { fluid.mask.az[dims.w_idx(i, j, k)] * fluid.w[dims.w_idx(i, j, k)] };
    let w_r = if k + 1 == dims.nz {
        0.0
    } else {
        fluid.mask.az[dims.w_idx(i, j, k + 1)] * fluid.w[dims.w_idx(i, j, k + 1)]
    };
    h2 * ((u_r - u_l) + (v_r - v_l) + (w_r - w_l))
}

#[inline]
fn face_ke_weight(fluid: &ClsvofGrid, c_l: usize, c_r: usize, a: f64, theta_min: f64) -> f64 {
    let act_l = fluid.is_liquid_cell(c_l);
    let act_r = fluid.is_liquid_cell(c_r);
    match (act_l, act_r) {
        (true, true) => a,
        (true, false) => {
            let abs_l = fluid.phi_ls[c_l].abs();
            let abs_a = fluid.phi_ls[c_r].abs();
            a * (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
        }
        (false, true) => {
            let abs_l = fluid.phi_ls[c_r].abs();
            let abs_a = fluid.phi_ls[c_l].abs();
            a * (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
        }
        (false, false) => 0.0,
    }
}

fn zero_closed_face_velocities(fluid: &mut ClsvofGrid) {
    for (u, &a) in fluid.u.iter_mut().zip(fluid.mask.ax.iter()) {
        if a <= 0.0 {
            *u = 0.0;
        }
    }
    for (v, &a) in fluid.v.iter_mut().zip(fluid.mask.ay.iter()) {
        if a <= 0.0 {
            *v = 0.0;
        }
    }
    for (w, &a) in fluid.w.iter_mut().zip(fluid.mask.az.iter()) {
        if a <= 0.0 {
            *w = 0.0;
        }
    }
}

#[inline]
fn face_ke_weight_raw(solid: &[u8], phi_ls: &[f64], c_l: usize, c_r: usize, a: f64, theta_min: f64) -> f64 {
    let act_l = solid[c_l] == 0 && phi_ls[c_l] < 0.0;
    let act_r = solid[c_r] == 0 && phi_ls[c_r] < 0.0;
    match (act_l, act_r) {
        (true, true) => a,
        (true, false) => {
            let abs_l = phi_ls[c_l].abs();
            let abs_a = phi_ls[c_r].abs();
            a * (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
        }
        (false, true) => {
            let abs_l = phi_ls[c_r].abs();
            let abs_a = phi_ls[c_l].abs();
            a * (abs_l / (abs_l + abs_a).max(1e-30)).clamp(theta_min, 1.0)
        }
        (false, false) => 0.0,
    }
}

#[inline]
fn nearest_body_drag_dir(bodies: &[CoupledRigidBody], pos: Vec3, axis: usize) -> (usize, [f64; 6]) {
    let mut best_idx = 0usize;
    let mut best_d = f64::INFINITY;
    for (idx, body) in bodies.iter().enumerate() {
        let d = body.sdf_world(pos);
        if d < best_d {
            best_d = d;
            best_idx = idx;
        }
    }
    let r = pos - bodies[best_idx].position;
    let c_vec = match axis {
        0 => [1.0, 0.0, 0.0, 0.0, r.z, -r.y],
        1 => [0.0, 1.0, 0.0, -r.z, 0.0, r.x],
        _ => [0.0, 0.0, 1.0, r.y, -r.x, 0.0],
    };
    (best_idx, c_vec)
}

#[allow(clippy::too_many_arguments)]
fn visit_noslip_faces_mut(
    dims: FluidDims,
    mask: &SolidMask,
    phi_ls: &[f64],
    base_solid: Option<&[u8]>,
    theta_min: f64,
    u: &mut [f64],
    v: &mut [f64],
    w: &mut [f64],
    mut visitor: impl FnMut(usize, &mut f64, Vec3, f64),
) {
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    let h = dims.h;
    let is_body_cell = |c: usize| -> bool { mask.solid[c] != 0 && !base_solid.is_some_and(|bs| bs[c] != 0) };
    let offsets = [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)];

    // x-faces (`u`) touching body cells across y or z.
    for k in 0..nz {
        let zf = dims.origin.z + (k as f64 + 0.5) * h;
        for j in 0..ny {
            let yf = dims.origin.y + (j as f64 + 0.5) * h;
            for i in 1..nx {
                let idx = dims.u_idx(i, j, k);
                let a = mask.ax[idx];
                if a <= 0.0 {
                    continue;
                }
                let w_ke = face_ke_weight_raw(
                    &mask.solid,
                    phi_ls,
                    dims.cell_idx(i - 1, j, k),
                    dims.cell_idx(i, j, k),
                    a,
                    theta_min,
                );
                if w_ke <= 0.0 {
                    continue;
                }
                if offsets.iter().any(|&(dj, dk)| {
                    let nj = j as isize + dj;
                    let nk = k as isize + dk;
                    nj >= 0
                        && nj < ny as isize
                        && nk >= 0
                        && nk < nz as isize
                        && (is_body_cell(dims.cell_idx(i - 1, nj as usize, nk as usize))
                            || is_body_cell(dims.cell_idx(i, nj as usize, nk as usize)))
                }) {
                    visitor(0, &mut u[idx], Vec3::new(dims.origin.x + i as f64 * h, yf, zf), w_ke);
                }
            }
        }
    }

    // y-faces (`v`) touching body cells across x or z.
    for k in 0..nz {
        let zf = dims.origin.z + (k as f64 + 0.5) * h;
        for j in 1..ny {
            let yf = dims.origin.y + j as f64 * h;
            for i in 0..nx {
                let idx = dims.v_idx(i, j, k);
                let a = mask.ay[idx];
                if a <= 0.0 {
                    continue;
                }
                let w_ke = face_ke_weight_raw(
                    &mask.solid,
                    phi_ls,
                    dims.cell_idx(i, j - 1, k),
                    dims.cell_idx(i, j, k),
                    a,
                    theta_min,
                );
                if w_ke <= 0.0 {
                    continue;
                }
                if offsets.iter().any(|&(di, dk)| {
                    let ni = i as isize + di;
                    let nk = k as isize + dk;
                    ni >= 0
                        && ni < nx as isize
                        && nk >= 0
                        && nk < nz as isize
                        && (is_body_cell(dims.cell_idx(ni as usize, j - 1, nk as usize))
                            || is_body_cell(dims.cell_idx(ni as usize, j, nk as usize)))
                }) {
                    visitor(1, &mut v[idx], Vec3::new(dims.origin.x + (i as f64 + 0.5) * h, yf, zf), w_ke);
                }
            }
        }
    }

    // z-faces (`w`) touching body cells across x or y.
    for k in 1..nz {
        let zf = dims.origin.z + k as f64 * h;
        for j in 0..ny {
            let yf = dims.origin.y + (j as f64 + 0.5) * h;
            for i in 0..nx {
                let idx = dims.w_idx(i, j, k);
                let a = mask.az[idx];
                if a <= 0.0 {
                    continue;
                }
                let w_ke = face_ke_weight_raw(
                    &mask.solid,
                    phi_ls,
                    dims.cell_idx(i, j, k - 1),
                    dims.cell_idx(i, j, k),
                    a,
                    theta_min,
                );
                if w_ke <= 0.0 {
                    continue;
                }
                if offsets.iter().any(|&(di, dj)| {
                    let ni = i as isize + di;
                    let nj = j as isize + dj;
                    ni >= 0
                        && ni < nx as isize
                        && nj >= 0
                        && nj < ny as isize
                        && (is_body_cell(dims.cell_idx(ni as usize, nj as usize, k - 1))
                            || is_body_cell(dims.cell_idx(ni as usize, nj as usize, k)))
                }) {
                    visitor(2, &mut w[idx], Vec3::new(dims.origin.x + (i as f64 + 0.5) * h, yf, zf), w_ke);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_coupled_op_slices(
    fluid: &ClsvofGrid,
    mass_matrices: &[CutCellMassMatrix],
    jacobians: &[CouplingJacobian],
    active: &[bool],
    diag: &[f64],
    control: CouplingControl,
    x: &[f64],
    out: &mut [f64],
) {
    let dims = fluid.dims;
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c = dims.cell_idx(i, j, k);
                if !active[c] {
                    out[c] = 0.0;
                    continue;
                }
                let mut sum_nb = 0.0_f64;
                if i > 0 {
                    let a = fluid.mask.ax[dims.u_idx(i, j, k)];
                    if a > 0.0 {
                        let nb = dims.cell_idx(i - 1, j, k);
                        if active[nb] {
                            sum_nb += a * x[nb];
                        }
                    }
                }
                if i + 1 < nx {
                    let a = fluid.mask.ax[dims.u_idx(i + 1, j, k)];
                    if a > 0.0 {
                        let nb = dims.cell_idx(i + 1, j, k);
                        if active[nb] {
                            sum_nb += a * x[nb];
                        }
                    }
                }
                if j > 0 {
                    let a = fluid.mask.ay[dims.v_idx(i, j, k)];
                    if a > 0.0 {
                        let nb = dims.cell_idx(i, j - 1, k);
                        if active[nb] {
                            sum_nb += a * x[nb];
                        }
                    }
                }
                if j + 1 < ny {
                    let a = fluid.mask.ay[dims.v_idx(i, j + 1, k)];
                    if a > 0.0 {
                        let nb = dims.cell_idx(i, j + 1, k);
                        if active[nb] {
                            sum_nb += a * x[nb];
                        }
                    }
                }
                if k > 0 {
                    let a = fluid.mask.az[dims.w_idx(i, j, k)];
                    if a > 0.0 {
                        let nb = dims.cell_idx(i, j, k - 1);
                        if active[nb] {
                            sum_nb += a * x[nb];
                        }
                    }
                }
                if k + 1 < nz {
                    let a = fluid.mask.az[dims.w_idx(i, j, k + 1)];
                    if a > 0.0 {
                        let nb = dims.cell_idx(i, j, k + 1);
                        if active[nb] {
                            sum_nb += a * x[nb];
                        }
                    }
                }
                out[c] = diag[c] * x[c] - sum_nb;
            }
        }
    }

    if control == CouplingControl::SkipCouplingControl || control == CouplingControl::OneWayExplicitControl {
        return;
    }
    let scale = fluid.params.rho_water / dims.h;
    let density_scale = if control == CouplingControl::DensityPlus10PctControl { 1.1 } else { 1.0 };
    let non_sym = control == CouplingControl::NonSymmetricJacobianControl;

    for (jac, mass) in jacobians.iter().zip(mass_matrices.iter()) {
        let mut q = [0.0_f64; 6];
        for &(cell, row) in &jac.entries {
            if active[cell] {
                let xc = x[cell];
                for m in 0..6 {
                    q[m] += row[m] * xc;
                }
            }
        }
        let mut w = mass.inv_mul(&q);
        if density_scale != 1.0 {
            for wk in &mut w {
                *wk /= density_scale;
            }
        }
        for &(cell, row) in &jac.entries {
            if active[cell] {
                let mut contrib = dot6(&row, &w);
                if non_sym {
                    // Break J != J^T symmetry strongly by weighting scatter rows asymmetrically by cell parity.
                    let asym = if cell % 2 == 0 { 1.0 } else { 10.0 };
                    contrib *= asym;
                }
                out[cell] += scale * contrib;
            }
        }
    }
}

/// Stamps dynamic [`CoupledRigidBody`] instances onto a [`FluidDims`] grid and builds their
/// consistent cut-cell `6x6` mass-inertia matrices (`Batty 2007` §3.1).
///
/// # Errors
/// Returns [`FluidError`] if any body is invalid, singular / zero-mass (thin shell), or if
/// `base_mask` dimensions do not match `dims`.
pub fn stamp_coupled_bodies(
    dims: FluidDims,
    base_mask: Option<&SolidMask>,
    bodies: &[CoupledRigidBody],
    slip: CouplingSlip,
) -> Result<CoupledStampResult, FluidError> {
    stamp_coupled_bodies_with_control(dims, base_mask, bodies, slip, CouplingControl::None)
}

fn stamp_coupled_bodies_with_control(
    dims: FluidDims,
    base_mask: Option<&SolidMask>,
    bodies: &[CoupledRigidBody],
    _slip: CouplingSlip,
    control: CouplingControl,
) -> Result<CoupledStampResult, FluidError> {
    for body in bodies {
        body.validate()?;
    }
    if let Some(bm) = base_mask
        && bm.dims != dims
    {
        return Err(FluidError::MaskMismatch("base SolidMask dimensions do not match FluidDims".into()));
    }

    let cell_count = dims.cell_count();
    let u_count = dims.u_count();
    let v_count = dims.v_count();
    let w_count = dims.w_count();
    let base_solid = base_mask.map(|m| m.solid.as_slice());

    let mut vol_frac = if let Some(m) = base_mask { m.vol_frac.clone() } else { vec![1.0; cell_count] };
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

    let h = dims.h;
    let inv_h = 1.0 / h;
    let inv_h2 = 1.0 / (h * h);
    let h3 = h * h * h;
    let inv_h3 = 1.0 / h3;

    let mut mass_matrices = Vec::with_capacity(bodies.len());

    for body in bodies {
        let he = body.world_bounding_half_extents();
        let bmin = body.position - he;
        let bmax = body.position + he;

        let i0 = ((bmin.x - dims.origin.x) * inv_h).floor().max(0.0) as usize;
        let j0 = ((bmin.y - dims.origin.y) * inv_h).floor().max(0.0) as usize;
        let k0 = ((bmin.z - dims.origin.z) * inv_h).floor().max(0.0) as usize;
        let i1 = (((bmax.x - dims.origin.x) * inv_h).ceil() as isize).clamp(0, dims.nx as isize) as usize;
        let j1 = (((bmax.y - dims.origin.y) * inv_h).ceil() as isize).clamp(0, dims.ny as isize) as usize;
        let k1 = (((bmax.z - dims.origin.z) * inv_h).ceil() as isize).clamp(0, dims.nz as isize) as usize;

        let mut total_vol = 0.0_f64;
        let mut weighted_pos = Vec3::ZERO;
        let mut inertia = [[0.0_f64; 3]; 3];
        let mut body_cells = 0usize;

        for k in k0..k1 {
            let z0 = dims.origin.z + k as f64 * h;
            let z1 = z0 + h;
            for j in j0..j1 {
                let y0 = dims.origin.y + j as f64 * h;
                let y1 = y0 + h;
                for i in i0..i1 {
                    let c = dims.cell_idx(i, j, k);
                    let x0 = dims.origin.x + i as f64 * h;
                    let x1 = x0 + h;
                    let (vol, centroid) = coupled_cell_volume_and_centroid(body, x0, x1, y0, y1, z0, z1);
                    let fs_raw = (vol * inv_h3).clamp(0.0, 1.0);
                    let fs = if fs_raw <= SOLID_EPS {
                        0.0
                    } else if fs_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        fs_raw
                    };

                    if vol > 1e-18 * h3 {
                        body_cells += 1;
                        let cell_m = body.density_kg_m3 * vol;
                        total_vol += vol;
                        weighted_pos = weighted_pos + centroid * vol;
                        let r = centroid - body.position;
                        let r2 = r.dot(r);
                        let diag_extra = h * h / 6.0;
                        inertia[0][0] += cell_m * (r2 - r.x * r.x + diag_extra);
                        inertia[1][1] += cell_m * (r2 - r.y * r.y + diag_extra);
                        inertia[2][2] += cell_m * (r2 - r.z * r.z + diag_extra);
                        inertia[0][1] -= cell_m * (r.x * r.y);
                        inertia[1][0] -= cell_m * (r.x * r.y);
                        inertia[0][2] -= cell_m * (r.x * r.z);
                        inertia[2][0] -= cell_m * (r.x * r.z);
                        inertia[1][2] -= cell_m * (r.y * r.z);
                        inertia[2][1] -= cell_m * (r.y * r.z);
                    }

                    if !base_solid.is_some_and(|bs| bs[c] != 0) && fs > 0.0 {
                        let avail = vol_frac[c];
                        let added = fs.min(avail);
                        vol_frac[c] = (avail - added).max(0.0);
                    }
                }
            }
        }

        // Stamp face apertures (exact box-plane clipping for rotated boxes; exact moments for others).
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
                    if ax[idx] <= 0.0 {
                        continue;
                    }
                    let xf = dims.origin.x + i as f64 * h;
                    let area = coupled_xface_solid_area(body, xf, y0, y1, z0, z1);
                    let f_raw = (area * inv_h2).clamp(0.0, 1.0);
                    let f_face = if f_raw <= SOLID_EPS {
                        0.0
                    } else if f_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        f_raw
                    };
                    if f_face > 0.0 {
                        ax[idx] = (ax[idx] - f_face).max(0.0);
                    }
                }
            }
        }

        let fj0 = j0.max(1);
        let fj1 = j1.min(dims.ny.saturating_sub(1));
        for k in k0..k1 {
            let z0 = dims.origin.z + k as f64 * h;
            let z1 = z0 + h;
            for j in fj0..=fj1 {
                let yf = dims.origin.y + j as f64 * h;
                for i in i0..i1 {
                    let idx = dims.v_idx(i, j, k);
                    if ay[idx] <= 0.0 {
                        continue;
                    }
                    let x0 = dims.origin.x + i as f64 * h;
                    let x1 = x0 + h;
                    let area = coupled_yface_solid_area(body, yf, x0, x1, z0, z1);
                    let f_raw = (area * inv_h2).clamp(0.0, 1.0);
                    let f_face = if f_raw <= SOLID_EPS {
                        0.0
                    } else if f_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        f_raw
                    };
                    if f_face > 0.0 {
                        ay[idx] = (ay[idx] - f_face).max(0.0);
                    }
                }
            }
        }

        let fk0 = k0.max(1);
        let fk1 = k1.min(dims.nz.saturating_sub(1));
        for k in fk0..=fk1 {
            let zf = dims.origin.z + k as f64 * h;
            for j in j0..j1 {
                let y0 = dims.origin.y + j as f64 * h;
                let y1 = y0 + h;
                for i in i0..i1 {
                    let idx = dims.w_idx(i, j, k);
                    if az[idx] <= 0.0 {
                        continue;
                    }
                    let x0 = dims.origin.x + i as f64 * h;
                    let x1 = x0 + h;
                    let area = coupled_zface_solid_area(body, zf, x0, x1, y0, y1);
                    let f_raw = (area * inv_h2).clamp(0.0, 1.0);
                    let f_face = if f_raw <= SOLID_EPS {
                        0.0
                    } else if f_raw >= 1.0 - SOLID_EPS {
                        1.0
                    } else {
                        f_raw
                    };
                    if f_face > 0.0 {
                        az[idx] = (az[idx] - f_face).max(0.0);
                    }
                }
            }
        }

        let mass_matrix = if control == CouplingControl::InconsistentMassMatrixControl {
            build_analytic_mass_matrix(body)?
        } else {
            if total_vol <= 1e-18 * h3 || body_cells == 0 {
                return Err(FluidError::InvalidParams(
                    "coupled rigid body has zero cut-cell volume (thin shell or outside domain)".into(),
                ));
            }
            let mass_kg = body.density_kg_m3 * total_vol;
            let centre_of_mass = weighted_pos * (1.0 / total_vol);
            let r_cm = centre_of_mass - body.position;
            let mut m = [[0.0_f64; 6]; 6];
            m[0][0] = mass_kg;
            m[1][1] = mass_kg;
            m[2][2] = mass_kg;
            // Upper-right: -m [r_cm]_x; lower-left: +m [r_cm]_x.
            let skew = [
                [0.0, -r_cm.z * mass_kg, r_cm.y * mass_kg],
                [r_cm.z * mass_kg, 0.0, -r_cm.x * mass_kg],
                [-r_cm.y * mass_kg, r_cm.x * mass_kg, 0.0],
            ];
            for row in 0..3 {
                for col in 0..3 {
                    m[row][3 + col] = -skew[row][col];
                    m[3 + row][col] = skew[row][col];
                    m[3 + row][3 + col] = inertia[row][col];
                }
            }
            let inv_matrix = invert_6x6_spd(&m)?;
            CutCellMassMatrix {
                matrix: m,
                inv_matrix,
                mass_kg,
                centre_of_mass,
                inertia_tensor: inertia,
                cell_count: body_cells,
            }
        };
        mass_matrices.push(mass_matrix);
    }

    if let Some(bs) = base_solid {
        for (c, &is_base) in bs.iter().enumerate() {
            if is_base != 0 {
                vol_frac[c] = 0.0;
            }
        }
    }
    for val in ax.iter_mut().chain(ay.iter_mut()).chain(az.iter_mut()) {
        if *val <= SOLID_EPS {
            *val = 0.0;
        } else if *val >= 1.0 - SOLID_EPS {
            *val = 1.0;
        }
    }

    let mut solid = vec![0u8; cell_count];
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
                        vol_frac[c] = 0.0;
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

    let mask = SolidMask { dims, solid, ax, ay, az, vol_frac };
    Ok(CoupledStampResult { mask, mass_matrices })
}

fn build_analytic_mass_matrix(body: &CoupledRigidBody) -> Result<CutCellMassMatrix, FluidError> {
    let mass_kg = body.shape.analytic_volume() * body.density_kg_m3;
    let i_local = match body.shape {
        BodyShape::Sphere { radius } => {
            let v = 0.4 * mass_kg * radius * radius;
            [v, v, v]
        }
        BodyShape::Box { half_extents } => {
            let lx = 2.0 * half_extents.x;
            let ly = 2.0 * half_extents.y;
            let lz = 2.0 * half_extents.z;
            [
                mass_kg * (ly * ly + lz * lz) / 12.0,
                mass_kg * (lx * lx + lz * lz) / 12.0,
                mass_kg * (lx * lx + ly * ly) / 12.0,
            ]
        }
        BodyShape::Cylinder { radius, half_height } => {
            let lz = 2.0 * half_height;
            let it = mass_kg * (3.0 * radius * radius + lz * lz) / 12.0;
            let iz = 0.5 * mass_kg * radius * radius;
            [it, it, iz]
        }
    };
    let r = body.orientation.to_matrix();
    let mut inertia = [[0.0_f64; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            inertia[row][col] = r[row][0] * i_local[0] * r[col][0]
                + r[row][1] * i_local[1] * r[col][1]
                + r[row][2] * i_local[2] * r[col][2];
        }
    }
    let mut m = [[0.0_f64; 6]; 6];
    m[0][0] = mass_kg;
    m[1][1] = mass_kg;
    m[2][2] = mass_kg;
    for row in 0..3 {
        for col in 0..3 {
            m[3 + row][3 + col] = inertia[row][col];
        }
    }
    let inv_matrix = invert_6x6_spd(&m)?;
    Ok(CutCellMassMatrix {
        matrix: m,
        inv_matrix,
        mass_kg,
        centre_of_mass: body.position,
        inertia_tensor: inertia,
        cell_count: 1,
    })
}

/// Inverts a symmetric positive-definite `6x6` matrix via Cholesky factorisation `M = L L^T`.
///
/// Rejects non-finite, asymmetric, singular, or non-positive-definite matrices (such as thin shells
/// or zero-mass bodies) with [`FluidError::InvalidParams`].
///
/// # Errors
/// Returns [`FluidError::InvalidParams`] if `m` is not finite, symmetric, and strictly positive-definite.
pub fn invert_6x6_spd(m: &[[f64; 6]; 6]) -> Result<[[f64; 6]; 6], FluidError> {
    let mut max_diag = 0.0_f64;
    for (i, row) in m.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(FluidError::InvalidParams("6x6 matrix contains non-finite entry".into()));
            }
            if i == j {
                max_diag = max_diag.max(val);
            }
        }
    }
    if max_diag <= 0.0 {
        return Err(FluidError::InvalidParams(
            "6x6 mass-inertia matrix has non-positive diagonal (zero-mass or thin shell)".into(),
        ));
    }

    let mut a = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let diff = (m[i][j] - m[j][i]).abs();
            if diff > 1e-10 * (1.0 + m[i][i].abs() + m[j][j].abs()) {
                return Err(FluidError::InvalidParams("6x6 mass-inertia matrix is not symmetric".into()));
            }
            a[i][j] = 0.5 * (m[i][j] + m[j][i]);
        }
    }

    let mut l = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        let mut diag = a[i][i];
        for &lik in l[i].iter().take(i) {
            diag -= lik * lik;
        }
        let scale = a[i][i].abs().max(1e-30);
        if !diag.is_finite() || diag <= 1e-14 * scale {
            return Err(FluidError::InvalidParams(
                "6x6 mass-inertia matrix is not strictly positive definite (thin shell or singular)".into(),
            ));
        }
        l[i][i] = diag.sqrt();
        let inv_lii = 1.0 / l[i][i];
        for j in (i + 1)..6 {
            let mut sum = a[j][i];
            for k in 0..i {
                sum -= l[j][k] * l[i][k];
            }
            l[j][i] = sum * inv_lii;
        }
    }

    let mut inv = [[0.0_f64; 6]; 6];
    for col in 0..6 {
        let mut y = [0.0_f64; 6];
        for i in 0..6 {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                sum -= l[i][k] * y[k];
            }
            y[i] = sum / l[i][i];
        }
        let mut x = [0.0_f64; 6];
        for i in (0..6).rev() {
            let mut sum = y[i];
            for k in (i + 1)..6 {
                sum -= l[k][i] * x[k];
            }
            x[i] = sum / l[i][i];
        }
        for (inv_row, &xi) in inv.iter_mut().zip(x.iter()) {
            inv_row[col] = xi;
        }
    }
    for i in 0..6 {
        for j in (i + 1)..6 {
            let sym = 0.5 * (inv[i][j] + inv[j][i]);
            inv[i][j] = sym;
            inv[j][i] = sym;
        }
    }
    Ok(inv)
}

#[inline]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn mat6_mul_vec6(m: &[[f64; 6]; 6], v: &[f64; 6]) -> [f64; 6] {
    [dot6(&m[0], v), dot6(&m[1], v), dot6(&m[2], v), dot6(&m[3], v), dot6(&m[4], v), dot6(&m[5], v)]
}

#[inline]
fn overlap_1d(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    (a1.min(b1) - a0.max(b0)).max(0.0)
}

#[inline]
fn overlap_1d_and_mid(a0: f64, a1: f64, b0: f64, b1: f64) -> (f64, f64) {
    let lo = a0.max(b0);
    let hi = a1.min(b1);
    if hi <= lo { (0.0, 0.5 * (b0 + b1)) } else { (hi - lo, 0.5 * (lo + hi)) }
}

/// Exact volume and world centroid of the intersection between `body` and cell `[x0,x1]x[y0,y1]x[z0,z1]`.
#[allow(clippy::too_many_arguments)]
fn coupled_cell_volume_and_centroid(
    body: &CoupledRigidBody,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
) -> (f64, Vec3) {
    let c = body.position;
    let cell_centre = Vec3::new(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1));
    match body.shape {
        BodyShape::Box { half_extents } => {
            if body.orientation.is_identity() {
                let (dx, mx) = overlap_1d_and_mid(c.x - half_extents.x, c.x + half_extents.x, x0, x1);
                let (dy, my) = overlap_1d_and_mid(c.y - half_extents.y, c.y + half_extents.y, y0, y1);
                let (dz, mz) = overlap_1d_and_mid(c.z - half_extents.z, c.z + half_extents.z, z0, z1);
                (dx * dy * dz, Vec3::new(mx, my, mz))
            } else {
                oriented_box_cell_volume_and_centroid(body, half_extents, x0, x1, y0, y1, z0, z1)
            }
        }
        BodyShape::Cylinder { radius, half_height } => {
            if body.orientation.is_identity() {
                let (dz, mz) = overlap_1d_and_mid(c.z - half_height, c.z + half_height, z0, z1);
                if dz <= 0.0 {
                    return (0.0, cell_centre);
                }
                let (area, mx, my) = circle_rect_moments(c.x, c.y, radius, x0, x1, y0, y1);
                if area <= 0.0 {
                    return (0.0, cell_centre);
                }
                (area * dz, Vec3::new(c.x + mx / area, c.y + my / area, mz))
            } else {
                // 8x8x8 Gauss-Legendre fallback for tilted cylinder.
                let mut vol = 0.0_f64;
                let mut mom = Vec3::ZERO;
                let hx = 0.5 * (x1 - x0);
                let hy = 0.5 * (y1 - y0);
                let hz = 0.5 * (z1 - z0);
                let jac = hx * hy * hz;
                for (&nz_n, &wz) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                    let z = cell_centre.z + hz * nz_n;
                    for (&ny_n, &wy) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                        let y = cell_centre.y + hy * ny_n;
                        for (&nx_n, &wx) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                            let x = cell_centre.x + hx * nx_n;
                            let p = Vec3::new(x, y, z);
                            if body.sdf_world(p) <= 0.0 {
                                let w = wx * wy * wz * jac;
                                vol += w;
                                mom = mom + p * w;
                            }
                        }
                    }
                }
                if vol > 0.0 { (vol, mom * (1.0 / vol)) } else { (0.0, cell_centre) }
            }
        }
        BodyShape::Sphere { radius } => {
            sphere_cell_solid_volume_and_centroid(c.x, c.y, c.z, radius, x0, x1, y0, y1, z0, z1)
        }
    }
}

/// Exact convex polyhedron clipping of cell `[x0, x1] x [y0, y1] x [z0, z1]` against an oriented box.
#[allow(clippy::too_many_arguments)]
fn oriented_box_cell_volume_and_centroid(
    body: &CoupledRigidBody,
    he: Vec3,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
) -> (f64, Vec3) {
    let ref_pt = Vec3::new(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1));
    let axes = [
        body.orientation.rotate(Vec3::X),
        body.orientation.rotate(Vec3::Y),
        body.orientation.rotate(Vec3::Z),
    ];
    let box_planes = [
        (axes[0], axes[0].dot(body.position) + he.x),
        (-axes[0], (-axes[0]).dot(body.position) + he.x),
        (axes[1], axes[1].dot(body.position) + he.y),
        (-axes[1], (-axes[1]).dot(body.position) + he.y),
        (axes[2], axes[2].dot(body.position) + he.z),
        (-axes[2], (-axes[2]).dot(body.position) + he.z),
    ];
    let cell_planes =
        [(Vec3::X, x1), (-Vec3::X, -x0), (Vec3::Y, y1), (-Vec3::Y, -y0), (Vec3::Z, z1), (-Vec3::Z, -z0)];

    let mut total_vol6 = 0.0_f64;
    let mut moment_sum = Vec3::ZERO;
    let h = (x1 - x0).max(y1 - y0).max(z1 - z0);

    let accum_poly = |poly: &[Vec3], vol6: &mut f64, mom: &mut Vec3| {
        if poly.len() < 3 {
            return;
        }
        let a = poly[0] - ref_pt;
        for idx in 1..(poly.len() - 1) {
            let b = poly[idx] - ref_pt;
            let c = poly[idx + 1] - ref_pt;
            let dv6 = a.dot(b.cross(c));
            *vol6 += dv6;
            *mom = *mom + (a + b + c) * (dv6 / 24.0);
        }
    };

    // 1. Clip each of the 6 cell faces against the 6 box planes.
    let cell_faces = [
        [Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1), Vec3::new(x1, y0, z1)],
        [Vec3::new(x0, y0, z0), Vec3::new(x0, y0, z1), Vec3::new(x0, y1, z1), Vec3::new(x0, y1, z0)],
        [Vec3::new(x0, y1, z0), Vec3::new(x0, y1, z1), Vec3::new(x1, y1, z1), Vec3::new(x1, y1, z0)],
        [Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y0, z1), Vec3::new(x0, y0, z1)],
        [Vec3::new(x0, y0, z1), Vec3::new(x1, y0, z1), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1)],
        [Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y0, z0)],
    ];
    for face in &cell_faces {
        let mut buf = [Vec3::ZERO; 16];
        buf[..4].copy_from_slice(face);
        let mut n = 4usize;
        for &(pn, pd) in &box_planes {
            n = clip_poly_halfspace(&mut buf, n, pn, pd);
            if n < 3 {
                break;
            }
        }
        accum_poly(&buf[..n], &mut total_vol6, &mut moment_sum);
    }

    // 2. Clip each of the 6 box faces against the 6 cell planes (skipping coplanar cell faces).
    for (face_idx, &(bn, bd)) in box_planes.iter().enumerate() {
        let coplanar =
            cell_planes.iter().any(|&(cn, cd)| bn.dot(cn) > 1.0 - 1e-12 && (bd - cd).abs() <= 1e-12 * h);
        if coplanar {
            continue;
        }
        let corners = box_face_corners(body, he, face_idx);
        let mut buf = [Vec3::ZERO; 16];
        buf[..4].copy_from_slice(&corners);
        let mut n = 4usize;
        for &(pn, pd) in &cell_planes {
            n = clip_poly_halfspace(&mut buf, n, pn, pd);
            if n < 3 {
                break;
            }
        }
        accum_poly(&buf[..n], &mut total_vol6, &mut moment_sum);
    }

    let vol = (total_vol6 / 6.0).max(0.0);
    if vol <= 1e-18 * h * h * h { (0.0, ref_pt) } else { (vol, ref_pt + moment_sum * (1.0 / vol)) }
}

/// Returns the 4 CCW world corners (outward normal via right-hand rule) of box face `0..6`.
fn box_face_corners(body: &CoupledRigidBody, he: Vec3, face_idx: usize) -> [Vec3; 4] {
    let (local_c, local_u, local_v) = match face_idx {
        0 => (Vec3::new(he.x, 0.0, 0.0), Vec3::new(0.0, he.y, 0.0), Vec3::new(0.0, 0.0, he.z)),
        1 => (Vec3::new(-he.x, 0.0, 0.0), Vec3::new(0.0, 0.0, he.z), Vec3::new(0.0, he.y, 0.0)),
        2 => (Vec3::new(0.0, he.y, 0.0), Vec3::new(0.0, 0.0, he.z), Vec3::new(he.x, 0.0, 0.0)),
        3 => (Vec3::new(0.0, -he.y, 0.0), Vec3::new(he.x, 0.0, 0.0), Vec3::new(0.0, 0.0, he.z)),
        4 => (Vec3::new(0.0, 0.0, he.z), Vec3::new(he.x, 0.0, 0.0), Vec3::new(0.0, he.y, 0.0)),
        _ => (Vec3::new(0.0, 0.0, -he.z), Vec3::new(0.0, he.y, 0.0), Vec3::new(he.x, 0.0, 0.0)),
    };
    let c = body.position + body.orientation.rotate(local_c);
    let u = body.orientation.rotate(local_u);
    let v = body.orientation.rotate(local_v);
    [c - u - v, c + u - v, c + u + v, c - u + v]
}

fn box_face_outward_normal(body: &CoupledRigidBody, face_idx: usize) -> Vec3 {
    let local_n = match face_idx {
        0 => Vec3::X,
        1 => -Vec3::X,
        2 => Vec3::Y,
        3 => -Vec3::Y,
        4 => Vec3::Z,
        _ => -Vec3::Z,
    };
    body.orientation.rotate(local_n)
}

/// Clips a convex polygon `pts[..n]` (up to 16 vertices) against half-space `normal . x <= rhs`
/// using stack-only buffers.
fn clip_poly_halfspace(pts: &mut [Vec3; 16], n: usize, normal: Vec3, rhs: f64) -> usize {
    if n < 3 {
        return 0;
    }
    let mut out = [Vec3::ZERO; 16];
    let mut out_n = 0usize;
    let eps = 1e-13 * (1.0 + rhs.abs());

    let mut prev = pts[n - 1];
    let mut prev_d = normal.dot(prev) - rhs;
    let mut prev_in = prev_d <= eps;

    for &curr in &pts[..n] {
        let curr_d = normal.dot(curr) - rhs;
        let curr_in = curr_d <= eps;
        if curr_in {
            if !prev_in && out_n < 16 {
                let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
                out[out_n] = prev + (curr - prev) * t;
                out_n += 1;
            }
            if out_n < 16 {
                out[out_n] = curr;
                out_n += 1;
            }
        } else if prev_in && out_n < 16 {
            let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
            out[out_n] = prev + (curr - prev) * t;
            out_n += 1;
        }
        prev = curr;
        prev_d = curr_d;
        prev_in = curr_in;
    }

    pts[..out_n].copy_from_slice(&out[..out_n]);
    out_n
}

/// Computes `(area, centroid)` of a 3D planar convex polygon `poly[..n]`.
fn polygon_area_and_centroid(poly: &[Vec3]) -> (f64, Vec3) {
    if poly.len() < 3 {
        return (0.0, Vec3::ZERO);
    }
    let p0 = poly[0];
    let mut area_vec = Vec3::ZERO;
    let mut area_sum = 0.0_f64;
    let mut weighted_c = Vec3::ZERO;
    // First find polygon normal direction from first non-degenerate triangle.
    for idx in 1..(poly.len() - 1) {
        area_vec = area_vec + (poly[idx] - p0).cross(poly[idx + 1] - p0);
    }
    let total_norm = area_vec.length();
    if total_norm <= 1e-30 {
        return (0.0, p0);
    }
    let unit_n = area_vec * (1.0 / total_norm);
    for idx in 1..(poly.len() - 1) {
        let tri_c = (p0 + poly[idx] + poly[idx + 1]) * (1.0 / 3.0);
        let tri_area = 0.5 * (poly[idx] - p0).cross(poly[idx + 1] - p0).dot(unit_n);
        area_sum += tri_area;
        weighted_c = weighted_c + tri_c * tri_area;
    }
    if area_sum <= 1e-30 { (0.0, p0) } else { (area_sum, weighted_c * (1.0 / area_sum)) }
}

fn coupled_xface_solid_area(body: &CoupledRigidBody, xf: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> f64 {
    let c = body.position;
    match body.shape {
        BodyShape::Box { half_extents } => {
            if body.orientation.is_identity() {
                if xf < c.x - half_extents.x || xf > c.x + half_extents.x {
                    return 0.0;
                }
                overlap_1d(c.y - half_extents.y, c.y + half_extents.y, y0, y1)
                    * overlap_1d(c.z - half_extents.z, c.z + half_extents.z, z0, z1)
            } else {
                let rect = [
                    Vec3::new(xf, y0, z0),
                    Vec3::new(xf, y1, z0),
                    Vec3::new(xf, y1, z1),
                    Vec3::new(xf, y0, z1),
                ];
                clip_rect_against_oriented_box(body, half_extents, &rect)
            }
        }
        BodyShape::Cylinder { radius, half_height } => {
            if body.orientation.is_identity() {
                let dx = (xf - c.x).abs();
                if dx >= radius {
                    return 0.0;
                }
                let dz = overlap_1d(c.z - half_height, c.z + half_height, z0, z1);
                let half_chord = (radius * radius - dx * dx).max(0.0).sqrt();
                overlap_1d(c.y - half_chord, c.y + half_chord, y0, y1) * dz
            } else {
                gl8_face_area(|y, z| body.sdf_world(Vec3::new(xf, y, z)) <= 0.0, y0, y1, z0, z1)
            }
        }
        BodyShape::Sphere { radius } => {
            let dx = xf - c.x;
            let r2 = radius * radius - dx * dx;
            if r2 <= 0.0 { 0.0 } else { circle_rect_moments(c.y, c.z, r2.sqrt(), y0, y1, z0, z1).0 }
        }
    }
}

fn coupled_yface_solid_area(body: &CoupledRigidBody, yf: f64, x0: f64, x1: f64, z0: f64, z1: f64) -> f64 {
    let c = body.position;
    match body.shape {
        BodyShape::Box { half_extents } => {
            if body.orientation.is_identity() {
                if yf < c.y - half_extents.y || yf > c.y + half_extents.y {
                    return 0.0;
                }
                overlap_1d(c.x - half_extents.x, c.x + half_extents.x, x0, x1)
                    * overlap_1d(c.z - half_extents.z, c.z + half_extents.z, z0, z1)
            } else {
                let rect = [
                    Vec3::new(x0, yf, z0),
                    Vec3::new(x1, yf, z0),
                    Vec3::new(x1, yf, z1),
                    Vec3::new(x0, yf, z1),
                ];
                clip_rect_against_oriented_box(body, half_extents, &rect)
            }
        }
        BodyShape::Cylinder { radius, half_height } => {
            if body.orientation.is_identity() {
                let dy = (yf - c.y).abs();
                if dy >= radius {
                    return 0.0;
                }
                let dz = overlap_1d(c.z - half_height, c.z + half_height, z0, z1);
                let half_chord = (radius * radius - dy * dy).max(0.0).sqrt();
                overlap_1d(c.x - half_chord, c.x + half_chord, x0, x1) * dz
            } else {
                gl8_face_area(|x, z| body.sdf_world(Vec3::new(x, yf, z)) <= 0.0, x0, x1, z0, z1)
            }
        }
        BodyShape::Sphere { radius } => {
            let dy = yf - c.y;
            let r2 = radius * radius - dy * dy;
            if r2 <= 0.0 { 0.0 } else { circle_rect_moments(c.x, c.z, r2.sqrt(), x0, x1, z0, z1).0 }
        }
    }
}

fn coupled_zface_solid_area(body: &CoupledRigidBody, zf: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    let c = body.position;
    match body.shape {
        BodyShape::Box { half_extents } => {
            if body.orientation.is_identity() {
                if zf < c.z - half_extents.z || zf > c.z + half_extents.z {
                    return 0.0;
                }
                overlap_1d(c.x - half_extents.x, c.x + half_extents.x, x0, x1)
                    * overlap_1d(c.y - half_extents.y, c.y + half_extents.y, y0, y1)
            } else {
                let rect = [
                    Vec3::new(x0, y0, zf),
                    Vec3::new(x1, y0, zf),
                    Vec3::new(x1, y1, zf),
                    Vec3::new(x0, y1, zf),
                ];
                clip_rect_against_oriented_box(body, half_extents, &rect)
            }
        }
        BodyShape::Cylinder { radius, half_height } => {
            if body.orientation.is_identity() {
                if zf < c.z - half_height || zf > c.z + half_height {
                    return 0.0;
                }
                circle_rect_moments(c.x, c.y, radius, x0, x1, y0, y1).0
            } else {
                gl8_face_area(|x, y| body.sdf_world(Vec3::new(x, y, zf)) <= 0.0, x0, x1, y0, y1)
            }
        }
        BodyShape::Sphere { radius } => {
            let dz = zf - c.z;
            let r2 = radius * radius - dz * dz;
            if r2 <= 0.0 { 0.0 } else { circle_rect_moments(c.x, c.y, r2.sqrt(), x0, x1, y0, y1).0 }
        }
    }
}

fn clip_rect_against_oriented_box(body: &CoupledRigidBody, he: Vec3, rect: &[Vec3; 4]) -> f64 {
    let axes = [
        body.orientation.rotate(Vec3::X),
        body.orientation.rotate(Vec3::Y),
        body.orientation.rotate(Vec3::Z),
    ];
    let planes = [
        (axes[0], axes[0].dot(body.position) + he.x),
        (-axes[0], (-axes[0]).dot(body.position) + he.x),
        (axes[1], axes[1].dot(body.position) + he.y),
        (-axes[1], (-axes[1]).dot(body.position) + he.y),
        (axes[2], axes[2].dot(body.position) + he.z),
        (-axes[2], (-axes[2]).dot(body.position) + he.z),
    ];
    let mut buf = [Vec3::ZERO; 16];
    buf[..4].copy_from_slice(rect);
    let mut n = 4usize;
    for &(pn, pd) in &planes {
        n = clip_poly_halfspace(&mut buf, n, pn, pd);
        if n < 3 {
            return 0.0;
        }
    }
    polygon_area_and_centroid(&buf[..n]).0
}

fn gl8_face_area<F: Fn(f64, f64) -> bool>(inside: F, a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    let ha = 0.5 * (a1 - a0);
    let hb = 0.5 * (b1 - b0);
    let ma = 0.5 * (a0 + a1);
    let mb = 0.5 * (b0 + b1);
    let mut area = 0.0_f64;
    for (&nb, &wb) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
        let bv = mb + hb * nb;
        for (&na, &wa) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
            let av = ma + ha * na;
            if inside(av, bv) {
                area += wa * wb;
            }
        }
    }
    area * ha * hb
}

/// Evaluates the exact wet boundary-patch Jacobian `J_b` and hydrostatic wrench `f_ref`.
#[allow(clippy::too_many_arguments)]
fn accumulate_wet_patch_jacobian(
    fluid: &ClsvofGrid,
    body: &CoupledRigidBody,
    rho_w: f64,
    g_vec: Vec3,
    ref_point: Vec3,
    jac: &mut CouplingJacobian,
    scratch: &mut [[f64; 6]],
    seen: &mut [usize],
    epoch: usize,
) {
    let dims = fluid.dims;
    let h = dims.h;
    let planes = fluid.plic_planes();

    let add_cell_polygon = |c: usize,
                            poly: &[Vec3],
                            n_into: Vec3,
                            jac: &mut CouplingJacobian,
                            scratch: &mut [[f64; 6]],
                            seen: &mut [usize]| {
        if poly.len() < 3 {
            return;
        }
        let p0 = poly[0];
        let mut area_total = 0.0_f64;
        let mut weighted_c = Vec3::ZERO;
        // 3-point edge-midpoint quadrature on each triangle integrates linear F_ref AND quadratic
        // tau_ref = int p_ref(x) * ((x - x_b) x n_into) dA exactly to machine precision.
        for idx in 1..(poly.len() - 1) {
            let p1 = poly[idx];
            let p2 = poly[idx + 1];
            let tri_n = (p1 - p0).cross(p2 - p0);
            let tri_a = 0.5 * tri_n.length();
            if tri_a <= 1e-30 {
                continue;
            }
            area_total += tri_a;
            weighted_c = weighted_c + ((p0 + p1 + p2) * (tri_a / 3.0));
            let w = tri_a / 3.0;
            let mids = [(p0 + p1) * 0.5, (p1 + p2) * 0.5, (p2 + p0) * 0.5];
            for m_pt in mids {
                let p_ref = rho_w * g_vec.dot(m_pt - ref_point);
                let tau_dir = (m_pt - body.position).cross(n_into);
                jac.f_ref[0] += w * p_ref * n_into.x;
                jac.f_ref[1] += w * p_ref * n_into.y;
                jac.f_ref[2] += w * p_ref * n_into.z;
                jac.f_ref[3] += w * p_ref * tau_dir.x;
                jac.f_ref[4] += w * p_ref * tau_dir.y;
                jac.f_ref[5] += w * p_ref * tau_dir.z;
            }
        }
        if area_total <= 0.0 {
            return;
        }
        let x_s = weighted_c * (1.0 / area_total);
        let tau_dir = (x_s - body.position).cross(n_into);
        if fluid.is_liquid_cell(c) {
            if seen[c] != epoch {
                seen[c] = epoch;
                scratch[c] = [0.0; 6];
            }
            scratch[c][0] += area_total * n_into.x;
            scratch[c][1] += area_total * n_into.y;
            scratch[c][2] += area_total * n_into.z;
            scratch[c][3] += area_total * tau_dir.x;
            scratch[c][4] += area_total * tau_dir.y;
            scratch[c][5] += area_total * tau_dir.z;
        }
    };

    let add_cell_row = |c: usize,
                        d_a: f64,
                        x_s: Vec3,
                        n_into: Vec3,
                        jac: &mut CouplingJacobian,
                        scratch: &mut [[f64; 6]],
                        seen: &mut [usize]| {
        if d_a <= 0.0 {
            return;
        }
        let p_ref = rho_w * g_vec.dot(x_s - ref_point);
        let r = x_s - body.position;
        let tau_dir = r.cross(n_into);
        jac.f_ref[0] += d_a * p_ref * n_into.x;
        jac.f_ref[1] += d_a * p_ref * n_into.y;
        jac.f_ref[2] += d_a * p_ref * n_into.z;
        jac.f_ref[3] += d_a * p_ref * tau_dir.x;
        jac.f_ref[4] += d_a * p_ref * tau_dir.y;
        jac.f_ref[5] += d_a * p_ref * tau_dir.z;

        if fluid.is_liquid_cell(c) {
            if seen[c] != epoch {
                seen[c] = epoch;
                scratch[c] = [0.0; 6];
            }
            scratch[c][0] += d_a * n_into.x;
            scratch[c][1] += d_a * n_into.y;
            scratch[c][2] += d_a * n_into.z;
            scratch[c][3] += d_a * tau_dir.x;
            scratch[c][4] += d_a * tau_dir.y;
            scratch[c][5] += d_a * tau_dir.z;
        }
    };

    match body.shape {
        BodyShape::Box { half_extents } => {
            let eps = 1e-9 * h;
            let inv_h = 1.0 / h;
            for face_idx in 0..6 {
                let corners = box_face_corners(body, half_extents, face_idx);
                let n_out = box_face_outward_normal(body, face_idx);
                let n_into = -n_out;
                let mut fmin = corners[0];
                let mut fmax = corners[0];
                for &pt in &corners[1..] {
                    fmin = Vec3::new(fmin.x.min(pt.x), fmin.y.min(pt.y), fmin.z.min(pt.z));
                    fmax = Vec3::new(fmax.x.max(pt.x), fmax.y.max(pt.y), fmax.z.max(pt.z));
                }
                let i0 = (((fmin.x - dims.origin.x) * inv_h).floor() as isize - 1).max(0) as usize;
                let j0 = (((fmin.y - dims.origin.y) * inv_h).floor() as isize - 1).max(0) as usize;
                let k0 = (((fmin.z - dims.origin.z) * inv_h).floor() as isize - 1).max(0) as usize;
                let i1 = (((fmax.x - dims.origin.x) * inv_h).ceil() as isize + 1).clamp(0, dims.nx as isize)
                    as usize;
                let j1 = (((fmax.y - dims.origin.y) * inv_h).ceil() as isize + 1).clamp(0, dims.ny as isize)
                    as usize;
                let k1 = (((fmax.z - dims.origin.z) * inv_h).ceil() as isize + 1).clamp(0, dims.nz as isize)
                    as usize;

                for k in k0..k1 {
                    let z0 = dims.origin.z + k as f64 * h;
                    let z1 = z0 + h;
                    for j in j0..j1 {
                        let y0 = dims.origin.y + j as f64 * h;
                        let y1 = y0 + h;
                        for i in i0..i1 {
                            let x0 = dims.origin.x + i as f64 * h;
                            let x1 = x0 + h;
                            let mut buf = [Vec3::ZERO; 16];
                            buf[..4].copy_from_slice(&corners);
                            let mut n = 4usize;
                            for &(pn, pd) in &[
                                (Vec3::X, x1),
                                (-Vec3::X, -x0),
                                (Vec3::Y, y1),
                                (-Vec3::Y, -y0),
                                (Vec3::Z, z1),
                                (-Vec3::Z, -z0),
                            ] {
                                n = clip_poly_halfspace(&mut buf, n, pn, pd);
                                if n < 3 {
                                    break;
                                }
                            }
                            if n < 3 {
                                continue;
                            }
                            let (area_cell, cent_cell) = polygon_area_and_centroid(&buf[..n]);
                            if area_cell <= 1e-14 * h * h {
                                continue;
                            }
                            // Probe just outside the face so boundary-aligned patches belong to a unique
                            // exterior cell `(pi, pj, pk)`.
                            let probe = cent_cell + n_out * eps;
                            let pi_s = ((probe.x - dims.origin.x) * inv_h).floor() as isize;
                            let pj_s = ((probe.y - dims.origin.y) * inv_h).floor() as isize;
                            let pk_s = ((probe.z - dims.origin.z) * inv_h).floor() as isize;
                            if pi_s < 0
                                || pj_s < 0
                                || pk_s < 0
                                || pi_s >= dims.nx as isize
                                || pj_s >= dims.ny as isize
                                || pk_s >= dims.nz as isize
                            {
                                continue;
                            }
                            let (pi, pj, pk) = (pi_s as usize, pj_s as usize, pk_s as usize);
                            if (pi, pj, pk) != (i, j, k) {
                                continue;
                            }

                            let c_own = dims.cell_idx(pi, pj, pk);
                            let c_fluid = if fluid.mask.solid[c_own] == 0 {
                                Some(c_own)
                            } else {
                                find_open_cell_along_normal(fluid, cent_cell, n_out, h)
                            };
                            let Some(cf) = c_fluid else {
                                continue;
                            };

                            // Clip sub-patch against the free surface only if `cf` is genuinely on the free surface.
                            let f_cf = fluid.fill[cf];
                            if f_cf <= 1e-12 {
                                continue;
                            }
                            if f_cf < 1.0 - 1e-12 && has_air_neighbour_or_half_empty(fluid, cf) {
                                if let Some(plane) = planes[cf] {
                                    let fi = cf % dims.nx;
                                    let fj = (cf / dims.nx) % dims.ny;
                                    let fk = cf / (dims.nx * dims.ny);
                                    let cc = dims.cell_centre(fi, fj, fk);
                                    let d0 = -plane.signed_dist_centre_m;
                                    let rhs = plane.normal.dot(cc) + d0;
                                    n = clip_poly_halfspace(&mut buf, n, plane.normal, rhs);
                                    if n < 3 {
                                        continue;
                                    }
                                    add_cell_polygon(cf, &buf[..n], n_into, jac, scratch, seen);
                                    continue;
                                } else if fluid.phi_ls[cf] >= 0.0 {
                                    continue;
                                }
                            }
                            add_cell_polygon(cf, &buf[..n], n_into, jac, scratch, seen);
                        }
                    }
                }
            }
        }
        BodyShape::Sphere { radius } => {
            let n_phi = 32usize;
            let d_phi = 2.0 * std::f64::consts::PI / n_phi as f64;
            let r2 = radius * radius;
            for (&mu, &w_mu) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
                let sin_th = (1.0 - mu * mu).max(0.0).sqrt();
                let d_a = r2 * w_mu * d_phi;
                for p_idx in 0..n_phi {
                    let phi = (p_idx as f64 + 0.5) * d_phi;
                    let (sp, cp) = phi.sin_cos();
                    let n_out = Vec3::new(sin_th * cp, sin_th * sp, mu);
                    let x_s = body.position + n_out * radius;
                    if let Some(cf) = locate_patch_liquid_cell(fluid, x_s, n_out)
                        && is_patch_wet(fluid, cf, x_s, planes)
                    {
                        add_cell_row(cf, d_a, x_s, -n_out, jac, scratch, seen);
                    }
                }
            }
        }
        BodyShape::Cylinder { radius, half_height } => {
            let n_phi = 32usize;
            let d_phi = 2.0 * std::f64::consts::PI / n_phi as f64;
            // Top & bottom caps.
            for &sign in &[-1.0_f64, 1.0_f64] {
                let n_out = body.orientation.rotate(Vec3::new(0.0, 0.0, sign));
                for (&xi, &w_r) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                    let r = 0.5 * radius * (xi + 1.0);
                    let d_a = 0.5 * radius * r * w_r * d_phi;
                    for p_idx in 0..n_phi {
                        let phi = (p_idx as f64 + 0.5) * d_phi;
                        let (sp, cp) = phi.sin_cos();
                        let x_local = Vec3::new(r * cp, r * sp, sign * half_height);
                        let x_s = body.position + body.orientation.rotate(x_local);
                        if let Some(cf) = locate_patch_liquid_cell(fluid, x_s, n_out)
                            && is_patch_wet(fluid, cf, x_s, planes)
                        {
                            add_cell_row(cf, d_a, x_s, -n_out, jac, scratch, seen);
                        }
                    }
                }
            }
            // Barrel.
            for (&zeta, &w_z) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                let z = half_height * zeta;
                let d_a = half_height * radius * w_z * d_phi;
                for p_idx in 0..n_phi {
                    let phi = (p_idx as f64 + 0.5) * d_phi;
                    let (sp, cp) = phi.sin_cos();
                    let n_local = Vec3::new(cp, sp, 0.0);
                    let n_out = body.orientation.rotate(n_local);
                    let x_s = body.position + body.orientation.rotate(Vec3::new(radius * cp, radius * sp, z));
                    if let Some(cf) = locate_patch_liquid_cell(fluid, x_s, n_out)
                        && is_patch_wet(fluid, cf, x_s, planes)
                    {
                        add_cell_row(cf, d_a, x_s, -n_out, jac, scratch, seen);
                    }
                }
            }
        }
    }
}

fn has_air_neighbour_or_half_empty(fluid: &ClsvofGrid, c: usize) -> bool {
    if fluid.fill[c] < 0.5 {
        return true;
    }
    let dims = fluid.dims;
    let (nx, ny, nz) = (dims.nx, dims.ny, dims.nz);
    let i = c % nx;
    let j = (c / nx) % ny;
    let k = c / (nx * ny);
    let nbs = [
        (i > 0).then(|| dims.cell_idx(i - 1, j, k)),
        (i + 1 < nx).then(|| dims.cell_idx(i + 1, j, k)),
        (j > 0).then(|| dims.cell_idx(i, j - 1, k)),
        (j + 1 < ny).then(|| dims.cell_idx(i, j + 1, k)),
        (k > 0).then(|| dims.cell_idx(i, j, k - 1)),
        (k + 1 < nz).then(|| dims.cell_idx(i, j, k + 1)),
    ];
    nbs.into_iter().flatten().any(|nb| fluid.mask.solid[nb] == 0 && fluid.fill[nb] < 0.5)
}

fn find_open_cell_along_normal(fluid: &ClsvofGrid, x_s: Vec3, n_out: Vec3, h: f64) -> Option<usize> {
    let dims = fluid.dims;
    let inv_h = 1.0 / h;
    for &dist in &[0.5 * h, h, 1.25 * h] {
        let p = x_s + n_out * dist;
        let i = ((p.x - dims.origin.x) * inv_h).floor() as isize;
        let j = ((p.y - dims.origin.y) * inv_h).floor() as isize;
        let k = ((p.z - dims.origin.z) * inv_h).floor() as isize;
        if i >= 0 && j >= 0 && k >= 0 && i < dims.nx as isize && j < dims.ny as isize && k < dims.nz as isize
        {
            let c = dims.cell_idx(i as usize, j as usize, k as usize);
            if fluid.mask.solid[c] == 0 {
                return Some(c);
            }
        }
    }
    None
}

fn locate_patch_liquid_cell(fluid: &ClsvofGrid, x_s: Vec3, n_out: Vec3) -> Option<usize> {
    let dims = fluid.dims;
    let h = dims.h;
    let inv_h = 1.0 / h;
    for &dist in &[1e-7 * h, 0.5 * h, h] {
        let p = x_s + n_out * dist;
        let i = ((p.x - dims.origin.x) * inv_h).floor() as isize;
        let j = ((p.y - dims.origin.y) * inv_h).floor() as isize;
        let k = ((p.z - dims.origin.z) * inv_h).floor() as isize;
        if i >= 0 && j >= 0 && k >= 0 && i < dims.nx as isize && j < dims.ny as isize && k < dims.nz as isize
        {
            let c = dims.cell_idx(i as usize, j as usize, k as usize);
            if fluid.mask.solid[c] == 0 {
                return Some(c);
            }
        }
    }
    None
}

fn is_patch_wet(fluid: &ClsvofGrid, c: usize, x_s: Vec3, planes: &[Option<PlicPlane>]) -> bool {
    let f = fluid.fill[c];
    if f >= 1.0 - 1e-12 {
        return true;
    }
    if f <= 1e-12 {
        return false;
    }
    if let Some(plane) = planes[c] {
        let dims = fluid.dims;
        let i = c % dims.nx;
        let j = (c / dims.nx) % dims.ny;
        let k = c / (dims.nx * dims.ny);
        let cc = dims.cell_centre(i, j, k);
        let d0 = -plane.signed_dist_centre_m;
        return plane.normal.dot(x_s - cc) <= d0 + 1e-12 * dims.h;
    }
    fluid.phi_ls[c] < 0.0
}

/// Failing control (`InconsistentMassMatrixControl`): naive cell-centred `p_ref(x_i)` against MAC
/// face-aperture `(1 - a_f)` weights.
#[allow(clippy::too_many_arguments)]
fn accumulate_inconsistent_mac_jacobian(
    fluid: &ClsvofGrid,
    body: &CoupledRigidBody,
    rho_w: f64,
    g_vec: Vec3,
    ref_point: Vec3,
    jac: &mut CouplingJacobian,
    scratch: &mut [[f64; 6]],
    seen: &mut [usize],
    epoch: usize,
) {
    let dims = fluid.dims;
    let h = dims.h;
    let h2 = h * h;
    let inv_h = 1.0 / h;
    let he = body.world_bounding_half_extents();
    let bmin = body.position - he;
    let bmax = body.position + he;
    let i0 = (((bmin.x - dims.origin.x) * inv_h).floor() as isize - 1).max(0) as usize;
    let j0 = (((bmin.y - dims.origin.y) * inv_h).floor() as isize - 1).max(0) as usize;
    let k0 = (((bmin.z - dims.origin.z) * inv_h).floor() as isize - 1).max(0) as usize;
    let i1 = (((bmax.x - dims.origin.x) * inv_h).ceil() as isize + 1).clamp(0, dims.nx as isize) as usize;
    let j1 = (((bmax.y - dims.origin.y) * inv_h).ceil() as isize + 1).clamp(0, dims.ny as isize) as usize;
    let k1 = (((bmax.z - dims.origin.z) * inv_h).ceil() as isize + 1).clamp(0, dims.nz as isize) as usize;

    for k in k0..k1 {
        for j in j0..j1 {
            for i in i0..i1 {
                let c = dims.cell_idx(i, j, k);
                if !fluid.is_liquid_cell(c) {
                    continue;
                }
                let ax_l = if i == 0 { 0.0 } else { fluid.mask.ax[dims.u_idx(i, j, k)] };
                let ax_r = if i + 1 == dims.nx { 0.0 } else { fluid.mask.ax[dims.u_idx(i + 1, j, k)] };
                let ay_l = if j == 0 { 0.0 } else { fluid.mask.ay[dims.v_idx(i, j, k)] };
                let ay_r = if j + 1 == dims.ny { 0.0 } else { fluid.mask.ay[dims.v_idx(i, j + 1, k)] };
                let az_l = if k == 0 { 0.0 } else { fluid.mask.az[dims.w_idx(i, j, k)] };
                let az_r = if k + 1 == dims.nz { 0.0 } else { fluid.mask.az[dims.w_idx(i, j, k + 1)] };

                let j_vec = Vec3::new(-(ax_r - ax_l), -(ay_r - ay_l), -(az_r - az_l)) * h2;
                if j_vec.length() <= 1e-15 * h2 {
                    continue;
                }
                let x_c = dims.cell_centre(i, j, k);
                let p_ref = rho_w * g_vec.dot(x_c - ref_point);
                let tau_dir = (x_c - body.position).cross(j_vec);
                jac.f_ref[0] += p_ref * j_vec.x;
                jac.f_ref[1] += p_ref * j_vec.y;
                jac.f_ref[2] += p_ref * j_vec.z;
                jac.f_ref[3] += p_ref * tau_dir.x;
                jac.f_ref[4] += p_ref * tau_dir.y;
                jac.f_ref[5] += p_ref * tau_dir.z;

                seen[c] = epoch;
                scratch[c] = [j_vec.x, j_vec.y, j_vec.z, tau_dir.x, tau_dir.y, tau_dir.z];
            }
        }
    }
}
