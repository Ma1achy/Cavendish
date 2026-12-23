//! Adaptive 2:1 balanced octree CLSVOF free-surface water solver (`TASK-S10-05`).
//!
//! Combines:
//! - Popinet (2009) §3.3 interface band refinement ensuring every mixed cell (`0 < f < 1`) and
//!   its 26-neighbourhood / PLIC / Weymouth–Yue advection stencils sit at a uniform `interface_level`
//!   across `FaceKind::Equal` faces (zero T-junctions in the PLIC band).
//! - Combined free-surface + `TASK-S9-03` tower-response bulk refinement (`GoalRefinementConfig`,
//!   `MultiTowerResponseMap`, hysteresis dead band, and strict `max_leaves` budget cap).
//! - Conservative geometric PLIC-subbox prolongation (`plic_subbox_volume`) and volume-weighted
//!   restriction, preserving liquid mass to `<= 1e-14` and planar interface centroids across splits.
//! - Hydrostatic-subtracted Gibou et al. (2002) ghost-fluid Dirichlet `p' = 0` MGPCG projection
//!   (`OctreePoissonOperator::build_free_surface`).
//! - Conservative 3-sweep Weymouth–Yue (2010) PLIC advection across the octree with `MassLedger`.
//! - Dipole-augmented tower gravity readout (`evaluate_water_phase`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::free_surface::{
    ClsvofGrid, FreeSurfaceControl, FreeSurfaceParams, MassLedger, PlicPlane, godunov_eikonal_3d,
    plic_alpha_from_volume, plic_liquid_centroid_offset, plic_polygon_distance, plic_subbox_volume,
    plic_volume_unit, stencil_plic_error, tangent_basis,
};
use super::octree::{
    BalanceRule, CoarseSide, FaceAxis, FaceKind, FaceNeighbour, OctreeControl, OctreeDims, OctreeFace,
    OctreeFaces, OctreeGrid, OctreeLeaf,
};
use super::octree_projection::{
    OctreeMgHierarchy, OctreePoissonOperator, OctreeProjectionControl, OctreeSolidMask, OctreeSolverKind,
};
use super::octree_refine::{
    GoalRefinementConfig, GoalRefinementReport, MultiTowerResponseMap, OctreeResponseMap, RegridEvent,
    ResponseCombineMode, compute_goal_indicators_with_solid,
};
use super::pressure::PressureStats;
use super::response::FluidResponseSpec;
use super::water_gravity::WaterEos;
use super::{FluidError, MAX_DIRECTIONAL_COURANT, SolidMask, WallFace, nan_max, tvd_face_value};
use crate::Vec3;
use crate::voxel::morton::{block, child};

/// Paired failing control-arm selector for adaptive octree free-surface water (`TASK-S10-05`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OctreeWaterControl {
    /// Production adaptive octree CLSVOF: Popinet interface band, combined tower-response bulk
    /// refinement, exact PLIC-subbox prolongation, hydrostatic-subtracted ghost-fluid MGPCG,
    /// conservative Weymouth–Yue advection, and dipole-augmented tower readout.
    #[default]
    None,
    /// `OW4` failing control: naively copies parent fill `f_m = f_p` when splitting mixed cells
    /// instead of exact geometric PLIC-subbox clipping.
    NaiveInjectionControl,
    /// `OW4`/readout failing control: omits PLIC centroid and thermal dipole terms during tower
    /// gravity readout.
    MonopoleOnlyReadoutControl,
    /// `OW3` failing control: omits hydrostatic reference subtraction and sub-cell `theta` scaling,
    /// applying raw gravity in momentum instead.
    FullPressureControl,
    /// `OW4` failing control: omits the Weymouth–Yue dilatation term and naively clamps `fill` to
    /// `[0, 1]` without conservative redistribution or ledger divergence accounting.
    ClipVofControl,
    /// Coarsening failing control: allows coarsening inside the free-surface interface band.
    CoarsenRegionControl,
    /// `OW1` failing control: skips Popinet interface band refinement.
    SkipInterfaceRefineControl,
    /// `OW1` failing control: skips 2:1 cascade balancing during interface refinement.
    SkipBalanceControl,
}

/// Refinement configuration for [`OctreeWaterState::regrid_interface_and_response`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeWaterRefineConfig {
    /// Target octree level for the free-surface PLIC / Weymouth–Yue band (`0` = finest pitch).
    pub interface_level: u8,
    /// Narrow band width (in finest cell pitches `h_min`) kept at `interface_level` (default `2`).
    pub interface_band_cells: usize,
    /// Optional S9 tower-response bulk refinement configuration (priority 2 behind interface band).
    pub goal: Option<GoalRefinementConfig>,
    /// Control-arm selector (`OctreeWaterControl::None` in production).
    pub control: OctreeWaterControl,
}

impl Default for OctreeWaterRefineConfig {
    fn default() -> Self {
        Self { interface_level: 0, interface_band_cells: 2, goal: None, control: OctreeWaterControl::None }
    }
}

impl OctreeWaterRefineConfig {
    /// Validates level bounds, band width, and optional goal-refinement configuration against `dims`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is invalid.
    pub fn validate(&self, dims: &OctreeDims) -> Result<(), FluidError> {
        if self.interface_level > dims.max_level {
            return Err(FluidError::InvalidParams(format!(
                "interface_level {} exceeds domain max_level {}",
                self.interface_level, dims.max_level
            )));
        }
        if self.interface_band_cells == 0 {
            return Err(FluidError::InvalidParams("interface_band_cells must be >= 1".into()));
        }
        if let Some(goal) = self.goal {
            goal.validate(dims)?;
        }
        Ok(())
    }
}

/// Per-step diagnostics returned by [`OctreeWaterState::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OctreeWaterStepReport {
    /// One-based step counter after advancing.
    pub step_index: usize,
    /// Total active octree leaves.
    pub leaf_count: usize,
    /// Number of fluid leaves inside the Popinet interface band.
    pub interface_leaf_count: usize,
    /// Maximum directional Courant number prior to advection.
    pub courant: f64,
    /// Ghost-fluid MGPCG/PCG pressure projection statistics.
    pub pressure: PressureStats,
    /// Maximum absolute discrete divergence `max |div u|` across liquid cells (`phi_ls < 0`), `1/s`.
    pub max_div_liquid: f64,
    /// Maximum velocity magnitude across active liquid faces, `m/s`.
    pub max_speed: f64,
    /// Total liquid kinetic energy `0.5 * sum_i m_i |u_i|^2`, Joules.
    pub kinetic_energy_j: f64,
    /// Total liquid gravitational potential energy `sum_i m_i * g * (z_i - z_origin)`, Joules.
    pub potential_energy_j: f64,
    /// Authoritative mass conservation ledger after the step.
    pub ledger: MassLedger,
}

#[derive(Clone, Copy, Debug)]
enum SweepAxis {
    X,
    Y,
    Z,
}

impl SweepAxis {
    #[inline]
    const fn face_axis(self) -> FaceAxis {
        match self {
            Self::X => FaceAxis::X,
            Self::Y => FaceAxis::Y,
            Self::Z => FaceAxis::Z,
        }
    }

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Adaptive 2:1 balanced octree CLSVOF free-surface water solver state (`TASK-S10-05`).
#[derive(Clone, Debug)]
pub struct OctreeWaterState {
    /// Ghost-fluid SPD octree Poisson operator (`phi_ls < 0` liquid active domain).
    pub op: OctreePoissonOperator,
    /// Nested octree multigrid hierarchy for MGPCG/PCG pressure projection.
    pub mg: OctreeMgHierarchy,
    /// Free-surface physical and numerical parameters.
    pub params: FreeSurfaceParams,
    /// Water equation of state (used for bulk density anomaly / tower phase).
    pub eos: WaterEos,
    /// Linear pressure solver configuration.
    pub solver: OctreeSolverKind,
    /// Authoritative liquid volume fill fraction `fill[i] in [0, 1]`, length `leaf_count`.
    pub fill: Vec<f64>,
    /// Derived signed-distance level set `phi_ls[i]` (`< 0` liquid, `>= 0` air), metres.
    pub phi_ls: Vec<f64>,
    /// Reconstructed PLIC planes (`Some` on mixed cells `0 < fill < 1`, `None` otherwise).
    pub planes: Vec<Option<PlicPlane>>,
    /// Normal velocity `u_f` on every staggered octree face, `m/s`.
    pub face_vel: Vec<f64>,
    /// Cell-centred kinematic perturbation pressure `p' / rho_w`, `m^2/s^2`.
    pub p_prime: Vec<f64>,
    /// Optional per-leaf water temperature in degrees Celsius.
    pub temp_c: Option<Vec<f64>>,
    /// Authoritative liquid mass conservation ledger.
    pub ledger: MassLedger,
    /// Number of completed time steps.
    pub step_count: usize,
    /// Control-arm selector (`OctreeWaterControl::None` in production).
    pub control: OctreeWaterControl,
}

impl OctreeWaterState {
    /// Creates a quiescent all-air [`OctreeWaterState`] on `grid` with optional `mask`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `grid` is unbalanced, `params`/`eos`/`solver` fail validation,
    /// or `mask` mismatches `grid`.
    pub fn new(
        grid: OctreeGrid,
        mask_opt: Option<OctreeSolidMask>,
        mut params: FreeSurfaceParams,
        eos: WaterEos,
        solver: OctreeSolverKind,
        control: OctreeWaterControl,
    ) -> Result<Self, FluidError> {
        params.validate()?;
        eos.validate()?;
        solver.validate()?;
        if control == OctreeWaterControl::FullPressureControl {
            params.control = FreeSurfaceControl::FullPressureControl;
        } else if control == OctreeWaterControl::ClipVofControl {
            params.control = FreeSurfaceControl::ClipVofControl;
        }
        let faces = grid.build_faces();
        let mask = match mask_opt {
            Some(m) => m,
            None => OctreeSolidMask::sealed_box(&grid, &faces),
        };
        let n = grid.leaf_count();
        let f_count = faces.faces.len();
        let sentinel = 1e6 * grid.dims.finest_pitch();
        let fill = vec![0.0_f64; n];
        let phi_ls = vec![sentinel; n];
        let planes = vec![None; n];
        let op = OctreePoissonOperator::build_free_surface(
            grid,
            faces,
            mask,
            &phi_ls,
            &params,
            OctreeProjectionControl::None,
        )?;
        let mg = OctreeMgHierarchy::build(&op);
        Ok(Self {
            op,
            mg,
            params,
            eos,
            solver,
            fill,
            phi_ls,
            planes,
            face_vel: vec![0.0; f_count],
            p_prime: vec![0.0; n],
            temp_c: None,
            ledger: MassLedger::default(),
            step_count: 0,
            control,
        })
    }

    /// Wraps a uniform [`ClsvofGrid`] 1-to-1 onto a fully refined (`level == 0`) [`OctreeWaterState`].
    ///
    /// # Errors
    /// Returns [`FluidError`] if `clsvof.dims` is not a cubic power-of-two matching `dims`, or
    /// if operator construction fails.
    pub fn from_uniform_clsvof(
        clsvof: &ClsvofGrid,
        dims: &OctreeDims,
        rule: BalanceRule,
        solver: OctreeSolverKind,
    ) -> Result<Self, FluidError> {
        let u_dims = dims.to_uniform_fluid_dims()?;
        if u_dims != clsvof.dims {
            return Err(FluidError::MaskMismatch(format!(
                "ClsvofGrid dims ({},{},{}) != octree dims ({},{},{})",
                clsvof.dims.nx, clsvof.dims.ny, clsvof.dims.nz, u_dims.nx, u_dims.ny, u_dims.nz
            )));
        }
        let grid = OctreeGrid::new_uniform(*dims, 0, rule, OctreeControl::None)?;
        let faces = grid.build_faces();
        let mask = OctreeSolidMask::from_uniform_mask(&grid, &faces, &clsvof.mask)?;
        let control = match clsvof.params.control {
            FreeSurfaceControl::FullPressureControl => OctreeWaterControl::FullPressureControl,
            FreeSurfaceControl::ClipVofControl => OctreeWaterControl::ClipVofControl,
            _ => OctreeWaterControl::None,
        };
        let n = grid.leaf_count();
        let mut fill = vec![0.0_f64; n];
        let mut phi_ls = vec![0.0_f64; n];
        let mut p_prime = vec![0.0_f64; n];
        for (idx, &leaf) in grid.leaves().iter().enumerate() {
            let [i, j, k] = leaf.coords();
            let c = u_dims.cell_idx(i as usize, j as usize, k as usize);
            fill[idx] = clsvof.fill[c];
            phi_ls[idx] = clsvof.phi_ls[c];
            p_prime[idx] = clsvof.p_prime[c];
        }
        let mut face_vel = vec![0.0_f64; faces.faces.len()];
        for (f_idx, face) in faces.faces.iter().enumerate() {
            face_vel[f_idx] = match face.kind {
                FaceKind::BoundaryMin | FaceKind::Equal => {
                    let r = face.right_leaf.expect("right leaf present");
                    let [i, j, k] = grid.leaves()[r].coords();
                    match face.axis {
                        FaceAxis::X => clsvof.u[u_dims.u_idx(i as usize, j as usize, k as usize)],
                        FaceAxis::Y => clsvof.v[u_dims.v_idx(i as usize, j as usize, k as usize)],
                        FaceAxis::Z => clsvof.w[u_dims.w_idx(i as usize, j as usize, k as usize)],
                    }
                }
                FaceKind::BoundaryMax => {
                    let l = face.left_leaf.expect("left leaf present");
                    let [i, j, k] = grid.leaves()[l].coords();
                    match face.axis {
                        FaceAxis::X => clsvof.u[u_dims.u_idx(u_dims.nx, j as usize, k as usize)],
                        FaceAxis::Y => clsvof.v[u_dims.v_idx(i as usize, u_dims.ny, k as usize)],
                        FaceAxis::Z => clsvof.w[u_dims.w_idx(i as usize, j as usize, u_dims.nz)],
                    }
                }
                FaceKind::FineSubFace { .. } => unreachable!("level == 0 uniform octree has no T-junctions"),
            };
        }
        let eos = WaterEos::Constant(clsvof.params.rho_water);
        let op = OctreePoissonOperator::build_free_surface(
            grid,
            faces,
            mask,
            &phi_ls,
            &clsvof.params,
            OctreeProjectionControl::None,
        )?;
        let mg = OctreeMgHierarchy::build(&op);
        let mut state = Self {
            op,
            mg,
            params: clsvof.params,
            eos,
            solver,
            fill,
            phi_ls,
            planes: vec![None; n],
            face_vel,
            p_prime,
            temp_c: None,
            ledger: clsvof.ledger,
            step_count: clsvof.step_count,
            control,
        };
        state.recompute_plic_and_level_set();
        state.rebuild_operator()?;
        Ok(state)
    }

    /// Exports a fully refined (`level == 0`) [`OctreeWaterState`] back into a uniform [`ClsvofGrid`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if the octree is not uniformly refined at `level == 0`.
    pub fn to_uniform_clsvof(&self) -> Result<ClsvofGrid, FluidError> {
        let dims = self.op.grid.dims.to_uniform_fluid_dims()?;
        if self.op.grid.leaf_count() != dims.cell_count()
            || self.op.grid.leaves().iter().any(|l| l.level != 0)
        {
            return Err(FluidError::InvalidDims(
                "octree must be uniformly refined (all leaves at level 0) for ClsvofGrid export".into(),
            ));
        }
        let mut solid_u = vec![0u8; dims.cell_count()];
        let mut fill_u = vec![0.0_f64; dims.cell_count()];
        let mut p_u = vec![0.0_f64; dims.cell_count()];
        for (idx, &leaf) in self.op.grid.leaves().iter().enumerate() {
            let [i, j, k] = leaf.coords();
            let c = dims.cell_idx(i as usize, j as usize, k as usize);
            solid_u[c] = self.op.mask.solid[idx];
            fill_u[c] = self.fill[idx];
            p_u[c] = self.p_prime[idx];
        }
        let mut mask = SolidMask::from_solid_cells(dims, &solid_u)?;
        let mut u = vec![0.0_f64; dims.u_count()];
        let mut v = vec![0.0_f64; dims.v_count()];
        let mut w = vec![0.0_f64; dims.w_count()];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let val = self.face_vel[f_idx];
            let a_f = self.op.mask.open_frac[f_idx];
            match face.kind {
                FaceKind::BoundaryMin | FaceKind::Equal => {
                    let r = face.right_leaf.expect("right leaf present");
                    let [i, j, k] = self.op.grid.leaves()[r].coords();
                    match face.axis {
                        FaceAxis::X => {
                            let idx = dims.u_idx(i as usize, j as usize, k as usize);
                            mask.ax[idx] = a_f;
                            u[idx] = val;
                        }
                        FaceAxis::Y => {
                            let idx = dims.v_idx(i as usize, j as usize, k as usize);
                            mask.ay[idx] = a_f;
                            v[idx] = val;
                        }
                        FaceAxis::Z => {
                            let idx = dims.w_idx(i as usize, j as usize, k as usize);
                            mask.az[idx] = a_f;
                            w[idx] = val;
                        }
                    }
                }
                FaceKind::BoundaryMax => {
                    let l = face.left_leaf.expect("left leaf present");
                    let [i, j, k] = self.op.grid.leaves()[l].coords();
                    match face.axis {
                        FaceAxis::X => {
                            let idx = dims.u_idx(dims.nx, j as usize, k as usize);
                            mask.ax[idx] = a_f;
                            u[idx] = val;
                        }
                        FaceAxis::Y => {
                            let idx = dims.v_idx(i as usize, dims.ny, k as usize);
                            mask.ay[idx] = a_f;
                            v[idx] = val;
                        }
                        FaceAxis::Z => {
                            let idx = dims.w_idx(i as usize, j as usize, dims.nz);
                            mask.az[idx] = a_f;
                            w[idx] = val;
                        }
                    }
                }
                FaceKind::FineSubFace { .. } => unreachable!(),
            }
        }
        let mut out = ClsvofGrid::new(dims, mask, self.params)?;
        out.set_fill(&fill_u)?;
        out.u = u;
        out.v = v;
        out.w = w;
        out.p_prime = p_u;
        out.ledger = self.ledger;
        out.step_count = self.step_count;
        Ok(out)
    }

    /// Initialises a flat horizontal free surface at world height `z_surf` (liquid below `z_surf`),
    /// updates `params.z_ref` and `params.ref_point`, resets velocity and ledger, and rebuilds the
    /// ghost-fluid operator.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `z_surf` is non-finite.
    pub fn set_flat_surface(&mut self, z_surf: f64) -> Result<(), FluidError> {
        if !z_surf.is_finite() {
            return Err(FluidError::InvalidParams(format!("z_surf must be finite, got {z_surf}")));
        }
        self.params.z_ref = z_surf;
        self.params.ref_point = Some(Vec3::new(0.0, 0.0, z_surf));
        let dims = self.op.grid.dims;
        for (i, &leaf) in self.op.grid.leaves().iter().enumerate() {
            if self.op.mask.solid[i] != 0 {
                self.fill[i] = 0.0;
                continue;
            }
            let h_i = leaf.pitch(&dims);
            let z_lo = leaf.centre(&dims).z - 0.5 * h_i;
            self.fill[i] = ((z_surf - z_lo) / h_i).clamp(0.0, 1.0);
        }
        self.reset_state_after_fill()
    }

    /// Initialises a tilted flat hydrostatic free surface through `plane_point` with outward
    /// liquid-to-air normal `outward_normal` (`gravity_dir = -normal`), resets velocity and ledger,
    /// and rebuilds the ghost-fluid operator.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `plane_point` or `outward_normal` is non-finite or zero.
    pub fn set_hydrostatic_plane(
        &mut self,
        plane_point: Vec3,
        outward_normal: Vec3,
    ) -> Result<(), FluidError> {
        if !plane_point.x.is_finite()
            || !plane_point.y.is_finite()
            || !plane_point.z.is_finite()
            || !outward_normal.x.is_finite()
            || !outward_normal.y.is_finite()
            || !outward_normal.z.is_finite()
            || outward_normal.length() <= 1e-15
        {
            return Err(FluidError::InvalidParams(
                "plane_point and outward_normal must be finite and non-zero".into(),
            ));
        }
        let n_hat = outward_normal.normalised();
        self.params.gravity_dir = -n_hat;
        self.params.ref_point = Some(plane_point);
        self.params.z_ref = plane_point.z;
        let s1 = n_hat.x.abs() + n_hat.y.abs() + n_hat.z.abs();
        let dims = self.op.grid.dims;
        for (i, &leaf) in self.op.grid.leaves().iter().enumerate() {
            if self.op.mask.solid[i] != 0 {
                self.fill[i] = 0.0;
                continue;
            }
            let h_i = leaf.pitch(&dims);
            let d = n_hat.dot(leaf.centre(&dims) - plane_point);
            let alpha = (0.5 - d / (s1 * h_i)).clamp(0.0, 1.0);
            self.fill[i] = plic_volume_unit(n_hat, alpha);
        }
        self.reset_state_after_fill()
    }

    /// Initialises `fill` by midpoint sub-cell sampling of a signed-distance function `sdf_fn`
    /// (`sdf(x) < 0` is liquid, `sdf(x) > 0` is air), resets velocity and ledger, and rebuilds the
    /// ghost-fluid operator.
    ///
    /// # Errors
    /// Returns [`FluidError`] if operator rebuild fails.
    pub fn set_fill_from_sdf<F>(&mut self, sdf_fn: F) -> Result<(), FluidError>
    where
        F: Fn(Vec3) -> f64,
    {
        let dims = self.op.grid.dims;
        let sub = 6usize;
        let inv_sub = 1.0 / sub as f64;
        let total_pts = (sub * sub * sub) as f64;
        for (i, &leaf) in self.op.grid.leaves().iter().enumerate() {
            if self.op.mask.solid[i] != 0 {
                self.fill[i] = 0.0;
                continue;
            }
            let h_i = leaf.pitch(&dims);
            let c = leaf.centre(&dims);
            let sd_c = sdf_fn(c);
            let half_diag = 0.87 * h_i;
            if sd_c <= -half_diag {
                self.fill[i] = 1.0;
            } else if sd_c >= half_diag {
                self.fill[i] = 0.0;
            } else {
                let lo = c - Vec3::new(0.5 * h_i, 0.5 * h_i, 0.5 * h_i);
                let mut inside = 0usize;
                for kz in 0..sub {
                    let z = lo.z + (kz as f64 + 0.5) * inv_sub * h_i;
                    for ky in 0..sub {
                        let y = lo.y + (ky as f64 + 0.5) * inv_sub * h_i;
                        for kx in 0..sub {
                            let x = lo.x + (kx as f64 + 0.5) * inv_sub * h_i;
                            if sdf_fn(Vec3::new(x, y, z)) < 0.0 {
                                inside += 1;
                            }
                        }
                    }
                }
                self.fill[i] = (inside as f64) / total_pts;
            }
        }
        self.reset_state_after_fill()
    }

    /// Sets per-leaf temperature (`degC`) for EOS density anomalies and thermal dipole readout.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `temp_c.len() != self.op.len()`, or
    /// [`FluidError::InvalidParams`] if any value is non-finite.
    pub fn set_temperature(&mut self, temp_c: Vec<f64>) -> Result<(), FluidError> {
        if temp_c.len() != self.op.len() {
            return Err(FluidError::MaskMismatch(format!(
                "temp_c length {} != leaf count {}",
                temp_c.len(),
                self.op.len()
            )));
        }
        for (i, &t) in temp_c.iter().enumerate() {
            if !t.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite temp_c[{i}]: {t}")));
            }
        }
        self.temp_c = Some(temp_c);
        Ok(())
    }

    fn reset_state_after_fill(&mut self) -> Result<(), FluidError> {
        self.face_vel.fill(0.0);
        self.p_prime.fill(0.0);
        self.step_count = 0;
        let m0 = self.liquid_mass_kg();
        self.ledger = MassLedger {
            initial_kg: m0,
            redistributed_kg: 0.0,
            divergence_account_kg: 0.0,
            current_kg: m0,
            remainder_kg: 0.0,
        };
        self.recompute_plic_and_level_set();
        self.rebuild_operator()
    }

    /// Total liquid mass `sum_i rho_w * fill_i * h_i^3` (ignoring solid cells), kg.
    #[must_use]
    pub fn liquid_mass_kg(&self) -> f64 {
        let sum_vol: f64 = self
            .fill
            .iter()
            .zip(self.op.vol.iter())
            .zip(self.op.mask.solid.iter())
            .filter(|&((_, _), &s)| s == 0)
            .map(|((&f, &v), _)| f * v)
            .sum();
        sum_vol * self.params.rho_water
    }

    /// Returns reconstructed PLIC planes (`Some` on mixed cells `0 < fill < 1`, `None` otherwise).
    #[must_use]
    pub fn plic_planes(&self) -> &[Option<PlicPlane>] {
        &self.planes
    }

    /// Maximum absolute discrete divergence `max |div u|` across active liquid cells (`phi_ls < 0`), `1/s`.
    #[must_use]
    pub fn max_liquid_divergence(&self) -> f64 {
        let Ok(div) = self.op.compute_divergence(&self.face_vel) else {
            return f64::INFINITY;
        };
        let mut max_d = 0.0_f64;
        for (i, &d) in div.iter().enumerate() {
            if self.op.fluid[i] != 0 {
                max_d = nan_max(max_d, d.abs());
            }
        }
        max_d
    }

    /// Maximum normal velocity magnitude across open liquid-occupied faces, `m/s`.
    #[must_use]
    pub fn max_speed(&self) -> f64 {
        let mut max_u = 0.0_f64;
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            let liq_adj = face.left_leaf.is_some_and(|l| self.op.fluid[l] != 0)
                || face.right_leaf.is_some_and(|r| self.op.fluid[r] != 0);
            if liq_adj {
                max_u = nan_max(max_u, self.face_vel[f_idx].abs());
            }
        }
        max_u
    }

    /// Reconstructs PLIC planes (`planes`) on all mixed cells and updates derived `phi_ls` via
    /// PLIC polygon distance seeding and octree Godunov Eikonal sweeps.
    pub fn recompute_plic_and_level_set(&mut self) {
        self.planes = reconstruct_plic_planes_for(&self.op.grid, &self.op.mask.solid, &self.fill);
        self.phi_ls = compute_level_set_for(
            &self.op.grid,
            &self.op.faces,
            &self.op.mask.solid,
            &self.fill,
            &self.planes,
            self.params.level_set_band_cells,
        );
    }

    /// Rebuilds the ghost-fluid Poisson operator [`Self::op`] and multigrid hierarchy [`Self::mg`]
    /// for the current `phi_ls`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `grid` is unbalanced or operator validation fails.
    pub fn rebuild_operator(&mut self) -> Result<(), FluidError> {
        let grid = self.op.grid.clone();
        let faces = self.op.faces.clone();
        let mask = self.op.mask.clone();
        let op_ctrl = self.op.control;
        self.op = OctreePoissonOperator::build_free_surface(
            grid,
            faces,
            mask,
            &self.phi_ls,
            &self.params,
            op_ctrl,
        )?;
        self.mg = OctreeMgHierarchy::build(&self.op);
        Ok(())
    }

    /// Returns a boolean mask marking every fluid leaf in the Popinet (2009) §3.3 interface band:
    /// (1) mixed `0 < fill < 1`, (2) `|phi_ls| <= band_cells * h_min`, (3) 26-neighbour of a mixed
    /// cell, or (4) touching a sharp aligned liquid/air boundary (`fill > 0.5` sign change).
    #[must_use]
    pub fn interface_band_mask(&self, band_cells: usize) -> Vec<bool> {
        interface_band_mask_for(&self.op.grid, &self.op.mask.solid, &self.fill, &self.phi_ls, band_cells)
    }

    /// Verifies that all mixed cells, their 26-neighbours, and sharp liquid/air interface leaves
    /// sit at `level <= interface_level` (with `FaceKind::Equal` faces around every mixed cell).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if any interface or 26-neighbour leaf sits above
    /// `interface_level` or if any mixed cell borders a T-junction (`FineSubFace`).
    pub fn check_interface_uniform_level(&self, interface_level: u8) -> Result<(), FluidError> {
        let grid = &self.op.grid;
        let leaves = grid.leaves();
        let solid = &self.op.mask.solid;
        let side = grid.dims.finest_side();
        for (i, &leaf) in leaves.iter().enumerate() {
            if solid[i] != 0 {
                continue;
            }
            let f = self.fill[i];
            let is_mixed = f > 1e-14 && f < 1.0 - 1e-14;
            if is_mixed {
                if leaf.level > interface_level {
                    return Err(FluidError::InvalidDims(format!(
                        "mixed leaf {i} has level {} > interface_level {interface_level}",
                        leaf.level
                    )));
                }
                let c = leaf.coords();
                let span = leaf.side_finest() as i32;
                for dz in -1..=1_i32 {
                    for dy in -1..=1_i32 {
                        for dx in -1..=1_i32 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let qx = match dx {
                                -1 => c[0] as i32 - 1,
                                0 => c[0] as i32,
                                _ => c[0] as i32 + span,
                            };
                            let qy = match dy {
                                -1 => c[1] as i32 - 1,
                                0 => c[1] as i32,
                                _ => c[1] as i32 + span,
                            };
                            let qz = match dz {
                                -1 => c[2] as i32 - 1,
                                0 => c[2] as i32,
                                _ => c[2] as i32 + span,
                            };
                            if qx < 0 || qy < 0 || qz < 0 {
                                continue;
                            }
                            let (ux, uy, uz) = (qx as u32, qy as u32, qz as u32);
                            if ux >= side || uy >= side || uz >= side {
                                continue;
                            }
                            if let Some(nb) = grid.find_leaf_at_finest([ux, uy, uz])
                                && solid[nb] == 0
                                && leaves[nb].level > interface_level
                            {
                                return Err(FluidError::InvalidDims(format!(
                                    "26-neighbour leaf {nb} of mixed leaf {i} has level {} > interface_level {interface_level}",
                                    leaves[nb].level
                                )));
                            }
                        }
                    }
                }
                for ax in [FaceAxis::X, FaceAxis::Y, FaceAxis::Z] {
                    for pos in [false, true] {
                        if let FaceNeighbour::Fine(_) = grid.face_neighbour(i, ax, pos) {
                            return Err(FluidError::InvalidDims(format!(
                                "mixed leaf {i} has T-junction Fine neighbour along {ax:?}"
                            )));
                        }
                    }
                }
            } else {
                // Sharp aligned interface check: opposite `fill > 0.5` across a face.
                let is_liq = f > 0.5;
                for ax in [FaceAxis::X, FaceAxis::Y, FaceAxis::Z] {
                    for pos in [false, true] {
                        match grid.face_neighbour(i, ax, pos) {
                            FaceNeighbour::Same(nb) | FaceNeighbour::Coarse(nb) => {
                                if solid[nb] == 0
                                    && (self.fill[nb] > 0.5) != is_liq
                                    && leaf.level > interface_level
                                {
                                    return Err(FluidError::InvalidDims(format!(
                                        "sharp interface leaf {i} has level {} > interface_level {interface_level}",
                                        leaf.level
                                    )));
                                }
                            }
                            FaceNeighbour::Fine(subs) => {
                                for nb in subs {
                                    if solid[nb] == 0
                                        && (self.fill[nb] > 0.5) != is_liq
                                        && leaf.level > interface_level
                                    {
                                        return Err(FluidError::InvalidDims(format!(
                                            "sharp interface leaf {i} has level {} > interface_level {interface_level}",
                                            leaf.level
                                        )));
                                    }
                                }
                            }
                            FaceNeighbour::Boundary => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Produces only the Popinet interface-refined [`OctreeGrid`] (useful for inspecting unbalanced
    /// control arms such as [`OctreeWaterControl::SkipBalanceControl`]).
    ///
    /// # Errors
    /// Returns [`FluidError`] if `cfg` fails validation or refinement exceeds `MAX_OCTREE_LEAVES`.
    pub fn refine_interface_band_grid(&self, cfg: OctreeWaterRefineConfig) -> Result<OctreeGrid, FluidError> {
        cfg.validate(&self.op.grid.dims)?;
        let (grid, _, _, _, _, _) = self.run_interface_refinement(cfg)?;
        Ok(grid)
    }

    fn run_interface_refinement(
        &self,
        cfg: OctreeWaterRefineConfig,
    ) -> Result<InterfaceRefineTuple, FluidError> {
        let mut cur_grid = self.op.grid.clone();
        let mut cur_solid = self.op.mask.solid.clone();
        let mut cur_fill = self.fill.clone();
        let mut cur_planes = self.planes.clone();
        let mut cur_phi = self.phi_ls.clone();
        let mut cur_temp = self.temp_c.clone();

        if cfg.control == OctreeWaterControl::SkipInterfaceRefineControl {
            return Ok((cur_grid, cur_solid, cur_fill, cur_planes, cur_phi, cur_temp));
        }

        let skip_balance = cfg.control == OctreeWaterControl::SkipBalanceControl;
        let naive_inject = cfg.control == OctreeWaterControl::NaiveInjectionControl;
        let prev_ctrl = cur_grid.control;

        if skip_balance {
            let h_min = cur_grid.dims.finest_pitch();
            let band_half = (cfg.interface_band_cells as f64 + 0.5) * h_min;
            let mut target_grid = cur_grid.clone();
            target_grid.control = OctreeControl::SkipBalanceControl;
            target_grid.refine_where(|leaf, dims| {
                if leaf.level <= cfg.interface_level {
                    return false;
                }
                let c = leaf.centre(dims);
                let half_diag = 0.87 * leaf.pitch(dims);
                cur_grid
                    .find_leaf_at_point(c)
                    .is_some_and(|idx| cur_solid[idx] == 0 && cur_phi[idx].abs() <= band_half + half_diag)
            })?;
            let (mut next_g, next_sol, next_fill, next_temp) = transfer_water_to_target(
                &cur_grid,
                &target_grid,
                &cur_solid,
                &cur_fill,
                &cur_planes,
                cur_temp.as_deref(),
                naive_inject,
            )?;
            next_g.control = prev_ctrl;
            let next_planes = reconstruct_plic_planes_for(&next_g, &next_sol, &next_fill);
            let tmp_faces = next_g.build_faces();
            let next_phi = compute_level_set_for(
                &next_g,
                &tmp_faces,
                &next_sol,
                &next_fill,
                &next_planes,
                self.params.level_set_band_cells,
            );
            return Ok((next_g, next_sol, next_fill, next_planes, next_phi, next_temp));
        }

        for _pass in 0..=(cur_grid.dims.max_level as usize + 1) {
            let band =
                interface_band_mask_for(&cur_grid, &cur_solid, &cur_fill, &cur_phi, cfg.interface_band_cells);
            let split_set: BTreeSet<(u32, u8)> = cur_grid
                .leaves()
                .iter()
                .enumerate()
                .filter(|&(i, l)| cur_solid[i] == 0 && l.level > cfg.interface_level && band[i])
                .map(|(_, l)| (l.key, l.level))
                .collect();
            if split_set.is_empty() {
                break;
            }
            let mut target_grid = cur_grid.clone();
            target_grid.control = OctreeControl::None;
            target_grid.refine_where(|leaf, _| split_set.contains(&(leaf.key, leaf.level)))?;

            let (mut next_g, next_sol, next_fill, next_temp) = transfer_water_to_target(
                &cur_grid,
                &target_grid,
                &cur_solid,
                &cur_fill,
                &cur_planes,
                cur_temp.as_deref(),
                naive_inject,
            )?;
            next_g.control = prev_ctrl;
            cur_grid = next_g;
            cur_solid = next_sol;
            cur_fill = next_fill;
            cur_temp = next_temp;
            cur_planes = reconstruct_plic_planes_for(&cur_grid, &cur_solid, &cur_fill);
            let tmp_faces = cur_grid.build_faces();
            cur_phi = compute_level_set_for(
                &cur_grid,
                &tmp_faces,
                &cur_solid,
                &cur_fill,
                &cur_planes,
                self.params.level_set_band_cells,
            );
        }

        Ok((cur_grid, cur_solid, cur_fill, cur_planes, cur_phi, cur_temp))
    }

    /// Regrids the free-surface water state using Popinet (2009) interface refinement (priority 1,
    /// never coarsened) combined with S9 tower-response bulk refinement (`cfg.goal`, priority 2),
    /// conservative PLIC-subbox / volume-weighted transfers, face-velocity transfer, MGPCG
    /// re-projection if needed, and an explicit [`RegridEvent`] ledger.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `max_leaves` cannot accommodate the 2:1-balanced
    /// interface band or if `SkipBalanceControl` produces an unbalanced grid, or [`FluidError`]
    /// on invalid parameters/specs/projection errors.
    pub fn regrid_interface_and_response(
        &self,
        specs: &[FluidResponseSpec],
        mode: ResponseCombineMode,
        cfg: OctreeWaterRefineConfig,
        dt: f64,
        step: usize,
    ) -> Result<(Self, GoalRefinementReport, RegridEvent), FluidError> {
        cfg.validate(&self.op.grid.dims)?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        if cfg.goal.is_some() && specs.is_empty() {
            return Err(FluidError::InvalidParams(
                "regrid_interface_and_response with goal config requires at least one FluidResponseSpec"
                    .into(),
            ));
        }
        if let ResponseCombineMode::WeightedDifference { ref weights } = mode
            && weights.len() != specs.len()
        {
            return Err(FluidError::InvalidParams(format!(
                "WeightedDifference weights length {} != tower count {}",
                weights.len(),
                specs.len()
            )));
        }

        let leaves_before = self.op.grid.leaf_count();
        let mass_before = self.liquid_mass_kg();
        let phi_before =
            if specs.is_empty() { 0.0 } else { self.evaluate_multi_tower_phase(specs, &mode, cfg.control)? };

        let (mut cur_grid, mut cur_solid, mut cur_fill, mut cur_planes, mut cur_phi, mut cur_temp) =
            self.run_interface_refinement(cfg)?;

        if cfg.control == OctreeWaterControl::SkipBalanceControl && cur_grid.check_balanced().is_err() {
            return Err(FluidError::InvalidDims("SkipBalanceControl produced an unbalanced octree".into()));
        }

        let naive_inject = cfg.control == OctreeWaterControl::NaiveInjectionControl;
        let allow_coarsen_band = cfg.control == OctreeWaterControl::CoarsenRegionControl;
        let mut total_refined = cur_grid.leaf_count().saturating_sub(leaves_before) / 7;
        let mut total_coarsened = 0usize;
        let mut passes = 1usize;

        if let Some(goal_cfg) = cfg.goal {
            let eff_coarsen = goal_cfg.effective_coarsen_threshold();
            let mut resp = MultiTowerResponseMap::build(&cur_grid, specs, mode.clone())?;

            if cur_grid.leaf_count() > goal_cfg.max_leaves {
                let protected = if allow_coarsen_band {
                    vec![false; cur_grid.leaf_count()]
                } else {
                    interface_band_mask_for(
                        &cur_grid,
                        &cur_solid,
                        &cur_fill,
                        &cur_phi,
                        cfg.interface_band_cells,
                    )
                };
                let dr = self.compute_density_anomaly(&cur_solid, &cur_fill, cur_temp.as_deref());
                let ind = compute_goal_indicators_with_solid(
                    &cur_grid,
                    &resp,
                    &dr,
                    Some(&cur_solid),
                    goal_cfg.control,
                )?;
                let etas: Vec<f64> = ind.iter().map(|b| b.eta_rad).collect();
                let pre_grid = cur_grid.clone();
                let (ng, nsol, nfill, ntemp, merged) = coarsen_water_to_budget(
                    cur_grid,
                    cur_solid,
                    cur_fill,
                    cur_temp,
                    &protected,
                    &etas,
                    goal_cfg.max_level,
                    goal_cfg.max_leaves,
                )?;
                cur_grid = ng;
                cur_solid = nsol;
                cur_fill = nfill;
                cur_temp = ntemp;
                total_coarsened += merged;
                cur_planes = reconstruct_plic_planes_for(&cur_grid, &cur_solid, &cur_fill);
                let tmp_faces = cur_grid.build_faces();
                cur_phi = compute_level_set_for(
                    &cur_grid,
                    &tmp_faces,
                    &cur_solid,
                    &cur_fill,
                    &cur_planes,
                    self.params.level_set_band_cells,
                );
                resp = resp.remap_to_grid(&pre_grid, &cur_grid)?;
            }

            passes = 0;
            for _ in 0..goal_cfg.max_passes {
                passes += 1;
                let dr = self.compute_density_anomaly(&cur_solid, &cur_fill, cur_temp.as_deref());
                let indicators = compute_goal_indicators_with_solid(
                    &cur_grid,
                    &resp,
                    &dr,
                    Some(&cur_solid),
                    goal_cfg.control,
                )?;
                let etas: Vec<f64> = indicators.iter().map(|b| b.eta_rad).collect();
                let protected = if allow_coarsen_band {
                    vec![false; cur_grid.leaf_count()]
                } else {
                    interface_band_mask_for(
                        &cur_grid,
                        &cur_solid,
                        &cur_fill,
                        &cur_phi,
                        cfg.interface_band_cells,
                    )
                };

                let pre_coarsen_grid = cur_grid.clone();
                let (ng, nsol, nfill, ntemp, merged_here) = coarsen_water_homogeneous(
                    cur_grid,
                    cur_solid,
                    cur_fill,
                    cur_temp,
                    &protected,
                    &etas,
                    eff_coarsen,
                    goal_cfg.max_level,
                );
                cur_grid = ng;
                cur_solid = nsol;
                cur_fill = nfill;
                cur_temp = ntemp;
                total_coarsened += merged_here;

                let (indicators, protected) = if merged_here > 0 {
                    cur_planes = reconstruct_plic_planes_for(&cur_grid, &cur_solid, &cur_fill);
                    let tmp_faces = cur_grid.build_faces();
                    cur_phi = compute_level_set_for(
                        &cur_grid,
                        &tmp_faces,
                        &cur_solid,
                        &cur_fill,
                        &cur_planes,
                        self.params.level_set_band_cells,
                    );
                    let dr2 = self.compute_density_anomaly(&cur_solid, &cur_fill, cur_temp.as_deref());
                    resp = resp.remap_to_grid(&pre_coarsen_grid, &cur_grid)?;
                    let ind2 = compute_goal_indicators_with_solid(
                        &cur_grid,
                        &resp,
                        &dr2,
                        Some(&cur_solid),
                        goal_cfg.control,
                    )?;
                    let prot2 = if allow_coarsen_band {
                        vec![false; cur_grid.leaf_count()]
                    } else {
                        interface_band_mask_for(
                            &cur_grid,
                            &cur_solid,
                            &cur_fill,
                            &cur_phi,
                            cfg.interface_band_cells,
                        )
                    };
                    (ind2, prot2)
                } else {
                    (indicators, protected)
                };

                let mut candidates: Vec<(usize, f64)> = cur_grid
                    .leaves()
                    .iter()
                    .enumerate()
                    .filter(|&(i, l)| {
                        cur_solid[i] == 0
                            && !protected[i]
                            && l.level > goal_cfg.min_level
                            && indicators[i].eta_rad > goal_cfg.refine_threshold
                    })
                    .map(|(i, _)| (i, indicators[i].eta_rad))
                    .collect();
                candidates.sort_by(|a, b| {
                    b.1.total_cmp(&a.1)
                        .then_with(|| cur_grid.leaves()[a.0].key.cmp(&cur_grid.leaves()[b.0].key))
                });

                let target_opt =
                    select_budget_capped_water_target(&cur_grid, &candidates, goal_cfg.max_leaves)?;
                let split_here = target_opt
                    .as_ref()
                    .map_or(0, |tg| tg.leaf_count().saturating_sub(cur_grid.leaf_count()) / 7);
                if let Some(target_grid) = target_opt {
                    let pre_split_grid = cur_grid.clone();
                    let (ng, nsol, nfill, ntemp) = transfer_water_to_target(
                        &cur_grid,
                        &target_grid,
                        &cur_solid,
                        &cur_fill,
                        &cur_planes,
                        cur_temp.as_deref(),
                        naive_inject,
                    )?;
                    cur_grid = ng;
                    cur_solid = nsol;
                    cur_fill = nfill;
                    cur_temp = ntemp;
                    cur_planes = reconstruct_plic_planes_for(&cur_grid, &cur_solid, &cur_fill);
                    let tmp_faces = cur_grid.build_faces();
                    cur_phi = compute_level_set_for(
                        &cur_grid,
                        &tmp_faces,
                        &cur_solid,
                        &cur_fill,
                        &cur_planes,
                        self.params.level_set_band_cells,
                    );
                    resp = resp.remap_to_grid(&pre_split_grid, &cur_grid)?;
                    total_refined += split_here;
                }
                if merged_here == 0 && split_here == 0 {
                    break;
                }
            }
        } else {
            // Without goal config, coarsen non-protected homogeneous bulk regions (e.g. when starting
            // from a fine grid) so bulk stays coarse while the interface band remains at interface_level.
            let max_lvl = cur_grid.dims.max_level;
            loop {
                let protected = if allow_coarsen_band {
                    vec![false; cur_grid.leaf_count()]
                } else {
                    interface_band_mask_for(
                        &cur_grid,
                        &cur_solid,
                        &cur_fill,
                        &cur_phi,
                        cfg.interface_band_cells,
                    )
                };
                let etas = vec![0.0_f64; cur_grid.leaf_count()];
                let (ng, nsol, nfill, ntemp, merged) = coarsen_water_homogeneous(
                    cur_grid, cur_solid, cur_fill, cur_temp, &protected, &etas, 1.0, max_lvl,
                );
                cur_grid = ng;
                cur_solid = nsol;
                cur_fill = nfill;
                cur_temp = ntemp;
                total_coarsened += merged;
                if merged == 0 {
                    break;
                }
                cur_planes = reconstruct_plic_planes_for(&cur_grid, &cur_solid, &cur_fill);
                let tmp_faces = cur_grid.build_faces();
                cur_phi = compute_level_set_for(
                    &cur_grid,
                    &tmp_faces,
                    &cur_solid,
                    &cur_fill,
                    &cur_planes,
                    self.params.level_set_band_cells,
                );
            }
        }

        let new_faces = cur_grid.build_faces();
        let mut new_mask =
            OctreeSolidMask::from_solid_cells_with_bcs(&cur_grid, &new_faces, &cur_solid, self.op.mask.bcs)?;
        let mut new_face_vel = transfer_water_face_velocities(self, &cur_grid, &new_faces, &mut new_mask);
        let new_op = OctreePoissonOperator::build_free_surface(
            cur_grid,
            new_faces,
            new_mask,
            &cur_phi,
            &self.params,
            self.op.control,
        )?;
        let mut new_mg = OctreeMgHierarchy::build(&new_op);
        let n_after = new_op.len();
        let mut p_prime = vec![0.0_f64; n_after];

        // Re-project only when velocity is non-zero and divergence exceeds tolerance (zero-work no-op at rest).
        let mut max_div_after = 0.0_f64;
        if new_face_vel.iter().any(|&v| v != 0.0) {
            let div0 = new_op.compute_divergence(&new_face_vel)?;
            for (i, &d) in div0.iter().enumerate() {
                if new_op.fluid[i] != 0 {
                    max_div_after = nan_max(max_div_after, d.abs());
                }
            }
            if max_div_after > self.params.pressure_tol {
                let rhs = new_op.build_projection_rhs(&new_face_vel, dt)?;
                let _ = new_mg.solve(&new_op, &mut p_prime, &rhs, self.solver)?;
                new_op.apply_pressure_gradient(&p_prime, dt, &mut new_face_vel)?;
                let div1 = new_op.compute_divergence(&new_face_vel)?;
                max_div_after = 0.0;
                for (i, &d) in div1.iter().enumerate() {
                    if new_op.fluid[i] != 0 {
                        max_div_after = nan_max(max_div_after, d.abs());
                    }
                }
            }
        }

        let mut next_state = Self {
            op: new_op,
            mg: new_mg,
            params: self.params,
            eos: self.eos,
            solver: self.solver,
            fill: cur_fill,
            phi_ls: cur_phi,
            planes: cur_planes,
            face_vel: new_face_vel,
            p_prime,
            temp_c: cur_temp,
            ledger: self.ledger,
            step_count: self.step_count,
            control: self.control,
        };
        let mass_after = next_state.liquid_mass_kg();
        next_state.ledger.current_kg = mass_after;
        let mass_rel_err =
            if mass_before > 0.0 { (mass_after - mass_before).abs() / mass_before } else { mass_after.abs() };
        let phi_after = if specs.is_empty() {
            0.0
        } else {
            next_state.evaluate_multi_tower_phase(specs, &mode, cfg.control)?
        };

        let report = GoalRefinementReport {
            passes,
            refined_leaves: total_refined,
            coarsened_groups: total_coarsened,
            leaves_before,
            leaves_after: n_after,
            mass_rel_err,
            max_div_after,
        };
        let event = RegridEvent {
            step,
            leaves_before,
            leaves_after: n_after,
            mass_before,
            mass_after,
            phi_before,
            phi_after,
            delta_phi_regrid: phi_after - phi_before,
        };
        Ok((next_state, report, event))
    }

    fn compute_density_anomaly(&self, solid: &[u8], fill: &[f64], temp_c: Option<&[f64]>) -> Vec<f64> {
        let Some(temps) = temp_c else {
            return vec![0.0; solid.len()];
        };
        let rho0 = self.params.rho_water;
        (0..solid.len())
            .map(|i| {
                if solid[i] != 0 || fill[i] <= 0.0 {
                    0.0
                } else {
                    fill[i] * (self.eos.density_kg_m3(temps[i]) - rho0)
                }
            })
            .collect()
    }

    fn evaluate_multi_tower_phase(
        &self,
        specs: &[FluidResponseSpec],
        mode: &ResponseCombineMode,
        control: OctreeWaterControl,
    ) -> Result<f64, FluidError> {
        let with_dipole = self.temp_c.is_some()
            && control != OctreeWaterControl::MonopoleOnlyReadoutControl
            && self.control != OctreeWaterControl::MonopoleOnlyReadoutControl;
        let build_map = |spec: FluidResponseSpec| -> Result<OctreeResponseMap, FluidError> {
            if with_dipole {
                OctreeResponseMap::build_with_dipole(&self.op.grid, spec)
            } else {
                OctreeResponseMap::build(&self.op.grid, spec)
            }
        };
        match mode {
            ResponseCombineMode::MaxAbs => {
                let mut best = 0.0_f64;
                for &spec in specs {
                    let map = build_map(spec)?;
                    let sig = self.evaluate_water_phase(&map, control)?;
                    best = if specs.len() == 1 { sig } else { best.max(sig.abs()) };
                }
                Ok(best)
            }
            ResponseCombineMode::WeightedDifference { weights } => {
                let mut sum = 0.0_f64;
                for (&spec, &alpha) in specs.iter().zip(weights.iter()) {
                    if !alpha.is_finite() {
                        return Err(FluidError::InvalidParams(
                            "WeightedDifference weights must all be finite".into(),
                        ));
                    }
                    let map = build_map(spec)?;
                    sum += alpha * self.evaluate_water_phase(&map, control)?;
                }
                Ok(sum)
            }
        }
    }

    /// Evaluates the tower interferometer gravity phase shift (`rad`) for the adaptive octree
    /// water state using PLIC sub-cell centroid dipoles (`grad_W · h * dx_plic`) and, when
    /// `temp_c.is_some()` and `map.has_dipole_weights()`, bulk thermal density-gradient dipoles
    /// (`m^(1)_l · grad(rho_w)`).
    ///
    /// Both dipole corrections are omitted under [`OctreeWaterControl::MonopoleOnlyReadoutControl`].
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `map.dims` or leaf count mismatches `self.op.grid`.
    pub fn evaluate_water_phase(
        &self,
        map: &OctreeResponseMap,
        control: OctreeWaterControl,
    ) -> Result<f64, FluidError> {
        let n = self.op.len();
        if map.dims != self.op.grid.dims || map.mass_weights_rad_kg.len() != n {
            return Err(FluidError::MaskMismatch(
                "OctreeResponseMap dims or leaf count do not match OctreeWaterState".into(),
            ));
        }
        let monopole_only = control == OctreeWaterControl::MonopoleOnlyReadoutControl
            || self.control == OctreeWaterControl::MonopoleOnlyReadoutControl;
        let dims = &self.op.grid.dims;
        let leaves = self.op.grid.leaves();

        let (rho_field, bulk_mask) = if let Some(ref temps) = self.temp_c {
            let r: Vec<f64> = (0..n)
                .map(|i| {
                    if self.op.mask.solid[i] != 0 || self.fill[i] <= 0.0 {
                        0.0
                    } else {
                        self.eos.density_kg_m3(temps[i])
                    }
                })
                .collect();
            let bm: Vec<u8> =
                (0..n).map(|i| u8::from(self.op.mask.solid[i] != 0 || self.fill[i] < 1.0 - 1e-14)).collect();
            (Some(r), Some(bm))
        } else {
            (None, None)
        };

        let mut phase = 0.0_f64;
        for (i, &leaf) in leaves.iter().enumerate() {
            if self.op.mask.solid[i] != 0 {
                continue;
            }
            let f = self.fill[i];
            if f <= 0.0 {
                continue;
            }
            let rho_i = rho_field.as_ref().map_or(self.params.rho_water, |rf| rf[i]);
            let m_i = rho_i * f * self.op.vol[i];
            let mut w_eff = map.mass_weights_rad_kg[i];
            if !monopole_only && let Some(plane) = self.planes[i] {
                let h_i = leaf.pitch(dims);
                let dx_plic = plic_liquid_centroid_offset(plane.normal, plane.alpha);
                w_eff += map.grad_r_rad_per_kg_m[i].dot(dx_plic * h_i);
            }
            phase += m_i * w_eff;

            if !monopole_only
                && map.has_dipole_weights()
                && let (Some(rf), Some(bm)) = (&rho_field, &bulk_mask)
                && bm[i] == 0
            {
                let grad_rho = self.op.grid.reconstruct_gradient_with_solid(i, rf, Some(bm));
                phase += map.dipole_weights_rad_m_per_kg_m3[i].dot(grad_rho);
            }
        }
        Ok(phase)
    }

    /// Checks the directional Courant limit `dt * sum_d max(|u_d|) / h_i < 0.5`.
    ///
    /// # Errors
    /// Returns [`FluidError::CflExceeded`] if `dt <= 0`, non-finite, or `courant >= 0.5`.
    pub fn check_cfl(&self, dt: f64) -> Result<f64, FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::CflExceeded { courant: f64::NAN, limit: MAX_DIRECTIONAL_COURANT });
        }
        let n = self.op.len();
        let mut axis_max = vec![[0.0_f64; 3]; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            let spd = self.face_vel[f_idx].abs();
            let ax = face.axis.index();
            if let Some(l) = face.left_leaf
                && self.op.mask.solid[l] == 0
            {
                axis_max[l][ax] = nan_max(axis_max[l][ax], spd);
            }
            if let Some(r) = face.right_leaf
                && self.op.mask.solid[r] == 0
            {
                axis_max[r][ax] = nan_max(axis_max[r][ax], spd);
            }
        }
        let dims = &self.op.grid.dims;
        let mut max_c = 0.0_f64;
        for (i, &leaf) in self.op.grid.leaves().iter().enumerate() {
            if self.op.mask.solid[i] != 0 {
                continue;
            }
            let c_i = dt * (axis_max[i][0] + axis_max[i][1] + axis_max[i][2]) / leaf.pitch(dims);
            max_c = nan_max(max_c, c_i);
        }
        if !max_c.is_finite() || max_c >= MAX_DIRECTIONAL_COURANT {
            return Err(FluidError::CflExceeded { courant: max_c, limit: MAX_DIRECTIONAL_COURANT });
        }
        Ok(max_c)
    }

    fn check_diffusion_stability(&self, dt: f64) -> Result<(), FluidError> {
        if self.params.nu <= 0.0 {
            return Ok(());
        }
        let h_min = self.op.grid.dims.finest_pitch();
        let diff = dt * self.params.nu / (h_min * h_min);
        let limit = 0.5 / 3.0;
        if diff >= limit {
            return Err(FluidError::DiffusionLimitExceeded { diffusion: diff, limit });
        }
        Ok(())
    }

    /// Advances the adaptive octree free-surface solver by one time step `dt`.
    ///
    /// # Errors
    /// Returns [`FluidError`] on CFL violation, diffusive instability, or MGPCG/operator error.
    pub fn step(&mut self, dt: f64) -> Result<OctreeWaterStepReport, FluidError> {
        let courant = self.check_cfl(dt)?;
        self.check_diffusion_stability(dt)?;

        // 1. Extrapolate liquid velocity into 2-layer air halo for smooth momentum stencils.
        self.extrapolate_velocity_into_air(2);

        // 2. Momentum advection + viscosity (+ unsubtracted gravity only in FullPressureControl).
        self.advect_diffuse_momentum(dt);

        // 3. Ghost-fluid SPD MGPCG/PCG projection on liquid cells.
        let pressure = if self.op.fluid.iter().any(|&fl| fl != 0) {
            let rhs = self.op.build_projection_rhs(&self.face_vel, dt)?;
            let stats = self.mg.solve(&self.op, &mut self.p_prime, &rhs, self.solver)?;
            self.op.apply_pressure_gradient(&self.p_prime, dt, &mut self.face_vel)?;
            stats
        } else {
            self.p_prime.fill(0.0);
            PressureStats::default()
        };

        // 4. Extrapolate projected divergence-free velocity into air halo and record liquid divergence.
        self.extrapolate_velocity_into_air(2);
        let max_div_liquid = self.max_liquid_divergence();

        // 5. Conservative 3-sweep Weymouth–Yue PLIC advection with MassLedger accounting.
        let _ = self.check_cfl(dt)?;
        let clip_ctrl = self.control == OctreeWaterControl::ClipVofControl
            || self.params.control == FreeSurfaceControl::ClipVofControl;
        self.advect_weymouth_yue(dt, clip_ctrl)?;

        // 6. Reconstruct PLIC planes & derived Eikonal phi_ls, and rebuild operator + MG hierarchy.
        self.recompute_plic_and_level_set();
        self.rebuild_operator()?;
        self.step_count += 1;

        let max_speed = self.max_speed();
        let (kinetic_energy_j, potential_energy_j) = self.kinetic_and_potential_energy();
        let interface_leaf_count = self.interface_band_mask(2).iter().filter(|&&m| m).count();

        Ok(OctreeWaterStepReport {
            step_index: self.step_count,
            leaf_count: self.op.len(),
            interface_leaf_count,
            courant,
            pressure,
            max_div_liquid,
            max_speed,
            kinetic_energy_j,
            potential_energy_j,
            ledger: self.ledger,
        })
    }

    /// Advects `fill` for one step `dt` using the current `face_vel` without modifying velocity,
    /// updating [`MassLedger`] and reconstructing `planes` + `phi_ls` + `op`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if directional Courant `>= 0.5` or operator rebuild fails.
    pub fn advect_vof_with_velocity(&mut self, dt: f64) -> Result<(), FluidError> {
        let _ = self.check_cfl(dt)?;
        let clip_ctrl = self.control == OctreeWaterControl::ClipVofControl
            || self.params.control == FreeSurfaceControl::ClipVofControl;
        self.advect_weymouth_yue(dt, clip_ctrl)?;
        self.recompute_plic_and_level_set();
        self.rebuild_operator()?;
        self.step_count += 1;
        Ok(())
    }

    fn extrapolate_velocity_into_air(&mut self, layers: usize) {
        if self.face_vel.iter().all(|&v| v == 0.0) {
            return;
        }
        let faces = &self.op.faces.faces;
        let f_count = faces.len();
        let n = self.op.len();
        let leaf_faces = build_leaf_equal_faces(&self.op.grid, &self.op.faces);

        let mut valid = vec![false; f_count];
        for (f_idx, face) in faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            let liq_adj = face.left_leaf.is_some_and(|l| self.op.fluid[l] != 0)
                || face.right_leaf.is_some_and(|r| self.op.fluid[r] != 0);
            if liq_adj {
                valid[f_idx] = true;
            }
        }

        let mut tmp = self.face_vel.clone();
        for _ in 0..layers {
            tmp.copy_from_slice(&self.face_vel);
            let mut next_valid = valid.clone();
            for (f_idx, face) in faces.iter().enumerate() {
                if valid[f_idx] || self.op.mask.open_frac[f_idx] <= 0.0 {
                    continue;
                }
                let ax = face.axis.index();
                let [t1, t2] = face.axis.transverse_axes();
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                let mut consider = |nb_f: usize| {
                    if nb_f < f_count && valid[nb_f] {
                        sum += self.face_vel[nb_f];
                        cnt += 1;
                    }
                };

                if let Some(l) = face.left_leaf
                    && l < n
                {
                    if let Some(fm) = leaf_faces[l][ax][0]
                        && faces[fm].kind == FaceKind::Equal
                    {
                        consider(fm);
                    }
                    for t_ax in [t1, t2] {
                        for dir in 0..2 {
                            if let Some(tf) = leaf_faces[l][t_ax][dir]
                                && faces[tf].kind == FaceKind::Equal
                            {
                                let nb_l = if dir == 0 { faces[tf].left_leaf } else { faces[tf].right_leaf };
                                if let Some(nbl) = nb_l
                                    && let Some(nb_f) = leaf_faces[nbl][ax][1]
                                    && faces[nb_f].kind == FaceKind::Equal
                                {
                                    consider(nb_f);
                                }
                            }
                        }
                    }
                }
                if let Some(r) = face.right_leaf
                    && r < n
                {
                    if let Some(fp) = leaf_faces[r][ax][1]
                        && faces[fp].kind == FaceKind::Equal
                    {
                        consider(fp);
                    }
                    for t_ax in [t1, t2] {
                        for dir in 0..2 {
                            if let Some(tf) = leaf_faces[r][t_ax][dir]
                                && faces[tf].kind == FaceKind::Equal
                            {
                                let nb_r = if dir == 0 { faces[tf].left_leaf } else { faces[tf].right_leaf };
                                if let Some(nbr) = nb_r
                                    && let Some(nb_f) = leaf_faces[nbr][ax][0]
                                    && faces[nb_f].kind == FaceKind::Equal
                                {
                                    consider(nb_f);
                                }
                            }
                        }
                    }
                }

                if cnt > 0 {
                    tmp[f_idx] = sum / cnt as f64;
                    next_valid[f_idx] = true;
                }
            }
            std::mem::swap(&mut self.face_vel, &mut tmp);
            valid = next_valid;
        }
    }

    fn advect_diffuse_momentum(&mut self, dt: f64) {
        let f_count = self.op.faces.faces.len();
        let full_pressure_ctrl = self.control == OctreeWaterControl::FullPressureControl
            || self.params.control == FreeSurfaceControl::FullPressureControl;
        let g_vec = self.params.effective_gravity_vec();
        let h_min = self.op.grid.dims.finest_pitch();
        let band_limit = 2.5 * h_min;

        let face_body_accel = |f_idx: usize, face: &OctreeFace| -> f64 {
            if !full_pressure_ctrl || self.op.mask.open_frac[f_idx] <= 0.0 {
                return 0.0;
            }
            let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                return 0.0;
            };
            if self.fill[l] > 0.0 || self.fill[r] > 0.0 {
                match face.axis {
                    FaceAxis::X => g_vec.x,
                    FaceAxis::Y => g_vec.y,
                    FaceAxis::Z => g_vec.z,
                }
            } else {
                0.0
            }
        };

        if self.face_vel.iter().all(|&u| u == 0.0) {
            if !full_pressure_ctrl {
                return;
            }
            for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
                self.face_vel[f_idx] = dt * face_body_accel(f_idx, face);
            }
            return;
        }

        let leaf_faces = build_leaf_equal_faces(&self.op.grid, &self.op.faces);
        let du_cell =
            if !self.op.faces.t_junctions.is_empty() { Some(self.collocated_du_cell(dt)) } else { None };
        let mut out_vel = vec![0.0_f64; f_count];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0
                || matches!(face.kind, FaceKind::BoundaryMin | FaceKind::BoundaryMax)
            {
                out_vel[f_idx] = 0.0;
                continue;
            }
            let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                out_vel[f_idx] = 0.0;
                continue;
            };
            if self.phi_ls[l] >= band_limit && self.phi_ls[r] >= band_limit {
                out_vel[f_idx] = 0.0;
                continue;
            }
            let accel = face_body_accel(f_idx, face);
            if let Some(vel_mom) = self.staggered_mac_momentum_step(f_idx, face, &leaf_faces, dt, accel) {
                out_vel[f_idx] = vel_mom;
            } else if let Some(ref du_c) = du_cell {
                let du_avg = (du_c[l] + du_c[r]) * 0.5;
                let comp = match face.axis {
                    FaceAxis::X => du_avg.x,
                    FaceAxis::Y => du_avg.y,
                    FaceAxis::Z => du_avg.z,
                };
                out_vel[f_idx] = self.face_vel[f_idx] + comp + dt * accel;
            } else {
                out_vel[f_idx] = self.face_vel[f_idx] + dt * accel;
            }
        }
        self.face_vel = out_vel;
    }

    fn staggered_mac_momentum_step(
        &self,
        f_idx: usize,
        face: &OctreeFace,
        leaf_faces: &[[[Option<usize>; 2]; 3]],
        dt: f64,
        accel: f64,
    ) -> Option<f64> {
        if face.kind != FaceKind::Equal {
            return None;
        }
        let l = face.left_leaf?;
        let r = face.right_leaf?;
        let ax = face.axis.index();
        let uc = self.face_vel[f_idx];
        let faces = &self.op.faces.faces;
        let open_frac = &self.op.mask.open_frac;

        let f_m = leaf_faces[l][ax][0]?;
        let f_p = leaf_faces[r][ax][1]?;
        if !matches!(faces[f_m].kind, FaceKind::Equal | FaceKind::BoundaryMin)
            || !matches!(faces[f_p].kind, FaceKind::Equal | FaceKind::BoundaryMax)
        {
            return None;
        }
        let u_m = self.face_vel[f_m];
        let u_p = self.face_vel[f_p];
        let open_m = open_frac[f_m] > 0.0;
        let open_p = open_frac[f_p] > 0.0;

        let (open_m2, u_m2) = if let Some(l_m) = faces[f_m].left_leaf {
            let f_m2 = leaf_faces[l_m][ax][0]?;
            if !matches!(faces[f_m2].kind, FaceKind::Equal | FaceKind::BoundaryMin) {
                return None;
            }
            (open_frac[f_m2] > 0.0, self.face_vel[f_m2])
        } else {
            (false, 0.0)
        };
        let (open_p2, u_p2) = if let Some(r_p) = faces[f_p].right_leaf {
            let f_p2 = leaf_faces[r_p][ax][1]?;
            if !matches!(faces[f_p2].kind, FaceKind::Equal | FaceKind::BoundaryMax) {
                return None;
            }
            (open_frac[f_p2] > 0.0, self.face_vel[f_p2])
        } else {
            (false, 0.0)
        };

        let scheme = super::AdvectionScheme::UpwindFirstOrder;
        let u_cell_l = 0.5 * (u_m + uc);
        let u_cell_r = 0.5 * (uc + u_p);
        let fx_l = u_cell_l * tvd_face_value(u_m2, u_m, uc, u_p, open_m2, open_p, u_cell_l, scheme);
        let fx_r = u_cell_r * tvd_face_value(u_m, uc, u_p, u_p2, open_m, open_p2, u_cell_r, scheme);

        let [t1, t2] = face.axis.transverse_axes();
        let (ft1_l, ft1_r, sum_t1) = self.transverse_mac_fluxes(l, r, ax, t1, uc, leaf_faces)?;
        let (ft2_l, ft2_r, sum_t2) = self.transverse_mac_fluxes(l, r, ax, t2, uc, leaf_faces)?;

        let h = self.op.grid.leaves()[l].pitch(&self.op.grid.dims);
        let inv_h = 1.0 / h;
        let adv = (fx_r - fx_l + ft1_r - ft1_l + ft2_r - ft2_l) * inv_h;
        let lap = (u_m + u_p + sum_t1 + sum_t2 - 6.0 * uc) * (inv_h * inv_h);
        Some(uc + dt * (self.params.nu * lap - adv + accel))
    }

    fn transverse_mac_fluxes(
        &self,
        l: usize,
        r: usize,
        ax: usize,
        t_ax: usize,
        uc: f64,
        leaf_faces: &[[[Option<usize>; 2]; 3]],
    ) -> Option<(f64, f64, f64)> {
        let (open_m, u_m, open_m2, u_m2, ve_m) =
            self.transverse_mac_side(l, r, ax, t_ax, false, uc, leaf_faces)?;
        let (open_p, u_p, open_p2, u_p2, ve_p) =
            self.transverse_mac_side(l, r, ax, t_ax, true, uc, leaf_faces)?;
        let scheme = super::AdvectionScheme::UpwindFirstOrder;
        let ft_l = if open_m {
            ve_m * tvd_face_value(u_m2, u_m, uc, u_p, open_m2, open_p, ve_m, scheme)
        } else {
            0.0
        };
        let ft_r = if open_p {
            ve_p * tvd_face_value(u_m, uc, u_p, u_p2, open_m, open_p2, ve_p, scheme)
        } else {
            0.0
        };
        Some((ft_l, ft_r, u_m + u_p))
    }

    #[allow(clippy::too_many_arguments)]
    fn transverse_mac_side(
        &self,
        l: usize,
        r: usize,
        ax: usize,
        t_ax: usize,
        positive: bool,
        uc: f64,
        leaf_faces: &[[[Option<usize>; 2]; 3]],
    ) -> Option<(bool, f64, bool, f64, f64)> {
        let faces = &self.op.faces.faces;
        let open_frac = &self.op.mask.open_frac;
        let dir_slot = usize::from(positive);
        let fl = leaf_faces[l][t_ax][dir_slot]?;
        let fr = leaf_faces[r][t_ax][dir_slot]?;
        let bdry_kind = if positive { FaceKind::BoundaryMax } else { FaceKind::BoundaryMin };
        if faces[fl].kind == bdry_kind && faces[fr].kind == bdry_kind {
            let wf = wall_face_from_axis(t_ax, positive);
            let u_wall = if self.params.wall_slip.is_no_slip(wf, self.params.no_slip) { -uc } else { uc };
            return Some((false, u_wall, false, u_wall, 0.0));
        }
        if faces[fl].kind != FaceKind::Equal || faces[fr].kind != FaceKind::Equal {
            return None;
        }
        let nb_l = if positive { faces[fl].right_leaf? } else { faces[fl].left_leaf? };
        let nb_r = if positive { faces[fr].right_leaf? } else { faces[fr].left_leaf? };
        let f_nb = leaf_faces[nb_l][ax][1]?;
        if faces[f_nb].kind != FaceKind::Equal || faces[f_nb].right_leaf != Some(nb_r) {
            return None;
        }
        if open_frac[f_nb] <= 0.0 {
            let wf = wall_face_from_axis(t_ax, positive);
            let u_wall = if self.params.wall_slip.is_no_slip(wf, self.params.no_slip) { -uc } else { uc };
            return Some((false, u_wall, false, u_wall, 0.0));
        }
        let u_nb = self.face_vel[f_nb];
        let ve = 0.5 * (self.face_vel[fl] + self.face_vel[fr]);
        let fl2 = leaf_faces[nb_l][t_ax][dir_slot]?;
        let fr2 = leaf_faces[nb_r][t_ax][dir_slot]?;
        let (open_nb2, u_nb2) = if faces[fl2].kind == FaceKind::Equal && faces[fr2].kind == FaceKind::Equal {
            let nb2_l = if positive { faces[fl2].right_leaf? } else { faces[fl2].left_leaf? };
            let nb2_r = if positive { faces[fr2].right_leaf? } else { faces[fr2].left_leaf? };
            let f_nb2 = leaf_faces[nb2_l][ax][1]?;
            if faces[f_nb2].kind != FaceKind::Equal || faces[f_nb2].right_leaf != Some(nb2_r) {
                return None;
            }
            if open_frac[f_nb2] > 0.0 { (true, self.face_vel[f_nb2]) } else { (false, u_nb) }
        } else {
            (false, u_nb)
        };
        Some((true, u_nb, open_nb2, u_nb2, ve))
    }

    fn collocated_du_cell(&self, dt: f64) -> Vec<Vec3> {
        let n = self.op.len();
        let dims = &self.op.grid.dims;
        let leaves = self.op.grid.leaves();
        let nu = self.params.nu;
        let mut sum_minus = vec![[0.0_f64; 3]; n];
        let mut sum_plus = vec![[0.0_f64; 3]; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let ax = face.axis.index();
            let flux = self.op.mask.open_frac[f_idx] * face.area * self.face_vel[f_idx];
            if let Some(r) = face.right_leaf
                && self.op.mask.solid[r] == 0
            {
                sum_minus[r][ax] += flux;
            }
            if let Some(l) = face.left_leaf
                && self.op.mask.solid[l] == 0
            {
                sum_plus[l][ax] += flux;
            }
        }
        let mut u_cell = vec![Vec3::ZERO; n];
        for i in 0..n {
            if self.op.mask.solid[i] != 0 {
                continue;
            }
            let h = leaves[i].pitch(dims);
            let inv_area = 1.0 / (h * h);
            u_cell[i] = Vec3::new(
                0.5 * (sum_minus[i][0] + sum_plus[i][0]) * inv_area,
                0.5 * (sum_minus[i][1] + sum_plus[i][1]) * inv_area,
                0.5 * (sum_minus[i][2] + sum_plus[i][2]) * inv_area,
            );
        }
        let mut net_mom = vec![Vec3::ZERO; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let a_f = self.op.mask.open_frac[f_idx];
            if a_f <= 0.0 {
                continue;
            }
            let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                continue;
            };
            if self.op.mask.solid[l] != 0 || self.op.mask.solid[r] != 0 {
                continue;
            }
            let u_f = self.face_vel[f_idx];
            let upwind = if u_f >= 0.0 { u_cell[l] } else { u_cell[r] };
            let adv = upwind * (a_f * face.area * u_f);
            // Only diffuse across interior liquid-liquid faces using un-shrunk geometric spacing
            // `raw_delta` so sub-cell ghost-fluid `theta` never amplifies explicit viscosity.
            let diff = if self.op.fluid[l] != 0 && self.op.fluid[r] != 0 {
                let raw_delta = 0.5 * (leaves[l].pitch(dims) + leaves[r].pitch(dims));
                (u_cell[r] - u_cell[l]) * (-nu * a_f * face.area / raw_delta)
            } else {
                Vec3::ZERO
            };
            let total = adv + diff;
            net_mom[l] = net_mom[l] + total;
            net_mom[r] = net_mom[r] - total;
        }
        let mut du = vec![Vec3::ZERO; n];
        for i in 0..n {
            if self.op.mask.solid[i] == 0 {
                du[i] = net_mom[i] * (-dt / self.op.vol[i]);
            }
        }
        du
    }

    fn advect_weymouth_yue(&mut self, dt: f64, clip_control: bool) -> Result<(), FluidError> {
        let n = self.op.len();
        let rho_w = self.params.rho_water;
        let c_tilde: Vec<f64> = (0..n)
            .map(|i| if self.op.mask.solid[i] == 0 && self.fill[i] > 0.5 { 1.0 } else { 0.0 })
            .collect();

        if !clip_control {
            let div_vol = self.op.compute_volume_divergence(&self.face_vel)?;
            let mut div_m3 = 0.0_f64;
            for i in 0..n {
                if c_tilde[i] > 0.0 {
                    div_m3 += div_vol[i] * dt;
                }
            }
            self.ledger.divergence_account_kg += div_m3 * rho_w;
        }

        let order = match self.step_count % 6 {
            0 => [SweepAxis::X, SweepAxis::Y, SweepAxis::Z],
            1 => [SweepAxis::Y, SweepAxis::Z, SweepAxis::X],
            2 => [SweepAxis::Z, SweepAxis::X, SweepAxis::Y],
            3 => [SweepAxis::Z, SweepAxis::Y, SweepAxis::X],
            4 => [SweepAxis::Y, SweepAxis::X, SweepAxis::Z],
            _ => [SweepAxis::X, SweepAxis::Z, SweepAxis::Y],
        };

        for axis in order {
            self.planes = reconstruct_plic_planes_for(&self.op.grid, &self.op.mask.solid, &self.fill);
            self.sweep_vof_axis_octree(axis, dt, &c_tilde, clip_control);
        }

        if !clip_control {
            let moved_m3 = self.redistribute_bounds_conservatively_octree();
            self.ledger.redistributed_kg += moved_m3 * rho_w;
        }

        self.ledger.current_kg = self.liquid_mass_kg();
        self.ledger.remainder_kg =
            self.ledger.current_kg - self.ledger.initial_kg - self.ledger.divergence_account_kg;
        Ok(())
    }

    fn sweep_vof_axis_octree(&mut self, axis: SweepAxis, dt: f64, c_tilde: &[f64], clip_control: bool) {
        let n = self.op.len();
        let dims = &self.op.grid.dims;
        let leaves = self.op.grid.leaves();
        let target_ax = axis.face_axis();
        let ax_idx = axis.index();

        let mut net_flux_m3 = vec![0.0_f64; n];
        let mut axial_vel_div_m3 = vec![0.0_f64; n];

        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if face.axis != target_ax {
                continue;
            }
            let a_f = self.op.mask.open_frac[f_idx];
            if a_f <= 0.0 {
                continue;
            }
            let u_f = self.face_vel[f_idx];
            let vol_flux_rate = a_f * face.area * u_f;

            let flux_m3 = match face.kind {
                FaceKind::BoundaryMin | FaceKind::BoundaryMax => 0.0,
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                        continue;
                    };
                    if self.op.mask.solid[l] != 0 || self.op.mask.solid[r] != 0 {
                        0.0
                    } else if u_f > 0.0 {
                        let f_l = self.fill[l];
                        if f_l <= 0.0 {
                            0.0
                        } else if f_l >= 1.0 {
                            vol_flux_rate * dt
                        } else if let Some(plane) = self.planes[l] {
                            let h_l = leaves[l].pitch(dims);
                            let cfl = (u_f * dt / h_l).min(0.5);
                            let (mut lo, mut hi) =
                                subbox_transverse_bounds(face, leaves[l].centre(dims), true);
                            lo[ax_idx] = 1.0 - cfl;
                            hi[ax_idx] = 1.0;
                            a_f * plic_subbox_volume(plane.normal, plane.alpha, lo, hi) * self.op.vol[l]
                        } else {
                            vol_flux_rate * dt * f_l
                        }
                    } else if u_f < 0.0 {
                        let f_r = self.fill[r];
                        if f_r <= 0.0 {
                            0.0
                        } else if f_r >= 1.0 {
                            vol_flux_rate * dt
                        } else if let Some(plane) = self.planes[r] {
                            let h_r = leaves[r].pitch(dims);
                            let cfl = ((-u_f) * dt / h_r).min(0.5);
                            let (mut lo, mut hi) =
                                subbox_transverse_bounds(face, leaves[r].centre(dims), false);
                            lo[ax_idx] = 0.0;
                            hi[ax_idx] = cfl;
                            -a_f * plic_subbox_volume(plane.normal, plane.alpha, lo, hi) * self.op.vol[r]
                        } else {
                            vol_flux_rate * dt * f_r
                        }
                    } else {
                        0.0
                    }
                }
            };

            match face.kind {
                FaceKind::BoundaryMin | FaceKind::BoundaryMax => {}
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    if let Some(l) = face.left_leaf
                        && self.op.mask.solid[l] == 0
                    {
                        net_flux_m3[l] += flux_m3;
                        axial_vel_div_m3[l] += vol_flux_rate * dt;
                    }
                    if let Some(r) = face.right_leaf
                        && self.op.mask.solid[r] == 0
                    {
                        net_flux_m3[r] -= flux_m3;
                        axial_vel_div_m3[r] -= vol_flux_rate * dt;
                    }
                }
            }
        }

        for i in 0..n {
            if self.op.mask.solid[i] != 0 {
                continue;
            }
            let du_m3 = if clip_control { 0.0 } else { c_tilde[i] * axial_vel_div_m3[i] };
            let next_f = self.fill[i] + (-net_flux_m3[i] + du_m3) / self.op.vol[i];
            self.fill[i] = if clip_control { next_f.clamp(0.0, 1.0) } else { next_f };
        }
    }

    fn redistribute_bounds_conservatively_octree(&mut self) -> f64 {
        let n = self.op.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            if let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf)
                && self.op.mask.solid[l] == 0
                && self.op.mask.solid[r] == 0
            {
                adj[l].push(r);
                adj[r].push(l);
            }
        }
        let mut total_moved_m3 = 0.0_f64;

        for i in 0..n {
            if self.op.mask.solid[i] != 0 {
                continue;
            }
            if self.fill[i] > 1.0 {
                let mut excess_m3 = (self.fill[i] - 1.0) * self.op.vol[i];
                self.fill[i] = 1.0;
                let cap_sum: f64 =
                    adj[i].iter().map(|&nb| (1.0 - self.fill[nb]).max(0.0) * self.op.vol[nb]).sum();
                if cap_sum > 0.0 {
                    let scale = (excess_m3 / cap_sum).min(1.0);
                    for &nb in &adj[i] {
                        let cap_m3 = (1.0 - self.fill[nb]).max(0.0) * self.op.vol[nb];
                        let take_m3 = cap_m3 * scale;
                        self.fill[nb] += take_m3 / self.op.vol[nb];
                        excess_m3 -= take_m3;
                        total_moved_m3 += take_m3;
                    }
                }
                if excess_m3 > 1e-16 * self.op.vol[i] {
                    let moved = self.bfs_redistribute_octree(&adj, i, excess_m3, true);
                    total_moved_m3 += moved;
                    let leftover = excess_m3 - moved;
                    if leftover > 0.0 {
                        self.fill[i] += leftover / self.op.vol[i];
                    }
                }
            } else if self.fill[i] < 0.0 {
                let mut deficit_m3 = -self.fill[i] * self.op.vol[i];
                self.fill[i] = 0.0;
                let avail_sum: f64 = adj[i].iter().map(|&nb| self.fill[nb].max(0.0) * self.op.vol[nb]).sum();
                if avail_sum > 0.0 {
                    let scale = (deficit_m3 / avail_sum).min(1.0);
                    for &nb in &adj[i] {
                        let avail_m3 = self.fill[nb].max(0.0) * self.op.vol[nb];
                        let give_m3 = avail_m3 * scale;
                        self.fill[nb] -= give_m3 / self.op.vol[nb];
                        deficit_m3 -= give_m3;
                        total_moved_m3 += give_m3;
                    }
                }
                if deficit_m3 > 1e-16 * self.op.vol[i] {
                    let moved = self.bfs_redistribute_octree(&adj, i, deficit_m3, false);
                    total_moved_m3 += moved;
                    let leftover = deficit_m3 - moved;
                    if leftover > 0.0 {
                        self.fill[i] -= leftover / self.op.vol[i];
                    }
                }
            }
        }
        total_moved_m3
    }

    fn bfs_redistribute_octree(
        &mut self,
        adj: &[Vec<usize>],
        start: usize,
        mut amount_m3: f64,
        is_excess: bool,
    ) -> f64 {
        let mut visited = vec![false; self.op.len()];
        let mut queue = VecDeque::new();
        visited[start] = true;
        queue.push_back(start);
        let mut moved_m3 = 0.0_f64;
        while let Some(u) = queue.pop_front() {
            if amount_m3 <= 1e-16 * self.op.vol[start] {
                break;
            }
            for &nb in &adj[u] {
                if visited[nb] {
                    continue;
                }
                visited[nb] = true;
                let room_m3 = if is_excess {
                    (1.0 - self.fill[nb]).max(0.0) * self.op.vol[nb]
                } else {
                    self.fill[nb].max(0.0) * self.op.vol[nb]
                };
                if room_m3 > 0.0 {
                    let take_m3 = room_m3.min(amount_m3);
                    if is_excess {
                        self.fill[nb] += take_m3 / self.op.vol[nb];
                    } else {
                        self.fill[nb] -= take_m3 / self.op.vol[nb];
                    }
                    amount_m3 -= take_m3;
                    moved_m3 += take_m3;
                    if amount_m3 <= 1e-16 * self.op.vol[start] {
                        break;
                    }
                }
                queue.push_back(nb);
            }
        }
        moved_m3
    }

    fn kinetic_and_potential_energy(&self) -> (f64, f64) {
        let n = self.op.len();
        let mut sum_u2_l = vec![0.0_f64; n];
        let mut cnt_l = vec![0usize; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            let u2 = self.face_vel[f_idx] * self.face_vel[f_idx];
            if let Some(l) = face.left_leaf {
                sum_u2_l[l] += u2;
                cnt_l[l] += 1;
            }
            if let Some(r) = face.right_leaf {
                sum_u2_l[r] += u2;
                cnt_l[r] += 1;
            }
        }
        let g = self.params.gravity;
        let z0 = self.op.grid.dims.origin.z;
        let dims = &self.op.grid.dims;
        let mut ke = 0.0_f64;
        let mut pe = 0.0_f64;
        for (i, &leaf) in self.op.grid.leaves().iter().enumerate() {
            if self.op.mask.solid[i] != 0 || self.fill[i] <= 0.0 {
                continue;
            }
            let m = self.params.rho_water * self.fill[i] * self.op.vol[i];
            let avg_u2 = if cnt_l[i] > 0 { 3.0 * sum_u2_l[i] / cnt_l[i] as f64 } else { 0.0 };
            ke += 0.5 * m * avg_u2;
            pe += m * g * (leaf.centre(dims).z - z0);
        }
        (ke, pe)
    }
}

#[inline]
fn subbox_transverse_bounds(
    face: &OctreeFace,
    donor_centre: Vec3,
    donor_is_left: bool,
) -> ([f64; 3], [f64; 3]) {
    let mut lo = [0.0; 3];
    let mut hi = [1.0; 3];
    if let FaceKind::FineSubFace { coarse_side, .. } = face.kind {
        let donor_is_coarse = (donor_is_left && coarse_side == CoarseSide::Left)
            || (!donor_is_left && coarse_side == CoarseSide::Right);
        if donor_is_coarse {
            let fc = [face.centre.x, face.centre.y, face.centre.z];
            let dc = [donor_centre.x, donor_centre.y, donor_centre.z];
            for t in face.axis.transverse_axes() {
                if fc[t] < dc[t] {
                    hi[t] = 0.5;
                } else {
                    lo[t] = 0.5;
                }
            }
        }
    }
    (lo, hi)
}

fn reconstruct_plic_planes_for(grid: &OctreeGrid, solid: &[u8], fill: &[f64]) -> Vec<Option<PlicPlane>> {
    let dims = &grid.dims;
    let leaves = grid.leaves();
    let mut planes = Vec::with_capacity(leaves.len());
    for (i, &leaf) in leaves.iter().enumerate() {
        let f = fill[i];
        if solid[i] != 0 || f <= 1e-14 || f >= 1.0 - 1e-14 {
            planes.push(None);
            continue;
        }
        let h = leaf.pitch(dims);
        let c = leaf.centre(dims);
        let normal = reconstruct_mixed_normal_octree(grid, solid, fill, c, h, f);
        let alpha = plic_alpha_from_volume(normal, f);
        let s1 = normal.x.abs() + normal.y.abs() + normal.z.abs();
        let signed_dist_centre_m = -(alpha - 0.5) * s1 * h;
        planes.push(Some(PlicPlane { normal, alpha, signed_dist_centre_m }));
    }
    planes
}

fn reconstruct_mixed_normal_octree(
    grid: &OctreeGrid,
    solid: &[u8],
    fill: &[f64],
    centre: Vec3,
    h: f64,
    f_center: f64,
) -> Vec3 {
    let mut stencil = [[[0.0_f64; 3]; 3]; 3];
    let mut is_fluid_nb = [[[true; 3]; 3]; 3];
    for (dk, dz) in (-1..=1_i32).enumerate() {
        for (dj, dy) in (-1..=1_i32).enumerate() {
            for (di, dx) in (-1..=1_i32).enumerate() {
                let probe = centre + Vec3::new(f64::from(dx) * h, f64::from(dy) * h, f64::from(dz) * h);
                if let Some(nb) = grid.find_leaf_at_point(probe)
                    && solid[nb] == 0
                {
                    stencil[dk][dj][di] = fill[nb];
                    is_fluid_nb[dk][dj][di] = true;
                } else {
                    stencil[dk][dj][di] = f_center;
                    is_fluid_nb[dk][dj][di] = false;
                }
            }
        }
    }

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
                        let v0 = plic_nb_volume(n, alpha0, f64::from(dx), f64::from(dy), f64::from(dz));
                        let v1 = plic_nb_volume(n1, alpha1, f64::from(dx), f64::from(dy), f64::from(dz));
                        let v2 = plic_nb_volume(n2, alpha2, f64::from(dx), f64::from(dy), f64::from(dz));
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
                let cand = (n + (t1 * d1 + t2 * d2) * factor).normalised();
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

#[inline]
fn plic_nb_volume(normal: Vec3, alpha_c: f64, di: f64, dj: f64, dk: f64) -> f64 {
    let s1 = normal.x.abs() + normal.y.abs() + normal.z.abs();
    if s1 <= 1e-30 {
        return if alpha_c >= 0.5 { 1.0 } else { 0.0 };
    }
    let neg_sum = if normal.x < 0.0 { normal.x } else { 0.0 }
        + if normal.y < 0.0 { normal.y } else { 0.0 }
        + if normal.z < 0.0 { normal.z } else { 0.0 };
    let s_c = alpha_c * s1 + neg_sum;
    let s_nb = s_c - (normal.x * di + normal.y * dj + normal.z * dk);
    let alpha_nb = (s_nb - neg_sum) / s1;
    plic_volume_unit(normal, alpha_nb)
}

fn compute_level_set_for(
    grid: &OctreeGrid,
    faces: &OctreeFaces,
    solid: &[u8],
    fill: &[f64],
    planes: &[Option<PlicPlane>],
    band_cells: usize,
) -> Vec<f64> {
    let dims = &grid.dims;
    let leaves = grid.leaves();
    let n = leaves.len();
    let h_min = dims.finest_pitch();
    let sentinel = 1e6 * h_min;

    let mut phi = vec![sentinel; n];
    let mut best_abs = vec![sentinel; n];
    let mut frozen = vec![false; n];

    for i in 0..n {
        if solid[i] != 0 {
            frozen[i] = true;
            continue;
        }
        phi[i] = if fill[i] > 0.5 { -sentinel } else { sentinel };
    }

    // Seed 1: exact PLIC plane signed distance in mixed cells + polygon distance to 3x3x3 neighbours.
    for (i, &leaf) in leaves.iter().enumerate() {
        let Some(plane) = planes[i] else {
            continue;
        };
        phi[i] = plane.signed_dist_centre_m;
        best_abs[i] = plane.signed_dist_centre_m.abs();
        frozen[i] = true;

        let c_i = leaf.centre(dims);
        let h_i = leaf.pitch(dims);
        for dz in -1..=1_i32 {
            for dy in -1..=1_i32 {
                for dx in -1..=1_i32 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let probe =
                        c_i + Vec3::new(f64::from(dx) * h_i, f64::from(dy) * h_i, f64::from(dz) * h_i);
                    if let Some(nb) = grid.find_leaf_at_point(probe)
                        && solid[nb] == 0
                        && planes[nb].is_none()
                    {
                        let d = plic_polygon_distance(leaves[nb].centre(dims), c_i, h_i, &plane);
                        if d < best_abs[nb] {
                            best_abs[nb] = d;
                            phi[nb] = (if fill[nb] > 0.5 { -1.0 } else { 1.0 }) * d;
                        }
                        frozen[nb] = true;
                    }
                }
            }
        }
    }

    // Seed 2: sharp aligned faces where `fill > 0.5` flips without mixed cells.
    for face in &faces.faces {
        let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
            continue;
        };
        if solid[l] != 0 || solid[r] != 0 || planes[l].is_some() || planes[r].is_some() {
            continue;
        }
        let liq_l = fill[l] > 0.5;
        let liq_r = fill[r] > 0.5;
        if liq_l != liq_r {
            let dl = 0.5 * leaves[l].pitch(dims);
            if dl < best_abs[l] {
                best_abs[l] = dl;
                phi[l] = if liq_l { -dl } else { dl };
                frozen[l] = true;
            }
            let dr = 0.5 * leaves[r].pitch(dims);
            if dr < best_abs[r] {
                best_abs[r] = dr;
                phi[r] = if liq_r { -dr } else { dr };
                frozen[r] = true;
            }
        }
    }

    // Seed 3: narrow-band Godunov Eikonal sweeps across the octree.
    let max_band = (band_cells as f64 + 2.0) * h_min;
    let sweep_sentinel = 1e5 * h_min;
    let n_sweeps = (band_cells + 3).clamp(3, 8);
    for _ in 0..n_sweeps {
        for rev in [false, true] {
            for idx in 0..n {
                let i = if rev { n - 1 - idx } else { idx };
                if frozen[i] || solid[i] != 0 {
                    continue;
                }
                let h_i = leaves[i].pitch(dims);
                let is_liq = fill[i] > 0.5;
                let sign = if is_liq { -1.0 } else { 1.0 };
                let mut same_ax = [sweep_sentinel; 3];
                let mut best_diff_lvl = sweep_sentinel;

                for (ax_idx, ax) in [FaceAxis::X, FaceAxis::Y, FaceAxis::Z].into_iter().enumerate() {
                    for pos in [false, true] {
                        match grid.face_neighbour(i, ax, pos) {
                            FaceNeighbour::Same(nb) => {
                                if solid[nb] == 0 && (phi[nb] < 0.0) == is_liq {
                                    same_ax[ax_idx] = same_ax[ax_idx].min(phi[nb].abs());
                                }
                            }
                            FaceNeighbour::Coarse(nb) => {
                                if solid[nb] == 0 && (phi[nb] < 0.0) == is_liq {
                                    let delta = 0.5 * (h_i + leaves[nb].pitch(dims));
                                    best_diff_lvl = best_diff_lvl.min(phi[nb].abs() + delta);
                                }
                            }
                            FaceNeighbour::Fine(subs) => {
                                for nb in subs {
                                    if solid[nb] == 0 && (phi[nb] < 0.0) == is_liq {
                                        let delta = 0.5 * (h_i + leaves[nb].pitch(dims));
                                        best_diff_lvl = best_diff_lvl.min(phi[nb].abs() + delta);
                                    }
                                }
                            }
                            FaceNeighbour::Boundary => {}
                        }
                    }
                }
                let d_new = godunov_eikonal_3d(same_ax[0], same_ax[1], same_ax[2], h_i).min(best_diff_lvl);
                if d_new < max_band && d_new < phi[i].abs() {
                    phi[i] = sign * d_new;
                }
            }
        }
    }

    phi
}

fn interface_band_mask_for(
    grid: &OctreeGrid,
    solid: &[u8],
    fill: &[f64],
    phi_ls: &[f64],
    band_cells: usize,
) -> Vec<bool> {
    let leaves = grid.leaves();
    let n = leaves.len();
    let h_min = grid.dims.finest_pitch();
    let band_limit = (band_cells as f64) * h_min + 1e-12 * h_min;
    let side = grid.dims.finest_side();
    let mut mask = vec![false; n];

    for (i, &leaf) in leaves.iter().enumerate() {
        if solid[i] != 0 {
            continue;
        }
        let f = fill[i];
        let is_mixed = f > 1e-14 && f < 1.0 - 1e-14;
        if is_mixed || phi_ls[i].abs() <= band_limit {
            mask[i] = true;
        }
        if is_mixed {
            let c = leaf.coords();
            let span = leaf.side_finest() as i32;
            for dz in -1..=1_i32 {
                for dy in -1..=1_i32 {
                    for dx in -1..=1_i32 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let qx = match dx {
                            -1 => c[0] as i32 - 1,
                            0 => c[0] as i32,
                            _ => c[0] as i32 + span,
                        };
                        let qy = match dy {
                            -1 => c[1] as i32 - 1,
                            0 => c[1] as i32,
                            _ => c[1] as i32 + span,
                        };
                        let qz = match dz {
                            -1 => c[2] as i32 - 1,
                            0 => c[2] as i32,
                            _ => c[2] as i32 + span,
                        };
                        if qx < 0 || qy < 0 || qz < 0 {
                            continue;
                        }
                        let (ux, uy, uz) = (qx as u32, qy as u32, qz as u32);
                        if ux < side
                            && uy < side
                            && uz < side
                            && let Some(nb) = grid.find_leaf_at_finest([ux, uy, uz])
                            && solid[nb] == 0
                        {
                            mask[nb] = true;
                        }
                    }
                }
            }
        } else {
            let is_liq = f > 0.5;
            for ax in [FaceAxis::X, FaceAxis::Y, FaceAxis::Z] {
                for pos in [false, true] {
                    match grid.face_neighbour(i, ax, pos) {
                        FaceNeighbour::Same(nb) | FaceNeighbour::Coarse(nb) => {
                            if solid[nb] == 0 && (fill[nb] > 0.5) != is_liq {
                                mask[i] = true;
                                mask[nb] = true;
                            }
                        }
                        FaceNeighbour::Fine(subs) => {
                            for nb in subs {
                                if solid[nb] == 0 && (fill[nb] > 0.5) != is_liq {
                                    mask[i] = true;
                                    mask[nb] = true;
                                }
                            }
                        }
                        FaceNeighbour::Boundary => {}
                    }
                }
            }
        }
    }

    mask
}

type InterfaceRefineTuple =
    (OctreeGrid, Vec<u8>, Vec<f64>, Vec<Option<PlicPlane>>, Vec<f64>, Option<Vec<f64>>);
type WaterTransferTuple = (OctreeGrid, Vec<u8>, Vec<f64>, Option<Vec<f64>>);
type CoarsenBudgetTuple = (OctreeGrid, Vec<u8>, Vec<f64>, Option<Vec<f64>>, usize);

fn transfer_water_to_target(
    cur_grid: &OctreeGrid,
    target_grid: &OctreeGrid,
    cur_solid: &[u8],
    cur_fill: &[f64],
    cur_planes: &[Option<PlicPlane>],
    cur_temp: Option<&[f64]>,
    naive_inject: bool,
) -> Result<WaterTransferTuple, FluidError> {
    let mut grid = cur_grid.clone();
    let mut solid = cur_solid.to_vec();
    let mut fill = cur_fill.to_vec();
    let mut planes = cur_planes.to_vec();
    let mut temp = cur_temp.map(<[f64]>::to_vec);

    loop {
        let mut max_split_level: Option<u8> = None;
        for &leaf in grid.leaves() {
            if leaf.level > 0 && target_grid.index_table().get(leaf.key, leaf.level).is_none() {
                max_split_level = Some(max_split_level.map_or(leaf.level, |m| m.max(leaf.level)));
            }
        }
        let Some(split_lvl) = max_split_level else {
            break;
        };
        let step_mask: Vec<bool> = grid
            .leaves()
            .iter()
            .map(|l| l.level == split_lvl && target_grid.index_table().get(l.key, l.level).is_none())
            .collect();

        let prev_ctrl = grid.control;
        let next_temp = if let Some(ref t) = temp {
            let (_, nt) = grid.prolong_selected_with_solid(t, &step_mask, Some(&solid))?;
            Some(nt)
        } else {
            None
        };

        let mut pairs: Vec<(OctreeLeaf, u8, f64)> = Vec::with_capacity(grid.leaf_count() + 64);
        for (i, &leaf) in grid.leaves().iter().enumerate() {
            if step_mask[i] && leaf.level > 0 {
                let s_p = solid[i];
                let f_p = fill[i];
                for o in 0..8u32 {
                    let child_leaf =
                        OctreeLeaf { key: child(leaf.key, leaf.level, o), level: leaf.level - 1 };
                    let f_c = if s_p != 0 {
                        0.0
                    } else if f_p <= 1e-14 || f_p >= 1.0 - 1e-14 || naive_inject {
                        f_p
                    } else if let Some(plane) = planes[i] {
                        let lo = [
                            if (o & 1) == 0 { 0.0 } else { 0.5 },
                            if (o & 2) == 0 { 0.0 } else { 0.5 },
                            if (o & 4) == 0 { 0.0 } else { 0.5 },
                        ];
                        let hi = [lo[0] + 0.5, lo[1] + 0.5, lo[2] + 0.5];
                        (plic_subbox_volume(plane.normal, plane.alpha, lo, hi) / 0.125).clamp(0.0, 1.0)
                    } else {
                        f_p
                    };
                    pairs.push((child_leaf, s_p, f_c));
                }
            } else {
                pairs.push((leaf, solid[i], fill[i]));
            }
        }
        pairs.sort_unstable_by_key(|p| p.0.key);
        let next_leaves: Vec<OctreeLeaf> = pairs.iter().map(|p| p.0).collect();
        let next_grid = if target_grid.control == OctreeControl::SkipBalanceControl {
            let mut tmp = OctreeGrid::new_root(grid.dims, grid.rule, OctreeControl::SkipBalanceControl);
            let leaf_set: BTreeSet<(u32, u8)> = next_leaves.iter().map(|l| (l.key, l.level)).collect();
            tmp.refine_where(|l, _| !leaf_set.contains(&(l.key, l.level)))?;
            tmp
        } else {
            let mut tmp = OctreeGrid::new_root(grid.dims, grid.rule, prev_ctrl);
            let leaf_set: BTreeSet<(u32, u8)> = next_leaves.iter().map(|l| (l.key, l.level)).collect();
            tmp.refine_where(|l, _| !leaf_set.contains(&(l.key, l.level)))?;
            tmp
        };

        // Map pairs in `next_grid` order (which is also sorted by Morton key).
        debug_assert_eq!(next_grid.leaves(), next_leaves.as_slice());
        grid = next_grid;
        solid = pairs.iter().map(|p| p.1).collect();
        fill = pairs.iter().map(|p| p.2).collect();
        planes = reconstruct_plic_planes_for(&grid, &solid, &fill);
        temp = next_temp;
    }

    Ok((grid, solid, fill, temp))
}

fn inherit_water_on_coarsen(
    old_grid: &OctreeGrid,
    old_solid: &[u8],
    old_fill: &[f64],
    old_temp: Option<&[f64]>,
    old_etas: &[f64],
    new_grid: &OctreeGrid,
) -> (Vec<u8>, Vec<f64>, Option<Vec<f64>>, Vec<f64>) {
    let mut next_solid = Vec::with_capacity(new_grid.leaf_count());
    let mut next_fill = Vec::with_capacity(new_grid.leaf_count());
    let mut next_etas = Vec::with_capacity(new_grid.leaf_count());
    let mut next_temp = old_temp.map(|_| Vec::with_capacity(new_grid.leaf_count()));
    for &leaf in new_grid.leaves() {
        if let Some(old_idx) = old_grid.index_table().get(leaf.key, leaf.level) {
            next_solid.push(old_solid[old_idx]);
            next_fill.push(old_fill[old_idx]);
            next_etas.push(old_etas[old_idx]);
            if let (Some(nt), Some(ot)) = (&mut next_temp, old_temp) {
                nt.push(ot[old_idx]);
            }
        } else {
            let mut sum_f = 0.0_f64;
            let mut sum_t = 0.0_f64;
            let mut max_eta = 0.0_f64;
            let c0_idx = old_grid
                .index_table()
                .get(leaf.key, leaf.level - 1)
                .expect("merged child 0 must exist in old_grid");
            for o in 0..8u32 {
                let c_idx = old_grid
                    .index_table()
                    .get(child(leaf.key, leaf.level, o), leaf.level - 1)
                    .expect("merged sibling must exist in old_grid");
                sum_f += old_fill[c_idx];
                if let Some(ot) = old_temp {
                    sum_t += ot[c_idx];
                }
                max_eta = max_eta.max(old_etas[c_idx]);
            }
            next_solid.push(old_solid[c0_idx]);
            next_fill.push(sum_f / 8.0);
            next_etas.push(max_eta);
            if let Some(nt) = &mut next_temp {
                nt.push(sum_t / 8.0);
            }
        }
    }
    (next_solid, next_fill, next_temp, next_etas)
}

#[allow(clippy::too_many_arguments)]
fn coarsen_water_homogeneous(
    mut cur_grid: OctreeGrid,
    mut cur_solid: Vec<u8>,
    mut cur_fill: Vec<f64>,
    mut cur_temp: Option<Vec<f64>>,
    protected: &[bool],
    etas: &[f64],
    eff_coarsen: f64,
    max_level: u8,
) -> (OctreeGrid, Vec<u8>, Vec<f64>, Option<Vec<f64>>, usize) {
    let mut cur_prot = protected.to_vec();
    let mut cur_etas = etas.to_vec();
    let mut total_merged = 0usize;
    for l in 0..max_level {
        let leaves = cur_grid.leaves();
        let n = leaves.len();
        let mut merge_keys: BTreeSet<(u32, u8)> = BTreeSet::new();
        let mut i = 0usize;
        while i < n {
            let first = leaves[i];
            if first.level == l && i + 7 < n && block(first.key, l + 1) == first.key {
                let s0 = cur_solid[i];
                let f0 = cur_fill[i];
                let is_bulk_homogeneous = (0..8).all(|o| {
                    let idx = i + o;
                    let sib = leaves[idx];
                    sib.level == l
                        && sib.key == child(first.key, l + 1, o as u32)
                        && cur_solid[idx] == s0
                        && !cur_prot[idx]
                        && ((f0 <= 1e-14 && cur_fill[idx] <= 1e-14)
                            || (f0 >= 1.0 - 1e-14 && cur_fill[idx] >= 1.0 - 1e-14))
                        && cur_etas[idx] < eff_coarsen
                });
                if is_bulk_homogeneous {
                    for o in 0..8 {
                        merge_keys.insert((leaves[i + o].key, l));
                    }
                    i += 8;
                    continue;
                }
            }
            i += 1;
        }
        if merge_keys.is_empty() {
            continue;
        }
        let Ok(res) =
            cur_grid.coarsen_where(&cur_fill, None, |leaf, _| merge_keys.contains(&(leaf.key, leaf.level)))
        else {
            break;
        };
        let merged_here = cur_grid.leaf_count().saturating_sub(res.grid.leaf_count()) / 7;
        if merged_here > 0 {
            let mut next_prot = Vec::with_capacity(res.grid.leaf_count());
            for &leaf in res.grid.leaves() {
                if let Some(old_idx) = cur_grid.index_table().get(leaf.key, leaf.level) {
                    next_prot.push(cur_prot[old_idx]);
                } else {
                    next_prot.push(false);
                }
            }
            let (nsol, nfill, ntemp, netas) = inherit_water_on_coarsen(
                &cur_grid,
                &cur_solid,
                &cur_fill,
                cur_temp.as_deref(),
                &cur_etas,
                &res.grid,
            );
            cur_grid = res.grid;
            cur_solid = nsol;
            cur_fill = nfill;
            cur_temp = ntemp;
            cur_etas = netas;
            cur_prot = next_prot;
            total_merged += merged_here;
        }
    }
    (cur_grid, cur_solid, cur_fill, cur_temp, total_merged)
}

#[allow(clippy::too_many_arguments)]
fn coarsen_water_to_budget(
    mut cur_grid: OctreeGrid,
    mut cur_solid: Vec<u8>,
    mut cur_fill: Vec<f64>,
    mut cur_temp: Option<Vec<f64>>,
    protected: &[bool],
    etas: &[f64],
    max_level: u8,
    max_leaves: usize,
) -> Result<CoarsenBudgetTuple, FluidError> {
    let mut cur_prot = protected.to_vec();
    let mut cur_etas = etas.to_vec();
    let mut total_merged = 0usize;
    while cur_grid.leaf_count() > max_leaves {
        let leaves = cur_grid.leaves();
        let n = leaves.len();
        let mut groups: Vec<(f64, u32, u8)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            let first = leaves[i];
            if first.level < max_level && i + 7 < n && block(first.key, first.level + 1) == first.key {
                let s0 = cur_solid[i];
                let mut max_eta = cur_etas[i];
                let eligible = (0..8).all(|o| {
                    let idx = i + o;
                    let sib = leaves[idx];
                    max_eta = max_eta.max(cur_etas[idx]);
                    sib.level == first.level
                        && sib.key == child(first.key, first.level + 1, o as u32)
                        && cur_solid[idx] == s0
                        && !cur_prot[idx]
                });
                if eligible {
                    groups.push((max_eta, first.key, first.level));
                    i += 8;
                    continue;
                }
            }
            i += 1;
        }
        if groups.is_empty() {
            return Err(FluidError::InvalidDims(format!(
                "max_leaves ({max_leaves}) cannot accommodate 2:1-balanced interface band ({} leaves)",
                cur_grid.leaf_count()
            )));
        }
        groups.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let needed = (cur_grid.leaf_count() - max_leaves).div_ceil(7).min(groups.len());
        let mut batch_end = needed;
        let mut merged_round = 0usize;
        loop {
            let mut merge_keys: BTreeSet<(u32, u8)> = BTreeSet::new();
            for &(_, p_key, l) in &groups[..batch_end] {
                for o in 0..8u32 {
                    merge_keys.insert((child(p_key, l + 1, o), l));
                }
            }
            let res = cur_grid
                .coarsen_where(&cur_fill, None, |leaf, _| merge_keys.contains(&(leaf.key, leaf.level)))?;
            let merged_here = cur_grid.leaf_count().saturating_sub(res.grid.leaf_count()) / 7;
            if merged_here > 0 {
                let mut next_prot = Vec::with_capacity(res.grid.leaf_count());
                for &leaf in res.grid.leaves() {
                    if let Some(old_idx) = cur_grid.index_table().get(leaf.key, leaf.level) {
                        next_prot.push(cur_prot[old_idx]);
                    } else {
                        next_prot.push(false);
                    }
                }
                let (nsol, nfill, ntemp, netas) = inherit_water_on_coarsen(
                    &cur_grid,
                    &cur_solid,
                    &cur_fill,
                    cur_temp.as_deref(),
                    &cur_etas,
                    &res.grid,
                );
                cur_grid = res.grid;
                cur_solid = nsol;
                cur_fill = nfill;
                cur_temp = ntemp;
                cur_etas = netas;
                cur_prot = next_prot;
                merged_round = merged_here;
                total_merged += merged_here;
                break;
            }
            if batch_end == groups.len() {
                break;
            }
            batch_end = (batch_end * 2).min(groups.len());
        }
        if merged_round == 0 {
            return Err(FluidError::InvalidDims(format!(
                "max_leaves ({max_leaves}) cannot accommodate 2:1-balanced interface band ({} leaves)",
                cur_grid.leaf_count()
            )));
        }
    }
    Ok((cur_grid, cur_solid, cur_fill, cur_temp, total_merged))
}

fn select_budget_capped_water_target(
    grid: &OctreeGrid,
    candidates: &[(usize, f64)],
    max_leaves: usize,
) -> Result<Option<OctreeGrid>, FluidError> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let try_prefix = |count: usize| -> Result<OctreeGrid, FluidError> {
        let marked: BTreeSet<(u32, u8)> = candidates[..count]
            .iter()
            .map(|&(idx, _)| {
                let l = grid.leaves()[idx];
                (l.key, l.level)
            })
            .collect();
        let mut cand = grid.clone();
        cand.refine_where(|leaf, _| marked.contains(&(leaf.key, leaf.level)))?;
        Ok(cand)
    };
    if let Ok(full) = try_prefix(candidates.len())
        && full.leaf_count() <= max_leaves
    {
        return Ok(Some(full));
    }
    let mut lo = 0usize;
    let mut hi = candidates.len();
    let mut best: Option<OctreeGrid> = None;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match try_prefix(mid) {
            Ok(g) if g.leaf_count() <= max_leaves => {
                best = Some(g);
                lo = mid;
            }
            _ => {
                hi = mid - 1;
            }
        }
    }
    Ok(best)
}

fn transfer_water_face_velocities(
    old_state: &OctreeWaterState,
    new_grid: &OctreeGrid,
    new_faces: &OctreeFaces,
    new_mask: &mut OctreeSolidMask,
) -> Vec<f64> {
    let f_count = new_faces.faces.len();
    let dims = &old_state.op.grid.dims;
    let half_h_min = 0.5 * dims.finest_pitch();
    let quant = |c: Vec3| -> [i64; 3] {
        [
            ((c.x - dims.origin.x) / half_h_min).round() as i64,
            ((c.y - dims.origin.y) / half_h_min).round() as i64,
            ((c.z - dims.origin.z) / half_h_min).round() as i64,
        ]
    };

    let mut exact_map: BTreeMap<(u8, u8, [i64; 3]), usize> = BTreeMap::new();
    let mut plane_map: BTreeMap<(u8, i64), Vec<usize>> = BTreeMap::new();
    for (f_idx, face) in old_state.op.faces.faces.iter().enumerate() {
        let q = quant(face.centre);
        let ax = face.axis.index() as u8;
        exact_map.insert((ax, face.level, q), f_idx);
        plane_map.entry((ax, q[ax as usize])).or_default().push(f_idx);
    }

    let vel_zero = old_state.face_vel.iter().all(|&v| v == 0.0);
    let n_old = old_state.op.len();
    let mut old_cell_vel = vec![Vec3::ZERO; n_old];
    if !vel_zero {
        let mut sum_minus = vec![[0.0_f64; 3]; n_old];
        let mut sum_plus = vec![[0.0_f64; 3]; n_old];
        for (f_idx, face) in old_state.op.faces.faces.iter().enumerate() {
            let ax = face.axis.index();
            let flux = old_state.op.mask.open_frac[f_idx] * face.area * old_state.face_vel[f_idx];
            if let Some(r) = face.right_leaf
                && old_state.op.mask.solid[r] == 0
            {
                sum_minus[r][ax] += flux;
            }
            if let Some(l) = face.left_leaf
                && old_state.op.mask.solid[l] == 0
            {
                sum_plus[l][ax] += flux;
            }
        }
        for (i, leaf) in old_state.op.grid.leaves().iter().enumerate() {
            if old_state.op.mask.solid[i] != 0 {
                continue;
            }
            let h = leaf.pitch(dims);
            let inv_area = 1.0 / (h * h);
            old_cell_vel[i] = Vec3::new(
                0.5 * (sum_minus[i][0] + sum_plus[i][0]) * inv_area,
                0.5 * (sum_minus[i][1] + sum_plus[i][1]) * inv_area,
                0.5 * (sum_minus[i][2] + sum_plus[i][2]) * inv_area,
            );
        }
    }

    let _ = new_grid;
    let mut out = vec![0.0_f64; f_count];
    for (f_idx, face) in new_faces.faces.iter().enumerate() {
        if new_mask.open_frac[f_idx] <= 0.0 {
            continue;
        }
        let ax = face.axis.index();
        let q = quant(face.centre);
        if let Some(&old_f) = exact_map.get(&(ax as u8, face.level, q)) {
            new_mask.open_frac[f_idx] = old_state.op.mask.open_frac[old_f];
            if new_mask.open_frac[f_idx] > 0.0 && !vel_zero {
                out[f_idx] = old_state.face_vel[old_f];
            }
            continue;
        }
        if let Some(candidates) = plane_map.get(&(ax as u8, q[ax])) {
            let [u_ax, v_ax] = face.axis.transverse_axes();
            let fc = [face.centre.x, face.centre.y, face.centre.z];
            let half_new = 0.5 * dims.level_pitch(face.level);
            let mut coarse_match = None;
            let mut fine_flux_sum = 0.0_f64;
            let mut fine_open_area_sum = 0.0_f64;
            let mut fine_total_area_sum = 0.0_f64;

            for &old_f_idx in candidates {
                let old_f = &old_state.op.faces.faces[old_f_idx];
                let oc = [old_f.centre.x, old_f.centre.y, old_f.centre.z];
                let half_old = 0.5 * dims.level_pitch(old_f.level);
                if old_f.level > face.level
                    && (fc[u_ax] - oc[u_ax]).abs() < half_old
                    && (fc[v_ax] - oc[v_ax]).abs() < half_old
                {
                    coarse_match =
                        Some((old_state.op.mask.open_frac[old_f_idx], old_state.face_vel[old_f_idx]));
                    break;
                }
                if old_f.level < face.level
                    && (oc[u_ax] - fc[u_ax]).abs() < half_new
                    && (oc[v_ax] - fc[v_ax]).abs() < half_new
                {
                    let a_old = old_state.op.mask.open_frac[old_f_idx];
                    let open_area = a_old * old_f.area;
                    fine_flux_sum += open_area * old_state.face_vel[old_f_idx];
                    fine_open_area_sum += open_area;
                    fine_total_area_sum += old_f.area;
                }
            }
            if let Some((a_coarse, v_coarse)) = coarse_match {
                new_mask.open_frac[f_idx] = a_coarse;
                if a_coarse > 0.0 && !vel_zero {
                    out[f_idx] = v_coarse;
                }
                continue;
            }
            if fine_total_area_sum > 0.0 {
                new_mask.open_frac[f_idx] = (fine_open_area_sum / fine_total_area_sum).clamp(0.0, 1.0);
                if fine_open_area_sum > 0.0 && !vel_zero {
                    out[f_idx] = fine_flux_sum / fine_open_area_sum;
                }
                continue;
            }
        }
        if vel_zero {
            continue;
        }
        let mut n_vec = Vec3::ZERO;
        let eps = 0.1 * dims.finest_pitch();
        match ax {
            0 => n_vec.x = eps,
            1 => n_vec.y = eps,
            2 => n_vec.z = eps,
            _ => unreachable!(),
        }
        let l_vel = old_state
            .op
            .grid
            .find_leaf_at_point(face.centre - n_vec)
            .filter(|&idx| old_state.op.mask.solid[idx] == 0)
            .map(|idx| old_cell_vel[idx]);
        let r_vel = old_state
            .op
            .grid
            .find_leaf_at_point(face.centre + n_vec)
            .filter(|&idx| old_state.op.mask.solid[idx] == 0)
            .map(|idx| old_cell_vel[idx]);
        let avg = match (l_vel, r_vel) {
            (Some(a), Some(b)) => (a + b) * 0.5,
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => Vec3::ZERO,
        };
        out[f_idx] = match ax {
            0 => avg.x,
            1 => avg.y,
            2 => avg.z,
            _ => unreachable!(),
        };
    }
    out
}

fn build_leaf_equal_faces(grid: &OctreeGrid, faces: &OctreeFaces) -> Vec<[[Option<usize>; 2]; 3]> {
    let mut table = vec![[[None; 2]; 3]; grid.leaf_count()];
    for (f_idx, face) in faces.faces.iter().enumerate() {
        let ax = face.axis.index();
        match face.kind {
            FaceKind::BoundaryMin => {
                if let Some(r) = face.right_leaf {
                    table[r][ax][0] = Some(f_idx);
                }
            }
            FaceKind::BoundaryMax => {
                if let Some(l) = face.left_leaf {
                    table[l][ax][1] = Some(f_idx);
                }
            }
            FaceKind::Equal => {
                if let Some(l) = face.left_leaf {
                    table[l][ax][1] = Some(f_idx);
                }
                if let Some(r) = face.right_leaf {
                    table[r][ax][0] = Some(f_idx);
                }
            }
            FaceKind::FineSubFace { coarse_side, .. } => match coarse_side {
                CoarseSide::Left => {
                    if let Some(r) = face.right_leaf {
                        table[r][ax][0] = Some(f_idx);
                    }
                }
                CoarseSide::Right => {
                    if let Some(l) = face.left_leaf {
                        table[l][ax][1] = Some(f_idx);
                    }
                }
            },
        }
    }
    table
}

#[inline]
const fn wall_face_from_axis(ax: usize, positive: bool) -> WallFace {
    match (ax, positive) {
        (0, false) => WallFace::XMin,
        (0, true) => WallFace::XMax,
        (1, false) => WallFace::YMin,
        (1, true) => WallFace::YMax,
        (_, false) => WallFace::ZMin,
        (_, true) => WallFace::ZMax,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::time::Instant;

    use super::*;
    use crate::fluid::octree::RefinementRegion;
    use crate::fluid::octree_refine::GoalRefinementControl;
    use crate::fluid::response::FluidResponseSpec;
    use crate::forward::{Channel, Instrument};

    fn test_spec(tower: Vec3) -> FluidResponseSpec {
        FluidResponseSpec::new(0, tower, Instrument::aion10(), Channel::Gradiometer).unwrap()
    }

    fn make_base_params() -> FreeSurfaceParams {
        FreeSurfaceParams {
            rho_water: 1000.0,
            nu: 1.0e-6,
            gravity: 9.81,
            gravity_dir: Vec3::new(0.0, 0.0, -1.0),
            z_ref: 0.0,
            ref_point: None,
            pressure_tol: 1e-12,
            pressure_max_iters: 256,
            theta_min: 1e-3,
            level_set_band_cells: 2,
            ..Default::default()
        }
    }

    fn set_divergence_free_swirl(state: &mut OctreeWaterState, amp: f64) {
        let dims = state.op.grid.dims;
        let l_box = dims.domain_size;
        let o = dims.origin;
        for (f_idx, face) in state.op.faces.faces.iter().enumerate() {
            if matches!(face.kind, FaceKind::BoundaryMin | FaceKind::BoundaryMax)
                || state.op.mask.open_frac[f_idx] <= 0.0
            {
                state.face_vel[f_idx] = 0.0;
                continue;
            }
            let p = face.centre - o;
            let xn = p.x / l_box;
            let yn = p.y / l_box;
            let zn = p.z / l_box;
            let pi = std::f64::consts::PI;
            // Smooth 3D divergence-free curl field vanishing on all outer walls.
            state.face_vel[f_idx] = match face.axis {
                FaceAxis::X => amp * (pi * xn).sin().powi(2) * (2.0 * pi * yn).sin() * (pi * zn).sin(),
                FaceAxis::Y => -amp * (2.0 * pi * xn).sin() * (pi * yn).sin().powi(2) * (pi * zn).sin(),
                FaceAxis::Z => 0.0,
            };
        }
    }

    fn check_ow1() -> (usize, usize, usize) {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        let h_min = dims.finest_pitch();
        let params = make_base_params();
        let eos = WaterEos::Constant(1000.0);
        let cfg = OctreeWaterRefineConfig::default();

        // 1. Flat horizontal surface starting from coarse level 3 (8 leaves).
        let coarse = OctreeGrid::new_uniform(dims, 3, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut flat = OctreeWaterState::new(
            coarse.clone(),
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        flat.set_flat_surface(3.37 * h_min).unwrap();
        let (flat_ref, _, _) =
            flat.regrid_interface_and_response(&[], ResponseCombineMode::MaxAbs, cfg, 0.05, 0).unwrap();
        flat_ref.check_interface_uniform_level(0).unwrap();
        flat_ref.op.grid.check_balanced().unwrap();
        assert!(
            flat_ref.op.len() <= (4096 * 60) / 100,
            "OW1 flat leaf_count {} > 60% of 4096",
            flat_ref.op.len()
        );

        // 2. Tilted plane starting from coarse level 3.
        let mut tilted = OctreeWaterState::new(
            coarse,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        tilted.set_hydrostatic_plane(Vec3::new(4.0, 4.0, 3.6), Vec3::new(0.25, 0.15, 1.0)).unwrap();
        let (tilt_ref, _, _) =
            tilted.regrid_interface_and_response(&[], ResponseCombineMode::MaxAbs, cfg, 0.05, 0).unwrap();
        tilt_ref.check_interface_uniform_level(0).unwrap();
        tilt_ref.op.grid.check_balanced().unwrap();
        assert!(
            tilt_ref.op.len() <= (4096 * 60) / 100,
            "OW1 tilted leaf_count {} > 60% of 4096",
            tilt_ref.op.len()
        );

        // 3. Spherical surface coarsening bulk from uniform level 0 -> compact graded band.
        let fine = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut sphere = OctreeWaterState::new(
            fine,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        let centre = Vec3::new(4.0, 4.0, 4.0);
        sphere.set_fill_from_sdf(|p| (p - centre).length() - 2.15).unwrap();
        let (sph_ref, _, _) =
            sphere.regrid_interface_and_response(&[], ResponseCombineMode::MaxAbs, cfg, 0.05, 0).unwrap();
        sph_ref.check_interface_uniform_level(0).unwrap();
        sph_ref.op.grid.check_balanced().unwrap();
        assert!(
            sph_ref.op.len() <= (4096 * 60) / 100,
            "OW1 sphere leaf_count {} > 60% of 4096",
            sph_ref.op.len()
        );

        // Paired failing control 1: SkipInterfaceRefineControl fails check_interface_uniform_level(0).
        let skip_cfg =
            OctreeWaterRefineConfig { control: OctreeWaterControl::SkipInterfaceRefineControl, ..cfg };
        let (unrefined, _, _) =
            flat.regrid_interface_and_response(&[], ResponseCombineMode::MaxAbs, skip_cfg, 0.05, 0).unwrap();
        assert!(
            unrefined.check_interface_uniform_level(0).is_err(),
            "SkipInterfaceRefineControl must fail check_interface_uniform_level(0)"
        );

        // Paired failing control 2: SkipBalanceControl fails check_balanced() and is rejected by build_free_surface.
        let unbal_cfg = OctreeWaterRefineConfig {
            interface_band_cells: 1,
            control: OctreeWaterControl::SkipBalanceControl,
            ..cfg
        };
        let coarse_drop = OctreeGrid::new_uniform(dims, 3, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut drop_state = OctreeWaterState::new(
            coarse_drop,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        let drop_c = Vec3::new(7.2, 7.2, 7.2);
        drop_state.set_fill_from_sdf(|p| (p - drop_c).length() - 0.85).unwrap();
        let unbal_grid = drop_state.refine_interface_band_grid(unbal_cfg).unwrap();
        assert!(unbal_grid.check_balanced().is_err(), "SkipBalanceControl must fail check_balanced()");
        assert!(
            drop_state
                .regrid_interface_and_response(&[], ResponseCombineMode::MaxAbs, unbal_cfg, 0.05, 0)
                .is_err(),
            "SkipBalanceControl must be rejected by build_free_surface"
        );

        (flat_ref.op.len(), tilt_ref.op.len(), sph_ref.op.len())
    }

    #[test]
    fn ow1_popinet_interface_refinement_and_balance() {
        let (n_flat, n_tilt, n_sph) = check_ow1();
        eprintln!("OW1: flat_leaves={n_flat}, tilted_leaves={n_tilt}, sphere_leaves={n_sph} (cap 2457)");
    }

    fn check_ow2() -> (usize, f64, f64) {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 3).unwrap();
        let h_min = dims.finest_pitch();
        let params = make_base_params();
        let eos = WaterEos::Linear { rho_ref_kg_m3: 1000.0, t_ref_c: 15.0, beta_per_k: 2.1e-4 };
        let tower = Vec3::new(-6.0, 1.5, 1.5);
        let spec = test_spec(tower);

        let temp_fn = |p: Vec3| -> f64 {
            let vn = p - Vec3::new(0.5, 1.5, 1.5);
            let vf = p - Vec3::new(6.5, 6.5, 1.5);
            15.0 + 8.0 * (-vn.dot(vn) / 0.4).exp() + 18.0 * (-vf.dot(vf) / 2.5).exp()
        };

        // Reference fine-level (level == 0) state with exact temperature profile.
        let fine_grid = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut ref_state = OctreeWaterState::new(
            fine_grid,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        ref_state.set_flat_surface(7.37 * h_min).unwrap();
        let temps_ref: Vec<f64> =
            ref_state.op.grid.leaves().iter().map(|l| temp_fn(l.centre(&dims))).collect();
        ref_state.set_temperature(temps_ref).unwrap();
        let ref_map = OctreeResponseMap::build(&ref_state.op.grid, spec).unwrap();
        let phi_exact = ref_state.evaluate_water_phase(&ref_map, OctreeWaterControl::None).unwrap();

        // Calibrate bulk goal-indicator thresholds on the interface-refined + bulk-coarsened scale.
        let resp0 =
            MultiTowerResponseMap::build(&ref_state.op.grid, &[spec], ResponseCombineMode::MaxAbs).unwrap();
        let dr0 = ref_state.compute_density_anomaly(
            &ref_state.op.mask.solid,
            &ref_state.fill,
            ref_state.temp_c.as_deref(),
        );
        let ind0 = compute_goal_indicators_with_solid(
            &ref_state.op.grid,
            &resp0,
            &dr0,
            Some(&ref_state.op.mask.solid),
            GoalRefinementControl::None,
        )
        .unwrap();
        let prot0 = ref_state.interface_band_mask(1);
        let max_bulk_eta = ind0
            .iter()
            .enumerate()
            .filter(|&(i, _)| !prot0[i] && ref_state.op.mask.solid[i] == 0)
            .map(|(_, b)| b.eta_rad)
            .fold(0.0_f64, f64::max);
        assert!(max_bulk_eta > 0.0, "expected positive bulk tower response indicator");

        let refine_th = 0.25 * max_bulk_eta;
        let coarsen_th = 0.01 * max_bulk_eta;
        let max_leaves = 215usize;
        let goal_cfg = GoalRefinementConfig::new(
            &dims,
            refine_th,
            coarsen_th,
            0,
            2,
            max_leaves,
            2,
            GoalRefinementControl::None,
        )
        .unwrap();
        let cfg = OctreeWaterRefineConfig {
            interface_level: 0,
            interface_band_cells: 1,
            goal: Some(goal_cfg),
            control: OctreeWaterControl::None,
        };

        let (refined, rep, _) = ref_state
            .regrid_interface_and_response(&[spec], ResponseCombineMode::MaxAbs, cfg, 0.05, 0)
            .unwrap();
        refined.check_interface_uniform_level(0).unwrap();
        refined.op.grid.check_balanced().unwrap();
        assert!(refined.op.len() <= max_leaves, "exceeded max_leaves {}", refined.op.len());
        assert!(rep.mass_rel_err <= 1e-13, "OW2 mass err {:.3e}", rep.mass_rel_err);

        // Near-tower bulk leaf should be strictly finer than far-corner bulk leaf.
        let near_leaf = refined.op.grid.find_leaf_at_point(Vec3::new(0.5, 1.5, 1.5)).unwrap();
        let far_leaf = refined.op.grid.find_leaf_at_point(Vec3::new(6.5, 6.5, 1.5)).unwrap();
        assert!(
            refined.op.grid.leaves()[near_leaf].level < refined.op.grid.leaves()[far_leaf].level,
            "near tower leaf level {} >= far leaf level {}",
            refined.op.grid.leaves()[near_leaf].level,
            refined.op.grid.leaves()[far_leaf].level
        );

        // Hysteresis dead band: small spatially varying temperature nudge causes zero chatter on re-regrid.
        let mut nudged = refined.clone();
        let nudged_leaves = nudged.op.grid.leaves().to_vec();
        if let Some(ref mut t) = nudged.temp_c {
            for (i, val) in t.iter_mut().enumerate() {
                let c = nudged_leaves[i].centre(&dims);
                *val += 1e-6 * ((c.x - 4.0) / 4.0 + 0.5 * (c.y - 4.0) / 4.0);
            }
        }
        let (_, rep_hyst, _) =
            nudged.regrid_interface_and_response(&[spec], ResponseCombineMode::MaxAbs, cfg, 0.05, 1).unwrap();
        assert_eq!(rep_hyst.refined_leaves, 0, "hysteresis chatter: unexpected splits");
        assert_eq!(rep_hyst.coarsened_groups, 0, "hysteresis chatter: unexpected merges");

        // Compare phase accuracy against BlindGradientControl at matched leaf budget.
        let prod_map = OctreeResponseMap::build(&refined.op.grid, spec).unwrap();
        let phi_prod = refined.evaluate_water_phase(&prod_map, OctreeWaterControl::None).unwrap();
        let prod_err = (phi_prod - phi_exact).abs() / phi_exact.abs().max(1e-30);

        let goal_blind = GoalRefinementConfig::new(
            &dims,
            refine_th,
            coarsen_th,
            0,
            2,
            max_leaves,
            2,
            GoalRefinementControl::BlindGradientControl,
        )
        .unwrap();
        let (blind_state, _, _) = ref_state
            .regrid_interface_and_response(
                &[spec],
                ResponseCombineMode::MaxAbs,
                OctreeWaterRefineConfig { goal: Some(goal_blind), ..cfg },
                0.05,
                0,
            )
            .unwrap();
        assert!(
            blind_state.op.len() <= max_leaves,
            "BlindGradientControl exceeded max_leaves {}",
            blind_state.op.len()
        );
        let blind_map = OctreeResponseMap::build(&blind_state.op.grid, spec).unwrap();
        let phi_blind = blind_state.evaluate_water_phase(&blind_map, OctreeWaterControl::None).unwrap();
        let blind_err = (phi_blind - phi_exact).abs() / phi_exact.abs().max(1e-30);
        assert!(
            blind_err > prod_err,
            "BlindGradientControl ({blind_err:.3e}) must have larger phase error than goal-oriented ({prod_err:.3e})"
        );

        // Paired failing control: max_leaves too small for balanced interface band returns InvalidDims.
        let tiny_goal =
            GoalRefinementConfig::new(&dims, refine_th, coarsen_th, 0, 2, 16, 2, GoalRefinementControl::None)
                .unwrap();
        let tiny_err = ref_state.regrid_interface_and_response(
            &[spec],
            ResponseCombineMode::MaxAbs,
            OctreeWaterRefineConfig { goal: Some(tiny_goal), ..cfg },
            0.05,
            0,
        );
        assert!(
            matches!(tiny_err, Err(FluidError::InvalidDims(_))),
            "insufficient max_leaves must return Err(FluidError::InvalidDims)"
        );

        (refined.op.len(), prod_err, blind_err)
    }

    #[test]
    fn ow2_combined_interface_and_tower_response_refinement() {
        let (leaves, prod_err, blind_err) = check_ow2();
        eprintln!("OW2: leaves={leaves}, prod_phase_err={prod_err:.3e}, blind_phase_err={blind_err:.3e}");
    }

    fn check_ow3() -> (f64, f64, f64, f64, f64, f64) {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        let h_min = dims.finest_pitch();
        let params = make_base_params();
        let eos = WaterEos::Constant(1000.0);

        // Build >= 3-level graded octree (levels 0, 1, 2, 3) with fine interface band around z = 6.5 m
        // and submerged liquid-liquid T-junctions in z < 6.0 m (levels 0 -> 1 -> 2 -> 3 inside the liquid).
        let regions = vec![
            RefinementRegion {
                min: Vec3::new(0.0, 0.0, 6.0),
                max: Vec3::new(8.0, 8.0, 7.5),
                target_level: 0,
            },
            RefinementRegion {
                min: Vec3::new(0.0, 0.0, 2.0),
                max: Vec3::new(4.0, 4.0, 6.0),
                target_level: 2,
            },
        ];
        let graded =
            OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap();
        let levels_present: BTreeSet<u8> = graded.leaves().iter().map(|l| l.level).collect();
        assert!(levels_present.len() >= 3, "expected >= 3 distinct octree levels, got {levels_present:?}");

        // 1. Aligned surface z_surf = 13.0 * h_min (6.5 m), fractional z_surf = 13.37 * h_min (6.685 m),
        //    and tilted hydrostatic plane all sitting in the level-0 band above liquid-liquid T-junctions.
        let mut aligned = OctreeWaterState::new(
            graded.clone(),
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        aligned.set_flat_surface(13.0 * h_min).unwrap();

        let mut frac = OctreeWaterState::new(
            graded.clone(),
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        frac.set_flat_surface(13.37 * h_min).unwrap();

        // Explicitly assert liquid-liquid T-junctions exist beneath the level-0 interface band.
        let liquid_tj_count = frac
            .op
            .faces
            .t_junctions
            .iter()
            .filter(|tj| {
                frac.op.fluid[tj.coarse_leaf] != 0
                    && tj.fine_faces.iter().all(|&f_idx| {
                        let face = &frac.op.faces.faces[f_idx];
                        face.left_leaf.is_some_and(|l| frac.op.fluid[l] != 0)
                            && face.right_leaf.is_some_and(|r| frac.op.fluid[r] != 0)
                    })
            })
            .count();
        assert!(liquid_tj_count > 0, "OW3 graded submerged bulk must contain liquid-liquid T-junctions");

        let tilt_pt = Vec3::new(4.0, 4.0, 6.65);
        let tilt_n = Vec3::new(0.10, 0.0, (1.0_f64 - 0.01).sqrt());
        let mut tilted = OctreeWaterState::new(
            graded.clone(),
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        tilted.set_hydrostatic_plane(tilt_pt, tilt_n).unwrap();

        // Operator SPD symmetry & zero nullspace check on fractional surface + submerged T-junctions.
        assert!(
            frac.op.pure_neumann_components().is_empty(),
            "free-surface operator with Dirichlet boundary must have empty pure-Neumann nullspace"
        );
        let n = frac.op.len();
        let mut x = vec![0.0_f64; n];
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            if frac.op.fluid[i] != 0 {
                x[i] = ((i * 37 + 11) % 97) as f64 / 97.0 - 0.5;
                y[i] = ((i * 53 + 23) % 89) as f64 / 89.0 - 0.5;
            }
        }
        let mut lx = vec![0.0_f64; n];
        let mut ly = vec![0.0_f64; n];
        frac.op.apply(&x, &mut lx);
        frac.op.apply(&y, &mut ly);
        let xly: f64 = x.iter().zip(ly.iter()).map(|(&a, &b)| a * b).sum();
        let ylx: f64 = y.iter().zip(lx.iter()).map(|(&a, &b)| a * b).sum();
        let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let y_norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        let lx_norm = lx.iter().map(|v| v * v).sum::<f64>().sqrt();
        let sym_err = (xly - ylx).abs()
            / (y_norm * lx_norm + x_norm * ly.iter().map(|v| v * v).sum::<f64>().sqrt()).max(1e-30);
        let rayleigh: f64 = x.iter().zip(lx.iter()).map(|(&a, &b)| a * b).sum();
        assert!(sym_err <= 1e-13, "OW3 symmetry error {sym_err:.3e} > 1e-13");
        assert!(rayleigh > 0.0, "OW3 operator must be strictly SPD (x^T L x = {rayleigh:.3e})");

        // Advance aligned & fractional still water for 20 steps, plus tilted plane for 10 steps.
        let mut max_spd = 0.0_f64;
        let mut max_div = 0.0_f64;
        let mut max_rem = 0.0_f64;
        for (state, steps) in [(&mut aligned, 20), (&mut frac, 20), (&mut tilted, 10)] {
            for _ in 0..steps {
                let rep = state.step(0.05).unwrap();
                max_spd = max_spd.max(rep.max_speed);
                max_div = max_div.max(rep.max_div_liquid);
                max_rem = max_rem.max(rep.ledger.relative_remainder());
            }
        }
        assert!(max_spd <= 1e-12, "OW3 still-water speed {max_spd:.3e} > 1e-12");
        assert!(max_div <= 1e-12, "OW3 still-water div {max_div:.3e} > 1e-12");
        assert!(max_rem <= 1e-13, "OW3 ledger remainder {max_rem:.3e} > 1e-13");

        // Dynamic ghost-fluid MGPCG projection check across liquid-liquid T-junctions.
        let mut dyn_check = frac.clone();
        set_divergence_free_swirl(&mut dyn_check, 0.25);
        for (f_idx, vel) in dyn_check.face_vel.iter_mut().enumerate() {
            if dyn_check.op.faces.faces[f_idx].axis == FaceAxis::Z && *vel == 0.0 {
                *vel = 0.02 * (f_idx % 5) as f64;
            }
        }
        let dyn_rep = dyn_check.step(0.02).unwrap();
        assert!(
            dyn_rep.max_div_liquid <= 1e-12,
            "OW3 dynamic ghost-fluid projection div {:.3e} > 1e-12",
            dyn_rep.max_div_liquid
        );

        // Regression check for viscous T-junction + tiny-theta free-surface stability (no theta amplification):
        // theta is clamped at theta_min = 1e-3, while nu = 0.05 gives physical CFL_visc = 0.004 << 1/6.
        let visc_params = FreeSurfaceParams { nu: 0.05, ..params };
        let mut visc_check = OctreeWaterState::new(
            graded.clone(),
            None,
            visc_params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        visc_check.set_flat_surface(13.001 * h_min).unwrap();
        set_divergence_free_swirl(&mut visc_check, 0.2);
        let visc_rep = visc_check.step(0.02).unwrap();
        assert!(visc_rep.max_speed.is_finite() && visc_rep.max_speed < 0.5);
        assert!(
            visc_rep.max_div_liquid <= 1e-12,
            "OW3 viscous free-surface T-junction div {:.3e} > 1e-12",
            visc_rep.max_div_liquid
        );

        // Regression check for outer BoundaryMin/BoundaryMax Dirichlet BC leaving air faces untouched.
        let dir_bcs = crate::fluid::octree_projection::DomainPressureBcs {
            x_min: crate::fluid::octree_projection::OctreePressureBc::Dirichlet(5.0),
            z_max: crate::fluid::octree_projection::OctreePressureBc::Dirichlet(5.0),
            ..crate::fluid::octree_projection::DomainPressureBcs::sealed_neumann()
        };
        let zeros_solid = vec![0u8; graded.leaf_count()];
        let dir_mask =
            OctreeSolidMask::from_solid_cells_with_bcs(&graded, &frac.op.faces, &zeros_solid, dir_bcs)
                .unwrap();
        let dir_op = OctreePoissonOperator::build_free_surface(
            graded.clone(),
            frac.op.faces.clone(),
            dir_mask,
            &frac.phi_ls,
            &params,
            OctreeProjectionControl::None,
        )
        .unwrap();
        let mut dir_u = vec![0.0_f64; dir_op.faces.faces.len()];
        let dir_p = vec![0.0_f64; dir_op.len()];
        dir_op.apply_pressure_gradient(&dir_p, 0.02, &mut dir_u).unwrap();
        let mut saw_air_boundary = false;
        let mut saw_liquid_boundary = false;
        for (f_idx, face) in dir_op.faces.faces.iter().enumerate() {
            match face.kind {
                FaceKind::BoundaryMin if dir_op.mask.face_dirichlet[f_idx].is_some() => {
                    if let Some(r) = face.right_leaf {
                        if dir_op.fluid[r] == 0 {
                            assert_eq!(dir_u[f_idx], 0.0, "BoundaryMin must not accelerate air face");
                            saw_air_boundary = true;
                        } else {
                            assert_ne!(dir_u[f_idx], 0.0, "BoundaryMin must accelerate liquid face");
                            saw_liquid_boundary = true;
                        }
                    }
                }
                FaceKind::BoundaryMax if dir_op.mask.face_dirichlet[f_idx].is_some() => {
                    if let Some(l) = face.left_leaf
                        && dir_op.fluid[l] == 0
                    {
                        assert_eq!(dir_u[f_idx], 0.0, "BoundaryMax must not accelerate air face");
                        saw_air_boundary = true;
                    }
                }
                _ => {}
            }
        }
        assert!(saw_air_boundary && saw_liquid_boundary);

        // Paired failing control 1: FullPressureControl breaks still-water rest.
        let mut full_ctrl = OctreeWaterState::new(
            graded.clone(),
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::FullPressureControl,
        )
        .unwrap();
        full_ctrl.set_hydrostatic_plane(tilt_pt, tilt_n).unwrap();
        let mut full_max_spd = 0.0_f64;
        for _ in 0..5 {
            let rep = full_ctrl.step(0.05).unwrap();
            full_max_spd = full_max_spd.max(rep.max_speed);
        }
        assert!(full_max_spd > 1e-2, "FullPressureControl expected > 1e-2 m/s, got {full_max_spd:.3e}");

        // Paired failing control 2: UnbalancedTJunctionFluxControl breaks operator symmetry on graded liquid T-junction.
        let submerged_tj_regions = vec![RefinementRegion {
            min: Vec3::new(0.0, 0.0, 0.0),
            max: Vec3::new(4.0, 4.0, 2.0),
            target_level: 0,
        }];
        let tj_grid =
            OctreeGrid::from_regions(dims, &submerged_tj_regions, BalanceRule::Face, OctreeControl::None)
                .unwrap();
        let tj_faces = tj_grid.build_faces();
        let tj_mask = OctreeSolidMask::sealed_box(&tj_grid, &tj_faces);
        let tj_phi: Vec<f64> = tj_grid.leaves().iter().map(|l| l.centre(&dims).z - 3.37 * h_min).collect();
        let bad_op = OctreePoissonOperator::build_free_surface(
            tj_grid,
            tj_faces,
            tj_mask,
            &tj_phi,
            &params,
            OctreeProjectionControl::UnbalancedTJunctionFluxControl,
        )
        .unwrap();
        let m = bad_op.len();
        let mut bx = vec![0.0_f64; m];
        let mut by = vec![0.0_f64; m];
        for i in 0..m {
            if bad_op.fluid[i] != 0 {
                bx[i] = ((i * 17 + 3) % 41) as f64 / 41.0 - 0.5;
                by[i] = ((i * 29 + 7) % 43) as f64 / 43.0 - 0.5;
            }
        }
        let mut blx = vec![0.0_f64; m];
        let mut bly = vec![0.0_f64; m];
        bad_op.apply(&bx, &mut blx);
        bad_op.apply(&by, &mut bly);
        let bxly: f64 = bx.iter().zip(bly.iter()).map(|(&a, &b)| a * b).sum();
        let bylx: f64 = by.iter().zip(blx.iter()).map(|(&a, &b)| a * b).sum();
        let bad_sym_err = (bxly - bylx).abs() / (bxly.abs().max(bylx.abs()).max(1e-30));
        assert!(bad_sym_err > 1e-2, "UnbalancedTJunctionFluxControl sym_err {bad_sym_err:.3e} <= 1e-2");

        (sym_err, max_spd, max_div, max_rem, full_max_spd, bad_sym_err)
    }

    #[test]
    fn ow3_ghost_fluid_spd_and_graded_still_water() {
        let (sym, spd, div, rem, ctrl_full, ctrl_tj) = check_ow3();
        eprintln!(
            "OW3: sym={sym:.3e}, max_spd={spd:.3e}, max_div={div:.3e}, rem={rem:.3e}, ctrl_full={ctrl_full:.3e}, ctrl_tj={ctrl_tj:.3e}"
        );
    }

    fn check_ow4() -> (f64, f64, f64, f64, f64, f64) {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 3).unwrap();
        let params = make_base_params();
        let eos = WaterEos::Constant(1000.0);
        let cfg = OctreeWaterRefineConfig::default();

        // Part A: Octree 3-sweep Weymouth-Yue advection on a graded octree around a liquid ball,
        // matched 1:1 (same swirl amp = 0.65 and 6 reversible steps) against ClipVofControl.
        let fine = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut init_adv = OctreeWaterState::new(
            fine,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        let ball_c = Vec3::new(3.2, 4.0, 3.8);
        init_adv.set_fill_from_sdf(|p| (p - ball_c).length() - 1.65).unwrap();
        let (mut adv_state, _, _) =
            init_adv.regrid_interface_and_response(&[], ResponseCombineMode::MaxAbs, cfg, 0.05, 0).unwrap();
        let mut clip_state = OctreeWaterState::new(
            adv_state.op.grid.clone(),
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::ClipVofControl,
        )
        .unwrap();
        clip_state.set_fill_from_sdf(|p| (p - ball_c).length() - 1.65).unwrap();

        set_divergence_free_swirl(&mut adv_state, 0.65);
        set_divergence_free_swirl(&mut clip_state, 0.65);
        for step in 0..6 {
            if step == 3 {
                for v in &mut adv_state.face_vel {
                    *v = -*v;
                }
                for v in &mut clip_state.face_vel {
                    *v = -*v;
                }
            }
            adv_state.advect_vof_with_velocity(0.35).unwrap();
            clip_state.advect_vof_with_velocity(0.35).unwrap();
        }
        for &f in &adv_state.fill {
            assert!((0.0..=1.0).contains(&f), "OW4 fill out of bounds: {f}");
        }
        let adv_mass_err = adv_state.ledger.relative_mass_error();
        let adv_rem = adv_state.ledger.relative_remainder();
        assert!(adv_mass_err <= 1e-13, "OW4 advection mass err {adv_mass_err:.3e} > 1e-13");
        assert!(adv_rem <= 1e-13, "OW4 advection remainder {adv_rem:.3e} > 1e-13");

        let clip_rem = clip_state.ledger.relative_remainder();
        assert!(clip_rem > 1e-3, "ClipVofControl expected remainder > 1e-3, got {clip_rem:.3e}");

        // Direct FineSubFace coarse-side mixed-cell PLIC flux regression test:
        // verify 4 sub-face fluxes out of a coarse mixed cell equal the full-face flux (not 4x!).
        let tj_dims = OctreeDims::new(Vec3::ZERO, 4.0, 2).unwrap();
        let tj_grid = OctreeGrid::from_regions(
            tj_dims,
            &[RefinementRegion {
                min: Vec3::new(2.0, 0.0, 0.0),
                max: Vec3::new(4.0, 4.0, 4.0),
                target_level: 0,
            }],
            BalanceRule::Face,
            OctreeControl::None,
        )
        .unwrap();
        let mut tj_vof = OctreeWaterState::new(
            tj_grid,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        tj_vof.set_flat_surface(0.9).unwrap();
        let dt_tj = 0.2;
        let u_tj = 0.5;
        let coarse_left = tj_vof.op.grid.find_leaf_at_point(Vec3::new(1.0, 1.0, 1.0)).unwrap();
        let coarse_plane = tj_vof.planes[coarse_left].expect("coarse leaf must be mixed");
        let h_coarse = tj_vof.op.grid.leaves()[coarse_left].pitch(&tj_dims);
        let cfl_coarse = u_tj * dt_tj / h_coarse;
        let expected_flux_m3 = plic_subbox_volume(
            coarse_plane.normal,
            coarse_plane.alpha,
            [1.0 - cfl_coarse, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ) * tj_vof.op.vol[coarse_left];
        for (f_idx, face) in tj_vof.op.faces.faces.iter().enumerate() {
            if face.axis == FaceAxis::X
                && matches!(face.kind, FaceKind::FineSubFace { .. })
                && face.left_leaf == Some(coarse_left)
            {
                tj_vof.face_vel[f_idx] = u_tj;
            }
        }
        let fine_rights: Vec<usize> = tj_vof
            .op
            .faces
            .faces
            .iter()
            .filter_map(|face| {
                if face.axis == FaceAxis::X
                    && matches!(face.kind, FaceKind::FineSubFace { .. })
                    && face.left_leaf == Some(coarse_left)
                {
                    face.right_leaf
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(fine_rights.len(), 4);
        let before_right_vol: f64 = fine_rights.iter().map(|&r| tj_vof.fill[r] * tj_vof.op.vol[r]).sum();
        let zeros = vec![0.0_f64; tj_vof.op.len()];
        tj_vof.sweep_vof_axis_octree(SweepAxis::X, dt_tj, &zeros, false);
        let after_right_vol: f64 = fine_rights.iter().map(|&r| tj_vof.fill[r] * tj_vof.op.vol[r]).sum();
        let fine_received_m3 = after_right_vol - before_right_vol;
        assert!(
            (fine_received_m3 - expected_flux_m3).abs() <= 1e-13,
            "FineSubFace coarse mixed flux mismatch: got {fine_received_m3:.6e}, expected {expected_flux_m3:.6e}"
        );

        // Part B: Exact PLIC-subbox refinement preserves mass <= 1e-14 and planar centroid/phase.
        let dims_plic = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        let coarse = OctreeGrid::new_uniform(dims_plic, 1, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut plane_state = OctreeWaterState::new(
            coarse,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        let p_pt = Vec3::new(4.0, 4.0, 3.8);
        let p_n = Vec3::new(0.25, 0.15, 0.95).normalised();
        plane_state.set_hydrostatic_plane(p_pt, p_n).unwrap();
        let spec = test_spec(Vec3::new(4.0, 4.0, 10.0));
        let (refined, rep, ev) = plane_state
            .regrid_interface_and_response(&[spec], ResponseCombineMode::MaxAbs, cfg, 0.05, 0)
            .unwrap();
        assert!(rep.mass_rel_err <= 1e-14, "OW4 PLIC-subbox mass err {:.3e} > 1e-14", rep.mass_rel_err);
        let phase_rel_jump = ev.delta_phi_regrid.abs() / ev.phi_before.abs().max(1e-30);
        assert!(phase_rel_jump <= 1e-4, "OW4 PLIC-subbox phase jump {phase_rel_jump:.3e} > 1e-4");

        // Failing control: NaiveInjectionControl smears planar interface and causes > 5x phase jump / smearing.
        let naive_cfg = OctreeWaterRefineConfig { control: OctreeWaterControl::NaiveInjectionControl, ..cfg };
        let (naive_ref, _, naive_ev) = plane_state
            .regrid_interface_and_response(&[spec], ResponseCombineMode::MaxAbs, naive_cfg, 0.05, 0)
            .unwrap();
        let naive_phase_jump = naive_ev.delta_phi_regrid.abs() / naive_ev.phi_before.abs().max(1e-30);
        let s1 = p_n.x.abs() + p_n.y.abs() + p_n.z.abs();
        let mut max_fill_err_plic = 0.0_f64;
        let mut max_fill_err_naive = 0.0_f64;
        for (i, &leaf) in refined.op.grid.leaves().iter().enumerate() {
            let h_i = leaf.pitch(&dims_plic);
            let d = p_n.dot(leaf.centre(&dims_plic) - p_pt);
            let exact_f = plic_volume_unit(p_n, (0.5 - d / (s1 * h_i)).clamp(0.0, 1.0));
            max_fill_err_plic = max_fill_err_plic.max((refined.fill[i] - exact_f).abs());
        }
        for (i, &leaf) in naive_ref.op.grid.leaves().iter().enumerate() {
            let h_i = leaf.pitch(&dims_plic);
            let d = p_n.dot(leaf.centre(&dims_plic) - p_pt);
            let exact_f = plic_volume_unit(p_n, (0.5 - d / (s1 * h_i)).clamp(0.0, 1.0));
            max_fill_err_naive = max_fill_err_naive.max((naive_ref.fill[i] - exact_f).abs());
        }

        // Uniform ClsvofGrid 1-to-1 round-trip parity (ready for TASK-S10-06 AW1).
        let u_grid = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut u_state = OctreeWaterState::new(
            u_grid,
            None,
            params,
            eos,
            OctreeSolverKind::default(),
            OctreeWaterControl::None,
        )
        .unwrap();
        u_state.set_flat_surface(3.37 * dims.finest_pitch()).unwrap();
        let clsvof_rt = u_state.to_uniform_clsvof().unwrap();
        let oct_rt = OctreeWaterState::from_uniform_clsvof(
            &clsvof_rt,
            &dims,
            BalanceRule::Face,
            OctreeSolverKind::default(),
        )
        .unwrap();
        assert!(
            (oct_rt.liquid_mass_kg() - u_state.liquid_mass_kg()).abs() <= 1e-12,
            "uniform ClsvofGrid round-trip mass mismatch"
        );
        assert!(
            max_fill_err_naive > 0.20 && max_fill_err_plic < 1e-3,
            "NaiveInjectionControl must smear plane (naive_err={max_fill_err_naive:.3e}, plic_err={max_fill_err_plic:.3e})"
        );
        assert!(
            naive_phase_jump > phase_rel_jump * 5.0,
            "NaiveInjectionControl phase jump {naive_phase_jump:.3e} must exceed PLIC-subbox {phase_rel_jump:.3e}"
        );

        (adv_mass_err, adv_rem, clip_rem, rep.mass_rel_err, phase_rel_jump, max_fill_err_naive)
    }

    #[test]
    fn ow4_octree_weymouth_yue_and_plic_subbox_refinement() {
        let (m_err, rem, clip_rem, sub_m, ph_jump, naive_smear) = check_ow4();
        eprintln!(
            "OW4: adv_mass={m_err:.3e}, adv_rem={rem:.3e}, clip_rem={clip_rem:.3e}, plic_subbox_mass={sub_m:.3e}, phase_jump={ph_jump:.3e}, naive_smear={naive_smear:.3e}"
        );
    }

    cav_validate::case! {
        test: ow5_validation_octree_water_adaptive,
        name: "fluid.octree_water_adaptive",
        subsystem: "fluid",
        slice: "S10",
        reference: ClosedForm,
        against: "Adaptive octree CLSVOF free-surface water solver: Popinet interface band & 2:1 balance (OW1), combined interface + tower-response refinement (OW2), ghost-fluid Dirichlet SPD operator & graded still water (OW3), octree Weymouth-Yue advection & PLIC-subbox refinement (OW4), and all paired failing controls (OW5)",
        unit: Relative,
        tolerance: 1e-11,
        measure: {
            let t0 = Instant::now();
            let _ = check_ow1();
            let (_, _, _) = check_ow2();
            let (sym, spd, div, rem, _, _) = check_ow3();
            let (adv_m, adv_rem, _, sub_m, _, _) = check_ow4();
            let elapsed_s = t0.elapsed().as_secs_f64();
            assert!(
                elapsed_s < 5.0,
                "octree_water validation exceeded 5 s debug budget: {elapsed_s:.3} s"
            );
            let worst = sym.max(spd).max(div).max(rem).max(adv_m).max(adv_rem).max(sub_m);
            cav_validate::Measured::Error(worst)
        },
    }
}
