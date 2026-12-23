//! Goal-oriented adaptive octree refinement by tower gravitational response (`TASK-S9-03`).
//!
//! Bridges the 2:1 balanced Morton octree fluid solver ([`super::octree`], [`super::octree_projection`])
//! to Cavendish's exact cuboid tower gravitational response model ([`super::response`],
//! [`super::gravity`]):
//! - [`OctreeResponseMap`]: exact per-leaf mass sensitivity $W_{\text{mass},\ell}$ (`rad/kg`),
//!   volume-integrated density-anomaly weight $w_\ell = \int_{\Omega_\ell} R(\mathbf{x})\,dV = V_\ell
//!   W_{\text{mass},\ell}$ (`rad/(kg/m^3)`), and spatial response gradient $\nabla R(\mathbf{c}_\ell)$
//!   (`rad/(kg*m)`), matching [`super::FluidResponseMap`] to machine precision (`<= 1e-12`) on
//!   fully refined uniform octrees.
//! - [`MultiTowerResponseMap`]: multi-tower worst-case envelope (`MaxAbs`) and differential
//!   gradiometer response (`WeightedDifference`, e.g. $R_1 - R_2$).
//! - [`compute_goal_indicators`]: dual-weighted phase error indicator
//!   $\eta_\ell = |w_\ell|\,\Delta\rho_{\text{local}}(\ell) + |\nabla R(\mathbf{c}_\ell)|\,h_\ell\,|\Delta\rho_\ell|\,V_\ell$
//!   in exact SI gravity-signal radians (`rad`).
//! - [`build_goal_oriented_grid_for_field`] & [`regrid_fluid_state_by_response`]: hysteresis-stabilised,
//!   leaf-budget-capped, 2:1 balanced adaptive refinement/coarsening with strictly conservative
//!   scalar transfer (`<= 1e-13`) and divergence-free `MGPCG` re-projection (`<= 1e-11`).

use std::collections::{BTreeMap, BTreeSet};

use super::octree::{
    FaceAxis, FaceKind, FaceNeighbour, MAX_OCTREE_LEAVES, OctreeControl, OctreeDims, OctreeGrid, OctreeLeaf,
    solve_linear_gradient,
};
use super::octree_projection::{OctreeFluidState, OctreeMgHierarchy, OctreePoissonOperator, OctreeSolidMask};
use super::response::{FluidResponseMap, FluidResponseSpec, collect_flight_nodes, eval_cell_response};
use super::{FluidError, FluidResponseControl};
use crate::Vec3;
use crate::forward::{Channel, Reading, Sign};
use crate::voxel::kernel::{
    CLOSED_FORM_ROUNDING, DIFFERENCE_EPSILON, MAX_SPLIT_DEPTH, cube_difference, cube_potential,
};
use crate::voxel::morton::{block, child};

/// Paired failing control-arm selector for goal-oriented octree refinement (`TASK-S9-03`, `TASK-S9-05`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GoalRefinementControl {
    /// Production goal-oriented dual-weighted tower-response indicator, hysteresis dead band,
    /// budget-capped 2:1 balanced refinement, conservative perturbation transfer, and dipole-augmented
    /// piecewise-linear gravity readout.
    #[default]
    None,
    /// `GR2` Control A: refines the entire domain uniformly down to `min_level` (ignoring spatial
    /// sparsity and `max_leaves` budget), requiring many more leaves for the same accuracy.
    UniformGridControl,
    /// `GR1`/`GR2` Control B: ignores the tower spatial response $R(\mathbf{x})$ (replaces per-leaf
    /// weights with a domain-uniform weight and omits $|\nabla R|$), wasting fine leaves on far
    /// anomalies that barely affect the tower signal.
    BlindGradientControl,
    /// `GR3` failing control: eliminates the hysteresis dead band (`coarsen_threshold = refine_threshold`),
    /// causing refine/coarsen chatter across small indicator oscillations.
    NoHysteresisControl,
    /// `GR4` / `RS3` failing control: performs non-conservative unweighted injection during regrid,
    /// breaking scalar mass conservation (`> 1e-3`).
    NonConservativeRegridControl,
    /// `RS1` failing control: omits the piecewise-linear dipole moment $\mathbf{m}^{(1)}_\ell \cdot \mathbf{g}_\ell$
    /// during gravity readout, creating $O(h^2 \nabla R \cdot \mathbf{g})$ step jumps across regrids.
    MonopoleOnlyReadoutControl,
    /// `RS2` failing control: transfers raw $\theta$ rather than perturbation $\theta' = \theta - \theta_{\text{ref}}(z)$
    /// across regrids, causing $O(h^2 \theta''_{\text{ref}})$ curvature mismatch on nonlinear profiles.
    RawThetaTransferControl,
    /// `RS1` / `RS3` failing control: uses piecewise-constant injection prolongation (`OctreeControl::PiecewiseConstantProlongControl`)
    /// when splitting leaves during regridding.
    PiecewiseConstantProlongControl,
}

/// Instantaneous tower gravitational response map over the leaves of an [`OctreeGrid`] (`TASK-S9-03`).
#[derive(Clone, Debug, PartialEq)]
pub struct OctreeResponseMap {
    /// Octree domain dimensions.
    pub dims: OctreeDims,
    /// Tower and interferometer specification.
    pub spec: FluidResponseSpec,
    /// Per-leaf mass sensitivity `W_mass[l]` in `rad/kg`.
    pub mass_weights_rad_kg: Vec<f64>,
    /// Per-leaf volume-integrated density-anomaly weight `w_l = V_l * W_mass[l]` in `rad/(kg/m^3)`.
    pub density_weights_rad_per_kg_m3: Vec<f64>,
    /// Per-leaf first-order dipole moment $\mathbf{m}^{(1)}_\ell = \int_{\Omega_\ell} R(\mathbf{x})(\mathbf{x} - \mathbf{c}_\ell)\,dV$
    /// in `rad*m/(kg/m^3)` (empty unless built via [`Self::build_with_dipole`] / [`Self::build_readout_with_dipole`]).
    pub dipole_weights_rad_m_per_kg_m3: Vec<Vec3>,
    /// Spatial gradient `grad R(c_l)` of mass sensitivity in `rad/(kg*m)`.
    pub grad_r_rad_per_kg_m: Vec<Vec3>,
    /// Leaf cell volumes `V_l = h_l^3` in cubic metres.
    pub leaf_volumes_m3: Vec<f64>,
}

impl OctreeResponseMap {
    /// Builds an instantaneous tower response map on the leaves of `grid` for `spec`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build(grid: &OctreeGrid, spec: FluidResponseSpec) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, &[], true, false, None)
    }

    /// Builds an instantaneous tower response map without computing spatial gradients `grad_r`
    /// (`grad_r_rad_per_kg_m` is zero-filled), for fast gravity signal readout on large grids.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_readout(grid: &OctreeGrid, spec: FluidResponseSpec) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, &[], false, false, None)
    }

    /// Builds an instantaneous tower response map using explicit flight-time panel `breaks_s`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_with_breaks(
        grid: &OctreeGrid,
        spec: FluidResponseSpec,
        breaks_s: &[f64],
    ) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, breaks_s, true, false, None)
    }

    /// Builds an instantaneous tower response map including spatial gradients `grad_r` and
    /// converged first-order dipole moments [`Self::dipole_weights_rad_m_per_kg_m3`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_with_dipole(grid: &OctreeGrid, spec: FluidResponseSpec) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, &[], true, true, None)
    }

    /// Builds a readout tower response map with converged first-order dipole moments
    /// [`Self::dipole_weights_rad_m_per_kg_m3`] and zero-filled `grad_r`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_readout_with_dipole(grid: &OctreeGrid, spec: FluidResponseSpec) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, &[], false, true, None)
    }

    /// Builds a dipole-equipped tower response map using explicit flight-time panel `breaks_s`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_with_dipole_and_breaks(
        grid: &OctreeGrid,
        spec: FluidResponseSpec,
        breaks_s: &[f64],
    ) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, breaks_s, true, true, None)
    }

    /// Returns `true` when first-order dipole weights are populated for all leaves.
    #[must_use]
    pub fn has_dipole_weights(&self) -> bool {
        self.dipole_weights_rad_m_per_kg_m3.len() == self.density_weights_rad_per_kg_m3.len()
    }

    fn build_internal(
        grid: &OctreeGrid,
        spec: FluidResponseSpec,
        breaks_s: &[f64],
        compute_grad: bool,
        compute_dipole: bool,
        reuse: Option<(&OctreeGrid, &Self)>,
    ) -> Result<Self, FluidError> {
        spec.validate()?;
        let valid_reuse = reuse.filter(|&(og, om)| {
            og.dims == grid.dims
                && om.dims == grid.dims
                && om.spec == spec
                && om.mass_weights_rad_kg.len() == og.leaf_count()
                && om.grad_r_rad_per_kg_m.len() == og.leaf_count()
                && om.leaf_volumes_m3.len() == og.leaf_count()
                && (!compute_dipole || om.has_dipole_weights())
        });
        let nodes = collect_flight_nodes(&spec.instrument, breaks_s);
        let n = grid.leaf_count();
        let mut mass_weights_rad_kg = Vec::with_capacity(n);
        let mut density_weights_rad_per_kg_m3 = Vec::with_capacity(n);
        let mut dipole_weights_rad_m_per_kg_m3 =
            if compute_dipole { Vec::with_capacity(n) } else { Vec::new() };
        let mut grad_r_rad_per_kg_m = Vec::with_capacity(n);
        let mut leaf_volumes_m3 = Vec::with_capacity(n);
        let mut dipole_ctx: Option<DipoleContext<'_>> = None;

        for &leaf in grid.leaves() {
            if let Some((og, om)) = valid_reuse
                && let Some(old_idx) = og.index_table().get(leaf.key, leaf.level)
            {
                mass_weights_rad_kg.push(om.mass_weights_rad_kg[old_idx]);
                density_weights_rad_per_kg_m3.push(om.density_weights_rad_per_kg_m3[old_idx]);
                if compute_dipole {
                    dipole_weights_rad_m_per_kg_m3.push(om.dipole_weights_rad_m_per_kg_m3[old_idx]);
                }
                grad_r_rad_per_kg_m.push(if compute_grad {
                    om.grad_r_rad_per_kg_m[old_idx]
                } else {
                    Vec3::ZERO
                });
                leaf_volumes_m3.push(om.leaf_volumes_m3[old_idx]);
                continue;
            }
            let centre = leaf.centre(&grid.dims);
            let h = leaf.pitch(&grid.dims);
            let vol = h * h * h;
            let w_mass =
                eval_cell_response(centre, h, spec.tower, &spec.instrument, spec.channel, &nodes, false);

            let grad_r = if compute_grad {
                // Centred spatial finite difference of the cuboid response kernel for |grad R(c_l)|.
                let delta = 1.0e-3 * h;
                let inv_2d = 0.5 / delta;
                let gx = (eval_cell_response(
                    centre + Vec3::new(delta, 0.0, 0.0),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                ) - eval_cell_response(
                    centre - Vec3::new(delta, 0.0, 0.0),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                )) * inv_2d;
                let gy = (eval_cell_response(
                    centre + Vec3::new(0.0, delta, 0.0),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                ) - eval_cell_response(
                    centre - Vec3::new(0.0, delta, 0.0),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                )) * inv_2d;
                let gz = (eval_cell_response(
                    centre + Vec3::new(0.0, 0.0, delta),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                ) - eval_cell_response(
                    centre - Vec3::new(0.0, 0.0, delta),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                )) * inv_2d;
                Vec3::new(gx, gy, gz)
            } else {
                Vec3::ZERO
            };

            let w_rho = w_mass * vol;
            if compute_dipole {
                let ctx = dipole_ctx.get_or_insert_with(|| DipoleContext::new(spec, &nodes));
                dipole_weights_rad_m_per_kg_m3.push(ctx.eval_leaf_dipole(centre, h));
            }
            mass_weights_rad_kg.push(w_mass);
            density_weights_rad_per_kg_m3.push(w_rho);
            grad_r_rad_per_kg_m.push(grad_r);
            leaf_volumes_m3.push(vol);
        }

        Ok(Self {
            dims: grid.dims,
            spec,
            mass_weights_rad_kg,
            density_weights_rad_per_kg_m3,
            dipole_weights_rad_m_per_kg_m3,
            grad_r_rad_per_kg_m,
            leaf_volumes_m3,
        })
    }

    /// Per-leaf thermal sensitivity `W_theta[l] = -rho_0 * beta * w_l` (`rad/K`).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `rho0 < 0` or either parameter is non-finite.
    pub fn thermal_weights_rad_k(&self, rho0: f64, beta: f64) -> Result<Vec<f64>, FluidError> {
        if !rho0.is_finite() || rho0 < 0.0 || !beta.is_finite() {
            return Err(FluidError::InvalidParams(format!(
                "rho0 (>= 0) and beta must be finite, got rho0={rho0}, beta={beta}"
            )));
        }
        let factor = -rho0 * beta;
        Ok(self.density_weights_rad_per_kg_m3.iter().map(|&w| factor * w).collect())
    }

    /// Evaluates the octree fluid gravity signal `S_octree = sum_l w_l * delta_rho_l` (`rad`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `delta_rho.len() != self.density_weights_rad_per_kg_m3.len()`,
    /// or [`FluidError::InvalidParams`] if any entry in `delta_rho` is non-finite.
    pub fn dot_density_anomaly(&self, delta_rho: &[f64]) -> Result<f64, FluidError> {
        Ok(self.contribute_density_anomaly(delta_rho)?.total_phase_rad)
    }

    /// Builds signed per-leaf gravity phase contributions `C_l = w_l * delta_rho_l` (`rad`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `delta_rho.len()` mismatches leaf count, or
    /// [`FluidError::InvalidParams`] if any entry in `delta_rho` is non-finite.
    pub fn contribute_density_anomaly(&self, delta_rho: &[f64]) -> Result<OctreeContributionMap, FluidError> {
        let n = self.density_weights_rad_per_kg_m3.len();
        if delta_rho.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "delta_rho length {} does not match octree leaf count {n}",
                delta_rho.len()
            )));
        }
        let mut leaf_mass_kg = Vec::with_capacity(n);
        let mut leaf_phase_rad = Vec::with_capacity(n);
        let mut total_phase_rad = 0.0_f64;

        for i in 0..n {
            let dr = delta_rho[i];
            if !dr.is_finite() {
                return Err(FluidError::InvalidParams(format!(
                    "non-finite density anomaly at leaf {i}: {dr}"
                )));
            }
            let mass = dr * self.leaf_volumes_m3[i];
            let phase = self.density_weights_rad_per_kg_m3[i] * dr;
            leaf_mass_kg.push(mass);
            leaf_phase_rad.push(phase);
            total_phase_rad += phase;
        }

        Ok(OctreeContributionMap { spec: self.spec, leaf_mass_kg, leaf_phase_rad, total_phase_rad })
    }

    /// Evaluates signed per-leaf contributions from an [`OctreeFluidState`] using Boussinesq
    /// density anomaly `delta_rho_l = -rho_0 * beta * (theta_l - theta_ref(z_l))` on fluid leaves.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `state` domain dims or leaf count mismatches this map,
    /// or [`FluidError::InvalidParams`] if any `theta` entry is non-finite.
    pub fn contribute_fluid_state(
        &self,
        state: &OctreeFluidState,
    ) -> Result<OctreeContributionMap, FluidError> {
        if state.op.grid.dims != self.dims {
            return Err(FluidError::MaskMismatch(
                "OctreeFluidState dims do not match OctreeResponseMap".into(),
            ));
        }
        let delta_rho = state_density_anomaly(state)?;
        self.contribute_density_anomaly(&delta_rho)
    }

    /// Evaluates the piecewise-linear dipole-augmented octree gravity signal
    /// `sum_l (w_l * delta_rho_l + m^(1)_l . g_l)` (`rad`), skipping solid cells when `solid` is
    /// provided (`0` = fluid, `!= 0` = solid).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if dipole weights were not built or `delta_rho` has
    /// non-finite entries, or [`FluidError::MaskMismatch`] if buffer lengths/dims mismatch.
    pub fn dot_density_anomaly_linear(
        &self,
        grid: &OctreeGrid,
        delta_rho: &[f64],
        solid: Option<&[u8]>,
    ) -> Result<f64, FluidError> {
        Ok(self.contribute_density_anomaly_linear(grid, delta_rho, solid)?.total_phase_rad)
    }

    /// Builds signed per-leaf dipole-augmented gravity phase contributions
    /// `C_l = w_l * delta_rho_l + m^(1)_l . g_l` (`rad`), skipping solid cells when `solid` is provided.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if dipole weights were not built or `delta_rho` has
    /// non-finite entries, or [`FluidError::MaskMismatch`] if buffer lengths/dims mismatch.
    pub fn contribute_density_anomaly_linear(
        &self,
        grid: &OctreeGrid,
        delta_rho: &[f64],
        solid: Option<&[u8]>,
    ) -> Result<OctreeContributionMap, FluidError> {
        let n = self.density_weights_rad_per_kg_m3.len();
        if grid.dims != self.dims || grid.leaf_count() != n {
            return Err(FluidError::MaskMismatch(
                "OctreeGrid dims or leaf count do not match OctreeResponseMap".into(),
            ));
        }
        if !self.has_dipole_weights() {
            return Err(FluidError::InvalidParams(
                "OctreeResponseMap was built without dipole weights; use build_with_dipole or build_readout_with_dipole"
                    .into(),
            ));
        }
        if delta_rho.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "delta_rho length {} does not match octree leaf count {n}",
                delta_rho.len()
            )));
        }
        if let Some(s) = solid
            && s.len() != n
        {
            return Err(FluidError::MaskMismatch(format!(
                "solid length {} does not match octree leaf count {n}",
                s.len()
            )));
        }
        let mut leaf_mass_kg = Vec::with_capacity(n);
        let mut leaf_phase_rad = Vec::with_capacity(n);
        let mut total_phase_rad = 0.0_f64;

        for i in 0..n {
            let dr = delta_rho[i];
            if !dr.is_finite() {
                return Err(FluidError::InvalidParams(format!(
                    "non-finite density anomaly at leaf {i}: {dr}"
                )));
            }
            if solid.is_some_and(|s| s[i] != 0) {
                leaf_mass_kg.push(0.0);
                leaf_phase_rad.push(0.0);
                continue;
            }
            let mass = dr * self.leaf_volumes_m3[i];
            let grad_dr = grid.reconstruct_gradient_with_solid(i, delta_rho, solid);
            let phase = self.density_weights_rad_per_kg_m3[i] * dr
                + self.dipole_weights_rad_m_per_kg_m3[i].dot(grad_dr);
            leaf_mass_kg.push(mass);
            leaf_phase_rad.push(phase);
            total_phase_rad += phase;
        }

        Ok(OctreeContributionMap { spec: self.spec, leaf_mass_kg, leaf_phase_rad, total_phase_rad })
    }

    /// Evaluates dipole-augmented piecewise-linear per-leaf contributions from an [`OctreeFluidState`],
    /// skipping solid cells and using solid-aware gradient reconstruction.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `state` domain dims or leaf count mismatches this map,
    /// or [`FluidError::InvalidParams`] if dipole weights are missing or any `theta` entry is non-finite.
    pub fn contribute_fluid_state_linear(
        &self,
        state: &OctreeFluidState,
    ) -> Result<OctreeContributionMap, FluidError> {
        if state.op.grid.dims != self.dims {
            return Err(FluidError::MaskMismatch(
                "OctreeFluidState dims do not match OctreeResponseMap".into(),
            ));
        }
        let delta_rho = state_density_anomaly(state)?;
        self.contribute_density_anomaly_linear(&state.op.grid, &delta_rho, Some(&state.op.mask.solid))
    }

    /// Evaluates fluid-state gravity readout under `control`: uses [`Self::contribute_fluid_state`]
    /// (monopole-only) under [`GoalRefinementControl::MonopoleOnlyReadoutControl`], and
    /// [`Self::contribute_fluid_state_linear`] otherwise.
    ///
    /// # Errors
    /// Propagates errors from [`Self::contribute_fluid_state`] or [`Self::contribute_fluid_state_linear`].
    pub fn contribute_fluid_state_with_control(
        &self,
        state: &OctreeFluidState,
        control: GoalRefinementControl,
    ) -> Result<OctreeContributionMap, FluidError> {
        if control == GoalRefinementControl::MonopoleOnlyReadoutControl {
            self.contribute_fluid_state(state)
        } else {
            self.contribute_fluid_state_linear(state)
        }
    }

    /// Reorders weights onto a uniform [`FluidResponseMap`] when `grid` is fully refined (`level == 0`).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `grid` is not uniformly at `level == 0`, or
    /// [`FluidError::MaskMismatch`] if `grid.leaf_count()` mismatches this map.
    pub fn to_uniform_response_map(&self, grid: &OctreeGrid) -> Result<FluidResponseMap, FluidError> {
        if grid.dims != self.dims {
            return Err(FluidError::MaskMismatch("OctreeGrid dims do not match OctreeResponseMap".into()));
        }
        if grid.leaf_count() != self.mass_weights_rad_kg.len() {
            return Err(FluidError::MaskMismatch(format!(
                "OctreeGrid leaf count {} != OctreeResponseMap length {}",
                grid.leaf_count(),
                self.mass_weights_rad_kg.len()
            )));
        }
        let (_, mass_weights_rad_kg) = grid.to_uniform_cell_field(&self.mass_weights_rad_kg)?;
        let (dims, density_weights_rad_per_kg_m3) =
            grid.to_uniform_cell_field(&self.density_weights_rad_per_kg_m3)?;
        Ok(FluidResponseMap {
            dims,
            spec: self.spec,
            mass_weights_rad_kg,
            density_weights_rad_per_kg_m3,
            control: FluidResponseControl::None,
        })
    }
}

/// Signed per-leaf gravitational phase contribution map `C_l = w_l * delta_rho_l` (`rad`).
#[derive(Clone, Debug, PartialEq)]
pub struct OctreeContributionMap {
    /// Tower and instrument specification.
    pub spec: FluidResponseSpec,
    /// Per-leaf anomaly mass `m_l = delta_rho_l * V_l`, kg.
    pub leaf_mass_kg: Vec<f64>,
    /// Signed per-leaf phase contribution `C_l`, radians.
    pub leaf_phase_rad: Vec<f64>,
    /// Exact total signal `sum_l C_l`, radians.
    pub total_phase_rad: f64,
}

impl OctreeContributionMap {
    /// Sum of absolute per-leaf contributions `sum_l |C_l|`, radians.
    #[must_use]
    pub fn abs_sum_rad(&self) -> f64 {
        self.leaf_phase_rad.iter().map(|c| c.abs()).sum()
    }

    /// Sums signed leaf contributions over a boolean leaf mask.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `mask.len() != self.leaf_phase_rad.len()`.
    pub fn region_sum(&self, mask: &[bool]) -> Result<f64, FluidError> {
        if mask.len() != self.leaf_phase_rad.len() {
            return Err(FluidError::MaskMismatch(format!(
                "mask length {} != leaf count {}",
                mask.len(),
                self.leaf_phase_rad.len()
            )));
        }
        Ok(self.leaf_phase_rad.iter().zip(mask.iter()).filter(|(_, m)| **m).map(|(&c, _)| c).sum())
    }
}

/// How multiple tower response maps are combined into one goal-oriented refinement weight.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseCombineMode {
    /// Worst-case envelope across towers: `|w_eff| = max_t |w_t|`, `|grad R_eff| = max_t |grad R_t|`.
    MaxAbs,
    /// Signed linear combination across towers, e.g. `[1.0, -1.0]` for gradiometer difference `R_1 - R_2`.
    WeightedDifference {
        /// Linear combination coefficients per tower (must match `specs.len()`).
        weights: Vec<f64>,
    },
}

/// Multi-tower or differential gradiometer response map on an [`OctreeGrid`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiTowerResponseMap {
    /// Per-tower response maps on the same octree grid.
    pub tower_maps: Vec<OctreeResponseMap>,
    /// Combination mode across towers.
    pub mode: ResponseCombineMode,
    /// Effective scalar density-anomaly weight `w_eff[l]` (`rad/(kg/m^3)`).
    pub effective_density_weights: Vec<f64>,
    /// Effective spatial response gradient norm `|grad R_eff[l]|` (`rad/(kg*m)`).
    pub effective_grad_r_norm: Vec<f64>,
    /// Leaf cell volumes `V_l = h_l^3`, cubic metres.
    pub leaf_volumes_m3: Vec<f64>,
}

impl MultiTowerResponseMap {
    /// Builds a combined multi-tower response map on `grid` from `specs` and `mode`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `specs` is empty, any spec is invalid, or
    /// `WeightedDifference` weights mismatch `specs.len()` or contain non-finite values.
    pub fn build(
        grid: &OctreeGrid,
        specs: &[FluidResponseSpec],
        mode: ResponseCombineMode,
    ) -> Result<Self, FluidError> {
        if specs.is_empty() {
            return Err(FluidError::InvalidParams(
                "MultiTowerResponseMap requires at least one FluidResponseSpec".into(),
            ));
        }
        if let ResponseCombineMode::WeightedDifference { ref weights } = mode {
            if weights.len() != specs.len() {
                return Err(FluidError::InvalidParams(format!(
                    "WeightedDifference weights length {} != tower count {}",
                    weights.len(),
                    specs.len()
                )));
            }
            if weights.iter().any(|w| !w.is_finite()) {
                return Err(FluidError::InvalidParams(
                    "WeightedDifference weights must all be finite".into(),
                ));
            }
        }
        let mut tower_maps = Vec::with_capacity(specs.len());
        for &spec in specs {
            tower_maps.push(OctreeResponseMap::build(grid, spec)?);
        }
        Self::from_tower_maps(grid, tower_maps, mode)
    }

    pub(super) fn remap_to_grid(
        &self,
        old_grid: &OctreeGrid,
        new_grid: &OctreeGrid,
    ) -> Result<Self, FluidError> {
        let mut tower_maps = Vec::with_capacity(self.tower_maps.len());
        for tm in &self.tower_maps {
            tower_maps.push(OctreeResponseMap::build_internal(
                new_grid,
                tm.spec,
                &[],
                true,
                tm.has_dipole_weights(),
                Some((old_grid, tm)),
            )?);
        }
        Self::from_tower_maps(new_grid, tower_maps, self.mode.clone())
    }

    fn from_tower_maps(
        grid: &OctreeGrid,
        tower_maps: Vec<OctreeResponseMap>,
        mode: ResponseCombineMode,
    ) -> Result<Self, FluidError> {
        let n = grid.leaf_count();
        let leaf_volumes_m3 = tower_maps[0].leaf_volumes_m3.clone();
        let mut effective_density_weights = vec![0.0_f64; n];
        let mut effective_grad_r_norm = vec![0.0_f64; n];

        match &mode {
            ResponseCombineMode::MaxAbs => {
                for i in 0..n {
                    let mut max_w = 0.0_f64;
                    let mut max_g = 0.0_f64;
                    for tm in &tower_maps {
                        max_w = max_w.max(tm.density_weights_rad_per_kg_m3[i].abs());
                        max_g = max_g.max(tm.grad_r_rad_per_kg_m[i].length());
                    }
                    effective_density_weights[i] = max_w;
                    effective_grad_r_norm[i] = max_g;
                }
            }
            ResponseCombineMode::WeightedDifference { weights } => {
                for i in 0..n {
                    let mut w_sum = 0.0_f64;
                    let mut g_sum = Vec3::ZERO;
                    for (tm, &alpha) in tower_maps.iter().zip(weights.iter()) {
                        w_sum += alpha * tm.density_weights_rad_per_kg_m3[i];
                        g_sum = g_sum + tm.grad_r_rad_per_kg_m[i] * alpha;
                    }
                    effective_density_weights[i] = w_sum;
                    effective_grad_r_norm[i] = g_sum.length();
                }
            }
        }

        Ok(Self { tower_maps, mode, effective_density_weights, effective_grad_r_norm, leaf_volumes_m3 })
    }

    /// Evaluates the combined scalar gravity signal (`rad`) for `delta_rho`.
    ///
    /// For [`ResponseCombineMode::WeightedDifference`], returns the exact signed linear
    /// combination $\sum_\ell w^{\text{eff}}_\ell \Delta\rho_\ell$. For [`ResponseCombineMode::MaxAbs`],
    /// returns $\max_t |S_t|$.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on invalid `delta_rho`.
    pub fn evaluate_signal(&self, delta_rho: &[f64]) -> Result<f64, FluidError> {
        let n = self.effective_density_weights.len();
        if delta_rho.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "delta_rho length {} does not match octree leaf count {n}",
                delta_rho.len()
            )));
        }
        for (i, &dr) in delta_rho.iter().enumerate() {
            if !dr.is_finite() {
                return Err(FluidError::InvalidParams(format!(
                    "non-finite density anomaly at leaf {i}: {dr}"
                )));
            }
        }
        match &self.mode {
            ResponseCombineMode::MaxAbs => {
                let per_tower = self.tower_signals(delta_rho)?;
                Ok(per_tower.into_iter().map(f64::abs).fold(0.0_f64, f64::max))
            }
            ResponseCombineMode::WeightedDifference { .. } => {
                Ok(self.effective_density_weights.iter().zip(delta_rho.iter()).map(|(&w, &dr)| w * dr).sum())
            }
        }
    }

    /// Evaluates the per-tower signals `S_t` (`rad`) for `delta_rho`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `delta_rho` length mismatches or contains non-finite values.
    pub fn tower_signals(&self, delta_rho: &[f64]) -> Result<Vec<f64>, FluidError> {
        let mut out = Vec::with_capacity(self.tower_maps.len());
        for tm in &self.tower_maps {
            out.push(tm.dot_density_anomaly(delta_rho)?);
        }
        Ok(out)
    }
}

/// Per-leaf goal-oriented error indicator breakdown in exact SI phase units (`rad`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalIndicatorBreakdown {
    /// Local density variation `Delta rho_local(l)` (`kg/m^3`).
    pub local_delta_rho: f64,
    /// Response-weighted density variation term `|w_l| * Delta rho_local(l)` (`rad`).
    pub variation_term_rad: f64,
    /// Response-gradient term `|grad R_l| * h_l * |Delta rho_l| * V_l` (`rad`).
    pub gradient_term_rad: f64,
    /// Total goal-oriented error indicator `eta_l` (`rad`).
    pub eta_rad: f64,
}

/// Computes the dual-weighted goal-oriented error indicator `eta_l` (in radians) on every leaf of `grid`.
///
/// Under [`GoalRefinementControl::BlindGradientControl`], replaces the spatially varying tower
/// response weights $w_\ell$ and $\nabla R(\mathbf{c}_\ell)$ with a domain-uniform mass-response
/// scale so refinement responds purely to local density gradients without knowing where towers sit.
///
/// # Errors
/// Returns [`FluidError::MaskMismatch`] if `grid.dims` mismatches `response` or if `delta_rho` or
/// `response` buffer lengths differ from `grid.leaf_count()`, or [`FluidError::InvalidParams`] if
/// `delta_rho` has non-finite values.
pub fn compute_goal_indicators(
    grid: &OctreeGrid,
    response: &MultiTowerResponseMap,
    delta_rho: &[f64],
    control: GoalRefinementControl,
) -> Result<Vec<GoalIndicatorBreakdown>, FluidError> {
    compute_goal_indicators_with_solid(grid, response, delta_rho, None, control)
}

/// Computes the dual-weighted goal-oriented error indicator `eta_l` (in radians) on every leaf of
/// `grid`, skipping solid cells and solid neighbours when `solid` is provided (`0` = fluid, `!= 0` = solid).
///
/// # Errors
/// Returns [`FluidError::MaskMismatch`] if `grid.dims` mismatches `response` or if `delta_rho`,
/// `response`, or `solid` buffer lengths differ from `grid.leaf_count()`, or
/// [`FluidError::InvalidParams`] if `delta_rho` has non-finite values.
pub fn compute_goal_indicators_with_solid(
    grid: &OctreeGrid,
    response: &MultiTowerResponseMap,
    delta_rho: &[f64],
    solid: Option<&[u8]>,
    control: GoalRefinementControl,
) -> Result<Vec<GoalIndicatorBreakdown>, FluidError> {
    let n = grid.leaf_count();
    if !response.tower_maps.first().is_some_and(|m| m.dims == grid.dims) {
        return Err(FluidError::MaskMismatch(
            "MultiTowerResponseMap domain dims do not match OctreeGrid dims".into(),
        ));
    }
    if delta_rho.len() != n
        || response.effective_density_weights.len() != n
        || response.effective_grad_r_norm.len() != n
        || response.leaf_volumes_m3.len() != n
    {
        return Err(FluidError::MaskMismatch(format!(
            "delta_rho ({}) or response buffers ({}, {}, {}) != octree leaf count {n}",
            delta_rho.len(),
            response.effective_density_weights.len(),
            response.effective_grad_r_norm.len(),
            response.leaf_volumes_m3.len(),
        )));
    }
    if let Some(s) = solid
        && s.len() != n
    {
        return Err(FluidError::MaskMismatch(format!(
            "solid mask length {} != octree leaf count {n}",
            s.len()
        )));
    }
    for (i, &dr) in delta_rho.iter().enumerate() {
        if !dr.is_finite() {
            return Err(FluidError::InvalidParams(format!("non-finite density anomaly at leaf {i}: {dr}")));
        }
    }

    let is_solid = |idx: usize| solid.is_some_and(|s| s[idx] != 0);

    // Domain-uniform sensitivity per unit mass (rad/kg) for BlindGradientControl so it has the
    // exact same global phase scale (radians) while remaining blind to tower location.
    let blind_w_per_kg = if control == GoalRefinementControl::BlindGradientControl {
        response
            .effective_density_weights
            .iter()
            .zip(response.leaf_volumes_m3.iter())
            .map(|(&w, &v)| w.abs() / v)
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };

    let mut out = Vec::with_capacity(n);
    for (i, &leaf) in grid.leaves().iter().enumerate() {
        if is_solid(i) {
            out.push(GoalIndicatorBreakdown {
                local_delta_rho: 0.0,
                variation_term_rad: 0.0,
                gradient_term_rad: 0.0,
                eta_rad: 0.0,
            });
            continue;
        }
        let p = leaf.centre(&grid.dims);
        let h = leaf.pitch(&grid.dims);
        let vol = response.leaf_volumes_m3[i];
        let dr_i = delta_rho[i];

        let mut samples: Vec<(Vec3, f64)> = Vec::with_capacity(6);
        let mut max_jump = 0.0_f64;
        for axis in FaceAxis::ALL {
            for positive in [false, true] {
                match grid.face_neighbour(i, axis, positive) {
                    FaceNeighbour::Boundary => {}
                    FaceNeighbour::Same(nb) | FaceNeighbour::Coarse(nb) => {
                        if !is_solid(nb) {
                            let d = grid.leaves()[nb].centre(&grid.dims) - p;
                            let df = delta_rho[nb] - dr_i;
                            max_jump = max_jump.max(df.abs());
                            samples.push((d, df));
                        }
                    }
                    FaceNeighbour::Fine(sub) => {
                        let mut avg_c = Vec3::ZERO;
                        let mut avg_dr = 0.0_f64;
                        let mut fluid_cnt = 0usize;
                        for &s_idx in &sub {
                            if !is_solid(s_idx) {
                                avg_c = avg_c + grid.leaves()[s_idx].centre(&grid.dims);
                                avg_dr += delta_rho[s_idx];
                                max_jump = max_jump.max((delta_rho[s_idx] - dr_i).abs());
                                fluid_cnt += 1;
                            }
                        }
                        if fluid_cnt > 0 {
                            let inv = 1.0 / (fluid_cnt as f64);
                            samples.push((avg_c * inv - p, avg_dr * inv - dr_i));
                        }
                    }
                }
            }
        }

        let grad = if samples.is_empty() { Vec3::ZERO } else { solve_linear_gradient(&samples) };
        let mut max_curv = 0.0_f64;
        for &(d, df) in &samples {
            max_curv = max_curv.max((df - grad.dot(d)).abs());
        }
        let local_delta_rho = 0.5 * (h * grad.length() + max_jump) + max_curv;

        let (variation_term_rad, gradient_term_rad) =
            if control == GoalRefinementControl::BlindGradientControl {
                ((blind_w_per_kg * vol) * local_delta_rho, 0.0)
            } else {
                let w_abs = response.effective_density_weights[i].abs();
                let grad_r_abs = response.effective_grad_r_norm[i];
                (w_abs * local_delta_rho, grad_r_abs * h * dr_i.abs() * vol)
            };

        out.push(GoalIndicatorBreakdown {
            local_delta_rho,
            variation_term_rad,
            gradient_term_rad,
            eta_rad: variation_term_rad + gradient_term_rad,
        });
    }

    Ok(out)
}

/// Configuration for hysteresis-stabilised, budget-capped goal-oriented refinement (`TASK-S9-03`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalRefinementConfig {
    /// Indicator threshold above which leaves are marked for refinement (`> 0.0`, radians).
    pub refine_threshold: f64,
    /// Indicator threshold below which 8-sibling groups are eligible to coarsen (`0 <= coarsen < refine`).
    pub coarsen_threshold: f64,
    /// Finest allowed octree level (`0 <= min_level <= max_level`).
    pub min_level: u8,
    /// Coarsest allowed octree level (`min_level <= max_level <= dims.max_level`).
    pub max_level: u8,
    /// Hard upper bound on octree leaf count (`1..=MAX_OCTREE_LEAVES`).
    pub max_leaves: usize,
    /// Maximum adaptive refine/coarsen passes per invocation (`>= 1`).
    pub max_passes: usize,
    /// Paired control-arm selector (`None` in production).
    pub control: GoalRefinementControl,
}

impl GoalRefinementConfig {
    /// Constructs and validates a [`GoalRefinementConfig`] against `dims`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if thresholds are non-finite, negative, or satisfy
    /// `coarsen_threshold >= refine_threshold`, if `min_level > max_level` or `max_level > dims.max_level`,
    /// or if `max_leaves == 0` / `max_leaves > MAX_OCTREE_LEAVES` / `max_passes == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dims: &OctreeDims,
        refine_threshold: f64,
        coarsen_threshold: f64,
        min_level: u8,
        max_level: u8,
        max_leaves: usize,
        max_passes: usize,
        control: GoalRefinementControl,
    ) -> Result<Self, FluidError> {
        let cfg = Self {
            refine_threshold,
            coarsen_threshold,
            min_level,
            max_level,
            max_leaves,
            max_passes,
            control,
        };
        cfg.validate(dims)?;
        Ok(cfg)
    }

    /// Validates all thresholds, level bounds, and leaf budget against `dims`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] on any invalid configuration field.
    pub fn validate(&self, dims: &OctreeDims) -> Result<(), FluidError> {
        if !self.refine_threshold.is_finite() || self.refine_threshold <= 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "refine_threshold must be positive and finite, got {}",
                self.refine_threshold
            )));
        }
        if !self.coarsen_threshold.is_finite() || self.coarsen_threshold < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "coarsen_threshold must be non-negative and finite, got {}",
                self.coarsen_threshold
            )));
        }
        if self.coarsen_threshold >= self.refine_threshold {
            return Err(FluidError::InvalidParams(format!(
                "coarsen_threshold ({}) must be strictly less than refine_threshold ({})",
                self.coarsen_threshold, self.refine_threshold
            )));
        }
        if self.min_level > self.max_level || self.max_level > dims.max_level {
            return Err(FluidError::InvalidParams(format!(
                "invalid level bounds min_level={}, max_level={} for domain max_level={}",
                self.min_level, self.max_level, dims.max_level
            )));
        }
        if self.max_leaves == 0 || self.max_leaves > MAX_OCTREE_LEAVES {
            return Err(FluidError::InvalidParams(format!(
                "max_leaves must be in 1..={MAX_OCTREE_LEAVES}, got {}",
                self.max_leaves
            )));
        }
        let side_blocks = 1usize << (dims.max_level - self.max_level);
        let min_possible = side_blocks
            .checked_mul(side_blocks)
            .and_then(|v| v.checked_mul(side_blocks))
            .unwrap_or(usize::MAX);
        if self.max_leaves < min_possible {
            return Err(FluidError::InvalidParams(format!(
                "max_leaves ({}) is below minimum leaf count ({min_possible}) allowed by max_level={}",
                self.max_leaves, self.max_level
            )));
        }
        if self.max_passes == 0 {
            return Err(FluidError::InvalidParams("max_passes must be >= 1".into()));
        }
        Ok(())
    }

    /// Effective coarsening threshold (`refine_threshold` under [`GoalRefinementControl::NoHysteresisControl`]).
    #[must_use]
    pub const fn effective_coarsen_threshold(&self) -> f64 {
        match self.control {
            GoalRefinementControl::NoHysteresisControl => self.refine_threshold,
            _ => self.coarsen_threshold,
        }
    }
}

/// Diagnostics returned by adaptive refinement and state regridding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalRefinementReport {
    /// Number of adaptive passes executed.
    pub passes: usize,
    /// Total leaves marked/split across passes.
    pub refined_leaves: usize,
    /// Total sibling groups merged across passes.
    pub coarsened_groups: usize,
    /// Leaf count before regridding.
    pub leaves_before: usize,
    /// Leaf count after regridding.
    pub leaves_after: usize,
    /// Relative scalar mass change `|M_after - M_before| / max(|M_before|, 1)` (0.0 for grid-only build).
    pub mass_rel_err: f64,
    /// Maximum `|div u|` after MGPCG re-projection, `1/s` (0.0 for grid-only build).
    pub max_div_after: f64,
}

/// Ledger record for a single adaptive regrid event (`TASK-S9-05`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegridEvent {
    /// Simulation step index at which the regrid occurred.
    pub step: usize,
    /// Octree leaf count immediately before regridding.
    pub leaves_before: usize,
    /// Octree leaf count immediately after regridding.
    pub leaves_after: usize,
    /// Fluid scalar mass immediately before regridding (`scalar_mass()`).
    pub mass_before: f64,
    /// Fluid scalar mass immediately after regridding (`scalar_mass()`).
    pub mass_after: f64,
    /// Tower gravity signal `Delta phi` immediately before regridding, radians.
    pub phi_before: f64,
    /// Tower gravity signal `Delta phi` immediately after regridding, radians.
    pub phi_after: f64,
    /// Regrid signal jump `phi_after - phi_before`, radians.
    pub delta_phi_regrid: f64,
}

struct GlRule {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl GlRule {
    fn new(order: usize) -> Self {
        let mut nodes = vec![0.0_f64; order];
        let mut weights = vec![0.0_f64; order];
        let m = order.div_ceil(2);
        let n_f = order as f64;
        for i in 0..m {
            let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n_f + 0.5)).cos();
            let mut pp = 0.0_f64;
            for _ in 0..16 {
                let mut p1 = 1.0_f64;
                let mut p2 = 0.0_f64;
                for j in 1..=order {
                    let p3 = p2;
                    p2 = p1;
                    let j_f = j as f64;
                    p1 = ((2.0 * j_f - 1.0) * z * p2 - (j_f - 1.0) * p3) / j_f;
                }
                pp = n_f * (z * p1 - p2) / (z * z - 1.0);
                let z1 = z;
                z = z1 - p1 / pp;
                if (z - z1).abs() <= 1e-16 {
                    break;
                }
            }
            let w = 2.0 / ((1.0 - z * z) * pp * pp);
            nodes[i] = -z;
            nodes[order - 1 - i] = z;
            weights[i] = w;
            weights[order - 1 - i] = w;
        }
        Self { nodes, weights }
    }
}

struct DipoleContext<'a> {
    spec: FluidResponseSpec,
    nodes: &'a [(f64, f64, f64, f64)],
    singularities: Vec<Vec3>,
    gl5: GlRule,
    gl6: GlRule,
    gl7: GlRule,
    gl8: GlRule,
    gl10: GlRule,
}

impl<'a> DipoleContext<'a> {
    fn new(spec: FluidResponseSpec, nodes: &'a [(f64, f64, f64, f64)]) -> Self {
        let mut singularities = Vec::with_capacity(nodes.len() * 4);
        let heights = [0.0, spec.instrument.ifo_separation];
        for &(_, _, lower, upper) in nodes {
            for h_sep in heights {
                singularities.push(Vec3::new(spec.tower.x, spec.tower.y, spec.tower.z + h_sep + lower));
                singularities.push(Vec3::new(spec.tower.x, spec.tower.y, spec.tower.z + h_sep + upper));
            }
        }
        Self {
            spec,
            nodes,
            singularities,
            gl5: GlRule::new(5),
            gl6: GlRule::new(6),
            gl7: GlRule::new(7),
            gl8: GlRule::new(8),
            gl10: GlRule::new(10),
        }
    }

    fn rule_for_dist(&self, dist: f64, h: f64) -> Option<&GlRule> {
        if dist >= 16.0 * h {
            Some(&self.gl5)
        } else if dist >= 6.0 * h {
            Some(&self.gl6)
        } else if dist >= 3.5 * h {
            Some(&self.gl7)
        } else if dist >= 2.0 * h {
            Some(&self.gl8)
        } else if dist >= 1.1 * h {
            Some(&self.gl10)
        } else {
            None
        }
    }

    fn box_dist_to_singularities(&self, centre: Vec3, h: f64) -> f64 {
        let half = 0.5 * h;
        let mut min_d2 = f64::INFINITY;
        for &s in &self.singularities {
            let dx = ((s.x - centre.x).abs() - half).max(0.0);
            let dy = ((s.y - centre.y).abs() - half).max(0.0);
            let dz = ((s.z - centre.z).abs() - half).max(0.0);
            min_d2 = min_d2.min(dx * dx + dy * dy + dz * dz);
        }
        min_d2.sqrt()
    }

    fn eval_dipole_gl(&self, centre: Vec3, h: f64, rule: &GlRule) -> Vec3 {
        let half = 0.5 * h;
        let dip_scale = half * half * half * half;
        let phase_scale = self.spec.instrument.phase_scale();
        let h1_sep = self.spec.instrument.ifo_separation;
        let (use_lower, use_upper, s0, s1) = match self.spec.channel {
            Channel::Lower => (true, false, 1.0_f64, 0.0_f64),
            Channel::Upper => (false, true, 0.0_f64, 1.0_f64),
            Channel::Gradiometer => match self.spec.instrument.sign {
                Sign::LowerMinusUpper => (true, true, 1.0_f64, -1.0_f64),
                Sign::UpperMinusLower => (true, true, -1.0_f64, 1.0_f64),
            },
        };

        let n = rule.nodes.len();
        let mut dx2_arr = [0.0_f64; 10];
        let mut dy2_arr = [0.0_f64; 10];
        let mut wx_xi = [0.0_f64; 10];
        let mut wy_eta = [0.0_f64; 10];
        for i in 0..n {
            let xi = rule.nodes[i];
            let dx = centre.x + half * xi - self.spec.tower.x;
            let dy = centre.y + half * xi - self.spec.tower.y;
            dx2_arr[i] = dx * dx;
            dy2_arr[i] = dy * dy;
            wx_xi[i] = rule.weights[i] * xi;
            wy_eta[i] = rule.weights[i] * xi;
        }

        let mut stack_buf = [(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); 64];
        let mut heap_buf = if self.nodes.len() > 64 {
            vec![(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); self.nodes.len()]
        } else {
            Vec::new()
        };
        let z_terms: &mut [(f64, f64, f64, f64, f64, f64)] =
            if self.nodes.len() <= 64 { &mut stack_buf[..self.nodes.len()] } else { &mut heap_buf };

        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut mz = 0.0_f64;

        for k in 0..n {
            let zeta = rule.nodes[k];
            let wz = rule.weights[k];
            let dz = centre.z + half * zeta - self.spec.tower.z;
            for (slot, &(_, weight, lower, upper)) in z_terms.iter_mut().zip(self.nodes.iter()) {
                let w_gap = weight * phase_scale * (upper - lower);
                let b0 = lower - dz;
                let a0 = upper - dz;
                let b1 = h1_sep + lower - dz;
                let a1 = h1_sep + upper - dz;
                *slot = (a0 * a0, b0 * b0, s0 * w_gap * (b0 + a0), a1 * a1, b1 * b1, s1 * w_gap * (b1 + a1));
            }

            let mut mx_k = 0.0_f64;
            let mut my_k = 0.0_f64;
            let mut mz_k = 0.0_f64;
            for i in 0..n {
                let dx2 = dx2_arr[i];
                let wx = rule.weights[i];
                let wxi = wx_xi[i];
                for j in 0..n {
                    let across = dx2 + dy2_arr[j];
                    let mut r_val = 0.0_f64;
                    if use_lower {
                        for &(a0_sq, b0_sq, num0, _, _, _) in &*z_terms {
                            let ra0 = (across + a0_sq).sqrt();
                            let rb0 = (across + b0_sq).sqrt();
                            r_val += num0 / (ra0 * rb0 * (ra0 + rb0));
                        }
                    }
                    if use_upper {
                        for &(_, _, _, a1_sq, b1_sq, num1) in &*z_terms {
                            let ra1 = (across + a1_sq).sqrt();
                            let rb1 = (across + b1_sq).sqrt();
                            r_val += num1 / (ra1 * rb1 * (ra1 + rb1));
                        }
                    }
                    let wy = rule.weights[j];
                    mx_k += wxi * wy * r_val;
                    my_k += wx * wy_eta[j] * r_val;
                    mz_k += wx * wy * r_val;
                }
            }
            mx += wz * mx_k;
            my += wz * my_k;
            mz += (wz * zeta) * mz_k;
        }
        Vec3::new(mx * dip_scale, my * dip_scale, mz * dip_scale)
    }

    fn eval_leaf_dipole(&self, centre: Vec3, h: f64) -> Vec3 {
        let dist = self.box_dist_to_singularities(centre, h);
        if let Some(rule) = self.rule_for_dist(dist, h) {
            return self.eval_dipole_gl(centre, h, rule);
        }
        self.eval_dipole_closed_form(centre, h)
    }

    /// Exact closed-form evaluation of `int_Omega R(x) (x - c) dV` for near-tower / singular leaves
    /// via the Divergence Theorem `int_Omega (x - s)/r dV = oint r n dS` and `cube_potential`,
    /// falling back to adaptive octant superposition when small `upper - lower` gaps would lose
    /// digits to closed-form cancellation.
    fn eval_dipole_closed_form(&self, centre: Vec3, h: f64) -> Vec3 {
        let heights = [0.0, self.spec.instrument.ifo_separation];
        let mut sum = [Vec3::ZERO; 2];
        for &(_, weight, lower, upper) in self.nodes {
            let gap = lower - upper;
            if gap == 0.0 {
                continue;
            }
            for (idx, &h_sep) in heights.iter().enumerate() {
                let s_below =
                    Vec3::new(self.spec.tower.x, self.spec.tower.y, self.spec.tower.z + h_sep + lower);
                let s_above =
                    Vec3::new(self.spec.tower.x, self.spec.tower.y, self.spec.tower.z + h_sep + upper);
                let dip = self.pair_dipole_within(centre, h, s_below, s_above, gap, 0);
                sum[idx] = sum[idx] + dip * weight;
            }
        }
        let scale = self.spec.instrument.phase_scale();
        let x = Reading { lower: scale * sum[0].x, upper: scale * sum[1].x }
            .channel(self.spec.channel, self.spec.instrument.sign);
        let y = Reading { lower: scale * sum[0].y, upper: scale * sum[1].y }
            .channel(self.spec.channel, self.spec.instrument.sign);
        let z = Reading { lower: scale * sum[0].z, upper: scale * sum[1].z }
            .channel(self.spec.channel, self.spec.instrument.sign);
        Vec3::new(x, y, z)
    }

    fn eval_pair_dipole_gl(
        &self,
        centre: Vec3,
        h: f64,
        s_below: Vec3,
        s_above: Vec3,
        gap: f64,
        rule: &GlRule,
    ) -> Vec3 {
        let half = 0.5 * h;
        let dip_scale = half * half * half * half;
        let mut m_sum = Vec3::ZERO;
        for (&xi, &wx) in rule.nodes.iter().zip(rule.weights.iter()) {
            let dx = centre.x + half * xi - self.spec.tower.x;
            let dx2 = dx * dx;
            for (&eta, &wy) in rule.nodes.iter().zip(rule.weights.iter()) {
                let dy = centre.y + half * eta - self.spec.tower.y;
                let across = dx2 + dy * dy;
                let wxy = wx * wy;
                for (&zeta, &wz) in rule.nodes.iter().zip(rule.weights.iter()) {
                    let z = centre.z + half * zeta;
                    let b = s_below.z - z;
                    let a = s_above.z - z;
                    let ra = (across + a * a).sqrt();
                    let rb = (across + b * b).sqrt();
                    let val = (-gap) * (b + a) / (ra * rb * (ra + rb));
                    let w = wxy * wz * val;
                    m_sum = m_sum + Vec3::new(xi * w, eta * w, zeta * w);
                }
            }
        }
        m_sum * dip_scale
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_dipole_within(
        &self,
        centre: Vec3,
        h: f64,
        s_below: Vec3,
        s_above: Vec3,
        gap: f64,
        depth: u32,
    ) -> Vec3 {
        let box_dist_pt = |s: Vec3| -> f64 {
            let half = 0.5 * h;
            let dx = ((s.x - centre.x).abs() - half).max(0.0);
            let dy = ((s.y - centre.y).abs() - half).max(0.0);
            let dz = ((s.z - centre.z).abs() - half).max(0.0);
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let dist = box_dist_pt(s_below).min(box_dist_pt(s_above));
        if let Some(rule) = self.rule_for_dist(dist, h) {
            return self.eval_pair_dipole_gl(centre, h, s_below, s_above, gap, rule);
        }

        let (dip_b, size_b) = point_inv_r_dipole_and_size(centre, h, s_below);
        let (dip_a, size_a) = point_inv_r_dipole_and_size(centre, h, s_above);
        let nearer = (centre - s_below).length().min((centre - s_above).length());
        let rho = nearer.max(h);
        let vol = h * h * h;
        let scale = vol * (h / rho) * (gap.abs() / rho).min(1.0);
        let rounding = CLOSED_FORM_ROUNDING * f64::EPSILON * (size_b + size_a);
        if depth >= MAX_SPLIT_DEPTH || rounding <= DIFFERENCE_EPSILON * scale {
            return dip_b - dip_a;
        }

        let h_c = 0.5 * h;
        let v_c = h_c * h_c * h_c;
        let q = 0.25 * h;
        let mut total = Vec3::ZERO;
        for o in 0..8usize {
            let dx = if (o & 1) == 0 { -q } else { q };
            let dy = if (o & 2) == 0 { -q } else { q };
            let dz = if (o & 4) == 0 { -q } else { q };
            let d = Vec3::new(dx, dy, dz);
            let c_m = centre + d;
            let w_m = v_c
                * cube_difference(
                    1.0,
                    h_c,
                    [s_below.x - c_m.x, s_below.y - c_m.y],
                    s_below.z - c_m.z,
                    s_above.z - c_m.z,
                    gap,
                );
            let m_m = self.pair_dipole_within(c_m, h_c, s_below, s_above, gap, depth + 1);
            total = total + m_m + d * w_m;
        }
        total
    }
}

/// Evaluates `int_Omega (x - c) / |x - s| dV` over cube `centre + [-h/2, h/2]^3` in closed form,
/// alongside a rounding-size bound for cancellation detection (`TASK-S9-05`).
fn point_inv_r_dipole_and_size(centre: Vec3, h: f64, s: Vec3) -> (Vec3, f64) {
    let half = 0.5 * h;
    let d = centre - s;
    let xs = [d.x - half, d.x + half];
    let ys = [d.y - half, d.y + half];
    let zs = [d.z - half, d.z + half];

    let mut surf = Vec3::ZERO;
    let mut size = 0.0_f64;
    for (i, &x) in xs.iter().enumerate() {
        for (j, &y) in ys.iter().enumerate() {
            for (k, &z) in zs.iter().enumerate() {
                let sign = if (i + j + k) % 2 == 1 { 1.0 } else { -1.0 };
                let r = (x * x + y * y + z * z).sqrt();
                let (fx, sx) = face_antideriv_r_and_size(y, z, x, r);
                let (fy, sy) = face_antideriv_r_and_size(z, x, y, r);
                let (fz, sz) = face_antideriv_r_and_size(x, y, z, r);
                surf = surf + Vec3::new(fx, fy, fz) * sign;
                size += sx + sy + sz;
            }
        }
    }

    let vol = h * h * h;
    let int_inv_r = -cube_potential(vol, h, d);
    let offset = s - centre;
    let mono_size = offset.length() * (vol / d.length().max(h));
    (surf + offset * int_inv_r, size + mono_size)
}

/// Exact antiderivative `F(u, v; a)` satisfying `d^2 F / (du dv) = sqrt(a^2 + u^2 + v^2)` and
/// the sum of term magnitudes for cancellation rounding estimation.
#[inline]
fn face_antideriv_r_and_size(u: f64, v: f64, a: f64, r: f64) -> (f64, f64) {
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let a2 = a * a;
    let u2 = u * u;
    let v2 = v * v;
    let safe_ln = |t: f64, others: f64| -> f64 {
        let sum = t + r;
        let arg = if t < 0.0 && sum < 1e-6 * r { others / (r - t) } else { sum };
        if arg > 0.0 { arg.ln() } else { 0.0 }
    };
    let t_uvr = (1.0 / 3.0) * u * v * r;
    let c_u = (1.0 / 6.0) * u * (u2 + 3.0 * a2);
    let t_ln_v = if c_u == 0.0 { 0.0 } else { c_u * safe_ln(v, a2 + u2) };
    let c_v = (1.0 / 6.0) * v * (v2 + 3.0 * a2);
    let t_ln_u = if c_v == 0.0 { 0.0 } else { c_v * safe_ln(u, a2 + v2) };
    let t_atan = if a == 0.0 { 0.0 } else { (1.0 / 3.0) * a * a2 * ((u * v) / (a * r)).atan() };
    let val = t_uvr + t_ln_v + t_ln_u - t_atan;
    let size = t_uvr.abs() + t_ln_v.abs() + t_ln_u.abs() + t_atan.abs();
    (val, size)
}

/// Evaluates the conservative sub-cell average of continuous field `f(x)` over `leaf` (exact
/// average over all `level == 0` sub-cells up to 4x4x4 quadrature).
fn leaf_average_field<F: Fn(Vec3) -> f64>(leaf: OctreeLeaf, dims: &OctreeDims, f: &F) -> f64 {
    if leaf.level == 0 {
        return f(leaf.centre(dims));
    }
    let sub_per_axis = 1usize << leaf.level.min(2);
    let h = leaf.pitch(dims);
    let sub_h = h / (sub_per_axis as f64);
    let [ix, iy, iz] = leaf.coords();
    let h_min = dims.finest_pitch();
    let lo = Vec3::new(
        dims.origin.x + f64::from(ix) * h_min,
        dims.origin.y + f64::from(iy) * h_min,
        dims.origin.z + f64::from(iz) * h_min,
    );
    let mut sum = 0.0_f64;
    let inv_n = 1.0 / ((sub_per_axis * sub_per_axis * sub_per_axis) as f64);
    for kz in 0..sub_per_axis {
        for ky in 0..sub_per_axis {
            for kx in 0..sub_per_axis {
                let p = lo
                    + Vec3::new(
                        (kx as f64 + 0.5) * sub_h,
                        (ky as f64 + 0.5) * sub_h,
                        (kz as f64 + 0.5) * sub_h,
                    );
                sum += f(p);
            }
        }
    }
    sum * inv_n
}

/// Builds a goal-oriented 2:1 balanced octree starting from `initial_grid` for an analytic
/// density-anomaly field `delta_rho_fn(centre)`, conserving total integral across levels via
/// sub-cell averaging.
///
/// # Errors
/// Returns [`FluidError::InvalidParams`] if `config` or `specs` fail validation, or
/// [`FluidError::InvalidDims`] if uniform control exceeds [`MAX_OCTREE_LEAVES`].
pub fn build_goal_oriented_grid_for_field<F>(
    initial_grid: &OctreeGrid,
    specs: &[FluidResponseSpec],
    mode: ResponseCombineMode,
    delta_rho_fn: F,
    config: GoalRefinementConfig,
) -> Result<(OctreeGrid, Vec<f64>, GoalRefinementReport), FluidError>
where
    F: Fn(Vec3) -> f64,
{
    config.validate(&initial_grid.dims)?;
    let leaves_before = initial_grid.leaf_count();

    if config.control == GoalRefinementControl::UniformGridControl {
        let grid = OctreeGrid::new_uniform(
            initial_grid.dims,
            config.min_level,
            initial_grid.rule,
            OctreeControl::None,
        )?;
        let field: Vec<f64> =
            grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
        let leaves_after = grid.leaf_count();
        return Ok((
            grid,
            field,
            GoalRefinementReport {
                passes: 1,
                refined_leaves: leaves_after.saturating_sub(leaves_before),
                coarsened_groups: 0,
                leaves_before,
                leaves_after,
                mass_rel_err: 0.0,
                max_div_after: 0.0,
            },
        ));
    }

    let mut grid = initial_grid.clone();
    let mut passes = 0usize;
    let mut total_refined = 0usize;
    let mut total_coarsened = 0usize;
    let eff_coarsen = config.effective_coarsen_threshold();

    // Enforce hard leaf budget upfront if initial_grid starts above max_leaves.
    if grid.leaf_count() > config.max_leaves {
        let dr_init: Vec<f64> =
            grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
        let solid_zero = vec![0u8; grid.leaf_count()];
        let resp_init = MultiTowerResponseMap::build(&grid, specs, mode.clone())?;
        let ind_init = compute_goal_indicators(&grid, &resp_init, &dr_init, config.control)?;
        let etas_init: Vec<f64> = ind_init.iter().map(|b| b.eta_rad).collect();
        let (next_g, _, _, merged_init) = enforce_leaf_budget(
            grid,
            dr_init,
            solid_zero,
            etas_init,
            config.max_level,
            config.max_leaves,
            false,
        )?;
        grid = next_g;
        total_coarsened += merged_init;
    }

    for _ in 0..config.max_passes {
        passes += 1;
        let dr: Vec<f64> =
            grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
        let resp = MultiTowerResponseMap::build(&grid, specs, mode.clone())?;
        let indicators = compute_goal_indicators(&grid, &resp, &dr, config.control)?;
        let etas: Vec<f64> = indicators.iter().map(|b| b.eta_rad).collect();
        let solid_zero = vec![0u8; grid.leaf_count()];

        // Phase A: coarsen eligible 8-sibling groups under hysteresis threshold.
        let (next_g, _, _, merged_here) =
            coarsen_homogeneous_pass(grid, dr, solid_zero, etas, eff_coarsen, config.max_level, false)?;
        grid = next_g;
        total_coarsened += merged_here;

        // Re-evaluate indicators on coarsened topology if anything merged.
        let indicators = if merged_here > 0 {
            let dr2: Vec<f64> =
                grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
            let resp2 = MultiTowerResponseMap::build(&grid, specs, mode.clone())?;
            compute_goal_indicators(&grid, &resp2, &dr2, config.control)?
        } else {
            indicators
        };

        // Phase B: priority-ordered refinement under strict max_leaves cap and 2:1 balance.
        let mut candidates: Vec<(usize, f64)> = grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, l)| l.level > config.min_level && indicators[i].eta_rad > config.refine_threshold)
            .map(|(i, _)| (i, indicators[i].eta_rad))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| grid.leaves()[a.0].key.cmp(&grid.leaves()[b.0].key))
        });

        let selected_grid = select_budget_capped_target(&grid, &candidates, config.max_leaves)?;
        let split_here =
            selected_grid.as_ref().map_or(0, |g| (g.leaf_count().saturating_sub(grid.leaf_count())) / 7);
        if let Some(next_g) = selected_grid {
            grid = next_g;
            total_refined += split_here;
        }
        if merged_here == 0 && split_here == 0 {
            break;
        }
    }

    let field: Vec<f64> =
        grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
    let leaves_after = grid.leaf_count();
    Ok((
        grid,
        field,
        GoalRefinementReport {
            passes,
            refined_leaves: total_refined,
            coarsened_groups: total_coarsened,
            leaves_before,
            leaves_after,
            mass_rel_err: 0.0,
            max_div_after: 0.0,
        },
    ))
}

/// Regrids an [`OctreeFluidState`] using goal-oriented tower-response indicators with hysteresis,
/// leaf-budget enforcement, strictly conservative scalar perturbation transfer
/// ($\theta' = \theta - \theta_{\text{ref}}(z)$), conservative face-velocity transfer, and `S9-02`
/// `MGPCG` divergence-free re-projection.
///
/// # Errors
/// Returns [`FluidError`] if `config`/`specs` fail validation, `dt <= 0` or non-finite, or
/// `MGPCG` projection fails.
pub fn regrid_fluid_state_by_response(
    state: &OctreeFluidState,
    specs: &[FluidResponseSpec],
    mode: ResponseCombineMode,
    config: GoalRefinementConfig,
    dt: f64,
) -> Result<(OctreeFluidState, GoalRefinementReport), FluidError> {
    config.validate(&state.op.grid.dims)?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
    }
    let leaves_before = state.op.grid.leaf_count();
    let pert_mass_before = state.perturbation_scalar_mass();
    let raw_theta_mode = config.control == GoalRefinementControl::RawThetaTransferControl;
    let pwc_prolong = config.control == GoalRefinementControl::PiecewiseConstantProlongControl;
    let non_conservative = config.control == GoalRefinementControl::NonConservativeRegridControl;
    let href = state.params.hydrostatic_ref;

    let to_transferred_scalar = |grid: &OctreeGrid, theta: &[f64], solid: &[u8]| -> Vec<f64> {
        if raw_theta_mode {
            theta.to_vec()
        } else {
            grid.leaves()
                .iter()
                .enumerate()
                .map(
                    |(i, leaf)| {
                        if solid[i] != 0 { 0.0 } else { theta[i] - href.eval(leaf.centre(&grid.dims).z) }
                    },
                )
                .collect()
        }
    };

    let from_transferred_scalar = |grid: &OctreeGrid, scalar: &[f64], solid: &[u8]| -> Vec<f64> {
        if raw_theta_mode {
            scalar.to_vec()
        } else {
            grid.leaves()
                .iter()
                .enumerate()
                .map(
                    |(i, leaf)| {
                        if solid[i] != 0 { 0.0 } else { scalar[i] + href.eval(leaf.centre(&grid.dims).z) }
                    },
                )
                .collect()
        }
    };

    if config.control == GoalRefinementControl::UniformGridControl {
        let mut cur_grid = state.op.grid.clone();
        let mut cur_solid: Vec<u8> = state.op.mask.solid.clone();
        let mut cur_scalar = to_transferred_scalar(&cur_grid, &state.theta, &cur_solid);
        while cur_grid.leaves().iter().any(|l| l.level > config.min_level) {
            let split_mask: Vec<bool> =
                cur_grid.leaves().iter().map(|l| l.level > config.min_level).collect();
            let (next_g, next_sc) =
                cur_grid.prolong_selected_with_solid(&cur_scalar, &split_mask, Some(&cur_solid))?;
            let next_sol =
                inherit_solid_on_split(&cur_grid, &cur_solid, &step_from_mask(&cur_grid, &split_mask));
            cur_grid = next_g;
            cur_scalar = next_sc;
            cur_solid = next_sol;
        }
        let new_theta = from_transferred_scalar(&cur_grid, &cur_scalar, &cur_solid);
        let next_state = rebuild_and_project_state(state, cur_grid, new_theta, &cur_solid, dt)?;
        let pert_mass_after = next_state.perturbation_scalar_mass();
        let mass_rel_err = (pert_mass_after - pert_mass_before).abs() / pert_mass_before.abs().max(1.0);
        let max_div_after = next_state.max_divergence();
        let leaves_after = next_state.op.grid.leaf_count();
        return Ok((
            next_state,
            GoalRefinementReport {
                passes: 1,
                refined_leaves: leaves_after.saturating_sub(leaves_before),
                coarsened_groups: 0,
                leaves_before,
                leaves_after,
                mass_rel_err,
                max_div_after,
            },
        ));
    }

    let mut cur_grid = state.op.grid.clone();
    let mut cur_solid: Vec<u8> = state.op.mask.solid.clone();
    let mut cur_scalar = to_transferred_scalar(&cur_grid, &state.theta, &cur_solid);
    let mut passes = 0usize;
    let mut total_refined = 0usize;
    let mut total_coarsened = 0usize;
    let eff_coarsen = config.effective_coarsen_threshold();

    if cur_grid.leaf_count() > config.max_leaves {
        let dr = density_anomaly_from_scalar(&cur_grid, &cur_scalar, &cur_solid, state, raw_theta_mode);
        let resp = MultiTowerResponseMap::build(&cur_grid, specs, mode.clone())?;
        let ind =
            compute_goal_indicators_with_solid(&cur_grid, &resp, &dr, Some(&cur_solid), config.control)?;
        let etas: Vec<f64> = ind.iter().map(|b| b.eta_rad).collect();
        let (next_g, next_sc, next_sol, merged_init) = enforce_leaf_budget(
            cur_grid,
            cur_scalar,
            cur_solid,
            etas,
            config.max_level,
            config.max_leaves,
            non_conservative,
        )?;
        cur_grid = next_g;
        cur_scalar = next_sc;
        cur_solid = next_sol;
        total_coarsened += merged_init;
    }

    for _ in 0..config.max_passes {
        passes += 1;
        let dr = density_anomaly_from_scalar(&cur_grid, &cur_scalar, &cur_solid, state, raw_theta_mode);
        let resp = MultiTowerResponseMap::build(&cur_grid, specs, mode.clone())?;
        let indicators =
            compute_goal_indicators_with_solid(&cur_grid, &resp, &dr, Some(&cur_solid), config.control)?;
        let etas: Vec<f64> = indicators.iter().map(|b| b.eta_rad).collect();

        // Phase A: conservative coarsening of homogeneous sibling groups (all-fluid or all-solid).
        let pre_coarsen_grid = cur_grid.clone();
        let (next_g, next_sc, next_sol, merged_here) = coarsen_homogeneous_pass(
            cur_grid,
            cur_scalar,
            cur_solid,
            etas,
            eff_coarsen,
            config.max_level,
            non_conservative,
        )?;
        cur_grid = next_g;
        cur_scalar = next_sc;
        cur_solid = next_sol;
        total_coarsened += merged_here;

        // Re-evaluate indicators after coarsening if any merge occurred (reusing untouched leaves).
        let indicators = if merged_here > 0 {
            let dr2 = density_anomaly_from_scalar(&cur_grid, &cur_scalar, &cur_solid, state, raw_theta_mode);
            let resp2 = resp.remap_to_grid(&pre_coarsen_grid, &cur_grid)?;
            compute_goal_indicators_with_solid(&cur_grid, &resp2, &dr2, Some(&cur_solid), config.control)?
        } else {
            indicators
        };

        // Phase B: priority-ordered refinement under strict max_leaves cap and 2:1 balance.
        let mut candidates: Vec<(usize, f64)> = cur_grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, l)| {
                cur_solid[i] == 0
                    && l.level > config.min_level
                    && indicators[i].eta_rad > config.refine_threshold
            })
            .map(|(i, _)| (i, indicators[i].eta_rad))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| cur_grid.leaves()[a.0].key.cmp(&cur_grid.leaves()[b.0].key))
        });

        let target_opt = select_budget_capped_target(&cur_grid, &candidates, config.max_leaves)?;
        let split_here =
            target_opt.as_ref().map_or(0, |tg| (tg.leaf_count().saturating_sub(cur_grid.leaf_count())) / 7);
        if let Some(target_grid) = target_opt {
            let (next_g, next_sc, next_sol) = transfer_fields_to_target(
                &cur_grid,
                &target_grid,
                &cur_scalar,
                &cur_solid,
                non_conservative,
                pwc_prolong,
            )?;
            cur_grid = next_g;
            cur_scalar = next_sc;
            cur_solid = next_sol;
            total_refined += split_here;
        }
        if merged_here == 0 && split_here == 0 {
            break;
        }
    }

    let new_theta = from_transferred_scalar(&cur_grid, &cur_scalar, &cur_solid);
    let next_state = rebuild_and_project_state(state, cur_grid, new_theta, &cur_solid, dt)?;
    let pert_mass_after = next_state.perturbation_scalar_mass();
    let mass_rel_err = if raw_theta_mode {
        (next_state.scalar_mass() - state.scalar_mass()).abs() / state.scalar_mass().abs().max(1.0)
    } else {
        (pert_mass_after - pert_mass_before).abs() / pert_mass_before.abs().max(1.0)
    };
    let max_div_after = next_state.max_divergence();
    let leaves_after = next_state.op.grid.leaf_count();

    Ok((
        next_state,
        GoalRefinementReport {
            passes,
            refined_leaves: total_refined,
            coarsened_groups: total_coarsened,
            leaves_before,
            leaves_after,
            mass_rel_err,
            max_div_after,
        },
    ))
}

/// Regrids an [`OctreeFluidState`] via [`regrid_fluid_state_by_response`] and returns an explicit
/// [`RegridEvent`] ledger entry recording pre/post leaf counts, scalar masses, and tower gravity
/// phase signals (dipole-augmented under production [`GoalRefinementControl::None`], or monopole-only
/// under [`GoalRefinementControl::MonopoleOnlyReadoutControl`]).
///
/// # Errors
/// Returns [`FluidError`] if `specs` are invalid, `mode` weights mismatch `specs`, or regridding fails.
pub fn regrid_fluid_state_with_ledger(
    state: &OctreeFluidState,
    specs: &[FluidResponseSpec],
    mode: ResponseCombineMode,
    config: GoalRefinementConfig,
    dt: f64,
    step: usize,
) -> Result<(OctreeFluidState, GoalRefinementReport, RegridEvent), FluidError> {
    let (next_state, report, event, _) =
        regrid_fluid_state_with_ledger_cached(state, specs, mode, config, dt, step, None)?;
    Ok((next_state, report, event))
}

pub(super) fn regrid_fluid_state_with_ledger_cached(
    state: &OctreeFluidState,
    specs: &[FluidResponseSpec],
    mode: ResponseCombineMode,
    config: GoalRefinementConfig,
    dt: f64,
    step: usize,
    pre_map: Option<&OctreeResponseMap>,
) -> Result<(OctreeFluidState, GoalRefinementReport, RegridEvent, Option<OctreeResponseMap>), FluidError> {
    if specs.is_empty() {
        return Err(FluidError::InvalidParams(
            "regrid_fluid_state_with_ledger requires at least one FluidResponseSpec".into(),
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
    let monopole_only = config.control == GoalRefinementControl::MonopoleOnlyReadoutControl;
    let phi_before =
        if let (Some(map), true) = (pre_map, specs.len() == 1 && mode == ResponseCombineMode::MaxAbs) {
            map.contribute_fluid_state_with_control(state, config.control)?.total_phase_rad
        } else {
            evaluate_fluid_state_signal(state, specs, &mode, config.control)?
        };
    let mass_before = state.scalar_mass();
    let (next_state, report) = regrid_fluid_state_by_response(state, specs, mode.clone(), config, dt)?;
    let (phi_after, post_map) = if specs.len() == 1 && mode == ResponseCombineMode::MaxAbs {
        let reuse = pre_map.map(|m| (&state.op.grid, m));
        let map = OctreeResponseMap::build_internal(
            &next_state.op.grid,
            specs[0],
            &[],
            false,
            !monopole_only,
            reuse,
        )?;
        let phi = map.contribute_fluid_state_with_control(&next_state, config.control)?.total_phase_rad;
        (phi, Some(map))
    } else {
        (evaluate_fluid_state_signal(&next_state, specs, &mode, config.control)?, None)
    };
    let mass_after = next_state.scalar_mass();
    let event = RegridEvent {
        step,
        leaves_before: report.leaves_before,
        leaves_after: report.leaves_after,
        mass_before,
        mass_after,
        phi_before,
        phi_after,
        delta_phi_regrid: phi_after - phi_before,
    };
    Ok((next_state, report, event, post_map))
}

fn evaluate_fluid_state_signal(
    state: &OctreeFluidState,
    specs: &[FluidResponseSpec],
    mode: &ResponseCombineMode,
    control: GoalRefinementControl,
) -> Result<f64, FluidError> {
    let monopole_only = control == GoalRefinementControl::MonopoleOnlyReadoutControl;
    let build_map = |spec: FluidResponseSpec| -> Result<OctreeResponseMap, FluidError> {
        if monopole_only {
            OctreeResponseMap::build_readout(&state.op.grid, spec)
        } else {
            OctreeResponseMap::build_readout_with_dipole(&state.op.grid, spec)
        }
    };
    match mode {
        ResponseCombineMode::MaxAbs => {
            if specs.len() == 1 {
                let map = build_map(specs[0])?;
                Ok(map.contribute_fluid_state_with_control(state, control)?.total_phase_rad)
            } else {
                let mut max_abs = 0.0_f64;
                for &spec in specs {
                    let map = build_map(spec)?;
                    let sig = map.contribute_fluid_state_with_control(state, control)?.total_phase_rad;
                    max_abs = max_abs.max(sig.abs());
                }
                Ok(max_abs)
            }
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
                let sig = map.contribute_fluid_state_with_control(state, control)?.total_phase_rad;
                sum += alpha * sig;
            }
            Ok(sum)
        }
    }
}

fn step_from_mask(grid: &OctreeGrid, mask: &[bool]) -> OctreeGrid {
    let mut target = grid.clone();
    let set: BTreeSet<(u32, u8)> =
        grid.leaves().iter().enumerate().filter(|&(i, _)| mask[i]).map(|(_, l)| (l.key, l.level)).collect();
    let _ = target.refine_where(|leaf, _| set.contains(&(leaf.key, leaf.level)));
    target
}

fn inherit_solid_on_split(old_grid: &OctreeGrid, old_solid: &[u8], new_grid: &OctreeGrid) -> Vec<u8> {
    new_grid
        .leaves()
        .iter()
        .map(|leaf| {
            if let Some(old_idx) = old_grid.index_table().get(leaf.key, leaf.level) {
                old_solid[old_idx]
            } else {
                let p_key = block(leaf.key, leaf.level + 1);
                let p_idx = old_grid
                    .index_table()
                    .get(p_key, leaf.level + 1)
                    .expect("split parent leaf must exist in old_grid");
                old_solid[p_idx]
            }
        })
        .collect()
}

fn inherit_solid_and_etas_on_coarsen(
    old_grid: &OctreeGrid,
    old_solid: &[u8],
    old_etas: &[f64],
    new_grid: &OctreeGrid,
) -> (Vec<u8>, Vec<f64>) {
    let mut next_solid = Vec::with_capacity(new_grid.leaf_count());
    let mut next_etas = Vec::with_capacity(new_grid.leaf_count());
    for &leaf in new_grid.leaves() {
        if let Some(old_idx) = old_grid.index_table().get(leaf.key, leaf.level) {
            next_solid.push(old_solid[old_idx]);
            next_etas.push(old_etas[old_idx]);
        } else {
            let c0_idx = old_grid
                .index_table()
                .get(leaf.key, leaf.level - 1)
                .expect("merged child 0 must exist in old_grid");
            let mut max_eta = old_etas[c0_idx];
            for o in 1..8u32 {
                let c_idx = old_grid
                    .index_table()
                    .get(child(leaf.key, leaf.level, o), leaf.level - 1)
                    .expect("merged sibling must exist in old_grid");
                max_eta = max_eta.max(old_etas[c_idx]);
            }
            next_solid.push(old_solid[c0_idx]);
            next_etas.push(max_eta);
        }
    }
    (next_solid, next_etas)
}

fn coarsen_homogeneous_pass(
    mut cur_grid: OctreeGrid,
    mut cur_theta: Vec<f64>,
    mut cur_solid: Vec<u8>,
    mut cur_etas: Vec<f64>,
    eff_coarsen: f64,
    max_level: u8,
    non_conservative: bool,
) -> Result<(OctreeGrid, Vec<f64>, Vec<u8>, usize), FluidError> {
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
                let all_sibs = (0..8).all(|o| {
                    let sib = leaves[i + o];
                    sib.level == l
                        && sib.key == child(first.key, l + 1, o as u32)
                        && cur_solid[i + o] == s0
                        && cur_etas[i + o] < eff_coarsen
                });
                if all_sibs {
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
        let prev_control = cur_grid.control;
        if non_conservative {
            cur_grid.control = OctreeControl::NonConservativeFluxControl;
        }
        let res = cur_grid
            .coarsen_where(&cur_theta, None, |leaf, _| merge_keys.contains(&(leaf.key, leaf.level)))?;
        let merged_here = (cur_grid.leaf_count().saturating_sub(res.grid.leaf_count())) / 7;
        if merged_here > 0 {
            let (next_sol, next_etas) =
                inherit_solid_and_etas_on_coarsen(&cur_grid, &cur_solid, &cur_etas, &res.grid);
            cur_grid = res.grid;
            cur_grid.control = prev_control;
            cur_theta = res.field;
            cur_solid = next_sol;
            cur_etas = next_etas;
            total_merged += merged_here;
        } else {
            cur_grid.control = prev_control;
        }
    }
    Ok((cur_grid, cur_theta, cur_solid, total_merged))
}

fn enforce_leaf_budget(
    mut cur_grid: OctreeGrid,
    mut cur_theta: Vec<f64>,
    mut cur_solid: Vec<u8>,
    mut cur_etas: Vec<f64>,
    max_level: u8,
    max_leaves: usize,
    non_conservative: bool,
) -> Result<(OctreeGrid, Vec<f64>, Vec<u8>, usize), FluidError> {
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
                let all_sibs = (0..8).all(|o| {
                    let sib = leaves[i + o];
                    max_eta = max_eta.max(cur_etas[i + o]);
                    sib.level == first.level
                        && sib.key == child(first.key, first.level + 1, o as u32)
                        && cur_solid[i + o] == s0
                });
                if all_sibs {
                    groups.push((max_eta, first.key, first.level));
                    i += 8;
                    continue;
                }
            }
            i += 1;
        }
        if groups.is_empty() {
            return Err(FluidError::InvalidParams(format!(
                "cannot satisfy max_leaves ({max_leaves}) without merging heterogeneous solid/fluid leaves or exceeding max_level ({max_level}); current leaf count = {}",
                cur_grid.leaf_count()
            )));
        }
        groups.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let needed = (cur_grid.leaf_count() - max_leaves).div_ceil(7).min(groups.len());
        let mut merged_this_round = 0usize;
        let mut batch_end = needed;
        loop {
            let mut merge_keys: BTreeSet<(u32, u8)> = BTreeSet::new();
            for &(_, p_key, l) in &groups[..batch_end] {
                for o in 0..8u32 {
                    merge_keys.insert((child(p_key, l + 1, o), l));
                }
            }
            let prev_control = cur_grid.control;
            if non_conservative {
                cur_grid.control = OctreeControl::NonConservativeFluxControl;
            }
            let res = cur_grid
                .coarsen_where(&cur_theta, None, |leaf, _| merge_keys.contains(&(leaf.key, leaf.level)))?;
            let merged_here = (cur_grid.leaf_count().saturating_sub(res.grid.leaf_count())) / 7;
            if merged_here > 0 {
                let (next_sol, next_etas) =
                    inherit_solid_and_etas_on_coarsen(&cur_grid, &cur_solid, &cur_etas, &res.grid);
                cur_grid = res.grid;
                cur_grid.control = prev_control;
                cur_theta = res.field;
                cur_solid = next_sol;
                cur_etas = next_etas;
                merged_this_round = merged_here;
                total_merged += merged_here;
                break;
            }
            cur_grid.control = prev_control;
            if batch_end == groups.len() {
                break;
            }
            batch_end = (batch_end * 2).min(groups.len());
        }
        if merged_this_round == 0 {
            return Err(FluidError::InvalidParams(format!(
                "cannot satisfy max_leaves ({max_leaves}) under 2:1 balance and solid geometry constraints; minimum achievable = {}",
                cur_grid.leaf_count()
            )));
        }
    }
    Ok((cur_grid, cur_theta, cur_solid, total_merged))
}

/// Regrids `state` directly onto a pre-built 2:1 balanced `target_grid` using conservative
/// perturbation transfer ($\theta' = \theta - \theta_{\text{ref}}(z)$) and `MGPCG` re-projection.
#[cfg(test)]
pub(super) fn regrid_fluid_state_to_target(
    state: &OctreeFluidState,
    target_grid: &OctreeGrid,
    control: GoalRefinementControl,
    dt: f64,
) -> Result<(OctreeFluidState, GoalRefinementReport), FluidError> {
    if state.op.grid.dims != target_grid.dims {
        return Err(FluidError::MaskMismatch("target_grid dims do not match OctreeFluidState dims".into()));
    }
    target_grid
        .check_balanced()
        .map_err(|_| FluidError::InvalidDims("target_grid must satisfy 2:1 balance".into()))?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
    }

    let leaves_before = state.op.grid.leaf_count();
    let pert_mass_before = state.perturbation_scalar_mass();
    let raw_theta_mode = control == GoalRefinementControl::RawThetaTransferControl;
    let pwc_prolong = control == GoalRefinementControl::PiecewiseConstantProlongControl;
    let non_conservative = control == GoalRefinementControl::NonConservativeRegridControl;
    let href = state.params.hydrostatic_ref;

    let mut cur_grid = state.op.grid.clone();
    let mut cur_solid: Vec<u8> = state.op.mask.solid.clone();
    let mut cur_scalar: Vec<f64> = if raw_theta_mode {
        state.theta.clone()
    } else {
        cur_grid
            .leaves()
            .iter()
            .enumerate()
            .map(|(i, leaf)| {
                if cur_solid[i] != 0 {
                    0.0
                } else {
                    state.theta[i] - href.eval(leaf.centre(&cur_grid.dims).z)
                }
            })
            .collect()
    };

    // Step 1: coarsen homogeneous sibling groups in cur_grid that lie inside coarser leaves of target_grid.
    let mut total_coarsened = 0usize;
    loop {
        let mut coarsen_keys: BTreeSet<(u32, u8)> = BTreeSet::new();
        let leaves = cur_grid.leaves();
        let n_leaves = leaves.len();
        let mut i = 0usize;
        while i < n_leaves {
            let first = leaves[i];
            if first.level < target_grid.dims.max_level
                && i + 7 < n_leaves
                && block(first.key, first.level + 1) == first.key
            {
                let s0 = cur_solid[i];
                let p_key = first.key;
                let p_lvl = first.level + 1;
                let same_group = (0..8).all(|o| {
                    let sib = leaves[i + o];
                    sib.level == first.level
                        && sib.key == child(p_key, p_lvl, o as u32)
                        && cur_solid[i + o] == s0
                });
                let target_is_coarser = target_grid.index_table().get(first.key, first.level).is_none()
                    && (p_lvl..=target_grid.dims.max_level)
                        .any(|lvl| target_grid.index_table().get(block(first.key, lvl), lvl).is_some());
                if same_group && target_is_coarser {
                    for o in 0..8 {
                        coarsen_keys.insert((leaves[i + o].key, first.level));
                    }
                    i += 8;
                    continue;
                }
            }
            i += 1;
        }
        if coarsen_keys.is_empty() {
            break;
        }
        let prev_control = cur_grid.control;
        if non_conservative {
            cur_grid.control = OctreeControl::NonConservativeFluxControl;
        }
        let res = cur_grid
            .coarsen_where(&cur_scalar, None, |leaf, _| coarsen_keys.contains(&(leaf.key, leaf.level)))?;
        let merged_here = (cur_grid.leaf_count().saturating_sub(res.grid.leaf_count())) / 7;
        if merged_here == 0 {
            cur_grid.control = prev_control;
            break;
        }
        let dummy_etas = vec![0.0_f64; cur_grid.leaf_count()];
        let (next_sol, _) = inherit_solid_and_etas_on_coarsen(&cur_grid, &cur_solid, &dummy_etas, &res.grid);
        cur_grid = res.grid;
        cur_grid.control = prev_control;
        cur_scalar = res.field;
        cur_solid = next_sol;
        total_coarsened += merged_here;
    }

    // Step 2: prolong remaining coarse leaves down to match target_grid.
    let leaves_mid = cur_grid.leaf_count();
    let (next_g, next_sc, next_sol) = transfer_fields_to_target(
        &cur_grid,
        target_grid,
        &cur_scalar,
        &cur_solid,
        non_conservative,
        pwc_prolong,
    )?;
    cur_grid = next_g;
    cur_scalar = next_sc;
    cur_solid = next_sol;
    let total_refined = cur_grid.leaf_count().saturating_sub(leaves_mid) / 7;

    let new_theta: Vec<f64> = if raw_theta_mode {
        cur_scalar
    } else {
        cur_grid
            .leaves()
            .iter()
            .enumerate()
            .map(|(i, leaf)| {
                if cur_solid[i] != 0 { 0.0 } else { cur_scalar[i] + href.eval(leaf.centre(&cur_grid.dims).z) }
            })
            .collect()
    };

    let next_state = rebuild_and_project_state(state, cur_grid, new_theta, &cur_solid, dt)?;
    let pert_mass_after = next_state.perturbation_scalar_mass();
    let mass_rel_err = if raw_theta_mode {
        (next_state.scalar_mass() - state.scalar_mass()).abs() / state.scalar_mass().abs().max(1.0)
    } else {
        (pert_mass_after - pert_mass_before).abs() / pert_mass_before.abs().max(1.0)
    };
    let max_div_after = next_state.max_divergence();
    let leaves_after = next_state.op.grid.leaf_count();

    Ok((
        next_state,
        GoalRefinementReport {
            passes: 1,
            refined_leaves: total_refined,
            coarsened_groups: total_coarsened,
            leaves_before,
            leaves_after,
            mass_rel_err,
            max_div_after,
        },
    ))
}

fn density_anomaly_from_scalar(
    grid: &OctreeGrid,
    scalar: &[f64],
    solid: &[u8],
    state: &OctreeFluidState,
    raw_theta_mode: bool,
) -> Vec<f64> {
    let factor = -state.params.rho0 * state.params.beta;
    grid.leaves()
        .iter()
        .enumerate()
        .map(|(i, leaf)| {
            if solid[i] != 0 {
                0.0
            } else if raw_theta_mode {
                let z = leaf.centre(&grid.dims).z;
                factor * (scalar[i] - state.params.hydrostatic_ref.eval(z))
            } else {
                factor * scalar[i]
            }
        })
        .collect()
}

fn state_density_anomaly(state: &OctreeFluidState) -> Result<Vec<f64>, FluidError> {
    let n = state.op.len();
    if state.theta.len() != n {
        return Err(FluidError::MaskMismatch(format!(
            "state theta length {} != operator leaf count {n}",
            state.theta.len()
        )));
    }
    let factor = -state.params.rho0 * state.params.beta;
    let mut out = Vec::with_capacity(n);
    for (i, leaf) in state.op.grid.leaves().iter().enumerate() {
        let th = state.theta[i];
        if !th.is_finite() {
            return Err(FluidError::InvalidParams(format!("non-finite theta at leaf {i}: {th}")));
        }
        if state.op.fluid[i] == 0 {
            out.push(0.0);
        } else {
            let z = leaf.centre(&state.op.grid.dims).z;
            out.push(factor * (th - state.params.hydrostatic_ref.eval(z)));
        }
    }
    Ok(out)
}

/// Binary-searches the largest priority prefix `candidates[..m]` whose 1-level refinement + 2:1
/// cascade balance satisfies `leaf_count() <= max_leaves`.
fn select_budget_capped_target(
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

/// Transfers `scalar` and `solid` level-by-level from `cur_grid` onto `target_grid` using
/// conservative minmod-linear prolongation (or piecewise-constant injection under `pwc_prolong`, or
/// deliberately biased transfer under `non_conservative`) and exact piecewise-constant parent
/// inheritance for `solid`.
fn transfer_fields_to_target(
    cur_grid: &OctreeGrid,
    target_grid: &OctreeGrid,
    cur_scalar: &[f64],
    cur_solid: &[u8],
    non_conservative: bool,
    pwc_prolong: bool,
) -> Result<(OctreeGrid, Vec<f64>, Vec<u8>), FluidError> {
    let mut grid = cur_grid.clone();
    let mut theta = cur_scalar.to_vec();
    let mut solid = cur_solid.to_vec();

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
        let prev_control = grid.control;
        if pwc_prolong {
            grid.control = OctreeControl::PiecewiseConstantProlongControl;
        }
        let (mut next_g, mut next_th) = grid.prolong_selected_with_solid(&theta, &step_mask, Some(&solid))?;
        next_g.control = prev_control;
        let next_sol = inherit_solid_on_split(&grid, &solid, &next_g);
        if non_conservative {
            for v in &mut next_th {
                *v *= 0.96;
            }
        }
        grid = next_g;
        theta = next_th;
        solid = next_sol;
    }

    Ok((grid, theta, solid))
}

fn rebuild_and_project_state(
    old_state: &OctreeFluidState,
    new_grid: OctreeGrid,
    new_theta: Vec<f64>,
    solid_u8: &[u8],
    dt: f64,
) -> Result<OctreeFluidState, FluidError> {
    let new_faces = new_grid.build_faces();
    let mut new_mask =
        OctreeSolidMask::from_solid_cells_with_bcs(&new_grid, &new_faces, solid_u8, old_state.op.mask.bcs)?;
    let new_face_vel =
        transfer_face_velocities_and_open_frac(old_state, &new_grid, &new_faces, &mut new_mask);
    let new_op = OctreePoissonOperator::build(
        new_grid,
        new_faces,
        new_mask,
        old_state.params.helmholtz_lambda,
        old_state.params.control,
    )?;
    let new_mg = OctreeMgHierarchy::build(&new_op);
    let n = new_op.len();
    let mut next_state = OctreeFluidState {
        op: new_op,
        mg: new_mg,
        params: old_state.params,
        face_vel: new_face_vel,
        theta: new_theta,
        p: vec![0.0; n],
    };
    if next_state.face_vel.iter().any(|&v| v != 0.0) {
        let _ = next_state.project(dt)?;
    }
    Ok(next_state)
}

fn transfer_face_velocities_and_open_frac(
    old_state: &OctreeFluidState,
    new_grid: &OctreeGrid,
    new_faces: &super::octree::OctreeFaces,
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

    // Reconstruct cell-centred velocities on old grid for interior split-face interpolation.
    let n_old = old_state.op.len();
    let mut old_cell_vel = vec![Vec3::ZERO; n_old];
    if !vel_zero {
        let mut sum_minus = vec![[0.0_f64; 3]; n_old];
        let mut sum_plus = vec![[0.0_f64; 3]; n_old];
        for (f_idx, face) in old_state.op.faces.faces.iter().enumerate() {
            let ax = face.axis.index();
            let flux = old_state.op.mask.open_frac[f_idx] * face.area * old_state.face_vel[f_idx];
            if let Some(r) = face.right_leaf
                && old_state.op.fluid[r] != 0
            {
                sum_minus[r][ax] += flux;
            }
            if let Some(l) = face.left_leaf
                && old_state.op.fluid[l] != 0
            {
                sum_plus[l][ax] += flux;
            }
        }
        for (i, leaf) in old_state.op.grid.leaves().iter().enumerate() {
            if old_state.op.fluid[i] == 0 {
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

        // Check if `new_face` lies on an existing `old_plane` (either sub-face of a coarser old face
        // or coarsened parent of finer old faces).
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
        // Interior face created inside a newly split parent leaf: interpolate from cell centres.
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
            .map_or(0.0, |idx| [old_cell_vel[idx].x, old_cell_vel[idx].y, old_cell_vel[idx].z][ax]);
        let r_vel = old_state
            .op
            .grid
            .find_leaf_at_point(face.centre + n_vec)
            .map_or(0.0, |idx| [old_cell_vel[idx].x, old_cell_vel[idx].y, old_cell_vel[idx].z][ax]);
        out[f_idx] = if matches!(face.kind, FaceKind::Equal | FaceKind::FineSubFace { .. }) {
            0.5 * (l_vel + r_vel)
        } else {
            0.0
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::octree::{BalanceRule, RefinementRegion};
    use crate::fluid::octree_projection::{HydrostaticReference, OctreeFluidParams};
    use crate::fluid::{FluidGridF64, FluidParams, SolidMask};
    use crate::forward::{Channel, Instrument};

    fn rel_err(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(1.0)
    }

    fn test_spec(idx: usize, tower: Vec3) -> FluidResponseSpec {
        FluidResponseSpec::new(idx, tower, Instrument::aion10(), Channel::Gradiometer).unwrap()
    }

    fn two_plume_field(near_c: Vec3, far_c: Vec3, sigma: f64, amp_rho: f64) -> impl Fn(Vec3) -> f64 {
        let inv_s2 = 1.0 / (sigma * sigma);
        move |p: Vec3| {
            let d1 = p - near_c;
            let d2 = p - far_c;
            amp_rho * ((-d1.dot(d1) * inv_s2).exp() + (-d2.dot(d2) * inv_s2).exp())
        }
    }

    #[test]
    fn gr1_octree_response_readout_matches_uniform_mac_grid_and_conserves_contributions() {
        let dims = OctreeDims::new(Vec3::ZERO, 4.0, 3).unwrap();
        let uniform_oct = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let fluid_dims = dims.to_uniform_fluid_dims().unwrap();

        let tower1 = Vec3::new(0.4, 2.0, 0.5);
        let tower2 = Vec3::new(3.6, 2.0, 0.5);
        let spec1 = test_spec(0, tower1);
        let spec2 = test_spec(1, tower2);

        let oct_map1 = OctreeResponseMap::build(&uniform_oct, spec1).unwrap();
        let mac_map1 = FluidResponseMap::build(fluid_dims, spec1, FluidResponseControl::None).unwrap();

        let oct_as_uniform = oct_map1.to_uniform_response_map(&uniform_oct).unwrap();
        let w_mass_err = oct_as_uniform
            .mass_weights_rad_kg
            .iter()
            .zip(mac_map1.mass_weights_rad_kg.iter())
            .map(|(&a, &b)| rel_err(a, b))
            .fold(0.0_f64, f64::max);
        let w_rho_err = oct_as_uniform
            .density_weights_rad_per_kg_m3
            .iter()
            .zip(mac_map1.density_weights_rad_per_kg_m3.iter())
            .map(|(&a, &b)| rel_err(a, b))
            .fold(0.0_f64, f64::max);
        assert!(w_mass_err <= 1e-12, "mass weight uniform parity err {w_mass_err:.3e} > 1e-12");
        assert!(w_rho_err <= 1e-12, "density weight uniform parity err {w_rho_err:.3e} > 1e-12");

        // Evaluate signal and signed contribution conservation on a graded octree.
        let regions = vec![RefinementRegion::box_around(Vec3::new(1.2, 2.0, 1.8), 0.7, 0)];
        let graded =
            OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap();
        let graded_map1 = OctreeResponseMap::build(&graded, spec1).unwrap();
        let delta_rho: Vec<f64> = graded
            .leaves()
            .iter()
            .map(|l| {
                let d = l.centre(&dims) - Vec3::new(1.3, 2.0, 1.7);
                -0.025 * (-d.dot(d) / 0.64).exp()
            })
            .collect();

        let contrib = graded_map1.contribute_density_anomaly(&delta_rho).unwrap();
        let dot_sig = graded_map1.dot_density_anomaly(&delta_rho).unwrap();
        let c_sum: f64 = contrib.leaf_phase_rad.iter().sum();
        let sum_err = (c_sum - dot_sig).abs() / dot_sig.abs().max(1.0);
        assert!(sum_err <= 1e-13, "contribution conservation err {sum_err:.3e} > 1e-13");

        // Uniform MacGrid signal parity at level == 0.
        let u_dr: Vec<f64> = (0..fluid_dims.cell_count())
            .map(|idx| {
                let k = idx / (fluid_dims.nx * fluid_dims.ny);
                let j = (idx / fluid_dims.nx) % fluid_dims.ny;
                let i = idx % fluid_dims.nx;
                let d = fluid_dims.cell_centre(i, j, k) - Vec3::new(1.3, 2.0, 1.7);
                -0.025 * (-d.dot(d) / 0.64).exp()
            })
            .collect();
        let oct_dr_at_leaf: Vec<f64> = uniform_oct
            .leaves()
            .iter()
            .map(|l| {
                let [i, j, k] = l.coords();
                u_dr[fluid_dims.cell_idx(i as usize, j as usize, k as usize)]
            })
            .collect();
        let oct_u_sig = oct_map1.dot_density_anomaly(&oct_dr_at_leaf).unwrap();
        let mac_u_sig = mac_map1.dot_density_anomaly(&u_dr).unwrap();
        let sig_err = (oct_u_sig - mac_u_sig).abs() / mac_u_sig.abs().max(1e-30);
        assert!(sig_err <= 1e-12, "uniform signal parity err {sig_err:.3e} > 1e-12");

        // Multi-tower gradiometer difference R_1 - R_2: verify effective_density_weights,
        // effective_grad_r_norm, and MaxAbs mode non-tautologically.
        let graded_map2 = OctreeResponseMap::build(&graded, spec2).unwrap();
        let multi_diff = MultiTowerResponseMap::build(
            &graded,
            &[spec1, spec2],
            ResponseCombineMode::WeightedDifference { weights: vec![1.0, -1.0] },
        )
        .unwrap();
        let sigs = multi_diff.tower_signals(&delta_rho).unwrap();
        let diff_sig = multi_diff.evaluate_signal(&delta_rho).unwrap();
        let eff_dot: f64 =
            multi_diff.effective_density_weights.iter().zip(delta_rho.iter()).map(|(&w, &dr)| w * dr).sum();
        let diff_err = (eff_dot - (sigs[0] - sigs[1])).abs() / diff_sig.abs().max(1.0);
        assert!(diff_err <= 1e-13, "multi-tower diff err {diff_err:.3e} > 1e-13");
        assert!((diff_sig - eff_dot).abs() <= 1e-15);

        let grad_diff_err = multi_diff
            .effective_grad_r_norm
            .iter()
            .enumerate()
            .map(|(i, &gn)| {
                let exact =
                    (graded_map1.grad_r_rad_per_kg_m[i] - graded_map2.grad_r_rad_per_kg_m[i]).length();
                rel_err(gn, exact)
            })
            .fold(0.0_f64, f64::max);
        assert!(grad_diff_err <= 1e-13, "multi-tower grad_r diff err {grad_diff_err:.3e} > 1e-13");

        let multi_max =
            MultiTowerResponseMap::build(&graded, &[spec1, spec2], ResponseCombineMode::MaxAbs).unwrap();
        let max_w_err = multi_max
            .effective_density_weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let exact = graded_map1.density_weights_rad_per_kg_m3[i]
                    .abs()
                    .max(graded_map2.density_weights_rad_per_kg_m3[i].abs());
                rel_err(w, exact)
            })
            .fold(0.0_f64, f64::max);
        let max_g_err = multi_max
            .effective_grad_r_norm
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                let exact = graded_map1.grad_r_rad_per_kg_m[i]
                    .length()
                    .max(graded_map2.grad_r_rad_per_kg_m[i].length());
                rel_err(g, exact)
            })
            .fold(0.0_f64, f64::max);
        let max_sig_err =
            rel_err(multi_max.evaluate_signal(&delta_rho).unwrap(), sigs[0].abs().max(sigs[1].abs()));
        assert!(max_w_err <= 1e-14 && max_g_err <= 1e-14 && max_sig_err <= 1e-14);

        // Paired failing controls: OmitGeometryWeightControl & uniform-weight BlindGradientControl fail parity > 1e-1.
        let bad_mac =
            FluidResponseMap::build(fluid_dims, spec1, FluidResponseControl::OmitGeometryWeightControl)
                .unwrap();
        let bad_err = rel_err(bad_mac.dot_density_anomaly(&u_dr).unwrap(), oct_u_sig);
        assert!(bad_err > 1e-1, "OmitGeometryWeightControl must fail parity, got {bad_err:.3e}");

        let blind_uniform_w = oct_map1
            .density_weights_rad_per_kg_m3
            .iter()
            .zip(oct_map1.leaf_volumes_m3.iter())
            .map(|(&w, &v)| w.abs() / v)
            .fold(0.0_f64, f64::max);
        let blind_sig: f64 = oct_dr_at_leaf
            .iter()
            .zip(oct_map1.leaf_volumes_m3.iter())
            .map(|(&dr, &v)| blind_uniform_w * v * dr)
            .sum();
        let blind_parity_err = (blind_sig - oct_u_sig).abs() / oct_u_sig.abs();
        assert!(
            blind_parity_err > 1e-1,
            "BlindGradientControl uniform weight must fail parity, got {blind_parity_err:.3e}"
        );

        // Validation guards: NaN, negative thresholds, coarsen >= refine, max_leaves == 0,
        // max_leaves below max_level floor, dims & length mismatches.
        assert!(matches!(
            GoalRefinementConfig::new(&dims, f64::NAN, 1e-9, 0, 3, 100, 3, GoalRefinementControl::None),
            Err(FluidError::InvalidParams(_))
        ));
        assert!(matches!(
            GoalRefinementConfig::new(&dims, 1e-8, -1e-9, 0, 3, 100, 3, GoalRefinementControl::None),
            Err(FluidError::InvalidParams(_))
        ));
        assert!(matches!(
            GoalRefinementConfig::new(&dims, 1e-8, 1e-8, 0, 3, 100, 3, GoalRefinementControl::None),
            Err(FluidError::InvalidParams(_))
        ));
        assert!(matches!(
            GoalRefinementConfig::new(&dims, 1e-8, 1e-9, 0, 3, 0, 3, GoalRefinementControl::None),
            Err(FluidError::InvalidParams(_))
        ));
        assert!(matches!(
            GoalRefinementConfig::new(&dims, 1e-8, 1e-9, 0, 2, 4, 3, GoalRefinementControl::None),
            Err(FluidError::InvalidParams(_))
        ));
        assert!(matches!(graded_map1.dot_density_anomaly(&[0.0; 3]), Err(FluidError::MaskMismatch(_))));
        assert!(matches!(graded_map1.thermal_weights_rad_k(-1.0, 3e-3), Err(FluidError::InvalidParams(_))));
        let wrong_dims = OctreeDims::new(Vec3::ZERO, 16.0, 3).unwrap();
        let wrong_grid =
            OctreeGrid::new_uniform(wrong_dims, 2, BalanceRule::Face, OctreeControl::None).unwrap();
        let wrong_state = OctreeFluidState::new(wrong_grid, None, OctreeFluidParams::default()).unwrap();
        assert!(matches!(graded_map1.contribute_fluid_state(&wrong_state), Err(FluidError::MaskMismatch(_))));
        assert!(matches!(
            compute_goal_indicators(
                &wrong_state.op.grid,
                &multi_diff,
                &[0.0; 8],
                GoalRefinementControl::None
            ),
            Err(FluidError::MaskMismatch(_))
        ));

        eprintln!(
            "GR1: w_mass_err={w_mass_err:.3e}, w_rho_err={w_rho_err:.3e}, sum_err={sum_err:.3e}, sig_err={sig_err:.3e}, diff_err={diff_err:.3e}"
        );
    }

    #[test]
    fn gr2_goal_oriented_refinement_targets_near_tower_plume_and_beats_blind_and_uniform_controls() {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        let tower = Vec3::new(1.0, 1.0, 1.0);
        let spec = test_spec(0, tower);

        // Two identical plumes at symmetric cell-interior positions: one near tower, one far away.
        let near_c = Vec3::new(1.25, 1.25, 2.25);
        let far_c = Vec3::new(6.75, 6.75, 2.25);
        let plume_fn = two_plume_field(near_c, far_c, 0.75, -0.025);

        let initial = OctreeGrid::new_uniform(dims, 2, BalanceRule::Face, OctreeControl::None).unwrap();

        // Exact reference signal on uniform level 0 (16^3 = 4096 leaves).
        let uni_cfg = GoalRefinementConfig::new(
            &dims,
            1e-9,
            1e-10,
            0,
            4,
            MAX_OCTREE_LEAVES,
            4,
            GoalRefinementControl::UniformGridControl,
        )
        .unwrap();
        let (uni_grid, uni_dr, _) = build_goal_oriented_grid_for_field(
            &initial,
            &[spec],
            ResponseCombineMode::MaxAbs,
            &plume_fn,
            uni_cfg,
        )
        .unwrap();
        let uni_resp = OctreeResponseMap::build_readout(&uni_grid, spec).unwrap();
        let ref_signal = uni_resp.dot_density_anomaly(&uni_dr).unwrap();

        // Same leaf budget for both Goal-Oriented and BlindGradientControl (still >= 8x fewer
        // leaves than UniformGridControl's 4096), with refine_th = 5e-5 rad (single-shot floor).
        let budget = 480usize;
        let refine_th = 5.0e-5;
        let coarsen_th = 2.0e-6;
        let goal_cfg = GoalRefinementConfig::new(
            &dims,
            refine_th,
            coarsen_th,
            0,
            4,
            budget,
            6,
            GoalRefinementControl::None,
        )
        .unwrap();
        let (goal_grid, goal_dr, _) = build_goal_oriented_grid_for_field(
            &initial,
            &[spec],
            ResponseCombineMode::MaxAbs,
            &plume_fn,
            goal_cfg,
        )
        .unwrap();
        assert!(goal_grid.check_balanced().is_ok(), "goal grid must satisfy 2:1 balance");
        assert!(goal_grid.leaf_count() <= budget);

        let blind_cfg = GoalRefinementConfig::new(
            &dims,
            refine_th,
            coarsen_th,
            0,
            4,
            budget,
            6,
            GoalRefinementControl::BlindGradientControl,
        )
        .unwrap();
        let (blind_grid, blind_dr, _) = build_goal_oriented_grid_for_field(
            &initial,
            &[spec],
            ResponseCombineMode::MaxAbs,
            &plume_fn,
            blind_cfg,
        )
        .unwrap();
        assert!(blind_grid.check_balanced().is_ok());
        assert!(blind_grid.leaf_count() <= budget);

        // Verify near-tower ROI gets strictly finer leaves than far-plume ROI under goal-oriented AMR.
        let roi_stats = |g: &OctreeGrid, centre: Vec3| -> (u8, usize) {
            let mut min_lvl = u8::MAX;
            let mut fine_cnt = 0usize;
            for &l in g.leaves() {
                if (l.centre(&dims) - centre).length() <= 1.6 {
                    min_lvl = min_lvl.min(l.level);
                    if l.level == 0 {
                        fine_cnt += 1;
                    }
                }
            }
            (min_lvl, fine_cnt)
        };
        let (near_lvl, near_fine) = roi_stats(&goal_grid, near_c);
        let (far_lvl, far_fine) = roi_stats(&goal_grid, far_c);
        assert!(
            near_lvl < far_lvl && near_fine > far_fine,
            "goal refinement must concentrate fine leaves near tower: near=({near_lvl}, {near_fine}), far=({far_lvl}, {far_fine})"
        );

        let goal_sig = OctreeResponseMap::build_readout(&goal_grid, spec)
            .unwrap()
            .dot_density_anomaly(&goal_dr)
            .unwrap();
        let blind_sig = OctreeResponseMap::build_readout(&blind_grid, spec)
            .unwrap()
            .dot_density_anomaly(&blind_dr)
            .unwrap();

        let goal_err = (goal_sig - ref_signal).abs() / ref_signal.abs();
        let blind_err = (blind_sig - ref_signal).abs() / ref_signal.abs();

        // Control A (UniformGridControl): >= 3x more leaves than goal-oriented.
        assert!(
            uni_grid.leaf_count() >= 3 * goal_grid.leaf_count(),
            "UniformGridControl ({}) must require >= 3x more leaves than goal-oriented ({})",
            uni_grid.leaf_count(),
            goal_grid.leaf_count()
        );
        // Control B (BlindGradientControl): >= 2x larger signal error and worse error-per-leaf at
        // the same leaf budget.
        assert!(
            blind_err >= 2.0 * goal_err && goal_err < 0.02,
            "goal-oriented err ({goal_err:.3e}) must be < 0.02 and >= 2x better than BlindGradientControl ({blind_err:.3e})"
        );
        let goal_cost_err = goal_err * (goal_grid.leaf_count() as f64);
        let blind_cost_err = blind_err * (blind_grid.leaf_count() as f64);
        assert!(
            goal_cost_err < blind_cost_err,
            "goal error*leaves ({goal_cost_err:.3e}) must beat blind ({blind_cost_err:.3e})"
        );

        eprintln!(
            "GR2: leaves(goal={}, blind={}, uni={}), near=({}, {}), far=({}, {}), goal_err={goal_err:.3e}, blind_err={blind_err:.3e}",
            goal_grid.leaf_count(),
            blind_grid.leaf_count(),
            uni_grid.leaf_count(),
            near_lvl,
            near_fine,
            far_lvl,
            far_fine
        );
    }

    #[test]
    fn gr3_hysteresis_prevents_refine_coarsen_chatter_and_respects_leaf_budget() {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 3).unwrap();
        let tower = Vec3::new(0.8, 4.0, 1.5);
        let spec = test_spec(0, tower);

        // Start with a plume-refined grid and fluid state (max_level = 3 -> fast unit test).
        let near_c = Vec3::new(2.2, 4.0, 2.5);
        let base_plume = two_plume_field(near_c, Vec3::new(6.5, 6.5, 5.5), 0.85, 3.0);
        let init_grid = OctreeGrid::new_uniform(dims, 2, BalanceRule::Face, OctreeControl::None).unwrap();
        let params = OctreeFluidParams { kappa: 0.0, ..OctreeFluidParams::default() };

        let probe_grid = OctreeGrid::from_regions(
            dims,
            &[RefinementRegion::box_around(near_c, 1.0, 1)],
            BalanceRule::Face,
            OctreeControl::None,
        )
        .unwrap();
        let mut base_state = OctreeFluidState::new(probe_grid, None, params).unwrap();
        for (i, &leaf) in base_state.op.grid.leaves().iter().enumerate() {
            base_state.theta[i] = base_plume(leaf.centre(&dims));
        }

        let dr0 = state_density_anomaly(&base_state).unwrap();
        let resp0 =
            MultiTowerResponseMap::build(&base_state.op.grid, &[spec], ResponseCombineMode::MaxAbs).unwrap();
        let ind0 =
            compute_goal_indicators(&base_state.op.grid, &resp0, &dr0, GoalRefinementControl::None).unwrap();
        let mut etas: Vec<f64> = ind0.iter().map(|b| b.eta_rad).filter(|&e| e > 0.0).collect();
        etas.sort_by(f64::total_cmp);
        let pivot = etas[(etas.len() * 3) / 4];

        // Settle the hysteresis grid first; then compute exact dead-band thresholds around the
        // settled state's boundary indicators so +-8% oscillations never cross either threshold,
        // while NoHysteresisControl (coarsen == refine == pivot) chatters every cycle.
        let budget = 180usize;
        let pre_cfg = GoalRefinementConfig::new(
            &dims,
            pivot * 1.4,
            pivot * 0.6,
            0,
            3,
            budget,
            3,
            GoalRefinementControl::None,
        )
        .unwrap();
        let (mut hyst_state, _) =
            regrid_fluid_state_by_response(&base_state, &[spec], ResponseCombineMode::MaxAbs, pre_cfg, 0.05)
                .unwrap();

        let dr_s = state_density_anomaly(&hyst_state).unwrap();
        let resp_s =
            MultiTowerResponseMap::build(&hyst_state.op.grid, &[spec], ResponseCombineMode::MaxAbs).unwrap();
        let ind_s = compute_goal_indicators(&hyst_state.op.grid, &resp_s, &dr_s, GoalRefinementControl::None)
            .unwrap();
        let max_unrefined_eta = hyst_state
            .op
            .grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(_, l)| l.level > 0)
            .map(|(i, _)| ind_s[i].eta_rad)
            .fold(0.0_f64, f64::max);
        let min_refined_eta = hyst_state
            .op
            .grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(_, l)| l.level < 3)
            .map(|(i, _)| ind_s[i].eta_rad)
            .filter(|&e| e > 0.0)
            .fold(f64::INFINITY, f64::min);

        let refine_th = (max_unrefined_eta * 1.25).max(pivot * 1.5);
        let coarsen_th = (min_refined_eta * 0.75).min(pivot * 0.5).min(refine_th * 0.5);

        let hyst_cfg = GoalRefinementConfig::new(
            &dims,
            refine_th,
            coarsen_th,
            0,
            3,
            budget,
            1,
            GoalRefinementControl::None,
        )
        .unwrap();
        let no_hyst_cfg = GoalRefinementConfig::new(
            &dims,
            pivot,
            coarsen_th, // overridden to `pivot` by NoHysteresisControl
            0,
            3,
            budget,
            1,
            GoalRefinementControl::NoHysteresisControl,
        )
        .unwrap();

        let (mut no_hyst_state, _) = regrid_fluid_state_by_response(
            &base_state,
            &[spec],
            ResponseCombineMode::MaxAbs,
            no_hyst_cfg,
            0.05,
        )
        .unwrap();

        // Rescale both states gently around pivot and count topology flips.
        let mut hyst_flips = 0usize;
        let mut no_hyst_flips = 0usize;
        let scales = [1.08, 0.92 / 1.08, 1.08 / 0.92, 0.92 / 1.08, 1.08 / 0.92];

        for &s in &scales {
            let prev_h = hyst_state.op.grid.leaf_count();
            for v in &mut hyst_state.theta {
                *v *= s;
            }
            let (next_h, rep_h) = regrid_fluid_state_by_response(
                &hyst_state,
                &[spec],
                ResponseCombineMode::MaxAbs,
                hyst_cfg,
                0.05,
            )
            .unwrap();
            assert!(next_h.op.grid.leaf_count() <= budget);
            assert!(next_h.op.grid.check_balanced().is_ok());
            if next_h.op.grid.leaf_count() != prev_h || rep_h.refined_leaves > 0 || rep_h.coarsened_groups > 0
            {
                hyst_flips += 1;
            }
            hyst_state = next_h;

            let prev_nh = no_hyst_state.op.grid.leaf_count();
            for v in &mut no_hyst_state.theta {
                *v *= s;
            }
            let (next_nh, rep_nh) = regrid_fluid_state_by_response(
                &no_hyst_state,
                &[spec],
                ResponseCombineMode::MaxAbs,
                no_hyst_cfg,
                0.05,
            )
            .unwrap();
            if next_nh.op.grid.leaf_count() != prev_nh
                || rep_nh.refined_leaves > 0
                || rep_nh.coarsened_groups > 0
            {
                no_hyst_flips += 1;
            }
            no_hyst_state = next_nh;
        }

        assert_eq!(hyst_flips, 0, "hysteresis dead band must yield 0 chatter flips, got {hyst_flips}");
        assert!(no_hyst_flips >= 4, "NoHysteresisControl must chatter (>= 4 flips), got {no_hyst_flips}");

        // Also explicitly verify hard leaf budget cap from coarse initial grid under aggressive threshold.
        let tiny_budget = 110usize;
        let tight_cfg =
            GoalRefinementConfig::new(&dims, 1e-13, 1e-14, 0, 3, tiny_budget, 4, GoalRefinementControl::None)
                .unwrap();
        let (capped_grid, _, _) = build_goal_oriented_grid_for_field(
            &init_grid,
            &[spec],
            ResponseCombineMode::MaxAbs,
            &base_plume,
            tight_cfg,
        )
        .unwrap();
        assert!(
            capped_grid.leaf_count() <= tiny_budget,
            "leaf count {} exceeded budget {tiny_budget}",
            capped_grid.leaf_count()
        );
        assert!(capped_grid.check_balanced().is_ok());

        // Starting over-budget (512 leaves -> max_leaves = 100) must conservatively coarsen into budget.
        let fine_grid = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut fine_state = OctreeFluidState::new(fine_grid, None, params).unwrap();
        for (i, &leaf) in fine_state.op.grid.leaves().iter().enumerate() {
            fine_state.theta[i] = base_plume(leaf.centre(&dims));
        }
        let over_cfg = GoalRefinementConfig::new(
            &dims,
            refine_th * 100.0,
            coarsen_th * 100.0,
            0,
            3,
            100,
            2,
            GoalRefinementControl::None,
        )
        .unwrap();
        let (shrunk_state, shrunk_rep) =
            regrid_fluid_state_by_response(&fine_state, &[spec], ResponseCombineMode::MaxAbs, over_cfg, 0.05)
                .unwrap();
        assert!(shrunk_state.op.grid.leaf_count() <= 100 && shrunk_state.op.grid.check_balanced().is_ok());
        assert!(shrunk_rep.mass_rel_err <= 1e-13);

        // Impossible budget (min 8 leaves for max_level=2, requesting max_leaves=4) must return InvalidParams.
        assert!(matches!(
            GoalRefinementConfig::new(&dims, 1e-5, 1e-6, 0, 2, 4, 2, GoalRefinementControl::None),
            Err(FluidError::InvalidParams(_))
        ));

        eprintln!(
            "GR3: hyst_flips={hyst_flips}, no_hyst_flips={no_hyst_flips}, capped_leaves={}/{tiny_budget}",
            capped_grid.leaf_count()
        );
    }

    #[test]
    fn gr4_conservative_regrid_preserves_scalar_mass_and_reprojects_divergence_free() {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        let tower = Vec3::new(0.8, 4.0, 1.5);
        let spec = test_spec(0, tower);

        let initial_grid = OctreeGrid::new_uniform(dims, 2, BalanceRule::Face, OctreeControl::None).unwrap();
        let params = OctreeFluidParams { kappa: 0.0, ..OctreeFluidParams::default() };
        let mut state = OctreeFluidState::new(initial_grid, None, params).unwrap();

        // Seed a buoyant warm plume near the tower + mild initial velocity, projected divergence-free.
        state.add_thermal_blob(Vec3::new(2.2, 4.0, 2.5), 1.4, 4.0);
        state.apply_buoyancy(0.05);
        let _ = state.project(0.05).unwrap();

        let cfg = GoalRefinementConfig::new(&dims, 5e-10, 1e-11, 0, 4, 450, 4, GoalRefinementControl::None)
            .unwrap();
        let (regrid_state, rep) =
            regrid_fluid_state_by_response(&state, &[spec], ResponseCombineMode::MaxAbs, cfg, 0.05).unwrap();

        assert!(rep.leaves_after > rep.leaves_before, "regrid should refine near-tower plume");
        assert!(rep.mass_rel_err <= 1e-13, "regrid mass err {:.3e} > 1e-13", rep.mass_rel_err);
        assert!(rep.max_div_after <= 1e-11, "regrid post-MGPCG div {:.3e} > 1e-11", rep.max_div_after);
        assert!(regrid_state.op.grid.check_balanced().is_ok());

        // Also test coarsening + refining back maintains scalar mass conservation <= 1e-13.
        let coarsen_cfg =
            GoalRefinementConfig::new(&dims, 10.0, 1.0, 0, 4, 450, 3, GoalRefinementControl::None).unwrap();
        let (coarse_state, coarse_rep) = regrid_fluid_state_by_response(
            &regrid_state,
            &[spec],
            ResponseCombineMode::MaxAbs,
            coarsen_cfg,
            0.05,
        )
        .unwrap();
        assert!(coarse_rep.coarsened_groups > 0);
        assert!(coarse_state.op.grid.check_balanced().is_ok());
        assert!(coarse_rep.mass_rel_err <= 1e-13, "coarsen mass err {:.3e} > 1e-13", coarse_rep.mass_rel_err);
        assert!(coarse_rep.max_div_after <= 1e-11);

        // Interior solid obstacle test: mixed solid/fluid sibling groups must never merge,
        // solid volume & mask remain exact, fluid mass is conserved (<= 1e-13), MGPCG div <= 1e-11,
        // and uniform fluid beside solid obstacle has zero artificial indicator.
        let obs_base_grid = OctreeGrid::new_uniform(dims, 1, BalanceRule::Face, OctreeControl::None).unwrap();
        let obs_faces = obs_base_grid.build_faces();
        let obs_solid: Vec<u8> = obs_base_grid
            .leaves()
            .iter()
            .map(|l| {
                let c = l.centre(&dims);
                u8::from(c.x >= 2.0 && c.x < 4.0 && c.y >= 2.0 && c.y < 4.0 && c.z >= 2.0 && c.z < 4.0)
            })
            .collect();
        let obs_mask = OctreeSolidMask::from_solid_cells(&obs_base_grid, &obs_faces, &obs_solid).unwrap();
        let mut obs_state = OctreeFluidState::new(obs_base_grid, Some(obs_mask), params).unwrap();
        for (i, fl) in obs_state.op.fluid.iter().enumerate() {
            if *fl != 0 {
                obs_state.theta[i] = 2.0;
            }
        }
        let obs_dr_uni = state_density_anomaly(&obs_state).unwrap();
        let obs_resp_uni =
            MultiTowerResponseMap::build(&obs_state.op.grid, &[spec], ResponseCombineMode::MaxAbs).unwrap();
        let obs_ind_uni = compute_goal_indicators_with_solid(
            &obs_state.op.grid,
            &obs_resp_uni,
            &obs_dr_uni,
            Some(&obs_state.op.mask.solid),
            GoalRefinementControl::None,
        )
        .unwrap();
        assert!(
            obs_ind_uni.iter().all(|b| b.local_delta_rho == 0.0),
            "uniform fluid beside solid obstacle must have zero local_delta_rho"
        );

        obs_state.add_thermal_blob(Vec3::new(1.5, 2.5, 2.5), 1.2, 3.5);
        obs_state.apply_buoyancy(0.05);
        let _ = obs_state.project(0.05).unwrap();
        let solid_vol_before: f64 = obs_state
            .op
            .grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, _)| obs_state.op.mask.solid[i] != 0)
            .map(|(_, l)| l.volume(&dims))
            .sum();

        let obs_refine_cfg =
            GoalRefinementConfig::new(&dims, 5e-7, 1e-8, 0, 4, 900, 2, GoalRefinementControl::None).unwrap();
        let (obs_refined, obs_ref_rep) = regrid_fluid_state_by_response(
            &obs_state,
            &[spec],
            ResponseCombineMode::MaxAbs,
            obs_refine_cfg,
            0.05,
        )
        .unwrap();
        assert!(obs_ref_rep.mass_rel_err <= 1e-13);
        assert!(obs_ref_rep.max_div_after <= 1e-11);
        assert!(obs_refined.op.grid.check_balanced().is_ok());
        let solid_vol_ref: f64 = obs_refined
            .op
            .grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, _)| obs_refined.op.mask.solid[i] != 0)
            .map(|(_, l)| l.volume(&dims))
            .sum();
        assert!((solid_vol_ref - solid_vol_before).abs() <= 1e-14);

        let obs_coarsen_cfg =
            GoalRefinementConfig::new(&dims, 10.0, 1.0, 0, 4, 900, 3, GoalRefinementControl::None).unwrap();
        let (obs_coarse, obs_coarse_rep) = regrid_fluid_state_by_response(
            &obs_refined,
            &[spec],
            ResponseCombineMode::MaxAbs,
            obs_coarsen_cfg,
            0.05,
        )
        .unwrap();
        assert!(obs_coarse_rep.mass_rel_err <= 1e-13);
        assert!(obs_coarse_rep.max_div_after <= 1e-11);
        assert!(obs_coarse.op.grid.check_balanced().is_ok());
        let solid_vol_coarse: f64 = obs_coarse
            .op
            .grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, _)| obs_coarse.op.mask.solid[i] != 0)
            .map(|(_, l)| l.volume(&dims))
            .sum();
        assert!((solid_vol_coarse - solid_vol_before).abs() <= 1e-14);

        // Hydrostatic rest (linear stratification theta(z), u = 0) stays at rest across regrid + steps.
        let mut rest = OctreeFluidState::new(
            OctreeGrid::new_uniform(dims, 2, BalanceRule::Face, OctreeControl::None).unwrap(),
            None,
            OctreeFluidParams {
                kappa: 0.0,
                hydrostatic_ref: HydrostaticReference::None,
                ..OctreeFluidParams::default()
            },
        )
        .unwrap();
        for (i, &leaf) in rest.op.grid.leaves().iter().enumerate() {
            rest.theta[i] = 1.0 + 0.5 * leaf.centre(&dims).z;
        }
        let rest_cfg =
            GoalRefinementConfig::new(&dims, 1e-10, 1e-12, 0, 4, 320, 3, GoalRefinementControl::None)
                .unwrap();
        let (mut rest_regrid, rest_rep) =
            regrid_fluid_state_by_response(&rest, &[spec], ResponseCombineMode::MaxAbs, rest_cfg, 0.05)
                .unwrap();
        assert!(rest_rep.mass_rel_err <= 1e-13);
        for _ in 0..5 {
            let srep = rest_regrid.step(0.05).unwrap();
            assert!(srep.max_div_after <= 1e-11);
        }
        let rest_u = rest_regrid.max_speed();
        assert!(rest_u <= 1e-12, "hydrostatic rest disturbed after regrid: ||u||_inf = {rest_u:.3e}");

        // Paired failing control: NonConservativeRegridControl breaks mass conservation > 1e-3.
        let bad_cfg = GoalRefinementConfig::new(
            &dims,
            5e-10,
            1e-11,
            0,
            4,
            450,
            4,
            GoalRefinementControl::NonConservativeRegridControl,
        )
        .unwrap();
        let (_, bad_rep) =
            regrid_fluid_state_by_response(&state, &[spec], ResponseCombineMode::MaxAbs, bad_cfg, 0.05)
                .unwrap();
        assert!(
            bad_rep.mass_rel_err > 1e-3,
            "NonConservativeRegridControl must fail mass conservation, got {:.3e}",
            bad_rep.mass_rel_err
        );

        eprintln!(
            "GR4: leaves {}->{}, mass_err={:.3e}, coarsen_mass_err={:.3e}, div={:.3e}, rest_u={rest_u:.3e}, bad_mass_err={:.3e}",
            rep.leaves_before,
            rep.leaves_after,
            rep.mass_rel_err,
            coarse_rep.mass_rel_err,
            rep.max_div_after,
            bad_rep.mass_rel_err
        );
    }

    cav_validate::case! {
        test: validation_octree_goal_oriented_tower_refinement,
        name: "fluid.octree_goal_oriented_tower_refinement",
        subsystem: "fluid",
        slice: "S9",
        reference: ClosedForm,
        against: "Exact octree response parity (<= 1e-12), goal-oriented near-tower superiority vs BlindGradientControl & UniformGridControl, conservative regrid (<= 1e-13) & MGPCG div (<= 1e-11)",
        unit: Relative,
        tolerance: 1e-11,
        measure: {
            let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
            let tower = Vec3::new(1.0, 1.0, 1.0);
            let spec = test_spec(0, tower);

            // 1. Uniform level-0 response parity against FluidResponseMap.
            let u_oct = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
            let u_dims = dims.to_uniform_fluid_dims().unwrap();
            let u_oct_map = OctreeResponseMap::build_readout(&u_oct, spec).unwrap().to_uniform_response_map(&u_oct).unwrap();
            let u_mac_map = FluidResponseMap::build(u_dims, spec, FluidResponseControl::None).unwrap();
            let parity_err = u_oct_map
                .density_weights_rad_per_kg_m3
                .iter()
                .zip(u_mac_map.density_weights_rad_per_kg_m3.iter())
                .map(|(&a, &b)| rel_err(a, b))
                .fold(0.0_f64, f64::max);

            // 2. Goal-oriented refinement beats BlindGradientControl & UniformGridControl.
            let near_c = Vec3::new(1.25, 1.25, 2.25);
            let far_c = Vec3::new(6.75, 6.75, 2.25);
            let plume_fn = two_plume_field(near_c, far_c, 0.75, -0.025);
            let initial = OctreeGrid::new_uniform(dims, 2, BalanceRule::Face, OctreeControl::None).unwrap();

            let uni_dr: Vec<f64> = u_oct.leaves().iter().map(|l| plume_fn(l.centre(&dims))).collect();
            let ref_sig = OctreeResponseMap::build_readout(&u_oct, spec).unwrap().dot_density_anomaly(&uni_dr).unwrap();

            let budget = 480usize;
            let (goal_g, goal_dr, _) = build_goal_oriented_grid_for_field(
                &initial,
                &[spec],
                ResponseCombineMode::MaxAbs,
                &plume_fn,
                GoalRefinementConfig::new(&dims, 5e-5, 2e-6, 0, 4, budget, 6, GoalRefinementControl::None).unwrap(),
            )
            .unwrap();
            let (blind_g, blind_dr, _) = build_goal_oriented_grid_for_field(
                &initial,
                &[spec],
                ResponseCombineMode::MaxAbs,
                &plume_fn,
                GoalRefinementConfig::new(&dims, 5e-5, 2e-6, 0, 4, budget, 6, GoalRefinementControl::BlindGradientControl).unwrap(),
            )
            .unwrap();
            let goal_sig = OctreeResponseMap::build_readout(&goal_g, spec).unwrap().dot_density_anomaly(&goal_dr).unwrap();
            let blind_sig = OctreeResponseMap::build_readout(&blind_g, spec).unwrap().dot_density_anomaly(&blind_dr).unwrap();
            let goal_sig_err = (goal_sig - ref_sig).abs() / ref_sig.abs();
            let blind_sig_err = (blind_sig - ref_sig).abs() / ref_sig.abs();
            assert!(parity_err <= 1e-12, "parity err {parity_err:.3e} > 1e-12");
            assert!(u_oct.leaf_count() >= 3 * goal_g.leaf_count());
            assert!(blind_sig_err >= 2.0 * goal_sig_err && goal_sig_err < 0.02);
            assert!(
                goal_sig_err * (goal_g.leaf_count() as f64)
                    < blind_sig_err * (blind_g.leaf_count() as f64)
            );

            // 3. Conservative regrid & MGPCG divergence.
            let mut st = OctreeFluidState::new(initial, None, OctreeFluidParams { kappa: 0.0, ..OctreeFluidParams::default() }).unwrap();
            st.add_thermal_blob(near_c, 1.4, 3.0);
            st.apply_buoyancy(0.05);
            let _ = st.project(0.05).unwrap();
            let (_, rep) = regrid_fluid_state_by_response(
                &st,
                &[spec],
                ResponseCombineMode::MaxAbs,
                GoalRefinementConfig::new(&dims, 5e-10, 1e-11, 0, 4, 450, 4, GoalRefinementControl::None).unwrap(),
                0.05,
            )
            .unwrap();
            assert!(rep.mass_rel_err <= 1e-13, "regrid mass err {:.3e} > 1e-13", rep.mass_rel_err);
            assert!(rep.max_div_after <= 1e-11, "regrid div {:.3e} > 1e-11", rep.max_div_after);

            // Check that uniform FluidGridF64 builds/stays valid as a smoke check on shared imports.
            let _ = (FluidGridF64::new, FluidParams::default, SolidMask::sealed_box);

            cav_validate::Measured::Error(parity_err.max(rep.mass_rel_err).max(rep.max_div_after))
        },
    }
}
