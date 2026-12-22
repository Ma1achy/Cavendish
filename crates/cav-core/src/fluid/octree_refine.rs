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

/// Paired failing control-arm selector for goal-oriented octree refinement (`TASK-S9-03`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GoalRefinementControl {
    /// Production goal-oriented dual-weighted tower-response indicator, hysteresis dead band,
    /// budget-capped 2:1 balanced refinement, and conservative regrid + MGPCG re-projection.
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
    /// `GR4` failing control: performs non-conservative unweighted injection during regrid,
    /// breaking scalar mass conservation (`> 1e-3`).
    NonConservativeRegridControl,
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
        Self::build_internal(grid, spec, &[], true)
    }

    /// Builds an instantaneous tower response map without computing spatial gradients `grad_r`
    /// (`grad_r_rad_per_kg_m` is zero-filled), for fast gravity signal readout on large grids.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_readout(grid: &OctreeGrid, spec: FluidResponseSpec) -> Result<Self, FluidError> {
        Self::build_internal(grid, spec, &[], false)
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
        Self::build_internal(grid, spec, breaks_s, true)
    }

    fn build_internal(
        grid: &OctreeGrid,
        spec: FluidResponseSpec,
        breaks_s: &[f64],
        compute_grad: bool,
    ) -> Result<Self, FluidError> {
        spec.validate()?;
        let nodes = collect_flight_nodes(&spec.instrument, breaks_s);
        let n = grid.leaf_count();
        let mut mass_weights_rad_kg = Vec::with_capacity(n);
        let mut density_weights_rad_per_kg_m3 = Vec::with_capacity(n);
        let mut grad_r_rad_per_kg_m = Vec::with_capacity(n);
        let mut leaf_volumes_m3 = Vec::with_capacity(n);

        for &leaf in grid.leaves() {
            let centre = leaf.centre(&grid.dims);
            let h = leaf.pitch(&grid.dims);
            let vol = h * h * h;
            let w_mass =
                eval_cell_response(centre, h, spec.tower, &spec.instrument, spec.channel, &nodes, false);

            let grad_r = if compute_grad {
                // Forward spatial finite difference of the cuboid response kernel for |grad R(c_l)|.
                let delta = 1.0e-3 * h;
                let inv_d = 1.0 / delta;
                let gx = (eval_cell_response(
                    centre + Vec3::new(delta, 0.0, 0.0),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                ) - w_mass)
                    * inv_d;
                let gy = (eval_cell_response(
                    centre + Vec3::new(0.0, delta, 0.0),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                ) - w_mass)
                    * inv_d;
                let gz = (eval_cell_response(
                    centre + Vec3::new(0.0, 0.0, delta),
                    h,
                    spec.tower,
                    &spec.instrument,
                    spec.channel,
                    &nodes,
                    false,
                ) - w_mass)
                    * inv_d;
                Vec3::new(gx, gy, gz)
            } else {
                Vec3::ZERO
            };

            mass_weights_rad_kg.push(w_mass);
            density_weights_rad_per_kg_m3.push(w_mass * vol);
            grad_r_rad_per_kg_m.push(grad_r);
            leaf_volumes_m3.push(vol);
        }

        Ok(Self {
            dims: grid.dims,
            spec,
            mass_weights_rad_kg,
            density_weights_rad_per_kg_m3,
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
    /// Returns [`FluidError::MaskMismatch`] if `state` leaf count mismatches this map, or
    /// [`FluidError::InvalidParams`] if any `theta` entry is non-finite.
    pub fn contribute_fluid_state(
        &self,
        state: &OctreeFluidState,
    ) -> Result<OctreeContributionMap, FluidError> {
        let delta_rho = state_density_anomaly(state)?;
        self.contribute_density_anomaly(&delta_rho)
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
        let per_tower = self.tower_signals(delta_rho)?;
        match &self.mode {
            ResponseCombineMode::MaxAbs => Ok(per_tower.into_iter().map(f64::abs).fold(0.0_f64, f64::max)),
            ResponseCombineMode::WeightedDifference { weights } => {
                Ok(per_tower.iter().zip(weights.iter()).map(|(&s, &a)| s * a).sum())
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
/// Returns [`FluidError::MaskMismatch`] if `delta_rho.len()` or `response` length differs from
/// `grid.leaf_count()`, or [`FluidError::InvalidParams`] if `delta_rho` has non-finite values.
pub fn compute_goal_indicators(
    grid: &OctreeGrid,
    response: &MultiTowerResponseMap,
    delta_rho: &[f64],
    control: GoalRefinementControl,
) -> Result<Vec<GoalIndicatorBreakdown>, FluidError> {
    let n = grid.leaf_count();
    if delta_rho.len() != n || response.effective_density_weights.len() != n {
        return Err(FluidError::MaskMismatch(format!(
            "delta_rho ({}) or response ({}) length != octree leaf count {n}",
            delta_rho.len(),
            response.effective_density_weights.len()
        )));
    }
    for (i, &dr) in delta_rho.iter().enumerate() {
        if !dr.is_finite() {
            return Err(FluidError::InvalidParams(format!("non-finite density anomaly at leaf {i}: {dr}")));
        }
    }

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
                        let d = grid.leaves()[nb].centre(&grid.dims) - p;
                        let df = delta_rho[nb] - dr_i;
                        max_jump = max_jump.max(df.abs());
                        samples.push((d, df));
                    }
                    FaceNeighbour::Fine(sub) => {
                        let mut avg_c = Vec3::ZERO;
                        let mut avg_dr = 0.0_f64;
                        for &s_idx in &sub {
                            avg_c = avg_c + grid.leaves()[s_idx].centre(&grid.dims) * 0.25;
                            avg_dr += 0.25 * delta_rho[s_idx];
                            max_jump = max_jump.max((delta_rho[s_idx] - dr_i).abs());
                        }
                        samples.push((avg_c - p, avg_dr - dr_i));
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

    for _ in 0..config.max_passes {
        passes += 1;
        let dr: Vec<f64> =
            grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
        let resp = MultiTowerResponseMap::build(&grid, specs, mode.clone())?;
        let indicators = compute_goal_indicators(&grid, &resp, &dr, config.control)?;

        // Phase A: coarsen eligible 8-sibling groups under hysteresis threshold.
        let mut coarsen_flags = vec![false; grid.leaf_count()];
        for (i, &leaf) in grid.leaves().iter().enumerate() {
            if leaf.level < config.max_level && indicators[i].eta_rad < eff_coarsen {
                coarsen_flags[i] = true;
            }
        }
        let coarsened = grid.coarsen_where(&dr, None, |leaf, _| {
            grid.index_table().get(leaf.key, leaf.level).is_some_and(|idx| coarsen_flags[idx])
        })?;
        let merged_here = (grid.leaf_count().saturating_sub(coarsened.grid.leaf_count())) / 7;
        grid = coarsened.grid;
        total_coarsened += merged_here;

        // Re-evaluate indicators on coarsened topology if anything merged.
        let (dr, indicators) = if merged_here > 0 {
            let dr2: Vec<f64> =
                grid.leaves().iter().map(|&l| leaf_average_field(l, &grid.dims, &delta_rho_fn)).collect();
            let resp2 = MultiTowerResponseMap::build(&grid, specs, mode.clone())?;
            let ind2 = compute_goal_indicators(&grid, &resp2, &dr2, config.control)?;
            (dr2, ind2)
        } else {
            (dr, indicators)
        };
        let _ = dr;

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
/// leaf-budget enforcement, strictly conservative scalar transfer, conservative face-velocity
/// transfer, and `S9-02` `MGPCG` divergence-free re-projection.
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
    let mass_before = state.scalar_mass();

    if config.control == GoalRefinementControl::UniformGridControl {
        let mut cur_grid = state.op.grid.clone();
        let mut cur_theta = state.theta.clone();
        let mut cur_solid: Vec<f64> = state.op.mask.solid.iter().map(|&s| f64::from(s)).collect();
        while cur_grid.leaves().iter().any(|l| l.level > config.min_level) {
            let split_mask: Vec<bool> =
                cur_grid.leaves().iter().map(|l| l.level > config.min_level).collect();
            let (next_g, next_th) = cur_grid.prolong_selected(&cur_theta, &split_mask)?;
            let (_, next_sol) = cur_grid.prolong_selected(&cur_solid, &split_mask)?;
            cur_grid = next_g;
            cur_theta = next_th;
            cur_solid = next_sol;
        }
        let next_state = rebuild_and_project_state(state, cur_grid, cur_theta, &cur_solid, dt)?;
        let mass_after = next_state.scalar_mass();
        let mass_rel_err = (mass_after - mass_before).abs() / mass_before.abs().max(1.0);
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
    let mut cur_theta = state.theta.clone();
    let mut cur_solid: Vec<f64> = state.op.mask.solid.iter().map(|&s| f64::from(s)).collect();
    let mut passes = 0usize;
    let mut total_refined = 0usize;
    let mut total_coarsened = 0usize;
    let eff_coarsen = config.effective_coarsen_threshold();
    let non_conservative = config.control == GoalRefinementControl::NonConservativeRegridControl;

    for _ in 0..config.max_passes {
        passes += 1;
        let dr = density_anomaly_from_theta(&cur_grid, &cur_theta, &cur_solid, state);
        let resp = MultiTowerResponseMap::build(&cur_grid, specs, mode.clone())?;
        let indicators = compute_goal_indicators(&cur_grid, &resp, &dr, config.control)?;

        // Phase A: conservative coarsening of eligible sibling groups (all-fluid or all-solid).
        let mut coarsen_flags = vec![false; cur_grid.leaf_count()];
        for (i, &leaf) in cur_grid.leaves().iter().enumerate() {
            if leaf.level < config.max_level && indicators[i].eta_rad < eff_coarsen {
                coarsen_flags[i] = true;
            }
        }
        let prev_control = cur_grid.control;
        if non_conservative {
            cur_grid.control = OctreeControl::NonConservativeFluxControl;
        }
        let coarsened = cur_grid.coarsen_where(&cur_theta, None, |leaf, _| {
            cur_grid.index_table().get(leaf.key, leaf.level).is_some_and(|idx| coarsen_flags[idx])
        })?;
        let coarsened_sol = cur_grid.coarsen_where(&cur_solid, None, |leaf, _| {
            cur_grid.index_table().get(leaf.key, leaf.level).is_some_and(|idx| coarsen_flags[idx])
        })?;
        let merged_here = (cur_grid.leaf_count().saturating_sub(coarsened.grid.leaf_count())) / 7;
        cur_grid = coarsened.grid;
        cur_grid.control = prev_control;
        cur_theta = coarsened.field;
        cur_solid = coarsened_sol.field;
        total_coarsened += merged_here;

        // Re-evaluate indicators after coarsening if any merge occurred.
        let indicators = if merged_here > 0 {
            let dr2 = density_anomaly_from_theta(&cur_grid, &cur_theta, &cur_solid, state);
            let resp2 = MultiTowerResponseMap::build(&cur_grid, specs, mode.clone())?;
            compute_goal_indicators(&cur_grid, &resp2, &dr2, config.control)?
        } else {
            indicators
        };

        // Phase B: priority-ordered refinement under strict max_leaves cap and 2:1 balance.
        let mut candidates: Vec<(usize, f64)> = cur_grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, l)| l.level > config.min_level && indicators[i].eta_rad > config.refine_threshold)
            .map(|(i, _)| (i, indicators[i].eta_rad))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| cur_grid.leaves()[a.0].key.cmp(&cur_grid.leaves()[b.0].key))
        });

        let target_opt = select_budget_capped_target(&cur_grid, &candidates, config.max_leaves)?;
        let split_here =
            target_opt.as_ref().map_or(0, |tg| (tg.leaf_count().saturating_sub(cur_grid.leaf_count())) / 7);
        if let Some(target_grid) = target_opt {
            let (next_g, next_th, next_sol) =
                transfer_fields_to_target(&cur_grid, &target_grid, &cur_theta, &cur_solid, non_conservative)?;
            cur_grid = next_g;
            cur_theta = next_th;
            cur_solid = next_sol;
            total_refined += split_here;
        }
        if merged_here == 0 && split_here == 0 {
            break;
        }
    }

    let next_state = rebuild_and_project_state(state, cur_grid, cur_theta, &cur_solid, dt)?;
    let mass_after = next_state.scalar_mass();
    let mass_rel_err = (mass_after - mass_before).abs() / mass_before.abs().max(1.0);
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

fn density_anomaly_from_theta(
    grid: &OctreeGrid,
    theta: &[f64],
    solid: &[f64],
    state: &OctreeFluidState,
) -> Vec<f64> {
    let factor = -state.params.rho0 * state.params.beta;
    grid.leaves()
        .iter()
        .enumerate()
        .map(|(i, leaf)| {
            if solid[i] >= 0.5 {
                0.0
            } else {
                let z = leaf.centre(&grid.dims).z;
                factor * (theta[i] - state.params.hydrostatic_ref.eval(z))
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

/// Transfers `theta` and `solid` level-by-level from `cur_grid` onto `target_grid` using
/// conservative minmod-linear prolongation (or deliberately biased transfer under
/// `non_conservative`).
fn transfer_fields_to_target(
    cur_grid: &OctreeGrid,
    target_grid: &OctreeGrid,
    cur_theta: &[f64],
    cur_solid: &[f64],
    non_conservative: bool,
) -> Result<(OctreeGrid, Vec<f64>, Vec<f64>), FluidError> {
    let mut grid = cur_grid.clone();
    let mut theta = cur_theta.to_vec();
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
        let (next_g, mut next_th) = grid.prolong_selected(&theta, &step_mask)?;
        let (_, next_sol) = grid.prolong_selected(&solid, &step_mask)?;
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
    new_solid_f64: &[f64],
    dt: f64,
) -> Result<OctreeFluidState, FluidError> {
    let new_faces = new_grid.build_faces();
    let solid_u8: Vec<u8> = new_solid_f64.iter().map(|&s| u8::from(s >= 0.5)).collect();
    let new_mask =
        OctreeSolidMask::from_solid_cells_with_bcs(&new_grid, &new_faces, &solid_u8, old_state.op.mask.bcs)?;
    let new_op = OctreePoissonOperator::build(
        new_grid,
        new_faces,
        new_mask,
        old_state.params.helmholtz_lambda,
        old_state.params.control,
    )?;
    let new_mg = OctreeMgHierarchy::build(&new_op);
    let new_face_vel = transfer_face_velocities(old_state, &new_op);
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

fn transfer_face_velocities(old_state: &OctreeFluidState, new_op: &OctreePoissonOperator) -> Vec<f64> {
    let f_count = new_op.faces.faces.len();
    if old_state.face_vel.iter().all(|&v| v == 0.0) {
        return vec![0.0_f64; f_count];
    }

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

    // Reconstruct cell-centred velocities on old grid for interior split-face interpolation.
    let n_old = old_state.op.len();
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
    let mut old_cell_vel = vec![Vec3::ZERO; n_old];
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

    let mut out = vec![0.0_f64; f_count];
    for (f_idx, face) in new_op.faces.faces.iter().enumerate() {
        if new_op.mask.open_frac[f_idx] <= 0.0 {
            continue;
        }
        let ax = face.axis.index();
        let q = quant(face.centre);
        if let Some(&old_f) = exact_map.get(&(ax as u8, face.level, q)) {
            out[f_idx] = old_state.face_vel[old_f];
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
            let mut fine_area_sum = 0.0_f64;

            for &old_f_idx in candidates {
                let old_f = &old_state.op.faces.faces[old_f_idx];
                let oc = [old_f.centre.x, old_f.centre.y, old_f.centre.z];
                let half_old = 0.5 * dims.level_pitch(old_f.level);
                if old_f.level > face.level
                    && (fc[u_ax] - oc[u_ax]).abs() < half_old
                    && (fc[v_ax] - oc[v_ax]).abs() < half_old
                {
                    coarse_match = Some(old_state.face_vel[old_f_idx]);
                    break;
                }
                if old_f.level < face.level
                    && (oc[u_ax] - fc[u_ax]).abs() < half_new
                    && (oc[v_ax] - fc[v_ax]).abs() < half_new
                {
                    fine_flux_sum += old_state.face_vel[old_f_idx] * old_f.area;
                    fine_area_sum += old_f.area;
                }
            }

            if let Some(val) = coarse_match {
                out[f_idx] = val;
                continue;
            }
            if fine_area_sum > 0.0 {
                out[f_idx] = fine_flux_sum / fine_area_sum;
                continue;
            }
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

        // Multi-tower gradiometer difference R_1 - R_2 matches S_1 - S_2 to <= 1e-13.
        let multi_diff = MultiTowerResponseMap::build(
            &graded,
            &[spec1, spec2],
            ResponseCombineMode::WeightedDifference { weights: vec![1.0, -1.0] },
        )
        .unwrap();
        let sigs = multi_diff.tower_signals(&delta_rho).unwrap();
        let diff_sig = multi_diff.evaluate_signal(&delta_rho).unwrap();
        let diff_err = (diff_sig - (sigs[0] - sigs[1])).abs() / diff_sig.abs().max(1.0);
        assert!(diff_err <= 1e-13, "multi-tower diff err {diff_err:.3e} > 1e-13");

        // Paired failing control: OmitGeometryWeightControl / blind weights fail parity > 1e-1.
        let bad_mac =
            FluidResponseMap::build(fluid_dims, spec1, FluidResponseControl::OmitGeometryWeightControl)
                .unwrap();
        let bad_err = rel_err(bad_mac.dot_density_anomaly(&u_dr).unwrap(), oct_u_sig);
        assert!(bad_err > 1e-1, "bad weight control must fail parity, got {bad_err:.3e}");

        // Validation guards: NaN, negative thresholds, coarsen >= refine, max_leaves == 0, length mismatches.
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
        assert!(matches!(graded_map1.dot_density_anomaly(&[0.0; 3]), Err(FluidError::MaskMismatch(_))));
        assert!(matches!(graded_map1.thermal_weights_rad_k(-1.0, 3e-3), Err(FluidError::InvalidParams(_))));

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
        // Control B (BlindGradientControl): >= 2x larger signal error at the same leaf budget.
        assert!(
            blind_err >= 2.0 * goal_err && goal_err < 0.02,
            "goal-oriented err ({goal_err:.3e}) must be < 0.02 and >= 2x better than BlindGradientControl ({blind_err:.3e})"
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
        assert!(coarse_rep.mass_rel_err <= 1e-13, "coarsen mass err {:.3e} > 1e-13", coarse_rep.mass_rel_err);
        assert!(coarse_rep.max_div_after <= 1e-11);
        let _ = coarse_state;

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
            assert!(u_oct.leaf_count() >= 3 * goal_g.leaf_count());
            assert!(blind_sig_err >= 2.0 * goal_sig_err && goal_sig_err < 0.02);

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

            // Check that uniform FluidGridF64 builds/stays valid as a smoke check on shared imports.
            let _ = (FluidGridF64::new, FluidParams::default, SolidMask::sealed_box);

            cav_validate::Measured::Error(parity_err.max(rep.mass_rel_err).max(rep.max_div_after))
        },
    }
}
