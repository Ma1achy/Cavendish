//! Full-density water gravitational readout, equations of state, PLIC-centroid dipole response
//! weights, and exact submerged-body displaced-volume cancellation (`TASK-S10-02`).
//!
//! Connects [`super::free_surface::ClsvofGrid`] and [`super::stamp::StampedField`] to Cavendish's
//! exact cuboid gravitational kernel ([`crate::voxel::kernel::cube_difference_paired`]) and
//! atom-interferometer forward model ([`crate::forward`]):
//! - [`WaterEos`]: constant, linear thermal expansion, CIPM-2001 (`Tanaka2001`), and custom
//!   density–temperature laws.
//! - [`WaterResponseWeights`]: precomputes `W_mass` (`rad/kg`) and `grad W_mass` (`rad/(kg*m)`)
//!   for single-pass, zero-allocation CLSVOF phase evaluation including sub-cell PLIC centroid
//!   dipole shifts.
//! - [`fill_water_cell_masses_into`] and [`fill_submerged_body_water_anomaly_into`]: zero-allocation
//!   cell-mass and factored Archimedes-anomaly writers (`((rho_b - rho_w) * phi_s + rho_w * (1 - phi_s) * (f - f_bg)) * h^3`).
//! - [`WaterGravitySource`] and [`MovingBallInWaterSource`]: [`Source`] implementations for exact
//!   `Reader::phase` evaluation of free-surface water and submerged moving bodies.

use super::free_surface::{ClsvofGrid, plic_liquid_centroid_offset};
use super::gravity::{FluidGravitySample, cube_field_over_g, sphere_sample};
use super::response::{
    FluidContributionMap, FluidResponseControl, FluidResponseMap, FluidResponseSpec, collect_flight_nodes,
    eval_cell_response,
};
use super::stamp::{BodyShape, StampControl, StampedBody, stamp_bodies};
use super::{FluidDims, FluidError};
use crate::Vec3;
use crate::constants::BIG_G;
use crate::forward::{Mass, Source};
use crate::time::Time;
use crate::voxel::kernel::{cube_difference_paired, cube_potential};

/// CIPM-2001 (`Tanaka et al.`, *Metrologia* 38, 301–309) air-free SMOW water equation of state
/// constants.
const TANAKA_A1: f64 = -3.983_035;
const TANAKA_A2: f64 = 301.797;
const TANAKA_A3: f64 = 522_528.9;
const TANAKA_A4: f64 = 69.348_81;
const TANAKA_A5: f64 = 999.974_950;

/// Liquid water density equation of state `rho_w(T)` in `kg/m^3` as a function of temperature `T`
/// in degrees Celsius (`°C`).
#[derive(Clone, Copy, Debug)]
pub enum WaterEos {
    /// Constant liquid density (`kg/m^3`, default `1000.0`).
    Constant(f64),
    /// Linearised thermal expansion around `(t_ref_c, rho_ref_kg_m3)`:
    /// `rho(T) = rho_ref_kg_m3 * (1 - beta_per_k * (T - t_ref_c))`.
    Linear {
        /// Reference density at `t_ref_c`, `kg/m^3`.
        rho_ref_kg_m3: f64,
        /// Reference temperature, `°C`.
        t_ref_c: f64,
        /// Volumetric thermal expansion coefficient `beta`, `1/K`.
        beta_per_k: f64,
    },
    /// CIPM-2001 (`Tanaka et al. 2001`) density of air-free water, peaking at `3.983035 °C` with
    /// `999.974950 kg/m^3`.
    Tanaka2001,
    /// User-supplied density law `fn(temp_c) -> rho_kg_m3`.
    Custom(fn(f64) -> f64),
}

impl Default for WaterEos {
    fn default() -> Self {
        Self::Constant(1000.0)
    }
}

impl PartialEq for WaterEos {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(a), Self::Constant(b)) => a == b,
            (
                Self::Linear { rho_ref_kg_m3: r1, t_ref_c: t1, beta_per_k: b1 },
                Self::Linear { rho_ref_kg_m3: r2, t_ref_c: t2, beta_per_k: b2 },
            ) => r1 == r2 && t1 == t2 && b1 == b2,
            (Self::Tanaka2001, Self::Tanaka2001) => true,
            (Self::Custom(f1), Self::Custom(f2)) => std::ptr::fn_addr_eq(*f1, *f2),
            _ => false,
        }
    }
}

impl WaterEos {
    /// Validates equation-of-state parameters.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if reference densities are non-positive or parameters
    /// are non-finite.
    pub fn validate(self) -> Result<(), FluidError> {
        match self {
            Self::Constant(rho) => {
                if !rho.is_finite() || rho <= 0.0 {
                    return Err(FluidError::InvalidParams(format!(
                        "WaterEos::Constant density must be positive and finite, got {rho}"
                    )));
                }
            }
            Self::Linear { rho_ref_kg_m3, t_ref_c, beta_per_k } => {
                if !rho_ref_kg_m3.is_finite()
                    || rho_ref_kg_m3 <= 0.0
                    || !t_ref_c.is_finite()
                    || !beta_per_k.is_finite()
                {
                    return Err(FluidError::InvalidParams(format!(
                        "WaterEos::Linear parameters must be finite with rho_ref > 0, got rho_ref={rho_ref_kg_m3}, t_ref={t_ref_c}, beta={beta_per_k}"
                    )));
                }
            }
            Self::Tanaka2001 | Self::Custom(_) => {}
        }
        Ok(())
    }

    /// Evaluates liquid water density (`kg/m^3`) at temperature `temp_c` (`°C`).
    #[must_use]
    pub fn density_kg_m3(self, temp_c: f64) -> f64 {
        match self {
            Self::Constant(rho) => rho,
            Self::Linear { rho_ref_kg_m3, t_ref_c, beta_per_k } => {
                rho_ref_kg_m3 * (1.0 - beta_per_k * (temp_c - t_ref_c))
            }
            Self::Tanaka2001 => {
                let dt1 = temp_c + TANAKA_A1;
                let num = dt1 * dt1 * (temp_c + TANAKA_A2);
                let den = TANAKA_A3 * (temp_c + TANAKA_A4);
                TANAKA_A5 * (1.0 - num / den)
            }
            Self::Custom(func) => func(temp_c),
        }
    }

    /// Representative isothermal temperature (`°C`) used when no temperature slice is supplied.
    #[must_use]
    pub const fn default_temp_c(self) -> f64 {
        match self {
            Self::Linear { t_ref_c, .. } => t_ref_c,
            Self::Constant(_) | Self::Tanaka2001 | Self::Custom(_) => 20.0,
        }
    }
}

/// Paired failing control-arm selector for full-density water gravity reads (`TASK-S10-02`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WaterGravityControl {
    /// Production full-density water gravity: exact `vol_frac`, PLIC fill & centroid dipole,
    /// displaced water volume, and exact submerged-body density cancellation.
    #[default]
    None,
    /// Deliberately broken control: omits the displaced water term (`-rho_w * phi_s`) when a rigid
    /// body is submerged in water.
    OmitDisplacedWaterControl,
    /// Deliberately broken control: replaces continuous fill fractions `f in [0, 1]` with binary
    /// cell-occupancy thresholding (`f > 0.5`).
    IgnoreFillFractionControl,
    /// Deliberately broken control: ignores cut-cell solid volume fractions `vol_frac = 1 - phi_s`,
    /// treating every non-solid cell (`solid == 0`) as `vol_frac = 1.0`.
    IgnoreSolidVolFracControl,
    /// Deliberately broken control: omits the full-density `rho_w * f` free-surface mass and
    /// surface-rise terms, keeping only Boussinesq thermal perturbations (`0` in isothermal water).
    BoussinesqOnlyControl,
    /// Deliberately broken control: omits the sub-cell PLIC centroid dipole offset `delta_x_l`,
    /// placing all cell mass at the geometric cell centre.
    MonopoleOnlyControl,
    /// Deliberately broken control: perturbs submerged body density by `+10%` (`1.10 * rho_body`),
    /// breaking neutral-buoyancy cancellation.
    BodyDensityPlus10PctControl,
}

/// Parameters governing full-density gravitational readout from a [`ClsvofGrid`].
#[derive(Clone, Debug, PartialEq)]
pub struct WaterGravityParams {
    /// Liquid water equation of state.
    pub eos: WaterEos,
    /// Optional ambient gas phase density `rho_g` (`kg/m^3`, `0.0` by default).
    pub rho_gas_kg_m3: f64,
    /// Optional background liquid fill field `f_bg` for differential reads (e.g. closed-tank
    /// surface rise or wave perturbation).
    pub background_fill: Option<Vec<f64>>,
    /// Control-arm selector (`WaterGravityControl::None` in production).
    pub control: WaterGravityControl,
}

impl Default for WaterGravityParams {
    fn default() -> Self {
        Self {
            eos: WaterEos::default(),
            rho_gas_kg_m3: 0.0,
            background_fill: None,
            control: WaterGravityControl::None,
        }
    }
}

impl WaterGravityParams {
    /// Validates parameters and optional background fill field against `cell_count` (when provided).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] or [`FluidError::MaskMismatch`] on invalid inputs.
    pub fn validate(&self, expected_cells: Option<usize>) -> Result<(), FluidError> {
        self.eos.validate()?;
        if !self.rho_gas_kg_m3.is_finite() || self.rho_gas_kg_m3 < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "rho_gas_kg_m3 must be non-negative and finite, got {}",
                self.rho_gas_kg_m3
            )));
        }
        if let Some(ref bg) = self.background_fill {
            if let Some(n) = expected_cells
                && bg.len() != n
            {
                return Err(FluidError::MaskMismatch(format!(
                    "background_fill length {} != expected cell count {n}",
                    bg.len()
                )));
            }
            if bg.iter().any(|&v| !v.is_finite()) {
                return Err(FluidError::InvalidParams("background_fill contains non-finite values".into()));
            }
        }
        Ok(())
    }
}

/// Tower gravitational response weights augmented with spatial mass-centroid gradients
/// `grad W_mass` (`rad/(kg*m)`) for sub-cell PLIC free-surface dipole readout (`TASK-S10-02`).
#[derive(Clone, Debug, PartialEq)]
pub struct WaterResponseWeights {
    /// Monopole per-cell response weights (`W_mass` in `rad/kg`, `W_rho` in `rad/(kg/m^3)`).
    pub base: FluidResponseMap,
    /// Spatial gradient `grad W_mass` at each cell centre (`rad/(kg*m)`), computed by centred
    /// finite difference with step `delta = 1e-3 * h`.
    pub grad_mass_weights_rad_kg_m: Vec<Vec3>,
}

impl WaterResponseWeights {
    /// Builds [`WaterResponseWeights`] on `dims` for `spec` under production [`FluidResponseControl::None`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn new(dims: FluidDims, spec: FluidResponseSpec) -> Result<Self, FluidError> {
        Self::build(dims, spec, FluidResponseControl::None)
    }

    /// Builds [`WaterResponseWeights`] on `dims` for `spec` and `control`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build(
        dims: FluidDims,
        spec: FluidResponseSpec,
        control: FluidResponseControl,
    ) -> Result<Self, FluidError> {
        Self::build_with_breaks(dims, spec, &[], control)
    }

    /// Builds [`WaterResponseWeights`] using explicit flight-time panel `breaks_s`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_with_breaks(
        dims: FluidDims,
        spec: FluidResponseSpec,
        breaks_s: &[f64],
        control: FluidResponseControl,
    ) -> Result<Self, FluidError> {
        let base = FluidResponseMap::build_with_breaks(dims, spec, breaks_s, control)?;
        let count = dims.cell_count();
        let mut grad_mass_weights_rad_kg_m = vec![Vec3::ZERO; count];

        if control == FluidResponseControl::OmitGeometryWeightControl {
            return Ok(Self { base, grad_mass_weights_rad_kg_m });
        }

        let nodes = collect_flight_nodes(&spec.instrument, breaks_s);
        let sign_mul = if control == FluidResponseControl::WrongSignControl { -1.0 } else { 1.0 };
        let use_point = control == FluidResponseControl::PointSingularControl;
        let delta = 1.0e-3 * dims.h;
        let inv_2d = 0.5 / delta;

        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.cell_idx(i, j, k);
                    let c = dims.cell_centre(i, j, k);
                    let gx = (eval_cell_response(
                        c + Vec3::X * delta,
                        dims.h,
                        spec.tower,
                        &spec.instrument,
                        spec.channel,
                        &nodes,
                        use_point,
                    ) - eval_cell_response(
                        c - Vec3::X * delta,
                        dims.h,
                        spec.tower,
                        &spec.instrument,
                        spec.channel,
                        &nodes,
                        use_point,
                    )) * inv_2d;
                    let gy = (eval_cell_response(
                        c + Vec3::Y * delta,
                        dims.h,
                        spec.tower,
                        &spec.instrument,
                        spec.channel,
                        &nodes,
                        use_point,
                    ) - eval_cell_response(
                        c - Vec3::Y * delta,
                        dims.h,
                        spec.tower,
                        &spec.instrument,
                        spec.channel,
                        &nodes,
                        use_point,
                    )) * inv_2d;
                    let gz = (eval_cell_response(
                        c + Vec3::Z * delta,
                        dims.h,
                        spec.tower,
                        &spec.instrument,
                        spec.channel,
                        &nodes,
                        use_point,
                    ) - eval_cell_response(
                        c - Vec3::Z * delta,
                        dims.h,
                        spec.tower,
                        &spec.instrument,
                        spec.channel,
                        &nodes,
                        use_point,
                    )) * inv_2d;
                    grad_mass_weights_rad_kg_m[idx] = Vec3::new(gx, gy, gz) * sign_mul;
                }
            }
        }

        Ok(Self { base, grad_mass_weights_rad_kg_m })
    }

    /// Evaluates the single-pass, zero-allocation interferometer phase (`rad`) of a [`ClsvofGrid`],
    /// skipping empty air cells (`f == 0` when `rho_gas == 0`) and skipping PLIC centroid
    /// calculations on bulk cells (`f <= 0 || f >= 1`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on invalid inputs.
    pub fn dot_clsvof(
        &self,
        grid: &ClsvofGrid,
        eos: WaterEos,
        theta_c: Option<&[f64]>,
        rho_gas_kg_m3: f64,
        control: WaterGravityControl,
    ) -> Result<f64, FluidError> {
        validate_clsvof_inputs(self.base.dims, grid, eos, theta_c, rho_gas_kg_m3)?;
        let abs_only = self.base.control == FluidResponseControl::AbsoluteContributionControl;
        let use_dipole = control != WaterGravityControl::MonopoleOnlyControl;
        let ref_rho = boussinesq_reference_density(eos, theta_c)?;
        let h = grid.dims.h;
        let h3 = h * h * h;
        let planes = grid.plic_planes();
        let default_t = eos.default_temp_c();

        let mut sum = 0.0_f64;
        for c in 0..grid.dims.cell_count() {
            let t = theta_c.map_or(default_t, |th| th[c]);
            let (mass, offset_m) =
                eval_clsvof_cell(grid, c, h, h3, planes, eos, t, ref_rho, rho_gas_kg_m3, None, control)?;
            if mass == 0.0 {
                continue;
            }
            let w_eff = if use_dipole && offset_m != Vec3::ZERO {
                self.base.mass_weights_rad_kg[c] + self.grad_mass_weights_rad_kg_m[c].dot(offset_m)
            } else {
                self.base.mass_weights_rad_kg[c]
            };
            let contrib = mass * w_eff;
            sum += if abs_only { contrib.abs() } else { contrib };
        }
        Ok(sum)
    }

    /// Builds signed per-cell [`FluidContributionMap`] from a [`ClsvofGrid`] with PLIC dipole shifts.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on invalid inputs.
    pub fn contribute_clsvof(
        &self,
        grid: &ClsvofGrid,
        eos: WaterEos,
        theta_c: Option<&[f64]>,
        rho_gas_kg_m3: f64,
        control: WaterGravityControl,
    ) -> Result<FluidContributionMap, FluidError> {
        validate_clsvof_inputs(self.base.dims, grid, eos, theta_c, rho_gas_kg_m3)?;
        let n_cells = grid.dims.cell_count();
        let mut cell_mass_kg = vec![0.0_f64; n_cells];
        let mut cell_phase_rad = vec![0.0_f64; n_cells];
        let abs_only = self.base.control == FluidResponseControl::AbsoluteContributionControl;
        let use_dipole = control != WaterGravityControl::MonopoleOnlyControl;
        let ref_rho = boussinesq_reference_density(eos, theta_c)?;
        let h = grid.dims.h;
        let h3 = h * h * h;
        let planes = grid.plic_planes();
        let default_t = eos.default_temp_c();

        let mut total_phase_rad = 0.0_f64;
        for c in 0..n_cells {
            let t = theta_c.map_or(default_t, |th| th[c]);
            let (mass, offset_m) =
                eval_clsvof_cell(grid, c, h, h3, planes, eos, t, ref_rho, rho_gas_kg_m3, None, control)?;
            if mass == 0.0 {
                continue;
            }
            let w_eff = if use_dipole && offset_m != Vec3::ZERO {
                self.base.mass_weights_rad_kg[c] + self.grad_mass_weights_rad_kg_m[c].dot(offset_m)
            } else {
                self.base.mass_weights_rad_kg[c]
            };
            let raw_c = mass * w_eff;
            let phase = if abs_only { raw_c.abs() } else { raw_c };
            cell_mass_kg[c] = mass;
            cell_phase_rad[c] = phase;
            total_phase_rad += phase;
        }

        Ok(FluidContributionMap {
            dims: self.base.dims,
            spec: self.base.spec,
            cell_mass_kg,
            cell_phase_rad,
            total_phase_rad,
            control: self.base.control,
        })
    }

    /// Zero-allocation dot product over precomputed cell masses (`kg`) and centroid offsets (`m`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] on length mismatch or [`FluidError::InvalidParams`] on
    /// non-finite values.
    pub fn dot_cell_masses_with_centroids(
        &self,
        cell_masses_kg: &[f64],
        centroid_offsets_m: &[Vec3],
        control: WaterGravityControl,
    ) -> Result<f64, FluidError> {
        let n = self.base.dims.cell_count();
        if cell_masses_kg.len() != n || centroid_offsets_m.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "buffer lengths ({}, {}) do not match grid cell count {n}",
                cell_masses_kg.len(),
                centroid_offsets_m.len()
            )));
        }
        let abs_only = self.base.control == FluidResponseControl::AbsoluteContributionControl;
        let use_dipole = control != WaterGravityControl::MonopoleOnlyControl;
        let mut sum = 0.0_f64;

        for c in 0..n {
            let m = cell_masses_kg[c];
            if !m.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite cell mass at {c}: {m}")));
            }
            if m == 0.0 {
                continue;
            }
            let off = centroid_offsets_m[c];
            if !off.x.is_finite() || !off.y.is_finite() || !off.z.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite centroid offset at {c}: {off:?}")));
            }
            let w_eff = if use_dipole && off != Vec3::ZERO {
                self.base.mass_weights_rad_kg[c] + self.grad_mass_weights_rad_kg_m[c].dot(off)
            } else {
                self.base.mass_weights_rad_kg[c]
            };
            let term = m * w_eff;
            sum += if abs_only { term.abs() } else { term };
        }
        Ok(sum)
    }

    /// Builds signed per-cell [`FluidContributionMap`] from precomputed cell masses (`kg`) and
    /// centroid offsets (`m`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] on length mismatch or [`FluidError::InvalidParams`] on
    /// non-finite values.
    pub fn contribute_cell_masses_with_centroids(
        &self,
        cell_masses_kg: &[f64],
        centroid_offsets_m: &[Vec3],
        control: WaterGravityControl,
    ) -> Result<FluidContributionMap, FluidError> {
        let n = self.base.dims.cell_count();
        if cell_masses_kg.len() != n || centroid_offsets_m.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "buffer lengths ({}, {}) do not match grid cell count {n}",
                cell_masses_kg.len(),
                centroid_offsets_m.len()
            )));
        }
        let abs_only = self.base.control == FluidResponseControl::AbsoluteContributionControl;
        let use_dipole = control != WaterGravityControl::MonopoleOnlyControl;
        let mut cell_mass_kg = Vec::with_capacity(n);
        let mut cell_phase_rad = Vec::with_capacity(n);
        let mut total_phase_rad = 0.0_f64;

        for c in 0..n {
            let m = cell_masses_kg[c];
            let off = centroid_offsets_m[c];
            if !m.is_finite() || !off.x.is_finite() || !off.y.is_finite() || !off.z.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite mass or offset at cell {c}")));
            }
            let w_eff = if m == 0.0 || !use_dipole || off == Vec3::ZERO {
                self.base.mass_weights_rad_kg[c]
            } else {
                self.base.mass_weights_rad_kg[c] + self.grad_mass_weights_rad_kg_m[c].dot(off)
            };
            let raw_c = m * w_eff;
            let phase = if abs_only { raw_c.abs() } else { raw_c };
            cell_mass_kg.push(m);
            cell_phase_rad.push(phase);
            total_phase_rad += phase;
        }

        Ok(FluidContributionMap {
            dims: self.base.dims,
            spec: self.base.spec,
            cell_mass_kg,
            cell_phase_rad,
            total_phase_rad,
            control: self.base.control,
        })
    }
}

/// Writes per-cell fluid masses (`kg`) and PLIC centroid offsets (`m`) from a [`ClsvofGrid`] into
/// pre-allocated buffers with zero heap allocation, returning total fluid mass (`kg`).
///
/// # Errors
/// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on invalid buffer sizes or
/// parameters.
pub fn fill_water_cell_masses_into(
    grid: &ClsvofGrid,
    theta_c: Option<&[f64]>,
    params: &WaterGravityParams,
    out_masses_kg: &mut [f64],
    out_offsets_m: &mut [Vec3],
) -> Result<f64, FluidError> {
    let n = grid.dims.cell_count();
    params.validate(Some(n))?;
    validate_clsvof_inputs(grid.dims, grid, params.eos, theta_c, params.rho_gas_kg_m3)?;
    if out_masses_kg.len() != n || out_offsets_m.len() != n {
        return Err(FluidError::MaskMismatch(format!(
            "output buffer lengths ({}, {}) do not match grid cell count {n}",
            out_masses_kg.len(),
            out_offsets_m.len()
        )));
    }
    let ref_rho = boussinesq_reference_density(params.eos, theta_c)?;
    let h = grid.dims.h;
    let h3 = h * h * h;
    let planes = grid.plic_planes();
    let default_t = params.eos.default_temp_c();
    let bg_slice = params.background_fill.as_deref();
    let mut total_mass_kg = 0.0_f64;

    for c in 0..n {
        let t = theta_c.map_or(default_t, |th| th[c]);
        let bg = bg_slice.map(|s| s[c]);
        let (mass, offset) = eval_clsvof_cell(
            grid,
            c,
            h,
            h3,
            planes,
            params.eos,
            t,
            ref_rho,
            params.rho_gas_kg_m3,
            bg,
            params.control,
        )?;
        out_masses_kg[c] = mass;
        out_offsets_m[c] = offset;
        total_mass_kg += mass;
    }
    Ok(total_mass_kg)
}

/// Writes exact factored submerged-body water gravitational mass anomalies (`kg`) into a
/// pre-allocated slice `out_anomaly_kg` with zero heap allocation, returning total anomaly mass:
///
/// `dm_c = ((rho_b - rho_w) * phi_s + rho_w * (1 - phi_s) * (f - f_bg)) * h^3`.
///
/// When `rho_b == rho_w` and `f == f_bg == 1.0`, every cell evaluates to exact `0.0`.
///
/// # Errors
/// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on invalid buffer lengths
/// or non-finite inputs.
#[allow(clippy::too_many_arguments)]
pub fn fill_submerged_body_water_anomaly_into(
    dims: FluidDims,
    solid_frac: &[f64],
    fill: &[f64],
    bg_fill: Option<&[f64]>,
    rho_body_kg_m3: f64,
    rho_water_kg_m3: f64,
    control: WaterGravityControl,
    out_anomaly_kg: &mut [f64],
) -> Result<f64, FluidError> {
    let n = dims.cell_count();
    if solid_frac.len() != n || fill.len() != n || out_anomaly_kg.len() != n {
        return Err(FluidError::MaskMismatch(format!(
            "buffer lengths ({}, {}, {}) do not match grid cell count {n}",
            solid_frac.len(),
            fill.len(),
            out_anomaly_kg.len()
        )));
    }
    if let Some(bg) = bg_fill
        && bg.len() != n
    {
        return Err(FluidError::MaskMismatch(format!(
            "bg_fill length {} does not match grid cell count {n}",
            bg.len()
        )));
    }
    if !rho_body_kg_m3.is_finite()
        || rho_body_kg_m3 < 0.0
        || !rho_water_kg_m3.is_finite()
        || rho_water_kg_m3 < 0.0
    {
        return Err(FluidError::InvalidParams(format!(
            "densities must be non-negative and finite, got rho_body={rho_body_kg_m3}, rho_water={rho_water_kg_m3}"
        )));
    }

    let h3 = dims.h * dims.h * dims.h;
    let rho_b = if control == WaterGravityControl::BodyDensityPlus10PctControl {
        1.10 * rho_body_kg_m3
    } else {
        rho_body_kg_m3
    };
    let snap_fill = control == WaterGravityControl::IgnoreFillFractionControl;
    let mut total_anomaly_kg = 0.0_f64;

    for c in 0..n {
        let phi_s = solid_frac[c];
        let f_raw = fill[c];
        if !phi_s.is_finite() || !f_raw.is_finite() {
            return Err(FluidError::InvalidParams(format!(
                "non-finite solid_frac or fill at cell {c}: phi_s={phi_s}, fill={f_raw}"
            )));
        }
        let f = if snap_fill { if f_raw > 0.5 { 1.0 } else { 0.0 } } else { f_raw };
        let f_bg_raw = bg_fill.map_or(1.0, |bg| bg[c]);
        if !f_bg_raw.is_finite() {
            return Err(FluidError::InvalidParams(format!("non-finite bg_fill at cell {c}: {f_bg_raw}")));
        }
        let f_bg = if snap_fill { if f_bg_raw > 0.5 { 1.0 } else { 0.0 } } else { f_bg_raw };
        let one_minus_phi =
            if control == WaterGravityControl::IgnoreSolidVolFracControl { 1.0 } else { 1.0 - phi_s };
        let body_term = match control {
            WaterGravityControl::OmitDisplacedWaterControl => rho_b * phi_s,
            _ => (rho_b - rho_water_kg_m3) * phi_s,
        };
        let surface_term = match control {
            WaterGravityControl::BoussinesqOnlyControl => 0.0,
            _ => rho_water_kg_m3 * one_minus_phi * (f - f_bg),
        };
        let dm = (body_term + surface_term) * h3;
        out_anomaly_kg[c] = dm;
        total_anomaly_kg += dm;
    }

    Ok(total_anomaly_kg)
}

/// Exact cuboid gravitational [`Source`] constructed from a [`ClsvofGrid`] (with PLIC-shifted
/// cell centres) or from a submerged rigid-body water anomaly field (`TASK-S10-02`).
#[derive(Clone, Debug, PartialEq)]
pub struct WaterGravitySource {
    /// Grid dimensions and cell pitch `h`.
    pub dims: FluidDims,
    cells: Vec<(Vec3, f64)>,
    cell_indices: Vec<usize>,
    /// Integrated active gravitational mass (or mass anomaly), `kg`.
    pub total_mass_kg: f64,
    /// Control arm recorded when building this source.
    pub control: WaterGravityControl,
}

impl WaterGravitySource {
    /// Builds a [`WaterGravitySource`] from a [`ClsvofGrid`], evaluating PLIC centroid shifts on
    /// mixed cells (`0 < fill < 1`).
    ///
    /// # Errors
    /// Returns [`FluidError`] if parameter validation fails or buffer dimensions mismatch.
    pub fn from_clsvof(
        grid: &ClsvofGrid,
        theta_c: Option<&[f64]>,
        params: &WaterGravityParams,
    ) -> Result<Self, FluidError> {
        let n = grid.dims.cell_count();
        params.validate(Some(n))?;
        validate_clsvof_inputs(grid.dims, grid, params.eos, theta_c, params.rho_gas_kg_m3)?;
        let ref_rho = boussinesq_reference_density(params.eos, theta_c)?;
        let h = grid.dims.h;
        let h3 = h * h * h;
        let planes = grid.plic_planes();
        let default_t = params.eos.default_temp_c();
        let bg_slice = params.background_fill.as_deref();

        let mut cells = Vec::new();
        let mut cell_indices = Vec::new();
        let mut total_mass_kg = 0.0_f64;

        for k in 0..grid.dims.nz {
            for j in 0..grid.dims.ny {
                for i in 0..grid.dims.nx {
                    let c = grid.dims.cell_idx(i, j, k);
                    let t = theta_c.map_or(default_t, |th| th[c]);
                    let bg = bg_slice.map(|s| s[c]);
                    let (mass, offset) = eval_clsvof_cell(
                        grid,
                        c,
                        h,
                        h3,
                        planes,
                        params.eos,
                        t,
                        ref_rho,
                        params.rho_gas_kg_m3,
                        bg,
                        params.control,
                    )?;
                    if mass != 0.0 {
                        cells.push((grid.dims.cell_centre(i, j, k) + offset, mass));
                        cell_indices.push(c);
                        total_mass_kg += mass;
                    }
                }
            }
        }

        Ok(Self { dims: grid.dims, cells, cell_indices, total_mass_kg, control: params.control })
    }

    /// Builds a [`WaterGravitySource`] from a submerged rigid-body water anomaly field using the
    /// exact factored form `((rho_b - rho_w) * phi_s + rho_w * (1 - phi_s) * (f - f_bg)) * h^3`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if buffer lengths mismatch or any density/fraction is invalid.
    pub fn from_submerged_body_grid(
        dims: FluidDims,
        solid_frac: &[f64],
        fill: &[f64],
        bg_fill: Option<&[f64]>,
        rho_body_kg_m3: f64,
        rho_water_kg_m3: f64,
        control: WaterGravityControl,
    ) -> Result<Self, FluidError> {
        let mut anomalies = vec![0.0_f64; dims.cell_count()];
        let total_mass_kg = fill_submerged_body_water_anomaly_into(
            dims,
            solid_frac,
            fill,
            bg_fill,
            rho_body_kg_m3,
            rho_water_kg_m3,
            control,
            &mut anomalies,
        )?;
        let zero_offsets = vec![Vec3::ZERO; dims.cell_count()];
        let mut src = Self::from_cell_masses_and_offsets(dims, &anomalies, &zero_offsets, control)?;
        src.total_mass_kg = total_mass_kg;
        Ok(src)
    }

    /// Builds a [`WaterGravitySource`] from explicit cell masses (`kg`) and world-space centroid
    /// offsets (`m`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] or [`FluidError::InvalidParams`] on invalid inputs.
    pub fn from_cell_masses_and_offsets(
        dims: FluidDims,
        cell_masses_kg: &[f64],
        centroid_offsets_m: &[Vec3],
        control: WaterGravityControl,
    ) -> Result<Self, FluidError> {
        let n = dims.cell_count();
        if cell_masses_kg.len() != n || centroid_offsets_m.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "buffer lengths ({}, {}) do not match grid cell count {n}",
                cell_masses_kg.len(),
                centroid_offsets_m.len()
            )));
        }
        let use_dipole = control != WaterGravityControl::MonopoleOnlyControl;
        let mut cells = Vec::new();
        let mut cell_indices = Vec::new();
        let mut total_mass_kg = 0.0_f64;

        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let c = dims.cell_idx(i, j, k);
                    let m = cell_masses_kg[c];
                    let off = centroid_offsets_m[c];
                    if !m.is_finite() || !off.x.is_finite() || !off.y.is_finite() || !off.z.is_finite() {
                        return Err(FluidError::InvalidParams(format!(
                            "non-finite mass or offset at cell {c}"
                        )));
                    }
                    if m != 0.0 {
                        let pos = if use_dipole {
                            dims.cell_centre(i, j, k) + off
                        } else {
                            dims.cell_centre(i, j, k)
                        };
                        cells.push((pos, m));
                        cell_indices.push(c);
                        total_mass_kg += m;
                    }
                }
            }
        }
        Ok(Self { dims, cells, cell_indices, total_mass_kg, control })
    }

    /// Number of active non-zero cells evaluated by this source.
    #[must_use]
    pub fn active_cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Active `(position_m, mass_kg)` cells.
    #[must_use]
    pub fn cells(&self) -> &[(Vec3, f64)] {
        &self.cells
    }

    /// Linear cell indices matching [`Self::cells`].
    #[must_use]
    pub fn active_cell_indices(&self) -> &[usize] {
        &self.cell_indices
    }

    /// Evaluates gravitational potential `V` (`J/kg`) at `point`.
    #[must_use]
    pub fn potential(&self, point: Vec3) -> f64 {
        let side = self.dims.h;
        let sum_over_g: f64 =
            self.cells.iter().map(|&(centre, mass)| cube_potential(mass, side, point - centre)).sum();
        BIG_G * sum_over_g
    }

    /// Evaluates gravitational acceleration `g = -grad V` (`m/s^2`) at `point`.
    #[must_use]
    pub fn acceleration(&self, point: Vec3) -> Vec3 {
        self.sample(point).accel_m_s2
    }

    /// Evaluates diagonal gravity-gradient tensor `[T_xx, T_yy, T_zz]` (`s^-2`) at `point`.
    #[must_use]
    pub fn gradient_diag(&self, point: Vec3) -> Vec3 {
        self.sample(point).gradient_diag_s2
    }

    /// Evaluates vertical gravity gradient `T_zz` (`s^-2`) at `point`.
    #[must_use]
    pub fn gradient_zz(&self, point: Vec3) -> f64 {
        self.sample(point).gradient_diag_s2.z
    }

    /// Evaluates gravitational potential, acceleration, and diagonal gradient tensor at `point`.
    #[must_use]
    pub fn sample(&self, point: Vec3) -> FluidGravitySample {
        let side = self.dims.h;
        let mut v_over_g = 0.0_f64;
        let mut g_over_g = Vec3::ZERO;
        let mut t_over_g = Vec3::ZERO;
        for &(centre, mass) in &self.cells {
            let (v, g, t) = cube_field_over_g(mass, side, point - centre);
            v_over_g += v;
            g_over_g = g_over_g + g;
            t_over_g = t_over_g + t;
        }
        FluidGravitySample {
            potential_j_kg: BIG_G * v_over_g,
            accel_m_s2: g_over_g * BIG_G,
            gradient_diag_s2: t_over_g * BIG_G,
        }
    }
}

impl Source for WaterGravitySource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _: Time) -> [f64; 2] {
        let gap = lower - upper;
        if gap == 0.0 || self.cells.is_empty() {
            return [0.0; 2];
        }
        let side = self.dims.h;
        let mut sums = [0.0_f64; 2];
        for &(centre, mass) in &self.cells {
            let at = centre - tower;
            let below = [heights[0] + lower - at.z, heights[1] + lower - at.z];
            let above = [heights[0] + upper - at.z, heights[1] + upper - at.z];
            let [d0, d1] = cube_difference_paired(mass, side, [-at.x, -at.y], below, above, gap);
            sums[0] += d0;
            sums[1] += d1;
        }
        sums
    }
}

/// Moving rigid sphere in full-density water (`Path 2` oracle), combining the analytic bare
/// [`Mass`] source (`rho_body * V_sphere`) with the fluid grid's displaced-water mass
/// (`-rho_water * phi_s * h^3`), analogous to [`super::gravity::MovingBallGridSource`].
#[derive(Clone, Debug, PartialEq)]
pub struct MovingBallInWaterSource {
    /// Grid dimensions onto which the moving sphere is stamped.
    pub dims: FluidDims,
    /// Sphere geometry, initial centre at `reference_time`, velocity, and bulk density.
    pub body: StampedBody,
    /// Sphere radius, metres.
    pub radius: f64,
    /// Ambient water density `rho_water`, `kg/m^3`.
    pub rho_water_kg_m3: f64,
    /// Reference time at which `centre == body.centre`.
    pub reference_time: Time,
    /// Control-arm selector.
    pub control: WaterGravityControl,
}

impl MovingBallInWaterSource {
    /// Constructs and validates a [`MovingBallInWaterSource`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `body` is not a valid [`BodyShape::Sphere`] or
    /// `rho_water_kg_m3` is invalid.
    pub fn new(
        dims: FluidDims,
        body: StampedBody,
        rho_water_kg_m3: f64,
        reference_time: impl Into<Time>,
        control: WaterGravityControl,
    ) -> Result<Self, FluidError> {
        body.validate()?;
        let radius = match body.shape {
            BodyShape::Sphere { radius } => radius,
            _ => {
                return Err(FluidError::InvalidParams(
                    "MovingBallInWaterSource requires BodyShape::Sphere".into(),
                ));
            }
        };
        if !rho_water_kg_m3.is_finite() || rho_water_kg_m3 < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "rho_water_kg_m3 must be non-negative and finite, got {rho_water_kg_m3}"
            )));
        }
        Ok(Self { dims, body, radius, rho_water_kg_m3, reference_time: reference_time.into(), control })
    }

    /// World-space sphere centre at `time`.
    #[must_use]
    pub fn centre_at(&self, time: Time) -> Vec3 {
        self.body.centre + self.body.velocity * time.since(self.reference_time)
    }

    /// Effective body density (`kg/m^3`), accounting for [`WaterGravityControl::BodyDensityPlus10PctControl`].
    #[must_use]
    pub fn effective_body_density_kg_m3(&self) -> f64 {
        if self.control == WaterGravityControl::BodyDensityPlus10PctControl {
            1.10 * self.body.density_kg_m3
        } else {
            self.body.density_kg_m3
        }
    }

    /// Analytic bare sphere mass (`kg`).
    #[must_use]
    pub fn effective_bare_mass_kg(&self) -> f64 {
        self.effective_body_density_kg_m3() * self.body.shape.analytic_volume()
    }

    /// Stamps the moving sphere at `time` and returns the grid displaced-water [`WaterGravitySource`].
    ///
    /// # Errors
    /// Returns [`FluidError`] if body stamping fails.
    pub fn displaced_water_grid_at(&self, time: Time) -> Result<WaterGravitySource, FluidError> {
        let mut body_t = self.body;
        body_t.centre = self.centre_at(time);
        let stamped = stamp_bodies(self.dims, &[body_t], StampControl::None)?;
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        let masses: Vec<f64> = match self.control {
            WaterGravityControl::OmitDisplacedWaterControl => vec![0.0; self.dims.cell_count()],
            WaterGravityControl::IgnoreSolidVolFracControl => stamped
                .mask
                .solid
                .iter()
                .map(|&s| if s != 0 { -self.rho_water_kg_m3 * h3 } else { 0.0 })
                .collect(),
            _ => stamped.solid_frac.iter().map(|&phi_s| -self.rho_water_kg_m3 * phi_s * h3).collect(),
        };
        let zero_offsets = vec![Vec3::ZERO; self.dims.cell_count()];
        WaterGravitySource::from_cell_masses_and_offsets(self.dims, &masses, &zero_offsets, self.control)
    }

    /// Instantaneous total (analytic bare sphere + grid displaced-water) gravitational sample at
    /// `point` and `time`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if stamping fails.
    pub fn sample(&self, point: Vec3, time: Time) -> Result<FluidGravitySample, FluidError> {
        let centre = self.centre_at(time);
        let bare = sphere_sample(self.effective_bare_mass_kg(), self.radius, point - centre);
        if self.control == WaterGravityControl::OmitDisplacedWaterControl {
            return Ok(bare);
        }
        let water_grid = self.displaced_water_grid_at(time)?;
        Ok(bare + water_grid.sample(point))
    }

    fn bare_mass_source(&self) -> Mass<impl Fn(Time) -> Vec3 + Sync + '_> {
        Mass {
            mass: self.effective_bare_mass_kg(),
            radius: self.radius,
            position: |t| self.centre_at(t),
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        }
    }
}

impl Source for MovingBallInWaterSource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let bare_diff = self.bare_mass_source().difference(tower, heights, lower, upper, time);
        if self.control == WaterGravityControl::OmitDisplacedWaterControl {
            return bare_diff;
        }
        let Ok(water_grid) = self.displaced_water_grid_at(time) else {
            return [f64::NAN; 2];
        };
        let water_diff = water_grid.difference(tower, heights, lower, upper, time);
        [bare_diff[0] + water_diff[0], bare_diff[1] + water_diff[1]]
    }
}

fn validate_clsvof_inputs(
    expected_dims: FluidDims,
    grid: &ClsvofGrid,
    eos: WaterEos,
    theta_c: Option<&[f64]>,
    rho_gas_kg_m3: f64,
) -> Result<(), FluidError> {
    if grid.dims != expected_dims {
        return Err(FluidError::MaskMismatch("ClsvofGrid dimensions do not match target FluidDims".into()));
    }
    eos.validate()?;
    if !rho_gas_kg_m3.is_finite() || rho_gas_kg_m3 < 0.0 {
        return Err(FluidError::InvalidParams(format!(
            "rho_gas_kg_m3 must be non-negative and finite, got {rho_gas_kg_m3}"
        )));
    }
    if let Some(th) = theta_c {
        if th.len() != expected_dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "theta_c length {} does not match grid cell count {}",
                th.len(),
                expected_dims.cell_count()
            )));
        }
        if th.iter().any(|&v| !v.is_finite()) {
            return Err(FluidError::InvalidParams("theta_c contains non-finite temperatures".into()));
        }
    }
    Ok(())
}

fn boussinesq_reference_density(eos: WaterEos, theta_c: Option<&[f64]>) -> Result<f64, FluidError> {
    let ref_t = match theta_c {
        Some(th) if !th.is_empty() => th.iter().copied().sum::<f64>() / (th.len() as f64),
        _ => eos.default_temp_c(),
    };
    let ref_rho = eos.density_kg_m3(ref_t);
    if !ref_rho.is_finite() {
        return Err(FluidError::InvalidParams("EOS produced non-finite reference density".into()));
    }
    Ok(ref_rho)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_clsvof_cell(
    grid: &ClsvofGrid,
    c: usize,
    h: f64,
    h3: f64,
    planes: &[Option<super::free_surface::PlicPlane>],
    eos: WaterEos,
    temp_c: f64,
    ref_density_kg_m3: f64,
    rho_gas_kg_m3: f64,
    bg_fill: Option<f64>,
    control: WaterGravityControl,
) -> Result<(f64, Vec3), FluidError> {
    let vf = if control == WaterGravityControl::IgnoreSolidVolFracControl {
        if grid.mask.solid[c] == 0 { 1.0 } else { 0.0 }
    } else {
        grid.mask.vol_frac[c]
    };
    if vf <= 0.0 {
        return Ok((0.0, Vec3::ZERO));
    }

    if control == WaterGravityControl::BoussinesqOnlyControl {
        let rho_liq = eos.density_kg_m3(temp_c);
        if !rho_liq.is_finite() {
            return Err(FluidError::InvalidParams(format!("non-finite EOS density at cell {c}: {rho_liq}")));
        }
        return Ok(((rho_liq - ref_density_kg_m3) * vf * h3, Vec3::ZERO));
    }

    let f_raw = grid.fill[c];
    let f = if control == WaterGravityControl::IgnoreFillFractionControl {
        if f_raw > 0.5 { 1.0 } else { 0.0 }
    } else {
        f_raw
    };

    if f <= 0.0 && rho_gas_kg_m3 == 0.0 && bg_fill.is_none() {
        return Ok((0.0, Vec3::ZERO));
    }

    let rho_liq = eos.density_kg_m3(temp_c);
    if !rho_liq.is_finite() || rho_liq < 0.0 {
        return Err(FluidError::InvalidParams(format!(
            "EOS density must be non-negative and finite, got {rho_liq}"
        )));
    }

    if let Some(bg_raw) = bg_fill {
        let bg = if control == WaterGravityControl::IgnoreFillFractionControl {
            if bg_raw > 0.5 { 1.0 } else { 0.0 }
        } else {
            bg_raw
        };
        let df = f - bg;
        let mass = (rho_liq - rho_gas_kg_m3) * df * vf * h3;
        return Ok((mass, Vec3::ZERO));
    }

    let mass = (rho_liq * f + rho_gas_kg_m3 * (1.0 - f)) * vf * h3;
    if control == WaterGravityControl::MonopoleOnlyControl
        || control == WaterGravityControl::IgnoreFillFractionControl
        || f <= 0.0
        || f >= 1.0
    {
        return Ok((mass, Vec3::ZERO));
    }

    let offset_m = if let Some(plane) = planes[c] {
        let unit_off = plic_liquid_centroid_offset(plane.normal, plane.alpha);
        let scale = if rho_gas_kg_m3 == 0.0 || mass == 0.0 {
            1.0
        } else {
            ((rho_liq - rho_gas_kg_m3) * f * vf * h3) / mass
        };
        unit_off * (h * scale)
    } else {
        Vec3::ZERO
    };
    Ok((mass, offset_m))
}
