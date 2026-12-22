//! Tower gravitational response maps and signed cell contribution maps (`TASK-S8-03`).
//!
//! Bridges uniform staggered MAC fluid grids ([`MacGrid`], [`FluidGravityGrid`], [`StampedField`])
//! and time-sampled fluid frame series ([`FluidFrameSeries`]) to Cavendish's exact cuboid
//! gravitational kernel ([`crate::voxel::kernel::cube_difference_paired`]) and atom-interferometer
//! forward model ([`crate::forward`]):
//!
//! - [`FluidResponseMap`]: precomputes exact per-cell gravitational sensitivity weights
//!   `W_mass[i]` (`rad/kg`), `W_rho[i] = h^3 * W_mass[i]` (`rad/(kg/m^3)`), and thermal sensitivity
//!   `W_theta[i] = -rho_0 * beta * h^3 * W_mass[i]` (`rad/K`) for a tower and [`Instrument`].
//! - [`FluidContributionMap`]: multiplies cell anomaly mass `m_i = delta_rho_i * h^3` by
//!   `W_mass[i]` to produce signed per-cell phase contributions `c_i = m_i * W_mass[i]` (`rad`)
//!   satisfying `sum_i c_i == Phi_fluid` to machine precision (`< 1e-12` relative).
//! - [`ContributionSummary`]: spatial contribution breakdowns (positive/negative/absolute sums,
//!   top-`K` contributing cells, cumulative capture fraction, and arbitrary mask/box subtotals).
//! - [`TemporalResponseMap`] & [`FluidFrameSeries`]: precomputes the spatio-temporal response
//!   tensor `W[j][i]` (`reference/design/physics.md` §4.3) for linearly interpolated fluid frames
//!   and produces both per-cell and per-frame phase contributions over a shot's `2T` flight.
//! - [`FluidResponseControl`]: paired failing control arms (`RC1`–`RC6`).

use std::ops::Range;

use super::gravity::FluidGravityGrid;
use super::stamp::StampedField;
use super::{FluidDims, FluidError, FluidScalar, MacGrid};
use crate::Vec3;
use crate::forward::{Channel, Instrument, Reader, Reading, Source};
use crate::time::Time;
use crate::voxel::kernel::cube_difference_paired;

/// Paired failing control-arm selector for fluid response and contribution maps (`TASK-S8-03`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FluidResponseControl {
    /// Production exact cuboid kernel + flight quadrature + signed per-cell contributions.
    #[default]
    None,
    /// `RC1`/`RC2` failing control: uses a naive singular point-mass `1/r` potential difference
    /// instead of the finite cuboid kernel `cube_difference_paired`, diverging on near-arm cells.
    PointSingularControl,
    /// `RC1`/`RC2`/`RC4` failing control: replaces cuboid/volume response weights with `1.0`.
    OmitGeometryWeightControl,
    /// `RC2`/`RC3`/`RC4` failing control: negates response weights (`-W_t`), flipping phase sign.
    WrongSignControl,
    /// `RC2` failing control: sums `|c_i|` instead of signed `c_i`, breaking cancellation & conservation.
    AbsoluteContributionControl,
}

/// Tower and interferometer specification for which a fluid response map is built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidResponseSpec {
    /// Zero-based tower index in the array (informational / viewer selection).
    pub tower_index: usize,
    /// Tower base position in world coordinates, metres (`x` east, `y` north, `z` up).
    pub tower: Vec3,
    /// Atom-interferometer instrument geometry, quadrature, and sign convention.
    pub instrument: Instrument,
    /// Output channel (`Gradiometer`, `Lower`, or `Upper`).
    pub channel: Channel,
}

impl FluidResponseSpec {
    /// Constructs and validates a [`FluidResponseSpec`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `tower` or `instrument` parameters are non-finite
    /// or non-physical.
    pub fn new(
        tower_index: usize,
        tower: Vec3,
        instrument: Instrument,
        channel: Channel,
    ) -> Result<Self, FluidError> {
        let spec = Self { tower_index, tower, instrument, channel };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates finiteness and positive instrument scales.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] on invalid tower coordinates or instrument fields.
    pub fn validate(&self) -> Result<(), FluidError> {
        if !self.tower.x.is_finite() || !self.tower.y.is_finite() || !self.tower.z.is_finite() {
            return Err(FluidError::InvalidParams(format!(
                "tower position must be finite, got {:?}",
                self.tower
            )));
        }
        if !self.instrument.half_sequence.is_finite() || self.instrument.half_sequence <= 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "instrument half_sequence must be positive and finite, got {}",
                self.instrument.half_sequence
            )));
        }
        if !self.instrument.ifo_separation.is_finite() {
            return Err(FluidError::InvalidParams(format!(
                "instrument ifo_separation must be finite, got {}",
                self.instrument.ifo_separation
            )));
        }
        let scale = self.instrument.phase_scale();
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "instrument phase_scale must be positive and finite, got {scale}"
            )));
        }
        Ok(())
    }
}

/// Instantaneous tower gravitational response map over a uniform 3D fluid grid (`TASK-S8-03`).
///
/// Stores per-cell sensitivity weights `W_mass[i]` (`rad/kg`) and `W_rho[i] = h^3 * W_mass[i]`
/// (`rad/(kg/m^3)`) computed via Cavendish's exact cuboid difference kernel and the tower's
/// flight-integral quadrature.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidResponseMap {
    /// Fluid grid dimensions and cell pitch `h`.
    pub dims: FluidDims,
    /// Tower and instrument specification.
    pub spec: FluidResponseSpec,
    /// Per-cell mass sensitivity `W_mass[i]` in `rad/kg` (length `dims.cell_count()`).
    pub mass_weights_rad_kg: Vec<f64>,
    /// Per-cell density-anomaly sensitivity `W_rho[i] = h^3 * W_mass[i]` in `rad/(kg/m^3)`.
    pub density_weights_rad_per_kg_m3: Vec<f64>,
    /// Control arm used to construct this response map.
    pub control: FluidResponseControl,
}

impl FluidResponseMap {
    /// Builds an instantaneous tower response map on `dims` for `spec`.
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

    /// Builds an instantaneous tower response map using explicit flight-time panel `breaks_s`
    /// (seconds after launch), matching the exact quadrature panels of [`TemporalResponseMap`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `spec` is invalid.
    pub fn build_with_breaks(
        dims: FluidDims,
        spec: FluidResponseSpec,
        breaks_s: &[f64],
        control: FluidResponseControl,
    ) -> Result<Self, FluidError> {
        spec.validate()?;
        let count = dims.cell_count();
        let mut mass_weights_rad_kg = vec![0.0_f64; count];
        let mut density_weights_rad_per_kg_m3 = vec![0.0_f64; count];

        if control == FluidResponseControl::OmitGeometryWeightControl {
            mass_weights_rad_kg.fill(1.0);
            density_weights_rad_per_kg_m3.fill(1.0);
            return Ok(Self { dims, spec, mass_weights_rad_kg, density_weights_rad_per_kg_m3, control });
        }

        let nodes = collect_flight_nodes(&spec.instrument, breaks_s);
        let h3 = dims.h * dims.h * dims.h;
        let sign_mul = if control == FluidResponseControl::WrongSignControl { -1.0 } else { 1.0 };
        let use_point = control == FluidResponseControl::PointSingularControl;

        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.cell_idx(i, j, k);
                    let centre = dims.cell_centre(i, j, k);
                    let w_mass = sign_mul
                        * eval_cell_response(
                            centre,
                            dims.h,
                            spec.tower,
                            &spec.instrument,
                            spec.channel,
                            &nodes,
                            use_point,
                        );
                    mass_weights_rad_kg[idx] = w_mass;
                    density_weights_rad_per_kg_m3[idx] = w_mass * h3;
                }
            }
        }

        Ok(Self { dims, spec, mass_weights_rad_kg, density_weights_rad_per_kg_m3, control })
    }

    /// Returns the mass sensitivity `W_mass(i, j, k)` (`rad/kg`) at cell `(i, j, k)`.
    #[must_use]
    pub fn cell_mass_weight(&self, i: usize, j: usize, k: usize) -> f64 {
        self.mass_weights_rad_kg[self.dims.cell_idx(i, j, k)]
    }

    /// Returns the density-anomaly sensitivity `W_rho(i, j, k)` (`rad/(kg/m^3)`) at cell `(i, j, k)`.
    #[must_use]
    pub fn cell_density_weight(&self, i: usize, j: usize, k: usize) -> f64 {
        self.density_weights_rad_per_kg_m3[self.dims.cell_idx(i, j, k)]
    }

    /// Per-cell thermal sensitivity `W_theta[i] = -rho_0 * beta * W_rho[i]` (`rad/K`) for
    /// Boussinesq fluid parameters (`rho0` in `kg/m^3`, `beta` in `1/K`).
    #[must_use]
    pub fn thermal_weights_rad_k(&self, rho0: f64, beta: f64) -> Vec<f64> {
        let factor = -rho0 * beta;
        self.density_weights_rad_per_kg_m3.iter().map(|&w| factor * w).collect()
    }

    /// Single-precision mass sensitivity vector (`rad/kg`) for GPU dot-product parity.
    #[must_use]
    pub fn mass_weights_f32(&self) -> Vec<f32> {
        self.mass_weights_rad_kg.iter().map(|&w| w as f32).collect()
    }

    /// Single-precision CPU twin dot product `sum_i (w_i as f32) * m_i` (`rad`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `cell_masses_kg.len() != dims.cell_count()`.
    pub fn dot_mass_f32(&self, cell_masses_kg: &[f32]) -> Result<f32, FluidError> {
        if cell_masses_kg.len() != self.dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "cell_masses_kg length {} does not match grid cell count {}",
                cell_masses_kg.len(),
                self.dims.cell_count()
            )));
        }
        let abs_only = self.control == FluidResponseControl::AbsoluteContributionControl;
        let mut sum = 0.0_f32;
        for (&w, &m) in self.mass_weights_rad_kg.iter().zip(cell_masses_kg.iter()) {
            let term = (w as f32) * m;
            sum += if abs_only { term.abs() } else { term };
        }
        Ok(sum)
    }

    /// Evaluates the response dot product `sum_i W_mass[i] * m_i` (`rad`) from cell masses (`kg`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `cell_masses_kg.len() != dims.cell_count()`, or
    /// [`FluidError::InvalidParams`] if any mass entry is non-finite.
    pub fn dot_mass(&self, cell_masses_kg: &[f64]) -> Result<f64, FluidError> {
        if cell_masses_kg.len() != self.dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "cell_masses_kg length {} does not match grid cell count {}",
                cell_masses_kg.len(),
                self.dims.cell_count()
            )));
        }
        let abs_only = self.control == FluidResponseControl::AbsoluteContributionControl;
        let mut sum = 0.0_f64;
        for (&w, &m) in self.mass_weights_rad_kg.iter().zip(cell_masses_kg.iter()) {
            if !m.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite cell mass {m}")));
            }
            let c = w * m;
            sum += if abs_only { c.abs() } else { c };
        }
        Ok(sum)
    }

    /// Evaluates the response dot product `sum_i W_rho[i] * delta_rho_i` (`rad`) from cell density
    /// anomalies (`kg/m^3`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `delta_rho.len() != dims.cell_count()`, or
    /// [`FluidError::InvalidParams`] if any density entry is non-finite.
    pub fn dot_density_anomaly(&self, delta_rho: &[f64]) -> Result<f64, FluidError> {
        if delta_rho.len() != self.dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "delta_rho length {} does not match grid cell count {}",
                delta_rho.len(),
                self.dims.cell_count()
            )));
        }
        let abs_only = self.control == FluidResponseControl::AbsoluteContributionControl;
        let mut sum = 0.0_f64;
        for (&w, &dr) in self.density_weights_rad_per_kg_m3.iter().zip(delta_rho.iter()) {
            if !dr.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite density anomaly {dr}")));
            }
            let c = w * dr;
            sum += if abs_only { c.abs() } else { c };
        }
        Ok(sum)
    }

    /// Builds the signed per-cell [`FluidContributionMap`] from a raw `delta_rho` (`kg/m^3`) buffer.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `delta_rho.len() != dims.cell_count()`, or
    /// [`FluidError::InvalidParams`] if any entry is non-finite.
    pub fn contribute_density_anomaly(&self, delta_rho: &[f64]) -> Result<FluidContributionMap, FluidError> {
        if delta_rho.len() != self.dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "delta_rho length {} does not match grid cell count {}",
                delta_rho.len(),
                self.dims.cell_count()
            )));
        }
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        let omit_vol = self.control == FluidResponseControl::OmitGeometryWeightControl;
        let abs_only = self.control == FluidResponseControl::AbsoluteContributionControl;

        let mut cell_mass_kg = Vec::with_capacity(delta_rho.len());
        let mut cell_phase_rad = Vec::with_capacity(delta_rho.len());
        let mut total_phase_rad = 0.0_f64;

        for (&dr, &w_mass) in delta_rho.iter().zip(self.mass_weights_rad_kg.iter()) {
            if !dr.is_finite() {
                return Err(FluidError::InvalidParams(format!("non-finite density anomaly {dr}")));
            }
            let m = if omit_vol { dr } else { dr * h3 };
            let raw_c = m * w_mass;
            let c = if abs_only { raw_c.abs() } else { raw_c };
            cell_mass_kg.push(m);
            cell_phase_rad.push(c);
            total_phase_rad += c;
        }

        Ok(FluidContributionMap {
            dims: self.dims,
            spec: self.spec,
            cell_mass_kg,
            cell_phase_rad,
            total_phase_rad,
            control: self.control,
        })
    }

    /// Builds the signed per-cell [`FluidContributionMap`] from a [`MacGrid`] and optional
    /// [`StampedField`].
    ///
    /// When `stamped` is `Some`, uses [`MacGrid::displaced_air_density_anomaly`]; when `None`,
    /// uses `-rho0 * beta * theta * vol_frac` over `grid.mask`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `grid.dims != self.dims` or `stamped.dims != self.dims`,
    /// or [`FluidError::InvalidParams`] on non-finite cell entries.
    pub fn contribute_mac_grid<T: FluidScalar>(
        &self,
        grid: &MacGrid<T>,
        stamped: Option<&StampedField>,
    ) -> Result<FluidContributionMap, FluidError> {
        if grid.dims != self.dims {
            return Err(FluidError::MaskMismatch("MacGrid dimensions do not match FluidResponseMap".into()));
        }
        let delta_rho: Vec<f64> = if let Some(st) = stamped {
            if st.dims != self.dims {
                return Err(FluidError::MaskMismatch(
                    "StampedField dimensions do not match FluidResponseMap".into(),
                ));
            }
            grid.displaced_air_density_anomaly(st)
        } else {
            let rho0 = grid.params.rho0;
            let beta = grid.params.beta;
            grid.mask
                .vol_frac
                .iter()
                .zip(grid.theta.iter())
                .map(|(&vf, &th)| -rho0 * beta * th.to_f64() * vf)
                .collect()
        };
        self.contribute_density_anomaly(&delta_rho)
    }

    /// Builds the signed per-cell [`FluidContributionMap`] directly from a [`FluidGravityGrid`].
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `gravity_grid.dims != self.dims`.
    pub fn contribute_gravity_grid(
        &self,
        gravity_grid: &FluidGravityGrid,
    ) -> Result<FluidContributionMap, FluidError> {
        if gravity_grid.dims != self.dims {
            return Err(FluidError::MaskMismatch(
                "FluidGravityGrid dimensions do not match FluidResponseMap".into(),
            ));
        }
        let count = self.dims.cell_count();
        let mut cell_mass_kg = vec![0.0_f64; count];
        let mut cell_phase_rad = vec![0.0_f64; count];
        let mut total_phase_rad = 0.0_f64;
        let abs_only = self.control == FluidResponseControl::AbsoluteContributionControl;

        for (&idx, &(_, mass)) in gravity_grid.active_cell_indices().iter().zip(gravity_grid.cells().iter()) {
            let raw_c = mass * self.mass_weights_rad_kg[idx];
            let c = if abs_only { raw_c.abs() } else { raw_c };
            cell_mass_kg[idx] = mass;
            cell_phase_rad[idx] = c;
            total_phase_rad += c;
        }

        Ok(FluidContributionMap {
            dims: self.dims,
            spec: self.spec,
            cell_mass_kg,
            cell_phase_rad,
            total_phase_rad,
            control: self.control,
        })
    }
}

/// One cell's contribution record for top-`K` spatial attribution summaries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellContribution {
    /// Linear cell index `dims.cell_idx(i, j, k)`.
    pub idx: usize,
    /// Grid coordinate `i` along `+x`.
    pub i: usize,
    /// Grid coordinate `j` along `+y`.
    pub j: usize,
    /// Grid coordinate `k` along `+z`.
    pub k: usize,
    /// Cell centre in world coordinates, metres.
    pub centre: Vec3,
    /// Cell anomaly mass `delta_rho * h^3`, kg.
    pub cell_mass_kg: f64,
    /// Tower gravitational sensitivity `W_mass` at this cell, `rad/kg`.
    pub weight_rad_kg: f64,
    /// Signed phase contribution `c_i`, radians.
    pub phase_rad: f64,
    /// Absolute phase contribution `|c_i|`, radians.
    pub abs_phase_rad: f64,
}

/// Spatial summary of signed per-cell phase contributions ("what this tower hears from where").
#[derive(Clone, Debug, PartialEq)]
pub struct ContributionSummary {
    /// Total net signed phase `sum_i c_i`, radians.
    pub total_phase_rad: f64,
    /// Sum of positive cell contributions `sum_{c_i > 0} c_i`, radians.
    pub positive_sum_rad: f64,
    /// Sum of negative cell contributions `sum_{c_i < 0} c_i`, radians.
    pub negative_sum_rad: f64,
    /// Sum of absolute cell contributions `sum_i |c_i|`, radians.
    pub abs_sum_rad: f64,
    /// Number of cells with non-zero phase contribution (`|c_i| > 0`).
    pub active_cell_count: usize,
    /// Single cell with maximum `|c_i|`, if any.
    pub max_abs_cell: Option<CellContribution>,
    /// Top-`K` contributing cells sorted descending by `|c_i|`.
    pub top_cells: Vec<CellContribution>,
    /// Fraction of total `abs_sum_rad` captured by `top_cells` (`0.0..=1.0`).
    pub top_cells_abs_fraction: f64,
    /// Net signed sum of `top_cells`, radians.
    pub top_cells_signed_sum_rad: f64,
}

/// Signed per-cell phase contribution map `c_i` (`rad`) for one tower and fluid snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidContributionMap {
    /// Fluid grid dimensions.
    pub dims: FluidDims,
    /// Tower and instrument specification.
    pub spec: FluidResponseSpec,
    /// Cell anomaly mass `m_i = delta_rho_i * h^3`, kg (length `dims.cell_count()`).
    pub cell_mass_kg: Vec<f64>,
    /// Signed phase contribution `c_i = m_i * W_mass[i]`, radians (length `dims.cell_count()`).
    pub cell_phase_rad: Vec<f64>,
    /// Total net phase `sum_i c_i`, radians.
    pub total_phase_rad: f64,
    /// Control arm used when generating this map.
    pub control: FluidResponseControl,
}

impl FluidContributionMap {
    /// Signed contribution (`rad`) at cell `(i, j, k)`.
    #[must_use]
    pub fn cell_phase(&self, i: usize, j: usize, k: usize) -> f64 {
        self.cell_phase_rad[self.dims.cell_idx(i, j, k)]
    }

    /// Computes a [`ContributionSummary`] including the top `top_k` cells ranked by `|c_i|`.
    #[must_use]
    pub fn summary(&self, top_k: usize) -> ContributionSummary {
        summarize_cell_contributions(self.dims, &self.cell_mass_kg, &self.cell_phase_rad, top_k)
    }

    /// Returns the top `top_k` cells sorted descending by `|c_i|`.
    #[must_use]
    pub fn top_contributors(&self, top_k: usize) -> Vec<CellContribution> {
        self.summary(top_k).top_cells
    }

    /// Sums signed cell contributions over an arbitrary boolean cell mask (`mask.len() == cell_count`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `mask.len() != self.dims.cell_count()`.
    pub fn region_sum(&self, mask: &[bool]) -> Result<f64, FluidError> {
        if mask.len() != self.dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "mask length {} does not match grid cell count {}",
                mask.len(),
                self.dims.cell_count()
            )));
        }
        Ok(self.cell_phase_rad.iter().zip(mask.iter()).filter(|(_, m)| **m).map(|(&c, _)| c).sum())
    }

    /// Sums signed cell contributions over an axis-aligned index box `i_range x j_range x k_range`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if any range bound exceeds the grid dimensions.
    pub fn box_sum(
        &self,
        i_range: Range<usize>,
        j_range: Range<usize>,
        k_range: Range<usize>,
    ) -> Result<f64, FluidError> {
        if i_range.end > self.dims.nx || j_range.end > self.dims.ny || k_range.end > self.dims.nz {
            return Err(FluidError::InvalidDims(format!(
                "box_sum range {:?} x {:?} x {:?} exceeds grid {} x {} x {}",
                i_range, j_range, k_range, self.dims.nx, self.dims.ny, self.dims.nz
            )));
        }
        let mut sum = 0.0_f64;
        for k in k_range {
            for j in j_range.clone() {
                for i in i_range.clone() {
                    sum += self.cell_phase_rad[self.dims.cell_idx(i, j, k)];
                }
            }
        }
        Ok(sum)
    }

    /// Forms the linear combination `alpha * a + beta * b` for superposition verification.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `a` and `b` differ in grid dimensions, response spec,
    /// or control, or [`FluidError::InvalidParams`] if `alpha`/`beta` are non-finite.
    pub fn linear_combine(a: &Self, alpha: f64, b: &Self, beta: f64) -> Result<Self, FluidError> {
        if a.dims != b.dims {
            return Err(FluidError::MaskMismatch("FluidContributionMap dimensions do not match".into()));
        }
        if a.spec != b.spec {
            return Err(FluidError::MaskMismatch("FluidContributionMap response specs do not match".into()));
        }
        if a.control != b.control {
            return Err(FluidError::MaskMismatch("FluidContributionMap controls do not match".into()));
        }
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(FluidError::InvalidParams("linear_combine coefficients must be finite".into()));
        }
        let mut cell_mass_kg = Vec::with_capacity(a.cell_mass_kg.len());
        let mut cell_phase_rad = Vec::with_capacity(a.cell_phase_rad.len());
        let mut total_phase_rad = 0.0_f64;
        for idx in 0..a.cell_phase_rad.len() {
            let m = alpha * a.cell_mass_kg[idx] + beta * b.cell_mass_kg[idx];
            let c = alpha * a.cell_phase_rad[idx] + beta * b.cell_phase_rad[idx];
            cell_mass_kg.push(m);
            cell_phase_rad.push(c);
            total_phase_rad += c;
        }
        Ok(Self {
            dims: a.dims,
            spec: a.spec,
            cell_mass_kg,
            cell_phase_rad,
            total_phase_rad,
            control: a.control,
        })
    }
}

/// Time-sampled sequence of uniform fluid density-anomaly frames (`kg/m^3`), linearly interpolated
/// in time and implementing [`Source`] as the reference path for temporal response verification.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidFrameSeries {
    /// Grid dimensions and cell pitch `h`.
    pub dims: FluidDims,
    /// Scene time of frame `0`.
    pub t_start: Time,
    /// Uniform interval between consecutive frames, seconds (`> 0`).
    pub frame_dt: f64,
    /// Density anomaly `delta_rho` (`kg/m^3`) per frame, each of length `dims.cell_count()`.
    pub frames_delta_rho: Vec<Vec<f64>>,
}

impl FluidFrameSeries {
    /// Validates and constructs a [`FluidFrameSeries`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `frame_dt <= 0`, `frames_delta_rho` is empty, or
    /// any density value is non-finite, or [`FluidError::MaskMismatch`] if any frame length differs
    /// from `dims.cell_count()`.
    pub fn new(
        dims: FluidDims,
        t_start: impl Into<Time>,
        frame_dt: f64,
        frames_delta_rho: Vec<Vec<f64>>,
    ) -> Result<Self, FluidError> {
        if !frame_dt.is_finite() || frame_dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "frame_dt must be positive and finite, got {frame_dt}"
            )));
        }
        if frames_delta_rho.is_empty() {
            return Err(FluidError::InvalidParams("FluidFrameSeries requires at least one frame".into()));
        }
        let n_cells = dims.cell_count();
        for (f_idx, frame) in frames_delta_rho.iter().enumerate() {
            if frame.len() != n_cells {
                return Err(FluidError::MaskMismatch(format!(
                    "frame {f_idx} length {} does not match cell count {n_cells}",
                    frame.len()
                )));
            }
            if frame.iter().any(|v| !v.is_finite()) {
                return Err(FluidError::InvalidParams(format!("frame {f_idx} contains non-finite values")));
            }
        }
        Ok(Self { dims, t_start: t_start.into(), frame_dt, frames_delta_rho })
    }

    /// Number of stored frames.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames_delta_rho.len()
    }

    /// Scene time of frame `k`.
    #[must_use]
    pub fn frame_time(&self, k: usize) -> Time {
        self.t_start.add_exact(k as f64 * self.frame_dt)
    }

    /// Linearly interpolated `(k0, k1, alpha)` frame blend weights at scene `time`.
    #[must_use]
    pub fn interp_bracket(&self, time: Time) -> (usize, usize, f64) {
        let n = self.frames_delta_rho.len();
        if n <= 1 {
            return (0, 0, 0.0);
        }
        let u = (time.since(self.t_start) / self.frame_dt).clamp(0.0, (n - 1) as f64);
        let k0 = (u.floor() as usize).min(n - 2);
        let alpha = (u - k0 as f64).clamp(0.0, 1.0);
        (k0, k0 + 1, alpha)
    }

    /// Evaluates the interpolated cell masses (`kg`) at scene `time`.
    #[must_use]
    pub fn masses_at(&self, time: Time) -> Vec<f64> {
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        let (k0, k1, alpha) = self.interp_bracket(time);
        let f0 = &self.frames_delta_rho[k0];
        let f1 = &self.frames_delta_rho[k1];
        f0.iter().zip(f1.iter()).map(|(&a, &b)| ((1.0 - alpha) * a + alpha * b) * h3).collect()
    }
}

impl Source for FluidFrameSeries {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let gap = lower - upper;
        if gap == 0.0 {
            return [0.0; 2];
        }
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        let side = self.dims.h;
        let (k0, k1, alpha) = self.interp_bracket(time);
        let f0 = &self.frames_delta_rho[k0];
        let f1 = &self.frames_delta_rho[k1];
        let mut sums = [0.0_f64; 2];
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let idx = self.dims.cell_idx(i, j, k);
                    let mass = ((1.0 - alpha) * f0[idx] + alpha * f1[idx]) * h3;
                    if mass == 0.0 {
                        continue;
                    }
                    let at = self.dims.cell_centre(i, j, k) - tower;
                    let below = [heights[0] + lower - at.z, heights[1] + lower - at.z];
                    let above = [heights[0] + upper - at.z, heights[1] + upper - at.z];
                    let [d0, d1] = cube_difference_paired(mass, side, [-at.x, -at.y], below, above, gap);
                    sums[0] += d0;
                    sums[1] += d1;
                }
            }
        }
        sums
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        for k in 0..self.frames_delta_rho.len() {
            let tk = self.frame_time(k);
            if tk > from && tk < to {
                out.push(tk);
            }
        }
    }
}

/// Spatio-temporal tower gravitational response matrix `W[j][i]` (`rad/kg`,
/// `reference/design/physics.md` §4.3) over the frames touched by one shot's `[t_readout - 2T, t_readout]` flight.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalResponseMap {
    /// Grid dimensions.
    pub dims: FluidDims,
    /// Tower and instrument specification.
    pub spec: FluidResponseSpec,
    /// Series frame origin time.
    pub t_start: Time,
    /// Uniform frame interval, seconds.
    pub frame_dt: f64,
    /// Shot readout time.
    pub readout: Time,
    /// First frame index `k0` touched by the flight.
    pub first_frame: usize,
    /// Number of consecutive frames `M` spanned by the flight.
    pub frame_count: usize,
    /// Fractional frame phase `(t_launch - t_start) / frame_dt - k0` in `[0, 1)`.
    pub flight_phase_offset: f64,
    /// Response weights `W[j][i]` (`rad/kg`) for relative frame `j in 0..frame_count` and cell `i`.
    pub frame_weights_rad_kg: Vec<Vec<f64>>,
    /// Control arm used when building this temporal response tensor.
    pub control: FluidResponseControl,
}

impl TemporalResponseMap {
    /// Precomputes the temporal response tensor `W[j][i]` for a shot at `readout` over a
    /// `FluidFrameSeries` starting at `t_start` with `total_frames` frames spaced by `frame_dt`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if parameters are invalid or `total_frames == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        dims: FluidDims,
        spec: FluidResponseSpec,
        t_start: impl Into<Time>,
        frame_dt: f64,
        readout: impl Into<Time>,
        total_frames: usize,
        control: FluidResponseControl,
    ) -> Result<Self, FluidError> {
        spec.validate()?;
        if !frame_dt.is_finite() || frame_dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "frame_dt must be positive and finite, got {frame_dt}"
            )));
        }
        if total_frames == 0 {
            return Err(FluidError::InvalidParams("total_frames must be >= 1".into()));
        }
        let t_start = t_start.into();
        let readout = readout.into();
        let two_t = spec.instrument.flight_time();
        let launch = readout.add_exact(-two_t);

        let bracket = |t: Time| -> (usize, usize, f64) {
            if total_frames <= 1 {
                return (0, 0, 0.0);
            }
            let u = (t.since(t_start) / frame_dt).clamp(0.0, (total_frames - 1) as f64);
            let k0 = (u.floor() as usize).min(total_frames - 2);
            let alpha = (u - k0 as f64).clamp(0.0, 1.0);
            (k0, k0 + 1, alpha)
        };

        let (first_frame, _, flight_phase_offset) = bracket(launch);
        let (_, last_k1, _) = bracket(readout);
        let frame_count = (last_k1 - first_frame) + 1;

        let mut breaks = Vec::new();
        for k in 0..total_frames {
            let tk = t_start.add_exact(k as f64 * frame_dt);
            if tk > launch && tk < readout {
                breaks.push(tk.since(launch));
            }
        }
        let nodes = collect_flight_nodes(&spec.instrument, &breaks);
        let node_brackets: Vec<(usize, usize, f64)> =
            nodes.iter().map(|&(tau, _, _, _)| bracket(launch.add_exact(tau))).collect();

        let n_cells = dims.cell_count();
        let mut frame_weights_rad_kg = vec![vec![0.0_f64; n_cells]; frame_count];
        let sign_mul = if control == FluidResponseControl::WrongSignControl { -1.0 } else { 1.0 };
        let use_point = control == FluidResponseControl::PointSingularControl;
        let omit_geom = control == FluidResponseControl::OmitGeometryWeightControl;

        if omit_geom {
            let total_w: f64 = nodes.iter().map(|n| n.1).sum::<f64>().max(1.0);
            for (&(_, weight, _, _), &(k0, k1, alpha)) in nodes.iter().zip(node_brackets.iter()) {
                let w_norm = weight / total_w;
                let j0 = k0 - first_frame;
                let j1 = k1 - first_frame;
                for i in 0..n_cells {
                    frame_weights_rad_kg[j0][i] += w_norm * (1.0 - alpha);
                    frame_weights_rad_kg[j1][i] += w_norm * alpha;
                }
            }
            return Ok(Self {
                dims,
                spec,
                t_start,
                frame_dt,
                readout,
                first_frame,
                frame_count,
                flight_phase_offset,
                frame_weights_rad_kg,
                control,
            });
        }

        let heights = [0.0, spec.instrument.ifo_separation];
        let scale = spec.instrument.phase_scale();

        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.cell_idx(i, j, k);
                    let at = dims.cell_centre(i, j, k) - spec.tower;
                    for (&(_, weight, lower, upper), &(k0, k1, alpha)) in
                        nodes.iter().zip(node_brackets.iter())
                    {
                        let d = eval_node_difference(at, dims.h, heights, lower, upper, use_point);
                        let ch = Reading { lower: scale * d[0], upper: scale * d[1] }
                            .channel(spec.channel, spec.instrument.sign);
                        let val = sign_mul * weight * ch;
                        let j0 = k0 - first_frame;
                        let j1 = k1 - first_frame;
                        frame_weights_rad_kg[j0][idx] += (1.0 - alpha) * val;
                        frame_weights_rad_kg[j1][idx] += alpha * val;
                    }
                }
            }
        }

        Ok(Self {
            dims,
            spec,
            t_start,
            frame_dt,
            readout,
            first_frame,
            frame_count,
            flight_phase_offset,
            frame_weights_rad_kg,
            control,
        })
    }

    /// Flight-time frame boundary breaks (seconds after launch) used when integrating this temporal
    /// response tensor.
    #[must_use]
    pub fn flight_breaks_s(&self) -> Vec<f64> {
        let launch = self.readout.add_exact(-self.spec.instrument.flight_time());
        let mut breaks = Vec::new();
        for j in 0..self.frame_count {
            let tk = self.t_start.add_exact((self.first_frame + j) as f64 * self.frame_dt);
            if tk > launch && tk < self.readout {
                breaks.push(tk.since(launch));
            }
        }
        breaks
    }

    /// Sums `W[j][i]` across all relative frames `j`, which equals the instantaneous response
    /// `FluidResponseMap::mass_weights_rad_kg` by partition of unity.
    #[must_use]
    pub fn sum_over_frames(&self) -> Vec<f64> {
        let n_cells = self.dims.cell_count();
        let mut out = vec![0.0_f64; n_cells];
        for row in &self.frame_weights_rad_kg {
            for (dst, &w) in out.iter_mut().zip(row.iter()) {
                *dst += w;
            }
        }
        out
    }

    /// Evaluates the temporal response dot product over `series`, producing both per-cell and
    /// per-frame phase contributions over `[t_readout - 2T, t_readout]`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `series` dimensions, timing (`t_start`, `frame_dt`),
    /// or frame span do not match.
    pub fn evaluate_series(&self, series: &FluidFrameSeries) -> Result<TemporalContributionMap, FluidError> {
        if series.dims != self.dims {
            return Err(FluidError::MaskMismatch(
                "FluidFrameSeries dimensions do not match TemporalResponseMap".into(),
            ));
        }
        let t_scale = self
            .frame_dt
            .abs()
            .max(self.t_start.since(Time::ZERO).abs())
            .max(series.t_start.since(Time::ZERO).abs())
            .max(1.0);
        let t_diff = series.t_start.since(self.t_start).abs();
        if t_diff > 1.0e-12 * t_scale {
            return Err(FluidError::MaskMismatch(format!(
                "FluidFrameSeries t_start differs from TemporalResponseMap by {t_diff:.3e} s"
            )));
        }
        let dt_scale = self.frame_dt.abs().max(series.frame_dt.abs()).max(1.0e-12);
        let dt_diff = (series.frame_dt - self.frame_dt).abs();
        if dt_diff > 1.0e-12 * dt_scale {
            return Err(FluidError::MaskMismatch(format!(
                "FluidFrameSeries frame_dt ({}) differs from TemporalResponseMap ({})",
                series.frame_dt, self.frame_dt
            )));
        }
        if self.first_frame + self.frame_count > series.frame_count() {
            return Err(FluidError::MaskMismatch(format!(
                "TemporalResponseMap needs frames {}..{}, series has {}",
                self.first_frame,
                self.first_frame + self.frame_count,
                series.frame_count()
            )));
        }
        let n_cells = self.dims.cell_count();
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        let omit_vol = self.control == FluidResponseControl::OmitGeometryWeightControl;
        let abs_only = self.control == FluidResponseControl::AbsoluteContributionControl;

        let mut per_cell_phase_rad = vec![0.0_f64; n_cells];
        let mut per_frame_phase_rad = Vec::with_capacity(self.frame_count);
        let mut total_phase_rad = 0.0_f64;

        for j in 0..self.frame_count {
            let abs_frame = self.first_frame + j;
            let t_frame = series.frame_time(abs_frame);
            let frame_dr = &series.frames_delta_rho[abs_frame];
            let weights = &self.frame_weights_rad_kg[j];
            let mut frame_sum = 0.0_f64;
            for i in 0..n_cells {
                let m = if omit_vol { frame_dr[i] } else { frame_dr[i] * h3 };
                let raw_c = weights[i] * m;
                let c = if abs_only { raw_c.abs() } else { raw_c };
                per_cell_phase_rad[i] += c;
                frame_sum += c;
            }
            per_frame_phase_rad.push((abs_frame, t_frame, frame_sum));
            total_phase_rad += frame_sum;
        }

        Ok(TemporalContributionMap {
            dims: self.dims,
            spec: self.spec,
            readout: self.readout,
            first_frame: self.first_frame,
            total_phase_rad,
            per_cell_phase_rad,
            per_frame_phase_rad,
            control: self.control,
        })
    }
}

/// Flight-integrated spatial and temporal phase contribution breakdown for a [`FluidFrameSeries`].
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalContributionMap {
    /// Grid dimensions.
    pub dims: FluidDims,
    /// Tower and instrument specification.
    pub spec: FluidResponseSpec,
    /// Shot readout time.
    pub readout: Time,
    /// First frame index touched by the flight.
    pub first_frame: usize,
    /// Total net phase `sum_i c_i == sum_j c^(j)`, radians.
    pub total_phase_rad: f64,
    /// Per-cell flight-integrated contribution `c_i = sum_j W[j][i] * m[k0 + j][i]`, radians.
    pub per_cell_phase_rad: Vec<f64>,
    /// Per-frame contribution `(frame_idx, frame_time, sum_i W[j][i] * m[k0 + j][i])`, radians.
    pub per_frame_phase_rad: Vec<(usize, Time, f64)>,
    /// Control arm.
    pub control: FluidResponseControl,
}

impl TemporalContributionMap {
    /// Computes spatial [`ContributionSummary`] over the flight-integrated per-cell contributions.
    #[must_use]
    pub fn summary(&self, top_k: usize) -> ContributionSummary {
        let zero_masses = vec![0.0_f64; self.dims.cell_count()];
        summarize_cell_contributions(self.dims, &zero_masses, &self.per_cell_phase_rad, top_k)
    }
}

pub(super) fn collect_flight_nodes(instrument: &Instrument, breaks: &[f64]) -> Vec<(f64, f64, f64, f64)> {
    let mut nodes = Vec::new();
    Reader::new(*instrument).visit(0, breaks, &mut |n| {
        nodes.push((n.tau, n.weight, n.lower, n.upper));
    });
    nodes
}

fn eval_node_difference(
    at: Vec3,
    side: f64,
    heights: [f64; 2],
    lower: f64,
    upper: f64,
    use_point: bool,
) -> [f64; 2] {
    let gap = lower - upper;
    if gap == 0.0 {
        return [0.0; 2];
    }
    if use_point {
        let across = at.x * at.x + at.y * at.y;
        return heights.map(|h| {
            let below = h + lower - at.z;
            let above = h + upper - at.z;
            let rb = (across + below * below).sqrt();
            let ra = (across + above * above).sqrt();
            -(1.0 / ra - 1.0 / rb)
        });
    }
    let below = [heights[0] + lower - at.z, heights[1] + lower - at.z];
    let above = [heights[0] + upper - at.z, heights[1] + upper - at.z];
    cube_difference_paired(1.0, side, [-at.x, -at.y], below, above, gap)
}

pub(super) fn eval_cell_response(
    centre: Vec3,
    side: f64,
    tower: Vec3,
    instrument: &Instrument,
    channel: Channel,
    nodes: &[(f64, f64, f64, f64)],
    use_point: bool,
) -> f64 {
    let at = centre - tower;
    let heights = [0.0, instrument.ifo_separation];
    let mut sum = [0.0_f64; 2];
    for &(_, weight, lower, upper) in nodes {
        let d = eval_node_difference(at, side, heights, lower, upper, use_point);
        sum[0] += weight * d[0];
        sum[1] += weight * d[1];
    }
    let scale = instrument.phase_scale();
    Reading { lower: scale * sum[0], upper: scale * sum[1] }.channel(channel, instrument.sign)
}

fn summarize_cell_contributions(
    dims: FluidDims,
    cell_mass_kg: &[f64],
    cell_phase_rad: &[f64],
    top_k: usize,
) -> ContributionSummary {
    let mut total_phase_rad = 0.0_f64;
    let mut positive_sum_rad = 0.0_f64;
    let mut negative_sum_rad = 0.0_f64;
    let mut abs_sum_rad = 0.0_f64;
    let mut active_cell_count = 0usize;
    let mut entries = Vec::new();

    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let idx = dims.cell_idx(i, j, k);
                let c = cell_phase_rad[idx];
                total_phase_rad += c;
                if !c.is_finite() {
                    continue;
                }
                if c > 0.0 {
                    positive_sum_rad += c;
                } else if c < 0.0 {
                    negative_sum_rad += c;
                }
                let abs_c = c.abs();
                abs_sum_rad += abs_c;
                if abs_c > 0.0 {
                    active_cell_count += 1;
                }
                let m = cell_mass_kg[idx];
                let w = if m != 0.0 { c / m } else { 0.0 };
                entries.push(CellContribution {
                    idx,
                    i,
                    j,
                    k,
                    centre: dims.cell_centre(i, j, k),
                    cell_mass_kg: m,
                    weight_rad_kg: w,
                    phase_rad: c,
                    abs_phase_rad: abs_c,
                });
            }
        }
    }

    entries.retain(|e| e.phase_rad.is_finite() && e.abs_phase_rad.is_finite());
    entries.sort_by(|a, b| b.abs_phase_rad.total_cmp(&a.abs_phase_rad).then_with(|| a.idx.cmp(&b.idx)));
    let max_abs_cell = entries.first().copied().filter(|e| e.abs_phase_rad > 0.0);
    let keep = top_k.min(entries.len());
    let top_cells: Vec<CellContribution> = entries.into_iter().take(keep).collect();
    let top_abs_sum: f64 = top_cells.iter().map(|c| c.abs_phase_rad).sum();
    let top_cells_signed_sum_rad: f64 = top_cells.iter().map(|c| c.phase_rad).sum();
    let top_cells_abs_fraction = if abs_sum_rad.is_finite() && abs_sum_rad > 0.0 {
        (top_abs_sum / abs_sum_rad).clamp(0.0, 1.0)
    } else {
        0.0
    };

    ContributionSummary {
        total_phase_rad,
        positive_sum_rad,
        negative_sum_rad,
        abs_sum_rad,
        active_cell_count,
        max_abs_cell,
        top_cells,
        top_cells_abs_fraction,
        top_cells_signed_sum_rad,
    }
}
