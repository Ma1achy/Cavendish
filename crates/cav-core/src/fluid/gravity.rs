//! Grid-path displaced-air gravity read and moving-ball Archimedes oracle (`TASK-S8-05`).
//!
//! Bridges [`MacGrid`] and [`StampedField`] (`stamp_bodies` -> `displaced_air_density_anomaly`)
//! to Cavendish's exact cuboid gravitational kernel ([`crate::voxel::kernel`]) and atom
//! interferometer forward model ([`crate::forward`]):
//! - Evaluates gravitational potential `V` (`J/kg`), acceleration `g = -grad V` (`m/s^2`), and
//!   diagonal gravity-gradient tensor components `[T_xx, T_yy, T_zz]` (`s^-2`) for any fluid
//!   density anomaly field `delta_rho` (`kg/m^3`).
//! - Couples a moving rigid sphere (`forward::Mass` with mass `rho_body * V_sphere`) with the
//!   fluid grid's displaced-air density anomaly (`delta_rho = vol_frac * rho_0 * (1 - beta * theta) - rho_0`)
//!   through [`MovingBallGridSource`], exercising the full grid-to-gravity-to-interferometer path.
//! - Provides the closed-form analytic Archimedes sphere oracle [`ArchimedesSphereOracle`] with
//!   effective mass `m_eff = (rho_body - rho_0) * V_sphere`, plus paired failing control arms
//!   [`MovingBallOracleControl`].

use std::f64::consts::PI;

use super::stamp::{BodyShape, StampControl, StampedBody, StampedField, stamp_bodies};
use super::{FluidDims, FluidError, FluidScalar, MacGrid, cell_displaced_air_density_anomaly};
use crate::Vec3;
use crate::analytic::real::{Jet, Real};
use crate::constants::BIG_G;
use crate::forward::{Instrument, Mass, Reader, Source};
use crate::time::Time;
use crate::voxel::kernel::{
    INVARIANT, MAX_ORDER, PRISM_WITHIN, cube_difference_paired, cube_potential, order_needed, prism_potential,
};

/// Control-arm selector for the moving-ball grid-path gravity oracle (`TASK-S8-05`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MovingBallOracleControl {
    /// Physical Archimedes coupling: bare sphere mass plus conservative cut-cell displaced-air
    /// density anomaly on the fluid grid.
    #[default]
    None,
    /// Deliberately broken control: omits the fluid grid's displaced-air density anomaly
    /// (`delta_rho = 0`), leaving only the bare sphere mass.
    OmitDisplacedAirControl,
    /// Deliberately broken control: stamps the moving sphere onto the fluid grid using naive
    /// binary cell-centre occupancy (`StampControl::BinaryStaircaseControl`).
    BinaryStaircaseControl,
    /// Deliberately broken control: flips the sign of the fluid grid's density anomaly
    /// (`-delta_rho` instead of `+delta_rho`), doubling the air-mass error.
    WrongSignAnomalyControl,
}

impl MovingBallOracleControl {
    /// Maps this oracle control arm to the corresponding body stamper control.
    #[must_use]
    pub const fn stamp_control(self) -> StampControl {
        match self {
            Self::BinaryStaircaseControl => StampControl::BinaryStaircaseControl,
            Self::None | Self::OmitDisplacedAirControl | Self::WrongSignAnomalyControl => StampControl::None,
        }
    }

    /// Multiplier applied to the fluid grid's displaced-air density anomaly (`+1`, `0`, or `-1`).
    #[must_use]
    pub const fn anomaly_scale(self) -> f64 {
        match self {
            Self::None | Self::BinaryStaircaseControl => 1.0,
            Self::OmitDisplacedAirControl => 0.0,
            Self::WrongSignAnomalyControl => -1.0,
        }
    }
}

/// Gravitational potential, acceleration, and diagonal gradient tensor at one field point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidGravitySample {
    /// Gravitational potential `V` (`J/kg`, negative for positive mass).
    pub potential_j_kg: f64,
    /// Gravitational acceleration `g = -grad V` (`m/s^2`, pointing toward positive mass).
    pub accel_m_s2: Vec3,
    /// Diagonal gravity-gradient tensor components `[T_xx, T_yy, T_zz]` where
    /// `T_ii = d(g_i)/dp_i = -d^2 V / dp_i^2` (`s^-2`).
    pub gradient_diag_s2: Vec3,
}

impl FluidGravitySample {
    /// Vertical gravity gradient `T_zz = d(g_z)/dz` (`s^-2`).
    #[must_use]
    pub const fn gradient_zz(self) -> f64 {
        self.gradient_diag_s2.z
    }
}

impl std::ops::Add for FluidGravitySample {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            potential_j_kg: self.potential_j_kg + rhs.potential_j_kg,
            accel_m_s2: self.accel_m_s2 + rhs.accel_m_s2,
            gradient_diag_s2: self.gradient_diag_s2 + rhs.gradient_diag_s2,
        }
    }
}

/// Active fluid-grid density anomaly cells prepared for exact cuboid gravity integration and
/// atom-interferometer reads.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidGravityGrid {
    /// Grid dimensions and cell pitch `h`.
    pub dims: FluidDims,
    /// Active non-zero cell centres (world frame, metres) and cell anomaly masses (`delta_rho * h^3`, kg).
    cells: Vec<(Vec3, f64)>,
    /// Linear grid cell index (`dims.cell_idx(i, j, k)`) corresponding to each entry in `cells`.
    cell_indices: Vec<usize>,
    /// Total integrated density anomaly mass `sum(delta_rho) * h^3`, kg.
    pub total_mass_kg: f64,
    /// Control arm used when building this gravity grid.
    pub control: MovingBallOracleControl,
}

impl FluidGravityGrid {
    /// Builds a [`FluidGravityGrid`] from a raw per-cell density anomaly buffer (`kg/m^3`, length
    /// `dims.cell_count()`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `delta_rho.len() != dims.cell_count()`, or
    /// [`FluidError::InvalidParams`] if any entry is non-finite.
    pub fn from_density_anomaly(
        dims: FluidDims,
        delta_rho: &[f64],
        control: MovingBallOracleControl,
    ) -> Result<Self, FluidError> {
        Self::build_active_grid(dims, delta_rho, control.anomaly_scale(), control)
    }

    fn build_active_grid(
        dims: FluidDims,
        density: &[f64],
        scale: f64,
        control: MovingBallOracleControl,
    ) -> Result<Self, FluidError> {
        if density.len() != dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "delta_rho length {} does not match grid cell count {}",
                density.len(),
                dims.cell_count()
            )));
        }
        let h3 = dims.h * dims.h * dims.h;
        let mut cells = Vec::new();
        let mut cell_indices = Vec::new();
        let mut total_mass_kg = 0.0_f64;

        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.cell_idx(i, j, k);
                    let dr = density[idx];
                    if !dr.is_finite() {
                        return Err(FluidError::InvalidParams(format!(
                            "non-finite density anomaly at cell ({i}, {j}, {k}): {dr}"
                        )));
                    }
                    let mass = dr * scale * h3;
                    if mass != 0.0 {
                        cells.push((dims.cell_centre(i, j, k), mass));
                        cell_indices.push(idx);
                        total_mass_kg += mass;
                    }
                }
            }
        }

        Ok(Self { dims, cells, cell_indices, total_mass_kg, control })
    }

    /// Builds a [`FluidGravityGrid`] from a [`MacGrid`] and matching [`StampedField`] via
    /// [`MacGrid::displaced_air_density_anomaly`].
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `stamped.dims != grid.dims`, or
    /// [`FluidError::InvalidParams`] if any fluid density anomaly entry is non-finite.
    pub fn from_mac_grid<T: FluidScalar>(
        grid: &MacGrid<T>,
        stamped: &StampedField,
        control: MovingBallOracleControl,
    ) -> Result<Self, FluidError> {
        if stamped.dims != grid.dims {
            return Err(FluidError::MaskMismatch("StampedField dimensions do not match MacGrid".into()));
        }
        let delta_rho = grid.displaced_air_density_anomaly(stamped);
        Self::from_density_anomaly(grid.dims, &delta_rho, control)
    }

    /// Builds a [`FluidGravityGrid`] containing both the fluid displaced-air anomaly and the
    /// grid-stamped solid body mass (`displaced_air_density_anomaly + solid_density_kg_m3`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `stamped.dims != grid.dims`, or
    /// [`FluidError::InvalidParams`] if any entry is non-finite.
    pub fn from_mac_grid_with_body<T: FluidScalar>(
        grid: &MacGrid<T>,
        stamped: &StampedField,
        control: MovingBallOracleControl,
    ) -> Result<Self, FluidError> {
        if stamped.dims != grid.dims {
            return Err(FluidError::MaskMismatch("StampedField dimensions do not match MacGrid".into()));
        }
        let delta_rho = grid.displaced_air_density_anomaly(stamped);
        let scale = control.anomaly_scale();
        let combined: Vec<f64> = delta_rho
            .iter()
            .zip(stamped.solid_density_kg_m3.iter())
            .map(|(&dr, &rs)| dr * scale + rs)
            .collect();
        Self::build_active_grid(grid.dims, &combined, 1.0, control)
    }

    /// Control arm recorded for this gravity grid.
    #[must_use]
    pub const fn control(&self) -> MovingBallOracleControl {
        self.control
    }

    /// Number of active non-zero anomaly cells evaluated during gravity reads.
    #[must_use]
    pub fn active_cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Active non-zero cell centres (`m`) and anomaly masses (`kg`).
    #[must_use]
    pub fn cells(&self) -> &[(Vec3, f64)] {
        &self.cells
    }

    /// Linear cell indices (`dims.cell_idx(i, j, k)`) matching [`Self::cells`].
    #[must_use]
    pub fn active_cell_indices(&self) -> &[usize] {
        &self.cell_indices
    }

    /// Evaluates gravitational potential `V` (`J/kg`) at `point` using [`cube_potential`] and
    /// [`BIG_G`].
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
        let side = self.dims.h;
        let mut g_over_g = Vec3::ZERO;
        for &(centre, mass) in &self.cells {
            let (_, g, _) = cube_field_over_g(mass, side, point - centre);
            g_over_g = g_over_g + g;
        }
        g_over_g * BIG_G
    }

    /// Evaluates diagonal gravity-gradient tensor `[T_xx, T_yy, T_zz]` (`s^-2`) at `point`.
    #[must_use]
    pub fn gradient_diag(&self, point: Vec3) -> Vec3 {
        let side = self.dims.h;
        let mut t_over_g = Vec3::ZERO;
        for &(centre, mass) in &self.cells {
            let (_, _, t) = cube_field_over_g(mass, side, point - centre);
            t_over_g = t_over_g + t;
        }
        t_over_g * BIG_G
    }

    /// Evaluates vertical gravity gradient `T_zz = d(g_z)/dz` (`s^-2`) at `point`.
    #[must_use]
    pub fn gradient_zz(&self, point: Vec3) -> f64 {
        self.gradient_diag(point).z
    }

    /// Evaluates potential, acceleration, and diagonal gravity-gradient tensor together at `point`.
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

impl Source for FluidGravityGrid {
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

/// Reads gravitational potential (`J/kg`) and acceleration (`m/s^2`) from a [`FluidGravityGrid`].
#[must_use]
pub fn read_fluid_gravity_potential_and_accel(grid: &FluidGravityGrid, point: Vec3) -> (f64, Vec3) {
    let s = grid.sample(point);
    (s.potential_j_kg, s.accel_m_s2)
}

/// Reads diagonal gravity-gradient tensor `[T_xx, T_yy, T_zz]` (`s^-2`) from a [`FluidGravityGrid`].
#[must_use]
pub fn read_fluid_gravity_gradient(grid: &FluidGravityGrid, point: Vec3) -> Vec3 {
    grid.gradient_diag(point)
}

/// Moving sphere coupled to a fluid grid's displaced-air density anomaly as a [`Source`].
///
/// Combines the bare sphere's exact gravitational field (`forward::Mass` with mass
/// `rho_body * V_sphere` and radius `R`) with the fluid grid's displaced-air density anomaly
/// obtained by stamping the moving sphere at each instant onto `dims` via [`stamp_bodies`].
#[derive(Clone, Debug, PartialEq)]
pub struct MovingBallGridSource {
    /// Fluid grid dimensions onto which the moving sphere is stamped.
    pub dims: FluidDims,
    /// Sphere geometry, initial centre at `reference_time`, velocity, and bulk density.
    pub body: StampedBody,
    /// Sphere radius, metres (extracted from `body.shape`).
    pub radius: f64,
    /// Ambient fluid density `rho_0`, `kg/m^3`.
    pub rho0: f64,
    /// Thermal expansion coefficient `beta`, `K^-1`.
    pub beta: f64,
    /// Scene reference time at which the sphere is at `body.centre`.
    pub reference_time: Time,
    /// Optional fluid temperature perturbation field `theta` (`K`, length `dims.cell_count()`).
    pub theta: Option<Vec<f64>>,
    /// Oracle control arm.
    pub control: MovingBallOracleControl,
}

impl MovingBallGridSource {
    /// Constructs a moving-ball grid-path gravity source in isothermal or thermally perturbed fluid.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `body` is not a valid [`BodyShape::Sphere`],
    /// `rho0`/`beta` are invalid, or `theta` contains non-finite values, or
    /// [`FluidError::MaskMismatch`] if `theta` length does not match `dims.cell_count()`.
    pub fn new(
        dims: FluidDims,
        body: StampedBody,
        rho0: f64,
        beta: f64,
        reference_time: impl Into<Time>,
        theta: Option<Vec<f64>>,
        control: MovingBallOracleControl,
    ) -> Result<Self, FluidError> {
        body.validate()?;
        let radius = match body.shape {
            BodyShape::Sphere { radius } => radius,
            _ => {
                return Err(FluidError::InvalidParams(
                    "MovingBallGridSource requires BodyShape::Sphere".into(),
                ));
            }
        };
        if !rho0.is_finite() || rho0 < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "rho0 must be non-negative and finite, got {rho0}"
            )));
        }
        if !beta.is_finite() {
            return Err(FluidError::InvalidParams(format!("beta must be finite, got {beta}")));
        }
        if let Some(ref th) = theta {
            if th.len() != dims.cell_count() {
                return Err(FluidError::MaskMismatch(format!(
                    "theta length {} does not match grid cell count {}",
                    th.len(),
                    dims.cell_count()
                )));
            }
            if th.iter().any(|v| !v.is_finite()) {
                return Err(FluidError::InvalidParams("theta contains non-finite entries".into()));
            }
        }
        Ok(Self { dims, body, radius, rho0, beta, reference_time: reference_time.into(), theta, control })
    }

    /// World-space sphere centre at `time`.
    #[must_use]
    pub fn centre_at(&self, time: Time) -> Vec3 {
        self.body.centre + self.body.velocity * time.since(self.reference_time)
    }

    /// Stamps the moving sphere at `time` and returns the fluid-grid displaced-air [`FluidGravityGrid`].
    ///
    /// # Errors
    /// Returns [`FluidError`] if stamping fails.
    pub fn fluid_grid_at(&self, time: Time) -> Result<FluidGravityGrid, FluidError> {
        let mut body_t = self.body;
        body_t.centre = self.centre_at(time);
        let stamped = stamp_bodies(self.dims, &[body_t], self.control.stamp_control())?;
        let delta_rho: Vec<f64> = match &self.theta {
            Some(th) => stamped
                .mask
                .vol_frac
                .iter()
                .zip(th.iter())
                .map(|(&vf, &t)| cell_displaced_air_density_anomaly(vf, t, self.rho0, self.beta))
                .collect(),
            None => stamped
                .mask
                .vol_frac
                .iter()
                .map(|&vf| cell_displaced_air_density_anomaly(vf, 0.0, self.rho0, self.beta))
                .collect(),
        };
        FluidGravityGrid::from_density_anomaly(self.dims, &delta_rho, self.control)
    }

    /// Instantaneous total (bare sphere + fluid-grid displaced-air anomaly) gravitational sample at
    /// `point` and `time`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if stamping at `time` fails.
    pub fn sample(&self, point: Vec3, time: Time) -> Result<FluidGravitySample, FluidError> {
        let centre = self.centre_at(time);
        let bare = sphere_sample(self.body.mass_kg(), self.radius, point - centre);
        if self.control == MovingBallOracleControl::OmitDisplacedAirControl {
            return Ok(bare);
        }
        let fluid_grid = self.fluid_grid_at(time)?;
        Ok(bare + fluid_grid.sample(point))
    }

    fn bare_mass_source(&self) -> Mass<impl Fn(Time) -> Vec3 + Sync + '_> {
        Mass {
            mass: self.body.mass_kg(),
            radius: self.radius,
            position: |t| self.centre_at(t),
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        }
    }
}

impl Source for MovingBallGridSource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let bare_diff = self.bare_mass_source().difference(tower, heights, lower, upper, time);
        if self.control == MovingBallOracleControl::OmitDisplacedAirControl {
            return bare_diff;
        }
        let Ok(fluid_grid) = self.fluid_grid_at(time) else {
            return [f64::NAN; 2];
        };
        let fluid_diff = fluid_grid.difference(tower, heights, lower, upper, time);
        [bare_diff[0] + fluid_diff[0], bare_diff[1] + fluid_diff[1]]
    }
}

/// Evaluates the full atom-interferometer gradiometer phase shift `Delta_Phi` (radians) for a
/// moving ball through the grid-path [`MovingBallGridSource`] using [`Reader::phase`].
#[must_use]
pub fn read_moving_ball_interferometer_phase(
    instrument: &Instrument,
    tower: Vec3,
    source: &MovingBallGridSource,
    readout: impl Into<Time>,
) -> f64 {
    Reader::new(*instrument).phase(tower, source, readout)
}

/// Closed-form analytic Archimedes displaced-air oracle for a uniform sphere of radius `R` and
/// density `rho_body` moving through an isothermal fluid of ambient density `rho_0`.
///
/// Effective gravitational mass is `m_eff = (rho_body - rho_0) * (4 / 3) * pi * R^3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArchimedesSphereOracle {
    /// Sphere radius, metres (`> 0`).
    pub radius: f64,
    /// Sphere bulk mass density, `kg/m^3` (`>= 0`).
    pub rho_body: f64,
    /// Ambient fluid mass density, `kg/m^3` (`>= 0`).
    pub rho0: f64,
    /// Sphere centre at `reference_time`, metres.
    pub centre_0: Vec3,
    /// Constant translational velocity, m/s.
    pub velocity: Vec3,
    /// Scene reference time at which `centre == centre_0`.
    pub reference_time: Time,
}

impl ArchimedesSphereOracle {
    /// Constructs and validates an [`ArchimedesSphereOracle`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `radius <= 0`, densities are negative, or any
    /// parameter is non-finite.
    pub fn new(
        radius: f64,
        rho_body: f64,
        rho0: f64,
        centre_0: Vec3,
        velocity: Vec3,
        reference_time: impl Into<Time>,
    ) -> Result<Self, FluidError> {
        if !radius.is_finite() || radius <= 0.0 || !(radius * radius * radius).is_finite() {
            return Err(FluidError::InvalidParams(format!(
                "sphere radius must be positive and finite, got {radius}"
            )));
        }
        if !rho_body.is_finite() || rho_body < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "rho_body must be non-negative and finite, got {rho_body}"
            )));
        }
        if !rho0.is_finite() || rho0 < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "rho0 must be non-negative and finite, got {rho0}"
            )));
        }
        for (name, v) in [("centre_0", centre_0), ("velocity", velocity)] {
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                return Err(FluidError::InvalidParams(format!("{name} must be finite, got {v:?}")));
            }
        }
        Ok(Self { radius, rho_body, rho0, centre_0, velocity, reference_time: reference_time.into() })
    }

    /// Analytic sphere volume `(4 / 3) * pi * R^3`, cubic metres.
    #[must_use]
    pub fn volume_m3(&self) -> f64 {
        (4.0 / 3.0) * PI * self.radius * self.radius * self.radius
    }

    /// Bare sphere mass `rho_body * V_sphere`, kg.
    #[must_use]
    pub fn bare_mass_kg(&self) -> f64 {
        self.rho_body * self.volume_m3()
    }

    /// Displaced ambient fluid mass `-rho_0 * V_sphere`, kg.
    #[must_use]
    pub fn displaced_fluid_mass_kg(&self) -> f64 {
        -self.rho0 * self.volume_m3()
    }

    /// Effective Archimedes mass `m_eff = (rho_body - rho_0) * V_sphere`, kg.
    #[must_use]
    pub fn effective_mass_kg(&self) -> f64 {
        (self.rho_body - self.rho0) * self.volume_m3()
    }

    /// World-space sphere centre at `time`.
    #[must_use]
    pub fn centre_at(&self, time: Time) -> Vec3 {
        self.centre_0 + self.velocity * time.since(self.reference_time)
    }

    /// Closed-form effective Archimedes gravitational field sample at `point` and `time`.
    #[must_use]
    pub fn sample(&self, point: Vec3, time: Time) -> FluidGravitySample {
        sphere_sample(self.effective_mass_kg(), self.radius, point - self.centre_at(time))
    }

    /// Closed-form bare-sphere gravitational field sample (without displaced fluid) at `point` and `time`.
    #[must_use]
    pub fn bare_sample(&self, point: Vec3, time: Time) -> FluidGravitySample {
        sphere_sample(self.bare_mass_kg(), self.radius, point - self.centre_at(time))
    }
}

impl Source for ArchimedesSphereOracle {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let m = Mass {
            mass: self.effective_mass_kg(),
            radius: self.radius,
            position: |t| self.centre_at(t),
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        };
        m.difference(tower, heights, lower, upper, time)
    }
}

/// Analytic uniform sphere gravitational potential, acceleration, and diagonal gradient tensor at
/// displacement `d = point - centre`.
#[must_use]
pub fn sphere_sample(mass_kg: f64, radius: f64, d: Vec3) -> FluidGravitySample {
    if mass_kg == 0.0 {
        return FluidGravitySample {
            potential_j_kg: 0.0,
            accel_m_s2: Vec3::ZERO,
            gradient_diag_s2: Vec3::ZERO,
        };
    }
    let r2 = d.dot(d);
    let r = r2.sqrt();
    if r >= radius {
        let inv_r = 1.0 / r;
        let inv_r3 = inv_r / r2;
        let inv_r5 = inv_r3 / r2;
        let gm = BIG_G * mass_kg;
        FluidGravitySample {
            potential_j_kg: -gm * inv_r,
            accel_m_s2: d * (-gm * inv_r3),
            gradient_diag_s2: Vec3::new(
                gm * (3.0 * d.x * d.x - r2) * inv_r5,
                gm * (3.0 * d.y * d.y - r2) * inv_r5,
                gm * (3.0 * d.z * d.z - r2) * inv_r5,
            ),
        }
    } else {
        let inv_r3 = 1.0 / (radius * radius * radius);
        let gm = BIG_G * mass_kg;
        let diag = -gm * inv_r3;
        FluidGravitySample {
            potential_j_kg: -gm * (3.0 * radius * radius - r2) * 0.5 * inv_r3,
            accel_m_s2: d * (-gm * inv_r3),
            gradient_diag_s2: Vec3::new(diag, diag, diag),
        }
    }
}

/// `(V/G, g/G, [T_xx, T_yy, T_zz]/G)` for a uniform cube of `mass` kg and side `side` m at
/// displacement `d = point - cube_centre` (metres).
///
/// Mirrors [`cube_potential`]: uses the [`INVARIANT`] multipole series evaluated through
/// second-order forward-mode AD ([`Jet<3>`]) where `order_needed` converges to rounding, recursive
/// 8-way exact octant splitting at intermediate distances, and Nagy's closed-form prism formulas
/// inside `PRISM_WITHIN * side`.
#[must_use]
pub fn cube_field_over_g(mass: f64, side: f64, d: Vec3) -> (f64, Vec3, Vec3) {
    if mass == 0.0 {
        return (0.0, Vec3::ZERO, Vec3::ZERO);
    }
    let r = d.length();
    if let Some(order) = order_needed(side, r) {
        let jv = series_jet(mass, side, d, order);
        let g = -Vec3::new(jv.g[0], jv.g[1], jv.g[2]);
        let t = -Vec3::new(jv.h[0][0], jv.h[1][1], jv.h[2][2]);
        (jv.v, g, t)
    } else if r >= PRISM_WITHIN * side {
        let q = 0.25 * side;
        let (mut v, mut g, mut t) = (0.0, Vec3::ZERO, Vec3::ZERO);
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { -q } else { q },
                if i & 2 == 0 { -q } else { q },
                if i & 4 == 0 { -q } else { q },
            );
            let (vi, gi, ti) = cube_field_over_g(0.125 * mass, 0.5 * side, d - c);
            v += vi;
            g = g + gi;
            t = t + ti;
        }
        (v, g, t)
    } else {
        let h = 0.5 * side;
        let half = Vec3::new(h, h, h);
        let lo = -d - half;
        let hi = -d + half;
        let density = mass / (side * side * side);
        (
            prism_potential(density, lo, hi),
            prism_attraction(density, lo, hi),
            prism_gradient_diag(density, lo, hi),
        )
    }
}

fn series_jet(mass: f64, side: f64, d: Vec3, order: usize) -> Jet<3> {
    let jx = Jet::<3>::variable(d.x, 0);
    let jy = Jet::<3>::variable(d.y, 1);
    let jz = Jet::<3>::variable(d.z, 2);
    let jr = (jx * jx + jy * jy + jz * jz).root();
    let inv_r = Jet::constant(1.0) / jr;
    if order < 4 {
        return -inv_r * mass;
    }
    let nx = jx * inv_r;
    let ny = jy * inv_r;
    let nz = jz * inv_r;
    let (x2, y2, z2) = (nx * nx, ny * ny, nz * nz);
    let s2 = x2 * y2 + y2 * z2 + z2 * x2;
    let s3 = x2 * y2 * z2;

    let ratio = inv_r * (0.5 * side);
    let ratio2 = ratio * ratio;
    let mut scale = ratio2 * ratio2 * inv_r;
    let mut corr = Jet::new(0.0);
    let max_idx = (order.min(MAX_ORDER) - 4) / 2;
    for inv in INVARIANT.iter().take(max_idx + 1) {
        let mut q_val = Jet::new(0.0);
        for &(i, j, num, den) in *inv {
            let mut term = Jet::new(num as f64 / den as f64);
            for _ in 0..i {
                term = term * s2;
            }
            for _ in 0..j {
                term = term * s3;
            }
            q_val = q_val + term;
        }
        corr = corr + scale * q_val;
        scale = scale * ratio2;
    }
    -(inv_r + corr) * mass
}

/// Nagy's closed-form prism attraction `g/G = -grad(V/G)` (`kg/m^2`) for a uniform rectangular
/// prism of `density` `kg/m^3` spanning corner offsets `lo..=hi` from the evaluation point.
#[must_use]
pub fn prism_attraction(density: f64, lo: Vec3, hi: Vec3) -> Vec3 {
    let mut total = Vec3::ZERO;
    for (i, x) in [lo.x, hi.x].into_iter().enumerate() {
        for (j, y) in [lo.y, hi.y].into_iter().enumerate() {
            for (k, z) in [lo.z, hi.z].into_iter().enumerate() {
                let sign = if (i + j + k) % 2 == 0 { -1.0 } else { 1.0 };
                total = total + corner_gradient(x, y, z) * sign;
            }
        }
    }
    total * -density
}

/// Nagy's closed-form prism diagonal gradient tensor `[T_xx, T_yy, T_zz]/G` (`kg/m^3`).
#[must_use]
pub fn prism_gradient_diag(density: f64, lo: Vec3, hi: Vec3) -> Vec3 {
    let mut total = Vec3::ZERO;
    for (i, x) in [lo.x, hi.x].into_iter().enumerate() {
        for (j, y) in [lo.y, hi.y].into_iter().enumerate() {
            for (k, z) in [lo.z, hi.z].into_iter().enumerate() {
                let sign = if (i + j + k) % 2 == 0 { -1.0 } else { 1.0 };
                total = total + corner_gradient_diag(x, y, z) * sign;
            }
        }
    }
    total * -density
}

fn corner_gradient(x: f64, y: f64, z: f64) -> Vec3 {
    let r = (x * x + y * y + z * z).sqrt();
    let log_safe = |c: f64, u: f64, others: f64| {
        if c == 0.0 {
            return 0.0;
        }
        let sum = u + r;
        let sum = if u < 0.0 && sum < 1e-6 * r { others / (r - u) } else { sum };
        c * sum.ln()
    };
    let angle = |p: f64, q: f64, w: f64| if p == 0.0 { 0.0 } else { p * (q * w / (p * r)).atan() };
    let (xx, yy, zz) = (x * x, y * y, z * z);
    Vec3::new(
        log_safe(y, z, xx + yy) + log_safe(z, y, zz + xx) - angle(x, y, z),
        log_safe(z, x, yy + zz) + log_safe(x, z, xx + yy) - angle(y, z, x),
        log_safe(x, y, zz + xx) + log_safe(y, x, yy + zz) - angle(z, x, y),
    )
}

fn corner_gradient_diag(x: f64, y: f64, z: f64) -> Vec3 {
    let r = (x * x + y * y + z * z).sqrt();
    let diag = |p: f64, q: f64, w: f64| {
        if p == 0.0 || q == 0.0 || w == 0.0 { 0.0 } else { (q * w / (p * r)).atan() }
    };
    Vec3::new(diag(x, y, z), diag(y, z, x), diag(z, x, y))
}
