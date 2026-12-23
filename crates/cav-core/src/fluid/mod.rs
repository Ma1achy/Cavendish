//! Uniform 3D staggered MAC fluid solver (`docs/research/fluids.md`, `TASK-S8-01`).
//!
//! Implements the CPU twin (`f64` and `f32`) of the uniform world-volume MAC projection solver:
//! - Face-centred velocities `u` (`(nx+1)*ny*nz`), `v` (`nx*(ny+1)*nz`), `w` (`nx*ny*(nz+1)`).
//! - Cell-centred temperature perturbation `theta = T - T_0` (Boussinesq buoyancy with hydrostatic
//!   background removed: density anomaly `delta_rho = -rho_0 * beta * theta`, vertical acceleration
//!   `f_z = g * beta * theta`), pressure `p` (kinematic perturbation `p' / rho_0`), and discrete
//!   divergence `div`.
//! - Explicit forward Euler, SSP-RK2 (Heun), and SSP-RK3 time integration with conservative
//!   flux-form scalar advection (`TvdVanLeer`, `Central`, or `UpwindFirstOrder`), staggered MAC
//!   momentum advection + explicit diffusion (`nu`, `kappa`), and isothermal Dirichlet or adiabatic
//!   domain thermal walls (`TASK-S8-04`).
//! - Discrete Poisson–Helmholtz pressure projection solved by MGPCG, Jacobi-PCG, geometric
//!   Red-Black Multigrid V-cycle, or Red-Black SOR, with homogeneous Neumann walls (`dp/dn = 0`)
//!   and optional Helmholtz term `lambda * p` (`lambda <= 0`, zero by default).
//! - Exact world-voxel occupancy adapter from [`ChunkCells`] and [`WorldGrid`] into solid cell
//!   and open-face fraction masks (`ax, ay, az`).
//! - Conservative cut-cell stamping and coupled moving-body projection (`TASK-S8-02`, [`stamp`]).
//! - Grid-path displaced-air gravity read and moving-ball Archimedes oracle (`TASK-S8-05`, [`gravity`]).
//! - Differentially heated square cavity benchmark (`heated_cavity` / [`cavity`]) validated against
//!   de Vahl Davis (1983) and Hortmann, Peric & Scheuerer (1990).
//! - 2:1 balanced Morton octree grid with conservative level transfers (`TASK-S9-01`, [`octree`]).
//! - Well-balanced buoyancy and Multigrid-PCG pressure projection on 2:1 balanced octrees
//!   (`TASK-S9-02`, [`octree_projection`]).
//! - Goal-oriented adaptive refinement by tower response (`TASK-S9-03`, [`octree_refine`]).
//! - Coupled Level-Set and Volume-of-Fluid (`CLSVOF`) free-surface liquid solver (`TASK-S10-01`,
//!   [`free_surface`]).
//! - Full-density water gravity read, EOS, PLIC-dipole response weights, and Archimedes
//!   displaced-volume cancellation (`TASK-S10-02`, [`water_gravity`]).
//! - Macroscopic water scenarios: tanks, Martin & Moyce dam break, coupled boats, steady/transient
//!   rivers, and ballistic waterfall stand-in (`TASK-S10-04`, [`water_scenarios`]).

pub mod cavity;
pub mod coupling;
#[cfg(test)]
mod coupling_tests;
pub mod free_surface;
#[cfg(test)]
mod free_surface_tests;
pub mod gravity;
pub mod octree;
#[cfg(test)]
mod octree_parity_tests;
pub mod octree_projection;
pub mod octree_refine;
#[cfg(test)]
mod octree_regrid_continuity_tests;
pub mod octree_water;
mod pressure;
pub mod response;
pub mod stamp;
pub mod surface_mesh;
#[cfg(test)]
mod tests;
pub mod vis;
pub mod water_gravity;
#[cfg(test)]
mod water_gravity_tests;
pub mod water_scenarios;
#[cfg(test)]
mod water_scenarios_tests;

use std::fmt;

pub use cavity::{
    CavityReference, DE_VAHL_DAVIS_1983, HORTMANN_1990, HeatedCavityConfig, HeatedCavityMetrics,
    build_heated_cavity_grid, de_vahl_davis_ref, hortmann_ref, measure_heated_cavity, richardson_extrapolate,
    run_heated_cavity,
};
pub use coupling::{
    CoupledFreeSurfaceSolver, CoupledRigidBody, CoupledStampResult, CoupledStepReport, CouplingControl,
    CouplingJacobian, CouplingParams, CouplingSlip, CutCellMassMatrix, invert_6x6_spd, stamp_coupled_bodies,
};
pub use free_surface::{
    ClsvofGrid, DomainFlowBcs, FaceFlowBc, FreeSurfaceControl, FreeSurfaceParams, FreeSurfaceStepReport,
    MassLedger, PlicPlane, plic_alpha_from_volume, plic_liquid_centroid_offset, plic_subbox_volume,
    plic_volume_unit,
};
pub use gravity::{
    ArchimedesSphereOracle, FluidGravityGrid, FluidGravitySample, MovingBallGridSource,
    MovingBallOracleControl, read_fluid_gravity_gradient, read_fluid_gravity_potential_and_accel,
    read_moving_ball_interferometer_phase,
};
pub use octree::{
    BalanceRule, CoarseSide, CoarsenResult, FaceAxis, FaceKind, FaceNeighbour, MAX_OCTREE_LEAVES,
    MAX_OCTREE_LEVEL, OctreeControl, OctreeDims, OctreeFace, OctreeFaces, OctreeGrid, OctreeIndexTable,
    OctreeLeaf, OctreePackedGpu, RefinementRegion, TJunctionFace,
};
pub use octree_projection::{
    DomainPressureBcs, HydrostaticReference, OctreeFluidParams, OctreeFluidState, OctreeMgHierarchy,
    OctreePoissonOperator, OctreePressureBc, OctreeProjectionControl, OctreeSolidMask, OctreeSolverKind,
    OctreeStepReport, UniformMacVelocities,
};
pub use octree_refine::{
    GoalIndicatorBreakdown, GoalRefinementConfig, GoalRefinementControl, GoalRefinementReport,
    MultiTowerResponseMap, OctreeContributionMap, OctreeResponseMap, RegridEvent, ResponseCombineMode,
    build_goal_oriented_grid_for_field, compute_goal_indicators, compute_goal_indicators_with_solid,
    regrid_fluid_state_by_response, regrid_fluid_state_with_ledger,
};
pub use octree_water::{
    OctreeWaterControl, OctreeWaterRefineConfig, OctreeWaterState, OctreeWaterStepReport,
};
pub use pressure::{MultigridLevel, PressureStats};
pub use response::{
    CellContribution, ContributionSummary, FluidContributionMap, FluidFrameSeries, FluidResponseControl,
    FluidResponseMap, FluidResponseSpec, TemporalContributionMap, TemporalResponseMap,
};
pub use stamp::{BodyShape, StampControl, StampedBody, StampedField, stamp_bodies, stamp_bodies_with_base};
pub use surface_mesh::{
    DEFAULT_MAX_OCTREE_WIRE_BOXES, FluidFreeSurfaceData, FluidSurfaceMesh, FluidSurfaceMode,
    OctreeWireVertex, SurfaceMeshVertex, extract_free_surface_mesh, extract_octree_wireframe_lines,
    extract_octree_wireframe_lines_local, octree_level_colour,
};
pub use water_gravity::{
    MovingBallInWaterSource, WaterEos, WaterGravityControl, WaterGravityParams, WaterGravitySource,
    WaterResponseWeights, fill_submerged_body_water_anomaly_into, fill_water_cell_masses_into,
};
pub use water_scenarios::{
    BoatScenarioReport, DamBreakReport, MARTIN_MOYCE_N2_TABLE2, OpenBoundaryMassLedger,
    PressureChannelReport, RiverLevelChangeReport, SteadyRiverReport, TankFillReport, TankSloshReport,
    WaterScenarioControl, WaterfallReport, WaterfallStandIn, run_boat_floating_and_passing,
    run_dam_break_martin_moyce, run_pressure_driven_channel, run_river_level_change, run_steady_river,
    run_steady_river_at_stage, run_steady_river_pressure_outlet, run_steady_river_pressure_outlet_at_stage,
    run_tank_fill, run_tank_slosh, run_waterfall_stand_in,
};

use crate::Vec3;
use crate::voxel::morton::decode;
use crate::voxel::world::{ChunkCells, WorldGrid};

/// Maximum fluid cells permitted in a single uniform grid (`16M` cells) to guard against
/// hostile or accidental out-of-memory configurations.
pub const MAX_FLUID_CELLS: usize = 1 << 24;

/// Maximum directional Courant number (`dt * sum_d |u_d| / h < 0.5`, `fluids.md` §6 eq. 21).
pub const MAX_DIRECTIONAL_COURANT: f64 = 0.5;

/// Validation or runtime error returned by [`MacGrid`] and [`FluidDims`].
#[derive(Clone, Debug, PartialEq)]
pub enum FluidError {
    /// Grid dimensions or pitch are invalid or exceed [`MAX_FLUID_CELLS`].
    InvalidDims(String),
    /// Physical or numerical parameters are invalid.
    InvalidParams(String),
    /// A provided mask or buffer does not match the grid dimensions.
    MaskMismatch(String),
    /// Time step `dt` is non-positive, non-finite, or violates the directional Courant limit.
    CflExceeded {
        /// Measured maximum directional Courant number `dt * sum(|u_d|/h)`.
        courant: f64,
        /// Strict upper limit (`0.5`).
        limit: f64,
    },
    /// Time step `dt` violates the explicit diffusive stability limit `dt * max(nu, kappa) / h^2`.
    DiffusionLimitExceeded {
        /// Measured diffusion number `dt * max(nu, kappa) / h^2`.
        diffusion: f64,
        /// Strict upper limit (`0.5 / active_diffusive_axes`).
        limit: f64,
    },
}

impl fmt::Display for FluidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDims(msg) | Self::InvalidParams(msg) | Self::MaskMismatch(msg) => f.write_str(msg),
            Self::CflExceeded { courant, limit } => {
                write!(f, "directional Courant number {courant:.6} meets or exceeds limit {limit:.3}")
            }
            Self::DiffusionLimitExceeded { diffusion, limit } => {
                write!(f, "explicit diffusion number {diffusion:.6} meets or exceeds limit {limit:.4}")
            }
        }
    }
}

impl std::error::Error for FluidError {}

/// Uniform 3D MAC grid dimensions and world placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidDims {
    /// Number of cells along `+x` (east).
    pub nx: usize,
    /// Number of cells along `+y` (north).
    pub ny: usize,
    /// Number of cells along `+z` (up).
    pub nz: usize,
    /// Uniform isotropic cell pitch `h`, metres.
    pub h: f64,
    /// World-space minimum corner `[x0, y0, z0]` of cell `(0, 0, 0)`, metres.
    pub origin: Vec3,
}

impl FluidDims {
    /// Constructs and validates uniform grid dimensions.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if any axis is zero, `h` is non-positive/non-finite,
    /// `origin` is non-finite, or `nx * ny * nz > MAX_FLUID_CELLS`.
    pub fn new(nx: usize, ny: usize, nz: usize, h: f64, origin: Vec3) -> Result<Self, FluidError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FluidError::InvalidDims("grid dimensions must all be >= 1".into()));
        }
        let cells = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| FluidError::InvalidDims("grid cell count overflow".into()))?;
        if cells > MAX_FLUID_CELLS {
            return Err(FluidError::InvalidDims(format!(
                "grid cell count {cells} exceeds MAX_FLUID_CELLS ({MAX_FLUID_CELLS})"
            )));
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(FluidError::InvalidDims(format!(
                "cell pitch h must be positive and finite, got {h}"
            )));
        }
        if !origin.x.is_finite() || !origin.y.is_finite() || !origin.z.is_finite() {
            return Err(FluidError::InvalidDims("grid origin must be finite".into()));
        }
        Ok(Self { nx, ny, nz, h, origin })
    }

    /// Total cell count `nx * ny * nz`.
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Total x-face velocity count `(nx + 1) * ny * nz`.
    #[must_use]
    pub const fn u_count(&self) -> usize {
        (self.nx + 1) * self.ny * self.nz
    }

    /// Total y-face velocity count `nx * (ny + 1) * nz`.
    #[must_use]
    pub const fn v_count(&self) -> usize {
        self.nx * (self.ny + 1) * self.nz
    }

    /// Total z-face velocity count `nx * ny * (nz + 1)`.
    #[must_use]
    pub const fn w_count(&self) -> usize {
        self.nx * self.ny * (self.nz + 1)
    }

    /// Linear cell index (`x` fastest, `y`, `z` slowest).
    #[must_use]
    #[inline]
    pub const fn cell_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    /// Linear x-face index (`i in 0..=nx`).
    #[must_use]
    #[inline]
    pub const fn u_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * (self.nx + 1) + i
    }

    /// Linear y-face index (`j in 0..=ny`).
    #[must_use]
    #[inline]
    pub const fn v_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * (self.ny + 1) + j) * self.nx + i
    }

    /// Linear z-face index (`k in 0..=nz`).
    #[must_use]
    #[inline]
    pub const fn w_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    /// World-space centre of cell `(i, j, k)`.
    #[must_use]
    pub fn cell_centre(&self, i: usize, j: usize, k: usize) -> Vec3 {
        Vec3::new(
            self.origin.x + (i as f64 + 0.5) * self.h,
            self.origin.y + (j as f64 + 0.5) * self.h,
            self.origin.z + (k as f64 + 0.5) * self.h,
        )
    }
}

/// Scalar advection discretisation in conservative flux form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvectionScheme {
    /// Second-order upwind with van Leer TVD slope limiter (default: bounded and second-order).
    TvdVanLeer,
    /// Second-order central flux (Harlow & Welch, matches `docs/research/fluids/cavity.py`).
    Central,
    /// First-order upwind (provided as a convergence-order control arm).
    UpwindFirstOrder,
}

/// Pressure Poisson–Helmholtz linear solver choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PressureSolver {
    /// Multigrid-preconditioned conjugate gradient (recommended on CPU `f64`).
    Mgpcg {
        /// Maximum PCG iterations.
        max_iters: usize,
        /// Relative/absolute L-infinity residual stopping tolerance on `A p - rhs`.
        tol: f64,
        /// Pre-smoothing sweeps per V-cycle level.
        pre_smooth: usize,
        /// Post-smoothing sweeps per V-cycle level.
        post_smooth: usize,
        /// Red-Black sweeps on the coarsest grid.
        coarsest_smooth: usize,
    },
    /// Diagonal (Jacobi) preconditioned conjugate gradient.
    Pcg {
        /// Maximum PCG iterations.
        max_iters: usize,
        /// Residual L-infinity tolerance.
        tol: f64,
    },
    /// Standalone geometric Red-Black Multigrid V-cycle (exact CPU twin of GPU V-cycle).
    Multigrid {
        /// Number of V-cycles per step.
        v_cycles: usize,
        /// Pre-smoothing Red-Black sweeps per level.
        pre_smooth: usize,
        /// Post-smoothing Red-Black sweeps per level.
        post_smooth: usize,
        /// Red-Black sweeps on the coarsest grid.
        coarsest_smooth: usize,
        /// SOR relaxation factor (`1.0` for standard Red-Black Gauss–Seidel).
        omega: f64,
    },
    /// Plain Red-Black SOR iterations on the finest grid.
    RbSor {
        /// Number of full Red+Black sweeps.
        iterations: usize,
        /// Over-relaxation parameter in `(0, 2)`.
        omega: f64,
    },
}

impl Default for PressureSolver {
    fn default() -> Self {
        Self::Mgpcg { max_iters: 32, tol: 1e-12, pre_smooth: 2, post_smooth: 2, coarsest_smooth: 24 }
    }
}

/// Outer domain boundary face identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallFace {
    /// Minimum-x boundary (`i = 0`).
    XMin,
    /// Maximum-x boundary (`i = nx`).
    XMax,
    /// Minimum-y boundary (`j = 0`).
    YMin,
    /// Maximum-y boundary (`j = ny`).
    YMax,
    /// Minimum-z boundary (`k = 0`).
    ZMin,
    /// Maximum-z boundary (`k = nz`).
    ZMax,
}

/// Thermal boundary condition applied to an outer domain wall of [`MacGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ThermalBoundary {
    /// Homogeneous Neumann (`d(theta)/dn = 0`, zero conductive flux across the wall).
    #[default]
    Adiabatic,
    /// Isothermal Dirichlet boundary (`theta = theta_wall` via the half-cell ghost-node diffusive
    /// flux `2 * kappa * (theta_wall - theta_cell) / h`, yielding boundary cell tendency
    /// `2 * kappa * (theta_wall - theta_cell) / h^2`).
    Dirichlet(f64),
}

impl ThermalBoundary {
    fn validate(self, face_name: &str) -> Result<(), FluidError> {
        if let Self::Dirichlet(theta_wall) = self
            && !theta_wall.is_finite()
        {
            return Err(FluidError::InvalidParams(format!(
                "Dirichlet wall temperature on {face_name} must be finite, got {theta_wall}"
            )));
        }
        Ok(())
    }
}

/// Thermal boundary conditions on all six outer domain walls (`-x, +x, -y, +y, -z, +z`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DomainThermalBoundaries {
    /// Boundary at `x = origin.x`.
    pub x_min: ThermalBoundary,
    /// Boundary at `x = origin.x + nx * h`.
    pub x_max: ThermalBoundary,
    /// Boundary at `y = origin.y`.
    pub y_min: ThermalBoundary,
    /// Boundary at `y = origin.y + ny * h`.
    pub y_max: ThermalBoundary,
    /// Boundary at `z = origin.z`.
    pub z_min: ThermalBoundary,
    /// Boundary at `z = origin.z + nz * h`.
    pub z_max: ThermalBoundary,
}

impl DomainThermalBoundaries {
    /// All six domain walls adiabatic (`d(theta)/dn = 0`).
    #[must_use]
    pub const fn adiabatic() -> Self {
        Self {
            x_min: ThermalBoundary::Adiabatic,
            x_max: ThermalBoundary::Adiabatic,
            y_min: ThermalBoundary::Adiabatic,
            y_max: ThermalBoundary::Adiabatic,
            z_min: ThermalBoundary::Adiabatic,
            z_max: ThermalBoundary::Adiabatic,
        }
    }

    /// Differentially heated cavity walls: isothermal `theta_hot` at `x_min`, `theta_cold` at
    /// `x_max`, and adiabatic on `-y/+y/-z/+z`.
    #[must_use]
    pub const fn differentially_heated_x(theta_hot: f64, theta_cold: f64) -> Self {
        Self {
            x_min: ThermalBoundary::Dirichlet(theta_hot),
            x_max: ThermalBoundary::Dirichlet(theta_cold),
            y_min: ThermalBoundary::Adiabatic,
            y_max: ThermalBoundary::Adiabatic,
            z_min: ThermalBoundary::Adiabatic,
            z_max: ThermalBoundary::Adiabatic,
        }
    }

    /// Returns `true` when every domain face is [`ThermalBoundary::Adiabatic`].
    #[must_use]
    pub const fn is_all_adiabatic(&self) -> bool {
        matches!(
            (self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max),
            (
                ThermalBoundary::Adiabatic,
                ThermalBoundary::Adiabatic,
                ThermalBoundary::Adiabatic,
                ThermalBoundary::Adiabatic,
                ThermalBoundary::Adiabatic,
                ThermalBoundary::Adiabatic,
            )
        )
    }

    /// Validates all wall temperatures for finiteness.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any Dirichlet wall temperature is non-finite.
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

/// Tangential velocity boundary condition override on an outer domain wall.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WallSlip {
    /// Inherit [`FluidParams::no_slip`].
    #[default]
    FromParams,
    /// Tangential no-slip (`u_tangential = 0` via ghost reflection `-u_cell`).
    NoSlip,
    /// Tangential free-slip (`d(u_tangential)/dn = 0` via ghost reflection `+u_cell`).
    FreeSlip,
}

/// Per-face tangential velocity boundary conditions on all six outer domain walls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainWallSlip {
    /// Tangential slip at `x = origin.x`.
    pub x_min: WallSlip,
    /// Tangential slip at `x = origin.x + nx * h`.
    pub x_max: WallSlip,
    /// Tangential slip at `y = origin.y`.
    pub y_min: WallSlip,
    /// Tangential slip at `y = origin.y + ny * h`.
    pub y_max: WallSlip,
    /// Tangential slip at `z = origin.z`.
    pub z_min: WallSlip,
    /// Tangential slip at `z = origin.z + nz * h`.
    pub z_max: WallSlip,
}

impl DomainWallSlip {
    /// Free-slip on the `-y` and `+y` faces and `FromParams` on `-x, +x, -z, +z` (for 2D `(nx, 1, nz)`
    /// vertical-plane slabs).
    #[must_use]
    pub const fn slab_y_free_slip() -> Self {
        Self {
            x_min: WallSlip::FromParams,
            x_max: WallSlip::FromParams,
            y_min: WallSlip::FreeSlip,
            y_max: WallSlip::FreeSlip,
            z_min: WallSlip::FromParams,
            z_max: WallSlip::FromParams,
        }
    }

    /// Resolves whether tangential no-slip applies on `face`.
    #[must_use]
    #[inline]
    pub const fn is_no_slip(&self, face: WallFace, default_no_slip: bool) -> bool {
        let slip = match face {
            WallFace::XMin => self.x_min,
            WallFace::XMax => self.x_max,
            WallFace::YMin => self.y_min,
            WallFace::YMax => self.y_max,
            WallFace::ZMin => self.z_min,
            WallFace::ZMax => self.z_max,
        };
        match slip {
            WallSlip::FromParams => default_no_slip,
            WallSlip::NoSlip => true,
            WallSlip::FreeSlip => false,
        }
    }

    /// Returns `true` when all six domain faces match `default_no_slip`.
    #[must_use]
    pub const fn is_uniform(&self, default_no_slip: bool) -> bool {
        self.is_no_slip(WallFace::XMin, default_no_slip) == default_no_slip
            && self.is_no_slip(WallFace::XMax, default_no_slip) == default_no_slip
            && self.is_no_slip(WallFace::YMin, default_no_slip) == default_no_slip
            && self.is_no_slip(WallFace::YMax, default_no_slip) == default_no_slip
            && self.is_no_slip(WallFace::ZMin, default_no_slip) == default_no_slip
            && self.is_no_slip(WallFace::ZMax, default_no_slip) == default_no_slip
    }
}

/// Time integration scheme for [`MacGrid::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimeIntegrator {
    /// First-order explicit forward Euler with pressure projection per step.
    #[default]
    ForwardEuler,
    /// Second-order strong-stability-preserving Runge-Kutta (Heun), projected per stage.
    SspRk2,
    /// Third-order strong-stability-preserving Runge-Kutta (Shu–Osher), projected per stage.
    SspRk3,
}

/// Physical and numerical parameters for [`MacGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidParams {
    /// Kinematic viscosity `nu`, `m^2/s`.
    pub nu: f64,
    /// Thermal diffusivity `kappa`, `m^2/s`.
    pub kappa: f64,
    /// Gravitational acceleration magnitude `g`, `m/s^2` (acting in `-z`, buoyancy in `+z`).
    pub gravity: f64,
    /// Thermal expansion coefficient `beta`, `1/K`.
    pub beta: f64,
    /// Reference background density `rho_0`, `kg/m^3`.
    pub rho0: f64,
    /// Optional Helmholtz coefficient `lambda <= 0` in `div(a grad p) + lambda * p = (1/dt) div u*`
    /// (`fluids.md` §8: `lambda = -1/(rho_0 * c^2 * dt^2)` for slow compressibility, `0.0` default).
    pub helmholtz_lambda: f64,
    /// Conservative flux-form advection scheme.
    pub advect_scheme: AdvectionScheme,
    /// Pressure Poisson solver configuration.
    pub pressure_solver: PressureSolver,
    /// Enforce tangential no-slip (`true`, ghost reflection `-u`) or free-slip (`false`) on walls.
    pub no_slip: bool,
    /// Thermal boundary conditions on the six outer domain walls (default: all adiabatic).
    pub thermal_bc: DomainThermalBoundaries,
    /// Per-face tangential velocity boundary condition overrides (default: inherit `no_slip`).
    pub wall_slip: DomainWallSlip,
    /// Time integration scheme (default: `ForwardEuler`).
    pub time_integrator: TimeIntegrator,
    /// Deliberately broken control arm: when `true`, scalar advection uses non-conservative
    /// `u · grad(theta)` instead of flux divergence `div(u theta)`. Must stay `false` in
    /// production runs.
    pub non_conservative_scalar_control: bool,
}

impl Default for FluidParams {
    fn default() -> Self {
        Self {
            nu: 1.5e-5,
            kappa: 2.1e-5,
            gravity: crate::constants::LOCAL_GRAVITY,
            beta: 1.0 / 293.15,
            rho0: 1.204,
            helmholtz_lambda: 0.0,
            advect_scheme: AdvectionScheme::TvdVanLeer,
            pressure_solver: PressureSolver::default(),
            no_slip: true,
            thermal_bc: DomainThermalBoundaries::adiabatic(),
            wall_slip: DomainWallSlip::default(),
            time_integrator: TimeIntegrator::ForwardEuler,
            non_conservative_scalar_control: false,
        }
    }
}

impl FluidParams {
    /// Validates physical and solver parameters.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is non-finite or out of range.
    pub fn validate(&self) -> Result<(), FluidError> {
        let finite = [
            ("nu", self.nu),
            ("kappa", self.kappa),
            ("gravity", self.gravity),
            ("beta", self.beta),
            ("rho0", self.rho0),
            ("helmholtz_lambda", self.helmholtz_lambda),
        ];
        for (name, val) in finite {
            if !val.is_finite() {
                return Err(FluidError::InvalidParams(format!("{name} must be finite, got {val}")));
            }
        }
        if self.nu < 0.0 || self.kappa < 0.0 {
            return Err(FluidError::InvalidParams("viscosity and diffusivity must be >= 0".into()));
        }
        if self.rho0 <= 0.0 {
            return Err(FluidError::InvalidParams("reference density rho0 must be > 0".into()));
        }
        if self.helmholtz_lambda > 0.0 {
            return Err(FluidError::InvalidParams(
                "helmholtz_lambda must be <= 0.0 for SPD pressure operator".into(),
            ));
        }
        self.thermal_bc.validate()?;
        if self.helmholtz_lambda != 0.0 && self.time_integrator != TimeIntegrator::ForwardEuler {
            return Err(FluidError::InvalidParams(
                "non-zero helmholtz_lambda is only supported with TimeIntegrator::ForwardEuler".into(),
            ));
        }
        Ok(())
    }
}

/// Solid cell occupancy and open-face fraction masks (`ax, ay, az`) on a [`FluidDims`] grid.
#[derive(Clone, Debug, PartialEq)]
pub struct SolidMask {
    /// Grid dimensions this mask matches.
    pub dims: FluidDims,
    /// Per-cell solid flag (`0` = fluid, `1` = solid), length `nx * ny * nz`.
    pub solid: Vec<u8>,
    /// Open-face fractions on x-faces in `[0.0, 1.0]`, length `(nx + 1) * ny * nz`.
    pub ax: Vec<f64>,
    /// Open-face fractions on y-faces in `[0.0, 1.0]`, length `nx * (ny + 1) * nz`.
    pub ay: Vec<f64>,
    /// Open-face fractions on z-faces in `[0.0, 1.0]`, length `nx * ny * (nz + 1)`.
    pub az: Vec<f64>,
    /// Fluid cell volume fractions in `[0.0, 1.0]`, length `nx * ny * nz`.
    pub vol_frac: Vec<f64>,
}

impl SolidMask {
    /// Creates an empty sealed domain box: all interior cells fluid, all six domain boundary
    /// planes closed (`0.0` face fraction).
    #[must_use]
    pub fn sealed_box(dims: FluidDims) -> Self {
        let solid = vec![0u8; dims.cell_count()];
        Self::from_solid_cells(dims, &solid).expect("sealed_box dims match")
    }

    /// Builds open-face and volume fraction masks from binary solid cell flags (`0` fluid, non-zero
    /// solid), sealing the outer box walls (`i=0, nx`, `j=0, ny`, `k=0, nz`) and any face touching
    /// a solid cell.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `solid.len() != dims.cell_count()`.
    pub fn from_solid_cells(dims: FluidDims, solid: &[u8]) -> Result<Self, FluidError> {
        if solid.len() != dims.cell_count() {
            return Err(FluidError::MaskMismatch(format!(
                "solid length {} != expected {}",
                solid.len(),
                dims.cell_count()
            )));
        }
        let solid_norm: Vec<u8> = solid.iter().map(|&s| u8::from(s != 0)).collect();
        let vol_frac: Vec<f64> = solid_norm.iter().map(|&s| if s == 0 { 1.0 } else { 0.0 }).collect();

        let mut ax = vec![0.0; dims.u_count()];
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 1..dims.nx {
                    let open = solid_norm[dims.cell_idx(i - 1, j, k)] == 0
                        && solid_norm[dims.cell_idx(i, j, k)] == 0;
                    ax[dims.u_idx(i, j, k)] = if open { 1.0 } else { 0.0 };
                }
            }
        }

        let mut ay = vec![0.0; dims.v_count()];
        for k in 0..dims.nz {
            for j in 1..dims.ny {
                for i in 0..dims.nx {
                    let open = solid_norm[dims.cell_idx(i, j - 1, k)] == 0
                        && solid_norm[dims.cell_idx(i, j, k)] == 0;
                    ay[dims.v_idx(i, j, k)] = if open { 1.0 } else { 0.0 };
                }
            }
        }

        let mut az = vec![0.0; dims.w_count()];
        for k in 1..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let open = solid_norm[dims.cell_idx(i, j, k - 1)] == 0
                        && solid_norm[dims.cell_idx(i, j, k)] == 0;
                    az[dims.w_idx(i, j, k)] = if open { 1.0 } else { 0.0 };
                }
            }
        }

        Ok(Self { dims, solid: solid_norm, ax, ay, az, vol_frac })
    }

    /// Maps resident world [`ChunkCells`] on `world_grid` into a [`SolidMask`] covering `dims`.
    ///
    /// A fluid cell is marked solid when its world-space centre falls inside any occupied voxel leaf
    /// of the supplied chunks. When `dims.h == world_grid.pitch` and `dims.origin` is aligned to
    /// world cells, this is an exact 1-to-1 voxel-to-fluid occupancy mapping.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `world_grid.pitch <= 0.0` or is non-finite.
    pub fn from_world_chunks<'a>(
        dims: FluidDims,
        world_grid: &WorldGrid,
        chunks: impl IntoIterator<Item = &'a ChunkCells>,
    ) -> Result<Self, FluidError> {
        if !world_grid.pitch.is_finite() || world_grid.pitch <= 0.0 {
            return Err(FluidError::InvalidDims("world_grid pitch must be positive and finite".into()));
        }
        let mut solid = vec![0u8; dims.cell_count()];
        let wp = world_grid.pitch;
        let inv_h = 1.0 / dims.h;
        let grid_hi = Vec3::new(
            dims.origin.x + dims.nx as f64 * dims.h,
            dims.origin.y + dims.ny as f64 * dims.h,
            dims.origin.z + dims.nz as f64 * dims.h,
        );

        for chunk in chunks {
            let cbox = world_grid.chunk_box(chunk.key);
            if cbox.hi.x <= dims.origin.x
                || cbox.lo.x >= grid_hi.x
                || cbox.hi.y <= dims.origin.y
                || cbox.lo.y >= grid_hi.y
                || cbox.hi.z <= dims.origin.z
                || cbox.lo.z >= grid_hi.z
            {
                continue;
            }
            for leaf in &chunk.leaves {
                let [lx, ly, lz] = decode(leaf.key);
                let side = f64::from(1u32 << leaf.level) * wp;
                let min_x = cbox.lo.x + f64::from(lx) * wp;
                let min_y = cbox.lo.y + f64::from(ly) * wp;
                let min_z = cbox.lo.z + f64::from(lz) * wp;
                let max_x = min_x + side;
                let max_y = min_y + side;
                let max_z = min_z + side;

                // Fluid cell centre is origin + (i + 0.5) * h; it lies in [min, max) iff
                // (min - origin)/h - 0.5 <= i < (max - origin)/h - 0.5.
                let i0 = ((min_x - dims.origin.x) * inv_h - 0.5).ceil().max(0.0) as isize;
                let j0 = ((min_y - dims.origin.y) * inv_h - 0.5).ceil().max(0.0) as isize;
                let k0 = ((min_z - dims.origin.z) * inv_h - 0.5).ceil().max(0.0) as isize;
                let i1 = ((max_x - dims.origin.x) * inv_h - 0.5).ceil().min(dims.nx as f64) as isize;
                let j1 = ((max_y - dims.origin.y) * inv_h - 0.5).ceil().min(dims.ny as f64) as isize;
                let k1 = ((max_z - dims.origin.z) * inv_h - 0.5).ceil().min(dims.nz as f64) as isize;

                if i0 >= i1 || j0 >= j1 || k0 >= k1 {
                    continue;
                }
                for k in (k0 as usize)..(k1 as usize) {
                    for j in (j0 as usize)..(j1 as usize) {
                        for i in (i0 as usize)..(i1 as usize) {
                            let c = dims.cell_centre(i, j, k);
                            if c.x >= min_x
                                && c.x < max_x
                                && c.y >= min_y
                                && c.y < max_y
                                && c.z >= min_z
                                && c.z < max_z
                            {
                                solid[dims.cell_idx(i, j, k)] = 1;
                            }
                        }
                    }
                }
            }
        }

        Self::from_solid_cells(dims, &solid)
    }

    /// Number of solid cells.
    #[must_use]
    pub fn solid_count(&self) -> usize {
        self.solid.iter().filter(|&&s| s != 0).count()
    }
}

/// Scalar arithmetic abstraction implemented for `f64` and `f32` so the two CPU twins execute
/// the identical discrete MAC equations without code duplication.
pub trait FluidScalar: Copy + Default + PartialOrd + fmt::Debug + 'static {
    /// Additive identity.
    const ZERO: Self;
    /// Multiplicative identity.
    const ONE: Self;
    /// `0.5`.
    const HALF: Self;
    /// `2.0`.
    const TWO: Self;
    /// `4.0`.
    const FOUR: Self;
    /// `6.0`.
    const SIX: Self;
    /// Guard threshold for slope denominators.
    const EPS_SLOPE: Self;
    /// Guard threshold for zero-diagonal isolated cells.
    const EPS_DIAG: Self;

    /// Converts from `f64`.
    fn from_f64(v: f64) -> Self;
    /// Converts to `f64`.
    fn to_f64(self) -> f64;
    /// Addition.
    fn add(self, rhs: Self) -> Self;
    /// Subtraction.
    fn sub(self, rhs: Self) -> Self;
    /// Multiplication.
    fn mul(self, rhs: Self) -> Self;
    /// Division.
    fn div(self, rhs: Self) -> Self;
    /// Negation.
    fn neg(self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Maximum.
    fn vmax(self, rhs: Self) -> Self;
}

/// NaN-propagating maximum for scalar reductions.
#[inline]
pub(crate) fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

impl FluidScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const TWO: Self = 2.0;
    const FOUR: Self = 4.0;
    const SIX: Self = 6.0;
    const EPS_SLOPE: Self = 1e-20;
    const EPS_DIAG: Self = 1e-12;

    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline]
    fn vmax(self, rhs: Self) -> Self {
        self.max(rhs)
    }
}

impl FluidScalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const TWO: Self = 2.0;
    const FOUR: Self = 4.0;
    const SIX: Self = 6.0;
    const EPS_SLOPE: Self = 1e-12;
    const EPS_DIAG: Self = 1e-10;

    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline]
    fn vmax(self, rhs: Self) -> Self {
        self.max(rhs)
    }
}

/// Uniform 3D staggered MAC fluid grid state (`T` = `f64` or `f32`).
#[derive(Clone, Debug)]
pub struct MacGrid<T: FluidScalar> {
    /// Grid dimensions and world placement.
    pub dims: FluidDims,
    /// Physical and solver parameters.
    pub params: FluidParams,
    /// Solid cell and open-face masks.
    pub mask: SolidMask,
    /// X-face velocity (`(nx+1)*ny*nz`), m/s.
    pub u: Vec<T>,
    /// Y-face velocity (`nx*(ny+1)*nz`), m/s.
    pub v: Vec<T>,
    /// Z-face velocity (`nx*ny*(nz+1)`), m/s.
    pub w: Vec<T>,
    /// Cell-centred temperature anomaly `theta = T - T_0`, K.
    pub theta: Vec<T>,
    /// Cell-centred kinematic pressure perturbation `p' / rho_0`, `m^2/s^2`.
    pub p: Vec<T>,
    /// Last computed discrete divergence `div u`, `1/s`.
    pub div: Vec<T>,
    /// Prebuilt multigrid hierarchy matching `mask`.
    mg: pressure::MultigridHierarchy<T>,
    // Reusable scratch buffers to avoid per-step heap allocations.
    u_tmp: Vec<T>,
    v_tmp: Vec<T>,
    w_tmp: Vec<T>,
    theta_tmp: Vec<T>,
    rhs: Vec<T>,
    rk_u: Vec<T>,
    rk_v: Vec<T>,
    rk_w: Vec<T>,
    rk_theta: Vec<T>,
    /// Optional broken control arm: skip pressure projection step when `true`.
    pub skip_projection_control: bool,
}

/// Double-precision CPU twin.
pub type FluidGridF64 = MacGrid<f64>;
/// Single-precision CPU twin (exact reference for GPU `f32` parity).
pub type FluidGridF32 = MacGrid<f32>;

/// Per-step diagnostics returned by [`MacGrid::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Directional Courant number `dt * max_cell sum_d |u_d| / h` before advancing.
    pub courant: f64,
    /// Maximum `|div u*|` prior to pressure projection, `1/s`.
    pub max_div_before: f64,
    /// Maximum `|div u|` after pressure projection, `1/s`.
    pub max_div_after: f64,
    /// Pressure solver statistics.
    pub pressure: PressureStats,
}

/// Per-step diagnostics returned by [`MacGrid::step_with_moving_bodies`] and
/// [`MacGrid::step_with_stamped`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovingBodyStepReport {
    /// Core projection step report (`courant`, `max_div_before`, `max_div_after`, `pressure`).
    pub step: StepReport,
    /// Sum of Poisson right-hand side `sum_fluid rhs` prior to compatibility mean subtraction.
    pub rhs_sum: f64,
    /// Total stamped solid volume `sum(f_s) * h^3`, cubic metres.
    pub displaced_volume: f64,
    /// Total fluid + displaced-body mass `sum(vol_frac * rho_fluid + solid_density) * h^3`, kg.
    pub total_mass_kg: f64,
}

impl<T: FluidScalar> MacGrid<T> {
    /// Creates a quiescent fluid state (`u = v = w = 0`, `theta = 0`, `p = 0`) with `mask`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `params` fail validation or `mask.dims != dims`.
    pub fn new(dims: FluidDims, params: FluidParams, mask: SolidMask) -> Result<Self, FluidError> {
        params.validate()?;
        if mask.dims != dims {
            return Err(FluidError::MaskMismatch("SolidMask dimensions do not match FluidDims".into()));
        }
        let c = dims.cell_count();
        let uc = dims.u_count();
        let vc = dims.v_count();
        let wc = dims.w_count();
        let mg = pressure::MultigridHierarchy::build(dims, &mask);
        Ok(Self {
            dims,
            params,
            mask,
            u: vec![T::ZERO; uc],
            v: vec![T::ZERO; vc],
            w: vec![T::ZERO; wc],
            theta: vec![T::ZERO; c],
            p: vec![T::ZERO; c],
            div: vec![T::ZERO; c],
            mg,
            u_tmp: vec![T::ZERO; uc],
            v_tmp: vec![T::ZERO; vc],
            w_tmp: vec![T::ZERO; wc],
            theta_tmp: vec![T::ZERO; c],
            rhs: vec![T::ZERO; c],
            rk_u: Vec::new(),
            rk_v: Vec::new(),
            rk_w: Vec::new(),
            rk_theta: Vec::new(),
            skip_projection_control: false,
        })
    }

    /// Replaces the solid mask and rebuilds the multigrid hierarchy, zeroing velocity on closed
    /// faces and pressure/temperature inside solid cells.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `mask.dims != self.dims`.
    pub fn set_mask(&mut self, mask: SolidMask) -> Result<(), FluidError> {
        if mask.dims != self.dims {
            return Err(FluidError::MaskMismatch("SolidMask dimensions do not match grid".into()));
        }
        self.mg = pressure::MultigridHierarchy::build(self.dims, &mask);
        self.mask = mask;
        self.enforce_solid_zeros();
        Ok(())
    }

    /// Zeroes velocities on closed faces (`a_f == 0`) and scalar fields inside solid cells.
    pub fn enforce_solid_zeros(&mut self) {
        for (idx, &a) in self.mask.ax.iter().enumerate() {
            if a <= 0.0 {
                self.u[idx] = T::ZERO;
            }
        }
        for (idx, &a) in self.mask.ay.iter().enumerate() {
            if a <= 0.0 {
                self.v[idx] = T::ZERO;
            }
        }
        for (idx, &a) in self.mask.az.iter().enumerate() {
            if a <= 0.0 {
                self.w[idx] = T::ZERO;
            }
        }
        for (idx, &s) in self.mask.solid.iter().enumerate() {
            if s != 0 {
                self.theta[idx] = T::ZERO;
                self.p[idx] = T::ZERO;
                self.div[idx] = T::ZERO;
            }
        }
    }

    /// Seeds a spherical temperature anomaly `theta += delta_theta` inside `radius` around `centre`.
    pub fn add_thermal_blob(&mut self, centre: Vec3, radius: f64, delta_theta: f64) {
        let r2 = radius * radius;
        let dt_val = T::from_f64(delta_theta);
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let idx = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[idx] != 0 {
                        continue;
                    }
                    let c = self.dims.cell_centre(i, j, k);
                    let dx = c.x - centre.x;
                    let dy = c.y - centre.y;
                    let dz = c.z - centre.z;
                    if dx * dx + dy * dy + dz * dz <= r2 {
                        self.theta[idx] = self.theta[idx].add(dt_val);
                    }
                }
            }
        }
    }

    /// Total scalar mass integral `sum(vol_frac * theta) * h^3` (`K · m^3`, proportional to total
    /// thermal energy / density anomaly `-rho_0 * beta * sum(theta) * h^3`).
    #[must_use]
    pub fn scalar_mass(&self) -> f64 {
        let mut sum = 0.0;
        for (idx, &th) in self.theta.iter().enumerate() {
            if self.mask.solid[idx] == 0 {
                sum += self.mask.vol_frac[idx] * th.to_f64();
            }
        }
        sum * self.dims.h * self.dims.h * self.dims.h
    }

    /// Total density anomaly integral `sum(-rho_0 * beta * vol_frac * theta) * h^3`, kg.
    #[must_use]
    pub fn density_anomaly_mass_kg(&self) -> f64 {
        -self.params.rho0 * self.params.beta * self.scalar_mass()
    }

    /// Thermal-anomaly-weighted mean vertical coordinate `z_mean`, metres (returns `0.0` if total
    /// `theta` weight is zero).
    #[must_use]
    pub fn mean_theta_z(&self) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for k in 0..self.dims.nz {
            let z = self.dims.origin.z + (k as f64 + 0.5) * self.dims.h;
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let idx = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[idx] == 0 {
                        let v = self.theta[idx].to_f64();
                        if v.is_nan() {
                            return f64::NAN;
                        }
                        let w = v.max(0.0);
                        num += w * z;
                        den += w;
                    }
                }
            }
        }
        if den > 0.0 { num / den } else { 0.0 }
    }

    /// Trilinearly interpolates a cell-centred scalar field (`theta` or `p`) at world position
    /// `pos`, clamping to the fluid grid domain and excluding solid cells when at least one
    /// surrounding corner is fluid.
    fn sample_cell_scalar_trilinear(&self, field: &[T], pos: Vec3) -> f64 {
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            return 0.0;
        }
        let inv_h = 1.0 / self.dims.h;
        let gx = (pos.x - self.dims.origin.x) * inv_h - 0.5;
        let gy = (pos.y - self.dims.origin.y) * inv_h - 0.5;
        let gz = (pos.z - self.dims.origin.z) * inv_h - 0.5;
        let (i0, i1, fx) = axis_bracket(gx, self.dims.nx);
        let (j0, j1, fy) = axis_bracket(gy, self.dims.ny);
        let (k0, k1, fz) = axis_bracket(gz, self.dims.nz);
        let wx = [1.0 - fx, fx];
        let wy = [1.0 - fy, fy];
        let wz = [1.0 - fz, fz];
        let is_arr = [i0, i1];
        let js_arr = [j0, j1];
        let ks_arr = [k0, k1];
        let mut sum = 0.0;
        let mut weight = 0.0;
        for (kz, &k) in ks_arr.iter().enumerate() {
            for (jy, &j) in js_arr.iter().enumerate() {
                for (ix, &i) in is_arr.iter().enumerate() {
                    let idx = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[idx] == 0 {
                        let w = wx[ix] * wy[jy] * wz[kz];
                        if w > 0.0 {
                            sum += w * field[idx].to_f64();
                            weight += w;
                        }
                    }
                }
            }
        }
        if weight > 0.0 { sum / weight } else { 0.0 }
    }

    /// Trilinearly interpolates cell-centred temperature anomaly `theta = T - T_0` (K) at world
    /// position `pos`, clamping to the fluid grid domain and excluding solid cells when at least one
    /// surrounding corner is fluid.
    #[must_use]
    pub fn sample_theta_trilinear(&self, pos: Vec3) -> f64 {
        self.sample_cell_scalar_trilinear(&self.theta, pos)
    }

    /// Trilinearly interpolates cell-centred kinematic pressure perturbation `p' / rho_0` (`m^2/s^2`)
    /// at world position `pos`, clamping to the fluid grid domain and excluding solid cells when at
    /// least one surrounding corner is fluid.
    #[must_use]
    pub fn sample_pressure_trilinear(&self, pos: Vec3) -> f64 {
        self.sample_cell_scalar_trilinear(&self.p, pos)
    }

    /// Returns `true` when world position `pos` lies inside the grid domain and its containing
    /// cell is fluid (`solid == 0`).
    #[must_use]
    pub fn is_fluid_at(&self, pos: Vec3) -> bool {
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            return false;
        }
        let inv_h = 1.0 / self.dims.h;
        let gx = (pos.x - self.dims.origin.x) * inv_h;
        let gy = (pos.y - self.dims.origin.y) * inv_h;
        let gz = (pos.z - self.dims.origin.z) * inv_h;
        if gx < 0.0
            || gx >= (self.dims.nx as f64)
            || gy < 0.0
            || gy >= (self.dims.ny as f64)
            || gz < 0.0
            || gz >= (self.dims.nz as f64)
        {
            return false;
        }
        let i = (gx.floor() as usize).min(self.dims.nx - 1);
        let j = (gy.floor() as usize).min(self.dims.ny - 1);
        let k = (gz.floor() as usize).min(self.dims.nz - 1);
        self.mask.solid[self.dims.cell_idx(i, j, k)] == 0
    }

    /// Trilinearly interpolates the staggered MAC face velocities `(u, v, w)` (`m/s`) at world
    /// position `pos`, clamping each component's staggered lattice to the domain bounds.
    #[must_use]
    pub fn sample_velocity_trilinear(&self, pos: Vec3) -> Vec3 {
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            return Vec3::ZERO;
        }
        let inv_h = 1.0 / self.dims.h;
        let ux = (pos.x - self.dims.origin.x) * inv_h;
        let uy = (pos.y - self.dims.origin.y) * inv_h - 0.5;
        let uz = (pos.z - self.dims.origin.z) * inv_h - 0.5;
        let u_val = trilinear_field(ux, uy, uz, self.dims.nx + 1, self.dims.ny, self.dims.nz, |i, j, k| {
            self.u[self.dims.u_idx(i, j, k)].to_f64()
        });

        let vx = (pos.x - self.dims.origin.x) * inv_h - 0.5;
        let vy = (pos.y - self.dims.origin.y) * inv_h;
        let vz = (pos.z - self.dims.origin.z) * inv_h - 0.5;
        let v_val = trilinear_field(vx, vy, vz, self.dims.nx, self.dims.ny + 1, self.dims.nz, |i, j, k| {
            self.v[self.dims.v_idx(i, j, k)].to_f64()
        });

        let wx = (pos.x - self.dims.origin.x) * inv_h - 0.5;
        let wy = (pos.y - self.dims.origin.y) * inv_h - 0.5;
        let wz = (pos.z - self.dims.origin.z) * inv_h;
        let w_val = trilinear_field(wx, wy, wz, self.dims.nx, self.dims.ny, self.dims.nz + 1, |i, j, k| {
            self.w[self.dims.w_idx(i, j, k)].to_f64()
        });

        Vec3::new(u_val, v_val, w_val)
    }

    /// Samples `(temperature_c, wind_velocity_m_s)` at world position `pos` by trilinear
    /// interpolation of `theta` (offset by `ambient_temperature_c`) and staggered `(u, v, w)`.
    #[must_use]
    pub fn sample_medium_trilinear(&self, pos: Vec3, ambient_temperature_c: f64) -> (f64, Vec3) {
        (ambient_temperature_c + self.sample_theta_trilinear(pos), self.sample_velocity_trilinear(pos))
    }

    /// Maximum velocity magnitude across all faces, m/s (propagates `NaN`).
    #[must_use]
    pub fn max_speed(&self) -> f64 {
        let mut m = 0.0_f64;
        for &val in self.u.iter().chain(self.v.iter()).chain(self.w.iter()) {
            m = nan_max(m, val.to_f64().abs());
        }
        m
    }

    /// Maximum normal velocity across closed solid faces (`a_f == 0`). Should always be `0.0`.
    #[must_use]
    pub fn max_solid_face_velocity(&self) -> f64 {
        let mut m = 0.0_f64;
        for (&val, &a) in self.u.iter().zip(self.mask.ax.iter()) {
            if a <= 0.0 {
                m = nan_max(m, val.to_f64().abs());
            }
        }
        for (&val, &a) in self.v.iter().zip(self.mask.ay.iter()) {
            if a <= 0.0 {
                m = nan_max(m, val.to_f64().abs());
            }
        }
        for (&val, &a) in self.w.iter().zip(self.mask.az.iter()) {
            if a <= 0.0 {
                m = nan_max(m, val.to_f64().abs());
            }
        }
        m
    }

    /// Directional Courant number `dt * max_cell (max(|u_lo|,|u_hi|) + max(|v_lo|,|v_hi|) + max(|w_lo|,|w_hi|)) / h`.
    #[must_use]
    pub fn max_directional_courant(&self, dt: f64) -> f64 {
        let mut max_sum = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    if self.mask.solid[self.dims.cell_idx(i, j, k)] != 0 {
                        continue;
                    }
                    let ux = nan_max(
                        self.u[self.dims.u_idx(i, j, k)].to_f64().abs(),
                        self.u[self.dims.u_idx(i + 1, j, k)].to_f64().abs(),
                    );
                    let vy = nan_max(
                        self.v[self.dims.v_idx(i, j, k)].to_f64().abs(),
                        self.v[self.dims.v_idx(i, j + 1, k)].to_f64().abs(),
                    );
                    let wz = nan_max(
                        self.w[self.dims.w_idx(i, j, k)].to_f64().abs(),
                        self.w[self.dims.w_idx(i, j, k + 1)].to_f64().abs(),
                    );
                    max_sum = nan_max(max_sum, ux + vy + wz);
                }
            }
        }
        dt * max_sum / self.dims.h
    }

    /// Checks that `dt > 0`, finite, and `max_directional_courant(dt) < 0.5`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `dt` is invalid or [`FluidError::CflExceeded`]
    /// if `courant` is non-finite or `courant >= 0.5`.
    pub fn check_cfl(&self, dt: f64) -> Result<f64, FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        let courant = self.max_directional_courant(dt);
        if !courant.is_finite() || courant >= MAX_DIRECTIONAL_COURANT {
            return Err(FluidError::CflExceeded { courant, limit: MAX_DIRECTIONAL_COURANT });
        }
        Ok(courant)
    }

    /// Number of active diffusive coordinate axes (`1..=3`), counting a single-cell axis only when
    /// it carries Dirichlet thermal or tangential no-slip wall boundaries.
    #[must_use]
    pub fn active_diffusive_axes(&self) -> usize {
        let axis_active =
            |n: usize, lo_t: ThermalBoundary, hi_t: ThermalBoundary, lo_f: WallFace, hi_f: WallFace| {
                n > 1
                    || !matches!(lo_t, ThermalBoundary::Adiabatic)
                    || !matches!(hi_t, ThermalBoundary::Adiabatic)
                    || self.params.wall_slip.is_no_slip(lo_f, self.params.no_slip)
                    || self.params.wall_slip.is_no_slip(hi_f, self.params.no_slip)
            };
        let x = usize::from(axis_active(
            self.dims.nx,
            self.params.thermal_bc.x_min,
            self.params.thermal_bc.x_max,
            WallFace::XMin,
            WallFace::XMax,
        ));
        let y = usize::from(axis_active(
            self.dims.ny,
            self.params.thermal_bc.y_min,
            self.params.thermal_bc.y_max,
            WallFace::YMin,
            WallFace::YMax,
        ));
        let z = usize::from(axis_active(
            self.dims.nz,
            self.params.thermal_bc.z_min,
            self.params.thermal_bc.z_max,
            WallFace::ZMin,
            WallFace::ZMax,
        ));
        (x + y + z).max(1)
    }

    /// Explicit diffusion number `dt * max(nu, kappa) / h^2` and its strict upper limit
    /// `0.5 / active_diffusive_axes`.
    #[must_use]
    pub fn diffusion_number(&self, dt: f64) -> (f64, f64) {
        let diff_max = nan_max(self.params.nu, self.params.kappa);
        let diffusion = dt * diff_max / (self.dims.h * self.dims.h);
        let limit = 0.5 / self.active_diffusive_axes() as f64;
        (diffusion, limit)
    }

    /// Checks that `dt > 0`, finite, and satisfies the explicit diffusive stability limit
    /// `dt * max(nu, kappa) / h^2 < 0.5 / active_diffusive_axes`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `dt` is non-positive or non-finite, or
    /// [`FluidError::DiffusionLimitExceeded`] if `dt` meets or exceeds the explicit diffusive
    /// stability limit.
    pub fn check_diffusion_stability(&self, dt: f64) -> Result<f64, FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        let (diffusion, limit) = self.diffusion_number(dt);
        if !diffusion.is_finite() || diffusion >= limit {
            return Err(FluidError::DiffusionLimitExceeded { diffusion, limit });
        }
        Ok(diffusion)
    }

    /// Recommends a stable time step satisfying both `courant <= cfl_target` (default `< 0.5`)
    /// and the explicit diffusive limit (`0.15 * h^2 / max(nu, kappa)` in 3D, `0.2 * h^2 / max(nu, kappa)`
    /// on 2D/1D grids). Returns `NaN` if any field velocity, viscosity, diffusivity, or bound is
    /// non-finite, or if `cfl_target <= 0` or `max_dt <= 0`.
    #[must_use]
    pub fn recommended_dt(&self, cfl_target: f64, max_dt: f64) -> f64 {
        if !cfl_target.is_finite() || cfl_target <= 0.0 || !max_dt.is_finite() || max_dt <= 0.0 {
            return f64::NAN;
        }
        let mut max_sum = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    if self.mask.solid[self.dims.cell_idx(i, j, k)] != 0 {
                        continue;
                    }
                    let ux = nan_max(
                        self.u[self.dims.u_idx(i, j, k)].to_f64().abs(),
                        self.u[self.dims.u_idx(i + 1, j, k)].to_f64().abs(),
                    );
                    let vy = nan_max(
                        self.v[self.dims.v_idx(i, j, k)].to_f64().abs(),
                        self.v[self.dims.v_idx(i, j + 1, k)].to_f64().abs(),
                    );
                    let wz = nan_max(
                        self.w[self.dims.w_idx(i, j, k)].to_f64().abs(),
                        self.w[self.dims.w_idx(i, j, k + 1)].to_f64().abs(),
                    );
                    max_sum = nan_max(max_sum, ux + vy + wz);
                }
            }
        }
        let diff_max = nan_max(self.params.nu, self.params.kappa);
        if !max_sum.is_finite() || !diff_max.is_finite() {
            return f64::NAN;
        }
        let adv_dt = if max_sum > 1e-12 { cfl_target * self.dims.h / max_sum } else { max_dt };
        let diff_cfl = if self.active_diffusive_axes() <= 2 { 0.2 } else { 0.15 };
        let diff_dt = if diff_max > 0.0 { diff_cfl * self.dims.h * self.dims.h / diff_max } else { max_dt };
        adv_dt.min(diff_dt).min(max_dt)
    }

    /// Computes discrete divergence `div u` on all fluid cells (`0.0` on solid cells) and
    /// returns `max_cell |div u|` (propagates `NaN`).
    pub fn compute_divergence(&mut self) -> f64 {
        self.compute_divergence_inner(None)
    }

    /// Computes coupled fluid-plus-body discrete divergence `div(a u + (1 - a) u_body)` on all
    /// fluid cells (`0.0` on solid cells) and returns `max_cell |div_total|` (propagates `NaN`, or
    /// returns `NaN` if `stamped.dims != self.dims`).
    pub fn compute_total_divergence(&mut self, stamped: &StampedField) -> f64 {
        if stamped.dims != self.dims {
            return f64::NAN;
        }
        self.compute_divergence_inner(Some(stamped))
    }

    fn compute_divergence_inner(&mut self, stamped: Option<&StampedField>) -> f64 {
        let mask = stamped.map_or(&self.mask, |s| &s.mask);
        let inv_h = T::from_f64(1.0 / self.dims.h);
        let mut max_div = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if mask.solid[c] != 0 {
                        self.div[c] = T::ZERO;
                        continue;
                    }
                    let u_lo = self.dims.u_idx(i, j, k);
                    let u_hi = self.dims.u_idx(i + 1, j, k);
                    let v_lo = self.dims.v_idx(i, j, k);
                    let v_hi = self.dims.v_idx(i, j + 1, k);
                    let w_lo = self.dims.w_idx(i, j, k);
                    let w_hi = self.dims.w_idx(i, j, k + 1);

                    let flux = |a: f64, u: T, ub: Option<f64>| -> T {
                        let fu = T::from_f64(a).mul(u);
                        if let Some(ub_val) = ub
                            && a < 1.0
                            && ub_val != 0.0
                        {
                            fu.add(T::from_f64((1.0 - a) * ub_val))
                        } else {
                            fu
                        }
                    };

                    let fx = flux(mask.ax[u_hi], self.u[u_hi], stamped.map(|s| s.u_body_x[u_hi])).sub(flux(
                        mask.ax[u_lo],
                        self.u[u_lo],
                        stamped.map(|s| s.u_body_x[u_lo]),
                    ));
                    let fy = flux(mask.ay[v_hi], self.v[v_hi], stamped.map(|s| s.u_body_y[v_hi])).sub(flux(
                        mask.ay[v_lo],
                        self.v[v_lo],
                        stamped.map(|s| s.u_body_y[v_lo]),
                    ));
                    let fz = flux(mask.az[w_hi], self.w[w_hi], stamped.map(|s| s.u_body_z[w_hi])).sub(flux(
                        mask.az[w_lo],
                        self.w[w_lo],
                        stamped.map(|s| s.u_body_z[w_lo]),
                    ));
                    let d = fx.add(fy).add(fz).mul(inv_h);
                    self.div[c] = d;
                    max_div = nan_max(max_div, d.to_f64().abs());
                }
            }
        }
        max_div
    }

    /// Applies a pre-stamped [`StampedField`] mask to this grid, initialising any freshly
    /// uncovered fluid cells from their already-fluid neighbours, rebuilding the multigrid
    /// hierarchy, and zeroing velocities on closed faces (`a_f == 0`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `stamped.dims != self.dims`.
    pub fn apply_moving_bodies(&mut self, stamped: &StampedField) -> Result<(), FluidError> {
        if stamped.dims != self.dims {
            return Err(FluidError::MaskMismatch("StampedField dimensions do not match grid".into()));
        }
        let mut uncovered: Vec<(usize, T)> = Vec::new();
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 && stamped.mask.solid[c] == 0 {
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        for nk in k.saturating_sub(1)..=(k + 1).min(nz - 1) {
                            for nj in j.saturating_sub(1)..=(j + 1).min(ny - 1) {
                                for ni in i.saturating_sub(1)..=(i + 1).min(nx - 1) {
                                    let nb = self.dims.cell_idx(ni, nj, nk);
                                    if self.mask.solid[nb] == 0 && stamped.mask.solid[nb] == 0 {
                                        let w = stamped.mask.vol_frac[nb];
                                        num += w * self.theta[nb].to_f64();
                                        den += w;
                                    }
                                }
                            }
                        }
                        if den > 0.0 {
                            uncovered.push((c, T::from_f64(num / den)));
                        }
                    }
                }
            }
        }
        for (c, th) in uncovered {
            self.theta[c] = th;
        }
        self.set_mask(stamped.mask.clone())
    }

    /// Computes the coupled moving-body Poisson right-hand side sum `sum_fluid rhs` without
    /// modifying the grid state (useful for verifying sealed-box flux compatibility).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `stamped.dims != self.dims` or
    /// [`FluidError::InvalidParams`] if `dt` is non-positive or non-finite.
    pub fn moving_body_rhs_sum(&self, stamped: &StampedField, dt: f64) -> Result<f64, FluidError> {
        if stamped.dims != self.dims {
            return Err(FluidError::MaskMismatch("StampedField dimensions do not match grid".into()));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        let inv_h = T::from_f64(1.0 / self.dims.h);
        let scale = T::from_f64(-(self.dims.h * self.dims.h) / dt);
        let use_body = stamped.control != StampControl::ZeroBodyFluxControl;
        let mut sum = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if stamped.mask.solid[c] != 0 {
                        continue;
                    }
                    let d = self.cell_div_for_rhs(stamped, i, j, k, inv_h, use_body);
                    sum += scale.mul(d).to_f64();
                }
            }
        }
        Ok(sum)
    }

    #[inline]
    fn cell_div_for_rhs(
        &self,
        stamped: &StampedField,
        i: usize,
        j: usize,
        k: usize,
        inv_h: T,
        use_body: bool,
    ) -> T {
        let u_lo = self.dims.u_idx(i, j, k);
        let u_hi = self.dims.u_idx(i + 1, j, k);
        let v_lo = self.dims.v_idx(i, j, k);
        let v_hi = self.dims.v_idx(i, j + 1, k);
        let w_lo = self.dims.w_idx(i, j, k);
        let w_hi = self.dims.w_idx(i, j, k + 1);

        let flux = |a: f64, u: T, ub: f64| -> T {
            let fu = T::from_f64(a).mul(u);
            if use_body && a < 1.0 && ub != 0.0 { fu.add(T::from_f64((1.0 - a) * ub)) } else { fu }
        };

        let fx = flux(stamped.mask.ax[u_hi], self.u[u_hi], stamped.u_body_x[u_hi]).sub(flux(
            stamped.mask.ax[u_lo],
            self.u[u_lo],
            stamped.u_body_x[u_lo],
        ));
        let fy = flux(stamped.mask.ay[v_hi], self.v[v_hi], stamped.u_body_y[v_hi]).sub(flux(
            stamped.mask.ay[v_lo],
            self.v[v_lo],
            stamped.u_body_y[v_lo],
        ));
        let fz = flux(stamped.mask.az[w_hi], self.w[w_hi], stamped.u_body_z[w_hi]).sub(flux(
            stamped.mask.az[w_lo],
            self.w[w_lo],
            stamped.u_body_z[w_lo],
        ));
        fx.add(fy).add(fz).mul(inv_h)
    }

    /// Projects the current velocity field onto the moving-body compatibility manifold
    /// `div(a u + (1 - a) u_body) == 0` (or `lambda * dt * p` when `helmholtz_lambda != 0`),
    /// returning `(PressureStats, rhs_sum)`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `stamped.dims != self.dims` or `self.mask != stamped.mask`,
    /// or [`FluidError::InvalidParams`] if `dt` is invalid or sealed-box net flux compatibility fails
    /// (`|sum rhs|` exceeds precision tolerance when `helmholtz_lambda == 0`).
    pub fn project_moving_bodies(
        &mut self,
        stamped: &StampedField,
        dt: f64,
    ) -> Result<(PressureStats, f64), FluidError> {
        if stamped.dims != self.dims {
            return Err(FluidError::MaskMismatch("StampedField dimensions do not match grid".into()));
        }
        if self.mask != stamped.mask {
            return Err(FluidError::MaskMismatch(
                "MacGrid mask does not match StampedField mask; call apply_moving_bodies first".into(),
            ));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }

        let inv_h = T::from_f64(1.0 / self.dims.h);
        let scale = T::from_f64(-(self.dims.h * self.dims.h) / dt);
        let use_body = stamped.control != StampControl::ZeroBodyFluxControl;

        let mut rhs_sum = 0.0_f64;
        let mut rhs_abs_max = 0.0_f64;
        let mut fluid_count = 0usize;

        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        self.rhs[c] = T::ZERO;
                        continue;
                    }
                    let d = self.cell_div_for_rhs(stamped, i, j, k, inv_h, use_body);
                    let r = scale.mul(d);
                    self.rhs[c] = r;
                    let r_f64 = r.to_f64();
                    rhs_sum += r_f64;
                    rhs_abs_max = nan_max(rhs_abs_max, r_f64.abs());
                    fluid_count += 1;
                }
            }
        }

        if self.params.helmholtz_lambda == 0.0 {
            let rel_scale = if std::mem::size_of::<T>() == 8 { 1e-8 } else { 1e-3 };
            let compat_tol = rel_scale * (rhs_abs_max * (fluid_count as f64).sqrt()).max(1.0);
            if !rhs_sum.is_finite() || rhs_sum.abs() > compat_tol {
                return Err(FluidError::InvalidParams(format!(
                    "moving-body flux violates sealed-box compatibility: |sum rhs| = {:.3e} > {compat_tol:.3e}",
                    rhs_sum.abs()
                )));
            }
        }

        let stats = self.solve_and_apply_pressure(dt)?;
        Ok((stats, rhs_sum))
    }

    /// Net volume flux across x-plane `i in 0..=nx`, `sum_{j,k} (a_x u + (1 - a_x) u_body_x) * h^2` (`m^3/s`).
    #[must_use]
    pub fn cross_section_volume_flux_x(&self, stamped: &StampedField, i: usize) -> f64 {
        assert_eq!(stamped.dims, self.dims, "StampedField dimensions do not match grid");
        assert!(i <= self.dims.nx, "x-plane index {i} out of bounds (nx = {})", self.dims.nx);
        let mut sum = 0.0_f64;
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                let idx = self.dims.u_idx(i, j, k);
                let a = stamped.mask.ax[idx];
                let flux = a * self.u[idx].to_f64() + (1.0 - a) * stamped.u_body_x[idx];
                sum += flux;
            }
        }
        sum * self.dims.h * self.dims.h
    }

    /// Net volume flux across y-plane `j in 0..=ny`, `sum_{i,k} (a_y v + (1 - a_y) u_body_y) * h^2` (`m^3/s`).
    #[must_use]
    pub fn cross_section_volume_flux_y(&self, stamped: &StampedField, j: usize) -> f64 {
        assert_eq!(stamped.dims, self.dims, "StampedField dimensions do not match grid");
        assert!(j <= self.dims.ny, "y-plane index {j} out of bounds (ny = {})", self.dims.ny);
        let mut sum = 0.0_f64;
        for k in 0..self.dims.nz {
            for i in 0..self.dims.nx {
                let idx = self.dims.v_idx(i, j, k);
                let a = stamped.mask.ay[idx];
                let flux = a * self.v[idx].to_f64() + (1.0 - a) * stamped.u_body_y[idx];
                sum += flux;
            }
        }
        sum * self.dims.h * self.dims.h
    }

    /// Net volume flux across z-plane `k in 0..=nz`, `sum_{i,j} (a_z w + (1 - a_z) u_body_z) * h^2` (`m^3/s`).
    #[must_use]
    pub fn cross_section_volume_flux_z(&self, stamped: &StampedField, k: usize) -> f64 {
        assert_eq!(stamped.dims, self.dims, "StampedField dimensions do not match grid");
        assert!(k <= self.dims.nz, "z-plane index {k} out of bounds (nz = {})", self.dims.nz);
        let mut sum = 0.0_f64;
        for j in 0..self.dims.ny {
            for i in 0..self.dims.nx {
                let idx = self.dims.w_idx(i, j, k);
                let a = stamped.mask.az[idx];
                let flux = a * self.w[idx].to_f64() + (1.0 - a) * stamped.u_body_z[idx];
                sum += flux;
            }
        }
        sum * self.dims.h * self.dims.h
    }

    /// Signed per-cell displaced-air density anomaly relative to uniform background `rho_0`,
    /// `delta_rho = vol_frac * rho_0 * (1 - beta * theta) - rho_0` (`kg/m^3`), ready for
    /// gravity-read coupling (`TASK-S8-05`).
    #[must_use]
    pub fn displaced_air_density_anomaly(&self, stamped: &StampedField) -> Vec<f64> {
        assert_eq!(stamped.dims, self.dims, "StampedField dimensions do not match grid");
        let rho0 = self.params.rho0;
        let beta = self.params.beta;
        stamped
            .mask
            .vol_frac
            .iter()
            .zip(self.theta.iter())
            .map(|(&vf, &th)| cell_displaced_air_density_anomaly(vf, th.to_f64(), rho0, beta))
            .collect()
    }

    /// Total fluid plus displaced-body mass `sum(vol_frac * rho_fluid + solid_density) * h^3`, kg.
    #[must_use]
    pub fn total_mass_kg(&self, stamped: &StampedField) -> f64 {
        assert_eq!(stamped.dims, self.dims, "StampedField dimensions do not match grid");
        let rho0 = self.params.rho0;
        let beta = self.params.beta;
        let h3 = self.dims.h * self.dims.h * self.dims.h;
        let sum: f64 = stamped
            .mask
            .vol_frac
            .iter()
            .zip(self.theta.iter())
            .zip(stamped.solid_density_kg_m3.iter())
            .map(|((&vf, &th), &rho_s)| vf * rho0 * (1.0 - beta * th.to_f64()) + rho_s)
            .sum();
        sum * h3
    }

    /// Advances the fluid state by one projection step of duration `dt` seconds.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `dt` fails the directional Courant check (`courant >= 0.5`),
    /// violates the explicit diffusive stability limit, or pressure projection fails.
    pub fn step(&mut self, dt: f64) -> Result<StepReport, FluidError> {
        let (report, _) = self.step_inner(dt, None)?;
        Ok(report)
    }

    /// Stamps `bodies` conservatively onto a sealed box and advances one coupled moving-body
    /// projection step of duration `dt` seconds.
    ///
    /// For `TimeIntegrator::SspRk2` and `TimeIntegrator::SspRk3`, body centres advance linearly to
    /// intermediate stage times (`x_0 + v * stage_dt`) and are re-stamped at each stage.
    ///
    /// Note on viscous/momentum walls: explicit momentum advection and viscosity (`nu`) treat
    /// closed solid faces with homogeneous wall velocity (`no_slip` / `free_slip`), while the
    /// moving-body kinematic flux condition `div(a u + (1 - a) u_body) = 0` is enforced strictly
    /// at every pressure projection and carried conservatively in scalar (`theta`) advection.
    ///
    /// # Errors
    /// Returns [`FluidError`] if body validation, stamping, CFL/diffusion stability, compatibility,
    /// or pressure projection fails.
    pub fn step_with_moving_bodies(
        &mut self,
        bodies: &[StampedBody],
        dt: f64,
        control: StampControl,
    ) -> Result<MovingBodyStepReport, FluidError> {
        self.step_with_moving_bodies_with_base(None, bodies, dt, control)
    }

    /// Stamps `bodies` conservatively over an optional static obstacle `base_mask` and advances one
    /// coupled moving-body projection step of duration `dt` seconds.
    ///
    /// Supports `ForwardEuler`, `SspRk2`, and `SspRk3` by advancing moving body centres to
    /// intermediate RK stage times.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `base_mask` mismatches `dims`, body validation fails, stability
    /// checks fail, sealed-box compatibility fails, or pressure projection fails.
    pub fn step_with_moving_bodies_with_base(
        &mut self,
        base_mask: Option<&SolidMask>,
        bodies: &[StampedBody],
        dt: f64,
        control: StampControl,
    ) -> Result<MovingBodyStepReport, FluidError> {
        if let Some(base) = base_mask
            && base.dims != self.dims
        {
            return Err(FluidError::MaskMismatch("base SolidMask dimensions do not match grid".into()));
        }
        let stamped0 = stamp::stamp_bodies_with_base(self.dims, base_mask, bodies, control)?;
        match self.params.time_integrator {
            TimeIntegrator::ForwardEuler => self.step_with_stamped(&stamped0, dt),
            TimeIntegrator::SspRk2 | TimeIntegrator::SspRk3 => {
                self.step_moving_bodies_rk(base_mask, bodies, stamped0, dt, control)
            }
        }
    }

    /// Applies a pre-stamped [`StampedField`] and advances one coupled moving-body projection step
    /// of duration `dt` seconds.
    ///
    /// Note on viscous/momentum walls: explicit momentum advection and viscosity (`nu`) treat
    /// closed solid faces with homogeneous wall velocity (`no_slip` / `free_slip`), while scalar
    /// (`theta`) advection uses the coupled moving-body flux `a u + (1 - a) u_body` with
    /// conservative small-cell flux redistribution (`vol_frac >= 0.5`).
    ///
    /// # Errors
    /// Returns [`FluidError`] if `stamped` mismatches dimensions, `TimeIntegrator::SspRk2`/`SspRk3`
    /// is used with non-zero body velocity (use [`Self::step_with_moving_bodies`] so body centres
    /// advance at RK stages), `dt` fails stability checks, sealed-box compatibility fails, or
    /// pressure projection fails.
    pub fn step_with_stamped(
        &mut self,
        stamped: &StampedField,
        dt: f64,
    ) -> Result<MovingBodyStepReport, FluidError> {
        if stamped.dims != self.dims {
            return Err(FluidError::MaskMismatch("StampedField dimensions do not match grid".into()));
        }
        let has_moving_vel = stamped_has_nonzero_body_vel(stamped);
        if self.params.time_integrator != TimeIntegrator::ForwardEuler && has_moving_vel {
            return Err(FluidError::InvalidParams(
                "SspRk2/SspRk3 with moving bodies requires step_with_moving_bodies so body centres advance at RK stages"
                    .into(),
            ));
        }
        let same_mask = self.mask == stamped.mask;
        let has_flow = self.max_speed() > 0.0;
        self.apply_moving_bodies(stamped)?;
        let (step, rhs_sum) = if self.params.time_integrator == TimeIntegrator::ForwardEuler
            && (has_moving_vel || (!same_mask && has_flow))
        {
            self.step_forward_euler_moving(dt, stamped)?
        } else {
            self.step_inner(dt, Some(stamped))?
        };
        let displaced_volume = stamped.total_solid_volume();
        let total_mass_kg = self.total_mass_kg(stamped);
        Ok(MovingBodyStepReport { step, rhs_sum, displaced_volume, total_mass_kg })
    }

    fn step_forward_euler_moving(
        &mut self,
        dt: f64,
        stamped: &StampedField,
    ) -> Result<(StepReport, f64), FluidError> {
        let courant = self.check_cfl(dt)?;
        self.check_diffusion_stability(dt)?;

        // Update momentum with theta^n, project to enforce div(a u^{n+1} + (1 - a) u_body) == 0,
        // and then advect/diffuse theta with the divergence-free coupled face flux.
        self.advect_diffuse_momentum_and_buoyancy(dt);
        let max_div_before = self.compute_divergence_inner(Some(stamped));
        let (pressure, rhs_sum) = self.project_step(dt, Some(stamped))?;
        self.advect_diffuse_scalar_with_stamped(dt, Some(stamped));
        let max_div_after = self.compute_divergence_inner(Some(stamped));
        Ok((StepReport { courant, max_div_before, max_div_after, pressure }, rhs_sum))
    }

    fn step_moving_bodies_rk(
        &mut self,
        base_mask: Option<&SolidMask>,
        bodies: &[StampedBody],
        stamped0: StampedField,
        dt: f64,
        control: StampControl,
    ) -> Result<MovingBodyStepReport, FluidError> {
        let courant = self.check_cfl(dt)?;
        self.check_diffusion_stability(dt)?;
        self.apply_moving_bodies(&stamped0)?;
        self.ensure_rk_scratch();
        let rk_solid = stamped0.mask.solid.clone();

        let sync_uncovered_rk = |grid: &mut Self, stage_mask: &SolidMask| {
            for (c, &was_solid) in rk_solid.iter().enumerate() {
                if was_solid != 0 && stage_mask.solid[c] == 0 {
                    grid.rk_theta[c] = grid.theta[c];
                }
            }
        };

        let advance_bodies = |offset: f64| -> Vec<StampedBody> {
            bodies.iter().map(|b| StampedBody { centre: b.centre + b.velocity * offset, ..*b }).collect()
        };

        let (step, rhs_sum, final_stamped) = match self.params.time_integrator {
            TimeIntegrator::SspRk2 => {
                // Stage 1: q^(1) at t_n + dt from L(q^n, t_n).
                self.advect_diffuse_momentum_and_buoyancy(dt);
                self.compute_divergence_inner(Some(&stamped0));
                let _ = self.project_step(dt, Some(&stamped0))?;
                self.advect_diffuse_scalar_with_stamped(dt, Some(&stamped0));

                // Stage 2: evaluate at t_n + dt, blend with q^n, and project onto t_n + dt geometry.
                let bodies1 = advance_bodies(dt);
                let stamped1 = stamp::stamp_bodies_with_base(self.dims, base_mask, &bodies1, control)?;
                self.apply_moving_bodies(&stamped1)?;
                sync_uncovered_rk(self, &stamped1.mask);
                self.advect_diffuse_momentum_and_buoyancy(dt);
                self.blend_momentum_from_rk_scratch(T::HALF, T::HALF);
                let max_div_before = self.compute_divergence_inner(Some(&stamped1));
                let (pressure, rhs_sum) = self.project_step(dt, Some(&stamped1))?;
                self.advect_diffuse_scalar_with_stamped(dt, Some(&stamped1));
                self.blend_scalar_from_rk_scratch(T::HALF, T::HALF);
                let max_div_after = self.compute_divergence_inner(Some(&stamped1));
                (StepReport { courant, max_div_before, max_div_after, pressure }, rhs_sum, stamped1)
            }
            TimeIntegrator::SspRk3 => {
                // Stage 1: q^(1) at t_n + dt.
                self.advect_diffuse_momentum_and_buoyancy(dt);
                self.compute_divergence_inner(Some(&stamped0));
                let _ = self.project_step(dt, Some(&stamped0))?;
                self.advect_diffuse_scalar_with_stamped(dt, Some(&stamped0));

                // Stage 2: L(q^(1), t_n + dt) -> q^(2) at t_n + 0.5*dt.
                let bodies_dt = advance_bodies(dt);
                let stamped_dt = stamp::stamp_bodies_with_base(self.dims, base_mask, &bodies_dt, control)?;
                let bodies_half = advance_bodies(0.5 * dt);
                let stamped_half =
                    stamp::stamp_bodies_with_base(self.dims, base_mask, &bodies_half, control)?;
                self.apply_moving_bodies(&stamped_dt)?;
                self.advect_diffuse_momentum_and_buoyancy(dt);
                self.apply_moving_bodies(&stamped_half)?;
                sync_uncovered_rk(self, &stamped_half.mask);
                self.blend_momentum_from_rk_scratch(T::from_f64(0.75), T::from_f64(0.25));
                self.compute_divergence_inner(Some(&stamped_half));
                let _ = self.project_step(dt, Some(&stamped_half))?;
                self.advect_diffuse_scalar_with_stamped(dt, Some(&stamped_half));
                self.blend_scalar_from_rk_scratch(T::from_f64(0.75), T::from_f64(0.25));

                // Stage 3: L(q^(2), t_n + 0.5*dt) -> q^(n+1) at t_n + dt.
                self.advect_diffuse_momentum_and_buoyancy(dt);
                self.apply_moving_bodies(&stamped_dt)?;
                sync_uncovered_rk(self, &stamped_dt.mask);
                self.blend_momentum_from_rk_scratch(T::from_f64(1.0 / 3.0), T::from_f64(2.0 / 3.0));
                let max_div_before = self.compute_divergence_inner(Some(&stamped_dt));
                let (pressure, rhs_sum) = self.project_step(dt, Some(&stamped_dt))?;
                self.advect_diffuse_scalar_with_stamped(dt, Some(&stamped_dt));
                self.blend_scalar_from_rk_scratch(T::from_f64(1.0 / 3.0), T::from_f64(2.0 / 3.0));
                let max_div_after = self.compute_divergence_inner(Some(&stamped_dt));
                (StepReport { courant, max_div_before, max_div_after, pressure }, rhs_sum, stamped_dt)
            }
            TimeIntegrator::ForwardEuler => unreachable!(),
        };

        let displaced_volume = final_stamped.total_solid_volume();
        let total_mass_kg = self.total_mass_kg(&final_stamped);
        Ok(MovingBodyStepReport { step, rhs_sum, displaced_volume, total_mass_kg })
    }

    fn step_inner(
        &mut self,
        dt: f64,
        stamped: Option<&StampedField>,
    ) -> Result<(StepReport, f64), FluidError> {
        let courant = self.check_cfl(dt)?;
        self.check_diffusion_stability(dt)?;

        match self.params.time_integrator {
            TimeIntegrator::ForwardEuler => {
                self.advect_diffuse_scalar(dt);
                self.advect_diffuse_momentum_and_buoyancy(dt);

                let max_div_before = self.compute_divergence_inner(stamped);
                let (pressure, rhs_sum) = self.project_step(dt, stamped)?;
                let max_div_after = self.compute_divergence_inner(stamped);

                Ok((StepReport { courant, max_div_before, max_div_after, pressure }, rhs_sum))
            }
            TimeIntegrator::SspRk2 => self.step_ssp_rk2(dt, courant, stamped),
            TimeIntegrator::SspRk3 => self.step_ssp_rk3(dt, courant, stamped),
        }
    }

    fn project_step(
        &mut self,
        dt: f64,
        stamped: Option<&StampedField>,
    ) -> Result<(PressureStats, f64), FluidError> {
        if self.skip_projection_control {
            let rhs_sum = match stamped {
                Some(st) => self.moving_body_rhs_sum(st, dt)?,
                None => 0.0,
            };
            return Ok((PressureStats::default(), rhs_sum));
        }
        match stamped {
            Some(st) => self.project_moving_bodies(st, dt),
            None => Ok((self.project_pressure(dt)?, 0.0)),
        }
    }

    fn ensure_rk_scratch(&mut self) {
        if self.rk_u.len() != self.u.len() {
            self.rk_u.resize(self.u.len(), T::ZERO);
            self.rk_v.resize(self.v.len(), T::ZERO);
            self.rk_w.resize(self.w.len(), T::ZERO);
            self.rk_theta.resize(self.theta.len(), T::ZERO);
        }
        self.rk_u.copy_from_slice(&self.u);
        self.rk_v.copy_from_slice(&self.v);
        self.rk_w.copy_from_slice(&self.w);
        self.rk_theta.copy_from_slice(&self.theta);
    }

    fn blend_momentum_from_rk_scratch(&mut self, w0: T, w1: T) {
        for (dst, &src) in self.u.iter_mut().zip(self.rk_u.iter()) {
            *dst = w0.mul(src).add(w1.mul(*dst));
        }
        for (dst, &src) in self.v.iter_mut().zip(self.rk_v.iter()) {
            *dst = w0.mul(src).add(w1.mul(*dst));
        }
        for (dst, &src) in self.w.iter_mut().zip(self.rk_w.iter()) {
            *dst = w0.mul(src).add(w1.mul(*dst));
        }
    }

    fn blend_scalar_from_rk_scratch(&mut self, w0: T, w1: T) {
        for (dst, &src) in self.theta.iter_mut().zip(self.rk_theta.iter()) {
            *dst = w0.mul(src).add(w1.mul(*dst));
        }
    }

    fn blend_from_rk_scratch(&mut self, w0: T, w1: T) {
        self.blend_momentum_from_rk_scratch(w0, w1);
        self.blend_scalar_from_rk_scratch(w0, w1);
    }

    fn unprojected_simultaneous_substep(&mut self, dt: f64) {
        // Compute scalar update into `theta_tmp` while keeping `theta` untouched so buoyancy
        // evaluates at the same stage state as scalar and momentum advection.
        self.advect_diffuse_scalar_into_tmp(dt);
        self.advect_diffuse_momentum_and_buoyancy(dt);
        std::mem::swap(&mut self.theta, &mut self.theta_tmp);
    }

    fn step_ssp_rk2(
        &mut self,
        dt: f64,
        courant: f64,
        stamped: Option<&StampedField>,
    ) -> Result<(StepReport, f64), FluidError> {
        self.ensure_rk_scratch();

        // Stage 1: q^(1) = P(q^n + dt * L(q^n)).
        self.unprojected_simultaneous_substep(dt);
        self.compute_divergence_inner(stamped);
        let _ = self.project_step(dt, stamped)?;

        // Stage 2: q^(n+1) = P(0.5 * q^n + 0.5 * (q^(1) + dt * L(q^(1)))).
        self.unprojected_simultaneous_substep(dt);
        self.blend_from_rk_scratch(T::HALF, T::HALF);
        let max_div_before = self.compute_divergence_inner(stamped);
        let (pressure, rhs_sum) = self.project_step(dt, stamped)?;
        let max_div_after = self.compute_divergence_inner(stamped);
        Ok((StepReport { courant, max_div_before, max_div_after, pressure }, rhs_sum))
    }

    fn step_ssp_rk3(
        &mut self,
        dt: f64,
        courant: f64,
        stamped: Option<&StampedField>,
    ) -> Result<(StepReport, f64), FluidError> {
        self.ensure_rk_scratch();

        // Stage 1: q^(1) = P(q^n + dt * L(q^n)).
        self.unprojected_simultaneous_substep(dt);
        self.compute_divergence_inner(stamped);
        let _ = self.project_step(dt, stamped)?;

        // Stage 2: q^(2) = P(3/4 * q^n + 1/4 * (q^(1) + dt * L(q^(1)))).
        self.unprojected_simultaneous_substep(dt);
        self.blend_from_rk_scratch(T::from_f64(0.75), T::from_f64(0.25));
        self.compute_divergence_inner(stamped);
        let _ = self.project_step(dt, stamped)?;

        // Stage 3: q^(n+1) = P(1/3 * q^n + 2/3 * (q^(2) + dt * L(q^(2)))).
        self.unprojected_simultaneous_substep(dt);
        self.blend_from_rk_scratch(T::from_f64(1.0 / 3.0), T::from_f64(2.0 / 3.0));
        let max_div_before = self.compute_divergence_inner(stamped);
        let (pressure, rhs_sum) = self.project_step(dt, stamped)?;
        let max_div_after = self.compute_divergence_inner(stamped);
        Ok((StepReport { courant, max_div_before, max_div_after, pressure }, rhs_sum))
    }

    fn advect_diffuse_scalar(&mut self, dt: f64) {
        self.advect_diffuse_scalar_with_stamped(dt, None);
    }

    fn advect_diffuse_scalar_with_stamped(&mut self, dt: f64, stamped: Option<&StampedField>) {
        self.advect_diffuse_scalar_into_tmp_with_stamped(dt, stamped);
        std::mem::swap(&mut self.theta, &mut self.theta_tmp);
    }

    fn advect_diffuse_scalar_into_tmp(&mut self, dt: f64) {
        self.advect_diffuse_scalar_into_tmp_with_stamped(dt, None);
    }

    fn advect_diffuse_scalar_into_tmp_with_stamped(&mut self, dt: f64, stamped: Option<&StampedField>) {
        let nx = self.dims.nx;
        let ny = self.dims.ny;
        let nz = self.dims.nz;
        let h = T::from_f64(self.dims.h);
        let inv_h = T::from_f64(1.0 / self.dims.h);
        let dt_t = T::from_f64(dt);
        let kappa = T::from_f64(self.params.kappa);
        let scheme = self.params.advect_scheme;
        let non_cons = self.params.non_conservative_scalar_control;
        let mut small_cell_excess: Vec<(usize, usize, usize, f64)> = Vec::new();

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.dims.cell_idx(i, j, k);
                    if self.mask.solid[c] != 0 {
                        self.theta_tmp[c] = T::ZERO;
                        continue;
                    }
                    let tc = self.theta[c];

                    if non_cons {
                        // Control arm: non-conservative advective form u · grad(theta).
                        let ax_l = self.mask.ax[self.dims.u_idx(i, j, k)];
                        let ax_r = self.mask.ax[self.dims.u_idx(i + 1, j, k)];
                        let ay_l = self.mask.ay[self.dims.v_idx(i, j, k)];
                        let ay_r = self.mask.ay[self.dims.v_idx(i, j + 1, k)];
                        let az_l = self.mask.az[self.dims.w_idx(i, j, k)];
                        let az_r = self.mask.az[self.dims.w_idx(i, j, k + 1)];

                        let uc = T::HALF.mul(
                            T::from_f64(ax_l)
                                .mul(self.u[self.dims.u_idx(i, j, k)])
                                .add(T::from_f64(ax_r).mul(self.u[self.dims.u_idx(i + 1, j, k)])),
                        );
                        let vc = T::HALF.mul(
                            T::from_f64(ay_l)
                                .mul(self.v[self.dims.v_idx(i, j, k)])
                                .add(T::from_f64(ay_r).mul(self.v[self.dims.v_idx(i, j + 1, k)])),
                        );
                        let wc = T::HALF.mul(
                            T::from_f64(az_l)
                                .mul(self.w[self.dims.w_idx(i, j, k)])
                                .add(T::from_f64(az_r).mul(self.w[self.dims.w_idx(i, j, k + 1)])),
                        );

                        let t_xm = if i > 0 && ax_l > 0.0 {
                            self.theta[self.dims.cell_idx(i - 1, j, k)]
                        } else {
                            tc
                        };
                        let t_xp = if i + 1 < nx && ax_r > 0.0 {
                            self.theta[self.dims.cell_idx(i + 1, j, k)]
                        } else {
                            tc
                        };
                        let t_ym = if j > 0 && ay_l > 0.0 {
                            self.theta[self.dims.cell_idx(i, j - 1, k)]
                        } else {
                            tc
                        };
                        let t_yp = if j + 1 < ny && ay_r > 0.0 {
                            self.theta[self.dims.cell_idx(i, j + 1, k)]
                        } else {
                            tc
                        };
                        let t_zm = if k > 0 && az_l > 0.0 {
                            self.theta[self.dims.cell_idx(i, j, k - 1)]
                        } else {
                            tc
                        };
                        let t_zp = if k + 1 < nz && az_r > 0.0 {
                            self.theta[self.dims.cell_idx(i, j, k + 1)]
                        } else {
                            tc
                        };

                        let dtx = if uc >= T::ZERO { tc.sub(t_xm) } else { t_xp.sub(tc) }.mul(inv_h);
                        let dty = if vc >= T::ZERO { tc.sub(t_ym) } else { t_yp.sub(tc) }.mul(inv_h);
                        let dtz = if wc >= T::ZERO { tc.sub(t_zm) } else { t_zp.sub(tc) }.mul(inv_h);
                        let adv = uc.mul(dtx).add(vc.mul(dty)).add(wc.mul(dtz));
                        let lap = (T::from_f64(ax_r)
                            .mul(t_xp.sub(tc))
                            .sub(T::from_f64(ax_l).mul(tc.sub(t_xm)))
                            .add(T::from_f64(ay_r).mul(t_yp.sub(tc)).sub(T::from_f64(ay_l).mul(tc.sub(t_ym))))
                            .add(
                                T::from_f64(az_r).mul(t_zp.sub(tc)).sub(T::from_f64(az_l).mul(tc.sub(t_zm))),
                            ))
                        .mul(inv_h.mul(inv_h));
                        self.theta_tmp[c] = tc.sub(dt_t.mul(adv.sub(kappa.mul(lap))));
                        continue;
                    }

                    // Exact conservative flux form: sum of outward face fluxes, including moving-body
                    // advection `(1 - a) * u_body` and conservative small-cell flux redistribution
                    // (`vol_frac < 0.5`) so grazing cells never suffer explicit CFL/diffusion blowup.
                    let fx_lo = self.scalar_flux_x(i, j, k, h, kappa, scheme, stamped);
                    let fx_hi = self.scalar_flux_x(i + 1, j, k, h, kappa, scheme, stamped);
                    let fy_lo = self.scalar_flux_y(i, j, k, h, kappa, scheme, stamped);
                    let fy_hi = self.scalar_flux_y(i, j + 1, k, h, kappa, scheme, stamped);
                    let fz_lo = self.scalar_flux_z(i, j, k, h, kappa, scheme, stamped);
                    let fz_hi = self.scalar_flux_z(i, j, k + 1, h, kappa, scheme, stamped);

                    let div_f = fx_hi.sub(fx_lo).add(fy_hi.sub(fy_lo)).add(fz_hi.sub(fz_lo));
                    let vf = self.mask.vol_frac[c];
                    if vf >= 0.5 {
                        let denom = h.mul(T::from_f64(vf));
                        self.theta_tmp[c] =
                            if denom > T::EPS_DIAG { tc.sub(dt_t.mul(div_f).div(denom)) } else { T::ZERO };
                    } else {
                        let vf_safe = 0.5_f64;
                        let denom = h.mul(T::from_f64(vf_safe));
                        self.theta_tmp[c] = tc.sub(dt_t.mul(div_f).div(denom));
                        let excess = -dt * (div_f.to_f64() / self.dims.h) * (1.0 - vf / vf_safe);
                        if excess != 0.0 {
                            small_cell_excess.push((i, j, k, excess));
                        }
                    }
                }
            }
        }

        // Conservatively redistribute small-cell excess across fluid 26-neighbours weighted by
        // `vol_frac[nb]` so `sum(vol_frac * theta)` is conserved without dividing by tiny `vol_frac`.
        for (i, j, k, excess) in small_cell_excess {
            let mut w_sum = 0.0_f64;
            let k_lo = k.saturating_sub(1);
            let k_hi = (k + 1).min(nz - 1);
            let j_lo = j.saturating_sub(1);
            let j_hi = (j + 1).min(ny - 1);
            let i_lo = i.saturating_sub(1);
            let i_hi = (i + 1).min(nx - 1);
            for nk in k_lo..=k_hi {
                for nj in j_lo..=j_hi {
                    for ni in i_lo..=i_hi {
                        if ni == i && nj == j && nk == k {
                            continue;
                        }
                        let nb = self.dims.cell_idx(ni, nj, nk);
                        if self.mask.solid[nb] == 0 {
                            w_sum += self.mask.vol_frac[nb];
                        }
                    }
                }
            }
            if w_sum > 0.0 {
                let dtheta_nb = T::from_f64(excess / w_sum);
                for nk in k_lo..=k_hi {
                    for nj in j_lo..=j_hi {
                        for ni in i_lo..=i_hi {
                            if ni == i && nj == j && nk == k {
                                continue;
                            }
                            let nb = self.dims.cell_idx(ni, nj, nk);
                            if self.mask.solid[nb] == 0 {
                                self.theta_tmp[nb] = self.theta_tmp[nb].add(dtheta_nb);
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn scalar_flux_x(
        &self,
        i: usize,
        j: usize,
        k: usize,
        h: T,
        kappa: T,
        scheme: AdvectionScheme,
        stamped: Option<&StampedField>,
    ) -> T {
        if i == 0 {
            let cell = self.dims.cell_idx(0, j, k);
            if self.mask.solid[cell] != 0 {
                return T::ZERO;
            }
            return boundary_thermal_flux(self.params.thermal_bc.x_min, self.theta[cell], kappa, h, true);
        }
        if i == self.dims.nx {
            let cell = self.dims.cell_idx(self.dims.nx - 1, j, k);
            if self.mask.solid[cell] != 0 {
                return T::ZERO;
            }
            return boundary_thermal_flux(self.params.thermal_bc.x_max, self.theta[cell], kappa, h, false);
        }
        let idx = self.dims.u_idx(i, j, k);
        let c_l = self.dims.cell_idx(i - 1, j, k);
        let c_r = self.dims.cell_idx(i, j, k);
        let s_l = self.mask.solid[c_l] != 0;
        let s_r = self.mask.solid[c_r] != 0;
        if s_l && s_r {
            return T::ZERO;
        }
        let a = self.mask.ax[idx];
        let ub = stamped.map_or(0.0, |st| {
            if st.control == StampControl::ZeroBodyFluxControl { 0.0 } else { st.u_body_x[idx] }
        });
        if s_l {
            return if ub != 0.0 { T::from_f64((1.0 - a) * ub).mul(self.theta[c_r]) } else { T::ZERO };
        }
        if s_r {
            return if ub != 0.0 { T::from_f64((1.0 - a) * ub).mul(self.theta[c_l]) } else { T::ZERO };
        }
        if a <= 0.0 && ub == 0.0 {
            return T::ZERO;
        }
        let vel_fluid = T::from_f64(a).mul(self.u[idx]);
        let vel_eff =
            if a < 1.0 && ub != 0.0 { vel_fluid.add(T::from_f64((1.0 - a) * ub)) } else { vel_fluid };
        let q_l = self.theta[c_l];
        let q_r = self.theta[c_r];
        let open_ll = i >= 2 && self.mask.ax[self.dims.u_idx(i - 1, j, k)] > 0.0;
        let open_rr = i + 1 < self.dims.nx && self.mask.ax[self.dims.u_idx(i + 1, j, k)] > 0.0;
        let q_ll = if open_ll { self.theta[self.dims.cell_idx(i - 2, j, k)] } else { q_l };
        let q_rr = if open_rr { self.theta[self.dims.cell_idx(i + 1, j, k)] } else { q_r };
        let q_face = tvd_face_value(q_ll, q_l, q_r, q_rr, open_ll, open_rr, vel_eff, scheme);
        let diff = T::from_f64(a).mul(kappa.mul(q_r.sub(q_l)).div(h));
        vel_eff.mul(q_face).sub(diff)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn scalar_flux_y(
        &self,
        i: usize,
        j: usize,
        k: usize,
        h: T,
        kappa: T,
        scheme: AdvectionScheme,
        stamped: Option<&StampedField>,
    ) -> T {
        if j == 0 {
            let cell = self.dims.cell_idx(i, 0, k);
            if self.mask.solid[cell] != 0 {
                return T::ZERO;
            }
            return boundary_thermal_flux(self.params.thermal_bc.y_min, self.theta[cell], kappa, h, true);
        }
        if j == self.dims.ny {
            let cell = self.dims.cell_idx(i, self.dims.ny - 1, k);
            if self.mask.solid[cell] != 0 {
                return T::ZERO;
            }
            return boundary_thermal_flux(self.params.thermal_bc.y_max, self.theta[cell], kappa, h, false);
        }
        let idx = self.dims.v_idx(i, j, k);
        let c_l = self.dims.cell_idx(i, j - 1, k);
        let c_r = self.dims.cell_idx(i, j, k);
        let s_l = self.mask.solid[c_l] != 0;
        let s_r = self.mask.solid[c_r] != 0;
        if s_l && s_r {
            return T::ZERO;
        }
        let a = self.mask.ay[idx];
        let ub = stamped.map_or(0.0, |st| {
            if st.control == StampControl::ZeroBodyFluxControl { 0.0 } else { st.u_body_y[idx] }
        });
        if s_l {
            return if ub != 0.0 { T::from_f64((1.0 - a) * ub).mul(self.theta[c_r]) } else { T::ZERO };
        }
        if s_r {
            return if ub != 0.0 { T::from_f64((1.0 - a) * ub).mul(self.theta[c_l]) } else { T::ZERO };
        }
        if a <= 0.0 && ub == 0.0 {
            return T::ZERO;
        }
        let vel_fluid = T::from_f64(a).mul(self.v[idx]);
        let vel_eff =
            if a < 1.0 && ub != 0.0 { vel_fluid.add(T::from_f64((1.0 - a) * ub)) } else { vel_fluid };
        let q_l = self.theta[c_l];
        let q_r = self.theta[c_r];
        let open_ll = j >= 2 && self.mask.ay[self.dims.v_idx(i, j - 1, k)] > 0.0;
        let open_rr = j + 1 < self.dims.ny && self.mask.ay[self.dims.v_idx(i, j + 1, k)] > 0.0;
        let q_ll = if open_ll { self.theta[self.dims.cell_idx(i, j - 2, k)] } else { q_l };
        let q_rr = if open_rr { self.theta[self.dims.cell_idx(i, j + 1, k)] } else { q_r };
        let q_face = tvd_face_value(q_ll, q_l, q_r, q_rr, open_ll, open_rr, vel_eff, scheme);
        let diff = T::from_f64(a).mul(kappa.mul(q_r.sub(q_l)).div(h));
        vel_eff.mul(q_face).sub(diff)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn scalar_flux_z(
        &self,
        i: usize,
        j: usize,
        k: usize,
        h: T,
        kappa: T,
        scheme: AdvectionScheme,
        stamped: Option<&StampedField>,
    ) -> T {
        if k == 0 {
            let cell = self.dims.cell_idx(i, j, 0);
            if self.mask.solid[cell] != 0 {
                return T::ZERO;
            }
            return boundary_thermal_flux(self.params.thermal_bc.z_min, self.theta[cell], kappa, h, true);
        }
        if k == self.dims.nz {
            let cell = self.dims.cell_idx(i, j, self.dims.nz - 1);
            if self.mask.solid[cell] != 0 {
                return T::ZERO;
            }
            return boundary_thermal_flux(self.params.thermal_bc.z_max, self.theta[cell], kappa, h, false);
        }
        let idx = self.dims.w_idx(i, j, k);
        let c_l = self.dims.cell_idx(i, j, k - 1);
        let c_r = self.dims.cell_idx(i, j, k);
        let s_l = self.mask.solid[c_l] != 0;
        let s_r = self.mask.solid[c_r] != 0;
        if s_l && s_r {
            return T::ZERO;
        }
        let a = self.mask.az[idx];
        let ub = stamped.map_or(0.0, |st| {
            if st.control == StampControl::ZeroBodyFluxControl { 0.0 } else { st.u_body_z[idx] }
        });
        if s_l {
            return if ub != 0.0 { T::from_f64((1.0 - a) * ub).mul(self.theta[c_r]) } else { T::ZERO };
        }
        if s_r {
            return if ub != 0.0 { T::from_f64((1.0 - a) * ub).mul(self.theta[c_l]) } else { T::ZERO };
        }
        if a <= 0.0 && ub == 0.0 {
            return T::ZERO;
        }
        let vel_fluid = T::from_f64(a).mul(self.w[idx]);
        let vel_eff =
            if a < 1.0 && ub != 0.0 { vel_fluid.add(T::from_f64((1.0 - a) * ub)) } else { vel_fluid };
        let q_l = self.theta[c_l];
        let q_r = self.theta[c_r];
        let open_ll = k >= 2 && self.mask.az[self.dims.w_idx(i, j, k - 1)] > 0.0;
        let open_rr = k + 1 < self.dims.nz && self.mask.az[self.dims.w_idx(i, j, k + 1)] > 0.0;
        let q_ll = if open_ll { self.theta[self.dims.cell_idx(i, j, k - 2)] } else { q_l };
        let q_rr = if open_rr { self.theta[self.dims.cell_idx(i, j, k + 1)] } else { q_r };
        let q_face = tvd_face_value(q_ll, q_l, q_r, q_rr, open_ll, open_rr, vel_eff, scheme);
        let diff = T::from_f64(a).mul(kappa.mul(q_r.sub(q_l)).div(h));
        vel_eff.mul(q_face).sub(diff)
    }

    fn advect_diffuse_momentum_and_buoyancy(&mut self, dt: f64) {
        self.advect_diffuse_u(dt);
        self.advect_diffuse_v(dt);
        self.advect_diffuse_w(dt);
        std::mem::swap(&mut self.u, &mut self.u_tmp);
        std::mem::swap(&mut self.v, &mut self.v_tmp);
        std::mem::swap(&mut self.w, &mut self.w_tmp);
    }

    fn advect_diffuse_u(&mut self, dt: f64) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let inv_h = T::from_f64(1.0 / self.dims.h);
        let inv_h2 = inv_h.mul(inv_h);
        let dt_t = T::from_f64(dt);
        let nu = T::from_f64(self.params.nu);
        let scheme = self.params.advect_scheme;
        let no_slip = self.params.no_slip;
        let wall_slip = self.params.wall_slip;

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let idx = self.dims.u_idx(i, j, k);
                    if i == 0 || i == nx || self.mask.ax[idx] <= 0.0 {
                        self.u_tmp[idx] = T::ZERO;
                        continue;
                    }
                    let uc = self.u[idx];
                    let wall = if no_slip { uc.neg() } else { uc };
                    let wall_ym = if wall_slip.is_no_slip(WallFace::YMin, no_slip) { uc.neg() } else { uc };
                    let wall_yp = if wall_slip.is_no_slip(WallFace::YMax, no_slip) { uc.neg() } else { uc };
                    let wall_zm = if wall_slip.is_no_slip(WallFace::ZMin, no_slip) { uc.neg() } else { uc };
                    let wall_zp = if wall_slip.is_no_slip(WallFace::ZMax, no_slip) { uc.neg() } else { uc };
                    let u_xm = self.u[self.dims.u_idx(i - 1, j, k)];
                    let u_xp = self.u[self.dims.u_idx(i + 1, j, k)];
                    let u_xm2 = if i >= 2 { self.u[self.dims.u_idx(i - 2, j, k)] } else { T::ZERO };
                    let u_xp2 = if i + 2 <= nx { self.u[self.dims.u_idx(i + 2, j, k)] } else { T::ZERO };

                    let (open_ym, u_ym) = if j == 0 {
                        (false, wall_ym)
                    } else if self.mask.ax[self.dims.u_idx(i, j - 1, k)] > 0.0 {
                        (true, self.u[self.dims.u_idx(i, j - 1, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_yp, u_yp) = if j + 1 >= ny {
                        (false, wall_yp)
                    } else if self.mask.ax[self.dims.u_idx(i, j + 1, k)] > 0.0 {
                        (true, self.u[self.dims.u_idx(i, j + 1, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_ym2, u_ym2) = if j >= 2 && self.mask.ax[self.dims.u_idx(i, j - 2, k)] > 0.0 {
                        (true, self.u[self.dims.u_idx(i, j - 2, k)])
                    } else {
                        (false, u_ym)
                    };
                    let (open_yp2, u_yp2) = if j + 2 < ny && self.mask.ax[self.dims.u_idx(i, j + 2, k)] > 0.0
                    {
                        (true, self.u[self.dims.u_idx(i, j + 2, k)])
                    } else {
                        (false, u_yp)
                    };

                    let (open_zm, u_zm) = if k == 0 {
                        (false, wall_zm)
                    } else if self.mask.ax[self.dims.u_idx(i, j, k - 1)] > 0.0 {
                        (true, self.u[self.dims.u_idx(i, j, k - 1)])
                    } else {
                        (false, wall)
                    };
                    let (open_zp, u_zp) = if k + 1 >= nz {
                        (false, wall_zp)
                    } else if self.mask.ax[self.dims.u_idx(i, j, k + 1)] > 0.0 {
                        (true, self.u[self.dims.u_idx(i, j, k + 1)])
                    } else {
                        (false, wall)
                    };
                    let (open_zm2, u_zm2) = if k >= 2 && self.mask.ax[self.dims.u_idx(i, j, k - 2)] > 0.0 {
                        (true, self.u[self.dims.u_idx(i, j, k - 2)])
                    } else {
                        (false, u_zm)
                    };
                    let (open_zp2, u_zp2) = if k + 2 < nz && self.mask.ax[self.dims.u_idx(i, j, k + 2)] > 0.0
                    {
                        (true, self.u[self.dims.u_idx(i, j, k + 2)])
                    } else {
                        (false, u_zp)
                    };

                    let u_cell_l = T::HALF.mul(u_xm.add(uc));
                    let u_cell_r = T::HALF.mul(uc.add(u_xp));
                    let open_xm = self.mask.ax[self.dims.u_idx(i - 1, j, k)] > 0.0;
                    let open_xp = self.mask.ax[self.dims.u_idx(i + 1, j, k)] > 0.0;
                    let open_xm2 = i >= 2 && self.mask.ax[self.dims.u_idx(i - 2, j, k)] > 0.0;
                    let open_xp2 = i + 2 <= nx && self.mask.ax[self.dims.u_idx(i + 2, j, k)] > 0.0;

                    let fx_l = u_cell_l
                        .mul(tvd_face_value(u_xm2, u_xm, uc, u_xp, open_xm2, open_xp, u_cell_l, scheme));
                    let fx_r = u_cell_r
                        .mul(tvd_face_value(u_xm, uc, u_xp, u_xp2, open_xm, open_xp2, u_cell_r, scheme));

                    let fy_l = if open_ym {
                        let ve = T::HALF
                            .mul(self.v[self.dims.v_idx(i - 1, j, k)].add(self.v[self.dims.v_idx(i, j, k)]));
                        ve.mul(tvd_face_value(u_ym2, u_ym, uc, u_yp, open_ym2, open_yp, ve, scheme))
                    } else {
                        T::ZERO
                    };
                    let fy_r = if open_yp {
                        let ve = T::HALF.mul(
                            self.v[self.dims.v_idx(i - 1, j + 1, k)]
                                .add(self.v[self.dims.v_idx(i, j + 1, k)]),
                        );
                        ve.mul(tvd_face_value(u_ym, uc, u_yp, u_yp2, open_ym, open_yp2, ve, scheme))
                    } else {
                        T::ZERO
                    };

                    let fz_l = if open_zm {
                        let we = T::HALF
                            .mul(self.w[self.dims.w_idx(i - 1, j, k)].add(self.w[self.dims.w_idx(i, j, k)]));
                        we.mul(tvd_face_value(u_zm2, u_zm, uc, u_zp, open_zm2, open_zp, we, scheme))
                    } else {
                        T::ZERO
                    };
                    let fz_r = if open_zp {
                        let we = T::HALF.mul(
                            self.w[self.dims.w_idx(i - 1, j, k + 1)]
                                .add(self.w[self.dims.w_idx(i, j, k + 1)]),
                        );
                        we.mul(tvd_face_value(u_zm, uc, u_zp, u_zp2, open_zm, open_zp2, we, scheme))
                    } else {
                        T::ZERO
                    };

                    let adv = fx_r.sub(fx_l).add(fy_r.sub(fy_l)).add(fz_r.sub(fz_l)).mul(inv_h);
                    let lap = u_xm
                        .add(u_xp)
                        .add(u_ym)
                        .add(u_yp)
                        .add(u_zm)
                        .add(u_zp)
                        .sub(T::SIX.mul(uc))
                        .mul(inv_h2);
                    self.u_tmp[idx] = uc.add(dt_t.mul(nu.mul(lap).sub(adv)));
                }
            }
        }
    }

    fn advect_diffuse_v(&mut self, dt: f64) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let inv_h = T::from_f64(1.0 / self.dims.h);
        let inv_h2 = inv_h.mul(inv_h);
        let dt_t = T::from_f64(dt);
        let nu = T::from_f64(self.params.nu);
        let scheme = self.params.advect_scheme;
        let no_slip = self.params.no_slip;
        let wall_slip = self.params.wall_slip;

        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let idx = self.dims.v_idx(i, j, k);
                    if j == 0 || j == ny || self.mask.ay[idx] <= 0.0 {
                        self.v_tmp[idx] = T::ZERO;
                        continue;
                    }
                    let vc = self.v[idx];
                    let wall = if no_slip { vc.neg() } else { vc };
                    let wall_xm = if wall_slip.is_no_slip(WallFace::XMin, no_slip) { vc.neg() } else { vc };
                    let wall_xp = if wall_slip.is_no_slip(WallFace::XMax, no_slip) { vc.neg() } else { vc };
                    let wall_zm = if wall_slip.is_no_slip(WallFace::ZMin, no_slip) { vc.neg() } else { vc };
                    let wall_zp = if wall_slip.is_no_slip(WallFace::ZMax, no_slip) { vc.neg() } else { vc };

                    let (open_xm, v_xm) = if i == 0 {
                        (false, wall_xm)
                    } else if self.mask.ay[self.dims.v_idx(i - 1, j, k)] > 0.0 {
                        (true, self.v[self.dims.v_idx(i - 1, j, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_xp, v_xp) = if i + 1 >= nx {
                        (false, wall_xp)
                    } else if self.mask.ay[self.dims.v_idx(i + 1, j, k)] > 0.0 {
                        (true, self.v[self.dims.v_idx(i + 1, j, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_xm2, v_xm2) = if i >= 2 && self.mask.ay[self.dims.v_idx(i - 2, j, k)] > 0.0 {
                        (true, self.v[self.dims.v_idx(i - 2, j, k)])
                    } else {
                        (false, v_xm)
                    };
                    let (open_xp2, v_xp2) = if i + 2 < nx && self.mask.ay[self.dims.v_idx(i + 2, j, k)] > 0.0
                    {
                        (true, self.v[self.dims.v_idx(i + 2, j, k)])
                    } else {
                        (false, v_xp)
                    };

                    let v_ym = self.v[self.dims.v_idx(i, j - 1, k)];
                    let v_yp = self.v[self.dims.v_idx(i, j + 1, k)];
                    let v_ym2 = if j >= 2 { self.v[self.dims.v_idx(i, j - 2, k)] } else { T::ZERO };
                    let v_yp2 = if j + 2 <= ny { self.v[self.dims.v_idx(i, j + 2, k)] } else { T::ZERO };
                    let open_ym = self.mask.ay[self.dims.v_idx(i, j - 1, k)] > 0.0;
                    let open_yp = self.mask.ay[self.dims.v_idx(i, j + 1, k)] > 0.0;
                    let open_ym2 = j >= 2 && self.mask.ay[self.dims.v_idx(i, j - 2, k)] > 0.0;
                    let open_yp2 = j + 2 <= ny && self.mask.ay[self.dims.v_idx(i, j + 2, k)] > 0.0;

                    let (open_zm, v_zm) = if k == 0 {
                        (false, wall_zm)
                    } else if self.mask.ay[self.dims.v_idx(i, j, k - 1)] > 0.0 {
                        (true, self.v[self.dims.v_idx(i, j, k - 1)])
                    } else {
                        (false, wall)
                    };
                    let (open_zp, v_zp) = if k + 1 >= nz {
                        (false, wall_zp)
                    } else if self.mask.ay[self.dims.v_idx(i, j, k + 1)] > 0.0 {
                        (true, self.v[self.dims.v_idx(i, j, k + 1)])
                    } else {
                        (false, wall)
                    };
                    let (open_zm2, v_zm2) = if k >= 2 && self.mask.ay[self.dims.v_idx(i, j, k - 2)] > 0.0 {
                        (true, self.v[self.dims.v_idx(i, j, k - 2)])
                    } else {
                        (false, v_zm)
                    };
                    let (open_zp2, v_zp2) = if k + 2 < nz && self.mask.ay[self.dims.v_idx(i, j, k + 2)] > 0.0
                    {
                        (true, self.v[self.dims.v_idx(i, j, k + 2)])
                    } else {
                        (false, v_zp)
                    };

                    let fx_l = if open_xm {
                        let ue = T::HALF
                            .mul(self.u[self.dims.u_idx(i, j - 1, k)].add(self.u[self.dims.u_idx(i, j, k)]));
                        ue.mul(tvd_face_value(v_xm2, v_xm, vc, v_xp, open_xm2, open_xp, ue, scheme))
                    } else {
                        T::ZERO
                    };
                    let fx_r = if open_xp {
                        let ue = T::HALF.mul(
                            self.u[self.dims.u_idx(i + 1, j - 1, k)]
                                .add(self.u[self.dims.u_idx(i + 1, j, k)]),
                        );
                        ue.mul(tvd_face_value(v_xm, vc, v_xp, v_xp2, open_xm, open_xp2, ue, scheme))
                    } else {
                        T::ZERO
                    };

                    let v_cell_l = T::HALF.mul(v_ym.add(vc));
                    let v_cell_r = T::HALF.mul(vc.add(v_yp));
                    let fy_l = v_cell_l
                        .mul(tvd_face_value(v_ym2, v_ym, vc, v_yp, open_ym2, open_yp, v_cell_l, scheme));
                    let fy_r = v_cell_r
                        .mul(tvd_face_value(v_ym, vc, v_yp, v_yp2, open_ym, open_yp2, v_cell_r, scheme));

                    let fz_l = if open_zm {
                        let we = T::HALF
                            .mul(self.w[self.dims.w_idx(i, j - 1, k)].add(self.w[self.dims.w_idx(i, j, k)]));
                        we.mul(tvd_face_value(v_zm2, v_zm, vc, v_zp, open_zm2, open_zp, we, scheme))
                    } else {
                        T::ZERO
                    };
                    let fz_r = if open_zp {
                        let we = T::HALF.mul(
                            self.w[self.dims.w_idx(i, j - 1, k + 1)]
                                .add(self.w[self.dims.w_idx(i, j, k + 1)]),
                        );
                        we.mul(tvd_face_value(v_zm, vc, v_zp, v_zp2, open_zm, open_zp2, we, scheme))
                    } else {
                        T::ZERO
                    };

                    let adv = fx_r.sub(fx_l).add(fy_r.sub(fy_l)).add(fz_r.sub(fz_l)).mul(inv_h);
                    let lap = v_xm
                        .add(v_xp)
                        .add(v_ym)
                        .add(v_yp)
                        .add(v_zm)
                        .add(v_zp)
                        .sub(T::SIX.mul(vc))
                        .mul(inv_h2);
                    self.v_tmp[idx] = vc.add(dt_t.mul(nu.mul(lap).sub(adv)));
                }
            }
        }
    }

    fn advect_diffuse_w(&mut self, dt: f64) {
        let (nx, ny, nz) = (self.dims.nx, self.dims.ny, self.dims.nz);
        let inv_h = T::from_f64(1.0 / self.dims.h);
        let inv_h2 = inv_h.mul(inv_h);
        let dt_t = T::from_f64(dt);
        let nu = T::from_f64(self.params.nu);
        let g_beta = T::from_f64(self.params.gravity * self.params.beta);
        let scheme = self.params.advect_scheme;
        let no_slip = self.params.no_slip;
        let wall_slip = self.params.wall_slip;

        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.dims.w_idx(i, j, k);
                    if k == 0 || k == nz || self.mask.az[idx] <= 0.0 {
                        self.w_tmp[idx] = T::ZERO;
                        continue;
                    }
                    let wc = self.w[idx];
                    let wall = if no_slip { wc.neg() } else { wc };
                    let wall_xm = if wall_slip.is_no_slip(WallFace::XMin, no_slip) { wc.neg() } else { wc };
                    let wall_xp = if wall_slip.is_no_slip(WallFace::XMax, no_slip) { wc.neg() } else { wc };
                    let wall_ym = if wall_slip.is_no_slip(WallFace::YMin, no_slip) { wc.neg() } else { wc };
                    let wall_yp = if wall_slip.is_no_slip(WallFace::YMax, no_slip) { wc.neg() } else { wc };

                    let (open_xm, w_xm) = if i == 0 {
                        (false, wall_xm)
                    } else if self.mask.az[self.dims.w_idx(i - 1, j, k)] > 0.0 {
                        (true, self.w[self.dims.w_idx(i - 1, j, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_xp, w_xp) = if i + 1 >= nx {
                        (false, wall_xp)
                    } else if self.mask.az[self.dims.w_idx(i + 1, j, k)] > 0.0 {
                        (true, self.w[self.dims.w_idx(i + 1, j, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_xm2, w_xm2) = if i >= 2 && self.mask.az[self.dims.w_idx(i - 2, j, k)] > 0.0 {
                        (true, self.w[self.dims.w_idx(i - 2, j, k)])
                    } else {
                        (false, w_xm)
                    };
                    let (open_xp2, w_xp2) = if i + 2 < nx && self.mask.az[self.dims.w_idx(i + 2, j, k)] > 0.0
                    {
                        (true, self.w[self.dims.w_idx(i + 2, j, k)])
                    } else {
                        (false, w_xp)
                    };

                    let (open_ym, w_ym) = if j == 0 {
                        (false, wall_ym)
                    } else if self.mask.az[self.dims.w_idx(i, j - 1, k)] > 0.0 {
                        (true, self.w[self.dims.w_idx(i, j - 1, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_yp, w_yp) = if j + 1 >= ny {
                        (false, wall_yp)
                    } else if self.mask.az[self.dims.w_idx(i, j + 1, k)] > 0.0 {
                        (true, self.w[self.dims.w_idx(i, j + 1, k)])
                    } else {
                        (false, wall)
                    };
                    let (open_ym2, w_ym2) = if j >= 2 && self.mask.az[self.dims.w_idx(i, j - 2, k)] > 0.0 {
                        (true, self.w[self.dims.w_idx(i, j - 2, k)])
                    } else {
                        (false, w_ym)
                    };
                    let (open_yp2, w_yp2) = if j + 2 < ny && self.mask.az[self.dims.w_idx(i, j + 2, k)] > 0.0
                    {
                        (true, self.w[self.dims.w_idx(i, j + 2, k)])
                    } else {
                        (false, w_yp)
                    };

                    let w_zm = self.w[self.dims.w_idx(i, j, k - 1)];
                    let w_zp = self.w[self.dims.w_idx(i, j, k + 1)];
                    let w_zm2 = if k >= 2 { self.w[self.dims.w_idx(i, j, k - 2)] } else { T::ZERO };
                    let w_zp2 = if k + 2 <= nz { self.w[self.dims.w_idx(i, j, k + 2)] } else { T::ZERO };
                    let open_zm = self.mask.az[self.dims.w_idx(i, j, k - 1)] > 0.0;
                    let open_zp = self.mask.az[self.dims.w_idx(i, j, k + 1)] > 0.0;
                    let open_zm2 = k >= 2 && self.mask.az[self.dims.w_idx(i, j, k - 2)] > 0.0;
                    let open_zp2 = k + 2 <= nz && self.mask.az[self.dims.w_idx(i, j, k + 2)] > 0.0;

                    let fx_l = if open_xm {
                        let ue = T::HALF
                            .mul(self.u[self.dims.u_idx(i, j, k - 1)].add(self.u[self.dims.u_idx(i, j, k)]));
                        ue.mul(tvd_face_value(w_xm2, w_xm, wc, w_xp, open_xm2, open_xp, ue, scheme))
                    } else {
                        T::ZERO
                    };
                    let fx_r = if open_xp {
                        let ue = T::HALF.mul(
                            self.u[self.dims.u_idx(i + 1, j, k - 1)]
                                .add(self.u[self.dims.u_idx(i + 1, j, k)]),
                        );
                        ue.mul(tvd_face_value(w_xm, wc, w_xp, w_xp2, open_xm, open_xp2, ue, scheme))
                    } else {
                        T::ZERO
                    };

                    let fy_l = if open_ym {
                        let ve = T::HALF
                            .mul(self.v[self.dims.v_idx(i, j, k - 1)].add(self.v[self.dims.v_idx(i, j, k)]));
                        ve.mul(tvd_face_value(w_ym2, w_ym, wc, w_yp, open_ym2, open_yp, ve, scheme))
                    } else {
                        T::ZERO
                    };
                    let fy_r = if open_yp {
                        let ve = T::HALF.mul(
                            self.v[self.dims.v_idx(i, j + 1, k - 1)]
                                .add(self.v[self.dims.v_idx(i, j + 1, k)]),
                        );
                        ve.mul(tvd_face_value(w_ym, wc, w_yp, w_yp2, open_ym, open_yp2, ve, scheme))
                    } else {
                        T::ZERO
                    };

                    let w_cell_l = T::HALF.mul(w_zm.add(wc));
                    let w_cell_r = T::HALF.mul(wc.add(w_zp));
                    let fz_l = w_cell_l
                        .mul(tvd_face_value(w_zm2, w_zm, wc, w_zp, open_zm2, open_zp, w_cell_l, scheme));
                    let fz_r = w_cell_r
                        .mul(tvd_face_value(w_zm, wc, w_zp, w_zp2, open_zm, open_zp2, w_cell_r, scheme));

                    let adv = fx_r.sub(fx_l).add(fy_r.sub(fy_l)).add(fz_r.sub(fz_l)).mul(inv_h);
                    let lap = w_xm
                        .add(w_xp)
                        .add(w_ym)
                        .add(w_yp)
                        .add(w_zm)
                        .add(w_zp)
                        .sub(T::SIX.mul(wc))
                        .mul(inv_h2);
                    let theta_face = T::HALF.mul(
                        self.theta[self.dims.cell_idx(i, j, k - 1)]
                            .add(self.theta[self.dims.cell_idx(i, j, k)]),
                    );
                    let buoy = g_beta.mul(theta_face);
                    self.w_tmp[idx] = wc.add(dt_t.mul(nu.mul(lap).sub(adv).add(buoy)));
                }
            }
        }
    }

    fn project_pressure(&mut self, dt: f64) -> Result<PressureStats, FluidError> {
        let scale = T::from_f64(-(self.dims.h * self.dims.h) / dt);
        for (rhs, (&d, &s)) in self.rhs.iter_mut().zip(self.div.iter().zip(self.mask.solid.iter())) {
            *rhs = if s == 0 { scale.mul(d) } else { T::ZERO };
        }
        self.solve_and_apply_pressure(dt)
    }

    fn solve_and_apply_pressure(&mut self, dt: f64) -> Result<PressureStats, FluidError> {
        // Reset pressure guess cleanly per solve so step parity is deterministic.
        self.p.fill(T::ZERO);

        let stats = pressure::solve_pressure(
            &mut self.mg,
            &mut self.p,
            &self.rhs,
            self.params.helmholtz_lambda,
            self.params.pressure_solver,
        )?;

        let dt_over_h = T::from_f64(dt / self.dims.h);
        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..=self.dims.nx {
                    let idx = self.dims.u_idx(i, j, k);
                    if i > 0 && i < self.dims.nx && self.mask.ax[idx] > 0.0 {
                        let dp =
                            self.p[self.dims.cell_idx(i, j, k)].sub(self.p[self.dims.cell_idx(i - 1, j, k)]);
                        self.u[idx] = self.u[idx].sub(dt_over_h.mul(dp));
                    } else {
                        self.u[idx] = T::ZERO;
                    }
                }
            }
        }
        for k in 0..self.dims.nz {
            for j in 0..=self.dims.ny {
                for i in 0..self.dims.nx {
                    let idx = self.dims.v_idx(i, j, k);
                    if j > 0 && j < self.dims.ny && self.mask.ay[idx] > 0.0 {
                        let dp =
                            self.p[self.dims.cell_idx(i, j, k)].sub(self.p[self.dims.cell_idx(i, j - 1, k)]);
                        self.v[idx] = self.v[idx].sub(dt_over_h.mul(dp));
                    } else {
                        self.v[idx] = T::ZERO;
                    }
                }
            }
        }
        for k in 0..=self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let idx = self.dims.w_idx(i, j, k);
                    if k > 0 && k < self.dims.nz && self.mask.az[idx] > 0.0 {
                        let dp =
                            self.p[self.dims.cell_idx(i, j, k)].sub(self.p[self.dims.cell_idx(i, j, k - 1)]);
                        self.w[idx] = self.w[idx].sub(dt_over_h.mul(dp));
                    } else {
                        self.w[idx] = T::ZERO;
                    }
                }
            }
        }

        Ok(stats)
    }

    /// Exposes the prebuilt multigrid level face weights (used by the GPU upload path so CPU and
    /// GPU hierarchies match bit-for-bit).
    #[must_use]
    pub fn multigrid_levels(&self) -> &[MultigridLevel<T>] {
        &self.mg.levels
    }
}

#[inline]
pub(crate) fn boundary_thermal_flux<T: FluidScalar>(
    bc: ThermalBoundary,
    theta_cell: T,
    kappa: T,
    h: T,
    is_lo_face: bool,
) -> T {
    match bc {
        ThermalBoundary::Adiabatic => T::ZERO,
        ThermalBoundary::Dirichlet(theta_wall) => {
            let tw = T::from_f64(theta_wall);
            let diff = if is_lo_face { tw.sub(theta_cell) } else { theta_cell.sub(tw) };
            T::TWO.mul(kappa).mul(diff).div(h)
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tvd_face_value<T: FluidScalar>(
    q_ll: T,
    q_l: T,
    q_r: T,
    q_rr: T,
    open_ll: bool,
    open_rr: bool,
    vel: T,
    scheme: AdvectionScheme,
) -> T {
    match scheme {
        AdvectionScheme::Central => T::HALF.mul(q_l.add(q_r)),
        AdvectionScheme::UpwindFirstOrder => {
            if vel >= T::ZERO {
                q_l
            } else {
                q_r
            }
        }
        AdvectionScheme::TvdVanLeer => {
            if vel >= T::ZERO {
                if !open_ll {
                    return q_l;
                }
                let dq = q_r.sub(q_l);
                if dq.abs() <= T::EPS_SLOPE {
                    return q_l;
                }
                let r = q_l.sub(q_ll).div(dq);
                let phi = if r > T::ONE {
                    T::TWO.div(T::ONE.add(T::ONE.div(r)))
                } else if r > T::ZERO {
                    T::TWO.mul(r).div(T::ONE.add(r))
                } else {
                    T::ZERO
                };
                q_l.add(T::HALF.mul(phi).mul(dq))
            } else {
                if !open_rr {
                    return q_r;
                }
                let dq = q_l.sub(q_r);
                if dq.abs() <= T::EPS_SLOPE {
                    return q_r;
                }
                let r = q_r.sub(q_rr).div(dq);
                let phi = if r > T::ONE {
                    T::TWO.div(T::ONE.add(T::ONE.div(r)))
                } else if r > T::ZERO {
                    T::TWO.mul(r).div(T::ONE.add(r))
                } else {
                    T::ZERO
                };
                q_r.add(T::HALF.mul(phi).mul(dq))
            }
        }
    }
}

#[inline]
pub(crate) fn cell_displaced_air_density_anomaly(vol_frac: f64, theta: f64, rho0: f64, beta: f64) -> f64 {
    let rho_fluid = rho0 * (1.0 - beta * theta);
    vol_frac * rho_fluid - rho0
}

#[inline]
fn stamped_has_nonzero_body_vel(stamped: &StampedField) -> bool {
    stamped.u_body_x.iter().any(|&v| v != 0.0)
        || stamped.u_body_y.iter().any(|&v| v != 0.0)
        || stamped.u_body_z.iter().any(|&v| v != 0.0)
}

#[inline]
fn axis_bracket(coord: f64, len: usize) -> (usize, usize, f64) {
    if len <= 1 || !coord.is_finite() {
        return (0, 0, 0.0);
    }
    let max_idx = (len - 1) as f64;
    let clamped = coord.clamp(0.0, max_idx);
    let i0 = (clamped.floor() as usize).min(len - 1);
    let i1 = (i0 + 1).min(len - 1);
    let f = if i1 == i0 { 0.0 } else { (clamped - i0 as f64).clamp(0.0, 1.0) };
    (i0, i1, f)
}

#[inline]
fn trilinear_field(
    gx: f64,
    gy: f64,
    gz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    mut sample: impl FnMut(usize, usize, usize) -> f64,
) -> f64 {
    let (i0, i1, fx) = axis_bracket(gx, nx);
    let (j0, j1, fy) = axis_bracket(gy, ny);
    let (k0, k1, fz) = axis_bracket(gz, nz);
    let c000 = sample(i0, j0, k0);
    let c100 = sample(i1, j0, k0);
    let c010 = sample(i0, j1, k0);
    let c110 = sample(i1, j1, k0);
    let c001 = sample(i0, j0, k1);
    let c101 = sample(i1, j0, k1);
    let c011 = sample(i0, j1, k1);
    let c111 = sample(i1, j1, k1);

    let ox = 1.0 - fx;
    let oy = 1.0 - fy;
    let oz = 1.0 - fz;
    let c00 = c000 * ox + c100 * fx;
    let c10 = c010 * ox + c110 * fx;
    let c01 = c001 * ox + c101 * fx;
    let c11 = c011 * ox + c111 * fx;
    let c0 = c00 * oy + c10 * fy;
    let c1 = c01 * oy + c11 * fy;
    c0 * oz + c1 * fz
}
