//! CPU fluid visualisation kernel (`TASK-S8-06`, `docs/research/fluids.md`).
//!
//! Provides:
//! - Visualisation field selection ([`FluidVisField`]: `Theta`, `Speed`, `Pressure`, `Vorticity`,
//!   `DensityAnomaly`) and perceptually uniform / diverging colormaps ([`FluidColourMap`]: `Inferno`,
//!   `Viridis`, `RdBu`) with `NaN`-safe clamping and exact linear-RGB stop tables shared with
//!   `fluid_vis.wgsl`.
//! - Exact staggered-MAC trilinear velocity sampling (`sample_velocity_at`) and solid-masked
//!   cell-centred scalar trilinear sampling (`sample_cell_field_at`).
//! - Axis-aligned 2D slice extraction ([`FluidSliceSpec`], [`FluidSliceData`]) with solid masking
//!   and paired `OmitSolidMaskControl`.
//! - 3D RK4 velocity streamline integration ([`StreamlineSpec`], [`StreamlineSeed`],
//!   [`StreamlineTrace`]) with step-size clamping, solid-cell termination, local `|u|` or `theta`
//!   colour-coding, and paired `EulerCoarseStepControl`.

use crate::Vec3;

use super::response::FluidResponseMap;
use super::stamp::StampedField;
pub use super::surface_mesh::{
    DEFAULT_MAX_OCTREE_WIRE_BOXES, FluidFreeSurfaceData, FluidSurfaceMesh, FluidSurfaceMode,
    OctreeWireVertex, SurfaceMeshVertex, extract_free_surface_mesh, extract_octree_wireframe_lines,
    extract_octree_wireframe_lines_local, octree_level_colour,
};
use super::{FluidDims, FluidScalar, MacGrid};

/// Axis identifier for fluid slice planes and streamline rakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SliceAxis {
    /// Plane perpendicular to `+x` (`x = const`).
    X,
    /// Plane perpendicular to `+y` (`y = const`).
    Y,
    /// Plane perpendicular to `+z` (`z = const`).
    #[default]
    Z,
}

impl SliceAxis {
    /// Lowercase axis name (`"x"`, `"y"`, `"z"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }

    /// Parses `"x"`, `"y"`, or `"z"` (case-insensitive).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "x" => Some(Self::X),
            "y" => Some(Self::Y),
            "z" => Some(Self::Z),
            _ => None,
        }
    }
}

/// Physical field visualised on a fluid slice or 3D volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidVisField {
    /// Temperature anomaly `theta = T - T_0`, K (`Inferno`).
    #[default]
    Theta,
    /// Velocity magnitude `|u|`, m/s (`Viridis`).
    Speed,
    /// Kinematic pressure perturbation `p' / rho_0`, `m^2/s^2` (`RdBu`).
    Pressure,
    /// Vorticity magnitude `|curl u|`, `1/s` (`Viridis`).
    Vorticity,
    /// Density anomaly `delta_rho = -rho_0 * beta * theta`, `kg/m^3` (`RdBu`).
    DensityAnomaly,
    /// Tower gravitational sensitivity `W_t(x)` (`rad/kg`, `RdBu`).
    TowerResponse,
    /// Signed cell phase contribution `c_i = delta_rho_i * V_i * W_t(x_i)` (`rad`, `RdBu`).
    PhaseContribution,
    /// Liquid volume fill fraction `alpha in [0, 1]` (`1`, `Viridis`).
    FillFraction,
    /// Signed distance level set `phi` (`m`, `RdBu`).
    LevelSet,
}

impl FluidVisField {
    /// Every supported fluid field in canonical order.
    pub const ALL: [Self; 9] = [
        Self::Theta,
        Self::Speed,
        Self::Pressure,
        Self::Vorticity,
        Self::DensityAnomaly,
        Self::TowerResponse,
        Self::PhaseContribution,
        Self::FillFraction,
        Self::LevelSet,
    ];

    /// Lowercase field name used in commands and UI.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Theta => "theta",
            Self::Speed => "speed",
            Self::Pressure => "pressure",
            Self::Vorticity => "vorticity",
            Self::DensityAnomaly => "density",
            Self::TowerResponse => "response",
            Self::PhaseContribution => "contribution",
            Self::FillFraction => "fill",
            Self::LevelSet => "levelset",
        }
    }

    /// Parses a field name (`theta`, `speed`, `pressure`, `vorticity`, `density`, `response`, `contribution`, `fill`, `levelset`).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "theta" | "temp" | "temperature" => Some(Self::Theta),
            "speed" | "vel" | "velocity" => Some(Self::Speed),
            "pressure" | "p" => Some(Self::Pressure),
            "vorticity" | "curl" => Some(Self::Vorticity),
            "density" | "delta_rho" | "delta-rho" | "rho" => Some(Self::DensityAnomaly),
            "response" | "tower-response" | "sensitivity" => Some(Self::TowerResponse),
            "contribution" | "phase-contribution" | "phase" => Some(Self::PhaseContribution),
            "fill" | "fill_fraction" | "fill-fraction" | "vof" => Some(Self::FillFraction),
            "levelset" | "level_set" | "level-set" | "phi" | "ls" => Some(Self::LevelSet),
            _ => None,
        }
    }

    /// Physical unit string for legends.
    #[must_use]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::Theta => "K",
            Self::Speed => "m/s",
            Self::Pressure => "m^2/s^2",
            Self::Vorticity => "1/s",
            Self::DensityAnomaly => "kg/m^3",
            Self::TowerResponse => "rad/kg",
            Self::PhaseContribution => "rad",
            Self::FillFraction => "1",
            Self::LevelSet => "m",
        }
    }

    /// Default perceptually uniform / diverging colormap for this field.
    #[must_use]
    pub const fn default_colormap(self) -> FluidColourMap {
        match self {
            Self::Theta => FluidColourMap::Inferno,
            Self::Speed | Self::Vorticity | Self::FillFraction => FluidColourMap::Viridis,
            Self::Pressure
            | Self::DensityAnomaly
            | Self::TowerResponse
            | Self::PhaseContribution
            | Self::LevelSet => FluidColourMap::RdBu,
        }
    }

    /// Whether the field is signed and uses a zero-centred symmetric diverging range.
    #[must_use]
    pub const fn is_diverging(self) -> bool {
        matches!(
            self,
            Self::Pressure
                | Self::DensityAnomaly
                | Self::TowerResponse
                | Self::PhaseContribution
                | Self::LevelSet
        )
    }

    /// Whether evaluating this field requires a tower [`FluidResponseMap`].
    #[must_use]
    pub const fn needs_response(self) -> bool {
        matches!(self, Self::TowerResponse | Self::PhaseContribution)
    }
}

/// Colourmap family used for fluid slices, volumes, and streamlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidColourMap {
    /// Perceptually uniform thermal ramp (`theta`).
    #[default]
    Inferno,
    /// Perceptually uniform blue-green-yellow ramp (`|u|`, `|curl u|`).
    Viridis,
    /// Symmetric diverging blue-neutral-red ramp (`p`, `delta_rho`).
    RdBu,
}

impl FluidColourMap {
    /// Numeric shader identifier (`0` = Inferno, `1` = Viridis, `2` = RdBu).
    #[must_use]
    pub const fn shader_code(self) -> u32 {
        match self {
            Self::Inferno => 0,
            Self::Viridis => 1,
            Self::RdBu => 2,
        }
    }
}

/// Scalar quantity used to colour-code 3D velocity streamlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StreamlineColourBy {
    /// Local velocity magnitude `|u|` mapped with `Viridis`.
    #[default]
    Speed,
    /// Local temperature anomaly `theta` mapped with `Inferno`.
    Theta,
}

impl StreamlineColourBy {
    /// Lowercase name used in commands.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Speed => "speed",
            Self::Theta => "theta",
        }
    }

    /// Parses `"speed"` or `"theta"`.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "speed" | "vel" | "velocity" => Some(Self::Speed),
            "theta" | "temp" | "temperature" => Some(Self::Theta),
            _ => None,
        }
    }
}

/// 17-stop Inferno sRGB hex palette (perceptually uniform thermal ramp).
pub const INFERNO_HEX: [u32; 17] = [
    0x000004, 0x110a30, 0x280b53, 0x420a68, 0x5c126e, 0x781c6d, 0x932667, 0xae305c, 0xc73e4c, 0xdd513a,
    0xed6925, 0xf78410, 0xfca50a, 0xf9c62b, 0xf2e661, 0xf6f790, 0xfcffa4,
];

/// 17-stop Viridis sRGB hex palette (perceptually uniform).
pub const VIRIDIS_HEX: [u32; 17] = [
    0x440154, 0x48186a, 0x472d7b, 0x424086, 0x3b528b, 0x33638d, 0x2c728e, 0x26828e, 0x21918c, 0x1fa088,
    0x28ae80, 0x3dbc74, 0x5ec962, 0x84d44b, 0xaddc30, 0xd8e219, 0xfde725,
];

/// 17-stop symmetric RdBu sRGB hex palette (blue negative -> `#f7f7f7` zero -> red positive).
pub const RDBU_HEX: [u32; 17] = [
    0x053061, 0x134b86, 0x2166ac, 0x327cb7, 0x4393c3, 0x6aaad0, 0x92c5de, 0xd1e5f0, 0xf7f7f7, 0xfddbc7,
    0xf4a582, 0xe58267, 0xd6604d, 0xc43c3c, 0xb2182b, 0x8c0c25, 0x67001f,
];

/// Converts an sRGB hex colour (`0xRRGGBB`) to linear RGB `[f32; 3]` via IEC 61966-2-1.
#[must_use]
pub fn hex_to_linear(hex: u32) -> [f32; 3] {
    let ch = |shift: u32| -> f32 {
        let s = f64::from(((hex >> shift) & 0xff) as u8) / 255.0;
        let lin = if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) };
        lin as f32
    };
    [ch(16), ch(8), ch(0)]
}

/// Converts a linear RGB channel `[0, 1]` to sRGB `u8` via IEC 61966-2-1.
#[must_use]
pub fn linear_to_srgb_u8(c: f32) -> u8 {
    let lin = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
    let s = if lin <= 0.003_130_8 { 12.92 * lin } else { 1.055 * lin.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Evaluates `map` at normalised coordinate `t in [0, 1]` in linear RGB (`[f32; 3]`),
/// clamping non-finite / out-of-range values cleanly to `[0, 1]` (zero `NaN` output).
#[must_use]
pub fn colormap_linear(map: FluidColourMap, t: f32) -> [f32; 3] {
    let stops = match map {
        FluidColourMap::Inferno => &INFERNO_HEX,
        FluidColourMap::Viridis => &VIRIDIS_HEX,
        FluidColourMap::RdBu => &RDBU_HEX,
    };
    let u = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let scaled = u * 16.0;
    let i0 = (scaled.floor() as usize).min(15);
    let f = scaled - i0 as f32;
    let a = hex_to_linear(stops[i0]);
    let b = hex_to_linear(stops[i0 + 1]);
    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

/// Evaluates `map` at normalised coordinate `t in [0, 1]` in sRGB `[u8; 3]`.
#[must_use]
pub fn colormap_srgb(map: FluidColourMap, t: f32) -> [u8; 3] {
    let lin = colormap_linear(map, t);
    [linear_to_srgb_u8(lin[0]), linear_to_srgb_u8(lin[1]), linear_to_srgb_u8(lin[2])]
}

/// Normalises `value` into `[0, 1]` given `[range_min, range_max]` with `NaN` / zero-span safety.
#[must_use]
pub fn normalise_value(value: f32, range: [f32; 2]) -> f32 {
    if !value.is_finite() || !range[0].is_finite() || !range[1].is_finite() {
        return 0.0;
    }
    let span = range[1] - range[0];
    if span <= 1.0e-20 {
        return 0.5;
    }
    ((value - range[0]) / span).clamp(0.0, 1.0)
}

/// Test-only paired failing controls for fluid visualisation verification (`FV1`–`FV6`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FluidVisControl {
    /// Production behaviour: solid-masked trilinear sampling, exact colormaps, RK4 streamlines,
    /// depth-tested Beer–Lambert volume march, strictly off in `LookSpec::data()`.
    #[default]
    None,
    /// `FV1` failing control: omits solid masking on slice sampling so solid-cell values leak.
    OmitSolidMaskControl,
    /// `FV2` failing control: swaps/inverts the colormap LUT so rendered colours fail LUT parity.
    WrongColourMapControl,
    /// `FV3` failing control: integrates streamlines with 1st-order forward Euler at coarse step.
    EulerCoarseStepControl,
    /// `FV4` failing control: omits step length `ds` in Beer–Lambert optical depth integration.
    MissingStepLengthControl,
    /// `FV4` / `FV6` failing control: forces volumetric rendering active under `LookSpec::data()`.
    ForceVolumeOnDataLook,
    /// `FV6` failing control: disables Reversed-Z scene depth occlusion in volumetric ray marching.
    IgnoreDepthControl,
    /// `FV5` failing control: ignores the fluid-overlay disabled state.
    IgnoreFluidToggleControl,
}

/// Axis-aligned 2D slice configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSliceSpec {
    /// Plane normal axis (`X`, `Y`, `Z`).
    pub axis: SliceAxis,
    /// Fractional plane position along `axis` in `[0.0, 1.0]`.
    pub fraction: f32,
    /// Fluid field to sample and colour-map.
    pub field: FluidVisField,
    /// Optional explicit `[min, max]` display range (`None` computes automatic fluid-cell range).
    pub range_override: Option<[f32; 2]>,
    /// Optional output sample resolution `[width, height]` (`None` uses the grid's plane cells).
    pub resolution: Option<[usize; 2]>,
}

impl Default for FluidSliceSpec {
    fn default() -> Self {
        Self {
            axis: SliceAxis::Y,
            fraction: 0.5,
            field: FluidVisField::Theta,
            range_override: None,
            resolution: None,
        }
    }
}

/// Extracted 2D slice sample buffer on CPU (exact reference for GPU slice parity).
#[derive(Clone, Debug, PartialEq)]
pub struct FluidSliceData {
    /// Sample grid width along the plane's first tangent axis.
    pub width: usize,
    /// Sample grid height along the plane's second tangent axis.
    pub height: usize,
    /// Value range `[min, max]` used for colour mapping.
    pub range: [f32; 2],
    /// Colormap applied.
    pub colormap: FluidColourMap,
    /// Sampled scalar field values (`width * height`, row-major `(v * width + u)`).
    pub values: Vec<f32>,
    /// Per-sample solid mask (`true` = solid cell, masked out).
    pub solid: Vec<bool>,
    /// Linear RGBA colours (`[0.0, 1.0]`, `[0; 4]` on masked solid pixels).
    pub linear_rgba: Vec<[f32; 4]>,
    /// sRGB8 RGBA colours (`[0, 0, 0, 0]` on masked solid pixels).
    pub srgb_rgba: Vec<[u8; 4]>,
}

/// Extracted 3D single-precision fluid field and solid-fluid mask ready for GPU 3D texture upload.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidVolumeData {
    /// Grid dimensions and world placement.
    pub dims: FluidDims,
    /// Visualised field.
    pub field: FluidVisField,
    /// Cell-centred field values (`nx * ny * nz`, `x` fastest, `y`, `z` slowest).
    pub values: Vec<f32>,
    /// Per-cell fluid mask (`255` = fluid, `0` = solid; scaled by `vol_frac`).
    pub fluid_mask_u8: Vec<u8>,
    /// Automatic `[min, max]` range over fluid cells (`[0, 1]` fallback when constant zero).
    pub auto_range: [f32; 2],
}

/// Seed pattern for 3D velocity streamlines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StreamlineSeed {
    /// Uniform rake line between `start` and `end` in world metres with `count` seeds.
    Rake {
        /// World-space start point, metres.
        start: Vec3,
        /// World-space end point, metres.
        end: Vec3,
        /// Number of seed points along the rake (`>= 1`).
        count: usize,
    },
    /// Uniform grid on an axis-aligned slice plane (`axis` at `fraction in [0, 1]`, `nu x nv` seeds).
    PlaneGrid {
        /// Normal axis of the seeding plane.
        axis: SliceAxis,
        /// Fractional position along `axis` in `[0, 1]`.
        fraction: f32,
        /// Seed count along the first tangent axis.
        nu: usize,
        /// Seed count along the second tangent axis.
        nv: usize,
    },
}

impl Default for StreamlineSeed {
    fn default() -> Self {
        Self::PlaneGrid { axis: SliceAxis::Y, fraction: 0.5, nu: 6, nv: 6 }
    }
}

/// Configuration for 3D RK4 velocity streamline integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamlineSpec {
    /// Seed geometry.
    pub seeds: StreamlineSeed,
    /// Maximum integration steps per streamline.
    pub max_steps: usize,
    /// Nominal step time `dt`, seconds (clamped per step so spatial advance `<= max_step_cells * h`).
    pub dt: f64,
    /// Maximum spatial advance per step as a multiple of grid pitch `h` (e.g. `0.25`).
    pub max_step_cells: f64,
    /// Minimum speed below which integration terminates as stagnant, m/s.
    pub min_speed: f64,
    /// Field used to colour-code streamline segments (`Speed` or `Theta`).
    pub colour_by: StreamlineColourBy,
}

impl Default for StreamlineSpec {
    fn default() -> Self {
        Self {
            seeds: StreamlineSeed::default(),
            max_steps: 256,
            dt: 0.05,
            max_step_cells: 0.25,
            min_speed: 1.0e-7,
            colour_by: StreamlineColourBy::Speed,
        }
    }
}

/// One vertex along an integrated 3D streamline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamlineVertex {
    /// World-space position, metres.
    pub pos: Vec3,
    /// Local speed `|u|`, m/s.
    pub speed: f64,
    /// Local temperature anomaly `theta`, K.
    pub theta: f64,
}

/// Reason a streamline terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamlineStop {
    /// Reached `max_steps`.
    MaxSteps,
    /// Entered a solid cell.
    HitSolid,
    /// Exited the grid bounding box.
    ExitedDomain,
    /// Local speed fell below `min_speed` or non-finite velocity encountered.
    Stagnant,
}

/// One integrated 3D streamline trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamlineTrace {
    /// Ordered vertices from seed point onward.
    pub vertices: Vec<StreamlineVertex>,
    /// Termination reason.
    pub stop: StreamlineStop,
}

/// Complete set of integrated streamlines and their global colour range.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamlineSet {
    /// Integrated trajectories.
    pub traces: Vec<StreamlineTrace>,
    /// Global `[min, max]` range of the colour-coding scalar (`|u|` or `theta`).
    pub range: [f32; 2],
    /// Colormap matching `colour_by`.
    pub colormap: FluidColourMap,
}

/// Hard safety caps for viewer streamlines so hostile inputs stay bounded.
pub const MAX_VIS_STREAMLINES: usize = 256;
/// Hard cap on integration steps per streamline.
pub const MAX_VIS_STREAMLINE_STEPS: usize = 2_048;

impl<T: FluidScalar> MacGrid<T> {
    /// Computes cell-centred velocity Jacobian `jac[comp][axis] = d(u_comp) / d(x_axis)` at
    /// cell `(i, j, k)`, `1/s` (zero on solid cells; central differences on fluid neighbours and
    /// one-sided at walls).
    #[must_use]
    pub fn cell_velocity_jacobian(&self, i: usize, j: usize, k: usize) -> [[f64; 3]; 3] {
        let idx = self.dims.cell_idx(i, j, k);
        if self.mask.solid[idx] != 0 {
            return [[0.0; 3]; 3];
        }
        let vel_at_cell = |ii: usize, jj: usize, kk: usize| -> [f64; 3] {
            let ux = 0.5
                * (self.u[self.dims.u_idx(ii, jj, kk)].to_f64()
                    + self.u[self.dims.u_idx(ii + 1, jj, kk)].to_f64());
            let vy = 0.5
                * (self.v[self.dims.v_idx(ii, jj, kk)].to_f64()
                    + self.v[self.dims.v_idx(ii, jj + 1, kk)].to_f64());
            let wz = 0.5
                * (self.w[self.dims.w_idx(ii, jj, kk)].to_f64()
                    + self.w[self.dims.w_idx(ii, jj, kk + 1)].to_f64());
            [ux, vy, wz]
        };

        let vc = vel_at_cell(i, j, k);
        let inv_h = 1.0 / self.dims.h;
        let is_fluid = |ii: usize, jj: usize, kk: usize| self.mask.solid[self.dims.cell_idx(ii, jj, kk)] == 0;

        let deriv_x = |comp: usize| -> f64 {
            if self.dims.nx <= 1 {
                return 0.0;
            }
            let has_m = i > 0 && is_fluid(i - 1, j, k);
            let has_p = i + 1 < self.dims.nx && is_fluid(i + 1, j, k);
            match (has_m, has_p) {
                (true, true) => {
                    0.5 * (vel_at_cell(i + 1, j, k)[comp] - vel_at_cell(i - 1, j, k)[comp]) * inv_h
                }
                (false, true) => (vel_at_cell(i + 1, j, k)[comp] - vc[comp]) * inv_h,
                (true, false) => (vc[comp] - vel_at_cell(i - 1, j, k)[comp]) * inv_h,
                (false, false) => 0.0,
            }
        };
        let deriv_y = |comp: usize| -> f64 {
            if self.dims.ny <= 1 {
                return 0.0;
            }
            let has_m = j > 0 && is_fluid(i, j - 1, k);
            let has_p = j + 1 < self.dims.ny && is_fluid(i, j + 1, k);
            match (has_m, has_p) {
                (true, true) => {
                    0.5 * (vel_at_cell(i, j + 1, k)[comp] - vel_at_cell(i, j - 1, k)[comp]) * inv_h
                }
                (false, true) => (vel_at_cell(i, j + 1, k)[comp] - vc[comp]) * inv_h,
                (true, false) => (vc[comp] - vel_at_cell(i, j - 1, k)[comp]) * inv_h,
                (false, false) => 0.0,
            }
        };
        let deriv_z = |comp: usize| -> f64 {
            if self.dims.nz <= 1 {
                return 0.0;
            }
            let has_m = k > 0 && is_fluid(i, j, k - 1);
            let has_p = k + 1 < self.dims.nz && is_fluid(i, j, k + 1);
            match (has_m, has_p) {
                (true, true) => {
                    0.5 * (vel_at_cell(i, j, k + 1)[comp] - vel_at_cell(i, j, k - 1)[comp]) * inv_h
                }
                (false, true) => (vel_at_cell(i, j, k + 1)[comp] - vc[comp]) * inv_h,
                (true, false) => (vc[comp] - vel_at_cell(i, j, k - 1)[comp]) * inv_h,
                (false, false) => 0.0,
            }
        };

        [
            [deriv_x(0), deriv_y(0), deriv_z(0)],
            [deriv_x(1), deriv_y(1), deriv_z(1)],
            [deriv_x(2), deriv_y(2), deriv_z(2)],
        ]
    }

    /// Computes cell-centred vorticity magnitude `|curl u|` at cell `(i, j, k)`, `1/s`
    /// (`0.0` on solid cells; uses central differences on fluid neighbours and one-sided at walls).
    #[must_use]
    pub fn cell_vorticity_mag(&self, i: usize, j: usize, k: usize) -> f64 {
        let jac = self.cell_velocity_jacobian(i, j, k);
        let ox = jac[2][1] - jac[1][2];
        let oy = jac[0][2] - jac[2][0];
        let oz = jac[1][0] - jac[0][1];
        (ox * ox + oy * oy + oz * oz).sqrt()
    }

    /// Computes cell-centred symmetric strain-rate magnitude `|S| = sqrt(2 * S_ij * S_ij)` at cell
    /// `(i, j, k)`, `1/s` (`0.0` on solid cells, uniform flow, or rigid-body rotation).
    #[must_use]
    pub fn cell_strain_rate_mag(&self, i: usize, j: usize, k: usize) -> f64 {
        let jac = self.cell_velocity_jacobian(i, j, k);
        let mut sum_sq = 0.0;
        for (a, row_a) in jac.iter().enumerate() {
            for (b, &j_ab) in row_a.iter().enumerate() {
                let s_ab = 0.5 * (j_ab + jac[b][a]);
                sum_sq += s_ab * s_ab;
            }
        }
        (2.0 * sum_sq).sqrt()
    }

    /// Extracts `field` and the solid-fluid mask into a dense 3D `f32` volume ready for CPU slice
    /// sampling or GPU 3D texture upload.
    #[must_use]
    pub fn extract_volume_data(&self, field: FluidVisField, control: FluidVisControl) -> FluidVolumeData {
        self.extract_volume_data_with_response(field, None, None, control)
    }

    /// Extracts `field` with an optional tower [`FluidResponseMap`] and [`StampedField`] for
    /// [`FluidVisField::TowerResponse`] and [`FluidVisField::PhaseContribution`].
    ///
    /// When `control == FluidVisControl::OmitSolidMaskControl`, solid cells retain their raw `theta`/`p`
    /// values instead of being masked out, serving as the paired failing control for `FV1`.
    #[must_use]
    pub fn extract_volume_data_with_response(
        &self,
        field: FluidVisField,
        response: Option<&FluidResponseMap>,
        stamped: Option<&StampedField>,
        control: FluidVisControl,
    ) -> FluidVolumeData {
        let count = self.dims.cell_count();
        let mut values = Vec::with_capacity(count);
        let mut fluid_mask_u8 = Vec::with_capacity(count);
        let omit_mask = control == FluidVisControl::OmitSolidMaskControl;

        let contribution = if field == FluidVisField::PhaseContribution {
            response.and_then(|r| {
                let st = stamped.filter(|s| s.dims == self.dims);
                r.contribute_mac_grid(self, st).ok()
            })
        } else {
            None
        };
        let matching_response = response.filter(|r| r.dims == self.dims);

        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let rho0 = self.params.rho0;
        let beta = self.params.beta;

        for k in 0..self.dims.nz {
            for j in 0..self.dims.ny {
                for i in 0..self.dims.nx {
                    let c = self.dims.cell_idx(i, j, k);
                    let is_solid = self.mask.solid[c] != 0;
                    let vf = self.mask.vol_frac[c];
                    let mask_u8 = if is_solid && !omit_mask {
                        0u8
                    } else if omit_mask {
                        255u8
                    } else {
                        ((vf.clamp(0.0, 1.0) * 255.0).round() as u8).max(1)
                    };
                    fluid_mask_u8.push(mask_u8);

                    let raw_val = match field {
                        FluidVisField::Theta => self.theta[c].to_f64(),
                        FluidVisField::Speed => {
                            let ux = 0.5
                                * (self.u[self.dims.u_idx(i, j, k)].to_f64()
                                    + self.u[self.dims.u_idx(i + 1, j, k)].to_f64());
                            let vy = 0.5
                                * (self.v[self.dims.v_idx(i, j, k)].to_f64()
                                    + self.v[self.dims.v_idx(i, j + 1, k)].to_f64());
                            let wz = 0.5
                                * (self.w[self.dims.w_idx(i, j, k)].to_f64()
                                    + self.w[self.dims.w_idx(i, j, k + 1)].to_f64());
                            (ux * ux + vy * vy + wz * wz).sqrt()
                        }
                        FluidVisField::Pressure => self.p[c].to_f64(),
                        FluidVisField::Vorticity => self.cell_vorticity_mag(i, j, k),
                        FluidVisField::DensityAnomaly => -rho0 * beta * self.theta[c].to_f64(),
                        FluidVisField::TowerResponse => {
                            matching_response.map_or(0.0, |r| r.mass_weights_rad_kg[c])
                        }
                        FluidVisField::PhaseContribution => {
                            contribution.as_ref().map_or(0.0, |cm| cm.cell_phase_rad[c])
                        }
                        FluidVisField::FillFraction => self.mask.vol_frac[c].clamp(0.0, 1.0),
                        FluidVisField::LevelSet => (0.5 - self.mask.vol_frac[c]) * self.dims.h,
                    };

                    let val = if is_solid && !omit_mask {
                        0.0_f32
                    } else if raw_val.is_finite() {
                        raw_val as f32
                    } else {
                        0.0_f32
                    };
                    values.push(val);

                    if (!is_solid || omit_mask) && val.is_finite() {
                        min_v = min_v.min(val);
                        max_v = max_v.max(val);
                    }
                }
            }
        }

        let auto_range = if !min_v.is_finite() || !max_v.is_finite() {
            if field.is_diverging() { [-1.0, 1.0] } else { [0.0, 1.0] }
        } else if field.is_diverging() {
            let m = min_v.abs().max(max_v.abs());
            if m <= 1.0e-20 { [-1.0, 1.0] } else { [-m, m] }
        } else if (max_v - min_v).abs() <= 1.0e-20 {
            [min_v, min_v + 1.0]
        } else {
            [min_v, max_v]
        };

        FluidVolumeData { dims: self.dims, field, values, fluid_mask_u8, auto_range }
    }

    /// Returns `true` when world position `pos` falls inside the grid and its containing cell is solid.
    #[must_use]
    pub fn is_solid_at(&self, pos: Vec3) -> bool {
        let Some((ci, cj, ck)) = self.cell_at(pos) else {
            return false;
        };
        self.mask.solid[self.dims.cell_idx(ci, cj, ck)] != 0
    }

    /// Containing cell indices `(i, j, k)` for world position `pos`, or `None` if outside the grid.
    #[must_use]
    pub fn cell_at(&self, pos: Vec3) -> Option<(usize, usize, usize)> {
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            return None;
        }
        let inv_h = 1.0 / self.dims.h;
        let lx = (pos.x - self.dims.origin.x) * inv_h;
        let ly = (pos.y - self.dims.origin.y) * inv_h;
        let lz = (pos.z - self.dims.origin.z) * inv_h;
        let nx = self.dims.nx as f64;
        let ny = self.dims.ny as f64;
        let nz = self.dims.nz as f64;
        if lx < 0.0 || lx > nx || ly < 0.0 || ly > ny || lz < 0.0 || lz > nz {
            return None;
        }
        let i = (lx.floor() as isize).clamp(0, self.dims.nx as isize - 1) as usize;
        let j = (ly.floor() as isize).clamp(0, self.dims.ny as isize - 1) as usize;
        let k = (lz.floor() as isize).clamp(0, self.dims.nz as isize - 1) as usize;
        Some((i, j, k))
    }

    /// Exact staggered MAC trilinear velocity interpolation at world position `pos`.
    ///
    /// Samples `u` at `(i*h, (j+0.5)*h, (k+0.5)*h)`, `v` at `((i+0.5)*h, j*h, (k+0.5)*h)`, and
    /// `w` at `((i+0.5)*h, (j+0.5)*h, k*h)`. Returns `None` if `pos` is outside the domain or inside
    /// a solid cell.
    #[must_use]
    pub fn sample_velocity_at(&self, pos: Vec3) -> Option<Vec3> {
        let (ci, cj, ck) = self.cell_at(pos)?;
        if self.mask.solid[self.dims.cell_idx(ci, cj, ck)] != 0 {
            return None;
        }
        let inv_h = 1.0 / self.dims.h;
        let lx = (pos.x - self.dims.origin.x) * inv_h;
        let ly = (pos.y - self.dims.origin.y) * inv_h;
        let lz = (pos.z - self.dims.origin.z) * inv_h;

        let ux = sample_staggered_component(
            &self.u,
            self.dims.nx + 1,
            self.dims.ny,
            self.dims.nz,
            lx,
            ly - 0.5,
            lz - 0.5,
        );
        let vy = sample_staggered_component(
            &self.v,
            self.dims.nx,
            self.dims.ny + 1,
            self.dims.nz,
            lx - 0.5,
            ly,
            lz - 0.5,
        );
        let wz = sample_staggered_component(
            &self.w,
            self.dims.nx,
            self.dims.ny,
            self.dims.nz + 1,
            lx - 0.5,
            ly - 0.5,
            lz,
        );
        if !ux.is_finite() || !vy.is_finite() || !wz.is_finite() {
            return None;
        }
        Some(Vec3::new(ux, vy, wz))
    }

    /// Cell-centred trilinear scalar sampling at world position `pos` (exact CPU twin of
    /// `sample_volume_trilinear` in `fluid_vis.wgsl`).
    #[must_use]
    pub fn sample_temperature_at(&self, pos: Vec3) -> Option<f64> {
        let (ci, cj, ck) = self.cell_at(pos)?;
        if self.mask.solid[self.dims.cell_idx(ci, cj, ck)] != 0 {
            return None;
        }
        let inv_h = 1.0 / self.dims.h;
        let lx = (pos.x - self.dims.origin.x) * inv_h - 0.5;
        let ly = (pos.y - self.dims.origin.y) * inv_h - 0.5;
        let lz = (pos.z - self.dims.origin.z) * inv_h - 0.5;
        let val = sample_cell_trilinear_generic(
            self.dims,
            &self.mask.solid,
            lx,
            ly,
            lz,
            |idx| self.theta[idx].to_f64(),
            false,
        );
        Some(val)
    }

    /// Samples an axis-aligned 2D slice across the grid, producing exact CPU scalar values, solid
    /// mask, linear RGBA, and sRGB8 colours matching `fluid_vis.wgsl`.
    #[must_use]
    pub fn sample_slice(&self, spec: &FluidSliceSpec, control: FluidVisControl) -> FluidSliceData {
        self.sample_slice_with_response(spec, None, None, control)
    }

    /// Samples an axis-aligned 2D slice with an optional tower [`FluidResponseMap`] and
    /// [`StampedField`] for [`FluidVisField::TowerResponse`] and [`FluidVisField::PhaseContribution`].
    #[must_use]
    pub fn sample_slice_with_response(
        &self,
        spec: &FluidSliceSpec,
        response: Option<&FluidResponseMap>,
        stamped: Option<&StampedField>,
        control: FluidVisControl,
    ) -> FluidSliceData {
        let vol = self.extract_volume_data_with_response(spec.field, response, stamped, control);
        let range = spec.range_override.unwrap_or(vol.auto_range);
        let colormap = if control == FluidVisControl::WrongColourMapControl {
            match spec.field.default_colormap() {
                FluidColourMap::Inferno => FluidColourMap::RdBu,
                FluidColourMap::Viridis => FluidColourMap::Inferno,
                FluidColourMap::RdBu => FluidColourMap::Viridis,
            }
        } else {
            spec.field.default_colormap()
        };

        let (def_w, def_h) = match spec.axis {
            SliceAxis::X => (self.dims.ny, self.dims.nz),
            SliceAxis::Y => (self.dims.nx, self.dims.nz),
            SliceAxis::Z => (self.dims.nx, self.dims.ny),
        };
        let [width, height] = spec.resolution.unwrap_or([def_w, def_h]);
        let width = width.max(1);
        let height = height.max(1);
        let frac = if spec.fraction.is_finite() { f64::from(spec.fraction.clamp(0.0, 1.0)) } else { 0.5 };
        let omit_mask = control == FluidVisControl::OmitSolidMaskControl;

        let total = width * height;
        let mut values = Vec::with_capacity(total);
        let mut solid = Vec::with_capacity(total);
        let mut linear_rgba = Vec::with_capacity(total);
        let mut srgb_rgba = Vec::with_capacity(total);

        let nx_f = self.dims.nx as f64;
        let ny_f = self.dims.ny as f64;
        let nz_f = self.dims.nz as f64;

        for row in 0..height {
            let v_frac = (row as f64 + 0.5) / height as f64;
            for col in 0..width {
                let u_frac = (col as f64 + 0.5) / width as f64;
                let (lx, ly, lz) = match spec.axis {
                    SliceAxis::X => (frac * nx_f, u_frac * ny_f, v_frac * nz_f),
                    SliceAxis::Y => (u_frac * nx_f, frac * ny_f, v_frac * nz_f),
                    SliceAxis::Z => (u_frac * nx_f, v_frac * ny_f, frac * nz_f),
                };
                let (val, is_solid) = sample_volume_f32(&vol, lx as f32, ly as f32, lz as f32, omit_mask);
                values.push(val);
                solid.push(is_solid);
                if is_solid {
                    linear_rgba.push([0.0; 4]);
                    srgb_rgba.push([0; 4]);
                } else {
                    let norm_t = normalise_value(val, range);
                    let t =
                        if control == FluidVisControl::WrongColourMapControl { 1.0 - norm_t } else { norm_t };
                    let lin = colormap_linear(colormap, t);
                    let srgb = [
                        linear_to_srgb_u8(lin[0]),
                        linear_to_srgb_u8(lin[1]),
                        linear_to_srgb_u8(lin[2]),
                        255,
                    ];
                    linear_rgba.push([lin[0], lin[1], lin[2], 1.0]);
                    srgb_rgba.push(srgb);
                }
            }
        }

        FluidSliceData { width, height, range, colormap, values, solid, linear_rgba, srgb_rgba }
    }

    /// Generates and integrates 3D velocity streamlines through the staggered MAC velocity field.
    ///
    /// Production uses 4th-order Runge–Kutta (`RK4`) with per-step clamping (`<= max_step_cells * h`).
    /// When `control == FluidVisControl::EulerCoarseStepControl`, integrates with 1st-order forward
    /// Euler without sub-cell clamping (paired failing control for `FV3`).
    #[must_use]
    pub fn generate_streamlines(&self, spec: &StreamlineSpec, control: FluidVisControl) -> StreamlineSet {
        let seeds = build_seed_points(self.dims, spec.seeds);
        let max_steps = spec.max_steps.min(MAX_VIS_STREAMLINE_STEPS);
        let dt_nom = if spec.dt.is_finite() && spec.dt > 0.0 { spec.dt } else { 0.05 };
        let max_step_m = if spec.max_step_cells.is_finite() && spec.max_step_cells > 0.0 {
            spec.max_step_cells * self.dims.h
        } else {
            0.25 * self.dims.h
        };
        let min_speed =
            if spec.min_speed.is_finite() && spec.min_speed >= 0.0 { spec.min_speed } else { 1.0e-7 };
        let use_euler = control == FluidVisControl::EulerCoarseStepControl;

        let mut traces = Vec::with_capacity(seeds.len());
        let mut min_c = f32::INFINITY;
        let mut max_c = f32::NEG_INFINITY;

        for seed in seeds {
            if self.cell_at(seed).is_none() || self.is_solid_at(seed) {
                continue;
            }
            let Some(v0) = self.sample_velocity_at(seed) else {
                continue;
            };
            let s0 = v0.length();
            if !s0.is_finite() || s0 < min_speed {
                continue;
            }
            let th0 = self.sample_temperature_at(seed).unwrap_or(0.0);
            let mut vertices = Vec::with_capacity(max_steps.min(256) + 1);
            vertices.push(StreamlineVertex { pos: seed, speed: s0, theta: th0 });

            let record_scalar = |s: f64, th: f64, min_c: &mut f32, max_c: &mut f32| {
                let c = match spec.colour_by {
                    StreamlineColourBy::Speed => s as f32,
                    StreamlineColourBy::Theta => th as f32,
                };
                if c.is_finite() {
                    *min_c = min_c.min(c);
                    *max_c = max_c.max(c);
                }
            };
            record_scalar(s0, th0, &mut min_c, &mut max_c);

            let mut pos = seed;
            let mut stop = StreamlineStop::MaxSteps;

            for _ in 0..max_steps {
                let Some(k1) = self.sample_velocity_at(pos) else {
                    stop = if self.cell_at(pos).is_none() {
                        StreamlineStop::ExitedDomain
                    } else {
                        StreamlineStop::HitSolid
                    };
                    break;
                };
                let speed = k1.length();
                if !speed.is_finite() || speed < min_speed {
                    stop = StreamlineStop::Stagnant;
                    break;
                }

                let next = if use_euler {
                    pos + k1 * dt_nom
                } else {
                    let h_step = dt_nom.min(max_step_m / speed);
                    let p2 = pos + k1 * (0.5 * h_step);
                    let Some(k2) = self.sample_velocity_at(p2) else {
                        stop = if self.cell_at(p2).is_none() {
                            StreamlineStop::ExitedDomain
                        } else {
                            StreamlineStop::HitSolid
                        };
                        break;
                    };
                    let p3 = pos + k2 * (0.5 * h_step);
                    let Some(k3) = self.sample_velocity_at(p3) else {
                        stop = if self.cell_at(p3).is_none() {
                            StreamlineStop::ExitedDomain
                        } else {
                            StreamlineStop::HitSolid
                        };
                        break;
                    };
                    let p4 = pos + k3 * h_step;
                    let Some(k4) = self.sample_velocity_at(p4) else {
                        stop = if self.cell_at(p4).is_none() {
                            StreamlineStop::ExitedDomain
                        } else {
                            StreamlineStop::HitSolid
                        };
                        break;
                    };
                    pos + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h_step / 6.0)
                };

                if self.cell_at(next).is_none() {
                    stop = StreamlineStop::ExitedDomain;
                    break;
                }
                if self.is_solid_at(next) {
                    stop = StreamlineStop::HitSolid;
                    break;
                }
                let Some(vn) = self.sample_velocity_at(next) else {
                    stop = StreamlineStop::Stagnant;
                    break;
                };
                let sn = vn.length();
                if !sn.is_finite() {
                    stop = StreamlineStop::Stagnant;
                    break;
                }
                let thn = self.sample_temperature_at(next).unwrap_or(0.0);
                vertices.push(StreamlineVertex { pos: next, speed: sn, theta: thn });
                record_scalar(sn, thn, &mut min_c, &mut max_c);
                pos = next;
                if sn < min_speed {
                    stop = StreamlineStop::Stagnant;
                    break;
                }
            }

            if vertices.len() >= 2 {
                traces.push(StreamlineTrace { vertices, stop });
            }
        }

        let range = if !min_c.is_finite() || !max_c.is_finite() {
            [0.0, 1.0]
        } else if (max_c - min_c).abs() <= 1.0e-20 {
            [min_c, min_c + 1.0]
        } else {
            [min_c, max_c]
        };
        let colormap = match spec.colour_by {
            StreamlineColourBy::Speed => FluidColourMap::Viridis,
            StreamlineColourBy::Theta => FluidColourMap::Inferno,
        };
        StreamlineSet { traces, range, colormap }
    }
}

/// Builds bounded world-space seed points for [`StreamlineSeed`].
#[must_use]
pub fn build_seed_points(dims: FluidDims, seed: StreamlineSeed) -> Vec<Vec3> {
    match seed {
        StreamlineSeed::Rake { start, end, count } => {
            let n = count.clamp(1, MAX_VIS_STREAMLINES);
            if n == 1 {
                return vec![(start + end) * 0.5];
            }
            (0..n)
                .map(|i| {
                    let t = i as f64 / (n - 1) as f64;
                    start + (end - start) * t
                })
                .collect()
        }
        StreamlineSeed::PlaneGrid { axis, fraction, nu, nv } => {
            let nu = nu.max(1);
            let nv = nv.max(1);
            let total = nu.saturating_mul(nv);
            let (eff_u, eff_v) = if total > MAX_VIS_STREAMLINES {
                let scale = (MAX_VIS_STREAMLINES as f64 / total as f64).sqrt();
                ((nu as f64 * scale).floor().max(1.0) as usize, (nv as f64 * scale).floor().max(1.0) as usize)
            } else {
                (nu, nv)
            };
            let frac = if fraction.is_finite() { f64::from(fraction.clamp(0.0, 1.0)) } else { 0.5 };
            let ex = dims.nx as f64 * dims.h;
            let ey = dims.ny as f64 * dims.h;
            let ez = dims.nz as f64 * dims.h;
            let margin = 0.08;
            let interp = |idx: usize, count: usize| -> f64 {
                if count == 1 {
                    0.5
                } else {
                    margin + (1.0 - 2.0 * margin) * (idx as f64 / (count - 1) as f64)
                }
            };
            let mut out = Vec::with_capacity(eff_u * eff_v);
            for iv in 0..eff_v {
                let tv = interp(iv, eff_v);
                for iu in 0..eff_u {
                    let tu = interp(iu, eff_u);
                    let p = match axis {
                        SliceAxis::X => Vec3::new(frac * ex, tu * ey, tv * ez),
                        SliceAxis::Y => Vec3::new(tu * ex, frac * ey, tv * ez),
                        SliceAxis::Z => Vec3::new(tu * ex, tv * ey, frac * ez),
                    };
                    out.push(dims.origin + p);
                }
            }
            out
        }
    }
}

/// Samples a cell-centred [`FluidVolumeData`] using either 8-corner solid-masked trilinear
/// interpolation ([`FluidSurfaceMode::Smooth`]) or nearest-cell lookup ([`FluidSurfaceMode::Voxel`]),
/// matching `fluid_vis.wgsl`.
#[must_use]
pub fn sample_volume_f32_with_mode(
    vol: &FluidVolumeData,
    lx: f32,
    ly: f32,
    lz: f32,
    omit_solid_mask: bool,
    mode: FluidSurfaceMode,
) -> (f32, bool) {
    if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
        return (0.0, false);
    }
    let nx = vol.dims.nx;
    let ny = vol.dims.ny;
    let nz = vol.dims.nz;
    let ci = (lx.floor() as isize).clamp(0, nx as isize - 1) as usize;
    let cj = (ly.floor() as isize).clamp(0, ny as isize - 1) as usize;
    let ck = (lz.floor() as isize).clamp(0, nz as isize - 1) as usize;
    let c_idx = vol.dims.cell_idx(ci, cj, ck);
    let cell_mask = f32::from(vol.fluid_mask_u8[c_idx]) / 255.0;
    if !omit_solid_mask && cell_mask <= 0.0 {
        return (0.0, true);
    }
    if mode == FluidSurfaceMode::Voxel {
        let v = vol.values[c_idx];
        return (if v.is_finite() { v } else { 0.0 }, false);
    }
    sample_volume_f32(vol, lx, ly, lz, omit_solid_mask)
}

/// Extracts a [`FluidVolumeData`] volume buffer from a [`FluidFreeSurfaceData`] snapshot for
/// [`FluidVisField::FillFraction`] or [`FluidVisField::LevelSet`] slice/volume visualisation.
#[must_use]
pub fn extract_free_surface_volume_data(
    fs: &FluidFreeSurfaceData,
    field: FluidVisField,
    control: FluidVisControl,
) -> FluidVolumeData {
    let count = fs.dims.cell_count();
    let mut values = Vec::with_capacity(count);
    let mut fluid_mask_u8 = Vec::with_capacity(count);
    let omit_mask = control == FluidVisControl::OmitSolidMaskControl;

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;

    for idx in 0..count {
        let is_solid = fs.solid.as_deref().is_some_and(|s| s[idx] != 0);
        fluid_mask_u8.push(if is_solid && !omit_mask { 0 } else { 255 });
        let raw_val = match field {
            FluidVisField::LevelSet => match &fs.level_set {
                Some(ls) => ls[idx],
                None => (0.5 - fs.fill[idx]) * fs.dims.h,
            },
            _ => fs.fill[idx].clamp(0.0, 1.0),
        };
        let val = if is_solid && !omit_mask {
            0.0_f32
        } else if raw_val.is_finite() {
            raw_val as f32
        } else {
            0.0_f32
        };
        values.push(val);
        if (!is_solid || omit_mask) && val.is_finite() {
            min_v = min_v.min(val);
            max_v = max_v.max(val);
        }
    }

    let auto_range = if field == FluidVisField::FillFraction {
        [0.0, 1.0]
    } else if !min_v.is_finite() || !max_v.is_finite() {
        if field.is_diverging() { [-1.0, 1.0] } else { [0.0, 1.0] }
    } else if field.is_diverging() {
        let m = min_v.abs().max(max_v.abs());
        if m <= 1.0e-20 { [-1.0, 1.0] } else { [-m, m] }
    } else if (max_v - min_v).abs() <= 1.0e-20 {
        [min_v, min_v + 1.0]
    } else {
        [min_v, max_v]
    };

    FluidVolumeData { dims: fs.dims, field, values, fluid_mask_u8, auto_range }
}

/// Samples a cell-centred [`FluidVolumeData`] using the exact 8-corner solid-masked trilinear
/// formulation mirrored in `fluid_vis.wgsl`.
#[must_use]
pub fn sample_volume_f32(
    vol: &FluidVolumeData,
    lx: f32,
    ly: f32,
    lz: f32,
    omit_solid_mask: bool,
) -> (f32, bool) {
    if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
        return (0.0, false);
    }
    let nx = vol.dims.nx;
    let ny = vol.dims.ny;
    let nz = vol.dims.nz;
    let ci = (lx.floor() as isize).clamp(0, nx as isize - 1) as usize;
    let cj = (ly.floor() as isize).clamp(0, ny as isize - 1) as usize;
    let ck = (lz.floor() as isize).clamp(0, nz as isize - 1) as usize;
    let c_idx = vol.dims.cell_idx(ci, cj, ck);
    let cell_mask = f32::from(vol.fluid_mask_u8[c_idx]) / 255.0;
    if !omit_solid_mask && cell_mask <= 0.0 {
        return (0.0, true);
    }

    let fx = (lx - 0.5).clamp(0.0, (nx - 1) as f32);
    let fy = (ly - 0.5).clamp(0.0, (ny - 1) as f32);
    let fz = (lz - 0.5).clamp(0.0, (nz - 1) as f32);

    let i0 = (fx.floor() as usize).min(nx - 1);
    let j0 = (fy.floor() as usize).min(ny - 1);
    let k0 = (fz.floor() as usize).min(nz - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let k1 = (k0 + 1).min(nz - 1);
    let tx = fx - i0 as f32;
    let ty = fy - j0 as f32;
    let tz = fz - k0 as f32;

    let mut sum = 0.0_f32;
    let mut kept = 0.0_f32;
    for oz in 0..2 {
        let kz = if oz == 0 { k0 } else { k1 };
        let wz = if oz == 0 { 1.0 - tz } else { tz };
        for oy in 0..2 {
            let jy = if oy == 0 { j0 } else { j1 };
            let wy = if oy == 0 { 1.0 - ty } else { ty };
            for ox in 0..2 {
                let ix = if ox == 0 { i0 } else { i1 };
                let wx = if ox == 0 { 1.0 - tx } else { tx };
                let w = wx * wy * wz;
                let idx = vol.dims.cell_idx(ix, jy, kz);
                let val = vol.values[idx];
                if omit_solid_mask {
                    sum += w * val;
                    kept += w;
                } else {
                    let m = f32::from(vol.fluid_mask_u8[idx]) / 255.0;
                    if m > 0.0 {
                        let wm = w * m;
                        sum += wm * val;
                        kept += wm;
                    }
                }
            }
        }
    }

    let out = if kept > 1.0e-5 { sum / kept } else { 0.0 };
    (if out.is_finite() { out } else { 0.0 }, false)
}

fn sample_staggered_component<T: FluidScalar>(
    arr: &[T],
    sx: usize,
    sy: usize,
    sz: usize,
    gx: f64,
    gy: f64,
    gz: f64,
) -> f64 {
    let cx = gx.clamp(0.0, (sx - 1) as f64);
    let cy = gy.clamp(0.0, (sy - 1) as f64);
    let cz = gz.clamp(0.0, (sz - 1) as f64);
    let i0 = (cx.floor() as usize).min(sx - 1);
    let j0 = (cy.floor() as usize).min(sy - 1);
    let k0 = (cz.floor() as usize).min(sz - 1);
    let i1 = (i0 + 1).min(sx - 1);
    let j1 = (j0 + 1).min(sy - 1);
    let k1 = (k0 + 1).min(sz - 1);
    let tx = cx - i0 as f64;
    let ty = cy - j0 as f64;
    let tz = cz - k0 as f64;

    let at = |i: usize, j: usize, k: usize| arr[(k * sy + j) * sx + i].to_f64();
    let mut sum = 0.0;
    for oz in 0..2 {
        let kz = if oz == 0 { k0 } else { k1 };
        let wz = if oz == 0 { 1.0 - tz } else { tz };
        for oy in 0..2 {
            let jy = if oy == 0 { j0 } else { j1 };
            let wy = if oy == 0 { 1.0 - ty } else { ty };
            for ox in 0..2 {
                let ix = if ox == 0 { i0 } else { i1 };
                let wx = if ox == 0 { 1.0 - tx } else { tx };
                sum += wx * wy * wz * at(ix, jy, kz);
            }
        }
    }
    sum
}

fn sample_cell_trilinear_generic(
    dims: FluidDims,
    solid: &[u8],
    gx: f64,
    gy: f64,
    gz: f64,
    read: impl Fn(usize) -> f64,
    omit_mask: bool,
) -> f64 {
    let cx = gx.clamp(0.0, (dims.nx - 1) as f64);
    let cy = gy.clamp(0.0, (dims.ny - 1) as f64);
    let cz = gz.clamp(0.0, (dims.nz - 1) as f64);
    let i0 = (cx.floor() as usize).min(dims.nx - 1);
    let j0 = (cy.floor() as usize).min(dims.ny - 1);
    let k0 = (cz.floor() as usize).min(dims.nz - 1);
    let i1 = (i0 + 1).min(dims.nx - 1);
    let j1 = (j0 + 1).min(dims.ny - 1);
    let k1 = (k0 + 1).min(dims.nz - 1);
    let tx = cx - i0 as f64;
    let ty = cy - j0 as f64;
    let tz = cz - k0 as f64;

    let mut sum = 0.0;
    let mut kept = 0.0;
    for oz in 0..2 {
        let kz = if oz == 0 { k0 } else { k1 };
        let wz = if oz == 0 { 1.0 - tz } else { tz };
        for oy in 0..2 {
            let jy = if oy == 0 { j0 } else { j1 };
            let wy = if oy == 0 { 1.0 - ty } else { ty };
            for ox in 0..2 {
                let ix = if ox == 0 { i0 } else { i1 };
                let wx = if ox == 0 { 1.0 - tx } else { tx };
                let w = wx * wy * wz;
                let idx = dims.cell_idx(ix, jy, kz);
                if omit_mask || solid[idx] == 0 {
                    sum += w * read(idx);
                    kept += w;
                }
            }
        }
    }
    if kept > 1.0e-12 { sum / kept } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::{FluidGridF64, FluidParams, SolidMask};

    #[test]
    fn fv1_slice_sampling_matches_exact_trilinear_and_masks_solids() {
        let dims = FluidDims::new(10, 8, 8, 0.25, Vec3::new(1.0, -0.5, 0.0)).unwrap();
        let mut solid = vec![0u8; dims.cell_count()];
        // Stamp a solid pillar in the centre and put sentinel values inside solid cells before masking.
        for k in 2..6 {
            for j in 2..6 {
                for i in 4..6 {
                    solid[dims.cell_idx(i, j, k)] = 1;
                }
            }
        }
        let mask = SolidMask::from_solid_cells(dims, &solid).unwrap();
        let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();

        // Populate exact linear / quadratic analytic fields on fluid cells, and toxic sentinels on solid cells.
        let (x0, y0, z0) = (dims.origin.x, dims.origin.y, dims.origin.z);
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let c = dims.cell_idx(i, j, k);
                    let pos = dims.cell_centre(i, j, k);
                    if grid.mask.solid[c] != 0 {
                        grid.theta[c] = 9999.0;
                        grid.p[c] = -9999.0;
                    } else {
                        grid.theta[c] = 2.0 * (pos.x - x0) - 0.5 * (pos.y - y0) + 1.25 * (pos.z - z0);
                        grid.p[c] = 0.75 * (pos.x - x0) - 0.35 * (pos.z - z0);
                    }
                }
            }
        }
        // Populate solid-body rotation velocity u = (-omega*(y - yc), omega*(x - xc), 0) on open faces.
        let omega = 2.5;
        let xc = x0 + 0.5 * dims.nx as f64 * dims.h;
        let yc = y0 + 0.5 * dims.ny as f64 * dims.h;
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..=dims.nx {
                    let idx = dims.u_idx(i, j, k);
                    if grid.mask.ax[idx] > 0.0 {
                        let y = y0 + (j as f64 + 0.5) * dims.h;
                        grid.u[idx] = -omega * (y - yc);
                    }
                }
            }
            for j in 0..=dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.v_idx(i, j, k);
                    if grid.mask.ay[idx] > 0.0 {
                        let x = x0 + (i as f64 + 0.5) * dims.h;
                        grid.v[idx] = omega * (x - xc);
                    }
                }
            }
        }

        // Verify all 5 fields on X, Y, Z slices match exact trilinear/analytic values (< 1e-6) and mask solids.
        for field in FluidVisField::ALL {
            for axis in [SliceAxis::X, SliceAxis::Y, SliceAxis::Z] {
                let spec =
                    FluidSliceSpec { axis, fraction: 0.5, field, range_override: None, resolution: None };
                let slice = grid.sample_slice(&spec, FluidVisControl::None);
                assert!(slice.solid.iter().any(|&s| s), "slice must intersect solid");
                for (px, (&val, &is_solid)) in slice.values.iter().zip(slice.solid.iter()).enumerate() {
                    if is_solid {
                        assert_eq!(slice.srgb_rgba[px], [0, 0, 0, 0]);
                        assert_eq!(slice.linear_rgba[px], [0.0; 4]);
                    } else {
                        assert!(val.is_finite());
                        assert_eq!(slice.srgb_rgba[px][3], 255);
                    }
                }
            }
        }

        // Check exact linear theta accuracy on interior fluid samples (away from solid boundary).
        let spec = FluidSliceSpec {
            axis: SliceAxis::Z,
            fraction: 0.125, // z = origin.z + 0.25 (below solid pillar k >= 2)
            field: FluidVisField::Theta,
            range_override: None,
            resolution: Some([dims.nx, dims.ny]),
        };
        let slice = grid.sample_slice(&spec, FluidVisControl::None);
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let px = j * dims.nx + i;
                assert!(!slice.solid[px]);
                let cx = (i as f64 + 0.5) * dims.h;
                let cy = (j as f64 + 0.5) * dims.h;
                let cz = 0.125 * (dims.nz as f64 * dims.h);
                let exact = (2.0 * cx - 0.5 * cy + 1.25 * cz) as f32;
                assert!((slice.values[px] - exact).abs() < 1e-6, "val={} vs exact={exact}", slice.values[px]);
            }
        }

        // Check solid-body vorticity magnitude == 2 * omega away from solid walls.
        let vort_vol = grid.extract_volume_data(FluidVisField::Vorticity, FluidVisControl::None);
        let corner_vort = vort_vol.values[dims.cell_idx(1, 1, 1)];
        assert!((corner_vort - (2.0 * omega) as f32).abs() < 1e-5, "vorticity={corner_vort}");

        // Check delta_rho = -rho0 * beta * theta.
        let rho_vol = grid.extract_volume_data(FluidVisField::DensityAnomaly, FluidVisControl::None);
        let theta_vol = grid.extract_volume_data(FluidVisField::Theta, FluidVisControl::None);
        let idx = dims.cell_idx(1, 1, 1);
        let want_rho = (-grid.params.rho0 * grid.params.beta * f64::from(theta_vol.values[idx])) as f32;
        assert!((rho_vol.values[idx] - want_rho).abs() < 1e-6);

        // Paired failing control (OmitSolidMaskControl): solid pillar cells leak toxic 9999.0 into slice!
        let y_slice_spec = FluidSliceSpec {
            axis: SliceAxis::Y,
            fraction: 0.5,
            field: FluidVisField::Theta,
            range_override: None,
            resolution: None,
        };
        let masked_y = grid.sample_slice(&y_slice_spec, FluidVisControl::None);
        let unmasked_y = grid.sample_slice(&y_slice_spec, FluidVisControl::OmitSolidMaskControl);
        assert!(masked_y.solid.iter().any(|&s| s));
        assert!(unmasked_y.solid.iter().all(|&s| !s), "control omits solid mask");
        let max_leaked = unmasked_y.values.iter().copied().fold(0.0_f32, f32::max);
        assert!(max_leaked > 1000.0, "control must leak solid sentinel 9999.0, got {max_leaked}");

        // Partial cut-cell (`vol_frac = 0.25`, `solid == 0`) stays treated as fluid, and NaN coords
        // return `(0.0, false)` without panicking or casting NaN to cell 0.
        let mut partial_vol = grid.extract_volume_data(FluidVisField::Theta, FluidVisControl::None);
        let fluid_cell = dims.cell_idx(1, 1, 1);
        partial_vol.fluid_mask_u8[fluid_cell] = 64; // ~0.25 vol_frac < 0.5
        let (partial_val, partial_solid) = sample_volume_f32(&partial_vol, 1.5, 1.5, 1.5, false);
        assert!(!partial_solid && partial_val.is_finite());
        assert_eq!(sample_volume_f32(&partial_vol, f32::NAN, 1.5, 1.5, false), (0.0, false));
        assert_eq!(sample_volume_f32(&partial_vol, 1.5, f32::INFINITY, 1.5, false), (0.0, false));
    }

    #[test]
    fn fv2_colormaps_clamp_nan_and_match_properties() {
        for map in [FluidColourMap::Inferno, FluidColourMap::Viridis, FluidColourMap::RdBu] {
            for &t in &[f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -5.0, 0.0, 0.25, 0.5, 0.75, 1.0, 4.0] {
                let lin = colormap_linear(map, t);
                let srgb = colormap_srgb(map, t);
                assert!(lin.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
                assert_ne!(srgb, [1, 2, 3]); // sanity: sRGB stops never collide with sentinel
            }
            assert_eq!(colormap_linear(map, -1.0), colormap_linear(map, 0.0));
            assert_eq!(colormap_linear(map, 2.0), colormap_linear(map, 1.0));
            assert_eq!(colormap_linear(map, f32::NAN), colormap_linear(map, 0.0));
        }
        // Inferno luminance monotonically rises from t=0 to t=1.
        let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!(
            lum(colormap_linear(FluidColourMap::Inferno, 1.0))
                > lum(colormap_linear(FluidColourMap::Inferno, 0.0))
        );
        // RdBu midpoint (0.5) is neutral near-white, ends are blue vs red.
        let lo = colormap_linear(FluidColourMap::RdBu, 0.0);
        let mid = colormap_linear(FluidColourMap::RdBu, 0.5);
        let hi = colormap_linear(FluidColourMap::RdBu, 1.0);
        assert!(lo[2] > lo[0] && hi[0] > hi[2]);
        assert!((mid[0] - mid[1]).abs() < 1e-4 && (mid[1] - mid[2]).abs() < 1e-4);
    }

    #[test]
    fn fv3_rk4_streamline_vortex_orbit_closure_and_euler_control() {
        // 3D solid-body vortex u = (-omega*(y - y0), omega*(x - x0), 0) on [-2, 2]^2 x [0, 1].
        let n = 32usize;
        let h = 4.0 / n as f64;
        let dims = FluidDims::new(n, n, 4, h, Vec3::new(-2.0, -2.0, 0.0)).unwrap();
        let mask = SolidMask::sealed_box(dims);
        let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();

        let omega = 2.0;
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..=dims.nx {
                    let y = dims.origin.y + (j as f64 + 0.5) * h;
                    grid.u[dims.u_idx(i, j, k)] = -omega * y;
                }
            }
            for j in 0..=dims.ny {
                for i in 0..dims.nx {
                    let x = dims.origin.x + (i as f64 + 0.5) * h;
                    grid.v[dims.v_idx(i, j, k)] = omega * x;
                }
            }
        }

        // Seed at r0 = 0.8 m on z = 0.5 m. Full 2*pi orbit takes T = pi seconds (~3.1416 s).
        let r0 = 0.8;
        let seed = Vec3::new(r0, 0.0, 0.5);
        // Step size ~0.1 * h => dt ~ 0.008 s; 400 steps covers > 1 full revolution.
        let rk4_spec = StreamlineSpec {
            seeds: StreamlineSeed::Rake { start: seed, end: seed, count: 1 },
            max_steps: 450,
            dt: 0.01,
            max_step_cells: 0.1,
            min_speed: 1e-9,
            colour_by: StreamlineColourBy::Speed,
        };
        let rk4 = grid.generate_streamlines(&rk4_spec, FluidVisControl::None);
        assert_eq!(rk4.traces.len(), 1);
        let trace = &rk4.traces[0];
        assert!(trace.vertices.len() > 200);
        let max_drift_rk4 = trace
            .vertices
            .iter()
            .map(|v| ((v.pos.x * v.pos.x + v.pos.y * v.pos.y).sqrt() - r0).abs() / r0)
            .fold(0.0_f64, f64::max);
        assert!(max_drift_rk4 < 1.0e-4, "RK4 orbit drift {max_drift_rk4:.3e} >= 1e-4");

        // Paired failing control (EulerCoarseStepControl): coarse dt = 0.08 spirals outward > 1%.
        let euler_spec = StreamlineSpec { dt: 0.08, max_steps: 60, ..rk4_spec };
        let euler = grid.generate_streamlines(&euler_spec, FluidVisControl::EulerCoarseStepControl);
        assert_eq!(euler.traces.len(), 1);
        let max_drift_euler = euler.traces[0]
            .vertices
            .iter()
            .map(|v| ((v.pos.x * v.pos.x + v.pos.y * v.pos.y).sqrt() - r0).abs() / r0)
            .fold(0.0_f64, f64::max);
        assert!(max_drift_euler > 0.01, "Euler control must drift > 1%, got {max_drift_euler:.3e}");

        // Solid-cell termination test: place solid obstacle along +y and integrate toward it.
        let mut solid = vec![0u8; dims.cell_count()];
        for k in 0..dims.nz {
            for j in 16..dims.ny {
                for i in 20..25 {
                    solid[dims.cell_idx(i, j, k)] = 1;
                }
            }
        }
        grid.set_mask(SolidMask::from_solid_cells(dims, &solid).unwrap()).unwrap();
        // Re-populate vortex on fluid faces.
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..=dims.nx {
                    let idx = dims.u_idx(i, j, k);
                    if grid.mask.ax[idx] > 0.0 {
                        grid.u[idx] = -omega * (dims.origin.y + (j as f64 + 0.5) * h);
                    }
                }
            }
            for j in 0..=dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.v_idx(i, j, k);
                    if grid.mask.ay[idx] > 0.0 {
                        grid.v[idx] = omega * (dims.origin.x + (i as f64 + 0.5) * h);
                    }
                }
            }
        }
        let hit_spec = StreamlineSpec {
            seeds: StreamlineSeed::Rake {
                start: Vec3::new(0.8, -0.1, 0.5),
                end: Vec3::new(0.8, -0.1, 0.5),
                count: 1,
            },
            max_steps: 400,
            dt: 0.01,
            max_step_cells: 0.1,
            min_speed: 1e-9,
            colour_by: StreamlineColourBy::Theta,
        };
        let hit = grid.generate_streamlines(&hit_spec, FluidVisControl::None);
        assert_eq!(hit.traces.len(), 1);
        assert_eq!(hit.traces[0].stop, StreamlineStop::HitSolid);
        assert!(!hit.traces[0].vertices.iter().any(|v| grid.is_solid_at(v.pos)));

        // Verify heated cavity `recommended_dt` steps cleanly without hitting diffusion limits.
        let mut cavity = crate::fluid::cavity::build_heated_cavity_grid(
            &crate::fluid::cavity::HeatedCavityConfig::square(1.0e4, 16),
        )
        .unwrap();
        for _ in 0..5 {
            let dt = cavity.recommended_dt(0.4, 0.01);
            cavity.step(dt).expect("heated cavity step with recommended_dt must succeed");
        }
    }

    #[test]
    fn rc5_response_and_contribution_slices_respect_solids_and_rd_bu_range() {
        use crate::fluid::response::{FluidResponseControl, FluidResponseMap, FluidResponseSpec};
        use crate::forward::{Channel, Instrument};

        let dims = FluidDims::new(6, 6, 6, 0.25, Vec3::new(-0.75, -0.75, 0.0)).unwrap();
        let mut solid = vec![0u8; dims.cell_count()];
        solid[dims.cell_idx(2, 2, 2)] = 1;
        let mask = SolidMask::from_solid_cells(dims, &solid).unwrap();
        let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();
        grid.add_thermal_blob(Vec3::new(0.1, 0.0, 0.8), 0.5, 4.0);

        let spec =
            FluidResponseSpec::new(0, Vec3::new(0.9, 0.0, 0.0), Instrument::aion10(), Channel::Gradiometer)
                .unwrap();
        let resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();

        for field in [FluidVisField::TowerResponse, FluidVisField::PhaseContribution] {
            let slice_spec = FluidSliceSpec {
                axis: SliceAxis::Y,
                fraction: 0.45,
                field,
                range_override: None,
                resolution: Some([dims.nx, dims.nz]),
            };
            let masked =
                grid.sample_slice_with_response(&slice_spec, Some(&resp), None, FluidVisControl::None);
            assert_eq!(masked.colormap, FluidColourMap::RdBu);
            assert!(masked.solid.iter().any(|&s| s));
            assert!((masked.range[0] + masked.range[1]).abs() < 1e-12, "diverging range must be symmetric");
            let unmasked = grid.sample_slice_with_response(
                &slice_spec,
                Some(&resp),
                None,
                FluidVisControl::OmitSolidMaskControl,
            );
            assert!(unmasked.solid.iter().all(|&s| !s));
        }
    }
}
