//! Data specification for fluid visualisation overlays (`TASK-S8-06`, `docs/research/fluids.md`).
//!
//! Describes per-pane viewer toggles and parameters for:
//! - Axis-aligned 2D slices (`X`, `Y`, `Z` at fractional position `0..=1`),
//! - 3D Beer–Lambert volumetric ray marching (off in `LookSpec::data()`),
//! - 3D RK4 velocity streamlines seeded on a configurable plane grid.

use cav_core::fluid::vis::{
    FluidSurfaceMode, FluidVisControl, FluidVisField, SliceAxis, StreamlineColourBy, StreamlineSeed,
    StreamlineSpec,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::shape::Axis;

/// Visual rendering mode for fluid slices, volumes, and free surfaces.
/// Purely visual — never feeds back into fluid simulation or gravity reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FluidRenderMode {
    /// Smooth trilinear slices/volumes and smooth isosurface mesh (Surface Nets).
    #[default]
    Smooth,
    /// Discrete nearest-cell voxel slices/volumes and axis-aligned exposed voxel faces.
    Voxel,
}

impl FluidRenderMode {
    /// Lowercase mode name used in console commands and schemas.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Smooth => "smooth",
            Self::Voxel => "voxel",
        }
    }

    /// Parses `"smooth"` or `"voxel"` (case-insensitive).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "smooth" => Some(Self::Smooth),
            "voxel" | "voxels" => Some(Self::Voxel),
            _ => None,
        }
    }

    /// Converts to [`cav_core::fluid::vis::FluidSurfaceMode`].
    #[must_use]
    pub const fn to_surface_mode(self) -> FluidSurfaceMode {
        match self {
            Self::Smooth => FluidSurfaceMode::Smooth,
            Self::Voxel => FluidSurfaceMode::Voxel,
        }
    }
}

/// Physical fluid field selectable for slices and volumetric rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum FluidFieldSpec {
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
    /// Tower gravitational sensitivity `W_t(x)`, `rad/kg` (`RdBu`).
    TowerResponse,
    /// Signed cell phase contribution `c_i = delta_rho_i * V_i * W_t(x_i)`, `rad` (`RdBu`).
    PhaseContribution,
    /// Liquid volume fill fraction `alpha in [0, 1]`, `1` (`Viridis`).
    FillFraction,
    /// Signed distance level set `phi`, `m` (`RdBu`).
    LevelSet,
}

impl FluidFieldSpec {
    /// Lowercase field name used in console commands and schemas.
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.to_core().name()
    }

    /// Parses a field name (`theta`, `speed`, `pressure`, `vorticity`, `density`, `response`, `contribution`, `fill`, `levelset`).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        FluidVisField::parse(word).map(Self::from_core)
    }

    /// Converts to [`cav_core::fluid::vis::FluidVisField`].
    #[must_use]
    pub const fn to_core(self) -> FluidVisField {
        match self {
            Self::Theta => FluidVisField::Theta,
            Self::Speed => FluidVisField::Speed,
            Self::Pressure => FluidVisField::Pressure,
            Self::Vorticity => FluidVisField::Vorticity,
            Self::DensityAnomaly => FluidVisField::DensityAnomaly,
            Self::TowerResponse => FluidVisField::TowerResponse,
            Self::PhaseContribution => FluidVisField::PhaseContribution,
            Self::FillFraction => FluidVisField::FillFraction,
            Self::LevelSet => FluidVisField::LevelSet,
        }
    }

    /// Converts from [`cav_core::fluid::vis::FluidVisField`].
    #[must_use]
    pub const fn from_core(f: FluidVisField) -> Self {
        match f {
            FluidVisField::Theta => Self::Theta,
            FluidVisField::Speed => Self::Speed,
            FluidVisField::Pressure => Self::Pressure,
            FluidVisField::Vorticity => Self::Vorticity,
            FluidVisField::DensityAnomaly => Self::DensityAnomaly,
            FluidVisField::TowerResponse => Self::TowerResponse,
            FluidVisField::PhaseContribution => Self::PhaseContribution,
            FluidVisField::FillFraction => Self::FillFraction,
            FluidVisField::LevelSet => Self::LevelSet,
        }
    }
}

/// Converts [`Axis`] to [`SliceAxis`].
#[must_use]
pub const fn axis_to_core(axis: Axis) -> SliceAxis {
    match axis {
        Axis::X => SliceAxis::X,
        Axis::Y => SliceAxis::Y,
        Axis::Z => SliceAxis::Z,
    }
}

/// Converts [`SliceAxis`] to [`Axis`].
#[must_use]
pub const fn axis_from_core(axis: SliceAxis) -> Axis {
    match axis {
        SliceAxis::X => Axis::X,
        SliceAxis::Y => Axis::Y,
        SliceAxis::Z => Axis::Z,
    }
}

/// Scalar field used to colour-code 3D velocity streamlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum FluidStreamlineColourBy {
    /// Local speed `|u|` (`Viridis`).
    #[default]
    Speed,
    /// Local temperature anomaly `theta` (`Inferno`).
    Theta,
}

impl FluidStreamlineColourBy {
    /// Lowercase name used in console commands.
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.to_core().name()
    }

    /// Parses `"speed"` or `"theta"`.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        StreamlineColourBy::parse(word).map(|c| match c {
            StreamlineColourBy::Speed => Self::Speed,
            StreamlineColourBy::Theta => Self::Theta,
        })
    }

    /// Converts to [`cav_core::fluid::vis::StreamlineColourBy`].
    #[must_use]
    pub const fn to_core(self) -> StreamlineColourBy {
        match self {
            Self::Speed => StreamlineColourBy::Speed,
            Self::Theta => StreamlineColourBy::Theta,
        }
    }
}

/// Axis-aligned 2D fluid slice settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FluidSliceOverlaySpec {
    /// Whether the 2D slice plane is drawn.
    pub enabled: bool,
    /// Normal axis of the slice plane (`X`, `Y`, `Z`).
    pub axis: Axis,
    /// Fractional plane position along `axis` in `[0.0, 1.0]`.
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub fraction: f32,
    /// Fluid field sampled onto the slice.
    pub field: FluidFieldSpec,
}

impl Default for FluidSliceOverlaySpec {
    fn default() -> Self {
        Self { enabled: false, axis: Axis::Y, fraction: 0.5, field: FluidFieldSpec::Theta }
    }
}

impl FluidSliceOverlaySpec {
    /// Converts to [`cav_core::fluid::vis::FluidSliceSpec`].
    #[must_use]
    pub fn to_core(&self) -> cav_core::fluid::vis::FluidSliceSpec {
        cav_core::fluid::vis::FluidSliceSpec {
            axis: axis_to_core(self.axis),
            fraction: if self.fraction.is_finite() { self.fraction.clamp(0.0, 1.0) } else { 0.5 },
            field: self.field.to_core(),
            range_override: None,
            resolution: None,
        }
    }
}

/// 3D volumetric ray-march overlay settings (strictly inactive under `LookSpec::data()`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FluidVolumeOverlaySpec {
    /// Whether 3D volumetric rendering is enabled (also requires non-data look in the renderer).
    pub enabled: bool,
    /// Fluid field rendered into the 3D volume.
    pub field: FluidFieldSpec,
    /// Extinction coefficient `sigma` (`1/m`, Beer–Lambert `1 - exp(-sigma * L)`).
    #[schemars(range(min = 0.0, max = 100.0), extend("x-unit" = "1/m"))]
    pub sigma: f32,
    /// Ray-march sample count per pixel (`1..=256`).
    #[schemars(range(min = 1, max = 256), extend("x-unit" = "1"))]
    pub steps: u32,
    /// When `true`, uses uniform extinction `sigma` across fluid cells (analytic Beer–Lambert slab mode).
    pub uniform_slab: bool,
}

impl Default for FluidVolumeOverlaySpec {
    fn default() -> Self {
        Self { enabled: false, field: FluidFieldSpec::Theta, sigma: 1.5, steps: 64, uniform_slab: false }
    }
}

/// 3D RK4 velocity streamline overlay settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FluidStreamlinesOverlaySpec {
    /// Whether 3D RK4 streamlines are drawn.
    pub enabled: bool,
    /// Normal axis of the seeding plane.
    pub axis: Axis,
    /// Fractional position along `axis` in `[0.0, 1.0]`.
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub fraction: f32,
    /// Seed count along the first tangent axis (`1..=32`).
    #[schemars(range(min = 1, max = 32), extend("x-unit" = "1"))]
    pub rake_u: u16,
    /// Seed count along the second tangent axis (`1..=32`).
    #[schemars(range(min = 1, max = 32), extend("x-unit" = "1"))]
    pub rake_v: u16,
    /// Maximum integration steps per streamline (`1..=2048`).
    #[schemars(range(min = 1, max = 2048), extend("x-unit" = "1"))]
    pub max_steps: u16,
    /// Nominal step time `dt`, seconds.
    #[schemars(range(min = 1.0e-5, max = 10.0), extend("x-unit" = "s"))]
    pub dt: f32,
    /// Colour-coding scalar (`Speed` or `Theta`).
    pub colour_by: FluidStreamlineColourBy,
}

impl Default for FluidStreamlinesOverlaySpec {
    fn default() -> Self {
        Self {
            enabled: false,
            axis: Axis::Y,
            fraction: 0.5,
            rake_u: 6,
            rake_v: 6,
            max_steps: 256,
            dt: 0.05,
            colour_by: FluidStreamlineColourBy::Speed,
        }
    }
}

impl FluidStreamlinesOverlaySpec {
    /// Converts to [`StreamlineSpec`] for [`cav_core::fluid::MacGrid::generate_streamlines`].
    #[must_use]
    pub fn to_core(&self) -> StreamlineSpec {
        StreamlineSpec {
            seeds: StreamlineSeed::PlaneGrid {
                axis: axis_to_core(self.axis),
                fraction: if self.fraction.is_finite() { self.fraction.clamp(0.0, 1.0) } else { 0.5 },
                nu: usize::from(self.rake_u.max(1)),
                nv: usize::from(self.rake_v.max(1)),
            },
            max_steps: usize::from(self.max_steps.max(1)),
            dt: if self.dt.is_finite() && self.dt > 0.0 { f64::from(self.dt) } else { 0.05 },
            max_step_cells: 0.25,
            min_speed: 1.0e-7,
            colour_by: self.colour_by.to_core(),
        }
    }
}

/// Complete per-pane fluid visualisation configuration carried in [`crate::voxel_view::Overlay`].
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FluidVisSpec {
    /// Zero-based tower index used when visualising `TowerResponse` or `PhaseContribution`.
    #[serde(default)]
    pub tower: usize,
    /// Visual rendering mode for fluid slices, volumes, and free surfaces (`Smooth` or `Voxel`).
    #[serde(default)]
    pub render_mode: FluidRenderMode,
    /// Axis-aligned 2D slice plane.
    pub slice: FluidSliceOverlaySpec,
    /// 3D Beer–Lambert volumetric rendering (off in `LookSpec::data()`).
    pub volume: FluidVolumeOverlaySpec,
    /// 3D RK4 velocity streamlines.
    pub streamlines: FluidStreamlinesOverlaySpec,
    /// Whether the 3D free-surface mesh (`Smooth` Surface Nets or `Voxel` faces) is drawn.
    #[serde(default)]
    pub free_surface: bool,
    /// Whether the adaptive `OctreeGrid` debug wireframe overlay is drawn.
    #[serde(default)]
    pub octree_grid: bool,
}

impl FluidVisSpec {
    /// Returns `true` when any fluid visualisation overlay (slice, volume, streamlines,
    /// free surface, or octree wireframe) is enabled.
    #[must_use]
    pub const fn any_enabled(&self) -> bool {
        self.slice.enabled
            || self.volume.enabled
            || self.streamlines.enabled
            || self.free_surface
            || self.octree_grid
    }

    /// Returns `true` when `self` equals [`Self::default`] (used by `skip_serializing_if`).
    #[must_use]
    pub fn is_off_default(&self) -> bool {
        *self == Self::default()
    }

    /// Effective enablement respecting test-only [`FluidVisControl::IgnoreFluidToggleControl`].
    #[must_use]
    pub const fn effective_enabled(&self, control: FluidVisControl) -> (bool, bool, bool) {
        if matches!(control, FluidVisControl::IgnoreFluidToggleControl) {
            (true, true, true)
        } else {
            (self.slice.enabled, self.volume.enabled, self.streamlines.enabled)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fluid_vis_spec_round_trips_and_defaults_off() {
        let def = FluidVisSpec::default();
        assert!(!def.any_enabled());
        assert!(def.is_off_default());

        let mut custom = def;
        custom.slice = FluidSliceOverlaySpec {
            enabled: true,
            axis: Axis::X,
            fraction: 0.25,
            field: FluidFieldSpec::Vorticity,
        };
        custom.volume = FluidVolumeOverlaySpec {
            enabled: true,
            field: FluidFieldSpec::DensityAnomaly,
            sigma: 2.5,
            steps: 48,
            uniform_slab: true,
        };
        custom.streamlines = FluidStreamlinesOverlaySpec {
            enabled: true,
            axis: Axis::Z,
            fraction: 0.75,
            rake_u: 8,
            rake_v: 4,
            max_steps: 128,
            dt: 0.02,
            colour_by: FluidStreamlineColourBy::Theta,
        };
        assert!(custom.any_enabled());
        let json = serde_json::to_string(&custom).unwrap();
        let parsed: FluidVisSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, custom);

        let ron_text = ron::to_string(&custom).unwrap();
        let parsed_ron: FluidVisSpec = ron::from_str(&ron_text).unwrap();
        assert_eq!(parsed_ron, custom);

        // Paired control: IgnoreFluidToggleControl reports all three active even on default.
        assert_eq!(def.effective_enabled(FluidVisControl::None), (false, false, false));
        assert_eq!(def.effective_enabled(FluidVisControl::IgnoreFluidToggleControl), (true, true, true));

        // Response and contribution fields parse and round-trip cleanly.
        assert_eq!(FluidFieldSpec::parse("response"), Some(FluidFieldSpec::TowerResponse));
        assert_eq!(FluidFieldSpec::parse("contribution"), Some(FluidFieldSpec::PhaseContribution));
        let mut resp_spec = def;
        resp_spec.tower = 2;
        resp_spec.slice.enabled = true;
        resp_spec.slice.field = FluidFieldSpec::PhaseContribution;
        let json_r = serde_json::to_string(&resp_spec).unwrap();
        let parsed_r: FluidVisSpec = serde_json::from_str(&json_r).unwrap();
        assert_eq!(parsed_r, resp_spec);

        // Render mode, free surface, octree grid, and new fields round-trip cleanly.
        assert_eq!(FluidRenderMode::parse("smooth"), Some(FluidRenderMode::Smooth));
        assert_eq!(FluidRenderMode::parse("voxel"), Some(FluidRenderMode::Voxel));
        assert_eq!(FluidFieldSpec::parse("fill"), Some(FluidFieldSpec::FillFraction));
        assert_eq!(FluidFieldSpec::parse("levelset"), Some(FluidFieldSpec::LevelSet));

        let mut mode_only = def;
        mode_only.render_mode = FluidRenderMode::Voxel;
        assert!(!mode_only.any_enabled(), "render_mode alone must not enable fluid rendering");
        assert!(!mode_only.is_off_default(), "non-default render_mode must serialise");

        let mut oct_spec = def;
        oct_spec.octree_grid = true;
        assert!(oct_spec.any_enabled());
        assert!(!oct_spec.is_off_default());

        let mut surf_spec = mode_only;
        surf_spec.free_surface = true;
        surf_spec.octree_grid = true;
        surf_spec.slice.field = FluidFieldSpec::FillFraction;
        surf_spec.volume.field = FluidFieldSpec::LevelSet;
        assert!(surf_spec.any_enabled());
        let json_s = serde_json::to_string(&surf_spec).unwrap();
        assert_eq!(serde_json::from_str::<FluidVisSpec>(&json_s).unwrap(), surf_spec);
        let ron_s = ron::to_string(&surf_spec).unwrap();
        assert_eq!(ron::from_str::<FluidVisSpec>(&ron_s).unwrap(), surf_spec);
    }
}
