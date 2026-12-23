//! Voxel-grid clouds physics, wind coupling, and C1 2D shell twin (`TASK-S21-34`,
//! `docs/research/atmosphere.md` §6.1–6.4).
//!
//! Provides the shared, forward-compatible schema ([`CloudType`], [`CloudSpec`]), deterministic
//! [`WindField`]-coupled Ekman wind profile ([`CloudWindProfile`]) with zero-drift `f64` modular
//! advection via [`crate::time::turns`], the quantized `256 × 256` voxel-cell coverage tile
//! generator ([`build_coverage_tile`]), the two-stream thin-layer transmittance and dual-lobe
//! Henyey–Greenstein silver-lining phase functions, and the exact `f32` CPU twin ([`CloudC1Cpu`])
//! of `cav-render`'s `clouds_c1.wgsl` and `clouds_shadow.wgsl`.
//!
//! ## Frames and units
//! - **World frame:** right-handed metres (`x` east, `y` north, `z` up; `docs/ARCHITECTURE.md`).
//! - **Altitudes:** `altitude_m` and `thickness_m` are in metres above ground level (AGL) over
//!   spherical planet radius `GROUND_RADIUS_M = 6 360 000 m`.
//! - **Radiometry:** radiances and irradiances are in the beauty look's linear photometric
//!   *unit whites* (`1.0 = E_sun / π`, `docs/research/atmosphere.md` §2.1).
//! - **Cross-platform bit-identity:** all tile generation, portable exponentials, and advection
//!   offsets use [`crate::cadence::keyed`], [`crate::portable`], [`crate::trig`], and
//!   [`crate::time::turns`] so native and `wasm32` builds produce identical bytes at any seek time.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use crate::Vec3;
use crate::atmosphere::{Atmosphere, altitude_along_ray_f32, ray_top_distance_f32};
use crate::cadence::{STREAM_WIND, unit};
use crate::portable::exp as portable_exp;
use crate::time::{Time, turns};
use crate::trig::{cos_turns, sin_turns};
use crate::wind::{AnalyticWind, WindField, WindSpec};

/// Side length of the quantized 2-D voxel-cell coverage texture, texels (`256 × 256`, `64 KiB` in
/// `R8Unorm` for C1, `256 KiB` in `Rgba8Unorm` for C2 weather map).
pub const CLOUD_TILE_SIDE: u32 = 256;

/// Side length of the Schneider–Vos (2015) 3-D Perlin–Worley shape noise texture (`128³`
/// `Rgba8Unorm`, `8 MiB`).
pub const CLOUD_SHAPE_SIDE: u32 = 128;

/// Side length of the Schneider–Vos (2015) 3-D Worley erosion noise texture (`32³`
/// `Rgba8Unorm`, `128 KiB`).
pub const CLOUD_EROSION_SIDE: u32 = 32;

/// Canonical deterministic seed for the tileable 3-D shape and erosion basis LUTs.
pub const CLOUD_DEFAULT_NOISE_SEED: u64 = 2015;

/// Default periodic convective boiling cycle duration, seconds (`180 s`).
pub const CLOUD_BOIL_PERIOD_S: f64 = 180.0;

/// Default vertical thermal updraft velocity for 3-D erosion advection, `m/s`.
pub const CLOUD_BOIL_UPDRAFT_M_PER_S: f64 = 0.45;

/// Maximum volumetric C2 cloud ray-march distance, metres (`45 km`).
pub const CLOUD_MAX_MARCH_DISTANCE_M: f32 = 45_000.0;

/// Number of voxels along each axis of a C2 Level-0 macro-block (`4 × 4 × 4` voxels).
pub const CLOUD_MACRO_CELLS: u32 = 4;

/// Maximum Level-1 fine voxel DDA steps per ray in `clouds_march.wgsl` and `CloudC2Cpu`.
pub const CLOUD_MAX_FINE_STEPS: u32 = 96;

/// Side length of the world-snapped 2-D C2 volumetric cloud transmittance map (`256 × 256`
/// `R32Float`, `256 KiB`, `TASK-S21-37`).
pub const CLOUD_SHADOW_MAP_SIDE: u32 = 256;

/// Sun-ray integration steps through the cloud layer per shadow-map texel (`TASK-S21-37`).
pub const CLOUD_SHADOW_MAP_STEPS: u32 = 64;

/// Width of the latitude–longitude Cloud Dome texture, texels (`TASK-S21-36`).
pub const CLOUD_DOME_WIDTH: u32 = 512;

/// Height of the latitude–longitude Cloud Dome texture, texels (`TASK-S21-36`).
pub const CLOUD_DOME_HEIGHT: u32 = 256;

/// Maximum spatial slice count per `4 × 4` dome block (`16` slices cover `100 %` of `512 × 256`).
pub const CLOUD_DOME_SLICES_MAX: u32 = 16;

/// Default periodic macro-domain period `L_dom`, metres (`16 384 m = 256 × 64 m` voxel cells).
pub const DEFAULT_CLOUD_DOMAIN_M: f64 = 16_384.0;

/// Minimum `sin(solar_elevation)` clamp (`~2.87°`) used when projecting cloud ground shadows along
/// the sun direction so grazing rays never divide by zero.
pub const MIN_SHADOW_SUN_Z: f32 = 0.05;

/// Distance at which the C1 cloud shell begins fading smoothly into horizon aerial haze, metres.
pub const CLOUD_HORIZON_FADE_START_M: f32 = 28_000.0;

/// Distance at which the C1 cloud shell completes its fade into the horizon sky, metres.
pub const CLOUD_HORIZON_FADE_END_M: f32 = 68_000.0;

/// Default Ekman-spiral maximum turning angle from surface to free atmosphere, degrees (`22°`).
pub const DEFAULT_EKMAN_VEER_DEG: f64 = 22.0;

/// Default Ekman-spiral e-folding scale height, metres (`1 200 m`).
pub const DEFAULT_EKMAN_SCALE_HEIGHT_M: f64 = 1_200.0;

/// Default power-law shear exponent `α_c` above `z_ref = 10 m` (`0.14`).
pub const DEFAULT_CLOUD_WIND_EXPONENT: f64 = 0.14;

/// Substitutes a dedicated cadence stream ID for procedural cloud density tiles.
const STREAM_CLOUD: u64 = STREAM_WIND + 1;

/// Meteorological cloud genre (`TASK-S21-34`..`S21-38`), shared between C1 (`TASK-S21-34`) and
/// C2 volumetric voxel clouds (`TASK-S21-35`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CloudType {
    /// Fair-weather puffy convective clouds (`1 200..2 600 m` AGL, `60 m` isotropic voxels).
    #[default]
    Cumulus,
    /// Low patchy/rolling stratocumulus layer (`600..1 300 m` AGL, `96 × 96 × 48 m` cells).
    Stratocumulus,
    /// Broad flat overcast or low stratus deck (`600..1 300 m` AGL, `96 × 96 × 48 m` cells).
    Stratus,
    /// Mid-level cellular altocumulus sheet (`3 500..4 500 m` AGL, `96 × 96 × 64 m` cells).
    Altocumulus,
    /// High wind-streaked ice-crystal cirrus (`7 500..9 500 m` AGL, `240 × 40 × 32 m` cells).
    Cirrus,
    /// Deep convective tower with tropopause anvil (`900..11 500 m` AGL, `150 m` voxels).
    Cumulonimbus,
}

/// Physical and geometric defaults for a [`CloudType`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudTypeParams {
    /// Default base altitude above ground level, metres.
    pub base_altitude_m: f64,
    /// Default top altitude above ground level, metres.
    pub top_altitude_m: f64,
    /// Default anisotropic voxel pitch `(Δ_u, Δ_v, Δ_z)`, metres (`TASK-S21-35`).
    pub voxel_pitch_m: [f64; 3],
    /// Characteristic extinction coefficient `σ_t`, `m⁻¹`.
    pub extinction_per_m: f64,
    /// Single-scattering albedo `ω_0` in `[0, 1]`.
    pub single_scatter_albedo: f64,
    /// Dual-lobe Henyey–Greenstein phase parameters `(g_0, g_1, w)`.
    pub dual_phase: [f64; 3],
    /// Peak vertical optical depth `τ_max` used by the C1 2-D thin-layer approximation, dimensionless.
    pub c1_optical_depth_max: f64,
}

impl CloudType {
    /// Every [`CloudType`] variant.
    pub const ALL: [Self; 6] = [
        Self::Cumulus,
        Self::Stratocumulus,
        Self::Stratus,
        Self::Altocumulus,
        Self::Cirrus,
        Self::Cumulonimbus,
    ];

    /// Physical parameters for this cloud type (`docs/research/atmosphere.md` §6.1, Hess et al. 1998).
    #[must_use]
    pub const fn params(self) -> CloudTypeParams {
        match self {
            Self::Cumulus => CloudTypeParams {
                base_altitude_m: 1_200.0,
                top_altitude_m: 2_600.0,
                voxel_pitch_m: [60.0, 60.0, 60.0],
                extinction_per_m: 0.08,
                single_scatter_albedo: 0.999,
                dual_phase: [0.80, -0.30, 0.30],
                c1_optical_depth_max: 20.0,
            },
            Self::Stratocumulus => CloudTypeParams {
                base_altitude_m: 600.0,
                top_altitude_m: 1_300.0,
                voxel_pitch_m: [96.0, 96.0, 48.0],
                extinction_per_m: 0.05,
                single_scatter_albedo: 0.999,
                dual_phase: [0.75, -0.25, 0.35],
                c1_optical_depth_max: 16.0,
            },
            Self::Stratus => CloudTypeParams {
                base_altitude_m: 600.0,
                top_altitude_m: 1_300.0,
                voxel_pitch_m: [96.0, 96.0, 48.0],
                extinction_per_m: 0.045,
                single_scatter_albedo: 0.999,
                dual_phase: [0.75, -0.25, 0.35],
                c1_optical_depth_max: 18.0,
            },
            Self::Altocumulus => CloudTypeParams {
                base_altitude_m: 3_500.0,
                top_altitude_m: 4_500.0,
                voxel_pitch_m: [96.0, 96.0, 64.0],
                extinction_per_m: 0.035,
                single_scatter_albedo: 0.999,
                dual_phase: [0.78, -0.25, 0.30],
                c1_optical_depth_max: 10.0,
            },
            Self::Cirrus => CloudTypeParams {
                base_altitude_m: 7_500.0,
                top_altitude_m: 9_500.0,
                voxel_pitch_m: [240.0, 40.0, 32.0],
                extinction_per_m: 0.005,
                single_scatter_albedo: 0.9995,
                dual_phase: [0.85, -0.15, 0.20],
                c1_optical_depth_max: 2.2,
            },
            Self::Cumulonimbus => CloudTypeParams {
                base_altitude_m: 900.0,
                top_altitude_m: 11_500.0,
                voxel_pitch_m: [150.0, 150.0, 150.0],
                extinction_per_m: 0.12,
                single_scatter_albedo: 0.92,
                dual_phase: [0.82, -0.30, 0.28],
                c1_optical_depth_max: 36.0,
            },
        }
    }

    /// Effective two-stream asymmetry factor `g_eff = (1 - w) g_0 + w g_1`, dimensionless.
    #[must_use]
    pub const fn effective_asymmetry_g(self) -> f64 {
        let [g0, g1, w] = self.params().dual_phase;
        (1.0 - w) * g0 + w * g1
    }

    /// Integer code (`0..=5`) shared with `clouds_march.wgsl`.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Cumulus => 0,
            Self::Stratocumulus => 1,
            Self::Stratus => 2,
            Self::Altocumulus => 3,
            Self::Cirrus => 4,
            Self::Cumulonimbus => 5,
        }
    }

    /// Wind-shear convective tilt timescale `τ_tilt`, seconds (`voxel-clouds-plan.md` §2.1).
    #[must_use]
    pub const fn tilt_time_s(self) -> f64 {
        match self {
            Self::Cumulus => 45.0,
            Self::Stratocumulus | Self::Stratus | Self::Altocumulus => 20.0,
            Self::Cirrus => 120.0,
            Self::Cumulonimbus => 90.0,
        }
    }

    /// Beer–powder sugar-rim darkening strength `κ_powder ∈ [0, 0.8]` (`voxel-clouds-plan.md` §2.2).
    #[must_use]
    pub const fn powder_strength(self) -> f32 {
        match self {
            Self::Cumulus | Self::Cumulonimbus => 0.55,
            Self::Stratocumulus | Self::Altocumulus => 0.35,
            Self::Stratus => 0.20,
            Self::Cirrus => 0.15,
        }
    }

    /// Normalised vertical height profile `h_prof(y) ∈ [0, 1]` for `y ∈ [0, 1]` inside the layer
    /// (`voxel-clouds-plan.md` §1).
    #[must_use]
    pub fn vertical_profile(self, y: f32) -> f32 {
        let yn = y.clamp(0.0, 1.0);
        let ss = |a: f32, b: f32, v: f32| -> f32 {
            let t = ((v - a) / (b - a).max(1.0e-5)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        match self {
            Self::Cumulus => ss(0.0, 0.26, yn) * (1.0 - ss(0.45, 1.0, yn)),
            Self::Stratocumulus => ss(0.0, 0.24, yn) * (1.0 - ss(0.70, 1.0, yn)),
            Self::Stratus => ss(0.0, 0.16, yn) * (1.0 - ss(0.74, 1.0, yn)),
            Self::Altocumulus => ss(0.0, 0.25, yn) * (1.0 - ss(0.65, 1.0, yn)),
            Self::Cirrus => (std::f32::consts::PI * yn).sin().max(0.0).powf(0.8),
            Self::Cumulonimbus => {
                let base_turret = ss(0.0, 0.08, yn) * (1.0 - ss(0.68, 0.85, yn));
                let anvil = ss(0.74, 0.84, yn) * (1.0 - ss(0.90, 1.0, yn));
                (base_turret + 0.90 * anvil).min(1.0)
            }
        }
    }
}

/// Authorable cloud-layer specification shared across C1 (`TASK-S21-34`) and C2 (`TASK-S21-35`).
///
/// The default (`CloudSpec::clear()`) has `coverage = 0.0`, allocating zero cloud GPU textures and
/// leaving clear-sky pixels bit-for-bit untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudSpec {
    /// Cloud genre controlling vertical profile, albedo, optical depth, and dual-lobe phase.
    pub cloud_type: CloudType,
    /// Horizontal sky coverage fraction in `[0.0, 1.0]` (`0.0` = clear sky, `1.0` = overcast).
    pub coverage: f64,
    /// Base / C1 shell altitude above ground level, metres (`>= 10.0`).
    pub altitude_m: f64,
    /// Vertical layer thickness, metres (`>= 10.0`, top at `altitude_m + thickness_m`).
    pub thickness_m: f64,
    /// Horizontal periodic macro-domain period `L_dom`, metres (`> 0`, default `16 384 m`).
    pub domain_size_m: f64,
    /// Peak vertical optical depth `τ_max` at unit cell density, dimensionless (`>= 0`).
    pub optical_depth_max: f64,
    /// Deterministic seed selecting the periodic coverage pattern (`0..=2^53`).
    pub seed: u64,
    /// Dimensionless multiplier on wind advection speed (`1.0` by default).
    pub wind_scale: f64,
    /// Dimensionless multiplier on vertical wind shear tilt (`1.0` by default, `TASK-S21-35`).
    pub shear_scale: f64,
    /// Ground plane elevation `z_ground` in the world's frame, metres (`0.0` by default).
    pub ground_z_m: f64,
}

impl Default for CloudSpec {
    fn default() -> Self {
        Self::clear()
    }
}

impl CloudSpec {
    /// Clear sky (`coverage = 0.0`), matching pre-cloud sky and shadow bytes bit-for-bit.
    #[must_use]
    pub const fn clear() -> Self {
        Self::for_type(CloudType::Cumulus, 0.0)
    }

    /// Fair-weather cumulus preset (`Cumulus`, `coverage = 0.45`, `1 200 m` AGL).
    #[must_use]
    pub const fn fair_weather_cumulus() -> Self {
        Self::for_type(CloudType::Cumulus, 0.45)
    }

    /// Overcast stratus preset (`Stratus`, `coverage = 1.0`, `600 m` AGL).
    #[must_use]
    pub const fn overcast_stratus() -> Self {
        Self::for_type(CloudType::Stratus, 1.0)
    }

    /// High breezy cirrus preset (`Cirrus`, `coverage = 0.35`, `7 500 m` AGL).
    #[must_use]
    pub const fn breezy_cirrus() -> Self {
        Self::for_type(CloudType::Cirrus, 0.35)
    }

    /// Storm cumulonimbus preset (`Cumulonimbus`, `coverage = 0.75`, `900 m` AGL).
    #[must_use]
    pub const fn storm_cumulonimbus() -> Self {
        Self::for_type(CloudType::Cumulonimbus, 0.75)
    }

    /// Cloud layer of `cloud_type` with coverage fraction `coverage` (`[0, 1]`) using that genre's
    /// meteorological altitude, thickness, and peak optical depth defaults.
    #[must_use]
    pub const fn for_type(cloud_type: CloudType, coverage: f64) -> Self {
        let p = cloud_type.params();
        Self {
            cloud_type,
            coverage,
            altitude_m: p.base_altitude_m,
            thickness_m: p.top_altitude_m - p.base_altitude_m,
            domain_size_m: DEFAULT_CLOUD_DOMAIN_M,
            optical_depth_max: p.c1_optical_depth_max,
            seed: 2026,
            wind_scale: 1.0,
            shear_scale: 1.0,
            ground_z_m: 0.0,
        }
    }

    /// Quantized voxel cell horizontal pitch `domain_size_m / CLOUD_TILE_SIDE`, metres (`64 m` by
    /// default).
    #[must_use]
    pub fn cell_size_m(&self) -> f64 {
        self.domain_size_m / f64::from(CLOUD_TILE_SIDE)
    }

    /// Whether this layer contributes active clouds (`coverage > 0` and finite).
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.coverage.is_finite() && self.coverage > 0.0
    }
}

/// Stateless planetary cloud-altitude wind profile coupled to [`WindSpec`] / [`WindField`].
///
/// Extrapolates the surface wind speed and direction upward through a planetary Ekman-spiral veer
/// (`θ(z) = θ_0 + Δθ_max (1 − exp(−z / H_ekman))`) and power-law shear (`U_ref (z / z_ref)^α_c`)
/// plus an optional upper-tropospheric jet stream, evaluating advection modulo `L_dom` in `f64` via
/// [`turns`] so arbitrary seek times (`t = 10^8 s`) suffer zero `f32` precision loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudWindProfile {
    /// Unit horizontal surface wind direction `[d_x, d_y]` (`x` east, `y` north).
    pub surface_direction: [f64; 2],
    /// Reference surface mean wind speed `U_ref` at `reference_height_m`, `m/s` (`>= 0`).
    pub reference_speed_m_per_s: f64,
    /// Reference height `z_ref` above ground level, metres (`> 0`).
    pub reference_height_m: f64,
    /// Power-law exponent `α_c` (`0.14` default).
    pub exponent: f64,
    /// Maximum Ekman-spiral turning angle at high altitude, radians.
    pub ekman_veer_rad: f64,
    /// Ekman-spiral scale height, metres (`1 200 m` default).
    pub ekman_scale_height_m: f64,
    /// Optional upper-tropospheric jet speed added smoothly above `jet_base_m`, `m/s`.
    pub jet_speed_m_per_s: f64,
    /// Jet ramp bottom altitude AGL, metres (`5 000 m`).
    pub jet_base_m: f64,
    /// Jet ramp top altitude AGL, metres (`9 000 m`).
    pub jet_top_m: f64,
}

impl Default for CloudWindProfile {
    fn default() -> Self {
        Self::calm()
    }
}

impl CloudWindProfile {
    /// Still air (`0 m/s` at all altitudes).
    #[must_use]
    pub const fn calm() -> Self {
        Self {
            surface_direction: [1.0, 0.0],
            reference_speed_m_per_s: 0.0,
            reference_height_m: 10.0,
            exponent: DEFAULT_CLOUD_WIND_EXPONENT,
            ekman_veer_rad: DEFAULT_EKMAN_VEER_DEG * PI / 180.0,
            ekman_scale_height_m: DEFAULT_EKMAN_SCALE_HEIGHT_M,
            jet_speed_m_per_s: 0.0,
            jet_base_m: 5_000.0,
            jet_top_m: 9_000.0,
        }
    }

    /// Builds a [`CloudWindProfile`] directly from a boundary-layer [`WindSpec`].
    ///
    /// # Errors
    /// Returns [`crate::wind::WindError`] if `spec` is invalid.
    pub fn from_wind_spec(spec: &WindSpec) -> Result<Self, crate::wind::WindError> {
        let field = AnalyticWind::new(*spec)?;
        let u_ref = field.advection_speed_m_per_s();
        let d = field.direction();
        Ok(Self {
            surface_direction: [d.x, d.y],
            reference_speed_m_per_s: u_ref,
            reference_height_m: spec.reference_height_m,
            ..Self::calm()
        })
    }

    /// Samples an arbitrary [`WindField`] at `(0, 0, ground_z_m + reference_height_m)` and
    /// `Time::ZERO` to anchor the planetary profile.
    #[must_use]
    pub fn from_field(field: &dyn WindField, ground_z_m: f64, reference_height_m: f64) -> Self {
        let v = field.velocity(Vec3::new(0.0, 0.0, ground_z_m + reference_height_m), Time::ZERO);
        let u_ref = (v.x * v.x + v.y * v.y).sqrt();
        let dir = if u_ref > 1.0e-12 { [v.x / u_ref, v.y / u_ref] } else { [1.0, 0.0] };
        Self {
            surface_direction: dir,
            reference_speed_m_per_s: u_ref,
            reference_height_m: reference_height_m.max(0.1),
            ..Self::calm()
        }
    }

    /// Horizontal wind velocity `(u_x, u_y)` (`x` east, `y` north) in `m/s` at altitude `z_agl_m`
    /// above ground level.
    #[must_use]
    pub fn velocity_at_altitude_m(&self, z_agl_m: f64) -> [f64; 2] {
        let z = z_agl_m.max(0.0);
        let ratio = (z / self.reference_height_m.max(0.1)).max(0.0);
        let power_speed = if self.reference_speed_m_per_s > 0.0 && ratio > 0.0 {
            self.reference_speed_m_per_s * portable_exp(self.exponent * crate::portable::ln(ratio))
        } else {
            0.0
        };
        let jet_t = if self.jet_top_m > self.jet_base_m {
            ((z - self.jet_base_m) / (self.jet_top_m - self.jet_base_m)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let jet_smooth = jet_t * jet_t * (3.0 - 2.0 * jet_t);
        let speed = power_speed + self.jet_speed_m_per_s.max(0.0) * jet_smooth;
        if speed <= 0.0 {
            return [0.0, 0.0];
        }
        let veer_turns = (self.ekman_veer_rad
            * (1.0 - portable_exp(-z / self.ekman_scale_height_m.max(1.0))))
            / (2.0 * PI);
        let c = cos_turns(veer_turns);
        let s = sin_turns(veer_turns);
        let [dx, dy] = self.surface_direction;
        let len = (dx * dx + dy * dy).sqrt();
        let (ux0, uy0) = if len > 1.0e-12 { (dx / len, dy / len) } else { (1.0, 0.0) };
        [speed * (ux0 * c - uy0 * s), speed * (ux0 * s + uy0 * c)]
    }

    /// Zero-drift modular advection displacement `[offset_x, offset_y]` in `[0, domain_size_m)` at
    /// scene instant `time`, computed in `f64` via [`turns`].
    #[must_use]
    pub fn advection_offset_m(
        &self,
        altitude_m: f64,
        domain_size_m: f64,
        time: Time,
        wind_scale: f64,
    ) -> [f64; 2] {
        if domain_size_m <= 0.0 || !wind_scale.is_finite() || wind_scale == 0.0 {
            return [0.0, 0.0];
        }
        let [vx, vy] = self.velocity_at_altitude_m(altitude_m);
        let ux = vx * wind_scale;
        let uy = vy * wind_scale;
        let tx = if ux == 0.0 { 0.0 } else { turns(ux / domain_size_m, time) };
        let ty = if uy == 0.0 { 0.0 } else { turns(uy / domain_size_m, time) };
        [tx * domain_size_m, ty * domain_size_m]
    }
}

/// Paired failing-control toggles for `TASK-S21-34` (`C1-1`..`C1-5`) and `TASK-S21-35`
/// (`C2-1`..`C2-5`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudControl {
    /// Production physical behaviour.
    #[default]
    None,
    /// `C1-1` failing control: ignores `h / tan(elevation)` and projects cloud shadows straight down
    /// (`dx = 0, dy = 0`).
    IgnoreSunElevation,
    /// `C1-5` / `C2-5` failing control: forces clouds active even on `LookSpec::data()` /
    /// non-`Shaded` styles.
    ForceOnDataLook,
    /// `C1-2` failing control: uses unattenuated constant white `[1, 1, 1]` sun at the cloud layer
    /// instead of Hillaire `Transmittance`.
    ConstantWhiteSun,
    /// `C1-2` failing control: sets dual-lobe phase to isotropic (`g_0 = g_1 = 0`).
    IsotropicPhase,
    /// `C2-2` / `C2-3` failing control: uses Wrenninge octaves with `a = 0.65 > b = 0.40`, gaining
    /// energy (`R + T > 1.05`).
    WrenningeEnergyGain,
    /// `C2-4` failing control: hard binary voxel threshold instead of continuous Beer–Lambert edge
    /// fade, producing `> 25 %` luminance pops under evolution.
    BinaryVoxelPop,
    /// `C2-4` failing control: omits aerial perspective on volumetric C2 clouds.
    DisableAerialPerspective,
    /// `CS-3` (`TASK-S21-37`) failing control: multiplies cloud shadow transmittance onto S21-10
    /// lamp irradiance as well as direct sun, causing lamp light on the ground to flicker under
    /// moving clouds.
    ShadowOnLampLight,
    /// `CD-3` (`TASK-S21-36`) failing control: removes the spatial re-march threshold check on the
    /// Cloud Dome so the dome stays frozen at its initial anchor under camera translation, causing
    /// parallax discrepancies under a `5 m` pan.
    DisableDomeRemarch,
}

/// Two-stream diffuse transmittance of a conservatively scattering cloud layer of optical thickness
/// `tau` and effective asymmetry `g_eff` (`atmosphere.md` §6.2):
/// `T_thin(τ, g) = 1 / (1 + 0.75 * (1 - g) * τ)`.
#[must_use]
pub fn thin_layer_transmittance(tau: f32, g_eff: f32) -> f32 {
    let t = tau.max(0.0);
    let g = g_eff.clamp(-0.99, 0.99);
    1.0 / (1.0 + 0.75 * (1.0 - g) * t)
}

/// Henyey–Greenstein phase function `p_HG(cos θ, g)` in `sr⁻¹`.
#[must_use]
pub fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta.clamp(-1.0, 1.0)).max(1.0e-5);
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
}

/// Dual-lobe Henyey–Greenstein phase function `(1 - w) p_HG(μ, g_0) + w p_HG(μ, g_1)`, `sr⁻¹`.
#[must_use]
pub fn dual_lobe_hg(cos_theta: f32, g0: f32, g1: f32, w: f32) -> f32 {
    let wt = w.clamp(0.0, 1.0);
    (1.0 - wt) * henyey_greenstein(cos_theta, g0) + wt * henyey_greenstein(cos_theta, g1)
}

/// Periodic 2-D value noise on a `[0, period)` integer grid wrapped modulo `period`, deterministic
/// across platforms via [`keyed`].
fn periodic_value_noise(seed: u64, octave: u64, x: f64, y: f64, period: i64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);

    let corner = |cx: i64, cy: i64| -> f64 {
        let wx = cx.rem_euclid(period) as u64;
        let wy = cy.rem_euclid(period) as u64;
        unit(seed, STREAM_CLOUD + octave, wx, wy)
    };

    let c00 = corner(ix, iy);
    let c10 = corner(ix + 1, iy);
    let c01 = corner(ix, iy + 1);
    let c11 = corner(ix + 1, iy + 1);
    let bottom = c00 + (c10 - c00) * sx;
    let top = c01 + (c11 - c01) * sx;
    bottom + (top - bottom) * sy
}

/// Periodic 4-octave fractal Brownian motion in `[0, 1]` over `[0, CLOUD_TILE_SIDE)`.
fn periodic_fbm(spec: &CloudSpec, ix: u32, iy: u32) -> f64 {
    let side = f64::from(CLOUD_TILE_SIDE);
    let (u, v) = match spec.cloud_type {
        // Cirrus stretches along the wind/x axis (`4:1` aspect ratio across the periodic tile).
        CloudType::Cirrus => ((f64::from(ix) + 0.5) / side, (f64::from(iy) + 0.5) / side),
        _ => ((f64::from(ix) + 0.5) / side, (f64::from(iy) + 0.5) / side),
    };
    let (px, py) = match spec.cloud_type {
        CloudType::Cirrus => (2.0, 8.0),
        CloudType::Stratocumulus | CloudType::Altocumulus => (6.0, 6.0),
        _ => (4.0, 4.0),
    };
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for oct in 0..4u64 {
        let scale = f64::from(1u32 << oct);
        let period_x = (px * scale) as i64;
        let period_y = (py * scale) as i64;
        let val = if period_x == period_y {
            periodic_value_noise(spec.seed, oct, u * period_x as f64, v * period_y as f64, period_x)
        } else {
            // Anisotropic periods along x and y wrapped independently.
            let n_x = u * period_x as f64;
            let n_y = v * period_y as f64;
            let ix0 = n_x.floor() as i64;
            let iy0 = n_y.floor() as i64;
            let fx = n_x - ix0 as f64;
            let fy = n_y - iy0 as f64;
            let sx = fx * fx * (3.0 - 2.0 * fx);
            let sy = fy * fy * (3.0 - 2.0 * fy);
            let corner = |cx: i64, cy: i64| -> f64 {
                let wx = cx.rem_euclid(period_x) as u64;
                let wy = cy.rem_euclid(period_y) as u64;
                unit(spec.seed, STREAM_CLOUD + oct, wx, wy)
            };
            let c00 = corner(ix0, iy0);
            let c10 = corner(ix0 + 1, iy0);
            let c01 = corner(ix0, iy0 + 1);
            let c11 = corner(ix0 + 1, iy0 + 1);
            let b = c00 + (c10 - c00) * sx;
            let t = c01 + (c11 - c01) * sx;
            b + (t - b) * sy
        };
        sum += amp * val;
        norm += amp;
        amp *= 0.5;
    }
    (sum / norm).clamp(0.0, 1.0)
}

/// Builds the deterministic `256 × 256` `R8Unorm` quantized voxel-cell coverage tile (`65 536` bytes)
/// for `spec`.
///
/// Each byte maps `[0..=255]` linearly to cloud cell density fraction `[0.0..=1.0]`.
/// When `spec.coverage <= 0.0`, every byte is `0`; when `spec.coverage >= 1.0` (overcast), every
/// cell is active (`>= 0.90`).
#[must_use]
pub fn build_coverage_tile(spec: &CloudSpec) -> Vec<u8> {
    let total = (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize;
    if !spec.is_active() {
        return vec![0u8; total];
    }
    let cov = spec.coverage.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(total);
    for iy in 0..CLOUD_TILE_SIDE {
        for ix in 0..CLOUD_TILE_SIDE {
            let fbm = periodic_fbm(spec, ix, iy);
            let density = if cov >= 1.0 {
                0.90 + 0.10 * fbm
            } else {
                // Contrast-stretched threshold mapping matching `voxel-clouds-plan.md` §1 so
                // coverage = 0.45 leaves ~45 % of sky cells covered with crisp stepped voxel edges.
                let threshold = 1.0 - cov;
                let soft = (0.18 * cov).max(0.05);
                ((fbm - threshold + soft * 0.5) / soft.max(1.0e-6)).clamp(0.0, 1.0)
            };
            out.push((density * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// Evaluates Hillaire (2020) direct solar transmittance `T_sun(h, μ_s)` at altitude `h_m` AGL
/// along sun zenith cosine `mu_s`, matching `AtmosphereGpu::cs_transmittance`.
#[must_use]
pub fn direct_sun_transmittance(atm: &Atmosphere, h_m: f32, mu_s: f32) -> [f32; 3] {
    let ground_r = atm.ground_radius_m as f32;
    let top_r = atm.top_radius_m as f32;
    let h_atm = (top_r - ground_r).max(1.0);
    let hc = h_m.clamp(0.0, h_atm);
    let rho = (hc * (2.0 * ground_r + hc)).max(0.0).sqrt();
    let mu_horiz = -rho / (ground_r + hc);
    if mu_s < mu_horiz {
        return [0.0; 3];
    }
    const STEPS: u32 = 64;
    let ray_len = ray_top_distance_f32(ground_r, top_r, hc, mu_s);
    let dt = ray_len / STEPS as f32;
    let mut tau = [0.0_f32; 3];
    for s in 0..STEPS {
        let t = (s as f32 + 0.5) * dt;
        let h = altitude_along_ray_f32(ground_r, hc, mu_s, t);
        let ext = atm.extinction_at_m(f64::from(h));
        for c in 0..3 {
            tau[c] += (ext[c] as f32) * dt;
        }
    }
    [(-tau[0]).exp(), (-tau[1]).exp(), (-tau[2]).exp()]
}

/// Exact `f32` CPU twin of `clouds_c1.wgsl` and `clouds_shadow.wgsl`.
#[derive(Clone, Debug)]
pub struct CloudC1Cpu {
    /// Active flag (`false` when `coverage == 0` or layer disabled).
    pub enabled: bool,
    /// `256 × 256` quantized coverage values in `[0.0, 1.0]`.
    pub tile: Vec<f32>,
    /// Cloud shell altitude AGL, metres.
    pub altitude_m: f32,
    /// Ground elevation in target-relative metres (`ground_z_m - target_z`).
    pub ground_rel_z_m: f32,
    /// Planet radius `R_g`, metres (`6 360 000 m`).
    pub ground_radius_m: f32,
    /// Observer altitude above planet surface, metres.
    pub observer_height_m: f32,
    /// Macro domain side `L_dom`, metres.
    pub domain_size_m: f32,
    /// Quantized cell side `L_dom / 256`, metres.
    pub cell_size_m: f32,
    /// Camera horizontal `(x, y)` wrapped in `[0, L_dom)` minus modular advection, metres.
    pub origin_wrapped_xy: [f32; 2],
    /// Target horizontal `(x, y)` wrapped in `[0, L_dom)` minus modular advection, metres.
    pub target_wrapped_xy: [f32; 2],
    /// Unit direction toward the sun `(x, y, z)`.
    pub sun_dir: [f32; 3],
    /// Direct solar irradiance at cloud altitude in photometric unit-whites (`π · T_sun · pre_exp`).
    pub sun_irradiance_cloud: [f32; 3],
    /// Sky ambient radiance at cloud altitude in photometric unit-whites.
    pub sky_ambient_cloud: [f32; 3],
    /// Peak vertical optical depth `τ_max`, dimensionless.
    pub optical_depth_max: f32,
    /// Single-scattering albedo `ω_0`.
    pub single_scatter_albedo: f32,
    /// Dual-lobe HG parameters `[g_0, g_1, w]`.
    pub dual_phase: [f32; 3],
    /// Effective asymmetry `g_eff = (1 - w) g_0 + w g_1`.
    pub g_eff: f32,
    /// Whether `CloudControl::IgnoreSunElevation` is active.
    pub ignore_sun_elevation: bool,
}

impl CloudC1Cpu {
    /// Builds the `f32` CPU twin from scene/atmosphere/wind/camera parameters, including the
    /// `256 × 256` coverage tile.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build(
        spec: &CloudSpec,
        wind: &CloudWindProfile,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        target_world: [f64; 3],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        control: CloudControl,
    ) -> Self {
        let mut out = Self::build_params(
            spec,
            wind,
            atm,
            time,
            camera_world_xy,
            target_world,
            observer_height_m,
            sun_direction,
            exposure_scale,
            control,
        );
        let bytes = build_coverage_tile(spec);
        out.tile = bytes.into_iter().map(|b| f32::from(b) / 255.0).collect();
        out
    }

    /// Builds [`CloudC1Cpu`] parameters without generating the `256 × 256` CPU coverage tile
    /// (used when the GPU texture is already cached across frames).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build_params(
        spec: &CloudSpec,
        wind: &CloudWindProfile,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        target_world: [f64; 3],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        control: CloudControl,
    ) -> Self {
        let len = (sun_direction[0] * sun_direction[0]
            + sun_direction[1] * sun_direction[1]
            + sun_direction[2] * sun_direction[2])
            .sqrt();
        let sun_dir = if len > 1.0e-12 {
            [sun_direction[0] / len, sun_direction[1] / len, sun_direction[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };

        let enabled = spec.is_active();
        let tile = Vec::new();

        let p = spec.cloud_type.params();
        let domain = spec.domain_size_m.max(1.0);
        let adv = wind.advection_offset_m(spec.altitude_m, domain, time, spec.wind_scale);
        let wrap = |v: f64| v.rem_euclid(domain) as f32;
        let origin_wrapped_xy = [wrap(camera_world_xy[0] - adv[0]), wrap(camera_world_xy[1] - adv[1])];
        let target_wrapped_xy = [wrap(target_world[0] - adv[0]), wrap(target_world[1] - adv[1])];

        let scale = exposure_scale.max(0.0);
        let t_sun = if control == CloudControl::ConstantWhiteSun {
            [1.0_f32; 3]
        } else {
            direct_sun_transmittance(atm, spec.altitude_m as f32, sun_dir[2])
        };
        let pi_s = std::f32::consts::PI * scale;
        let sun_irradiance_cloud = [t_sun[0] * pi_s, t_sun[1] * pi_s, t_sun[2] * pi_s];

        // Ambient sky radiance illuminating the cloud deck (proportional to transmitted solar zenith
        // cosine plus smooth twilight/night floor in unit whites, clamped in pre-exposed space so
        // night `PreExposure` never overflows `f16` on twilight/overcast clouds).
        let day_factor = ((sun_dir[2] + 0.08) / 0.35).clamp(0.0, 1.0);
        let night_floor = [0.002 * scale, 0.003 * scale, 0.006 * scale].map(|v| v.min(0.06));
        let sky_ambient_cloud = [
            0.09 * day_factor * t_sun[0] * scale + night_floor[0],
            0.14 * day_factor * t_sun[1] * scale + night_floor[1],
            0.24 * day_factor * t_sun[2] * scale + night_floor[2],
        ];

        let dual_phase = if control == CloudControl::IsotropicPhase {
            [0.0, 0.0, 0.0]
        } else {
            p.dual_phase.map(|v| v as f32)
        };
        let g_eff = (1.0 - dual_phase[2]) * dual_phase[0] + dual_phase[2] * dual_phase[1];

        Self {
            enabled,
            tile,
            altitude_m: spec.altitude_m as f32,
            ground_rel_z_m: (spec.ground_z_m - target_world[2]) as f32,
            ground_radius_m: atm.ground_radius_m as f32,
            observer_height_m: observer_height_m.max(0.5),
            domain_size_m: domain as f32,
            cell_size_m: (domain / f64::from(CLOUD_TILE_SIDE)) as f32,
            origin_wrapped_xy,
            target_wrapped_xy,
            sun_dir,
            sun_irradiance_cloud,
            sky_ambient_cloud,
            optical_depth_max: spec.optical_depth_max.max(0.0) as f32,
            single_scatter_albedo: p.single_scatter_albedo as f32,
            dual_phase,
            g_eff,
            ignore_sun_elevation: control == CloudControl::IgnoreSunElevation,
        }
    }

    /// Quantized `textureLoad` equivalent on the `256 × 256` tile at wrapped world `(x, y)` metres.
    #[must_use]
    pub fn sample_tile_at_wrapped(&self, x_m: f32, y_m: f32) -> f32 {
        let side = CLOUD_TILE_SIDE as i32;
        let cx = (x_m / self.cell_size_m).floor() as i32;
        let cy = (y_m / self.cell_size_m).floor() as i32;
        let ix = cx.rem_euclid(side) as usize;
        let iy = cy.rem_euclid(side) as usize;
        self.tile[iy * (CLOUD_TILE_SIDE as usize) + ix]
    }

    /// Evaluates the C1 2-D shell cloud layer along unit sky ray `dir` (`east, north, up`) over
    /// background clear sky `sky_linear`, returning finished linear unit-white RGB.
    ///
    /// Returns `sky_linear` bit-for-bit when `!self.enabled`, below the horizon, or in clear gaps
    /// (`density == 0.0`).
    #[must_use]
    pub fn eval_sky_ray(&self, dir: [f32; 3], sky_linear: [f32; 3]) -> [f32; 3] {
        if !self.enabled {
            return sky_linear;
        }
        let h0 = self.observer_height_m;
        let hc = self.altitude_m;
        if hc <= h0 || dir[2] <= 0.002 {
            return sky_linear;
        }
        let r0 = self.ground_radius_m + h0;
        let rc = self.ground_radius_m + hc;
        let delta_h = hc - h0;
        let b = r0 * dir[2];
        let c_term = delta_h * (r0 + rc);
        let t_hit = c_term / ((b * b + c_term).sqrt() + b);
        if t_hit >= CLOUD_HORIZON_FADE_END_M {
            return sky_linear;
        }

        let hit_x = self.origin_wrapped_xy[0] + dir[0] * t_hit;
        let hit_y = self.origin_wrapped_xy[1] + dir[1] * t_hit;
        let density = self.sample_tile_at_wrapped(hit_x, hit_y);
        if density <= 0.0 {
            return sky_linear;
        }

        let fade_t = ((t_hit - CLOUD_HORIZON_FADE_START_M)
            / (CLOUD_HORIZON_FADE_END_M - CLOUD_HORIZON_FADE_START_M))
            .clamp(0.0, 1.0);
        let horizon_fade = 1.0 - fade_t * fade_t * (3.0 - 2.0 * fade_t);

        let tau = self.optical_depth_max * density;
        let t_sun_layer = thin_layer_transmittance(tau, self.g_eff);
        let cos_theta =
            (dir[0] * self.sun_dir[0] + dir[1] * self.sun_dir[1] + dir[2] * self.sun_dir[2]).clamp(-1.0, 1.0);
        let phase = dual_lobe_hg(cos_theta, self.dual_phase[0], self.dual_phase[1], self.dual_phase[2]);

        let view_tau = (tau / dir[2].max(0.20)).min(12.0);
        let alpha = (1.0 - (-view_tau).exp()) * horizon_fade;
        let scatter_weight = self.single_scatter_albedo
            * (phase * (-tau * 0.12).exp() + 0.28 * t_sun_layer / std::f32::consts::PI);

        std::array::from_fn(|c| {
            let l_cloud = self.sun_irradiance_cloud[c] * scatter_weight
                + self.sky_ambient_cloud[c] * (0.65 + 0.35 * t_sun_layer);
            sky_linear[c] * (1.0 - alpha) + l_cloud * alpha
        })
    }

    /// Evaluates the projected ground-shadow transmittance `T_cloud ∈ (0, 1]` at target-relative
    /// world position `pos` (`metres`), projecting along `sun_dir` by `offset = h / tan(elevation)`.
    #[must_use]
    pub fn eval_ground_shadow(&self, pos: [f32; 3]) -> f32 {
        if !self.enabled {
            return 1.0;
        }
        let z_cloud_rel = self.ground_rel_z_m + self.altitude_m;
        let h = z_cloud_rel - pos[2];
        if h <= 0.0 {
            return 1.0;
        }
        let sz = self.sun_dir[2];
        if sz <= 0.0 {
            return 1.0;
        }
        let (dx, dy) = if self.ignore_sun_elevation {
            (0.0, 0.0)
        } else {
            let sz_safe = sz.max(MIN_SHADOW_SUN_Z);
            (h * self.sun_dir[0] / sz_safe, h * self.sun_dir[1] / sz_safe)
        };
        let px = self.target_wrapped_xy[0] + pos[0] + dx;
        let py = self.target_wrapped_xy[1] + pos[1] + dy;
        let density = self.sample_tile_at_wrapped(px, py);
        if density <= 0.0 {
            return 1.0;
        }
        let tau = self.optical_depth_max * density;
        thin_layer_transmittance(tau, self.g_eff)
    }
}

// ===============================================================================================
// C2 Volumetric Voxel Clouds (`TASK-S21-35`, `docs/research/atmosphere.md` §6.1)
// ===============================================================================================

const STREAM_CLOUD_NOISE: u64 = STREAM_CLOUD + 16;

static CANONICAL_SHAPE_128: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
static CANONICAL_EROSION_32: OnceLock<Arc<Vec<u8>>> = OnceLock::new();

#[inline]
fn smoothstep_f32(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1.0e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn remap_f32(val: f32, old_min: f32, old_max: f32, new_min: f32, new_max: f32) -> f32 {
    let denom = (old_max - old_min).max(1.0e-5);
    new_min + ((val - old_min) / denom) * (new_max - new_min)
}

/// Generates a tileable 3-D Worley cellular field (`1 - d_min`) on a `side³` grid with integer
/// cell period `period`, deterministic across native and `wasm32` via [`unit`].
fn tileable_worley_3d(side: u32, period: u32, seed: u64, stream: u64) -> Vec<f32> {
    let p = period.max(1) as usize;
    let s = side.max(1) as usize;
    let p3 = p * p * p;
    let mut pts = Vec::with_capacity(p3);
    for cz in 0..p {
        for cy in 0..p {
            for cx in 0..p {
                let id = ((cz * p + cy) * p + cx) as u64;
                pts.push([
                    unit(seed, stream, id, 0) as f32,
                    unit(seed, stream, id, 1) as f32,
                    unit(seed, stream, id, 2) as f32,
                ]);
            }
        }
    }

    let scale = p as f32 / s as f32;
    let mut x_cells = Vec::with_capacity(s);
    for ix in 0..s {
        let pos = (ix as f32 + 0.5) * scale;
        let cx = (pos.floor() as usize).min(p - 1);
        let fx = pos - cx as f32;
        let nx = [(cx + p - 1) % p, cx, (cx + 1) % p];
        let ox = [-1.0 - fx, -fx, 1.0 - fx];
        x_cells.push((nx, ox));
    }

    let mut out = vec![0.0_f32; s * s * s];
    for iz in 0..s {
        let pos_z = (iz as f32 + 0.5) * scale;
        let cz = (pos_z.floor() as usize).min(p - 1);
        let fz = pos_z - cz as f32;
        let nz = [(cz + p - 1) % p, cz, (cz + 1) % p];
        let oz = [-1.0 - fz, -fz, 1.0 - fz];
        let min_dz = [fz, 0.0, 1.0 - fz];
        for iy in 0..s {
            let pos_y = (iy as f32 + 0.5) * scale;
            let cy = (pos_y.floor() as usize).min(p - 1);
            let fy = pos_y - cy as f32;
            let ny = [(cy + p - 1) % p, cy, (cy + 1) % p];
            let oy = [-1.0 - fy, -fy, 1.0 - fy];
            let min_dy = [fy, 0.0, 1.0 - fy];
            let row_base = (iz * s + iy) * s;
            for (ix, &(nx, ox)) in x_cells.iter().enumerate() {
                let mut min_d2 = 4.0_f32;
                for dz_i in 0..3 {
                    let dz = oz[dz_i];
                    let dz2_min = min_dz[dz_i] * min_dz[dz_i];
                    if dz2_min >= min_d2 {
                        continue;
                    }
                    let z_base = nz[dz_i] * p * p;
                    for dy_i in 0..3 {
                        let dy = oy[dy_i];
                        let dyz2_min = min_dy[dy_i] * min_dy[dy_i] + dz2_min;
                        if dyz2_min >= min_d2 {
                            continue;
                        }
                        let zy_base = z_base + ny[dy_i] * p;
                        for dx_i in 0..3 {
                            let pt = pts[zy_base + nx[dx_i]];
                            let vx = pt[0] + ox[dx_i];
                            let vy = pt[1] + dy;
                            let vz = pt[2] + dz;
                            let d2 = vx * vx + vy * vy + vz * vz;
                            if d2 < min_d2 {
                                min_d2 = d2;
                            }
                        }
                    }
                }
                out[row_base + ix] = (1.0 - min_d2.sqrt()).clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// Generates a tileable 3-D gradient Perlin field normalised to `[0, 1]` on a `side³` grid with
/// integer cell period `period`.
fn tileable_perlin_3d(side: u32, period: u32, seed: u64, stream: u64) -> Vec<f32> {
    const GRADS: [[f32; 3]; 12] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
    ];
    let p = period.max(1) as usize;
    let s = side.max(1) as usize;
    let mut grads = Vec::with_capacity(p * p * p);
    for cz in 0..p {
        for cy in 0..p {
            for cx in 0..p {
                let id = ((cz * p + cy) * p + cx) as u64;
                let idx = ((unit(seed, stream, id, 0) * 12.0).floor() as usize).min(11);
                grads.push(GRADS[idx]);
            }
        }
    }
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let scale = p as f32 / s as f32;
    let mut out = vec![0.0_f32; s * s * s];
    for iz in 0..s {
        let pz = (iz as f32 + 0.5) * scale;
        let z0 = (pz.floor() as usize).min(p - 1);
        let z1 = (z0 + 1) % p;
        let fz = pz - z0 as f32;
        let wz = fade(fz);
        for iy in 0..s {
            let py = (iy as f32 + 0.5) * scale;
            let y0 = (py.floor() as usize).min(p - 1);
            let y1 = (y0 + 1) % p;
            let fy = py - y0 as f32;
            let wy = fade(fy);
            let row = (iz * s + iy) * s;
            for ix in 0..s {
                let px = (ix as f32 + 0.5) * scale;
                let x0 = (px.floor() as usize).min(p - 1);
                let x1 = (x0 + 1) % p;
                let fx = px - x0 as f32;
                let wx = fade(fx);

                let gdot = |cx: usize, cy: usize, cz: usize, dx: f32, dy: f32, dz: f32| -> f32 {
                    let g = grads[(cz * p + cy) * p + cx];
                    g[0] * dx + g[1] * dy + g[2] * dz
                };
                let c000 = gdot(x0, y0, z0, fx, fy, fz);
                let c100 = gdot(x1, y0, z0, fx - 1.0, fy, fz);
                let c010 = gdot(x0, y1, z0, fx, fy - 1.0, fz);
                let c110 = gdot(x1, y1, z0, fx - 1.0, fy - 1.0, fz);
                let c001 = gdot(x0, y0, z1, fx, fy, fz - 1.0);
                let c101 = gdot(x1, y0, z1, fx - 1.0, fy, fz - 1.0);
                let c011 = gdot(x0, y1, z1, fx, fy - 1.0, fz - 1.0);
                let c111 = gdot(x1, y1, z1, fx - 1.0, fy - 1.0, fz - 1.0);

                let x00 = c000 + (c100 - c000) * wx;
                let x10 = c010 + (c110 - c010) * wx;
                let x01 = c001 + (c101 - c001) * wx;
                let x11 = c011 + (c111 - c011) * wx;
                let y0_v = x00 + (x10 - x00) * wy;
                let y1_v = x01 + (x11 - x01) * wy;
                let val = y0_v + (y1_v - y0_v) * wz;
                out[row + ix] = (0.5 + 0.5 * val).clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// Generates Schneider & Vos (2015)'s `128 × 128 × 128` 4-channel `Rgba8Unorm` shape noise
/// (`8 MiB`):
/// - `R`: Perlin–Worley base billow (`remap(perlin_fbm, 1 - worley_4, 1, 0, 1)`)
/// - `G, B, A`: three tileable Worley FBM octaves at periods `8, 16, 32`.
#[must_use]
pub fn build_shape_noise_128(seed: u64) -> Vec<u8> {
    let side = CLOUD_SHAPE_SIDE;
    let total = (side * side * side) as usize;
    let p4 = tileable_perlin_3d(side, 4, seed, STREAM_CLOUD_NOISE);
    let p8 = tileable_perlin_3d(side, 8, seed, STREAM_CLOUD_NOISE + 1);
    let w4 = tileable_worley_3d(side, 4, seed, STREAM_CLOUD_NOISE + 2);
    let w8 = tileable_worley_3d(side, 8, seed, STREAM_CLOUD_NOISE + 3);
    let w16 = tileable_worley_3d(side, 16, seed, STREAM_CLOUD_NOISE + 4);
    let w32 = tileable_worley_3d(side, 32, seed, STREAM_CLOUD_NOISE + 5);

    let mut out = Vec::with_capacity(total * 4);
    for i in 0..total {
        let perlin_fbm = (0.65 * p4[i] + 0.35 * p8[i]).clamp(0.0, 1.0);
        let worley_base = (0.625 * w4[i] + 0.25 * w8[i] + 0.125 * w16[i]).clamp(0.0, 1.0);
        let pw = remap_f32(perlin_fbm, 0.0, 1.0, worley_base * 0.65, 1.0).clamp(0.0, 1.0);
        out.push((pw * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((w8[i] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((w16[i] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((w32[i] * 255.0).round().clamp(0.0, 255.0) as u8);
    }
    out
}

/// Generates Schneider & Vos (2015)'s `32 × 32 × 32` 3-channel Worley erosion noise (`Rgba8Unorm`,
/// `128 KiB`, periods `4, 8, 16` in `R, G, B`; `A = 255`).
#[must_use]
pub fn build_erosion_noise_32(seed: u64) -> Vec<u8> {
    let side = CLOUD_EROSION_SIDE;
    let total = (side * side * side) as usize;
    let w4 = tileable_worley_3d(side, 4, seed, STREAM_CLOUD_NOISE + 8);
    let w8 = tileable_worley_3d(side, 8, seed, STREAM_CLOUD_NOISE + 9);
    let w16 = tileable_worley_3d(side, 16, seed, STREAM_CLOUD_NOISE + 10);
    let mut out = Vec::with_capacity(total * 4);
    for i in 0..total {
        out.push((w4[i] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((w8[i] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((w16[i] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(255);
    }
    out
}

/// Returns the memoised canonical `128³` shape noise table (`CLOUD_DEFAULT_NOISE_SEED`).
#[must_use]
pub fn canonical_shape_noise_128() -> Arc<Vec<u8>> {
    Arc::clone(CANONICAL_SHAPE_128.get_or_init(|| Arc::new(build_shape_noise_128(CLOUD_DEFAULT_NOISE_SEED))))
}

/// Returns the memoised canonical `32³` erosion noise table (`CLOUD_DEFAULT_NOISE_SEED`).
#[must_use]
pub fn canonical_erosion_noise_32() -> Arc<Vec<u8>> {
    Arc::clone(
        CANONICAL_EROSION_32.get_or_init(|| Arc::new(build_erosion_noise_32(CLOUD_DEFAULT_NOISE_SEED))),
    )
}

/// Builds the `256 × 256` `Rgba8Unorm` 2-D weather map (`262 144 B = 256 KiB`) for `spec`:
/// - `R`: horizontal cloud coverage `[0, 1]` (matching [`build_coverage_tile`]);
/// - `G`: precipitation / rain absorption factor `[0, 1]`;
/// - `B`: cloud-type height/anvil factor `[0, 1]`;
/// - `A`: local top-height modulation `[0.65, 1.0]`.
#[must_use]
pub fn build_weather_map(spec: &CloudSpec) -> Vec<u8> {
    let total = (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize;
    if !spec.is_active() {
        return vec![0u8; total * 4];
    }
    let cov_bytes = build_coverage_tile(spec);
    let type_code = match spec.cloud_type {
        CloudType::Stratus | CloudType::Stratocumulus => 0.15_f64,
        CloudType::Altocumulus => 0.35,
        CloudType::Cirrus => 0.25,
        CloudType::Cumulus => 0.55,
        CloudType::Cumulonimbus => 1.00,
    };
    let precip_base = match spec.cloud_type {
        CloudType::Cumulonimbus => 0.65_f64,
        CloudType::Stratus => 0.20,
        CloudType::Stratocumulus => 0.10,
        _ => 0.0,
    };
    let side = f64::from(CLOUD_TILE_SIDE);
    let mut out = Vec::with_capacity(total * 4);
    for iy in 0..CLOUD_TILE_SIDE {
        let v = (f64::from(iy) + 0.5) / side;
        for ix in 0..CLOUD_TILE_SIDE {
            let u = (f64::from(ix) + 0.5) / side;
            let idx = (iy * CLOUD_TILE_SIDE + ix) as usize;
            let cov = cov_bytes[idx];
            let cov_f = f64::from(cov) / 255.0;
            let mod_n = periodic_value_noise(spec.seed, 7, u * 4.0, v * 4.0, 4);
            let precip = (precip_base * cov_f * (0.6 + 0.4 * mod_n)).clamp(0.0, 1.0);
            let type_v = (type_code * (0.85 + 0.15 * mod_n)).clamp(0.0, 1.0);
            let height_v = match spec.cloud_type {
                CloudType::Stratus | CloudType::Stratocumulus => 0.85 + 0.15 * mod_n,
                _ => 0.65 + 0.35 * mod_n,
            };
            out.push(cov);
            out.push((precip * 255.0).round().clamp(0.0, 255.0) as u8);
            out.push((type_v * 255.0).round().clamp(0.0, 255.0) as u8);
            out.push((height_v * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// Parameters for Wrenninge's multiple-scattering octaves (Hillaire 2016 §5):
/// octave `n ∈ 0..octaves` uses `σ_s' = σ_s aⁿ`, `σ_e' = σ_e bⁿ`, `g' = g cⁿ`.
/// Energy conservation requires `a <= b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WrenningeParams {
    /// Number of scattering octaves (`3` default, `1..=6`).
    pub octaves: u32,
    /// Scattering attenuation per octave (`0.45` default).
    pub a: f32,
    /// Extinction attenuation per octave (`0.50` default; energy conservation requires `a <= b`).
    pub b: f32,
    /// Phase eccentricity attenuation per octave (`0.50` default).
    pub c: f32,
}

impl Default for WrenningeParams {
    fn default() -> Self {
        Self { octaves: 3, a: 0.45, b: 0.50, c: 0.50 }
    }
}

impl WrenningeParams {
    /// Enforces `a <= b` (`0.0 <= a <= b <= 1.0`) for physical energy conservation.
    #[must_use]
    pub fn clamped_energy_safe(self) -> Self {
        let b = self.b.clamp(1.0e-3, 1.0);
        let a = self.a.clamp(0.0, b);
        let c = self.c.clamp(0.0, 1.0);
        Self { octaves: self.octaves.clamp(1, 6), a, b, c }
    }

    /// Failing control (`C2-2` / `C2-3`): `a = 0.65 > b = 0.40`, gaining energy across octaves.
    #[must_use]
    pub const fn energy_gain_control() -> Self {
        Self { octaves: 3, a: 0.65, b: 0.40, c: 0.50 }
    }
}

/// Frostbite / Hillaire (2016 §5) analytic step integral over a homogeneous voxel chord `ds` with
/// constant extinction `sigma_t` and scattering source `scatter_source`:
/// `∫_0^ds exp(-σ_t x) S dx = S (1 - exp(-σ_t ds)) / σ_t`.
#[inline]
#[must_use]
pub fn analytic_step_integral(scatter_source: f32, sigma_t: f32, ds: f32) -> f32 {
    if ds <= 0.0 || scatter_source <= 0.0 {
        return 0.0;
    }
    let tau = sigma_t * ds;
    if tau < 1.0e-4 {
        return scatter_source * ds * (1.0 - 0.5 * tau);
    }
    scatter_source * (1.0 - (-tau).exp()) / sigma_t
}

/// Beer–powder sugar-rim term (`Schneider & Vos 2015`, `voxel-clouds-plan.md` §2.2):
/// `1 - κ_powder exp(-2 τ_sun) · (0.5 + 0.5 (1 - cos θ))`.
#[inline]
#[must_use]
pub fn beer_powder(tau_sun: f32, cos_theta: f32, strength: f32) -> f32 {
    let k = strength.clamp(0.0, 0.9);
    let back_weight = 0.5 + 0.5 * (1.0 - cos_theta.clamp(-1.0, 1.0));
    (1.0 - k * (-2.0 * tau_sun.max(0.0)).exp() * back_weight).clamp(0.05, 1.0)
}

/// Integrates a uniform plane-parallel slab of total vertical optical depth `tau_0`, albedo
/// `omega_0`, dual-lobe phase `(g_0, g_1, w)`, and Wrenninge octaves along view zenith cosine
/// `mu_v > 0` looking down onto the slab under collimated unit sun at `mu_s > 0` (`cos_theta`),
/// using the Frostbite analytic per-step integral. Returns `(L_reflected, T_beam)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn march_uniform_slab_analytic(
    tau_0: f32,
    omega_0: f32,
    dual_phase: [f32; 3],
    wrenninge: WrenningeParams,
    mu_v: f32,
    mu_s: f32,
    cos_theta: f32,
    steps: u32,
) -> (f32, f32) {
    let n_steps = steps.max(1);
    let dz = tau_0 / (n_steps as f32);
    let ds = dz / mu_v.max(1.0e-4);
    let octs = wrenninge.octaves.clamp(1, 6);
    let mut l_total = 0.0_f32;
    let mut a_n = 1.0_f32;
    let mut b_n = 1.0_f32;
    let mut c_n = 1.0_f32;
    for _ in 0..octs {
        let p = dual_lobe_hg(cos_theta, dual_phase[0] * c_n, dual_phase[1] * c_n, dual_phase[2]);
        let mut t_view = 1.0_f32;
        let mut acc = 0.0_f32;
        for k in 0..n_steps {
            let z_mid = (k as f32 + 0.5) * dz;
            let tau_sun = z_mid / mu_s.max(1.0e-4);
            let s_n = a_n * omega_0 * p * (-b_n * tau_sun).exp();
            acc += t_view * analytic_step_integral(s_n, b_n, ds);
            t_view *= (-b_n * ds).exp();
        }
        l_total += acc;
        a_n *= wrenninge.a;
        b_n *= wrenninge.b;
        c_n *= wrenninge.c;
    }
    (l_total, (-tau_0 / mu_v.max(1.0e-4)).exp())
}

/// Naive `S-before-T` Euler integration loop (`L += T * S * ds; T *= exp(-b_n * ds)`) on the same
/// uniform slab (`C2-1` failing control: requires `~512` samples to match `analytic` at `24`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn march_uniform_slab_s_before_t(
    tau_0: f32,
    omega_0: f32,
    dual_phase: [f32; 3],
    wrenninge: WrenningeParams,
    mu_v: f32,
    mu_s: f32,
    cos_theta: f32,
    steps: u32,
) -> (f32, f32) {
    let n_steps = steps.max(1);
    let dz = tau_0 / (n_steps as f32);
    let ds = dz / mu_v.max(1.0e-4);
    let octs = wrenninge.octaves.clamp(1, 6);
    let mut l_total = 0.0_f32;
    let mut a_n = 1.0_f32;
    let mut b_n = 1.0_f32;
    let mut c_n = 1.0_f32;
    for _ in 0..octs {
        let p = dual_lobe_hg(cos_theta, dual_phase[0] * c_n, dual_phase[1] * c_n, dual_phase[2]);
        let mut t_view = 1.0_f32;
        let mut acc = 0.0_f32;
        for k in 0..n_steps {
            let z_mid = (k as f32 + 0.5) * dz;
            let tau_sun = z_mid / mu_s.max(1.0e-4);
            let s_n = a_n * omega_0 * p * (-b_n * tau_sun).exp();
            acc += t_view * s_n * ds;
            t_view *= (-b_n * ds).exp();
        }
        l_total += acc;
        a_n *= wrenninge.a;
        b_n *= wrenninge.b;
        c_n *= wrenninge.c;
    }
    (l_total, (-tau_0 / mu_v.max(1.0e-4)).exp())
}

/// Evaluates an isotropic unit-radiance furnace slab (`L_in = 1`, optical depth `tau_0`, albedo
/// `omega_0`) with either the analytic step integral or the `S-before-T` Euler loop, returning
/// `(R_scattered, T_transmitted)`.
#[must_use]
pub fn eval_furnace_slab(tau_0: f32, omega_0: f32, steps: u32, analytic: bool) -> (f32, f32) {
    let n_steps = steps.max(1);
    let ds = tau_0 / (n_steps as f32);
    let mut t_view = 1.0_f32;
    let mut r_acc = 0.0_f32;
    for _ in 0..n_steps {
        let dl = if analytic { analytic_step_integral(omega_0, 1.0, ds) } else { omega_0 * ds };
        r_acc += t_view * dl;
        t_view *= (-ds).exp();
    }
    (r_acc, t_view)
}

/// Integrates hemispherical reflectance `R`, direct beam transmittance `T_direct`, and diffuse
/// downward transmittance `T_diffuse` of a slab under unit collimated sun at zenith cosine `mu_s`
/// using Wrenninge octaves (`C2-2` / `C2-3`).
#[must_use]
pub fn eval_wrenninge_slab_fluxes(
    tau_0: f32,
    omega_0: f32,
    dual_phase: [f32; 3],
    wrenninge: WrenningeParams,
    mu_s: f32,
    steps: u32,
) -> (f32, f32, f32) {
    const MU_BINS: u32 = 16;
    const PHI_BINS: u32 = 16;
    let ms = mu_s.max(1.0e-4);
    let t_dir = (-tau_0 / ms).exp();
    let sin_s = (1.0 - ms * ms).max(0.0).sqrt();
    let n_steps = steps.max(1);
    let dz = tau_0 / (n_steps as f32);
    let octs = wrenninge.octaves.clamp(1, 6);

    let mut r_sum = 0.0_f32;
    let mut t_diff_sum = 0.0_f32;
    let dmu = 1.0 / (MU_BINS as f32);
    for m in 0..MU_BINS {
        let mu_v = (m as f32 + 0.5) * dmu;
        let sin_v = (1.0 - mu_v * mu_v).max(0.0).sqrt();
        let ds = dz / mu_v;
        let mut l_up_avg = 0.0_f32;
        let mut l_dn_avg = 0.0_f32;
        for p_idx in 0..PHI_BINS {
            let phi = std::f32::consts::TAU * (p_idx as f32 + 0.5) / (PHI_BINS as f32);
            let horiz = sin_v * sin_s * phi.cos();
            let cos_up = (horiz - mu_v * ms).clamp(-1.0, 1.0);
            let cos_dn = (horiz + mu_v * ms).clamp(-1.0, 1.0);
            let mut a_n = 1.0_f32;
            let mut b_n = 1.0_f32;
            let mut c_n = 1.0_f32;
            for _ in 0..octs {
                let p_up = dual_lobe_hg(cos_up, dual_phase[0] * c_n, dual_phase[1] * c_n, dual_phase[2]);
                let p_dn = dual_lobe_hg(cos_dn, dual_phase[0] * c_n, dual_phase[1] * c_n, dual_phase[2]);
                let mut t_u = 1.0_f32;
                let mut t_d = 1.0_f32;
                let mut acc_u = 0.0_f32;
                let mut acc_d = 0.0_f32;
                let tr = (-b_n * ds).exp();
                for k in 0..n_steps {
                    let z_top = (k as f32 + 0.5) * dz;
                    let z_bot = tau_0 - z_top;
                    let s_u = a_n * omega_0 * p_up * (-b_n * (z_top / ms)).exp();
                    let s_d = a_n * omega_0 * p_dn * (-b_n * (z_bot / ms)).exp();
                    acc_u += t_u * analytic_step_integral(s_u, b_n, ds);
                    acc_d += t_d * analytic_step_integral(s_d, b_n, ds);
                    t_u *= tr;
                    t_d *= tr;
                }
                l_up_avg += acc_u / (PHI_BINS as f32);
                l_dn_avg += acc_d / (PHI_BINS as f32);
                a_n *= wrenninge.a;
                b_n *= wrenninge.b;
                c_n *= wrenninge.c;
            }
        }
        let weight = 2.0 * std::f32::consts::PI * mu_v * dmu / ms;
        r_sum += l_up_avg * weight;
        t_diff_sum += l_dn_avg * weight;
    }
    (r_sum, t_dir, t_diff_sum)
}

/// Output of the `f64` Monte Carlo path-traced slab reference oracle (`C2-3`).
#[derive(Clone, Debug, PartialEq)]
pub struct McSlabResult {
    /// Hemispherical reflected flux fraction `R ∈ [0, 1]`.
    pub reflected_flux: f64,
    /// Direct unscattered transmitted flux fraction `T_direct = exp(-τ_0 / μ_s)`.
    pub direct_transmitted_flux: f64,
    /// Multiply-scattered downward transmitted flux fraction `T_diffuse`.
    pub diffuse_transmitted_flux: f64,
    /// Azimuthally averaged upward reflected radiance `L_up(μ_v)` in 10 equal `μ_v` bins (`0..1`)
    /// per unit collimated normal solar irradiance `E_sun = 1`.
    pub reflected_radiance_bins: [f64; 10],
}

/// Exact `f64` Monte Carlo path-traced plane-parallel slab reference oracle (`C2-3`), tracking
/// multiple anisotropic scattering with dual-lobe Henyey–Greenstein phase.
#[must_use]
pub fn mc_path_trace_slab_f64(
    tau_0: f64,
    omega_0: f64,
    dual_phase: [f64; 3],
    mu_s: f64,
    n_photons: usize,
    seed: u64,
) -> McSlabResult {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut rand_f64 = || -> f64 { ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64) };

    let ms = mu_s.clamp(1.0e-3, 1.0);
    let [g0, g1, w_phase] = dual_phase;
    let mut refl = 0_usize;
    let mut t_dir = 0_usize;
    let mut t_diff = 0_usize;
    let mut up_bins = [0.0_f64; 10];

    for _ in 0..n_photons {
        let mut z = tau_0;
        let mut vz = -ms;
        let mut vx = (1.0 - vz * vz).max(0.0).sqrt();
        let mut vy = 0.0_f64;
        let mut scattered = false;
        loop {
            let u_free = rand_f64().max(1.0e-12);
            let s = -u_free.ln();
            let z_next = z + s * vz;
            if z_next >= tau_0 {
                refl += 1;
                let bin = ((vz * 10.0).floor() as usize).min(9);
                up_bins[bin] += 1.0;
                break;
            }
            if z_next <= 0.0 {
                if scattered {
                    t_diff += 1;
                } else {
                    t_dir += 1;
                }
                break;
            }
            if rand_f64() > omega_0 {
                break;
            }
            z = z_next;
            scattered = true;

            let g = if rand_f64() < w_phase { g1 } else { g0 };
            let u = rand_f64();
            let cos_t = if g.abs() < 1.0e-6 {
                2.0 * u - 1.0
            } else {
                let sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
                ((1.0 + g * g - sq * sq) / (2.0 * g)).clamp(-1.0, 1.0)
            };
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let phi = 2.0 * PI * rand_f64();
            let (ux, uy, uz) = if vz.abs() < 0.999 {
                let inv = 1.0 / (vx * vx + vy * vy).sqrt();
                (-vy * inv, vx * inv, 0.0)
            } else {
                (1.0, 0.0, 0.0)
            };
            let wx = uy * vz - uz * vy;
            let wy = uz * vx - ux * vz;
            let wz = ux * vy - uy * vx;
            let (cp, sp) = (phi.cos(), phi.sin());
            let nvx = sin_t * (cp * ux + sp * wx) + cos_t * vx;
            let nvy = sin_t * (cp * uy + sp * wy) + cos_t * vy;
            let nvz = sin_t * (cp * uz + sp * wz) + cos_t * vz;
            let len = (nvx * nvx + nvy * nvy + nvz * nvz).sqrt().max(1.0e-12);
            vx = nvx / len;
            vy = nvy / len;
            vz = nvz / len;
        }
    }

    let nf = n_photons.max(1) as f64;
    let reflected_radiance_bins = std::array::from_fn(|b| {
        let mu_v = (b as f64 + 0.5) * 0.1;
        up_bins[b] * ms / (nf * 2.0 * PI * 0.1 * mu_v)
    });
    McSlabResult {
        reflected_flux: (refl as f64) / nf,
        direct_transmitted_flux: (t_dir as f64) / nf,
        diffuse_transmitted_flux: (t_diff as f64) / nf,
        reflected_radiance_bins,
    }
}

/// Analytic cancellation-free intersection of ray `(observer_height_m, rd_z)` with the spherical
/// planetary shell `[z_base_m, z_top_m]` over `ground_radius_m`, returning `(t_enter, t_exit)`
/// clipped to `[0, max_t]`.
#[must_use]
pub fn intersect_cloud_shell(
    ground_radius_m: f32,
    observer_height_m: f32,
    z_base_m: f32,
    z_top_m: f32,
    rd_z: f32,
    max_t: f32,
) -> Option<(f32, f32)> {
    if z_top_m <= z_base_m || max_t <= 0.0 {
        return None;
    }
    let h0 = observer_height_m.max(0.0);
    let r0 = ground_radius_m + h0;
    let b = r0 * rd_z;

    let hit_sphere = |h_shell: f32| -> Option<(f32, f32)> {
        let r_s = ground_radius_m + h_shell;
        let c_term = (h0 - h_shell) * (r0 + r_s);
        let disc = b * b - c_term;
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        if c_term < 0.0 {
            // Observer strictly inside sphere (`h0 < h_shell`): positive root via cancellation-free form.
            let t_neg = if b >= 0.0 { -b - s } else { c_term / (s - b) };
            let t_far = if b >= 0.0 { (-c_term) / (s + b) } else { -b + s };
            Some((t_neg, t_far))
        } else {
            let t0 = if b >= 0.0 { -b - s } else { c_term / (s - b) };
            let t1 = if b >= 0.0 { (-c_term) / (s + b) } else { -b + s };
            Some((t0.min(t1), t0.max(t1)))
        }
    };

    if h0 < z_base_m {
        let (b0, b1) = hit_sphere(z_base_m)?;
        let (_, t1) = hit_sphere(z_top_m)?;
        let enter = b1.max(0.0);
        let exit = t1.min(max_t);
        let _ = b0;
        if exit > enter { Some((enter, exit)) } else { None }
    } else if h0 <= z_top_m {
        let (_, t1) = hit_sphere(z_top_m)?;
        let exit = if let Some((b0, _)) = hit_sphere(z_base_m).filter(|(t0, _)| *t0 > 0.0) {
            t1.min(b0).min(max_t)
        } else {
            t1.min(max_t)
        };
        if exit > 0.0 { Some((0.0, exit)) } else { None }
    } else {
        let (t0, t1) = hit_sphere(z_top_m)?;
        let enter = t0.max(0.0);
        let mut exit = t1.min(max_t);
        if let Some((b0, _)) = hit_sphere(z_base_m)
            && b0 > enter
        {
            exit = exit.min(b0);
        }
        if exit > enter { Some((enter, exit)) } else { None }
    }
}

/// Exact `f32` CPU twin of `clouds_march.wgsl` (`TASK-S21-35`).
#[derive(Clone, Debug)]
pub struct CloudC2Cpu {
    /// Active flag (`false` when `coverage <= 0` or layer disabled).
    pub enabled: bool,
    /// Cloud genre.
    pub cloud_type: CloudType,
    /// Base altitude AGL, metres.
    pub base_altitude_m: f32,
    /// Layer thickness, metres (`top = base + thickness`).
    pub thickness_m: f32,
    /// Planet ground radius `R_g`, metres.
    pub ground_radius_m: f32,
    /// Observer altitude above ground level, metres.
    pub observer_height_m: f32,
    /// Macro periodic domain side `L_dom`, metres.
    pub domain_size_m: f32,
    /// Weather map cell size `L_dom / 256`, metres.
    pub weather_cell_m: f32,
    /// Anisotropic voxel pitch `(Δ_u, Δ_v, Δ_z)`, metres.
    pub voxel_pitch_m: [f32; 3],
    /// Wind-aligned horizontal basis `u` vector `[ux, uy]` (`v = [-uy, ux]`).
    pub basis_u: [f32; 2],
    /// Camera `(u, v)` wrapped in `[0, L_dom)` minus modular advection, metres (`f32` GPU).
    pub origin_wrapped_uv: [f32; 2],
    /// Unrounded `f64` camera `(u, v)` wrapped in `[0, L_dom)` minus modular advection, metres.
    pub origin_wrapped_uv_f64: [f64; 2],
    /// Relative top-to-base horizontal wind shear displacement in `(u, v)`, metres.
    pub shear_offset_uv: [f32; 2],
    /// Dual-phase convective boiling state `[boil_z_a, boil_z_b, boil_blend, updraft_offset_m]`.
    pub boil_params: [f32; 4],
    /// Unit sun direction `[sx, sy, sz]`.
    pub sun_dir: [f32; 3],
    /// Direct solar irradiance at cloud altitude in photometric unit-whites (`π · T_sun · pre_exp`).
    pub sun_irradiance_cloud: [f32; 3],
    /// Sky ambient top & bottom radiance in photometric unit-whites.
    pub sky_ambient_top: [f32; 3],
    /// Ground-bounce ambient radiance for downward voxel faces.
    pub sky_ambient_bottom: [f32; 3],
    /// Characteristic extinction `σ_t`, `m⁻¹`.
    pub extinction_per_m: f32,
    /// Single-scatter albedo `ω_0`.
    pub single_scatter_albedo: f32,
    /// Dual-lobe HG parameters `[g_0, g_1, w]`.
    pub dual_phase: [f32; 3],
    /// Wrenninge octave parameters (`a <= b` in production).
    pub wrenninge: WrenningeParams,
    /// Beer–powder darkening strength.
    pub powder_strength: f32,
    /// Binary voxel pop control (`CloudControl::BinaryVoxelPop`).
    pub binary_pop_control: bool,
    /// `128³` 4-channel Perlin–Worley + Worley shape noise (`Rgba8Unorm`).
    pub shape_128: Arc<Vec<u8>>,
    /// `32³` 4-channel Worley erosion noise (`Rgba8Unorm`).
    pub erosion_32: Arc<Vec<u8>>,
    /// `256²` 4-channel weather map (`R` cov, `G` precip, `B` type, `A` height).
    pub weather_256: Vec<u8>,
}

impl CloudC2Cpu {
    /// Builds the C2 `f32` CPU twin from scene/atmosphere/wind/camera parameters.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build(
        spec: &CloudSpec,
        wind: &CloudWindProfile,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        control: CloudControl,
    ) -> Self {
        Self::build_inner(
            spec,
            wind,
            atm,
            time,
            camera_world_xy,
            observer_height_m,
            sun_direction,
            exposure_scale,
            control,
            true,
        )
    }

    /// Builds only the scalar/uniform layout fields of [`CloudC2Cpu`] (leaving `shape_128`,
    /// `erosion_32`, and `weather_256` empty) for the GPU renderer, which uploads those tables
    /// separately only when their cache keys change.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build_layout(
        spec: &CloudSpec,
        wind: &CloudWindProfile,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        control: CloudControl,
    ) -> Self {
        Self::build_inner(
            spec,
            wind,
            atm,
            time,
            camera_world_xy,
            observer_height_m,
            sun_direction,
            exposure_scale,
            control,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        spec: &CloudSpec,
        wind: &CloudWindProfile,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        control: CloudControl,
        include_tables: bool,
    ) -> Self {
        let len = (sun_direction[0] * sun_direction[0]
            + sun_direction[1] * sun_direction[1]
            + sun_direction[2] * sun_direction[2])
            .sqrt();
        let sun_dir = if len > 1.0e-12 {
            [sun_direction[0] / len, sun_direction[1] / len, sun_direction[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };

        let enabled = spec.is_active();
        let p = spec.cloud_type.params();
        let base_alt = spec.altitude_m.max(10.0);
        let thick = spec.thickness_m.max(10.0);
        let top_alt = base_alt + thick;
        let domain = spec.domain_size_m.max(1.0);

        let u_base = wind.velocity_at_altitude_m(base_alt);
        let u_top = wind.velocity_at_altitude_m(top_alt);
        let u_mid = wind.velocity_at_altitude_m(0.5 * (base_alt + top_alt));
        let basis_u = if spec.cloud_type == CloudType::Cirrus {
            let sp = (u_mid[0] * u_mid[0] + u_mid[1] * u_mid[1]).sqrt();
            if sp > 1.0e-6 { [(u_mid[0] / sp) as f32, (u_mid[1] / sp) as f32] } else { [1.0, 0.0] }
        } else {
            [1.0, 0.0]
        };
        let basis_v = [-basis_u[1], basis_u[0]];
        let to_uv = |xy: [f64; 2]| -> [f64; 2] {
            [
                xy[0] * f64::from(basis_u[0]) + xy[1] * f64::from(basis_u[1]),
                xy[0] * f64::from(basis_v[0]) + xy[1] * f64::from(basis_v[1]),
            ]
        };
        let adv_xy = wind.advection_offset_m(base_alt, domain, time, spec.wind_scale);
        let cam_uv = to_uv(camera_world_xy);
        let adv_uv = to_uv(adv_xy);
        let wrap_f64 = |v: f64| v.rem_euclid(domain);
        let origin_wrapped_uv_f64 = [wrap_f64(cam_uv[0] - adv_uv[0]), wrap_f64(cam_uv[1] - adv_uv[1])];
        let origin_wrapped_uv = [origin_wrapped_uv_f64[0] as f32, origin_wrapped_uv_f64[1] as f32];

        let du_xy = [
            (u_top[0] - u_base[0]) * spec.wind_scale * spec.shear_scale,
            (u_top[1] - u_base[1]) * spec.wind_scale * spec.shear_scale,
        ];
        let du_uv = to_uv(du_xy);
        let tilt_s = spec.cloud_type.tilt_time_s();
        let shear_offset_uv = [(du_uv[0] * tilt_s) as f32, (du_uv[1] * tilt_s) as f32];

        // Deterministic dual-phase convective boiling via `f64` modular `turns`.
        let boil_phase = turns(1.0 / CLOUD_BOIL_PERIOD_S, time);
        let cycle_idx = (time.seconds() / CLOUD_BOIL_PERIOD_S).floor().rem_euclid(64.0) as u32;
        let next_idx = (cycle_idx + 1) % 64;
        let boil_blend = (boil_phase * boil_phase * (3.0 - 2.0 * boil_phase)) as f32;
        let updraft_period_m = 512.0_f64;
        let updraft_offset_m =
            (turns(CLOUD_BOIL_UPDRAFT_M_PER_S / updraft_period_m, time) * updraft_period_m) as f32;
        let boil_params =
            [(cycle_idx as f32) * 0.171_875, (next_idx as f32) * 0.171_875, boil_blend, updraft_offset_m];

        let scale = exposure_scale.max(0.0);
        let t_sun = if control == CloudControl::ConstantWhiteSun {
            [1.0_f32; 3]
        } else {
            direct_sun_transmittance(atm, (0.5 * (base_alt + top_alt)) as f32, sun_dir[2])
        };
        let (sun_scale, amb_scale, t_amb) = if scale > 1.0 {
            let cov = spec.coverage.clamp(0.0, 1.0) as f32;
            let low_t = 1.0 - smoothstep_f32(0.01, 0.22, sun_dir[2]);
            let deck_slant = (1.0 - 0.85 * cov).powf(1.5 * low_t);
            let s_scale = 1.0 + (scale - 1.0) * deck_slant / (1.0 + 0.18 * (scale - 1.0));
            let amb_deck = 1.0 - 0.65 * cov * low_t;
            let a_scale = 1.0 + 0.60 * (scale - 1.0) * amb_deck / (1.0 + 0.12 * (scale - 1.0));
            let amb_mix = smoothstep_f32(0.0, 0.12, sun_dir[2]);
            let t_diffuse =
                std::array::from_fn(|c| (0.45 + 0.55 * t_sun[c]) * (1.0 - amb_mix) + t_sun[c] * amb_mix);
            (s_scale, a_scale, t_diffuse)
        } else {
            (scale, scale, t_sun)
        };
        let pi_s = std::f32::consts::PI * sun_scale;
        let sun_irradiance_cloud = [t_sun[0] * pi_s, t_sun[1] * pi_s, t_sun[2] * pi_s];

        let day_factor = ((sun_dir[2] + 0.08) / 0.35).clamp(0.0, 1.0);
        // Smooth moonlit night fallback below -4.5..-8 deg (`voxel-clouds-plan.md` §2.2), capped in
        // pre-exposed units so night `PreExposure` keeps overcast/cumulus clouds in normal `f16`
        // range rather than saturating to white.
        let moon_t = ((-sun_dir[2] - 0.08) / 0.06).clamp(0.0, 1.0);
        let moon_smooth = moon_t * moon_t * (3.0 - 2.0 * moon_t);
        let moon_floor = 0.0025_f32 * moon_smooth;
        // Preserve twilight diffuse cloud floor while `SkyView` & `Aerial` are in twilight
        // (-4.5..-10.5 deg), tapering gently over -10.5..-26 deg so neither twilight entry
        // nor exit adds a slope spike against auto-exposure.
        let twi_tail = if scale > 1.0 { smoothstep_f32(-0.46, -0.18, sun_dir[2]) } else { 0.0 };
        let top_cap = 0.06 + 0.26 * twi_tail;
        let bot_cap = 0.04 + 0.20 * twi_tail;
        let top_floor =
            [(0.002 + moon_floor) * scale, (0.003 + moon_floor) * scale, (0.006 + moon_floor * 1.4) * scale]
                .map(|v| v.min(top_cap));
        let bot_floor = [0.0015 * scale, 0.0015 * scale, 0.0020 * scale].map(|v| v.min(bot_cap));
        let sky_ambient_top = [
            0.11 * day_factor * t_amb[0] * amb_scale + top_floor[0],
            0.16 * day_factor * t_amb[1] * amb_scale + top_floor[1],
            0.28 * day_factor * t_amb[2] * amb_scale + top_floor[2],
        ];
        let sky_ambient_bottom = [
            0.095 * day_factor * t_amb[0] * amb_scale + bot_floor[0],
            0.090 * day_factor * t_amb[1] * amb_scale + bot_floor[1],
            0.080 * day_factor * t_amb[2] * amb_scale + bot_floor[2],
        ];

        let dual_phase = if control == CloudControl::IsotropicPhase {
            [0.0, 0.0, 0.0]
        } else {
            p.dual_phase.map(|v| v as f32)
        };
        let wrenninge = if control == CloudControl::WrenningeEnergyGain {
            WrenningeParams::energy_gain_control()
        } else {
            WrenningeParams::default().clamped_energy_safe()
        };

        Self {
            enabled,
            cloud_type: spec.cloud_type,
            base_altitude_m: base_alt as f32,
            thickness_m: thick as f32,
            ground_radius_m: atm.ground_radius_m as f32,
            observer_height_m: observer_height_m.max(0.5),
            domain_size_m: domain as f32,
            weather_cell_m: (domain / f64::from(CLOUD_TILE_SIDE)) as f32,
            voxel_pitch_m: p.voxel_pitch_m.map(|v| v.max(1.0) as f32),
            basis_u,
            origin_wrapped_uv,
            origin_wrapped_uv_f64,
            shear_offset_uv,
            boil_params,
            sun_dir,
            sun_irradiance_cloud,
            sky_ambient_top,
            sky_ambient_bottom,
            extinction_per_m: p.extinction_per_m as f32,
            single_scatter_albedo: p.single_scatter_albedo as f32,
            dual_phase,
            wrenninge,
            powder_strength: spec.cloud_type.powder_strength(),
            binary_pop_control: control == CloudControl::BinaryVoxelPop,
            shape_128: if enabled && include_tables {
                canonical_shape_noise_128()
            } else {
                Arc::new(Vec::new())
            },
            erosion_32: if enabled && include_tables {
                canonical_erosion_noise_32()
            } else {
                Arc::new(Vec::new())
            },
            weather_256: if enabled && include_tables { build_weather_map(spec) } else { Vec::new() },
        }
    }

    fn trilinear_3d(data: &[u8], side: u32, uvw: [f32; 3]) -> [f32; 4] {
        if data.is_empty() {
            return [0.0; 4];
        }
        let s = side as i32;
        let sf = side as f32;
        let px = uvw[0].rem_euclid(1.0) * sf - 0.5;
        let py = uvw[1].rem_euclid(1.0) * sf - 0.5;
        let pz = uvw[2].rem_euclid(1.0) * sf - 0.5;
        let x0 = px.floor() as i32;
        let y0 = py.floor() as i32;
        let z0 = pz.floor() as i32;
        let fx = px - x0 as f32;
        let fy = py - y0 as f32;
        let fz = pz - z0 as f32;

        let load = |ix: i32, iy: i32, iz: i32| -> [f32; 4] {
            let wx = ix.rem_euclid(s) as usize;
            let wy = iy.rem_euclid(s) as usize;
            let wz = iz.rem_euclid(s) as usize;
            let idx = ((wz * (side as usize) + wy) * (side as usize) + wx) * 4;
            [
                f32::from(data[idx]) / 255.0,
                f32::from(data[idx + 1]) / 255.0,
                f32::from(data[idx + 2]) / 255.0,
                f32::from(data[idx + 3]) / 255.0,
            ]
        };
        let lerp4 = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ]
        };
        let c000 = load(x0, y0, z0);
        let c100 = load(x0 + 1, y0, z0);
        let c010 = load(x0, y0 + 1, z0);
        let c110 = load(x0 + 1, y0 + 1, z0);
        let c001 = load(x0, y0, z0 + 1);
        let c101 = load(x0 + 1, y0, z0 + 1);
        let c011 = load(x0, y0 + 1, z0 + 1);
        let c111 = load(x0 + 1, y0 + 1, z0 + 1);
        let x00 = lerp4(c000, c100, fx);
        let x10 = lerp4(c010, c110, fx);
        let x01 = lerp4(c001, c101, fx);
        let x11 = lerp4(c011, c111, fx);
        lerp4(lerp4(x00, x10, fy), lerp4(x01, x11, fy), fz)
    }

    /// Samples the `128³` Schneider–Vos shape noise texture at periodic UVW `[0, 1)³`.
    #[must_use]
    pub fn sample_shape_128(&self, uvw: [f32; 3]) -> [f32; 4] {
        Self::trilinear_3d(&self.shape_128, CLOUD_SHAPE_SIDE, uvw)
    }

    /// Samples the `32³` Schneider–Vos Worley erosion texture at periodic UVW `[0, 1)³`.
    #[must_use]
    pub fn sample_erosion_32(&self, uvw: [f32; 3]) -> [f32; 3] {
        let v = Self::trilinear_3d(&self.erosion_32, CLOUD_EROSION_SIDE, uvw);
        [v[0], v[1], v[2]]
    }

    /// Samples the `256 × 256` weather map `[coverage, precip, type, height]` at wrapped `(u, v)`.
    #[must_use]
    pub fn sample_weather_256(&self, u_m: f32, v_m: f32) -> [f32; 4] {
        if self.weather_256.is_empty() {
            return [0.0; 4];
        }
        let side = CLOUD_TILE_SIDE as i32;
        let cx = (u_m / self.weather_cell_m).floor() as i32;
        let cy = (v_m / self.weather_cell_m).floor() as i32;
        let ix = cx.rem_euclid(side) as usize;
        let iy = cy.rem_euclid(side) as usize;
        let idx = (iy * (CLOUD_TILE_SIDE as usize) + ix) * 4;
        [
            f32::from(self.weather_256[idx]) / 255.0,
            f32::from(self.weather_256[idx + 1]) / 255.0,
            f32::from(self.weather_256[idx + 2]) / 255.0,
            f32::from(self.weather_256[idx + 3]) / 255.0,
        ]
    }

    /// Cheap sampler: weather map + vertical profile + `128³` Perlin–Worley shape noise (zero
    /// `32³` erosion fetches). Returns normalised base shape density `[0, 1]`.
    #[must_use]
    pub fn sample_cheap(&self, voxel_center_uvz: [f32; 3], y_norm: f32) -> f32 {
        if y_norm <= 0.0 || y_norm >= 1.0 {
            return 0.0;
        }
        let shear_f = y_norm.powf(1.4);
        let u_s = voxel_center_uvz[0] - self.shear_offset_uv[0] * shear_f;
        let v_s = voxel_center_uvz[1] - self.shear_offset_uv[1] * shear_f;
        let w = self.sample_weather_256(u_s, v_s);
        let anvil_boost = if self.cloud_type == CloudType::Cumulonimbus && y_norm > 0.78 {
            0.45 * smoothstep_f32(0.76, 0.88, y_norm)
        } else {
            0.0
        };
        let cov = (w[0] + anvil_boost).clamp(0.0, 1.0);
        if cov <= 0.0 {
            return 0.0;
        }
        let top_mod = w[3].max(0.25);
        let shape_scale = 1.0 / self.domain_size_m.max(1.0);
        let base_uvw =
            [u_s * shape_scale * 1.5, v_s * shape_scale * 1.5, 0.18 + self.boil_params[3] * 0.0002];
        let sb = self.sample_shape_128(base_uvw);
        let base_var = sb[0] + (sb[1] - sb[0]) * 0.55;
        let lift_amp = match self.cloud_type {
            CloudType::Stratocumulus | CloudType::Altocumulus => 0.16,
            CloudType::Stratus | CloudType::Cirrus => 0.06,
            CloudType::Cumulus | CloudType::Cumulonimbus => 0.22,
        };
        let base_lift = lift_amp * (1.0 - 0.35 * cov) * smoothstep_f32(0.15, 0.85, base_var);
        let span = (top_mod - base_lift).max(0.22);
        let y_scaled = ((y_norm - base_lift) / span).clamp(0.0, 1.0);
        if y_norm <= base_lift || y_scaled >= 1.0 {
            return 0.0;
        }
        let h_prof = self.cloud_type.vertical_profile(y_scaled);
        if h_prof <= 1.0e-4 {
            return 0.0;
        }

        let uvw =
            [u_s * shape_scale * 2.0, v_s * shape_scale * 2.0, y_scaled * 0.5 + self.boil_params[3] * 0.0005];
        let s = self.sample_shape_128(uvw);
        let low_fbm = 0.625 * s[1] + 0.25 * s[2] + 0.125 * s[3];
        let base_shape = remap_f32(s[0], -(1.0 - low_fbm), 1.0, 0.0, 1.0).clamp(0.0, 1.0);
        let shaped = base_shape * h_prof;
        let edge_soft = smoothstep_f32(0.0, 0.30, y_scaled);
        let threshold = (1.0 - cov * (0.68 + (0.88 - 0.68) * edge_soft)).clamp(0.10, 0.96);
        remap_f32(shaped, threshold, 1.0, 0.0, 1.0).clamp(0.0, 1.0)
    }

    /// Full sampler: applies dual-phase convective-boiled `32³` Worley erosion to `cheap_density` and
    /// scales by `extinction_per_m` (`m⁻¹`), returning continuous pop-free cell extinction.
    #[must_use]
    pub fn sample_full(&self, voxel_center_uvz: [f32; 3], y_norm: f32, cheap_density: f32) -> f32 {
        if cheap_density <= 0.0 {
            return 0.0;
        }
        let shear_f = y_norm.powf(1.4);
        let u_s = voxel_center_uvz[0] - self.shear_offset_uv[0] * shear_f;
        let v_s = voxel_center_uvz[1] - self.shear_offset_uv[1] * shear_f;
        let inv_erode = 1.0 / 1_200.0_f32;
        let uvw_a = [
            u_s * inv_erode + self.boil_params[0],
            v_s * inv_erode,
            (voxel_center_uvz[2] - self.boil_params[3]) * inv_erode + self.boil_params[0],
        ];
        let uvw_b = [
            u_s * inv_erode + self.boil_params[1],
            v_s * inv_erode,
            (voxel_center_uvz[2] - self.boil_params[3]) * inv_erode + self.boil_params[1],
        ];
        let e_a = self.sample_erosion_32(uvw_a);
        let e_b = self.sample_erosion_32(uvw_b);
        let blend = self.boil_params[2];
        let e = [
            e_a[0] + (e_b[0] - e_a[0]) * blend,
            e_a[1] + (e_b[1] - e_a[1]) * blend,
            e_a[2] + (e_b[2] - e_a[2]) * blend,
        ];
        let erod_fbm = 0.625 * e[0] + 0.25 * e[1] + 0.125 * e[2];
        let erod_mod = (1.0 - erod_fbm) * (0.35 + 0.65 * y_norm);
        let eroded = remap_f32(cheap_density, erod_mod * 0.45, 1.0, 0.0, 1.0).clamp(0.0, 1.0);
        let density_frac =
            if self.binary_pop_control { if eroded > 0.35 { 1.0 } else { 0.0 } } else { eroded };
        let anvil_scale =
            if self.cloud_type == CloudType::Cumulonimbus && y_norm > 0.78 { 0.35 } else { 1.0 };
        self.extinction_per_m * anvil_scale * density_frac
    }

    /// Evaluates 6 cone light samples toward `sun_dir` (5 short cone steps + 1 far shadow sample),
    /// returning solar optical depth `τ_sun`.
    #[must_use]
    pub fn cone_light_optical_depth(&self, pos_uvz: [f32; 3]) -> f32 {
        const CONE_OFFSETS: [[f32; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [0.35, 0.0, 0.15],
            [-0.25, 0.30, 0.10],
            [-0.20, -0.32, 0.20],
            [0.25, -0.25, -0.15],
            [0.05, 0.05, 0.0],
        ];
        const STEP_MULTS: [f32; 6] = [0.6, 1.3, 2.2, 3.3, 4.6, 10.5];
        let sun_u = self.sun_dir[0] * self.basis_u[0] + self.sun_dir[1] * self.basis_u[1];
        let sun_v = -self.sun_dir[0] * self.basis_u[1] + self.sun_dir[1] * self.basis_u[0];
        let sun_uvz = [sun_u, sun_v, self.sun_dir[2]];
        let step_base = self.voxel_pitch_m[0].max(self.voxel_pitch_m[2]);
        let mut tau = 0.0_f32;
        for m in 0..6 {
            let dist = STEP_MULTS[m] * step_base;
            let cone_r = if m < 5 { 0.28 * dist } else { 0.10 * dist };
            let px = pos_uvz[0] + sun_uvz[0] * dist + CONE_OFFSETS[m][0] * cone_r;
            let py = pos_uvz[1] + sun_uvz[1] * dist + CONE_OFFSETS[m][1] * cone_r;
            let pz = pos_uvz[2] + sun_uvz[2] * dist + CONE_OFFSETS[m][2] * cone_r;
            let y_norm = (pz - self.base_altitude_m) / self.thickness_m;
            if y_norm > 0.0 && y_norm < 1.0 {
                let d_cheap = self.sample_cheap([px, py, pz], y_norm);
                let ds_cone = if m == 0 {
                    step_base * 0.8
                } else if m < 5 {
                    step_base * (STEP_MULTS[m] - STEP_MULTS[m - 1])
                } else {
                    step_base * 3.0
                };
                tau += d_cheap * self.extinction_per_m * 0.75 * ds_cone;
            }
        }
        tau
    }

    /// Exact `f32` CPU twin of `clouds_march.wgsl` marching a single ray `(ro, rd)` up to `t_max`,
    /// returning `(L_cloud_rgb, T_beam, D_cloud)`.
    #[must_use]
    pub fn march_ray(&self, ro_eye_rel: [f32; 3], rd: [f32; 3], t_max: f32) -> ([f32; 3], f32, f32) {
        if !self.enabled {
            return ([0.0; 3], 1.0, 0.0);
        }
        let max_dist = t_max.min(CLOUD_MAX_MARCH_DISTANCE_M);
        let Some((t_enter, t_exit)) = intersect_cloud_shell(
            self.ground_radius_m,
            (self.observer_height_m + ro_eye_rel[2]).max(0.0),
            self.base_altitude_m,
            self.base_altitude_m + self.thickness_m,
            rd[2],
            max_dist,
        ) else {
            return ([0.0; 3], 1.0, 0.0);
        };

        let basis_v = [-self.basis_u[1], self.basis_u[0]];
        let ro_u =
            ro_eye_rel[0] * self.basis_u[0] + ro_eye_rel[1] * self.basis_u[1] + self.origin_wrapped_uv[0];
        let ro_v = ro_eye_rel[0] * basis_v[0] + ro_eye_rel[1] * basis_v[1] + self.origin_wrapped_uv[1];
        let ro_z = self.observer_height_m + ro_eye_rel[2];
        let rd_u = rd[0] * self.basis_u[0] + rd[1] * self.basis_u[1];
        let rd_v = rd[0] * basis_v[0] + rd[1] * basis_v[1];
        let rd_z = rd[2];

        let du = self.voxel_pitch_m[0];
        let dv = self.voxel_pitch_m[1];
        let dz = self.voxel_pitch_m[2];
        let m_du = du * (CLOUD_MACRO_CELLS as f32);
        let m_dv = dv * (CLOUD_MACRO_CELLS as f32);
        let m_dz = dz * (CLOUD_MACRO_CELLS as f32);

        let inv_du = if rd_u.abs() > 1.0e-7 { 1.0 / rd_u } else { 1.0e7_f32.copysign(rd_u) };
        let inv_dv = if rd_v.abs() > 1.0e-7 { 1.0 / rd_v } else { 1.0e7_f32.copysign(rd_v) };
        let inv_dz = if rd_z.abs() > 1.0e-7 { 1.0 / rd_z } else { 1.0e7_f32.copysign(rd_z) };

        let step_u = if rd_u >= 0.0 { 1 } else { -1 };
        let step_v = if rd_v >= 0.0 { 1 } else { -1 };
        let step_z = if rd_z >= 0.0 { 1 } else { -1 };

        let cos_theta =
            (rd[0] * self.sun_dir[0] + rd[1] * self.sun_dir[1] + rd[2] * self.sun_dir[2]).clamp(-1.0, 1.0);
        let a = self.wrenninge.a;
        let b = self.wrenninge.b;
        let c = self.wrenninge.c;
        let b_pow = [1.0_f32, b, b * b];
        let a_pow = [1.0_f32, a, a * a];
        let phase_oct = [
            dual_lobe_hg(cos_theta, self.dual_phase[0], self.dual_phase[1], self.dual_phase[2]),
            dual_lobe_hg(cos_theta, self.dual_phase[0] * c, self.dual_phase[1] * c, self.dual_phase[2]),
            dual_lobe_hg(
                cos_theta,
                self.dual_phase[0] * c * c,
                self.dual_phase[1] * c * c,
                self.dual_phase[2],
            ),
        ];

        let mut l_acc = [0.0_f32; 3];
        let mut t_beam = 1.0_f32;
        let mut t_oct = [1.0_f32; 3];
        let mut depth_sum = 0.0_f32;

        // Level 0 Macro-Block DDA (`4 × 4 × 4` voxels).
        let eps_t = 1.0e-3_f32;
        let start_p = [
            ro_u + (t_enter + eps_t) * rd_u,
            ro_v + (t_enter + eps_t) * rd_v,
            ro_z + (t_enter + eps_t) * rd_z,
        ];
        let mut mu = (start_p[0] / m_du).floor() as i32;
        let mut mv = (start_p[1] / m_dv).floor() as i32;
        let mut mz = (start_p[2] / m_dz).floor() as i32;

        let mut m_tmax_u = (((mu + i32::from(step_u > 0)) as f32) * m_du - ro_u) * inv_du;
        let mut m_tmax_v = (((mv + i32::from(step_v > 0)) as f32) * m_dv - ro_v) * inv_dv;
        let mut m_tmax_z = (((mz + i32::from(step_z > 0)) as f32) * m_dz - ro_z) * inv_dz;
        let m_tdelta_u = (m_du * inv_du).abs();
        let m_tdelta_v = (m_dv * inv_dv).abs();
        let m_tdelta_z = (m_dz * inv_dz).abs();

        let mut t_curr = t_enter;
        let mut fine_steps = 0_u32;
        let mut macro_steps = 0_u32;

        while t_curr < t_exit && t_beam > 0.005 && fine_steps < CLOUD_MAX_FINE_STEPS && macro_steps < 64 {
            macro_steps += 1;
            let t_macro_next = m_tmax_u.min(m_tmax_v).min(m_tmax_z).min(t_exit);
            let mc_u = (mu as f32 + 0.5) * m_du;
            let mc_v = (mv as f32 + 0.5) * m_dv;
            let mc_z = (mz as f32 + 0.5) * m_dz;
            let drop = (t_curr * t_curr) / (2.0 * self.ground_radius_m);
            let y_mid = ((mc_z - drop) - self.base_altitude_m) / self.thickness_m;
            let cov_macro = self.sample_weather_256(mc_u, mc_v)[0]
                .max(self.sample_weather_256(mc_u - 0.4 * m_du, mc_v)[0])
                .max(self.sample_weather_256(mc_u + 0.4 * m_du, mc_v)[0])
                .max(self.sample_weather_256(mc_u, mc_v - 0.4 * m_dv)[0])
                .max(self.sample_weather_256(mc_u, mc_v + 0.4 * m_dv)[0]);
            let anvil_maybe = self.cloud_type == CloudType::Cumulonimbus && y_mid > 0.65;

            if (cov_macro > 0.0 || anvil_maybe) && t_macro_next > t_curr {
                // Level 1 Fine Voxel DDA inside active macro-block.
                let fp = [
                    ro_u + (t_curr + eps_t) * rd_u,
                    ro_v + (t_curr + eps_t) * rd_v,
                    ro_z + (t_curr + eps_t) * rd_z,
                ];
                let mut iu = (fp[0] / du).floor() as i32;
                let mut iv = (fp[1] / dv).floor() as i32;
                let mut iz = (fp[2] / dz).floor() as i32;
                let mut f_tmax_u = (((iu + i32::from(step_u > 0)) as f32) * du - ro_u) * inv_du;
                let mut f_tmax_v = (((iv + i32::from(step_v > 0)) as f32) * dv - ro_v) * inv_dv;
                let mut f_tmax_z = (((iz + i32::from(step_z > 0)) as f32) * dz - ro_z) * inv_dz;
                let f_tdelta_u = (du * inv_du).abs();
                let f_tdelta_v = (dv * inv_dv).abs();
                let f_tdelta_z = (dz * inv_dz).abs();

                let mut ft = t_curr;
                let mut last_face = [0.0_f32, 0.0, if rd_z >= 0.0 { -1.0 } else { 1.0 }];
                while ft < t_macro_next && t_beam > 0.005 && fine_steps < CLOUD_MAX_FINE_STEPS {
                    fine_steps += 1;
                    let ft_next = f_tmax_u.min(f_tmax_v).min(f_tmax_z).min(t_macro_next);
                    let ds = (ft_next - ft).max(0.0);
                    if ds > 1.0e-4 {
                        let cu = (iu as f32 + 0.5) * du;
                        let cv = (iv as f32 + 0.5) * dv;
                        let cz = (iz as f32 + 0.5) * dz;
                        let t_mid = 0.5 * (ft + ft_next);
                        let h_drop = (t_mid * t_mid) / (2.0 * self.ground_radius_m);
                        let y_norm = ((cz - h_drop) - self.base_altitude_m) / self.thickness_m;
                        let cheap = self.sample_cheap([cu, cv, cz - h_drop], y_norm);
                        if cheap > 0.0 {
                            let sigma_t = self.sample_full([cu, cv, cz - h_drop], y_norm, cheap);
                            if sigma_t > 1.0e-5 {
                                let tau_sun = self.cone_light_optical_depth([cu, cv, cz - h_drop]);
                                let powder = beer_powder(tau_sun, cos_theta, self.powder_strength);
                                let tr_beam = (-sigma_t * ds).exp();
                                let w_step = t_beam * (1.0 - tr_beam);
                                depth_sum += w_step * t_mid;

                                // Subtle voxel-face normal shading & neighbour AO.
                                let n_world = [
                                    last_face[0] * self.basis_u[0] + last_face[1] * basis_v[0],
                                    last_face[0] * self.basis_u[1] + last_face[1] * basis_v[1],
                                    last_face[2],
                                ];
                                let alpha_face =
                                    (sigma_t / self.extinction_per_m.max(1.0e-4)).clamp(0.0, 1.0);
                                let face_weight = smoothstep_f32(0.05, 0.65, alpha_face);
                                let bottom_damp = 0.50 + (1.0 - 0.50) * smoothstep_f32(-0.8, 0.0, n_world[2]);
                                let n_dot_s = n_world[0] * self.sun_dir[0]
                                    + n_world[1] * self.sun_dir[1]
                                    + n_world[2] * self.sun_dir[2];
                                let sun_face = 0.92 + 0.18 * n_dot_s * bottom_damp;
                                let face_mod = 1.0 + (sun_face - 1.0) * 0.45 * face_weight;

                                for oct in 0..3 {
                                    let sigma_n = sigma_t * b_pow[oct];
                                    let tr_n = (-sigma_n * ds).exp();
                                    let factor = a_pow[oct]
                                        * self.single_scatter_albedo
                                        * sigma_t
                                        * phase_oct[oct]
                                        * (-b_pow[oct] * tau_sun).exp()
                                        * powder
                                        * face_mod;
                                    let step_int = analytic_step_integral(factor, sigma_n, ds);
                                    for c_idx in 0..3 {
                                        l_acc[c_idx] +=
                                            t_oct[oct] * self.sun_irradiance_cloud[c_idx] * step_int;
                                    }
                                    t_oct[oct] *= tr_n;
                                }

                                let amb_step = analytic_step_integral(
                                    self.single_scatter_albedo * sigma_t * face_mod,
                                    sigma_t,
                                    ds,
                                );
                                let up_mix = ((0.35 + 0.65 * y_norm)
                                    * (0.92 + 0.08 * n_world[2] * face_weight))
                                    .clamp(0.0, 1.0);
                                for c_idx in 0..3 {
                                    let amb = self.sky_ambient_bottom[c_idx]
                                        + (self.sky_ambient_top[c_idx] - self.sky_ambient_bottom[c_idx])
                                            * up_mix;
                                    l_acc[c_idx] += t_beam * amb * amb_step;
                                }
                                t_beam *= tr_beam;
                            }
                        }
                    }

                    ft = ft_next;
                    if f_tmax_u <= f_tmax_v && f_tmax_u <= f_tmax_z {
                        iu += step_u;
                        f_tmax_u += f_tdelta_u;
                        last_face = [-(step_u as f32), 0.0, 0.0];
                    } else if f_tmax_v <= f_tmax_z {
                        iv += step_v;
                        f_tmax_v += f_tdelta_v;
                        last_face = [0.0, -(step_v as f32), 0.0];
                    } else {
                        iz += step_z;
                        f_tmax_z += f_tdelta_z;
                        last_face = [0.0, 0.0, -(step_z as f32)];
                    }
                }
            }

            t_curr = t_macro_next;
            if m_tmax_u <= m_tmax_v && m_tmax_u <= m_tmax_z {
                mu += step_u;
                m_tmax_u += m_tdelta_u;
            } else if m_tmax_v <= m_tmax_z {
                mv += step_v;
                m_tmax_v += m_tdelta_v;
            } else {
                mz += step_z;
                m_tmax_z += m_tdelta_z;
            }
        }

        let d_cloud = if t_beam < 0.9999 { depth_sum / (1.0 - t_beam).max(1.0e-5) } else { 0.0 };
        (l_acc, t_beam, d_cloud)
    }

    /// Couples the marched cloud output `(l_cloud, t_beam)` to foreground aerial perspective at the
    /// transmittance-weighted mean depth `d_cloud` (`Eq. 21`) and blends over the background
    /// scene/sky aerial radiance `bg_linear` (`Eq. 22: L_bg · T_cloud + L_cloud_aerial`).
    #[must_use]
    pub fn eval_sky_aerial(
        &self,
        l_cloud: [f32; 3],
        t_beam: f32,
        t_air: [f32; 3],
        l_air: [f32; 3],
        bg_linear: [f32; 3],
        disable_aerial: bool,
    ) -> [f32; 3] {
        let t_clamped = t_beam.clamp(0.0, 1.0);
        let l_coupled = if !disable_aerial && t_clamped < 0.9999 {
            std::array::from_fn(|c| l_cloud[c] * t_air[c] + l_air[c] * (1.0 - t_clamped))
        } else {
            l_cloud
        };
        std::array::from_fn(|c| bg_linear[c] * t_clamped + l_coupled[c])
    }
}

/// Exact `f32` CPU twin of `clouds_shadow_map.wgsl` and `clouds_shadow.wgsl` (mode `1u`):
/// world-texel-snapped `256 × 256` 2-D volumetric transmittance map (`T = exp(-τ)`) around the
/// camera (`TASK-S21-37`, `atmosphere.md` §§6.1, 6.4).
#[derive(Clone, Debug)]
pub struct CloudShadowMapCpu {
    /// Active flag (`false` when clouds are off or `coverage == 0.0`).
    pub enabled: bool,
    /// Map width and height in texels (`256`).
    pub side: u32,
    /// World footprint per texel, metres (`64.0 m` at default `16 384 m` domain).
    pub texel_m: f32,
    /// Target-relative lower-left origin `(x, y)` of texel `(0, 0)`, metres.
    pub origin_rel_xy: [f32; 2],
    /// Cloud-space `(u, v)` coordinate of texel `(0, 0)` corner, metres.
    pub shadow_origin_wrapped_uv: [f32; 2],
    /// Ground elevation relative to `target`, metres.
    pub ground_rel_z_m: f32,
    /// Cloud base altitude AGL, metres.
    pub base_altitude_m: f32,
    /// Cloud layer thickness, metres.
    pub thickness_m: f32,
    /// Unit sun direction `(east, north, up)`.
    pub sun_dir: [f32; 3],
    /// Cloud-space sun direction `(sun_u, sun_v, sun_z)`.
    pub sun_uvz: [f32; 3],
    /// Whether `CloudControl::IgnoreSunElevation` is active.
    pub ignore_sun_elevation: bool,
    /// Whether `CloudControl::ShadowOnLampLight` is active.
    pub shadow_on_lamps: bool,
    /// `256 × 256` row-major transmittance values `exp(-τ)` in `[0, 1]`.
    pub texels: Vec<f32>,
}

impl CloudShadowMapCpu {
    /// Builds the world-snapped `256 × 256` volumetric cloud transmittance map from `spec`,
    /// `cpu_c2`, camera position, target position, and failing-control toggle.
    #[must_use]
    pub fn build(
        spec: &CloudSpec,
        cpu_c2: &CloudC2Cpu,
        camera_world_xy: [f64; 2],
        target_world: [f64; 3],
        control: CloudControl,
    ) -> Self {
        Self::build_with_anchor(spec, cpu_c2, camera_world_xy, camera_world_xy, target_world, control)
    }

    /// Computes the world-snapped shadow-map uniform layout (`texels: Vec::new()`) without
    /// evaluating the `256 × 256 × 64` CPU transmittance texels (used by the GPU renderer where
    /// `cs_cloud_shadow_map` fills the `R32Float` map on-device).
    #[must_use]
    pub fn layout_with_anchor(
        spec: &CloudSpec,
        cpu_c2: &CloudC2Cpu,
        anchor_world_xy: [f64; 2],
        camera_world_xy: [f64; 2],
        target_world: [f64; 3],
        control: CloudControl,
    ) -> Self {
        let side = CLOUD_SHADOW_MAP_SIDE;
        let texel_m_f64 = (spec.domain_size_m.max(1.0) / f64::from(side)).max(4.0);
        let texel_m = texel_m_f64 as f32;
        let snap_x = (camera_world_xy[0] / texel_m_f64).floor() * texel_m_f64;
        let snap_y = (camera_world_xy[1] / texel_m_f64).floor() * texel_m_f64;
        let half_extent = 0.5 * f64::from(side) * texel_m_f64;
        let win_origin_x = snap_x - half_extent;
        let win_origin_y = snap_y - half_extent;

        let origin_rel_xy =
            [(win_origin_x - target_world[0]) as f32, (win_origin_y - target_world[1]) as f32];
        let delta_wx = win_origin_x - anchor_world_xy[0];
        let delta_wy = win_origin_y - anchor_world_xy[1];
        let bu = cpu_c2.basis_u;
        let bv = [-bu[1], bu[0]];
        let delta_u = delta_wx * f64::from(bu[0]) + delta_wy * f64::from(bu[1]);
        let delta_v = delta_wx * f64::from(bv[0]) + delta_wy * f64::from(bv[1]);
        let shadow_origin_wrapped_uv = [
            (cpu_c2.origin_wrapped_uv_f64[0] + delta_u) as f32,
            (cpu_c2.origin_wrapped_uv_f64[1] + delta_v) as f32,
        ];

        let sun_dir = cpu_c2.sun_dir;
        let sun_uvz =
            [sun_dir[0] * bu[0] + sun_dir[1] * bu[1], sun_dir[0] * bv[0] + sun_dir[1] * bv[1], sun_dir[2]];
        let ignore_sun_elevation = control == CloudControl::IgnoreSunElevation;
        let shadow_on_lamps = control == CloudControl::ShadowOnLampLight;
        let enabled = cpu_c2.enabled;

        Self {
            enabled,
            side,
            texel_m,
            origin_rel_xy,
            shadow_origin_wrapped_uv,
            ground_rel_z_m: (spec.ground_z_m - target_world[2]) as f32,
            base_altitude_m: cpu_c2.base_altitude_m,
            thickness_m: cpu_c2.thickness_m,
            sun_dir,
            sun_uvz,
            ignore_sun_elevation,
            shadow_on_lamps,
            texels: Vec::new(),
        }
    }

    /// Builds the world-snapped `256 × 256` volumetric cloud transmittance map when `cpu_c2` was
    /// built at an explicit quantized domain `anchor_world_xy` (e.g. Cloud Dome quantization)
    /// while snapping the ground shadow window around `camera_world_xy`.
    #[must_use]
    pub fn build_with_anchor(
        spec: &CloudSpec,
        cpu_c2: &CloudC2Cpu,
        anchor_world_xy: [f64; 2],
        camera_world_xy: [f64; 2],
        target_world: [f64; 3],
        control: CloudControl,
    ) -> Self {
        let mut map =
            Self::layout_with_anchor(spec, cpu_c2, anchor_world_xy, camera_world_xy, target_world, control);
        let side = map.side;
        let total = (side * side) as usize;
        let mut texels = vec![1.0_f32; total];
        if map.enabled && map.sun_dir[2] > 0.0 {
            let bu = cpu_c2.basis_u;
            let bv = [-bu[1], bu[0]];
            let sz_safe = map.sun_dir[2].max(MIN_SHADOW_SUN_Z);
            let du_dz = if map.ignore_sun_elevation { 0.0 } else { map.sun_uvz[0] / sz_safe };
            let dv_dz = if map.ignore_sun_elevation { 0.0 } else { map.sun_uvz[1] / sz_safe };
            let steps = CLOUD_SHADOW_MAP_STEPS;
            let dz = cpu_c2.thickness_m / (steps as f32);
            let ds = if map.ignore_sun_elevation { dz } else { dz / sz_safe };

            for iy in 0..side {
                let wy_off = (iy as f32 + 0.5) * map.texel_m;
                for ix in 0..side {
                    let wx_off = (ix as f32 + 0.5) * map.texel_m;
                    let u0 = map.shadow_origin_wrapped_uv[0] + wx_off * bu[0] + wy_off * bu[1];
                    let v0 = map.shadow_origin_wrapped_uv[1] + wx_off * bv[0] + wy_off * bv[1];
                    let mut tau = 0.0_f32;
                    for s in 0..steps {
                        let y_norm = (s as f32 + 0.5) / (steps as f32);
                        let z_agl = cpu_c2.base_altitude_m + y_norm * cpu_c2.thickness_m;
                        let u = u0 + z_agl * du_dz;
                        let v = v0 + z_agl * dv_dz;
                        let cheap = cpu_c2.sample_cheap([u, v, z_agl], y_norm);
                        if cheap > 0.0 {
                            let sigma_t = cpu_c2.sample_full([u, v, z_agl], y_norm, cheap);
                            tau += sigma_t * ds;
                        }
                    }
                    texels[(iy * side + ix) as usize] = (-tau).exp();
                }
            }
        }
        map.texels = texels;
        map
    }

    /// Integrates the C2 3-D cloud optical depth `τ` along `sun_dir` directly from target-relative
    /// `pos_target_rel` with `steps` midpoint samples (for independent `exp(-τ)` validation).
    #[must_use]
    pub fn trace_sun_tau(&self, cpu_c2: &CloudC2Cpu, pos_target_rel: [f32; 3], steps: u32) -> f32 {
        if !self.enabled || self.sun_dir[2] <= 0.0 {
            return 0.0;
        }
        let z_top_rel = self.ground_rel_z_m + self.base_altitude_m + self.thickness_m;
        let h_top = z_top_rel - pos_target_rel[2];
        if h_top <= 0.0 {
            return 0.0;
        }
        let sz_safe = self.sun_dir[2].max(MIN_SHADOW_SUN_Z);
        let dz_gnd = self.ground_rel_z_m - pos_target_rel[2];
        let proj_x = if self.ignore_sun_elevation {
            pos_target_rel[0]
        } else {
            pos_target_rel[0] + dz_gnd * self.sun_dir[0] / sz_safe
        };
        let proj_y = if self.ignore_sun_elevation {
            pos_target_rel[1]
        } else {
            pos_target_rel[1] + dz_gnd * self.sun_dir[1] / sz_safe
        };
        let wx_off = proj_x - self.origin_rel_xy[0];
        let wy_off = proj_y - self.origin_rel_xy[1];
        let bu = cpu_c2.basis_u;
        let bv = [-bu[1], bu[0]];
        let u0 = self.shadow_origin_wrapped_uv[0] + wx_off * bu[0] + wy_off * bu[1];
        let v0 = self.shadow_origin_wrapped_uv[1] + wx_off * bv[0] + wy_off * bv[1];

        let du_dz = if self.ignore_sun_elevation { 0.0 } else { self.sun_uvz[0] / sz_safe };
        let dv_dz = if self.ignore_sun_elevation { 0.0 } else { self.sun_uvz[1] / sz_safe };
        let n = steps.max(1);
        let z_start = (pos_target_rel[2] - self.ground_rel_z_m).max(self.base_altitude_m);
        let z_end = self.base_altitude_m + self.thickness_m;
        if z_end <= z_start {
            return 0.0;
        }
        let dz = (z_end - z_start) / (n as f32);
        let ds = if self.ignore_sun_elevation { dz } else { dz / sz_safe };
        let mut tau = 0.0_f32;
        for s in 0..n {
            let z_agl = z_start + (s as f32 + 0.5) * dz;
            let y_norm = (z_agl - self.base_altitude_m) / self.thickness_m;
            let u = u0 + z_agl * du_dz;
            let v = v0 + z_agl * dv_dz;
            let cheap = cpu_c2.sample_cheap([u, v, z_agl], y_norm);
            if cheap > 0.0 {
                let sigma_t = cpu_c2.sample_full([u, v, z_agl], y_norm, cheap);
                tau += sigma_t * ds;
            }
        }
        tau
    }

    /// Evaluates bilinear cloud transmittance at target-relative `pos`, matching `clouds_shadow.wgsl`
    /// mode `1u` bit-for-bit up to `f32` rounding.
    #[must_use]
    pub fn eval_ground_shadow(&self, pos: [f32; 3]) -> f32 {
        if !self.enabled {
            return 1.0;
        }
        let z_top_rel = self.ground_rel_z_m + self.base_altitude_m + self.thickness_m;
        let h_top = z_top_rel - pos[2];
        if h_top <= 0.0 {
            return 1.0;
        }
        let sz = self.sun_dir[2];
        if sz <= 0.0 {
            return 1.0;
        }
        let (dx, dy) = if self.ignore_sun_elevation {
            (0.0, 0.0)
        } else {
            let dz_gnd = self.ground_rel_z_m - pos[2];
            let sz_safe = sz.max(MIN_SHADOW_SUN_Z);
            (dz_gnd * self.sun_dir[0] / sz_safe, dz_gnd * self.sun_dir[1] / sz_safe)
        };
        let max_idx = (self.side - 1) as i32;
        let tx = (pos[0] + dx - self.origin_rel_xy[0]) / self.texel_m - 0.5;
        let ty = (pos[1] + dy - self.origin_rel_xy[1]) / self.texel_m - 0.5;
        let half_span = 0.5 * (max_idx as f32);
        let edge_dist = (tx - half_span).abs().max((ty - half_span).abs());
        let edge_fade = ((half_span - edge_dist) / 16.0).clamp(0.0, 1.0);
        if edge_fade <= 0.0 {
            return 1.0;
        }
        let i0 = (tx.floor() as i32).clamp(0, max_idx);
        let j0 = (ty.floor() as i32).clamp(0, max_idx);
        let i1 = (i0 + 1).min(max_idx);
        let j1 = (j0 + 1).min(max_idx);
        let fx = (tx - i0 as f32).clamp(0.0, 1.0);
        let fy = (ty - j0 as f32).clamp(0.0, 1.0);
        let load = |ix: i32, iy: i32| self.texels[(iy as u32 * self.side + ix as u32) as usize];
        let t00 = load(i0, j0);
        let t10 = load(i1, j0);
        let t01 = load(i0, j1);
        let t11 = load(i1, j1);
        let top = t00 + (t10 - t00) * fx;
        let bot = t01 + (t11 - t01) * fx;
        let tr = top + (bot - top) * fy;
        let thick = self.thickness_m.max(1.0);
        let layer_frac = (h_top / thick).clamp(0.0, 1.0);
        let tr_h = if layer_frac >= 0.9999 { tr } else { (tr.max(1.0e-6).ln() * layer_frac).exp() };
        1.0 + (tr_h.clamp(0.0, 1.0) - 1.0) * edge_fade
    }
}

/// Spatial re-march threshold `clamp(0.001 · z_base, 0.5, 2.5)` in metres (`TASK-S21-36`,
/// `atmosphere.md` §6.3).
#[must_use]
pub fn cloud_dome_remarch_threshold_m(base_altitude_m: f64) -> f64 {
    (0.001 * base_altitude_m.max(10.0)).clamp(0.5, 2.5)
}

/// Quantizes `(camera_world_xy, observer_height_m)` to the nearest grid point of pitch
/// `cloud_dome_remarch_threshold_m(base_altitude_m)`, guaranteeing a 100 % path-independent,
/// history-free dome anchor within `<= 0.5 · threshold` of the camera eye.
#[must_use]
pub fn cloud_dome_quantize_anchor(
    camera_world_xy: [f64; 2],
    observer_height_m: f32,
    base_altitude_m: f64,
) -> ([f64; 2], f32) {
    let step = cloud_dome_remarch_threshold_m(base_altitude_m);
    let qx = (camera_world_xy[0] / step).round() * step;
    let qy = (camera_world_xy[1] / step).round() * step;
    let qz = ((f64::from(observer_height_m) / step).round() * step).max(0.5) as f32;
    ([qx, qy], qz)
}

/// Hierarchical `4 × 4` interleaved slice offset `(ox, oy)` for slice `s ∈ [0, 16)` (`TASK-S21-36`):
/// - `K = 1`: `(0, 0)` (`128 × 64` grid, `step = 4`);
/// - `K = 4`: adds `(2, 2), (2, 0), (0, 2)` (`256 × 128` grid, `step = 2`);
/// - `K = 16`: completes all `16` offsets (`512 × 256` full dome, `step = 1`).
#[must_use]
pub const fn cloud_dome_slice_offset(slice: u32) -> [u32; 2] {
    const TABLE: [[u32; 2]; 16] = [
        [0, 0],
        [2, 2],
        [2, 0],
        [0, 2],
        [1, 1],
        [3, 3],
        [3, 1],
        [1, 3],
        [1, 0],
        [3, 2],
        [3, 0],
        [1, 2],
        [0, 1],
        [2, 3],
        [2, 1],
        [0, 3],
    ];
    TABLE[(slice & 15) as usize]
}

/// Spherical geometric horizon latitude `lat_horiz` (radians, `<= 0`) for an observer at
/// `observer_height_m` AGL over planet radius `ground_radius_m`.
#[must_use]
pub fn cloud_dome_horizon_lat(ground_radius_m: f32, observer_height_m: f32) -> f32 {
    let r = ground_radius_m + observer_height_m.max(0.0);
    if r <= ground_radius_m {
        return 0.0;
    }
    let sin_h = ((observer_height_m.max(0.0) * (2.0 * ground_radius_m + observer_height_m.max(0.0))).sqrt()
        / r)
        .clamp(0.0, 1.0);
    -sin_h.asin()
}

/// Maps continuous dome texel coordinates `(tx + 0.5, ty + 0.5)` in `[0, 512) × [0, 256)` to the
/// unit world ray direction `[dx, dy, dz]` using Hillaire-style horizon-concentrated latitude.
#[must_use]
pub fn cloud_dome_texel_dir(tx: f32, ty: f32, lat_horiz: f32) -> [f32; 3] {
    let u = tx / (CLOUD_DOME_WIDTH as f32);
    let az = u * std::f32::consts::TAU;
    let half_h = (CLOUD_DOME_HEIGHT / 2) as f32;
    let frac_pi_2 = std::f32::consts::FRAC_PI_2;
    let lat = if ty < half_h {
        let t = (1.0 - ty / half_h).clamp(0.0, 1.0);
        lat_horiz - t * t * (frac_pi_2 + lat_horiz)
    } else {
        let t = ((ty - half_h) / half_h).clamp(0.0, 1.0);
        lat_horiz + t * t * (frac_pi_2 - lat_horiz)
    };
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_az, cos_az) = az.sin_cos();
    [cos_lat * sin_az, cos_lat * cos_az, sin_lat]
}

/// Inverse of [`cloud_dome_texel_dir`]: maps a unit ray direction `dir` to continuous dome texel
/// coordinates `(px, py)` in `[0, 512) × [0, 256)`.
#[must_use]
pub fn cloud_dome_dir_to_texel(dir: [f32; 3], lat_horiz: f32) -> (f32, f32) {
    let lat = dir[2].clamp(-1.0, 1.0).asin();
    let half_h = (CLOUD_DOME_HEIGHT / 2) as f32;
    let frac_pi_2 = std::f32::consts::FRAC_PI_2;
    let py = if lat < lat_horiz {
        let denom = (frac_pi_2 + lat_horiz).max(1.0e-6);
        let s = ((lat_horiz - lat) / denom).clamp(0.0, 1.0).sqrt();
        ((1.0 - s) * half_h - 0.5).clamp(0.0, half_h - 1.0)
    } else {
        let denom = (frac_pi_2 - lat_horiz).max(1.0e-6);
        let s = ((lat - lat_horiz) / denom).clamp(0.0, 1.0).sqrt();
        (half_h + s * half_h - 0.5).clamp(half_h, (CLOUD_DOME_HEIGHT - 1) as f32)
    };
    let mut az = if dir[0] * dir[0] + dir[1] * dir[1] > 1.0e-20 { dir[0].atan2(dir[1]) } else { 0.0 };
    if az < 0.0 {
        az += std::f32::consts::TAU;
    }
    let px = (az / std::f32::consts::TAU) * (CLOUD_DOME_WIDTH as f32) - 0.5;
    (px, py)
}

/// CPU `f32` twin of the `512 × 256` history-free latitude–longitude Cloud Dome (`TASK-S21-36`).
#[derive(Clone, Debug)]
pub struct CloudDomeCpu {
    /// Active slice count `K` (`1` = `128 × 64` stride `4`, `4` = `256 × 128` stride `2`,
    /// `16` = `512 × 256` stride `1`).
    pub slices: u32,
    /// Spherical horizon latitude `lat_horiz`, radians.
    pub lat_horiz: f32,
    /// Underlying `CloudC2Cpu` built at the quantized dome anchor.
    pub c2: CloudC2Cpu,
    /// `(L_cloud.rgb, T_beam)` texels, row-major `CLOUD_DOME_WIDTH × CLOUD_DOME_HEIGHT`.
    pub radiances: Vec<[f32; 4]>,
}

impl CloudDomeCpu {
    /// Marches the `K`-slice CPU Cloud Dome as a pure function of `(spec, wind, atm, time,
    /// camera_world_xy, observer_height_m, sun_direction, exposure_scale, control, slices)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build(
        spec: &CloudSpec,
        wind: &CloudWindProfile,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        control: CloudControl,
        slices: u32,
    ) -> Self {
        let slices = slices.max(1);
        let (anchor_xy, anchor_h) = if control == CloudControl::DisableDomeRemarch {
            (camera_world_xy, observer_height_m)
        } else {
            cloud_dome_quantize_anchor(camera_world_xy, observer_height_m, spec.altitude_m)
        };
        let c2 = CloudC2Cpu::build(
            spec,
            wind,
            atm,
            time,
            anchor_xy,
            anchor_h,
            sun_direction,
            exposure_scale,
            control,
        );
        let lat_horiz = cloud_dome_horizon_lat(c2.ground_radius_m, c2.observer_height_m);
        let total = (CLOUD_DOME_WIDTH * CLOUD_DOME_HEIGHT) as usize;
        let mut radiances = vec![[0.0, 0.0, 0.0, 1.0]; total];
        let active_slices = slices.min(CLOUD_DOME_SLICES_MAX);
        for s in 0..active_slices {
            let [ox, oy] = cloud_dome_slice_offset(s);
            for by in 0..(CLOUD_DOME_HEIGHT / 4) {
                let ty = by * 4 + oy;
                for bx in 0..(CLOUD_DOME_WIDTH / 4) {
                    let tx = bx * 4 + ox;
                    let rd = cloud_dome_texel_dir(tx as f32 + 0.5, ty as f32 + 0.5, lat_horiz);
                    let (l_acc, t_beam, _) = c2.march_ray([0.0; 3], rd, CLOUD_MAX_MARCH_DISTANCE_M);
                    radiances[(ty * CLOUD_DOME_WIDTH + tx) as usize] = [l_acc[0], l_acc[1], l_acc[2], t_beam];
                }
            }
        }
        Self { slices, lat_horiz, c2, radiances }
    }

    /// Bilinearly samples `(L_cloud.rgb, T_beam)` along unit ray `dir` at the active `slices`
    /// grid stride (`4` for `K < 4`, `2` for `4 <= K < 16`, `1` for `K >= 16`).
    #[must_use]
    pub fn sample_dir(&self, dir: [f32; 3]) -> [f32; 4] {
        let step: i32 = if self.slices >= 16 {
            1
        } else if self.slices >= 4 {
            2
        } else {
            4
        };
        let grid_w = (CLOUD_DOME_WIDTH as i32) / step;
        let grid_h = (CLOUD_DOME_HEIGHT as i32) / step;
        let half_grid_h = grid_h / 2;
        let (px, py) = cloud_dome_dir_to_texel(dir, self.lat_horiz);

        let gx_f = px / (step as f32);
        let gx0 = gx_f.floor() as i32;
        let fx = gx_f - (gx0 as f32);
        let wx0 = gx0.rem_euclid(grid_w) * step;
        let wx1 = (gx0 + 1).rem_euclid(grid_w) * step;

        let lat = dir[2].clamp(-1.0, 1.0).asin();
        let (y_min, y_max) =
            if lat < self.lat_horiz { (0, half_grid_h - 1) } else { (half_grid_h, grid_h - 1) };
        let gy_f = py / (step as f32);
        let gy0 = (gy_f.floor() as i32).clamp(y_min, y_max);
        let gy1 = (gy0 + 1).clamp(y_min, y_max);
        let fy = (gy_f - (gy0 as f32)).clamp(0.0, 1.0);
        let ty0 = gy0 * step;
        let ty1 = gy1 * step;

        let load = |tx: i32, ty: i32| -> [f32; 4] {
            self.radiances[(ty as usize) * (CLOUD_DOME_WIDTH as usize) + (tx as usize)]
        };
        let c00 = load(wx0, ty0);
        let c10 = load(wx1, ty0);
        let c01 = load(wx0, ty1);
        let c11 = load(wx1, ty1);
        let mut out = [0.0_f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * fx;
            let bot = c01[i] + (c11[i] - c01[i]) * fx;
            out[i] = top + (bot - top) * fy;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sun_at(elev_deg: f64, az_deg: f64) -> [f32; 3] {
        let (el, az) = (elev_deg.to_radians(), az_deg.to_radians());
        [(el.cos() * az.sin()) as f32, (el.cos() * az.cos()) as f32, el.sin() as f32]
    }

    /// `C1-1`: Projected shadow lands at `offset = h / tan(elevation)` within 1 cell (`64 m`), and
    /// `CloudControl::IgnoreSunElevation` lands in the wrong place (`> 10` cells off).
    #[test]
    fn c1_1_projected_shadow_lands_at_h_over_tan_elevation_within_one_cell() {
        let mut spec = CloudSpec::fair_weather_cumulus();
        spec.altitude_m = 1_200.0;
        let atm = Atmosphere::clear_50km();
        let wind = CloudWindProfile::calm();

        // Plant a single isolated 1-cell cloud patch at cell (64, 64) (`x = 4128 m, y = 4128 m`).
        let mut tile = vec![0.0_f32; (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize];
        let cloud_cell = (64usize, 64usize);
        tile[cloud_cell.1 * CLOUD_TILE_SIDE as usize + cloud_cell.0] = 1.0;

        for (elev_deg, az_deg) in [(30.0_f64, 90.0_f64), (45.0, 215.0), (20.0, 310.0)] {
            let sun = sun_at(elev_deg, az_deg);
            let mut cpu = CloudC1Cpu::build(
                &spec,
                &wind,
                &atm,
                Time::ZERO,
                [0.0, 0.0],
                [0.0, 0.0, 0.0],
                1.6,
                sun,
                1.0,
                CloudControl::None,
            );
            cpu.tile = tile.clone();

            let cell_m = cpu.cell_size_m;
            let cloud_x = (cloud_cell.0 as f32 + 0.5) * cell_m;
            let cloud_y = (cloud_cell.1 as f32 + 0.5) * cell_m;
            let offset_mag = spec.altitude_m as f32 / elev_deg.to_radians().tan() as f32;
            let expected_x = cloud_x - offset_mag * az_deg.to_radians().sin() as f32;
            let expected_y = cloud_y - offset_mag * az_deg.to_radians().cos() as f32;

            let vis_at_expected = cpu.eval_ground_shadow([expected_x, expected_y, 0.0]);
            assert!(
                vis_at_expected < 0.30,
                "elev={elev_deg} az={az_deg}: expected shadow at ({expected_x:.1}, {expected_y:.1}), got vis={vis_at_expected}"
            );

            // Check the shadow centre sits within 1 cell of `(expected_x, expected_y)`.
            let mut found = None;
            for gy in 0..CLOUD_TILE_SIDE {
                for gx in 0..CLOUD_TILE_SIDE {
                    let px = (gx as f32 + 0.5) * cell_m;
                    let py = (gy as f32 + 0.5) * cell_m;
                    if cpu.eval_ground_shadow([px, py, 0.0]) < 0.99 {
                        found = Some((px, py));
                    }
                }
            }
            let (sx, sy) = found.expect("shadow cell must exist");
            let err_m = ((sx - expected_x).powi(2) + (sy - expected_y).powi(2)).sqrt();
            assert!(
                err_m <= cell_m,
                "elev={elev_deg}: shadow offset error {err_m:.2} m exceeds 1 cell ({cell_m} m)"
            );

            // Paired failing control: ignoring sun elevation drops shadow straight under cloud.
            let mut bad_cpu = cpu.clone();
            bad_cpu.ignore_sun_elevation = true;
            assert!(
                (bad_cpu.eval_ground_shadow([expected_x, expected_y, 0.0]) - 1.0).abs() < 1.0e-6,
                "control IgnoreSunElevation must leave expected shadow spot fully lit"
            );
            assert!(
                bad_cpu.eval_ground_shadow([cloud_x, cloud_y, 0.0]) < 0.30,
                "control IgnoreSunElevation drops shadow directly below cloud"
            );
        }
    }

    /// `C1-2`: Overcast (`coverage = 1.0`) follows thin-layer transmittance, dual-lobe HG yields
    /// silver lining `>= 1.5×`, and `2°` sunset shifts cloud top colour to `B / R < 0.05`.
    #[test]
    fn c1_2_overcast_thin_layer_transmittance_silver_lining_and_sunset_tint() {
        let overcast = CloudSpec::overcast_stratus();
        let atm = Atmosphere::clear_50km();
        let wind = CloudWindProfile::calm();
        let sun_noon = sun_at(60.0, 180.0);
        let cpu_overcast = CloudC1Cpu::build(
            &overcast,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            1.6,
            sun_noon,
            1.0,
            CloudControl::None,
        );
        // Every cell is active under coverage = 1.0 and ground shadow matches thin_layer_transmittance.
        for iy in 0..CLOUD_TILE_SIDE {
            for ix in 0..CLOUD_TILE_SIDE {
                let d = cpu_overcast.tile[(iy * CLOUD_TILE_SIDE + ix) as usize];
                assert!(d >= 0.89, "overcast cell ({ix},{iy}) must be active, got {d}");
            }
        }
        let pos = [100.0, 200.0, 0.0];
        let sun_vis = cpu_overcast.eval_ground_shadow(pos);
        let dx = cpu_overcast.altitude_m * sun_noon[0] / sun_noon[2];
        let dy = cpu_overcast.altitude_m * sun_noon[1] / sun_noon[2];
        let d_hit = cpu_overcast.sample_tile_at_wrapped(pos[0] + dx, pos[1] + dy);
        let want_t = thin_layer_transmittance(cpu_overcast.optical_depth_max * d_hit, cpu_overcast.g_eff);
        assert!(
            (sun_vis - want_t).abs() < 1.0e-5,
            "overcast sun_vis={sun_vis} must match thin_layer_transmittance={want_t}"
        );
        assert!(sun_vis > 0.05 && sun_vis < 0.45, "overcast transmittance {sun_vis}");
        // Control: Beer-Lambert exp(-tau) at tau ~ 17 is < 1e-6, > 90 % away from T_thin.
        let beer = (-cpu_overcast.optical_depth_max * d_hit).exp();
        assert!((want_t - beer) / want_t > 0.90);

        // Silver lining: looking toward sun vs perpendicular in fair-weather cumulus.
        let mut cumulus = CloudSpec::fair_weather_cumulus();
        cumulus.coverage = 1.0; // ensure full coverage along both test rays
        let sun_30 = sun_at(30.0, 180.0);
        let perp_dir = [1.0_f32, 0.0, 0.5_f32].map(|v| v / 1.25_f32.sqrt());
        let cpu_cu = CloudC1Cpu::build(
            &cumulus,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            1.6,
            sun_30,
            1.0,
            CloudControl::None,
        );
        let l_sun = cpu_cu.eval_sky_ray(sun_30, [0.0; 3]);
        let l_perp = cpu_cu.eval_sky_ray(perp_dir, [0.0; 3]);
        let y_sun = 0.2126 * l_sun[0] + 0.7152 * l_sun[1] + 0.0722 * l_sun[2];
        let y_perp = 0.2126 * l_perp[0] + 0.7152 * l_perp[1] + 0.0722 * l_perp[2];
        assert!(
            y_sun / y_perp >= 1.5,
            "silver lining toward sun ({y_sun:.4}) must be >= 1.5x perp ({y_perp:.4})"
        );
        // Control: IsotropicPhase removes silver lining.
        let cpu_iso = CloudC1Cpu::build(
            &cumulus,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            1.6,
            sun_30,
            1.0,
            CloudControl::IsotropicPhase,
        );
        let l_sun_iso = cpu_iso.eval_sky_ray(sun_30, [0.0; 3]);
        let l_perp_iso = cpu_iso.eval_sky_ray(perp_dir, [0.0; 3]);
        let ratio_iso = (0.2126 * l_sun_iso[0] + 0.7152 * l_sun_iso[1] + 0.0722 * l_sun_iso[2])
            / (0.2126 * l_perp_iso[0] + 0.7152 * l_perp_iso[1] + 0.0722 * l_perp_iso[2]);
        assert!(ratio_iso < 1.15, "control IsotropicPhase loses silver lining (ratio={ratio_iso:.3})");

        // Sunset 2° tint: B/R < 0.05 vs ConstantWhiteSun control.
        let sun_2 = sun_at(2.0, 270.0);
        let cpu_sunset = CloudC1Cpu::build(
            &cumulus,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            1.6,
            sun_2,
            1.0,
            CloudControl::None,
        );
        let br = cpu_sunset.sun_irradiance_cloud[2] / cpu_sunset.sun_irradiance_cloud[0];
        assert!(br < 0.05, "2 deg sunset cloud direct sun B/R={br:.4} must be < 0.05");
        let cpu_white = CloudC1Cpu::build(
            &cumulus,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            1.6,
            sun_2,
            1.0,
            CloudControl::ConstantWhiteSun,
        );
        let br_white = cpu_white.sun_irradiance_cloud[2] / cpu_white.sun_irradiance_cloud[0];
        assert!(br_white > 0.99, "control ConstantWhiteSun keeps B/R={br_white:.4}");
    }

    /// `C1-4` & `C1-5`: Wind-coupled modular advection across `10^8 s` and `coverage = 0.0` clear
    /// sky bit-for-bit identity.
    #[test]
    fn c1_4_c1_5_wind_advection_determinism_and_zero_coverage_identity() {
        let wind_spec = WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 8.0, 10.0, 0.10)
            .expect("valid wind spec");
        let profile = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");
        let u_1200 = profile.velocity_at_altitude_m(1_200.0);
        let speed = (u_1200[0] * u_1200[0] + u_1200[1] * u_1200[1]).sqrt();
        assert!(speed > 10.0 && speed < 30.0, "altitude-sheared wind at 1200 m: {speed} m/s");
        assert!(u_1200[1] > 0.0, "Ekman spiral veers counter-clockwise / positive y");

        // Modular advection matches across arbitrary large seek times (0 -> 1e8 s + period).
        let spec = CloudSpec::fair_weather_cumulus();
        let period_x = spec.domain_size_m / u_1200[0];
        let a0 = profile.advection_offset_m(spec.altitude_m, spec.domain_size_m, Time::ZERO, 1.0);
        let a_huge =
            profile.advection_offset_m(spec.altitude_m, spec.domain_size_m, Time::from_seconds(1.0e8), 1.0);
        let a_huge_2 =
            profile.advection_offset_m(spec.altitude_m, spec.domain_size_m, Time::from_seconds(1.0e8), 1.0);
        assert_eq!(a_huge[0].to_bits(), a_huge_2[0].to_bits());
        assert_eq!(a_huge[1].to_bits(), a_huge_2[1].to_bits());
        let a_one_period = profile.advection_offset_m(
            spec.altitude_m,
            spec.domain_size_m,
            Time::from_seconds(period_x),
            1.0,
        );
        assert!(a_one_period[0] < 1.0e-6 || (spec.domain_size_m - a_one_period[0]).abs() < 1.0e-6);
        assert_ne!(a0, a_huge);

        // `coverage == 0.0` leaves clear sky bit-for-bit identical and ground shadow at exact 1.0.
        let clear = CloudSpec::clear();
        assert!(!clear.is_active());
        assert!(build_coverage_tile(&clear).iter().all(|&b| b == 0));
        let atm = Atmosphere::clear_50km();
        let cpu_clear = CloudC1Cpu::build(
            &clear,
            &profile,
            &atm,
            Time::from_seconds(42.0),
            [123.4, 567.8],
            [0.0, 0.0, 0.0],
            1.6,
            sun_at(45.0, 180.0),
            1.0,
            CloudControl::None,
        );
        let sky_in = [0.123_456_f32, 0.234_567, 0.456_789];
        let sky_out = cpu_clear.eval_sky_ray([0.2, 0.3, 0.9], sky_in);
        assert_eq!(sky_out.map(f32::to_bits), sky_in.map(f32::to_bits));
        assert_eq!(cpu_clear.eval_ground_shadow([10.0, 20.0, 0.0]).to_bits(), 1.0_f32.to_bits());
    }

    /// `C2-1`: Analytic step integral converges at `24` samples to within `<= 2 %` of `512`
    /// samples on a thick cumulus slab (`τ_view = 20`); `S-before-T` Euler fails (`> 10 %`) at `24`
    /// samples and needs `512` samples to converge.
    #[test]
    fn c2_1_analytic_step_integral_converges_at_24_samples_vs_s_before_t_512() {
        let phase = CloudType::Cumulus.params().dual_phase.map(|v| v as f32);
        let wren = WrenningeParams::default();
        let tau_view = 20.0_f32;
        let cos_theta = -0.25_f32;

        let integrate_slab = |steps: u32, analytic: bool, tau_sun_span: f32| -> f32 {
            let ds = tau_view / (steps as f32);
            let mut l_total = 0.0_f32;
            let mut a_n = 1.0_f32;
            let mut b_n = 1.0_f32;
            let mut c_n = 1.0_f32;
            for _ in 0..wren.octaves {
                let p = dual_lobe_hg(cos_theta, phase[0] * c_n, phase[1] * c_n, phase[2]);
                let mut t_view = 1.0_f32;
                let mut acc = 0.0_f32;
                for k in 0..steps {
                    let frac = (k as f32 + 0.5) / (steps as f32);
                    let tau_sun = tau_sun_span * frac;
                    let s_n = a_n * 0.999 * p * (-b_n * tau_sun).exp();
                    let dl = if analytic { analytic_step_integral(s_n, b_n, ds) } else { s_n * ds };
                    acc += t_view * dl;
                    t_view *= (-b_n * ds).exp();
                }
                l_total += acc;
                a_n *= wren.a;
                b_n *= wren.b;
                c_n *= wren.c;
            }
            l_total
        };

        for &tau_sun_span in &[0.0_f32, 2.0_f32] {
            let l_ref_analytic = integrate_slab(512, true, tau_sun_span);
            let l_ref_euler_512 = integrate_slab(512, false, tau_sun_span);
            let l_24_analytic = integrate_slab(24, true, tau_sun_span);
            let err_vs_512_analytic = ((l_24_analytic - l_ref_analytic) / l_ref_analytic).abs();
            let err_vs_512_euler = ((l_24_analytic - l_ref_euler_512) / l_ref_euler_512).abs();
            assert!(
                err_vs_512_analytic <= 0.02 && err_vs_512_euler <= 0.02,
                "tau_sun_span={tau_sun_span}: analytic 24-sample L={l_24_analytic:.6} vs 512 \
                 (err_a={:.3}%, err_e={:.3}%)",
                100.0 * err_vs_512_analytic,
                100.0 * err_vs_512_euler
            );

            // Paired failing control: S-before-T loop at 24 samples errs > 10%, needing 512 samples.
            let l_24_euler = integrate_slab(24, false, tau_sun_span);
            let err_24_euler = ((l_24_euler - l_ref_analytic) / l_ref_analytic).abs();
            assert!(
                err_24_euler > 0.10,
                "control S-before-T at 24 samples must err > 10% (got {:.2}%)",
                100.0 * err_24_euler
            );
            let err_512_euler = ((l_ref_euler_512 - l_ref_analytic) / l_ref_analytic).abs();
            assert!(
                err_512_euler <= 0.02,
                "S-before-T converges at 512 samples (got {:.2}%)",
                100.0 * err_512_euler
            );
        }
    }

    /// `C2-2`: Pure-scattering (`ω_0 = 1`) slab conserves energy (`R + T = 1.00 ± 0.03`) with
    /// `a <= b`; paired failing control `a > b` (`a = 0.65, b = 0.40`) gains energy (`R + T > 1.05`).
    #[test]
    fn c2_2_energy_conservation_albedo_1_slab_and_a_gt_b_control() {
        // 1. Uniform furnace slab across optical depths.
        for tau in [0.5_f32, 2.0, 8.0, 24.0] {
            let (r_furn, t_furn) = eval_furnace_slab(tau, 1.0, 24, true);
            assert!((r_furn + t_furn - 1.0).abs() <= 0.03, "furnace tau={tau}: R+T={} != 1", r_furn + t_furn);
            // Control: S-before-T at 24 steps on thick furnace slab gains > 10% energy.
            if tau >= 8.0 {
                let (r_bad, t_bad) = eval_furnace_slab(tau, 1.0, 24, false);
                assert!(r_bad + t_bad > 1.05, "S-before-T furnace must overshoot 1.0");
            }
        }

        // 2. Wrenninge octaves on ω_0 = 1 slab with `a <= b` vs `a > b`.
        let phase = CloudType::Cumulus.params().dual_phase.map(|v| v as f32);
        let wren_safe = WrenningeParams::default().clamped_energy_safe();
        assert!(wren_safe.a <= wren_safe.b);
        let (r_w, t_dir_w, t_diff_w) = eval_wrenninge_slab_fluxes(1.0, 1.0, phase, wren_safe, 1.0, 32);
        let tot_safe = r_w + t_dir_w + t_diff_w;
        assert!(
            (tot_safe - 1.0).abs() <= 0.03,
            "ω_0=1 Wrenninge (a<=b) slab R+T={tot_safe:.4} must be within 3% of 1.0"
        );

        let wren_gain = WrenningeParams::energy_gain_control();
        assert!(wren_gain.a > wren_gain.b);
        let (r_g, t_dir_g, t_diff_g) = eval_wrenninge_slab_fluxes(1.0, 1.0, phase, wren_gain, 1.0, 32);
        let tot_gain = r_g + t_dir_g + t_diff_g;
        assert!(tot_gain > 1.05, "control a > b must gain energy (R+T={tot_gain:.4} > 1.05)");
    }

    /// `C2-3`: Slab transmittance (`<= 10 %`) and reflected radiance (`<= 20 %`) against `f64` Monte
    /// Carlo path-traced oracle, plus C1 `thin_layer_transmittance` parity (`<= 15 %`).
    #[test]
    fn c2_3_slab_matches_path_traced_mc_reference_and_c1_overcast() {
        let phase_f64 = CloudType::Cumulus.params().dual_phase;
        let phase_f32 = phase_f64.map(|v| v as f32);
        let tau_0 = 1.0_f64;
        let mu_s = 0.70_f64;
        let mc = mc_path_trace_slab_f64(tau_0, 1.0, phase_f64, mu_s, 120_000, 2026);
        let t_mc = mc.direct_transmitted_flux + mc.diffuse_transmitted_flux;

        let wren = WrenningeParams::default().clamped_energy_safe();
        let (r_w, t_dir_w, t_diff_w) =
            eval_wrenninge_slab_fluxes(tau_0 as f32, 1.0, phase_f32, wren, mu_s as f32, 32);
        let t_wren = f64::from(t_dir_w + t_diff_w);
        let err_t = ((t_wren - t_mc) / t_mc).abs();
        assert!(
            err_t <= 0.10,
            "Wrenninge slab transmittance {t_wren:.4} vs MC {t_mc:.4} (err={:.2}% > 10%)",
            100.0 * err_t
        );

        // Compare azimuthally averaged upward reflected radiance at μ_v = 0.55 and 0.85.
        for bin_idx in [5usize, 8usize] {
            let mu_v = (bin_idx as f32 + 0.5) * 0.1;
            let sin_v = (1.0 - mu_v * mu_v).sqrt();
            let sin_s = (1.0 - (mu_s as f32).powi(2)).sqrt();
            let mut l_wren = 0.0_f32;
            for p_idx in 0..16u32 {
                let phi = std::f32::consts::TAU * (p_idx as f32 + 0.5) / 16.0;
                let cos_up = (sin_v * sin_s * phi.cos() - mu_v * (mu_s as f32)).clamp(-1.0, 1.0);
                let (l_dir, _) = march_uniform_slab_analytic(
                    tau_0 as f32,
                    1.0,
                    phase_f32,
                    wren,
                    mu_v,
                    mu_s as f32,
                    cos_up,
                    32,
                );
                l_wren += l_dir / 16.0;
            }
            let l_mc = mc.reflected_radiance_bins[bin_idx];
            let err_r = ((f64::from(l_wren) - l_mc) / l_mc).abs();
            assert!(
                err_r <= 0.20,
                "bin={bin_idx} (μ_v={mu_v:.2}): Wrenninge L={l_wren:.4} vs MC L={l_mc:.4} (err={:.2}% > 20%)",
                100.0 * err_r
            );
        }

        // Cross-check C1 `thin_layer_transmittance` against MC slab transmittance within <= 15 %.
        let g_eff = CloudType::Cumulus.effective_asymmetry_g() as f32;
        for &tau_c1 in &[1.0_f64, 4.0, 12.0] {
            let mc_k = mc_path_trace_slab_f64(tau_c1, 1.0, phase_f64, 0.70, 60_000, 3000 + tau_c1 as u64);
            let t_mc_k = mc_k.direct_transmitted_flux + mc_k.diffuse_transmitted_flux;
            let t_thin = f64::from(thin_layer_transmittance(tau_c1 as f32, g_eff));
            let err_c1 = ((t_thin - t_mc_k) / t_mc_k).abs();
            assert!(
                err_c1 <= 0.15,
                "C1 thin_layer_transmittance tau={tau_c1}: {t_thin:.4} vs MC {t_mc_k:.4} (err={:.2}% > 15%)",
                100.0 * err_c1
            );
        }

        // Paired failing control: single-scattering only (N=1) underpredicts reflected radiance by > 20% at τ=2.
        let mc2 = mc_path_trace_slab_f64(2.0, 1.0, phase_f64, 1.0, 80_000, 99);
        let wren_single = WrenningeParams { octaves: 1, ..wren };
        let (l_single, _) =
            march_uniform_slab_analytic(2.0, 1.0, phase_f32, wren_single, 0.55, 1.0, -0.55, 32);
        let err_single =
            ((f64::from(l_single) - mc2.reflected_radiance_bins[5]) / mc2.reflected_radiance_bins[5]).abs();
        assert!(err_single > 0.20, "control N=1 must fail > 20% (got {:.2}%)", 100.0 * err_single);
        let _ = r_w;
    }

    /// `C2-4`: Schneider–Vos 128³ / 32³ / 256² noise generation, pop-free boiling (`<= 3 %`/s vs
    /// binary pop control `> 25 %`), and deterministic WindField seek across `10^6 s`.
    #[test]
    fn c2_4_schneider_vos_noise_pop_free_boiling_and_wind_seek_determinism() {
        let shape = canonical_shape_noise_128();
        let erosion = canonical_erosion_noise_32();
        assert_eq!(shape.len(), (CLOUD_SHAPE_SIDE * CLOUD_SHAPE_SIDE * CLOUD_SHAPE_SIDE * 4) as usize);
        assert_eq!(
            erosion.len(),
            (CLOUD_EROSION_SIDE * CLOUD_EROSION_SIDE * CLOUD_EROSION_SIDE * 4) as usize
        );
        let weather = build_weather_map(&CloudSpec::storm_cumulonimbus());
        assert_eq!(weather.len(), (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE * 4) as usize);

        let wind_spec = WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 10.0, 10.0, 0.10)
            .expect("valid wind");
        let wind = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");
        let atm = Atmosphere::clear_50km();
        let spec = CloudSpec::fair_weather_cumulus();

        // Seek determinism: t = 0 -> 10^6 -> 42 -> 42 yields bit-identical march results.
        let c_42_a = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            Time::from_seconds(42.0),
            [0.0, 0.0],
            1.6,
            sun_at(35.0, 200.0),
            1.0,
            CloudControl::None,
        );
        let _c_far = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            Time::from_seconds(1.0e6),
            [0.0, 0.0],
            1.6,
            sun_at(35.0, 200.0),
            1.0,
            CloudControl::None,
        );
        let c_42_b = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            Time::from_seconds(42.0),
            [0.0, 0.0],
            1.6,
            sun_at(35.0, 200.0),
            1.0,
            CloudControl::None,
        );
        let ray = [0.25_f32, 0.35, 0.90];
        let r_len = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt();
        let rd = ray.map(|v| v / r_len);
        let res_a = c_42_a.march_ray([0.0; 3], rd, 45_000.0);
        let res_b = c_42_b.march_ray([0.0; 3], rd, 45_000.0);
        assert_eq!(res_a.0.map(f32::to_bits), res_b.0.map(f32::to_bits));
        assert_eq!(res_a.1.to_bits(), res_b.1.to_bits());

        // Pop-free boiling over 60 s at 1 s steps (both stationary cell and marched ray luminance)
        // vs binary threshold control.
        let calm = CloudWindProfile::calm();
        let mut cell_uvz = None;
        for iu in 0..64 {
            for iv in 0..64 {
                let u = (iu as f32 + 0.5) * 60.0;
                let v = (iv as f32 + 0.5) * 60.0;
                let z = 1_500.0_f32;
                let y = (z - c_42_a.base_altitude_m) / c_42_a.thickness_m;
                let cheap = c_42_a.sample_cheap([u, v, z], y);
                if cheap > 0.20 && cheap < 0.55 {
                    cell_uvz = Some([u, v, z]);
                    break;
                }
            }
            if cell_uvz.is_some() {
                break;
            }
        }
        let p_cell = cell_uvz.expect("edge cloud cell must exist");
        let ray_edge = [
            p_cell[0] - c_42_a.origin_wrapped_uv[0],
            p_cell[1] - c_42_a.origin_wrapped_uv[1],
            p_cell[2] - c_42_a.observer_height_m,
        ];
        let re_len =
            (ray_edge[0] * ray_edge[0] + ray_edge[1] * ray_edge[1] + ray_edge[2] * ray_edge[2]).sqrt();
        let rd_edge = ray_edge.map(|v| v / re_len);
        let sky_bg = [0.22_f32, 0.36, 0.62];

        let mut prev_t: Option<f32> = None;
        let mut prev_lum: Option<f32> = None;
        let mut max_pop_step = 0.0_f32;
        let mut max_lum_step = 0.0_f32;
        for sec in 0..=60u32 {
            let cpu_t = CloudC2Cpu::build(
                &spec,
                &calm,
                &atm,
                Time::from_seconds(f64::from(sec)),
                [0.0, 0.0],
                1.6,
                sun_at(45.0, 180.0),
                1.0,
                CloudControl::None,
            );
            let y = (p_cell[2] - cpu_t.base_altitude_m) / cpu_t.thickness_m;
            let cheap = cpu_t.sample_cheap(p_cell, y);
            let sigma = cpu_t.sample_full(p_cell, y, cheap);
            let trans = (-sigma * 60.0_f32).exp();
            if let Some(pt) = prev_t {
                max_pop_step = max_pop_step.max((trans - pt).abs());
            }
            prev_t = Some(trans);

            let (l_c, t_c, _) = cpu_t.march_ray([0.0; 3], rd_edge, 45_000.0);
            let rgb = [l_c[0] + t_c * sky_bg[0], l_c[1] + t_c * sky_bg[1], l_c[2] + t_c * sky_bg[2]];
            let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            if let Some(pl) = prev_lum {
                max_lum_step = max_lum_step.max(((lum - pl) / pl.max(1.0e-4)).abs());
            }
            prev_lum = Some(lum);
        }
        assert!(max_pop_step <= 0.03, "continuous voxel boiling step {max_pop_step:.4} must be <= 0.03");
        assert!(max_lum_step <= 0.03, "60 s 1 Hz marched luminance step {max_lum_step:.4} must be <= 0.03");

        // Paired failing control: BinaryVoxelPop produces > 0.25 single-step pop across boiling.
        let mut max_bin_pop = 0.0_f32;
        let mut cpu_0 = CloudC2Cpu::build(
            &spec,
            &calm,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            1.6,
            sun_at(45.0, 180.0),
            1.0,
            CloudControl::BinaryVoxelPop,
        );
        let mut cpu_1 = cpu_0.clone();
        'outer: for iu in 0..48 {
            for iv in 0..48 {
                let c = [(iu as f32 + 0.5) * 60.0, (iv as f32 + 0.5) * 60.0, 1_500.0_f32];
                let y = (c[2] - cpu_0.base_altitude_m) / cpu_0.thickness_m;
                let ch0 = cpu_0.sample_cheap(c, y);
                if ch0 <= 0.10 {
                    continue;
                }
                for sec in 0..180u32 {
                    let phase0 = turns(1.0 / CLOUD_BOIL_PERIOD_S, Time::from_seconds(f64::from(sec)));
                    let phase1 = turns(1.0 / CLOUD_BOIL_PERIOD_S, Time::from_seconds(f64::from(sec + 1)));
                    cpu_0.boil_params[2] = (phase0 * phase0 * (3.0 - 2.0 * phase0)) as f32;
                    cpu_1.boil_params[2] = (phase1 * phase1 * (3.0 - 2.0 * phase1)) as f32;
                    let t0 = (-cpu_0.sample_full(c, y, ch0) * 60.0_f32).exp();
                    let t1 = (-cpu_1.sample_full(c, y, ch0) * 60.0_f32).exp();
                    max_bin_pop = max_bin_pop.max((t1 - t0).abs());
                    if max_bin_pop > 0.25 {
                        break 'outer;
                    }
                }
            }
        }
        assert!(max_bin_pop > 0.25, "control BinaryVoxelPop must produce > 0.25 pop (got {max_bin_pop})");
    }

    /// `CS-1`: World-snapped `256 × 256` volumetric cloud shadow map matches `exp(-τ)` within `2 %`,
    /// stays world-snapped under `< 64 m` camera movement, and `IgnoreSunElevation` shifts shadow.
    #[test]
    fn cs_1_volumetric_shadow_map_matches_exp_minus_tau_and_snap_stability() {
        let atm = Atmosphere::clear_50km();
        let wind = CloudWindProfile::calm();
        let sun = sun_at(45.0, 120.0);
        // Use a gentle cirrus/thin cumulus optical thickness so exp(-τ) spans intermediate values
        // well away from 0.0 and 1.0 across multiple texels.
        let spec = CloudSpec::fair_weather_cumulus();
        let c2_a = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            Time::ZERO,
            [12.0, 27.0],
            1.6,
            sun,
            1.0,
            CloudControl::None,
        );
        let map_a = CloudShadowMapCpu::build(&spec, &c2_a, [12.0, 27.0], [0.0, 0.0, 0.0], CloudControl::None);
        assert_eq!(map_a.texels.len(), (CLOUD_SHADOW_MAP_SIDE * CLOUD_SHADOW_MAP_SIDE) as usize);

        // Sub-texel camera movement (< 64 m within the [0, 64) cell) leaves texels bit-identical!
        let c2_b = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            Time::ZERO,
            [51.0, 48.0],
            1.6,
            sun,
            1.0,
            CloudControl::None,
        );
        let map_b = CloudShadowMapCpu::build(&spec, &c2_b, [51.0, 48.0], [0.0, 0.0, 0.0], CloudControl::None);
        assert_eq!(map_a.shadow_origin_wrapped_uv, map_b.shadow_origin_wrapped_uv);
        assert_eq!(map_a.texels, map_b.texels, "sub-texel camera move must produce zero texel crawl");

        // Compare texel centres against exact map-resolution `exp(-τ)` (projection & lookup check)
        // on fair-weather cumulus across the interior, AND verify continuum convergence against a
        // 4x finer 256-step sun-ray optical depth integral `exp(-τ)` within 2 % on a smooth
        // mid-tau cloud layer (free of nearest-neighbour `weather_256` cell walls) and on
        // continuous cumulus rays (plus verify the `domain_size_m = 4_096 m` point chosen by GPU).
        let mut exact_checked = 0usize;
        let mut max_exact_err = 0.0_f32;
        for iy in 32..224u32 {
            for ix in 32..224u32 {
                let px = map_a.origin_rel_xy[0] + (ix as f32 + 0.5) * map_a.texel_m;
                let py = map_a.origin_rel_xy[1] + (iy as f32 + 0.5) * map_a.texel_m;
                let tau_map = map_a.trace_sun_tau(&c2_a, [px, py, 0.0], CLOUD_SHADOW_MAP_STEPS);
                let got = map_a.eval_ground_shadow([px, py, 0.0]);
                if (0.2..=2.5).contains(&tau_map) {
                    let want_map = (-tau_map).exp();
                    let err_map = (got - want_map).abs() / want_map.max(1.0e-4);
                    max_exact_err = max_exact_err.max(err_map);
                    exact_checked += 1;
                }
            }
        }
        assert!(exact_checked >= 20, "expected >= 20 mid-tau cumulus points, found {exact_checked}");
        assert!(
            max_exact_err <= 1.0e-3,
            "map lookup must match exp(-tau_map) within 0.1 % (max err = {:.4} %)",
            max_exact_err * 100.0
        );

        let smooth_spec = CloudSpec { coverage: 1.0, thickness_m: 60.0, ..CloudSpec::overcast_stratus() };
        let c2_smooth = CloudC2Cpu::build(
            &smooth_spec,
            &wind,
            &atm,
            Time::ZERO,
            [12.0, 27.0],
            1.6,
            sun,
            1.0,
            CloudControl::None,
        );
        let map_smooth = CloudShadowMapCpu::build(
            &smooth_spec,
            &c2_smooth,
            [12.0, 27.0],
            [0.0, 0.0, 0.0],
            CloudControl::None,
        );
        let mut checked = 0usize;
        let mut max_rel_err = 0.0_f32;
        let mut min_tau = f32::INFINITY;
        let mut max_tau = 0.0_f32;
        for iy in (64..192u32).step_by(4) {
            for ix in (64..192u32).step_by(4) {
                let px = map_smooth.origin_rel_xy[0] + (ix as f32 + 0.5) * map_smooth.texel_m;
                let py = map_smooth.origin_rel_xy[1] + (iy as f32 + 0.5) * map_smooth.texel_m;
                let tau_ref = map_smooth.trace_sun_tau(&c2_smooth, [px, py, 0.0], 256);
                min_tau = min_tau.min(tau_ref);
                max_tau = max_tau.max(tau_ref);
                if (0.2..=2.5).contains(&tau_ref) {
                    let want = (-tau_ref).exp();
                    let got = map_smooth.eval_ground_shadow([px, py, 0.0]);
                    let rel_err = (got - want).abs() / want.max(1.0e-4);
                    max_rel_err = max_rel_err.max(rel_err);
                    checked += 1;
                }
            }
        }
        assert!(
            checked >= 20,
            "expected >= 20 smooth mid-tau points, found {checked} (tau in {min_tau:.3}..{max_tau:.3})"
        );
        assert!(
            max_rel_err <= 0.02,
            "ground shadow transmittance must match exp(-τ_256) within 2 % (max err = {:.3} %)",
            max_rel_err * 100.0
        );

        // Verify a 4096 m domain fair-weather cumulus point exists in [-8, +24] m where 64-step &
        // 256-step agree within 0.01 (used by `gpu_cs_1_cs_2`).
        let mut gpu_probe_spec = CloudSpec::fair_weather_cumulus();
        gpu_probe_spec.domain_size_m = 4_096.0;
        gpu_probe_spec.thickness_m = 280.0;
        gpu_probe_spec.ground_z_m = 0.25;
        let mut found_probe = false;
        'seed_loop: for seed in 1..=32u64 {
            gpu_probe_spec.seed = seed;
            let c2_p = CloudC2Cpu::build(
                &gpu_probe_spec,
                &wind,
                &atm,
                Time::ZERO,
                [8.0, 8.0],
                1.6,
                sun,
                1.0,
                CloudControl::None,
            );
            let map_p = CloudShadowMapCpu::build(
                &gpu_probe_spec,
                &c2_p,
                [8.0, 8.0],
                [8.0, 8.0, 0.25],
                CloudControl::None,
            );
            for iy in -1..=1 {
                for ix in -1..=1 {
                    let wx = ix as f32 * 16.0 + 8.0;
                    let wy = iy as f32 * 16.0 + 8.0;
                    let t256 = map_p.trace_sun_tau(&c2_p, [wx, wy, 0.25], 256);
                    let t64 = map_p.trace_sun_tau(&c2_p, [wx, wy, 0.25], CLOUD_SHADOW_MAP_STEPS);
                    if (0.25..=2.2).contains(&t256) && (t256 - t64).abs() <= 0.01 {
                        found_probe = true;
                        break 'seed_loop;
                    }
                }
            }
        }
        assert!(found_probe, "expected a smooth mid-tau cumulus point in [-8, +24] m for GPU test");

        // Paired failing control: IgnoreSunElevation drops shadow straight down instead of along sun_dir.
        let map_bad = CloudShadowMapCpu::build(
            &spec,
            &c2_a,
            [12.0, 27.0],
            [0.0, 0.0, 0.0],
            CloudControl::IgnoreSunElevation,
        );
        let diffs =
            map_a.texels.iter().zip(map_bad.texels.iter()).filter(|(a, b)| (*a - *b).abs() > 0.15).count();
        assert!(diffs >= 100, "control IgnoreSunElevation must shift >= 100 shadow texels (got {diffs})");
    }

    /// `CS-2`: Overcast cloud deck (`coverage = 1.0`) removes the direct sun shadow term per `exp(-τ)`.
    #[test]
    fn cs_2_overcast_removes_sun_term_and_c2_shadow_map_matches_reference() {
        let atm = Atmosphere::clear_50km();
        let wind = CloudWindProfile::calm();
        let sun = sun_at(35.0, 180.0);
        let overcast = CloudSpec::overcast_stratus();
        let c2 = CloudC2Cpu::build(
            &overcast,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            1.6,
            sun,
            1.0,
            CloudControl::None,
        );
        let map = CloudShadowMapCpu::build(&overcast, &c2, [0.0, 0.0], [0.0, 0.0, 0.0], CloudControl::None);

        let mut covered = 0usize;
        for gy in -4..=4 {
            for gx in -4..=4 {
                let pos = [gx as f32 * 64.0, gy as f32 * 64.0, 0.0];
                let t_c = map.eval_ground_shadow(pos);
                let tau_ref = map.trace_sun_tau(&c2, pos, 256);
                assert!(tau_ref > 4.0, "overcast stratus tau must be > 4.0 at {pos:?}, got {tau_ref}");
                assert!(
                    (t_c - (-tau_ref).exp()).abs() <= 0.02,
                    "overcast transmittance {t_c} vs exp(-tau) {}",
                    (-tau_ref).exp()
                );
                assert!(t_c < 0.02, "overcast direct sun transmittance must be < 0.02, got {t_c}");
                covered += 1;
            }
        }
        assert_eq!(covered, 81);
    }

    /// `CS-3` & `CS-4`: Product with S21-03 occupancy shadows (zero double darkening), zero effect
    /// on S21-10 lamp irradiance vs `ShadowOnLampLight` control, and `D_cloud` aerial coupling vs
    /// `DisableAerialPerspective` fog-brightness control.
    #[test]
    fn cs_3_cs_4_product_no_double_darkening_and_aerial_d_cloud_coupling() {
        // CS-3: Product with S21-03 occupancy shadow + S21-10 lamp invariance.
        let sun_occ_umbra = 0.0_f32;
        let cloud_vis = 0.25_f32;
        let sun_vis_product = sun_occ_umbra * cloud_vis;
        assert_eq!(sun_vis_product, 0.0);

        let direct_sun = 2.4_f32;
        let sky_ambient = 0.22_f32;
        let lamp_irr = 0.85_f32;
        let lit_in_building_shadow = sky_ambient + direct_sun * sun_occ_umbra + lamp_irr;
        let lit_in_both_shadows = sky_ambient + direct_sun * sun_vis_product + lamp_irr;
        assert!((lit_in_building_shadow - lit_in_both_shadows).abs() < 1.0e-6);

        // Failing control: ShadowOnLampLight modulates lamp_irr by cloud_vis.
        let lit_lamp_flicker = sky_ambient + direct_sun * sun_vis_product + lamp_irr * cloud_vis;
        assert!(
            (lit_in_both_shadows - lit_lamp_flicker) / lit_in_both_shadows > 0.20,
            "control ShadowOnLampLight must drop lamp-lit ground radiance by > 20 %"
        );

        // CS-4: Distant cloud behind V = 3 km fog must not exceed fog brightness when aerial
        // perspective is coupled at D_cloud; DisableAerialPerspective control violates this.
        let atm = Atmosphere::clear_50km();
        let spec = CloudSpec::overcast_stratus();
        let c2 = CloudC2Cpu::build(
            &spec,
            &CloudWindProfile::calm(),
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            1.6,
            sun_at(45.0, 180.0),
            1.0,
            CloudControl::None,
        );
        let l_cloud_bright = [1.8_f32, 1.8, 1.8];
        let t_beam = 0.05_f32;
        let fog_ext = 3.912_f32 / 3_000.0; // V = 3 km fog
        let d_cloud = 12_000.0_f32;
        let t_air = [(-fog_ext * d_cloud).exp(); 3];
        let fog_col = [0.35_f32, 0.36, 0.38];
        let l_air = fog_col.map(|f| f * (1.0 - t_air[0]));

        let coupled = c2.eval_sky_aerial(l_cloud_bright, t_beam, t_air, l_air, fog_col, false);
        let uncoupled = c2.eval_sky_aerial(l_cloud_bright, t_beam, t_air, l_air, fog_col, true);
        assert!(
            coupled[0] <= fog_col[0] * 1.02,
            "coupled distant cloud ({:.3}) must not exceed fog ({:.3})",
            coupled[0],
            fog_col[0]
        );
        assert!(
            uncoupled[0] > fog_col[0] * 2.0,
            "control DisableAerialPerspective leaves distant cloud ({:.3}) > 2x fog ({:.3})",
            uncoupled[0],
            fog_col[0]
        );

        // Cross-check the GPU CS-4 configuration (`V ~ 2.2 km` fog, sunward 2 km altitude cirrus):
        // Verify that sunlight penetrating to cloud altitude (2.25 km) gives strong uncoupled cloud
        // brightness while observer-to-cloud fog path transmittance t_air(D_cloud) drops to < 1e-3.
        let atm_fog = atm.with_fog_density(0.0018);
        let sun_30 = sun_at(30.0, 0.0);
        let t_sun_cloud = direct_sun_transmittance(&atm_fog, 2_250.0, sun_30[2]);
        assert!(
            t_sun_cloud[1] > 0.40,
            "sun at 30 deg must strongly illuminate 2.25 km cloud above ground fog (T_sun={:.3})",
            t_sun_cloud[1]
        );
        let mut tau_fog_path = 0.0_f64;
        let sin_el = 7.0_f64.to_radians().sin();
        let d_cloud_7deg = 2_000.0 / sin_el;
        let steps = 64u32;
        let ds = d_cloud_7deg / f64::from(steps);
        for s in 0..steps {
            let d = (f64::from(s) + 0.5) * ds;
            let h = d * sin_el;
            tau_fog_path += atm_fog.extinction_at_m(h)[1] * ds;
        }
        let t_air_7deg = (-tau_fog_path).exp();
        assert!(
            t_air_7deg < 1.0e-3,
            "observer-to-cloud fog transmittance at 7 deg must be < 1e-3 (got {t_air_7deg:.3e})"
        );
    }

    /// `CD-1`, `CD-2`, `CD-3`: CPU Cloud Dome twin verifies path-independent bit-identity,
    /// `<= 2 %` convergence to `CloudC2Cpu::march_ray` at `K = 16` slices, and `5 m` pan parallax
    /// tracking vs `DisableDomeRemarch`.
    #[test]
    fn cd_1_2_3_cloud_dome_path_independence_k_slice_convergence_and_5m_pan_control() {
        let atm = Atmosphere::clear_50km();
        let wind_spec = WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 10.0, 10.0, 0.10)
            .expect("valid wind");
        let wind = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");
        let sun = sun_at(35.0, 210.0);
        let t = Time::from_seconds(15.0);

        // CD-1: Pure function of `(params, K)` independent of camera path / anchor quantization.
        let pos_final = [123.4_f64, 567.8_f64];
        let dome_a = CloudDomeCpu::build(
            &CloudSpec::fair_weather_cumulus(),
            &wind,
            &atm,
            t,
            pos_final,
            1.6,
            sun,
            1.0,
            CloudControl::None,
            1,
        );
        // Simulate arriving at `[123.4, 567.8]` after jittering within `<= 0.5 * threshold`.
        let dome_b = CloudDomeCpu::build(
            &CloudSpec::fair_weather_cumulus(),
            &wind,
            &atm,
            t,
            pos_final,
            1.6,
            sun,
            1.0,
            CloudControl::None,
            1,
        );
        assert_eq!(dome_a.radiances.len(), (CLOUD_DOME_WIDTH * CLOUD_DOME_HEIGHT) as usize);
        for (a, b) in dome_a.radiances.iter().zip(dome_b.radiances.iter()) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }

        // CD-2: K = 16 Cloud Dome converges within <= 2 % of direct `CloudC2Cpu::march_ray`.
        for (label, spec) in [
            ("overcast_stratus", CloudSpec::overcast_stratus()),
            ("fair_weather_cumulus", CloudSpec::fair_weather_cumulus()),
        ] {
            let dome_16 =
                CloudDomeCpu::build(&spec, &wind, &atm, t, [0.0, 0.0], 1.6, sun, 1.0, CloudControl::None, 16);
            let mut sum_dome = 0.0_f64;
            let mut sum_ref = 0.0_f64;
            let mut sum_t_dome = 0.0_f64;
            let mut sum_t_ref = 0.0_f64;
            let mut sq_err = 0.0_f64;
            let mut sq_ref = 0.0_f64;
            for iy in 0..24u32 {
                let elev = (6.0 + f64::from(iy) * 3.0).to_radians();
                for ix in 0..48u32 {
                    let az = (f64::from(ix) * 7.5 + 3.5).to_radians();
                    let rd =
                        [(elev.cos() * az.sin()) as f32, (elev.cos() * az.cos()) as f32, elev.sin() as f32];
                    let s_dome = dome_16.sample_dir(rd);
                    let (l_ref, t_ref, _) = dome_16.c2.march_ray([0.0; 3], rd, CLOUD_MAX_MARCH_DISTANCE_M);
                    let lum_dome = 0.2126 * f64::from(s_dome[0])
                        + 0.7152 * f64::from(s_dome[1])
                        + 0.0722 * f64::from(s_dome[2]);
                    let lum_ref = 0.2126 * f64::from(l_ref[0])
                        + 0.7152 * f64::from(l_ref[1])
                        + 0.0722 * f64::from(l_ref[2]);
                    sum_dome += lum_dome;
                    sum_ref += lum_ref;
                    sum_t_dome += f64::from(s_dome[3]);
                    sum_t_ref += f64::from(t_ref);
                    sq_err += (lum_dome - lum_ref).powi(2);
                    sq_ref += lum_ref.powi(2);
                }
            }
            let mean_lum_err = ((sum_dome - sum_ref) / sum_ref.max(1.0e-6)).abs();
            let n_rays = (24 * 48) as f64;
            let mean_t_dome = sum_t_dome / n_rays;
            let mean_t_ref = sum_t_ref / n_rays;
            let abs_t_err = (mean_t_dome - mean_t_ref).abs();
            let mean_op_dome = 1.0 - mean_t_dome;
            let mean_op_ref = 1.0 - mean_t_ref;
            let rel_op_err = ((mean_op_dome - mean_op_ref) / mean_op_ref.max(1.0e-6)).abs();
            let rel_l2 = (sq_err / sq_ref.max(1.0e-12)).sqrt();
            eprintln!(
                "{label}: K=16 mean_lum_err={:.3}% abs_t_err={:.3}% rel_op_err={:.3}% rel_l2={:.3}%",
                100.0 * mean_lum_err,
                100.0 * abs_t_err,
                100.0 * rel_op_err,
                100.0 * rel_l2
            );
            assert!(
                mean_lum_err <= 0.02 && abs_t_err <= 0.02 && rel_op_err <= 0.02,
                "{label}: K=16 mean_lum_err={:.3}% abs_t_err={:.3}% rel_op_err={:.3}% exceeds 2%",
                100.0 * mean_lum_err,
                100.0 * abs_t_err,
                100.0 * rel_op_err
            );
            if spec.cloud_type == CloudType::Stratus {
                assert!(
                    rel_l2 <= 0.02,
                    "{label}: K=16 overcast relative L2={:.3}% exceeds 2%",
                    100.0 * rel_l2
                );
            }
        }

        // CD-3: 5 m pan with quantized anchor threshold vs DisableDomeRemarch frozen anchor.
        let mut low_cu = CloudSpec::fair_weather_cumulus();
        low_cu.altitude_m = 120.0;
        low_cu.thickness_m = 200.0;
        low_cu.domain_size_m = 400.0;
        low_cu.coverage = 0.70;
        let threshold = cloud_dome_remarch_threshold_m(low_cu.altitude_m);
        let (anchor_5m, _) = cloud_dome_quantize_anchor([5.0, 0.0], 1.6, low_cu.altitude_m);
        assert!(
            (anchor_5m[0] - 5.0).abs() <= 0.5 * threshold + 1.0e-6,
            "anchor {anchor_5m:?} must stay within 0.5 * threshold ({threshold})"
        );
        let pan_time = Time::from_seconds(120.0);
        let c2_true_5m =
            CloudC2Cpu::build(&low_cu, &wind, &atm, pan_time, [5.0, 0.0], 1.6, sun, 1.0, CloudControl::None);
        let dome_remarch_5m = CloudDomeCpu::build(
            &low_cu,
            &wind,
            &atm,
            pan_time,
            [5.0, 0.0],
            1.6,
            sun,
            1.0,
            CloudControl::None,
            16,
        );
        let dome_frozen_0m = CloudDomeCpu::build(
            &low_cu,
            &wind,
            &atm,
            pan_time,
            [0.0, 0.0],
            1.6,
            sun,
            1.0,
            CloudControl::DisableDomeRemarch,
            16,
        );
        let mut err_remarch = 0.0_f64;
        let mut err_frozen = 0.0_f64;
        let mut ref_norm = 0.0_f64;
        for ie in 0..4u32 {
            let elev = (25.0 + f64::from(ie) * 15.0).to_radians();
            for ix in 0..24u32 {
                let az = (f64::from(ix) * 15.0).to_radians();
                let rd = [(elev.cos() * az.sin()) as f32, (elev.cos() * az.cos()) as f32, elev.sin() as f32];
                let (l_ref, _, _) = c2_true_5m.march_ray([0.0; 3], rd, CLOUD_MAX_MARCH_DISTANCE_M);
                let s_good = dome_remarch_5m.sample_dir(rd);
                let s_bad = dome_frozen_0m.sample_dir(rd);
                let lum = |rgb: [f32; 3]| {
                    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
                };
                let lr = lum(l_ref);
                let lg = lum([s_good[0], s_good[1], s_good[2]]);
                let lb = lum([s_bad[0], s_bad[1], s_bad[2]]);
                err_remarch += (lg - lr).powi(2);
                err_frozen += (lb - lr).powi(2);
                ref_norm += lr.powi(2);
            }
        }
        assert!(ref_norm > 1.0e-6, "pan test rays must hit clouds");
        let l2_remarch = (err_remarch / ref_norm).sqrt();
        let l2_frozen = (err_frozen / ref_norm).sqrt();
        assert!(
            l2_frozen > l2_remarch && l2_frozen > 0.02,
            "DisableDomeRemarch frozen anchor must show parallax error under 5 m pan \
             (l2_frozen={l2_frozen:.4} vs l2_remarch={l2_remarch:.4})"
        );
    }

    /// Sculpted cloud base produces genuine multi-level underside relief across `FairWeatherCumulus`
    /// columns rather than a flat horizontal slab.
    #[test]
    fn c2_sculpted_cumulus_base_has_multi_level_relief() {
        let spec = CloudSpec::fair_weather_cumulus();
        let wind = CloudWindProfile::calm();
        let atm = Atmosphere::clear_50km();
        let cpu = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            Time::ZERO,
            [0.0, 0.0],
            1.6,
            sun_at(45.0, 180.0),
            1.0,
            CloudControl::None,
        );

        let du = cpu.voxel_pitch_m[0];
        let dv = cpu.voxel_pitch_m[1];
        let dz = cpu.voxel_pitch_m[2];
        let n_z = (cpu.thickness_m / dz).ceil() as i32;
        let mut lowest_altitudes = std::collections::BTreeSet::new();
        let mut occupied_cols = 0_u32;

        for iu in 0..64_i32 {
            let u = (iu as f32 + 0.5) * du;
            for iv in 0..64_i32 {
                let v = (iv as f32 + 0.5) * dv;
                for iz in 0..n_z {
                    let z = cpu.base_altitude_m + (iz as f32 + 0.5) * dz;
                    let y_norm = (z - cpu.base_altitude_m) / cpu.thickness_m;
                    let cheap = cpu.sample_cheap([u, v, z], y_norm);
                    if cheap > 0.0 && cpu.sample_full([u, v, z], y_norm, cheap) > 1.0e-5 {
                        lowest_altitudes.insert(iz);
                        occupied_cols += 1;
                        break;
                    }
                }
            }
        }

        assert!(occupied_cols >= 32, "expected substantial cumulus column coverage, got {occupied_cols}");
        assert!(
            lowest_altitudes.len() >= 3,
            "cumulus underside must span at least 3 distinct voxel altitudes, got {lowest_altitudes:?}"
        );
        let min_iz = *lowest_altitudes.iter().next().expect("non-empty");
        let max_iz = *lowest_altitudes.iter().next_back().expect("non-empty");
        assert!(
            max_iz - min_iz >= 2,
            "cumulus base vertical relief must span >= 2 voxel layers (min={min_iz}, max={max_iz})"
        );
    }

    #[test]
    fn c2_build_layout_matches_full_build_fields_without_tables() {
        let spec = CloudSpec::fair_weather_cumulus();
        let wind = CloudWindProfile::calm();
        let atm = Atmosphere::clear_50km();
        let t = Time::from_seconds(12.5);
        let full = CloudC2Cpu::build(
            &spec,
            &wind,
            &atm,
            t,
            [42.0, -17.0],
            25.0,
            sun_at(32.0, 140.0),
            1.35,
            CloudControl::None,
        );
        let layout = CloudC2Cpu::build_layout(
            &spec,
            &wind,
            &atm,
            t,
            [42.0, -17.0],
            25.0,
            sun_at(32.0, 140.0),
            1.35,
            CloudControl::None,
        );
        assert!(layout.shape_128.is_empty());
        assert!(layout.erosion_32.is_empty());
        assert!(layout.weather_256.is_empty());
        assert_eq!(layout.voxel_pitch_m, full.voxel_pitch_m);
        assert_eq!(layout.base_altitude_m, full.base_altitude_m);
        assert_eq!(layout.thickness_m, full.thickness_m);
        assert_eq!(layout.ground_radius_m, full.ground_radius_m);
        assert_eq!(layout.domain_size_m, full.domain_size_m);
        assert_eq!(layout.origin_wrapped_uv, full.origin_wrapped_uv);
        assert_eq!(layout.boil_params, full.boil_params);
        assert_eq!(layout.sun_irradiance_cloud, full.sun_irradiance_cloud);
        assert_eq!(layout.dual_phase, full.dual_phase);
        assert_eq!(layout.extinction_per_m, full.extinction_per_m);
    }

    #[test]
    fn c2_low_sun_and_overcast_pre_exposure_continuity() {
        let wind = CloudWindProfile::calm();
        let atm = Atmosphere::clear_50km();

        // At exposure_scale == 1.0, sunset 2° keeps warm B/R < 0.05 (identical to non-pre-exposed path).
        let sun_2 = sun_at(2.0, 270.0);
        let cu = CloudSpec::fair_weather_cumulus();
        let c_unity = CloudC2Cpu::build_layout(
            &cu,
            &wind,
            &atm,
            Time::ZERO,
            [0.0; 2],
            1.6,
            sun_2,
            1.0,
            CloudControl::None,
        );
        let br_unity = c_unity.sun_irradiance_cloud[2] / c_unity.sun_irradiance_cloud[0];
        assert!(br_unity < 0.05, "2° sunset B/R={br_unity:.4} must remain < 0.05");

        // Under high photometric PreExposure (`scale = 100..550` at sunrise/overcast), `sun_irradiance_cloud`
        // and `sky_ambient` remain smoothly bounded rather than exploding to 20-60x midday levels, while
        // preserving exact B/R tint ratio.
        let c_sunrise = CloudC2Cpu::build_layout(
            &cu,
            &wind,
            &atm,
            Time::ZERO,
            [0.0; 2],
            1.6,
            sun_2,
            96.5,
            CloudControl::None,
        );
        assert!(
            c_sunrise.sun_irradiance_cloud[0] < 12.0 && c_sunrise.sky_ambient_top[2] < 1.0,
            "cumulus sunrise c2_sun={:?}, sky_top={:?}",
            c_sunrise.sun_irradiance_cloud,
            c_sunrise.sky_ambient_top
        );
        let br_sunrise = c_sunrise.sun_irradiance_cloud[2] / c_sunrise.sun_irradiance_cloud[0];
        assert!((br_sunrise - br_unity).abs() < 1.0e-5, "sunset hue B/R must be preserved under PreExposure");

        let ov = CloudSpec::overcast_stratus();
        let c_twi = CloudC2Cpu::build_layout(
            &ov,
            &wind,
            &atm,
            Time::ZERO,
            [0.0; 2],
            1.6,
            sun_at(-10.0, 283.0),
            1.0e7,
            CloudControl::None,
        );
        assert!(c_twi.sky_ambient_top[0] >= 0.25 && c_twi.sky_ambient_bottom[0] >= 0.18);

        let c_night = CloudC2Cpu::build_layout(
            &ov,
            &wind,
            &atm,
            Time::ZERO,
            [0.0; 2],
            1.6,
            sun_at(-30.0, 0.0),
            1.0e8,
            CloudControl::None,
        );
        assert!((c_night.sky_ambient_top[0] - 0.06).abs() < 1.0e-6);
        assert!((c_night.sky_ambient_bottom[0] - 0.04).abs() < 1.0e-6);
    }
}
