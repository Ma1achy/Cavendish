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

use crate::Vec3;
use crate::atmosphere::{Atmosphere, altitude_along_ray_f32, ray_top_distance_f32};
use crate::cadence::{STREAM_WIND, unit};
use crate::portable::exp as portable_exp;
use crate::time::{Time, turns};
use crate::trig::{cos_turns, sin_turns};
use crate::wind::{AnalyticWind, WindField, WindSpec};

/// Side length of the quantized 2-D voxel-cell coverage texture, texels (`256 × 256`, `64 KiB` in
/// `R8Unorm`).
pub const CLOUD_TILE_SIDE: u32 = 256;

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

/// Paired failing-control toggles for `TASK-S21-34` validation (`C1-1`..`C1-5`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudControl {
    /// Production physical behaviour.
    #[default]
    None,
    /// `C1-1` failing control: ignores `h / tan(elevation)` and projects cloud shadows straight down
    /// (`dx = 0, dy = 0`).
    IgnoreSunElevation,
    /// `C1-5` failing control: forces clouds active even on `LookSpec::data()` / non-`Shaded`
    /// styles.
    ForceOnDataLook,
    /// `C1-2` failing control: uses unattenuated constant white `[1, 1, 1]` sun at the cloud layer
    /// instead of Hillaire `Transmittance`.
    ConstantWhiteSun,
    /// `C1-2` failing control: sets dual-lobe phase to isotropic (`g_0 = g_1 = 0`).
    IsotropicPhase,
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
    /// Builds the `f32` CPU twin from scene/atmosphere/wind/camera parameters.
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
        let bytes = build_coverage_tile(spec);
        let tile = bytes.into_iter().map(|b| f32::from(b) / 255.0).collect();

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
        // cosine plus twilight floor in unit whites).
        let day_factor = ((sun_dir[2] + 0.08) / 0.35).clamp(0.0, 1.0);
        let sky_ambient_cloud = [
            (0.09 * day_factor * t_sun[0] + 0.002) * scale,
            (0.14 * day_factor * t_sun[1] + 0.003) * scale,
            (0.24 * day_factor * t_sun[2] + 0.006) * scale,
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
}
