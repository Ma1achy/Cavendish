//! The beauty look's sky dome and analytic Sun & Moon discs on uncovered background pixels
//! (`TASK-S21-04`, `TASK-S21-30`, `docs/research/voxel-lighting.md` §6, `docs/research/atmosphere.md`
//! §§2.1, 4, 5.1, 5.2, 8.5, 10):
//!
//! 1. **[`SkyMode::Atmosphere`] (default):** evaluates Hillaire (2020)'s spherical participating
//!    atmosphere via [`crate::atmosphere::AtmosphereGpu`]'s `200 × 100` `rgba32float`
//!    [`cav_core::atmosphere::SkyViewLut`] plus analytic Sun and Moon discs dimmed by the
//!    `256 × 64` `TransmittanceLut`, scaled by `π` ([`UNIT_WHITE_PER_SR`]) into photometric unit
//!    whites (`1.0 = E_sun / π`, `docs/research/atmosphere.md` §2.1).
//! 2. **[`SkyMode::Analytic`]:** cheap analytic Rayleigh zenith-to-horizon gradient plus warm
//!    azimuthal and circumsolar solar glow in linear unit whites ([`AnalyticSky`]), evaluated with
//!    elementary arithmetic only (`+`, `−`, `×`, `÷`, `sqrt`, `clamp`) so CPU and GPU agree across
//!    drivers without `pow` drift.
//!
//! **MSAA and depth integration.** Drawn at the end of [`crate::renderer::Renderer`]'s
//! multisampled `"scene"` render pass as a fullscreen triangle at Reversed-Z `ndc_z = 0.0` with
//! `CompareFunction::Equal` and `depth_write_enabled = false`. Hardware Early-Z shades only the
//! uncovered MSAA background samples (`depth == 0.0`), keeping 4x-MSAA foreground silhouettes
//! smooth and leaving `resolved_depth` (`0.0` = sky) untouched. In the HDR route with bloom
//! active, Sun and Moon discs follow `TASK-S21-20`'s splat rule with a dedicated `sun_glare`
//! bloom weight.
//!
//! **Data-look invariance.** When [`crate::look::ResolvedLook::sky`] is `false` (every data-look
//! pane, every non-`Shaded` draw style, and any custom shaded look with `sky: false`), neither the
//! LUT compute passes nor the sky / splat passes run, zero `AtmosphereGpu` or disc-splat resources
//! are allocated on data-only renderers, and rendered bytes remain byte-for-byte identical to
//! pre-`TASK-S21-04`.

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::{
    AerialCamera, Atmosphere, DEFAULT_AERIAL_MAX_DISTANCE_M, SKY_VIEW_HEIGHT, SKY_VIEW_WIDTH, SkyViewLut,
    TransmittanceLut, altitude_along_ray_f32, horizon_cos_f32, ray_top_distance_f32,
};
use cav_core::photometry::{FRAMEBUFFER_CAP, Photometry};
use cav_core::sky::disc::{
    EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2, HAPKE_G, HAPKE_T, LIMB_TABLE_LEN, LimbDarkeningTable,
    MOON_MEAN_ANGULAR_RADIUS_RAD, circle_quad_coverage_and_centroid, circle_quad_limb_coverage,
    full_moon_toa_radiance, hapke_opposition_b, hapke_scattering_s, jensen_earthshine_w_m2,
    lommel_seeliger_phase_integral, moon_atmosphere_irradiance_over_sun, sun_uniform_radiance,
};
use cav_core::sky::{
    BRIGHT_STAR_MAGNITUDE_LIMIT, HARD_SWITCH_MINUS_18_SIN, HandoverControl, JulianDate, MilkyWayControl,
    MilkyWayMap, MilkyWayRung, MoonState, NightSky, SUN_ANGULAR_RADIUS_RAD, Site, SkyClock,
    bright_star_catalogue, local_to_galactic_matrix, star_icrs_at_epoch, star_icrs_to_local_matrix,
    star_toa_flux_rgb_uw_sr,
};
use cav_gpu::{Gpu, wgpu};
use cav_sim::{FOV_Y_DEGREES, FRAMING_ASPECT, SceneSpec};

use crate::aerial::{self, AerialUniform, HeightFogParams};
use crate::atmosphere::AtmosphereGpu;
use crate::camera::{Camera, scene_camera_altitude};
use crate::daylight;
use crate::gpu_time::FrameTiming;
use crate::hdr::HDR_FORMAT;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Conversion factor from `SkyViewLut` radiance `L / E_sun` (`sr⁻¹`) to the beauty look's
/// photometric unit whites (`W = E_sun / π`, so `L / W = π · (L / E_sun)`).
pub const UNIT_WHITE_PER_SR: f32 = std::f32::consts::PI;

/// Minimum observer eye height above the ground surface for sky-dome evaluation, metres (`1.6 m`,
/// human eye height, matching [`AerialCamera::default`]).
pub const DEFAULT_OBSERVER_HEIGHT_M: f32 = 1.6;

/// `SkyViewLut` row index (`85` of `0..100`, `~45°` above horizon) sampled across four cardinal
/// azimuths to estimate diffuse sky irradiance on uncovered below-horizon ground (`SKY_DOME_ROW_45`
/// in `sky.wgsl`).
const SKY_DOME_ROW_45: u32 = 85;
/// `C^1`-smooth angular horizon-haze blend scale `down² / (down² + SKY_HORIZ_BLEND²)` below
/// `lat_horiz` (`SKY_HORIZ_BLEND` in `sky.wgsl`).
const SKY_HORIZ_BLEND: f32 = 0.06;

/// WGSL source of the `vs_sky` / `fs_sky` fullscreen background pass (`tone.wgsl` +
/// `clouds_c1.wgsl` + `sky_milky_way.wgsl` + `sky.wgsl`).
#[must_use]
pub fn shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("clouds_c1.wgsl"),
        "\n",
        include_str!("sky_milky_way.wgsl"),
        "\n",
        include_str!("sky.wgsl")
    )
}

/// WGSL source of the HDR Sun & Moon disc bloom-splat and scene-readd passes (`tone.wgsl` +
/// `clouds_c1.wgsl` + `sky_milky_way.wgsl` + `sky.wgsl` + `sky_disc_splat.wgsl`).
#[must_use]
pub const fn splat_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("clouds_c1.wgsl"),
        "\n",
        include_str!("sky_milky_way.wgsl"),
        "\n",
        include_str!("sky.wgsl"),
        "\n",
        include_str!("sky_disc_splat.wgsl")
    )
}

/// WGSL source of the HDR bright-star projection, extinction, bloom-splat, and scene-readd passes
/// (`tone.wgsl` + `clouds_c1.wgsl` + `sky_milky_way.wgsl` + `sky.wgsl` + `sky_stars.wgsl`).
#[must_use]
pub const fn stars_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("clouds_c1.wgsl"),
        "\n",
        include_str!("sky_milky_way.wgsl"),
        "\n",
        include_str!("sky.wgsl"),
        "\n",
        include_str!("sky_stars.wgsl")
    )
}

/// Which sky-dome radiance model [`Sky`] evaluates when [`crate::look::ResolvedLook::sky`] is on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SkyMode {
    /// Physically based spherical scattering sky dome from [`SkyViewLut`] (`200 × 100`
    /// `rgba32float`), default in the beauty look (`Atmosphere::clear_50km()`, `V = 50 km`).
    #[default]
    Atmosphere,
    /// Analytic Rayleigh zenith-to-horizon gradient plus solar azimuthal and circumsolar glow in
    /// linear unit whites (`TASK-S21-04`'s cheap analytic sky rung).
    Analytic,
}

/// Linear-light parameters (in unit whites, `1.0 = E_sun / π`) of [`SkyMode::Analytic`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticSky {
    /// Clear-day zenith radiance `(R, G, B)` in unit whites (deep Rayleigh blue).
    pub zenith: [f32; 3],
    /// Clear-day base horizon radiance `(R, G, B)` in unit whites.
    pub horizon: [f32; 3],
    /// Warm azimuthal and circumsolar forward-scattering glow `(R, G, B)` in unit whites.
    pub solar_glow: [f32; 3],
    /// Below-horizon atmospheric ground-haze nadir radiance `(R, G, B)` in unit whites.
    pub ground: [f32; 3],
}

impl Default for AnalyticSky {
    fn default() -> Self {
        Self::CLEAR_DAY
    }
}

impl AnalyticSky {
    /// Default clear-day analytic sky numbers, calibrated in unit whites to match
    /// [`Atmosphere::clear_50km`] at mid-day solar elevations (`30°..60°`).
    pub const CLEAR_DAY: Self = Self {
        zenith: [0.024, 0.058, 0.155],
        horizon: [0.150, 0.235, 0.360],
        solar_glow: [0.280, 0.220, 0.140],
        ground: [0.045, 0.050, 0.060],
    };

    /// Evaluates linear unit-white sky radiance along `direction` (`east, north, up`) for a sun at
    /// `sun_direction` (`east, north, up`) and linear `exposure_scale` (exact `f32` twin of
    /// `sample_analytic_sky` in `sky.wgsl`).
    #[must_use]
    pub fn sample(&self, direction: [f32; 3], sun_direction: [f32; 3], exposure_scale: f32) -> [f32; 3] {
        let dir = normalise3(direction);
        let sun = normalise3(sun_direction);
        let mu_s = sun[2];
        let day_t = ((mu_s + 0.12) / 0.42).clamp(0.0, 1.0);
        let day_s = day_t * day_t * (3.0 - 2.0 * day_t);
        let twilight = (1.0 - mu_s.abs() / 0.35).clamp(0.0, 1.0) * day_s;

        let up = dir[2].max(0.0);
        let down = (-dir[2]).max(0.0);
        let h = 1.0 - up;
        let h3 = h * h * h;

        let cos_theta = dot3(dir, sun).clamp(-1.0, 1.0);
        let forward_cos = (0.5 + 0.5 * cos_theta).clamp(0.0, 1.0);
        let mie = cos_theta.max(0.0);
        let m2 = mie * mie;
        let m4 = m2 * m2;
        let m8 = m4 * m4;
        let horiz_band = 1.0 / (1.0 + 6.0 * dir[2] * dir[2]);

        let az_mod = 0.92 + 0.16 * forward_cos;
        let glow_weight = 0.18 * forward_cos * horiz_band + 0.45 * m8 * (0.35 + 0.65 * horiz_band);
        let sunset_scale = twilight * forward_cos * horiz_band;
        let sunset_tint = [0.30 * sunset_scale, 0.12 * sunset_scale, 0.0];

        let ground_t = down / (down + 0.18);
        let night_floor = [0.0004_f32, 0.0006, 0.0012];
        let scale = exposure_scale.max(0.0);

        std::array::from_fn(|c| {
            let dome = (self.zenith[c] + (self.horizon[c] - self.zenith[c]) * h3) * az_mod;
            let upper = dome + self.solar_glow[c] * glow_weight + sunset_tint[c];
            let mixed = upper + (self.ground[c] - upper) * ground_t;
            let lit = mixed * day_s + night_floor[c] * (1.0 - day_s);
            lit.max(0.0) * scale
        })
    }
}

/// Moon disc configuration and second atmospheric light (`TASK-S21-30`, `atmosphere.md` §5.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoonDisc {
    /// Whether the Moon disc is rendered on uncovered sky pixels (`false` by default until a
    /// [`MoonState`] from [`cav_core::sky::SkyClock`] or manual configuration is enabled).
    pub enabled: bool,
    /// Unit direction vector from the observer toward the Moon in `(east, north, up)`.
    pub direction: [f32; 3],
    /// Apparent angular radius of the lunar disc in radians (`~0.00452` rad).
    pub angular_radius_rad: f32,
    /// Geocentric solar elongation in radians `[0, π]` (`0` = new Moon, `π` = full Moon).
    pub elongation_rad: f32,
    /// Whether Jensen (2001) Eq. 1 earthshine illuminates the night side (`true` by default; `false`
    /// serves as a failing control).
    pub earthshine: bool,
    /// Whether the Moon drives a second directional light source in [`AtmosphereGpu`] (`SkyViewLut`
    /// & `AerialPerspectiveLut`, `true` by default).
    pub atmosphere_light: bool,
}

impl Default for MoonDisc {
    fn default() -> Self {
        Self::OFF
    }
}

impl MoonDisc {
    /// Disabled Moon disc (`enabled: false`), preserving pre-`TASK-S21-30` output bit for bit.
    pub const OFF: Self = Self {
        enabled: false,
        direction: [0.0, 0.0, -1.0],
        angular_radius_rad: MOON_MEAN_ANGULAR_RADIUS_RAD as f32,
        elongation_rad: std::f32::consts::PI,
        earthshine: true,
        atmosphere_light: true,
    };

    /// Constructs an active [`MoonDisc`] directly from [`cav_core::sky::SkyClock::moon`].
    #[must_use]
    pub fn from_state(state: &MoonState) -> Self {
        Self {
            enabled: true,
            direction: normalise3(state.position.direction.to_f32()),
            angular_radius_rad: state.angular_radius_rad as f32,
            elongation_rad: state.elongation_rad as f32,
            earthshine: true,
            atmosphere_light: true,
        }
    }

    /// Computes `[E_moon / E_sun; 3]` for driving the Moon as a second directional light in the
    /// atmosphere (`[0.0; 3]` when disabled or `atmosphere_light == false`).
    #[must_use]
    pub fn atmosphere_irradiance_over_sun(&self) -> [f32; 3] {
        if !(self.enabled && self.atmosphere_light) {
            return [0.0; 3];
        }
        let dummy_state = MoonState {
            position: cav_core::sky::SkyPosition {
                direction: cav_core::Vec3::from_array(self.direction.map(f64::from)),
                altitude_deg: f64::from(self.direction[2]).clamp(-1.0, 1.0).asin().to_degrees(),
                azimuth_deg: 0.0,
            },
            distance_earth_radii: 60.268,
            angular_radius_rad: f64::from(self.angular_radius_rad),
            elongation_rad: f64::from(self.elongation_rad),
            illuminated_fraction: 0.5 * (1.0 - f64::from(self.elongation_rad).cos()),
            waxing: true,
        };
        moon_atmosphere_irradiance_over_sun(&dummy_state, self.earthshine)
    }

    fn effective_phase_terms(&self) -> (f64, f64, f64, f64) {
        let phase = (std::f64::consts::PI - f64::from(self.elongation_rad)).clamp(0.0, std::f64::consts::PI);
        let b = hapke_opposition_b(phase, HAPKE_G);
        let s = hapke_scattering_s(phase, HAPKE_T);
        let phi_ls = lommel_seeliger_phase_integral(phase);
        let earth_term = if self.earthshine {
            jensen_earthshine_w_m2(phase) / EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2
        } else {
            0.0
        };
        let bs = b * s;
        let sphere_mean_factor = 0.5 * bs * phi_ls + earth_term;
        (phase, bs, earth_term, sphere_mean_factor)
    }
}

/// Test-only failing controls for Sun and Moon discs (`TASK-S21-30`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiscControl {
    /// Physical analytic coverage, Neckel–Labs P5 limb darkening, `TransmittanceLut` dimming, and
    /// HDR splat rule (`sun_glare`).
    #[default]
    None,
    /// Paired failing control (`SD-1`): disables analytic coverage and HDR bloom splatting, using
    /// pixel-centre raster point sampling (`~330 %` pan flicker on sub-pixel discs).
    RasterisedNoSplat,
    /// Paired failing control (`SD-2`): forces a flat `1.0` limb-darkening table (`centre / mean == 1.0`).
    NoLimbDarkening,
    /// Paired failing control (`SD-3` / `SD-1` TOA reference): bypasses `TransmittanceLut`
    /// attenuation (`T = [1, 1, 1]`), eliminating sunset horizon reddening and returning exact
    /// top-of-atmosphere `(π / Ω) × Ω` flux.
    NoTransmittance,
}

/// Test-only failing controls for bright-star rendering (`TASK-S21-32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StarControl {
    /// Physical BSC5 catalogue, `B-V` Planckian chromaticity, `TransmittanceLut` extinction, and
    /// `TASK-S21-20` bilinear emitter splat rule.
    #[default]
    None,
    /// Paired failing control (`ST-5`): naive pixel-centre rasterised point (`r = 0.31 px`)
    /// without bilinear splatting (`~330–390 %` flux variation and flicker under sub-pixel pan).
    RasterisedNoSplat,
    /// Paired failing control (`ST-4`): bypasses `TransmittanceLut` extinction so low-elevation
    /// stars stay at `100 %` TOA flux instead of dimming by the LUT's extinction.
    NoTransmittance,
}

/// Single synthetic or catalogue star specimen used for isolated CPU/GPU tests (`TASK-S21-32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarSpecimen {
    /// Unit direction (either local ENU `(east, north, up)` when `is_local` is `true`, or J2000 ICRS).
    pub dir: [f32; 3],
    /// When `true`, `dir` is already in local ENU `(east, north, up)`.
    pub is_local: bool,
    /// Apparent visual magnitude `V` (e.g. `-1.46` for Sirius).
    pub v_mag: f32,
    /// Johnson `B - V` colour index (e.g. `0.00` for Sirius, `1.85` for Betelgeuse).
    pub b_v: f32,
}

/// Bright-star field configuration on [`Sky`] (`TASK-S21-32`, `atmosphere.md` §5.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarField {
    /// Whether catalogue stars are rendered onto the HDR sky (`false` in [`Sky::default`]; enabled
    /// automatically by `LookSpec::solar` / `--tod`).
    pub enabled: bool,
    /// Astronomical clock (`site` and UTC `when`) orienting the J2000 celestial sphere.
    pub clock: SkyClock,
    /// Naked-eye visual magnitude cut-off (`6.0` by default).
    pub max_magnitude: f32,
    /// Optional single-star override for isolated flux/pan/extinction tests (`None` = full BSC5).
    pub single_star: Option<StarSpecimen>,
    /// Test-only control (`StarControl::None` by default).
    pub control: StarControl,
}

impl Default for StarField {
    fn default() -> Self {
        Self::off()
    }
}

impl StarField {
    /// Default winter-night Beecroft astronomical clock (`2026-01-15T23:00:00Z`), placing Orion,
    /// Sirius, Capella, Aldebaran, and Polaris cleanly in the Oxford sky.
    #[must_use]
    pub fn default_clock() -> SkyClock {
        SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 1, 15, 23, 0, 0.0))
    }

    /// Stars disabled (`Sky::default()` keeps bare-sky parity tests untouched).
    #[must_use]
    pub fn off() -> Self {
        Self {
            enabled: false,
            clock: Self::default_clock(),
            max_magnitude: BRIGHT_STAR_MAGNITUDE_LIMIT,
            single_star: None,
            control: StarControl::None,
        }
    }

    /// Stars enabled with the full `V <= 6.0` BSC5 catalogue at [`Self::default_clock`].
    #[must_use]
    pub fn default_enabled() -> Self {
        Self { enabled: true, ..Self::off() }
    }
}

/// Solar altitude threshold (degrees) above which the spatial Milky Way radiance (`<= 1e-8` unit
/// whites, strictly below daytime `f16` / `sRGB8` quantisation) is gated off to skip generating
/// and uploading the `4096 × 2048` (`64 MiB`) equirectangular map in broad daylight.
pub const MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG: f32 = 2.0;

/// Milky Way diffuse equirectangular background configuration on [`Sky`] (`TASK-S21-33`,
/// `atmosphere.md` §5.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MilkyWayField {
    /// Whether the `Rgba16Float` equirectangular Milky Way map is evaluated on atmosphere-exiting
    /// rays (`false` in [`Sky::default`]; enabled automatically by `LookSpec::solar` / `--tod`).
    pub enabled: bool,
    /// Equirectangular resolution rung (`4096 × 2048` on desktop, `1024 × 512` on `wasm32`).
    pub rung: MilkyWayRung,
    /// Test-only failing control (`MilkyWayControl::None` by default).
    pub control: MilkyWayControl,
}

impl Default for MilkyWayField {
    fn default() -> Self {
        Self::off()
    }
}

impl MilkyWayField {
    /// Milky Way background disabled (`Sky::default()` keeps bare-sky parity tests untouched).
    #[must_use]
    pub const fn off() -> Self {
        Self { enabled: false, rung: MilkyWayRung::platform_default(), control: MilkyWayControl::None }
    }

    /// Milky Way background enabled at the platform default resolution (`4096 × 2048` desktop,
    /// `1024 × 512` web).
    #[must_use]
    pub const fn default_enabled() -> Self {
        Self { enabled: true, ..Self::off() }
    }

    /// Returns `true` when `sun_altitude_deg` is at or below [`MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG`]
    /// (twilight or night), skipping the `4096 × 2048` map in broad daylight where its luminance
    /// produces `0` sRGB8 codes (and mean Milky Way radiance is below `f16` smallest subnormal).
    #[must_use]
    pub const fn needed_for_solar_altitude(sun_altitude_deg: f32) -> bool {
        sun_altitude_deg <= MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG
    }
}

/// Configuration of the beauty look's sky dome (`Atmosphere` or `Analytic`) plus Sun and Moon
/// discs (`TASK-S21-30`), shared between the GPU sky pass and its CPU `f32` twin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    /// Active sky model (`SkyMode::Atmosphere` by default).
    pub mode: SkyMode,
    /// Spherical participating atmosphere medium for [`SkyMode::Atmosphere`]
    /// (`Atmosphere::clear_50km()` by default).
    pub atmosphere: Atmosphere,
    /// Analytic gradient parameters for [`SkyMode::Analytic`].
    pub analytic: AnalyticSky,
    /// Dimensionless linear exposure / pre-exposure multiplier (`1.0` at EV 0 daytime).
    pub exposure_scale: f32,
    /// Optional steradian-to-unit-white factor override (`None` uses [`UNIT_WHITE_PER_SR`] = `π`;
    /// `Some(1.0)` serves as `SKY-2`'s failing control that omits `π`).
    pub unit_white_per_sr_override: Option<f32>,
    /// Optional explicit observer altitude above the planet/ground surface, metres (`None` derives
    /// it from [`observer_height_for_scene`]).
    pub observer_height_override_m: Option<f32>,
    /// Whether uncovered background rays below the geometric horizon (`lat < lat_horiz`) include
    /// the sunlit-and-skylit Lambertian ground bounce and smooth horizon haze blend (`true` by
    /// default so finite `Patch` scenes never show a near-black void band below the horizon; `false`
    /// serves as `AP-4(b)`'s failing control reproducing the bare air-chord void).
    pub ground_bounce: bool,
    /// Shader fault control for `SKY-3` (`0` = physical ray reconstruction, `1` = mirror horizontal
    /// ray offset `sx -> -sx`).
    pub fault: u32,
    /// Shader fault control for `AP-5` (`0` = physical froxel lookup, `1` = mirror horizontal
    /// froxel coordinate `u -> 1 - u` in `aerial.wgsl`).
    pub aerial_fault: u32,
    /// Whether to draw the analytic Sun disc (`true` by default).
    pub sun_disc: bool,
    /// Apparent angular radius of the Sun disc in radians (default [`SUN_ANGULAR_RADIUS_RAD`]).
    pub sun_angular_radius_rad: f32,
    /// Whether solar limb darkening is active (`true` by default; `false` or
    /// [`DiscControl::NoLimbDarkening`] sets `centre / mean = 1.0`).
    pub limb_darkening: bool,
    /// Three-channel solar limb-darkening table (`LimbDarkeningTable::neckel_labs_p5()` by default).
    pub limb_table: LimbDarkeningTable,
    /// Photometric scale (`Photometry::DEFAULT`: `1.0` unit white = `1e5 lx`).
    pub photometry: Photometry,
    /// Moon disc configuration and second directional atmosphere light (`MoonDisc::OFF` by default).
    pub moon: MoonDisc,
    /// Test-only disc control (`DiscControl::None` by default).
    pub disc_control: DiscControl,
    /// Night-sky emission background components (`NightSky::JENSEN_2001` by default,
    /// `atmosphere.md` §5.4).
    pub night_sky: NightSky,
    /// Test-only twilight-to-night handover control (`HandoverControl::None` continuous by default).
    pub handover_control: HandoverControl,
    /// Bright-star catalogue field (`StarField::off()` by default; enabled by `LookSpec::solar`).
    pub stars: StarField,
    /// Equirectangular `Rgba16Float` Milky Way background (`MilkyWayField::off()` by default; enabled
    /// by `LookSpec::solar`).
    pub milky_way: MilkyWayField,
    /// Optional local exponential vertical and horizontal height-fog layer (`None` by default,
    /// preserving pre-height-fog output bit for bit).
    pub height_fog: Option<HeightFogParams>,
}

impl Default for Sky {
    fn default() -> Self {
        Self {
            mode: SkyMode::Atmosphere,
            atmosphere: Atmosphere::clear_50km(),
            analytic: AnalyticSky::CLEAR_DAY,
            exposure_scale: 1.0,
            unit_white_per_sr_override: None,
            observer_height_override_m: None,
            ground_bounce: true,
            fault: 0,
            aerial_fault: 0,
            sun_disc: true,
            sun_angular_radius_rad: SUN_ANGULAR_RADIUS_RAD as f32,
            limb_darkening: true,
            limb_table: LimbDarkeningTable::neckel_labs_p5(),
            photometry: Photometry::DEFAULT,
            moon: MoonDisc::OFF,
            disc_control: DiscControl::None,
            night_sky: NightSky::JENSEN_2001,
            handover_control: HandoverControl::None,
            stars: StarField::off(),
            milky_way: MilkyWayField::off(),
            height_fog: None,
        }
    }
}

impl Sky {
    /// Effective multiplier converting `SkyViewLut` (`L / E_sun`, `sr⁻¹`) into linear unit whites
    /// (`π * exposure_scale` unless overridden by a test control).
    #[must_use]
    pub fn lut_radiance_scale(&self) -> f32 {
        self.unit_white_per_sr_override.unwrap_or(UNIT_WHITE_PER_SR) * self.exposure_scale.max(0.0)
    }

    /// Resolves the observer altitude (metres above `R_g`) for `(scene, camera)`.
    #[must_use]
    pub fn observer_height_m(&self, scene: &SceneSpec, camera: &Camera) -> f32 {
        self.observer_height_override_m.unwrap_or_else(|| observer_height_for_scene(scene, camera))
    }

    /// Evaluates linear unit-white sky radiance along `direction` (`east, north, up`), reading
    /// `sky_view` in [`SkyMode::Atmosphere`] and [`AnalyticSky::sample`] in [`SkyMode::Analytic`].
    #[must_use]
    pub fn sample_linear(
        &self,
        sky_view: Option<&SkyViewLut>,
        observer_height_m: f32,
        direction: [f32; 3],
        sun_direction: [f32; 3],
    ) -> [f32; 3] {
        self.sample_linear_with_atmosphere(
            &self.atmosphere,
            sky_view,
            observer_height_m,
            direction,
            sun_direction,
        )
    }

    /// [`Self::sample_linear`] evaluated against an explicit effective [`Atmosphere`] (for example
    /// [`Atmosphere::with_fog_density`] when `Daylight::fog_density > 0`).
    #[must_use]
    pub fn sample_linear_with_atmosphere(
        &self,
        atm: &Atmosphere,
        sky_view: Option<&SkyViewLut>,
        observer_height_m: f32,
        direction: [f32; 3],
        sun_direction: [f32; 3],
    ) -> [f32; 3] {
        self.sample_linear_with_luts(atm, sky_view, None, observer_height_m, direction, sun_direction)
    }

    /// [`Self::sample_linear_with_atmosphere`] with an explicit [`TransmittanceLut`] for exact
    /// Sun & Moon disc dimming (exact point-sampled twin of `sky.wgsl`).
    #[must_use]
    pub fn sample_linear_with_luts(
        &self,
        atm: &Atmosphere,
        sky_view: Option<&SkyViewLut>,
        transmittance: Option<&TransmittanceLut>,
        observer_height_m: f32,
        direction: [f32; 3],
        sun_direction: [f32; 3],
    ) -> [f32; 3] {
        let sky_rgb =
            self.sample_sky_only(atm, sky_view, transmittance, observer_height_m, direction, sun_direction);
        let dir = normalise3(direction);
        let sun = normalise3(sun_direction);
        let disc_rgb = self.sample_discs_point_twin(atm, transmittance, observer_height_m, dir, sun);
        let linear = [sky_rgb[0] + disc_rgb[0], sky_rgb[1] + disc_rgb[1], sky_rgb[2] + disc_rgb[2]];
        if let Some(hf) = self.height_fog.filter(HeightFogParams::is_on) {
            hf.apply_sky(dir, linear)
        } else {
            linear
        }
    }

    /// Exact `f32` CPU twin of `sky_stars.wgsl`: projects enabled stars onto `camera.size` and
    /// accumulates bilinear splats (or `StarControl::RasterisedNoSplat`) into `out_buf` (`width *
    /// height` linear RGB pixel-whites).
    pub fn splat_stars_cpu_twin(
        &self,
        atm: &Atmosphere,
        transmittance: Option<&TransmittanceLut>,
        camera: &SkyCamera,
        out_buf: &mut [[f32; 3]],
    ) {
        if !self.stars.enabled {
            return;
        }
        let vp_w = camera.size[0] as i32;
        let vp_h = camera.size[1] as i32;
        if vp_w <= 0 || vp_h <= 0 {
            return;
        }
        let r2 = dot3(camera.right_scaled, camera.right_scaled);
        let u2 = dot3(camera.up_scaled, camera.up_scaled);
        if !r2.is_finite() || r2 <= 0.0 || !u2.is_finite() || u2 <= 0.0 {
            return;
        }
        let r_len = r2.sqrt();
        let u_len = u2.sqrt();
        let inv_w = 1.0 / (vp_w as f32);
        let inv_h = 1.0 / (vp_h as f32);
        let d_area_tan = (2.0 * r_len * inv_w) * (2.0 * u_len * inv_h);
        let sin_horiz =
            horizon_cos_f32(atm.ground_radius_m as f32, camera.observer_height_m).clamp(-1.0, 0.0);
        let mat = star_icrs_to_local_matrix(self.stars.clock);

        let mut push_star = |dir_raw: [f32; 3], is_local: bool, toa_flux: [f32; 3]| {
            let d0 = if is_local {
                dir_raw
            } else {
                [
                    mat[0][0] * dir_raw[0] + mat[0][1] * dir_raw[1] + mat[0][2] * dir_raw[2],
                    mat[1][0] * dir_raw[0] + mat[1][1] * dir_raw[1] + mat[1][2] * dir_raw[2],
                    mat[2][0] * dir_raw[0] + mat[2][1] * dir_raw[1] + mat[2][2] * dir_raw[2],
                ]
            };
            let d = normalise3(d0);
            if d[2] < sin_horiz {
                return;
            }
            let d_fwd = dot3(d, camera.forward);
            if d_fwd <= 0.05 {
                return;
            }
            let sx = dot3(d, camera.right_scaled) / (d_fwd * r2);
            let sy = dot3(d, camera.up_scaled) / (d_fwd * u2);
            let cx = 0.5 * (sx + 1.0) * (vp_w as f32);
            let cy = 0.5 * (1.0 - sy) * (vp_h as f32);
            let omega_px = (d_area_tan * d_fwd * d_fwd * d_fwd).max(1.0e-18);
            let t_base = if self.stars.control == StarControl::NoTransmittance {
                [1.0; 3]
            } else {
                self.effective_transmittance(atm, transmittance, camera.observer_height_m, d[2])
            };
            let t_fog = self.height_fog.filter(HeightFogParams::is_on).map_or(1.0, |hf| {
                hf.transmittance(hf.eye_world_z, d[2], crate::aerial::SKY_HEIGHT_FOG_DISTANCE_M)
            });
            let t_rgb = [t_base[0] * t_fog, t_base[1] * t_fog, t_base[2] * t_fog];
            let scale = self.exposure_scale.max(0.0) / omega_px;
            let flux_px = [
                (toa_flux[0] * t_rgb[0] * scale).max(0.0),
                (toa_flux[1] * t_rgb[1] * scale).max(0.0),
                (toa_flux[2] * t_rgb[2] * scale).max(0.0),
            ];
            let max_flux = flux_px[0].max(flux_px[1]).max(flux_px[2]);
            if max_flux <= 1.0e-9 {
                return;
            }
            if self.stars.control == StarControl::RasterisedNoSplat {
                let px = cx.floor() as i32;
                let py = cy.floor() as i32;
                if px < 0 || py < 0 || px >= vp_w || py >= vp_h {
                    return;
                }
                let dx = (px as f32 + 0.5) - cx;
                let dy = (py as f32 + 0.5) - cy;
                if dx * dx + dy * dy > STAR_RASTER_RADIUS_PX * STAR_RASTER_RADIUS_PX {
                    return;
                }
                let area_r = std::f32::consts::PI * STAR_RASTER_RADIUS_PX * STAR_RASTER_RADIUS_PX;
                let peak = flux_px.map(|v| (v / area_r).min(FRAMEBUFFER_CAP));
                let idx = (py as usize) * (vp_w as usize) + (px as usize);
                out_buf[idx][0] += peak[0];
                out_buf[idx][1] += peak[1];
                out_buf[idx][2] += peak[2];
                return;
            }
            let fp_side = cav_core::photometry::splat_footprint(max_flux).min(STAR_SPLAT_SIDE_MAX);
            let fp_f = fp_side as f32;
            let i0 = (cx - 0.5 * fp_f).floor() as i32;
            let j0 = (cy - 0.5 * fp_f).floor() as i32;
            let fx = ((cx - 0.5 * fp_f) - i0 as f32).clamp(0.0, 1.0);
            let fy = ((cy - 0.5 * fp_f) - j0 as f32).clamp(0.0, 1.0);
            let fp_i = fp_side as i32;
            for dy in 0..=fp_i {
                let py = j0 + dy;
                if py < 0 || py >= vp_h {
                    continue;
                }
                let wy = if dy == 0 {
                    1.0 - fy
                } else if dy == fp_i {
                    fy
                } else {
                    1.0
                } / fp_f;
                for dx in 0..=fp_i {
                    let px = i0 + dx;
                    if px < 0 || px >= vp_w {
                        continue;
                    }
                    let wx = if dx == 0 {
                        1.0 - fx
                    } else if dx == fp_i {
                        fx
                    } else {
                        1.0
                    } / fp_f;
                    let w = wx * wy;
                    let idx = (py as usize) * (vp_w as usize) + (px as usize);
                    out_buf[idx][0] += (flux_px[0] * w).min(FRAMEBUFFER_CAP);
                    out_buf[idx][1] += (flux_px[1] * w).min(FRAMEBUFFER_CAP);
                    out_buf[idx][2] += (flux_px[2] * w).min(FRAMEBUFFER_CAP);
                }
            }
        };

        if let Some(s) = self.stars.single_star {
            let flux = star_toa_flux_rgb_uw_sr(f64::from(s.v_mag), f64::from(s.b_v), self.photometry);
            push_star(s.dir, s.is_local, flux);
        } else {
            for e in bright_star_catalogue() {
                if e.v_mag > self.stars.max_magnitude {
                    continue;
                }
                let eq = star_icrs_at_epoch(e, self.stars.clock.when);
                let flux = star_toa_flux_rgb_uw_sr(f64::from(e.v_mag), f64::from(e.b_v), self.photometry);
                push_star([eq.x as f32, eq.y as f32, eq.z as f32], false, flux);
            }
        }
    }

    /// Evaluates the full pixel sky + analytic Sun & Moon disc radiance (`f32` CPU twin of `fs_sky`
    /// in `sky.wgsl`) for integer pixel `(px, py)` in `camera`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_pixel_linear_with_luts(
        &self,
        atm: &Atmosphere,
        sky_view: Option<&SkyViewLut>,
        transmittance: Option<&TransmittanceLut>,
        camera: &SkyCamera,
        px: u32,
        py: u32,
        sun_direction: [f32; 3],
    ) -> [f32; 3] {
        let dir = camera.pixel_ray_with_fault(px, py, self.fault);
        let sky_rgb =
            self.sample_sky_only(atm, sky_view, transmittance, camera.observer_height_m, dir, sun_direction);
        let sun = normalise3(sun_direction);
        let disc_rgb = self.sample_discs_pixel_twin(atm, transmittance, camera, [px, py], dir, sun);
        let linear = [sky_rgb[0] + disc_rgb[0], sky_rgb[1] + disc_rgb[1], sky_rgb[2] + disc_rgb[2]];
        if let Some(hf) = self.height_fog.filter(HeightFogParams::is_on) {
            let z0 = if hf.ortho_z_scales[0] >= 0.5 {
                let inv_w = 1.0 / (camera.size[0].max(1) as f32);
                let inv_h = 1.0 / (camera.size[1].max(1) as f32);
                let u = (px as f32 + 0.5) * inv_w;
                let v = (py as f32 + 0.5) * inv_h;
                let mut sx = 2.0 * u - 1.0;
                if self.fault >= 1 {
                    sx = -sx;
                }
                let sy = 1.0 - 2.0 * v;
                hf.eye_world_z + sx * hf.ortho_z_scales[1] + sy * hf.ortho_z_scales[2]
            } else {
                hf.eye_world_z
            };
            hf.apply(linear, dir, z0, crate::aerial::SKY_HEIGHT_FOG_DISTANCE_M)
        } else {
            linear
        }
    }

    fn sample_sky_only(
        &self,
        atm: &Atmosphere,
        sky_view: Option<&SkyViewLut>,
        transmittance: Option<&TransmittanceLut>,
        observer_height_m: f32,
        direction: [f32; 3],
        sun_direction: [f32; 3],
    ) -> [f32; 3] {
        match (self.mode, sky_view) {
            (SkyMode::Atmosphere, Some(lut)) => {
                let scale = self.lut_radiance_scale();
                let exposure = self.exposure_scale.max(0.0);
                sample_sky_view_lut_twin(
                    self,
                    lut,
                    transmittance,
                    atm,
                    observer_height_m,
                    direction,
                    sun_direction,
                    scale,
                    exposure,
                )
            }
            _ => {
                let mut rgb = self.analytic.sample(direction, sun_direction, self.exposure_scale);
                if self.milky_way.enabled {
                    let dir = normalise3(direction);
                    let ground_r = atm.ground_radius_m as f32;
                    let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
                    let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
                    let sin_horiz = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0);
                    if dir[2] >= sin_horiz {
                        let mw = self.sample_milky_way_uw(dir);
                        let exp = self.exposure_scale.max(0.0);
                        for c in 0..3 {
                            rgb[c] += mw[c] * exp;
                        }
                    }
                }
                rgb
            }
        }
    }

    fn sample_milky_way_uw(&self, dir_local: [f32; 3]) -> [f32; 3] {
        if !self.milky_way.enabled {
            return [0.0; 3];
        }
        let map = cached_milky_way_map(self.milky_way.rung, self.photometry, self.milky_way.control);
        let gal = if self.milky_way.control == MilkyWayControl::Unrotated {
            dir_local
        } else {
            let m = local_to_galactic_matrix(self.stars.clock);
            [
                m[0][0] * dir_local[0] + m[0][1] * dir_local[1] + m[0][2] * dir_local[2],
                m[1][0] * dir_local[0] + m[1][1] * dir_local[1] + m[1][2] * dir_local[2],
                m[2][0] * dir_local[0] + m[2][1] * dir_local[1] + m[2][2] * dir_local[2],
            ]
        };
        map.sample_galactic_uw(gal)
    }

    fn sky_transmittance_raw(
        &self,
        atm: &Atmosphere,
        transmittance: Option<&TransmittanceLut>,
        observer_height_m: f32,
        mu: f32,
    ) -> [f32; 3] {
        if self.mode != SkyMode::Atmosphere {
            return [1.0; 3];
        }
        if let Some(lut) = transmittance {
            let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
            let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
            return lut.sample(atm, h0, mu);
        }
        let ground_r = atm.ground_radius_m as f32;
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
        if mu < horizon_cos_f32(ground_r, h0) {
            return [0.0; 3];
        }
        let ray_len = ray_top_distance_f32(ground_r, atm.top_radius_m as f32, h0, mu);
        const STEPS: u32 = 32;
        let dt = ray_len / STEPS as f32;
        let mut tau = [0.0_f32; 3];
        for s in 0..STEPS {
            let t = (s as f32 + 0.5) * dt;
            let h = altitude_along_ray_f32(ground_r, h0, mu, t);
            let ext = atm.extinction_at_m(f64::from(h));
            for c in 0..3 {
                tau[c] += (ext[c] as f32) * dt;
            }
        }
        [(-tau[0]).exp(), (-tau[1]).exp(), (-tau[2]).exp()]
    }

    fn effective_transmittance(
        &self,
        atm: &Atmosphere,
        transmittance: Option<&TransmittanceLut>,
        observer_height_m: f32,
        mu: f32,
    ) -> [f32; 3] {
        if self.mode != SkyMode::Atmosphere || self.disc_control == DiscControl::NoTransmittance {
            return [1.0; 3];
        }
        self.sky_transmittance_raw(atm, transmittance, observer_height_m, mu)
    }

    fn effective_limb_enabled(&self) -> bool {
        self.limb_darkening && self.disc_control != DiscControl::NoLimbDarkening
    }

    fn effective_sun_uniform_radiance(&self) -> f32 {
        let r_rad = f64::from(self.sun_angular_radius_rad.max(1.0e-7));
        (sun_uniform_radiance(self.photometry, r_rad) as f32) * self.exposure_scale.max(0.0)
    }

    fn sample_discs_point_twin(
        &self,
        atm: &Atmosphere,
        transmittance: Option<&TransmittanceLut>,
        observer_height_m: f32,
        dir: [f32; 3],
        sun: [f32; 3],
    ) -> [f32; 3] {
        let mut out = [0.0_f32; 3];
        let mut sun_cov = 0.0_f32;
        if self.sun_disc && self.sun_angular_radius_rad > 0.0 {
            let dot_s = dot3(dir, sun).clamp(-1.0, 1.0);
            let ang = dot_s.acos();
            if ang <= self.sun_angular_radius_rad {
                sun_cov = 1.0;
                let sin_r = self.sun_angular_radius_rad.sin().max(1.0e-7);
                let sin_a = ang.sin();
                let r = (sin_a / sin_r).clamp(0.0, 1.0);
                let mu = (1.0 - r * r).max(0.0).sqrt();
                let limb = if self.effective_limb_enabled() { self.limb_table.sample(mu) } else { [1.0; 3] };
                let t = self.effective_transmittance(atm, transmittance, observer_height_m, dir[2]);
                let base = self.effective_sun_uniform_radiance();
                for c in 0..3 {
                    out[c] += t[c] * limb[c] * base;
                }
            }
        }
        if self.moon.enabled && self.moon.angular_radius_rad > 0.0 {
            let moon_dir = normalise3(self.moon.direction);
            let dot_m = dot3(dir, moon_dir).clamp(-1.0, 1.0);
            let ang = dot_m.acos();
            if ang <= self.moon.angular_radius_rad {
                let (u, v, m) = disc_tangent_basis(moon_dir);
                let tan_r = self.moon.angular_radius_rad.tan().max(1.0e-7);
                let w = dot_m.max(1.0e-5);
                let mut x = dot3(dir, u) / (w * tan_r);
                let mut y = dot3(dir, v) / (w * tan_r);
                let r2 = x * x + y * y;
                if r2 > 1.0 {
                    let inv = 1.0 / r2.sqrt();
                    x *= inv;
                    y *= inv;
                }
                let z_sph = (1.0 - (x * x + y * y)).max(0.0).sqrt();
                let normal = normalise3([
                    x * u[0] + y * v[0] - z_sph * m[0],
                    x * u[1] + y * v[1] - z_sph * m[1],
                    x * u[2] + y * v[2] - z_sph * m[2],
                ]);
                let cos_i = dot3(normal, sun);
                let cos_r = z_sph;
                let (_, bs, earth_term, _) = self.moon.effective_phase_terms();
                let sun_term =
                    if cos_i > 0.0 && cos_r > 0.0 { (bs as f32) * (cos_i / (cos_i + cos_r)) } else { 0.0 };
                let factor = sun_term + earth_term as f32;
                let t = self.effective_transmittance(atm, transmittance, observer_height_m, dir[2]);
                let full_toa =
                    full_moon_toa_radiance(self.photometry).map(|c| c * self.exposure_scale.max(0.0));
                for c in 0..3 {
                    out[c] += full_toa[c] * t[c] * factor * (1.0 - sun_cov);
                }
            }
        }
        out
    }

    fn sample_discs_pixel_twin(
        &self,
        atm: &Atmosphere,
        transmittance: Option<&TransmittanceLut>,
        camera: &SkyCamera,
        [px, py]: [u32; 2],
        ray_c: [f32; 3],
        sun: [f32; 3],
    ) -> [f32; 3] {
        let mut sun_rgb = [0.0_f32; 3];
        let mut sun_cov = 0.0_f32;
        if self.sun_disc && self.sun_angular_radius_rad > 0.0 {
            let (cov, limb_cov) = disc_pixel_sun_limb_twin(
                camera,
                px,
                py,
                self.fault,
                self.disc_control == DiscControl::RasterisedNoSplat,
                self.effective_limb_enabled(),
                &self.limb_table,
                ray_c,
                sun,
                self.sun_angular_radius_rad,
            );
            if cov > 0.0 {
                sun_cov = cov;
                let t = self.effective_transmittance(atm, transmittance, camera.observer_height_m, ray_c[2]);
                let base = self.effective_sun_uniform_radiance();
                for c in 0..3 {
                    sun_rgb[c] = t[c] * limb_cov[c] * base;
                }
            }
        }

        let mut moon_rgb = [0.0_f32; 3];
        if self.moon.enabled && self.moon.angular_radius_rad > 0.0 {
            let moon_dir = normalise3(self.moon.direction);
            let res = disc_pixel_coverage_twin(
                camera,
                px,
                py,
                self.fault,
                self.disc_control == DiscControl::RasterisedNoSplat,
                ray_c,
                moon_dir,
                self.moon.angular_radius_rad,
            );
            if res.cov > 0.0 {
                let t = self.effective_transmittance(atm, transmittance, camera.observer_height_m, ray_c[2]);
                let (u, v, m) = disc_tangent_basis(moon_dir);
                let mut x = res.q_ov[0];
                let mut y = res.q_ov[1];
                let r2 = x * x + y * y;
                if r2 > 1.0 {
                    let inv = 1.0 / r2.sqrt();
                    x *= inv;
                    y *= inv;
                }
                let z_sph = (1.0 - (x * x + y * y)).max(0.0).sqrt();
                let normal = normalise3([
                    x * u[0] + y * v[0] - z_sph * m[0],
                    x * u[1] + y * v[1] - z_sph * m[1],
                    x * u[2] + y * v[2] - z_sph * m[2],
                ]);
                let cos_i = dot3(normal, sun);
                let cos_r = z_sph;
                let (_, bs, earth_term, sphere_mean) = self.moon.effective_phase_terms();
                let sun_term =
                    if cos_i > 0.0 && cos_r > 0.0 { (bs as f32) * (cos_i / (cos_i + cos_r)) } else { 0.0 };
                let local_factor = sun_term + earth_term as f32;
                let w_sub = ((res.h_px - 0.5) / 0.5).clamp(0.0, 1.0);
                let factor = local_factor + (sphere_mean as f32 - local_factor) * w_sub;
                let full_toa =
                    full_moon_toa_radiance(self.photometry).map(|c| c * self.exposure_scale.max(0.0));
                for c in 0..3 {
                    moon_rgb[c] = full_toa[c] * t[c] * (factor * res.cov);
                }
            }
        }
        [
            sun_rgb[0] + moon_rgb[0] * (1.0 - sun_cov),
            sun_rgb[1] + moon_rgb[1] * (1.0 - sun_cov),
            sun_rgb[2] + moon_rgb[2] * (1.0 - sun_cov),
        ]
    }

    /// Evaluates finished linear RGB written to the `Rgba8UnormSrgb` framebuffer along `direction`
    /// (`sample_linear`, followed by [`daylight::tone`] when `tone_map` is `true`).
    #[must_use]
    pub fn sample_finished(
        &self,
        sky_view: Option<&SkyViewLut>,
        observer_height_m: f32,
        direction: [f32; 3],
        sun_direction: [f32; 3],
        tone_map: bool,
    ) -> [f32; 3] {
        let linear = self.sample_linear(sky_view, observer_height_m, direction, sun_direction);
        finish_sky_colour(linear, tone_map)
    }

    /// Cheap O(1) horizon colour along `camera_forward` (projected toward the horizontal plane)
    /// used for `Globals.background` so the non-voxel infinite floor grid (`fs_ground`) fades
    /// smoothly toward the horizon sky.
    #[must_use]
    pub fn horizon_clear_colour(
        &self,
        camera_forward: [f32; 3],
        sun_direction: [f32; 3],
        tone_map: bool,
    ) -> [f32; 3] {
        let horiz = {
            let xy2 = camera_forward[0] * camera_forward[0] + camera_forward[1] * camera_forward[1];
            if xy2 > 1.0e-12 {
                let inv = 1.0 / xy2.sqrt();
                [camera_forward[0] * inv, camera_forward[1] * inv, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            }
        };
        let linear = self.analytic.sample(horiz, sun_direction, self.exposure_scale);
        finish_sky_colour(linear, tone_map)
    }
}

/// Applies the optional Khronos PBR Neutral tone curve (`daylight::tone`) and clamps negative
/// rounding noise to `0.0`, matching the end of `fs_sky` in `sky.wgsl`.
#[must_use]
pub fn finish_sky_colour(linear: [f32; 3], tone_map: bool) -> [f32; 3] {
    let out = if tone_map { daylight::tone(linear) } else { linear };
    out.map(|v| v.max(0.0))
}

/// Camera altitude (metres above ground, clamped to `>= DEFAULT_OBSERVER_HEIGHT_M`) for sky-dome
/// evaluation: uses [`scene_camera_altitude`] on `Sphere` and `Plane` bases, and
/// [`DEFAULT_OBSERVER_HEIGHT_M`] (`1.6 m`) on `Patch` or baseless scenes so `K2` shifted-origin
/// scenes stay local-frame invariant.
#[must_use]
pub fn observer_height_for_scene(scene: &SceneSpec, camera: &Camera) -> f32 {
    let h = scene_camera_altitude(scene, camera.origin + camera.eye) as f32;
    h.max(DEFAULT_OBSERVER_HEIGHT_M)
}

/// Exact `f32` camera ray basis for [`SkyUniform`] and its CPU twin, supporting both perspective
/// and orthographic [`Camera`]s without matrix-inversion singularities or `±90°` pitch gimbal lock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyCamera {
    /// Viewport size in pixels, `[width, height]` (each `>= 1`).
    pub size: [u32; 2],
    /// Observer altitude above the planet/ground surface, metres (`>= 0`).
    pub observer_height_m: f32,
    /// Unit forward direction in world `(east, north, up)`.
    pub forward: [f32; 3],
    /// Right vector scaled by `tan(fov_x / 2)` in perspective, `[0.0; 3]` in orthographic.
    pub right_scaled: [f32; 3],
    /// Up vector scaled by `tan(fov_y / 2)` in perspective, `[0.0; 3]` in orthographic.
    pub up_scaled: [f32; 3],
}

impl SkyCamera {
    /// Builds the `f32` ray-reconstruction basis from `camera` and `size` (`[width, height]`).
    #[must_use]
    pub fn of(camera: &Camera, size: [u32; 2], observer_height_m: f32) -> Self {
        let width = size[0].max(1);
        let height = size[1].max(1);
        let aspect = f64::from(width) / f64::from(height);
        let forward = normalise3(camera.forward.to_f32());
        // In `Camera::with_depth24_altitude`, perspective cameras always have `near > 0` while
        // orthographic cameras always have `near = -far < 0` (parallel rays along `forward`).
        let (right_scaled, up_scaled) = if camera.near > 0.0 {
            let slope = (0.5 * FOV_Y_DEGREES).to_radians().tan() * (FRAMING_ASPECT / aspect).max(1.0);
            let tan_y = slope as f32;
            let tan_x = (slope * aspect) as f32;
            let right = camera.right.to_f32();
            let up = camera.up.to_f32();
            (scale3(right, tan_x), scale3(up, tan_y))
        } else {
            ([0.0; 3], [0.0; 3])
        };
        Self {
            size: [width, height],
            observer_height_m: observer_height_m.max(0.0),
            forward,
            right_scaled,
            up_scaled,
        }
    }

    /// Converts to [`AerialCamera`] for [`AtmosphereGpu::rebuild_timed`] / [`cav_core::atmosphere::AtmosphereLuts::build`].
    #[must_use]
    pub fn to_aerial_camera(&self) -> AerialCamera {
        AerialCamera {
            observer_height_m: self.observer_height_m,
            forward: self.forward,
            right_scaled: self.right_scaled,
            up_scaled: self.up_scaled,
            max_distance_m: DEFAULT_AERIAL_MAX_DISTANCE_M,
        }
    }

    /// Reconstructs the unit world ray direction `(east, north, up)` at pixel centre `(px, py)`
    /// (`px ∈ 0..width`, `py ∈ 0..height`, top-to-bottom), matching `fs_sky` in `sky.wgsl`.
    #[must_use]
    pub fn pixel_ray(&self, px: u32, py: u32) -> [f32; 3] {
        self.pixel_ray_with_fault(px, py, 0)
    }

    /// [`Self::pixel_ray`] with optional shader fault (`fault = 1` mirrors horizontal `sx`).
    #[must_use]
    pub fn pixel_ray_with_fault(&self, px: u32, py: u32, fault: u32) -> [f32; 3] {
        let inv_w = 1.0 / (self.size[0].max(1) as f32);
        let inv_h = 1.0 / (self.size[1].max(1) as f32);
        let u = (px as f32 + 0.5) * inv_w;
        let v = (py as f32 + 0.5) * inv_h;
        let mut sx = 2.0 * u - 1.0;
        if fault >= 1 {
            sx = -sx;
        }
        let sy = 1.0 - 2.0 * v;
        normalise3([
            self.forward[0] + sx * self.right_scaled[0] + sy * self.up_scaled[0],
            self.forward[1] + sx * self.right_scaled[1] + sy * self.up_scaled[1],
            self.forward[2] + sx * self.right_scaled[2] + sy * self.up_scaled[2],
        ])
    }
}

/// 1520-byte uniform block uploaded to `@group(0) @binding(0)` of `sky.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SkyUniform {
    /// `[cam_forward.x, cam_forward.y, cam_forward.z, 1 / width]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.x, cam_right_scaled.y, cam_right_scaled.z, 1 / height]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.x, cam_up_scaled.y, cam_up_scaled.z, lat_horiz]`.
    pub cam_up: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, lut_radiance_scale]`.
    pub sun_scale: [f32; 4],
    /// `[zenith.r, zenith.g, zenith.b, exposure_scale]`.
    pub analytic_zenith: [f32; 4],
    /// `[horizon.r, horizon.g, horizon.b, mode]`.
    pub analytic_horizon: [f32; 4],
    /// `[solar_glow.r, solar_glow.g, solar_glow.b, tone_map]`.
    pub analytic_glow: [f32; 4],
    /// `[ground.r, ground.g, ground.b, fault]`.
    pub analytic_ground: [f32; 4],
    /// `[ground_albedo.r, ground_albedo.g, ground_albedo.b, 0.0]`.
    pub atmo_ground_albedo: [f32; 4],
    /// `[t_sun_ground * max(mu_s, 0) / π (rgb), 0.0]`, `sr⁻¹`.
    pub atmo_direct_over_pi: [f32; 4],
    /// `[ext_sea_level (rgb, m⁻¹), 0.0]`.
    pub atmo_ext_ground: [f32; 4],
    /// `[r0 (m), dg0 (m²), sin_horiz, ground_bounce (1.0 or 0.0)]`.
    pub atmo_horizon: [f32; 4],
    /// `[top_r^2 (m²), x_r, d_min (m), d_max (m)]` for `TransmittanceLut` lookup.
    pub atmo_trans: [f32; 4],
    /// `[sun_tan_r, sun_uniform_rad, sun_disc_on (0/1), limb_on (0/1)]`.
    pub sun_disc_params: [f32; 4],
    /// `[splat_mode_active (0/1), raster_only (0/1), hdr_linear (0/1), no_transmittance (0/1)]`.
    pub disc_controls: [f32; 4],
    /// `[moon_dir.x, moon_dir.y, moon_dir.z, moon_tan_r]`.
    pub moon_dir_tan: [f32; 4],
    /// `[moon_on (0/1), hapke_b_times_s, earth_term, sphere_mean_factor]`.
    pub moon_phase: [f32; 4],
    /// `[full_toa_r, full_toa_g, full_toa_b, 0.0]`.
    pub moon_full_toa: [f32; 4],
    /// `[threshold_px, glare_scale, framebuffer_cap, sun_angular_radius_rad]`.
    pub disc_splat_params: [f32; 4],
    /// `[moon_angular_radius_rad, moon_light_on (0/1), night_ground_mean_uw, 0.0]`.
    pub disc_splat_extra: [f32; 4],
    /// `[airglow_uw, broadband_uw, van_rhijn_ratio_sq, handover_hard_switch_minus18 (0/1)]`.
    pub night_sky: [f32; 4],
    /// Precomputed Sun disc tangent basis `u` axis (`[u.x, u.y, u.z, 0.0]`).
    pub sun_u: [f32; 4],
    /// Precomputed Sun disc tangent basis `v` axis (`[v.x, v.y, v.z, 0.0]`).
    pub sun_v: [f32; 4],
    /// Precomputed Moon disc tangent basis `u` axis (`[u.x, u.y, u.z, 0.0]`).
    pub moon_u: [f32; 4],
    /// Precomputed Moon disc tangent basis `v` axis (`[v.x, v.y, v.z, 0.0]`).
    pub moon_v: [f32; 4],
    /// `[r, g, b, 0.0]` Neckel–Labs P5 solar limb-darkening table at `μ = i / 64` across `[0, 1]`.
    pub limb_table: [[f32; 4]; LIMB_TABLE_LEN],
    /// `[sigma0 (m⁻¹), base_altitude_m (m), inv_scale_height (m⁻¹), max_opacity (0..1)]`.
    pub height_fog0: [f32; 4],
    /// `[eye_world_z (m), sun_inscatter (0..1), anisotropy_g (0..0.85), is_ortho (0|1)]`.
    pub height_fog1: [f32; 4],
    /// `[amb.r, amb.g, amb.b, 0.0]` linear ambient fog in-scatter radiance (unit whites).
    pub height_fog_ambient: [f32; 4],
    /// `[sun.r, sun.g, sun.b, ortho_right_z_half_w]` linear directional radiance & ortho x-z slope.
    pub height_fog_sun: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, ortho_up_z_half_h]` unit light dir & ortho y-z slope.
    pub height_fog_sun_dir: [f32; 4],
}

const _: () = assert!(size_of::<SkyUniform>() == 95 * 16);

impl SkyUniform {
    /// Lowers `(sky, camera, sun_direction, tone_map)` into the exact `f32` uniform layout read by
    /// `sky.wgsl`.
    #[must_use]
    pub fn of(sky: &Sky, camera: &SkyCamera, sun_direction: [f32; 3], tone_map: bool) -> Self {
        Self::of_with_atmosphere(sky, &sky.atmosphere, camera, sun_direction, tone_map)
    }

    /// [`Self::of`] lowered from an explicit effective [`Atmosphere`] (such as
    /// [`Atmosphere::with_fog_density`]).
    #[must_use]
    pub fn of_with_atmosphere(
        sky: &Sky,
        atm: &Atmosphere,
        camera: &SkyCamera,
        sun_direction: [f32; 3],
        tone_map: bool,
    ) -> Self {
        Self::of_with_atmosphere_and_route(sky, atm, camera, sun_direction, tone_map, false)
    }

    /// [`Self::of_with_atmosphere`] with `hdr_linear = true` when drawing into the `Rgba16Float`
    /// HDR route (`TASK-S21-17`), encoding `analytic_glow[3] = 2.0` when `tone_map` is `true` so
    /// `fs_sky` writes pre-tone linear radiance for the per-sample final pass.
    #[must_use]
    pub fn of_with_atmosphere_and_route(
        sky: &Sky,
        atm: &Atmosphere,
        camera: &SkyCamera,
        sun_direction: [f32; 3],
        tone_map: bool,
        hdr_linear: bool,
    ) -> Self {
        Self::of_with_atmosphere_route_and_splat(sky, atm, camera, sun_direction, tone_map, hdr_linear, None)
    }

    /// [`Self::of_with_atmosphere_and_route`] with optional HDR bloom splat parameters
    /// `Some([threshold_px, glare_scale])`.
    #[must_use]
    pub fn of_with_atmosphere_route_and_splat(
        sky: &Sky,
        atm: &Atmosphere,
        camera: &SkyCamera,
        sun_direction: [f32; 3],
        tone_map: bool,
        hdr_linear: bool,
        splat_params: Option<[f32; 2]>,
    ) -> Self {
        let ground_r = atm.ground_radius_m as f32;
        let top_r = atm.top_radius_m as f32;
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h_max = ((atm.top_radius_m - atm.ground_radius_m) * (atm.top_radius_m + atm.ground_radius_m))
            .max(0.0)
            .sqrt() as f32;
        let h0 = camera.observer_height_m.clamp(0.5, h_atm - 0.5);
        let r0 = ground_r + h0;
        let dg0 = h0 * (2.0 * ground_r + h0);
        let rho = dg0.max(0.0).sqrt();
        let x_r = (rho / h_max.max(1.0e-6)).clamp(0.0, 1.0);
        let d_min = (h_atm - h0).max(0.0);
        let d_max = rho + h_max;
        let sin_horiz = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0);
        let lat_horiz = sin_horiz.asin();
        let sun = normalise3(sun_direction);
        let direct_over_pi = direct_sun_ground_over_pi(atm, sun);
        let ext0 = atm.extinction_at_m(0.0).map(|v| v as f32);
        let inv_w = 1.0 / (camera.size[0].max(1) as f32);
        let inv_h = 1.0 / (camera.size[1].max(1) as f32);
        let mode_f = match sky.mode {
            SkyMode::Atmosphere => 0.0,
            SkyMode::Analytic => 1.0,
        };

        let sun_r_rad = sky.sun_angular_radius_rad.max(1.0e-7);
        let sun_tan_r = sun_r_rad.tan();
        let sun_uniform_rad = sky.effective_sun_uniform_radiance();
        let sun_disc_on = if sky.sun_disc && sky.sun_angular_radius_rad > 0.0 { 1.0 } else { 0.0 };
        let limb_on = if sky.effective_limb_enabled() { 1.0 } else { 0.0 };

        let moon_dir = normalise3(sky.moon.direction);
        let moon_r_rad = sky.moon.angular_radius_rad.max(1.0e-7);
        let moon_tan_r = moon_r_rad.tan();
        let moon_on = if sky.moon.enabled && sky.moon.angular_radius_rad > 0.0 { 1.0 } else { 0.0 };
        let (_, bs, earth_term, sphere_mean) = sky.moon.effective_phase_terms();
        let full_toa = full_moon_toa_radiance(sky.photometry).map(|c| c * sky.exposure_scale.max(0.0));

        let (threshold_px, glare_scale, splat_active) = match splat_params {
            Some([thr, glare])
                if hdr_linear
                    && sky.disc_control != DiscControl::RasterisedNoSplat
                    && (sun_disc_on > 0.5 || moon_on > 0.5) =>
            {
                (thr, glare, 1.0)
            }
            _ => (0.0, 0.0, 0.0),
        };
        let raster_only = if sky.disc_control == DiscControl::RasterisedNoSplat { 1.0 } else { 0.0 };
        let no_trans = if sky.disc_control == DiscControl::NoTransmittance { 1.0 } else { 0.0 };

        let radial =
            if limb_on > 0.5 { sky.limb_table.radial_flux_table() } else { [[0.5; 3]; LIMB_TABLE_LEN] };
        let mut limb_table = [[0.0_f32; 4]; LIMB_TABLE_LEN];
        for (i, dst) in limb_table.iter_mut().enumerate() {
            let e = radial[i];
            *dst = [e[0], e[1], e[2], 0.0];
        }
        let (sun_u, sun_v, _) = disc_tangent_basis(sun);
        let (moon_u, moon_v, _) = disc_tangent_basis(moon_dir);
        let (height_fog0, height_fog1, height_fog_ambient, height_fog_sun, height_fog_sun_dir) =
            match sky.height_fog.filter(HeightFogParams::is_on) {
                Some(hf) => (
                    [hf.sigma0, hf.base_altitude_m, hf.inv_scale_height, hf.max_opacity],
                    [hf.eye_world_z, hf.sun_inscatter, hf.anisotropy_g, hf.ortho_z_scales[0]],
                    [hf.ambient_rgb[0], hf.ambient_rgb[1], hf.ambient_rgb[2], 0.0],
                    [hf.sun_rgb[0], hf.sun_rgb[1], hf.sun_rgb[2], hf.ortho_z_scales[1]],
                    [hf.sun_dir[0], hf.sun_dir[1], hf.sun_dir[2], hf.ortho_z_scales[2]],
                ),
                None => ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]),
            };

        Self {
            cam_forward: [camera.forward[0], camera.forward[1], camera.forward[2], inv_w],
            cam_right: [camera.right_scaled[0], camera.right_scaled[1], camera.right_scaled[2], inv_h],
            cam_up: [camera.up_scaled[0], camera.up_scaled[1], camera.up_scaled[2], lat_horiz],
            sun_scale: [sun[0], sun[1], sun[2], sky.lut_radiance_scale()],
            analytic_zenith: [
                sky.analytic.zenith[0],
                sky.analytic.zenith[1],
                sky.analytic.zenith[2],
                sky.exposure_scale.max(0.0),
            ],
            analytic_horizon: [
                sky.analytic.horizon[0],
                sky.analytic.horizon[1],
                sky.analytic.horizon[2],
                mode_f,
            ],
            analytic_glow: [
                sky.analytic.solar_glow[0],
                sky.analytic.solar_glow[1],
                sky.analytic.solar_glow[2],
                if !tone_map {
                    0.0
                } else if hdr_linear {
                    2.0
                } else {
                    1.0
                },
            ],
            analytic_ground: [
                sky.analytic.ground[0],
                sky.analytic.ground[1],
                sky.analytic.ground[2],
                sky.fault as f32,
            ],
            atmo_ground_albedo: [
                atm.ground_albedo[0] as f32,
                atm.ground_albedo[1] as f32,
                atm.ground_albedo[2] as f32,
                0.0,
            ],
            atmo_direct_over_pi: [direct_over_pi[0], direct_over_pi[1], direct_over_pi[2], 0.0],
            atmo_ext_ground: [ext0[0], ext0[1], ext0[2], 0.0],
            atmo_horizon: [r0, dg0, sin_horiz, if sky.ground_bounce { 1.0 } else { 0.0 }],
            atmo_trans: [top_r * top_r, x_r, d_min, d_max],
            sun_disc_params: [sun_tan_r, sun_uniform_rad, sun_disc_on, limb_on],
            disc_controls: [splat_active, raster_only, if hdr_linear { 1.0 } else { 0.0 }, no_trans],
            moon_dir_tan: [moon_dir[0], moon_dir[1], moon_dir[2], moon_tan_r],
            moon_phase: [moon_on, bs as f32, earth_term as f32, sphere_mean as f32],
            moon_full_toa: [full_toa[0], full_toa[1], full_toa[2], 0.0],
            disc_splat_params: [threshold_px, glare_scale, FRAMEBUFFER_CAP, sky.sun_angular_radius_rad],
            disc_splat_extra: [
                sky.moon.angular_radius_rad,
                if sky.moon.enabled && sky.moon.atmosphere_light { 1.0 } else { 0.0 },
                sky.night_sky.hemispherical_mean_unit_whites(ground_r, h0, sky.photometry),
                0.0,
            ],
            night_sky: [
                sky.night_sky.airglow_unit_whites(sky.photometry) as f32,
                if sky.milky_way.enabled {
                    sky.night_sky.broadband_zodiacal_only_unit_whites(sky.photometry) as f32
                } else {
                    sky.night_sky.broadband_unit_whites(sky.photometry) as f32
                },
                sky.night_sky.van_rhijn_ratio_sq(ground_r, h0),
                if sky.handover_control == HandoverControl::HardSwitchMinus18 { 1.0 } else { 0.0 },
            ],
            sun_u: [sun_u[0], sun_u[1], sun_u[2], 0.0],
            sun_v: [sun_v[0], sun_v[1], sun_v[2], 0.0],
            moon_u: [moon_u[0], moon_u[1], moon_u[2], 0.0],
            moon_v: [moon_v[0], moon_v[1], moon_v[2], 0.0],
            limb_table,
            height_fog0,
            height_fog1,
            height_fog_ambient,
            height_fog_sun,
            height_fog_sun_dir,
        }
    }
}

/// 64-byte uniform block read by `sky_milky_way.wgsl` (`@group(2) @binding(0)`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct MilkyWayUniform {
    /// Row 0 of local ENU `(east, north, up)` -> IAU 1958 galactic rotation matrix (`xyz`).
    pub local_to_gal_0: [f32; 4],
    /// Row 1 of local ENU -> IAU 1958 galactic rotation matrix (`xyz`).
    pub local_to_gal_1: [f32; 4],
    /// Row 2 of local ENU -> IAU 1958 galactic rotation matrix (`xyz`).
    pub local_to_gal_2: [f32; 4],
    /// `[enabled (0|1), scale_uw (= texel_unit_uw * exposure_scale), map_width, map_height]`.
    pub params: [f32; 4],
}

const _: () = assert!(size_of::<MilkyWayUniform>() == 64);

impl MilkyWayUniform {
    /// Off-state uniform (`enabled = 0.0`), causing `sample_milky_way_raw` to return zero immediately.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            local_to_gal_0: [1.0, 0.0, 0.0, 0.0],
            local_to_gal_1: [0.0, 1.0, 0.0, 0.0],
            local_to_gal_2: [0.0, 0.0, 1.0, 0.0],
            params: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

#[derive(Debug)]
struct MilkyWaySkyDummy {
    _uniform: TrackedBuffer,
    _tex: TrackedTexture,
    bind_group: wgpu::BindGroup,
}

impl MilkyWaySkyDummy {
    fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> Self {
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "milky way dummy uniform",
            size_of::<MilkyWayUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        tracked::write_buffer(gpu, &uniform, 0, bytemuck::bytes_of(&MilkyWayUniform::off()));
        let tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("milky way dummy tex"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let view = tex.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("milky way dummy"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        Self { _uniform: uniform, _tex: tex, bind_group }
    }
}

/// Compiled render pipeline and bind-group layout for the fullscreen sky background pass.
#[derive(Debug)]
pub struct SkyPipelines {
    layout: wgpu::BindGroupLayout,
    clouds_layout: wgpu::BindGroupLayout,
    clouds_dummy: crate::clouds::CloudsSkyDummy,
    milky_way_layout: wgpu::BindGroupLayout,
    milky_way_dummy: MilkyWaySkyDummy,
    pipeline: wgpu::RenderPipeline,
}

impl SkyPipelines {
    /// Compiles `sky.wgsl` and creates the Reversed-Z `depth == 0.0` (`CompareFunction::Equal`)
    /// multisampled sky render pipeline.
    #[must_use]
    pub fn new(
        gpu: &Gpu,
        colour_format: wgpu::TextureFormat,
        samples: u32,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<SkyUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let clouds_layout = crate::clouds::sky_layout(device);
        let clouds_dummy = crate::clouds::CloudsSkyDummy::new(gpu, &clouds_layout);
        let milky_way_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("milky way sky"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<MilkyWayUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let milky_way_dummy = MilkyWaySkyDummy::new(gpu, &milky_way_layout);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[Some(&layout), Some(&clouds_layout), Some(&milky_way_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Equal),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: colour_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { layout, clouds_layout, clouds_dummy, milky_way_layout, milky_way_dummy, pipeline }
    }

    /// `@group(1)` bind-group layout for C1 clouds (`clouds_c1.wgsl`).
    #[must_use]
    pub fn clouds_layout(&self) -> &wgpu::BindGroupLayout {
        &self.clouds_layout
    }

    pub(crate) const fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    pub(crate) const fn milky_way_layout(&self) -> &wgpu::BindGroupLayout {
        &self.milky_way_layout
    }

    pub(crate) const fn milky_way_dummy_bind_group(&self) -> &wgpu::BindGroup {
        &self.milky_way_dummy.bind_group
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LutCacheKey {
    ground_radius_bits: u64,
    top_radius_bits: u64,
    rayleigh_s_bits: [u64; 3],
    rayleigh_h_bits: u64,
    mie_s_bits: [u64; 3],
    mie_a_bits: [u64; 3],
    mie_h_bits: u64,
    mie_g_bits: u64,
    ozone_a_bits: [u64; 3],
    ozone_centre_bits: u64,
    ozone_half_bits: u64,
    ground_albedo_bits: [u64; 3],
    include_ground_in_fms: bool,
    observer_height_bits: u32,
    sun_bits: [u32; 3],
    moon_bits: [u32; 3],
    moon_irr_bits: [u32; 3],
    atmo_fault: u32,
    trans_max_d_bits: u32,
}

impl LutCacheKey {
    fn of(
        atm: &Atmosphere,
        observer_height_m: f32,
        max_distance_m: f32,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        atmo_fault: u32,
    ) -> Self {
        let sun = normalise3(sun_direction);
        let moon = normalise3(moon_direction);
        Self {
            ground_radius_bits: atm.ground_radius_m.to_bits(),
            top_radius_bits: atm.top_radius_m.to_bits(),
            rayleigh_s_bits: atm.rayleigh_scattering_per_m.map(f64::to_bits),
            rayleigh_h_bits: atm.rayleigh_scale_height_m.to_bits(),
            mie_s_bits: atm.mie_scattering_per_m.map(f64::to_bits),
            mie_a_bits: atm.mie_absorption_per_m.map(f64::to_bits),
            mie_h_bits: atm.mie_scale_height_m.to_bits(),
            mie_g_bits: atm.mie_anisotropy_g.to_bits(),
            ozone_a_bits: atm.ozone_absorption_per_m.map(f64::to_bits),
            ozone_centre_bits: atm.ozone_centre_height_m.to_bits(),
            ozone_half_bits: atm.ozone_half_width_m.to_bits(),
            ground_albedo_bits: atm.ground_albedo.map(f64::to_bits),
            include_ground_in_fms: atm.include_ground_in_fms,
            observer_height_bits: observer_height_m.to_bits(),
            sun_bits: sun.map(f32::to_bits),
            moon_bits: moon.map(f32::to_bits),
            moon_irr_bits: moon_irradiance_over_sun.map(f32::to_bits),
            atmo_fault,
            trans_max_d_bits: max_distance_m.max(crate::aerial::AERIAL_TRANS_MAX_D_FLOOR).to_bits(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AerialCamKey {
    forward_bits: [u32; 3],
    right_bits: [u32; 3],
    up_bits: [u32; 3],
    max_distance_bits: u32,
}

impl AerialCamKey {
    fn of(cam: &AerialCamera) -> Self {
        Self {
            forward_bits: cam.forward.map(f32::to_bits),
            right_bits: cam.right_scaled.map(f32::to_bits),
            up_bits: cam.up_scaled.map(f32::to_bits),
            max_distance_bits: cam.max_distance_m.to_bits(),
        }
    }
}

struct SkyUniformState {
    uniform: TrackedBuffer,
    _placeholder_lut: TrackedTexture,
    analytic_group: wgpu::BindGroup,
    last_uniform: Option<SkyUniform>,
}

struct SkyAtmosphereState {
    gpu: AtmosphereGpu,
    bind_group: wgpu::BindGroup,
    aerial_uniform: TrackedBuffer,
    aerial_bind_group: wgpu::BindGroup,
    last_key: Option<LutCacheKey>,
    last_aerial_cam: Option<AerialCamKey>,
    last_aerial_uniform: Option<AerialUniform>,
    atmo_fault: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MilkyWayKey {
    dims: [u32; 2],
    unit_white_bits: u64,
    control: MilkyWayControl,
}

impl MilkyWayKey {
    fn of(rung: MilkyWayRung, photometry: Photometry, control: MilkyWayControl) -> Self {
        Self { dims: rung.dimensions(), unit_white_bits: photometry.unit_white_lux.to_bits(), control }
    }
}

fn cached_milky_way_map(
    rung: MilkyWayRung,
    photometry: Photometry,
    control: MilkyWayControl,
) -> std::sync::Arc<MilkyWayMap> {
    static CACHE: std::sync::Mutex<Option<(MilkyWayKey, std::sync::Arc<MilkyWayMap>)>> =
        std::sync::Mutex::new(None);
    let key = MilkyWayKey::of(rung, photometry, control);
    let mut guard = CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((k, map)) = guard.as_ref()
        && *k == key
    {
        return std::sync::Arc::clone(map);
    }
    let map = std::sync::Arc::new(MilkyWayMap::generate(rung, photometry, control));
    *guard = Some((key, std::sync::Arc::clone(&map)));
    map
}

struct SkyMilkyWayState {
    uniform: TrackedBuffer,
    texture: TrackedTexture,
    bind_group: wgpu::BindGroup,
    key: MilkyWayKey,
    map: std::sync::Arc<MilkyWayMap>,
    last_uniform: Option<MilkyWayUniform>,
}

/// Persistent GPU resources for the beauty look's sky dome and surface aerial perspective, lazily
/// allocated on the first pane whose [`crate::look::ResolvedLook::sky`] or
/// [`crate::look::ResolvedLook::aerial_perspective`] is `true` so data-only renderers allocate `0`
/// bytes of atmosphere lookup tables.
#[derive(Default)]
pub struct SkyGpu {
    /// Sky configuration (`Atmosphere` / `Analytic`, medium, exposure scale, discs and test controls).
    pub sky: Sky,
    pub(crate) solar_pre_exposed: bool,
    uniform_state: Option<SkyUniformState>,
    atmosphere_state: Option<SkyAtmosphereState>,
    milky_way_state: Option<SkyMilkyWayState>,
}

impl std::fmt::Debug for SkyGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkyGpu")
            .field("sky", &self.sky)
            .field("has_uniform", &self.uniform_state.is_some())
            .field("has_atmosphere", &self.atmosphere_state.is_some())
            .field("has_milky_way", &self.milky_way_state.is_some())
            .finish()
    }
}

/// Per-pane camera, solar, fog-density, splat, atmosphere-override, and layer inputs to [`SkyGpu::prepare`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SkyFrame {
    pub(crate) camera: SkyCamera,
    pub(crate) sun_direction: [f32; 3],
    pub(crate) tone_map: bool,
    pub(crate) hdr_linear: bool,
    pub(crate) extra_fog_density: f32,
    pub(crate) draw_sky: bool,
    pub(crate) want_aerial: bool,
    pub(crate) disc_splat_params: Option<[f32; 2]>,
    pub(crate) atmosphere_override: Option<Atmosphere>,
    pub(crate) height_fog: Option<HeightFogParams>,
}

impl SkyGpu {
    /// Returns `true` once [`AtmosphereGpu`]'s four `rgba32float` lookup tables have been
    /// allocated on the GPU (`false` on data-only or `Analytic`-only renderers).
    #[must_use]
    pub fn has_atmosphere_luts(&self) -> bool {
        self.atmosphere_state.is_some()
    }

    /// Forces the next [`SkyMode::Atmosphere`] frame to re-dispatch all four LUT compute passes
    /// even if the medium, observer altitude and sun direction did not change.
    pub fn invalidate_luts(&mut self) {
        if let Some(atmo) = &mut self.atmosphere_state {
            atmo.last_key = None;
            atmo.last_aerial_cam = None;
        }
    }

    /// Plants a compute-shader fault on [`AtmosphereGpu`] (`1` omits `Ψ_ms` in sky-view & aerial,
    /// `0` restores physical multiple scattering) and invalidates the LUT cache.
    pub fn set_atmosphere_fault(&mut self, fault: u32) {
        if let Some(atmo) = &mut self.atmosphere_state {
            atmo.atmo_fault = fault;
            atmo.gpu.set_fault(fault);
            atmo.last_key = None;
            atmo.last_aerial_cam = None;
        }
    }

    /// `@group(2)` aerial-perspective bind group for [`crate::world::WorldGpu::draw_with_aerial`]
    /// when [`AtmosphereGpu`] is resident and [`SkyMode::Atmosphere`] is active.
    #[must_use]
    pub(crate) fn aerial_bind_group(&self) -> Option<&wgpu::BindGroup> {
        if self.sky.mode != SkyMode::Atmosphere {
            return None;
        }
        self.atmosphere_state.as_ref().map(|a| &a.aerial_bind_group)
    }

    /// Most recent `AerialUniform` uploaded for surface aerial perspective when active.
    #[must_use]
    pub(crate) fn aerial_uniform(&self) -> Option<AerialUniform> {
        if self.sky.mode != SkyMode::Atmosphere {
            return None;
        }
        self.atmosphere_state.as_ref().and_then(|a| a.last_aerial_uniform)
    }

    /// Active `@group(0)` bind group (`sky`, `sky_view_lut`, `transmittance_lut`), if prepared.
    #[must_use]
    pub(crate) fn active_bind_group(&self) -> Option<&wgpu::BindGroup> {
        let u_state = self.uniform_state.as_ref()?;
        Some(match (self.sky.mode, &self.atmosphere_state) {
            (SkyMode::Atmosphere, Some(atmo)) => &atmo.bind_group,
            _ => &u_state.analytic_group,
        })
    }

    /// Active `@group(2)` Milky Way bind group when `milky_way.enabled` and prepared (`None`
    /// otherwise, falling back to `SkyPipelines::milky_way_dummy_bind_group`).
    #[must_use]
    pub(crate) fn milky_way_bind_group(&self) -> Option<&wgpu::BindGroup> {
        if !self.sky.milky_way.enabled {
            return None;
        }
        self.milky_way_state.as_ref().map(|m| &m.bind_group)
    }

    /// Returns `true` if HDR disc bloom splat & re-add should run for `frame`.
    #[must_use]
    pub(crate) fn wants_disc_splat(&self, frame: &SkyFrame) -> bool {
        frame.draw_sky
            && frame.hdr_linear
            && frame.disc_splat_params.is_some()
            && self.sky.disc_control != DiscControl::RasterisedNoSplat
            && ((self.sky.sun_disc && self.sky.sun_angular_radius_rad > 0.0)
                || (self.sky.moon.enabled && self.sky.moon.angular_radius_rad > 0.0))
    }

    /// Returns `true` if HDR catalogue-star splat & scene re-add should run for `frame`.
    #[must_use]
    pub(crate) fn wants_stars_splat(&self, frame: &SkyFrame) -> bool {
        frame.draw_sky && frame.hdr_linear && self.sky.stars.enabled
    }

    /// Uploads [`SkyUniform`] / [`AerialUniform`] and, in [`SkyMode::Atmosphere`], encodes the LUT
    /// compute passes into `encoder` (`4` passes when medium/observer/sun/moon changed, `1`
    /// `cs_aerial` pass when only the camera frustum rotated and `want_aerial` is on, `0` when cached).
    ///
    /// Returns `(compute_passes_encoded, uniform_bytes_uploaded)`.
    pub(crate) fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &SkyPipelines,
        aerial_layout: &wgpu::BindGroupLayout,
        encoder: &mut wgpu::CommandEncoder,
        frame: &SkyFrame,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64) {
        if self.uniform_state.is_none() {
            cav_prof::count!(work, "gpu.buffers_created", 1);
            let uniform = tracked::buffer(
                gpu,
                K::Globals,
                "sky uniform",
                size_of::<SkyUniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let placeholder_lut = tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some("sky placeholder lut"),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
            );
            let ones: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: placeholder_lut.raw(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::bytes_of(&ones),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(1) },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            let placeholder_view = placeholder_lut.raw().create_view(&wgpu::TextureViewDescriptor::default());
            let analytic_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky analytic"),
                layout: &pipelines.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&placeholder_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&placeholder_view),
                    },
                ],
            });
            self.uniform_state = Some(SkyUniformState {
                uniform,
                _placeholder_lut: placeholder_lut,
                analytic_group,
                last_uniform: None,
            });
        }

        let base_atm = frame.atmosphere_override.as_ref().unwrap_or(&self.sky.atmosphere);
        let effective_atm = base_atm.with_fog_density(f64::from(frame.extra_fog_density));
        let u_state = self.uniform_state.as_mut().expect("allocated above");
        let mut bytes_uploaded = 0u64;
        let eff_height_fog = frame.height_fog.or(self.sky.height_fog);
        if frame.draw_sky {
            let sky_for_u = Sky { height_fog: eff_height_fog, ..self.sky };
            let u = SkyUniform::of_with_atmosphere_route_and_splat(
                &sky_for_u,
                &effective_atm,
                &frame.camera,
                frame.sun_direction,
                frame.tone_map,
                frame.hdr_linear,
                frame.disc_splat_params,
            );
            if u_state.last_uniform != Some(u) {
                tracked::write_buffer(gpu, &u_state.uniform, 0, bytemuck::bytes_of(&u));
                u_state.last_uniform = Some(u);
                bytes_uploaded += size_of::<SkyUniform>() as u64;
            }
        }
        let mut compute_passes = 0u64;

        if self.sky.mode == SkyMode::Atmosphere && (frame.draw_sky || frame.want_aerial) {
            if self.atmosphere_state.is_none() {
                cav_prof::count!(work, "gpu.buffers_created", 2);
                let atmo_gpu = AtmosphereGpu::new(gpu);
                let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky atmosphere"),
                    layout: &pipelines.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_state.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(atmo_gpu.sky_view_view()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(atmo_gpu.transmittance_view()),
                        },
                    ],
                });
                let aerial_uniform = tracked::buffer(
                    gpu,
                    K::Globals,
                    "aerial perspective uniform",
                    size_of::<AerialUniform>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                );
                let aerial_bind_group = aerial::make_bind_group(
                    &gpu.device,
                    aerial_layout,
                    &aerial_uniform,
                    atmo_gpu.aerial_perspective_view(),
                    atmo_gpu.aerial_transmittance_view(),
                );
                self.atmosphere_state = Some(SkyAtmosphereState {
                    gpu: atmo_gpu,
                    bind_group,
                    aerial_uniform,
                    aerial_bind_group,
                    last_key: None,
                    last_aerial_cam: None,
                    last_aerial_uniform: None,
                    atmo_fault: 0,
                });
            }
            let atmo = self.atmosphere_state.as_mut().expect("allocated above");
            let aerial_cam = frame.camera.to_aerial_camera();
            let moon_dir = normalise3(self.sky.moon.direction);
            let moon_irr = self.sky.moon.atmosphere_irradiance_over_sun();
            let key = LutCacheKey::of(
                &effective_atm,
                frame.camera.observer_height_m,
                aerial_cam.max_distance_m,
                frame.sun_direction,
                moon_dir,
                moon_irr,
                atmo.atmo_fault,
            );
            let cam_key = AerialCamKey::of(&aerial_cam);
            if atmo.last_key != Some(key) {
                atmo.gpu.rebuild_timed_with_lights(
                    gpu,
                    encoder,
                    &effective_atm,
                    &aerial_cam,
                    frame.sun_direction,
                    moon_dir,
                    moon_irr,
                    Some(timing),
                );
                atmo.last_key = Some(key);
                atmo.last_aerial_cam = Some(cam_key);
                compute_passes = 5;
                bytes_uploaded += size_of::<crate::atmosphere::AtmosphereUniform>() as u64;
            } else if frame.want_aerial && atmo.last_aerial_cam != Some(cam_key) {
                atmo.gpu.rebuild_aerial_only_timed_with_lights(
                    gpu,
                    encoder,
                    &effective_atm,
                    &aerial_cam,
                    frame.sun_direction,
                    moon_dir,
                    moon_irr,
                    Some(timing),
                );
                atmo.last_aerial_cam = Some(cam_key);
                compute_passes = 1;
                bytes_uploaded += size_of::<crate::atmosphere::AtmosphereUniform>() as u64;
            }
            if frame.want_aerial {
                let au = AerialUniform::on(
                    &effective_atm,
                    frame.camera.size,
                    frame.camera.observer_height_m,
                    aerial_cam.max_distance_m,
                    self.sky.lut_radiance_scale(),
                    self.sky.aerial_fault,
                )
                .with_height_fog(eff_height_fog);
                if atmo.last_aerial_uniform != Some(au) {
                    tracked::write_buffer(gpu, &atmo.aerial_uniform, 0, bytemuck::bytes_of(&au));
                    atmo.last_aerial_uniform = Some(au);
                    bytes_uploaded += size_of::<AerialUniform>() as u64;
                }
            } else {
                atmo.last_aerial_uniform = None;
            }
        }

        let hard_switch_day = self.sky.mode == SkyMode::Atmosphere
            && self.sky.handover_control == HandoverControl::HardSwitchMinus18
            && frame.sun_direction[2] > HARD_SWITCH_MINUS_18_SIN;
        if frame.draw_sky && self.sky.milky_way.enabled && !hard_switch_day {
            let mw_key =
                MilkyWayKey::of(self.sky.milky_way.rung, self.sky.photometry, self.sky.milky_way.control);
            let needs_new_tex = self.milky_way_state.as_ref().is_none_or(|s| s.key.dims != mw_key.dims);
            if needs_new_tex {
                let map = cached_milky_way_map(
                    self.sky.milky_way.rung,
                    self.sky.photometry,
                    self.sky.milky_way.control,
                );
                let uniform = tracked::buffer(
                    gpu,
                    K::Globals,
                    "milky way uniform",
                    size_of::<MilkyWayUniform>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                );
                let texture = tracked::texture(
                    gpu,
                    K::Other,
                    &wgpu::TextureDescriptor {
                        label: Some("milky way map"),
                        size: wgpu::Extent3d {
                            width: map.width,
                            height: map.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                );
                let bytes = map.as_bytes();
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: texture.raw(),
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(map.width * 8),
                        rows_per_image: Some(map.height),
                    },
                    wgpu::Extent3d { width: map.width, height: map.height, depth_or_array_layers: 1 },
                );
                gpu.ledger().record_upload(bytes.len() as u64);
                bytes_uploaded += bytes.len() as u64;
                let view = texture.raw().create_view(&wgpu::TextureViewDescriptor::default());
                let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("milky way sky"),
                    layout: &pipelines.milky_way_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                    ],
                });
                self.milky_way_state = Some(SkyMilkyWayState {
                    uniform,
                    texture,
                    bind_group,
                    key: mw_key,
                    map,
                    last_uniform: None,
                });
            } else if let Some(mw_state) = self.milky_way_state.as_mut()
                && mw_state.key != mw_key
            {
                let map = cached_milky_way_map(
                    self.sky.milky_way.rung,
                    self.sky.photometry,
                    self.sky.milky_way.control,
                );
                let bytes = map.as_bytes();
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: mw_state.texture.raw(),
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(map.width * 8),
                        rows_per_image: Some(map.height),
                    },
                    wgpu::Extent3d { width: map.width, height: map.height, depth_or_array_layers: 1 },
                );
                gpu.ledger().record_upload(bytes.len() as u64);
                bytes_uploaded += bytes.len() as u64;
                mw_state.map = map;
                mw_state.key = mw_key;
                mw_state.last_uniform = None;
            }
            if let Some(mw_state) = self.milky_way_state.as_mut() {
                let mat = if self.sky.milky_way.control == MilkyWayControl::Unrotated {
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                } else {
                    local_to_galactic_matrix(self.sky.stars.clock)
                };
                let mw_u = MilkyWayUniform {
                    local_to_gal_0: [mat[0][0], mat[0][1], mat[0][2], 0.0],
                    local_to_gal_1: [mat[1][0], mat[1][1], mat[1][2], 0.0],
                    local_to_gal_2: [mat[2][0], mat[2][1], mat[2][2], 0.0],
                    params: [
                        1.0,
                        mw_state.map.texel_unit_uw * self.sky.exposure_scale.max(0.0),
                        mw_state.map.width as f32,
                        mw_state.map.height as f32,
                    ],
                };
                if mw_state.last_uniform != Some(mw_u) {
                    tracked::write_buffer(gpu, &mw_state.uniform, 0, bytemuck::bytes_of(&mw_u));
                    mw_state.last_uniform = Some(mw_u);
                    bytes_uploaded += size_of::<MilkyWayUniform>() as u64;
                }
            }
        }

        (compute_passes, bytes_uploaded)
    }

    /// Draws the fullscreen sky triangle at Reversed-Z `depth == 0.0` (`CompareFunction::Equal`)
    /// into `pass` with an optional C1 clouds `@group(1)` bind group (`pipelines.clouds_dummy`
    /// when `None`) and `@group(2)` Milky Way bind group (`pipelines.milky_way_dummy` when disabled).
    /// Must be called after [`Self::prepare`].
    pub(crate) fn draw_with_clouds(
        &self,
        pipelines: &SkyPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        clouds_sky: Option<&wgpu::BindGroup>,
    ) {
        let Some(u_state) = &self.uniform_state else { return };
        let bind_group = match (self.sky.mode, &self.atmosphere_state) {
            (SkyMode::Atmosphere, Some(atmo)) => &atmo.bind_group,
            _ => &u_state.analytic_group,
        };
        let mw_group = if self.sky.milky_way.enabled {
            self.milky_way_state.as_ref().map_or(&pipelines.milky_way_dummy.bind_group, |m| &m.bind_group)
        } else {
            &pipelines.milky_way_dummy.bind_group
        };
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_bind_group(1, clouds_sky.unwrap_or(&pipelines.clouds_dummy.bind_group), &[]);
        pass.set_bind_group(2, mw_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// 64-byte indirect instance record written by `cs_sky_disc_splat` and consumed by both
/// `"sky disc bloom splat"` and `"sky disc scene readd"`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SkyDiscInstance {
    /// `[i0, j0, footprint_side, fx]`, texel coords in `[0, W) × [0, H)`.
    pub bloom_box: [f32; 4],
    /// `[fy, splat_mode, glare_scale, disc_id]`.
    pub bloom_extra: [f32; 4],
    /// Uncapped `flux * glare_scale` over uncovered sky pixels.
    pub flux_rgb: [f32; 4],
    /// Screen pixel bounding rectangle `[x0, y0, x1_excl, y1_excl]`.
    pub readd_rect: [f32; 4],
}

const _: () = assert!(size_of::<SkyDiscInstance>() == 64);

/// Optional HDR Sun & Moon disc splat pass context passed into `HdrPipelines::encode`.
pub(crate) struct HdrSkyDiscSplatContext<'a> {
    pub(crate) pipelines: &'a SkyDiscSplatPipelines,
    pub(crate) state: &'a mut SkyDiscSplatState,
    pub(crate) sky_bind_group: &'a wgpu::BindGroup,
    pub(crate) milky_way_bind_group: &'a wgpu::BindGroup,
    pub(crate) resolved_depth_view: &'a wgpu::TextureView,
    pub(crate) hdr_depth_view: &'a wgpu::TextureView,
}

/// Compiled compute & render pipelines for HDR Sun & Moon disc bloom splatting (`sun_glare`) and
/// core re-addition onto `hdr_targets.scene_view`.
#[derive(Debug)]
pub struct SkyDiscSplatPipelines {
    compute_group1_layout: wgpu::BindGroupLayout,
    draw_group1_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    bloom_splat_pipeline: wgpu::RenderPipeline,
    scene_readd_pipeline: wgpu::RenderPipeline,
}

impl SkyDiscSplatPipelines {
    /// Compiles `tone.wgsl + clouds_c1.wgsl + sky_milky_way.wgsl + sky.wgsl + sky_disc_splat.wgsl`
    /// and creates the compute curation, additive bloom-splat (`1x Rgba16Float`), and scene-readd
    /// (`samples`× `Rgba16Float`, `CompareFunction::Equal`) pipelines sharing `sky_layout` and
    /// `milky_way_layout`.
    #[must_use]
    pub fn new(
        gpu: &Gpu,
        sky_layout: &wgpu::BindGroupLayout,
        milky_way_layout: &wgpu::BindGroupLayout,
        samples: u32,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky disc splat"),
            source: wgpu::ShaderSource::Wgsl(splat_shader_source().into()),
        });

        let depth_entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage_rw = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let compute_group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky disc splat compute"),
            entries: &[depth_entry(0, wgpu::ShaderStages::COMPUTE), storage_rw(1), storage_rw(2)],
        });
        let draw_group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky disc splat draw"),
            entries: &[
                depth_entry(0, wgpu::ShaderStages::FRAGMENT),
                storage_ro(3, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky disc splat compute"),
            bind_group_layouts: &[Some(sky_layout), Some(&compute_group1_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sky disc splat compute"),
            layout: Some(&compute_layout),
            module: &module,
            entry_point: Some("cs_sky_disc_splat"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky disc splat draw"),
            bind_group_layouts: &[Some(sky_layout), Some(&draw_group1_layout), Some(milky_way_layout)],
            immediate_size: 0,
        });
        let additive_keep_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let bloom_splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky disc bloom splat"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_sky_disc_bloom"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_sky_disc_bloom"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_keep_alpha),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let scene_readd_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky disc scene readd"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_sky_disc_readd"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Equal),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_sky_disc_readd"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            compute_group1_layout,
            draw_group1_layout,
            compute_pipeline,
            bloom_splat_pipeline,
            scene_readd_pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        state: &mut SkyDiscSplatState,
        sky_bind_group: &wgpu::BindGroup,
        milky_way_bind_group: &wgpu::BindGroup,
        resolved_depth_view: &wgpu::TextureView,
        resolve_scratch_view: &wgpu::TextureView,
        hdr_scene_view: &wgpu::TextureView,
        hdr_depth_view: &wgpu::TextureView,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64, u64, u64) {
        state.ensure_allocated(gpu);
        let instances_buf = state.instances.as_ref().expect("allocated above");
        let indirect_buf = state.indirect.as_ref().expect("allocated above");
        let indirect_init: [u32; 4] = [6, 0, 0, 0];
        tracked::write_buffer(gpu, indirect_buf, 0, bytemuck::cast_slice(&indirect_init));

        let compute_bg1 = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::SkyDiscSplatCompute,
            state.stamp.as_ref(),
            None,
            0,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky disc splat compute"),
                    layout: &self.compute_group1_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                        },
                        wgpu::BindGroupEntry { binding: 1, resource: instances_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: indirect_buf.as_entire_binding() },
                    ],
                })
            },
        );
        let draw_bg1 = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::SkyDiscSplatDraw,
            state.stamp.as_ref(),
            None,
            0,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky disc splat draw"),
                    layout: &self.draw_group1_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                    ],
                })
            },
        );

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sky disc splat cull"),
                timestamp_writes: timing.compute_writes("gpu.sky_disc_splat_cull"),
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, sky_bind_group, &[]);
            cpass.set_bind_group(1, compute_bg1.as_ref(), &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }

        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky disc bloom splat"),
                timestamp_writes: timing.render_writes("gpu.sky_disc_bloom_splat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: resolve_scratch_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            bpass.set_pipeline(&self.bloom_splat_pipeline);
            bpass.set_bind_group(0, sky_bind_group, &[]);
            bpass.set_bind_group(1, draw_bg1.as_ref(), &[]);
            bpass.set_bind_group(2, milky_way_bind_group, &[]);
            bpass.draw_indirect(indirect_buf.raw(), 0);
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky disc scene readd"),
                timestamp_writes: timing.render_writes("gpu.sky_disc_scene_readd"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: hdr_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                ..Default::default()
            });
            rpass.set_pipeline(&self.scene_readd_pipeline);
            rpass.set_bind_group(0, sky_bind_group, &[]);
            rpass.set_bind_group(1, draw_bg1.as_ref(), &[]);
            rpass.set_bind_group(2, milky_way_bind_group, &[]);
            rpass.draw_indirect(indirect_buf.raw(), 0);
        }

        (3, 2, 1, 2, 16)
    }
}

/// Lazily allocated indirect and instance buffers for [`SkyDiscSplatPipelines`] (`0 B` until an
/// HDR frame with bloom draws the Sun or Moon disc).
#[derive(Debug, Default)]
pub(crate) struct SkyDiscSplatState {
    instances: Option<TrackedBuffer>,
    indirect: Option<TrackedBuffer>,
    stamp: Option<crate::renderer::ResourceStamp>,
}

impl SkyDiscSplatState {
    pub(crate) const fn new() -> Self {
        Self { instances: None, indirect: None, stamp: None }
    }

    pub(crate) fn clear(&mut self) {
        self.stamp = None;
        self.indirect = None;
        self.instances = None;
    }

    fn ensure_allocated(&mut self, gpu: &Gpu) {
        if self.instances.is_some() {
            return;
        }
        cav_prof::count!(work, "gpu.buffers_created", 2);
        self.instances = Some(tracked::buffer(
            gpu,
            K::Other,
            "sky disc splat instances",
            (2 * size_of::<SkyDiscInstance>()) as u64,
            wgpu::BufferUsages::STORAGE,
        ));
        self.indirect = Some(tracked::buffer(
            gpu,
            K::Indirect,
            "sky disc splat indirect",
            16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        ));
        self.stamp = Some(crate::renderer::ResourceStamp::new());
    }
}

/// Radius in pixels for the `StarControl::RasterisedNoSplat` paired failing control (`sky_stars.wgsl`).
pub const STAR_RASTER_RADIUS_PX: f32 = 0.31;
/// Maximum power-of-two footprint side in texels for super-bright stars (`sky_stars.wgsl`).
pub const STAR_SPLAT_SIDE_MAX: u32 = 256;

/// 80-byte uniform block read by `cs_star_splat` (`@group(1) @binding(0)` of `sky_stars.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct StarUniform {
    /// Row 0 of J2000 ICRS -> local ENU `(east, north, up)` rotation matrix (`xyz`).
    pub icrs_to_local_0: [f32; 4],
    /// Row 1 of J2000 ICRS -> local ENU `(east, north, up)` rotation matrix (`xyz`).
    pub icrs_to_local_1: [f32; 4],
    /// Row 2 of J2000 ICRS -> local ENU `(east, north, up)` rotation matrix (`xyz`).
    pub icrs_to_local_2: [f32; 4],
    /// `[star_count, max_instances, no_transmittance (0|1), raster_only (0|1)]`.
    pub counts: [u32; 4],
    /// `[framebuffer_cap, 0, 0, 0]`.
    pub params: [f32; 4],
}

const _: () = assert!(size_of::<StarUniform>() == 80);

/// 32-byte GPU input star record uploaded to `@group(1) @binding(2)` of `sky_stars.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct StarGpuRecord {
    /// `[dir_x, dir_y, dir_z, is_local_dir (0 = ICRS J2000, 1 = local ENU)]`.
    pub dir_mode: [f32; 4],
    /// Un-pre-exposed TOA flux in `(unit-whites) · sr`.
    pub toa_flux_uw_sr: [f32; 4],
}

const _: () = assert!(size_of::<StarGpuRecord>() == 32);

/// 48-byte indirect splat instance written by `cs_star_splat` and consumed by `"star bloom splat"`
/// and `"star scene readd"`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct StarSplatInstance {
    /// `[i0, j0, footprint_side, fx]`.
    pub bloom_box: [f32; 4],
    /// `[fy, raster_only (0|1), 0, 0]`.
    pub bloom_extra: [f32; 4],
    /// Transmitted, pre-exposed flux in pixel-whites (or peak radiance when `raster_only >= 0.5`).
    pub flux_rgb: [f32; 4],
}

const _: () = assert!(size_of::<StarSplatInstance>() == 48);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StarUploadKey {
    single_bits: Option<([u32; 3], bool, u32, u32)>,
    max_mag_bits: u32,
    unit_white_bits: u64,
    day_number: i64,
    day_fraction_bits: u64,
}

impl StarUploadKey {
    fn of(stars: &StarField, photometry: Photometry) -> Self {
        Self {
            single_bits: stars
                .single_star
                .map(|s| (s.dir.map(f32::to_bits), s.is_local, s.v_mag.to_bits(), s.b_v.to_bits())),
            max_mag_bits: stars.max_magnitude.to_bits(),
            unit_white_bits: photometry.unit_white_lux.to_bits(),
            day_number: stars.clock.when.day_number(),
            day_fraction_bits: stars.clock.when.day_fraction().to_bits(),
        }
    }
}

/// Optional HDR star splat pass context passed into `HdrPipelines::encode`.
pub(crate) struct HdrSkyStarsContext<'a> {
    pub(crate) pipelines: &'a SkyStarsPipelines,
    pub(crate) state: &'a mut SkyStarsState,
    pub(crate) sky_bind_group: &'a wgpu::BindGroup,
    pub(crate) resolved_depth_view: &'a wgpu::TextureView,
    pub(crate) hdr_depth_view: &'a wgpu::TextureView,
    pub(crate) stars: StarField,
    pub(crate) photometry: Photometry,
    pub(crate) bloom_active: bool,
}

/// Compiled compute & render pipelines for HDR catalogue-star projection, bloom splatting, and
/// hardware-depth-tested scene re-addition (`TASK-S21-32`).
#[derive(Debug)]
pub struct SkyStarsPipelines {
    compute_group1_layout: wgpu::BindGroupLayout,
    draw_group1_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    bloom_splat_pipeline: wgpu::RenderPipeline,
    scene_readd_pipeline: wgpu::RenderPipeline,
}

impl SkyStarsPipelines {
    /// Compiles `tone.wgsl + clouds_c1.wgsl + sky.wgsl + sky_stars.wgsl` and creates the compute
    /// projection, additive bloom-splat (`1x Rgba16Float`), and additive scene-readd
    /// (`samples`× `Rgba16Float`, `CompareFunction::Equal` at `ndc_z = 0.0`) pipelines.
    #[must_use]
    pub fn new(
        gpu: &Gpu,
        sky_layout: &wgpu::BindGroupLayout,
        samples: u32,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky stars"),
            source: wgpu::ShaderSource::Wgsl(stars_shader_source().into()),
        });

        let depth_entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let uniform_entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size_of::<StarUniform>() as u64),
            },
            count: None,
        };
        let storage_rw = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let compute_group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky stars compute"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                depth_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro(2, wgpu::ShaderStages::COMPUTE),
                storage_rw(3),
                storage_rw(4),
            ],
        });
        let draw_group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky stars draw"),
            entries: &[
                depth_entry(1, wgpu::ShaderStages::FRAGMENT),
                storage_ro(5, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky stars compute"),
            bind_group_layouts: &[Some(sky_layout), Some(&compute_group1_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sky stars compute"),
            layout: Some(&compute_layout),
            module: &module,
            entry_point: Some("cs_star_splat"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky stars draw"),
            bind_group_layouts: &[Some(sky_layout), Some(&draw_group1_layout)],
            immediate_size: 0,
        });
        let additive_keep_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let bloom_splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky stars bloom splat"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_star_splat"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_star_bloom"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_keep_alpha),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let scene_readd_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky stars scene readd"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_star_splat"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Equal),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_star_readd"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_keep_alpha),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            compute_group1_layout,
            draw_group1_layout,
            compute_pipeline,
            bloom_splat_pipeline,
            scene_readd_pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        state: &mut SkyStarsState,
        sky_bind_group: &wgpu::BindGroup,
        resolved_depth_view: &wgpu::TextureView,
        resolve_scratch_view: &wgpu::TextureView,
        hdr_scene_view: &wgpu::TextureView,
        hdr_depth_view: &wgpu::TextureView,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        stars: StarField,
        photometry: Photometry,
        bloom_active: bool,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64, u64, u64) {
        let (star_count, mut bytes_uploaded) = state.prepare_records(gpu, &stars, photometry);
        if star_count == 0 {
            return (0, 0, 0, 0, bytes_uploaded);
        }
        let uniform_buf = state.uniform.as_ref().expect("allocated above");
        let records_buf = state.records.as_ref().expect("allocated above");
        let instances_buf = state.instances.as_ref().expect("allocated above");
        let indirect_buf = state.indirect.as_ref().expect("allocated above");

        let mat = star_icrs_to_local_matrix(stars.clock);
        let u = StarUniform {
            icrs_to_local_0: [mat[0][0], mat[0][1], mat[0][2], 0.0],
            icrs_to_local_1: [mat[1][0], mat[1][1], mat[1][2], 0.0],
            icrs_to_local_2: [mat[2][0], mat[2][1], mat[2][2], 0.0],
            counts: [
                star_count as u32,
                state.capacity as u32,
                u32::from(stars.control == StarControl::NoTransmittance),
                u32::from(stars.control == StarControl::RasterisedNoSplat),
            ],
            params: [FRAMEBUFFER_CAP, 0.0, 0.0, 0.0],
        };
        tracked::write_buffer(gpu, uniform_buf, 0, bytemuck::bytes_of(&u));
        let indirect_init: [u32; 4] = [6, 0, 0, 0];
        tracked::write_buffer(gpu, indirect_buf, 0, bytemuck::cast_slice(&indirect_init));
        bytes_uploaded += (size_of::<StarUniform>() + 16) as u64;

        let compute_bg1 = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::SkyStarsCompute,
            state.stamp.as_ref(),
            None,
            0,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky stars compute"),
                    layout: &self.compute_group1_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                        },
                        wgpu::BindGroupEntry { binding: 2, resource: records_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: indirect_buf.as_entire_binding() },
                    ],
                })
            },
        );
        let draw_bg1 = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::SkyStarsDraw,
            state.stamp.as_ref(),
            None,
            0,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky stars draw"),
                    layout: &self.draw_group1_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                        },
                        wgpu::BindGroupEntry { binding: 5, resource: instances_buf.as_entire_binding() },
                    ],
                })
            },
        );

        let workgroups = (star_count as u32).div_ceil(64);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sky stars splat cull"),
                timestamp_writes: timing.compute_writes("gpu.sky_stars_cull"),
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, sky_bind_group, &[]);
            cpass.set_bind_group(1, compute_bg1.as_ref(), &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        let mut passes = 1_u64;
        let mut draws = 0_u64;
        let mut indirect_draws = 0_u64;

        if bloom_active {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky stars bloom splat"),
                timestamp_writes: timing.render_writes("gpu.sky_stars_bloom_splat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: resolve_scratch_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            bpass.set_pipeline(&self.bloom_splat_pipeline);
            bpass.set_bind_group(0, sky_bind_group, &[]);
            bpass.set_bind_group(1, draw_bg1.as_ref(), &[]);
            bpass.draw_indirect(indirect_buf.raw(), 0);
            passes += 1;
            draws += 1;
            indirect_draws += 1;
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky stars scene readd"),
                timestamp_writes: timing.render_writes("gpu.sky_stars_scene_readd"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: hdr_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                ..Default::default()
            });
            rpass.set_pipeline(&self.scene_readd_pipeline);
            rpass.set_bind_group(0, sky_bind_group, &[]);
            rpass.set_bind_group(1, draw_bg1.as_ref(), &[]);
            rpass.draw_indirect(indirect_buf.raw(), 0);
            passes += 1;
            draws += 1;
            indirect_draws += 1;
        }

        (passes, draws, 1, indirect_draws, bytes_uploaded)
    }
}

/// Lazily allocated catalogue, uniform, instance, and indirect buffers for [`SkyStarsPipelines`]
/// (`0 B` until an HDR frame draws stars).
#[derive(Debug, Default)]
pub(crate) struct SkyStarsState {
    uniform: Option<TrackedBuffer>,
    records: Option<TrackedBuffer>,
    instances: Option<TrackedBuffer>,
    indirect: Option<TrackedBuffer>,
    capacity: usize,
    active_count: usize,
    uploaded_key: Option<StarUploadKey>,
    stamp: Option<crate::renderer::ResourceStamp>,
}

impl SkyStarsState {
    pub(crate) const fn new() -> Self {
        Self {
            uniform: None,
            records: None,
            instances: None,
            indirect: None,
            capacity: 0,
            active_count: 0,
            uploaded_key: None,
            stamp: None,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.stamp = None;
        self.uploaded_key = None;
        self.active_count = 0;
        self.capacity = 0;
        self.indirect = None;
        self.instances = None;
        self.records = None;
        self.uniform = None;
    }

    fn prepare_records(&mut self, gpu: &Gpu, stars: &StarField, photometry: Photometry) -> (usize, u64) {
        let key = StarUploadKey::of(stars, photometry);
        if self.uploaded_key == Some(key) && self.uniform.is_some() {
            return (self.active_count, 0);
        }

        let records_cpu: Vec<StarGpuRecord> = if let Some(s) = stars.single_star {
            let d = normalise3(s.dir);
            let flux = star_toa_flux_rgb_uw_sr(f64::from(s.v_mag), f64::from(s.b_v), photometry);
            vec![StarGpuRecord {
                dir_mode: [d[0], d[1], d[2], if s.is_local { 1.0 } else { 0.0 }],
                toa_flux_uw_sr: [flux[0], flux[1], flux[2], 0.0],
            }]
        } else {
            let cat = bright_star_catalogue();
            let mut out = Vec::with_capacity(cat.len());
            for e in cat {
                if e.v_mag > stars.max_magnitude {
                    continue;
                }
                let eq = star_icrs_at_epoch(e, stars.clock.when);
                let flux = star_toa_flux_rgb_uw_sr(f64::from(e.v_mag), f64::from(e.b_v), photometry);
                out.push(StarGpuRecord {
                    dir_mode: [eq.x as f32, eq.y as f32, eq.z as f32, 0.0],
                    toa_flux_uw_sr: [flux[0], flux[1], flux[2], 0.0],
                });
            }
            out
        };

        let count = records_cpu.len();
        if count == 0 {
            self.active_count = 0;
            self.uploaded_key = Some(key);
            return (0, 0);
        }

        let max_cap = bright_star_catalogue().len().max(count);
        if self.uniform.is_none() || self.capacity < count {
            self.clear();
            cav_prof::count!(work, "gpu.buffers_created", 4);
            self.uniform = Some(tracked::buffer(
                gpu,
                K::Globals,
                "sky stars uniform",
                size_of::<StarUniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ));
            self.records = Some(tracked::buffer(
                gpu,
                K::Other,
                "sky stars records",
                (max_cap * size_of::<StarGpuRecord>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            self.instances = Some(tracked::buffer(
                gpu,
                K::Other,
                "sky stars instances",
                (max_cap * size_of::<StarSplatInstance>()) as u64,
                wgpu::BufferUsages::STORAGE,
            ));
            self.indirect = Some(tracked::buffer(
                gpu,
                K::Indirect,
                "sky stars indirect",
                16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ));
            self.stamp = Some(crate::renderer::ResourceStamp::new());
            self.capacity = max_cap;
        }

        let records_buf = self.records.as_ref().expect("allocated above");
        let bytes = bytemuck::cast_slice(records_cpu.as_slice());
        let bytes_len = bytes.len() as u64;
        tracked::write_buffer(gpu, records_buf, 0, bytes);
        self.active_count = count;
        self.uploaded_key = Some(key);
        (count, bytes_len)
    }
}

/// Direct horizontal solar irradiance at sea level divided by `π` (`T_sun(0, μ_s) · max(μ_s, 0) / π`,
/// `sr⁻¹` per unit extraterrestrial solar irradiance), shared between [`SkyUniform::of_with_atmosphere`]
/// and [`sample_sky_view_lut_twin`].
fn direct_sun_ground_over_pi(atm: &Atmosphere, sun_direction: [f32; 3]) -> [f32; 3] {
    let sun = normalise3(sun_direction);
    let mu_s = sun[2];
    if mu_s <= 0.0 {
        return [0.0; 3];
    }
    const STEPS: u32 = 32;
    let ground_r = atm.ground_radius_m as f32;
    let top_r = atm.top_radius_m as f32;
    let ray_len = ray_top_distance_f32(ground_r, top_r, 0.0, mu_s);
    let dt = ray_len / STEPS as f32;
    let mut tau = [0.0_f32; 3];
    for s in 0..STEPS {
        let t = (s as f32 + 0.5) * dt;
        let h = altitude_along_ray_f32(ground_r, 0.0, mu_s, t);
        let ext = atm.extinction_at_m(f64::from(h));
        for c in 0..3 {
            tau[c] += (ext[c] as f32) * dt;
        }
    }
    let scale = mu_s / std::f32::consts::PI;
    [(-tau[0]).exp() * scale, (-tau[1]).exp() * scale, (-tau[2]).exp() * scale]
}

/// Exact `f32` CPU twin of `sample_sky_view_lut` in `sky.wgsl` (including the `dir.xy == 0` pole
/// guard, night-sky emission on atmosphere-exiting rays, and the below-horizon ground bounce).
#[allow(clippy::too_many_arguments)]
fn sample_sky_view_lut_twin(
    sky: &Sky,
    lut: &SkyViewLut,
    transmittance: Option<&TransmittanceLut>,
    atm: &Atmosphere,
    observer_height_m: f32,
    direction: [f32; 3],
    sun_direction: [f32; 3],
    lut_scale: f32,
    exposure_scale: f32,
) -> [f32; 3] {
    let d_raw = normalise3(direction);
    let d = if d_raw[0] * d_raw[0] + d_raw[1] * d_raw[1] <= 1.0e-20 {
        [0.0, 0.0, if d_raw[2] >= 0.0 { 1.0 } else { -1.0 }]
    } else {
        d_raw
    };
    let sun = normalise3(sun_direction);
    let raw_sr = lut.sample(atm, observer_height_m, d);

    let ground_r = atm.ground_radius_m as f32;
    let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
    let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
    let sin_horiz = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0);
    let lat_horiz = sin_horiz.asin();
    let lat = d[2].clamp(-1.0, 1.0).asin();

    let (scatter_scale, night_on) = match sky.handover_control {
        HandoverControl::None => (lut_scale, 1.0_f32),
        HandoverControl::HardSwitchMinus18 => {
            if sun[2] > HARD_SWITCH_MINUS_18_SIN {
                (lut_scale, 0.0)
            } else {
                (0.0, 1.0)
            }
        }
    };

    let eval_night = |mu: f32| -> [f32; 3] {
        if night_on < 0.5 {
            return [0.0; 3];
        }
        let t_atm = sky.sky_transmittance_raw(atm, transmittance, h0, mu);
        let ag = sky.night_sky.airglow_unit_whites(sky.photometry) as f32;
        let bb = if sky.milky_way.enabled {
            sky.night_sky.broadband_zodiacal_only_unit_whites(sky.photometry) as f32
        } else {
            sky.night_sky.broadband_unit_whites(sky.photometry) as f32
        };
        let vr = sky.night_sky.van_rhijn_factor(ground_r, h0, mu);
        let toa_uw = ag * vr + bb;
        let uw = [t_atm[0].max(0.0) * toa_uw, t_atm[1].max(0.0) * toa_uw, t_atm[2].max(0.0) * toa_uw];
        let mw = sky.sample_milky_way_uw(d);
        [
            (uw[0] + t_atm[0].max(0.0) * mw[0]) * exposure_scale,
            (uw[1] + t_atm[1].max(0.0) * mw[1]) * exposure_scale,
            (uw[2] + t_atm[2].max(0.0) * mw[2]) * exposure_scale,
        ]
    };

    let mut sky_uw: [f32; 3] = raw_sr.map(|v| v.max(0.0) * scatter_scale);
    if lat >= lat_horiz {
        let night_uw = eval_night(d[2].max(sin_horiz));
        sky_uw = [sky_uw[0] + night_uw[0], sky_uw[1] + night_uw[1], sky_uw[2] + night_uw[2]];
    } else if sky.ground_bounce {
        let mut az = 0.0_f32;
        if d[0] * d[0] + d[1] * d[1] > 1.0e-20 {
            az = d[0].atan2(d[1]);
            if az < 0.0 {
                az += std::f32::consts::TAU;
            }
        }
        let u = (az / std::f32::consts::TAU).clamp(0.0, 1.0);
        let px = u * (SKY_VIEW_WIDTH - 1) as f32;
        let i0 = (px.floor() as u32).min(SKY_VIEW_WIDTH - 2);
        let fx = (px - i0 as f32).clamp(0.0, 1.0);
        let half_h = SKY_VIEW_HEIGHT / 2;
        let at = |ix: u32, iy: u32| lut.texels[(iy * SKY_VIEW_WIDTH + ix) as usize];

        let h0_tex = at(i0, half_h);
        let h1_tex = at(i0 + 1, half_h);
        let horiz_sr: [f32; 3] = std::array::from_fn(|c| (h0_tex[c] * (1.0 - fx) + h1_tex[c] * fx).max(0.0));
        let horiz_night = eval_night(sin_horiz);
        let horiz_uw: [f32; 3] = std::array::from_fn(|c| horiz_sr[c] * scatter_scale + horiz_night[c]);

        let d0 = at(0, SKY_DOME_ROW_45);
        let d1 = at(50, SKY_DOME_ROW_45);
        let d2 = at(100, SKY_DOME_ROW_45);
        let d3 = at(150, SKY_DOME_ROW_45);
        let mean_sky_sr: [f32; 3] =
            std::array::from_fn(|c| ((d0[c] + d1[c] + d2[c] + d3[c]) * 0.25).max(0.0));

        let direct_over_pi = direct_sun_ground_over_pi(atm, sun);
        let albedo = atm.ground_albedo.map(|v| v as f32);
        let night_gnd_uw = sky.night_sky.hemispherical_mean_unit_whites(ground_r, h0, sky.photometry)
            * exposure_scale
            * night_on;
        let ground_lit_uw: [f32; 3] = std::array::from_fn(|c| {
            albedo[c] * ((direct_over_pi[c] + mean_sky_sr[c]) * scatter_scale + night_gnd_uw)
        });

        let r0 = ground_r + h0;
        let dg0 = h0 * (2.0 * ground_r + h0);
        let rmu = r0 * d[2];
        let disc = (rmu * rmu - dg0).max(0.0);
        let d_chord = dg0 / (-rmu + disc.sqrt()).max(1.0e-6);
        let ext0 = atm.extinction_at_m(0.0).map(|v| v as f32);
        let t_chord = ext0.map(|e| (-e * d_chord).exp());
        let chord_uw: [f32; 3] = std::array::from_fn(|c| sky_uw[c] + t_chord[c] * ground_lit_uw[c]);

        let down = (sin_horiz - d[2]).max(0.0);
        let d2_down = down * down;
        let w_ground = d2_down / (d2_down + SKY_HORIZ_BLEND * SKY_HORIZ_BLEND);
        sky_uw = std::array::from_fn(|c| horiz_uw[c] * (1.0 - w_ground) + chord_uw[c] * w_ground);
    }

    sky_uw.map(|v| v.max(0.0))
}

fn disc_tangent_basis(centre_dir: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let hint = if centre_dir[2].abs() > 0.99 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = normalise3([
        hint[1] * centre_dir[2] - hint[2] * centre_dir[1],
        hint[2] * centre_dir[0] - hint[0] * centre_dir[2],
        hint[0] * centre_dir[1] - hint[1] * centre_dir[0],
    ]);
    let v = [
        centre_dir[1] * u[2] - centre_dir[2] * u[1],
        centre_dir[2] * u[0] - centre_dir[0] * u[2],
        centre_dir[0] * u[1] - centre_dir[1] * u[0],
    ];
    (u, v, centre_dir)
}

#[derive(Clone, Copy)]
struct DiscPixelSample {
    cov: f32,
    q_ov: [f32; 2],
    h_px: f32,
}

impl DiscPixelSample {
    const EMPTY: Self = Self { cov: 0.0, q_ov: [0.0, 0.0], h_px: 0.0 };
}

#[allow(clippy::too_many_arguments)]
fn disc_pixel_coverage_twin(
    camera: &SkyCamera,
    px: u32,
    py: u32,
    fault: u32,
    raster_only: bool,
    ray_c: [f32; 3],
    centre_dir: [f32; 3],
    angular_radius_rad: f32,
) -> DiscPixelSample {
    let tan_r = angular_radius_rad.tan();
    if !tan_r.is_finite() || tan_r <= 0.0 || dot3(ray_c, centre_dir) <= 0.0 {
        return DiscPixelSample::EMPTY;
    }
    let is_persp = dot3(camera.right_scaled, camera.right_scaled) > 0.0
        && dot3(camera.up_scaled, camera.up_scaled) > 0.0;
    if !is_persp {
        let ang = dot3(ray_c, centre_dir).clamp(-1.0, 1.0).acos();
        if ang <= angular_radius_rad {
            let (u_ax, v_ax, d_ax) = disc_tangent_basis(centre_dir);
            let w_c = dot3(ray_c, d_ax).max(1.0e-5);
            let q_cx = dot3(ray_c, u_ax) / (w_c * tan_r);
            let q_cy = dot3(ray_c, v_ax) / (w_c * tan_r);
            return DiscPixelSample { cov: 1.0, q_ov: [q_cx, q_cy], h_px: 0.0 };
        }
        return DiscPixelSample::EMPTY;
    }

    let inv_w = 1.0 / (camera.size[0].max(1) as f32);
    let inv_h = 1.0 / (camera.size[1].max(1) as f32);
    let r_len = dot3(camera.right_scaled, camera.right_scaled).sqrt();
    let u_len = dot3(camera.up_scaled, camera.up_scaled).sqrt();
    let px_step_bound = r_len * (2.0 * inv_w) + u_len * (2.0 * inv_h);
    let bound = 2.0 * tan_r + px_step_bound;
    let cd = [ray_c[0] - centre_dir[0], ray_c[1] - centre_dir[1], ray_c[2] - centre_dir[2]];
    if dot3(cd, cd) > bound * bound {
        return DiscPixelSample::EMPTY;
    }
    let (u_ax, v_ax, d_ax) = disc_tangent_basis(centre_dir);
    let w_c = dot3(ray_c, d_ax).max(1.0e-5);
    let q_cx = dot3(ray_c, u_ax) / (w_c * tan_r);
    let q_cy = dot3(ray_c, v_ax) / (w_c * tan_r);

    let offsets = [[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut corners = [[0.0_f32; 2]; 4];
    for k in 0..4 {
        let u = (px as f32 + offsets[k][0]) * inv_w;
        let v = (py as f32 + offsets[k][1]) * inv_h;
        let mut sx = 2.0 * u - 1.0;
        if fault >= 1 {
            sx = -sx;
        }
        let sy = 1.0 - 2.0 * v;
        let raw_k = [
            camera.forward[0] + sx * camera.right_scaled[0] + sy * camera.up_scaled[0],
            camera.forward[1] + sx * camera.right_scaled[1] + sy * camera.up_scaled[1],
            camera.forward[2] + sx * camera.right_scaled[2] + sy * camera.up_scaled[2],
        ];
        let w_k = dot3(raw_k, d_ax);
        if w_k <= 1.0e-5 {
            return DiscPixelSample::EMPTY;
        }
        corners[k] = [dot3(raw_k, u_ax) / (w_k * tan_r), dot3(raw_k, v_ax) / (w_k * tan_r)];
    }

    let mut quad_area = 0.0_f32;
    for k in 0..4 {
        let a = corners[k];
        let b = corners[(k + 1) & 3];
        quad_area += 0.5 * (a[0] * b[1] - a[1] * b[0]);
    }
    if quad_area.abs() <= 1.0e-20 {
        return DiscPixelSample::EMPTY;
    }
    let h_px = 0.5 * quad_area.abs().max(1.0e-12).sqrt();
    if raster_only {
        return if q_cx * q_cx + q_cy * q_cy <= 1.0 {
            DiscPixelSample { cov: 1.0, q_ov: [q_cx, q_cy], h_px }
        } else {
            DiscPixelSample::EMPTY
        };
    }
    let (cov, q_ov) = circle_quad_coverage_and_centroid(corners, 1.0);
    if cov <= 0.0 {
        return DiscPixelSample::EMPTY;
    }
    DiscPixelSample { cov, q_ov, h_px }
}

#[allow(clippy::too_many_arguments)]
fn disc_pixel_sun_limb_twin(
    camera: &SkyCamera,
    px: u32,
    py: u32,
    fault: u32,
    raster_only: bool,
    limb_on: bool,
    table: &LimbDarkeningTable,
    ray_c: [f32; 3],
    sun_dir: [f32; 3],
    angular_radius_rad: f32,
) -> (f32, [f32; 3]) {
    let tan_r = angular_radius_rad.tan();
    if !tan_r.is_finite() || tan_r <= 0.0 || dot3(ray_c, sun_dir) <= 0.0 {
        return (0.0, [0.0; 3]);
    }
    let is_persp = dot3(camera.right_scaled, camera.right_scaled) > 0.0
        && dot3(camera.up_scaled, camera.up_scaled) > 0.0;
    if !is_persp {
        let ang = dot3(ray_c, sun_dir).clamp(-1.0, 1.0).acos();
        if ang <= angular_radius_rad {
            let (u_ax, v_ax, d_ax) = disc_tangent_basis(sun_dir);
            let w_c = dot3(ray_c, d_ax).max(1.0e-5);
            let q_cx = dot3(ray_c, u_ax) / (w_c * tan_r);
            let q_cy = dot3(ray_c, v_ax) / (w_c * tan_r);
            let r_c = (q_cx * q_cx + q_cy * q_cy).sqrt().clamp(0.0, 1.0);
            let mu = (1.0 - r_c * r_c).max(0.0).sqrt();
            let limb = if limb_on { table.sample(mu) } else { [1.0; 3] };
            return (1.0, limb);
        }
        return (0.0, [0.0; 3]);
    }

    let inv_w = 1.0 / (camera.size[0].max(1) as f32);
    let inv_h = 1.0 / (camera.size[1].max(1) as f32);
    let r_len = dot3(camera.right_scaled, camera.right_scaled).sqrt();
    let u_len = dot3(camera.up_scaled, camera.up_scaled).sqrt();
    let px_step_bound = r_len * (2.0 * inv_w) + u_len * (2.0 * inv_h);
    let bound = 2.0 * tan_r + px_step_bound;
    let cd = [ray_c[0] - sun_dir[0], ray_c[1] - sun_dir[1], ray_c[2] - sun_dir[2]];
    if dot3(cd, cd) > bound * bound {
        return (0.0, [0.0; 3]);
    }
    let (u_ax, v_ax, d_ax) = disc_tangent_basis(sun_dir);
    let w_c = dot3(ray_c, d_ax).max(1.0e-5);
    let q_cx = dot3(ray_c, u_ax) / (w_c * tan_r);
    let q_cy = dot3(ray_c, v_ax) / (w_c * tan_r);

    let offsets = [[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut corners = [[0.0_f32; 2]; 4];
    for k in 0..4 {
        let u = (px as f32 + offsets[k][0]) * inv_w;
        let v = (py as f32 + offsets[k][1]) * inv_h;
        let mut sx = 2.0 * u - 1.0;
        if fault >= 1 {
            sx = -sx;
        }
        let sy = 1.0 - 2.0 * v;
        let raw_k = [
            camera.forward[0] + sx * camera.right_scaled[0] + sy * camera.up_scaled[0],
            camera.forward[1] + sx * camera.right_scaled[1] + sy * camera.up_scaled[1],
            camera.forward[2] + sx * camera.right_scaled[2] + sy * camera.up_scaled[2],
        ];
        let w_k = dot3(raw_k, d_ax);
        if w_k <= 1.0e-5 {
            return (0.0, [0.0; 3]);
        }
        corners[k] = [dot3(raw_k, u_ax) / (w_k * tan_r), dot3(raw_k, v_ax) / (w_k * tan_r)];
    }

    if raster_only {
        let r2_c = q_cx * q_cx + q_cy * q_cy;
        return if r2_c <= 1.0 {
            let mu = (1.0 - r2_c).max(0.0).sqrt();
            let limb = if limb_on { table.sample(mu) } else { [1.0; 3] };
            (1.0, limb)
        } else {
            (0.0, [0.0; 3])
        };
    }

    let cov = circle_quad_coverage_and_centroid(corners, 1.0).0;
    if cov <= 0.0 {
        return (0.0, [0.0; 3]);
    }
    let radial = if limb_on { table.radial_flux_table() } else { [[0.5; 3]; LIMB_TABLE_LEN] };
    let limb_cov = circle_quad_limb_coverage(corners, 1.0, &radial);
    (cov, limb_cov)
}

/// Solid angle (steradians) subtended by perspective pixel `(px, py)` of `camera`.
#[must_use]
pub fn pixel_solid_angle_sr(camera: &SkyCamera, px: u32, py: u32) -> f32 {
    if dot3(camera.right_scaled, camera.right_scaled) <= 0.0 {
        return 0.0;
    }
    let inv_w = 1.0 / (camera.size[0].max(1) as f32);
    let inv_h = 1.0 / (camera.size[1].max(1) as f32);
    let ray_at = |dx: f32, dy: f32| {
        let sx = 2.0 * (px as f32 + dx) * inv_w - 1.0;
        let sy = 1.0 - 2.0 * (py as f32 + dy) * inv_h;
        normalise3([
            camera.forward[0] + sx * camera.right_scaled[0] + sy * camera.up_scaled[0],
            camera.forward[1] + sx * camera.right_scaled[1] + sy * camera.up_scaled[1],
            camera.forward[2] + sx * camera.right_scaled[2] + sy * camera.up_scaled[2],
        ])
    };
    let d00 = ray_at(0.0, 0.0);
    let d10 = ray_at(1.0, 0.0);
    let d11 = ray_at(1.0, 1.0);
    let d01 = ray_at(0.0, 1.0);
    let tri_area = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr =
            [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
        0.5 * dot3(cr, cr).sqrt()
    };
    tri_area(d00, d10, d11) + tri_area(d00, d11, d01)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn normalise3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt();
    if len > 1.0e-12 { scale3(v, 1.0 / len) } else { [0.0, 0.0, 1.0] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::Vec3;
    use cav_core::atmosphere::{
        AtmosphereLuts, SKY_VIEW_HEIGHT, SKY_VIEW_WIDTH, TRANSMITTANCE_HEIGHT, TRANSMITTANCE_WIDTH,
    };
    use cav_sim::{DrawStyle, NamedView, Projection, ViewSpec};

    fn sun_dir(elev_deg: f32, az_deg: f32) -> [f32; 3] {
        let e = elev_deg.to_radians();
        let a = az_deg.to_radians();
        [e.cos() * a.sin(), e.cos() * a.cos(), e.sin()]
    }

    fn dir_from_angles(elev_deg: f32, az_deg: f32) -> [f32; 3] {
        sun_dir(elev_deg, az_deg)
    }

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    fn wgsl_constants_agree(wgsl: &str) -> bool {
        let float_ok = [
            ("PI", std::f32::consts::PI),
            ("TAU", std::f32::consts::TAU),
            ("FRAC_PI_2", std::f32::consts::FRAC_PI_2),
            ("SKY_HORIZ_BLEND", SKY_HORIZ_BLEND),
            ("TONE_KNEE", daylight::TONE_KNEE),
            ("TONE_OFFSET", daylight::TONE_OFFSET),
            ("TONE_DARK", daylight::TONE_DARK),
            ("TONE_DESATURATION", daylight::TONE_DESATURATION),
        ]
        .iter()
        .all(|(name, want)| {
            wgsl.lines()
                .find(|l| l.starts_with(&format!("const {name}:")))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').parse::<f32>().ok())
                .is_some_and(|got| (got - want).abs() < 1.0e-6)
        });
        let uint_ok = [
            ("SKY_W", SKY_VIEW_WIDTH),
            ("SKY_H", SKY_VIEW_HEIGHT),
            ("SKY_DOME_ROW_45", SKY_DOME_ROW_45),
            ("TRANS_W", TRANSMITTANCE_WIDTH),
            ("TRANS_H", TRANSMITTANCE_HEIGHT),
            ("LIMB_N", LIMB_TABLE_LEN as u32),
        ]
        .iter()
        .all(|(name, want)| {
            wgsl.lines()
                .find(|l| l.starts_with(&format!("const {name}:")))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').trim_end_matches('u').parse::<u32>().ok())
                .is_some_and(|got| got == *want)
        });
        float_ok && uint_ok && wgsl.contains("6.25 * darkest * darkest")
    }

    #[test]
    fn the_sky_shader_validates_and_holds_the_tone_and_lut_constants() {
        assert_eq!(size_of::<SkyUniform>(), 95 * 16);
        let wgsl = shader_source();
        assert_eq!(validate_wgsl(wgsl), Ok(()));
        assert_eq!(validate_wgsl(splat_shader_source()), Ok(()));
        assert_eq!(validate_wgsl(stars_shader_source()), Ok(()));
        assert!(wgsl_constants_agree(wgsl));

        // Controls: omitting `tone.wgsl` fails naga, and an edited constant fails the constant check.
        let broken = include_str!("sky.wgsl");
        assert!(validate_wgsl(broken).is_err(), "sky.wgsl requires tone.wgsl for neutral_tone");
        let drifted = wgsl.replace("const SKY_W: u32 = 200u;", "const SKY_W: u32 = 192u;");
        assert_ne!(drifted, wgsl);
        assert!(!wgsl_constants_agree(&drifted));
    }

    /// SKY-2 (analytic & LUT sky-dome properties): horizon brighter than zenith in clear daytime
    /// air, deep-blue zenith (`B > G > R`), azimuthal brightening toward the sun, smooth horizon
    /// continuity and finiteness across zenith/horizon/nadir, and photometric unit-white scaling
    /// `pi * (L / E_sun)` landing in `[0.02, 0.60]` unit whites at `30°..60°` sun.
    #[test]
    fn sky2_atmosphere_and_analytic_domes_obey_daytime_physics_continuity_and_unit_whites() {
        let sky_atmo = Sky::default();
        let sky_analytic = Sky { mode: SkyMode::Analytic, ..Sky::default() };
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let cam = AerialCamera::default();

        for elev_deg in [30.0_f32, 44.6, 60.0] {
            let sun = sun_dir(elev_deg, 220.0);
            let luts = AtmosphereLuts::build(&sky_atmo.atmosphere, &cam, sun);

            for (label, sky, lut) in
                [("Atmosphere", &sky_atmo, Some(&luts.sky_view)), ("Analytic", &sky_analytic, None)]
            {
                // (a) Zenith is deep blue (B > G > R) and horizon is brighter than zenith in all channels.
                let zenith = sky.sample_linear(lut, h0, [0.0, 0.0, 1.0], sun);
                let anti_horiz = sky.sample_linear(lut, h0, dir_from_angles(2.0, 40.0), sun);
                let solar_horiz = sky.sample_linear(lut, h0, dir_from_angles(2.0, 220.0), sun);

                assert!(
                    zenith[2] > zenith[1] && zenith[1] > zenith[0],
                    "{label} @ {elev_deg} deg: zenith must be blue (B > G > R), got {zenith:?}"
                );
                for c in 0..3 {
                    assert!(
                        anti_horiz[c] > zenith[c] && solar_horiz[c] > zenith[c],
                        "{label} @ {elev_deg} deg channel {c}: horizon ({anti_horiz:?}, {solar_horiz:?}) \
                         must exceed zenith {zenith:?}"
                    );
                }

                // (b) Azimuthal brightening toward the sun (solar side > perpendicular > anti-solar
                // in green/red, and monotonic across the solar hemisphere 90 deg -> 0 deg).
                let mut prev_luma = 0.0_f32;
                for delta_az in [90.0_f32, 60.0, 30.0, 10.0, 0.0] {
                    let d = dir_from_angles(12.0, 220.0 + delta_az);
                    let rgb = sky.sample_linear(lut, h0, d, sun);
                    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    assert!(
                        luma > prev_luma,
                        "{label} @ {elev_deg} deg: luma must rise toward sun (delta_az={delta_az}: \
                         {luma} <= {prev_luma})"
                    );
                    prev_luma = luma;
                }
                let anti_12 = sky.sample_linear(lut, h0, dir_from_angles(12.0, 40.0), sun);
                let solar_12 = sky.sample_linear(lut, h0, dir_from_angles(12.0, 220.0), sun);
                assert!(
                    solar_12[0] > anti_12[0] && solar_12[1] > anti_12[1] && solar_12[2] > anti_12[2],
                    "{label} @ {elev_deg} deg: solar side {solar_12:?} must exceed anti-solar {anti_12:?}"
                );

                // (d) Photometric unit-white range `[0.02, 0.60]` in green and blue at zenith and
                // anti-solar horizon (`atmosphere.md` §1.4 M6).
                for (where_label, sample) in [("zenith", zenith), ("anti-solar horizon", anti_horiz)] {
                    for ch in [1, 2] {
                        assert!(
                            (0.02..=0.60).contains(&sample[ch]),
                            "{label} @ {elev_deg} deg {where_label} ch={ch}: {} outside [0.02, 0.60] \
                             unit whites ({sample:?})",
                            sample[ch]
                        );
                    }
                }
            }
        }

        // In Analytic mode, every channel is strictly monotonic with `cos_theta` across the full
        // 180-degree azimuth sweep from anti-solar to solar.
        let sun = sun_dir(40.0, 180.0);
        let mut last = [0.0_f32; 3];
        for step in 0..=18 {
            let az = step as f32 * 10.0; // 0 deg (anti-solar) -> 180 deg (solar)
            let rgb = sky_analytic.sample_linear(None, h0, dir_from_angles(10.0, az), sun);
            for c in 0..3 {
                assert!(rgb[c] > last[c], "Analytic step {step} ch {c}: {} <= {}", rgb[c], last[c]);
            }
            last = rgb;
        }

        // (c) Finiteness across the entire sphere (including exact +/-Z poles and zero vector) and
        // smooth continuity across the horizon.
        let luts = AtmosphereLuts::build(&sky_atmo.atmosphere, &cam, sun);
        for d in [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ] {
            for (sky, lut) in [(&sky_atmo, Some(&luts.sky_view)), (&sky_analytic, None)] {
                let c = sky.sample_finished(lut, h0, d, sun, true);
                assert!(c.iter().all(|v| v.is_finite() && *v >= 0.0), "non-finite sky at {d:?}: {c:?}");
            }
        }
        // Analytic continuity across z = 0 (`+/- 1e-3` rad -> `< 5e-3` unit whites).
        let eps_deg = 1.0e-3_f32.to_degrees();
        let above_0 = sky_analytic.sample_linear(None, h0, dir_from_angles(eps_deg, 90.0), sun);
        let below_0 = sky_analytic.sample_linear(None, h0, dir_from_angles(-eps_deg, 90.0), sun);
        let mut worst_analytic_step = 0.0_f32;
        for c in 0..3 {
            let step = (above_0[c] - below_0[c]).abs();
            worst_analytic_step = worst_analytic_step.max(step);
            assert!(
                step < 5.0e-3,
                "Analytic horizon discontinuity ch {c}: {above_0:?} vs {below_0:?} (step={step})"
            );
        }
        // Atmosphere continuity within the upper sky hemisphere just above `lat_horiz` and within
        // the lower ground-chord hemisphere just below `lat_horiz` (`2e-3` rad span `< 5e-3` unit whites).
        let ground_r = sky_atmo.atmosphere.ground_radius_m as f32;
        let lat_horiz_deg = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0).asin().to_degrees();
        let above_a = sky_atmo.sample_linear(
            Some(&luts.sky_view),
            h0,
            dir_from_angles(lat_horiz_deg + 0.5 * eps_deg, 90.0),
            sun,
        );
        let above_b = sky_atmo.sample_linear(
            Some(&luts.sky_view),
            h0,
            dir_from_angles(lat_horiz_deg + 2.5 * eps_deg, 90.0),
            sun,
        );
        let mut worst_atmo_step = 0.0_f32;
        for c in 0..3 {
            let step = (above_a[c] - above_b[c]).abs();
            worst_atmo_step = worst_atmo_step.max(step);
            assert!(
                step < 5.0e-3,
                "Atmosphere above-horizon step ch {c}: {above_a:?} vs {above_b:?} (step={step})"
            );
        }
        let sun_45 = daylight::Daylight::BEAUTY.sun_direction;
        let luts_45 = AtmosphereLuts::build(&sky_atmo.atmosphere, &cam, sun_45);
        let z_atmo = sky_atmo.sample_linear(Some(&luts_45.sky_view), h0, [0.0, 0.0, 1.0], sun_45);
        let h_atmo = sky_atmo.sample_linear(Some(&luts_45.sky_view), h0, dir_from_angles(2.0, 40.0), sun_45);
        let z_ana = sky_analytic.sample_linear(None, h0, [0.0, 0.0, 1.0], sun_45);
        let h_ana = sky_analytic.sample_linear(None, h0, dir_from_angles(2.0, 40.0), sun_45);
        eprintln!(
            "SKY-2 measured @ 44.6 deg sun:\n  Atmosphere zenith={z_atmo:?}, anti-horiz={h_atmo:?}, \
             above-horiz 2e-3 rad step={worst_atmo_step:.3e}\n  Analytic   zenith={z_ana:?}, \
             anti-horiz={h_ana:?}, +/-1e-3 rad z=0 step={worst_analytic_step:.3e}"
        );

        // Paired failing controls for SKY-2:
        // Control (i): omitting the `pi` steradian-to-unit-white factor (`1.0 * L / E_sun`) drops
        // zenith green radiance at 45 deg below `0.02` unit whites!
        let missing_pi = Sky { unit_white_per_sr_override: Some(1.0), ..sky_atmo };
        let wrong_zenith = missing_pi.sample_linear(Some(&luts.sky_view), h0, [0.0, 0.0, 1.0], sun);
        assert!(
            wrong_zenith[1] < 0.02,
            "SKY-2 control (i): omitting pi must drop zenith green below 0.02 unit whites, got {wrong_zenith:?}"
        );

        // Control (ii): zeroing Rayleigh and Mie scattering collapses `SkyViewLut` to `[0, 0, 0]`,
        // failing `[0.02, 0.60]` (when night-sky emission is also turned off).
        let mut vacuum = sky_atmo.atmosphere;
        vacuum.rayleigh_scattering_per_m = [0.0; 3];
        vacuum.mie_scattering_per_m = [0.0; 3];
        let vacuum_luts = AtmosphereLuts::build(&vacuum, &cam, sun);
        let vacuum_sky = Sky { atmosphere: vacuum, night_sky: NightSky::OFF, ..sky_atmo };
        assert_eq!(
            vacuum_sky.sample_linear(Some(&vacuum_luts.sky_view), h0, [0.0, 0.0, 1.0], sun),
            [0.0, 0.0, 0.0]
        );
    }

    /// SKY-2(e): camera ray reconstruction matches `Camera::pixel` to `< 1e-4` px across all
    /// `NamedView`s (including `Top`/`Bottom` `+/-90` deg pitch) and wide/portrait aspect ratios,
    /// and collapses to parallel `camera.forward` rays in `Projection::Orthographic`.
    #[test]
    fn sky_camera_reconstructs_perspective_and_orthographic_rays_without_singularities() {
        let scene = SceneSpec::room();
        let mut worst_px_err = 0.0_f64;
        for size in [[1280, 720], [1600, 600], [600, 600], [300, 900]] {
            let aspect = f64::from(size[0]) / f64::from(size[1]);
            for named in NamedView::ALL {
                let view = ViewSpec::framing(&scene, named, Projection::Perspective, DrawStyle::Shaded);
                let cam = Camera::new(&view, aspect);
                let sky_cam = SkyCamera::of(&cam, size, DEFAULT_OBSERVER_HEIGHT_M);
                let eye_world = cam.origin + cam.eye;

                for (px, py) in [
                    (0, 0),
                    (size[0] / 2, size[1] / 2),
                    (size[0] - 1, size[1] - 1),
                    (size[0] / 4, 3 * size[1] / 4),
                ] {
                    let ray = sky_cam.pixel_ray(px, py);
                    let len = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt();
                    assert!((len - 1.0).abs() < 1.0e-6, "non-unit ray: {ray:?}");
                    let world_pt = eye_world + Vec3::from_array(ray.map(f64::from)) * 50.0;
                    let [got_x, got_y] = cam.pixel(world_pt, size).expect("ray ahead of camera");
                    let (want_x, want_y) = (f64::from(px) + 0.5, f64::from(py) + 0.5);
                    let err = (got_x - want_x).abs().max((got_y - want_y).abs());
                    worst_px_err = worst_px_err.max(err);
                    assert!(
                        err < 1.0e-4,
                        "{named:?} {size:?} ({px},{py}): projected ({got_x},{got_y}) != ({want_x},{want_y}) (err={err:.3e})"
                    );
                }

                // Orthographic: every pixel looks along `camera.forward`.
                let ortho_view = ViewSpec { projection: Projection::Orthographic, ..view };
                let ortho_cam = Camera::new(&ortho_view, aspect);
                let ortho_sky = SkyCamera::of(&ortho_cam, size, DEFAULT_OBSERVER_HEIGHT_M);
                let want_fwd = normalise3(ortho_cam.forward.to_f32());
                for (px, py) in [(0, 0), (size[0] / 2, size[1] / 2), (size[0] - 1, size[1] - 1)] {
                    let ray = ortho_sky.pixel_ray(px, py);
                    for c in 0..3 {
                        assert!((ray[c] - want_fwd[c]).abs() < 1.0e-6);
                    }
                }
            }
        }

        // Control (iii) & fault control:
        // 1. Omitting portrait `(FRAMING_ASPECT / aspect).max(1.0)` on a `300 x 900` pane misses
        //    `Camera::pixel` at `(15, 45)` by > 100 px.
        let portrait_size = [300, 900];
        let portrait_aspect = 300.0 / 900.0;
        let view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
        let cam = Camera::new(&view, portrait_aspect);
        let unscaled_tan_y = (0.5 * FOV_Y_DEGREES).to_radians().tan() as f32;
        let wrong_cam = SkyCamera {
            size: portrait_size,
            observer_height_m: DEFAULT_OBSERVER_HEIGHT_M,
            forward: normalise3(cam.forward.to_f32()),
            right_scaled: scale3(cam.right.to_f32(), unscaled_tan_y * portrait_aspect as f32),
            up_scaled: scale3(cam.up.to_f32(), unscaled_tan_y),
        };
        let wrong_ray = wrong_cam.pixel_ray(15, 45);
        let [wx, wy] = cam
            .pixel(cam.origin + cam.eye + Vec3::from_array(wrong_ray.map(f64::from)) * 50.0, portrait_size)
            .unwrap();
        assert!((wx - 15.5).hypot(wy - 45.5) > 100.0, "portrait control must miss by > 100 px");

        // 2. `fault = 1` mirrors horizontal `sx`, moving off-centre pixel `(20, 90)` across the screen.
        let cam_wide = Camera::new(&view, 320.0 / 180.0);
        let right_cam = SkyCamera::of(&cam_wide, [320, 180], DEFAULT_OBSERVER_HEIGHT_M);
        let faulty_ray = right_cam.pixel_ray_with_fault(20, 90, 1);
        let [fx, _] = cam_wide
            .pixel(
                cam_wide.origin + cam_wide.eye + Vec3::from_array(faulty_ray.map(f64::from)) * 50.0,
                [320, 180],
            )
            .unwrap();
        eprintln!(
            "SKY-2(e) worst f32 ray reprojection error across all views & sizes: {worst_px_err:.3e} px"
        );
        assert!((fx - 299.5).abs() < 0.01 && (fx - 20.5).abs() > 250.0);
    }

    /// AP-4(b): uncovered background rays below the geometric horizon (`lat < lat_horiz`) on finite
    /// `Patch` worlds (`town`, `town-colour`, `thin3d`, pinned to `h0 = 1.6 m`) join continuously
    /// across `lat_horiz +/- 1e-3` rad (`jump < 2e-3` unit whites) and retain daytime lit-ground +
    /// horizon haze luminance `>= 0.05` unit whites across `[-45 deg, 0 deg]`.
    /// Control: disabling `ground_bounce` (`false`, the bare air-chord integral of `TASK-S21-04`)
    /// collapses to `< 0.002` unit whites at `-15 deg` and steps by `> 0.08` unit whites across
    /// `lat_horiz`.
    #[test]
    fn ap4_below_horizon_ground_bounce_eliminates_void_band_and_stays_continuous() {
        let sky = Sky::default();
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let sun = daylight::Daylight::BEAUTY.sun_direction;
        let cam = AerialCamera::default();
        let luts = AtmosphereLuts::build(&sky.atmosphere, &cam, sun);
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

        let ground_r = sky.atmosphere.ground_radius_m as f32;
        let lat_horiz_deg = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0).asin().to_degrees();
        let eps_deg = 1.0e-3_f32.to_degrees();

        // 1. Direct C^0 continuity right across `lat_horiz + 1e-3` rad vs `lat_horiz - 1e-3` rad.
        let mut worst_horiz_jump = 0.0_f32;
        for az_deg in [0.0_f32, 90.0, 180.0, 220.0, 310.0] {
            let just_above = sky.sample_linear(
                Some(&luts.sky_view),
                h0,
                dir_from_angles(lat_horiz_deg + eps_deg, az_deg),
                sun,
            );
            let just_below = sky.sample_linear(
                Some(&luts.sky_view),
                h0,
                dir_from_angles(lat_horiz_deg - eps_deg, az_deg),
                sun,
            );
            for c in 0..3 {
                let jump = (just_above[c] - just_below[c]).abs();
                worst_horiz_jump = worst_horiz_jump.max(jump);
                assert!(
                    jump < 2.0e-3,
                    "horizon jump at az={az_deg} ch {c}: above={just_above:?} vs below={just_below:?} (jump={jump})"
                );
            }
        }

        // 2. No near-black void band anywhere in `[-45 deg, 0 deg]` in daytime clear air.
        let mut min_below_luma = f32::INFINITY;
        for elev_deg in [-0.2_f32, -1.0, -3.0, -8.0, -15.0, -25.0, -45.0] {
            for az_deg in [40.0_f32, 130.0, 220.0, 310.0] {
                let rgb = sky.sample_linear(Some(&luts.sky_view), h0, dir_from_angles(elev_deg, az_deg), sun);
                let y = luma(rgb);
                min_below_luma = min_below_luma.min(y);
                assert!(
                    y >= 0.05,
                    "below-horizon void at elev={elev_deg}, az={az_deg}: {rgb:?} (luma={y} < 0.05)"
                );
            }
        }

        // Control: disabling `ground_bounce` drops `-15 deg` luma below `0.002` unit whites and
        // creates a `> 0.08` unit-white cliff across `lat_horiz +/- 1e-3` rad.
        let no_bounce = Sky { ground_bounce: false, ..sky };
        let void_15 = no_bounce.sample_linear(Some(&luts.sky_view), h0, dir_from_angles(-15.0, 90.0), sun);
        let void_below = no_bounce.sample_linear(
            Some(&luts.sky_view),
            h0,
            dir_from_angles(lat_horiz_deg - eps_deg, 90.0),
            sun,
        );
        let sky_above = no_bounce.sample_linear(
            Some(&luts.sky_view),
            h0,
            dir_from_angles(lat_horiz_deg + eps_deg, 90.0),
            sun,
        );
        let cliff = (sky_above[2] - void_below[2]).abs();
        eprintln!(
            "AP-4(b) below-horizon sky: worst_horiz_jump={worst_horiz_jump:.3e}, min_below_luma={min_below_luma:.4} \
             (control no-bounce @ -15 deg luma={:.5}, horizon cliff={cliff:.4})",
            luma(void_15)
        );
        assert!(luma(void_15) < 0.002, "control must collapse to near-black void, got {void_15:?}");
        assert!(cliff > 0.08, "control must step across horizon by > 0.08 unit whites, got {cliff}");
    }

    #[test]
    fn sd_cpu_twin_disc_flux_limb_transmittance_and_moon() {
        // 1. Integrated Sun flux across a perspective frame equals `(pi / Omega) * Omega = pi`
        //    within 1 % across both sub-pixel (`0.2 px`) and resolved (`8 px`) angular radii,
        //    both with Neckel-Labs P5 limb darkening ON and OFF (`NoTransmittance` TOA test).
        let scene = SceneSpec::room();
        let mut view =
            ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
        view.yaw = 0.0;
        view.pitch = -30.0; // looking 30 deg above North horizon (+Y/+Z)
        let size = [128_u32, 128];
        let cam = Camera::new(&view, 1.0);
        let sky_cam = SkyCamera::of(&cam, size, DEFAULT_OBSERVER_HEIGHT_M);
        let sun = normalise3(sky_cam.forward);

        let fov_px_rad = 2.0 * dot3(sky_cam.up_scaled, sky_cam.up_scaled).sqrt() / size[1] as f32;
        for diam_px in [0.2_f32, 1.3, 4.0, 8.0, 14.0] {
            let r_rad = 0.5 * diam_px * fov_px_rad;
            for limb_on in [true, false] {
                let sky_cfg = Sky {
                    mode: SkyMode::Analytic,
                    analytic: AnalyticSky {
                        zenith: [0.0; 3],
                        horizon: [0.0; 3],
                        solar_glow: [0.0; 3],
                        ground: [0.0; 3],
                    },
                    sun_angular_radius_rad: r_rad,
                    limb_darkening: limb_on,
                    disc_control: DiscControl::NoTransmittance,
                    ..Sky::default()
                };
                let mut sum_flux = [0.0_f64; 3];
                for py in 48..80_u32 {
                    for px in 48..80_u32 {
                        let px_rgb = sky_cfg.sample_pixel_linear_with_luts(
                            &sky_cfg.atmosphere,
                            None,
                            None,
                            &sky_cam,
                            px,
                            py,
                            sun,
                        );
                        let omega_px = f64::from(pixel_solid_angle_sr(&sky_cam, px, py));
                        for c in 0..3 {
                            sum_flux[c] += f64::from(px_rgb[c]) * omega_px;
                        }
                    }
                }
                for (c, &f) in sum_flux.iter().enumerate() {
                    let rel_err = (f - std::f64::consts::PI).abs() / std::f64::consts::PI;
                    assert!(
                        rel_err <= 0.01,
                        "diam={diam_px} px, limb={limb_on}, ch={c}: flux={f:.6} != pi (err={:.3}% > 1%)",
                        rel_err * 100.0
                    );
                }
            }
        }

        // 2. Low-elevation sunset disc (`2 deg`): `TransmittanceLut` dims and reddens (`B/R < 0.05`),
        //    whereas `DiscControl::NoTransmittance` leaves `B/R > 0.5`. Below geometric horizon
        //    (`-2 deg`) returns `0.0` RGB from disc.
        let atm = Atmosphere::clear_50km();
        let luts = AtmosphereLuts::build(&atm, &sky_cam.to_aerial_camera(), sun_dir(2.0, 0.0));
        let sky_sunset = Sky::default();
        let disc_sunset = sky_sunset.sample_discs_point_twin(
            &atm,
            Some(&luts.transmittance),
            DEFAULT_OBSERVER_HEIGHT_M,
            sun_dir(2.0, 0.0),
            sun_dir(2.0, 0.0),
        );
        let br_sunset = disc_sunset[2] / disc_sunset[0];
        assert!(br_sunset < 0.05, "2 deg sunset disc must be red (B/R={br_sunset:.4} >= 0.05)");

        let sky_no_t = Sky { disc_control: DiscControl::NoTransmittance, ..sky_sunset };
        let disc_no_t = sky_no_t.sample_discs_point_twin(
            &atm,
            Some(&luts.transmittance),
            DEFAULT_OBSERVER_HEIGHT_M,
            sun_dir(2.0, 0.0),
            sun_dir(2.0, 0.0),
        );
        assert!(disc_no_t[2] / disc_no_t[0] > 0.5, "control: NoTransmittance must leave B/R > 0.5");

        let disc_below = sky_sunset.sample_discs_point_twin(
            &atm,
            Some(&luts.transmittance),
            DEFAULT_OBSERVER_HEIGHT_M,
            dir_from_angles(-2.0, 0.0),
            dir_from_angles(-2.0, 0.0),
        );
        assert_eq!(disc_below, [0.0; 3], "below-horizon Sun disc must vanish");
    }

    #[test]
    fn tw1_sky_dome_continuous_plus10_to_minus20_and_hard_switch_control() {
        use cav_core::atmosphere::{MultiScatteringLut, SkyViewLut, TransmittanceLut};
        use cav_core::photometry::{LUMA, PreExposure};

        let atm = Atmosphere::clear_50km();
        let trans = TransmittanceLut::build(&atm);
        let ms = MultiScatteringLut::build(&atm, &trans);
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let photometry = Photometry::DEFAULT;
        let night_sky = NightSky::JENSEN_2001;
        let no_moon = [0.0, 0.0, -1.0];
        let luma = |rgb: [f32; 3]| -> f64 {
            f64::from(rgb[0]) * f64::from(LUMA[0])
                + f64::from(rgb[1]) * f64::from(LUMA[1])
                + f64::from(rgb[2]) * f64::from(LUMA[2])
        };

        // Full 301-step 0.1 deg sweep from +10.0 deg down to -20.0 deg through `Sky`.
        let mut prev_zen = None::<f64>;
        let mut worst_step_pct = 0.0_f64;
        for k in 0..=300_u32 {
            let elev_deg = 10.0_f32 - 0.1 * k as f32;
            let sun = sun_dir(elev_deg, 220.0);
            let sv = SkyViewLut::build_with_lights(&atm, &trans, &ms, h0, sun, no_moon, [0.0; 3]);
            let e_lux = sv
                .horizontal_illuminance_lux(&trans, &atm, h0, sun, no_moon, [0.0; 3], &night_sky, photometry);
            let pre = PreExposure::from_illuminance_lux(e_lux, photometry);
            let sky = Sky { exposure_scale: pre.scale(), night_sky, ..Sky::default() };
            let zen_y =
                luma(sky.sample_linear_with_luts(&atm, Some(&sv), Some(&trans), h0, [0.0, 0.0, 1.0], sun));
            if let Some(py) = prev_zen {
                let step_pct = 100.0 * (zen_y - py).abs() / zen_y.max(py);
                worst_step_pct = worst_step_pct.max(step_pct);
                assert!(step_pct <= 2.0, "Sky tw1 step at {elev_deg:.1} deg = {step_pct:.3}% > 2%");
            }
            prev_zen = Some(zen_y);
        }

        // Control (`HandoverControl::HardSwitchMinus18`): step across -18.0 deg exceeds 2.0 %.
        let sun_before = sun_dir(-17.9, 220.0);
        let sun_after = sun_dir(-18.1, 220.0);
        let sv_before = SkyViewLut::build(&atm, &trans, &ms, h0, sun_before);
        let sv_after = SkyViewLut::build(&atm, &trans, &ms, h0, sun_after);
        let e_before = sv_before.horizontal_illuminance_lux(
            &trans, &atm, h0, sun_before, no_moon, [0.0; 3], &night_sky, photometry,
        );
        let e_after = sv_after.horizontal_illuminance_lux(
            &trans, &atm, h0, sun_after, no_moon, [0.0; 3], &night_sky, photometry,
        );
        let pre_before = PreExposure::from_illuminance_lux(e_before, photometry);
        let pre_after = PreExposure::from_illuminance_lux(e_after, photometry);
        let ctrl_before = Sky {
            exposure_scale: pre_before.scale(),
            handover_control: HandoverControl::HardSwitchMinus18,
            ..Sky::default()
        };
        let ctrl_after = Sky {
            exposure_scale: pre_after.scale(),
            handover_control: HandoverControl::HardSwitchMinus18,
            ..Sky::default()
        };
        let y_b = luma(ctrl_before.sample_linear_with_luts(
            &atm,
            Some(&sv_before),
            Some(&trans),
            h0,
            [0.0, 0.0, 1.0],
            sun_before,
        ));
        let y_a = luma(ctrl_after.sample_linear_with_luts(
            &atm,
            Some(&sv_after),
            Some(&trans),
            h0,
            [0.0, 0.0, 1.0],
            sun_after,
        ));
        let ctrl_step = 100.0 * (y_a - y_b).abs() / y_a.max(y_b);
        assert!(ctrl_step > 20.0, "HardSwitchMinus18 must step > 20 %, got {ctrl_step:.2}%");
        eprintln!(
            "Sky TW-1 0.1-deg twilight step max={worst_step_pct:.3}%, HardSwitchMinus18={ctrl_step:.2}%"
        );
    }

    #[test]
    fn st_stars_wgsl_validates_with_naga_and_matches_constants() {
        let src = stars_shader_source();
        let module = naga::front::wgsl::parse_str(src).expect("parse sky_stars WGSL");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("validate sky_stars WGSL");

        let stars_only = include_str!("sky_stars.wgsl");
        assert!(
            !stars_only.to_ascii_lowercase().contains("glow"),
            "sky_stars.wgsl must not contain `glow` identifiers"
        );
        assert!(
            !stars_only.contains("textureSample"),
            "sky_stars.wgsl must use textureLoad, never textureSample in compute/vertex"
        );
        let expected_side = format!("const STAR_SPLAT_SIDE_MAX: u32 = {STAR_SPLAT_SIDE_MAX}u;");
        assert!(stars_only.contains(&expected_side), "missing {expected_side}");
        let expected_rad = format!("const STAR_RASTER_RADIUS_PX: f32 = {STAR_RASTER_RADIUS_PX:.2};");
        assert!(stars_only.contains(&expected_rad), "missing {expected_rad}");
    }

    #[test]
    fn st_cpu_twin_star_splat_flux_pan_flicker_extinction_and_controls() {
        use crate::emitter_splat::{detrend_poly5_flicker, peak_to_peak_variation};
        use cav_core::atmosphere::TransmittanceLut;
        use cav_core::photometry::{LUMA, PreExposure};
        use cav_core::sky::star_flux_uw_sr;

        let size = [256_u32, 256];
        let mut view = ViewSpec::framing(
            &SceneSpec::room(),
            cav_sim::NamedView::South,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        view.yaw = 0.0;
        view.pitch = -30.0;
        let cam = Camera::new(&view, 1.0);
        let sky_cam = SkyCamera::of(&cam, size, DEFAULT_OBSERVER_HEIGHT_M);
        let atm = Atmosphere::clear_50km();
        let trans = TransmittanceLut::build(&atm);

        let pixel_subray = |cx: f32, cy: f32| -> [f32; 3] {
            let sx = 2.0 * cx / (size[0] as f32) - 1.0;
            let sy = 1.0 - 2.0 * cy / (size[1] as f32);
            normalise3([
                sky_cam.forward[0] + sx * sky_cam.right_scaled[0] + sy * sky_cam.up_scaled[0],
                sky_cam.forward[1] + sx * sky_cam.right_scaled[1] + sy * sky_cam.up_scaled[1],
                sky_cam.forward[2] + sx * sky_cam.right_scaled[2] + sy * sky_cam.up_scaled[2],
            ])
        };

        let r_len = dot3(sky_cam.right_scaled, sky_cam.right_scaled).sqrt();
        let u_len = dot3(sky_cam.up_scaled, sky_cam.up_scaled).sqrt();
        let d_area_tan = (2.0 * r_len / size[0] as f32) * (2.0 * u_len / size[1] as f32);

        // 1. Flux conservation within <= 2 % at three magnitudes (m = -1.46, 1.5, 4.5).
        let dir_ctr = pixel_subray(128.37, 128.61);
        let omega_px = d_area_tan * dot3(dir_ctr, sky_cam.forward).powi(3);
        let exp_scale = PreExposure::from_illuminance_lux(1.0e-3, Photometry::DEFAULT).scale();
        for mag in [-1.46_f32, 1.5, 4.5] {
            let sky = Sky {
                exposure_scale: exp_scale,
                stars: StarField {
                    enabled: true,
                    single_star: Some(StarSpecimen { dir: dir_ctr, is_local: true, v_mag: mag, b_v: 0.0 }),
                    ..StarField::default_enabled()
                },
                ..Sky::default()
            };
            let mut buf = vec![[0.0_f32; 3]; (size[0] * size[1]) as usize];
            sky.splat_stars_cpu_twin(&atm, Some(&trans), &sky_cam, &mut buf);
            let sum_luma: f64 =
                buf.iter().map(|c| f64::from(c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2])).sum();
            let t_rgb = trans.sample(&atm, DEFAULT_OBSERVER_HEIGHT_M, dir_ctr[2]);
            let t_luma = f64::from(t_rgb[0] * LUMA[0] + t_rgb[1] * LUMA[1] + t_rgb[2] * LUMA[2]);
            let expected =
                star_flux_uw_sr(f64::from(mag), Photometry::DEFAULT) * t_luma * f64::from(exp_scale)
                    / f64::from(omega_px);
            let rel_err = (sum_luma - expected).abs() / expected;
            assert!(rel_err <= 0.02, "mag={mag}: rel_err={rel_err:.4} > 0.02");
        }

        // 2. 128-step diagonal sub-pixel pan: <= 2 % flux variation & <= 12 % probe flicker vs >= 300 % control.
        let mut pan_flux = Vec::with_capacity(128);
        let mut ctrl_flux = Vec::with_capacity(128);
        let mut probes: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(128));
        let probe_r = [3.0_f32, 6.0, 12.0, 24.0];
        let mut buf = vec![[0.0_f32; 3]; (size[0] * size[1]) as usize];
        for step in 0..128_u32 {
            let t = 2.0 * (step as f32) / 128.0;
            let cx = 128.3 + t;
            let cy = 128.423 + 0.6 * t;
            let d = pixel_subray(cx, cy);
            let sky_phys = Sky {
                exposure_scale: 1.0e4,
                stars: StarField {
                    enabled: true,
                    single_star: Some(StarSpecimen { dir: d, is_local: true, v_mag: 0.0, b_v: 0.0 }),
                    ..StarField::default_enabled()
                },
                ..Sky::default()
            };
            buf.fill([0.0; 3]);
            sky_phys.splat_stars_cpu_twin(&atm, Some(&trans), &sky_cam, &mut buf);
            let sum_g: f64 = buf.iter().map(|c| f64::from(c[1])).sum();
            pan_flux.push(sum_g);

            // Convolve with power-law bloom proxy at probes (129 + r, 129).
            for (pi, &rad) in probe_r.iter().enumerate() {
                let px_p = 129.0 + rad;
                let py_p = 129.0;
                let mut val = 0.0_f64;
                for y in 125..134_usize {
                    for x in 125..134_usize {
                        let c = buf[y * 256 + x][1];
                        if c > 0.0 {
                            let dx = (x as f32 + 0.5) - px_p;
                            let dy = (y as f32 + 0.5) - py_p;
                            let dist2 = dx * dx + dy * dy;
                            val += f64::from(c) / f64::from(dist2 + 9.0);
                        }
                    }
                }
                probes[pi].push(val);
            }

            let sky_ctrl = Sky {
                stars: StarField { control: StarControl::RasterisedNoSplat, ..sky_phys.stars },
                ..sky_phys
            };
            buf.fill([0.0; 3]);
            sky_ctrl.splat_stars_cpu_twin(&atm, Some(&trans), &sky_cam, &mut buf);
            ctrl_flux.push(buf.iter().map(|c| f64::from(c[1])).sum());
        }
        let pan_var = peak_to_peak_variation(&pan_flux);
        let ctrl_var = peak_to_peak_variation(&ctrl_flux);
        assert!(pan_var <= 0.02, "pan flux var={pan_var:.4} > 0.02");
        for (pi, p) in probes.iter().enumerate() {
            let fl = detrend_poly5_flicker(p);
            assert!(fl <= 0.12, "probe {pi} flicker={fl:.4} > 0.12");
        }
        assert!(ctrl_var >= 3.00, "RasterisedNoSplat control var={ctrl_var:.2} < 3.00 (300 %)");

        // 3. 5 deg elevation extinction via TransmittanceLut vs StarControl::NoTransmittance.
        let mut view_low = view.clone();
        view_low.pitch = -5.0;
        let cam_low = Camera::new(&view_low, 1.0);
        let sky_cam_low = SkyCamera::of(&cam_low, size, DEFAULT_OBSERVER_HEIGHT_M);
        let d_5 = sky_cam_low.forward;
        assert!((d_5[2] - 5.0_f32.to_radians().sin()).abs() < 1e-4, "d_5={d_5:?}");
        let sky_5 = Sky {
            exposure_scale: 1.0e5,
            stars: StarField {
                enabled: true,
                single_star: Some(StarSpecimen { dir: d_5, is_local: true, v_mag: 0.0, b_v: 0.0 }),
                ..StarField::default_enabled()
            },
            ..Sky::default()
        };
        buf.fill([0.0; 3]);
        sky_5.splat_stars_cpu_twin(&atm, Some(&trans), &sky_cam_low, &mut buf);
        let sum_5: [f64; 3] = buf
            .iter()
            .fold([0.0; 3], |a, c| [a[0] + f64::from(c[0]), a[1] + f64::from(c[1]), a[2] + f64::from(c[2])]);

        let sky_5_no_t =
            Sky { stars: StarField { control: StarControl::NoTransmittance, ..sky_5.stars }, ..sky_5 };
        buf.fill([0.0; 3]);
        sky_5_no_t.splat_stars_cpu_twin(&atm, Some(&trans), &sky_cam_low, &mut buf);
        let sum_5_toa: [f64; 3] = buf
            .iter()
            .fold([0.0; 3], |a, c| [a[0] + f64::from(c[0]), a[1] + f64::from(c[1]), a[2] + f64::from(c[2])]);

        let t_5 = trans.sample(&atm, DEFAULT_OBSERVER_HEIGHT_M, d_5[2]);
        for c in 0..3 {
            let ratio = sum_5[c] / sum_5_toa[c];
            assert!((ratio - f64::from(t_5[c])).abs() / f64::from(t_5[c]) <= 0.02);
        }
        assert!(sum_5[2] / sum_5[0] < 0.25, "5 deg star must redden: {:?}", sum_5);
        assert!(sum_5_toa[1] / sum_5[1] > 3.0, "NoTransmittance control must be >3x brighter in G");
        eprintln!(
            "CPU ST-4/5: pan_var={:.3}%, ctrl_raster_var={:.1}%, 5deg_T_G={:.3}",
            pan_var * 100.0,
            ctrl_var * 100.0,
            sum_5[1] / sum_5_toa[1]
        );
    }

    #[test]
    fn mw_milky_way_wgsl_validates_with_naga_and_cpu_twin_passes() {
        use cav_core::atmosphere::TransmittanceLut;
        use cav_core::photometry::{LUMA, PreExposure};
        use cav_core::sky::{
            JENSEN_MILKY_WAY_W_M2_SR, MILKY_WAY_GC_DEC_DEG, MILKY_WAY_GC_RA_DEG, MilkyWayControl,
            MilkyWayRung, NightSky, galactic_centre_local_position, star_flux_uw_sr,
        };

        // 1. MW-6: WGSL validation (naga + zero `glow` + zero `textureSample`).
        for src in [shader_source(), splat_shader_source(), stars_shader_source()] {
            assert_eq!(validate_wgsl(src), Ok(()));
        }
        let mw_only = include_str!("sky_milky_way.wgsl");
        assert!(
            !mw_only.to_ascii_lowercase().contains("glow"),
            "sky_milky_way.wgsl must not contain `glow` identifiers"
        );
        assert!(
            !mw_only.contains("textureSample"),
            "sky_milky_way.wgsl must use textureLoad, never textureSample"
        );
        assert_eq!(size_of::<MilkyWayUniform>(), 64);

        // 2. MW-4 & MW-5 CPU twin: Galactic Centre orientation, 5 deg transmittance extinction,
        //    no double-counting with NightSky::JENSEN_2001, and -17.9 vs -18.1 deg continuity.
        let atm = Atmosphere::clear_50km();
        let trans = TransmittanceLut::build(&atm);
        let clock = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 7, 15, 23, 0, 0.0));
        let gc_pos = galactic_centre_local_position(clock);
        assert!(gc_pos.altitude_deg > 5.0, "GC must be above Beecroft horizon at July midnight: {gc_pos:?}");

        let sky_mw = Sky {
            mode: SkyMode::Analytic,
            analytic: AnalyticSky {
                zenith: [0.0; 3],
                horizon: [0.0; 3],
                solar_glow: [0.0; 3],
                ground: [0.0; 3],
            },
            sun_disc: false,
            exposure_scale: 1.0e8,
            night_sky: NightSky::OFF,
            stars: StarField { clock, ..StarField::off() },
            milky_way: MilkyWayField {
                enabled: true,
                rung: MilkyWayRung::Web,
                control: MilkyWayControl::None,
            },
            ..Sky::default()
        };

        let mut view = ViewSpec::framing(
            &SceneSpec::room(),
            cav_sim::NamedView::South,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        let gc_d = gc_pos.direction;
        view.yaw = (-gc_d.y).atan2(-gc_d.x).to_degrees();
        view.pitch = (-gc_d.z).clamp(-1.0, 1.0).asin().to_degrees();
        let cam = Camera::new(&view, 1.0);
        let size = [128_u32, 128];
        let sky_cam = SkyCamera::of(&cam, size, DEFAULT_OBSERVER_HEIGHT_M);
        let mut lums = vec![0.0_f32; (size[0] * size[1]) as usize];
        let mut best_lum = -1.0_f32;
        let mut best_px = [0_u32; 2];
        for py in 0..size[1] {
            for px in 0..size[0] {
                let rgb = sky_mw.sample_pixel_linear_with_luts(
                    &atm,
                    None,
                    None,
                    &sky_cam,
                    px,
                    py,
                    [0.0, 0.0, -1.0],
                );
                let lum = rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2];
                lums[(py * size[0] + px) as usize] = lum;
                if lum > best_lum {
                    best_lum = lum;
                    best_px = [px, py];
                }
            }
        }
        // Compute 3x3 excess-luminance centroid around peak pixel for sub-pixel orientation accuracy.
        let x0 = best_px[0].saturating_sub(1);
        let x1 = (best_px[0] + 1).min(size[0] - 1);
        let y0 = best_px[1].saturating_sub(1);
        let y1 = (best_px[1] + 1).min(size[1] - 1);
        let mut floor_3x3 = f32::INFINITY;
        for py in y0..=y1 {
            for px in x0..=x1 {
                floor_3x3 = floor_3x3.min(lums[(py * size[0] + px) as usize]);
            }
        }
        let mut sum_dir = [0.0_f32; 3];
        for py in y0..=y1 {
            for px in x0..=x1 {
                let w = (lums[(py * size[0] + px) as usize] - floor_3x3).max(0.0);
                let r = sky_cam.pixel_ray(px, py);
                for c in 0..3 {
                    sum_dir[c] += r[c] * w;
                }
            }
        }
        let centroid_dir = normalise3(sum_dir);
        let sep_deg = dot3(centroid_dir, gc_pos.direction.to_f32()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(sep_deg <= 0.1, "CPU twin GC peak sep {sep_deg:.4} deg > 0.1 deg");

        // MW-4 control: Unrotated misplaces GC by > 10 deg.
        let sky_unrot = Sky {
            milky_way: MilkyWayField { control: MilkyWayControl::Unrotated, ..sky_mw.milky_way },
            ..sky_mw
        };
        let gc_dir_f32 = gc_pos.direction.to_f32();
        let unrot_gc_lum = {
            let c = sky_unrot.sample_milky_way_uw(gc_dir_f32);
            c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
        };
        let rot_gc_lum = {
            let c = sky_mw.sample_milky_way_uw(gc_dir_f32);
            c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
        };
        assert!(rot_gc_lum > unrot_gc_lum * 2.0, "Unrotated must miss GC peak");

        // MW-3 CPU twin: map + single star at GC matches sum with zero doubling.
        let star_gc = StarSpecimen {
            dir: [
                MILKY_WAY_GC_RA_DEG.to_radians().cos() as f32
                    * MILKY_WAY_GC_DEC_DEG.to_radians().cos() as f32,
                MILKY_WAY_GC_RA_DEG.to_radians().sin() as f32
                    * MILKY_WAY_GC_DEC_DEG.to_radians().cos() as f32,
                MILKY_WAY_GC_DEC_DEG.to_radians().sin() as f32,
            ],
            is_local: false,
            v_mag: 3.0,
            b_v: 0.0,
        };
        let sky_with_star =
            Sky { stars: StarField { enabled: true, single_star: Some(star_gc), ..sky_mw.stars }, ..sky_mw };
        let mut star_buf = vec![[0.0_f32; 3]; (size[0] * size[1]) as usize];
        sky_with_star.splat_stars_cpu_twin(&atm, None, &sky_cam, &mut star_buf);
        let star_sum_luma: f64 =
            star_buf.iter().map(|c| f64::from(c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2])).sum();
        let omega_px = pixel_solid_angle_sr(&sky_cam, size[0] / 2, size[1] / 2);
        let want_star_luma = star_flux_uw_sr(3.0, Photometry::DEFAULT) * f64::from(sky_mw.exposure_scale)
            / f64::from(omega_px);
        assert!((star_sum_luma - want_star_luma).abs() / want_star_luma <= 0.02);

        // MW-5: NightSky + MilkyWay preserves total spherical mean without double counting Jensen sum,
        // and keeps -17.9 vs -18.1 deg handover continuous (<= 2 %).
        let pre = PreExposure::from_illuminance_lux(1.0e-3, Photometry::DEFAULT).scale();
        let ms = cav_core::atmosphere::MultiScatteringLut::build(&atm, &trans);
        let s179 = sun_dir(-17.9, 220.0);
        let s180 = sun_dir(-18.0, 220.0);
        let s181 = sun_dir(-18.1, 220.0);
        let sv179 = SkyViewLut::build(&atm, &trans, &ms, DEFAULT_OBSERVER_HEIGHT_M, s179);
        let sv180 = SkyViewLut::build(&atm, &trans, &ms, DEFAULT_OBSERVER_HEIGHT_M, s180);
        let sv181 = SkyViewLut::build(&atm, &trans, &ms, DEFAULT_OBSERVER_HEIGHT_M, s181);
        let sky_cont = Sky {
            mode: SkyMode::Atmosphere,
            exposure_scale: pre,
            night_sky: NightSky::JENSEN_2001,
            milky_way: MilkyWayField { enabled: true, ..sky_mw.milky_way },
            ..Sky::default()
        };
        let luma_at = |sv: &SkyViewLut, sun: [f32; 3]| -> f32 {
            let rgb = sky_cont.sample_linear_with_luts(
                &atm,
                Some(sv),
                Some(&trans),
                DEFAULT_OBSERVER_HEIGHT_M,
                [0.0, 0.0, 1.0],
                sun,
            );
            rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2]
        };
        let l179 = luma_at(&sv179, s179);
        let l180 = luma_at(&sv180, s180);
        let l181 = luma_at(&sv181, s181);
        let step_a = 100.0 * (l180 - l179).abs() / l179.max(l180);
        let step_b = 100.0 * (l181 - l180).abs() / l180.max(l181);
        let step_pct = step_a.max(step_b);
        assert!(step_pct <= 2.0, "MilkyWay+NightSky 0.1-deg step at -18 deg = {step_pct:.3}% > 2%");

        // Verify full-sphere equal-area quadrature at North/South poles (`lat = +/-90 deg`, `8 x 16`).
        let mut sum_uw = 0.0_f64;
        let mut count = 0_usize;
        for lat in [90.0_f64, -90.0] {
            let clk =
                SkyClock::new(Site { latitude_deg: lat, longitude_deg: 0.0, height_m: 0.0 }, clock.when);
            let s_q = Sky { stars: StarField { clock: clk, ..sky_mw.stars }, ..sky_mw };
            for ie in 0..8_usize {
                let el = ((ie as f64 + 0.5) / 8.0).asin();
                for ia in 0..16_usize {
                    let az = (ia as f64 + 0.5) * (std::f64::consts::TAU / 16.0);
                    let dir = [(el.cos() * az.sin()) as f32, (el.cos() * az.cos()) as f32, el.sin() as f32];
                    let rgb = s_q.sample_milky_way_uw(dir);
                    sum_uw += f64::from(rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2]);
                    count += 1;
                }
            }
        }
        let quad_w_m2_sr = Photometry::DEFAULT.to_cd_m2(sum_uw / count as f64)
            / cav_core::sky::BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W;
        let quad_err = (quad_w_m2_sr - JENSEN_MILKY_WAY_W_M2_SR).abs() / JENSEN_MILKY_WAY_W_M2_SR;
        assert!(quad_err <= 0.03, "8x16 pole quadrature err {:.2}% > 3%", quad_err * 100.0);
        let _ = JENSEN_MILKY_WAY_W_M2_SR;
    }

    #[test]
    fn milky_way_daylight_gate_skips_above_cutoff_and_enables_twilight_night() {
        // Broad daylight above MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG (+2 deg) skips the 64 MiB MW LUT.
        assert!(!MilkyWayField::needed_for_solar_altitude(48.0));
        assert!(!MilkyWayField::needed_for_solar_altitude(7.0));
        assert!(!MilkyWayField::needed_for_solar_altitude(3.5));
        assert!(!MilkyWayField::needed_for_solar_altitude(MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG + 0.01));
        assert!(!MilkyWayField::needed_for_solar_altitude(f32::NAN));

        // At/below cutoff (+2 deg -> twilight -> night) MW is enabled immediately.
        assert!(MilkyWayField::needed_for_solar_altitude(MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG));
        assert!(MilkyWayField::needed_for_solar_altitude(0.0));
        assert!(MilkyWayField::needed_for_solar_altitude(-4.5));
        assert!(MilkyWayField::needed_for_solar_altitude(-24.0));

        // Verify that at the lowest gated daytime elevation (+2.5 deg), Milky Way radiance in
        // pre-exposed HDR unit whites is strictly below f16 subnormal / sRGB8 rounding relative to sky.
        let atm = Atmosphere::clear_50km();
        let trans = TransmittanceLut::build(&atm);
        let ms = cav_core::atmosphere::MultiScatteringLut::build(&atm, &trans);
        let sun = sun_dir(2.5, 180.0);
        let sv = SkyViewLut::build(&atm, &trans, &ms, DEFAULT_OBSERVER_HEIGHT_M, sun);
        let lum_lux = sv.horizontal_illuminance_lux(
            &trans,
            &atm,
            DEFAULT_OBSERVER_HEIGHT_M,
            sun,
            [0.0, 0.0, -1.0],
            [0.0; 3],
            &NightSky::JENSEN_2001,
            Photometry::DEFAULT,
        );
        let pre =
            cav_core::photometry::PreExposure::from_illuminance_lux(lum_lux, Photometry::DEFAULT).scale();
        let mw_uw_mean = Photometry::DEFAULT.from_cd_m2(
            cav_core::sky::JENSEN_MILKY_WAY_W_M2_SR * cav_core::sky::BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W,
        ) as f32;
        assert!(
            mw_uw_mean * pre < cav_core::photometry::F16_SMALLEST_SUBNORMAL,
            "at +2.5 deg, pre-exposed MW mean ({:.3e}) must be below f16 smallest subnormal",
            mw_uw_mean * pre
        );
    }
}
