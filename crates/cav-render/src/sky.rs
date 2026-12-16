//! The beauty look's sky dome on uncovered background pixels (`TASK-S21-04`,
//! `docs/research/voxel-lighting.md` §6, `docs/research/atmosphere.md` §2.1, §4, §8.5, §10):
//!
//! 1. **[`SkyMode::Atmosphere`] (default):** evaluates Hillaire (2020)'s spherical participating
//!    atmosphere via [`crate::atmosphere::AtmosphereGpu`]'s `200 × 100` `rgba32float`
//!    [`cav_core::atmosphere::SkyViewLut`], fetched in `sky.wgsl` with explicit `textureLoad`
//!    `f32` bilinear interpolation (core WebGPU without `float32-filterable`) and multiplied by
//!    `π` ([`UNIT_WHITE_PER_SR`]) to convert `L / E_sun` (`sr⁻¹`) into the beauty look's
//!    photometric unit whites (`1.0 = E_sun / π`, `docs/research/atmosphere.md` §2.1).
//! 2. **[`SkyMode::Analytic`]:** cheap analytic Rayleigh zenith-to-horizon gradient plus warm
//!    azimuthal and circumsolar solar glow in linear unit whites ([`AnalyticSky`]), evaluated with
//!    elementary arithmetic only (`+`, `−`, `×`, `÷`, `sqrt`, `clamp`) so CPU and GPU agree across
//!    drivers without `pow` drift.
//!
//! **MSAA and depth integration.** Drawn at the end of [`crate::renderer::Renderer`]'s
//! multisampled `"scene"` render pass as a fullscreen triangle at Reversed-Z `ndc_z = 0.0` with
//! `CompareFunction::Equal` and `depth_write_enabled = false`. Hardware Early-Z shades only the
//! uncovered MSAA background samples (`depth == 0.0`), keeping 4x-MSAA foreground silhouettes
//! smooth and leaving `resolved_depth` (`0.0` = sky) untouched.
//!
//! **Data-look invariance.** When [`crate::look::ResolvedLook::sky`] is `false` (every data-look
//! pane, every non-`Shaded` draw style, and any custom shaded look with `sky: false`), neither the
//! LUT compute passes nor the sky draw runs, zero `AtmosphereGpu` textures are allocated on
//! data-only renderers, and rendered bytes remain byte-for-byte identical to pre-`TASK-S21-04`.

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::{
    AerialCamera, Atmosphere, DEFAULT_AERIAL_MAX_DISTANCE_M, SKY_VIEW_HEIGHT, SKY_VIEW_WIDTH, SkyViewLut,
    altitude_along_ray_f32, horizon_cos_f32, ray_top_distance_f32,
};
use cav_gpu::{Gpu, wgpu};
use cav_sim::{FOV_Y_DEGREES, FRAMING_ASPECT, SceneSpec};

use crate::aerial::{self, AerialUniform};
use crate::atmosphere::AtmosphereGpu;
use crate::camera::{Camera, scene_camera_altitude};
use crate::daylight;
use crate::gpu_time::FrameTiming;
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
/// `clouds_c1.wgsl` + `sky.wgsl`).
#[must_use]
pub fn shader_source() -> &'static str {
    concat!(include_str!("tone.wgsl"), "\n", include_str!("clouds_c1.wgsl"), "\n", include_str!("sky.wgsl"))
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

/// Configuration of the beauty look's sky dome (`Atmosphere` or `Analytic`), shared between the
/// GPU sky pass and its CPU `f32` twin.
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
        match (self.mode, sky_view) {
            (SkyMode::Atmosphere, Some(lut)) => {
                let scale = self.lut_radiance_scale();
                let raw = sample_sky_view_lut_twin(
                    lut,
                    atm,
                    observer_height_m,
                    direction,
                    sun_direction,
                    self.ground_bounce,
                );
                raw.map(|v| v.max(0.0) * scale)
            }
            _ => self.analytic.sample(direction, sun_direction, self.exposure_scale),
        }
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

/// 192-byte uniform block uploaded to `@group(0) @binding(0)` of `sky.wgsl`.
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
}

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
        let ground_r = atm.ground_radius_m as f32;
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = camera.observer_height_m.clamp(0.5, h_atm - 0.5);
        let r0 = ground_r + h0;
        let dg0 = h0 * (2.0 * ground_r + h0);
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
        }
    }
}

/// Compiled render pipeline and bind-group layout for the fullscreen sky background pass.
#[derive(Debug)]
pub struct SkyPipelines {
    layout: wgpu::BindGroupLayout,
    clouds_layout: wgpu::BindGroupLayout,
    clouds_dummy: crate::clouds::CloudsSkyDummy,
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
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<SkyUniform>() as u64),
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
        let clouds_layout = crate::clouds::sky_layout(device);
        let clouds_dummy = crate::clouds::CloudsSkyDummy::new(gpu, &clouds_layout);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[Some(&layout), Some(&clouds_layout)],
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
        Self { layout, clouds_layout, clouds_dummy, pipeline }
    }

    /// `@group(1)` bind-group layout for C1 clouds (`clouds_c1.wgsl`).
    #[must_use]
    pub fn clouds_layout(&self) -> &wgpu::BindGroupLayout {
        &self.clouds_layout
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
    atmo_fault: u32,
}

impl LutCacheKey {
    fn of(atm: &Atmosphere, observer_height_m: f32, sun_direction: [f32; 3], atmo_fault: u32) -> Self {
        let sun = normalise3(sun_direction);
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
            atmo_fault,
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

/// Persistent GPU resources for the beauty look's sky dome and surface aerial perspective, lazily
/// allocated on the first pane whose [`crate::look::ResolvedLook::sky`] or
/// [`crate::look::ResolvedLook::aerial_perspective`] is `true` so data-only renderers allocate `0`
/// bytes of atmosphere lookup tables.
#[derive(Default)]
pub struct SkyGpu {
    /// Sky configuration (`Atmosphere` / `Analytic`, medium, exposure scale and test controls).
    pub sky: Sky,
    uniform_state: Option<SkyUniformState>,
    atmosphere_state: Option<SkyAtmosphereState>,
}

impl std::fmt::Debug for SkyGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkyGpu")
            .field("sky", &self.sky)
            .field("has_uniform", &self.uniform_state.is_some())
            .field("has_atmosphere", &self.atmosphere_state.is_some())
            .finish()
    }
}

/// Per-pane camera, solar, fog-density, atmosphere-override, and layer inputs to [`SkyGpu::prepare`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SkyFrame {
    pub(crate) camera: SkyCamera,
    pub(crate) sun_direction: [f32; 3],
    pub(crate) tone_map: bool,
    pub(crate) hdr_linear: bool,
    pub(crate) extra_fog_density: f32,
    pub(crate) draw_sky: bool,
    pub(crate) want_aerial: bool,
    pub(crate) atmosphere_override: Option<Atmosphere>,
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

    /// Uploads [`SkyUniform`] / [`AerialUniform`] and, in [`SkyMode::Atmosphere`], encodes the LUT
    /// compute passes into `encoder` (`4` passes when medium/observer/sun changed, `1` `cs_aerial`
    /// pass when only the camera frustum rotated and `want_aerial` is on, `0` when cached).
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
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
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
                ],
            });
            self.uniform_state =
                Some(SkyUniformState { uniform, _placeholder_lut: placeholder_lut, analytic_group });
        }

        let base_atm = frame.atmosphere_override.as_ref().unwrap_or(&self.sky.atmosphere);
        let effective_atm = base_atm.with_fog_density(f64::from(frame.extra_fog_density));
        let u_state = self.uniform_state.as_ref().expect("allocated above");
        let mut bytes_uploaded = 0u64;
        if frame.draw_sky {
            let u = SkyUniform::of_with_atmosphere_and_route(
                &self.sky,
                &effective_atm,
                &frame.camera,
                frame.sun_direction,
                frame.tone_map,
                frame.hdr_linear,
            );
            tracked::write_buffer(gpu, &u_state.uniform, 0, bytemuck::bytes_of(&u));
            bytes_uploaded += size_of::<SkyUniform>() as u64;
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
            let key = LutCacheKey::of(
                &effective_atm,
                frame.camera.observer_height_m,
                frame.sun_direction,
                atmo.atmo_fault,
            );
            let cam_key = AerialCamKey::of(&aerial_cam);
            if atmo.last_key != Some(key) {
                atmo.gpu.rebuild_timed(
                    gpu,
                    encoder,
                    &effective_atm,
                    &aerial_cam,
                    frame.sun_direction,
                    Some(timing),
                );
                atmo.last_key = Some(key);
                atmo.last_aerial_cam = Some(cam_key);
                compute_passes = 4;
                bytes_uploaded += size_of::<crate::atmosphere::AtmosphereUniform>() as u64;
            } else if frame.want_aerial && atmo.last_aerial_cam != Some(cam_key) {
                atmo.gpu.rebuild_aerial_only_timed(
                    gpu,
                    encoder,
                    &effective_atm,
                    &aerial_cam,
                    frame.sun_direction,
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
                );
                tracked::write_buffer(gpu, &atmo.aerial_uniform, 0, bytemuck::bytes_of(&au));
                atmo.last_aerial_uniform = Some(au);
                bytes_uploaded += size_of::<AerialUniform>() as u64;
            } else {
                atmo.last_aerial_uniform = None;
            }
        }

        (compute_passes, bytes_uploaded)
    }

    /// Draws the fullscreen sky triangle at Reversed-Z `depth == 0.0` (`CompareFunction::Equal`)
    /// into `pass` with an optional C1 clouds `@group(1)` bind group (`pipelines.clouds_dummy`
    /// when `None`). Must be called after [`Self::prepare`].
    pub(crate) fn draw_with_clouds<'a>(
        &'a self,
        pipelines: &'a SkyPipelines,
        pass: &mut wgpu::RenderPass<'a>,
        clouds_sky: Option<&'a wgpu::BindGroup>,
    ) {
        let Some(u_state) = &self.uniform_state else { return };
        let bind_group = match (self.sky.mode, &self.atmosphere_state) {
            (SkyMode::Atmosphere, Some(atmo)) => &atmo.bind_group,
            _ => &u_state.analytic_group,
        };
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_bind_group(1, clouds_sky.unwrap_or(&pipelines.clouds_dummy.bind_group), &[]);
        pass.draw(0..3, 0..1);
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
/// guard and the below-horizon sunlit/skylit ground bounce + horizon haze blend).
fn sample_sky_view_lut_twin(
    lut: &SkyViewLut,
    atm: &Atmosphere,
    observer_height_m: f32,
    direction: [f32; 3],
    sun_direction: [f32; 3],
    ground_bounce: bool,
) -> [f32; 3] {
    let d_raw = normalise3(direction);
    let d = if d_raw[0] * d_raw[0] + d_raw[1] * d_raw[1] <= 1.0e-20 {
        [0.0, 0.0, if d_raw[2] >= 0.0 { 1.0 } else { -1.0 }]
    } else {
        d_raw
    };
    let mut raw_sr = lut.sample(atm, observer_height_m, d);

    let ground_r = atm.ground_radius_m as f32;
    let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
    let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
    let sin_horiz = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0);
    let lat_horiz = sin_horiz.asin();
    let lat = d[2].clamp(-1.0, 1.0).asin();

    if lat < lat_horiz && ground_bounce {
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
        let horiz_sr: [f32; 3] = std::array::from_fn(|c| h0_tex[c] * (1.0 - fx) + h1_tex[c] * fx);

        let d0 = at(0, SKY_DOME_ROW_45);
        let d1 = at(50, SKY_DOME_ROW_45);
        let d2 = at(100, SKY_DOME_ROW_45);
        let d3 = at(150, SKY_DOME_ROW_45);
        let mean_sky_sr: [f32; 3] = std::array::from_fn(|c| (d0[c] + d1[c] + d2[c] + d3[c]) * 0.25);

        let direct_over_pi = direct_sun_ground_over_pi(atm, sun_direction);
        let albedo = atm.ground_albedo.map(|v| v as f32);
        let ground_lit_sr: [f32; 3] =
            std::array::from_fn(|c| albedo[c] * (direct_over_pi[c] + mean_sky_sr[c]));

        let r0 = ground_r + h0;
        let dg0 = h0 * (2.0 * ground_r + h0);
        let rmu = r0 * d[2];
        let disc = (rmu * rmu - dg0).max(0.0);
        let d_chord = dg0 / (-rmu + disc.sqrt()).max(1.0e-6);
        let ext0 = atm.extinction_at_m(0.0).map(|v| v as f32);
        let t_chord = ext0.map(|e| (-e * d_chord).exp());
        let chord_sr: [f32; 3] = std::array::from_fn(|c| raw_sr[c] + t_chord[c] * ground_lit_sr[c]);

        let down = (sin_horiz - d[2]).max(0.0);
        let d2_down = down * down;
        let w_ground = d2_down / (d2_down + SKY_HORIZ_BLEND * SKY_HORIZ_BLEND);
        raw_sr = std::array::from_fn(|c| horiz_sr[c] * (1.0 - w_ground) + chord_sr[c] * w_ground);
    }

    raw_sr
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
    use cav_core::atmosphere::{AtmosphereLuts, SKY_VIEW_HEIGHT, SKY_VIEW_WIDTH};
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
        let uint_ok =
            [("SKY_W", SKY_VIEW_WIDTH), ("SKY_H", SKY_VIEW_HEIGHT), ("SKY_DOME_ROW_45", SKY_DOME_ROW_45)]
                .iter()
                .all(|(name, want)| {
                    wgsl.lines()
                        .find(|l| l.starts_with(&format!("const {name}:")))
                        .and_then(|l| l.split('=').nth(1))
                        .and_then(|v| {
                            v.trim().trim_end_matches(';').trim_end_matches('u').parse::<u32>().ok()
                        })
                        .is_some_and(|got| got == *want)
                });
        float_ok && uint_ok && wgsl.contains("6.25 * darkest * darkest")
    }

    #[test]
    fn the_sky_shader_validates_and_holds_the_tone_and_lut_constants() {
        assert_eq!(size_of::<SkyUniform>(), 12 * 16);
        let wgsl = shader_source();
        assert_eq!(validate_wgsl(wgsl), Ok(()));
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
        // failing `[0.02, 0.60]`.
        let mut vacuum = sky_atmo.atmosphere;
        vacuum.rayleigh_scattering_per_m = [0.0; 3];
        vacuum.mie_scattering_per_m = [0.0; 3];
        let vacuum_luts = AtmosphereLuts::build(&vacuum, &cam, sun);
        let vacuum_sky = Sky { atmosphere: vacuum, ..sky_atmo };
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
}
