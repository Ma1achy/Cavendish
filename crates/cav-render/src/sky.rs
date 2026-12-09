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
    AerialCamera, Atmosphere, DEFAULT_AERIAL_MAX_DISTANCE_M, SkyViewLut, horizon_cos_f32,
};
use cav_gpu::{Gpu, wgpu};
use cav_sim::{FOV_Y_DEGREES, FRAMING_ASPECT, SceneSpec};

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

/// WGSL source of the `vs_sky` / `fs_sky` fullscreen background pass.
#[must_use]
pub fn shader_source() -> &'static str {
    include_str!("sky.wgsl")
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
    /// Shader fault control for `SKY-3` (`0` = physical ray reconstruction, `1` = mirror horizontal
    /// ray offset `sx -> -sx`).
    pub fault: u32,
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
            fault: 0,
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
        match (self.mode, sky_view) {
            (SkyMode::Atmosphere, Some(lut)) => {
                let scale = self.lut_radiance_scale();
                let raw = sample_sky_view_lut_twin(lut, &self.atmosphere, observer_height_m, direction);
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

/// 128-byte uniform block uploaded to `@group(0) @binding(0)` of `sky.wgsl`.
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
}

impl SkyUniform {
    /// Lowers `(sky, camera, sun_direction, tone_map)` into the exact `f32` uniform layout read by
    /// `sky.wgsl`.
    #[must_use]
    pub fn of(sky: &Sky, camera: &SkyCamera, sun_direction: [f32; 3], tone_map: bool) -> Self {
        let ground_r = sky.atmosphere.ground_radius_m as f32;
        let h_atm = (sky.atmosphere.top_radius_m - sky.atmosphere.ground_radius_m) as f32;
        let h0 = camera.observer_height_m.clamp(0.5, h_atm - 0.5);
        let lat_horiz = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0).asin();
        let sun = normalise3(sun_direction);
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
                if tone_map { 1.0 } else { 0.0 },
            ],
            analytic_ground: [
                sky.analytic.ground[0],
                sky.analytic.ground[1],
                sky.analytic.ground[2],
                sky.fault as f32,
            ],
        }
    }
}

/// Compiled render pipeline and bind-group layout for the fullscreen sky background pass.
#[derive(Debug)]
pub struct SkyPipelines {
    layout: wgpu::BindGroupLayout,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[Some(&layout)],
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
        Self { layout, pipeline }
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

struct SkyUniformState {
    uniform: TrackedBuffer,
    _placeholder_lut: TrackedTexture,
    analytic_group: wgpu::BindGroup,
}

struct SkyAtmosphereState {
    gpu: AtmosphereGpu,
    bind_group: wgpu::BindGroup,
    last_key: Option<LutCacheKey>,
    atmo_fault: u32,
}

/// Persistent GPU resources for the beauty look's sky dome, lazily allocated on the first pane
/// whose [`crate::look::ResolvedLook::sky`] is `true` so data-only renderers allocate `0` bytes of
/// atmosphere lookup tables.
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

/// Per-pane camera, solar and tone-mapping inputs to [`SkyGpu::prepare`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SkyFrame {
    pub(crate) camera: SkyCamera,
    pub(crate) sun_direction: [f32; 3],
    pub(crate) tone_map: bool,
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
        }
    }

    /// Plants a compute-shader fault on [`AtmosphereGpu`] (`1` omits `Ψ_ms` in sky-view & aerial,
    /// `0` restores physical multiple scattering) and invalidates the LUT cache.
    pub fn set_atmosphere_fault(&mut self, fault: u32) {
        if let Some(atmo) = &mut self.atmosphere_state {
            atmo.atmo_fault = fault;
            atmo.gpu.set_fault(fault);
            atmo.last_key = None;
        }
    }

    /// Uploads [`SkyUniform`] and, in [`SkyMode::Atmosphere`], encodes the four LUT compute passes
    /// into `encoder` whenever `(atmosphere, observer_height_m, sun_direction)` changed.
    ///
    /// Returns `(compute_passes_encoded, uniform_bytes_uploaded)`.
    pub(crate) fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &SkyPipelines,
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

        let u_state = self.uniform_state.as_ref().expect("allocated above");
        let u = SkyUniform::of(&self.sky, &frame.camera, frame.sun_direction, frame.tone_map);
        tracked::write_buffer(gpu, &u_state.uniform, 0, bytemuck::bytes_of(&u));
        let mut bytes_uploaded = size_of::<SkyUniform>() as u64;
        let mut compute_passes = 0u64;

        if self.sky.mode == SkyMode::Atmosphere {
            if self.atmosphere_state.is_none() {
                cav_prof::count!(work, "gpu.buffers_created", 1);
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
                self.atmosphere_state =
                    Some(SkyAtmosphereState { gpu: atmo_gpu, bind_group, last_key: None, atmo_fault: 0 });
            }
            let atmo = self.atmosphere_state.as_mut().expect("allocated above");
            let key = LutCacheKey::of(
                &self.sky.atmosphere,
                frame.camera.observer_height_m,
                frame.sun_direction,
                atmo.atmo_fault,
            );
            if atmo.last_key != Some(key) {
                let aerial_cam = frame.camera.to_aerial_camera();
                atmo.gpu.rebuild_timed(
                    gpu,
                    encoder,
                    &self.sky.atmosphere,
                    &aerial_cam,
                    frame.sun_direction,
                    Some(timing),
                );
                atmo.last_key = Some(key);
                compute_passes = 4;
                bytes_uploaded += size_of::<crate::atmosphere::AtmosphereUniform>() as u64;
            }
        }

        (compute_passes, bytes_uploaded)
    }

    /// Draws the fullscreen sky triangle at Reversed-Z `depth == 0.0` (`CompareFunction::Equal`)
    /// into `pass`. Must be called after [`Self::prepare`].
    pub(crate) fn draw<'a>(&'a self, pipelines: &'a SkyPipelines, pass: &mut wgpu::RenderPass<'a>) {
        let Some(u_state) = &self.uniform_state else { return };
        let bind_group = match (self.sky.mode, &self.atmosphere_state) {
            (SkyMode::Atmosphere, Some(atmo)) => &atmo.bind_group,
            _ => &u_state.analytic_group,
        };
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Exact `f32` CPU twin of `sample_sky_view_lut` in `sky.wgsl` (with the `dir.xy == 0` pole guard
/// matching `cav_core::atmosphere::SkyViewLut::sample`).
fn sample_sky_view_lut_twin(
    lut: &SkyViewLut,
    atm: &Atmosphere,
    observer_height_m: f32,
    direction: [f32; 3],
) -> [f32; 3] {
    let d = normalise3(direction);
    if d[0] * d[0] + d[1] * d[1] <= 1.0e-20 {
        let pole = [0.0, 0.0, if d[2] >= 0.0 { 1.0 } else { -1.0 }];
        return lut.sample(atm, observer_height_m, pole);
    }
    lut.sample(atm, observer_height_m, d)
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
        let uint_ok = [("SKY_W", SKY_VIEW_WIDTH), ("SKY_H", SKY_VIEW_HEIGHT)].iter().all(|(name, want)| {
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
        assert_eq!(size_of::<SkyUniform>(), 8 * 16);
        let wgsl = shader_source();
        assert_eq!(validate_wgsl(wgsl), Ok(()));
        assert!(wgsl_constants_agree(wgsl));

        // Controls: an undeclared helper fails naga, and an edited constant fails the constant check.
        let broken = wgsl.replace("fn sky_tone", "fn sky_tone_broken");
        assert!(validate_wgsl(&broken).is_err());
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
}
