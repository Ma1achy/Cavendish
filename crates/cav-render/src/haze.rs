//! Volumetric haze around glowing emitters from the S21-10 light volume (`TASK-S21-23`,
//! `docs/research/bloom-and-post.md` §5, `docs/research/bloom-and-post/glow_volume.py`).
//!
//! ## Model and units
//! - **Single scattering through the clipmap:** integrates `\int_0^{t_{\max}} \sigma_s E(x(t)) / (4\pi)\,dt`
//!   in linear unit-white radiance (`1.0 = E_{\text{sun}} / \pi`), where `E(x)` is the trilinear,
//!   solid-cell-masked scalar irradiance `sqrt((E_{+x}+E_{-x})^2 + (E_{+y}+E_{-y})^2 + (E_{+z}+E_{-z})^2)`
//!   read from the S21-10 clipmap (`light_fetch.wgsl`), and `\sigma_s` is the scattering coefficient
//!   in `\text{m}^{-1}` (`DEFAULT_HAZE_SIGMA_S = 0.005`).
//! - **Analytic near-field cores (`atan`):** for rays passing within `core_radius_cells` (`1.75 c`)
//!   of the nearest emitters, the volume's cell-averaged sample is suppressed by step-overlap
//!   fraction and replaced by the closed-form segment integral
//!   `(\sigma_s P / (4\pi)^2) (\operatorname{atan}((t_b - t_c)/s) - \operatorname{atan}((t_a - t_c)/s)) / s`
//!   with `s = \sqrt{h^2 + \varepsilon^2}`, fixing the 23–81 % sub-cell error while leaving rays
//!   with closest approach `h >= 2 c` purely on the marched volume (`<= 4.5 %`).
//! - **Shadows and determinism:** because the S21-11 light volume already encodes shadows per cell,
//!   solid pillars and walls cast volumetric shafts automatically. Sampling uses deterministic
//!   quadratic-warped midpoints with zero per-frame dither (`60` fixed-camera frames identical).
//! - **Data look and lazy GPU allocation:** when `ResolvedLook::haze` is `false` (every data-look
//!   pane, every non-`Shaded` draw style, or `haze: false`), or when no light volume / emitter
//!   cores are attached, [`HazeGpu`] is never allocated (`0` bytes in `GpuMemoryLedger`).

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_gpu::{Gpu, wgpu};
use cav_sim::world::light::flat::{FACE_VECS, FlatLight, NODE_VECS};

use crate::camera::Camera;
use crate::hdr::HDR_FORMAT;
use crate::light_volume::{Fetch, LEVELS, RAMP_END, RAMP_START};
use crate::renderer::COLOUR_FORMAT;
use crate::sky::SkyCamera;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Default scattering coefficient `\sigma_s` in `\text{m}^{-1}`.
pub const DEFAULT_HAZE_SIGMA_S: f32 = 0.005;
/// Default maximum march distance in metres (matching level-2 clipmap radius at `pitch = 0.25 m`).
pub const DEFAULT_HAZE_MAX_DISTANCE_M: f32 = 60.0;
/// Default ray-march step count per half-resolution pixel.
pub const DEFAULT_HAZE_STEPS: u32 = 32;
/// Hard shader ceiling on ray-march steps (`MAX_HAZE_STEPS` in `haze.wgsl`).
pub const MAX_HAZE_STEPS: u32 = 64;
/// Default half-resolution pixel budget (`960 × 540`, half resolution of `1920 × 1080`).
pub const DEFAULT_MAX_HAZE_HALF_PIXELS: u64 = 960 * 540;
/// Default per-frame step budget (`960 × 540 × 32`).
pub const DEFAULT_MAX_HAZE_FRAME_STEPS: u64 = DEFAULT_MAX_HAZE_HALF_PIXELS * (DEFAULT_HAZE_STEPS as u64);
/// Maximum analytic emitter cores passed to `haze.wgsl` (`MAX_HAZE_CORES` in `haze.wgsl`).
pub const MAX_HAZE_CORES: usize = 64;
/// Default analytic core handoff radius in finest clipmap cells (`1.75 c`, leaving `h >= 2 c` pure volume).
pub const DEFAULT_CORE_RADIUS_CELLS: f32 = 1.75;
/// Default core softening radius `\varepsilon` in metres.
pub const DEFAULT_CORE_EPS_M: f32 = 0.5;
/// Default quadratic ray-parameter warp factor `\alpha \in (0, 1]` (`0.3` refines near-camera steps).
pub const DEFAULT_WARP_ALPHA: f32 = 0.3;
/// Default per-frame GPU time ceiling in milliseconds when `frame_time_cap_ms` is enabled.
pub const DEFAULT_HAZE_FRAME_TIME_CAP_MS: f64 = 16.0;

const FOUR_PI: f32 = 4.0 * std::f32::consts::PI;
const INV_4PI: f32 = 1.0 / FOUR_PI;

/// Standalone WGSL source for the half-resolution haze ray march (`tone.wgsl` + `light_fetch.wgsl`
/// + `haze.wgsl`).
#[must_use]
pub const fn march_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("light_fetch.wgsl"),
        "\n",
        include_str!("haze.wgsl")
    )
}

/// Standalone WGSL source for the half-resolution bilinear additive composite pass (`haze_composite.wgsl`).
#[must_use]
pub const fn composite_shader_source() -> &'static str {
    include_str!("haze_composite.wgsl")
}

/// Test-only planted fault controls for `T-HAZE1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HazeControl {
    /// Production behaviour: marched clipmap + analytic `atan` cores, deterministic, data look off.
    #[default]
    None,
    /// `T-HAZE1` failing control: disables the analytic `atan` core so sub-cell closest approaches
    /// (`h < 1 c`) err by `23..81 %`.
    VolumeOnly,
    /// `T-HAZE1` failing control: adds per-frame hash jitter along each march ray so 60 fixed-camera
    /// frames fail bit-identity.
    PerFrameDither,
    /// `T-HAZE1` failing control: forces haze active even on `LookSpec::data()`, violating data-look
    /// byte identity.
    ForceOnDataLook,
}

impl HazeControl {
    const fn shader_code(self) -> u32 {
        match self {
            Self::None | Self::ForceOnDataLook => 0,
            Self::VolumeOnly => 1,
            Self::PerFrameDither => 2,
        }
    }
}

/// Physical parameters of the volumetric haze medium (`TASK-S21-23`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HazeParams {
    /// Scattering coefficient `\sigma_s` in `\text{m}^{-1}` (`0.005` default).
    pub sigma_s: f32,
    /// Maximum ray-march distance from the camera in metres (`60.0` default).
    pub max_distance_m: f32,
    /// Requested ray-march steps per half-resolution ray (`32` default, clamped to `1..=64`).
    pub steps: u32,
    /// Analytic core handoff radius in finest clipmap cells (`1.75` default).
    pub core_radius_cells: f32,
    /// Default softening radius `\varepsilon` in metres when a core does not specify its own.
    pub core_eps_m: f32,
    /// Quadratic ray-parameter warp `\alpha \in (0.05, 1.0]` (`0.3` default; `1.0` = uniform steps).
    pub warp_alpha: f32,
    /// Test-only planted fault control ([`HazeControl::None`] in production).
    pub control: HazeControl,
}

impl Default for HazeParams {
    fn default() -> Self {
        Self {
            sigma_s: DEFAULT_HAZE_SIGMA_S,
            max_distance_m: DEFAULT_HAZE_MAX_DISTANCE_M,
            steps: DEFAULT_HAZE_STEPS,
            core_radius_cells: DEFAULT_CORE_RADIUS_CELLS,
            core_eps_m: DEFAULT_CORE_EPS_M,
            warp_alpha: DEFAULT_WARP_ALPHA,
            control: HazeControl::None,
        }
    }
}

/// Derives the physical single-scattering volumetric haze coefficient `\sigma_s` (`m⁻¹`) from a
/// scene's [`WeatherSpec`](cav_sim::weather::WeatherSpec): Koschmieder meteorological extinction
/// `\ln(50) / V_{\text{eff}}` (where `V_{\text{eff}} = \min(V, V_{\text{ground\_fog}}).max(100.0)`),
/// plus Marshall–Palmer raindrop scattering `\sigma_{\text{ext,rain}}(R) \cdot \omega_{0,\text{rain}}`
/// when `precipitation_mm_h > 0.0`.
#[must_use]
pub fn weather_haze_sigma_s(weather: &cav_sim::weather::WeatherSpec) -> f32 {
    let v_eff = weather.effective_visibility_m();
    let koschmieder = if v_eff.is_finite() { 50.0_f64.ln() / v_eff.max(100.0) } else { 0.0 };
    let rain_s = cav_core::rain::marshall_palmer_extinction_per_m(weather.precipitation_mm_h)
        * cav_core::rain::RAIN_SINGLE_SCATTER_ALBEDO;
    ((koschmieder + rain_s) as f32).max(0.0)
}

impl HazeParams {
    /// Resolves the effective [`HazeParams`] for a frame, coupling `sigma_s` to `weather` via
    /// [`weather_haze_sigma_s`] unless `overridden` is `true` (explicit `set_haze_params` call) or
    /// `weather` is `None`.
    #[must_use]
    pub fn resolve_with_weather(
        mut self,
        weather: Option<&cav_sim::weather::WeatherSpec>,
        overridden: bool,
    ) -> Self {
        if !overridden && let Some(w) = weather {
            self.sigma_s = weather_haze_sigma_s(w);
        }
        self
    }
}

/// Tracks caller [`HazeParams`] and whether an explicit override was set via `set_haze_params`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HazeParamsState {
    params: HazeParams,
    overridden: bool,
}

impl HazeParamsState {
    pub(crate) fn set(&mut self, params: HazeParams) {
        self.params = params;
        self.overridden = true;
    }

    pub(crate) const fn params(&self) -> HazeParams {
        self.params
    }

    pub(crate) fn resolve(&self, weather: Option<&cav_sim::weather::WeatherSpec>) -> HazeParams {
        self.params.resolve_with_weather(weather, self.overridden)
    }
}

/// One emitter core in world metres (grid-origin-relative or target-relative) for analytic `atan`
/// near-field evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HazeCore {
    /// Emitter position in metres relative to the world grid origin (or local test frame).
    pub pos_m: [f32; 3],
    /// Softening core radius `\varepsilon` in metres (`0.5` for a 1 m emitter, `0.5 * pitch` in general).
    pub eps_m: f32,
    /// Isotropic power divided by `4\pi` (`P / (4\pi)`, so `E(d) = power_over_4pi / (d^2 + \varepsilon^2)`),
    /// or `L \cdot a^2` for a single Lambertian face lobe.
    pub power_over_4pi: [f32; 3],
    /// Lobe index (`6` = isotropic `Volume` emitter, `0..=5` = Lambertian face lobe in `Lobe::FACES` order).
    pub lobe: u32,
}

impl HazeCore {
    /// Converts a world-space [`HazeCore`] (relative to `grid_origin`) into a target-relative GPU record.
    #[must_use]
    pub fn to_gpu(&self, grid_origin: Vec3, target: Vec3) -> HazeCoreGpu {
        let rel = [
            (grid_origin.x + f64::from(self.pos_m[0]) - target.x) as f32,
            (grid_origin.y + f64::from(self.pos_m[1]) - target.y) as f32,
            (grid_origin.z + f64::from(self.pos_m[2]) - target.z) as f32,
        ];
        HazeCoreGpu {
            pos_eps: [rel[0], rel[1], rel[2], self.eps_m.max(1.0e-3)],
            power_lobe: [
                self.power_over_4pi[0].max(0.0),
                self.power_over_4pi[1].max(0.0),
                self.power_over_4pi[2].max(0.0),
                self.lobe.min(6) as f32,
            ],
        }
    }
}

/// Extracts unique emitter cores (`lobe == 6` isotropic volume cells and `0..=5` exposed faces) from
/// a flattened S21-10 [`FlatLight`] scene.
#[must_use]
pub fn extract_cores_from_flat(flat: &FlatLight) -> Vec<HazeCore> {
    let mut map: BTreeMap<([i32; 3], u32), [f32; 3]> = BTreeMap::new();
    let total_nodes = flat.nodes.len() / NODE_VECS;
    let total_faces = flat.faces.len() / FACE_VECS;
    let mut stack = Vec::new();
    for (colour, &[first, count]) in flat.roots.iter().enumerate() {
        stack.clear();
        for i in 0..count {
            stack.push(first + i);
        }
        while let Some(g) = stack.pop() {
            let gi = g as usize;
            if gi >= total_nodes {
                continue;
            }
            let word = |w: usize| flat.nodes[gi * NODE_VECS + w / 4][w % 4];
            let total = word(33);
            if total == 0 {
                continue;
            }
            if total <= 4 {
                let f0 = word(34) as usize;
                for f in f0..f0.saturating_add(total as usize).min(total_faces) {
                    let head = flat.faces[f * FACE_VECS];
                    let cell = [head[0] as i32, head[1] as i32, head[2] as i32];
                    let lobe = head[3].min(6);
                    let rad = f32::from_bits(flat.faces[f * FACE_VECS + 1][0]);
                    if rad > 0.0 && rad.is_finite() {
                        let entry = map.entry((cell, lobe)).or_insert([0.0; 3]);
                        entry[colour] += rad;
                    }
                }
            } else {
                let first_child = word(39);
                let child_count = word(43);
                for k in 0..child_count {
                    stack.push(first_child + k);
                }
            }
        }
    }

    let pitch = flat.pitch as f32;
    let area = pitch * pitch;
    let eps_m = (0.5 * pitch).max(0.125);
    map.into_iter()
        .map(|((cell, lobe), rgb)| {
            let mut pos_m = [
                (cell[0] as f32 + 0.5) * pitch,
                (cell[1] as f32 + 0.5) * pitch,
                (cell[2] as f32 + 0.5) * pitch,
            ];
            if lobe < 6 {
                let axis = (lobe / 2) as usize;
                let sign = if lobe.is_multiple_of(2) { 1.0 } else { -1.0 };
                pos_m[axis] += sign * 0.5 * pitch;
            }
            let factor = if lobe >= 6 { 0.25 * area } else { area };
            HazeCore { pos_m, eps_m, power_over_4pi: rgb.map(|v| v * factor), lobe }
        })
        .collect()
}

/// Selects the nearest `max_cores` emitter cores relative to `camera_world` (`origin + eye`), sorted
/// by squared distance so the GPU buffer holds the closest cores deterministically.
#[must_use]
pub fn select_nearest_cores(
    cores: &[HazeCore],
    grid_origin: Vec3,
    camera: &Camera,
    max_cores: usize,
) -> Vec<HazeCoreGpu> {
    if cores.is_empty() || max_cores == 0 {
        return Vec::new();
    }
    let eye_world = camera.origin + camera.eye;
    let mut ranked: Vec<(f64, usize)> = cores
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let dx = grid_origin.x + f64::from(c.pos_m[0]) - eye_world.x;
            let dy = grid_origin.y + f64::from(c.pos_m[1]) - eye_world.y;
            let dz = grid_origin.z + f64::from(c.pos_m[2]) - eye_world.z;
            (dx * dx + dy * dy + dz * dz, i)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(max_cores.min(MAX_HAZE_CORES))
        .map(|(_, i)| cores[i].to_gpu(grid_origin, camera.origin))
        .collect()
}

/// Runtime step, pixel-budget, and frame-time caps for volumetric haze (`TASK-S21-23`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HazeCaps {
    /// Maximum march steps per half-resolution ray (`<= MAX_HAZE_STEPS`).
    pub max_steps_per_ray: u32,
    /// Maximum half-resolution pixels before stepping down (`960 × 540` default).
    pub max_half_res_pixels: u64,
    /// Maximum total march steps per frame across the half-resolution target (`960 × 540 × 32`).
    pub max_steps_per_frame: u64,
    /// Maximum analytic emitter cores evaluated per ray (`<= MAX_HAZE_CORES`).
    pub max_cores: u32,
    /// Optional per-frame GPU time ceiling in milliseconds (`None` disables frame-time step-down).
    pub frame_time_cap_ms: Option<f64>,
}

impl Default for HazeCaps {
    fn default() -> Self {
        Self::desktop()
    }
}

impl HazeCaps {
    /// Desktop default caps (`32` steps/ray, `1080p` half-res pixel budget, `16.0 ms` frame time).
    #[must_use]
    pub const fn desktop() -> Self {
        Self {
            max_steps_per_ray: DEFAULT_HAZE_STEPS,
            max_half_res_pixels: DEFAULT_MAX_HAZE_HALF_PIXELS,
            max_steps_per_frame: DEFAULT_MAX_HAZE_FRAME_STEPS,
            max_cores: MAX_HAZE_CORES as u32,
            frame_time_cap_ms: Some(DEFAULT_HAZE_FRAME_TIME_CAP_MS),
        }
    }

    /// Uncapped configuration for tests and failing controls (`64` steps/ray, no frame-time cap).
    #[must_use]
    pub const fn uncapped() -> Self {
        Self {
            max_steps_per_ray: MAX_HAZE_STEPS,
            max_half_res_pixels: u64::MAX,
            max_steps_per_frame: u64::MAX,
            max_cores: MAX_HAZE_CORES as u32,
            frame_time_cap_ms: None,
        }
    }

    /// Computes a deterministic per-frame plan for `pane_size`, `requested_steps`, `available_cores`,
    /// and any active `time_cap_steps` ceiling.
    #[must_use]
    pub fn plan(
        &self,
        pane_size: [u32; 2],
        requested_steps: u32,
        available_cores: u32,
        time_cap_steps: Option<u32>,
    ) -> HazePlan {
        let req_steps = requested_steps.clamp(1, MAX_HAZE_STEPS);
        let half_w = u64::from(pane_size[0].max(1).div_ceil(2));
        let half_h = u64::from(pane_size[1].max(1).div_ceil(2));
        let half_px = half_w * half_h;

        let mut reasons: Vec<&'static str> = Vec::new();
        let mut steps = req_steps.min(self.max_steps_per_ray.min(MAX_HAZE_STEPS));
        if steps < req_steps {
            reasons.push("max steps");
        }
        let by_budget = (self.max_steps_per_frame / half_px.max(1)).min(u64::from(MAX_HAZE_STEPS)) as u32;
        if half_px > self.max_half_res_pixels || by_budget < steps {
            steps = steps.min(by_budget);
            reasons.push("pane size");
        }
        if let Some(t_steps) = time_cap_steps
            && t_steps < steps
        {
            steps = t_steps;
            reasons.push("frame time");
        }
        let core_cap = self.max_cores.min(MAX_HAZE_CORES as u32);
        let cores = available_cores.min(core_cap);
        if cores < available_cores {
            reasons.push("core limit");
        }
        let capped = steps < req_steps || cores < available_cores || !reasons.is_empty();
        let note = capped.then(|| format!("haze: capped ({steps} steps/ray; {})", reasons.join(", ")));
        HazePlan { steps, max_cores: cores, capped, note }
    }
}

/// Deterministic per-frame haze execution plan produced by [`HazeCaps::plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HazePlan {
    /// Effective march steps per half-resolution ray (`0` skips the march pass).
    pub steps: u32,
    /// Maximum analytic emitter cores bound this frame.
    pub max_cores: u32,
    /// Whether any cap stepped down steps, pane resolution budget, or cores.
    pub capped: bool,
    /// User-visible cap badge (`"haze: capped (...)"`) when [`Self::capped`] is `true`.
    pub note: Option<String>,
}

/// Stateful per-frame GPU time cap tracker for volumetric haze (`TASK-S21-23`), ignoring stale
/// in-flight [`crate::gpu_time::GpuFrameTimes`] submitted before the last step-down decision.
#[derive(Clone, Debug, Default)]
pub(crate) struct HazeCapState {
    requested_steps: Option<u32>,
    time_cap_steps: Option<u32>,
    last_decision_frame: u64,
    last_seen_frame: Option<u64>,
}

impl HazeCapState {
    pub(crate) fn reset(&mut self) {
        self.requested_steps = None;
        self.time_cap_steps = None;
        self.last_decision_frame = 0;
        self.last_seen_frame = None;
    }

    pub(crate) fn update(
        &mut self,
        requested_steps: u32,
        caps: &HazeCaps,
        latest_times: Option<&crate::gpu_time::GpuFrameTimes>,
        submitted_count: u64,
    ) -> Option<u32> {
        let req = requested_steps.clamp(1, MAX_HAZE_STEPS);
        if self.requested_steps != Some(req) {
            self.requested_steps = Some(req);
            self.time_cap_steps = None;
            self.last_decision_frame = submitted_count;
        }
        let Some(cap_ms) = caps.frame_time_cap_ms else {
            self.time_cap_steps = None;
            return None;
        };
        if let Some(times) = latest_times
            && self.last_seen_frame != Some(times.frame)
        {
            self.last_seen_frame = Some(times.frame);
            if times.frame >= self.last_decision_frame && times.frame_ms > cap_ms {
                let current = self.time_cap_steps.map_or(req, |s| s.min(req));
                let next = match current {
                    s if s > 16 => 16,
                    s if s > 8 => 8,
                    _ => 0,
                };
                if next != current || self.time_cap_steps.is_none() {
                    self.time_cap_steps = Some(next);
                    self.last_decision_frame = submitted_count;
                }
            }
        }
        self.time_cap_steps
    }
}

/// GPU uniform layout matching `HazeUniform` in `haze.wgsl` (`144` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct HazeUniform {
    /// `[cam_forward.xyz, inv_half_width]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.xyz, inv_half_height]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.xyz, near_m]`.
    pub cam_up: [f32; 4],
    /// `[eye.xyz, ortho_far_m]`.
    pub eye_far: [f32; 4],
    /// `[ortho_right.xyz, ortho_half_width_m]`.
    pub ortho_right: [f32; 4],
    /// `[ortho_up.xyz, ortho_half_height_m]`.
    pub ortho_up: [f32; 4],
    /// `[sigma_s, max_distance_m, core_radius_m, warp_alpha]`.
    pub params: [f32; 4],
    /// `[steps, core_count, control_code, frame_index]`.
    pub counts: [u32; 4],
    /// `[full_width, full_height, half_width, half_height]`.
    pub dims: [u32; 4],
}

impl HazeUniform {
    /// Lowers `(camera, pane_size, params, core_radius_m, steps, core_count, frame_index)` into the
    /// exact GPU uniform layout read by `haze.wgsl`.
    #[must_use]
    pub fn of(
        camera: &Camera,
        pane_size: [u32; 2],
        params: &HazeParams,
        core_radius_m: f32,
        steps: u32,
        core_count: u32,
        frame_index: u32,
    ) -> Self {
        let full_w = pane_size[0].max(1);
        let full_h = pane_size[1].max(1);
        let half_w = full_w.div_ceil(2);
        let half_h = full_h.div_ceil(2);
        let sky_cam = SkyCamera::of(camera, [full_w, full_h], 0.0);
        let eye = camera.eye.to_f32();
        let right = camera.right.to_f32();
        let up = camera.up.to_f32();
        let aspect = (f64::from(full_w) / f64::from(full_h)) as f32;
        let half_height = camera.half_height as f32;
        Self {
            cam_forward: [sky_cam.forward[0], sky_cam.forward[1], sky_cam.forward[2], 1.0 / (half_w as f32)],
            cam_right: [
                sky_cam.right_scaled[0],
                sky_cam.right_scaled[1],
                sky_cam.right_scaled[2],
                1.0 / (half_h as f32),
            ],
            cam_up: [sky_cam.up_scaled[0], sky_cam.up_scaled[1], sky_cam.up_scaled[2], camera.near as f32],
            eye_far: [eye[0], eye[1], eye[2], camera.far as f32],
            ortho_right: [right[0], right[1], right[2], half_height * aspect],
            ortho_up: [up[0], up[1], up[2], half_height],
            params: [
                params.sigma_s.max(0.0),
                params.max_distance_m.max(0.0),
                core_radius_m.max(0.0),
                params.warp_alpha.clamp(0.05, 1.0),
            ],
            counts: [steps.min(MAX_HAZE_STEPS), core_count, params.control.shader_code(), frame_index],
            dims: [full_w, full_h, half_w, half_h],
        }
    }
}

/// GPU storage record matching `HazeCoreGpu` in `haze.wgsl` (`32` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct HazeCoreGpu {
    /// `[pos_rel.x, pos_rel.y, pos_rel.z, eps_m]`.
    pub pos_eps: [f32; 4],
    /// `[power_over_4pi.r, power_over_4pi.g, power_over_4pi.b, lobe_code]`.
    pub power_lobe: [f32; 4],
}

// ---------------------------------------------------------------------------
// CPU `f32` reference twin (`T-HAZE1`)
// ---------------------------------------------------------------------------

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

fn lobe_normal(lobe: u32) -> [f32; 3] {
    let mut n = [0.0_f32; 3];
    if lobe < 6 {
        n[(lobe / 2) as usize] = if lobe.is_multiple_of(2) { 1.0 } else { -1.0 };
    }
    n
}

fn hash_unit(v: u32) -> f32 {
    let mut x = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    ((x >> 8) as f32) / 16_777_216.0
}

/// Portable signed `atan(x)` in `f32` matching `haze_atan_signed` in `haze.wgsl`.
#[must_use]
pub fn haze_atan_signed(x: f32) -> f32 {
    let ax = x.abs();
    let flip = ax > 1.0;
    let mut t = if flip { 1.0 / ax } else { ax };
    for _ in 0..3 {
        t /= 1.0 + (1.0 + t * t).sqrt();
    }
    let z = -(t * t);
    let s = t * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0)))));
    let r = 8.0 * s;
    let mag = if flip { std::f32::consts::FRAC_PI_2 - r } else { r };
    if x >= 0.0 { mag } else { -mag }
}

/// Reduces six ambient-cube faces (`+x, -x, +y, -y, +z, -z`) to scalar irradiance per RGB channel
/// (`sqrt((E_{+x}+E_{-x})^2 + (E_{+y}+E_{-y})^2 + (E_{+z}+E_{-z})^2)`), matching `haze_cube_level`
/// in `haze.wgsl`.
#[must_use]
pub fn haze_cube_scalar(faces: &[[f32; 3]; 6]) -> [f32; 3] {
    std::array::from_fn(|c| {
        let ax = (faces[0][c] + faces[1][c]).max(0.0);
        let ay = (faces[2][c] + faces[3][c]).max(0.0);
        let az = (faces[4][c] + faces[5][c]).max(0.0);
        (ax * ax + ay * ay + az * az).sqrt()
    })
}

/// Samples all 6 faces at `pos` in one clipmap `level` with solid-cell masking (`v[3] < 0.5`),
/// returning the scalar irradiance per RGB channel (`haze_cube_level` twin).
#[must_use]
pub fn haze_cube_level(
    fetch: &Fetch,
    level: usize,
    pos: [f32; 3],
    texel: &dyn Fn(usize, [i64; 3], usize) -> [f32; 4],
) -> [f32; 3] {
    let cell = fetch.cell[level];
    if cell <= 0.0 {
        return [0.0; 3];
    }
    let at: [f32; 3] = std::array::from_fn(|a| fetch.frac[level][a] + pos[a] / cell - 0.5);
    let f = at.map(f32::floor);
    let t: [f32; 3] = std::array::from_fn(|a| at[a] - f[a]);
    let c0: [i64; 3] = std::array::from_fn(|a| fetch.base[level][a] + f[a] as i64);

    let mut masked = [[0.0_f32; 3]; 6];
    let mut plain = [[0.0_f32; 3]; 6];
    let mut kept = 0.0_f32;
    for i in 0..8usize {
        let o = [(i & 1) as i64, ((i >> 1) & 1) as i64, ((i >> 2) & 1) as i64];
        let w = (0..3).map(|a| if o[a] == 1 { t[a] } else { 1.0 - t[a] }).product::<f32>();
        let cell_idx = [c0[0] + o[0], c0[1] + o[1], c0[2] + o[2]];
        let v0 = texel(level, cell_idx, 0);
        let air = v0[3] < 0.5;
        for face in 0..6 {
            let v = if face == 0 { v0 } else { texel(level, cell_idx, face) };
            for c in 0..3 {
                plain[face][c] += w * v[c];
                if air {
                    masked[face][c] += w * v[c];
                }
            }
        }
        if air {
            kept += w;
        }
    }
    let use_mask = kept > 1.0e-4;
    let inv_kept = if use_mask { 1.0 / kept.max(1.0e-4) } else { 1.0 };
    let faces: [[f32; 3]; 6] =
        std::array::from_fn(|face| if use_mask { masked[face].map(|v| v * inv_kept) } else { plain[face] });
    haze_cube_scalar(&faces)
}

/// Samples scalar irradiance `E(pos)` blended across the S21-10 clipmap levels (`haze_irradiance`
/// twin).
#[must_use]
pub fn haze_irradiance(
    fetch: &Fetch,
    pos: [f32; 3],
    texel: &dyn Fn(usize, [i64; 3], usize) -> [f32; 4],
) -> [f32; 3] {
    if !fetch.on {
        return [0.0; 3];
    }
    let mut result = [0.0_f32; 3];
    let mut share = 1.0_f32;
    for k in 0..LEVELS {
        let cell = fetch.cell[k];
        if cell <= 0.0 {
            continue;
        }
        let q = (0..3)
            .map(|a| {
                let centre = fetch.lo[k][a] + 32;
                ((fetch.base[k][a] - centre) as f32 + fetch.frac[k][a] + pos[a] / cell).abs()
            })
            .fold(0.0_f32, f32::max);
        let t = if fetch.hard_switch {
            if q >= RAMP_START { 1.0 } else { 0.0 }
        } else {
            ((q - RAMP_START) / (RAMP_END - RAMP_START)).clamp(0.0, 1.0)
        };
        let mine = share * (1.0 - t);
        if mine > 0.0 {
            let v = haze_cube_level(fetch, k, pos, texel);
            for c in 0..3 {
                result[c] += mine * v[c];
            }
        }
        share *= t;
        if share <= 0.0 {
            break;
        }
    }
    result
}

/// Closed-form single-scatter haze integral along ray `[0, t_max]` from an isotropic emitter core of
/// `power_over_4pi` and softening radius `eps_m`.
#[must_use]
pub fn closed_form_point_haze(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    lamp_pos: [f32; 3],
    power_over_4pi: [f32; 3],
    eps_m: f32,
    sigma_s: f32,
) -> [f32; 3] {
    let delta = sub3(lamp_pos, ro);
    let tc = dot3(delta, rd);
    let h2 = (dot3(delta, delta) - tc * tc).max(0.0);
    let eps = eps_m.max(1.0e-4);
    let s = (h2 + eps * eps).sqrt();
    let angle = haze_atan_signed((t_max - tc) / s) - haze_atan_signed((0.0 - tc) / s);
    let scale = (sigma_s * INV_4PI * angle / s).max(0.0);
    power_over_4pi.map(|p| p * scale)
}

/// Exact `f32` CPU twin of `fs_haze_march` in `haze.wgsl`, marching a single ray `(ro, rd)` over
/// `[0, t_max]` through `fetch` and `cores`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn march_haze_ray(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    params: &HazeParams,
    core_radius_m: f32,
    fetch: &Fetch,
    cores: &[HazeCoreGpu],
    texel: &dyn Fn(usize, [i64; 3], usize) -> [f32; 4],
    pixel_coord: [u32; 2],
    frame_index: u32,
) -> [f32; 3] {
    let steps = params.steps.min(MAX_HAZE_STEPS);
    if steps == 0 || params.sigma_s <= 0.0 || t_max <= 1.0e-6 {
        return [0.0; 3];
    }
    let n_cores = cores.len().min(MAX_HAZE_CORES);
    let r_core = core_radius_m.max(0.0);
    let r_core2 = r_core * r_core;
    let alpha = params.warp_alpha.clamp(0.05, 1.0);
    let control = params.control.shader_code();
    let use_cores = control != 1 && r_core > 0.0 && n_cores > 0;

    let mut core_acc = [0.0_f32; 3];
    if use_cores {
        for core in &cores[..n_cores] {
            let pos_c = [core.pos_eps[0], core.pos_eps[1], core.pos_eps[2]];
            let delta = sub3(pos_c, ro);
            let tc = dot3(delta, rd);
            let h2 = (dot3(delta, delta) - tc * tc).max(0.0);
            if h2 >= r_core2 {
                continue;
            }
            let half_chord = (r_core2 - h2).sqrt();
            let ta = (tc - half_chord).max(0.0);
            let tb = (tc + half_chord).min(t_max);
            if tb <= ta {
                continue;
            }
            let eps = core.pos_eps[3].max(1.0e-3);
            let t_mid = 0.5 * (ta + tb);
            let p_mid = [ro[0] + t_mid * rd[0], ro[1] + t_mid * rd[1], ro[2] + t_mid * rd[2]];
            let mut face_w = 1.0_f32;
            let lobe_f = core.power_lobe[3];
            if lobe_f < 5.5 {
                let n_f = lobe_normal((lobe_f + 0.5) as u32);
                let dir_mid = sub3(p_mid, pos_c);
                let dir_len = len3(dir_mid);
                face_w =
                    if dir_len > 1.0e-6 { dot3(n_f, dir_mid.map(|v| v / dir_len)).max(0.0) } else { 0.0 };
            }
            if face_w <= 0.0 {
                continue;
            }
            if fetch.on {
                let e_mid = haze_irradiance(fetch, p_mid, texel);
                let e_peak = e_mid[0].max(e_mid[1]).max(e_mid[2]);
                let p_peak = core.power_lobe[0].max(core.power_lobe[1]).max(core.power_lobe[2]) * face_w;
                let d_mid = sub3(p_mid, pos_c);
                let r_mid2 = dot3(d_mid, d_mid);
                let cell0 = fetch.cell[0].max(0.1);
                let e_expected = p_peak / (r_mid2 + cell0 * cell0).max(1.0e-4);
                if e_peak <= 0.02 * e_expected {
                    continue;
                }
            }
            let s = (h2 + eps * eps).sqrt();
            let angle = haze_atan_signed((tb - tc) / s) - haze_atan_signed((ta - tc) / s);
            let scale = (params.sigma_s * INV_4PI * face_w * angle / s).max(0.0);
            for c in 0..3 {
                core_acc[c] += core.power_lobe[c] * scale;
            }
        }
    }

    let mut vol_acc = [0.0_f32; 3];
    let inv_steps = 1.0 / (steps as f32);
    for i in 0..steps {
        let u0 = (i as f32) * inv_steps;
        let u1 = ((i + 1) as f32) * inv_steps;
        let t0 = t_max * (alpha * u0 + (1.0 - alpha) * u0 * u0);
        let t1 = t_max * (alpha * u1 + (1.0 - alpha) * u1 * u1);
        let dt = t1 - t0;
        let mut tm = 0.5 * (t0 + t1);
        if control == 2 {
            let seed = pixel_coord[0]
                .wrapping_mul(31)
                .wrapping_add(pixel_coord[1].wrapping_mul(131))
                .wrapping_add(i.wrapping_mul(977))
                .wrapping_add(frame_index.wrapping_mul(7919));
            let jitter = hash_unit(seed) - 0.5;
            tm = (tm + jitter * dt).clamp(0.0, t_max);
        }
        let mut keep = 1.0_f32;
        if use_cores && dt > 1.0e-6 {
            for core in &cores[..n_cores] {
                let pos_c = [core.pos_eps[0], core.pos_eps[1], core.pos_eps[2]];
                let delta = sub3(pos_c, ro);
                let tc = dot3(delta, rd);
                let h2 = (dot3(delta, delta) - tc * tc).max(0.0);
                if h2 >= r_core2 {
                    continue;
                }
                let half_chord = (r_core2 - h2).sqrt();
                let ta = (tc - half_chord).max(0.0);
                let tb = (tc + half_chord).min(t_max);
                if tb <= ta {
                    continue;
                }
                let overlap = (t1.min(tb) - t0.max(ta)).max(0.0) / dt;
                keep = keep.min(1.0 - overlap);
            }
        }
        if keep > 0.0 {
            let pos = [ro[0] + tm * rd[0], ro[1] + tm * rd[1], ro[2] + tm * rd[2]];
            let e = haze_irradiance(fetch, pos, texel);
            for c in 0..3 {
                vol_acc[c] += e[c] * keep * dt;
            }
        }
    }

    std::array::from_fn(|c| (vol_acc[c] * (params.sigma_s * INV_4PI) + core_acc[c]).max(0.0))
}

// ---------------------------------------------------------------------------
// GPU state (`HazeGpu`, lazy allocation, `0` bytes when off or data look)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct HazeScratch {
    size: [u32; 2],
    tex: TrackedTexture,
    view: wgpu::TextureView,
    comp_bind_group: wgpu::BindGroup,
}

impl HazeScratch {
    fn new(gpu: &Gpu, comp_layout: &wgpu::BindGroupLayout, pane_size: [u32; 2]) -> Self {
        let half = [pane_size[0].max(1).div_ceil(2), pane_size[1].max(1).div_ceil(2)];
        let tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("haze half-res scratch"),
                size: wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let comp_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("haze composite"),
            layout: comp_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        Self { size: half, tex, view, comp_bind_group }
    }
}

/// Lazily compiled GPU pipelines, shared half-resolution `Rgba16Float` scratch texture, and
/// tracked buffers for volumetric haze (`TASK-S21-23`).
#[derive(Debug)]
pub(crate) struct HazeGpu {
    march_layout: wgpu::BindGroupLayout,
    march_pipeline: wgpu::RenderPipeline,
    comp_layout: wgpu::BindGroupLayout,
    comp_display: wgpu::RenderPipeline,
    comp_hdr: Option<(u32, wgpu::RenderPipeline)>,
    comp_module: wgpu::ShaderModule,
    comp_pipeline_layout: wgpu::PipelineLayout,
    uniform: TrackedBuffer,
    cores: TrackedBuffer,
    scratch: Option<HazeScratch>,
    frame_index: u32,
    last_uniform: Option<HazeUniform>,
    last_cores: Vec<HazeCoreGpu>,
    stamp: crate::renderer::ResourceStamp,
}

impl HazeGpu {
    pub(crate) fn new(gpu: &Gpu, light_layout: &wgpu::BindGroupLayout) -> Self {
        let device = &gpu.device;
        let march_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("haze march"),
            source: wgpu::ShaderSource::Wgsl(march_shader_source().into()),
        });
        let comp_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("haze composite"),
            source: wgpu::ShaderSource::Wgsl(composite_shader_source().into()),
        });

        let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("haze march"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<HazeUniform>() as u64),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let march_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("haze march"),
            bind_group_layouts: &[Some(&march_layout), Some(light_layout)],
            immediate_size: 0,
        });
        let march_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("haze march"),
            layout: Some(&march_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &march_module,
                entry_point: Some("vs_haze"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &march_module,
                entry_point: Some("fs_haze_march"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let comp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("haze composite"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let comp_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("haze composite"),
            bind_group_layouts: &[Some(&comp_layout)],
            immediate_size: 0,
        });
        let comp_display = make_comp_pipeline(device, &comp_pipeline_layout, &comp_module, COLOUR_FORMAT, 1);

        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "haze uniform",
            size_of::<HazeUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let cores = tracked::buffer(
            gpu,
            K::Other,
            "haze cores",
            (MAX_HAZE_CORES * size_of::<HazeCoreGpu>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        Self {
            march_layout,
            march_pipeline,
            comp_layout,
            comp_display,
            comp_hdr: None,
            comp_module,
            comp_pipeline_layout,
            uniform,
            cores,
            scratch: None,
            frame_index: 0,
            last_uniform: None,
            last_cores: Vec::new(),
            stamp: crate::renderer::ResourceStamp::new(),
        }
    }

    pub(crate) fn clear_scratch(&mut self) {
        self.scratch = None;
    }

    pub(crate) fn bytes_live(&self) -> u64 {
        let scratch_bytes = self.scratch.as_ref().map_or(0, |s| s.tex.byte_size());
        self.uniform.size() + self.cores.size() + scratch_bytes
    }

    pub(crate) fn half_res_size(&self) -> Option<[u32; 2]> {
        self.scratch.as_ref().map(|s| s.size)
    }

    pub(crate) fn read_half_res_rgb(&self, gpu: &Gpu) -> Result<Option<Vec<[f32; 3]>>, String> {
        self.scratch.as_ref().map(|s| crate::hdr::read_rgba16float_rgb(gpu, s.tex.raw())).transpose()
    }

    /// Encodes `"haze march"` (half-res `Rgba16Float`) and `"haze composite"` (additive blend onto
    /// `scene_target_view`), returning `(passes, draws, bytes_uploaded)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pane_size: [u32; 2],
        resolved_depth_view: &wgpu::TextureView,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        light_group: &wgpu::BindGroup,
        scene_target_view: &wgpu::TextureView,
        hdr_samples: Option<u32>,
        uniform: &HazeUniform,
        cores: &[HazeCoreGpu],
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        if uniform.counts[0] == 0 || uniform.params[0] <= 0.0 {
            return (0, 0, 0);
        }
        let mut u = *uniform;
        if u.counts[2] == HazeControl::PerFrameDither.shader_code() {
            u.counts[3] = self.frame_index;
            self.frame_index = self.frame_index.wrapping_add(1);
        } else {
            u.counts[3] = 0;
        }

        let mut uploaded = 0u64;
        if self.last_uniform != Some(u) {
            tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));
            self.last_uniform = Some(u);
            uploaded += size_of::<HazeUniform>() as u64;
        }
        let core_n = cores.len().min(MAX_HAZE_CORES);
        let active_cores = &cores[..core_n];
        if core_n > 0 && self.last_cores.as_slice() != active_cores {
            let core_bytes = bytemuck::cast_slice(active_cores);
            tracked::write_buffer(gpu, &self.cores, 0, core_bytes);
            self.last_cores.clear();
            self.last_cores.extend_from_slice(active_cores);
            uploaded += core_bytes.len() as u64;
        }

        let half = [pane_size[0].max(1).div_ceil(2), pane_size[1].max(1).div_ceil(2)];
        if self.scratch.as_ref().is_none_or(|s| s.size != half) {
            self.scratch = Some(HazeScratch::new(gpu, &self.comp_layout, pane_size));
        }

        let march_bg = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::HazeMarch,
            Some(&self.stamp),
            None,
            0,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("haze march"),
                    layout: &self.march_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                        },
                        wgpu::BindGroupEntry { binding: 2, resource: self.cores.as_entire_binding() },
                    ],
                })
            },
        );
        let scratch = self.scratch.as_ref().expect("allocated above");

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("haze march"),
                timestamp_writes: timing.render_writes("gpu.haze_march"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &scratch.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.march_pipeline);
            pass.set_bind_group(0, march_bg.as_ref(), &[]);
            pass.set_bind_group(1, light_group, &[]);
            pass.draw(0..3, 0..1);
        }

        let comp_bg = &self.scratch.as_ref().expect("allocated above").comp_bind_group;
        let comp_pipe = if let Some(samples) = hdr_samples {
            make_or_get_hdr_pipe(
                &mut self.comp_hdr,
                &gpu.device,
                &self.comp_pipeline_layout,
                &self.comp_module,
                samples,
            )
        } else {
            &self.comp_display
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("haze composite"),
                timestamp_writes: timing.render_writes("gpu.haze_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(comp_pipe);
            pass.set_bind_group(0, comp_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        (2, 2, uploaded)
    }
}

fn make_or_get_hdr_pipe<'a>(
    cache: &'a mut Option<(u32, wgpu::RenderPipeline)>,
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    samples: u32,
) -> &'a wgpu::RenderPipeline {
    if cache.as_ref().is_none_or(|(s, _)| *s != samples) {
        *cache = Some((samples, make_comp_pipeline(device, layout, module, HDR_FORMAT, samples)));
    }
    &cache.as_ref().expect("populated above").1
}

fn make_comp_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::RenderPipeline {
    let blend = wgpu::BlendState {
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
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("haze composite"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_haze_comp"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_haze_comp"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light_volume::{Box3, SIDE};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f32 {
            ((self.next() >> 40) as f32) / 16_777_216.0
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.unit().clamp(1.0e-6, 1.0 - 1.0e-6);
            let u2 = self.unit();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }

        fn unit_dir(&mut self) -> [f32; 3] {
            loop {
                let v = [self.normal(), self.normal(), self.normal()];
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if l > 1.0e-4 {
                    return [v[0] / l, v[1] / l, v[2] / l];
                }
            }
        }
    }

    fn perp_dir(u: [f32; 3], rng: &mut Rng) -> [f32; 3] {
        loop {
            let r = rng.unit_dir();
            let c = [u[1] * r[2] - u[2] * r[1], u[2] * r[0] - u[0] * r[2], u[0] * r[1] - u[1] * r[0]];
            let l = len3(c);
            if l > 1.0e-4 {
                return [c[0] / l, c[1] / l, c[2] / l];
            }
        }
    }

    fn build_single_lamp_clipmap_texel(
        cell_m: f32,
        lamp: [f32; 3],
        eps_m: f32,
        power_over_4pi: f32,
        mask_lamp_solid: bool,
    ) -> (Fetch, impl Fn(usize, [i64; 3], usize) -> [f32; 4]) {
        let pitch = f64::from(cell_m) * 0.5;
        let box0 = Box3 { lo: [-32, -32, -32], hi: [32, 32, 32] };
        let boxes = [box0, box0, box0];
        let fetch = Fetch::new(pitch, [0.0, 0.0, 0.0], boxes);
        let lamp_cell = [0, 1, 2].map(|a| (lamp[a] / cell_m).floor() as i64);

        let texel = move |level: usize, cell: [i64; 3], face: usize| -> [f32; 4] {
            let c_side = cell_m * ((1 << level) as f32);
            let p = [0, 1, 2].map(|a| (cell[a] as f32 + 0.5) * c_side);
            let d = sub3(p, lamp);
            let r2 = dot3(d, d);
            let r = r2.sqrt();
            let e_mag = power_over_4pi / (r2 + eps_m * eps_m);
            let n = lobe_normal(face as u32);
            let dir = if r > 1.0e-6 { [d[0] / r, d[1] / r, d[2] / r] } else { [0.0; 3] };
            let w = (-dot3(n, dir)).max(0.0);
            let val = e_mag * w;
            let solid = if mask_lamp_solid && level == 0 && cell == lamp_cell { 1.0 } else { 0.0 };
            [val, val, val, solid]
        };
        (fetch, texel)
    }

    /// `T-HAZE1a` (CPU twin): at cell sizes `0.5`, `1.0`, and `2.0 m`, the marched clipmap integral
    /// agrees with the closed form within `<= 10 %` (`<= 4.5 %` measured) for `h >= 2 c`, and with
    /// the analytic `atan` core agrees within `<= 10 %` for `h < 1 c`; paired failing control
    /// `HazeControl::VolumeOnly` fails by `23..81 %` for `h < 1 c`.
    #[test]
    fn t_haze1a_cpu_twin_matches_closed_form_across_cell_sizes_and_analytic_core_fixes_subcell() {
        let eps_m = 0.5_f32;
        let power_over_4pi = 1.0 / FOUR_PI;
        let sigma_s = 0.02_f32;
        let t_half_cells = 14.0_f32;

        for &c in &[0.5_f32, 1.0, 2.0] {
            for &hc in &[0.25_f32, 0.5, 2.0, 3.0, 4.0] {
                let mut rng = Rng(11 + (c.to_bits() as u64) + (hc.to_bits() as u64));
                let mut worst_prod = 0.0_f32;
                let mut worst_vol_only = 0.0_f32;
                for _ in 0..40 {
                    let lamp = [0, 1, 2].map(|_| (rng.unit() - 0.5) * c);
                    let rd = rng.unit_dir();
                    let v = perp_dir(rd, &mut rng);
                    let h = hc * c;
                    let half_len = t_half_cells * c;
                    let ro = [0, 1, 2].map(|a| lamp[a] + h * v[a] - half_len * rd[a]);
                    let t_max = 2.0 * half_len;

                    let (fetch, texel) =
                        build_single_lamp_clipmap_texel(c, lamp, eps_m, power_over_4pi, true);
                    let core = HazeCoreGpu {
                        pos_eps: [lamp[0], lamp[1], lamp[2], eps_m],
                        power_lobe: [power_over_4pi, power_over_4pi, power_over_4pi, 6.0],
                    };
                    let ref_val =
                        closed_form_point_haze(ro, rd, t_max, lamp, [power_over_4pi; 3], eps_m, sigma_s);

                    // Production: uniform 56 steps (step c/2 over 28c) + analytic core (`1.75 c`).
                    let prod_params = HazeParams {
                        sigma_s,
                        max_distance_m: t_max,
                        steps: 56,
                        core_radius_cells: DEFAULT_CORE_RADIUS_CELLS,
                        core_eps_m: eps_m,
                        warp_alpha: 1.0,
                        control: HazeControl::None,
                    };
                    let got_prod = march_haze_ray(
                        ro,
                        rd,
                        t_max,
                        &prod_params,
                        DEFAULT_CORE_RADIUS_CELLS * c,
                        &fetch,
                        &[core],
                        &texel,
                        [0, 0],
                        0,
                    );
                    let err_prod = (got_prod[0] / ref_val[0] - 1.0).abs();
                    worst_prod = worst_prod.max(err_prod);

                    let vol_only_params = HazeParams { control: HazeControl::VolumeOnly, ..prod_params };
                    let got_vol = march_haze_ray(
                        ro,
                        rd,
                        t_max,
                        &vol_only_params,
                        DEFAULT_CORE_RADIUS_CELLS * c,
                        &fetch,
                        &[core],
                        &texel,
                        [0, 0],
                        0,
                    );
                    let err_vol = (got_vol[0] / ref_val[0] - 1.0).abs();
                    worst_vol_only = worst_vol_only.max(err_vol);
                }

                if hc >= 2.0 {
                    assert!(
                        worst_prod <= 0.045,
                        "c={c}, h/c={hc}: marched error {:.2}% exceeded 4.5% (10% criterion)",
                        100.0 * worst_prod
                    );
                } else {
                    assert!(
                        worst_prod <= 0.10,
                        "c={c}, h/c={hc}: analytic+volume error {:.2}% exceeded 10%",
                        100.0 * worst_prod
                    );
                    if c >= 1.0 {
                        assert!(
                            worst_vol_only > 0.20,
                            "control VolumeOnly at c={c}, h/c={hc} must fail (>20%), got {:.2}%",
                            100.0 * worst_vol_only
                        );
                    }
                }
            }
        }
    }

    /// `T-HAZE1b` (CPU twin): a solid pillar between a lamp and the ray carves a shadow trough in
    /// the marched haze at the expected geometric span; unshadowed control fails to form a shaft.
    #[test]
    fn t_haze1b_pillar_shadow_creates_dark_shaft_in_haze_cpu() {
        let cell_m = 0.5_f32;
        let pitch = 0.25_f64;
        let box0 = Box3 { lo: [-32, -32, -32], hi: [32, 32, 32] };
        let fetch = Fetch::new(pitch, [0.0; 3], [box0; 3]);
        let lamp = [0.0_f32, 0.0, 0.0];
        // Pillar spanning x in [1.5, 2.5], y in [-0.75, 0.75], z in [-2.0, 2.0] m.
        let occluded_cell = |p: [f32; 3]| -> bool {
            if p[0] <= 1.5 {
                return false;
            }
            let t = 2.0 / p[0];
            let py = p[1] * t;
            let pz = p[2] * t;
            py.abs() <= 0.75 && pz.abs() <= 2.0
        };
        let texel = |shadowed: bool| {
            move |level: usize, cell: [i64; 3], face: usize| -> [f32; 4] {
                let c_side = cell_m * ((1 << level) as f32);
                let p = [0, 1, 2].map(|a| (cell[a] as f32 + 0.5) * c_side);
                if shadowed && occluded_cell(p) {
                    return [0.0, 0.0, 0.0, 0.0];
                }
                let d = sub3(p, lamp);
                let r2 = dot3(d, d).max(0.01);
                let r = r2.sqrt();
                let n = lobe_normal(face as u32);
                let w = (-dot3(n, [d[0] / r, d[1] / r, d[2] / r])).max(0.0);
                let val = (10.0 / (r2 + 0.25)) * w;
                [val, val, val, 0.0]
            }
        };

        let params = HazeParams { sigma_s: 0.02, max_distance_m: 14.0, steps: 32, ..HazeParams::default() };
        let rd = [1.0, 0.0, 0.0];
        let shadow_y0 = march_haze_ray(
            [4.5, 0.0, 0.0],
            rd,
            10.0,
            &params,
            1.75 * cell_m,
            &fetch,
            &[],
            &texel(true),
            [0, 0],
            0,
        )[0];
        let lit_y3 = march_haze_ray(
            [4.5, 3.0, 0.0],
            rd,
            10.0,
            &params,
            1.75 * cell_m,
            &fetch,
            &[],
            &texel(true),
            [0, 0],
            0,
        )[0];
        assert!(
            shadow_y0 < 0.05 * lit_y3 && lit_y3 > 1.0e-4,
            "pillar shadow trough {shadow_y0} must be <5% of adjacent lit haze {lit_y3}"
        );

        let unshadowed_y0 = march_haze_ray(
            [4.5, 0.0, 0.0],
            rd,
            10.0,
            &params,
            1.75 * cell_m,
            &fetch,
            &[],
            &texel(false),
            [0, 0],
            0,
        )[0];
        assert!(
            unshadowed_y0 > lit_y3,
            "unshadowed control must lack shadow trough: y0={unshadowed_y0}, lit_y3={lit_y3}"
        );
    }

    /// `T-HAZE1c` & `T-HAZE1e` (CPU twin): 60 fixed-camera evaluations are bit-identical,
    /// `PerFrameDither` differs across frames, warped 32-step 60 m march stays within 10 %, and
    /// `HazeCaps::plan` throttles oversized / over-budget panes with cap badge.
    #[test]
    fn t_haze1c_and_1e_fixed_camera_determinism_dither_control_and_caps() {
        let c = 0.5_f32;
        let eps = 0.5_f32;
        let p4 = 1.0 / FOUR_PI;
        let (fetch, texel) = build_single_lamp_clipmap_texel(c, [0.0, 8.0, 0.0], eps, p4, true);
        let core = HazeCoreGpu { pos_eps: [0.0, 8.0, 0.0, eps], power_lobe: [p4, p4, p4, 6.0] };

        let params = HazeParams::default();
        let ro = [1.0, 0.0, 0.0];
        let rd = [0.0, 1.0, 0.0];
        let first = march_haze_ray(ro, rd, 60.0, &params, 1.75 * c, &fetch, &[core], &texel, [40, 22], 0);
        let ref_v = closed_form_point_haze(ro, rd, 60.0, [0.0, 8.0, 0.0], [p4; 3], eps, params.sigma_s);
        assert!(
            (first[0] / ref_v[0] - 1.0).abs() <= 0.045,
            "warped 32-step 60m march error {:.2}% exceeded 4.5%",
            100.0 * (first[0] / ref_v[0] - 1.0).abs()
        );

        for frame in 1..60u32 {
            let next =
                march_haze_ray(ro, rd, 60.0, &params, 1.75 * c, &fetch, &[core], &texel, [40, 22], frame);
            assert_eq!(next, first, "frame {frame} differed at fixed camera");
        }

        // Paired failing control: PerFrameDither differs across frames.
        let dither = HazeParams { control: HazeControl::PerFrameDither, ..params };
        let f0 = march_haze_ray(ro, rd, 60.0, &dither, 1.75 * c, &fetch, &[core], &texel, [40, 22], 0);
        let f1 = march_haze_ray(ro, rd, 60.0, &dither, 1.75 * c, &fetch, &[core], &texel, [40, 22], 1);
        assert_ne!(f0, f1, "PerFrameDither control must differ between frame 0 and frame 1");

        // Caps: 4K pane steps down with `"haze: capped (...)"` badge; uncapped keeps full 32 steps.
        let caps = HazeCaps::desktop();
        let p_1080 = caps.plan([1920, 1080], 32, 8, None);
        assert!(!p_1080.capped && p_1080.steps == 32 && p_1080.note.is_none());

        let p_4k = caps.plan([3840, 2160], 32, 8, None);
        assert!(p_4k.capped && p_4k.steps == 8);
        assert!(p_4k.note.as_deref().unwrap().starts_with("haze: capped"));

        let p_uncapped = HazeCaps::uncapped().plan([3840, 2160], 32, 8, None);
        assert!(!p_uncapped.capped && p_uncapped.steps == 32 && p_uncapped.note.is_none());

        // Frame-time cap state ignores pre-decision in-flight frame 0 and steps down on post-decision frame 2.
        let mut cap_state = HazeCapState::default();
        let slow = |frame, ms| crate::gpu_time::GpuFrameTimes {
            frame,
            scopes: Vec::new(),
            frame_ms: ms,
            frame_source: crate::gpu_time::FrameSource::Passes,
            alignment: None,
            vertex_invocations: None,
            fragment_invocations: None,
        };
        assert_eq!(cap_state.update(32, &caps, None, 1), None);
        assert_eq!(cap_state.update(32, &caps, Some(&slow(0, 24.0)), 2), None);
        assert_eq!(cap_state.update(32, &caps, Some(&slow(2, 24.0)), 3), Some(16));
        assert_eq!(SIDE, 64);
    }

    #[test]
    fn haze_wgsl_parses_in_naga_and_matches_rust_constants() {
        let march_src = march_shader_source();
        let comp_src = composite_shader_source();
        naga::front::wgsl::parse_str(march_src).expect("march WGSL must parse in naga");
        naga::front::wgsl::parse_str(comp_src).expect("composite WGSL must parse in naga");
        let wgsl = include_str!("haze.wgsl");
        assert!(wgsl.contains(&format!("MAX_HAZE_STEPS: u32 = {MAX_HAZE_STEPS}u;")));
        assert!(wgsl.contains(&format!("MAX_HAZE_CORES: u32 = {MAX_HAZE_CORES}u;")));
        assert!(include_str!("light_fetch.wgsl").contains(&format!("RAMP_START: f32 = {RAMP_START};")));
        assert!(include_str!("light_fetch.wgsl").contains(&format!("RAMP_END: f32 = {RAMP_END}.0;")));
    }

    #[test]
    fn weather_coupled_haze_sigma_s_tracks_visibility_fog_and_rain() {
        use cav_sim::weather::WeatherSpec;

        let clear = WeatherSpec::clear();
        let cumulus = WeatherSpec::fair_weather_cumulus();
        let sigma_clear = weather_haze_sigma_s(&clear);
        let sigma_cumulus = weather_haze_sigma_s(&cumulus);
        let expected_50km = (50.0_f64.ln() / 50_000.0) as f32;
        assert!(
            (sigma_clear - expected_50km).abs() < 1.0e-7,
            "50 km clear air sigma_s={sigma_clear} expected {expected_50km}"
        );
        assert_eq!(sigma_clear, sigma_cumulus);
        assert!(sigma_clear < 1.0e-4, "clear 50 km air must stay << default 0.005");

        let vis_1km = WeatherSpec { visibility_m: 1_000.0, ..WeatherSpec::clear() };
        let sigma_1km = weather_haze_sigma_s(&vis_1km);
        let sigma_fog = weather_haze_sigma_s(&WeatherSpec::fog());
        assert!(
            sigma_clear < 0.03 * sigma_1km && sigma_1km < sigma_fog,
            "clear ({sigma_clear}) << 1 km ({sigma_1km}) < fog ({sigma_fog})"
        );

        let lighting_plaza = WeatherSpec {
            visibility_m: 14_000.0,
            precipitation_mm_h: 4.5,
            ground_wetness: 0.85,
            ..WeatherSpec::overcast()
        };
        let sigma_plaza = weather_haze_sigma_s(&lighting_plaza);
        let sigma_storm = weather_haze_sigma_s(&WeatherSpec::storm());
        assert!(
            (0.001..=0.003).contains(&sigma_plaza),
            "rainy lighting-plaza sigma_s={sigma_plaza} must stay in [0.001, 0.003]"
        );
        assert!(
            (0.001..=0.003).contains(&sigma_storm),
            "storm sigma_s={sigma_storm} must stay in [0.001, 0.003]"
        );
    }

    #[test]
    fn explicit_haze_params_override_ignores_weather() {
        use cav_sim::weather::WeatherSpec;

        let mut state = HazeParamsState::default();
        let clear = WeatherSpec::clear();
        let fog = WeatherSpec::fog();
        assert_eq!(state.resolve(Some(&clear)).sigma_s, weather_haze_sigma_s(&clear));

        let custom = HazeParams { sigma_s: 0.02, steps: 48, ..HazeParams::default() };
        state.set(custom);
        assert_eq!(state.params(), custom);
        assert_eq!(state.resolve(Some(&clear)).sigma_s, 0.02);
        assert_eq!(state.resolve(Some(&fog)).sigma_s, 0.02);

        state.set(HazeParams::default());
        assert_eq!(state.resolve(Some(&clear)).sigma_s, DEFAULT_HAZE_SIGMA_S);
    }

    #[test]
    fn missing_weather_preserves_default_haze_sigma_s() {
        let state = HazeParamsState::default();
        let resolved = state.resolve(None);
        assert_eq!(resolved.sigma_s, HazeParams::default().sigma_s);
        assert_eq!(HazeParams::default().resolve_with_weather(None, false).sigma_s, DEFAULT_HAZE_SIGMA_S);
    }

    #[test]
    fn haze_cube_level_axis_pair_single_pass_matches_six_face_sum() {
        fn trilinear_6face(corners: [[[f32; 4]; 6]; 8], weights: [f32; 8]) -> [f32; 3] {
            let mut masked = [0.0f32; 3];
            let mut kept = 0.0f32;
            for corner in 0..8 {
                let w = weights[corner];
                let v0 = corners[corner][0];
                if v0[3] < 0.5 {
                    kept += w;
                    for face in &corners[corner] {
                        for c in 0..3 {
                            masked[c] += face[c] * w;
                        }
                    }
                }
            }
            if kept > 1.0e-4 {
                return masked.map(|v| v / kept);
            }
            let mut plain = [0.0f32; 3];
            for corner in 0..8 {
                let w = weights[corner];
                for face in &corners[corner] {
                    for c in 0..3 {
                        plain[c] += face[c] * w;
                    }
                }
            }
            plain
        }

        fn trilinear_axis_pair(corners: [[[f32; 4]; 6]; 8], weights: [f32; 8]) -> [f32; 3] {
            let mut masked = [0.0f32; 3];
            let mut plain = [0.0f32; 3];
            let mut kept = 0.0f32;
            for corner in 0..8 {
                let w = weights[corner];
                let c0 = corners[corner][0];
                let sum = [0, 1, 2].map(|ch| {
                    (corners[corner][0][ch] + corners[corner][1][ch])
                        + (corners[corner][2][ch] + corners[corner][3][ch])
                        + (corners[corner][4][ch] + corners[corner][5][ch])
                });
                for ch in 0..3 {
                    plain[ch] += sum[ch] * w;
                }
                if c0[3] < 0.5 {
                    kept += w;
                    for ch in 0..3 {
                        masked[ch] += sum[ch] * w;
                    }
                }
            }
            if kept > 1.0e-4 { masked.map(|v| v / kept) } else { plain }
        }

        let weights = [0.06, 0.14, 0.11, 0.09, 0.18, 0.12, 0.17, 0.13];
        for case in 0..3u32 {
            let mut corners = [[[0.0f32; 4]; 6]; 8];
            for (ci, c) in corners.iter_mut().enumerate() {
                let solid = match case {
                    0 => false,
                    1 => ci % 2 == 0,
                    _ => true,
                };
                for (fi, face) in c.iter_mut().enumerate() {
                    let seed = (ci * 7 + fi * 13 + 3) as f32 * 0.125;
                    *face = [seed, seed * 0.7 + 0.1, seed * 0.4 + 0.2, if solid { 1.0 } else { 0.0 }];
                }
            }
            let a = trilinear_6face(corners, weights);
            let b = trilinear_axis_pair(corners, weights);
            for ch in 0..3 {
                let tol = 1.0e-5 * a[ch].abs().max(1.0);
                assert!(
                    (a[ch] - b[ch]).abs() <= tol,
                    "case {case} ch {ch}: 6face={} vs axis_pair={} (tol={tol})",
                    a[ch],
                    b[ch]
                );
            }
        }
    }
}
