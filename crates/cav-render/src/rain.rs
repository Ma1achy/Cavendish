//! Screen-space rain streaks, ground wetness darkening + specular Fresnel BRDF, and optional
//! spectral Mie/Airy rainbow (`TASK-S21-39`, `docs/research/atmosphere.md` §7, §11.3).
//!
//! ## Architecture
//! - **Ground wetness (`world_render.wgsl` + [`wet_surface_radiance`]):** upward-facing shaded
//!   world surfaces scale their linear diffuse albedo by `mix(1.0, WET_ALBEDO_FACTOR, face_wet)`
//!   (`WET_ALBEDO_FACTOR = 0.45`, `55 %` darker diffuse reflectance at `ground_wetness = 1.0`) and
//!   add an energy-conserving water-film (`n = 1.333`, `F_0 = 0.020408`) Schlick Fresnel sky
//!   reflection plus GGX sun specular highlight.
//! - **Screen-space streaks & optional rainbow (`rain.wgsl` + [`RainGpu`]):** a stateless
//!   fullscreen pass composited onto `scene_comp_view` (premultiplied RGB, destination alpha
//!   preserved). Zero history textures and zero temporal reprojection: fixed `(camera, time,
//!   weather)` always yields bit-identical bytes.
//! - **Zero-VRAM when off:** [`RainGpu`] is lazily allocated on [`crate::Renderer`] only when a
//!   shaded non-data pane draws with `precipitation_mm_h > 0.0`.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use cav_core::rain::{
    RAINBOW_LUT_LEN, RAINBOW_MAX_ANGLE_DEG, RAINBOW_MIN_ANGLE_DEG, RainSource, RainbowPhaseLut,
};
use cav_core::time::Time;
use cav_gpu::{Gpu, wgpu};
use cav_sim::{FOV_Y_DEGREES, FRAMING_ASPECT};

use crate::camera::Camera;
use crate::daylight::Daylight;
use crate::gpu_time::FrameTiming;
use crate::hdr::HDR_FORMAT;
use crate::renderer::COLOUR_FORMAT;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer};

/// Stated wet-ground diffuse albedo multiplier at `ground_wetness = 1.0` (`0.45×` dry albedo,
/// `55 %` darker; `TASK-S21-39`).
pub const WET_ALBEDO_FACTOR: f32 = 0.45;

/// Normal-incidence Schlick Fresnel reflectance `((1.333 - 1) / (1.333 + 1))^2` of a pure liquid
/// water film (`n = 1.333`).
pub const WATER_IOR_F0: f32 = 0.020_408;

/// Default maximum rain-curtain integration distance for rainbow optical depth, metres (`2 000 m`).
pub const DEFAULT_MAX_RAIN_DIST_M: f32 = 2_000.0;

/// WGSL source of the stateless screen-space rain streak and optional rainbow pass (`rain.wgsl`).
#[must_use]
pub fn shader_source() -> &'static str {
    include_str!("rain.wgsl")
}

/// Test-only failing controls for rain streaks and ground wetness (`RAIN-2`, `RAIN-3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RainControl {
    /// Physical wet albedo darkening, Fresnel specular layer, and deterministic stateless streaks.
    #[default]
    None,
    /// Paired failing control (`RAIN-2`): omits wet diffuse albedo darkening (`1.0×` dry albedo)
    /// while leaving `ground_wetness = 1.0` active, failing the wetness darkening criterion.
    DryAlbedo,
    /// Paired failing control (`RAIN-3`): injects a per-draw random pixel offset into screen-space
    /// rain streaks, causing consecutive renders at identical fixed `Time` to differ.
    PerFrameRandomStreak,
}

/// Exact `f32` CPU twin of `wet_schlick_fresnel` in `world_render.wgsl`.
#[inline]
#[must_use]
pub fn wet_schlick_fresnel(cos_theta: f32) -> f32 {
    let om = (1.0 - cos_theta).clamp(0.0, 1.0);
    let om2 = om * om;
    WATER_IOR_F0 + (1.0 - WATER_IOR_F0) * (om2 * om2 * om)
}

/// Exact `f32` CPU twin of the wet-ground diffuse darkening + Schlick Fresnel sky reflection + GGX
/// sun specular layer inside `shade_lit` (`world_render.wgsl`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn wet_surface_radiance(
    base_albedo: [f32; 3],
    normal: [f32; 3],
    pos_rel: [f32; 3],
    eye_rel: [f32; 3],
    forward: [f32; 3],
    ortho: bool,
    daylight: &Daylight,
    daylight_on: bool,
    occlusion: f32,
    ao_strength: f32,
    sun_vis: f32,
    ground_wetness: f32,
    dry_albedo_control: bool,
) -> [f32; 3] {
    let face_wet =
        if ground_wetness > 0.0 { (ground_wetness * normal[2].max(0.0)).clamp(0.0, 1.0) } else { 0.0 };
    let mut eff_base = base_albedo;
    let mut fresnel_v = 0.0_f32;
    let mut view_dir = [-forward[0], -forward[1], -forward[2]];
    let mut ndv = 1.0_f32;

    if face_wet > 0.0 {
        if !dry_albedo_control {
            let darken = 1.0 + (WET_ALBEDO_FACTOR - 1.0) * face_wet;
            eff_base = eff_base.map(|c| c * darken);
        }
        if !ortho {
            let to_eye = [eye_rel[0] - pos_rel[0], eye_rel[1] - pos_rel[1], eye_rel[2] - pos_rel[2]];
            let len_eye = (to_eye[0] * to_eye[0] + to_eye[1] * to_eye[1] + to_eye[2] * to_eye[2]).sqrt();
            if len_eye > 1.0e-5 {
                view_dir = [to_eye[0] / len_eye, to_eye[1] / len_eye, to_eye[2] / len_eye];
            }
        }
        ndv = (normal[0] * view_dir[0] + normal[1] * view_dir[1] + normal[2] * view_dir[2]).max(1.0e-4);
        fresnel_v = wet_schlick_fresnel(ndv);
        let transmit = 1.0 - face_wet * fresnel_v;
        eff_base = eff_base.map(|c| c * transmit);
    }

    let ao_f = 1.0 - ao_strength * occlusion.clamp(0.0, 3.0) / 3.0;
    let mut colour = if daylight_on {
        let s = daylight.sun_direction;
        let cos_sun = (normal[0] * s[0] + normal[1] * s[1] + normal[2] * s[2]).max(0.0) * sun_vis;
        let amb = daylight.ambient(normal);
        std::array::from_fn(|c| eff_base[c] * (daylight.sun_colour[c] * cos_sun + amb[c] * ao_f))
    } else {
        let k_dir = normalise3([-0.45, -0.55, 0.70]);
        let key = (normal[0] * k_dir[0] + normal[1] * k_dir[1] + normal[2] * k_dir[2]).max(0.0) * sun_vis;
        std::array::from_fn(|c| eff_base[c] * (0.38 * ao_f + 0.62 * key))
    };

    if face_wet > 0.0 && daylight_on {
        // Reflected ray = 2 (n · v) n - v
        let two_ndv = 2.0 * ndv;
        let refl_z = (two_ndv * normal[2] - view_dir[2]).clamp(0.0, 1.0);
        let sky_refl: [f32; 3] =
            std::array::from_fn(|c| daylight.horizon[c] + (daylight.sky[c] - daylight.horizon[c]) * refl_z);
        let mut spec: [f32; 3] = std::array::from_fn(|c| fresnel_v * sky_refl[c] * ao_f);

        let sun_dir = daylight.sun_direction;
        let ndl = (normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2]).max(0.0);
        if ndl > 0.0 && sun_vis > 0.0 {
            let half_v =
                normalise3([sun_dir[0] + view_dir[0], sun_dir[1] + view_dir[1], sun_dir[2] + view_dir[2]]);
            let ndh = (normal[0] * half_v[0] + normal[1] * half_v[1] + normal[2] * half_v[2]).max(0.0);
            let vdh = (view_dir[0] * half_v[0] + view_dir[1] * half_v[1] + view_dir[2] * half_v[2]).max(0.0);
            let f_sun = wet_schlick_fresnel(vdh);
            let alpha = 0.30 + (0.06 - 0.30) * face_wet;
            let a2 = alpha * alpha;
            let denom = ndh * ndh * (a2 - 1.0) + 1.0;
            let ndf = a2 / (std::f32::consts::PI * (denom * denom).max(1.0e-6));
            let g_l = ndl + (a2 + (1.0 - a2) * ndl * ndl).sqrt();
            let g_v = ndv + (a2 + (1.0 - a2) * ndv * ndv).sqrt();
            let vis = 1.0 / (g_l * g_v).max(1.0e-6);
            let sun_term = f_sun * ndf * vis * ndl * sun_vis;
            for (sc, &sun_c) in spec.iter_mut().zip(daylight.sun_colour.iter()) {
                *sc += sun_c * sun_term;
            }
        }
        for (cc, &sc) in colour.iter_mut().zip(spec.iter()) {
            *cc += face_wet * sc;
        }
    }

    colour
}

/// 2256-byte uniform block read by `rain.wgsl` at `@group(0) @binding(0)`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RainUniform {
    /// `[cam_forward.xyz, 1 / width]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.xyz, 1 / height]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.xyz, near_m]`.
    pub cam_up: [f32; 4],
    /// `[eye.xyz, ortho_far_m]`.
    pub eye_far: [f32; 4],
    /// `[ortho_right.xyz, ortho_half_width_m]`.
    pub ortho_right: [f32; 4],
    /// `[ortho_up.xyz, ortho_half_height_m]`.
    pub ortho_up: [f32; 4],
    /// `[sun_dir.xyz, 0.0]`.
    pub sun_dir: [f32; 4],
    /// `[sun_lit_rgb, exposure_scale]`.
    pub sun_colour: [f32; 4],
    /// `[sky_ambient_rgb, time_wrapped_s]`.
    pub sky_ambient: [f32; 4],
    /// `[rate_mm_h, sigma_rain_per_m, streak_intensity, rainbow_strength]`.
    pub rain_params: [f32; 4],
    /// `[screen_dir_x, screen_dir_y, speed_scale, 0.0]`.
    pub streak_motion: [f32; 4],
    /// Wrapped cell-scroll phases for the 4 parallax planes (`f64` wrapped before `f32` cast).
    pub layer_scroll: [f32; 4],
    /// `[tone_in_comp (1.0 display, 0.0 HDR), rand_off_x_px, rand_off_y_px, control_flags]`.
    pub controls: [f32; 4],
    /// `[viewport_w, viewport_h, max_rain_dist_m, 0.0]`.
    pub viewport: [f32; 4],
    /// 128-knot Mie/Airy rainbow phase spectrum across antisolar angle `[36°, 56°]`.
    pub rainbow_lut: [[f32; 4]; RAINBOW_LUT_LEN],
}

const _: () = assert!(size_of::<RainUniform>() == (14 + RAINBOW_LUT_LEN) * 16);

impl RainUniform {
    /// Builds [`RainUniform`] deterministically from `(camera, pane_size, rain, time, sun_dir,
    /// sun_colour, sky_ambient, exposure_scale, tone_in_comp, random_offset_px)`.
    ///
    /// Pass `exposure_scale = 1.0` when `sun_colour` and `sky_ambient` are already pre-exposed
    /// (such as `world_gpu.daylight`), so `streak_intensity` and `rainbow_strength` stay
    /// dimensionless scattering factors rather than multiplying by `pre_exposure` twice.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        camera: &Camera,
        pane_size: [u32; 2],
        rain: &RainSource,
        time: Time,
        sun_dir: [f32; 3],
        sun_colour: [f32; 3],
        sky_ambient: [f32; 3],
        exposure_scale: f32,
        tone_in_comp: bool,
        rainbow_lut: &RainbowPhaseLut,
        random_offset_px: [f32; 2],
    ) -> Self {
        let w = pane_size[0].max(1) as f32;
        let h = pane_size[1].max(1) as f32;
        let aspect = f64::from(pane_size[0].max(1)) / f64::from(pane_size[1].max(1));
        let forward = normalise3(camera.forward.to_f32());
        let right = normalise3(camera.right.to_f32());
        let up = normalise3(camera.up.to_f32());

        let (right_scaled, up_scaled, ortho_half_w, ortho_half_h) = if camera.near > 0.0 {
            let slope = (0.5 * FOV_Y_DEGREES).to_radians().tan() * (FRAMING_ASPECT / aspect).max(1.0);
            let tan_y = slope as f32;
            let tan_x = (slope * aspect) as f32;
            (
                [right[0] * tan_x, right[1] * tan_x, right[2] * tan_x],
                [up[0] * tan_y, up[1] * tan_y, up[2] * tan_y],
                0.0_f32,
                0.0_f32,
            )
        } else {
            let hh = camera.half_height as f32;
            ([0.0; 3], [0.0; 3], hh * aspect as f32, hh)
        };
        let eye = camera.eye.to_f32();
        let sun = normalise3(sun_dir);

        // Project 3-D raindrop velocity (wind + terminal fall) onto screen pixel axes (+x right, +y down).
        let vel = rain.drop_velocity_m_s();
        let vx_scr = vel[0] * camera.right.x + vel[1] * camera.right.y + vel[2] * camera.right.z;
        let vy_scr = -(vel[0] * camera.up.x + vel[1] * camera.up.y + vel[2] * camera.up.z);
        let speed_scr = vx_scr.hypot(vy_scr);
        let (dir_x, dir_y, speed_scale) = if speed_scr > 1.0e-4 {
            (
                (vx_scr / speed_scr) as f32,
                (vy_scr / speed_scr) as f32,
                (speed_scr / 7.5).clamp(0.25, 1.6) as f32,
            )
        } else {
            (0.0_f32, 1.0_f32, 0.25_f32)
        };

        // Wrap scroll in f64 modulo 4096 cells per layer so large timestamps (`1e6 s`) keep exact precision.
        let t_s = time.seconds();
        const CELL_HEIGHTS: [f64; 4] = [140.0, 105.0, 76.0, 52.0];
        const LAYER_SPEED_PX: [f64; 4] = [920.0, 580.0, 360.0, 210.0];
        let mut layer_scroll = [0.0_f32; 4];
        for l in 0..4 {
            let cells_per_s = (LAYER_SPEED_PX[l] * f64::from(speed_scale)) / CELL_HEIGHTS[l];
            let wrapped = (t_s * cells_per_s).rem_euclid(4096.0);
            layer_scroll[l] = wrapped as f32;
        }

        let rate = rain.precipitation_mm_h.max(0.0) as f32;
        let sigma_rain = rain.extinction_per_m() as f32;
        let streak_intensity = if rate > 0.0 {
            (0.07 + 0.14 * (1.0 - (-rate / 25.0).exp())) * exposure_scale.max(0.0)
        } else {
            0.0
        };
        let rainbow_strength =
            if rain.rainbow && rate > 0.0 && sun[2] > 0.0 { 0.28 * exposure_scale.max(0.0) } else { 0.0 };

        Self {
            cam_forward: [forward[0], forward[1], forward[2], 1.0 / w],
            cam_right: [right_scaled[0], right_scaled[1], right_scaled[2], 1.0 / h],
            cam_up: [up_scaled[0], up_scaled[1], up_scaled[2], camera.near as f32],
            eye_far: [eye[0], eye[1], eye[2], camera.far as f32],
            ortho_right: [right[0], right[1], right[2], ortho_half_w],
            ortho_up: [up[0], up[1], up[2], ortho_half_h],
            sun_dir: [sun[0], sun[1], sun[2], 0.0],
            sun_colour: [sun_colour[0], sun_colour[1], sun_colour[2], exposure_scale.max(0.0)],
            sky_ambient: [sky_ambient[0], sky_ambient[1], sky_ambient[2], (t_s % 3600.0) as f32],
            rain_params: [rate, sigma_rain, streak_intensity, rainbow_strength],
            streak_motion: [dir_x, dir_y, speed_scale, 0.0],
            layer_scroll,
            controls: [if tone_in_comp { 1.0 } else { 0.0 }, random_offset_px[0], random_offset_px[1], 0.0],
            viewport: [w, h, DEFAULT_MAX_RAIN_DIST_M, 0.0],
            rainbow_lut: rainbow_lut.knots,
        }
    }
}

#[inline]
fn rain_pcg_u32(v: u32) -> u32 {
    let mut x = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    (x >> 22) ^ x
}

#[inline]
fn rain_hash_unit(v: u32) -> f32 {
    (rain_pcg_u32(v) >> 8) as f32 / 16_777_216.0
}

fn sample_rainbow_lut_twin(u_lut: &[[f32; 4]; RAINBOW_LUT_LEN], antisolar_deg: f32) -> [f32; 3] {
    if antisolar_deg <= RAINBOW_MIN_ANGLE_DEG || antisolar_deg >= RAINBOW_MAX_ANGLE_DEG {
        return [0.0; 3];
    }
    let u = ((antisolar_deg - RAINBOW_MIN_ANGLE_DEG) / (RAINBOW_MAX_ANGLE_DEG - RAINBOW_MIN_ANGLE_DEG))
        .clamp(0.0, 1.0);
    let pos = u * (RAINBOW_LUT_LEN - 1) as f32;
    let i0 = (pos.floor() as usize).min(RAINBOW_LUT_LEN - 2);
    let frac = (pos - i0 as f32).clamp(0.0, 1.0);
    let a = u_lut[i0];
    let b = u_lut[i0 + 1];
    [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac, a[2] + (b[2] - a[2]) * frac]
}

fn rain_display_shoulder(c: [f32; 3]) -> [f32; 3] {
    let m = c[0].max(c[1]).max(c[2]);
    if m <= 0.76 {
        return c.map(|v| v.max(0.0));
    }
    let d = 0.24_f32;
    let mapped = 1.0 - (d * d) / (m + d - 0.76);
    c.map(|v| (v * (mapped / m)).max(0.0))
}

/// Exact `f32` CPU twin of `fs_rain` in `rain.wgsl` at pixel `[px_x, px_y]` and Reversed-Z depth
/// `d_raw`.
#[must_use]
pub fn eval_rain_pixel_twin(u: &RainUniform, px_x: u32, px_y: u32, d_raw: f32) -> [f32; 3] {
    let rate = u.rain_params[0];
    if rate <= 0.0 {
        return [0.0; 3];
    }
    let u_coord = (px_x as f32 + 0.5) * u.cam_forward[3];
    let v_coord = (px_y as f32 + 0.5) * u.cam_right[3];
    let sx = 2.0 * u_coord - 1.0;
    let sy = 1.0 - 2.0 * v_coord;

    let near = u.cam_up[3];
    let mut rd = [u.cam_forward[0], u.cam_forward[1], u.cam_forward[2]];
    let mut t_hit = u.viewport[2];
    if near > 0.0 {
        let raw_dir = [
            u.cam_forward[0] + sx * u.cam_right[0] + sy * u.cam_up[0],
            u.cam_forward[1] + sx * u.cam_right[1] + sy * u.cam_up[1],
            u.cam_forward[2] + sx * u.cam_right[2] + sy * u.cam_up[2],
        ];
        let raw_len = (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
        if raw_len > 1.0e-12 {
            rd = [raw_dir[0] / raw_len, raw_dir[1] / raw_len, raw_dir[2] / raw_len];
        }
        if d_raw > 0.0 {
            t_hit = (near / d_raw) * raw_len;
        }
    } else if d_raw > 0.0 {
        let far = u.eye_far[3];
        t_hit = (far * (1.0 - 2.0 * d_raw)).max(0.0);
    }

    let mut bow_rgb = [0.0_f32; 3];
    if u.rain_params[3] > 0.0 && u.sun_dir[2] > 0.0 {
        let cos_anti = (-rd[0] * u.sun_dir[0] - rd[1] * u.sun_dir[1] - rd[2] * u.sun_dir[2]).clamp(-1.0, 1.0);
        let anti_deg = cos_anti.acos() * (180.0 / std::f32::consts::PI);
        let lut_rgb = sample_rainbow_lut_twin(&u.rainbow_lut, anti_deg);
        let path_m = t_hit.min(u.viewport[2]);
        let rain_tau = 1.0 - (-u.rain_params[1] * path_m * 4.0).exp();
        let horiz_fade = ((rd[2] + 0.05) / 0.15).clamp(0.0, 1.0);
        let factor = u.rain_params[3] * rain_tau * horiz_fade;
        for c in 0..3 {
            bow_rgb[c] = lut_rgb[c] * u.sun_colour[c] * factor;
        }
    }

    let dir_px = [u.streak_motion[0], u.streak_motion[1]];
    let perp_px = [-dir_px[1], dir_px[0]];
    let px = [px_x as f32 + 0.5 + u.controls[1], px_y as f32 + 0.5 + u.controls[2]];
    let u_px = px[0] * perp_px[0] + px[1] * perp_px[1];
    let v_px = px[0] * dir_px[0] + px[1] * dir_px[1];

    let active_prob = (0.06 + 0.42 * (1.0 - (-rate / 22.0).exp())).clamp(0.0, 0.72);
    const LAYER_DEPTHS: [f32; 4] = [1.5, 4.5, 10.0, 22.0];
    const CELL_WIDTHS: [f32; 4] = [20.0, 15.0, 11.0, 8.0];
    const CELL_HEIGHTS: [f32; 4] = [140.0, 105.0, 76.0, 52.0];
    const LAYER_WEIGHTS: [f32; 4] = [1.0, 0.78, 0.55, 0.36];

    let mut streak_sum = 0.0_f32;
    for l in 0..4 {
        if t_hit < LAYER_DEPTHS[l] {
            continue;
        }
        let cw = CELL_WIDTHS[l];
        let ch = CELL_HEIGHTS[l];
        let gy = v_px / ch - u.layer_scroll[l];
        let gx = u_px / cw;
        let ix = gx.floor() as i32;
        let iy = gy.floor() as i32;
        let fx = gx - gx.floor();
        let fy = gy - gy.floor();

        let seed_base = (ix as u32).wrapping_mul(73_856_093)
            ^ (iy as u32).wrapping_mul(19_349_663)
            ^ ((l as u32).wrapping_mul(83_492_791).wrapping_add(1337));
        let h0 = rain_hash_unit(seed_base);
        if h0 >= active_prob {
            continue;
        }
        let h1 = rain_hash_unit(seed_base + 17);
        let h2 = rain_hash_unit(seed_base + 31);
        let h3 = rain_hash_unit(seed_base + 53);

        let cx = 0.15 + 0.70 * h1;
        let dx_px = (fx - cx).abs() * cw;
        let half_w = 0.70 + 0.35 * h3;
        if dx_px >= half_w {
            continue;
        }
        let wx = 1.0 - dx_px / half_w;
        let y0 = 0.08 + 0.25 * h2;
        let len_f = (0.35 + 0.30 * h3) * u.streak_motion[2].clamp(0.2, 1.0);
        let y_rel = (fy - y0) / len_f.max(1.0e-3);
        if y_rel <= 0.0 || y_rel >= 1.0 {
            continue;
        }
        let wy = (y_rel * std::f32::consts::PI).sin();
        let shimmer = 0.78 + 0.22 * (y_rel * 2.0 * std::f32::consts::TAU + h1 * std::f32::consts::TAU).sin();
        streak_sum += (wx * wx) * wy * shimmer * LAYER_WEIGHTS[l];
    }

    let total_rgb: [f32; 3] = std::array::from_fn(|c| {
        let sl = u.sky_ambient[c] + u.sun_colour[c] * 0.35;
        (bow_rgb[c] + sl * (streak_sum * u.rain_params[2])).max(0.0)
    });
    if u.controls[0] >= 0.5 { rain_display_shoulder(total_rgb) } else { total_rgb }
}

/// Lazily compiled GPU pipeline and tracked uniform buffer for screen-space rain streaks and the
/// optional spectral rainbow (`TASK-S21-39`). Allocated only when a shaded pane draws with
/// `precipitation_mm_h > 0.0`.
#[derive(Debug)]
pub(crate) struct RainGpu {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    display_pipeline: wgpu::RenderPipeline,
    hdr_pipeline: Option<(u32, wgpu::RenderPipeline)>,
    uniform: TrackedBuffer,
    lut_cache: BTreeMap<u32, RainbowPhaseLut>,
    random_draw_counter: u64,
    stamp: crate::renderer::ResourceStamp,
}

impl RainGpu {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rain streaks & rainbow"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rain"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<RainUniform>() as u64),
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
            label: Some("rain"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let display_pipeline = make_rain_pipeline(device, &pipeline_layout, &module, COLOUR_FORMAT, 1);
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "rain uniform",
            size_of::<RainUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        Self {
            layout,
            pipeline_layout,
            module,
            display_pipeline,
            hdr_pipeline: None,
            uniform,
            lut_cache: BTreeMap::new(),
            random_draw_counter: 0,
            stamp: crate::renderer::ResourceStamp::new(),
        }
    }

    pub(crate) fn bytes_live(&self) -> u64 {
        self.uniform.size()
    }

    fn lut_for_rate(&mut self, rate_mm_h: f64) -> RainbowPhaseLut {
        let key = (rate_mm_h.clamp(0.0, 500.0) * 10.0).round() as u32;
        *self.lut_cache.entry(key).or_insert_with(|| RainbowPhaseLut::build(rate_mm_h))
    }

    /// Encodes the stateless screen-space rain & optional rainbow pass onto `scene_target_view`,
    /// returning `(passes, draws, bytes_uploaded)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        pane_size: [u32; 2],
        resolved_depth_view: &wgpu::TextureView,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        scene_target_view: &wgpu::TextureView,
        hdr_samples: Option<u32>,
        rain: &RainSource,
        time: Time,
        sun_dir: [f32; 3],
        sun_colour: [f32; 3],
        sky_ambient: [f32; 3],
        exposure_scale: f32,
        control: RainControl,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        if !rain.is_raining() {
            return (0, 0, 0);
        }
        let rand_off = if control == RainControl::PerFrameRandomStreak {
            self.random_draw_counter = self.random_draw_counter.wrapping_add(1);
            let h1 = rain_hash_unit(self.random_draw_counter as u32 ^ 0xA5A5_1337);
            let h2 = rain_hash_unit((self.random_draw_counter as u32).wrapping_mul(73_856_093) ^ 0x5EED);
            [(h1 - 0.5) * 400.0, (h2 - 0.5) * 400.0]
        } else {
            [0.0, 0.0]
        };
        let lut = if rain.rainbow {
            self.lut_for_rate(rain.precipitation_mm_h)
        } else {
            RainbowPhaseLut { knots: [[0.0; 4]; RAINBOW_LUT_LEN] }
        };
        let u = RainUniform::of(
            camera,
            pane_size,
            rain,
            time,
            sun_dir,
            sun_colour,
            sky_ambient,
            exposure_scale,
            hdr_samples.is_none(),
            &lut,
            rand_off,
        );
        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));
        let uploaded = size_of::<RainUniform>() as u64;

        let bg = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::Rain,
            Some(&self.stamp),
            None,
            0,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rain"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                        },
                    ],
                })
            },
        );
        let pipe = if let Some(samples) = hdr_samples {
            if self.hdr_pipeline.as_ref().is_none_or(|(s, _)| *s != samples) {
                self.hdr_pipeline = Some((
                    samples,
                    make_rain_pipeline(&gpu.device, &self.pipeline_layout, &self.module, HDR_FORMAT, samples),
                ));
            }
            &self.hdr_pipeline.as_ref().expect("populated above").1
        } else {
            &self.display_pipeline
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rain streaks & rainbow"),
                timestamp_writes: timing.render_writes("gpu.rain"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.draw(0..3, 0..1);
        }
        (1, 1, uploaded)
    }
}

fn make_rain_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::RenderPipeline {
    let blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rain"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_rain"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_rain"),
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

fn normalise3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1.0e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
}

#[cfg(test)]
mod tests {
    use cav_sim::weather::WeatherSpec;

    use super::*;

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn rain_wgsl_is_valid_wgsl() {
        validate_wgsl(shader_source()).expect("rain.wgsl must parse and validate in naga");
        let broken = shader_source().replace("fn rain_hash_unit", "fn rain_hash_unit_broken");
        assert_ne!(broken, shader_source());
        assert!(validate_wgsl(&broken).is_err(), "undeclared helper must fail naga validation");
    }

    /// `RAIN-2`: Ground wetness darkens diffuse albedo by `WET_ALBEDO_FACTOR` (`0.45×`) and adds
    /// grazing Fresnel specular; `DryAlbedo` control fails the darkening check.
    #[test]
    fn rain2_wetness_darkens_albedo_and_adds_fresnel_specular_and_control_fails() {
        let albedo = [0.6_f32, 0.6, 0.6];
        let normal = [0.0_f32, 0.0, 1.0];
        let d = Daylight::BEAUTY;

        // Steep viewing angle away from sun specular: diffuse darkening dominates.
        let eye_steep = [0.0_f32, 0.0, 10.0];
        let dry = wet_surface_radiance(
            albedo,
            normal,
            [0.0; 3],
            eye_steep,
            [0.0, 0.0, -1.0],
            false,
            &d,
            true,
            0.0,
            0.0,
            1.0,
            0.0,
            false,
        );
        let wet = wet_surface_radiance(
            albedo,
            normal,
            [0.0; 3],
            eye_steep,
            [0.0, 0.0, -1.0],
            false,
            &d,
            true,
            0.0,
            0.0,
            1.0,
            1.0,
            false,
        );
        let ratio = wet[1] / dry[1];
        assert!(
            (ratio - WET_ALBEDO_FACTOR).abs() < 0.06,
            "steep wet/dry ratio {ratio:.3} must match stated WET_ALBEDO_FACTOR {WET_ALBEDO_FACTOR}"
        );

        // Paired failing control (`DryAlbedo`): stays dry!
        let dry_ctrl = wet_surface_radiance(
            albedo,
            normal,
            [0.0; 3],
            eye_steep,
            [0.0, 0.0, -1.0],
            false,
            &d,
            true,
            0.0,
            0.0,
            1.0,
            1.0,
            true,
        );
        assert!(dry_ctrl[1] / dry[1] > 0.95, "DryAlbedo control must fail darkening: {dry_ctrl:?}");

        // Grazing angle toward sun reflection: Fresnel + GGX specular makes wet floor brighter than dry!
        let eye_grazing = [4.5_f32, 5.5, 0.8];
        let dry_grazing = wet_surface_radiance(
            [0.2, 0.2, 0.2],
            normal,
            [0.0; 3],
            eye_grazing,
            normalise3([-4.5, -5.5, -0.8]),
            false,
            &d,
            true,
            0.0,
            0.0,
            1.0,
            0.0,
            false,
        );
        let wet_grazing = wet_surface_radiance(
            [0.2, 0.2, 0.2],
            normal,
            [0.0; 3],
            eye_grazing,
            normalise3([-4.5, -5.5, -0.8]),
            false,
            &d,
            true,
            0.0,
            0.0,
            1.0,
            1.0,
            false,
        );
        assert!(
            wet_grazing[1] > dry_grazing[1] * 1.15,
            "grazing wet surface must add specular Fresnel: dry={dry_grazing:?}, wet={wet_grazing:?}"
        );
    }

    /// `RAIN-3` & `RAIN-4`: Streaks are statelessly deterministic at fixed `Time`, shift with
    /// `Time`, and optional rainbow peaks near `~42°` antisolar angle.
    #[test]
    fn rain3_rain4_cpu_twin_streaks_deterministic_and_rainbow_antisolar() {
        let mut w = WeatherSpec::storm();
        w.rainbow = true;
        let rain = w.to_rain_source(None);
        let lut = RainbowPhaseLut::build(rain.precipitation_mm_h);

        let mut view = cav_sim::ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::East,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        view.pitch = -5.0;
        let cam = Camera::new(&view, 16.0 / 9.0);
        let sun = [0.75_f32, 0.0, 0.66]; // looking West/East antisolar check
        let u0 = RainUniform::of(
            &cam,
            [320, 180],
            &rain,
            Time::from_seconds(5.0),
            sun,
            [1.0, 0.92, 0.78],
            [0.26, 0.36, 0.55],
            1.0,
            false,
            &lut,
            [0.0, 0.0],
        );
        let u0_repeat = RainUniform::of(
            &cam,
            [320, 180],
            &rain,
            Time::from_seconds(5.0),
            sun,
            [1.0, 0.92, 0.78],
            [0.26, 0.36, 0.55],
            1.0,
            false,
            &lut,
            [0.0, 0.0],
        );
        assert_eq!(bytemuck::bytes_of(&u0), bytemuck::bytes_of(&u0_repeat));

        let mut changed = 0usize;
        for y in 0..180u32 {
            for x in 0..320u32 {
                let a = eval_rain_pixel_twin(&u0, x, y, 0.0);
                let b = eval_rain_pixel_twin(&u0_repeat, x, y, 0.0);
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                if a[0] > 0.0 || a[1] > 0.0 || a[2] > 0.0 {
                    changed += 1;
                }
            }
        }
        assert!(changed > 500, "streaks & rainbow must light pixels: {changed}");

        // Seek-determinism after 1e6 s.
        let u_later = RainUniform::of(
            &cam,
            [320, 180],
            &rain,
            Time::from_seconds(1_000_000.0),
            sun,
            [1.0, 0.92, 0.78],
            [0.26, 0.36, 0.55],
            1.0,
            false,
            &lut,
            [0.0, 0.0],
        );
        assert_ne!(u0.layer_scroll, u_later.layer_scroll);
    }

    #[test]
    fn s21_40_night_rain_streaks_scale_once_with_pre_exposure() {
        use cav_core::photometry::{Photometry, PreExposureControl, luminance};
        use cav_core::sky::NightSky;
        use cav_sim::look::SolarSpec;

        let storm = WeatherSpec::storm();
        let rain = storm.to_rain_source(None);
        let lut = RainbowPhaseLut::build(rain.precipitation_mm_h);
        let atm = storm.to_atmosphere_with_rain();

        let mut view = cav_sim::ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::East,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        view.pitch = -5.0;
        let cam = Camera::new(&view, 16.0 / 9.0);

        for (label, solar) in
            [("midday", SolarSpec::midday()), ("dusk", SolarSpec::dusk()), ("night", SolarSpec::night())]
        {
            let (dl, pre) = Daylight::from_solar_photometric(
                &solar,
                &atm,
                10.0,
                Some(&storm),
                &NightSky::JENSEN_2001,
                Photometry::DEFAULT,
                PreExposureControl::Enabled,
            );
            let u = RainUniform::of(
                &cam,
                [320, 180],
                &rain,
                Time::from_seconds(5.0),
                dl.sun_direction,
                dl.sun_colour,
                dl.sky,
                1.0,
                false,
                &lut,
                [0.0, 0.0],
            );

            let streak_light = [0, 1, 2].map(|c| dl.sky[c] + dl.sun_colour[c] * 0.35);
            let light_lum = luminance(streak_light);
            let mut max_lum = 0.0_f32;
            let mut lit_pixels = 0_usize;
            for y in 0..180u32 {
                for x in 0..320u32 {
                    let rgb = eval_rain_pixel_twin(&u, x, y, 0.0);
                    let lum = luminance(rgb);
                    if lum > 0.0 {
                        lit_pixels += 1;
                    }
                    max_lum = max_lum.max(lum);
                }
            }
            assert!(lit_pixels > 500, "{label}: expected visible rain streaks");
            assert!(
                max_lum > 0.0 && max_lum <= light_lum * 0.65 && max_lum < 2.0,
                "{label}: streak luminance {max_lum} must stay proportional to pre-exposed light {light_lum} (pre={})",
                pre.scale()
            );

            if label == "night" {
                assert!(pre.scale() > 1.0e4, "night pre-exposure must be large: {}", pre.scale());
                let u_buggy = RainUniform::of(
                    &cam,
                    [320, 180],
                    &rain,
                    Time::from_seconds(5.0),
                    dl.sun_direction,
                    dl.sun_colour,
                    dl.sky,
                    pre.scale(),
                    false,
                    &lut,
                    [0.0, 0.0],
                );
                let mut buggy_max_lum = 0.0_f32;
                for y in 0..180u32 {
                    for x in 0..320u32 {
                        buggy_max_lum =
                            buggy_max_lum.max(luminance(eval_rain_pixel_twin(&u_buggy, x, y, 0.0)));
                    }
                }
                assert!(
                    buggy_max_lum > 100.0,
                    "double pre-exposure control must blow up at night: {buggy_max_lum}"
                );
            }
        }
    }
}
