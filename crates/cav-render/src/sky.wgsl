// Cavendish S21 / TASK-S21-04: the beauty look's sky dome pass (`docs/research/voxel-lighting.md`
// §6, `docs/research/atmosphere.md` §2.1, §4, §8.5, §10).
//
// Drawn at the end of the multisampled `scene` render pass as a fullscreen triangle at Reversed-Z
// `ndc_z = 0.0` with `CompareFunction::Equal` and `depth_write_enabled = false`, so hardware
// Early-Z shades only uncovered background MSAA samples (`depth == 0.0`) while preserving 4x-MSAA
// foreground silhouettes and leaving `resolved_depth` untouched.
//
// Supports both:
//   - `mode == 0` (`SkyMode::Atmosphere`, default): bilinear `textureLoad` fetch from Hillaire
//     (2020)'s `200 x 100` `rgba32float` `SkyViewLut` (`Float { filterable: false }`, core WebGPU
//     without `float32-filterable`), scaled by `pi` from `L / E_sun` (`sr^-1`) into the beauty
//     look's photometric unit whites (`1.0 = E_sun / pi`);
//   - `mode == 1` (`SkyMode::Analytic`): smooth Rayleigh zenith-to-horizon gradient plus warm
//     azimuthal and circumsolar forward glow in unit whites, evaluated with elementary arithmetic
//     only (no `pow`), matching `sky.rs` to floating-point rounding.
//
// When `daylight` is on (`sky.analytic_glow.w >= 0.5`), linear radiance passes through the shared
// Khronos PBR Neutral curve (`daylight.rs`, `tone`) before `Rgba8UnormSrgb` encoding.

const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;
const FRAC_PI_2: f32 = 1.57079632679489661923;

const SKY_W: u32 = 200u;
const SKY_H: u32 = 100u;
const SKY_DOME_ROW_45: i32 = 85;
const SKY_HORIZ_BLEND: f32 = 0.06;

const TONE_KNEE: f32 = 0.76;
const TONE_OFFSET: f32 = 0.04;
const TONE_DARK: f32 = 0.08;
const TONE_DESATURATION: f32 = 0.15;

struct SkyUniform {
    // [cam_forward.x, cam_forward.y, cam_forward.z, inv_width]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.x, cam_right_scaled.y, cam_right_scaled.z, inv_height]
    cam_right: vec4<f32>,
    // [cam_up_scaled.x, cam_up_scaled.y, cam_up_scaled.z, lat_horiz]
    cam_up: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, lut_radiance_scale]
    sun_scale: vec4<f32>,
    // [zenith.r, zenith.g, zenith.b, exposure_scale]
    analytic_zenith: vec4<f32>,
    // [horizon.r, horizon.g, horizon.b, mode (0 = Atmosphere, 1 = Analytic)]
    analytic_horizon: vec4<f32>,
    // [solar_glow.r, solar_glow.g, solar_glow.b, tone_map (1 = Khronos PBR Neutral)]
    analytic_glow: vec4<f32>,
    // [ground.r, ground.g, ground.b, fault (1 = negate horizontal ray offset)]
    analytic_ground: vec4<f32>,
    // [ground_albedo.r, ground_albedo.g, ground_albedo.b, 0.0]
    atmo_ground_albedo: vec4<f32>,
    // [t_sun_ground * max(mu_s, 0) / pi (rgb), 0.0]
    atmo_direct_over_pi: vec4<f32>,
    // [ext_sea_level (rgb, 1/m), 0.0]
    atmo_ext_ground: vec4<f32>,
    // [r0 (m), dg0 (m^2), sin_horiz, ground_bounce (1 = lit ground bounce, 0 = raw air chord)]
    atmo_horizon: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky: SkyUniform;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;

@vertex
fn vs_sky(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

// Khronos PBR Neutral tone curve (`daylight.rs`, `tone`).
fn sky_tone(colour: vec3<f32>) -> vec3<f32> {
    let darkest = min(colour.r, min(colour.g, colour.b));
    var offset = TONE_OFFSET;
    if darkest < TONE_DARK {
        offset = darkest - 6.25 * darkest * darkest;
    }
    let c = colour - vec3<f32>(offset);
    let peak = max(c.r, max(c.g, c.b));
    if peak < TONE_KNEE {
        return c;
    }
    let d = 1.0 - TONE_KNEE;
    let new_peak = 1.0 - d * d / (peak + d - TONE_KNEE);
    let scaled = c * (new_peak / peak);
    let g = 1.0 - 1.0 / (TONE_DESATURATION * (peak - new_peak) + 1.0);
    return mix(scaled, vec3<f32>(new_peak), g);
}

// Exact `f32` twin of `cav_core::atmosphere::SkyViewLut::sample` scaled into unit whites.
fn sample_sky_view_lut(dir: vec3<f32>) -> vec3<f32> {
    let lat = asin(clamp(dir.z, -1.0, 1.0));
    let lat_horiz = sky.cam_up.w;
    let half_h = SKY_H / 2u;
    var py = 0.0;
    var j0 = 0u;
    if lat < lat_horiz {
        let denom = max(FRAC_PI_2 + lat_horiz, 1.0e-6);
        let s = sqrt(clamp((lat_horiz - lat) / denom, 0.0, 1.0));
        py = (1.0 - s) * f32(half_h - 1u);
        j0 = min(u32(floor(py)), half_h - 2u);
    } else {
        let denom = max(FRAC_PI_2 - lat_horiz, 1.0e-6);
        let s = sqrt(clamp((lat - lat_horiz) / denom, 0.0, 1.0));
        py = f32(half_h) + s * f32(half_h - 1u);
        j0 = clamp(u32(floor(py)), half_h, SKY_H - 2u);
    }
    let fy = clamp(py - f32(j0), 0.0, 1.0);

    var az = 0.0;
    if (dir.x * dir.x + dir.y * dir.y) > 1.0e-20 {
        az = atan2(dir.x, dir.y);
        if az < 0.0 {
            az = az + TAU;
        }
    }
    let u = clamp(az / TAU, 0.0, 1.0);
    let px = u * f32(SKY_W - 1u);
    let i0 = min(u32(floor(px)), SKY_W - 2u);
    let fx = clamp(px - f32(i0), 0.0, 1.0);

    let c00 = textureLoad(sky_view_lut, vec2<i32>(i32(i0), i32(j0)), 0).xyz;
    let c10 = textureLoad(sky_view_lut, vec2<i32>(i32(i0 + 1u), i32(j0)), 0).xyz;
    let c01 = textureLoad(sky_view_lut, vec2<i32>(i32(i0), i32(j0 + 1u)), 0).xyz;
    let c11 = textureLoad(sky_view_lut, vec2<i32>(i32(i0 + 1u), i32(j0 + 1u)), 0).xyz;
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bot = c01 * (1.0 - fx) + c11 * fx;
    var raw_sr = top * (1.0 - fy) + bot * fy;

    if lat < lat_horiz && sky.atmo_horizon.w >= 0.5 {
        // Finite `Patch` worlds (`town`, `town-colour`, `thin3d`) leave uncovered background
        // samples (`depth == 0.0`) below the geometric horizon (`lat < lat_horiz`). Add the
        // planet's sunlit + skylit Lambertian ground bounce attenuated along the ground chord and
        // blended smoothly from the above-horizon sky at `lat_horiz` (`TASK-S21-29`).
        let h0_tex = textureLoad(sky_view_lut, vec2<i32>(i32(i0), i32(half_h)), 0).xyz;
        let h1_tex = textureLoad(sky_view_lut, vec2<i32>(i32(i0 + 1u), i32(half_h)), 0).xyz;
        let horiz_sr = h0_tex * (1.0 - fx) + h1_tex * fx;

        let d0 = textureLoad(sky_view_lut, vec2<i32>(0, SKY_DOME_ROW_45), 0).xyz;
        let d1 = textureLoad(sky_view_lut, vec2<i32>(50, SKY_DOME_ROW_45), 0).xyz;
        let d2 = textureLoad(sky_view_lut, vec2<i32>(100, SKY_DOME_ROW_45), 0).xyz;
        let d3 = textureLoad(sky_view_lut, vec2<i32>(150, SKY_DOME_ROW_45), 0).xyz;
        let mean_sky_sr = (d0 + d1 + d2 + d3) * 0.25;

        let ground_lit_sr = sky.atmo_ground_albedo.xyz * (sky.atmo_direct_over_pi.xyz + mean_sky_sr);
        let r0 = sky.atmo_horizon.x;
        let dg0 = sky.atmo_horizon.y;
        let rmu = r0 * dir.z;
        let disc = max(rmu * rmu - dg0, 0.0);
        let d_chord = dg0 / max(-rmu + sqrt(disc), 1.0e-6);
        let t_chord = exp(-sky.atmo_ext_ground.xyz * d_chord);
        let chord_sr = raw_sr + t_chord * ground_lit_sr;

        let down = max(sky.atmo_horizon.z - dir.z, 0.0);
        let d2_down = down * down;
        let w_ground = d2_down / (d2_down + SKY_HORIZ_BLEND * SKY_HORIZ_BLEND);
        raw_sr = horiz_sr * (1.0 - w_ground) + chord_sr * w_ground;
    }

    return max(raw_sr, vec3<f32>(0.0)) * sky.sun_scale.w;
}

// Smooth Rayleigh zenith-to-horizon gradient plus azimuthal and circumsolar solar glow in unit whites.
fn sample_analytic_sky(dir: vec3<f32>) -> vec3<f32> {
    let sun = sky.sun_scale.xyz;
    let mu_s = sun.z;
    let day_t = clamp((mu_s + 0.12) / 0.42, 0.0, 1.0);
    let day_s = day_t * day_t * (3.0 - 2.0 * day_t);
    let twilight = clamp(1.0 - abs(mu_s) / 0.35, 0.0, 1.0) * day_s;

    let up = max(dir.z, 0.0);
    let down = max(-dir.z, 0.0);
    let h = 1.0 - up;
    let h3 = h * h * h;

    let cos_theta = clamp(dot(dir, sun), -1.0, 1.0);
    let forward_cos = clamp(0.5 + 0.5 * cos_theta, 0.0, 1.0);
    let mie = max(cos_theta, 0.0);
    let m2 = mie * mie;
    let m4 = m2 * m2;
    let m8 = m4 * m4;
    let horiz_band = 1.0 / (1.0 + 6.0 * dir.z * dir.z);

    let az_mod = 0.92 + 0.16 * forward_cos;
    let dome = mix(sky.analytic_zenith.xyz, sky.analytic_horizon.xyz, h3) * az_mod;
    let glow_weight = 0.18 * forward_cos * horiz_band + 0.45 * m8 * (0.35 + 0.65 * horiz_band);
    let sunset_tint = vec3<f32>(0.30, 0.12, 0.0) * (twilight * forward_cos * horiz_band);
    let upper = dome + sky.analytic_glow.xyz * glow_weight + sunset_tint;

    let ground_t = down / (down + 0.18);
    let night_floor = vec3<f32>(0.0004, 0.0006, 0.0012);
    let lit = mix(upper, sky.analytic_ground.xyz, ground_t) * day_s + night_floor * (1.0 - day_s);
    return max(lit, vec3<f32>(0.0)) * sky.analytic_zenith.w;
}

@fragment
fn fs_sky(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let u = frag_pos.x * sky.cam_forward.w;
    let v = frag_pos.y * sky.cam_right.w;
    var sx = 2.0 * u - 1.0;
    if sky.analytic_ground.w >= 0.5 {
        sx = -sx;
    }
    let sy = 1.0 - 2.0 * v;
    let raw_dir = sky.cam_forward.xyz + sx * sky.cam_right.xyz + sy * sky.cam_up.xyz;
    let raw_len = length(raw_dir);
    var dir = vec3<f32>(0.0, 0.0, 1.0);
    if raw_len > 1.0e-12 {
        dir = raw_dir / raw_len;
    }

    var linear = vec3<f32>(0.0);
    if sky.analytic_horizon.w < 0.5 {
        linear = sample_sky_view_lut(dir);
    } else {
        linear = sample_analytic_sky(dir);
    }
    var out = linear;
    if sky.analytic_glow.w >= 0.5 {
        out = sky_tone(linear);
    }
    return vec4<f32>(max(out, vec3<f32>(0.0)), 1.0);
}
