// Cavendish S21 / TASK-S21-04 & TASK-S21-30: the beauty look's sky dome and analytic Sun & Moon
// discs (`docs/research/voxel-lighting.md` §6, `docs/research/atmosphere.md` §§2.1, 4, 5.1, 5.2, 8.5, 10).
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
//     look's photometric unit whites (`1.0 = E_sun / pi`), plus analytic Sun and Moon discs dimmed
//     by `TransmittanceLut` (`256 x 64` `rgba32float`).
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
const SKY_HEIGHT_FOG_DISTANCE_M: f32 = 50000.0;
const TRANS_W: u32 = 256u;
const TRANS_H: u32 = 64u;
const LIMB_N: u32 = 65u;
const HARD_SWITCH_MINUS_18_SIN: f32 = -0.309017;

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
    // [solar_glow.r, solar_glow.g, solar_glow.b, tone_map (0 = raw, 1 = in-shader Khronos PBR Neutral, 2 = HDR route pre-tone linear)]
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
    // [top_r^2 (m^2), x_r, d_min (m), d_max (m)]
    atmo_trans: vec4<f32>,
    // [sun_tan_r, sun_uniform_rad, sun_disc_on (0/1), limb_on (0/1)]
    sun_disc_params: vec4<f32>,
    // [splat_mode_active (0/1), raster_only (0/1), hdr_linear (0/1), no_transmittance (0/1)]
    disc_controls: vec4<f32>,
    // [moon_dir.x, moon_dir.y, moon_dir.z, moon_tan_r]
    moon_dir_tan: vec4<f32>,
    // [moon_on (0/1), hapke_b_times_s, earth_term, sphere_mean_factor]
    moon_phase: vec4<f32>,
    // [full_toa_r, full_toa_g, full_toa_b, 0.0]
    moon_full_toa: vec4<f32>,
    // [threshold_px, glare_scale, framebuffer_cap, sun_angular_radius_rad]
    disc_splat_params: vec4<f32>,
    // [moon_angular_radius_rad, moon_light_on (0/1), night_ground_mean_uw, 0.0]
    disc_splat_extra: vec4<f32>,
    // [airglow_uw, broadband_uw, van_rhijn_ratio_sq, handover_hard_switch_minus18 (0/1)]
    night_sky: vec4<f32>,
    // Precomputed Sun disc tangent basis u/v axes (xyz, 0.0).
    sun_u: vec4<f32>,
    sun_v: vec4<f32>,
    // Precomputed Moon disc tangent basis u/v axes (xyz, 0.0).
    moon_u: vec4<f32>,
    moon_v: vec4<f32>,
    // 65 Neckel-Labs P5 limb-darkening knots at mu = i / 64 across [0, 1] ([R, G, B, 0]).
    limb_table: array<vec4<f32>, 65>,
    // [sigma0 (1/m), base_altitude_m, inv_scale_height (1/m), max_opacity]
    height_fog0: vec4<f32>,
    // [eye_world_z (m), sun_inscatter (0..1), anisotropy_g (0..0.85), is_ortho (0/1)]
    height_fog1: vec4<f32>,
    // [amb.r, amb.g, amb.b, 0.0]
    height_fog_ambient: vec4<f32>,
    // [sun.r, sun.g, sun.b, ortho_right_z_half_w]
    height_fog_sun: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, ortho_up_z_half_h]
    height_fog_sun_dir: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky: SkyUniform;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;

@vertex
fn vs_sky(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn sky_raw_ray(frag_xy: vec2<f32>) -> vec3<f32> {
    let u = frag_xy.x * sky.cam_forward.w;
    let v = frag_xy.y * sky.cam_right.w;
    var sx = 2.0 * u - 1.0;
    if sky.analytic_ground.w >= 0.5 {
        sx = -sx;
    }
    let sy = 1.0 - 2.0 * v;
    return sky.cam_forward.xyz + sx * sky.cam_right.xyz + sy * sky.cam_up.xyz;
}

fn sky_raw_dir_norm(frag_xy: vec2<f32>) -> vec3<f32> {
    let raw_dir = sky_raw_ray(frag_xy);
    let raw_len = length(raw_dir);
    if raw_len > 1.0e-12 {
        return raw_dir / raw_len;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn eval_night_sky_at_mu(mu: f32, night_on: f32) -> vec3<f32> {
    let ag = sky.night_sky.x;
    let bb = sky.night_sky.y;
    if night_on < 0.5 || (ag <= 0.0 && bb <= 0.0) {
        return vec3<f32>(0.0);
    }
    let sin2 = max(1.0 - mu * mu, 0.0);
    let vr = 1.0 / sqrt(max(1.0 - sky.night_sky.z * sin2, 1.0e-4));
    let toa_uw = ag * vr + bb;
    let t_rgb = sample_transmittance_lut_raw(mu);
    return t_rgb * (toa_uw * sky.analytic_zenith.w);
}

// Exact `f32` twin of `cav_core::atmosphere::SkyViewLut::sample` scaled into unit whites plus
// transmitted night-sky emission when a ray exits the atmosphere (`TASK-S21-31`).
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

    var scatter_scale = sky.sun_scale.w;
    var night_on = 1.0;
    if sky.night_sky.w >= 0.5 {
        if sky.sun_scale.z > HARD_SWITCH_MINUS_18_SIN {
            night_on = 0.0;
        } else {
            scatter_scale = 0.0;
        }
    }

    var sky_uw = max(raw_sr, vec3<f32>(0.0)) * scatter_scale;
    if lat >= lat_horiz {
        let mu_exit = max(dir.z, sky.atmo_horizon.z);
        sky_uw = sky_uw + eval_night_sky_at_mu(mu_exit, night_on)
            + sample_transmittance_lut_raw(mu_exit) * sample_milky_way_raw(dir) * night_on;
    } else if sky.atmo_horizon.w >= 0.5 {
        // Finite `Patch` worlds (`town`, `town-colour`, `thin3d`) leave uncovered background
        // samples (`depth == 0.0`) below the geometric horizon (`lat < lat_horiz`). Add the
        // planet's sunlit + skylit Lambertian ground bounce attenuated along the ground chord and
        // blended smoothly from the above-horizon sky at `lat_horiz` (`TASK-S21-29`).
        let h0_tex = textureLoad(sky_view_lut, vec2<i32>(i32(i0), i32(half_h)), 0).xyz;
        let h1_tex = textureLoad(sky_view_lut, vec2<i32>(i32(i0 + 1u), i32(half_h)), 0).xyz;
        let horiz_sr = max(h0_tex * (1.0 - fx) + h1_tex * fx, vec3<f32>(0.0));
        let horiz_uw = horiz_sr * scatter_scale + eval_night_sky_at_mu(sky.atmo_horizon.z, night_on);

        let d0 = textureLoad(sky_view_lut, vec2<i32>(0, SKY_DOME_ROW_45), 0).xyz;
        let d1 = textureLoad(sky_view_lut, vec2<i32>(50, SKY_DOME_ROW_45), 0).xyz;
        let d2 = textureLoad(sky_view_lut, vec2<i32>(100, SKY_DOME_ROW_45), 0).xyz;
        let d3 = textureLoad(sky_view_lut, vec2<i32>(150, SKY_DOME_ROW_45), 0).xyz;
        let mean_sky_sr = max((d0 + d1 + d2 + d3) * 0.25, vec3<f32>(0.0));

        let night_gnd_uw = sky.disc_splat_extra.z * sky.analytic_zenith.w * night_on;
        let ground_lit_uw = sky.atmo_ground_albedo.xyz
            * ((sky.atmo_direct_over_pi.xyz + mean_sky_sr) * scatter_scale + vec3<f32>(night_gnd_uw));
        let r0 = sky.atmo_horizon.x;
        let dg0 = sky.atmo_horizon.y;
        let rmu = r0 * dir.z;
        let disc = max(rmu * rmu - dg0, 0.0);
        let d_chord = dg0 / max(-rmu + sqrt(disc), 1.0e-6);
        let t_chord = exp(-sky.atmo_ext_ground.xyz * d_chord);
        let chord_uw = sky_uw + t_chord * ground_lit_uw;

        let down = max(sky.atmo_horizon.z - dir.z, 0.0);
        let d2_down = down * down;
        let w_ground = d2_down / (d2_down + SKY_HORIZ_BLEND * SKY_HORIZ_BLEND);
        sky_uw = horiz_uw * (1.0 - w_ground) + chord_uw * w_ground;
    }

    return max(sky_uw, vec3<f32>(0.0));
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

fn sample_sky_only(dir: vec3<f32>) -> vec3<f32> {
    if sky.analytic_horizon.w < 0.5 {
        return sample_sky_view_lut(dir);
    }
    var rgb = sample_analytic_sky(dir);
    if dir.z >= sky.atmo_horizon.z {
        rgb = rgb + sample_milky_way_raw(dir);
    }
    return rgb;
}

// Exact `f32` twin of `cav_core::atmosphere::TransmittanceLut::sample_with`.
fn sample_transmittance_lut_raw(mu: f32) -> vec3<f32> {
    if sky.analytic_horizon.w >= 0.5 {
        return vec3<f32>(1.0);
    }
    if mu < sky.atmo_horizon.z {
        return vec3<f32>(0.0);
    }
    let r0 = sky.atmo_horizon.x;
    let disc = max(r0 * r0 * (mu * mu - 1.0) + sky.atmo_trans.x, 0.0);
    let d = max(-r0 * mu + sqrt(disc), 0.0);
    let x_mu = clamp((d - sky.atmo_trans.z) / max(sky.atmo_trans.w - sky.atmo_trans.z, 1.0e-6), 0.0, 1.0);
    let x_r = clamp(sky.atmo_trans.y, 0.0, 1.0);
    let px = x_mu * f32(TRANS_W - 1u);
    let py = x_r * f32(TRANS_H - 1u);
    let i0 = min(u32(floor(px)), TRANS_W - 2u);
    let j0 = min(u32(floor(py)), TRANS_H - 2u);
    let fx = clamp(px - f32(i0), 0.0, 1.0);
    let fy = clamp(py - f32(j0), 0.0, 1.0);
    let c00 = textureLoad(transmittance_lut, vec2<i32>(i32(i0), i32(j0)), 0).xyz;
    let c10 = textureLoad(transmittance_lut, vec2<i32>(i32(i0 + 1u), i32(j0)), 0).xyz;
    let c01 = textureLoad(transmittance_lut, vec2<i32>(i32(i0), i32(j0 + 1u)), 0).xyz;
    let c11 = textureLoad(transmittance_lut, vec2<i32>(i32(i0 + 1u), i32(j0 + 1u)), 0).xyz;
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bot = c01 * (1.0 - fx) + c11 * fx;
    return max(top * (1.0 - fy) + bot * fy, vec3<f32>(0.0));
}

fn sample_transmittance_lut(mu: f32) -> vec3<f32> {
    if sky.disc_controls.w >= 0.5 {
        return vec3<f32>(1.0);
    }
    return sample_transmittance_lut_raw(mu);
}

fn disc_tangent_basis(centre_dir: vec3<f32>) -> mat3x3<f32> {
    var hint = vec3<f32>(0.0, 0.0, 1.0);
    if abs(centre_dir.z) > 0.99 {
        hint = vec3<f32>(1.0, 0.0, 0.0);
    }
    let u = normalize(cross(hint, centre_dir));
    let v = cross(centre_dir, u);
    return mat3x3<f32>(u, v, centre_dir);
}

fn tri_or_arc_moments(p: vec2<f32>, q: vec2<f32>, inside: bool) -> vec3<f32> {
    let cross_v = p.x * q.y - p.y * q.x;
    if inside {
        return vec3<f32>(
            0.5 * cross_v,
            (p.x + q.x) * cross_v / 6.0,
            (p.y + q.y) * cross_v / 6.0,
        );
    }
    let da = 0.5 * atan2(cross_v, dot(p, q));
    let p_hat = p / sqrt(max(dot(p, p), 1.0e-20));
    let q_hat = q / sqrt(max(dot(q, q), 1.0e-20));
    return vec3<f32>(da, (q_hat.y - p_hat.y) / 3.0, (p_hat.x - q_hat.x) / 3.0);
}

fn unit_circle_edge_moments(a: vec2<f32>, b: vec2<f32>) -> vec3<f32> {
    let d = b - a;
    let qa = dot(d, d);
    if qa <= 1.0e-20 {
        return vec3<f32>(0.0);
    }
    let inv_qa = 1.0 / qa;
    let t_mid = -dot(a, d) * inv_qa;
    let m = a + d * t_mid;
    let h2 = 1.0 - dot(m, m);
    if h2 <= 0.0 {
        return tri_or_arc_moments(a, b, false);
    }
    let t_half = sqrt(h2 * inv_qa);
    let t_lo = t_mid - t_half;
    let t_hi = t_mid + t_half;
    if t_hi <= 0.0 || t_lo >= 1.0 {
        return tri_or_arc_moments(a, b, false);
    }
    if t_lo <= 0.0 && t_hi >= 1.0 {
        return tri_or_arc_moments(a, b, true);
    }
    let u0 = max(t_lo, 0.0);
    let u1 = min(t_hi, 1.0);
    let p0 = a + d * u0;
    let p1 = a + d * u1;
    var moments = vec3<f32>(0.0);
    if u0 > 0.0 {
        moments = moments + tri_or_arc_moments(a, p0, false);
    }
    if u1 > u0 {
        moments = moments + tri_or_arc_moments(p0, p1, true);
    }
    if u1 < 1.0 {
        moments = moments + tri_or_arc_moments(p1, b, false);
    }
    return moments;
}

struct DiscPixelSample {
    cov: f32,
    q_ov: vec2<f32>,
    h_px: f32,
};

// Returns analytic coverage, exact 2-D overlap centroid `q_ov` (in unit-disc coords), and
// pixel half-width `h_px` across pixel `px_int`.
fn disc_pixel_coverage_and_local(
    px_int: vec2<f32>,
    ray_c: vec3<f32>,
    centre_dir: vec3<f32>,
    u_ax: vec3<f32>,
    v_ax: vec3<f32>,
    tan_r: f32,
    angular_radius_rad: f32,
) -> DiscPixelSample {
    let empty = DiscPixelSample(0.0, vec2<f32>(0.0), 0.0);
    if !(tan_r > 0.0) || dot(ray_c, centre_dir) <= 0.0 {
        return empty;
    }
    let is_persp = (dot(sky.cam_right.xyz, sky.cam_right.xyz) > 0.0)
        && (dot(sky.cam_up.xyz, sky.cam_up.xyz) > 0.0);
    if !is_persp {
        let ang = acos(clamp(dot(ray_c, centre_dir), -1.0, 1.0));
        if ang <= angular_radius_rad {
            let w_c = max(dot(ray_c, centre_dir), 1.0e-5);
            let q_c = vec2<f32>(dot(ray_c, u_ax), dot(ray_c, v_ax)) / (w_c * tan_r);
            return DiscPixelSample(1.0, q_c, 0.0);
        }
        return empty;
    }

    let px_step_bound = length(sky.cam_right.xyz) * (2.0 * sky.cam_forward.w)
        + length(sky.cam_up.xyz) * (2.0 * sky.cam_right.w);
    let bound = 2.0 * tan_r + px_step_bound;
    let chord_d = ray_c - centre_dir;
    if dot(chord_d, chord_d) > bound * bound {
        return empty;
    }

    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    var v: array<vec2<f32>, 4>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let raw_k = sky_raw_ray(px_int + offsets[k]);
        let w_k = dot(raw_k, centre_dir);
        if w_k <= 1.0e-5 {
            return empty;
        }
        v[k] = vec2<f32>(dot(raw_k, u_ax), dot(raw_k, v_ax)) / (w_k * tan_r);
    }

    var quad_area = 0.0;
    var moments = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let a = v[k];
        let b = v[(k + 1u) & 3u];
        quad_area = quad_area + 0.5 * (a.x * b.y - a.y * b.x);
        moments = moments + unit_circle_edge_moments(a, b);
    }
    if abs(quad_area) <= 1.0e-20 {
        return empty;
    }
    let h_px = 0.5 * sqrt(max(abs(quad_area), 1.0e-12));

    // Paired failing control (`DiscControl::RasterisedNoSplat`): pixel-centre point sampling.
    if sky.disc_controls.y >= 0.5 {
        let w_c = max(dot(ray_c, centre_dir), 1.0e-5);
        let q_c = vec2<f32>(dot(ray_c, u_ax), dot(ray_c, v_ax)) / (w_c * tan_r);
        if dot(q_c, q_c) <= 1.0 {
            return DiscPixelSample(1.0, q_c, h_px);
        }
        return empty;
    }

    let cov = clamp(moments.x / quad_area, 0.0, 1.0);
    if cov <= 0.0 || abs(moments.x) <= 1.0e-20 {
        return empty;
    }
    let q_ov = clamp(moments.yz / moments.x, vec2<f32>(-1.0), vec2<f32>(1.0));
    return DiscPixelSample(cov, q_ov, h_px);
}

fn sample_limb_table(r2: f32) -> vec3<f32> {
    if sky.sun_disc_params.w < 0.5 {
        return vec3<f32>(0.5);
    }
    let u = clamp(r2, 0.0, 1.0);
    let pos = u * f32(LIMB_N - 1u);
    let i0 = min(u32(floor(pos)), LIMB_N - 2u);
    let frac = clamp(pos - f32(i0), 0.0, 1.0);
    return mix(sky.limb_table[i0].xyz, sky.limb_table[i0 + 1u].xyz, frac);
}

fn limb_seg_in(p: vec2<f32>, q: vec2<f32>) -> vec3<f32> {
    let cr = p.x * q.y - p.y * q.x;
    if abs(cr) <= 1.0e-20 {
        return vec3<f32>(0.0);
    }
    let nodes = array<f32, 3>(0.11270167, 0.5, 0.88729833);
    let weights = array<f32, 3>(0.27777778, 0.44444444, 0.27777778);
    var acc = vec3<f32>(0.0);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let pt = mix(p, q, nodes[k]);
        acc = acc + sample_limb_table(dot(pt, pt)) * weights[k];
    }
    return acc * cr;
}

fn limb_edge_flux_rgb(a: vec2<f32>, b: vec2<f32>) -> vec3<f32> {
    let d = b - a;
    let qa = dot(d, d);
    if qa <= 1.0e-20 {
        return vec3<f32>(0.0);
    }
    let inv_qa = 1.0 / qa;
    let t_mid = -dot(a, d) * inv_qa;
    let m = a + d * t_mid;
    let h2 = 1.0 - dot(m, m);
    if h2 <= 0.0 {
        return vec3<f32>(0.5 * atan2(a.x * b.y - a.y * b.x, dot(a, b)));
    }
    let t_half = sqrt(h2 * inv_qa);
    let t_lo = t_mid - t_half;
    let t_hi = t_mid + t_half;
    if t_hi <= 0.0 || t_lo >= 1.0 {
        return vec3<f32>(0.5 * atan2(a.x * b.y - a.y * b.x, dot(a, b)));
    }
    if t_lo <= 0.0 && t_hi >= 1.0 {
        return limb_seg_in(a, b);
    }
    let u0 = max(t_lo, 0.0);
    let u1 = min(t_hi, 1.0);
    let p0 = a + d * u0;
    let p1 = a + d * u1;
    var tot = vec3<f32>(0.0);
    if u0 > 0.0 {
        tot = tot + vec3<f32>(0.5 * atan2(a.x * p0.y - a.y * p0.x, dot(a, p0)));
    }
    if u1 > u0 {
        tot = tot + limb_seg_in(p0, p1);
    }
    if u1 < 1.0 {
        tot = tot + vec3<f32>(0.5 * atan2(p1.x * b.y - p1.y * b.x, dot(p1, b)));
    }
    return tot;
}

fn eval_limb_point_from_h(r2: f32) -> vec3<f32> {
    if sky.sun_disc_params.w < 0.5 {
        return vec3<f32>(1.0);
    }
    let eps = 0.5 / f32(LIMB_N - 1u);
    let u_lo = max(r2 - eps, 0.0);
    let u_hi = min(r2 + eps, 1.0);
    let f_lo = sample_limb_table(u_lo) * u_lo;
    let f_hi = sample_limb_table(u_hi) * u_hi;
    return max(2.0 * (f_hi - f_lo) / max(u_hi - u_lo, 1.0e-5), vec3<f32>(0.0));
}

fn eval_sun_disc_with_cov(px_int: vec2<f32>, ray_c: vec3<f32>) -> vec4<f32> {
    if sky.sun_disc_params.z < 0.5 {
        return vec4<f32>(0.0);
    }
    let sun_dir = sky.sun_scale.xyz;
    let tan_r = sky.sun_disc_params.x;
    if !(tan_r > 0.0) || dot(ray_c, sun_dir) <= 0.0 {
        return vec4<f32>(0.0);
    }
    let u_ax = sky.sun_u.xyz;
    let v_ax = sky.sun_v.xyz;
    let is_persp = (dot(sky.cam_right.xyz, sky.cam_right.xyz) > 0.0)
        && (dot(sky.cam_up.xyz, sky.cam_up.xyz) > 0.0);
    if !is_persp {
        let ang = acos(clamp(dot(ray_c, sun_dir), -1.0, 1.0));
        if ang <= sky.disc_splat_params.w {
            let w_c = max(dot(ray_c, sun_dir), 1.0e-5);
            let q_c = vec2<f32>(dot(ray_c, u_ax), dot(ray_c, v_ax)) / (w_c * tan_r);
            let t_rgb = sample_transmittance_lut(ray_c.z);
            let limb = eval_limb_point_from_h(min(dot(q_c, q_c), 1.0));
            return vec4<f32>(t_rgb * limb * sky.sun_disc_params.y, 1.0);
        }
        return vec4<f32>(0.0);
    }

    let px_step_bound = length(sky.cam_right.xyz) * (2.0 * sky.cam_forward.w)
        + length(sky.cam_up.xyz) * (2.0 * sky.cam_right.w);
    let bound = 2.0 * tan_r + px_step_bound;
    let chord_d = ray_c - sun_dir;
    if dot(chord_d, chord_d) > bound * bound {
        return vec4<f32>(0.0);
    }

    if sky.disc_controls.y >= 0.5 {
        let w_c = max(dot(ray_c, sun_dir), 1.0e-5);
        let q_c = vec2<f32>(dot(ray_c, u_ax), dot(ray_c, v_ax)) / (w_c * tan_r);
        let r2_c = dot(q_c, q_c);
        if r2_c <= 1.0 {
            let t_rgb = sample_transmittance_lut(ray_c.z);
            let limb = eval_limb_point_from_h(r2_c);
            return vec4<f32>(t_rgb * limb * sky.sun_disc_params.y, 1.0);
        }
        return vec4<f32>(0.0);
    }

    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    var v: array<vec2<f32>, 4>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let raw_k = sky_raw_ray(px_int + offsets[k]);
        let w_k = dot(raw_k, sun_dir);
        if w_k <= 1.0e-5 {
            return vec4<f32>(0.0);
        }
        v[k] = vec2<f32>(dot(raw_k, u_ax), dot(raw_k, v_ax)) / (w_k * tan_r);
    }

    var quad_area = 0.0;
    var cov_num = 0.0;
    var flux_num = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let a = v[k];
        let b = v[(k + 1u) & 3u];
        quad_area = quad_area + 0.5 * (a.x * b.y - a.y * b.x);
        cov_num = cov_num + unit_circle_edge_moments(a, b).x;
        flux_num = flux_num + limb_edge_flux_rgb(a, b);
    }
    if abs(quad_area) <= 1.0e-20 {
        return vec4<f32>(0.0);
    }
    let cov = clamp(cov_num / quad_area, 0.0, 1.0);
    if cov <= 0.0 {
        return vec4<f32>(0.0);
    }
    let limb_cov = max(flux_num / quad_area, vec3<f32>(0.0));
    let t_rgb = sample_transmittance_lut(ray_c.z);
    return vec4<f32>(t_rgb * limb_cov * sky.sun_disc_params.y, cov);
}

fn eval_moon_disc_with_cov(px_int: vec2<f32>, ray_c: vec3<f32>) -> vec4<f32> {
    if sky.moon_phase.x < 0.5 {
        return vec4<f32>(0.0);
    }
    let moon_dir = sky.moon_dir_tan.xyz;
    let u_ax = sky.moon_u.xyz;
    let v_ax = sky.moon_v.xyz;
    let res = disc_pixel_coverage_and_local(
        px_int,
        ray_c,
        moon_dir,
        u_ax,
        v_ax,
        sky.moon_dir_tan.w,
        sky.disc_splat_extra.x,
    );
    if res.cov <= 0.0 {
        return vec4<f32>(0.0);
    }
    let t_rgb = sample_transmittance_lut(ray_c.z);
    var xy = res.q_ov;
    let r2 = dot(xy, xy);
    if r2 > 1.0 {
        xy = xy / sqrt(r2);
    }
    let z_sph = sqrt(max(1.0 - dot(xy, xy), 0.0));
    let normal = normalize(xy.x * u_ax + xy.y * v_ax - z_sph * moon_dir);
    let cos_i = dot(normal, sky.sun_scale.xyz);
    let cos_r = z_sph;
    var sun_term = 0.0;
    if cos_i > 0.0 && cos_r > 0.0 {
        sun_term = sky.moon_phase.y * (cos_i / (cos_i + cos_r));
    }
    let local_factor = sun_term + sky.moon_phase.z;
    let w_sub = clamp((res.h_px - 0.5) / 0.5, 0.0, 1.0);
    let factor = mix(local_factor, sky.moon_phase.w, w_sub);
    return vec4<f32>(sky.moon_full_toa.xyz * t_rgb * (factor * res.cov), res.cov);
}

fn eval_sun_and_moon_at_pixel(px_int: vec2<f32>, ray_c: vec3<f32>) -> vec3<f32> {
    let sun = eval_sun_disc_with_cov(px_int, ray_c);
    let moon = eval_moon_disc_with_cov(px_int, ray_c);
    return sun.rgb + moon.rgb * (1.0 - sun.w);
}

fn sky_height_fog_is_on() -> bool {
    return sky.height_fog0.x > 0.0 && sky.height_fog0.w > 0.0;
}

fn sky_height_fog_z0(frag_xy: vec2<f32>) -> f32 {
    var z0 = sky.height_fog1.x;
    if sky.height_fog1.w >= 0.5 {
        let u = frag_xy.x * sky.cam_forward.w;
        let v = frag_xy.y * sky.cam_right.w;
        var sx = 2.0 * u - 1.0;
        if sky.analytic_ground.w >= 0.5 {
            sx = -sx;
        }
        let sy = 1.0 - 2.0 * v;
        z0 = z0 + sx * sky.height_fog_sun.w + sy * sky.height_fog_sun_dir.w;
    }
    return z0;
}

fn sky_height_fog_above_tau(sigma0: f32, inv_h: f32, h_a: f32, h_b: f32, seg_len: f32) -> f32 {
    if seg_len <= 0.0 || sigma0 <= 0.0 {
        return 0.0;
    }
    let h_lo = max(min(h_a, h_b), 0.0);
    let delta = abs(h_b - h_a) * inv_h;
    var phi = 1.0;
    if delta < 1.0e-2 {
        phi = 1.0 - delta * (0.5 - delta * ((1.0 / 6.0) - delta * (1.0 / 24.0)));
    } else {
        phi = (1.0 - exp(-delta)) / delta;
    }
    return sigma0 * seg_len * exp(-h_lo * inv_h) * phi;
}

fn sky_height_fog_transmittance(dir: vec3<f32>, z0: f32) -> f32 {
    if !sky_height_fog_is_on() {
        return 1.0;
    }
    let d = SKY_HEIGHT_FOG_DISTANCE_M;
    let sigma0 = sky.height_fog0.x;
    let base_z = sky.height_fog0.y;
    let inv_h = sky.height_fog0.z;
    let h_a = z0 - base_z;
    let h_b = h_a + d * dir.z;
    var tau = 0.0;
    if h_a <= 0.0 && h_b <= 0.0 {
        tau = sigma0 * d;
    } else if h_a >= 0.0 && h_b >= 0.0 {
        tau = sky_height_fog_above_tau(sigma0, inv_h, h_a, h_b, d);
    } else {
        let abs_a = abs(h_a);
        let abs_b = abs(h_b);
        let denom = abs_a + abs_b;
        let frac = select(0.5, clamp(abs_a / denom, 0.0, 1.0), denom > 1.0e-6);
        let l1 = frac * d;
        let l2 = d - l1;
        if h_a < 0.0 {
            tau = sigma0 * l1 + sky_height_fog_above_tau(sigma0, inv_h, 0.0, max(h_b, 0.0), l2);
        } else {
            tau = sky_height_fog_above_tau(sigma0, inv_h, max(h_a, 0.0), 0.0, l1) + sigma0 * l2;
        }
    }
    return max(exp(-tau), 1.0 - clamp(sky.height_fog0.w, 0.0, 1.0));
}

fn sky_height_fog_colour(dir: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(dir, sky.height_fog_sun_dir.xyz), -1.0, 1.0);
    let g = sky.height_fog1.z;
    let g2 = g * g;
    let base = max(1.0 + g2 - 2.0 * g * cos_theta, 1.0e-6);
    let phase = (3.0 / (8.0 * PI)) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        / ((2.0 + g2) * base * sqrt(base));
    let sun_w = sky.height_fog1.y * 0.5 * PI * phase;
    return sky.height_fog_ambient.xyz + sky.height_fog_sun.xyz * sun_w;
}

fn apply_sky_height_fog(dir: vec3<f32>, z0: f32, linear: vec3<f32>) -> vec3<f32> {
    if !sky_height_fog_is_on() {
        return linear;
    }
    let t_fog = sky_height_fog_transmittance(dir, z0);
    let fog_col = sky_height_fog_colour(dir);
    return linear * t_fog + fog_col * (1.0 - t_fog);
}

@fragment
fn fs_sky(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px_int = floor(frag_pos.xy);
    let dir = sky_raw_dir_norm(frag_pos.xy);
    var linear = sample_sky_only(dir);
    if sky.disc_controls.x < 0.5 {
        linear = linear + eval_sun_and_moon_at_pixel(px_int, dir);
    }
    linear = apply_c1_clouds(dir, linear);
    linear = apply_sky_height_fog(dir, sky_height_fog_z0(frag_pos.xy), linear);
    if sky.analytic_glow.w >= 1.5 {
        // HDR route (`TASK-S21-17`): store hue-capped linear sky radiance (`alpha = 0.0` marks
        // pre-tone HDR samples so `hdr.wgsl`'s final pass applies `expo_final` and `neutral_tone`
        // per MSAA sample, never twice).
        return vec4<f32>(hdr_cap_rgb(max(linear, vec3<f32>(0.0))), 0.0);
    }
    var out = linear;
    if sky.analytic_glow.w >= 0.5 {
        out = neutral_tone(linear);
    }
    return vec4<f32>(max(out, vec3<f32>(0.0)), 1.0);
}
