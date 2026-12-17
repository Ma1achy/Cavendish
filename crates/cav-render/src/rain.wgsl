// Cavendish S21 / TASK-S21-39: deterministic stateless screen-space rain streaks and optional
// spectral Mie/Airy rainbow pass (`docs/research/atmosphere.md` §7, §11.3; Garg & Nayar 2006;
// Sadeghi et al. 2012).
//
// Zero temporal history: streak positions are a pure function of `(frag_xy, camera, wind,
// precipitation_mm_h, time)` evaluated across four depth-occluded parallax planes against
// `resolved_depth` (`R32Float`, Reversed-Z).
//
// Premultiplied alpha-over blend onto the scene target (`One, OneMinusSrcAlpha` on RGB,
// `Zero, One` on A with `ColorWrites::COLOR`), preserving HDR pre-tone `sample.a == 0.0`.

const RAIN_PI: f32 = 3.141592653589793;
const RAIN_LUT_LEN: u32 = 128u;
const RAINBOW_MIN_DEG: f32 = 36.0;
const RAINBOW_MAX_DEG: f32 = 56.0;

struct RainUniform {
    // [cam_forward.xyz, inv_width]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.xyz, inv_height]
    cam_right: vec4<f32>,
    // [cam_up_scaled.xyz, near_m] (near_m > 0 perspective, < 0 ortho)
    cam_up: vec4<f32>,
    // [eye.xyz, ortho_far_m]
    eye_far: vec4<f32>,
    // [ortho_right.xyz, ortho_half_width_m]
    ortho_right: vec4<f32>,
    // [ortho_up.xyz, ortho_half_height_m]
    ortho_up: vec4<f32>,
    // [sun_dir.xyz, 0.0]
    sun_dir: vec4<f32>,
    // [sun_lit_rgb, exposure_scale]
    sun_colour: vec4<f32>,
    // [sky_ambient_rgb, time_wrapped_s]
    sky_ambient: vec4<f32>,
    // [rate_mm_h, sigma_rain_per_m, streak_intensity, rainbow_strength]
    rain_params: vec4<f32>,
    // [screen_dir_x, screen_dir_y, speed_scale, 0.0]
    streak_motion: vec4<f32>,
    // Wrapped f64->f32 cell-scroll offsets for the 4 parallax layers.
    layer_scroll: vec4<f32>,
    // [tone_in_comp (1.0 display, 0.0 HDR), rand_off_x_px, rand_off_y_px, control_flags]
    controls: vec4<f32>,
    // [viewport_w, viewport_h, max_rain_dist_m, 0.0]
    viewport: vec4<f32>,
    // 128-knot Mie/Airy rainbow phase spectrum across antisolar angle [36°, 56°].
    rainbow_lut: array<vec4<f32>, 128>,
};

@group(0) @binding(0) var<uniform> rain: RainUniform;
@group(0) @binding(1) var resolved_depth: texture_2d<f32>;

@vertex
fn vs_rain(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn rain_pcg_u32(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rain_hash_unit(v: u32) -> f32 {
    return f32(rain_pcg_u32(v) >> 8u) / 16777216.0;
}

fn sample_rainbow_lut(antisolar_deg: f32) -> vec3<f32> {
    if antisolar_deg <= RAINBOW_MIN_DEG || antisolar_deg >= RAINBOW_MAX_DEG {
        return vec3<f32>(0.0);
    }
    let u = clamp((antisolar_deg - RAINBOW_MIN_DEG) / (RAINBOW_MAX_DEG - RAINBOW_MIN_DEG), 0.0, 1.0);
    let pos = u * f32(RAIN_LUT_LEN - 1u);
    let i0 = min(u32(floor(pos)), RAIN_LUT_LEN - 2u);
    let frac = clamp(pos - f32(i0), 0.0, 1.0);
    return mix(rain.rainbow_lut[i0].xyz, rain.rainbow_lut[i0 + 1u].xyz, frac);
}

// Soft highlight shoulder used on the already tone-mapped display route without subtracting the
// dark dielectric offset (0.04) from faint rain and rainbow contributions.
fn rain_display_shoulder(c: vec3<f32>) -> vec3<f32> {
    let m = max(c.r, max(c.g, c.b));
    if m <= 0.76 {
        return max(c, vec3<f32>(0.0));
    }
    let d = 0.24;
    let mapped = 1.0 - (d * d) / (m + d - 0.76);
    return max(c * (mapped / m), vec3<f32>(0.0));
}

@fragment
fn fs_rain(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let rate = rain.rain_params.x;
    if rate <= 0.0 {
        return vec4<f32>(0.0);
    }

    let vp_w = max(rain.viewport.x, 1.0);
    let vp_h = max(rain.viewport.y, 1.0);
    let dims = vec2<i32>(i32(vp_w), i32(vp_h));
    let coord = clamp(vec2<i32>(floor(clip.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let d_raw = textureLoad(resolved_depth, coord, 0).r;

    let u = (f32(coord.x) + 0.5) * rain.cam_forward.w;
    let v = (f32(coord.y) + 0.5) * rain.cam_right.w;
    let sx = 2.0 * u - 1.0;
    let sy = 1.0 - 2.0 * v;

    let near = rain.cam_up.w;
    var rd = rain.cam_forward.xyz;
    var t_hit = rain.viewport.z;
    if near > 0.0 {
        let raw_dir = rain.cam_forward.xyz + sx * rain.cam_right.xyz + sy * rain.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
        if d_raw > 0.0 {
            t_hit = (near / d_raw) * raw_len;
        }
    } else if d_raw > 0.0 {
        let far = rain.eye_far.w;
        t_hit = max(far * (1.0 - 2.0 * d_raw), 0.0);
    }

    // 1. Optional spectral Mie/Airy rainbow along the ~42 deg antisolar arc.
    var bow_rgb = vec3<f32>(0.0);
    if rain.rain_params.w > 0.0 && rain.sun_dir.z > 0.0 {
        let cos_anti = clamp(dot(rd, -rain.sun_dir.xyz), -1.0, 1.0);
        let anti_deg = acos(cos_anti) * (180.0 / RAIN_PI);
        let lut_rgb = sample_rainbow_lut(anti_deg);
        let path_m = min(t_hit, rain.viewport.z);
        let rain_tau = 1.0 - exp(-rain.rain_params.y * path_m * 4.0);
        let horiz_fade = clamp((rd.z + 0.05) / 0.15, 0.0, 1.0);
        bow_rgb = lut_rgb * rain.sun_colour.xyz * (rain.rain_params.w * rain_tau * horiz_fade);
    }

    // 2. Deterministic stateless screen-space rain streaks across 4 parallax depth planes.
    var streak_sum = 0.0;
    let dir_px = rain.streak_motion.xy;
    let perp_px = vec2<f32>(-dir_px.y, dir_px.x);
    let px = clip.xy + vec2<f32>(rain.controls.y, rain.controls.z);
    let u_px = dot(px, perp_px);
    let v_px = dot(px, dir_px);

    let active_prob = clamp(0.06 + 0.42 * (1.0 - exp(-rate / 22.0)), 0.0, 0.72);
    var layer_depths = array<f32, 4>(1.5, 4.5, 10.0, 22.0);
    var cell_widths = array<f32, 4>(20.0, 15.0, 11.0, 8.0);
    var cell_heights = array<f32, 4>(140.0, 105.0, 76.0, 52.0);
    var layer_weights = array<f32, 4>(1.0, 0.78, 0.55, 0.36);

    for (var l = 0u; l < 4u; l = l + 1u) {
        if t_hit < layer_depths[l] {
            continue;
        }
        let cw = cell_widths[l];
        let ch = cell_heights[l];
        let gy = v_px / ch - rain.layer_scroll[l];
        let gx = u_px / cw;
        let ix = i32(floor(gx));
        let iy = i32(floor(gy));
        let fx = gx - floor(gx);
        let fy = gy - floor(gy);

        let seed_base = (bitcast<u32>(ix) * 73856093u)
            ^ (bitcast<u32>(iy) * 19349663u)
            ^ (l * 83492791u + 1337u);
        let h0 = rain_hash_unit(seed_base);
        if h0 >= active_prob {
            continue;
        }
        let h1 = rain_hash_unit(seed_base + 17u);
        let h2 = rain_hash_unit(seed_base + 31u);
        let h3 = rain_hash_unit(seed_base + 53u);

        let cx = 0.15 + 0.70 * h1;
        let dx_px = abs(fx - cx) * cw;
        let half_w = 0.70 + 0.35 * h3;
        if dx_px >= half_w {
            continue;
        }
        let wx = 1.0 - dx_px / half_w;

        let y0 = 0.08 + 0.25 * h2;
        let len_f = (0.35 + 0.30 * h3) * clamp(rain.streak_motion.z, 0.2, 1.0);
        let y_rel = (fy - y0) / max(len_f, 1.0e-3);
        if y_rel <= 0.0 || y_rel >= 1.0 {
            continue;
        }
        let wy = sin(y_rel * RAIN_PI);
        let shimmer = 0.78 + 0.22 * sin(y_rel * 12.56637 + h1 * 6.28318);
        streak_sum = streak_sum + (wx * wx) * wy * shimmer * layer_weights[l];
    }

    let streak_light = rain.sky_ambient.xyz + rain.sun_colour.xyz * 0.35;
    let streak_rgb = streak_light * (streak_sum * rain.rain_params.z);
    let total_rgb = max(bow_rgb + streak_rgb, vec3<f32>(0.0));
    let out_rgb = select(total_rgb, rain_display_shoulder(total_rgb), rain.controls.x >= 0.5);
    return vec4<f32>(out_rgb, 0.0);
}
