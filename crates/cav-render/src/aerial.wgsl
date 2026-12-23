// Cavendish S21 / TASK-S21-29: physically based aerial perspective replacing the flat-horizon
// distance fog (`docs/research/atmosphere.md` §§1, 4.5, 8.5, 10; Hillaire 2020 §5.4).
//
// Appended to `world_render.wgsl` by `world::render_source` (`crates/cav-render/src/aerial.rs` is
// its exact `f32` CPU twin) and bound at `@group(2)` across all world render pipelines (`vs_chunk`,
// `vs_quad`, `vs_surface`, `vs_surface_chunk`, `fs_chunk` and `fs_surface`) as well as volumetric
// cloud marching (`clouds_march.wgsl`), providing `aerial_is_on`, `aerial_transmittance`, and
// `aerial_inscatter` (`world_render.wgsl` defines `aerial_apply` using `w.eye` and `w.forward`).
//
// In the data look (or when `aerial_perspective` is off), `aerial.viewport.z` is `0.0` (`aerial_dummy`
// bound at `@group(2)`), `aerial_apply` returns `colour` untouched, and `daylight_finish` falls back
// to the pre-`TASK-S21-29` path bit for bit.

const AERIAL_LUT_SIDE: u32 = 32u;
const AERIAL_TRANS_W: u32 = 128u;
const AERIAL_TRANS_H: u32 = 64u;
const AERIAL_TRANS_K: f32 = 1.0;
const AERIAL_HF_PI: f32 = 3.14159265358979323846;

struct AerialUniform {
    // [inv_width, inv_height, on (1 = active, 0 = off), lut_radiance_scale (pi * exposure_scale)]
    viewport: vec4<f32>,
    // [min_distance_m, inv_log2_max_over_min, observer_height_m, ground_radius_m]
    depth: vec4<f32>,
    // [rayleigh_s.r, rayleigh_s.g, rayleigh_s.b, inv_h_rayleigh]
    rayleigh: vec4<f32>,
    // [mie_ext.r, mie_ext.g, mie_ext.b, inv_h_mie]
    mie_ext: vec4<f32>,
    // [ozone_a.r, ozone_a.g, ozone_a.b, ozone_centre_m]
    ozone: vec4<f32>,
    // [inv_ozone_half_width_m, fault (1 = mirror horizontal froxel u), inv_trans_min_d, inv_trans_log2_span]
    extra: vec4<f32>,
    // [sigma0 (1/m), base_altitude_m, inv_scale_height (1/m), max_opacity]
    height_fog0: vec4<f32>,
    // [eye_world_z (m), sun_inscatter (0..1), anisotropy_g (0..0.85), 0.0]
    height_fog1: vec4<f32>,
    // [amb.r, amb.g, amb.b, 0.0]
    height_fog_ambient: vec4<f32>,
    // [sun.r, sun.g, sun.b, 0.0]
    height_fog_sun: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, 0.0]
    height_fog_sun_dir: vec4<f32>,
};

@group(2) @binding(0) var<uniform> aerial: AerialUniform;
@group(2) @binding(1) var aerial_lut: texture_3d<f32>;
@group(2) @binding(2) var aerial_transmittance_lut: texture_2d<f32>;

fn aerial_is_on() -> bool {
    return aerial.viewport.z >= 0.5;
}

// Per-channel spherical Beer-Lambert transmittance `exp(-ext_eff * d)` where effective extinction
// `ext_eff` (`tau_rgb / d`, `m^-1`) is looked up via manual 4-tap bilinear `textureLoad` from the
// precomputed `128 x 64` `Rgba32Float` `aerial_transmittance_lut` (`1 exp`, `0 sqrt`, `0 loop`;
// core WebGPU `Float { filterable: false }`). Storing `tau / d` guarantees exact exponential
// attenuation at short distances (`d < AERIAL_TRANS_MIN_D`) even under heavy fog (`fog_density >= 0.15`).
fn aerial_transmittance(dir_z: f32, distance_m: f32) -> vec3<f32> {
    if !aerial_is_on() {
        return vec3<f32>(1.0);
    }
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(1.0);
    }
    let ad = min(abs(dir_z), 1.0);
    let s = (ad * (1.0 + AERIAL_TRANS_K)) / (ad + AERIAL_TRANS_K);
    let half_h = AERIAL_TRANS_H / 2u;
    let half_max = f32(half_h - 1u);
    var py = s * half_max;
    var j_base = half_h;
    if dir_z < 0.0 {
        py = (1.0 - s) * half_max;
        j_base = 0u;
    }
    let j_off = min(u32(floor(py)), half_h - 2u);
    let j0 = j_base + j_off;
    let fy = clamp(py - f32(j_off), 0.0, 1.0);

    let d_ratio = d * aerial.extra.z;
    var ext_eff = vec3<f32>(0.0);
    if d_ratio <= 1.0 {
        let c0 = textureLoad(aerial_transmittance_lut, vec2<i32>(0, i32(j0)), 0).xyz;
        let c1 = textureLoad(aerial_transmittance_lut, vec2<i32>(0, i32(j0 + 1u)), 0).xyz;
        ext_eff = c0 * (1.0 - fy) + c1 * fy;
    } else {
        let max_ix = f32(AERIAL_TRANS_W - 1u);
        let px = clamp(log2(d_ratio) * aerial.extra.w * max_ix, 0.0, max_ix);
        let i0 = min(u32(floor(px)), AERIAL_TRANS_W - 2u);
        let fx = clamp(px - f32(i0), 0.0, 1.0);

        let c00 = textureLoad(aerial_transmittance_lut, vec2<i32>(i32(i0), i32(j0)), 0).xyz;
        let c10 = textureLoad(aerial_transmittance_lut, vec2<i32>(i32(i0 + 1u), i32(j0)), 0).xyz;
        let c01 = textureLoad(aerial_transmittance_lut, vec2<i32>(i32(i0), i32(j0 + 1u)), 0).xyz;
        let c11 = textureLoad(aerial_transmittance_lut, vec2<i32>(i32(i0 + 1u), i32(j0 + 1u)), 0).xyz;
        let top = c00 * (1.0 - fx) + c10 * fx;
        let bot = c01 * (1.0 - fx) + c11 * fx;
        ext_eff = top * (1.0 - fy) + bot * fy;
    }
    return exp(-ext_eff * d);
}

fn aerial_bilerp_slice(i0: u32, j0: u32, fx: f32, fy: f32, iz: u32) -> vec3<f32> {
    let z = i32(iz);
    let c00 = textureLoad(aerial_lut, vec3<i32>(i32(i0), i32(j0), z), 0).xyz;
    let c10 = textureLoad(aerial_lut, vec3<i32>(i32(i0 + 1u), i32(j0), z), 0).xyz;
    let c01 = textureLoad(aerial_lut, vec3<i32>(i32(i0), i32(j0 + 1u), z), 0).xyz;
    let c11 = textureLoad(aerial_lut, vec3<i32>(i32(i0 + 1u), i32(j0 + 1u), z), 0).xyz;
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bot = c01 * (1.0 - fx) + c11 * fx;
    return top * (1.0 - fy) + bot * fy;
}

// Exact `f32` twin of `cav_core::atmosphere::AerialPerspectiveLut::sample` (in-scatter RGB), scaled
// by `lut_radiance_scale` (`pi * exposure_scale`) into photometric unit whites (`1.0 = E_sun / pi`).
fn aerial_inscatter(u: f32, v: f32, distance_m: f32) -> vec3<f32> {
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(0.0);
    }
    let side_f = f32(AERIAL_LUT_SIDE);
    let max_idx = f32(AERIAL_LUT_SIDE - 1u);
    let px = clamp(clamp(u, 0.0, 1.0) * side_f - 0.5, 0.0, max_idx);
    let py = clamp(clamp(v, 0.0, 1.0) * side_f - 0.5, 0.0, max_idx);
    let i0 = min(u32(floor(px)), AERIAL_LUT_SIDE - 2u);
    let j0 = min(u32(floor(py)), AERIAL_LUT_SIDE - 2u);
    let fx = clamp(px - f32(i0), 0.0, 1.0);
    let fy = clamp(py - f32(j0), 0.0, 1.0);

    let min_d = max(aerial.depth.x, 1.0e-6);
    let inv_min_d = 1.0 / min_d;
    var raw = vec3<f32>(0.0);
    if d <= min_d {
        let fz = clamp(d * inv_min_d, 0.0, 1.0);
        raw = aerial_bilerp_slice(i0, j0, fx, fy, 0u) * fz;
    } else {
        let pz = clamp(log2(d * inv_min_d) * aerial.depth.y * max_idx, 0.0, max_idx);
        let k0 = min(u32(floor(pz)), AERIAL_LUT_SIDE - 2u);
        let fz = clamp(pz - f32(k0), 0.0, 1.0);
        let a = aerial_bilerp_slice(i0, j0, fx, fy, k0);
        let b = aerial_bilerp_slice(i0, j0, fx, fy, k0 + 1u);
        raw = a * (1.0 - fz) + b * fz;
    }
    return max(raw, vec3<f32>(0.0)) * aerial.viewport.w;
}

fn height_fog_is_on() -> bool {
    return aerial.height_fog0.x > 0.0 && aerial.height_fog0.w > 0.0;
}

fn height_fog_above_tau(sigma0: f32, inv_h: f32, h_a: f32, h_b: f32, seg_len: f32) -> f32 {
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

fn height_fog_optical_depth(z0: f32, dir_z: f32, distance_m: f32) -> f32 {
    let d = max(distance_m, 0.0);
    let sigma0 = aerial.height_fog0.x;
    if d <= 0.0 || sigma0 <= 0.0 {
        return 0.0;
    }
    let base_z = aerial.height_fog0.y;
    let inv_h = aerial.height_fog0.z;
    let h_a = z0 - base_z;
    let h_b = h_a + d * dir_z;
    if h_a <= 0.0 && h_b <= 0.0 {
        return sigma0 * d;
    }
    if h_a >= 0.0 && h_b >= 0.0 {
        return height_fog_above_tau(sigma0, inv_h, h_a, h_b, d);
    }
    let abs_a = abs(h_a);
    let abs_b = abs(h_b);
    let denom = abs_a + abs_b;
    let frac = select(0.5, clamp(abs_a / denom, 0.0, 1.0), denom > 1.0e-6);
    let l1 = frac * d;
    let l2 = d - l1;
    if h_a < 0.0 {
        return sigma0 * l1 + height_fog_above_tau(sigma0, inv_h, 0.0, max(h_b, 0.0), l2);
    }
    return height_fog_above_tau(sigma0, inv_h, max(h_a, 0.0), 0.0, l1) + sigma0 * l2;
}

fn height_fog_transmittance(z0: f32, dir_z: f32, distance_m: f32) -> f32 {
    let tau = height_fog_optical_depth(z0, dir_z, distance_m);
    return max(exp(-tau), 1.0 - clamp(aerial.height_fog0.w, 0.0, 1.0));
}

fn height_fog_phase_cs(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let base = max(1.0 + g2 - 2.0 * g * cos_theta, 1.0e-6);
    let inv_b = inverseSqrt(base);
    return (3.0 / (8.0 * AERIAL_HF_PI)) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        * (inv_b * inv_b * inv_b) / (2.0 + g2);
}

fn height_fog_colour(dir: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(dir, aerial.height_fog_sun_dir.xyz), -1.0, 1.0);
    let phase = height_fog_phase_cs(cos_theta, aerial.height_fog1.z);
    let sun_w = aerial.height_fog1.y * 0.5 * AERIAL_HF_PI * phase;
    return aerial.height_fog_ambient.xyz + aerial.height_fog_sun.xyz * sun_w;
}

fn aerial_apply_height_fog(colour: vec3<f32>, dir: vec3<f32>, z0: f32, distance_m: f32) -> vec3<f32> {
    let t_fog = height_fog_transmittance(z0, dir.z, distance_m);
    let fog_col = height_fog_colour(dir);
    return colour * t_fog + fog_col * (1.0 - t_fog);
}

fn aerial_apply_height_fog_premul(
    colour_premul: vec3<f32>,
    coverage: f32,
    dir: vec3<f32>,
    z0: f32,
    distance_m: f32,
) -> vec3<f32> {
    let t_fog = height_fog_transmittance(z0, dir.z, distance_m);
    let fog_col = height_fog_colour(dir);
    return colour_premul * t_fog + fog_col * ((1.0 - t_fog) * coverage);
}
