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
const AERIAL_TRANS_STEPS: u32 = 4u;
const AERIAL_HF_PI: f32 = 3.14159265358979323846;

struct AerialUniform {
    // [inv_width, inv_height, on (1 = active, 0 = off), lut_radiance_scale (pi * exposure_scale)]
    viewport: vec4<f32>,
    // [min_distance_m, inv_log_max_over_min, observer_height_m, ground_radius_m]
    depth: vec4<f32>,
    // [rayleigh_s.r, rayleigh_s.g, rayleigh_s.b, inv_h_rayleigh]
    rayleigh: vec4<f32>,
    // [mie_ext.r, mie_ext.g, mie_ext.b, inv_h_mie]
    mie_ext: vec4<f32>,
    // [ozone_a.r, ozone_a.g, ozone_a.b, ozone_centre_m]
    ozone: vec4<f32>,
    // [inv_ozone_half_width_m, fault (1 = mirror horizontal froxel u), 0.0, 0.0]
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

fn aerial_is_on() -> bool {
    return aerial.viewport.z >= 0.5;
}

// Per-channel spherical Beer-Lambert transmittance `T_rgb = exp(-int_0^d sigma_ext(h(t)) dt)` from
// observer altitude `h0` along zenith cosine `dir_z` over `distance_m` (`f32`, cancellation-free
// altitude offset `h (2 R_g + h)`). Preserves true Rayleigh wavelength-dependent warm extinction
// (`2.8 %, 3.1 %, 3.8 %` at 400 m in 50 km clear air) while matching `AerialPerspectiveLut`'s mean
// alpha transmittance `(T_r + T_g + T_b) / 3`.
fn aerial_transmittance(dir_z: f32, distance_m: f32) -> vec3<f32> {
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(1.0);
    }
    let dt = d / f32(AERIAL_TRANS_STEPS);
    let ground_r = aerial.depth.w;
    let h0 = max(aerial.depth.z, 0.0);
    let r = ground_r + h0;
    let dg0 = h0 * (2.0 * ground_r + h0);
    var tau = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < AERIAL_TRANS_STEPS; s = s + 1u) {
        let t = (f32(s) + 0.5) * dt;
        let dg = max(0.0, dg0 + t * (2.0 * r * dir_z + t));
        let h = dg / (sqrt(ground_r * ground_r + dg) + ground_r);
        let dr = exp(-h * aerial.rayleigh.w);
        let dm = exp(-h * aerial.mie_ext.w);
        let doz = max(0.0, 1.0 - abs(h - aerial.ozone.w) * aerial.extra.x);
        let ext = aerial.rayleigh.xyz * dr + aerial.mie_ext.xyz * dm + aerial.ozone.xyz * doz;
        tau = tau + ext * dt;
    }
    return exp(-tau);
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
    var raw = vec3<f32>(0.0);
    if d <= min_d {
        let fz = clamp(d / min_d, 0.0, 1.0);
        raw = aerial_bilerp_slice(i0, j0, fx, fy, 0u) * fz;
    } else {
        let pz = clamp(log(d / min_d) * aerial.depth.y * max_idx, 0.0, max_idx);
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
    if delta < 1.0e-4 {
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
    return (3.0 / (8.0 * AERIAL_HF_PI)) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        / ((2.0 + g2) * base * sqrt(base));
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
