// Cavendish S21 / TASK-S21-34: Clouds C1 — 2-D quantized voxel-cell cloud shell evaluated on
// uncovered sky pixels inside `sky.wgsl` (`docs/research/atmosphere.md` §6.2).
//
// Bound at `@group(1)` of `SkyPipelines`. In the data look or when `coverage == 0.0`
// (`cloud_c1.shell.x < 0.5`), `apply_c1_clouds` returns `sky_linear` untouched, costing zero extra
// texture fetches. When active, evaluates **at most one `textureLoad` fetch per pixel** from the
// `256 x 256` `R8Unorm` coverage tile on the curved spherical shell at `altitude_m` AGL.

const CLOUD_C1_PI: f32 = 3.14159265358979323846;
const CLOUD_TILE_SIDE: i32 = 256;
const CLOUD_HORIZON_FADE_START_M: f32 = 28000.0;
const CLOUD_HORIZON_FADE_END_M: f32 = 68000.0;

struct CloudC1Uniform {
    // [enabled (1.0 or 0.0), altitude_m, ground_radius_m, observer_height_m]
    shell: vec4<f32>,
    // [origin_wrapped_x, origin_wrapped_y, cell_size_m, optical_depth_max]
    grid: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, single_scatter_albedo]
    sun_albedo: vec4<f32>,
    // [sun_irradiance_cloud.r, g, b, g_eff]
    sun_irrad: vec4<f32>,
    // [sky_ambient_cloud.r, g, b, 0.0]
    sky_amb: vec4<f32>,
    // [g0, g1, w, 0.0]
    phase: vec4<f32>,
};

@group(1) @binding(0) var<uniform> cloud_c1: CloudC1Uniform;
@group(1) @binding(1) var cloud_coverage_tex: texture_2d<f32>;

fn cloud_thin_layer_transmittance(tau: f32, g_eff: f32) -> f32 {
    let t = max(tau, 0.0);
    let g = clamp(g_eff, -0.99, 0.99);
    return 1.0 / (1.0 + 0.75 * (1.0 - g) * t);
}

fn cloud_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let mu = clamp(cos_theta, -1.0, 1.0);
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1.0e-5);
    return (1.0 - g2) / (4.0 * CLOUD_C1_PI * denom * sqrt(denom));
}

fn cloud_dual_lobe_hg(cos_theta: f32, g0: f32, g1: f32, w: f32) -> f32 {
    let wt = clamp(w, 0.0, 1.0);
    return (1.0 - wt) * cloud_hg(cos_theta, g0) + wt * cloud_hg(cos_theta, g1);
}

fn apply_c1_clouds(dir: vec3<f32>, sky_linear: vec3<f32>) -> vec3<f32> {
    if cloud_c1.shell.x < 0.5 {
        return sky_linear;
    }
    let h0 = cloud_c1.shell.w;
    let hc = cloud_c1.shell.y;
    if hc <= h0 || dir.z <= 0.002 {
        return sky_linear;
    }
    let ground_r = cloud_c1.shell.z;
    let r0 = ground_r + h0;
    let rc = ground_r + hc;
    let delta_h = hc - h0;
    let b = r0 * dir.z;
    let c_term = delta_h * (r0 + rc);
    let t_hit = c_term / (sqrt(b * b + c_term) + b);
    if t_hit >= CLOUD_HORIZON_FADE_END_M {
        return sky_linear;
    }

    let hit_x = cloud_c1.grid.x + dir.x * t_hit;
    let hit_y = cloud_c1.grid.y + dir.y * t_hit;
    let cell_m = cloud_c1.grid.z;
    let cx = i32(floor(hit_x / cell_m));
    let cy = i32(floor(hit_y / cell_m));
    let ix = ((cx % CLOUD_TILE_SIDE) + CLOUD_TILE_SIDE) % CLOUD_TILE_SIDE;
    let iy = ((cy % CLOUD_TILE_SIDE) + CLOUD_TILE_SIDE) % CLOUD_TILE_SIDE;
    let density = textureLoad(cloud_coverage_tex, vec2<i32>(ix, iy), 0).r;
    if density <= 0.0 {
        return sky_linear;
    }

    let fade_t = clamp(
        (t_hit - CLOUD_HORIZON_FADE_START_M) / (CLOUD_HORIZON_FADE_END_M - CLOUD_HORIZON_FADE_START_M),
        0.0,
        1.0,
    );
    let horizon_fade = 1.0 - fade_t * fade_t * (3.0 - 2.0 * fade_t);

    let tau = cloud_c1.grid.w * density;
    let t_sun_layer = cloud_thin_layer_transmittance(tau, cloud_c1.sun_irrad.w);
    let cos_theta = clamp(dot(dir, cloud_c1.sun_albedo.xyz), -1.0, 1.0);
    let phase = cloud_dual_lobe_hg(cos_theta, cloud_c1.phase.x, cloud_c1.phase.y, cloud_c1.phase.z);

    let view_tau = min(tau / max(dir.z, 0.20), 12.0);
    let alpha = (1.0 - exp(-view_tau)) * horizon_fade;
    let scatter_weight = cloud_c1.sun_albedo.w
        * (phase * exp(-tau * 0.12) + 0.28 * t_sun_layer / CLOUD_C1_PI);
    let l_cloud = cloud_c1.sun_irrad.xyz * scatter_weight
        + cloud_c1.sky_amb.xyz * (0.65 + 0.35 * t_sun_layer);
    return sky_linear * (1.0 - alpha) + l_cloud * alpha;
}
