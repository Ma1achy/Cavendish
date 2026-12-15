// Cavendish S21 / TASK-S21-34: C1 projected cloud ground shadow along the sun direction
// (`offset = h / tan(elevation)`), bound inside `@group(3)` alongside `sun_shadow.wgsl` so
// core WebGPU `maxBindGroups = 4` is respected and direct sun visibility multiplies
// `sun_shadow_visibility * cloud_shadow_visibility` without double darkening or lamp flicker.

struct CloudShadowUniform {
    // [enabled (1u or 0u), ignore_sun_elevation (1u or 0u), tile_side (256u), 0u]
    params: vec4<u32>,
    // [target_wrapped_x, target_wrapped_y, cell_size_m, z_cloud_rel_m]
    grid: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, optical_depth_max]
    sun_tau: vec4<f32>,
    // [g_eff, min_sun_z, 0.0, 0.0]
    trans: vec4<f32>,
};

@group(3) @binding(2) var cloud_shadow_tex: texture_2d<f32>;
@group(3) @binding(3) var<uniform> cloud_shadow: CloudShadowUniform;

fn cloud_shadow_is_on() -> bool {
    return cloud_shadow.params.x != 0u;
}

// Returns direct sun transmittance through the C1 cloud shell in `(0, 1]` (`1.0` when clouds are
// off, in clear sky gaps, or above the cloud layer). Executes at most one `textureLoad` fetch.
fn cloud_shadow_visibility(pos: vec3<f32>) -> f32 {
    if cloud_shadow.params.x == 0u {
        return 1.0;
    }
    let h = cloud_shadow.grid.w - pos.z;
    if h <= 0.0 {
        return 1.0;
    }
    let sz = cloud_shadow.sun_tau.z;
    if sz <= 0.0 {
        return 1.0;
    }
    var dx = 0.0;
    var dy = 0.0;
    if cloud_shadow.params.y == 0u {
        let sz_safe = max(sz, cloud_shadow.trans.y);
        dx = h * cloud_shadow.sun_tau.x / sz_safe;
        dy = h * cloud_shadow.sun_tau.y / sz_safe;
    }
    let cell_m = cloud_shadow.grid.z;
    let side = i32(cloud_shadow.params.z);
    let cx = i32(floor((cloud_shadow.grid.x + pos.x + dx) / cell_m));
    let cy = i32(floor((cloud_shadow.grid.y + pos.y + dy) / cell_m));
    let ix = ((cx % side) + side) % side;
    let iy = ((cy % side) + side) % side;
    let density = textureLoad(cloud_shadow_tex, vec2<i32>(ix, iy), 0).r;
    if density <= 0.0 {
        return 1.0;
    }
    let tau = cloud_shadow.sun_tau.w * density;
    let g_eff = clamp(cloud_shadow.trans.x, -0.99, 0.99);
    return 1.0 / (1.0 + 0.75 * (1.0 - g_eff) * tau);
}
