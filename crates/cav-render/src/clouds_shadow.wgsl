// Cavendish S21 / TASK-S21-34 & TASK-S21-37: cloud ground shadow lookup (`@group(3)` alongside
// `sun_shadow.wgsl`), supporting both:
//   - mode `0u` (C1): 1-tap `R8Unorm` projected coverage tile along `h / tan(elevation)` +
//     two-stream `thin_layer_transmittance`;
//   - mode `1u` (C2): world-snapped `256 x 256` `R32Float` volumetric cloud transmittance map
//     (`exp(-tau)`) integrated along `sun_dir` in `clouds_shadow_map.wgsl`.
//
// Multiplies `sun_vis` alone (`sun_shadow_visibility * cloud_shadow_visibility`) so overlapping
// S21-03 building shadows suffer zero double darkening and S21-10 lamps stay untouched.

struct CloudShadowUniform {
    // [enabled (1u or 0u), flags (bit 0 = ignore_sun_elevation, bit 1 = shadow_on_lamp_light), tile_side (256u), mode (0u = C1, 1u = C2)]
    params: vec4<u32>,
    // mode 0 (C1): [target_wrapped_x, target_wrapped_y, cell_size_m, z_cloud_rel_m]
    // mode 1 (C2): [origin_rel_x, origin_rel_y, texel_m, z_top_rel_m]
    grid: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, optical_depth_max]
    sun_tau: vec4<f32>,
    // mode 0 (C1): [g_eff, min_sun_z, 0.0, 0.0]
    // mode 1 (C2): [0.0, min_sun_z, ground_rel_z_m, thickness_m]
    trans: vec4<f32>,
};

@group(3) @binding(2) var cloud_shadow_tex: texture_2d<f32>;
@group(3) @binding(3) var<uniform> cloud_shadow: CloudShadowUniform;

fn cloud_shadow_is_on() -> bool {
    return cloud_shadow.params.x != 0u;
}

fn cloud_shadow_on_lamps() -> bool {
    return (cloud_shadow.params.y & 2u) != 0u;
}

// Single `textureLoad` call site so C1 keeps <= 1 texture fetch per pixel (`C1-3` static check).
fn cloud_shadow_texel(ix: i32, iy: i32) -> f32 {
    return textureLoad(cloud_shadow_tex, vec2<i32>(ix, iy), 0).r;
}

// Returns direct sun transmittance through clouds in `[0, 1]` (`1.0` when clouds are off, in
// clear gaps, or above the cloud layer).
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
    let ignore_elev = (cloud_shadow.params.y & 1u) != 0u;
    let sz_safe = max(sz, cloud_shadow.trans.y);

    if cloud_shadow.params.w != 0u {
        var dx = 0.0;
        var dy = 0.0;
        if !ignore_elev {
            let dz_gnd = cloud_shadow.trans.z - pos.z;
            dx = dz_gnd * cloud_shadow.sun_tau.x / sz_safe;
            dy = dz_gnd * cloud_shadow.sun_tau.y / sz_safe;
        }
        let texel_m = cloud_shadow.grid.z;
        let max_idx = i32(cloud_shadow.params.z) - 1;
        let tx = (pos.x + dx - cloud_shadow.grid.x) / texel_m - 0.5;
        let ty = (pos.y + dy - cloud_shadow.grid.y) / texel_m - 0.5;
        let half_span = 0.5 * f32(max_idx);
        let edge_dist = max(abs(tx - half_span), abs(ty - half_span));
        let edge_fade = clamp((half_span - edge_dist) / 16.0, 0.0, 1.0);
        if edge_fade <= 0.0 {
            return 1.0;
        }
        let i0 = clamp(i32(floor(tx)), 0, max_idx);
        let j0 = clamp(i32(floor(ty)), 0, max_idx);
        let i1 = min(i0 + 1, max_idx);
        let j1 = min(j0 + 1, max_idx);
        let fx = clamp(tx - f32(i0), 0.0, 1.0);
        let fy = clamp(ty - f32(j0), 0.0, 1.0);
        let t00 = cloud_shadow_texel(i0, j0);
        let t10 = cloud_shadow_texel(i1, j0);
        let t01 = cloud_shadow_texel(i0, j1);
        let t11 = cloud_shadow_texel(i1, j1);
        let tr = mix(mix(t00, t10, fx), mix(t01, t11, fx), fy);
        let thick = max(cloud_shadow.trans.w, 1.0);
        let layer_frac = clamp(h / thick, 0.0, 1.0);
        var tr_h = tr;
        if layer_frac < 0.9999 {
            tr_h = exp(log(max(tr, 1.0e-6)) * layer_frac);
        }
        return mix(1.0, clamp(tr_h, 0.0, 1.0), edge_fade);
    }

    var dx = 0.0;
    var dy = 0.0;
    if !ignore_elev {
        dx = h * cloud_shadow.sun_tau.x / sz_safe;
        dy = h * cloud_shadow.sun_tau.y / sz_safe;
    }
    let cell_m = cloud_shadow.grid.z;
    let side = i32(cloud_shadow.params.z);
    let cx = i32(floor((cloud_shadow.grid.x + pos.x + dx) / cell_m));
    let cy = i32(floor((cloud_shadow.grid.y + pos.y + dy) / cell_m));
    let ix = ((cx % side) + side) % side;
    let iy = ((cy % side) + side) % side;
    let density = cloud_shadow_texel(ix, iy);
    if density <= 0.0 {
        return 1.0;
    }
    let tau = cloud_shadow.sun_tau.w * density;
    let g_eff = clamp(cloud_shadow.trans.x, -0.99, 0.99);
    return 1.0 / (1.0 + 0.75 * (1.0 - g_eff) * tau);
}
