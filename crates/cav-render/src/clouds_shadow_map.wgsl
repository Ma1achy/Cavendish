// Cavendish S21 / TASK-S21-37: world-snapped 256 x 256 R32Float volumetric cloud transmittance
// map (`atmosphere.md` §§6.1, 6.4). Concatenated after `clouds_common.wgsl`.
//
// Core WebGPU compatible: `out_cloud_shadow` uses `texture_storage_2d<r32float, write>` and is
// sampled in `clouds_shadow.wgsl` (`@group(3)`) via `textureLoad` (`Float { filterable: false }`).

struct CloudShadowMapUniform {
    // [shadow_origin_wrapped_u, shadow_origin_wrapped_v, texel_m, min_sun_z]
    origin_grid: vec4<f32>,
    // [sun_u, sun_v, sun_z, 0.0]
    sun_uvz: vec4<f32>,
    // [map_side (256u), steps (64u), flags (bit 0 = enabled, bit 1 = ignore_sun_elev), 0u]
    counts: vec4<u32>,
};

@group(1) @binding(0) var<uniform> shadow_map_u: CloudShadowMapUniform;
@group(1) @binding(1) var out_cloud_shadow: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_cloud_shadow_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let side = shadow_map_u.counts.x;
    if gid.x >= side || gid.y >= side {
        return;
    }
    if (shadow_map_u.counts.z & 1u) == 0u || (c2.counts.y & 1u) == 0u {
        textureStore(out_cloud_shadow, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(1.0, 0.0, 0.0, 1.0));
        return;
    }
    let sz = shadow_map_u.sun_uvz.z;
    if sz <= 0.0 {
        textureStore(out_cloud_shadow, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(1.0, 0.0, 0.0, 1.0));
        return;
    }

    let texel_m = shadow_map_u.origin_grid.z;
    let wx_off = (f32(gid.x) + 0.5) * texel_m;
    let wy_off = (f32(gid.y) + 0.5) * texel_m;
    let bu = c2.basis_orig.xy;
    let bv = vec2<f32>(-bu.y, bu.x);
    let u0 = shadow_map_u.origin_grid.x + wx_off * bu.x + wy_off * bu.y;
    let v0 = shadow_map_u.origin_grid.y + wx_off * bv.x + wy_off * bv.y;

    let sz_safe = max(sz, shadow_map_u.origin_grid.w);
    let ignore_elev = (shadow_map_u.counts.z & 2u) != 0u;
    let du_dz = select(shadow_map_u.sun_uvz.x / sz_safe, 0.0, ignore_elev);
    let dv_dz = select(shadow_map_u.sun_uvz.y / sz_safe, 0.0, ignore_elev);

    let base_z = c2.shell.x;
    let thick = c2.shell.y;
    let steps = max(shadow_map_u.counts.y, 1u);
    let dz = thick / f32(steps);
    let ds = select(dz / sz_safe, dz, ignore_elev);

    var tau = 0.0;
    for (var s = 0u; s < steps; s = s + 1u) {
        let y_norm = (f32(s) + 0.5) / f32(steps);
        let z_agl = base_z + y_norm * thick;
        let u = u0 + z_agl * du_dz;
        let v = v0 + z_agl * dv_dz;
        let cheap = c2_sample_cheap_mode(vec3<f32>(u, v, z_agl), y_norm, false);
        if cheap > 0.0 {
            let sigma_t = c2_sample_full_mode(vec3<f32>(u, v, z_agl), y_norm, cheap, false);
            tau = tau + sigma_t * ds;
        }
    }
    let tr = exp(-tau);
    textureStore(out_cloud_shadow, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(tr, 0.0, 0.0, 1.0));
}
