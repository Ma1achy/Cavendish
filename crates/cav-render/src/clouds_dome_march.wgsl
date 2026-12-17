// Cavendish S21 / TASK-S21-36: History-free latitude-longitude Cloud Dome compute march
// (`docs/research/atmosphere.md` §6.3).
//
// Concatenated after `tone.wgsl` and `clouds_common.wgsl`.
//
// Dispatches `(128 / 8, 64 / 8, 1)` = `(16, 8, 1)` workgroups per slice `s ∈ [0, K)`:
//   - `@group(0)`: `CloudC2Uniform`, `128^3` shape noise, `32^3` erosion noise, `256^2` weather map.
//   - `@group(1)`: `CloudDomeMarchUniform`, `dome_out_tex` (`512 x 256` `Rgba16Float` write-only),
//     `dome_depth_tex` (`512 x 256` `R32Float` write-only).

struct CloudDomeMarchUniform {
    // [slice_idx, sub_samples, dome_w (512), dome_h (256)]
    params: vec4<u32>,
    // [lat_horiz, 0.0, 0.0, 0.0]
    horizon: vec4<f32>,
};

@group(1) @binding(0) var<uniform> dome_u: CloudDomeMarchUniform;
@group(1) @binding(1) var dome_out_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var dome_depth_tex: texture_storage_2d<r32float, write>;

fn dome_slice_offset(slice: u32) -> vec2<u32> {
    let table = array<vec2<u32>, 16>(
        vec2<u32>(0u, 0u),
        vec2<u32>(2u, 2u),
        vec2<u32>(2u, 0u),
        vec2<u32>(0u, 2u),
        vec2<u32>(1u, 1u),
        vec2<u32>(3u, 3u),
        vec2<u32>(3u, 1u),
        vec2<u32>(1u, 3u),
        vec2<u32>(1u, 0u),
        vec2<u32>(3u, 2u),
        vec2<u32>(3u, 0u),
        vec2<u32>(1u, 2u),
        vec2<u32>(0u, 1u),
        vec2<u32>(2u, 3u),
        vec2<u32>(2u, 1u),
        vec2<u32>(0u, 3u),
    );
    return table[slice & 15u];
}

// Fixed per-texel blue-noise-like R2 low-discrepancy offset in [-0.5, 0.5]^2 (zero history).
fn dome_subtexel_jitter(tx: u32, ty: u32, sub: u32) -> vec2<f32> {
    let h = (tx * 73856093u) ^ (ty * 19349663u);
    let seed_x = f32(h & 1023u) * (1.0 / 1024.0);
    let seed_y = f32((h >> 10u) & 1023u) * (1.0 / 1024.0);
    let s_f = f32(sub) + 0.5;
    let jx = fract(seed_x + s_f * 0.754877666) - 0.5;
    let jy = fract(seed_y + s_f * 0.569840291) - 0.5;
    return vec2<f32>(jx, jy);
}

fn dome_texel_dir(tx_f: f32, ty_f: f32, dome_w: f32, dome_h: f32, lat_horiz: f32) -> vec3<f32> {
    let u = tx_f / dome_w;
    let az = u * C2_TAU;
    let half_h = dome_h * 0.5;
    var lat = lat_horiz;
    if ty_f < half_h {
        let t = clamp(1.0 - ty_f / half_h, 0.0, 1.0);
        lat = lat_horiz - t * t * (C2_FRAC_PI_2 + lat_horiz);
    } else {
        let t = clamp((ty_f - half_h) / half_h, 0.0, 1.0);
        lat = lat_horiz + t * t * (C2_FRAC_PI_2 - lat_horiz);
    }
    let cos_lat = cos(lat);
    return vec3<f32>(cos_lat * sin(az), cos_lat * cos(az), sin(lat));
}

@compute @workgroup_size(8, 8, 1)
fn cs_clouds_dome(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dome_w = dome_u.params.z;
    let dome_h = dome_u.params.w;
    let off = dome_slice_offset(dome_u.params.x);
    let tx = gid.x * 4u + off.x;
    let ty = gid.y * 4u + off.y;
    if tx >= dome_w || ty >= dome_h {
        return;
    }

    let n_sub = max(dome_u.params.y, 1u);
    let lat_horiz = dome_u.horizon.x;
    let wf = f32(dome_w);
    let hf = f32(dome_h);

    var l_sum = vec3<f32>(0.0);
    var t_sum = 0.0;
    var d_sum = 0.0;
    var w_d = 0.0;

    for (var sub = 0u; sub < n_sub; sub = sub + 1u) {
        var j = vec2<f32>(0.0);
        if n_sub > 1u {
            j = dome_subtexel_jitter(tx, ty, sub);
        }
        let rd = dome_texel_dir(f32(tx) + 0.5 + j.x, f32(ty) + 0.5 + j.y, wf, hf, lat_horiz);
        let hit = c2_march_volume(vec3<f32>(0.0), rd, C2_MAX_DIST_M);
        l_sum = l_sum + hit.l_acc;
        t_sum = t_sum + hit.t_beam;
        let op = 1.0 - hit.t_beam;
        d_sum = d_sum + hit.d_cloud * op;
        w_d = w_d + op;
    }

    let inv_n = 1.0 / f32(n_sub);
    let l_avg = l_sum * inv_n;
    let t_avg = clamp(t_sum * inv_n, 0.0, 1.0);
    var d_avg = 0.0;
    if w_d > 1.0e-5 {
        d_avg = d_sum / w_d;
    }

    let coord = vec2<i32>(i32(tx), i32(ty));
    textureStore(dome_out_tex, coord, vec4<f32>(hdr_cap_rgb(max(l_avg, vec3<f32>(0.0))), t_avg));
    textureStore(dome_depth_tex, coord, vec4<f32>(d_avg, 0.0, 0.0, 1.0));
}
