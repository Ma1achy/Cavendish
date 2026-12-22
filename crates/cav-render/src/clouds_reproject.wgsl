// Cavendish S21 / TASK-S21-36: Schneider & Vos (2015) quarter-resolution (1-in-16 per frame)
// temporal reprojection failing control (`docs/research/atmosphere.md` §6.3).
//
// Concatenated after `tone.wgsl`, `aerial.wgsl`, and `clouds_common.wgsl`.
//   - `@group(0)`: `CloudC2Uniform`, `128^3` shape noise, `32^3` erosion noise, `256^2` weather map.
//   - `@group(1)`: `c2_resolved_depth` (`R32Float`).
//   - `@group(2)`: `aerial` (`AerialUniform`, `aerial_lut`).
//   - `@group(3)`: `CloudReprojectUniform`, `reproj_prev_tex` (`Rgba16Float`).

struct CloudReprojectUniform {
    prev_view_proj: mat4x4<f32>,
    // [delta_origin.xyz, 0.0]
    delta_origin: vec4<f32>,
    // [active_slot (0..15), has_prev (0 or 1), 0, 0]
    params: vec4<u32>,
};

@group(1) @binding(0) var c2_resolved_depth: texture_2d<f32>;
@group(3) @binding(0) var<uniform> reproj: CloudReprojectUniform;
@group(3) @binding(1) var reproj_prev_tex: texture_2d<f32>;

@vertex
fn vs_clouds_reproj(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn reproj_sample_prev(uv: vec2<f32>, dims: vec2<i32>) -> vec4<f32> {
    let p = uv * vec2<f32>(dims) - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);
    let max_c = dims - vec2<i32>(1);
    let c00 = textureLoad(reproj_prev_tex, clamp(i0, vec2<i32>(0), max_c), 0);
    let c10 = textureLoad(reproj_prev_tex, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), max_c), 0);
    let c01 = textureLoad(reproj_prev_tex, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), max_c), 0);
    let c11 = textureLoad(reproj_prev_tex, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), max_c), 0);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

@fragment
fn fs_clouds_reproj(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    if (c2.counts.y & 1u) == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let hx = i32(clip.x);
    let hy = i32(clip.y);
    let u_px = (f32(hx) + 0.5) * c2.cam_forward.w;
    let v_px = (f32(hy) + 0.5) * c2.cam_right.w;
    let sx = 2.0 * u_px - 1.0;
    let sy = 1.0 - 2.0 * v_px;

    let near = c2.cam_up.w;
    var ro_rel = vec3<f32>(0.0);
    var rd = c2.cam_forward.xyz;
    if near > 0.0 {
        let raw_dir = c2.cam_forward.xyz + sx * c2.cam_right.xyz + sy * c2.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
    } else {
        ro_rel = sx * c2.ortho_right.xyz * c2.ortho_right.w
            + sy * c2.ortho_up.xyz * c2.ortho_up.w;
    }

    let slot = u32((hy & 3) * 4 + (hx & 3));
    if reproj.params.y != 0u && slot != reproj.params.x && near > 0.0 {
        let p_far = c2.eye_far.xyz + reproj.delta_origin.xyz + rd * 20000.0;
        let prev_clip = reproj.prev_view_proj * vec4<f32>(p_far, 1.0);
        if prev_clip.w > 1.0e-5 {
            let ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0 {
                let dims = vec2<i32>(i32(c2.dims.z), i32(c2.dims.w));
                return reproj_sample_prev(prev_uv, dims);
            }
        }
    }

    let full_max = vec2<i32>(i32(c2.dims.x) - 1, i32(c2.dims.y) - 1);
    let base_px = vec2<i32>(hx * 2, hy * 2);
    let d00 = textureLoad(c2_resolved_depth, clamp(base_px, vec2<i32>(0), full_max), 0).r;
    let d10 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(1, 0), vec2<i32>(0), full_max), 0).r;
    let d01 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(0, 1), vec2<i32>(0), full_max), 0).r;
    let d11 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(1, 1), vec2<i32>(0), full_max), 0).r;
    let d_min = min(min(d00, d10), min(d01, d11));

    var t_scene = C2_MAX_DIST_M;
    if near > 0.0 {
        let raw_len = length(c2.cam_forward.xyz + sx * c2.cam_right.xyz + sy * c2.cam_up.xyz);
        if d_min > 0.0 {
            t_scene = min((near / d_min) * raw_len, C2_MAX_DIST_M);
        }
    } else if d_min > 0.0 {
        t_scene = clamp(c2.eye_far.w * (1.0 - 2.0 * d_min), 0.0, C2_MAX_DIST_M);
    }

    let hit = c2_march_volume(ro_rel, rd, t_scene);
    var l_out = hit.l_acc;
    let disable_aerial = (c2.counts.y & 4u) != 0u;
    if aerial_is_on() && !disable_aerial && hit.t_beam < 0.9999 {
        let t_air = aerial_transmittance(rd.z, hit.d_cloud);
        var u_air = u_px;
        if aerial.extra.y >= 0.5 {
            u_air = 1.0 - u_air;
        }
        let l_air = aerial_inscatter(u_air, v_px, hit.d_cloud);
        l_out = l_out * t_air + l_air * (1.0 - hit.t_beam);
        if height_fog_is_on() {
            l_out = aerial_apply_height_fog_premul(
                l_out,
                1.0 - hit.t_beam,
                rd,
                aerial.height_fog1.x + ro_rel.z,
                hit.d_cloud,
            );
        }
    }

    return vec4<f32>(hdr_cap_rgb(max(l_out, vec3<f32>(0.0))), hit.t_beam);
}
