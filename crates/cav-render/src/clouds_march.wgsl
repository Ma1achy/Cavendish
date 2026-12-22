// Cavendish S21 / TASK-S21-35: Clouds C2 — half-resolution screen-space 2-level hierarchical voxel
// DDA march (`clouds_common.wgsl`) with aerial perspective at `D_cloud`.
//
// Concatenated after `tone.wgsl`, `aerial.wgsl`, and `clouds_common.wgsl`.
//
// Half-resolution render pass (`ceil(width / 2) x ceil(height / 2)` `Rgba16Float`):
//   - `@group(0)`: `CloudC2Uniform`, `128^3` shape noise, `32^3` erosion noise, `256^2` weather map.
//   - `@group(1)`: `resolved_depth` (`R32Float`, conservative Reversed-Z).
//   - `@group(2)`: `aerial` (`AerialUniform`, `aerial_lut` 3D froxel texture).

@group(1) @binding(0) var c2_resolved_depth: texture_2d<f32>;

@vertex
fn vs_clouds_march(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_clouds_march(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    if (c2.counts.y & 1u) == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let hx = i32(clip.x);
    let hy = i32(clip.y);
    let full_max = vec2<i32>(i32(c2.dims.x) - 1, i32(c2.dims.y) - 1);
    let base_px = vec2<i32>(hx * 2, hy * 2);
    let d00 = textureLoad(c2_resolved_depth, clamp(base_px, vec2<i32>(0), full_max), 0).r;
    let d10 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(1, 0), vec2<i32>(0), full_max), 0).r;
    let d01 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(0, 1), vec2<i32>(0), full_max), 0).r;
    let d11 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(1, 1), vec2<i32>(0), full_max), 0).r;
    let d_min = min(min(d00, d10), min(d01, d11));

    let u_px = (f32(hx) + 0.5) * c2.cam_forward.w;
    let v_px = (f32(hy) + 0.5) * c2.cam_right.w;
    let sx = 2.0 * u_px - 1.0;
    let sy = 1.0 - 2.0 * v_px;

    let near = c2.cam_up.w;
    var ro_rel = vec3<f32>(0.0);
    var rd = c2.cam_forward.xyz;
    var t_scene = C2_MAX_DIST_M;
    if near > 0.0 {
        let raw_dir = c2.cam_forward.xyz + sx * c2.cam_right.xyz + sy * c2.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
        if d_min > 0.0 {
            t_scene = min((near / d_min) * raw_len, C2_MAX_DIST_M);
        }
    } else {
        let far = c2.eye_far.w;
        ro_rel = sx * c2.ortho_right.xyz * c2.ortho_right.w
            + sy * c2.ortho_up.xyz * c2.ortho_up.w;
        if d_min > 0.0 {
            t_scene = clamp(far * (1.0 - 2.0 * d_min), 0.0, C2_MAX_DIST_M);
        }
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
