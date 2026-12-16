// Cavendish S21 / TASK-S21-36: Cloud Dome lat-long lookup, depth occlusion check, aerial
// perspective application at `D_cloud`, and alpha-over composite onto the active scene target.
//
// Concatenated after `tone.wgsl` and `aerial.wgsl`.
//   - `@group(0)`: `CloudDomeCompUniform`, `dome_tex` (`512 x 256` `Rgba16Float`), `dome_depth_tex`
//     (`512 x 256` `R32Float`).
//   - `@group(1)`: `dome_resolved_depth` (`R32Float`, conservative Reversed-Z).
//   - `@group(2)`: `aerial` (`AerialUniform`, `aerial_lut` 3D froxel texture).

const DC_PI: f32 = 3.14159265358979323846;
const DC_TAU: f32 = 6.28318530717958647692;
const DC_FRAC_PI_2: f32 = 1.57079632679489661923;
const DC_MAX_DIST_M: f32 = 45000.0;

struct CloudDomeCompUniform {
    // [cam_forward.xyz, inv_full_width]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.xyz, inv_full_height]
    cam_right: vec4<f32>,
    // [cam_up_scaled.xyz, near_m]
    cam_up: vec4<f32>,
    // [ortho_far_m, ortho_half_width_m, ortho_half_height_m, lat_horiz]
    ortho_lat: vec4<f32>,
    // [ortho_right.xyz, min_shell_dist_m]
    ortho_right: vec4<f32>,
    // [ortho_up.xyz, tone_in_comp (1.0 or 0.0)]
    ortho_up: vec4<f32>,
    // [dome_w, dome_h, step_size (1, 2, or 4), flags (bit 0 = disable_aerial, bit 1 = is_ortho)]
    grid: vec4<u32>,
};

@group(0) @binding(0) var<uniform> dc: CloudDomeCompUniform;
@group(0) @binding(1) var dome_tex: texture_2d<f32>;
@group(0) @binding(2) var dome_depth_tex: texture_2d<f32>;
@group(1) @binding(0) var dome_resolved_depth: texture_2d<f32>;

@vertex
fn vs_clouds_dome_comp(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn dc_wrap_idx(i: i32, n: i32) -> i32 {
    return ((i % n) + n) % n;
}

@fragment
fn fs_clouds_dome_comp(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let full_dims = vec2<i32>(textureDimensions(dome_resolved_depth));
    let full_max = full_dims - vec2<i32>(1);
    let full_coord = clamp(vec2<i32>(clip.xy), vec2<i32>(0), full_max);
    let d_full = textureLoad(dome_resolved_depth, full_coord, 0).r;

    let u_px = clip.x * dc.cam_forward.w;
    let v_px = clip.y * dc.cam_right.w;
    let sx = 2.0 * u_px - 1.0;
    let sy = 1.0 - 2.0 * v_px;

    let near = dc.cam_up.w;
    var rd = dc.cam_forward.xyz;
    var t_scene = DC_MAX_DIST_M;
    var has_scene = false;

    if near > 0.0 {
        let raw_dir = dc.cam_forward.xyz + sx * dc.cam_right.xyz + sy * dc.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
        if d_full > 0.0 {
            has_scene = true;
            t_scene = min((near / d_full) * raw_len, DC_MAX_DIST_M);
        }
    } else if d_full > 0.0 {
        has_scene = true;
        t_scene = clamp(dc.ortho_lat.x * (1.0 - 2.0 * d_full), 0.0, DC_MAX_DIST_M);
    }

    if has_scene && t_scene < dc.ortho_lat.w * 0.0 + dc.ortho_right.w {
        discard;
    }

    let lat_horiz = dc.ortho_lat.w;
    let lat = asin(clamp(rd.z, -1.0, 1.0));
    let dome_w = i32(dc.grid.x);
    let dome_h = i32(dc.grid.y);
    let step = i32(max(dc.grid.z, 1u));
    let grid_w = dome_w / step;
    let grid_h = dome_h / step;
    let half_grid_h = grid_h / 2;
    let half_h_f = f32(dome_h) * 0.5;

    var py = 0.0;
    var y_min = 0;
    var y_max = grid_h - 1;
    if lat < lat_horiz {
        let denom = max(DC_FRAC_PI_2 + lat_horiz, 1.0e-6);
        let s = sqrt(clamp((lat_horiz - lat) / denom, 0.0, 1.0));
        py = clamp((1.0 - s) * half_h_f - 0.5, 0.0, half_h_f - 1.0);
        y_min = 0;
        y_max = half_grid_h - 1;
    } else {
        let denom = max(DC_FRAC_PI_2 - lat_horiz, 1.0e-6);
        let s = sqrt(clamp((lat - lat_horiz) / denom, 0.0, 1.0));
        py = clamp(half_h_f + s * half_h_f - 0.5, half_h_f, f32(dome_h - 1));
        y_min = half_grid_h;
        y_max = grid_h - 1;
    }

    var az = 0.0;
    if (rd.x * rd.x + rd.y * rd.y) > 1.0e-20 {
        az = atan2(rd.x, rd.y);
        if az < 0.0 {
            az = az + DC_TAU;
        }
    }
    let px = (az / DC_TAU) * f32(dome_w) - 0.5;
    let gx_f = px / f32(step);
    let gx0 = i32(floor(gx_f));
    let fx = gx_f - f32(gx0);
    let tx0 = dc_wrap_idx(gx0, grid_w) * step;
    let tx1 = dc_wrap_idx(gx0 + 1, grid_w) * step;

    let gy_f = py / f32(step);
    let gy0 = clamp(i32(floor(gy_f)), y_min, y_max);
    let gy1 = clamp(gy0 + 1, y_min, y_max);
    let fy = clamp(gy_f - f32(gy0), 0.0, 1.0);
    let ty0 = gy0 * step;
    let ty1 = gy1 * step;

    let c00 = textureLoad(dome_tex, vec2<i32>(tx0, ty0), 0);
    let c10 = textureLoad(dome_tex, vec2<i32>(tx1, ty0), 0);
    let c01 = textureLoad(dome_tex, vec2<i32>(tx0, ty1), 0);
    let c11 = textureLoad(dome_tex, vec2<i32>(tx1, ty1), 0);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let res = c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11;

    var l_cloud = max(res.xyz, vec3<f32>(0.0));
    let t_cloud = clamp(res.w, 0.0, 1.0);
    if t_cloud >= 0.9999 {
        discard;
    }

    let disable_aerial = (dc.grid.w & 1u) != 0u;
    let need_depth = has_scene || (aerial_is_on() && !disable_aerial);
    if need_depth {
        let d00 = textureLoad(dome_depth_tex, vec2<i32>(tx0, ty0), 0).r;
        let d10 = textureLoad(dome_depth_tex, vec2<i32>(tx1, ty0), 0).r;
        let d01 = textureLoad(dome_depth_tex, vec2<i32>(tx0, ty1), 0).r;
        let d11 = textureLoad(dome_depth_tex, vec2<i32>(tx1, ty1), 0).r;
        let op00 = w00 * max(1.0 - c00.w, 0.0);
        let op10 = w10 * max(1.0 - c10.w, 0.0);
        let op01 = w01 * max(1.0 - c01.w, 0.0);
        let op11 = w11 * max(1.0 - c11.w, 0.0);
        let op_sum = max(op00 + op10 + op01 + op11, 1.0e-5);
        let d_cloud = (d00 * op00 + d10 * op10 + d01 * op01 + d11 * op11) / op_sum;

        if has_scene && t_scene < d_cloud {
            discard;
        }
        if aerial_is_on() && !disable_aerial {
            let t_air = aerial_transmittance(rd.z, d_cloud);
            var u_air = u_px;
            if aerial.extra.y >= 0.5 {
                u_air = 1.0 - u_air;
            }
            let l_air = aerial_inscatter(u_air, v_px, d_cloud);
            l_cloud = l_cloud * t_air + l_air * (1.0 - t_cloud);
        }
    }

    l_cloud = hdr_cap_rgb(max(l_cloud, vec3<f32>(0.0)));
    if dc.ortho_up.w >= 0.5 {
        l_cloud = max(neutral_tone(l_cloud), vec3<f32>(0.0));
    }
    return vec4<f32>(l_cloud, t_cloud);
}
