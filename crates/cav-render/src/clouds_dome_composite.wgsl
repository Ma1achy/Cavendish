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
    // [dome_w, dome_h, step_size (1, 2, or 4), flags (bit 0 = disable_aerial)]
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

fn dc_fast_aerial_transmittance(dir_z: f32, distance_m: f32) -> vec3<f32> {
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(1.0);
    }
    let ground_r = aerial.depth.w;
    let h0 = max(aerial.depth.z, 0.0);
    let r = ground_r + h0;
    let dg0 = h0 * (2.0 * ground_r + h0);
    let t = 0.5 * d;
    let dg = max(0.0, dg0 + t * (2.0 * r * dir_z + t));
    let h = dg / (sqrt(ground_r * ground_r + dg) + ground_r);
    let dr = exp(-h * aerial.rayleigh.w);
    let dm = exp(-h * aerial.mie_ext.w);
    let doz = max(0.0, 1.0 - abs(h - aerial.ozone.w) * aerial.extra.x);
    let ext = aerial.rayleigh.xyz * dr + aerial.mie_ext.xyz * dm + aerial.ozone.xyz * doz;
    return exp(-ext * d);
}

fn dc_fast_aerial_inscatter(u: f32, v: f32, distance_m: f32) -> vec3<f32> {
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
        let iz = min(u32(round(pz)), AERIAL_LUT_SIDE - 1u);
        raw = aerial_bilerp_slice(i0, j0, fx, fy, iz);
    }
    return max(raw, vec3<f32>(0.0)) * aerial.viewport.w;
}

@fragment
fn fs_clouds_dome_comp(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let u_px = clip.x * dc.cam_forward.w;
    let v_px = clip.y * dc.cam_right.w;
    let sx = 2.0 * u_px - 1.0;
    let sy = 1.0 - 2.0 * v_px;

    let near = dc.cam_up.w;
    var rd = dc.cam_forward.xyz;
    var t_scene = DC_MAX_DIST_M;
    var has_scene = false;

    let full_dims = vec2<i32>(textureDimensions(dome_resolved_depth));
    let full_max = full_dims - vec2<i32>(1);
    let full_coord = clamp(vec2<i32>(clip.xy), vec2<i32>(0), full_max);
    let d_full = textureLoad(dome_resolved_depth, full_coord, 0).r;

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

    if has_scene && t_scene < dc.ortho_right.w {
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
    let need_aerial = aerial_is_on() && !disable_aerial;
    if has_scene || need_aerial {
        let near_tx = dc_wrap_idx(select(gx0, gx0 + 1, fx >= 0.5), grid_w) * step;
        let near_ty = clamp(select(gy0, gy1, fy >= 0.5), y_min, y_max) * step;
        let d_cloud = textureLoad(dome_depth_tex, vec2<i32>(near_tx, near_ty), 0).r;

        if has_scene && t_scene < d_cloud {
            discard;
        }
        if need_aerial {
            var u_air = u_px;
            if aerial.extra.y >= 0.5 {
                u_air = 1.0 - u_air;
            }
            var t_air = vec3<f32>(1.0);
            var l_air = vec3<f32>(0.0);
            if step >= 4 {
                t_air = dc_fast_aerial_transmittance(rd.z, d_cloud);
                l_air = dc_fast_aerial_inscatter(u_air, v_px, d_cloud);
            } else {
                t_air = aerial_transmittance(rd.z, d_cloud);
                l_air = aerial_inscatter(u_air, v_px, d_cloud);
            }
            l_cloud = l_cloud * t_air + l_air * (1.0 - t_cloud);
            if height_fog_is_on() {
                let z0 = select(
                    aerial.height_fog1.x + (sx * dc.ortho_right.z * dc.ortho_lat.y + sy * dc.ortho_up.z * dc.ortho_lat.z),
                    aerial.height_fog1.x,
                    near > 0.0,
                );
                l_cloud = aerial_apply_height_fog_premul(l_cloud, 1.0 - t_cloud, rd, z0, d_cloud);
            }
        }
    }

    l_cloud = hdr_cap_rgb(max(l_cloud, vec3<f32>(0.0)));
    if dc.ortho_up.w >= 0.5 {
        l_cloud = max(neutral_tone(l_cloud), vec3<f32>(0.0));
    }
    return vec4<f32>(l_cloud, t_cloud);
}
