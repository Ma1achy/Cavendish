// Cavendish S21 / TASK-S21-35, TASK-S21-36 & TASK-S21-37: Shared 2-level hierarchical voxel DDA
// volumetric cloud physics (`clouds_march.wgsl`, `clouds_shadow_map.wgsl`,
// `clouds_dome_march.wgsl`, and `clouds_reproject.wgsl`).
//
// Assumes `@group(0)` binds `CloudC2Uniform` and the Schneider-Vos `128^3` / `32^3` / `256^2`
// cloud noise & weather textures.

const C2_PI: f32 = 3.14159265358979323846;
const C2_TAU: f32 = 6.28318530717958647692;
const C2_FRAC_PI_2: f32 = 1.57079632679489661923;
const C2_MAX_DIST_M: f32 = 45000.0;
const C2_SHAPE_SIDE: i32 = 128;
const C2_EROSION_SIDE: i32 = 32;
const C2_WEATHER_SIDE: i32 = 256;
const C2_MACRO_CELLS: f32 = 4.0;

struct CloudC2Uniform {
    // [cam_forward.xyz, inv_half_width]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.xyz, inv_half_height]
    cam_right: vec4<f32>,
    // [cam_up_scaled.xyz, near_m]
    cam_up: vec4<f32>,
    // [eye.xyz, ortho_far_m]
    eye_far: vec4<f32>,
    // [ortho_right.xyz, ortho_half_width_m]
    ortho_right: vec4<f32>,
    // [ortho_up.xyz, ortho_half_height_m]
    ortho_up: vec4<f32>,
    // [base_altitude_m, thickness_m, ground_radius_m, observer_height_m]
    shell: vec4<f32>,
    // [voxel_pitch_u, voxel_pitch_v, voxel_pitch_z, domain_size_m]
    pitch_dom: vec4<f32>,
    // [basis_u.x, basis_u.y, origin_wrapped_u, origin_wrapped_v]
    basis_orig: vec4<f32>,
    // [shear_offset_u, shear_offset_v, weather_cell_m, extinction_per_m]
    shear_ext: vec4<f32>,
    // [boil_z_a, boil_z_b, boil_blend, updraft_offset_m]
    boil: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, single_scatter_albedo]
    sun_albedo: vec4<f32>,
    // [sun_irradiance_cloud.r, g, b, powder_strength]
    sun_irrad: vec4<f32>,
    // [sky_ambient_top.r, g, b, wrenninge_a]
    sky_top: vec4<f32>,
    // [sky_ambient_bottom.r, g, b, wrenninge_b]
    sky_bot: vec4<f32>,
    // [g0, g1, w, wrenninge_c]
    phase_wren: vec4<f32>,
    // [full_width, full_height, half_width, half_height]
    dims: vec4<u32>,
    // [cloud_type_code, flags (bit 0 = enabled, bit 1 = binary_pop, bit 2 = disable_aerial), max_fine_steps, wrenninge_octaves]
    counts: vec4<u32>,
};

struct C2MarchHit {
    l_acc: vec3<f32>,
    t_beam: f32,
    d_cloud: f32,
};

@group(0) @binding(0) var<uniform> c2: CloudC2Uniform;
@group(0) @binding(1) var cloud_shape_tex: texture_3d<f32>;
@group(0) @binding(2) var cloud_erosion_tex: texture_3d<f32>;
@group(0) @binding(3) var cloud_weather_tex: texture_2d<f32>;

fn c2_remap(val: f32, old_min: f32, old_max: f32, new_min: f32, new_max: f32) -> f32 {
    let denom = max(old_max - old_min, 1.0e-5);
    return new_min + ((val - old_min) / denom) * (new_max - new_min);
}

fn c2_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let mu = clamp(cos_theta, -1.0, 1.0);
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1.0e-5);
    return (1.0 - g2) / (4.0 * C2_PI * denom * sqrt(denom));
}

fn c2_dual_lobe_hg(cos_theta: f32, g0: f32, g1: f32, w: f32) -> f32 {
    let wt = clamp(w, 0.0, 1.0);
    return (1.0 - wt) * c2_hg(cos_theta, g0) + wt * c2_hg(cos_theta, g1);
}

fn c2_analytic_step(scatter_source: f32, sigma_t: f32, ds: f32) -> f32 {
    if ds <= 0.0 || scatter_source <= 0.0 {
        return 0.0;
    }
    let tau = sigma_t * ds;
    if tau < 1.0e-4 {
        return scatter_source * ds * (1.0 - 0.5 * tau);
    }
    return scatter_source * (1.0 - exp(-tau)) / sigma_t;
}

fn c2_beer_powder(tau_sun: f32, cos_theta: f32, strength: f32) -> f32 {
    let k = clamp(strength, 0.0, 0.9);
    let back_weight = 0.5 + 0.5 * (1.0 - clamp(cos_theta, -1.0, 1.0));
    return clamp(1.0 - k * exp(-2.0 * max(tau_sun, 0.0)) * back_weight, 0.05, 1.0);
}

fn c2_vertical_profile(cloud_type: u32, y: f32) -> f32 {
    let yn = clamp(y, 0.0, 1.0);
    if cloud_type == 0u {
        return smoothstep(0.0, 0.26, yn) * (1.0 - smoothstep(0.45, 1.0, yn));
    }
    if cloud_type == 1u {
        return smoothstep(0.0, 0.24, yn) * (1.0 - smoothstep(0.70, 1.0, yn));
    }
    if cloud_type == 2u {
        return smoothstep(0.0, 0.16, yn) * (1.0 - smoothstep(0.74, 1.0, yn));
    }
    if cloud_type == 3u {
        return smoothstep(0.0, 0.25, yn) * (1.0 - smoothstep(0.65, 1.0, yn));
    }
    if cloud_type == 4u {
        return pow(max(sin(C2_PI * yn), 0.0), 0.8);
    }
    let base_turret = smoothstep(0.0, 0.08, yn) * (1.0 - smoothstep(0.68, 0.85, yn));
    let anvil = smoothstep(0.74, 0.84, yn) * (1.0 - smoothstep(0.90, 1.0, yn));
    return min(base_turret + 0.90 * anvil, 1.0);
}

fn c2_wrap_idx(i: i32, side: i32) -> i32 {
    return ((i % side) + side) % side;
}

fn c2_sample_shape_128(uvw: vec3<f32>) -> vec4<f32> {
    let sf = f32(C2_SHAPE_SIDE);
    let p = (uvw - floor(uvw)) * sf - vec3<f32>(0.5);
    let i0 = vec3<i32>(floor(p));
    let f = p - vec3<f32>(i0);
    let x0 = c2_wrap_idx(i0.x, C2_SHAPE_SIDE);
    let x1 = c2_wrap_idx(i0.x + 1, C2_SHAPE_SIDE);
    let y0 = c2_wrap_idx(i0.y, C2_SHAPE_SIDE);
    let y1 = c2_wrap_idx(i0.y + 1, C2_SHAPE_SIDE);
    let z0 = c2_wrap_idx(i0.z, C2_SHAPE_SIDE);
    let z1 = c2_wrap_idx(i0.z + 1, C2_SHAPE_SIDE);

    let c000 = textureLoad(cloud_shape_tex, vec3<i32>(x0, y0, z0), 0);
    let c100 = textureLoad(cloud_shape_tex, vec3<i32>(x1, y0, z0), 0);
    let c010 = textureLoad(cloud_shape_tex, vec3<i32>(x0, y1, z0), 0);
    let c110 = textureLoad(cloud_shape_tex, vec3<i32>(x1, y1, z0), 0);
    let c001 = textureLoad(cloud_shape_tex, vec3<i32>(x0, y0, z1), 0);
    let c101 = textureLoad(cloud_shape_tex, vec3<i32>(x1, y0, z1), 0);
    let c011 = textureLoad(cloud_shape_tex, vec3<i32>(x0, y1, z1), 0);
    let c111 = textureLoad(cloud_shape_tex, vec3<i32>(x1, y1, z1), 0);

    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

fn c2_sample_shape_128_nearest(uvw: vec3<f32>) -> vec4<f32> {
    let sf = f32(C2_SHAPE_SIDE);
    let p = (uvw - floor(uvw)) * sf;
    let i0 = vec3<i32>(floor(p));
    let x0 = c2_wrap_idx(i0.x, C2_SHAPE_SIDE);
    let y0 = c2_wrap_idx(i0.y, C2_SHAPE_SIDE);
    let z0 = c2_wrap_idx(i0.z, C2_SHAPE_SIDE);
    return textureLoad(cloud_shape_tex, vec3<i32>(x0, y0, z0), 0);
}

fn c2_sample_erosion_32_nearest(uvw: vec3<f32>) -> vec3<f32> {
    let sf = f32(C2_EROSION_SIDE);
    let p = (uvw - floor(uvw)) * sf;
    let i0 = vec3<i32>(floor(p));
    let x0 = c2_wrap_idx(i0.x, C2_EROSION_SIDE);
    let y0 = c2_wrap_idx(i0.y, C2_EROSION_SIDE);
    let z0 = c2_wrap_idx(i0.z, C2_EROSION_SIDE);
    return textureLoad(cloud_erosion_tex, vec3<i32>(x0, y0, z0), 0).xyz;
}

fn c2_sample_erosion_32(uvw: vec3<f32>) -> vec3<f32> {
    let sf = f32(C2_EROSION_SIDE);
    let p = (uvw - floor(uvw)) * sf - vec3<f32>(0.5);
    let i0 = vec3<i32>(floor(p));
    let f = p - vec3<f32>(i0);
    let x0 = c2_wrap_idx(i0.x, C2_EROSION_SIDE);
    let x1 = c2_wrap_idx(i0.x + 1, C2_EROSION_SIDE);
    let y0 = c2_wrap_idx(i0.y, C2_EROSION_SIDE);
    let y1 = c2_wrap_idx(i0.y + 1, C2_EROSION_SIDE);
    let z0 = c2_wrap_idx(i0.z, C2_EROSION_SIDE);
    let z1 = c2_wrap_idx(i0.z + 1, C2_EROSION_SIDE);

    let c000 = textureLoad(cloud_erosion_tex, vec3<i32>(x0, y0, z0), 0).xyz;
    let c100 = textureLoad(cloud_erosion_tex, vec3<i32>(x1, y0, z0), 0).xyz;
    let c010 = textureLoad(cloud_erosion_tex, vec3<i32>(x0, y1, z0), 0).xyz;
    let c110 = textureLoad(cloud_erosion_tex, vec3<i32>(x1, y1, z0), 0).xyz;
    let c001 = textureLoad(cloud_erosion_tex, vec3<i32>(x0, y0, z1), 0).xyz;
    let c101 = textureLoad(cloud_erosion_tex, vec3<i32>(x1, y0, z1), 0).xyz;
    let c011 = textureLoad(cloud_erosion_tex, vec3<i32>(x0, y1, z1), 0).xyz;
    let c111 = textureLoad(cloud_erosion_tex, vec3<i32>(x1, y1, z1), 0).xyz;

    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

fn c2_sample_weather_256(u_m: f32, v_m: f32) -> vec4<f32> {
    let cell = c2.shear_ext.z;
    let ix = c2_wrap_idx(i32(floor(u_m / cell)), C2_WEATHER_SIDE);
    let iy = c2_wrap_idx(i32(floor(v_m / cell)), C2_WEATHER_SIDE);
    return textureLoad(cloud_weather_tex, vec2<i32>(ix, iy), 0);
}

fn c2_sample_cheap_mode(pos_uvz: vec3<f32>, y_norm: f32, nearest: bool) -> f32 {
    if y_norm <= 0.0 || y_norm >= 1.0 {
        return 0.0;
    }
    let shear_f = pow(y_norm, 1.4);
    let u_s = pos_uvz.x - c2.shear_ext.x * shear_f;
    let v_s = pos_uvz.y - c2.shear_ext.y * shear_f;
    let w = c2_sample_weather_256(u_s, v_s);
    var anvil_boost = 0.0;
    if c2.counts.x == 5u && y_norm > 0.78 {
        anvil_boost = 0.45 * smoothstep(0.76, 0.88, y_norm);
    }
    let cov = clamp(w.x + anvil_boost, 0.0, 1.0);
    if cov <= 0.0 {
        return 0.0;
    }
    let top_mod = max(w.w, 0.25);
    let shape_scale = 1.0 / max(c2.pitch_dom.w, 1.0);
    let base_uvw = vec3<f32>(
        u_s * shape_scale * 1.5,
        v_s * shape_scale * 1.5,
        0.18 + c2.boil.w * 0.0002,
    );
    var sb = vec4<f32>(0.0);
    if nearest {
        sb = c2_sample_shape_128_nearest(base_uvw);
    } else {
        sb = c2_sample_shape_128(base_uvw);
    }
    let base_var = mix(sb.x, sb.y, 0.55);
    var lift_amp = 0.22;
    if c2.counts.x == 1u || c2.counts.x == 3u {
        lift_amp = 0.16;
    }
    if c2.counts.x == 2u || c2.counts.x == 4u {
        lift_amp = 0.06;
    }
    let base_lift = lift_amp * (1.0 - 0.35 * cov) * smoothstep(0.15, 0.85, base_var);
    let span = max(top_mod - base_lift, 0.22);
    let y_scaled = clamp((y_norm - base_lift) / span, 0.0, 1.0);
    if y_norm <= base_lift || y_scaled >= 1.0 {
        return 0.0;
    }
    let h_prof = c2_vertical_profile(c2.counts.x, y_scaled);
    if h_prof <= 1.0e-4 {
        return 0.0;
    }
    let uvw = vec3<f32>(
        u_s * shape_scale * 2.0,
        v_s * shape_scale * 2.0,
        y_scaled * 0.5 + c2.boil.w * 0.0005,
    );
    var s = vec4<f32>(0.0);
    if nearest {
        s = c2_sample_shape_128_nearest(uvw);
    } else {
        s = c2_sample_shape_128(uvw);
    }
    let low_fbm = 0.625 * s.y + 0.25 * s.z + 0.125 * s.w;
    let base_shape = clamp(c2_remap(s.x, -(1.0 - low_fbm), 1.0, 0.0, 1.0), 0.0, 1.0);
    let shaped = base_shape * h_prof;
    let edge_soft = smoothstep(0.0, 0.30, y_scaled);
    let threshold = clamp(1.0 - cov * mix(0.68, 0.88, edge_soft), 0.10, 0.96);
    return clamp(c2_remap(shaped, threshold, 1.0, 0.0, 1.0), 0.0, 1.0);
}

fn c2_sample_cheap(pos_uvz: vec3<f32>, y_norm: f32) -> f32 {
    return c2_sample_cheap_mode(pos_uvz, y_norm, false);
}

fn c2_sample_full_mode(pos_uvz: vec3<f32>, y_norm: f32, cheap: f32, nearest: bool) -> f32 {
    if cheap <= 0.0 {
        return 0.0;
    }
    let shear_f = pow(y_norm, 1.4);
    let u_s = pos_uvz.x - c2.shear_ext.x * shear_f;
    let v_s = pos_uvz.y - c2.shear_ext.y * shear_f;
    let inv_erode = 1.0 / 1200.0;
    let z_shift = (pos_uvz.z - c2.boil.w) * inv_erode;
    let uvw_a = vec3<f32>(u_s * inv_erode + c2.boil.x, v_s * inv_erode, z_shift + c2.boil.x);
    let uvw_b = vec3<f32>(u_s * inv_erode + c2.boil.y, v_s * inv_erode, z_shift + c2.boil.y);
    var e = vec3<f32>(0.0);
    if nearest {
        e = mix(c2_sample_erosion_32_nearest(uvw_a), c2_sample_erosion_32_nearest(uvw_b), c2.boil.z);
    } else {
        e = mix(c2_sample_erosion_32(uvw_a), c2_sample_erosion_32(uvw_b), c2.boil.z);
    }
    let erod_fbm = 0.625 * e.x + 0.25 * e.y + 0.125 * e.z;
    let erod_mod = (1.0 - erod_fbm) * (0.35 + 0.65 * y_norm);
    let eroded = clamp(c2_remap(cheap, erod_mod * 0.45, 1.0, 0.0, 1.0), 0.0, 1.0);
    var density_frac = eroded;
    if (c2.counts.y & 2u) != 0u {
        density_frac = select(0.0, 1.0, eroded > 0.35);
    }
    var anvil_scale = 1.0;
    if c2.counts.x == 5u && y_norm > 0.78 {
        anvil_scale = 0.35;
    }
    return c2.shear_ext.w * anvil_scale * density_frac;
}

fn c2_sample_full(pos_uvz: vec3<f32>, y_norm: f32, cheap: f32) -> f32 {
    return c2_sample_full_mode(pos_uvz, y_norm, cheap, (c2.counts.y & 8u) != 0u);
}

fn c2_cone_light_optical_depth_mode(pos_uvz: vec3<f32>, nearest: bool) -> f32 {
    let sun_u = c2.sun_albedo.x * c2.basis_orig.x + c2.sun_albedo.y * c2.basis_orig.y;
    let sun_v = -c2.sun_albedo.x * c2.basis_orig.y + c2.sun_albedo.y * c2.basis_orig.x;
    let sun_uvz = vec3<f32>(sun_u, sun_v, c2.sun_albedo.z);
    let step_base = max(c2.pitch_dom.x, c2.pitch_dom.z);

    let offsets = array<vec3<f32>, 6>(
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.35, 0.0, 0.15),
        vec3<f32>(-0.25, 0.30, 0.10),
        vec3<f32>(-0.20, -0.32, 0.20),
        vec3<f32>(0.25, -0.25, -0.15),
        vec3<f32>(0.05, 0.05, 0.0),
    );
    let mults = array<f32, 6>(0.6, 1.3, 2.2, 3.3, 4.6, 10.5);
    let ds_mults = array<f32, 6>(0.8, 0.7, 0.9, 1.1, 1.3, 3.0);

    var tau = 0.0;
    if nearest {
        let f_idxs = array<u32, 3>(0u, 2u, 5u);
        let f_ds = array<f32, 3>(1.5, 2.5, 4.0);
        for (var k = 0u; k < 3u; k = k + 1u) {
            let m = f_idxs[k];
            let dist = mults[m] * step_base;
            let cone_r = select(0.10, 0.28, m < 5u) * dist;
            let p = pos_uvz + sun_uvz * dist + offsets[m] * cone_r;
            let y_norm = (p.z - c2.shell.x) / c2.shell.y;
            if y_norm > 0.0 && y_norm < 1.0 {
                let d_cheap = c2_sample_cheap_mode(p, y_norm, true);
                tau = tau + d_cheap * c2.shear_ext.w * 0.75 * (step_base * f_ds[k]);
            }
        }
        return tau;
    }
    for (var m = 0u; m < 6u; m = m + 1u) {
        let dist = mults[m] * step_base;
        let cone_r = select(0.10, 0.28, m < 5u) * dist;
        let p = pos_uvz + sun_uvz * dist + offsets[m] * cone_r;
        let y_norm = (p.z - c2.shell.x) / c2.shell.y;
        if y_norm > 0.0 && y_norm < 1.0 {
            let d_cheap = c2_sample_cheap_mode(p, y_norm, false);
            tau = tau + d_cheap * c2.shear_ext.w * 0.75 * (step_base * ds_mults[m]);
        }
    }
    return tau;
}

fn c2_hit_sphere(r0: f32, h0: f32, ground_r: f32, b: f32, h_shell: f32) -> vec3<f32> {
    let r_s = ground_r + h_shell;
    let c_term = (h0 - h_shell) * (r0 + r_s);
    let disc = b * b - c_term;
    if disc < 0.0 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let s = sqrt(disc);
    if c_term < 0.0 {
        let t_neg = select(c_term / (s - b), -b - s, b >= 0.0);
        let t_far = select(-b + s, (-c_term) / (s + b), b >= 0.0);
        return vec3<f32>(t_neg, t_far, 1.0);
    }
    let t0 = select(c_term / (s - b), -b - s, b >= 0.0);
    let t1 = select(-b + s, (-c_term) / (s + b), b >= 0.0);
    return vec3<f32>(min(t0, t1), max(t0, t1), 1.0);
}

fn c2_intersect_shell(h0_in: f32, rd_z: f32, max_t: f32) -> vec3<f32> {
    let z_base = c2.shell.x;
    let z_top = z_base + c2.shell.y;
    if z_top <= z_base || max_t <= 0.0 {
        return vec3<f32>(0.0);
    }
    let ground_r = c2.shell.z;
    let h0 = max(h0_in, 0.0);
    let r0 = ground_r + h0;
    let b = r0 * rd_z;

    let hb = c2_hit_sphere(r0, h0, ground_r, b, z_base);
    let ht = c2_hit_sphere(r0, h0, ground_r, b, z_top);
    if h0 < z_base {
        if hb.z < 0.5 || ht.z < 0.5 {
            return vec3<f32>(0.0);
        }
        let enter = max(hb.y, 0.0);
        let exit = min(ht.y, max_t);
        if exit > enter {
            return vec3<f32>(enter, exit, 1.0);
        }
        return vec3<f32>(0.0);
    }
    if h0 <= z_top {
        if ht.z < 0.5 {
            return vec3<f32>(0.0);
        }
        var exit = min(ht.y, max_t);
        if hb.z > 0.5 && hb.x > 0.0 {
            exit = min(exit, hb.x);
        }
        if exit > 0.0 {
            return vec3<f32>(0.0, exit, 1.0);
        }
        return vec3<f32>(0.0);
    }
    if ht.z < 0.5 {
        return vec3<f32>(0.0);
    }
    let enter = max(ht.x, 0.0);
    var exit = min(ht.y, max_t);
    if hb.z > 0.5 && hb.x > enter {
        exit = min(exit, hb.x);
    }
    if exit > enter {
        return vec3<f32>(enter, exit, 1.0);
    }
    return vec3<f32>(0.0);
}

fn c2_march_volume(ro_rel: vec3<f32>, rd: vec3<f32>, t_scene: f32) -> C2MarchHit {
    if (c2.counts.y & 1u) == 0u {
        return C2MarchHit(vec3<f32>(0.0), 1.0, 0.0);
    }
    let h0_ray = max(c2.shell.w + ro_rel.z, 0.0);
    let hit = c2_intersect_shell(h0_ray, rd.z, t_scene);
    if hit.z < 0.5 {
        return C2MarchHit(vec3<f32>(0.0), 1.0, 0.0);
    }
    let t_enter = hit.x;
    let t_exit = hit.y;

    let bu = c2.basis_orig.xy;
    let bv = vec2<f32>(-bu.y, bu.x);
    let ro_u = ro_rel.x * bu.x + ro_rel.y * bu.y + c2.basis_orig.z;
    let ro_v = ro_rel.x * bv.x + ro_rel.y * bv.y + c2.basis_orig.w;
    let ro_z = c2.shell.w + ro_rel.z;
    let rd_u = rd.x * bu.x + rd.y * bu.y;
    let rd_v = rd.x * bv.x + rd.y * bv.y;
    let rd_z = rd.z;

    let du = c2.pitch_dom.x;
    let dv = c2.pitch_dom.y;
    let dz = c2.pitch_dom.z;
    let m_du = du * C2_MACRO_CELLS;
    let m_dv = dv * C2_MACRO_CELLS;
    let m_dz = dz * C2_MACRO_CELLS;

    let inv_du = select(select(-1.0e7, 1.0e7, rd_u >= 0.0), 1.0 / rd_u, abs(rd_u) > 1.0e-7);
    let inv_dv = select(select(-1.0e7, 1.0e7, rd_v >= 0.0), 1.0 / rd_v, abs(rd_v) > 1.0e-7);
    let inv_dz = select(select(-1.0e7, 1.0e7, rd_z >= 0.0), 1.0 / rd_z, abs(rd_z) > 1.0e-7);
    let step_u = select(-1, 1, rd_u >= 0.0);
    let step_v = select(-1, 1, rd_v >= 0.0);
    let step_z = select(-1, 1, rd_z >= 0.0);

    let cos_theta = clamp(dot(rd, c2.sun_albedo.xyz), -1.0, 1.0);
    let w_a = c2.sky_top.w;
    let w_b = c2.sky_bot.w;
    let w_c = c2.phase_wren.w;
    let b_pow = vec3<f32>(1.0, w_b, w_b * w_b);
    let a_pow = vec3<f32>(1.0, w_a, w_a * w_a);
    let p0 = c2_dual_lobe_hg(cos_theta, c2.phase_wren.x, c2.phase_wren.y, c2.phase_wren.z);
    let p1 = c2_dual_lobe_hg(cos_theta, c2.phase_wren.x * w_c, c2.phase_wren.y * w_c, c2.phase_wren.z);
    let p2 = c2_dual_lobe_hg(cos_theta, c2.phase_wren.x * w_c * w_c, c2.phase_wren.y * w_c * w_c, c2.phase_wren.z);
    let phase_oct = vec3<f32>(p0, p1, p2);

    var l_acc = vec3<f32>(0.0);
    var t_beam = 1.0;
    var t_oct = vec3<f32>(1.0);
    var depth_sum = 0.0;

    let eps_t = 1.0e-3;
    let start_p = vec3<f32>(
        ro_u + (t_enter + eps_t) * rd_u,
        ro_v + (t_enter + eps_t) * rd_v,
        ro_z + (t_enter + eps_t) * rd_z,
    );
    var mu = i32(floor(start_p.x / m_du));
    var mv = i32(floor(start_p.y / m_dv));
    var mz = i32(floor(start_p.z / m_dz));

    var m_tmax_u = (f32(mu + select(0, 1, step_u > 0)) * m_du - ro_u) * inv_du;
    var m_tmax_v = (f32(mv + select(0, 1, step_v > 0)) * m_dv - ro_v) * inv_dv;
    var m_tmax_z = (f32(mz + select(0, 1, step_z > 0)) * m_dz - ro_z) * inv_dz;
    let m_tdelta_u = abs(m_du * inv_du);
    let m_tdelta_v = abs(m_dv * inv_dv);
    let m_tdelta_z = abs(m_dz * inv_dz);

    var t_curr = t_enter;
    var fine_steps = 0u;
    var macro_steps = 0u;
    let max_fine = c2.counts.z;
    let ground_r = c2.shell.z;
    let omega_0 = c2.sun_albedo.w;
    let ext_ref = max(c2.shear_ext.w, 1.0e-4);
    let fast_slice = (c2.counts.y & 8u) != 0u;
    let t_stop = select(0.005, 0.02, fast_slice);

    let max_macro = select(64u, 48u, fast_slice);

    while t_curr < t_exit && t_beam > t_stop && fine_steps < max_fine && macro_steps < max_macro {
        macro_steps = macro_steps + 1u;
        let t_macro_next = min(min(m_tmax_u, m_tmax_v), min(m_tmax_z, t_exit));
        let mc_u = (f32(mu) + 0.5) * m_du;
        let mc_v = (f32(mv) + 0.5) * m_dv;
        let mc_z = (f32(mz) + 0.5) * m_dz;
        let drop = (t_curr * t_curr) / (2.0 * ground_r);
        let y_mid = ((mc_z - drop) - c2.shell.x) / c2.shell.y;

        var cov_macro = 0.0;
        if y_mid >= -0.35 && y_mid <= 1.35 {
            let w0 = c2_sample_weather_256(mc_u, mc_v).x;
            let w1 = c2_sample_weather_256(mc_u - 0.4 * m_du, mc_v).x;
            let w2 = c2_sample_weather_256(mc_u + 0.4 * m_du, mc_v).x;
            let w3 = c2_sample_weather_256(mc_u, mc_v - 0.4 * m_dv).x;
            let w4 = c2_sample_weather_256(mc_u, mc_v + 0.4 * m_dv).x;
            cov_macro = max(max(w0, max(w1, w2)), max(w3, w4));
        }
        let anvil_maybe = c2.counts.x == 5u && y_mid > 0.65 && y_mid <= 1.35;

        if (cov_macro > 0.0 || anvil_maybe) && t_macro_next > t_curr {
            let fp = vec3<f32>(
                ro_u + (t_curr + eps_t) * rd_u,
                ro_v + (t_curr + eps_t) * rd_v,
                ro_z + (t_curr + eps_t) * rd_z,
            );
            var iu = i32(floor(fp.x / du));
            var iv = i32(floor(fp.y / dv));
            var iz = i32(floor(fp.z / dz));
            var f_tmax_u = (f32(iu + select(0, 1, step_u > 0)) * du - ro_u) * inv_du;
            var f_tmax_v = (f32(iv + select(0, 1, step_v > 0)) * dv - ro_v) * inv_dv;
            var f_tmax_z = (f32(iz + select(0, 1, step_z > 0)) * dz - ro_z) * inv_dz;
            let f_tdelta_u = abs(du * inv_du);
            let f_tdelta_v = abs(dv * inv_dv);
            let f_tdelta_z = abs(dz * inv_dz);

            var ft = t_curr;
            var last_face = vec3<f32>(0.0, 0.0, select(1.0, -1.0, rd_z >= 0.0));
            var prev_solid = false;
            while ft < t_macro_next && t_beam > t_stop && fine_steps < max_fine {
                fine_steps = fine_steps + 1u;
                let ft_next = min(min(f_tmax_u, f_tmax_v), min(f_tmax_z, t_macro_next));
                let ds = max(ft_next - ft, 0.0);
                var step_solid = false;
                if ds > 1.0e-4 {
                    let cu = (f32(iu) + 0.5) * du;
                    let cv = (f32(iv) + 0.5) * dv;
                    let cz = (f32(iz) + 0.5) * dz;
                    let t_mid = 0.5 * (ft + ft_next);
                    let h_drop = (t_mid * t_mid) / (2.0 * ground_r);
                    let cell_pos = vec3<f32>(cu, cv, cz - h_drop);
                    let y_norm = (cell_pos.z - c2.shell.x) / c2.shell.y;
                    let cheap = c2_sample_cheap_mode(cell_pos, y_norm, fast_slice);
                    if cheap > 0.0 {
                        let sigma_t = c2_sample_full(cell_pos, y_norm, cheap);
                        if sigma_t > 1.0e-5 {
                            step_solid = true;
                            let tau_sun = c2_cone_light_optical_depth_mode(cell_pos, fast_slice);
                            let powder = c2_beer_powder(tau_sun, cos_theta, c2.sun_irrad.w);
                            let tr_beam = exp(-sigma_t * ds);
                            let w_step = t_beam * (1.0 - tr_beam);
                            depth_sum = depth_sum + w_step * t_mid;

                            let n_world = vec3<f32>(
                                last_face.x * bu.x + last_face.y * bv.x,
                                last_face.x * bu.y + last_face.y * bv.y,
                                last_face.z,
                            );
                            let alpha_face = clamp(sigma_t / ext_ref, 0.0, 1.0);
                            let face_weight = smoothstep(0.05, 0.65, alpha_face);
                            let bottom_damp = mix(0.50, 1.0, smoothstep(-0.8, 0.0, n_world.z));
                            let sun_face = 0.92 + 0.18 * dot(n_world, c2.sun_albedo.xyz) * bottom_damp;

                            var bevel_ao = 1.0;
                            if !fast_slice && alpha_face > 0.25 && c2.counts.x != 2u {
                                var bevel = 1.0;
                                if !prev_solid {
                                    let hit_p = vec3<f32>(
                                        ro_u + ft * rd_u,
                                        ro_v + ft * rd_v,
                                        ro_z + ft * rd_z,
                                    );
                                    let fuv = vec3<f32>(
                                        fract(hit_p.x / du),
                                        fract(hit_p.y / dv),
                                        fract(hit_p.z / dz),
                                    );
                                    var edge = 0.5;
                                    if abs(last_face.x) > 0.5 {
                                        edge = min(min(fuv.y, 1.0 - fuv.y), min(fuv.z, 1.0 - fuv.z));
                                    } else if abs(last_face.y) > 0.5 {
                                        edge = min(min(fuv.x, 1.0 - fuv.x), min(fuv.z, 1.0 - fuv.z));
                                    } else {
                                        edge = min(min(fuv.x, 1.0 - fuv.x), min(fuv.y, 1.0 - fuv.y));
                                    }
                                    bevel = 0.90 + 0.10 * smoothstep(0.0, 0.08, edge);
                                }
                                let up_n = c2_sample_cheap_mode(
                                    cell_pos + vec3<f32>(0.0, 0.0, dz),
                                    y_norm + dz / c2.shell.y,
                                    fast_slice,
                                );
                                let occ = clamp(1.0 - 0.18 * up_n, 0.78, 1.0);
                                bevel_ao = mix(1.0, bevel * occ, face_weight);
                            }
                            let face_mod = (1.0 + (sun_face - 1.0) * 0.45 * face_weight) * bevel_ao;

                            let n_oct = min(c2.counts.w, 3u);
                            for (var oct = 0u; oct < n_oct; oct = oct + 1u) {
                                let sigma_n = sigma_t * b_pow[oct];
                                let tr_n = exp(-sigma_n * ds);
                                let factor = a_pow[oct]
                                    * omega_0
                                    * sigma_t
                                    * phase_oct[oct]
                                    * exp(-b_pow[oct] * tau_sun)
                                    * powder
                                    * face_mod;
                                let step_int = c2_analytic_step(factor, sigma_n, ds);
                                l_acc = l_acc + c2.sun_irrad.xyz * (t_oct[oct] * step_int);
                                t_oct[oct] = t_oct[oct] * tr_n;
                            }

                            let amb_step = c2_analytic_step(omega_0 * sigma_t * face_mod, sigma_t, ds);
                            let up_mix = clamp(
                                (0.35 + 0.65 * y_norm) * (0.92 + 0.08 * n_world.z * face_weight),
                                0.0,
                                1.0,
                            );
                            let amb = mix(c2.sky_bot.xyz, c2.sky_top.xyz, up_mix);
                            l_acc = l_acc + amb * (t_beam * amb_step);
                            t_beam = t_beam * tr_beam;
                        }
                    }
                }

                ft = ft_next;
                prev_solid = step_solid;
                if f_tmax_u <= f_tmax_v && f_tmax_u <= f_tmax_z {
                    iu = iu + step_u;
                    f_tmax_u = f_tmax_u + f_tdelta_u;
                    last_face = vec3<f32>(-f32(step_u), 0.0, 0.0);
                } else if f_tmax_v <= f_tmax_z {
                    iv = iv + step_v;
                    f_tmax_v = f_tmax_v + f_tdelta_v;
                    last_face = vec3<f32>(0.0, -f32(step_v), 0.0);
                } else {
                    iz = iz + step_z;
                    f_tmax_z = f_tmax_z + f_tdelta_z;
                    last_face = vec3<f32>(0.0, 0.0, -f32(step_z));
                }
            }
        }

        t_curr = t_macro_next;
        if m_tmax_u <= m_tmax_v && m_tmax_u <= m_tmax_z {
            mu = mu + step_u;
            m_tmax_u = m_tmax_u + m_tdelta_u;
        } else if m_tmax_v <= m_tmax_z {
            mv = mv + step_v;
            m_tmax_v = m_tmax_v + m_tdelta_v;
        } else {
            mz = mz + step_z;
            m_tmax_z = m_tmax_z + m_tdelta_z;
        }
    }

    var d_cloud = 0.0;
    if t_beam < 0.9999 {
        d_cloud = depth_sum / max(1.0 - t_beam, 1.0e-5);
    }
    return C2MarchHit(l_acc, clamp(t_beam, 0.0, 1.0), d_cloud);
}
