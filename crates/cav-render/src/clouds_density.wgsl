// Cavendish S21 / TASK-S21-35 & TASK-S21-37: shared C2 volumetric cloud uniform, Schneider-Vos
// 3-D shape/erosion & 2-D weather-map samplers, and pop-free density evaluation shared between
// `clouds_march.wgsl` and `clouds_shadow_map.wgsl`.

const C2_PI: f32 = 3.14159265358979323846;
const C2_SHAPE_SIDE: i32 = 128;
const C2_EROSION_SIDE: i32 = 32;
const C2_WEATHER_SIDE: i32 = 256;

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

@group(0) @binding(0) var<uniform> c2: CloudC2Uniform;
@group(0) @binding(1) var cloud_shape_tex: texture_3d<f32>;
@group(0) @binding(2) var cloud_erosion_tex: texture_3d<f32>;
@group(0) @binding(3) var cloud_weather_tex: texture_2d<f32>;

fn c2_remap(val: f32, old_min: f32, old_max: f32, new_min: f32, new_max: f32) -> f32 {
    let denom = max(old_max - old_min, 1.0e-5);
    return new_min + ((val - old_min) / denom) * (new_max - new_min);
}

fn c2_vertical_profile(cloud_type: u32, y: f32) -> f32 {
    let yn = clamp(y, 0.0, 1.0);
    if cloud_type == 0u {
        return smoothstep(0.0, 0.12, yn) * (1.0 - smoothstep(0.45, 1.0, yn));
    }
    if cloud_type == 1u {
        return smoothstep(0.0, 0.18, yn) * (1.0 - smoothstep(0.70, 1.0, yn));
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

fn c2_sample_cheap(pos_uvz: vec3<f32>, y_norm: f32) -> f32 {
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
    let y_scaled = clamp(y_norm / top_mod, 0.0, 1.0);
    if y_scaled >= 1.0 {
        return 0.0;
    }
    let h_prof = c2_vertical_profile(c2.counts.x, y_scaled);
    if h_prof <= 1.0e-4 {
        return 0.0;
    }
    let shape_scale = 1.0 / max(c2.pitch_dom.w, 1.0);
    let uvw = vec3<f32>(
        u_s * shape_scale * 2.0,
        v_s * shape_scale * 2.0,
        y_scaled * 0.5 + c2.boil.w * 0.0005,
    );
    let s = c2_sample_shape_128(uvw);
    let low_fbm = 0.625 * s.y + 0.25 * s.z + 0.125 * s.w;
    let base_shape = clamp(c2_remap(s.x, -(1.0 - low_fbm), 1.0, 0.0, 1.0), 0.0, 1.0);
    let shaped = base_shape * h_prof;
    let threshold = 1.0 - cov * 0.85;
    return clamp(c2_remap(shaped, threshold, 1.0, 0.0, 1.0), 0.0, 1.0);
}

fn c2_sample_full(pos_uvz: vec3<f32>, y_norm: f32, cheap: f32) -> f32 {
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
    let e = mix(c2_sample_erosion_32(uvw_a), c2_sample_erosion_32(uvw_b), c2.boil.z);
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
