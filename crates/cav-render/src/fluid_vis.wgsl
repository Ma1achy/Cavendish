// Cavendish S8 / TASK-S8-06: axis-aligned 2D fluid slices and 3D Beer-Lambert volumetric
// ray-marching (`docs/research/fluids.md`, core WebGPU WGSL).
//
// Group 0: FluidVisUniform + 3D R32Float field texture + 3D R8Unorm fluid mask texture
//          (shared by both slice and volume pipelines; zero storage buffers).
// Group 1: Conservative `min`-resolved Reversed-Z scene depth (`R32Float`, volume pass only).

const FLAG_OMIT_SOLID_MASK: u32 = 1u;
const FLAG_WRONG_COLORMAP: u32 = 2u;
const FLAG_VOL_DIVERGING: u32 = 4u;
const FLAG_MISSING_DS: u32 = 8u;
const FLAG_IGNORE_DEPTH: u32 = 16u;
const FLAG_UNIFORM_SLAB: u32 = 32u;
const FLAG_VOXEL_MODE: u32 = 64u;
const FLAG_DATA_LOOK: u32 = 128u;
const MAX_VOL_STEPS: u32 = 256u;

struct FluidVisUniform {
    view_proj: mat4x4<f32>,
    // [cam_forward.xyz, inv_width]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.xyz, inv_height]
    cam_right: vec4<f32>,
    // [cam_up_scaled.xyz, near_m] (near_m > 0 perspective, <= 0 orthographic)
    cam_up: vec4<f32>,
    // [eye_rel.xyz, ortho_far_m]
    eye_far: vec4<f32>,
    // [ortho_right.xyz, ortho_half_width_m]
    ortho_right: vec4<f32>,
    // [ortho_up.xyz, ortho_half_height_m]
    ortho_up: vec4<f32>,
    // [grid_origin_rel.xyz, h_m]
    origin_rel: vec4<f32>,
    // [nx_f, ny_f, nz_f, slice_fraction]
    dims_f: vec4<f32>,
    // [slice_min, slice_max, 0.0, 0.0]
    slice_range: vec4<f32>,
    // [vol_sigma, vol_min, vol_max, 0.0]
    vol_params: vec4<f32>,
    // [slice_axis (0=X,1=Y,2=Z), slice_cmap (0=Inf,1=Vir,2=RdBu), vol_cmap, vol_steps]
    slice_cfg: vec4<u32>,
    // [nx, ny, nz, flags_bits]
    dims_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> fv: FluidVisUniform;
@group(0) @binding(1) var field_tex: texture_3d<f32>;
@group(0) @binding(2) var mask_tex: texture_3d<f32>;
@group(1) @binding(0) var resolved_depth: texture_2d<f32>;

const INFERNO_STOPS: array<vec3<f32>, 17> = array<vec3<f32>, 17>(
    vec3<f32>(0.00000000, 0.00000000, 0.00121411),
    vec3<f32>(0.00560539, 0.00303527, 0.02955683),
    vec3<f32>(0.02121901, 0.00334654, 0.08650046),
    vec3<f32>(0.05448028, 0.00303527, 0.13843162),
    vec3<f32>(0.10702310, 0.00604883, 0.15592646),
    vec3<f32>(0.18782077, 0.01161225, 0.15292615),
    vec3<f32>(0.29177065, 0.01938236, 0.13563333),
    vec3<f32>(0.42326767, 0.02955683, 0.10702310),
    vec3<f32>(0.57112483, 0.04817182, 0.07227185),
    vec3<f32>(0.72305513, 0.08228271, 0.04231141),
    vec3<f32>(0.84687323, 0.14126329, 0.01850022),
    vec3<f32>(0.93011086, 0.23074005, 0.00518152),
    vec3<f32>(0.97344529, 0.37626212, 0.00303527),
    vec3<f32>(0.94730654, 0.56471151, 0.02415763),
    vec3<f32>(0.88792312, 0.79129794, 0.11953843),
    vec3<f32>(0.92158186, 0.93011086, 0.27889426),
    vec3<f32>(0.97344529, 1.00000000, 0.37123768),
);

const VIRIDIS_STOPS: array<vec3<f32>, 17> = array<vec3<f32>, 17>(
    vec3<f32>(0.05780543, 0.00030353, 0.08865559),
    vec3<f32>(0.06480327, 0.00913406, 0.14412847),
    vec3<f32>(0.06301002, 0.02624122, 0.19806932),
    vec3<f32>(0.05448028, 0.05126946, 0.23839757),
    vec3<f32>(0.04373503, 0.08437621, 0.25818285),
    vec3<f32>(0.03310477, 0.12477182, 0.26635560),
    vec3<f32>(0.02518686, 0.16826940, 0.27049779),
    vec3<f32>(0.01938236, 0.22322796, 0.27049779),
    vec3<f32>(0.01520851, 0.28314874, 0.26225066),
    vec3<f32>(0.01370208, 0.35153260, 0.24620133),
    vec3<f32>(0.02121901, 0.42326767, 0.21586050),
    vec3<f32>(0.04666509, 0.50288646, 0.17464740),
    vec3<f32>(0.11193243, 0.58407842, 0.12213877),
    vec3<f32>(0.23074005, 0.65837482, 0.07036010),
    vec3<f32>(0.41788507, 0.71569350, 0.02955683),
    vec3<f32>(0.68668531, 0.76052450, 0.00972122),
    vec3<f32>(0.98225055, 0.79910274, 0.01850022),
);

const RDBU_STOPS: array<vec3<f32>, 17> = array<vec3<f32>, 17>(
    vec3<f32>(0.00151763, 0.02955683, 0.11953843),
    vec3<f32>(0.00651209, 0.07036010, 0.23839757),
    vec3<f32>(0.01520851, 0.13286832, 0.41254261),
    vec3<f32>(0.03189603, 0.20155625, 0.47353150),
    vec3<f32>(0.05612849, 0.29177065, 0.54572446),
    vec3<f32>(0.14412847, 0.40197778, 0.63075714),
    vec3<f32>(0.28744084, 0.55834039, 0.73046074),
    vec3<f32>(0.63759687, 0.78353779, 0.87136712),
    vec3<f32>(0.93011086, 0.93011086, 0.93011086),
    vec3<f32>(0.98225055, 0.70837578, 0.57112483),
    vec3<f32>(0.90466117, 0.37626212, 0.22322796),
    vec3<f32>(0.78353779, 0.22322796, 0.13563333),
    vec3<f32>(0.67244316, 0.11697067, 0.07421357),
    vec3<f32>(0.55201140, 0.04518620, 0.04518620),
    vec3<f32>(0.44520119, 0.00913406, 0.02415763),
    vec3<f32>(0.26225066, 0.00367651, 0.01850022),
    vec3<f32>(0.13563333, 0.00000000, 0.01370208),
);

fn has_flag(flag: u32) -> bool {
    return (fv.dims_flags.w & flag) != 0u;
}

fn eval_colormap(cmap_id: u32, t_in: f32) -> vec3<f32> {
    let u = clamp(t_in, 0.0, 1.0);
    let scaled = u * 16.0;
    let i0 = min(u32(floor(scaled)), 15u);
    let f = scaled - f32(i0);
    let inferno = INFERNO_STOPS;
    let viridis = VIRIDIS_STOPS;
    let rdbu = RDBU_STOPS;
    if cmap_id == 1u {
        return mix(viridis[i0], viridis[i0 + 1u], f);
    }
    if cmap_id == 2u {
        return mix(rdbu[i0], rdbu[i0 + 1u], f);
    }
    return mix(inferno[i0], inferno[i0 + 1u], f);
}

fn normalise_val(val: f32, r_min: f32, r_max: f32) -> f32 {
    let span = r_max - r_min;
    if span <= 1.0e-20 {
        return 0.5;
    }
    return clamp((val - r_min) / span, 0.0, 1.0);
}

// Solid-masked 8-corner trilinear sampling matching `cav_core::fluid::vis::sample_volume_f32`.
// Returns `(value, is_fluid)` where `is_fluid` is `1.0` for fluid and `0.0` for masked solid.
fn sample_volume(l: vec3<f32>, omit_solid: bool) -> vec2<f32> {
    let n = vec3<i32>(fv.dims_flags.xyz);
    let max_idx = max(n - vec3<i32>(1), vec3<i32>(0));
    let ci = clamp(vec3<i32>(floor(l)), vec3<i32>(0), max_idx);
    let cell_m = textureLoad(mask_tex, ci, 0).r;
    if !omit_solid && (cell_m <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    if has_flag(FLAG_VOXEL_MODE) {
        return vec2<f32>(textureLoad(field_tex, ci, 0).r, 1.0);
    }

    let f_max = vec3<f32>(max_idx);
    let fc = clamp(l - vec3<f32>(0.5), vec3<f32>(0.0), f_max);
    let i0 = min(vec3<i32>(floor(fc)), max_idx);
    let i1 = min(i0 + vec3<i32>(1), max_idx);
    let t = fc - vec3<f32>(i0);

    var sum = 0.0;
    var kept = 0.0;
    for (var oz = 0u; oz < 2u; oz = oz + 1u) {
        let kz = select(i0.z, i1.z, oz != 0u);
        let wz = select(1.0 - t.z, t.z, oz != 0u);
        for (var oy = 0u; oy < 2u; oy = oy + 1u) {
            let jy = select(i0.y, i1.y, oy != 0u);
            let wy = select(1.0 - t.y, t.y, oy != 0u);
            for (var ox = 0u; ox < 2u; ox = ox + 1u) {
                let ix = select(i0.x, i1.x, ox != 0u);
                let wx = select(1.0 - t.x, t.x, ox != 0u);
                let w = wx * wy * wz;
                let coord = vec3<i32>(ix, jy, kz);
                let v = textureLoad(field_tex, coord, 0).r;
                if omit_solid {
                    sum = sum + w * v;
                    kept = kept + w;
                } else {
                    let m = textureLoad(mask_tex, coord, 0).r;
                    if m > 0.0 {
                        let wm = w * m;
                        sum = sum + wm * v;
                        kept = kept + wm;
                    }
                }
            }
        }
    }
    let out = select(0.0, sum / kept, kept > 1.0e-5);
    return vec2<f32>(out, 1.0);
}

// ---- Axis-aligned 2D slice pass (scene render pass) ----------------------------------------

struct SliceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fluid_slice(@builtin(vertex_index) vertex: u32) -> SliceOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let uv = corners[vertex];
    let h = fv.origin_rel.w;
    let domain = fv.dims_f.xyz * h;
    let frac = clamp(fv.dims_f.w, 0.0, 1.0);
    let axis = fv.slice_cfg.x;

    var local_m = vec3<f32>(0.0);
    if axis == 0u {
        local_m = vec3<f32>(frac * domain.x, uv.x * domain.y, uv.y * domain.z);
    } else if axis == 1u {
        local_m = vec3<f32>(uv.x * domain.x, frac * domain.y, uv.y * domain.z);
    } else {
        local_m = vec3<f32>(uv.x * domain.x, uv.y * domain.y, frac * domain.z);
    }

    let pos_rel = fv.origin_rel.xyz + local_m;
    var out: SliceOut;
    out.clip = fv.view_proj * vec4<f32>(pos_rel, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_fluid_slice(in: SliceOut) -> @location(0) vec4<f32> {
    let frac = clamp(fv.dims_f.w, 0.0, 1.0);
    let n_f = fv.dims_f.xyz;
    let axis = fv.slice_cfg.x;

    var l = vec3<f32>(0.0);
    if axis == 0u {
        l = vec3<f32>(frac * n_f.x, in.uv.x * n_f.y, in.uv.y * n_f.z);
    } else if axis == 1u {
        l = vec3<f32>(in.uv.x * n_f.x, frac * n_f.y, in.uv.y * n_f.z);
    } else {
        l = vec3<f32>(in.uv.x * n_f.x, in.uv.y * n_f.y, frac * n_f.z);
    }

    let omit_solid = has_flag(FLAG_OMIT_SOLID_MASK);
    let s = sample_volume(l, omit_solid);
    if s.y < 0.5 {
        discard;
    }

    let norm = normalise_val(s.x, fv.slice_range.x, fv.slice_range.y);
    let t = select(norm, 1.0 - norm, has_flag(FLAG_WRONG_COLORMAP));
    let rgb = eval_colormap(fv.slice_cfg.y, t);
    return vec4<f32>(rgb, 1.0);
}

// ---- 3D Beer-Lambert volume ray-marching pass (post-scene, before HDR resolve) ---------------

@vertex
fn vs_fluid_volume(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_fluid_volume(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let sigma = fv.vol_params.x;
    let steps = min(fv.slice_cfg.w, MAX_VOL_STEPS);
    if (sigma <= 0.0) || (steps == 0u) {
        return vec4<f32>(0.0);
    }

    let dims_px = vec2<i32>(textureDimensions(resolved_depth));
    let coord = clamp(vec2<i32>(floor(clip.xy)), vec2<i32>(0), max(dims_px - vec2<i32>(1), vec2<i32>(0)));
    let d_raw = textureLoad(resolved_depth, coord, 0).r;

    let u = (f32(coord.x) + 0.5) * fv.cam_forward.w;
    let v = (f32(coord.y) + 0.5) * fv.cam_right.w;
    let sx = 2.0 * u - 1.0;
    let sy = 1.0 - 2.0 * v;

    let near = fv.cam_up.w;
    let ignore_depth = has_flag(FLAG_IGNORE_DEPTH);
    var ro = fv.eye_far.xyz;
    var rd = fv.cam_forward.xyz;
    var t_ray_min = 0.0;
    var t_ray_max = 1.0e20;

    if near > 0.0 {
        let raw_dir = fv.cam_forward.xyz + sx * fv.cam_right.xyz + sy * fv.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
        if !ignore_depth && (d_raw > 0.0) {
            t_ray_max = (near / d_raw) * raw_len;
        }
    } else {
        let far = fv.eye_far.w;
        ro = fv.eye_far.xyz
            + sx * fv.ortho_right.xyz * fv.ortho_right.w
            + sy * fv.ortho_up.xyz * fv.ortho_up.w;
        t_ray_min = -far;
        t_ray_max = far;
        if !ignore_depth && (d_raw > 0.0) {
            t_ray_max = far * (1.0 - 2.0 * d_raw);
        }
    }

    let h = fv.origin_rel.w;
    if h <= 0.0 {
        return vec4<f32>(0.0);
    }
    let box_min = fv.origin_rel.xyz;
    let box_max = box_min + fv.dims_f.xyz * h;

    let eps_d = 1.0e-20;
    let safe_x = select(rd.x, eps_d, abs(rd.x) < eps_d);
    let safe_y = select(rd.y, eps_d, abs(rd.y) < eps_d);
    let safe_z = select(rd.z, eps_d, abs(rd.z) < eps_d);
    let inv_d = vec3<f32>(1.0 / safe_x, 1.0 / safe_y, 1.0 / safe_z);

    let t0s = (box_min - ro) * inv_d;
    let t1s = (box_max - ro) * inv_d;
    let t_smaller = min(t0s, t1s);
    let t_larger = max(t0s, t1s);

    let t_enter = max(max(t_smaller.x, t_smaller.y), max(t_smaller.z, t_ray_min));
    let t_exit = min(min(t_larger.x, t_larger.y), min(t_larger.z, t_ray_max));
    if t_exit <= t_enter {
        return vec4<f32>(0.0);
    }

    let path_len = t_exit - t_enter;
    let ds = path_len / f32(steps);
    let omit_solid = has_flag(FLAG_OMIT_SOLID_MASK);
    let wrong_cm = has_flag(FLAG_WRONG_COLORMAP);
    let is_div = has_flag(FLAG_VOL_DIVERGING);
    let missing_ds = has_flag(FLAG_MISSING_DS);
    let uniform_slab = has_flag(FLAG_UNIFORM_SLAB);
    let cmap_id = fv.slice_cfg.z;

    var accum_rgb = vec3<f32>(0.0);
    var transmittance = 1.0;

    for (var i = 0u; i < steps; i = i + 1u) {
        if transmittance < 0.002 {
            break;
        }
        let t = t_enter + (f32(i) + 0.5) * ds;
        let pos_rel = ro + t * rd;
        let grid_pos = (pos_rel - box_min) / h;
        let s = sample_volume(grid_pos, omit_solid);
        if s.y > 0.5 {
            let norm = normalise_val(s.x, fv.vol_params.y, fv.vol_params.z);
            var density = norm;
            if uniform_slab {
                density = 1.0;
            } else if is_div {
                density = abs(norm * 2.0 - 1.0);
            }
            if density > 1.0e-5 {
                let eff_ds = select(ds, 1.0, missing_ds);
                let tau = sigma * density * eff_ds;
                let step_a = 1.0 - exp(-tau);
                let raw_t = select(norm, 1.0, uniform_slab);
                let cm_t = select(raw_t, 1.0 - raw_t, wrong_cm);
                let col = eval_colormap(cmap_id, cm_t);
                accum_rgb = accum_rgb + transmittance * step_a * col;
                transmittance = transmittance * (1.0 - step_a);
            }
        }
    }

    let alpha = clamp(1.0 - transmittance, 0.0, 1.0);
    return vec4<f32>(accum_rgb, alpha);
}

// ---- 3D free-surface mesh pass (scene render pass) ----------------------------------------

struct SurfaceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) pos_rel: vec3<f32>,
};

@vertex
fn vs_fluid_surface(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
) -> SurfaceOut {
    let pos_rel = fv.origin_rel.xyz + pos;
    var out: SurfaceOut;
    out.clip = fv.view_proj * vec4<f32>(pos_rel, 1.0);
    out.normal = normal;
    out.pos_rel = pos_rel;
    return out;
}

@fragment
fn fs_fluid_surface(in: SurfaceOut) -> @location(0) vec4<f32> {
    if has_flag(FLAG_DATA_LOOK) {
        return vec4<f32>(0.12, 0.48, 0.86, 0.85);
    }
    let raw_len = length(in.normal);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), in.normal / max(raw_len, 1.0e-6), raw_len > 1.0e-6);
    let v_raw = fv.eye_far.xyz - in.pos_rel;
    let v_len = length(v_raw);
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), v_raw / max(v_len, 1.0e-6), v_len > 1.0e-6);
    if dot(n, view_dir) < 0.0 {
        n = -n;
    }
    let ndotv = clamp(dot(n, view_dir), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);
    let light_dir = normalize(vec3<f32>(-0.45, -0.55, 0.70));
    let ndotl = max(dot(n, light_dir), 0.0);
    let half_raw = light_dir + view_dir;
    let half_len = length(half_raw);
    let half_vec = select(n, half_raw / max(half_len, 1.0e-6), half_len > 1.0e-6);
    let spec = pow(max(dot(n, half_vec), 0.0), 64.0) * 0.65;
    let deep_tint = vec3<f32>(0.04, 0.24, 0.42);
    let sky_tint = vec3<f32>(0.45, 0.68, 0.92);
    let base = mix(deep_tint, sky_tint, fresnel) * (0.35 + 0.65 * ndotl) + vec3<f32>(spec);
    let alpha = clamp(0.48 + 0.46 * fresnel, 0.0, 0.95);
    return vec4<f32>(base, alpha);
}

// ---- OctreeGrid debug wireframe overlay pass (scene render pass) ---------------------------

struct OctreeWireOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec4<f32>,
};

@vertex
fn vs_octree_wire(
    @location(0) pos: vec3<f32>,
    @location(1) colour: vec4<f32>,
) -> OctreeWireOut {
    let pos_rel = fv.origin_rel.xyz + pos;
    var out: OctreeWireOut;
    out.clip = fv.view_proj * vec4<f32>(pos_rel, 1.0);
    out.colour = colour;
    return out;
}

@fragment
fn fs_octree_wire(in: OctreeWireOut) -> @location(0) vec4<f32> {
    return in.colour;
}
