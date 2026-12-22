// Cavendish S21 / TASK-S21-32: catalogue star projection, TransmittanceLut extinction,
// conservative resolved-depth occlusion, bilinear bloom splatting onto `resolve_scratch`
// (`1x Rgba16Float`), and hardware-depth-tested core re-add onto `hdr_targets.scene_view`
// (`samples`x `Rgba16Float`, `ndc_z = 0.0`, `CompareFunction::Equal`) following `TASK-S21-20`.
//
// Concatenated after `tone.wgsl`, `clouds_c1.wgsl`, and `sky.wgsl` (`SkyUniform`,
// `sample_transmittance_lut_raw`, `hdr_cap_rgb`).

const STAR_SPLAT_SIDE_MAX: u32 = 256u;
const STAR_RASTER_RADIUS_PX: f32 = 0.31;

struct StarUniform {
    // Row 0..2 of J2000 ICRS -> local ENU (east, north, up) 3x3 rotation matrix.
    icrs_to_local_0: vec4<f32>,
    icrs_to_local_1: vec4<f32>,
    icrs_to_local_2: vec4<f32>,
    // [star_count, max_instances, no_transmittance (0/1), raster_only (0/1)]
    counts: vec4<u32>,
    // [framebuffer_cap, 0, 0, 0]
    params: vec4<f32>,
};

struct StarGpuRecord {
    // [dir_x, dir_y, dir_z, is_local_dir (0 = ICRS J2000, 1 = local ENU)]
    dir_mode: vec4<f32>,
    // Un-pre-exposed TOA flux in (unit-whites) * sr.
    toa_flux_uw_sr: vec4<f32>,
};

struct StarSplatInstance {
    // [i0, j0, footprint_side, fx]
    bloom_box: vec4<f32>,
    // [fy, raster_only (0/1), 0, 0]
    bloom_extra: vec4<f32>,
    // Transmitted, pre-exposed flux in pixel-whites (or peak radiance when raster_only >= 0.5).
    flux_rgb: vec4<f32>,
};

struct StarIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(1) @binding(0) var<uniform> star_u: StarUniform;
@group(1) @binding(1) var star_resolved_depth: texture_2d<f32>;
@group(1) @binding(2) var<storage, read> star_records: array<StarGpuRecord>;
@group(1) @binding(3) var<storage, read_write> star_instances: array<StarSplatInstance>;
@group(1) @binding(4) var<storage, read_write> star_indirect: StarIndirectArgs;
@group(1) @binding(5) var<storage, read> draw_star_instances: array<StarSplatInstance>;

fn star_footprint_side(max_flux: f32, cap: f32) -> u32 {
    var side = 1u;
    while side < STAR_SPLAT_SIDE_MAX && (max_flux / f32(side * side)) > cap {
        side = side * 2u;
    }
    return side;
}

fn star_project_px(d: vec3<f32>, vp: vec2<f32>) -> vec2<f32> {
    let df = max(dot(d, sky.cam_forward.xyz), 1.0e-5);
    let r2 = dot(sky.cam_right.xyz, sky.cam_right.xyz);
    let u2 = dot(sky.cam_up.xyz, sky.cam_up.xyz);
    let sx = dot(d, sky.cam_right.xyz) / (df * r2);
    let sy = dot(d, sky.cam_up.xyz) / (df * u2);
    return vec2<f32>(0.5 * (sx + 1.0) * vp.x, 0.5 * (1.0 - sy) * vp.y);
}

@compute @workgroup_size(64)
fn cs_star_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= star_u.counts.x {
        return;
    }
    let vp_w = i32(round(1.0 / max(sky.cam_forward.w, 1.0e-6)));
    let vp_h = i32(round(1.0 / max(sky.cam_right.w, 1.0e-6)));
    if vp_w <= 0 || vp_h <= 0 {
        return;
    }
    let vp = vec2<f32>(f32(vp_w), f32(vp_h));
    let r2 = dot(sky.cam_right.xyz, sky.cam_right.xyz);
    let u2 = dot(sky.cam_up.xyz, sky.cam_up.xyz);
    if !(r2 > 0.0) || !(u2 > 0.0) {
        return;
    }

    let rec = star_records[idx];
    var d = rec.dir_mode.xyz;
    if rec.dir_mode.w < 0.5 {
        d = vec3<f32>(
            dot(star_u.icrs_to_local_0.xyz, d),
            dot(star_u.icrs_to_local_1.xyz, d),
            dot(star_u.icrs_to_local_2.xyz, d),
        );
    }
    let d_len = length(d);
    if d_len <= 1.0e-12 {
        return;
    }
    d = d / d_len;

    // Occlude stars below the geometric Earth horizon.
    if d.z < sky.atmo_horizon.z {
        return;
    }
    let d_fwd = dot(d, sky.cam_forward.xyz);
    if d_fwd <= 0.05 {
        return;
    }

    let centre_px = star_project_px(d, vp);
    if centre_px.x < -32.0 || centre_px.y < -32.0 || centre_px.x > vp.x + 32.0 || centre_px.y > vp.y + 32.0 {
        return;
    }

    let r_len = sqrt(r2);
    let u_len = sqrt(u2);
    let d_area_tan = (2.0 * r_len * sky.cam_forward.w) * (2.0 * u_len * sky.cam_right.w);
    let omega_px = max(d_area_tan * d_fwd * d_fwd * d_fwd, 1.0e-18);

    var t_rgb = vec3<f32>(1.0);
    if star_u.counts.z == 0u {
        t_rgb = sample_transmittance_lut_raw(d.z);
    }
    t_rgb = t_rgb * sky_height_fog_transmittance(d, sky_height_fog_z0(centre_px));
    let scale = sky.analytic_zenith.w / omega_px;
    let flux_px = max(rec.toa_flux_uw_sr.rgb * t_rgb * scale, vec3<f32>(0.0));
    let max_flux = max(flux_px.r, max(flux_px.g, flux_px.b));
    if max_flux <= 1.0e-9 {
        return;
    }

    if star_u.counts.w != 0u {
        // Paired failing control (`StarControl::RasterisedNoSplat`): pixel-centre point sampling.
        let px = i32(floor(centre_px.x));
        let py = i32(floor(centre_px.y));
        if px < 0 || py < 0 || px >= vp_w || py >= vp_h {
            return;
        }
        let dx = (f32(px) + 0.5) - centre_px.x;
        let dy = (f32(py) + 0.5) - centre_px.y;
        if dx * dx + dy * dy > STAR_RASTER_RADIUS_PX * STAR_RASTER_RADIUS_PX {
            return;
        }
        let depth = textureLoad(star_resolved_depth, vec2<i32>(px, py), 0).r;
        if depth > 0.0 {
            return;
        }
        let area_raster = 3.14159265 * STAR_RASTER_RADIUS_PX * STAR_RASTER_RADIUS_PX;
        let out_idx = atomicAdd(&star_indirect.instance_count, 1u);
        if out_idx < star_u.counts.y {
            star_instances[out_idx] = StarSplatInstance(
                vec4<f32>(f32(px), f32(py), 1.0, 0.0),
                vec4<f32>(0.0, 1.0, 0.0, 0.0),
                vec4<f32>(flux_px / area_raster, 0.0),
            );
        }
        return;
    }

    let cap = max(star_u.params.x, 1.0);
    let fp_side = star_footprint_side(max_flux, cap);
    let fp_f = f32(fp_side);
    let start = centre_px - vec2<f32>(0.5 * fp_f);
    let i0_f = floor(start.x);
    let j0_f = floor(start.y);
    let fx = clamp(start.x - i0_f, 0.0, 1.0);
    let fy = clamp(start.y - j0_f, 0.0, 1.0);

    let x0 = i32(i0_f);
    let y0 = i32(j0_f);
    let x1 = x0 + i32(fp_side);
    let y1 = y0 + i32(fp_side);
    if x1 < 0 || y1 < 0 || x0 >= vp_w || y0 >= vp_h {
        return;
    }

    if fp_side <= 4u {
        var any_sky = false;
        let cx0 = max(x0, 0);
        let cy0 = max(y0, 0);
        let cx1 = min(x1, vp_w - 1);
        let cy1 = min(y1, vp_h - 1);
        for (var py = cy0; py <= cy1; py = py + 1) {
            for (var px = cx0; px <= cx1; px = px + 1) {
                if textureLoad(star_resolved_depth, vec2<i32>(px, py), 0).r <= 0.0 {
                    any_sky = true;
                }
            }
        }
        if !any_sky {
            return;
        }
    }

    let out_idx = atomicAdd(&star_indirect.instance_count, 1u);
    if out_idx < star_u.counts.y {
        star_instances[out_idx] = StarSplatInstance(
            vec4<f32>(i0_f, j0_f, fp_f, fx),
            vec4<f32>(fy, 0.0, 0.0, 0.0),
            vec4<f32>(flux_px, 0.0),
        );
    }
}

struct StarSplatOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) box_params: vec4<f32>,
    @location(1) @interpolate(flat) extra: vec4<f32>,
    @location(2) @interpolate(flat) flux_rgb: vec4<f32>,
};

@vertex
fn vs_star_splat(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> StarSplatOut {
    let inst = draw_star_instances[instance];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let c = corners[vertex % 6u];
    let i0 = inst.bloom_box.x;
    let j0 = inst.bloom_box.y;
    let span = select(inst.bloom_box.z + 1.0, 1.0, inst.bloom_extra.y >= 0.5);
    let px = vec2<f32>(i0, j0) + c * span;
    let ndc = vec2<f32>(px.x * sky.cam_forward.w * 2.0 - 1.0, 1.0 - px.y * sky.cam_right.w * 2.0);
    var out: StarSplatOut;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.box_params = inst.bloom_box;
    out.extra = inst.bloom_extra;
    out.flux_rgb = inst.flux_rgb;
    return out;
}

fn star_splat_contribution(in: StarSplatOut) -> vec3<f32> {
    if in.extra.y >= 0.5 {
        return hdr_cap_rgb(max(in.flux_rgb.rgb, vec3<f32>(0.0)));
    }
    let p = vec2<i32>(in.clip.xy);
    let i0 = i32(in.box_params.x);
    let j0 = i32(in.box_params.y);
    let fp_i = i32(in.box_params.z);
    let dx = p.x - i0;
    let dy = p.y - j0;
    if dx < 0 || dx > fp_i || dy < 0 || dy > fp_i {
        discard;
    }
    let fx = in.box_params.w;
    let fy = in.extra.x;
    let wx = select(1.0, select(1.0 - fx, fx, dx == fp_i), dx == 0 || dx == fp_i) / in.box_params.z;
    let wy = select(1.0, select(1.0 - fy, fy, dy == fp_i), dy == 0 || dy == fp_i) / in.box_params.z;
    return hdr_cap_rgb(max(in.flux_rgb.rgb * (wx * wy), vec3<f32>(0.0)));
}

@fragment
fn fs_star_bloom(in: StarSplatOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(in.clip.xy);
    if textureLoad(star_resolved_depth, p, 0).r > 0.0 {
        discard;
    }
    return vec4<f32>(star_splat_contribution(in), 0.0);
}

@fragment
fn fs_star_readd(in: StarSplatOut) -> @location(0) vec4<f32> {
    return vec4<f32>(star_splat_contribution(in), 0.0);
}
