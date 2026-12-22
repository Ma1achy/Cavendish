// Cavendish S21 / TASK-S21-30: compute disc curation, bloom-pyramid splat onto `resolve_scratch`
// (`1x Rgba16Float`, weighted by `sun_glare / bloom_strength`), and scene core re-add onto
// `hdr_targets.scene_view` (`samples`x `Rgba16Float`, `ndc_z = 0.0`, `CompareFunction::Equal`)
// following `TASK-S21-20`'s emitter splat rule.
//
// Concatenated after `tone.wgsl` and `sky.wgsl` (`SkyUniform`, `disc_pixel_coverage_and_local`,
// `eval_sun_disc_with_cov`, `eval_moon_disc_with_cov`, `sample_sky_only`, `hdr_cap_rgb`).

const SKY_DISC_SPLAT_SIDE_MAX: u32 = 256u;

struct SkyDiscInstance {
    // [i0, j0, footprint_side, fx]
    bloom_box: vec4<f32>,
    // [fy, splat_mode (0 = bilinear centroid box, 1 = per-pixel analytic), glare_scale, disc_id (0 = sun, 1 = moon)]
    bloom_extra: vec4<f32>,
    // Uncapped flux * glare_scale over uncovered sky pixels (`splat_mode == 0`).
    flux_rgb: vec4<f32>,
    // Screen pixel bounding rectangle [x0, y0, x1_excl, y1_excl].
    readd_rect: vec4<f32>,
};

struct SkyDiscIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(1) @binding(0) var disc_resolved_depth: texture_2d<f32>;
@group(1) @binding(1) var<storage, read_write> disc_instances: array<SkyDiscInstance>;
@group(1) @binding(2) var<storage, read_write> disc_indirect: SkyDiscIndirectArgs;
@group(1) @binding(3) var<storage, read> draw_disc_instances: array<SkyDiscInstance>;

fn sky_disc_footprint_side(max_flux: f32, cap: f32) -> u32 {
    var side = 1u;
    while side < SKY_DISC_SPLAT_SIDE_MAX && (max_flux / f32(side * side)) > cap {
        side = side * 2u;
    }
    return side;
}

fn sky_disc_project_px(d: vec3<f32>, vp: vec2<f32>) -> vec2<f32> {
    let df = max(dot(d, sky.cam_forward.xyz), 1.0e-5);
    let r2 = dot(sky.cam_right.xyz, sky.cam_right.xyz);
    let u2 = dot(sky.cam_up.xyz, sky.cam_up.xyz);
    let sx = dot(d, sky.cam_right.xyz) / (df * r2);
    let sy = dot(d, sky.cam_up.xyz) / (df * u2);
    return vec2<f32>(0.5 * (sx + 1.0) * vp.x, 0.5 * (1.0 - sy) * vp.y);
}

@compute @workgroup_size(2)
fn cs_sky_disc_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let disc_id = gid.x;
    if disc_id >= 2u {
        return;
    }
    if sky.disc_controls.x < 0.5 {
        return;
    }
    let vp_w = i32(round(1.0 / max(sky.cam_forward.w, 1.0e-6)));
    let vp_h = i32(round(1.0 / max(sky.cam_right.w, 1.0e-6)));
    if vp_w <= 0 || vp_h <= 0 {
        return;
    }
    let vp = vec2<f32>(f32(vp_w), f32(vp_h));
    let is_persp = (dot(sky.cam_right.xyz, sky.cam_right.xyz) > 0.0)
        && (dot(sky.cam_up.xyz, sky.cam_up.xyz) > 0.0);
    if !is_persp {
        return;
    }

    var enabled = false;
    var disc_dir = vec3<f32>(0.0, 0.0, 1.0);
    var tan_r = 0.0;
    if disc_id == 0u {
        enabled = sky.sun_disc_params.z >= 0.5;
        disc_dir = sky.sun_scale.xyz;
        tan_r = sky.sun_disc_params.x;
    } else {
        enabled = sky.moon_phase.x >= 0.5;
        disc_dir = sky.moon_dir_tan.xyz;
        tan_r = sky.moon_dir_tan.w;
    }
    if !enabled || !(tan_r > 0.0) {
        return;
    }

    let d_fwd = dot(disc_dir, sky.cam_forward.xyz);
    if d_fwd <= 0.05 {
        return;
    }
    let centre_px = sky_disc_project_px(disc_dir, vp);
    let u_ax = select(sky.moon_u.xyz, sky.sun_u.xyz, disc_id == 0u);
    let v_ax = select(sky.moon_v.xyz, sky.sun_v.xyz, disc_id == 0u);
    let u_plus = normalize(disc_dir + u_ax * tan_r);
    let u_minus = normalize(disc_dir - u_ax * tan_r);
    let v_plus = normalize(disc_dir + v_ax * tan_r);
    let v_minus = normalize(disc_dir - v_ax * tan_r);

    var diam_x = 0.0;
    if dot(u_plus, sky.cam_forward.xyz) > 0.05 && dot(u_minus, sky.cam_forward.xyz) > 0.05 {
        diam_x = length(sky_disc_project_px(u_plus, vp) - sky_disc_project_px(u_minus, vp));
    }
    var diam_y = 0.0;
    if dot(v_plus, sky.cam_forward.xyz) > 0.05 && dot(v_minus, sky.cam_forward.xyz) > 0.05 {
        diam_y = length(sky_disc_project_px(v_plus, vp) - sky_disc_project_px(v_minus, vp));
    }
    let r_len = sqrt(dot(sky.cam_right.xyz, sky.cam_right.xyz));
    let u_len = sqrt(dot(sky.cam_up.xyz, sky.cam_up.xyz));
    let fallback_d = max(vp.x * tan_r / (r_len * d_fwd), vp.y * tan_r / (u_len * d_fwd));
    let diameter_px = max(max(diam_x, diam_y), fallback_d);
    let r_px_pad = 0.5 * diameter_px + 2.5;

    let x0 = max(i32(floor(centre_px.x - r_px_pad)), 0);
    let y0 = max(i32(floor(centre_px.y - r_px_pad)), 0);
    let x1 = min(i32(floor(centre_px.x + r_px_pad)), vp_w - 1);
    let y1 = min(i32(floor(centre_px.y + r_px_pad)), vp_h - 1);
    if x1 < x0 || y1 < y0 {
        return;
    }

    var total_flux = vec3<f32>(0.0);
    var weighted_pos = vec2<f32>(0.0);
    var total_weight = 0.0;
    var peak_rgb = vec3<f32>(0.0);
    var any_cov = false;
    var any_occluded = false;

    for (var py = y0; py <= y1; py = py + 1) {
        for (var px = x0; px <= x1; px = px + 1) {
            let px_int = vec2<f32>(f32(px), f32(py));
            let px_ctr = px_int + vec2<f32>(0.5, 0.5);
            let dir = sky_raw_dir_norm(px_ctr);
            var val = vec4<f32>(0.0);
            if disc_id == 0u {
                val = eval_sun_disc_with_cov(px_int, dir);
            } else {
                val = eval_moon_disc_with_cov(px_int, dir);
            }
            if val.w > 0.0 {
                let depth = textureLoad(disc_resolved_depth, vec2<i32>(px, py), 0).r;
                if depth > 0.0 {
                    any_occluded = true;
                    continue;
                }
                any_cov = true;
                let t_fog = sky_height_fog_transmittance(dir, sky_height_fog_z0(px_ctr));
                let disc_rgb = val.rgb * t_fog;
                total_flux = total_flux + disc_rgb;
                let w = max(disc_rgb.r, max(disc_rgb.g, disc_rgb.b));
                weighted_pos = weighted_pos + px_ctr * w;
                total_weight = total_weight + w;
                peak_rgb = max(peak_rgb, disc_rgb);
            }
        }
    }

    if !any_cov {
        return;
    }

    let glare_scale = sky.disc_splat_params.y;
    let thr = sky.disc_splat_params.x;
    let cap = sky.disc_splat_params.z;
    let glare_flux = total_flux * glare_scale;
    let glare_peak = max(peak_rgb.r, max(peak_rgb.g, peak_rgb.b)) * glare_scale;
    let use_point_splat = (diameter_px < thr) || (glare_peak > cap);

    var mode = 1.0;
    var i0_f = 0.0;
    var j0_f = 0.0;
    var fp_f = 1.0;
    var fx = 0.0;
    var fy = 0.0;
    if use_point_splat {
        mode = 0.0;
        let max_flux = max(glare_flux.r, max(glare_flux.g, glare_flux.b));
        let fp_side = sky_disc_footprint_side(max_flux, cap);
        fp_f = f32(fp_side);
        // Use the exact continuous projected disc centre when unoccluded so sub-pixel pans do
        // not snap to integer pixel centres; fall back to the visible-pixel centroid only when
        // foreground geometry partially occludes the disc.
        var splat_centre = centre_px;
        if any_occluded && total_weight > 0.0 {
            splat_centre = weighted_pos / total_weight;
        }
        let start = splat_centre - vec2<f32>(0.5 * fp_f);
        i0_f = floor(start.x);
        j0_f = floor(start.y);
        fx = clamp(start.x - i0_f, 0.0, 1.0);
        fy = clamp(start.y - j0_f, 0.0, 1.0);
    }

    let out_idx = atomicAdd(&disc_indirect.instance_count, 1u);
    if out_idx < 2u {
        disc_instances[out_idx] = SkyDiscInstance(
            vec4<f32>(i0_f, j0_f, fp_f, fx),
            vec4<f32>(fy, mode, glare_scale, f32(disc_id)),
            vec4<f32>(glare_flux, 0.0),
            vec4<f32>(f32(x0), f32(y0), f32(x1 + 1), f32(y1 + 1)),
        );
    }
}

struct SkyDiscBloomOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) params: vec4<f32>,
    @location(1) @interpolate(flat) extra: vec4<f32>,
    @location(2) @interpolate(flat) flux_rgb: vec4<f32>,
};

@vertex
fn vs_sky_disc_bloom(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> SkyDiscBloomOut {
    let inst = draw_disc_instances[instance];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let c = corners[vertex % 6u];
    var px = vec2<f32>(0.0);
    if inst.bloom_extra.y < 0.5 {
        let i0 = inst.bloom_box.x;
        let j0 = inst.bloom_box.y;
        let fp = inst.bloom_box.z;
        px = vec2<f32>(i0, j0) + c * (fp + 1.0);
    } else {
        let r = inst.readd_rect;
        px = mix(r.xy, r.zw, c);
    }
    let ndc = vec2<f32>(px.x * sky.cam_forward.w * 2.0 - 1.0, 1.0 - px.y * sky.cam_right.w * 2.0);
    var out: SkyDiscBloomOut;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.params = inst.bloom_box;
    out.extra = inst.bloom_extra;
    out.flux_rgb = inst.flux_rgb;
    return out;
}

@fragment
fn fs_sky_disc_bloom(in: SkyDiscBloomOut) -> @location(0) vec4<f32> {
    let glare_scale = in.extra.z;
    if !(glare_scale > 0.0) {
        return vec4<f32>(0.0);
    }
    let p = vec2<i32>(in.clip.xy);
    if in.extra.y < 0.5 {
        let i0 = i32(in.params.x);
        let j0 = i32(in.params.y);
        let fp_i = i32(in.params.z);
        let dx = p.x - i0;
        let dy = p.y - j0;
        if dx < 0 || dx > fp_i || dy < 0 || dy > fp_i {
            discard;
        }
        let fx = in.params.w;
        let fy = in.extra.x;
        let wx = select(1.0, select(1.0 - fx, fx, dx == fp_i), dx == 0 || dx == fp_i) / in.params.z;
        let wy = select(1.0, select(1.0 - fy, fy, dy == fp_i), dy == 0 || dy == fp_i) / in.params.z;
        let rgb = hdr_cap_rgb(max(in.flux_rgb.rgb * (wx * wy), vec3<f32>(0.0)));
        return vec4<f32>(rgb, 0.0);
    }

    let depth = textureLoad(disc_resolved_depth, p, 0).r;
    if depth > 0.0 {
        discard;
    }
    let px_int = floor(in.clip.xy);
    let dir = sky_raw_dir_norm(in.clip.xy);
    var val = vec4<f32>(0.0);
    if in.extra.w < 0.5 {
        val = eval_sun_disc_with_cov(px_int, dir);
    } else {
        val = eval_moon_disc_with_cov(px_int, dir);
    }
    if val.w <= 0.0 {
        discard;
    }
    let t_fog = sky_height_fog_transmittance(dir, sky_height_fog_z0(in.clip.xy));
    let rgb = hdr_cap_rgb(max(val.rgb * (t_fog * glare_scale), vec3<f32>(0.0)));
    return vec4<f32>(rgb, 0.0);
}

struct SkyDiscReaddOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) disc_id: f32,
};

@vertex
fn vs_sky_disc_readd(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> SkyDiscReaddOut {
    let inst = draw_disc_instances[instance];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let c = corners[vertex % 6u];
    let px = mix(inst.readd_rect.xy, inst.readd_rect.zw, c);
    let ndc = vec2<f32>(px.x * sky.cam_forward.w * 2.0 - 1.0, 1.0 - px.y * sky.cam_right.w * 2.0);
    var out: SkyDiscReaddOut;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.disc_id = inst.bloom_extra.w;
    return out;
}

@fragment
fn fs_sky_disc_readd(in: SkyDiscReaddOut) -> @location(0) vec4<f32> {
    let px_int = floor(in.clip.xy);
    let dir = sky_raw_dir_norm(in.clip.xy);
    var disc_val = vec4<f32>(0.0);
    if in.disc_id < 0.5 {
        disc_val = eval_sun_disc_with_cov(px_int, dir);
    } else {
        disc_val = eval_moon_disc_with_cov(px_int, dir);
    }
    if disc_val.w <= 0.0 {
        discard;
    }
    let linear = apply_sky_height_fog(
        dir,
        sky_height_fog_z0(in.clip.xy),
        sample_sky_only(dir) + eval_sun_and_moon_at_pixel(px_int, dir),
    );
    return vec4<f32>(hdr_cap_rgb(max(linear, vec3<f32>(0.0))), 0.0);
}
