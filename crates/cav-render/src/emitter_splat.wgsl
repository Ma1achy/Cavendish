// Cavendish S21 / TASK-S21-20: compute emitter splat curation, indirect bilinear bloom splat
// onto `resolve_scratch` (`1x Rgba16Float`), and indirect core re-add onto `hdr_targets.scene_view`
// (`4x Rgba16Float`) before `BloomPyramid` and `"hdr final"` (`T-BLM5`, `bloom-and-post.md` §3.2).
//
// Concatenated after `tone.wgsl` and `exposure.wgsl` (`neutral_tone`, `hdr_cap_rgb`,
// `TONE_HDR_CAP`). Every bitwise/shift operand is parenthesised so strict WGSL/Tint grammar passes.

const SPLAT_TRANS_STEPS: u32 = 4u;
const SPLAT_THIN_TARGET: f32 = 1.05;
const SPLAT_THIN_LONG_MIN: f32 = 1.5;
const SPLAT_THIN_PUSH: f32 = 5.0e-5;
const SPLAT_TANGENT_PAD: f32 = 8.0e-3;
const SPLAT_SIDE_MAX: u32 = 256u;
const SPLAT_HF_PI: f32 = 3.14159265358979323846;

struct SplatUniform {
    view_proj: mat4x4<f32>,
    // xyz: camera eye relative to target; w: 1.0 if orthographic.
    eye: vec4<f32>,
    // xyz: unit forward look vector; w: unused.
    forward: vec4<f32>,
    // [width, height, 1 / width, 1 / height]
    viewport: vec4<f32>,
    // [emitter_count, ignore_depth (0 or 1), use_cell_scale (0 or 1), capacity]
    counts: vec4<u32>,
    // [buried_faces (0 or 1), cw_negative (0 or 1), thin_w, thin_h]
    tests: vec4<u32>,
    // `[threshold_px, bloom_strength, reserved (1.0; pre-exposure already applied on CPU), frame_cap]`
    splat_params: vec4<f32>,
    // [daylight_on, lit_on, hdr_linear, fog_density]
    daylight_params: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_colour: vec4<f32>,
    sky_ambient: vec4<f32>,
    ground_ambient: vec4<f32>,
    horizon_colour: vec4<f32>,
    aerial_viewport: vec4<f32>,
    aerial_depth: vec4<f32>,
    aerial_rayleigh: vec4<f32>,
    aerial_mie_ext: vec4<f32>,
    aerial_ozone: vec4<f32>,
    aerial_extra: vec4<f32>,
    aerial_height_fog0: vec4<f32>,
    aerial_height_fog1: vec4<f32>,
    aerial_height_fog_ambient: vec4<f32>,
    aerial_height_fog_sun: vec4<f32>,
    aerial_height_fog_sun_dir: vec4<f32>,
};

struct SplatSlot {
    lo_cell: vec4<f32>,
    hi_pad: vec4<f32>,
    info: vec4<u32>,
};

struct SplatDraw {
    slot: u32,
    count: u32,
    offset: u32,
    start: u32,
};

struct SplatInstance {
    // [i0, j0, footprint_side, fx]
    bloom_box: vec4<f32>,
    // [fy, 0, 0, 0]
    bloom_extra: vec4<f32>,
    // Uncapped flux (radiance * area_px * transmittance * pre_exposure) spread by bloom_splat.
    flux_rgb: vec4<f32>,
    // Capped core colour re-added to 4x Rgba16Float scene_view; w is alpha flag (0.0 pre-tone, 1.0 post-tone).
    readd_rgb: vec4<f32>,
    // Clip-space corners (0,0), (1,0), (0,1), (1,1) matching `vs_quad` bit for bit.
    readd_clips: array<vec4<f32>, 4>,
};

struct SplatIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

// Compute bindings (`@group(0)` in `cs_emitter_splat`)
@group(0) @binding(0) var<uniform> su: SplatUniform;
@group(0) @binding(1) var<uniform> splat_emitter_palette: array<vec4<f32>, 256>;
@group(0) @binding(2) var<uniform> splat_colour_palette: array<vec4<f32>, 256>;
@group(0) @binding(3) var<storage, read> emitter_quads: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> splat_slots: array<SplatSlot>;
@group(0) @binding(5) var<storage, read> splat_draws: array<SplatDraw>;
@group(0) @binding(6) var<storage, read> splat_culled: array<u32>;
@group(0) @binding(7) var resolved_depth: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> splat_instances: array<SplatInstance>;
@group(0) @binding(9) var<storage, read_write> splat_indirect: SplatIndirectArgs;

// Render binding (`@group(0)` in `vs_emitter_bloom_splat`, `vs_emitter_scene_readd`, sharing `@binding(0) su`)
@group(0) @binding(10) var<storage, read> draw_instances: array<SplatInstance>;

fn splat_axis_normal(face: u32) -> vec3<f32> {
    let axis = face / 2u;
    let sign = select(-1.0, 1.0, (face % 2u) == 1u);
    var n = vec3<f32>(0.0);
    n[axis] = sign;
    return n;
}

fn splat_slot_position(slot: SplatSlot, cell: vec3<u32>) -> vec3<f32> {
    let raw = slot.lo_cell.xyz + vec3<f32>(cell) * slot.lo_cell.w;
    return select(raw, slot.hi_pad.xyz, cell >= vec3<u32>(32u));
}

fn splat_pad_quad_tangent(pos: vec3<f32>, slot: SplatSlot, axis: u32, corner_uv: vec2<u32>) -> vec3<f32> {
    let pad = SPLAT_TANGENT_PAD * slot.lo_cell.w;
    let du = select(-pad, pad, corner_uv.x != 0u);
    let dv = select(-pad, pad, corner_uv.y != 0u);
    var p = pos;
    p[(axis + 1u) % 3u] = p[(axis + 1u) % 3u] + du;
    p[(axis + 2u) % 3u] = p[(axis + 2u) % 3u] + dv;
    return p;
}

fn splat_apply_buried_edge_fault(clip: vec4<f32>, face: u32, plane: u32) -> vec4<f32> {
    if (su.tests.x == 1u) && ((face / 2u) < 2u) && ((plane == 0u) || (plane == 32u)) {
        return vec4<f32>(clip.xy, min(clip.z + 2.0e-3 * clip.w, 0.9999 * clip.w), clip.w);
    }
    return clip;
}

fn splat_thin_face_offset(px: array<vec2<f32>, 4>, c: vec2<u32>) -> vec2<f32> {
    let eu = px[1] - px[0];
    let ev = px[2] - px[0];
    var long_axis = eu;
    if dot(ev, ev) > dot(long_axis, long_axis) {
        long_axis = ev;
    }
    let long_length = length(long_axis);
    if long_length < SPLAT_THIN_LONG_MIN {
        return vec2<f32>(0.0);
    }
    let dir = long_axis / long_length;
    let perp = vec2<f32>(-dir.y, dir.x);
    var lo = dot(px[0], perp);
    var hi = lo;
    for (var k = 1u; k < 4u; k = k + 1u) {
        let t = dot(px[k], perp);
        lo = min(lo, t);
        hi = max(hi, t);
    }
    let across = hi - lo;
    if across >= SPLAT_THIN_TARGET {
        return vec2<f32>(0.0);
    }
    let u_long = dot(eu, eu) >= dot(ev, ev);
    let group_gap = select(
        0.5 * (px[1] + px[3]) - 0.5 * (px[0] + px[2]),
        0.5 * (px[2] + px[3]) - 0.5 * (px[0] + px[1]),
        u_long,
    );
    var side = select(f32(c.x) * 2.0 - 1.0, f32(c.y) * 2.0 - 1.0, u_long);
    if dot(group_gap, perp) < 0.0 {
        side = -side;
    }
    return perp * side * 0.5 * (SPLAT_THIN_TARGET - across);
}

fn splat_aerial_transmittance(dir_z: f32, distance_m: f32) -> vec3<f32> {
    if su.aerial_viewport.z < 0.5 {
        return vec3<f32>(1.0);
    }
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(1.0);
    }
    let dt = d / f32(SPLAT_TRANS_STEPS);
    let ground_r = su.aerial_depth.w;
    let h0 = max(su.aerial_depth.z, 0.0);
    let r = ground_r + h0;
    let dg0 = h0 * (2.0 * ground_r + h0);
    var tau = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < SPLAT_TRANS_STEPS; s = s + 1u) {
        let t = (f32(s) + 0.5) * dt;
        let dg = max(0.0, dg0 + t * (2.0 * r * dir_z + t));
        let h = dg / (sqrt(ground_r * ground_r + dg) + ground_r);
        let dr = exp(-h * su.aerial_rayleigh.w);
        let dm = exp(-h * su.aerial_mie_ext.w);
        let doz = max(0.0, 1.0 - abs(h - su.aerial_ozone.w) * su.aerial_extra.x);
        let ext = su.aerial_rayleigh.xyz * dr + su.aerial_mie_ext.xyz * dm + su.aerial_ozone.xyz * doz;
        tau = tau + ext * dt;
    }
    return exp(-tau);
}

fn splat_height_fog_above_tau(sigma0: f32, inv_h: f32, h_a: f32, h_b: f32, seg_len: f32) -> f32 {
    if seg_len <= 0.0 || sigma0 <= 0.0 {
        return 0.0;
    }
    let h_lo = max(min(h_a, h_b), 0.0);
    let delta = abs(h_b - h_a) * inv_h;
    var phi = 1.0;
    if delta < 1.0e-4 {
        phi = 1.0 - delta * (0.5 - delta * ((1.0 / 6.0) - delta * (1.0 / 24.0)));
    } else {
        phi = (1.0 - exp(-delta)) / delta;
    }
    return sigma0 * seg_len * exp(-h_lo * inv_h) * phi;
}

fn splat_height_fog_transmittance(z0: f32, dir_z: f32, distance_m: f32) -> f32 {
    let sigma0 = su.aerial_height_fog0.x;
    let max_op = clamp(su.aerial_height_fog0.w, 0.0, 1.0);
    let d = max(distance_m, 0.0);
    if su.aerial_viewport.z < 0.5 || sigma0 <= 0.0 || max_op <= 0.0 || d <= 0.0 {
        return 1.0;
    }
    let base_z = su.aerial_height_fog0.y;
    let inv_h = su.aerial_height_fog0.z;
    let h_a = z0 - base_z;
    let h_b = h_a + d * dir_z;
    var tau = 0.0;
    if h_a <= 0.0 && h_b <= 0.0 {
        tau = sigma0 * d;
    } else if h_a >= 0.0 && h_b >= 0.0 {
        tau = splat_height_fog_above_tau(sigma0, inv_h, h_a, h_b, d);
    } else {
        let abs_a = abs(h_a);
        let abs_b = abs(h_b);
        let denom = abs_a + abs_b;
        let frac = select(0.5, clamp(abs_a / denom, 0.0, 1.0), denom > 1.0e-6);
        let l1 = frac * d;
        let l2 = d - l1;
        if h_a < 0.0 {
            tau = sigma0 * l1 + splat_height_fog_above_tau(sigma0, inv_h, 0.0, max(h_b, 0.0), l2);
        } else {
            tau = splat_height_fog_above_tau(sigma0, inv_h, max(h_a, 0.0), 0.0, l1) + sigma0 * l2;
        }
    }
    return max(exp(-tau), 1.0 - max_op);
}

fn splat_height_fog_colour(dir: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(dir, su.aerial_height_fog_sun_dir.xyz), -1.0, 1.0);
    let g = su.aerial_height_fog1.z;
    let g2 = g * g;
    let base = max(1.0 + g2 - 2.0 * g * cos_theta, 1.0e-6);
    let phase = (3.0 / (8.0 * SPLAT_HF_PI)) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        / ((2.0 + g2) * base * sqrt(base));
    let sun_w = su.aerial_height_fog1.y * 0.5 * SPLAT_HF_PI * phase;
    return su.aerial_height_fog_ambient.xyz + su.aerial_height_fog_sun.xyz * sun_w;
}

fn splat_surface_shade(base: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if su.daylight_params.y < 0.5 {
        return base;
    }
    if su.daylight_params.x > 0.5 {
        let cos_sun = max(dot(normal, su.sun_dir.xyz), 0.0);
        let ambient = mix(su.ground_ambient.xyz, su.sky_ambient.xyz, 0.5 + 0.5 * normal.z);
        return base * (su.sun_colour.xyz * cos_sun + ambient);
    }
    let key = max(dot(normal, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0);
    return base * (0.38 + 0.62 * key);
}

fn splat_footprint_side(max_flux: f32, cap: f32) -> u32 {
    var side = 1u;
    while side < SPLAT_SIDE_MAX && (max_flux / f32(side * side)) > cap {
        side = side * 2u;
    }
    return side;
}

fn splat_cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

@compute @workgroup_size(64)
fn cs_emitter_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= su.counts.x {
        return;
    }
    let em = emitter_quads[idx];
    let draw_idx = em.x;
    if splat_culled[draw_idx * 5u + 1u] == 0u {
        return;
    }
    let thr = su.splat_params.x;
    if thr <= 0.0 || su.viewport.x <= 0.0 || su.viewport.y <= 0.0 {
        return;
    }
    let word0 = em.y;
    let word1 = em.z;
    let material = word1 & 255u;
    let entry = splat_emitter_palette[material];
    if entry.w < 0.5 {
        return;
    }
    var scale = 1.0;
    if su.counts.z != 0u {
        scale = f32((word1 >> 24u) & 255u) / 255.0;
    }
    let rad = max(entry.rgb * scale, vec3<f32>(0.0));
    if max(rad.r, max(rad.g, rad.b)) <= 0.0 {
        return;
    }

    let d = splat_draws[draw_idx];
    let slot = splat_slots[d.slot];
    let plane = word0 & 63u;
    let a = (word0 >> 6u) & 31u;
    let b = (word0 >> 11u) & 31u;
    let width = ((word0 >> 16u) & 31u) + 1u;
    let height = ((word0 >> 21u) & 31u) + 1u;
    let face = (word0 >> 26u) & 7u;
    let axis = face / 2u;
    let normal = splat_axis_normal(face);

    var corner_uvs = array<vec2<u32>, 4>(
        vec2<u32>(0u, 0u),
        vec2<u32>(1u, 0u),
        vec2<u32>(0u, 1u),
        vec2<u32>(1u, 1u),
    );
    var raw_pos: array<vec3<f32>, 4>;
    var raw_clip: array<vec4<f32>, 4>;
    var pad_clip: array<vec4<f32>, 4>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let cuv = corner_uvs[k];
        var cell = vec3<u32>(0u);
        cell[axis] = plane;
        cell[(axis + 1u) % 3u] = a + cuv.x * width;
        cell[(axis + 2u) % 3u] = b + cuv.y * height;
        let p = splat_slot_position(slot, cell);
        raw_pos[k] = p;
        raw_clip[k] = su.view_proj * vec4<f32>(p, 1.0);
        let padded = splat_pad_quad_tangent(p, slot, axis, cuv);
        pad_clip[k] = splat_apply_buried_edge_fault(su.view_proj * vec4<f32>(padded, 1.0), face, plane);
    }

    let mid_pos = 0.25 * (raw_pos[0] + raw_pos[1] + raw_pos[2] + raw_pos[3]);
    let to_eye = select(su.eye.xyz - mid_pos, -su.forward.xyz, su.eye.w > 0.5);
    if dot(normal, to_eye) <= 0.0 {
        return;
    }

    if raw_clip[0].w <= 1.0e-6 || raw_clip[1].w <= 1.0e-6 || raw_clip[2].w <= 1.0e-6 || raw_clip[3].w <= 1.0e-6 {
        return;
    }

    let vp = su.viewport.xy;
    let to_px = vec2<f32>(0.5, -0.5) * vp;
    let half_vp = 0.5 * vp;
    var s: array<vec2<f32>, 4>;
    var min_ndc_z = 1.0e9;
    var max_ndc_z = -1.0e9;
    for (var k = 0u; k < 4u; k = k + 1u) {
        s[k] = raw_clip[k].xy / raw_clip[k].w * to_px + half_vp;
        let z = raw_clip[k].z / raw_clip[k].w;
        min_ndc_z = min(min_ndc_z, z);
        max_ndc_z = max(max_ndc_z, z);
    }
    let max_side = max(
        max(length(s[1] - s[0]), length(s[3] - s[2])),
        max(length(s[2] - s[0]), length(s[3] - s[1])),
    );
    if max_side >= thr {
        return;
    }
    if max_ndc_z < 0.0 || min_ndc_z > 1.0 {
        return;
    }

    let min_s = min(min(s[0], s[1]), min(s[2], s[3]));
    let max_s = max(max(s[0], s[1]), max(s[2], s[3]));
    if max_s.x < -1.0 || min_s.x >= vp.x + 1.0 || max_s.y < -1.0 || min_s.y >= vp.y + 1.0 {
        return;
    }

    let area_px = 0.5 * abs(splat_cross2(s[1] - s[0], s[3] - s[0]))
        + 0.5 * abs(splat_cross2(s[3] - s[0], s[2] - s[0]));
    if area_px <= 0.0 {
        return;
    }

    var readd_clips = pad_clip;
    let thin_vp = vec2<f32>(f32(su.tests.z), f32(su.tests.w));
    if thin_vp.x > 0.0
        && pad_clip[0].w > 1.0e-6
        && pad_clip[1].w > 1.0e-6
        && pad_clip[2].w > 1.0e-6
        && pad_clip[3].w > 1.0e-6
    {
        var thin_px: array<vec2<f32>, 4>;
        for (var k = 0u; k < 4u; k = k + 1u) {
            thin_px[k] = pad_clip[k].xy / pad_clip[k].w * 0.5 * thin_vp;
        }
        for (var k = 0u; k < 4u; k = k + 1u) {
            let off = splat_thin_face_offset(thin_px, corner_uvs[k]);
            if off.x != 0.0 || off.y != 0.0 {
                readd_clips[k] = vec4<f32>(
                    pad_clip[k].xy + off / (0.5 * thin_vp) * pad_clip[k].w,
                    pad_clip[k].z * (1.0 - SPLAT_THIN_PUSH),
                    pad_clip[k].w,
                );
            }
        }
    }

    // Depth occlusion check against conservative `resolved_depth` (`min` across MSAA samples, Reversed-Z)
    if su.counts.y == 0u {
        let dims = vec2<i32>(i32(vp.x), i32(vp.y));
        let x0 = clamp(i32(floor(min_s.x)), 0, dims.x - 1);
        let x1 = clamp(i32(floor(max_s.x)), 0, dims.x - 1);
        let y0 = clamp(i32(floor(min_s.y)), 0, dims.y - 1);
        let y1 = clamp(i32(floor(max_s.y)), 0, dims.y - 1);
        var min_scene_depth = 1.0;
        let x_hi = min(x1, x0 + 15);
        let y_hi = min(y1, y0 + 15);
        for (var py = y0; py <= y_hi; py = py + 1) {
            for (var px = x0; px <= x_hi; px = px + 1) {
                min_scene_depth = min(min_scene_depth, textureLoad(resolved_depth, vec2<i32>(px, py), 0).r);
            }
        }
        // Nearest corner `max_ndc_z` over unpadded quad corners bounds every point on the quad in
        // Reversed-Z; a 2e-6 tolerance covers single-texel float rounding without masking close
        // orthographic occluders.
        if min_scene_depth > max_ndc_z + 2.0e-6 {
            return;
        }
    }

    let centre_px = 0.25 * (s[0] + s[1] + s[2] + s[3]);
    let from_eye = mid_pos - su.eye.xyz;
    let ortho = su.eye.w > 0.5;
    let raw_dist = select(length(from_eye), dot(from_eye, su.forward.xyz), ortho);
    let dist = max(raw_dist, 0.0);
    var dir = su.forward.xyz;
    if !ortho && raw_dist > 1.0e-6 {
        dir = from_eye / raw_dist;
    }
    let dir_z = clamp(dir.z, -1.0, 1.0);
    let t_rgb = splat_aerial_transmittance(dir_z, dist);
    let hf_on = su.aerial_viewport.z >= 0.5 && su.aerial_height_fog0.x > 0.0 && su.aerial_height_fog0.w > 0.0;
    var t_fog = 1.0;
    var fog_col = vec3<f32>(0.0);
    if hf_on {
        let z0 = select(su.aerial_height_fog1.x, su.aerial_height_fog1.x + (from_eye.z - dist * dir_z), ortho);
        t_fog = splat_height_fog_transmittance(z0, dir_z, dist);
        fog_col = splat_height_fog_colour(dir);
    }
    // `rad` and `shaded` already carry CPU `PreExposure`; do not multiply by `pre` again here.
    let flux_rgb = rad * (t_rgb * t_fog) * area_px;
    let max_flux = max(flux_rgb.r, max(flux_rgb.g, flux_rgb.b));
    let cap = su.splat_params.w;
    let fp_side = splat_footprint_side(max_flux, cap);
    let fp_f = f32(fp_side);
    let start = centre_px - vec2<f32>(0.5 * fp_f);
    let i0 = floor(start.x);
    let j0 = floor(start.y);
    let fx = clamp(start.x - i0, 0.0, 1.0);
    let fy = clamp(start.y - j0, 0.0, 1.0);

    let shaded = splat_surface_shade(splat_colour_palette[material].rgb, normal);
    var linear_total = (shaded + rad) * t_rgb;
    if hf_on {
        linear_total = linear_total * t_fog + fog_col * (1.0 - t_fog);
    }
    let capped_total = hdr_cap_rgb(max(linear_total, vec3<f32>(0.0)));
    var readd = vec4<f32>(capped_total, 0.0);
    if su.daylight_params.x > 0.5
        && su.daylight_params.z >= 0.5
        && su.aerial_viewport.z < 0.5
        && su.daylight_params.w > 0.0
    {
        let fog_f = 1.0 - exp(-su.daylight_params.w * dist);
        readd = vec4<f32>(mix(neutral_tone(capped_total), su.horizon_colour.xyz, fog_f), 1.0);
    }

    let out_idx = atomicAdd(&splat_indirect.instance_count, 1u);
    if out_idx < su.counts.w {
        splat_instances[out_idx] = SplatInstance(
            vec4<f32>(i0, j0, fp_f, fx),
            vec4<f32>(fy, 0.0, 0.0, 0.0),
            vec4<f32>(flux_rgb, 0.0),
            readd,
            readd_clips,
        );
    }
}

struct BloomSplatOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) params: vec4<f32>,
    @location(1) @interpolate(flat) fy_and_flux: vec4<f32>,
};

@vertex
fn vs_emitter_bloom_splat(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> BloomSplatOut {
    let inst = draw_instances[instance];
    let i0 = inst.bloom_box.x;
    let j0 = inst.bloom_box.y;
    let fp = inst.bloom_box.z;
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let c = corners[vertex % 6u];
    let px = vec2<f32>(i0, j0) + c * (fp + 1.0);
    let ndc = vec2<f32>(px.x * su.viewport.z * 2.0 - 1.0, 1.0 - px.y * su.viewport.w * 2.0);
    var out: BloomSplatOut;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.params = inst.bloom_box;
    out.fy_and_flux = vec4<f32>(inst.bloom_extra.x, inst.flux_rgb.rgb);
    return out;
}

@fragment
fn fs_emitter_bloom_splat(in: BloomSplatOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(in.clip.xy);
    let i0 = i32(in.params.x);
    let j0 = i32(in.params.y);
    let fp_i = i32(in.params.z);
    let dx = p.x - i0;
    let dy = p.y - j0;
    if dx < 0 || dx > fp_i || dy < 0 || dy > fp_i {
        discard;
    }
    let fx = in.params.w;
    let fy = in.fy_and_flux.x;
    let wx = select(1.0, select(1.0 - fx, fx, dx == fp_i), dx == 0 || dx == fp_i) / in.params.z;
    let wy = select(1.0, select(1.0 - fy, fy, dy == fp_i), dy == 0 || dy == fp_i) / in.params.z;
    let rgb = hdr_cap_rgb(in.fy_and_flux.yzw * (wx * wy));
    return vec4<f32>(rgb, 0.0);
}

struct ReaddOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) colour: vec4<f32>,
};

@vertex
fn vs_emitter_scene_readd(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> ReaddOut {
    let inst = draw_instances[instance];
    var idx = array<u32, 6>(0u, 1u, 3u, 0u, 3u, 2u);
    var out: ReaddOut;
    out.clip = inst.readd_clips[idx[vertex % 6u]];
    out.colour = inst.readd_rgb;
    return out;
}

@fragment
fn fs_emitter_scene_readd(in: ReaddOut) -> @location(0) vec4<f32> {
    return in.colour;
}
