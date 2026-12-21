// Cavendish S21 / TASK-S21-14: Rung 4 (`EmissiveQuality::TopK`) half-resolution compute pass.
// Evaluates per-pixel shadowed top-K (K = 1..=4) nearest emitters with golden-ratio blue-noise
// ray jitter, world-space voxel ray marching through level-0 `occ0`, and temporal reprojection
// (`prev_view_proj` shifted in f64 on host) with `prev_depth` disocclusion rejection
// (`docs/research/emissive-light.md` §§3.4, 6).

const MAX_TOPK_K: u32 = 4u;
const MAX_TOPK_STEPS: u32 = 64u;
const GOLDEN_RATIO: f32 = 0.61803398875;

struct TopKUniform {
    inv_view_proj: mat4x4<f32>,
    // Previous frame view_proj shifted in f64 on host to current camera.origin.
    prev_view_proj: mat4x4<f32>,
    // xyz: camera eye in target-relative metres; w: 1.0 when orthographic.
    eye_ortho: vec4<f32>,
    // xyz: camera forward direction; w: unused.
    cam_fwd: vec4<f32>,
    // xyz: (camera.origin - grid.origin) in metres; w: voxel pitch in metres.
    grid_shift_pitch: vec4<f32>,
    // w: 1.0 when prev history + depth are valid (frame > 0 and same world); xyz: unused (0.0).
    prev_delta_valid: vec4<f32>,
    // [full_w, full_h, half_w, half_h]
    dims: vec4<u32>,
    // [k_count (1..=4), max_steps, candidate_count, frame_index]
    counts: vec4<u32>,
    // [occ_lo.xyz, control_flags (bit 0 = ForceZeroHistory)]
    occ_lo: vec4<i32>,
    // [occ_hi.xyz, daylight_on (1 when daylight active so shadow darkening avoids dimming sun/sky)]
    occ_hi: vec4<i32>,
};

struct TopKEmitterGpu {
    // [pos_rel_cam.xyz, radius_m]
    pos_rad: vec4<f32>,
    // [power_over_4pi.rgb, lobe_code]
    power_lobe: vec4<f32>,
};

@group(0) @binding(0) var<uniform> topk: TopKUniform;
@group(0) @binding(1) var resolved_depth: texture_2d<f32>;
@group(0) @binding(2) var prev_history: texture_2d<f32>;
@group(0) @binding(3) var curr_history: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var prev_depth: texture_2d<f32>;
@group(0) @binding(5) var curr_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var<storage, read> emitters: array<TopKEmitterGpu>;
@group(0) @binding(7) var<storage, read> occ0: array<u32>;

fn topk_lobe_normal(lobe: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    if lobe < 6u {
        n[lobe / 2u] = select(-1.0, 1.0, (lobe % 2u) == 0u);
    }
    return n;
}

fn topk_ign(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
}

fn topk_unproject(full_px: vec2<i32>, depth: f32) -> vec3<f32> {
    let dims = vec2<f32>(f32(topk.dims.x), f32(topk.dims.y));
    let uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let wp = topk.inv_view_proj * ndc;
    return wp.xyz / wp.w;
}

fn topk_occ_solid(v: vec3<i32>) -> bool {
    if any(v < topk.occ_lo.xyz) || any(v >= topk.occ_hi.xyz) {
        return false;
    }
    let m = v & vec3<i32>(255);
    let bit = u32(m.x + 256 * (m.y + 256 * m.z));
    return ((occ0[bit >> 5u] >> (bit & 31u)) & 1u) != 0u;
}

// DDA shadow march in finest-voxel coordinates through `occ0` (`<= max_steps`).
fn topk_shadow_ray(start_grid_m: vec3<f32>, target_grid_m: vec3<f32>, pitch: f32, max_steps: u32) -> f32 {
    let p0 = start_grid_m / pitch;
    let p1 = target_grid_m / pitch;
    let dir = p1 - p0;
    let end_cell = vec3<i32>(floor(p1));
    var cell = vec3<i32>(floor(p0));
    if all(cell == end_cell) {
        return 1.0;
    }
    let step_i = vec3<i32>(select(-1, 1, dir.x >= 0.0), select(-1, 1, dir.y >= 0.0), select(-1, 1, dir.z >= 0.0));
    let safe_dir = vec3<f32>(
        select(1.0, dir.x, abs(dir.x) > 0.0),
        select(1.0, dir.y, abs(dir.y) > 0.0),
        select(1.0, dir.z, abs(dir.z) > 0.0),
    );
    let abs_dir = max(abs(safe_dir), vec3<f32>(1.0e-7));
    let t_delta = vec3<f32>(1.0) / abs_dir;
    let next_bound = vec3<f32>(cell) + vec3<f32>(
        select(0.0, 1.0, dir.x >= 0.0),
        select(0.0, 1.0, dir.y >= 0.0),
        select(0.0, 1.0, dir.z >= 0.0),
    );
    var t_max = select(vec3<f32>(1.0e30), (next_bound - p0) / safe_dir, abs(dir) > vec3<f32>(0.0));

    let limit = min(max_steps, MAX_TOPK_STEPS);
    for (var s = 0u; s < limit; s = s + 1u) {
        if t_max.x <= t_max.y && t_max.x <= t_max.z {
            if t_max.x >= 1.0 { break; }
            cell.x = cell.x + step_i.x;
            t_max.x = t_max.x + t_delta.x;
        } else if t_max.y <= t_max.z {
            if t_max.y >= 1.0 { break; }
            cell.y = cell.y + step_i.y;
            t_max.y = t_max.y + t_delta.y;
        } else {
            if t_max.z >= 1.0 { break; }
            cell.z = cell.z + step_i.z;
            t_max.z = t_max.z + t_delta.z;
        }
        if all(cell == end_cell) {
            return 1.0;
        }
        if topk_occ_solid(cell) {
            return 0.0;
        }
    }
    return 1.0;
}

@compute @workgroup_size(8, 8, 1)
fn cs_topk(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= topk.dims.z || gid.y >= topk.dims.w {
        return;
    }
    let half_px = vec2<i32>(i32(gid.x), i32(gid.y));
    let full_dims = vec2<i32>(i32(topk.dims.x), i32(topk.dims.y));
    let full_px = clamp(half_px * 2, vec2<i32>(0), full_dims - vec2<i32>(1));
    let depth = textureLoad(resolved_depth, full_px, 0).r;
    let cand_n = topk.counts.z;
    let k_target = min(topk.counts.x, MAX_TOPK_K);
    if depth <= 0.0 || cand_n == 0u || k_target == 0u {
        textureStore(curr_history, half_px, vec4<f32>(0.0));
        textureStore(curr_depth, half_px, vec4<f32>(0.0));
        return;
    }

    let pos_cam = topk_unproject(full_px, depth);
    var view_dir = -topk.cam_fwd.xyz;
    if topk.eye_ortho.w <= 0.5 {
        let to_eye = topk.eye_ortho.xyz - pos_cam;
        let len_eye = length(to_eye);
        if len_eye > 1.0e-5 {
            view_dir = to_eye / len_eye;
        }
    }

    // Continuity-guarded finite-difference normal reconstruction (prevents false creases at silhouettes).
    let px_l = clamp(full_px - vec2<i32>(1, 0), vec2<i32>(0), full_dims - vec2<i32>(1));
    let px_r = clamp(full_px + vec2<i32>(1, 0), vec2<i32>(0), full_dims - vec2<i32>(1));
    let px_d = clamp(full_px - vec2<i32>(0, 1), vec2<i32>(0), full_dims - vec2<i32>(1));
    let px_u = clamp(full_px + vec2<i32>(0, 1), vec2<i32>(0), full_dims - vec2<i32>(1));
    let dl = textureLoad(resolved_depth, px_l, 0).r;
    let dr = textureLoad(resolved_depth, px_r, 0).r;
    let dd = textureLoad(resolved_depth, px_d, 0).r;
    let du = textureLoad(resolved_depth, px_u, 0).r;

    let err_l = select(1.0e9, abs(dl - depth) / max(depth, 1.0e-5), dl > 0.0 && px_l.x != full_px.x);
    let err_r = select(1.0e9, abs(dr - depth) / max(depth, 1.0e-5), dr > 0.0 && px_r.x != full_px.x);
    let err_d = select(1.0e9, abs(dd - depth) / max(depth, 1.0e-5), dd > 0.0 && px_d.y != full_px.y);
    let err_u = select(1.0e9, abs(du - depth) / max(depth, 1.0e-5), du > 0.0 && px_u.y != full_px.y);

    var normal = view_dir;
    if min(err_l, err_r) < 0.05 && min(err_d, err_u) < 0.05 {
        let p_x = select(pos_cam - topk_unproject(px_l, dl), topk_unproject(px_r, dr) - pos_cam, err_r <= err_l);
        let p_y = select(pos_cam - topk_unproject(px_d, dd), topk_unproject(px_u, du) - pos_cam, err_u <= err_d);
        let n_raw = cross(p_x, p_y);
        let n_len = length(n_raw);
        if n_len > 1.0e-5 {
            normal = n_raw / n_len;
            if dot(normal, view_dir) < 0.0 {
                normal = -normal;
            }
        }
    }

    var best_idx = array<i32, 4>(-1, -1, -1, -1);
    var best_score = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

    for (var i = 0u; i < cand_n; i = i + 1u) {
        let em = emitters[i];
        let to_em = em.pos_rad.xyz - pos_cam;
        let d2 = max(dot(to_em, to_em), 0.0625);
        let lum = max(em.power_lobe.r, max(em.power_lobe.g, em.power_lobe.b));
        let score = lum / d2;
        if score <= best_score[k_target - 1u] {
            continue;
        }
        var slot = i32(k_target) - 1;
        while slot > 0 && score > best_score[u32(slot - 1)] {
            best_score[u32(slot)] = best_score[u32(slot - 1)];
            best_idx[u32(slot)] = best_idx[u32(slot - 1)];
            slot = slot - 1;
        }
        best_score[u32(slot)] = score;
        best_idx[u32(slot)] = i32(i);
    }

    let pitch = topk.grid_shift_pitch.w;
    let pos_grid = pos_cam + topk.grid_shift_pitch.xyz + normal * (0.25 * pitch);
    let cell_grid = (floor(pos_grid / (2.0 * pitch)) + vec3<f32>(0.5)) * (2.0 * pitch);
    let bn = topk_ign(vec2<f32>(half_px));
    let jitter_u = fract(bn + f32(topk.counts.w) * GOLDEN_RATIO);
    let jitter_v = fract(bn * 1.324717957 + f32(topk.counts.w) * 0.754877666);
    let jit_raw = vec3<f32>(jitter_u - 0.5, jitter_v - 0.5, fract(jitter_u + jitter_v) - 0.5) * (0.8 * pitch);

    var sharp_rgb = vec3<f32>(0.0);
    var shadow_sum = 0.0;
    var weight_sum = 0.0;

    for (var k = 0u; k < k_target; k = k + 1u) {
        let idx = best_idx[k];
        if idx < 0 {
            break;
        }
        let em = emitters[u32(idx)];
        let to_em = em.pos_rad.xyz - pos_cam;
        let d2 = max(dot(to_em, to_em), pitch * pitch);
        let dist = sqrt(d2);
        let dir = to_em / dist;
        let ndl = max(dot(normal, dir), 0.0);
        if ndl <= 0.0 {
            continue;
        }
        let lobe = u32(round(em.power_lobe.w));
        var lobe_cos = 1.0;
        var jit = jit_raw;
        if lobe < 6u {
            let lobe_n = topk_lobe_normal(lobe);
            lobe_cos = max(dot(lobe_n, -dir), 0.0);
            if lobe_cos <= 0.0 {
                continue;
            }
            // Tangential jitter + outward offset keeps recessed face lamps out of solid wall neighbours.
            jit = (jit_raw - lobe_n * dot(jit_raw, lobe_n)) + lobe_n * (0.35 * pitch);
        }
        let em_base = em.pos_rad.xyz + topk.grid_shift_pitch.xyz;
        let em_grid = em_base + jit;
        let vis_px = topk_shadow_ray(pos_grid, em_grid, pitch, topk.counts.y);
        let vis_cell = topk_shadow_ray(cell_grid, em_base, pitch, topk.counts.y);
        let irr = em.power_lobe.rgb * (ndl * lobe_cos / d2);
        let lum = max(irr.r, max(irr.g, irr.b));
        let near_w = 1.0 - smoothstep(1.5 * pitch, 10.0 * pitch, dist);
        if vis_px > 0.5 && vis_cell < 0.5 {
            sharp_rgb = sharp_rgb + irr * (0.12 * near_w);
        }
        if vis_px < 0.5 && vis_cell > 0.5 {
            shadow_sum = shadow_sum + lum * near_w;
        }
        weight_sum = weight_sum + lum;
    }

    // Gate sub-cell clipmap shadow darkening by emitter radiance share vs scene illumination
    // (further attenuated under active daylight) so sunlit surfaces and sky are never falsely dimmed.
    let daylight_scale = select(1.0, 0.35, topk.occ_hi.w != 0);
    let em_share = weight_sum / (weight_sum + 1.5);
    let raw_dark = clamp(0.45 * (shadow_sum / max(weight_sum, 1.0e-5)) * em_share * daylight_scale, 0.0, 0.35);
    let shadow_dark = select(0.0, raw_dark, weight_sum > 1.0e-5);
    var curr = vec4<f32>(min(sharp_rgb, vec3<f32>(8.0)), shadow_dark);

    let force_zero_hist = (topk.occ_lo.w & 1) != 0;
    if !force_zero_hist && topk.prev_delta_valid.w > 0.5 {
        let prev_clip = topk.prev_view_proj * vec4<f32>(pos_cam, 1.0);
        if prev_clip.w > 1.0e-5 {
            let prev_ndc = prev_clip.xyz / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0 {
                let half_dims = vec2<i32>(i32(topk.dims.z), i32(topk.dims.w));
                let prev_px = clamp(vec2<i32>(prev_uv * vec2<f32>(half_dims)), vec2<i32>(0), half_dims - vec2<i32>(1));
                let prev_d = textureLoad(prev_depth, prev_px, 0).r;
                let rel_d = abs(prev_ndc.z - prev_d) / max(prev_d, 1.0e-4);
                if prev_d > 0.0 && rel_d <= 0.05 {
                    let prev_val = textureLoad(prev_history, prev_px, 0);
                    curr = mix(prev_val, curr, 0.25);
                }
            }
        }
    }

    textureStore(curr_history, half_px, curr);
    textureStore(curr_depth, half_px, vec4<f32>(depth, 0.0, 0.0, 0.0));
}
