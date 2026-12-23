// Cavendish S21 / TASK-S21-03: direct sun cast shadows through a camera-centred 3-level
// coarse occupancy volume (`ShadowWindows` / `BlockGrid`). Appended to `world_render.wgsl` by
// `world::render_source` (`crates/cav-render/src/sun_shadow.rs` is its exact `f32` CPU twin).
//
// Bound at `@group(3)` across all world render pipelines (`fs_chunk`, `fs_quad_band_ready`,
// `fs_quad_band`). In the data look or when `sun_shadows` is off (`sun_shadow.params.x == 0u`),
// `sun_shadow_dummy` is bound (`0` shadow-volume bytes allocated), `sun_shadow_visibility`
// returns `1.0` immediately, and every pixel is bit-for-bit unchanged.

const MAX_SUN_SHADOW_STEPS: u32 = 128u;
const MAX_LEVEL_STEPS: u32 = 64u;
const EDGE_FADE_BLOCKS: f32 = 16.0;
const SUN_OCC_WORDS_PER_LEVEL: u32 = 524288u;
const SUN_MACRO_WORDS_PER_LEVEL: u32 = 1024u;
const SUN_MACRO_WORD_OFFSET: u32 = 1572864u;

struct SunShadowUniform {
    // x: 1u when active (0u = off), y: max_steps (<= MAX_SUN_SHADOW_STEPS),
    // z: level_steps (MAX_LEVEL_STEPS), w: control flags (0 = none, 1 = zero offset, 2 = hard edge)
    params: vec4<u32>,
    // xyz: unit sun direction (toward the sun); w: max_distance_m (0.0 = unlimited within volume)
    sun_dir: vec4<f32>,
    // Per-level target-to-window mapping (k = 0, 1, 2):
    // xyz: (target_block - window_lo) as i32; w: packed toroid origin (lox | (loy << 8) | (loz << 16))
    base_toroid: array<vec4<i32>, 3>,
    // xyz: target_frac in [0, 1); w: block_m (metres per block)
    frac_scale: array<vec4<f32>, 3>,
};

@group(3) @binding(0) var<uniform> sun_shadow: SunShadowUniform;
@group(3) @binding(1) var<storage, read> sun_occ: array<u32>;

struct PieceShadowUniform {
    sun_view_proj: mat4x4<f32>,
    // x: active (1.0 when on, 0.0 off), y: normal_bias_m, z: texel_size, w: depth_bias
    params: vec4<f32>,
    // xyz: unit sun direction (toward the sun)
    sun_dir: vec4<f32>,
};

@group(3) @binding(4) var piece_shadow_tex: texture_depth_2d;
@group(3) @binding(5) var piece_shadow_cmp: sampler_comparison;
@group(3) @binding(6) var<uniform> piece_shadow: PieceShadowUniform;

fn piece_shadow_is_on() -> bool {
    return piece_shadow.params.x > 0.5;
}

fn piece_shadow_visibility(pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    if piece_shadow.params.x <= 0.5 {
        return 1.0;
    }
    let ndl = dot(normal, piece_shadow.sun_dir.xyz);
    if ndl <= 0.0 {
        return 1.0;
    }
    let slope_sin = sqrt(max(1.0 - ndl * ndl, 0.0));
    let biased_pos = pos + normal * (piece_shadow.params.y * (0.5 + slope_sin));
    let clip = piece_shadow.sun_view_proj * vec4<f32>(biased_pos, 1.0);
    if clip.w <= 1.0e-6 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }
    let ref_z = min(ndc.z + piece_shadow.params.w, 1.0);
    let t = piece_shadow.params.z;
    let v0 = textureSampleCompareLevel(piece_shadow_tex, piece_shadow_cmp, uv, ref_z);
    let v1 = textureSampleCompareLevel(piece_shadow_tex, piece_shadow_cmp, uv + vec2<f32>(t, 0.0), ref_z);
    let v2 = textureSampleCompareLevel(piece_shadow_tex, piece_shadow_cmp, uv + vec2<f32>(-t, 0.0), ref_z);
    let v3 = textureSampleCompareLevel(piece_shadow_tex, piece_shadow_cmp, uv + vec2<f32>(0.0, t), ref_z);
    let v4 = textureSampleCompareLevel(piece_shadow_tex, piece_shadow_cmp, uv + vec2<f32>(0.0, -t), ref_z);
    return 0.2 * (v0 + v1 + v2 + v3 + v4);
}

fn sun_shadow_is_on() -> bool {
    return sun_shadow.params.x != 0u;
}

fn sun_shadow_toroid(packed: i32) -> vec3<i32> {
    let u = bitcast<u32>(packed);
    return vec3<i32>(i32(u & 255u), i32((u >> 8u) & 255u), i32((u >> 16u) & 255u));
}

fn sun_occ_get(level: u32, idx: vec3<i32>, toroid: vec3<i32>) -> bool {
    let m = (idx + toroid) & vec3<i32>(255);
    let bit = u32(m.x + 256 * (m.y + 256 * m.z));
    let word = level * SUN_OCC_WORDS_PER_LEVEL + (bit >> 5u);
    return ((sun_occ[word] >> (bit & 31u)) & 1u) == 1u;
}

fn sun_macro_is_nonempty(level: u32, idx: vec3<i32>, toroid: vec3<i32>) -> bool {
    let m = vec3<u32>((idx + toroid) & vec3<i32>(255));
    let mm = m >> vec3<u32>(3u);
    let word = SUN_MACRO_WORD_OFFSET + level * SUN_MACRO_WORDS_PER_LEVEL + (mm.y + 32u * mm.z);
    return ((sun_occ[word] >> mm.x) & 1u) != 0u;
}

fn sun_macro_axis_steps(
    is_active: bool,
    rem: i32,
    tmax: f32,
    inv_d: f32,
    abs_d: f32,
    t_exit: f32,
    tie_eps: f32,
) -> i32 {
    if !is_active || tmax > t_exit + tie_eps {
        return 0;
    }
    var s = min(rem, i32(floor((t_exit + tie_eps - tmax) * abs_d)) + 1);
    if s < rem && (tmax + f32(s) * inv_d) <= t_exit + tie_eps {
        s = s + 1;
    }
    if s > 0 && (tmax + f32(s - 1) * inv_d) > t_exit + tie_eps {
        s = s - 1;
    }
    return s;
}

fn sun_macro_pair_ties(
    sa: i32,
    ta: f32,
    da: f32,
    abs_da: f32,
    sb: i32,
    tb: f32,
    db: f32,
    abs_db: f32,
    tie_eps: f32,
) -> i32 {
    if sa <= 0 || sb <= 0 {
        return 0;
    }
    if abs(ta - tb) <= tie_eps && abs(da - db) * f32(max(sa, sb)) <= tie_eps {
        return min(sa, sb);
    }
    if sa == 1 {
        let j = i32(round((ta - tb) * abs_db));
        return select(0, 1, j >= 0 && j < sb && abs(ta - (tb + f32(j) * db)) <= tie_eps);
    }
    if sb == 1 {
        let i = i32(round((tb - ta) * abs_da));
        return select(0, 1, i >= 0 && i < sa && abs((ta + f32(i) * da) - tb) <= tie_eps);
    }
    var ties = 0;
    for (var i: i32 = 0; i < sa; i = i + 1) {
        let t = ta + f32(i) * da;
        let j = i32(round((t - tb) * abs_db));
        if j >= 0 && j < sb && abs(t - (tb + f32(j) * db)) <= tie_eps {
            ties = ties + 1;
        }
    }
    return ties;
}

fn sun_macro_yz_extra_ties(
    sy: i32,
    ty: f32,
    dy: f32,
    abs_dy: f32,
    sz: i32,
    tz: f32,
    dz: f32,
    abs_dz: f32,
    sx: i32,
    tx: f32,
    dx: f32,
    abs_dx: f32,
    tie_eps: f32,
) -> i32 {
    if sy <= 0 || sz <= 0 {
        return 0;
    }
    if sx > 0 && abs(tx - ty) <= tie_eps && abs(dx - dy) * f32(max(sx, sy)) <= tie_eps {
        return 0;
    }
    if abs(ty - tz) <= tie_eps && abs(dy - dz) * f32(max(sy, sz)) <= tie_eps && sx == 0 {
        return min(sy, sz);
    }
    if sy == 1 {
        let jz = i32(round((ty - tz) * abs_dz));
        if jz >= 0 && jz < sz && abs(ty - (tz + f32(jz) * dz)) <= tie_eps {
            var tied_x = false;
            if sx > 0 {
                let jx = i32(round((ty - tx) * abs_dx));
                tied_x = jx >= 0 && jx < sx && abs(ty - (tx + f32(jx) * dx)) <= tie_eps;
            }
            return select(1, 0, tied_x);
        }
        return 0;
    }
    if sz == 1 {
        let i = i32(round((tz - ty) * abs_dy));
        if i >= 0 && i < sy && abs((ty + f32(i) * dy) - tz) <= tie_eps {
            var tied_x = false;
            if sx > 0 {
                let jx = i32(round((tz - tx) * abs_dx));
                tied_x = jx >= 0 && jx < sx && abs(tz - (tx + f32(jx) * dx)) <= tie_eps;
            }
            return select(1, 0, tied_x);
        }
        return 0;
    }
    var ties = 0;
    for (var i: i32 = 0; i < sy; i = i + 1) {
        let t = ty + f32(i) * dy;
        let jz = i32(round((t - tz) * abs_dz));
        if jz >= 0 && jz < sz && abs(t - (tz + f32(jz) * dz)) <= tie_eps {
            var tied_x = false;
            if sx > 0 {
                let jx = i32(round((t - tx) * abs_dx));
                tied_x = jx >= 0 && jx < sx && abs(t - (tx + f32(jx) * dx)) <= tie_eps;
            }
            if !tied_x {
                ties = ties + 1;
            }
        }
    }
    return ties;
}

fn sun_macro_dda_steps(
    sx: i32,
    sy: i32,
    sz: i32,
    t_max: vec3<f32>,
    inv_dir: vec3<f32>,
    abs_d: vec3<f32>,
    tie_eps: f32,
) -> u32 {
    let raw = sx + sy + sz;
    let active_cnt = select(0, 1, sx > 0) + select(0, 1, sy > 0) + select(0, 1, sz > 0);
    if active_cnt <= 1 {
        return u32(raw);
    }
    let t_xy = sun_macro_pair_ties(sx, t_max.x, inv_dir.x, abs_d.x, sy, t_max.y, inv_dir.y, abs_d.y, tie_eps);
    let t_xz = sun_macro_pair_ties(sx, t_max.x, inv_dir.x, abs_d.x, sz, t_max.z, inv_dir.z, abs_d.z, tie_eps);
    let t_yz = sun_macro_yz_extra_ties(
        sy, t_max.y, inv_dir.y, abs_d.y,
        sz, t_max.z, inv_dir.z, abs_d.z,
        sx, t_max.x, inv_dir.x, abs_d.x,
        tie_eps,
    );
    return u32(max(raw - t_xy - t_xz - t_yz, 1));
}

fn sun_shadow_block_pos(level: u32, p: vec3<f32>) -> vec3<f32> {
    let base = vec3<f32>(sun_shadow.base_toroid[level].xyz);
    let frac = sun_shadow.frac_scale[level].xyz;
    let block_m = sun_shadow.frac_scale[level].w;
    return base + frac + p / block_m;
}

// Returns `1.0` when lit by the direct sun, `0.0` when in umbra (fading smoothly to `1.0` over the
// outer `EDGE_FADE_BLOCKS` of the coarsest volume). `pos` is target-relative metres, `normal` is
// the unit outward face normal, `cell_m` is the rendered cell side in metres, and `eye_xyz` is the
// camera eye in target-relative metres.
fn sun_shadow_visibility_from_eye(
    pos: vec3<f32>,
    normal: vec3<f32>,
    cell_m: f32,
    eye_xyz: vec3<f32>,
) -> f32 {
    if sun_shadow.params.x == 0u || sun_shadow.params.y == 0u {
        return 1.0;
    }
    let dir = sun_shadow.sun_dir.xyz;
    if dot(normal, dir) <= 0.0 {
        return 1.0;
    }
    let max_dist = sun_shadow.sun_dir.w;
    if max_dist > 0.0 {
        let cam_dist = length(pos - eye_xyz);
        if cam_dist >= max_dist {
            return 1.0;
        }
    }

    let ctrl = sun_shadow.params.w;
    let zero_offset = ctrl == 1u;
    let hard_edge = ctrl == 2u;

    // Pick the finest occupancy level whose window encloses `pos` with margin and whose block size
    // is at least half the rendered cell size (so coarse bricks start directly in a matching level).
    var start_k = 3u;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let block_m = sun_shadow.frac_scale[k].w;
        if block_m >= cell_m * 0.5 || k == 2u {
            let off = select(0.05 * block_m + 0.01 * cell_m, 0.0, zero_offset);
            let pb = sun_shadow_block_pos(k, pos + normal * off);
            if all(pb >= vec3<f32>(0.5)) && all(pb < vec3<f32>(255.5)) {
                start_k = k;
                break;
            }
        }
    }
    if start_k >= 3u {
        return 1.0;
    }

    // Coarsest-level edge fade (`1.0` inside `112` blocks of centre, fading to `0.0` at `128`).
    let pb2 = sun_shadow_block_pos(2u, pos);
    let d_centre = abs(pb2 - vec3<f32>(128.0));
    let edge_dist = max(d_centre.x, max(d_centre.y, d_centre.z));
    var edge_fade = clamp((128.0 - edge_dist) / EDGE_FADE_BLOCKS, 0.0, 1.0);
    if hard_edge {
        edge_fade = select(0.0, 1.0, edge_dist < 128.0);
    }
    if edge_fade <= 0.0 {
        return 1.0;
    }

    let step_dir = vec3<i32>(
        select(-1, 1, dir.x > 0.0),
        select(-1, 1, dir.y > 0.0),
        select(-1, 1, dir.z > 0.0),
    );
    let active_axes = vec3<bool>(abs(dir.x) > 1.0e-7, abs(dir.y) > 1.0e-7, abs(dir.z) > 1.0e-7);
    let inv_dir = vec3<f32>(
        select(1.0e30, abs(1.0 / dir.x), active_axes.x),
        select(1.0e30, abs(1.0 / dir.y), active_axes.y),
        select(1.0e30, abs(1.0 / dir.z), active_axes.z),
    );

    var k = start_k;
    var block_m = sun_shadow.frac_scale[k].w;
    var toroid = sun_shadow_toroid(sun_shadow.base_toroid[k].w);
    let p_hit_inside = pos - normal * (0.25 * cell_m);
    var p_cur = pos + normal * select(0.05 * block_m + 0.01 * cell_m, 0.0, zero_offset);
    var p_b = sun_shadow_block_pos(k, p_cur);
    var idx = vec3<i32>(floor(p_b));
    var self_block = vec3<i32>(floor(sun_shadow_block_pos(k, p_hit_inside)));
    var t_max = vec3<f32>(
        select(1.0e30, select(p_b.x - f32(idx.x), f32(idx.x + 1) - p_b.x, dir.x > 0.0) * inv_dir.x, active_axes.x),
        select(1.0e30, select(p_b.y - f32(idx.y), f32(idx.y + 1) - p_b.y, dir.y > 0.0) * inv_dir.y, active_axes.y),
        select(1.0e30, select(p_b.z - f32(idx.z), f32(idx.z + 1) - p_b.z, dir.z > 0.0) * inv_dir.z, active_axes.z),
    );
    var t_blocks = 0.0;
    var level_steps = 0u;
    var logical_steps = 0u;
    let max_steps = min(sun_shadow.params.y, MAX_SUN_SHADOW_STEPS);
    let max_level_steps = sun_shadow.params.z;

    for (var iter: u32 = 0u; iter < MAX_SUN_SHADOW_STEPS; iter = iter + 1u) {
        if logical_steps >= max_steps {
            break;
        }
        let out_of_bounds = any(idx < vec3<i32>(0)) || any(idx >= vec3<i32>(256));
        var skipped_macro = false;
        if !out_of_bounds {
            if !sun_macro_is_nonempty(k, idx, toroid) {
                let local = (idx + toroid) & vec3<i32>(7);
                let m_rem = vec3<i32>(
                    select(local.x + 1, 8 - local.x, step_dir.x > 0),
                    select(local.y + 1, 8 - local.y, step_dir.y > 0),
                    select(local.z + 1, 8 - local.z, step_dir.z > 0),
                );
                let b_rem = vec3<i32>(
                    select(idx.x + 1, 256 - idx.x, step_dir.x > 0),
                    select(idx.y + 1, 256 - idx.y, step_dir.y > 0),
                    select(idx.z + 1, 256 - idx.z, step_dir.z > 0),
                );
                let rem = min(m_rem, b_rem);
                let tx_exit = select(1.0e30, t_max.x + f32(rem.x - 1) * inv_dir.x, active_axes.x);
                let ty_exit = select(1.0e30, t_max.y + f32(rem.y - 1) * inv_dir.y, active_axes.y);
                let tz_exit = select(1.0e30, t_max.z + f32(rem.z - 1) * inv_dir.z, active_axes.z);
                let t_exit = min(tx_exit, min(ty_exit, tz_exit));
                let tie_eps = 1.0e-5;
                let abs_d = abs(dir);
                let sx = sun_macro_axis_steps(active_axes.x, rem.x, t_max.x, inv_dir.x, abs_d.x, t_exit, tie_eps);
                let sy = sun_macro_axis_steps(active_axes.y, rem.y, t_max.y, inv_dir.y, abs_d.y, t_exit, tie_eps);
                let sz = sun_macro_axis_steps(active_axes.z, rem.z, t_max.z, inv_dir.z, abs_d.z, t_exit, tie_eps);
                let dda_steps = sun_macro_dda_steps(sx, sy, sz, t_max, inv_dir, abs_d, tie_eps);
                if dda_steps > 0u
                    && (logical_steps + dda_steps <= max_steps)
                    && (k == 2u || level_steps + dda_steps <= max_level_steps)
                {
                    if sx > 0 {
                        idx.x = idx.x + step_dir.x * sx;
                        t_max.x = t_max.x + f32(sx) * inv_dir.x;
                    }
                    if sy > 0 {
                        idx.y = idx.y + step_dir.y * sy;
                        t_max.y = t_max.y + f32(sy) * inv_dir.y;
                    }
                    if sz > 0 {
                        idx.z = idx.z + step_dir.z * sz;
                        t_max.z = t_max.z + f32(sz) * inv_dir.z;
                    }
                    t_blocks = t_exit;
                    level_steps = level_steps + dda_steps;
                    logical_steps = logical_steps + dda_steps;
                    skipped_macro = true;
                }
            }
            if !skipped_macro {
                let skip_self = !zero_offset && dot(vec3<f32>(idx - self_block), normal) <= 0.5;
                if !skip_self && sun_occ_get(k, idx, toroid) {
                    return 1.0 - edge_fade;
                }
            }
        }
        if skipped_macro {
            continue;
        }
        if out_of_bounds || (k < 2u && level_steps >= max_level_steps) {
            k = k + 1u;
            if k >= 3u {
                return 1.0;
            }
            p_cur = p_cur + dir * (t_blocks * block_m + 0.02 * block_m);
            block_m = sun_shadow.frac_scale[k].w;
            toroid = sun_shadow_toroid(sun_shadow.base_toroid[k].w);
            p_b = sun_shadow_block_pos(k, p_cur);
            idx = vec3<i32>(floor(p_b));
            self_block = vec3<i32>(floor(sun_shadow_block_pos(k, p_hit_inside)));
            t_max = vec3<f32>(
                select(1.0e30, select(p_b.x - f32(idx.x), f32(idx.x + 1) - p_b.x, dir.x > 0.0) * inv_dir.x, active_axes.x),
                select(1.0e30, select(p_b.y - f32(idx.y), f32(idx.y + 1) - p_b.y, dir.y > 0.0) * inv_dir.y, active_axes.y),
                select(1.0e30, select(p_b.z - f32(idx.z), f32(idx.z + 1) - p_b.z, dir.z > 0.0) * inv_dir.z, active_axes.z),
            );
            t_blocks = 0.0;
            level_steps = 0u;
            logical_steps = logical_steps + 1u;
            continue;
        }

        let t_next = min(t_max.x, min(t_max.y, t_max.z));
        let tie_eps = 1.0e-5;
        if active_axes.x && t_max.x <= t_next + tie_eps {
            idx.x = idx.x + step_dir.x;
            t_max.x = t_max.x + inv_dir.x;
        }
        if active_axes.y && t_max.y <= t_next + tie_eps {
            idx.y = idx.y + step_dir.y;
            t_max.y = t_max.y + inv_dir.y;
        }
        if active_axes.z && t_max.z <= t_next + tie_eps {
            idx.z = idx.z + step_dir.z;
            t_max.z = t_max.z + inv_dir.z;
        }
        t_blocks = t_next;
        level_steps = level_steps + 1u;
        logical_steps = logical_steps + 1u;
    }
    return 1.0;
}
