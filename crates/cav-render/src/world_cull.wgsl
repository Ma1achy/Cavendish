// Cavendish S4 / TASK-S25-48 + Opt Wave 3A + TASK-S25-51: GPU frustum culling,
// Two-Phase Reversed-Z Hi-Z occlusion culling (`r32float` `textureLoad`), and deterministic
// 64-item cluster compaction across all world LOD levels `0..11`; its CPU twin is `world::visible`.

const CLUSTER_ITEMS: u32 = 64u;
const QUAD_CLUSTER_INDICES: u32 = 384u;
const QUAD_CLUSTER_VERTS: u32 = 256u;
const SURF_CLUSTER_VERTS: u32 = 192u;

const HIZ_FLAG_ENABLE: u32 = 1u;
const HIZ_FLAG_BEHIND_NEAR_BYPASS: u32 = 2u;
const HIZ_FLAG_OFFSCREEN_BYPASS: u32 = 4u;
const HIZ_FLAG_ORTHO: u32 = 8u;

const CLUSTER_P2_CAND_BIT: u32 = 0x80000000u;
const CLUSTER_P2_CULLED_BIT: u32 = 0x40000000u;
const CLUSTER_COUNT_MASK: u32 = 0x00FFFFFFu;

struct Cull {
    // The frustum's six planes (xyz normal pointing in, w offset) in the target's frame.
    planes: array<vec4<f32>, 6>,
    // x: total draws; y: chunk_draw_end; z: quad_draw_end; w: max_quad_clusters (surface base).
    counts: vec4<u32>,
    // Previous-frame view_proj transformed into current target-relative space (Phase 1 Hi-Z).
    prev_view_proj: mat4x4<f32>,
    // Current-frame view_proj in current target-relative space (Phase 2 Hi-Z).
    curr_view_proj: mat4x4<f32>,
    // x: prev_hiz_width; y: prev_hiz_height; z: prev_hiz_max_mip; w: prev_hiz_valid (0 or 1).
    prev_hiz: vec4<u32>,
    // x: curr_hiz_width; y: curr_hiz_height; z: curr_hiz_max_mip; w: HIZ_FLAG_* bitmask.
    curr_hiz: vec4<u32>,
    // x: prev_near; y: curr_near; z: screen_pad_px; w: visual sway inflate (m).
    hiz_params: vec4<f32>,
};

struct Slot {
    // Camera-relative lower corner `lo` (xyz, metres) and cell pitch `pitch * 2^level` (w, metres).
    lo_cell: vec4<f32>,
    // Camera-relative upper corner `hi` (xyz, metres) and padding `w`.
    hi_pad: vec4<f32>,
    // x: level; y: (tag << 1) | whole; z: brick key hash; w: reserved.
    info: vec4<u32>,
};

struct Draw {
    // The slot index; its index count (six a quad); its first quad in the world's quad buffer;
    // its first quad in the frame's one draw.
    slot: u32,
    count: u32,
    offset: u32,
    start: u32,
};

struct Indirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct VisibleDraw {
    draw_idx: u32,
    cluster_prefix: u32,
    item_count: u32,
    cat: u32,
};

@group(0) @binding(0) var<uniform> cull: Cull;
@group(0) @binding(1) var<storage, read> draws: array<Draw>;
@group(0) @binding(2) var<storage, read> cull_slots: array<Slot>;
@group(0) @binding(3) var<storage, read_write> indirect: array<Indirect>;
// [0..14): 2 DrawIndexedIndirectArgs (chunks @ 0, bricks @ 5) + 1 DrawIndirectArgs (surfaces @ 10);
// metadata [16..32).
@group(0) @binding(4) var<storage, read_write> compact_indirect: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible_draws: array<VisibleDraw>;
@group(0) @binding(6) var<storage, read_write> draw_clusters: array<u32>;
@group(0) @binding(7) var<storage, read_write> visible_clusters: array<vec2<u32>>;

@group(1) @binding(0) var<storage, read_write> dispatch_indirect: array<u32>;

@group(2) @binding(0) var hiz_tex: texture_2d<f32>;

// Whether the box from `lo` of side `side`, inflated by `inflate` metres for visual-only sway,
// is on the inner side of every plane (the corner farthest along each plane's normal tested):
// the CPU twin is `world::visible_inflated`.
fn box_visible(lo: vec3<f32>, side: f32, inflate: f32) -> bool {
    let lo_e = lo - vec3<f32>(inflate);
    let hi_e = lo + vec3<f32>(side + inflate);
    for (var p = 0u; p < 6u; p = p + 1u) {
        let plane = cull.planes[p];
        let far = select(lo_e, hi_e, plane.xyz > vec3<f32>(0.0));
        if dot(plane.xyz, far) + plane.w < 0.0 {
            return false;
        }
    }
    return true;
}

// Conservative Reversed-Z Hi-Z AABB occlusion test against an unfilterable `r32float` min-depth
// pyramid (`textureLoad` only, <= 2x2 footprint). Returns `true` ONLY when every corner projects
// strictly behind the conservative minimum depth across the expanded screen footprint.
fn hiz_box_occluded(
    lo: vec3<f32>,
    hi: vec3<f32>,
    view_proj: mat4x4<f32>,
    hiz_dims: vec2<u32>,
    max_mip: u32,
    near_plane: f32,
    behind_near_bypass: bool,
    offscreen_bypass: bool,
    is_ortho: bool,
    screen_pad_px: f32,
) -> bool {
    if hiz_dims.x == 0u || hiz_dims.y == 0u {
        return false;
    }
    var uv_min = vec2<f32>(1.0e30, 1.0e30);
    var uv_max = vec2<f32>(-1.0e30, -1.0e30);
    var box_max_z = 0.0;
    var any_behind = false;

    for (var corner = 0u; corner < 8u; corner = corner + 1u) {
        let p = vec3<f32>(
            select(lo.x, hi.x, (corner & 1u) != 0u),
            select(lo.y, hi.y, (corner & 2u) != 0u),
            select(lo.z, hi.z, (corner & 4u) != 0u),
        );
        let clip = view_proj * vec4<f32>(p, 1.0);
        if is_ortho {
            if clip.w <= 1.0e-6 || clip.z > clip.w {
                any_behind = true;
            }
        } else {
            if clip.w <= near_plane || (clip.w - clip.z) <= 0.0 {
                any_behind = true;
            }
        }
        if clip.w > 1.0e-6 {
            let inv_w = 1.0 / clip.w;
            let ndc = clip.xy * inv_w;
            let uv = vec2<f32>(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
            uv_min = min(uv_min, uv);
            uv_max = max(uv_max, uv);
            let z = clamp(clip.z * inv_w, 0.0, 1.0);
            box_max_z = max(box_max_z, z);
        }
    }

    if any_behind {
        if behind_near_bypass {
            return false;
        }
        if uv_max.x < uv_min.x {
            return true;
        }
    }

    if offscreen_bypass {
        if uv_min.x < 0.0 || uv_min.y < 0.0 || uv_max.x > 1.0 || uv_max.y > 1.0 {
            return false;
        }
    }

    let c_uv_min = clamp(uv_min, vec2<f32>(0.0), vec2<f32>(1.0));
    let c_uv_max = clamp(uv_max, vec2<f32>(0.0), vec2<f32>(1.0));
    let dims_f = vec2<f32>(f32(hiz_dims.x), f32(hiz_dims.y));
    let dims_i = vec2<i32>(i32(hiz_dims.x), i32(hiz_dims.y));

    let px_min_f = floor(c_uv_min * dims_f - vec2<f32>(screen_pad_px));
    let px_max_f = floor(c_uv_max * dims_f + vec2<f32>(screen_pad_px));
    let p0 = clamp(vec2<i32>(px_min_f), vec2<i32>(0), dims_i - vec2<i32>(1));
    let p1 = clamp(vec2<i32>(px_max_f), vec2<i32>(0), dims_i - vec2<i32>(1));

    let span = u32(max(max(p1.x - p0.x, p1.y - p0.y), 0));
    var mip = 0u;
    if span > 1u {
        mip = 32u - countLeadingZeros(span - 1u);
    }
    mip = min(mip, max_mip);

    let mip_w = max(i32(hiz_dims.x >> mip), 1);
    let mip_h = max(i32(hiz_dims.y >> mip), 1);
    let t0 = min(vec2<i32>(vec2<u32>(p0) >> vec2<u32>(mip)), vec2<i32>(mip_w - 1, mip_h - 1));
    let t1 = min(vec2<i32>(vec2<u32>(p1) >> vec2<u32>(mip)), vec2<i32>(mip_w - 1, mip_h - 1));

    var hiz_min = 1.0;
    let mip_i = i32(mip);
    for (var ty = t0.y; ty <= t1.y; ty = ty + 1) {
        for (var tx = t0.x; tx <= t1.x; tx = tx + 1) {
            hiz_min = min(hiz_min, textureLoad(hiz_tex, vec2<i32>(tx, ty), mip_i).x);
        }
    }

    return box_max_z < hiz_min;
}

fn slot_cull_pad(i: u32, slot: Slot) -> f32 {
    // Coarse smooth surfaces (`level >= 1`) can protrude up to `0.5 * cell` at `m = 0` and morph up to
    // `sqrt(12) ≈ 3.464 * cell` (`MAX_PARENT_DIST_SQ`) to their parent vertex (`0.5 + 3.464 = 3.964 < 4.0`).
    // `QuadArena` draws (`i < cull.counts.z`) carry visual-sway `inflate` in `slot.hi_pad.w`, while
    // `SurfaceArena` draws (`i >= cull.counts.z`) store `vert_base` bits there and read `cull.hiz_params.w`.
    let margin = select(0.0, 4.0 * slot.lo_cell.w, slot.info.x > 0u);
    let sway_pad = select(cull.hiz_params.w, max(slot.hi_pad.w, cull.hiz_params.w), i < cull.counts.z);
    return margin + sway_pad;
}

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cull.counts.x {
        return;
    }
    let d = draws[i];
    let slot = cull_slots[d.slot];
    let pad = slot_cull_pad(i, slot);
    let seen = box_visible(slot.lo_cell.xyz, slot.lo_cell.w * 32.0, pad);
    if !seen {
        indirect[i] = Indirect(d.count, 0u, 0u, 0, 0u);
        draw_clusters[i] = 0u;
        return;
    }

    let is_surf = i >= cull.counts.z;
    let items = select(d.count / 6u, d.count / 3u, is_surf);
    let n_clusters = select((items + CLUSTER_ITEMS - 1u) / CLUSTER_ITEMS, 0u, items == 0u);
    if n_clusters == 0u {
        indirect[i] = Indirect(d.count, 1u, 0u, 0, 0u);
        draw_clusters[i] = 0u;
        return;
    }

    let hiz_on = (cull.curr_hiz.w & HIZ_FLAG_ENABLE) != 0u;
    let prev_valid = cull.prev_hiz.w != 0u;
    var occluded = false;
    if hiz_on && prev_valid {
        let tang_pad = 0.02 * slot.lo_cell.w;
        let lo_hiz = slot.lo_cell.xyz - vec3<f32>(pad + tang_pad);
        let hi_hiz = slot.lo_cell.xyz + vec3<f32>(slot.lo_cell.w * 32.0 + pad + tang_pad);
        let near_bypass = (cull.curr_hiz.w & HIZ_FLAG_BEHIND_NEAR_BYPASS) != 0u;
        let off_bypass = (cull.curr_hiz.w & HIZ_FLAG_OFFSCREEN_BYPASS) != 0u;
        let is_ortho = (cull.curr_hiz.w & HIZ_FLAG_ORTHO) != 0u;
        occluded = hiz_box_occluded(
            lo_hiz,
            hi_hiz,
            cull.prev_view_proj,
            cull.prev_hiz.xy,
            cull.prev_hiz.z,
            cull.hiz_params.x,
            near_bypass,
            off_bypass,
            is_ortho,
            cull.hiz_params.z,
        );
    }

    if occluded {
        indirect[i] = Indirect(d.count, 0u, 0u, 0, 0u);
        draw_clusters[i] = n_clusters | CLUSTER_P2_CAND_BIT;
    } else {
        indirect[i] = Indirect(d.count, 1u, 0u, 0, 0u);
        draw_clusters[i] = n_clusters;
    }
}

@compute @workgroup_size(64)
fn cs_cull_phase2(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cull.counts.x || compact_indirect[25] == 0u {
        return;
    }
    let raw = draw_clusters[i];
    if (raw & CLUSTER_P2_CAND_BIT) == 0u {
        draw_clusters[i] = 0u;
        return;
    }
    let n_clusters = raw & CLUSTER_COUNT_MASK;
    let d = draws[i];
    let slot = cull_slots[d.slot];
    let pad = slot_cull_pad(i, slot);
    let tang_pad = 0.02 * slot.lo_cell.w;
    let lo_hiz = slot.lo_cell.xyz - vec3<f32>(pad + tang_pad);
    let hi_hiz = slot.lo_cell.xyz + vec3<f32>(slot.lo_cell.w * 32.0 + pad + tang_pad);
    let near_bypass = (cull.curr_hiz.w & HIZ_FLAG_BEHIND_NEAR_BYPASS) != 0u;
    let is_ortho = (cull.curr_hiz.w & HIZ_FLAG_ORTHO) != 0u;
    let occluded = hiz_box_occluded(
        lo_hiz,
        hi_hiz,
        cull.curr_view_proj,
        cull.curr_hiz.xy,
        cull.curr_hiz.z,
        cull.hiz_params.y,
        near_bypass,
        false,
        is_ortho,
        cull.hiz_params.z,
    );
    if occluded {
        draw_clusters[i] = CLUSTER_P2_CULLED_BIT;
    } else {
        draw_clusters[i] = n_clusters;
        indirect[i].instance_count = 1u;
    }
}

var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_vis: array<u32, 256>;

fn scan_category(
    lid: u32,
    range_start: u32,
    range_end: u32,
    vis_base: u32,
    cat: u32,
    phase2: bool,
    skip_all: bool,
) -> vec3<u32> {
    var total_clusters = 0u;
    var total_draws = 0u;
    var total_extra = 0u;
    for (var base = range_start; base < range_end; base = base + 256u) {
        let idx = base + lid;
        let is_active = !skip_all && (idx < range_end);
        var raw = 0u;
        if is_active {
            raw = draw_clusters[idx];
        }
        var c_cnt = 0u;
        var extra_flag = 0u;
        if is_active {
            if phase2 {
                let still_culled = (raw & CLUSTER_P2_CULLED_BIT) != 0u;
                let not_cand = (raw & CLUSTER_P2_CAND_BIT) != 0u;
                extra_flag = select(0u, 1u, still_culled);
                c_cnt = select(raw & CLUSTER_COUNT_MASK, 0u, still_culled || not_cand);
            } else {
                let is_cand = (raw & CLUSTER_P2_CAND_BIT) != 0u;
                extra_flag = select(0u, 1u, is_cand);
                c_cnt = select(raw & CLUSTER_COUNT_MASK, 0u, is_cand);
            }
        }
        let v_flag = select(0u, 1u, is_active && (c_cnt > 0u));
        wg_scan[lid] = c_cnt;
        wg_vis[lid] = v_flag | (extra_flag << 16u);
        workgroupBarrier();
        for (var s = 1u; s < 256u; s = s << 1u) {
            var add_c = 0u;
            var add_v = 0u;
            if lid >= s {
                add_c = wg_scan[lid - s];
                add_v = wg_vis[lid - s];
            }
            workgroupBarrier();
            wg_scan[lid] = wg_scan[lid] + add_c;
            wg_vis[lid] = wg_vis[lid] + add_v;
            workgroupBarrier();
        }
        if v_flag == 1u {
            let vis_here = wg_vis[lid] & 0xFFFFu;
            let excl_c = total_clusters + wg_scan[lid] - c_cnt;
            let excl_v = total_draws + vis_here - v_flag;
            let d_count = draws[idx].count;
            let item_count = select(d_count / 6u, d_count, cat == 2u);
            visible_draws[vis_base + excl_v] = VisibleDraw(idx, excl_c, item_count, cat);
        }
        total_clusters = total_clusters + wg_scan[255u];
        total_draws = total_draws + (wg_vis[255u] & 0xFFFFu);
        total_extra = total_extra + (wg_vis[255u] >> 16u);
        workgroupBarrier();
    }
    return vec3<u32>(total_draws, total_clusters, total_extra);
}

fn write_scan_outputs(
    res_chunk: vec3<u32>,
    res_brick: vec3<u32>,
    res_surf: vec3<u32>,
    vis_brick_base: u32,
    vis_surf_base: u32,
    phase2: bool,
) {
    let n_chunk_c = res_chunk.y;
    let n_brick_c = res_brick.y;
    let n_surf_c = res_surf.y;

    // Chunks: DrawIndexedIndirectArgs (index_count, instance_count, first_index, base_vertex, first_instance)
    compact_indirect[0] = select(0u, QUAD_CLUSTER_INDICES, n_chunk_c > 0u);
    compact_indirect[1] = n_chunk_c;
    compact_indirect[2] = 0u;
    compact_indirect[3] = 0u;
    compact_indirect[4] = 0u;

    // Bricks: DrawIndexedIndirectArgs starting at cluster `n_chunk_c` via `base_vertex`
    compact_indirect[5] = select(0u, QUAD_CLUSTER_INDICES, n_brick_c > 0u);
    compact_indirect[6] = n_brick_c;
    compact_indirect[7] = 0u;
    compact_indirect[8] = n_chunk_c * QUAD_CLUSTER_VERTS;
    compact_indirect[9] = 0u;

    // Surfaces: DrawIndirectArgs (vertex_count, instance_count, first_vertex, first_instance)
    compact_indirect[10] = n_surf_c * SURF_CLUSTER_VERTS;
    compact_indirect[11] = select(0u, 1u, n_surf_c > 0u);
    compact_indirect[12] = 0u;
    compact_indirect[13] = 0u;
    compact_indirect[14] = 0u;
    compact_indirect[15] = 0u;

    // Metadata for cs_scatter_clusters
    compact_indirect[16] = res_chunk.x;
    compact_indirect[17] = res_brick.x;
    compact_indirect[18] = res_surf.x;
    compact_indirect[19] = n_chunk_c;
    compact_indirect[20] = n_brick_c;
    compact_indirect[21] = n_surf_c;
    compact_indirect[22] = vis_brick_base;
    compact_indirect[23] = vis_surf_base;

    let total_c = n_chunk_c + n_brick_c + n_surf_c;
    let total_vis = res_chunk.x + res_brick.x + res_surf.x;
    let total_extra = res_chunk.z + res_brick.z + res_surf.z;
    if phase2 {
        compact_indirect[26] = total_vis;
        compact_indirect[27] = total_extra;
        compact_indirect[29] = total_c;
        // Indirect workgroup counts for end-of-frame Hi-Z rebuild (resolve at word 4, followed by
        // fused multi-mip downsample passes of up to 4 mips each at words 8, 12, 16, ...).
        // When Phase 2 rescued 0 clusters, zero-workgroup dispatch avoids redundant depth resolve
        // and pyramid downsampling because `gpu.hiz_phase1` already built the exact pyramid.
        let run_end_hiz = total_c > 0u;
        let base_w = max(cull.curr_hiz.x, 1u);
        let base_h = max(cull.curr_hiz.y, 1u);
        let max_mip = cull.curr_hiz.z;
        if run_end_hiz {
            dispatch_indirect[4] = (base_w + 7u) / 8u;
            dispatch_indirect[5] = (base_h + 7u) / 8u;
            dispatch_indirect[6] = 1u;
        } else {
            dispatch_indirect[4] = 0u;
            dispatch_indirect[5] = 1u;
            dispatch_indirect[6] = 1u;
        }
        dispatch_indirect[7] = 0u;
        for (var p = 0u; p < 15u; p = p + 1u) {
            let off = 8u + p * 4u;
            let start_mip = 1u + p * 4u;
            if run_end_hiz && (start_mip <= max_mip) {
                let k = min(4u, (max_mip - start_mip) + 1u);
                let end_mip = (start_mip + k) - 1u;
                let mw = max(base_w >> end_mip, 1u);
                let mh = max(base_h >> end_mip, 1u);
                if k == 1u {
                    dispatch_indirect[off] = (mw + 7u) / 8u;
                    dispatch_indirect[off + 1u] = (mh + 7u) / 8u;
                } else {
                    dispatch_indirect[off] = mw;
                    dispatch_indirect[off + 1u] = mh;
                }
                dispatch_indirect[off + 2u] = 1u;
            } else {
                dispatch_indirect[off] = 0u;
                dispatch_indirect[off + 1u] = 1u;
                dispatch_indirect[off + 2u] = 1u;
            }
            dispatch_indirect[off + 3u] = 0u;
        }
    } else {
        compact_indirect[24] = total_vis + total_extra;
        compact_indirect[25] = total_extra;
        compact_indirect[26] = 0u;
        compact_indirect[27] = 0u;
        compact_indirect[28] = total_c;
        compact_indirect[29] = 0u;
    }

    dispatch_indirect[0] = (total_c + 63u) / 64u;
    dispatch_indirect[1] = 1u;
    dispatch_indirect[2] = 1u;
    dispatch_indirect[3] = 0u;
}

@compute @workgroup_size(256)
fn cs_scan_draws(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let total_draws = cull.counts.x;
    let chunk_end = cull.counts.y;
    let quad_end = cull.counts.z;

    let res_chunk = scan_category(lid, 0u, chunk_end, 0u, 0u, false, false);
    let vis_brick_base = res_chunk.x;
    let res_brick = scan_category(lid, chunk_end, quad_end, vis_brick_base, 1u, false, false);
    let vis_surf_base = vis_brick_base + res_brick.x;
    let res_surf = scan_category(lid, quad_end, total_draws, vis_surf_base, 2u, false, false);

    if lid == 0u {
        write_scan_outputs(res_chunk, res_brick, res_surf, vis_brick_base, vis_surf_base, false);
    }
}

@compute @workgroup_size(256)
fn cs_scan_draws_phase2(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    // Reading a `read_write` storage buffer is non-uniform under WGSL uniformity analysis, so we
    // must NOT early-return before `scan_category` calls `workgroupBarrier()`. Instead, keep
    // control flow uniform across the workgroup and mask active lanes via `skip_all`.
    let skip_all = compact_indirect[25] == 0u;
    let total_draws = cull.counts.x;
    let chunk_end = cull.counts.y;
    let quad_end = cull.counts.z;

    let res_chunk = scan_category(lid, 0u, chunk_end, 0u, 0u, true, skip_all);
    let vis_brick_base = res_chunk.x;
    let res_brick = scan_category(lid, chunk_end, quad_end, vis_brick_base, 1u, true, skip_all);
    let vis_surf_base = vis_brick_base + res_brick.x;
    let res_surf = scan_category(lid, quad_end, total_draws, vis_surf_base, 2u, true, skip_all);

    if lid == 0u {
        write_scan_outputs(res_chunk, res_brick, res_surf, vis_brick_base, vis_surf_base, true);
    }
}

@compute @workgroup_size(64)
fn cs_scatter_clusters(@builtin(global_invocation_id) id: vec3<u32>) {
    let cid = id.x;
    let n_chunk_c = compact_indirect[19];
    let n_brick_c = compact_indirect[20];
    let n_surf_c = compact_indirect[21];
    let total_c = n_chunk_c + n_brick_c + n_surf_c;
    if cid >= total_c {
        return;
    }
    var cat_cid = cid;
    var d_lo = 0u;
    var n_vis = compact_indirect[16];
    var out_idx = cid;
    var is_surf = false;
    if cid >= n_chunk_c {
        if cid < n_chunk_c + n_brick_c {
            cat_cid = cid - n_chunk_c;
            d_lo = compact_indirect[22];
            n_vis = compact_indirect[17];
            out_idx = cid;
        } else {
            cat_cid = cid - (n_chunk_c + n_brick_c);
            d_lo = compact_indirect[23];
            n_vis = compact_indirect[18];
            out_idx = cull.counts.w + cat_cid;
            is_surf = true;
        }
    }
    var lo = d_lo;
    var hi = d_lo + n_vis;
    while (hi - lo) > 1u {
        let mid = (lo + hi) / 2u;
        if visible_draws[mid].cluster_prefix <= cat_cid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let vd = visible_draws[lo];
    let local_cluster = cat_cid - vd.cluster_prefix;
    let cluster_stride = select(CLUSTER_ITEMS, SURF_CLUSTER_VERTS, is_surf);
    let start_item = local_cluster * cluster_stride;
    let count = min(cluster_stride, vd.item_count - start_item);
    visible_clusters[out_idx] = vec2<u32>(vd.draw_idx | (count << 24u), start_item);
}
