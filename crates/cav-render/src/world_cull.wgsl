// Cavendish S4 / TASK-S25-48 + Opt Wave 3A: GPU frustum culling and deterministic cluster
// compaction across all world LOD levels `0..11`; its CPU twin is `world::visible`.

const CLUSTER_ITEMS: u32 = 64u;
const QUAD_CLUSTER_VERTS: u32 = 384u;
const SURF_CLUSTER_VERTS: u32 = 192u;

struct Cull {
    // The frustum's six planes (xyz normal pointing in, w offset) in the target's frame.
    planes: array<vec4<f32>, 6>,
    // x: total draws; y: chunk_draw_end; z: quad_draw_end; w: max_quad_clusters (surface base).
    counts: vec4<u32>,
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
// [0..16): 3 DrawIndirectArgs (chunks @ 0, bricks @ 4, surfaces @ 8) + metadata [16..24).
@group(0) @binding(4) var<storage, read_write> compact_indirect: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible_draws: array<VisibleDraw>;
@group(0) @binding(6) var<storage, read_write> draw_clusters: array<u32>;
@group(0) @binding(7) var<storage, read_write> visible_clusters: array<vec2<u32>>;

@group(1) @binding(0) var<storage, read_write> dispatch_indirect: array<u32>;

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

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cull.counts.x {
        return;
    }
    let d = draws[i];
    let slot = cull_slots[d.slot];
    // Coarse smooth surfaces (`level >= 1`) can protrude up to `0.5 * cell` at `m = 0` and morph up to
    // `sqrt(12) ≈ 3.464 * cell` (`MAX_PARENT_DIST_SQ`) to their parent vertex (`0.5 + 3.464 = 3.964 < 4.0`);
    // level-0 chunks (`slot.info.x == 0u`) carry visual-sway `inflate` metres in `slot.hi_pad.w`.
    let margin = select(0.0, 4.0 * slot.lo_cell.w, slot.info.x > 0u);
    let sway_pad = select(slot.hi_pad.w, 0.0, slot.info.x > 0u);
    let seen = box_visible(slot.lo_cell.xyz, slot.lo_cell.w * 32.0, margin + sway_pad);
    indirect[i] = Indirect(d.count, select(0u, 1u, seen), 0u, 0, 0u);
    let is_surf = i >= cull.counts.z;
    let items = select(d.count / 6u, d.count / 3u, is_surf);
    let n_clusters = select((items + CLUSTER_ITEMS - 1u) / CLUSTER_ITEMS, 0u, items == 0u);
    draw_clusters[i] = select(0u, n_clusters, seen);
}

var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_vis: array<u32, 256>;

fn scan_category(
    lid: u32,
    range_start: u32,
    range_end: u32,
    vis_base: u32,
    cat: u32,
) -> vec2<u32> {
    var total_clusters = 0u;
    var total_draws = 0u;
    for (var base = range_start; base < range_end; base = base + 256u) {
        let idx = base + lid;
        let is_active = idx < range_end;
        var c_cnt = 0u;
        if is_active {
            c_cnt = draw_clusters[idx];
        }
        let v_flag = select(0u, 1u, is_active && (c_cnt > 0u));
        wg_scan[lid] = c_cnt;
        wg_vis[lid] = v_flag;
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
            let excl_c = total_clusters + wg_scan[lid] - c_cnt;
            let excl_v = total_draws + wg_vis[lid] - v_flag;
            let d_count = draws[idx].count;
            let item_count = select(d_count / 6u, d_count, cat == 2u);
            visible_draws[vis_base + excl_v] = VisibleDraw(idx, excl_c, item_count, cat);
        }
        total_clusters = total_clusters + wg_scan[255u];
        total_draws = total_draws + wg_vis[255u];
        workgroupBarrier();
    }
    return vec2<u32>(total_draws, total_clusters);
}

@compute @workgroup_size(256)
fn cs_scan_draws(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let total_draws = cull.counts.x;
    let chunk_end = cull.counts.y;
    let quad_end = cull.counts.z;

    let res_chunk = scan_category(lid, 0u, chunk_end, 0u, 0u);
    let vis_brick_base = res_chunk.x;
    let res_brick = scan_category(lid, chunk_end, quad_end, vis_brick_base, 1u);
    let vis_surf_base = vis_brick_base + res_brick.x;
    let res_surf = scan_category(lid, quad_end, total_draws, vis_surf_base, 2u);

    if lid == 0u {
        let n_chunk_c = res_chunk.y;
        let n_brick_c = res_brick.y;
        let n_surf_c = res_surf.y;

        // DrawIndirectArgs: (vertex_count, instance_count, first_vertex, first_instance)
        compact_indirect[0] = n_chunk_c * QUAD_CLUSTER_VERTS;
        compact_indirect[1] = select(0u, 1u, n_chunk_c > 0u);
        compact_indirect[2] = 0u;
        compact_indirect[3] = 0u;

        compact_indirect[4] = n_brick_c * QUAD_CLUSTER_VERTS;
        compact_indirect[5] = select(0u, 1u, n_brick_c > 0u);
        compact_indirect[6] = n_chunk_c * QUAD_CLUSTER_VERTS;
        compact_indirect[7] = 0u;

        compact_indirect[8] = n_surf_c * SURF_CLUSTER_VERTS;
        compact_indirect[9] = select(0u, 1u, n_surf_c > 0u);
        compact_indirect[10] = 0u;
        compact_indirect[11] = 0u;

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
        dispatch_indirect[0] = (total_c + 63u) / 64u;
        dispatch_indirect[1] = 1u;
        dispatch_indirect[2] = 1u;
        dispatch_indirect[3] = 0u;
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
