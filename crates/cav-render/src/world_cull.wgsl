// Cavendish S4 / TASK-S25-48: GPU frustum culling across all world LOD levels `0..11`, one thread
// per drawn chunk or coarse brick; its CPU twin is `world::visible`.

struct Cull {
    // The frustum's six planes (xyz normal pointing in, w offset) in the target's frame.
    planes: array<vec4<f32>, 6>,
    // x: how many draws this frame; y, z, w: unused.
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

@group(0) @binding(0) var<uniform> cull: Cull;
@group(0) @binding(1) var<storage, read> draws: array<Draw>;
@group(0) @binding(2) var<storage, read> cull_slots: array<Slot>;
@group(0) @binding(3) var<storage, read_write> indirect: array<Indirect>;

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
}
