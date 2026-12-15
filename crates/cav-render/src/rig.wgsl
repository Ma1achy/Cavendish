// Cavendish S6 / TASK-S6-32: instanced drawing of per-bone greedy-meshed voxel grids stored in
// the rig quad arena. Every vertex position is relative to the view's target, in metres
// (`REBUILD §3.4`), with camera subtraction performed in `f64` on the CPU.

struct Globals {
    view_proj: mat4x4<f32>,
    // Camera position relative to the target (xyz); w: 1 when surfaces are lit.
    eye_lit: vec4<f32>,
    // Viewport size in pixels (xy); ground height (z); the far fade distance (w).
    viewport_ground: vec4<f32>,
    // The target's x and y modulo the grid period (xy).
    phase: vec4<f32>,
    ground_surface: vec4<f32>,
    ground_line: vec4<f32>,
    background: vec4<f32>,
};

struct RigQuad {
    // Packed bone-local lattice coordinates:
    //   x: plane | (u0 << 16)
    //   y: u1 | (v0 << 16)
    //   z: v1 | (face << 16)
    //   w: reserved (0)
    coords: vec4<u32>,
    // Linear-space RGBA colour of this greedy quad.
    colour: vec4<f32>,
};

struct RigMesh {
    // Bone-local lattice origin in the bone's frame (xyz, metres) and cell pitch (w, metres).
    origin_pitch: vec4<f32>,
    // x: first quad index in `rig_quads`, y: quad count, z/w: reserved (0).
    quads: vec4<u32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> rig_quads: array<RigQuad>;
@group(1) @binding(1) var<storage, read> rig_meshes: array<RigMesh>;

const FLAG_SELECTED: u32 = 0x80000000u;
const FLAG_PAPER: u32 = 0x40000000u;
const FLAG_TEST_UNFLIPPED: u32 = 0x20000000u;
const MESH_ID_MASK: u32 = 0x1FFFFFFFu;

struct RigOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) offset: vec3<f32>,
};

fn axis_normal(face: u32) -> vec3<f32> {
    let axis = face / 2u;
    let sign = select(-1.0, 1.0, (face & 1u) == 1u);
    var n = vec3<f32>(0.0);
    n[axis] = sign;
    return n;
}

fn rotate_quat(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_rig(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) inst_pos: vec3<f32>,
    @location(1) inst_mesh_flags: u32,
    @location(2) inst_rot: vec4<f32>,
) -> RigOut {
    let mesh_id = inst_mesh_flags & MESH_ID_MASK;
    let mesh = rig_meshes[mesh_id];
    let q = rig_quads[mesh.quads.x + vertex_index / 6u];

    let plane = q.coords.x & 0xFFFFu;
    let u0 = q.coords.x >> 16u;
    let u1 = q.coords.y & 0xFFFFu;
    let v0 = q.coords.y >> 16u;
    let v1 = q.coords.z & 0xFFFFu;
    let face = (q.coords.z >> 16u) & 7u;

    var corners = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(1u, 1u),
        vec2<u32>(0u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u),
    );
    let raw_c = corners[vertex_index % 6u];
    // Negative-axis faces (`face & 1 == 0`) swap (u, v) so all six cube faces wind CCW outward.
    let flip = ((face & 1u) == 0u) && ((inst_mesh_flags & FLAG_TEST_UNFLIPPED) == 0u);
    let c = select(raw_c, vec2<u32>(raw_c.y, raw_c.x), flip);

    let axis = face / 2u;
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = select(u0, u1, c.x == 1u);
    cell[(axis + 2u) % 3u] = select(v0, v1, c.y == 1u);

    let local_p = mesh.origin_pitch.xyz + vec3<f32>(cell) * mesh.origin_pitch.w;
    let world_rel = inst_pos + rotate_quat(inst_rot, local_p);
    let world_n = rotate_quat(inst_rot, axis_normal(face));

    var col = q.colour;
    if (inst_mesh_flags & FLAG_SELECTED) != 0u {
        let sel_dark = vec4<f32>(0.10224173, 0.45641103, 1.0, 1.0);
        let sel_paper = vec4<f32>(0.43415365, 0.06847817, 0.02518686, 1.0);
        col = select(sel_dark, sel_paper, (inst_mesh_flags & FLAG_PAPER) != 0u);
    }

    var out: RigOut;
    out.clip = g.view_proj * vec4<f32>(world_rel, 1.0);
    out.normal = world_n;
    out.colour = col;
    out.offset = world_rel;
    return out;
}

@fragment
fn fs_rig(in: RigOut) -> @location(0) vec4<f32> {
    if g.eye_lit.w < 0.5 {
        return in.colour;
    }
    // Same directional key + camera fill + ambient lighting as `shaders.wgsl::fs_mesh`.
    let n = normalize(in.normal);
    let key = max(dot(n, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0);
    let fill = max(dot(n, normalize(g.eye_lit.xyz - in.offset)), 0.0);
    let light = 0.32 + 0.58 * key + 0.22 * fill;
    return vec4<f32>(in.colour.rgb * light, in.colour.a);
}
