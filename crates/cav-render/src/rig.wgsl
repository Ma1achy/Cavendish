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
    //   w: low 8 bits = packed visual-sway sidecar byte (`sway_kind | (weight_q << 3)`)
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

struct RigWind {
    wind0: vec4<f32>,
    wind1: vec4<f32>,
    wind2: vec4<f32>,
    rule0: vec4<f32>,
    rule1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> rig_quads: array<RigQuad>;
@group(1) @binding(1) var<storage, read> rig_meshes: array<RigMesh>;
@group(1) @binding(2) var<uniform> rig_wind: RigWind;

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

fn rig_smooth_wave(turns: f32) -> f32 {
    let tri = abs(fract(turns + 0.5) * 2.0 - 1.0);
    return (tri * tri * (3.0 - 2.0 * tri)) * 2.0 - 1.0;
}

// Visual-only modal bend + 1 px faded leaf flutter (`TASK-S6-34`). Zero when disabled or rigid.
fn rig_sway_displace(pos_rel: vec3<f32>, sway_byte: u32, eye: vec3<f32>) -> vec3<f32> {
    let sb = sway_byte & 255u;
    if (rig_wind.wind0.x < 0.5) || (sb == 0u) {
        return vec3<f32>(0.0);
    }
    let mode = sb & 7u;
    let weight = f32((sb >> 3u) & 31u) / 31.0;
    if (mode == 0u) || (weight <= 0.0) {
        return vec3<f32>(0.0);
    }
    let r0 = rig_wind.rule0;
    let r1 = rig_wind.rule1;
    let t = rig_wind.wind0.y;
    let speed = rig_wind.wind0.z;
    let gust = rig_wind.wind0.w;
    let d_hat = rig_wind.wind1.xy;
    let p_w = pos_rel + vec3<f32>(rig_wind.wind1.z, rig_wind.wind1.w, rig_wind.wind2.x);
    let pivot_z_rel = rig_wind.wind2.y;
    let default_h = max(rig_wind.wind2.z, 1.0);
    let along = dot(p_w.xy, d_hat);
    let u_norm = clamp(speed / 12.0, 0.0, 2.0);
    let dist_m = length(pos_rel - eye);

    let h_scale = max(select(default_h, r0.w, r0.w > 0.0), 1.0);
    let xi = clamp((pos_rel.z - pivot_z_rel) / h_scale, 0.0, 1.0);
    let modal_shape = 1.5 * xi * xi - 0.5 * xi * xi * xi;
    let gust_env = 0.65 + 0.35 * sin(along * r1.x - t * r0.z * 6.28318530);
    let bend_xy = d_hat * (r0.y * modal_shape * weight * gust_env * (0.25 + 0.75 * u_norm) * gust);

    var flutter = vec3<f32>(0.0);
    let fade_dist = r1.w;
    if (fade_dist > 0.0) && (dist_m < fade_dist) && (r1.y > 0.0) {
        let fade = 1.0 - smoothstep(fade_dist * 0.65, fade_dist, dist_m);
        let px = dot(p_w, vec3<f32>(1.73, 0.91, 1.37));
        let py = dot(p_w, vec3<f32>(0.83, 1.97, 1.13));
        let pz = dot(p_w, vec3<f32>(1.41, 1.29, 2.11));
        let f_scale = r1.y * weight * fade * (0.25 + 0.75 * u_norm) * gust;
        flutter = vec3<f32>(
            rig_smooth_wave(t * r1.z + px * 0.25),
            rig_smooth_wave(t * (r1.z * 1.13) + py * 0.25),
            rig_smooth_wave(t * (r1.z * 0.89) + pz * 0.31),
        ) * f_scale;
    }
    return vec3<f32>(bend_xy.x, bend_xy.y, 0.0) + flutter;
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
    let rest_rel = inst_pos + rotate_quat(inst_rot, local_p);
    let world_rel = rest_rel + rig_sway_displace(rest_rel, q.coords.w, g.eye_lit.xyz);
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
    out.offset = rest_rel;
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
