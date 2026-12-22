// Cavendish S6 / TASK-S6-32: single-draw unified instanced drawing of per-bone greedy-meshed
// voxel grids stored in the rig quad arena, with full beauty lighting parity (baked 4-corner
// voxel AO, LightVolume 3-lobe emissive irradiance, SunShadow, CloudsShadow, AerialPerspective,
// and Khronos PBR Neutral tone mapping). Every vertex position is relative to the view's target,
// in metres (`REBUILD §3.4`), with camera subtraction performed in `f64` on the CPU.
//
// Concatenated by `rig::render_source()` with `tone.wgsl`, `light_fetch.wgsl`, `aerial.wgsl`,
// `sun_shadow.wgsl`, and `clouds_shadow.wgsl`.

struct RigQuad {
    // Packed bone-local lattice coordinates:
    //   x: plane | (u0 << 16)
    //   y: u1 | (v0 << 16)
    //   z: v1 | (face << 16)
    //   w: bits 0..7 = visual-sway sidecar byte (`sway_kind | (weight_q << 3)`),
    //      bits 8..15 = 4-corner voxel AO byte (`ao_00 | (ao_10 << 2) | (ao_01 << 4) | (ao_11 << 6)`).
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

struct RigInstance {
    // Bone origin relative to the camera's target (`world_bone_origin - camera.origin`, metres).
    pos: vec3<f32>,
    // Low 16 bits = `mesh_id`; bits 16..28 = quantised height above root; bits 29..31 = flags.
    mesh_and_flags: u32,
    // World orientation quaternion `[x, y, z, w]`.
    rot: vec4<f32>,
};

struct RigWind {
    view_proj: mat4x4<f32>,
    // Camera position relative to the target (xyz); w: 1 when surfaces are lit.
    eye_lit: vec4<f32>,
    wind0: vec4<f32>,
    wind1: vec4<f32>,
    wind2: vec4<f32>,
    rule0: vec4<f32>,
    rule1: vec4<f32>,
    daylight: array<vec4<f32>, 6>,
    forward_ortho: vec4<f32>,
    origin_mod: vec4<f32>,
    // [ao_strength, emitter_light (0 | 1), pre_exposure, 0.0]
    look: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> rig_quads: array<RigQuad>;
@group(0) @binding(1) var<storage, read> rig_meshes: array<RigMesh>;
@group(0) @binding(2) var<uniform> rig_wind: RigWind;
@group(0) @binding(3) var<storage, read> rig_instances: array<RigInstance>;
@group(0) @binding(4) var<storage, read> rig_quad_refs: array<vec2<u32>>;

const FLAG_SELECTED: u32 = 0x80000000u;
const FLAG_PAPER: u32 = 0x40000000u;
const FLAG_TEST_UNFLIPPED: u32 = 0x20000000u;
const ROOT_H_MASK: u32 = 0x1FFF0000u;
const ROOT_H_SHIFT: u32 = 16u;
const ROOT_H_MAX_M: f32 = 128.0;
const MESH_ID_MASK: u32 = 0x0000FFFFu;

struct RigOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) offset: vec3<f32>,
    @location(3) @interpolate(perspective, centroid) vertex_tint: vec3<f32>,
    @location(4) @interpolate(perspective, centroid) ao: f32,
    @location(5) rest_pos: vec3<f32>,
    @location(6) @interpolate(flat) cell_m: f32,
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

fn rig_ao_flips(byte: u32) -> bool {
    let o = vec4<u32>(byte & 3u, (byte >> 2u) & 3u, (byte >> 4u) & 3u, (byte >> 6u) & 3u);
    return (o.x + o.w) < (o.y + o.z);
}

fn rig_ao_corner(byte: u32, c: vec2<u32>) -> f32 {
    return f32((byte >> (2u * (c.x + 2u * c.y))) & 3u);
}

// PCG output step matching `voxel_colour.wgsl::vc_pcg`.
fn rig_vc_pcg(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rig_vc_lattice_hash(c: vec3<u32>, seed: u32) -> f32 {
    let h = rig_vc_pcg(c.x ^ rig_vc_pcg(c.y ^ rig_vc_pcg(c.z ^ seed)));
    return f32(h >> 8u) / 16777216.0;
}

fn rig_vc_smooth_noise3(world_pos: vec3<f32>, cell_m: f32, period: u32, seed: u32) -> f32 {
    let q = world_pos / cell_m;
    let q_floor = floor(q);
    let f = clamp(q - q_floor, vec3<f32>(0.0), vec3<f32>(1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let p_i = i32(period);
    let m = vec3<i32>(q_floor) % vec3<i32>(p_i);
    let i0 = vec3<u32>(select(m, m + vec3<i32>(p_i), m < vec3<i32>(0)));
    let i1 = (i0 + vec3<u32>(1u)) % vec3<u32>(period);

    let c000 = rig_vc_lattice_hash(vec3<u32>(i0.x, i0.y, i0.z), seed);
    let c100 = rig_vc_lattice_hash(vec3<u32>(i1.x, i0.y, i0.z), seed);
    let c010 = rig_vc_lattice_hash(vec3<u32>(i0.x, i1.y, i0.z), seed);
    let c110 = rig_vc_lattice_hash(vec3<u32>(i1.x, i1.y, i0.z), seed);
    let c001 = rig_vc_lattice_hash(vec3<u32>(i0.x, i0.y, i1.z), seed);
    let c101 = rig_vc_lattice_hash(vec3<u32>(i1.x, i0.y, i1.z), seed);
    let c011 = rig_vc_lattice_hash(vec3<u32>(i0.x, i1.y, i1.z), seed);
    let c111 = rig_vc_lattice_hash(vec3<u32>(i1.x, i1.y, i1.z), seed);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

const RIG_VC_TAU_256: f32 = 0.024543693;

// Smooth Cube World-style per-vertex gradient matching `voxel_colour.wgsl::vc_gradient_tint` so
// articulated trees (`BodySpec::tree`) blend seamlessly with `Layer::Forest` and terrain, plus
// continuous canopy-depth / height shading (sunlit warm-green crown fading smoothly to deeper
// cool emerald/forest green on the undersides and lower interior).
fn rig_vc_gradient_tint(world_pos: vec3<f32>, normal_z: f32, crown_xi: f32, is_foliage: bool) -> vec3<f32> {
    let p_xy = world_pos.xy - 256.0 * floor(world_pos.xy / 256.0);
    let n_macro_a = rig_vc_smooth_noise3(world_pos, 32.0, 8u, 0x6B8B4567u) * 2.0 - 1.0;
    let n_macro_b = rig_vc_smooth_noise3(world_pos, 64.0, 4u, 0x327B23C6u) * 2.0 - 1.0;
    let wave_a = sin((p_xy.x * 7.0 + p_xy.y * 5.0) * RIG_VC_TAU_256 + world_pos.z * 0.14 + 1.5 * n_macro_a);
    let wave_b = cos((-p_xy.x * 4.0 + p_xy.y * 7.0) * RIG_VC_TAU_256 + world_pos.z * 0.10 + 1.3 * n_macro_b);
    let warm_sweep = clamp(0.68 * wave_a + 0.50 * n_macro_a, -1.0, 1.0);
    let cool_emerald = clamp(0.62 * wave_b + 0.45 * n_macro_b, -1.0, 1.0);
    let elev = world_pos.z / (16.0 + abs(world_pos.z));
    let top_sun = max(normal_z, 0.0);
    let under_cool = max(-normal_z, 0.0);

    var tint = vec3<f32>(1.0)
        + warm_sweep * vec3<f32>(0.115, 0.075, -0.095)
        + cool_emerald * vec3<f32>(-0.055, 0.055, 0.045)
        + n_macro_a * vec3<f32>(0.015, 0.018, 0.010)
        + elev * vec3<f32>(0.075, 0.040, -0.035)
        + top_sun * vec3<f32>(0.055, 0.045, -0.025)
        + under_cool * vec3<f32>(-0.065, -0.025, 0.045)
        + crown_xi * vec3<f32>(0.085, 0.105, -0.030);
    if is_foliage {
        let sun_depth = clamp(crown_xi * 0.72 + (normal_z * 0.5 + 0.5) * 0.28, 0.0, 1.0);
        let canopy_ramp = mix(
            vec3<f32>(0.84, 0.93, 0.98),
            vec3<f32>(1.10, 1.12, 0.92),
            smoothstep(0.05, 0.95, sun_depth),
        );
        tint = tint * canopy_ramp;
    }
    return clamp(tint, vec3<f32>(0.76), vec3<f32>(1.24));
}

// Visual-only modal bend + 1 px faded leaf flutter (`TASK-S6-34`). Zero when disabled or rigid.
fn rig_sway_displace(pos_rel: vec3<f32>, sway_byte: u32, eye: vec3<f32>, root_z_rel: f32) -> vec3<f32> {
    let sb = sway_byte & 255u;
    if (rig_wind.wind0.x < 0.5) || (sb == 0u) {
        return vec3<f32>(0.0);
    }
    let mode = sb & 7u;
    let weight = f32((sb >> 3u) & 15u) / 15.0;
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
    let default_h = max(rig_wind.wind2.z, 1.0);
    let along = dot(p_w.xy, d_hat);
    let u_norm = clamp(speed / 12.0, 0.0, 2.0);
    let dist_m = length(pos_rel - eye);

    let h_scale = max(select(default_h, r0.w, r0.w > 0.0), 1.0);
    let xi = clamp((pos_rel.z - root_z_rel) / h_scale, 0.0, 1.0);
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
fn vs_rig(@builtin(vertex_index) vertex_index: u32) -> RigOut {
    let q_ref = rig_quad_refs[vertex_index / 6u];
    let q = rig_quads[q_ref.x];
    let inst = rig_instances[q_ref.y];
    let mesh_id = inst.mesh_and_flags & MESH_ID_MASK;
    let mesh = rig_meshes[mesh_id];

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
    let ao_on = (rig_wind.look.x > 0.0)
        && (rig_wind.eye_lit.w >= 0.5)
        && ((inst.mesh_and_flags & FLAG_SELECTED) == 0u);
    let ao_bits = (q.coords.w >> 8u) & 255u;
    if ao_on && rig_ao_flips(ao_bits) {
        corners = array<vec2<u32>, 6>(
            vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
            vec2<u32>(1u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u),
        );
    }
    let raw_c = corners[vertex_index % 6u];
    // Negative-axis faces (`face & 1 == 0`) swap (u, v) so all six cube faces wind CCW outward.
    let flip = ((face & 1u) == 0u) && ((inst.mesh_and_flags & FLAG_TEST_UNFLIPPED) == 0u);
    let c = select(raw_c, vec2<u32>(raw_c.y, raw_c.x), flip);

    let axis = face / 2u;
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = select(u0, u1, c.x == 1u);
    cell[(axis + 2u) % 3u] = select(v0, v1, c.y == 1u);

    let local_p = mesh.origin_pitch.xyz + vec3<f32>(cell) * mesh.origin_pitch.w;
    let rest_rel = inst.pos + rotate_quat(inst.rot, local_p);
    let bone_h = f32((inst.mesh_and_flags & ROOT_H_MASK) >> ROOT_H_SHIFT) * (ROOT_H_MAX_M / 8191.0);
    let root_z_rel = inst.pos.z - bone_h;
    let world_rel = rest_rel + rig_sway_displace(rest_rel, q.coords.w, rig_wind.eye_lit.xyz, root_z_rel);
    let world_n = rotate_quat(inst.rot, axis_normal(face));

    var col = q.colour;
    if (inst.mesh_and_flags & FLAG_SELECTED) != 0u {
        let sel_dark = vec4<f32>(0.10224173, 0.45641103, 1.0, 1.0);
        let sel_paper = vec4<f32>(0.43415365, 0.06847817, 0.02518686, 1.0);
        col = select(sel_dark, sel_paper, (inst.mesh_and_flags & FLAG_PAPER) != 0u);
    }

    var vertex_tint = vec3<f32>(1.0);
    if (rig_wind.origin_mod.w >= 0.5)
        && (rig_wind.eye_lit.w >= 0.5)
        && ((inst.mesh_and_flags & FLAG_SELECTED) == 0u)
    {
        let world_pos = rest_rel + rig_wind.origin_mod.xyz;
        let is_foliage = (q.coords.w & 7u) == 1u;
        let crown_xi = select(0.0, clamp((rest_rel.z - root_z_rel) / 9.0, 0.0, 1.0), bone_h > 0.0);
        vertex_tint = rig_vc_gradient_tint(world_pos, world_n.z, crown_xi, is_foliage);
    }

    var out: RigOut;
    out.clip = rig_wind.view_proj * vec4<f32>(world_rel, 1.0);
    out.normal = world_n;
    out.colour = col;
    out.offset = world_rel;
    out.vertex_tint = vertex_tint;
    out.ao = select(0.0, rig_ao_corner(ao_bits, c), ao_on);
    out.rest_pos = rest_rel;
    out.cell_m = mesh.origin_pitch.w;
    return out;
}

fn rig_view_distance(pos: vec3<f32>) -> f32 {
    let to_eye = pos - rig_wind.eye_lit.xyz;
    let ortho = rig_wind.forward_ortho.w > 0.5;
    return max(select(length(to_eye), dot(to_eye, rig_wind.forward_ortho.xyz), ortho), 0.0);
}

fn rig_aerial_apply(colour: vec3<f32>, pos: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    if !aerial_is_on() {
        return colour;
    }
    let from_eye = pos - rig_wind.eye_lit.xyz;
    let ortho = rig_wind.forward_ortho.w > 0.5;
    let raw_dist = select(length(from_eye), dot(from_eye, rig_wind.forward_ortho.xyz), ortho);
    let distance = max(raw_dist, 0.0);
    var dir = rig_wind.forward_ortho.xyz;
    if !ortho && raw_dist > 1.0e-6 {
        dir = from_eye / raw_dist;
    }
    let dir_z = clamp(dir.z, -1.0, 1.0);
    var u = frag_xy.x * aerial.viewport.x;
    if aerial.extra.y >= 0.5 {
        u = 1.0 - u;
    }
    let v = frag_xy.y * aerial.viewport.y;
    let t_rgb = aerial_transmittance(dir_z, distance);
    let l_in = aerial_inscatter(u, v, distance);
    var out = colour * t_rgb + l_in;
    if height_fog_is_on() {
        let z0 = select(aerial.height_fog1.x, aerial.height_fog1.x + (from_eye.z - distance * dir_z), ortho);
        out = aerial_apply_height_fog(out, dir, z0, distance);
    }
    return out;
}

fn rig_daylight_finish_rgba(colour: vec3<f32>, pos: vec3<f32>) -> vec4<f32> {
    if rig_wind.daylight[0].z >= 0.5 {
        let capped = hdr_cap_rgb(max(colour, vec3<f32>(0.0)));
        if aerial_is_on() || rig_wind.daylight[0].y <= 0.0 {
            return vec4<f32>(capped, 0.0);
        }
        let fog = 1.0 - exp(-rig_wind.daylight[0].y * rig_view_distance(pos));
        return vec4<f32>(mix(neutral_tone(capped), rig_wind.daylight[5].xyz, fog), 1.0);
    }
    let toned = neutral_tone(colour);
    if aerial_is_on() {
        return vec4<f32>(toned, 1.0);
    }
    let fog = 1.0 - exp(-rig_wind.daylight[0].y * rig_view_distance(pos));
    return vec4<f32>(mix(toned, rig_wind.daylight[5].xyz, fog), 1.0);
}

// Outward normal-biased `LightVolume` 3-lobe fetch matching `world_render.wgsl::world_light_irradiance_3`.
fn rig_light_irradiance_3(
    raw_pos: vec3<f32>,
    normal: vec3<f32>,
    lobes: vec3<u32>,
    weights: vec3<f32>,
    cell_m: f32,
) -> vec3<f32> {
    let cell2 = light.frac[2].w;
    let lod_push = select(0.5 * cell_m, min(0.5 * cell_m, 0.5 * cell2), cell2 > 0.0);
    let pos = raw_pos + normal * lod_push;
    var edge_fade = 1.0;
    if cell2 > 0.0 {
        let p2 = pos + normal * (0.5 * cell2);
        let centre2 = light.lo[2].xyz + vec3<i32>(32);
        let rel2 = vec3<f32>(light.base[2].xyz - centre2) + light.frac[2].xyz + p2 / cell2;
        let q2 = max(abs(rel2.x), max(abs(rel2.y), abs(rel2.z)));
        let r2 = length(rel2);
        let box_fade = 1.0 - smoothstep(25.0, 30.0, q2);
        let rad_fade = 1.0 - smoothstep(28.0, 36.0, r2);
        edge_fade = box_fade * rad_fade;
    }
    if edge_fade <= 0.0 {
        return vec3<f32>(0.0);
    }
    return light_irradiance_3(pos, normal, lobes, weights) * edge_fade;
}

@fragment
fn fs_rig(in: RigOut) -> @location(0) vec4<f32> {
    if rig_wind.eye_lit.w < 0.5 {
        return in.colour;
    }
    let n = normalize(in.normal);
    let base_rgb = in.colour.rgb * in.vertex_tint;
    var sun_vis = 1.0;
    if sun_shadow_is_on() {
        sun_vis = sun_shadow_visibility_from_eye(in.rest_pos, n, in.cell_m, rig_wind.eye_lit.xyz);
    }
    if piece_shadow_is_on() {
        sun_vis = min(sun_vis, piece_shadow_visibility(in.rest_pos, n));
    }
    var cloud_vis = 1.0;
    if cloud_shadow_is_on() {
        cloud_vis = cloud_shadow_visibility(in.rest_pos);
        sun_vis = sun_vis * cloud_vis;
    }
    let ao_f = 1.0 - rig_wind.look.x * clamp(in.ao, 0.0, 3.0) / 3.0;
    var lit_rgb = vec3<f32>(0.0);
    if rig_wind.daylight[0].x >= 0.5 {
        let cos_sun = max(dot(n, rig_wind.daylight[1].xyz), 0.0) * sun_vis;
        let ambient = mix(rig_wind.daylight[4].xyz, rig_wind.daylight[3].xyz, 0.5 + 0.5 * n.z);
        lit_rgb = base_rgb * (rig_wind.daylight[2].xyz * cos_sun + ambient * ao_f);
    } else {
        // Same directional key + camera fill + ambient lighting as `shaders.wgsl::fs_mesh`.
        let key = max(dot(n, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0) * sun_vis;
        let to_eye = rig_wind.eye_lit.xyz - in.offset;
        let eye_len2 = dot(to_eye, to_eye);
        let fill = select(0.0, max(dot(n, to_eye * inverseSqrt(eye_len2)), 0.0), eye_len2 > 1.0e-12);
        lit_rgb = base_rgb * (0.32 * ao_f + 0.58 * key + 0.22 * fill * ao_f);
    }
    if (rig_wind.look.y >= 0.5) && (light.on.x >= 1u) {
        let lobes = vec3<u32>(
            select(1u, 0u, n.x >= 0.0),
            select(3u, 2u, n.y >= 0.0),
            select(5u, 4u, n.z >= 0.0),
        );
        let weights = n * n;
        let irr = rig_light_irradiance_3(in.rest_pos, n, lobes, weights, in.cell_m);
        let lamp_scale = select(1.0, cloud_vis, cloud_shadow_on_lamps());
        let pre_scale = select(1.0, rig_wind.look.z, rig_wind.look.z > 0.0);
        lit_rgb = lit_rgb + base_rgb * irr * (0.3183099 * lamp_scale * pre_scale);
    }
    if rig_wind.daylight[0].x >= 0.5 {
        let aerial_rgb = rig_aerial_apply(lit_rgb, in.offset, in.clip.xy);
        return rig_daylight_finish_rgba(aerial_rgb, in.offset);
    }
    return vec4<f32>(lit_rgb, in.colour.a);
}
