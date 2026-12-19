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
    daylight: array<vec4<f32>, 6>,
    forward_ortho: vec4<f32>,
    origin_mod: vec4<f32>,
};

struct AerialUniform {
    viewport: vec4<f32>,
    depth: vec4<f32>,
    rayleigh: vec4<f32>,
    mie_ext: vec4<f32>,
    ozone: vec4<f32>,
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> rig_quads: array<RigQuad>;
@group(1) @binding(1) var<storage, read> rig_meshes: array<RigMesh>;
@group(1) @binding(2) var<uniform> rig_wind: RigWind;
@group(2) @binding(0) var<uniform> aerial: AerialUniform;
@group(2) @binding(1) var aerial_lut: texture_3d<f32>;

const FLAG_SELECTED: u32 = 0x80000000u;
const FLAG_PAPER: u32 = 0x40000000u;
const FLAG_TEST_UNFLIPPED: u32 = 0x20000000u;
const ROOT_H_MASK: u32 = 0x1FFF0000u;
const ROOT_H_SHIFT: u32 = 16u;
const ROOT_H_MAX_M: f32 = 128.0;
const MESH_ID_MASK: u32 = 0x0000FFFFu;

const RIG_TONE_KNEE: f32 = 0.76;
const RIG_TONE_OFFSET: f32 = 0.04;
const RIG_TONE_DARK: f32 = 0.08;
const RIG_TONE_DESATURATION: f32 = 0.15;
const RIG_TONE_HDR_CAP: f32 = 60000.0;
const RIG_AERIAL_LUT_SIDE: u32 = 32u;
const RIG_AERIAL_TRANS_STEPS: u32 = 4u;

struct RigOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) offset: vec3<f32>,
    @location(3) @interpolate(perspective, centroid) vertex_tint: vec3<f32>,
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
    let bone_h = f32((inst_mesh_flags & ROOT_H_MASK) >> ROOT_H_SHIFT) * (ROOT_H_MAX_M / 8191.0);
    let root_z_rel = inst_pos.z - bone_h;
    let world_rel = rest_rel + rig_sway_displace(rest_rel, q.coords.w, g.eye_lit.xyz, root_z_rel);
    let world_n = rotate_quat(inst_rot, axis_normal(face));

    var col = q.colour;
    if (inst_mesh_flags & FLAG_SELECTED) != 0u {
        let sel_dark = vec4<f32>(0.10224173, 0.45641103, 1.0, 1.0);
        let sel_paper = vec4<f32>(0.43415365, 0.06847817, 0.02518686, 1.0);
        col = select(sel_dark, sel_paper, (inst_mesh_flags & FLAG_PAPER) != 0u);
    }

    var vertex_tint = vec3<f32>(1.0);
    if (rig_wind.origin_mod.w >= 0.5) && (g.eye_lit.w >= 0.5) && ((inst_mesh_flags & FLAG_SELECTED) == 0u) {
        let world_pos = rest_rel + rig_wind.origin_mod.xyz;
        let is_foliage = (q.coords.w & 7u) == 1u;
        let crown_xi = select(0.0, clamp((rest_rel.z - root_z_rel) / 9.0, 0.0, 1.0), bone_h > 0.0);
        vertex_tint = rig_vc_gradient_tint(world_pos, world_n.z, crown_xi, is_foliage);
    }

    var out: RigOut;
    out.clip = g.view_proj * vec4<f32>(world_rel, 1.0);
    out.normal = world_n;
    out.colour = col;
    out.offset = world_rel;
    out.vertex_tint = vertex_tint;
    return out;
}

fn rig_neutral_tone(colour: vec3<f32>) -> vec3<f32> {
    let darkest = min(colour.r, min(colour.g, colour.b));
    var offset = RIG_TONE_OFFSET;
    if darkest < RIG_TONE_DARK {
        offset = darkest - 6.25 * darkest * darkest;
    }
    let c = colour - vec3<f32>(offset);
    let peak = max(c.r, max(c.g, c.b));
    if peak < RIG_TONE_KNEE {
        return c;
    }
    let d = 1.0 - RIG_TONE_KNEE;
    let new_peak = 1.0 - d * d / (peak + d - RIG_TONE_KNEE);
    let scaled = c * (new_peak / peak);
    let s = 1.0 - 1.0 / (RIG_TONE_DESATURATION * (peak - new_peak) + 1.0);
    return mix(scaled, vec3<f32>(new_peak), s);
}

fn rig_hdr_cap_rgb(colour: vec3<f32>) -> vec3<f32> {
    let m = max(colour.r, max(colour.g, colour.b));
    if m > RIG_TONE_HDR_CAP {
        return colour / m * RIG_TONE_HDR_CAP;
    }
    return colour;
}

fn rig_aerial_is_on() -> bool {
    return aerial.viewport.z >= 0.5;
}

fn rig_aerial_transmittance(dir_z: f32, distance_m: f32) -> vec3<f32> {
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(1.0);
    }
    let dt = d / f32(RIG_AERIAL_TRANS_STEPS);
    let ground_r = aerial.depth.w;
    let h0 = max(aerial.depth.z, 0.0);
    let r = ground_r + h0;
    let dg0 = h0 * (2.0 * ground_r + h0);
    var tau = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < RIG_AERIAL_TRANS_STEPS; s = s + 1u) {
        let t = (f32(s) + 0.5) * dt;
        let dg = max(0.0, dg0 + t * (2.0 * r * dir_z + t));
        let h = dg / (sqrt(ground_r * ground_r + dg) + ground_r);
        let dr = exp(-h * aerial.rayleigh.w);
        let dm = exp(-h * aerial.mie_ext.w);
        let doz = max(0.0, 1.0 - abs(h - aerial.ozone.w) * aerial.extra.x);
        let ext = aerial.rayleigh.xyz * dr + aerial.mie_ext.xyz * dm + aerial.ozone.xyz * doz;
        tau = tau + ext * dt;
    }
    return exp(-tau);
}

fn rig_aerial_bilerp_slice(i0: u32, j0: u32, fx: f32, fy: f32, iz: u32) -> vec3<f32> {
    let z = i32(iz);
    let c00 = textureLoad(aerial_lut, vec3<i32>(i32(i0), i32(j0), z), 0).xyz;
    let c10 = textureLoad(aerial_lut, vec3<i32>(i32(i0 + 1u), i32(j0), z), 0).xyz;
    let c01 = textureLoad(aerial_lut, vec3<i32>(i32(i0), i32(j0 + 1u), z), 0).xyz;
    let c11 = textureLoad(aerial_lut, vec3<i32>(i32(i0 + 1u), i32(j0 + 1u), z), 0).xyz;
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bot = c01 * (1.0 - fx) + c11 * fx;
    return top * (1.0 - fy) + bot * fy;
}

fn rig_aerial_inscatter(u: f32, v: f32, distance_m: f32) -> vec3<f32> {
    let d = max(distance_m, 0.0);
    if d <= 0.0 {
        return vec3<f32>(0.0);
    }
    let side_f = f32(RIG_AERIAL_LUT_SIDE);
    let max_idx = f32(RIG_AERIAL_LUT_SIDE - 1u);
    let px = clamp(clamp(u, 0.0, 1.0) * side_f - 0.5, 0.0, max_idx);
    let py = clamp(clamp(v, 0.0, 1.0) * side_f - 0.5, 0.0, max_idx);
    let i0 = min(u32(floor(px)), RIG_AERIAL_LUT_SIDE - 2u);
    let j0 = min(u32(floor(py)), RIG_AERIAL_LUT_SIDE - 2u);
    let fx = clamp(px - f32(i0), 0.0, 1.0);
    let fy = clamp(py - f32(j0), 0.0, 1.0);

    let min_d = max(aerial.depth.x, 1.0e-6);
    var raw = vec3<f32>(0.0);
    if d <= min_d {
        let fz = clamp(d / min_d, 0.0, 1.0);
        raw = rig_aerial_bilerp_slice(i0, j0, fx, fy, 0u) * fz;
    } else {
        let pz = clamp(log(d / min_d) * aerial.depth.y * max_idx, 0.0, max_idx);
        let k0 = min(u32(floor(pz)), RIG_AERIAL_LUT_SIDE - 2u);
        let fz = clamp(pz - f32(k0), 0.0, 1.0);
        let a = rig_aerial_bilerp_slice(i0, j0, fx, fy, k0);
        let b = rig_aerial_bilerp_slice(i0, j0, fx, fy, k0 + 1u);
        raw = a * (1.0 - fz) + b * fz;
    }
    return max(raw, vec3<f32>(0.0)) * aerial.viewport.w;
}

fn rig_view_distance(pos: vec3<f32>) -> f32 {
    let to_eye = pos - g.eye_lit.xyz;
    let ortho = rig_wind.forward_ortho.w > 0.5;
    return max(select(length(to_eye), dot(to_eye, rig_wind.forward_ortho.xyz), ortho), 0.0);
}

fn rig_aerial_apply(colour: vec3<f32>, pos: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    if !rig_aerial_is_on() {
        return colour;
    }
    let from_eye = pos - g.eye_lit.xyz;
    let ortho = rig_wind.forward_ortho.w > 0.5;
    let raw_dist = select(length(from_eye), dot(from_eye, rig_wind.forward_ortho.xyz), ortho);
    let distance = max(raw_dist, 0.0);
    var dir_z = clamp(rig_wind.forward_ortho.z, -1.0, 1.0);
    if !ortho && raw_dist > 1.0e-6 {
        dir_z = clamp(from_eye.z / raw_dist, -1.0, 1.0);
    }
    var u = frag_xy.x * aerial.viewport.x;
    if aerial.extra.y >= 0.5 {
        u = 1.0 - u;
    }
    let v = frag_xy.y * aerial.viewport.y;
    let t_rgb = rig_aerial_transmittance(dir_z, distance);
    let l_in = rig_aerial_inscatter(u, v, distance);
    return colour * t_rgb + l_in;
}

fn rig_daylight_finish_rgba(colour: vec3<f32>, pos: vec3<f32>) -> vec4<f32> {
    if rig_wind.daylight[0].z >= 0.5 {
        let capped = rig_hdr_cap_rgb(max(colour, vec3<f32>(0.0)));
        if rig_aerial_is_on() || rig_wind.daylight[0].y <= 0.0 {
            return vec4<f32>(capped, 0.0);
        }
        let fog = 1.0 - exp(-rig_wind.daylight[0].y * rig_view_distance(pos));
        return vec4<f32>(mix(rig_neutral_tone(capped), rig_wind.daylight[5].xyz, fog), 1.0);
    }
    let toned = rig_neutral_tone(colour);
    if rig_aerial_is_on() {
        return vec4<f32>(toned, 1.0);
    }
    let fog = 1.0 - exp(-rig_wind.daylight[0].y * rig_view_distance(pos));
    return vec4<f32>(mix(toned, rig_wind.daylight[5].xyz, fog), 1.0);
}

@fragment
fn fs_rig(in: RigOut) -> @location(0) vec4<f32> {
    if g.eye_lit.w < 0.5 {
        return in.colour;
    }
    let n = normalize(in.normal);
    let base_rgb = in.colour.rgb * in.vertex_tint;
    if rig_wind.daylight[0].x >= 0.5 {
        let cos_sun = max(dot(n, rig_wind.daylight[1].xyz), 0.0);
        let ambient = mix(rig_wind.daylight[4].xyz, rig_wind.daylight[3].xyz, 0.5 + 0.5 * n.z);
        let direct = base_rgb * (rig_wind.daylight[2].xyz * cos_sun + ambient);
        let lit = rig_aerial_apply(direct, in.offset, in.clip.xy);
        return rig_daylight_finish_rgba(lit, in.offset);
    }
    // Same directional key + camera fill + ambient lighting as `shaders.wgsl::fs_mesh` (data look / unlit fallback).
    let key = max(dot(n, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0);
    let fill = max(dot(n, normalize(g.eye_lit.xyz - in.offset)), 0.0);
    let light = 0.32 + 0.58 * key + 0.22 * fill;
    return vec4<f32>(base_rgb * light, in.colour.a);
}
