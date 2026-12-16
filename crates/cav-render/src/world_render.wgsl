// Cavendish S4 / S25 (`TASK-S25-48`, `TASK-S25-59`): level-0 greedy-meshed 8-byte quads
// (`QuadArena`, `vs_quad`) and `level >= 1` smooth dual-contouring coarse surfaces
// (`SurfaceArena`, `vs_surface`) with CDLOD per-vertex geomorph, hardware backface culling
// (`Face::Back`, CCW outward winding), and Reversed-Z hardware Early-Z rasterisation.
// Every position is an offset from the view's target, metres (REBUILD §3.4): slot corners are
// formed in f64 on the CPU and rounded here.

struct World {
    view_proj: mat4x4<f32>,
    // The camera's eye relative to the target (xyz); w: 1 for an orthographic view.
    eye: vec4<f32>,
    // The direction the camera looks (xyz).
    forward: vec4<f32>,
    // x: the finest cell, metres; y: 1 to colour by level (the LOD bands); z: 1 when lit; w: a
    // chunk's side, metres.
    params: vec4<f32>,
    // xyz: camera LOD centre relative to the target (metres); w: CDLOD morph view scale
    // `kappa * focal_px / tau_eff_px` (0 in orthographic views or when morph is disabled).
    seams: vec4<f32>,
    // x: fixed morph factor override when `y > 0.5` (for deterministic fixed-`m` tests); y: 1 when
    // fixed morph override is active, else 0; z, w: unused (0).
    band: vec4<f32>,
    // x: quad draw end (`0..x` are quad draws); y: total draw count (`x..y` are surface draws);
    // z: 1 to expose buried brick boundary faces (`gpu_no_lines_at_the_bricks_edges` control);
    // w: first surface draw index (`== x`).
    draws: vec4<u32>,
    // x: 1 to force `m = 0` on 2:1 boundary faces (`LT-6` seam-crack control);
    // y: 1 to leave negative-axis quad faces CW (`WL-M2` control);
    // z, w: viewport width and height in pixels (`thin_face_offset`).
    tests: vec4<u32>,
    // x: the ambient-occlusion strength of the pane's look (TASK-S21-01, `ao.wgsl`), 0 for none;
    // y: 1 for the test control that never flips an AO quad's cut.
    look: vec4<f32>,
    // The beauty look's daylight layer (`daylight.wgsl`), all zero in the data look: [0] x: 1 when
    // on, y: the fog's density per metre, z: 1 in the HDR route (`hdr.wgsl` runs `neutral_tone`
    // per sample); [1] the sun's direction; [2] its colour; [3] the sky's ambient; [4] the
    // ground's; [5] the horizon's colour (xyz each, linear).
    daylight: array<vec4<f32>, 6>,
    // x: 1 to vary each cell's colour by its material's rule (the beauty look's `voxel_colour`
    // layer, `voxel_colour.wgsl`); y: the target's height above the world's origin plane, metres.
    colour: vec4<f32>,
};

struct Slot {
    // Camera-relative lower corner `lo` (xyz, metres) and cell pitch `pitch * 2^level` (w, metres).
    lo_cell: vec4<f32>,
    // Camera-relative upper corner `hi` (xyz, metres, exact corner of `key + 1`);
    // w: `bitcast<f32>(vert_base)` for `SurfaceArena` draws (0 for `QuadArena` draws).
    hi_pad: vec4<f32>,
    // x: level (0..11); y: `coarser_27_mask` (26-neighbour bitmask of coarser drawn neighbours);
    // z: stable brick key hash; w: `finer_27_mask` (26-neighbour bitmask of finer smooth neighbours).
    info: vec4<u32>,
};

struct Draw {
    slot: u32,
    count: u32,
    offset: u32,
    start: u32,
};

@group(0) @binding(0) var<uniform> w: World;
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 256>;
@group(0) @binding(2) var<storage, read> slots: array<Slot>;
@group(0) @binding(3) var<storage, read> quads: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> draws: array<Draw>;
@group(0) @binding(5) var<storage, read> culled: array<u32>;
@group(0) @binding(7) var<storage, read> surface_verts: array<u32>;
@group(0) @binding(8) var<storage, read> surface_indices: array<u32>;

// The world's face normal: 0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z.
fn axis_normal(face: u32) -> vec3<f32> {
    let axis = face / 2u;
    let sign = select(-1.0, 1.0, (face % 2u) == 1u);
    var n = vec3<f32>(0.0);
    n[axis] = sign;
    return n;
}

// A colour for level k of the world (the LOD bands): a categorical set, so that neighbouring
// levels differ in hue (Okabe and Ito's, in linear light, repeating after eight).
fn band(level: u32) -> vec3<f32> {
    var colours = array<vec3<f32>, 8>(
        vec3<f32>(0.91, 0.62, 0.0),
        vec3<f32>(0.0, 0.29, 0.69),
        vec3<f32>(0.0, 0.42, 0.25),
        vec3<f32>(0.79, 0.15, 0.0),
        vec3<f32>(0.47, 0.13, 0.36),
        vec3<f32>(0.08, 0.53, 0.84),
        vec3<f32>(0.83, 0.79, 0.04),
        vec3<f32>(0.62, 0.25, 0.09));
    return colours[level % 8u];
}

// The key light's term on a face with this normal, 0 to 1.
fn key_light(normal: vec3<f32>) -> f32 {
    return max(dot(normal, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0);
}

fn shade(base: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if w.params.z < 0.5 {
        return base;
    }
    if w.daylight[0].x > 0.5 {
        return base * daylight_light(normal, 1.0);
    }
    let key = key_light(normal);
    return base * (0.38 + 0.62 * key);
}

// `shade` and, where the light volume is on (bind group 1, `light_fetch.wgsl`) and the draw is lit,
// the light of the world's emitters on the face: the albedo times the face's irradiance over pi,
// added (TASK-S21-10). `face` is the world's (0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z), `pos` the point
// in metres from the target. With the volume off the result is `shade`'s, bit for bit.
fn shade_lit(base: vec3<f32>, face: u32, pos: vec3<f32>, occlusion: f32) -> vec3<f32> {
    let normal = axis_normal(face);
    var colour = shade_ao(base, normal, occlusion);
    if (w.params.z > 0.5) && (light.on.x == 1u) {
        // The lobe order of the volume: +x, −x, +y, −y, +z, −z.
        let lobe = (face / 2u) * 2u + 1u - (face % 2u);
        colour = colour + base * light_irradiance(pos, normal, lobe) * 0.3183099;
    }
    return colour;
}

// Smooth normal variant of `shade_lit` for dual-contouring coarse surfaces (`SurfaceArena`):
// applies morphed dual-cell ambient occlusion (`I3`) and weights the 6 ambient-cube emitter lobes by `n_a^2`.
fn shade_surface_lit(base: vec3<f32>, normal: vec3<f32>, pos: vec3<f32>, occlusion: f32) -> vec3<f32> {
    var colour = shade_ao(base, normal, occlusion);
    if (w.params.z > 0.5) && (light.on.x == 1u) {
        var irr = vec3<f32>(0.0);
        let wx = normal.x * normal.x;
        let wy = normal.y * normal.y;
        let wz = normal.z * normal.z;
        if wx > 1.0e-4 {
            let lx = select(1u, 0u, normal.x >= 0.0);
            irr = irr + wx * light_irradiance(pos, normal, lx);
        }
        if wy > 1.0e-4 {
            let ly = select(3u, 2u, normal.y >= 0.0);
            irr = irr + wy * light_irradiance(pos, normal, ly);
        }
        if wz > 1.0e-4 {
            let lz = select(5u, 4u, normal.z >= 0.0);
            irr = irr + wz * light_irradiance(pos, normal, lz);
        }
        colour = colour + base * irr * 0.3183099;
    }
    return colour;
}

struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local: vec3<f32>,
    // x: face | (material << 8) | (level << 16); y: unused; z: slot; w: unused.
    @location(1) @interpolate(flat) info: vec4<u32>,
    @location(2) @interpolate(flat) brick: u32,
    // The baked ambient occlusion at this point of the quad, 0 open to 3 deepest, interpolated
    // over its two triangles (`ao.wgsl`, centroid-sampled under 4x MSAA so pixel centres outside a
    // covered edge never extrapolate negative occlusion); 0 where there is none.
    @location(3) @interpolate(perspective, centroid) ao: f32,
};

struct SurfaceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) colour: vec3<f32>,
    @location(3) @interpolate(flat) level_slot_mat_brick: vec4<u32>,
    @location(4) @interpolate(perspective, centroid) ao: f32,
};

fn slot_position(slot: Slot, cell: vec3<u32>) -> vec3<f32> {
    let raw = slot.lo_cell.xyz + vec3<f32>(cell) * slot.lo_cell.w;
    return select(raw, slot.hi_pad.xyz, cell >= vec3<u32>(32u));
}

// In-plane tangential micro-skirt (`8e-3 * cell`, keeping `pos[axis]` unchanged so triangle plane
// equations and Reversed-Z depths never tilt) closing `16.8` fixed-point T-junction cracks across
// greedy-merged quad edges and `L_fine | L_coarse` LOD steps when `Face::Back` culls interiors.
fn pad_quad_tangent(pos: vec3<f32>, slot: Slot, axis: u32, corner_uv: vec2<u32>) -> vec3<f32> {
    let pad = 8.0e-3 * slot.lo_cell.w;
    let du = select(-pad, pad, corner_uv.x != 0u);
    let dv = select(-pad, pad, corner_uv.y != 0u);
    var p = pos;
    p[(axis + 1u) % 3u] = p[(axis + 1u) % 3u] + du;
    p[(axis + 2u) % 3u] = p[(axis + 2u) % 3u] + dv;
    return p;
}

// A face seen nearly edge-on is thinner than a pixel on the screen and can lie between the pixel
// centres, leaving a hole along a silhouette or a level's interface (`world.rs::thin_face_offset`
// is the Rust twin, kept equal by a test that reads these three literals).
const THIN_TARGET: f32 = 1.05;
const THIN_LONG_MIN: f32 = 1.5;
const THIN_PUSH: f32 = 5.0e-5;

// The corner `c` of a quad in clip space, padded as `vs_quad` pads it.
fn quad_corner_clip(slot: Slot, axis: u32, plane: u32, a: u32, b: u32, width: u32, height: u32, c: vec2<u32>) -> vec4<f32> {
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = a + c.x * width;
    cell[(axis + 2u) % 3u] = b + c.y * height;
    let position = slot_position(slot, cell);
    return w.view_proj * vec4<f32>(pad_quad_tangent(position, slot, axis, c), 1.0);
}

// The screen offset, pixels, of corner `c` (`c.x + 2 c.y` in `px`) that widens a thin quad; zero
// for any other. `px`: the four corners in pixels.
fn thin_face_offset(px: array<vec2<f32>, 4>, c: vec2<u32>) -> vec2<f32> {
    let eu = px[1] - px[0];
    let ev = px[2] - px[0];
    var long_axis = eu;
    if dot(ev, ev) > dot(long_axis, long_axis) { long_axis = ev; }
    let long_length = length(long_axis);
    if long_length < THIN_LONG_MIN {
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
    if across >= THIN_TARGET {
        return vec2<f32>(0.0);
    }
    let u_long = dot(eu, eu) >= dot(ev, ev);
    let group_gap = select(
        0.5 * (px[1] + px[3]) - 0.5 * (px[0] + px[2]),
        0.5 * (px[2] + px[3]) - 0.5 * (px[0] + px[1]),
        u_long);
    var side = select(f32(c.x) * 2.0 - 1.0, f32(c.y) * 2.0 - 1.0, u_long);
    if dot(group_gap, perp) < 0.0 {
        side = -side;
    }
    return perp * side * 0.5 * (THIN_TARGET - across);
}

fn apply_buried_edge_fault(clip: vec4<f32>, face: u32, plane: u32) -> vec4<f32> {
    if (w.draws.z == 1u) && ((face / 2u) < 2u) && ((plane == 0u) || (plane == 32u)) {
        return vec4<f32>(clip.xy, min(clip.z + 2.0e-3 * clip.w, 0.9999 * clip.w), clip.w);
    }
    return clip;
}

@vertex
fn vs_chunk(@location(0) cell: vec4<u32>, @location(1) attributes: vec4<u32>) -> MeshOut {
    let slot_idx = cell.w;
    let slot = slots[slot_idx];
    let face = attributes.x;
    let axis = face / 2u;
    let plane = cell[axis];
    let position = slot_position(slot, cell.xyz);
    let corner_uv = vec2<u32>(attributes.z & 1u, (attributes.z >> 1u) & 1u);
    let clip_pos = pad_quad_tangent(position, slot, axis, corner_uv);
    var out: MeshOut;
    out.clip = apply_buried_edge_fault(w.view_proj * vec4<f32>(clip_pos, 1.0), face, plane);
    let f0 = face | (attributes.y << 8u);
    out.local = position;
    out.info = vec4<u32>(f0 | (slot.info.x << 16u), 0u, slot_idx, 0u);
    out.brick = slot.info.z;
    out.ao = 0.0;
    return out;
}

// Unified quad puller (`TASK-S25-11`, `TASK-S25-48`): negative-axis faces (`(face & 1u) == 0u`)
// swap `(u, v)` corners so all 6 faces wind counter-clockwise from outside (`FrontFace::Ccw`),
// unlocking `cull_mode: Some(Face::Back)`.
@vertex
fn vs_quad(@builtin(vertex_index) vertex: u32) -> MeshOut {
    let q = vertex / 6u;
    var lo = 0u;
    var hi = w.draws.x;
    while (hi - lo) > 1u {
        let mid = (lo + hi) / 2u;
        if draws[mid].start <= q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d = draws[lo];
    var out: MeshOut;
    out.local = vec3<f32>(0.0);
    out.info = vec4<u32>(0u);
    out.brick = 0u;
    out.ao = 0.0;
    if culled[lo * 5u + 1u] == 0u {
        out.clip = vec4<f32>(2.0, 2.0, 0.5, 1.0);
        return out;
    }
    let word = quads[d.offset + q - d.start];
    let plane = word.x & 63u;
    let a = (word.x >> 6u) & 31u;
    let b = (word.x >> 11u) & 31u;
    let width = ((word.x >> 16u) & 31u) + 1u;
    let height = ((word.x >> 21u) & 31u) + 1u;
    let face = (word.x >> 26u) & 7u;
    var corners = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(1u, 1u),
        vec2<u32>(0u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u));
    let ao_on = w.look.x > 0.0;
    let ao_bits = ao_byte(word.y);
    if ao_on && w.look.y < 0.5 && ao_flips(ao_bits) {
        corners = array<vec2<u32>, 6>(
            vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
            vec2<u32>(1u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u));
    }
    let raw_c = corners[vertex % 6u];
    let flip = ((face & 1u) == 0u) && (w.tests.y == 0u);
    let c = select(raw_c, vec2<u32>(raw_c.y, raw_c.x), flip);
    let axis = face / 2u;
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = a + c.x * width;
    cell[(axis + 2u) % 3u] = b + c.y * height;
    let slot = slots[d.slot];
    let position = slot_position(slot, cell);
    let clip_pos = pad_quad_tangent(position, slot, axis, c);
    let material = word.y & 255u;
    out.clip = apply_buried_edge_fault(w.view_proj * vec4<f32>(clip_pos, 1.0), face, plane);
    let viewport = vec2<f32>(f32(w.tests.z), f32(w.tests.w));
    if viewport.x > 0.0 {
        var clips = array<vec4<f32>, 4>(
            quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(0u, 0u)),
            quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(1u, 0u)),
            quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(0u, 1u)),
            quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(1u, 1u)));
        let ahead = (clips[0].w > 1.0e-6) && (clips[1].w > 1.0e-6) && (clips[2].w > 1.0e-6) && (clips[3].w > 1.0e-6);
        if ahead {
            var px: array<vec2<f32>, 4>;
            for (var k = 0u; k < 4u; k = k + 1u) {
                px[k] = clips[k].xy / clips[k].w * 0.5 * viewport;
            }
            let off = thin_face_offset(px, c);
            if (off.x != 0.0) || (off.y != 0.0) {
                out.clip = vec4<f32>(
                    out.clip.xy + off / (0.5 * viewport) * out.clip.w,
                    out.clip.z * (1.0 - THIN_PUSH),
                    out.clip.w);
            }
        }
    }
    if ao_on {
        out.ao = ao_corner(ao_bits, c);
    }
    let f0 = face | (material << 8u);
    out.local = position;
    out.info = vec4<u32>(f0 | (slot.info.x << 16u), 0u, d.slot, 0u);
    out.brick = slot.info.z;
    return out;
}

fn shade_quad(in: MeshOut) -> vec4<f32> {
    let face = in.info.x & 255u;
    let material = (in.info.x >> 8u) & 255u;
    let level = (in.info.x >> 16u) & 255u;
    var base = palette[material].rgb;
    if w.params.y > 0.5 {
        base = band(level);
    } else if w.colour.x > 0.5 {
        base = voxel_colour(base, material, face, level, in.info.z, in.brick, in.local);
    }
    let lit = aerial_apply(shade_lit(base, face, in.local, in.ao), in.local, in.clip.xy);
    return daylight_finish_rgba(lit, in.local);
}

// Primary Early-Z opaque fragment shader for all quads.
@fragment
fn fs_chunk(in: MeshOut) -> @location(0) vec4<f32> {
    return shade_quad(in);
}

// ---- Smooth coarse surfaces & CDLOD geomorph (`TASK-S25-57`, `TASK-S25-59`) ----

fn decode_oct_normal(packed: u32) -> vec3<f32> {
    let b0 = packed & 255u;
    let b1 = (packed >> 8u) & 255u;
    let u = (f32(b0) / 127.5) - 1.0;
    let v = (f32(b1) / 127.5) - 1.0;
    var n = vec3<f32>(u, v, (1.0 - abs(u)) - abs(v));
    if n.z < 0.0 {
        let su = select(1.0, -1.0, u < 0.0);
        let sv = select(1.0, -1.0, v < 0.0);
        n.x = (1.0 - abs(v)) * su;
        n.y = (1.0 - abs(u)) * sv;
    }
    let l = sqrt(dot(n, n));
    if l > 1.0e-6 {
        return n / l;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn srgb_byte_to_linear(b: u32) -> f32 {
    let v = f32(b) / 255.0;
    if v <= 0.04045 {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn srgb_packed_to_linear(word: u32) -> vec3<f32> {
    let r = word & 255u;
    let g = (word >> 8u) & 255u;
    let b = (word >> 16u) & 255u;
    return vec3<f32>(srgb_byte_to_linear(r), srgb_byte_to_linear(g), srgb_byte_to_linear(b));
}

// Exact 27-bit neighbour touch mask of a vertex from its 6-bit boundary face mask (`mesh.rs::touch_27_mask`).
fn surface_touch_27(face_mask: u32) -> u32 {
    let b0 = face_mask & 1u;
    let b1 = (face_mask & 2u) << 1u;
    let mx = (2u | b0) | b1;

    let fy0 = (face_mask >> 2u) & 1u;
    let fy1 = ((face_mask >> 3u) & 1u) << 2u;
    let my = (2u | fy0) | fy1;

    let fz0 = (face_mask >> 4u) & 1u;
    let fz1 = ((face_mask >> 5u) & 1u) << 2u;
    let mz = (2u | fz0) | fz1;

    let x_bits = mx;
    let y0 = my & 1u;
    let y1 = (my & 2u) << 2u;
    let y2 = (my & 4u) << 4u;
    let y_bits = (y0 | y1) | y2;

    let z0 = mz & 1u;
    let z1 = (mz & 2u) << 8u;
    let z2 = (mz & 4u) << 16u;
    let z_bits = (z0 | z1) | z2;

    return (x_bits * y_bits) * z_bits;
}

// Pure IEEE-754 `+ - * / sqrt min max` CDLOD morph factor (`mesh.rs::morph_factor_for_end_cells`).
fn surface_morph_raw(pos: vec3<f32>, eye: vec3<f32>, cell: f32, scale: f32, morph_end_cells: f32) -> f32 {
    if (scale <= 0.0) || (morph_end_cells <= 0.0) {
        return 0.0;
    }
    let b = max(((scale * cell) * morph_end_cells) - (0.90 * cell), 0.0);
    if b <= 0.0 {
        return 1.0;
    }
    let a = 0.75 * b;
    let diff = pos - eye;
    let d = sqrt(((diff.x * diff.x) + (diff.y * diff.y)) + (diff.z * diff.z));
    let span = b - a;
    if span <= 0.0 {
        return select(0.0, 1.0, d >= b);
    }
    let t = min(max((d - a) / span, 0.0), 1.0);
    return (t * t) * (3.0 - (2.0 * t));
}

fn surface_morph_factor(
    pos: vec3<f32>,
    cell: f32,
    morph_end_cells: f32,
    face_mask: u32,
    coarser_27: u32,
    finer_27: u32,
) -> f32 {
    let touch = surface_touch_27(face_mask);
    if (touch & finer_27) != 0u {
        return 0.0;
    }
    if (touch & coarser_27) != 0u {
        if w.tests.x == 1u {
            return 0.0;
        }
        return 1.0;
    }
    if w.band.y > 0.5 {
        return w.band.x;
    }
    return surface_morph_raw(pos, w.seams.xyz, cell, w.seams.w, morph_end_cells);
}

fn eval_surface_vertex(
    slot_idx: u32,
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    w4: u32,
    w5: u32,
    w6: u32,
    w7: u32,
    w8: u32,
    w9: u32,
    w10: u32,
) -> SurfaceOut {
    let slot = slots[slot_idx];
    let v_rel = vec3<f32>(bitcast<f32>(w0), bitcast<f32>(w1), bitcast<f32>(w2));
    let n0 = decode_oct_normal(w3 & 65535u);
    let np = decode_oct_normal((w3 >> 16u) & 65535u);
    let c0 = srgb_packed_to_linear(w4);
    let flags = (w4 >> 24u) & 255u;
    let anchor_hi = (flags >> 4u) & 7u;
    let vp_rel = vec3<f32>(bitcast<f32>(w5), bitcast<f32>(w6), bitcast<f32>(w7));
    let cp = srgb_packed_to_linear(w8);
    let face_mask = (w8 >> 24u) & 63u;
    let ao0 = f32(w9 & 255u) / 85.0;
    let ao1 = f32((w9 >> 8u) & 255u) / 85.0;
    let material = (w9 >> 16u) & 255u;
    let morph_end_cells = bitcast<f32>(w10);

    let anchor = vec3<f32>(
        select(slot.lo_cell.x, slot.hi_pad.x, (anchor_hi & 1u) != 0u),
        select(slot.lo_cell.y, slot.hi_pad.y, (anchor_hi & 2u) != 0u),
        select(slot.lo_cell.z, slot.hi_pad.z, (anchor_hi & 4u) != 0u),
    );
    let cell = slot.lo_cell.w;
    let pos_0 = anchor + (v_rel * cell);
    let m = surface_morph_factor(pos_0, cell, morph_end_cells, face_mask, slot.info.y, slot.info.w);
    let one_m = 1.0 - m;
    let rel_m = (v_rel * one_m) + (vp_rel * m);
    let pos_m = anchor + (rel_m * cell);

    let raw_n = (n0 * one_m) + (np * m);
    let nl = sqrt(dot(raw_n, raw_n));
    let norm_m = select(n0, raw_n / nl, nl > 1.0e-6);
    let col_m = (c0 * one_m) + (cp * m);
    let ao_m = select(0.0, (ao0 * one_m) + (ao1 * m), w.look.x > 0.0);

    var out: SurfaceOut;
    out.clip = w.view_proj * vec4<f32>(pos_m, 1.0);
    out.local = pos_m;
    out.normal = norm_m;
    out.colour = col_m;
    out.level_slot_mat_brick = vec4<u32>(slot.info.x, slot_idx, material, slot.info.z);
    out.ao = ao_m;
    return out;
}

// Single-draw smooth coarse surface vertex puller (`SurfaceArena`, 11 `u32` words = 44 B/vertex).
@vertex
fn vs_surface(@builtin(vertex_index) vid: u32) -> SurfaceOut {
    var lo = w.draws.w;
    var hi = w.draws.y;
    while (hi - lo) > 1u {
        let mid = (lo + hi) / 2u;
        if draws[mid].start <= vid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d = draws[lo];
    var out: SurfaceOut;
    out.local = vec3<f32>(0.0);
    out.normal = vec3<f32>(0.0, 0.0, 1.0);
    out.colour = vec3<f32>(0.0);
    out.level_slot_mat_brick = vec4<u32>(0u);
    out.ao = 0.0;
    if culled[lo * 5u + 1u] == 0u {
        out.clip = vec4<f32>(2.0, 2.0, 0.5, 1.0);
        return out;
    }
    let idx_at = d.offset + (vid - d.start);
    let local_v = surface_indices[idx_at];
    let slot = slots[d.slot];
    let vert_base = bitcast<u32>(slot.hi_pad.w);
    let base = (vert_base + local_v) * 11u;
    return eval_surface_vertex(
        d.slot,
        surface_verts[base],
        surface_verts[base + 1u],
        surface_verts[base + 2u],
        surface_verts[base + 3u],
        surface_verts[base + 4u],
        surface_verts[base + 5u],
        surface_verts[base + 6u],
        surface_verts[base + 7u],
        surface_verts[base + 8u],
        surface_verts[base + 9u],
        surface_verts[base + 10u],
    );
}

// Per-item indirect-draw smooth coarse surface vertex shader (`per_chunk_draw` reference path, 48 B/vertex).
@vertex
fn vs_surface_chunk(
    @location(0) w0_3: vec4<u32>,
    @location(1) w4_7: vec4<u32>,
    @location(2) w8_10_slot: vec4<u32>,
) -> SurfaceOut {
    return eval_surface_vertex(
        w8_10_slot.w,
        w0_3.x,
        w0_3.y,
        w0_3.z,
        w0_3.w,
        w4_7.x,
        w4_7.y,
        w4_7.z,
        w4_7.w,
        w8_10_slot.x,
        w8_10_slot.y,
        w8_10_slot.z,
    );
}

// Smooth-normal beauty-look `voxel_colour` twin for `SurfaceArena` (`I3`), matching `voxel_colour.wgsl`'s
// PCG cell-hash jitter (`1 / (1 + level)` attenuation) and height/steepness palette blend.
fn surface_voxel_colour(
    base: vec3<f32>,
    material: u32,
    normal: vec3<f32>,
    level: u32,
    slot_index: u32,
    brick: u32,
    pos: vec3<f32>,
) -> vec3<f32> {
    let r0 = colour_rules[2u * material];
    let r1 = colour_rules[2u * material + 1u];
    if (r0.x == 0.0) && (r0.y == 0.0) {
        return base;
    }
    let slot = slots[slot_index];
    let cell = slot.lo_cell.w;
    let inside = pos - (normal * (0.5 * cell));
    let cell_f = clamp(floor((inside - slot.lo_cell.xyz) / cell), vec3<f32>(0.0), vec3<f32>(31.0));
    var colour = base;
    if r0.y > 0.5 {
        var t = 1.0;
        let flags = u32(r1.x);
        if (flags & 1u) != 0u {
            let height = (slot.lo_cell.z + ((cell_f.z + 0.5) * cell)) + w.colour.y;
            t = smoothstep(r0.z, r0.w, height);
        }
        let faces = (flags >> 1u) & 3u;
        let up = normal.z > 0.5;
        if ((faces == 1u) && up) || ((faces == 2u) && !up) {
            t = 0.0;
        }
        colour = mix(base, palette[u32(r0.y) - 1u].rgb, t);
    }
    let h = vc_cell_unit(brick, vec3<u32>(cell_f));
    return colour * (1.0 + ((r0.x * (h - 0.5)) / (1.0 + f32(level))));
}

// Opaque hardware Early-Z fragment shader for smooth coarse surfaces.
@fragment
fn fs_surface(in: SurfaceOut) -> @location(0) vec4<f32> {
    let nl = sqrt(dot(in.normal, in.normal));
    let normal = select(vec3<f32>(0.0, 0.0, 1.0), in.normal / nl, nl > 1.0e-6);
    let level = in.level_slot_mat_brick.x;
    let slot_idx = in.level_slot_mat_brick.y;
    let material = in.level_slot_mat_brick.z;
    let brick = in.level_slot_mat_brick.w;
    var base = in.colour;
    if w.params.y > 0.5 {
        base = band(level);
    } else if w.colour.x > 0.5 {
        base = surface_voxel_colour(base, material, normal, level, slot_idx, brick, in.local);
    }
    let lit = aerial_apply(shade_surface_lit(base, normal, in.local, in.ao), in.local, in.clip.xy);
    return daylight_finish_rgba(lit, in.local);
}
