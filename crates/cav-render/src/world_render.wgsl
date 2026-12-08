// Cavendish S4: the world volume. Near: greedy-meshed chunks, culled on the GPU and drawn
// indirectly. Far: bricks of the clipmap ray-marched in their boxes. Every position is an offset
// from the view's target, metres (REBUILD §3.4): chunk and brick origins are formed in f64 on the
// CPU and rounded here.

struct World {
    view_proj: mat4x4<f32>,
    // The camera's eye relative to the target (xyz); w: 1 for an orthographic view.
    eye: vec4<f32>,
    // The direction the camera looks (xyz).
    forward: vec4<f32>,
    // x: the finest cell, metres; y: 1 to colour by level (the LOD bands); z: 1 when lit; w: a
    // chunk's side, metres.
    params: vec4<f32>,
    // The camera's continuous place for the clipmap relative to the target (xyz); w: the seams'
    // mode (0 cut, 1 dithered, 2 the control: the band on the snapped edge).
    seams: vec4<f32>,
    // x, y: the band's start and width in the finer level's bricks; z: the rings' half-width; w: 1
    // when the band is drawn in its own pass (`fs_brick_band`, TASK-S25-27), 0 when dithered in the
    // ready pass (the control `WorldGpu::band_in_one_pass`).
    band: vec4<f32>,
    // For level k from 1: the snapped middle of level k − 1's box (xyz).
    rings: array<vec4<f32>, 12>,
    // x: how many chunk draws this frame; y: 1 to fix the seams' dither in the screen (S5's, the
    // control of `gpu_the_seams_dither_does_not_crawl`), else on the world's cells; z: 1 to draw a
    // face a neighbouring brick buries (the control of `gpu_no_lines_at_the_bricks_edges`); w: for
    // tests, 1 or 2 to draw each item flat in its region's colour (`region_colour`), else 0.
    draws: vec4<u32>,
    // x: for tests, the seams' band's limit on the march (`band_march_limit`): 0 as built, 1 never
    // limited, 2 to 4 planted faults (`WorldGpu::band_skip`).
    tests: vec4<u32>,
};

@group(0) @binding(0) var<uniform> w: World;
// For each brick slot, its six neighbours' slots at its level (−x, +x, −y, +y, −z, +z), two to a
// word, `NO_NEIGHBOUR` where none is resident (`WorldGpu::around`, TASK-S25-20).
@group(0) @binding(7) var<storage, read> around: array<vec4<u32>>;
const NO_NEIGHBOUR: u32 = 0xFFFFu;
// How many cells a hit on a face a neighbour buries is followed back before the entry face is
// kept instead (TASK-S25-22; `brick_fragment`).
const MAX_BURIED_STEPS: u32 = 16u;

// The slot of brick `slot`'s neighbour across `face` (as `axis_normal`), or `NO_NEIGHBOUR`.
fn neighbour(slot: u32, face: u32) -> u32 {
    let word = around[slot][face / 2u];
    return select(word & 0xFFFFu, word >> 16u, face % 2u == 1u);
}
// Each material's colour, linear RGB, by world index (alpha unused).
@group(0) @binding(1) var<uniform> palette: array<vec4<f32>, 256>;
// Each chunk slot's origin relative to the target (xyz), metres; w: its region tag
// (`world::region_tag`, for `region_colour`).
@group(0) @binding(2) var<storage, read> origins: array<vec4<f32>>;
// The bricks: BRICK_WORDS words each (32 768 occupancy bits, the 4³ sub-block mask, the 64
// sub-block materials packed four to a word).
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
// The world's one buffer of quads, 8 bytes each (`world::pack_quads`): word 0 the plane (6 bits),
// the corner along u and v (5 bits each), width and height less one (5 bits each), the face
// (3 bits); word 1 the material (8 bits) and the chunk's slot (16 bits).
@group(0) @binding(4) var<storage, read> quads: array<vec2<u32>>;
// This frame's chunk draws, in order (`WorldGpu::prepare_list`).
struct Draw {
    slot: u32,
    count: u32,
    offset: u32,
    start: u32,
};
@group(0) @binding(5) var<storage, read> draws: array<Draw>;
// The cull pass's output: each draw's indirect arguments, five words; word 1 is 1 when the chunk
// is in the frustum.
@group(0) @binding(6) var<storage, read> culled: array<u32>;


// A colour for level k of the clipmap (the LOD bands): a categorical set, so that neighbouring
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

// The 4×4 ordered-dither threshold of pixel `p`, (i + ½)/16: fixed in the screen, so a picture
// depends on the camera's place alone.
fn bayer(p: vec2<f32>) -> f32 {
    var m = array<u32, 16>(0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);
    let x = u32(p.x) % 4u;
    let y = u32(p.y) % 4u;
    return (f32(m[x + 4u * y]) + 0.5) / 16.0;
}

// A number in [0, 1) from `v`, the same for the same `v` (PCG's output step).
fn hash_unit(v: u32) -> f32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x >> 8u) / 16777216.0;
}

// For tests (`WorldGpu::tint_by_region`): tag `tag`'s colour in coding `coding` (1 to 4), linear
// light, so that the sRGB pane holds `world::tag_colour`'s bytes: each octal digit of the tag's
// bits 0-8 (codings 1, 2) or 9-17 (3, 4) a channel's level d/7 (even codings: (7 - d)/7) in sRGB.
fn region_colour(tag: u32, coding: u32) -> vec3<f32> {
    var c = vec3<f32>(0.0);
    let bits = select(tag, tag >> 9u, coding > 2u);
    for (var i = 0u; i < 3u; i++) {
        var d = (bits >> (3u * i)) & 7u;
        if coding % 2u == 0u {
            d = 7u - d;
        }
        let v = f32(d) / 7.0;
        c[i] = select(pow((v + 0.055) / 1.055, 2.4), v / 12.92, v <= 0.04045);
    }
    return c;
}

fn shade(base: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if w.params.z < 0.5 {
        return base;
    }
    let key = max(dot(normal, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0);
    return base * (0.38 + 0.62 * key);
}

// `shade` and, where the light volume is on (bind group 1, `light_fetch.wgsl`) and the draw is lit,
// the light of the world's emitters on the face: the albedo times the face's irradiance over pi,
// added (TASK-S21-10). `face` is the world's (0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z), `pos` the point
// in metres from the target. With the volume off the result is `shade`'s, bit for bit.
fn shade_lit(base: vec3<f32>, face: u32, pos: vec3<f32>) -> vec3<f32> {
    let normal = axis_normal(face);
    var colour = shade(base, normal);
    if w.params.z > 0.5 && light.on.x == 1u {
        // The lobe order of the volume: +x, −x, +y, −y, +z, −z.
        let lobe = (face / 2u) * 2u + 1u - (face % 2u);
        colour = colour + base * light_irradiance(pos, normal, lobe) * 0.3183099;
    }
    return colour;
}

// ---- near field: meshed chunks ----------------------------------------------------------------

struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) face: u32,
    @location(1) @interpolate(flat) material: u32,
    @location(2) @interpolate(flat) tag: u32,
    // The point, metres from the target (for the light volume's fetch).
    @location(3) world: vec3<f32>,
};

@vertex
fn vs_chunk(@location(0) cell: vec4<u32>, @location(1) attributes: vec4<u32>) -> MeshOut {
    let origin = origins[cell.w].xyz;
    let position = origin + vec3<f32>(cell.xyz) * w.params.x;
    var out: MeshOut;
    out.clip = w.view_proj * vec4<f32>(position, 1.0);
    out.face = attributes.x;
    out.material = attributes.y;
    out.tag = u32(origins[cell.w].w);
    out.world = position;
    return out;
}

// The chunks from the one quad buffer (TASK-S25-11): vertex `i` is corner [0, 1, 2, 0, 2, 3][i % 6]
// of the frame's quad `i / 6`, found in the draw whose quads hold it (a binary search over the
// draws' first quads); a culled chunk's corners all collapse to one point, so nothing is drawn.
// The corner is `world::unpack_quad`'s and the position is `vs_chunk`'s arithmetic, so the
// picture is the per-chunk draw's.
@vertex
fn vs_quad(@builtin(vertex_index) vertex: u32) -> MeshOut {
    let q = vertex / 6u;
    var lo = 0u;
    var hi = w.draws.x;
    while hi - lo > 1u {
        let mid = (lo + hi) / 2u;
        if draws[mid].start <= q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d = draws[lo];
    var out: MeshOut;
    out.face = 0u;
    out.material = 0u;
    out.tag = 0u;
    out.world = vec3<f32>(0.0);
    if culled[lo * 5u + 1u] == 0u {
        out.clip = vec4<f32>(0.0, 0.0, 0.0, 1.0);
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
    let c = corners[vertex % 6u];
    let axis = face / 2u;
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = a + c.x * width;
    cell[(axis + 2u) % 3u] = b + c.y * height;
    let origin = origins[d.slot].xyz;
    let position = origin + vec3<f32>(cell) * w.params.x;
    out.clip = w.view_proj * vec4<f32>(position, 1.0);
    out.face = face;
    out.material = word.y & 255u;
    out.tag = u32(origins[d.slot].w);
    out.world = position;
    return out;
}

@fragment
fn fs_chunk(in: MeshOut) -> @location(0) vec4<f32> {
    if w.draws.w > 0u {
        return vec4<f32>(region_colour(in.tag, w.draws.w), 1.0);
    }
    var base = palette[in.material].rgb;
    if w.params.y > 0.5 {
        base = band(0u);
    }
    return vec4<f32>(shade_lit(base, in.face, in.world), 1.0);
}

struct BrickOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local: vec3<f32>,
    @location(1) @interpolate(flat) origin: vec3<f32>,
    @location(2) @interpolate(flat) params: vec4<f32>,
    @location(3) @interpolate(flat) slot: u32,
    @location(4) @interpolate(flat) brick: u32,
};


// The 36 corners of a cube's twelve triangles, as bits of the corner index (x, y, z).
fn corner(i: u32) -> vec3<f32> {
    var faces = array<u32, 36>(
        0u, 2u, 1u, 1u, 2u, 3u, 4u, 5u, 6u, 5u, 7u, 6u,
        0u, 1u, 4u, 1u, 5u, 4u, 2u, 6u, 3u, 3u, 6u, 7u,
        0u, 4u, 2u, 2u, 4u, 6u, 1u, 3u, 5u, 3u, 7u, 5u);
    let c = faces[i];
    return vec3<f32>(f32(c & 1u), f32((c >> 1u) & 1u), f32((c >> 2u) & 1u));
}

fn brick_vertex(vertex: u32, origin: vec4<f32>, info: vec4<u32>) -> BrickOut {
    // origin.xyz: the brick's corner relative to the target; origin.w: its cell, metres.
    // info.x: its slot; info.y: its level; info.z: 1 when it is drawn whole, never dithered (it
    // stands in for something finer not yet ready, `WorldGpu::prepare_list`) in bit 0, its region
    // tag above it (`world::region_tag`).
    let side = origin.w * 32.0;
    let local = origin.xyz + corner(vertex) * side;
    var out: BrickOut;
    out.clip = w.view_proj * vec4<f32>(local, 1.0);
    out.local = local;
    out.origin = origin.xyz;
    out.params = vec4<f32>(origin.w, f32(info.y), f32(info.z & 1u), f32(info.z >> 1u));
    out.slot = info.x;
    out.brick = info.w;
    return out;
}

@vertex
fn vs_brick(
    @builtin(vertex_index) vertex: u32,
    @location(0) origin: vec4<f32>,
    @location(1) info: vec4<u32>,
) -> BrickOut {
    return brick_vertex(vertex, origin, info);
}

@fragment
fn fs_brick(in: BrickOut) -> FragOut {
    return brick_fragment(in, false);
}

// The seams' band in a pass of its own (TASK-S25-27), after everything ready and only where it
// drew (the stencil not 0): a brick's samples in its band, dithered; the ready pass left them
// out. So the band is dithered only over something drawn, never against the sky: a coarse
// level's silhouette past the finer one's, dithered there, left a sky pixel inside the world.
@fragment
fn fs_brick_band(in: BrickOut) -> FragOut {
    return brick_fragment(in, true);
}

// The whole pane, for `depth_near` and `depth_far` (TASK-S25-27): one triangle over it.
@vertex
fn vs_full(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

// The nearest depth where nothing drew, before the seams' band pass (no colour written):
// 1.0 in Reversed-Z (TASK-S25-47), so no band sample (kept at or below MAX_BAND_DEPTH < 1.0)
// passes `GreaterEqual` where nothing ready drew.
@fragment
fn fs_depth_near() -> FragOut {
    var out: FragOut;
    out.colour = vec4<f32>(0.0);
    out.depth = 1.0;
    return out;
}

// The cleared farthest depth again (0.0 in Reversed-Z), after the seams' band pass.
@fragment
fn fs_depth_far() -> FragOut {
    var out: FragOut;
    out.colour = vec4<f32>(0.0);
    out.depth = 0.0;
    return out;
}


struct FragOut {
    @location(0) colour: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// The t (metres) at which ray `origin` + `dir` t enters and leaves the box centred on `centre`
// with half-sides `half`; enter > leave when it misses.
fn box_span(origin: vec3<f32>, dir: vec3<f32>, centre: vec3<f32>, half: vec3<f32>) -> vec2<f32> {
    let inv = vec3<f32>(1.0) / dir;
    let t0 = (centre - half - origin) * inv;
    let t1 = (centre + half - origin) * inv;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    return vec2<f32>(max(max(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
}

// How far (metres from the entry point `entry`, along `dir`) this fragment's march must go, the
// seams' band considered (TASK-S25-29): a negative number when every sample the ray can draw in
// the brick would be discarded by the band, so the march is skipped. `length` is the ray's
// length in the brick, `start` the entry in cells.
//
// The hit lies on the ray at t in [0, `length`]; or, when the entry cell is solid, at t in
// [−20 cells, 0]: the march meets it at once and it may be followed back from a buried face
// across at most `MAX_BURIED_STEPS` cell faces, which a ray crosses within 19 cells of travel.
// The column where the fade is measured is within a cell of the hit across, so the bounds across
// are widened by a cell and a sixteenth.
//
// - In the band's pass a sample is drawn only where its column is in the band across
//   (`begin` < d < `end`) and it is not past the band's end up or down. Skipped when the ray's
//   stretch never meets that box, or stays inside the band's start; else marched only until it
//   leaves the box (a later hit is not drawn; a hit before it is found as before).
// - In the ready pass, with the band split off, a sample is discarded wherever α < 1: skipped
//   when the ray's stretch stays inside the band's end across and up and down.
//
// Conservative: no pixel changes (`gpu_the_band_skip_changes_no_pixel`). `w.tests.x`: 1 never
// limits (what that test compares with); 2, 3 and 4 plant its controls' faults
// (`WorldGpu::band_skip`).
fn band_march_limit(in: BrickOut, band_pass: bool, entry: vec3<f32>, dir: vec3<f32>, length: f32, start: vec3<f32>) -> f32 {
    let everything = 3.0e38;
    let level = u32(in.params.y);
    let dithered = w.seams.w > 0.5 && level >= 1u && in.params.z < 0.5;
    if !dithered {
        // Outside the band's rule the band's pass draws nothing and the ready pass discards nothing.
        return select(everything, -1.0, band_pass && w.tests.x != 1u);
    }
    if w.tests.x == 1u || w.seams.w > 1.5 || (!band_pass && w.band.w < 0.5) {
        return everything;
    }
    let cell = in.params.x;
    let finer = w.params.w * exp2(f32(level - 1u));
    let centre = w.seams.xyz;
    let margin = cell * 1.0625;
    let buried = cell_set(in.slot * BRICK_WORDS, vec3<i32>(clamp(floor(start), vec3<f32>(0.0), vec3<f32>(31.0))));
    let first = select(0.0, -20.0 * cell, buried);
    let last = select(length, 0.0, buried);
    let reach = vec3<f32>(margin, margin, 1.0e-3 * cell);
    let a = entry + dir * first - centre;
    let b = entry + dir * last - centre;
    let far = max(max(abs(a), abs(b)) + reach, vec3<f32>(0.0));
    var begin = w.band.x;
    var end = w.band.x + w.band.y;
    if band_pass {
        if w.tests.x == 2u {
            begin = begin + 0.5 * w.band.y;
        }
        if w.tests.x == 4u {
            end = end - 0.5 * w.band.y;
        }
        // Inside the band's start across all along: α 0, nothing drawn.
        if max(far.x, far.y) <= begin * finer {
            return -1.0;
        }
        // The box of the band's end, widened as the hit's bounds are.
        let half = vec3<f32>(end * finer) + reach;
        let span = box_span(entry, dir, centre, half);
        if span.x > span.y || span.y < first || span.x > last + 1.0e-3 * cell {
            return -1.0;
        }
        return select(span.y, everything, buried);
    }
    if w.tests.x == 3u {
        end = end + 0.5 * w.band.y;
    }
    // The ready pass discards wherever α < 1: across within the band's end, and up and down too.
    return select(everything, -1.0, max(far.x, far.y) < end * finer && far.z < end * finer);
}

// `band_pass`: drawing only the samples in the seams' band (`fs_brick_band`).
fn brick_fragment(in: BrickOut, band_pass: bool) -> FragOut {
    let cell = in.params.x;
    let side = cell * 32.0;
    // The ray: from the eye (perspective) or along the view through this point (orthographic).
    var ray_from = w.eye.xyz;
    var dir = nonzero(normalize(in.local - w.eye.xyz));
    if w.eye.w > 0.5 {
        // Orthographic: a named view looks along an axis, so two components are zero.
        dir = nonzero(w.forward.xyz);
        ray_from = in.local - dir * (4.0 * side + length(in.local - in.origin));
    }
    // Into the brick's box: [origin, origin + side]³.
    let inv = vec3<f32>(1.0) / dir;
    let t0 = (in.origin - ray_from) * inv;
    let t1 = (in.origin + vec3<f32>(side) - ray_from) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    var enter = max(max(tmin.x, tmin.y), tmin.z);
    let leave = min(min(tmax.x, tmax.y), tmax.z);
    var entry_face = 0u;
    if tmin.x >= tmin.y && tmin.x >= tmin.z {
        entry_face = face_of(0u, select(-1, 1, dir.x > 0.0));
    } else if tmin.y >= tmin.z {
        entry_face = face_of(1u, select(-1, 1, dir.y > 0.0));
    } else {
        entry_face = face_of(2u, select(-1, 1, dir.z > 0.0));
    }
    enter = max(enter, 0.0);
    if enter > leave {
        discard;
    }
    let start = (ray_from + dir * enter - in.origin) / cell;
    var base = in.slot * BRICK_WORDS;
    let limit = band_march_limit(in, band_pass, ray_from + dir * enter, dir, leave - enter, start);
    if limit < 0.0 {
        discard;
    }
    var hit = march_until(base, start, dir / cell, entry_face, limit);
    if hit.hit == 0u {
        discard;
    }
    // A hit on the face the ray came in by, where the neighbouring brick's cell across it is
    // solid, is a face that neighbour buries (TASK-S25-20): this ray met the ground in the
    // neighbour first. It happens where two bricks meet, a fragment's one ray standing for all
    // the samples the brick covers in a pixel; drawn, it was a thin dark line along the bricks'
    // edges. The ray is followed back, from brick to brick (`around`), to the first empty cell,
    // and meets the ground on the face between that cell and the solid one after it.
    if hit.t == 0.0 && enter > 0.0 && hit.face == entry_face && w.draws.z == 0u {
        let axis = entry_face / 2u;
        var cur = neighbour(in.slot, entry_face);
        var c = hit.cell;
        c[axis] = select(0, 31, entry_face % 2u == 0u);
        if cur != NO_NEIGHBOUR && cell_set(cur * BRICK_WORDS, c) {
            // In `cur`'s cells: the ray's start moved by a brick along the axis.
            var p = start;
            p[axis] = p[axis] + select(-32.0, 32.0, entry_face % 2u == 0u);
            let d = nonzero(dir / cell);
            let up = d > vec3<f32>(0.0);
            // Backwards: t falling from 0, cell by cell.
            let back = select(vec3<i32>(1), vec3<i32>(-1), up);
            let inv = vec3<f32>(1.0) / d;
            var behind = (vec3<f32>(c + select(vec3<i32>(1), vec3<i32>(0), up)) - p) * inv;
            // At most `MAX_BURIED_STEPS` cells back (TASK-S25-22): a sample that slipped under
            // the ground at the shared face is a cell or two from its way out; a ray much deeper
            // belongs to a brick buried whole behind a nearer surface, whose own fragment draws
            // it. There the entry face is kept (hidden by that nearer surface, as before
            // TASK-S25-20): walked back cell by cell, every buried brick's every fragment had
            // doubled the bricks' GPU time.
            let first = hit;
            let first_base = base;
            var out_found = false;
            for (var k = 0u; k < MAX_BURIED_STEPS; k = k + 1u) {
                // The latest boundary behind: where the ray came into the solid cell `c`.
                var a = 0u;
                if behind.y > behind[a] { a = 1u; }
                if behind.z > behind[a] { a = 2u; }
                hit.t = behind[a];
                hit.face = face_of(a, -back[a]);
                hit.cell = c;
                base = cur * BRICK_WORDS;
                var next = c;
                next[a] = next[a] + back[a];
                var into = cur;
                if next[a] < 0 || next[a] > 31 {
                    into = neighbour(cur, a * 2u + select(0u, 1u, back[a] > 0));
                    next[a] = next[a] - back[a] * 32;
                }
                if into == NO_NEIGHBOUR || !cell_set(into * BRICK_WORDS, next) {
                    out_found = true;
                    break;
                }
                cur = into;
                c = next;
                behind[a] = behind[a] - abs(inv[a]);
            }
            if !out_found {
                hit = first;
                base = first_base;
            }
        }
    }
    let at = ray_from + dir * (enter + hit.t);
    // The seams' cross-fade (`docs/slices/S5.md` §2 "Seams"): over the band inside the finer
    // ring's edge this coarser level keeps a sample by a dither on α, its share there, measured
    // from the camera's continuous place so that a snap changes nothing; the finer level is drawn
    // whole under it, and the band's samples are drawn in a pass of their own after everything
    // ready, only where something drew (`fs_brick_band`). Outside the finer ring α is 1. A brick
    // standing in for finer ones not yet ready is drawn whole wherever it is (TASK-S25-17: else
    // the band, or the finer ring it stands in inside, is a hole).
    let level = u32(in.params.y);
    if w.seams.w > 0.5 && level >= 1u && in.params.z < 0.5 {
        let finer = w.params.w * exp2(f32(level - 1u));
        var centre = w.seams.xyz;
        var start = w.band.x;
        if w.seams.w > 1.5 {
            centre = w.rings[min(level, 11u)].xyz;
            start = w.band.z - w.band.y;
        }
        // Measured across; up and down a step at the band's end, and past it this level is
        // whole only where the finer level's snapped box does not hold the point
        // (`clipmap::seam_alpha`): a camera's height then neither dithers a ring's ground whole
        // nor draws it twice, two levels' surfaces fighting.
        // Across, the fade is measured at the middle of the hit cell's column (TASK-S25-27), so
        // that a column, which has one dither threshold, is kept or given way whole: measured at
        // the hit, a column the band's end crosses was half kept, and where nothing finer is drawn
        // under it (a coarse silhouette's surplus, left to the band's pass) the end's contour
        // laced the silhouette with notches of sky.
        let inside = at - axis_normal(hit.face) * (0.5 * cell);
        let column = in.origin.xy + (floor((inside.xy - in.origin.xy) / cell) + vec2<f32>(0.5)) * cell;
        let d = abs(vec3<f32>(column, at.z) - centre) / finer;
        var alpha = clamp((max(d.x, d.y) - start) / w.band.y, 0.0, 1.0);
        if alpha < 1.0 && d.z >= start + w.band.y {
            let m = abs(at - w.rings[min(level, 11u)].xyz) / finer;
            alpha = select(1.0, 0.0, max(max(m.x, m.y), m.z) < w.band.z);
        }
        // The threshold is the hit cell's column's own (TASK-S25-19, TASK-S25-27): a hash of the
        // brick's key and the cell's x and y, so a cell keeps its threshold as the camera moves
        // and the fade does not crawl across the world (S5's was the screen's 4×4 pattern, which
        // the world slid under); one threshold a column, so that a coarse wall in the band is kept
        // or given way a whole column at a time and its silhouette against the sky is not
        // speckled with gaps under kept cells (G1's holes at a band over a building).
        let c = vec3<u32>(hit.cell);
        var threshold = hash_unit(in.brick ^ ((c.x + 32u * c.y) * 2654435761u));
        if w.draws.y == 1u {
            threshold = bayer(in.clip.xy);
        }
        if band_pass {
            // Only the band's samples (the rest the ready pass drew), dithered.
            if alpha >= 1.0 || threshold >= alpha {
                discard;
            }
        } else if w.band.w > 0.5 {
            // The band's samples are its own pass's.
            if alpha < 1.0 {
                discard;
            }
        } else if threshold >= alpha {
            discard;
        }
    } else if band_pass {
        discard;
    }
    var base_colour = palette[sub_material(base, hit.cell / 8)].rgb;
    if w.params.y > 0.5 {
        base_colour = band(u32(in.params.y));
    }
    var out: FragOut;
    out.colour = vec4<f32>(shade_lit(base_colour, hit.face, at), 1.0);
    if w.draws.w > 0u {
        out.colour = vec4<f32>(region_colour(u32(in.params.w), w.draws.w), 1.0);
    }
    let dither_band = band_pass || (w.band.w < 0.5 && w.seams.w > 0.5 && level >= 1u && in.params.z < 0.5);
    let depth_at = select(at, at - dir * (0.01 * cell), dither_band);
    let clip = w.view_proj * vec4<f32>(depth_at, 1.0);
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    if band_pass {
        // Kept strictly below 1.0, the nearest depth `fs_depth_near` gives where nothing drew
        // (TASK-S25-27, Reversed-Z in TASK-S25-47).
        out.depth = min(out.depth, MAX_BAND_DEPTH);
    }
    return out;
}

// The greatest depth a sample of the seams' band pass has in Reversed-Z: strictly below
// `fs_depth_near`'s 1.0 (in both f32 and 24-bit fixed-point), so that the pass, tested
// `GreaterEqual`, never draws where nothing else drew.
const MAX_BAND_DEPTH: f32 = 1.0 - 1.0e-6;

