// Cavendish S4 / TASK-S25-48: unified greedy-meshed 8-byte quads across all world LOD levels
// `0..11`, hardware backface culling (`Face::Back`, `-axis` wound CCW), and hardware Early-Z
// Reversed-Z rasterisation. Every position is an offset from the view's target, metres (REBUILD
// §3.4): slot corners are formed in f64 on the CPU and rounded here.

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
    // when the band is drawn in its own pass (`TASK-S25-27`), 0 when dithered in the ready pass
    // (`WorldGpu::band_in_one_pass`).
    band: vec4<f32>,
    // For level k from 1: the snapped middle of level k − 1's box (xyz).
    rings: array<vec4<f32>, 12>,
    // x: how many draws this frame; y: 1 to fix the seams' dither in the screen (S5's, the control
    // of `gpu_the_seams_dither_does_not_crawl`), else on the world's cells; z: 1 to expose buried
    // brick boundary faces (`gpu_no_lines_at_the_bricks_edges` control); w: unused (0).
    draws: vec4<u32>,
    // x: for tests, the seams' band skip (`BandSkip`): 0 as built, 1 never skipped, 2 to 4 planted
    // faults (`WorldGpu::band_skip`); y: 1 to leave negative-axis faces CW (`WL-M2` control).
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
    // Visual-only wind sway (`sway.wgsl`), all zero in the data look:
    // [0]: (enabled, time_wrapped_s, wind_speed_mps, gust_strength)
    // [1]: (dir_x, dir_y, origin_mod_x, origin_mod_y)
    // [2]: (origin_mod_z, pivot_z_world, default_height_m, inflate_m)
    wind: array<vec4<f32>, 3>,
    // Ground wetness BRDF (`rain.rs`), all zero when dry or in the data look:
    // x: ground_wetness in [0, 1]; y: wet diffuse albedo factor; z: specular Fresnel strength;
    // w: 1.0 for the `DryAlbedo` failing control (`0.0` in production).
    rain: vec4<f32>,
};

struct Slot {
    // Camera-relative lower corner `lo` (xyz, metres) and cell pitch `pitch * 2^level` (w, metres).
    lo_cell: vec4<f32>,
    // Camera-relative upper corner `hi` (xyz, metres, exact corner of `key + 1`) and padding `w`.
    hi_pad: vec4<f32>,
    // x: level (0..11); y: unused (0); z: stable brick key hash; w: the octants of the brick
    // (bit x + 2 y + 4 z) that hold something drawn at a finer level (`finer_octants`).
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

// The world's face normal: 0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z.
fn axis_normal(face: u32) -> vec3<f32> {
    let axis = face / 2u;
    let sign = select(-1.0, 1.0, face % 2u == 1u);
    var n = vec3<f32>(0.0);
    n[axis] = sign;
    return n;
}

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

// The key light's term on a face with this normal, 0 to 1.
fn key_light(normal: vec3<f32>) -> f32 {
    return max(dot(normal, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0);
}

fn shade_shadowed(base: vec3<f32>, normal: vec3<f32>, sun_vis: f32) -> vec3<f32> {
    if w.params.z < 0.5 {
        return base;
    }
    if w.daylight[0].x > 0.5 {
        return base * daylight_light_shadowed(normal, 1.0, sun_vis);
    }
    let key = key_light(normal) * sun_vis;
    return base * (0.38 + 0.62 * key);
}

fn shade(base: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    return shade_shadowed(base, normal, 1.0);
}

const WET_WATER_F0: f32 = 0.020408;

fn wet_schlick_fresnel(cos_theta: f32) -> f32 {
    let om = clamp(1.0 - cos_theta, 0.0, 1.0);
    let om2 = om * om;
    return WET_WATER_F0 + (1.0 - WET_WATER_F0) * (om2 * om2 * om);
}

// `shade` and, where the light volume is on (bind group 1, `light_fetch.wgsl`) and the draw is lit,
// the light of the world's emitters on the face: the albedo times the face's irradiance over pi,
// added (TASK-S21-10). When ground wetness is active (`w.rain.x > 0.0` on upward faces), darkens
// diffuse albedo by the stated factor and adds a water-film Fresnel + GGX specular layer
// (`TASK-S21-39`). With the volume, sun shadows, and wetness off the result is `shade`'s, bit for bit.
fn shade_lit(base: vec3<f32>, face: u32, pos: vec3<f32>, occlusion: f32, cell_m: f32) -> vec3<f32> {
    let normal = axis_normal(face);
    var sun_vis = 1.0;
    if w.params.z > 0.5 && sun_shadow_is_on() {
        sun_vis = sun_shadow_visibility(pos, normal, cell_m);
    }
    var cloud_vis = 1.0;
    if w.params.z > 0.5 && cloud_shadow_is_on() {
        cloud_vis = cloud_shadow_visibility(pos);
        sun_vis = sun_vis * cloud_vis;
    }
    let face_wet = select(0.0, clamp(w.rain.x * max(normal.z, 0.0), 0.0, 1.0), w.params.z > 0.5 && w.rain.x > 0.0);
    var eff_base = base;
    var fresnel_v = 0.0;
    var view_dir = -w.forward.xyz;
    var ndv = 1.0;
    if face_wet > 0.0 {
        if w.rain.w < 0.5 {
            eff_base = base * mix(1.0, w.rain.y, face_wet);
        }
        if w.eye.w <= 0.5 {
            let to_eye = w.eye.xyz - pos;
            let len_eye = length(to_eye);
            if len_eye > 1.0e-5 {
                view_dir = to_eye / len_eye;
            }
        }
        ndv = max(dot(normal, view_dir), 1.0e-4);
        fresnel_v = wet_schlick_fresnel(ndv);
        eff_base = eff_base * (1.0 - face_wet * fresnel_v * w.rain.z);
    }
    var colour = shade_ao_shadowed(eff_base, normal, occlusion, sun_vis);
    if w.params.z > 0.5 && light.on.x == 1u {
        // The lobe order of the volume: +x, −x, +y, −y, +z, −z.
        let lobe = (face / 2u) * 2u + 1u - (face % 2u);
        let lamp_scale = select(1.0, cloud_vis, cloud_shadow_on_lamps());
        colour = colour + eff_base * light_irradiance(pos, normal, lobe) * (0.3183099 * lamp_scale);
    }
    if face_wet > 0.0 && w.rain.z > 0.0 && w.daylight[0].x > 0.5 {
        let refl_dir = reflect(-view_dir, normal);
        let sky_refl = mix(w.daylight[5].xyz, w.daylight[3].xyz, clamp(refl_dir.z, 0.0, 1.0));
        let refl_ao = select(1.0, ao_factor(clamp(occlusion, 0.0, 3.0)), w.look.x > 0.0);
        var spec = fresnel_v * sky_refl * refl_ao;
        let sun_dir = w.daylight[1].xyz;
        let ndl = max(dot(normal, sun_dir), 0.0);
        if ndl > 0.0 && sun_vis > 0.0 {
            let half_raw = sun_dir + view_dir;
            let half_len = length(half_raw);
            if half_len > 1.0e-6 {
                let half_v = half_raw / half_len;
                let ndh = max(dot(normal, half_v), 0.0);
                let vdh = max(dot(view_dir, half_v), 0.0);
                let f_sun = wet_schlick_fresnel(vdh);
                let alpha = mix(0.30, 0.06, face_wet);
                let a2 = alpha * alpha;
                let denom = ndh * ndh * (a2 - 1.0) + 1.0;
                let ndf = a2 / (3.14159265 * max(denom * denom, 1.0e-6));
                let vis = 1.0 / max(
                    (ndl + sqrt(a2 + (1.0 - a2) * ndl * ndl)) * (ndv + sqrt(a2 + (1.0 - a2) * ndv * ndv)),
                    1.0e-6
                );
                spec = spec + sun_vis * w.daylight[2].xyz * (f_sun * ndf * vis * ndl);
            }
        }
        colour = colour + face_wet * w.rain.z * spec;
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
// centres, leaving a hole along a silhouette or a level's interface (the owner's GTX 1660 SUPER,
// `town-dive-turn-1000-off-frame`). Such a quad, thinner than `THIN_TARGET` pixels across and at
// least `THIN_LONG_MIN` pixels long, is widened to `THIN_TARGET` across its long axis, each corner
// pushed away from the middle line, and moved `THIN_PUSH` back in depth so that a real surface
// beside it still wins. `world.rs::thin_face_offset` is the Rust twin (kept equal by a test that
// reads these three literals).
const THIN_TARGET: f32 = 1.05;
const THIN_LONG_MIN: f32 = 1.5;
const THIN_PUSH: f32 = 5.0e-5;

// The corner `c` of a quad in clip space, displaced by visual sway and padded as `vs_quad` pads it.
fn quad_corner_clip(
    slot: Slot,
    axis: u32,
    plane: u32,
    a: u32,
    b: u32,
    width: u32,
    height: u32,
    c: vec2<u32>,
    material: u32,
    word_y: u32,
) -> vec4<f32> {
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = a + c.x * width;
    cell[(axis + 2u) % 3u] = b + c.y * height;
    let position = slot_position(slot, cell);
    var displaced = position;
    if (w.wind[0].x >= 0.5) && ((((word_y >> 16u) & 255u) != 0u) || (sway_rules[2u * material].x >= 0.5)) {
        displaced = position + world_sway_displace(position, material, slot.info.x, word_y);
    }
    return w.view_proj * vec4<f32>(pad_quad_tangent(displaced, slot, axis, c), 1.0);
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
    // Which side of the middle line a corner is on: by the quad's short edge (a sliver has no
    // geometry to say), turned to agree with the geometry when it has any.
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
    var displaced = position;
    if w.wind[0].x >= 0.5 {
        displaced = position + world_sway_displace(position, attributes.y, slot.info.x, 0u);
    }
    let clip_pos = pad_quad_tangent(displaced, slot, axis, corner_uv);
    var out: MeshOut;
    out.clip = apply_buried_edge_fault(w.view_proj * vec4<f32>(clip_pos, 1.0), face, plane);
    out.local = position;
    out.info = vec4<u32>(
        face | (attributes.y << 8u) | (slot.info.x << 16u),
        0u,
        slot_idx,
        0u);
    out.brick = slot.info.z;
    out.ao = 0.0;
    return out;
}

// Unified quad puller across all levels `0..11` (`TASK-S25-11`, `TASK-S25-48`): negative-axis
// faces (`(face & 1u) == 0u`) swap `(u, v)` corners so all 6 faces wind counter-clockwise from
// outside (`FrontFace::Ccw`), unlocking `cull_mode: Some(Face::Back)`.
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
    // With baked AO (a look that has the layer) the cut may run the other way, through the odd
    // corner (`ao_flips`); without it the quad is cut as it always was.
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
    let material = word.y & 255u;
    let sway_active =
        (w.wind[0].x >= 0.5) && ((((word.y >> 16u) & 255u) != 0u) || (sway_rules[2u * material].x >= 0.5));
    var displaced = position;
    if sway_active {
        displaced = position + world_sway_displace(position, material, slot.info.x, word.y);
    }
    let clip_pos = pad_quad_tangent(displaced, slot, axis, c);
    out.clip = apply_buried_edge_fault(w.view_proj * vec4<f32>(clip_pos, 1.0), face, plane);
    let viewport = vec2<f32>(f32(w.tests.z), f32(w.tests.w));
    if viewport.x > 0.0 && out.clip.w > 1.0e-6 {
        let u_m = f32(width) * slot.lo_cell.w;
        let v_m = f32(height) * slot.lo_cell.w;
        let min_span = min(u_m, v_m);
        let diag_m = length(vec2<f32>(u_m, v_m));
        let face_n = axis_normal(face);
        var min_ndv = abs(dot(w.forward.xyz, face_n));
        if w.eye.w <= 0.5 {
            let to_pos = position - w.eye.xyz;
            let max_dist = length(to_pos) + diag_m;
            min_ndv = abs(dot(to_pos, face_n)) / max(max_dist, 1.0e-6);
        }
        let proj_x = length(vec3<f32>(w.view_proj[0].x, w.view_proj[1].x, w.view_proj[2].x));
        let proj_y = length(vec3<f32>(w.view_proj[0].y, w.view_proj[1].y, w.view_proj[2].y));
        let px_scale = min(0.5 * viewport.x * proj_x, 0.5 * viewport.y * proj_y);
        let max_w = select(out.clip.w + diag_m, out.clip.w, w.eye.w > 0.5);
        let ppm_lo = px_scale / max_w;
        let fast_non_thin = !sway_active && (min_ndv >= 0.25) && (min_span * ppm_lo >= 6.0);
        if !fast_non_thin {
            var clips = array<vec4<f32>, 4>(
                quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(0u, 0u), material, word.y),
                quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(1u, 0u), material, word.y),
                quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(0u, 1u), material, word.y),
                quad_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(1u, 1u), material, word.y));
            let ahead = clips[0].w > 1.0e-6 && clips[1].w > 1.0e-6 && clips[2].w > 1.0e-6 && clips[3].w > 1.0e-6;
            if ahead {
                var px: array<vec2<f32>, 4>;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    px[k] = clips[k].xy / clips[k].w * 0.5 * viewport;
                }
                let off = thin_face_offset(px, c);
                if off.x != 0.0 || off.y != 0.0 {
                    out.clip = vec4<f32>(
                        out.clip.xy + off / (0.5 * viewport) * out.clip.w,
                        out.clip.z * (1.0 - THIN_PUSH),
                        out.clip.w);
                }
            }
        }
    }
    if ao_on {
        out.ao = ao_corner(ao_bits, c);
    }
    let scale_byte = (word.y >> 24u) & 255u;
    var splat_flag = 0u;
    if w.look.z >= 0.5 && w.look.w > 0.0 && (w.colour.w < 0.5 || scale_byte > 0u) {
        let em_vp = vec2<f32>(f32(w.draws.w & 65535u), f32((w.draws.w >> 16u) & 65535u));
        if emitter_is_splatted(slot, word, em_vp) {
            splat_flag = 1u;
        }
    }
    out.local = position;
    out.info = vec4<u32>(
        face | (material << 8u) | (slot.info.x << 16u),
        scale_byte,
        d.slot,
        splat_flag);
    out.brick = slot.info.z;
    return out;
}

// The octant (bit `x + 2 y + 4 z` of the brick's own axes) a quad fragment of a brick lies in.
fn brick_octant(in: MeshOut) -> u32 {
    let slot = slots[in.info.z];
    let cell = slot.lo_cell.w;
    let face = in.info.x & 255u;
    let octant_cell = clamp(floor((in.local - axis_normal(face) * (0.5 * cell) - slot.lo_cell.xyz) / cell), vec3<f32>(0.0), vec3<f32>(31.0));
    return u32(octant_cell.x >= 16.0) + 2u * u32(octant_cell.y >= 16.0) + 4u * u32(octant_cell.z >= 16.0);
}

// Applies `colour = colour * T_rgb + L_inscatter` in linear unit-white light before tone mapping
// (`pos` in target-relative metres, `frag_xy` in fragment pixel coordinates `@builtin(position).xy`),
// using `aerial_transmittance` and `aerial_inscatter` from `aerial.wgsl`.
fn aerial_apply(colour: vec3<f32>, pos: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    if !aerial_is_on() {
        return colour;
    }
    let from_eye = pos - w.eye.xyz;
    let ortho = w.eye.w > 0.5;
    let raw_dist = select(length(from_eye), dot(from_eye, w.forward.xyz), ortho);
    let distance = max(raw_dist, 0.0);
    var dir_z = clamp(w.forward.z, -1.0, 1.0);
    if !ortho && raw_dist > 1.0e-6 {
        dir_z = clamp(from_eye.z / raw_dist, -1.0, 1.0);
    }
    var u = frag_xy.x * aerial.viewport.x;
    if aerial.extra.y >= 0.5 {
        u = 1.0 - u;
    }
    let v = frag_xy.y * aerial.viewport.y;
    let t_rgb = aerial_transmittance(dir_z, distance);
    let l_in = aerial_inscatter(u, v, distance);
    return colour * t_rgb + l_in;
}

fn shade_quad(in: MeshOut) -> vec4<f32> {
    let face = in.info.x & 255u;
    let material = (in.info.x >> 8u) & 255u;
    let level = (in.info.x >> 16u) & 255u;
    if emitter_is_splat_excluded(in.info.w) {
        return vec4<f32>(0.0);
    }
    var base = palette[material].rgb;
    if w.params.y > 0.5 {
        base = band(level);
    } else if w.colour.x > 0.5 {
        base = voxel_colour(base, material, face, level, in.info.z, in.brick, in.local);
    }
    let cell_m = slots[in.info.z].lo_cell.w;
    let emission = emitter_radiance(material, in.info.y);
    let lit = aerial_apply(shade_lit(base, face, in.local, in.ao, cell_m) + emission, in.local, in.clip.xy);
    return daylight_finish_rgba(lit, in.local);
}

// Primary Early-Z opaque fragment shader for all non-band quads across levels `0..11`.
@fragment
fn fs_chunk(in: MeshOut) -> @location(0) vec4<f32> {
    return shade_quad(in);
}

fn quad_band_discard(in: MeshOut, band_pass: bool) -> bool {
    let face = in.info.x & 255u;
    let level = (in.info.x >> 16u) & 255u;
    if (w.seams.w < 0.5) || (level == 0u) {
        return band_pass;
    }
    let slot = slots[in.info.z];
    let cell = slot.lo_cell.w;
    let origin = slot.lo_cell.xyz;
    let finer = w.params.w * exp2(f32(level - 1u));
    // The band fades this brick into the finer level beneath it: where that level draws nothing
    // (the octant of the brick holds nothing finer) the brick is drawn whole instead.
    let octant = brick_octant(in);
    if ((slot.info.w >> octant) & 1u) == 0u {
        return band_pass;
    }
    var centre = w.seams.xyz;
    var start = w.band.x;
    if w.seams.w > 1.5 {
        centre = w.rings[min(level, 11u)].xyz;
        start = w.band.z - w.band.y;
    }
    let inside = in.local - axis_normal(face) * (0.5 * cell);
    if (w.tests.x != 1u) && (w.seams.w < 1.5) && (band_pass || (w.band.w > 0.5)) {
        let clamped_xy = clamp(inside.xy, origin.xy, origin.xy + vec2<f32>(32.0 * cell));
        let margin = cell * 0.5625;
        let far_xy = max(abs(clamped_xy - centre.xy) - vec2<f32>(margin), vec2<f32>(0.0));
        let near_xy = abs(clamped_xy - centre.xy) + vec2<f32>(margin);
        let near_z = abs(in.local.z - centre.z) + 1.0e-3 * cell;
        var skip_begin = start;
        var skip_end = start + w.band.y;
        if band_pass {
            if w.tests.x == 2u {
                skip_begin = skip_begin + 0.5 * w.band.y;
            }
            if w.tests.x == 4u {
                skip_end = skip_end - 0.5 * w.band.y;
            }
            if (max(near_xy.x, near_xy.y) <= skip_begin * finer)
                || (max(far_xy.x, far_xy.y) >= skip_end * finer)
            {
                return true;
            }
        } else {
            if w.tests.x == 3u {
                skip_end = skip_end + 0.5 * w.band.y;
            }
            if (max(near_xy.x, near_xy.y) < skip_end * finer) && (near_z < skip_end * finer) {
                return true;
            }
        }
    }
    let cell_f = clamp(floor((inside - origin) / cell), vec3<f32>(0.0), vec3<f32>(31.0));
    let column = origin.xy + (cell_f.xy + vec2<f32>(0.5)) * cell;
    let d = abs(vec3<f32>(column, in.local.z) - centre) / finer;
    var alpha = clamp((max(d.x, d.y) - start) / w.band.y, 0.0, 1.0);
    if (alpha < 1.0) && (d.z >= start + w.band.y) {
        let m = abs(in.local - w.rings[min(level, 11u)].xyz) / finer;
        alpha = select(1.0, 0.0, max(max(m.x, m.y), m.z) < w.band.z);
    }
    let c = vec3<u32>(cell_f);
    var threshold = hash_unit(in.brick ^ ((c.x + 32u * c.y) * 2654435761u));
    if w.draws.y == 1u {
        threshold = bayer(in.clip.xy);
    }
    if band_pass {
        return (alpha >= 1.0) || (threshold >= alpha);
    }
    if w.band.w > 0.5 {
        return alpha < 1.0;
    }
    return threshold >= alpha;
}

// Ready pass for coarse hole-rim (`blends`) bricks: draws `alpha == 1` samples opaque and leaves
// `alpha < 1` samples to `fs_quad_band` (or dithers in one pass under `band_in_one_pass`).
@fragment
fn fs_quad_band_ready(in: MeshOut) -> @location(0) vec4<f32> {
    if quad_band_discard(in, false) {
        discard;
    }
    return shade_quad(in);
}

// Second pass for seam-band coarse bricks (`TASK-S25-27` / `TASK-S25-48`): draws dithered
// `alpha < 1` samples with hardware forward depth bias only where Pass 1 marked the stencil.
@fragment
fn fs_quad_band(in: MeshOut) -> @location(0) vec4<f32> {
    if quad_band_discard(in, true) {
        discard;
    }
    return shade_quad(in);
}

// Full-screen clip-Z triangles for sky-stencil masking (`stencil == 0`) around `fs_quad_band`,
// using fixed-function rasteriser depth (`1.0` near / `0.0` far in Reversed-Z).
@vertex
fn vs_full_near(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 1.0, 1.0);
}

@vertex
fn vs_full_far(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_depth_only() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
