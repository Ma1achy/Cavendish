// TASK-S21-05: voxel colour, the beauty look's variation of a material's colour over the cells it
// fills (`docs/research/voxel-lighting.md` §7). Appended to `world_render.wgsl` by
// `world::render_source`; `voxel_colour.rs` is its Rust twin and the tests hold the two together.
//
// Everything here is computed at draw time from the fragment's cell, never stored: a lightness
// jitter by a hash of the cell's place (the brick's stable hash, which includes its level, and the
// cell's index in the brick), and a blend towards another palette entry by the cell's height and
// its face. It runs only where `w.colour.x` is 1 (the beauty look's `voxel_colour` layer); the data
// look never calls it, so its bytes are what they were before this file.

// Two rows a material (`materials::colour_rules`): [jitter, blend target + 1 (0 none), height from,
// height to], then [flags, 0, 0, 0] with bit 0 a height range and (flags >> 1) & 3 the faces
// (0 all, 1 not facing up, 2 facing up). All zero rows past the materials.
@group(0) @binding(6) var<uniform> colour_rules: array<vec4<f32>, 512>;

// PCG's output step over a word: the same on the CPU (`voxel_colour::pcg`).
fn vc_pcg(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

// A number in [0, 1) from a cell's place: `brick` is the slot's stable hash (its key and level) and
// `cell` the cell's index in the brick, each 0..31. The same cell gives the same number whatever
// the camera, the mesh or the frame.
fn vc_cell_unit(brick: u32, cell: vec3<u32>) -> f32 {
    let index = cell.x + 32u * cell.y + 1024u * cell.z;
    let h = vc_pcg(brick ^ vc_pcg(index));
    return f32(h >> 8u) / 16777216.0;
}

// The colour of the cell a fragment is on, from the material's own `base`. `face` is the world's
// (0 -x, 1 +x, 2 -y, 3 +y, 4 -z, 5 +z), `slot_index` the quad's slot, `brick` its stable hash,
// `pos` the fragment's point in metres from the target.
fn voxel_colour(base: vec3<f32>, material: u32, face: u32, level: u32, slot_index: u32, brick: u32, pos: vec3<f32>) -> vec3<f32> {
    let r0 = colour_rules[2u * material];
    let r1 = colour_rules[2u * material + 1u];
    if r0.x == 0.0 && r0.y == 0.0 {
        return base;
    }
    let slot = slots[slot_index];
    let cell = slot.lo_cell.w;
    // The solid cell the face belongs to: half a cell back from the face.
    let inside = pos - axis_normal(face) * (0.5 * cell);
    let cell_f = clamp(floor((inside - slot.lo_cell.xyz) / cell), vec3<f32>(0.0), vec3<f32>(31.0));
    var colour = base;
    if r0.y > 0.5 {
        var t = 1.0;
        let flags = u32(r1.x);
        if (flags & 1u) != 0u {
            // The cell's centre, metres above the world's origin plane.
            let height = slot.lo_cell.z + (cell_f.z + 0.5) * cell + w.colour.y;
            t = smoothstep(r0.z, r0.w, height);
        }
        let faces = (flags >> 1u) & 3u;
        let up = face == 5u;
        if (faces == 1u && up) || (faces == 2u && !up) {
            t = 0.0;
        }
        colour = mix(base, palette[u32(r0.y) - 1u].rgb, t);
    }
    // The jitter's reach falls with the level: a coarse cell is a pixel or so across, and a
    // pattern of them would sparkle.
    let h = vc_cell_unit(brick, vec3<u32>(cell_f));
    return colour * (1.0 + r0.x * (h - 0.5) / (1.0 + f32(level)));
}
