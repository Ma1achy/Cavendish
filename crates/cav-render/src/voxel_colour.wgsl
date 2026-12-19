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

// Smooth Cube World-style per-vertex gradient helpers (`vs_quad` / `vs_chunk` -> `fs_quad`),
// evaluated strictly per-vertex in world space (zero fragment cost, 0 extra VRAM) and bilinearly
// interpolated by the GPU rasteriser across greedy-merged quads.

// Deterministic lattice hash in `[0, 1)` reusing `vc_pcg`.
fn vc_lattice_hash(c: vec3<u32>, seed: u32) -> f32 {
    let h = vc_pcg(c.x ^ vc_pcg(c.y ^ vc_pcg(c.z ^ seed)));
    return f32(h >> 8u) / 16777216.0;
}

// Periodic smooth 3D value noise with cubic Hermite interpolation (`C1` continuous across lattice
// faces). `cell_m * f32(period)` should divide `256.0 m` (`WIND_WRAP_M`) so wrapping `origin.xy`
// modulo `256.0` produces zero seams or camera-panning swim.
fn vc_smooth_noise3(world_pos: vec3<f32>, cell_m: f32, period: u32, seed: u32) -> f32 {
    let q = world_pos / cell_m;
    let q_floor = floor(q);
    let f = clamp(q - q_floor, vec3<f32>(0.0), vec3<f32>(1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let p_i = i32(period);
    let m = vec3<i32>(q_floor) % vec3<i32>(p_i);
    let i0 = vec3<u32>(select(m, m + vec3<i32>(p_i), m < vec3<i32>(0)));
    let i1 = (i0 + vec3<u32>(1u)) % vec3<u32>(period);

    let c000 = vc_lattice_hash(vec3<u32>(i0.x, i0.y, i0.z), seed);
    let c100 = vc_lattice_hash(vec3<u32>(i1.x, i0.y, i0.z), seed);
    let c010 = vc_lattice_hash(vec3<u32>(i0.x, i1.y, i0.z), seed);
    let c110 = vc_lattice_hash(vec3<u32>(i1.x, i1.y, i0.z), seed);
    let c001 = vc_lattice_hash(vec3<u32>(i0.x, i0.y, i1.z), seed);
    let c101 = vc_lattice_hash(vec3<u32>(i1.x, i0.y, i1.z), seed);
    let c011 = vc_lattice_hash(vec3<u32>(i0.x, i1.y, i1.z), seed);
    let c111 = vc_lattice_hash(vec3<u32>(i1.x, i1.y, i1.z), seed);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

const VC_TAU_256: f32 = 0.024543693;

// Painterly Cube World-style linear-RGB vertex tint around `vec3(1.0)`, clamped to `[0.76, 1.24]`:
// combines broad `30-64 m` macro-scale warm-crest to cool-emerald/slate sweeps, smooth elevation
// warmth, top-vs-underside sunlight bounce, and optional tree-crown rise (zero short-range jitter).
fn vc_gradient_tint(world_pos: vec3<f32>, normal_z: f32, detail_weight: f32, crown_xi: f32) -> vec3<f32> {
    let p_xy = world_pos.xy - 256.0 * floor(world_pos.xy / 256.0);
    let n_macro_a = vc_smooth_noise3(world_pos, 32.0, 8u, 0x6B8B4567u) * 2.0 - 1.0;
    let n_macro_b = vc_smooth_noise3(world_pos, 64.0, 4u, 0x327B23C6u) * 2.0 - 1.0;
    let wave_a = sin((p_xy.x * 7.0 + p_xy.y * 5.0) * VC_TAU_256 + world_pos.z * 0.14 + 1.5 * n_macro_a);
    let wave_b = cos((-p_xy.x * 4.0 + p_xy.y * 7.0) * VC_TAU_256 + world_pos.z * 0.10 + 1.3 * n_macro_b);
    let warm_sweep = clamp(0.68 * wave_a + 0.50 * n_macro_a, -1.0, 1.0);
    let cool_emerald = clamp(0.62 * wave_b + 0.45 * n_macro_b, -1.0, 1.0);
    let elev = world_pos.z / (16.0 + abs(world_pos.z));
    let top_sun = max(normal_z, 0.0);
    let under_cool = max(-normal_z, 0.0);

    let tint = vec3<f32>(1.0)
        + warm_sweep * vec3<f32>(0.115, 0.075, -0.095)
        + cool_emerald * vec3<f32>(-0.055, 0.055, 0.045)
        + (n_macro_a * detail_weight) * vec3<f32>(0.015, 0.018, 0.010)
        + elev * vec3<f32>(0.075, 0.040, -0.035)
        + top_sun * vec3<f32>(0.055, 0.045, -0.025)
        + under_cool * vec3<f32>(-0.065, -0.025, 0.045)
        + crown_xi * vec3<f32>(0.085, 0.105, -0.030);
    return clamp(tint, vec3<f32>(0.76), vec3<f32>(1.24));
}
