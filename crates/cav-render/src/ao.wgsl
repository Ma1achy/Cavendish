// Cavendish S21 / TASK-S21-01: baked ambient occlusion in the world's quads. Appended to
// `world_render.wgsl` (it reads `w` and `MeshOut`'s `ao`); the rule and the byte are
// `crates/cav-render/src/ao.rs`, which holds the CPU twins (`flips_diagonal`, `interpolated`, `factor`).
//
// A quad's AO byte (bits 8..15 of its word 1) holds four occlusions, 0 open to 3 deepest, two bits
// each, in the order `corner = cu + 2 * cv`. A mesh made without AO has the byte 0 (open), and in a
// look without the layer (`w.look.x == 0`) the byte is not read at all.

// The AO byte of a quad's second word.
fn ao_byte(word_y: u32) -> u32 {
    return (word_y >> 8u) & 255u;
}

// Whether the quad is cut along the diagonal from corner (1, 0) to (0, 1): the odd corner lies on
// the shared edge (`ao::flips_diagonal`: `o00 + o11 < o01 + o10`).
fn ao_flips(byte: u32) -> bool {
    let o = vec4<u32>(byte & 3u, (byte >> 2u) & 3u, (byte >> 4u) & 3u, (byte >> 6u) & 3u);
    return o.x + o.w < o.y + o.z;
}

// The occlusion at corner `c` (`cu`, `cv`) of the quad with this byte.
fn ao_corner(byte: u32, c: vec2<u32>) -> f32 {
    return f32((byte >> (2u * (c.x + 2u * c.y))) & 3u);
}

// The factor the ambient light is scaled by where the interpolated occlusion is `occlusion`
// (`ao::factor`): 1 with the layer off.
fn ao_factor(occlusion: f32) -> f32 {
    return 1.0 - w.look.x * occlusion / 3.0;
}

// `shade` with the ambient term (the 0.38) scaled by the occlusion, in a look that has the layer
// (`w.look.x > 0`); else `shade`, expression for expression (the data look's bytes).
fn shade_ao(base: vec3<f32>, normal: vec3<f32>, occlusion: f32) -> vec3<f32> {
    if w.look.x > 0.0 && w.params.z > 0.5 {
        let f = ao_factor(clamp(occlusion, 0.0, 3.0));
        if w.daylight[0].x > 0.5 {
            return base * daylight_light(normal, f);
        }
        return base * (0.38 * f + 0.62 * key_light(normal));
    }
    return shade(base, normal);
}
