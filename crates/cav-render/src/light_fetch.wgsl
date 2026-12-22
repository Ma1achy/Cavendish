// Cavendish S21 (TASK-S21-10): reading the light volume. Included in the world's render module
// (`world::render_source`). The Rust twin is `light_volume::Fetch` (the same steps, held to the
// stored cells by `light_volume`'s tests and to this code by `gpu_light`).
//
// The volume is three levels (cells of 2, 4 and 8 voxels) of 64³ cells, each a 3D texture of the
// six axis faces stacked along z (face `f`'s cell `(x, y, z)` is the texel `(x, y, 64 f + z)`),
// stored **toroidally**: cell `i` is at texel `i mod 64`, so a camera step rewrites one slab. A
// hardware filter cannot wrap a volume, so the fetch is eight `textureLoad`s and a trilinear mix
// made here. A texel's alpha is 1 where the cell is solid: its weight is taken out and the rest
// renormalised (the dilated fill: a solid cell borrows what its air neighbours hold), and a
// footprint with no air in it falls back to the plain mix.

struct LightFetch {
    // x: 1 when the light is read; y: for a control, 1 to switch level at the ramp's start instead
    // of blending (the hard switch of T6b).
    on: vec4<u32>,
    // Each level's resident box: its first cell.
    lo: array<vec4<i32>, 3>,
    // The view's target in each level's cells, the whole part (xyz) ...
    base: array<vec4<i32>, 3>,
    // ... its fraction (xyz) and the level's cell side, metres (w).
    frac: array<vec4<f32>, 3>,
};

@group(1) @binding(0) var<uniform> light: LightFetch;
@group(1) @binding(1) var light_0: texture_3d<f32>;
@group(1) @binding(2) var light_1: texture_3d<f32>;
@group(1) @binding(3) var light_2: texture_3d<f32>;

// A level's blend runs from `RAMP_START` to `RAMP_END` cells (the larger of the three axes) from its
// box's centre: the outer eighth of the 30 cells whose eight-tap footprint is surely resident.
const RAMP_START: f32 = 26.25;
const RAMP_END: f32 = 30.0;

fn light_texel(level: u32, t: vec3<i32>) -> vec4<f32> {
    if level == 0u {
        return textureLoad(light_0, t, 0);
    }
    if level == 1u {
        return textureLoad(light_1, t, 0);
    }
    return textureLoad(light_2, t, 0);
}

// The irradiance of lobe face `face` (0 to 5: +x, −x, +y, −y, +z, −z) at the point `pos` (metres
// from the view's target) in one level, trilinear over the eight cells around it.
fn light_level(level: u32, pos: vec3<f32>, face: u32) -> vec3<f32> {
    let cell = light.frac[level].w;
    let at = light.frac[level].xyz + pos / cell - vec3<f32>(0.5);
    let f = floor(at);
    let t = at - f;
    let c0 = light.base[level].xyz + vec3<i32>(f);
    var masked = vec3<f32>(0.0);
    var plain = vec3<f32>(0.0);
    var kept = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let o = vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
        let w3 = mix(vec3<f32>(1.0) - t, t, vec3<f32>(o));
        let w = w3.x * w3.y * w3.z;
        let m = (c0 + o) & vec3<i32>(63);
        let v = light_texel(level, vec3<i32>(m.x, m.y, i32(face) * 64 + m.z));
        plain = plain + w * v.rgb;
        if v.a < 0.5 {
            masked = masked + w * v.rgb;
            kept = kept + w;
        }
    }
    return select(plain, masked / kept, kept > 1.0e-4);
}

// Shared 3-lobe fetch for `light_irradiance_3`: computes trilinear coordinates, weights, and
// toroidal indices once across up to 3 active axis lobes (`weights > 1e-4`).
fn light_level_3(level: u32, pos: vec3<f32>, lobes: vec3<u32>, weights: vec3<f32>) -> vec3<f32> {
    let cell = light.frac[level].w;
    let at = light.frac[level].xyz + pos / cell - vec3<f32>(0.5);
    let f = floor(at);
    let t = at - f;
    let c0 = light.base[level].xyz + vec3<i32>(f);
    let use_x = weights.x > 1.0e-4;
    let use_y = weights.y > 1.0e-4;
    let use_z = weights.z > 1.0e-4;
    var masked_x = vec3<f32>(0.0);
    var masked_y = vec3<f32>(0.0);
    var masked_z = vec3<f32>(0.0);
    var plain_x = vec3<f32>(0.0);
    var plain_y = vec3<f32>(0.0);
    var plain_z = vec3<f32>(0.0);
    var kept = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let o = vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
        let w3 = mix(vec3<f32>(1.0) - t, t, vec3<f32>(o));
        let w = w3.x * w3.y * w3.z;
        let m = (c0 + o) & vec3<i32>(63);
        var air_known = false;
        var is_air = false;
        if use_x {
            let v = light_texel(level, vec3<i32>(m.x, m.y, i32(lobes.x) * 64 + m.z));
            plain_x = plain_x + w * v.rgb;
            is_air = v.a < 0.5;
            air_known = true;
            if is_air {
                masked_x = masked_x + w * v.rgb;
            }
        }
        if use_y {
            let v = light_texel(level, vec3<i32>(m.x, m.y, i32(lobes.y) * 64 + m.z));
            plain_y = plain_y + w * v.rgb;
            if !air_known {
                is_air = v.a < 0.5;
                air_known = true;
            }
            if is_air {
                masked_y = masked_y + w * v.rgb;
            }
        }
        if use_z {
            let v = light_texel(level, vec3<i32>(m.x, m.y, i32(lobes.z) * 64 + m.z));
            plain_z = plain_z + w * v.rgb;
            if !air_known {
                is_air = v.a < 0.5;
                air_known = true;
            }
            if is_air {
                masked_z = masked_z + w * v.rgb;
            }
        }
        if is_air {
            kept = kept + w;
        }
    }
    let inv_kept = 1.0 / max(kept, 1.0e-4);
    var out = vec3<f32>(0.0);
    if use_x {
        out = out + weights.x * select(plain_x, masked_x * inv_kept, kept > 1.0e-4);
    }
    if use_y {
        out = out + weights.y * select(plain_y, masked_y * inv_kept, kept > 1.0e-4);
    }
    if use_z {
        out = out + weights.z * select(plain_z, masked_z * inv_kept, kept > 1.0e-4);
    }
    return out;
}

// Isotropic RGB flood-fill fetch (`light.on.x == 2u`, TASK-S21-14 Rung 2): raw diluted sample from
// `light_0` (`64 x 64 x 64`, 1 layer) without outer-box fade (used by `haze.wgsl`, which applies
// its own clip fade once).
fn light_flood_raw(pos: vec3<f32>) -> vec3<f32> {
    let cell = light.frac[0].w;
    if cell <= 0.0 {
        return vec3<f32>(0.0);
    }
    let at = light.frac[0].xyz + pos / cell - vec3<f32>(0.5);
    let f = floor(at);
    let t = at - f;
    let c0 = light.base[0].xyz + vec3<i32>(f);
    var masked = vec3<f32>(0.0);
    var plain = vec3<f32>(0.0);
    var kept = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let o = vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
        let w3 = mix(vec3<f32>(1.0) - t, t, vec3<f32>(o));
        let w = w3.x * w3.y * w3.z;
        let m = (c0 + o) & vec3<i32>(63);
        let v = textureLoad(light_0, m, 0);
        plain = plain + w * v.rgb;
        if v.a < 0.5 {
            masked = masked + w * v.rgb;
            kept = kept + w;
        }
    }
    return select(plain, masked / kept, kept > 1.0e-4);
}

// Isotropic RGB flood-fill fetch (`light.on.x == 2u`, TASK-S21-14 Rung 2) with outer-box edge fade.
fn light_flood_irradiance(pos: vec3<f32>) -> vec3<f32> {
    let cell = light.frac[0].w;
    if cell <= 0.0 {
        return vec3<f32>(0.0);
    }
    let centre = light.lo[0].xyz + vec3<i32>(32);
    let rel = vec3<f32>(light.base[0].xyz - centre) + light.frac[0].xyz + pos / cell;
    let q = max(abs(rel.x), max(abs(rel.y), abs(rel.z)));
    let fade = 1.0 - smoothstep(RAMP_START, RAMP_END, q);
    if fade <= 0.0 {
        return vec3<f32>(0.0);
    }
    return light_flood_raw(pos) * fade;
}

// The irradiance at `pos` (metres from the view's target) on a surface facing `normal` (an axis
// normal, outward) whose lobe face is `face`, linear RGB, in the unit of the materials' glow
// radiance (`pi` for a white diffuse surface lit by a hemisphere of radiance 1): the levels read
// at the point moved half a cell along the normal and blended over each level's outer eighth.
fn light_irradiance(pos: vec3<f32>, normal: vec3<f32>, face: u32) -> vec3<f32> {
    if light.on.x == 2u {
        let cell = light.frac[0].w;
        return light_flood_irradiance(pos + normal * (0.5 * cell));
    }
    var result = vec3<f32>(0.0);
    var share = 1.0;
    for (var k = 0u; k < 3u; k++) {
        let cell = light.frac[k].w;
        let p = pos + normal * (0.5 * cell);
        let centre = light.lo[k].xyz + vec3<i32>(32);
        let rel = vec3<f32>(light.base[k].xyz - centre) + light.frac[k].xyz + p / cell;
        let q = max(abs(rel.x), max(abs(rel.y), abs(rel.z)));
        var t = clamp((q - RAMP_START) / (RAMP_END - RAMP_START), 0.0, 1.0);
        if light.on.y == 1u {
            t = select(0.0, 1.0, q >= RAMP_START);
        }
        let mine = share * (1.0 - t);
        if mine > 0.0 {
            result = result + mine * light_level(k, p, face);
        }
        share = share * t;
        if share <= 0.0 {
            break;
        }
    }
    return result;
}

// Weighted 3-lobe irradiance sharing clipmap level selection, offset, and trilinear weights.
fn light_irradiance_3(pos: vec3<f32>, normal: vec3<f32>, lobes: vec3<u32>, weights: vec3<f32>) -> vec3<f32> {
    let active_w = select(0.0, weights.x, weights.x > 1.0e-4)
        + select(0.0, weights.y, weights.y > 1.0e-4)
        + select(0.0, weights.z, weights.z > 1.0e-4);
    if active_w <= 0.0 {
        return vec3<f32>(0.0);
    }
    if light.on.x == 2u {
        let cell = light.frac[0].w;
        return light_flood_irradiance(pos + normal * (0.5 * cell)) * active_w;
    }
    var result = vec3<f32>(0.0);
    var share = 1.0;
    for (var k = 0u; k < 3u; k++) {
        let cell = light.frac[k].w;
        let p = pos + normal * (0.5 * cell);
        let centre = light.lo[k].xyz + vec3<i32>(32);
        let rel = vec3<f32>(light.base[k].xyz - centre) + light.frac[k].xyz + p / cell;
        let q = max(abs(rel.x), max(abs(rel.y), abs(rel.z)));
        var t = clamp((q - RAMP_START) / (RAMP_END - RAMP_START), 0.0, 1.0);
        if light.on.y == 1u {
            t = select(0.0, 1.0, q >= RAMP_START);
        }
        let mine = share * (1.0 - t);
        if mine > 0.0 {
            result = result + mine * light_level_3(k, p, lobes, weights);
        }
        share = share * t;
        if share <= 0.0 {
            break;
        }
    }
    return result;
}
