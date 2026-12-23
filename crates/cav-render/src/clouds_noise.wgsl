// Cavendish S21 / Opt Wave 8G: core-WebGPU compute generator for the tileable 3-D
// Schneider-Vos (2015) Perlin-Worley shape (`128^3`, `Rgba8Unorm`) and Worley erosion (`32^3`,
// `Rgba8Unorm`) cloud noise textures (`cav-core/src/clouds.rs`).
//
// Uses exact 64-bit SplitMix64 (`vec2<u32>` lo/hi) matching `cav_core::cadence::keyed` and
// `workgroup` shared memory so every octave's 3x3x3 Worley cell neighborhood or 2x2x2 Perlin
// gradient cube is evaluated once per workgroup rather than per voxel.

const GOLDEN: vec2<u32> = vec2<u32>(0x7f4a7c15u, 0x9e3779b9u);
const MIX_M1: vec2<u32> = vec2<u32>(0x1ce4e5b9u, 0xbf58476du);
const MIX_M2: vec2<u32> = vec2<u32>(0x133111ebu, 0x94d049bbu);
const CLOUD_SEED: vec2<u32> = vec2<u32>(2015u, 0u);
const STREAM_CLOUD_NOISE: u32 = 49u;
const INV_2_24: f32 = 1.0 / 16777216.0;

@group(0) @binding(0) var out_shape: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var out_erosion: texture_storage_3d<rgba8unorm, write>;

var<workgroup> wg_pts: array<vec3<f32>, 27>;
var<workgroup> wg_grads: array<vec3<f32>, 8>;

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn xor64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x ^ b.x, a.y ^ b.y);
}

fn shr64(a: vec2<u32>, k: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> k) | (a.y << (32u - k)), a.y >> k);
}

fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xffffu;
    let a1 = a.x >> 16u;
    let a2 = a.y & 0xffffu;
    let a3 = a.y >> 16u;
    let b0 = b.x & 0xffffu;
    let b1 = b.x >> 16u;
    let b2 = b.y & 0xffffu;
    let b3 = b.y >> 16u;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let lo0 = p00 + (p01 << 16u);
    let c0 = select(0u, 1u, lo0 < p00);
    let lo = lo0 + (p10 << 16u);
    let c1 = select(0u, 1u, lo < lo0);
    let hi = (p01 >> 16u) + (p10 >> 16u) + c0 + c1
        + (a0 * b2) + (a1 * b1) + (a2 * b0)
        + ((a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) << 16u);
    return vec2<u32>(lo, hi);
}

fn mix64(z_in: vec2<u32>) -> vec2<u32> {
    var z = mul64(xor64(z_in, shr64(z_in, 30u)), MIX_M1);
    z = mul64(xor64(z, shr64(z, 27u)), MIX_M2);
    return xor64(z, shr64(z, 31u));
}

fn keyed64(seed: vec2<u32>, stream: u32, tower: u32, shot: u32) -> vec2<u32> {
    var w = mix64(add64(seed, GOLDEN));
    w = mix64(add64(xor64(w, vec2<u32>(stream, 0u)), GOLDEN));
    w = mix64(add64(xor64(w, vec2<u32>(tower, 0u)), GOLDEN));
    return mix64(add64(xor64(w, vec2<u32>(shot, 0u)), GOLDEN));
}

fn unit_f32(seed: vec2<u32>, stream: u32, tower: u32, shot: u32) -> f32 {
    let w = keyed64(seed, stream, tower, shot);
    return f32(w.y >> 8u) * INV_2_24;
}

fn perlin_grad(idx: u32) -> vec3<f32> {
    switch idx {
        case 0u: { return vec3<f32>(1.0, 1.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 1.0, 0.0); }
        case 2u: { return vec3<f32>(1.0, -1.0, 0.0); }
        case 3u: { return vec3<f32>(-1.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(1.0, 0.0, 1.0); }
        case 5u: { return vec3<f32>(-1.0, 0.0, 1.0); }
        case 6u: { return vec3<f32>(1.0, 0.0, -1.0); }
        case 7u: { return vec3<f32>(-1.0, 0.0, -1.0); }
        case 8u: { return vec3<f32>(0.0, 1.0, 1.0); }
        case 9u: { return vec3<f32>(0.0, -1.0, 1.0); }
        case 10u: { return vec3<f32>(0.0, 1.0, -1.0); }
        default: { return vec3<f32>(0.0, -1.0, -1.0); }
    }
}

fn perlin_fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn worley_octave(
    gid: vec3<u32>,
    wg_id: vec3<u32>,
    local_idx: u32,
    wg_stride: u32,
    side: u32,
    wg_cells_per_period: u32,
    period: u32,
    stream: u32,
) -> f32 {
    let c_base = wg_id / (wg_cells_per_period / period);
    for (var k: u32 = local_idx; k < 27u; k = k + wg_stride) {
        let dx_i = k % 3u;
        let dy_i = (k / 3u) % 3u;
        let dz_i = k / 9u;
        let nx = (c_base.x + period + dx_i - 1u) % period;
        let ny = (c_base.y + period + dy_i - 1u) % period;
        let nz = (c_base.z + period + dz_i - 1u) % period;
        let cell_id = (nz * period + ny) * period + nx;
        wg_pts[k] = vec3<f32>(
            unit_f32(CLOUD_SEED, stream, cell_id, 0u),
            unit_f32(CLOUD_SEED, stream, cell_id, 1u),
            unit_f32(CLOUD_SEED, stream, cell_id, 2u),
        );
    }
    workgroupBarrier();

    let scale = f32(period) / f32(side);
    let fpos = (vec3<f32>(gid) + vec3<f32>(0.5)) * scale - vec3<f32>(c_base);
    var min_d2: f32 = 4.0;
    for (var dz_i: u32 = 0u; dz_i < 3u; dz_i = dz_i + 1u) {
        let min_dz = select(select(1.0 - fpos.z, 0.0, dz_i == 1u), fpos.z, dz_i == 0u);
        let min_dz2 = min_dz * min_dz;
        if min_dz2 >= min_d2 {
            continue;
        }
        let oz = f32(dz_i) - 1.0 - fpos.z;
        for (var dy_i: u32 = 0u; dy_i < 3u; dy_i = dy_i + 1u) {
            let min_dy = select(select(1.0 - fpos.y, 0.0, dy_i == 1u), fpos.y, dy_i == 0u);
            if min_dy * min_dy + min_dz2 >= min_d2 {
                continue;
            }
            let oy = f32(dy_i) - 1.0 - fpos.y;
            let base_k = dz_i * 9u + dy_i * 3u;
            for (var dx_i: u32 = 0u; dx_i < 3u; dx_i = dx_i + 1u) {
                let ox = f32(dx_i) - 1.0 - fpos.x;
                let v = wg_pts[base_k + dx_i] + vec3<f32>(ox, oy, oz);
                let d2 = dot(v, v);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
    }
    workgroupBarrier();
    return clamp(1.0 - sqrt(min_d2), 0.0, 1.0);
}

fn perlin_octave_128(
    gid: vec3<u32>,
    wg_id: vec3<u32>,
    local_idx: u32,
    period: u32,
    stream: u32,
) -> f32 {
    let c0 = wg_id / (32u / period);
    if local_idx < 8u {
        let cx = (c0.x + (local_idx & 1u)) % period;
        let cy = (c0.y + ((local_idx >> 1u) & 1u)) % period;
        let cz = (c0.z + ((local_idx >> 2u) & 1u)) % period;
        let cell_id = (cz * period + cy) * period + cx;
        let w = keyed64(CLOUD_SEED, stream, cell_id, 0u);
        let grad_idx = min(((w.y >> 8u) * 12u) >> 24u, 11u);
        wg_grads[local_idx] = perlin_grad(grad_idx);
    }
    workgroupBarrier();

    let scale = f32(period) / 128.0;
    let f = (vec3<f32>(gid) + vec3<f32>(0.5)) * scale - vec3<f32>(c0);
    let wx = perlin_fade(f.x);
    let wy = perlin_fade(f.y);
    let wz = perlin_fade(f.z);

    let c000 = dot(wg_grads[0u], vec3<f32>(f.x, f.y, f.z));
    let c100 = dot(wg_grads[1u], vec3<f32>(f.x - 1.0, f.y, f.z));
    let c010 = dot(wg_grads[2u], vec3<f32>(f.x, f.y - 1.0, f.z));
    let c110 = dot(wg_grads[3u], vec3<f32>(f.x - 1.0, f.y - 1.0, f.z));
    let c001 = dot(wg_grads[4u], vec3<f32>(f.x, f.y, f.z - 1.0));
    let c101 = dot(wg_grads[5u], vec3<f32>(f.x - 1.0, f.y, f.z - 1.0));
    let c011 = dot(wg_grads[6u], vec3<f32>(f.x, f.y - 1.0, f.z - 1.0));
    let c111 = dot(wg_grads[7u], vec3<f32>(f.x - 1.0, f.y - 1.0, f.z - 1.0));

    let x00 = c000 + (c100 - c000) * wx;
    let x10 = c010 + (c110 - c010) * wx;
    let x01 = c001 + (c101 - c001) * wx;
    let x11 = c011 + (c111 - c011) * wx;
    let y0_v = x00 + (x10 - x00) * wy;
    let y1_v = x01 + (x11 - x01) * wy;
    let val = y0_v + (y1_v - y0_v) * wz;
    workgroupBarrier();
    return clamp(0.5 + 0.5 * val, 0.0, 1.0);
}

@compute @workgroup_size(4, 4, 4)
fn cs_cloud_shape_noise(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let p4 = perlin_octave_128(gid, wg_id, local_idx, 4u, STREAM_CLOUD_NOISE);
    let p8 = perlin_octave_128(gid, wg_id, local_idx, 8u, STREAM_CLOUD_NOISE + 1u);
    let w4 = worley_octave(gid, wg_id, local_idx, 64u, 128u, 32u, 4u, STREAM_CLOUD_NOISE + 2u);
    let w8 = worley_octave(gid, wg_id, local_idx, 64u, 128u, 32u, 8u, STREAM_CLOUD_NOISE + 3u);
    let w16 = worley_octave(gid, wg_id, local_idx, 64u, 128u, 32u, 16u, STREAM_CLOUD_NOISE + 4u);
    let w32 = worley_octave(gid, wg_id, local_idx, 64u, 128u, 32u, 32u, STREAM_CLOUD_NOISE + 5u);

    let perlin_fbm = clamp(0.65 * p4 + 0.35 * p8, 0.0, 1.0);
    let worley_base = clamp(0.625 * w4 + 0.25 * w8 + 0.125 * w16, 0.0, 1.0);
    let pw = clamp(mix(worley_base * 0.65, 1.0, perlin_fbm), 0.0, 1.0);
    textureStore(out_shape, vec3<i32>(gid), vec4<f32>(pw, w8, w16, w32));
}

@compute @workgroup_size(2, 2, 2)
fn cs_cloud_erosion_noise(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let w4 = worley_octave(gid, wg_id, local_idx, 8u, 32u, 16u, 4u, STREAM_CLOUD_NOISE + 8u);
    let w8 = worley_octave(gid, wg_id, local_idx, 8u, 32u, 16u, 8u, STREAM_CLOUD_NOISE + 9u);
    let w16 = worley_octave(gid, wg_id, local_idx, 8u, 32u, 16u, 16u, STREAM_CLOUD_NOISE + 10u);
    textureStore(out_erosion, vec3<i32>(gid), vec4<f32>(w4, w8, w16, 1.0));
}
