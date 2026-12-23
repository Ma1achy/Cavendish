// Cavendish S21 / TASK-S21-19: dual-filter `Rgba16Float` bloom pyramid
// (`docs/research/bloom-and-post.md` §§2, 6; `docs/research/bloom-and-post/bloom_filters.py`).
//
// Entry points:
//   1. `vs_bloom`: fullscreen clip-space triangle (`ndc_z = 0.0`).
//   2. `fs_bloom_down`: 13-tap energy-conserving Jimenez downsample (`36` `textureLoad`s forming the
//      13 overlapping `2x2` taps at exact `2.0`-texel stride). On the >99% strictly interior region
//      (with zero threshold and non-clamp addressing), executes a branchless `textureLoad` fast
//      path; on the 2-texel border and `ClampToEdge` / `HardThreshold1` controls, guards borders
//      with zero outside so border emitters never gain energy and exact `f32` parity is preserved.
//   3. `fs_bloom_up`: 9-tap `3x3` tent (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`) upsample (`16`
//      `textureLoad`s in `f32`, branchless on the interior, border-guarded at edges / `ClampToEdge`),
//      combined with `a_k * M_k` in `f32` inside the fragment shader and pre-rounded to IEEE-754
//      binary16 round-to-nearest-even (`bloom_f16_rne3`) before writing to `Rgba16Float` with
//      `blend: None` (eliminating hardware ROP round-toward-zero truncation bias on D3D12/Vulkan).

struct BloomPassUniform {
    // x: `src_scale` (`1.0` in `fs_bloom_down`; `a_{L-1}` on coarsest `fs_bloom_up`, `1.0` after),
    // y: in `fs_bloom_down`, `1.0` on the first downsample level (`k == 0`), `0.0` on deeper levels;
    //    in `fs_bloom_up`, `dst_weight` (`a_k` for `M_k`, `0.0` on full-res `Rgba32Float` output),
    // z: test control mode:
    //      0.0 = physical energy-conserving zero-outside chain (`BloomControl::None` / `UnnormalisedAdditive`),
    //      1.0 = clamp-to-edge texel addressing (`BloomControl::ClampToEdge`),
    //      2.0 = Karis `1 / (1 + luma)` first-level weighted average (`BloomControl::KarisFirstLevel`),
    //      3.0 = hard radiance threshold `max(c - thr, 0)` on level 0 (`BloomControl::HardThreshold1`),
    // w: in `fs_bloom_down`, hard threshold value (`1.0` for `HardThreshold1`, `0.0` otherwise);
    //    in `fs_bloom_up`, `1.0` when writing `Rgba16Float` (`bloom_f16_rne3`), `0.0` for `f32` output.
    params: vec4<f32>,
};

@group(0) @binding(0) var bloom_src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> bloom_pass: BloomPassUniform;
@group(0) @binding(2) var bloom_curr: texture_2d<f32>;

@vertex
fn vs_bloom(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn bloom_luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

// Rounds non-negative `f32` `x` to an exact IEEE-754 binary16 value (round-to-nearest-even,
// subnormal spacing `2^-24`, clamped at `65504.0`) widened back to `f32`. Because the returned `f32`
// already has zero in its low 13 mantissa bits, hardware ROP `f32 -> Rgba16Float` round-toward-zero
// conversion stores the exact RNE binary16 bit pattern on every GPU.
fn bloom_f16_rne(x: f32) -> f32 {
    let a = max(x, 0.0);
    let bits = bitcast<u32>(a);
    if bits < 0x38800000u {
        let q = bitcast<u32>(a + 0.5) - 0x3f000000u;
        return f32(q) * (1.0 / 16777216.0);
    }
    if bits >= 0x477fe000u {
        return 65504.0;
    }
    let odd = (bits >> 13u) & 1u;
    let rounded = (bits + (0x0fffu + odd)) & 0xffffe000u;
    return bitcast<f32>(rounded);
}

fn bloom_f16_rne3(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(bloom_f16_rne(c.r), bloom_f16_rne(c.g), bloom_f16_rne(c.b));
}

fn bloom_load(x: i32, y: i32, dims: vec2<i32>, clamp_edge: bool, thr: f32) -> vec3<f32> {
    var tx = x;
    var ty = y;
    if clamp_edge {
        tx = clamp(tx, 0, dims.x - 1);
        ty = clamp(ty, 0, dims.y - 1);
    } else if tx < 0 || ty < 0 || tx >= dims.x || ty >= dims.y {
        return vec3<f32>(0.0);
    }
    var c = max(textureLoad(bloom_src, vec2<i32>(tx, ty), 0).rgb, vec3<f32>(0.0));
    if thr > 0.0 {
        c = max(c - vec3<f32>(thr), vec3<f32>(0.0));
    }
    return c;
}

fn bloom_load_interior(x: i32, y: i32) -> vec3<f32> {
    return max(textureLoad(bloom_src, vec2<i32>(x, y), 0).rgb, vec3<f32>(0.0));
}

fn box2x2(c00: vec3<f32>, c10: vec3<f32>, c01: vec3<f32>, c11: vec3<f32>) -> vec3<f32> {
    return c00 * 0.25 + c10 * 0.25 + c01 * 0.25 + c11 * 0.25;
}

@fragment
fn fs_bloom_down(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let dims = vec2<i32>(textureDimensions(bloom_src));
    let control = bloom_pass.params.z;
    let is_first = bloom_pass.params.y > 0.5;
    let clamp_edge = (control > 0.5) && (control < 1.5);
    let use_karis = is_first && (control > 1.5) && (control < 2.5);
    var thr = 0.0;
    if is_first && (control > 2.5) {
        thr = bloom_pass.params.w;
    }

    // `u = 2 * coord.x + 1`, `v = 2 * coord.y + 1`: all 13 bilinear taps at `dx, dy in {-2..2}`
    // read from the `6 x 6` source block `[2 * coord - 2 ..= 2 * coord + 3]`.
    let bx = coord.x * 2 - 2;
    let by = coord.y * 2 - 2;
    let interior =
        (bx >= 0) && (by >= 0) && ((bx + 5) < dims.x) && ((by + 5) < dims.y) && !clamp_edge && (thr == 0.0);

    var p00: vec3<f32>; var p10: vec3<f32>; var p20: vec3<f32>;
    var p30: vec3<f32>; var p40: vec3<f32>; var p50: vec3<f32>;
    var p01: vec3<f32>; var p11: vec3<f32>; var p21: vec3<f32>;
    var p31: vec3<f32>; var p41: vec3<f32>; var p51: vec3<f32>;
    var p02: vec3<f32>; var p12: vec3<f32>; var p22: vec3<f32>;
    var p32: vec3<f32>; var p42: vec3<f32>; var p52: vec3<f32>;
    var p03: vec3<f32>; var p13: vec3<f32>; var p23: vec3<f32>;
    var p33: vec3<f32>; var p43: vec3<f32>; var p53: vec3<f32>;
    var p04: vec3<f32>; var p14: vec3<f32>; var p24: vec3<f32>;
    var p34: vec3<f32>; var p44: vec3<f32>; var p54: vec3<f32>;
    var p05: vec3<f32>; var p15: vec3<f32>; var p25: vec3<f32>;
    var p35: vec3<f32>; var p45: vec3<f32>; var p55: vec3<f32>;

    if interior {
        p00 = bloom_load_interior(bx + 0, by + 0); p10 = bloom_load_interior(bx + 1, by + 0);
        p20 = bloom_load_interior(bx + 2, by + 0); p30 = bloom_load_interior(bx + 3, by + 0);
        p40 = bloom_load_interior(bx + 4, by + 0); p50 = bloom_load_interior(bx + 5, by + 0);

        p01 = bloom_load_interior(bx + 0, by + 1); p11 = bloom_load_interior(bx + 1, by + 1);
        p21 = bloom_load_interior(bx + 2, by + 1); p31 = bloom_load_interior(bx + 3, by + 1);
        p41 = bloom_load_interior(bx + 4, by + 1); p51 = bloom_load_interior(bx + 5, by + 1);

        p02 = bloom_load_interior(bx + 0, by + 2); p12 = bloom_load_interior(bx + 1, by + 2);
        p22 = bloom_load_interior(bx + 2, by + 2); p32 = bloom_load_interior(bx + 3, by + 2);
        p42 = bloom_load_interior(bx + 4, by + 2); p52 = bloom_load_interior(bx + 5, by + 2);

        p03 = bloom_load_interior(bx + 0, by + 3); p13 = bloom_load_interior(bx + 1, by + 3);
        p23 = bloom_load_interior(bx + 2, by + 3); p33 = bloom_load_interior(bx + 3, by + 3);
        p43 = bloom_load_interior(bx + 4, by + 3); p53 = bloom_load_interior(bx + 5, by + 3);

        p04 = bloom_load_interior(bx + 0, by + 4); p14 = bloom_load_interior(bx + 1, by + 4);
        p24 = bloom_load_interior(bx + 2, by + 4); p34 = bloom_load_interior(bx + 3, by + 4);
        p44 = bloom_load_interior(bx + 4, by + 4); p54 = bloom_load_interior(bx + 5, by + 4);

        p05 = bloom_load_interior(bx + 0, by + 5); p15 = bloom_load_interior(bx + 1, by + 5);
        p25 = bloom_load_interior(bx + 2, by + 5); p35 = bloom_load_interior(bx + 3, by + 5);
        p45 = bloom_load_interior(bx + 4, by + 5); p55 = bloom_load_interior(bx + 5, by + 5);
    } else {
        p00 = bloom_load(bx + 0, by + 0, dims, clamp_edge, thr);
        p10 = bloom_load(bx + 1, by + 0, dims, clamp_edge, thr);
        p20 = bloom_load(bx + 2, by + 0, dims, clamp_edge, thr);
        p30 = bloom_load(bx + 3, by + 0, dims, clamp_edge, thr);
        p40 = bloom_load(bx + 4, by + 0, dims, clamp_edge, thr);
        p50 = bloom_load(bx + 5, by + 0, dims, clamp_edge, thr);

        p01 = bloom_load(bx + 0, by + 1, dims, clamp_edge, thr);
        p11 = bloom_load(bx + 1, by + 1, dims, clamp_edge, thr);
        p21 = bloom_load(bx + 2, by + 1, dims, clamp_edge, thr);
        p31 = bloom_load(bx + 3, by + 1, dims, clamp_edge, thr);
        p41 = bloom_load(bx + 4, by + 1, dims, clamp_edge, thr);
        p51 = bloom_load(bx + 5, by + 1, dims, clamp_edge, thr);

        p02 = bloom_load(bx + 0, by + 2, dims, clamp_edge, thr);
        p12 = bloom_load(bx + 1, by + 2, dims, clamp_edge, thr);
        p22 = bloom_load(bx + 2, by + 2, dims, clamp_edge, thr);
        p32 = bloom_load(bx + 3, by + 2, dims, clamp_edge, thr);
        p42 = bloom_load(bx + 4, by + 2, dims, clamp_edge, thr);
        p52 = bloom_load(bx + 5, by + 2, dims, clamp_edge, thr);

        p03 = bloom_load(bx + 0, by + 3, dims, clamp_edge, thr);
        p13 = bloom_load(bx + 1, by + 3, dims, clamp_edge, thr);
        p23 = bloom_load(bx + 2, by + 3, dims, clamp_edge, thr);
        p33 = bloom_load(bx + 3, by + 3, dims, clamp_edge, thr);
        p43 = bloom_load(bx + 4, by + 3, dims, clamp_edge, thr);
        p53 = bloom_load(bx + 5, by + 3, dims, clamp_edge, thr);

        p04 = bloom_load(bx + 0, by + 4, dims, clamp_edge, thr);
        p14 = bloom_load(bx + 1, by + 4, dims, clamp_edge, thr);
        p24 = bloom_load(bx + 2, by + 4, dims, clamp_edge, thr);
        p34 = bloom_load(bx + 3, by + 4, dims, clamp_edge, thr);
        p44 = bloom_load(bx + 4, by + 4, dims, clamp_edge, thr);
        p54 = bloom_load(bx + 5, by + 4, dims, clamp_edge, thr);

        p05 = bloom_load(bx + 0, by + 5, dims, clamp_edge, thr);
        p15 = bloom_load(bx + 1, by + 5, dims, clamp_edge, thr);
        p25 = bloom_load(bx + 2, by + 5, dims, clamp_edge, thr);
        p35 = bloom_load(bx + 3, by + 5, dims, clamp_edge, thr);
        p45 = bloom_load(bx + 4, by + 5, dims, clamp_edge, thr);
        p55 = bloom_load(bx + 5, by + 5, dims, clamp_edge, thr);
    }

    let a  = box2x2(p00, p10, p01, p11);
    let b  = box2x2(p20, p30, p21, p31);
    let c  = box2x2(p40, p50, p41, p51);
    let d  = box2x2(p02, p12, p03, p13);
    let e  = box2x2(p22, p32, p23, p33);
    let f  = box2x2(p42, p52, p43, p53);
    let g  = box2x2(p04, p14, p05, p15);
    let hh = box2x2(p24, p34, p25, p35);
    let i  = box2x2(p44, p54, p45, p55);
    let j  = box2x2(p11, p21, p12, p22);
    let k  = box2x2(p31, p41, p32, p42);
    let l  = box2x2(p13, p23, p14, p24);
    let m  = box2x2(p33, p43, p34, p44);

    if use_karis {
        // Paired failing control (`BloomControl::KarisFirstLevel`): `1 / (1 + luma)` suppresses
        // bright emitters and discards ~37 % of a flux-40 pixel.
        let g0 = (j + k + l + m) * 0.25;
        let g1 = (a + b + d + e) * 0.25;
        let g2 = (b + c + e + f) * 0.25;
        let g3 = (d + e + g + hh) * 0.25;
        let g4 = (e + f + hh + i) * 0.25;
        let w0 = 0.5 / (1.0 + bloom_luma(g0));
        let w1 = 0.125 / (1.0 + bloom_luma(g1));
        let w2 = 0.125 / (1.0 + bloom_luma(g2));
        let w3 = 0.125 / (1.0 + bloom_luma(g3));
        let w4 = 0.125 / (1.0 + bloom_luma(g4));
        let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-20);
        let karis_out = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) * (bloom_pass.params.x / w_sum);
        return vec4<f32>(bloom_f16_rne3(karis_out), 1.0);
    }

    let out = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + hh) * 0.0625 + (j + k + l + m) * 0.125;
    return vec4<f32>(bloom_f16_rne3(out * bloom_pass.params.x), 1.0);
}

fn bilerp2x2(
    c00: vec3<f32>,
    c10: vec3<f32>,
    c01: vec3<f32>,
    c11: vec3<f32>,
    w00: f32,
    w10: f32,
    w01: f32,
    w11: f32,
) -> vec3<f32> {
    return c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11;
}

@fragment
fn fs_bloom_up(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let dims = vec2<i32>(textureDimensions(bloom_src));
    let control = bloom_pass.params.z;
    let clamp_edge = (control > 0.5) && (control < 1.5);

    // `u = (coord.x + 0.5) * 0.5`: for even `coord.x = 2m`, `x = m - 0.25` (`bx = m - 2`, `fx = 0.75`);
    // for odd `coord.x = 2m + 1`, `x = m + 0.25` (`bx = m - 1`, `fx = 0.25`).
    let half_x = coord.x / 2;
    let half_y = coord.y / 2;
    let odd_x = (coord.x - half_x * 2) != 0;
    let odd_y = (coord.y - half_y * 2) != 0;
    let bx = half_x - select(2, 1, odd_x);
    let by = half_y - select(2, 1, odd_y);
    let fx = select(0.75, 0.25, odd_x);
    let fy = select(0.75, 0.25, odd_y);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let interior = (bx >= 0) && (by >= 0) && ((bx + 3) < dims.x) && ((by + 3) < dims.y) && !clamp_edge;
    var p00: vec3<f32>; var p10: vec3<f32>; var p20: vec3<f32>; var p30: vec3<f32>;
    var p01: vec3<f32>; var p11: vec3<f32>; var p21: vec3<f32>; var p31: vec3<f32>;
    var p02: vec3<f32>; var p12: vec3<f32>; var p22: vec3<f32>; var p32: vec3<f32>;
    var p03: vec3<f32>; var p13: vec3<f32>; var p23: vec3<f32>; var p33: vec3<f32>;

    if interior {
        p00 = bloom_load_interior(bx + 0, by + 0); p10 = bloom_load_interior(bx + 1, by + 0);
        p20 = bloom_load_interior(bx + 2, by + 0); p30 = bloom_load_interior(bx + 3, by + 0);

        p01 = bloom_load_interior(bx + 0, by + 1); p11 = bloom_load_interior(bx + 1, by + 1);
        p21 = bloom_load_interior(bx + 2, by + 1); p31 = bloom_load_interior(bx + 3, by + 1);

        p02 = bloom_load_interior(bx + 0, by + 2); p12 = bloom_load_interior(bx + 1, by + 2);
        p22 = bloom_load_interior(bx + 2, by + 2); p32 = bloom_load_interior(bx + 3, by + 2);

        p03 = bloom_load_interior(bx + 0, by + 3); p13 = bloom_load_interior(bx + 1, by + 3);
        p23 = bloom_load_interior(bx + 2, by + 3); p33 = bloom_load_interior(bx + 3, by + 3);
    } else {
        p00 = bloom_load(bx + 0, by + 0, dims, clamp_edge, 0.0);
        p10 = bloom_load(bx + 1, by + 0, dims, clamp_edge, 0.0);
        p20 = bloom_load(bx + 2, by + 0, dims, clamp_edge, 0.0);
        p30 = bloom_load(bx + 3, by + 0, dims, clamp_edge, 0.0);

        p01 = bloom_load(bx + 0, by + 1, dims, clamp_edge, 0.0);
        p11 = bloom_load(bx + 1, by + 1, dims, clamp_edge, 0.0);
        p21 = bloom_load(bx + 2, by + 1, dims, clamp_edge, 0.0);
        p31 = bloom_load(bx + 3, by + 1, dims, clamp_edge, 0.0);

        p02 = bloom_load(bx + 0, by + 2, dims, clamp_edge, 0.0);
        p12 = bloom_load(bx + 1, by + 2, dims, clamp_edge, 0.0);
        p22 = bloom_load(bx + 2, by + 2, dims, clamp_edge, 0.0);
        p32 = bloom_load(bx + 3, by + 2, dims, clamp_edge, 0.0);

        p03 = bloom_load(bx + 0, by + 3, dims, clamp_edge, 0.0);
        p13 = bloom_load(bx + 1, by + 3, dims, clamp_edge, 0.0);
        p23 = bloom_load(bx + 2, by + 3, dims, clamp_edge, 0.0);
        p33 = bloom_load(bx + 3, by + 3, dims, clamp_edge, 0.0);
    }

    let s00 = bilerp2x2(p11, p21, p12, p22, w00, w10, w01, w11);
    let sn0 = bilerp2x2(p01, p11, p02, p12, w00, w10, w01, w11);
    let sp0 = bilerp2x2(p21, p31, p22, p32, w00, w10, w01, w11);
    let s0n = bilerp2x2(p10, p20, p11, p21, w00, w10, w01, w11);
    let s0p = bilerp2x2(p12, p22, p13, p23, w00, w10, w01, w11);
    let snn = bilerp2x2(p00, p10, p01, p11, w00, w10, w01, w11);
    let spn = bilerp2x2(p20, p30, p21, p31, w00, w10, w01, w11);
    let snp = bilerp2x2(p02, p12, p03, p13, w00, w10, w01, w11);
    let spp = bilerp2x2(p22, p32, p23, p33, w00, w10, w01, w11);

    let tent = (s00 * 4.0 + (sn0 + sp0 + s0n + s0p) * 2.0 + (snn + spn + snp + spp)) * (1.0 / 16.0);
    var combined = tent * bloom_pass.params.x;
    let curr_w = bloom_pass.params.y;
    if curr_w > 0.0 {
        let curr = max(textureLoad(bloom_curr, coord, 0).rgb, vec3<f32>(0.0));
        combined = combined + curr * curr_w;
    }
    if bloom_pass.params.w > 0.5 {
        return vec4<f32>(bloom_f16_rne3(combined), 1.0);
    }
    return vec4<f32>(combined, 1.0);
}

// Separable full-resolution binomial-5 prefilter `(1, 4, 6, 4, 1) / 16` (`high` tier, `TASK-S21-22`),
// zero outside the pane, pre-rounded to IEEE-754 binary16 RNE.
@fragment
fn fs_bloom_binom5_h(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let dims = vec2<i32>(textureDimensions(bloom_src));
    let clamp_edge = (bloom_pass.params.z > 0.5) && (bloom_pass.params.z < 1.5);
    let p_m2 = bloom_load(coord.x - 2, coord.y, dims, clamp_edge, 0.0);
    let p_m1 = bloom_load(coord.x - 1, coord.y, dims, clamp_edge, 0.0);
    let p_0  = bloom_load(coord.x,     coord.y, dims, clamp_edge, 0.0);
    let p_p1 = bloom_load(coord.x + 1, coord.y, dims, clamp_edge, 0.0);
    let p_p2 = bloom_load(coord.x + 2, coord.y, dims, clamp_edge, 0.0);
    let out = (p_m2 + p_p2) * 0.0625 + (p_m1 + p_p1) * 0.25 + p_0 * 0.375;
    return vec4<f32>(bloom_f16_rne3(out), 1.0);
}

@fragment
fn fs_bloom_binom5_v(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let dims = vec2<i32>(textureDimensions(bloom_src));
    let clamp_edge = (bloom_pass.params.z > 0.5) && (bloom_pass.params.z < 1.5);
    let p_m2 = bloom_load(coord.x, coord.y - 2, dims, clamp_edge, 0.0);
    let p_m1 = bloom_load(coord.x, coord.y - 1, dims, clamp_edge, 0.0);
    let p_0  = bloom_load(coord.x, coord.y,     dims, clamp_edge, 0.0);
    let p_p1 = bloom_load(coord.x, coord.y + 1, dims, clamp_edge, 0.0);
    let p_p2 = bloom_load(coord.x, coord.y + 2, dims, clamp_edge, 0.0);
    let out = (p_m2 + p_p2) * 0.0625 + (p_m1 + p_p1) * 0.25 + p_0 * 0.375;
    return vec4<f32>(bloom_f16_rne3(out), 1.0);
}

// Bjørge dual Kawase 5-tap downsample (`low` tier, `bloom_filters.py` `dual_kawase_down`):
// centre 2x2 * 4 + four diagonal 2x2 taps, divided by 8, zero outside the pane.
@fragment
fn fs_bloom_dualk_down(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let dims = vec2<i32>(textureDimensions(bloom_src));
    let clamp_edge = (bloom_pass.params.z > 0.5) && (bloom_pass.params.z < 1.5);
    let bx = coord.x * 2 - 1;
    let by = coord.y * 2 - 1;

    let p00 = bloom_load(bx + 0, by + 0, dims, clamp_edge, 0.0);
    let p10 = bloom_load(bx + 1, by + 0, dims, clamp_edge, 0.0);
    let p20 = bloom_load(bx + 2, by + 0, dims, clamp_edge, 0.0);
    let p30 = bloom_load(bx + 3, by + 0, dims, clamp_edge, 0.0);

    let p01 = bloom_load(bx + 0, by + 1, dims, clamp_edge, 0.0);
    let p11 = bloom_load(bx + 1, by + 1, dims, clamp_edge, 0.0);
    let p21 = bloom_load(bx + 2, by + 1, dims, clamp_edge, 0.0);
    let p31 = bloom_load(bx + 3, by + 1, dims, clamp_edge, 0.0);

    let p02 = bloom_load(bx + 0, by + 2, dims, clamp_edge, 0.0);
    let p12 = bloom_load(bx + 1, by + 2, dims, clamp_edge, 0.0);
    let p22 = bloom_load(bx + 2, by + 2, dims, clamp_edge, 0.0);
    let p32 = bloom_load(bx + 3, by + 2, dims, clamp_edge, 0.0);

    let p03 = bloom_load(bx + 0, by + 3, dims, clamp_edge, 0.0);
    let p13 = bloom_load(bx + 1, by + 3, dims, clamp_edge, 0.0);
    let p23 = bloom_load(bx + 2, by + 3, dims, clamp_edge, 0.0);
    let p33 = bloom_load(bx + 3, by + 3, dims, clamp_edge, 0.0);

    let c   = box2x2(p11, p21, p12, p22);
    let d00 = box2x2(p00, p10, p01, p11);
    let d10 = box2x2(p20, p30, p21, p31);
    let d01 = box2x2(p02, p12, p03, p13);
    let d11 = box2x2(p22, p32, p23, p33);

    let out = (c * 4.0 + d00 + d10 + d01 + d11) * 0.125;
    return vec4<f32>(bloom_f16_rne3(out * bloom_pass.params.x), 1.0);
}

// Bjørge dual Kawase 8-tap upsample (`low` tier, `bloom_filters.py` `dual_kawase_up`):
// four axial taps at +-1 src texel (weight 1) + four diagonal taps at +-0.5 src texel (weight 2), /12.
// Loaded purely into SSA registers (13 texels total, zero local array spill).
@fragment
fn fs_bloom_dualk_up(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let dims = vec2<i32>(textureDimensions(bloom_src));
    let clamp_edge = (bloom_pass.params.z > 0.5) && (bloom_pass.params.z < 1.5);

    let half_x = coord.x / 2;
    let half_y = coord.y / 2;
    let odd_x = (coord.x - half_x * 2) != 0;
    let odd_y = (coord.y - half_y * 2) != 0;
    let bx = half_x - select(2, 1, odd_x);
    let by = half_y - select(2, 1, odd_y);
    let fx = select(0.75, 0.25, odd_x);
    let fy = select(0.75, 0.25, odd_y);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let p10 = bloom_load(bx + 1, by + 0, dims, clamp_edge, 0.0);
    let p20 = bloom_load(bx + 2, by + 0, dims, clamp_edge, 0.0);
    let p01 = bloom_load(bx + 0, by + 1, dims, clamp_edge, 0.0);
    let p11 = bloom_load(bx + 1, by + 1, dims, clamp_edge, 0.0);
    let p21 = bloom_load(bx + 2, by + 1, dims, clamp_edge, 0.0);
    let p31 = bloom_load(bx + 3, by + 1, dims, clamp_edge, 0.0);
    let p02 = bloom_load(bx + 0, by + 2, dims, clamp_edge, 0.0);
    let p12 = bloom_load(bx + 1, by + 2, dims, clamp_edge, 0.0);
    let p22 = bloom_load(bx + 2, by + 2, dims, clamp_edge, 0.0);
    let p32 = bloom_load(bx + 3, by + 2, dims, clamp_edge, 0.0);
    let p13 = bloom_load(bx + 1, by + 3, dims, clamp_edge, 0.0);
    let p23 = bloom_load(bx + 2, by + 3, dims, clamp_edge, 0.0);
    let pc = bloom_load(bx + select(3, 0, odd_x), by + select(3, 0, odd_y), dims, clamp_edge, 0.0);

    let ax_xm = bilerp2x2(p01, p11, p02, p12, w00, w10, w01, w11);
    let ax_xp = bilerp2x2(p21, p31, p22, p32, w00, w10, w01, w11);
    let ax_ym = bilerp2x2(p10, p20, p11, p21, w00, w10, w01, w11);
    let ax_yp = bilerp2x2(p12, p22, p13, p23, w00, w10, w01, w11);
    let ax = ax_xm + ax_xp + ax_ym + ax_yp;

    let outer_m = select(p13, p10, odd_y);
    let outer_p = select(p23, p20, odd_y);
    let o0 = select(outer_m, pc, odd_x);
    let o1 = select(outer_p, outer_m, odd_x);
    let o2 = select(pc, outer_p, odd_x);
    let a0 = select(p11, p01, odd_x);
    let a1 = select(p21, p11, odd_x);
    let a2 = select(p31, p21, odd_x);
    let b0 = select(p12, p02, odd_x);
    let b1 = select(p22, p12, odd_x);
    let b2 = select(p32, p22, odd_x);

    let r00 = select(a0, o0, odd_y);
    let r01 = select(a1, o1, odd_y);
    let r02 = select(a2, o2, odd_y);
    let r10 = select(b0, a0, odd_y);
    let r11 = select(b1, a1, odd_y);
    let r12 = select(b2, a2, odd_y);
    let r20 = select(o0, b0, odd_y);
    let r21 = select(o1, b1, odd_y);
    let r22 = select(o2, b2, odd_y);

    let fx_dg = select(0.25, 0.75, odd_x);
    let fy_dg = select(0.25, 0.75, odd_y);
    let dw00 = (1.0 - fx_dg) * (1.0 - fy_dg);
    let dw10 = fx_dg * (1.0 - fy_dg);
    let dw01 = (1.0 - fx_dg) * fy_dg;
    let dw11 = fx_dg * fy_dg;

    let d_mm = bilerp2x2(r00, r01, r10, r11, dw00, dw10, dw01, dw11);
    let d_pm = bilerp2x2(r01, r02, r11, r12, dw00, dw10, dw01, dw11);
    let d_mp = bilerp2x2(r10, r11, r20, r21, dw00, dw10, dw01, dw11);
    let d_pp = bilerp2x2(r11, r12, r21, r22, dw00, dw10, dw01, dw11);
    let dg = d_mm + d_pm + d_mp + d_pp;

    let dualk = (ax + dg * 2.0) * (1.0 / 12.0);
    var combined = dualk * bloom_pass.params.x;
    let curr_w = bloom_pass.params.y;
    if curr_w > 0.0 {
        let curr = max(textureLoad(bloom_curr, coord, 0).rgb, vec3<f32>(0.0));
        combined = combined + curr * curr_w;
    }
    if bloom_pass.params.w > 0.5 {
        return vec4<f32>(bloom_f16_rne3(combined), 1.0);
    }
    return vec4<f32>(combined, 1.0);
}
