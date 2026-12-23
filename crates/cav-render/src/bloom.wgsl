// Cavendish S21 / TASK-S21-19: dual-filter `Rgba16Float` bloom pyramid
// (`docs/research/bloom-and-post.md` §§2, 6; `docs/research/bloom-and-post/bloom_filters.py`).
//
// Entry points:
//   1. `vs_bloom`: fullscreen clip-space triangle (`ndc_z = 0.0`).
//   2. `fs_bloom_down`: 13-tap energy-conserving Jimenez downsample. On the >99% strictly interior
//      region (with zero threshold and non-clamp addressing), uses 13 hardware bilinear
//      `textureSampleLevel` taps at exact `0.5`-texel centers; on the 2-texel border (and
//      `ClampToEdge` / `HardThreshold1` test controls), falls back to 36 `textureLoad`s with zero
//      outside the pane so border emitters never gain energy.
//   3. `fs_bloom_up`: 9-tap `3x3` tent (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`) upsample (9 hardware
//      bilinear `textureSampleLevel` taps at exact `{0.25, 0.75}` subtexel weights on the interior;
//      16 `textureLoad`s on the 2-texel border / `ClampToEdge`), combined with `a_k * M_k` in `f32`
//      inside the fragment shader and pre-rounded to IEEE-754 binary16 round-to-nearest-even
//      (`bloom_f16_rne3`) before writing to `Rgba16Float` with `blend: None` (eliminating hardware
//      ROP round-toward-zero truncation bias on D3D12/Vulkan).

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
@group(0) @binding(3) var bloom_samp: sampler;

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

    var a: vec3<f32>;
    var b: vec3<f32>;
    var c: vec3<f32>;
    var d: vec3<f32>;
    var e: vec3<f32>;
    var f: vec3<f32>;
    var g: vec3<f32>;
    var hh: vec3<f32>;
    var i: vec3<f32>;
    var j: vec3<f32>;
    var k: vec3<f32>;
    var l: vec3<f32>;
    var m: vec3<f32>;

    if interior {
        let inv_dims = vec2<f32>(1.0) / vec2<f32>(dims);
        let fx0 = f32(bx) + 1.0;
        let fy0 = f32(by) + 1.0;
        let u0 = fx0 * inv_dims.x;
        let u1 = (fx0 + 1.0) * inv_dims.x;
        let u2 = (fx0 + 2.0) * inv_dims.x;
        let u3 = (fx0 + 3.0) * inv_dims.x;
        let u4 = (fx0 + 4.0) * inv_dims.x;
        let v0 = fy0 * inv_dims.y;
        let v1 = (fy0 + 1.0) * inv_dims.y;
        let v2 = (fy0 + 2.0) * inv_dims.y;
        let v3 = (fy0 + 3.0) * inv_dims.y;
        let v4 = (fy0 + 4.0) * inv_dims.y;

        a  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u0, v0), 0.0).rgb, vec3<f32>(0.0));
        b  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u2, v0), 0.0).rgb, vec3<f32>(0.0));
        c  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u4, v0), 0.0).rgb, vec3<f32>(0.0));
        d  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u0, v2), 0.0).rgb, vec3<f32>(0.0));
        e  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u2, v2), 0.0).rgb, vec3<f32>(0.0));
        f  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u4, v2), 0.0).rgb, vec3<f32>(0.0));
        g  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u0, v4), 0.0).rgb, vec3<f32>(0.0));
        hh = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u2, v4), 0.0).rgb, vec3<f32>(0.0));
        i  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u4, v4), 0.0).rgb, vec3<f32>(0.0));
        j  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u1, v1), 0.0).rgb, vec3<f32>(0.0));
        k  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u3, v1), 0.0).rgb, vec3<f32>(0.0));
        l  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u1, v3), 0.0).rgb, vec3<f32>(0.0));
        m  = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u3, v3), 0.0).rgb, vec3<f32>(0.0));
    } else {
        let p00 = bloom_load(bx + 0, by + 0, dims, clamp_edge, thr);
        let p10 = bloom_load(bx + 1, by + 0, dims, clamp_edge, thr);
        let p20 = bloom_load(bx + 2, by + 0, dims, clamp_edge, thr);
        let p30 = bloom_load(bx + 3, by + 0, dims, clamp_edge, thr);
        let p40 = bloom_load(bx + 4, by + 0, dims, clamp_edge, thr);
        let p50 = bloom_load(bx + 5, by + 0, dims, clamp_edge, thr);

        let p01 = bloom_load(bx + 0, by + 1, dims, clamp_edge, thr);
        let p11 = bloom_load(bx + 1, by + 1, dims, clamp_edge, thr);
        let p21 = bloom_load(bx + 2, by + 1, dims, clamp_edge, thr);
        let p31 = bloom_load(bx + 3, by + 1, dims, clamp_edge, thr);
        let p41 = bloom_load(bx + 4, by + 1, dims, clamp_edge, thr);
        let p51 = bloom_load(bx + 5, by + 1, dims, clamp_edge, thr);

        let p02 = bloom_load(bx + 0, by + 2, dims, clamp_edge, thr);
        let p12 = bloom_load(bx + 1, by + 2, dims, clamp_edge, thr);
        let p22 = bloom_load(bx + 2, by + 2, dims, clamp_edge, thr);
        let p32 = bloom_load(bx + 3, by + 2, dims, clamp_edge, thr);
        let p42 = bloom_load(bx + 4, by + 2, dims, clamp_edge, thr);
        let p52 = bloom_load(bx + 5, by + 2, dims, clamp_edge, thr);

        let p03 = bloom_load(bx + 0, by + 3, dims, clamp_edge, thr);
        let p13 = bloom_load(bx + 1, by + 3, dims, clamp_edge, thr);
        let p23 = bloom_load(bx + 2, by + 3, dims, clamp_edge, thr);
        let p33 = bloom_load(bx + 3, by + 3, dims, clamp_edge, thr);
        let p43 = bloom_load(bx + 4, by + 3, dims, clamp_edge, thr);
        let p53 = bloom_load(bx + 5, by + 3, dims, clamp_edge, thr);

        let p04 = bloom_load(bx + 0, by + 4, dims, clamp_edge, thr);
        let p14 = bloom_load(bx + 1, by + 4, dims, clamp_edge, thr);
        let p24 = bloom_load(bx + 2, by + 4, dims, clamp_edge, thr);
        let p34 = bloom_load(bx + 3, by + 4, dims, clamp_edge, thr);
        let p44 = bloom_load(bx + 4, by + 4, dims, clamp_edge, thr);
        let p54 = bloom_load(bx + 5, by + 4, dims, clamp_edge, thr);

        let p05 = bloom_load(bx + 0, by + 5, dims, clamp_edge, thr);
        let p15 = bloom_load(bx + 1, by + 5, dims, clamp_edge, thr);
        let p25 = bloom_load(bx + 2, by + 5, dims, clamp_edge, thr);
        let p35 = bloom_load(bx + 3, by + 5, dims, clamp_edge, thr);
        let p45 = bloom_load(bx + 4, by + 5, dims, clamp_edge, thr);
        let p55 = bloom_load(bx + 5, by + 5, dims, clamp_edge, thr);

        a  = box2x2(p00, p10, p01, p11);
        b  = box2x2(p20, p30, p21, p31);
        c  = box2x2(p40, p50, p41, p51);
        d  = box2x2(p02, p12, p03, p13);
        e  = box2x2(p22, p32, p23, p33);
        f  = box2x2(p42, p52, p43, p53);
        g  = box2x2(p04, p14, p05, p15);
        hh = box2x2(p24, p34, p25, p35);
        i  = box2x2(p44, p54, p45, p55);
        j  = box2x2(p11, p21, p12, p22);
        k  = box2x2(p31, p41, p32, p42);
        l  = box2x2(p13, p23, p14, p24);
        m  = box2x2(p33, p43, p34, p44);
    }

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
    let interior = (bx >= 0) && (by >= 0) && ((bx + 3) < dims.x) && ((by + 3) < dims.y) && !clamp_edge;

    var s00: vec3<f32>;
    var sn0: vec3<f32>;
    var sp0: vec3<f32>;
    var s0n: vec3<f32>;
    var s0p: vec3<f32>;
    var snn: vec3<f32>;
    var spn: vec3<f32>;
    var snp: vec3<f32>;
    var spp: vec3<f32>;

    if interior {
        let inv_dims = vec2<f32>(1.0) / vec2<f32>(dims);
        let u_c = (f32(coord.x) + 0.5) * 0.5;
        let v_c = (f32(coord.y) + 0.5) * 0.5;
        let um = (u_c - 1.0) * inv_dims.x;
        let u0 = u_c * inv_dims.x;
        let up = (u_c + 1.0) * inv_dims.x;
        let vm = (v_c - 1.0) * inv_dims.y;
        let v0 = v_c * inv_dims.y;
        let vp = (v_c + 1.0) * inv_dims.y;

        s00 = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u0, v0), 0.0).rgb, vec3<f32>(0.0));
        sn0 = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(um, v0), 0.0).rgb, vec3<f32>(0.0));
        sp0 = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(up, v0), 0.0).rgb, vec3<f32>(0.0));
        s0n = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u0, vm), 0.0).rgb, vec3<f32>(0.0));
        s0p = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(u0, vp), 0.0).rgb, vec3<f32>(0.0));
        snn = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(um, vm), 0.0).rgb, vec3<f32>(0.0));
        spn = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(up, vm), 0.0).rgb, vec3<f32>(0.0));
        snp = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(um, vp), 0.0).rgb, vec3<f32>(0.0));
        spp = max(textureSampleLevel(bloom_src, bloom_samp, vec2<f32>(up, vp), 0.0).rgb, vec3<f32>(0.0));
    } else {
        let fx = select(0.75, 0.25, odd_x);
        let fy = select(0.75, 0.25, odd_y);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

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

        s00 = bilerp2x2(p11, p21, p12, p22, w00, w10, w01, w11);
        sn0 = bilerp2x2(p01, p11, p02, p12, w00, w10, w01, w11);
        sp0 = bilerp2x2(p21, p31, p22, p32, w00, w10, w01, w11);
        s0n = bilerp2x2(p10, p20, p11, p21, w00, w10, w01, w11);
        s0p = bilerp2x2(p12, p22, p13, p23, w00, w10, w01, w11);
        snn = bilerp2x2(p00, p10, p01, p11, w00, w10, w01, w11);
        spn = bilerp2x2(p20, p30, p21, p31, w00, w10, w01, w11);
        snp = bilerp2x2(p02, p12, p03, p13, w00, w10, w01, w11);
        spp = bilerp2x2(p22, p32, p23, p33, w00, w10, w01, w11);
    }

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
