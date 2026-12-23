// Cavendish S21 / TASK-S21-17: the beauty look's `Rgba16Float` HDR route (`docs/research/bloom-and-post.md`
// §§1, 6).
//
// Concatenated after `tone.wgsl` (`neutral_tone`, `hdr_cap_rgb`) and `exposure.wgsl`
// (`ExposureUniform`, `expo_final`), so there is one tone-curve function across the display route's
// fragment shaders and this final pass.
//
// Entry points:
//   1. `vs_hdr`: fullscreen clip-space triangle (`ndc_z = 0.0`).
//   2. `fs_resolve_hdr_msaa` / `fs_resolve_hdr_single`: plain linear average of the multisampled
//      `Rgba16Float` scene target into a `1x Rgba16Float` texture for the bloom pyramid
//      (`TASK-S21-19`), conserving linear energy.
//   3. `fs_hdr_final_msaa` / `fs_hdr_final_single`: reads each MSAA sample individually via
//      `textureLoad`, mixes linear bloom (`lerp(scene, bloom, k)`), applies `expo_final` (`2^EV`
//      and optional scotopic night tone) and `neutral_tone` **per sample**, averages the
//      tone-mapped linear RGB across samples, and outputs into the pane's `Rgba8UnormSrgb` target
//      for hardware sRGB encoding.

struct HdrFinalUniform {
    // Photometric exposure (`ExposureUniform` in `exposure.wgsl`, 16 bytes):
    // pre, ev (2^EV), cd_per_stored, night.
    expo: ExposureUniform,
    // x: bloom mix strength `k` in [0, 1] (`mix(scene, bloom, k)`, 0.0 when bloom is off);
    // y: 1.0 to force `neutral_tone` on every sample regardless of `sample.a`, 0.0 to apply
    //    `neutral_tone` only on pre-tone HDR samples (`sample.a < 0.5`);
    // z: test control mode:
    //      0.0 = physical per-sample `rgba16float` final pass,
    //      1.0 = average MSAA HDR samples *before* `neutral_tone` (`T-HDR2` failing control),
    //      2.0 = quantise HDR samples to `rg11b10ufloat` precision (`T-HDR1` failing control),
    //      3.0 = apply `neutral_tone` twice (`T-HDR1` double-tone control),
    //      4.0 = skip `expo_final` multiply (`T-EXP1` EV=0 bit-for-bit identity reference),
    //      5.0 = apply `expo_final` *after* `neutral_tone` (`T-EXP1` failing control);
    // w: bloom upsample mode:
    //      0.0 = 3x3 tent zero-outside (production Standard / High),
    //      1.0 = 3x3 tent clamp-to-edge (BloomControl::ClampToEdge),
    //      2.0 = dual Kawase 8-tap upsample zero-outside (production Low tier).
    params: vec4<f32>,
    // [wb_r, wb_g, wb_b, use_auto_exposure (0.0 = fixed expo.ev, 1.0 = auto_expo.values.y)]
    wb: vec4<f32>,
    // [dither_mode (0.0 = fixed spatial, 1.0 = temporal, 2.0 = off), frame_index_f32, 0.0, 0.0]
    dither: vec4<f32>,
};

struct HdrAutoExposureOut {
    values: vec4<f32>,
    state: vec4<f32>,
};

@group(0) @binding(0) var hdr_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(1) var hdr_single: texture_2d<f32>;
@group(0) @binding(2) var hdr_bloom: texture_2d<f32>;
@group(0) @binding(3) var<uniform> hdr_post: HdrFinalUniform;
@group(0) @binding(4) var<storage, read> auto_expo: HdrAutoExposureOut;

@vertex
fn vs_hdr(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_resolve_hdr_msaa(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let samples = textureNumSamples(hdr_msaa);
    var sum = vec3<f32>(0.0);
    for (var s = 0u; s < samples; s = s + 1u) {
        sum = sum + max(textureLoad(hdr_msaa, coord, i32(s)).rgb, vec3<f32>(0.0));
    }
    return vec4<f32>(hdr_cap_rgb(sum / f32(samples)), 1.0);
}

@fragment
fn fs_resolve_hdr_single(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let c = max(textureLoad(hdr_single, vec2<i32>(clip.xy), 0).rgb, vec3<f32>(0.0));
    return vec4<f32>(hdr_cap_rgb(c), 1.0);
}

// Unsigned small float quantiser (5 exponent bits, bias 15, `mbits` mantissa bits, subnormals,
// round-to-nearest) used only by `HdrControl::QuantiseRg11b10` (`params.z == 2.0`) to reproduce
// `hdr_formats.py`'s `rg11b10ufloat` precision loss on the GPU.
fn quantise_ufloat(v: f32, mbits: f32) -> f32 {
    let x = max(v, 0.0);
    let e = max(floor(log2(max(x, exp2(-30.0)))), -14.0);
    let step = exp2(e - mbits);
    let q = floor(x / step + 0.5);
    let vmax = (2.0 - exp2(-mbits)) * 32768.0;
    return min(q * step, vmax);
}

fn quantise_rg11b10(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        quantise_ufloat(c.r, 6.0),
        quantise_ufloat(c.g, 6.0),
        quantise_ufloat(c.b, 5.0));
}

fn shade_hdr_sample(sample: vec4<f32>, bloom_rgb: vec3<f32>) -> vec3<f32> {
    var scene_rgb = max(sample.rgb, vec3<f32>(0.0));
    let control = hdr_post.params.z;
    if control > 1.5 && control < 2.5 {
        scene_rgb = quantise_rg11b10(scene_rgb);
    }
    let k = clamp(hdr_post.params.x, 0.0, 1.0);
    let mixed = mix(scene_rgb, bloom_rgb, k);
    let needs_tone = (sample.a < 0.5) || (hdr_post.params.y >= 0.5);
    var eff_expo = hdr_post.expo;
    if hdr_post.wb.w >= 0.5 {
        eff_expo.ev = auto_expo.values.y;
    }
    if control > 4.5 && control < 5.5 {
        // Paired failing control (`HdrControl::ExposureAfterCurve`, `T-EXP1`): tone-map first,
        // then multiply by `2^EV`, failing the linear doubling test and clipping highlights.
        var toned = mixed;
        if needs_tone {
            toned = neutral_tone(mixed);
        }
        let after = max(expo_final(toned, eff_expo), vec3<f32>(0.0)) * hdr_post.wb.xyz;
        return clamp(after, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    var exposed = mixed;
    if !(control > 3.5 && control < 4.5) {
        exposed = max(expo_final(mixed, eff_expo), vec3<f32>(0.0)) * hdr_post.wb.xyz;
    } else {
        exposed = exposed * hdr_post.wb.xyz;
    }
    var out = exposed;
    if needs_tone {
        out = neutral_tone(exposed);
    }
    if control > 2.5 && control < 3.5 {
        out = neutral_tone(max(out, vec3<f32>(0.0)));
    }
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hdr_pcg_unit(v: u32) -> f32 {
    var x = (v * 747796405u) + 2891336453u;
    let sh = (x >> 28u) + 4u;
    x = ((x >> sh) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x >> 8u) / 16777216.0;
}

fn hdr_dither_lsb(px: u32, py: u32) -> f32 {
    let mode = hdr_post.dither.x;
    if mode >= 1.5 {
        return 0.0;
    }
    var base = px + (py * 65537u);
    if mode >= 0.5 {
        let frame_idx = u32(max(hdr_post.dither.y, 0.0));
        base = base + (frame_idx * 1597334677u);
    }
    let u1 = hdr_pcg_unit(base);
    let u2 = hdr_pcg_unit(base + 1013904223u);
    return ((u1 + u2) - 1.0) * 0.45;
}

fn hdr_srgb_encode_ch(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if c <= 0.0031308 {
        return 12.92 * c;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn hdr_srgb_decode_ch(s: f32) -> f32 {
    let c = clamp(s, 0.0, 1.0);
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn hdr_dither_channel(v: f32, d: f32) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    return hdr_srgb_decode_ch(hdr_srgb_encode_ch(v) + d);
}

fn hdr_dither_to_linear(linear_rgb: vec3<f32>, px: u32, py: u32) -> vec3<f32> {
    if hdr_post.dither.x >= 1.5 {
        return clamp(linear_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = hdr_dither_lsb(px, py) / 255.0;
    return vec3<f32>(
        hdr_dither_channel(linear_rgb.r, d),
        hdr_dither_channel(linear_rgb.g, d),
        hdr_dither_channel(linear_rgb.b, d),
    );
}

fn hdr_bloom_load(x: i32, y: i32, dims: vec2<i32>, clamp_edge: bool) -> vec3<f32> {
    var tx = x;
    var ty = y;
    if clamp_edge {
        tx = clamp(tx, 0, dims.x - 1);
        ty = clamp(ty, 0, dims.y - 1);
    } else if tx < 0 || ty < 0 || tx >= dims.x || ty >= dims.y {
        return vec3<f32>(0.0);
    }
    return max(textureLoad(hdr_bloom, vec2<i32>(tx, ty), 0).rgb, vec3<f32>(0.0));
}

fn hdr_bloom_load_interior(x: i32, y: i32) -> vec3<f32> {
    return max(textureLoad(hdr_bloom, vec2<i32>(x, y), 0).rgb, vec3<f32>(0.0));
}

fn hdr_bilerp2x2(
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

// Final `3x3` tent upsample (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`) from the half-resolution top
// bloom level `U_1` (`hdr_bloom`) to full pane resolution in `f32`, using a branchless
// `textureLoad` fast path on the interior (`>= 2` texels inside `U_1`) and border-guarded
// `textureLoad` on the 2-texel margin / `ClampToEdge`, preserving bit-exact `f32` parity and
// saving a `15.8 MiB` 1080p full-res scratch target.
fn hdr_bloom_tent_up(coord: vec2<i32>, clamp_edge: bool) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(hdr_bloom));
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
        p00 = hdr_bloom_load_interior(bx + 0, by + 0); p10 = hdr_bloom_load_interior(bx + 1, by + 0);
        p20 = hdr_bloom_load_interior(bx + 2, by + 0); p30 = hdr_bloom_load_interior(bx + 3, by + 0);

        p01 = hdr_bloom_load_interior(bx + 0, by + 1); p11 = hdr_bloom_load_interior(bx + 1, by + 1);
        p21 = hdr_bloom_load_interior(bx + 2, by + 1); p31 = hdr_bloom_load_interior(bx + 3, by + 1);

        p02 = hdr_bloom_load_interior(bx + 0, by + 2); p12 = hdr_bloom_load_interior(bx + 1, by + 2);
        p22 = hdr_bloom_load_interior(bx + 2, by + 2); p32 = hdr_bloom_load_interior(bx + 3, by + 2);

        p03 = hdr_bloom_load_interior(bx + 0, by + 3); p13 = hdr_bloom_load_interior(bx + 1, by + 3);
        p23 = hdr_bloom_load_interior(bx + 2, by + 3); p33 = hdr_bloom_load_interior(bx + 3, by + 3);
    } else {
        p00 = hdr_bloom_load(bx + 0, by + 0, dims, clamp_edge);
        p10 = hdr_bloom_load(bx + 1, by + 0, dims, clamp_edge);
        p20 = hdr_bloom_load(bx + 2, by + 0, dims, clamp_edge);
        p30 = hdr_bloom_load(bx + 3, by + 0, dims, clamp_edge);

        p01 = hdr_bloom_load(bx + 0, by + 1, dims, clamp_edge);
        p11 = hdr_bloom_load(bx + 1, by + 1, dims, clamp_edge);
        p21 = hdr_bloom_load(bx + 2, by + 1, dims, clamp_edge);
        p31 = hdr_bloom_load(bx + 3, by + 1, dims, clamp_edge);

        p02 = hdr_bloom_load(bx + 0, by + 2, dims, clamp_edge);
        p12 = hdr_bloom_load(bx + 1, by + 2, dims, clamp_edge);
        p22 = hdr_bloom_load(bx + 2, by + 2, dims, clamp_edge);
        p32 = hdr_bloom_load(bx + 3, by + 2, dims, clamp_edge);

        p03 = hdr_bloom_load(bx + 0, by + 3, dims, clamp_edge);
        p13 = hdr_bloom_load(bx + 1, by + 3, dims, clamp_edge);
        p23 = hdr_bloom_load(bx + 2, by + 3, dims, clamp_edge);
        p33 = hdr_bloom_load(bx + 3, by + 3, dims, clamp_edge);
    }

    let s00 = hdr_bilerp2x2(p11, p21, p12, p22, w00, w10, w01, w11);
    let sn0 = hdr_bilerp2x2(p01, p11, p02, p12, w00, w10, w01, w11);
    let sp0 = hdr_bilerp2x2(p21, p31, p22, p32, w00, w10, w01, w11);
    let s0n = hdr_bilerp2x2(p10, p20, p11, p21, w00, w10, w01, w11);
    let s0p = hdr_bilerp2x2(p12, p22, p13, p23, w00, w10, w01, w11);
    let snn = hdr_bilerp2x2(p00, p10, p01, p11, w00, w10, w01, w11);
    let spn = hdr_bilerp2x2(p20, p30, p21, p31, w00, w10, w01, w11);
    let snp = hdr_bilerp2x2(p02, p12, p03, p13, w00, w10, w01, w11);
    let spp = hdr_bilerp2x2(p22, p32, p23, p33, w00, w10, w01, w11);

    return (s00 * 4.0 + (sn0 + sp0 + s0n + s0p) * 2.0 + (snn + spn + snp + spp)) * (1.0 / 16.0);
}

// Final dual Kawase 8-tap upsample from the half-resolution top bloom level `U_1` (`hdr_bloom`)
// to full pane resolution in `f32` (`low` quality tier, `TASK-S21-22`).
// Loaded purely into SSA registers (13 texels total, zero local array spill).
fn hdr_bloom_dualk_up(coord: vec2<i32>, clamp_edge: bool) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(hdr_bloom));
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

    let p10 = hdr_bloom_load(bx + 1, by + 0, dims, clamp_edge);
    let p20 = hdr_bloom_load(bx + 2, by + 0, dims, clamp_edge);
    let p01 = hdr_bloom_load(bx + 0, by + 1, dims, clamp_edge);
    let p11 = hdr_bloom_load(bx + 1, by + 1, dims, clamp_edge);
    let p21 = hdr_bloom_load(bx + 2, by + 1, dims, clamp_edge);
    let p31 = hdr_bloom_load(bx + 3, by + 1, dims, clamp_edge);
    let p02 = hdr_bloom_load(bx + 0, by + 2, dims, clamp_edge);
    let p12 = hdr_bloom_load(bx + 1, by + 2, dims, clamp_edge);
    let p22 = hdr_bloom_load(bx + 2, by + 2, dims, clamp_edge);
    let p32 = hdr_bloom_load(bx + 3, by + 2, dims, clamp_edge);
    let p13 = hdr_bloom_load(bx + 1, by + 3, dims, clamp_edge);
    let p23 = hdr_bloom_load(bx + 2, by + 3, dims, clamp_edge);
    let pc = hdr_bloom_load(bx + select(3, 0, odd_x), by + select(3, 0, odd_y), dims, clamp_edge);

    let ax_xm = hdr_bilerp2x2(p01, p11, p02, p12, w00, w10, w01, w11);
    let ax_xp = hdr_bilerp2x2(p21, p31, p22, p32, w00, w10, w01, w11);
    let ax_ym = hdr_bilerp2x2(p10, p20, p11, p21, w00, w10, w01, w11);
    let ax_yp = hdr_bilerp2x2(p12, p22, p13, p23, w00, w10, w01, w11);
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

    let d_mm = hdr_bilerp2x2(r00, r01, r10, r11, dw00, dw10, dw01, dw11);
    let d_pm = hdr_bilerp2x2(r01, r02, r11, r12, dw00, dw10, dw01, dw11);
    let d_mp = hdr_bilerp2x2(r10, r11, r20, r21, dw00, dw10, dw01, dw11);
    let d_pp = hdr_bilerp2x2(r11, r12, r21, r22, dw00, dw10, dw01, dw11);
    let dg = d_mm + d_pm + d_mp + d_pp;

    return (ax + dg * 2.0) * (1.0 / 12.0);
}

fn hdr_sample_bloom(coord: vec2<i32>) -> vec3<f32> {
    if hdr_post.params.x <= 0.0 {
        return vec3<f32>(0.0);
    }
    let mode = hdr_post.params.w;
    if mode > 1.5 {
        return hdr_bloom_dualk_up(coord, false);
    }
    return hdr_bloom_tent_up(coord, mode > 0.5);
}

@fragment
fn fs_hdr_final_msaa(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let px = u32(max(coord.x, 0));
    let py = u32(max(coord.y, 0));
    let bloom_rgb = hdr_sample_bloom(coord);
    let samples = textureNumSamples(hdr_msaa);
    if hdr_post.params.z > 0.5 && hdr_post.params.z < 1.5 {
        // Paired failing control (`HdrControl::AverageBeforeTone`, `T-HDR2`): plain-average the
        // MSAA HDR samples *before* exposure and `neutral_tone`, losing emitter-edge anti-aliasing.
        var sum_hdr = vec3<f32>(0.0);
        var any_pre_tone = false;
        for (var s = 0u; s < samples; s = s + 1u) {
            let samp = textureLoad(hdr_msaa, coord, i32(s));
            sum_hdr = sum_hdr + max(samp.rgb, vec3<f32>(0.0));
            any_pre_tone = any_pre_tone || (samp.a < 0.5);
        }
        let mean_sample = vec4<f32>(sum_hdr / f32(samples), select(1.0, 0.0, any_pre_tone));
        let dithered = hdr_dither_to_linear(shade_hdr_sample(mean_sample, bloom_rgb), px, py);
        return vec4<f32>(dithered, 1.0);
    }
    var sum_linear = vec3<f32>(0.0);
    for (var s = 0u; s < samples; s = s + 1u) {
        let samp = textureLoad(hdr_msaa, coord, i32(s));
        sum_linear = sum_linear + shade_hdr_sample(samp, bloom_rgb);
    }
    let dithered = hdr_dither_to_linear(sum_linear / f32(samples), px, py);
    return vec4<f32>(dithered, 1.0);
}

@fragment
fn fs_hdr_final_single(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let px = u32(max(coord.x, 0));
    let py = u32(max(coord.y, 0));
    let bloom_rgb = hdr_sample_bloom(coord);
    let samp = textureLoad(hdr_single, coord, 0);
    let dithered = hdr_dither_to_linear(shade_hdr_sample(samp, bloom_rgb), px, py);
    return vec4<f32>(dithered, 1.0);
}
