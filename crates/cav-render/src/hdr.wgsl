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
    // w: unused (0.0).
    params: vec4<f32>,
};

@group(0) @binding(0) var hdr_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(1) var hdr_single: texture_2d<f32>;
@group(0) @binding(2) var hdr_bloom: texture_2d<f32>;
@group(0) @binding(3) var<uniform> hdr_post: HdrFinalUniform;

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
    if control > 4.5 && control < 5.5 {
        // Paired failing control (`HdrControl::ExposureAfterCurve`, `T-EXP1`): tone-map first,
        // then multiply by `2^EV`, failing the linear doubling test and clipping highlights.
        var toned = mixed;
        if needs_tone {
            toned = neutral_tone(mixed);
        }
        let after = max(expo_final(toned, hdr_post.expo), vec3<f32>(0.0));
        return clamp(after, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    var exposed = mixed;
    if !(control > 3.5 && control < 4.5) {
        exposed = max(expo_final(mixed, hdr_post.expo), vec3<f32>(0.0));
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

@fragment
fn fs_hdr_final_msaa(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    var bloom_rgb = vec3<f32>(0.0);
    if hdr_post.params.x > 0.0 {
        bloom_rgb = max(textureLoad(hdr_bloom, coord, 0).rgb, vec3<f32>(0.0));
    }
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
        return vec4<f32>(shade_hdr_sample(mean_sample, bloom_rgb), 1.0);
    }
    var sum_linear = vec3<f32>(0.0);
    for (var s = 0u; s < samples; s = s + 1u) {
        let samp = textureLoad(hdr_msaa, coord, i32(s));
        sum_linear = sum_linear + shade_hdr_sample(samp, bloom_rgb);
    }
    return vec4<f32>(sum_linear / f32(samples), 1.0);
}

@fragment
fn fs_hdr_final_single(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    var bloom_rgb = vec3<f32>(0.0);
    if hdr_post.params.x > 0.0 {
        bloom_rgb = max(textureLoad(hdr_bloom, coord, 0).rgb, vec3<f32>(0.0));
    }
    let samp = textureLoad(hdr_single, coord, 0);
    return vec4<f32>(shade_hdr_sample(samp, bloom_rgb), 1.0);
}
