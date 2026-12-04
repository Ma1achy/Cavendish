// Conservative Reversed-Z depth resolve (`TASK-S25-47`, `WL-R1`): sky is 0.0 and nearer
// surfaces have larger depth in (0.0, 1.0], so taking the `min` across every sample of a
// multisampled pixel preserves 0.0 whenever any sample sees the sky and otherwise yields the
// farthest (most conservative) occluder depth across the pixel.

@group(0) @binding(0) var msaa_depth: texture_depth_multisampled_2d;
@group(0) @binding(1) var single_depth: texture_depth_2d;

@vertex
fn vs_resolve_depth(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_resolve_depth_msaa(@builtin(position) clip: vec4<f32>) -> @location(0) f32 {
    let coord = vec2<i32>(clip.xy);
    let samples = textureNumSamples(msaa_depth);
    var d = textureLoad(msaa_depth, coord, 0);
    for (var s = 1u; s < samples; s = s + 1u) {
        d = min(d, textureLoad(msaa_depth, coord, i32(s)));
    }
    return d;
}

@fragment
fn fs_resolve_depth_single(@builtin(position) clip: vec4<f32>) -> @location(0) f32 {
    return textureLoad(single_depth, vec2<i32>(clip.xy), 0);
}
