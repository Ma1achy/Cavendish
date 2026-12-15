// Cavendish S21 / TASK-S21-23: half-resolution bilinear upsample and additive composite of
// volumetric haze onto the scene render target (HDR `Rgba16Float` before `hdr resolve` or
// display-route `Rgba8UnormSrgb`).

@group(0) @binding(0) var haze_tex: texture_2d<f32>;

@vertex
fn vs_haze_comp(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn haze_load(x: i32, y: i32, dims: vec2<i32>) -> vec3<f32> {
    let cx = clamp(x, 0, dims.x - 1);
    let cy = clamp(y, 0, dims.y - 1);
    return max(textureLoad(haze_tex, vec2<i32>(cx, cy), 0).rgb, vec3<f32>(0.0));
}

@fragment
fn fs_haze_comp(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(haze_tex));
    let p = clip.xy * 0.5 - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);

    let c00 = haze_load(i0.x, i0.y, dims);
    let c10 = haze_load(i0.x + 1, i0.y, dims);
    let c01 = haze_load(i0.x, i0.y + 1, dims);
    let c11 = haze_load(i0.x + 1, i0.y + 1, dims);

    let top = mix(c00, c10, f.x);
    let bot = mix(c01, c11, f.x);
    let rgb = mix(top, bot, f.y);
    return vec4<f32>(max(rgb, vec3<f32>(0.0)), 0.0);
}
