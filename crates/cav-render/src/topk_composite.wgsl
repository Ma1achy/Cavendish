// Cavendish S21 / TASK-S21-14: Rung 4 (`EmissiveQuality::TopK`) depth-aware 3x3 spatial filter
// and premultiplied composite onto the scene target.

@group(0) @binding(0) var topk_tex: texture_2d<f32>;
@group(0) @binding(1) var resolved_depth: texture_2d<f32>;

@vertex
fn vs_topk_comp(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_topk_comp(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let full_dims = vec2<i32>(textureDimensions(resolved_depth));
    let full_px = clamp(vec2<i32>(clip.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
    let d0 = textureLoad(resolved_depth, full_px, 0).r;
    if d0 <= 0.0 {
        return vec4<f32>(0.0);
    }

    let half_dims = vec2<i32>(textureDimensions(topk_tex));
    let center = clamp(vec2<i32>(clip.xy * 0.5), vec2<i32>(0), half_dims - vec2<i32>(1));

    var acc = vec4<f32>(0.0);
    var w_sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let hp = clamp(center + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let fp = clamp(hp * 2, vec2<i32>(0), full_dims - vec2<i32>(1));
            let d = textureLoad(resolved_depth, fp, 0).r;
            let rel_d = abs(d - d0) / max(d0, 1.0e-5);
            let w = select(0.0, 1.0 / (1.0 + rel_d * 25.0), d > 0.0);
            acc = acc + w * textureLoad(topk_tex, hp, 0);
            w_sum = w_sum + w;
        }
    }
    if w_sum <= 1.0e-5 {
        return vec4<f32>(0.0);
    }
    let out_val = acc / w_sum;
    return vec4<f32>(max(out_val.rgb, vec3<f32>(0.0)), clamp(out_val.a, 0.0, 0.65));
}
