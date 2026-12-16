// Cavendish S21 / TASK-S21-35: depth-aware bilateral upsample and alpha-over composite of the
// half-resolution C2 volumetric clouds (`clouds_march.wgsl`) onto the scene render target
// (linear `Rgba16Float` before `hdr resolve`, or display-route `Rgba8UnormSrgb`).
//
// Concatenated after `tone.wgsl` (`neutral_tone`).

struct CloudCompositeUniform {
    // [inv_full_width, inv_full_height, tone_in_comp (1.0 display, 0.0 HDR), 0.0]
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> comp_u: CloudCompositeUniform;
@group(0) @binding(1) var clouds_half_tex: texture_2d<f32>;
@group(0) @binding(2) var comp_resolved_depth: texture_2d<f32>;

@vertex
fn vs_clouds_comp(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn clouds_half_depth_min(hx: i32, hy: i32, full_max: vec2<i32>) -> f32 {
    let base_px = vec2<i32>(hx * 2, hy * 2);
    let d00 = textureLoad(comp_resolved_depth, clamp(base_px, vec2<i32>(0), full_max), 0).r;
    let d10 = textureLoad(comp_resolved_depth, clamp(base_px + vec2<i32>(1, 0), vec2<i32>(0), full_max), 0).r;
    let d01 = textureLoad(comp_resolved_depth, clamp(base_px + vec2<i32>(0, 1), vec2<i32>(0), full_max), 0).r;
    let d11 = textureLoad(comp_resolved_depth, clamp(base_px + vec2<i32>(1, 1), vec2<i32>(0), full_max), 0).r;
    return min(min(d00, d10), min(d01, d11));
}

fn clouds_bilat_tap(
    hx: i32,
    hy: i32,
    half_dims: vec2<i32>,
    full_max: vec2<i32>,
    d_full: f32,
    w_bilin: f32,
) -> vec4<f32> {
    let cx = clamp(hx, 0, half_dims.x - 1);
    let cy = clamp(hy, 0, half_dims.y - 1);
    let val = textureLoad(clouds_half_tex, vec2<i32>(cx, cy), 0);
    let d_half = clouds_half_depth_min(cx, cy, full_max);
    let w_depth = 1.0 / (1.0 + abs(d_full - d_half) * 4000.0);
    let w = w_bilin * w_depth;
    return vec4<f32>(val.xyz * w, val.w * w);
}

fn clouds_bilat_weight(
    hx: i32,
    hy: i32,
    half_dims: vec2<i32>,
    full_max: vec2<i32>,
    d_full: f32,
    w_bilin: f32,
) -> f32 {
    let cx = clamp(hx, 0, half_dims.x - 1);
    let cy = clamp(hy, 0, half_dims.y - 1);
    let d_half = clouds_half_depth_min(cx, cy, full_max);
    return w_bilin / (1.0 + abs(d_full - d_half) * 4000.0);
}

@fragment
fn fs_clouds_comp(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let half_dims = vec2<i32>(textureDimensions(clouds_half_tex));
    let full_dims = vec2<i32>(textureDimensions(comp_resolved_depth));
    let full_max = full_dims - vec2<i32>(1);
    let full_coord = clamp(vec2<i32>(clip.xy), vec2<i32>(0), full_max);
    let d_full = textureLoad(comp_resolved_depth, full_coord, 0).r;

    let p = clip.xy * 0.5 - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);

    let wb00 = (1.0 - f.x) * (1.0 - f.y);
    let wb10 = f.x * (1.0 - f.y);
    let wb01 = (1.0 - f.x) * f.y;
    let wb11 = f.x * f.y;

    let a00 = clouds_bilat_tap(i0.x, i0.y, half_dims, full_max, d_full, wb00);
    let a10 = clouds_bilat_tap(i0.x + 1, i0.y, half_dims, full_max, d_full, wb10);
    let a01 = clouds_bilat_tap(i0.x, i0.y + 1, half_dims, full_max, d_full, wb01);
    let a11 = clouds_bilat_tap(i0.x + 1, i0.y + 1, half_dims, full_max, d_full, wb11);

    let w00 = clouds_bilat_weight(i0.x, i0.y, half_dims, full_max, d_full, wb00);
    let w10 = clouds_bilat_weight(i0.x + 1, i0.y, half_dims, full_max, d_full, wb10);
    let w01 = clouds_bilat_weight(i0.x, i0.y + 1, half_dims, full_max, d_full, wb01);
    let w11 = clouds_bilat_weight(i0.x + 1, i0.y + 1, half_dims, full_max, d_full, wb11);

    let sum_w = max(w00 + w10 + w01 + w11, 1.0e-5);
    let res = (a00 + a10 + a01 + a11) / sum_w;
    var l_cloud = max(res.xyz, vec3<f32>(0.0));
    let t_cloud = clamp(res.w, 0.0, 1.0);
    if comp_u.params.z >= 0.5 && t_cloud < 0.9999 {
        l_cloud = max(neutral_tone(l_cloud), vec3<f32>(0.0));
    }
    return vec4<f32>(l_cloud, t_cloud);
}
