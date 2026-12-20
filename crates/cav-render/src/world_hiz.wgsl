// Cavendish S25 (`TASK-S25-51`, `WL-O2`): unfilterable `r32float` conservative min-depth Hi-Z
// mip-0 depth resolve and mip-pyramid downsampler (`textureLoad` / `textureStore` only, core WebGPU
// compatible). Resolving MSAA/single-sample scene depth directly into mip 0 at the start of the
// Hi-Z compute pass avoids a separate fullscreen render pass and preserves `0.0` sky whenever any
// sample sees sky (`min` in Reversed-Z). When the source width or height is odd, the border texel
// reduces 3 texels along the odd axis (`2x2`, `3x2`, `2x3`, or `3x3`) so no far-depth texel on the
// border is ever dropped.

@group(0) @binding(0) var src_mip: texture_2d<f32>;
@group(0) @binding(1) var dst_mip: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var msaa_depth: texture_depth_multisampled_2d;
@group(0) @binding(3) var single_depth: texture_depth_2d;

@compute @workgroup_size(8, 8)
fn cs_hiz_resolve_msaa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_mip);
    if gid.x >= dst_size.x || gid.y >= dst_size.y {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let samples = textureNumSamples(msaa_depth);
    var d = textureLoad(msaa_depth, coord, 0);
    for (var s = 1u; s < samples; s = s + 1u) {
        d = min(d, textureLoad(msaa_depth, coord, i32(s)));
    }
    textureStore(dst_mip, coord, vec4<f32>(d, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn cs_hiz_resolve_single(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_mip);
    if gid.x >= dst_size.x || gid.y >= dst_size.y {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let d = textureLoad(single_depth, coord, 0);
    textureStore(dst_mip, coord, vec4<f32>(d, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_mip);
    if gid.x >= dst_size.x || gid.y >= dst_size.y {
        return;
    }
    let src_size = textureDimensions(src_mip);
    let sx0 = i32(gid.x * 2u);
    let sy0 = i32(gid.y * 2u);
    let max_x = i32(src_size.x) - 1;
    let max_y = i32(src_size.y) - 1;
    let sx1 = min(sx0 + 1, max_x);
    let sy1 = min(sy0 + 1, max_y);

    var d = min(
        min(
            textureLoad(src_mip, vec2<i32>(sx0, sy0), 0).x,
            textureLoad(src_mip, vec2<i32>(sx1, sy0), 0).x,
        ),
        min(
            textureLoad(src_mip, vec2<i32>(sx0, sy1), 0).x,
            textureLoad(src_mip, vec2<i32>(sx1, sy1), 0).x,
        ),
    );

    let odd_x = ((src_size.x & 1u) != 0u) && (gid.x + 1u == dst_size.x) && (sx0 + 2 <= max_x);
    let odd_y = ((src_size.y & 1u) != 0u) && (gid.y + 1u == dst_size.y) && (sy0 + 2 <= max_y);
    if odd_x {
        let sx2 = sx0 + 2;
        d = min(
            d,
            min(
                textureLoad(src_mip, vec2<i32>(sx2, sy0), 0).x,
                textureLoad(src_mip, vec2<i32>(sx2, sy1), 0).x,
            ),
        );
    }
    if odd_y {
        let sy2 = sy0 + 2;
        d = min(
            d,
            min(
                textureLoad(src_mip, vec2<i32>(sx0, sy2), 0).x,
                textureLoad(src_mip, vec2<i32>(sx1, sy2), 0).x,
            ),
        );
    }
    if odd_x && odd_y {
        d = min(d, textureLoad(src_mip, vec2<i32>(sx0 + 2, sy0 + 2), 0).x);
    }

    textureStore(dst_mip, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 1.0));
}
