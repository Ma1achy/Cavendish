// Cavendish S25 (`TASK-S25-51`, `WL-O2`, Opt Wave 8G2): unfilterable `r32float` conservative min-depth
// Hi-Z mip-0 depth resolve and fused multi-mip workgroup pyramid downsampler (`textureLoad` /
// `textureStore` only, core WebGPU compatible). Resolving MSAA/single-sample scene depth directly
// into mip 0 at the start of the Hi-Z compute pass avoids a separate fullscreen render pass and
// preserves `0.0` sky whenever any sample sees sky (`min` in Reversed-Z).
//
// Fusing up to 4 mips per compute dispatch (`cs_hiz_downsample_2`..`cs_hiz_downsample_4`) cuts
// 1080p Hi-Z downsampling from 10 serialized dispatches (with full barrier stalls between every mip)
// to 3 dispatches using <= 1.25 KiB of `var<workgroup>` tile memory (`<= 4` write-only storage
// textures per dispatch, uniform `workgroupBarrier()`, zero extensions). When any source axis is
// odd, the border texel reduces 3 texels (`2x2`, `3x2`, `2x3`, or `3x3`) identically to
// `world::hiz_downsample_cpu`.

@group(0) @binding(0) var src_mip: texture_2d<f32>;
@group(0) @binding(1) var dst_mip: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var msaa_depth: texture_depth_multisampled_2d;
@group(0) @binding(3) var single_depth: texture_depth_2d;
@group(0) @binding(4) var dst_mip1: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dst_mip2: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var dst_mip3: texture_storage_2d<r32float, write>;

var<workgroup> wg_tile: array<f32, 256>;
var<workgroup> wg_tile_b: array<f32, 64>;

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

fn hiz_reduce_src(gx: u32, gy: u32, src_size: vec2<u32>, dst_size: vec2<u32>) -> f32 {
    let sx0 = i32(gx * 2u);
    let sy0 = i32(gy * 2u);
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

    let odd_x = ((src_size.x & 1u) != 0u) && ((gx + 1u) == dst_size.x) && ((sx0 + 2) <= max_x);
    let odd_y = ((src_size.y & 1u) != 0u) && ((gy + 1u) == dst_size.y) && ((sy0 + 2) <= max_y);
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
    return d;
}

fn hiz_reduce_wg_a(
    lx: u32,
    ly: u32,
    gx: u32,
    gy: u32,
    src_lw: u32,
    src_lh: u32,
    src_full: vec2<u32>,
    dst_full: vec2<u32>,
) -> f32 {
    let sx0 = lx * 2u;
    let sy0 = ly * 2u;
    let max_lx = src_lw - 1u;
    let max_ly = src_lh - 1u;
    let sx1 = min(sx0 + 1u, max_lx);
    let sy1 = min(sy0 + 1u, max_ly);

    var d = min(
        min(wg_tile[sy0 * 16u + sx0], wg_tile[sy0 * 16u + sx1]),
        min(wg_tile[sy1 * 16u + sx0], wg_tile[sy1 * 16u + sx1]),
    );
    let odd_x = ((src_full.x & 1u) != 0u) && ((gx + 1u) == dst_full.x) && ((sx0 + 2u) <= max_lx);
    let odd_y = ((src_full.y & 1u) != 0u) && ((gy + 1u) == dst_full.y) && ((sy0 + 2u) <= max_ly);
    if odd_x {
        let sx2 = sx0 + 2u;
        d = min(d, min(wg_tile[sy0 * 16u + sx2], wg_tile[sy1 * 16u + sx2]));
    }
    if odd_y {
        let sy2 = sy0 + 2u;
        d = min(d, min(wg_tile[sy2 * 16u + sx0], wg_tile[sy2 * 16u + sx1]));
    }
    if odd_x && odd_y {
        d = min(d, wg_tile[(sy0 + 2u) * 16u + (sx0 + 2u)]);
    }
    return d;
}

fn hiz_reduce_wg_b(
    lx: u32,
    ly: u32,
    gx: u32,
    gy: u32,
    src_lw: u32,
    src_lh: u32,
    src_full: vec2<u32>,
    dst_full: vec2<u32>,
) -> f32 {
    let sx0 = lx * 2u;
    let sy0 = ly * 2u;
    let max_lx = src_lw - 1u;
    let max_ly = src_lh - 1u;
    let sx1 = min(sx0 + 1u, max_lx);
    let sy1 = min(sy0 + 1u, max_ly);

    var d = min(
        min(wg_tile_b[sy0 * 8u + sx0], wg_tile_b[sy0 * 8u + sx1]),
        min(wg_tile_b[sy1 * 8u + sx0], wg_tile_b[sy1 * 8u + sx1]),
    );
    let odd_x = ((src_full.x & 1u) != 0u) && ((gx + 1u) == dst_full.x) && ((sx0 + 2u) <= max_lx);
    let odd_y = ((src_full.y & 1u) != 0u) && ((gy + 1u) == dst_full.y) && ((sy0 + 2u) <= max_ly);
    if odd_x {
        let sx2 = sx0 + 2u;
        d = min(d, min(wg_tile_b[sy0 * 8u + sx2], wg_tile_b[sy1 * 8u + sx2]));
    }
    if odd_y {
        let sy2 = sy0 + 2u;
        d = min(d, min(wg_tile_b[sy2 * 8u + sx0], wg_tile_b[sy2 * 8u + sx1]));
    }
    if odd_x && odd_y {
        d = min(d, wg_tile_b[(sy0 + 2u) * 8u + (sx0 + 2u)]);
    }
    return d;
}

@compute @workgroup_size(8, 8)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_mip);
    if gid.x >= dst_size.x || gid.y >= dst_size.y {
        return;
    }
    let src_size = textureDimensions(src_mip);
    let d = hiz_reduce_src(gid.x, gid.y, src_size, dst_size);
    textureStore(dst_mip, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn cs_hiz_downsample_2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let s0_size = textureDimensions(src_mip);
    let d1_size = textureDimensions(dst_mip);
    let d2_size = textureDimensions(dst_mip1);

    let base1 = wg_id.xy * 2u;
    let end1 = vec2<u32>(
        select((wg_id.x + 1u) * 2u, d1_size.x, (wg_id.x + 1u) == d2_size.x),
        select((wg_id.y + 1u) * 2u, d1_size.y, (wg_id.y + 1u) == d2_size.y),
    );
    let lw1 = end1.x - base1.x;
    let lh1 = end1.y - base1.y;
    if lid.x < lw1 && lid.y < lh1 {
        let gx = base1.x + lid.x;
        let gy = base1.y + lid.y;
        let d = hiz_reduce_src(gx, gy, s0_size, d1_size);
        wg_tile[lid.y * 16u + lid.x] = d;
        textureStore(dst_mip, vec2<i32>(i32(gx), i32(gy)), vec4<f32>(d, 0.0, 0.0, 1.0));
    }
    workgroupBarrier();

    if lid.x == 0u && lid.y == 0u {
        let d2 = hiz_reduce_wg_a(0u, 0u, wg_id.x, wg_id.y, lw1, lh1, d1_size, d2_size);
        textureStore(dst_mip1, vec2<i32>(i32(wg_id.x), i32(wg_id.y)), vec4<f32>(d2, 0.0, 0.0, 1.0));
    }
}

@compute @workgroup_size(8, 8)
fn cs_hiz_downsample_3(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let s0_size = textureDimensions(src_mip);
    let d1_size = textureDimensions(dst_mip);
    let d2_size = textureDimensions(dst_mip1);
    let d3_size = textureDimensions(dst_mip2);

    let base1 = wg_id.xy * 4u;
    let end1 = vec2<u32>(
        select((wg_id.x + 1u) * 4u, d1_size.x, (wg_id.x + 1u) == d3_size.x),
        select((wg_id.y + 1u) * 4u, d1_size.y, (wg_id.y + 1u) == d3_size.y),
    );
    let lw1 = end1.x - base1.x;
    let lh1 = end1.y - base1.y;
    if lid.x < lw1 && lid.y < lh1 {
        let gx = base1.x + lid.x;
        let gy = base1.y + lid.y;
        let d = hiz_reduce_src(gx, gy, s0_size, d1_size);
        wg_tile[lid.y * 16u + lid.x] = d;
        textureStore(dst_mip, vec2<i32>(i32(gx), i32(gy)), vec4<f32>(d, 0.0, 0.0, 1.0));
    }
    workgroupBarrier();

    let base2 = wg_id.xy * 2u;
    let end2 = vec2<u32>(
        select((wg_id.x + 1u) * 2u, d2_size.x, (wg_id.x + 1u) == d3_size.x),
        select((wg_id.y + 1u) * 2u, d2_size.y, (wg_id.y + 1u) == d3_size.y),
    );
    let lw2 = end2.x - base2.x;
    let lh2 = end2.y - base2.y;
    if lid.x < lw2 && lid.y < lh2 {
        let gx2 = base2.x + lid.x;
        let gy2 = base2.y + lid.y;
        let d2 = hiz_reduce_wg_a(lid.x, lid.y, gx2, gy2, lw1, lh1, d1_size, d2_size);
        wg_tile_b[lid.y * 8u + lid.x] = d2;
        textureStore(dst_mip1, vec2<i32>(i32(gx2), i32(gy2)), vec4<f32>(d2, 0.0, 0.0, 1.0));
    }
    workgroupBarrier();

    if lid.x == 0u && lid.y == 0u {
        let d3 = hiz_reduce_wg_b(0u, 0u, wg_id.x, wg_id.y, lw2, lh2, d2_size, d3_size);
        textureStore(dst_mip2, vec2<i32>(i32(wg_id.x), i32(wg_id.y)), vec4<f32>(d3, 0.0, 0.0, 1.0));
    }
}

@compute @workgroup_size(8, 8)
fn cs_hiz_downsample_4(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let s0_size = textureDimensions(src_mip);
    let d1_size = textureDimensions(dst_mip);
    let d2_size = textureDimensions(dst_mip1);
    let d3_size = textureDimensions(dst_mip2);
    let d4_size = textureDimensions(dst_mip3);

    let base1 = wg_id.xy * 8u;
    let end1 = vec2<u32>(
        select((wg_id.x + 1u) * 8u, d1_size.x, (wg_id.x + 1u) == d4_size.x),
        select((wg_id.y + 1u) * 8u, d1_size.y, (wg_id.y + 1u) == d4_size.y),
    );
    let lw1 = end1.x - base1.x;
    let lh1 = end1.y - base1.y;
    let nx = select(1u, 2u, lw1 > 8u);
    let ny = select(1u, 2u, lh1 > 8u);
    for (var oy = 0u; oy < ny; oy = oy + 1u) {
        for (var ox = 0u; ox < nx; ox = ox + 1u) {
            let lx = ox * 8u + lid.x;
            let ly = oy * 8u + lid.y;
            if lx < lw1 && ly < lh1 {
                let gx = base1.x + lx;
                let gy = base1.y + ly;
                let d = hiz_reduce_src(gx, gy, s0_size, d1_size);
                wg_tile[ly * 16u + lx] = d;
                textureStore(dst_mip, vec2<i32>(i32(gx), i32(gy)), vec4<f32>(d, 0.0, 0.0, 1.0));
            }
        }
    }
    workgroupBarrier();

    let base2 = wg_id.xy * 4u;
    let end2 = vec2<u32>(
        select((wg_id.x + 1u) * 4u, d2_size.x, (wg_id.x + 1u) == d4_size.x),
        select((wg_id.y + 1u) * 4u, d2_size.y, (wg_id.y + 1u) == d4_size.y),
    );
    let lw2 = end2.x - base2.x;
    let lh2 = end2.y - base2.y;
    if lid.x < lw2 && lid.y < lh2 {
        let gx2 = base2.x + lid.x;
        let gy2 = base2.y + lid.y;
        let d2 = hiz_reduce_wg_a(lid.x, lid.y, gx2, gy2, lw1, lh1, d1_size, d2_size);
        wg_tile_b[lid.y * 8u + lid.x] = d2;
        textureStore(dst_mip1, vec2<i32>(i32(gx2), i32(gy2)), vec4<f32>(d2, 0.0, 0.0, 1.0));
    }
    workgroupBarrier();

    let base3 = wg_id.xy * 2u;
    let end3 = vec2<u32>(
        select((wg_id.x + 1u) * 2u, d3_size.x, (wg_id.x + 1u) == d4_size.x),
        select((wg_id.y + 1u) * 2u, d3_size.y, (wg_id.y + 1u) == d4_size.y),
    );
    let lw3 = end3.x - base3.x;
    let lh3 = end3.y - base3.y;
    if lid.x < lw3 && lid.y < lh3 {
        let gx3 = base3.x + lid.x;
        let gy3 = base3.y + lid.y;
        let d3 = hiz_reduce_wg_b(lid.x, lid.y, gx3, gy3, lw2, lh2, d2_size, d3_size);
        wg_tile[lid.y * 16u + lid.x] = d3;
        textureStore(dst_mip2, vec2<i32>(i32(gx3), i32(gy3)), vec4<f32>(d3, 0.0, 0.0, 1.0));
    }
    workgroupBarrier();

    if lid.x == 0u && lid.y == 0u {
        let d4 = hiz_reduce_wg_a(0u, 0u, wg_id.x, wg_id.y, lw3, lh3, d3_size, d4_size);
        textureStore(dst_mip3, vec2<i32>(i32(wg_id.x), i32(wg_id.y)), vec4<f32>(d4, 0.0, 0.0, 1.0));
    }
}
