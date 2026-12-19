// Cavendish S21 / TASK-S21-33: Milky Way equirectangular Rgba16Float background layer evaluated
// on atmosphere-exiting sky rays inside `sky.wgsl` (`docs/research/atmosphere.md` §5.3).
//
// Bound at `@group(2)` of `SkyPipelines`. When `milky_way.params.x < 0.5` or in the data look,
// `sample_milky_way_raw` returns `vec3<f32>(0.0)` with zero texture fetches. When active, maps the
// local ENU `(east, north, up)` ray into IAU 1958 galactic coordinates `(l, b)` via
// `local_to_gal_{0,1,2}` and performs wrapped-longitude / clamped-latitude bilinear `textureLoad`
// across the `Rgba16Float` equirectangular map, scaled into pre-exposed unit whites.

const MW_PI: f32 = 3.14159265358979323846;
const MW_TAU: f32 = 6.28318530717958647692;

struct MilkyWayUniform {
    // Row 0..2 of local ENU -> IAU 1958 galactic 3x3 rotation matrix (xyz).
    local_to_gal_0: vec4<f32>,
    local_to_gal_1: vec4<f32>,
    local_to_gal_2: vec4<f32>,
    // [enabled (0/1), scale_uw (= texel_unit_uw * exposure_scale), map_width, map_height]
    params: vec4<f32>,
};

@group(2) @binding(0) var<uniform> milky_way: MilkyWayUniform;
@group(2) @binding(1) var milky_way_tex: texture_2d<f32>;

fn sample_milky_way_raw(dir: vec3<f32>) -> vec3<f32> {
    if milky_way.params.x < 0.5 {
        return vec3<f32>(0.0);
    }
    let g_raw = vec3<f32>(
        dot(milky_way.local_to_gal_0.xyz, dir),
        dot(milky_way.local_to_gal_1.xyz, dir),
        dot(milky_way.local_to_gal_2.xyz, dir),
    );
    let g_len = length(g_raw);
    var g = vec3<f32>(1.0, 0.0, 0.0);
    if g_len > 1.0e-12 {
        g = g_raw / g_len;
    }
    var l_rad = 0.0;
    if (g.x * g.x + g.y * g.y) > 1.0e-20 {
        l_rad = atan2(g.y, g.x);
    }
    let u = fract(0.5 + l_rad / MW_TAU);
    let v = clamp(0.5 - asin(clamp(g.z, -1.0, 1.0)) / MW_PI, 0.0, 1.0);

    let mw_w = max(i32(milky_way.params.z), 1);
    let mw_h = max(i32(milky_way.params.w), 1);
    let px = u * f32(mw_w) - 0.5;
    let py = v * f32(mw_h) - 0.5;
    let ix0_raw = i32(floor(px));
    let iy0_raw = i32(floor(py));
    let fx = clamp(px - f32(ix0_raw), 0.0, 1.0);
    let fy = clamp(py - f32(iy0_raw), 0.0, 1.0);
    let ix0 = ((ix0_raw % mw_w) + mw_w) % mw_w;
    let ix1 = (ix0 + 1) % mw_w;
    let iy0 = clamp(iy0_raw, 0, mw_h - 1);
    let iy1 = clamp(iy0_raw + 1, 0, mw_h - 1);

    let c00 = textureLoad(milky_way_tex, vec2<i32>(ix0, iy0), 0).xyz;
    let c10 = textureLoad(milky_way_tex, vec2<i32>(ix1, iy0), 0).xyz;
    let c01 = textureLoad(milky_way_tex, vec2<i32>(ix0, iy1), 0).xyz;
    let c11 = textureLoad(milky_way_tex, vec2<i32>(ix1, iy1), 0).xyz;
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bot = c01 * (1.0 - fx) + c11 * fx;
    let tex_rgb = max(top * (1.0 - fy) + bot * fy, vec3<f32>(0.0));
    return tex_rgb * milky_way.params.y;
}
