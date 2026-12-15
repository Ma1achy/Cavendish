// Cavendish S21 / TASK-S21-20: emitter self-emission and the < 6 px splat-rule exclusion in
// `world_render.wgsl` (`T-BLM5`, `docs/research/bloom-and-post.md` §3.2).
//
// Concatenated into `WorldPipelines::render_source()` after `sun_shadow.wgsl` so `w`, `slots`,
// `palette` and `slot_position` are already in scope. In the data look (or unlit styles)
// `w.look.z == 0.0` AND `@binding(7)` (`emitter_palette`) binds the all-zero `emitter_dummy`, so
// `emitter_is_on()` returns `false` and `emitter_radiance` returns `vec3<f32>(0.0)`.

@group(0) @binding(7) var<uniform> emitter_palette: array<vec4<f32>, 256>;

fn emitter_is_on() -> bool {
    return w.look.z >= 0.5;
}

fn emitter_splat_threshold() -> f32 {
    return w.look.w;
}

fn emitter_use_cell_scale() -> bool {
    return w.colour.w >= 0.5;
}

fn emitter_radiance(material: u32, scale_byte: u32) -> vec3<f32> {
    if !emitter_is_on() {
        return vec3<f32>(0.0);
    }
    let entry = emitter_palette[material];
    if entry.w < 0.5 {
        return vec3<f32>(0.0);
    }
    var scale = 1.0;
    if emitter_use_cell_scale() {
        scale = f32(scale_byte) / 255.0;
    }
    return max(entry.rgb * scale, vec3<f32>(0.0));
}

fn emitter_raw_corner_clip(
    slot: Slot,
    axis: u32,
    plane: u32,
    a: u32,
    b: u32,
    width: u32,
    height: u32,
    c: vec2<u32>,
) -> vec4<f32> {
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = a + c.x * width;
    cell[(axis + 2u) % 3u] = b + c.y * height;
    let position = slot_position(slot, cell);
    return w.view_proj * vec4<f32>(position, 1.0);
}

// Returns `true` when this emitting quad's unpadded screen-space extent falls below
// `emitter_splat_threshold()` (`6.0` px in production HDR+bloom; `1.0` under
// `OnePixelFootprintOnly`; `0.0` under `NoRule` / display route), so the `"scene"` pass zeroes
// its raster colour (preserving depth and stencil) and lets `"emitter bloom splat"` deliver its
// exact flux (`radiance * area_px`) before `"emitter scene readd"` restores its visible core.
fn emitter_is_splatted(slot: Slot, word: vec2<u32>, viewport: vec2<f32>) -> bool {
    let thr = emitter_splat_threshold();
    if !emitter_is_on() || thr <= 0.0 || viewport.x <= 0.0 || viewport.y <= 0.0 {
        return false;
    }
    let material = word.y & 255u;
    let scale_byte = (word.y >> 24u) & 255u;
    let rad = emitter_radiance(material, scale_byte);
    if max(rad.r, max(rad.g, rad.b)) <= 0.0 {
        return false;
    }
    let plane = word.x & 63u;
    let a = (word.x >> 6u) & 31u;
    let b = (word.x >> 11u) & 31u;
    let width = ((word.x >> 16u) & 31u) + 1u;
    let height = ((word.x >> 21u) & 31u) + 1u;
    let face = (word.x >> 26u) & 7u;
    let axis = face / 2u;
    let p00 = emitter_raw_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(0u, 0u));
    let p10 = emitter_raw_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(1u, 0u));
    let p01 = emitter_raw_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(0u, 1u));
    let p11 = emitter_raw_corner_clip(slot, axis, plane, a, b, width, height, vec2<u32>(1u, 1u));
    if p00.w <= 1.0e-6 || p10.w <= 1.0e-6 || p01.w <= 1.0e-6 || p11.w <= 1.0e-6 {
        return false;
    }
    let to_px = vec2<f32>(0.5, -0.5) * viewport;
    let half_vp = 0.5 * viewport;
    let s00 = p00.xy / p00.w * to_px + half_vp;
    let s10 = p10.xy / p10.w * to_px + half_vp;
    let s01 = p01.xy / p01.w * to_px + half_vp;
    let s11 = p11.xy / p11.w * to_px + half_vp;
    let max_side = max(
        max(length(s10 - s00), length(s11 - s01)),
        max(length(s01 - s00), length(s11 - s10)),
    );
    return max_side < thr;
}

fn emitter_is_splat_excluded(flags: u32) -> bool {
    return (flags & 1u) != 0u;
}
