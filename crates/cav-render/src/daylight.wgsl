// Cavendish S21 / TASK-S21-02, TASK-S21-17: the beauty look's daylight layer: sun and sky light in
// linear light, the shared Khronos PBR Neutral tone curve (`tone.wgsl`, `neutral_tone`) and
// distance fog to the sky's horizon colour. The arithmetic is `daylight.rs`'s (its twin, which the
// CPU tests hold to the numbers); the numbers come in the world uniform's `daylight` block, all
// zero in the data look, where every function here is the identity (`daylight_finish`) or never
// called (`daylight_light`).
//
// Appended to `world_render.wgsl` after `tone.wgsl` (it reads `w`); `shade` and `shade_quad` call
// these functions.

// The light a face of unit normal `n` receives: the sun's by the cosine (scaled by `sun_vis` in
// `[0, 1]` from `sun_shadow.wgsl`), plus the ambient (the ground's colour for a face turned down,
// the sky's for one turned up, linear in between, scaled by `ambient_scale` when baked AO is on).
fn daylight_light_shadowed(n: vec3<f32>, ambient_scale: f32, sun_vis: f32) -> vec3<f32> {
    let cos_sun = max(dot(n, w.daylight[1].xyz), 0.0) * sun_vis;
    let ambient = mix(w.daylight[4].xyz, w.daylight[3].xyz, 0.5 + 0.5 * n.z);
    return w.daylight[2].xyz * cos_sun + ambient * ambient_scale;
}

fn daylight_light(n: vec3<f32>, ambient_scale: f32) -> vec3<f32> {
    return daylight_light_shadowed(n, ambient_scale, 1.0);
}

// The pane's distance fog's share at `distance` metres from the eye along the view.
fn daylight_fog(distance: f32) -> f32 {
    return 1.0 - exp(-w.daylight[0].y * max(distance, 0.0));
}

// The last steps of the layer on a lit colour at `pos` (metres from the target) in the display
// route: the shared `neutral_tone` curve, then (when physically based `aerial_perspective` is off)
// the legacy flat-horizon distance fog. When `aerial_perspective` is on (`aerial_is_on()`),
// `aerial_apply` has already applied `colour * T + L_inscatter` in linear light before the tone
// curve (`TASK-S21-29`). Returns `colour` bit for bit where `daylight` is off (the data look).
fn daylight_finish(colour: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
    if w.daylight[0].x < 0.5 {
        return colour;
    }
    let toned = neutral_tone(colour);
    if aerial_is_on() {
        return toned;
    }
    // Along the view: the distance to the eye, or in an orthographic view the depth.
    let to_eye = pos - w.eye.xyz;
    let distance = select(length(to_eye), dot(to_eye, w.forward.xyz), w.eye.w > 0.5);
    return mix(toned, w.daylight[5].xyz, daylight_fog(distance));
}

// Route-aware finish for `shade_quad` (`TASK-S21-17`):
//   - Display route (`w.daylight[0].z < 0.5`): `vec4(daylight_finish(colour, pos), 1.0)` (identical
//     to pre-`TASK-S21-17`, bit for bit).
//   - HDR route (`w.daylight[0].z >= 0.5`): writes hue-capped linear radiance with `alpha = 0.0`
//     (marking pre-tone HDR samples so `hdr.wgsl`'s final pass applies `expo_final` and
//     `neutral_tone` per MSAA sample, never twice). When legacy flat-horizon fog (`fog_density > 0`
//     with `aerial_perspective` off) is requested, `horizon` is post-tone (`TASK-S21-02` C5), so
//     the curve + fog run here and `alpha = 1.0` tells the final pass not to tone-map again.
fn daylight_finish_rgba(colour: vec3<f32>, pos: vec3<f32>) -> vec4<f32> {
    if w.daylight[0].x < 0.5 {
        return vec4<f32>(colour, 1.0);
    }
    if w.daylight[0].z >= 0.5 {
        let capped = hdr_cap_rgb(max(colour, vec3<f32>(0.0)));
        if aerial_is_on() || w.daylight[0].y <= 0.0 {
            return vec4<f32>(capped, 0.0);
        }
        let to_eye = pos - w.eye.xyz;
        let distance = select(length(to_eye), dot(to_eye, w.forward.xyz), w.eye.w > 0.5);
        return vec4<f32>(mix(neutral_tone(capped), w.daylight[5].xyz, daylight_fog(distance)), 1.0);
    }
    return vec4<f32>(daylight_finish(colour, pos), 1.0);
}
