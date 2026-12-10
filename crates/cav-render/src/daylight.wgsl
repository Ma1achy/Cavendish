// Cavendish S21 / TASK-S21-02: the beauty look's daylight layer: sun and sky light in linear
// light, the Khronos PBR Neutral tone curve and distance fog to the sky's horizon colour. The
// arithmetic is `daylight.rs`'s (its twin, which the CPU tests hold to the numbers); the numbers
// come in the world uniform's `daylight` block, all zero in the data look, where every function
// here is the identity (`daylight_finish`) or never called (`daylight_light`).
//
// Appended to `world_render.wgsl` (it reads `w`); the module's other half calls these two.

const TONE_KNEE: f32 = 0.76;
const TONE_OFFSET: f32 = 0.04;
const TONE_DARK: f32 = 0.08;
const TONE_DESATURATION: f32 = 0.15;

// The light a face of unit normal `n` receives: the sun's by the cosine, plus the ambient (the
// ground's colour for a face turned down, the sky's for one turned up, linear in between, scaled by
// `ambient_scale` when baked AO is on).
fn daylight_light(n: vec3<f32>, ambient_scale: f32) -> vec3<f32> {
    let cos_sun = max(dot(n, w.daylight[1].xyz), 0.0);
    let ambient = mix(w.daylight[4].xyz, w.daylight[3].xyz, 0.5 + 0.5 * n.z);
    return w.daylight[2].xyz * cos_sun + ambient * ambient_scale;
}

// Khronos PBR Neutral on a linear colour (`daylight.rs`, `tone`).
fn daylight_tone(colour: vec3<f32>) -> vec3<f32> {
    let darkest = min(colour.r, min(colour.g, colour.b));
    var offset = TONE_OFFSET;
    if darkest < TONE_DARK {
        offset = darkest - 6.25 * darkest * darkest;
    }
    let c = colour - vec3<f32>(offset);
    let peak = max(c.r, max(c.g, c.b));
    if peak < TONE_KNEE {
        return c;
    }
    let d = 1.0 - TONE_KNEE;
    let new_peak = 1.0 - d * d / (peak + d - TONE_KNEE);
    let scaled = c * (new_peak / peak);
    let g = 1.0 - 1.0 / (TONE_DESATURATION * (peak - new_peak) + 1.0);
    return mix(scaled, vec3<f32>(new_peak), g);
}

// The pane's distance fog's share at `distance` metres from the eye along the view.
fn daylight_fog(distance: f32) -> f32 {
    return 1.0 - exp(-w.daylight[0].y * max(distance, 0.0));
}

// The last steps of the layer on a lit colour at `pos` (metres from the target): the curve, then
// (when physically based `aerial_perspective` is off) the legacy flat-horizon distance fog. When
// `aerial_perspective` is on (`aerial_is_on()`), `aerial_apply` has already applied `colour * T +
// L_inscatter` in linear light before the tone curve (`TASK-S21-29`). Returns `colour` bit for bit
// where `daylight` is off (the data look).
fn daylight_finish(colour: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
    if w.daylight[0].x < 0.5 {
        return colour;
    }
    let toned = daylight_tone(colour);
    if aerial_is_on() {
        return toned;
    }
    // Along the view: the distance to the eye, or in an orthographic view the depth.
    let to_eye = pos - w.eye.xyz;
    let distance = select(length(to_eye), dot(to_eye, w.forward.xyz), w.eye.w > 0.5);
    return mix(toned, w.daylight[5].xyz, daylight_fog(distance));
}
