// Cavendish S21 / TASK-S21-17: the shared Khronos PBR Neutral tone curve (`daylight.rs`, `tone`)
// and `rgba16float` hue-preserving framebuffer cap (`cav_core::photometry::FRAMEBUFFER_CAP`),
// included once by `world_render`, `sky` and `hdr` so the display route's fragment shaders and the
// HDR route's per-sample final pass evaluate the exact same WGSL function with zero duplication.

const TONE_KNEE: f32 = 0.76;
const TONE_OFFSET: f32 = 0.04;
const TONE_DARK: f32 = 0.08;
const TONE_DESATURATION: f32 = 0.15;
const TONE_HDR_CAP: f32 = 60000.0;

// Khronos PBR Neutral tone curve on a linear RGB colour (`daylight.rs`, `tone`).
fn neutral_tone(colour: vec3<f32>) -> vec3<f32> {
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

// Holds a non-negative pre-exposed radiance within `rgba16float`'s finite budget (`6e4`) while
// keeping hue (`cav_core::photometry::cap_rgb`).
fn hdr_cap_rgb(colour: vec3<f32>) -> vec3<f32> {
    let m = max(colour.r, max(colour.g, colour.b));
    if m > TONE_HDR_CAP {
        return colour / m * TONE_HDR_CAP;
    }
    return colour;
}
