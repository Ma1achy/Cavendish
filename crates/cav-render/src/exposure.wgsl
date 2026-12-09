// The photometric exposure of the look (TASK-S21-27, docs/research/atmosphere.md section 2 and 8.2).
//
// The light carries the exposure: the CPU multiplies the sun, sky, Moon and glow colours by the
// pre-exposure `P = 2^e_p` (a function of the sky state, cav_core::photometry::PreExposure) before they
// reach a uniform, so an `rgba16float` target holds a day and a night. This file holds what the
// shaders do with it: the cap on what a framebuffer may hold, and, in the final pass, the exposure
// value's multiply and the night tone. The Rust twin is cav_core::photometry (cap_rgb, night_tone,
// exposed); a gpu test holds the two equal. Every name begins `expo_` or `EXPO_` so the file can be
// appended to any module. The inputs are finite, non-negative linear radiances in unit whites (the
// CPU validates what it uploads); NaN is not handled here.

/// What the final pass reads, 16 bytes (`ExposureUniform` in exposure.rs): the pre-exposure `P`, the
/// final pass's `2^EV`, the cd/m2 of a stored value of 1.0 (the unit white's cd/m2 over `P`), and 1.0
/// when the night tone is on (0.0 off).
struct ExposureUniform {
    pre: f32,
    ev: f32,
    cd_per_stored: f32,
    night: f32,
}

/// The most a framebuffer value may hold (cav_core::photometry::FRAMEBUFFER_CAP).
const EXPO_CAP: f32 = 60000.0;
/// Scene luminance, cd/m2, at and below which the night tone is fully on (SCOTOPIC_CD_M2).
const EXPO_SCOTOPIC: f32 = 0.01;
/// Scene luminance, cd/m2, at and above which the night tone does nothing (MESOPIC_CD_M2).
const EXPO_MESOPIC: f32 = 3.0;
/// The colour a grey becomes in full rod vision, relative to its luminance (NIGHT_TINT).
const EXPO_TINT: vec3<f32> = vec3<f32>(0.87781, 1.00174, 1.34254);
/// Rec. 709 luminance weights (LUMA).
const EXPO_LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

/// A colour before the pre-exposure, times `P` (for a shader that makes a light's colour on the GPU).
fn expo_pre(c: vec3<f32>, e: ExposureUniform) -> vec3<f32> {
    return c * e.pre;
}

/// Holds a pre-exposed radiance to what `rgba16float` carries: if the largest channel is over the
/// cap all three are scaled together so it equals the cap (the hue is kept). The sun's flux is not
/// lost: the bloom gets it from the CPU, uncapped.
fn expo_cap(c: vec3<f32>) -> vec3<f32> {
    let m = max(c.x, max(c.y, c.z));
    if (m > EXPO_CAP) {
        return c / m * EXPO_CAP;
    }
    return c;
}

/// The weight of the night tone at a scene luminance in cd/m2: 1 at and below the scotopic floor, 0
/// at and above the mesopic ceiling, a smoothstep of the logarithm between.
fn expo_night_weight(cd: f32) -> f32 {
    if (cd >= EXPO_MESOPIC) {
        return 0.0;
    }
    if (cd <= EXPO_SCOTOPIC) {
        return 1.0;
    }
    let t = clamp(log(cd / EXPO_SCOTOPIC) / log(EXPO_MESOPIC / EXPO_SCOTOPIC), 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

/// The night tone of an exposed colour whose scene luminance is `cd` cd/m2: `night` 0.0 or a bright
/// scene returns `c` unchanged; otherwise `c` moves by the weight to its luminance times the tint.
fn expo_night_tone(c: vec3<f32>, cd: f32, night: f32) -> vec3<f32> {
    if (night < 0.5) {
        return c;
    }
    let w = expo_night_weight(cd);
    if (w == 0.0) {
        return c;
    }
    let y = dot(c, EXPO_LUMA);
    return c + w * (y * EXPO_TINT - c);
}

/// The final pass's step before the curve: a stored (pre-exposed) colour times `2^EV`, then the night
/// tone, with the scene luminance read through the pre-exposure.
fn expo_final(stored: vec3<f32>, e: ExposureUniform) -> vec3<f32> {
    let cd = dot(stored, EXPO_LUMA) * e.cd_per_stored;
    return expo_night_tone(stored * e.ev, cd, e.night);
}
