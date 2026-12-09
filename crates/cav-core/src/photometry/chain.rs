//! A reference model of the half-float chain, for tests and the validation: what the picture does
//! to a light's value between the uniform and the 8-bit pixel (TASK-S21-27).
//!
//! The stages, in order, are those of the HDR route (`docs/research/bloom-and-post.md` §1, S21-17):
//!
//! 1. the light's colour is multiplied by the **pre-exposure** (in `f32`, on the CPU, before the
//!    uniform; [`super::PreExposure::apply`]);
//! 2. the shader writes it to an `rgba16float` target ([`f16_round`]: the store rounds to the
//!    nearest binary16, flushes what is below its subnormals to zero and overflows to infinity);
//! 3. the four samples of a pixel are read back and averaged (the resolve; here [`f16_round`] of
//!    the mean, as the bloom's own 1× resolve is);
//! 4. the final pass multiplies by `2^EV` in `f32` ([`super::scale_for_ev`]), applies the
//!    **neutral tone curve** ([`neutral_curve`]) and encodes to sRGB ([`srgb_encode`]) into an
//!    8-bit texture ([`to_code`]).
//!
//! The curve here is the Khronos PBR Neutral tone mapper, the one `daylight.wgsl` (S21-02) ships;
//! it is written out so this module needs nothing of the renderer, and a test beside the shipped
//! curve holds the two equal. Everything here is `f32` and deterministic.

/// Rounds an `f32` to the nearest IEEE binary16 value (ties to even) and widens it back: what a
/// store to an `rgba16float` texture does to a number. Values of 65 520 and over become infinity,
/// values below the smallest subnormal's half become 0, and the subnormal range keeps its fixed
/// spacing 2⁻²⁴. NaN stays NaN; the sign is kept.
#[must_use]
pub fn f16_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let negative = x.is_sign_negative();
    let a = x.abs();
    let r = if a >= 65_520.0 {
        f32::INFINITY
    } else if a < super::F16_SMALLEST_NORMAL {
        // Subnormals and zero: a fixed spacing of 2^-24; the multiply and divide are exact.
        (a * 16_777_216.0).round_ties_even() / 16_777_216.0
    } else {
        // Normals: ten fraction bits, so the spacing is 2^(e-10). Building it from the exponent
        // field is exact.
        let e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
        let spacing = f32::from_bits(((e - 10 + 127) as u32) << 23);
        (a / spacing).round_ties_even() * spacing
    };
    if negative { -r } else { r }
}

/// The value of a binary16 bit pattern, widened exactly to `f32`. An independent decoder: the
/// test of [`f16_round`] and the gpu tests' read-back use it.
#[must_use]
pub fn f16_from_bits(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * fraction * 2.0f32.powi(-24),
        31 if fraction == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        e => sign * (1.0 + fraction / 1024.0) * 2.0f32.powi(e - 15),
    }
}

/// The Khronos PBR Neutral tone curve on a linear colour: identity less 0.04 above a toe, a
/// shoulder from 0.76 that tends to 1 and desaturates. Strictly increasing in each channel's peak,
/// hue kept. Negative input is held at 0.
#[must_use]
pub fn neutral_curve(rgb: [f32; 3]) -> [f32; 3] {
    const START: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;
    let c = rgb.map(|v| v.max(0.0));
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let c = c.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < START {
        return c;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    c.map(|v| {
        let s = v * new_peak / peak;
        s + g * (new_peak - s)
    })
}

/// The sRGB transfer function (linear in, encoded out), both in `[0, 1]`; outside the range is
/// held to it.
#[must_use]
pub fn srgb_encode(linear: f32) -> f32 {
    let v = linear.clamp(0.0, 1.0);
    if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// The 8-bit code of an encoded value in `[0, 1]`: `round(255 v)`.
#[must_use]
pub fn to_code(encoded: f32) -> u8 {
    (encoded.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The final pass on one pixel's stored colour: times `2^EV`, the curve, the sRGB encode, the
/// 8-bit codes. `ev_scale` is [`super::scale_for_ev`] of the (validated) exposure value.
#[must_use]
pub fn final_pass(stored: [f32; 3], ev_scale: f32) -> [u8; 3] {
    let lit = stored.map(|v| v * ev_scale);
    neutral_curve(lit).map(|v| to_code(srgb_encode(v)))
}

/// The store: every channel through [`f16_round`].
#[must_use]
pub fn store(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(f16_round)
}
