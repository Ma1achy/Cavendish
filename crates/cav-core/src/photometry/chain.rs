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

/// Encodes an `f32` to its IEEE-754 binary16 (`Rgba16Float`) 16-bit pattern (round-to-nearest-even
/// via [`f16_round`]).
#[must_use]
pub fn f16_to_bits(x: f32) -> u16 {
    let r = f16_round(x);
    let sign = if r.is_sign_negative() { 0x8000_u16 } else { 0_u16 };
    if r.is_nan() {
        return sign | 0x7e00;
    }
    if r.is_infinite() {
        return sign | 0x7c00;
    }
    let a = r.abs();
    if a == 0.0 {
        return sign;
    }
    if a < super::F16_SMALLEST_NORMAL {
        return sign | ((a * 16_777_216.0).round_ties_even() as u16);
    }
    let bits = a.to_bits();
    let exp16 = ((((bits >> 23) & 0xff) as i32) - 127 + 15) as u16;
    let frac16 = ((bits >> 13) & 0x3ff) as u16;
    sign | (exp16 << 10) | frac16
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

/// The inverse sRGB transfer function (sRGB-encoded in `[0, 1]` -> linear in `[0, 1]`).
#[must_use]
pub fn srgb_decode(encoded: f32) -> f32 {
    let v = encoded.clamp(0.0, 1.0);
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// Deterministic 32-bit PCG output step in `[0.0, 1.0)` (bit-exact twin of WGSL `hdr_pcg_unit`).
#[must_use]
pub fn pcg_unit(v: u32) -> f32 {
    let mut x = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let sh = (x >> 28).wrapping_add(4);
    x = ((x >> sh) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    ((x >> 8) as f32) / 16_777_216.0
}

/// Triangular-PDF `±0.5` LSB dither offset in `[-0.5, +0.5)` LSB for pixel `(px, py)` and
/// `frame_index` (`0` for fixed spatial dither; exact twin of `hdr.wgsl`'s `hdr_dither_lsb`).
#[must_use]
pub fn dither_offset_lsb(px: u32, py: u32, frame_index: u32, control: super::DitherControl) -> f32 {
    match control {
        super::DitherControl::Off => 0.0,
        super::DitherControl::FixedSpatial => {
            let base = px.wrapping_add(py.wrapping_mul(65_537));
            let u1 = pcg_unit(base);
            let u2 = pcg_unit(base.wrapping_add(1_013_904_223));
            ((u1 + u2) - 1.0) * 0.45
        }
        super::DitherControl::Temporal => {
            let base = px
                .wrapping_add(py.wrapping_mul(65_537))
                .wrapping_add(frame_index.wrapping_mul(1_597_334_677));
            let u1 = pcg_unit(base);
            let u2 = pcg_unit(base.wrapping_add(1_013_904_223));
            ((u1 + u2) - 1.0) * 0.45
        }
    }
}

/// Applies `±0.5` LSB sRGB-space dither and encodes back to linear light for `Rgba8UnormSrgb`
/// hardware encoding (exact twin of `hdr.wgsl`'s `hdr_dither_to_linear`).
#[must_use]
pub fn dither_srgb_to_linear(
    linear_rgb: [f32; 3],
    px: u32,
    py: u32,
    frame_index: u32,
    control: super::DitherControl,
) -> [f32; 3] {
    if control == super::DitherControl::Off {
        return linear_rgb.map(|v| v.clamp(0.0, 1.0));
    }
    let d_lsb = dither_offset_lsb(px, py, frame_index, control) / 255.0;
    linear_rgb.map(|v| {
        if v <= 0.0 {
            return 0.0;
        }
        let s = (srgb_encode(v) + d_lsb).clamp(0.0, 1.0);
        srgb_decode(s)
    })
}

/// Encodes a post-tone linear RGB pixel to 8-bit sRGB codes with `dither_offset_lsb` applied.
#[must_use]
pub fn to_code_dithered(
    linear_rgb: [f32; 3],
    px: u32,
    py: u32,
    frame_index: u32,
    control: super::DitherControl,
) -> [u8; 3] {
    let d_lsb = dither_offset_lsb(px, py, frame_index, control) / 255.0;
    linear_rgb.map(|v| if v <= 0.0 { 0 } else { to_code((srgb_encode(v) + d_lsb).clamp(0.0, 1.0)) })
}
