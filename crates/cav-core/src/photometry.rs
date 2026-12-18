//! The photometric unit of the look and the pre-exposure that keeps a day and a night in one
//! half-float picture (TASK-S21-27, `docs/research/atmosphere.md` §2 and §8).
//!
//! **The unit.** In the beauty look `1.0` is the radiance of a perfect white diffuse surface lit by
//! the sun at normal incidence. That is a ratio, and this module fixes what it is a ratio *of*: a
//! [`Photometry`] holds the illuminance that makes one *unit white* ([`UNIT_WHITE_LUX`], default
//! 1×10⁵ lx) and the sun's own illuminance at normal incidence (default the same number, so the sun
//! is exactly 1.0). A white surface lit by `E` lux has the radiance `E/π` cd/m², so a unit white is
//! `unit_white_lux/π` cd/m² (3.18×10⁴ at the default), and a quantity in lux, in cd/m² or in unit
//! whites converts to either of the others ([`Photometry::from_lux`], [`Photometry::from_cd_m2`]).
//!
//! **Why a pre-exposure.** The sun's centre is 5.7×10⁴ unit whites, a white lit by the full Moon
//! 2.6×10⁻⁶, the moonless sky about 10⁻⁸: 42 stops. `rgba16float` holds 30 (largest 65 504,
//! smallest normal 6.1×10⁻⁵, smallest subnormal 6.0×10⁻⁸), so a final-pass multiply by `2^EV` comes
//! too late for a night: the moonlit white is already a subnormal with steps of 2.3 % and the
//! moonless sky is already zero. The cure is to let the **light** carry the exposure: a
//! [`PreExposure`] `P = 2^e_p`, a **pure function of the sky state** ([`SkyLight`]; never of the
//! pixels, so a still is a pure function of the scene), multiplies the sun, sky, Moon and glow
//! colours before they are written to the uniforms. The final pass then trims by a few stops
//! (`EV`, in [`EXPOSURE_EV_RANGE`]) and the automatic meter (S21-24) acts on that residual.
//!
//! **What `e_p` is.** The horizontal illuminance of the state ([`SkyLight::illuminance_lux`]: the
//! sun, the twilight sky, the Moon, a floor of starlight and airglow) is brought to a *key*:
//! `e_p = log2(KEY_FRACTION · unit_white_lux / E)`, held to `[0, PRE_EXPOSURE_MAX_EV]`. The key is
//! the illuminance of a sun at 30°, so every sun of 30° or more gives `e_p = 0` and the day is the
//! unchanged EV 0 look (`emissive-light.md`'s glow figures stay true); a lower sun, twilight, a
//! moonlit night and a moonless night open up by up to 25.6 stops, continuously.
//!
//! **The brightest things.** After pre-exposure a sun just above the horizon is 10⁶ unit whites and
//! a lamp's 40 is 10⁷: past what `f16` holds. [`cap_rgb`] holds a framebuffer value to
//! [`FRAMEBUFFER_CAP`] (hue kept) and [`disc_emission`] hands the bloom the **uncapped** flux
//! (radiance × area in pixels), which [`splat_footprint`] spreads over a square of texels so that
//! none of them overflows either. The framebuffer loses the excess; the bloom, which is where the
//! excess is seen, loses none of it.
//!
//! **Night tone.** [`NightTone::BlueShift`] is the scotopic option of the note's §5.5: below
//! [`MESOPIC_CD_M2`] of *scene* luminance (the stored value divided by the pre-exposure, times the
//! unit white's cd/m²) a colour is moved towards its own luminance times a bluish tint, keeping the
//! luminance. Off is the identity, and the data look never uses it.
//!
//! **Frames and units.** Directions are the sky module's: x east, y north, z up, so the sine of an
//! altitude is the z of a unit vector. Illuminances are lux on a horizontal plane; radiances are
//! unit whites; angles in degrees where named, radians otherwise. Exposure values are stops.
//!
//! **Same bits.** Everything that makes a pre-exposure uses `+ − × ÷` and [`crate::portable`]'s
//! `ln` and `exp`, so the same sky state gives the same pre-exposure on every platform.
//!
//! **What it is not.** Not the atmosphere: the sky's illuminance here is a bounded table and law
//! (§"The numbers" below), good to about ±1.5 stops, enough to open the exposure; S21-28 to -31
//! replace it with the lookup tables' own and the Moon's with a measured one. Not a camera model: no
//! ISO, no aperture, no flare.
//!
//! # The numbers
//! - Sun at normal incidence 1×10⁵ lx, dimmed by [`direct_transmittance`] below 30° (Hillaire 2016 quotes 1.0 to 1.2×10⁵); the sky adds 8.5 % of
//!   the sun's horizontal illuminance (the note's `m6_skyshare.py`, green channel, 0.085).
//! - Twilight sky on a horizontal plane: 400 lx at the horizon and 3.4 lx at −6° (civil twilight)
//!   [N, recalled from photometry tables], joined by the straight line in log₁₀ they imply,
//!   0.345 dex per degree (19.77 per unit of sin altitude), carried on below −6°.
//! - The Moon at the zenith, full: 0.26 lx (Hillaire 2016 §4.2, as the note's M4); at phase angle
//!   `α` degrees its illuminance falls as `10^(−0.4 (0.026 |α| + 4×10⁻⁹ α⁴))` [N, Krisciunas &
//!   Schaefer 1991, recalled: a quarter Moon is 9 % of a full one].
//! - Moonless clear night: 1×10⁻³ lx (starlight, airglow, zodiacal light) [N].

use std::ops::RangeInclusive;

use crate::portable::{exp, ln};
use crate::sky::SkyState;

pub mod chain;
#[cfg(test)]
mod tests;

/// The illuminance in lux that makes one unit white (radiance 1.0 in the look): 1×10⁵ lx.
pub const UNIT_WHITE_LUX: f64 = 1.0e5;
/// The sun's illuminance at normal incidence in lux at the ground: 1×10⁵ lx, so the sun is exactly
/// one unit white by default.
pub const SUN_NORMAL_LUX: f64 = 1.0e5;
/// The sky's share of the sun's horizontal illuminance (dimensionless): 0.085.
pub const SKY_TO_SUN: f64 = 0.085;
/// The illuminance of the sky on a horizontal plane with the Sun on the horizon, lux: 400.
pub const HORIZON_SKY_LUX: f64 = 400.0;
/// How fast the twilight sky darkens with the sun's sine of altitude below the horizon: decades
/// per unit of sin h (19.77, which is 0.345 decades per degree near the horizon).
pub const TWILIGHT_DECADES_PER_SIN: f64 = 19.77;
/// The full Moon's illuminance at the zenith, lux: 0.26.
pub const FULL_MOON_LUX: f64 = 0.26;
/// The illuminance of a moonless clear night on a horizontal plane, lux: 1×10⁻³.
pub const MOONLESS_NIGHT_LUX: f64 = 1.0e-3;
/// The key, as a fraction of the unit white's illuminance: 0.5, a sun at 30° of altitude.
pub const KEY_FRACTION: f64 = 0.5;
/// The most the pre-exposure opens, stops: 34 (clear moonless floor needs ~28, overcast moonless ~32).
pub const PRE_EXPOSURE_MAX_EV: f64 = 34.0;
/// The final pass's exposure value range, stops: −24 to +24. It holds the 18.6 stops from a sunlit
/// street to a moonlit one with five to spare; S21-18's first range, ±8, did not. The pre-exposure
/// carries the bulk of a night, so this is the trim and the manual range.
pub const EXPOSURE_EV_RANGE: RangeInclusive<f32> = -24.0..=24.0;

/// The largest finite `rgba16float` value.
pub const F16_MAX: f32 = 65_504.0;
/// The smallest normal `rgba16float` value, 2⁻¹⁴.
pub const F16_SMALLEST_NORMAL: f32 = 6.103_515_6e-5;
/// The smallest subnormal `rgba16float` value, 2⁻²⁴.
pub const F16_SMALLEST_SUBNORMAL: f32 = 5.960_464_5e-8;
/// The most a framebuffer value may hold: 6×10⁴, 8 % under [`F16_MAX`], so that rounding, a
/// four-sample average and the bloom's addition cannot reach infinity.
pub const FRAMEBUFFER_CAP: f32 = 6.0e4;
/// The widest square of texels a splat is spread over, per side (256).
pub const SPLAT_SIDE_MAX: u32 = 256;

/// The scene luminance, cd/m², below which [`NightTone::BlueShift`] is fully on (rod vision): 0.01
/// [N, the scotopic floor].
pub const SCOTOPIC_CD_M2: f32 = 0.01;
/// The scene luminance, cd/m², above which [`NightTone::BlueShift`] does nothing: 3.0 (the note's
/// "below about 3 cd/m²").
pub const MESOPIC_CD_M2: f32 = 3.0;
/// The colour a grey becomes in full rod vision, relative to its luminance (Rec. 709 weights, so
/// its own luminance is 1): bluish, a look value [G] for the owner and S21-40 to tune.
pub const NIGHT_TINT: [f32; 3] = [0.877_81, 1.001_74, 1.342_54];
/// Rec. 709 luminance weights of linear red, green and blue.
pub const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Why a value was refused: each case has its own name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExposureError {
    /// The exposure value is NaN or infinite.
    NotFinite,
    /// The exposure value is below the range's start, stops.
    TooLow {
        /// The value given.
        ev: f32,
        /// The least allowed.
        min: f32,
    },
    /// The exposure value is above the range's end, stops.
    TooHigh {
        /// The value given.
        ev: f32,
        /// The most allowed.
        max: f32,
    },
    /// A photometric quantity that must be positive and finite is not (its name, its value).
    NotPositive(&'static str, f64),
}

impl std::fmt::Display for ExposureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NotFinite => write!(f, "exposure value is not a finite number"),
            Self::TooLow { ev, min } => write!(f, "exposure value {ev} stops is below the least, {min}"),
            Self::TooHigh { ev, max } => write!(f, "exposure value {ev} stops is above the most, {max}"),
            Self::NotPositive(name, v) => write!(f, "{name} must be positive and finite, not {v}"),
        }
    }
}

impl std::error::Error for ExposureError {}

/// Checks an exposure value, stops, against [`EXPOSURE_EV_RANGE`].
///
/// # Errors
/// A named [`ExposureError`] for NaN, an infinity, or a value outside the range.
pub fn validate_ev(ev: f32) -> Result<f32, ExposureError> {
    validate_ev_in(&EXPOSURE_EV_RANGE, ev)
}

/// Checks an exposure value, stops, against `range`.
///
/// # Errors
/// [`ExposureError::NotFinite`], [`ExposureError::TooLow`] or [`ExposureError::TooHigh`].
pub fn validate_ev_in(range: &RangeInclusive<f32>, ev: f32) -> Result<f32, ExposureError> {
    if !ev.is_finite() {
        Err(ExposureError::NotFinite)
    } else if ev < *range.start() {
        Err(ExposureError::TooLow { ev, min: *range.start() })
    } else if ev > *range.end() {
        Err(ExposureError::TooHigh { ev, max: *range.end() })
    } else {
        Ok(ev)
    }
}

/// `2^x`, `x` in stops, from the exact power of two and [`crate::portable::exp`] for the fraction,
/// so that whole stops are exact and every platform gets the same bits. `|x| ≤ 1000`.
fn pow2(x: f64) -> f64 {
    let n = x.floor().clamp(-1000.0, 1000.0);
    let two_n = f64::from_bits(((n as i64 + 1023) as u64) << 52);
    let f = x - n;
    if f == 0.0 { two_n } else { two_n * exp(f * std::f64::consts::LN_2) }
}

/// The linear scale `2^ev` of an exposure value in stops: exactly 1.0 for 0, exact for whole
/// stops, `f32`.
#[must_use]
pub fn scale_for_ev(ev: f32) -> f32 {
    pow2(f64::from(ev)) as f32
}

/// What a unit white is, in lux (and the sun's illuminance at the ground, in lux).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Photometry {
    /// The illuminance of one unit white (radiance 1.0), lux. Default [`UNIT_WHITE_LUX`].
    pub unit_white_lux: f64,
    /// The sun's illuminance at normal incidence at the ground, lux. Default [`SUN_NORMAL_LUX`]:
    /// with the same unit, the sun is exactly 1.0 unit whites.
    pub sun_normal_lux: f64,
}

impl Photometry {
    /// The defaults: the unit is the sun's 1×10⁵ lx.
    pub const DEFAULT: Self = Self { unit_white_lux: UNIT_WHITE_LUX, sun_normal_lux: SUN_NORMAL_LUX };

    /// A photometry from its two illuminances, lux.
    ///
    /// # Errors
    /// [`ExposureError::NotPositive`] if either is zero, negative, NaN or infinite.
    pub fn new(unit_white_lux: f64, sun_normal_lux: f64) -> Result<Self, ExposureError> {
        for (name, v) in [("unit_white_lux", unit_white_lux), ("sun_normal_lux", sun_normal_lux)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(ExposureError::NotPositive(name, v));
            }
        }
        Ok(Self { unit_white_lux, sun_normal_lux })
    }

    /// The radiance of one unit white, cd/m²: `unit_white_lux / π` (a Lambertian white).
    #[must_use]
    pub fn unit_white_cd_m2(self) -> f64 {
        self.unit_white_lux / std::f64::consts::PI
    }

    /// A white surface's radiance in unit whites when it is lit by `lux` (lux over the unit's).
    #[must_use]
    pub fn from_lux(self, lux: f64) -> f64 {
        lux / self.unit_white_lux
    }

    /// A radiance in cd/m² as unit whites.
    #[must_use]
    pub fn from_cd_m2(self, cd_m2: f64) -> f64 {
        cd_m2 / self.unit_white_cd_m2()
    }

    /// A radiance in unit whites as cd/m².
    #[must_use]
    pub fn to_cd_m2(self, unit_whites: f64) -> f64 {
        unit_whites * self.unit_white_cd_m2()
    }

    /// The radiance of a uniform disc of solid angle `omega_sr` carrying the sun's whole
    /// illuminance, in unit whites: `sun_normal_lux / (unit_white_lux · Ω / π)`, which is
    /// `π/Ω` at the default (4.6×10⁴ for the sun).
    #[must_use]
    pub fn disc_radiance(self, omega_sr: f64) -> f64 {
        self.from_lux(self.sun_normal_lux) * std::f64::consts::PI / omega_sr
    }
}

impl Default for Photometry {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The solid angle of a disc of angular diameter `diameter_deg`, steradians: `2π (1 − cos r)`.
#[must_use]
pub fn disc_solid_angle(diameter_deg: f64) -> f64 {
    let r = (diameter_deg / 2.0).to_radians();
    2.0 * std::f64::consts::PI * (1.0 - r.cos())
}

/// The air mass along a ray at sine of altitude `z`, Rozenberg's `1 / (z + 0.025 e^(−11 z))`
/// (1966, [N]): 1 at the zenith, about 40 at the horizon, no singularity there.
#[must_use]
pub fn air_mass(z: f64) -> f64 {
    1.0 / (z + 0.025 * exp(-11.0 * z))
}

/// How much of the sun's direct beam reaches the ground in this model, `[0, 1]`: 1 up to an air
/// mass of 2 (a sun above 30°), then `e^(−0.1 (m − 2))`. A smoothing of the sunrise, not a
/// measurement: without it the sun's `sin h` takes the illuminance from 400 to 2 300 lx in four
/// minutes, which a camera's exposure would follow in a lurch. Honest to about a stop between 3°
/// and 10° against recalled clear-sky figures [N]; S21-28's transmittance LUT replaces it.
#[must_use]
pub fn direct_transmittance(z: f64) -> f64 {
    exp(-0.1 * (air_mass(z) - 2.0).max(0.0))
}

/// The part of the sky state that sets the light's level: three numbers, nothing of any pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyLight {
    /// The sine of the Sun's altitude, `[-1, 1]` (the z of its unit direction).
    pub sun_sin_altitude: f64,
    /// The sine of the Moon's altitude, `[-1, 1]`.
    pub moon_sin_altitude: f64,
    /// The Moon's phase angle at the Moon, degrees: 0 at full, 180 at new.
    pub moon_phase_angle_deg: f64,
}

impl SkyLight {
    /// Reads the light's level from a sky state ([`crate::sky::SkyClock::state`]).
    #[must_use]
    pub fn of(state: &SkyState) -> Self {
        Self {
            sun_sin_altitude: state.sun.direction.z,
            moon_sin_altitude: state.moon.position.direction.z,
            moon_phase_angle_deg: 180.0 - state.moon.elongation_rad.to_degrees(),
        }
    }

    /// A noon: the Sun at the zenith, the Moon down.
    pub const NOON: Self =
        Self { sun_sin_altitude: 1.0, moon_sin_altitude: -1.0, moon_phase_angle_deg: 180.0 };
    /// A full Moon at the zenith with the Sun far below.
    pub const FULL_MOON_NIGHT: Self =
        Self { sun_sin_altitude: -1.0, moon_sin_altitude: 1.0, moon_phase_angle_deg: 0.0 };
    /// A moonless night: both below.
    pub const MOONLESS_NIGHT: Self =
        Self { sun_sin_altitude: -1.0, moon_sin_altitude: -1.0, moon_phase_angle_deg: 180.0 };

    /// The Moon's illuminance at the zenith relative to the full Moon's, `[0, 1]`.
    #[must_use]
    pub fn moon_phase_law(self) -> f64 {
        let a = self.moon_phase_angle_deg.abs().min(180.0);
        let magnitudes = 0.026 * a + 4.0e-9 * a * a * a * a;
        exp(-0.4 * magnitudes * std::f64::consts::LN_10)
    }

    /// The sun's share of the horizontal illuminance, lux: direct plus the clear sky's share. 0 with
    /// the Sun on or below the horizon.
    #[must_use]
    pub fn sun_lux(self, photometry: Photometry) -> f64 {
        let z = self.sun_sin_altitude.max(0.0);
        photometry.sun_normal_lux * (1.0 + SKY_TO_SUN) * z * direct_transmittance(z)
    }

    /// The twilight sky's horizontal illuminance, lux: [`HORIZON_SKY_LUX`] with the Sun at or above
    /// the horizon (the day sky's brightness is the sun's share above), falling 0.345 decades a
    /// degree below it.
    #[must_use]
    pub fn twilight_lux(self) -> f64 {
        let s = self.sun_sin_altitude.min(0.0);
        HORIZON_SKY_LUX * exp(TWILIGHT_DECADES_PER_SIN * s * std::f64::consts::LN_10)
    }

    /// The Moon's horizontal illuminance, lux.
    #[must_use]
    pub fn moon_lux(self) -> f64 {
        FULL_MOON_LUX * self.moon_phase_law() * self.moon_sin_altitude.max(0.0)
    }

    /// The horizontal illuminance of the whole state, lux: sun + twilight + Moon + the night floor.
    /// Continuous in all three inputs (no switch at the horizon) and never below
    /// [`MOONLESS_NIGHT_LUX`].
    #[must_use]
    pub fn illuminance_lux(self, photometry: Photometry) -> f64 {
        self.sun_lux(photometry) + self.twilight_lux() + self.moon_lux() + MOONLESS_NIGHT_LUX
    }
}

/// The exposure the light carries: `P = 2^e_p`, applied to the sun, sky, Moon and glow colours
/// before they reach the uniforms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreExposure {
    /// The stops opened, `[0, PRE_EXPOSURE_MAX_EV]`.
    pub ev: f64,
}

impl PreExposure {
    /// No pre-exposure: the scale is 1.0 and [`apply`](Self::apply) is the identity. The data
    /// look's value, and a bright day's.
    pub const IDENTITY: Self = Self { ev: 0.0 };

    /// The pre-exposure of a sky state: the stops that bring the state's horizontal illuminance to
    /// the key, held to `[0, PRE_EXPOSURE_MAX_EV]`. A pure function of its two arguments.
    #[must_use]
    pub fn of(light: SkyLight, photometry: Photometry) -> Self {
        Self::from_illuminance_lux(light.illuminance_lux(photometry), photometry)
    }

    /// The pre-exposure bringing any calibrated horizontal illuminance `illuminance_lux` (lux,
    /// e.g. from [`crate::atmosphere::AtmosphereLuts::horizontal_illuminance_lux`]) to the key
    /// `KEY_FRACTION · unit_white_lux`, held to `[0, PRE_EXPOSURE_MAX_EV]`.
    #[must_use]
    pub fn from_illuminance_lux(illuminance_lux: f64, photometry: Photometry) -> Self {
        let key = KEY_FRACTION * photometry.unit_white_lux;
        let min_lux = key / pow2(PRE_EXPOSURE_MAX_EV);
        let safe_lux = if illuminance_lux.is_finite() { illuminance_lux.max(min_lux) } else { key };
        let ev = ln(key / safe_lux) * std::f64::consts::LOG2_E;
        Self { ev: ev.clamp(0.0, PRE_EXPOSURE_MAX_EV) }
    }

    /// The linear scale `P`, `f32`.
    #[must_use]
    pub fn scale(self) -> f32 {
        pow2(self.ev) as f32
    }

    /// A colour, unit whites, times `P`.
    #[must_use]
    pub fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        let p = self.scale();
        rgb.map(|c| c * p)
    }

    /// The radiance, unit whites, of a white lit by the state's whole horizontal illuminance, after
    /// pre-exposure: 0.5 wherever the exposure is open, 0.5 to 1.09 in a bright day.
    #[must_use]
    pub fn reference_white(self, light: SkyLight, photometry: Photometry) -> f64 {
        photometry.from_lux(light.illuminance_lux(photometry)) * pow2(self.ev)
    }
}

/// Holds a radiance (unit whites, pre-exposed) to what a framebuffer can carry: if its largest
/// channel is above [`FRAMEBUFFER_CAP`] all three are scaled together so the largest equals the cap
/// (the hue is kept). NaN and negative become 0; `+∞` is treated as the largest finite number.
#[must_use]
pub fn cap_rgb(rgb: [f32; 3]) -> [f32; 3] {
    let c = rgb.map(|v| if v.is_nan() || v < 0.0 { 0.0 } else { v.min(f32::MAX) });
    let m = c[0].max(c[1]).max(c[2]);
    if m > FRAMEBUFFER_CAP { c.map(|v| v / m * FRAMEBUFFER_CAP) } else { c }
}

/// What a bright disc gives the framebuffer and what it gives the bloom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscEmission {
    /// The radiance at a pixel of the disc's centre, unit whites, pre-exposed and capped: what the
    /// `f16` target stores.
    pub framebuffer: [f32; 3],
    /// The disc's whole flux, pixel-whites (radiance × area in pixels), pre-exposed and **not**
    /// capped, which the bloom's splat receives (S21-20's rule).
    pub flux: [f32; 3],
}

/// The framebuffer value and the bloom flux of an emitter of centre radiance `radiance` (unit
/// whites) covering `area_px` pixels, under `pre`.
#[must_use]
pub fn disc_emission(radiance: [f32; 3], pre: PreExposure, area_px: f32) -> DiscEmission {
    let l = pre.apply(radiance);
    DiscEmission { framebuffer: cap_rgb(l), flux: l.map(|v| v * area_px) }
}

/// The area in pixels of a disc of angular radius `angular_radius_rad` seen at a vertical field of
/// view `vertical_fov_rad` over `height_px` rows: `π (tan r · (h/2) / tan(fov/2))²`.
#[must_use]
pub fn disc_area_px(angular_radius_rad: f64, vertical_fov_rad: f64, height_px: f64) -> f64 {
    let r_px = angular_radius_rad.tan() * (height_px / 2.0) / (vertical_fov_rad / 2.0).tan();
    std::f64::consts::PI * r_px * r_px
}

/// The side, in texels, of the power-of-two square a splat of `flux` (already times the bloom's
/// strength) is spread over so that no texel holds more than [`FRAMEBUFFER_CAP`]: 1 for a flux
/// the cap holds, up to [`SPLAT_SIDE_MAX`]. The texels are equal, so their sum is the flux.
#[must_use]
pub fn splat_footprint(flux: f32) -> u32 {
    let mut side = 1u32;
    while side < SPLAT_SIDE_MAX && flux / ((side * side) as f32) > FRAMEBUFFER_CAP {
        side *= 2;
    }
    side
}

/// The option for the dark end of the picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NightTone {
    /// Nothing: the identity. The data look's, and the default.
    #[default]
    Off,
    /// Rod vision: below [`MESOPIC_CD_M2`] of scene luminance a colour drifts to a bluish grey of
    /// its own luminance (the Purkinje shift).
    BlueShift,
}

/// The weight of the night tone at a scene luminance in cd/m², `[0, 1]`: 1 at or below
/// [`SCOTOPIC_CD_M2`], 0 at or above [`MESOPIC_CD_M2`], a smoothstep in the logarithm between
/// (non-increasing). Exactly 0 above the ceiling.
#[must_use]
pub fn night_weight(scene_cd_m2: f32) -> f32 {
    if scene_cd_m2.is_nan() || scene_cd_m2 >= MESOPIC_CD_M2 {
        return 0.0;
    }
    if scene_cd_m2 <= SCOTOPIC_CD_M2 {
        return 1.0;
    }
    let t = ((scene_cd_m2 / SCOTOPIC_CD_M2).ln() / (MESOPIC_CD_M2 / SCOTOPIC_CD_M2).ln()).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// The luminance of a linear colour, Rec. 709 weights.
#[must_use]
pub fn luminance(rgb: [f32; 3]) -> f32 {
    rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2]
}

/// The scene luminance, cd/m², of a stored (pre-exposed) linear colour: its luminance over the
/// pre-exposure, times the unit white's cd/m². The same scene reads the same at any pre-exposure.
#[must_use]
pub fn scene_luminance_cd_m2(stored: [f32; 3], pre: PreExposure, photometry: Photometry) -> f32 {
    luminance(stored) * (photometry.unit_white_cd_m2() as f32 / pre.scale())
}

/// The night tone of an exposed linear colour `rgb` whose scene luminance is `scene_cd_m2`:
/// `Off` and a bright scene return `rgb` unchanged; otherwise `rgb` moves by [`night_weight`] to
/// its luminance times [`NIGHT_TINT`] (the luminance is kept).
#[must_use]
pub fn night_tone(option: NightTone, rgb: [f32; 3], scene_cd_m2: f32) -> [f32; 3] {
    if option == NightTone::Off {
        return rgb;
    }
    let w = night_weight(scene_cd_m2);
    if w == 0.0 {
        return rgb;
    }
    let y = luminance(rgb);
    std::array::from_fn(|i| rgb[i] + w * (y * NIGHT_TINT[i] - rgb[i]))
}

/// The final pass's colour step before the curve, the twin of the WGSL `expo_final`: the stored
/// (pre-exposed) linear colour times `ev_scale` (`2^EV`), then the night tone with the scene
/// luminance read through the pre-exposure.
#[must_use]
pub fn exposed(
    stored: [f32; 3],
    ev_scale: f32,
    pre: PreExposure,
    photometry: Photometry,
    option: NightTone,
) -> [f32; 3] {
    let scene = scene_luminance_cd_m2(stored, pre, photometry);
    night_tone(option, stored.map(|v| v * ev_scale), scene)
}

/// Number of integer bins in the automatic-exposure `log2` luminance histogram (`TASK-S21-24`,
/// `TASK-S21-40`).
pub const HISTOGRAM_BINS: usize = 256;
/// Minimum `log2` stored luminance represented by bin `0` (`2^-20 ≈ 9.5e-7`).
pub const HISTOGRAM_LOG2_MIN: f32 = -20.0;
/// Maximum `log2` stored luminance represented by bin `255` (`2^16 = 65 536`).
pub const HISTOGRAM_LOG2_MAX: f32 = 16.0;
/// Lower percentile of the emitter-rejecting histogram metering window (`50%`, `bloom-and-post.md` §1.4).
pub const METER_LOW_PERCENTILE: f64 = 0.50;
/// Upper percentile of the emitter-rejecting histogram metering window (`95%`, rejecting emitters
/// covering `< 5%` of frame pixels).
pub const METER_HIGH_PERCENTILE: f64 = 0.95;
/// Target stored mid-tone luminance key for automatic exposure (`0.25` unit-whites).
pub const AUTO_EXPOSURE_KEY_TARGET: f32 = 0.25;
/// Default Tardif adaptation time constant in seconds (`1.1 s`, `bloom-and-post.md` §1.4).
pub const AUTO_EXPOSURE_TAU_S: f32 = 1.1;
/// Fixed virtual frame step (`1/60 s`) used by interactive `Adaptive` auto-exposure so adaptation
/// never depends on wall-clock `dt`.
pub const AUTO_EXPOSURE_VIRTUAL_DT_S: f32 = 1.0 / 60.0;

/// Test-only control switch for pre-exposure (`TASK-S21-40`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreExposureControl {
    /// Production behaviour: pre-exposure opens smoothly from the sky/weather illuminance.
    #[default]
    Enabled,
    /// Paired failing control (`DAY-1`/`DAY-2`): disables pre-exposure (`P = 1.0`), flushing
    /// moonless night sky below `f16` subnormals to `0.0`.
    Disabled,
}

/// Test-only control switch for luminance histogram metering (`TASK-S21-24`, `TASK-S21-40`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoExposureControl {
    /// Production `50%..95%` percentile window rejecting bright emitters covering `< 5%` of pixels.
    #[default]
    Percentile50To95,
    /// Paired failing control (`DAY-2`): plain geometric mean across `[0%, 100%]` without
    /// high-end emitter rejection.
    GeometricMeanNoRejection,
}

/// Test-only control switch for 8-bit sRGB dither (`TASK-S21-40`, `atmosphere.md` §8.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DitherControl {
    /// Production behaviour: fixed spatial `±0.5` LSB triangular-PDF dither (zero temporal noise).
    #[default]
    FixedSpatial,
    /// Paired failing control (`DAY-3`): per-frame temporal hash dither (mutates repeated frames).
    Temporal,
    /// Disables dither cleanly.
    Off,
}

/// Computes a luminance-preserving diagonal white-balance multiplier `[wb_r, wb_g, wb_b]` that
/// sends `zenith_illuminant` to neutral grey while preserving its Rec. 709 luminance.
#[must_use]
pub fn sun_zenith_white_balance(zenith_illuminant: [f32; 3]) -> [f32; 3] {
    let safe = zenith_illuminant.map(|c| if c.is_finite() && c > 1.0e-6 { c } else { 1.0 });
    let y = luminance(safe);
    if !y.is_finite() || y <= 1.0e-6 {
        return [1.0, 1.0, 1.0];
    }
    [y / safe[0], y / safe[1], y / safe[2]]
}

/// Maps a linear luminance `luma` (`dot(rgb, LUMA)`) to its integer histogram bin `0..256`
/// (exact twin of `auto_exposure.wgsl`'s `histogram_bin`).
#[must_use]
pub fn histogram_bin(luma: f32) -> u32 {
    if !luma.is_finite() || luma <= 0.0 {
        return 0;
    }
    let log2_y = luma.log2();
    let t = ((log2_y - HISTOGRAM_LOG2_MIN) / (HISTOGRAM_LOG2_MAX - HISTOGRAM_LOG2_MIN)).clamp(0.0, 1.0);
    ((t * ((HISTOGRAM_BINS - 1) as f32)).round() as u32).min((HISTOGRAM_BINS - 1) as u32)
}

/// Returns the bin-centre `log2` luminance for bin `b ∈ 0..256`.
#[must_use]
pub fn histogram_bin_log2(bin: usize) -> f64 {
    let t = (bin.min(HISTOGRAM_BINS - 1) as f64) / ((HISTOGRAM_BINS - 1) as f64);
    f64::from(HISTOGRAM_LOG2_MIN) + t * f64::from(HISTOGRAM_LOG2_MAX - HISTOGRAM_LOG2_MIN)
}

/// Reduces a 256-bin `log2` luminance histogram to a metered target exposure value in stops
/// (clamped to [`EXPOSURE_EV_RANGE`]), using either [`AutoExposureControl::Percentile50To95`] or
/// [`AutoExposureControl::GeometricMeanNoRejection`].
#[must_use]
pub fn reduce_luminance_histogram(bins: &[u32; HISTOGRAM_BINS], control: AutoExposureControl) -> f32 {
    let total: u64 = bins.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let (lo_count, hi_count) = match control {
        AutoExposureControl::Percentile50To95 => {
            (total_f * METER_LOW_PERCENTILE, total_f * METER_HIGH_PERCENTILE)
        }
        AutoExposureControl::GeometricMeanNoRejection => (0.0, total_f),
    };
    let mut cum = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    let mut weighted_log2 = 0.0_f64;
    for (idx, &raw_count) in bins.iter().enumerate() {
        let count = f64::from(raw_count);
        if count <= 0.0 {
            continue;
        }
        let next = cum + count;
        let overlap = (next.min(hi_count) - cum.max(lo_count)).max(0.0);
        if overlap > 0.0 {
            weight_sum += overlap;
            weighted_log2 += overlap * histogram_bin_log2(idx);
        }
        cum = next;
    }
    if weight_sum <= 0.0 {
        return 0.0;
    }
    let mean_log2 = weighted_log2 / weight_sum;
    let target_log2 = f64::from(AUTO_EXPOSURE_KEY_TARGET).log2();
    let ev = (target_log2 - mean_log2) as f32;
    ev.clamp(*EXPOSURE_EV_RANGE.start(), *EXPOSURE_EV_RANGE.end())
}

/// Applies one deterministic EV-space low-pass step toward `target_ev` over `virtual_dt_s` with
/// time constant `tau_s` (Tardif's formula on a fixed `1/60 s` virtual step).
#[must_use]
pub fn adaptive_ev_step(current_ev: f32, target_ev: f32, virtual_dt_s: f32, tau_s: f32) -> f32 {
    if !current_ev.is_finite() || !target_ev.is_finite() {
        return 0.0;
    }
    let alpha = if tau_s <= 0.0 || virtual_dt_s <= 0.0 {
        1.0
    } else {
        1.0 - exp(-f64::from(virtual_dt_s) / f64::from(tau_s))
    };
    let next = f64::from(current_ev) + (f64::from(target_ev) - f64::from(current_ev)) * alpha;
    (next as f32).clamp(*EXPOSURE_EV_RANGE.start(), *EXPOSURE_EV_RANGE.end())
}
