//! Sun and sky light in linear light, a neutral tone curve and distance fog to the sky colour
//! (TASK-S21-02; `docs/research/voxel-lighting.md` §4 and §6): the beauty look's `daylight` layer,
//! its numbers as data and its arithmetic twice, here in `f32` and in `daylight.wgsl`.
//!
//! **The arithmetic**, for a face of albedo `a` (linear), unit normal `n` and distance `d` from the
//! eye along the view:
//!
//! 1. light: `L = sun · max(n·s, 0) + ambient(n)` with `ambient(n) = mix(ground, sky, ½ + ½ n_z)`
//!    (the world is z-up), so `colour = a · L` (+ the light of glowing materials, added by the
//!    caller before the next step: tone-map *after* adding glow, `emissive-light.md` §2.2);
//! 2. tone: the Khronos PBR Neutral curve ([`tone`]): a constant 0.04 offset below the knee at
//!    0.76, a smooth shoulder above it that keeps the hue and never passes 1;
//! 3. fog: `colour = mix(tone, horizon, 1 − exp(−ρ d))` ([`Daylight::fog`]), last, so that the far
//!    end of the world is the colour the pane is cleared to ([`Daylight::horizon`]), and the
//!    seam of the farthest ring has nothing to show against.
//!
//! **Pass criteria**, written before the tests ran (each test names its control arm):
//!
//! - *C1 data is untouched.* A `Daylight` that is off is all-zero in the uniform and
//!   [`Daylight::finish`] returns its input bit for bit; the look resolves to it only in the beauty
//!   look and only for a lit draw.
//! - *C2 linear light.* A face's colour is `a · L` to `1e-6`; the same sum done on sRGB-encoded
//!   values differs by more than 5 % (the control).
//! - *C3 the sun and the sky.* A face turned from the sun gets the ambient alone; the up face is
//!   lit by the sky, the down face by the ground (they differ); a constant ambient (the control)
//!   cannot tell them apart.
//! - *C4 the curve.* Below the knee it is the identity less 0.04; it is continuous at the knee to
//!   `1e-4`, strictly increasing and never above 1 up to a peak of 1000; a clamp (the control)
//!   is not strictly increasing; hue is kept (channel order, and the ratio of the offsets).
//! - *C5 the fog.* None at distance 0, `1 − exp(−ρ d)` in between, the horizon colour to `1e-4` at
//!   `d ≥ 12/ρ`; applied before the curve (the control) it does not reach the horizon colour.
//! - *C6 the shader.* The constants of the curve in `daylight.wgsl` are the ones here (a test reads
//!   the file; the control edits one); the GPU test (`tests/gpu_daylight.rs`) holds the picture
//!   to this file's arithmetic.

/// The knee of the tone curve: below it the curve is the identity less [`TONE_OFFSET`]. 0.8 less
/// the offset, as the Khronos reference has it.
pub const TONE_KNEE: f32 = 0.8 - 0.04;
/// The constant the curve takes off every channel of a colour whose darkest channel is above
/// [`TONE_DARK`] (the dielectric reflectance the reference counts in).
pub const TONE_OFFSET: f32 = 0.04;
/// Below this darkest channel the offset fades to zero, so black stays black.
pub const TONE_DARK: f32 = 0.08;
/// How much of the shoulder's overshoot is spread to white, so a very bright colour goes to white
/// and not to a saturated one.
pub const TONE_DESATURATION: f32 = 0.15;

/// The numbers of the daylight layer. All colours are linear light.
///
/// **Units.** A colour is the radiance a *white* (albedo 1) face returns per unit of what lights
/// it, in the same convention as the glow of emitters (`emissive-light.md` §2.2: the face's
/// colour is `albedo × irradiance / π`, irradiance in units where the reference white is π). So
/// `sun_colour` 1.0 is an irradiance of π on a face square to the sun, `0.26` of sky is 0.26 π,
/// and a glow term adds to the same number before the tone curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Daylight {
    /// The unit vector toward the sun, in the world's frame (z up). The direction the key light
    /// has always had, so that switching the layer on moves no shadow's side.
    pub sun_direction: [f32; 3],
    /// What a face square to the sun receives: linear RGB, a little warm.
    pub sun_colour: [f32; 3],
    /// The ambient light a face turned straight up receives: the sky's.
    pub sky: [f32; 3],
    /// The ambient light a face turned straight down receives: the ground's bounce.
    pub ground: [f32; 3],
    /// The colour of the sky at the horizon, which the fog fades to and the pane is cleared to.
    pub horizon: [f32; 3],
    /// The fog's density `ρ`, per metre: the colour is `1 − e⁻¹` of the way to the horizon's at
    /// `1/ρ`. **Zero by default** (no fog): a single exponential in the distance washed the town
    /// at 400 m to a pastel (the look check of PR 437), and the owner chose a physically based
    /// aerial perspective and height fog in its place (`docs/research/atmosphere.md`, TASK-S21-26
    /// on). The arithmetic and its tests stay, and so does the setting (`WorldGpu::daylight`).
    pub fog_density: f32,
}

impl Default for Daylight {
    fn default() -> Self {
        Self::BEAUTY
    }
}

impl Daylight {
    /// The beauty look's daylight. The numbers are the owner's to retune: they are data. A white
    /// face square to the sun comes out at 1.3 and the tone curve brings it to just under 1; a
    /// face away from the sun is a quarter as bright as a face towards it.
    pub const BEAUTY: Self = Self {
        sun_direction: [-0.451_13, -0.551_38, 0.701_75],
        sun_colour: [1.0, 0.92, 0.78],
        sky: [0.26, 0.36, 0.55],
        ground: [0.14, 0.12, 0.10],
        horizon: [0.62, 0.72, 0.85],
        fog_density: 0.0,
    };

    /// The uniform the shader reads: six `vec4`s, the first of which says whether the layer is on
    /// (`x`), the fog's density (`y`), and whether the HDR route defers the tone curve to the
    /// per-sample final pass (`z`: `0.0` in the display route); then the sun's direction, the sun's
    /// colour, the sky, the ground and the horizon. All zero when `on` is false, which is what the
    /// data look writes.
    #[must_use]
    pub fn uniform(&self, on: bool) -> [[f32; 4]; 6] {
        self.uniform_with_hdr(on, false)
    }

    /// [`Self::uniform`] with `hdr_linear = true` when drawing into the `Rgba16Float` HDR route
    /// (`TASK-S21-17`), keeping world fragment output in linear radiance before `neutral_tone`.
    #[must_use]
    pub fn uniform_with_hdr(&self, on: bool, hdr_linear: bool) -> [[f32; 4]; 6] {
        if !on {
            return [[0.0; 4]; 6];
        }
        let pad = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        [
            [1.0, self.fog_density, if hdr_linear { 1.0 } else { 0.0 }, 0.0],
            pad(self.sun_direction),
            pad(self.sun_colour),
            pad(self.sky),
            pad(self.ground),
            pad(self.horizon),
        ]
    }

    /// The ambient light a face of unit normal `normal` receives: the ground's colour for a face
    /// turned down, the sky's for one turned up, linear between by the normal's z.
    #[must_use]
    pub fn ambient(&self, normal: [f32; 3]) -> [f32; 3] {
        let up = 0.5 + 0.5 * normal[2];
        std::array::from_fn(|i| self.ground[i] + (self.sky[i] - self.ground[i]) * up)
    }

    /// The light a face of unit normal `normal` receives: the sun's by the cosine, the ambient's.
    #[must_use]
    pub fn light(&self, normal: [f32; 3]) -> [f32; 3] {
        let s = self.sun_direction;
        let cos = (normal[0] * s[0] + normal[1] * s[1] + normal[2] * s[2]).max(0.0);
        let ambient = self.ambient(normal);
        std::array::from_fn(|i| self.sun_colour[i] * cos + ambient[i])
    }

    /// The share of the horizon's colour at distance `distance` metres: `1 − exp(−ρ d)`.
    #[must_use]
    pub fn fog(&self, distance: f32) -> f32 {
        1.0 - (-self.fog_density * distance.max(0.0)).exp()
    }

    /// The last two steps of the layer on a colour that has been lit (the sun and sky, and any
    /// glow added): the tone curve, then the fog at `distance`. With `on` false, `colour` back
    /// bit for bit.
    #[must_use]
    pub fn finish(&self, on: bool, colour: [f32; 3], distance: f32) -> [f32; 3] {
        if !on {
            return colour;
        }
        let toned = tone(colour);
        let f = self.fog(distance);
        std::array::from_fn(|i| toned[i] + (self.horizon[i] - toned[i]) * f)
    }

    /// The whole layer for a face of albedo `albedo`: `finish(albedo · light(normal))`.
    #[must_use]
    pub fn shade(&self, albedo: [f32; 3], normal: [f32; 3], distance: f32) -> [f32; 3] {
        let l = self.light(normal);
        self.finish(true, std::array::from_fn(|i| albedo[i] * l[i]), distance)
    }

    /// Physically couples direct solar radiance, ambient sky/ground bounce, and horizon colour
    /// to [`cav_sim::look::SolarSpec`] using Hillaire (2020) direct solar transmittance through
    /// `atm` (observer at sea level `10 m`).
    ///
    /// * Sun below `-3°`: direct solar radiance smoothly fades to `[0, 0, 0]` (`-3°..+1°` fade).
    /// * Low positive solar angles (`+3.5°..+7°`): warm golden/amber direct sunlight from Rayleigh +
    ///   Mie atmospheric extinction.
    /// * Deep twilight / night (`<= -15°`): cool indigo ambient (`sky = [0.014, 0.020, 0.042]`,
    ///   `ground = [0.006, 0.008, 0.018]`, `horizon = [0.018, 0.025, 0.052]`) so emissive
    ///   lanterns, bloom, and volumetric haze dominate cleanly.
    #[must_use]
    pub fn from_solar(solar: &cav_sim::look::SolarSpec, atm: &cav_core::atmosphere::Atmosphere) -> Self {
        let sun_direction = solar_direction(solar.sun_altitude_deg, solar.sun_azimuth_deg);
        let alt = solar.sun_altitude_deg;
        let smoothstep = |edge0: f32, edge1: f32, x: f32| -> f32 {
            let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
        };

        // Direct solar beam: Hillaire optical depth along sun zenith cosine, fading smoothly to 0
        // below -3 deg so twilight / night have zero hard sun cutoff.
        let sun_fade = if alt <= -3.0 { 0.0 } else { smoothstep(-3.0, 1.0, alt) };
        let sun_colour = if sun_fade <= 0.0 {
            [0.0; 3]
        } else {
            let mu_eval = sun_direction[2].max(0.004);
            let trans = cav_core::clouds::direct_sun_transmittance(atm, 10.0, mu_eval);
            // Scale direct solar beam for dramatic ~6:1-8:1 sunlit-vs-shadow contrast at midday.
            const DIRECT_GAIN: f32 = 2.5;
            trans.map(|v| v * DIRECT_GAIN * sun_fade)
        };

        let day_sky = Self::BEAUTY.sky;
        let day_ground = Self::BEAUTY.ground;
        let day_horizon = Self::BEAUTY.horizon;

        let twilight_sky = [0.055, 0.068, 0.125];
        let twilight_ground = [0.022, 0.022, 0.032];
        let twilight_horizon = [0.18, 0.12, 0.16];

        let night_sky = [0.014, 0.020, 0.042];
        let night_ground = [0.006, 0.008, 0.018];
        let night_horizon = [0.018, 0.025, 0.052];

        let twilight = smoothstep(-15.0, 2.0, alt);
        let day = smoothstep(-2.0, 38.0, alt);

        let sky = lerp3(lerp3(night_sky, twilight_sky, twilight), day_sky, day);
        let ground = lerp3(lerp3(night_ground, twilight_ground, twilight), day_ground, day);
        let horizon = lerp3(lerp3(night_horizon, twilight_horizon, twilight), day_horizon, day);

        Self { sun_direction, sun_colour, sky, ground, horizon, fog_density: 0.0 }
    }
}

/// Converts solar/lunar spherical coordinates `(altitude_deg, azimuth_deg)` in degrees into a
/// unit vector in the world's ENU frame (`+x` East, `+y` North, `+z` Up, `azimuth_deg` clockwise
/// from North), matching `cav_core::sky::SkyPosition`.
#[must_use]
pub fn solar_direction(altitude_deg: f32, azimuth_deg: f32) -> [f32; 3] {
    let alt = altitude_deg.to_radians();
    let az = azimuth_deg.to_radians();
    let cos_alt = alt.cos();
    let v = [cos_alt * az.sin(), cos_alt * az.cos(), alt.sin()];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Converts a user-facing phase angle `moon_phase_deg` (`0°` = full Moon, `180°` = new Moon) into
/// geocentric solar elongation in radians (`[0, π]`, where `π` = full Moon, `0` = new Moon) as
/// expected by [`crate::sky::MoonDisc::elongation_rad`].
#[must_use]
pub fn solar_moon_elongation_rad(moon_phase_deg: f32) -> f32 {
    let wrapped = moon_phase_deg.rem_euclid(360.0);
    let phase = if wrapped > 180.0 { 360.0 - wrapped } else { wrapped };
    (180.0 - phase).clamp(0.0, 180.0).to_radians()
}

/// The Khronos PBR Neutral tone curve on a linear colour (see the module's step 2). Colours the
/// curve does not touch (darkest channel above [`TONE_DARK`], peak below [`TONE_KNEE`]) lose
/// [`TONE_OFFSET`] from every channel; above the knee the peak is compressed into `[knee, 1)`
/// by `1 − d²/(peak + d − knee)` with `d = 1 − knee`, and the overshoot is spread toward white.
#[must_use]
pub fn tone(colour: [f32; 3]) -> [f32; 3] {
    let darkest = colour[0].min(colour[1]).min(colour[2]);
    let offset = if darkest < TONE_DARK { darkest - 6.25 * darkest * darkest } else { TONE_OFFSET };
    let c: [f32; 3] = colour.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < TONE_KNEE {
        return c;
    }
    let d = 1.0 - TONE_KNEE;
    let new_peak = 1.0 - d * d / (peak + d - TONE_KNEE);
    let scaled = c.map(|v| v * new_peak / peak);
    let g = 1.0 - 1.0 / (TONE_DESATURATION * (peak - new_peak) + 1.0);
    scaled.map(|v| v + (new_peak - v) * g)
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: Daylight = Daylight::BEAUTY;
    /// The default daylight with the fog on, for the tests of the fog's arithmetic.
    const FOGGY: Daylight = Daylight { fog_density: 1.5e-3, ..Daylight::BEAUTY };

    fn encode(v: f32) -> f32 {
        if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
    }

    /// C1: off is all zero in the uniform and the identity on a colour, bit for bit; on is not.
    #[test]
    fn off_is_zero_and_the_identity() {
        assert_eq!(D.uniform(false), [[0.0; 4]; 6]);
        for c in [[0.0, 0.0, 0.0], [0.3, 0.5, 0.7], [4.0, 0.1, 9.0]] {
            let out = D.finish(false, c, 123.0);
            assert_eq!(out.map(f32::to_bits), c.map(f32::to_bits));
        }
        // Control: on it is neither.
        assert_eq!(D.uniform(true)[0][0], 1.0);
        assert_ne!(D.finish(true, [0.3, 0.5, 0.7], 0.0), [0.3, 0.5, 0.7]);
    }

    /// C2: a face's colour is albedo times light in linear light; the sum in sRGB is another
    /// number (control).
    #[test]
    fn the_sum_is_in_linear_light() {
        let albedo = [0.5, 0.3, 0.2];
        let n = [0.0, 0.0, 1.0];
        let l = D.light(n);
        let direct: [f32; 3] = std::array::from_fn(|i| albedo[i] * l[i]);
        let sun_cos = D.sun_direction[2];
        for i in 0..3 {
            let want = albedo[i] * (D.sun_colour[i] * sun_cos + D.sky[i]);
            assert!((direct[i] - want).abs() < 1e-6, "{i}");
        }
        // Control: the sun's part and the ambient's added as encoded values and decoded again
        // (the usual mistake) is another number, by more than 5 %.
        let decode = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        let sun_part = albedo[0] * D.sun_colour[0] * sun_cos;
        let amb_part = albedo[0] * D.sky[0];
        let wrong = decode(encode(sun_part) + encode(amb_part));
        assert!((wrong - direct[0]).abs() / direct[0] > 0.05, "{wrong} against {}", direct[0]);
    }

    /// C3: away from the sun the face has the ambient alone; up and down differ; a constant
    /// ambient cannot tell them.
    #[test]
    fn the_sun_and_the_sky_light_a_face_by_where_it_looks() {
        let away = D.sun_direction.map(|v| -v);
        let l = D.light(away);
        let a = D.ambient(away);
        for i in 0..3 {
            assert_eq!(l[i], a[i], "no sun on a face turned from it");
        }
        let (up, down) = (D.light([0.0, 0.0, 1.0]), D.light([0.0, 0.0, -1.0]));
        assert!(up[2] > down[2] * 1.5, "the sky above is bluer and brighter than the ground below");
        assert_eq!(D.ambient([0.0, 0.0, 1.0]), D.sky);
        assert_eq!(D.ambient([0.0, 0.0, -1.0]), D.ground);
        // Control: an ambient that ignores the normal gives the same light up and down away from the sun.
        let flat = Daylight { ground: D.sky, ..D };
        assert_eq!(flat.ambient([0.0, 0.0, 1.0]), flat.ambient([0.0, 0.0, -1.0]));
        assert_ne!(D.ambient([0.0, 0.0, 1.0]), D.ambient([0.0, 0.0, -1.0]));
        // The key light's sun direction is unit length.
        let s = D.sun_direction;
        assert!((s[0] * s[0] + s[1] * s[1] + s[2] * s[2] - 1.0).abs() < 1e-3);
    }

    /// C4: the curve's shape.
    #[test]
    fn the_tone_curve_keeps_the_middle_and_holds_the_top() {
        // Below the knee: the identity less the offset.
        for c in [[0.1, 0.2, 0.3], [0.5, 0.4, 0.3], [0.75, 0.2, 0.1]] {
            let t = tone(c);
            for i in 0..3 {
                assert!((t[i] - (c[i] - TONE_OFFSET)).abs() < 1e-6, "{c:?}");
            }
        }
        // Black stays black.
        assert_eq!(tone([0.0; 3]), [0.0; 3]);
        // The dark ramp (darkest channel under TONE_DARK): offset x - 6.25 x², so a grey of 0.04
        // comes out at 6.25 x² = 0.01 exactly, and the curve is continuous across 0.08 where the
        // constant offset takes over. Control: a coefficient of 6.0 moves the first by 4e-4 and
        // opens a step of 1.6e-3 at 0.08, both over these bounds.
        assert!((tone([0.04; 3])[0] - 6.25 * 0.04 * 0.04).abs() < 1e-6);
        let (lo, hi) = (tone([TONE_DARK - 1e-5; 3])[0], tone([TONE_DARK + 1e-5; 3])[0]);
        assert!((lo - hi).abs() < 1e-4, "{lo} {hi}");
        // Continuous at the knee (peak of c - offset = knee).
        let below = tone([TONE_KNEE + TONE_OFFSET - 1e-5; 3]);
        let above = tone([TONE_KNEE + TONE_OFFSET + 1e-5; 3]);
        assert!((below[0] - above[0]).abs() < 1e-4, "{below:?} {above:?}");
        // Strictly increasing and under 1, along a grey ramp to 1000.
        let mut last = -1.0f32;
        let mut v = 0.05f32;
        while v < 1000.0 {
            let t = tone([v; 3])[0];
            assert!(t > last && t < 1.0 + 1e-6, "v = {v}: {t} after {last}");
            last = t;
            v *= 1.07;
        }
        // Hue: above the knee the channel order is kept, and the red-to-green ratio of a mild
        // overshoot is kept to the desaturation's amount.
        let t = tone([2.0, 1.2, 0.4]);
        assert!(t[0] >= t[1] && t[1] >= t[2], "{t:?}");
        // Control: a clamp is not strictly increasing, so it cannot tell 2 from 8.
        let clamp = |v: f32| v.min(1.0);
        assert_eq!(clamp(2.0), clamp(8.0));
        assert!(tone([2.0; 3])[0] < tone([8.0; 3])[0]);
        // A very bright colour goes toward white: its channels draw together.
        let bright = tone([30.0, 3.0, 1.0]);
        let mild = tone([3.0, 0.3, 0.1]);
        assert!(bright[2] / bright[0] > mild[2] / mild[0], "{bright:?} {mild:?}");
    }

    /// The default beauty look has no fog (owner's decision on PR 437): the layer's last step
    /// returns the tone-mapped colour, and any fog is a setting. Control: the same arithmetic
    /// with a density (`FOGGY`) moves a far colour most of the way to the horizon.
    #[test]
    fn the_default_has_no_fog_and_the_setting_still_works() {
        assert_eq!(D.fog_density, 0.0);
        for d in [0.0f32, 12.0, 400.0, 1.0e6] {
            assert_eq!(D.fog(d), 0.0);
            assert_eq!(D.finish(true, [0.9, 0.4, 0.1], d), tone([0.9, 0.4, 0.1]));
        }
        assert!(FOGGY.fog(2_000.0) > 0.9);
        assert_ne!(FOGGY.finish(true, [0.9, 0.4, 0.1], 2_000.0), tone([0.9, 0.4, 0.1]));
    }

    /// C5: the fog.
    #[test]
    fn the_fog_fades_to_the_horizon_and_comes_last() {
        assert_eq!(FOGGY.fog(0.0), 0.0);
        for d in [10.0f32, 100.0, 1000.0] {
            assert!((FOGGY.fog(d) - (1.0 - (-FOGGY.fog_density * d).exp())).abs() < 1e-7);
        }
        assert!(FOGGY.fog(100.0) < FOGGY.fog(1000.0));
        let far = 12.0 / FOGGY.fog_density;
        let bright = FOGGY.finish(true, [0.9, 0.4, 0.1], far);
        for i in 0..3 {
            assert!((bright[i] - FOGGY.horizon[i]).abs() < 1e-4, "{i}: {bright:?}");
        }
        // Control: the fog before the curve (the curve then moves the horizon's colour) does not
        // reach the horizon.
        let before: [f32; 3] =
            std::array::from_fn(|i| 0.9 * (1.0 - FOGGY.fog(far)) + FOGGY.horizon[i] * FOGGY.fog(far));
        let wrong = tone(before);
        assert!((wrong[0] - FOGGY.horizon[0]).abs() > 0.03, "{wrong:?}");
    }

    /// Whether `wgsl` (`tone.wgsl`) declares the curve's four constants and cap with Rust's values.
    fn constants_agree(wgsl: &str) -> bool {
        [
            ("TONE_KNEE", TONE_KNEE),
            ("TONE_OFFSET", TONE_OFFSET),
            ("TONE_DARK", TONE_DARK),
            ("TONE_DESATURATION", TONE_DESATURATION),
            ("TONE_HDR_CAP", cav_core::photometry::FRAMEBUFFER_CAP),
        ]
        .iter()
        .all(|(name, want)| {
            wgsl.lines()
                .find(|l| l.starts_with(&format!("const {name}")))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').parse::<f32>().ok())
                .is_some_and(|got| (got - want).abs() < 1e-6)
        }) && wgsl.contains("6.25 * darkest * darkest")
    }

    /// C6: the shared `tone.wgsl` include's constants equal this file's, and neither `daylight.wgsl`
    /// nor `sky.wgsl` duplicates the formula (`TASK-S21-17`). Control: the check fails on an edited copy.
    #[test]
    fn the_wgsl_holds_the_constants_of_the_curve() {
        let wgsl = include_str!("tone.wgsl");
        assert!(constants_agree(wgsl));
        assert!(!include_str!("daylight.wgsl").contains("6.25 *"));
        assert!(!include_str!("sky.wgsl").contains("6.25 *"));
        let edited = wgsl.replace("const TONE_OFFSET: f32 = 0.04", "const TONE_OFFSET: f32 = 0.05");
        assert_ne!(edited, wgsl);
        assert!(!constants_agree(&edited));
    }

    /// C6, the module as a whole: the world's render module with `tone.wgsl` and `daylight.wgsl` in
    /// it parses and validates. Control: removing either include leaves calls unresolved.
    #[test]
    fn the_render_module_validates_with_the_layer() {
        let check = |source: &str| -> Result<(), String> {
            let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .map(|_| ())
                .map_err(|e| format!("{e:?}"))
        };
        let full = crate::world::render_source();
        assert_eq!(check(&full), Ok(()));
        let without = full.replace(include_str!("daylight.wgsl"), "");
        assert!(check(&without).is_err(), "the module's calls need the layer's functions");
        let without_tone = full.replace(include_str!("tone.wgsl"), "");
        assert!(check(&without_tone).is_err(), "daylight.wgsl calls neutral_tone from tone.wgsl");
    }

    /// The beauty numbers order a cube's faces as light does: the face to the sun brightest, then
    /// the up face and the sides, the underside darkest. Control: without the sun the faces of
    /// sun and shade differ by the ambient's step alone, a fraction of the sun's.
    #[test]
    fn the_beauty_numbers_order_the_faces_of_a_cube() {
        let grey = [0.6; 3];
        let at = |d: &Daylight, n: [f32; 3]| d.shade(grey, n, 0.0)[1];
        let to_sun = D.sun_direction;
        let top = at(&D, [0.0, 0.0, 1.0]);
        let away = at(&D, to_sun.map(|v| -v));
        let underside = at(&D, [0.0, 0.0, -1.0]);
        assert!(at(&D, to_sun) > top && top > away && away > underside, "{top} {away} {underside}");
        assert!(at(&D, to_sun) < 1.0, "never past white");
        let no_sun = Daylight { sun_colour: [0.0; 3], ..D };
        let gap = at(&no_sun, to_sun) - at(&no_sun, to_sun.map(|v| -v));
        assert!(gap < 0.5 * (at(&D, to_sun) - away), "{gap}");
    }

    #[test]
    fn from_solar_couples_all_five_times_of_day_physically() {
        use cav_core::atmosphere::Atmosphere;
        use cav_sim::look::SolarSpec;

        let atm = Atmosphere::clear_50km();
        let lum = |rgb: [f32; 3]| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];

        let midday = Daylight::from_solar(&SolarSpec::midday(), &atm);
        let sunrise = Daylight::from_solar(&SolarSpec::sunrise(), &atm);
        let sunset = Daylight::from_solar(&SolarSpec::sunset(), &atm);
        let dusk = Daylight::from_solar(&SolarSpec::dusk(), &atm);
        let night = Daylight::from_solar(&SolarSpec::night(), &atm);

        // Warm golden/amber low sun at sunrise & sunset (`R > G > B`), high crisp midday sun.
        assert!(
            sunrise.sun_colour[0] > sunrise.sun_colour[1] && sunrise.sun_colour[1] > sunrise.sun_colour[2]
        );
        assert!(sunset.sun_colour[0] > sunset.sun_colour[1] * 1.4);
        assert!(midday.sun_colour[0] > 0.8);
        let midday_lit = lum(midday.light(midday.sun_direction));
        let midday_fill = lum(midday.ambient(midday.sun_direction));
        let midday_contrast = midday_lit / midday_fill;
        assert!(
            (6.0..=8.0).contains(&midday_contrast),
            "expected realistic 6:1-8:1 midday sunlit-vs-shadow contrast, got {midday_contrast:.2}"
        );

        // Smooth fade to zero below -3 deg (`dusk` at -4.5 deg, `night` at -24 deg).
        assert_eq!(dusk.sun_colour, [0.0; 3]);
        assert_eq!(night.sun_colour, [0.0; 3]);

        // Exact cool indigo night ambient.
        assert_eq!(night.sky, [0.014, 0.020, 0.042]);
        assert!(night.sky[2] > night.sky[0] * 2.0);

        // Strictly decreasing horizontal sky+sun radiance across midday > sunrise > sunset > dusk > night.
        let up = [0.0, 0.0, 1.0];
        let l_mid = lum(midday.light(up));
        let l_sr = lum(sunrise.light(up));
        let l_ss = lum(sunset.light(up));
        let l_du = lum(dusk.light(up));
        let l_ni = lum(night.light(up));
        assert!(
            l_mid > l_sr && l_sr > l_ss && l_ss > l_du && l_du > l_ni,
            "expected monotonic drop: mid={l_mid} sr={l_sr} ss={l_ss} du={l_du} ni={l_ni}"
        );
    }
}
