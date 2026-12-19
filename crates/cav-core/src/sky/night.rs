//! Night-sky background emission components and continuous twilight-to-night handover controls
//! (`TASK-S21-31`, `docs/research/atmosphere.md` §§2.2, 3.3, 4.4, 5.4).
//!
//! ## Emission components and stated radiometric-to-photometric conversion
//! Following Jensen (*Realistic modelling of the night sky*, 2001 §6), moonless night-sky
//! radiance above the attenuating lower atmosphere comprises four independent terms stored as
//! separate data fields in `W / (m² · sr)`:
//! 1. **Airglow** (`airglow_w_m2_sr`, default `5.1 × 10⁻⁸ W/(m² · sr)`): line-dominated mesospheric
//!    O I (`557.7 nm`, `630.0 nm`) and Na D (`589.0/589.6 nm`) emission from a thin spherical shell
//!    at altitude `airglow_layer_height_m` (default `90 km`), brightened toward the limb by the van
//!    Rhijn geometric factor `1 / √(1 − (R_g / (R_g + h_ag))² (1 − μ²))`. Line-dominated at
//!    `557.7 nm`, converted at **`500 lm / W`** -> `2.55 × 10⁻⁵ cd/m²` TOA (`8.01 × 10⁻¹⁰` unit
//!    whites).
//! 2. **Zodiacal light** (`zodiacal_w_m2_sr`, default `1.2 × 10⁻⁷ W/(m² · sr)`), broadband visible.
//! 3. **Integrated starlight** (`integrated_starlight_w_m2_sr`, default `3.0 × 10⁻⁸ W/(m² · sr)`),
//!    unresolved faint stars below the discrete-star catalogue limit.
//! 4. **Diffuse galactic light** (`galactic_light_w_m2_sr`, default `1.0 × 10⁻⁸ W/(m² · sr)`),
//!    broadband continuum scattered off interstellar dust.
//!
//! Broadband visible-band (`400–700 nm`) terms convert at **`234 lm / W`** (`93.7 lm/W` total
//! solar efficacy divided by `0.40` visible-band solar fraction), yielding `2.81 × 10⁻⁵`,
//! `7.02 × 10⁻⁶`, and `2.34 × 10⁻⁶ cd/m²` TOA respectively (`6.29 × 10⁻⁵ cd/m²` total TOA zenith
//! luminance = `1.98 × 10⁻⁹` unit whites at `1 unit white = 10⁵ / π cd/m²`).
//!
//! ## Frame and handover
//! Along sky rays leaving the atmosphere (`μ >= horizon_cos`), the airglow shell (scaled by its
//! van Rhijn factor) plus the three broadband terms are attenuated by atmospheric transmittance
//! `T(h_0, μ)` from `TransmittanceLut`. Under [`HandoverControl::None`] (default), both LUT
//! scattering and night-sky emission stay active at every solar elevation, yielding a strictly
//! continuous day-twilight-night handover (`<= 2 %` per `0.1°` pre-exposed step).

use crate::photometry::{LUMA, Photometry};

/// Solar altitude threshold defining astronomical night (degrees, `-18.0°`, `atmosphere.md` §3.3).
pub const ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG: f64 = -18.0;

/// Sine of the `-18°` astronomical-night threshold (`sin(-18°) ≈ -0.309017`), used by
/// [`HandoverControl::HardSwitchMinus18`].
pub const HARD_SWITCH_MINUS_18_SIN: f32 = -0.309_017;

/// Jensen (2001) §6 zenith mesospheric airglow radiance, `W / (m² · sr)` (`5.1 × 10⁻⁸`).
pub const JENSEN_AIRGLOW_W_M2_SR: f64 = 5.1e-8;
/// Jensen (2001) §6 zodiacal light radiance, `W / (m² · sr)` (`1.2 × 10⁻⁷`).
pub const JENSEN_ZODIACAL_W_M2_SR: f64 = 1.2e-7;
/// Jensen (2001) §6 integrated faint starlight radiance, `W / (m² · sr)` (`3.0 × 10⁻⁸`).
pub const JENSEN_INTEGRATED_STARLIGHT_W_M2_SR: f64 = 3.0e-8;
/// Jensen (2001) §6 diffuse galactic light radiance, `W / (m² · sr)` (`1.0 × 10⁻⁸`).
pub const JENSEN_GALACTIC_LIGHT_W_M2_SR: f64 = 1.0e-8;
/// Jensen (2001) §6 combined unresolved integrated starlight plus diffuse galactic light radiance,
/// `W / (m² · sr)` (`3.0 × 10⁻⁸ + 1.0 × 10⁻⁸ = 4.0 × 10⁻⁸`, `atmosphere.md` §5.3).
pub const JENSEN_MILKY_WAY_W_M2_SR: f64 = JENSEN_INTEGRATED_STARLIGHT_W_M2_SR + JENSEN_GALACTIC_LIGHT_W_M2_SR;
/// Nominal mesospheric airglow emission shell altitude above ground, metres (`90 km`; Jensen 2001
/// §6 notes 80–110 km).
pub const JENSEN_AIRGLOW_LAYER_HEIGHT_M: f64 = 90_000.0;

/// Photopic luminous efficacy of `557.7 nm` O I line-dominated airglow, `lm / W` (`~500 lm/W`).
pub const AIRGLOW_LUMINOUS_EFFICACY_LM_W: f64 = 500.0;
/// Photopic luminous efficacy of broadband visible-band night continuum (`400–700 nm`, `93.7 / 0.40`),
/// `lm / W` (`234 lm/W`).
pub const BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W: f64 = 234.0;

/// Test control selecting physical continuous twilight-to-night handover vs a hard `-18°` switch
/// (`TASK-S21-31` `TW-1` paired failing control).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandoverControl {
    /// Physical continuous handover: LUT scattering and night-sky emission run smoothly across all
    /// solar elevations without switches or ramps.
    #[default]
    None,
    /// Paired failing control (`TW-1`): hard-switches solar sky scattering off and night-sky emission
    /// on across `-18.0°` solar elevation, creating a `> 2 %` neighbour luminance discontinuity.
    HardSwitchMinus18,
}

/// Night-sky background emission components as separate data fields (`atmosphere.md` §5.4).
///
/// Radiances are in `W / (m² · sr)` at the top of the attenuating lower atmosphere (`airglow` at
/// `airglow_layer_height_m`); all components are physical non-negative scalars that can be tuned or
/// zeroed independently.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NightSky {
    /// Mesospheric O I / Na D airglow zenith radiance, `W / (m² · sr)` (default `5.1 × 10⁻⁸`).
    pub airglow_w_m2_sr: f64,
    /// Zodiacal dust-scattered sunlight radiance, `W / (m² · sr)` (default `1.2 × 10⁻⁷`).
    pub zodiacal_w_m2_sr: f64,
    /// Unresolved faint-star background radiance, `W / (m² · sr)` (default `3.0 × 10⁻⁸`).
    pub integrated_starlight_w_m2_sr: f64,
    /// Diffuse galactic and cosmic background radiance, `W / (m² · sr)` (default `1.0 × 10⁻⁸`).
    pub galactic_light_w_m2_sr: f64,
    /// Altitude of the thin airglow emission shell above the planet surface, metres (`90 000 m`).
    pub airglow_layer_height_m: f64,
}

impl Default for NightSky {
    fn default() -> Self {
        Self::JENSEN_2001
    }
}

impl NightSky {
    /// Default Jensen (2001) §6 moonless night-sky budget (`6.29 × 10⁻⁵ cd/m²` TOA zenith).
    pub const JENSEN_2001: Self = Self {
        airglow_w_m2_sr: JENSEN_AIRGLOW_W_M2_SR,
        zodiacal_w_m2_sr: JENSEN_ZODIACAL_W_M2_SR,
        integrated_starlight_w_m2_sr: JENSEN_INTEGRATED_STARLIGHT_W_M2_SR,
        galactic_light_w_m2_sr: JENSEN_GALACTIC_LIGHT_W_M2_SR,
        airglow_layer_height_m: JENSEN_AIRGLOW_LAYER_HEIGHT_M,
    };

    /// Zero night-sky emission (`TASK-S21-31` `TW-3` failing control and vacuum sky control).
    pub const OFF: Self = Self {
        airglow_w_m2_sr: 0.0,
        zodiacal_w_m2_sr: 0.0,
        integrated_starlight_w_m2_sr: 0.0,
        galactic_light_w_m2_sr: 0.0,
        airglow_layer_height_m: JENSEN_AIRGLOW_LAYER_HEIGHT_M,
    };

    /// Airglow zenith luminance before lower-atmosphere attenuation, `cd / m²`.
    #[must_use]
    pub fn airglow_cd_m2(self) -> f64 {
        self.airglow_w_m2_sr.max(0.0) * AIRGLOW_LUMINOUS_EFFICACY_LM_W
    }

    /// Combined broadband continuum (`zodiacal + integrated_starlight + galactic_light`) TOA
    /// luminance, `cd / m²`.
    #[must_use]
    pub fn broadband_cd_m2(self) -> f64 {
        let sum = self.zodiacal_w_m2_sr.max(0.0)
            + self.integrated_starlight_w_m2_sr.max(0.0)
            + self.galactic_light_w_m2_sr.max(0.0);
        sum * BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W
    }

    /// Zodiacal-only broadband TOA luminance (`cd / m²`) used when the spatial Milky Way map
    /// supplies `integrated_starlight + galactic_light` (`TASK-S21-33`).
    #[must_use]
    pub fn broadband_zodiacal_only_cd_m2(self) -> f64 {
        self.zodiacal_w_m2_sr.max(0.0) * BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W
    }

    /// Total top-of-atmosphere zenith luminance sum of all four Jensen components, `cd / m²`.
    #[must_use]
    pub fn toa_zenith_cd_m2(self) -> f64 {
        self.airglow_cd_m2() + self.broadband_cd_m2()
    }

    /// Airglow zenith radiance in beauty-look unit whites (`1 unit white = unit_white_lux / π cd/m²`).
    #[must_use]
    pub fn airglow_unit_whites(self, photometry: Photometry) -> f64 {
        photometry.from_cd_m2(self.airglow_cd_m2())
    }

    /// Combined broadband night continuum radiance in beauty-look unit whites.
    #[must_use]
    pub fn broadband_unit_whites(self, photometry: Photometry) -> f64 {
        photometry.from_cd_m2(self.broadband_cd_m2())
    }

    /// Zodiacal-only broadband radiance in beauty-look unit whites when the spatial Milky Way map
    /// supplies `integrated_starlight + galactic_light`.
    #[must_use]
    pub fn broadband_zodiacal_only_unit_whites(self, photometry: Photometry) -> f64 {
        photometry.from_cd_m2(self.broadband_zodiacal_only_cd_m2())
    }

    /// Total TOA zenith radiance in beauty-look unit whites.
    #[must_use]
    pub fn toa_zenith_unit_whites(self, photometry: Photometry) -> f64 {
        photometry.from_cd_m2(self.toa_zenith_cd_m2())
    }

    /// Squared spherical radius ratio `(R_g + h_0)² / (R_g + h_ag)²` clamped below `1.0` for the
    /// van Rhijn airglow shell factor (`0.0` if `airglow_layer_height_m <= 0`).
    #[must_use]
    pub fn van_rhijn_ratio_sq(self, ground_radius_m: f32, observer_height_m: f32) -> f32 {
        let h_ag = self.airglow_layer_height_m as f32;
        if !(h_ag.is_finite() && h_ag > 0.0) {
            return 0.0;
        }
        let r_obs = ground_radius_m + observer_height_m.max(0.0);
        let r_ag = (ground_radius_m + h_ag).max(r_obs + 1.0);
        let ratio = (r_obs / r_ag).clamp(0.0, 0.999_9);
        ratio * ratio
    }

    /// van Rhijn geometric limb-brightening factor `1 / √(1 − ratio² (1 − μ²))` (`>= 1.0`) along a
    /// ray with zenith cosine `mu` leaving the planet atmosphere.
    #[must_use]
    pub fn van_rhijn_factor(self, ground_radius_m: f32, observer_height_m: f32, mu: f32) -> f32 {
        let ratio_sq = self.van_rhijn_ratio_sq(ground_radius_m, observer_height_m);
        let sin2 = (1.0 - mu * mu).max(0.0);
        let cos_shell = (1.0 - ratio_sq * sin2).max(1.0e-4).sqrt();
        1.0 / cos_shell
    }

    /// Transmitted night-sky radiance `(R, G, B)` in un-pre-exposed beauty-look unit whites along a
    /// ray leaving the atmosphere (`mu >= mu_horiz`), attenuated by `transmittance_rgb`.
    #[must_use]
    pub fn sample_atmo_exit(
        self,
        ground_radius_m: f32,
        observer_height_m: f32,
        mu: f32,
        transmittance_rgb: [f32; 3],
        photometry: Photometry,
    ) -> [f32; 3] {
        let ag = self.airglow_unit_whites(photometry) as f32;
        let bb = self.broadband_unit_whites(photometry) as f32;
        if ag == 0.0 && bb == 0.0 {
            return [0.0; 3];
        }
        let vr = self.van_rhijn_factor(ground_radius_m, observer_height_m, mu);
        let toa_uw = ag * vr + bb;
        [
            transmittance_rgb[0].max(0.0) * toa_uw,
            transmittance_rgb[1].max(0.0) * toa_uw,
            transmittance_rgb[2].max(0.0) * toa_uw,
        ]
    }

    /// Cosine-weighted mean sky emission radiance over an unobscured upper hemisphere in un-pre-exposed
    /// unit whites, used for below-horizon ground illumination at moonless night.
    #[must_use]
    pub fn hemispherical_mean_unit_whites(
        self,
        ground_radius_m: f32,
        observer_height_m: f32,
        photometry: Photometry,
    ) -> f32 {
        let ag = self.airglow_unit_whites(photometry) as f32;
        let bb = self.broadband_unit_whites(photometry) as f32;
        let r2 = self.van_rhijn_ratio_sq(ground_radius_m, observer_height_m);
        // Exact integral over upper hemisphere `∫_0^1 2 μ / √(1 − r² (1 − μ²)) dμ = 2 (1 − √(1 − r²)) / r²`.
        let mean_vr = if r2 > 1.0e-6 { 2.0 * (1.0 - (1.0 - r2).max(0.0).sqrt()) / r2 } else { 1.0 };
        // Typical clear-air hemispherical mean transmittance (~0.80) converts TOA -> ground bounce scale.
        0.80 * (ag * mean_vr + bb)
    }

    /// Computes Rec. 709 photopic luminance in `cd / m²` from unit-white `(R, G, B)`.
    #[must_use]
    pub fn rgb_unit_whites_to_cd_m2(rgb: [f32; 3], photometry: Photometry) -> f64 {
        let luma = f64::from(rgb[0]) * f64::from(LUMA[0])
            + f64::from(rgb[1]) * f64::from(LUMA[1])
            + f64::from(rgb[2]) * f64::from(LUMA[2]);
        photometry.to_cd_m2(luma)
    }
}

/// Naked-eye astronomical-night star visibility factor in `[0, 1]` as a function of solar altitude
/// in degrees: identically **`0.0`** above [`ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG`] (`-18°`), rising
/// smoothly across `[-24°, -18°]` during astronomical night (`atmosphere.md` §3.3).
#[must_use]
pub fn astronomical_star_visibility(sun_altitude_deg: f64) -> f64 {
    if !sun_altitude_deg.is_finite() || sun_altitude_deg > ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG {
        return 0.0;
    }
    let t = ((ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG - sun_altitude_deg) / 6.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
