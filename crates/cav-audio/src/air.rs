//! Atmospheric medium, temperature-dependent sound speed and ISO 9613-1:1993 pure-tone air
//! absorption (`TASK-S31-03`, `docs/research/audio.md` §§2.1, 5.1, 6.2 `SA-1`).
//!
//! Units and conventions:
//! - Ambient temperature `temperature_c` in degrees Celsius (`°C`, validated in
//!   `[MIN_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C]`), absolute temperature
//!   `T = temperature_c + 273.15` in kelvins (`K`);
//! - Relative humidity `relative_humidity_pct` in **per cent** (`0.0 ..= 100.0 %`, never a `0..1`
//!   fraction: `SA-1` control arm);
//! - Ambient atmospheric pressure `pressure_kpa` in kilopascals (`kPa`, reference
//!   `STANDARD_PRESSURE_KPA = 101.325 kPa`);
//! - Acoustic frequency `frequency_hz` in hertz (`Hz`), sound speed in `m/s`, attenuation
//!   coefficient `alpha` in `dB/m` (or `dB/km = 1 000 * dB/m`), propagation distance `r` in
//!   metres (`m`, clamped below [`crate::MIN_DISTANCE_M`] = `0.25 m`, reference distance
//!   [`REFERENCE_DISTANCE_M`] = `1.0 m`).
//! - **Portable bit-exact arithmetic**: uses only `+`, `-`, `*`, `/` and `sqrt` of `f64` together
//!   with [`cav_core::portable::ln`], [`cav_core::portable::exp`],
//!   [`cav_core::acoustics::portable_log10`] and [`cav_core::acoustics::db_to_amplitude_gain`].

use std::f64::consts::LN_10;

use cav_core::acoustics::{db_to_amplitude_gain, portable_log10};
use cav_core::portable;

use crate::{AudioError, EAR_BAND_CENTRES_HZ, EAR_BANDS, MIN_DISTANCE_M};

/// Minimum ambient air temperature accepted by [`AirMedium`], degrees Celsius (`-80.0 °C` =
/// `193.15 K`).
pub const MIN_AIR_TEMPERATURE_C: f64 = -80.0;

/// Maximum ambient air temperature accepted by [`AirMedium`], degrees Celsius (`100.0 °C` =
/// `373.15 K`).
pub const MAX_AIR_TEMPERATURE_C: f64 = 100.0;

/// Standard indoor/outdoor reference air temperature, degrees Celsius (`20.0 °C` = `293.15 K`).
pub const DEFAULT_AIR_TEMPERATURE_C: f64 = 20.0;

/// Default relative humidity, per cent (`70.0 %`, `docs/research/audio/audio_air.py`).
pub const DEFAULT_RELATIVE_HUMIDITY_PCT: f64 = 70.0;

/// Minimum ambient atmospheric pressure accepted by [`AirMedium`], kilopascals (`1.0 kPa`).
pub const MIN_AIR_PRESSURE_KPA: f64 = 1.0;

/// Maximum ambient atmospheric pressure accepted by [`AirMedium`], kilopascals (`1 000.0 kPa`).
pub const MAX_AIR_PRESSURE_KPA: f64 = 1_000.0;

/// ISO 9613-1 reference atmospheric pressure `p_r`, kilopascals (`101.325 kPa`).
pub const STANDARD_PRESSURE_KPA: f64 = 101.325;

/// Free-field reference distance `r_0` for `20 lg(r_0 / r) - alpha * r`, metres (`1.0 m`;
/// `docs/research/audio.md` §2.1, `SA-1`).
pub const REFERENCE_DISTANCE_M: f64 = 1.0;

/// Maximum acoustic frequency accepted by [`AirMedium::alpha_db_per_m`], hertz (`1.0e6 Hz`).
pub const MAX_AIR_FREQUENCY_HZ: f64 = 1.0e6;

/// ISO 9613-1 reference air temperature `T_0`, kelvins (`293.15 K` = `20.0 °C`).
const ISO_T0_K: f64 = 293.15;

/// ISO 9613-1 triple-point water temperature `T_{01}`, kelvins (`273.16 K` = `0.01 °C`).
const ISO_T01_K: f64 = 273.16;

/// Dry-air speed of sound `c(T_c) = 331.3 * sqrt(1 + T_c / 273.15)` in `m/s`
/// (`docs/research/audio.md` §5.1, `docs/research/audio/audio_air.py` A3: `343.21 m/s` at
/// `20 °C`).
///
/// # Errors
/// Returns [`AudioError::InvalidAirMedium`] if `temperature_c` is non-finite or outside
/// `[MIN_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C]`.
pub fn sound_speed_from_temperature_c(temperature_c: f64) -> Result<f64, AudioError> {
    if !(temperature_c.is_finite()
        && (MIN_AIR_TEMPERATURE_C..=MAX_AIR_TEMPERATURE_C).contains(&temperature_c))
    {
        return Err(AudioError::InvalidAirMedium { field: "temperature_c", value: temperature_c });
    }
    Ok(331.3 * (1.0 + temperature_c / 273.15).sqrt())
}

/// Validated homogeneous atmospheric medium for `R1`–`R4` sound propagation (ISO 9613-1:1993).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirMedium {
    temperature_c: f64,
    relative_humidity_pct: f64,
    pressure_kpa: f64,
    sound_speed_m_s: f64,
}

impl AirMedium {
    /// Validates and constructs an [`AirMedium`] with sound speed derived from `temperature_c` via
    /// [`sound_speed_from_temperature_c`].
    ///
    /// - `temperature_c`: degrees Celsius in `[-80.0, 100.0]`;
    /// - `relative_humidity_pct`: relative humidity in **per cent** `0.0 ..= 100.0`;
    /// - `pressure_kpa`: ambient pressure in kilopascals `1.0 ..= 1 000.0`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] naming the rejected parameter if any argument is
    /// non-finite or outside its physical domain.
    pub fn try_new(
        temperature_c: f64,
        relative_humidity_pct: f64,
        pressure_kpa: f64,
    ) -> Result<Self, AudioError> {
        let sound_speed_m_s = sound_speed_from_temperature_c(temperature_c)?;
        if !(relative_humidity_pct.is_finite() && (0.0..=100.0).contains(&relative_humidity_pct)) {
            return Err(AudioError::InvalidAirMedium {
                field: "relative_humidity_pct",
                value: relative_humidity_pct,
            });
        }
        if !(pressure_kpa.is_finite()
            && (MIN_AIR_PRESSURE_KPA..=MAX_AIR_PRESSURE_KPA).contains(&pressure_kpa))
        {
            return Err(AudioError::InvalidAirMedium { field: "pressure_kpa", value: pressure_kpa });
        }
        Ok(Self { temperature_c, relative_humidity_pct, pressure_kpa, sound_speed_m_s })
    }

    /// Standard `20.0 °C`, `70.0 % RH`, `101.325 kPa` atmosphere.
    #[must_use]
    pub fn standard_20c_70rh() -> Self {
        Self {
            temperature_c: DEFAULT_AIR_TEMPERATURE_C,
            relative_humidity_pct: DEFAULT_RELATIVE_HUMIDITY_PCT,
            pressure_kpa: STANDARD_PRESSURE_KPA,
            sound_speed_m_s: 331.3 * (1.0 + DEFAULT_AIR_TEMPERATURE_C / 273.15).sqrt(),
        }
    }

    /// Returns a copy with an explicit sound speed `sound_speed_m_s` (`m/s`, validated in
    /// `[1.0, 1.0e5] m/s`), useful when pinning `c = 343.2 m/s` directly (`SA-8`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if `sound_speed_m_s` is non-finite or outside
    /// `[1.0, 1.0e5]`.
    pub fn with_sound_speed_m_s(mut self, sound_speed_m_s: f64) -> Result<Self, AudioError> {
        if !(sound_speed_m_s.is_finite() && (1.0..=1.0e5).contains(&sound_speed_m_s)) {
            return Err(AudioError::InvalidAirMedium { field: "sound_speed_m_s", value: sound_speed_m_s });
        }
        self.sound_speed_m_s = sound_speed_m_s;
        Ok(self)
    }

    /// Ambient temperature, degrees Celsius (`°C`).
    #[must_use]
    pub const fn temperature_c(&self) -> f64 {
        self.temperature_c
    }

    /// Relative humidity, per cent (`0.0 ..= 100.0 %`).
    #[must_use]
    pub const fn relative_humidity_pct(&self) -> f64 {
        self.relative_humidity_pct
    }

    /// Ambient atmospheric pressure, kilopascals (`kPa`).
    #[must_use]
    pub const fn pressure_kpa(&self) -> f64 {
        self.pressure_kpa
    }

    /// Speed of sound in this medium, `m/s`.
    #[must_use]
    pub const fn sound_speed_m_s(&self) -> f64 {
        self.sound_speed_m_s
    }

    /// ISO 9613-1:1993 pure-tone atmospheric attenuation coefficient `alpha(f)` in **`dB/m`**
    /// (`docs/research/audio/audio_air.py` `iso9613_alpha`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if `frequency_hz` is negative, non-finite or above
    /// [`MAX_AIR_FREQUENCY_HZ`].
    pub fn alpha_db_per_m(&self, frequency_hz: f64) -> Result<f64, AudioError> {
        validate_air_frequency(frequency_hz)?;
        Ok(iso9613_alpha_inner(
            frequency_hz,
            self.temperature_c,
            self.relative_humidity_pct,
            self.pressure_kpa,
            true,
        ))
    }

    /// ISO 9613-1:1993 pure-tone atmospheric attenuation coefficient `alpha(f)` in **`dB/km`**.
    ///
    /// # Errors
    /// As [`Self::alpha_db_per_m`].
    pub fn alpha_db_per_km(&self, frequency_hz: f64) -> Result<f64, AudioError> {
        Ok(1_000.0 * self.alpha_db_per_m(frequency_hz)?)
    }

    /// ISO 9613-1:1993 attenuation `alpha` in **`dB/m`** at each of the 8 audible octave-band
    /// centres ([`EAR_BAND_CENTRES_HZ`]: `63 Hz … 8 000 Hz`).
    #[must_use]
    pub fn band_alpha_db_per_m(&self) -> [f64; EAR_BANDS] {
        EAR_BAND_CENTRES_HZ.map(|f| {
            iso9613_alpha_inner(f, self.temperature_c, self.relative_humidity_pct, self.pressure_kpa, true)
        })
    }

    /// ISO 9613-1:1993 attenuation `alpha` in **`dB/km`** at each of the 8 audible octave-band
    /// centres ([`EAR_BAND_CENTRES_HZ`]: `63 Hz … 8 000 Hz`).
    #[must_use]
    pub fn band_alpha_db_per_km(&self) -> [f64; EAR_BANDS] {
        self.band_alpha_db_per_m().map(|a| 1_000.0 * a)
    }

    /// Per-band linear air-absorption amplitude gains `10^(-alpha_b * r / 20)` across the 8
    /// audible octave bands (`63 Hz … 8 000 Hz`) at propagation distance `distance_m` metres
    /// (clamped below [`MIN_DISTANCE_M`] = `0.25 m`), dimensionless.
    #[must_use]
    pub fn band_air_absorption_gains(&self, distance_m: f64) -> [f64; EAR_BANDS] {
        let r = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
        self.band_alpha_db_per_m().map(|alpha| db_to_amplitude_gain(alpha * r))
    }

    /// Free-field point-source level relative to an unattenuated `r_0 = 1.0 m` reference at
    /// `distance_m` metres (clamped below [`MIN_DISTANCE_M`] = `0.25 m`) and `frequency_hz`, in
    /// decibels (`dB`):
    ///
    /// `L(r, f) = 20 * lg(r_0 / r) - alpha(f) * r`
    ///
    /// (`docs/research/audio.md` §6.2 `SA-1`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if `distance_m` is negative/non-finite or
    /// `frequency_hz` is out of range.
    pub fn free_field_level_db(&self, distance_m: f64, frequency_hz: f64) -> Result<f64, AudioError> {
        if !(distance_m.is_finite() && distance_m >= 0.0) {
            return Err(AudioError::InvalidAirMedium { field: "distance_m", value: distance_m });
        }
        let alpha = self.alpha_db_per_m(frequency_hz)?;
        let r = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
        Ok(20.0 * portable_log10(REFERENCE_DISTANCE_M / r) - alpha * r)
    }

    /// Control-arm diagnostic for `SA-1`: evaluates ISO 9613-1 with the nitrogen vibrational
    /// relaxation term omitted (`~ -19.8 %` error at `4 kHz`, `20 °C`, `70 % RH`), in `dB/m`.
    ///
    /// # Errors
    /// As [`Self::alpha_db_per_m`].
    pub fn alpha_without_nitrogen_db_per_m(&self, frequency_hz: f64) -> Result<f64, AudioError> {
        validate_air_frequency(frequency_hz)?;
        Ok(iso9613_alpha_inner(
            frequency_hz,
            self.temperature_c,
            self.relative_humidity_pct,
            self.pressure_kpa,
            false,
        ))
    }

    /// Control-arm diagnostic for `SA-1`: evaluates ISO 9613-1 when relative humidity in `%` is
    /// mistakenly passed as a `0 .. 1` fraction (`rh / 100`, `~ -69.4 %` error at `4 kHz`,
    /// `20 °C`, `70 % RH`), in `dB/m`.
    ///
    /// # Errors
    /// As [`Self::alpha_db_per_m`].
    pub fn alpha_with_rh_as_fraction_db_per_m(&self, frequency_hz: f64) -> Result<f64, AudioError> {
        validate_air_frequency(frequency_hz)?;
        Ok(iso9613_alpha_inner(
            frequency_hz,
            self.temperature_c,
            self.relative_humidity_pct * 0.01,
            self.pressure_kpa,
            true,
        ))
    }

    /// Control-arm diagnostic for `SA-1`: erroneous `1 / r` *amplitude* (`3.0103 dB` per
    /// doubling, i.e. `10 lg(r_0 / r) - alpha * r` confusing intensity with pressure), in `dB`.
    ///
    /// # Errors
    /// As [`Self::free_field_level_db`].
    pub fn intensity_law_control_level_db(
        &self,
        distance_m: f64,
        frequency_hz: f64,
    ) -> Result<f64, AudioError> {
        if !(distance_m.is_finite() && distance_m >= 0.0) {
            return Err(AudioError::InvalidAirMedium { field: "distance_m", value: distance_m });
        }
        let alpha = self.alpha_db_per_m(frequency_hz)?;
        let r = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
        Ok(10.0 * portable_log10(REFERENCE_DISTANCE_M / r) - alpha * r)
    }
}

impl Default for AirMedium {
    fn default() -> Self {
        Self::standard_20c_70rh()
    }
}

#[inline]
fn validate_air_frequency(frequency_hz: f64) -> Result<(), AudioError> {
    if !(frequency_hz.is_finite() && (0.0..=MAX_AIR_FREQUENCY_HZ).contains(&frequency_hz)) {
        return Err(AudioError::InvalidAirMedium { field: "frequency_hz", value: frequency_hz });
    }
    Ok(())
}

/// ISO 9613-1:1993 Eqs. (3)–(5) evaluated in portable `f64` arithmetic (`+ - * / sqrt` and
/// [`cav_core::portable::{ln, exp}`] only), returning attenuation in `dB/m`.
#[inline]
fn iso9613_alpha_inner(
    frequency_hz: f64,
    temperature_c: f64,
    rh_pct: f64,
    pressure_kpa: f64,
    include_nitrogen: bool,
) -> f64 {
    if frequency_hz == 0.0 {
        return 0.0;
    }
    let t_k = temperature_c + 273.15;
    let pr = pressure_kpa / STANDARD_PRESSURE_KPA;

    // Saturation vapour pressure exponent: C = -6.8346 * (T_01 / T)^1.261 + 4.6151.
    let t01_over_t_pow = portable::exp(1.261 * portable::ln(ISO_T01_K / t_k));
    let c_sat = -6.8346 * t01_over_t_pow + 4.6151;
    let ten_pow_c = portable::exp(c_sat * LN_10);

    // Molar concentration of water vapour h in per cent.
    let h = (rh_pct * ten_pow_c) / pr;

    // Oxygen and nitrogen vibrational relaxation frequencies (Hz).
    let fr_o = pr * (24.0 + (4.04e4 * h * (0.02 + h)) / (0.391 + h));
    let t_ratio = t_k / ISO_T0_K;
    let sqrt_t_ratio = t_ratio.sqrt();
    let t_neg_third = portable::exp((-1.0 / 3.0) * portable::ln(t_ratio));
    let fr_n = (pr / sqrt_t_ratio) * (9.0 + 280.0 * h * portable::exp(-4.170 * (t_neg_third - 1.0)));

    let f2 = frequency_hz * frequency_hz;
    let oxy = (0.012_75 * portable::exp(-2_239.1 / t_k)) / (fr_o + f2 / fr_o);
    let nit =
        if include_nitrogen { (0.1068 * portable::exp(-3_352.0 / t_k)) / (fr_n + f2 / fr_n) } else { 0.0 };

    let inv_t_ratio = ISO_T0_K / t_k;
    let t_neg_2_5 = (inv_t_ratio * inv_t_ratio) / sqrt_t_ratio;
    let classical_rot = (1.84e-11 / pr) * sqrt_t_ratio;
    8.686 * f2 * (classical_rot + t_neg_2_5 * (oxy + nit))
}
