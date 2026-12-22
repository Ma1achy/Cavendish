//! Physical sound sources (`docs/research/audio.md` §4.1, §4.4, §8).
//!
//! One [`SoundSource`] feeds both consumers described in the research note:
//! 1. **Perceptual audio (`20 Hz … 20 kHz`)**: 8 standard octave bands (`63 Hz … 8 kHz`) carrying
//!    radiated acoustic power in watts (`W`), driving a pure sample-indexed [`Generator`] whose
//!    mean-square waveform power equals [`SoundSource::total_ear_power_watts`];
//! 2. **Physical world coupling (`0 … 50 Hz`)**: 9 infrasound octave bands (`0.125 Hz … 32 Hz`)
//!    carrying radiated power in watts (`0 W` for ordinary audible sources).

pub use cav_core::acoustics::{
    AcousticMediumState, GradientComponent, GradientLaw, INFRA_BAND_CENTRES_HZ, INFRA_BANDS,
    MonopoleGradient, MonopoleWave, PHYSICAL_COUPLING_CUTOFF_HZ, PressureNorm, SoundSpeedLaw,
};
use cav_core::cadence::keyed;
use cav_core::maths::{Pose, Vec3};
use cav_core::time::{Time, turns};
use cav_core::trig::sin_cos_turns;

use crate::{
    AIR_DENSITY_KG_M3, AudioError, MAX_SAMPLE_TABLE_LEN, MIN_DISTANCE_M, SAMPLE_RATE, SAMPLE_RATE_HZ,
    SOUND_SPEED_M_S,
    bands::EAR_CROSSOVERS_HZ,
    hrtf::{PortableComplex, portable_radix2_fft},
};

/// Number of audible octave power bands (`63 Hz … 8 000 Hz`).
pub const EAR_BANDS: usize = 8;

/// Nominal centre frequencies of the 8 audible octave bands, hertz (`docs/research/audio.md`
/// §4.1).
pub const EAR_BAND_CENTRES_HZ: [f64; EAR_BANDS] =
    [63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0];

/// Keyed SplitMix64 stream identifier reserved for [`Generator::WhiteNoise`] (`cav_core::cadence`).
pub const AUDIO_NOISE_STREAM: u64 = 31;

/// Keyed SplitMix64 stream identifier reserved for [`Generator::BandNoise`] (`cav_core::cadence`).
pub const BAND_NOISE_STREAM: u64 = 310;

/// Periodic wavetable length (power of two, `16 384` samples = `0.341333 s` at `48 kHz`) used by
/// [`Generator::BandNoise`] so every octave band's Parseval power matches [`SoundSource::ear_power_watts`]
/// while evaluating in O(1) per sample.
pub const BAND_NOISE_TABLE_LEN: usize = 16_384;

/// Lower edge of the lowest audible octave band (`63 Hz / sqrt(2)`), hertz.
pub const EAR_BAND_MIN_HZ: f64 = 44.547_727_214_752_49;

/// Upper edge of the highest audible octave band (`8 000 Hz * sqrt(2)`), hertz.
pub const EAR_BAND_MAX_HZ: f64 = 11_313.708_498_984_76;

/// Four-pi constant `4 * pi` for spherical radiation area `4 * pi * r^2`.
const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;

/// Control arm switch for [`SoundSource::sample_at_with_control`] (`SA-15a`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerNormControl {
    /// Physical RMS normalisation: `E[x^2]` per band equals `ear_power_watts[b]`.
    #[default]
    Rms,
    /// Paired failing control for `SA-15a`: treats peak sinusoid amplitude `sqrt(2) * rms` as RMS,
    /// producing `2x` acoustic energy (`+100 % > 1 %`).
    PeakInsteadOfRms,
}

/// Stable identifier of a [`SoundSource`]. Voices are always accumulated in strictly ascending
/// `SourceId` order so multi-threaded rendering is bit-for-bit deterministic (`SA-7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u64);

/// Where a [`SoundSource`] takes its world-frame [`Pose`] from (`docs/research/audio.md` §4.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceAttachment {
    /// Fixed at a world-frame pose (`x` east, `y` north, `z` up, metres).
    World(Pose),
    /// Attached to moving rigid/analytic body `id` from the scene.
    Body(u64),
    /// Attached to user or material emitter `id`.
    Emitter(u64),
}

impl Default for SourceAttachment {
    fn default() -> Self {
        Self::World(Pose::at(Vec3::ZERO))
    }
}

/// Angular radiation pattern of a [`SoundSource`] (`docs/research/audio.md` §4.1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Directivity {
    /// Isotropic point radiator (`gain = 1` in every direction).
    #[default]
    Monopole,
    /// Weighted dipole `(1 - weight) + weight * (axis · dir)` (`weight in [0, 1]`, `axis` in the
    /// source's local or world frame), matching the Steam Audio weighted-dipole parameterisation.
    Dipole {
        /// Dipole blend `weight in [0, 1]` (`0` = monopole, `1` = figure-of-eight cosine).
        weight: f64,
        /// Forward axis of maximum positive radiation (normalised on evaluation).
        axis: Vec3,
    },
    /// Unidirectional cardioid `0.5 * (1 + axis · dir)` (`weight = 0.5` weighted dipole).
    Cardioid {
        /// Forward axis of unit response (normalised on evaluation).
        axis: Vec3,
    },
}

impl Directivity {
    /// Directional amplitude factor along `direction_from_source` (world/local vector from source
    /// toward receiver; need not be pre-normalised), using only `+ - * / sqrt`. Dimensionless.
    #[must_use]
    pub fn amplitude_factor(self, direction_from_source: Vec3) -> f64 {
        match self {
            Self::Monopole => 1.0,
            Self::Dipole { weight, axis } => {
                let w = weight.clamp(0.0, 1.0);
                let a = axis.normalised();
                let d = direction_from_source.normalised();
                if a == Vec3::ZERO || d == Vec3::ZERO { 1.0 - w } else { (1.0 - w) + w * a.dot(d) }
            }
            Self::Cardioid { axis } => {
                let a = axis.normalised();
                let d = direction_from_source.normalised();
                if a == Vec3::ZERO || d == Vec3::ZERO { 0.5 } else { 0.5 * (1.0 + a.dot(d)) }
            }
        }
    }
}

/// Near-boundary pressure doubling law (`docs/research/audio.md` §4.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GainLaw {
    /// Source in free air: `p_rms(r) = sqrt(rho_0 * c * W / (4 * pi * r^2))`.
    #[default]
    FreeField,
    /// Source resting on a rigid ground plane: coherent image source doubles the pressure
    /// (`+6.0206 dB`, radiating into a hemisphere).
    GroundPlane,
}

/// One sinusoidal partial of [`Generator::MultiTone`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TonePartial {
    /// Partial frequency, hertz.
    pub frequency_hz: f64,
    /// Initial phase offset at sample `0`, in whole turns (`1` turn = `2 * pi` rad).
    pub phase_turns: f64,
    /// Non-negative relative power share of this partial (dimensionless).
    pub weight: f64,
}

/// Stateless waveform generator: a pure function of `(source_id, sample_index, sample_rate_hz)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Generator {
    /// Emits `0.0` at every sample.
    #[default]
    Silence,
    /// Emits one discrete impulse of amplitude `sqrt(total_ear_power_watts)` at `at_sample` and
    /// `0.0` at every other sample (`SA-7` latency probe and modal impact trigger).
    Impulse {
        /// Audio sample index at which the impulse fires.
        at_sample: i64,
    },
    /// Pure sinusoid at `frequency_hz` with initial `phase_turns`, normalised to RMS power
    /// `total_ear_power_watts` (peak amplitude `sqrt(2 * W)`).
    Tone {
        /// Tone frequency, hertz.
        frequency_hz: f64,
        /// Initial phase at sample `0`, turns.
        phase_turns: f64,
    },
    /// Bank of sinusoidal partials (modal impact or engine harmonic orders), normalised so the
    /// orthogonal partial powers sum to `total_ear_power_watts`.
    MultiTone {
        /// Harmonic or modal partials.
        partials: Vec<TonePartial>,
    },
    /// Keyed stateless white noise (`cav_core::cadence::keyed` on `(seed, stream, source_id,
    /// sample_index)`), uniform on `[-sqrt(3 * W), +sqrt(3 * W)]` with exact mean `0` and variance
    /// `total_ear_power_watts`.
    WhiteNoise {
        /// Deterministic scene/source seed.
        seed: u64,
    },
    /// Deterministic 8-octave-band-shaped broadband noise (`63 Hz … 8 kHz`) synthesised via
    /// [`portable_radix2_fft`] so every octave band's power matches `ear_power_watts` (`SA-15a`).
    BandNoise {
        /// Deterministic scene/source seed.
        seed: u64,
    },
    /// Composite tonal harmonic bank plus 8-octave-band-shaped broadband noise (used by fans &
    /// vents combining ASHRAE broadband specific sound power with blade-passing frequency tones,
    /// `SA-14`, `SA-15a`).
    TonePlusBandNoise {
        /// Harmonic or tonal partials sharing `total_ear_power_watts - sum(noise_power_watts)`.
        partials: Vec<TonePartial>,
        /// Broadband noise share per octave band (`63 Hz … 8 kHz`), watts.
        noise_power_watts: [f64; EAR_BANDS],
        /// Deterministic scene/source seed for the broadband noise table.
        seed: u64,
    },
    /// In-memory sample table (for CC0 sample hooks or pre-synthesised grains), normalised to
    /// mean-square power `total_ear_power_watts` over its active samples.
    Sample {
        /// Mono waveform samples.
        samples: Vec<f64>,
        /// Audio sample index at which playback starts.
        start_sample: i64,
        /// Whether playback wraps modulo `samples.len()` after the end of the buffer.
        looping: bool,
    },
}

/// Physical sound source shared between the perceptual renderer and the low-frequency world
/// coupling (`docs/research/audio.md` §4.1, §4.4).
#[derive(Clone, Debug, PartialEq)]
pub struct SoundSource {
    id: SourceId,
    attachment: SourceAttachment,
    ear_power_watts: [f64; EAR_BANDS],
    infra_power_watts: [f64; INFRA_BANDS],
    directivity: Directivity,
    gain_law: GainLaw,
    generator: Generator,
    sample_rms_norm: f64,
    band_noise_table: Vec<f64>,
}

impl SoundSource {
    /// Constructs and validates a physical [`SoundSource`].
    ///
    /// # Errors
    /// - [`AudioError::InvalidBandPower`] if any audible or infrasound band power is negative or
    ///   non-finite;
    /// - [`AudioError::SampleTableTooLong`] if `generator` is [`Generator::Sample`] with more than
    ///   [`MAX_SAMPLE_TABLE_LEN`] samples.
    pub fn try_new(
        id: SourceId,
        attachment: SourceAttachment,
        ear_power_watts: [f64; EAR_BANDS],
        infra_power_watts: [f64; INFRA_BANDS],
        directivity: Directivity,
        gain_law: GainLaw,
        generator: Generator,
    ) -> Result<Self, AudioError> {
        for (band, &watts) in ear_power_watts.iter().enumerate() {
            if !(watts.is_finite() && watts >= 0.0) {
                return Err(AudioError::InvalidBandPower { band, watts });
            }
        }
        for (band, &watts) in infra_power_watts.iter().enumerate() {
            if !(watts.is_finite() && watts >= 0.0) {
                return Err(AudioError::InvalidBandPower { band, watts });
            }
        }
        if let Generator::TonePlusBandNoise { partials, noise_power_watts, .. } = &generator {
            let mut total_ear = 0.0;
            let mut noise_total = 0.0;
            for (band, (&watts, &ear_w)) in noise_power_watts.iter().zip(ear_power_watts.iter()).enumerate() {
                let band_cap = ear_w + 1.0e-12 * ear_w;
                if !(watts.is_finite() && watts >= 0.0 && watts <= band_cap) {
                    return Err(AudioError::InvalidBandPower { band, watts });
                }
                total_ear += ear_w;
                noise_total += watts;
            }
            if noise_total > total_ear {
                return Err(AudioError::InvalidBandPower { band: 0, watts: noise_total });
            }
            let mut weight_sum = 0.0;
            for p in partials {
                if !(p.frequency_hz.is_finite() && p.frequency_hz > 0.0) {
                    return Err(AudioError::InvalidAirMedium {
                        field: "tone_partial_frequency_hz",
                        value: p.frequency_hz,
                    });
                }
                if !p.phase_turns.is_finite() {
                    return Err(AudioError::InvalidAirMedium {
                        field: "tone_partial_phase_turns",
                        value: p.phase_turns,
                    });
                }
                if !(p.weight.is_finite() && p.weight >= 0.0) {
                    return Err(AudioError::InvalidAirMedium {
                        field: "tone_partial_weight",
                        value: p.weight,
                    });
                }
                weight_sum += p.weight;
            }
            if total_ear - noise_total > 0.0 && (partials.is_empty() || weight_sum <= 0.0) {
                return Err(AudioError::InvalidAirMedium {
                    field: "tone_partial_weight_sum",
                    value: weight_sum,
                });
            }
        }
        let sample_rms_norm = match &generator {
            Generator::Sample { samples, .. } => {
                if samples.len() > MAX_SAMPLE_TABLE_LEN {
                    return Err(AudioError::SampleTableTooLong {
                        len: samples.len(),
                        max_len: MAX_SAMPLE_TABLE_LEN,
                    });
                }
                if samples.is_empty() {
                    0.0
                } else {
                    let mut sum_sq = 0.0;
                    for &s in samples {
                        sum_sq += s * s;
                    }
                    let mean_sq = sum_sq / (samples.len() as f64);
                    if mean_sq > 0.0 && mean_sq.is_finite() { 1.0 / mean_sq.sqrt() } else { 0.0 }
                }
            }
            _ => 1.0,
        };
        let band_noise_table = match &generator {
            Generator::BandNoise { seed } => build_band_noise_table(id, &ear_power_watts, *seed, &[]),
            Generator::TonePlusBandNoise { partials, noise_power_watts, seed } => {
                build_band_noise_table(id, noise_power_watts, *seed, partials)
            }
            _ => Vec::new(),
        };
        Ok(Self {
            id,
            attachment,
            ear_power_watts,
            infra_power_watts,
            directivity,
            gain_law,
            generator,
            sample_rms_norm,
            band_noise_table,
        })
    }

    /// Convenience constructor for an isotropic free-field sinusoidal source of total acoustic
    /// power `power_watts` placed in the octave band containing `frequency_hz`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidBandPower`] if `power_watts` is negative or non-finite.
    pub fn tone(
        id: SourceId,
        attachment: SourceAttachment,
        frequency_hz: f64,
        power_watts: f64,
    ) -> Result<Self, AudioError> {
        let mut bands = [0.0; EAR_BANDS];
        bands[Self::octave_band_for_hz(frequency_hz)] = power_watts;
        Self::try_new(
            id,
            attachment,
            bands,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Tone { frequency_hz, phase_turns: 0.0 },
        )
    }

    /// Convenience constructor for a keyed white-noise source with explicit 8-band audible power
    /// `ear_power_watts` (watts).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidBandPower`] if any band entry is negative or non-finite.
    pub fn white_noise(
        id: SourceId,
        attachment: SourceAttachment,
        ear_power_watts: [f64; EAR_BANDS],
        seed: u64,
    ) -> Result<Self, AudioError> {
        Self::try_new(
            id,
            attachment,
            ear_power_watts,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::WhiteNoise { seed },
        )
    }

    /// Convenience constructor for an 8-octave-band-shaped broadband noise source whose per-band
    /// generated power equals `ear_power_watts` (`SA-15a`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidBandPower`] if any band entry is negative or non-finite.
    pub fn band_noise(
        id: SourceId,
        attachment: SourceAttachment,
        ear_power_watts: [f64; EAR_BANDS],
        seed: u64,
    ) -> Result<Self, AudioError> {
        Self::try_new(
            id,
            attachment,
            ear_power_watts,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::BandNoise { seed },
        )
    }

    /// Convenience constructor for a deterministic impulse source at `at_sample` with total power
    /// `power_watts` (amplitude `sqrt(power_watts)` at `at_sample`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidBandPower`] if `power_watts` is negative or non-finite.
    pub fn impulse(
        id: SourceId,
        attachment: SourceAttachment,
        at_sample: i64,
        power_watts: f64,
    ) -> Result<Self, AudioError> {
        let per_band = power_watts / (EAR_BANDS as f64);
        Self::try_new(
            id,
            attachment,
            [per_band; EAR_BANDS],
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Impulse { at_sample },
        )
    }

    /// Physical rain-impact and splash [`SoundSource`] driven by the shared
    /// [`cav_core::rain::RainSource`] (`TASK-S21-39`, `docs/research/atmosphere.md` §7) over a
    /// horizontal collecting area `area_m2` (`m²`).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` when `rain.precipitation_mm_h <= 0.0`
    /// or `area_m2 <= 0.0`, and scales 8-octave acoustic power monotonically with the shared
    /// Marshall–Palmer drop-impact flux and `rain.ground_wetness`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidBandPower`] if `area_m2` is non-finite or produces invalid
    /// band power.
    pub fn from_rain_source(
        id: SourceId,
        attachment: SourceAttachment,
        rain: &cav_core::rain::RainSource,
        area_m2: f64,
        seed: u64,
    ) -> Result<Self, AudioError> {
        if !area_m2.is_finite() {
            return Err(AudioError::InvalidBandPower { band: 0, watts: area_m2 });
        }
        if !rain.is_raining() || area_m2 <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                [0.0; INFRA_BANDS],
                Directivity::Monopole,
                GainLaw::GroundPlane,
                Generator::Silence,
            );
        }
        let flux = rain.acoustic_ear_flux_w_m2();
        let ear_power = std::array::from_fn(|b| flux[b] * area_m2);
        Self::try_new(
            id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::GroundPlane,
            Generator::BandNoise { seed },
        )
    }

    /// Lower and upper frequency boundaries `(f_lo, f_hi)` (hertz) of audible octave band
    /// `band in 0 .. EAR_BANDS`.
    #[must_use]
    pub fn octave_band_bounds(band: usize) -> (f64, f64) {
        let f_lo = if band == 0 { EAR_BAND_MIN_HZ } else { EAR_CROSSOVERS_HZ[band - 1] };
        let f_hi = if band + 1 >= EAR_BANDS { EAR_BAND_MAX_HZ } else { EAR_CROSSOVERS_HZ[band] };
        (f_lo, f_hi)
    }

    /// Index `0 .. INFRA_BANDS` of the infrasound octave band (`0.125 Hz … 32 Hz`) containing
    /// `frequency_hz`.
    #[must_use]
    pub fn infra_band_for_hz(frequency_hz: f64) -> usize {
        for (idx, &center) in INFRA_BAND_CENTRES_HZ.iter().enumerate() {
            if idx + 1 == INFRA_BANDS || frequency_hz < center * std::f64::consts::SQRT_2 {
                return idx;
            }
        }
        INFRA_BANDS - 1
    }

    /// Index `0 .. EAR_BANDS` of the audible octave band containing `frequency_hz`, partitioned by
    /// the geometric midpoints [`EAR_CROSSOVERS_HZ`] (comparisons only, no `log2`).
    #[must_use]
    pub fn octave_band_for_hz(frequency_hz: f64) -> usize {
        for (idx, &edge) in EAR_CROSSOVERS_HZ.iter().enumerate() {
            if frequency_hz < edge {
                return idx;
            }
        }
        EAR_BANDS - 1
    }

    /// Source identifier.
    #[must_use]
    pub const fn id(&self) -> SourceId {
        self.id
    }

    /// Scene attachment (`World`, `Body` or `Emitter`).
    #[must_use]
    pub const fn attachment(&self) -> SourceAttachment {
        self.attachment
    }

    /// Audible acoustic power per octave band (`63 Hz … 8 kHz`), watts.
    #[must_use]
    pub const fn ear_power_watts(&self) -> &[f64; EAR_BANDS] {
        &self.ear_power_watts
    }

    /// Physical infrasound acoustic power per octave band (`0.125 Hz … 32 Hz`), watts.
    #[must_use]
    pub const fn infra_power_watts(&self) -> &[f64; INFRA_BANDS] {
        &self.infra_power_watts
    }

    /// Directivity pattern.
    #[must_use]
    pub const fn directivity(&self) -> Directivity {
        self.directivity
    }

    /// Free-field or ground-plane pressure law.
    #[must_use]
    pub const fn gain_law(&self) -> GainLaw {
        self.gain_law
    }

    /// Returns a copy of this source with updated [`Directivity`] and [`GainLaw`].
    #[must_use]
    pub const fn with_radiation(mut self, directivity: Directivity, gain_law: GainLaw) -> Self {
        self.directivity = directivity;
        self.gain_law = gain_law;
        self
    }

    /// Returns a copy of this source with validated infrasound band powers (`0.125 Hz … 32 Hz`),
    /// sharing one power definition with physical coupling (`TASK-S31-15`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidBandPower`] if any band is negative or non-finite.
    pub fn with_infra_power_watts(
        mut self,
        infra_power_watts: [f64; INFRA_BANDS],
    ) -> Result<Self, AudioError> {
        for (band, &watts) in infra_power_watts.iter().enumerate() {
            if !(watts.is_finite() && watts >= 0.0) {
                return Err(AudioError::InvalidBandPower { band, watts });
            }
        }
        self.infra_power_watts = infra_power_watts;
        Ok(self)
    }

    /// Underlying pure sample-indexed generator.
    #[must_use]
    pub const fn generator(&self) -> &Generator {
        &self.generator
    }

    /// Total audible radiated power across all 8 octave bands, watts (`sum` in fixed band order
    /// `0 .. EAR_BANDS`).
    #[must_use]
    pub fn total_ear_power_watts(&self) -> f64 {
        let mut sum = 0.0;
        for &w in &self.ear_power_watts {
            sum += w;
        }
        sum
    }

    /// Total physical infrasound radiated power across all 9 infrasound bands, watts.
    #[must_use]
    pub fn total_infra_power_watts(&self) -> f64 {
        let mut sum = 0.0;
        for &w in &self.infra_power_watts {
            sum += w;
        }
        sum
    }

    /// Whether the physical world-coupling consumer is active (`total_infra_power_watts > 0`;
    /// `docs/research/audio.md` §4.3, §4.4).
    #[must_use]
    pub fn has_physical_infrasound(&self) -> bool {
        self.total_infra_power_watts() > 0.0
    }

    /// Omnidirectional RMS acoustic pressure at `distance_m` metres (`clamped >= 0.25 m`) in
    /// standard air (`rho_0 = 1.204 kg/m³`, `c = 343.2 m/s`), pascals (`Pa`).
    ///
    /// For [`GainLaw::FreeField`], `p_rms = sqrt(rho_0 * c * W / (4 * pi * r^2))`; for
    /// [`GainLaw::GroundPlane`], the rigid ground image doubles `p_rms` (`+6.0206 dB`).
    #[must_use]
    pub fn free_field_rms_pressure_pa(&self, distance_m: f64) -> f64 {
        let w = self.total_ear_power_watts();
        if w <= 0.0 {
            return 0.0;
        }
        let r = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
        let p_free = ((AIR_DENSITY_KG_M3 * SOUND_SPEED_M_S * w) / (FOUR_PI * r * r)).sqrt();
        match self.gain_law {
            GainLaw::FreeField => p_free,
            GainLaw::GroundPlane => 2.0 * p_free,
        }
    }

    /// Acoustic intensity `I = p_rms^2 / (rho_0 * c)` in `W/m²` at `distance_m` metres in free
    /// field, so `4 * pi * r^2 * I` integrates back to [`Self::total_ear_power_watts`] (`G4`).
    #[must_use]
    pub fn free_field_intensity_w_m2(&self, distance_m: f64) -> f64 {
        let p = self.free_field_rms_pressure_pa(distance_m);
        (p * p) / (AIR_DENSITY_KG_M3 * SOUND_SPEED_M_S)
    }

    /// Physical infrasound [`MonopoleWave`]s derived from this single [`SoundSource`]'s
    /// `infra_power_watts`, sharing the one power budget `W` with the renderer (`docs/research/audio.md`
    /// §§4.1, 4.3, 4.4).
    #[must_use]
    pub fn physical_monopole_waves(
        &self,
        position: Vec3,
        medium: AcousticMediumState,
        norm: PressureNorm,
    ) -> Vec<MonopoleWave> {
        let mut out = Vec::new();
        let ground_plane = self.gain_law == GainLaw::GroundPlane;
        for (band, &watts) in self.infra_power_watts.iter().enumerate() {
            if !(watts > 0.0 && watts.is_finite()) {
                continue;
            }
            let (freq, phase_turns) = match &self.generator {
                Generator::Tone { frequency_hz, phase_turns }
                    if *frequency_hz > 0.0
                        && *frequency_hz <= PHYSICAL_COUPLING_CUTOFF_HZ
                        && Self::infra_band_for_hz(*frequency_hz) == band =>
                {
                    (*frequency_hz, *phase_turns)
                }
                _ => (INFRA_BAND_CENTRES_HZ[band], 0.0),
            };
            out.push(MonopoleWave::new(position, watts, freq).with_options(
                medium,
                norm,
                ground_plane,
                phase_turns,
            ));
        }
        out
    }

    /// Signed acoustic density perturbation `delta_rho = p / c^2` (`kg/m³`) at world-frame
    /// `point` and scene instant `time` produced by this source's infrasound band when placed at
    /// `source_pos`. Returns `0.0` when `infra_power_watts` is all zero.
    #[must_use]
    pub fn physical_delta_rho_kg_m3(
        &self,
        point: Vec3,
        source_pos: Vec3,
        time: Time,
        medium: AcousticMediumState,
    ) -> f64 {
        let mut sum = 0.0;
        for wave in self.physical_monopole_waves(source_pos, medium, PressureNorm::Rms) {
            sum += wave.delta_rho_at(point, time);
        }
        sum
    }

    /// Surface integral of free-field acoustic intensity `I = p_rms^2 / (rho_0 * c)` over a sphere
    /// of radius `distance_m` centred on the source (`SA-15b`, `G4`), using the source's own
    /// shared power (`ear` if `use_ear_power`, otherwise `infra`). For [`Directivity::Monopole`]
    /// with [`PressureNorm::Rms`] and [`GainLaw::FreeField`], this equals `W` to machine precision;
    /// [`PressureNorm::PeakAsRmsControl`] yields `2 * W`.
    #[must_use]
    pub fn sphere_intensity_integral_w(
        &self,
        distance_m: f64,
        medium: AcousticMediumState,
        norm: PressureNorm,
        use_ear_power: bool,
    ) -> f64 {
        let w = if use_ear_power { self.total_ear_power_watts() } else { self.total_infra_power_watts() };
        if !(w > 0.0 && w.is_finite()) {
            return 0.0;
        }
        let r = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
        let wave = MonopoleWave::new(Vec3::ZERO, w, 1.0).with_options(
            medium,
            norm,
            self.gain_law == GainLaw::GroundPlane,
            0.0,
        );
        let base_i = wave.intensity_w_m2(r);
        match self.directivity {
            Directivity::Monopole => FOUR_PI * r * r * base_i,
            Directivity::Dipole { .. } | Directivity::Cardioid { .. } => {
                // Azimuthally symmetric about `axis`; integrate 64-point midpoint in cos(theta) in [-1, 1].
                let axis = match self.directivity {
                    Directivity::Dipole { axis, .. } | Directivity::Cardioid { axis } => {
                        let a = axis.normalised();
                        if a == Vec3::ZERO { Vec3::Z } else { a }
                    }
                    Directivity::Monopole => Vec3::Z,
                };
                // Pick an orthonormal basis (u, v, axis) for sampling directions `cos_t * axis + sin_t * u`.
                let ref_v = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                let u = axis.cross(ref_v).normalised();
                let n = 64usize;
                let d_mu = 2.0 / (n as f64);
                let mut sum_d2 = 0.0;
                for i in 0..n {
                    let mu = -1.0 + ((i as f64) + 0.5) * d_mu;
                    let sin_t = (1.0 - mu * mu).max(0.0).sqrt();
                    let dir = axis * mu + u * sin_t;
                    let d = self.directivity.amplitude_factor(dir);
                    sum_d2 += d * d;
                }
                (2.0 * std::f64::consts::PI * r * r * base_i) * (sum_d2 * d_mu)
            }
        }
    }

    /// Evaluates the source's dry waveform at integer `sample_index` at `sample_rate_hz`, as a
    /// pure function of `(self, sample_index, sample_rate_hz)` using only `+ - * / sqrt`,
    /// [`cav_core::trig::sin_turns`] and [`cav_core::cadence::keyed`].
    ///
    /// Normalised so the time-averaged square `E[s[n]^2]` equals [`Self::total_ear_power_watts`].
    #[must_use]
    pub fn sample_at(&self, sample_index: i64, sample_rate_hz: u32) -> f64 {
        let w = self.total_ear_power_watts();
        if w <= 0.0 || sample_rate_hz == 0 {
            return 0.0;
        }
        match &self.generator {
            Generator::Silence => 0.0,
            Generator::Impulse { at_sample } => {
                if sample_index == *at_sample {
                    w.sqrt()
                } else {
                    0.0
                }
            }
            Generator::Tone { frequency_hz, phase_turns } => {
                let phase = *phase_turns + sample_phase_turns(*frequency_hz, sample_index, sample_rate_hz);
                (2.0 * w).sqrt() * cav_core::trig::sin_turns(phase)
            }
            Generator::MultiTone { partials } => eval_multi_tone(partials, w, sample_index, sample_rate_hz),
            Generator::WhiteNoise { seed } => {
                let word = keyed(*seed, AUDIO_NOISE_STREAM, self.id.0, sample_index as u64);
                let unit = ((word >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
                let signed = 2.0 * unit - 1.0;
                (3.0 * w).sqrt() * signed
            }
            Generator::BandNoise { .. } => {
                eval_band_noise_table(&self.band_noise_table, sample_index, sample_rate_hz)
            }
            Generator::TonePlusBandNoise { partials, noise_power_watts, .. } => {
                let mut noise_total = 0.0;
                for &nw in noise_power_watts {
                    noise_total += nw;
                }
                let tonal_w = if w > noise_total { w - noise_total } else { 0.0 };
                eval_band_noise_table(&self.band_noise_table, sample_index, sample_rate_hz)
                    + eval_multi_tone(partials, tonal_w, sample_index, sample_rate_hz)
            }
            Generator::Sample { samples, start_sample, looping } => {
                if samples.is_empty() || self.sample_rms_norm == 0.0 {
                    return 0.0;
                }
                let rel = sample_index - *start_sample;
                if rel < 0 {
                    return 0.0;
                }
                let idx = if *looping {
                    (rel.rem_euclid(samples.len() as i64)) as usize
                } else {
                    let Ok(u) = usize::try_from(rel) else {
                        return 0.0;
                    };
                    if u >= samples.len() {
                        return 0.0;
                    }
                    u
                };
                w.sqrt() * self.sample_rms_norm * samples[idx]
            }
        }
    }

    /// Evaluates the dry waveform at `sample_index` under `control` (`PowerNormControl::Rms`
    /// equals [`Self::sample_at`]; `PeakInsteadOfRms` scales by `sqrt(2)` as a `2x`-energy
    /// `SA-15a` failing control).
    #[must_use]
    pub fn sample_at_with_control(
        &self,
        sample_index: i64,
        sample_rate_hz: u32,
        control: PowerNormControl,
    ) -> f64 {
        let s = self.sample_at(sample_index, sample_rate_hz);
        match control {
            PowerNormControl::Rms => s,
            PowerNormControl::PeakInsteadOfRms => std::f64::consts::SQRT_2 * s,
        }
    }
}

/// Evaluates a bank of orthogonal sinusoidal partials normalised to `total_watts`.
fn eval_multi_tone(
    partials: &[TonePartial],
    total_watts: f64,
    sample_index: i64,
    sample_rate_hz: u32,
) -> f64 {
    if total_watts <= 0.0 || partials.is_empty() {
        return 0.0;
    }
    let mut weight_sum = 0.0;
    for p in partials {
        if p.weight > 0.0 && p.weight.is_finite() {
            weight_sum += p.weight;
        }
    }
    if weight_sum <= 0.0 {
        return 0.0;
    }
    let mut out = 0.0;
    for p in partials {
        if p.weight > 0.0 && p.weight.is_finite() {
            let p_watts = total_watts * (p.weight / weight_sum);
            let phase = p.phase_turns + sample_phase_turns(p.frequency_hz, sample_index, sample_rate_hz);
            out += (2.0 * p_watts).sqrt() * cav_core::trig::sin_turns(phase);
        }
    }
    out
}

/// Evaluates a `48 000 Hz` periodic band-noise wavetable at `sample_index`.
fn eval_band_noise_table(table: &[f64], sample_index: i64, sample_rate_hz: u32) -> f64 {
    if table.is_empty() {
        return 0.0;
    }
    if sample_rate_hz == SAMPLE_RATE_HZ {
        let idx = sample_index.rem_euclid(table.len() as i64) as usize;
        table[idx]
    } else {
        sample_periodic_cubic(table, sample_index, sample_rate_hz)
    }
}

/// Evaluates a periodic `48 000 Hz` wavetable at arbitrary `sample_rate_hz` using 4-point cubic
/// Lagrange interpolation and `+ - * /` only.
#[inline]
fn sample_periodic_cubic(table: &[f64], sample_index: i64, sample_rate_hz: u32) -> f64 {
    let n = table.len() as i64;
    let sr = i64::from(sample_rate_hz);
    let whole_seconds = sample_index.div_euclid(sr);
    let rem_samples = sample_index.rem_euclid(sr);
    let base = ((whole_seconds.rem_euclid(n) * i64::from(SAMPLE_RATE_HZ)).rem_euclid(n)) as f64;
    let rem = ((rem_samples as f64) * SAMPLE_RATE) / (sample_rate_hz as f64);
    let pos = base + rem;
    let i1_raw = pos.floor() as i64;
    let t = pos - (i1_raw as f64);
    let wrap = |idx: i64| -> f64 { table[idx.rem_euclid(n) as usize] };
    let y0 = wrap(i1_raw - 1);
    let y1 = wrap(i1_raw);
    let y2 = wrap(i1_raw + 1);
    let y3 = wrap(i1_raw + 2);
    let c0 = y1;
    let c1 = (-y0 / 3.0) - 0.5 * y1 + y2 - y3 / 6.0;
    let c2 = 0.5 * (y0 + y2) - y1;
    let c3 = (y3 - y0) / 6.0 + 0.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

/// Synthesises a deterministic `BAND_NOISE_TABLE_LEN`-sample `48 000 Hz` periodic wavetable whose
/// Parseval octave-band powers equal `ear_power_watts` across all `8` audible bands (`63 Hz … 8 kHz`),
/// optionally notching `±2` FFT bins around `notch_partials` so combined tone+noise spectra have
/// minimal cross-term leakage under Hann-windowed `SA-15a` analysis.
fn build_band_noise_table(
    id: SourceId,
    ear_power_watts: &[f64; EAR_BANDS],
    seed: u64,
    notch_partials: &[TonePartial],
) -> Vec<f64> {
    let mut total = 0.0;
    for &w in ear_power_watts {
        total += w;
    }
    if !(total > 0.0 && total.is_finite()) {
        return Vec::new();
    }
    let n = BAND_NOISE_TABLE_LEN;
    let nf = n as f64;
    let df = SAMPLE_RATE / nf;
    let mut spectrum = vec![PortableComplex::default(); n];

    for (band, &w_b) in ear_power_watts.iter().enumerate() {
        if w_b <= 0.0 {
            continue;
        }
        let (f_lo, f_hi) = SoundSource::octave_band_bounds(band);
        let mut k_start = None;
        let mut k_end = 0usize;
        for k in 1..(n / 2) {
            let f = (k as f64) * df;
            if f >= f_lo && f < f_hi {
                if k_start.is_none() {
                    k_start = Some(k);
                }
                k_end = k;
            }
        }
        let Some(k0) = k_start else {
            continue;
        };
        let is_notched = |k: usize| -> bool {
            for p in notch_partials {
                if p.weight > 0.0 && p.frequency_hz > 0.0 && p.frequency_hz.is_finite() {
                    let kp = ((p.frequency_hz / df) + 0.5) as usize;
                    if k.abs_diff(kp) <= 2 {
                        return true;
                    }
                }
            }
            false
        };
        let mut active_bins = 0usize;
        for k in k0..=k_end {
            if !is_notched(k) {
                active_bins += 1;
            }
        }
        let apply_notch = active_bins >= 2;
        let mut raw_sum_sq = 0.0;
        for (k, slot) in spectrum.iter_mut().enumerate().take(k_end + 1).skip(k0) {
            if apply_notch && is_notched(k) {
                continue;
            }
            let word_phase = keyed(seed, BAND_NOISE_STREAM, (id.0 << 8) | (band as u64), k as u64);
            let word_amp =
                keyed(seed ^ 0x9E37_79B9_7F4A_7C15, BAND_NOISE_STREAM, (id.0 << 8) | (band as u64), k as u64);
            let phase_turns = ((word_phase >> 11) as f64) / ((1u64 << 53) as f64);
            let amp_u = 0.5 + (((word_amp >> 11) as f64) / ((1u64 << 53) as f64));
            let (s, c) = sin_cos_turns(phase_turns);
            let re = amp_u * c;
            let im = amp_u * s;
            *slot = PortableComplex::new(re, im);
            raw_sum_sq += re * re + im * im;
        }
        if raw_sum_sq > 0.0 {
            let scale = (0.5 * w_b * nf * nf / raw_sum_sq).sqrt();
            for k in k0..=k_end {
                let scaled = PortableComplex::new(spectrum[k].re * scale, spectrum[k].im * scale);
                spectrum[k] = scaled;
                spectrum[n - k] = PortableComplex::new(scaled.re, -scaled.im);
            }
        }
    }

    portable_radix2_fft(&mut spectrum, true);
    spectrum.into_iter().map(|c| c.re).collect()
}

/// Measures the 8 audible octave-band powers (`63 Hz … 8 000 Hz`, watts / mean-square) of a
/// real waveform `samples` sampled at `sample_rate_hz` via [`portable_radix2_fft`] (`SA-15a`).
///
/// When `hann_window` is `true`, applies an energy-normalised raised-cosine Hann window across
/// `samples` before zero-padding to a power-of-two FFT length (`N_fft >= 32 768` for `>= 1.5 Hz`
/// bin resolution), suppressing out-of-band spectral leakage for steady non-integer-cycle tones.
/// When `hann_window` is `false`, uses unwindowed Parseval energy over `samples.len()` (exact for
/// periodic wavetables and finite-length transients).
#[must_use]
pub fn measure_octave_band_powers(
    samples: &[f64],
    sample_rate_hz: u32,
    hann_window: bool,
) -> [f64; EAR_BANDS] {
    if samples.is_empty() || sample_rate_hz == 0 {
        return [0.0; EAR_BANDS];
    }
    let len = samples.len();
    let fft_len = if hann_window { len.next_power_of_two().max(32_768) } else { len.next_power_of_two() };
    let mut buf = vec![PortableComplex::default(); fft_len];
    let norm_denom = if hann_window {
        let mut w_sq_sum = 0.0;
        let inv_len = 1.0 / (len as f64);
        for (i, &x) in samples.iter().enumerate() {
            let (_, cos_v) = sin_cos_turns((i as f64) * inv_len);
            let w = 0.5 * (1.0 - cos_v);
            w_sq_sum += w * w;
            buf[i] = PortableComplex::new(x * w, 0.0);
        }
        if w_sq_sum > 0.0 { w_sq_sum * (fft_len as f64) } else { 1.0 }
    } else {
        for (i, &x) in samples.iter().enumerate() {
            buf[i] = PortableComplex::new(x, 0.0);
        }
        (len as f64) * (fft_len as f64)
    };

    portable_radix2_fft(&mut buf, false);
    let df = f64::from(sample_rate_hz) / (fft_len as f64);
    let mut band_powers = [0.0; EAR_BANDS];
    let half = fft_len / 2;
    for (k, c) in buf.iter().enumerate().take(half).skip(1) {
        let freq = (k as f64) * df;
        if freq < EAR_BAND_MIN_HZ || freq >= EAR_BAND_MAX_HZ {
            continue;
        }
        let mag_sq = c.re * c.re + c.im * c.im;
        let power_k = (2.0 * mag_sq) / norm_denom;
        let band = SoundSource::octave_band_for_hz(freq);
        band_powers[band] += power_k;
    }
    band_powers
}

/// Phase `(frequency_hz * sample_index / sample_rate_hz)` reduced modulo whole turns without loss
/// of precision at large sample counts, using [`cav_core::time::turns`].
#[inline]
fn sample_phase_turns(frequency_hz: f64, sample_index: i64, sample_rate_hz: u32) -> f64 {
    let sr = i64::from(sample_rate_hz);
    let whole_seconds = sample_index.div_euclid(sr);
    let rem_samples = sample_index.rem_euclid(sr);
    let base_turns =
        if whole_seconds == 0 { 0.0 } else { turns(frequency_hz, Time::from_periods(whole_seconds, 1.0)) };
    let rem_turns = ((rem_samples as f64) * frequency_hz) / (sample_rate_hz as f64);
    base_turns + rem_turns
}
