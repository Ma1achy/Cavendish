//! Physical sound sources (`docs/research/audio.md` §4.1, §4.4, §8).
//!
//! One [`SoundSource`] feeds both consumers described in the research note:
//! 1. **Perceptual audio (`20 Hz … 20 kHz`)**: 8 standard octave bands (`63 Hz … 8 kHz`) carrying
//!    radiated acoustic power in watts (`W`), driving a pure sample-indexed [`Generator`] whose
//!    mean-square waveform power equals [`SoundSource::total_ear_power_watts`];
//! 2. **Physical world coupling (`0 … 50 Hz`)**: 9 infrasound octave bands (`0.125 Hz … 32 Hz`)
//!    carrying radiated power in watts (`0 W` for ordinary audible sources).

use cav_core::cadence::keyed;
use cav_core::maths::{Pose, Vec3};
use cav_core::time::{Time, turns};

use crate::{
    AIR_DENSITY_KG_M3, AudioError, MAX_SAMPLE_TABLE_LEN, MIN_DISTANCE_M, SOUND_SPEED_M_S,
    bands::EAR_CROSSOVERS_HZ,
};

/// Number of audible octave power bands (`63 Hz … 8 000 Hz`).
pub const EAR_BANDS: usize = 8;

/// Nominal centre frequencies of the 8 audible octave bands, hertz (`docs/research/audio.md`
/// §4.1).
pub const EAR_BAND_CENTRES_HZ: [f64; EAR_BANDS] =
    [63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0];

/// Number of physical infrasound octave power bands (`0.125 Hz … 32 Hz`).
pub const INFRA_BANDS: usize = 9;

/// Nominal centre frequencies of the 9 infrasound octave bands, hertz (`docs/research/audio.md`
/// §4.1).
pub const INFRA_BAND_CENTRES_HZ: [f64; INFRA_BANDS] = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

/// Keyed SplitMix64 stream identifier reserved for [`Generator::WhiteNoise`] (`cav_core::cadence`).
pub const AUDIO_NOISE_STREAM: u64 = 31;

/// Four-pi constant `4 * pi` for spherical radiation area `4 * pi * r^2`.
const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;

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
        Ok(Self {
            id,
            attachment,
            ear_power_watts,
            infra_power_watts,
            directivity,
            gain_law,
            generator,
            sample_rms_norm,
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
            Generator::WhiteNoise { seed },
        )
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
            Generator::MultiTone { partials } => {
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
                        let p_watts = w * (p.weight / weight_sum);
                        let phase =
                            p.phase_turns + sample_phase_turns(p.frequency_hz, sample_index, sample_rate_hz);
                        out += (2.0 * p_watts).sqrt() * cav_core::trig::sin_turns(phase);
                    }
                }
                out
            }
            Generator::WhiteNoise { seed } => {
                let word = keyed(*seed, AUDIO_NOISE_STREAM, self.id.0, sample_index as u64);
                let unit = ((word >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
                let signed = 2.0 * unit - 1.0;
                (3.0 * w).sqrt() * signed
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
