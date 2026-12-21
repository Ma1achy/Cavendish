//! Non-physical data sonification (`TASK-S31-12`, `docs/research/audio.md` §§6.2 `SA-19`, 7):
//!
//! 1. **Audification by time compression `s` ([`Audifier`]):** plays a sampled reading series
//!    (e.g. a `0.5 Hz` tower phase/gravity series) `s` times faster on the `48 000 Hz` audio clock,
//!    lifting sub-hertz lines at `f0` to `s * f0` within one FFT bin (`SA-19`), with deterministic
//!    DC removal, peak normalisation, smooth raised-cosine edge fades, and `16`-tap Kaiser-sinc or
//!    `4`-point cubic interpolation.
//! 2. **Discrete event earcons ([`EarconSynth`], [`EarconKind`]):** deterministic, bounded,
//!    click-free (`>= 5 ms` raised-cosine attack, `>= 10 ms` release) cues for shot cadence, lock
//!    acquisition, threshold crossing, warning, and reading updates with distinct spectral peaks
//!    and exact sample-offset timing.
//! 3. **Dedicated isolated bus ([`SonificationBus`]):** renders onto its own stereo buffer via
//!    [`BlockRing`] (`128`-frame internal quantum) with optional equal-power tower panning and NO
//!    HRTF, NO propagation delay/reverb, and NO physical world coupling, surfacing an explicit
//!    `"sonification"` badge whenever active and exact `0.0` silence when disabled.
//!
//! All arithmetic uses only `+`, `-`, `*`, `/`, `sqrt`, [`cav_core::trig`], [`crate::bessel_i0`],
//! [`crate::portable_sinc`], and integer operations so native and WebAssembly builds produce
//! identical bits.

use cav_core::trig::{cos_turns, sin_cos_turns, sin_turns};

use crate::{
    AudioError, BLOCK_LEN, MAX_OFFLINE_FRAMES, MAX_SAMPLE_TABLE_LEN, SAMPLE_RATE_HZ, StereoFrame, bessel_i0,
    portable_floor_i64, portable_sinc, ring::BlockRing,
};

/// Maximum number of scalar readings accepted by [`Audifier::try_new`] (`A34`, matching
/// [`MAX_SAMPLE_TABLE_LEN`]).
pub const MAX_AUDIFICATION_READINGS: usize = MAX_SAMPLE_TABLE_LEN;

/// Maximum permitted time-compression factor `s` for [`Audifier`] (`A34`).
pub const MAX_AUDIFICATION_COMPRESSION: f64 = 100_000.0;

/// Default time-compression factor `s` (`docs/research/audio.md` §7: `200 .. 2 000`).
pub const DEFAULT_AUDIFICATION_COMPRESSION: f64 = 1_000.0;

/// Default input reading sample rate, hertz (`0.5 Hz`, `docs/research/audio.md` §7).
pub const DEFAULT_READING_SAMPLE_RATE_HZ: f64 = 0.5;

/// Maximum queued discrete earcon events held simultaneously by [`EarconSynth`] (`A34`).
pub const MAX_EARCON_EVENTS: usize = 4_096;

/// Minimum click-free earcon attack duration, milliseconds (`5 ms` = `240` samples at `48 kHz`).
pub const MIN_EARCON_ATTACK_MS: u32 = 5;

/// Minimum click-free earcon release duration, milliseconds (`10 ms` = `480` samples at `48 kHz`).
pub const MIN_EARCON_RELEASE_MS: u32 = 10;

/// Fixed tone frequency emitted by [`SonificationControl::UniformToneControl`], hertz.
pub const UNIFORM_TONE_CONTROL_HZ: f64 = 440.0;

/// Kaiser shape parameter `beta` for [`AudificationInterpolation::Sinc16`].
const SINC16_KAISER_BETA: f64 = 6.0;

/// Half-width of the 16-tap sinc kernel (`k in -7 ..= 8`).
const SINC16_HALF_WIDTH: f64 = 8.0;

/// Control-arm switch for `SA-19` verification and paired failure tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SonificationControl {
    /// Production sonification: time-compressed audification + ramped earcons on an isolated bus
    /// with an explicit `"sonification"` badge.
    #[default]
    Normal,
    /// Paired failing control (a) for `SA-19`: ignores input readings and compression `s`, emitting
    /// a fixed `440 Hz` uniform tone instead of tracking `s * f0`.
    UniformToneControl,
    /// Paired failing control (b) for isolation/badge verification: suppresses the `"sonification"`
    /// badge and permits mixing into the physical world audio buffer.
    MixedIntoWorldWithoutBadgeControl,
}

/// Resampling kernel used by [`Audifier`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudificationInterpolation {
    /// 4-point cubic Lagrange interpolation.
    Cubic,
    /// 16-tap Kaiser-windowed sinc (`beta = 6.0`) via [`crate::portable_sinc`] and
    /// [`crate::bessel_i0`].
    #[default]
    Sinc16,
}

/// Configuration for time-compressed audification of a scalar reading series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudificationConfig {
    /// Sample rate of the input reading series, hertz (`> 0.0`, e.g. `0.5 Hz`).
    pub reading_sample_rate_hz: f64,
    /// Target audio output sample rate, hertz (`> 0`, default `48 000 Hz`).
    pub audio_sample_rate_hz: u32,
    /// Time-compression speedup factor `s` (`0.0 < s <= MAX_AUDIFICATION_COMPRESSION`).
    pub compression: f64,
    /// Subtract the arithmetic mean of the reading series before scaling (`true` by default).
    pub remove_dc: bool,
    /// Scale non-flat readings so peak magnitude equals `1.0` prior to `gain` (`true` by default).
    pub normalise_peak: bool,
    /// Linear output amplitude scale in `[0.0, 1.0]` (default `0.5`).
    pub gain: f64,
    /// Raised-cosine fade-in / fade-out length at buffer edges, audio samples (`1 440` = `30 ms`
    /// at `48 kHz`).
    pub edge_ramp_samples: usize,
    /// Resampling kernel (`Sinc16` default, or `Cubic`).
    pub interpolation: AudificationInterpolation,
    /// Whether playback wraps modulo the audified series length (`false` by default).
    pub looping: bool,
}

impl Default for AudificationConfig {
    fn default() -> Self {
        Self {
            reading_sample_rate_hz: DEFAULT_READING_SAMPLE_RATE_HZ,
            audio_sample_rate_hz: SAMPLE_RATE_HZ,
            compression: DEFAULT_AUDIFICATION_COMPRESSION,
            remove_dc: true,
            normalise_peak: true,
            gain: 0.5,
            edge_ramp_samples: 1_440,
            interpolation: AudificationInterpolation::Sinc16,
            looping: false,
        }
    }
}

impl AudificationConfig {
    /// Validates every parameter against finite numerical and memory bounds before allocation.
    ///
    /// # Errors
    /// Returns [`AudioError`] naming the offending parameter when any field is invalid.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.audio_sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz: self.audio_sample_rate_hz });
        }
        if !self.reading_sample_rate_hz.is_finite() || self.reading_sample_rate_hz <= 0.0 {
            return Err(AudioError::InvalidSonification {
                field: "reading_sample_rate_hz",
                value: self.reading_sample_rate_hz,
            });
        }
        if !self.compression.is_finite()
            || self.compression <= 0.0
            || self.compression > MAX_AUDIFICATION_COMPRESSION
        {
            return Err(AudioError::InvalidSonification { field: "compression", value: self.compression });
        }
        if !self.gain.is_finite() || !(0.0..=1.0).contains(&self.gain) {
            return Err(AudioError::InvalidSonification { field: "gain", value: self.gain });
        }
        Ok(())
    }
}

/// Deterministic time-compressed audifier for a sampled tower/instrument reading line (`SA-19`).
#[derive(Clone, Debug, PartialEq)]
pub struct Audifier {
    config: AudificationConfig,
    samples: Vec<f64>,
    output_len: usize,
    inv_i0_beta: f64,
}

impl Audifier {
    /// Builds an [`Audifier`] from `readings` (`<= MAX_AUDIFICATION_READINGS`) and `config`.
    ///
    /// # Errors
    /// Returns [`AudioError::SampleTableTooLong`] if `readings.len() > MAX_AUDIFICATION_READINGS`,
    /// [`AudioError::TooManyFrames`] if the compressed audio duration exceeds
    /// [`MAX_OFFLINE_FRAMES`], or [`AudioError::InvalidSonification`] if any reading or config
    /// field is non-finite or out of domain.
    pub fn try_new(readings: &[f64], config: AudificationConfig) -> Result<Self, AudioError> {
        config.validate()?;
        if readings.len() > MAX_AUDIFICATION_READINGS {
            return Err(AudioError::SampleTableTooLong {
                len: readings.len(),
                max_len: MAX_AUDIFICATION_READINGS,
            });
        }
        for &v in readings {
            if !v.is_finite() {
                return Err(AudioError::InvalidSonification { field: "readings", value: v });
            }
        }

        if readings.len() < 2 {
            return Ok(Self {
                config,
                samples: readings.to_vec(),
                output_len: 0,
                inv_i0_beta: 1.0 / bessel_i0(SINC16_KAISER_BETA),
            });
        }

        let step =
            config.compression * config.reading_sample_rate_hz / f64::from(config.audio_sample_rate_hz);
        if !step.is_finite() || step <= 0.0 {
            return Err(AudioError::InvalidSonification { field: "compression", value: config.compression });
        }
        let span = (readings.len() - 1) as f64;
        let raw_out_len = span / step;
        if !raw_out_len.is_finite() || raw_out_len < 0.0 || raw_out_len > (MAX_OFFLINE_FRAMES as f64) {
            return Err(AudioError::TooManyFrames {
                requested_frames: MAX_OFFLINE_FRAMES.saturating_add(1),
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        let output_len = (portable_floor_i64(raw_out_len).max(0) as usize).saturating_add(1);
        if output_len > MAX_OFFLINE_FRAMES {
            return Err(AudioError::TooManyFrames {
                requested_frames: output_len,
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }

        // Divide before summing so uniform huge readings (e.g. `[f64::MAX, f64::MAX]`) never
        // overflow the accumulator to `f64::INFINITY` before dividing by `N`.
        let n_f = readings.len() as f64;
        let mean = if config.remove_dc {
            let mut sum = 0.0;
            for &v in readings {
                sum += v / n_f;
            }
            if !sum.is_finite() {
                return Err(AudioError::InvalidSonification { field: "readings", value: sum });
            }
            sum
        } else {
            0.0
        };

        let mut prepared = Vec::with_capacity(readings.len());
        let mut peak = 0.0_f64;
        for &v in readings {
            let centred = v - mean;
            if !centred.is_finite() {
                return Err(AudioError::InvalidSonification { field: "readings", value: centred });
            }
            let abs_c = centred.abs();
            if abs_c > peak {
                peak = abs_c;
            }
            prepared.push(centred);
        }
        if !peak.is_finite() {
            return Err(AudioError::InvalidSonification { field: "readings", value: peak });
        }

        // Ignore sub-1e-15 residuals so floating-point cancellation noise on flat constant readings
        // is never amplified to full scale.
        if config.normalise_peak && peak > 1.0e-15 {
            let inv_peak = 1.0 / peak;
            for sample in &mut prepared {
                *sample *= inv_peak;
            }
        } else {
            for sample in &mut prepared {
                *sample = sample.clamp(-1.0, 1.0);
            }
        }

        Ok(Self { config, samples: prepared, output_len, inv_i0_beta: 1.0 / bessel_i0(SINC16_KAISER_BETA) })
    }

    /// Reconstructs an [`Audifier`] from pre-centred, pre-normalised `samples` transferred over the
    /// worklet wire without re-running DC removal or peak normalisation.
    ///
    /// # Errors
    /// Returns [`AudioError`] if `config` or `samples` violate bounds or contain non-finite values.
    pub fn from_prepared(samples: Vec<f64>, config: AudificationConfig) -> Result<Self, AudioError> {
        config.validate()?;
        if samples.len() > MAX_AUDIFICATION_READINGS {
            return Err(AudioError::SampleTableTooLong {
                len: samples.len(),
                max_len: MAX_AUDIFICATION_READINGS,
            });
        }
        for &v in &samples {
            if !v.is_finite() {
                return Err(AudioError::InvalidSonification { field: "readings", value: v });
            }
        }
        if samples.len() < 2 {
            return Ok(Self {
                config,
                samples,
                output_len: 0,
                inv_i0_beta: 1.0 / bessel_i0(SINC16_KAISER_BETA),
            });
        }
        let step =
            config.compression * config.reading_sample_rate_hz / f64::from(config.audio_sample_rate_hz);
        if !step.is_finite() || step <= 0.0 {
            return Err(AudioError::InvalidSonification { field: "compression", value: config.compression });
        }
        let raw_out_len = ((samples.len() - 1) as f64) / step;
        if !raw_out_len.is_finite() || raw_out_len < 0.0 || raw_out_len > (MAX_OFFLINE_FRAMES as f64) {
            return Err(AudioError::TooManyFrames {
                requested_frames: MAX_OFFLINE_FRAMES.saturating_add(1),
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        let output_len = (portable_floor_i64(raw_out_len).max(0) as usize).saturating_add(1);
        if output_len > MAX_OFFLINE_FRAMES {
            return Err(AudioError::TooManyFrames {
                requested_frames: output_len,
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        Ok(Self { config, samples, output_len, inv_i0_beta: 1.0 / bessel_i0(SINC16_KAISER_BETA) })
    }

    /// Prepared DC-removed/normalised input buffer (used for lossless wire transfer).
    #[must_use]
    pub fn prepared_samples(&self) -> &[f64] {
        &self.samples
    }

    /// Validated audification configuration.
    #[must_use]
    pub const fn config(&self) -> &AudificationConfig {
        &self.config
    }

    /// Total finite output audio length at `audio_sample_rate_hz`, samples.
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.output_len
    }

    /// Updates time-compression factor `s` (`0.0 < s <= MAX_AUDIFICATION_COMPRESSION`) and
    /// recomputes `output_len` without reallocating the prepared reading buffer.
    ///
    /// # Errors
    /// Returns [`AudioError`] if `compression` is out of range or makes `output_len` exceed
    /// [`MAX_OFFLINE_FRAMES`].
    pub fn set_compression(&mut self, compression: f64) -> Result<(), AudioError> {
        let mut next = self.config;
        next.compression = compression;
        next.validate()?;
        if self.samples.len() < 2 {
            self.config = next;
            self.output_len = 0;
            return Ok(());
        }
        let step = next.compression * next.reading_sample_rate_hz / f64::from(next.audio_sample_rate_hz);
        if !step.is_finite() || step <= 0.0 {
            return Err(AudioError::InvalidSonification { field: "compression", value: compression });
        }
        let raw_out_len = ((self.samples.len() - 1) as f64) / step;
        if !raw_out_len.is_finite() || raw_out_len < 0.0 || raw_out_len > (MAX_OFFLINE_FRAMES as f64) {
            return Err(AudioError::TooManyFrames {
                requested_frames: MAX_OFFLINE_FRAMES.saturating_add(1),
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        let output_len = (portable_floor_i64(raw_out_len).max(0) as usize).saturating_add(1);
        if output_len > MAX_OFFLINE_FRAMES {
            return Err(AudioError::TooManyFrames {
                requested_frames: output_len,
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        self.config = next;
        self.output_len = output_len;
        Ok(())
    }

    /// Updates output gain (`0.0 ..= 1.0`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSonification`] if `gain` is non-finite or outside `[0.0, 1.0]`.
    pub fn set_gain(&mut self, gain: f64) -> Result<(), AudioError> {
        if !gain.is_finite() || !(0.0..=1.0).contains(&gain) {
            return Err(AudioError::InvalidSonification { field: "gain", value: gain });
        }
        self.config.gain = gain;
        Ok(())
    }

    /// Evaluates one deterministic audified sample at `sample_index` under `control`.
    #[must_use]
    pub fn sample_at_with_control(&self, sample_index: u64, control: SonificationControl) -> f64 {
        if self.output_len == 0 {
            return 0.0;
        }
        if !self.config.looping && sample_index >= (self.output_len as u64) {
            return 0.0;
        }

        let n = if self.config.looping { sample_index % (self.output_len as u64) } else { sample_index };

        let env = self.edge_envelope(sample_index, n as usize);
        let raw = match control {
            SonificationControl::UniformToneControl => {
                let turns = ((sample_index as f64) * UNIFORM_TONE_CONTROL_HZ)
                    / f64::from(self.config.audio_sample_rate_hz);
                sin_turns(turns)
            }
            SonificationControl::Normal | SonificationControl::MixedIntoWorldWithoutBadgeControl => {
                let step = self.config.compression * self.config.reading_sample_rate_hz
                    / f64::from(self.config.audio_sample_rate_hz);
                let pos = (n as f64) * step;
                self.interpolate_at(pos)
            }
        };

        let out = raw * env * self.config.gain;
        if out.is_finite() { out.clamp(-1.0, 1.0) } else { 0.0 }
    }

    /// Evaluates one production audified sample at `sample_index`.
    #[must_use]
    pub fn sample_at(&self, sample_index: u64) -> f64 {
        self.sample_at_with_control(sample_index, SonificationControl::Normal)
    }

    /// Renders `out.len()` consecutive mono audified samples starting at `start_sample`.
    pub fn render_mono(&self, start_sample: u64, out: &mut [f64], control: SonificationControl) {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.sample_at_with_control(start_sample.saturating_add(i as u64), control);
        }
    }

    fn edge_envelope(&self, sample_index: u64, local_n: usize) -> f64 {
        if self.config.edge_ramp_samples == 0 || self.output_len < 2 {
            return 1.0;
        }
        let ramp = self.config.edge_ramp_samples.min(self.output_len / 2);
        if ramp == 0 {
            return 1.0;
        }
        if sample_index < (ramp as u64) {
            let u = (sample_index as f64) / (ramp as f64);
            return 0.5 - 0.5 * cos_turns(0.5 * u);
        }
        if !self.config.looping && local_n >= self.output_len - ramp {
            let rem = self.output_len - 1 - local_n;
            let u = (rem as f64) / (ramp as f64);
            return 0.5 - 0.5 * cos_turns(0.5 * u);
        }
        1.0
    }

    fn interpolate_at(&self, pos: f64) -> f64 {
        let len = self.samples.len();
        if len == 0 || !pos.is_finite() {
            return 0.0;
        }
        let last = (len - 1) as i64;
        let clamped_pos = pos.clamp(0.0, last as f64);
        let i0 = portable_floor_i64(clamped_pos);
        let fr = clamped_pos - (i0 as f64);
        let read_clamped = |idx: i64| -> f64 { self.samples[idx.clamp(0, last) as usize] };

        let value = match self.config.interpolation {
            AudificationInterpolation::Cubic => {
                let sm1 = read_clamped(i0 - 1);
                let s0 = read_clamped(i0);
                let s1 = read_clamped(i0 + 1);
                let s2 = read_clamped(i0 + 2);
                let c_m1 = -fr * (fr - 1.0) * (fr - 2.0) / 6.0;
                let c_0 = (fr + 1.0) * (fr - 1.0) * (fr - 2.0) / 2.0;
                let c_1 = -(fr + 1.0) * fr * (fr - 2.0) / 2.0;
                let c_2 = (fr + 1.0) * fr * (fr - 1.0) / 6.0;
                c_m1 * sm1 + c_0 * s0 + c_1 * s1 + c_2 * s2
            }
            AudificationInterpolation::Sinc16 => {
                let mut sum = 0.0;
                let mut w_sum = 0.0;
                let mut k = -7i64;
                while k <= 8 {
                    let x = (k as f64) - fr;
                    let ratio = x / SINC16_HALF_WIDTH;
                    let inside = 1.0 - ratio * ratio;
                    let arg = if inside > 0.0 { SINC16_KAISER_BETA * inside.sqrt() } else { 0.0 };
                    let w = bessel_i0(arg) * self.inv_i0_beta * portable_sinc(x);
                    sum += read_clamped(i0 + k) * w;
                    w_sum += w;
                    k += 1;
                }
                if w_sum.abs() > 1.0e-12 { sum / w_sum } else { sum }
            }
        };
        if value.is_finite() { value } else { 0.0 }
    }
}

/// Discrete event family for non-physical earcon cues (`TASK-S31-12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EarconKind {
    /// Measurement shot / cadence tick (`1 760 Hz` crisp harmonic pip).
    ShotTick,
    /// Signal / phase lock acquired (`659.25 Hz -> 987.77 Hz` ascending fifth chime).
    LockAcquired,
    /// Reading threshold exceedance (`1 244.51 Hz + 1 864.66 Hz` dual-tone chime).
    ThresholdCrossing,
    /// Stale/over-budget/fault warning (`330 Hz + 466.16 Hz` double pulse).
    Warning,
    /// Completed reading update (`523.25 Hz` soft pip).
    ReadingUpdate,
}

impl EarconKind {
    /// Every earcon variant in canonical order.
    pub const ALL: [Self; 5] =
        [Self::ShotTick, Self::LockAcquired, Self::ThresholdCrossing, Self::Warning, Self::ReadingUpdate];

    /// Lowercase identifier used in console commands and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ShotTick => "shot-tick",
            Self::LockAcquired => "lock-acquired",
            Self::ThresholdCrossing => "threshold-crossing",
            Self::Warning => "warning",
            Self::ReadingUpdate => "reading-update",
        }
    }

    /// Parses a console/CLI earcon name (case-insensitive).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        let w = word.trim();
        if w.eq_ignore_ascii_case("shot") || w.eq_ignore_ascii_case("shot-tick") {
            Some(Self::ShotTick)
        } else if w.eq_ignore_ascii_case("lock") || w.eq_ignore_ascii_case("lock-acquired") {
            Some(Self::LockAcquired)
        } else if w.eq_ignore_ascii_case("threshold") || w.eq_ignore_ascii_case("threshold-crossing") {
            Some(Self::ThresholdCrossing)
        } else if w.eq_ignore_ascii_case("warning") || w.eq_ignore_ascii_case("warn") {
            Some(Self::Warning)
        } else if w.eq_ignore_ascii_case("reading") || w.eq_ignore_ascii_case("reading-update") {
            Some(Self::ReadingUpdate)
        } else {
            None
        }
    }

    /// Dominant spectral peak frequency of this earcon family, hertz.
    #[must_use]
    pub const fn primary_frequency_hz(self) -> f64 {
        match self {
            Self::Warning => 330.0,
            Self::ReadingUpdate => 523.25,
            Self::LockAcquired => 987.77,
            Self::ThresholdCrossing => 1_244.51,
            Self::ShotTick => 1_760.0,
        }
    }

    /// Total synthesis duration of one event of this kind at `sample_rate_hz`, samples.
    #[must_use]
    pub const fn duration_samples(self, sample_rate_hz: u32) -> usize {
        let ms: u64 = match self {
            Self::ShotTick => 35,
            Self::ReadingUpdate => 60,
            Self::ThresholdCrossing => 80,
            Self::LockAcquired => 140,
            Self::Warning => 165,
        };
        ms_to_samples(ms, sample_rate_hz)
    }
}

/// Envelope shaping mode for [`EarconSynth`] (production vs un-ramped failing control).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EarconEnvelopeMode {
    /// Smooth raised-cosine attack (`>= 5 ms`) and release (`>= 10 ms`) envelopes (`SA-19`).
    #[default]
    RaisedCosine,
    /// Paired failing control: un-ramped rectangular `1.0` step gate producing click splatter.
    UnrampedStepControl,
}

/// One discrete earcon trigger anchored at an exact audio sample offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarconEvent {
    /// Earcon cue category.
    pub kind: EarconKind,
    /// Exact audio sample index at which onset begins.
    pub sample_offset: u64,
    /// Linear peak gain in `[0.0, 1.0]`.
    pub gain: f64,
    /// Equal-power stereo pan in `[-1.0, 1.0]` (`0.0` centre).
    pub pan: f64,
}

impl EarconEvent {
    /// Constructs a centre-panned [`EarconEvent`] at `sample_offset` with `gain = 0.7`.
    #[must_use]
    pub const fn new(kind: EarconKind, sample_offset: u64) -> Self {
        Self { kind, sample_offset, gain: 0.7, pan: 0.0 }
    }
}

/// Deterministic sample-accurate earcon synthesiser (`TASK-S31-12`).
#[derive(Clone, Debug)]
pub struct EarconSynth {
    sample_rate_hz: u32,
    events: Vec<EarconEvent>,
    envelope_mode: EarconEnvelopeMode,
}

impl EarconSynth {
    /// Creates an empty [`EarconSynth`] at [`SAMPLE_RATE_HZ`] (`48 000 Hz`).
    #[must_use]
    pub const fn new_48k() -> Self {
        Self {
            sample_rate_hz: SAMPLE_RATE_HZ,
            events: Vec::new(),
            envelope_mode: EarconEnvelopeMode::RaisedCosine,
        }
    }

    /// Creates an empty [`EarconSynth`] for `sample_rate_hz`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn try_new(sample_rate_hz: u32) -> Result<Self, AudioError> {
        if sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz });
        }
        Ok(Self { sample_rate_hz, events: Vec::new(), envelope_mode: EarconEnvelopeMode::RaisedCosine })
    }

    /// Creates an empty [`EarconSynth`] with its [`MAX_EARCON_EVENTS`] buffer pre-allocated so
    /// live audio callbacks never allocate when [`Self::trigger`] runs.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn with_preallocated_capacity(sample_rate_hz: u32) -> Result<Self, AudioError> {
        if sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz });
        }
        Ok(Self {
            sample_rate_hz,
            events: Vec::with_capacity(MAX_EARCON_EVENTS),
            envelope_mode: EarconEnvelopeMode::RaisedCosine,
        })
    }

    /// Ensures capacity for [`MAX_EARCON_EVENTS`] without shrinking, for real-time callback use.
    pub fn reserve_events(&mut self) {
        if self.events.capacity() < MAX_EARCON_EVENTS {
            self.events.reserve(MAX_EARCON_EVENTS - self.events.len());
        }
    }

    /// Configured audio sample rate, hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Active envelope mode (`RaisedCosine` or `UnrampedStepControl`).
    #[must_use]
    pub const fn envelope_mode(&self) -> EarconEnvelopeMode {
        self.envelope_mode
    }

    /// Selects the envelope mode (`RaisedCosine` production or `UnrampedStepControl` test control).
    pub fn set_envelope_mode(&mut self, mode: EarconEnvelopeMode) {
        self.envelope_mode = mode;
    }

    /// Number of queued/active earcon events.
    #[must_use]
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    /// Schedules one [`EarconEvent`] (`<= MAX_EARCON_EVENTS`).
    ///
    /// # Errors
    /// Returns [`AudioError::TooManyEarconEvents`] if already at [`MAX_EARCON_EVENTS`], or
    /// [`AudioError::InvalidSonification`] if `gain` or `pan` is invalid.
    pub fn trigger(&mut self, event: EarconEvent) -> Result<(), AudioError> {
        if self.events.len() >= MAX_EARCON_EVENTS {
            return Err(AudioError::TooManyEarconEvents {
                count: self.events.len().saturating_add(1),
                max: MAX_EARCON_EVENTS,
            });
        }
        if !event.gain.is_finite() || !(0.0..=1.0).contains(&event.gain) {
            return Err(AudioError::InvalidSonification { field: "earcon.gain", value: event.gain });
        }
        if !event.pan.is_finite() || !(-1.0..=1.0).contains(&event.pan) {
            return Err(AudioError::InvalidSonification { field: "earcon.pan", value: event.pan });
        }
        self.events.push(event);
        Ok(())
    }

    /// Removes all scheduled earcon events.
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Drops events whose waveform finished strictly before `sample_index`.
    pub fn prune_completed_before(&mut self, sample_index: u64) {
        let sr = self.sample_rate_hz;
        self.events.retain(|ev| {
            let end = ev.sample_offset.saturating_add(ev.kind.duration_samples(sr) as u64);
            end > sample_index
        });
    }

    /// Evaluates one deterministic stereo frame across all active earcon events at `sample_index`.
    #[must_use]
    pub fn sample_stereo_at(&self, sample_index: u64) -> StereoFrame {
        let mut left = 0.0;
        let mut right = 0.0;
        for ev in &self.events {
            let dur = ev.kind.duration_samples(self.sample_rate_hz) as u64;
            if sample_index < ev.sample_offset || sample_index >= ev.sample_offset.saturating_add(dur) {
                continue;
            }
            let k = (sample_index - ev.sample_offset) as usize;
            let mono = evaluate_earcon_sample(ev.kind, k, self.sample_rate_hz, self.envelope_mode) * ev.gain;
            let (lg, rg) = equal_power_pan_gains(ev.pan);
            left += mono * lg;
            right += mono * rg;
        }
        StereoFrame::new(left.clamp(-1.0, 1.0), right.clamp(-1.0, 1.0))
    }
}

impl Default for EarconSynth {
    fn default() -> Self {
        Self::new_48k()
    }
}

const fn ms_to_samples(ms: u64, sample_rate_hz: u32) -> usize {
    let n = (ms * (sample_rate_hz as u64)).div_ceil(1_000) as usize;
    if n == 0 { 1 } else { n }
}

fn raised_cosine_segment_env(
    local_idx: usize,
    total_samples: usize,
    attack_samples: usize,
    release_samples: usize,
    mode: EarconEnvelopeMode,
) -> f64 {
    if total_samples == 0 || local_idx >= total_samples {
        return 0.0;
    }
    if mode == EarconEnvelopeMode::UnrampedStepControl {
        return 1.0;
    }
    let atk = attack_samples.min(total_samples / 2).max(1);
    let rel = release_samples.min(total_samples - atk).max(1);
    if local_idx < atk {
        // Half-sample centred so onset at k = 0 is smooth yet strictly > 0.0.
        let u = ((local_idx as f64) + 0.5) / (atk as f64);
        0.5 - 0.5 * cos_turns(0.5 * u)
    } else if local_idx >= total_samples - rel {
        let rem = total_samples - 1 - local_idx;
        let u = ((rem as f64) + 0.5) / (rel as f64);
        0.5 - 0.5 * cos_turns(0.5 * u)
    } else {
        1.0
    }
}

fn evaluate_earcon_sample(kind: EarconKind, k: usize, sample_rate_hz: u32, mode: EarconEnvelopeMode) -> f64 {
    let sr = f64::from(sample_rate_hz);
    let t_s = ((k as f64) + 0.5) / sr;
    let min_atk = ms_to_samples(u64::from(MIN_EARCON_ATTACK_MS), sample_rate_hz);
    let min_rel = ms_to_samples(u64::from(MIN_EARCON_RELEASE_MS), sample_rate_hz);

    match kind {
        EarconKind::ShotTick => {
            let total = kind.duration_samples(sample_rate_hz);
            let atk = min_atk;
            let rel = ms_to_samples(25, sample_rate_hz).max(min_rel);
            let env = raised_cosine_segment_env(k, total, atk, rel, mode);
            let carrier = (sin_turns(1_760.0 * t_s) + 0.35 * sin_turns(3_520.0 * t_s)) / 1.35;
            (env * carrier).clamp(-1.0, 1.0)
        }
        EarconKind::ReadingUpdate => {
            let total = kind.duration_samples(sample_rate_hz);
            let atk = ms_to_samples(8, sample_rate_hz).max(min_atk);
            let rel = ms_to_samples(40, sample_rate_hz).max(min_rel);
            let env = raised_cosine_segment_env(k, total, atk, rel, mode);
            let carrier = sin_turns(523.25 * t_s);
            (env * carrier).clamp(-1.0, 1.0)
        }
        EarconKind::ThresholdCrossing => {
            let total = kind.duration_samples(sample_rate_hz);
            let atk = ms_to_samples(6, sample_rate_hz).max(min_atk);
            let rel = ms_to_samples(56, sample_rate_hz).max(min_rel);
            let env = raised_cosine_segment_env(k, total, atk, rel, mode);
            let carrier = (sin_turns(1_244.51 * t_s) + 0.45 * sin_turns(1_864.66 * t_s)) / 1.45;
            (env * carrier).clamp(-1.0, 1.0)
        }
        EarconKind::LockAcquired => {
            let note1_len = ms_to_samples(50, sample_rate_hz);
            let note2_len = ms_to_samples(90, sample_rate_hz);
            let atk = ms_to_samples(8, sample_rate_hz).max(min_atk);
            let rel = ms_to_samples(30, sample_rate_hz).max(min_rel);
            if k < note1_len {
                let env = raised_cosine_segment_env(k, note1_len, atk, rel, mode);
                (0.6 * env * sin_turns(659.25 * t_s)).clamp(-1.0, 1.0)
            } else {
                let k2 = k - note1_len;
                let t2_s = ((k2 as f64) + 0.5) / sr;
                let env = raised_cosine_segment_env(k2, note2_len, atk, rel, mode);
                (env * sin_turns(987.77 * t2_s)).clamp(-1.0, 1.0)
            }
        }
        EarconKind::Warning => {
            let pulse_len = ms_to_samples(75, sample_rate_hz);
            let gap_len = ms_to_samples(15, sample_rate_hz);
            let atk = ms_to_samples(8, sample_rate_hz).max(min_atk);
            let rel = ms_to_samples(42, sample_rate_hz).max(min_rel);
            let local = if k < pulse_len {
                k
            } else if k < pulse_len + gap_len {
                return 0.0;
            } else {
                k - (pulse_len + gap_len)
            };
            let env = raised_cosine_segment_env(local, pulse_len, atk, rel, mode);
            let carrier = (sin_turns(330.0 * t_s) + 0.6 * sin_turns(466.16 * t_s)) / 1.6;
            (env * carrier).clamp(-1.0, 1.0)
        }
    }
}

/// Equal-power stereo panning gains `(left, right)` for `pan in [-1.0, 1.0]` (`L^2 + R^2 = 1.0`).
#[inline]
#[must_use]
pub fn equal_power_pan_gains(pan: f64) -> (f64, f64) {
    let p = pan.clamp(-1.0, 1.0);
    // Angle theta = (p + 1) * pi / 4 => (p + 1) * 0.125 turns.
    let (sin_t, cos_t) = sin_cos_turns(0.125 * (p + 1.0));
    (cos_t, sin_t)
}

/// Runtime sonification settings held beside physical world audio (`TASK-S31-12`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonificationSettings {
    /// Master enable (`false` by default; `0` audio output when disabled).
    pub enabled: bool,
    /// Enable time-compressed audification of the attached reading series.
    pub audification_enabled: bool,
    /// Enable discrete event earcons.
    pub earcons_enabled: bool,
    /// Time-compression speedup factor `s` (default `1 000.0`).
    pub compression: f64,
    /// Dedicated sonification bus linear gain in `[0.0, 1.0]` (default `0.5`).
    pub gain: f64,
    /// Optional equal-power pan `[-1.0, 1.0]` by tower position (no HRTF).
    pub pan: f64,
}

impl Default for SonificationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            audification_enabled: true,
            earcons_enabled: true,
            compression: DEFAULT_AUDIFICATION_COMPRESSION,
            gain: 0.5,
            pan: 0.0,
        }
    }
}

impl SonificationSettings {
    /// Validates `compression`, `gain`, and `pan`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSonification`] if any field is out of range.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !self.compression.is_finite()
            || self.compression <= 0.0
            || self.compression > MAX_AUDIFICATION_COMPRESSION
        {
            return Err(AudioError::InvalidSonification { field: "compression", value: self.compression });
        }
        if !self.gain.is_finite() || !(0.0..=1.0).contains(&self.gain) {
            return Err(AudioError::InvalidSonification { field: "gain", value: self.gain });
        }
        if !self.pan.is_finite() || !(-1.0..=1.0).contains(&self.pan) {
            return Err(AudioError::InvalidSonification { field: "pan", value: self.pan });
        }
        Ok(())
    }

    /// Concise static badge when active (`None` when disabled).
    #[must_use]
    pub const fn badge(&self) -> Option<&'static str> {
        if !self.enabled {
            return None;
        }
        match (self.audification_enabled, self.earcons_enabled) {
            (true, false) => Some("sonification (audification)"),
            (false, true) => Some("sonification (earcons)"),
            (true, true) | (false, false) => Some("sonification"),
        }
    }

    /// Detailed status badge truthful to `has_audifier`, including compression factor `×s` only
    /// when an [`Audifier`] is actually attached and active, plus `"not physical"` notice.
    #[must_use]
    pub fn status_badge_with_audifier(&self, has_audifier: bool) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let s = self.compression;
        let aud_live = self.audification_enabled && has_audifier;
        let text = match (aud_live, self.earcons_enabled) {
            (true, false) => format!("sonification (time-compressed ×{s}, not physical)"),
            (false, true) => "sonification (earcons, not physical)".to_owned(),
            (true, true) => format!("sonification (time-compressed ×{s}, earcons, not physical)"),
            (false, false) => {
                if self.audification_enabled {
                    "sonification (no readings, not physical)".to_owned()
                } else {
                    "sonification (idle, not physical)".to_owned()
                }
            }
        };
        Some(text)
    }

    /// Compact painted badge (`<= 32` chars) for narrow status bars, truthful to `has_audifier`.
    #[must_use]
    pub fn compact_badge_with_audifier(&self, has_audifier: bool) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let s = self.compression;
        let aud_live = self.audification_enabled && has_audifier;
        let text = match (aud_live, self.earcons_enabled) {
            (true, false) => format!("sonify ×{s} · not phys"),
            (false, true) => "sonify earcons · not phys".to_owned(),
            (true, true) => format!("sonify ×{s}/ear · not phys"),
            (false, false) => {
                if self.audification_enabled {
                    "sonify no data · not phys".to_owned()
                } else {
                    "sonify idle · not phys".to_owned()
                }
            }
        };
        Some(text)
    }

    /// Detailed status badge assuming no attached audifier unless called through [`SonificationBus`].
    #[must_use]
    pub fn status_badge(&self) -> Option<String> {
        self.status_badge_with_audifier(false)
    }
}

/// Dedicated non-physical sonification audio bus (`TASK-S31-12`, `SA-19`).
///
/// Renders audification and discrete event earcons through a fixed `128`-frame [`BlockRing`] on
/// its own stereo output buffer, completely isolated from physical world audio (`AudioRenderer`,
/// HRTF, reverb, occlusion, and infrasound acoustic-gravity coupling).
#[derive(Clone, Debug)]
pub struct SonificationBus {
    sample_rate_hz: u32,
    settings: SonificationSettings,
    control: SonificationControl,
    audifier: Option<Audifier>,
    earcons: EarconSynth,
    ring: BlockRing,
}

impl Default for SonificationBus {
    fn default() -> Self {
        Self {
            sample_rate_hz: SAMPLE_RATE_HZ,
            settings: SonificationSettings::default(),
            control: SonificationControl::Normal,
            audifier: None,
            earcons: EarconSynth::new_48k(),
            ring: BlockRing::new(),
        }
    }
}

impl SonificationBus {
    /// Creates an inactive [`SonificationBus`] at `sample_rate_hz`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn try_new(sample_rate_hz: u32) -> Result<Self, AudioError> {
        let earcons = EarconSynth::try_new(sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            settings: SonificationSettings::default(),
            control: SonificationControl::Normal,
            audifier: None,
            earcons,
            ring: BlockRing::new(),
        })
    }

    /// Creates an inactive [`SonificationBus`] at `sample_rate_hz` with pre-allocated earcon
    /// capacity for real-time audio callback threads.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn try_new_preallocated(sample_rate_hz: u32) -> Result<Self, AudioError> {
        let earcons = EarconSynth::with_preallocated_capacity(sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            settings: SonificationSettings::default(),
            control: SonificationControl::Normal,
            audifier: None,
            earcons,
            ring: BlockRing::new(),
        })
    }

    /// Configured audio sample rate, hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Current bus settings.
    #[must_use]
    pub const fn settings(&self) -> SonificationSettings {
        self.settings
    }

    /// Updates bus settings (`compression`, `gain`, `pan`, enable flags) and propagates
    /// compression to any attached [`Audifier`].
    ///
    /// # Errors
    /// Returns [`AudioError`] if any setting is out of range.
    pub fn apply_settings(&mut self, settings: SonificationSettings) -> Result<(), AudioError> {
        settings.validate()?;
        if let Some(aud) = self.audifier.as_mut() {
            aud.set_compression(settings.compression)?;
        }
        self.settings = settings;
        Ok(())
    }

    /// Enables or disables the sonification bus. When disabled, [`Self::is_active`] is `false`,
    /// [`Self::badge`] returns `None`, and output is strictly `0.0`.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.settings.enabled = enabled;
    }

    /// Whether the master sonification switch is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.settings.enabled
    }

    /// Whether sonification is active (`enabled == true`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.settings.enabled
    }

    /// Active verification control mode (`Normal` in production).
    #[must_use]
    pub const fn control(&self) -> SonificationControl {
        self.control
    }

    /// Sets the `SA-19` verification control mode.
    pub fn set_control(&mut self, control: SonificationControl) {
        self.control = control;
    }

    /// Attaches or clears the audification reading buffer.
    pub fn set_audifier(&mut self, audifier: Option<Audifier>) {
        let _ = self.replace_audifier(audifier);
    }

    /// Replaces the audification reading buffer, returning the previously installed one so a
    /// real-time audio callback thread can return retired buffers to the UI thread without dropping.
    pub fn replace_audifier(&mut self, audifier: Option<Audifier>) -> Option<Audifier> {
        let prev = std::mem::replace(&mut self.audifier, audifier);
        if let Some(aud) = self.audifier.as_ref() {
            self.settings.compression = aud.config().compression;
        }
        prev
    }

    /// Borrowed reference to the attached [`Audifier`], if any.
    #[must_use]
    pub const fn audifier(&self) -> Option<&Audifier> {
        self.audifier.as_ref()
    }

    /// Borrowed reference to the [`EarconSynth`].
    #[must_use]
    pub const fn earcons(&self) -> &EarconSynth {
        &self.earcons
    }

    /// Mutable reference to the [`EarconSynth`].
    pub fn earcons_mut(&mut self) -> &mut EarconSynth {
        &mut self.earcons
    }

    /// Queues one discrete [`EarconEvent`] on the dedicated sonification bus.
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`EarconSynth::trigger`].
    pub fn trigger_earcon(&mut self, event: EarconEvent) -> Result<(), AudioError> {
        self.earcons.trigger(event)
    }

    /// Queues one discrete [`EarconKind`] immediately at this bus's current [`Self::next_block_sample`]
    /// cursor (for live audio callbacks that have already advanced past sample `0`).
    ///
    /// # Errors
    /// Propagates validation or capacity errors from [`EarconSynth::trigger`].
    pub fn trigger_earcon_now(&mut self, kind: EarconKind, gain: f64, pan: f64) -> Result<(), AudioError> {
        let event = EarconEvent { kind, sample_offset: self.ring.next_block_sample(), gain, pan };
        self.earcons.trigger(event)
    }

    /// Clears all queued earcons.
    pub fn clear_earcons(&mut self) {
        self.earcons.clear();
    }

    /// Drops earcon events whose waveform completed strictly before [`Self::next_block_sample`].
    pub fn prune_completed_earcons(&mut self) {
        let cursor = self.ring.next_block_sample();
        self.earcons.prune_completed_before(cursor);
    }

    /// Explicit static badge surfaced whenever sonification is active (`None` when disabled or
    /// suppressed by [`SonificationControl::MixedIntoWorldWithoutBadgeControl`]).
    #[must_use]
    pub const fn badge(&self) -> Option<&'static str> {
        if matches!(self.control, SonificationControl::MixedIntoWorldWithoutBadgeControl) {
            return None;
        }
        if !self.is_active() {
            return None;
        }
        let aud_live = self.settings.audification_enabled && self.audifier.is_some();
        let ear_live = self.settings.earcons_enabled;
        match (aud_live, ear_live) {
            (true, false) => Some("sonification (audification)"),
            (false, true) => Some("sonification (earcons)"),
            _ => Some("sonification"),
        }
    }

    /// Detailed badge string truthful to attached readings, including compression factor `×s` only
    /// when an [`Audifier`] is attached, plus `"not physical"` notice.
    #[must_use]
    pub fn status_badge(&self) -> Option<String> {
        if matches!(self.control, SonificationControl::MixedIntoWorldWithoutBadgeControl) {
            return None;
        }
        if !self.is_active() {
            return None;
        }
        self.settings.status_badge_with_audifier(self.audifier.is_some())
    }

    /// Compact status-bar painted badge (`<= 32` chars) preserving `×s` and `"not phys"`.
    #[must_use]
    pub fn compact_badge(&self) -> Option<String> {
        if matches!(self.control, SonificationControl::MixedIntoWorldWithoutBadgeControl) {
            return None;
        }
        if !self.is_active() {
            return None;
        }
        self.settings.compact_badge_with_audifier(self.audifier.is_some())
    }

    /// Resets the internal `128`-frame [`BlockRing`] back to sample `0` for deterministic replay.
    pub fn reset_clock(&mut self) {
        self.ring.reset();
    }

    /// Next internal `128`-sample DSP block start index on the [`BlockRing`].
    #[must_use]
    pub const fn next_block_sample(&self) -> u64 {
        self.ring.next_block_sample()
    }

    /// Renders `output.len()` stereo frames through the fixed `128`-sample [`BlockRing`] so
    /// arbitrary host callback chunk sizes (`1 … 1 500+`) yield bit-identical output.
    pub fn render_callback(&mut self, output: &mut [StereoFrame]) {
        let enabled = self.settings.enabled;
        let aud_on = self.settings.audification_enabled;
        let ear_on = self.settings.earcons_enabled;
        let bus_gain = self.settings.gain.clamp(0.0, 1.0);
        let (pan_l, pan_r) = equal_power_pan_gains(self.settings.pan);
        let control = self.control;
        let audifier = &self.audifier;
        let earcons = &self.earcons;

        self.ring.pull_callback(output, |block_start, block| {
            if !enabled {
                block.fill(StereoFrame::ZERO);
                return;
            }
            for (i, slot) in block.iter_mut().enumerate() {
                let sample_idx = block_start.saturating_add(i as u64);
                let mut frame = StereoFrame::ZERO;

                if aud_on && let Some(aud) = audifier.as_ref() {
                    let m = aud.sample_at_with_control(sample_idx, control);
                    frame.left += m * pan_l;
                    frame.right += m * pan_r;
                } else if aud_on && control == SonificationControl::UniformToneControl {
                    let turns =
                        ((sample_idx as f64) * UNIFORM_TONE_CONTROL_HZ) / f64::from(earcons.sample_rate_hz());
                    let m = 0.5 * sin_turns(turns);
                    frame.left += m * pan_l;
                    frame.right += m * pan_r;
                }

                if ear_on {
                    let ef = earcons.sample_stereo_at(sample_idx);
                    frame.left += ef.left;
                    frame.right += ef.right;
                }

                slot.left = (frame.left * bus_gain).clamp(-1.0, 1.0);
                slot.right = (frame.right * bus_gain).clamp(-1.0, 1.0);
            }
        });
    }

    /// Renders `total_frames` from sample `0` into a fresh dedicated stereo buffer without touching
    /// any physical world audio buffer.
    ///
    /// # Errors
    /// Returns [`AudioError::TooManyFrames`] if `total_frames > MAX_OFFLINE_FRAMES`.
    pub fn render_offline(&mut self, total_frames: usize) -> Result<Vec<StereoFrame>, AudioError> {
        if total_frames > MAX_OFFLINE_FRAMES {
            return Err(AudioError::TooManyFrames {
                requested_frames: total_frames,
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        self.reset_clock();
        let mut out = vec![StereoFrame::ZERO; total_frames];
        // Render directly in 128-frame blocks through the same BlockRing so offline matches
        // arbitrary callback chunks bit-for-bit, with exact SOFTWARE_LATENCY_SAMPLES offset.
        self.render_callback(&mut out);
        Ok(out)
    }

    /// Sums the dedicated `sonification` bus beside the `world` audio bus ONLY at the final DAC
    /// output stage, leaving `world` completely unmodified and never feeding sonification back into
    /// world acoustics or physics.
    pub fn mix_with_world_for_dac(
        world: &[StereoFrame],
        sonification: &[StereoFrame],
        out: &mut [StereoFrame],
    ) {
        let len = world.len().min(sonification.len()).min(out.len());
        for ((w, s), dst) in world[..len].iter().zip(sonification[..len].iter()).zip(out[..len].iter_mut()) {
            let l = w.left + s.left;
            let r = w.right + s.right;
            *dst = StereoFrame::new(
                if l.is_finite() { l.clamp(-1.0, 1.0) } else { 0.0 },
                if r.is_finite() { r.clamp(-1.0, 1.0) } else { 0.0 },
            );
        }
        out[len..].fill(StereoFrame::ZERO);
    }
}

/// FNV-1a 64-bit digest over a stereo frame slice (`f64` little-endian `left`, `right`).
#[must_use]
pub fn stereo_frames_fnv1a(frames: &[StereoFrame]) -> u64 {
    let mut bytes = Vec::with_capacity(frames.len() * 16);
    for f in frames {
        bytes.extend_from_slice(&f.left.to_le_bytes());
        bytes.extend_from_slice(&f.right.to_le_bytes());
    }
    crate::fnv1a_64(&bytes)
}

/// Helper verifying whether `block_size` chunks of `total_frames` produce bit-identical bytes.
#[must_use]
pub fn render_sonification_with_chunk_sizes(
    bus: &mut SonificationBus,
    total_frames: usize,
    chunk_sizes: &[usize],
) -> Vec<StereoFrame> {
    if chunk_sizes.is_empty() {
        return bus.render_offline(total_frames).unwrap_or_else(|_| vec![StereoFrame::ZERO; total_frames]);
    }
    bus.reset_clock();
    let mut out = vec![StereoFrame::ZERO; total_frames];
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < total_frames {
        let ask = chunk_sizes[idx % chunk_sizes.len()].max(1);
        let take = ask.min(total_frames - offset);
        bus.render_callback(&mut out[offset..offset + take]);
        offset += take;
        idx += 1;
    }
    out
}

// Keep `BLOCK_LEN` referenced in module scope for doc clarity & fixed quantum consistency.
const _: usize = BLOCK_LEN;
