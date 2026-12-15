//! Deterministic multi-source renderer, plain per-tick control snapshots, in-memory PCM/WAV byte
//! encoding and the `SA-7` byte-identity harness (`docs/research/audio.md` §3.4, §6.1, §6.2, §9.1).

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_core::cadence::keyed;
use cav_core::maths::{Pose, Vec3};

use crate::{
    AmbisonicBus, AmbisonicDecoder, AmbisonicOrder, AudioError, BLOCK_LEN, BLOCKS_PER_TICK, BandFilterKind,
    CONTROL_TICK_SAMPLES, ControlTick, DEFAULT_RAMP_SAMPLES, DEFAULT_SH_RIDGE_LAMBDA, DelayKind, DelayLine,
    EAR_BANDS, EarBands, FDN_LINES, FdnConfig, FdnReverb, HrirConvolver, HrtfInterpolation, HrtfSet,
    MAX_DELAY_SAMPLES, MAX_ECHO_TAPS, MAX_HRIR_TAPS, MAX_OFFLINE_FRAMES, MAX_SOURCES, OctaveShelfBank, Ramp,
    ReverbParams, SAMPLE_RATE_HZ, SoundSource, SourceId, StereoFrame, default_ambisonic_decoders,
    default_hrtf_set, fdn_ambisonic_direction, fnv1a_64, min_ramp_samples_for_rate,
    panning::{CENTRE_EAR_GAIN, HeadShadowShelf},
    portable_rint_i64,
    ring::BlockRing,
};

/// Binaural spectral spatialiser applied after per-ear fractional delay lines (`R1`–`R4`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BinauralSpatialiser {
    /// `R1` 3-band complementary [`HeadShadowShelf`] (`left_shelf_gains`, `right_shelf_gains`).
    #[default]
    HeadShadowShelf,
    /// Direct time-domain `48 000 Hz` HRIR FIR convolution in listener-frame direction
    /// `dir_listener` (`Nearest` or Kistler & Wightman `TimeAligned`; `TASK-S31-04`, `SA-5`).
    Hrtf {
        /// Unit direction from listener toward source in listener local frame `(right, fwd, up)`.
        dir_listener: Vec3,
        /// Nearest or time-aligned minimum-phase HRIR lookup.
        interpolation: HrtfInterpolation,
    },
    /// Spherical-harmonic ambisonic encode -> binaural decode of `order` at `dir_listener`
    /// (`SA-5b` direct-path control arm).
    AmbisonicDirect {
        /// Unit direction from listener toward source in listener local frame `(right, fwd, up)`.
        dir_listener: Vec3,
        /// Spherical-harmonic order (`Order1`, `Order2`, `Order3`).
        order: AmbisonicOrder,
    },
}

/// Sub-tick retarded-delay, distance-gain and 3-band head-shadow shelf targets for one
/// [`SoundSource`] during a `1 024`-sample [`ControlTick`] (`R1`, `TASK-S31-03`).
///
/// Delay and continuous `1 / r` trajectory gain are specified as `(value, d_value_per_sample)`
/// Hermite knots at the `9` internal `128`-sample [`BLOCK_LEN`] boundaries (`0, 128, …, 1 024`) of
/// the control tick so high-speed close Doppler passes track `sin(2 pi f t_e) / r(t_e)` with zero
/// ramp lag while keeping `TickSnapshot` pure plain data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinauralParams {
    /// Left-ear `(delay_samples, delay_rate_per_sample)` at the `9` block boundaries of a tick.
    pub left_delay_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Right-ear `(delay_samples, delay_rate_per_sample)` at the `9` block boundaries of a tick.
    pub right_delay_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Trajectory distance/directivity `(amplitude_gain, gain_rate_per_sample)` at the `9` block
    /// boundaries of a tick.
    pub distance_gain_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Left-ear 3-band head-shadow shelf linear amplitude targets `[dc, mid, high]` (smoothed by
    /// `>= 30 ms` [`Ramp`]s).
    pub left_shelf_gains: [f64; 3],
    /// Right-ear 3-band head-shadow shelf linear amplitude targets `[dc, mid, high]` (smoothed by
    /// `>= 30 ms` [`Ramp`]s).
    pub right_shelf_gains: [f64; 3],
    /// Active binaural spectral spatialiser (`HeadShadowShelf`, `Hrtf`, or `AmbisonicDirect`).
    pub spatialiser: BinauralSpatialiser,
    /// Linear diffuse-field send gain (`>= 0.0`, `0.0` default) fed into [`AudioRenderer`]'s
    /// listener-wide [`AmbisonicBus`] when configured (`R3` / `SA-7`).
    pub diffuse_send: f64,
}

/// Sub-tick retarded-delay, band-loss and spatialisation targets for one [`SoundSource`]'s
/// nearest-edge Fresnel diffraction path during a `1 024`-sample [`ControlTick`] (`R2`,
/// `TASK-S31-05`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffractionParams {
    /// Broadband linear diffraction amplitude gain (`occ_frac * dist_gain`, `>= 0`; smoothed by a
    /// `>= 30 ms` [`Ramp`]).
    pub gain: f64,
    /// Per-octave-band linear gains (`air(L_diff) * fresnel_gain(v_b)`, `63 Hz … 8 kHz`; smoothed
    /// per band).
    pub band_gains: [f64; EAR_BANDS],
    /// Left-ear `(delay_samples, delay_rate_per_sample)` at the `9` block boundaries of a tick
    /// (`tau_direct + delta / c + 0.5 * itd_edge`).
    pub left_delay_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Right-ear `(delay_samples, delay_rate_per_sample)` at the `9` block boundaries of a tick
    /// (`tau_direct + delta / c - 0.5 * itd_edge`).
    pub right_delay_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Left-ear 3-band head-shadow shelf targets `[dc, mid, high]` toward the diffraction edge.
    pub left_shelf_gains: [f64; 3],
    /// Right-ear 3-band head-shadow shelf targets `[dc, mid, high]` toward the diffraction edge.
    pub right_shelf_gains: [f64; 3],
    /// Active binaural spectral spatialiser toward the diffraction edge (`HeadShadowShelf`, `Hrtf`,
    /// or `AmbisonicDirect`).
    pub spatialiser: BinauralSpatialiser,
}

/// Sub-tick retarded-delay, image-source spreading, band reflection/air/Fresnel loss, and
/// per-tap binaural spatialisation targets for one early-reflection / echo tap during a
/// `1 024`-sample [`ControlTick`] (`R3`–`R4`, `TASK-S31-07`, `SA-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoTapParams {
    /// Deterministic reflector plane key for cross-tick slot stability (`SA-6`).
    pub tap_key: u64,
    /// Broadband linear distance/directivity amplitude scale (`>= 0`; smoothed by `>= 30 ms`
    /// [`Ramp`]).
    pub gain: f64,
    /// Per-octave-band reflection * air (* Fresnel when `is_diffracted`) linear amplitude gains
    /// (`63 Hz … 8 kHz`).
    pub band_gains: [f64; EAR_BANDS],
    /// Left-ear `(delay_samples, delay_rate_per_sample)` at the `9` block boundaries of a tick.
    pub left_delay_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Right-ear `(delay_samples, delay_rate_per_sample)` at the `9` block boundaries of a tick.
    pub right_delay_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Sub-tick `(amplitude_gain, gain_rate_per_sample)` Hermite knots at the `9` block
    /// boundaries.
    pub distance_gain_knots: [(f64, f64); BLOCKS_PER_TICK + 1],
    /// Left-ear 3-band head-shadow shelf targets `[dc, mid, high]` toward the tap.
    pub left_shelf_gains: [f64; 3],
    /// Right-ear 3-band head-shadow shelf targets `[dc, mid, high]` toward the tap.
    pub right_shelf_gains: [f64; 3],
    /// Active per-tap binaural spatialiser (`Hrtf`, `HeadShadowShelf`, or `AmbisonicDirect`).
    pub spatialiser: BinauralSpatialiser,
    /// World-frame unit direction from the listener toward the tap arrival direction.
    pub dir_world: Vec3,
    /// Nominal centre-of-tick propagation delay, seconds.
    pub delay_s: f64,
    /// Whether this tap arrived via a flagged `R4` edge-diffraction path.
    pub is_diffracted: bool,
}

/// Target DSP parameters for one [`SoundSource`] during a `1 024`-sample [`ControlTick`].
#[derive(Clone, Debug, PartialEq)]
pub struct SourceParams {
    /// Identifier of the target [`SoundSource`].
    pub id: SourceId,
    /// Broadband linear gain (`>= 0`, dimensionless; smoothed by a `>= 30 ms` [`Ramp`]).
    pub gain: f64,
    /// Per-octave-band linear gains (`63 Hz … 8 kHz`, dimensionless; smoothed per band).
    pub band_gains: [f64; EAR_BANDS],
    /// Target propagation delay in samples (`0 ..= max_delay_samples`; interpolated across the
    /// `1 024`-sample control tick when `binaural` is `None`).
    pub delay_samples: f64,
    /// Equal-power stereo pan in `[-1.0, 1.0]` (`-1.0` hard left, `0.0` centre, `+1.0` hard right;
    /// smoothed by a `>= 30 ms` [`Ramp`] and evaluated via [`cav_core::trig::sin_cos_turns`] when
    /// `binaural` is `None`).
    pub pan: f64,
    /// Fractional delay-line interpolation rule (`Cubic` or `Sinc16`).
    pub delay_kind: DelayKind,
    /// Optional `R1` binaural Woodworth-ITD + head-shadow shelf + sub-tick Doppler knots (`None`
    /// selects scalar `delay_samples` and equal-power `pan`).
    pub binaural: Option<BinauralParams>,
    /// Optional `R2` nearest-edge Fresnel diffraction path delayed by `delta / c` (`None` when
    /// unoccluded or when in `R1`).
    pub diffraction: Option<DiffractionParams>,
    /// Optional `R3`–`R4` discrete early-reflection / echo taps from the 256-ray fan (`<=
    /// MAX_ECHO_TAPS`).
    pub echo_taps: Vec<EchoTapParams>,
}

impl SourceParams {
    /// Unity-gain, zero-delay, centre-panned parameters for `id`.
    #[must_use]
    pub const fn unity(id: SourceId) -> Self {
        Self {
            id,
            gain: 1.0,
            band_gains: [1.0; EAR_BANDS],
            delay_samples: 0.0,
            pan: 0.0,
            delay_kind: DelayKind::Cubic,
            binaural: None,
            diffraction: None,
            echo_taps: Vec::new(),
        }
    }
}

/// Sample-accurate event extracted from the engine's event log and handed to `cav-audio` for a
/// tick (`docs/research/audio.md` §3.4, §9.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AudioEvent {
    /// Adds an exact dry impulse `amplitude` to `source_id` at `sample_index`.
    Impulse {
        /// Target source voice.
        source_id: SourceId,
        /// Exact audio sample index on the audio sample clock.
        sample_index: u64,
        /// Linear impulse amplitude added before the voice's delay line.
        amplitude: f64,
    },
    /// Retargets `source_id`'s broadband gain ramp starting at `sample_index`.
    GainTarget {
        /// Target source voice.
        source_id: SourceId,
        /// Exact audio sample index at which the ramp begins.
        sample_index: u64,
        /// New linear gain target.
        gain: f64,
    },
}

impl AudioEvent {
    /// Target [`SourceId`] of this event.
    #[must_use]
    pub const fn source_id(&self) -> SourceId {
        match *self {
            Self::Impulse { source_id, .. } | Self::GainTarget { source_id, .. } => source_id,
        }
    }

    /// Audio sample index at which this event fires.
    #[must_use]
    pub const fn sample_index(&self) -> u64 {
        match *self {
            Self::Impulse { sample_index, .. } | Self::GainTarget { sample_index, .. } => sample_index,
        }
    }
}

/// Plain per-tick control-plane snapshot keyed by [`ControlTick`] (`1 024` samples = `21.333 ms`
/// at `48 kHz`), carrying no `cav-engine` types (`docs/research/audio.md` §6.1, §9.1).
#[derive(Clone, Debug, PartialEq)]
pub struct TickSnapshot {
    /// Control tick index (`sample_start = tick.0 * 1 024`).
    pub tick: ControlTick,
    /// Interpolated world-frame listener pose at `tick` (`x` east, `y` north, `z` up, metres).
    pub listener_pose: Pose,
    /// Per-source target parameters for `tick`.
    pub sources: Vec<SourceParams>,
    /// Sample-accurate events falling within `[tick.sample_start(), (tick + 1).sample_start())`.
    pub events: Vec<AudioEvent>,
    /// Optional `R3` listener-position late reverberation targets (`None` in `R0`–`R2`).
    pub reverb: Option<ReverbParams>,
}

impl TickSnapshot {
    /// Empty snapshot at `tick` with listener at the world origin.
    #[must_use]
    pub const fn empty(tick: ControlTick) -> Self {
        Self {
            tick,
            listener_pose: Pose::at(Vec3::ZERO),
            sources: Vec::new(),
            events: Vec::new(),
            reverb: None,
        }
    }
}

/// Logged record when the real-time audio plane reaches a `1 024`-sample [`ControlTick`] boundary
/// before the control plane has delivered that tick's [`TickSnapshot`] (`docs/research/audio.md`
/// §6.1 rule 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LateTickEvent {
    /// Missing control tick that held the previous tick's parameters.
    pub tick: ControlTick,
    /// Audio sample index (`tick.0 * 1 024`) at which the late tick was detected.
    pub sample_index: u64,
}

/// Configuration for [`AudioRenderer`] and offline rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderConfig {
    /// Audio sample rate, hertz (`48 000 Hz` default).
    pub sample_rate_hz: u32,
    /// Parameter ramp length, samples (`>= 30 ms`, i.e. `>= 1 440` at `48 kHz`).
    pub ramp_samples: usize,
    /// Maximum propagation delay per voice, samples (`<= MAX_DELAY_SAMPLES`).
    pub max_delay_samples: usize,
    /// Worker thread count for parallel per-voice block synthesis (`1` runs inline with no threads
    /// spawned; `>= 2` partitions voices across `std::thread::scope` and reduces in `SourceId`
    /// order).
    pub threads: usize,
    /// Whether reaching a [`ControlTick`] with no queued [`TickSnapshot`] logs a [`LateTickEvent`].
    pub track_late_ticks: bool,
    /// Eight-band filter topology (`OnePole` default; `OctaveShelf` for calibrated `R1` ISO 9613-1
    /// air absorption).
    pub band_filter: BandFilterKind,
    /// Whether each voice pre-fills its delay line at negative sample indices
    /// `-(max_delay_samples + 24) .. 0` from [`SoundSource::sample_at`] so sources already active
    /// before `t = 0` have wave energy in flight at sample `0`.
    pub pre_roll_sources: bool,
    /// Pre-allocated per-voice pool size for `R3`–`R4` early-reflection / echo taps (`0` in
    /// `R0`–`R2`, `8` default in `R3`, up to [`MAX_ECHO_TAPS`] = `16`).
    pub max_echo_taps: usize,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: SAMPLE_RATE_HZ,
            ramp_samples: DEFAULT_RAMP_SAMPLES,
            max_delay_samples: 8_192,
            threads: 1,
            track_late_ticks: false,
            band_filter: BandFilterKind::OnePole,
            pre_roll_sources: false,
            max_echo_taps: 0,
        }
    }
}

impl RenderConfig {
    /// Validates all fields against sample-rate, ramp (`>= 30 ms`), delay and echo-tap bounds.
    ///
    /// # Errors
    /// Returns [`AudioError`] when `sample_rate_hz == 0`, `ramp_samples < 30 ms`,
    /// `max_delay_samples > MAX_DELAY_SAMPLES`, or `max_echo_taps > MAX_ECHO_TAPS`.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz: self.sample_rate_hz });
        }
        let min_samples = min_ramp_samples_for_rate(self.sample_rate_hz);
        if self.ramp_samples < min_samples {
            return Err(AudioError::RampTooShort { requested_samples: self.ramp_samples, min_samples });
        }
        if self.max_delay_samples > MAX_DELAY_SAMPLES {
            return Err(AudioError::DelayTooLong {
                requested_samples: self.max_delay_samples,
                max_samples: MAX_DELAY_SAMPLES,
            });
        }
        if self.max_echo_taps > MAX_ECHO_TAPS {
            return Err(AudioError::InvalidAirMedium {
                field: "max_echo_taps",
                value: self.max_echo_taps as f64,
            });
        }
        Ok(())
    }
}

/// Completed stereo buffer produced by an offline or callback-chunked render, with in-memory byte
/// encoders (zero I/O dependency).
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedAudio {
    /// Sample rate in hertz.
    pub sample_rate_hz: u32,
    /// Left channel samples (`f64`, linear amplitude).
    pub left: Vec<f64>,
    /// Right channel samples (`f64`, linear amplitude; same length as `left`).
    pub right: Vec<f64>,
    /// Late control ticks encountered during rendering (empty for offline and on-time live runs).
    pub late_ticks: Vec<LateTickEvent>,
}

impl RenderedAudio {
    /// Number of rendered stereo frames.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.left.len()
    }

    /// Interleaved `(left, right)` IEEE-754 little-endian `f64` bytes (`16` bytes per stereo
    /// frame), exposing every bit of the internal `f64` stream for `SA-7`.
    #[must_use]
    pub fn to_f64_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.left.len() * 16);
        for (&l, &r) in self.left.iter().zip(self.right.iter()) {
            bytes.extend_from_slice(&l.to_le_bytes());
            bytes.extend_from_slice(&r.to_le_bytes());
        }
        bytes
    }

    /// 64-bit FNV-1a digest of [`Self::to_f64_le_bytes`].
    #[must_use]
    pub fn digest_f64_fnv1a(&self) -> u64 {
        fnv1a_64(&self.to_f64_le_bytes())
    }

    /// Encodes the stereo buffer into an in-memory 24-bit signed PCM RIFF/WAVE file (`Vec<u8>`,
    /// clamping full scale to `[-1.0, 1.0]`, ties-to-even rounding via `+ - *` only).
    #[must_use]
    pub fn to_wav_pcm24_bytes(&self) -> Vec<u8> {
        const CHANNELS: u16 = 2;
        const BITS_PER_SAMPLE: u16 = 24;
        const BYTES_PER_SAMPLE: u32 = 3;
        const SCALE: f64 = 8_388_607.0; // 2^23 - 1

        let frames = self.left.len();
        let data_bytes = (frames as u32).saturating_mul(u32::from(CHANNELS)).saturating_mul(BYTES_PER_SAMPLE);
        let riff_size = 36u32.saturating_add(data_bytes);
        let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);
        let byte_rate = self.sample_rate_hz.saturating_mul(u32::from(block_align));

        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM format tag = 1
        out.extend_from_slice(&CHANNELS.to_le_bytes());
        out.extend_from_slice(&self.sample_rate_hz.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());

        for (&l, &r) in self.left.iter().zip(self.right.iter()) {
            for sample in [l, r] {
                let clamped = if sample.is_finite() { sample.clamp(-1.0, 1.0) } else { 0.0 };
                let q = portable_rint_i64(clamped * SCALE).clamp(-8_388_608, 8_388_607) as i32;
                let le = q.to_le_bytes();
                out.push(le[0]);
                out.push(le[1]);
                out.push(le[2]);
            }
        }
        out
    }
}

/// Updates `convolver`'s FIR taps to match `spatialiser` (`Hrtf` or `AmbisonicDirect`).
fn apply_spatialiser_taps(
    convolver: &mut HrirConvolver,
    spatialiser: BinauralSpatialiser,
    snap: bool,
    hrtf_ctx: &HrtfRenderContext,
) {
    match spatialiser {
        BinauralSpatialiser::HeadShadowShelf => {}
        BinauralSpatialiser::Hrtf { dir_listener, interpolation } => {
            let hrtf = &hrtf_ctx.hrtf;
            let tap_len = hrtf.tap_count();
            let mut left_taps = [0.0; MAX_HRIR_TAPS];
            let mut right_taps = [0.0; MAX_HRIR_TAPS];
            hrtf.lookup_voice_taps(
                dir_listener,
                interpolation,
                &mut left_taps[..tap_len],
                &mut right_taps[..tap_len],
            );
            if snap {
                convolver.snap_taps(&left_taps[..tap_len], &right_taps[..tap_len]);
            } else {
                convolver.set_target_taps(&left_taps[..tap_len], &right_taps[..tap_len]);
            }
        }
        BinauralSpatialiser::AmbisonicDirect { dir_listener, order } => {
            let mut left_taps = [0.0; MAX_HRIR_TAPS];
            let mut right_taps = [0.0; MAX_HRIR_TAPS];
            let tap_len = if let Some(dec) = hrtf_ctx.decoder(order) {
                let n = dec.tap_count();
                dec.reconstruct_hrir_into(dir_listener, &mut left_taps[..n], &mut right_taps[..n]);
                n
            } else {
                let n = hrtf_ctx.hrtf.tap_count();
                hrtf_ctx.hrtf.lookup_voice_taps(
                    dir_listener,
                    HrtfInterpolation::Nearest,
                    &mut left_taps[..n],
                    &mut right_taps[..n],
                );
                n
            };
            if snap {
                convolver.snap_taps(&left_taps[..tap_len], &right_taps[..tap_len]);
            } else {
                convolver.set_target_taps(&left_taps[..tap_len], &right_taps[..tap_len]);
            }
        }
    }
}

/// Shared stateful DSP pipeline for secondary spatialised paths (`R2` diffraction and `R3`–`R4`
/// early-reflection / echo taps) owned by [`VoiceState`].
#[derive(Clone, Debug)]
struct SpatialTapDsp {
    bands_left: EarBands,
    bands_right: EarBands,
    octave_shelf_left: OctaveShelfBank,
    octave_shelf_right: OctaveShelfBank,
    head_shadow: HeadShadowShelf,
    gain_ramp: Ramp,
    band_ramps: [Ramp; EAR_BANDS],
    left_shelf_ramps: [Ramp; 3],
    right_shelf_ramps: [Ramp; 3],
    hrir_convolver: Box<HrirConvolver>,
}

impl SpatialTapDsp {
    fn try_new(config: &RenderConfig, hrtf_tap_len: usize) -> Result<Self, AudioError> {
        let sr = config.sample_rate_hz;
        let sr_f = f64::from(sr);
        let ramp = config.ramp_samples;
        let gain_ramp = Ramp::try_new(0.0, ramp, sr)?;
        let unit_band = Ramp::try_new(1.0, ramp, sr)?;
        let shelf_ramp = Ramp::try_new(CENTRE_EAR_GAIN, ramp, sr)?;
        let hrir_convolver = Box::new(HrirConvolver::try_new(hrtf_tap_len, ramp, sr)?);
        Ok(Self {
            bands_left: EarBands::new_octave(sr_f),
            bands_right: EarBands::new_octave(sr_f),
            octave_shelf_left: OctaveShelfBank::new(sr_f),
            octave_shelf_right: OctaveShelfBank::new(sr_f),
            head_shadow: HeadShadowShelf::new(sr_f),
            gain_ramp,
            band_ramps: [unit_band; EAR_BANDS],
            left_shelf_ramps: [shelf_ramp; 3],
            right_shelf_ramps: [shelf_ramp; 3],
            hrir_convolver,
        })
    }

    #[inline]
    fn is_silent(&self) -> bool {
        self.gain_ramp.is_settled() && self.gain_ramp.current() == 0.0
    }

    fn fade_out(&mut self, snap_initial: bool) -> bool {
        if snap_initial {
            self.gain_ramp.snap(0.0);
            true
        } else {
            self.gain_ramp.set_target(0.0);
            self.is_silent()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_targets(
        &mut self,
        gain: f64,
        band_gains: &[f64; EAR_BANDS],
        left_shelf_gains: &[f64; 3],
        right_shelf_gains: &[f64; 3],
        spatialiser: BinauralSpatialiser,
        snap_initial: bool,
        hrtf_ctx: &HrtfRenderContext,
    ) {
        let clamped_gain = if gain.is_finite() && gain >= 0.0 { gain } else { 0.0 };
        let snap_spectral = snap_initial || self.is_silent();

        if snap_initial {
            self.gain_ramp.snap(clamped_gain);
        } else {
            self.gain_ramp.set_target(clamped_gain);
        }

        if snap_spectral {
            for (r, &g) in self.band_ramps.iter_mut().zip(band_gains.iter()) {
                r.snap(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
            for (r, &g) in self.left_shelf_ramps.iter_mut().zip(left_shelf_gains.iter()) {
                r.snap(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
            for (r, &g) in self.right_shelf_ramps.iter_mut().zip(right_shelf_gains.iter()) {
                r.snap(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
        } else {
            for (r, &g) in self.band_ramps.iter_mut().zip(band_gains.iter()) {
                r.set_target(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
            for (r, &g) in self.left_shelf_ramps.iter_mut().zip(left_shelf_gains.iter()) {
                r.set_target(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
            for (r, &g) in self.right_shelf_ramps.iter_mut().zip(right_shelf_gains.iter()) {
                r.set_target(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
        }

        apply_spatialiser_taps(&mut self.hrir_convolver, spatialiser, snap_spectral, hrtf_ctx);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn process_sample(
        &mut self,
        block_in_tick: usize,
        q: usize,
        current_tick: ControlTick,
        active_tick: ControlTick,
        left_knots: &[(f64, f64); BLOCKS_PER_TICK + 1],
        right_knots: &[(f64, f64); BLOCKS_PER_TICK + 1],
        dist_knots: Option<&[(f64, f64); BLOCKS_PER_TICK + 1]>,
        spatialiser: BinauralSpatialiser,
        band_filter: BandFilterKind,
        delay_line: &DelayLine,
        delay_kind: DelayKind,
    ) -> StereoFrame {
        let max_delay = delay_line.max_delay_samples() as f64;
        let t_gain = self.gain_ramp.next_sample();
        let mut t_bands = [1.0; EAR_BANDS];
        for (dst, ramp) in t_bands.iter_mut().zip(self.band_ramps.iter_mut()) {
            *dst = ramp.next_sample();
        }
        let (tau_l, tau_r, dist_g) = if current_tick == active_tick {
            let u = (q as f64) / (BLOCK_LEN as f64);
            let tl = hermite_block(left_knots[block_in_tick], left_knots[block_in_tick + 1], u)
                .clamp(0.0, max_delay);
            let tr = hermite_block(right_knots[block_in_tick], right_knots[block_in_tick + 1], u)
                .clamp(0.0, max_delay);
            let dg = dist_knots
                .map_or(1.0, |dk| hermite_block(dk[block_in_tick], dk[block_in_tick + 1], u).max(0.0));
            (tl, tr, dg)
        } else {
            (
                left_knots[BLOCKS_PER_TICK].0.clamp(0.0, max_delay),
                right_knots[BLOCKS_PER_TICK].0.clamp(0.0, max_delay),
                dist_knots.map_or(1.0, |dk| dk[BLOCKS_PER_TICK].0.max(0.0)),
            )
        };
        let (in_l, in_r) = if tau_l == tau_r {
            let d = delay_line.read(tau_l, delay_kind);
            (d, d)
        } else {
            (delay_line.read(tau_l, delay_kind), delay_line.read(tau_r, delay_kind))
        };
        let scale = t_gain * dist_g;
        let (mono_l, mono_r) = match band_filter {
            BandFilterKind::OnePole => (
                self.bands_left.process(in_l, &t_bands) * scale,
                self.bands_right.process(in_r, &t_bands) * scale,
            ),
            BandFilterKind::OctaveShelf => (
                self.octave_shelf_left.process(in_l, &t_bands) * scale,
                self.octave_shelf_right.process(in_r, &t_bands) * scale,
            ),
        };
        let l_shelf = [
            self.left_shelf_ramps[0].next_sample(),
            self.left_shelf_ramps[1].next_sample(),
            self.left_shelf_ramps[2].next_sample(),
        ];
        let r_shelf = [
            self.right_shelf_ramps[0].next_sample(),
            self.right_shelf_ramps[1].next_sample(),
            self.right_shelf_ramps[2].next_sample(),
        ];
        let uses_convolver = matches!(
            spatialiser,
            BinauralSpatialiser::Hrtf { .. } | BinauralSpatialiser::AmbisonicDirect { .. }
        );
        let (out_l, out_r) = if uses_convolver {
            self.hrir_convolver.process_sample(mono_l, mono_r)
        } else {
            self.head_shadow.process(mono_l, mono_r, &l_shelf, &r_shelf)
        };
        StereoFrame::new(out_l, out_r)
    }

    #[cfg(test)]
    fn unclamp_ramps(&mut self, unclamped_ramp_samples: usize, tap_len: usize) {
        self.gain_ramp = Ramp::unclamped(0.0, unclamped_ramp_samples);
        self.band_ramps = [Ramp::unclamped(1.0, unclamped_ramp_samples); EAR_BANDS];
        self.left_shelf_ramps = [Ramp::unclamped(CENTRE_EAR_GAIN, unclamped_ramp_samples); 3];
        self.right_shelf_ramps = [Ramp::unclamped(CENTRE_EAR_GAIN, unclamped_ramp_samples); 3];
        if unclamped_ramp_samples < crate::MIN_RAMP_SAMPLES {
            *self.hrir_convolver = HrirConvolver::unclamped(tap_len, unclamped_ramp_samples);
        }
    }
}

/// Per-source stateful `R2` diffraction branch owned by [`VoiceState`].
#[derive(Clone, Debug)]
struct DiffractionVoiceState {
    dsp: SpatialTapDsp,
    active_params: Option<(ControlTick, DiffractionParams)>,
}

impl DiffractionVoiceState {
    fn try_new(config: &RenderConfig, hrtf_tap_len: usize) -> Result<Self, AudioError> {
        Ok(Self { dsp: SpatialTapDsp::try_new(config, hrtf_tap_len)?, active_params: None })
    }

    fn apply_tick_params(
        &mut self,
        tick: ControlTick,
        diffraction: Option<DiffractionParams>,
        snap_initial: bool,
        hrtf_ctx: &HrtfRenderContext,
    ) {
        let Some(dp) = diffraction else {
            if self.dsp.fade_out(snap_initial) {
                self.active_params = None;
            }
            return;
        };
        self.active_params = Some((tick, dp));
        self.dsp.apply_targets(
            dp.gain,
            &dp.band_gains,
            &dp.left_shelf_gains,
            &dp.right_shelf_gains,
            dp.spatialiser,
            snap_initial,
            hrtf_ctx,
        );
    }
}

/// Per-source stateful `R3`–`R4` early-reflection / echo tap slot owned by [`VoiceState`].
#[derive(Clone, Debug)]
struct EchoTapVoiceState {
    dsp: SpatialTapDsp,
    tap_key: Option<u64>,
    active_params: Option<(ControlTick, EchoTapParams)>,
}

impl EchoTapVoiceState {
    fn try_new(config: &RenderConfig, hrtf_tap_len: usize) -> Result<Self, AudioError> {
        Ok(Self { dsp: SpatialTapDsp::try_new(config, hrtf_tap_len)?, tap_key: None, active_params: None })
    }

    fn apply_tap(
        &mut self,
        tick: ControlTick,
        tap: EchoTapParams,
        snap_initial: bool,
        hrtf_ctx: &HrtfRenderContext,
    ) {
        self.tap_key = Some(tap.tap_key);
        self.active_params = Some((tick, tap));
        self.dsp.apply_targets(
            tap.gain,
            &tap.band_gains,
            &tap.left_shelf_gains,
            &tap.right_shelf_gains,
            tap.spatialiser,
            snap_initial,
            hrtf_ctx,
        );
    }

    fn fade_out(&mut self, snap_initial: bool) {
        if self.dsp.fade_out(snap_initial) {
            self.tap_key = None;
            self.active_params = None;
        }
    }
}

/// Per-source stateful DSP voice owned by [`AudioRenderer`].
#[derive(Clone, Debug)]
struct VoiceState {
    source: SoundSource,
    delay_line: DelayLine,
    delay_kind: DelayKind,
    delay_current: f64,
    delay_step_per_sample: f64,
    delay_steps_left: usize,
    delay_target: f64,
    band_filter: BandFilterKind,
    bands_left: EarBands,
    bands_right: EarBands,
    octave_shelf_left: OctaveShelfBank,
    octave_shelf_right: OctaveShelfBank,
    head_shadow: HeadShadowShelf,
    gain_ramp: Ramp,
    band_ramps: [Ramp; EAR_BANDS],
    pan_ramp: Ramp,
    left_shelf_ramps: [Ramp; 3],
    right_shelf_ramps: [Ramp; 3],
    hrir_convolver: Box<HrirConvolver>,
    active_binaural: Option<(ControlTick, BinauralParams)>,
    diff: DiffractionVoiceState,
    echo_taps: Vec<EchoTapVoiceState>,
    pending_events: Vec<AudioEvent>,
    scratch_block: [StereoFrame; BLOCK_LEN],
    diffuse_block: [f64; BLOCK_LEN],
    diffuse_dir: Vec3,
    diffuse_gain: f64,
}

impl VoiceState {
    fn try_new(source: SoundSource, config: &RenderConfig, hrtf_tap_len: usize) -> Result<Self, AudioError> {
        let sr = config.sample_rate_hz;
        let sr_f = f64::from(sr);
        let ramp = config.ramp_samples;
        let gain_ramp = Ramp::try_new(1.0, ramp, sr)?;
        let unit_band = Ramp::try_new(1.0, ramp, sr)?;
        let pan_ramp = Ramp::try_new(0.0, ramp, sr)?;
        let shelf_ramp = Ramp::try_new(CENTRE_EAR_GAIN, ramp, sr)?;
        let hrir_convolver = Box::new(HrirConvolver::try_new(hrtf_tap_len, ramp, sr)?);
        let mut delay_line = DelayLine::try_new(config.max_delay_samples)?;
        if config.pre_roll_sources {
            let pre_roll_start = -((config.max_delay_samples as i64) + 24);
            delay_line.reset_at(pre_roll_start);
            for i in pre_roll_start..0 {
                delay_line.push(source.sample_at(i, sr));
            }
        }
        let mut echo_taps = Vec::with_capacity(config.max_echo_taps);
        for _ in 0..config.max_echo_taps {
            echo_taps.push(EchoTapVoiceState::try_new(config, hrtf_tap_len)?);
        }
        Ok(Self {
            source,
            delay_line,
            delay_kind: DelayKind::Cubic,
            delay_current: 0.0,
            delay_step_per_sample: 0.0,
            delay_steps_left: 0,
            delay_target: 0.0,
            band_filter: config.band_filter,
            bands_left: EarBands::new_octave(sr_f),
            bands_right: EarBands::new_octave(sr_f),
            octave_shelf_left: OctaveShelfBank::new(sr_f),
            octave_shelf_right: OctaveShelfBank::new(sr_f),
            head_shadow: HeadShadowShelf::new(sr_f),
            gain_ramp,
            band_ramps: [unit_band; EAR_BANDS],
            pan_ramp,
            left_shelf_ramps: [shelf_ramp; 3],
            right_shelf_ramps: [shelf_ramp; 3],
            hrir_convolver,
            active_binaural: None,
            diff: DiffractionVoiceState::try_new(config, hrtf_tap_len)?,
            echo_taps,
            pending_events: Vec::new(),
            scratch_block: [StereoFrame::ZERO; BLOCK_LEN],
            diffuse_block: [0.0; BLOCK_LEN],
            diffuse_dir: Vec3::Y,
            diffuse_gain: 0.0,
        })
    }

    fn apply_tick_params(
        &mut self,
        tick: ControlTick,
        params: &SourceParams,
        snap_initial: bool,
        hrtf_ctx: &HrtfRenderContext,
    ) {
        self.delay_kind = params.delay_kind;
        let clamped_delay = params.delay_samples.clamp(0.0, self.delay_line.max_delay_samples() as f64);
        let clamped_pan = params.pan.clamp(-1.0, 1.0);
        let clamped_gain = if params.gain.is_finite() && params.gain >= 0.0 { params.gain } else { 0.0 };
        if snap_initial {
            self.gain_ramp.snap(clamped_gain);
            for (r, &g) in self.band_ramps.iter_mut().zip(params.band_gains.iter()) {
                r.snap(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
            self.pan_ramp.snap(clamped_pan);
            self.delay_current = clamped_delay;
            self.delay_target = clamped_delay;
            self.delay_step_per_sample = 0.0;
            self.delay_steps_left = 0;
        } else {
            self.gain_ramp.set_target(clamped_gain);
            for (r, &g) in self.band_ramps.iter_mut().zip(params.band_gains.iter()) {
                r.set_target(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
            }
            self.pan_ramp.set_target(clamped_pan);
            self.delay_target = clamped_delay;
            let delta = clamped_delay - self.delay_current;
            if delta == 0.0 {
                self.delay_step_per_sample = 0.0;
                self.delay_steps_left = 0;
            } else {
                self.delay_step_per_sample = delta / (CONTROL_TICK_SAMPLES as f64);
                self.delay_steps_left = CONTROL_TICK_SAMPLES as usize;
            }
        }

        if let Some(bin) = params.binaural {
            self.active_binaural = Some((tick, bin));
            self.diffuse_gain =
                if bin.diffuse_send.is_finite() && bin.diffuse_send > 0.0 { bin.diffuse_send } else { 0.0 };
            if snap_initial {
                for (r, &g) in self.left_shelf_ramps.iter_mut().zip(bin.left_shelf_gains.iter()) {
                    r.snap(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
                }
                for (r, &g) in self.right_shelf_ramps.iter_mut().zip(bin.right_shelf_gains.iter()) {
                    r.snap(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
                }
            } else {
                for (r, &g) in self.left_shelf_ramps.iter_mut().zip(bin.left_shelf_gains.iter()) {
                    r.set_target(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
                }
                for (r, &g) in self.right_shelf_ramps.iter_mut().zip(bin.right_shelf_gains.iter()) {
                    r.set_target(if g.is_finite() && g >= 0.0 { g } else { 0.0 });
                }
            }

            match bin.spatialiser {
                BinauralSpatialiser::HeadShadowShelf => {
                    self.diffuse_dir = Vec3::new(params.pan.clamp(-1.0, 1.0), 1.0, 0.0).normalised();
                }
                BinauralSpatialiser::Hrtf { dir_listener, .. }
                | BinauralSpatialiser::AmbisonicDirect { dir_listener, .. } => {
                    self.diffuse_dir = dir_listener;
                    apply_spatialiser_taps(&mut self.hrir_convolver, bin.spatialiser, snap_initial, hrtf_ctx);
                }
            }
        } else {
            self.active_binaural = None;
            self.diffuse_gain = 0.0;
        }
        self.diff.apply_tick_params(tick, params.diffraction, snap_initial, hrtf_ctx);
        self.apply_echo_tap_params(tick, &params.echo_taps, snap_initial, hrtf_ctx);
    }

    fn apply_echo_tap_params(
        &mut self,
        tick: ControlTick,
        incoming: &[EchoTapParams],
        snap_initial: bool,
        hrtf_ctx: &HrtfRenderContext,
    ) {
        let slot_count = self.echo_taps.len();
        if slot_count == 0 {
            return;
        }
        let in_count = incoming.len().min(slot_count).min(MAX_ECHO_TAPS);
        let mut matched_slot = [false; MAX_ECHO_TAPS];
        let mut matched_in = [false; MAX_ECHO_TAPS];

        // 1. Preserve existing slots by `tap_key` for click-free continuity across ticks (`SA-6`).
        for (i, tap) in incoming.iter().take(in_count).enumerate() {
            for (s, slot) in self.echo_taps.iter_mut().enumerate() {
                if !matched_slot[s] && slot.tap_key == Some(tap.tap_key) {
                    matched_slot[s] = true;
                    matched_in[i] = true;
                    slot.apply_tap(tick, *tap, snap_initial, hrtf_ctx);
                    break;
                }
            }
        }

        // 2. Fade out departing slots smoothly over >= 30 ms.
        for (s, slot) in self.echo_taps.iter_mut().enumerate() {
            if !matched_slot[s] && slot.active_params.is_some() {
                slot.fade_out(snap_initial);
            }
        }

        // 3. Assign newly appearing taps into idle / quietest unmatched slots with zero allocation.
        for (i, tap) in incoming.iter().take(in_count).enumerate() {
            if matched_in[i] {
                continue;
            }
            let mut chosen = None;
            for (s, slot) in self.echo_taps.iter().enumerate() {
                if !matched_slot[s] && slot.active_params.is_none() {
                    chosen = Some(s);
                    break;
                }
            }
            if chosen.is_none() {
                let mut best_gain = f64::INFINITY;
                for (s, slot) in self.echo_taps.iter().enumerate() {
                    if !matched_slot[s] && slot.dsp.gain_ramp.current() < best_gain {
                        best_gain = slot.dsp.gain_ramp.current();
                        chosen = Some(s);
                    }
                }
            }
            if let Some(s) = chosen {
                matched_slot[s] = true;
                self.echo_taps[s].apply_tap(tick, *tap, snap_initial, hrtf_ctx);
            }
        }
    }

    fn filter_ear_left(&mut self, x: f64, band_gains: &[f64; EAR_BANDS]) -> f64 {
        match self.band_filter {
            BandFilterKind::OnePole => self.bands_left.process(x, band_gains),
            BandFilterKind::OctaveShelf => self.octave_shelf_left.process(x, band_gains),
        }
    }

    fn filter_ear_right(&mut self, x: f64, band_gains: &[f64; EAR_BANDS]) -> f64 {
        match self.band_filter {
            BandFilterKind::OnePole => self.bands_right.process(x, band_gains),
            BandFilterKind::OctaveShelf => self.octave_shelf_right.process(x, band_gains),
        }
    }

    fn render_block(&mut self, block_start: u64, sample_rate_hz: u32) {
        let current_tick = ControlTick(block_start / CONTROL_TICK_SAMPLES);
        let block_in_tick = ((block_start % CONTROL_TICK_SAMPLES) / (BLOCK_LEN as u64)) as usize;
        let max_delay = self.delay_line.max_delay_samples() as f64;
        let active_bin = self.active_binaural;
        let uses_convolver = active_bin.is_some_and(|(_, b)| {
            matches!(
                b.spatialiser,
                BinauralSpatialiser::Hrtf { .. } | BinauralSpatialiser::AmbisonicDirect { .. }
            )
        });

        for q in 0..BLOCK_LEN {
            let sample_u64 = block_start + (q as u64);
            let sample_i64 = sample_u64 as i64;

            let mut event_impulse = 0.0;
            if !self.pending_events.is_empty() {
                for ev in &self.pending_events {
                    if ev.sample_index() == sample_u64 {
                        match *ev {
                            AudioEvent::Impulse { amplitude, .. } => {
                                event_impulse += amplitude;
                            }
                            AudioEvent::GainTarget { gain, .. } => {
                                self.gain_ramp.set_target(gain.max(0.0));
                            }
                        }
                    }
                }
            }

            let dry = self.source.sample_at(sample_i64, sample_rate_hz) + event_impulse;
            self.delay_line.push(dry);

            let mut band_gains = [1.0; EAR_BANDS];
            for (dst, ramp) in band_gains.iter_mut().zip(self.band_ramps.iter_mut()) {
                *dst = ramp.next_sample();
            }
            let gain = self.gain_ramp.next_sample();

            if let Some((bin_tick, ref bin)) = active_bin {
                let (tau_l, tau_r, dist_g) = if current_tick == bin_tick {
                    let u = (q as f64) / (BLOCK_LEN as f64);
                    let tl = hermite_block(
                        bin.left_delay_knots[block_in_tick],
                        bin.left_delay_knots[block_in_tick + 1],
                        u,
                    )
                    .clamp(0.0, max_delay);
                    let tr = hermite_block(
                        bin.right_delay_knots[block_in_tick],
                        bin.right_delay_knots[block_in_tick + 1],
                        u,
                    )
                    .clamp(0.0, max_delay);
                    let dg = hermite_block(
                        bin.distance_gain_knots[block_in_tick],
                        bin.distance_gain_knots[block_in_tick + 1],
                        u,
                    )
                    .max(0.0);
                    (tl, tr, dg)
                } else {
                    // Late tick: hold final knot value steady with zero slope.
                    (
                        bin.left_delay_knots[BLOCKS_PER_TICK].0.clamp(0.0, max_delay),
                        bin.right_delay_knots[BLOCKS_PER_TICK].0.clamp(0.0, max_delay),
                        bin.distance_gain_knots[BLOCKS_PER_TICK].0.max(0.0),
                    )
                };

                let (delayed_l, delayed_r) = if tau_l == tau_r {
                    let d = self.delay_line.read(tau_l, self.delay_kind);
                    (d, d)
                } else {
                    (
                        self.delay_line.read(tau_l, self.delay_kind),
                        self.delay_line.read(tau_r, self.delay_kind),
                    )
                };

                let scale = gain * dist_g;
                let mono_l = self.filter_ear_left(delayed_l, &band_gains) * scale;
                let mono_r = self.filter_ear_right(delayed_r, &band_gains) * scale;
                self.diffuse_block[q] = 0.5 * (mono_l + mono_r);

                let l_shelf = [
                    self.left_shelf_ramps[0].next_sample(),
                    self.left_shelf_ramps[1].next_sample(),
                    self.left_shelf_ramps[2].next_sample(),
                ];
                let r_shelf = [
                    self.right_shelf_ramps[0].next_sample(),
                    self.right_shelf_ramps[1].next_sample(),
                    self.right_shelf_ramps[2].next_sample(),
                ];
                let (left_out, right_out) = if uses_convolver {
                    self.hrir_convolver.process_sample(mono_l, mono_r)
                } else {
                    self.head_shadow.process(mono_l, mono_r, &l_shelf, &r_shelf)
                };
                self.scratch_block[q] = StereoFrame::new(left_out, right_out);
            } else {
                let delay_now = if self.delay_steps_left > 0 {
                    let d = self.delay_current;
                    self.delay_current += self.delay_step_per_sample;
                    self.delay_steps_left -= 1;
                    if self.delay_steps_left == 0 {
                        self.delay_current = self.delay_target;
                    }
                    d
                } else {
                    self.delay_target
                };

                let delayed = self.delay_line.read(delay_now, self.delay_kind);
                let filtered = self.filter_ear_left(delayed, &band_gains);
                let mono = filtered * gain;
                self.diffuse_block[q] = mono;

                // Equal-power stereo pan via portable sin_cos_turns: angle in [0, 1/4] turn.
                let pan = self.pan_ramp.next_sample();
                let pan_turns = (pan + 1.0) * 0.125;
                let (right_w, left_w) = cav_core::trig::sin_cos_turns(pan_turns);
                self.scratch_block[q] = StereoFrame::new(mono * left_w, mono * right_w);
            }

            if let Some((diff_tick, ref dp)) = self.diff.active_params
                && !self.diff.dsp.is_silent()
            {
                self.scratch_block[q] += self.diff.dsp.process_sample(
                    block_in_tick,
                    q,
                    current_tick,
                    diff_tick,
                    &dp.left_delay_knots,
                    &dp.right_delay_knots,
                    None,
                    dp.spatialiser,
                    self.band_filter,
                    &self.delay_line,
                    self.delay_kind,
                );
            }

            for slot in &mut self.echo_taps {
                if let Some((tap_tick, ref tp)) = slot.active_params
                    && !slot.dsp.is_silent()
                {
                    self.scratch_block[q] += slot.dsp.process_sample(
                        block_in_tick,
                        q,
                        current_tick,
                        tap_tick,
                        &tp.left_delay_knots,
                        &tp.right_delay_knots,
                        Some(&tp.distance_gain_knots),
                        tp.spatialiser,
                        self.band_filter,
                        &self.delay_line,
                        self.delay_kind,
                    );
                }
            }
        }
        if !self.pending_events.is_empty() {
            let block_end = block_start + (BLOCK_LEN as u64);
            self.pending_events.retain(|ev| ev.sample_index() >= block_end);
        }
    }
}

/// Cubic Hermite evaluation across one `128`-sample [`BLOCK_LEN`] interval (`u in [0, 1]`), where
/// `k0.1` and `k1.1` are derivatives per sample (`+ - *` only).
#[inline]
fn hermite_block(k0: (f64, f64), k1: (f64, f64), u: f64) -> f64 {
    let span = BLOCK_LEN as f64;
    let m0 = k0.1 * span;
    let m1 = k1.1 * span;
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    h00 * k0.0 + h10 * m0 + h01 * k1.0 + h11 * m1
}

/// Maximum number of individual [`LateTickEvent`] records retained in
/// [`AudioRenderer::late_ticks`] (`256`).
///
/// Pre-reserved up front when [`RenderConfig::track_late_ticks`] is `true` so real-time device
/// callbacks never reallocate or grow memory unboundedly while a window is idle or minimised;
/// [`AudioRenderer::late_tick_count`] continues counting every late tick without bound.
pub const MAX_LATE_TICK_EVENTS: usize = 256;

/// Eagerly initialised, allocation-free HRTF and spherical-harmonic decoder table owned by
/// [`AudioRenderer`].
#[derive(Debug)]
struct HrtfRenderContext {
    hrtf: Arc<HrtfSet>,
    decoders: [Option<AmbisonicDecoder>; 3],
}

impl HrtfRenderContext {
    fn eager(sample_rate_hz: u32, custom_hrtf: Option<Arc<HrtfSet>>) -> Self {
        let is_default = custom_hrtf.is_none();
        let hrtf = custom_hrtf.unwrap_or_else(default_hrtf_set);
        let decoders = if sample_rate_hz != SAMPLE_RATE_HZ {
            [None, None, None]
        } else if is_default {
            let defs = default_ambisonic_decoders();
            [Some(defs[0].clone()), Some(defs[1].clone()), Some(defs[2].clone())]
        } else {
            [
                AmbisonicDecoder::fit_from_hrtf(&hrtf, AmbisonicOrder::Order1, DEFAULT_SH_RIDGE_LAMBDA).ok(),
                AmbisonicDecoder::fit_from_hrtf(&hrtf, AmbisonicOrder::Order2, DEFAULT_SH_RIDGE_LAMBDA).ok(),
                AmbisonicDecoder::fit_from_hrtf(&hrtf, AmbisonicOrder::Order3, DEFAULT_SH_RIDGE_LAMBDA).ok(),
            ]
        };
        Self { hrtf, decoders }
    }

    fn decoder(&self, order: AmbisonicOrder) -> Option<&AmbisonicDecoder> {
        self.decoders[order.degree() - 1].as_ref()
    }
}

/// Deterministic fixed-block audio renderer bridging [`ControlTick`] snapshots and [`SoundSource`]
/// voices to arbitrary host callback sizes via [`BlockRing`].
#[derive(Debug)]
pub struct AudioRenderer {
    config: RenderConfig,
    voices: Vec<VoiceState>,
    snapshots: BTreeMap<ControlTick, TickSnapshot>,
    listener_pose: Pose,
    late_ticks: Vec<LateTickEvent>,
    late_tick_count: u64,
    ring: BlockRing,
    hrtf_ctx: HrtfRenderContext,
    ambisonic_bus: Option<AmbisonicBus>,
    fdn_reverb: Box<FdnReverb>,
    reverb_wet_ramp: Ramp,
}

impl AudioRenderer {
    /// Creates a validated renderer for `sources` (sorted internally by ascending [`SourceId`]).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `config` fails validation or `sources.len() > MAX_SOURCES`.
    pub fn try_new(sources: Vec<SoundSource>, config: RenderConfig) -> Result<Self, AudioError> {
        Self::try_with_hrtf_and_ambisonics(sources, config, None, None)
    }

    /// Creates a validated renderer bound to an optional custom `48 000 Hz` [`HrtfSet`] and an
    /// optional listener-wide diffuse [`AmbisonicBus`] of `diffuse_order` (`Order 1` or `Order 2`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `config` fails validation, `sources.len() > MAX_SOURCES`, or
    /// `custom_hrtf` sample rate disagrees with `config.sample_rate_hz`.
    pub fn try_with_hrtf_and_ambisonics(
        sources: Vec<SoundSource>,
        config: RenderConfig,
        custom_hrtf: Option<Arc<HrtfSet>>,
        diffuse_order: Option<AmbisonicOrder>,
    ) -> Result<Self, AudioError> {
        config.validate()?;
        if sources.len() > MAX_SOURCES {
            return Err(AudioError::TooManySources { count: sources.len(), max: MAX_SOURCES });
        }
        if let Some(ref set) = custom_hrtf
            && set.sample_rate_hz() != config.sample_rate_hz
        {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "HrtfSet sample rate does not match RenderConfig sample_rate_hz",
            });
        }
        let hrtf_ctx = HrtfRenderContext::eager(config.sample_rate_hz, custom_hrtf);
        let ambisonic_bus = match diffuse_order {
            Some(order) => {
                if config.sample_rate_hz != SAMPLE_RATE_HZ {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: "AmbisonicBus requires 48 000 Hz sample rate",
                    });
                }
                let dec = hrtf_ctx.decoder(order).cloned().ok_or(AudioError::InvalidHrtfDataset {
                    reason: "ambisonic fit subset has fewer directions than SH channels",
                })?;
                Some(AmbisonicBus::from_decoder(dec))
            }
            None => None,
        };

        let mut sorted = sources;
        sorted.sort_by_key(SoundSource::id);
        sorted.dedup_by_key(|s| s.id());

        let tap_len = hrtf_ctx.hrtf.tap_count();
        let mut voices = Vec::with_capacity(sorted.len());
        for src in sorted {
            voices.push(VoiceState::try_new(src, &config, tap_len)?);
        }
        let late_ticks =
            if config.track_late_ticks { Vec::with_capacity(MAX_LATE_TICK_EVENTS) } else { Vec::new() };
        let fdn_cfg = FdnConfig {
            sample_rate_hz: config.sample_rate_hz,
            ramp_samples: config.ramp_samples,
            ..FdnConfig::default()
        };
        let fdn_reverb = Box::new(FdnReverb::try_new(fdn_cfg)?);
        let reverb_wet_ramp = Ramp::try_new(0.0, config.ramp_samples, config.sample_rate_hz)?;
        Ok(Self {
            config,
            voices,
            snapshots: BTreeMap::new(),
            listener_pose: Pose::at(Vec3::ZERO),
            late_ticks,
            late_tick_count: 0,
            ring: BlockRing::new(),
            hrtf_ctx,
            ambisonic_bus,
            fdn_reverb,
            reverb_wet_ramp,
        })
    }

    /// Validates `snapshot` against this renderer's sample rate and supported spherical-harmonic
    /// decoder orders before queueing it for rendering.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHrtfDataset`] if `snapshot` requests HRTF or ambisonic
    /// spatialisation at a non-`48 000 Hz` sample rate, or requests an
    /// [`BinauralSpatialiser::AmbisonicDirect`] order that the active [`HrtfSet`] has too few
    /// distinct directions to support.
    pub fn try_submit_snapshot(&mut self, snapshot: TickSnapshot) -> Result<(), AudioError> {
        for params in &snapshot.sources {
            if params.echo_taps.len() > MAX_ECHO_TAPS {
                return Err(AudioError::InvalidAirMedium {
                    field: "max_echo_taps",
                    value: params.echo_taps.len() as f64,
                });
            }
            if let Some(bin) = params.binaural {
                self.validate_spatialiser(bin.spatialiser)?;
            }
            if let Some(dp) = params.diffraction {
                self.validate_spatialiser(dp.spatialiser)?;
            }
            for tap in &params.echo_taps {
                self.validate_spatialiser(tap.spatialiser)?;
            }
        }
        self.submit_snapshot(snapshot);
        Ok(())
    }

    fn validate_spatialiser(&self, spatialiser: BinauralSpatialiser) -> Result<(), AudioError> {
        match spatialiser {
            BinauralSpatialiser::HeadShadowShelf => Ok(()),
            BinauralSpatialiser::Hrtf { .. } => {
                if self.config.sample_rate_hz != SAMPLE_RATE_HZ {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: "HRTF spatialisation requires 48 000 Hz sample rate",
                    });
                }
                Ok(())
            }
            BinauralSpatialiser::AmbisonicDirect { order, .. } => {
                if self.config.sample_rate_hz != SAMPLE_RATE_HZ {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: "AmbisonicDirect requires 48 000 Hz sample rate",
                    });
                }
                if self.hrtf_ctx.decoder(order).is_none() {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: "ambisonic fit subset has fewer directions than SH channels",
                    });
                }
                Ok(())
            }
        }
    }

    /// Queues a control-plane [`TickSnapshot`] keyed by its [`ControlTick`].
    ///
    /// Snapshots whose [`ControlTick`] start sample lies strictly behind
    /// [`Self::next_block_sample`] have already been rendered and are ignored so stale control
    /// deliveries after a UI hitch cannot accumulate in memory.
    pub fn submit_snapshot(&mut self, snapshot: TickSnapshot) {
        if snapshot.tick.sample_start() < self.ring.next_block_sample() {
            return;
        }
        self.snapshots.insert(snapshot.tick, snapshot);
    }

    /// Sample index at which the next internal `128`-sample DSP block will begin.
    #[must_use]
    pub const fn next_block_sample(&self) -> u64 {
        self.ring.next_block_sample()
    }

    /// Number of future [`TickSnapshot`]s currently queued and waiting to be consumed.
    #[must_use]
    pub fn snapshots_pending(&self) -> usize {
        self.snapshots.len()
    }

    /// Most recent listener [`Pose`] applied on a control-tick boundary.
    #[must_use]
    pub const fn listener_pose(&self) -> Pose {
        self.listener_pose
    }

    /// Bounded log of up to [`MAX_LATE_TICK_EVENTS`] (`256`) late control ticks recorded so far.
    #[must_use]
    pub fn late_ticks(&self) -> &[LateTickEvent] {
        &self.late_ticks
    }

    /// Total count of late control ticks encountered so far (`0` when `track_late_ticks` is `false`
    /// or every tick arrived on time), uncapped past [`MAX_LATE_TICK_EVENTS`].
    #[must_use]
    pub const fn late_tick_count(&self) -> u64 {
        self.late_tick_count
    }

    /// Stated fixed software latency in stereo frames (`128` samples).
    #[must_use]
    pub const fn latency_samples(&self) -> usize {
        self.ring.latency_samples()
    }

    /// Renders `output.len()` stereo frames for a host device callback of arbitrary length,
    /// stepping internal DSP strictly in [`BLOCK_LEN`] (`128`-sample) blocks.
    pub fn render_callback(&mut self, output: &mut [StereoFrame]) {
        let config = self.config;
        let voices = &mut self.voices;
        let snapshots = &mut self.snapshots;
        let listener_pose = &mut self.listener_pose;
        let late_ticks = &mut self.late_ticks;
        let late_tick_count = &mut self.late_tick_count;
        let hrtf_ctx = &self.hrtf_ctx;
        let ambisonic_bus = &mut self.ambisonic_bus;
        let fdn_reverb = &mut self.fdn_reverb;
        let reverb_wet_ramp = &mut self.reverb_wet_ramp;

        self.ring.pull_callback(output, |block_start, out_block| {
            if block_start % CONTROL_TICK_SAMPLES == 0 {
                let tick = ControlTick(block_start / CONTROL_TICK_SAMPLES);
                while let Some((&oldest, _)) = snapshots.first_key_value() {
                    if oldest < tick {
                        snapshots.pop_first();
                    } else {
                        break;
                    }
                }
                let snap_initial = block_start == 0;
                if let Some(snapshot) = snapshots.remove(&tick) {
                    *listener_pose = snapshot.listener_pose;
                    for params in &snapshot.sources {
                        if let Ok(idx) = voices.binary_search_by_key(&params.id, |v| v.source.id()) {
                            voices[idx].apply_tick_params(tick, params, snap_initial, hrtf_ctx);
                        }
                    }
                    for ev in snapshot.events {
                        if let Ok(idx) = voices.binary_search_by_key(&ev.source_id(), |v| v.source.id()) {
                            voices[idx].pending_events.push(ev);
                        }
                    }
                    if let Some(rev) = snapshot.reverb {
                        fdn_reverb.set_target_t60(&rev.t60_s, snap_initial);
                        let target_wet =
                            if rev.wet_gain.is_finite() && rev.wet_gain >= 0.0 { rev.wet_gain } else { 0.0 };
                        if snap_initial {
                            reverb_wet_ramp.snap(target_wet);
                        } else {
                            reverb_wet_ramp.set_target(target_wet);
                        }
                    } else if snap_initial {
                        reverb_wet_ramp.snap(0.0);
                    } else {
                        reverb_wet_ramp.set_target(0.0);
                    }
                } else if config.track_late_ticks {
                    *late_tick_count = late_tick_count.saturating_add(1);
                    if late_ticks.len() < MAX_LATE_TICK_EVENTS {
                        late_ticks.push(LateTickEvent { tick, sample_index: block_start });
                    }
                }
            }

            let sr = config.sample_rate_hz;
            let threads = config.threads.max(1);
            if threads <= 1 || voices.len() <= 1 {
                for voice in voices.iter_mut() {
                    voice.render_block(block_start, sr);
                }
            } else {
                let workers = threads.min(voices.len());
                let chunk_len = voices.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    for chunk in voices.chunks_mut(chunk_len) {
                        scope.spawn(move || {
                            for voice in chunk {
                                voice.render_block(block_start, sr);
                            }
                        });
                    }
                });
            }

            out_block.fill(StereoFrame::ZERO);
            for voice in voices.iter() {
                for (dst, &src) in out_block.iter_mut().zip(voice.scratch_block.iter()) {
                    *dst += src;
                }
            }

            let fdn_active =
                fdn_reverb.is_active() && !(reverb_wet_ramp.is_settled() && reverb_wet_ramp.current() == 0.0);

            if let Some(bus) = ambisonic_bus.as_mut() {
                bus.clear_block();
                if fdn_active {
                    let mut fdn_in = [0.0; BLOCK_LEN];
                    for voice in voices.iter() {
                        if voice.diffuse_gain > 0.0 {
                            for (dst, &s) in fdn_in.iter_mut().zip(voice.diffuse_block.iter()) {
                                *dst += voice.diffuse_gain * s;
                            }
                        }
                    }
                    let mut line_blocks = [[0.0; BLOCK_LEN]; FDN_LINES];
                    for (q, &inp) in fdn_in.iter().enumerate() {
                        let wet = reverb_wet_ramp.next_sample();
                        let lines = fdn_reverb.process_sample_lines(inp);
                        for (i, &lv) in lines.iter().enumerate() {
                            line_blocks[i][q] = lv * wet;
                        }
                    }
                    const INV_SQRT_8: f64 = 0.353_553_390_593_273_8;
                    for (i, block) in line_blocks.iter().enumerate() {
                        bus.encode_mono_block(fdn_ambisonic_direction(i), INV_SQRT_8, block);
                    }
                } else {
                    for voice in voices.iter() {
                        if voice.diffuse_gain > 0.0 {
                            bus.encode_mono_block(
                                voice.diffuse_dir,
                                voice.diffuse_gain,
                                &voice.diffuse_block,
                            );
                        }
                    }
                }
                bus.decode_and_add_block(out_block);
            } else if fdn_active {
                let mut fdn_in = [0.0; BLOCK_LEN];
                for voice in voices.iter() {
                    if voice.diffuse_gain > 0.0 {
                        for (dst, &s) in fdn_in.iter_mut().zip(voice.diffuse_block.iter()) {
                            *dst += voice.diffuse_gain * s;
                        }
                    }
                }
                for (q, dst) in out_block.iter_mut().enumerate() {
                    let wet = reverb_wet_ramp.next_sample();
                    *dst += fdn_reverb.process_sample_stereo(fdn_in[q]) * wet;
                }
            }
        });
    }

    /// Renders `total_frames` stereo frames offline in fixed `128`-frame requests.
    ///
    /// # Errors
    /// Returns [`AudioError`] if `total_frames > MAX_OFFLINE_FRAMES` or `config` is invalid.
    pub fn render_offline(
        sources: Vec<SoundSource>,
        snapshots: Vec<TickSnapshot>,
        total_frames: usize,
        config: RenderConfig,
    ) -> Result<RenderedAudio, AudioError> {
        Self::render_with_callbacks(sources, snapshots, total_frames, &[BLOCK_LEN], config)
    }

    /// Renders `total_frames` stereo frames offline using an optional custom [`HrtfSet`] and
    /// optional listener-wide diffuse [`AmbisonicBus`].
    ///
    /// # Errors
    /// Propagates any [`AudioError`] from [`Self::render_with_callbacks_and_hrtf`].
    pub fn render_offline_with_hrtf(
        sources: Vec<SoundSource>,
        snapshots: Vec<TickSnapshot>,
        total_frames: usize,
        config: RenderConfig,
        custom_hrtf: Option<Arc<HrtfSet>>,
        diffuse_order: Option<AmbisonicOrder>,
    ) -> Result<RenderedAudio, AudioError> {
        Self::render_with_callbacks_and_hrtf(
            sources,
            snapshots,
            total_frames,
            &[BLOCK_LEN],
            config,
            custom_hrtf,
            diffuse_order,
        )
    }

    /// Renders `total_frames` stereo frames by driving [`Self::render_callback`] with the cycling
    /// sequence `callback_sizes` (for example `&[1]`, `&[64]`, `&[480]`, `&[1500]` or a random
    /// sequence in `1 ..= 1 500`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `total_frames > MAX_OFFLINE_FRAMES`, `callback_sizes` is empty or
    /// contains `0`, `sources.len() > MAX_SOURCES`, or `config` fails validation.
    pub fn render_with_callbacks(
        sources: Vec<SoundSource>,
        snapshots: Vec<TickSnapshot>,
        total_frames: usize,
        callback_sizes: &[usize],
        config: RenderConfig,
    ) -> Result<RenderedAudio, AudioError> {
        Self::render_with_callbacks_and_hrtf(
            sources,
            snapshots,
            total_frames,
            callback_sizes,
            config,
            None,
            None,
        )
    }

    /// Renders `total_frames` stereo frames across `callback_sizes` with an optional custom
    /// [`HrtfSet`] and diffuse [`AmbisonicBus`].
    ///
    /// # Errors
    /// Returns [`AudioError`] if `total_frames > MAX_OFFLINE_FRAMES`, `callback_sizes` is empty or
    /// contains `0`, `sources.len() > MAX_SOURCES`, or `config` / `custom_hrtf` fails validation.
    pub fn render_with_callbacks_and_hrtf(
        sources: Vec<SoundSource>,
        snapshots: Vec<TickSnapshot>,
        total_frames: usize,
        callback_sizes: &[usize],
        config: RenderConfig,
        custom_hrtf: Option<Arc<HrtfSet>>,
        diffuse_order: Option<AmbisonicOrder>,
    ) -> Result<RenderedAudio, AudioError> {
        if total_frames > MAX_OFFLINE_FRAMES {
            return Err(AudioError::TooManyFrames {
                requested_frames: total_frames,
                max_frames: MAX_OFFLINE_FRAMES,
            });
        }
        if callback_sizes.is_empty() || callback_sizes.contains(&0) {
            return Err(AudioError::InvalidCallbackSizes);
        }
        let mut renderer = Self::try_with_hrtf_and_ambisonics(sources, config, custom_hrtf, diffuse_order)?;
        for snap in snapshots {
            renderer.try_submit_snapshot(snap)?;
        }

        let mut frames = vec![StereoFrame::ZERO; total_frames];
        let mut drawn = 0usize;
        let mut cb_idx = 0usize;
        while drawn < total_frames {
            let ask = callback_sizes[cb_idx % callback_sizes.len()].min(total_frames - drawn);
            cb_idx += 1;
            renderer.render_callback(&mut frames[drawn..drawn + ask]);
            drawn += ask;
        }

        let mut left = Vec::with_capacity(total_frames);
        let mut right = Vec::with_capacity(total_frames);
        for f in frames {
            left.push(f.left);
            right.push(f.right);
        }
        Ok(RenderedAudio {
            sample_rate_hz: config.sample_rate_hz,
            left,
            right,
            late_ticks: renderer.late_ticks,
        })
    }

    /// Control-arm offline renderer for `SA-6` tests: runs the full `R1` stereo voice pipeline with
    /// an unrestricted ramp duration (`0` for a step or `< 30 ms` for sub-threshold ramp splatter
    /// controls) while production [`Self::try_new`] / [`Self::render_offline`] refuse `< 30 ms`.
    #[cfg(test)]
    pub(crate) fn render_offline_unclamped_ramp(
        sources: Vec<SoundSource>,
        snapshots: Vec<TickSnapshot>,
        total_frames: usize,
        unclamped_ramp_samples: usize,
        base_config: RenderConfig,
    ) -> Result<RenderedAudio, AudioError> {
        let valid_cfg = RenderConfig { ramp_samples: crate::MIN_RAMP_SAMPLES, ..base_config };
        let mut renderer = Self::try_new(sources, valid_cfg)?;
        for voice in &mut renderer.voices {
            voice.gain_ramp = Ramp::unclamped(1.0, unclamped_ramp_samples);
            voice.band_ramps = [Ramp::unclamped(1.0, unclamped_ramp_samples); EAR_BANDS];
            voice.pan_ramp = Ramp::unclamped(0.0, unclamped_ramp_samples);
            voice.left_shelf_ramps = [Ramp::unclamped(CENTRE_EAR_GAIN, unclamped_ramp_samples); 3];
            voice.right_shelf_ramps = [Ramp::unclamped(CENTRE_EAR_GAIN, unclamped_ramp_samples); 3];
            let tap_len = renderer.hrtf_ctx.hrtf.tap_count();
            voice.diff.dsp.unclamp_ramps(unclamped_ramp_samples, tap_len);
            for slot in &mut voice.echo_taps {
                slot.dsp.unclamp_ramps(unclamped_ramp_samples, tap_len);
            }
            if unclamped_ramp_samples < crate::MIN_RAMP_SAMPLES {
                *voice.hrir_convolver = HrirConvolver::unclamped(tap_len, unclamped_ramp_samples);
            }
        }
        renderer.reverb_wet_ramp = Ramp::unclamped(0.0, unclamped_ramp_samples);
        for snap in snapshots {
            renderer.try_submit_snapshot(snap)?;
        }
        let mut frames = vec![StereoFrame::ZERO; total_frames];
        renderer.render_callback(&mut frames);
        let mut left = Vec::with_capacity(total_frames);
        let mut right = Vec::with_capacity(total_frames);
        for f in frames {
            left.push(f.left);
            right.push(f.right);
        }
        Ok(RenderedAudio {
            sample_rate_hz: valid_cfg.sample_rate_hz,
            left,
            right,
            late_ticks: renderer.late_ticks,
        })
    }
}

/// Summary returned by [`verify_byte_identity`] (`SA-7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteIdentityReport {
    /// FNV-1a 64-bit digest of the reference IEEE-754 `f64` interleaved byte stream.
    pub f64_digest: u64,
    /// FNV-1a 64-bit digest of the reference 24-bit RIFF/WAVE byte stream.
    pub wav24_digest: u64,
    /// Number of independent callback/thread configurations compared against the reference.
    pub runs_compared: usize,
    /// Total count of differing `f64` bytes across all compared runs (`0` when byte-identical).
    pub differing_f64_bytes: usize,
    /// Total count of differing 24-bit WAV bytes across all compared runs (`0` when
    /// byte-identical).
    pub differing_wav_bytes: usize,
}

/// Runs the `SA-7` byte-identity matrix on `(sources, snapshots, total_frames, base_config)`:
/// - two independent offline runs,
/// - fixed callback sizes `1, 7, 64, 128, 480, 1 000, 1 500`,
/// - a keyed sequence of `64` pseudo-random callback sizes in `1 ..= 1 500`, and
/// - `1, 2, 6` worker threads.
///
/// Counts any byte discrepancy against the first single-thread offline run.
///
/// # Errors
/// Propagates any [`AudioError`] from [`AudioRenderer::render_with_callbacks`].
pub fn verify_byte_identity(
    sources: &[SoundSource],
    snapshots: &[TickSnapshot],
    total_frames: usize,
    base_config: RenderConfig,
) -> Result<ByteIdentityReport, AudioError> {
    verify_byte_identity_with_hrtf(sources, snapshots, total_frames, base_config, None, None)
}

/// Runs the `SA-7` byte-identity matrix (`10` runs across callback sizes `1 ..= 1 500` and
/// `1, 2, 6` worker threads) with an optional custom [`HrtfSet`] and listener-wide diffuse
/// [`AmbisonicBus`].
///
/// # Errors
/// Propagates any [`AudioError`] from [`AudioRenderer::render_with_callbacks_and_hrtf`].
pub fn verify_byte_identity_with_hrtf(
    sources: &[SoundSource],
    snapshots: &[TickSnapshot],
    total_frames: usize,
    base_config: RenderConfig,
    custom_hrtf: Option<Arc<HrtfSet>>,
    diffuse_order: Option<AmbisonicOrder>,
) -> Result<ByteIdentityReport, AudioError> {
    let mut cfg_1 = base_config;
    cfg_1.threads = 1;
    let reference = AudioRenderer::render_offline_with_hrtf(
        sources.to_vec(),
        snapshots.to_vec(),
        total_frames,
        cfg_1,
        custom_hrtf.clone(),
        diffuse_order,
    )?;
    let ref_f64 = reference.to_f64_le_bytes();
    let ref_wav = reference.to_wav_pcm24_bytes();

    let mut random_cbs = Vec::with_capacity(64);
    for k in 0..64u64 {
        let sz = 1 + (keyed(2026, 77, 0, k) % 1_500) as usize;
        random_cbs.push(sz);
    }

    let fixed_schedules: &[&[usize]] = &[
        &[128], // second identical offline run
        &[1],
        &[7],
        &[64],
        &[480],
        &[1_000],
        &[1_500],
        &random_cbs,
    ];

    let mut runs_compared = 0usize;
    let mut differing_f64_bytes = 0usize;
    let mut differing_wav_bytes = 0usize;

    for cbs in fixed_schedules {
        let run = AudioRenderer::render_with_callbacks_and_hrtf(
            sources.to_vec(),
            snapshots.to_vec(),
            total_frames,
            cbs,
            cfg_1,
            custom_hrtf.clone(),
            diffuse_order,
        )?;
        differing_f64_bytes += count_diff_bytes(&ref_f64, &run.to_f64_le_bytes());
        differing_wav_bytes += count_diff_bytes(&ref_wav, &run.to_wav_pcm24_bytes());
        runs_compared += 1;
    }

    for threads in [2usize, 6usize] {
        let mut cfg_t = base_config;
        cfg_t.threads = threads;
        let run = AudioRenderer::render_with_callbacks_and_hrtf(
            sources.to_vec(),
            snapshots.to_vec(),
            total_frames,
            &random_cbs,
            cfg_t,
            custom_hrtf.clone(),
            diffuse_order,
        )?;
        differing_f64_bytes += count_diff_bytes(&ref_f64, &run.to_f64_le_bytes());
        differing_wav_bytes += count_diff_bytes(&ref_wav, &run.to_wav_pcm24_bytes());
        runs_compared += 1;
    }

    Ok(ByteIdentityReport {
        f64_digest: fnv1a_64(&ref_f64),
        wav24_digest: fnv1a_64(&ref_wav),
        runs_compared,
        differing_f64_bytes,
        differing_wav_bytes,
    })
}

fn count_diff_bytes(a: &[u8], b: &[u8]) -> usize {
    let common = a.len().min(b.len());
    let mut diff = a.len().abs_diff(b.len());
    for i in 0..common {
        if a[i] != b[i] {
            diff += 1;
        }
    }
    diff
}
