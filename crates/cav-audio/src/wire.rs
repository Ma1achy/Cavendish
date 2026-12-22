//! Deterministic little-endian binary wire codec for tick-keyed `postMessage` transport between
//! the control plane and an isolated Web Audio `AudioWorklet` Wasm instance (no
//! `SharedArrayBuffer`, `TASK-S31-09`, `docs/research/audio.md` §§3.4, 6.1).
//!
//! Every `f64` is encoded verbatim via IEEE-754 `to_le_bytes` / `from_le_bytes` (`0` ulp loss),
//! and every variable-length collection is bounds-checked against `S2.md` §3.1 (`A33`) caps
//! before allocation.

use cav_core::maths::{Pose, Quat, Vec3};

use crate::{
    AmbisonicOrder, AudificationConfig, AudificationInterpolation, Audifier, AudioError, AudioEvent,
    AudioRenderer, BLOCKS_PER_TICK, BandFilterKind, BinauralParams, BinauralSpatialiser,
    CONTROL_TICK_SAMPLES, ControlTick, DelayKind, DiffractionParams, Directivity, EAR_BANDS, EarconKind,
    EchoTapParams, FootstepSurface, FootstepTransientSpec, GainLaw, Generator, HrtfInterpolation,
    INFRA_BANDS, MAX_AUDIFICATION_READINGS, MAX_DELAY_SAMPLES, MAX_ECHO_TAPS, MAX_SAMPLE_TABLE_LEN,
    MAX_SOURCES, QualityRung, RenderConfig, ReverbParams, SAMPLE_RATE_HZ, SonificationBus,
    SonificationSettings, SoundSource, SourceAttachment, SourceId, SourceParams, StereoFrame, TickSnapshot,
    TonePartial, TransientMixer,
};

/// 4-byte wire magic (`"CAVA"`).
pub const AUDIO_WIRE_MAGIC: [u8; 4] = *b"CAVA";

/// Current wire protocol version (`1`).
pub const AUDIO_WIRE_VERSION: u8 = 1;

/// Maximum wire payload accepted by [`decode_message`] (`32 MiB`, `A33`).
pub const MAX_WIRE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum partials permitted in one [`Generator::MultiTone`] over the wire (`A33`).
pub const MAX_WIRE_PARTIALS: usize = 256;

/// Maximum [`AudioEvent`]s permitted in one [`TickSnapshot`] over the wire (`A33`).
pub const MAX_WIRE_EVENTS: usize = 4_096;

/// Fixed encoded byte length of [`AudioWireStatus`].
pub const AUDIO_STATUS_BYTES: usize = 40;

const TAG_INSTALL_SCENE: u8 = 1;
const TAG_SNAPSHOT: u8 = 2;
const TAG_SET_MASTER_GAIN: u8 = 3;
const TAG_STOP: u8 = 4;
const TAG_STATUS: u8 = 5;
const TAG_SET_SONIFICATION: u8 = 6;
const TAG_TRIGGER_EARCON_NOW: u8 = 7;
const TAG_SET_AUDIFIER: u8 = 8;
const TAG_TRIGGER_FOOTSTEP: u8 = 9;

/// Control-plane -> audio-plane message transferred via `postMessage` without shared memory.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioWireMessage {
    /// Installs a scene's [`SoundSource`] set and [`RenderConfig`] for `epoch` on the worklet
    /// instance.
    InstallScene {
        /// Monotonic scene-voice epoch (`>= 1`).
        epoch: u64,
        /// Renderer configuration (`threads` is forced to `1` inside the worklet).
        config: RenderConfig,
        /// Optional listener-wide diffuse ambisonic bus order (`R3`).
        diffuse_order: Option<AmbisonicOrder>,
        /// Validated scene sound sources.
        sources: Vec<SoundSource>,
    },
    /// Delivers one tick-keyed [`TickSnapshot`] (`1 024` samples) for `epoch`.
    Snapshot {
        /// Target scene-voice epoch (stale epochs are discarded).
        epoch: u64,
        /// Control-tick snapshot.
        snapshot: Box<TickSnapshot>,
    },
    /// Sets linear master gain (`>= 0.0`) on the worklet output stage.
    SetMasterGain(f64),
    /// Stops playback and drops the active [`AudioRenderer`] inside the worklet.
    Stop,
    /// Updates non-physical [`SonificationSettings`] on the worklet's dedicated [`SonificationBus`].
    SetSonification(SonificationSettings),
    /// Triggers one discrete [`EarconKind`] cue immediately at the worklet's live cursor.
    TriggerEarconNow {
        /// Earcon category.
        kind: EarconKind,
        /// Linear peak gain in `[0.0, 1.0]`.
        gain: f64,
        /// Equal-power stereo pan in `[-1.0, 1.0]`.
        pan: f64,
    },
    /// Installs or clears an [`Audifier`] reading buffer on the worklet's [`SonificationBus`].
    SetAudifier(Option<Box<Audifier>>),
    /// Triggers one physical interactive footstep or landing transient on the audio plane.
    TriggerFootstep(FootstepTransientSpec),
}

/// Audio-plane -> control-plane progress report posted from the `AudioWorklet` over `MessagePort`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioWireStatus {
    /// Active scene-voice epoch on the audio plane (`0` when stopped).
    pub active_epoch: u64,
    /// Total stereo frames rendered by the active epoch.
    pub played_samples: u64,
    /// Sample index at which the next `128`-frame block starts.
    pub next_block_sample: u64,
    /// Total late control ticks detected by the active epoch.
    pub late_ticks: u64,
}

/// Stateful audio-plane engine hosted inside an `AudioWorkletProcessor` (or tested natively).
#[derive(Debug)]
pub struct WorkletAudioEngine {
    sample_rate_hz: u32,
    renderer: Option<AudioRenderer>,
    sonify_bus: SonificationBus,
    transient_mixer: TransientMixer,
    active_epoch: u64,
    master_gain: f64,
    played_samples: u64,
    world_scratch: Vec<StereoFrame>,
    sonify_scratch: Vec<StereoFrame>,
    scratch: Vec<StereoFrame>,
    last_reported_epoch: u64,
    last_reported_tick_bucket: u64,
    last_reported_late_ticks: u64,
}

impl WorkletAudioEngine {
    /// Creates an idle audio-plane engine configured for `sample_rate_hz` (`48 000 Hz` default).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn try_new(sample_rate_hz: u32) -> Result<Self, AudioError> {
        let sonify_bus = SonificationBus::try_new_preallocated(sample_rate_hz)?;
        let transient_mixer = TransientMixer::try_new(sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            renderer: None,
            sonify_bus,
            transient_mixer,
            active_epoch: 0,
            master_gain: 1.0,
            played_samples: 0,
            world_scratch: vec![StereoFrame::ZERO; 4_096],
            sonify_scratch: vec![StereoFrame::ZERO; 4_096],
            scratch: vec![StereoFrame::ZERO; 4_096],
            last_reported_epoch: 0,
            last_reported_tick_bucket: 0,
            last_reported_late_ticks: 0,
        })
    }

    /// Configured audio-plane sample rate, hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Active scene-voice epoch (`0` before [`AudioWireMessage::InstallScene`] or after `Stop`).
    #[must_use]
    pub const fn active_epoch(&self) -> u64 {
        self.active_epoch
    }

    /// Linear master output gain (`>= 0.0`).
    #[must_use]
    pub const fn master_gain(&self) -> f64 {
        self.master_gain
    }

    /// Current status snapshot of the audio plane.
    #[must_use]
    pub fn status(&self) -> AudioWireStatus {
        match self.renderer.as_ref() {
            Some(r) => AudioWireStatus {
                active_epoch: self.active_epoch,
                played_samples: self.played_samples,
                next_block_sample: r.next_block_sample(),
                late_ticks: r.late_tick_count(),
            },
            None => AudioWireStatus::default(),
        }
    }

    /// Decodes and applies one wire message payload received via `MessagePort.onmessage`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if the message bytes are corrupt, exceed caps, or fail renderer
    /// validation.
    pub fn apply_wire_bytes(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        let msg = decode_message(bytes)?;
        self.apply_message(msg)
    }

    /// Applies one decoded [`AudioWireMessage`].
    ///
    /// # Errors
    /// Propagates validation errors from [`AudioRenderer::try_with_hrtf_and_ambisonics`] or
    /// [`AudioRenderer::try_submit_snapshot`].
    pub fn apply_message(&mut self, msg: AudioWireMessage) -> Result<(), AudioError> {
        match msg {
            AudioWireMessage::InstallScene { epoch, mut config, diffuse_order, sources } => {
                config.threads = 1;
                let renderer =
                    AudioRenderer::try_with_hrtf_and_ambisonics(sources, config, None, diffuse_order)?;
                self.renderer = Some(renderer);
                self.active_epoch = epoch;
                self.played_samples = 0;
                self.last_reported_epoch = epoch;
                self.last_reported_tick_bucket = 0;
                self.last_reported_late_ticks = 0;
                Ok(())
            }
            AudioWireMessage::Snapshot { epoch, snapshot } => {
                if epoch == self.active_epoch
                    && let Some(renderer) = self.renderer.as_mut()
                {
                    renderer.try_submit_snapshot(*snapshot)?;
                }
                Ok(())
            }
            AudioWireMessage::SetMasterGain(gain) => {
                if gain.is_finite() && gain >= 0.0 {
                    self.master_gain = gain;
                }
                Ok(())
            }
            AudioWireMessage::Stop => {
                self.renderer = None;
                self.active_epoch = 0;
                self.played_samples = 0;
                self.last_reported_epoch = 0;
                self.last_reported_tick_bucket = 0;
                self.last_reported_late_ticks = 0;
                Ok(())
            }
            AudioWireMessage::SetSonification(settings) => self.sonify_bus.apply_settings(settings),
            AudioWireMessage::TriggerEarconNow { kind, gain, pan } => {
                self.sonify_bus.trigger_earcon_now(kind, gain, pan)
            }
            AudioWireMessage::SetAudifier(audifier) => {
                self.sonify_bus.set_audifier(audifier.map(|b| *b));
                Ok(())
            }
            AudioWireMessage::TriggerFootstep(spec) => {
                self.transient_mixer.trigger(&spec);
                Ok(())
            }
        }
    }

    /// Renders `frame_count` stereo frames directly without `f32` quantisation (for deterministic
    /// `SA-7` wire verification).
    pub fn pull_frames(&mut self, frame_count: usize) -> (&[StereoFrame], f64) {
        if frame_count > self.scratch.len() {
            self.scratch.resize(frame_count, StereoFrame::ZERO);
            self.world_scratch.resize(frame_count, StereoFrame::ZERO);
            self.sonify_scratch.resize(frame_count, StereoFrame::ZERO);
        }
        let world_buf = &mut self.world_scratch[..frame_count];
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.render_callback(world_buf);
            self.played_samples = self.played_samples.saturating_add(frame_count as u64);
        } else {
            world_buf.fill(StereoFrame::ZERO);
        }
        self.transient_mixer.render_add(world_buf);
        let buf = &mut self.scratch[..frame_count];
        if self.sonify_bus.is_active() {
            let sonify_buf = &mut self.sonify_scratch[..frame_count];
            self.sonify_bus.render_callback(sonify_buf);
            self.sonify_bus.prune_completed_earcons();
            SonificationBus::mix_with_world_for_dac(world_buf, sonify_buf, buf);
        } else {
            buf.copy_from_slice(world_buf);
        }
        (buf, self.master_gain)
    }

    /// Renders one Web Audio quantum into planar `f32` channel buffers (`left`, optional `right`),
    /// returning `Some(status)` whenever a control-tick boundary, epoch change, or new late tick
    /// should be reported back to the control plane.
    pub fn process_planar_f32(
        &mut self,
        left: &mut [f32],
        right: Option<&mut [f32]>,
    ) -> Option<AudioWireStatus> {
        let frame_count = match &right {
            Some(r) => left.len().min(r.len()),
            None => left.len(),
        };
        if (self.renderer.is_none()
            && !self.sonify_bus.is_active()
            && !self.transient_mixer.has_active_voices())
            || frame_count == 0
        {
            left.fill(0.0);
            if let Some(r) = right {
                r.fill(0.0);
            }
            return None;
        }
        if frame_count > self.scratch.len() {
            self.scratch.resize(frame_count, StereoFrame::ZERO);
            self.world_scratch.resize(frame_count, StereoFrame::ZERO);
            self.sonify_scratch.resize(frame_count, StereoFrame::ZERO);
        }
        let gain = self.master_gain;
        let world_buf = &mut self.world_scratch[..frame_count];
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.render_callback(world_buf);
            self.played_samples = self.played_samples.saturating_add(frame_count as u64);
        } else {
            world_buf.fill(StereoFrame::ZERO);
        }
        self.transient_mixer.render_add(world_buf);
        let buf = &mut self.scratch[..frame_count];
        if self.sonify_bus.is_active() {
            let sonify_buf = &mut self.sonify_scratch[..frame_count];
            self.sonify_bus.render_callback(sonify_buf);
            self.sonify_bus.prune_completed_earcons();
            SonificationBus::mix_with_world_for_dac(world_buf, sonify_buf, buf);
        } else {
            buf.copy_from_slice(world_buf);
        }

        match right {
            Some(r_out) => {
                for i in 0..frame_count {
                    left[i] = sanitise_f32(buf[i].left, gain);
                    r_out[i] = sanitise_f32(buf[i].right, gain);
                }
                for extra in &mut left[frame_count..] {
                    *extra = 0.0;
                }
                for extra in &mut r_out[frame_count..] {
                    *extra = 0.0;
                }
            }
            None => {
                for (i, dst) in left[..frame_count].iter_mut().enumerate() {
                    let l = sanitise_f64(buf[i].left, gain);
                    let r = sanitise_f64(buf[i].right, gain);
                    *dst = (0.5 * (l + r)) as f32;
                }
                for extra in &mut left[frame_count..] {
                    *extra = 0.0;
                }
            }
        }

        let status = self.status();
        let tick_bucket = status.played_samples / CONTROL_TICK_SAMPLES;
        if status.active_epoch != self.last_reported_epoch
            || status.late_ticks != self.last_reported_late_ticks
            || tick_bucket != self.last_reported_tick_bucket
        {
            self.last_reported_epoch = status.active_epoch;
            self.last_reported_tick_bucket = tick_bucket;
            self.last_reported_late_ticks = status.late_ticks;
            Some(status)
        } else {
            None
        }
    }

    /// Borrowed reference to the active [`AudioRenderer`], if installed.
    #[must_use]
    pub const fn renderer(&self) -> Option<&AudioRenderer> {
        self.renderer.as_ref()
    }

    /// Borrowed reference to the dedicated [`SonificationBus`].
    #[must_use]
    pub const fn sonification_bus(&self) -> &SonificationBus {
        &self.sonify_bus
    }
}

#[inline]
fn sanitise_f64(sample: f64, master_gain: f64) -> f64 {
    let g = if master_gain.is_finite() && master_gain >= 0.0 { master_gain } else { 0.0 };
    let scaled = sample * g;
    if scaled.is_finite() { scaled.clamp(-1.0, 1.0) } else { 0.0 }
}

#[inline]
fn sanitise_f32(sample: f64, master_gain: f64) -> f32 {
    sanitise_f64(sample, master_gain) as f32
}

/// Encodes one [`AudioWireMessage`] into little-endian wire bytes.
///
/// # Errors
/// Returns [`AudioError`] if the encoded message would exceed [`MAX_WIRE_BYTES`] or contains more
/// than [`MAX_SOURCES`] / [`MAX_ECHO_TAPS`] / [`MAX_WIRE_EVENTS`].
pub fn encode_message(msg: &AudioWireMessage) -> Result<Vec<u8>, AudioError> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&AUDIO_WIRE_MAGIC);
    out.push(AUDIO_WIRE_VERSION);
    match msg {
        AudioWireMessage::InstallScene { epoch, config, diffuse_order, sources } => {
            if sources.len() > MAX_SOURCES {
                return Err(AudioError::TooManySources { count: sources.len(), max: MAX_SOURCES });
            }
            out.push(TAG_INSTALL_SCENE);
            push_u64(&mut out, *epoch);
            encode_render_config(&mut out, config);
            out.push(match diffuse_order {
                None => 0,
                Some(AmbisonicOrder::Order1) => 1,
                Some(AmbisonicOrder::Order2) => 2,
                Some(AmbisonicOrder::Order3) => 3,
            });
            push_u32(&mut out, sources.len() as u32);
            for src in sources {
                encode_source(&mut out, src)?;
            }
        }
        AudioWireMessage::Snapshot { epoch, snapshot } => {
            if snapshot.sources.len() > MAX_SOURCES {
                return Err(AudioError::TooManySources { count: snapshot.sources.len(), max: MAX_SOURCES });
            }
            if snapshot.events.len() > MAX_WIRE_EVENTS {
                return Err(AudioError::InvalidAirMedium {
                    field: "wire_events",
                    value: snapshot.events.len() as f64,
                });
            }
            out.push(TAG_SNAPSHOT);
            push_u64(&mut out, *epoch);
            push_u64(&mut out, snapshot.tick.0);
            encode_pose(&mut out, snapshot.listener_pose);
            push_u32(&mut out, snapshot.sources.len() as u32);
            for params in &snapshot.sources {
                encode_source_params(&mut out, params)?;
            }
            push_u32(&mut out, snapshot.events.len() as u32);
            for ev in &snapshot.events {
                encode_event(&mut out, *ev);
            }
            match &snapshot.reverb {
                None => out.push(0),
                Some(rev) => {
                    out.push(1);
                    encode_reverb(&mut out, rev);
                }
            }
        }
        AudioWireMessage::SetMasterGain(gain) => {
            out.push(TAG_SET_MASTER_GAIN);
            push_f64(&mut out, *gain);
        }
        AudioWireMessage::Stop => {
            out.push(TAG_STOP);
        }
        AudioWireMessage::SetSonification(s) => {
            out.push(TAG_SET_SONIFICATION);
            out.push(u8::from(s.enabled));
            out.push(u8::from(s.audification_enabled));
            out.push(u8::from(s.earcons_enabled));
            push_f64(&mut out, s.compression);
            push_f64(&mut out, s.gain);
            push_f64(&mut out, s.pan);
        }
        AudioWireMessage::TriggerEarconNow { kind, gain, pan } => {
            out.push(TAG_TRIGGER_EARCON_NOW);
            out.push(match kind {
                EarconKind::ShotTick => 0,
                EarconKind::LockAcquired => 1,
                EarconKind::ThresholdCrossing => 2,
                EarconKind::Warning => 3,
                EarconKind::ReadingUpdate => 4,
            });
            push_f64(&mut out, *gain);
            push_f64(&mut out, *pan);
        }
        AudioWireMessage::SetAudifier(audifier) => {
            out.push(TAG_SET_AUDIFIER);
            match audifier {
                None => out.push(0),
                Some(aud) => {
                    let samples = aud.prepared_samples();
                    if samples.len() > MAX_AUDIFICATION_READINGS {
                        return Err(AudioError::SampleTableTooLong {
                            len: samples.len(),
                            max_len: MAX_AUDIFICATION_READINGS,
                        });
                    }
                    out.push(1);
                    let cfg = aud.config();
                    push_f64(&mut out, cfg.reading_sample_rate_hz);
                    push_u32(&mut out, cfg.audio_sample_rate_hz);
                    push_f64(&mut out, cfg.compression);
                    out.push(u8::from(cfg.remove_dc));
                    out.push(u8::from(cfg.normalise_peak));
                    push_f64(&mut out, cfg.gain);
                    push_u64(&mut out, cfg.edge_ramp_samples as u64);
                    out.push(match cfg.interpolation {
                        AudificationInterpolation::Cubic => 0,
                        AudificationInterpolation::Sinc16 => 1,
                    });
                    out.push(u8::from(cfg.looping));
                    push_u32(&mut out, samples.len() as u32);
                    for &v in samples {
                        push_f64(&mut out, v);
                    }
                }
            }
        }
        AudioWireMessage::TriggerFootstep(spec) => {
            spec.validate()?;
            out.push(TAG_TRIGGER_FOOTSTEP);
            out.push(spec.surface.tag());
            push_f64(&mut out, spec.impact_speed_mps);
            push_u32(&mut out, spec.wetness.to_bits());
            out.push(u8::from(spec.is_landing));
            out.push(u8::from(spec.is_left));
            push_u64(&mut out, spec.step_index);
            push_f64(&mut out, spec.pan);
            push_f64(&mut out, spec.gain);
        }
    }
    if out.len() > MAX_WIRE_BYTES {
        return Err(AudioError::InvalidHrtfDataset { reason: "audio wire message exceeds MAX_WIRE_BYTES" });
    }
    Ok(out)
}

/// Decodes one [`AudioWireMessage`] from little-endian wire bytes.
///
/// # Errors
/// Returns [`AudioError`] if the header, tag, length caps, or embedded fields are invalid.
pub fn decode_message(bytes: &[u8]) -> Result<AudioWireMessage, AudioError> {
    if bytes.len() > MAX_WIRE_BYTES {
        return Err(AudioError::InvalidHrtfDataset { reason: "audio wire message exceeds MAX_WIRE_BYTES" });
    }
    let mut r = Reader::new(bytes);
    if r.read_array::<4>()? != AUDIO_WIRE_MAGIC {
        return Err(AudioError::InvalidHrtfDataset { reason: "invalid audio wire magic" });
    }
    if r.read_u8()? != AUDIO_WIRE_VERSION {
        return Err(AudioError::InvalidHrtfDataset { reason: "unsupported audio wire version" });
    }
    let tag = r.read_u8()?;
    let msg = match tag {
        TAG_INSTALL_SCENE => {
            let epoch = r.read_u64()?;
            let config = decode_render_config(&mut r)?;
            let diffuse_order = match r.read_u8()? {
                0 => None,
                1 => Some(AmbisonicOrder::Order1),
                2 => Some(AmbisonicOrder::Order2),
                3 => Some(AmbisonicOrder::Order3),
                _ => {
                    return Err(AudioError::InvalidHrtfDataset { reason: "invalid ambisonic order tag" });
                }
            };
            let count = r.read_u32()? as usize;
            if count > MAX_SOURCES {
                return Err(AudioError::TooManySources { count, max: MAX_SOURCES });
            }
            let mut sources = Vec::with_capacity(count);
            for _ in 0..count {
                sources.push(decode_source(&mut r)?);
            }
            AudioWireMessage::InstallScene { epoch, config, diffuse_order, sources }
        }
        TAG_SNAPSHOT => {
            let epoch = r.read_u64()?;
            let tick = ControlTick(r.read_u64()?);
            let listener_pose = decode_pose(&mut r)?;
            let src_count = r.read_u32()? as usize;
            if src_count > MAX_SOURCES {
                return Err(AudioError::TooManySources { count: src_count, max: MAX_SOURCES });
            }
            let mut sources = Vec::with_capacity(src_count);
            for _ in 0..src_count {
                sources.push(decode_source_params(&mut r)?);
            }
            let ev_count = r.read_u32()? as usize;
            if ev_count > MAX_WIRE_EVENTS {
                return Err(AudioError::InvalidAirMedium { field: "wire_events", value: ev_count as f64 });
            }
            let mut events = Vec::with_capacity(ev_count);
            for _ in 0..ev_count {
                events.push(decode_event(&mut r)?);
            }
            let reverb = match r.read_u8()? {
                0 => None,
                1 => Some(decode_reverb(&mut r)?),
                _ => {
                    return Err(AudioError::InvalidHrtfDataset { reason: "invalid reverb presence flag" });
                }
            };
            AudioWireMessage::Snapshot {
                epoch,
                snapshot: Box::new(TickSnapshot { tick, listener_pose, sources, events, reverb }),
            }
        }
        TAG_SET_MASTER_GAIN => AudioWireMessage::SetMasterGain(r.read_f64()?),
        TAG_STOP => AudioWireMessage::Stop,
        TAG_SET_SONIFICATION => {
            let settings = SonificationSettings {
                enabled: r.read_bool()?,
                audification_enabled: r.read_bool()?,
                earcons_enabled: r.read_bool()?,
                compression: r.read_f64()?,
                gain: r.read_f64()?,
                pan: r.read_f64()?,
            };
            settings.validate()?;
            AudioWireMessage::SetSonification(settings)
        }
        TAG_TRIGGER_EARCON_NOW => {
            let kind = match r.read_u8()? {
                0 => EarconKind::ShotTick,
                1 => EarconKind::LockAcquired,
                2 => EarconKind::ThresholdCrossing,
                3 => EarconKind::Warning,
                4 => EarconKind::ReadingUpdate,
                _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid earcon kind tag" }),
            };
            let gain = r.read_f64()?;
            let pan = r.read_f64()?;
            AudioWireMessage::TriggerEarconNow { kind, gain, pan }
        }
        TAG_SET_AUDIFIER => match r.read_u8()? {
            0 => AudioWireMessage::SetAudifier(None),
            1 => {
                let reading_sample_rate_hz = r.read_f64()?;
                let audio_sample_rate_hz = r.read_u32()?;
                let compression = r.read_f64()?;
                let remove_dc = r.read_bool()?;
                let normalise_peak = r.read_bool()?;
                let gain = r.read_f64()?;
                let edge_ramp_samples = r.read_u64()? as usize;
                let interpolation = match r.read_u8()? {
                    0 => AudificationInterpolation::Cubic,
                    1 => AudificationInterpolation::Sinc16,
                    _ => {
                        return Err(AudioError::InvalidHrtfDataset {
                            reason: "invalid audification interpolation tag",
                        });
                    }
                };
                let looping = r.read_bool()?;
                let count = r.read_u32()? as usize;
                if count > MAX_AUDIFICATION_READINGS {
                    return Err(AudioError::SampleTableTooLong {
                        len: count,
                        max_len: MAX_AUDIFICATION_READINGS,
                    });
                }
                let needed_bytes = count
                    .checked_mul(8)
                    .ok_or(AudioError::InvalidHrtfDataset { reason: "truncated audifier sample buffer" })?;
                if r.remaining() < needed_bytes {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: "truncated audifier sample buffer",
                    });
                }
                let mut samples = Vec::with_capacity(count);
                for _ in 0..count {
                    samples.push(r.read_f64()?);
                }
                let cfg = AudificationConfig {
                    reading_sample_rate_hz,
                    audio_sample_rate_hz,
                    compression,
                    remove_dc,
                    normalise_peak,
                    gain,
                    edge_ramp_samples,
                    interpolation,
                    looping,
                };
                let aud = Audifier::from_prepared(samples, cfg)?;
                AudioWireMessage::SetAudifier(Some(Box::new(aud)))
            }
            _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid audifier presence tag" }),
        },
        TAG_TRIGGER_FOOTSTEP => {
            let tag_s = r.read_u8()?;
            let surface = FootstepSurface::from_tag(tag_s)
                .ok_or(AudioError::InvalidHrtfDataset { reason: "invalid footstep surface tag" })?;
            let impact_speed_mps = r.read_f64()?;
            let wetness = f32::from_bits(r.read_u32()?);
            let is_landing = r.read_bool()?;
            let is_left = r.read_bool()?;
            let step_index = r.read_u64()?;
            let pan = r.read_f64()?;
            let gain = r.read_f64()?;
            let spec = FootstepTransientSpec {
                surface,
                impact_speed_mps,
                wetness,
                is_landing,
                is_left,
                step_index,
                pan,
                gain,
            };
            spec.validate()?;
            AudioWireMessage::TriggerFootstep(spec)
        }
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "unknown audio wire message tag" }),
    };
    if !r.is_empty() {
        return Err(AudioError::InvalidHrtfDataset { reason: "trailing bytes in audio wire message" });
    }
    Ok(msg)
}

/// Encodes an [`AudioWireStatus`] into [`AUDIO_STATUS_BYTES`] (`40` bytes) little-endian.
#[must_use]
pub fn encode_status(status: AudioWireStatus) -> [u8; AUDIO_STATUS_BYTES] {
    let mut out = [0u8; AUDIO_STATUS_BYTES];
    out[0..4].copy_from_slice(&AUDIO_WIRE_MAGIC);
    out[4] = AUDIO_WIRE_VERSION;
    out[5] = TAG_STATUS;
    out[8..16].copy_from_slice(&status.active_epoch.to_le_bytes());
    out[16..24].copy_from_slice(&status.played_samples.to_le_bytes());
    out[24..32].copy_from_slice(&status.next_block_sample.to_le_bytes());
    out[32..40].copy_from_slice(&status.late_ticks.to_le_bytes());
    out
}

/// Decodes an [`AudioWireStatus`] from [`AUDIO_STATUS_BYTES`] little-endian bytes.
///
/// # Errors
/// Returns [`AudioError::InvalidHrtfDataset`] on invalid header or length.
pub fn decode_status(bytes: &[u8]) -> Result<AudioWireStatus, AudioError> {
    if bytes.len() != AUDIO_STATUS_BYTES
        || bytes[0..4] != AUDIO_WIRE_MAGIC
        || bytes[4] != AUDIO_WIRE_VERSION
        || bytes[5] != TAG_STATUS
    {
        return Err(AudioError::InvalidHrtfDataset { reason: "invalid audio wire status frame" });
    }
    let read_u64 = |start: usize| -> u64 {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&bytes[start..start + 8]);
        u64::from_le_bytes(buf)
    };
    Ok(AudioWireStatus {
        active_epoch: read_u64(8),
        played_samples: read_u64(16),
        next_block_sample: read_u64(24),
        late_ticks: read_u64(32),
    })
}

/// Caps [`QualityRung`] for browser execution (`R0`–`R3` supported; `R4` native-only).
#[must_use]
pub const fn is_web_supported_rung(rung: QualityRung) -> bool {
    !matches!(rung, QualityRung::R4)
}

/// Default [`RenderConfig`] matching `SAMPLE_RATE_HZ` (`48 000 Hz`) with `threads = 1` for the
/// worklet audio plane.
#[must_use]
pub const fn worklet_render_config(sample_rate_hz: u32, max_delay_samples: usize) -> RenderConfig {
    let clamped_sr = if sample_rate_hz == 0 { SAMPLE_RATE_HZ } else { sample_rate_hz };
    let clamped_delay =
        if max_delay_samples > MAX_DELAY_SAMPLES { MAX_DELAY_SAMPLES } else { max_delay_samples };
    RenderConfig {
        sample_rate_hz: clamped_sr,
        ramp_samples: crate::min_ramp_samples_for_rate(clamped_sr),
        max_delay_samples: clamped_delay,
        threads: 1,
        track_late_ticks: true,
        band_filter: BandFilterKind::OnePole,
        pre_roll_sources: false,
        max_echo_taps: 0,
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], AudioError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or(AudioError::InvalidHrtfDataset { reason: "truncated audio wire payload" })?;
        if end > self.bytes.len() {
            return Err(AudioError::InvalidHrtfDataset { reason: "truncated audio wire payload" });
        }
        let mut arr = [0u8; N];
        arr.copy_from_slice(&self.bytes[self.pos..end]);
        self.pos = end;
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8, AudioError> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_bool(&mut self) -> Result<bool, AudioError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(AudioError::InvalidHrtfDataset { reason: "invalid boolean in audio wire payload" }),
        }
    }

    fn read_u32(&mut self) -> Result<u32, AudioError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, AudioError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, AudioError> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_f64(&mut self) -> Result<f64, AudioError> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn encode_vec3(out: &mut Vec<u8>, v: Vec3) {
    push_f64(out, v.x);
    push_f64(out, v.y);
    push_f64(out, v.z);
}

fn decode_vec3(r: &mut Reader<'_>) -> Result<Vec3, AudioError> {
    Ok(Vec3::new(r.read_f64()?, r.read_f64()?, r.read_f64()?))
}

fn encode_pose(out: &mut Vec<u8>, p: Pose) {
    encode_vec3(out, p.position);
    push_f64(out, p.rotation.w);
    push_f64(out, p.rotation.x);
    push_f64(out, p.rotation.y);
    push_f64(out, p.rotation.z);
}

fn decode_pose(r: &mut Reader<'_>) -> Result<Pose, AudioError> {
    let position = decode_vec3(r)?;
    let rotation = Quat { w: r.read_f64()?, x: r.read_f64()?, y: r.read_f64()?, z: r.read_f64()? };
    Ok(Pose { position, rotation })
}

fn encode_render_config(out: &mut Vec<u8>, cfg: &RenderConfig) {
    push_u32(out, cfg.sample_rate_hz);
    push_u32(out, cfg.ramp_samples as u32);
    push_u32(out, cfg.max_delay_samples as u32);
    push_u32(out, cfg.threads as u32);
    out.push(u8::from(cfg.track_late_ticks));
    out.push(match cfg.band_filter {
        BandFilterKind::OnePole => 0,
        BandFilterKind::OctaveShelf => 1,
    });
    out.push(u8::from(cfg.pre_roll_sources));
    push_u32(out, cfg.max_echo_taps as u32);
}

fn decode_render_config(r: &mut Reader<'_>) -> Result<RenderConfig, AudioError> {
    let cfg = RenderConfig {
        sample_rate_hz: r.read_u32()?,
        ramp_samples: r.read_u32()? as usize,
        max_delay_samples: r.read_u32()? as usize,
        threads: r.read_u32()? as usize,
        track_late_ticks: r.read_bool()?,
        band_filter: match r.read_u8()? {
            0 => BandFilterKind::OnePole,
            1 => BandFilterKind::OctaveShelf,
            _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid band_filter tag" }),
        },
        pre_roll_sources: r.read_bool()?,
        max_echo_taps: r.read_u32()? as usize,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn encode_source(out: &mut Vec<u8>, src: &SoundSource) -> Result<(), AudioError> {
    push_u64(out, src.id().0);
    match src.attachment() {
        SourceAttachment::World(pose) => {
            out.push(0);
            encode_pose(out, pose);
        }
        SourceAttachment::Body(id) => {
            out.push(1);
            push_u64(out, id);
        }
        SourceAttachment::Emitter(id) => {
            out.push(2);
            push_u64(out, id);
        }
    }
    for &w in src.ear_power_watts() {
        push_f64(out, w);
    }
    for &w in src.infra_power_watts() {
        push_f64(out, w);
    }
    match src.directivity() {
        Directivity::Monopole => out.push(0),
        Directivity::Dipole { weight, axis } => {
            out.push(1);
            push_f64(out, weight);
            encode_vec3(out, axis);
        }
        Directivity::Cardioid { axis } => {
            out.push(2);
            encode_vec3(out, axis);
        }
    }
    out.push(match src.gain_law() {
        GainLaw::FreeField => 0,
        GainLaw::GroundPlane => 1,
    });
    match src.generator() {
        Generator::Silence => out.push(0),
        Generator::Impulse { at_sample } => {
            out.push(1);
            push_i64(out, *at_sample);
        }
        Generator::Tone { frequency_hz, phase_turns } => {
            out.push(2);
            push_f64(out, *frequency_hz);
            push_f64(out, *phase_turns);
        }
        Generator::MultiTone { partials } => {
            if partials.len() > MAX_WIRE_PARTIALS {
                return Err(AudioError::InvalidAirMedium {
                    field: "multi_tone_partials",
                    value: partials.len() as f64,
                });
            }
            out.push(3);
            push_u32(out, partials.len() as u32);
            for p in partials {
                push_f64(out, p.frequency_hz);
                push_f64(out, p.phase_turns);
                push_f64(out, p.weight);
            }
        }
        Generator::WhiteNoise { seed } => {
            out.push(4);
            push_u64(out, *seed);
        }
        Generator::BandNoise { seed } => {
            out.push(6);
            push_u64(out, *seed);
        }
        Generator::TonePlusBandNoise { partials, noise_power_watts, seed } => {
            if partials.len() > MAX_WIRE_PARTIALS {
                return Err(AudioError::InvalidAirMedium {
                    field: "multi_tone_partials",
                    value: partials.len() as f64,
                });
            }
            out.push(7);
            push_u32(out, partials.len() as u32);
            for p in partials {
                push_f64(out, p.frequency_hz);
                push_f64(out, p.phase_turns);
                push_f64(out, p.weight);
            }
            for &nw in noise_power_watts {
                push_f64(out, nw);
            }
            push_u64(out, *seed);
        }
        Generator::Sample { samples, start_sample, looping } => {
            if samples.len() > MAX_SAMPLE_TABLE_LEN {
                return Err(AudioError::SampleTableTooLong {
                    len: samples.len(),
                    max_len: MAX_SAMPLE_TABLE_LEN,
                });
            }
            out.push(5);
            push_i64(out, *start_sample);
            out.push(u8::from(*looping));
            push_u32(out, samples.len() as u32);
            for &s in samples {
                push_f64(out, s);
            }
        }
    }
    Ok(())
}

fn decode_source(r: &mut Reader<'_>) -> Result<SoundSource, AudioError> {
    let id = SourceId(r.read_u64()?);
    let attachment = match r.read_u8()? {
        0 => SourceAttachment::World(decode_pose(r)?),
        1 => SourceAttachment::Body(r.read_u64()?),
        2 => SourceAttachment::Emitter(r.read_u64()?),
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid source attachment tag" }),
    };
    let mut ear = [0.0; EAR_BANDS];
    for dst in &mut ear {
        *dst = r.read_f64()?;
    }
    let mut infra = [0.0; INFRA_BANDS];
    for dst in &mut infra {
        *dst = r.read_f64()?;
    }
    let directivity = match r.read_u8()? {
        0 => Directivity::Monopole,
        1 => Directivity::Dipole { weight: r.read_f64()?, axis: decode_vec3(r)? },
        2 => Directivity::Cardioid { axis: decode_vec3(r)? },
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid directivity tag" }),
    };
    let gain_law = match r.read_u8()? {
        0 => GainLaw::FreeField,
        1 => GainLaw::GroundPlane,
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid gain_law tag" }),
    };
    let generator = match r.read_u8()? {
        0 => Generator::Silence,
        1 => Generator::Impulse { at_sample: r.read_i64()? },
        2 => Generator::Tone { frequency_hz: r.read_f64()?, phase_turns: r.read_f64()? },
        3 => {
            let len = r.read_u32()? as usize;
            if len > MAX_WIRE_PARTIALS {
                return Err(AudioError::InvalidAirMedium { field: "multi_tone_partials", value: len as f64 });
            }
            let mut partials = Vec::with_capacity(len);
            for _ in 0..len {
                partials.push(TonePartial {
                    frequency_hz: r.read_f64()?,
                    phase_turns: r.read_f64()?,
                    weight: r.read_f64()?,
                });
            }
            Generator::MultiTone { partials }
        }
        4 => Generator::WhiteNoise { seed: r.read_u64()? },
        6 => Generator::BandNoise { seed: r.read_u64()? },
        7 => {
            let len = r.read_u32()? as usize;
            if len > MAX_WIRE_PARTIALS {
                return Err(AudioError::InvalidAirMedium { field: "multi_tone_partials", value: len as f64 });
            }
            let mut partials = Vec::with_capacity(len);
            for _ in 0..len {
                partials.push(TonePartial {
                    frequency_hz: r.read_f64()?,
                    phase_turns: r.read_f64()?,
                    weight: r.read_f64()?,
                });
            }
            let mut noise_power_watts = [0.0; EAR_BANDS];
            for dst in &mut noise_power_watts {
                *dst = r.read_f64()?;
            }
            let seed = r.read_u64()?;
            Generator::TonePlusBandNoise { partials, noise_power_watts, seed }
        }
        5 => {
            let start_sample = r.read_i64()?;
            let looping = r.read_bool()?;
            let len = r.read_u32()? as usize;
            if len > MAX_SAMPLE_TABLE_LEN {
                return Err(AudioError::SampleTableTooLong { len, max_len: MAX_SAMPLE_TABLE_LEN });
            }
            let mut samples = Vec::with_capacity(len);
            for _ in 0..len {
                samples.push(r.read_f64()?);
            }
            Generator::Sample { samples, start_sample, looping }
        }
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid generator tag" }),
    };
    SoundSource::try_new(id, attachment, ear, infra, directivity, gain_law, generator)
}

fn encode_knots(out: &mut Vec<u8>, knots: &[(f64, f64); BLOCKS_PER_TICK + 1]) {
    for &(v, dv) in knots {
        push_f64(out, v);
        push_f64(out, dv);
    }
}

fn decode_knots(r: &mut Reader<'_>) -> Result<[(f64, f64); BLOCKS_PER_TICK + 1], AudioError> {
    let mut knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
    for k in &mut knots {
        *k = (r.read_f64()?, r.read_f64()?);
    }
    Ok(knots)
}

fn encode_spatialiser(out: &mut Vec<u8>, sp: BinauralSpatialiser) {
    match sp {
        BinauralSpatialiser::HeadShadowShelf => out.push(0),
        BinauralSpatialiser::Hrtf { dir_listener, interpolation } => {
            out.push(1);
            encode_vec3(out, dir_listener);
            out.push(match interpolation {
                HrtfInterpolation::Nearest => 0,
                HrtfInterpolation::TimeAligned => 1,
            });
        }
        BinauralSpatialiser::AmbisonicDirect { dir_listener, order } => {
            out.push(2);
            encode_vec3(out, dir_listener);
            out.push(match order {
                AmbisonicOrder::Order1 => 1,
                AmbisonicOrder::Order2 => 2,
                AmbisonicOrder::Order3 => 3,
            });
        }
    }
}

fn decode_spatialiser(r: &mut Reader<'_>) -> Result<BinauralSpatialiser, AudioError> {
    match r.read_u8()? {
        0 => Ok(BinauralSpatialiser::HeadShadowShelf),
        1 => {
            let dir_listener = decode_vec3(r)?;
            let interpolation = match r.read_u8()? {
                0 => HrtfInterpolation::Nearest,
                1 => HrtfInterpolation::TimeAligned,
                _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid hrtf interpolation tag" }),
            };
            Ok(BinauralSpatialiser::Hrtf { dir_listener, interpolation })
        }
        2 => {
            let dir_listener = decode_vec3(r)?;
            let order = match r.read_u8()? {
                1 => AmbisonicOrder::Order1,
                2 => AmbisonicOrder::Order2,
                3 => AmbisonicOrder::Order3,
                _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid ambisonic order tag" }),
            };
            Ok(BinauralSpatialiser::AmbisonicDirect { dir_listener, order })
        }
        _ => Err(AudioError::InvalidHrtfDataset { reason: "invalid spatialiser tag" }),
    }
}

fn encode_source_params(out: &mut Vec<u8>, p: &SourceParams) -> Result<(), AudioError> {
    if p.echo_taps.len() > MAX_ECHO_TAPS {
        return Err(AudioError::InvalidAirMedium { field: "max_echo_taps", value: p.echo_taps.len() as f64 });
    }
    push_u64(out, p.id.0);
    push_f64(out, p.gain);
    for &g in &p.band_gains {
        push_f64(out, g);
    }
    push_f64(out, p.delay_samples);
    push_f64(out, p.pan);
    out.push(match p.delay_kind {
        DelayKind::Nearest => 0,
        DelayKind::Linear => 1,
        DelayKind::Cubic => 2,
        DelayKind::Sinc16 => 3,
    });
    match &p.binaural {
        None => out.push(0),
        Some(bin) => {
            out.push(1);
            encode_knots(out, &bin.left_delay_knots);
            encode_knots(out, &bin.right_delay_knots);
            encode_knots(out, &bin.distance_gain_knots);
            for &g in &bin.left_shelf_gains {
                push_f64(out, g);
            }
            for &g in &bin.right_shelf_gains {
                push_f64(out, g);
            }
            encode_spatialiser(out, bin.spatialiser);
            push_f64(out, bin.diffuse_send);
        }
    }
    match &p.diffraction {
        None => out.push(0),
        Some(dp) => {
            out.push(1);
            push_f64(out, dp.gain);
            for &g in &dp.band_gains {
                push_f64(out, g);
            }
            encode_knots(out, &dp.left_delay_knots);
            encode_knots(out, &dp.right_delay_knots);
            for &g in &dp.left_shelf_gains {
                push_f64(out, g);
            }
            for &g in &dp.right_shelf_gains {
                push_f64(out, g);
            }
            encode_spatialiser(out, dp.spatialiser);
        }
    }
    push_u32(out, p.echo_taps.len() as u32);
    for tap in &p.echo_taps {
        push_u64(out, tap.tap_key);
        push_f64(out, tap.gain);
        for &g in &tap.band_gains {
            push_f64(out, g);
        }
        encode_knots(out, &tap.left_delay_knots);
        encode_knots(out, &tap.right_delay_knots);
        encode_knots(out, &tap.distance_gain_knots);
        for &g in &tap.left_shelf_gains {
            push_f64(out, g);
        }
        for &g in &tap.right_shelf_gains {
            push_f64(out, g);
        }
        encode_spatialiser(out, tap.spatialiser);
        encode_vec3(out, tap.dir_world);
        push_f64(out, tap.delay_s);
        out.push(u8::from(tap.is_diffracted));
    }
    Ok(())
}

fn decode_source_params(r: &mut Reader<'_>) -> Result<SourceParams, AudioError> {
    let id = SourceId(r.read_u64()?);
    let gain = r.read_f64()?;
    let mut band_gains = [0.0; EAR_BANDS];
    for g in &mut band_gains {
        *g = r.read_f64()?;
    }
    let delay_samples = r.read_f64()?;
    let pan = r.read_f64()?;
    let delay_kind = match r.read_u8()? {
        0 => DelayKind::Nearest,
        1 => DelayKind::Linear,
        2 => DelayKind::Cubic,
        3 => DelayKind::Sinc16,
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid delay_kind tag" }),
    };
    let binaural = match r.read_u8()? {
        0 => None,
        1 => Some(BinauralParams {
            left_delay_knots: decode_knots(r)?,
            right_delay_knots: decode_knots(r)?,
            distance_gain_knots: decode_knots(r)?,
            left_shelf_gains: [r.read_f64()?, r.read_f64()?, r.read_f64()?],
            right_shelf_gains: [r.read_f64()?, r.read_f64()?, r.read_f64()?],
            spatialiser: decode_spatialiser(r)?,
            diffuse_send: r.read_f64()?,
        }),
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid binaural flag" }),
    };
    let diffraction = match r.read_u8()? {
        0 => None,
        1 => {
            let d_gain = r.read_f64()?;
            let mut d_bands = [0.0; EAR_BANDS];
            for g in &mut d_bands {
                *g = r.read_f64()?;
            }
            Some(DiffractionParams {
                gain: d_gain,
                band_gains: d_bands,
                left_delay_knots: decode_knots(r)?,
                right_delay_knots: decode_knots(r)?,
                left_shelf_gains: [r.read_f64()?, r.read_f64()?, r.read_f64()?],
                right_shelf_gains: [r.read_f64()?, r.read_f64()?, r.read_f64()?],
                spatialiser: decode_spatialiser(r)?,
            })
        }
        _ => return Err(AudioError::InvalidHrtfDataset { reason: "invalid diffraction flag" }),
    };
    let tap_count = r.read_u32()? as usize;
    if tap_count > MAX_ECHO_TAPS {
        return Err(AudioError::InvalidAirMedium { field: "max_echo_taps", value: tap_count as f64 });
    }
    let mut echo_taps = Vec::with_capacity(tap_count);
    for _ in 0..tap_count {
        let tap_key = r.read_u64()?;
        let t_gain = r.read_f64()?;
        let mut t_bands = [0.0; EAR_BANDS];
        for g in &mut t_bands {
            *g = r.read_f64()?;
        }
        let left_delay_knots = decode_knots(r)?;
        let right_delay_knots = decode_knots(r)?;
        let distance_gain_knots = decode_knots(r)?;
        let left_shelf_gains = [r.read_f64()?, r.read_f64()?, r.read_f64()?];
        let right_shelf_gains = [r.read_f64()?, r.read_f64()?, r.read_f64()?];
        let spatialiser = decode_spatialiser(r)?;
        let dir_world = decode_vec3(r)?;
        let delay_s = r.read_f64()?;
        let is_diffracted = r.read_bool()?;
        echo_taps.push(EchoTapParams {
            tap_key,
            gain: t_gain,
            band_gains: t_bands,
            left_delay_knots,
            right_delay_knots,
            distance_gain_knots,
            left_shelf_gains,
            right_shelf_gains,
            spatialiser,
            dir_world,
            delay_s,
            is_diffracted,
        });
    }
    Ok(SourceParams {
        id,
        gain,
        band_gains,
        delay_samples,
        pan,
        delay_kind,
        binaural,
        diffraction,
        echo_taps,
    })
}

fn encode_event(out: &mut Vec<u8>, ev: AudioEvent) {
    match ev {
        AudioEvent::Impulse { source_id, sample_index, amplitude } => {
            out.push(0);
            push_u64(out, source_id.0);
            push_u64(out, sample_index);
            push_f64(out, amplitude);
        }
        AudioEvent::GainTarget { source_id, sample_index, gain } => {
            out.push(1);
            push_u64(out, source_id.0);
            push_u64(out, sample_index);
            push_f64(out, gain);
        }
    }
}

fn decode_event(r: &mut Reader<'_>) -> Result<AudioEvent, AudioError> {
    match r.read_u8()? {
        0 => Ok(AudioEvent::Impulse {
            source_id: SourceId(r.read_u64()?),
            sample_index: r.read_u64()?,
            amplitude: r.read_f64()?,
        }),
        1 => Ok(AudioEvent::GainTarget {
            source_id: SourceId(r.read_u64()?),
            sample_index: r.read_u64()?,
            gain: r.read_f64()?,
        }),
        _ => Err(AudioError::InvalidHrtfDataset { reason: "invalid audio event tag" }),
    }
}

fn encode_reverb(out: &mut Vec<u8>, rev: &ReverbParams) {
    for &t in &rev.t60_s {
        push_f64(out, t);
    }
    for &c in &rev.early_to_late {
        push_f64(out, c);
    }
    push_f64(out, rev.wet_gain);
    push_f64(out, rev.mean_free_path_m);
}

fn decode_reverb(r: &mut Reader<'_>) -> Result<ReverbParams, AudioError> {
    let mut t60_s = [0.0; EAR_BANDS];
    for t in &mut t60_s {
        *t = r.read_f64()?;
    }
    let mut early_to_late = [0.0; EAR_BANDS];
    for c in &mut early_to_late {
        *c = r.read_f64()?;
    }
    let wet_gain = r.read_f64()?;
    let mean_free_path_m = r.read_f64()?;
    Ok(ReverbParams { t60_s, early_to_late, wet_gain, mean_free_path_m })
}
