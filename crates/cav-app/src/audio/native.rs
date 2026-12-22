//! Native live audio output host via `cpal` (`TASK-S31-03`, `docs/research/audio.md` §3.4, §6.1).
//!
//! One side of `cav-app`'s `audio` platform seam (`audio/web.rs` is the browser side). Starts in
//! `R0` ([`AudioHostState::Off`], no hardware stream opened). When switched on (`audio on`), opens
//! the default `cpal` output device if one exists; the UI thread owns [`LiveAudioFeed`] (building
//! and reclaiming [`cav_audio::AudioRenderer`] allocations off the real-time thread and only
//! rebuilding when `SoundSource`s change), while the real-time device callback owns
//! [`AudioCallbackWorker`] exclusively with zero mutexes and pulls through `cav-audio`'s fixed
//! `128`-frame `BlockRing`. Headless machines without a sound card degrade cleanly to
//! [`AudioHostState::Unavailable`] without panicking.

use cav_audio::{
    Audifier, AudioCapEval, AudioCaps, AudioObservation, AudioOutputMode, AudioQuality, EarconEvent,
    EarconKind, QualityRung, SonificationBus, SonificationSettings, evaluate_audio_budget,
};
use cav_core::time::Time;
use cav_sim::{AudioOverlayFrame, SceneSpec, ViewSpec};
use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::audio_scene::{
    AudioCallbackWorker, AudioHostState, LiveAudioFeed, build_scene_audio_overlay,
    new_live_audio_pair_with_mode, write_frames_f32, write_frames_f64, write_frames_i16, write_frames_u16,
};

/// Active `cpal` stream handle and UI-thread control feed.
///
/// `_stream` is declared before `feed` so dropping `LiveStream` stops the hardware callback thread
/// before dropping the renderer-reclaim receiver.
struct LiveStream {
    _stream: cpal::Stream,
    feed: LiveAudioFeed,
}

/// Returns `false` natively (`true` only inside a browser `AudioWorkletGlobalScope` on `wasm32`).
#[must_use]
pub const fn serve_if_worklet() -> bool {
    false
}

/// Live audio output controller owned by [`crate::Shell`].
pub struct AudioHost {
    state: AudioHostState,
    live: Option<LiveStream>,
    requested_quality: AudioQuality,
    output_mode: AudioOutputMode,
    caps: AudioCaps,
    eval: AudioCapEval,
    budget_override: Option<AudioObservation>,
    sonification: SonificationSettings,
    sonification_bus: SonificationBus,
}

impl Default for AudioHost {
    fn default() -> Self {
        let caps = AudioCaps::desktop();
        let eval = evaluate_audio_budget(
            AudioQuality::Off,
            AudioOutputMode::Headphones,
            &caps,
            &AudioObservation::default(),
        );
        Self {
            state: AudioHostState::Off,
            live: None,
            requested_quality: AudioQuality::Off,
            output_mode: AudioOutputMode::Headphones,
            caps,
            eval,
            budget_override: None,
            sonification: SonificationSettings::default(),
            sonification_bus: SonificationBus::default(),
        }
    }
}

impl AudioHost {
    /// Whether this platform host supports `R4` full traced propagation (`true` on desktop).
    pub const SUPPORTS_R4: bool = true;

    /// Creates an audio host in `R0` ([`AudioHostState::Off`]), opening no hardware device.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current host state (`Off`, `Active`, or `Unavailable`).
    #[must_use]
    pub const fn state(&self) -> &AudioHostState {
        &self.state
    }

    /// Effective quality rung (`Off`, `Panning`, `Occlusion`, `Reverb`, `Full`).
    #[must_use]
    pub const fn quality(&self) -> AudioQuality {
        self.eval.effective
    }

    /// Quality rung requested by the user/configuration prior to platform capping.
    #[must_use]
    pub const fn requested_quality(&self) -> AudioQuality {
        self.requested_quality
    }

    /// Active playback output mode (`Headphones` or `Speakers`).
    #[must_use]
    pub const fn output_mode(&self) -> AudioOutputMode {
        self.output_mode
    }

    /// Latest per-rung cap and budget evaluation.
    #[must_use]
    pub const fn cap_eval(&self) -> &AudioCapEval {
        &self.eval
    }

    /// Optional header/status badge text (`None` when `Off` and clean).
    #[must_use]
    pub fn header_badge(&self) -> Option<String> {
        self.eval.header_badge.clone()
    }

    /// Full per-rung badge string, including `Off`.
    #[must_use]
    pub fn status_badge(&self) -> String {
        self.eval.badge.clone()
    }

    /// Current non-physical sonification settings (held beside world audio).
    #[must_use]
    pub const fn sonification_settings(&self) -> &SonificationSettings {
        &self.sonification
    }

    /// Whether the dedicated non-physical sonification bus is active.
    #[must_use]
    pub const fn is_sonification_active(&self) -> bool {
        self.sonification.enabled
    }

    /// Explicit `"sonification ..."` badge when active (`None` when disabled), truthful to
    /// attached readings.
    #[must_use]
    pub fn sonification_badge(&self) -> Option<String> {
        self.sonification_bus.status_badge()
    }

    /// Compact status-bar painted badge (`<= 32` chars) preserving `×s` and `"not phys"`.
    #[must_use]
    pub fn sonification_compact_badge(&self) -> Option<String> {
        self.sonification_bus.compact_badge()
    }

    /// Borrowed reference to the dedicated non-physical [`SonificationBus`].
    #[must_use]
    pub const fn sonification_bus(&self) -> &SonificationBus {
        &self.sonification_bus
    }

    /// Mutable reference to the dedicated non-physical [`SonificationBus`].
    pub fn sonification_bus_mut(&mut self) -> &mut SonificationBus {
        &mut self.sonification_bus
    }

    /// Enables or disables the dedicated sonification bus without altering world audio or scene
    /// state.
    pub fn set_sonification_enabled(&mut self, enabled: bool) {
        self.sonification.enabled = enabled;
        self.sonification_bus.set_enabled(enabled);
        if let Some(live) = self.live.as_mut() {
            live.feed.set_sonification(self.sonification);
        }
    }

    /// Applies validated [`SonificationSettings`] to the dedicated sonification bus.
    ///
    /// # Errors
    /// Returns a descriptive error string if any field is out of domain.
    pub fn set_sonification_settings(&mut self, settings: SonificationSettings) -> Result<(), String> {
        self.sonification_bus.apply_settings(settings).map_err(|e| e.to_string())?;
        self.sonification = settings;
        if let Some(live) = self.live.as_mut() {
            live.feed.set_sonification(self.sonification);
        }
        Ok(())
    }

    /// Attaches or clears an [`Audifier`] reading buffer on the dedicated sonification bus.
    pub fn set_audifier(&mut self, audifier: Option<Audifier>) {
        self.sonification_bus.set_audifier(audifier.clone());
        self.sonification = self.sonification_bus.settings();
        if let Some(live) = self.live.as_mut() {
            live.feed.set_audifier(audifier);
        }
    }

    /// Triggers one discrete non-physical [`EarconKind`] cue on the dedicated sonification bus.
    ///
    /// # Errors
    /// Propagates capacity or validation errors from [`SonificationBus::trigger_earcon`].
    pub fn trigger_earcon(&mut self, kind: EarconKind) -> Result<(), String> {
        if let Some(live) = self.live.as_mut() {
            live.feed.trigger_earcon_now(kind, 0.7, 0.0);
        } else {
            let offset = self.sonification_bus.next_block_sample();
            let ev = EarconEvent::new(kind, offset);
            self.sonification_bus.trigger_earcon(ev).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Triggers one physical interactive footstep or landing transient on the live hardware audio
    /// stream (zero-cost no-op when audio is off or unavailable).
    pub fn trigger_footstep(&mut self, spec: cav_audio::FootstepTransientSpec) {
        if let Some(live) = self.live.as_mut() {
            live.feed.trigger_footstep(spec);
        }
    }

    /// Switches playback output mode (`Headphones` or `Speakers`) without dropping the active
    /// audio stream.
    pub fn set_output_mode(&mut self, mode: AudioOutputMode) {
        self.output_mode = mode;
        if let Some(live) = self.live.as_mut() {
            live.feed.set_output_mode(mode);
            self.eval = live.feed.cap_eval().clone();
        } else {
            self.refresh_eval();
        }
    }

    /// Overrides the measured resource/timing observation for deterministic over-budget badge
    /// verification (`None` restores live telemetry).
    pub fn set_budget_override(&mut self, obs: Option<AudioObservation>) {
        self.budget_override = obs;
        if let Some(live) = self.live.as_mut() {
            live.feed.set_budget_override(obs);
            self.eval = live.feed.cap_eval().clone();
        } else {
            self.refresh_eval();
        }
    }

    fn refresh_eval(&mut self) {
        let obs = self.budget_override.unwrap_or_default();
        self.eval = evaluate_audio_budget(self.requested_quality, self.output_mode, &self.caps, &obs);
    }

    /// Whether a live hardware output stream is currently running (`R1`–`R4`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self.state, AudioHostState::Active { .. })
    }

    /// Total stereo frames rendered by the active audio callback epoch (`0` when off).
    #[must_use]
    pub fn played_samples(&self) -> u64 {
        self.live.as_ref().map_or(0, |l| l.feed.played_samples())
    }

    /// Count of late control ticks logged by the active audio callback epoch (`0` when on time or
    /// off).
    #[must_use]
    pub fn late_tick_count(&self) -> u64 {
        self.live.as_ref().map_or(0, |l| l.feed.late_tick_count())
    }

    /// Opens the default `cpal` output stream and transitions to `R1` ([`AudioHostState::Active`]),
    /// or records [`AudioHostState::Unavailable`] if the machine has no usable output device.
    pub fn start(&mut self) -> &AudioHostState {
        self.start_rung(QualityRung::R1)
    }

    /// Switches quality by [`AudioQuality`] rung.
    pub fn start_quality(&mut self, quality: AudioQuality) -> &AudioHostState {
        self.start_rung(quality.rung())
    }

    /// Opens (or switches) the default `cpal` output stream at `rung` (`R1`–`R4`), or transitions
    /// to `R0` when `rung == QualityRung::R0`.
    pub fn start_rung(&mut self, rung: QualityRung) -> &AudioHostState {
        if rung == QualityRung::R0 {
            self.stop();
            return &self.state;
        }
        self.requested_quality = AudioQuality::from_rung(rung);
        self.refresh_eval();
        let eff_rung = self.eval.effective.rung();

        if let Some(live) = self.live.as_mut() {
            live.feed.set_rung(eff_rung);
            live.feed.set_output_mode(self.output_mode);
            live.feed.set_budget_override(self.budget_override);
            self.eval = live.feed.cap_eval().clone();
            if let AudioHostState::Active { rung: active_rung, .. } = &mut self.state {
                *active_rung = eff_rung;
            }
            return &self.state;
        }
        match open_cpal_stream(eff_rung, self.output_mode) {
            Ok((mut live, sample_rate_hz, channels)) => {
                live.feed.set_budget_override(self.budget_override);
                live.feed.set_sonification(self.sonification);
                live.feed.set_audifier(self.sonification_bus.audifier().cloned());
                self.eval = live.feed.cap_eval().clone();
                self.live = Some(live);
                self.state = AudioHostState::Active { sample_rate_hz, channels, rung: eff_rung };
            }
            Err(reason) => {
                self.live = None;
                self.state = AudioHostState::Unavailable { reason };
            }
        }
        &self.state
    }

    /// Stops any running `cpal` stream and returns to `R0` ([`AudioHostState::Off`]).
    pub fn stop(&mut self) {
        self.live = None;
        self.state = AudioHostState::Off;
        self.requested_quality = AudioQuality::Off;
        self.budget_override = None;
        self.refresh_eval();
    }

    /// Feeds upcoming `1 024`-sample [`cav_audio::TickSnapshot`]s from `spec` and `view` to
    /// the real-time audio worker. No-op when in `R0` (`Off`) or `Unavailable`.
    pub fn sync_frame(
        &mut self,
        spec: &SceneSpec,
        generation: u64,
        playhead: Time,
        playing: bool,
        speed: f64,
        view: &ViewSpec,
    ) {
        if let Some(live) = self.live.as_mut() {
            live.feed.sync_frame(spec, generation, playhead, playing, speed, view);
            self.eval = live.feed.cap_eval().clone();
        }
    }

    /// Builds a diagnostic listener/source/ray/probe overlay frame for `spec` at `(playhead, view)`.
    #[must_use]
    pub fn build_overlay_frame(
        &self,
        spec: &SceneSpec,
        playhead: Time,
        view: &ViewSpec,
        include_rays: bool,
        include_probes: bool,
    ) -> AudioOverlayFrame {
        if !include_rays && !include_probes {
            return AudioOverlayFrame::default();
        }
        if let Some(live) = self.live.as_ref() {
            let live_overlay = live.feed.build_overlay_frame(playhead, view, include_rays, include_probes);
            if live_overlay.has_listener {
                return live_overlay;
            }
        }
        build_scene_audio_overlay(
            spec,
            playhead,
            view,
            self.eval.effective.rung(),
            include_rays,
            include_probes,
        )
    }
}

fn open_cpal_stream(
    rung: QualityRung,
    output_mode: AudioOutputMode,
) -> Result<(LiveStream, u32, u16), String> {
    let host = cpal::default_host();
    let device =
        host.default_output_device().ok_or_else(|| "no default audio output device found".to_owned())?;
    let supported =
        device.default_output_config().map_err(|e| format!("default audio output config failed: {e}"))?;
    let sample_format = supported.sample_format();
    let stream_config = supported.config();
    let channels = stream_config.channels;
    let sample_rate_hz = stream_config.sample_rate;

    let (feed, worker) = new_live_audio_pair_with_mode(sample_rate_hz, channels, rung, output_mode)?;
    let stream = build_typed_stream(&device, stream_config, sample_format, worker)?;
    stream.play().map_err(|e| format!("starting audio stream failed: {e}"))?;

    Ok((LiveStream { _stream: stream, feed }, sample_rate_hz, channels))
}

fn build_typed_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    format: SampleFormat,
    mut worker: AudioCallbackWorker,
) -> Result<cpal::Stream, String> {
    let ch = worker.channels();
    let err_fn = |err| {
        eprintln!("cav-app: audio stream error: {err}");
    };
    match format {
        SampleFormat::F32 => device
            .build_output_stream(
                config,
                move |data: &mut [f32], _| {
                    let frames = data.len() / ch;
                    let (rendered, gain) = worker.pull_frames(frames);
                    write_frames_f32(rendered, ch, gain, data);
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("building f32 audio stream failed: {e}")),
        SampleFormat::I16 => device
            .build_output_stream(
                config,
                move |data: &mut [i16], _| {
                    let frames = data.len() / ch;
                    let (rendered, gain) = worker.pull_frames(frames);
                    write_frames_i16(rendered, ch, gain, data);
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("building i16 audio stream failed: {e}")),
        SampleFormat::U16 => device
            .build_output_stream(
                config,
                move |data: &mut [u16], _| {
                    let frames = data.len() / ch;
                    let (rendered, gain) = worker.pull_frames(frames);
                    write_frames_u16(rendered, ch, gain, data);
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("building u16 audio stream failed: {e}")),
        SampleFormat::F64 => device
            .build_output_stream(
                config,
                move |data: &mut [f64], _| {
                    let frames = data.len() / ch;
                    let (rendered, gain) = worker.pull_frames(frames);
                    write_frames_f64(rendered, ch, gain, data);
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("building f64 audio stream failed: {e}")),
        other => Err(format!("unsupported audio device sample format: {other:?}")),
    }
}
