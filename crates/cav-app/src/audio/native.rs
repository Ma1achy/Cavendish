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

use cav_audio::QualityRung;
use cav_core::time::Time;
use cav_sim::{SceneSpec, ViewSpec};
use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::audio_scene::{
    AudioCallbackWorker, AudioHostState, LiveAudioFeed, new_live_audio_pair_with_rung, write_frames_f32,
    write_frames_f64, write_frames_i16, write_frames_u16,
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
#[derive(Default)]
pub struct AudioHost {
    state: AudioHostState,
    live: Option<LiveStream>,
}

impl AudioHost {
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

    /// Whether a live hardware output stream is currently running (`R1`).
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

    /// Opens (or switches) the default `cpal` output stream at `rung` (`R1` or `R2`), or transitions
    /// to `R0` when `rung == QualityRung::R0`.
    pub fn start_rung(&mut self, rung: QualityRung) -> &AudioHostState {
        if rung == QualityRung::R0 {
            self.stop();
            return &self.state;
        }
        if let Some(live) = self.live.as_mut() {
            live.feed.set_rung(rung);
            if let AudioHostState::Active { rung: active_rung, .. } = &mut self.state {
                *active_rung = rung;
            }
            return &self.state;
        }
        match open_cpal_stream(rung) {
            Ok((live, sample_rate_hz, channels)) => {
                self.live = Some(live);
                self.state = AudioHostState::Active { sample_rate_hz, channels, rung };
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
    }

    /// Feeds upcoming `1 024`-sample `R1` [`cav_audio::TickSnapshot`]s from `spec` and `view` to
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
        }
    }
}

fn open_cpal_stream(rung: QualityRung) -> Result<(LiveStream, u32, u16), String> {
    let host = cpal::default_host();
    let device =
        host.default_output_device().ok_or_else(|| "no default audio output device found".to_owned())?;
    let supported =
        device.default_output_config().map_err(|e| format!("default audio output config failed: {e}"))?;
    let sample_format = supported.sample_format();
    let stream_config = supported.config();
    let channels = stream_config.channels;
    let sample_rate_hz = stream_config.sample_rate;

    let (feed, worker) = new_live_audio_pair_with_rung(sample_rate_hz, channels, rung)?;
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
