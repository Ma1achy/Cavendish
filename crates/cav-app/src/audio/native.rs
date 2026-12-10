//! Native live audio output host via `cpal` (`TASK-S31-03`, `docs/research/audio.md` §3.4, §6.1).
//!
//! One side of `cav-app`'s `audio` platform seam (`audio/web.rs` is the browser side). Starts in
//! `R0` ([`AudioHostState::Off`], no hardware stream opened). When switched on (`audio on`), opens
//! the default `cpal` output device if one exists; the real-time device callback owns an
//! [`AudioRenderer`] exclusively (receiving [`AudioControlMessage`]s over a non-blocking `mpsc`
//! channel with zero mutexes on the audio thread) and pulls through `cav-audio`'s fixed `128`-frame
//! `BlockRing`. Headless machines without a sound card degrade cleanly to
//! [`AudioHostState::Unavailable`] without panicking.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

use cav_audio::{
    AudioRenderer, CONTROL_TICK_SAMPLES, ControlTick, DirectModel, SampleClock, SoundSource, StereoFrame,
};
use cav_core::time::Time;
use cav_sim::{Poses, SceneSpec, ViewSpec};
use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::audio_scene::{
    AudioControlMessage, AudioHostState, build_scene_tick_snapshot, listener_pose_of_view,
    live_direct_config, scene_sources_and_poses, write_frames_f32, write_frames_f64, write_frames_i16,
    write_frames_u16,
};

/// Number of `1 024`-sample control ticks (`~85 ms` at `48 kHz`) kept queued ahead of the live
/// playback sample cursor so normal `60 Hz` UI frames never under-run a tick boundary.
const LOOKAHEAD_TICKS: u64 = 4;

/// Active `cpal` stream handle and control-plane feed state.
struct LiveStream {
    _stream: cpal::Stream,
    tx: Sender<AudioControlMessage>,
    played_samples: Arc<AtomicU64>,
    late_ticks: Arc<AtomicU64>,
    clock: SampleClock,
    model: DirectModel,
    synced_generation: Option<u64>,
    sources: Vec<SoundSource>,
    poses: Option<Poses>,
    next_tick_to_send: u64,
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

    /// Total stereo frames rendered by the active audio callback since `start` (`0` when off).
    #[must_use]
    pub fn played_samples(&self) -> u64 {
        self.live.as_ref().map_or(0, |l| l.played_samples.load(Ordering::Relaxed))
    }

    /// Count of late control ticks logged by the active audio callback (`0` when on time or off).
    #[must_use]
    pub fn late_tick_count(&self) -> u64 {
        self.live.as_ref().map_or(0, |l| l.late_ticks.load(Ordering::Relaxed))
    }

    /// Opens the default `cpal` output stream and transitions to `R1` ([`AudioHostState::Active`]),
    /// or records [`AudioHostState::Unavailable`] if the machine has no usable output device.
    pub fn start(&mut self) -> &AudioHostState {
        if self.is_active() {
            return &self.state;
        }
        match open_cpal_stream() {
            Ok((live, sample_rate_hz, channels)) => {
                self.live = Some(live);
                self.state = AudioHostState::Active { sample_rate_hz, channels };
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
        let Some(live) = self.live.as_mut() else {
            return;
        };
        if live.synced_generation != Some(generation) {
            if let Ok((sources, poses)) = scene_sources_and_poses(spec) {
                let mut rcfg = live.model.config().render_config();
                rcfg.track_late_ticks = true;
                let _ =
                    live.tx.send(AudioControlMessage::ResetScene { sources: sources.clone(), config: rcfg });
                live.sources = sources;
                live.poses = Some(poses);
                live.synced_generation = Some(generation);
                live.next_tick_to_send = 0;
                live.played_samples.store(0, Ordering::Relaxed);
            } else {
                return;
            }
        }
        let Some(poses) = live.poses.as_ref() else {
            return;
        };
        let played = live.played_samples.load(Ordering::Relaxed);
        let current_tick = played / CONTROL_TICK_SAMPLES;
        if live.next_tick_to_send < current_tick {
            live.next_tick_to_send = current_tick;
        }
        let target_tick = current_tick.saturating_add(LOOKAHEAD_TICKS);
        let listener = listener_pose_of_view(view);
        let rate = if playing { speed } else { 0.0 };
        let played_s = live.clock.sample_seconds(played);
        let sample_zero_anchor = playhead.plus(Time::from_seconds(-played_s * rate));

        while live.next_tick_to_send <= target_tick {
            let tick = ControlTick(live.next_tick_to_send);
            let snapshot = build_scene_tick_snapshot(
                &live.model,
                &live.clock,
                tick,
                &live.sources,
                poses,
                (sample_zero_anchor, rate),
                listener,
            );
            if live.tx.send(AudioControlMessage::Snapshot(snapshot)).is_err() {
                break;
            }
            live.next_tick_to_send += 1;
        }
    }
}

fn open_cpal_stream() -> Result<(LiveStream, u32, u16), String> {
    let host = cpal::default_host();
    let device =
        host.default_output_device().ok_or_else(|| "no default audio output device found".to_owned())?;
    let supported =
        device.default_output_config().map_err(|e| format!("default audio output config failed: {e}"))?;
    let sample_format = supported.sample_format();
    let stream_config = supported.config();
    let channels = stream_config.channels;
    let sample_rate_hz = stream_config.sample_rate;
    if channels == 0 {
        return Err("audio output device reported 0 channels".to_owned());
    }
    if !(8_000..=384_000).contains(&sample_rate_hz) {
        return Err(format!(
            "unsupported audio device sample rate {sample_rate_hz} Hz (expected 8000..=384000 Hz)"
        ));
    }

    let dcfg = live_direct_config(sample_rate_hz);
    let model = DirectModel::try_new(dcfg).map_err(|e| e.to_string())?;
    let clock = SampleClock::try_new(sample_rate_hz, Time::ZERO).map_err(|e| e.to_string())?;
    let mut init_rcfg = dcfg.render_config();
    init_rcfg.track_late_ticks = true;
    let renderer = AudioRenderer::try_new(Vec::new(), init_rcfg).map_err(|e| e.to_string())?;

    let (tx, rx) = mpsc::channel::<AudioControlMessage>();
    let played_samples = Arc::new(AtomicU64::new(0));
    let late_ticks = Arc::new(AtomicU64::new(0));

    let worker = CallbackWorker {
        rx,
        renderer,
        master_gain: 1.0,
        scratch: vec![StereoFrame::ZERO; 2_048],
        played_samples: Arc::clone(&played_samples),
        late_ticks: Arc::clone(&late_ticks),
        channels: usize::from(channels),
    };

    let stream = build_typed_stream(&device, stream_config, sample_format, worker)?;
    stream.play().map_err(|e| format!("starting audio stream failed: {e}"))?;

    Ok((
        LiveStream {
            _stream: stream,
            tx,
            played_samples,
            late_ticks,
            clock,
            model,
            synced_generation: None,
            sources: Vec::new(),
            poses: None,
            next_tick_to_send: 0,
        },
        sample_rate_hz,
        channels,
    ))
}

struct CallbackWorker {
    rx: Receiver<AudioControlMessage>,
    renderer: AudioRenderer,
    master_gain: f64,
    scratch: Vec<StereoFrame>,
    played_samples: Arc<AtomicU64>,
    late_ticks: Arc<AtomicU64>,
    channels: usize,
}

impl CallbackWorker {
    fn pull_frames(&mut self, frame_count: usize) -> (&[StereoFrame], f64) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                AudioControlMessage::ResetScene { sources, config } => {
                    if let Ok(fresh) = AudioRenderer::try_new(sources, config) {
                        self.renderer = fresh;
                    }
                }
                AudioControlMessage::Snapshot(snapshot) => {
                    self.renderer.submit_snapshot(snapshot);
                }
                AudioControlMessage::SetMasterGain(g) => {
                    if g.is_finite() && g >= 0.0 {
                        self.master_gain = g;
                    }
                }
            }
        }
        if frame_count > self.scratch.len() {
            self.scratch.resize(frame_count, StereoFrame::ZERO);
        }
        let buf = &mut self.scratch[..frame_count];
        self.renderer.render_callback(buf);
        self.played_samples.fetch_add(frame_count as u64, Ordering::Relaxed);
        self.late_ticks.store(self.renderer.late_ticks().len() as u64, Ordering::Relaxed);
        (buf, self.master_gain)
    }
}

fn build_typed_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    format: SampleFormat,
    mut worker: CallbackWorker,
) -> Result<cpal::Stream, String> {
    let ch = worker.channels;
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
