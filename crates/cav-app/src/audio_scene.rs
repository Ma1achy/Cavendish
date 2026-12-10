//! Target-neutral bridge between a [`cav_sim::SceneSpec`] / [`cav_sim::ViewSpec`] and
//! [`cav_audio`]'s `R1` direct-sound snapshots, plus pure interleaved sample-buffer formatters for
//! hardware audio callbacks (`TASK-S31-03`, `docs/research/audio.md` §§2.1, 2.6, 3.4, 9.1).

use cav_audio::{
    ControlTick, DirectConfig, DirectModel, Directivity, EAR_BANDS, GainLaw, Generator, INFRA_BANDS,
    MAX_SOURCES, RenderConfig, SampleClock, SoundSource, SourceAttachment, SourceId, StereoFrame,
    TickSnapshot, TonePartial, listener_pose_from_camera_basis,
};
use cav_core::maths::{Pose, Vec3};
use cav_core::time::Time;
use cav_sim::{Poses, SceneSpec, ViewSpec};

/// Current run-time status of [`crate::audio::AudioHost`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum AudioHostState {
    /// `R0`: audio output disabled; no hardware device opened and zero DSP work performed.
    #[default]
    Off,
    /// `R1`: live hardware output stream active at `sample_rate_hz` and `channels`.
    Active {
        /// Active device sample rate, hertz.
        sample_rate_hz: u32,
        /// Active device channel count (`1` = mono, `2` = stereo, `> 2` = front-left/right).
        channels: u16,
    },
    /// No audio output stream could be opened (for example a headless machine with no sound card,
    /// or the browser build prior to `TASK-S31-09`'s `AudioWorklet` host); the application runs
    /// silently without panicking.
    Unavailable {
        /// Human-readable reason reported by the host platform.
        reason: String,
    },
}

impl AudioHostState {
    /// Concise status line reported by the console's `audio` command.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            Self::Off => "audio: off (R0)".to_owned(),
            Self::Active { sample_rate_hz, channels } => {
                format!("audio: R1 active ({sample_rate_hz} Hz, {channels} ch)")
            }
            Self::Unavailable { reason } => format!("audio: unavailable ({reason})"),
        }
    }
}

/// Lock-free control-plane message sent from the UI thread to the real-time audio callback worker.
#[derive(Clone, Debug)]
pub enum AudioControlMessage {
    /// Replaces the active scene voices and resets the [`cav_audio::AudioRenderer`] at tick `0`.
    ResetScene {
        /// Validated scene sound sources.
        sources: Vec<SoundSource>,
        /// Renderer configuration matching the active device sample rate.
        config: RenderConfig,
    },
    /// Queues one `1 024`-sample [`TickSnapshot`] ahead of the playback cursor.
    Snapshot(TickSnapshot),
    /// Adjusts linear master output gain (`>= 0.0`).
    SetMasterGain(f64),
}

/// Listener world-frame [`Pose`] (`x` east, `y` north, `z` up, metres; `+X` right ear, `+Y`
/// forward gaze, `+Z` up) extracted from a viewport's [`ViewSpec`].
#[must_use]
pub fn listener_pose_of_view(view: &ViewSpec) -> Pose {
    let (to_eye, right, up) = view.basis();
    let eye = [
        view.target[0] + view.distance * to_eye[0],
        view.target[1] + view.distance * to_eye[1],
        view.target[2] + view.distance * to_eye[2],
    ];
    listener_pose_from_camera_basis(eye, to_eye, right, up)
}

/// Compiles `spec` into deterministic `R1` [`SoundSource`]s (one harmonic source per body plus any
/// glowing world emitter pieces, capped at [`MAX_SOURCES`]) and the scene's exact body [`Poses`].
///
/// # Errors
/// Returns a descriptive error if `spec.resolved()` or `Poses::try_new` refuses an invalid scene.
pub fn scene_sources_and_poses(spec: &SceneSpec) -> Result<(Vec<SoundSource>, Poses), String> {
    let resolved = spec.resolved()?;
    let poses = Poses::try_new(&resolved)?;
    let mut sources = Vec::new();

    for (idx, body) in resolved.bodies.iter().enumerate() {
        if sources.len() >= MAX_SOURCES {
            break;
        }
        // Bounded acoustic power in [1.0e-3, 4.0e-2] W so 1 .. 200 m propagation sits cleanly
        // inside 24-bit / f32 dynamic range without full-scale clipping.
        let mass_kg = if body.mass.is_finite() && body.mass > 0.0 { body.mass } else { 1.0 };
        let total_watts = (1.0e-3 * (1.0 + mass_kg.sqrt())).min(0.04);
        let f0 = 220.0 + 55.0 * ((idx % 8) as f64);
        let partials = vec![
            TonePartial { frequency_hz: f0, phase_turns: 0.0, weight: 0.40 },
            TonePartial { frequency_hz: 2.0 * f0, phase_turns: 0.125, weight: 0.30 },
            TonePartial { frequency_hz: 4.0 * f0, phase_turns: 0.25, weight: 0.18 },
            TonePartial { frequency_hz: 10.0 * f0, phase_turns: 0.375, weight: 0.12 },
        ];
        let mut ear_bands = [0.0; EAR_BANDS];
        for p in &partials {
            let b = SoundSource::octave_band_for_hz(p.frequency_hz);
            ear_bands[b] += total_watts * p.weight;
        }
        if let Ok(src) = SoundSource::try_new(
            SourceId(idx as u64),
            SourceAttachment::Body(idx as u64),
            ear_bands,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::MultiTone { partials },
        ) {
            sources.push(src);
        }
    }

    if let Some(world) = &resolved.world {
        let base_id = resolved.bodies.len() as u64;
        for (p_idx, piece) in world.pieces.iter().enumerate() {
            if sources.len() >= MAX_SOURCES {
                break;
            }
            if !world.materials.get(piece.material).is_some_and(|m| m.glow.is_some()) {
                continue;
            }
            let centre = match &piece.kind {
                cav_sim::world::PieceKind::Box { centre, .. } => Vec3::new(centre[0], centre[1], centre[2]),
                cav_sim::world::PieceKind::Terrain { .. } => continue,
            };
            let f0 = 330.0 + 40.0 * ((p_idx % 6) as f64);
            if let Ok(src) = SoundSource::tone(
                SourceId(base_id + (p_idx as u64)),
                SourceAttachment::World(Pose::at(centre)),
                f0,
                0.005,
            ) {
                sources.push(src);
            }
        }
    }

    Ok((sources, poses))
}

/// Builds one `R1` [`TickSnapshot`] for `tick` on `clock`, evaluating moving body poses along the
/// scene timeline `anchor_time + time_rate * t_audio`.
#[must_use]
pub fn build_scene_tick_snapshot(
    model: &DirectModel,
    clock: &SampleClock,
    tick: ControlTick,
    sources: &[SoundSource],
    poses: &Poses,
    (anchor_time, time_rate): (Time, f64),
    listener_pose: Pose,
) -> TickSnapshot {
    model.build_tick_snapshot(
        clock,
        tick,
        sources,
        |_| listener_pose,
        |src, t_audio| match src.attachment() {
            SourceAttachment::World(p) => p,
            SourceAttachment::Body(id) => {
                let idx = id as usize;
                if idx < poses.len() {
                    let scene_t = anchor_time.plus(Time::from_seconds(t_audio * time_rate));
                    poses.pose(idx, scene_t)
                } else {
                    Pose::at(Vec3::ZERO)
                }
            }
            SourceAttachment::Emitter(_) => Pose::at(Vec3::ZERO),
        },
    )
}

/// Default [`DirectConfig`] adapted to a live device's `sample_rate_hz` (`8 000 ..= 384 000 Hz`).
#[must_use]
pub fn live_direct_config(sample_rate_hz: u32) -> DirectConfig {
    let sr = sample_rate_hz.clamp(8_000, 384_000);
    // Up to 1.0 s of propagation delay, capped at MAX_DELAY_SAMPLES (96 000).
    let max_delay_samples = (sr as usize).min(cav_audio::MAX_DELAY_SAMPLES);
    DirectConfig { sample_rate_hz: sr, max_delay_samples, ..DirectConfig::default() }
}

#[inline]
fn sanitize_sample(x: f64, master_gain: f64) -> f64 {
    let g = if master_gain.is_finite() && master_gain >= 0.0 { master_gain } else { 0.0 };
    let scaled = x * g;
    if scaled.is_finite() { scaled.clamp(-1.0, 1.0) } else { 0.0 }
}

/// Formats rendered [`StereoFrame`]s into an interleaved `f32` hardware device buffer (`1`, `2` or
/// `>= 3` channels), clamping non-finite or out-of-range samples to `[-1.0, 1.0]`.
pub fn write_frames_f32(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [f32]) {
    if channels == 0 {
        out.fill(0.0);
        return;
    }
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitize_sample(f.left, master_gain) as f32;
        let r = sanitize_sample(f.right, master_gain) as f32;
        if channels == 1 {
            chunk[0] = 0.5 * (l + r);
        } else {
            chunk[0] = l;
            chunk[1] = r;
            for extra in &mut chunk[2..] {
                *extra = 0.0;
            }
        }
    }
}

/// Formats rendered [`StereoFrame`]s into an interleaved `f64` hardware device buffer.
pub fn write_frames_f64(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [f64]) {
    if channels == 0 {
        out.fill(0.0);
        return;
    }
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitize_sample(f.left, master_gain);
        let r = sanitize_sample(f.right, master_gain);
        if channels == 1 {
            chunk[0] = 0.5 * (l + r);
        } else {
            chunk[0] = l;
            chunk[1] = r;
            for extra in &mut chunk[2..] {
                *extra = 0.0;
            }
        }
    }
}

/// Formats rendered [`StereoFrame`]s into an interleaved signed 16-bit PCM (`i16`) device buffer.
pub fn write_frames_i16(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [i16]) {
    if channels == 0 {
        out.fill(0);
        return;
    }
    let quant = |s: f64| -> i16 { (s * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16 };
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitize_sample(f.left, master_gain);
        let r = sanitize_sample(f.right, master_gain);
        if channels == 1 {
            chunk[0] = quant(0.5 * (l + r));
        } else {
            chunk[0] = quant(l);
            chunk[1] = quant(r);
            for extra in &mut chunk[2..] {
                *extra = 0;
            }
        }
    }
}

/// Formats rendered [`StereoFrame`]s into an interleaved unsigned 16-bit PCM (`u16`, midpoint
/// `32 768`) device buffer.
pub fn write_frames_u16(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [u16]) {
    if channels == 0 {
        out.fill(32_768);
        return;
    }
    let quant = |s: f64| -> u16 { ((s * 32_767.0) + 32_768.0).round().clamp(0.0, 65_535.0) as u16 };
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitize_sample(f.left, master_gain);
        let r = sanitize_sample(f.right, master_gain);
        if channels == 1 {
            chunk[0] = quant(0.5 * (l + r));
        } else {
            chunk[0] = quant(l);
            chunk[1] = quant(r);
            for extra in &mut chunk[2..] {
                *extra = 32_768;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_bridge_and_device_buffer_formatters_clamp_and_render_deterministically() {
        let pass = cav_sim::dev::pass();
        let view = ViewSpec::home(&pass);
        let listener = listener_pose_of_view(&view);
        assert!(listener.position.length() > 1.0);

        let (sources, poses) = scene_sources_and_poses(&pass).unwrap();
        assert_eq!(sources.len(), 1);
        let dcfg = live_direct_config(48_000);
        let model = DirectModel::try_new(dcfg).unwrap();
        let clock = SampleClock::default_48k();
        let snap0 = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::ZERO, 1.0),
            listener,
        );
        let snap0_again = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::ZERO, 1.0),
            listener,
        );
        assert_eq!(snap0, snap0_again, "scene R1 snapshot must be deterministic");

        // Control: advancing scene time on moving `pass` changes the retarded distance and delay.
        let snap_later = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::from_seconds(3.0), 1.0),
            listener,
        );
        assert_ne!(snap0.sources[0].delay_samples, snap_later.sources[0].delay_samples);

        // Device buffer formatters: mono downmix, stereo, 6-channel surround, and NaN/clipping safety.
        let frames = [
            StereoFrame::new(0.5, -0.25),
            StereoFrame::new(2.5, -3.0),
            StereoFrame::new(f64::NAN, f64::INFINITY),
        ];
        let mut f32_stereo = [0.0f32; 6];
        write_frames_f32(&frames, 2, 1.0, &mut f32_stereo);
        assert_eq!(f32_stereo, [0.5, -0.25, 1.0, -1.0, 0.0, 0.0]);

        let mut f32_mono = [0.0f32; 3];
        write_frames_f32(&frames, 1, 1.0, &mut f32_mono);
        assert!((f32_mono[0] - 0.125).abs() < 1.0e-6);
        assert_eq!(f32_mono[1], 0.0);
        assert_eq!(f32_mono[2], 0.0);

        let mut i16_surround = [1i16; 12];
        write_frames_i16(&frames[..2], 6, 1.0, &mut i16_surround);
        assert_eq!(i16_surround[0], 16_384);
        assert_eq!(i16_surround[1], -8_192);
        assert_eq!(&i16_surround[2..6], &[0, 0, 0, 0]);
        assert_eq!(i16_surround[6], 32_767);
        assert_eq!(i16_surround[7], -32_767);

        let mut u16_buf = [0u16; 4];
        write_frames_u16(&frames[1..3], 2, 1.0, &mut u16_buf);
        assert_eq!(u16_buf, [65_535, 1, 32_768, 32_768]);

        // Control arm: raw unchecked f64 -> f32 cast without sanitize_sample leaks NaN and > 1.0.
        let raw_unchecked = [frames[1].left as f32, frames[2].left as f32];
        assert!(raw_unchecked[0] > 1.0 && raw_unchecked[1].is_nan());

        // Shell `audio` command: starts in R0 off, gracefully starts (`Active` or `Unavailable` on
        // headless runners without panicking), stops back to R0, and refuses unknown modes without
        // touching the engine journal.
        let mut shell = crate::Shell::new();
        assert_eq!(shell.run("audio").unwrap(), "audio: off (R0)");
        let started = shell.run("audio on").unwrap();
        assert!(
            started.starts_with("audio: R1 active") || started.starts_with("audio: unavailable"),
            "{started}"
        );
        assert_eq!(shell.run("audio off").unwrap(), "audio: off (R0)");
        assert!(shell.run("audio bogus").unwrap_err().contains("audio <"));
        assert!(shell.engine.journal().is_empty());
    }
}
