//! Browser stub for live audio output (`TASK-S31-03`): one side of `cav-app`'s `audio` platform
//! seam (`audio/native.rs` is the `cpal` side; `TASK-S31-09` adds the Web Audio `AudioWorklet`
//! host).

use cav_audio::QualityRung;
use cav_core::time::Time;
use cav_sim::{SceneSpec, ViewSpec};

use crate::audio_scene::AudioHostState;

/// Live audio output controller owned by [`crate::Shell`] (`wasm32` seam).
#[derive(Default)]
pub struct AudioHost {
    state: AudioHostState,
}

impl AudioHost {
    /// Creates an audio host in `R0` ([`AudioHostState::Off`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current host state (`Off` or `Unavailable` on the web until `TASK-S31-09`).
    #[must_use]
    pub const fn state(&self) -> &AudioHostState {
        &self.state
    }

    /// Whether a live hardware output stream is currently running (`false` until `TASK-S31-09`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        false
    }

    /// Total stereo frames rendered (`0` while inactive).
    #[must_use]
    pub const fn played_samples(&self) -> u64 {
        0
    }

    /// Count of late control ticks logged (`0` while inactive).
    #[must_use]
    pub const fn late_tick_count(&self) -> u64 {
        0
    }

    /// Reports that the browser `AudioWorklet` host lands in `TASK-S31-09` without panicking.
    pub fn start(&mut self) -> &AudioHostState {
        self.start_rung(QualityRung::R1)
    }

    /// Transitions to `R0` or reports that the browser `AudioWorklet` host lands in `TASK-S31-09`.
    pub fn start_rung(&mut self, rung: QualityRung) -> &AudioHostState {
        if rung == QualityRung::R0 {
            self.stop();
            return &self.state;
        }
        if rung == QualityRung::R4 {
            self.state = AudioHostState::Unavailable {
                reason: "R4 full traced propagation is native-only (R0..R3 on web)".to_owned(),
            };
            return &self.state;
        }
        self.state = AudioHostState::Unavailable {
            reason: "browser AudioWorklet host lands in TASK-S31-09".to_owned(),
        };
        &self.state
    }

    /// Resets the host state to `R0` ([`AudioHostState::Off`]).
    pub fn stop(&mut self) {
        self.state = AudioHostState::Off;
    }

    /// No-op on the web until `TASK-S31-09` wires `postMessage` tick snapshots to the worklet.
    pub const fn sync_frame(
        &mut self,
        _spec: &SceneSpec,
        _generation: u64,
        _playhead: Time,
        _playing: bool,
        _speed: f64,
        _view: &ViewSpec,
    ) {
    }
}
