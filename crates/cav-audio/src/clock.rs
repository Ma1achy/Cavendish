//! Independent audio sample clock, `1 024`-sample control ticks and pose interpolation between
//! engine steps (`docs/research/audio.md` §6.1, §9.1).
//!
//! The engine's fluid and rigid-body steps (for example `Δt = 0.05 s = 2 400` samples at
//! `48 000 Hz`) do not align with the audio control plane's `1 024`-sample [`ControlTick`]
//! (`21.333 ms`). Audio therefore keeps its own integer sample clock and asks the caller's motion
//! keyframes for the interpolated world [`Pose`] at each tick's exact sample instant.

use cav_core::maths::{Pose, Vec3};
use cav_core::time::Time;

use crate::{AudioError, CONTROL_TICK_SAMPLES, SAMPLE_RATE_HZ};

/// Index of a `1 024`-sample control-plane update on the audio sample clock (`0, 1, 2, …`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ControlTick(pub u64);

impl ControlTick {
    /// First audio sample index belonging to this control tick (`self.0 * 1 024`).
    #[must_use]
    pub const fn sample_start(self) -> u64 {
        self.0.saturating_mul(CONTROL_TICK_SAMPLES)
    }

    /// Control tick containing audio sample `sample_index`, and the sample's offset within the
    /// tick (`0 .. 1 024`).
    #[must_use]
    pub const fn of_sample(sample_index: u64) -> (Self, usize) {
        (Self(sample_index / CONTROL_TICK_SAMPLES), (sample_index % CONTROL_TICK_SAMPLES) as usize)
    }

    /// Instant of this control tick's start in seconds elapsed since sample `0` at
    /// `sample_rate_hz`.
    #[must_use]
    pub fn seconds(self, sample_rate_hz: u32) -> f64 {
        (self.sample_start() as f64) / (sample_rate_hz as f64)
    }
}

/// The audio subsystem's own sample-indexed clock, anchored at a scene start [`Time`] and stepping
/// at `1 / sample_rate_hz` seconds per sample without tying tick boundaries to engine steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleClock {
    sample_rate_hz: u32,
    origin: Time,
}

impl SampleClock {
    /// A clock running at `sample_rate_hz` anchored at `origin` on the scene timeline.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn try_new(sample_rate_hz: u32, origin: Time) -> Result<Self, AudioError> {
        if sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz });
        }
        Ok(Self { sample_rate_hz, origin })
    }

    /// Default `48 000 Hz` sample clock starting at [`Time::ZERO`].
    #[must_use]
    pub const fn default_48k() -> Self {
        Self { sample_rate_hz: SAMPLE_RATE_HZ, origin: Time::ZERO }
    }

    /// Sample rate in hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Scene [`Time`] corresponding to sample `0`.
    #[must_use]
    pub const fn origin(&self) -> Time {
        self.origin
    }

    /// Elapsed seconds from sample `0` to `sample_index`, seconds.
    #[must_use]
    pub fn sample_seconds(&self, sample_index: u64) -> f64 {
        (sample_index as f64) / (self.sample_rate_hz as f64)
    }

    /// Scene [`Time`] at `sample_index`, formed via [`Time::from_periods`] so long runs keep full
    /// sub-nanosecond precision past `2^20 s`.
    #[must_use]
    pub fn sample_time(&self, sample_index: u64) -> Time {
        let period = 1.0 / (self.sample_rate_hz as f64);
        let step = i64::try_from(sample_index).unwrap_or(i64::MAX);
        self.origin.plus(Time::from_periods(step, period))
    }

    /// Elapsed seconds from sample `0` to the start of `tick`, seconds.
    #[must_use]
    pub fn tick_seconds(&self, tick: ControlTick) -> f64 {
        tick.seconds(self.sample_rate_hz)
    }

    /// Scene [`Time`] at the start of `tick`.
    #[must_use]
    pub fn tick_time(&self, tick: ControlTick) -> Time {
        self.sample_time(tick.sample_start())
    }
}

impl Default for SampleClock {
    fn default() -> Self {
        Self::default_48k()
    }
}

/// One timestamped world-frame [`Pose`] sample handed to `cav-audio` from engine motion or a
/// solver step (`x` east, `y` north, `z` up, metres; `time_s` in seconds on the audio clock).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseKeyframe {
    /// Instant of the keyframe on the audio clock, seconds.
    pub time_s: f64,
    /// World-frame pose at `time_s` (position in metres, body-to-world unit quaternion).
    pub pose: Pose,
}

/// Linearly interpolates position (metres, world frame) and shortest-arc [`cav_core::Quat::nlerp`]
/// rotation between `a` (at `alpha = 0`) and `b` (at `alpha = 1`), using only `+ - * / sqrt`.
#[must_use]
pub fn interpolate_pose(a: Pose, b: Pose, alpha: f64) -> Pose {
    let alpha = alpha.clamp(0.0, 1.0);
    let one_minus = 1.0 - alpha;
    let position = Vec3::new(
        a.position.x * one_minus + b.position.x * alpha,
        a.position.y * one_minus + b.position.y * alpha,
        a.position.z * one_minus + b.position.z * alpha,
    );
    let rotation = a.rotation.nlerp(b.rotation, alpha);
    Pose { position, rotation }
}

/// Time-ordered pose keyframes sampled by [`ControlTick`]s that fall at arbitrary instants between
/// engine steps (`docs/research/audio.md` §9.1).
#[derive(Clone, Debug, Default)]
pub struct PoseTrack {
    keyframes: Vec<PoseKeyframe>,
}

impl PoseTrack {
    /// Builds a track from keyframes, sorting by `time_s` in ascending order and discarding any
    /// non-finite timestamps.
    #[must_use]
    pub fn new(mut keyframes: Vec<PoseKeyframe>) -> Self {
        keyframes.retain(|k| k.time_s.is_finite());
        keyframes.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        Self { keyframes }
    }

    /// Number of stored keyframes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keyframes.len()
    }

    /// Whether the track holds no keyframes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty()
    }

    /// Interpolated world-frame [`Pose`] at `time_s` seconds (clamped to the first/last keyframe
    /// outside the recorded span; origin identity pose if empty).
    #[must_use]
    pub fn sample_at(&self, time_s: f64) -> Pose {
        if self.keyframes.is_empty() {
            return Pose::at(Vec3::ZERO);
        }
        if self.keyframes.len() == 1 || time_s <= self.keyframes[0].time_s {
            return self.keyframes[0].pose;
        }
        let last = self.keyframes[self.keyframes.len() - 1];
        if time_s >= last.time_s {
            return last.pose;
        }
        let upper = self.keyframes.partition_point(|k| k.time_s <= time_s);
        let a = self.keyframes[upper - 1];
        let b = self.keyframes[upper];
        let dt = b.time_s - a.time_s;
        if dt <= 0.0 {
            return a.pose;
        }
        interpolate_pose(a.pose, b.pose, (time_s - a.time_s) / dt)
    }

    /// Interpolated world-frame [`Pose`] at the exact sample instant of `tick` on `clock`.
    #[must_use]
    pub fn sample_tick(&self, clock: &SampleClock, tick: ControlTick) -> Pose {
        self.sample_at(clock.tick_seconds(tick))
    }

    /// Zero-order-hold pose snapped to the latest keyframe at or before `time_s`: the control arm
    /// showing the stair-step error when control ticks are tied to `0.05 s` solver steps instead
    /// of interpolating.
    #[must_use]
    pub fn sample_step_hold(&self, time_s: f64) -> Pose {
        if self.keyframes.is_empty() {
            return Pose::at(Vec3::ZERO);
        }
        if time_s <= self.keyframes[0].time_s {
            return self.keyframes[0].pose;
        }
        let upper = self.keyframes.partition_point(|k| k.time_s <= time_s);
        self.keyframes[upper - 1].pose
    }
}
