//! Smooth raised-cosine parameter ramps (`>= 30 ms`, `docs/research/audio.md` §2.8, `SA-6`) with
//! `C^2`-continuous mid-ramp retargeting.
//!
//! Every control-rate target (gain, occlusion, per-band filter weight, stereo pan) is smoothed
//! across at least `30 ms` (`1 440` samples at `48 kHz`).
//!
//! From rest, [`Ramp`] follows the exact raised-cosine curve
//! `start + (target - start) * (0.5 - 0.5 * cos(pi * k / L))` evaluated through
//! [`cav_core::trig::cos_turns`], keeping spectral splatter more than `100 Hz` from a `1 kHz`
//! carrier below `-60 dB` for a `-20 dB` change.
//!
//! Because control ticks arrive every `1 024` samples (`21.33 ms`) while ramps span `>= 1 440`
//! samples (`>= 30 ms`), live voices routinely retarget mid-ramp. Resetting the slope to zero on a
//! mid-ramp retarget creates a `C^0` corner (`-46.9 dB`), and matching slope alone leaves a `C^1`
//! curvature jump (`-59.9 dB` on an abrupt mid-ramp reversal). [`Ramp::set_target`] therefore
//! carries both instantaneous slope `v_0` and second derivative `a_0` into the quintic boundary
//! correction `(1 - u)^3 * u * (V + C * u)` (`u = k / L`, `V = L * v_0`,
//! `C = 3 * V + 0.5 * (L^2 * a_0 - (pi^2 / 2) * (target - start))`), giving exact `C^2`
//! continuity across every mid-ramp retarget while reducing identically (`0` ulp) to the pure
//! raised cosine when starting from rest.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::{AudioError, DEFAULT_RAMP_SAMPLES, min_ramp_samples_for_rate};

/// Half of `pi^2`, the second derivative of `0.5 - 0.5 * cos(pi * u)` at `u = 0`.
const HALF_PI_SQ: f64 = 0.5 * PI * PI;

/// Click-free raised-cosine scalar parameter smoother with `C^2`-continuous retargeting.
///
/// Units match whatever scalar the ramp smooths (dimensionless linear gain, stereo pan in
/// `[-1, 1]`, or fractional delay in samples).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp {
    start: f64,
    hermite_v: f64,
    hermite_c: f64,
    retargeted: bool,
    target: f64,
    duration_samples: usize,
    position: usize,
}

impl Ramp {
    /// Creates a ramp settled at `initial` whose transitions span `duration_samples` at
    /// `sample_rate_hz`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`, or
    /// [`AudioError::RampTooShort`] if `duration_samples` is below the `30 ms` click-free bound
    /// (`1 440` samples at `48 000 Hz`).
    pub fn try_new(initial: f64, duration_samples: usize, sample_rate_hz: u32) -> Result<Self, AudioError> {
        if sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz });
        }
        let min_samples = min_ramp_samples_for_rate(sample_rate_hz);
        if duration_samples < min_samples {
            return Err(AudioError::RampTooShort { requested_samples: duration_samples, min_samples });
        }
        Ok(Self {
            start: initial,
            hermite_v: 0.0,
            hermite_c: 0.0,
            retargeted: false,
            target: initial,
            duration_samples,
            position: duration_samples,
        })
    }

    /// Creates a ramp settled at `initial` using [`DEFAULT_RAMP_SAMPLES`] (`50 ms` = `2 400`
    /// samples at `48 kHz`).
    #[must_use]
    pub const fn new_default(initial: f64) -> Self {
        Self {
            start: initial,
            hermite_v: 0.0,
            hermite_c: 0.0,
            retargeted: false,
            target: initial,
            duration_samples: DEFAULT_RAMP_SAMPLES,
            position: DEFAULT_RAMP_SAMPLES,
        }
    }

    /// Creates a ramp with an unrestricted sample duration (`0` for an instant step, or `< 30 ms`
    /// for control-arm splatter measurements in `SA-6`). Production DSP uses [`Self::try_new`] or
    /// [`Self::new_default`].
    #[must_use]
    pub const fn unclamped(initial: f64, duration_samples: usize) -> Self {
        Self {
            start: initial,
            hermite_v: 0.0,
            hermite_c: 0.0,
            retargeted: false,
            target: initial,
            duration_samples,
            position: duration_samples,
        }
    }

    /// Configured transition length, in samples.
    #[must_use]
    pub const fn duration_samples(&self) -> usize {
        self.duration_samples
    }

    /// Current target value.
    #[must_use]
    pub const fn target(&self) -> f64 {
        self.target
    }

    /// Whether the ramp has finished moving and now sits at [`Self::target`] with zero derivatives.
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        self.position >= self.duration_samples
    }

    /// Exact instantaneous value at the current sample position without advancing.
    #[must_use]
    pub fn current(&self) -> f64 {
        if self.duration_samples == 0 || self.position >= self.duration_samples {
            return self.target;
        }
        let len = self.duration_samples as f64;
        let u = (self.position as f64) / len;
        let blend = 0.5 - 0.5 * cav_core::trig::cos_turns(0.5 * u);
        let base = self.start + (self.target - self.start) * blend;
        if !self.retargeted {
            base
        } else {
            let om = 1.0 - u;
            let q = om * om * om;
            let p = u * (self.hermite_v + self.hermite_c * u);
            base + q * p
        }
    }

    /// Instantaneous per-sample first derivative `dg / dn` at the current sample position (`0.0`
    /// when settled), computed via [`cav_core::trig::sin_turns`] and `+ - * /` only.
    #[must_use]
    pub fn velocity(&self) -> f64 {
        if self.duration_samples == 0 || self.position >= self.duration_samples {
            return 0.0;
        }
        let len = self.duration_samples as f64;
        let u = (self.position as f64) / len;
        let base_du = (self.target - self.start) * FRAC_PI_2 * cav_core::trig::sin_turns(0.5 * u);
        let total_du = if !self.retargeted {
            base_du
        } else {
            let om = 1.0 - u;
            let om2 = om * om;
            let p = u * (self.hermite_v + self.hermite_c * u);
            let dp = self.hermite_v + 2.0 * self.hermite_c * u;
            base_du - 3.0 * om2 * p + (om2 * om) * dp
        };
        total_du / len
    }

    /// Instantaneous per-sample second derivative `d^2 g / dn^2` at the current sample position
    /// (`0.0` when settled), computed via [`cav_core::trig::cos_turns`] and `+ - * /` only.
    #[must_use]
    pub fn acceleration(&self) -> f64 {
        if self.duration_samples == 0 || self.position >= self.duration_samples {
            return 0.0;
        }
        let len = self.duration_samples as f64;
        let u = (self.position as f64) / len;
        let base_d2u = (self.target - self.start) * HALF_PI_SQ * cav_core::trig::cos_turns(0.5 * u);
        let total_d2u = if !self.retargeted {
            base_d2u
        } else {
            let om = 1.0 - u;
            let om2 = om * om;
            let p = u * (self.hermite_v + self.hermite_c * u);
            let dp = self.hermite_v + 2.0 * self.hermite_c * u;
            let d2p = 2.0 * self.hermite_c;
            base_d2u + 6.0 * om * p - 6.0 * om2 * dp + (om2 * om) * d2p
        };
        total_d2u / (len * len)
    }

    /// Immediately jumps current value and target to `value` with zero derivatives (for voice
    /// initialisation before playback starts).
    pub fn snap(&mut self, value: f64) {
        self.start = value;
        self.hermite_v = 0.0;
        self.hermite_c = 0.0;
        self.retargeted = false;
        self.target = value;
        self.position = self.duration_samples;
    }

    /// Sets a new target value. If `new_target` differs from the existing target, begins a fresh
    /// `duration_samples` transition: pure raised cosine when starting from rest, or
    /// `C^2`-continuous raised cosine + quintic boundary correction when retargeted mid-ramp.
    pub fn set_target(&mut self, new_target: f64) {
        if new_target == self.target {
            return;
        }
        if self.duration_samples == 0 {
            self.snap(new_target);
            self.position = 0;
            return;
        }
        if self.is_settled() {
            self.start = self.target;
            self.hermite_v = 0.0;
            self.hermite_c = 0.0;
            self.retargeted = false;
            self.target = new_target;
            self.position = 0;
            return;
        }
        let len = self.duration_samples as f64;
        let cur = self.current();
        let v0 = self.velocity();
        let a0 = self.acceleration();
        let delta = new_target - cur;
        let big_v = len * v0;
        let big_a = len * len * a0;
        let base_d2u_0 = HALF_PI_SQ * delta;
        self.start = cur;
        self.hermite_v = big_v;
        self.hermite_c = 3.0 * big_v + 0.5 * (big_a - base_d2u_0);
        self.retargeted = true;
        self.target = new_target;
        self.position = 0;
    }

    /// Control-arm variant of [`Self::set_target`] that preserves value (`C^0`) but zeroes the
    /// initial derivatives on a mid-ramp retarget, exposing the `-46.9 dB` corner click that
    /// [`Self::set_target`] eliminates.
    pub fn set_target_c0_corner(&mut self, new_target: f64) {
        if new_target == self.target {
            return;
        }
        self.start = self.current();
        self.hermite_v = 0.0;
        self.hermite_c = 0.0;
        self.retargeted = false;
        self.target = new_target;
        self.position = 0;
    }

    /// Returns the smoothed parameter value for the current audio sample and advances by one
    /// sample.
    #[inline]
    pub fn next_sample(&mut self) -> f64 {
        if self.duration_samples == 0 || self.position >= self.duration_samples {
            return self.target;
        }
        let val = self.current();
        self.position += 1;
        if self.position >= self.duration_samples {
            self.retargeted = false;
            self.hermite_v = 0.0;
            self.hermite_c = 0.0;
        }
        val
    }
}
