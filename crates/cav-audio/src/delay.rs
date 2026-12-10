//! Variable fractional delay lines (`docs/research/audio.md` §2.1, §6.2 `SA-8`).
//!
//! [`DelayLine`] stores a power-of-two circular history of `f64` samples and reads at arbitrary
//! non-integer delays using:
//! - [`DelayKind::Cubic`]: 4-point cubic Lagrange interpolation (`<= -106 dB` error at `1 kHz` and
//!   `-44.4 dB` at `6 kHz` on a `20 m/s` Doppler pass at `48 kHz`);
//! - [`DelayKind::Sinc16`]: 16-tap Kaiser-windowed sinc (`beta = 6`, `-74.4 dB` at `1 kHz` and
//!   `-71.4 dB` at `6 kHz`), evaluated via [`crate::portable_sinc`] and [`crate::bessel_i0`];
//! - [`DelayKind::Nearest`] and [`DelayKind::Linear`]: low-order baselines kept for the paired
//!   failing control arms of `SA-8` (`-28.5 dB` at `1 kHz` for nearest; `-25.2 dB` at `6 kHz` for
//!   linear).

use crate::{AudioError, MAX_DELAY_SAMPLES, bessel_i0, portable_floor_i64, portable_rint_i64, portable_sinc};

/// Kaiser shape parameter `beta` for [`DelayKind::Sinc16`] (`docs/research/audio/audio_signal.py`
/// F1).
const KAISER_BETA: f64 = 6.0;

/// Half-width of the 16-tap sinc kernel (`k in -7 ..= 8`, window radius `8.0` samples).
const SINC16_HALF_WIDTH: f64 = 8.0;

/// Fractional-delay interpolation rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DelayKind {
    /// Nearest-integer sample (`np.rint` ties-to-even): low-order control arm for `SA-8` (aliases
    /// and clicks under Doppler motion).
    Nearest,
    /// Two-tap linear blend: low-order control arm for `SA-8` (droops and errs by `-25.2 dB` at
    /// `6 kHz`).
    Linear,
    /// Four-point cubic Lagrange interpolation: default production rule for ordinary moving
    /// sources (`SA-8`).
    #[default]
    Cubic,
    /// Sixteen-tap Kaiser-windowed sinc (`beta = 6.0`): high-accuracy production rule for close or
    /// tonal Doppler sources (`SA-8`).
    Sinc16,
}

/// Circular-buffer fractional delay line in `f64` samples.
#[derive(Clone, Debug)]
pub struct DelayLine {
    buffer: Vec<f64>,
    mask: usize,
    max_delay_samples: usize,
    first_index: i64,
    next_index: i64,
    inv_i0_beta: f64,
}

impl DelayLine {
    /// Allocates a silent delay line supporting fractional delays in `0.0 ..= max_delay_samples`.
    ///
    /// # Errors
    /// Returns [`AudioError::DelayTooLong`] if `max_delay_samples > MAX_DELAY_SAMPLES` without
    /// allocating.
    pub fn try_new(max_delay_samples: usize) -> Result<Self, AudioError> {
        if max_delay_samples > MAX_DELAY_SAMPLES {
            return Err(AudioError::DelayTooLong {
                requested_samples: max_delay_samples,
                max_samples: MAX_DELAY_SAMPLES,
            });
        }
        // Extra margin for the 16-tap sinc kernel (-7..=8 around i0).
        let needed = max_delay_samples.saturating_add(32);
        let capacity = needed.next_power_of_two().max(64);
        Ok(Self {
            buffer: vec![0.0; capacity],
            mask: capacity - 1,
            max_delay_samples,
            first_index: 0,
            next_index: 0,
            inv_i0_beta: 1.0 / bessel_i0(KAISER_BETA),
        })
    }

    /// Maximum supported fractional delay, in samples.
    #[must_use]
    pub const fn max_delay_samples(&self) -> usize {
        self.max_delay_samples
    }

    /// Clears the history buffer and sets the next written sample index to `0`.
    pub fn reset(&mut self) {
        self.reset_at(0);
    }

    /// Clears the history buffer and anchors the next [`Self::push`] at signed integer sample
    /// index `start_index` (useful when pre-rolling negative emission times before `n = 0`).
    pub fn reset_at(&mut self, start_index: i64) {
        self.buffer.fill(0.0);
        self.first_index = start_index;
        self.next_index = start_index;
    }

    /// Appends one emitted sample at the current write index and advances the write cursor by one
    /// sample.
    #[inline]
    pub fn push(&mut self, sample: f64) {
        let slot = (self.next_index as u64 as usize) & self.mask;
        self.buffer[slot] = sample;
        self.next_index += 1;
        let cap = self.buffer.len() as i64;
        if self.next_index - self.first_index > cap {
            self.first_index = self.next_index - cap;
        }
    }

    /// Reads the stored sample at integer index `index`, returning `0.0` outside the recorded
    /// history window `[first_index, next_index)`.
    #[inline]
    #[must_use]
    pub fn sample_at(&self, index: i64) -> f64 {
        if index < self.first_index || index >= self.next_index {
            0.0
        } else {
            self.buffer[(index as u64 as usize) & self.mask]
        }
    }

    /// Reads the signal delayed by `delay_samples` behind the most recently pushed sample
    /// (`pos = last_written_index - delay_samples`), clamped to `[0.0, max_delay_samples]`.
    #[must_use]
    pub fn read(&self, delay_samples: f64, kind: DelayKind) -> f64 {
        if self.next_index <= self.first_index {
            return 0.0;
        }
        let clamped = delay_samples.clamp(0.0, self.max_delay_samples as f64);
        let current = (self.next_index - 1) as f64;
        let pos = current - clamped;
        let i0 = portable_floor_i64(pos);
        let fr = pos - (i0 as f64);

        match kind {
            DelayKind::Nearest => self.sample_at(portable_rint_i64(pos)),
            DelayKind::Linear => (1.0 - fr) * self.sample_at(i0) + fr * self.sample_at(i0 + 1),
            DelayKind::Cubic => {
                let sm1 = self.sample_at(i0 - 1);
                let s0 = self.sample_at(i0);
                let s1 = self.sample_at(i0 + 1);
                let s2 = self.sample_at(i0 + 2);
                let c_m1 = -fr * (fr - 1.0) * (fr - 2.0) / 6.0;
                let c_0 = (fr + 1.0) * (fr - 1.0) * (fr - 2.0) / 2.0;
                let c_1 = -(fr + 1.0) * fr * (fr - 2.0) / 2.0;
                let c_2 = (fr + 1.0) * fr * (fr - 1.0) / 6.0;
                c_m1 * sm1 + c_0 * s0 + c_1 * s1 + c_2 * s2
            }
            DelayKind::Sinc16 => {
                let mut sum = 0.0;
                let mut k = -7i64;
                while k <= 8 {
                    let x = (k as f64) - fr;
                    let ratio = x / SINC16_HALF_WIDTH;
                    let inside = 1.0 - ratio * ratio;
                    let arg = if inside > 0.0 { KAISER_BETA * inside.sqrt() } else { 0.0 };
                    let window = bessel_i0(arg) * self.inv_i0_beta;
                    sum += self.sample_at(i0 + k) * portable_sinc(x) * window;
                    k += 1;
                }
                sum
            }
        }
    }
}
