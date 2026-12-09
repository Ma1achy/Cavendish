//! First-order one-pole low-pass filters and unity-reconstructing complementary multi-band filter
//! banks (`docs/research/audio.md` §6.1, §9.1).
//!
//! Each [`OnePole`] stage advances by `z <- z + a * (x - z)` using `+ - *` only, with `a` derived
//! from the `-3 dB` cutoff frequency via [`OnePole::cutoff_to_coeff`] using
//! [`cav_core::trig::sin_turns`] and `+ * / sqrt` (exact `-3.0103 dB` power at `cutoff_hz`, zero
//! platform `libm`).
//!
//! [`OnePoleBands`] splits a signal across `N` contiguous frequency bands with `N - 1` cumulative
//! one-pole low-pass stages `L_0 … L_{N-2}`:
//! `b_0 = L_0(x)`, `b_k = L_k(x) - L_{k-1}(x)`, `b_{N-1} = x - L_{N-2}(x)`.
//! Applying per-band linear gains `g_0 … g_{N-1}` uses the cancellation-free telescoping identity
//! `y = g_{N-1} * x + sum_{k=0}^{N-2} (g_k - g_{k+1}) * L_k(x)`, which equals `g * x` to **0 ulp**
//! whenever all band gains equal `g`, while keeping every filter state warm continuously.

use crate::{SAMPLE_RATE, source::EAR_BANDS};

/// Default 7 octave-midpoint crossovers (`63 * sqrt(2) … 4 000 * sqrt(2) Hz`) separating the
/// 8 audible octave bands (`63, 125, 250, 500, 1 000, 2 000, 4 000, 8 000 Hz`).
pub const EAR_CROSSOVERS_HZ: [f64; EAR_BANDS - 1] = [
    89.095_454_429_504_98,
    176.776_695_296_636_9,
    353.553_390_593_273_8,
    707.106_781_186_547_6,
    1_414.213_562_373_095,
    2_828.427_124_746_19,
    5_656.854_249_492_38,
];

/// Default 3 crossovers (`250, 1 000, 4 000 Hz`) for a compact 4-band air/occlusion filter bank.
pub const FOUR_BAND_CROSSOVERS_HZ: [f64; 3] = [250.0, 1_000.0, 4_000.0];

/// Eight-band complementary one-pole bank aligned with [`crate::source::EAR_BAND_CENTRES_HZ`].
pub type EarBands = OnePoleBands<EAR_BANDS>;

/// Four-band complementary one-pole bank (`< 250 Hz`, `250..1 000 Hz`, `1..4 kHz`, `> 4 kHz`).
pub type FourBands = OnePoleBands<4>;

/// First-order recursive low-pass filter `z[n] = z[n - 1] + a * (x[n] - z[n - 1])`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnePole {
    coeff: f64,
    state: f64,
}

impl OnePole {
    /// Exact one-pole coefficient `a in [0, 1]` whose discrete-time transfer function
    /// `H(e^{j 2 pi f_c / f_s}) = a / (1 - (1 - a) e^{-j 2 pi f_c / f_s})` has squared magnitude
    /// `|H|^2 = 1/2` (`-3.0103 dB`) at `cutoff_hz`, computed via `+ - * / sqrt` and
    /// [`cav_core::trig::sin_turns`].
    ///
    /// Clamps `cutoff_hz <= 0` to `0.0` and `cutoff_hz >= 0.5 * sample_rate_hz` to `1.0`
    /// (pass-through).
    #[must_use]
    pub fn cutoff_to_coeff(cutoff_hz: f64, sample_rate_hz: f64) -> f64 {
        if !(cutoff_hz > 0.0 && sample_rate_hz > 0.0) {
            return 0.0;
        }
        let nyquist = 0.5 * sample_rate_hz;
        if cutoff_hz >= nyquist {
            return 1.0;
        }
        // c = 1 - cos(2 pi f_c / f_s) = 2 sin^2(pi f_c / f_s), avoiding cancellation near DC.
        let s = cav_core::trig::sin_turns(0.5 * cutoff_hz / sample_rate_hz);
        let c = 2.0 * s * s;
        let disc = (c * c + 2.0 * c).sqrt();
        (2.0 * c) / (c + disc)
    }

    /// Creates a silent low-pass filter for `cutoff_hz` at `sample_rate_hz`.
    #[must_use]
    pub fn from_cutoff(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        Self { coeff: Self::cutoff_to_coeff(cutoff_hz, sample_rate_hz), state: 0.0 }
    }

    /// Creates a silent low-pass filter directly from a dimensionless coefficient `a in [0, 1]`.
    #[must_use]
    pub fn from_coeff(coeff: f64) -> Self {
        Self { coeff: coeff.clamp(0.0, 1.0), state: 0.0 }
    }

    /// Current smoothing coefficient `a in [0, 1]`.
    #[must_use]
    pub const fn coeff(&self) -> f64 {
        self.coeff
    }

    /// Updates the filter's cutoff frequency at `sample_rate_hz` without resetting its state.
    pub fn set_cutoff(&mut self, cutoff_hz: f64, sample_rate_hz: f64) {
        self.coeff = Self::cutoff_to_coeff(cutoff_hz, sample_rate_hz);
    }

    /// Updates the smoothing coefficient `a in [0, 1]` directly without resetting state.
    pub fn set_coeff(&mut self, coeff: f64) {
        self.coeff = coeff.clamp(0.0, 1.0);
    }

    /// Current internal state `z`.
    #[must_use]
    pub const fn state(&self) -> f64 {
        self.state
    }

    /// Clears the internal state `z` to `0.0`.
    pub fn reset(&mut self) {
        self.state = 0.0;
    }

    /// Filters one sample `x` using the stored coefficient and returns the low-passed sample.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.state += self.coeff * (x - self.state);
        self.state
    }

    /// Filters one sample `x` with an explicit per-sample coefficient `coeff in [0, 1]`.
    #[inline]
    pub fn process_with_coeff(&mut self, x: f64, coeff: f64) -> f64 {
        let a = coeff.clamp(0.0, 1.0);
        self.coeff = a;
        self.state += a * (x - self.state);
        self.state
    }
}

/// Complementary `N`-band one-pole filter bank (`N >= 2`) whose sub-bands sum identically to the
/// input signal.
#[derive(Clone, Debug, PartialEq)]
pub struct OnePoleBands<const N: usize> {
    stages: [OnePole; N],
    active_crossovers: usize,
}

impl<const N: usize> OnePoleBands<N> {
    /// Builds an `N`-band bank from `N - 1` ascending crossover frequencies in hertz at
    /// `sample_rate_hz`. Any excess slots beyond `N - 1` are unused.
    #[must_use]
    pub fn new(crossovers_hz: &[f64], sample_rate_hz: f64) -> Self {
        assert!(N >= 2, "OnePoleBands requires at least 2 bands");
        let count = N - 1;
        assert_eq!(crossovers_hz.len(), count, "OnePoleBands<{N}> expects {count} crossover frequencies");
        let mut stages = [OnePole::from_coeff(0.0); N];
        let mut prev = 0.0f64;
        for (i, &fc) in crossovers_hz.iter().enumerate() {
            let clamped = if fc < prev { prev } else { fc };
            stages[i] = OnePole::from_cutoff(clamped, sample_rate_hz);
            prev = clamped;
        }
        Self { stages, active_crossovers: count }
    }

    /// Resets every internal one-pole filter stage to silence (`0.0`).
    pub fn reset(&mut self) {
        for stage in &mut self.stages[..self.active_crossovers] {
            stage.reset();
        }
    }

    /// Splits one input sample `x` into `N` complementary band samples `[b_0, …, b_{N-1}]` whose
    /// sum equals `x`.
    #[inline]
    pub fn split(&mut self, x: f64) -> [f64; N] {
        let mut bands = [0.0; N];
        let mut prev_low = 0.0;
        for i in 0..self.active_crossovers {
            let low = self.stages[i].process(x);
            bands[i] = low - prev_low;
            prev_low = low;
        }
        bands[N - 1] = x - prev_low;
        bands
    }

    /// Filters one sample `x` with per-band linear gains `gains` (`[g_0, …, g_{N-1}]`), updating
    /// all filter states and returning `g_{N-1} * x + sum_{k=0}^{N-2} (g_k - g_{k+1}) * L_k(x)`.
    ///
    /// When every entry of `gains` equals `g`, `(g_k - g_{k+1}) == 0.0` identically and the return
    /// value is `g * x` to `0` ulp.
    #[inline]
    pub fn process(&mut self, x: f64, gains: &[f64; N]) -> f64 {
        let mut acc = gains[N - 1] * x;
        for i in 0..self.active_crossovers {
            let low = self.stages[i].process(x);
            let diff = gains[i] - gains[i + 1];
            acc += diff * low;
        }
        acc
    }
}

impl EarBands {
    /// Default 8-octave-band complementary splitter at `sample_rate_hz` (`63 Hz … 8 kHz`).
    #[must_use]
    pub fn new_octave(sample_rate_hz: f64) -> Self {
        Self::new(&EAR_CROSSOVERS_HZ, sample_rate_hz)
    }
}

impl Default for EarBands {
    fn default() -> Self {
        Self::new_octave(SAMPLE_RATE)
    }
}

impl FourBands {
    /// Default 4-band complementary splitter at `sample_rate_hz` (`250 Hz, 1 kHz, 4 kHz`).
    #[must_use]
    pub fn new_default(sample_rate_hz: f64) -> Self {
        Self::new(&FOUR_BAND_CROSSOVERS_HZ, sample_rate_hz)
    }
}

impl Default for FourBands {
    fn default() -> Self {
        Self::new_default(SAMPLE_RATE)
    }
}
