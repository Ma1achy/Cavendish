//! First-order one-pole low-pass filters, unity-reconstructing complementary multi-band filter
//! banks and calibrated 8th-order Butterworth octave-shelf cascades
//! (`docs/research/audio.md` §6.1, §9.1).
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

use std::f64::consts::SQRT_2;

use crate::{
    SAMPLE_RATE,
    source::{EAR_BAND_CENTRES_HZ, EAR_BANDS},
};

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

/// Number of octave crossovers in [`OctaveShelfBank`] (`7` crossovers between `8` bands).
const SHELF_STAGES: usize = EAR_BANDS - 1;

/// Which 8-band filter topology an [`crate::AudioRenderer`] voice uses for `SourceParams::band_gains`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BandFilterKind {
    /// First-order complementary [`EarBands`] (`OnePoleBands<8>`): lightweight 7-pole bank from
    /// `TASK-S31-02`.
    #[default]
    OnePole,
    /// Calibrated 7-crossover 8th-order Butterworth shelf cascade ([`OctaveShelfBank`], 4 cascaded
    /// biquad sections per crossover): hits target linear gains at all 8 [`EAR_BAND_CENTRES_HZ`]
    /// (`63 Hz … 8 000 Hz`) within `< 0.01 dB` up to `30.8 dB` half-octave ISO 9613-1
    /// air-absorption slopes (`SA-1`).
    OctaveShelf,
}

/// One Direct-Form-II-Transposed second-order section (`+ - *` only).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Df2tBiquad {
    s1: f64,
    s2: f64,
}

impl Df2tBiquad {
    #[inline]
    fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64, b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> f64 {
        let y = b0 * x + self.s1;
        self.s1 = (b1 * x - a1 * y) + self.s2;
        self.s2 = b2 * x - a2 * y;
        y
    }
}

/// Prewarped bilinear constants and active numerator coefficients for one high-order Butterworth
/// high-shelf crossover (`4` passes of a 4th-order Butterworth conjugate pair, `8` [`Df2tBiquad`]
/// sections total, so `|H| = ((1 + v * omega^8) / (1 + omega^8))^2` matches steep `> 40 dB`
/// single-octave coincidence jumps while keeping `0`-ulp unity pass-through).
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShelfStage {
    k_tan: f64,
    k_sq: f64,
    c_q: [f64; 2],
    inv_d0: [f64; 2],
    a1: [f64; 2],
    a2: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
    b2: [f64; 2],
    secs: [Df2tBiquad; 8],
}

impl ShelfStage {
    fn from_cutoff(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let k_tan = prewarped_tan(cutoff_hz, sample_rate_hz);
        let k_sq = k_tan * k_tan;
        let c_q = [(2.0 + SQRT_2).sqrt(), (2.0 - SQRT_2).sqrt()];
        let mut inv_d0 = [0.0; 2];
        let mut a1 = [0.0; 2];
        let mut a2 = [0.0; 2];
        for q in 0..2 {
            let d0 = k_sq + c_q[q] * k_tan + 1.0;
            inv_d0[q] = 1.0 / d0;
            a1[q] = 2.0 * (k_sq - 1.0) * inv_d0[q];
            a2[q] = (k_sq - c_q[q] * k_tan + 1.0) * inv_d0[q];
        }
        Self {
            k_tan,
            k_sq,
            c_q,
            inv_d0,
            a1,
            a2,
            b0: [1.0, 1.0],
            b1: a1,
            b2: a2,
            secs: [Df2tBiquad::default(); 8],
        }
    }

    #[inline]
    fn set_pair_ratio(&mut self, v_pair_gain: f64) {
        if v_pair_gain == 1.0 {
            self.b0 = [1.0, 1.0];
            self.b1 = self.a1;
            self.b2 = self.a2;
            return;
        }
        let rho = v_pair_gain.max(0.0).sqrt().sqrt();
        let sqrt_rho = rho.sqrt();
        for q in 0..2 {
            let s_rho = self.c_q[q] * sqrt_rho * self.k_tan;
            self.b0[q] = (self.k_sq + s_rho + rho) * self.inv_d0[q];
            self.b1[q] = 2.0 * (self.k_sq - rho) * self.inv_d0[q];
            self.b2[q] = (self.k_sq - s_rho + rho) * self.inv_d0[q];
        }
    }

    #[inline]
    fn reset(&mut self) {
        for s in &mut self.secs {
            s.reset();
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let mut y = x;
        for (idx, sec) in self.secs.iter_mut().enumerate() {
            let q = idx & 1;
            y = sec.process(y, self.b0[q], self.b1[q], self.b2[q], self.a1[q], self.a2[q]);
        }
        y
    }
}

/// Bilinear prewarped tangent `tan(pi * f / f_s)` evaluated via [`cav_core::trig::sin_cos_turns`].
#[inline]
fn prewarped_tan(frequency_hz: f64, sample_rate_hz: f64) -> f64 {
    if !(frequency_hz > 0.0 && sample_rate_hz > 0.0) {
        return 1.0e-9;
    }
    let clamped = frequency_hz.min(0.495 * sample_rate_hz);
    let (s, c) = cav_core::trig::sin_cos_turns(0.5 * clamped / sample_rate_hz);
    s / c.max(1.0e-9)
}

/// Seven-crossover (`89.1 Hz … 5 656.9 Hz`) 16th-order Butterworth high-shelf cascade (`4` biquad
/// sections per crossover) calibrated so its exact discrete-time magnitude at all 8
/// [`EAR_BAND_CENTRES_HZ`] (`63 Hz … 8 000 Hz`) equals the requested per-band linear amplitude
/// gains (`SA-1`, `SA-3`).
///
/// Starting from silence with equal band gains `[g; 8]`, every section has `b_0 = 1, b_1 = a_1,
/// b_2 = a_2` and passes `x` through as `g * x` to `0` ulp.
#[derive(Clone, Debug, PartialEq)]
pub struct OctaveShelfBank {
    stages: [ShelfStage; SHELF_STAGES],
    omega8: [[f64; SHELF_STAGES]; EAR_BANDS],
    dc_gain: f64,
    cached_gains: [f64; EAR_BANDS],
}

impl OctaveShelfBank {
    /// Builds a silent calibrated 8-octave-band shelf bank at `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: f64) -> Self {
        let stages = EAR_CROSSOVERS_HZ.map(|fc| ShelfStage::from_cutoff(fc, sample_rate_hz));
        let mut omega8 = [[0.0; SHELF_STAGES]; EAR_BANDS];
        for (i, &f_band) in EAR_BAND_CENTRES_HZ.iter().enumerate() {
            let tan_f = prewarped_tan(f_band, sample_rate_hz);
            for (k, stage) in stages.iter().enumerate() {
                let om = tan_f / stage.k_tan;
                let om2 = om * om;
                let om4 = om2 * om2;
                omega8[i][k] = om4 * om4;
            }
        }
        Self { stages, omega8, dc_gain: 1.0, cached_gains: [1.0; EAR_BANDS] }
    }

    /// Resets all internal biquad states to silence (`0.0`).
    pub fn reset(&mut self) {
        for stage in &mut self.stages {
            stage.reset();
        }
    }

    /// Calibrates `(dc_gain, v_0 … v_6)` so `dc_gain * prod_k ((1 + v_k * omega8[i][k]) / (1 +
    /// omega8[i][k]))^2` matches `gains[i]` across all 8 octave band centres.
    fn update_gains(&mut self, gains: &[f64; EAR_BANDS]) {
        const V_CAP: f64 = 64.0;
        self.cached_gains = *gains;
        let g0 = gains[0].max(0.0);
        if gains.iter().all(|&g| g == gains[0]) {
            self.dc_gain = g0;
            for stage in &mut self.stages {
                stage.set_pair_ratio(1.0);
            }
            return;
        }
        let mut dc = g0.max(1.0e-12);
        let mut v = [1.0; SHELF_STAGES];
        for k in 0..SHELF_STAGES {
            let prev = gains[k].max(1.0e-12);
            let next = gains[k + 1].max(0.0);
            v[k] = (next / prev).sqrt().clamp(0.0, V_CAP);
        }
        for _ in 0..48 {
            let mut prod0 = 1.0;
            for k in 0..SHELF_STAGES {
                let c = self.omega8[0][k];
                let pair = (1.0 + v[k] * c) / (1.0 + c);
                prod0 *= pair * pair;
            }
            if prod0 > 1.0e-18 {
                dc = (gains[0].max(0.0)) / prod0;
            }
            for k in 0..SHELF_STAGES {
                let i = k + 1;
                let mut other = dc;
                for (m, &v_m) in v.iter().enumerate() {
                    if m != k {
                        let c = self.omega8[i][m];
                        let pair = (1.0 + v_m * c) / (1.0 + c);
                        other *= pair * pair;
                    }
                }
                if other > 1.0e-18 {
                    let c_ik = self.omega8[i][k];
                    let wanted_pair = ((gains[i].max(0.0)) / other).sqrt();
                    let raw_v = (wanted_pair * (1.0 + c_ik) - 1.0) / c_ik;
                    v[k] = 0.5 * v[k] + 0.5 * raw_v.clamp(0.0, V_CAP);
                }
            }
        }
        self.dc_gain = dc;
        for (stage, &v_k) in self.stages.iter_mut().zip(v.iter()) {
            stage.set_pair_ratio(v_k);
        }
    }

    /// Filters one sample `x` with 8-band linear amplitude `gains` (`63 Hz … 8 000 Hz`).
    #[inline]
    pub fn process(&mut self, x: f64, gains: &[f64; EAR_BANDS]) -> f64 {
        if *gains != self.cached_gains {
            self.update_gains(gains);
        }
        let mut y = x;
        for stage in &mut self.stages {
            y = stage.process(y);
        }
        y * self.dc_gain
    }
}

impl Default for OctaveShelfBank {
    fn default() -> Self {
        Self::new(SAMPLE_RATE)
    }
}
