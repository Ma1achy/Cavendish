//! Real spherical-harmonic (**ACN/N3D in the Cavendish listener frame**) diffuse ambisonic bus
//! (`Order 1` = `4` ch, `Order 2` = `9` ch, `Order 3` = `16` ch) and ridge-regularised binaural
//! HRIR decoder (`TASK-S31-04`, `docs/research/audio.md` §§2.6, 6.2 `SA-5b`, §9.2).
//!
//! Conventions:
//! - **Coordinate frame (Cavendish listener frame, NOT external AmbiX B-format)**: listener local
//!   right-handed frame `(x_right, y_forward, z_up)` (`u = (u_x, u_y, u_z)` unit vector,
//!   `u_x = cos(el) sin(az_right)`, `u_y = cos(el) cos(az_right)`, `u_z = sin(el)`, clockwise
//!   azimuth from `+Y`, matching [`crate::hrtf`] and `docs/research/audio/audio_hrtf.py`). Under
//!   this internal convention `ACN 1` (`l = 1, m = -1`) points along `+X` (right ear), `ACN 2`
//!   (`l = 1, m = 0`) along `+Z` (up), and `ACN 3` (`l = 1, m = +1`) along `+Y` (forward gaze) —
//!   external AmbiX B-format (`+X` front, `+Y` left, `+Z` up, SN3D) would require permuting/negating
//!   lateral axes and scaling by [`sn3d_to_n3d_factor`];
//! - **Channel ordering**: Ambisonic Channel Number (**ACN**), `acn = l * (l + 1) + m` for degree
//!   `l = 0 ..= L` and order `m = -l ..= +l`, giving `(L + 1)^2` channels (`4`, `9`, `16` for
//!   orders `1`, `2`, `3`);
//! - **Normalisation**: orthonormal **N3D** real spherical harmonics (`integral_{S^2} Y_{lm} Y_{l'm'}
//!   dOmega = delta_{ll'} delta_{mm'}`, matching `sh_matrix` in
//!   `docs/research/audio/audio_hrtf.py`; multiply an **SN3D** channel of degree `l` by
//!   [`sn3d_to_n3d_factor`] `= sqrt(2 l + 1)` to convert SN3D -> N3D);
//! - **Bit-exact arithmetic**: [`sh_basis_n3d`] evaluates the exact Cartesian harmonic polynomials
//!   in `(u_x, u_y, u_z)` using **only** `+`, `-`, `*`, `/` and `sqrt` (zero trig calls and zero
//!   polar singularities at `el = ±90°`), and [`AmbisonicDecoder`] solves the ridge-regularised
//!   normal equations `(B^T B + lambda I) W = B^T H` via a deterministic `+ - * / sqrt` Cholesky
//!   factorisation.

use std::f64::consts::PI;
use std::sync::OnceLock;

use cav_core::maths::Vec3;

use crate::{
    AudioError, BLOCK_LEN, StereoFrame,
    hrtf::{HrirPair, HrtfSet, MAX_HRIR_TAPS, default_hrtf_set},
};

/// Maximum ambisonic spherical-harmonic order supported by [`AmbisonicDecoder`] and
/// [`AmbisonicBus`] (`Order 3`, `16` ACN channels).
pub const MAX_AMBISONIC_ORDER: usize = 3;

/// Maximum ACN channel count `(MAX_AMBISONIC_ORDER + 1)^2` (`16`).
pub const MAX_AMBISONIC_CHANNELS: usize = (MAX_AMBISONIC_ORDER + 1) * (MAX_AMBISONIC_ORDER + 1);

/// Default Tikhonov / ridge regularisation parameter `lambda` (`1.0e-3`, matching
/// `docs/research/audio/audio_hrtf.py` `E5` line 190) stabilising unmeasured lower-hemisphere
/// modes (`elevation < -40°`).
pub const DEFAULT_SH_RIDGE_LAMBDA: f64 = 1.0e-3;

/// Supported spherical-harmonic orders for the diffuse [`AmbisonicBus`] and `SA-5b` verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AmbisonicOrder {
    /// First-order ambisonics (`L = 1`, `4` ACN channels): `R3` real-time diffuse reverb bus
    /// (`~150–171 µs` horizontal ITD RMS error, unsuitable for direct sound; `SA-5b` control).
    #[default]
    Order1,
    /// Second-order ambisonics (`L = 2`, `9` ACN channels): `R4` native diffuse reverb bus
    /// (`~45–47 µs` horizontal ITD RMS error).
    Order2,
    /// Third-order ambisonics (`L = 3`, `16` ACN channels): `SA-5b` spatial-resolution benchmark
    /// (`<= 15 µs` horizontal ITD RMS error against direct `48 kHz` HRIRs).
    Order3,
}

impl AmbisonicOrder {
    /// Integer spherical-harmonic degree `L` (`1`, `2`, or `3`).
    #[must_use]
    pub const fn degree(self) -> usize {
        match self {
            Self::Order1 => 1,
            Self::Order2 => 2,
            Self::Order3 => 3,
        }
    }

    /// Number of ACN channels `(L + 1)^2` (`4`, `9`, or `16`).
    #[must_use]
    pub const fn channels(self) -> usize {
        let d = self.degree() + 1;
        d * d
    }
}

/// Scale factor `sqrt(2 * l + 1)` converting a Schmidt semi-normalised (**SN3D**) ambisonic channel
/// of degree `l` into an orthonormal (**N3D**) channel (`+ * sqrt` only). Dimensionless.
#[must_use]
pub fn sn3d_to_n3d_factor(degree_l: usize) -> f64 {
    ((2 * degree_l + 1) as f64).sqrt()
}

/// Evaluates the `(L + 1)^2` orthonormal **ACN/N3D** real spherical harmonics `Y_{l, m}(dir)` up
/// to `order` (`L <= 3`) in the **Cavendish listener frame** (`dir`: `+X` right ear, `+Y` forward
/// gaze, `+Z` up; `ACN 1` = `+X`, `ACN 2` = `+Z`, `ACN 3` = `+Y`) into `out[0 .. order.channels()]`,
/// using **only** `+`, `-`, `*`, `/` and `sqrt`.
///
/// Matches `sh_matrix` in `docs/research/audio/audio_hrtf.py` to `< 1e-15` across the entire unit
/// sphere (including the poles `z = ±1`).
pub fn sh_basis_n3d(dir: Vec3, order: AmbisonicOrder, out: &mut [f64; MAX_AMBISONIC_CHANNELS]) {
    let max_l = order.degree();
    let u = dir.normalised();
    let (ux, uy, uz) = if u == Vec3::ZERO { (0.0, 1.0, 0.0) } else { (u.x, u.y, u.z) };

    // Horizontal complex powers `(c_m, s_m) = (sin^m(theta) cos(m az), sin^m(theta) sin(m az))`
    // via `(uy + i ux)^m` (`uy = sin(theta) cos(az)`, `ux = sin(theta) sin(az)`).
    let mut cm = [0.0; MAX_AMBISONIC_ORDER + 1];
    let mut sm = [0.0; MAX_AMBISONIC_ORDER + 1];
    cm[0] = 1.0;
    sm[0] = 0.0;
    for m in 1..=max_l {
        cm[m] = cm[m - 1] * uy - sm[m - 1] * ux;
        sm[m] = sm[m - 1] * uy + cm[m - 1] * ux;
    }

    // Reduced associated Legendre polynomials `Q_{l, m}(uz) = P_l^m(uz) / sin^m(theta)` (no
    // Condon-Shortley phase), which are pure polynomials in `uz`.
    let mut q = [[0.0; MAX_AMBISONIC_ORDER + 1]; MAX_AMBISONIC_ORDER + 1];
    q[0][0] = 1.0;
    for m in 1..=max_l {
        q[m][m] = ((2 * m - 1) as f64) * q[m - 1][m - 1];
    }
    for m in 0..max_l {
        q[m + 1][m] = ((2 * m + 1) as f64) * uz * q[m][m];
    }
    for m in 0..=max_l {
        let mut deg_l = m + 2;
        while deg_l <= max_l {
            let num =
                ((2 * deg_l - 1) as f64) * uz * q[deg_l - 1][m] - ((deg_l + m - 1) as f64) * q[deg_l - 2][m];
            q[deg_l][m] = num / ((deg_l - m) as f64);
            deg_l += 1;
        }
    }

    let four_pi = 4.0 * PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    out.fill(0.0);
    for (deg_l, q_row) in q.iter().enumerate().take(max_l + 1) {
        for m_signed in -(deg_l as isize)..=(deg_l as isize) {
            let mm = m_signed.unsigned_abs();
            let acn = deg_l * (deg_l + 1) + ((deg_l as isize + m_signed) as usize) - deg_l;
            let fact_ratio = (factorial(deg_l - mm) as f64) / (factorial(deg_l + mm) as f64);
            let nrm = (((2 * deg_l + 1) as f64) / four_pi * fact_ratio).sqrt();
            let angular = if m_signed == 0 {
                q_row[0]
            } else if m_signed > 0 {
                sqrt2 * q_row[mm] * cm[mm]
            } else {
                sqrt2 * q_row[mm] * sm[mm]
            };
            out[acn] = nrm * angular;
        }
    }
}

#[inline]
const fn factorial(n: usize) -> u64 {
    let mut acc = 1u64;
    let mut k = 2usize;
    while k <= n {
        acc *= k as u64;
        k += 1;
    }
    acc
}

/// Returns the process-wide cached `[Order1, Order2, Order3]` [`AmbisonicDecoder`]s fitted to
/// [`default_hrtf_set`] once off the audio callback thread.
#[must_use]
pub fn default_ambisonic_decoders() -> &'static [AmbisonicDecoder; 3] {
    static DECODERS: OnceLock<[AmbisonicDecoder; 3]> = OnceLock::new();
    DECODERS.get_or_init(|| {
        let set = default_hrtf_set();
        [
            AmbisonicDecoder::fit_from_hrtf(&set, AmbisonicOrder::Order1, DEFAULT_SH_RIDGE_LAMBDA)
                .expect("built-in SADIE II D2 HrtfSet supports Order1 SH decode"),
            AmbisonicDecoder::fit_from_hrtf(&set, AmbisonicOrder::Order2, DEFAULT_SH_RIDGE_LAMBDA)
                .expect("built-in SADIE II D2 HrtfSet supports Order2 SH decode"),
            AmbisonicDecoder::fit_from_hrtf(&set, AmbisonicOrder::Order3, DEFAULT_SH_RIDGE_LAMBDA)
                .expect("built-in SADIE II D2 HrtfSet supports Order3 SH decode"),
        ]
    })
}

/// Precomputed ridge-regularised binaural spherical-harmonic FIR decoder (`(L + 1)^2` stereo tap
/// pairs at `48 000 Hz`).
#[derive(Clone, Debug, PartialEq)]
pub struct AmbisonicDecoder {
    order: AmbisonicOrder,
    tap_count: usize,
    left_filters: Vec<Vec<f64>>,
    right_filters: Vec<Vec<f64>>,
}

impl AmbisonicDecoder {
    /// Fits an [`AmbisonicDecoder`] of `order` to all directions in `hrtf` with Tikhonov ridge
    /// penalty `ridge_lambda` (`1.0e-3` default).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHrtfDataset`] if `ridge_lambda` is non-finite or `<= 0.0`, or
    /// if the Gram matrix is not positive-definite.
    pub fn fit_from_hrtf(
        hrtf: &HrtfSet,
        order: AmbisonicOrder,
        ridge_lambda: f64,
    ) -> Result<Self, AudioError> {
        Self::fit_from_subset(hrtf, order, ridge_lambda, |_| true)
    }

    /// Fits an [`AmbisonicDecoder`] of `order` using only the directions `i` of `hrtf` for which
    /// `include_entry(i)` returns `true` (used by `SA-5b` to hold out horizontal `10°` multiples,
    /// matching `docs/research/audio/audio_hrtf.py` `E5`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHrtfDataset`] if fewer directions than `order.channels()` are
    /// selected, `ridge_lambda <= 0.0`, or Cholesky factorisation fails.
    pub fn fit_from_subset(
        hrtf: &HrtfSet,
        order: AmbisonicOrder,
        ridge_lambda: f64,
        mut include_entry: impl FnMut(usize) -> bool,
    ) -> Result<Self, AudioError> {
        if !(ridge_lambda.is_finite() && ridge_lambda > 0.0) {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "ambisonic ridge_lambda must be finite and positive",
            });
        }
        let ch_count = order.channels();
        let tap_count = hrtf.tap_count();
        let entries = hrtf.entries();

        // Gram matrix `G = B^T B + lambda I` (`ch_count x ch_count`) and RHS `R_L, R_R`
        // (`ch_count x tap_count`).
        let mut gram = [[0.0; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS];
        for (c, row) in gram.iter_mut().enumerate().take(ch_count) {
            row[c] = ridge_lambda;
        }
        let mut rhs_left = vec![vec![0.0; tap_count]; ch_count];
        let mut rhs_right = vec![vec![0.0; tap_count]; ch_count];
        let mut used = 0usize;
        let mut basis = [0.0; MAX_AMBISONIC_CHANNELS];

        for (idx, entry) in entries.iter().enumerate() {
            if !include_entry(idx) {
                continue;
            }
            used += 1;
            sh_basis_n3d(entry.unit_dir, order, &mut basis);
            for r in 0..ch_count {
                let br = basis[r];
                for c in r..ch_count {
                    gram[r][c] += br * basis[c];
                }
                let rl = &mut rhs_left[r];
                let rr = &mut rhs_right[r];
                for t in 0..tap_count {
                    rl[t] += br * entry.raw_left[t];
                    rr[t] += br * entry.raw_right[t];
                }
            }
        }
        if used < ch_count {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "ambisonic fit subset has fewer directions than SH channels",
            });
        }
        for r in 0..ch_count {
            for c in 0..r {
                gram[r][c] = gram[c][r];
            }
        }

        let chol = cholesky_factor(&gram, ch_count)?;
        let mut left_filters = vec![vec![0.0; tap_count]; ch_count];
        let mut right_filters = vec![vec![0.0; tap_count]; ch_count];
        let mut col_b = [0.0; MAX_AMBISONIC_CHANNELS];
        let mut col_x = [0.0; MAX_AMBISONIC_CHANNELS];

        for t in 0..tap_count {
            for c in 0..ch_count {
                col_b[c] = rhs_left[c][t];
            }
            cholesky_solve(&chol, &col_b, ch_count, &mut col_x);
            for c in 0..ch_count {
                left_filters[c][t] = col_x[c];
            }

            for c in 0..ch_count {
                col_b[c] = rhs_right[c][t];
            }
            cholesky_solve(&chol, &col_b, ch_count, &mut col_x);
            for c in 0..ch_count {
                right_filters[c][t] = col_x[c];
            }
        }

        Ok(Self { order, tap_count, left_filters, right_filters })
    }

    /// Active [`AmbisonicOrder`].
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.order
    }

    /// Number of ACN channels `(L + 1)^2`.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.order.channels()
    }

    /// FIR tap count per channel (`16 ..= 256`).
    #[must_use]
    pub const fn tap_count(&self) -> usize {
        self.tap_count
    }

    /// Left-ear decoder FIR taps for ACN `channel`.
    #[must_use]
    pub fn left_filter(&self, channel: usize) -> &[f64] {
        &self.left_filters[channel]
    }

    /// Right-ear decoder FIR taps for ACN `channel`.
    #[must_use]
    pub fn right_filter(&self, channel: usize) -> &[f64] {
        &self.right_filters[channel]
    }

    /// Writes the reconstructed binaural FIR taps `(left_out, right_out)` (`self.tap_count`
    /// elements each) for a plane-wave point source arriving from listener-frame direction
    /// `dir_listener` (`sum_{ch} Y_ch(dir) * W_ch`, `SA-5b`) with zero heap allocations.
    pub fn reconstruct_hrir_into(&self, dir_listener: Vec3, left_out: &mut [f64], right_out: &mut [f64]) {
        let n = self.tap_count.min(left_out.len()).min(right_out.len());
        let ch_count = self.channels();
        let mut basis = [0.0; MAX_AMBISONIC_CHANNELS];
        sh_basis_n3d(dir_listener, self.order, &mut basis);
        left_out[..n].fill(0.0);
        right_out[..n].fill(0.0);
        for (c, &w) in basis.iter().enumerate().take(ch_count) {
            let lf = &self.left_filters[c];
            let rf = &self.right_filters[c];
            for t in 0..n {
                left_out[t] += w * lf[t];
                right_out[t] += w * rf[t];
            }
        }
    }

    /// Reconstructs the effective binaural [`HrirPair`] for a plane-wave point source arriving
    /// from listener-frame direction `dir_listener` (`sum_{ch} Y_ch(dir) * W_ch`, `SA-5b`).
    #[must_use]
    pub fn reconstruct_hrir(&self, dir_listener: Vec3) -> HrirPair {
        let mut left = vec![0.0; self.tap_count];
        let mut right = vec![0.0; self.tap_count];
        self.reconstruct_hrir_into(dir_listener, &mut left, &mut right);
        HrirPair { left, right }
    }
}

/// Stateful block-rate (`128`-sample) diffuse ambisonic bus (`Order 1` = `4` ch, `Order 2` = `9`
/// ch, `Order 3` = `16` ch) encoding arbitrary directional diffuse sends into ACN/N3D channels and
/// decoding the summed field once per block to binaural stereo (`docs/research/audio.md` §2.6, §9.2).
#[derive(Clone, Debug)]
pub struct AmbisonicBus {
    decoder: AmbisonicDecoder,
    staging: [[f64; BLOCK_LEN]; MAX_AMBISONIC_CHANNELS],
    history: [[f64; MAX_HRIR_TAPS]; MAX_AMBISONIC_CHANNELS],
    write_pos: usize,
    has_staged_energy: bool,
}

impl AmbisonicBus {
    /// Builds a silent [`AmbisonicBus`] of `order` fitted to `hrtf` with
    /// [`DEFAULT_SH_RIDGE_LAMBDA`] (`1.0e-3`).
    ///
    /// # Errors
    /// Propagates any [`AudioError`] from [`AmbisonicDecoder::fit_from_hrtf`].
    pub fn try_new(hrtf: &HrtfSet, order: AmbisonicOrder) -> Result<Self, AudioError> {
        let decoder = AmbisonicDecoder::fit_from_hrtf(hrtf, order, DEFAULT_SH_RIDGE_LAMBDA)?;
        Ok(Self::from_decoder(decoder))
    }

    /// Wraps a pre-fitted [`AmbisonicDecoder`] into a silent [`AmbisonicBus`].
    #[must_use]
    pub fn from_decoder(decoder: AmbisonicDecoder) -> Self {
        Self {
            decoder,
            staging: [[0.0; BLOCK_LEN]; MAX_AMBISONIC_CHANNELS],
            history: [[0.0; MAX_HRIR_TAPS]; MAX_AMBISONIC_CHANNELS],
            write_pos: 0,
            has_staged_energy: false,
        }
    }

    /// Active [`AmbisonicOrder`].
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.decoder.order()
    }

    /// Underlying [`AmbisonicDecoder`].
    #[must_use]
    pub const fn decoder(&self) -> &AmbisonicDecoder {
        &self.decoder
    }

    /// Resets both staging channels and FIR history rings to silence (`0.0`).
    pub fn reset(&mut self) {
        for ch in &mut self.staging {
            ch.fill(0.0);
        }
        for ch in &mut self.history {
            ch.fill(0.0);
        }
        self.write_pos = 0;
        self.has_staged_energy = false;
    }

    /// Zeros the `128`-sample ACN staging accumulator before encoding a new block's diffuse sends.
    pub fn clear_block(&mut self) {
        let ch_count = self.decoder.channels();
        for ch in self.staging.iter_mut().take(ch_count) {
            ch.fill(0.0);
        }
        self.has_staged_energy = false;
    }

    /// Encodes a `128`-sample mono stream arriving from listener-frame direction `dir_listener`
    /// with linear amplitude `gain` into the `(L + 1)^2` ACN/N3D staging channels.
    pub fn encode_mono_block(&mut self, dir_listener: Vec3, gain: f64, mono_block: &[f64; BLOCK_LEN]) {
        if !(gain.is_finite() && gain != 0.0) {
            return;
        }
        let ch_count = self.decoder.channels();
        let mut basis = [0.0; MAX_AMBISONIC_CHANNELS];
        sh_basis_n3d(dir_listener, self.decoder.order(), &mut basis);
        for (c, &b) in basis.iter().enumerate().take(ch_count) {
            let weight = gain * b;
            let dst = &mut self.staging[c];
            for (d, &s) in dst.iter_mut().zip(mono_block.iter()) {
                *d += weight * s;
            }
        }
        self.has_staged_energy = true;
    }

    /// Accumulates a pre-encoded `128`-sample ACN/N3D channel buffer directly into `acn_channel`
    /// (for example from an `R3` feedback delay network reverb in `TASK-S31-06`).
    pub fn accumulate_channel_block(&mut self, acn_channel: usize, samples: &[f64; BLOCK_LEN]) {
        if acn_channel >= self.decoder.channels() {
            return;
        }
        let dst = &mut self.staging[acn_channel];
        for (d, &s) in dst.iter_mut().zip(samples.iter()) {
            *d += s;
        }
        self.has_staged_energy = true;
    }

    /// Decodes the currently staged `128`-sample ambisonic block to binaural stereo and **adds** it
    /// into `out_block`, advancing the internal FIR history rings by `128` samples.
    pub fn decode_and_add_block(&mut self, out_block: &mut [StereoFrame; BLOCK_LEN]) {
        let ch_count = self.decoder.channels();
        let tap_len = self.decoder.tap_count();
        let mask = MAX_HRIR_TAPS - 1;

        for (q, dst_frame) in out_block.iter_mut().enumerate() {
            let wp = self.write_pos & mask;
            for c in 0..ch_count {
                self.history[c][wp] = if self.has_staged_energy { self.staging[c][q] } else { 0.0 };
            }
            self.write_pos = wp.wrapping_add(1) & mask;

            let mut left_acc = 0.0;
            let mut right_acc = 0.0;
            for c in 0..ch_count {
                let lf = self.decoder.left_filter(c);
                let rf = self.decoder.right_filter(c);
                let hist_c = &self.history[c];
                for k in 0..tap_len {
                    let x = hist_c[wp.wrapping_sub(k) & mask];
                    left_acc += lf[k] * x;
                    right_acc += rf[k] * x;
                }
            }
            *dst_frame += StereoFrame::new(left_acc, right_acc);
        }
    }

    /// Decodes the staged `128`-sample ambisonic block into a fresh `[StereoFrame; BLOCK_LEN]`.
    #[must_use]
    pub fn decode_block(&mut self) -> [StereoFrame; BLOCK_LEN] {
        let mut out = [StereoFrame::ZERO; BLOCK_LEN];
        self.decode_and_add_block(&mut out);
        out
    }
}

/// Cholesky factorisation `L L^T = A` of a symmetric positive-definite `n x n` matrix
/// (`n <= MAX_AMBISONIC_CHANNELS`), using `+ - * / sqrt` only.
fn cholesky_factor(
    a: &[[f64; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS],
    n: usize,
) -> Result<[[f64; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS], AudioError> {
    let mut low = [[0.0; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= low[i][k] * low[j][k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 1.0e-18) {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: "ambisonic Gram matrix is not positive-definite",
                    });
                }
                low[i][i] = sum.sqrt();
            } else {
                low[i][j] = sum / low[j][j];
            }
        }
    }
    Ok(low)
}

/// Solves `(L L^T) x = b` given lower-triangular Cholesky factor `low` (`n <= 16`), `+ - * /` only.
fn cholesky_solve(
    low: &[[f64; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS],
    b: &[f64; MAX_AMBISONIC_CHANNELS],
    n: usize,
    x: &mut [f64; MAX_AMBISONIC_CHANNELS],
) {
    let mut y = [0.0; MAX_AMBISONIC_CHANNELS];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= low[i][k] * y[k];
        }
        y[i] = sum / low[i][i];
    }
    let mut idx = n;
    while idx > 0 {
        idx -= 1;
        let mut sum = y[idx];
        for k in (idx + 1)..n {
            sum -= low[k][idx] * x[k];
        }
        x[idx] = sum / low[idx][idx];
    }
}
