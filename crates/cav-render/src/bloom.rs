//! Dual-filter `Rgba16Float` bloom pyramid, point spread function (`BloomPsf`) fitting by
//! portable non-negative least squares (NNLS), and CPU `f32`/`f64`/`f16` reference twins
//! (`TASK-S21-19`, `docs/research/bloom-and-post.md` §§2, 4, 6;
//! `docs/research/bloom-and-post/bloom_filters.py`).
//!
//! ## Architecture
//! - **Downsample (`L` levels, `4..=7`, default `6`):** 13-tap Jimenez filter (`5` overlapping
//!   `2×2` bilinear boxes, `36` source texel loads) at exact `2.0`-texel stride into ceil-halved
//!   `Rgba16Float` levels `M_1 … M_L`, with **zero outside the pane** so border emitters lose light
//!   off-screen rather than gaining `~6 %` from `ClampToEdge`, and with **no threshold** and **no
//!   Karis firefly suppression** so linear flux is conserved.
//! - **Upsample (`L` levels):** 9-tap `3×3` tent filter (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`, `16`
//!   source texel loads) at exact `0.5`-texel stride with hardware additive blending
//!   (`U_k = a_k M_k + up_tent(U_{k+1})`), where `a_k >= 0` and `sum(a_k) = 1`. In the renderer's
//!   HDR route, `L - 1` GPU upsample passes leave the half-resolution sum `U_1` in `mip[0]`
//!   (`5.27 MiB` total chain VRAM at `1920 × 1080` for `L = 6`, shared across equal-sized draws),
//!   and `hdr.wgsl`'s final pass evaluates the final `up_tent(U_1)` directly in `f32` before
//!   `mix(scene, bloom, k)`.
//! - **Point spread function as data ([`BloomPsf`]):** `Gaussian` and `PowerLaw` target encircled
//!   energy profiles (radii specified as fractions of the pane's pixel height) are fitted to the
//!   pyramid's phase-0 impulse basis via deterministic Householder-QR Lawson–Hanson NNLS using
//!   only `+ − × ÷ √` and [`cav_core::portable::exp`] (`0` platform transcendentals), normalised
//!   to `sum(a_k) = 1`, and cached by `(psf, pane_height, levels)`.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use cav_core::photometry::chain::{f16_round, f16_to_bits};
use cav_core::photometry::luminance;
use cav_gpu::{Gpu, wgpu};

use crate::hdr::HDR_FORMAT;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture, texture_byte_size};

/// Minimum supported number of `Rgba16Float` pyramid levels (`docs/research/bloom-and-post.md` §4.1).
pub const MIN_BLOOM_LEVELS: usize = 4;

/// Maximum supported number of `Rgba16Float` pyramid levels (`docs/research/bloom-and-post.md` §4.1).
pub const MAX_BLOOM_LEVELS: usize = 7;

/// Default number of `Rgba16Float` pyramid levels (`standard` tier, `bloom-and-post.md` §4.1).
pub const DEFAULT_BLOOM_LEVELS: u8 = 6;

/// Reference pane height in pixels (`1080p`) for the default PSF fractions in `bloom-and-post.md` §4.1.
pub const DEFAULT_REFERENCE_HEIGHT_PX: u32 = 1080;

/// Default power-law core radius `r0` as a fraction of the pane height (`3 / 1080`).
pub const DEFAULT_POWER_LAW_R0_FRAC: f32 = 3.0 / 1080.0;

/// Default power-law truncation cutoff as a fraction of the pane height (`64 / 1080`).
pub const DEFAULT_POWER_LAW_CUTOFF_FRAC: f32 = 64.0 / 1080.0;

/// Standalone WGSL source of the bloom downsample and tent-upsample passes (`bloom.wgsl`).
pub const BLOOM_WGSL: &str = include_str!("bloom.wgsl");

/// Maximum entries retained in the process-wide `(psf, height, levels)` NNLS weight cache.
const MAX_PSF_CACHE_ENTRIES: usize = 256;

/// Grid side in pixels for the universal phase-0 impulse-response basis (`c = 256`, exact zero-outside
/// support for every `k in 1..=7` up to `BASIS_MAX_RADIUS = 256` px).
const BASIS_GRID_SIDE: u32 = 512;

/// Maximum radius in integer pixels tabulated in the universal phase-0 impulse basis.
const BASIS_MAX_RADIUS: usize = 256;

/// Maximum dynamic-uniform pass slots needed in one bloom evaluation (`2` prefilter + `7` down + `7` up = `16 <= 20`).
const MAX_BLOOM_PASS_SLOTS: usize = 20;

/// Filter kernel family used by the bloom pyramid (`TASK-S21-22`, `docs/research/bloom-and-post.md`
/// §§2, 4.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BloomFilter {
    /// Bjørge dual Kawase (`5`-tap downsample, `8`-tap upsample, zero outside): `low` quality tier.
    DualKawase,
    /// Jimenez 13-tap downsample + `3×3` tent upsample (zero outside): `standard` and `high` tiers.
    #[default]
    Cod13,
}

/// Named validation errors for bloom pyramid levels and [`BloomPsf`] configurations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BloomError {
    /// `levels` lies outside [`MIN_BLOOM_LEVELS`]..=[`MAX_BLOOM_LEVELS`] (`4..=7`).
    InvalidLevels(usize),
    /// `pane_height` is `0`.
    InvalidPaneHeight(u32),
    /// A `Gaussian` or `PowerLaw` radius fraction is NaN, infinite, `<= 0`, or `cutoff <= r0`.
    InvalidPsfRadius,
    /// Explicit per-level weights do not match `levels`, contain NaN/infinity/negatives, or sum to `0`.
    InvalidExplicitWeights,
}

impl fmt::Display for BloomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLevels(n) => {
                write!(f, "bloom pyramid levels must lie in {MIN_BLOOM_LEVELS}..={MAX_BLOOM_LEVELS}, got {n}")
            }
            Self::InvalidPaneHeight(h) => {
                write!(f, "bloom pane height must be at least 1 pixel, got {h}")
            }
            Self::InvalidPsfRadius => {
                write!(
                    f,
                    "bloom PSF radius fractions must be finite and positive (with cutoff > r0 for PowerLaw)"
                )
            }
            Self::InvalidExplicitWeights => {
                write!(
                    f,
                    "bloom explicit weights must match levels ({MIN_BLOOM_LEVELS}..={MAX_BLOOM_LEVELS}), \
                     be finite and non-negative, and have a positive sum"
                )
            }
        }
    }
}

impl std::error::Error for BloomError {}

/// Test-only fault and control switches for the paired failing controls of `T-BLM1`..`T-BLM3`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BloomControl {
    /// Physical energy-conserving normalised 13-tap downsample + 3×3 tent upsample with zero outside
    /// the pane, no threshold, and no Karis suppression (production behaviour).
    #[default]
    None,
    /// Control 1 (`T-BLM1`): adds every pyramid level with weight `1.0` instead of normalised
    /// `sum(a_k) = 1.0`, multiplying total energy by `L` (`6.00×` at `L = 6`).
    UnnormalisedAdditive,
    /// Control 3 (`T-BLM1`): clamps out-of-bounds texel loads to the pane edge instead of returning
    /// zero outside, gaining `~1.061×` energy for an emitter `3 px` from the border.
    ClampToEdge,
    /// Control 4 (`T-BLM1`): applies Brian Karis's `1 / (1 + luma)` weighted average across the five
    /// `2×2` tap groups on the first downsample level, losing `~37 %` of a flux-`40` single pixel.
    KarisFirstLevel,
    /// Control 5 (`T-BLM1`): applies a hard radiance threshold `max(c - 1.0, 0.0)` before the first
    /// downsample, causing `5..15 %` total bloom energy variation across sub-pixel positions.
    HardThreshold1,
}

impl BloomControl {
    pub(crate) const fn shader_code(self) -> f32 {
        match self {
            Self::None | Self::UnnormalisedAdditive => 0.0,
            Self::ClampToEdge => 1.0,
            Self::KarisFirstLevel => 2.0,
            Self::HardThreshold1 => 3.0,
        }
    }

    pub(crate) const fn threshold_value(self) -> f32 {
        match self {
            Self::HardThreshold1 => 1.0,
            Self::None | Self::UnnormalisedAdditive | Self::ClampToEdge | Self::KarisFirstLevel => 0.0,
        }
    }
}

/// Radial point spread function specification for the bloom pyramid
/// (`docs/research/bloom-and-post.md` §§2.4, 4.1).
///
/// Radii are dimensionless fractions of the pane's height in pixels so that a look produces the
/// same relative halo at 720p, 1080p, and 1440p. `Copy` so it embeds directly inside
/// [`crate::hdr::HdrPost`] (and `TASK-S21-21`'s `LookSpec`) with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BloomPsf {
    /// Isotropic 2-D Gaussian PSF with cumulative encircled energy
    /// `E(< r) = 1 - exp(-r^2 / (2 sigma^2))`, where `sigma = sigma_height_frac * pane_height`.
    Gaussian {
        /// Standard deviation `sigma` as a fraction of the pane height (`> 0`).
        sigma_height_frac: f32,
    },
    /// Heavy-tailed optical glare stand-in (`bloom-and-post.md` §2.4) with cumulative encircled
    /// energy proportional to `1 - 1 / sqrt(1 + (r / r0)^2)`, truncated and normalised at
    /// `cutoff = cutoff_height_frac * pane_height`.
    PowerLaw {
        /// Core radius `r0` as a fraction of the pane height (`3 / 1080` default).
        r0_height_frac: f32,
        /// Outer truncation cutoff radius as a fraction of the pane height (`64 / 1080` default).
        cutoff_height_frac: f32,
    },
    /// Explicit non-negative per-level weights `weights[0..len]` (`len` in `4..=7`), validated and
    /// normalised to `sum(a_k) = 1.0`.
    Explicit {
        /// Inline storage for up to [`MAX_BLOOM_LEVELS`] (`7`) weights.
        weights: [f32; MAX_BLOOM_LEVELS],
        /// Active level count (`4..=7`).
        len: u8,
    },
}

impl Default for BloomPsf {
    fn default() -> Self {
        Self::DEFAULT_POWER_LAW
    }
}

impl BloomPsf {
    /// Default beauty-look PSF (`PowerLaw` with `r0 = 3 / 1080` and `cutoff = 64 / 1080` of the
    /// pane height, `docs/research/bloom-and-post.md` §4.1).
    pub const DEFAULT_POWER_LAW: Self = Self::PowerLaw {
        r0_height_frac: DEFAULT_POWER_LAW_R0_FRAC,
        cutoff_height_frac: DEFAULT_POWER_LAW_CUTOFF_FRAC,
    };

    /// Constructs a [`Self::Gaussian`] whose standard deviation is `sigma_px` pixels at
    /// `reference_height_px` (`1080` for `bloom-and-post.md` §2.4).
    ///
    /// # Errors
    /// - [`BloomError::InvalidPaneHeight`] if `reference_height_px == 0`.
    /// - [`BloomError::InvalidPsfRadius`] if `sigma_px` is non-finite or `<= 0.0`.
    pub fn gaussian_px(sigma_px: f32, reference_height_px: u32) -> Result<Self, BloomError> {
        if reference_height_px == 0 {
            return Err(BloomError::InvalidPaneHeight(0));
        }
        if !sigma_px.is_finite() || sigma_px <= 0.0 {
            return Err(BloomError::InvalidPsfRadius);
        }
        Ok(Self::Gaussian { sigma_height_frac: sigma_px / (reference_height_px as f32) })
    }

    /// Constructs a [`Self::PowerLaw`] whose core radius is `r0_px` pixels and outer truncation is
    /// `cutoff_px` pixels at `reference_height_px` (`3.0`, `64.0`, `1080` in `bloom-and-post.md` §2.4).
    ///
    /// # Errors
    /// - [`BloomError::InvalidPaneHeight`] if `reference_height_px == 0`.
    /// - [`BloomError::InvalidPsfRadius`] if `r0_px` or `cutoff_px` is non-finite, `<= 0.0`, or
    ///   `cutoff_px <= r0_px`.
    pub fn power_law_px(r0_px: f32, cutoff_px: f32, reference_height_px: u32) -> Result<Self, BloomError> {
        if reference_height_px == 0 {
            return Err(BloomError::InvalidPaneHeight(0));
        }
        if !r0_px.is_finite() || !cutoff_px.is_finite() || r0_px <= 0.0 || cutoff_px <= r0_px {
            return Err(BloomError::InvalidPsfRadius);
        }
        let inv_h = 1.0 / (reference_height_px as f32);
        Ok(Self::PowerLaw { r0_height_frac: r0_px * inv_h, cutoff_height_frac: cutoff_px * inv_h })
    }

    /// Constructs a validated [`Self::Explicit`] weight vector (normalised to `sum = 1.0`).
    ///
    /// # Errors
    /// - [`BloomError::InvalidLevels`] if `slice.len()` is outside `4..=7`.
    /// - [`BloomError::InvalidExplicitWeights`] if any weight is non-finite or `< 0.0`, or if the
    ///   sum is `<= 0.0`.
    pub fn explicit(slice: &[f32]) -> Result<Self, BloomError> {
        let levels = slice.len();
        if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels) {
            return Err(BloomError::InvalidLevels(levels));
        }
        let mut raw = [0.0_f64; MAX_BLOOM_LEVELS];
        let mut sum = 0.0_f64;
        for (i, &w) in slice.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(BloomError::InvalidExplicitWeights);
            }
            let wf = if w == 0.0 { 0.0 } else { f64::from(w) };
            raw[i] = wf;
            sum += wf;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(BloomError::InvalidExplicitWeights);
        }
        let norm = normalise_f64_to_f32(&raw[..levels]);
        let mut weights = [0.0_f32; MAX_BLOOM_LEVELS];
        weights[..levels].copy_from_slice(&norm);
        Ok(Self::Explicit { weights, len: levels as u8 })
    }

    /// Uniform per-level weights `a_k = 1 / levels` (the `T-BLM3` Control 2 profile).
    ///
    /// # Errors
    /// [`BloomError::InvalidLevels`] if `levels` is outside `4..=7`.
    pub fn uniform(levels: usize) -> Result<Self, BloomError> {
        if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels) {
            return Err(BloomError::InvalidLevels(levels));
        }
        Self::explicit(&vec![1.0_f32; levels])
    }

    /// Converts a scene-data [`cav_sim::look::BloomPsfSpec`] into a [`BloomPsf`] (`TASK-S21-21`).
    ///
    /// # Errors
    /// Returns [`BloomError`] if any radius fraction, level count, or explicit weight is invalid.
    pub fn from_spec(spec: cav_sim::look::BloomPsfSpec) -> Result<Self, BloomError> {
        match spec {
            cav_sim::look::BloomPsfSpec::PowerLaw { r0_frac, cutoff_frac } => {
                if !r0_frac.is_finite()
                    || !cutoff_frac.is_finite()
                    || r0_frac <= 0.0
                    || cutoff_frac <= r0_frac
                {
                    return Err(BloomError::InvalidPsfRadius);
                }
                Ok(Self::PowerLaw { r0_height_frac: r0_frac, cutoff_height_frac: cutoff_frac })
            }
            cav_sim::look::BloomPsfSpec::Gaussian { sigma_frac } => {
                if !sigma_frac.is_finite() || sigma_frac <= 0.0 {
                    return Err(BloomError::InvalidPsfRadius);
                }
                Ok(Self::Gaussian { sigma_height_frac: sigma_frac })
            }
            cav_sim::look::BloomPsfSpec::Levels { weights, len } => {
                let n = usize::from(len);
                if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&n) {
                    return Err(BloomError::InvalidLevels(n));
                }
                Self::explicit(&weights[..n])
            }
        }
    }
}

/// Normalises a non-negative `f64` slice with positive sum into `f32` weights summing to `1.0`
/// (adjusting the largest component so `|sum_i f64::from(w[i]) - 1.0| <= 2^-25`).
fn normalise_f64_to_f32(raw: &[f64]) -> Vec<f32> {
    let sum: f64 = raw.iter().sum();
    debug_assert!(sum > 0.0);
    let mut out: Vec<f32> = raw.iter().map(|&v| ((v / sum).max(0.0)) as f32).collect();
    let mut imax = 0usize;
    for i in 1..raw.len() {
        if raw[i] > raw[imax] {
            imax = i;
        }
    }
    let rest: f64 = out.iter().enumerate().filter_map(|(i, &w)| (i != imax).then_some(f64::from(w))).sum();
    out[imax] = ((1.0 - rest).max(0.0)) as f32;
    out
}

// ---------------------------------------------------------------------------
// Portable Lawson–Hanson NNLS solver (`+ - * / sqrt` only) and PSF fit cache
// ---------------------------------------------------------------------------

/// Solves the unconstrained dense least-squares problem `min_s ||cols * s - b||_2` (`m` rows by `k`
/// columns, `1 <= k <= m`) using Householder QR factorisation with `+ - * / sqrt` only (`0`
/// transcendentals, `0` `mul_add`).
fn solve_least_squares_qr(cols: &[&[f64]], b: &[f64]) -> Vec<f64> {
    let m = b.len();
    let k = cols.len();
    if k == 0 || m == 0 {
        return Vec::new();
    }
    let mut r: Vec<Vec<f64>> = cols.iter().map(|c| c.to_vec()).collect();
    let mut rhs: Vec<f64> = b.to_vec();

    for j in 0..k {
        let mut norm_sq = 0.0_f64;
        for &v in &r[j][j..m] {
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm <= 1.0e-14 {
            r[j][j] = 0.0;
            continue;
        }
        let x0 = r[j][j];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_norm_sq = v0 * v0;
        for &v in &r[j][(j + 1)..m] {
            v_norm_sq += v * v;
        }
        if v_norm_sq <= 1.0e-28 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        r[j][j] = alpha;

        // Apply `I - beta * v * v^T` to remaining columns `col > j` and to `rhs`.
        for col in (j + 1)..k {
            let mut dot = v0 * r[col][j];
            for row in (j + 1)..m {
                dot += r[j][row] * r[col][row];
            }
            let scale = beta * dot;
            r[col][j] -= scale * v0;
            for row in (j + 1)..m {
                r[col][row] -= scale * r[j][row];
            }
        }
        let mut dot_b = v0 * rhs[j];
        for row in (j + 1)..m {
            dot_b += r[j][row] * rhs[row];
        }
        let scale_b = beta * dot_b;
        rhs[j] -= scale_b * v0;
        for row in (j + 1)..m {
            rhs[row] -= scale_b * r[j][row];
        }
    }

    // Back-substitution on the upper-triangular `k x k` block.
    let mut sol = vec![0.0_f64; k];
    for j in (0..k).rev() {
        let diag = r[j][j];
        if diag.abs() <= 1.0e-14 {
            sol[j] = 0.0;
            continue;
        }
        let mut acc = rhs[j];
        for col in (j + 1)..k {
            acc -= r[col][j] * sol[col];
        }
        sol[j] = acc / diag;
    }
    sol
}

/// Deterministic Lawson–Hanson active-set non-negative least squares solver
/// (`min_{x >= 0} ||A x - b||_2`, `bloom_filters.py` `nnls`), taking `columns` (`n` columns of
/// length `m`) and target `b` (length `m`), using only `+ - * / sqrt`.
#[must_use]
pub fn solve_nnls(columns: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = columns.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return vec![0.0; n];
    }
    for c in columns {
        assert_eq!(c.len(), m, "every column of A must match b.len()");
    }
    let mut x = vec![0.0_f64; n];
    let mut passive = vec![false; n];

    let gradient = |x_cur: &[f64]| -> Vec<f64> {
        let mut residual = b.to_vec();
        for (j, col) in columns.iter().enumerate() {
            let xj = x_cur[j];
            if xj != 0.0 {
                for (r_row, &a_ij) in residual.iter_mut().zip(col.iter()) {
                    *r_row -= a_ij * xj;
                }
            }
        }
        columns
            .iter()
            .map(|col| col.iter().zip(residual.iter()).map(|(&a_ij, &r_i)| a_ij * r_i).sum())
            .collect()
    };

    let mut w = gradient(&x);
    let max_outer = (n * 32).max(64);
    for _ in 0..max_outer {
        let mut best_j = None;
        let mut best_w = 1.0e-12_f64;
        for j in 0..n {
            if !passive[j] && w[j] > best_w {
                best_w = w[j];
                best_j = Some(j);
            }
        }
        let Some(enter) = best_j else {
            break;
        };
        passive[enter] = true;

        for _ in 0..(n * 8).max(16) {
            let active_indices: Vec<usize> = (0..n).filter(|&i| passive[i]).collect();
            if active_indices.is_empty() {
                break;
            }
            let active_cols: Vec<&[f64]> = active_indices.iter().map(|&i| columns[i].as_slice()).collect();
            let sub_s = solve_least_squares_qr(&active_cols, b);
            let mut s = vec![0.0_f64; n];
            let mut all_positive = true;
            for (&idx, &val) in active_indices.iter().zip(sub_s.iter()) {
                s[idx] = val;
                if val <= 0.0 {
                    all_positive = false;
                }
            }
            if all_positive {
                x = s;
                break;
            }
            let mut alpha = 1.0_f64;
            for &idx in &active_indices {
                if s[idx] <= 0.0 {
                    let denom = x[idx] - s[idx];
                    if denom > 0.0 {
                        let step = x[idx] / denom;
                        if step < alpha {
                            alpha = step;
                        }
                    } else {
                        alpha = 0.0;
                    }
                }
            }
            alpha = alpha.clamp(0.0, 1.0);
            for i in 0..n {
                x[i] += alpha * (s[i] - x[i]);
                if passive[i] && x[i] <= 1.0e-12 {
                    x[i] = 0.0;
                    passive[i] = false;
                }
            }
        }
        w = gradient(&x);
    }
    x
}

/// Evaluates the target cumulative encircled energy profile `E(< r)` at integer pixel radii
/// `r = 1 ..= r_max` for `psf` on a pane of `pane_height` pixels, using only `+ - * / sqrt` and
/// [`cav_core::portable::exp`] (with strict `[-700, 0]` domain clamping).
///
/// # Errors
/// Returns [`BloomError`] if `pane_height == 0` or `psf` has invalid parameters.
pub fn target_encircled_energy(psf: BloomPsf, pane_height: u32) -> Result<Vec<f64>, BloomError> {
    if pane_height == 0 {
        return Err(BloomError::InvalidPaneHeight(0));
    }
    let h = f64::from(pane_height);
    match psf {
        BloomPsf::Gaussian { sigma_height_frac } => {
            if !sigma_height_frac.is_finite() || sigma_height_frac <= 0.0 {
                return Err(BloomError::InvalidPsfRadius);
            }
            let sigma_px = f64::from(sigma_height_frac) * h;
            let default_window = (f64::from(DEFAULT_POWER_LAW_CUTOFF_FRAC) * h).round();
            let r_max =
                default_window.max((4.0 * sigma_px).ceil()).clamp(8.0, BASIS_MAX_RADIUS as f64) as usize;
            let inv_two_sigma_sq = 1.0 / (2.0 * sigma_px * sigma_px);
            let mut out = Vec::with_capacity(r_max);
            for r in 1..=r_max {
                let rf = r as f64;
                let arg = -(rf * rf) * inv_two_sigma_sq;
                let exp_val =
                    if arg <= -700.0 { 0.0 } else { cav_core::portable::exp(arg.clamp(-700.0, 0.0)) };
                out.push((1.0 - exp_val).clamp(0.0, 1.0));
            }
            Ok(out)
        }
        BloomPsf::PowerLaw { r0_height_frac, cutoff_height_frac } => {
            if !r0_height_frac.is_finite()
                || !cutoff_height_frac.is_finite()
                || r0_height_frac <= 0.0
                || cutoff_height_frac <= r0_height_frac
            {
                return Err(BloomError::InvalidPsfRadius);
            }
            let r0_px = f64::from(r0_height_frac) * h;
            let r_cut =
                (f64::from(cutoff_height_frac) * h).round().clamp(4.0, BASIS_MAX_RADIUS as f64) as usize;
            let mut raw = Vec::with_capacity(r_cut);
            for r in 1..=r_cut {
                let u = (r as f64) / r0_px;
                raw.push(1.0 - 1.0 / (1.0 + u * u).sqrt());
            }
            let last = raw[r_cut - 1].max(1.0e-30);
            for v in &mut raw {
                *v = (*v / last).clamp(0.0, 1.0);
            }
            Ok(raw)
        }
        BloomPsf::Explicit { .. } => Err(BloomError::InvalidPsfRadius),
    }
}

/// Computes and caches the universal phase-0 cumulative encircled energy basis
/// `basis[level][r - 1]` (`level in 0..MAX_BLOOM_LEVELS`, `r in 1..=BASIS_MAX_RADIUS`) on a
/// `512 × 512` zero-outside scalar `f64` grid (`impulse = 1.0` at `(256, 256)`).
fn universal_impulse_basis() -> &'static [[f64; BASIS_MAX_RADIUS]; MAX_BLOOM_LEVELS] {
    static BASIS: OnceLock<[[f64; BASIS_MAX_RADIUS]; MAX_BLOOM_LEVELS]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let side = BASIS_GRID_SIDE as usize;
        let centre = side / 2;
        let mut radius_bucket: Vec<usize> = Vec::with_capacity(side * side);
        for y in 0..side {
            let dy = (y as f64) - (centre as f64);
            for x in 0..side {
                let dx = (x as f64) - (centre as f64);
                let dist = (dx * dx + dy * dy).sqrt();
                // Smallest integer `r >= 1` such that `dist <= r` (`r > BASIS_MAX_RADIUS` discarded).
                let min_r = dist.ceil().max(1.0) as usize;
                radius_bucket.push(min_r);
            }
        }

        let mut impulse = vec![0.0_f64; side * side];
        impulse[centre * side + centre] = 1.0;

        let mut table = [[0.0_f64; BASIS_MAX_RADIUS]; MAX_BLOOM_LEVELS];
        let mut cur_down = impulse;
        let mut cur_size = [BASIS_GRID_SIDE, BASIS_GRID_SIDE];
        let mut down_sizes = Vec::with_capacity(MAX_BLOOM_LEVELS + 1);
        down_sizes.push(cur_size);

        for (level, row_out) in table.iter_mut().enumerate() {
            let next_size = [cur_size[0].div_ceil(2).max(1), cur_size[1].div_ceil(2).max(1)];
            cur_down = down_cod13_f64(&cur_down, cur_size, next_size, false, false, 0.0);
            cur_size = next_size;
            down_sizes.push(cur_size);

            // Upsample `cur_down` back through `level + 1` tent passes to full `BASIS_GRID_SIDE^2`.
            let mut up = cur_down.clone();
            let mut up_size = cur_size;
            for step in (0..=level).rev() {
                let dst_size = down_sizes[step];
                up = up_tent_f64(&up, up_size, dst_size, false);
                up_size = dst_size;
            }

            // Bin energy by integer radius `r` and take cumulative sum over `r = 1..=BASIS_MAX_RADIUS`.
            let mut shell = [0.0_f64; BASIS_MAX_RADIUS + 1];
            for (&val, &min_r) in up.iter().zip(radius_bucket.iter()) {
                if min_r <= BASIS_MAX_RADIUS {
                    shell[min_r] += val;
                }
            }
            let mut running = 0.0_f64;
            for r in 1..=BASIS_MAX_RADIUS {
                running += shell[r];
                row_out[r - 1] = running;
            }
        }
        table
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PsfKeyKind {
    Gaussian { sigma_bits: u32 },
    PowerLaw { r0_bits: u32, cutoff_bits: u32 },
    Explicit { bits: [u32; MAX_BLOOM_LEVELS], len: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PsfCacheKey {
    psf: PsfKeyKind,
    pane_height: u32,
    levels: u8,
}

impl PsfCacheKey {
    fn of(psf: BloomPsf, pane_height: u32, levels: u8) -> Self {
        let canon = |v: f32| if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() };
        let kind = match psf {
            BloomPsf::Gaussian { sigma_height_frac } => {
                PsfKeyKind::Gaussian { sigma_bits: canon(sigma_height_frac) }
            }
            BloomPsf::PowerLaw { r0_height_frac, cutoff_height_frac } => PsfKeyKind::PowerLaw {
                r0_bits: canon(r0_height_frac),
                cutoff_bits: canon(cutoff_height_frac),
            },
            BloomPsf::Explicit { weights, len } => PsfKeyKind::Explicit { bits: weights.map(canon), len },
        };
        Self { psf: kind, pane_height, levels }
    }
}

/// Resolves and normalises the `levels` per-level pyramid weights `a_1 … a_L` (`a_k >= 0`,
/// `sum(a_k) = 1.0`) for `psf` on a pane of `pane_height` pixels, returning `(weights, cache_hit)`.
///
/// Fitted weights are cached by `(psf, pane_height, levels)` up to [`MAX_PSF_CACHE_ENTRIES`].
///
/// # Errors
/// Returns [`BloomError`] when `levels` is outside `4..=7`, `pane_height == 0`, or `psf` carries
/// non-finite, negative, zero-sum, or mismatched parameters.
pub fn resolve_psf_weights_cached(
    psf: BloomPsf,
    pane_height: u32,
    levels: usize,
) -> Result<(Vec<f32>, bool), BloomError> {
    if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels) {
        return Err(BloomError::InvalidLevels(levels));
    }
    if pane_height == 0 {
        return Err(BloomError::InvalidPaneHeight(0));
    }

    if let BloomPsf::Explicit { weights, len } = psf {
        if usize::from(len) != levels {
            return Err(BloomError::InvalidExplicitWeights);
        }
        let validated = BloomPsf::explicit(&weights[..levels])?;
        let BloomPsf::Explicit { weights: norm, .. } = validated else {
            unreachable!();
        };
        return Ok((norm[..levels].to_vec(), false));
    }

    static CACHE: OnceLock<Mutex<HashMap<PsfCacheKey, [f32; MAX_BLOOM_LEVELS]>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = PsfCacheKey::of(psf, pane_height, levels as u8);
    {
        let guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = guard.get(&key) {
            return Ok((hit[..levels].to_vec(), true));
        }
    }

    let target = target_encircled_energy(psf, pane_height)?;
    let r_max = target.len();
    let basis = universal_impulse_basis();
    let columns: Vec<Vec<f64>> = (0..levels).map(|k| basis[k][..r_max].to_vec()).collect();
    let fitted = solve_nnls(&columns, &target);
    let fit_sum: f64 = fitted.iter().sum();
    let norm = if fit_sum > 0.0 {
        normalise_f64_to_f32(&fitted)
    } else {
        normalise_f64_to_f32(&vec![1.0_f64; levels])
    };
    let mut stored = [0.0_f32; MAX_BLOOM_LEVELS];
    stored[..levels].copy_from_slice(&norm);

    let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_PSF_CACHE_ENTRIES {
        guard.clear();
    }
    guard.insert(key, stored);
    Ok((norm, false))
}

/// Resolves and normalises the `levels` per-level pyramid weights `a_1 … a_L` for `psf` at
/// `pane_height` pixels (caching NNLS fits by `(psf, pane_height, levels)`).
///
/// # Errors
/// As [`resolve_psf_weights_cached`].
pub fn resolve_psf_weights(psf: BloomPsf, pane_height: u32, levels: usize) -> Result<Vec<f32>, BloomError> {
    resolve_psf_weights_cached(psf, pane_height, levels).map(|(w, _)| w)
}

/// Linearly interpolates the radius `r` (on integer grid `rs = 1, 2, …, profile.len()`) at which a
/// monotone cumulative energy `profile` reaches `fraction` (`0.5` for `R50`, `0.9` for `R90`),
/// matching `bloom_filters.py` `radius_at`.
#[must_use]
pub fn encircled_energy_radius(profile: &[f64], fraction: f64) -> f64 {
    assert!(!profile.is_empty(), "profile must have at least one radius sample");
    if fraction <= profile[0] {
        return 1.0;
    }
    for i in 1..profile.len() {
        let lo = profile[i - 1];
        let hi = profile[i];
        if fraction <= hi {
            let span = hi - lo;
            let t = if span > 1.0e-30 { (fraction - lo) / span } else { 0.0 };
            return (i as f64) + t;
        }
    }
    profile.len() as f64
}

/// Computes the normalised cumulative encircled energy profile `E(< r) / E(< max_radius)` at
/// integer radii `r = 1 ..= max_radius` around `centre = [cx, cy]` from an RGB bloom image
/// (`bloom_filters.py` `radial_profile_psf` + `got / got[-1]`).
#[must_use]
pub fn image_encircled_energy_profile(
    img: &[[f32; 3]],
    size: [u32; 2],
    centre: [u32; 2],
    max_radius: usize,
) -> Vec<f64> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    assert_eq!(img.len(), w * h);
    assert!(max_radius >= 1);
    let mut shell = vec![0.0_f64; max_radius + 1];
    let (cx, cy) = (f64::from(centre[0]), f64::from(centre[1]));
    for y in 0..h {
        let dy = (y as f64) - cy;
        for x in 0..w {
            let dx = (x as f64) - cx;
            let min_r = (dx * dx + dy * dy).sqrt().ceil().max(1.0) as usize;
            if min_r <= max_radius {
                let px = img[y * w + x];
                shell[min_r] += f64::from(luminance(px));
            }
        }
    }
    let mut profile = Vec::with_capacity(max_radius);
    let mut running = 0.0_f64;
    for &s in &shell[1..=max_radius] {
        running += s;
        profile.push(running);
    }
    let norm = running.max(1.0e-30);
    for v in &mut profile {
        *v /= norm;
    }
    profile
}

// ---------------------------------------------------------------------------
// Pyramid dimensions and CPU `f32` / `f64` / `f16` reference twins
// ---------------------------------------------------------------------------

/// Returns `[size_0, size_1, …, size_L]`, where `size_0 = [width, height]` (clamped to `>= 1`) and
/// each sub-level uses `div_ceil(2)` so exact `2.0` / `0.5` texel strides conserve flux on odd
/// intermediate dimensions (such as `1920 × 1080` -> `240 × 135` -> `120 × 68`).
#[must_use]
pub fn mip_chain_sizes(size: [u32; 2], levels: usize) -> Vec<[u32; 2]> {
    let mut out = Vec::with_capacity(levels + 1);
    let mut cur = [size[0].max(1), size[1].max(1)];
    out.push(cur);
    for _ in 0..levels {
        cur = [cur[0].div_ceil(2).max(1), cur[1].div_ceil(2).max(1)];
        out.push(cur);
    }
    out
}

/// Exact `Rgba16Float` (`8` bytes/texel) byte count of the `levels` downsample mip textures
/// `M_1 … M_L` (`5 528 880` B = `5.27 MiB` at `1920 × 1080`, `levels = 6`).
#[must_use]
pub fn downsample_chain_byte_size(size: [u32; 2], levels: usize) -> u64 {
    let sizes = mip_chain_sizes(size, levels);
    sizes[1..]
        .iter()
        .map(|&[w, h]| {
            texture_byte_size(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        })
        .sum()
}

/// Exact `Rgba16Float` (`8` bytes/texel) byte count of the full [`BloomPyramid`] allocation: `levels`
/// downsample mip textures `M_1 … M_L` plus `levels - 1` upsample textures `U_1 … U_{L-1}` so
/// `fs_bloom_up` combines `a_k * M_k + up_tent(U_{k+1})` in `f32` and pre-rounds via IEEE-754 RNE
/// (`11 053 680` B = `10.54 MiB` at `1920 × 1080`, `levels = 6`).
#[must_use]
pub fn pyramid_byte_size(size: [u32; 2], levels: usize) -> u64 {
    let sizes = mip_chain_sizes(size, levels);
    let tex_bytes = |[w, h]: [u32; 2]| {
        texture_byte_size(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let down_bytes: u64 = sizes[1..].iter().copied().map(tex_bytes).sum();
    let up_bytes: u64 = if levels > 1 { sizes[1..levels].iter().copied().map(tex_bytes).sum() } else { 0 };
    down_bytes + up_bytes
}

/// Exact `Rgba16Float` byte count of [`BloomPyramid`] including the two full-resolution scratch
/// textures (`prefilter_h` and `prefilter_v`, `16` bytes/px) allocated when `prefilter` is `true`
/// (`high` quality tier).
#[must_use]
pub fn pyramid_with_prefilter_byte_size(size: [u32; 2], levels: usize, prefilter: bool) -> u64 {
    let base = pyramid_byte_size(size, levels);
    if !prefilter {
        return base;
    }
    let full = texture_byte_size(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    base + 2 * full
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn load_rgb_f32(img: &[[f32; 3]], dims: [u32; 2], x: i32, y: i32, clamp_edge: bool, thr: f32) -> [f32; 3] {
    let (w, h) = (dims[0] as i32, dims[1] as i32);
    let (tx, ty) = if clamp_edge {
        (x.clamp(0, w - 1), y.clamp(0, h - 1))
    } else if x < 0 || y < 0 || x >= w || y >= h {
        return [0.0; 3];
    } else {
        (x, y)
    };
    let mut c = img[(ty as usize) * (w as usize) + (tx as usize)].map(|v| v.max(0.0));
    if thr > 0.0 {
        c = c.map(|v| (v - thr).max(0.0));
    }
    c
}

#[inline]
fn box2x2_f32(c00: [f32; 3], c10: [f32; 3], c01: [f32; 3], c11: [f32; 3]) -> [f32; 3] {
    [
        c00[0] * 0.25 + c10[0] * 0.25 + c01[0] * 0.25 + c11[0] * 0.25,
        c00[1] * 0.25 + c10[1] * 0.25 + c01[1] * 0.25 + c11[1] * 0.25,
        c00[2] * 0.25 + c10[2] * 0.25 + c01[2] * 0.25 + c11[2] * 0.25,
    ]
}

fn down_cod13_f32(
    src: &[[f32; 3]],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    clamp_edge: bool,
    karis: bool,
    thr: f32,
) -> Vec<[f32; 3]> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![[0.0_f32; 3]; wd * hd];
    for yd in 0..(hd as i32) {
        let by = yd * 2 - 2;
        for xd in 0..(wd as i32) {
            let bx = xd * 2 - 2;
            let p: [[[f32; 3]; 6]; 6] = std::array::from_fn(|iy| {
                std::array::from_fn(|ix| {
                    load_rgb_f32(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, thr)
                })
            });
            let q =
                |ix: usize, iy: usize| box2x2_f32(p[iy][ix], p[iy][ix + 1], p[iy + 1][ix], p[iy + 1][ix + 1]);
            let (a, b, c) = (q(0, 0), q(2, 0), q(4, 0));
            let (d, e, f) = (q(0, 2), q(2, 2), q(4, 2));
            let (g, hh, i) = (q(0, 4), q(2, 4), q(4, 4));
            let (j, k, l, m) = (q(1, 1), q(3, 1), q(1, 3), q(3, 3));

            let val = if karis {
                let groups = [
                    scale3(add3(add3(j, k), add3(l, m)), 0.25),
                    scale3(add3(add3(a, b), add3(d, e)), 0.25),
                    scale3(add3(add3(b, c), add3(e, f)), 0.25),
                    scale3(add3(add3(d, e), add3(g, hh)), 0.25),
                    scale3(add3(add3(e, f), add3(hh, i)), 0.25),
                ];
                let base = [0.5_f32, 0.125, 0.125, 0.125, 0.125];
                let mut sum = [0.0_f32; 3];
                let mut w_sum = 0.0_f32;
                for (grp, bw) in groups.into_iter().zip(base) {
                    let w = bw / (1.0 + luminance(grp));
                    sum = add3(sum, scale3(grp, w));
                    w_sum += w;
                }
                scale3(sum, 1.0 / w_sum.max(1.0e-20))
            } else {
                let corners = add3(add3(a, c), add3(g, i));
                let edges = add3(add3(b, d), add3(f, hh));
                let inner = add3(add3(j, k), add3(l, m));
                add3(
                    add3(scale3(e, 0.125), scale3(corners, 0.031_25)),
                    add3(scale3(edges, 0.0625), scale3(inner, 0.125)),
                )
            };
            out[(yd as usize) * wd + (xd as usize)] = val;
        }
    }
    out
}

/// Evaluates the 9-tap `3×3` tent upsample (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`) at a single
/// destination integer pixel `coord = [xd, yd]` from `src` (`src_size`), matching `bloom.wgsl`'s
/// `fs_bloom_up` and `hdr.wgsl`'s `bloom_tent_up` bit for bit.
#[must_use]
pub fn tent_upsample_pixel_f32(
    src: &[[f32; 3]],
    src_size: [u32; 2],
    coord: [i32; 2],
    clamp_edge: bool,
) -> [f32; 3] {
    let half_x = coord[0] / 2;
    let half_y = coord[1] / 2;
    let odd_x = (coord[0] - half_x * 2) != 0;
    let odd_y = (coord[1] - half_y * 2) != 0;
    let bx = half_x - if odd_x { 1 } else { 2 };
    let by = half_y - if odd_y { 1 } else { 2 };
    let fx = if odd_x { 0.25_f32 } else { 0.75_f32 };
    let fy = if odd_y { 0.25_f32 } else { 0.75_f32 };

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let p: [[[f32; 3]; 4]; 4] = std::array::from_fn(|iy| {
        std::array::from_fn(|ix| {
            load_rgb_f32(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, 0.0)
        })
    });
    let bilerp = |ix: usize, iy: usize| -> [f32; 3] {
        let (c00, c10, c01, c11) = (p[iy][ix], p[iy][ix + 1], p[iy + 1][ix], p[iy + 1][ix + 1]);
        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        ]
    };
    let s00 = bilerp(1, 1);
    let sn0 = bilerp(0, 1);
    let sp0 = bilerp(2, 1);
    let s0n = bilerp(1, 0);
    let s0p = bilerp(1, 2);
    let snn = bilerp(0, 0);
    let spn = bilerp(2, 0);
    let snp = bilerp(0, 2);
    let spp = bilerp(2, 2);

    let axes = add3(add3(sn0, sp0), add3(s0n, s0p));
    let diags = add3(add3(snn, spn), add3(snp, spp));
    scale3(add3(add3(scale3(s00, 4.0), scale3(axes, 2.0)), diags), 1.0 / 16.0)
}

fn up_tent_f32(src: &[[f32; 3]], src_size: [u32; 2], dst_size: [u32; 2], clamp_edge: bool) -> Vec<[f32; 3]> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![[0.0_f32; 3]; wd * hd];
    for yd in 0..(hd as i32) {
        for xd in 0..(wd as i32) {
            out[(yd as usize) * wd + (xd as usize)] =
                tent_upsample_pixel_f32(src, src_size, [xd, yd], clamp_edge);
        }
    }
    out
}

/// CPU `f32` reference twin of the `L`-level 13-tap downsample + weighted `3×3` tent upsample
/// bloom pyramid (`T-BLM1`..`T-BLM3`).
#[must_use]
pub fn bloom_pyramid_f32(
    input: &[[f32; 3]],
    size: [u32; 2],
    weights: &[f32],
    control: BloomControl,
) -> Vec<[f32; 3]> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    assert_eq!(input.len(), (size[0] as usize) * (size[1] as usize));
    let sizes = mip_chain_sizes(size, levels);
    let clamp_edge = control == BloomControl::ClampToEdge;
    let karis_first = control == BloomControl::KarisFirstLevel;
    let thr_first = control.threshold_value();

    let mut mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { input } else { mips[k - 1].as_slice() };
        let mip = down_cod13_f32(
            prev,
            sizes[k],
            sizes[k + 1],
            clamp_edge,
            karis_first && k == 0,
            if k == 0 { thr_first } else { 0.0 },
        );
        mips.push(mip);
    }

    let eff_w =
        |k: usize| -> f32 { if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k] } };
    let mut acc: Vec<[f32; 3]> = mips[levels - 1].iter().map(|&c| scale3(c, eff_w(levels - 1))).collect();
    for k in (0..(levels - 1)).rev() {
        let up = up_tent_f32(&acc, sizes[k + 2], sizes[k + 1], clamp_edge);
        let wk = eff_w(k);
        acc = mips[k].iter().zip(up.iter()).map(|(&m, &u)| add3(scale3(m, wk), u)).collect();
    }
    up_tent_f32(&acc, sizes[1], sizes[0], clamp_edge)
}

/// CPU `Rgba16Float`-quantised twin of [`bloom_pyramid_f32`], rounding every intermediate pyramid
/// texture write through IEEE binary16 ([`f16_round`]) exactly as the GPU's `Rgba16Float` targets do.
/// When `store_final_f16` is `true`, the full-resolution output is also rounded to binary16 (matching
/// standalone [`BloomPipelines::evaluate_rgb`] read-back); when `false`, the final `up_tent(U_1)`
/// stays in `f32` (matching `hdr.wgsl`'s in-register final pass).
#[must_use]
pub fn bloom_pyramid_f16(
    input: &[[f32; 3]],
    size: [u32; 2],
    weights: &[f32],
    control: BloomControl,
    store_final_f16: bool,
) -> Vec<[f32; 3]> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    assert_eq!(input.len(), (size[0] as usize) * (size[1] as usize));
    let sizes = mip_chain_sizes(size, levels);
    let clamp_edge = control == BloomControl::ClampToEdge;
    let karis_first = control == BloomControl::KarisFirstLevel;
    let thr_first = control.threshold_value();

    let input_f16: Vec<[f32; 3]> = input.iter().map(|c| c.map(|v| f16_round(v.max(0.0)))).collect();
    let mut mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { input_f16.as_slice() } else { mips[k - 1].as_slice() };
        let mut mip = down_cod13_f32(
            prev,
            sizes[k],
            sizes[k + 1],
            clamp_edge,
            karis_first && k == 0,
            if k == 0 { thr_first } else { 0.0 },
        );
        for px in &mut mip {
            *px = px.map(f16_round);
        }
        mips.push(mip);
    }

    let eff_w =
        |k: usize| -> f32 { if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k] } };
    let mut acc = mips[levels - 1].clone();
    for k in (0..(levels - 1)).rev() {
        let src_scale = if k + 1 == levels - 1 { eff_w(levels - 1) } else { 1.0 };
        let up = up_tent_f32(&acc, sizes[k + 2], sizes[k + 1], clamp_edge);
        let wk = eff_w(k);
        acc = mips[k]
            .iter()
            .zip(up.iter())
            .map(|(&m, &u)| add3(scale3(m, wk), scale3(u, src_scale)).map(f16_round))
            .collect();
    }
    let mut full = up_tent_f32(&acc, sizes[1], sizes[0], clamp_edge);
    if levels == 1 {
        let w0 = eff_w(0);
        for px in &mut full {
            *px = scale3(*px, w0);
        }
    }
    if store_final_f16 {
        for px in &mut full {
            *px = px.map(f16_round);
        }
    }
    full
}

/// Separable `(1, 4, 6, 4, 1) / 16` full-resolution binomial-5 prefilter (`high` tier),
/// zero outside the pane (`f32`).
#[must_use]
pub fn binomial5_f32(input: &[[f32; 3]], size: [u32; 2], clamp_edge: bool) -> Vec<[f32; 3]> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    assert_eq!(input.len(), w * h);
    let mut horiz = vec![[0.0_f32; 3]; w * h];
    for y in 0..(h as i32) {
        for x in 0..(w as i32) {
            let pm2 = load_rgb_f32(input, size, x - 2, y, clamp_edge, 0.0);
            let pm1 = load_rgb_f32(input, size, x - 1, y, clamp_edge, 0.0);
            let p0 = load_rgb_f32(input, size, x, y, clamp_edge, 0.0);
            let pp1 = load_rgb_f32(input, size, x + 1, y, clamp_edge, 0.0);
            let pp2 = load_rgb_f32(input, size, x + 2, y, clamp_edge, 0.0);
            horiz[(y as usize) * w + (x as usize)] =
                add3(add3(scale3(add3(pm2, pp2), 0.0625), scale3(add3(pm1, pp1), 0.25)), scale3(p0, 0.375));
        }
    }
    let mut out = vec![[0.0_f32; 3]; w * h];
    for y in 0..(h as i32) {
        for x in 0..(w as i32) {
            let pm2 = load_rgb_f32(&horiz, size, x, y - 2, clamp_edge, 0.0);
            let pm1 = load_rgb_f32(&horiz, size, x, y - 1, clamp_edge, 0.0);
            let p0 = load_rgb_f32(&horiz, size, x, y, clamp_edge, 0.0);
            let pp1 = load_rgb_f32(&horiz, size, x, y + 1, clamp_edge, 0.0);
            let pp2 = load_rgb_f32(&horiz, size, x, y + 2, clamp_edge, 0.0);
            out[(y as usize) * w + (x as usize)] =
                add3(add3(scale3(add3(pm2, pp2), 0.0625), scale3(add3(pm1, pp1), 0.25)), scale3(p0, 0.375));
        }
    }
    out
}

fn binomial5_f16(input: &[[f32; 3]], size: [u32; 2], clamp_edge: bool) -> Vec<[f32; 3]> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    assert_eq!(input.len(), w * h);
    let mut horiz = vec![[0.0_f32; 3]; w * h];
    for y in 0..(h as i32) {
        for x in 0..(w as i32) {
            let pm2 = load_rgb_f32(input, size, x - 2, y, clamp_edge, 0.0);
            let pm1 = load_rgb_f32(input, size, x - 1, y, clamp_edge, 0.0);
            let p0 = load_rgb_f32(input, size, x, y, clamp_edge, 0.0);
            let pp1 = load_rgb_f32(input, size, x + 1, y, clamp_edge, 0.0);
            let pp2 = load_rgb_f32(input, size, x + 2, y, clamp_edge, 0.0);
            horiz[(y as usize) * w + (x as usize)] =
                add3(add3(scale3(add3(pm2, pp2), 0.0625), scale3(add3(pm1, pp1), 0.25)), scale3(p0, 0.375))
                    .map(f16_round);
        }
    }
    let mut out = vec![[0.0_f32; 3]; w * h];
    for y in 0..(h as i32) {
        for x in 0..(w as i32) {
            let pm2 = load_rgb_f32(&horiz, size, x, y - 2, clamp_edge, 0.0);
            let pm1 = load_rgb_f32(&horiz, size, x, y - 1, clamp_edge, 0.0);
            let p0 = load_rgb_f32(&horiz, size, x, y, clamp_edge, 0.0);
            let pp1 = load_rgb_f32(&horiz, size, x, y + 1, clamp_edge, 0.0);
            let pp2 = load_rgb_f32(&horiz, size, x, y + 2, clamp_edge, 0.0);
            out[(y as usize) * w + (x as usize)] =
                add3(add3(scale3(add3(pm2, pp2), 0.0625), scale3(add3(pm1, pp1), 0.25)), scale3(p0, 0.375))
                    .map(f16_round);
        }
    }
    out
}

fn down_dualk_f32(
    src: &[[f32; 3]],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    clamp_edge: bool,
) -> Vec<[f32; 3]> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![[0.0_f32; 3]; wd * hd];
    for yd in 0..(hd as i32) {
        let by = yd * 2 - 1;
        for xd in 0..(wd as i32) {
            let bx = xd * 2 - 1;
            let p: [[[f32; 3]; 4]; 4] = std::array::from_fn(|iy| {
                std::array::from_fn(|ix| {
                    load_rgb_f32(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, 0.0)
                })
            });
            let q =
                |ix: usize, iy: usize| box2x2_f32(p[iy][ix], p[iy][ix + 1], p[iy + 1][ix], p[iy + 1][ix + 1]);
            let c = q(1, 1);
            let diag = add3(add3(q(0, 0), q(2, 0)), add3(q(0, 2), q(2, 2)));
            out[(yd as usize) * wd + (xd as usize)] = scale3(add3(scale3(c, 4.0), diag), 0.125);
        }
    }
    out
}

/// Evaluates the 8-tap dual Kawase upsample (`low` tier) at `coord = [xd, yd]` from `src`
/// (`src_size`), matching `bloom.wgsl`'s `fs_bloom_dualk_up` and `hdr.wgsl`'s
/// `hdr_bloom_dualk_up` bit for bit.
#[must_use]
pub fn dualk_upsample_pixel_f32(
    src: &[[f32; 3]],
    src_size: [u32; 2],
    coord: [i32; 2],
    clamp_edge: bool,
) -> [f32; 3] {
    let half_x = coord[0] / 2;
    let half_y = coord[1] / 2;
    let odd_x = (coord[0] - half_x * 2) != 0;
    let odd_y = (coord[1] - half_y * 2) != 0;
    let bx = half_x - if odd_x { 1 } else { 2 };
    let by = half_y - if odd_y { 1 } else { 2 };
    let fx = if odd_x { 0.25_f32 } else { 0.75_f32 };
    let fy = if odd_y { 0.25_f32 } else { 0.75_f32 };
    let (w00, w10, w01, w11) = ((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);

    let p: [[[f32; 3]; 4]; 4] = std::array::from_fn(|iy| {
        std::array::from_fn(|ix| {
            load_rgb_f32(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, 0.0)
        })
    });
    let bilerp = |ix: usize, iy: usize, bw00: f32, bw10: f32, bw01: f32, bw11: f32| -> [f32; 3] {
        let (c00, c10, c01, c11) = (p[iy][ix], p[iy][ix + 1], p[iy + 1][ix], p[iy + 1][ix + 1]);
        [
            c00[0] * bw00 + c10[0] * bw10 + c01[0] * bw01 + c11[0] * bw11,
            c00[1] * bw00 + c10[1] * bw10 + c01[1] * bw01 + c11[1] * bw11,
            c00[2] * bw00 + c10[2] * bw10 + c01[2] * bw01 + c11[2] * bw11,
        ]
    };
    let ax = add3(
        add3(bilerp(0, 1, w00, w10, w01, w11), bilerp(2, 1, w00, w10, w01, w11)),
        add3(bilerp(1, 0, w00, w10, w01, w11), bilerp(1, 2, w00, w10, w01, w11)),
    );

    let gx0 = usize::from(!odd_x);
    let gy0 = usize::from(!odd_y);
    let fx_dg = if odd_x { 0.75_f32 } else { 0.25_f32 };
    let fy_dg = if odd_y { 0.75_f32 } else { 0.25_f32 };
    let (dw00, dw10, dw01, dw11) =
        ((1.0 - fx_dg) * (1.0 - fy_dg), fx_dg * (1.0 - fy_dg), (1.0 - fx_dg) * fy_dg, fx_dg * fy_dg);
    let dg = add3(
        add3(bilerp(gx0, gy0, dw00, dw10, dw01, dw11), bilerp(gx0 + 1, gy0, dw00, dw10, dw01, dw11)),
        add3(bilerp(gx0, gy0 + 1, dw00, dw10, dw01, dw11), bilerp(gx0 + 1, gy0 + 1, dw00, dw10, dw01, dw11)),
    );
    scale3(add3(ax, scale3(dg, 2.0)), 1.0 / 12.0)
}

fn up_dualk_f32(src: &[[f32; 3]], src_size: [u32; 2], dst_size: [u32; 2], clamp_edge: bool) -> Vec<[f32; 3]> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![[0.0_f32; 3]; wd * hd];
    for yd in 0..(hd as i32) {
        for xd in 0..(wd as i32) {
            out[(yd as usize) * wd + (xd as usize)] =
                dualk_upsample_pixel_f32(src, src_size, [xd, yd], clamp_edge);
        }
    }
    out
}

/// CPU `f32` reference twin supporting both [`BloomFilter::Cod13`] and [`BloomFilter::DualKawase`]
/// plus optional full-resolution binomial-5 prefiltering (`T-BLM6`).
#[must_use]
pub fn bloom_pyramid_with_filter_f32(
    input: &[[f32; 3]],
    size: [u32; 2],
    weights: &[f32],
    filter: BloomFilter,
    prefilter: bool,
    control: BloomControl,
) -> Vec<[f32; 3]> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    assert_eq!(input.len(), (size[0] as usize) * (size[1] as usize));
    let sizes = mip_chain_sizes(size, levels);
    let clamp_edge = control == BloomControl::ClampToEdge;
    let karis_first = control == BloomControl::KarisFirstLevel;
    let thr_first = control.threshold_value();

    let prefiltered = prefilter.then(|| binomial5_f32(input, size, clamp_edge));
    let src0 = prefiltered.as_deref().unwrap_or(input);

    let mut mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { src0 } else { mips[k - 1].as_slice() };
        let mip = match filter {
            BloomFilter::Cod13 => down_cod13_f32(
                prev,
                sizes[k],
                sizes[k + 1],
                clamp_edge,
                karis_first && k == 0,
                if k == 0 && !prefilter { thr_first } else { 0.0 },
            ),
            BloomFilter::DualKawase => down_dualk_f32(prev, sizes[k], sizes[k + 1], clamp_edge),
        };
        mips.push(mip);
    }

    let eff_w =
        |k: usize| -> f32 { if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k] } };
    let mut acc: Vec<[f32; 3]> = mips[levels - 1].iter().map(|&c| scale3(c, eff_w(levels - 1))).collect();
    for k in (0..(levels - 1)).rev() {
        let up = match filter {
            BloomFilter::Cod13 => up_tent_f32(&acc, sizes[k + 2], sizes[k + 1], clamp_edge),
            BloomFilter::DualKawase => up_dualk_f32(&acc, sizes[k + 2], sizes[k + 1], clamp_edge),
        };
        let wk = eff_w(k);
        acc = mips[k].iter().zip(up.iter()).map(|(&m, &u)| add3(scale3(m, wk), u)).collect();
    }
    match filter {
        BloomFilter::Cod13 => up_tent_f32(&acc, sizes[1], sizes[0], clamp_edge),
        BloomFilter::DualKawase => up_dualk_f32(&acc, sizes[1], sizes[0], clamp_edge),
    }
}

/// CPU `Rgba16Float`-quantised twin of [`bloom_pyramid_with_filter_f32`], rounding every
/// intermediate binary16 target write via [`f16_round`].
#[must_use]
pub fn bloom_pyramid_with_filter_f16(
    input: &[[f32; 3]],
    size: [u32; 2],
    weights: &[f32],
    filter: BloomFilter,
    prefilter: bool,
    control: BloomControl,
    store_final_f16: bool,
) -> Vec<[f32; 3]> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    assert_eq!(input.len(), (size[0] as usize) * (size[1] as usize));
    let sizes = mip_chain_sizes(size, levels);
    let clamp_edge = control == BloomControl::ClampToEdge;
    let karis_first = control == BloomControl::KarisFirstLevel;
    let thr_first = control.threshold_value();

    let input_f16: Vec<[f32; 3]> = input.iter().map(|c| c.map(|v| f16_round(v.max(0.0)))).collect();
    let prefiltered = prefilter.then(|| binomial5_f16(&input_f16, size, clamp_edge));
    let src0 = prefiltered.as_deref().unwrap_or(input_f16.as_slice());

    let mut mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { src0 } else { mips[k - 1].as_slice() };
        let mut mip = match filter {
            BloomFilter::Cod13 => down_cod13_f32(
                prev,
                sizes[k],
                sizes[k + 1],
                clamp_edge,
                karis_first && k == 0,
                if k == 0 && !prefilter { thr_first } else { 0.0 },
            ),
            BloomFilter::DualKawase => down_dualk_f32(prev, sizes[k], sizes[k + 1], clamp_edge),
        };
        for px in &mut mip {
            *px = px.map(f16_round);
        }
        mips.push(mip);
    }

    let eff_w =
        |k: usize| -> f32 { if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k] } };
    let mut acc = mips[levels - 1].clone();
    for k in (0..(levels - 1)).rev() {
        let src_scale = if k + 1 == levels - 1 { eff_w(levels - 1) } else { 1.0 };
        let up = match filter {
            BloomFilter::Cod13 => up_tent_f32(&acc, sizes[k + 2], sizes[k + 1], clamp_edge),
            BloomFilter::DualKawase => up_dualk_f32(&acc, sizes[k + 2], sizes[k + 1], clamp_edge),
        };
        let wk = eff_w(k);
        acc = mips[k]
            .iter()
            .zip(up.iter())
            .map(|(&m, &u)| add3(scale3(m, wk), scale3(u, src_scale)).map(f16_round))
            .collect();
    }
    let mut full = match filter {
        BloomFilter::Cod13 => up_tent_f32(&acc, sizes[1], sizes[0], clamp_edge),
        BloomFilter::DualKawase => up_dualk_f32(&acc, sizes[1], sizes[0], clamp_edge),
    };
    if store_final_f16 {
        for px in &mut full {
            *px = px.map(f16_round);
        }
    }
    full
}

/// Computes shift variance (swim) `max_{dx in 0..64} sum|B(dx) - shift(B(0), dx)| / sum|B(0)|`
/// across integer horizontal impulse shifts on `size` (`bloom_filters.py` §S) for the given filter
/// and prefilter on CPU `f32`.
#[must_use]
pub fn bloom_swim_f32(
    size: [u32; 2],
    weights: &[f32],
    filter: BloomFilter,
    prefilter: bool,
    control: BloomControl,
) -> f64 {
    let (w, h) = (size[0] as usize, size[1] as usize);
    let cy = h / 2;
    let x0 = (w / 2).saturating_sub(32).max(64).min(w.saturating_sub(65));
    let mut base_in = vec![[0.0_f32; 3]; w * h];
    base_in[cy * w + x0] = [1.0, 1.0, 1.0];
    let base = bloom_pyramid_with_filter_f32(&base_in, size, weights, filter, prefilter, control);
    let base_l1: f64 = base.iter().map(|c| f64::from(c[1].abs())).sum();
    let mut worst = 0.0_f64;
    for dx in 0..64usize {
        if x0 + dx >= w {
            break;
        }
        let mut shifted_in = vec![[0.0_f32; 3]; w * h];
        shifted_in[cy * w + (x0 + dx)] = [1.0, 1.0, 1.0];
        let b = bloom_pyramid_with_filter_f32(&shifted_in, size, weights, filter, prefilter, control);
        let mut diff_l1 = 0.0_f64;
        for y in 0..h {
            for x in 0..w {
                let ref_val = if x >= dx { base[y * w + (x - dx)][1] } else { 0.0 };
                diff_l1 += f64::from((b[y * w + x][1] - ref_val).abs());
            }
        }
        worst = worst.max(diff_l1 / base_l1);
    }
    worst
}

/// Computes shift variance (swim) for the naive `2×2` box-downsample control
/// (`bloom_box_pyramid_f32`, `~47.5 %` swim).
#[must_use]
pub fn bloom_box_swim_f32(size: [u32; 2], weights: &[f32]) -> f64 {
    let (w, h) = (size[0] as usize, size[1] as usize);
    let cy = h / 2;
    let x0 = (w / 2).saturating_sub(32).max(64).min(w.saturating_sub(65));
    let mut base_in = vec![[0.0_f32; 3]; w * h];
    base_in[cy * w + x0] = [1.0, 1.0, 1.0];
    let base = bloom_box_pyramid_f32(&base_in, size, weights);
    let base_l1: f64 = base.iter().map(|c| f64::from(c[1].abs())).sum();
    let mut worst = 0.0_f64;
    for dx in 0..64usize {
        if x0 + dx >= w {
            break;
        }
        let mut shifted_in = vec![[0.0_f32; 3]; w * h];
        shifted_in[cy * w + (x0 + dx)] = [1.0, 1.0, 1.0];
        let b = bloom_box_pyramid_f32(&shifted_in, size, weights);
        let mut diff_l1 = 0.0_f64;
        for y in 0..h {
            for x in 0..w {
                let ref_val = if x >= dx { base[y * w + (x - dx)][1] } else { 0.0 };
                diff_l1 += f64::from((b[y * w + x][1] - ref_val).abs());
            }
        }
        worst = worst.max(diff_l1 / base_l1);
    }
    worst
}

/// Naive `2×2` box-downsample + `3×3` tent-upsample CPU `f32` pyramid (`bloom_filters.py` `down_box`),
/// used as a paired failing control in `T-BLM2` (`47.5 %` swim, `> 10 %` per-pixel error vs 13-tap).
#[must_use]
pub fn bloom_box_pyramid_f32(input: &[[f32; 3]], size: [u32; 2], weights: &[f32]) -> Vec<[f32; 3]> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    let sizes = mip_chain_sizes(size, levels);
    let mut mips: Vec<Vec<[f32; 3]>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { input } else { mips[k - 1].as_slice() };
        let (wd, hd) = (sizes[k + 1][0] as usize, sizes[k + 1][1] as usize);
        let mut mip = vec![[0.0_f32; 3]; wd * hd];
        for yd in 0..(hd as i32) {
            for xd in 0..(wd as i32) {
                let c00 = load_rgb_f32(prev, sizes[k], xd * 2, yd * 2, false, 0.0);
                let c10 = load_rgb_f32(prev, sizes[k], xd * 2 + 1, yd * 2, false, 0.0);
                let c01 = load_rgb_f32(prev, sizes[k], xd * 2, yd * 2 + 1, false, 0.0);
                let c11 = load_rgb_f32(prev, sizes[k], xd * 2 + 1, yd * 2 + 1, false, 0.0);
                mip[(yd as usize) * wd + (xd as usize)] = box2x2_f32(c00, c10, c01, c11);
            }
        }
        mips.push(mip);
    }
    let mut acc: Vec<[f32; 3]> = mips[levels - 1].iter().map(|&c| scale3(c, weights[levels - 1])).collect();
    for k in (0..(levels - 1)).rev() {
        let up = up_tent_f32(&acc, sizes[k + 2], sizes[k + 1], false);
        let wk = weights[k];
        acc = mips[k].iter().zip(up.iter()).map(|(&m, &u)| add3(scale3(m, wk), u)).collect();
    }
    up_tent_f32(&acc, sizes[1], sizes[0], false)
}

// Scalar `f64` reference pyramid (`bloom_filters.py`, `<= 1e-9` energy check and universal basis).
fn load_f64(img: &[f64], dims: [u32; 2], x: i32, y: i32, clamp_edge: bool, thr: f64) -> f64 {
    let (w, h) = (dims[0] as i32, dims[1] as i32);
    let (tx, ty) = if clamp_edge {
        (x.clamp(0, w - 1), y.clamp(0, h - 1))
    } else if x < 0 || y < 0 || x >= w || y >= h {
        return 0.0;
    } else {
        (x, y)
    };
    let mut c = img[(ty as usize) * (w as usize) + (tx as usize)].max(0.0);
    if thr > 0.0 {
        c = (c - thr).max(0.0);
    }
    c
}

fn down_cod13_f64(
    src: &[f64],
    src_size: [u32; 2],
    dst_size: [u32; 2],
    clamp_edge: bool,
    karis: bool,
    thr: f64,
) -> Vec<f64> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![0.0_f64; wd * hd];
    for yd in 0..(hd as i32) {
        let by = yd * 2 - 2;
        for xd in 0..(wd as i32) {
            let bx = xd * 2 - 2;
            let p: [[f64; 6]; 6] = std::array::from_fn(|iy| {
                std::array::from_fn(|ix| {
                    load_f64(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, thr)
                })
            });
            let q =
                |ix: usize, iy: usize| (p[iy][ix] + p[iy][ix + 1] + p[iy + 1][ix] + p[iy + 1][ix + 1]) * 0.25;
            let (a, b, c) = (q(0, 0), q(2, 0), q(4, 0));
            let (d, e, f) = (q(0, 2), q(2, 2), q(4, 2));
            let (g, hh, i) = (q(0, 4), q(2, 4), q(4, 4));
            let (j, k, l, m) = (q(1, 1), q(3, 1), q(1, 3), q(3, 3));
            out[(yd as usize) * wd + (xd as usize)] = if karis {
                let groups = [
                    (j + k + l + m) * 0.25,
                    (a + b + d + e) * 0.25,
                    (b + c + e + f) * 0.25,
                    (d + e + g + hh) * 0.25,
                    (e + f + hh + i) * 0.25,
                ];
                let base = [0.5_f64, 0.125, 0.125, 0.125, 0.125];
                let mut sum = 0.0_f64;
                let mut w_sum = 0.0_f64;
                for (gr, bw) in groups.into_iter().zip(base) {
                    let w = bw / (1.0 + gr);
                    sum += gr * w;
                    w_sum += w;
                }
                sum / w_sum.max(1.0e-30)
            } else {
                e * 0.125 + (a + c + g + i) * 0.031_25 + (b + d + f + hh) * 0.0625 + (j + k + l + m) * 0.125
            };
        }
    }
    out
}

fn up_tent_f64(src: &[f64], src_size: [u32; 2], dst_size: [u32; 2], clamp_edge: bool) -> Vec<f64> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![0.0_f64; wd * hd];
    for yd in 0..(hd as i32) {
        let half_y = yd / 2;
        let odd_y = (yd - half_y * 2) != 0;
        let by = half_y - if odd_y { 1 } else { 2 };
        let fy = if odd_y { 0.25_f64 } else { 0.75_f64 };
        for xd in 0..(wd as i32) {
            let half_x = xd / 2;
            let odd_x = (xd - half_x * 2) != 0;
            let bx = half_x - if odd_x { 1 } else { 2 };
            let fx = if odd_x { 0.25_f64 } else { 0.75_f64 };
            let (w00, w10, w01, w11) = ((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
            let p: [[f64; 4]; 4] = std::array::from_fn(|iy| {
                std::array::from_fn(|ix| {
                    load_f64(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, 0.0)
                })
            });
            let b = |ix: usize, iy: usize| {
                p[iy][ix] * w00 + p[iy][ix + 1] * w10 + p[iy + 1][ix] * w01 + p[iy + 1][ix + 1] * w11
            };
            let tent = (b(1, 1) * 4.0
                + (b(0, 1) + b(2, 1) + b(1, 0) + b(1, 2)) * 2.0
                + (b(0, 0) + b(2, 0) + b(0, 2) + b(2, 2)))
                * (1.0 / 16.0);
            out[(yd as usize) * wd + (xd as usize)] = tent;
        }
    }
    out
}

/// Scalar `f64` reference twin of the `L`-level 13-tap downsample + `3×3` tent upsample pyramid
/// (`bloom_filters.py` `pyramid(..., "cod", weights)` with zero outside the pane by default).
#[must_use]
pub fn bloom_pyramid_f64(input: &[f64], size: [u32; 2], weights: &[f64], control: BloomControl) -> Vec<f64> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    assert_eq!(input.len(), (size[0] as usize) * (size[1] as usize));
    let sizes = mip_chain_sizes(size, levels);
    let clamp_edge = control == BloomControl::ClampToEdge;
    let karis_first = control == BloomControl::KarisFirstLevel;
    let thr_first = f64::from(control.threshold_value());

    let mut mips: Vec<Vec<f64>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { input } else { mips[k - 1].as_slice() };
        mips.push(down_cod13_f64(
            prev,
            sizes[k],
            sizes[k + 1],
            clamp_edge,
            karis_first && k == 0,
            if k == 0 { thr_first } else { 0.0 },
        ));
    }
    let eff_w =
        |k: usize| -> f64 { if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k] } };
    let mut acc: Vec<f64> = mips[levels - 1].iter().map(|&v| v * eff_w(levels - 1)).collect();
    for k in (0..(levels - 1)).rev() {
        let up = up_tent_f64(&acc, sizes[k + 2], sizes[k + 1], clamp_edge);
        let wk = eff_w(k);
        acc = mips[k].iter().zip(up.iter()).map(|(&m, &u)| m * wk + u).collect();
    }
    up_tent_f64(&acc, sizes[1], sizes[0], clamp_edge)
}

fn binomial5_f64(input: &[f64], size: [u32; 2], clamp_edge: bool) -> Vec<f64> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    assert_eq!(input.len(), w * h);
    let mut horiz = vec![0.0_f64; w * h];
    for y in 0..(h as i32) {
        for x in 0..(w as i32) {
            let pm2 = load_f64(input, size, x - 2, y, clamp_edge, 0.0);
            let pm1 = load_f64(input, size, x - 1, y, clamp_edge, 0.0);
            let p0 = load_f64(input, size, x, y, clamp_edge, 0.0);
            let pp1 = load_f64(input, size, x + 1, y, clamp_edge, 0.0);
            let pp2 = load_f64(input, size, x + 2, y, clamp_edge, 0.0);
            horiz[(y as usize) * w + (x as usize)] = (pm2 + pp2) * 0.0625 + (pm1 + pp1) * 0.25 + p0 * 0.375;
        }
    }
    let mut out = vec![0.0_f64; w * h];
    for y in 0..(h as i32) {
        for x in 0..(w as i32) {
            let pm2 = load_f64(&horiz, size, x, y - 2, clamp_edge, 0.0);
            let pm1 = load_f64(&horiz, size, x, y - 1, clamp_edge, 0.0);
            let p0 = load_f64(&horiz, size, x, y, clamp_edge, 0.0);
            let pp1 = load_f64(&horiz, size, x, y + 1, clamp_edge, 0.0);
            let pp2 = load_f64(&horiz, size, x, y + 2, clamp_edge, 0.0);
            out[(y as usize) * w + (x as usize)] = (pm2 + pp2) * 0.0625 + (pm1 + pp1) * 0.25 + p0 * 0.375;
        }
    }
    out
}

fn down_dualk_f64(src: &[f64], src_size: [u32; 2], dst_size: [u32; 2], clamp_edge: bool) -> Vec<f64> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![0.0_f64; wd * hd];
    for yd in 0..(hd as i32) {
        let by = yd * 2 - 1;
        for xd in 0..(wd as i32) {
            let bx = xd * 2 - 1;
            let p: [[f64; 4]; 4] = std::array::from_fn(|iy| {
                std::array::from_fn(|ix| {
                    load_f64(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, 0.0)
                })
            });
            let q =
                |ix: usize, iy: usize| (p[iy][ix] + p[iy][ix + 1] + p[iy + 1][ix] + p[iy + 1][ix + 1]) * 0.25;
            out[(yd as usize) * wd + (xd as usize)] =
                (q(1, 1) * 4.0 + q(0, 0) + q(2, 0) + q(0, 2) + q(2, 2)) * 0.125;
        }
    }
    out
}

fn up_dualk_f64(src: &[f64], src_size: [u32; 2], dst_size: [u32; 2], clamp_edge: bool) -> Vec<f64> {
    let (wd, hd) = (dst_size[0] as usize, dst_size[1] as usize);
    let mut out = vec![0.0_f64; wd * hd];
    for yd in 0..(hd as i32) {
        let half_y = yd / 2;
        let odd_y = (yd - half_y * 2) != 0;
        let by = half_y - if odd_y { 1 } else { 2 };
        let fy = if odd_y { 0.25_f64 } else { 0.75_f64 };
        let fy_dg = if odd_y { 0.75_f64 } else { 0.25_f64 };
        let gy0 = usize::from(!odd_y);
        for xd in 0..(wd as i32) {
            let half_x = xd / 2;
            let odd_x = (xd - half_x * 2) != 0;
            let bx = half_x - if odd_x { 1 } else { 2 };
            let fx = if odd_x { 0.25_f64 } else { 0.75_f64 };
            let fx_dg = if odd_x { 0.75_f64 } else { 0.25_f64 };
            let gx0 = usize::from(!odd_x);
            let (w00, w10, w01, w11) = ((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
            let (dw00, dw10, dw01, dw11) =
                ((1.0 - fx_dg) * (1.0 - fy_dg), fx_dg * (1.0 - fy_dg), (1.0 - fx_dg) * fy_dg, fx_dg * fy_dg);
            let p: [[f64; 4]; 4] = std::array::from_fn(|iy| {
                std::array::from_fn(|ix| {
                    load_f64(src, src_size, bx + (ix as i32), by + (iy as i32), clamp_edge, 0.0)
                })
            });
            let b = |ix: usize, iy: usize, bw00: f64, bw10: f64, bw01: f64, bw11: f64| {
                p[iy][ix] * bw00 + p[iy][ix + 1] * bw10 + p[iy + 1][ix] * bw01 + p[iy + 1][ix + 1] * bw11
            };
            let ax = b(0, 1, w00, w10, w01, w11)
                + b(2, 1, w00, w10, w01, w11)
                + b(1, 0, w00, w10, w01, w11)
                + b(1, 2, w00, w10, w01, w11);
            let dg = b(gx0, gy0, dw00, dw10, dw01, dw11)
                + b(gx0 + 1, gy0, dw00, dw10, dw01, dw11)
                + b(gx0, gy0 + 1, dw00, dw10, dw01, dw11)
                + b(gx0 + 1, gy0 + 1, dw00, dw10, dw01, dw11);
            out[(yd as usize) * wd + (xd as usize)] = (ax + dg * 2.0) * (1.0 / 12.0);
        }
    }
    out
}

/// Scalar `f64` reference twin supporting [`BloomFilter`] and optional full-resolution binomial-5
/// prefilter (`T-BLM6`).
#[must_use]
pub fn bloom_pyramid_with_filter_f64(
    input: &[f64],
    size: [u32; 2],
    weights: &[f64],
    filter: BloomFilter,
    prefilter: bool,
    control: BloomControl,
) -> Vec<f64> {
    let levels = weights.len();
    assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
    assert_eq!(input.len(), (size[0] as usize) * (size[1] as usize));
    let sizes = mip_chain_sizes(size, levels);
    let clamp_edge = control == BloomControl::ClampToEdge;
    let karis_first = control == BloomControl::KarisFirstLevel;
    let thr_first = f64::from(control.threshold_value());

    let prefiltered = prefilter.then(|| binomial5_f64(input, size, clamp_edge));
    let src0 = prefiltered.as_deref().unwrap_or(input);

    let mut mips: Vec<Vec<f64>> = Vec::with_capacity(levels);
    for k in 0..levels {
        let prev = if k == 0 { src0 } else { mips[k - 1].as_slice() };
        let mip = match filter {
            BloomFilter::Cod13 => down_cod13_f64(
                prev,
                sizes[k],
                sizes[k + 1],
                clamp_edge,
                karis_first && k == 0,
                if k == 0 && !prefilter { thr_first } else { 0.0 },
            ),
            BloomFilter::DualKawase => down_dualk_f64(prev, sizes[k], sizes[k + 1], clamp_edge),
        };
        mips.push(mip);
    }
    let eff_w =
        |k: usize| -> f64 { if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k] } };
    let mut acc: Vec<f64> = mips[levels - 1].iter().map(|&v| v * eff_w(levels - 1)).collect();
    for k in (0..(levels - 1)).rev() {
        let up = match filter {
            BloomFilter::Cod13 => up_tent_f64(&acc, sizes[k + 2], sizes[k + 1], clamp_edge),
            BloomFilter::DualKawase => up_dualk_f64(&acc, sizes[k + 2], sizes[k + 1], clamp_edge),
        };
        let wk = eff_w(k);
        acc = mips[k].iter().zip(up.iter()).map(|(&m, &u)| m * wk + u).collect();
    }
    match filter {
        BloomFilter::Cod13 => up_tent_f64(&acc, sizes[1], sizes[0], clamp_edge),
        BloomFilter::DualKawase => up_dualk_f64(&acc, sizes[1], sizes[0], clamp_edge),
    }
}

// ---------------------------------------------------------------------------
// GPU `BloomPipelines` and reusable `BloomPyramid` (`Rgba16Float`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct BloomPassUniform {
    params: [f32; 4],
}

/// Monotonic ID generator for source textures bound to [`BloomPyramid`], preventing pointer-reuse
/// bind-group aliasing when offscreen `PaneTarget`s are dropped and recreated.
pub(crate) fn next_bloom_source_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Default)]
struct BloomUniformKey {
    weights_bits: Vec<u32>,
    filter: Option<BloomFilter>,
    prefilter: bool,
    control: Option<BloomControl>,
    full_res_output: bool,
}

impl BloomUniformKey {
    fn matches(
        &self,
        weights: &[f32],
        filter: BloomFilter,
        prefilter: bool,
        control: BloomControl,
        full_res_output: bool,
    ) -> bool {
        self.filter == Some(filter)
            && self.prefilter == prefilter
            && self.control == Some(control)
            && self.full_res_output == full_res_output
            && self.weights_bits.len() == weights.len()
            && self.weights_bits.iter().zip(weights).all(|(&a, &b)| a == b.to_bits())
    }

    fn update(
        &mut self,
        weights: &[f32],
        filter: BloomFilter,
        prefilter: bool,
        control: BloomControl,
        full_res_output: bool,
    ) {
        self.weights_bits.clear();
        self.weights_bits.extend(weights.iter().map(|w| w.to_bits()));
        self.filter = Some(filter);
        self.prefilter = prefilter;
        self.control = Some(control);
        self.full_res_output = full_res_output;
    }
}

#[derive(Debug, Default)]
struct BloomUniformCache {
    staged: Vec<u8>,
    last_key: BloomUniformKey,
}

/// Compiled `Rgba16Float` downsample and RNE shader-combined `3×3` tent-upsample pipelines plus a
/// persistent dynamic-offset uniform buffer (`16` aligned slots, `0` per-frame buffer allocations).
#[derive(Debug)]
pub struct BloomPipelines {
    down_layout: wgpu::BindGroupLayout,
    up_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    binom5_h_pipeline: wgpu::RenderPipeline,
    binom5_v_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    up_mip_pipeline: wgpu::RenderPipeline,
    up_full_pipeline: wgpu::RenderPipeline,
    dualk_down_pipeline: wgpu::RenderPipeline,
    dualk_up_mip_pipeline: wgpu::RenderPipeline,
    dualk_up_full_pipeline: wgpu::RenderPipeline,
    uniform: TrackedBuffer,
    uniform_stride: u32,
    uniform_cache: Mutex<BloomUniformCache>,
}

impl BloomPipelines {
    /// Compiles `bloom.wgsl` and allocates the persistent dynamic-offset uniform buffer.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()),
        });
        let tex_entry = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size_of::<BloomPassUniform>() as u64),
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let down_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom down"),
            entries: &[tex_entry(0, true), uniform_entry, sampler_entry],
        });
        let up_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom up"),
            entries: &[tex_entry(0, true), uniform_entry, tex_entry(2, false), sampler_entry],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom linear clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let down_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom down"),
            bind_group_layouts: &[Some(&down_layout)],
            immediate_size: 0,
        });
        let up_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom up"),
            bind_group_layouts: &[Some(&up_layout)],
            immediate_size: 0,
        });

        let make_pipeline =
            |label: &str, pipe_layout: &wgpu::PipelineLayout, entry: &str, format: wgpu::TextureFormat| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(pipe_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_bloom"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };

        let binom5_h_pipeline =
            make_pipeline("bloom binom5 h", &down_pipeline_layout, "fs_bloom_binom5_h", HDR_FORMAT);
        let binom5_v_pipeline =
            make_pipeline("bloom binom5 v", &down_pipeline_layout, "fs_bloom_binom5_v", HDR_FORMAT);
        let down_pipeline = make_pipeline("bloom down", &down_pipeline_layout, "fs_bloom_down", HDR_FORMAT);
        // Pyramid upsample pass (`blend: None`): combines `a_k * M_k + src_scale * up_tent(U_{k+1})`
        // in `f32` inside `fs_bloom_up` and pre-rounds via `bloom_f16_rne3` before writing to
        // `Rgba16Float`, avoiding hardware ROP round-toward-zero truncation bias on D3D12/Vulkan.
        let up_mip_pipeline = make_pipeline("bloom up mip", &up_pipeline_layout, "fs_bloom_up", HDR_FORMAT);
        // Full-resolution inspection pass (`blend: None`, core WebGPU 1.0 `Rgba32Float` render
        // attachment) reads `U_1` (`Rgba16Float`) via `fs_bloom_up` in `f32` without adding a
        // spurious `(L + 1)`-th binary16 rounding that `hdr.wgsl`'s `hdr_bloom_tent_up` avoids.
        let up_full_pipeline = make_pipeline(
            "bloom up full",
            &up_pipeline_layout,
            "fs_bloom_up",
            wgpu::TextureFormat::Rgba32Float,
        );
        let dualk_down_pipeline =
            make_pipeline("bloom dualk down", &down_pipeline_layout, "fs_bloom_dualk_down", HDR_FORMAT);
        let dualk_up_mip_pipeline =
            make_pipeline("bloom dualk up mip", &up_pipeline_layout, "fs_bloom_dualk_up", HDR_FORMAT);
        let dualk_up_full_pipeline = make_pipeline(
            "bloom dualk up full",
            &up_pipeline_layout,
            "fs_bloom_dualk_up",
            wgpu::TextureFormat::Rgba32Float,
        );

        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let uniform_stride = (size_of::<BloomPassUniform>() as u32).next_multiple_of(align);
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "bloom pass uniforms",
            u64::from(uniform_stride) * (MAX_BLOOM_PASS_SLOTS as u64),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        Self {
            down_layout,
            up_layout,
            sampler,
            binom5_h_pipeline,
            binom5_v_pipeline,
            down_pipeline,
            up_mip_pipeline,
            up_full_pipeline,
            dualk_down_pipeline,
            dualk_up_mip_pipeline,
            dualk_up_full_pipeline,
            uniform,
            uniform_stride,
            uniform_cache: Mutex::new(BloomUniformCache::default()),
        }
    }

    fn create_down_bind_group(
        &self,
        gpu: &Gpu,
        label: &str,
        src_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.down_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform.raw(),
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<BloomPassUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }

    fn create_up_bind_group(
        &self,
        gpu: &Gpu,
        label: &str,
        src_view: &wgpu::TextureView,
        curr_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.up_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform.raw(),
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<BloomPassUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(curr_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }

    /// Encodes optional full-resolution separable binomial-5 prefilter passes (`"gpu.bloom_prefilter"`),
    /// `L` downsample passes (`"gpu.bloom_down"`), and `L - 1` RNE shader-combined upsample passes
    /// (`"gpu.bloom_up"`) for [`BloomFilter::Cod13`] or [`BloomFilter::DualKawase`], plus an
    /// optional full-resolution `Rgba32Float` output pass.
    ///
    /// Returns `(render_passes_encoded, draw_calls_encoded, bytes_uploaded)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_filtered(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pyramid: &mut BloomPyramid,
        source_id: u64,
        source_view: &wgpu::TextureView,
        size: [u32; 2],
        weights: &[f32],
        filter: BloomFilter,
        prefilter: bool,
        control: BloomControl,
        full_res_output: Option<&wgpu::TextureView>,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        let levels = weights.len();
        debug_assert!((MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels));
        pyramid.ensure_with_prefilter(gpu, self, size, levels, prefilter);
        pyramid.ensure_input_bind_group(gpu, self, source_id, source_view);

        let eff_w = |k: usize| -> f32 {
            if control == BloomControl::UnnormalisedAdditive { 1.0 } else { weights[k].max(0.0) }
        };
        let pre_passes = if prefilter { 2 } else { 0 };
        let total_passes = pre_passes + levels + (levels - 1) + usize::from(full_res_output.is_some());
        debug_assert!(total_passes <= MAX_BLOOM_PASS_SLOTS);

        let stride = self.uniform_stride as usize;
        let upload_len = (total_passes - 1) * stride + size_of::<BloomPassUniform>();
        let has_full_res = full_res_output.is_some();
        let bytes_uploaded = {
            let mut cache = self.uniform_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if cache.last_key.matches(weights, filter, prefilter, control, has_full_res) {
                0
            } else {
                cache.staged.resize(upload_len, 0);
                cache.staged[..upload_len].fill(0);
                let ctrl_code = control.shader_code();
                let thr = if prefilter { 0.0 } else { control.threshold_value() };

                let write_slot = |staged: &mut [u8], slot: usize, params: [f32; 4]| {
                    let u = BloomPassUniform { params };
                    let off = slot * stride;
                    staged[off..off + size_of::<BloomPassUniform>()].copy_from_slice(bytemuck::bytes_of(&u));
                };

                if prefilter {
                    write_slot(&mut cache.staged, 0, [1.0, 0.0, ctrl_code, 0.0]);
                    write_slot(&mut cache.staged, 1, [1.0, 0.0, ctrl_code, 0.0]);
                }
                for k in 0..levels {
                    write_slot(
                        &mut cache.staged,
                        pre_passes + k,
                        [1.0, if k == 0 { 1.0 } else { 0.0 }, ctrl_code, thr],
                    );
                }
                for (step, k) in (0..(levels - 1)).rev().enumerate() {
                    let src_scale = if step == 0 { eff_w(levels - 1) } else { 1.0 };
                    let dst_weight = eff_w(k);
                    write_slot(
                        &mut cache.staged,
                        pre_passes + levels + step,
                        [src_scale, dst_weight, ctrl_code, 1.0],
                    );
                }
                if has_full_res {
                    write_slot(&mut cache.staged, pre_passes + 2 * levels - 1, [1.0, 0.0, ctrl_code, 0.0]);
                }
                tracked::write_buffer(gpu, &self.uniform, 0, &cache.staged[..upload_len]);
                cache.last_key.update(weights, filter, prefilter, control, has_full_res);
                upload_len as u64
            }
        };

        let input_bg = &pyramid.input_bind_group.as_ref().expect("bound above").1;
        if prefilter {
            let h_view = pyramid.prefilter_h_view.as_ref().expect("prefilter h view");
            let v_view = pyramid.prefilter_v_view.as_ref().expect("prefilter v view");
            let h_bg = pyramid.prefilter_h_bg.as_ref().expect("prefilter h bg");
            for (slot, (pipe, src_bg, dst_view, label)) in [
                (&self.binom5_h_pipeline, input_bg, h_view, "bloom binom5 h"),
                (&self.binom5_v_pipeline, h_bg, v_view, "bloom binom5 v"),
            ]
            .into_iter()
            .enumerate()
            {
                let dyn_offset = (slot as u32) * self.uniform_stride;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    timestamp_writes: timing.render_writes("gpu.bloom_prefilter"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, src_bg, &[dyn_offset]);
                pass.draw(0..3, 0..1);
            }
        }

        let (down_pipe, up_mip_pipe, up_full_pipe) = match filter {
            BloomFilter::Cod13 => (&self.down_pipeline, &self.up_mip_pipeline, &self.up_full_pipeline),
            BloomFilter::DualKawase => {
                (&self.dualk_down_pipeline, &self.dualk_up_mip_pipeline, &self.dualk_up_full_pipeline)
            }
        };

        // 1. `L` downsample passes (`M_1 … M_L` into `down_views[0 .. L]`).
        let level0_bg =
            if prefilter { pyramid.prefilter_v_down_bg.as_ref().expect("prefilter v bg") } else { input_bg };
        for k in 0..levels {
            let src_bg = if k == 0 { level0_bg } else { &pyramid.down_src_bind_groups[k - 1] };
            let dyn_offset = ((pre_passes + k) as u32) * self.uniform_stride;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom down"),
                timestamp_writes: timing.render_writes("gpu.bloom_down"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pyramid.down_views[k],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(down_pipe);
            pass.set_bind_group(0, src_bg, &[dyn_offset]);
            pass.draw(0..3, 0..1);
        }

        // 2. `L - 1` shader-combined upsample passes (`U_{L-1} -> … -> U_1` in `up_views[0]`).
        for (step, k) in (0..(levels - 1)).rev().enumerate() {
            let dyn_offset = ((pre_passes + levels + step) as u32) * self.uniform_stride;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom up"),
                timestamp_writes: timing.render_writes("gpu.bloom_up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pyramid.up_views[k],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(up_mip_pipe);
            pass.set_bind_group(0, &pyramid.up_bind_groups[k], &[dyn_offset]);
            pass.draw(0..3, 0..1);
        }

        // 3. Optional `L`-th upsample into full-resolution `[W_0, H_0]` `Rgba32Float`.
        if let Some(out_view) = full_res_output {
            let dyn_offset = ((pre_passes + 2 * levels - 1) as u32) * self.uniform_stride;
            let full_bg = pyramid.full_res_bind_group.as_ref().expect("built for L >= 2");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom up full"),
                timestamp_writes: timing.render_writes("gpu.bloom_up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(up_full_pipe);
            pass.set_bind_group(0, full_bg, &[dyn_offset]);
            pass.draw(0..3, 0..1);
        }

        let count = total_passes as u64;
        (count, count, bytes_uploaded)
    }

    /// Uploads a linear RGB `input` image (`size = [width, height]`) to a temporary tracked
    /// `Rgba16Float` source texture, runs the full `2L`-pass GPU bloom pyramid into a temporary
    /// tracked `Rgba32Float` destination texture, and reads back the GPU's full-resolution bloom
    /// output (`T-BLM1`..`T-BLM3`).
    ///
    /// # Errors
    /// When `levels` is outside `4..=7`, `input.len() != width * height`, or GPU read-back fails.
    pub fn evaluate_rgb(
        &self,
        gpu: &Gpu,
        pyramid: &mut BloomPyramid,
        input: &[[f32; 3]],
        size: [u32; 2],
        weights: &[f32],
        control: BloomControl,
    ) -> Result<Vec<[f32; 3]>, String> {
        self.evaluate_rgb_filtered(gpu, pyramid, input, size, weights, BloomFilter::Cod13, false, control)
    }

    /// Evaluates the GPU bloom pyramid for an arbitrary [`BloomFilter`] and optional binomial-5
    /// prefilter (`T-BLM6`), reading back the full-resolution `Rgba32Float` output.
    ///
    /// # Errors
    /// When `levels` is outside `4..=7`, `input.len() != width * height`, or GPU read-back fails.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_rgb_filtered(
        &self,
        gpu: &Gpu,
        pyramid: &mut BloomPyramid,
        input: &[[f32; 3]],
        size: [u32; 2],
        weights: &[f32],
        filter: BloomFilter,
        prefilter: bool,
        control: BloomControl,
    ) -> Result<Vec<[f32; 3]>, String> {
        let levels = weights.len();
        if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&levels) {
            return Err(BloomError::InvalidLevels(levels).to_string());
        }
        let (w, h) = (size[0].max(1), size[1].max(1));
        if input.len() != (w as usize) * (h as usize) {
            return Err(format!("expected {} input pixels for {w}x{h}, got {}", w * h, input.len()));
        }
        let extent = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let src_tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("bloom eval input"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        let dst_tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("bloom eval output"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );

        // Pack `[f32; 3]` -> `Rgba16Float` (`8` bytes/texel) and upload via `queue.write_texture`.
        let row_bytes = (w as usize) * 8;
        let mut raw_f16 = Vec::with_capacity(row_bytes * (h as usize));
        for &rgb in input {
            for c in rgb {
                raw_f16.extend_from_slice(&f16_to_bits(c.max(0.0)).to_le_bytes());
            }
            raw_f16.extend_from_slice(&f16_to_bits(1.0).to_le_bytes());
        }
        gpu.queue.write_texture(
            src_tex.raw().as_image_copy(),
            &raw_f16,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
            extent,
        );

        let view_desc = wgpu::TextureViewDescriptor::default();
        let src_view = src_tex.create_view(&view_desc);
        let dst_view = dst_tex.create_view(&view_desc);
        let src_id = next_bloom_source_id();

        let mut encoder =
            gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bloom eval") });
        let mut inert_timing = crate::gpu_time::FrameTiming::inert();
        self.encode_filtered(
            gpu,
            &mut encoder,
            pyramid,
            src_id,
            &src_view,
            [w, h],
            weights,
            filter,
            prefilter,
            control,
            Some(&dst_view),
            &mut inert_timing,
        );
        gpu.queue.submit([encoder.finish()]);
        let out = read_rgba32float_rgb(gpu, dst_tex.raw());
        drop((dst_view, src_view, dst_tex, src_tex));
        out
    }
}

fn read_rgba32float_rgb(gpu: &Gpu, texture: &wgpu::Texture) -> Result<Vec<[f32; 3]>, String> {
    let (w, h) = (texture.width(), texture.height());
    let row_bytes = w * 16;
    let padded_row = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = tracked::buffer(
        gpu,
        K::Readback,
        "bloom rgba32float readback",
        u64::from(padded_row) * u64::from(h),
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bloom rgba32float readback"),
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: staging.raw(),
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let raw = gpu.read_buffer(staging.raw())?;
    drop(staging);

    let mut out = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h {
        let start = (y * padded_row) as usize;
        let row = &raw[start..start + (row_bytes as usize)];
        for texel in row.as_chunks::<16>().0 {
            out.push([
                f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]),
                f32::from_le_bytes([texel[4], texel[5], texel[6], texel[7]]),
                f32::from_le_bytes([texel[8], texel[9], texel[10], texel[11]]),
            ]);
        }
    }
    Ok(out)
}

/// Reusable `L`-level `Rgba16Float` bloom texture chain (`L` downsample textures `M_1 … M_L` +
/// `L - 1` upsample textures `U_1 … U_{L-1}`, `10.54 MiB` at `1920 × 1080` for `L = 6`), tracked
/// under [`GpuMemoryKind::Targets`] and shared across draws of equal size
/// (`docs/research/bloom-and-post.md` §4.2).
#[derive(Debug, Default)]
pub struct BloomPyramid {
    pipelines_id: usize,
    generation: u64,
    size: [u32; 2],
    levels: usize,
    prefilter_active: bool,
    _prefilter_h: Option<TrackedTexture>,
    prefilter_h_view: Option<wgpu::TextureView>,
    prefilter_h_bg: Option<wgpu::BindGroup>,
    _prefilter_v: Option<TrackedTexture>,
    prefilter_v_view: Option<wgpu::TextureView>,
    prefilter_v_down_bg: Option<wgpu::BindGroup>,
    _down_mips: Vec<TrackedTexture>,
    down_views: Vec<wgpu::TextureView>,
    down_src_bind_groups: Vec<wgpu::BindGroup>,
    _up_mips: Vec<TrackedTexture>,
    up_views: Vec<wgpu::TextureView>,
    up_bind_groups: Vec<wgpu::BindGroup>,
    full_res_bind_group: Option<wgpu::BindGroup>,
    input_bind_group: Option<(u64, wgpu::BindGroup)>,
}

impl BloomPyramid {
    /// Creates an empty, unallocated pyramid (`0` GPU bytes until [`BloomPipelines::encode`] runs).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pipelines_id: 0,
            generation: 0,
            size: [0, 0],
            levels: 0,
            prefilter_active: false,
            _prefilter_h: None,
            prefilter_h_view: None,
            prefilter_h_bg: None,
            _prefilter_v: None,
            prefilter_v_view: None,
            prefilter_v_down_bg: None,
            _down_mips: Vec::new(),
            down_views: Vec::new(),
            down_src_bind_groups: Vec::new(),
            _up_mips: Vec::new(),
            up_views: Vec::new(),
            up_bind_groups: Vec::new(),
            full_res_bind_group: None,
            input_bind_group: None,
        }
    }

    /// Releases all `Rgba16Float` mip textures immediately back to `GpuLedger`.
    pub fn clear(&mut self) {
        self.input_bind_group = None;
        self.full_res_bind_group = None;
        self.up_bind_groups.clear();
        self.up_views.clear();
        self._up_mips.clear();
        self.down_src_bind_groups.clear();
        self.down_views.clear();
        self._down_mips.clear();
        self.prefilter_v_down_bg = None;
        self.prefilter_v_view = None;
        self._prefilter_v = None;
        self.prefilter_h_bg = None;
        self.prefilter_h_view = None;
        self._prefilter_h = None;
        self.prefilter_active = false;
        self.generation = 0;
        self.size = [0, 0];
        self.levels = 0;
    }

    /// Whether the full-resolution binomial-5 prefilter scratch textures are currently allocated.
    #[must_use]
    pub const fn has_prefilter(&self) -> bool {
        self.prefilter_active
    }

    /// Monotonic generation ID of the current texture allocation (`0` when unallocated).
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Current full-resolution pane size `[width, height]` this chain is built for (`[0, 0]` if empty).
    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Number of allocated sub-resolution `Rgba16Float` levels (`0` if empty, else `4..=7`).
    #[must_use]
    pub const fn levels(&self) -> usize {
        self.levels
    }

    /// View of the top (`half`-resolution, `size_1`) bloom level holding `U_1` after
    /// [`BloomPipelines::encode`] completes, or `None` when empty.
    #[must_use]
    pub fn top_view(&self) -> Option<&wgpu::TextureView> {
        self.up_views.first().or_else(|| self.down_views.first())
    }

    /// Underlying `1x Rgba16Float` texture of the top (`half`-resolution, `size_1`) bloom level
    /// holding `U_1`, or `None` when empty.
    #[must_use]
    pub fn top_texture(&self) -> Option<&wgpu::Texture> {
        self._up_mips.first().or_else(|| self._down_mips.first()).map(TrackedTexture::raw)
    }

    #[allow(dead_code)]
    pub(crate) fn ensure(&mut self, gpu: &Gpu, pipelines: &BloomPipelines, size: [u32; 2], levels: usize) {
        self.ensure_with_prefilter(gpu, pipelines, size, levels, false);
    }

    pub(crate) fn ensure_with_prefilter(
        &mut self,
        gpu: &Gpu,
        pipelines: &BloomPipelines,
        size: [u32; 2],
        levels: usize,
        prefilter: bool,
    ) {
        let size = [size[0].max(1), size[1].max(1)];
        let pipe_id = std::ptr::from_ref(pipelines).addr();
        if self.pipelines_id == pipe_id && self.size == size && self.levels == levels {
            if self.prefilter_active == prefilter {
                return;
            }
            self.sync_prefilter(gpu, pipelines, size, prefilter);
            return;
        }
        // Release previous textures before allocating the new chain so peak VRAM never holds two chains.
        self.clear();
        let chain_sizes = mip_chain_sizes(size, levels);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let view_desc = wgpu::TextureViewDescriptor::default();

        let mut down_mips = Vec::with_capacity(levels);
        let mut down_views = Vec::with_capacity(levels);
        let mut down_src_bgs = Vec::with_capacity(levels.saturating_sub(1));
        for (idx, &[w, h]) in chain_sizes[1..].iter().enumerate() {
            let label = format!("bloom down mip {}", idx + 1);
            let tex = tracked::texture(
                gpu,
                K::Targets,
                &wgpu::TextureDescriptor {
                    label: Some(&label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage,
                    view_formats: &[],
                },
            );
            let view = tex.create_view(&view_desc);
            if idx + 1 < levels {
                down_src_bgs.push(pipelines.create_down_bind_group(gpu, &label, &view));
            }
            down_mips.push(tex);
            down_views.push(view);
        }

        let up_count = levels.saturating_sub(1);
        let mut up_mips = Vec::with_capacity(up_count);
        let mut up_views = Vec::with_capacity(up_count);
        for (idx, &[w, h]) in chain_sizes[1..levels].iter().enumerate() {
            let label = format!("bloom up mip {}", idx + 1);
            let tex = tracked::texture(
                gpu,
                K::Targets,
                &wgpu::TextureDescriptor {
                    label: Some(&label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage,
                    view_formats: &[],
                },
            );
            let view = tex.create_view(&view_desc);
            up_mips.push(tex);
            up_views.push(view);
        }

        let mut up_bgs = Vec::with_capacity(up_count);
        for k in 0..up_count {
            let src_view = if k + 1 == up_count { &down_views[levels - 1] } else { &up_views[k + 1] };
            let label = format!("bloom up bg {}", k + 1);
            up_bgs.push(pipelines.create_up_bind_group(gpu, &label, src_view, &down_views[k]));
        }
        let full_res_bg = (!up_views.is_empty())
            .then(|| pipelines.create_up_bind_group(gpu, "bloom up full bg", &up_views[0], &down_views[0]));

        self.pipelines_id = pipe_id;
        self.generation = next_bloom_source_id();
        self.size = size;
        self.levels = levels;
        self._down_mips = down_mips;
        self.down_views = down_views;
        self.down_src_bind_groups = down_src_bgs;
        self._up_mips = up_mips;
        self.up_views = up_views;
        self.up_bind_groups = up_bgs;
        self.full_res_bind_group = full_res_bg;
        self.sync_prefilter(gpu, pipelines, size, prefilter);
    }

    fn sync_prefilter(&mut self, gpu: &Gpu, pipelines: &BloomPipelines, size: [u32; 2], prefilter: bool) {
        self.prefilter_v_down_bg = None;
        self.prefilter_v_view = None;
        self._prefilter_v = None;
        self.prefilter_h_bg = None;
        self.prefilter_h_view = None;
        self._prefilter_h = None;
        self.prefilter_active = prefilter;
        if !prefilter {
            return;
        }
        let extent = wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let view_desc = wgpu::TextureViewDescriptor::default();
        let make = |label: &str| {
            tracked::texture(
                gpu,
                K::Targets,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage,
                    view_formats: &[],
                },
            )
        };
        let tex_h = make("bloom prefilter h");
        let view_h = tex_h.create_view(&view_desc);
        let bg_h = pipelines.create_down_bind_group(gpu, "bloom prefilter h bg", &view_h);
        let tex_v = make("bloom prefilter v");
        let view_v = tex_v.create_view(&view_desc);
        let bg_v = pipelines.create_down_bind_group(gpu, "bloom prefilter v bg", &view_v);
        self._prefilter_h = Some(tex_h);
        self.prefilter_h_view = Some(view_h);
        self.prefilter_h_bg = Some(bg_h);
        self._prefilter_v = Some(tex_v);
        self.prefilter_v_view = Some(view_v);
        self.prefilter_v_down_bg = Some(bg_v);
    }

    fn ensure_input_bind_group(
        &mut self,
        gpu: &Gpu,
        pipelines: &BloomPipelines,
        source_id: u64,
        source_view: &wgpu::TextureView,
    ) {
        if self.input_bind_group.as_ref().is_some_and(|(id, _)| *id == source_id) {
            return;
        }
        let bg = pipelines.create_down_bind_group(gpu, "bloom input", source_view);
        self.input_bind_group = Some((source_id, bg));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdr::{HdrPost, final_pass_msaa};

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    fn has_banned_platform_transcendental(src: &str) -> Option<&'static str> {
        const BANNED: [&str; 9] =
            [".exp(", ".exp2(", ".ln(", ".log2(", ".log10(", ".powf(", ".sin(", ".cos(", ".mul_add("];
        BANNED.into_iter().find(|pat| src.contains(pat))
    }

    /// Exact-coverage rasteriser of a square emitter centred at `(cx, cy)` pixels with `side` px
    /// and total `flux = radiance * side^2` (`bloom_filters.py` `emitter_image(..., "exact")`).
    fn exact_emitter_image(size: [u32; 2], cx: f64, cy: f64, side: f64, flux: f64) -> Vec<[f32; 3]> {
        let (w, h) = (size[0] as usize, size[1] as usize);
        let mut img = vec![[0.0_f32; 3]; w * h];
        let radiance = flux / (side * side);
        let (x0, x1) = (cx - 0.5 * side, cx + 0.5 * side);
        let (y0, y1) = (cy - 0.5 * side, cy + 0.5 * side);
        let ix0 = (x0.floor() as i32 - 1).max(0);
        let ix1 = (x1.floor() as i32 + 2).min(w as i32);
        let iy0 = (y0.floor() as i32 - 1).max(0);
        let iy1 = (y1.floor() as i32 + 2).min(h as i32);
        for iy in iy0..iy1 {
            let oy = (y1.min(f64::from(iy + 1)) - y0.max(f64::from(iy))).max(0.0);
            for ix in ix0..ix1 {
                let ox = (x1.min(f64::from(ix + 1)) - x0.max(f64::from(ix))).max(0.0);
                let v = (radiance * ox * oy) as f32;
                img[(iy as usize) * w + (ix as usize)] = [v, v, v];
            }
        }
        img
    }

    fn sum_green_f64(img: &[[f32; 3]]) -> f64 {
        img.iter().map(|c| f64::from(c[1])).sum()
    }

    #[test]
    fn t_blm0_wgsl_validates_in_naga_stencils_match_bilinear_and_zero_platform_transcendentals() {
        assert_eq!(validate_wgsl(BLOOM_WGSL), Ok(()));
        // Paired control: renaming only the definition of `bloom_load` leaves its 52 call sites
        // unresolved and fails `naga` validation.
        let broken = BLOOM_WGSL.replacen("bloom_load(", "missing_bloom_load(", 1);
        assert!(validate_wgsl(&broken).is_err());

        // Constant sync between `bloom.wgsl`, `hdr.wgsl`, and the Rust filter weights:
        for literal in ["0.125", "0.03125", "0.0625", "1.0 / 16.0", "0.2126", "0.7152", "0.0722"] {
            assert!(BLOOM_WGSL.contains(literal), "bloom.wgsl missing `{literal}`");
        }
        assert!(include_str!("hdr.wgsl").contains("1.0 / 16.0"));

        // Production source check: 0 platform transcendentals or `mul_add` in `bloom.rs`.
        let src = include_str!("bloom.rs");
        let prod = src.split("#[cfg(test)]").next().expect("production code");
        assert_eq!(
            has_banned_platform_transcendental(prod),
            None,
            "production bloom.rs called a platform transcendental"
        );
        // Control: a planted `.exp(` call is caught immediately.
        assert_eq!(has_banned_platform_transcendental("let y = (-x).exp();"), Some(".exp("));

        // 1080p 6-level downsample chain = 5,528,880 B (`5.27 MiB`), plus 5-level upsample chain
        // = 5,524,800 B -> total `BloomPyramid` = 11,053,680 B (`10.54 MiB`).
        let down_1080p = downsample_chain_byte_size([1920, 1080], 6);
        assert_eq!(down_1080p, 5_528_880);
        let bytes_1080p = pyramid_byte_size([1920, 1080], 6);
        assert_eq!(bytes_1080p, 11_053_680);
        let mib = (bytes_1080p as f64) / ((1u64 << 20) as f64);
        assert!((mib - 10.541_61).abs() < 1.0e-3, "1080p 6-level pyramid = {mib:.4} MiB");

        // Exact 0-ULP equivalence of `bloom.wgsl`'s `bloom_f16_rne` bit-rounding formula against
        // `cav_core::photometry::chain::f16_round` across subnormals, ties-to-even, and normals:
        let wgsl_f16_rne_twin = |x: f32| -> f32 {
            let a = x.max(0.0);
            let bits = a.to_bits();
            if bits < 0x3880_0000 {
                let q = (a + 0.5).to_bits() - 0x3f00_0000;
                return (q as f32) * (1.0 / 16_777_216.0);
            }
            if bits >= 0x477f_e000 {
                return 65_504.0;
            }
            let odd = (bits >> 13) & 1;
            let rounded = (bits + (0x0fff + odd)) & 0xffff_e000;
            f32::from_bits(rounded)
        };
        for bits in (0u32..0x3880_2000).step_by(97).chain((0x387f_f000..0x4780_0000).step_by(251)) {
            let v = f32::from_bits(bits);
            let expected = f16_round(v).min(65_504.0);
            assert_eq!(
                wgsl_f16_rne_twin(v).to_bits(),
                expected.to_bits(),
                "bloom_f16_rne mismatch at 0x{bits:08x} ({v})"
            );
        }

        // All 65,536 binary16 bit patterns round-trip through `f16_from_bits` -> `f16_to_bits`:
        for bits in 0..=u16::MAX {
            let v = cav_core::photometry::chain::f16_from_bits(bits);
            let back = f16_to_bits(v);
            if v.is_nan() {
                assert!(cav_core::photometry::chain::f16_from_bits(back).is_nan());
            } else {
                assert_eq!(back, bits, "f16 round-trip failed for 0x{bits:04x} ({v})");
            }
        }

        // 0-ULP equivalence between 36-load `down_cod13_f32` / 16-load `tent_upsample_pixel_f32`
        // and direct continuous `(u, v)` bilinear evaluations on an asymmetric RGB field:
        let size = [19u32, 15u32];
        let src_img: Vec<[f32; 3]> = (0..(19 * 15))
            .map(|i| {
                [
                    ((i * 17 + 3) % 97) as f32 * 0.125,
                    ((i * 31 + 7) % 89) as f32 * 0.0625,
                    ((i * 43 + 11) % 83) as f32 * 0.25,
                ]
            })
            .collect();
        let bilinear_naive = |im: &[[f32; 3]], dims: [u32; 2], u: f32, v: f32| -> [f32; 3] {
            let x = u - 0.5;
            let y = v - 0.5;
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let fx = x - (x0 as f32);
            let fy = y - (y0 as f32);
            let c00 = load_rgb_f32(im, dims, x0, y0, false, 0.0);
            let c10 = load_rgb_f32(im, dims, x0 + 1, y0, false, 0.0);
            let c01 = load_rgb_f32(im, dims, x0, y0 + 1, false, 0.0);
            let c11 = load_rgb_f32(im, dims, x0 + 1, y0 + 1, false, 0.0);
            std::array::from_fn(|c| {
                c00[c] * ((1.0 - fx) * (1.0 - fy))
                    + c10[c] * (fx * (1.0 - fy))
                    + c01[c] * ((1.0 - fx) * fy)
                    + c11[c] * (fx * fy)
            })
        };
        let dst_down = [10u32, 8u32];
        let fast_down = down_cod13_f32(&src_img, size, dst_down, false, false, 0.0);
        for yd in 0..8 {
            for xd in 0..10 {
                let (u, v) = ((xd as f32 + 0.5) * 2.0, (yd as f32 + 0.5) * 2.0);
                let t = |dx: f32, dy: f32| bilinear_naive(&src_img, size, u + dx, v + dy);
                let (a, b, c) = (t(-2.0, -2.0), t(0.0, -2.0), t(2.0, -2.0));
                let (d, e, f) = (t(-2.0, 0.0), t(0.0, 0.0), t(2.0, 0.0));
                let (g, hh, ii) = (t(-2.0, 2.0), t(0.0, 2.0), t(2.0, 2.0));
                let (j, k, l, m) = (t(-1.0, -1.0), t(1.0, -1.0), t(-1.0, 1.0), t(1.0, 1.0));
                let ref_px = add3(
                    add3(scale3(e, 0.125), scale3(add3(add3(a, c), add3(g, ii)), 0.031_25)),
                    add3(
                        scale3(add3(add3(b, d), add3(f, hh)), 0.0625),
                        scale3(add3(add3(j, k), add3(l, m)), 0.125),
                    ),
                );
                assert_eq!(fast_down[(yd * 10 + xd) as usize], ref_px);
            }
        }
        for yd in 0..30 {
            for xd in 0..38 {
                let (u, v) = ((xd as f32 + 0.5) * 0.5, (yd as f32 + 0.5) * 0.5);
                let s = |dx: f32, dy: f32| bilinear_naive(&src_img, size, u + dx, v + dy);
                let ref_up = scale3(
                    add3(
                        add3(
                            scale3(s(0.0, 0.0), 4.0),
                            scale3(
                                add3(add3(s(-1.0, 0.0), s(1.0, 0.0)), add3(s(0.0, -1.0), s(0.0, 1.0))),
                                2.0,
                            ),
                        ),
                        add3(add3(s(-1.0, -1.0), s(1.0, -1.0)), add3(s(-1.0, 1.0), s(1.0, 1.0))),
                    ),
                    1.0 / 16.0,
                );
                assert_eq!(tent_upsample_pixel_f32(&src_img, size, [xd, yd], false), ref_up);
            }
        }
    }

    #[test]
    fn t_blm1_energy_conservation_border_nongain_and_four_paired_failing_controls() {
        // 1. Interior energy conservation across `1024 x 1024` and non-power-of-two `1920 x 1080`
        //    (odd intermediate mip `240 x 135 -> 120 x 68`), `L in 4..=7`, and all three PSF kinds.
        let n6 = 1024u32;
        let mut center6_f64 = vec![0.0_f64; (n6 * n6) as usize];
        center6_f64[(512 * n6 + 512) as usize] = 40.0;
        let mut center6_rgb = vec![[0.0_f32; 3]; (n6 * n6) as usize];
        center6_rgb[(512 * n6 + 512) as usize] = [40.0, 40.0, 40.0];

        // Level 7 (`stride = 128 px`) has support radius `~1018 px`, so an interior emitter whose
        // full 7-level support stays inside `[0, W) x [0, H)` sits at `(1024, 1024)` on `2048^2`.
        let n7 = 2048u32;
        let mut center7_f64 = vec![0.0_f64; (n7 * n7) as usize];
        center7_f64[(1024 * n7 + 1024) as usize] = 40.0;
        let mut center7_rgb = vec![[0.0_f32; 3]; (n7 * n7) as usize];
        center7_rgb[(1024 * n7 + 1024) as usize] = [40.0, 40.0, 40.0];

        let gauss = BloomPsf::gaussian_px(6.0, 1080).unwrap();
        let pow = BloomPsf::DEFAULT_POWER_LAW;

        for levels in MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS {
            let (side, c_f64, c_rgb) = if levels <= 6 {
                (n6, center6_f64.as_slice(), center6_rgb.as_slice())
            } else {
                (n7, center7_f64.as_slice(), center7_rgb.as_slice())
            };
            let uni = BloomPsf::uniform(levels).unwrap();
            for (label, psf) in [("uniform", uni), ("gaussian", gauss), ("power_law", pow)] {
                // At `L = 7` (`2048^2`), `power_law` carries positive weight on all 7 levels; skip
                // the two redundant `2048^2` sweeps so debug unit tests stay under ~6 s.
                if levels == 7 && label != "power_law" {
                    continue;
                }
                let w_f32 = resolve_psf_weights(psf, 1080, levels).unwrap();
                let w_f64: Vec<f64> = {
                    let s: f64 = w_f32.iter().map(|&v| f64::from(v)).sum();
                    w_f32.iter().map(|&v| f64::from(v) / s).collect()
                };
                let out64 = bloom_pyramid_f64(c_f64, [side, side], &w_f64, BloomControl::None);
                let ratio64: f64 = out64.iter().sum::<f64>() / 40.0;
                assert!(
                    (ratio64 - 1.0).abs() <= 1.0e-9,
                    "T-BLM1 f64 (L={levels}, {label}): ratio={ratio64:.12}"
                );

                // Check `f32` and `f16` across all `L in 4..=6` PSFs plus `L = 7` `power_law`
                // (keeping debug unit-test runtime under ~4 s for `cargo xtask quick`).
                if levels <= 6 || label == "power_law" {
                    let out32 = bloom_pyramid_f32(c_rgb, [side, side], &w_f32, BloomControl::None);
                    let ratio32 = sum_green_f64(&out32) / 40.0;
                    assert!(
                        (ratio32 - 1.0).abs() <= 1.0e-6,
                        "T-BLM1 f32 (L={levels}, {label}): ratio={ratio32:.9}"
                    );
                    if levels == 4 && label == "uniform" {
                        let mut unit_rgb = vec![[0.0_f32; 3]; (n6 * n6) as usize];
                        unit_rgb[(512 * n6 + 512) as usize] = [1.0, 1.0, 1.0];
                        let dyadic2 =
                            resolve_psf_weights(BloomPsf::explicit(&[0.5, 0.5, 0.0, 0.0]).unwrap(), 1080, 4)
                                .unwrap();
                        let unit32 = bloom_pyramid_f32(&unit_rgb, [n6, n6], &dyadic2, BloomControl::None);
                        let unit_ratio32 = sum_green_f64(&unit32);
                        assert!(
                            (unit_ratio32 - 1.0).abs() <= 1.0e-9,
                            "dyadic L=4 unit-impulse f32 ratio must be exact to 1e-9, got {unit_ratio32:.12}"
                        );
                    }
                    if levels <= 6 {
                        let out16 = bloom_pyramid_f16(c_rgb, [side, side], &w_f32, BloomControl::None, false);
                        let ratio16 = sum_green_f64(&out16) / 40.0;
                        assert!(
                            (ratio16 - 1.0).abs() <= 2.0_f64.powi(-10),
                            "T-BLM1 f16 (L={levels}, {label}): ratio={ratio16:.7}"
                        );
                    }
                }
            }
        }
        let (n, center_rgb) = (n6, center6_rgb);

        // Non-power-of-two 1080p (`1920 x 1080`, `240 x 135` odd mip at L=3):
        let mut hd_rgb = vec![[0.0_f32; 3]; 1920 * 1080];
        hd_rgb[540 * 1920 + 960] = [16.0, 16.0, 16.0];
        let w6 = resolve_psf_weights(pow, 1080, 6).unwrap();
        let out_1080p = bloom_pyramid_f32(&hd_rgb, [1920, 1080], &w6, BloomControl::None);
        let ratio_1080p = sum_green_f64(&out_1080p) / 16.0;
        assert!(
            (ratio_1080p - 1.0).abs() <= 1.0e-6,
            "1920x1080 odd-mip energy conservation failed: ratio={ratio_1080p:.9}"
        );

        // 2. Paired Failing Control 1: unnormalised additive chain (weight 1 per level, L = 6) gains 6.00x.
        let ctrl_add = bloom_pyramid_f32(&center_rgb, [n, n], &w6, BloomControl::UnnormalisedAdditive);
        let ratio_add = sum_green_f64(&ctrl_add) / 40.0;
        assert!(
            (ratio_add - 6.0).abs() <= 1.0e-5,
            "Control 1 (additive weight 1, L=6) must gain 6.00x, got {ratio_add:.6}"
        );

        // 3. Emitter 3 px from all 4 borders on `256 x 256` (`L = 6` uniform weights): zero-outside
        //    loses energy off-pane (`sum <= input`), whereas Control 3 (`ClampToEdge`) gains ~1.061x.
        let b_side = 256u32;
        let w6_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
        for (bx, by) in [(3u32, 128u32), (b_side - 4, 128), (128, 3), (128, b_side - 4)] {
            let mut border_img = vec![[0.0_f32; 3]; (b_side * b_side) as usize];
            border_img[(by * b_side + bx) as usize] = [1.0, 1.0, 1.0];
            let zero_out = bloom_pyramid_f32(&border_img, [b_side, b_side], &w6_uni, BloomControl::None);
            let r_zero = sum_green_f64(&zero_out);
            assert!(
                (0.40..0.90).contains(&r_zero),
                "emitter at ({bx}, {by}) 3 px from border must have sum <= input (< 0.90), got {r_zero:.6}"
            );
        }
        // Control 3 (`ClampToEdge` at `(3, 512)` on `1024 x 1024`, exact match to `bloom_filters.py` line 336):
        let mut near_1024 = vec![[0.0_f32; 3]; (n * n) as usize];
        near_1024[(512 * n + 3) as usize] = [1.0, 1.0, 1.0];
        let clamped_out = bloom_pyramid_f32(&near_1024, [n, n], &w6_uni, BloomControl::ClampToEdge);
        let r_clamp = sum_green_f64(&clamped_out);
        assert!(
            r_clamp >= 1.05 && (r_clamp - 1.060_85).abs() < 0.005,
            "Control 3 (ClampToEdge 3 px from border) must gain ~1.061x (>= 1.05), got {r_clamp:.6}"
        );

        // 4. Paired Failing Control 4 (`KarisFirstLevel` on a single pixel of flux 40): loses ~36.6 %.
        let karis_out = bloom_pyramid_f32(&center_rgb, [n, n], &w6_uni, BloomControl::KarisFirstLevel);
        let r_karis = sum_green_f64(&karis_out) / 40.0;
        assert!(
            (0.62..=0.65).contains(&r_karis),
            "Control 4 (Karis first level, flux 40) must drop to ~0.634 (37% loss), got {r_karis:.6}"
        );

        // 5. Sub-pixel flux invariance (`64` steps along 2 px diagonal, exact coverage, flux 40) vs
        //    Paired Failing Control 5 (`HardThreshold1`, `threshold = 1.0` -> `5.3 %` and `15.0 %`).
        //    Evaluate on `256 x 256` with `Gaussian (sigma = 6 px)` (compact levels 2 & 3 support, so
        //    zero tail leaks off `256 x 256` during the 2 px pan) and `Uniform 1/6` for the threshold control.
        let pan_size = [256u32, 256u32];
        let w_gauss = resolve_psf_weights(gauss, 1080, 6).unwrap();
        for (side, expected_thr_lo, expected_thr_hi) in [(1.0_f64, 0.045, 0.065), (2.5_f64, 0.13, 0.165)] {
            let mut totals_linear = Vec::with_capacity(64);
            let mut totals_thr = Vec::with_capacity(64);
            for s in 0..64 {
                let t = 2.0 * (f64::from(s) / 64.0);
                let im = exact_emitter_image(pan_size, 128.3 + t, 128.3 + 0.6 * t + 0.123, side, 40.0);
                let b_lin = bloom_pyramid_f32(&im, pan_size, &w_gauss, BloomControl::None);
                totals_linear.push(sum_green_f64(&b_lin));
                let b_thr = bloom_pyramid_f32(&im, pan_size, &w6_uni, BloomControl::HardThreshold1);
                totals_thr.push(sum_green_f64(&b_thr));
            }
            let pp = |vals: &[f64]| -> f64 {
                let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
                (hi - lo) / mean
            };
            let lin_pp = pp(&totals_linear);
            let thr_pp = pp(&totals_thr);
            println!(
                "T-BLM1 sub-pixel pan (side={side}): linear p-p={lin_pp:.3e}, thr=1.0 p-p={:.2}%",
                100.0 * thr_pp
            );
            assert!(
                lin_pp <= 1.0e-6,
                "unthresholded sub-pixel pan at side={side} must vary <= 1e-6, got {lin_pp:.3e}"
            );
            assert!(
                (expected_thr_lo..=expected_thr_hi).contains(&thr_pp),
                "Control 5 (hard threshold=1.0, side={side}) must vary {:.1}..{:.1}%, got {:.2}%",
                expected_thr_lo * 100.0,
                expected_thr_hi * 100.0,
                thr_pp * 100.0
            );
        }
    }

    #[test]
    fn t_blm2_f16_pyramid_matches_f32_reference_within_two_to_minus_ten_per_pixel() {
        let bound_rel = 2.0_f32.powi(-10); // 9.765625e-4
        for (size, levels, psf) in [
            ([256u32, 256u32], 4usize, BloomPsf::gaussian_px(6.0, 1080).unwrap()),
            ([256, 256], 6, BloomPsf::DEFAULT_POWER_LAW),
            ([320, 180], 6, BloomPsf::DEFAULT_POWER_LAW),
            ([256, 256], 7, BloomPsf::gaussian_px(8.0, 1080).unwrap()),
        ] {
            let (w, h) = (size[0] as usize, size[1] as usize);
            let mut img = vec![[0.0_f32; 3]; w * h];
            let (cx, cy) = (w / 2, h / 2);
            for dy in 0..4 {
                for dx in 0..4 {
                    img[(cy + dy) * w + (cx + dx)] = [64.0, 32.0, 16.0];
                }
            }
            img[(cy - 20) * w + (cx - 24)] = [24.0, 48.0, 12.0];

            let weights = resolve_psf_weights(psf, 1080, levels).unwrap();
            let ref32 = bloom_pyramid_f32(&img, size, &weights, BloomControl::None);
            let got16 = bloom_pyramid_f16(&img, size, &weights, BloomControl::None, false);
            let mut worst_rel = 0.0_f32;
            let mut worst_abs_tail = 0.0_f32;
            for (r, g) in ref32.iter().zip(got16.iter()) {
                for (&rc, &gc) in r.iter().zip(g.iter()) {
                    let diff = (gc - rc).abs();
                    if rc >= 1.0e-3 {
                        worst_rel = worst_rel.max(diff / rc);
                    } else {
                        worst_abs_tail = worst_abs_tail.max(diff);
                    }
                }
            }
            println!(
                "T-BLM2 ({size:?}, L={levels}): worst_rel={worst_rel:.5e} (<= {bound_rel:.5e}), tail_abs={worst_abs_tail:.5e}"
            );
            assert!(
                worst_rel <= bound_rel,
                "T-BLM2 ({size:?}, L={levels}): worst_rel={worst_rel:.5e} > {bound_rel:.5e}"
            );
            assert!(worst_abs_tail <= 2.0e-5, "T-BLM2 ({size:?}, L={levels}): tail abs={worst_abs_tail:.5e}");

            // Paired failing control: naive 2x2 box downsample (`bloom_box_pyramid_f32`) diverges > 10 %.
            let wrong_box = bloom_box_pyramid_f32(&img, size, &weights);
            let box_worst_rel = ref32
                .iter()
                .zip(wrong_box.iter())
                .filter(|(r, _)| r[0] >= 1.0e-2)
                .map(|(r, b)| (b[0] - r[0]).abs() / r[0])
                .fold(0.0_f32, f32::max);
            assert!(
                box_worst_rel > 0.10,
                "T-BLM2 box-downsample control must diverge > 10 %, got {box_worst_rel:.4}"
            );
        }
    }

    #[test]
    fn t_blm3_nnls_psf_fit_encircled_radii_validation_cache_and_uniform_control() {
        // 1. Validation & named error refusals:
        assert_eq!(BloomPsf::uniform(3), Err(BloomError::InvalidLevels(3)));
        assert_eq!(BloomPsf::uniform(8), Err(BloomError::InvalidLevels(8)));
        assert_eq!(BloomPsf::gaussian_px(0.0, 1080), Err(BloomError::InvalidPsfRadius));
        assert_eq!(BloomPsf::gaussian_px(-2.0, 1080), Err(BloomError::InvalidPsfRadius));
        assert_eq!(BloomPsf::gaussian_px(f32::NAN, 1080), Err(BloomError::InvalidPsfRadius));
        assert_eq!(BloomPsf::gaussian_px(6.0, 0), Err(BloomError::InvalidPaneHeight(0)));
        assert_eq!(BloomPsf::power_law_px(3.0, 3.0, 1080), Err(BloomError::InvalidPsfRadius));
        assert_eq!(BloomPsf::explicit(&[0.5, 0.5, 0.0, -0.1]), Err(BloomError::InvalidExplicitWeights));
        assert_eq!(BloomPsf::explicit(&[0.0, 0.0, 0.0, 0.0]), Err(BloomError::InvalidExplicitWeights));
        let exp4 = BloomPsf::explicit(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(resolve_psf_weights(exp4, 1080, 6), Err(BloomError::InvalidExplicitWeights));

        // 2. Cache hit verification for `(psf, pane_height, levels)`:
        let unique_psf = BloomPsf::gaussian_px(6.123_45, 1080).unwrap();
        let (w_first, hit_first) = resolve_psf_weights_cached(unique_psf, 997, 6).unwrap();
        let (w_second, hit_second) = resolve_psf_weights_cached(unique_psf, 997, 6).unwrap();
        assert!(!hit_first, "first lookup for fresh (psf, height=997, L=6) must compute NNLS");
        assert!(hit_second, "second lookup must hit cache");
        assert_eq!(w_first, w_second);

        // 3. `Gaussian (sigma = 6 px)` and `PowerLaw (r0 = 3 px, cut = 64 px)` R50 and R90 <= 15 %:
        let side = 512u32;
        let centre = [256u32, 256u32];
        let mut impulse = vec![[0.0_f32; 3]; (side * side) as usize];
        impulse[(centre[1] * side + centre[0]) as usize] = [64.0, 64.0, 64.0];

        let gauss6 = BloomPsf::gaussian_px(6.0, 1080).unwrap();
        let pow3 = BloomPsf::power_law_px(3.0, 64.0, 1080).unwrap();

        for (name, psf) in [("gaussian_sigma_6", gauss6), ("power_law_r0_3", pow3)] {
            let weights = resolve_psf_weights(psf, 1080, 6).unwrap();
            assert!(weights.iter().all(|&w| w >= 0.0));
            let w_sum: f64 = weights.iter().map(|&w| f64::from(w)).sum();
            assert!((w_sum - 1.0).abs() <= 1.0e-7, "{name}: sum={w_sum}");

            let target = target_encircled_energy(psf, 1080).unwrap();
            assert_eq!(target.len(), 64);
            let bloom_img = bloom_pyramid_f32(&impulse, [side, side], &weights, BloomControl::None);
            let realised = image_encircled_energy_profile(&bloom_img, [side, side], centre, 64);

            let r50_t = encircled_energy_radius(&target, 0.5);
            let r50_g = encircled_energy_radius(&realised, 0.5);
            let r90_t = encircled_energy_radius(&target, 0.9);
            let r90_g = encircled_energy_radius(&realised, 0.9);
            let err50 = (r50_g - r50_t).abs() / r50_t;
            let err90 = (r90_g - r90_t).abs() / r90_t;
            println!(
                "T-BLM3 {name}: weights={weights:.3?} | R50 target={r50_t:.2} got={r50_g:.2} ({:.1}%) | \
                 R90 target={r90_t:.2} got={r90_g:.2} ({:.1}%)",
                100.0 * err50,
                100.0 * err90
            );
            assert!(err50 <= 0.15, "{name} R50 error {:.2}% > 15%", 100.0 * err50);
            assert!(err90 <= 0.15, "{name} R90 error {:.2}% > 15%", 100.0 * err90);
        }

        // 4. Paired Failing Control 2 (`BloomPsf::uniform(6)`): R90 ~ 43.45 px (>> 12.89 and 20.90 px).
        let w_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
        let uni_img = bloom_pyramid_f32(&impulse, [side, side], &w_uni, BloomControl::None);
        let uni_prof = image_encircled_energy_profile(&uni_img, [side, side], centre, 64);
        let r90_uni = encircled_energy_radius(&uni_prof, 0.9);
        let gauss_r90 = encircled_energy_radius(&target_encircled_energy(gauss6, 1080).unwrap(), 0.9);
        let pow_r90 = encircled_energy_radius(&target_encircled_energy(pow3, 1080).unwrap(), 0.9);
        assert!(
            (40.0..=46.0).contains(&r90_uni)
                && (r90_uni - gauss_r90).abs() / gauss_r90 > 2.0
                && (r90_uni - pow_r90).abs() / pow_r90 > 1.0,
            "Control 2 (uniform weights 1/6) must give R90 ~ 43.5 px (> 200% off Gaussian, > 100% off PowerLaw), got {r90_uni:.2} px"
        );
    }

    #[test]
    fn t_blm4_strength_zero_equals_forced_hdr_route_bit_for_bit_on_cpu_twin() {
        let mut seed = 0x5211_9004_D1CE_CAFE_u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 40) as f32) / ((1u64 << 24) as f32)
        };

        let zero_with_gauss = HdrPost {
            bloom_strength: 0.0,
            bloom_psf: BloomPsf::gaussian_px(6.0, 1080).unwrap(),
            bloom_levels: 7,
            ..HdrPost::FORCED_IDENTITY
        };
        for _ in 0..4_000 {
            let samples: [[f32; 3]; 4] =
                std::array::from_fn(|_| [next_f32() * 12.0, next_f32() * 12.0, next_f32() * 12.0]);
            let loud_bloom = [next_f32() * 500.0, next_f32() * 500.0, next_f32() * 500.0];
            let forced_ref = final_pass_msaa(&samples, [0.0; 3], &HdrPost::FORCED_IDENTITY);
            let got = final_pass_msaa(&samples, loud_bloom, &zero_with_gauss);
            assert_eq!(got, forced_ref, "strength = 0.0 must be bit-identical to FORCED_IDENTITY");
        }

        // Paired failing control: `bloom_strength = 0.03` with `bloom = [10.0; 3]` over `[0.05; 3]`
        // lifts the dark side by >= 3 sRGB codes (`bloom-and-post.md` §3.3).
        let dark = [[0.05_f32; 3]; 4];
        let base = final_pass_msaa(&dark, [10.0; 3], &HdrPost::FORCED_IDENTITY);
        let active =
            final_pass_msaa(&dark, [10.0; 3], &HdrPost { bloom_strength: 0.03, ..HdrPost::FORCED_IDENTITY });
        assert!(active[1] >= base[1] + 3, "active bloom=0.03 must lift dark veil: {base:?} -> {active:?}");
    }

    #[test]
    fn t_blm6_dualk_and_high_wgsl_naga_and_cpu_parity_and_energy() {
        // 1. WGSL validation and constant sync for dual Kawase + binomial-5 prefilter:
        assert_eq!(validate_wgsl(BLOOM_WGSL), Ok(()));
        let broken_dk = BLOOM_WGSL.replacen("fs_bloom_dualk_down", "fs_bloom_dualk_down_x", 1);
        assert!(validate_wgsl(&broken_dk).is_ok()); // entry-point rename still parses cleanly
        let broken_call = BLOOM_WGSL.replacen("bloom_f16_rne3(", "missing_bloom_f16_rne3(", 1);
        assert!(validate_wgsl(&broken_call).is_err());
        for sym in ["fs_bloom_binom5_h", "fs_bloom_binom5_v", "fs_bloom_dualk_down", "fs_bloom_dualk_up"] {
            assert!(BLOOM_WGSL.contains(sym), "bloom.wgsl missing `{sym}`");
        }
        assert!(include_str!("hdr.wgsl").contains("hdr_bloom_dualk_up"));
        assert!(include_str!("hdr.wgsl").contains("1.0 / 12.0"));

        // 2. 0-ULP equivalence between `dualk_upsample_pixel_f32` and direct continuous `(u, v)`
        //    8-tap dual Kawase formula across an asymmetric `19 x 15` RGB field:
        let size = [19u32, 15u32];
        let src_img: Vec<[f32; 3]> = (0..(19 * 15))
            .map(|i| {
                [
                    ((i * 17 + 3) % 97) as f32 * 0.125,
                    ((i * 31 + 7) % 89) as f32 * 0.0625,
                    ((i * 43 + 11) % 83) as f32 * 0.25,
                ]
            })
            .collect();
        let bilinear_naive = |im: &[[f32; 3]], dims: [u32; 2], u: f32, v: f32| -> [f32; 3] {
            let x = u - 0.5;
            let y = v - 0.5;
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let fx = x - (x0 as f32);
            let fy = y - (y0 as f32);
            let c00 = load_rgb_f32(im, dims, x0, y0, false, 0.0);
            let c10 = load_rgb_f32(im, dims, x0 + 1, y0, false, 0.0);
            let c01 = load_rgb_f32(im, dims, x0, y0 + 1, false, 0.0);
            let c11 = load_rgb_f32(im, dims, x0 + 1, y0 + 1, false, 0.0);
            std::array::from_fn(|c| {
                c00[c] * ((1.0 - fx) * (1.0 - fy))
                    + c10[c] * (fx * (1.0 - fy))
                    + c01[c] * ((1.0 - fx) * fy)
                    + c11[c] * (fx * fy)
            })
        };
        for yd in 0..30 {
            for xd in 0..38 {
                let (u, v) = ((xd as f32 + 0.5) * 0.5, (yd as f32 + 0.5) * 0.5);
                let s = |dx: f32, dy: f32| bilinear_naive(&src_img, size, u + dx, v + dy);
                let ax = add3(add3(s(-1.0, 0.0), s(1.0, 0.0)), add3(s(0.0, -1.0), s(0.0, 1.0)));
                let dg = add3(add3(s(-0.5, -0.5), s(0.5, -0.5)), add3(s(-0.5, 0.5), s(0.5, 0.5)));
                let ref_dk = scale3(add3(ax, scale3(dg, 2.0)), 1.0 / 12.0);
                assert_eq!(dualk_upsample_pixel_f32(&src_img, size, [xd, yd], false), ref_dk);
            }
        }

        // 3. `Low` tier (`DualKawase`, L=4): interior energy (`f64`, `f32`, `f16`), `f16` vs `f32`
        //    parity `<= 2^-10`, 3 px border non-gain, and failing controls:
        let bound_rel = 2.0_f64.powi(-10);
        let side4 = 256u32;
        let mut imp4_f64 = vec![0.0_f64; (side4 * side4) as usize];
        imp4_f64[(128 * side4 + 128) as usize] = 40.0;
        let mut imp4_rgb = vec![[0.0_f32; 3]; (side4 * side4) as usize];
        imp4_rgb[(128 * side4 + 128) as usize] = [40.0, 32.0, 24.0];

        let w4 = resolve_psf_weights(BloomPsf::DEFAULT_POWER_LAW, 1080, 4).unwrap();
        let w4_f64: Vec<f64> = {
            let s: f64 = w4.iter().map(|&v| f64::from(v)).sum();
            w4.iter().map(|&v| f64::from(v) / s).collect()
        };
        let dk_f64 = bloom_pyramid_with_filter_f64(
            &imp4_f64,
            [side4, side4],
            &w4_f64,
            BloomFilter::DualKawase,
            false,
            BloomControl::None,
        );
        let r_dk64 = dk_f64.iter().sum::<f64>() / 40.0;
        assert!((r_dk64 - 1.0).abs() <= 1.0e-9, "Low DualKawase f64 energy: {r_dk64}");

        let dk_f32 = bloom_pyramid_with_filter_f32(
            &imp4_rgb,
            [side4, side4],
            &w4,
            BloomFilter::DualKawase,
            false,
            BloomControl::None,
        );
        let r_dk32 = sum_green_f64(&dk_f32) / 32.0;
        assert!((r_dk32 - 1.0).abs() <= 1.0e-6, "Low DualKawase f32 energy: {r_dk32}");

        let dk_f16 = bloom_pyramid_with_filter_f16(
            &imp4_rgb,
            [side4, side4],
            &w4,
            BloomFilter::DualKawase,
            false,
            BloomControl::None,
            false,
        );
        let r_dk16 = sum_green_f64(&dk_f16) / 32.0;
        assert!((r_dk16 - 1.0).abs() <= bound_rel, "Low DualKawase f16 energy: {r_dk16}");
        for (r, g) in dk_f32.iter().zip(dk_f16.iter()) {
            for c in 0..3 {
                let d = f64::from((g[c] - r[c]).abs());
                if r[c] >= 1.0e-3 {
                    assert!(d / f64::from(r[c]) <= bound_rel, "Low parity err {}", d / f64::from(r[c]));
                }
            }
        }

        // Low border non-gain vs ClampToEdge (>= 1.05x) & UnnormalisedAdditive (4.00x) controls:
        let w4_uni = resolve_psf_weights(BloomPsf::uniform(4).unwrap(), 1080, 4).unwrap();
        let mut border4 = vec![[0.0_f32; 3]; (side4 * side4) as usize];
        border4[(128 * side4) as usize] = [1.0, 1.0, 1.0];
        let dk_border_zero = bloom_pyramid_with_filter_f32(
            &border4,
            [side4, side4],
            &w4_uni,
            BloomFilter::DualKawase,
            false,
            BloomControl::None,
        );
        assert!(sum_green_f64(&dk_border_zero) < 0.75);
        let dk_border_clamp = bloom_pyramid_with_filter_f32(
            &border4,
            [side4, side4],
            &w4_uni,
            BloomFilter::DualKawase,
            false,
            BloomControl::ClampToEdge,
        );
        assert!(
            sum_green_f64(&dk_border_clamp) > 1.0,
            "DualKawase ClampToEdge border control must exceed input (> 1.0), got {}",
            sum_green_f64(&dk_border_clamp)
        );
        let dk_add = bloom_pyramid_with_filter_f32(
            &imp4_rgb,
            [side4, side4],
            &w4_uni,
            BloomFilter::DualKawase,
            false,
            BloomControl::UnnormalisedAdditive,
        );
        assert!((sum_green_f64(&dk_add) / 32.0 - 4.0).abs() <= 1.0e-4);

        // 4. `High` tier (`binomial5 + Cod13`, L=7): interior energy on `2048^2` (`f64` & `f32`)
        //    and `f16` parity + border non-gain on `256^2` + unprefiltered impulse-peak control:
        let side7 = 2048u32;
        let mut imp7_f64 = vec![0.0_f64; (side7 * side7) as usize];
        imp7_f64[(1024 * side7 + 1024) as usize] = 40.0;
        let mut imp7_rgb = vec![[0.0_f32; 3]; (side7 * side7) as usize];
        imp7_rgb[(1024 * side7 + 1024) as usize] = [40.0, 32.0, 24.0];
        let w7 = resolve_psf_weights(BloomPsf::DEFAULT_POWER_LAW, 1080, 7).unwrap();
        let w7_f64: Vec<f64> = {
            let s: f64 = w7.iter().map(|&v| f64::from(v)).sum();
            w7.iter().map(|&v| f64::from(v) / s).collect()
        };
        let hi_f64 = bloom_pyramid_with_filter_f64(
            &imp7_f64,
            [side7, side7],
            &w7_f64,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        );
        let r_hi64 = hi_f64.iter().sum::<f64>() / 40.0;
        assert!((r_hi64 - 1.0).abs() <= 1.0e-9, "High f64 energy: {r_hi64}");
        let hi_f32 = bloom_pyramid_with_filter_f32(
            &imp7_rgb,
            [side7, side7],
            &w7,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        );
        let r_hi32 = sum_green_f64(&hi_f32) / 32.0;
        assert!((r_hi32 - 1.0).abs() <= 1.0e-6, "High f32 energy: {r_hi32}");

        // Compact L=7 `256 x 256` `f16` vs `f32` parity + prefiltered vs unprefiltered peak control:
        let hi_small_f32 = bloom_pyramid_with_filter_f32(
            &imp4_rgb,
            [side4, side4],
            &w7,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        );
        let hi_small_f16 = bloom_pyramid_with_filter_f16(
            &imp4_rgb,
            [side4, side4],
            &w7,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
            false,
        );
        for (r, g) in hi_small_f32.iter().zip(hi_small_f16.iter()) {
            for c in 0..3 {
                let d = f64::from((g[c] - r[c]).abs());
                if r[c] >= 1.0e-3 {
                    assert!(d / f64::from(r[c]) <= bound_rel, "High parity err {}", d / f64::from(r[c]));
                }
            }
        }
        let no_pre_f32 = bloom_pyramid_with_filter_f32(
            &imp4_rgb,
            [side4, side4],
            &w7,
            BloomFilter::Cod13,
            false,
            BloomControl::None,
        );
        let c_idx = (128 * side4 + 128) as usize;
        let peak_rel_diff = (no_pre_f32[c_idx][0] - hi_small_f32[c_idx][0]).abs() / hi_small_f32[c_idx][0];
        assert!(peak_rel_diff > 0.10, "prefilter control peak diff {peak_rel_diff:.3} must exceed 10%");

        // High 3 px border non-gain vs ClampToEdge (>= 1.05x) control (`L=6` uniform):
        let w6_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
        let mut border_hi = vec![[0.0_f32; 3]; (side4 * side4) as usize];
        border_hi[(128 * side4 + 3) as usize] = [1.0, 1.0, 1.0];
        let hi_border_zero = bloom_pyramid_with_filter_f32(
            &border_hi,
            [side4, side4],
            &w6_uni,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        );
        assert!(sum_green_f64(&hi_border_zero) < 0.90);
        let hi_border_clamp = bloom_pyramid_with_filter_f32(
            &border_hi,
            [side4, side4],
            &w6_uni,
            BloomFilter::Cod13,
            true,
            BloomControl::ClampToEdge,
        );
        assert!(
            sum_green_f64(&hi_border_clamp) >= 1.05,
            "High ClampToEdge 3 px control must gain >= 1.05, got {}",
            sum_green_f64(&hi_border_clamp)
        );
    }

    #[test]
    fn t_blm6d_swim_standard_and_high_within_caps_and_box_control() {
        let size = [256u32, 256u32];
        let w6_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
        let w7_pow = resolve_psf_weights(BloomPsf::DEFAULT_POWER_LAW, 1080, 7).unwrap();

        let swim_std = bloom_swim_f32(size, &w6_uni, BloomFilter::Cod13, false, BloomControl::None);
        let swim_high_6 = bloom_swim_f32(size, &w6_uni, BloomFilter::Cod13, true, BloomControl::None);
        let swim_high_7 = bloom_swim_f32(size, &w7_pow, BloomFilter::Cod13, true, BloomControl::None);
        let swim_box = bloom_box_swim_f32(size, &w6_uni);

        println!(
            "T-BLM6d swim CPU: std_6={:.2}%, high_6={:.2}%, high_7_pow={:.2}%, box_6={:.2}%",
            swim_std * 100.0,
            swim_high_6 * 100.0,
            swim_high_7 * 100.0,
            swim_box * 100.0
        );
        assert!(swim_std <= 0.06, "standard swim {:.4} > 6.0%", swim_std * 100.0);
        assert!(swim_high_6 <= 0.045, "high (6-lvl uniform) swim {:.4} > 4.5%", swim_high_6 * 100.0);
        assert!(swim_high_7 <= 0.045, "high (7-lvl power-law) swim {:.4} > 4.5%", swim_high_7 * 100.0);
        assert!(swim_box >= 0.40, "2x2 box swim control {:.4} < 40%", swim_box * 100.0);

        let b_std = pyramid_with_prefilter_byte_size([1920, 1080], 6, false);
        let b_high = pyramid_with_prefilter_byte_size([1920, 1080], 7, true);
        assert_eq!(b_std, pyramid_byte_size([1920, 1080], 6));
        assert_eq!(b_high - pyramid_byte_size([1920, 1080], 7), 2 * 8 * 1920 * 1080);
    }

    #[test]
    fn bloom_interior_bilinear_matches_exact_cod13_and_tent9_and_validates_in_naga() {
        for (label, src) in [("bloom.wgsl", BLOOM_WGSL), ("hdr.wgsl", crate::hdr::shader_source())] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label} parse failed:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} core WebGPU Naga validate failed: {e:?}"));
        }

        let bilerp_texel = |img: &[[f32; 3]], [w, h]: [u32; 2], u_px: f32, v_px: f32| -> [f32; 3] {
            let sx = (u_px - 0.5).clamp(0.0, (w - 1) as f32);
            let sy = (v_px - 0.5).clamp(0.0, (h - 1) as f32);
            let x0 = (sx.floor() as usize).min(w as usize - 1);
            let y0 = (sy.floor() as usize).min(h as usize - 1);
            let x1 = (x0 + 1).min(w as usize - 1);
            let y1 = (y0 + 1).min(h as usize - 1);
            let fx = sx - (x0 as f32);
            let fy = sy - (y0 as f32);
            let c00 = img[y0 * (w as usize) + x0];
            let c10 = img[y0 * (w as usize) + x1];
            let c01 = img[y1 * (w as usize) + x0];
            let c11 = img[y1 * (w as usize) + x1];
            [0, 1, 2].map(|ch| {
                let top = c00[ch] * (1.0 - fx) + c10[ch] * fx;
                let bot = c01[ch] * (1.0 - fx) + c11[ch] * fx;
                (top * (1.0 - fy) + bot * fy).max(0.0)
            })
        };

        for [sw, sh] in [[32u32, 24], [33, 25]] {
            let src: Vec<[f32; 3]> = (0..(sw * sh))
                .map(|idx| {
                    let x = (idx % sw) as f32;
                    let y = (idx / sw) as f32;
                    [
                        0.1 + x * 0.03 + y * 0.02 + if idx == 400 { 40.0 } else { 0.0 },
                        0.2 + ((x * 0.37).sin().abs()) * 2.5,
                        0.05 + y * 0.04,
                    ]
                })
                .collect();
            let dst_size = [sw.div_ceil(2), sh.div_ceil(2)];
            for karis in [false, true] {
                let ref_down = down_cod13_f32(&src, [sw, sh], dst_size, false, karis, 0.0);
                let mut interior_count = 0usize;
                let mut border_count = 0usize;
                for yd in 0..(dst_size[1] as i32) {
                    for xd in 0..(dst_size[0] as i32) {
                        let bx = xd * 2 - 2;
                        let by = yd * 2 - 2;
                        let interior = bx >= 0 && by >= 0 && (bx + 5) < sw as i32 && (by + 5) < sh as i32;
                        if !interior {
                            border_count += 1;
                            continue;
                        }
                        interior_count += 1;
                        let fx0 = bx as f32 + 1.0;
                        let fy0 = by as f32 + 1.0;
                        let s = |ox: f32, oy: f32| bilerp_texel(&src, [sw, sh], fx0 + ox, fy0 + oy);
                        let (a, b, c) = (s(0.0, 0.0), s(2.0, 0.0), s(4.0, 0.0));
                        let (d, e, f) = (s(0.0, 2.0), s(2.0, 2.0), s(4.0, 2.0));
                        let (g, hh, i) = (s(0.0, 4.0), s(2.0, 4.0), s(4.0, 4.0));
                        let (j, k, l, m) = (s(1.0, 1.0), s(3.0, 1.0), s(1.0, 3.0), s(3.0, 3.0));
                        let got = if karis {
                            let groups = [
                                scale3(add3(add3(j, k), add3(l, m)), 0.25),
                                scale3(add3(add3(a, b), add3(d, e)), 0.25),
                                scale3(add3(add3(b, c), add3(e, f)), 0.25),
                                scale3(add3(add3(d, e), add3(g, hh)), 0.25),
                                scale3(add3(add3(e, f), add3(hh, i)), 0.25),
                            ];
                            let base = [0.5_f32, 0.125, 0.125, 0.125, 0.125];
                            let mut sum = [0.0_f32; 3];
                            let mut w_sum = 0.0_f32;
                            for (grp, bw) in groups.into_iter().zip(base) {
                                let w = bw / (1.0 + luminance(grp));
                                sum = add3(sum, scale3(grp, w));
                                w_sum += w;
                            }
                            scale3(sum, 1.0 / w_sum.max(1.0e-20))
                        } else {
                            let corners = add3(add3(a, c), add3(g, i));
                            let edges = add3(add3(b, d), add3(f, hh));
                            let inner = add3(add3(j, k), add3(l, m));
                            add3(
                                add3(scale3(e, 0.125), scale3(corners, 0.031_25)),
                                add3(scale3(edges, 0.0625), scale3(inner, 0.125)),
                            )
                        };
                        let want = ref_down[(yd as usize) * (dst_size[0] as usize) + (xd as usize)];
                        for ch in 0..3 {
                            assert!(
                                (got[ch] - want[ch]).abs() <= 1.0e-5,
                                "down [{sw}x{sh}] karis={karis} ({xd},{yd}) ch={ch}: got={} want={}",
                                got[ch],
                                want[ch]
                            );
                        }
                    }
                }
                assert!(interior_count > 0 && border_count > 0);
            }

            // Upsample tent 9-tap interior equivalence (`fs_bloom_up` & `hdr_bloom_tent_up`).
            let half_size = dst_size;
            let half_src = down_cod13_f32(&src, [sw, sh], half_size, false, false, 0.0);
            let mut up_interior = 0usize;
            let mut up_border = 0usize;
            for yd in 0..(sh as i32) {
                for xd in 0..(sw as i32) {
                    let half_x = xd / 2;
                    let half_y = yd / 2;
                    let odd_x = (xd - half_x * 2) != 0;
                    let odd_y = (yd - half_y * 2) != 0;
                    let bx = half_x - if odd_x { 1 } else { 2 };
                    let by = half_y - if odd_y { 1 } else { 2 };
                    let interior = bx >= 0
                        && by >= 0
                        && (bx + 3) < half_size[0] as i32
                        && (by + 3) < half_size[1] as i32;
                    if !interior {
                        up_border += 1;
                        continue;
                    }
                    up_interior += 1;
                    let uc = (xd as f32 + 0.5) * 0.5;
                    let vc = (yd as f32 + 0.5) * 0.5;
                    let s = |dx: f32, dy: f32| bilerp_texel(&half_src, half_size, uc + dx, vc + dy);
                    let (s00, sn0, sp0) = (s(0.0, 0.0), s(-1.0, 0.0), s(1.0, 0.0));
                    let (s0n, s0p) = (s(0.0, -1.0), s(0.0, 1.0));
                    let (snn, spn, snp, spp) = (s(-1.0, -1.0), s(1.0, -1.0), s(-1.0, 1.0), s(1.0, 1.0));
                    let got = scale3(
                        add3(
                            add3(scale3(s00, 4.0), scale3(add3(add3(sn0, sp0), add3(s0n, s0p)), 2.0)),
                            add3(add3(snn, spn), add3(snp, spp)),
                        ),
                        1.0 / 16.0,
                    );
                    let want = tent_upsample_pixel_f32(&half_src, half_size, [xd, yd], false);
                    for ch in 0..3 {
                        assert!(
                            (got[ch] - want[ch]).abs() <= 1.0e-5,
                            "up [{sw}x{sh}] ({xd},{yd}) ch={ch}: got={} want={}",
                            got[ch],
                            want[ch]
                        );
                    }
                }
            }
            assert!(up_interior > 0 && up_border > 0);
        }
    }
}
