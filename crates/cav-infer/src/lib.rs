//! Cavendish inference: what a measurement says about the world, and how well it can be known.
//!
//! ## What this crate is for
//! The non-learned side of Gradar (`docs/slices/S11.md` §2, `plan/ML-AND-API.md`,
//! `docs/research/gradar-inference.md`). For a scene of a few bodies in additive Gaussian noise the
//! likelihood is known in closed form: a Gaussian around the forward model. This crate holds
//! - the **likelihood toolkit** ([`likelihood`]): a [`likelihood::Model`] from parameters to the
//!   phases every tower reads, on the `f64` CPU path; its Jacobian (the mass column exact, the rest
//!   central differences); the Fisher matrix `JᵀΣ⁻¹J`, the Cramér–Rao bound by SVD on unit-norm
//!   columns, and Vallisneri's \|log r\| self-consistency check;
//! - the **noise covariance** ([`sigma`]): white, per-datum diagonal, or a general symmetric
//!   positive-definite matrix with its whitener, so correlated noise changes no other line;
//! - **baseline (a)** ([`baseline`]): a matched-filter template bank over straight tracks with the
//!   mass profiled out, then damped, bounded Gauss–Newton from the best template, and the per-tower
//!   χ² of the residual: the non-learned tracker that attains the bound where the bound is
//!   meaningful;
//! - the **CRB table** ([`report`]): per scene family and noise level, the bound, the baseline's
//!   RMSE, bias and coverage over many noise draws, and the ratios the exit criterion gates.
//!
//! Later tasks add the other baselines (grid inversion, the rolling σ, notch and excision) and comb
//! fingerprinting beside these.
//!
//! ## What it may depend on
//! Of the workspace: `cav-core`, `cav-sim` and `cav-data` (the scene, its read, and the dataset
//! windows the benchmark sets use), and nothing else. Outside it: `web-time` only (so timings in
//! [`report`] work in wasm too; the dense algebra a few-parameter Fisher matrix needs is in
//! [`linalg`]). It must not depend on the engine,
//! the renderer, the plots, the window or the GPU: the toolkit reads on the CPU in `f64`, because
//! `f32` derivatives are wrong in the third digit (`gradar-inference.md` §3.2).
//!
//! ## Frames and units
//! SI throughout; the world's frame is x east, y north, z up; phases and noise are radians; times
//! are seconds on the scene's clock; angles of an oscillator's orbit are degrees (as the scene's
//! are). A parameter's unit is in its [`likelihood::Parameter`].

#![warn(missing_docs)]

pub mod baseline;
pub mod likelihood;
pub mod linalg;
pub mod report;
pub mod sigma;
pub mod stats;

/// The most parameters a Fisher matrix may have (X8 of `docs/slices/S11.md` §3.1).
pub const MAX_PARAMETERS: usize = 64;

/// The most templates a matched-filter bank may hold (X8): 10⁶. Each is a stored phase vector, so
/// the bound is also a memory bound, and a bank past it is refused before anything is reserved.
pub const MAX_BANK_TEMPLATES: usize = 1_000_000;

/// Why the toolkit refused or could not finish.
#[derive(Clone, Debug, PartialEq)]
pub enum InferError {
    /// The scene's read refused (too many shots, an invalid scene).
    Read(String),
    /// A parameter vector the family cannot use (wrong length, a mass at or below zero, a speed of
    /// zero, a value that is not finite).
    BadParameters(String),
    /// A covariance that is not symmetric positive definite.
    NotPositiveDefinite {
        /// What was wrong with it.
        detail: String,
    },
    /// A size past its bound.
    TooMany {
        /// What there are too many of.
        what: &'static str,
        /// How many were asked for.
        got: usize,
        /// The bound.
        max: usize,
    },
    /// Two things that must agree in length or shape do not.
    Mismatch(String),
}

impl std::fmt::Display for InferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read(s) => write!(f, "the scene could not be read: {s}"),
            Self::BadParameters(s) => write!(f, "bad parameters: {s}"),
            Self::NotPositiveDefinite { detail } => {
                write!(f, "the covariance is not positive definite ({detail})")
            }
            Self::TooMany { what, got, max } => write!(f, "{got} {what} is more than the {max} allowed"),
            Self::Mismatch(s) => write!(f, "mismatch: {s}"),
        }
    }
}

impl std::error::Error for InferError {}

/// A standard-normal draw keyed by `(seed, stream, index)`: Box–Muller on two of
/// [`cav_core::cadence::unit`]'s numbers. There is no generator state, so a Monte-Carlo study's
/// draw `k` is the same whichever thread makes it and in whatever order (the rule of
/// `docs/slices/S11.md` §2, "Noise").
#[must_use]
pub fn normal(seed: u64, stream: u64, index: u64) -> f64 {
    let u1 = 1.0 - cav_core::cadence::unit(seed, stream, 0, 2 * index);
    let u2 = cav_core::cadence::unit(seed, stream, 0, 2 * index + 1);
    (-2.0 * u1.ln()).sqrt() * cav_core::trig::cos_turns(u2)
}
