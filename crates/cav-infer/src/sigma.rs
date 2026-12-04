//! The noise covariance Σ of a data vector, and the whitening that turns it into the identity.
//!
//! The data vector is every taken shot of every tower, tower after tower, in the order of the
//! model's phases ([`crate::likelihood::Model::phase`]). Σ is its covariance in rad². Everything the
//! toolkit does with Σ goes through [`Sigma::whiten`]: with `Σ = L·Lᵀ`, `whiten(v) = L⁻¹v`, so that
//! `‖whiten(v)‖² = vᵀΣ⁻¹v`. The Fisher matrix `JᵀΣ⁻¹J` is then the Gram matrix of the whitened
//! Jacobian (Kay 1993 §4.5, p. 95), the matched filter is a dot product of whitened vectors, and
//! Gauss–Newton is ordinary least squares on whitened residuals. A correlated Σ costs one
//! triangular solve more than a diagonal one and changes no other line.
//!
//! Three shapes, one interface:
//! - [`Sigma::white`]: every datum has the variance σ² (white phase noise, one σ for the array);
//! - [`Sigma::diagonal`]: every datum its own standard deviation (a σ per tower or per shot);
//! - [`Sigma::dense`] / [`Sigma::from_cholesky`]: a general symmetric positive-definite matrix,
//!   which is what coloured noise and noise shared between towers give (`docs/slices/S11.md` §2,
//!   "Noise"). TASK-S11-08's `NoiseSpec` builds one of these from its terms; this module does not
//!   read it, so nothing here changes when it lands.

use crate::InferError;
use crate::linalg::{Matrix, cholesky, mul_lower, solve_lower};

/// The largest dense covariance accepted, in data. A 4096² matrix of `f64` is 128 MiB.
pub const MAX_DENSE: usize = 4096;

/// The covariance of the noise on a data vector of [`Sigma::len`] values.
#[derive(Clone, Debug, PartialEq)]
pub enum Sigma {
    /// `n` independent data of one standard deviation, radians.
    White {
        /// How many data.
        n: usize,
        /// The standard deviation of each, radians.
        sigma: f64,
    },
    /// Independent data, each with its own standard deviation, radians.
    Diagonal(Vec<f64>),
    /// A general covariance, held as its lower Cholesky factor (`Σ = L·Lᵀ`, rad²).
    Dense(Matrix),
}

impl Sigma {
    /// White noise of standard deviation `sigma` radians on `n` data.
    #[must_use]
    pub fn white(n: usize, sigma: f64) -> Self {
        Self::White { n, sigma }
    }

    /// Independent noise, one standard deviation (radians) per datum.
    #[must_use]
    pub fn diagonal(sigmas: Vec<f64>) -> Self {
        Self::Diagonal(sigmas)
    }

    /// White noise with one σ per tower: `counts[d]` data of standard deviation `sigmas[d]`.
    #[must_use]
    pub fn per_tower(counts: &[usize], sigmas: &[f64]) -> Self {
        Self::Diagonal(counts.iter().zip(sigmas).flat_map(|(&n, &s)| std::iter::repeat_n(s, n)).collect())
    }

    /// A general covariance matrix (rad²), symmetric positive definite; only its lower triangle
    /// is read.
    ///
    /// # Errors
    /// [`InferError::NotPositiveDefinite`] when it is not, and [`InferError::TooMany`] past
    /// [`MAX_DENSE`] data.
    pub fn dense(covariance: &Matrix) -> Result<Self, InferError> {
        if covariance.rows > MAX_DENSE {
            return Err(InferError::TooMany {
                what: "data in a dense covariance",
                got: covariance.rows,
                max: MAX_DENSE,
            });
        }
        Ok(Self::Dense(cholesky(covariance)?))
    }

    /// A covariance from its lower Cholesky factor `L` (`Σ = L·Lᵀ`): the whitener a noise model
    /// that already has one hands over.
    ///
    /// # Errors
    /// When `L` is not square, is not lower triangular with a positive diagonal, or is past
    /// [`MAX_DENSE`].
    pub fn from_cholesky(l: Matrix) -> Result<Self, InferError> {
        if l.rows != l.cols || l.rows > MAX_DENSE {
            return Err(InferError::NotPositiveDefinite {
                detail: format!("a {}×{} factor", l.rows, l.cols),
            });
        }
        for i in 0..l.rows {
            let diag = l.get(i, i);
            if !diag.is_finite() || diag <= 0.0 || (i + 1..l.cols).any(|j| l.get(i, j) != 0.0) {
                return Err(InferError::NotPositiveDefinite { detail: format!("row {i} of the factor") });
            }
        }
        Ok(Self::Dense(l))
    }

    /// How many data the covariance is of.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::White { n, .. } => *n,
            Self::Diagonal(s) => s.len(),
            Self::Dense(l) => l.rows,
        }
    }

    /// Whether there are no data.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The variance of datum `i`, rad².
    #[must_use]
    pub fn variance(&self, i: usize) -> f64 {
        match self {
            Self::White { sigma, .. } => sigma * sigma,
            Self::Diagonal(s) => s[i] * s[i],
            Self::Dense(l) => (0..=i).map(|k| l.get(i, k) * l.get(i, k)).sum(),
        }
    }

    /// `L⁻¹·v`: the data scaled so that their noise is the identity. `‖whiten(v)‖² = vᵀΣ⁻¹v`.
    ///
    /// # Panics
    /// When `v` is not [`Self::len`] long.
    #[must_use]
    pub fn whiten(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(v.len(), self.len(), "a data vector of the covariance's length");
        match self {
            Self::White { sigma, .. } => v.iter().map(|x| x / sigma).collect(),
            Self::Diagonal(s) => v.iter().zip(s).map(|(x, s)| x / s).collect(),
            Self::Dense(l) => solve_lower(l, v),
        }
    }

    /// `L·z`: noise of covariance Σ from standard-normal `z` (to draw a correlated realisation).
    ///
    /// # Panics
    /// When `z` is not [`Self::len`] long.
    #[must_use]
    pub fn colour(&self, z: &[f64]) -> Vec<f64> {
        assert_eq!(z.len(), self.len(), "a draw of the covariance's length");
        match self {
            Self::White { sigma, .. } => z.iter().map(|x| x * sigma).collect(),
            Self::Diagonal(s) => z.iter().zip(s).map(|(x, s)| x * s).collect(),
            Self::Dense(l) => mul_lower(l, z),
        }
    }

    /// The whitened Jacobian: every column of `j` whitened.
    #[must_use]
    pub fn whiten_matrix(&self, j: &Matrix) -> Matrix {
        let columns: Vec<Vec<f64>> = (0..j.cols).map(|c| self.whiten(&j.column(c))).collect();
        Matrix::from_columns(&columns)
    }

    /// The inner product `⟨a, b⟩_Σ = aᵀΣ⁻¹b`.
    #[must_use]
    pub fn inner(&self, a: &[f64], b: &[f64]) -> f64 {
        self.whiten(a).iter().zip(self.whiten(b)).map(|(x, y)| x * y).sum()
    }

    /// `‖v‖²_Σ = vᵀΣ⁻¹v`, the χ² of a residual.
    #[must_use]
    pub fn norm_sq(&self, v: &[f64]) -> f64 {
        self.whiten(v).iter().map(|x| x * x).sum()
    }

    /// The same noise at `k` times the standard deviation (Σ → k²Σ). The control of B4 builds the
    /// wrong bound with `scaled(0.5)`.
    #[must_use]
    pub fn scaled(&self, k: f64) -> Self {
        match self {
            Self::White { n, sigma } => Self::White { n: *n, sigma: sigma * k },
            Self::Diagonal(s) => Self::Diagonal(s.iter().map(|x| x * k).collect()),
            Self::Dense(l) => Self::Dense(Matrix {
                rows: l.rows,
                cols: l.cols,
                data: l.data.iter().map(|x| x * k).collect(),
            }),
        }
    }

    /// The covariance of the same data with only the entries `keep[i]` true, in order: a
    /// sub-vector of a Gaussian vector is Gaussian with the sub-matrix of Σ, so the window of a
    /// run, or a tower dropped, takes the rows and columns it keeps.
    ///
    /// # Errors
    /// For a dense Σ, when the kept sub-matrix is not positive definite (it always is, up to
    /// rounding).
    ///
    /// # Panics
    /// When `keep` is not [`Self::len`] long.
    pub fn restricted(&self, keep: &[bool]) -> Result<Self, InferError> {
        assert_eq!(keep.len(), self.len());
        let kept: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        match self {
            Self::White { sigma, .. } => Ok(Self::White { n: kept.len(), sigma: *sigma }),
            Self::Diagonal(s) => Ok(Self::Diagonal(kept.iter().map(|&i| s[i]).collect())),
            Self::Dense(l) => {
                let mut covariance = Matrix::zeros(kept.len(), kept.len());
                for (a, &i) in kept.iter().enumerate() {
                    for (b, &j) in kept.iter().enumerate().take(a + 1) {
                        let s: f64 = (0..=j.min(i)).map(|k| l.get(i, k) * l.get(j, k)).sum();
                        covariance.set(a, b, s);
                        covariance.set(b, a, s);
                    }
                }
                Self::dense(&covariance)
            }
        }
    }
}
