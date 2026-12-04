//! The small dense linear algebra the toolkit needs: a row-major matrix, Cholesky, triangular
//! solves and a one-sided Jacobi SVD.
//!
//! Nothing here is general-purpose. The matrices are at most [`crate::MAX_PARAMETERS`] columns
//! wide (a Fisher matrix) or [`crate::sigma::MAX_DENSE`] square (a covariance), and what matters is
//! accuracy in the *small* singular values: the Fisher matrix of one tower is singular along a
//! rotation, and the SVD of the unit-norm-column Jacobian is what says by how much
//! (`docs/research/gradar-inference.md` §3.2, §8). One-sided Jacobi (Hestenes) computes every
//! singular value to high *relative* accuracy, which a normal-equations eigensolver cannot.

use crate::InferError;

/// A dense matrix of `f64`, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// The entries, row after row: `data[r * cols + c]`.
    pub data: Vec<f64>,
}

impl Matrix {
    /// A `rows × cols` matrix of zeros.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    /// The `n × n` identity.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// The matrix whose columns are the given vectors, all of one length.
    ///
    /// # Panics
    /// When the columns differ in length.
    #[must_use]
    pub fn from_columns(columns: &[Vec<f64>]) -> Self {
        let rows = columns.first().map_or(0, Vec::len);
        let mut m = Self::zeros(rows, columns.len());
        for (c, column) in columns.iter().enumerate() {
            assert_eq!(column.len(), rows, "columns of one length");
            for (r, v) in column.iter().enumerate() {
                m.data[r * m.cols + c] = *v;
            }
        }
        m
    }

    /// The entry in row `r`, column `c`.
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets the entry in row `r`, column `c`.
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }

    /// Column `c` as a vector.
    #[must_use]
    pub fn column(&self, c: usize) -> Vec<f64> {
        (0..self.rows).map(|r| self.get(r, c)).collect()
    }

    /// The matrix–vector product `A·x`.
    ///
    /// # Panics
    /// When `x` is not `cols` long.
    #[must_use]
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols);
        (0..self.rows)
            .map(|r| self.data[r * self.cols..(r + 1) * self.cols].iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// The Gram matrix `AᵀA` (`cols × cols`), symmetric.
    #[must_use]
    pub fn gram(&self) -> Self {
        let mut g = Self::zeros(self.cols, self.cols);
        for i in 0..self.cols {
            for j in i..self.cols {
                let s: f64 = (0..self.rows).map(|r| self.get(r, i) * self.get(r, j)).sum();
                g.set(i, j, s);
                g.set(j, i, s);
            }
        }
        g
    }

    /// The product `Aᵀ·y`.
    ///
    /// # Panics
    /// When `y` is not `rows` long.
    #[must_use]
    pub fn mul_t_vec(&self, y: &[f64]) -> Vec<f64> {
        assert_eq!(y.len(), self.rows);
        let mut out = vec![0.0; self.cols];
        for (r, &yr) in y.iter().enumerate().take(self.rows) {
            for (c, o) in out.iter_mut().enumerate() {
                *o += self.get(r, c) * yr;
            }
        }
        out
    }
}

/// The lower Cholesky factor `L` of a symmetric positive-definite matrix, `A = L·Lᵀ`.
///
/// Only the lower triangle of `a` is read. A pivot at or below `1e-14` of the largest diagonal
/// entry is refused: a covariance that close to singular whitens nothing.
///
/// # Errors
/// [`InferError::NotPositiveDefinite`] when `a` is not square or not positive definite.
pub fn cholesky(a: &Matrix) -> Result<Matrix, InferError> {
    if a.rows != a.cols {
        return Err(InferError::NotPositiveDefinite {
            detail: format!("{}×{} is not square", a.rows, a.cols),
        });
    }
    let n = a.rows;
    let biggest = (0..n).map(|i| a.get(i, i)).fold(0.0_f64, f64::max);
    let mut l = Matrix::zeros(n, n);
    for j in 0..n {
        let mut d = a.get(j, j);
        for k in 0..j {
            d -= l.get(j, k) * l.get(j, k);
        }
        if !d.is_finite() || d <= 1e-14 * biggest {
            return Err(InferError::NotPositiveDefinite { detail: format!("pivot {j} is {d:e}") });
        }
        let ljj = d.sqrt();
        l.set(j, j, ljj);
        for i in (j + 1)..n {
            let mut s = a.get(i, j);
            for k in 0..j {
                s -= l.get(i, k) * l.get(j, k);
            }
            l.set(i, j, s / ljj);
        }
    }
    Ok(l)
}

/// Solves `L·x = b` for lower-triangular `L`.
#[must_use]
pub fn solve_lower(l: &Matrix, b: &[f64]) -> Vec<f64> {
    let n = l.rows;
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for (k, &xk) in x.iter().enumerate().take(i) {
            s -= l.get(i, k) * xk;
        }
        x[i] = s / l.get(i, i);
    }
    x
}

/// The product `L·z` for lower-triangular `L`.
#[must_use]
pub fn mul_lower(l: &Matrix, z: &[f64]) -> Vec<f64> {
    (0..l.rows).map(|i| (0..=i).map(|k| l.get(i, k) * z[k]).sum()).collect()
}

/// The thin singular value decomposition's right side: `A = U·diag(s)·Vᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    /// The singular values, largest first.
    pub s: Vec<f64>,
    /// The right singular vectors as the columns of a `cols × cols` matrix, in the order of `s`.
    pub v: Matrix,
}

/// The SVD of `a` (rows ≥ cols not required) by one-sided Jacobi rotations.
#[must_use]
pub fn svd(a: &Matrix) -> Svd {
    let (n, p) = (a.rows, a.cols);
    let mut cols: Vec<Vec<f64>> = (0..p).map(|c| a.column(c)).collect();
    let mut v = Matrix::identity(p);
    for _sweep in 0..60 {
        let mut rotated = false;
        for i in 0..p {
            for j in (i + 1)..p {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for r in 0..n {
                    alpha += cols[i][r] * cols[i][r];
                    beta += cols[j][r] * cols[j][r];
                    gamma += cols[i][r] * cols[j][r];
                }
                if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for r in 0..n {
                    let (x, y) = (cols[i][r], cols[j][r]);
                    cols[i][r] = c * x - s * y;
                    cols[j][r] = s * x + c * y;
                }
                for r in 0..p {
                    let (x, y) = (v.get(r, i), v.get(r, j));
                    v.set(r, i, c * x - s * y);
                    v.set(r, j, s * x + c * y);
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = cols.iter().map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&x, &y| norms[y].total_cmp(&norms[x]));
    let mut sorted = Matrix::zeros(p, p);
    for (new, &old) in order.iter().enumerate() {
        for r in 0..p {
            sorted.set(r, new, v.get(r, old));
        }
    }
    Svd { s: order.iter().map(|&i| norms[i]).collect(), v: sorted }
}
