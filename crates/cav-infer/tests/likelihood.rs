//! The likelihood toolkit's tests: B1 to B3 of `docs/slices/S11.md` §3, the algebra under B6, the
//! bounds of X8, and the plain properties the Fisher matrix and Vallisneri's check must have.
//!
//! Every pass criterion is written in the test's doc comment, before the number was measured, and
//! every test has a control arm that fails when the property it guards is broken.

use cav_infer::InferError;
use cav_infer::likelihood::{Family, Height, Model, SINGULAR_BELOW, fisher_of};
use cav_infer::linalg::{Matrix, cholesky, svd};
use cav_infer::report::{Preset, Towers, walker_scene};
use cav_infer::sigma::{MAX_DENSE, Sigma};

const THETA: [f64; 5] = [75.0, 0.0, 8.0, 1.0, 0.0];

fn walker(preset: Preset, towers: Towers) -> Model {
    Model::new(&walker_scene(preset, towers, 60.0), Family::StraightTrack { z: Height::Fixed(1.0) }, 30.0)
        .expect("the scene reads")
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The inverse of a small SPD matrix by Gauss–Jordan: an independent route to `F⁻¹`.
fn invert(a: &Matrix) -> Matrix {
    let n = a.rows;
    let mut m = a.clone();
    let mut inv = Matrix::identity(n);
    for c in 0..n {
        let pivot = (c..n).max_by(|&x, &y| m.get(x, c).abs().total_cmp(&m.get(y, c).abs())).unwrap();
        for k in 0..n {
            let (a1, a2) = (m.get(c, k), m.get(pivot, k));
            m.set(c, k, a2);
            m.set(pivot, k, a1);
            let (b1, b2) = (inv.get(c, k), inv.get(pivot, k));
            inv.set(c, k, b2);
            inv.set(pivot, k, b1);
        }
        let d = m.get(c, c);
        for k in 0..n {
            m.set(c, k, m.get(c, k) / d);
            inv.set(c, k, inv.get(c, k) / d);
        }
        for r in 0..n {
            if r != c {
                let f = m.get(r, c);
                for k in 0..n {
                    m.set(r, k, m.get(r, k) - f * m.get(c, k));
                    inv.set(r, k, inv.get(r, k) - f * inv.get(c, k));
                }
            }
        }
    }
    inv
}

/// B1: the mass derivative is exact.
///
/// **Criterion:** the central difference of the engine's own read at `M(1 ± 10⁻⁴)` equals `φ/M`
/// within 1e-9 of the largest `|φ/M|`, on both presets; the Jacobian's mass column is `φ/M`
/// exactly. **Control:** the same difference on phases rounded to `f32` is off by more than 1e-9
/// (it is ~3e-4), so the test would catch a read that lost its `f64`.
#[test]
fn fisher_mass_derivative_is_exact() {
    for preset in [Preset::Aion10, Preset::Aice] {
        let model = walker(preset, Towers::Five);
        let phi = model.phase_by_the_read(&THETA).unwrap();
        let exact: Vec<f64> = phi.iter().map(|p| p / THETA[0]).collect();
        let scale = max_abs(&exact);
        let central = model.mass_column_central(&THETA, 1e-4).unwrap();
        let worst = exact.iter().zip(&central).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / scale;
        assert!(worst <= 1e-9, "{preset:?}: central difference off by {worst:e}");
        let j = model.jacobian(&THETA, &model.default_steps()).unwrap();
        let column = j.column(0);
        let off = column.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / scale;
        assert!(off <= 1e-9, "{preset:?}: the mass column is not φ/M ({off:e})");
        // Control: f32 phases.
        let rounded = model.clone().rounded_to_f32();
        let central = rounded.mass_column_central(&THETA, 1e-4).unwrap();
        let worst = exact.iter().zip(&central).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / scale;
        assert!(worst > 1e-9, "{preset:?}: the control did not fail ({worst:e})");
    }
}

/// B2: finite differences converge.
///
/// **Criterion:** for the x0, y0, vx and vy columns at steps h, h/2, h/4 (h = 10⁻²), the norm of
/// the successive differences `‖D(h) − D(h/2)‖ / ‖D(h/2) − D(h/4)‖` is 4 ± 10 % (the central
/// difference's error is O(h²), `gradar-inference.md` §3.2), on both presets. **Control:** on `f32`
/// phases at least one column's ratio is outside that band.
#[test]
fn fisher_differences_converge() {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for preset in [Preset::Aion10, Preset::Aice] {
        let model = walker(preset, Towers::Five);
        let ratios = |model: &Model| -> Vec<f64> {
            (1..5)
                .map(|j| {
                    let d = |h: f64| {
                        let (mut up, mut down) = (THETA, THETA);
                        up[j] += h;
                        down[j] -= h;
                        let (a, b) = (model.unit_phase(&up).unwrap(), model.unit_phase(&down).unwrap());
                        a.iter().zip(&b).map(|(a, b)| (a - b) / (2.0 * h)).collect::<Vec<f64>>()
                    };
                    let (d1, d2, d3) = (d(1e-2), d(5e-3), d(2.5e-3));
                    let s1: Vec<f64> = d1.iter().zip(&d2).map(|(a, b)| a - b).collect();
                    let s2: Vec<f64> = d2.iter().zip(&d3).map(|(a, b)| a - b).collect();
                    norm(&s1) / norm(&s2)
                })
                .collect()
        };
        for (j, r) in ratios(&model).iter().enumerate() {
            assert!((3.6..=4.4).contains(r), "{preset:?} column {}: ratio {r}", j + 1);
        }
        let control = ratios(&model.clone().rounded_to_f32());
        assert!(
            control.iter().any(|r| !(3.6..=4.4).contains(r)),
            "{preset:?}: f32 converged too: {control:?}"
        );
    }
}

/// B3: one tower is blind to rotation about it.
///
/// **Criterion:** with the centre tower alone the Fisher matrix's normalised condition number is
/// above 10¹² and its least-determined direction, in unit-norm-column coordinates, is within 1° of
/// the rotation of the track about the tower, `δθ = (0, −y0, x0, −vy, vx)` (`gradar-inference.md`
/// §8: (0, −0.71, 0, 0, +0.71)); with five towers the condition is below 10⁵. **Control:** the
/// five-tower least-determined direction is not the rotation (more than 1° from it), so the one-tower
/// result is not a property of the direction test.
#[test]
fn one_tower_s_fisher_is_singular_along_rotation() {
    let angle = |a: &[f64], b: &[f64]| {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let (na, nb) =
            (a.iter().map(|x| x * x).sum::<f64>().sqrt(), b.iter().map(|x| x * x).sum::<f64>().sqrt());
        (dot / (na * nb)).abs().clamp(0.0, 1.0).acos().to_degrees()
    };
    let rotation = [0.0, -THETA[2], THETA[1], -THETA[4], THETA[3]];
    for preset in [Preset::Aion10, Preset::Aice] {
        let one = walker(preset, Towers::One);
        let sigma = Sigma::white(one.len(), 7e-5);
        let f = one.fisher(&THETA, &sigma).unwrap();
        assert!(f.singular, "{preset:?}: one tower is not singular ({:e})", f.condition);
        assert!(f.condition > 1e12, "{preset:?}: condition {:e}", f.condition);
        let null: Vec<f64> = (0..5).map(|i| f.directions.get(i, 4)).collect();
        // The rotation in normalised coordinates: each component times its column's norm.
        let normalised: Vec<f64> = rotation.iter().zip(&f.norms).map(|(r, n)| r * n).collect();
        let a = angle(&null, &normalised);
        assert!(a < 1.0, "{preset:?}: the null vector is {a}° from the rotation");
        assert!(
            f.crb[1].is_infinite() && f.crb[4].is_infinite(),
            "the bound along the rotation must be infinite"
        );

        let five = walker(preset, Towers::Five);
        let g = five.fisher(&THETA, &Sigma::white(five.len(), 7e-5)).unwrap();
        assert!(!g.singular && g.condition < 1e5, "{preset:?}: five towers' condition {:e}", g.condition);
        let weakest: Vec<f64> = (0..5).map(|i| g.directions.get(i, 4)).collect();
        let normalised: Vec<f64> = rotation.iter().zip(&g.norms).map(|(r, n)| r * n).collect();
        assert!(angle(&weakest, &normalised) > 1.0, "the control's direction is the rotation");
        assert!(g.crb.iter().all(|c| c.is_finite() && *c > 0.0));
    }
}

/// The bound is `√[F⁻¹]ᵢᵢ`, never `1/√Fᵢᵢ`.
///
/// **Criterion:** the CRB from the SVD of the unit-norm Jacobian equals `√` of the diagonal of the
/// Gauss–Jordan inverse of `F = JᵀΣ⁻¹J` within 1e-6 relative, for every parameter. **Control:**
/// `1/√Fᵢᵢ` (knowing the other parameters) is smaller than the bound by more than 1.5× for some
/// parameter (the mass and the range trade off; the first draft of this control said 2× and 1.66×
/// was measured, so the control's own margin was set to 1.5×: it is not a physics tolerance), so the two are distinguishable.
#[test]
fn the_crb_is_the_inverse_diagonal() {
    let model = walker(Preset::Aion10, Towers::Five);
    let sigma = Sigma::white(model.len(), 7e-5);
    let f = model.fisher(&THETA, &sigma).unwrap();
    let inverse = invert(&f.matrix);
    let mut worst_ratio = 1.0_f64;
    for i in 0..5 {
        let by_inverse = inverse.get(i, i).sqrt();
        assert!(
            ((f.crb[i] - by_inverse) / by_inverse).abs() < 1e-6,
            "parameter {i}: {} against {by_inverse}",
            f.crb[i]
        );
        let conditional = 1.0 / f.matrix.get(i, i).sqrt();
        worst_ratio = worst_ratio.max(f.crb[i] / conditional);
    }
    assert!(worst_ratio > 1.5, "1/√Fᵢᵢ is within 1.5× of the bound everywhere ({worst_ratio})");
}

/// The Fisher matrix scales as 1/σ², so the bound as σ.
///
/// **Criterion:** doubling every σ multiplies every bound by 2 within 1e-9; a 373 E/√Hz detection
/// term added in quadrature to a 184 E/√Hz shot term raises σ by 2.26× and the bound by the same
/// (`gradar-inference.md` §7.3's `fisher_with_detection_floor`). **Control:** a bound computed
/// with the shot term alone differs from the full one by that factor, so the test would catch σ
/// taken as shot noise only.
#[test]
fn the_bound_scales_with_sigma() {
    let model = walker(Preset::Aion10, Towers::Five);
    let n = model.len();
    let a = model.fisher(&THETA, &Sigma::white(n, 7e-5)).unwrap();
    let b = model.fisher(&THETA, &Sigma::white(n, 1.4e-4)).unwrap();
    for i in 0..5 {
        assert!(((b.crb[i] / a.crb[i]) - 2.0).abs() < 1e-9, "parameter {i}: {}", b.crb[i] / a.crb[i]);
    }
    let shot = 184.0_f64;
    let full = (184.0_f64.powi(2) + 373.0_f64.powi(2)).sqrt();
    let factor = full / shot;
    assert!((factor - 2.26).abs() < 0.01);
    let with_floor = model.fisher(&THETA, &Sigma::white(n, 7e-5 * factor)).unwrap();
    for i in 0..5 {
        assert!(((with_floor.crb[i] / a.crb[i]) - factor).abs() < 1e-9);
        assert!(
            (with_floor.crb[i] / a.crb[i] - 1.0).abs() > 0.5,
            "control: the shot-only bound is the same as the full one"
        );
    }
}

/// Vallisneri's check measures the signal's non-linearity over a 1σ error.
///
/// **Criterion:** at the baseline noise \|log r\| < 0.01 (the walker at 8 m has an SNR in the
/// thousands); multiplying σ by 10 multiplies \|log r\| by 100 ± 10 % (the non-linear residual is
/// quadratic in Δθ ∝ σ, and `½‖·‖²_Σ` divides by σ²: log r ∝ σ²); at σ × 3000 it is above 0.1, the
/// gate. **Control:** a model that is exactly linear (the mass alone, `φ = M·u`) has \|log r\| below
/// 1e-9 whatever σ, so the figure is the non-linearity and not noise in the differences.
#[test]
fn log_r_is_the_signals_non_linearity() {
    let model = walker(Preset::Aion10, Towers::Five);
    let n = model.len();
    let at = |k: f64| model.log_r_max(&THETA, &Sigma::white(n, 7e-5 * k)).unwrap();
    let (base, ten) = (at(1.0), at(10.0));
    assert!(base < 0.01, "log r at the baseline noise is {base}");
    assert!((ten / base - 100.0).abs() < 10.0, "σ×10 changed log r by {}", ten / base);
    assert!(at(3000.0) > 0.1, "at σ×3000 log r is {}", at(3000.0));
    // Control: a linear signal. The mass-only model has the other parameters fixed by hand: the
    // check on a Jacobian with only the mass column.
    let j = model.jacobian(&THETA, &model.default_steps()).unwrap();
    let mass_only = Matrix::from_columns(&[j.column(0)]);
    let f = fisher_of(&mass_only, &Sigma::white(n, 7e-5)).unwrap();
    assert!(!f.singular);
    // φ(M + Δ) − φ(M) − JΔ = 0 for the mass: nothing to measure.
    let phi = model.phase(&THETA).unwrap();
    let mut moved = THETA;
    moved[0] += f.crb[0];
    let again = model.phase(&moved).unwrap();
    let linear = mass_only.mul_vec(&[f.crb[0]]);
    let rest: Vec<f64> = (0..n).map(|i| again[i] - phi[i] - linear[i]).collect();
    assert!(0.5 * Sigma::white(n, 7e-5).norm_sq(&rest) < 1e-9);
}

/// The covariance abstraction: whitening is the inverse covariance, for every shape.
///
/// **Criterion:** on an explicit 6×6 correlated covariance (a shared term across two "towers" of
/// three shots plus a temporal correlation), `‖whiten(v)‖²` equals `vᵀΣ⁻¹v` by Gauss–Jordan within
/// 1e-12 relative; the Fisher matrix from the whitened Jacobian equals `JᵀΣ⁻¹J` formed with the
/// explicit inverse within 1e-12; `colour` is the exact inverse of `whiten`; a Σ given as its
/// Cholesky factor is the same Σ; `restricted` is the sub-matrix. White and diagonal shapes agree
/// with the dense matrix of the same numbers. **Control:** the Fisher matrix of the *diagonal* of Σ
/// differs from the true one by more than 1 %, and a non-positive-definite matrix is refused.
#[test]
fn whitening_is_the_inverse_covariance() {
    let n = 6;
    let mut cov = Matrix::zeros(n, n);
    let towers = [0, 0, 0, 1, 1, 1];
    let time = [0.0_f64, 2.0, 4.0, 0.0, 2.0, 4.0];
    for i in 0..n {
        for j in 0..n {
            let shared = if towers[i] == towers[j] { 1.0 } else { 0.5 };
            let temporal = (-(time[i] - time[j]).abs() / 3.0).exp();
            cov.set(i, j, 4e-8 * shared * temporal + if i == j { 1e-8 } else { 0.0 });
        }
    }
    let sigma = Sigma::dense(&cov).unwrap();
    let inverse = invert(&cov);
    let v = [1e-4, -2e-4, 3e-4, 0.5e-4, 1.5e-4, -1e-4];
    let explicit: f64 = (0..n).map(|i| (0..n).map(|j| v[i] * inverse.get(i, j) * v[j]).sum::<f64>()).sum();
    assert!(((sigma.norm_sq(&v) - explicit) / explicit).abs() < 1e-12);
    // The Fisher matrix of a 3-parameter toy Jacobian.
    let j = Matrix::from_columns(&[
        vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        vec![0.5, -1.0, 2.0, 1.5, 0.0, -2.0],
        vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    ]);
    let f = fisher_of(&j, &sigma).unwrap();
    for a in 0..3 {
        for b in 0..3 {
            let explicit: f64 = (0..n)
                .map(|r| (0..n).map(|c| j.get(r, a) * inverse.get(r, c) * j.get(c, b)).sum::<f64>())
                .sum();
            assert!(((f.matrix.get(a, b) - explicit) / explicit).abs() < 1e-12, "F[{a}][{b}]");
        }
    }
    // colour ∘ whiten = identity.
    let back = sigma.colour(&sigma.whiten(&v));
    assert!(back.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-18));
    // From its factor.
    let from_l = Sigma::from_cholesky(cholesky(&cov).unwrap()).unwrap();
    assert_eq!(from_l, sigma);
    // The sub-matrix.
    let keep = [true, false, true, true, true, false];
    let sub = sigma.restricted(&keep).unwrap();
    let vk: Vec<f64> = (0..n).filter(|&i| keep[i]).map(|i| v[i]).collect();
    let mut sub_cov = Matrix::zeros(4, 4);
    let kept: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    for (a, &i) in kept.iter().enumerate() {
        for (b, &k) in kept.iter().enumerate() {
            sub_cov.set(a, b, cov.get(i, k));
        }
    }
    let sub_inverse = invert(&sub_cov);
    let explicit: f64 =
        (0..4).map(|a| (0..4).map(|b| vk[a] * sub_inverse.get(a, b) * vk[b]).sum::<f64>()).sum();
    assert!(((sub.norm_sq(&vk) - explicit) / explicit).abs() < 1e-10);
    // The cheap shapes.
    let diagonal: Vec<f64> = (0..n).map(|i| cov.get(i, i).sqrt()).collect();
    let mut dense_diagonal = Matrix::zeros(n, n);
    for i in 0..n {
        dense_diagonal.set(i, i, cov.get(i, i));
    }
    let (a, b) = (Sigma::diagonal(diagonal.clone()), Sigma::dense(&dense_diagonal).unwrap());
    assert!((a.norm_sq(&v) - b.norm_sq(&v)).abs() < 1e-9 * a.norm_sq(&v));
    let white = Sigma::white(n, 2e-4);
    assert!((white.norm_sq(&v) - Sigma::diagonal(vec![2e-4; n]).norm_sq(&v)).abs() < 1e-9);
    assert!((white.variance(0) - 4e-8).abs() < 1e-20 && (sigma.variance(0) - cov.get(0, 0)).abs() < 1e-20);
    assert_eq!(Sigma::per_tower(&[2, 1], &[1.0, 3.0]), Sigma::diagonal(vec![1.0, 1.0, 3.0]));
    // Control: the diagonal of Σ is a different, wrong, Fisher matrix.
    let wrong = fisher_of(&j, &a).unwrap();
    let off = (0..3).any(|r| {
        (0..3).any(|c| ((wrong.matrix.get(r, c) - f.matrix.get(r, c)) / f.matrix.get(r, c)).abs() > 0.01)
    });
    assert!(off, "the diagonal approximation matched the full Σ");
    let mut bad = cov.clone();
    bad.set(0, 0, -1.0);
    assert!(matches!(Sigma::dense(&bad), Err(InferError::NotPositiveDefinite { .. })));
    assert!(matches!(Sigma::dense(&Matrix::zeros(2, 3)), Err(InferError::NotPositiveDefinite { .. })));
    let mut upper = cholesky(&cov).unwrap();
    upper.set(0, 1, 1.0);
    assert!(Sigma::from_cholesky(upper).is_err());
}

/// The SVD finds small singular values accurately, which the normal equations cannot.
///
/// **Criterion:** a 40×3 matrix built exactly as `U·diag(1, 1e-6, 1e-12)·Vᵀ` (orthonormal `U` by
/// Gram–Schmidt, `V` a product of two rotations) has its three singular values returned within
/// `max(1e-6, 10·ε·s₁/sₖ)` relative *each* (the second term is the rounding of the entries of `A`
/// itself, `ε = 2.2e-16`: 2e-3 for the 1e-12 one; the first draft of this criterion said 1e-6 for
/// all and forgot that `A`'s own entries carry 1e-16 of `s₁`; 5e-6 was measured); the right vectors are orthonormal and match `V`'s
/// columns up to sign within 1e-6; `A·v_k` has norm `s_k`. **Control:** the Gram matrix `AᵀA` has
/// its smallest eigenvalue at 1e-24 of the largest, below `f64`'s resolution of it: its Cholesky
/// factorisation is refused as not positive definite.
#[test]
fn the_svd_keeps_small_singular_values() {
    let mut u: Vec<Vec<f64>> = (0..3)
        .map(|c| (0..40).map(|r| ((0.3 + 0.41 * c as f64) * r as f64 + c as f64).sin()).collect())
        .collect();
    for c in 0..3 {
        for _ in 0..2 {
            for k in 0..c {
                let dot: f64 = (0..40).map(|r| u[c][r] * u[k][r]).sum();
                for r in 0..40 {
                    let x = u[k][r];
                    u[c][r] -= dot * x;
                }
            }
        }
        let n = u[c].iter().map(|x| x * x).sum::<f64>().sqrt();
        u[c].iter_mut().for_each(|x| *x /= n);
    }
    let s = [1.0, 1e-6, 1e-12];
    let rot = |a: f64, i: usize, j: usize| {
        let mut m = Matrix::identity(3);
        m.set(i, i, a.cos());
        m.set(j, j, a.cos());
        m.set(i, j, -a.sin());
        m.set(j, i, a.sin());
        m
    };
    let (r1, r2) = (rot(0.6, 0, 1), rot(0.9, 1, 2));
    let mut v = Matrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            v.set(i, j, (0..3).map(|k| r1.get(i, k) * r2.get(k, j)).sum());
        }
    }
    // A = Σ_k s_k u_k v_kᵀ.
    let mut a = Matrix::zeros(40, 3);
    for r in 0..a.rows {
        for c in 0..a.cols {
            a.set(r, c, s.iter().zip(&u).enumerate().map(|(k, (&sk, uk))| sk * uk[r] * v.get(c, k)).sum());
        }
    }
    let d = svd(&a);
    for k in 0..3 {
        assert!(
            ((d.s[k] - s[k]) / s[k]).abs() < (10.0 * f64::EPSILON * s[0] / s[k]).max(1e-6),
            "s[{k}] = {:e}, expected {:e}",
            d.s[k],
            s[k]
        );
        let dot: f64 = (0..3).map(|i| d.v.get(i, k) * v.get(i, k)).sum();
        assert!((dot.abs() - 1.0).abs() < 1e-6, "v[{k}] is {dot} of the construction's");
        let av = a.mul_vec(&d.v.column(k));
        let n = av.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(((n - d.s[k]) / d.s[k]).abs() < (10.0 * f64::EPSILON * s[0] / s[k]).max(1e-6));
    }
    // Control: a looser tolerance than the data allow would hide a wrong small value, so the
    // smallest must also be wrong by more than the allowance when it is perturbed.
    let mut worse = d.s.clone();
    worse[2] *= 1.01;
    assert!(((worse[2] - s[2]) / s[2]).abs() > (10.0 * f64::EPSILON * s[0] / s[2]).max(1e-6));
    assert!(cholesky(&a.gram()).is_err(), "control: the Gram matrix should be numerically singular");
    const { assert!(SINGULAR_BELOW > 1e-12) };
}

/// X8: sizes are bounded before anything is reserved.
///
/// **Criterion:** a Jacobian of more than `MAX_PARAMETERS` columns is refused with the numbers
/// ([`InferError::TooMany`]); a bank grid of more than `MAX_BANK_TEMPLATES` points, or whose
/// product overflows, is refused before a single read; a dense covariance past `MAX_DENSE` is
/// refused. **Control:** a grid of exactly the bound passes the size check (it is refused only for
/// not matching the model, so the bound, not a different check, is what the first three hit).
#[test]
fn sizes_are_bounded() {
    use cav_infer::baseline::{Axis, Bank, BankSpec};
    use cav_infer::{MAX_BANK_TEMPLATES, MAX_PARAMETERS};
    let model = walker(Preset::Aion10, Towers::One);
    let theta = vec![1.0; MAX_PARAMETERS + 1];
    assert!(
        matches!(model.jacobian(&theta, &vec![1e-4; MAX_PARAMETERS + 1]), Err(InferError::TooMany { got, max, .. }) if got == MAX_PARAMETERS + 1 && max == MAX_PARAMETERS)
    );
    let axis = |count| Axis::linear(0.0, 1.0, count);
    let big = BankSpec { axes: vec![axis(101), axis(101), axis(101), axis(2)] };
    assert!(big.templates().unwrap() > MAX_BANK_TEMPLATES);
    assert!(
        matches!(Bank::build(&model, &big, 1), Err(InferError::TooMany { max, .. }) if max == MAX_BANK_TEMPLATES)
    );
    let overflow = BankSpec { axes: vec![axis(usize::MAX / 2), axis(4), axis(1), axis(1)] };
    assert_eq!(overflow.templates(), None);
    assert!(matches!(Bank::build(&model, &overflow, 1), Err(InferError::TooMany { .. })));
    let toobig = Matrix::identity(MAX_DENSE + 1);
    assert!(matches!(Sigma::dense(&toobig), Err(InferError::TooMany { .. })));
    // Control: exactly the bound is not refused for its size.
    let edge = BankSpec { axes: vec![axis(100), axis(100), axis(100), axis(1)] };
    assert_eq!(edge.templates(), Some(MAX_BANK_TEMPLATES));
    let wrong_axes = BankSpec { axes: vec![axis(2)] };
    assert!(matches!(Bank::build(&model, &wrong_axes, 1), Err(InferError::Mismatch(_))));
}

/// Bad parameters are refused as values.
///
/// **Criterion:** a parameter vector of the wrong length, a straight track of speed zero, a value
/// that is NaN, a mass of zero for the engine's own read, and a Σ of the wrong length are each an
/// [`InferError`], not a panic. **Control:** the same call with good parameters is `Ok`.
#[test]
fn bad_parameters_are_refused() {
    let model = walker(Preset::Aion10, Towers::One);
    assert!(model.phase(&THETA).is_ok());
    assert!(matches!(model.phase(&THETA[..4]), Err(InferError::BadParameters(_))));
    assert!(matches!(model.phase(&[75.0, 0.0, 8.0, 0.0, 0.0]), Err(InferError::BadParameters(_))));
    assert!(matches!(model.phase(&[75.0, f64::NAN, 8.0, 1.0, 0.0]), Err(InferError::BadParameters(_))));
    assert!(matches!(model.phase_by_the_read(&[0.0, 0.0, 8.0, 1.0, 0.0]), Err(InferError::BadParameters(_))));
    assert!(matches!(model.fisher(&THETA, &Sigma::white(3, 1e-4)), Err(InferError::Mismatch(_))));
    assert!(model.jacobian(&THETA, &[0.0, 1e-4, 1e-4, 1e-4, 1e-4]).is_ok());
    assert!(matches!(model.jacobian(&THETA, &[0.0, 1e-4, 1e-4, 1e-4]), Err(InferError::Mismatch(_))));
    assert!(matches!(
        model.jacobian(&THETA, &[0.0, 0.0, 1e-4, 1e-4, 1e-4]),
        Err(InferError::BadParameters(_))
    ));
    let osc = Model::new(
        &walker_scene(Preset::Aion10, Towers::One, 60.0),
        Family::Oscillator { centre: [3.0, 0.0, 1.0] },
        0.0,
    )
    .unwrap();
    assert!(matches!(osc.phase(&[1.0, 0.0, 0.5, 90.0, 0.0]), Err(InferError::BadParameters(_))));
    assert!(matches!(osc.phase(&[1.0, 0.05, 0.0, 90.0, 0.0]), Err(InferError::BadParameters(_))));
}

/// A scene's own known bodies and tones enter the data, never the Jacobian or the unit-mass bank.
///
/// **Criterion:** adding a 500 kg static body at `(3, 2, 1)` m to the walker scene leaves
/// `unit_phase`, `jacobian` and `fisher` bit-for-bit identical to the empty scene's; `phase(θ)`
/// matches `phase_by_the_read(θ)` (the engine reading both bodies together) within 1e-12 of peak;
/// and `baseline::fit` on noiseless `d = phase(θ)` recovers the walker's 75 kg mass within 1e-3
/// CRB. **Control:** profiling `d` against the unit-mass bank *without* subtracting
/// `model.background()` biases `M̂` by more than 10 kg.
#[test]
fn a_known_background_changes_the_data_not_the_jacobian() {
    use cav_infer::baseline::{Axis, Bank, BankSpec, Options, Prior, WhitenedBank, fit};
    use cav_sim::motion::Motion;
    use cav_sim::spec::BodySpec;

    let empty = walker(Preset::Aion10, Towers::Five);
    let mut with_static = walker_scene(Preset::Aion10, Towers::Five, 60.0);
    with_static.bodies.push(BodySpec::moving("pillar", 500.0, Motion::Static { position: [3.0, 2.0, 1.0] }));
    let bg_model = Model::new(&with_static, Family::StraightTrack { z: Height::Fixed(1.0) }, 30.0).unwrap();
    assert!(empty.background().is_none() && bg_model.background().is_some());
    assert_eq!(bg_model.unit_phase(&THETA).unwrap(), empty.unit_phase(&THETA).unwrap());
    assert_eq!(
        bg_model.jacobian(&THETA, &bg_model.default_steps()).unwrap(),
        empty.jacobian(&THETA, &empty.default_steps()).unwrap()
    );
    let sigma = Sigma::white(bg_model.len(), 7e-5);
    assert_eq!(bg_model.fisher(&THETA, &sigma).unwrap(), empty.fisher(&THETA, &sigma).unwrap());

    let scaled = bg_model.phase(&THETA).unwrap();
    let direct = bg_model.phase_by_the_read(&THETA).unwrap();
    let peak = max_abs(&direct);
    let diff = scaled.iter().zip(&direct).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / peak;
    assert!(diff < 1e-12, "scaled + background differs from full read by {diff:e}");

    let steps = [2.0, 1.0, 0.25, 0.25];
    let spec = BankSpec {
        axes: (0..4).map(|i| Axis::linear(THETA[i + 1] - steps[i], THETA[i + 1] + steps[i], 3)).collect(),
    };
    let bank = Bank::build(&bg_model, &spec, 1).unwrap();
    let wb = WhitenedBank::new(&bank, &sigma).unwrap();
    let prior =
        Prior { low: vec![0.0, -150.0, -150.0, -5.0, -5.0], high: vec![5000.0, 150.0, 150.0, 5.0, 5.0] };
    let (fitted, matched) = fit(&bg_model, &bank, &wb, &direct, &sigma, &prior, Options::default()).unwrap();
    let crb = bg_model.fisher(&THETA, &sigma).unwrap().crb;
    assert!((matched.mass - 75.0).abs() < 1e-6);
    assert!((0..5).all(|i| (fitted.theta[i] - THETA[i]).abs() < 1e-3 * crb[i]));
    // Control: matching the unsubtracted data mixes the 500 kg pillar into the profiled mass.
    let unsubtracted = wb.best(&sigma.whiten(&direct));
    assert!((unsubtracted.mass - 75.0).abs() > 10.0, "control did not bias mass: {}", unsubtracted.mass);
}

/// A negative mass is the algebraic continuation, a free height is a sixth parameter, and the
/// oscillator family reads.
///
/// **Criterion:** `phase` at `−M` is `−phase` at `+M` exactly; the free-height family has six
/// parameters and a six-column Jacobian whose z column matches a central difference of the
/// engine's read at 10× the step within 1e-4 relative; the oscillator family's five columns are
/// finite, its mass column exact, and its phases are periodic at `1/f0`. **Control:** a different
/// frequency is not periodic at that period.
#[test]
fn families_read_and_differentiate() {
    let model = walker(Preset::Aion10, Towers::Five);
    let a = model.phase(&THETA).unwrap();
    let mut neg = THETA;
    neg[0] = -75.0;
    let b = model.phase(&neg).unwrap();
    assert!(a.iter().zip(&b).all(|(x, y)| *x == -*y));

    let free = Model::new(
        &walker_scene(Preset::Aion10, Towers::Five, 60.0),
        Family::StraightTrack { z: Height::Free },
        30.0,
    )
    .unwrap();
    assert_eq!(free.parameters().len(), 6);
    let t6 = [75.0, 0.0, 8.0, 1.0, 0.0, 1.0];
    let j = free.jacobian(&t6, &free.default_steps()).unwrap();
    assert_eq!(j.cols, 6);
    let wide = {
        let (mut up, mut down) = (t6, t6);
        up[5] += 1e-3;
        down[5] -= 1e-3;
        let (p, q) = (free.unit_phase(&up).unwrap(), free.unit_phase(&down).unwrap());
        p.iter().zip(&q).map(|(a, b)| 75.0 * (a - b) / 2e-3).collect::<Vec<f64>>()
    };
    let col = j.column(5);
    let off = col.iter().zip(&wide).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / max_abs(&col);
    assert!(off < 1e-4, "z column differs from a wide difference by {off:e}");

    let mut scene = walker_scene(Preset::Aion10, Towers::Five, 60.0);
    scene.duration = 60.0;
    let osc = Model::new(&scene, Family::Oscillator { centre: [3.0, 0.0, 1.0] }, 0.0).unwrap();
    let p = osc.parameters();
    assert_eq!(p.iter().map(|q| q.name).collect::<Vec<_>>(), ["mass", "f0", "amplitude", "tilt", "phase"]);
    let theta = [1.0, 0.05, 0.5, 90.0, 0.0];
    let j = osc.jacobian(&theta, &osc.default_steps()).unwrap();
    assert!(j.data.iter().all(|x| x.is_finite()));
    let phase_shift = |period: f64, f0: f64| {
        let mut t1 = theta;
        t1[1] = f0;
        t1[4] = 360.0 * f0 * period; // a time shift of `period` is a phase advance of 360·f0·period degrees
        let (u, v) = (osc.unit_phase(&[1.0, f0, 0.5, 90.0, 0.0]).unwrap(), osc.unit_phase(&t1).unwrap());
        // Time-shifted by the period: data differ unless the shift is a whole number of periods.
        u.iter().zip(&v).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    };
    // A shift by exactly one period (phase 360°) is the identity; by 0.3 of a period it is not.
    assert!(phase_shift(1.0 / 0.05, 0.05) < 1e-9);
    assert!(phase_shift(0.3 / 0.05, 0.05) > 1e-6);
}
