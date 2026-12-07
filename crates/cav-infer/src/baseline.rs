//! Baseline (a): the matched-filter bank with the mass profiled out, then damped, bounded
//! Gauss–Newton, and the per-tower χ² of the residual (`docs/slices/S11.md` §2;
//! `gradar-inference.md` §2.4; `reference/milestones/M17-site-and-baseline.md` R6a).
//!
//! The phase is linear in the mass, `d = M·u(q) + n`, so for a template `u` of the other
//! parameters `q` the maximum-likelihood mass is `M̂ = ⟨u, d⟩_Σ / ⟨u, u⟩_Σ` (Kay 1993 Theorem 4.1
//! and Eqs. 4.25–4.26) and the profiled log-likelihood is `⟨u, d⟩²_Σ / ⟨u, u⟩_Σ`, maximised over
//! the bank. The best template starts a Levenberg–Marquardt iteration (Gauss–Newton with the
//! damping `λ` that keeps a step downhill) on the whitened residual, inside the prior box. With
//! Gaussian noise that iteration's end point is the maximum-likelihood estimate, which attains
//! the Cramér–Rao bound asymptotically (Kay Theorem 7.3): that is B4's claim, measured in
//! [`crate::report`].
//!
//! Σ enters only through [`Sigma::whiten`], so white, per-tower and correlated noise are one code
//! path.

use crate::likelihood::Model;
use crate::linalg::{Matrix, cholesky, solve_lower};
use crate::sigma::Sigma;
use crate::{InferError, MAX_BANK_TEMPLATES, MAX_PARAMETERS};

/// A box the estimate must stay inside, one `[low, high]` per parameter, mass first.
#[derive(Clone, Debug, PartialEq)]
pub struct Prior {
    /// The lower edge of each parameter.
    pub low: Vec<f64>,
    /// The upper edge of each parameter.
    pub high: Vec<f64>,
}

impl Prior {
    /// Clamps `theta` into the box.
    #[must_use]
    pub fn clamp(&self, theta: &[f64]) -> Vec<f64> {
        theta.iter().enumerate().map(|(i, t)| t.clamp(self.low[i], self.high[i])).collect()
    }
}

/// How an [`Axis`] spaces its points between `low` and `high`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scale {
    /// Evenly in the parameter itself (`low + (high − low) · i / (count − 1)`).
    #[default]
    Linear,
    /// Evenly in `ln` (`low · (high / low)^{i / (count − 1)}`, requiring `0 < low <= high`),
    /// matching the `1/r` Fisher metric of an `r⁻³` gradiometer (`gradar-inference.md` §2.4).
    Log,
}

/// One axis of a bank: `count` points from `low` to `high` (the midpoint when 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    /// The first point.
    pub low: f64,
    /// The last point.
    pub high: f64,
    /// How many points, at least 1.
    pub count: usize,
    /// Linear or logarithmic spacing.
    pub scale: Scale,
}

impl Axis {
    /// `count` linearly spaced points from `low` to `high`.
    #[must_use]
    pub const fn linear(low: f64, high: f64, count: usize) -> Self {
        Self { low, high, count, scale: Scale::Linear }
    }

    /// `count` logarithmically spaced points from `low` to `high` (`0 < low <= high`).
    #[must_use]
    pub const fn log(low: f64, high: f64, count: usize) -> Self {
        Self { low, high, count, scale: Scale::Log }
    }

    /// The `i`-th point.
    #[must_use]
    pub fn at(&self, i: usize) -> f64 {
        match (self.scale, self.count) {
            (Scale::Linear, 1) => 0.5 * (self.low + self.high),
            (Scale::Log, 1) => (self.low * self.high).sqrt(),
            (Scale::Linear, n) => self.low + (self.high - self.low) * i as f64 / (n - 1) as f64,
            (Scale::Log, n) => {
                let steps = n - 1;
                if steps.is_power_of_two() {
                    let mut ratio = self.high / self.low;
                    for _ in 0..steps.trailing_zeros() {
                        ratio = ratio.sqrt();
                    }
                    let mut p = self.low;
                    for _ in 0..i {
                        p *= ratio;
                    }
                    p
                } else {
                    self.low * (self.high / self.low).powf(i as f64 / steps as f64)
                }
            }
        }
    }

    /// The linear spacing between endpoints divided by intervals (for [`Scale::Log`], the
    /// geometric step ratio `high / low` to the `1 / (count − 1)` power).
    #[must_use]
    pub fn spacing(&self) -> f64 {
        match (self.scale, self.count) {
            (Scale::Linear, 1) => self.high - self.low,
            (Scale::Linear, n) => (self.high - self.low) / (n - 1) as f64,
            (Scale::Log, 1) => self.high / self.low,
            (Scale::Log, _) => self.at(1) / self.low,
        }
    }
}

/// The grid of a bank over every parameter but the mass, in the model's parameter order.
#[derive(Clone, Debug, PartialEq)]
pub struct BankSpec {
    /// One axis per non-mass parameter.
    pub axes: Vec<Axis>,
}

impl BankSpec {
    /// How many templates the grid has, or `None` if the product overflows.
    #[must_use]
    pub fn templates(&self) -> Option<usize> {
        self.axes.iter().try_fold(1_usize, |n, a| n.checked_mul(a.count))
    }

    /// The same box with every axis at `1/factor` of the point density: the spacing times
    /// `factor`, which is B5's control ("a bank at 4× the spacing").
    #[must_use]
    pub fn coarser(&self, factor: usize) -> Self {
        let factor = factor.max(1);
        Self {
            axes: self
                .axes
                .iter()
                .map(|a| Axis { count: (a.count.saturating_sub(1)) / factor + 1, ..*a })
                .collect(),
        }
    }
}

/// A bank of unit-mass templates `u(q)` on a grid.
#[derive(Clone, Debug)]
pub struct Bank {
    /// The grid's points, `P − 1` values each (without the mass).
    pub points: Vec<Vec<f64>>,
    /// The unit-mass phase of each point, as [`Model::unit_phase`].
    pub templates: Vec<Vec<f64>>,
}

impl Bank {
    /// Reads every template of the grid on `threads` threads (the read is deterministic, so the
    /// bank is the same on any number).
    ///
    /// # Errors
    /// [`InferError::TooMany`] past [`MAX_BANK_TEMPLATES`] (checked before anything is reserved),
    /// a grid that does not match the model's parameters, or a failed read.
    pub fn build(model: &Model, spec: &BankSpec, threads: usize) -> Result<Self, InferError> {
        let p = model.parameters().len();
        if spec.axes.len() + 1 != p
            || spec.axes.iter().any(|a| {
                a.count == 0
                    || (a.scale == Scale::Log
                        && (!a.low.is_finite() || !a.high.is_finite() || a.low <= 0.0 || a.low > a.high))
            })
        {
            return Err(InferError::Mismatch(format!(
                "{} axes for {} non-mass parameters",
                spec.axes.len(),
                p - 1
            )));
        }
        let total =
            spec.templates().filter(|n| *n <= MAX_BANK_TEMPLATES).ok_or_else(|| InferError::TooMany {
                what: "bank templates",
                got: spec.templates().unwrap_or(usize::MAX),
                max: MAX_BANK_TEMPLATES,
            })?;
        let points: Vec<Vec<f64>> = (0..total)
            .map(|mut k| {
                let mut q = vec![0.0; p - 1];
                for (a, axis) in spec.axes.iter().enumerate().rev() {
                    q[a] = axis.at(k % axis.count);
                    k /= axis.count;
                }
                q
            })
            .collect();
        let read = |q: &Vec<f64>| -> Result<Vec<f64>, InferError> {
            let mut theta = vec![1.0];
            theta.extend_from_slice(q);
            model.unit_phase(&theta)
        };
        let templates = parallel_map(&points, threads, read)?;
        Ok(Self { points, templates })
    }

    /// How many templates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the bank is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// Maps `f` over `items` on `threads` threads of [`cav_sim::pool`], in order, stopping after the
/// earliest error in item order. Each item runs its own forward reads single-threaded so the
/// outer items share the pool cleanly without nested contention, and wasm runs on its caller.
///
/// # Errors
/// The first error of `f` in item order.
pub fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> Result<R, InferError> + Sync,
) -> Result<Vec<R>, InferError> {
    let threads = threads.clamp(1, items.len().max(1));
    if threads == 1 || items.len() <= 1 {
        return cav_sim::pool::on_threads(1, || items.iter().map(&f).collect());
    }
    let first_err = std::sync::atomic::AtomicUsize::new(usize::MAX);
    let results = cav_sim::pool::on_threads(threads, || {
        cav_sim::pool::map(threads, items.len(), &|i| {
            if i > first_err.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(None);
            }
            match cav_sim::pool::on_threads(1, || f(&items[i])) {
                Ok(v) => Ok(Some(v)),
                Err(e) => {
                    first_err.fetch_min(i, std::sync::atomic::Ordering::Relaxed);
                    Err(e)
                }
            }
        })
    });
    results.into_iter().map(|r| r.map(|v| v.expect("every item up to the first error ran"))).collect()
}

/// A bank whitened by one Σ, ready to score data: `√⟨u,u⟩` precomputed per template.
#[derive(Clone, Debug)]
pub struct WhitenedBank {
    templates: Vec<Vec<f64>>,
    norms_sq: Vec<f64>,
}

/// The best template of a bank for some data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    /// Which template.
    pub index: usize,
    /// Its profiled mass `M̂ = ⟨u, d⟩/⟨u, u⟩`, kilograms (not clamped).
    pub mass: f64,
    /// The profiled log-likelihood gain, `⟨u, d⟩²/⟨u, u⟩` (the squared matched-filter SNR) for a
    /// positive mass, 0 otherwise.
    pub score: f64,
}

impl WhitenedBank {
    /// Whitens every template of `bank` by `sigma`.
    ///
    /// # Errors
    /// When `sigma`'s length is not the templates'.
    pub fn new(bank: &Bank, sigma: &Sigma) -> Result<Self, InferError> {
        if bank.templates.first().is_some_and(|t| t.len() != sigma.len()) {
            return Err(InferError::Mismatch("Σ and the templates differ in length".into()));
        }
        let templates: Vec<Vec<f64>> = bank.templates.iter().map(|t| sigma.whiten(t)).collect();
        let norms_sq = templates.iter().map(|t| t.iter().map(|x| x * x).sum()).collect();
        Ok(Self { templates, norms_sq })
    }

    /// The best template for the whitened data `d_w = sigma.whiten(d)`: the one with the largest
    /// profiled gain among those with a positive mass.
    ///
    /// # Panics
    /// On an empty bank.
    #[must_use]
    pub fn best(&self, d_w: &[f64]) -> Match {
        assert!(!self.templates.is_empty(), "a template bank is not empty");
        assert_eq!(d_w.len(), self.templates[0].len(), "whitened data of the templates' length");
        let mut best = Match { index: 0, mass: 0.0, score: f64::NEG_INFINITY };
        for (i, u) in self.templates.iter().enumerate() {
            let dot: f64 = u.iter().zip(d_w).map(|(a, b)| a * b).sum();
            let score = if dot > 0.0 { dot * dot / self.norms_sq[i] } else { 0.0 };
            if score > best.score {
                best = Match { index: i, mass: dot / self.norms_sq[i], score };
            }
        }
        best
    }
}

/// How the refinement behaves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The most iterations (each is `2(P − 1) + 2` reads).
    pub max_iterations: usize,
    /// Stops when an accepted step has `δᵀFδ` (in σ²) below this: the step is below
    /// `√tolerance` of the estimate's own error.
    pub tolerance: f64,
    /// The starting damping λ (of the unit-norm-column normal equations).
    pub damping: f64,
    /// Whether the Jacobian's position and velocity columns are forward differences
    /// ([`Model::jacobian_forward`]: `P − 1` reads per iteration, the read at the iterate being
    /// already in hand) in place of central ones (`2(P − 1)`). The difference's `O(h)` error, about
    /// `10⁻⁵` of a column at the model's steps, bends the path of the iteration and moves its
    /// fixed point (`Jᵀr = 0`) by that fraction of the residual: far below the estimator's noise.
    pub forward_jacobian: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_iterations: 100, tolerance: 1e-8, damping: 1e-3, forward_jacobian: false }
    }
}

/// The result of a fit.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    /// The estimate, in the parameters' units.
    pub theta: Vec<f64>,
    /// `‖d − φ(θ̂)‖²_Σ`.
    pub chi2: f64,
    /// χ² by tower, in the towers' order: the whitened residual's squares summed over each
    /// tower's data (for a Σ correlated across towers, the sequential decomposition: each tower's
    /// share given the towers before it).
    pub chi2_per_tower: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Whether the stopping rule was met (not the iteration cap, not a stalled damping).
    pub converged: bool,
    /// Which parameters ended on an edge of the prior box.
    pub at_bound: Vec<bool>,
    /// How many forward reads the fit made.
    pub reads: usize,
}

/// Damped, bounded Gauss–Newton from `start` on the data `d` with noise `sigma`.
///
/// Each iteration solves the unit-norm-column normal equations `(H̃ + λI)δ̃ = g̃` for the step,
/// clamps the new point into the prior, and accepts it when χ² falls (λ ÷ 5) or else raises λ
/// (× 5) and tries again. The mass column is exact; the rest are central differences at the
/// model's steps.
///
/// # Errors
/// For a failed read or mismatched lengths.
pub fn refine(
    model: &Model,
    d: &[f64],
    sigma: &Sigma,
    start: &[f64],
    prior: &Prior,
    options: Options,
) -> Result<Fit, InferError> {
    let p = start.len();
    if p > MAX_PARAMETERS {
        return Err(InferError::TooMany { what: "parameters", got: p, max: MAX_PARAMETERS });
    }
    if p != model.parameters().len() {
        return Err(InferError::BadParameters(format!(
            "{p} start parameters, the model has {}",
            model.parameters().len()
        )));
    }
    if d.len() != model.len() || sigma.len() != model.len() {
        return Err(InferError::Mismatch(format!(
            "data ({}) and Σ ({}) must match the model's {} data",
            d.len(),
            sigma.len(),
            model.len()
        )));
    }
    if prior.low.len() != p || prior.high.len() != p {
        return Err(InferError::Mismatch(format!(
            "prior bounds ({}, {}) for {p} parameters",
            prior.low.len(),
            prior.high.len()
        )));
    }
    if prior.low.iter().zip(&prior.high).any(|(l, h)| !l.is_finite() || !h.is_finite() || l > h) {
        return Err(InferError::BadParameters("prior bounds must be finite with low <= high".into()));
    }
    let steps = model.default_steps();
    let d_w = sigma.whiten(d);
    let residual = |theta: &[f64]| -> Result<(Vec<f64>, f64, Vec<f64>), InferError> {
        let (phi, unit) = model.phase_and_unit(theta)?;
        let r: Vec<f64> = d_w.iter().zip(sigma.whiten(&phi)).map(|(a, b)| a - b).collect();
        let chi2 = r.iter().map(|x| x * x).sum();
        Ok((r, chi2, unit))
    };
    let mut theta = prior.clamp(start);
    let (mut r, mut chi2, mut unit) = residual(&theta)?;
    let mut reads = 1;
    let mut lambda = options.damping;
    let mut converged = false;
    let mut iterations = 0;
    'outer: while iterations < options.max_iterations {
        iterations += 1;
        let j = if options.forward_jacobian {
            reads += p - 1;
            sigma.whiten_matrix(&model.jacobian_forward(&theta, &steps, &unit)?)
        } else {
            reads += 2 * (p - 1) + 1;
            sigma.whiten_matrix(&model.jacobian(&theta, &steps)?)
        };
        let norms: Vec<f64> =
            (0..p).map(|c| j.column(c).iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300)).collect();
        let gram = j.gram();
        let mut h = Matrix::zeros(p, p);
        for a in 0..p {
            for b in 0..p {
                h.set(a, b, gram.get(a, b) / (norms[a] * norms[b]));
            }
        }
        let g: Vec<f64> = j.mul_t_vec(&r).iter().zip(&norms).map(|(g, n)| g / n).collect();
        loop {
            let mut damped = h.clone();
            for a in 0..p {
                damped.set(a, a, damped.get(a, a) + lambda);
            }
            let Ok(l) = cholesky(&damped) else {
                lambda *= 5.0;
                if lambda > 1e12 {
                    break 'outer;
                }
                continue;
            };
            let z = solve_lower(&l, &g);
            let delta_n = solve_upper_t(&l, &z);
            let delta: Vec<f64> = delta_n.iter().zip(&norms).map(|(d, n)| d / n).collect();
            let trial = prior.clamp(&theta.iter().zip(&delta).map(|(t, d)| t + d).collect::<Vec<_>>());
            let (r_new, chi2_new, unit_new) = residual(&trial)?;
            reads += 1;
            if chi2_new < chi2 || (chi2_new == chi2 && delta.iter().all(|x| *x == 0.0)) {
                // The step actually taken (after clamping), in the Fisher norm.
                let taken: Vec<f64> = trial.iter().zip(&theta).map(|(a, b)| a - b).collect();
                let fisher_step: f64 = {
                    let mut s = 0.0;
                    for a in 0..p {
                        for b in 0..p {
                            s += taken[a] * norms[a] * h.get(a, b) * taken[b] * norms[b];
                        }
                    }
                    s
                };
                theta = trial;
                r = r_new;
                chi2 = chi2_new;
                unit = unit_new;
                let accepted_lambda = lambda;
                lambda = (lambda / 5.0).max(1e-12);
                // Only stop when the step was not artificially shrunk by heavy trust-region
                // damping inside a curved valley AND no free coordinate still has a large score.
                let grad_small = (0..p).all(|i| {
                    let on_low = theta[i] <= prior.low[i] && g[i] <= 0.0;
                    let on_high = theta[i] >= prior.high[i] && g[i] >= 0.0;
                    on_low || on_high || g[i].abs() < options.tolerance.sqrt()
                });
                if fisher_step < options.tolerance && accepted_lambda <= 1.0 && grad_small {
                    converged = true;
                    break 'outer;
                }
                break;
            }
            lambda *= 5.0;
            if lambda > 1e12 {
                let grad_small = (0..p).all(|i| {
                    let on_low = theta[i] <= prior.low[i] && g[i] <= 0.0;
                    let on_high = theta[i] >= prior.high[i] && g[i] >= 0.0;
                    on_low || on_high || g[i].abs() < options.tolerance.sqrt()
                });
                converged = grad_small;
                break 'outer;
            }
        }
    }
    let mut chi2_per_tower = Vec::new();
    let mut at = 0;
    for &n in model.counts() {
        chi2_per_tower.push(r[at..at + n].iter().map(|x| x * x).sum());
        at += n;
    }
    let at_bound = (0..p).map(|i| theta[i] <= prior.low[i] || theta[i] >= prior.high[i]).collect();
    Ok(Fit { theta, chi2, chi2_per_tower, iterations, converged, at_bound, reads })
}

/// Solves `Lᵀx = z` for lower-triangular `L`.
fn solve_upper_t(l: &Matrix, z: &[f64]) -> Vec<f64> {
    let n = l.rows;
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = z[i];
        for (k, &xk) in x.iter().enumerate().take(n).skip(i + 1) {
            s -= l.get(k, i) * xk;
        }
        x[i] = s / l.get(i, i);
    }
    x
}

/// The whole of baseline (a) for one data vector: the bank's best template, then [`refine`].
///
/// The start's mass is the profiled `M̂`, clamped into the prior. Returns the fit and the match.
///
/// # Errors
/// As [`refine`].
pub fn fit(
    model: &Model,
    bank: &Bank,
    whitened: &WhitenedBank,
    d: &[f64],
    sigma: &Sigma,
    prior: &Prior,
    options: Options,
) -> Result<(Fit, Match), InferError> {
    if d.len() != model.len() || sigma.len() != model.len() {
        return Err(InferError::Mismatch(format!(
            "data ({}) and Σ ({}) must match the model's {} data",
            d.len(),
            sigma.len(),
            model.len()
        )));
    }
    let target_w = match model.background() {
        Some(bg) => {
            let sub: Vec<f64> = d.iter().zip(bg).map(|(a, b)| a - b).collect();
            sigma.whiten(&sub)
        }
        None => sigma.whiten(d),
    };
    let found = whitened.best(&target_w);
    let mut start = vec![found.mass.max(prior.low[0])];
    start.extend_from_slice(&bank.points[found.index]);
    let fit = refine(model, d, sigma, &start, prior, options)?;
    Ok((fit, found))
}
