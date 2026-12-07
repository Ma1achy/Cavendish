//! The CRB table: the bound, the baseline's errors against it, and the walker scenes they are
//! measured on (`docs/slices/S11.md` §2, B4, T6).
//!
//! A [`Study`] fixes one scene (a walker past the array), one noise level and a number of noise
//! draws. [`Study::run`] computes the Fisher matrix, the bound and \|log r\| at the truth; builds the
//! template bank once; then for each draw `k` adds the keyed noise `Σ^½·z(k)` to the noise-free
//! phase, fits it with baseline (a), and keeps the error. The result is a [`Row`]: per parameter
//! the CRB, the RMSE, the bias and their ratios; the coverage of the 68 % Fisher ellipsoid; and
//! what it cost. [`markdown`] lays rows out as the CRB table of `docs/ml/benchmarks.md`.
//!
//! Draw `k`'s noise depends only on `(seed, k)`, so a study gives the same rows on any number of
//! threads.

use crate::baseline::{
    Axis, Bank, BankSpec, Fit, Match, Options, Prior, WhitenedBank, fit, parallel_map, refine,
};
use crate::likelihood::{Family, Fisher, Height, Model, fisher_of};
use crate::sigma::Sigma;
use crate::stats::{ONE_SIGMA, chi2_quantile};
use crate::{InferError, normal};
use cav_sim::SceneSpec;
use web_time::Instant;

/// The stream of keyed numbers the studies draw noise from (distinct from the cadence's two).
pub const STREAM_STUDY_NOISE: u64 = 0x1f_0001;

/// The two instrument presets the studies run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// AION-10: a 10.1 m tower, 5 m between interferometers, a 2 s cycle.
    Aion10,
    /// AICE 140 m: T = 2.5 s, a 5 s cycle.
    Aice,
}

impl Preset {
    /// Its name on the command line (`aion10`, `aice`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Aion10 => "aion10",
            Self::Aice => "aice",
        }
    }

    /// The instrument.
    ///
    /// # Panics
    /// Never: both presets are built in.
    #[must_use]
    pub fn instrument(self) -> cav_sim::InstrumentSpec {
        cav_sim::presets::load(self.name()).expect("built-in preset")
    }
}

/// Which towers the walker scene has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Towers {
    /// The default array: a centre tower and four 4 m from it on a cross.
    Five,
    /// The centre tower alone (B3: blind to rotation about it).
    One,
}

/// An empty scene (no bodies, no room) of the given instrument and towers, `duration` seconds
/// long: the stage a [`Model`] puts its walker on.
#[must_use]
pub fn walker_scene(preset: Preset, towers: Towers, duration: f64) -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.name = "walker".into();
    scene.room = None;
    scene.duration = duration;
    scene.array.instrument = preset.instrument();
    if towers == Towers::One {
        scene.array.towers.truncate(1);
    }
    scene
}

/// One walker study: where the body walks, how noisy the data are, how many draws.
#[derive(Clone, Debug)]
pub struct Study {
    /// The instrument.
    pub preset: Preset,
    /// The closest approach to the centre tower, metres: the walker is at `(0, y0)` at the
    /// window's centre and walks along x.
    pub y0: f64,
    /// Its mass, kilograms.
    pub mass: f64,
    /// Its speed, m/s.
    pub speed: f64,
    /// Its height, metres.
    pub height: f64,
    /// The window's length, seconds.
    pub duration: f64,
    /// The noise on each shot, radians (white).
    pub sigma: f64,
    /// How many noise draws.
    pub draws: usize,
    /// The study's seed for its noise.
    pub seed: u64,
    /// Threads for the bank and the draws.
    pub threads: usize,
    /// Whether to refit each draw from the truth too, to count the bank's misses (B5).
    pub compare_truth_start: bool,
    /// The bank's grid, or `None` for [`Study::default_bank`].
    pub bank: Option<BankSpec>,
    /// The noise's covariance when it is not white at `sigma` (B6's coloured and shared noise):
    /// one entry per datum of the model. The draws are `Σ^½·z` and the baseline whitens by it.
    pub noise: Option<Sigma>,
    /// Whether to read every template, datum and Jacobian at the first level of the engine's
    /// Gauss rule ([`Model::with_fixed_rule`]) and to fit with forward-difference Jacobians
    /// ([`Options::forward_jacobian`]): about 6× faster. Off for the CRB table; on for the
    /// validation case B4, which checks the rule's error at its truth first.
    pub fast: bool,
}

impl Study {
    /// The walker of B4: 75 kg at 1 m/s and 1 m high, a 60 s window, the baseline noise model of
    /// `plan/VALIDATION-AND-RESEARCH.md` (10⁻⁴ rad/√Hz, i.e. 10⁻⁴/√cycle per shot).
    #[must_use]
    pub fn walker(preset: Preset, y0: f64) -> Self {
        let cycle = preset.instrument().cycle;
        Self {
            preset,
            y0,
            mass: 75.0,
            speed: 1.0,
            height: 1.0,
            duration: 60.0,
            sigma: 1e-4 / cycle.sqrt(),
            draws: 500,
            seed: 20_261_203,
            threads: 1,
            compare_truth_start: false,
            bank: None,
            noise: None,
            fast: false,
        }
    }

    /// The truth, `(M, x0, y0, vx, vy)` at the window's centre.
    #[must_use]
    pub fn truth(&self) -> Vec<f64> {
        vec![self.mass, 0.0, self.y0, self.speed, 0.0]
    }

    /// The default walker bank: 13 × 17 × 5 × 5 = 5,525 templates over a corridor outside the
    /// `10 m × 10 m` instrument room (`x0 ∈ [-8.6, 9.4]` m at 1.5 m spacing, `y0` log-spaced on
    /// `[5.2, 65.2]` m across the `5–60` m benchmark range of `docs/slices/S11.md` §2 at a 1.171×
    /// ratio, `vx ∈ [-0.28, 2.12]` m/s at 0.6 m/s spacing, `vy ∈ [-0.72, 0.88]` m/s at 0.4 m/s
    /// spacing). Log-spacing in `y0` matches the `dy/y` Fisher metric of an `r⁻³` gradiometer
    /// (`gradar-inference.md` §2.4) without touching [`Study::truth`], and every benchmark truth
    /// (`0`, `8..60` m, `1` and `0` m/s) sits strictly between grid points. Every axis has
    /// `count − 1` a power-of-two multiple of 4 (`12, 16, 4, 4`), so `coarser(4)` (`4 × 5 × 2 × 2
    /// = 80` templates) has 4× the step on every axis.
    #[must_use]
    pub fn default_bank(&self) -> BankSpec {
        Self::walker_bank()
    }

    /// The truth-independent template bank for a walker passing outside the array room in a 60 s
    /// window.
    #[must_use]
    pub fn walker_bank() -> BankSpec {
        BankSpec {
            axes: vec![
                Axis::linear(-8.6, 9.4, 13),
                Axis::log(5.2, 65.2, 17),
                Axis::linear(-0.28, 2.12, 5),
                Axis::linear(-0.72, 0.88, 5),
            ],
        }
    }

    /// The optimal signal-to-noise ratio `‖φ(θ_true)‖_Σ` at the truth (one forward read).
    ///
    /// # Errors
    /// When the scene cannot be read or `noise` has the wrong length.
    pub fn snr(&self) -> Result<f64, InferError> {
        let model = self.model()?;
        let sigma = self.noise.clone().unwrap_or_else(|| Sigma::white(model.len(), self.sigma));
        if sigma.len() != model.len() {
            return Err(InferError::Mismatch(format!(
                "Σ is of {} data, the model has {}",
                sigma.len(),
                model.len()
            )));
        }
        let phi = model.phase(&self.truth())?;
        Ok(sigma.norm_sq(&phi).sqrt())
    }

    /// The prior box of the fit: mass 0–5000 kg, positions within ±150 m, velocities within ±5 m/s.
    #[must_use]
    pub fn prior(&self) -> Prior {
        Prior { low: vec![0.0, -150.0, -150.0, -5.0, -5.0], high: vec![5000.0, 150.0, 150.0, 5.0, 5.0] }
    }

    /// The model of the study's scene.
    ///
    /// # Errors
    /// When the scene cannot be read.
    pub fn model(&self) -> Result<Model, InferError> {
        let scene = walker_scene(self.preset, Towers::Five, self.duration);
        let model =
            Model::new(&scene, Family::StraightTrack { z: Height::Fixed(self.height) }, 0.5 * self.duration)?;
        Ok(if self.fast { model.with_fixed_rule() } else { model })
    }
}

/// What a study found.
#[derive(Clone, Debug)]
pub struct Row {
    /// The instrument.
    pub preset: Preset,
    /// The closest approach, metres.
    pub y0: f64,
    /// The optimal signal-to-noise ratio `‖φ‖_Σ` at the truth.
    pub snr: f64,
    /// Vallisneri's largest \|log r\| on the 1σ ellipsoid.
    pub log_r: f64,
    /// The parameters' names and units, mass first.
    pub parameters: Vec<(&'static str, &'static str)>,
    /// The truth.
    pub truth: Vec<f64>,
    /// The Cramér–Rao bound on each parameter, `√[F⁻¹]ᵢᵢ`.
    pub crb: Vec<f64>,
    /// The bound with σ/2: the wrong Fisher matrix of B4's control.
    pub crb_half_sigma: Vec<f64>,
    /// The fit's RMSE about the truth, per parameter.
    pub rmse: Vec<f64>,
    /// The fit's mean error, per parameter.
    pub bias: Vec<f64>,
    /// Draws whose error lies inside the 68 % Fisher ellipsoid, as a fraction.
    pub coverage: f64,
    /// Draws whose iteration stopped by its rule.
    pub converged: usize,
    /// Draws that ended on an edge of the prior box in some parameter.
    pub on_the_box: usize,
    /// How many draws.
    pub draws: usize,
    /// Draws whose fit from the bank's best was worse than the fit from the truth (only with
    /// `compare_truth_start`).
    pub bank_misses: Option<usize>,
    /// The mean of the per-tower χ² over draws, per tower, against the number of data each has.
    pub chi2_per_tower: Vec<f64>,
    /// The data each tower has.
    pub counts: Vec<usize>,
    /// Seconds spent building the bank, on Fisher and \|log r\|, and fitting all draws.
    pub seconds: Shares,
    /// Templates in the bank.
    pub templates: usize,
    /// Forward reads made per draw on average.
    pub reads_per_draw: f64,
}

/// Where a study's time went, seconds (wall clock).
#[derive(Clone, Copy, Debug, Default)]
pub struct Shares {
    /// Reading the bank's templates.
    pub bank: f64,
    /// The Fisher matrix and \|log r\| at the truth (`2P + 1` and `2P` reads).
    pub fisher: f64,
    /// Matched filter and Gauss–Newton over all draws.
    pub fit: f64,
}

impl Row {
    /// RMSE over the CRB, per parameter.
    #[must_use]
    pub fn ratio(&self) -> Vec<f64> {
        self.rmse.iter().zip(&self.crb).map(|(r, c)| r / c).collect()
    }

    /// RMSE over the σ/2 bound, per parameter: B4's control.
    #[must_use]
    pub fn ratio_half_sigma(&self) -> Vec<f64> {
        self.rmse.iter().zip(&self.crb_half_sigma).map(|(r, c)| r / c).collect()
    }

    /// |bias| over the CRB, per parameter.
    #[must_use]
    pub fn bias_ratio(&self) -> Vec<f64> {
        self.bias.iter().zip(&self.crb).map(|(b, c)| b.abs() / c).collect()
    }
}

impl Study {
    /// Runs the study: Fisher, bound and \|log r\| at the truth, the bank, then every draw.
    ///
    /// # Errors
    /// For a scene or a bank that cannot be read, or a bank past its bound.
    pub fn run(&self) -> Result<Row, InferError> {
        let model = self.model()?;
        let truth = self.truth();
        let params = model.parameters();
        let sigma = self.noise.clone().unwrap_or_else(|| Sigma::white(model.len(), self.sigma));
        if sigma.len() != model.len() {
            return Err(InferError::Mismatch(format!(
                "Σ is of {} data, the model has {}",
                sigma.len(),
                model.len()
            )));
        }
        let clock = Instant::now();
        let jacobian = model.jacobian(&truth, &model.default_steps())?;
        let fisher: Fisher = fisher_of(&jacobian, &sigma)?;
        let half = fisher_of(&jacobian, &sigma.scaled(0.5))?;
        let log_r = model.log_r_max(&truth, &sigma)?;
        let t_fisher = clock.elapsed().as_secs_f64();
        let phi = model.phase(&truth)?;
        let snr = sigma.norm_sq(&phi).sqrt();
        let clock = Instant::now();
        let spec = self.bank.clone().unwrap_or_else(|| self.default_bank());
        let bank = Bank::build(&model, &spec, self.threads)?;
        let whitened = WhitenedBank::new(&bank, &sigma)?;
        let t_bank = clock.elapsed().as_secs_f64();
        let prior = self.prior();
        let options = Options { forward_jacobian: self.fast, ..Options::default() };
        let quantile = chi2_quantile(ONE_SIGMA, truth.len());
        let draws: Vec<usize> = (0..self.draws).collect();
        let clock = Instant::now();
        let run_one = |k: &usize| -> Result<(Fit, Match, Option<Fit>), InferError> {
            let n = model.len() as u64;
            let z: Vec<f64> =
                (0..n).map(|i| normal(self.seed, STREAM_STUDY_NOISE, *k as u64 * n + i)).collect();
            let data: Vec<f64> = phi.iter().zip(sigma.colour(&z)).map(|(a, b)| a + b).collect();
            let (f, m) = fit(&model, &bank, &whitened, &data, &sigma, &prior, options)?;
            let from_truth = if self.compare_truth_start {
                Some(refine(&model, &data, &sigma, &truth, &prior, options)?)
            } else {
                None
            };
            Ok((f, m, from_truth))
        };
        let results = parallel_map(&draws, self.threads, run_one)?;
        let t_fit = clock.elapsed().as_secs_f64();
        let p = truth.len();
        let n = results.len() as f64;
        let mut sum = vec![0.0; p];
        let mut sum_sq = vec![0.0; p];
        let mut inside = 0;
        let mut converged = 0;
        let mut on_the_box = 0;
        let mut misses = 0;
        let mut reads = 0;
        let mut chi2_towers = vec![0.0; model.counts().len()];
        for (f, _, from_truth) in &results {
            let err: Vec<f64> = f.theta.iter().zip(&truth).map(|(a, b)| a - b).collect();
            for i in 0..p {
                sum[i] += err[i];
                sum_sq[i] += err[i] * err[i];
            }
            // ΔθᵀFΔθ ≤ χ²ₚ(0.683): the 68 % ellipsoid.
            let mut q = 0.0;
            for a in 0..p {
                for b in 0..p {
                    q += err[a] * fisher.matrix.get(a, b) * err[b];
                }
            }
            if q <= quantile {
                inside += 1;
            }
            converged += usize::from(f.converged);
            on_the_box += usize::from(f.at_bound.iter().any(|b| *b));
            reads += f.reads;
            for (t, c) in chi2_towers.iter_mut().zip(&f.chi2_per_tower) {
                *t += c / n;
            }
            if let Some(g) = from_truth
                && f.chi2 > g.chi2 + 1e-6 * g.chi2.abs().max(1.0)
            {
                misses += 1;
            }
        }
        Ok(Row {
            preset: self.preset,
            y0: self.y0,
            snr,
            log_r,
            parameters: params.iter().map(|q| (q.name, q.unit)).collect(),
            truth,
            crb: fisher.crb,
            crb_half_sigma: half.crb,
            rmse: sum_sq.iter().map(|s| (s / n).sqrt()).collect(),
            bias: sum.iter().map(|s| s / n).collect(),
            coverage: f64::from(inside) / n,
            converged,
            on_the_box,
            draws: results.len(),
            bank_misses: self.compare_truth_start.then_some(misses),
            chi2_per_tower: chi2_towers,
            counts: model.counts().to_vec(),
            seconds: Shares { bank: t_bank, fisher: t_fisher, fit: t_fit },
            templates: bank.len(),
            reads_per_draw: reads as f64 / n,
        })
    }
}

/// Whether a row is in the regime the exit criterion gates: \|log r\| ≤ 0.1 at the truth.
#[must_use]
pub fn gated(row: &Row) -> bool {
    row.log_r <= 0.1
}

/// The CRB table as Markdown, one block per instrument: per scene the optimal SNR, \|log r\|, the
/// bound, the baseline's RMSE over it and \|bias\| over it for each parameter, and the 68 %
/// coverage. Rows past \|log r\| = 0.1 are marked: reported, not gated. The learned model's
/// columns are `—` until TASK-S11-16 fills them.
#[must_use]
pub fn markdown(rows: &[Row]) -> String {
    let mut out = String::new();
    for preset in [Preset::Aion10, Preset::Aice] {
        let these: Vec<&Row> = rows.iter().filter(|r| r.preset == preset).collect();
        if these.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "### {}\n\n",
            match preset {
                Preset::Aion10 => "AION-10",
                Preset::Aice => "AICE 140 m",
            }
        ));
        out.push_str("| y₀ (m) | SNR | \\|log r\\| | gate | CRB σ (M kg, x₀ m, y₀ m, vₓ m/s, v_y m/s) | RMSE/CRB | \\|bias\\|/CRB | 68 % coverage | model RMSE/CRB | model coverage |\n");
        out.push_str("|---|---|---|---|---|---|---|---|---|---|\n");
        for r in these {
            let join =
                |v: Vec<f64>, f: &dyn Fn(f64) -> String| v.into_iter().map(f).collect::<Vec<_>>().join(", ");
            out.push_str(&format!(
                "| {} | {:.0} | {:.3} | {} | {} | {} | {} | {:.2} | — | — |\n",
                r.y0,
                r.snr,
                r.log_r,
                if gated(r) { "gated" } else { "reported" },
                join(r.crb.clone(), &|x| format!("{x:.3e}")),
                join(r.ratio(), &|x| format!("{x:.2}")),
                join(r.bias_ratio(), &|x| format!("{x:.2}")),
                r.coverage,
            ));
        }
        out.push('\n');
    }
    out
}
