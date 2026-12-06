//! The likelihood toolkit: parameters to phases, the Jacobian, the Fisher matrix, the Cramér–Rao
//! bound and Vallisneri's check.
//!
//! For data `d = φ(θ) + n`, `n ~ N(0, Σ)`, the log-likelihood is `−½‖d − φ(θ)‖²_Σ` and the Fisher
//! matrix is `F = JᵀΣ⁻¹J` with `J = ∂φ/∂θ` (Kay 1993, Eq. 3.31 with Σ independent of θ). The bound
//! on any unbiased estimator of parameter `i` is `√[F⁻¹]ᵢᵢ`, never `1/√Fᵢᵢ`
//! (`docs/research/gradar-inference.md` §3.1).
//!
//! ## How φ is computed
//! By the engine's own read (`cav_sim::read::signal_of`) on the `f64` CPU path, of the scene with
//! the parametrised body in it. The phase is **linear in mass** (a sum over the body's matter), so
//! the read is made once for a body of 1 kg and scaled by `M`: [`Model::phase`] is `M·u(θ′)` with
//! `u` the unit-mass phase and `θ′` the other parameters. That makes the mass column of the
//! Jacobian exact (`φ/M`), and [`Model::mass_column_central`] — the engine's read at `M(1±h)` —
//! is the control that the read really is linear.
//!
//! The other columns are central differences of `u` at the steps of [`Model::default_steps`]
//! (10⁻⁴ m in position, 10⁻⁴ m/s in velocity). `f32` phases cannot do this
//! ([`Model::rounded_to_f32`] is the control): the derivative's error is `ε/h` and `f32`'s ε is
//! 6×10⁻⁸.

use crate::linalg::{Matrix, svd};
use crate::sigma::Sigma;
use crate::{InferError, MAX_PARAMETERS};
use cav_sim::SceneSpec;
use cav_sim::motion::Motion;
use cav_sim::read::{Shots, shots, signal_of};
use cav_sim::spec::BodySpec;

/// What a straight track's height is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Height {
    /// Known: the body is always at this height (metres), as for people and vehicles.
    Fixed(f64),
    /// A sixth parameter `z` (metres), as for lifts and animals underground.
    Free,
}

/// A parameter family: which spec paths θ maps onto and how.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    /// One body on a straight track at constant velocity, parameters at the reference time
    /// `t_ref`: `(mass, x0, y0, vx, vy)` and, with [`Height::Free`], `z`. Horizontal motion only
    /// (vz = 0). The speed must not be zero (the direction would be undefined).
    StraightTrack {
        /// The body's height.
        z: Height,
    },
    /// One body on a circular orbit about a fixed centre, parameters `(mass, f0, amplitude, tilt,
    /// phase)`. The orbit has radius `amplitude` and lies in the plane through the centre
    /// spanned by the x axis and `(0, cos tilt, sin tilt)`: tilt 0 is a horizontal circle, tilt 90°
    /// a vertical one in the plane x–z.
    Oscillator {
        /// The orbit's centre, metres.
        centre: [f64; 3],
    },
}

/// One parameter of a family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameter {
    /// Its name, as in the tables.
    pub name: &'static str,
    /// Its unit.
    pub unit: &'static str,
    /// The central-difference step, in its own unit; ignored for the mass, whose column is exact.
    pub step: f64,
}

/// The parametrised forward model of one window of one scene.
#[derive(Clone, Debug)]
pub struct Model {
    spec: SceneSpec,
    stage: SceneSpec,
    shots: Shots,
    family: Family,
    t_ref: f64,
    /// For each tower, the shots it took, in order: the layout of every phase vector.
    counts: Vec<usize>,
    /// The phase of the scene's own known matter and tones (`None` when the scene is empty).
    background: Option<Vec<f64>>,
    f32_phases: bool,
    /// Reads of the body at the Gauss rule's first level alone ([`Model::with_fixed_rule`]).
    fixed_rule: bool,
}

/// The Fisher matrix of one parameter point and what the SVD of its Jacobian says.
#[derive(Clone, Debug, PartialEq)]
pub struct Fisher {
    /// `F = JᵀΣ⁻¹J`, `P × P`, in the parameters' own units.
    pub matrix: Matrix,
    /// The Cramér–Rao bound on each parameter's standard deviation, `√[F⁻¹]ᵢᵢ`, in its own unit;
    /// infinite for a parameter that has weight in a null direction.
    pub crb: Vec<f64>,
    /// The singular values of the whitened Jacobian with unit-norm columns, largest first.
    pub singular_values: Vec<f64>,
    /// The normalised condition number of F: `(s_max / s_min)²` of those singular values. Scaling
    /// the columns to unit norm removes the units, which would otherwise make `cond(F)` a statement
    /// about the choice of metres or millimetres.
    pub condition: f64,
    /// The right singular vectors of the unit-norm Jacobian, as the columns, in the order of
    /// `singular_values`: the last is the least-determined direction, in normalised coordinates
    /// (parameter `j` divided by its column's norm).
    pub directions: Matrix,
    /// The columns' norms (whitened), which turn normalised coordinates back into the parameters'.
    pub norms: Vec<f64>,
    /// Whether the smallest singular value is below [`SINGULAR_BELOW`] of the largest: the
    /// parameters are not all determined.
    pub singular: bool,
}

/// A Jacobian whose smallest singular value is this fraction of its largest is called singular:
/// `F`'s condition is then above 10¹⁴, where the matrix carries no digits at `f64` precision.
pub const SINGULAR_BELOW: f64 = 1e-7;

impl Model {
    /// The model of `scene`'s timeline (its shots, the schedule with its loss and jitter
    /// included) for a body of `family`, whose parameters are those at `t_ref` (seconds). The
    /// scene's own bodies stay as a known background: they change the data, not the Jacobian.
    ///
    /// # Errors
    /// When the scene cannot be read.
    pub fn new(scene: &SceneSpec, family: Family, t_ref: f64) -> Result<Self, InferError> {
        // The model is matter alone: the scene's noise is the data's and Σ's, never the model's.
        let mut spec = scene.clone();
        cav_sim::noise::strip(&mut spec);
        let shots = shots(&spec).map_err(InferError::Read)?;
        let counts: Vec<usize> =
            (0..shots.towers()).map(|d| shots.taken_all(d).iter().filter(|t| **t).count()).collect();
        let mut stage = spec.clone();
        stage.room = None;
        stage.floor = None;
        stage.bodies.clear();
        stage.world = None;
        stage.materials.clear();
        stage.folders.clear();
        stage.injections.clear();
        let has_matter = spec.floor.is_some()
            || !spec.bodies.is_empty()
            || spec.world.is_some()
            || !spec.injections.is_empty();
        let background = if has_matter {
            let bg = taken_phases(&spec, &shots, false)?;
            bg.iter().any(|x| *x != 0.0).then_some(bg)
        } else {
            None
        };
        Ok(Self {
            spec,
            stage,
            shots,
            family,
            t_ref,
            counts,
            background,
            f32_phases: false,
            fixed_rule: false,
        })
    }

    /// The same model reading the body at the first level of the engine's Gauss rule only, without
    /// the audit's halvings: about a third of the nodes, so about three times faster. The reads
    /// differ from the audited ones by the rule's own error (bounded in `docs/slices/S11.md` §7,
    /// "Fix: `infer.baseline_attains_crb` under the watchdog"); data made and fitted by the same
    /// model share it. The scene's own background stays audited.
    #[must_use]
    pub fn with_fixed_rule(mut self) -> Self {
        self.fixed_rule = true;
        self
    }

    /// The same model with every phase rounded to `f32` before anything is done with it. For the
    /// control arms (B1, B2) only: it is what a GPU read would give.
    #[must_use]
    pub fn rounded_to_f32(mut self) -> Self {
        self.f32_phases = true;
        if let Some(bg) = &mut self.background {
            for v in bg {
                *v = f64::from(*v as f32);
            }
        }
        self
    }

    /// The phases of the scene's own known sources (excluding the parametrised body), if any.
    #[must_use]
    pub fn background(&self) -> Option<&[f64]> {
        self.background.as_deref()
    }

    /// The scene the model reads (without the parametrised body).
    #[must_use]
    pub fn scene(&self) -> &SceneSpec {
        &self.spec
    }

    /// The family.
    #[must_use]
    pub fn family(&self) -> Family {
        self.family
    }

    /// The reference time of the parameters, seconds.
    #[must_use]
    pub fn t_ref(&self) -> f64 {
        self.t_ref
    }

    /// How many data each tower contributes (its taken shots), in the towers' order.
    #[must_use]
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// When each datum is read out on the scene's clock (`cav_core::time::Time`), in the order of
    /// the phases: what a covariance in time (coloured noise, `t_i.since(t_j)`) is built from.
    #[must_use]
    pub fn readout_times(&self) -> Vec<cav_core::time::Time> {
        let mut out = Vec::with_capacity(self.len());
        for d in 0..self.shots.towers() {
            for k in 0..self.shots.count(d) {
                if self.shots.taken(d, k) {
                    out.push(self.shots.readout(d, k));
                }
            }
        }
        out
    }

    /// The number of data: every taken shot of every tower.
    #[must_use]
    pub fn len(&self) -> usize {
        self.counts.iter().sum()
    }

    /// Whether no shot is taken.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The parameters of the family, mass first.
    #[must_use]
    pub fn parameters(&self) -> Vec<Parameter> {
        let m = Parameter { name: "mass", unit: "kg", step: 0.0 };
        match self.family {
            Family::StraightTrack { z } => {
                let mut p = vec![
                    m,
                    Parameter { name: "x0", unit: "m", step: 1e-4 },
                    Parameter { name: "y0", unit: "m", step: 1e-4 },
                    Parameter { name: "vx", unit: "m/s", step: 1e-4 },
                    Parameter { name: "vy", unit: "m/s", step: 1e-4 },
                ];
                if z == Height::Free {
                    p.push(Parameter { name: "z", unit: "m", step: 1e-4 });
                }
                p
            }
            Family::Oscillator { .. } => vec![
                m,
                Parameter { name: "f0", unit: "Hz", step: 1e-7 },
                Parameter { name: "amplitude", unit: "m", step: 1e-5 },
                Parameter { name: "tilt", unit: "°", step: 1e-3 },
                Parameter { name: "phase", unit: "°", step: 1e-3 },
            ],
        }
    }

    /// The central-difference steps, one per parameter, in each parameter's unit (the mass's is 0).
    #[must_use]
    pub fn default_steps(&self) -> Vec<f64> {
        self.parameters().iter().map(|p| p.step).collect()
    }

    /// The body the parameters describe, of mass `mass`.
    fn body(&self, theta: &[f64], mass: f64) -> Result<BodySpec, InferError> {
        let p = self.parameters();
        if theta.len() != p.len() {
            return Err(InferError::BadParameters(format!(
                "{} parameters given, the family has {}",
                theta.len(),
                p.len()
            )));
        }
        if theta.iter().any(|x| !x.is_finite()) {
            return Err(InferError::BadParameters("a parameter is not finite".into()));
        }
        let motion = match self.family {
            Family::StraightTrack { z } => {
                let (x0, y0, vx, vy) = (theta[1], theta[2], theta[3], theta[4]);
                let z = match z {
                    Height::Fixed(z) => z,
                    Height::Free => theta[5],
                };
                let speed = vx.hypot(vy);
                if speed == 0.0 {
                    return Err(InferError::BadParameters("a straight track with speed 0".into()));
                }
                // Span well before 0 and well after `duration` so no shot's flight meets an end.
                let half = self.spec.duration.abs() + self.t_ref.abs() + 60.0;
                let from = [x0 - vx * half, y0 - vy * half, z];
                let to = [x0 + vx * half, y0 + vy * half, z];
                Motion::Pass { from, to, start: self.t_ref - half, speed }
            }
            Family::Oscillator { centre } => {
                let (f0, a, tilt, phase) = (theta[1], theta[2], theta[3], theta[4]);
                if f0 <= 0.0 {
                    return Err(InferError::BadParameters("an oscillator with frequency <= 0".into()));
                }
                if a <= 0.0 {
                    return Err(InferError::BadParameters("an oscillator with amplitude <= 0".into()));
                }
                let (sin, cos) = cav_core::trig::sin_cos_turns(tilt / 360.0);
                Motion::Circular {
                    centre,
                    u: [a, 0.0, 0.0],
                    v: [0.0, a * cos, a * sin],
                    frequency: f0,
                    phase,
                }
            }
        };
        Ok(BodySpec::moving("target", mass, motion))
    }

    /// The engine's read of `base_scene` with the parametrised body at `mass` added, radians.
    fn read_on(&self, base_scene: &SceneSpec, theta: &[f64], mass: f64) -> Result<Vec<f64>, InferError> {
        let mut spec = base_scene.clone();
        spec.bodies.push(self.body(theta, mass)?);
        if self.fixed_rule {
            cav_sim::read::with_fixed_rule(|| taken_phases(&spec, &self.shots, self.f32_phases))
        } else {
            taken_phases(&spec, &self.shots, self.f32_phases)
        }
    }

    /// The phases of a body of 1 kg on the track `theta[1..]` (`theta[0]` is ignored): `u(θ′)`,
    /// with the scene's own background excluded.
    ///
    /// # Errors
    /// For parameters the family cannot use, or a scene the read refuses.
    pub fn unit_phase(&self, theta: &[f64]) -> Result<Vec<f64>, InferError> {
        self.read_on(&self.stage, theta, 1.0)
    }

    /// The phases `φ(θ) = φ_bg + M·u(θ′)`: what every tower reads at every taken shot, tower
    /// after tower, radians, including any known background in [`Self::scene`]. A negative mass is
    /// allowed (the read is linear: it is the algebraic continuation Vallisneri's check steps
    /// into).
    ///
    /// # Errors
    /// For parameters the family cannot use, or a scene the read refuses.
    pub fn phase(&self, theta: &[f64]) -> Result<Vec<f64>, InferError> {
        let u = self.unit_phase(theta)?;
        let out: Vec<f64> = match &self.background {
            Some(bg) => u.into_iter().zip(bg).map(|(x, b)| b + x * theta[0]).collect(),
            None => u.into_iter().map(|x| x * theta[0]).collect(),
        };
        if self.f32_phases { Ok(out.into_iter().map(|v| f64::from(v as f32)).collect()) } else { Ok(out) }
    }

    /// [`Self::phase`] and the unit-mass phases `u(θ′)` it was made from (one read).
    ///
    /// # Errors
    /// As [`Self::phase`].
    pub fn phase_and_unit(&self, theta: &[f64]) -> Result<(Vec<f64>, Vec<f64>), InferError> {
        let u = self.unit_phase(theta)?;
        let out: Vec<f64> = match &self.background {
            Some(bg) => u.iter().zip(bg).map(|(x, b)| b + x * theta[0]).collect(),
            None => u.iter().map(|x| x * theta[0]).collect(),
        };
        let out = if self.f32_phases { out.into_iter().map(|v| f64::from(v as f32)).collect() } else { out };
        Ok((out, u))
    }

    /// The phases from the engine's read of [`Self::scene`] with a body of mass `theta[0]` itself
    /// (which must be positive), not scaled from 1 kg. The same as [`Self::phase`] to the read's
    /// own rounding; the difference is what B1 measures.
    ///
    /// # Errors
    /// As [`Self::phase`], and for a mass at or below zero.
    pub fn phase_by_the_read(&self, theta: &[f64]) -> Result<Vec<f64>, InferError> {
        if theta[0] <= 0.0 {
            return Err(InferError::BadParameters("the engine reads positive masses".into()));
        }
        self.read_on(&self.spec, theta, theta[0])
    }

    /// The Jacobian `J = ∂φ/∂θ` (`data × P`): the mass column exactly `φ/M`, the others central
    /// differences of the unit-mass phase at `steps` (one per parameter, in its unit; the mass's
    /// is ignored). `2(P − 1) + 1` reads.
    ///
    /// # Errors
    /// When `steps` is the wrong length or a step is not positive, `P` is past
    /// [`MAX_PARAMETERS`], or a read fails.
    pub fn jacobian(&self, theta: &[f64], steps: &[f64]) -> Result<Matrix, InferError> {
        let p = theta.len();
        if p > MAX_PARAMETERS {
            return Err(InferError::TooMany { what: "parameters", got: p, max: MAX_PARAMETERS });
        }
        if steps.len() != p {
            return Err(InferError::Mismatch(format!("{} steps for {p} parameters", steps.len())));
        }
        let mut columns = Vec::with_capacity(p);
        columns.push(self.unit_phase(theta)?);
        for j in 1..p {
            if !steps[j].is_finite() || steps[j] <= 0.0 {
                return Err(InferError::BadParameters(format!("the step of parameter {j} is not positive")));
            }
            let mut up = theta.to_vec();
            up[j] += steps[j];
            let mut down = theta.to_vec();
            down[j] -= steps[j];
            let (a, b) = (self.unit_phase(&up)?, self.unit_phase(&down)?);
            columns.push(a.iter().zip(&b).map(|(a, b)| theta[0] * (a - b) / (2.0 * steps[j])).collect());
        }
        Ok(Matrix::from_columns(&columns))
    }

    /// [`Self::jacobian`] with forward differences, given the unit-mass phases `unit` at `theta`
    /// (what [`Self::phase_and_unit`] returned): `P − 1` reads in place of `2(P − 1) + 1`. The
    /// mass column is the same exact `u(θ′)`; the others are `M (u(θ + h eⱼ) − u(θ)) / h`, whose
    /// error is `O(h)` against the central difference's `O(h²)`.
    ///
    /// # Errors
    /// As [`Self::jacobian`], and when `unit` is not the model's length.
    pub fn jacobian_forward(&self, theta: &[f64], steps: &[f64], unit: &[f64]) -> Result<Matrix, InferError> {
        let p = theta.len();
        if p > MAX_PARAMETERS {
            return Err(InferError::TooMany { what: "parameters", got: p, max: MAX_PARAMETERS });
        }
        if steps.len() != p || unit.len() != self.len() {
            return Err(InferError::Mismatch(format!(
                "{} steps for {p} parameters and {} unit phases for {} data",
                steps.len(),
                unit.len(),
                self.len()
            )));
        }
        let mut columns = Vec::with_capacity(p);
        columns.push(unit.to_vec());
        for j in 1..p {
            if !steps[j].is_finite() || steps[j] <= 0.0 {
                return Err(InferError::BadParameters(format!("the step of parameter {j} is not positive")));
            }
            let mut up = theta.to_vec();
            up[j] += steps[j];
            let a = self.unit_phase(&up)?;
            columns.push(a.iter().zip(unit).map(|(a, u)| theta[0] * (a - u) / steps[j]).collect());
        }
        Ok(Matrix::from_columns(&columns))
    }

    /// The mass column by central difference of the engine's own read at `M(1 ± relative)`: the
    /// control of B1 that the read is linear in mass. One column, `data` long.
    ///
    /// # Errors
    /// As [`Self::phase_by_the_read`].
    pub fn mass_column_central(&self, theta: &[f64], relative: f64) -> Result<Vec<f64>, InferError> {
        let h = theta[0] * relative;
        let (mut up, mut down) = (theta.to_vec(), theta.to_vec());
        up[0] += h;
        down[0] -= h;
        let (a, b) = (self.phase_by_the_read(&up)?, self.phase_by_the_read(&down)?);
        Ok(a.iter().zip(&b).map(|(a, b)| (a - b) / (2.0 * h)).collect())
    }

    /// The Fisher matrix at `theta` for noise `sigma`, its Cramér–Rao bounds and the SVD of the
    /// unit-norm-column whitened Jacobian.
    ///
    /// # Errors
    /// As [`Self::jacobian`], and when `sigma` is not [`Self::len`] data.
    pub fn fisher(&self, theta: &[f64], sigma: &Sigma) -> Result<Fisher, InferError> {
        let j = self.jacobian(theta, &self.default_steps())?;
        fisher_of(&j, sigma)
    }

    /// Vallisneri's consistency check: the largest `|log r|` on the Fisher matrix's 1σ ellipsoid,
    /// `½‖φ(θ+Δ) − φ(θ) − JΔ‖²_Σ` over the ellipsoid's `2P` principal-axis points
    /// `Δ = ±vᵢ/√λᵢ` (`gradar-inference.md` §3.1, Vallisneri 2008 eq. 47). It is the size of the
    /// signal's non-linearity over a 1σ error: above about 0.1 the Fisher bound is not
    /// self-consistent. `2P` further reads.
    ///
    /// # Errors
    /// As [`Self::fisher`]; and for a singular Fisher matrix (no ellipsoid), infinity is returned
    /// rather than an error.
    pub fn log_r_max(&self, theta: &[f64], sigma: &Sigma) -> Result<f64, InferError> {
        let j = self.jacobian(theta, &self.default_steps())?;
        let f = fisher_of(&j, sigma)?;
        if f.singular {
            return Ok(f64::INFINITY);
        }
        let base = self.phase(theta)?;
        let p = theta.len();
        let mut worst = 0.0_f64;
        for k in 0..p {
            // Axis k in the parameters' units: v_k / (s_k · norm_j), the 1σ semi-axis.
            let axis: Vec<f64> =
                (0..p).map(|i| f.directions.get(i, k) / (f.singular_values[k] * f.norms[i])).collect();
            for sign in [1.0, -1.0] {
                let delta: Vec<f64> = axis.iter().map(|a| sign * a).collect();
                let moved: Vec<f64> = theta.iter().zip(&delta).map(|(t, d)| t + d).collect();
                let phi = self.phase(&moved)?;
                let linear = j.mul_vec(&delta);
                let residual: Vec<f64> = (0..phi.len()).map(|i| phi[i] - base[i] - linear[i]).collect();
                worst = worst.max(0.5 * sigma.norm_sq(&residual));
            }
        }
        Ok(worst)
    }
}

/// Reads every taken shot's gradiometer phase of `spec` on `shots`, tower after tower.
fn taken_phases(spec: &SceneSpec, shots: &Shots, f32_phases: bool) -> Result<Vec<f64>, InferError> {
    let signal = signal_of(spec, shots).map_err(InferError::Read)?;
    let mut out = Vec::new();
    for d in 0..signal.towers {
        let values = signal.channel(d, cav_core::forward::Channel::Gradiometer);
        for (v, taken) in values.iter().zip(signal.taken(d)) {
            if *taken {
                out.push(if f32_phases { f64::from(*v as f32) } else { *v });
            }
        }
    }
    Ok(out)
}

/// The Fisher matrix and its SVD for a Jacobian `j` and noise `sigma`.
///
/// # Errors
/// When `sigma`'s length is not `j`'s rows.
pub fn fisher_of(j: &Matrix, sigma: &Sigma) -> Result<Fisher, InferError> {
    if sigma.len() != j.rows {
        return Err(InferError::Mismatch(format!(
            "Σ is of {} data and the Jacobian has {} rows",
            sigma.len(),
            j.rows
        )));
    }
    let w = sigma.whiten_matrix(j);
    let p = w.cols;
    let norms: Vec<f64> = (0..p).map(|c| w.column(c).iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
    let matrix = w.gram();
    if p == 0 || norms.iter().all(|n| !n.is_finite() || *n <= 0.0) {
        return Ok(Fisher {
            matrix,
            crb: vec![f64::INFINITY; p],
            singular_values: vec![0.0; p],
            condition: f64::INFINITY,
            directions: Matrix::identity(p),
            norms,
            singular: true,
        });
    }
    let unit = Matrix::from_columns(
        &(0..p)
            .map(|c| {
                if norms[c] > 0.0 {
                    w.column(c).iter().map(|x| x / norms[c]).collect()
                } else {
                    vec![0.0; w.rows]
                }
            })
            .collect::<Vec<Vec<f64>>>(),
    );
    let d = svd(&unit);
    let (smax, smin) = (d.s[0], d.s[p - 1]);
    let singular = smin <= SINGULAR_BELOW * smax;
    let condition = if smin <= 0.0 { f64::INFINITY } else { (smax / smin).powi(2) };
    // F̃⁻¹ = V S⁻² Vᵀ over the determined directions; F⁻¹ = C⁻¹ F̃⁻¹ C⁻¹.
    let determined: Vec<usize> = (0..p).filter(|&k| d.s[k] > SINGULAR_BELOW * smax).collect();
    let crb = (0..p)
        .map(|i| {
            if !norms[i].is_finite() || norms[i] <= 0.0 {
                return f64::INFINITY;
            }
            let null_weight: f64 =
                (0..p).filter(|k| !determined.contains(k)).map(|k| d.v.get(i, k).powi(2)).sum();
            if null_weight > 1e-6 {
                return f64::INFINITY;
            }
            let var: f64 = determined.iter().map(|&k| d.v.get(i, k).powi(2) / (d.s[k] * d.s[k])).sum();
            var.sqrt() / norms[i]
        })
        .collect();
    Ok(Fisher { matrix, crb, singular_values: d.s, condition, directions: d.v, norms, singular })
}
