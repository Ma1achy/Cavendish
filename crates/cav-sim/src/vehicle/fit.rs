//! The fit that places a car's shell: four knobs against five numbers
//! (`docs/research/vehicles.md` §2.6, with the fourth knob the note said did not exist yet).
//!
//! The parts' masses are fixed (Argonne's shares), so the mass is the spec's by construction.
//! What is left is where the shell sits and how it is shaped:
//!
//! | Knob | Moves | Fitted to |
//! |---|---|---|
//! | `dx` | the shell along the car, m | the front axle fraction (a class mean) |
//! | `zs` | the shell's heights, factor | the centre height (a class mean of `h/roof`) |
//! | `ls` | the shell's length, factor | the pitch inertia (the 16-row regression `c M L²`) |
//! | `sill` | the share of the lower body carried in two low edge sills | the larger of the yaw and roll misses, each in units of its tolerance |
//!
//! The first three are solved exactly (Gauss–Newton on three residuals) for each `sill` on a grid
//! of 0.05 steps from 0 to 0.6; the `sill` is the one whose worse of (yaw miss / 4 %, roll miss /
//! 10 %) is least. **So for the cars the yaw and roll regressions are fitted, not held out**; what
//! is held out is the measured Yaris and Silverado ([`super::fixtures`]). Why a fourth knob and not
//! a wider shell: scaling the shell's width to match the roll target needs 1.16 to 1.24 times the
//! car's width (parts outside the width) and raises the yaw to +7 %; carrying mass in low sills
//! at the edge adds roll without adding the height spread, and keeps the width.
//!
//! **The shell is an inertia surrogate, not outline geometry.** `ls` (1.04 to 1.36) and `zs`
//! (1.10 to 1.24) stretch the shell past the spec's length and height: the parts reach 4 to 36 %
//! beyond the length and 10 to 24 % above the height ([`super::VehicleSpec::outline_excess`], held
//! by `fitted_shells_overshoot_the_outline_by_the_measured_amount`). Measured, the Argonne layout
//! with every part inside the outline (an experiment, not kept: shell trims inside the outline,
//! `zs` and `ls` at most 1, the powertrain and seats lifted up to 0.3 m, a share of the bumper
//! mass moved to the two ends) still misses the pitch regression by 2 to 14 % and the yaw by up
//! to 20 %, because a real car carries its mass farther from the centre than this part list does.
//! S6-23 (G1) builds the *drawn* body from profiles and will hold the outline; this table is what
//! the checker and the far read use.
//!
//! [`baked`] holds the answers; the test `refit_reproduces_the_baked_knobs` runs [`fit_car`]
//! again and holds the two together, so the constants cannot drift from the method.

use super::classes::{self, CarDims};
use super::{VehicleClass, mass_properties};

/// The four knobs of a car's layout ([`classes::car_parts`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    /// Shell shift along the car, metres (forward positive).
    pub dx: f64,
    /// Scale of the shell's heights.
    pub zs: f64,
    /// Scale of the shell's length.
    pub ls: f64,
    /// Share (0 to 1) of the lower body carried in two edge sills.
    pub sill: f64,
}

/// Bounds of `(dx, zs, ls)`.
pub const LOWER: [f64; 3] = [-0.6, 0.6, 0.6];
/// Upper bounds of `(dx, zs, ls)`.
pub const UPPER: [f64; 3] = [0.6, 1.5, 1.5];

/// V1's tolerance on the yaw inertia, relative.
pub const YAW_TOLERANCE: f64 = 0.04;
/// V1's tolerance on the roll inertia, relative.
pub const ROLL_TOLERANCE: f64 = 0.10;

/// The fitted knobs of a car class (see the module's note), `None` for a class that is not a car.
#[must_use]
pub fn baked(class: VehicleClass) -> Option<Knobs> {
    // Fitted by `fit_car`; `refit_reproduces_the_baked_knobs` holds them to it.
    let (dx, zs, ls, sill) = match class {
        VehicleClass::Hatchback => (-0.166_882, 1.101_860, 1.207_416, 0.30),
        VehicleClass::Saloon => (-0.077_515, 1.095_181, 1.126_815, 0.30),
        VehicleClass::Suv => (-0.453_127, 1.240_845, 1.035_719, 0.0),
        VehicleClass::ElectricHatchback => (-0.580_061, 1.126_866, 1.359_930, 0.35),
        VehicleClass::Supermini => (-0.245_155, 1.124_044, 1.280_391, 0.25),
        _ => return None,
    };
    Some(Knobs { dx, zs, ls, sill })
}

/// The three residuals of the exact fit: front fraction (absolute), centre height and pitch
/// radius of gyration over wheelbase (both relative).
fn residuals(d: &CarDims, k: &Knobs) -> [f64; 3] {
    let t = d.targets();
    let p = mass_properties(&classes::car_parts(d, k));
    let ky = (p.pitch() / p.mass).sqrt() / d.wheelbase;
    let ky_target = (t.pitch / d.kerb).sqrt() / d.wheelbase;
    [
        p.front_fraction(d.wheelbase) - t.front_fraction,
        (p.height() - t.cg_height) / t.cg_height,
        (ky - ky_target) / ky_target,
    ]
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m = [[0.0; 4]; 3];
    for i in 0..3 {
        m[i][..3].copy_from_slice(&a[i]);
        m[i][3] = b[i];
    }
    for c in 0..3 {
        let piv = (c..3).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[piv][c].abs() < 1e-300 {
            return None;
        }
        m.swap(c, piv);
        for r in 0..3 {
            if r != c {
                let f = m[r][c] / m[c][c];
                for k in c..4 {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
    }
    Some([m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]])
}

/// Solve `(dx, zs, ls)` for the three residuals at a given `sill`: Levenberg–Marquardt with a
/// finite-difference Jacobian, projected onto the bounds. Returns the knobs and the largest
/// residual left.
#[must_use]
pub fn fit_shell(d: &CarDims, sill: f64) -> (Knobs, f64) {
    let mk = |x: [f64; 3]| Knobs { dx: x[0], zs: x[1], ls: x[2], sill };
    let norm = |r: [f64; 3]| r.iter().map(|v| v * v).sum::<f64>();
    let mut x = [0.0, 1.0, 1.0];
    let mut lambda = 1e-3;
    let mut r = residuals(d, &mk(x));
    for _ in 0..200 {
        let mut j = [[0.0; 3]; 3];
        for c in 0..3 {
            let mut xp = x;
            xp[c] += 1e-6;
            let rp = residuals(d, &mk(xp));
            for i in 0..3 {
                j[i][c] = (rp[i] - r[i]) / 1e-6;
            }
        }
        let mut jtj = [[0.0; 3]; 3];
        let mut jtr = [0.0; 3];
        for a in 0..3 {
            for b in 0..3 {
                jtj[a][b] = (0..3).map(|i| j[i][a] * j[i][b]).sum();
            }
            jtr[a] = (0..3).map(|i| j[i][a] * r[i]).sum();
        }
        let mut improved = false;
        for _ in 0..30 {
            let mut a = jtj;
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += lambda * jtj[i][i].max(1e-12);
            }
            let Some(step) = solve3(a, [-jtr[0], -jtr[1], -jtr[2]]) else {
                lambda *= 10.0;
                continue;
            };
            let mut xn = [0.0; 3];
            for c in 0..3 {
                xn[c] = (x[c] + step[c]).clamp(LOWER[c], UPPER[c]);
            }
            let rn = residuals(d, &mk(xn));
            if norm(rn) < norm(r) {
                x = xn;
                r = rn;
                lambda = (lambda / 10.0).max(1e-12);
                improved = true;
                break;
            }
            lambda *= 10.0;
        }
        if !improved || norm(r) < 1e-28 {
            break;
        }
    }
    (mk(x), r.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

/// The yaw and roll misses of a layout against the regressions, relative.
#[must_use]
pub fn yaw_roll_misses(d: &CarDims, k: &Knobs) -> (f64, f64) {
    let t = d.targets();
    let p = mass_properties(&classes::car_parts(d, k));
    (p.yaw() / t.yaw - 1.0, p.roll() / t.roll - 1.0)
}

/// The whole fit: for each `sill` on the grid, the exact shell fit; the sill with the least
/// `max(|yaw miss| / 4 %, |roll miss| / 10 %)` wins (ties go to the smaller sill).
#[must_use]
pub fn fit_car(d: &CarDims) -> Knobs {
    let mut best: Option<(f64, Knobs)> = None;
    for i in 0..=12 {
        let sill = f64::from(i) * 0.05;
        let (k, _) = fit_shell(d, sill);
        let (yaw, roll) = yaw_roll_misses(d, &k);
        let score = (yaw.abs() / YAW_TOLERANCE).max(roll.abs() / ROLL_TOLERANCE);
        if best.is_none_or(|(s, _)| score < s - 1e-12) {
            best = Some((score, k));
        }
    }
    best.map_or(Knobs { dx: 0.0, zs: 1.0, ls: 1.0, sill: 0.0 }, |(_, k)| k)
}
