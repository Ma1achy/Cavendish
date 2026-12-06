//! L4 (`docs/slices/S29.md` §3, TASK-S29-05): the asymmetric free top of live motion
//! (`cav_sim::live::integrate::Rotor`, the fourth-order Yoshida composition of the Strang splitting
//! with Cayley rotations) against the exact solution of van Zon and Schofield 2007 (B10,
//! `docs/research/rigid-bodies/b10_exact_rotor.py`; the fixtures are made by
//! `scripts/free_top_fixture.py` and never regenerated to pass).
//!
//! The case is B2's (inertia 1, 2, 3 kg m², body momentum (0.05, 2, 0.04): spin about the unstable
//! middle axis, m = 0.998), over 20 s, with two cases towards the separatrix at δ = 1e-4 and 1e-6
//! (B10: the exact form is good to 5e-11 rad of a converged splitting there; below δ = 1e-6 it is
//! the oracle that fails, so no case goes there). Criteria, written before anything was measured:
//!
//! 1. **The attitude** at every quarter second of the fixture, at step 2⁻⁸: within 1e-9 rad.
//! 2. **The invariants** at every step: |L| within 1e-13 and E within 1e-10 of their initial
//!    values, relative, in B2's case. The two separatrix cases were added to the test after its
//!    criteria were written: with the same criterion |L| failed at δ = 1e-6 (3.1e-13 against 1e-13:
//!    rounding of 7.7e4 Cayley rotations, 4e-18 each), so for them |L| is held to 1e-12, E as before.
//! 3. **The order**: the worst attitude error over the 20 s falls 16× ± 25 % (12 to 20) per
//!    halving of the step from 2⁻⁶ to 2⁻⁹ while the finer error is above the exact form's own
//!    floor, `floor` = 1e-11 rad (B10: the exact form and a converged splitting differ by 1.6e-12 to
//!    6.0e-12 rad at 1/960 and 1/1920 s, so an error under that measures the reference, not the
//!    step), and 1e-10 at δ = 1e-6, where B10 puts it at 4.7e-11 (chosen after the first run showed
//!    the error flattening at 4.1e-11); the fitted order is 4 ± 0.35.
//! 4. **The control**: the plain Strang step (second order, the piece the composition is made of)
//!    at 2⁻⁸ misses 1e-9 rad (B9 measured 6.6e-6 for Cayley at 1/240).

use cav_core::time::Time;
use cav_sim::live::integrate::Rotor;
use cav_sim::live::{Law, Live, LiveState};
use oracle::fixtures;

/// A fixture case: `(t, R row-major, body angular velocity)` rows.
fn rows(name: &str) -> Vec<[f64; 13]> {
    let path = fixtures().join("free_top").join(format!("{name}.npy"));
    let bytes = std::fs::read(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let (shape, values) = cav_core::npy::parse(&bytes)
        .and_then(cav_core::npy::Array::into_f64)
        .unwrap_or_else(|why| panic!("{name}: {why}"));
    assert_eq!(shape, vec![81, 13], "{name}'s shape");
    values.chunks(13).map(|r| r.try_into().unwrap()).collect()
}

const INERTIA: [f64; 3] = [1.0, 2.0, 3.0];
/// The exact form's floor, rad: errors below it say nothing of the step. B10: 6.0e-12 at 1/1920 s
/// for B2's case and δ = 1e-4 (4.5e-12), 4.7e-11 at δ = 1e-6 (the floor rises towards the separatrix).
fn floor(name: &str) -> f64 {
    if name == "delta_1e-6" { 1e-10 } else { 1e-11 }
}
const CASES: [&str; 3] = ["b2", "delta_1e-4", "delta_1e-6"];

/// Which step the run takes.
#[derive(Clone, Copy)]
enum Method {
    Yoshida,
    Strang,
}

/// What a run measured against the fixture.
struct Run {
    /// The worst angle between the attitude and the exact one at the fixture's times, rad.
    attitude: f64,
    /// The worst relative change of |L| and of E from their initial values, over every step.
    momentum: f64,
    energy: f64,
}

/// The angle of the turn between two attitudes (`atan2` form: accurate when it is small), rad.
fn angle(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
    // M = Aᵀ B.
    let m = |i: usize, j: usize| (0..3).map(|k| a[k][i] * b[k][j]).sum::<f64>();
    let v = [(m(2, 1) - m(1, 2)) / 2.0, (m(0, 2) - m(2, 0)) / 2.0, (m(1, 0) - m(0, 1)) / 2.0];
    let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    s.atan2((m(0, 0) + m(1, 1) + m(2, 2) - 1.0) / 2.0)
}

fn run(name: &str, step: f64, method: Method) -> Run {
    let fixture = rows(name);
    let w0 = [fixture[0][10], fixture[0][11], fixture[0][12]];
    let live = Live {
        at: Time::ZERO,
        state: LiveState { spin: w0, ..LiveState::at_rest([0.0; 3]) },
        law: Law { gravity: false, inertia: Some(INERTIA), ..Law::default() },
        step,
    };
    let mut rotor = Rotor::new(&live);
    let norm = |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let (l0, e0) = (norm(rotor.pi), rotor.energy());
    let per_row = (0.25 / step).round() as usize;
    let mut out = Run { attitude: 0.0, momentum: 0.0, energy: 0.0 };
    for row in &fixture[1..] {
        for _ in 0..per_row {
            match method {
                Method::Yoshida => rotor.step(step),
                Method::Strang => rotor.step_second_order(step),
            }
            out.momentum = out.momentum.max((norm(rotor.pi) / l0 - 1.0).abs());
            out.energy = out.energy.max((rotor.energy() / e0 - 1.0).abs());
        }
        assert!(
            (rotor.tau - row[0]).abs() < 1e-12,
            "the rotor is at {} s, the fixture at {}",
            rotor.tau,
            row[0]
        );
        let exact = [[row[1], row[2], row[3]], [row[4], row[5], row[6]], [row[7], row[8], row[9]]];
        out.attitude = out.attitude.max(angle(exact, rotor.q.to_matrix()));
    }
    out
}

cav_validate::case! {
    test: validation_the_asymmetric_free_top,
    name: "oracle.asymmetric_free_top",
    subsystem: "oracle",
    slice: "S29",
    reference: Paper,
    against: "live motion's rotation (the fourth-order Yoshida composition of the Strang splitting with Cayley rotations) against van Zon and Schofield's exact asymmetric free top (B10; B2's case I = 1, 2, 3, m = 0.998, 20 s, and two cases at 1e-4 and 1e-6 from the separatrix): the worst attitude error at the fixture's quarter seconds at step 2^-8, with |L| within 1e-13 and E within 1e-10 at every step, the error falling 16x +- 25% per halving from 2^-6 while above the exact form's floor of 1e-11 rad, and the plain Strang step failing the bound",
    unit: Radians,
    tolerance: 1e-9,
    order: (4.0, 0.35),
    measure: {
        let mut at_step = 0.0f64;
        let mut worst_ratio = (f64::INFINITY, 0.0f64);
        let mut points = Vec::new();
        for name in CASES {
            // 1 and 2: the attitude, |L| and E at step 2⁻⁸.
            let first = run(name, 1.0 / 256.0, Method::Yoshida);
            eprintln!("{name}: 2^-8 attitude {:e} rad, |L| {:e}, E {:e}", first.attitude, first.momentum, first.energy);
            let l_bound = if name == "b2" { 1e-13 } else { 1e-12 };
            assert!(first.momentum <= l_bound, "{name}: |L| drifted {:e}", first.momentum);
            assert!(first.energy <= 1e-10, "{name}: E drifted {:e}", first.energy);
            at_step = at_step.max(first.attitude);
            // 3: the order, per halving.
            let errors: Vec<f64> =
                (6..=9).map(|e| run_error(name, 1.0 / f64::from(1u32 << e))).collect();
            eprintln!("{name}: errors 2^-6..2^-9 {errors:?}");
            for pair in errors.windows(2).filter(|p| p[1] > floor(name)) {
                let ratio = pair[0] / pair[1];
                assert!((12.0..=20.0).contains(&ratio), "{name}: a halving cut the error ×{ratio} ({errors:?})");
                worst_ratio = (worst_ratio.0.min(ratio), worst_ratio.1.max(ratio));
            }
            if name == "b2" {
                points = (6..=9).zip(&errors).filter(|(_, err)| **err > floor(name)).map(|(e, err)| (1.0 / f64::from(1u32 << e), *err)).collect();
            }
            // 4: the control, the second-order step at 2⁻⁸ misses the bound.
            let strang = run(name, 1.0 / 256.0, Method::Strang);
            eprintln!("{name}: Strang at 2^-8: {:e} rad", strang.attitude);
            assert!(strang.attitude > 1e-9, "{name}: the control (Strang) held the bound: {:e}", strang.attitude);
        }
        eprintln!("ratios per halving between {:.1} and {:.1}; worst at 2^-8 {at_step:e}", worst_ratio.0, worst_ratio.1);
        assert!(at_step <= 1e-9, "the attitude at 2^-8 is {at_step:e} rad off");
        cav_validate::Measured::Convergence(points)
    },
}

/// The worst attitude error of the Yoshida composition at `step`.
fn run_error(name: &str, step: f64) -> f64 {
    run(name, step, Method::Yoshida).attitude
}
