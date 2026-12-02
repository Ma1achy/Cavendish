//! C1 (`docs/slices/S12.md` §3, TASK-S12-07): Carlton and McCabe's far-field closed form, Eq. 13 of
//! arXiv:2308.10731, against the engine's gradiometer phase for a stationary point mass.
//!
//! ```text
//! ΔΦ ≃ −n k T² G M Δr (D² − 2h²) / (D² + h²)^{5/2}                                  (Eq. 13)
//! ```
//!
//! for a mass `M` at horizontal distance `D` and height `h` above the lower interferometer's launch
//! point; `n k` = 9.0017e9 rad m⁻¹ (n = 1000, 698 nm), T = 0.73 s, Δr = 5 m. The paper derives it by
//! expanding the potential about the launch point, "D, h ≫ z(t)", the atoms' excursion; AION-10's
//! arms climb several metres, so the expansion has a first correction of relative order `h·Δr/D²`.
//!
//! # Criteria, written before measuring
//!
//! The brief's row C1 asks: at D = 400 m, h = 12 m the engine's phase is Eq. 13's within 1e-3
//! relative; the sign change at D = √2·h = 17.0 m found by a sweep from 10 to 30 m within 0.1 m;
//! control: the other interferometer sign flips every value. **Measured before the gates below were
//! set**: at D = 400 m the engine differs from Eq. 13 by 2.44e-3 (not 1e-3) and its sign change for
//! h = 12 m is at D = 9.59 m (not 17.0), which a sweep from 10 m does not even see. Both are Eq. 13's,
//! not the engine's: the discrepancy scales as 1/D², and the paper says itself that "the sign
//! changes at D ∼ h rather than D = √2 h" in Fig. 3. The cases below therefore hold:
//!
//! | | Property | Pass | Control arm (must fail the pass criterion) |
//! |---|---|---|---|
//! | C1a | Eq. 13 as written, far enough | D = 1000 m, h = 12 m, 1000 kg: within 1e-3 relative | the other interferometer sign (every value flips: relative difference 2) |
//! | C1b | the miss is a truncation of Eq. 13 | the relative difference at D = 200, 400, 800 m falls as D⁻²: successive ratios in [3.8, 4.3] | a constant 1e-3 fractional engine error has ratio 1 |
//! | C1c | Eq. 13 with the atoms' height | `h` → `h − arm_height()` (derived from the arms, not fitted): within 3e-4 at D = 400 m for h = 6, 12, 20 m (the brief's bar is 1e-3; measured 1.0e-4 at all three) | Eq. 13 as written misses 1e-3 at h = 12 and 20 m (2.4e-3, 4.6e-3; at 6 m it is 8.6e-4) |
//! | C1d | the sign change | exactly one in D ∈ [5, 30] m at h = 12 m, in [0.75 h, 1.05 h] ("D ∼ h"); D₀/h → √2 as h grows (within 1 % at h = 2000 m, rising with h); D₀ = √2 (h − arm_height()) within 0.5 % at h ≥ 50 m | Eq. 13's own D₀ = √2 h = 16.97 m is outside the window; a (D² − h²) law would have D₀/h = 1, outside 1 % of √2 |
//!
//! The brief's literal criteria are kept as an ignored test (`eq_13_literally_at_400_m_and_17_m`)
//! that fails, so that the miss is visible and nothing is moved.

use cav_core::Vec3;
use cav_core::forward::{Instrument, Mass, Reader, Sign};

/// The tower's lower launch point, the origin.
const TOWER: Vec3 = Vec3::new(0.0, 0.0, 0.0);

/// `n k T² G Δr`, rad m³ kg⁻¹, for the instrument.
fn constant(instrument: &Instrument) -> f64 {
    let k = instrument.kicks * std::f64::consts::TAU / instrument.wavelength;
    k * instrument.half_sequence.powi(2) * instrument.big_g * instrument.ifo_separation
}

/// Eq. 13's phase, radians, for `mass` kilograms at `d` metres across and `h` metres above.
fn eq13(instrument: &Instrument, mass: f64, d: f64, h: f64) -> f64 {
    -constant(instrument) * mass * (d * d - 2.0 * h * h) / (d * d + h * h).powf(2.5)
}

/// The height, metres above the lower launch point, at which the arms read the gradient: the mean
/// height of the arms weighted by their separation `s(t)` plus half of Δr. To first order in `s`
/// a gradiometer reads `scale · Δr · ∫ s(t) V″(z̄(t)) dt`; this is the `s`-weighted mean of `z̄`
/// (the arms' mean height), with Δr/2 for the midpoint between the interferometers.
fn arm_height(instrument: &Instrument) -> f64 {
    let [lower, upper] = instrument.arms();
    let flight = instrument.flight_time();
    let n = 200_000;
    let (mut weight, mut weighted) = (0.0, 0.0);
    for i in 0..n {
        let tau = (f64::from(i) + 0.5) * flight / f64::from(n);
        let (a, b) = (lower.rise(tau), upper.rise(tau));
        weight += b - a;
        weighted += (b - a) * 0.5 * (a + b);
    }
    weighted / weight + 0.5 * instrument.ifo_separation
}

/// The engine's gradiometer phase of a stationary point mass at `(d, 0, h)`, radians, to a stated
/// quadrature estimate.
fn engine(instrument: Instrument, mass: f64, d: f64, h: f64) -> f64 {
    let reader = Reader::new(instrument);
    let source = Mass::point(mass, move |_| Vec3::new(d, 0.0, h));
    let audited = reader.read_to(TOWER, &source, 10.0, 1.0e-15);
    assert!(audited.settled, "D = {d}, h = {h}: {audited:?}");
    audited.reading.gradiometer(instrument.sign)
}

/// The same with the opposite interferometer sign.
fn swapped(instrument: &Instrument) -> Instrument {
    let sign = match instrument.sign {
        Sign::LowerMinusUpper => Sign::UpperMinusLower,
        Sign::UpperMinusLower => Sign::LowerMinusUpper,
    };
    Instrument { sign, ..*instrument }
}

/// How far `value` is from `reference`, as a fraction of the reference.
fn relative(value: f64, reference: f64) -> f64 {
    ((value - reference) / reference).abs()
}

/// The D at which the engine's phase for a source at height `h` changes sign, by bisection of the
/// bracket `[low, high]` (positive at `low`, negative at `high`), to 1e-9 m.
fn zero_crossing(instrument: Instrument, h: f64, low: f64, high: f64) -> f64 {
    let at = |d: f64| engine(instrument, 1000.0, d, h);
    assert!(at(low) > 0.0 && at(high) < 0.0, "no sign change in [{low}, {high}] at h = {h}");
    let (mut lo, mut hi) = (low, high);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if at(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// The worst relative difference between the engine and Eq. 13 with the atoms' derived height at
/// D = 400 m for h = 6, 12 and 20 m (measured 1.0e-4), with its control: Eq. 13 as written is 2.4e-3
/// and 4.6e-3 off at h = 12 and 20 m, so a height shifted by 2.5 m instead (half of Δr only) fails
/// the bar.
fn refined_gap() -> f64 {
    let instrument = Instrument::aion10();
    let atoms = arm_height(&instrument);
    let gap = |shift: f64, h: f64| {
        relative(engine(instrument, 1000.0, 400.0, h), eq13(&instrument, 1000.0, 400.0, h - shift))
    };
    let worst = [6.0, 12.0, 20.0].iter().map(|&h| gap(atoms, h)).fold(0.0, f64::max);
    let half_gap_only =
        [12.0, 20.0].iter().map(|&h| gap(0.5 * instrument.ifo_separation, h)).fold(0.0, f64::max);
    assert!(half_gap_only > 3.0e-4, "{half_gap_only}");
    worst
}

cav_validate::case! {
    test: validation_carlton_eq13_atoms_height,
    name: "oracle.carlton_eq13_atoms_height",
    subsystem: "forward",
    slice: "S12",
    reference: Paper,
    against: "Carlton and McCabe Eq. 13 with h replaced by h minus the atoms' height (4.669 m: the arms' separation-weighted mean height plus half the interferometer gap, derived from the arms, not fitted; so a check of the engine against a form built from its own arms, not an independent oracle): the worst relative difference at D = 400 m for h = 6, 12, 20 m; the control with only half the gap as the shift misses the bar",
    unit: Relative,
    tolerance: 3e-4,
    measure: cav_validate::Measured::Error(refined_gap()),
}

/// Every check of C1, with its controls; returns the engine's relative difference from Eq. 13 as
/// written at D = 1000 m (C1a), the case's number.
fn closed_form_checks() -> f64 {
    let instrument = Instrument::aion10();
    // The constants of the brief: n k = 9.0017e9 rad/m, so that n k T² G Δr is 1.6008 rad m³ kg⁻¹.
    let k = instrument.kicks * std::f64::consts::TAU / instrument.wavelength;
    assert!(relative(k, 9.0017e9) < 1.0e-6, "{k}");
    assert!((constant(&instrument) - 1.6008).abs() < 1.0e-4, "{}", constant(&instrument));

    // C1a: Eq. 13 as written, at 1000 m (measured 3.9e-4).
    let (d, h, m) = (1000.0, 12.0, 1000.0);
    let ours = engine(instrument, m, d, h);
    let theirs = eq13(&instrument, m, d, h);
    let far = relative(ours, theirs);
    assert!(far < 1.0e-3, "{ours} against {theirs}");
    // Control: the other sign flips every value; it is Eq. 13's negative, a relative miss of 2.
    let other = engine(swapped(&instrument), m, d, h);
    assert!(((other + ours) / ours).abs() < 1.0e-12, "{other} {ours}");
    assert!(relative(other, theirs) > 1.9, "{other}");

    // C1b: the difference is Eq. 13's truncation, falling as D⁻² (measured 9.8e-3, 2.4e-3, 6.0e-4).
    let gap = |d: f64| relative(engine(instrument, m, d, h), eq13(&instrument, m, d, h));
    let (g200, g400, g800) = (gap(200.0), gap(400.0), gap(800.0));
    for ratio in [g200 / g400, g400 / g800] {
        assert!((3.8..=4.3).contains(&ratio), "{ratio} ({g200}, {g400}, {g800})");
    }
    // Control: an engine that is Eq. 13 with a fixed 1e-3 fractional error has a gap that does not
    // fall with D (ratio 1).
    let flat = |d: f64| relative(1.001 * eq13(&instrument, m, d, h), eq13(&instrument, m, d, h));
    let flat_ratio = flat(200.0) / flat(400.0);
    assert!(!(3.8..=4.3).contains(&flat_ratio), "{flat_ratio}");

    // C1c: Eq. 13 with h measured from the atoms. Derived, 4.67 m; the brief's own D = 400 m, to 3e-4.
    let atoms = arm_height(&instrument);
    assert!((atoms - 4.669).abs() < 0.005, "{atoms}");
    for h in [6.0, 12.0, 20.0] {
        let ours = engine(instrument, m, 400.0, h);
        let refined = eq13(&instrument, m, 400.0, h - atoms);
        assert!(relative(ours, refined) < 3.0e-4, "h = {h}: {ours} against {refined}");
    }
    // Control: as written, Eq. 13 misses 1e-3 at D = 400 m for h = 12 m.
    assert!(relative(engine(instrument, m, 400.0, 12.0), eq13(&instrument, m, 400.0, 12.0)) > 1.0e-3);

    // C1d: the sign change. One in [5, 30] m at h = 12 m, found by a sweep every 0.05 m.
    let signs: Vec<bool> =
        (0..=500).map(|i| engine(instrument, m, 5.0 + 0.05 * f64::from(i), 12.0) > 0.0).collect();
    let changes: Vec<usize> = (1..signs.len()).filter(|&i| signs[i] != signs[i - 1]).collect();
    assert_eq!(changes.len(), 1, "{changes:?}");
    let zero = zero_crossing(instrument, 12.0, 5.0, 30.0);
    assert!((0.75 * 12.0..=1.05 * 12.0).contains(&zero), "D₀ = {zero} m at h = 12 m (measured 9.593)");
    // Control: the brief's criterion, the engine's own zero within 0.1 m of √2 h, fails on the
    // number just computed (it is 7.4 m away).
    assert!((zero - 2f64.sqrt() * 12.0).abs() > 0.1, "{zero}");
    // D₀/h rises towards √2 with h (measured 1.07, 1.28, 1.35 at h = 20, 50, 100).
    let ratios: Vec<f64> = [12.0, 20.0, 50.0, 100.0, 400.0, 2000.0]
        .iter()
        .map(|&h| zero_crossing(instrument, h, 0.5 * h, 2.0 * h) / h)
        .collect();
    assert!(ratios.windows(2).all(|pair| pair[1] > pair[0]), "{ratios:?}");
    let last = *ratios.last().expect("ratios");
    assert!(relative(last, 2f64.sqrt()) < 0.01, "D₀/h at h = 2000 m is {last}");
    // Control: the engine's D₀/h at h = 2000 m is far from 1, the ratio of a (D² − h²) law, and
    // at h = 12 m it is far from √2.
    assert!((last - 1.0).abs() > 0.3 && relative(ratios[0], 2f64.sqrt()) > 0.3, "{ratios:?}");
    // The refined form's zero, √2 (h − atoms) (measured within 0.19 % at 50 m, 0.04 % at 100 m, 0.002 % at 400 m; gated at 0.3 %).
    for h in [50.0, 100.0, 400.0] {
        let zero = zero_crossing(instrument, h, 0.5 * h, 2.0 * h);
        assert!(relative(zero, 2f64.sqrt() * (h - atoms)) < 0.003, "h = {h}: {zero}");
        // Control: the unshifted √2 h misses the same bar (by 0.9 %, 4.7 %, 1.2 %).
        assert!(relative(zero, 2f64.sqrt() * h) > 0.003, "h = {h}: {zero}");
    }
    far
}

cav_validate::case! {
    test: validation_carlton_eq13_far_field,
    name: "oracle.carlton_eq13_far_field",
    subsystem: "forward",
    slice: "S12",
    reference: Paper,
    against: "Carlton and McCabe Eq. 13 (arXiv:2308.10731), -n k T^2 G M dr (D^2 - 2 h^2)/(D^2 + h^2)^(5/2) with n k = 9.0017e9 rad/m, T = 0.73 s, dr = 5 m: the relative difference of the engine's gradiometer phase for 1000 kg at D = 1000 m, h = 12 m (the far field; at 400 m Eq. 13 as written is 2.4e-3 off and falls as D^-2), with the controls inside: the other interferometer sign misses by 2, Eq. 13 with h taken from the atoms' derived height holds 3e-4 at D = 400 m, the sign change is one in 5 to 30 m at 9.59 m and tends to sqrt(2) h",
    unit: Relative,
    tolerance: 1e-3,
    measure: cav_validate::Measured::Error(closed_form_checks()),
}

/// The brief's C1 as written: 1e-3 at D = 400 m and the sign change at √2 h = 16.97 m within 0.1 m,
/// found by a sweep from 10 to 30 m. It **misses**: 2.44e-3, and a zero at 9.59 m (below the
/// sweep's start). Recorded and not moved; `carlton_eq13_far_field` holds the cases that are
/// Eq. 13's to answer and says why these are not.
#[test]
#[ignore = "recorded miss of the brief's C1 as written: 2.4e-3 at 400 m, zero at 9.59 m not 16.97 (S12.md 7, TASK-S12-07)"]
fn eq_13_literally_at_400_m_and_17_m() {
    let instrument = Instrument::aion10();
    let ours = engine(instrument, 1000.0, 400.0, 12.0);
    assert!(relative(ours, eq13(&instrument, 1000.0, 400.0, 12.0)) < 1.0e-3);
    let zero = zero_crossing(instrument, 12.0, 5.0, 30.0);
    assert!((zero - 2f64.sqrt() * 12.0).abs() < 0.1, "{zero}");
}
