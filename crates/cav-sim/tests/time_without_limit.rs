//! TASK-S6-12: time without limit (`docs/slices/S29.md` §3, rows C4 and, for the closed forms, C1).
//! Every test has a control arm that fails when the property is broken; each criterion is written
//! here, before anything was measured.
//!
//! **C4, a reading N periods on is the reading now.** A body 2 m from tower 1 on `Linear`,
//! `Circular` and `Modes` at dyadic frequencies (0.25 Hz and 0.5 Hz; a common period of 4 s), and
//! a turned voxel body on `Spin` (0.25 Hz), at a readout `t` on a 2⁻⁶ s grid and at `t + N · 4 s`
//! for N = 1, 10³, 10⁶, 10⁹ and 10¹⁰ (so up to 4 × 10¹⁰ s, 1,270 years):
//! - the *closed form* is the same bit for bit at the same instant of the cycle: the position of
//!   every kind and the quaternion of the spin, tested at 16 instants 1.5 s apart (on the 2⁻⁶ s grid, so that adding N periods is exact), 0 ulp;
//! - the *reading* is the reading at `t` **bit for bit** (the brief's row). A node's time is
//!   `launch + τ`, a sum whose offset is rounded to at most 2⁻³³ s, and 2⁻³³ s is already 3.5e-12 rad
//!   of reading here; so a `Time` carries what each rounding dropped (`low`, read only by the
//!   phase), and the phases of a flight's nodes at `t` and `t + N` periods are the same bits;
//! - the phases of the 102 nodes of a flight are tested apart from the reading, with the control that
//!   dropping `low` (the first form of this change, which measured 3.5e-12 rad) misses;
//! - control: the same closed form in `f64` seconds (`TAU · f · t + phase`, the code before this
//!   task) misses the reading by more than 1e-12 rad by N = 10⁸.
//!
//! **A frequency that is not dyadic (0.3 Hz).** The reading at `t + N · 10/3 s` (N a multiple of 3, so
//! the instant is whole seconds) against a reference whose phase is the *exact* fraction of the
//! `f64` 0.3 Hz times the instant, formed in the test's own 128-bit integers (not by `turns`):
//! within 1e-12 rad at N up to 10¹⁰. Control: the `f64`-seconds form misses it at N = 10⁸.

use cav_core::forward::{Instrument, Mass, Reader, Source};
use cav_core::time::Time;
use cav_core::voxel::kernel::TreeBody;
use cav_core::voxel::tree::{Leaf, VoxTree};
use cav_core::voxel::{Grid, morton};
use cav_core::{Quat, Vec3};
use cav_sim::{Between, CurveKind, Ease, Key, ModeSpec, Motion, Orientation, Point, TimeMap};
use cav_validate::Measured;

const G: f64 = 9.81;
/// The period every dyadic law here comes round in: 4 s (0.25 Hz, and 0.5 Hz twice).
const PERIOD: f64 = 4.0;
const NS: [u64; 5] = [1, 1_000, 1_000_000, 1_000_000_000, 10_000_000_000];

/// The readout `t` of every comparison: a 2⁻⁶ s grid point.
fn start() -> Time {
    Time::from_seconds(7.0 + 5.0 / 64.0)
}

fn later(t: Time, n: u64) -> Time {
    t + n as f64 * PERIOD
}

fn motions() -> Vec<(&'static str, Motion)> {
    vec![
        (
            "Linear",
            Motion::Linear {
                centre: [2.0, 0.0, 1.0],
                amplitude: [0.2, 0.1, 0.3],
                frequency: 0.25,
                phase: 90.0,
            },
        ),
        (
            "Circular",
            Motion::Circular {
                centre: [2.0, 0.0, 1.0],
                u: [0.3, 0.0, 0.0],
                v: [0.0, 0.0, 0.3],
                frequency: 0.25,
                phase: 30.0,
            },
        ),
        (
            "Modes",
            Motion::Modes {
                centre: [2.0, 0.0, 1.0],
                amplitude: [0.2, 0.1, 0.3],
                modes: vec![
                    ModeSpec { frequency: 0.25, scale: 1.0, phase: 0.0 },
                    ModeSpec { frequency: 0.5, scale: 0.5, phase: 45.0 },
                ],
            },
        ),
        // The motion trees (TASK-S6-10), each repeating every 4 s (so the reading N periods on is
        // the reading now): a repeat of keys out and back; of a path with rounded corners and a ramp,
        // which is at rest at its start by 3.2 s; and of the same path along an eased clock. A
        // repeat takes its phase from `Time::rem`, a warp scales the span's part exactly, so none
        // loses a digit at 4 × 10¹⁰ s.
        (
            "Repeat of keys",
            Motion::Repeat {
                period: PERIOD,
                motion: Box::new(Motion::Keys {
                    keys: vec![
                        Key { t: 0.0, at: [2.0, 0.0, 1.0] },
                        Key { t: 1.0, at: [2.3, 0.1, 1.2] },
                        Key { t: 3.0, at: [1.8, -0.1, 1.1] },
                        Key { t: 4.0, at: [2.0, 0.0, 1.0] },
                    ],
                    between: Between::Cubic,
                }),
            },
        ),
        ("Repeat of a path", Motion::Repeat { period: PERIOD, motion: Box::new(closed_path()) }),
        (
            "Repeat of an eased Warp of a path",
            Motion::Repeat {
                period: PERIOD,
                motion: Box::new(Motion::Warp {
                    map: TimeMap::Eased { from: 0.0, until: PERIOD, ease: Ease::Smoothstep },
                    motion: Box::new(closed_path()),
                }),
            },
        ),
        (
            "Warp by a rate of a Linear",
            Motion::Warp {
                map: TimeMap::Rate { rate: 0.5, offset: 1.0 },
                motion: Box::new(Motion::Linear {
                    centre: [2.0, 0.0, 1.0],
                    amplitude: [0.2, 0.1, 0.3],
                    frequency: 0.5,
                    phase: 20.0,
                }),
            },
        ),
        (
            "Warp by rate 1.5 of a Linear",
            Motion::Warp {
                map: TimeMap::Rate { rate: 1.5, offset: 0.5 },
                motion: Box::new(Motion::Linear {
                    centre: [2.0, 0.0, 1.0],
                    amplitude: [0.2, 0.1, 0.3],
                    frequency: 0.5,
                    phase: 20.0,
                }),
            },
        ),
        (
            "Warp by rate 3.0 of a Linear",
            Motion::Warp {
                map: TimeMap::Rate { rate: 3.0, offset: -0.25 },
                motion: Box::new(Motion::Linear {
                    centre: [2.0, 0.0, 1.0],
                    amplitude: [0.2, 0.1, 0.3],
                    frequency: 0.25,
                    phase: 35.0,
                }),
            },
        ),
        (
            "Reverse of a Linear",
            Motion::Reverse {
                about: 3.7,
                motion: Box::new(Motion::Linear {
                    centre: [2.0, 0.0, 1.0],
                    amplitude: [0.2, 0.1, 0.3],
                    frequency: 0.25,
                    phase: 15.0,
                }),
            },
        ),
    ]
}

/// A triangle of 2.2 m round with 0.2 m corners, walked at 1 m/s with a half-second ramp from rest
/// and back to rest: it is home by about 3.2 s.
fn closed_path() -> Motion {
    let at = |x: f64, y: f64, z: f64| Point([x, y, z]);
    Motion::Path {
        points: vec![at(2.0, 0.0, 1.0), at(2.5, 0.0, 1.0), at(2.0, 0.6, 1.2), at(2.0, 0.0, 1.0)],
        curve: CurveKind::Polyline,
        corners: 0.05,
        speed: 1.0,
        ramp: 0.5,
        start: 0.0,
    }
}

/// The gradiometer's phase of a 1 kg point mass on `position`, read out at `readout`.
fn reading(reader: &Reader, position: impl Fn(Time) -> Vec3 + Sync, readout: Time) -> f64 {
    reader.phase(Vec3::ZERO, &Mass::point(1.0, position), readout)
}

/// As [`reading`], cutting the quadrature at `breaks` (what `cav_sim::read::mass` hands the reader
/// for a motion with kinks).
fn reading_cut(
    reader: &Reader,
    position: impl Fn(Time) -> Vec3 + Sync,
    breaks: Vec<Time>,
    readout: Time,
) -> f64 {
    let mut source = Mass::point(1.0, position);
    source.breaks = breaks;
    reader.phase(Vec3::ZERO, &source, readout)
}

/// The same closed form as the motions' before this task: radians of `f64` seconds.
fn naive(motion: &Motion, seconds: f64) -> Vec3 {
    use std::f64::consts::TAU;
    // A tree, with the clock as `f64` seconds (what a node's time was before this task: `launch + τ`
    // rounded to one number, 7.6e-6 s at 4 × 10¹⁰ s): the tree evaluated at that rounded instant.
    if !motion.is_plain() {
        return Vec3::from_array(motion.position(Time::from_seconds(seconds), G));
    }
    let [cx, cy, cz] = match motion {
        Motion::Linear { centre, .. } | Motion::Circular { centre, .. } | Motion::Modes { centre, .. } => {
            *centre
        }
        _ => unreachable!(),
    };
    let c = Vec3::new(cx, cy, cz);
    match motion {
        Motion::Linear { amplitude, frequency, phase, .. } => {
            c + Vec3::from_array(*amplitude) * (TAU * frequency * seconds + phase.to_radians()).cos()
        }
        Motion::Circular { u, v, frequency, phase, .. } => {
            let (sin, cos) = (TAU * frequency * seconds + phase.to_radians()).sin_cos();
            c + Vec3::from_array(*u) * cos + Vec3::from_array(*v) * sin
        }
        Motion::Modes { amplitude, modes, .. } => {
            let alpha: f64 = modes
                .iter()
                .map(|m| m.scale * (TAU * m.frequency * seconds + m.phase.to_radians()).cos())
                .sum();
            c + Vec3::from_array(*amplitude) * alpha
        }
        _ => unreachable!(),
    }
}

/// A body-frame L of voxels, as `turning.rs` makes one (a turned body has to be asymmetric).
fn l_tree() -> VoxTree {
    let pitch = 0.1;
    let grid = Grid {
        origin: Vec3::new(-2.0, -2.0, -2.0) * pitch,
        pitch,
        depth: 2,
        cells: [4, 4, 4],
        supersample: 1,
    };
    let cells = [[0, 0, 1], [1, 0, 1], [2, 0, 1], [0, 1, 1], [0, 2, 1]];
    let leaves =
        cells.iter().map(|c| Leaf { key: morton::encode(*c), level: 0, count: 1, material: 0 }).collect();
    VoxTree::build(grid, leaves, 50.0).unwrap()
}

fn spin() -> Orientation {
    Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.25, phase: 20.0, pivot: [0.0; 3] }
}

fn quat_bits(q: Quat) -> [u64; 4] {
    [q.w, q.x, q.y, q.z].map(f64::to_bits)
}

/// The worst reading difference over every kind and every N (radians), asserting the closed forms
/// are the same bits and the control misses.
fn measure_dyadic() -> f64 {
    let reader = Reader::new(Instrument::aion10());
    let t0 = start();
    let flight = reader.instrument().flight_time();
    let mut worst = 0.0f64;
    let mut kink_worst = 0.0f64;
    let mut control_worst = 0.0f64;
    for (name, motion) in motions() {
        let place = |t: Time| Vec3::from_array(motion.position(t, G));
        let base = reading(&reader, place, t0);
        assert!(base.abs() > 1e-6, "{name}: the reading is a real signal ({base:e} rad)");
        let kinks0 = motion.breaks_within(t0 - flight, t0);
        let base_cut = (!kinks0.is_empty()).then(|| reading_cut(&reader, place, kinks0.clone(), t0));
        for n in NS {
            let t = later(t0, n);
            // The closed form, bit for bit, at 16 instants a flight apart.
            for k in 0..16 {
                let (a, b) = (t0 + 1.5 * f64::from(k), t + 1.5 * f64::from(k));
                let (pa, pb) = (motion.position(a, G), motion.position(b, G));
                assert_eq!(pa.map(f64::to_bits), pb.map(f64::to_bits), "{name} N = {n} k = {k}");
            }
            let d = (reading(&reader, place, t) - base).abs();
            worst = worst.max(d);
            // Minor 5: every repeating tree that lists kinks is also read with its real
            // `breaks_within(launch, t)` cuts across N = 1..10¹⁰.
            if let Some(base_cut) = base_cut {
                let launch0 = t0 - flight;
                let launch = t - flight;
                let kinks = motion.breaks_within(launch, t);
                assert_eq!(kinks.len(), kinks0.len(), "{name} N = {n} kink count");
                for (b0, b) in kinks0.iter().zip(&kinks) {
                    // Each stored `Time` has `low == 0`, rounded to at most `2⁻³³` s (`1.16e-10` s).
                    let off_diff = (b.since_exact(launch) - b0.since_exact(launch0)).abs();
                    assert!(off_diff <= 2.5e-10, "{name} N = {n} kink offset diff {off_diff:e} s");
                }
                let dc = (reading_cut(&reader, place, kinks, t) - base_cut).abs();
                kink_worst = kink_worst.max(dc);
                assert!(dc <= 1.0e-12, "{name} N = {n} kink-cut diff {dc:e} rad");
            }
        }
        // Control: the f64-seconds form, at N = 10⁸.
        let n = 100_000_000u64;
        let t = later(t0, n);
        let old = reading(&reader, |s: Time| naive(&motion, s.seconds()), t);
        let old_base = reading(&reader, |s: Time| naive(&motion, s.seconds()), t0);
        control_worst = control_worst.max((old - old_base).abs());
        assert!(
            (old - old_base).abs() > 1e-12,
            "control: {name}'s f64-seconds form must miss 1e-12 rad at N = 1e8, missed by {:e}",
            (old - old_base).abs()
        );
    }
    // Spin: the turn is the same bits, and the turned body's reading is the reading now.
    let o = spin();
    let tree = l_tree();
    let position = Vec3::new(1.4, 0.5, 2.3);
    let body = |o: Orientation| TreeBody::new(&tree, move |_| position).turned(move |t| o.rotation(t));
    let base = reader.phase(Vec3::ZERO, &body(o.clone()), t0);
    assert!(base.abs() > 1e-9, "the turned body is a real signal ({base:e} rad)");
    for n in NS {
        let t = later(t0, n);
        for k in 0..16 {
            let (a, b) = (t0 + 1.5 * f64::from(k), t + 1.5 * f64::from(k));
            assert_eq!(quat_bits(o.rotation(a)), quat_bits(o.rotation(b)), "Spin N = {n} k = {k}");
        }
        worst = worst.max((reader.phase(Vec3::ZERO, &body(o.clone()), t) - base).abs());
    }
    assert_eq!(worst, 0.0, "the reading N periods on is the reading now, bit for bit");
    assert!(kink_worst <= 1.0e-12, "kink-cut Repeat readings within 1e-12 rad: {kink_worst:e}");
    eprintln!(
        "C4: worst reading difference {worst:e} rad (kink-cut {kink_worst:e} rad); the f64-seconds control {control_worst:e} rad at N = 1e8"
    );
    worst
}

cav_validate::case! {
    test: validation_a_reading_n_periods_on_is_the_reading_now,
    name: "time.reading_n_periods_on",
    subsystem: "time",
    slice: "S29",
    reference: Exact,
    against: "the reading at t, for Linear, Circular, Modes and Spin at dyadic frequencies read N = 1 to 1e10 periods later (the closed forms bit for bit)",
    unit: Radians,
    tolerance: 1e-12,
    measure: Measured::Error(measure_dyadic()),
}

/// The exact fraction of `f · seconds` turns, for `f = m 2ᵉ` and an instant of whole seconds `s`,
/// in the test's own integers: `(m · s mod 2^−e) / 2^−e`, `e ≥ −64`.
fn exact_turns(f: f64, whole_seconds: u64) -> f64 {
    let bits = f.to_bits();
    let (m, e) = ((bits & ((1 << 52) - 1)) | (1 << 52), ((bits >> 52) & 0x7ff) as i32 - 1075);
    assert!((-64..0).contains(&e));
    let k = (-e) as u32;
    let low = (u128::from(m) * u128::from(whole_seconds)) & ((1u128 << k) - 1);
    low as f64 / 2f64.powi(k as i32)
}

#[test]
fn a_frequency_that_is_not_dyadic_is_the_exact_phase() {
    let reader = Reader::new(Instrument::aion10());
    let f = 0.3;
    let (centre, amplitude) = ([2.0, 0.0, 1.0], [0.2, 0.1, 0.3]);
    let motion = Motion::Linear { centre, amplitude, frequency: f, phase: 0.0 };
    let place = |t: Time| Vec3::from_array(motion.position(t, G));
    let mut worst = 0.0f64;
    let mut old_worst = 0.0f64;
    for n in [3u64, 3_000, 3_000_000, 3_000_000_000, 9_000_000_000] {
        // N·10/3 s: 10 s for every 3 of N, whole seconds.
        let whole = n / 3 * 10;
        let t = Time::from_seconds(8.0) + whole as f64;
        let phase0 = exact_turns(f, whole + 8);
        // The reference, independent of `Time`'s arithmetic: the flight's nodes from `reader.visit`,
        // each at the exact phase of the readout plus f times its `τ − 2T` (a number under a
        // flight, in plain `f64`), summed as the reader does.
        let instrument = *reader.instrument();
        let flight = instrument.flight_time();
        let truth = {
            let mut sum = [0.0f64; 2];
            reader.visit(0, &[], &mut |node| {
                let turns = phase0 + f * (node.tau - flight);
                let at = Vec3::from_array(centre)
                    + Vec3::from_array(amplitude) * (std::f64::consts::TAU * turns).cos();
                let d = Mass::point(1.0, move |_: Time| at).difference(
                    Vec3::ZERO,
                    [0.0, instrument.ifo_separation],
                    node.lower,
                    node.upper,
                    Time::ZERO,
                );
                sum[0] += node.weight * d[0];
                sum[1] += node.weight * d[1];
            });
            let scale = instrument.phase_scale();
            cav_core::forward::Reading { lower: scale * sum[0], upper: scale * sum[1] }
                .gradiometer(instrument.sign)
        };
        let ours = reading(&reader, place, t);
        worst = worst.max((ours - truth).abs());
        if n == 3_000_000_000 {
            // Control: the f64-seconds closed form at 3e9 × 10/3 s = 1e10 s.
            let old = reading(&reader, |s: Time| naive(&motion, s.seconds()), t);
            old_worst = (old - truth).abs();
        }
    }
    eprintln!("0.3 Hz: worst {worst:e} rad; the f64-seconds control {old_worst:e} rad at N = 3e9");
    assert!(worst <= 1e-12, "the exact phase: {worst:e} rad");
    assert!(old_worst > 1e-12, "control: the f64-seconds form must miss: {old_worst:e}");
}

/// A direct look, for the record: how far apart are the phases a flight's nodes get at `t` and at
/// `t + N` periods, in turns? (Not a criterion: it shows the 0 ulp of C4's readings is real.)
#[test]
fn the_phases_of_a_flights_nodes_are_one_phase_at_any_time() {
    use cav_core::time::turns;
    let reader = Reader::new(Instrument::aion10());
    let flight = reader.instrument().flight_time();
    let mut nodes = Vec::new();
    reader.visit(0, &[], &mut |node| nodes.push(node.tau));
    let t0 = start();
    let mut worst = 0.0f64;
    let mut differing = 0usize;
    for n in NS {
        let t = later(t0, n);
        for &tau in &nodes {
            let (a, b) = ((t0.add_exact(-flight)).add_exact(tau), (t.add_exact(-flight)).add_exact(tau));
            let (pa, pb) = (turns(0.25, a), turns(0.25, b));
            worst = worst.max((pa - pb).abs());
            differing += usize::from(pa.to_bits() != pb.to_bits());
        }
    }
    eprintln!(
        "{} nodes × {} N: {differing} phases differ in their bits, worst {worst:e} turns",
        nodes.len(),
        NS.len()
    );
    assert!(worst <= 2.0f64.powi(-50), "worst {worst:e} turns");
    // Control: the same sums with the `low` dropped differ by far more.
    let mut dropped = 0.0f64;
    for n in NS {
        let t = later(t0, n);
        for &tau in &nodes {
            let (a, b) = ((t0.add_exact(-flight)).add_exact(tau), (t.add_exact(-flight)).add_exact(tau));
            let (pa, pb) =
                (turns(0.25, Time::new(a.span(), a.offset())), turns(0.25, Time::new(b.span(), b.offset())));
            dropped = dropped.max((pa - pb).abs());
        }
    }
    assert!(dropped > 1.0e-12, "control: {dropped:e}");
}

/// I4 (c) and Minor 5 (TASK-S6-10 review): `TimeMap::Rate::invert` (`divide_time`) keeps
/// sub-nanosecond accuracy at 30 years (`1e9` s) for non-dyadic rates `< 4096` (`0.1, 0.3, 1.1,
/// 100.3`), and `Repeat`'s `copy_of` keeps exact integer copy indices past `2⁵³` copies (`t = 1e12` s
/// with `period = 1e-4` s, `10¹⁶` copies). Controls: the `f64`-seconds fallback `tau.seconds() /
/// rate` misses 30-year kink inversion by `> 1e-8` s, and `(grid.seconds() / period).round() as i64`
/// shifts by at least one copy at `10¹⁶` copies.
#[test]
fn non_dyadic_rate_inversion_and_copy_count_keep_their_digits_at_decades() {
    let t_true = Time::from_seconds(1.0e9) + 0.123_456_789;
    let mut control_miss = 0.0_f64;
    for rate in [0.1, 0.3, 1.1, 100.3] {
        let map = TimeMap::Rate { rate, offset: 1.25 };
        let tau = map.apply(t_true);
        let back = map.invert(tau);
        let err = back.since_exact(t_true).abs();
        assert!(err <= 1.0e-9, "rate {rate}: invert(apply(t)) missed by {err:e} s");
        // Control: dividing `tau - offset` in a single `f64` loses ~5e-8 s at 1e9 s.
        let lossy = Time::from_seconds(tau.minus(Time::from_seconds(1.25)).seconds() / rate);
        control_miss = control_miss.max(lossy.since_exact(t_true).abs());
    }
    assert!(control_miss > 1.0e-8, "control: f64 division must miss by > 1e-8 s, got {control_miss:e} s");

    // `copy_of` past 2⁵³ copies: `period = 2⁻¹⁴` s (= 61.03515625 µs, exact binary) at `t = 2⁴⁰` s
    // (`2⁵⁴` exact copies) plus a non-dyadic check at `t = 1e12` s with `period = 1e-4` s.
    let period = 1.0e-4;
    let base_k: i64 = 10_000_000_000_000_001;
    let exact_seam = Time::from_periods(base_k, period);
    let repeat = Motion::Repeat { period, motion: Box::new(Motion::Static { position: [2.0, 0.0, 1.0] }) };
    let lo = exact_seam - 0.5 * period;
    let hi = exact_seam + 0.5 * period;
    let kinks = repeat.breaks_within(lo, hi);
    assert_eq!(kinks.len(), 1, "exactly one seam in [seam - p/2, seam + p/2]: {kinks:?}");
    assert!(
        kinks[0].since_exact(exact_seam).abs() <= 1.0e-12,
        "seam diff {:e}",
        kinks[0].since_exact(exact_seam)
    );
    // Control: `f64` rounding of `grid.seconds() / period` cannot represent `10¹⁶ + 1` (odd > 2⁵³).
    let t_in_odd_copy = exact_seam + 0.25 * period;
    let rest = t_in_odd_copy.rem(period);
    let grid = t_in_odd_copy.minus(Time::from_seconds(rest));
    let f64_k = (grid.seconds() / period).round() as i64;
    assert_ne!(f64_k, base_k, "control: f64 copy index loses the unit bit past 2^53");
}
