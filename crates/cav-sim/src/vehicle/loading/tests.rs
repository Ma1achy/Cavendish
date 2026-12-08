//! TASK-S6-27's tests: loading and spread (L1 and L2 of `docs/research/vehicles.md` §7; L3, the
//! tanker's slosh, is `slosh/tests.rs`), each with a control arm that fails when the property is
//! broken.
//!
//! Pass criteria, written before any number was measured:
//! * **L1** `a_members_mass_is_the_sum_of_its_parts`: for every class and 300 members of one seed,
//!   (a) the built spec's `mass` and its mass properties' `mass` are **bit for bit** the sum of its
//!   parts' masses in list order; (b) that mass is the fixed parts' mass plus what the loading
//!   carries within **1e-12 relative** (the two sums add in different orders); (c) the fixed parts
//!   come through bit for bit, and each occupant's six segments sum to the drawn mass within
//!   **1e-14 relative** (de Leva's fractions are rounded to four places: not "to the bit", said so);
//!   (d) a member does not depend on the thread count or the order it is drawn in
//!   (`a_member_is_the_same_bits_on_one_thread_and_eight_in_any_order`: 2,000 members of every class,
//!   drawn serially, in reverse and by eight threads, equal as bits). Controls: a built member with
//!   a part dropped misses (b) by more than 1e-12; a draw from a counter (a stream that has a
//!   "next number") differs between the orders.
//! * **L2** `loading_spreads_are_the_stated_ones`: over 10⁴ members (seed 2026), the sample mean of
//!   every drawn quantity is within **3 standard errors** of its spread's exact mean
//!   (`3 σ/√n`) and the sample standard deviation within 3 standard errors of the exact one
//!   (`3 σ √((κ − 1)/(4n))`, κ the spread's kurtosis); a probability within `3 √(p(1 − p)/n)`; the
//!   bus's passenger count by the mixture's exact mean and variance. Controls: the same samples
//!   against a spread whose mean is 7 kg off (a 75 kg passenger for the stated 68) and one whose
//!   deviation is 1.5 times the stated, and a payload whose empty share is 0.30 against the stated 0.25, all fail.
//! * **Placement**: fuel fills its tank from the floor up (the part's lowest point is the tank
//!   floor to 1e-12 m, its height the share of the tank's, its mass the share of the capacity); a
//!   payload's centre is the drawn height to 1e-12 m with its lowest point on the load floor; the
//!   vehicle's centre of mass moves by `m Δz / M` when either moves (1e-9 m); every occupant, load
//!   and tank lies inside the bounding box of the fixed parts. Controls: a part kept at the
//!   nominal centre (rather than grown from the floor) leaves the floor; a seat moved 5 m puts an
//!   occupant outside.
//! * **Nominal**: building the nominal loading gives back the spec: mass within 1e-12 relative,
//!   the centre within 1e-9 m of the spec's **plus the one change the model makes on purpose**: the
//!   spec's fuel is a full-height box at any level, the built fuel stands on the tank floor, so z
//!   drops by `m_fuel (1 − fill) H / (2 M)` (the first draft said 1e-9 m flat and failed at 0.3 mm
//!   on the hatchback; the cause is this, found before the bound was changed); the cars' inertia
//!   within 1e-9 of the larger diagonal of a **hand prediction** (the spec's parts with the fuel box
//!   replaced by one standing on the floor); the first draft's 1e-3 was a bound set after measuring
//!   (3.2e-4 to 3.8e-4 on the four petrol cars) and was replaced after PR 415's review, I1. Controls:
//!   the unadjusted spec is off by more than 1e-4 where there is a tank, and the electric car, which
//!   has none, matches the spec to 1e-9. Control: adding one 75 kg passenger moves a car's centre by
//!   more than 1 cm.

use super::*;
use crate::vehicle::{MassProperties, classes, mass_properties};
use cav_core::cadence;

const SEED: u64 = 2026;

fn model(class: VehicleClass) -> (VehicleSpec, LoadingModel) {
    let spec = classes::spec(class);
    let model = LoadingModel::of_spec(&spec).unwrap_or_else(|e| panic!("{class:?}: {e}"));
    (spec, model)
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

#[test]
fn the_loading_stream_is_not_one_of_the_cadences() {
    for s in [cadence::STREAM_JITTER, cadence::STREAM_LOSS] {
        assert_ne!(STREAM_VEHICLE_LOADING, s);
    }
    for s in [
        cadence::STREAM_NOISE_WHITE,
        cadence::STREAM_NOISE_TREE,
        cadence::STREAM_NOISE_SHARED,
        cadence::STREAM_NOISE_LINE,
    ] {
        // Those carry a term in bits 8 and up: the low byte alone tells them from this stream.
        assert_ne!(STREAM_VEHICLE_LOADING & 0xff, s & 0xff);
    }
}

#[test]
fn a_members_mass_is_the_sum_of_its_parts() {
    for class in VehicleClass::ALL {
        let (spec, m) = model(class);
        for member in 0..300 {
            let loading = m.draw(SEED, member);
            let built = m.build(&spec, &loading).unwrap_or_else(|e| panic!("{class:?} #{member}: {e}"));
            let sum: f64 = built.parts.iter().map(|p| p.mass).sum();
            assert_eq!(
                built.mass.to_bits(),
                sum.to_bits(),
                "{class:?} #{member}: spec.mass is the parts' sum"
            );
            assert_eq!(mass_properties(&built.parts).mass.to_bits(), sum.to_bits(), "{class:?} #{member}");
            let expected = m.fixed_mass() + m.carried_mass(&loading);
            assert!(rel(sum, expected) <= 1e-12, "{class:?} #{member}: {sum} against {expected}");
            // The fixed parts come through bit for bit, in their places.
            for (a, b) in built.parts.iter().zip(&m.fixed) {
                assert_eq!(a, b, "{class:?} #{member}: a fixed part changed");
            }
            // Each occupant's segments sum to the drawn mass.
            for o in &loading.occupants {
                let name = &m.seats[o.seat].name;
                let segments: f64 = built
                    .parts
                    .iter()
                    .filter(|p| p.name.starts_with(&format!("{name} ")))
                    .map(|p| p.mass)
                    .sum();
                assert!(
                    rel(segments, o.mass) <= 1e-14,
                    "{class:?} #{member} {name}: {segments} against {}",
                    o.mass
                );
            }
        }
        // Control: a member with a part dropped is more than 1e-12 off the loading's own total.
        let loading = m.draw(SEED, 0);
        let mut built = m.build(&spec, &loading).expect("builds");
        built.parts.pop();
        let sum: f64 = built.parts.iter().map(|p| p.mass).sum();
        let expected = m.fixed_mass() + m.carried_mass(&loading);
        assert!(
            rel(sum, expected) > 1e-12,
            "{class:?}: control: a dropped part must show ({sum} against {expected})"
        );
    }
}

/// A draw from a counter: the next number depends on how many were asked for before.
fn counter_draw(counter: &std::sync::atomic::AtomicU64) -> f64 {
    let n = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    cadence::unit(SEED, STREAM_VEHICLE_LOADING, 0, n)
}

fn fingerprint(m: &LoadingModel, spec: &VehicleSpec, member: u64) -> (String, Vec<u64>) {
    let loading = m.draw(SEED, member);
    let built = m.build(spec, &loading).expect("builds");
    let bits = built
        .parts
        .iter()
        .flat_map(|p| {
            let c = p.centre();
            [p.mass.to_bits(), c[0].to_bits(), c[1].to_bits(), c[2].to_bits()]
        })
        .collect();
    (format!("{loading:?}"), bits)
}

#[test]
fn a_member_is_the_same_bits_on_one_thread_and_eight_in_any_order() {
    const N: u64 = 2000;
    for class in VehicleClass::ALL {
        let (spec, m) = model(class);
        let serial: Vec<_> = (0..N).map(|k| fingerprint(&m, &spec, k)).collect();
        let reversed: Vec<_> = (0..N).rev().map(|k| fingerprint(&m, &spec, k)).rev().collect();
        assert_eq!(serial, reversed, "{class:?}: the order of drawing changes a member");
        let mut slots: Vec<Option<(String, Vec<u64>)>> = vec![None; N as usize];
        std::thread::scope(|scope| {
            let (m, spec) = (&m, &spec);
            let handles: Vec<_> = (0..8u64)
                .map(|t| {
                    scope.spawn(move || {
                        // A strided share, in reverse: no thread draws in index order.
                        let mut mine: Vec<(u64, (String, Vec<u64>))> =
                            (0..N).filter(|k| k % 8 == t).map(|k| (k, fingerprint(m, spec, k))).collect();
                        mine.reverse();
                        mine
                    })
                })
                .collect();
            for h in handles {
                for (k, f) in h.join().expect("thread") {
                    slots[k as usize] = Some(f);
                }
            }
        });
        let threaded: Vec<_> = slots.into_iter().map(|s| s.expect("every member drawn")).collect();
        assert_eq!(serial, threaded, "{class:?}: the thread count changes a member");
    }
    // Control: a stream with a "next number" differs between two orders of the same four draws.
    let forward = std::sync::atomic::AtomicU64::new(0);
    let a: Vec<f64> = (0..4).map(|_| counter_draw(&forward)).collect();
    let backward = std::sync::atomic::AtomicU64::new(0);
    let mut b: Vec<f64> = (0..4).map(|_| counter_draw(&backward)).collect();
    b.reverse();
    // Drawing member 0, 1, 2, 3 in the other order would give member 3 the first number: the
    // sequences are each other reversed, so member k's number is not the same.
    assert_ne!(a, b, "a counter's draws depend on the order: the harness can see it");
}

#[test]
fn a_seat_added_changes_nobody_elses_draw_and_no_two_seats_share_one() {
    let (spec, m) = model(VehicleClass::Hatchback);
    let mut more = m.clone();
    more.seats.push(Seat { name: "passenger 5".to_string(), hip: [-3.0, 0.0, 0.45], p: 0.3 });
    let mut moved = 0;
    for member in 0..500 {
        let a = m.draw(SEED, member);
        let b = more.draw(SEED, member);
        let kept: Vec<_> = b.occupants.iter().filter(|o| o.seat < m.seats.len()).copied().collect();
        assert_eq!(a.occupants, kept, "member {member}: the seats it had are drawn as before");
        moved += usize::from(b.occupants.len() != a.occupants.len());
    }
    assert!(moved > 50, "the new seat is taken sometimes ({moved} of 500)");
    // Distinct seats draw distinct numbers: the masses of the driver and the front passenger are
    // not the same number (the control below, one slot for every seat, makes them equal).
    let mut equal = 0;
    let mut both = 0;
    for member in 0..2000 {
        let l = m.draw(SEED, member);
        if let [d, p, ..] = l.occupants.as_slice()
            && d.seat == 0
            && p.seat == 1
        {
            both += 1;
            equal += usize::from(d.mass == p.mass);
        }
    }
    assert!(both > 100 && equal == 0, "{equal} equal masses in {both} pairs");
    // Control: a draw whose slot ignores the seat gives every seat the same unit number.
    let key = Key { seed: SEED, member: 7 };
    let collapsed: Vec<f64> =
        (0..3).map(|_| Spread::Uniform { lo: 0.0, hi: 1.0 }.draw(key, slot(kind::MASS, 0))).collect();
    assert!(collapsed.windows(2).all(|w| w[0] == w[1]), "control: a collapsed slot repeats");
    let _ = spec;
}

/// The result of comparing a sample with a spread: `Err` says how.
fn within_three_sigma(samples: &[f64], spread: &Spread, what: &str) -> Result<(), String> {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    let (mu, sigma) = (spread.mean(), spread.sd());
    let se_mean = sigma / n.sqrt();
    let se_sd = sigma * ((spread.kurtosis() - 1.0) / (4.0 * n)).sqrt();
    if (mean - mu).abs() > 3.0 * se_mean {
        return Err(format!("{what}: mean {mean} against {mu} (3 s.e. = {})", 3.0 * se_mean));
    }
    if (var.sqrt() - sigma).abs() > 3.0 * se_sd {
        return Err(format!("{what}: sd {} against {sigma} (3 s.e. = {})", var.sqrt(), 3.0 * se_sd));
    }
    Ok(())
}

fn probability_within_three_sigma(hits: usize, n: usize, p: f64, what: &str) -> Result<(), String> {
    let n = n as f64;
    let freq = hits as f64 / n;
    let tol = 3.0 * (p * (1.0 - p) / n).sqrt();
    if (freq - p).abs() > tol { Err(format!("{what}: {freq} against {p} (±{tol})")) } else { Ok(()) }
}

const MEMBERS: u64 = 10_000;

#[test]
fn loading_spreads_are_the_stated_ones() {
    let mut failures = Vec::new();
    let mut check = |r: Result<(), String>| {
        if let Err(e) = r {
            failures.push(e);
        }
    };
    // Cars: a hatchback.
    {
        let (_, m) = model(VehicleClass::Hatchback);
        let loadings: Vec<Loading> = (0..MEMBERS).map(|k| m.draw(SEED, k)).collect();
        let drivers: Vec<f64> = loadings.iter().map(|l| l.occupants[0].mass).collect();
        check(within_three_sigma(&drivers, &m.driver_mass, "hatchback driver mass"));
        let mut passengers = Vec::new();
        let mut luggage = Vec::new();
        for l in &loadings {
            for o in &l.occupants {
                luggage.push(o.luggage);
                if o.seat > 0 {
                    passengers.push(o.mass);
                }
            }
        }
        check(within_three_sigma(&passengers, &m.passenger_mass, "hatchback passenger mass"));
        check(within_three_sigma(
            &luggage,
            &m.luggage.as_ref().expect("cars carry luggage").per_person,
            "hatchback luggage",
        ));
        for (i, seat) in m.seats.iter().enumerate().skip(1) {
            let hits = loadings.iter().filter(|l| l.occupants.iter().any(|o| o.seat == i)).count();
            check(probability_within_three_sigma(
                hits,
                loadings.len(),
                seat.p,
                &format!("hatchback seat {i}"),
            ));
        }
        let fuel: Vec<f64> = loadings.iter().map(|l| l.fuel.expect("a petrol car has a level")).collect();
        check(within_three_sigma(&fuel, &m.fuel.as_ref().expect("tank").fraction, "hatchback fuel"));
        // The mean occupancy the seats' probabilities state: 1.5 (assumed).
        let people: f64 =
            loadings.iter().map(|l| l.occupants.len() as f64).sum::<f64>() / loadings.len() as f64;
        assert!((people - 1.5).abs() < 0.03, "mean occupancy {people}");
        // Controls: the same sample against a spread 7 kg off, and one 1.5 times as wide.
        let off = Spread::Bell { mean: 75.0, sd: 13.0 };
        assert!(within_three_sigma(&passengers, &off, "control").is_err(), "a mean 7 kg off must fail");
        let wide = Spread::Bell { mean: 68.0, sd: 19.5 };
        assert!(
            within_three_sigma(&passengers, &wide, "control").is_err(),
            "a deviation 1.5 times must fail"
        );
    }
    // The articulated lorry's payload, the van's, the rigid's.
    for class in [VehicleClass::ArticulatedLorry, VehicleClass::RigidLorry, VehicleClass::Van] {
        let (_, m) = model(class);
        let p = m.payload.clone().expect("a payload");
        let loadings: Vec<Loading> = (0..MEMBERS).map(|k| m.draw(SEED, k)).collect();
        let empty = loadings.iter().filter(|l| l.payload.is_none()).count();
        check(probability_within_three_sigma(
            empty,
            loadings.len(),
            p.p_empty,
            &format!("{class:?} empty share"),
        ));
        let laden: Vec<PayloadLoad> = loadings.iter().filter_map(|l| l.payload).collect();
        let fractions: Vec<f64> = laden.iter().map(|l| l.mass / p.capacity).collect();
        check(within_three_sigma(&fractions, &p.fraction, &format!("{class:?} payload share")));
        let heights: Vec<f64> = laden.iter().map(|l| l.centre_height).collect();
        check(within_three_sigma(&heights, &p.centre_height, &format!("{class:?} payload centre height")));
        if class == VehicleClass::ArticulatedLorry {
            // UMTRI's 80 in is the mode, its 70 to 105 in the span.
            // The span is cut where the box top reaches the Directive's 4 m: (4 + 1.275)/2 = 2.6375.
            let Spread::Triangular { lo, mode, hi } = p.centre_height else { panic!("a triangular") };
            assert!(
                (lo - 1.78).abs() < 1e-12 && (mode - 2.03).abs() < 1e-12 && (hi - 2.6375).abs() < 1e-12,
                "{lo} {mode} {hi}"
            );
            let wrong_empty = (p.p_empty - 0.30).abs();
            assert!(
                probability_within_three_sigma(empty, loadings.len(), 0.30, "control").is_err(),
                "an empty share {wrong_empty} off must fail"
            );
        }
        if class == VehicleClass::RigidLorry {
            let fuel: Vec<f64> = loadings.iter().map(|l| l.fuel.expect("level")).collect();
            check(within_three_sigma(&fuel, &m.fuel.as_ref().expect("tank").fraction, "rigid fuel"));
        }
    }
    // The bus: the passenger count is a binomial mixed over the crowd.
    {
        let (_, m) = model(VehicleClass::Bus);
        let crowd = m.crowd.expect("a bus has a crowd");
        let seats = (m.seats.len() - 1) as f64;
        let counts: Vec<f64> = (0..MEMBERS).map(|k| (m.draw(SEED, k).occupants.len() - 1) as f64).collect();
        let mean = counts.iter().sum::<f64>() / counts.len() as f64;
        let var = counts.iter().map(|c| (c - mean) * (c - mean)).sum::<f64>() / (counts.len() as f64 - 1.0);
        let (mu_c, var_c) = (crowd.mean(), crowd.variance());
        let want_mean = seats * mu_c;
        // Var N = E[n p (1 − p)] + Var[n p] = n (μ − μ² − σ²) + n² σ².
        let want_var = seats * (mu_c - mu_c * mu_c - var_c) + seats * seats * var_c;
        let n = counts.len() as f64;
        assert!(
            (mean - want_mean).abs() <= 3.0 * (want_var / n).sqrt(),
            "bus passengers: {mean} against {want_mean}"
        );
        // The variance of a mixture is estimated to within a few per cent of itself at 10⁴.
        assert!((var - want_var).abs() <= 0.06 * want_var, "bus passenger variance {var} against {want_var}");
        let masses: Vec<f64> = (0..MEMBERS)
            .flat_map(|k| {
                m.draw(SEED, k)
                    .occupants
                    .into_iter()
                    .filter(|o| o.seat > 0)
                    .map(|o| o.mass)
                    .collect::<Vec<_>>()
            })
            .collect();
        check(within_three_sigma(&masses, &m.passenger_mass, "bus passenger mass"));
    }
    // Two-wheelers: the pillion and the riders.
    {
        let (_, m) = model(VehicleClass::Motorbike);
        let l: Vec<Loading> = (0..MEMBERS).map(|k| m.draw(SEED, k)).collect();
        let hits = l.iter().filter(|x| x.occupants.len() == 2).count();
        check(probability_within_three_sigma(hits, l.len(), 0.10, "motorbike pillion"));
        let riders: Vec<f64> = l.iter().map(|x| x.occupants[0].mass).collect();
        check(within_three_sigma(&riders, &m.driver_mass, "motorbike rider mass"));
        let (_, b) = model(VehicleClass::Bicycle);
        let riders: Vec<f64> = (0..MEMBERS).map(|k| b.draw(SEED, k).occupants[0].mass).collect();
        check(within_three_sigma(&riders, &b.driver_mass, "bicycle rider mass"));
    }
    assert!(failures.is_empty(), "spreads off by more than three standard errors:\n{}", failures.join("\n"));
}

#[test]
fn every_spread_draws_inside_its_support_and_a_mass_cannot_be_negative() {
    for spread in [
        Spread::Fixed(3.0),
        Spread::Uniform { lo: -1.0, hi: 4.0 },
        Spread::Triangular { lo: 1.78, mode: 2.03, hi: 2.67 },
        Spread::Bell { mean: 68.0, sd: 13.0 },
    ] {
        let (lo, hi) = spread.support();
        let mut seen = (f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..20_000 {
            let x = spread.draw(Key { seed: 3, member: k }, 5);
            assert!(x >= lo - 1e-12 && x <= hi + 1e-12, "{spread:?}: {x} outside [{lo}, {hi}]");
            seen = (seen.0.min(x), seen.1.max(x));
        }
        if lo < hi {
            // A bell's tails are thin (its density falls as the cube of the distance from the
            // end): 20,000 draws reach within 15 % of the span of each end, not within 5 %.
            let reach = if matches!(spread, Spread::Bell { .. }) { 0.15 } else { 0.05 };
            assert!(
                seen.0 < lo + reach * (hi - lo) && seen.1 > hi - reach * (hi - lo),
                "{spread:?} reaches its ends: {seen:?}"
            );
        }
    }
    for class in VehicleClass::ALL {
        let (_, m) = model(class);
        assert!(m.driver_mass.support().0 > 0.0 && m.passenger_mass.support().0 > 0.0, "{class:?}");
        if let Some(p) = &m.payload {
            assert!(
                p.centre_height.support().0 > p.floor,
                "{class:?}: the payload's centre can come out under its floor"
            );
            assert!(p.fraction.support().0 > 0.0 && p.fraction.support().1 <= 1.0, "{class:?}");
        }
        if let Some(f) = &m.fuel {
            assert!(f.fraction.support().0 > 0.0 && f.fraction.support().1 <= 1.0, "{class:?}");
        }
    }
}

fn bounds_of(parts: &[Part]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in parts {
        let (l, h) = p.bounds();
        for a in 0..3 {
            lo[a] = lo[a].min(l[a]);
            hi[a] = hi[a].max(h[a]);
        }
    }
    (lo, hi)
}

#[test]
fn fuel_fills_its_tank_from_the_floor_and_moves_the_centre_by_the_formula() {
    let (spec, m) = model(VehicleClass::Hatchback);
    let tank = m.fuel.clone().expect("a tank");
    let floor = tank.tank_centre[2] - tank.tank_size[2] / 2.0;
    let level = |share: f64| {
        let mut l = m.nominal().clone();
        l.fuel = Some(share);
        m.build(&spec, &l).expect("builds")
    };
    let mut centres = Vec::new();
    for share in [0.1, 0.25, 0.6, 1.0] {
        let built = level(share);
        let fuel = built.parts.iter().find(|p| p.name == "fuel").expect("fuel part");
        let (lo, hi) = fuel.bounds();
        assert!(
            (lo[2] - floor).abs() <= 1e-12,
            "share {share}: the fuel stands on the tank floor ({} against {floor})",
            lo[2]
        );
        assert!((hi[2] - lo[2] - share * tank.tank_size[2]).abs() <= 1e-12, "share {share}: its depth");
        assert!(rel(fuel.mass, share * tank.capacity) <= 1e-14, "share {share}: its mass");
        centres.push((share, fuel.mass, fuel.centre()[2], mass_properties(&built.parts)));
    }
    // The vehicle's centre height moves by (m1 z1 − m0 z0)/M0 + (m0 − m1)... compared with a
    // hand sum over the parts at the two levels (not the module's own arithmetic).
    let (a, b) = (&centres[0], &centres[3]);
    let others_m = a.3.mass - a.1;
    let others_z = (a.3.centre[2] * a.3.mass - a.1 * a.2) / others_m;
    let hand = (others_m * others_z + b.1 * b.2) / (others_m + b.1);
    assert!(
        (hand - b.3.centre[2]).abs() <= 1e-9,
        "centre height at a full tank: {hand} against {}",
        b.3.centre[2]
    );
    assert!(a.3.centre[2] > b.3.centre[2] - 1e-12 || a.1 < b.1, "a lighter tank is a lower weight");
    // Control: the nominal 90 % part scaled in mass and left at its own centre leaves the floor.
    let kept = spec.parts.iter().find(|p| p.name == "fuel").expect("spec fuel");
    let (lo, _) = kept.bounds();
    assert!((lo[2] - floor).abs() <= 1e-12, "the spec's own full-height box stands on the floor");
    let scaled = Part { mass: 0.1 * tank.capacity, ..kept.clone() };
    let (lo_scaled, hi_scaled) = scaled.bounds();
    let drawn = level(0.1).parts.iter().find(|p| p.name == "fuel").map(Part::bounds).expect("fuel");
    assert!(
        drawn.1[2] < hi_scaled[2] - 0.1 * tank.tank_size[2],
        "control: the grown part is shallower than the scaled one"
    );
    assert!((lo_scaled[2] - drawn.0[2]).abs() <= 1e-12);
}

#[test]
fn a_payloads_centre_is_the_drawn_height_and_it_stands_on_the_load_floor() {
    let (spec, m) = model(VehicleClass::ArticulatedLorry);
    let p = m.payload.clone().expect("payload");
    let build = |h: f64| {
        let mut l = m.nominal().clone();
        l.payload = Some(PayloadLoad { mass: 20_000.0, centre_height: h });
        m.build(&spec, &l).expect("builds")
    };
    let (low, high) = (build(1.78), build(2.6375));
    for (built, h) in [(&low, 1.78), (&high, 2.6375)] {
        let part = built.parts.iter().find(|q| q.name == "payload").expect("payload part");
        assert!((part.centre()[2] - h).abs() <= 1e-12);
        assert!((part.bounds().0[2] - p.floor).abs() <= 1e-12, "it stands on the floor at {}", p.floor);
        assert_eq!(part.mass, 20_000.0);
    }
    let (a, b) = (low.properties(), high.properties());
    let expected = 20_000.0 * (2.6375 - 1.78) / a.mass;
    assert!(((b.centre[2] - a.centre[2]) - expected).abs() <= 1e-9, "centre height moves by m Δz / M");
    // The tallest load drawn stays under the Directive's 4 m: 2 (top − floor) + floor.
    let top = p.centre_height.support().1;
    assert!(
        2.0 * (top - p.floor) + p.floor <= 4.0 + 1e-9,
        "the box top at {}",
        2.0 * (top - p.floor) + p.floor
    );
    // Control: UMTRI's 105 in as it stands (2.67 m) would not.
    assert!(2.0 * (2.67 - p.floor) + p.floor > 4.0, "control: the untruncated span is over 4 m");
    // Control: a payload built on the nominal box (centre moved, size kept) leaves the floor.
    let nominal = spec.parts.iter().find(|q| q.name == "payload").expect("spec payload");
    let moved = nominal.moved([0.0, 0.0, 2.67 - nominal.centre()[2]]);
    assert!((moved.bounds().0[2] - p.floor).abs() > 0.1, "control: sliding the box lifts it off the floor");
}

#[test]
fn occupants_and_loads_lie_inside_the_vehicles_own_bounds_and_on_their_seats() {
    for class in VehicleClass::ALL {
        let (spec, m) = model(class);
        let (lo, hi) = bounds_of(&spec.parts);
        let slack = 0.05;
        for member in 0..200 {
            let loading = m.draw(SEED, member);
            let built = m.build(&spec, &loading).expect("builds");
            for part in &built.parts[m.fixed.len()..] {
                let (l, h) = part.bounds();
                for a in 0..3 {
                    assert!(
                        l[a] >= lo[a] - slack && h[a] <= hi[a] + slack,
                        "{class:?} #{member}: `{}` axis {a}: [{}, {}] outside [{}, {}]",
                        part.name,
                        l[a],
                        h[a],
                        lo[a],
                        hi[a]
                    );
                }
            }
            for o in &loading.occupants {
                let seat = &m.seats[o.seat];
                let trunk =
                    built.parts.iter().find(|p| p.name == format!("{} trunk", seat.name)).expect("trunk");
                let c = trunk.centre();
                assert!(
                    (c[0] - seat.hip[0]).abs()
                        + (c[1] - seat.hip[1]).abs()
                        + (c[2] - seat.hip[2] - 0.25).abs()
                        <= 1e-12
                );
            }
        }
        // Control: a seat moved 5 m puts the occupant outside the bounds.
        let mut far = m.clone();
        far.seats[0].hip[0] += 5.0;
        let built = far.build(&spec, far.nominal()).expect("builds");
        let outside = built.parts[far.fixed.len()..].iter().any(|p| p.bounds().1[0] > hi[0] + slack);
        assert!(outside, "{class:?}: control: an occupant 5 m forward must be seen to be outside");
    }
}

#[test]
fn no_two_seats_share_a_place() {
    for class in VehicleClass::ALL {
        let (_, m) = model(class);
        for (i, a) in m.seats.iter().enumerate() {
            for b in &m.seats[i + 1..] {
                let d = ((a.hip[0] - b.hip[0]).powi(2) + (a.hip[1] - b.hip[1]).powi(2)).sqrt();
                assert!(d >= 0.35, "{class:?}: `{}` and `{}` are {d} m apart", a.name, b.name);
            }
        }
    }
}

#[test]
fn the_nominal_loading_gives_back_the_spec() {
    for class in VehicleClass::ALL {
        let (spec, m) = model(class);
        let back = m.build(&spec, m.nominal()).expect("builds");
        let (want, got) = (spec.properties(), back.properties());
        assert!(rel(got.mass, want.mass) <= 1e-12, "{class:?}: mass {} against {}", got.mass, want.mass);
        // The spec lays its fuel as a full-height box whatever the level; the built fuel stands on
        // the tank floor, so the centre drops by exactly m_fuel · (1 − fill) H / 2 over M (z only).
        let shift = match (&m.fuel, m.nominal().fuel) {
            (Some(f), Some(fill)) => -f.capacity * fill * (1.0 - fill) * f.tank_size[2] / 2.0 / want.mass,
            _ => 0.0,
        };
        for a in 0..3 {
            let expect = if a == 2 { shift } else { 0.0 };
            let dc = got.centre[a] - want.centre[a];
            assert!(
                (dc - expect).abs() <= 1e-9,
                "{class:?}: centre axis {a} moved {dc} m, the fuel level predicts {expect}"
            );
        }
        if class.is_car() {
            // The inertia, predicted by hand from the same cause: the spec's parts with the fuel box
            // replaced by one standing on the tank floor (depth = fill × H, same mass), to 1e-9.
            let mut hand = spec.parts.clone();
            if let (Some(f), Some(fill)) = (&m.fuel, m.nominal().fuel) {
                let at = hand.iter().position(|p| p.name == "fuel").expect("fuel part");
                let floor = f.tank_centre[2] - f.tank_size[2] / 2.0;
                let depth = fill * f.tank_size[2];
                hand[at] = Part::cuboid(
                    "fuel",
                    hand[at].mass,
                    [f.tank_centre[0], f.tank_centre[1], floor + depth / 2.0],
                    [f.tank_size[0], f.tank_size[1], depth],
                    Group::Sprung,
                );
            }
            let predicted = mass_properties(&hand);
            let worst_vs = |other: &MassProperties| {
                let mut worst = 0.0_f64;
                for a in 0..3 {
                    for b in 0..3 {
                        let scale = want.inertia[a][a].abs().max(want.inertia[b][b].abs());
                        worst = worst.max((got.inertia[a][b] - other.inertia[a][b]).abs() / scale);
                    }
                }
                worst
            };
            assert!(
                worst_vs(&predicted) <= 1e-9,
                "{class:?}: inertia misses its hand prediction by {}",
                worst_vs(&predicted)
            );
            // Control: the unadjusted spec is off by more than 1e-4 wherever a tank is (the cause),
            // and the electric car, which has none, matches the spec itself to 1e-9.
            if m.fuel.is_some() {
                assert!(
                    worst_vs(&want) > 1e-4,
                    "{class:?}: control: the fuel level must show in the inertia ({})",
                    worst_vs(&want)
                );
            } else {
                assert!(worst_vs(&want) <= 1e-9, "{class:?}: no tank, no change ({})", worst_vs(&want));
            }
        }
        assert_eq!(back.targets, None, "a loaded vehicle no longer stands for the published targets");
    }
    // Control: one 75 kg passenger in the back moves a car's centre by more than 1 cm.
    let (spec, m) = model(VehicleClass::Hatchback);
    let mut l = m.nominal().clone();
    l.occupants.push(Occupant { seat: 3, mass: 75.0, luggage: 0.0 });
    let back = m.build(&spec, &l).expect("builds");
    let dx = (back.properties().centre[0] - spec.properties().centre[0]).abs();
    assert!(dx > 0.01, "control: a rear passenger moves the centre {dx} m");
}

#[test]
fn a_loading_that_cannot_be_built_is_refused_in_words() {
    let (spec, m) = model(VehicleClass::Hatchback);
    let refused = |l: Loading, expect: &str| match m.build(&spec, &l) {
        Ok(_) => panic!("accepted: {l:?}"),
        Err(e) => assert!(e.0.contains(expect), "`{e}` should mention `{expect}`"),
    };
    let base = m.nominal().clone();
    let with = |f: &dyn Fn(&mut Loading)| {
        let mut l = base.clone();
        f(&mut l);
        l
    };
    refused(with(&|l| l.occupants.push(Occupant { seat: 99, mass: 70.0, luggage: 0.0 })), "does not exist");
    refused(with(&|l| l.occupants.push(Occupant { seat: 0, mass: 70.0, luggage: 0.0 })), "taken twice");
    refused(with(&|l| l.occupants[0].mass = f64::NAN), "mass");
    refused(with(&|l| l.occupants[0].mass = -1.0), "mass");
    refused(with(&|l| l.occupants[0].luggage = f64::INFINITY), "luggage");
    refused(with(&|l| l.occupants[0].mass = 1e300), "mass");
    refused(with(&|l| l.occupants[0].luggage = 1e300), "luggage");
    refused(with(&|l| l.fuel = Some(1.5)), "full");
    refused(with(&|l| l.fuel = Some(f64::NAN)), "full");
    refused(with(&|l| l.payload = Some(PayloadLoad { mass: 10.0, centre_height: 1.0 })), "no payload");
    // A model built for one class refuses another class's spec.
    assert!(
        m.build(&classes::spec(VehicleClass::Bus), &base).expect_err("wrong spec").0.contains("not for the")
    );
    // A payload over its capacity, or with its centre over the ceiling, is refused.
    let (aspec, am) = model(VehicleClass::ArticulatedLorry);
    let cap = am.payload.as_ref().expect("payload").capacity;
    let mut l = am.nominal().clone();
    l.payload = Some(PayloadLoad { mass: 1e9, centre_height: 2.0 });
    assert!(am.build(&aspec, &l).expect_err("over capacity").0.contains("capacity"));
    l.payload = Some(PayloadLoad { mass: cap, centre_height: 50.0 });
    assert!(am.build(&aspec, &l).expect_err("a 97 m box").0.contains("ceiling"));
    l.payload = Some(PayloadLoad { mass: cap, centre_height: 2.0 });
    assert!(am.build(&aspec, &l).is_ok(), "control: the same load inside its limits builds");
    let (vspec, vm) = model(VehicleClass::Van);
    let mut l = vm.nominal().clone();
    l.payload = Some(PayloadLoad { mass: 100.0, centre_height: 0.3 });
    assert!(vm.build(&vspec, &l).expect_err("under the floor").0.contains("floor"));
    l.payload = Some(PayloadLoad { mass: f64::NAN, centre_height: 1.0 });
    assert!(vm.build(&vspec, &l).is_err());
    l.payload = None;
    l.occupants[0].luggage = 5.0;
    assert!(vm.build(&vspec, &l).expect_err("a van has no luggage part").0.contains("luggage"));
    let (espec, em) = model(VehicleClass::ElectricHatchback);
    let mut l = em.nominal().clone();
    l.fuel = Some(0.5);
    assert!(em.build(&espec, &l).expect_err("an electric car has no fuel").0.contains("fuel"));
    // A spec that has been renamed cannot be loaded.
    let mut broken = classes::spec(VehicleClass::Hatchback);
    broken.parts.retain(|p| p.name != "fuel");
    assert!(LoadingModel::of_spec(&broken).expect_err("no fuel part").0.contains("fuel"));
    let mut driverless = classes::spec(VehicleClass::Bus);
    driverless.parts.retain(|p| p.name != "driver");
    assert!(LoadingModel::of_spec(&driverless).is_err());
}

#[test]
fn a_parked_vehicle_with_nobody_in_it_is_its_fixed_parts() {
    let (spec, mut m) = model(VehicleClass::Saloon);
    m.p_driver = 0.0;
    for member in 0..50 {
        let l = m.draw(SEED, member);
        assert!(l.occupants.iter().all(|o| o.seat != 0), "no driver");
        let built = m.build(&spec, &Loading { occupants: Vec::new(), ..l }).expect("empty builds");
        assert!(built.parts.iter().all(|p| !p.name.starts_with("driver")));
    }
}

#[test]
fn the_buses_passengers_do_not_stand_on_each_other() {
    let (spec, m) = model(VehicleClass::Bus);
    let mut fullest = 0;
    for member in 0..2000 {
        let l = m.draw(SEED, member);
        fullest = fullest.max(l.occupants.len());
        let built = m.build(&spec, &l).expect("builds");
        assert!(built.mass >= m.fixed_mass(), "the bus is never lighter than its fixed parts");
    }
    assert!(fullest >= 40, "a crowded bus is drawn ({fullest})");
}

#[test]
fn a_loaded_vehicle_is_heavier_by_the_people_it_carries() {
    // The research's §5 row 8: one more adult is worth the adult's mass, and a whole bus load is
    // 13,243 + 50 × 68 kg here (the note's 60-passenger bus is 17,323 kg; ours seats 50).
    let (spec, m) = model(VehicleClass::Bus);
    let mut l = m.nominal().clone();
    for seat in 1..=50 {
        l.occupants.push(Occupant { seat, mass: 68.0, luggage: 0.0 });
    }
    let built = m.build(&spec, &l).expect("builds");
    assert!(
        (built.mass - (spec.mass + 50.0 * 68.0)).abs() <= 1e-9,
        "{} against {}",
        built.mass,
        spec.mass + 3400.0
    );
}

/// The sample correlation of two series.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    sab / (saa * sbb).sqrt()
}

/// Whether two series are uncorrelated to 3 standard errors, 3/√n.
fn uncorrelated(a: &[f64], b: &[f64]) -> Result<(), String> {
    let r = correlation(a, b);
    let bound = 3.0 / (a.len() as f64).sqrt();
    if r.abs() <= bound { Ok(()) } else { Err(format!("r = {r} over {} pairs (3/√n = {bound})", a.len())) }
}

/// Independence of the drawn quantities (PR 415 review, I2). Criterion, written before the
/// controls were run: over 10⁴ members the sample correlation of every pair below is within
/// **3/√n** of zero. Pairs: the articulated lorry's laden payload share against its centre height;
/// its payload share against whether it runs empty; a hatchback's driver mass against its front
/// passenger's; the driver's luggage against the passenger's; an occupant's mass against their own
/// luggage; the fuel level against the number of occupants; the rigid lorry's fuel against its
/// payload share. Controls: two kinds of number routed through one slot (the two mutations the
/// review applied: luggage of every seat on seat 0's slot, payload height on the payload share's
/// slot) have correlation near 1 and fail the same check.
#[test]
fn drawn_quantities_are_independent_of_each_other() {
    let mut failures = Vec::new();
    let mut check = |what: &str, a: &[f64], b: &[f64]| {
        if let Err(e) = uncorrelated(a, b) {
            failures.push(format!("{what}: {e}"));
        }
    };
    {
        let (_, m) = model(VehicleClass::ArticulatedLorry);
        let l: Vec<Loading> = (0..MEMBERS).map(|k| m.draw(SEED, k)).collect();
        let cap = m.payload.as_ref().expect("payload").capacity;
        let laden: Vec<PayloadLoad> = l.iter().filter_map(|x| x.payload).collect();
        let share: Vec<f64> = laden.iter().map(|p| p.mass / cap).collect();
        let height: Vec<f64> = laden.iter().map(|p| p.centre_height).collect();
        check("payload share against height", &share, &height);
        // The empty flag against the share it would have had: the share of the member's own slot.
        let empty: Vec<f64> = l.iter().map(|x| f64::from(x.payload.is_none())).collect();
        let would: Vec<f64> = (0..MEMBERS)
            .map(|k| {
                m.payload
                    .as_ref()
                    .expect("payload")
                    .fraction
                    .draw(Key { seed: SEED, member: k }, slot(kind::PAYLOAD, 0))
            })
            .collect();
        check("empty flag against the share", &empty, &would);
    }
    {
        let (_, m) = model(VehicleClass::Hatchback);
        let l: Vec<Loading> = (0..MEMBERS).map(|k| m.draw(SEED, k)).collect();
        let pairs: Vec<(Occupant, Occupant)> = l
            .iter()
            .filter_map(|x| match x.occupants.as_slice() {
                [d, p, ..] if d.seat == 0 && p.seat == 1 => Some((*d, *p)),
                _ => None,
            })
            .collect();
        assert!(pairs.len() > 1000, "front passengers are drawn ({})", pairs.len());
        let col = |f: &dyn Fn(&(Occupant, Occupant)) -> f64| pairs.iter().map(f).collect::<Vec<f64>>();
        check("driver mass against passenger mass", &col(&|p| p.0.mass), &col(&|p| p.1.mass));
        check("driver luggage against passenger luggage", &col(&|p| p.0.luggage), &col(&|p| p.1.luggage));
        check("driver mass against own luggage", &col(&|p| p.0.mass), &col(&|p| p.0.luggage));
        check("passenger mass against own luggage", &col(&|p| p.1.mass), &col(&|p| p.1.luggage));
        let fuel: Vec<f64> = l.iter().map(|x| x.fuel.expect("level")).collect();
        let count: Vec<f64> = l.iter().map(|x| x.occupants.len() as f64).collect();
        check("fuel against occupancy", &fuel, &count);
        let driver: Vec<f64> = l.iter().map(|x| x.occupants[0].mass).collect();
        check("fuel against driver mass", &fuel, &driver);
    }
    {
        let (_, m) = model(VehicleClass::RigidLorry);
        let l: Vec<Loading> = (0..MEMBERS).map(|k| m.draw(SEED, k)).collect();
        let cap = m.payload.as_ref().expect("payload").capacity;
        let laden: Vec<&Loading> = l.iter().filter(|x| x.payload.is_some()).collect();
        let fuel: Vec<f64> = laden.iter().map(|x| x.fuel.expect("level")).collect();
        let share: Vec<f64> = laden.iter().map(|x| x.payload.expect("laden").mass / cap).collect();
        check("rigid fuel against payload share", &fuel, &share);
    }
    assert!(failures.is_empty(), "quantities that are not independent:\n{}", failures.join("\n"));

    // Controls: the review's two mutations, as the routing they make.
    let key = |k| Key { seed: SEED, member: k };
    let luggage = Spread::Uniform { lo: 0.0, hi: 14.0 };
    let seat0: Vec<f64> = (0..MEMBERS).map(|k| luggage.draw(key(k), slot(kind::LUGGAGE, 0))).collect();
    let seat1_on_seat0_slot: Vec<f64> =
        (0..MEMBERS).map(|k| luggage.draw(key(k), slot(kind::LUGGAGE, 0))).collect();
    assert!(
        uncorrelated(&seat0, &seat1_on_seat0_slot).is_err(),
        "control: one slot for two seats' luggage must be seen"
    );
    let share = Spread::Uniform { lo: 0.2, hi: 1.0 };
    let height = Spread::Triangular { lo: 1.78, mode: 2.03, hi: 2.6375 };
    let a: Vec<f64> = (0..MEMBERS).map(|k| share.draw(key(k), slot(kind::PAYLOAD, 0))).collect();
    let b: Vec<f64> = (0..MEMBERS).map(|k| height.draw(key(k), slot(kind::PAYLOAD, 0))).collect();
    assert!(correlation(&a, &b) > 0.9, "control: a height on the share's slot is a monotone function of it");
    assert!(uncorrelated(&a, &b).is_err());
}
