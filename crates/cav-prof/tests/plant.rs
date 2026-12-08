//! The planted slowdown (`CAV_PROF_PLANT`, `PR-S2` of `docs/research/profiler.md` §6.4): a named
//! span busy-waits for a fraction of its own duration after its work, so that a comparison has a
//! real, known difference to find.
//!
//! Pass criterion, written before the first run: with `+100 %` planted on `plant.victim`, that
//! span's mean duration is between 1.7 and 2.6 times the unplanted run's (the spin is a fraction
//! of the measured duration, so about 2.0), and a span of another name is within 25 % of its
//! unplanted time. Controls: the unplanted run is the baseline, a `+0 %` plant changes nothing, and
//! a plant that is cleared leaves the next run unplanted.

use std::time::{Duration, Instant};

use cav_prof::State;

fn busy(us: u64) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

/// Mean durations in nanoseconds of `plant.victim` and `plant.bystander` over 200 runs of each.
fn means() -> (f64, f64) {
    cav_prof::reset();
    cav_prof::with_state(State::Spans, || {
        for _ in 0..200 {
            {
                cav_prof::span!(L0, "plant.victim");
                busy(100);
            }
            {
                cav_prof::span!(L0, "plant.bystander");
                busy(100);
            }
        }
    });
    let snap = cav_prof::snapshot();
    let mean = |name: &str| {
        let s = snap.spans.iter().find(|s| s.meta.name == name).expect("the span ran");
        s.total_ns as f64 / s.count as f64
    };
    (mean("plant.victim"), mean("plant.bystander"))
}

#[cfg(feature = "prof")]
#[test]
fn a_planted_span_takes_its_fraction_longer_and_nothing_else_does() {
    let (base_victim, base_other) = means();
    assert!(base_victim > 90_000.0, "the unplanted span is its 100 µs of work: {base_victim}");

    cav_prof::set_plant("plant.victim", 1.0);
    let (victim, other) = means();
    cav_prof::clear_plant();
    let ratio = victim / base_victim;
    assert!((1.7..2.6).contains(&ratio), "+100 % planted: the span took {ratio:.2} times as long");
    assert!(other < base_other * 1.25, "a span of another name was slowed: {other} against {base_other}");

    // Control: a +0 % plant changes nothing; a cleared plant leaves the next run unplanted.
    cav_prof::set_plant("plant.victim", 0.0);
    let (zero, _) = means();
    cav_prof::clear_plant();
    assert!(zero / base_victim < 1.25, "+0 % planted: {zero} against {base_victim}");
    let (after, _) = means();
    assert!(after / base_victim < 1.25, "the plant outlived clear_plant: {after} against {base_victim}");
}

#[test]
fn the_plant_spec_parses_and_refuses_what_it_cannot_read() {
    assert_eq!(cav_prof::parse_plant("read.walk:+50%"), Ok(("read.walk".to_owned(), 0.5)));
    assert_eq!(cav_prof::parse_plant("a.b:+0%"), Ok(("a.b".to_owned(), 0.0)));
    assert_eq!(cav_prof::parse_plant("a.b:+12.5%"), Ok(("a.b".to_owned(), 0.125)));
    // Control: each way of getting it wrong is an error that says what was wanted.
    for bad in ["read.walk", "read.walk:50%", "read.walk:+50", ":+50%", "read.walk:-5%", "read.walk:+nan%"] {
        assert!(cav_prof::parse_plant(bad).is_err(), "{bad} should be refused");
    }
}
