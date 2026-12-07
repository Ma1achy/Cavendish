//! `PR-T2` (`TASK-S25-44`): with the live back-end compiled in and no viewer connected, a span
//! costs at most 150 ns, and the facade's own bound (`PR-P2c`'s arithmetic) still holds at the
//! looser 2 % the back-end is allowed.
//!
//! Pass criteria, written before the first measurement (`docs/research/profiler.md` §2.5, §11):
//! 1. the median over seven runs of the wall time of a `span!(L1, ..)` around a trivial body, with
//!    the stream on and `connected()` false, is **<= 150 ns** a span (the span's whole cost: the
//!    facade's own record, its drain, and the back-end's branch);
//! 2. `cost x 300 spans / 4.4 ms (the town flythrough's p50)` is **<= 2 %**
//!    ([`BOUND_TRACY_SPANS_SHARE`]);
//! 3. **control:** the same measurement with the planted 2 us spin in every span (`PlantedFault`)
//!    fails both (2,000 ns x 300 = 13.6 %), so the criteria can fail.
//!
//! The bound is the build PC's. This machine's number is recorded in the slice's notes; a slower
//! machine can fail it, and then the arithmetic is restated with that machine's number written
//! first, as the research note says.

#![cfg(feature = "tracy")]

use std::hint::black_box;
use std::time::Instant;

use cav_prof::overhead::{ArithmeticBound, BASELINE_FLYTHROUGH_P50_NS, BUDGET_L1_SPANS_PER_FRAME};
use cav_prof::{PlantedFault, State};

/// `PR-T2`: the share of the flythrough's p50 the spans may take with the back-end compiled in.
const BOUND_TRACY_SPANS_SHARE: f64 = 0.02;
/// `PR-T2`: nanoseconds a span may cost with the back-end compiled in and no viewer.
const BOUND_SPAN_NS: f64 = 150.0;

const SPANS: u32 = 200_000;
const RUNS: usize = 7;

/// Nanoseconds a span costs, the median of [`RUNS`] runs of [`SPANS`] spans (drained as it goes).
fn ns_per_span() -> f64 {
    let mut runs: Vec<f64> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            for i in 0..SPANS {
                cav_prof::span!(L1, "live_cost.span");
                black_box(i);
            }
            start.elapsed().as_nanos() as f64 / f64::from(SPANS)
        })
        .collect();
    runs.sort_by(f64::total_cmp);
    runs[RUNS / 2]
}

#[test]
fn a_span_with_the_live_backend_on_and_no_viewer_costs_at_most_150_ns() {
    cav_prof::reset();
    cav_prof::live::set_enabled(true);
    assert!(cav_prof::live::enabled(), "the feature is on, so the stream must switch on");
    assert!(!cav_prof::live::connected(), "this test is for the no-viewer case");

    let (cost, planted) = cav_prof::with_state(State::Spans, || {
        black_box(ns_per_span()); // warm: the callsite is registered, the buffers are touched
        // For the record, not a criterion: the same span with the back-end compiled in and the
        // stream switched off, so the stream's own share can be read off.
        cav_prof::live::set_enabled(false);
        println!("span with the stream off: {:.1} ns", ns_per_span());
        cav_prof::live::set_enabled(true);
        let cost = ns_per_span();
        let planted = cav_prof::with_planted_fault(PlantedFault::SpanSpin2Us, || {
            // Fewer spans: each costs 2 us, and 7 x 200,000 of them would be 2.8 s.
            let start = Instant::now();
            for i in 0..5_000_u32 {
                cav_prof::span!(L1, "live_cost.span");
                black_box(i);
            }
            start.elapsed().as_nanos() as f64 / 5_000.0
        });
        (cost, planted)
    });
    cav_prof::live::set_enabled(false);

    println!("live span with no viewer: {cost:.1} ns (planted 2 us spin: {planted:.0} ns)");
    let share = ArithmeticBound::evaluate(
        cost,
        BUDGET_L1_SPANS_PER_FRAME,
        BASELINE_FLYTHROUGH_P50_NS,
        BOUND_TRACY_SPANS_SHARE,
    );
    assert!(cost <= BOUND_SPAN_NS, "a span costs {cost:.1} ns, bound {BOUND_SPAN_NS} ns");
    assert!(share.pass, "300 spans at {cost:.1} ns are {:.2} % of the frame, bound 2 %", share.share * 100.0);

    // Control arm: the planted spin fails both, so the criteria can fail.
    let planted_share = ArithmeticBound::evaluate(
        planted,
        BUDGET_L1_SPANS_PER_FRAME,
        BASELINE_FLYTHROUGH_P50_NS,
        BOUND_TRACY_SPANS_SHARE,
    );
    assert!(planted > BOUND_SPAN_NS, "the planted 2 us spin must fail the per-span bound: {planted:.0} ns");
    assert!(!planted_share.pass, "the planted 2 us spin must fail the 2 % bound");
}
