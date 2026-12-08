//! Tests of `cav profile compare` and `diff` (`PR-S1` to `PR-S4`, `docs/research/profiler.md`
//! §6.4). Each states its pass criterion first and has a control arm that fails when the property
//! is broken. The statistics run seeded, so the same numbers come out every time.

use std::collections::BTreeMap;

use super::compare::{
    CounterStatus, FailOn, Rule, SpanTest, Status, analyse, pair_up, test_spans, wants_more_pairs,
};
use super::model::{
    Bound, Build, CounterEntry, Frames, Hist, Host, Load, OverBudget, Run, SCHEMA, SlowFrames, SpanEntry,
    Summary, TraceInfo, Verdict,
};
use super::noise::Noise;
use super::stats::{self, Rng};

// ---------------------------------------------------------------------------------------------
// The arithmetic, against SciPy
// ---------------------------------------------------------------------------------------------

/// **The t distribution is right.** Criterion: quantiles and two-sided p-values agree with SciPy's
/// (`scipy.stats.t.ppf`, `.sf`) to a relative 1e-9, the exact signed-rank p with `scipy.stats.wilcoxon`'s
/// exact method, and the quantile inverts the distribution. Control: a normal quantile (1.96) is
/// not the 11-degree one (2.2010), so a function that ignored the degrees of freedom fails here.
#[test]
fn the_t_distribution_matches_scipy() {
    // Relative 1e-9 (a p-value of 4e-4 is held to 4e-13), against SciPy's own digits.
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} against {b}");
    close(stats::t_quantile(0.975, 6.0), 2.446_911_851_144_978_6);
    close(stats::t_quantile(0.975, 7.0), 2.364_624_251_592_784);
    close(stats::t_quantile(0.975, 11.0), 2.200_985_160_091_639);
    close(stats::t_quantile(0.975, 19.0), 2.093_024_054_408_657_5);
    close(stats::t_quantile(0.9, 11.0), 1.363_430_318_020_5);
    close(stats::t_quantile(1.0 - 0.05 / 40.0, 11.0), 3.894_531_663_820_5);
    close(stats::t_two_sided_p(0.5, 11.0), 0.626_926_219_183_846_8);
    close(stats::t_two_sided_p(2.0, 11.0), 0.070_803_955_062_8);
    close(stats::t_two_sided_p(3.3, 7.0), 0.013_120_714_938_438_112);
    close(stats::t_two_sided_p(5.0, 11.0), 0.000_402_529_818_12);
    for df in [2.0, 5.0, 11.0, 30.0] {
        for p in [0.6, 0.9, 0.975, 0.999] {
            close(stats::t_cdf(stats::t_quantile(p, df), df), p);
        }
    }
    assert!((stats::t_quantile(0.975, 11.0) - 1.96).abs() > 0.2, "the control: not the normal quantile");
    // Exact signed-rank: scipy.stats.wilcoxon([1,2,-3,4,5,6,7,8], method='exact') = 0.0390625.
    close(stats::signed_rank_p(&[1.0, 2.0, -3.0, 4.0, 5.0, 6.0, 7.0, 8.0]), 0.039_062_5);
    // Control: a sample with no tilt is nowhere near significant.
    assert!(stats::signed_rank_p(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]) > 0.5);
}

/// **Benjamini–Hochberg rejects what it should.** Criterion: for p = (0.001, 0.2, 0.04, 0.9) it
/// rejects only the first; for (0.01, 0.04, 0.03, 0.005) all four (the step-up). Control:
/// Bonferroni at the same level rejects two of the second four, so the step-up is what makes the
/// difference.
#[test]
fn benjamini_hochberg_is_the_step_up() {
    assert_eq!(stats::benjamini_hochberg(&[0.001, 0.2, 0.04, 0.9], 0.05), vec![true, false, false, false]);
    let p = [0.01, 0.04, 0.03, 0.005];
    assert_eq!(stats::benjamini_hochberg(&p, 0.05), vec![true; 4]);
    let bonferroni = p.iter().filter(|x| **x <= 0.05 / 4.0).count();
    assert_eq!(bonferroni, 2, "control: Bonferroni rejects only two");
    assert!(stats::benjamini_hochberg(&[], 0.05).is_empty());
}

// ---------------------------------------------------------------------------------------------
// PR-S1: the rule on synthetic, seeded data
// ---------------------------------------------------------------------------------------------

/// `n` pairs of `m` spans: log ratios drawn from `N(delta[j], sigma)`.
fn draw(rng: &mut Rng, n: usize, m: usize, delta: impl Fn(usize) -> f64, sigma: f64) -> Vec<Vec<f64>> {
    (0..m).map(|j| (0..n).map(|_| delta(j) + sigma * rng.normal()).collect()).collect()
}

fn any_flag(tests: &[SpanTest]) -> bool {
    tests.iter().any(|t| matches!(t.status, Status::Regression | Status::Improvement))
}

/// The first draft's rule, kept as a control: **7 pairs**, an exact sign-flip test on the mean
/// (the smallest p is 2/128), Benjamini–Hochberg at 5 %, and the size floor. Its power at +5 % over
/// 20 spans is zero, because BH needs a smallest p of 0.05/20 = 0.0025 and 2/128 = 0.0156 is more.
fn first_draft_flags(d: &[Vec<f64>], rule: &Rule) -> Vec<bool> {
    let n = d[0].len();
    let p: Vec<f64> = d
        .iter()
        .map(|x| {
            let observed = x.iter().sum::<f64>().abs();
            let mut at_least = 0usize;
            for signs in 0..(1usize << n) {
                let s: f64 =
                    x.iter().enumerate().map(|(i, v)| if signs >> i & 1 == 1 { -v } else { *v }).sum();
                at_least += usize::from(s.abs() >= observed - 1e-12);
            }
            at_least as f64 / (1usize << n) as f64
        })
        .collect();
    let rejected = stats::benjamini_hochberg(&p, rule.alpha);
    let floor = (1.0 + rule.threshold).ln();
    rejected.iter().zip(d).map(|(r, x)| *r && (x.iter().sum::<f64>() / n as f64).abs() >= floor).collect()
}

/// A rule that ignores noise: the mean log ratio over the floor flags (what comparing two means
/// by eye amounts to). Kept as a control.
fn no_test_flags(d: &[Vec<f64>], rule: &Rule) -> Vec<bool> {
    let floor = (1.0 + rule.threshold).ln();
    d.iter().map(|x| (x.iter().sum::<f64>() / x.len() as f64).abs() >= floor).collect()
}

/// **PR-S1, false flags.** Criterion (written before measuring): with nothing changed, 12 pairs,
/// 20 spans and 6,000 seeded draws, the share of draws with any false flag is at most 6 % at
/// sigma = 1, 3 and 6 % (the research's simulation: 0.0 %, 4.1 %, 5.5 %; 0.3 % of simulation
/// error). Control: the same draws under a rule with no test (flag when the mean passes the 2 %
/// floor) flag far more than 6 % at sigma = 3 %, so the criterion can fail.
#[test]
fn slow_s1_a_change_that_is_not_there_is_flagged_at_most_six_percent_of_runs() {
    let rule = Rule::default();
    let mut rng = Rng::new(1);
    for sigma in [0.01, 0.03, 0.06] {
        let (mut flagged, mut control) = (0u32, 0u32);
        for _ in 0..6000 {
            let d = draw(&mut rng, 12, 20, |_| 0.0, sigma);
            flagged += u32::from(any_flag(&test_spans(&d, &rule)));
            control += u32::from(no_test_flags(&d, &rule).contains(&true));
        }
        let share = f64::from(flagged) / 6000.0;
        eprintln!(
            "S1 false flags at sigma {sigma}: {share:.4}; the rule without a test {:.3}",
            f64::from(control) / 6000.0
        );
        assert!(share <= 0.06, "sigma {sigma}: {share:.4} of runs flagged something that is not there");
        if sigma >= 0.03 {
            assert!(f64::from(control) / 6000.0 > 0.30, "the control rule must flag noise at sigma {sigma}");
        }
    }
}

/// **PR-S1, power.** Criterion: a real +5 % in one of 20 spans at sigma = 3 % and 12 pairs is
/// flagged (as a regression, on that span) in at least 90 % of 6,000 seeded draws (the research
/// measured 0.94). Control: the first draft's rule (7 pairs, sign-flip, BH) over 600 draws of the
/// same change flags it in fewer than 10 % (measured 0.00), failing the same criterion.
#[test]
fn slow_s1_a_real_five_percent_is_found_nine_times_in_ten() {
    let rule = Rule::default();
    let delta = |j: usize| if j == 0 { 1.05f64.ln() } else { 0.0 };
    let mut rng = Rng::new(2);
    let mut hits = 0u32;
    for _ in 0..6000 {
        let d = draw(&mut rng, 12, 20, delta, 0.03);
        hits += u32::from(test_spans(&d, &rule)[0].status == Status::Regression);
    }
    let power = f64::from(hits) / 6000.0;
    eprintln!("S1 power at +5 %, sigma 3 %, 12 pairs, m = 20: {power:.4}");
    assert!(power >= 0.90, "power {power:.4}");

    let mut control = 0u32;
    for _ in 0..600 {
        let d = draw(&mut rng, 7, 20, delta, 0.03);
        control += u32::from(first_draft_flags(&d, &rule)[0]);
    }
    let control = f64::from(control) / 600.0;
    eprintln!("S1 the first draft's rule (7 pairs, sign-flip, BH): {control:.4}");
    assert!(control < 0.10, "the control must fail the 90 % criterion; it measured {control:.4}");
    // And the paired t at seven pairs, which the research says does not rescue it either.
    let mut seven = 0u32;
    for _ in 0..1000 {
        let d = draw(&mut rng, 7, 20, delta, 0.03);
        seven += u32::from(test_spans(&d, &rule)[0].status == Status::Regression);
    }
    assert!(f64::from(seven) / 1000.0 < 0.70, "seven pairs is not twelve: the number of pairs matters");
}

/// **PR-S1, noise is said aloud.** Criterion: at sigma = 6 % (12 pairs, 20 spans, nothing
/// changed), the minimum detectable effect is above 5 %, and in 2,000 draws not one has all three
/// hottest spans `unchanged` while nothing is flagged (that would be "unchanged" by silence);
/// `analyse` calls it inconclusive. Control: at sigma = 1 % the same check finds the spans
/// `unchanged` in nearly every draw, so the check can say `unchanged`.
#[test]
fn s1_too_much_noise_is_unresolved_never_unchanged() {
    let rule = Rule::default();
    let mut rng = Rng::new(3);
    let silent = |sigma: f64, rng: &mut Rng| {
        let mut n = 0u32;
        for _ in 0..2000 {
            let d = draw(rng, 12, 20, |_| 0.0, sigma);
            let t = test_spans(&d, &rule);
            n += u32::from(!any_flag(&t) && t.iter().take(3).all(|s| s.status == Status::Unchanged));
        }
        n
    };
    assert_eq!(silent(0.06, &mut rng), 0, "at sigma 6 % a quiet verdict is never given");
    assert!(silent(0.01, &mut rng) > 1900, "control: at sigma 1 % the spans are resolved as unchanged");
    let d = draw(&mut rng, 12, 20, |_| 0.0, 0.06);
    let mde = test_spans(&d, &rule)[0].mde;
    assert!(mde > 0.05 && mde < 0.15, "MDE at sigma 6 %, 12 pairs: {mde}");
}

/// **PR-S1, the interval.** Criterion: the 95 % t-interval of a span's mean log ratio covers the
/// true value 0.95 +- 0.01 of 20,000 seeded draws at 12 pairs. Control: a normal-quantile
/// interval (1.96 in place of 2.20) covers less than 0.94.
#[test]
fn s1_the_interval_covers_ninety_five_percent() {
    let rule = Rule::default();
    let mut rng = Rng::new(4);
    let delta = 0.03;
    let (mut covered, mut z_covered) = (0u32, 0u32);
    for _ in 0..20_000 {
        let d = draw(&mut rng, 12, 1, |_| delta, 0.03);
        let t = &test_spans(&d, &rule)[0];
        covered += u32::from(t.ci_lo <= delta && delta <= t.ci_hi);
        let half = 1.96 * t.sd_d / 12f64.sqrt();
        z_covered += u32::from((t.mean_d - delta).abs() <= half);
    }
    let coverage = f64::from(covered) / 20_000.0;
    let z = f64::from(z_covered) / 20_000.0;
    eprintln!("S1 coverage {coverage:.4}; a normal-quantile interval {z:.4}");
    assert!((coverage - 0.95).abs() <= 0.01, "coverage {coverage:.4}");
    assert!(z < 0.94, "control: the normal interval is too narrow ({z:.4})");
}

/// **A span's MDE is its own.** Criterion: of two spans in one comparison, the one whose pairs
/// scatter four times as much has a minimum detectable effect about four times as large (the first
/// draft took one value from the root span for all). Control: equal scatter gives equal MDEs.
#[test]
fn s1_the_minimum_detectable_effect_is_per_span() {
    let rule = Rule::default();
    let mut rng = Rng::new(5);
    let mut d = draw(&mut rng, 16, 2, |_| 0.0, 0.01);
    for v in &mut d[1] {
        *v *= 4.0;
    }
    let t = test_spans(&d, &rule);
    let ratio = t[1].mde.ln_1p() / t[0].mde.ln_1p();
    assert!((ratio - t[1].sd_d / t[0].sd_d).abs() < 0.05 * ratio && ratio > 2.5, "{ratio}");
    let same = test_spans(&draw(&mut rng, 16, 2, |_| 0.0, 0.01), &rule);
    assert!((same[0].mde / same[1].mde - 1.0).abs() < 0.8, "equal scatter, comparable MDE");
}

// ---------------------------------------------------------------------------------------------
// Summaries to compare
// ---------------------------------------------------------------------------------------------

fn span(name: &str, self_ms: f64, total_self_ms: f64) -> SpanEntry {
    let ns = (self_ms * 1e6) as u64;
    SpanEntry {
        id: 0,
        name: name.to_owned(),
        module: "m".into(),
        file: "f.rs".into(),
        line: 1,
        level: "L0".into(),
        count: 1,
        total_ns: ns,
        self_ns: ns,
        work_ns: ns,
        wall_ns: ns,
        parallelism: Some(1.0),
        tree_work_ns: ns,
        busy_threads: Some(1.0),
        p50_ns: ns,
        p90_ns: ns,
        p99_ns: ns,
        max_ns: ns,
        self_pct: 100.0 * self_ms / total_self_ms,
        counters_per_call: BTreeMap::new(),
        paths: Vec::new(),
    }
}

/// A frame-less summary of a `read` run whose spans took `spans` (name, milliseconds of self
/// time), with the counters and the load and canary of its run.
fn summary(spans: &[(&str, f64)], counters: &[(&str, u64)], load: f64, canary: f64) -> Summary {
    let total: f64 = spans.iter().map(|s| s.1).sum();
    Summary {
        schema: SCHEMA.to_owned(),
        build: Build {
            git: "abc".into(),
            dirty: Some(false),
            profile: "release".into(),
            features: vec!["prof".into()],
            rustc: "rustc".into(),
            wgpu: "30".into(),
            os: "linux-x86_64".into(),
        },
        host: Host {
            cpu: "cpu".into(),
            cores: 8,
            threads_used: 8,
            gpu: None,
            load: Load {
                basis: "other-processes".into(),
                before: Some(load),
                during_mean: Some(load),
                during_max: Some(load),
                samples: 4,
                canary_ms: canary,
                canary_after_ms: canary,
            },
        },
        run: Run {
            command: "cav profile run town --script read".into(),
            scene: "town".into(),
            script: "read".into(),
            params: BTreeMap::new(),
            tags: BTreeMap::new(),
            started_unix_s: 0,
            wall_s: total / 1e3,
        },
        frames: Frames {
            n: 0,
            budget_ms: 16.7,
            budget_enforced: false,
            hist: Hist { edges_ms: vec![0.0], counts: vec![0] },
            mean_ms: 0.0,
            p50_ms: 0.0,
            p90_ms: 0.0,
            p99_ms: 0.0,
            max_ms: 0.0,
            over_budget: OverBudget { n: 0, fraction: 0.0, worst: Vec::new() },
            bound: Bound::Unknown,
            asked: 0,
            stopped_early: false,
            read_share: 1.0,
        },
        spans: spans.iter().map(|(n, ms)| span(n, *ms, total)).collect(),
        counters: counters
            .iter()
            .map(|(n, v)| CounterEntry {
                name: (*n).to_owned(),
                class: "work".into(),
                unit: String::new(),
                value: *v,
            })
            .collect(),
        gauges: Vec::new(),
        trace: TraceInfo { file: None, events: 0, bytes: 0, dropped: 0, records_lost: 0, truncated: false },
        hotspots: Vec::new(),
        slow_frames: SlowFrames {
            status: "ok".into(),
            n_slow: 0,
            excess_ms: 0.0,
            spread_ms: 0.0,
            distinct: false,
            entries: Vec::new(),
            isolated_hitches: Vec::new(),
        },
        verdict: Verdict { text: String::new(), word: "ok".into(), exit: 0 },
    }
}

const SPANS: [(&str, f64); 6] = [
    ("read.walk", 400.0),
    ("read.quadrature", 250.0),
    ("octree.build", 150.0),
    ("read.setup", 100.0),
    ("read.local", 60.0),
    ("read.chunk_open", 40.0),
];

/// `n` pairs of the six spans: each span's time in a run is its base times `exp(N(0, sigma/√2))`
/// (so a pair's log ratio has standard deviation sigma), and B's `read.walk` is `walk` times A's.
fn pairs(n: usize, sigma: f64, walk: f64, seed: u64, counter: (u64, u64)) -> Vec<(Summary, Summary)> {
    let mut rng = Rng::new(seed);
    let s = sigma / 2f64.sqrt();
    (0..n)
        .map(|_| {
            let mut run = |factor: &dyn Fn(&str) -> f64, c: u64| {
                let spans: Vec<(&str, f64)> = SPANS
                    .iter()
                    .map(|(name, ms)| (*name, ms * factor(name) * (s * rng.normal()).exp()))
                    .collect();
                summary(&spans, &[("read.leaves_read", c), ("read.nodes_visited", 700)], 0.05, 5.0)
            };
            let a = run(&|_| 1.0, counter.0);
            let b = run(&|name| if name == "read.walk" { walk } else { 1.0 }, counter.1);
            (a, b)
        })
        .collect()
}

fn go(p: &[(Summary, Summary)], fail: FailOn) -> super::compare::Report {
    analyse("compare", p, None, &Rule::default(), fail)
}

fn flagged(r: &super::compare::Report) -> Vec<&str> {
    r.spans
        .iter()
        .filter(|s| matches!(s.status, Status::Regression | Status::Improvement))
        .map(|s| s.name.as_str())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// PR-S2 (planted slowdown), on summaries; the real runs are in `tests/compare.rs`
// ---------------------------------------------------------------------------------------------

/// **PR-S2, the planted slowdown is found and nothing else is.** Criterion: B's `read.walk` 50 %
/// slower over 12 pairs at sigma = 2 %: exactly `read.walk` is flagged, as a regression of about
/// +50 % whose interval holds 50 %, the verdict is `regression`, the exit 2 and the line says so.
/// Control: planted +0 % flags nothing, the verdict is `unchanged` and the exit 0.
#[test]
fn s2_a_planted_slowdown_is_flagged_alone_and_a_zero_plant_flags_nothing() {
    let r = go(&pairs(12, 0.02, 1.5, 11, (688, 688)), FailOn::Regression);
    assert_eq!(flagged(&r), ["read.walk"], "{}", super::compare::render(&r));
    let walk = &r.spans[0];
    assert_eq!(walk.status, Status::Regression);
    assert!(walk.ci_lo_pct < 50.0 && 50.0 < walk.ci_hi_pct, "[{}, {}]", walk.ci_lo_pct, walk.ci_hi_pct);
    assert_eq!((r.verdict.word.as_str(), r.verdict.exit), ("regression", 2));
    assert!(r.verdict.text.starts_with("COMPARE regression: read.walk +"), "{}", r.verdict.text);
    assert!(r.verdict.text.ends_with("rc=2"), "{}", r.verdict.text);
    // The sensitivity column agrees on a change this clear.
    assert!(walk.signed_rank_p < 0.01);

    let none = go(&pairs(12, 0.02, 1.0, 11, (688, 688)), FailOn::Regression);
    assert!(flagged(&none).is_empty(), "{}", super::compare::render(&none));
    assert_eq!((none.verdict.word.as_str(), none.verdict.exit), ("unchanged", 0));
}

/// **A faster build is an improvement, not a failure.** Criterion: `read.walk` 30 % faster is
/// flagged as an improvement, the verdict `improved`, exit 0 (3 only under `--fail-on any`).
/// Control: the same data read as slower (A and B swapped) exits 2.
#[test]
fn an_improvement_is_not_a_failure() {
    let p = pairs(12, 0.02, 0.7, 12, (688, 688));
    let r = go(&p, FailOn::Regression);
    assert_eq!(r.spans[0].status, Status::Improvement);
    assert_eq!((r.verdict.word.as_str(), r.verdict.exit), ("improved", 0));
    assert_eq!(go(&p, FailOn::Any).verdict.exit, 3);
    let swapped: Vec<_> = p.into_iter().map(|(a, b)| (b, a)).collect();
    assert_eq!(go(&swapped, FailOn::Regression).verdict.exit, 2);
}

/// **`--fail-on work` lets timings through.** Criterion: a +50 % `read.walk` with work unchanged
/// exits 0 under `work` (and the verdict word is still `regression`), and a counter rise exits 2
/// under it. Control: the default fails the timing.
#[test]
fn fail_on_work_shows_a_timing_change_and_only_a_counter_fails() {
    let slow = pairs(12, 0.02, 1.5, 13, (688, 688));
    let r = go(&slow, FailOn::Work);
    assert_eq!((r.verdict.word.as_str(), r.verdict.exit), ("regression", 0));
    assert_eq!(go(&slow, FailOn::Regression).verdict.exit, 2);
    let more = pairs(12, 0.02, 1.0, 13, (688, 689));
    assert_eq!(go(&more, FailOn::Work).verdict.exit, 2);
}

// ---------------------------------------------------------------------------------------------
// PR-S4: counters, exactly
// ---------------------------------------------------------------------------------------------

/// **PR-S4, a counter changed by one is flagged.** Criterion: `read.leaves_read` 688 against 689
/// in every pair is `rose`, exit 2, named in the verdict line with both values, whatever the noise
/// (sigma = 6 %). Controls: unchanged counters exit 0; a fall exits 0, and 3 under `--fail-on
/// any`; a counter that differs between pairs of one build is `unstable`, not a verdict.
#[test]
fn s4_a_work_counter_changed_by_one_is_flagged_and_a_fall_is_not_a_failure() {
    let up = go(&pairs(12, 0.06, 1.0, 21, (688, 689)), FailOn::Regression);
    let leaves = up.counters.iter().find(|c| c.name == "read.leaves_read").unwrap();
    assert_eq!((leaves.a, leaves.b, leaves.status), (688, 689, CounterStatus::Rose));
    assert_eq!((up.verdict.word.as_str(), up.verdict.exit), ("regression", 2));
    assert!(up.verdict.text.contains("read.leaves_read 688→689"), "{}", up.verdict.text);
    let nodes = up.counters.iter().find(|c| c.name == "read.nodes_visited").unwrap();
    assert_eq!(nodes.status, CounterStatus::Unchanged);

    let same = go(&pairs(12, 0.02, 1.0, 21, (688, 688)), FailOn::Regression);
    assert_eq!(same.verdict.exit, 0, "{}", same.verdict.text);
    let down = pairs(12, 0.02, 1.0, 21, (688, 687));
    let r = go(&down, FailOn::Regression);
    assert_eq!((r.verdict.word.as_str(), r.verdict.exit), ("improved", 0));
    assert_eq!(go(&down, FailOn::Any).verdict.exit, 3);

    let mut shaky = pairs(12, 0.02, 1.0, 21, (688, 688));
    shaky[3].0.counters[0].value = 700;
    let r = go(&shaky, FailOn::Regression);
    assert_eq!(r.counters[0].status, CounterStatus::Unstable);
    assert_eq!(r.verdict.exit, 0);
}

// ---------------------------------------------------------------------------------------------
// Pairs dropped, too few, more asked for
// ---------------------------------------------------------------------------------------------

fn calibration() -> Noise {
    let a = pairs(10, 0.02, 1.0, 31, (688, 688));
    Noise::from_pairs("town --script read", &a, &Rule::default())
}

/// **A pair on a busy or a slower machine is dropped, and said.** Criterion: against a
/// calibration at 5 % load and a 5.0 ms canary, a pair whose A run saw 45 % load, and one whose B
/// run's canary read 5.8 ms, are dropped with the reason, `pairs_used` is 10 of 12 and the line
/// shows `n=10/12`. Control: with no calibration the same 12 pairs are all used.
#[test]
fn a_pair_that_ran_busy_or_slow_is_dropped_with_its_reason() {
    let noise = calibration();
    assert!(noise.canary_ms > 4.9 && noise.canary_ms < 5.1);
    let mut p = pairs(12, 0.02, 1.0, 32, (688, 688));
    p[2].0.host.load.during_mean = Some(0.45);
    p[7].1.host.load.canary_ms = 5.8;
    p[7].1.host.load.canary_after_ms = 5.8;
    let r = analyse("compare", &p, Some(&noise), &Rule::default(), FailOn::Regression);
    assert_eq!((r.pairs_run, r.pairs_used), (12, 10));
    assert_eq!(r.dropped.iter().map(|d| d.pair).collect::<Vec<_>>(), [3, 8]);
    assert!(r.dropped[0].why.starts_with("load 45 % in A"), "{}", r.dropped[0].why);
    assert!(r.dropped[1].why.starts_with("canary 5.80 ms in B"), "{}", r.dropped[1].why);
    assert!(r.verdict.text.contains("n=10/12"), "{}", r.verdict.text);
    let kept = analyse("compare", &p, None, &Rule::default(), FailOn::Regression);
    assert_eq!((kept.pairs_run, kept.pairs_used), (12, 12), "control: no calibration, no drops");
}

/// **Fewer than eight usable pairs is `inconclusive`, never a guess.** Criterion: with 7 pairs, a
/// +3 % and even a +50 % in `read.walk` give the verdict `inconclusive` (exit 4) and flag nothing,
/// while a work counter that rose still exits 2 (it needs no pairs). Noise too large for the
/// resolution (sigma = 6 %, 12 pairs) is also `inconclusive`, and exits 0 under `--fail-on work`.
/// Control: 12 pairs at sigma = 1 % and no change is `unchanged`, exit 0.
#[test]
fn too_few_pairs_or_too_much_noise_is_inconclusive_with_exit_4() {
    for walk in [1.03, 1.5] {
        let few = go(&pairs(7, 0.02, walk, 41, (688, 688)), FailOn::Regression);
        assert_eq!(
            (few.verdict.word.as_str(), few.verdict.exit),
            ("inconclusive", 4),
            "{}",
            few.verdict.text
        );
        assert!(flagged(&few).is_empty(), "nothing is flagged on seven pairs");
    }
    let rose = go(&pairs(7, 0.02, 1.0, 41, (688, 689)), FailOn::Regression);
    assert_eq!(rose.verdict.exit, 2, "an exact counter needs no pairs");
    let noisy = go(&pairs(12, 0.06, 1.0, 41, (688, 688)), FailOn::Regression);
    assert_eq!(
        (noisy.verdict.word.as_str(), noisy.verdict.exit),
        ("inconclusive", 4),
        "{}",
        noisy.verdict.text
    );
    assert_eq!(go(&pairs(12, 0.06, 1.0, 41, (688, 688)), FailOn::Work).verdict.exit, 0);
    let quiet = go(&pairs(12, 0.01, 1.0, 41, (688, 688)), FailOn::Regression);
    assert_eq!((quiet.verdict.word.as_str(), quiet.verdict.exit), ("unchanged", 0), "{}", quiet.verdict.text);
}

/// **More pairs are asked for while the resolution is not reached.** Criterion: at sigma = 4 % and
/// 12 pairs the MDE of the hottest spans is above 5 % and `wants_more_pairs` says so until the cap
/// (20); at sigma = 1 % it does not. Control: at the cap it never asks.
#[test]
fn pairs_are_added_while_the_resolution_is_not_reached_up_to_the_cap() {
    let noisy = go(&pairs(12, 0.04, 1.0, 51, (688, 688)), FailOn::Regression);
    assert!(noisy.mde_pct.unwrap() > 5.0, "{:?}", noisy.mde_pct);
    assert!(wants_more_pairs(&noisy, 20));
    assert!(!wants_more_pairs(&noisy, 12), "the cap holds");
    let quiet = go(&pairs(12, 0.01, 1.0, 51, (688, 688)), FailOn::Regression);
    assert!(quiet.mde_pct.unwrap() < 5.0);
    assert!(!wants_more_pairs(&quiet, 20));
}

/// **Two sides must be the same work.** Criterion: different scenes, or different numbers of
/// runs, are refused with a message. Control: the same pairs rejoin.
#[test]
fn a_comparison_of_different_work_is_refused() {
    let p = pairs(3, 0.02, 1.0, 61, (1, 1));
    let (a, mut b): (Vec<_>, Vec<_>) = p.into_iter().unzip();
    assert!(pair_up(a.clone(), b.clone()).is_ok());
    b[1].run.scene = "world-box".into();
    assert!(pair_up(a.clone(), b.clone()).unwrap_err().contains("not the same work"));
    b.pop();
    assert!(pair_up(a, b).unwrap_err().contains("3 runs and B has 2"));
}

/// **A span not in both builds is untested, not dropped.** Criterion: a span that B lacks in some
/// pair is listed in `untested` and does not shift the others' verdicts; one under 1 % of the run
/// is not tested either. Control: the same run with the span present tests it.
#[test]
fn a_span_missing_from_a_run_or_below_one_percent_is_untested() {
    let mut p = pairs(12, 0.02, 1.0, 71, (1, 1));
    p[4].1.spans.retain(|s| s.name != "read.local");
    let r = go(&p, FailOn::Regression);
    assert!(r.untested.contains(&"read.local".to_owned()));
    assert!(!r.spans.iter().any(|s| s.name == "read.local"));
    assert_eq!(r.spans.len(), 5);
    let whole = go(&pairs(12, 0.02, 1.0, 71, (1, 1)), FailOn::Regression);
    assert!(whole.spans.iter().any(|s| s.name == "read.local"));
    assert_eq!(whole.tested, 6);
}

// ---------------------------------------------------------------------------------------------
// The calibration
// ---------------------------------------------------------------------------------------------

/// **The calibration says what pairs can resolve.** Criterion: from A/A pairs with sigma = 2 %,
/// the stored spread of each span is within 60 % of 2 %, and their mean within 20 % (10 pairs: chi-square scatter of 24 %; a first draft of this bound said 35 % for each span, which would fail one span in eight by chance), and the
/// predicted MDE at 12 pairs is within 40 % of what `analyse` reports on fresh pairs of the same
/// noise; it falls as pairs rise. The file round-trips; another schema is refused. Control: a
/// calibration of sigma = 6 % predicts a larger MDE than one of 2 %.
#[test]
fn calibration_predicts_what_a_comparison_will_resolve() {
    let rule = Rule::default();
    let quiet = calibration();
    // Ten pairs' sample deviation scatters by 1/sqrt(2 * 9) = 24 % (chi-square): each span
    // within 60 % of the true 2 %, and the mean of the six within 20 %.
    for s in &quiet.spans {
        assert!((s.sd_pct / 2.0 - 1.0).abs() < 0.6, "{} {}", s.name, s.sd_pct);
    }
    let mean_sd = quiet.spans.iter().map(|s| s.sd_pct).sum::<f64>() / quiet.spans.len() as f64;
    assert!((mean_sd / 2.0 - 1.0).abs() < 0.2, "{mean_sd}");
    let predicted = quiet.predicted_mde_pct(12, &rule).unwrap();
    let fresh = go(&pairs(12, 0.02, 1.0, 81, (1, 1)), FailOn::Regression).mde_pct.unwrap();
    assert!((predicted / fresh - 1.0).abs() < 0.4, "predicted {predicted} against {fresh}");
    assert!(quiet.predicted_mde_pct(20, &rule).unwrap() < predicted);
    let loud = Noise::from_pairs("x", &pairs(10, 0.06, 1.0, 82, (1, 1)), &rule);
    assert!(loud.predicted_mde_pct(12, &rule).unwrap() > 2.0 * predicted);
    // The file.
    let dir = std::env::temp_dir().join(format!("cav-noise-{}", std::process::id()));
    let file = dir.join("noise.json");
    quiet.write(file.to_str().unwrap()).unwrap();
    assert_eq!(Noise::read(file.to_str().unwrap()).unwrap(), quiet);
    let text = std::fs::read_to_string(&file).unwrap().replace("cav-noise/1", "cav-noise/9");
    std::fs::write(&file, text).unwrap();
    assert!(Noise::read(file.to_str().unwrap()).unwrap_err().contains("cav-noise/9"));
    let _ = std::fs::remove_dir_all(dir);
}

/// **`diff` reads what `compare` wrote.** Criterion: summaries written under `a/NN` and `b/NN` are
/// read back as the same pairs and give the same report as the in-memory comparison; a single
/// `summary.json` per side is one pair (inconclusive for time, exact for counters). Control: a side
/// with no summary is an error naming the path.
#[test]
fn diff_reads_the_directories_compare_writes() {
    let dir = std::env::temp_dir().join(format!("cav-diff-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = pairs(10, 0.02, 1.5, 91, (688, 689));
    for (i, (a, b)) in p.iter().enumerate() {
        for (side, s) in [("a", a), ("b", b)] {
            let d = dir.join(side).join(format!("{:02}", i + 1));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("summary.json"), serde_json::to_string(s).unwrap()).unwrap();
        }
    }
    let a = super::compare::read_side(dir.join("a").to_str().unwrap()).unwrap();
    let b = super::compare::read_side(dir.join("b").to_str().unwrap()).unwrap();
    let read = analyse("diff", &pair_up(a, b).unwrap(), None, &Rule::default(), FailOn::Regression);
    let direct = analyse("diff", &p, None, &Rule::default(), FailOn::Regression);
    assert_eq!(read, direct);
    assert_eq!(read.verdict.exit, 2);
    let one = super::compare::read_side(dir.join("a/01/summary.json").to_str().unwrap()).unwrap();
    assert_eq!(one.len(), 1);
    let single =
        analyse("diff", &pair_up(one.clone(), one).unwrap(), None, &Rule::default(), FailOn::Regression);
    assert_eq!(single.verdict.word, "inconclusive");
    assert!(
        super::compare::read_side(dir.join("nothing").to_str().unwrap()).unwrap_err().contains("nothing")
    );
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------------------------------------
// The review of PR 411: the floor, the alternation, a span only one build ran
// ---------------------------------------------------------------------------------------------

/// **The 2 % size floor is part of the rule.** Criterion: a true +1 % change measured to 0.2 %
/// (12 pairs) is significant (p below 1e-6) and is still `unchanged`, not flagged, because it is
/// under the 2 % floor; the same noise at +3 % is flagged. Controls: with `--threshold 0` the +1 %
/// is flagged (so a build without the floor fails this test), and at +3 % the floor does not hide it.
#[test]
fn the_size_floor_keeps_a_significant_but_small_change_from_being_flagged() {
    let mut rng = Rng::new(7);
    let mut run = |change: f64, rule: &Rule| {
        let d = draw(&mut rng, 12, 1, |_| (1.0 + change).ln(), 0.002);
        test_spans(&d, rule)[0]
    };
    let floor = Rule::default();
    let small = run(0.01, &floor);
    assert!(small.p < 1e-6, "the change is significant: p {}", small.p);
    assert_eq!(small.status, Status::Unchanged, "under the 2 % floor");
    assert_eq!(run(0.03, &floor).status, Status::Regression);
    let no_floor = Rule { threshold: 0.0, ..Rule::default() };
    assert_eq!(run(0.01, &no_floor).status, Status::Regression, "control: without the floor it is flagged");
}

/// **Pairs alternate.** Criterion: pair `i` runs A then B for even `i` and B then A for odd, so ten
/// pairs run A,B,B,A,A,B,B,A,A,B,B,A,...; `run_pair_with` calls its runner in that order and returns
/// A's summary first whatever the order. Control: a runner order forced to "A then B" (what a
/// build that forgot to alternate would do) differs from the criterion from the second pair on.
#[test]
fn pairs_alternate_a_then_b_and_b_then_a() {
    use super::pairs::{Which, pair_order, run_pair_with};
    let mut seen = Vec::new();
    for i in 0..10 {
        let mut order = Vec::new();
        let (a, b) = run_pair_with(i, &mut |w| {
            order.push(w);
            Ok(summary(&[("x", if w == Which::A { 1.0 } else { 2.0 })], &[], 0.0, 5.0))
        })
        .unwrap();
        assert_eq!((a.spans[0].self_ns, b.spans[0].self_ns), (1_000_000, 2_000_000), "A first in the result");
        seen.extend(order);
    }
    let expected: Vec<Which> = (0..5).flat_map(|_| [Which::A, Which::B, Which::B, Which::A]).collect();
    assert_eq!(seen, expected);
    let forced: Vec<Which> = (0..10).flat_map(|_| [Which::A, Which::B]).collect();
    assert_ne!(seen, forced, "control: no alternation is a different order");
    assert_eq!(pair_order(3), [Which::B, Which::A]);
    // A failed run stops the pair.
    assert!(run_pair_with(0, &mut |_| Err("boom".to_owned())).is_err());
}

/// **A build that does new work under a new name is a regression.** Criterion: 12 identical pairs
/// where B also runs a span `read.new` that is 23 % of B's run (A has no such span) give the verdict
/// `regression`, exit 2, the span listed under `appeared` and in the line; the same with the span in
/// A only is `improved`, exit 0 (`vanished`). Controls: the same pairs without the extra span are
/// `unchanged`, exit 0; a new span under 1 % of the run is not listed; under `--fail-on work` the
/// appearance does not fail.
#[test]
fn a_span_only_one_build_ran_is_read_by_the_verdict() {
    let mut p = pairs(12, 0.005, 1.0, 101, (1, 1));
    for (_, b) in &mut p {
        b.spans.push(span("read.new", 300.0, 1000.0 + 300.0));
    }
    let r = go(&p, FailOn::Regression);
    assert_eq!(r.appeared.len(), 1, "{}", super::compare::render(&r));
    assert_eq!(r.appeared[0].name, "read.new");
    assert!((r.appeared[0].share_pct - 23.0).abs() < 1.0, "{}", r.appeared[0].share_pct);
    assert_eq!((r.verdict.word.as_str(), r.verdict.exit), ("regression", 2), "{}", r.verdict.text);
    assert!(r.verdict.text.contains("read.new appeared"), "{}", r.verdict.text);
    assert_eq!(go(&p, FailOn::Work).verdict.exit, 0);

    let swapped: Vec<_> = p.iter().cloned().map(|(a, b)| (b, a)).collect();
    let v = go(&swapped, FailOn::Regression);
    assert_eq!(v.vanished.len(), 1);
    assert_eq!((v.verdict.word.as_str(), v.verdict.exit), ("improved", 0), "{}", v.verdict.text);

    let none = go(&pairs(12, 0.005, 1.0, 101, (1, 1)), FailOn::Regression);
    assert!(none.appeared.is_empty() && none.vanished.is_empty());
    assert_eq!((none.verdict.word.as_str(), none.verdict.exit), ("unchanged", 0), "{}", none.verdict.text);

    let mut tiny = pairs(12, 0.005, 1.0, 101, (1, 1));
    for (_, b) in &mut tiny {
        b.spans.push(span("read.tiny", 3.0, 1003.0));
    }
    assert!(go(&tiny, FailOn::Regression).appeared.is_empty(), "under 1 % of the run is not listed");
}

/// **Time moved between names is not time added** (second review, IMPORTANT 1). Criterion: a pure
/// rename of `read.walk` and an extraction of 30 % of its time into a new span, each with the total
/// unchanged, are never `regression` and never exit 2; the new span still shows as `appeared`. A
/// rename with noise too large to resolve the total is `inconclusive` (exit 4), not a guess. Control:
/// the add-only case (`a_span_only_one_build_ran_is_read_by_the_verdict`) is still `regression`, and
/// so is an extraction that also adds 20 % of the run, because the total then rose.
#[test]
fn time_moved_between_span_names_is_not_a_regression() {
    let total: f64 = SPANS.iter().map(|(_, ms)| ms).sum();
    let walk = SPANS.iter().find(|(n, _)| *n == "read.walk").unwrap().1;

    let mut rename = pairs(12, 0.005, 1.0, 121, (1, 1));
    for (_, b) in &mut rename {
        b.spans.iter_mut().find(|s| s.name == "read.walk").unwrap().name = "read.stride".into();
    }
    let r = go(&rename, FailOn::Regression);
    assert_eq!((r.appeared.len(), r.vanished.len()), (1, 1), "{}", super::compare::render(&r));
    assert_eq!((r.verdict.word.as_str(), r.verdict.exit), ("unchanged", 0), "{}", r.verdict.text);

    let extract = |extra: f64| {
        let mut p = pairs(12, 0.005, 1.0, 122, (1, 1));
        for (_, b) in &mut p {
            let w = b.spans.iter_mut().find(|s| s.name == "read.walk").unwrap();
            w.self_ns = (w.self_ns as f64 * 0.7) as u64;
            b.spans.push(span("read.new", 0.3 * walk + extra, total));
            if let Some(e) = b.spans.last_mut() {
                e.self_ns = ((0.3 * walk + extra) * 1e6) as u64;
            }
        }
        go(&p, FailOn::Regression)
    };
    let moved = extract(0.0);
    assert_eq!(moved.appeared.len(), 1, "{}", super::compare::render(&moved));
    assert_ne!(moved.verdict.word, "regression", "{}", moved.verdict.text);
    assert_ne!(moved.verdict.exit, 2, "{}", moved.verdict.text);
    let added = extract(0.2 * total);
    assert_eq!(
        (added.verdict.word.as_str(), added.verdict.exit),
        ("regression", 2),
        "{}",
        added.verdict.text
    );

    // A total too noisy to resolve: the rename cannot be called either way.
    let mut noisy = pairs(12, 0.005, 1.0, 123, (1, 1));
    let mut rng = Rng::new(124);
    for (_, b) in &mut noisy {
        // Noise only in the renamed span: every tested span resolves, the total does not.
        let k = (0.3 * rng.normal()).exp();
        let w = b.spans.iter_mut().find(|s| s.name == "read.walk").unwrap();
        w.self_ns = (w.self_ns as f64 * k) as u64;
        w.name = "read.stride".into();
    }
    let n = go(&noisy, FailOn::Regression);
    assert_eq!((n.verdict.word.as_str(), n.verdict.exit), ("inconclusive", 4), "{}", n.verdict.text);
}

/// **An improvement elsewhere does not hide an unresolved hot span.** Criterion: one span flagged
/// faster while the hottest span is too noisy to resolve gives `improved` and a line that still says
/// `1 unresolved` (or more). Control: with no noisy span the line has no such count.
#[test]
fn an_improvement_with_an_unresolved_hot_span_says_so() {
    let mut p = pairs(12, 0.002, 1.0, 111, (1, 1));
    let mut rng = Rng::new(112);
    for (a, b) in &mut p {
        // Noise (sigma 15 %) in the hottest span of B only; read.local 30 % faster in B.
        b.spans[0].self_ns = (b.spans[0].self_ns as f64 * (0.15 * rng.normal()).exp()) as u64;
        let _ = a;
        let local = b.spans.iter_mut().find(|s| s.name == "read.local").unwrap();
        local.self_ns = (local.self_ns as f64 * 0.7) as u64;
    }
    let r = go(&p, FailOn::Regression);
    assert!(r.verdict.text.contains("unresolved"), "{}", r.verdict.text);
    assert!(r.spans.iter().any(|s| s.status == Status::Improvement), "{}", super::compare::render(&r));
    let quiet = go(&pairs(12, 0.002, 0.7, 111, (1, 1)), FailOn::Regression);
    assert!(!quiet.verdict.text.contains("unresolved"), "{}", quiet.verdict.text);
}
