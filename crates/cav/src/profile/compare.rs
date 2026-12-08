//! `cav profile compare` and `diff`: the one rule that says whether two builds differ
//! (`docs/research/profiler.md` §6.4, `PR-S1` to `PR-S4`).
//!
//! **The rule, stated once.** The unit is a *pair*: the same run made with build A and with build B,
//! one after the other, the order alternating from pair to pair so that slow drift falls on both.
//! For a span, the pair's number is `d = ln(x_B / x_A)`, with `x` the span's self time per frame
//! (per run for the scripts that draw no frames). For each tested span:
//!
//! 1. a paired *t*-test on its `d` (`n - 1` degrees of freedom, two-sided);
//! 2. Benjamini–Hochberg at 5 % over the `m <= 20` tested spans (the hottest in A, each at least
//!    1 % of the run);
//! 3. the span is **flagged** iff BH rejects it *and* `|mean d| >= ln(1.02)` (the size floor,
//!    `--threshold`); the direction is the sign of the mean;
//! 4. the **interval** is the 95 % *t*-interval of the mean `d`, back-transformed to a percentage;
//! 5. the per-span **minimum detectable effect** is `(t(1 - 0.05/(2m)) + t(0.9)) * s / sqrt(n)` with
//!    `s` that span's own sample standard deviation; a span that is not flagged is `unchanged` only
//!    if its MDE is within `--resolution` (default 5 %), else `unresolved`;
//! 6. a pair is **dropped** when the machine's load or its speed canary during either run was beyond
//!    what the calibration (`cav profile calibrate`) saw; fewer than 8 usable pairs, or nothing
//!    flagged while one of the three hottest spans is unresolved, is `inconclusive` (exit 4);
//! 7. `work.*` counters are compared **exactly**, with no noise to argue with: a rise is a
//!    regression on any machine.
//!
//! Units: `d` is a natural-log ratio (dimensionless); a `_pct` is a percentage change
//! (`100 * (exp(d) - 1)`); times are nanoseconds in the summaries and milliseconds in the report.
//! The rule is [`test_spans`]; [`analyse`] feeds it from summaries and adds the counters, the load
//! and the verdict, so the synthetic power tests run the very function the command line uses.

use std::collections::BTreeMap;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::model::Summary;
use super::noise::Noise;
use super::stats;

/// The report's schema version string.
pub const SCHEMA: &str = "cav-compare/1";

/// The constants of the rule. [`Rule::default`] is the research note's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Rule {
    /// The size floor on a flagged change, as a fraction (0.02 is 2 %): `--threshold`.
    pub threshold: f64,
    /// The smallest change the caller wants resolved, as a fraction (0.05): `--resolution`.
    pub resolution: f64,
    /// The false-discovery rate of Benjamini–Hochberg, and the level of the intervals' complement.
    pub alpha: f64,
    /// The most spans tested at once (20).
    pub max_spans: usize,
    /// A span must be at least this share (percent) of the run's self time to be tested (1).
    pub min_share_pct: f64,
    /// Fewer usable pairs than this is `inconclusive` (8).
    pub min_pairs: usize,
}

impl Default for Rule {
    fn default() -> Self {
        Self {
            threshold: 0.02,
            resolution: 0.05,
            alpha: 0.05,
            max_spans: 20,
            min_share_pct: 1.0,
            min_pairs: 8,
        }
    }
}

/// What the rule says about one span.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// Flagged: slower in B.
    Regression,
    /// Flagged: faster in B (never a failure).
    Improvement,
    /// Not flagged, and the sample could have seen `--resolution`.
    Unchanged,
    /// Not flagged, and the noise is too large to say whether a change of `--resolution` is there.
    Unresolved,
}

/// The rule's output for one span: the numbers behind a [`Status`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanTest {
    /// Pairs used.
    pub n: usize,
    /// Mean of `d` (a natural-log ratio).
    pub mean_d: f64,
    /// Sample standard deviation of `d`.
    pub sd_d: f64,
    /// Two-sided paired-*t* p-value.
    pub p: f64,
    /// Lower end of the 95 % *t*-interval of the mean `d`.
    pub ci_lo: f64,
    /// Upper end of the 95 % *t*-interval of the mean `d`.
    pub ci_hi: f64,
    /// The minimum detectable effect, as a fraction (`exp(mde) - 1`); infinite for fewer than 2 pairs.
    pub mde: f64,
    /// The exact signed-rank p-value (a sensitivity check beside the *t*, never the gate).
    pub signed_rank_p: f64,
    /// The verdict on this span.
    pub status: Status,
}

/// The rule on `d[j][i]`, the log ratio of span `j` in pair `i` (every span has the same number of
/// pairs; at most [`Rule::max_spans`] spans are meant to be passed: the caller picks them).
///
/// This is the whole of the rule; the synthetic tests of `PR-S1` call it directly.
#[must_use]
pub fn test_spans(d: &[Vec<f64>], rule: &Rule) -> Vec<SpanTest> {
    debug_assert!(d.len() <= rule.max_spans, "the caller picks at most {} spans", rule.max_spans);
    let m = d.len();
    if m == 0 {
        return Vec::new();
    }
    let n = d[0].len();
    let df = n.saturating_sub(1) as f64;
    let (t_ci, t_bh, t_power) = if n >= 2 {
        (
            stats::t_quantile(1.0 - rule.alpha / 2.0, df),
            stats::t_quantile(1.0 - rule.alpha / (2.0 * m as f64), df),
            stats::t_quantile(0.9, df),
        )
    } else {
        (f64::INFINITY, f64::INFINITY, f64::INFINITY)
    };
    let stat: Vec<(f64, f64, f64)> = d
        .iter()
        .map(|x| {
            if n < 2 {
                return (x.first().copied().unwrap_or(0.0), f64::NAN, 1.0);
            }
            let (mean, sd) = stats::mean_sd(x);
            let se = sd / (n as f64).sqrt();
            let p = if se > 0.0 {
                stats::t_two_sided_p(mean / se, df)
            } else if mean == 0.0 {
                1.0
            } else {
                0.0
            };
            (mean, sd, p)
        })
        .collect();
    let p: Vec<f64> = stat.iter().map(|s| s.2).collect();
    let rejected = stats::benjamini_hochberg(&p, rule.alpha);
    let floor = (1.0 + rule.threshold).ln();
    stat.iter()
        .zip(&rejected)
        .zip(d)
        .map(|((&(mean, sd, p), &rejected), x)| {
            let se = sd / (n as f64).sqrt();
            let mde = if n >= 2 { ((t_bh + t_power) * se).exp() - 1.0 } else { f64::INFINITY };
            let flagged = rejected && mean.abs() >= floor;
            let status = if flagged {
                if mean > 0.0 { Status::Regression } else { Status::Improvement }
            } else if mde <= rule.resolution {
                Status::Unchanged
            } else {
                Status::Unresolved
            };
            SpanTest {
                n,
                mean_d: mean,
                sd_d: sd,
                p,
                ci_lo: mean - t_ci * se,
                ci_hi: mean + t_ci * se,
                mde,
                signed_rank_p: stats::signed_rank_p(x),
                status,
            }
        })
        .collect()
}

/// Which changes make the command fail (`--fail-on`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FailOn {
    /// A span flagged slower, or a `work.*` counter that rose (exit 2). The default.
    Regression,
    /// Only a rise in a `work.*` counter fails; timings are shown and never fail (the mode for a
    /// loaded machine, and for the build PC).
    Work,
    /// Any significant change fails: an improvement or a fall in work exits 3, a regression 2.
    Any,
}

impl FailOn {
    /// Reads `--fail-on`'s value.
    ///
    /// # Errors
    /// A word that is not `regression`, `work` or `any`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "regression" => Ok(Self::Regression),
            "work" => Ok(Self::Work),
            "any" => Ok(Self::Any),
            other => Err(format!("--fail-on {other}: regression, work or any")),
        }
    }
}

/// One span's line of the report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpanReport {
    /// The span's name.
    pub name: String,
    /// Its share of A's instrumented self time, percent.
    pub share_pct: f64,
    /// Mean self time per frame (per run for frameless scripts) in A, milliseconds.
    pub a_ms: f64,
    /// The same in B, milliseconds.
    pub b_ms: f64,
    /// The mean change, percent (`100 * (exp(mean d) - 1)`).
    pub change_pct: f64,
    /// Lower end of the 95 % interval of the change, percent.
    pub ci_lo_pct: f64,
    /// Upper end of the 95 % interval of the change, percent.
    pub ci_hi_pct: f64,
    /// The sample standard deviation of the pairs' log ratios, percent (the span's noise: what
    /// `cav profile calibrate` stores for an A/A comparison).
    pub sd_pct: f64,
    /// The paired-*t* p-value.
    pub p: f64,
    /// The signed-rank p-value (sensitivity, not the gate).
    pub signed_rank_p: f64,
    /// The span's minimum detectable effect, percent (`null` when it cannot be worked out).
    pub mde_pct: Option<f64>,
    /// The rule's verdict.
    pub status: Status,
}

/// A span that one build ran and the other never did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Presence {
    /// The span's name.
    pub name: String,
    /// Its share of the run that has it, percent of instrumented self time.
    pub share_pct: f64,
    /// Its mean self time per frame (per run for frameless scripts) in the run that has it, milliseconds.
    pub ms: f64,
}

/// What a `work.*` counter did between the builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CounterStatus {
    /// Identical in every pair.
    Unchanged,
    /// Larger in B (a regression, on any machine).
    Rose,
    /// Smaller in B (never a failure unless `--fail-on any`).
    Fell,
    /// Not the same from run to run within one build, so there is no exact comparison to make.
    Unstable,
}

/// One `work.*` counter's line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CounterReport {
    /// The counter's name.
    pub name: String,
    /// Its value in A (the first pair's, when unstable).
    pub a: u64,
    /// Its value in B.
    pub b: u64,
    /// `b / a`, when `a` is not zero.
    pub ratio: Option<f64>,
    /// The verdict.
    pub status: CounterStatus,
}

/// A pair that was not used, and why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Dropped {
    /// The pair's number, from 1.
    pub pair: usize,
    /// `load` or `canary`, with the numbers.
    pub why: String,
}

/// The machine's load and speed over the comparison.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LoadReport {
    /// Mean background load (0 to 1) during A's runs, when the platform says.
    pub a_load: Option<f64>,
    /// The same for B.
    pub b_load: Option<f64>,
    /// Mean canary time of A's runs, milliseconds.
    pub a_canary_ms: f64,
    /// Mean canary time of B's runs, milliseconds.
    pub b_canary_ms: f64,
    /// `b_canary / a_canary - 1`, percent: B ran on a slower machine by this much (a 5 % slower
    /// canary on B explains a 5 % slowdown).
    pub canary_change_pct: f64,
}

/// The verdict: one line and the exit code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Verdict {
    /// The word: `regression`, `improved`, `unchanged` or `inconclusive`.
    pub word: String,
    /// The process's exit code (0, 2, 3 or 4).
    pub exit: i32,
    /// The line printed last.
    pub text: String,
}

/// The whole result of a comparison: what `compare.json` holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Report {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// `compare` or `diff`.
    pub kind: String,
    /// The scene and script both builds ran.
    pub run: String,
    /// The constants of the rule.
    pub rule: Rule,
    /// What `--fail-on` was.
    pub fail_on: FailOn,
    /// Pairs run.
    pub pairs_run: usize,
    /// Pairs used (run less dropped).
    pub pairs_used: usize,
    /// The pairs that were dropped.
    pub dropped: Vec<Dropped>,
    /// How many spans were tested (`m`).
    pub tested: usize,
    /// The tested spans, hottest in A first.
    pub spans: Vec<SpanReport>,
    /// The spans that were not tested: beyond the 20, or present in only some of the runs.
    pub untested: Vec<String>,
    /// Spans at least 1 % of B's run that A never ran (new work under a new name, or a rename:
    /// the verdict reads them only through `total`, never alone).
    pub appeared: Vec<Presence>,
    /// Spans at least 1 % of A's run that B never ran.
    pub vanished: Vec<Presence>,
    /// The whole run: the paired log ratio of all instrumented self time per frame, tested alone
    /// (one test, no BH). It is what judges `appeared` and `vanished`: new work under a new name is a
    /// regression only if the total rose past the floor, and a rename or an extracted span moves
    /// time between names and leaves it unchanged. `None` below two usable pairs.
    pub total: Option<SpanReport>,
    /// The `work.*` counters, exactly.
    pub counters: Vec<CounterReport>,
    /// The machine's load and speed.
    pub load: LoadReport,
    /// The calibration used (`none` when there was none: no pair could be dropped for load).
    pub calibration: String,
    /// The largest MDE of the three hottest spans, percent (`null` when it cannot be worked out).
    pub mde_pct: Option<f64>,
    /// The verdict.
    pub verdict: Verdict,
}

/// The self time of every span in a summary, nanoseconds per frame (per run when no frame was
/// drawn), by name.
fn per_frame_self(s: &Summary) -> BTreeMap<&str, f64> {
    let frames = s.frames.n.max(1) as f64;
    s.spans.iter().map(|e| (e.name.as_str(), e.self_ns as f64 / frames)).collect()
}

fn mean(x: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = x.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    (n > 0).then(|| sum / n as f64)
}

fn pct(d: f64) -> f64 {
    100.0 * (d.exp() - 1.0)
}

/// The pairs' own check: which are used, and why the others are not. A pair is dropped when the
/// background load of either run was above twice the calibration's median (and at least ten points
/// above it, so a quiet machine's median of 1 % does not drop a pair at 3 %), or when either run's
/// canary is more than three of the calibration's standard deviations from the calibration's mean
/// (that deviation never taken below 1 % of the mean: a machine that was perfectly steady in the
/// calibration must not drop every pair to a one-tick wobble).
fn usable(pairs: &[(Summary, Summary)], noise: Option<&Noise>) -> (Vec<usize>, Vec<Dropped>) {
    let mut keep = Vec::new();
    let mut dropped = Vec::new();
    for (i, (a, b)) in pairs.iter().enumerate() {
        let why = noise.and_then(|n| {
            for (tag, s) in [("A", a), ("B", b)] {
                if let (Some(load), Some(med)) = (s.host.load.during_mean, n.load_median) {
                    let limit = (2.0 * med).max(med + 0.10);
                    if load > limit {
                        return Some(format!(
                            "load {:.0} % in {tag}, over {:.0} % (calibration median {:.0} %)",
                            100.0 * load,
                            100.0 * limit,
                            100.0 * med
                        ));
                    }
                }
                let canary = 0.5 * (s.host.load.canary_ms + s.host.load.canary_after_ms);
                let sigma = n.canary_sd_ms.max(0.01 * n.canary_ms);
                if (canary - n.canary_ms).abs() > 3.0 * sigma {
                    return Some(format!(
                        "canary {canary:.2} ms in {tag}, calibration {:.2} ± {sigma:.2} ms",
                        n.canary_ms
                    ));
                }
            }
            None
        });
        match why {
            Some(why) => dropped.push(Dropped { pair: i + 1, why }),
            None => keep.push(i),
        }
    }
    (keep, dropped)
}

fn counters(pairs: &[(Summary, Summary)]) -> Vec<CounterReport> {
    let values = |s: &Summary| -> BTreeMap<String, u64> {
        s.counters.iter().filter(|c| c.class == "work").map(|c| (c.name.clone(), c.value)).collect()
    };
    let rows: Vec<(BTreeMap<String, u64>, BTreeMap<String, u64>)> =
        pairs.iter().map(|(a, b)| (values(a), values(b))).collect();
    let mut names: Vec<&String> = rows.iter().flat_map(|(a, b)| a.keys().chain(b.keys())).collect();
    names.sort();
    names.dedup();
    names
        .into_iter()
        .map(|name| {
            let get = |m: &BTreeMap<String, u64>| m.get(name).copied().unwrap_or(0);
            let a: Vec<u64> = rows.iter().map(|r| get(&r.0)).collect();
            let b: Vec<u64> = rows.iter().map(|r| get(&r.1)).collect();
            let steady = a.iter().all(|v| *v == a[0]) && b.iter().all(|v| *v == b[0]);
            let status = if !steady {
                CounterStatus::Unstable
            } else if a[0] == b[0] {
                CounterStatus::Unchanged
            } else if b[0] > a[0] {
                CounterStatus::Rose
            } else {
                CounterStatus::Fell
            };
            CounterReport {
                name: name.clone(),
                a: a[0],
                b: b[0],
                ratio: (a[0] > 0).then(|| b[0] as f64 / a[0] as f64),
                status,
            }
        })
        .collect()
}

/// Compares `pairs` (A then B of each pair, in the order they ran) by the rule.
///
/// `kind` is `compare` or `diff`; `noise` is the calibration, if any. Never fails: too little to
/// say is the verdict `inconclusive`, not an error.
#[must_use]
pub fn analyse(
    kind: &str,
    pairs: &[(Summary, Summary)],
    noise: Option<&Noise>,
    rule: &Rule,
    fail_on: FailOn,
) -> Report {
    let (keep, dropped) = usable(pairs, noise);
    let used: Vec<&(Summary, Summary)> = keep.iter().map(|&i| &pairs[i]).collect();
    let per_a: Vec<BTreeMap<&str, f64>> = used.iter().map(|p| per_frame_self(&p.0)).collect();
    let per_b: Vec<BTreeMap<&str, f64>> = used.iter().map(|p| per_frame_self(&p.1)).collect();

    // The candidates: every span either build ran, by A's mean self time, each at least
    // `min_share_pct` of the run that has it. A span only one build ran is not a ratio: it is
    // listed as `appeared` or `vanished` and the verdict reads it (a build that adds work under a
    // new name is the commonest way to get slower).
    let mut names: Vec<&str> = per_a.iter().chain(&per_b).flat_map(|m| m.keys().copied()).collect();
    names.sort_unstable();
    names.dedup();
    let share = |side: usize, name: &str| -> f64 {
        mean(used.iter().map(|p| {
            let s = if side == 0 { &p.0 } else { &p.1 };
            s.spans.iter().find(|e| e.name == name).map_or(0.0, |e| e.self_pct)
        }))
        .unwrap_or(0.0)
    };
    let mean_ms = |maps: &[BTreeMap<&str, f64>], name: &str| {
        mean(maps.iter().map(|m| m.get(name).copied().unwrap_or(0.0))).unwrap_or(0.0)
    };
    let a_mean = |name: &str| mean_ms(&per_a, name);
    names.sort_by(|x, y| a_mean(y).total_cmp(&a_mean(x)).then(x.cmp(y)));
    let mut tested: Vec<&str> = Vec::new();
    let mut untested: Vec<String> = Vec::new();
    let (mut appeared, mut vanished) = (Vec::new(), Vec::new());
    for name in names {
        let (share_a, share_b) = (share(0, name), share(1, name));
        if share_a.max(share_b) < rule.min_share_pct {
            continue;
        }
        let there = |maps: &[BTreeMap<&str, f64>]| maps.iter().all(|m| m.get(name).is_some_and(|v| *v > 0.0));
        let absent =
            |maps: &[BTreeMap<&str, f64>]| maps.iter().all(|m| m.get(name).is_none_or(|v| *v <= 0.0));
        if there(&per_a) && there(&per_b) {
            if tested.len() >= rule.max_spans {
                untested.push(name.to_owned());
            } else {
                tested.push(name);
            }
        } else if absent(&per_a) && there(&per_b) && share_b >= rule.min_share_pct {
            appeared.push(Presence {
                name: name.to_owned(),
                share_pct: share_b,
                ms: mean_ms(&per_b, name) * 1e-6,
            });
        } else if there(&per_a) && absent(&per_b) && share_a >= rule.min_share_pct {
            vanished.push(Presence {
                name: name.to_owned(),
                share_pct: share_a,
                ms: mean_ms(&per_a, name) * 1e-6,
            });
        } else {
            untested.push(name.to_owned());
        }
    }

    let d: Vec<Vec<f64>> = tested
        .iter()
        .map(|name| per_a.iter().zip(&per_b).map(|(a, b)| (b[name] / a[name]).ln()).collect())
        .collect();
    let mut tests = if used.len() >= 2 { test_spans(&d, rule) } else { Vec::new() };
    if used.len() < rule.min_pairs {
        // Too few pairs to say anything about time: the numbers are shown and nothing is flagged
        // ("never a guess"); the work counters, which need no pairs, still speak.
        for t in &mut tests {
            t.status = Status::Unresolved;
        }
    }
    let spans: Vec<SpanReport> = tested
        .iter()
        .zip(&tests)
        .map(|(name, t)| SpanReport {
            name: (*name).to_owned(),
            share_pct: share(0, name),
            a_ms: a_mean(name) * 1e-6,
            b_ms: mean(per_b.iter().map(|m| m[name])).unwrap_or(0.0) * 1e-6,
            change_pct: pct(t.mean_d),
            ci_lo_pct: pct(t.ci_lo),
            ci_hi_pct: pct(t.ci_hi),
            sd_pct: 100.0 * t.sd_d,
            p: t.p,
            signed_rank_p: t.signed_rank_p,
            mde_pct: t.mde.is_finite().then_some(100.0 * t.mde),
            status: t.status,
        })
        .collect();

    // The whole run, for the spans that came or went: time moved between names is not time added.
    let total = (used.len() >= 2).then(|| {
        let sums =
            |maps: &[BTreeMap<&str, f64>]| -> Vec<f64> { maps.iter().map(|m| m.values().sum()).collect() };
        let (sa, sb) = (sums(&per_a), sums(&per_b));
        let dt: Vec<f64> = sa.iter().zip(&sb).map(|(a, b)| (b / a).ln()).collect();
        let mut t = test_spans(&[dt], rule).remove(0);
        if used.len() < rule.min_pairs {
            t.status = Status::Unresolved;
        }
        SpanReport {
            name: "(all spans)".to_owned(),
            share_pct: 100.0,
            a_ms: mean(sa.iter().copied()).unwrap_or(0.0) * 1e-6,
            b_ms: mean(sb.iter().copied()).unwrap_or(0.0) * 1e-6,
            change_pct: pct(t.mean_d),
            ci_lo_pct: pct(t.ci_lo),
            ci_hi_pct: pct(t.ci_hi),
            sd_pct: 100.0 * t.sd_d,
            p: t.p,
            signed_rank_p: t.signed_rank_p,
            mde_pct: t.mde.is_finite().then_some(100.0 * t.mde),
            status: t.status,
        }
    });

    let counters = counters(pairs);
    let load = {
        let all = |f: fn(&(Summary, Summary)) -> &Summary| {
            let v: Vec<&Summary> = pairs.iter().map(f).collect();
            let load = mean(v.iter().filter_map(|s| s.host.load.during_mean));
            let canary = mean(v.iter().map(|s| 0.5 * (s.host.load.canary_ms + s.host.load.canary_after_ms)))
                .unwrap_or(0.0);
            (load, canary)
        };
        let (a_load, a_canary_ms) = all(|p| &p.0);
        let (b_load, b_canary_ms) = all(|p| &p.1);
        LoadReport {
            a_load,
            b_load,
            a_canary_ms,
            b_canary_ms,
            canary_change_pct: if a_canary_ms > 0.0 {
                100.0 * (b_canary_ms / a_canary_ms - 1.0)
            } else {
                0.0
            },
        }
    };
    let run = pairs.first().map_or_else(String::new, |p| format!("{} {}", p.0.run.scene, p.0.run.script));
    let mut report = Report {
        schema: SCHEMA.to_owned(),
        kind: kind.to_owned(),
        run,
        rule: *rule,
        fail_on,
        pairs_run: pairs.len(),
        pairs_used: used.len(),
        dropped,
        tested: tested.len(),
        spans,
        untested,
        appeared,
        vanished,
        total,
        counters,
        load,
        calibration: noise.map_or_else(|| "none".to_owned(), Noise::describe),
        mde_pct: None,
        verdict: Verdict { word: String::new(), exit: 0, text: String::new() },
    };
    report.mde_pct = hottest_mde(&report);
    report.verdict = verdict(&report);
    report
}

/// The largest MDE (percent) among the three hottest tested spans; `None` when there are none or
/// one cannot be worked out.
fn hottest_mde(r: &Report) -> Option<f64> {
    let top: Vec<Option<f64>> = r.spans.iter().take(3).map(|s| s.mde_pct).collect();
    if top.is_empty() || top.iter().any(Option::is_none) {
        return None;
    }
    top.into_iter().flatten().reduce(f64::max)
}

/// Whether to run four more pairs: fewer than 8 usable, or the hottest spans' MDE beyond the
/// resolution asked, and the cap not reached.
#[must_use]
pub fn wants_more_pairs(r: &Report, max_pairs: usize) -> bool {
    if r.pairs_run >= max_pairs {
        return false;
    }
    if r.pairs_used < r.rule.min_pairs {
        return true;
    }
    r.mde_pct.is_none_or(|m| m > 100.0 * r.rule.resolution)
}

fn verdict(r: &Report) -> Verdict {
    // A span that came or went counts only through the whole run (`total`): a regression if the
    // total rose past the floor, an improvement if it fell; time that only moved between names
    // (a rename, an extracted span) changes nothing, and a total that cannot be resolved is
    // `inconclusive`, never a guess either way.
    let total = r.total.as_ref().map(|t| t.status);
    let moved = !r.appeared.is_empty() || !r.vanished.is_empty();
    let timing_reg = r.spans.iter().any(|s| s.status == Status::Regression)
        || (!r.appeared.is_empty() && total == Some(Status::Regression));
    let timing_imp = r.spans.iter().any(|s| s.status == Status::Improvement)
        || (!r.vanished.is_empty() && total == Some(Status::Improvement));
    let rose = r.counters.iter().any(|c| c.status == CounterStatus::Rose);
    let fell = r.counters.iter().any(|c| c.status == CounterStatus::Fell);
    let flagged = timing_reg || timing_imp;
    let unresolved_hot = r.spans.iter().take(3).any(|s| s.status == Status::Unresolved)
        || (moved && matches!(total, None | Some(Status::Unresolved)));
    let inconclusive =
        r.pairs_used < r.rule.min_pairs || (!flagged && (unresolved_hot || (r.spans.is_empty() && !moved)));

    let word = if timing_reg || rose {
        "regression"
    } else if timing_imp || fell {
        "improved"
    } else if inconclusive {
        "inconclusive"
    } else {
        "unchanged"
    };
    let timing_fails = r.fail_on != FailOn::Work;
    let exit = if rose || (timing_reg && timing_fails) {
        2
    } else if r.fail_on == FailOn::Any && (timing_imp || fell) {
        3
    } else if inconclusive && timing_fails {
        4
    } else {
        0
    };
    Verdict { word: word.to_owned(), exit, text: line(r, word, exit) }
}

fn line(r: &Report, word: &str, exit: i32) -> String {
    let tag = r.kind.to_uppercase();
    let mut flagged: Vec<&SpanReport> =
        r.spans.iter().filter(|s| matches!(s.status, Status::Regression | Status::Improvement)).collect();
    flagged.sort_by(|a, b| b.change_pct.abs().total_cmp(&a.change_pct.abs()));
    let mut spans: Vec<String> = flagged
        .iter()
        .take(3)
        .map(|s| format!("{} {:+.1}% [{:.1},{:.1}]", s.name, s.change_pct, s.ci_lo_pct, s.ci_hi_pct))
        .collect();
    if flagged.len() > 3 {
        spans.push(format!("+{} more", flagged.len() - 3));
    }
    if let (true, Some(t)) = (!r.appeared.is_empty() || !r.vanished.is_empty(), &r.total) {
        spans.push(format!("all spans {:+.1}% [{:.1},{:.1}]", t.change_pct, t.ci_lo_pct, t.ci_hi_pct));
    }
    for p in r.appeared.iter().take(2) {
        spans.push(format!("{} appeared {:.1}%", p.name, p.share_pct));
    }
    for p in r.vanished.iter().take(2) {
        spans.push(format!("{} vanished {:.1}%", p.name, p.share_pct));
    }
    // A span flagged elsewhere does not make an unresolved hot span resolved: say how many are.
    let unresolved = r.spans.iter().filter(|s| s.status == Status::Unresolved).count();
    let timing = if spans.is_empty() {
        if unresolved > 0 {
            format!("none flagged, {unresolved} unresolved")
        } else {
            "none flagged".to_owned()
        }
    } else if unresolved > 0 {
        format!("{}, {unresolved} unresolved", spans.join(", "))
    } else {
        spans.join(", ")
    };
    let moved: Vec<String> = r
        .counters
        .iter()
        .filter(|c| matches!(c.status, CounterStatus::Rose | CounterStatus::Fell))
        .take(3)
        .map(|c| format!("{} {}→{}", c.name, c.a, c.b))
        .collect();
    let work = if moved.is_empty() { "unchanged".to_owned() } else { moved.join(", ") };
    let mde = r.mde_pct.map_or_else(|| "?".to_owned(), |m| format!("{m:.1}%"));
    let load = |l: Option<f64>| l.map_or_else(|| "?".to_owned(), |v| format!("{:.0}%", 100.0 * v));
    format!(
        "{tag} {word}: {timing} | work: {work} | n={}/{} m={} mde={mde} | load A {} B {} canary {:+.1}% | rc={exit}",
        r.pairs_used,
        r.pairs_run,
        r.tested,
        load(r.load.a_load),
        load(r.load.b_load),
        r.load.canary_change_pct
    )
}

/// The report as text: the verdict line, then each tested span, the counters that moved and the
/// pairs that were dropped, so a person can see why.
#[must_use]
pub fn render(r: &Report) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} of {}: {} pairs run, {} used, {} spans tested of {} candidates; calibration: {}",
        r.kind,
        r.run,
        r.pairs_run,
        r.pairs_used,
        r.tested,
        r.tested + r.untested.len(),
        r.calibration
    );
    for d in &r.dropped {
        let _ = writeln!(out, "  dropped pair {}: {}", d.pair, d.why);
    }
    let _ = writeln!(
        out,
        "  span                         A ms    B ms   change      95% interval       mde  verdict"
    );
    for s in &r.spans {
        let mde = s.mde_pct.map_or_else(|| "    ?".to_owned(), |m| format!("{m:5.1}%"));
        let _ = writeln!(
            out,
            "  {:<24} {:>8.3} {:>7.3} {:>+7.1}%  [{:>+6.1},{:>+6.1}]%  {mde}  {:?}{}",
            s.name,
            s.a_ms,
            s.b_ms,
            s.change_pct,
            s.ci_lo_pct,
            s.ci_hi_pct,
            s.status,
            if matches!(s.status, Status::Regression | Status::Improvement) {
                format!(" (signed-rank p {:.3})", s.signed_rank_p)
            } else {
                String::new()
            }
        );
    }
    if let Some(t) = r.total.as_ref().filter(|_| !r.appeared.is_empty() || !r.vanished.is_empty()) {
        let _ = writeln!(
            out,
            "  all spans: {:.3} → {:.3} ms {:+.1}% [{:+.1},{:+.1}]% {:?}",
            t.a_ms, t.b_ms, t.change_pct, t.ci_lo_pct, t.ci_hi_pct, t.status
        );
    }
    for (what, list) in [("appeared (B only)", &r.appeared), ("vanished (A only)", &r.vanished)] {
        for p in list {
            let _ = writeln!(out, "  {what}: {} {:.1}% of the run, {:.3} ms", p.name, p.share_pct, p.ms);
        }
    }
    if !r.untested.is_empty() {
        let shown: Vec<&str> = r.untested.iter().take(8).map(String::as_str).collect();
        let _ = writeln!(
            out,
            "  untested: {}{}",
            shown.join(", "),
            if r.untested.len() > 8 { ", …" } else { "" }
        );
    }
    for c in r.counters.iter().filter(|c| c.status != CounterStatus::Unchanged) {
        let _ = writeln!(out, "  work {}: {} → {} ({:?})", c.name, c.a, c.b, c.status);
    }
    let _ = writeln!(out, "{}", r.verdict.text);
    out
}

/// Reads the summaries of one side of a comparison: a `summary.json`, or a directory holding one
/// (a single run) or subdirectories that each hold one (the runs in name order, which is pair order).
///
/// # Errors
/// A path that is not there, holds no summary, or holds a file that is not a `cav-profile/1` summary.
pub fn read_side(path: &str) -> Result<Vec<Summary>, String> {
    let p = Path::new(path);
    let mut files = Vec::new();
    if p.is_file() {
        files.push(p.to_path_buf());
    } else if p.join("summary.json").is_file() {
        files.push(p.join("summary.json"));
    } else if p.is_dir() {
        let mut dirs: Vec<_> = std::fs::read_dir(p)
            .map_err(|e| format!("{path}: {e}"))?
            .filter_map(Result::ok)
            .map(|e| e.path().join("summary.json"))
            .filter(|f| f.is_file())
            .collect();
        dirs.sort();
        files = dirs;
    }
    if files.is_empty() {
        return Err(format!("{path}: no summary.json (a file, a run's directory, or a directory of runs)"));
    }
    files.iter().map(|f| super::read_summary(&f.to_string_lossy())).collect()
}

/// Pairs two sides' runs, in order.
///
/// # Errors
/// The sides have different numbers of runs, or do not run the same scene and script (a
/// comparison of different work is not a comparison).
pub fn pair_up(a: Vec<Summary>, b: Vec<Summary>) -> Result<Vec<(Summary, Summary)>, String> {
    if a.len() != b.len() {
        return Err(format!("A has {} runs and B has {}: pairs need the same number", a.len(), b.len()));
    }
    for (x, y) in a.iter().zip(&b) {
        if (&x.run.scene, &x.run.script) != (&y.run.scene, &y.run.script) {
            return Err(format!(
                "A ran `{} {}` and B ran `{} {}`: not the same work",
                x.run.scene, x.run.script, y.run.scene, y.run.script
            ));
        }
    }
    Ok(a.into_iter().zip(b).collect())
}
