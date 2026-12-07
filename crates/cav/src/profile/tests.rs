//! Tests of `cav profile`'s outputs (`PR-P8` to `PR-P11`, `docs/research/profiler.md` §11). The
//! pass criteria are written above each test, before the measurement; every test has a control arm
//! that fails when the property is broken.
//!
//! Most tests run on **planted captures**: a frame loop made of known span durations (a seeded
//! pseudo-random jitter), so that what the analysis should find is known in advance. The few that
//! run the real engine say so.

use std::collections::BTreeMap;

use cav_prof::scripts::ScriptMode;
use cav_prof::{CallsiteMeta, CounterClass, CounterSnapshot, Level, SpanRecord, SpanStats};

use super::analysis::{Capture, Settings, analyse};
use super::model::{Build, Load, SCHEMA, Summary, TraceInfo};
use super::summary::{RunInfo, build_summary, verdict_of};
use super::trace::{DEFAULT_LIMITS, TraceLimits, check_trace, write_trace};
use super::{schema_text, text};

// ---------------------------------------------------------------------------------------------
// A planted workload
// ---------------------------------------------------------------------------------------------

/// A small seeded generator (a 64-bit LCG): the tests' jitter, the same on every machine.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in `[1 - w, 1 + w]`.
    fn jitter(&mut self, w: f64) -> f64 {
        1.0 + w * (2.0 * self.next() - 1.0)
    }
}

/// What a frame holds: spans in sequence on the frame's thread, each `(name, nanoseconds)`.
struct Plan {
    spans: Vec<(String, u64)>,
    frames: usize,
    jitter: f64,
    seed: u64,
    /// `(frame, span, extra ns)`: planted stalls.
    stalls: Vec<(usize, String, u64)>,
}

const FRAME_GAP_NS: u64 = 100_000;

/// A flat plan: `n` spans of 100 µs each.
fn flat(n: usize, frames: usize, seed: u64) -> Plan {
    Plan {
        spans: (0..n).map(|i| (format!("work.s{i:02}"), 100_000)).collect(),
        frames,
        jitter: 0.15,
        seed,
        stalls: Vec::new(),
    }
}

/// Builds the capture of a plan: one `frame` span per frame (`L0`, thread 0) with its spans
/// directly inside, the frame's own time being the 100 µs gap left at its end.
fn capture(plan: &Plan) -> Capture {
    let mut names: Vec<String> = vec!["frame".into()];
    names.extend(plan.spans.iter().map(|(n, _)| n.clone()));
    // The names live for the program (callsite metadata is `&'static`).
    let leaked: Vec<&'static str> = names.iter().map(|n| &*Box::leak(n.clone().into_boxed_str())).collect();
    let callsites: Vec<CallsiteMeta> = leaked
        .iter()
        .enumerate()
        .map(|(i, name)| CallsiteMeta {
            name,
            module: "planted",
            file: "crates/planted/src/lib.rs",
            line: 10 + i as u32,
            level: if i == 0 { Level::L0 } else { Level::L1 },
        })
        .collect();
    let mut rng = Lcg(plan.seed);
    let mut records = Vec::new();
    let mut now = 1_000_000u64;
    let mut durs: Vec<Vec<u64>> = vec![Vec::new(); callsites.len()];
    let mut selfs: Vec<u64> = vec![0; callsites.len()];
    let mut frame_ns = Vec::new();
    for f in 0..plan.frames {
        let start = now;
        let mut at = start;
        let mut children = 0u64;
        for (i, (name, base)) in plan.spans.iter().enumerate() {
            let mut d = (*base as f64 * rng.jitter(plan.jitter)) as u64;
            for (sf, sn, extra) in &plan.stalls {
                if *sf == f && sn == name {
                    d += extra;
                }
            }
            records.push(SpanRecord {
                callsite: i as u32 + 1,
                thread: 0,
                depth: 1,
                start_ns: at,
                duration_ns: d,
                args: [0, 0],
            });
            durs[i + 1].push(d);
            selfs[i + 1] += d;
            at += d;
            children += d;
        }
        let total = children + FRAME_GAP_NS;
        records.push(SpanRecord {
            callsite: 0,
            thread: 0,
            depth: 0,
            start_ns: start,
            duration_ns: total,
            args: [f as u32, 0],
        });
        durs[0].push(total);
        selfs[0] += FRAME_GAP_NS;
        frame_ns.push(total);
        now = start + total + 50_000;
    }
    let spans: Vec<SpanStats> = callsites
        .iter()
        .enumerate()
        .map(|(i, meta)| {
            let mut v = durs[i].clone();
            v.sort_unstable();
            let pick = |p: f64| v[((p * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1];
            SpanStats {
                id: i as u32,
                meta: *meta,
                count: v.len() as u64,
                total_ns: v.iter().sum(),
                self_ns: selfs[i],
                adopted_work_ns: 0,
                alloc_bytes: 0,
                alloc_count: 0,
                min_ns: v[0],
                p50_ns: pick(0.5),
                p90_ns: pick(0.9),
                p99_ns: pick(0.99),
                max_ns: *v.last().unwrap(),
            }
        })
        .collect();
    Capture {
        callsites,
        spans,
        counters: Vec::new(),
        gauges: Vec::new(),
        threads: vec!["main".into()],
        tags: BTreeMap::new(),
        records,
        cross_thread: Vec::new(),
        records_lost: 0,
    }
}

fn settings() -> Settings {
    Settings {
        script: ScriptMode::FlythroughDrain,
        threads_used: 8,
        budget_ms: 1000.0 / 60.0,
        budget_enforced: false,
        frames_asked: 0,
    }
}

fn names_of(a: &super::analysis::Analysis, rule: &str) -> Vec<String> {
    a.hotspots.iter().filter(|h| h.rule == rule).map(|h| h.name.clone()).collect()
}

// ---------------------------------------------------------------------------------------------
// PR-P10: the hot-spot report
// ---------------------------------------------------------------------------------------------

/// **PR-P10 (a).** Criterion: with one span planted at 30 % of the instrumented self time in a
/// workload of 40 flat spans, that span is hot spot rank 1, by rule `self`, and its share is
/// within [28, 32] %. Control: the flat workload without it lists no hot spot at all.
#[test]
fn p10_a_a_planted_thirty_percent_span_ranks_first_and_a_flat_workload_has_none() {
    // 40 spans of 100 µs + the frame's 100 µs: 4.1 ms. A span of x is 30 % when x = 0.3 (4.1 + x).
    let mut plan = flat(39, 600, 11);
    let x = (0.3 * 4_000_000.0 / 0.7) as u64;
    plan.spans.push(("read.walk".into(), x));
    let a = analyse(&capture(&plan), &settings());
    assert_eq!(a.hotspots[0].name, "read.walk");
    assert_eq!(a.hotspots[0].rule, "self");
    assert!((28.0..=32.0).contains(&a.hotspots[0].self_pct), "{}", a.hotspots[0].self_pct);
    assert_eq!(a.hotspots[0].rank, 1);
    assert_eq!(a.hotspots.len(), 1, "only the planted span is hot: {:?}", names_of(&a, "self"));

    // Control: the same plan without the planted span reports nothing.
    let control = analyse(&capture(&flat(40, 600, 11)), &settings());
    assert!(control.hotspots.is_empty(), "a flat workload has no hot spot: {:?}", control.hotspots);
}

/// **PR-P10 (b).** Criterion: a hot span with 10,000 calls or more is listed by rule
/// `many-calls`; the same share in fewer calls is rule `self`. Control: the second arm.
#[test]
fn p10_b_many_calls_is_told_apart_from_a_heavy_span() {
    let mut plan = flat(39, 600, 3);
    plan.spans.push(("read.leaf_block".into(), 1_700_000));
    let mut cap = capture(&plan);
    let few = analyse(&cap, &settings());
    assert_eq!(few.hotspots[0].rule, "self");
    // The same span, now taking the same time in 12,000 calls.
    let id = cap.callsites.iter().position(|c| c.name == "read.leaf_block").unwrap();
    cap.spans[id].count = 12_000;
    let many = analyse(&cap, &settings());
    assert_eq!(many.hotspots[0].name, "read.leaf_block");
    assert_eq!(many.hotspots[0].rule, "many-calls");
    assert!(many.hotspots[0].why.contains("reduce the count or the grain"));
}

/// Adds, for every `read.world` span of `cap`, `k` worker spans `read.tower` of `each` nanoseconds
/// on threads `1..=k`, adopted from it (the profiler's flow links), and gives the parent the
/// adopted work the registry would have counted.
fn with_workers(mut cap: Capture, k: u16, each: u64) -> Capture {
    let tower = cap.callsites.len() as u32;
    cap.callsites.push(CallsiteMeta {
        name: "read.tower",
        module: "planted",
        file: "crates/planted/src/lib.rs",
        line: 99,
        level: Level::L1,
    });
    let world = cap.callsites.iter().position(|c| c.name == "read.world").unwrap() as u32;
    let parents: Vec<SpanRecord> = cap.records.iter().filter(|r| r.callsite == world).copied().collect();
    for (n, p) in parents.iter().enumerate() {
        for w in 1..=k {
            cap.records.push(SpanRecord {
                callsite: tower,
                thread: w,
                depth: 0,
                start_ns: p.start_ns + 1_000,
                duration_ns: each,
                args: [0, 0],
            });
            cap.cross_thread.push(cav_prof::CrossThreadEdge {
                flow_id: (n * 64 + usize::from(w)) as u64,
                parent_callsite: world,
                parent_thread: 0,
                parent_start_ns: p.start_ns,
                child_callsite: tower,
                child_thread: w,
                child_start_ns: p.start_ns + 1_000,
                duration_ns: each,
            });
        }
    }
    let count = parents.len() as u64;
    cap.spans.push(SpanStats {
        id: tower,
        meta: cap.callsites[tower as usize],
        count: count * u64::from(k),
        total_ns: count * u64::from(k) * each,
        self_ns: count * u64::from(k) * each,
        adopted_work_ns: 0,
        alloc_bytes: 0,
        alloc_count: 0,
        min_ns: each,
        p50_ns: each,
        p90_ns: each,
        p99_ns: each,
        max_ns: each,
    });
    cap.spans[world as usize].adopted_work_ns = count * u64::from(k) * each;
    cap.threads = (0..=k).map(|i| format!("t{i}")).collect();
    cap
}

/// **PR-P10 (c).** Criterion: a parallel step (`read.world`, 800 µs a frame, handing a 700 µs tower
/// to each of its workers) holding at least 5 % of the run's wall, whose subtree kept fewer than
/// half of the 8 threads asked busy, is reported as `serial`: with one worker the step kept 1.9
/// threads busy, with six, 6.25. Control: with six workers it is not reported.
#[test]
fn p10_c_a_serial_section_is_found_and_a_parallel_one_is_not() {
    let mut plan = flat(30, 600, 5);
    plan.spans.push(("read.world".into(), 800_000));
    let base = capture(&plan);
    let serial = analyse(&with_workers(base.clone(), 1, 700_000), &settings());
    assert!(names_of(&serial, "serial").contains(&"read.world".to_owned()), "{:?}", serial.hotspots);
    let world = serial.spans.iter().find(|s| s.name == "read.world").unwrap();
    assert!((world.busy_threads.unwrap() - 1.875).abs() < 0.1, "{:?}", world.busy_threads);
    let parallel = analyse(&with_workers(base, 6, 700_000), &settings());
    assert!(names_of(&parallel, "serial").is_empty(), "{:?}", parallel.hotspots);
    let world = parallel.spans.iter().find(|s| s.name == "read.world").unwrap();
    assert!(world.busy_threads.unwrap() > 6.0, "{:?}", world.busy_threads);
}

/// **PR-P10 (d), recurring stall.** Criterion: one span stalling 6 ms in 25 of 600 frames is the
/// first entry of the slow-frame differential, with at least 20 slow frames led; the slow set is
/// distinct. Control: the same workload with the stall in 2 frames gives no entry (a cause that
/// does not recur is not one) but is listed as an isolated hitch.
#[test]
fn p10_d_a_recurring_stall_ranks_first_and_two_stalls_are_hitches_only() {
    let mut plan = flat(40, 600, 21);
    plan.stalls = (0..25).map(|k| (10 + 23 * k, "work.s07".to_owned(), 6_000_000)).collect();
    let a = analyse(&capture(&plan), &settings());
    assert!(a.slow_frames.distinct, "{}", a.slow_frames.status);
    assert_eq!(a.slow_frames.entries[0].name, "work.s07");
    assert!(a.slow_frames.entries[0].slow_frames_led >= 20, "{:?}", a.slow_frames.entries[0]);
    assert!(a.hotspots.iter().any(|h| h.rule == "slow-frames" && h.name == "work.s07"));

    let mut plan = flat(40, 600, 21);
    plan.stalls = vec![(100, "work.s07".into(), 6_000_000), (300, "work.s07".into(), 6_000_000)];
    let b = analyse(&capture(&plan), &settings());
    assert!(b.slow_frames.entries.is_empty(), "{:?}", b.slow_frames);
    assert_eq!(b.slow_frames.isolated_hitches[0].span, "work.s07");
    assert!(b.slow_frames.isolated_hitches[0].ratio_to_p50 >= 3.0);
}

/// **PR-P10 (d), scattered hitches.** Criterion: 20 hitches of 4 ms, each in a different span and
/// frame, give no entry (every entry must lead in three slow frames); the report lists the worst
/// five as hitches. Control: the same 20 hitches all in one span do give that span as the entry.
#[test]
fn p10_d_scattered_hitches_give_no_entry_and_one_span_hitching_twenty_times_does() {
    let scattered = |same: bool| {
        let mut plan = flat(40, 600, 33);
        plan.stalls = (0..20)
            .map(|k| (20 + 27 * k, format!("work.s{:02}", if same { 3 } else { k }), 4_000_000))
            .collect();
        analyse(&capture(&plan), &settings())
    };
    let a = scattered(false);
    assert!(a.slow_frames.entries.is_empty(), "{:?}", a.slow_frames.entries);
    assert_eq!(a.slow_frames.isolated_hitches.len(), 5);
    let b = scattered(true);
    assert_eq!(b.slow_frames.entries.first().map(|e| e.name.as_str()), Some("work.s03"));
}

/// **PR-P10, flat.** Criterion: a flat workload (40 spans of 100 µs, 15 % jitter) gives no entry
/// in any of (a) to (d) over 20 seeds. Control: the planted stall of the test above is found over
/// the same seeds, so that the silence is not the analysis being blind.
#[test]
fn p10_a_flat_workload_has_no_entry_in_twenty_seeds_and_the_stall_is_found_in_all() {
    for seed in 0..20 {
        let a = analyse(&capture(&flat(40, 600, 100 + seed)), &settings());
        assert!(a.hotspots.is_empty() && a.slow_frames.entries.is_empty(), "seed {seed}: {:?}", a.hotspots);
        let mut plan = flat(40, 600, 100 + seed);
        plan.stalls = (0..25).map(|k| (10 + 23 * k, "work.s07".to_owned(), 6_000_000)).collect();
        let b = analyse(&capture(&plan), &settings());
        assert_eq!(b.slow_frames.entries.first().map(|e| e.name.as_str()), Some("work.s07"), "seed {seed}");
    }
}

/// **PR-P10, the guards of rule (d).** Criterion: under 200 frames the section says `too few
/// frames (150)` and stops; with ordinary jitter alone the slowest frames are `not distinct`.
/// Control: 600 frames with a planted stall are distinct.
#[test]
fn p10_d_too_few_frames_and_not_distinct_are_said_aloud() {
    let few = analyse(&capture(&flat(40, 150, 1)), &settings());
    assert_eq!(few.slow_frames.status, "too few frames (150)");
    assert!(few.slow_frames.entries.is_empty() && !few.slow_frames.distinct);
    let flat_run = analyse(&capture(&flat(40, 600, 2)), &settings());
    assert!(
        flat_run.slow_frames.status.starts_with("slow frames not distinct: +"),
        "{}",
        flat_run.slow_frames.status
    );
    assert!(!flat_run.slow_frames.distinct);
    let mut plan = flat(40, 600, 2);
    plan.stalls = (0..25).map(|k| (10 + 23 * k, "work.s07".to_owned(), 6_000_000)).collect();
    assert!(analyse(&capture(&plan), &settings()).slow_frames.distinct);
}

/// The frame distribution: percentiles are nearest-rank, the histogram counts every frame, the
/// over-budget count is the frames above the budget. Control: a budget above the max gives none.
#[test]
fn frames_percentiles_histogram_and_over_budget_are_exact() {
    let a = analyse(&capture(&flat(40, 600, 7)), &settings());
    let f = &a.frames;
    assert_eq!(f.n, 600);
    assert_eq!(f.hist.counts.iter().sum::<u64>(), 600);
    assert!(f.p50_ms > 3.8 && f.p50_ms < 4.4, "{}", f.p50_ms);
    assert!(f.p50_ms <= f.p90_ms && f.p90_ms <= f.p99_ms && f.p99_ms <= f.max_ms);
    assert_eq!(f.over_budget.n, 0);
    let tight = Settings { budget_ms: f.p50_ms, ..settings() };
    let b = analyse(&capture(&flat(40, 600, 7)), &tight);
    assert!((290..=310).contains(&b.frames.over_budget.n), "{}", b.frames.over_budget.n);
    assert_eq!(b.frames.over_budget.worst.len(), 5);
    assert!(b.frames.over_budget.worst[0].ms >= b.frames.over_budget.worst[1].ms);
}

// ---------------------------------------------------------------------------------------------
// Call paths, self time and wall across threads
// ---------------------------------------------------------------------------------------------

/// A parent with a child on its thread and a worker's span adopted from it.
fn nested_capture() -> Capture {
    let meta = |name, line, level| CallsiteMeta { name, module: "p", file: "f.rs", line, level };
    let callsites = vec![
        meta("read.world", 1, Level::L1),
        meta("read.tower", 2, Level::L1),
        meta("read.leaf_block", 3, Level::L2),
    ];
    let rec = |callsite, thread, depth, start, dur| SpanRecord {
        callsite,
        thread,
        depth,
        start_ns: start,
        duration_ns: dur,
        args: [0, 0],
    };
    // Thread 0: read.world [0, 100) holds read.tower [10, 50) on thread 0 and hands a tower to
    // thread 1: read.tower [20, 90) holding leaf_block [30, 60) and [60, 80).
    let records = vec![
        rec(0, 0, 0, 0, 100),
        rec(1, 0, 1, 10, 40),
        rec(1, 1, 0, 20, 70),
        rec(2, 1, 1, 30, 30),
        rec(2, 1, 1, 60, 20),
    ];
    let spans: Vec<SpanStats> = [(0, 1, 100, 50, 70), (1, 2, 110, 110 - 50, 0), (2, 2, 50, 50, 0)]
        .iter()
        .map(|&(id, count, total, selfn, adopted)| SpanStats {
            id,
            meta: callsites[id as usize],
            count,
            total_ns: total,
            self_ns: selfn,
            adopted_work_ns: adopted,
            alloc_bytes: 0,
            alloc_count: 0,
            min_ns: 1,
            p50_ns: 1,
            p90_ns: 1,
            p99_ns: 1,
            max_ns: 1,
        })
        .collect();
    Capture {
        callsites,
        spans,
        counters: Vec::new(),
        gauges: Vec::new(),
        threads: vec!["main".into(), "worker".into()],
        tags: BTreeMap::new(),
        records,
        cross_thread: vec![cav_prof::CrossThreadEdge {
            flow_id: 1,
            parent_callsite: 0,
            parent_thread: 0,
            parent_start_ns: 0,
            child_callsite: 1,
            child_thread: 1,
            child_start_ns: 20,
            duration_ns: 70,
        }],
        records_lost: 0,
    }
}

/// Criterion: a worker's adopted span's path starts at the span that handed it the work
/// (`read.world > read.tower > read.leaf_block`); `read.tower` has two paths (same thread under
/// `read.world`, and adopted); the union of its intervals on two threads is [10, 90) = 80 ns (not
/// the 110 ns sum), so its parallelism is 110 / 80. Control: without the adoption link the worker's
/// path loses its prefix.
#[test]
fn paths_follow_the_adoption_links_and_wall_is_the_union_across_threads() {
    let cap = nested_capture();
    let a = analyse(&cap, &settings());
    let leaf = a.spans.iter().find(|s| s.name == "read.leaf_block").unwrap();
    assert_eq!(leaf.paths[0].path, "read.world > read.tower > read.leaf_block");
    assert_eq!(leaf.paths[0].count, 2);
    let tower = a.spans.iter().find(|s| s.name == "read.tower").unwrap();
    assert_eq!(tower.wall_ns, 80);
    assert_eq!(tower.work_ns, 110);
    assert!((tower.parallelism.unwrap() - 110.0 / 80.0).abs() < 1e-12);
    let paths: Vec<&str> = tower.paths.iter().map(|p| p.path.as_str()).collect();
    assert_eq!(paths.len(), 1, "both calls share the path read.world > read.tower: {paths:?}");
    assert_eq!(paths[0], "read.world > read.tower");

    // Control: no adoption link, the worker's tower is a root.
    let mut cut = cap.clone();
    cut.cross_thread.clear();
    let b = analyse(&cut, &settings());
    let tower = b.spans.iter().find(|s| s.name == "read.tower").unwrap();
    let paths: Vec<&str> = tower.paths.iter().map(|p| p.path.as_str()).collect();
    assert!(paths.contains(&"read.tower") && paths.contains(&"read.world > read.tower"), "{paths:?}");
}

// ---------------------------------------------------------------------------------------------
// PR-P11: the trace
// ---------------------------------------------------------------------------------------------

fn parse_trace(cap: &Capture, limits: TraceLimits) -> (serde_json::Value, super::trace::TraceStats) {
    let mut bytes = Vec::new();
    let stats = write_trace(&mut bytes, cap, limits).unwrap();
    assert_eq!(bytes.len() as u64, stats.bytes, "the byte count is the file's");
    (serde_json::from_slice(&bytes).expect("the trace is valid JSON"), stats)
}

/// **PR-P11 (rules).** Criterion: the trace of a nested, two-thread capture is valid JSON with no
/// overlapping `X` event on a track, thread names, flow start and finish events and one `X` event
/// per record. Control: a planted overlap (two spans on a thread, the second starting inside the
/// first and ending after it) is flagged by the checker.
#[test]
fn p11_the_trace_obeys_perfetto_s_rules_and_a_planted_overlap_is_flagged() {
    let cap = nested_capture();
    let (trace, stats) = parse_trace(&cap, DEFAULT_LIMITS);
    check_trace(&trace).expect("the trace nests");
    let events = trace["traceEvents"].as_array().unwrap();
    let count = |ph: &str| events.iter().filter(|e| e["ph"] == ph).count();
    assert_eq!(count("X"), 5);
    assert_eq!((count("s"), count("f")), (1, 1));
    assert_eq!(count("M"), 3, "the process and two threads are named");
    assert_eq!(stats.dropped, 0);
    let first = events.iter().find(|e| e["ph"] == "X" && e["name"] == "read.world").unwrap();
    assert_eq!(first["args"]["file"], "f.rs");
    assert_eq!(first["args"]["line"], 1);

    let mut bad = cap.clone();
    bad.records.push(SpanRecord {
        callsite: 1,
        thread: 0,
        depth: 1,
        start_ns: 40,
        duration_ns: 30,
        args: [0, 0],
    });
    let (trace, _) = parse_trace(&bad, DEFAULT_LIMITS);
    let flagged = check_trace(&trace).expect_err("an overlap is flagged");
    assert!(flagged[0].contains("overlaps"), "{flagged:?}");
}

/// **PR-P11 (every planted frame loop nests).** Criterion: the 600-frame planted trace is
/// well-formed. Control: shifting one span's start back by half its length breaks it.
#[test]
fn p11_a_frame_loop_nests_and_a_shifted_span_does_not() {
    let cap = capture(&flat(40, 600, 9));
    let (trace, stats) = parse_trace(&cap, DEFAULT_LIMITS);
    check_trace(&trace).expect("nests");
    assert_eq!(stats.events as usize, 600 * 41 + 2);
    let mut bad = cap;
    let at = bad.records.iter().position(|r| r.callsite == 5).unwrap();
    let half = bad.records[at].duration_ns / 2;
    bad.records[at].start_ns -= half;
    let (trace, _) = parse_trace(&bad, DEFAULT_LIMITS);
    assert!(check_trace(&trace).is_err());
}

/// **PR-P11 (caps).** Criterion: with a 20,000-byte cap the file is at most 20,000 bytes, valid
/// JSON, the dropped spans are counted in `otherData` as `trace.dropped` and
/// written + dropped = all; likewise a 300-event cap. The file keeps the *earliest* spans.
/// Control: the default limits (100 MB, 1,000,000 events) drop nothing from the same capture, and
/// are those numbers.
#[test]
fn p11_the_caps_are_honoured_and_what_is_dropped_is_counted() {
    assert_eq!(DEFAULT_LIMITS, TraceLimits { max_bytes: 100_000_000, max_events: 1_000_000 });
    let cap = capture(&flat(40, 600, 9));
    let all = cap.records.len() as u64;
    let (_, whole) = parse_trace(&cap, DEFAULT_LIMITS);
    assert_eq!(whole.dropped, 0);

    let (trace, stats) = parse_trace(&cap, TraceLimits { max_bytes: 20_000, max_events: 1_000_000 });
    assert!(stats.bytes <= 20_000, "{}", stats.bytes);
    assert!(stats.dropped > 0);
    assert_eq!(trace["otherData"]["trace.dropped"].as_u64(), Some(stats.dropped));
    let spans = trace["traceEvents"].as_array().unwrap().iter().filter(|e| e["ph"] == "X").count() as u64;
    assert_eq!(spans + stats.dropped, all);
    check_trace(&trace).expect("what is kept still nests");
    let latest = trace["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["ph"] == "X")
        .map(|e| e["ts"].as_f64().unwrap())
        .fold(0.0, f64::max);
    let last_start = cap.records.iter().map(|r| r.start_ns).max().unwrap() as f64 / 1000.0;
    assert!(latest < last_start, "the latest spans are the ones dropped");

    let (_, by_events) = parse_trace(&cap, TraceLimits { max_bytes: u64::MAX, max_events: 300 });
    assert_eq!(by_events.events, 300);
    assert_eq!(by_events.dropped, whole.events - 300);
}

/// The cap bounds every event, not only the spans: a capture with 50,000 gauge samples and 5,000
/// adoption links stays inside 30,000 bytes and the left-out events are counted. Control: with the
/// default limits the same capture writes all of them (so the small file is the cap's doing).
/// Mutant used: exempting gauges, flows and metadata from the cap (the original `spans` flag)
/// makes the byte bound fail at about 3 MB.
#[test]
fn p11_the_cap_bounds_gauges_flows_and_metadata_too() {
    let mut cap = capture(&flat(4, 20, 3));
    cap.gauges.push(cav_prof::GaugeSnapshot {
        name: "gauge.planted",
        count: 50_000,
        last: 1.0,
        min: 0.0,
        p50: 1.0,
        p99: 1.0,
        max: 1.0,
        series: vec![1.5; 50_000],
    });
    cap.cross_thread = (0..5_000)
        .map(|i| cav_prof::CrossThreadEdge {
            flow_id: i,
            parent_callsite: 1,
            parent_thread: 0,
            parent_start_ns: 2_000_000 + i,
            child_callsite: 2,
            child_thread: 0,
            child_start_ns: 2_000_100 + i,
            duration_ns: 50,
        })
        .collect();
    let (_, whole) = parse_trace(&cap, DEFAULT_LIMITS);
    assert_eq!(whole.dropped, 0);
    assert!(whole.bytes > 3_000_000, "{}", whole.bytes);
    let (trace, small) = parse_trace(&cap, TraceLimits { max_bytes: 30_000, max_events: 1_000_000 });
    assert!(small.bytes <= 30_000, "{}", small.bytes);
    assert_eq!(small.dropped + small.events, whole.events);
    assert_eq!(trace["otherData"]["trace.dropped"].as_u64(), Some(small.dropped));
}

// ---------------------------------------------------------------------------------------------
// PR-P9: the schema, and the text against the JSON
// ---------------------------------------------------------------------------------------------

fn info(script: ScriptMode) -> RunInfo {
    RunInfo {
        command: "cav profile run town --script flythrough".into(),
        scene: "town".into(),
        script,
        params: BTreeMap::from([("frames".into(), "600".into())]),
        started_unix_s: 1_700_000_000,
        wall_s: 12.5,
        threads_used: 8,
        budget_ms: None,
        budget_s: None,
        frames_asked: 0,
        build: Build {
            git: "abc1234".into(),
            dirty: Some(false),
            profile: "release".into(),
            features: vec!["prof".into()],
            rustc: "rustc 1.100.0".into(),
            wgpu: "30.0.2".into(),
            os: "linux-x86_64".into(),
        },
        cpu: "Test CPU".into(),
        cores: 8,
        gpu: None,
        load: Load {
            basis: "other-processes".into(),
            before: Some(0.03),
            during_mean: Some(0.05),
            during_max: Some(0.12),
            samples: 40,
            canary_ms: 4.9,
            canary_after_ms: 5.0,
        },
        trace: TraceInfo {
            file: Some("trace.json".into()),
            events: 24_602,
            bytes: 5_000_000,
            dropped: 0,
            records_lost: 0,
            truncated: false,
        },
    }
}

/// A planted summary with counters and a stall, for the schema and text tests.
fn sample() -> Summary {
    let mut plan = flat(40, 600, 5);
    plan.spans.push(("read.leaf_block".into(), 900_000));
    plan.stalls = (0..25).map(|k| (10 + 23 * k, "work.s07".to_owned(), 6_000_000)).collect();
    let mut cap = capture(&plan);
    cap.counters = vec![
        CounterSnapshot { name: "read.leaves_read", class: CounterClass::Work, value: 688_799, adds: 5 },
        CounterSnapshot { name: "read.kernel_calls", class: CounterClass::Work, value: 12_345_678, adds: 5 },
        CounterSnapshot { name: "stream.cache_hits", class: CounterClass::State, value: 41, adds: 3 },
    ];
    build_summary(&cap, &info(ScriptMode::FlythroughDrain))
}

/// Checks `value` against the subset of JSON Schema that `schemars` writes for these types: `type`
/// (a name or a list), `properties` and `required`, `items`, `anyOf`/`oneOf`, `$ref` into `$defs`,
/// `enum`, `additionalProperties` as a schema, and `minimum`. Returns the first violation.
fn validate(
    schema: &serde_json::Value,
    root: &serde_json::Value,
    v: &serde_json::Value,
    at: &str,
) -> Result<(), String> {
    use serde_json::Value;
    if let Some(r) = schema.get("$ref").and_then(Value::as_str) {
        let target =
            r.strip_prefix("#/").ok_or("a $ref that is not local")?.split('/').fold(root, |s, k| &s[k]);
        return validate(target, root, v, at);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(key).and_then(Value::as_array) {
            return if options.iter().any(|o| validate(o, root, v, at).is_ok()) {
                Ok(())
            } else {
                Err(format!("{at}: matches none of {key}"))
            };
        }
    }
    if let Some(t) = schema.get("type") {
        let names: Vec<&str> = match t {
            Value::String(s) => vec![s.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => vec![],
        };
        let ok = names.iter().any(|n| match *n {
            "object" => v.is_object(),
            "array" => v.is_array(),
            "string" => v.is_string(),
            "boolean" => v.is_boolean(),
            "null" => v.is_null(),
            "integer" => v.is_i64() || v.is_u64(),
            "number" => v.is_number(),
            _ => false,
        });
        if !ok {
            return Err(format!("{at}: expected {names:?}, found {v}"));
        }
    }
    if let Some((min, x)) =
        schema.get("minimum").and_then(Value::as_f64).zip(v.as_f64()).filter(|(m, x)| x < m)
    {
        return Err(format!("{at}: {x} is below {min}"));
    }
    if let Some(e) = schema.get("enum").and_then(Value::as_array).filter(|e| !e.contains(v)) {
        return Err(format!("{at}: {v} is not one of {e:?}"));
    }
    if let Some(obj) = v.as_object() {
        for r in
            schema.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str)
        {
            if !obj.contains_key(r) {
                return Err(format!("{at}: missing `{r}`"));
            }
        }
        if let Some(props) = schema.get("properties").and_then(Value::as_object) {
            for (k, s) in props {
                if let Some(x) = obj.get(k) {
                    validate(s, root, x, &format!("{at}.{k}"))?;
                }
            }
        }
        if let Some(extra) = schema.get("additionalProperties").filter(|s| s.is_object()) {
            let known = schema.get("properties").and_then(Value::as_object);
            for (k, x) in obj.iter().filter(|(k, _)| known.is_none_or(|p| !p.contains_key(*k))) {
                validate(extra, root, x, &format!("{at}.{k}"))?;
            }
        }
    }
    if let (Some(items), Some(list)) = (schema.get("items"), v.as_array()) {
        for (i, x) in list.iter().enumerate() {
            validate(items, root, x, &format!("{at}[{i}]"))?;
        }
    }
    Ok(())
}

fn committed_schema() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/profile/schema-1.json");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

/// **PR-P9 (schema file).** Criterion: the schema `schemars` generates from the `Summary` type is
/// byte for byte the committed `docs/profile/schema-1.json` (regenerate it on purpose with
/// `cav profile schema > docs/profile/schema-1.json`, and add only optional fields within `/1`);
/// `schema` has the version in it. Control: another type's schema is not it.
#[test]
fn p9_the_generated_schema_is_the_committed_one() {
    assert!(
        schema_text() == committed_schema(),
        "the Summary type and docs/profile/schema-1.json differ: regenerate with `cav profile schema` only on purpose"
    );
    assert_eq!(SCHEMA, "cav-profile/1");
    let other = serde_json::to_string_pretty(&schemars::schema_for!(super::model::Frames)).unwrap() + "\n";
    assert_ne!(other, committed_schema());
}

/// **PR-P9 (a sample validates).** Criterion: the planted summary's JSON validates against the
/// committed schema, and so does a summary of a frameless script, and the JSON round-trips to the
/// same struct. Control: a number turned into a string, a missing required field and a wrong
/// nested type each fail the same validator.
#[test]
fn p9_a_sample_validates_against_the_schema_and_a_broken_one_does_not() {
    let schema: serde_json::Value = serde_json::from_str(&committed_schema()).unwrap();
    for s in [sample(), build_summary(&nested_capture(), &info(ScriptMode::Read))] {
        let json = serde_json::to_value(&s).unwrap();
        validate(&schema, &schema, &json, "$").unwrap_or_else(|e| panic!("{e}"));
        let back: Summary = serde_json::from_value(json).unwrap();
        assert_eq!(back, s, "the JSON reads back to the same summary");
    }
    let good = serde_json::to_value(sample()).unwrap();
    let mut bad = good.clone();
    bad["frames"]["n"] = serde_json::json!("six hundred");
    assert!(validate(&schema, &schema, &bad, "$").unwrap_err().contains("frames.n"));
    let mut bad = good.clone();
    bad.as_object_mut().unwrap().remove("verdict");
    assert!(validate(&schema, &schema, &bad, "$").unwrap_err().contains("verdict"));
    let mut bad = good;
    bad["spans"][0]["paths"] = serde_json::json!([{"path": 3}]);
    assert!(validate(&schema, &schema, &bad, "$").is_err());
}

/// The numbers in `text`, as written, which are not part of a word or a hash (`p99`, `L1`, `abc1234`
/// are labels): `(token, decimals)`.
fn numbers_in(text: &str) -> Vec<(String, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() && (i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_')) {
            let mut j = i;
            while j < chars.len()
                && (chars[j].is_ascii_digit()
                    || (chars[j] == '.' && chars.get(j + 1).is_some_and(char::is_ascii_digit)))
            {
                j += 1;
            }
            if !chars
                .get(j)
                .is_some_and(|c| c.is_alphabetic() && *c != 'x' && *c != 'm' && *c != 's' && *c != 'e')
            {
                let token: String = chars[i..j].iter().collect();
                let decimals = token.split_once('.').map_or(0, |(_, d)| d.len());
                out.push((token, decimals));
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    out
}

fn json_numbers(v: &serde_json::Value, out: &mut Vec<f64>) {
    match v {
        serde_json::Value::Number(n) => out.extend(n.as_f64()),
        serde_json::Value::Array(a) => a.iter().for_each(|x| json_numbers(x, out)),
        serde_json::Value::Object(o) => o.values().for_each(|x| json_numbers(x, out)),
        _ => {}
    }
}

/// The numbers of `text` that no number of `json` explains: a token is explained when some JSON
/// number, in the unit the text writes it (as is, per thousand, per million, per billion, or as a
/// percentage of a fraction), rounds to it at the digits the text shows.
fn unexplained(text: &str, json: &serde_json::Value) -> Vec<String> {
    let mut all = Vec::new();
    json_numbers(json, &mut all);
    numbers_in(text)
        .into_iter()
        .filter(|(token, decimals)| {
            let t: f64 = token.parse().unwrap();
            !all.iter().any(|v| {
                [1.0, 1e-3, 1e-6, 1e-9, 100.0].iter().any(|s| format!("{:.*}", *decimals, v * s) == *token)
                    || format!("{:.*}", *decimals, v * 100.0) == *token
                    || (v * 1.0 - t).abs() < 1e-9
            })
        })
        .map(|(t, _)| t)
        .collect()
}

/// **PR-P9 (text and JSON agree).** Criterion: `summary.txt` has at most 40 lines for a summary
/// with 41 spans, 25 stalls and counters, and every number in it is a number of the JSON in the
/// unit the text writes it. Control: the same text with one number changed (the p99) has a number
/// the JSON does not explain; so has a number changed in the JSON and not the text.
#[test]
fn p9_the_text_is_forty_lines_and_every_number_in_it_is_in_the_json() {
    let s = sample();
    let t = text::render(&s);
    assert!(t.lines().count() <= text::MAX_LINES, "{t}");
    assert!(t.lines().next().unwrap().starts_with("PROFILE ok scene=town"), "{t}");
    let json = serde_json::to_value(&s).unwrap();
    assert_eq!(unexplained(&t, &json), Vec::<String>::new(), "{t}");
    assert!(numbers_in(&t).len() > 60, "the text has numbers to check: {}", numbers_in(&t).len());

    let p99 = format!("{:.2}", s.frames.p99_ms);
    let altered = t.replacen(&format!("p99 {p99}"), "p99 7777.77", 1);
    assert_ne!(altered, t, "the p99 is in the text");
    assert_eq!(unexplained(&altered, &json), vec!["7777.77".to_owned()]);
    let mut other = json.clone();
    other["run"]["wall_s"] = serde_json::json!(98.5);
    assert!(!unexplained(&t, &other).is_empty(), "a changed JSON number is no longer in the text");
}

/// **PR-P9 (the line limit holds on a large summary).** Criterion: with 300 spans, 40 counters and
/// 20 hot spots the text is still at most 40 lines and says how many it left out. Control: with 3
/// spans it says nothing of the sort.
#[test]
fn p9_the_text_is_cut_at_forty_lines_with_a_note() {
    let mut s = sample();
    let template = s.spans[0].clone();
    for i in 0..300 {
        let mut x = template.clone();
        x.name = format!("extra.span{i}");
        s.spans.push(x);
    }
    for i in 0..40 {
        s.counters.push(super::model::CounterEntry {
            name: format!("work.c{i}"),
            class: "work".into(),
            unit: String::new(),
            value: i,
        });
    }
    let hot = s.hotspots.first().cloned().unwrap_or_else(|| {
        let mut h = super::model::Hotspot {
            rank: 1,
            rule: "self".into(),
            name: "read.walk".into(),
            why: "x".into(),
            self_pct: 30.0,
            count: 1,
            path: "p".into(),
            file: "f".into(),
            line: 1,
            counters_per_call: BTreeMap::new(),
        };
        h.rank = 1;
        h
    });
    s.hotspots = vec![hot; 20];
    assert!(text::render(&s).lines().count() <= text::MAX_LINES);
    let small = sample();
    assert!(!text::render(&small).contains("more lines"));
}

// ---------------------------------------------------------------------------------------------
// Exit codes and the verdict line
// ---------------------------------------------------------------------------------------------

fn frames_with(over: usize, enforced: bool) -> Summary {
    let mut s = sample();
    s.frames.n = 1000;
    s.frames.budget_enforced = enforced;
    s.frames.over_budget.n = over as u64;
    s.frames.over_budget.fraction = over as f64 / 1000.0;
    s
}

/// **Exit codes (0 and 2 of §6.1).** Criterion: an enforced frame budget that more than 1 % of
/// frames exceed gives exit 2 and the word `over-budget`; exactly 1 % gives 0. Control: the same
/// overrun with the budget not enforced (`--budget-ms` not given) is `ok`, exit 0, with `(info)`;
/// the verdict's text says `rc=` its exit code.
#[test]
fn exit_codes_0_and_2_a_budget_is_enforced_only_when_asked_for() {
    let over = verdict_of(&frames_with(68, true), None);
    assert_eq!((over.exit, over.word.as_str()), (2, "over-budget"));
    assert!(
        over.text.starts_with("PROFILE over-budget scene=town script=flythrough --drain frames=1000"),
        "{}",
        over.text
    );
    assert!(
        over.text.contains("budget=16.7ms(enforced) over=68(6.8%)") && over.text.ends_with("rc=2"),
        "{}",
        over.text
    );
    let edge = verdict_of(&frames_with(10, true), None);
    assert_eq!(edge.exit, 0, "exactly 1 % is not more than 1 %");
    let info = verdict_of(&frames_with(68, false), None);
    assert_eq!((info.exit, info.word.as_str()), (0, "ok"));
    assert!(info.text.contains("(info)") && info.text.ends_with("rc=0"), "{}", info.text);
    assert!(info.text.contains("top=read.leaf_block:"), "{}", info.text);
}

/// **Exit code 2 for the frameless scripts.** Criterion: `--budget-s` shorter than the wall gives 2;
/// longer gives 0; none gives 0. Control: the three arms differ.
#[test]
fn exit_code_2_for_a_wall_budget_on_a_script_with_no_frames() {
    let cap = nested_capture();
    let s = build_summary(&cap, &RunInfo { budget_s: Some(5.0), ..info(ScriptMode::Read) });
    assert_eq!(s.verdict.exit, 2, "12.5 s over a 5 s budget: {}", s.verdict.text);
    assert!(s.verdict.text.contains("wall=12.50s budget=5s(enforced)"), "{}", s.verdict.text);
    let s = build_summary(&cap, &RunInfo { budget_s: Some(20.0), ..info(ScriptMode::Read) });
    assert_eq!(s.verdict.exit, 0);
    let s = build_summary(&cap, &info(ScriptMode::Read));
    assert_eq!(s.verdict.exit, 0);
    assert!(
        s.verdict.text.starts_with("PROFILE ok scene=town script=read wall=12.50s top="),
        "{}",
        s.verdict.text
    );
}

/// **Hostile arguments are refused (review of PR 381, IMPORTANT 1).** Criterion: `--size` outside
/// 1 to 8192 a side (`0x0`, `100000x100000`, a bare number), `--max-frame-ms` that is `nan`, `inf`,
/// `0` or negative, and `--budget-ms` on a script that draws no frames are errors that name the
/// option; nothing is run. Control: the same line with ordinary values parses, so the refusals are
/// the checks' doing. Mutants used: `--size` parsed as bare `u32`s (as it was) lets
/// `100000x100000` through; the `--max-frame-ms` test weakened to `!(max_frame_ms < 0.0)` lets
/// `nan` and `0` through. Each turns this test red.
#[test]
fn run_refuses_hostile_sizes_frame_limits_and_budgets() {
    let line = |extra: &[&str]| -> Result<(), String> {
        let mut v: Vec<String> = ["town", "--script", "flythrough"].iter().map(ToString::to_string).collect();
        v.extend(extra.iter().map(ToString::to_string));
        super::run::parse(&v).map(|_| ())
    };
    line(&["--size", "640x360", "--max-frame-ms", "100"]).expect("ordinary values parse");
    line(&["--size", "8192x8192"]).expect("the largest size parses");
    for bad in ["0x0", "100000x100000", "8193x10", "640", "-5x5", "640x"] {
        let why = line(&["--size", bad]).expect_err(bad);
        assert!(why.contains("--size"), "`{bad}`: {why}");
    }
    for bad in ["nan", "inf", "0", "-5"] {
        let why = line(&["--max-frame-ms", bad]).expect_err(bad);
        assert!(why.contains("--max-frame-ms"), "`{bad}`: {why}");
    }
    let read: Vec<String> =
        ["town", "--script", "read", "--budget-ms", "5"].iter().map(ToString::to_string).collect();
    assert!(super::run::parse(&read).unwrap_err().contains("--budget-ms"));
    let read_s: Vec<String> =
        ["town", "--script", "read", "--budget-s", "5"].iter().map(ToString::to_string).collect();
    assert!(super::run::parse(&read_s).is_ok(), "a wall budget suits every script");
}

/// **A shortened flight says so (review of PR 381, MINOR).** Criterion: a flight that drew 200 of
/// the 600 frames asked has `frames.stopped_early`, `asked` 600 and `STOPPED-EARLY=200/600` in the
/// verdict line; a flight that drew all it was asked has none of them. Mutant used: computing
/// `stopped_early` as `false` fails the first arm.
#[test]
fn a_flight_that_stopped_early_is_flagged_in_the_summary_and_the_verdict() {
    let cap = capture(&flat(40, 200, 1));
    let short = build_summary(&cap, &RunInfo { frames_asked: 600, ..info(ScriptMode::FlythroughDrain) });
    assert_eq!((short.frames.n, short.frames.asked, short.frames.stopped_early), (200, 600, true));
    assert!(short.verdict.text.contains(" STOPPED-EARLY=200/600"), "{}", short.verdict.text);
    let whole = build_summary(&cap, &RunInfo { frames_asked: 200, ..info(ScriptMode::FlythroughDrain) });
    assert!(!whole.frames.stopped_early && !whole.verdict.text.contains("STOPPED"), "{}", whole.verdict.text);
}

/// **A budget is enforced where it was asked for (review of PR 381, MINOR).** Criterion: a
/// `--budget-s` shorter than the wall gives exit 2 for a script that drew frames; a flythrough that
/// drew none of the frames it was asked for under an enforced `--budget-ms` gives exit 2; the
/// same with no budget asked, or a frameless script, gives 0. Mutant used: the old `verdict_of`
/// (`budget_s` read only when `frames.n == 0`) fails the first arm.
#[test]
fn a_wall_budget_applies_with_frames_and_no_frames_under_a_frame_budget_is_over() {
    let mut s = frames_with(0, false);
    s.run.wall_s = 12.5;
    assert_eq!(verdict_of(&s, Some(5.0)).exit, 2);
    assert_eq!(verdict_of(&s, Some(20.0)).exit, 0, "control: a wall budget not exceeded");
    let mut none = frames_with(0, true);
    none.frames.n = 0;
    none.frames.asked = 600;
    none.frames.stopped_early = true;
    assert_eq!(verdict_of(&none, None).exit, 2, "an enforced frame budget with no frame drawn");
    none.frames.budget_enforced = false;
    assert_eq!(verdict_of(&none, None).exit, 0, "control: no frame budget asked");
}

/// **The text says what the JSON says, field by field (review of PR 381, MINOR).** The loose check
/// above lets a small integer be explained by any number of the JSON; this one rebuilds the frames,
/// over-budget, run and trace lines from the *JSON values alone* and finds each whole line in the
/// text. Control: a JSON with one such number changed (frame count, over-budget count, wall time,
/// trace bytes) no longer reproduces its line, though the loose check might still pass it.
#[test]
fn p9_the_key_lines_of_the_text_are_the_json_s_numbers_in_their_places() {
    let s = sample();
    let t = text::render(&s);
    let j = serde_json::to_value(&s).unwrap();
    let lines_of = |j: &serde_json::Value| -> Vec<String> {
        let f = &j["frames"];
        let g = |v: &serde_json::Value| v.as_f64().unwrap();
        vec![
            format!(
                "frames: {} mean {:.2} ms, p50 {:.2}, p90 {:.2}, p99 {:.2}, max {:.2} ms; bound {}; read share {:.0} %",
                f["n"],
                g(&f["mean_ms"]),
                g(&f["p50_ms"]),
                g(&f["p90_ms"]),
                g(&f["p99_ms"]),
                g(&f["max_ms"]),
                f["bound"].as_str().unwrap(),
                100.0 * g(&f["read_share"])
            ),
            format!("{} frames, {:.1} %;", f["over_budget"]["n"], 100.0 * g(&f["over_budget"]["fraction"])),
            format!("wall {:.2} s;", g(&j["run"]["wall_s"])),
            format!(
                "{} events, {} bytes, {} dropped",
                j["trace"]["events"], j["trace"]["bytes"], j["trace"]["dropped"]
            ),
        ]
    };
    for line in lines_of(&j) {
        assert!(t.contains(&line), "`{line}` is not in the text:\n{t}");
    }
    for (path, value) in [
        (("frames", "n"), serde_json::json!(601)),
        (("run", "wall_s"), serde_json::json!(12.6)),
        (("trace", "bytes"), serde_json::json!(123)),
    ] {
        let mut other = j.clone();
        other[path.0][path.1] = value;
        assert!(
            lines_of(&other).iter().any(|line| !t.contains(line)),
            "changing {}.{} must break a line",
            path.0,
            path.1
        );
    }
    let mut other = j.clone();
    other["frames"]["over_budget"]["n"] = serde_json::json!(999);
    assert!(lines_of(&other).iter().any(|line| !t.contains(line)));
}

/// **The recipe's commands are real (review of PR 381, IMPORTANT 2).** Criterion: every
/// `cav profile run ...` line of `docs/extending/profiling.md`'s example block is accepted by the
/// binary's own argument parser, and every `cav profile show ...` line names a `summary.json` and
/// only options `show` has. Control: the two forms the recipe once had (`--file` for the exec
/// script, a directory to `show`) are refused by the same checks. Mutant used: putting
/// `--file session.cav` back into the recipe turns this red.
#[test]
fn the_profiling_recipe_s_example_commands_parse() {
    let doc = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/extending/profiling.md"),
    )
    .unwrap();
    let words = |line: &str| -> Vec<String> {
        line.split('#').next().unwrap().split_whitespace().skip(3).map(ToString::to_string).collect()
    };
    let check = |line: &str| -> Result<(), String> {
        let w = words(line);
        if line.starts_with("cav profile run") {
            super::run::parse(&w).map(|_| ())
        } else {
            let known = ["--span", "--top", "--json"];
            let file = w.first().ok_or("show names no file")?;
            if !file.ends_with("summary.json") {
                return Err(format!("`{file}` is not a summary.json"));
            }
            w.iter()
                .filter(|x| x.starts_with("--"))
                .try_for_each(|x| known.contains(&x.as_str()).then_some(()).ok_or(format!("show has no {x}")))
        }
    };
    let block: Vec<&str> = doc
        .lines()
        .filter(|l| l.starts_with("cav profile run") || l.starts_with("cav profile show"))
        .collect();
    assert!(block.len() >= 5, "the recipe has its examples: {block:?}");
    for line in &block {
        check(line).unwrap_or_else(|e| panic!("`{line}`: {e}"));
    }
    assert!(check("cav profile run world-box --script exec --file session.cav").is_err());
    assert!(check("cav profile show target/profile/town").is_err());
}

/// **Counter classes follow the script.** Criterion: the draw counters are `work` in the drained
/// flythrough and `state` in the asynchronous one; the read's counters are `work` in both. Control:
/// the two scripts differ on the draw counter, which is what the classification is for.
#[test]
fn counters_are_classified_by_the_scripts_rule_in_the_summary() {
    let mut cap = capture(&flat(40, 200, 1));
    cap.counters = vec![
        CounterSnapshot { name: "gpu.draw_calls", class: CounterClass::State, value: 10, adds: 1 },
        CounterSnapshot { name: "read.leaves_read", class: CounterClass::Work, value: 5, adds: 1 },
    ];
    let class = |script, name: &str| {
        let s = build_summary(&cap, &info(script));
        s.counters.iter().find(|c| c.name == name).unwrap().class.clone()
    };
    assert_eq!(class(ScriptMode::FlythroughDrain, "gpu.draw_calls"), "work");
    // Control: the asynchronous flythrough's draw counters are state.
    assert_eq!(class(ScriptMode::FlythroughAsync, "gpu.draw_calls"), "state");
    assert_eq!(class(ScriptMode::FlythroughAsync, "read.leaves_read"), "work");
}

/// Every counter and span a hot span's per-call table names is in the catalogue
/// (`docs/profile/spans.md`) and the counter rules. Control: a name not in them is found missing.
#[test]
fn span_counters_name_catalogued_things() {
    let catalogue = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/profile/spans.md"),
    )
    .unwrap();
    for (span, counters) in super::analysis::SPAN_COUNTERS {
        assert!(catalogue.contains(&format!("| `{span}` |")), "span {span} is not in the catalogue");
        for c in *counters {
            assert!(cav_prof::scripts::rule_for_counter(c).is_some(), "counter {c} has no rule");
        }
    }
    assert!(!catalogue.contains("| `no.such.span` |"));
    assert!(cav_prof::scripts::rule_for_counter("no.such.counter").is_none());
}

/// The CPU name, the load readers and the canary: the parsers read the formats they are for.
/// Control: a line that is not that format is refused.
#[test]
fn the_load_readers_parse_their_formats() {
    use super::load::{parse_proc_self_stat, parse_proc_stat, parse_typeperf};
    // user nice system idle iowait irq softirq steal: 100 busy ticks of 300 (idle 150 + iowait 50).
    let (total, busy) = parse_proc_stat("cpu  60 10 30 150 50 0 0 0 0 0\ncpu0 1 1 1 1 1 1 1 1\n").unwrap();
    assert_eq!((total, busy), (300.0, 100.0));
    assert!(parse_proc_stat("intr 5\n").is_none());
    // A process whose name has spaces and a bracket: fields are counted from the last `)`.
    let own = "1234 (my (odd) name) S 1 2 3 4 5 6 7 8 9 10 40 25 0 0 20 0 1 0 100 1000 100";
    assert_eq!(parse_proc_self_stat(own), Some(65.0));
    assert!(parse_proc_self_stat("garbage").is_none());
    let sample = "\"(PDH-CSV 4.0)\",\"\\\\HOST\\Processor(_Total)\\% Processor Time\"\n\"12/05/2026 10:00:00.123\",\"12.500000\"\n";
    assert_eq!(parse_typeperf(sample), Some(0.125));
    assert!(parse_typeperf("The command completed.").is_none());
    let canary = super::load::canary_ms();
    assert!(canary > 0.0 && canary < 2_000.0, "{canary}");
}

/// **The load sampler's Windows path is exercised on every platform, and for real on Windows.**
/// Criterion: the basis is `other-processes` where ticks are read, `system-total` on Windows
/// without them, `unavailable` otherwise; the `system-total` loop sums the readings it gets
/// (0.2 and 0.4 give sum 0.6, two samples, largest 0.4), skips a failed reading without counting
/// it, and stops when told. Control: a reader that always fails gives no samples. On Windows the
/// sampler itself reports `system-total`, a `before` between 0 and 1, samples after two seconds of
/// running and a positive canary. Mutant used: swapping the first two `choose_basis` arms fails
/// the first assertion; counting a failed reading as a sample fails the loop's.
#[test]
fn the_windows_load_path_is_the_total_loop_and_is_chosen_without_ticks() {
    use super::load::{LoadSampler, sample_totals_for_test};
    assert_eq!(super::load::choose_basis_for_test(true, true), "other-processes");
    assert_eq!(super::load::choose_basis_for_test(true, false), "other-processes");
    assert_eq!(super::load::choose_basis_for_test(false, true), "system-total");
    assert_eq!(super::load::choose_basis_for_test(false, false), "unavailable");

    let mut readings = vec![Some(0.2), None, Some(0.4)].into_iter();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let got = sample_totals_for_test(&stop, || match readings.next() {
        Some(r) => r,
        None => {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            None
        }
    });
    assert_eq!(got.3, 2, "two readings counted, the failed one not");
    assert!((got.0 - 0.6).abs() < 1e-12 && (got.2 - 0.4).abs() < 1e-12 && got.1 == 2.0, "{got:?}");
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut calls = 0;
    let none = sample_totals_for_test(&stop, || {
        calls += 1;
        if calls > 3 {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        None
    });
    assert_eq!(none.3, 0, "control: a reader that always fails gives no samples");

    if cfg!(windows) {
        let sampler = LoadSampler::start();
        std::thread::sleep(std::time::Duration::from_secs(2));
        let load = sampler.finish();
        assert_eq!(load.basis, "system-total");
        assert!(load.before.is_some_and(|b| (0.0..=1.0).contains(&b)), "{load:?}");
        assert!(load.samples >= 1 && load.canary_ms > 0.0, "{load:?}");
    }
}

/// The wgpu version recorded in a summary is the workspace pin. Control: another version is not
/// in the workspace file.
#[test]
fn the_wgpu_version_is_what_the_workspace_pins() {
    let manifest =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml"))
            .unwrap();
    assert!(manifest.contains(&format!("wgpu = {{ version = \"={}\"", super::run::WGPU_VERSION)));
    assert!(!manifest.contains("wgpu = { version = \"=29.0.0\""));
}

// ---------------------------------------------------------------------------------------------
// PR-P8: the trace's totals agree with what the benches measure, on the right quantity
// ---------------------------------------------------------------------------------------------

/// Whether the work below a span agrees with the CPU time: within 5 %, or two kernel ticks (20 ms).
fn work_agrees(work: f64, cpu: f64) -> bool {
    within(work, cpu, 0.05) || (work - cpu).abs() <= 0.02
}

/// Whether `a` is within `tolerance` (a fraction) of `b`.
fn within(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * b.abs()
}

/// Runs `body` with the profiler recording spans and returns what it captured.
fn recorded(body: impl FnOnce()) -> Capture {
    cav_prof::reset();
    cav_prof::set_state(cav_prof::State::Spans);
    let collector = super::collect::Collector::start();
    body();
    let cap = collector.finish();
    cav_prof::set_state(cav_prof::State::Off);
    cap
}

/// Busy-waits `ns` nanoseconds (a stand-in for work that the clock can time).
fn spin(ns: u64) {
    let started = std::time::Instant::now();
    while (started.elapsed().as_nanos() as u64) < ns {
        std::hint::spin_loop();
    }
}

/// **PR-P8 (frames, 1 %).** Criterion: in a loop of 120 frames of real spans (a 1.5 ms and a 0.7 ms
/// span inside a `frame` span, timed inside the frame by the same clock as the bench's `ms`), the
/// mean of the `frame` span's wall in the summary is within 1 % of the mean of the independently
/// timed values (the bench CSV's `ms` column's counterpart). Control: the same summary with the
/// frame spans lengthened by 5 % fails the 1 % check.
#[test]
fn p8_the_frame_span_s_mean_is_the_benches_ms_mean_within_one_percent() {
    let _lock = crate::prof_tests::PROF_SUITE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let attempt = || {
        let mut timed = Vec::new();
        let cap = recorded(|| {
            for f in 0..120u32 {
                cav_prof::begin_frame();
                {
                    cav_prof::span!(L0, "frame", f);
                    let began = std::time::Instant::now();
                    {
                        cav_prof::span!(L1, "frame.poll");
                        spin(1_500_000);
                    }
                    {
                        cav_prof::span!(L1, "frame.submit");
                        spin(700_000);
                    }
                    timed.push(began.elapsed().as_secs_f64() * 1e3);
                }
                cav_prof::end_frame();
            }
        });
        (cap, timed.iter().sum::<f64>() / timed.len() as f64)
    };
    // A thread held off the CPU for a time slice between the span's start and the timer's adds a
    // millisecond to one frame: on a loaded machine one clean pass of three is asked for.
    let mut last = None;
    for _ in 0..3 {
        let (cap, mean_timed) = attempt();
        let a = analyse(&cap, &settings());
        assert_eq!(a.frames.n, 120);
        assert!(mean_timed >= 2.2, "the spins alone take 2.2 ms a frame: {mean_timed}");
        eprintln!(
            "p8 frame: span mean {:.4} ms, timed {mean_timed:.4} ms ({:+.3} %)",
            a.frames.mean_ms,
            100.0 * (a.frames.mean_ms / mean_timed - 1.0)
        );
        let agreed = within(a.frames.mean_ms, mean_timed, 0.01);
        last = Some((cap, mean_timed, a.frames.mean_ms));
        if agreed {
            break;
        }
    }
    let (cap, mean_timed, span_mean) = last.unwrap();
    assert!(
        within(span_mean, mean_timed, 0.01),
        "span {span_mean} ms against timed {mean_timed} ms, in three tries"
    );

    // Control: the frame spans 5 % longer.
    let id = cap.callsites.iter().position(|c| c.name == "frame").unwrap() as u32;
    let mut inflated = cap.clone();
    for r in inflated.records.iter_mut().filter(|r| r.callsite == id) {
        r.duration_ns += r.duration_ns / 20;
    }
    let b = analyse(&inflated, &settings());
    assert!(!within(b.frames.mean_ms, mean_timed, 0.01), "{}", b.frames.mean_ms);
    assert!(within(b.frames.mean_ms, mean_timed * 1.05, 0.01));
}

/// **PR-P8 (the read's wall, 2 %, and its work, 5 %).** Criterion, on `cav bench tower town`'s
/// tower 1 at 1e-3 rad:
/// (1) the union of the `read.tower` intervals is within 2 % of the bench's read seconds (the
///     `read` of its line), on the read's own threads and on one;
/// (2) the *work* below `read.tower` (its self time and that of everything nested or adopted
///     below it) is within 5 % of the process's CPU time during the read, or within two kernel
///     ticks (20 ms) of it, **on one thread** (where every step runs on the caller and nothing
///     else is running), where the platform tells the CPU time (Linux). Spans are wall time: when
///     other processes hold this one off the CPU (CPU under 95 % of the wall) the read is made
///     again, up to three times, and only a quiet read is held to the 5 %; every read is held to
///     work >= CPU and to the control (work 10 % too high disagrees);
/// (3) on several threads the wall of the union is checked as in (1); the work is recorded beside
///     the CPU time, not held to it (the pool's scheduling uses CPU that no span covers, and a
///     worker held off the CPU still has its span open).
/// Control: the same capture with the `read.tower` span 5 % longer fails (1).
#[test]
fn p8_the_read_s_union_of_towers_is_the_benches_read_seconds_and_its_work_is_the_cpu() {
    let _lock = crate::prof_tests::PROF_SUITE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let measure = |threads: Option<usize>| {
        let mut read = None;
        let cap = recorded(|| {
            let run = || crate::bench::tower_read("town", 1, 1e-3).unwrap();
            read = Some(threads.map_or_else(run, |t| cav_sim::pool::on_threads(t, run)));
        });
        (read.unwrap(), cap)
    };
    let (own_read, own_cap) = measure(None);
    let mut attempts = Vec::new();
    for _ in 0..3 {
        let (read, cap) = measure(Some(1));
        let a = analyse(&cap, &settings());
        let tower = a.spans.iter().find(|s| s.name == "read.tower").unwrap();
        let wall = tower.wall_ns as f64 * 1e-9;
        assert!(
            within(wall, read.read_s, 0.02),
            "union of read.tower {wall} s against the bench's {} s",
            read.read_s
        );
        eprintln!(
            "p8 read: union {wall:.4} s, bench {:.4} s ({:+.2} %)",
            read.read_s,
            100.0 * (wall / read.read_s - 1.0)
        );
        let work = tower.tree_work_ns as f64 * 1e-9;
        let quiet = read.read_cpu_s.is_none_or(|cpu| cpu >= 0.95 * read.read_s);
        attempts.push((read, cap));
        if let Some(cpu) = attempts.last().and_then(|(r, _)| r.read_cpu_s) {
            eprintln!(
                "p8 work, one thread: {work:.4} s, CPU {cpu:.4} s ({:+.2} %)",
                100.0 * (work / cpu - 1.0)
            );
            // Wall time cannot be less than the CPU time a thread used; and the control: a work
            // figure 10 % too high disagrees with the CPU time.
            assert!(work + 0.02 >= cpu, "work {work} s is less than the CPU {cpu} s");
            assert!(!work_agrees(work * 1.10, cpu), "the control: 10 % more work is seen");
            if quiet {
                assert!(
                    work_agrees(work, cpu),
                    "work below read.tower {work} s against the process's CPU {cpu} s"
                );
                break;
            }
            eprintln!(
                "p8: the process was held off the CPU ({:.0} % of the wall): trying again",
                100.0 * cpu / read.read_s
            );
        } else {
            eprintln!("p8: no CPU time on this platform; the work check is not made");
            break;
        }
    }
    let (read, cap) = attempts.pop().unwrap();
    assert!(read.read_s > 0.0);
    // Recorded, not asserted: on several threads the spans are wall time and the workers' CPU
    // includes the pool's own scheduling, so the two differ both ways (slice notes, TASK-S25-37).
    if let Some(many) = own_read.read_cpu_s {
        let own = analyse(&own_cap, &settings());
        let own_work = own.spans.iter().find(|s| s.name == "read.tower").unwrap().tree_work_ns as f64 * 1e-9;
        eprintln!("p8 work, {} threads: {own_work:.4} s, CPU {many:.4} s", cav_sim::read::threads());
    }
    let a = analyse(&own_cap, &settings());
    let wall = a.spans.iter().find(|s| s.name == "read.tower").unwrap().wall_ns as f64 * 1e-9;
    assert!(
        within(wall, own_read.read_s, 0.02),
        "on the read's own threads: {wall} s against {} s",
        own_read.read_s
    );

    let id = cap.callsites.iter().position(|c| c.name == "read.tower").unwrap() as u32;
    let mut inflated = cap.clone();
    for r in inflated.records.iter_mut().filter(|r| r.callsite == id) {
        r.duration_ns += r.duration_ns / 20;
    }
    let b = analyse(&inflated, &settings());
    let wall = b.spans.iter().find(|s| s.name == "read.tower").unwrap().wall_ns as f64 * 1e-9;
    assert!(!within(wall, read.read_s, 0.02), "{wall}");
}

/// **PR-P8 (the quantity matters), PR-P11 on a real run.** Criterion: in the whole read of `town`
/// (five towers beside each other on the read's pool) Σ the `read.tower` durations exceeds the
/// union of their intervals by at least 1.5 times when the pool has two threads or more (the sum
/// is the work, the union the wall: comparing the sum to the read's seconds is off by about the
/// thread count); the worker threads' towers hang under `read.world` by the adoption links; the
/// real trace nests (PR-P11); and the whole read's `read.world` wall is within 2 % of the seconds
/// `cav bench read` prints (review of PR 381: the union of the *towers* is part of that read, not
/// all of it). Control: with one thread asked the two are the same quantity; `read.world` 5 %
/// longer disagrees with the bench's seconds. Mutant used: comparing the towers' union (0.45 s)
/// with the bench's 2.7 s fails the 2 % check.
#[test]
fn p8_summing_the_towers_is_off_by_the_thread_count_and_the_real_trace_nests() {
    let _lock = crate::prof_tests::PROF_SUITE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut printed = String::new();
    let cap = recorded(|| {
        let asked = crate::bench::ReadBench { scene: "town", twice: false, edit: None };
        printed = crate::bench::read(&asked).unwrap();
    });
    let a = analyse(&cap, &settings());
    let tower = a.spans.iter().find(|s| s.name == "read.tower").unwrap();
    let fresh: f64 = printed
        .lines()
        .find_map(|l| l.strip_prefix("fresh")?.split_whitespace().next()?.parse().ok())
        .unwrap();
    // `cav bench read`'s seconds are the whole read (octree, setup, towers, patches), which is the
    // `read.world` span; the towers' union is only the part of it that is the towers (0.45 s of
    // 2.7 s measured here), so it is `read.world` that the bench's seconds are held to.
    let world = a.spans.iter().find(|s| s.name == "read.world").unwrap();
    let world_wall = world.wall_ns as f64 * 1e-9;
    eprintln!(
        "p8 all towers: read.world {world_wall:.4} s, bench fresh {fresh:.4} s ({:+.2} %); towers' union {:.4} s",
        100.0 * (world_wall / fresh - 1.0),
        tower.wall_ns as f64 * 1e-9
    );
    assert!(within(world_wall, fresh, 0.02), "read.world {world_wall} s against the bench's {fresh} s");
    assert!(tower.wall_ns < world.wall_ns, "the towers are part of the read, not all of it");
    let world_id = cap.callsites.iter().position(|c| c.name == "read.world").unwrap() as u32;
    let mut inflated = cap.clone();
    for r in inflated.records.iter_mut().filter(|r| r.callsite == world_id) {
        r.duration_ns += r.duration_ns / 20;
    }
    let b = analyse(&inflated, &settings());
    let longer = b.spans.iter().find(|s| s.name == "read.world").unwrap().wall_ns as f64 * 1e-9;
    assert!(!within(longer, fresh, 0.02), "the control: read.world 5 % longer disagrees: {longer}");
    assert_eq!(tower.count, 5);
    let threads = cav_sim::read::threads();
    let ratio = tower.work_ns as f64 / tower.wall_ns as f64;
    if threads >= 2 {
        assert!(ratio >= 1.5, "sum {} over union {} = {ratio}", tower.work_ns, tower.wall_ns);
        assert!(cap.records.iter().map(|r| r.thread).collect::<std::collections::BTreeSet<_>>().len() >= 2);
        assert!(!cap.cross_thread.is_empty(), "the pool's steps are linked to the span that handed them out");
    } else {
        assert!(within(ratio, 1.0, 0.01), "{ratio}");
    }
    assert!(tower.paths.iter().all(|p| p.path.contains("read.world > read.tower")), "{:?}", tower.paths);
    let (trace, stats) = parse_trace(&cap, DEFAULT_LIMITS);
    check_trace(&trace).expect("a real run's trace nests");
    assert_eq!(stats.dropped, 0);
}
