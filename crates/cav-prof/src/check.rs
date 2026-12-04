//! Structural, attribution, and grain-rule verifiers for `PR-P6a`, `PR-P6b`, and `PR-P7`
//! (`docs/research/profiler.md` §§2.1, 11, `TASK-S25-36`).

use std::collections::BTreeMap;

use crate::{CallsiteMeta, Level, MAX_SPAN_DEPTH, Snapshot, SpanRecord};

/// Maximum valid span duration for `PR-P6b`: one hour in nanoseconds (`3,600,000,000,000 ns`).
pub const ONE_HOUR_NS: u64 = 3_600_000_000_000;

/// Minimum named-span attribution share for `PR-P6a` (`90 %`).
pub const ATTRIBUTION_FLOOR: f64 = 0.90;

/// Minimum combined self-time share of the top two `L1` spans required before running the
/// `PR-P6a` omission control (`15 %`).
pub const TOP_TWO_SELF_SHARE_FLOOR: f64 = 0.15;

/// Minimum `p50` duration for `L0` and `L1` spans under `PR-P7` (`20 µs` = `20,000 ns`).
pub const L0_L1_MIN_P50_NS: u64 = 20_000;

/// Minimum `p50` duration for `L2` spans under `PR-P7` (`5 µs` = `5,000 ns`).
pub const L2_MIN_P50_NS: u64 = 5_000;

fn callsite_name(callsites: &[CallsiteMeta], id: u32) -> &str {
    callsites.get(id as usize).map_or("<unknown>", |m| m.name)
}

/// Checks per-thread clock monotonicity, nesting containment, sibling disjointness, and duration
/// bounds across `records` (`PR-P6b`, `docs/research/profiler.md` §11).
///
/// Records on each thread are emitted on span exit (post-order). This verifier reconstructs each
/// thread's LIFO span forest in $O(N)$ without sorting, flagging:
/// - durations above [`ONE_HOUR_NS`] (including wrapped negative `u64` deltas) or `start + duration`
///   overflow;
/// - depths at or above [`MAX_SPAN_DEPTH`];
/// - out-of-order guard drops (orphan children left open when an outer depth closes or at end of
///   stream);
/// - children whose `[start_ns, end_ns]` interval is not contained within their parent's;
/// - same-depth chronological siblings with decreasing `start_ns` or overlapping intervals
///   (`prev_end > next_start`).
///
/// # Errors
/// Returns every invariant violation detected across all threads.
pub fn check_clock_and_nesting(
    records: &[SpanRecord],
    callsites: &[CallsiteMeta],
) -> Result<(), Vec<String>> {
    let mut by_thread: BTreeMap<u16, Vec<(usize, SpanRecord)>> = BTreeMap::new();
    for (idx, &rec) in records.iter().enumerate() {
        by_thread.entry(rec.thread).or_default().push((idx, rec));
    }

    let mut errors = Vec::new();
    for (tid, stream) in by_thread {
        let mut completed_at_depth: Vec<Vec<(usize, SpanRecord, u64)>> =
            (0..=MAX_SPAN_DEPTH).map(|_| Vec::new()).collect();

        for (idx, rec) in stream {
            let name = callsite_name(callsites, rec.callsite);
            let d = rec.depth as usize;
            if d >= MAX_SPAN_DEPTH {
                errors.push(format!(
                    "thread {tid} record #{idx} `{name}` depth {d} >= MAX_SPAN_DEPTH ({MAX_SPAN_DEPTH})"
                ));
                continue;
            }
            if rec.duration_ns > ONE_HOUR_NS {
                errors.push(format!(
                    "thread {tid} record #{idx} `{name}` duration {} ns exceeds 1 hour ({ONE_HOUR_NS} ns)",
                    rec.duration_ns
                ));
                continue;
            }
            let Some(end_ns) = rec.start_ns.checked_add(rec.duration_ns) else {
                errors.push(format!(
                    "thread {tid} record #{idx} `{name}` start {} + duration {} overflows u64",
                    rec.start_ns, rec.duration_ns
                ));
                continue;
            };

            // Any deeper levels `> d + 1` still holding records missed their intermediate parent.
            for (deep, orphans) in completed_at_depth.iter_mut().enumerate().skip(d + 2) {
                for &(oidx, orec, _) in orphans.iter() {
                    let oname = callsite_name(callsites, orec.callsite);
                    errors.push(format!(
                        "thread {tid} record #{oidx} `{oname}` at depth {deep} orphaned when `{name}` closed at depth {d}"
                    ));
                }
                orphans.clear();
            }

            // Direct children at `d + 1` must lie inside `[rec.start_ns, end_ns]` and be disjoint
            // with non-decreasing starts.
            {
                let children = &mut completed_at_depth[d + 1];
                for &(cidx, crec, cend) in children.iter() {
                    let cname = callsite_name(callsites, crec.callsite);
                    if crec.start_ns < rec.start_ns || cend > end_ns {
                        errors.push(format!(
                            "thread {tid} child #{cidx} `{cname}` [{}..{}] outside parent #{idx} `{name}` [{}..{}]",
                            crec.start_ns, cend, rec.start_ns, end_ns
                        ));
                    }
                }
                children.clear();
            }

            // Check against the immediately preceding sibling at depth `d` under the same open parent.
            if let Some(&(pidx, prec, pend)) = completed_at_depth[d].last() {
                let pname = callsite_name(callsites, prec.callsite);
                if rec.start_ns < prec.start_ns {
                    errors.push(format!(
                        "thread {tid} depth {d}: sibling #{idx} `{name}` start {} < previous #{pidx} `{pname}` start {}",
                        rec.start_ns, prec.start_ns
                    ));
                }
                if pend > rec.start_ns {
                    errors.push(format!(
                        "thread {tid} depth {d}: sibling #{pidx} `{pname}` [{}..{}] overlaps #{idx} `{name}` [{}..{}]",
                        prec.start_ns, pend, rec.start_ns, end_ns
                    ));
                }
            }

            completed_at_depth[d].push((idx, rec, end_ns));
        }

        // At the end of a quiescent snapshot, every non-root child (`depth >= 1`) must have had its
        // enclosing parent close after it.
        for (d, leftovers) in completed_at_depth.iter().enumerate().skip(1) {
            for &(oidx, orec, oend) in leftovers {
                let oname = callsite_name(callsites, orec.callsite);
                errors.push(format!(
                    "thread {tid} record #{oidx} `{oname}` [{}..{}] at depth {d} has no closing parent (out-of-order guard drop or unclosed parent)",
                    orec.start_ns, oend
                ));
            }
        }
    }

    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// Convenience wrapper checking [`Snapshot::records`] (and each frame in [`Snapshot::frames`] when
/// `dropped_spans == 0`) against [`check_clock_and_nesting`].
///
/// # Errors
/// Returns any clock or nesting violation found in the snapshot.
pub fn check_snapshot_clock_and_nesting(snapshot: &Snapshot) -> Result<(), Vec<String>> {
    if snapshot.dropped_records == 0 {
        check_clock_and_nesting(&snapshot.records, &snapshot.callsites)?;
    }
    for frame in &snapshot.frames {
        if frame.dropped_spans == 0 {
            check_clock_and_nesting(&frame.spans, &snapshot.callsites)?;
        }
    }
    Ok(())
}

/// Summary of `frame` → direct `L1` children attribution (`PR-P6a`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrameAttributionReport {
    /// Number of `frame` (`L0`) instances evaluated.
    pub frame_count: usize,
    /// Median across frames of `sum(direct L1 children duration) / frame.duration_ns`.
    pub median_share: f64,
    /// Per-frame attribution shares in chronological frame order.
    pub frame_shares: Vec<f64>,
    /// Top two `L1` span names by `self_ns` and their combined share of total `frame` wall time.
    pub top_two_l1: Option<(&'static str, &'static str, f64)>,
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 { sorted[n / 2] } else { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) }
}

/// Evaluates `PR-P6a` frame attribution on `snapshot`: for each completed frame containing an `L0`
/// `"frame"` span, computes `Σ(direct L1 children under frame) / frame.duration_ns`.
#[must_use]
pub fn evaluate_frame_l1_attribution(snapshot: &Snapshot) -> FrameAttributionReport {
    let mut shares = Vec::new();
    let mut total_frame_ns: u64 = 0;

    let eval_slice = |records: &[SpanRecord], shares: &mut Vec<f64>, total_frame_ns: &mut u64| {
        for rec in records {
            let Some(meta) = snapshot.callsites.get(rec.callsite as usize) else { continue };
            if meta.level != Level::L0 || meta.name != "frame" || rec.duration_ns == 0 {
                continue;
            }
            let f_start = rec.start_ns;
            let f_end = rec.start_ns.saturating_add(rec.duration_ns);
            *total_frame_ns = total_frame_ns.saturating_add(rec.duration_ns);
            let mut l1_sum: u64 = 0;
            for child in records {
                if child.thread != rec.thread || child.depth != rec.depth + 1 {
                    continue;
                }
                let c_end = child.start_ns.saturating_add(child.duration_ns);
                if child.start_ns < f_start || c_end > f_end {
                    continue;
                }
                if let Some(cmeta) = snapshot.callsites.get(child.callsite as usize)
                    && cmeta.level == Level::L1
                {
                    l1_sum = l1_sum.saturating_add(child.duration_ns);
                }
            }
            shares.push((l1_sum as f64) / (rec.duration_ns as f64));
        }
    };

    if !snapshot.frames.is_empty() {
        for frame in &snapshot.frames {
            if frame.dropped_spans == 0 {
                eval_slice(&frame.spans, &mut shares, &mut total_frame_ns);
            }
        }
    } else {
        eval_slice(&snapshot.records, &mut shares, &mut total_frame_ns);
    }

    let mut l1_by_self: Vec<(&'static str, u64)> = snapshot
        .spans
        .iter()
        .filter(|s| s.meta.level == Level::L1)
        .fold(BTreeMap::<&'static str, u64>::new(), |mut acc, s| {
            *acc.entry(s.meta.name).or_default() += s.self_ns;
            acc
        })
        .into_iter()
        .collect();
    l1_by_self.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let top_two_l1 = if total_frame_ns > 0 && l1_by_self.len() >= 2 {
        let combined = l1_by_self[0].1.saturating_add(l1_by_self[1].1);
        Some((l1_by_self[0].0, l1_by_self[1].0, (combined as f64) / (total_frame_ns as f64)))
    } else {
        None
    };

    FrameAttributionReport {
        frame_count: shares.len(),
        median_share: median_f64(&shares),
        frame_shares: shares,
        top_two_l1,
    }
}

/// Attribution result for one `read.tower` span instance (`PR-P6a`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TowerAttribution {
    /// First span argument (`args[0]`, tower index).
    pub tower_arg: u32,
    /// Span start timestamp (`ns`).
    pub start_ns: u64,
    /// Span wall duration (`ns`).
    pub duration_ns: u64,
    /// 1-D interval union of named direct and cross-thread adopted child spans (`ns`).
    pub union_children_ns: u64,
    /// Covered wall fraction (`union_children_ns / duration_ns`).
    pub share: f64,
}

/// Computes the 1-D union length of half-open intervals `[start, end)`.
#[must_use]
pub fn union_interval_ns(mut intervals: Vec<(u64, u64)>) -> u64 {
    intervals.retain(|&(s, e)| e > s);
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut total: u64 = 0;
    let (mut cur_s, mut cur_e) = intervals[0];
    for &(s, e) in &intervals[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total = total.saturating_add(cur_e - cur_s);
            cur_s = s;
            cur_e = e;
        }
    }
    total.saturating_add(cur_e - cur_s)
}

/// Evaluates `PR-P6a` `read.tower` attribution on `snapshot`: for each `read.tower` span record,
/// computes the union of its named direct children's wall intervals (same-thread direct children
/// plus cross-thread adopted children) divided by `read.tower`'s own duration.
#[must_use]
pub fn evaluate_tower_attribution(snapshot: &Snapshot) -> Vec<TowerAttribution> {
    let mut out = Vec::new();
    for rec in &snapshot.records {
        let Some(meta) = snapshot.callsites.get(rec.callsite as usize) else { continue };
        if meta.name != "read.tower" || rec.duration_ns == 0 {
            continue;
        }
        let t_start = rec.start_ns;
        let t_end = rec.start_ns.saturating_add(rec.duration_ns);
        let mut intervals = Vec::new();

        // 1. Direct same-thread named children (`depth == rec.depth + 1`).
        for child in &snapshot.records {
            if child.thread != rec.thread || child.depth != rec.depth + 1 {
                continue;
            }
            let c_end = child.start_ns.saturating_add(child.duration_ns);
            if child.start_ns >= t_start && c_end <= t_end {
                intervals.push((child.start_ns, c_end));
            }
        }

        // 2. Cross-thread adopted children whose parent is this exact `read.tower` instance.
        for edge in &snapshot.cross_thread {
            if edge.parent_thread == rec.thread
                && edge.parent_callsite == rec.callsite
                && edge.parent_start_ns == rec.start_ns
            {
                let cs = edge.child_start_ns.max(t_start);
                let ce = edge.child_start_ns.saturating_add(edge.duration_ns).min(t_end);
                if ce > cs {
                    intervals.push((cs, ce));
                }
            }
        }

        let union_children_ns = union_interval_ns(intervals);
        out.push(TowerAttribution {
            tower_arg: rec.args[0],
            start_ns: rec.start_ns,
            duration_ns: rec.duration_ns,
            union_children_ns,
            share: (union_children_ns as f64) / (rec.duration_ns as f64),
        });
    }
    out
}

/// Checks the grain rule (`PR-P7`, `docs/research/profiler.md` §2.1): every recorded `L0`/`L1`
/// span must have `p50_ns >= 20 µs` (`20,000 ns`) and every recorded `L2` span must have
/// `p50_ns >= 5 µs` (`5,000 ns`).
///
/// # Errors
/// Returns one diagnostic line per callsite whose `p50_ns` falls below its level's minimum grain.
pub fn check_grain_rule(snapshot: &Snapshot) -> Result<(), Vec<String>> {
    let mut violations = Vec::new();
    for s in &snapshot.spans {
        if s.count == 0 {
            continue;
        }
        let min_ns = match s.meta.level {
            Level::L0 | Level::L1 => L0_L1_MIN_P50_NS,
            Level::L2 => L2_MIN_P50_NS,
        };
        if s.p50_ns < min_ns {
            violations.push(format!(
                "span `{}` ({:?} at {}:{}) has p50 = {} ns < {} ns minimum grain (count = {})",
                s.meta.name, s.meta.level, s.meta.file, s.meta.line, s.p50_ns, min_ns, s.count
            ));
        }
    }
    if violations.is_empty() { Ok(()) } else { Err(violations) }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, PoisonError};
    use web_time::Instant;

    use super::*;
    use crate::scripts::{COUNTER_RULES, ScriptMode, classify_for_script};
    use crate::{
        CounterClass, CounterSnapshot, State, enter_manual_span_for_test, reset, snapshot,
        with_muted_callsites, with_state,
    };

    static CHECK_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn spin_us(us: u64) {
        let t = Instant::now();
        let target = us * 1_000;
        while (t.elapsed().as_nanos() as u64) < target {
            std::hint::spin_loop();
        }
    }

    #[test]
    fn pr_p6b_clock_and_nesting_passes_valid_and_flags_out_of_order_guard_and_corruptions() {
        let _guard = CHECK_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);

        // 1. Valid multi-threaded nested execution passes cleanly.
        reset();
        with_state(State::Detail, || {
            crate::begin_frame();
            {
                crate::span!(L0, "frame");
                {
                    crate::span!(L1, "test.phase_a");
                    spin_us(25);
                    {
                        crate::span!(L2, "test.leaf_a");
                        spin_us(8);
                    }
                }
                {
                    crate::span!(L1, "test.phase_b");
                    let ctx = crate::context();
                    std::thread::scope(|s| {
                        for w in 0..2u32 {
                            s.spawn(move || {
                                let _a = crate::adopt(ctx);
                                crate::span!(L1, "test.worker", w);
                                spin_us(25);
                            });
                        }
                    });
                }
            }
            crate::end_frame();
        });
        let snap = snapshot();
        assert_eq!(check_snapshot_clock_and_nesting(&snap), Ok(()));
        assert_eq!(check_grain_rule(&snap), Ok(()));

        // 2. Control 1 (`PR-P6b`): real outer guard dropped BEFORE inner guard is flagged!
        reset();
        with_state(State::Spans, || {
            let parent = enter_manual_span_for_test(Level::L1, "ctrl.parent");
            spin_us(5);
            let child = enter_manual_span_for_test(Level::L1, "ctrl.child");
            spin_us(5);
            drop(parent); // <-- out-of-order drop!
            spin_us(5);
            drop(child);
        });
        let bad_guard_snap = snapshot();
        let errs = check_snapshot_clock_and_nesting(&bad_guard_snap)
            .expect_err("out-of-order guard drop must be flagged by PR-P6b");
        assert!(errs.iter().any(|e| e.contains("ctrl.child")), "{errs:?}");

        // 3. Controls 2..5: child outside parent, overlapping siblings, non-monotonic starts, > 1 h.
        let meta = [
            CallsiteMeta { name: "p", module: "m", file: "f.rs", line: 1, level: Level::L0 },
            CallsiteMeta { name: "c", module: "m", file: "f.rs", line: 2, level: Level::L1 },
        ];
        // Child [100..160] outside parent [100..140]:
        let outside = [
            SpanRecord { callsite: 1, thread: 0, depth: 1, start_ns: 100, duration_ns: 60, args: [0; 2] },
            SpanRecord { callsite: 0, thread: 0, depth: 0, start_ns: 100, duration_ns: 40, args: [0; 2] },
        ];
        assert!(check_clock_and_nesting(&outside, &meta).is_err());

        // Overlapping siblings [100..150] and [140..180]:
        let overlap = [
            SpanRecord { callsite: 1, thread: 0, depth: 1, start_ns: 100, duration_ns: 50, args: [0; 2] },
            SpanRecord { callsite: 1, thread: 0, depth: 1, start_ns: 140, duration_ns: 40, args: [0; 2] },
            SpanRecord { callsite: 0, thread: 0, depth: 0, start_ns: 90, duration_ns: 100, args: [0; 2] },
        ];
        assert!(check_clock_and_nesting(&overlap, &meta).is_err());

        // Decreasing sibling starts [200..210] then [150..160]:
        let backwards = [
            SpanRecord { callsite: 0, thread: 0, depth: 0, start_ns: 200, duration_ns: 10, args: [0; 2] },
            SpanRecord { callsite: 0, thread: 0, depth: 0, start_ns: 150, duration_ns: 10, args: [0; 2] },
        ];
        assert!(check_clock_and_nesting(&backwards, &meta).is_err());

        // Over-an-hour and wrapped-negative durations:
        for bad_dur in [ONE_HOUR_NS + 1, 0u64.wrapping_sub(1)] {
            let huge = [SpanRecord {
                callsite: 0,
                thread: 0,
                depth: 0,
                start_ns: 10,
                duration_ns: bad_dur,
                args: [0; 2],
            }];
            assert!(check_clock_and_nesting(&huge, &meta).is_err());
        }
    }

    #[test]
    fn pr_p6a_muted_callsites_and_script_rules_behave_as_specified() {
        let _guard = CHECK_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        reset();
        with_state(State::Spans, || {
            for _ in 0..5 {
                crate::begin_frame();
                {
                    crate::span!(L0, "frame");
                    {
                        crate::span!(L1, "sim.hot_a");
                        spin_us(120);
                    }
                    {
                        crate::span!(L1, "sim.hot_b");
                        spin_us(90);
                    }
                    {
                        crate::span!(L1, "sim.cold_c");
                        spin_us(30);
                    }
                }
                crate::end_frame();
            }
        });
        let base = snapshot();
        let rep = evaluate_frame_l1_attribution(&base);
        assert_eq!(rep.frame_count, 5);
        assert!(rep.median_share >= ATTRIBUTION_FLOOR, "{rep:?}");
        let (top1, top2, top_share) = rep.top_two_l1.expect("at least 2 L1 spans");
        assert!(top_share >= TOP_TWO_SELF_SHARE_FLOOR, "{rep:?}");

        // Control: muting the top two L1 callsites drops attribution well below 90 %.
        reset();
        with_state(State::Spans, || {
            with_muted_callsites(&[top1, top2], || {
                for _ in 0..5 {
                    crate::begin_frame();
                    {
                        crate::span!(L0, "frame");
                        {
                            crate::span!(L1, "sim.hot_a");
                            spin_us(120);
                        }
                        {
                            crate::span!(L1, "sim.hot_b");
                            spin_us(90);
                        }
                        {
                            crate::span!(L1, "sim.cold_c");
                            spin_us(30);
                        }
                    }
                    crate::end_frame();
                }
            });
        });
        let muted = snapshot();
        let ctrl_rep = evaluate_frame_l1_attribution(&muted);
        assert!(ctrl_rep.median_share < ATTRIBUTION_FLOOR, "control must fail 90% floor: {ctrl_rep:?}");

        // Script classification check: `gpu.draw_calls` is Work in FlythroughDrain, State in FlythroughAsync.
        let draw_snap =
            CounterSnapshot { name: "gpu.draw_calls", class: CounterClass::Work, value: 10, adds: 1 };
        assert_eq!(classify_for_script(ScriptMode::FlythroughDrain, &draw_snap), CounterClass::Work);
        assert_eq!(classify_for_script(ScriptMode::FlythroughAsync, &draw_snap), CounterClass::State);
        assert!(COUNTER_RULES.len() >= 25);
    }
}
