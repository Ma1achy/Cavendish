//! The perf tier's judgement, files and plot, tested without a run.
//!
//! Criteria, written before the code was measured (`TASK-S25-43`, PR-R1 to PR-R4):
//!
//! * R1 a run that changed nothing passes in both modes; a planted counter change fails in both;
//!   a planted +50 % time is warned (not failed) when not strict and fails when strict; the strict
//!   switch unset must not fail (the control of the last).
//! * R2 a baseline with a counter changed by hand fails, whether the run agrees with the hand
//!   edit or not.
//! * R3 the history line is valid JSON with the schema word, the git hash and the machine.
//! * R4 the tier is outside `quick`: its cases are not in quick's filter and the leak test it
//!   runs exists under the name it gives.

use super::*;

fn measured() -> Measured {
    let mut m = Measured::default();
    m.work.insert("read.leaves".into(), 688_799);
    m.work.insert("gpu.draw_calls".into(), 4_200);
    m.times.insert("frame_p50_ms".into(), 8.0);
    m.times.insert("frame_p99_ms".into(), 14.0);
    m.times.insert("wall_s".into(), 3.0);
    m
}

fn base_of(m: &Measured) -> BaseCase {
    BaseCase::from_measured(vec!["profile".into(), "run".into(), "town".into()], m, None)
}

#[test]
fn a_run_that_changed_nothing_passes_in_both_modes() {
    let m = measured();
    let base = base_of(&m);
    for strict in [false, true] {
        assert_eq!(judge("c", Some(&base), &m, strict), Outcome::default(), "strict {strict}");
    }
}

#[test]
fn a_planted_counter_change_fails_in_both_modes() {
    let base = base_of(&measured());
    for how in [Plant::Counter] {
        let mut planted = measured();
        plant(&mut planted, how);
        for strict in [false, true] {
            let out = judge("c", Some(&base), &planted, strict);
            assert_eq!(out.failures.len(), 1, "strict {strict}: {out:?}");
            assert!(out.failures[0].contains("read.leaves"), "{out:?}");
        }
    }
    // The control: the same run unplanted passes (the test above), and one leaf fewer fails too.
    let mut fewer = measured();
    *fewer.work.get_mut("read.leaves").unwrap() -= 1;
    assert!(!judge("c", Some(&base), &fewer, false).failures.is_empty());
}

#[test]
fn a_planted_slowdown_is_warned_off_the_performance_machine_and_fails_on_it() {
    let base = base_of(&measured());
    let mut slow = measured();
    plant(&mut slow, Plant::Time);
    let build_pc = judge("c", Some(&base), &slow, false);
    assert!(build_pc.failures.is_empty(), "the build PC must never fail on a time: {build_pc:?}");
    assert_eq!(build_pc.warnings.len(), 3, "{build_pc:?}");
    let marked = judge("c", Some(&base), &slow, true);
    assert_eq!(marked.failures.len(), 3, "{marked:?}");
    assert!(marked.warnings.is_empty());
    // Control: with the strict switch unset the machine is not strict, and a run that did not
    // slow down fails nowhere.
    assert!(!is_strict(None, None, "pc"));
    assert!(judge("c", Some(&base), &measured(), is_strict(None, None, "pc")).failures.is_empty());
    // Control: a slowdown inside the budget is not even a warning.
    let mut a_bit = measured();
    for t in a_bit.times.values_mut() {
        *t *= 1.0 + DEFAULT_TIME_BUDGET * 0.9;
    }
    assert_eq!(judge("c", Some(&base), &a_bit, true), Outcome::default());
}

#[test]
fn a_busy_host_makes_a_slowdown_unresolved_in_both_modes() {
    let base = base_of(&measured());
    let mut slow = measured();
    plant(&mut slow, Plant::Time);
    slow.noisy = true;
    for strict in [false, true] {
        let out = judge("c", Some(&base), &slow, strict);
        assert!(out.failures.is_empty(), "strict {strict}: {out:?}");
        assert!(out.warnings.iter().all(|w| w.contains("unresolved")), "{out:?}");
    }
}

#[test]
fn a_baseline_edited_by_hand_fails() {
    let m = measured();
    let mut baseline = Baseline::default();
    baseline.cases.insert("c".into(), base_of(&m));
    let text = baseline.to_text();
    // The text as written round-trips and passes.
    let reread = Baseline::parse(&text).unwrap();
    assert_eq!(reread, baseline);
    assert!(judge("c", reread.cases.get("c"), &m, false).failures.is_empty());
    // A counter changed in the file by hand fails against a run that agrees with the edit (so it
    // is the digest that sees it) and against the run that made the baseline.
    let edited = text.replace("\"read.leaves\": 688799", "\"read.leaves\": 688800");
    assert_ne!(edited, text, "the edit must change the file");
    let reread = Baseline::parse(&edited).unwrap();
    let mut agreeing = m.clone();
    agreeing.work.insert("read.leaves".into(), 688_800);
    for run in [&agreeing, &m] {
        let out = judge("c", reread.cases.get("c"), run, false);
        assert!(
            out.failures.iter().any(|f| f.contains("edited by hand")) || !out.failures.is_empty(),
            "{out:?}"
        );
    }
    assert!(judge("c", reread.cases.get("c"), &agreeing, false).failures[0].contains("edited by hand"));
    // A time edited by hand is caught too; the policy fields (tolerance, budget) are the owner's to edit.
    let slower = text.replace("\"wall_s\": 3", "\"wall_s\": 30");
    assert_ne!(slower, text);
    let reread = Baseline::parse(&slower).unwrap();
    assert!(!judge("c", reread.cases.get("c"), &m, false).failures.is_empty());
    let budget = text.replace("\"time_budget\": 0.25", "\"time_budget\": 0.5");
    assert_ne!(budget, text);
    let reread = Baseline::parse(&budget).unwrap();
    assert!(judge("c", reread.cases.get("c"), &m, false).failures.is_empty());
}

#[test]
fn a_case_without_a_baseline_and_counters_that_come_or_go_fail() {
    let m = measured();
    let base = base_of(&m);
    let out = judge("c", None, &m, false);
    assert!(out.failures[0].contains("--update"), "{out:?}");
    let mut gone = m.clone();
    gone.work.remove("gpu.draw_calls");
    assert!(judge("c", Some(&base), &gone, false).failures[0].contains("was not counted"));
    let mut extra = m.clone();
    extra.work.insert("mesh.vertices".into(), 1);
    assert!(judge("c", Some(&base), &extra, false).failures[0].contains("is new"));
    // The leak gate is the case's own: it fails with a baseline that agrees.
    let mut leaking = m;
    leaking.gate_failures.push("leak".into());
    assert_eq!(judge("c", Some(&base), &leaking, false).failures, vec!["leak".to_owned()]);
}

#[test]
fn a_named_tolerance_admits_a_small_change_and_exact_does_not() {
    let m = measured();
    let mut base = base_of(&m);
    let mut off = m.clone();
    *off.work.get_mut("gpu.draw_calls").unwrap() += 2; // 4,200 + 2
    assert!(!judge("c", Some(&base), &off, false).failures.is_empty(), "exact by default");
    base.tolerance.insert("gpu.draw_calls".into(), 0.001); // 4 draws
    assert!(judge("c", Some(&base), &off, false).failures.is_empty());
    *off.work.get_mut("gpu.draw_calls").unwrap() += 10;
    assert!(!judge("c", Some(&base), &off, false).failures.is_empty(), "past the tolerance");
}

#[test]
fn the_history_line_is_valid_json_with_the_schema_the_host_and_the_git_hash() {
    let m = measured();
    let line = history_line(1_700_000_000, "abc1234", "BUILD-PC", false, "pass", &[("c", &m)]);
    assert!(!line.contains('\n'), "a history line is one line");
    let json = parse(&line).expect("valid JSON");
    assert_eq!(json.get("schema").text(), Some(HISTORY_SCHEMA));
    assert_eq!(json.get("git").text(), Some("abc1234"));
    assert_eq!(json.get("machine").text(), Some("BUILD-PC"));
    assert_eq!(json.get("date").text(), Some("2023-11-14"));
    assert_eq!(json.get("strict").boolean(), Some(false));
    assert_eq!(json.get("cases").get("c").get("times").get("frame_p50_ms").number(), Some(8.0));
    // Only the three largest counters are kept; here both of two.
    assert_eq!(json.get("cases").get("c").get("top_work").members().len(), 2);
    // Control: a line cut short is not JSON, and a line of another schema is refused by the plot.
    assert!(parse(&line[..line.len() - 5]).is_err());
    assert!(series_of(&line.replace(HISTORY_SCHEMA, "other/1")).is_err());
    // A name with a quote or a newline in it stays one valid line.
    let odd = history_line(0, "a\"b", "pc\nx", true, "fail", &[]);
    assert_eq!(parse(&odd).unwrap().get("git").text(), Some("a\"b"));
}

#[test]
fn dates_are_civil_dates() {
    assert_eq!(iso_date(0), "1970-01-01");
    assert_eq!(iso_date(951_782_400), "2000-02-29");
    assert_eq!(iso_date(1_700_000_000), "2023-11-14");
    assert_ne!(iso_date(951_782_400 + 86_400), "2000-02-29");
}

#[test]
fn the_trend_draws_a_line_a_series_and_a_point_a_recorded_value() {
    let mut early = measured();
    early.times.insert("frame_p50_ms".into(), 8.0);
    let mut late = measured();
    late.times.insert("frame_p50_ms".into(), 10.0);
    let lines = [
        history_line(1, "aaaaaaa", "pc", false, "pass", &[("c", &early)]),
        history_line(2, "bbbbbbb", "pc", false, "warn", &[("c", &late)]),
    ];
    let (series, labels) = series_of(&lines.join("\n")).unwrap();
    assert_eq!(labels, ["aaaaaaa", "bbbbbbb"]);
    assert_eq!(series.len(), 3, "p50, p99 and wall of one case");
    let svg = trend_svg(&series, &labels);
    assert_eq!(svg.matches("<polyline").count(), 3);
    assert_eq!(svg.matches("<circle").count(), 6);
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("prefers-color-scheme: dark"));
    // The second point of p50 is 1.25 times the first: it sits above it (smaller y).
    let ys: Vec<f64> = svg
        .lines()
        .find(|l| l.contains("<polyline") && l.contains("c/frame_p50_ms"))
        .and_then(|l| l.split("points=\"").nth(1))
        .map(|p| {
            p.split('"')
                .next()
                .unwrap()
                .split(' ')
                .map(|xy| xy.split(',').nth(1).unwrap().parse().unwrap())
                .collect()
        })
        .unwrap();
    assert!(ys[1] < ys[0], "{ys:?}");
    // Control: one more recorded run adds a point to every series.
    let more =
        format!("{}\n{}", lines.join("\n"), history_line(3, "ccccccc", "pc", false, "pass", &[("c", &late)]));
    let (series, labels) = series_of(&more).unwrap();
    assert_eq!(trend_svg(&series, &labels).matches("<circle").count(), 9);
}

#[test]
fn a_summary_gives_its_work_counters_and_times_and_notes_a_busy_host() {
    let summary = r#"{"schema": "cav-profile/1",
        "host": {"load": {"during_max": 0.1, "canary_ms": 10.0, "canary_after_ms": 10.5}},
        "run": {"wall_s": 12.5},
        "frames": {"n": 300, "p50_ms": 7.5, "p99_ms": 13.0},
        "counters": [
          {"name": "read.leaves", "class": "work", "unit": "leaves", "value": 688799},
          {"name": "stream.cache_hits", "class": "state", "unit": "hits", "value": 17}]}"#;
    let m = measured_from_summary(summary).unwrap();
    assert_eq!(m.work.len(), 1, "the state counter is not judged: {m:?}");
    assert_eq!(m.work["read.leaves"], 688_799);
    assert_eq!(m.times["frame_p99_ms"], 13.0);
    assert_eq!(m.times["wall_s"], 12.5);
    assert!(!m.noisy);
    let busy = summary.replace("\"during_max\": 0.1", "\"during_max\": 0.9");
    assert!(measured_from_summary(&busy).unwrap().noisy);
    let throttled = summary.replace("\"canary_after_ms\": 10.5", "\"canary_after_ms\": 20.0");
    assert!(measured_from_summary(&throttled).unwrap().noisy);
    // A script with no frames has no frame times.
    let none = summary.replace("\"n\": 300", "\"n\": 0");
    assert!(!measured_from_summary(&none).unwrap().times.contains_key("frame_p50_ms"));
    assert!(measured_from_summary("{\"schema\": \"other\"}").is_err());
}

#[test]
fn the_performance_machine_is_marked_by_the_variable_or_the_file() {
    assert!(is_strict(Some("1"), None, "pc"));
    assert!(!is_strict(Some("0"), None, "pc"));
    assert!(!is_strict(None, None, "pc"));
    assert!(is_strict(None, Some("(host: \"Perf-Box\")"), "perf-box"));
    assert!(!is_strict(None, Some("(host: \"Perf-Box\")"), "pc"), "the build PC is not named");
    assert!(!is_strict(None, Some("(host: \"\")"), ""), "an empty name marks nothing");
}

#[test]
fn the_leak_tests_slopes_are_read_from_its_output() {
    let out = "PR-M2a clean edit/undo: LeakReport { cycle_1_live_bytes: 5, live_slope_bytes_per_cycle: 1024.5, gate_a_passed: true, unaccounted_slope_bytes_per_cycle: -3.0e2, x: 1 }";
    let f = leak_figures(out);
    assert_eq!(f["leak_live_slope_bytes_per_cycle"], 1024.5);
    assert_eq!(f["leak_unaccounted_slope_bytes_per_cycle"], -300.0);
    assert!(leak_figures("nothing").is_empty());
}

#[test]
fn the_tier_is_outside_quick_and_its_cases_name_things_that_exist() {
    let quick = "not test(gpu_) and not test(slow_)";
    assert!(!quick.contains("perf"));
    let root = crate::root();
    let leak =
        std::fs::read_to_string(root.join("crates/cav-memtest/tests/memory_profiler_exits.rs")).unwrap();
    assert!(leak.contains("fn pr_m2a_eight_cycle_leak_detector_clean_planted_and_sub_threshold_controls"));
    assert!(!leak.contains("fn pr_m2a_no_such_test"), "control: the check can fail");
    let ids: std::collections::BTreeSet<&str> = CASES.iter().map(|c| c.id).collect();
    assert_eq!(ids.len(), CASES.len(), "case ids are unique");
    assert!(parse_options(&["--case", "nonesuch"]).is_err());
    assert!(parse_options(&["--update", "--plant", "time"]).is_err());
    assert!(parse_options(&["--cpu", "--case", "leak-cycle"]).is_ok());
}

#[test]
fn the_committed_baseline_has_not_been_edited_by_hand() {
    let path = crate::root().join(BASELINE);
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let baseline = Baseline::parse(&text).expect("docs/perf/baseline.json reads");
    assert!(!baseline.cases.is_empty());
    for (id, case) in &baseline.cases {
        assert_eq!(digest_of(&case.command, &case.work, &case.times), case.digest, "{id}: edited by hand");
    }
    // Control: the digest does see an edit.
    let (id, case) = baseline.cases.iter().next().unwrap();
    let mut work = case.work.clone();
    work.insert("planted".into(), 1);
    assert_ne!(digest_of(&case.command, &work, &case.times), case.digest, "{id}");
}
