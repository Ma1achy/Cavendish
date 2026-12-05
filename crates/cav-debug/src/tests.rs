//! The host against the real profiler. The profiler and the recording are process-wide, so each
//! test holds [`TEST_LOCK`] and leaves both off.

use cav_engine::Engine;
use serde_json::Value;

use crate::{TEST_LOCK, frame, install};

/// A fresh engine with the host installed, and the lock held until the test ends.
fn session() -> (Engine, std::sync::MutexGuard<'static, ()>) {
    let guard = TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // A recording left over by another test does not belong to this one.
    let _ = crate::stop(None);
    cav_prof::set_state(cav_prof::State::Off);
    cav_prof::reset();
    crate::rec().kept = None;
    let mut engine = Engine::new();
    install(&mut engine);
    (engine, guard)
}

fn json(engine: &mut Engine, line: &str) -> Value {
    let text = engine.run_line(line).unwrap_or_else(|e| panic!("`{line}`: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("`{line}` is not JSON ({e}): {text}"))
}

/// The structure a `cav-profile/1` summary has, checked as a schema would (the JSON Schema file
/// is TASK-S25-37's): every required key, its type, and a number for each of a span's fields.
fn is_a_profile_summary(v: &Value) -> Result<(), String> {
    if v["schema"] != "cav-profile/1" {
        return Err(format!("schema is {}", v["schema"]));
    }
    for key in ["build", "host", "run", "frames", "verdict"] {
        if !v[key].is_object() {
            return Err(format!("`{key}` is not an object"));
        }
    }
    for key in ["spans", "counters", "gauges", "hotspots"] {
        if !v[key].is_array() {
            return Err(format!("`{key}` is not an array"));
        }
    }
    for f in ["n", "p50_ms", "p90_ms", "p99_ms", "max_ms", "budget_ms"] {
        if !v["frames"][f].is_number() {
            return Err(format!("frames.{f} is not a number"));
        }
    }
    for s in v["spans"].as_array().into_iter().flatten() {
        for f in ["count", "total_ns", "self_ns", "p50_ns", "p99_ns", "max_ns", "line"] {
            if !s[f].is_u64() {
                return Err(format!("span {}: {f} is not a count", s["name"]));
            }
        }
        if !s["name"].is_string() || !s["file"].is_string() {
            return Err("a span has no name or file".into());
        }
    }
    Ok(())
}

#[test]
fn a_counter_set_reads_its_own_counters_and_the_change_since() {
    let (mut engine, _lock) = session();
    cav_prof::set_state(cav_prof::State::Counters);
    cav_prof::count!(work, "read.leaves_read", 7);
    cav_prof::count!(work, "stream.made", 3);
    let first = json(&mut engine, "debug dump counters.read --json");
    assert_eq!(first["schema"], "cav-debug/1");
    assert_eq!(first["profiler"], "counters");
    let names: Vec<&str> =
        first["counters"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"read.leaves_read"), "{names:?}");
    assert!(!names.contains(&"stream.made"), "the read set holds the read's counters only: {names:?}");
    cav_prof::count!(work, "read.leaves_read", 5);
    let second = json(&mut engine, "debug dump counters.read --json");
    let leaf = second["counters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "read.leaves_read")
        .unwrap()
        .clone();
    assert_eq!((leaf["value"].as_u64(), leaf["delta"].as_u64()), (Some(12), Some(5)), "{leaf}");
    // The stream set has the other one.
    let stream = json(&mut engine, "debug dump counters.stream --json");
    assert!(stream["counters"].as_array().unwrap().iter().any(|c| c["name"] == "stream.made"));
    // The text form fits ten lines.
    let text = engine.run_line("debug dump counters.read").unwrap();
    assert!(text.lines().count() <= 10 && text.contains("read.leaves_read 12 (work, +0)"), "{text}");
    cav_prof::set_state(cav_prof::State::Off);
    // With the profiler off the set says so and shows no number it does not have.
    let off = engine.run_line("debug dump counters.cache").unwrap();
    assert!(off.contains("profiler=off"), "{off}");
}

#[test]
fn a_recording_counts_the_frames_driven_and_its_summary_is_valid() {
    let (mut engine, _lock) = session();
    assert!(engine.run_line("profile status").unwrap().contains("not recording"));
    assert!(engine.run_line("profile summary").unwrap_err().contains("no recording is kept"));
    engine.run_line("profile start spans").unwrap();
    assert!(engine.run_line("profile start").unwrap_err().contains("a recording is running"));
    assert!(engine.run_line("profile summary").unwrap_err().contains("`profile stop` first"));
    for _ in 0..3 {
        frame(|| engine.run_script("stats; get duration").unwrap());
    }
    let said = engine.run_line("profile stop").unwrap();
    assert!(said.contains("stopped after 3 frame(s)"), "{said}");
    let summary = json(&mut engine, "profile summary --json");
    assert_eq!(is_a_profile_summary(&summary), Ok(()), "{summary}");
    assert_eq!(summary["frames"]["n"], 3, "the frames driven");
    assert_eq!(summary["frames"]["driven"], 3);
    assert!(
        summary["spans"].as_array().unwrap().iter().any(|s| s["name"] == "console.script"),
        "the console's script span is in it"
    );
    // The text form is a view of the same JSON, within its 40 lines.
    let text = engine.run_line("profile summary").unwrap();
    assert!(text.lines().count() <= 40, "{text}");
    assert!(text.starts_with("PROFILE ok frames=3 "), "{text}");
    assert_eq!(text.lines().next().unwrap(), summary["verdict"]["text"].as_str().unwrap());
    assert!(engine.run_line("profile status").unwrap().contains("kept (3 frame(s))"));
    // A second stop is not an error, and a start again drops what was kept.
    assert!(engine.run_line("profile stop").unwrap().contains("already stopped"));
    engine.run_line("profile start counters").unwrap();
    assert!(engine.run_line("profile summary").is_err());
    engine.run_line("profile stop").unwrap();
    // Control (PR-I2): stopping before driving anything gives no frames.
    let empty = json(&mut engine, "profile summary --json");
    assert_eq!(empty["frames"]["n"], 0, "nothing was driven");
    assert_eq!(is_a_profile_summary(&empty), Ok(()));
    // Control: a summary missing a part is not valid, so the check above can fail.
    let mut broken = summary.clone();
    broken["frames"].as_object_mut().unwrap().remove("p99_ms");
    assert!(is_a_profile_summary(&broken).is_err());
    let mut renamed = summary;
    renamed["schema"] = "cav-profile/2".into();
    assert!(is_a_profile_summary(&renamed).is_err());
}

#[test]
fn a_frames_limit_stops_the_recording_by_itself() {
    let (mut engine, _lock) = session();
    engine.run_line("profile start counters frames 2").unwrap();
    for _ in 0..5 {
        frame(|| engine.run_line("stats").unwrap());
    }
    assert!(engine.run_line("profile status").unwrap().contains("not recording"));
    let summary = json(&mut engine, "profile summary --json");
    assert_eq!(summary["frames"]["n"], 2, "the third frame found nothing recording");
    // Control: with no limit the same five frames are all counted.
    engine.run_line("profile start counters").unwrap();
    for _ in 0..5 {
        frame(|| engine.run_line("stats").unwrap());
    }
    engine.run_line("profile stop").unwrap();
    assert_eq!(json(&mut engine, "profile summary --json")["frames"]["n"], 5);
}

#[test]
fn a_span_tree_has_its_children_self_times_and_a_stated_cap() {
    let (mut engine, _lock) = session();
    engine.run_line("profile start detail").unwrap();
    frame(|| {
        cav_prof::span!(L1, "demo.outer");
        for i in 0..2u32 {
            cav_prof::span!(L2, "demo.inner", i);
            std::hint::black_box((0..2000).sum::<u32>());
        }
    });
    engine.run_line("profile stop").unwrap();
    let tree = json(&mut engine, "profile span demo.outer --json");
    assert_eq!((tree["nodes_total"].as_u64(), tree["nodes_shown"].as_u64()), (Some(3), Some(3)), "{tree}");
    assert_eq!(tree["cut_at_node_cap"], false);
    assert_eq!(tree["frame"], 0);
    let nodes = tree["children_flat"].as_array().unwrap();
    assert_eq!((nodes[0]["name"].as_str(), nodes[0]["depth"].as_u64()), (Some("demo.outer"), Some(0)));
    assert_eq!((nodes[1]["name"].as_str(), nodes[1]["depth"].as_u64()), (Some("demo.inner"), Some(1)));
    let children: u64 = nodes[1..].iter().map(|n| n["duration_ns"].as_u64().unwrap()).sum();
    assert_eq!(nodes[0]["self_ns"].as_u64().unwrap(), nodes[0]["duration_ns"].as_u64().unwrap() - children);
    assert!(
        nodes[1]["file"].as_str().unwrap().ends_with("tests.rs") && nodes[1]["line"].as_u64().unwrap() > 0
    );
    let text = engine.run_line("profile span demo.outer").unwrap();
    assert!(text.starts_with("demo.outer in frame 0") && text.contains("  demo.inner"), "{text}");
    // A name the recording does not have is refused with the names of its group.
    let why = engine.run_line("profile span demo.outre").unwrap_err();
    assert!(why.contains("not a span of this recording") && why.contains("demo.inner"), "{why}");
    let why = engine.run_line("profile span demo.outer frame 99").unwrap_err();
    assert!(why.contains("frame 99 is not in the ring"), "{why}");

    // The cap: 300 children come back as 200 nodes, and the answer says it was cut.
    engine.run_line("profile start detail").unwrap();
    frame(|| {
        cav_prof::span!(L1, "demo.wide");
        for _ in 0..300 {
            cav_prof::span!(L2, "demo.leaf");
        }
    });
    engine.run_line("profile stop").unwrap();
    let wide = json(&mut engine, "profile span demo.wide --json --limit 1000000");
    assert_eq!(wide["nodes_total"], 301);
    assert_eq!(wide["nodes_shown"], 200);
    assert_eq!(wide["cut_at_node_cap"], true);
    let text = engine.run_line("profile span demo.wide").unwrap();
    assert!(text.lines().count() <= 40 && text.contains("… truncated"), "{}", text.lines().count());
    assert!(text.contains("200 of 301 nodes (cut at the 200-node cap)"), "{text}");
    // A byte limit of 10 is stated, never silent (PR-I3's control).
    let tiny = json(&mut engine, "profile span demo.wide --json --limit 10");
    assert_eq!(tiny["cap_bytes"], 10);
    assert!(tiny["truncated"].is_object(), "{tiny}");
}

#[test]
fn a_summary_over_its_cap_says_what_it_dropped() {
    let (mut engine, _lock) = session();
    engine.run_line("profile start counters").unwrap();
    cav_prof::count!(work, "demo.a", 1);
    cav_prof::count!(work, "demo.b", 1);
    cav_prof::count!(work, "demo.c", 1);
    cav_prof::count!(work, "demo.d", 1);
    cav_prof::count!(work, "demo.e", 1);
    cav_prof::count!(work, "demo.f", 1);
    cav_prof::count!(work, "demo.g", 1);
    cav_prof::count!(work, "demo.h", 1);
    engine.run_line("profile stop").unwrap();
    // At the interface's own cap everything fits and the cap is stated.
    let whole = json(&mut engine, "profile summary --json");
    assert_eq!(whole["counters"].as_array().unwrap().len(), 8);
    assert_eq!(whole["cap_bytes"], 16 * 1024);
    assert!(whole["truncated"].is_null());
    // Asked to fit a little under its own size, it drops counters and says how many.
    let limit = engine.run_line("profile summary --json").unwrap().len() - 150;
    let capped = engine.run_line(&format!("profile summary --json --limit {limit}")).unwrap();
    assert!(capped.len() <= limit, "{} bytes over a cap of {limit}", capped.len());
    let capped: Value = serde_json::from_str(&capped).unwrap();
    let dropped = capped["truncated"]["dropped"]["counters"].as_u64().unwrap();
    assert!(dropped > 0 && capped["counters"].as_array().unwrap().len() as u64 + dropped == 8, "{capped}");
    // A cap cannot be raised past the interface's.
    let raised = json(&mut engine, "profile summary --json --limit 99999999");
    assert_eq!(raised["cap_bytes"], 16 * 1024);
    // Control (PR-I3): 10 bytes cannot be met; the answer says so and stays a summary.
    let small = json(&mut engine, "profile summary --json --limit 10");
    assert_eq!(small["cap_bytes"], 10);
    assert!(small["truncated"]["note"].is_string());
    assert_eq!(small["schema"], "cav-profile/1");
}

#[test]
fn a_diff_is_exact_about_work_and_makes_no_claim_about_one_run_s_time() {
    let summary = |leaves: u64, self_ns: u64| {
        serde_json::json!({
            "schema": "cav-profile/1",
            "counters": [{"name": "read.leaves_read", "class": "work", "value": leaves},
                         {"name": "stream.made", "class": "state", "value": 5}],
            "spans": [{"name": "read.tower", "self_ns": self_ns}],
        })
    };
    let rose = crate::diff::compare(&summary(100, 1000), &summary(101, 1000));
    assert_eq!(rose["verdict"], "work-rose", "a rise of one is a rise");
    assert_eq!(rose["work"][0]["delta"], 1);
    let fell = crate::diff::compare(&summary(100, 1000), &summary(99, 1000));
    assert_eq!(fell["verdict"], "work-fell");
    // Control: the same work with a slower span is not a change of work, however large.
    let slower = crate::diff::compare(&summary(100, 1000), &summary(100, 2000));
    assert_eq!(slower["verdict"], "work-unchanged");
    assert_eq!(slower["spans"][0]["change_pct"], 100.0);
    assert!(slower["note"].as_str().unwrap().contains("no interval"));
    // A state counter that moved is not work.
    let mut state = summary(100, 1000);
    state["counters"][1]["value"] = 9.into();
    assert_eq!(crate::diff::compare(&summary(100, 1000), &state)["verdict"], "work-unchanged");

    // Through files, as `profile diff` reads them; a file that is no summary is refused.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/cav-debug-diff");
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b, c) = (dir.join("a.json"), dir.join("b.json"), dir.join("c.json"));
    std::fs::write(&a, summary(100, 1000).to_string()).unwrap();
    std::fs::write(&b, summary(104, 1000).to_string()).unwrap();
    std::fs::write(&c, r#"{"schema": "something-else"}"#).unwrap();
    let (a, b, c) = (a.to_str().unwrap(), b.to_str().unwrap(), c.to_str().unwrap());
    let text = crate::diff::files(a, b, false, None).unwrap();
    assert!(
        text.starts_with("DIFF work-rose: 1 work counter(s) rose")
            && text.contains("read.leaves_read 100 -> 104"),
        "{text}"
    );
    assert!(crate::diff::files(a, c, false, None).unwrap_err().contains("not a cav-profile summary"));
    assert!(crate::diff::files(a, "no/such/file.json", false, None).is_err());
}

#[test]
fn stop_can_save_the_summary_to_a_file() {
    let (mut engine, _lock) = session();
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/cav-debug-save.json");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let _ = std::fs::remove_file(&file);
    engine.run_line("profile start counters").unwrap();
    frame(|| cav_prof::count!(work, "read.leaves_read", 3));
    let said = engine.run_line(&format!("profile stop save {}", file.display())).unwrap();
    assert!(said.contains("summary written to"), "{said}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(is_a_profile_summary(&saved), Ok(()));
    assert_eq!(saved["frames"]["n"], 1);
    // And the diff reads it back against itself: nothing moved.
    let path = file.to_str().unwrap();
    assert!(crate::diff::files(path, path, false, None).unwrap().starts_with("DIFF work-unchanged"));
}

#[test]
fn a_diff_reads_only_a_bounded_regular_file() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/cav-debug-bounded");
    std::fs::create_dir_all(&dir).unwrap();
    let big = dir.join("big.json");
    std::fs::write(&big, vec![b' '; crate::MAX_SUMMARY_FILE_BYTES as usize + 1]).unwrap();
    let start = std::time::Instant::now();
    // Mutant: the old length-only guard reads a device without end (metadata().len() is 0).
    for path in [
        dir.to_str().unwrap(),
        big.to_str().unwrap(),
        #[cfg(unix)]
        "/dev/zero",
    ] {
        let why = crate::diff::files(path, path, false, None).unwrap_err();
        assert!(why.contains("not a regular file") || why.contains("over"), "{path}: {why}");
    }
    assert!(start.elapsed().as_secs() < 5, "refused slowly: {:?}", start.elapsed());
    // Control: a file of exactly the limit is read (and then found not to be a summary).
    let edge = dir.join("edge.json");
    std::fs::write(&edge, vec![b' '; crate::MAX_SUMMARY_FILE_BYTES as usize]).unwrap();
    let p = edge.to_str().unwrap();
    assert!(crate::diff::files(p, p, false, None).unwrap_err().contains("not JSON"));
}

#[test]
fn a_recording_started_inside_a_window_frame_does_not_count_that_frame() {
    let (mut engine, _lock) = session();
    // The window brackets its own frames: the frame is open (profiler off, so begin is a no-op),
    // the console line starts the recording, and the frame ends.
    cav_prof::begin_frame();
    engine.run_line("profile start spans").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    cav_prof::end_frame();
    crate::frame_ended();
    // Mutant: without the `partial` skip this is one frame of 0 ms.
    cav_prof::begin_frame();
    std::thread::sleep(std::time::Duration::from_millis(5));
    cav_prof::end_frame();
    crate::frame_ended();
    engine.run_line("profile stop").unwrap();
    let v = json(&mut engine, "profile summary --json");
    assert_eq!(v["frames"]["n"], 1, "{v}");
    assert!(v["frames"]["p50_ms"].as_f64().unwrap() >= 4.0, "{v}");
    // Control: the headless bracket counts every frame it runs (none is partial).
    engine.run_line("profile start spans").unwrap();
    frame(|| ());
    frame(|| ());
    engine.run_line("profile stop").unwrap();
    assert_eq!(json(&mut engine, "profile summary --json")["frames"]["n"], 2);
}

#[test]
fn a_root_the_ring_dropped_says_so() {
    let (mut engine, _lock) = session();
    engine.run_line("profile start detail").unwrap();
    frame(|| {
        cav_prof::span!(L1, "demo.wide");
        for _ in 0..17_000 {
            cav_prof::span!(L2, "demo.leaf");
        }
    });
    engine.run_line("profile stop").unwrap();
    // Mutant: without `dropped_note` the answer is only "ran in no frame of the ring".
    let why = engine.run_line("profile span demo.wide").unwrap_err();
    assert!(why.contains("ring dropped") && why.contains("16384"), "{why}");
    // Control: a frame that fit has no such note.
    engine.run_line("profile start detail").unwrap();
    frame(|| {
        cav_prof::span!(L1, "demo.wide");
        cav_prof::span!(L2, "demo.leaf");
    });
    engine.run_line("profile stop").unwrap();
    assert!(engine.run_line("profile span demo.wide").is_ok());
}
