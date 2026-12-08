//! The table, its handlers and its caps. Each property has a control that fails when it breaks.

use super::*;
use crate::{Command, Request, ViewCommand};

/// Why `row` has no handler on `engine`'s console, or None when its line does what its kind says.
fn missing_handler(engine: &Engine, row: &Row) -> Option<String> {
    let parsed = match engine.parse(&row.line) {
        Ok(request) => request,
        Err(why) => return Some(format!("{}: `{}` does not parse: {why}", row.id, row.line)),
    };
    let right = match (&row.kind, &parsed) {
        (Kind::View(_), Request::Do(Command::View(ViewCommand::Overlay { .. }))) => true,
        (Kind::Counters(_), Request::Debug(DebugRequest::Dump { id, .. })) => *id == row.id,
        (Kind::Profile(verb), Request::Profile(request)) => {
            let word = match request {
                ProfileRequest::Start { .. } => "start",
                ProfileRequest::Stop { .. } => "stop",
                ProfileRequest::Status { .. } => "status",
                ProfileRequest::Summary { .. } => "summary",
                ProfileRequest::Span { .. } => "span",
                ProfileRequest::Diff { .. } => "diff",
            };
            word == verb.word()
        }
        _ => false,
    };
    (!right).then(|| {
        format!(
            "{}: `{}` parses to {parsed:?}, which is not what a {} row does",
            row.id,
            row.line,
            row.kind.word()
        )
    })
}

#[test]
fn the_table_loads_with_unique_prefixed_ids() {
    let table = rows();
    assert!(table.len() >= 14, "{} rows", table.len());
    let mut ids: Vec<&str> = table.iter().map(|r| r.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), table.len(), "an id is used twice");
    for r in table {
        let prefix = match r.kind {
            Kind::View(_) => "overlay.",
            Kind::Counters(_) => "counters.",
            Kind::Profile(_) => "profile.",
        };
        assert!(r.id.starts_with(prefix), "{} is a {} row", r.id, r.kind.word());
        assert!(!r.label.is_empty() && !r.about.is_empty(), "{} says nothing", r.id);
    }
    // The task's own list is all there.
    for id in [
        "overlay.lod_cut",
        "overlay.leaf_bounds",
        "overlay.octree_depth",
        "overlay.bands",
        "overlay.cache",
        "counters.cache",
        "counters.stream",
        "counters.read",
    ] {
        assert!(row(id).is_ok(), "{id}");
    }
}

#[test]
fn every_row_has_a_console_handler() {
    let engine = Engine::new();
    let bad: Vec<String> = rows().iter().filter_map(|r| missing_handler(&engine, r)).collect();
    assert!(bad.is_empty(), "{bad:#?}");

    // Control: a row added to the table with no handler is found, whichever way it lacks one.
    let planted = |id: &str, kind: Kind, line: &str| Row {
        id: id.into(),
        label: "x".into(),
        about: "x".into(),
        kind,
        line: line.into(),
    };
    let no_such_id =
        planted("overlay.nothing", Kind::View(ViewField::Leaves), "debug show overlay.nothing on");
    assert!(missing_handler(&engine, &no_such_id).unwrap().contains("not a debug row"));
    let wrong_line = planted("overlay.leaf_bounds", Kind::View(ViewField::Leaves), "debug list");
    assert!(missing_handler(&engine, &wrong_line).is_some(), "a view row whose line is not a view command");
    let no_verb = planted("profile.flame", Kind::Profile(ProfileVerb::Start), "profile flame");
    assert!(missing_handler(&engine, &no_verb).unwrap().contains("not a profile command"));
    // And a kind the code does not know does not load at all.
    let unknown_kind = TABLE_RON.replace("kind: Profile(Diff)", "kind: Profile(Flame)");
    assert_ne!(unknown_kind, TABLE_RON);
    assert!(ron::from_str::<Table>(&unknown_kind).is_err());
}

#[test]
fn a_view_switches_its_own_field_and_no_other() {
    let engine = Engine::new();
    let busy =
        Overlay { leaves: true, cut: Some(3), bands: true, world: WorldOverlay::Tower, ..Overlay::default() };
    for r in rows() {
        let Kind::View(field) = &r.kind else { continue };
        let on = field.set(busy, true);
        assert!(field.is_on(&on), "{} on", r.id);
        let off = field.set(on, false);
        assert!(!field.is_on(&off), "{} off", r.id);
        assert_eq!(on.cut, Some(3), "{}: the cut is untouched", r.id);
        // Off from the busy state leaves the other fields as they were.
        let from_busy = field.set(busy, false);
        assert_eq!(from_busy.cut, busy.cut, "{}", r.id);
        // And the console line is that same change.
        let Ok(Request::Do(Command::View(ViewCommand::Overlay { overlay, .. }))) = engine.parse(&r.line)
        else {
            panic!("{}", r.id)
        };
        assert!(field.is_on(&overlay), "{}: the line switches it on", r.id);
    }
    // Control: `off` for the cut when the pane shows another world overlay does not clear it.
    let tower = Overlay { world: WorldOverlay::Tower, ..Overlay::default() };
    assert_eq!(ViewField::WorldLevel.set(tower, false).world, WorldOverlay::Tower);
    // And two views that share the one field replace each other, never both.
    let level = ViewField::WorldLevel.set(Overlay::default(), true);
    let octree = ViewField::WorldOctree.set(level, true);
    assert!(ViewField::WorldOctree.is_on(&octree) && !ViewField::WorldLevel.is_on(&octree));
}

#[test]
fn debug_show_changes_a_pane_and_reports_it() {
    let mut engine = Engine::new();
    assert_eq!(engine.run_line("debug show overlay.bands").unwrap(), "overlay.bands is off in pane 1");
    engine.run_line("debug show overlay.bands on").unwrap();
    assert!(engine.view(0).overlay.bands);
    assert_eq!(engine.run_line("debug show overlay.bands").unwrap(), "overlay.bands is on in pane 1");
    engine.run_line("debug show overlay.bands off").unwrap();
    assert!(!engine.view(0).overlay.bands);
    // A counter set is not a view, and says what it is.
    let why = engine.run_line("debug show counters.read on").unwrap_err();
    assert!(why.contains("is a counters, not a view") && why.contains("debug dump counters.read"), "{why}");
    let why = engine.run_line("debug dump overlay.bands").unwrap_err();
    assert!(why.contains("not a counter set"), "{why}");
    let why = engine.run_line("debug show overlay.bandz on").unwrap_err();
    assert!(why.contains("overlay.bands"), "the nearest ids are named: {why}");
}

#[test]
fn a_cap_is_stated_and_never_silent() {
    let counters: Vec<Value> =
        (0..400).map(|n| json!({"name": format!("read.counter_{n}"), "value": n})).collect();
    let whole = json!({"schema": SCHEMA, "counters": counters});
    // Room enough: nothing dropped, the cap stated, `truncated` null.
    let big = cap_json(whole.clone(), 1 << 20, &["counters"]);
    let parsed: Value = serde_json::from_str(&big).unwrap();
    assert_eq!(parsed["cap_bytes"], 1 << 20);
    assert!(parsed["truncated"].is_null());
    assert_eq!(parsed["counters"].as_array().unwrap().len(), 400);
    // Over the cap: within it, valid JSON, and it says what went.
    let small = cap_json(whole.clone(), 2000, &["counters"]);
    assert!(small.len() <= 2000, "{} bytes", small.len());
    let parsed: Value = serde_json::from_str(&small).unwrap();
    let kept = parsed["counters"].as_array().unwrap().len();
    assert!(kept > 0 && kept < 400);
    assert_eq!(parsed["truncated"]["dropped"]["counters"], 400 - kept);
    // Control (PR-I3): a limit of 10 bytes cannot be met, and says so, never silently.
    let ten = cap_json(whole, 10, &["counters"]);
    let parsed: Value = serde_json::from_str(&ten).unwrap();
    assert_eq!(parsed["truncated"]["cap_bytes"], 10);
    assert!(parsed["truncated"]["note"].as_str().unwrap().contains("below the smallest answer"));
    assert_eq!(parsed["counters"].as_array().unwrap().len(), 0, "everything droppable was dropped");
}

#[test]
fn text_is_capped_in_lines_and_in_bytes_with_a_marker() {
    let text: String = (0..30).map(|n| format!("line {n}\n")).collect();
    let capped = cap_text(&text, 10, 1 << 20);
    assert_eq!(capped.lines().count(), 10);
    assert!(
        capped.lines().last().unwrap().starts_with("… truncated: 9 of 30 lines shown (cap 10 lines)"),
        "{capped}"
    );
    assert_eq!(cap_text("a\nb", 10, 100), "a\nb", "a short text is returned as it is");
    // Control: a 10-byte cap cuts and says so.
    let cut = cap_text(&text, 100, 10);
    assert!(cut.starts_with("line 0\nlin") && cut.contains("… truncated at 10 bytes of 230"), "{cut}");
    // A cut in the middle of a character does not split it.
    assert!(cap_text("ααααα", 10, 3).starts_with('α'));
}

fn many(n: u64) -> Reading {
    Reading {
        profiler: "spans".into(),
        interval_s: 2.0,
        counters: (0..n)
            .map(|i| CounterReading {
                name: format!("stream.cache_x{i}"),
                class: "state".into(),
                value: i,
                delta: i / 2,
            })
            .chain([
                CounterReading {
                    name: "stream.cache_hits".into(),
                    class: "state".into(),
                    value: 90,
                    delta: 40,
                },
                CounterReading {
                    name: "stream.cache_misses".into(),
                    class: "state".into(),
                    value: 10,
                    delta: 0,
                },
                CounterReading {
                    name: "store.bytes_read".into(),
                    class: "state".into(),
                    value: 4096,
                    delta: 1000,
                },
            ])
            .collect(),
        gauges: vec![GaugeReading {
            name: "gauge.store_bytes".into(),
            last: 1.0,
            p50: 1.0,
            p99: 2.0,
            max: 3.0,
        }],
    }
}

#[test]
fn a_counter_set_answers_in_ten_lines_and_in_capped_json() {
    let r = row("counters.cache").unwrap();
    let Kind::Counters(set) = &r.kind else { panic!() };
    let text = dump(r, set, &many(50), false, MAX_JSON_BYTES);
    assert!(text.lines().count() <= MAX_TEXT_LINES, "{text}");
    assert!(text.lines().next().unwrap().starts_with("cav-debug/1 counters.cache profiler=spans"), "{text}");
    if cfg!(feature = "prof") {
        assert!(text.contains("cache hit share: 0.9000 share"), "a hit share of 90 / 100: {text}");
        assert!(text.contains("region bytes read per s: 500.0000 per second"), "1000 bytes over 2 s: {text}");
    } else {
        // Without the profiler the table holds no counter name, so the set has no rates (`PR-P3`).
        assert!(set.rates.is_empty(), "{:?}", set.rates);
    }
    assert!(text.contains("… truncated"), "fifty counters do not fit ten lines: {text}");
    // The gauges are what a set is for: the line cap cuts counters, not them. (Mutant: the gauge
    // loop after the counter loop drops this line.)
    assert!(text.contains("gauge.store_bytes last 1"), "{text}");
    let json = dump(r, set, &many(500), true, 3000);
    assert!(json.len() <= 3000, "{} bytes", json.len());
    let parsed: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["schema"], SCHEMA);
    assert_eq!(parsed["id"], "counters.cache");
    assert_eq!(parsed["cap_bytes"], 3000);
    assert!(parsed["truncated"]["dropped"]["counters"].as_u64().unwrap() > 0);
    // A caller cannot ask for more than the cap of the interface.
    let wide = dump(r, set, &many(2000), true, 10_000_000);
    assert!(wide.len() <= MAX_JSON_BYTES, "{} bytes", wide.len());
    // Control: with a share of nothing the rate is n/a, not 0 or NaN.
    let empty = Reading { profiler: "off".into(), ..Reading::default() };
    let text = dump(r, set, &empty, false, MAX_JSON_BYTES);
    assert!(text.contains("the profiler is off"), "{text}");
    assert_eq!(text.contains("cache hit share: n/a"), cfg!(feature = "prof"), "{text}");
}

#[test]
fn without_a_host_the_profiler_says_so() {
    let mut engine = Engine::new();
    assert!(engine.run_line("profile status").unwrap().contains("unattached"));
    let json: Value = serde_json::from_str(&engine.run_line("profile status --json").unwrap()).unwrap();
    assert_eq!(json["profiler"], "unattached");
    assert!(engine.run_line("profile start").unwrap_err().contains("no profiler is attached"));
    let text = engine.run_line("debug dump counters.read").unwrap();
    assert!(text.contains("no profiler attached"), "{text}");
    // The engine's own answers need no host.
    let list = engine.run_line("debug list").unwrap();
    assert!(list.lines().count() <= MAX_TEXT_LINES && list.contains("counters.stream"), "{list}");
    let json: Value = serde_json::from_str(&engine.run_line("debug list --json").unwrap()).unwrap();
    assert_eq!(json["rows"].as_array().unwrap().len(), rows().len());
}

#[test]
fn profile_lines_parse_to_their_requests() {
    let engine = Engine::new();
    let p = |line: &str| match engine.parse(line) {
        Ok(Request::Profile(request)) => request,
        other => panic!("{line}: {other:?}"),
    };
    assert_eq!(
        p("profile start"),
        ProfileRequest::Start { level: Level::Spans, frames: None, seconds: None }
    );
    assert_eq!(
        p("profile start detail frames 30 seconds 2.5"),
        ProfileRequest::Start { level: Level::Detail, frames: Some(30), seconds: Some(2.5) }
    );
    assert_eq!(p("profile stop save out.json"), ProfileRequest::Stop { save: Some("out.json".into()) });
    assert_eq!(
        p("profile summary top 3 --json --limit 900"),
        ProfileRequest::Summary { json: true, top: Some(3), limit: Some(900) }
    );
    assert_eq!(
        p("profile span read.tower frame 7 --json"),
        ProfileRequest::Span { name: "read.tower".into(), frame: Some(7), json: true, limit: None }
    );
    assert_eq!(
        p("profile diff a.json b.json"),
        ProfileRequest::Diff { a: "a.json".into(), b: "b.json".into(), json: false, limit: None }
    );
    for bad in [
        "profile",
        "profile flame",
        "profile start loudly",
        "profile start frames x",
        "profile start seconds -1",
        "profile span",
        "profile diff a.json",
        "profile stop now",
        "debug dump counters.read --limit x",
    ] {
        assert!(engine.parse(bad).is_err(), "`{bad}` should not parse");
    }
}

#[test]
fn a_pane_that_does_not_exist_is_refused_not_indexed() {
    let mut engine = Engine::new();
    let past = crate::MAX_PANES + 1;
    // Mutant: removing `check_pane` from either arm makes these panic (index out of bounds).
    for line in [
        format!("debug show overlay.bands @{past}"),
        format!("debug show overlay.bands on @{past}"),
        "debug show overlay.bands off @99".to_owned(),
    ] {
        let why = engine.run_line(&line).unwrap_err();
        assert!(why.contains("does not exist; panes are 1..="), "`{line}`: {why}");
    }
    // Control: the last real pane answers.
    let line = format!("debug show overlay.bands on @{}", crate::MAX_PANES);
    assert!(engine.run_line(&line).is_ok(), "{line}");
}

/// Every profiler name the counter sets use, as `ui/debug_counters.ron` spells them.
fn counter_set_names() -> Vec<String> {
    let sets: Vec<(String, CounterSet)> = ron::from_str(include_str!("../../ui/debug_counters.ron")).unwrap();
    let mut names = Vec::new();
    for (_, set) in sets {
        names.extend(set.counters);
        names.extend(set.gauges);
        for rate in set.rates {
            match rate {
                Rate::Share(_, a, b) => names.extend([a, b]),
                Rate::PerSecond(_, a) => names.push(a),
            }
        }
    }
    names
}

#[test]
fn the_plain_table_names_no_profiler_counter() {
    // `PR-P3`: a build without the profiler holds none of the profiler's names, and the plain table
    // is in every build. The control: the names are many, and the profiler's own file holds them.
    let names = counter_set_names();
    assert!(names.len() >= 10, "the control arm needs the names to look for: {names:?}");
    let counters_file = include_str!("../../ui/debug_counters.ron");
    for name in &names {
        assert!(counters_file.contains(name.as_str()), "control: `{name}` is in the counters file");
        assert!(
            !TABLE_RON.contains(name.as_str()),
            "`{name}` is in ui/debug.ron, so in a build without the profiler"
        );
    }
}

#[test]
fn a_counter_set_is_empty_exactly_when_the_profiler_is_compiled_out() {
    for r in rows() {
        let Kind::Counters(set) = &r.kind else { continue };
        let empty = set.counters.is_empty() && set.gauges.is_empty() && set.rates.is_empty();
        assert_eq!(empty, !cfg!(feature = "prof"), "{}: {set:?}", r.id);
    }
}

#[cfg(feature = "prof")]
#[test]
fn the_counter_sets_fill_their_rows_and_a_wrong_file_is_refused() {
    let plain: Table = ron::from_str(TABLE_RON).unwrap();
    let filled = fill_counters(plain.rows.clone(), COUNTERS_RON).unwrap();
    assert!(filled.iter().any(|r| matches!(&r.kind, Kind::Counters(s) if !s.rates.is_empty())));
    // Controls: a set given twice, and one for a row that is no counter set, are errors, not a
    // silent overwrite.
    let twice = r#"[("counters.read", (counters: ["a."])), ("counters.read", (counters: ["b."]))]"#;
    assert!(fill_counters(plain.rows.clone(), twice).unwrap_err().contains("twice"));
    let stray = r#"[("overlay.bands", (counters: ["a."]))]"#;
    assert!(fill_counters(plain.rows, stray).unwrap_err().contains("no counter set"));
}
