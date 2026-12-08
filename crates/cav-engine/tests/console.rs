//! Console lines as a client sends them: what one line is, and what its value is.

use cav_engine::{Command, Engine, Subsystem};

#[test]
fn a_quoted_value_with_an_escaped_quote_is_one_statement() {
    // Found by S2's review (finding 15): over MCP's `command`,
    // `set name "a\"; get duration; set name \"b"` ran as three statements and journalled two
    // wrong sets. It is one statement: a name with a quote and a semicolon in it.
    let mut engine = Engine::new();
    let before = engine.journal().len();
    let line = r#"set name "a\"; get duration; set name \"b""#;
    engine.run_script(line).unwrap();
    assert_eq!(engine.spec().name, r#"a"; get duration; set name "b"#);
    assert_eq!(engine.journal().len(), before + 1, "one command, not three");
    let Some(Command::Set { path, value, .. }) = engine.journal().last() else { panic!("a set") };
    assert_eq!((path.as_str(), value.as_str()), ("name", Some(r#"a"; get duration; set name "b"#)));
    // The log shows it as a line that issues the same command again.
    let mut again = Engine::new();
    again.run_script(&cav_engine::describe(engine.journal().last().unwrap(), 0)).unwrap();
    assert_eq!(again.spec().name, engine.spec().name);
    // Control: without the escapes it is three statements, and the journal has two sets.
    let mut plain = Engine::new();
    plain.run_script(r#"set name "a"; get duration; set name "b""#).unwrap();
    assert_eq!((plain.spec().name.as_str(), plain.journal().len()), ("b", before + 2));
}

#[test]
fn text_that_begins_as_json_and_is_not_is_refused() {
    // Finding 16: `set name "open` set the name to `"open`, quote included.
    let mut engine = Engine::new();
    let before = (engine.spec().clone(), engine.journal().len());
    for line in [r#"set name "open"#, "set bodies [1, 2", r#"set room {"size": }"#] {
        let why = engine.run_line(line).unwrap_err();
        assert!(why.contains("is not JSON"), "{line}: {why}");
    }
    assert_eq!((engine.spec().clone(), engine.journal().len()), before, "a refusal changes nothing");
    // Control: a bare word is still text, and a quoted one is the same text.
    engine.run_line("set name mine").unwrap();
    assert_eq!(engine.spec().name, "mine");
    engine.run_line(r#"set name "yours""#).unwrap();
    assert_eq!(engine.spec().name, "yours");
}

#[test]
fn import_adds_a_mesh_body_in_one_step() {
    // S19 I1 and I3: a mesh file dropped on the window (its bytes kept by the engine), imported
    // fitted to 2 m, of lead, placed: one body, one step, which one undo takes out; the journal
    // holds the body, so a replay needs no file. Control: a file that is not a mesh is refused in
    // words and changes nothing; so is a name nothing was dropped under and no file has.
    use cav_core::Vec3;
    use cav_core::voxel::mesh::{box_mesh, to_stl};
    let (v, t) = box_mesh(Vec3::new(-0.5, -0.25, -0.1), Vec3::new(0.5, 0.25, 0.1));
    let mut engine = Engine::new();
    engine.run_line("load void").unwrap();
    engine.keep_dropped("crate.stl", to_stl(&v, &t)).unwrap();
    let depth = engine.depth().0;
    engine.run_line("import crate.stl fit 2 material lead at 1 2 3").unwrap();
    let body = engine.spec().bodies.last().unwrap().clone();
    assert_eq!(body.label, "crate");
    assert_eq!(body.motion.anchor().0, [1.0, 2.0, 3.0]);
    let shape = body.shape.as_ref().unwrap();
    assert!((shape.kind.bounds().unwrap().size().x - 2.0).abs() < 1e-12);
    assert_eq!(shape.material.as_deref(), Some("lead"));
    assert_eq!(engine.depth().0, depth + 1, "one step");
    let replayed = Engine::replay(engine.journal()).unwrap();
    assert_eq!(replayed.spec(), engine.spec(), "a replay needs no file");
    engine.run_line("undo").unwrap();
    assert!(engine.spec().bodies.is_empty());
    engine.keep_dropped("notes.txt", b"not a mesh".to_vec()).unwrap();
    let why = engine.run_line("import notes.txt").unwrap_err();
    assert!(why.contains(".obj or an .stl"), "{why}");
    let why = engine.run_line("import nothing-dropped.stl").unwrap_err();
    assert!(why.contains("not a file dropped on the window"), "{why}");
    let why = engine.run_line("import crate.stl fit -1").unwrap_err();
    assert!(why.contains("not a positive number"), "{why}");
    assert!(engine.spec().bodies.is_empty() && engine.depth().0 == depth, "nothing changed");
}

#[test]
fn a_hidden_body_stays_hidden_when_renamed_and_a_new_scene_shows_all() {
    // S19's review, minor 7: the eye is keyed by the body's name, so a rename moves it with the
    // body (and an undo moves it back), and loading a scene clears it, so a body of the same name
    // in another scene is not hidden. Control: renaming another body leaves it as it was.
    let mut engine = Engine::new();
    engine.run_line("load point").unwrap();
    engine.run_line("mass 1 at 3 3 1").unwrap();
    engine.run_line("hide mass").unwrap();
    assert_eq!(engine.view(0).hidden, ["mass".to_owned()]);
    engine.run_line("set bodies[1].label other").unwrap();
    assert_eq!(engine.view(0).hidden, ["mass".to_owned()], "control: another body renamed");
    engine.run_line("set bodies[0].label renamed").unwrap();
    assert_eq!(engine.view(0).hidden, ["renamed".to_owned()], "the rename keeps it hidden");
    engine.run_line("undo").unwrap();
    assert_eq!(engine.view(0).hidden, ["mass".to_owned()], "and its undo");
    let loads = engine.loads();
    engine.run_line("load point").unwrap();
    assert!(engine.view(0).hidden.is_empty(), "a new scene shows every body");
    assert_eq!(engine.loads(), loads + 1);
}

#[test]
fn a_motion_tree_from_every_surface() {
    // TASK-S6-10, M7. Criterion, written first: a tree set at `bodies[0].motion` from the console
    // and by `Command::Set` (what `cav set` and MCP's `scene_set` send) give the same spec bytes,
    // one step each, taken back by one undo; a field four levels down is set by its path; a
    // sequence whose pieces do not meet is refused naming the joint's path, the gap in metres and
    // the body, and nothing changes; `ls` lists a part's fields with their units.
    let tree = serde_json::json!({ "Sequence": [
        { "until": 10.0, "motion": { "Pass": { "from": [0.0, 0.0, 1.0], "to": [4.0, 0.0, 1.0], "start": 0.0, "speed": 1.0 } } },
        { "until": 20.0, "motion": { "Warp": { "map": { "Rate": { "rate": 1.0, "offset": 0.0 } },
            "motion": { "Sum": [ { "Static": { "position": [4.0, 0.0, 1.0] } },
                                 { "Linear": { "centre": [0.0, 0.0, 0.0], "amplitude": [0.0, 0.0, 0.5], "frequency": 0.05, "phase": 90.0 } } ] } } } }
    ] });
    let mut by_line = Engine::new();
    by_line.run_line("load comb").unwrap();
    let before = by_line.spec().clone();
    let depth = by_line.depth().0;
    by_line.run_line(&format!("set bodies[0].motion {tree}")).unwrap_or_else(|why| panic!("{why}"));
    assert_eq!(by_line.depth().0, depth + 1, "one step");
    let mut by_command = Engine::new();
    by_command.run_line("load comb").unwrap();
    by_command
        .apply(Command::Set { path: "bodies[0].motion".into(), value: tree, continues: false })
        .unwrap();
    assert_eq!(by_command.spec().to_ron(), by_line.spec().to_ron(), "the same spec bytes");
    assert_eq!(Engine::replay(by_line.journal()).unwrap().spec(), by_line.spec());
    // A field four levels down, by its path.
    let deep = "bodies[0].motion.Sequence[1].motion.Warp.motion.Sum[1].Linear.frequency";
    by_line.run_line(&format!("set {deep} 0.1")).unwrap_or_else(|why| panic!("{why}"));
    let listing =
        cav_sim::paths::ls(by_line.spec(), "bodies[0].motion.Sequence[1].motion.Warp.motion.Sum[1].Linear")
            .unwrap();
    let text = format!("{listing:?}");
    assert!(
        text.contains("frequency") && text.contains("Hz") && text.contains("phase") && text.contains('°'),
        "{text}"
    );
    by_line.run_line("undo").unwrap();
    by_line.run_line("undo").unwrap();
    assert_eq!(by_line.spec().to_ron(), before.to_ron(), "two edits, two undos, the bytes it was");
    // Control: a frequency that breaks the joint is refused in words, and nothing changes.
    by_line
        .run_line(&format!(
            "set bodies[0].motion {}",
            serde_json::to_string(&by_command.spec().bodies[0].motion).unwrap()
        ))
        .unwrap();
    let held = by_line.spec().clone();
    let why = by_line.run_line(&format!("set {deep} 0.0625")).unwrap_err();
    assert!(
        why.contains("bodies[0].motion.Sequence[0]") && why.contains("jump of") && why.contains(" m"),
        "{why}"
    );
    assert_eq!(by_line.spec(), &held);
}

#[test]
fn orientation_from_every_surface() {
    // TASK-S6-09, P9. Criterion, written first: `set bodies[0].orientation …` typed at the console
    // and the same `Command::Set` (what `cav set` and MCP's `scene_set` both send) give the same
    // spec bytes; each is one step, which one undo takes back; `ls` lists the orientation's fields
    // with their units (° and Hz); control: an axis that is not a unit vector is refused naming
    // the field, and nothing changes.
    let value = serde_json::json!({ "Spin": { "axis": [0.0, 0.0, 1.0], "frequency": 0.05, "phase": 30.0, "pivot": [0.5, 0.0, 0.0] } });
    let mut by_line = Engine::new();
    by_line.run_line("load comb").unwrap();
    let before = by_line.spec().clone();
    let depth = by_line.depth().0;
    by_line.run_line(&format!("set bodies[0].orientation {value}")).unwrap_or_else(|why| panic!("{why}"));
    assert_eq!(by_line.depth().0, depth + 1, "one step");
    let mut by_command = Engine::new();
    by_command.run_line("load comb").unwrap();
    by_command
        .apply(Command::Set { path: "bodies[0].orientation".into(), value: value.clone(), continues: false })
        .unwrap();
    assert_eq!(by_command.spec().to_ron(), by_line.spec().to_ron(), "the same spec bytes");
    assert_eq!(by_command.spec().to_json(), by_line.spec().to_json());
    assert!(by_line.spec().to_ron().contains("orientation"));
    // The same edit through a replay of the journal.
    assert_eq!(Engine::replay(by_line.journal()).unwrap().spec(), by_line.spec());
    // One undo takes each back, to the bytes it was.
    by_line.run_line("undo").unwrap();
    assert_eq!(by_line.spec().to_ron(), before.to_ron());
    // `ls` lists the fields with their units.
    by_command.run_line("get bodies[0].orientation").unwrap();
    let listing = cav_sim::paths::ls(by_command.spec(), "bodies[0].orientation.Spin").unwrap();
    let text = format!("{listing:?}");
    assert!(
        text.contains("frequency") && text.contains("Hz") && text.contains("phase") && text.contains('°'),
        "{text}"
    );
    // Control: a non-unit axis is refused, naming the field, and nothing changes.
    let bad = serde_json::json!({ "Spin": { "axis": [0.0, 0.0, 2.0], "frequency": 0.05, "phase": 0.0, "pivot": [0.0, 0.0, 0.0] } });
    let spec = by_line.spec().clone();
    let why = by_line.run_line(&format!("set bodies[0].orientation {bad}")).unwrap_err();
    assert!(why.contains("bodies[0].orientation.Spin.axis"), "{why}");
    assert_eq!(by_line.spec(), &spec);
    // The same refusal from Command::Set.
    let why = by_command
        .apply(Command::Set { path: "bodies[0].orientation".into(), value: bad, continues: false })
        .unwrap_err();
    assert!(why.contains("bodies[0].orientation.Spin.axis"), "{why}");
}

#[test]
fn the_log_lists_five_long_answers_whatever_their_size() {
    // Criterion (written before measuring): after five long answers, `log 5` lists five entries and
    // the answer is within the cap, however long the answers grow. Each entry is printed abridged, so
    // this holds for the schema now and for the schema after every later slice has added fields.
    // Control: the five answers together are far over the cap, so only the abridging lets them fit.
    let cap = cav_engine::console::MAX_ANSWER_BYTES;
    let mut engine = Engine::new();
    let schema = engine.run_script("schema").unwrap().join("\n");
    let synthetic =
        (0..8000).map(|i| format!("line {i:05} of a very long answer")).collect::<Vec<_>>().join("\n");
    assert!(synthetic.len() > 250_000, "{} bytes", synthetic.len());
    // The schema, then answers of 400 kB and then one line of 2 MiB: each is one entry, whole.
    let answers = [schema.clone(), synthetic.clone(), synthetic.clone(), "x".repeat(2 << 20), synthetic];
    for answer in &answers {
        engine.note(cav_engine::Level::Info, Subsystem::App, answer.clone());
    }
    let whole: usize = answers.iter().map(String::len).sum();
    assert!(whole > cap, "control: five whole answers ({whole}) overflow {cap}");
    // The log keeps a long answer up to its own per-entry cap, far above what `log` prints of one.
    assert!(engine.log().iter().next_back().unwrap().message.len() > 200_000, "the log keeps it");
    let listed = engine.run_script("log 5").unwrap().join("\n");
    let entries = listed.lines().filter(|l| l.contains("  info ")).count();
    assert_eq!(entries, 5, "{entries} of 5 long answers listed");
    assert!(listed.len() < cap / 4, "five abridged entries are {} bytes of {cap}", listed.len());
    assert!(!listed.contains("earlier entries"), "nothing was left out of the five");
    assert_eq!(listed.matches("of this entry are not printed").count(), 5, "each says it was abridged");
}
