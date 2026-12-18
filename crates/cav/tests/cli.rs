//! The `cav` binary, run as a person or a script would run it. Tests with `gpu_` in their names
//! need the local adapter and belong to `cargo xtask gpu`.

use std::path::PathBuf;
use std::process::{Command, Output};

fn cav(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cav")).args(args).output().expect("cav runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A fresh file path under the test's temporary directory.
fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

#[test]
fn cli_lists_the_dev_scenes() {
    let out = cav(&["scenes"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    let names: Vec<&str> = text.lines().filter_map(|l| l.split_whitespace().next()).collect();
    assert_eq!(names[..5], ["room", "void", "infinite-floor", "point", "pass"]);
    // Every line is a name, a gap and a path: the longest name (19 letters) once ran into its path.
    assert_eq!(names.len(), 43);
    assert!(names.contains(&"alpine-valley") && text.contains("scenes/library/alpine-valley.ron"));
    assert!(names.contains(&"aegean-village") && text.contains("scenes/library/aegean-village.ron"));
    assert!(names.contains(&"tree-arboretum") && text.contains("scenes/library/tree-arboretum.ron"));
    assert!(names.contains(&"sway-garden") && text.contains("scenes/library/sway-garden.ron"));
    assert!(names.contains(&"lighting-plaza") && text.contains("scenes/library/lighting-plaza.ron"));
    assert!(
        names.contains(&"weather-observatory") && text.contains("scenes/library/weather-observatory.ron")
    );
    assert!(names.contains(&"lod-canyon") && text.contains("scenes/library/lod-canyon.ron"));
    assert!(
        names.contains(&"acoustics-courtyard") && text.contains("scenes/library/acoustics-courtyard.ron")
    );
    assert!(names.contains(&"physics-sandbox") && text.contains("scenes/library/physics-sandbox.ron"));
    assert!(names.contains(&"through-the-tower") && text.contains("through-the-tower    scenes/dev/"));
    assert!(text.contains("weather-observatory  scenes/library/"));
    assert!(text.contains("scenes/dev/void.ron") && text.contains("scenes/dev/infinite-floor.ron"));
}

#[test]
fn cli_schema_is_the_spec_schema() {
    let out = cav(&["schema"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let printed: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("the schema is JSON");
    assert_eq!(printed, cav_sim::SceneSpec::schema());
    // Control: it is the schema, not just any JSON.
    assert_eq!(printed["title"], "SceneSpec");
    assert_ne!(printed, serde_json::json!({}));
}

#[test]
fn cli_exec_runs_commands_through_the_engine() {
    let out = cav(&["exec", "load void; panes 2; view top @2; select tower 4; seek 3.5; stats"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    // Each command is echoed as the engine describes it; the last answer is the state as JSON.
    assert!(text.starts_with("load void\npanes 2\nview top @2\nselect tower 4\nseek 3.5\n"), "{text}");
    let stats: serde_json::Value = serde_json::from_str(text.split_once("seek 3.5\n").unwrap().1).unwrap();
    assert_eq!(stats["scene"], "void");
    assert_eq!(stats["room"], false);
    assert_eq!(stats["panes"], 2);
    assert_eq!(stats["time"], 3.5);
    assert_eq!(stats["selection"], serde_json::json!({ "Tower": 4 }));
    assert_eq!(stats["journal"], 5);

    // The same session through the library gives the same digest: the CLI is not a second engine.
    let mut engine = cav_engine::Engine::new();
    engine.run_script("load void; panes 2; view top @2; select tower 4; seek 3.5").unwrap();
    assert_eq!(stats["digest"], engine.digest());
    // Control: a different session has a different digest.
    let other = cav(&["exec", "load void; panes 2; view top @2; select tower 5; seek 3.5; stats"]);
    assert!(!stdout(&other).contains(&engine.digest()));
}

#[test]
fn cli_exec_stops_at_a_refused_command_and_fails() {
    let out = cav(&["exec", "panes 2; select tower 9; panes 4"]);
    assert!(!out.status.success());
    assert_eq!(stdout(&out), "panes 2\n", "what ran before the failure is shown");
    let why = stderr(&out);
    assert!(why.contains("`select tower 9`") && why.contains("there is no tower 9"), "{why}");
}

#[test]
fn cli_exec_splits_as_the_console_does() {
    // A scene file whose path holds a space and a `;`: one quoted word, not two commands.
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("exec; my scenes");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("far void.ron");
    let mut scene = cav_sim::dev::void();
    scene.name = "far-void".into();
    std::fs::write(&path, scene.to_ron()).unwrap();
    // The comment line holds a lone quote and a `;`: neither reaches the lines after it.
    let script = format!("# a 4\" pane; not a command\nload \"{}\"; panes 2; stats", path.display());
    let out = cav(&["exec", &script]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    let stats: serde_json::Value = serde_json::from_str(text.split_once("panes 2\n").unwrap().1).unwrap();
    assert_eq!(stats["scene"], "far-void");
    assert_eq!(stats["panes"], 2);
    // Control: without the quotes the `;` cuts the path in two, and the load is refused.
    let bare = format!("load {}; panes 2", path.display());
    let out = cav(&["exec", &bare]);
    assert!(!out.status.success());
    assert_eq!(stdout(&out), "", "nothing ran");
}

#[test]
fn cli_refuses_an_unknown_scene() {
    // No GPU is needed to find out that the scene does not exist: it fails before a device is made.
    let path = scratch("never-written.png");
    let out = cav(&["render", "no-such-scene", "--out", path.to_str().unwrap()]);
    assert!(!out.status.success());
    let why = stderr(&out);
    assert!(why.contains("no-such-scene") && why.contains("room, void, infinite-floor, point"), "{why}");
    assert!(!path.exists(), "nothing is written on failure");
}

#[test]
fn cli_refuses_bad_usage() {
    for (args, expected) in [
        (vec!["frobnicate"], "`frobnicate` is not a command"),
        (vec!["render", "room"], "render needs --out"),
        (vec!["render", "room", "--out", "x.png", "--size", "big"], "is not a size"),
        (vec!["render", "room", "--out", "x.png", "--colour", "red"], "`--colour` is not an option here"),
        (vec!["render", "room", "--out", "x.png", "--view", "up"], "`up` is not a view"),
        (vec!["scenes", "extra"], "expected 0 arguments"),
    ] {
        let out = cav(&args);
        assert!(!out.status.success(), "{args:?} should fail");
        assert!(stderr(&out).contains(expected), "{args:?}: {}", stderr(&out));
    }
    // Control: help succeeds and names every subcommand.
    let help = cav(&["help"]);
    assert!(help.status.success());
    for word in ["doctor", "render", "scenes", "schema", "exec"] {
        assert!(stdout(&help).contains(word));
    }
}

#[test]
fn gpu_doctor_reports_the_adapter_and_self_tests() {
    let out = cav(&["doctor"]);
    let text = stdout(&out);
    assert!(out.status.success(), "{text}\n{}", stderr(&out));
    assert!(text.contains("adapters:\n"), "{text}");
    // Exactly one adapter is marked as the one in use, and the device line names a backend.
    assert_eq!(text.lines().filter(|l| l.starts_with("  * ")).count(), 1, "{text}");
    assert!(
        text.lines().any(|l| l.starts_with("device: `") && (l.contains("Vulkan") || l.contains("Dx12"))),
        "{text}"
    );
    assert!(text.contains("render self-test: ok"), "{text}");
    // Honest about what it does not test.
    assert!(text.contains("precision self-test: none yet"), "{text}");
}

#[test]
fn gpu_render_writes_a_png_of_the_asked_size() {
    let path = scratch("room-top.png");
    let out = cav(&[
        "render",
        "room",
        "--view",
        "top",
        "--proj",
        "ortho",
        "--style",
        "paper",
        "--size",
        "640x400",
        "--out",
        path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("640 × 400 px"), "{}", stdout(&out));
    let (rgba, size) = cav_render::decode_png(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(size, [640, 400]);
    // Paper: the corner is cream.
    assert_eq!(&rgba[..3], &cav_render::PAPER_SRGB);

    // The options are engine commands: the same picture comes from --exec.
    let other = scratch("room-top-exec.png");
    let out = cav(&[
        "render",
        "room",
        "--size",
        "640x400",
        "--exec",
        "view top; proj ortho; style paper",
        "--out",
        other.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        std::fs::read(&other).unwrap() == std::fs::read(&path).unwrap(),
        "--view/--proj/--style and --exec differ"
    );
    // Control: a different view is a different picture.
    let side = scratch("room-east.png");
    let out = cav(&[
        "render",
        "room",
        "--view",
        "east",
        "--proj",
        "ortho",
        "--style",
        "paper",
        "--size",
        "640x400",
        "--out",
        side.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(std::fs::read(&side).unwrap() != std::fs::read(&path).unwrap());
    // A scene file works as well as a library name, and a selection is highlighted.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scenes/dev/void.ron");
    let void = scratch("void.png");
    let out =
        cav(&["render", root.to_str().unwrap(), "--exec", "select tower 2", "--out", void.to_str().unwrap()]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("scene `void`") && stdout(&out).contains("1280 × 720 px"));
}

/// A copy of the void scene in a folder whose name has spaces; returns its path.
fn scene_in_a_folder_with_spaces(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("my scenes");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.ron"));
    let mut scene = cav_sim::dev::void();
    scene.name = name.to_owned();
    std::fs::write(&path, scene.to_ron()).unwrap();
    path
}

#[test]
fn gpu_render_loads_a_scene_whose_path_has_spaces() {
    let scene = scene_in_a_folder_with_spaces("far void");
    assert!(scene.to_str().unwrap().contains(' '), "the control: the path does have a space");
    let out = scratch("far void.png");
    let done = cav(&["render", scene.to_str().unwrap(), "--size", "320x200", "--out", out.to_str().unwrap()]);
    assert!(done.status.success(), "{}", stderr(&done));
    assert!(stdout(&done).contains("scene `far void`"), "{}", stdout(&done));
    assert_eq!(cav_render::decode_png(&std::fs::read(&out).unwrap()).unwrap().1, [320, 200]);
}

#[test]
fn gpu_named_views_fill_the_picture() {
    // `cav render --view top` used to keep the isometric distance: the room took half the height.
    let out = scratch("plan-flat.png");
    let done = cav(&[
        "render",
        "room",
        "--view",
        "top",
        "--proj",
        "ortho",
        "--style",
        "flat",
        "--size",
        "600x600",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(done.status.success(), "{}", stderr(&done));
    let (rgba, _) = cav_render::decode_png(&std::fs::read(&out).unwrap()).unwrap();
    // The rows that hold anything but background: the room's plan, 10 m of a framed 10 m.
    let drawn: Vec<usize> = (0..600)
        .filter(|y| (0..600).any(|x| rgba[(y * 600 + x) * 4..][..3] != cav_render::BACKGROUND_SRGB))
        .collect();
    let height = drawn.last().unwrap() - drawn.first().unwrap() + 1;
    // Framing leaves a margin of 1/1.12 and assumes a picture 1.25 times as wide as high: in a
    // square picture the plan takes 1/(1.12 × 1.25) = 71% of the height. It was 46%.
    let share = height as f64 / 600.0;
    assert!((share - 1.0 / (1.12 * 1.25)).abs() < 0.02, "the plan takes {share:.2} of the picture's height");
}

#[test]
fn cli_prints_the_font_licence() {
    let out = cav(&["licences"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    // The font licence itself, whole, as it is in the repository beside the font.
    let file = include_str!("../../cav-plot/assets/fonts/UFL.txt").replace("\r\n", "\n");
    assert!(text.contains("Ubuntu Mono") && text.contains("Ubuntu Font Licence 1.0"), "{text}");
    assert!(text.contains(file.trim()), "the licence text is not printed whole");
    assert!(file.len() > 3000, "the file is the licence, not a stub");
    // The built-in SADIE II HRTF Apache-2.0 licence and citation are printed whole as well.
    let hrtf_lic = include_str!("../../cav-audio/assets/hrtf/LICENSE.txt").replace("\r\n", "\n");
    assert!(text.contains("SADIE II Database") && text.contains("Apache License, Version 2.0"), "{text}");
    assert!(text.contains(hrtf_lic.trim()), "the SADIE II Apache-2.0 licence text is not printed whole");
    assert!(hrtf_lic.len() > 10_000, "the HRTF licence file is the full Apache-2.0 text");
    // The American spelling finds it too; `help` lists it.
    assert_eq!(stdout(&cav(&["licenses"])), text);
    assert!(stdout(&cav(&["help"])).contains("licences"));
    // Control: a word that is not a command is refused.
    assert!(!cav(&["license-plate"]).status.success());
}

#[test]
fn cli_writes_the_fonts_and_their_licence() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli fonts").join("faces");
    let _ = std::fs::remove_dir_all(&dir);
    let out = cav(&["fonts", "--out", dir.to_str().unwrap()]);
    assert!(out.status.success(), "{}", stderr(&out));
    // The folder is made, and each file is the binary's own bytes, named where it was written.
    let files: [(&str, &[u8]); 3] = [
        ("Ubuntu-Light.ttf", cav_plot::fonts::bytes(cav_plot::fonts::Face::Sans)),
        ("UbuntuMono-Regular.ttf", cav_plot::fonts::MONO_FONT),
        ("UFL.txt", cav_plot::fonts::MONO_FONT_LICENCE.as_bytes()),
    ];
    for (name, bytes) in files {
        let path = dir.join(name);
        assert!(std::fs::read(&path).unwrap() == bytes, "{name} is not the binary's own");
        assert!(stdout(&out).contains(&path.display().to_string()), "{}", stdout(&out));
    }
    assert!(cav_plot::fonts::bytes(cav_plot::fonts::Face::Sans) != cav_plot::fonts::MONO_FONT, "two faces");
    assert!(stdout(&cav(&["help"])).contains("fonts --out <dir>"));
    // Control: without --out nothing is written, and the refusal says what is needed.
    let refused = cav(&["fonts"]);
    assert!(!refused.status.success());
    assert!(stderr(&refused).contains("fonts needs --out"), "{}", stderr(&refused));
}

#[test]
fn cli_figure_without_a_title() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli no title");
    std::fs::create_dir_all(&dir).unwrap();
    let title = |name: &str, extra: &[&str]| -> serde_json::Value {
        let out = dir.join(format!("{name}.svg"));
        let mut args = vec!["figure", "comb", "periodogram", "--out", out.to_str().unwrap()];
        args.extend_from_slice(extra);
        let done = cav(&args);
        assert!(done.status.success(), "{}", stderr(&done));
        let record: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.with_extension("json")).unwrap()).unwrap();
        record["files"][0]["title"].clone()
    };
    assert_eq!(title("untitled", &["--no-title"]), serde_json::Value::Null);
    // Control: without the flag the picture has its title.
    assert!(title("titled", &[]).is_string());
    // A flag takes no value.
    let refused = cav(&["figure", "comb", "periodogram", "--out", "x.svg", "--no-title=yes"]);
    assert!(!refused.status.success() && stderr(&refused).contains("takes no value"), "{}", stderr(&refused));
}

#[test]
fn cli_get_set_ls_edit_a_file() {
    // A scene file of our own: the comb, saved by the library's own writer.
    let file = scratch("edited comb.ron");
    let scene = cav_sim::load("comb").unwrap();
    scene.save(file.to_str().unwrap()).unwrap();
    let path = file.to_str().unwrap();
    // get: the whole scene, or the value at a path, as JSON.
    let mass = cav(&["get", path, "bodies[0].mass"]);
    assert!(mass.status.success(), "{}", stderr(&mass));
    assert_eq!(stdout(&mass).trim(), serde_json::to_string(&scene.bodies[0].mass).unwrap());
    let whole: serde_json::Value = serde_json::from_str(&stdout(&cav(&["get", path]))).unwrap();
    assert_eq!(whole, scene.to_value());
    // ls: the children with their units and kinds, in the order they are declared.
    let listed = stdout(&cav(&["ls", path, "bodies[0]"]));
    let names: Vec<&str> = listed.lines().filter_map(|line| line.split_whitespace().next()).collect();
    assert_eq!(names, ["label", "mass", "radius", "shape", "motion", "appears", "vanishes"], "{listed}");
    assert!(listed.contains("mass  =  ") && listed.contains(" kg  (number"), "{listed}");
    assert!(stdout(&cav(&["ls", "room"])).lines().count() == 8, "a library scene lists too");
    // set: the file is the edited scene, and nothing else in it has changed.
    let set = cav(&["set", path, "bodies[0].mass", "42.5"]);
    assert!(set.status.success(), "{}", stderr(&set));
    assert!(stdout(&set).starts_with("set bodies[0].mass 42.5\nsaved "), "{}", stdout(&set));
    let mut expected = scene.clone();
    expected.bodies[0].mass = 42.5;
    assert_eq!(cav_sim::load(path).unwrap(), expected);
    // The kick number is a whole number: a fraction is refused and the file left alone.
    let fraction = cav(&["set", path, "array.instrument.kicks", "1000.5"]);
    assert!(
        !fraction.status.success() && stderr(&fraction).contains("whole number"),
        "{}",
        stderr(&fraction)
    );
    assert_eq!(cav_sim::load(path).unwrap(), expected);
    // A bare word is text; JSON is JSON; --out leaves the source alone.
    let other = scratch("renamed.ron");
    let renamed = cav(&["set", path, "name", "another", "--out", other.to_str().unwrap()]);
    assert!(renamed.status.success(), "{}", stderr(&renamed));
    assert_eq!(cav_sim::load(other.to_str().unwrap()).unwrap().name, "another");
    assert_eq!(cav_sim::load(path).unwrap(), expected, "the source is untouched");
    let room = cav(&["set", path, "room", r#"{"origin": [-5, -5, 0], "size": [10, 10, 3]}"#]);
    assert!(room.status.success(), "{}", stderr(&room));
    assert!(cav_sim::load(path).unwrap().room.is_some());
    // An orientation is set from the command line like any field (TASK-S6-09, P9): one more key
    // in the file, the same value as the console's `set`; a non-unit axis is refused naming it.
    let orient = r#"{"Spin": {"axis": [0, 0, 1], "frequency": 0.05, "phase": 0, "pivot": [0, 0, 0]}}"#;
    let turned = scratch("turned.ron");
    let set = cav(&["set", path, "bodies[0].orientation", orient, "--out", turned.to_str().unwrap()]);
    assert!(set.status.success(), "{}", stderr(&set));
    let mut by_console = cav_engine::Engine::new();
    by_console.apply(cav_engine::Command::Load(Box::new(cav_sim::load(path).unwrap()))).unwrap();
    by_console.run_line(&format!("set bodies[0].orientation {orient}")).unwrap();
    assert_eq!(
        cav_sim::load(turned.to_str().unwrap()).unwrap(),
        *by_console.spec(),
        "the same spec as the console"
    );
    let bad = cav(&[
        "set",
        path,
        "bodies[0].orientation",
        r#"{"Spin": {"axis": [0, 0, 2], "frequency": 0.05, "phase": 0, "pivot": [0, 0, 0]}}"#,
        "--out",
        turned.to_str().unwrap(),
    ]);
    assert!(
        !bad.status.success() && stderr(&bad).contains("bodies[0].orientation.Spin.axis"),
        "{}",
        stderr(&bad)
    );
    // A motion tree is set from the command line like any field (TASK-S6-10, M7): the same value as
    // the console's `set`; pieces that do not meet are refused in words naming the joint.
    let tree = r#"{"Sequence": [
        {"until": 5.0, "motion": {"Static": {"position": [1, 0, 1]}}},
        {"until": 9.0, "motion": {"Static": {"position": [1, 0, 1]}}}]}"#;
    let treed = scratch("treed.ron");
    let set = cav(&["set", path, "bodies[0].motion", tree, "--out", treed.to_str().unwrap()]);
    assert!(set.status.success(), "{}", stderr(&set));
    let mut by_console = cav_engine::Engine::new();
    by_console.apply(cav_engine::Command::Load(Box::new(cav_sim::load(path).unwrap()))).unwrap();
    by_console.run_line(&format!("set bodies[0].motion {tree}")).unwrap();
    assert_eq!(
        cav_sim::load(treed.to_str().unwrap()).unwrap(),
        *by_console.spec(),
        "the same spec as the console"
    );
    let jump = tree.replace("[1, 0, 1]}}}]}", "[1.001, 0, 1]}}}]}");
    let bad = cav(&["set", path, "bodies[0].motion", &jump, "--out", treed.to_str().unwrap()]);
    assert!(
        !bad.status.success()
            && stderr(&bad).contains("bodies[0].motion.Sequence[0]")
            && stderr(&bad).contains("jump of"),
        "{}",
        stderr(&bad)
    );
    // The schema at a path, with no scene at all.
    let schema: serde_json::Value =
        serde_json::from_str(&stdout(&cav(&["schema", "bodies[0].mass"]))).unwrap();
    assert_eq!(
        (&schema["x-unit"], &schema["type"]),
        (&serde_json::json!("kg"), &serde_json::json!("number"))
    );
    // Control: refusals change no file and say why. A value out of range, a path that is not
    // there, a library scene with nowhere to go.
    let before = std::fs::read(&file).unwrap();
    for (args, why) in [
        (vec!["set", path, "bodies[0].mass", "-1"], "bodies[0].mass"),
        (vec!["set", path, "bodies[0].weight", "1"], "has no field `weight`"),
        (vec!["set", "comb", "bodies[0].mass", "1"], "--out"),
        (vec!["get", path, "bodies[7]"], "has 1 items"),
        (vec!["ls", "no-such-scene"], "not a library scene"),
    ] {
        let out = cav(&args);
        assert!(!out.status.success(), "{args:?} was accepted");
        assert!(stderr(&out).contains(why), "{args:?}: {}", stderr(&out));
    }
    assert_eq!(std::fs::read(&file).unwrap(), before);
}

#[test]
fn cli_replays_a_saved_session() {
    let journal = scratch("session to replay.json");
    let scene = scratch("replayed scene.ron");
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("replay out");
    let _ = std::fs::remove_dir_all(&out);
    // A session through `cav exec`: edits, a save, the journal saved.
    let script = format!(
        "load comb; set bodies[0].mass 42.5; add array.towers {{\"label\": \"tower 6\", \"position\": [6, 0, 0]}}; \
         save \"{}\"; set duration 300; journal save \"{}\"; stats",
        scene.display(),
        journal.display()
    );
    let session = cav(&["exec", &script]);
    assert!(session.status.success(), "{}", stderr(&session));
    let text = stdout(&session);
    let stats: serde_json::Value = serde_json::from_str(&text[text.rfind("\n{").unwrap()..]).unwrap();
    let saved = std::fs::read(&scene).unwrap();
    std::fs::remove_file(&scene).unwrap();
    // Replayed with somewhere to write: the same scene file, byte for byte, under its own name.
    let replayed = cav(&["replay", journal.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    assert!(replayed.status.success(), "{}", stderr(&replayed));
    let said = stdout(&replayed);
    assert!(said.starts_with("replayed 5 command(s) · scene `comb`"), "{said}");
    assert!(said.contains("1 export(s) written into"), "{said}");
    assert_eq!(std::fs::read(out.join("replayed scene.ron")).unwrap(), saved);
    assert!(!scene.exists(), "the replay wrote where the journal said");
    // The session went one command further (the journal's own save), which changes no state:
    // the digests agree.
    assert!(said.contains(stats["digest"].as_str().unwrap()), "{said} against {}", stats["digest"]);
    // Without --out nothing is written at all.
    let plain = cav(&["replay", journal.to_str().unwrap()]);
    assert!(stdout(&plain).contains("not written (no --out)") && !scene.exists());
    // Control: what is not a journal is refused.
    let wrong = cav(&["replay", out.join("replayed scene.ron").to_str().unwrap()]);
    assert!(!wrong.status.success() && stderr(&wrong).contains("not a journal"), "{}", stderr(&wrong));
}

#[test]
fn cli_replay_with_nowhere_to_write_computes_no_series() {
    use cav_engine::{Command as Edit, Engine, ExportKind, SignalState};
    // A journal of a long series (two hundred thousand shots of five towers) that exported a
    // bundle. Replayed with no --out nothing is written, so nothing needs the series: the
    // replay says what state it reached and that the signal was not waited for. (S2's review:
    // it ended with a wait of up to ten minutes for a signal nobody had asked for.)
    let journal = vec![
        Edit::load(cav_sim::load("comb").unwrap()),
        Edit::set("duration", serde_json::json!(400_000.0)),
        Edit::Export { what: ExportKind::Bundle, to: "bundle".into() },
        Edit::Seek(cav_core::time::Time::from_seconds(12.5)),
    ];
    let file = scratch("a long series.json");
    std::fs::write(&file, cav_engine::journal::write(&journal)).unwrap();
    let done = cav(&["replay", file.to_str().unwrap()]);
    assert!(done.status.success(), "{}", stderr(&done));
    let said = stdout(&done);
    // The state it reached is the state of the journal, which does not depend on the signal.
    let expected = Engine::replay(&journal).unwrap().digest();
    assert!(
        said.starts_with(&format!("replayed 4 command(s) · scene `comb` · state {expected} · ")),
        "{said}"
    );
    assert!(said.contains("1 export(s) not written (no --out)"), "{said}");
    // What is printed says the series was not computed: the signal is still the stale one. Had
    // the replay waited, as it did, this would read `signal refined`.
    assert!(said.trim_end().ends_with("signal stale, not waited for: nothing written needed it"), "{said}");

    // The digest does not depend on the signal: the same state with the workers held (no signal)
    // and after they have run (a refined one) has the same digest. Control: the signal's
    // standing did change between the two, and a short journal replayed with somewhere to
    // write does end with a refined signal, since its export waited for one.
    let short = [journal[0].clone(), Edit::set("duration", serde_json::json!(60.0)), journal[2].clone()];
    let mut engine = Engine::new();
    engine.hold_workers(true);
    for command in &short[..2] {
        engine.apply(command.clone()).unwrap();
    }
    let (held, digest) = (engine.signal().0, engine.digest());
    engine.hold_workers(false);
    assert!(engine.settle(std::time::Duration::from_secs(120)));
    assert_eq!((held, engine.signal().0), (SignalState::Stale, SignalState::Refined));
    assert_eq!(engine.digest(), digest);
    let file = scratch("a short series.json");
    std::fs::write(&file, cav_engine::journal::write(&short)).unwrap();
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("replay short out");
    let _ = std::fs::remove_dir_all(&out);
    let done = cav(&["replay", file.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    assert!(stdout(&done).trim_end().ends_with("signal refined"), "{}{}", stdout(&done), stderr(&done));
    assert!(out.join("bundle").join("manifest.json").exists());
}

#[test]
fn cli_run_writes_a_bundle_twice_the_same() {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli run");
    let _ = std::fs::remove_dir_all(&root);
    let (a, b) = (root.join("a"), root.join("b"));
    let run = |out: &PathBuf| {
        let done = cav(&[
            "run",
            "staggered",
            "--out",
            out.to_str().unwrap(),
            "--exec",
            "set duration 60; set array.schedule.loss 0.1",
        ]);
        assert!(done.status.success(), "{}", stderr(&done));
        stdout(&done)
    };
    let said = run(&a);
    assert!(said.contains("scene `staggered`, 5 tower(s), 150 shot(s) in all, quadrature within"), "{said}");
    run(&b);
    // The same command twice: the same twenty-four files (nineteen, the four of bundle version 5,
    // and `channel.npy` of version 6), byte for byte.
    let names = |dir: &PathBuf| {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&a).len(), 24);
    assert_eq!(names(&a), names(&b));
    for name in names(&a) {
        assert_eq!(std::fs::read(a.join(&name)).unwrap(), std::fs::read(b.join(&name)).unwrap(), "{name}");
    }
    // The bundle's own scene, run again, is the bundle again: it carries what regenerates it.
    let c = root.join("c");
    let again = cav(&["run", a.join("scene.ron").to_str().unwrap(), "--out", c.to_str().unwrap()]);
    assert!(again.status.success(), "{}", stderr(&again));
    for name in ["signal.npy", "detector_time.npy", "valid.npy", "signal_per_ifo.npy", "error_estimate.npy"] {
        assert_eq!(std::fs::read(a.join(name)).unwrap(), std::fs::read(c.join(name)).unwrap(), "{name}");
    }
    // A preset is an edit before the run: another instrument, another bundle.
    let d = root.join("d");
    let aice =
        cav(&["run", "comb", "--preset", "aice", "--out", d.to_str().unwrap(), "--exec", "set duration 100"]);
    assert!(aice.status.success(), "{}", stderr(&aice));
    assert!(stdout(&aice).contains("5 tower(s), 100 shot(s) in all"), "{}", stdout(&aice));
    // Control: refusals. No --out; a scene that is not one; a patience that is not a number.
    assert!(stderr(&cav(&["run", "comb"])).contains("--out"));
    assert!(!cav(&["run", "nowhere", "--out", d.to_str().unwrap()]).status.success());
    assert!(
        stderr(&cav(&["run", "comb", "--out", d.to_str().unwrap(), "--patience", "soon"]))
            .contains("not a patience")
    );
}

/// TASK-S29-03, C6: `cav run --from --to` writes the bytes of the window's shots, numbered as the
/// whole run numbers them. Criterion, written first: the `.npy` files of `run --from 20 --to 60`
/// are, byte for byte, those the library writes for `Shots::window` of the same scene and the
/// signal read for it; the manifest says `first_shot`; a time is also read with a unit (`1d` is `86400`);
/// control: the whole run's `signal.npy` is not the window's, and a `--from` that is not before
/// `--to`, or not a time, is refused in words.
#[test]
fn cli_run_reads_a_window() {
    use cav_core::time::Time;
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli window");
    let _ = std::fs::remove_dir_all(&root);
    let (window, whole, expected) = (root.join("window"), root.join("whole"), root.join("expected"));
    let exec = "set duration 120; set array.schedule.loss 0.1; set array.schedule.seed 4";
    let done = cav(&[
        "run",
        "staggered",
        "--out",
        window.to_str().unwrap(),
        "--exec",
        exec,
        "--from",
        "20",
        "--to",
        "60",
    ]);
    assert!(done.status.success(), "{}", stderr(&done));
    assert!(cav(&["run", "staggered", "--out", whole.to_str().unwrap(), "--exec", exec]).status.success());
    // The library's window of the same scene.
    let mut scene = cav_sim::load("staggered").unwrap();
    scene.duration = 120.0;
    scene.array.schedule.loss = 0.1;
    scene.array.schedule.seed = 4;
    let shots =
        cav_sim::read::Shots::window(&scene, [Time::from_seconds(20.0), Time::from_seconds(60.0)]).unwrap();
    assert!(shots.first.iter().all(|first| *first > 0), "the window starts past shot 0: {:?}", shots.first);
    let signal = cav_sim::read::signal_of(&scene, &shots).unwrap();
    let build = cav_sim::bundle::Build { version: "t".into(), revision: "t".into(), dirty: Some(false) };
    cav_sim::bundle::write(&expected, &scene, &signal, &build, None).unwrap();
    let mut compared = 0;
    for entry in std::fs::read_dir(&expected).unwrap() {
        let name = entry.unwrap().file_name();
        if name.to_string_lossy().ends_with(".npy") {
            assert_eq!(
                std::fs::read(window.join(&name)).unwrap(),
                std::fs::read(expected.join(&name)).unwrap(),
                "{name:?}"
            );
            compared += 1;
        }
    }
    assert!(compared >= 20, "{compared} arrays compared");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(window.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["cavendish_bundle"], 6);
    assert_eq!(manifest["first_shot"], serde_json::json!(shots.first));
    // Control: the whole run is not the window.
    assert_ne!(
        std::fs::read(window.join("signal.npy")).unwrap(),
        std::fs::read(whole.join("signal.npy")).unwrap()
    );
    // Refusals, in words.
    let out = window.to_str().unwrap();
    let backwards = cav(&["run", "staggered", "--out", out, "--from", "60", "--to", "20"]);
    assert!(stderr(&backwards).contains("--from"), "{}", stderr(&backwards));
    let soon = cav(&["run", "staggered", "--out", out, "--from", "soon"]);
    assert!(stderr(&soon).contains("is not a time"), "{}", stderr(&soon));
    // A time with a unit is that many seconds: a day is 86,400 s, and the same window is the same bytes.
    let (by_unit, by_seconds) = (root.join("by unit"), root.join("by seconds"));
    let late = "set duration 90000";
    for (out, from) in [(&by_unit, "1d"), (&by_seconds, "86400")] {
        let done = cav(&[
            "run",
            "staggered",
            "--out",
            out.to_str().unwrap(),
            "--exec",
            late,
            "--from",
            from,
            "--to",
            "86460",
        ]);
        assert!(done.status.success(), "{}", stderr(&done));
    }
    for name in ["signal.npy", "detector_time.npy", "time_offset.npy"] {
        assert_eq!(std::fs::read(by_unit.join(name)).unwrap(), std::fs::read(by_seconds.join(name)).unwrap());
    }
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(by_unit.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["first_shot"], serde_json::json!([43200, 43200, 43200, 43200, 43200]));
    // And equal ends are a refusal.
    let long = cav(&["run", "staggered", "--out", out, "--from", "29y", "--to", "29y"]);
    assert!(stderr(&long).contains("--from"), "equal ends: {}", stderr(&long));
}

/// A file in the repository that git does not know, removed when this is dropped: also when the
/// test fails.
struct Untracked(PathBuf);

impl Untracked {
    fn new(path: PathBuf) -> Self {
        std::fs::write(&path, "made by a test of `cav`; safe to delete\n").unwrap();
        Self(path)
    }
}

impl Drop for Untracked {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Every file under `dir`, by its path within it, with its bytes.
fn files_under(dir: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in std::fs::read_dir(&at).unwrap_or_else(|e| panic!("{}: {e}", at.display())) {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let name = path.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
                out.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    out
}

#[test]
fn slow_cli_provenance_is_the_builds_whatever_the_tree_or_the_directory() {
    // The revision and the dirty flag in a manifest and in a figure's .json are the build's.
    // The same binary, run before and after the working tree changes and from another
    // directory, writes the same bytes. (S2's review, I3: they were asked of git at run time,
    // so one untracked file between two runs changed thirteen files of a replay. Inside one
    // process the old code asked once and kept the answer, so only separate processes show it.)
    let repository = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli provenance");
    let _ = std::fs::remove_dir_all(&root);
    // A PATH with nothing on it: a process given it has no git to ask.
    let nowhere = root.join("a PATH with nothing on it");
    std::fs::create_dir_all(&nowhere).unwrap();
    let write = |name: &str, from: Option<&std::path::Path>, path: Option<&std::path::Path>| {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let (bundle, figure) = (dir.join("bundle"), dir.join("p.svg"));
        for args in [
            vec!["run", "staggered", "--out", bundle.to_str().unwrap(), "--exec", "set duration 60"],
            vec![
                "figure",
                "comb",
                "periodogram",
                "--out",
                figure.to_str().unwrap(),
                "--exec",
                "set duration 200",
            ],
        ] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_cav"));
            command.args(&args);
            if let Some(directory) = from {
                command.current_dir(directory);
            }
            if let Some(path) = path {
                command.env("PATH", path);
            }
            let done = command.output().expect("cav runs");
            assert!(done.status.success(), "{args:?}: {}", stderr(&done));
        }
        files_under(&dir)
    };
    // Whether a process with this PATH (its own, if none is given) can run git: asked through
    // the platform's shell, which looks a program up as any process would.
    let can_run_git = |path: Option<&std::path::Path>| {
        let mut shell = if cfg!(windows) { Command::new("cmd") } else { Command::new("/bin/sh") };
        shell.args([if cfg!(windows) { "/C" } else { "-c" }, "git --version"]);
        if let Some(path) = path {
            shell.env("PATH", path);
        }
        shell.output().is_ok_and(|done| done.status.success())
    };
    // What git says of the tree, asked without letting it rewrite its index.
    let status = || {
        Command::new("git")
            .args(["--no-optional-locks", "status", "--porcelain"])
            .current_dir(&repository)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| output.stdout)
    };

    let before = status();
    let first = write("first", None, None);
    // A file git does not know, in the repository's root, under a name no ignore rule covers.
    let made =
        Untracked::new(repository.join(format!("untracked-by-a-test-of-cav-{}.txt", std::process::id())));
    let between = status();
    let second = write("second", None, None);
    // From another directory, outside the repository, with the tree still changed.
    let third = write("third", Some(&std::env::temp_dir()), None);
    drop(made);
    // And with no git to ask: whatever the tree is like, a binary that asked git when it wrote
    // would now write `unknown`.
    let fourth = write("fourth", None, Some(&nowhere));

    // A bundle of twenty-four files (bundle versions 5 and 6) and a figure of three, each time; every byte the same.
    assert_eq!(first.len(), 27, "{:?}", first.keys().collect::<Vec<_>>());
    for (name, files) in [
        ("after an untracked file appeared", &second),
        ("from another directory", &third),
        ("with no git on the PATH", &fourth),
    ] {
        assert_eq!(files.keys().collect::<Vec<_>>(), first.keys().collect::<Vec<_>>(), "{name}");
        for (file, bytes) in files {
            assert!(*bytes == first[file], "{file} differs {name}");
        }
    }
    // The provenance is there, in both, is the same block, and says it is the build's.
    let manifest: serde_json::Value = serde_json::from_slice(&first["bundle/manifest.json"]).unwrap();
    let figure: serde_json::Value = serde_json::from_slice(&first["p.json"]).unwrap();
    let engine = &manifest["numerics"]["engine"];
    assert_eq!(engine, &figure["engine"]);
    assert_eq!(engine, &cav_engine::build().json(), "the binary's build is this test's");
    assert!(engine["built_from"].as_str().unwrap().contains("fixed at compile time"), "{engine}");
    assert!(engine["revision"].is_string() && (engine["dirty"].is_boolean() || engine["dirty"] == "unknown"));

    // Controls: the things that were changed did change, so a binary that asked git when it
    // wrote had something else to be told. What git says of the tree is not what it was (from a
    // tree with nothing uncommitted, `dirty` went from false to true: the review's case; from
    // one already dirty it stays true, which is why the fourth run is here as well). And a
    // process given the empty PATH cannot run git, where one with the ordinary PATH can. Where
    // there is no git or no repository there is nothing to compare, and that is said.
    match (before, between) {
        (Some(before), Some(between)) => {
            assert_ne!(before, between, "the untracked file did not change `git status`");
            assert!(String::from_utf8_lossy(&between).contains("untracked-by-a-test-of-cav-"));
        }
        _ => eprintln!("git or the repository is not there: the control (git status changed) was not run"),
    }
    if can_run_git(None) {
        assert!(!can_run_git(Some(&nowhere)), "git was still found with nothing on the PATH");
    } else {
        eprintln!("git is not installed: the control (no git on an empty PATH) was not run");
    }
    assert!(!repository.join(format!("untracked-by-a-test-of-cav-{}.txt", std::process::id())).exists());
}

#[test]
fn gpu_cli_figure_takes_a_picture_wider_than_mcp_does() {
    // A16: a figure's picture is at most 8192 pixels a side at the command line, 4096 over MCP
    // (`mcp_figure_writes_a_figure_and_says_what_it_wrote` has the refusal of 4097 there).
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli figure wide");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("wide.png");
    // 1041.4 mm at 100 pixels per inch is 4100 pixels.
    let wide = |dpi: &str| {
        let out = out.to_str().unwrap();
        let size = "1041.4x60";
        cav(&["figure", "comb", "signal", "--out", out, "--size", size, "--dpi", dpi, "--preset", "slide"])
    };
    let done = wide("100");
    assert!(done.status.success(), "{}", stderr(&done));
    let (_, size) = cav_render::decode_png(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(size, [4100, 236]);
    // Control: past 8192 it is refused here too, with the numbers, and the file is left as it was.
    let before = std::fs::read(&out).unwrap();
    let done = wide("200");
    assert!(!done.status.success());
    assert!(stderr(&done).contains("8200 × 472 pixels; each side is 1 to 8192"), "{}", stderr(&done));
    assert_eq!(std::fs::read(&out).unwrap(), before);
}

#[test]
fn slow_cli_figure_writes_a_figure_with_its_data_twice_the_same() {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli figure");
    let _ = std::fs::remove_dir_all(&root);
    let (a, b) = (root.join("a"), root.join("b"));
    let run = |dir: &PathBuf, file: &str, more: &[&str]| {
        std::fs::create_dir_all(dir).unwrap();
        let out = dir.join(file);
        let mut args = vec!["figure", "comb", "periodogram", "--out", out.to_str().unwrap()];
        args.extend_from_slice(more);
        let done = cav(&args);
        assert!(done.status.success(), "{}", stderr(&done));
        stdout(&done)
    };
    let options = ["--tower", "2", "--preset", "paper-full", "--exec", "set duration 200"];
    let said = run(&a, "p.svg", &options);
    assert!(said.contains("periodogram of scene `comb`, preset paper-full"), "{said}");
    assert!(said.contains("p.csv") && said.contains("p.json"), "{said}");
    run(&b, "p.svg", &options);
    run(&a, "q.pdf", &["--size", "120x70", "--span", "0,0.2"]);
    run(&b, "q.pdf", &["--size", "120x70", "--span", "0,0.2"]);
    // The same commands twice: the same six files, byte for byte.
    let mut names: Vec<String> = std::fs::read_dir(&a)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["p.csv", "p.json", "p.svg", "q.csv", "q.json", "q.pdf"]);
    for name in &names {
        assert_eq!(std::fs::read(a.join(name)).unwrap(), std::fs::read(b.join(name)).unwrap(), "{name}");
    }
    // The files are what they say: an SVG of the preset's width, a PDF of the size asked for.
    let svg = std::fs::read_to_string(a.join("p.svg")).unwrap();
    assert!(svg.contains("width=\"178mm\" height=\"90mm\""), "{}", &svg[..200]);
    let pdf = std::fs::read(a.join("q.pdf")).unwrap();
    assert_eq!(cav_plot::pdf::check(&pdf).unwrap().media_box, [0.0, 0.0, 340.157, 198.425]);
    // The provenance carries the line that made it, with the edits a library name does not say.
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(a.join("p.json")).unwrap()).unwrap();
    assert_eq!(json["files"][0]["command"]["console"], "figure periodogram tower 2 as paper-full to p.svg");
    assert_eq!(json["scene"]["spec"]["duration"], 200.0);
    // Control: refusals, each with its reason, and nothing written.
    let c = root.join("c");
    std::fs::create_dir_all(&c).unwrap();
    let out = c.join("x.svg");
    let out = out.to_str().unwrap();
    for (args, why) in [
        (vec!["figure", "comb", "periodogram"], "--out"),
        (vec!["figure", "comb", "periodogram", "--out", "x.jpg"], "names no format"),
        (vec!["figure", "comb", "spectrum", "--out", out], "is not something a figure shows"),
        (vec!["figure", "comb", "periodogram", "--out", out, "--preset", "a4"], "is not a figure preset"),
        (vec!["figure", "comb", "periodogram", "--out", out, "--tower", "9"], "there is no tower 9"),
        (vec!["figure", "comb", "periodogram", "--out", out, "--size", "wide"], "is not a size"),
        (vec!["figure", "nowhere", "periodogram", "--out", out], "not a library scene"),
    ] {
        let done = cav(&args);
        assert!(!done.status.success() && stderr(&done).contains(why), "{args:?}: {}", stderr(&done));
    }
    assert_eq!(std::fs::read_dir(&c).unwrap().count(), 0);
    assert!(
        stdout(&cav(&["help"])).contains("figure <scene> <signal|periodogram|cadence|flight|view|paper>")
    );
}

#[test]
fn cli_replay_writes_the_bundle_and_the_figure_a_session_exported() {
    // A session at the command line exports a bundle and a figure and saves its journal; the
    // replay writes both again, into its own directory, the same bytes. (Found by the S2 demo:
    // the replay refused the bundle after a tenth of a second, and could not draw.)
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli-replay-exports");
    let _ = std::fs::remove_dir_all(&root);
    let (first, again) = (root.join("first"), root.join("again"));
    std::fs::create_dir_all(&first).unwrap();
    let at = |name: &str| first.join(name).to_string_lossy().replace('\\', "/");
    let script = format!(
        "load comb; set duration 4000; export bundle {}; figure periodogram tower 2 as paper-column to {}; \
         journal save {}",
        at("bundle"),
        at("fig.svg"),
        at("session.json")
    );
    let done = cav(&["exec", &script]);
    assert!(done.status.success(), "{}", stderr(&done));
    let journal = at("session.json");
    let done = cav(&["replay", &journal, "--out", again.to_str().unwrap()]);
    assert!(done.status.success(), "{}", stderr(&done));
    assert!(stdout(&done).contains("2 export(s) written into"), "{}", stdout(&done));
    for name in ["bundle/signal.npy", "bundle/manifest.json", "fig.svg", "fig.csv", "fig.json"] {
        let (a, b) = (std::fs::read(first.join(name)).unwrap(), std::fs::read(again.join(name)).unwrap());
        assert!(!a.is_empty() && a == b, "{name} differs between the session and its replay");
    }
    // Control: with no patience the bundle's signal is not there yet, the replay says which
    // command it stopped at, and nothing of it is written. Without --out nothing is written at all.
    let none = root.join("none");
    let done = cav(&["replay", &journal, "--out", none.to_str().unwrap(), "--patience", "0"]);
    assert!(!done.status.success());
    assert!(
        stderr(&done).contains("command 2") && stderr(&done).contains("still being computed"),
        "{}",
        stderr(&done)
    );
    assert!(!none.join("bundle").join("signal.npy").exists() && !none.join("fig.svg").exists());
    let done = cav(&["replay", &journal]);
    assert!(done.status.success() && stdout(&done).contains("not written (no --out)"), "{}", stdout(&done));
}

#[test]
fn cli_runs_a_scene_with_no_towers_and_a_mixed_array() {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli no towers");
    let _ = std::fs::remove_dir_all(&root);
    // No towers: a bundle of empty arrays, the tracks still there.
    let none = root.join("none");
    let done = cav(&["run", "no-towers", "--out", none.to_str().unwrap()]);
    assert!(done.status.success(), "{}", stderr(&done));
    assert!(stdout(&done).contains("0 tower(s), 0 shot(s) in all"), "{}", stdout(&done));
    let manifest = std::fs::read_to_string(none.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"towers\": 0"), "{manifest}");
    // A mixed array: each tower its own shots, the bundle ragged.
    let mixed = root.join("mixed");
    let done = cav(&["run", "mixed-array", "--out", mixed.to_str().unwrap(), "--exec", "set duration 20"]);
    assert!(done.status.success(), "{}", stderr(&done));
    let manifest = std::fs::read_to_string(mixed.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"shots_per_tower\": [\n    10,\n    4,\n    10\n  ]"), "{manifest}");
    // `get`, `set` and `ls` reach a tower's own instrument.
    let file = scratch("mixed.ron");
    let spec = cav(&["get", "mixed-array", "array.towers[1].instrument.half_sequence"]);
    assert_eq!(stdout(&spec).trim(), "2.5", "{}", stderr(&spec));
    std::fs::copy(mixed.join("scene.ron"), &file).unwrap();
    let set = cav(&["set", file.to_str().unwrap(), "array.towers[0].instrument", "{\"half_sequence\": 0.9}"]);
    assert!(set.status.success(), "{}", stderr(&set));
    let got = cav(&["get", file.to_str().unwrap(), "array.towers[0].instrument.half_sequence"]);
    assert_eq!(stdout(&got).trim(), "0.9");
    // Control: an override that cannot fly is refused, naming the tower.
    let bad = cav(&["set", file.to_str().unwrap(), "array.towers[0].instrument.cycle", "1"]);
    assert!(
        !bad.status.success() && stderr(&bad).contains("array.towers[0].instrument.cycle"),
        "{}",
        stderr(&bad)
    );
}

#[test]
fn cli_bench_crb_prints_table_and_shares() {
    let out_file = scratch("crb-table.md");
    let done = cav(&[
        "bench",
        "crb",
        "--draws",
        "1",
        "--preset",
        "aion10",
        "--y0",
        "8",
        "--coarse",
        "12",
        "--threads",
        "2",
    ]);
    assert!(done.status.success(), "{}", stderr(&done));
    let text = stdout(&done);
    assert!(text.contains("### AION-10") && text.contains("| 8 |"), "{text}");
    assert!(
        text.contains("# shares: bank ")
            && text.contains("Fisher+|log r|")
            && text.contains("MF+Gauss-Newton"),
        "{text}"
    );

    let written = cav(&[
        "bench",
        "crb",
        "--draws",
        "1",
        "--preset",
        "aion10",
        "--y0",
        "8",
        "--coarse",
        "12",
        "--threads",
        "2",
        "--out",
        out_file.to_str().unwrap(),
    ]);
    assert!(written.status.success(), "{}", stderr(&written));
    assert!(stdout(&written).starts_with("# crb:"), "{}", stdout(&written));
    let saved = std::fs::read_to_string(&out_file).unwrap();
    assert!(saved.contains("### AION-10") && saved.contains("# shares: bank "), "{saved}");

    // Controls: invalid draws, presets, distances and threads are refused without writing.
    let never = scratch("crb-never.md");
    for (args, expected) in [
        (vec!["bench", "crb", "--draws", "0", "--out", never.to_str().unwrap()], "--draws 0"),
        (vec!["bench", "crb", "--preset", "ligo", "--out", never.to_str().unwrap()], "--preset ligo"),
        (vec!["bench", "crb", "--y0", "-5", "--out", never.to_str().unwrap()], "--y0 -5"),
        (vec!["bench", "crb", "--threads", "0", "--out", never.to_str().unwrap()], "--threads 0"),
    ] {
        let bad = cav(&args);
        assert!(!bad.status.success() && stderr(&bad).contains(expected), "{args:?}: {}", stderr(&bad));
    }
    assert!(!never.exists());
}

#[test]
fn cli_debug_has_every_row_of_the_table() {
    // PR-I1 for the command line: every row's id is in `cav debug --help`, the table lists them
    // all as JSON, and the console line of each view and counter set runs under `cav exec`.
    let help = stdout(&cav(&["debug", "--help"]));
    let rows = cav_engine::debug::rows();
    let missing: Vec<&str> = rows.iter().map(|r| r.id.as_str()).filter(|id| !help.contains(id)).collect();
    assert!(missing.is_empty(), "ids missing from `cav debug --help`: {missing:?}");
    let listed: serde_json::Value =
        serde_json::from_str(&stdout(&cav(&["debug", "list", "--json"]))).unwrap();
    assert_eq!(listed["rows"].as_array().unwrap().len(), rows.len());
    assert_eq!(listed["schema"], "cav-debug/1");
    assert!(stdout(&cav(&["help"])).contains("debug <list|dump|show|profile>"));
    for row in rows.iter().filter(|r| !matches!(r.kind, cav_engine::debug::Kind::Profile(_))) {
        let out = cav(&["exec", &row.line]);
        assert!(out.status.success(), "`{}` failed: {}", row.line, stderr(&out));
    }
    // Control: an id that is not in the table is refused, with the nearest ids.
    let out = cav(&["exec", "debug show overlay.leaf_boundz on"]);
    assert!(!out.status.success() && stderr(&out).contains("overlay.leaf_bounds"), "{}", stderr(&out));
    let out = cav(&["debug", "dump", "counters.nothing"]);
    assert!(!out.status.success() && stderr(&out).contains("counters.read"), "{}", stderr(&out));
}

#[test]
fn cli_debug_dumps_counters_and_profiles_in_one_shot() {
    // A counter set after a scripted run: the engine's own commands are counted.
    let out = cav(&["debug", "dump", "counters.read", "--scene", "world-box", "--exec", "stats", "--json"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let dump: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!((dump["schema"].as_str(), dump["id"].as_str()), (Some("cav-debug/1"), Some("counters.read")));
    assert_eq!(dump["profiler"], "counters");
    assert!(dump["cap_bytes"].as_u64().unwrap() <= 8 * 1024);
    let text = stdout(&cav(&["debug", "dump", "counters.stream", "--scene", "world-box"]));
    assert!(text.lines().count() <= 10 && text.starts_with("cav-debug/1 counters.stream"), "{text}");

    // The one-shot profile: a summary of the commands run as one frame.
    let out = cav(&["debug", "profile", "--scene", "void", "--exec", "stats; get duration", "--json"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let summary: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(summary["schema"], "cav-profile/1");
    assert_eq!(summary["frames"]["n"], 3, "the load and each command are frames: {summary}");
    let text = stdout(&cav(&["debug", "profile", "--scene", "void", "--exec", "stats"]));
    assert!(text.starts_with("PROFILE ok frames=2") && text.lines().count() <= 40, "{text}");
    let tree = stdout(&cav(&["debug", "profile", "--scene", "void", "--span", "engine.apply"]));
    assert!(tree.starts_with("engine.apply in frame 0"), "{tree}");
    // Control: a command that fails is reported, and the profile still stops.
    let out = cav(&["debug", "profile", "--exec", "select tower 9"]);
    assert!(!out.status.success() && stderr(&out).contains("there is no tower 9"), "{}", stderr(&out));
}

#[test]
fn cli_audio_render_writes_bit_identical_wav_responds_to_physics_and_refuses_bad_inputs() {
    assert!(stdout(&cav(&["help"])).contains("audio render <scene> --out <file.wav>"));
    assert!(stdout(&cav(&["audio", "--help"])).contains("render <scene> --out <file.wav>"));

    let wav_a = scratch("audio-pass-a.wav");
    let wav_b = scratch("audio-pass-b.wav");
    let wav_mt = scratch("audio-pass-mt.wav");

    let run_a = cav(&["audio", "render", "pass", "--out", wav_a.to_str().unwrap(), "--duration", "0.25"]);
    assert!(run_a.status.success(), "{}", stderr(&run_a));
    assert!(
        stdout(&run_a).contains("12000 frames") && stdout(&run_a).contains("20.0 C / 70 % RH"),
        "{}",
        stdout(&run_a)
    );

    let run_b = cav(&["audio", "render", "pass", "--out", wav_b.to_str().unwrap(), "--duration", "0.25"]);
    assert!(run_b.status.success(), "{}", stderr(&run_b));

    let run_mt = cav(&[
        "audio",
        "render",
        "pass",
        "--out",
        wav_mt.to_str().unwrap(),
        "--duration",
        "0.25",
        "--threads",
        "4",
    ]);
    assert!(run_mt.status.success(), "{}", stderr(&run_mt));

    let bytes_a = std::fs::read(&wav_a).unwrap();
    let bytes_b = std::fs::read(&wav_b).unwrap();
    let bytes_mt = std::fs::read(&wav_mt).unwrap();

    // 44-byte RIFF/WAVE PCM-24 header + 12 000 stereo frames * 6 bytes/frame = 72 044 bytes.
    assert_eq!(bytes_a.len(), 44 + 12_000 * 6);
    assert_eq!(&bytes_a[0..4], b"RIFF");
    assert_eq!(&bytes_a[8..12], b"WAVE");
    assert_eq!(u16::from_le_bytes([bytes_a[20], bytes_a[21]]), 1, "PCM format tag");
    assert_eq!(u16::from_le_bytes([bytes_a[22], bytes_a[23]]), 2, "stereo channels");
    assert_eq!(
        u32::from_le_bytes([bytes_a[24], bytes_a[25], bytes_a[26], bytes_a[27]]),
        48_000,
        "48 kHz sample rate"
    );
    assert_eq!(u16::from_le_bytes([bytes_a[34], bytes_a[35]]), 24, "24-bit PCM");
    assert!(bytes_a[44..].iter().any(|&b| b != 0), "moving pass scene must render non-zero audio");

    // SA-7 CLI gate: byte-for-byte identical across separate process runs and 1 vs 4 worker threads.
    assert_eq!(bytes_a, bytes_b, "two CLI runs must produce bit-identical WAV bytes");
    assert_eq!(bytes_a, bytes_mt, "1-thread vs 4-thread CLI render must be bit-identical");

    // Physics sensitivity controls: changing ISO 9613-1 relative humidity or camera listener yaw
    // must change the rendered binaural WAV bytes.
    let wav_dry = scratch("audio-pass-dry.wav");
    let run_dry = cav(&[
        "audio",
        "render",
        "pass",
        "--out",
        wav_dry.to_str().unwrap(),
        "--duration",
        "0.25",
        "--humidity",
        "15",
    ]);
    assert!(run_dry.status.success(), "{}", stderr(&run_dry));
    assert_ne!(bytes_a, std::fs::read(&wav_dry).unwrap(), "ISO 9613-1 RH must alter waveform");

    let wav_north = scratch("audio-pass-north.wav");
    let run_north = cav(&[
        "audio",
        "render",
        "pass",
        "--out",
        wav_north.to_str().unwrap(),
        "--duration",
        "0.25",
        "--exec",
        "view north",
    ]);
    assert!(run_north.status.success(), "{}", stderr(&run_north));
    assert_ne!(
        bytes_a,
        std::fs::read(&wav_north).unwrap(),
        "rotating listener camera must alter binaural ITD/ILD"
    );

    // HRTF FIR spatialisation (`--panning hrtf`) is bit-identical across 1 vs 4 threads and differs
    // from the Woodworth head-shadow shelf fallback.
    let wav_hrtf_1 = scratch("audio-pass-hrtf-1.wav");
    let wav_hrtf_4 = scratch("audio-pass-hrtf-4.wav");
    let run_hrtf_1 = cav(&[
        "audio",
        "render",
        "pass",
        "--out",
        wav_hrtf_1.to_str().unwrap(),
        "--duration",
        "0.25",
        "--panning",
        "hrtf",
    ]);
    assert!(run_hrtf_1.status.success(), "{}", stderr(&run_hrtf_1));
    let run_hrtf_4 = cav(&[
        "audio",
        "render",
        "pass",
        "--out",
        wav_hrtf_4.to_str().unwrap(),
        "--duration",
        "0.25",
        "--panning",
        "hrtf",
        "--threads",
        "4",
    ]);
    assert!(run_hrtf_4.status.success(), "{}", stderr(&run_hrtf_4));
    let hrtf_bytes = std::fs::read(&wav_hrtf_1).unwrap();
    assert_eq!(hrtf_bytes, std::fs::read(&wav_hrtf_4).unwrap(), "HRTF 1-thread vs 4-thread byte identity");
    assert_ne!(bytes_a, hrtf_bytes, "200-tap SADIE II HRTF FIR must differ from 3-band Woodworth shelf");

    // Empty scene (`void`, 0 bodies) renders a valid silent WAV without error.
    let wav_void = scratch("audio-void.wav");
    let run_void =
        cav(&["audio", "render", "void", "--out", wav_void.to_str().unwrap(), "--duration", "0.1"]);
    assert!(run_void.status.success(), "{}", stderr(&run_void));
    let void_bytes = std::fs::read(&wav_void).unwrap();
    assert_eq!(void_bytes.len(), 44 + 4_800 * 6);
    assert!(void_bytes[44..].iter().all(|&b| b == 0));

    // Flagged non-open `.cavhrtf` header (`0x80` = `CIPIC`) and crafted out-of-range `tap_scale = 1e200`
    // (`I-3`) are both refused by `--hrtf` before writing any `.wav` file.
    let flagged_hrtf = scratch("flagged-cipic.cavhrtf");
    let mut bad_hdr = [0u8; 32];
    bad_hdr[0..4].copy_from_slice(b"CAVH");
    bad_hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
    bad_hdr[6] = 0x80; // CIPIC flagged wire code
    bad_hdr[7] = 1;
    std::fs::write(&flagged_hrtf, bad_hdr).unwrap();

    let crafted_scale_hrtf = scratch("crafted-huge-scale.cavhrtf");
    let mut huge_scale_bytes = cav_audio::DEFAULT_HRTF_BYTES.to_vec();
    huge_scale_bytes[22..30].copy_from_slice(&1.0e200f64.to_le_bytes());
    std::fs::write(&crafted_scale_hrtf, huge_scale_bytes).unwrap();

    // Refusal controls: malformed arguments fail non-zero and leave no output file behind.
    let never = scratch("audio-never.wav");
    let bad_ext = scratch("audio-never.png");
    for (args, expected) in [
        (vec!["audio", "bogus"], "is not an audio command"),
        (vec!["audio", "render", "pass"], "needs --out"),
        (vec!["audio", "render", "pass", "--out", bad_ext.to_str().unwrap()], "must be a `.wav` file"),
        (vec!["audio", "render", "no_such_scene", "--out", never.to_str().unwrap()], "no_such_scene"),
        (
            vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--duration", "0"],
            "--duration 0",
        ),
        (
            vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--duration", "500"],
            "--duration 500",
        ),
        (
            vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--humidity", "150"],
            "invalid air medium",
        ),
        (
            vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--temperature", "-200"],
            "invalid air medium",
        ),
        (
            vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--panning", "hrtf-sofa"],
            "--panning hrtf-sofa",
        ),
        (
            vec![
                "audio",
                "render",
                "pass",
                "--out",
                never.to_str().unwrap(),
                "--panning",
                "hrtf",
                "--hrtf",
                flagged_hrtf.to_str().unwrap(),
            ],
            "CIPIC",
        ),
        (
            vec![
                "audio",
                "render",
                "pass",
                "--out",
                never.to_str().unwrap(),
                "--panning",
                "hrtf",
                "--hrtf",
                crafted_scale_hrtf.to_str().unwrap(),
            ],
            "tap_scale must be finite and in (0, 1000]",
        ),
        (vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--threads", "0"], "--threads 0"),
        (vec!["audio", "render", "pass", "--out", never.to_str().unwrap(), "--rung", "r9"], "--rung r9"),
    ] {
        let bad = cav(&args);
        assert!(!bad.status.success() && stderr(&bad).contains(expected), "{args:?}: {}", stderr(&bad));
    }
    assert!(!never.exists() && !bad_ext.exists());

    // R2 CLI (`TASK-S31-05`): bit-identical across runs & thread counts, and alters bytes relative
    // to R1 on an occluded world scene created in-test.
    let walled_scene = scratch("audio-walled-r2.ron");
    let mut walled_spec = cav_sim::dev::pass();
    let cam_view = cav_sim::ViewSpec::home(&walled_spec);
    let (to_eye, _, _) = cam_view.basis();
    let cam_pos = [
        cam_view.target[0] + cam_view.distance * to_eye[0],
        cam_view.target[1] + cam_view.distance * to_eye[1],
        cam_view.target[2] + cam_view.distance * to_eye[2],
    ];
    let resolved_pass = walled_spec.resolved().unwrap();
    let body_pos =
        cav_sim::Poses::try_new(&resolved_pass).unwrap().pose(0, cav_core::time::Time::ZERO).position;
    let mid =
        [0.5 * (cam_pos[0] + body_pos.x), 0.5 * (cam_pos[1] + body_pos.y), 0.5 * (cam_pos[2] + body_pos.z)];
    let concrete = cav_sim::materials::find(&walled_spec.materials, "concrete").cloned().unwrap();
    walled_spec.world = Some(cav_sim::world::WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![concrete],
        pieces: vec![cav_sim::world::PieceSpec {
            label: "wall".to_owned(),
            material: 0,
            kind: cav_sim::world::PieceKind::Box { centre: mid, size: [6.0, 6.0, 6.0] },
        }],
        stream: cav_sim::world::StreamSpec::default(),
        read: cav_sim::world::WorldReadSpec::default(),
        lod: cav_sim::world::LodSpec::default(),
        base: cav_sim::world::BaseSpec::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    });
    std::fs::write(&walled_scene, walled_spec.to_ron()).unwrap();

    let wav_r1 = scratch("audio-walled-r1.wav");
    let wav_r2_a = scratch("audio-walled-r2-a.wav");
    let wav_r2_b = scratch("audio-walled-r2-b.wav");
    let out_r1 = cav(&[
        "audio",
        "render",
        walled_scene.to_str().unwrap(),
        "--out",
        wav_r1.to_str().unwrap(),
        "--rung",
        "r1",
        "--duration",
        "0.25",
    ]);
    assert!(out_r1.status.success(), "{}", stderr(&out_r1));
    let out_r2_a = cav(&[
        "audio",
        "render",
        walled_scene.to_str().unwrap(),
        "--out",
        wav_r2_a.to_str().unwrap(),
        "--rung",
        "r2",
        "--duration",
        "0.25",
        "--threads",
        "1",
    ]);
    assert!(out_r2_a.status.success(), "{}", stderr(&out_r2_a));
    assert!(stdout(&out_r2_a).contains("R2 (rays="), "{}", stdout(&out_r2_a));
    let out_r2_b = cav(&[
        "audio",
        "render",
        walled_scene.to_str().unwrap(),
        "--out",
        wav_r2_b.to_str().unwrap(),
        "--rung",
        "r2",
        "--duration",
        "0.25",
        "--threads",
        "2",
    ]);
    assert!(out_r2_b.status.success(), "{}", stderr(&out_r2_b));

    let bytes_r1 = std::fs::read(&wav_r1).unwrap();
    let bytes_r2_a = std::fs::read(&wav_r2_a).unwrap();
    let bytes_r2_b = std::fs::read(&wav_r2_b).unwrap();
    assert_eq!(bytes_r2_a, bytes_r2_b, "R2 CLI WAV must be bit-identical across threads");
    assert_ne!(bytes_r1, bytes_r2_a, "R2 occlusion must alter WAV bytes vs R1 on walled scene");
}

#[test]
fn cli_audio_render_r3_room_reverb_determinism_and_contrast() {
    // R3 CLI (`TASK-S31-06`): single-chunk closed reverberant room (`[0..7.75] × [0..7.75] × [0..5.25]`)
    // with the camera placed inside via `--exec` produces bit-identical WAV bytes across threads
    // and alters bytes relative to R2.
    let mut room_spec = cav_sim::dev::pass();
    room_spec.bodies = vec![cav_sim::BodySpec::point("bell", 5.0, [2.5, 2.5, 2.5])];
    let concrete_r3 = cav_sim::materials::find(&room_spec.materials, "concrete").cloned().unwrap();
    room_spec.world = Some(cav_sim::world::WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![concrete_r3],
        pieces: vec![
            cav_sim::world::PieceSpec {
                label: "floor".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box {
                    centre: [3.875, 3.875, 0.25],
                    size: [7.75, 7.75, 0.5],
                },
            },
            cav_sim::world::PieceSpec {
                label: "ceiling".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [3.875, 3.875, 5.0], size: [7.75, 7.75, 0.5] },
            },
            cav_sim::world::PieceSpec {
                label: "wall_n".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [3.875, 7.5, 2.625], size: [7.75, 0.5, 5.25] },
            },
            cav_sim::world::PieceSpec {
                label: "wall_s".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box {
                    centre: [3.875, 0.25, 2.625],
                    size: [7.75, 0.5, 5.25],
                },
            },
            cav_sim::world::PieceSpec {
                label: "wall_e".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [7.5, 3.875, 2.625], size: [0.5, 7.75, 5.25] },
            },
            cav_sim::world::PieceSpec {
                label: "wall_w".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box {
                    centre: [0.25, 3.875, 2.625],
                    size: [0.5, 7.75, 5.25],
                },
            },
        ],
        stream: cav_sim::world::StreamSpec::default(),
        read: cav_sim::world::WorldReadSpec::default(),
        lod: cav_sim::world::LodSpec::default(),
        base: cav_sim::world::BaseSpec::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    });
    let room_scene = scratch("audio-room-r3.ron");
    std::fs::write(&room_scene, room_spec.to_ron()).unwrap();
    let wav_room_r2 = scratch("audio-room-r2.wav");
    let wav_room_r3_a = scratch("audio-room-r3-a.wav");
    let wav_room_r3_b = scratch("audio-room-r3-b.wav");
    let out_rr2 = cav(&[
        "audio",
        "render",
        room_scene.to_str().unwrap(),
        "--out",
        wav_room_r2.to_str().unwrap(),
        "--exec",
        "camera 3.5 3.5 2.5 0 0 0.5",
        "--rung",
        "r2",
        "--duration",
        "0.25",
    ]);
    assert!(out_rr2.status.success(), "{}", stderr(&out_rr2));
    let out_rr3_a = cav(&[
        "audio",
        "render",
        room_scene.to_str().unwrap(),
        "--out",
        wav_room_r3_a.to_str().unwrap(),
        "--exec",
        "camera 3.5 3.5 2.5 0 0 0.5",
        "--rung",
        "r3",
        "--duration",
        "0.25",
        "--threads",
        "1",
    ]);
    assert!(out_rr3_a.status.success(), "{}", stderr(&out_rr3_a));
    assert!(stdout(&out_rr3_a).contains("R3 (rays="), "{}", stdout(&out_rr3_a));
    let out_rr3_b = cav(&[
        "audio",
        "render",
        room_scene.to_str().unwrap(),
        "--out",
        wav_room_r3_b.to_str().unwrap(),
        "--exec",
        "camera 3.5 3.5 2.5 0 0 0.5",
        "--rung",
        "r3",
        "--duration",
        "0.25",
        "--threads",
        "2",
    ]);
    assert!(out_rr3_b.status.success(), "{}", stderr(&out_rr3_b));
    let bytes_rr2 = std::fs::read(&wav_room_r2).unwrap();
    let bytes_rr3_a = std::fs::read(&wav_room_r3_a).unwrap();
    let bytes_rr3_b = std::fs::read(&wav_room_r3_b).unwrap();
    assert_eq!(bytes_rr3_a, bytes_rr3_b, "R3 CLI WAV must be bit-identical across threads");
    assert_ne!(
        bytes_rr2,
        bytes_rr3_a,
        "R3 FDN reverb must alter WAV bytes vs R2 in a room: {}",
        stdout(&out_rr3_a)
    );
}

#[test]
fn cli_audio_render_r3_r4_echo_and_r4_diffraction_flag() {
    // Open-air wall + intervening barrier (`TASK-S31-07`):
    // Wall at x = 12 m (`[12..13] × [-12..12] × [-2..10]`), barrier at x = 6 m (`[6..6.5] × [-2..2] × [-2..4]`),
    // source at (3, 0, 2), camera at (3, 6, 2) looking at (12, 3, 2).
    // R3/R4 without --r4-diffraction sees 0 unoccluded reflection taps (leg 2 blocked);
    // R4 with --r4-diffraction finds the diffracted reflection tap (`r4_diff >= 1`) deterministically across threads.
    let mut spec = cav_sim::dev::pass();
    spec.bodies = vec![cav_sim::BodySpec::point("bell", 5.0, [3.0, 0.0, 2.0])];
    let concrete = cav_sim::materials::find(&spec.materials, "concrete").cloned().unwrap();
    spec.world = Some(cav_sim::world::WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![concrete],
        pieces: vec![
            cav_sim::world::PieceSpec {
                label: "wall".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [12.5, 0.0, 4.0], size: [1.0, 24.0, 12.0] },
            },
            cav_sim::world::PieceSpec {
                label: "barrier".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [6.25, 0.0, 1.0], size: [0.5, 4.0, 6.0] },
            },
        ],
        stream: cav_sim::world::StreamSpec::default(),
        read: cav_sim::world::WorldReadSpec::default(),
        lod: cav_sim::world::LodSpec::default(),
        base: cav_sim::world::BaseSpec::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    });
    let scene_path = scratch("audio-echo-r4.ron");
    std::fs::write(&scene_path, spec.to_ron()).unwrap();
    let wav_r4_off = scratch("audio-echo-r4-off.wav");
    let wav_r4_on_1 = scratch("audio-echo-r4-on-1.wav");
    let wav_r4_on_2 = scratch("audio-echo-r4-on-2.wav");

    let out_off = cav(&[
        "audio",
        "render",
        scene_path.to_str().unwrap(),
        "--out",
        wav_r4_off.to_str().unwrap(),
        "--exec",
        "camera 3 6 2 12 3 2",
        "--rung",
        "r4",
        "--panning",
        "hrtf",
        "--duration",
        "0.15",
    ]);
    assert!(out_off.status.success(), "{}", stderr(&out_off));
    assert!(stdout(&out_off).contains("r4_diff=0"), "{}", stdout(&out_off));

    let out_on_1 = cav(&[
        "audio",
        "render",
        scene_path.to_str().unwrap(),
        "--out",
        wav_r4_on_1.to_str().unwrap(),
        "--exec",
        "camera 3 6 2 12 3 2",
        "--rung",
        "r4",
        "--r4-diffraction",
        "--panning",
        "hrtf",
        "--duration",
        "0.15",
        "--threads",
        "1",
    ]);
    assert!(out_on_1.status.success(), "{}", stderr(&out_on_1));
    assert!(!stdout(&out_on_1).contains("r4_diff=0"), "{}", stdout(&out_on_1));

    let out_on_2 = cav(&[
        "audio",
        "render",
        scene_path.to_str().unwrap(),
        "--out",
        wav_r4_on_2.to_str().unwrap(),
        "--exec",
        "camera 3 6 2 12 3 2",
        "--rung",
        "r4",
        "--r4-diffraction",
        "--panning",
        "hrtf",
        "--duration",
        "0.15",
        "--threads",
        "2",
    ]);
    assert!(out_on_2.status.success(), "{}", stderr(&out_on_2));

    let b_off = std::fs::read(&wav_r4_off).unwrap();
    let b_on_1 = std::fs::read(&wav_r4_on_1).unwrap();
    let b_on_2 = std::fs::read(&wav_r4_on_2).unwrap();
    assert_eq!(b_on_1, b_on_2, "R4 CLI WAV must be bit-identical across threads");
    assert_ne!(b_off, b_on_1, "--r4-diffraction must alter WAV bytes when barrier blocks reflection leg");

    // Flat 40 m wall echo scene: R3 (`--threads 1` vs `2`) emits deterministic WAV with `echo_taps=1`
    // and differs from R1.
    let mut wall_spec = cav_sim::dev::pass();
    wall_spec.bodies = vec![cav_sim::BodySpec::point("bell", 5.0, [0.0, 0.0, 2.0])];
    let concrete_w = cav_sim::materials::find(&wall_spec.materials, "concrete").cloned().unwrap();
    wall_spec.world = Some(cav_sim::world::WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![concrete_w],
        pieces: vec![cav_sim::world::PieceSpec {
            label: "wall_40m".to_owned(),
            material: 0,
            kind: cav_sim::world::PieceKind::Box { centre: [40.5, 0.0, 2.0], size: [1.0, 40.0, 24.0] },
        }],
        stream: cav_sim::world::StreamSpec::default(),
        read: cav_sim::world::WorldReadSpec::default(),
        lod: cav_sim::world::LodSpec::default(),
        base: cav_sim::world::BaseSpec::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    });
    let wall_scene = scratch("audio-echo-40m.ron");
    std::fs::write(&wall_scene, wall_spec.to_ron()).unwrap();
    let wav_w_r1 = scratch("audio-echo-40m-r1.wav");
    let wav_w_r3_1 = scratch("audio-echo-40m-r3-1.wav");
    let wav_w_r3_2 = scratch("audio-echo-40m-r3-2.wav");

    let out_w_r1 = cav(&[
        "audio",
        "render",
        wall_scene.to_str().unwrap(),
        "--out",
        wav_w_r1.to_str().unwrap(),
        "--exec",
        "camera 0 0 2 40 0 2",
        "--rung",
        "r1",
        "--duration",
        "0.30",
    ]);
    assert!(out_w_r1.status.success(), "{}", stderr(&out_w_r1));
    let out_w_r3_1 = cav(&[
        "audio",
        "render",
        wall_scene.to_str().unwrap(),
        "--out",
        wav_w_r3_1.to_str().unwrap(),
        "--exec",
        "camera 0 0 2 40 0 2",
        "--rung",
        "r3",
        "--duration",
        "0.30",
        "--threads",
        "1",
    ]);
    assert!(out_w_r3_1.status.success(), "{}", stderr(&out_w_r3_1));
    assert!(stdout(&out_w_r3_1).contains("echo_taps=1"), "{}", stdout(&out_w_r3_1));
    let out_w_r3_2 = cav(&[
        "audio",
        "render",
        wall_scene.to_str().unwrap(),
        "--out",
        wav_w_r3_2.to_str().unwrap(),
        "--exec",
        "camera 0 0 2 40 0 2",
        "--rung",
        "r3",
        "--duration",
        "0.30",
        "--threads",
        "2",
    ]);
    assert!(out_w_r3_2.status.success(), "{}", stderr(&out_w_r3_2));
    let bw1 = std::fs::read(&wav_w_r1).unwrap();
    let bw3_1 = std::fs::read(&wav_w_r3_1).unwrap();
    let bw3_2 = std::fs::read(&wav_w_r3_2).unwrap();
    assert_eq!(bw3_1, bw3_2, "R3 40m echo WAV must be bit-identical across threads");
    assert_ne!(bw1, bw3_1, "R3 40m echo WAV must differ from R1");
}
