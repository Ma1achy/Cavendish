//! `cav mcp` spoken to as an agent's client would: JSON-RPC over the process's stdin and stdout.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Client {
    /// Starts the server and completes the MCP handshake.
    fn start() -> (Self, Value) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_cav"))
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("cav mcp starts");
        let stdin = child.stdin.take();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut client = Self { child, stdin, stdout, next_id: 1 };
        let hello = client.request(
            "initialize",
            json!({ "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": { "name": "cav-test", "version": "0" } }),
        );
        client.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
        (client, hello)
    }

    fn send(&mut self, message: &Value) {
        let stdin = self.stdin.as_mut().expect("the session is open");
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    }

    /// Sends a request and returns the whole response with the matching id.
    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
        loop {
            let mut line = String::new();
            let read = self.stdout.read_line(&mut line).unwrap();
            assert!(read > 0, "the server closed its output while `{method}` was waiting");
            // Standard output is the protocol: every line must be a JSON-RPC message.
            let message: Value =
                serde_json::from_str(&line).unwrap_or_else(|e| panic!("not JSON on stdout: {e}: {line}"));
            assert_eq!(message["jsonrpc"], "2.0", "{line}");
            if message["id"] == id {
                return message;
            }
        }
    }

    /// Calls a tool; returns `(is_error, content blocks)`.
    fn call(&mut self, tool: &str, arguments: Value) -> (bool, Vec<Value>) {
        let response = self.request("tools/call", json!({ "name": tool, "arguments": arguments }));
        let result = &response["result"];
        assert!(result.is_object(), "`{tool}` got no result: {response}");
        (result["isError"] == true, result["content"].as_array().cloned().unwrap_or_default())
    }

    /// Calls a tool that answers with text and must succeed.
    fn text(&mut self, tool: &str, arguments: Value) -> String {
        let (is_error, content) = self.call(tool, arguments);
        assert!(!is_error, "`{tool}` failed: {content:?}");
        content[0]["text"].as_str().expect("a text block").to_owned()
    }

    /// Closes the session and waits for the server to exit cleanly.
    fn finish(mut self) {
        drop(self.stdin.take());
        let status = self.child.wait().unwrap();
        assert!(status.success(), "cav mcp exited with {status}");
    }
}

#[test]
fn mcp_answers_scene_schema() {
    let (mut client, hello) = Client::start();
    assert_eq!(hello["result"]["serverInfo"]["name"], "cavendish");
    assert!(hello["result"]["capabilities"]["tools"].is_object(), "{hello}");

    let schema: Value =
        serde_json::from_str(&client.text("scene_schema", json!({}))).expect("the schema is JSON");
    assert_eq!(schema, cav_sim::SceneSpec::schema(), "the tool answers with the spec's own schema");
    assert_eq!(schema["properties"]["duration"]["description"], "Length of the timeline, seconds.");
    // Control: the comparison is against the real schema, which is not empty and not another type's.
    assert_eq!(schema["title"], "SceneSpec");
    assert!(schema["properties"].as_object().unwrap().len() >= 7);
    client.finish();
}

/// G3 (`fields`). Criterion: the tool's pages are the reference, every page at most 16 fields and
/// the whole reference more than one page (paged, not truncated); a named field comes back whole;
/// a wrong name is an error whose text is the typed JSON of F4 (`unknown_field`, `phase` nearest).
/// Control: the first page alone is not the whole reference.
#[test]
fn mcp_fields_pages_the_reference_and_types_its_errors() {
    let (mut client, _) = Client::start();
    let first: Value = serde_json::from_str(&client.text("fields", json!({}))).unwrap();
    let pages = first["pages"].as_u64().unwrap();
    assert!(pages > 1, "the control: one page would hold the whole reference");
    let mut names = Vec::new();
    for page in 1..=pages {
        let answer: Value = serde_json::from_str(&client.text("fields", json!({ "page": page }))).unwrap();
        assert!(answer["fields"].as_array().unwrap().len() <= 16);
        names.extend(
            answer["fields"].as_array().unwrap().iter().map(|f| f["qualified"].as_str().unwrap().to_owned()),
        );
    }
    let expected: Vec<String> =
        cav_data::fields::REFERENCE.iter().map(cav_data::fields::Field::qualified).collect();
    assert_eq!(names, expected);
    assert!(first["fields"].as_array().unwrap().len() < expected.len(), "the first page is not everything");

    let named: Value =
        serde_json::from_str(&client.text("fields", json!({ "names": ["phase", "tracks.position@ref"] })))
            .unwrap();
    assert_eq!(named["fields"][0]["role"], "observable");
    assert_eq!(named["fields"][1]["unit"], "m");

    let (is_error, content) = client.call("fields", json!({ "names": ["phse"] }));
    assert!(is_error);
    let error: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(error["error"]["code"], "unknown_field");
    assert_eq!(error["error"]["evidence"]["nearest"], "phase");
    assert_eq!(error["error"]["evidence"]["table"], "shots");
    let (is_error, _) = client.call("fields", json!({ "table": "shot" }));
    assert!(is_error);
    client.finish();
}

#[test]
fn mcp_lists_its_tools_with_their_arguments() {
    let (mut client, _) = Client::start();
    let listed = client.request("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().expect("a list of tools");
    let mut names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "command",
            "debug_view",
            "fields",
            "figure",
            "log",
            "profile_counters",
            "profile_diff",
            "profile_span",
            "profile_start",
            "profile_stop",
            "profile_summary",
            "render_view",
            "scene_get",
            "scene_load",
            "scene_ls",
            "scene_schema",
            "scene_set"
        ]
    );
    for tool in tools {
        assert!(tool["description"].as_str().is_some_and(|d| d.len() > 20), "{tool}");
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
    }
    // Arguments are documented from the doc comments.
    let load = tools.iter().find(|t| t["name"] == "scene_load").unwrap();
    assert!(
        load["inputSchema"]["properties"]["scene"]["description"]
            .as_str()
            .unwrap()
            .contains("library scene name")
    );
    // A scene is named or given whole, so neither argument is required on its own; the tool
    // refuses a call with neither or both (`mcp_sets_lists_and_loads_inline`).
    assert!(load["inputSchema"]["properties"]["spec"]["description"].as_str().unwrap().contains("inline"));
    assert!(load["inputSchema"]["required"].as_array().is_none_or(Vec::is_empty));
    let set = tools.iter().find(|t| t["name"] == "scene_set").unwrap();
    assert_eq!(set["inputSchema"]["required"], json!(["path", "value"]));
    client.finish();
}

#[test]
fn mcp_tools_drive_the_engine() {
    let (mut client, _) = Client::start();
    // The session starts on the default scene.
    assert_eq!(client.text("scene_get", json!({ "path": "name" })), "\"room\"");

    let stats: Value =
        serde_json::from_str(&client.text("scene_load", json!({ "scene": "infinite-floor" }))).unwrap();
    assert_eq!(
        (stats["scene"].as_str(), stats["floor"].as_bool(), stats["room"].as_bool()),
        (Some("infinite-floor"), Some(true), Some(false))
    );
    let floor: Value = serde_json::from_str(&client.text("scene_get", json!({ "path": "floor" }))).unwrap();
    assert_eq!(floor, json!({ "height": 0.0, "kind": "HalfSpace", "density": 2400.0 }));
    let whole: Value = serde_json::from_str(&client.text("scene_get", json!({}))).unwrap();
    assert_eq!(whole["array"]["towers"].as_array().unwrap().len(), 5);

    // Commands are the console's; the state persists between calls, as one session.
    assert_eq!(
        client.text("command", json!({ "line": "panes 2; view top @2; select tower 3; seek 1.25" })),
        "panes 2\nview top @2\nselect tower 3\nseek 1.25"
    );
    let stats: Value = serde_json::from_str(&client.text("command", json!({ "line": "stats" }))).unwrap();
    assert_eq!(
        (stats["panes"].as_u64(), stats["time"].as_f64(), stats["journal"].as_u64()),
        (Some(2), Some(1.25), Some(5))
    );
    // The same session through the library reaches the same state: MCP is not a second engine.
    let mut engine = cav_engine::Engine::new();
    engine.run_script("load infinite-floor; panes 2; view top @2; select tower 3; seek 1.25").unwrap();
    assert_eq!(stats["digest"], engine.digest());

    // Refusals come back as tool errors that say why, change nothing, and are in the log.
    let (is_error, content) = client.call("command", json!({ "line": "select tower 9" }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("there is no tower 9"), "{content:?}");
    let (is_error, content) = client.call("scene_load", json!({ "scene": "nowhere" }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("not a library scene"), "{content:?}");
    let (is_error, content) = client.call("scene_get", json!({ "path": "array.tower" }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("has no field `tower`"), "{content:?}");
    let after: Value = serde_json::from_str(&client.text("command", json!({ "line": "stats" }))).unwrap();
    assert_eq!(after["digest"], stats["digest"], "the refused calls changed nothing");
    let errors = client.text("log", json!({ "level": "error" }));
    assert_eq!(
        errors.lines().count(),
        2,
        "the two refused commands are logged (the failed query is not a command): {errors}"
    );
    assert!(errors.contains("there is no tower 9"));
    let (is_error, _) = client.call("log", json!({ "level": "loud" }));
    assert!(is_error);

    // A tool that does not exist is a protocol error, not a silent success.
    let unknown = client.request("tools/call", json!({ "name": "frobnicate", "arguments": {} }));
    assert!(unknown["error"].is_object() || unknown["result"]["isError"] == true, "{unknown}");
    client.finish();
}

#[test]
fn gpu_mcp_render_view_returns_a_png() {
    use base64::Engine as _;
    let (mut client, _) = Client::start();
    client.text("command", json!({ "line": "style flat; view top; proj ortho" }));
    let picture = |client: &mut Client, arguments: Value| {
        let (is_error, content) = client.call("render_view", arguments);
        assert!(!is_error, "{content:?}");
        assert_eq!(content[0]["type"], "image");
        assert_eq!(content[0]["mimeType"], "image/png");
        let bytes =
            base64::engine::general_purpose::STANDARD.decode(content[0]["data"].as_str().unwrap()).unwrap();
        cav_render::decode_png(&bytes).expect("a PNG")
    };
    let (rgba, size) = picture(&mut client, json!({ "width": 400, "height": 300 }));
    assert_eq!(size, [400, 300]);
    // From above, orthographic: tower 1 stands at the centre of the picture, in its own colour.
    let centre = ((150 * 400 + 200) * 4) as usize;
    let found = (0..3).all(|c| rgba[centre + c].abs_diff(cav_render::tower_srgb(0)[c]) <= 40);
    assert!(found, "the centre pixel is {:?}", &rgba[centre..centre + 3]);
    assert_eq!(&rgba[..3], &cav_render::BACKGROUND_SRGB, "the corner is background");

    // The picture follows the engine: load the void and the room's floor is gone from the same pixel.
    let floor_pixel = ((100 * 400 + 150) * 4) as usize;
    assert_ne!(
        &rgba[floor_pixel..floor_pixel + 3],
        &cav_render::BACKGROUND_SRGB,
        "the room's floor is drawn"
    );
    client.text("scene_load", json!({ "scene": "void" }));
    let (rgba, _) = picture(&mut client, json!({ "width": 400, "height": 300 }));
    assert_eq!(
        &rgba[floor_pixel..floor_pixel + 3],
        &cav_render::BACKGROUND_SRGB,
        "the void has no floor there"
    );

    // Defaults, and refusals.
    let (_, size) = picture(&mut client, json!({}));
    assert_eq!(size, [960, 600]);
    let (is_error, content) = client.call("render_view", json!({ "width": 0, "height": 10 }));
    assert!(
        is_error && content[0]["text"].as_str().unwrap().contains("each side is 1 to 4096"),
        "{content:?}"
    );
    // A viewport the figure does not show is refused, saying how many it has. (S20 raised the
    // engine's cap to twelve kept views, so pane 9 is below the cap; it is still not shown, and
    // the refusal is `Session::render_png`'s. The number stays 9: below the cap is the case that
    // was let through.)
    let (is_error, content) = client.call("render_view", json!({ "pane": 9 }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("the figure has 1"), "{content:?}");
    let log = client.text("log", json!({ "text": "render_view" }));
    assert!(log.contains("400 × 300 px") && log.contains("no pane 9"), "{log}");
    // Control: a pane the figure does show is drawn, the second of two.
    client.text("command", json!({ "line": "panes 2" }));
    let (_, size) = picture(&mut client, json!({ "pane": 2, "width": 64, "height": 48 }));
    assert_eq!(size, [64, 48]);
    client.finish();
}

#[test]
fn gpu_mcp_render_view_draws_a_plot_pane() {
    use base64::Engine as _;
    let (mut client, _) = Client::start();
    client.text("scene_load", json!({ "scene": "comb" }));
    client.text("command", json!({ "line": "panes 2" }));
    let picture = |client: &mut Client, pane: u32| {
        let (is_error, content) =
            client.call("render_view", json!({ "pane": pane, "width": 640, "height": 400 }));
        assert!(!is_error, "{content:?}");
        let bytes =
            base64::engine::general_purpose::STANDARD.decode(content[0]["data"].as_str().unwrap()).unwrap();
        cav_render::decode_png(&bytes).expect("a PNG").0
    };
    // How many pixels are near a colour: the comb's blue, which nothing in the scene is.
    let near = |rgba: &[u8], colour: [u8; 3]| {
        rgba.as_chunks::<4>().0.iter().filter(|p| (0..3).all(|c| p[c].abs_diff(colour[c]) <= 30)).count()
    };
    let blue = [0x5a, 0xb4, 0xff];
    let scene = picture(&mut client, 2);
    client.text("command", json!({ "line": "show periodogram @2" }));
    let spectrum = picture(&mut client, 2);
    assert!(near(&spectrum, blue) >= 40, "{} pixels of the comb's colour", near(&spectrum, blue));
    // The signal plot is another picture: every tower's line, and no comb.
    client.text("command", json!({ "line": "show signal @2" }));
    let signal = picture(&mut client, 2);
    assert!(signal != spectrum);
    let gold = cav_render::tower_srgb(0);
    assert!(near(&signal, gold) >= 40, "{} pixels of tower 1's colour", near(&signal, gold));
    assert_eq!(near(&spectrum, gold), 0, "the periodogram draws no tower's line");
    // A span is drawn: the first 40 s is not the whole 2000 s.
    client.text("command", json!({ "line": "span 0 40 @2" }));
    assert!(picture(&mut client, 2) != signal);
    // Control: once the pane shows the scene again its picture is the scene's, as it was before
    // any plot, and has none of the comb's colour.
    client.text("command", json!({ "line": "show scene @2" }));
    assert!(picture(&mut client, 2) == scene, "the scene, as it was");
    assert!(scene != signal && near(&scene, blue) == 0);
    client.finish();
}

/// Writes a scene file under the test's temporary directory and returns its path with forward
/// slashes (and no spaces: the console's `load` takes one word).
fn scene_file(name: &str, spec: &cav_sim::SceneSpec) -> String {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, spec.to_ron()).unwrap();
    path.to_string_lossy().replace('\\', "/")
}

#[test]
fn mcp_refuses_scenes_outside_the_ranges_and_keeps_answering() {
    let (mut client, _) = Client::start();
    // The three specs of the S0 review that hung the renderer or exhausted memory.
    let mut far = cav_sim::SceneSpec::room();
    far.room.as_mut().unwrap().origin[0] = 1e17;
    let mut wide = cav_sim::SceneSpec::room();
    wide.room.as_mut().unwrap().size[0] = 1e10;
    let mut tall = cav_sim::SceneSpec::room();
    tall.array.instrument.tower_height = 3e6;
    for (name, spec, field) in [
        ("far.ron", far, "room.origin"),
        ("wide.ron", wide, "room.size[0]"),
        ("tall.ron", tall, "array.instrument.tower_height"),
    ] {
        let (is_error, content) = client.call("scene_load", json!({ "scene": scene_file(name, &spec) }));
        let why = content[0]["text"].as_str().unwrap();
        assert!(is_error && why.contains(field), "{name}: {why}");
    }
    // The scene is still the default one, and the server still answers.
    assert_eq!(client.text("scene_get", json!({ "path": "name" })), "\"room\"");
    // Control: a file inside the ranges loads.
    let mut tallest = cav_sim::SceneSpec::room();
    tallest.name = "tallest".into();
    tallest.array.instrument.tower_height = 1000.0;
    let stats: Value = serde_json::from_str(
        &client.text("scene_load", json!({ "scene": scene_file("tallest.ron", &tallest) })),
    )
    .unwrap();
    assert_eq!(stats["scene"], "tallest");
    client.finish();
}

#[test]
fn gpu_mcp_render_view_answers_for_the_largest_scene() {
    use cav_sim::spec::limits;
    let (mut client, _) = Client::start();
    let mut scene = cav_sim::SceneSpec::room();
    scene.name = "largest".into();
    scene.array.instrument.tower_height = limits::TOWER_HEIGHT;
    scene.array.instrument.ifo_separation = 500.0;
    scene.array.towers = (0..limits::TOWERS)
        .map(|n| cav_sim::TowerSpec::at(&format!("t{n}"), [5.0 * n as f64, 100.0, 0.0]))
        .collect();
    scene.room.as_mut().unwrap().size = [limits::ROOM_SIZE; 3];
    client.text("scene_load", json!({ "scene": scene_file("largest.ron", &scene) }));
    // Before the ranges and the caps, this request was never answered. Now it is a picture.
    let (is_error, content) = client.call("render_view", json!({ "width": 320, "height": 200 }));
    assert!(!is_error, "{content:?}");
    assert_eq!(content[0]["type"], "image");
    // And the next request is answered too.
    let stats: Value = serde_json::from_str(&client.text("command", json!({ "line": "stats" }))).unwrap();
    assert_eq!(stats["towers"], 1000);
    client.finish();
}

#[test]
fn mcp_loads_a_scene_whose_path_has_spaces() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("agent scenes");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("with space.ron");
    let mut scene = cav_sim::dev::infinite_floor();
    scene.name = "with space".into();
    std::fs::write(&path, scene.to_ron()).unwrap();
    let (mut client, _) = Client::start();
    let stats: Value =
        serde_json::from_str(&client.text("scene_load", json!({ "scene": path.to_str().unwrap() }))).unwrap();
    assert_eq!((stats["scene"].as_str(), stats["floor"].as_bool()), (Some("with space"), Some(true)));
    // The log does not pretend there is a console line that loads it again.
    let log = client.text("log", json!({ "last": 1 }));
    assert!(log.contains("not a library scene"), "{log}");
    // Control: a library name still loads, and its log line is the line that loads it.
    client.text("scene_load", json!({ "scene": "void" }));
    assert!(client.text("log", json!({ "last": 1 })).contains("load void ·"));
    client.finish();
}

#[test]
fn mcp_sets_lists_and_loads_inline() {
    let (mut client, _) = Client::start();
    client.text("scene_load", json!({ "scene": "comb" }));
    // scene_set is the console's `set`: the same command in the journal, the same refusals.
    let said = client.text("scene_set", json!({ "path": "bodies[0].mass", "value": 42.5 }));
    assert_eq!(said, "set bodies[0].mass 42.5\ninvalidates: forward");
    assert_eq!(client.text("scene_get", json!({ "path": "bodies[0].mass" })), "42.5");
    // The kick number is a whole number: a fraction is refused, naming the field.
    let (is_error, content) =
        client.call("scene_set", json!({ "path": "array.instrument.kicks", "value": 1000.5 }));
    let said = content[0]["text"].as_str().unwrap_or_default().to_owned();
    assert!(is_error && said.contains("array.instrument.kicks") && said.contains("whole number"), "{said}");
    // A motion tree is set like any field (TASK-S6-10, M7); pieces that do not meet are refused in
    // words naming the joint and the gap.
    let piece =
        |until: f64, x: f64| json!({ "until": until, "motion": { "Static": { "position": [x, 0, 1] } } });
    let said = client.text(
        "scene_set",
        json!({ "path": "bodies[0].motion", "value": { "Sequence": [piece(5.0, 1.0), piece(9.0, 1.0)] } }),
    );
    assert!(said.starts_with("set bodies[0].motion"), "{said}");
    let (is_error, content) = client.call(
        "scene_set",
        json!({ "path": "bodies[0].motion", "value": { "Sequence": [piece(5.0, 1.0), piece(9.0, 1.001)] } }),
    );
    let said = content[0]["text"].as_str().unwrap_or_default().to_owned();
    assert!(is_error && said.contains("bodies[0].motion.Sequence[0]") && said.contains("jump of"), "{said}");
    client.text("command", json!({ "line": "undo" }));
    // An orientation is set like any field (TASK-S6-09, P9); a non-unit axis is refused naming it.
    let spin = json!({ "Spin": { "axis": [0, 0, 1], "frequency": 0.05, "phase": 0, "pivot": [0, 0, 0] } });
    let said = client.text("scene_set", json!({ "path": "bodies[0].orientation", "value": spin }));
    assert!(said.starts_with("set bodies[0].orientation"), "{said}");
    let (is_error, content) = client.call(
        "scene_set",
        json!({ "path": "bodies[0].orientation", "value": { "Spin": { "axis": [0, 0, 2], "frequency": 0.05, "phase": 0, "pivot": [0, 0, 0] } } }),
    );
    let said = content[0]["text"].as_str().unwrap_or_default().to_owned();
    assert!(is_error && said.contains("bodies[0].orientation.Spin.axis"), "{said}");
    client.text("command", json!({ "line": "undo" }));
    let renamed = client.text("scene_set", json!({ "path": "name", "value": "mine" }));
    assert!(renamed.ends_with("invalidates: nothing"), "{renamed}");
    let journal: Value = serde_json::from_str(&client.text("command", json!({ "line": "journal" }))).unwrap();
    assert_eq!(journal[1], json!({ "Set": { "path": "bodies[0].mass", "value": 42.5, "continues": false } }));
    // A structured value, and null for an optional part.
    client.text(
        "scene_set",
        json!({ "path": "room", "value": { "origin": [-5, -5, 0], "size": [10, 10, 3] } }),
    );
    client.text("scene_set", json!({ "path": "room", "value": null }));
    assert_eq!(client.text("scene_get", json!({ "path": "room" })), "null");
    // scene_ls: the children as data, with unit, kind and range.
    let listed: Value =
        serde_json::from_str(&client.text("scene_ls", json!({ "path": "array.instrument" }))).unwrap();
    let cycle = listed.as_array().unwrap().iter().find(|e| e["name"] == "cycle").expect("cycle");
    assert_eq!(
        (&cycle["unit"], &cycle["kind"], &cycle["value"]),
        (&json!("s"), &json!("Number"), &json!(2.0))
    );
    assert_eq!(cycle["path"], "array.instrument.cycle");
    let schema: Value =
        serde_json::from_str(&client.text("scene_schema", json!({ "path": "duration" }))).unwrap();
    assert_eq!(schema["x-unit"], "s");
    // A whole scene inline: what scene_get returned, edited by the agent, sent back.
    let mut scene: Value = serde_json::from_str(&client.text("scene_get", json!({}))).unwrap();
    scene["name"] = json!("inline");
    scene["bodies"][0]["mass"] = json!(7.0);
    let stats: Value = serde_json::from_str(&client.text("scene_load", json!({ "spec": scene }))).unwrap();
    assert_eq!((&stats["scene"], &stats["bodies"]), (&json!("inline"), &json!(1)));
    assert_eq!(client.text("scene_get", json!({ "path": "bodies[0].mass" })), "7.0");
    // Control: refusals are tool errors with the reason, and change nothing.
    for (tool, arguments, why) in [
        ("scene_set", json!({ "path": "bodies[0].mass", "value": -1 }), "bodies[0].mass"),
        ("scene_set", json!({ "path": "bodies[0].weight", "value": 1 }), "has no field `weight`"),
        ("scene_ls", json!({ "path": "room.size" }), "is absent"),
        ("scene_load", json!({}), "one of them"),
        ("scene_load", json!({ "scene": "comb", "spec": {} }), "one of them"),
        ("scene_load", json!({ "spec": { "name": "half a scene" } }), "missing field"),
    ] {
        let (is_error, content) = client.call(tool, arguments.clone());
        assert!(is_error, "{tool} {arguments} was accepted");
        assert!(format!("{content:?}").contains(why), "{tool} {arguments}: {content:?}");
    }
    assert_eq!(client.text("scene_get", json!({ "path": "bodies[0].mass" })), "7.0");
    // An inline scene over the cap is refused by its size, before it is read as a scene.
    let big = json!({ "name": "x".repeat(1_100_000) });
    let (is_error, content) = client.call("scene_load", json!({ "spec": big }));
    assert!(is_error && format!("{content:?}").contains("larger than 1048576 bytes"), "{content:?}");
}

#[test]
fn mcp_figure_writes_a_figure_and_says_what_it_wrote() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("mcp figure");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = |name: &str| dir.join(name).display().to_string();
    let (mut client, _) = Client::start();
    client.text("scene_load", json!({ "scene": "comb" }));
    client.text("scene_set", json!({ "path": "duration", "value": 200.0 }));
    let said = client.text("figure", json!({ "what": "periodogram", "file": file("p.pdf"), "tower": 3 }));
    assert!(said.starts_with("figure periodogram tower 3 as paper-column to "), "{said}");
    assert!(said.contains("p.pdf") && said.contains("p.csv") && said.contains("p.json"), "{said}");
    cav_plot::pdf::check(&std::fs::read(dir.join("p.pdf")).unwrap()).unwrap();
    let provenance: Value = serde_json::from_slice(&std::fs::read(dir.join("p.json")).unwrap()).unwrap();
    assert_eq!(provenance["subject"]["tower"], 3);
    assert_eq!(provenance["scene"]["spec"]["duration"], 200.0);
    // The signal of every tower as a slide, over a span, at a size of its own.
    let arguments = json!({ "what": "signal", "file": file("s.svg"), "preset": "slide", "span": [0, 50], "size_mm": [200, 100] });
    client.text("figure", arguments);
    let svg = std::fs::read_to_string(dir.join("s.svg")).unwrap();
    assert!(svg.contains("width=\"200mm\" height=\"100mm\""));
    let record =
        |name: &str| -> Value { serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap() };
    assert!(record("s.json")["files"][0]["title"].is_string(), "titled unless told otherwise");
    // Without its title: the record says none, and the line said is the console's `untitled`.
    let arguments = json!({ "what": "flight", "file": file("f.svg"), "title": false });
    let said = client.text("figure", arguments);
    assert!(said.starts_with("figure flight as paper-column untitled to "), "{said}");
    assert_eq!(record("f.json")["files"][0]["title"], Value::Null);
    // It is a command like any other: the journal has it, and the log.
    let journal = client.text("command", json!({ "line": "journal" }));
    assert_eq!(journal.matches("\"Figure\"").count(), 3, "{journal}");
    assert_eq!(journal.matches("\"title\":false").count(), 1, "{journal}");
    // Control: refusals are tool errors with the reason, and write nothing.
    for (arguments, why) in [
        (json!({ "what": "spectrum", "file": file("x.svg") }), "is not something a figure shows"),
        (json!({ "what": "signal", "file": file("x.gif") }), "names no format"),
        (json!({ "what": "signal", "file": file("x.svg"), "preset": "a4" }), "is not a figure preset"),
        (
            json!({ "what": "signal", "file": file("x.png"), "preset": "poster", "dpi": 600 }),
            "each side is 1 to 4096",
        ),
        // One pixel over this server's limit, which `cav figure` would write (A16).
        (
            json!({ "what": "signal", "file": file("x.png"), "size_mm": [25.4, 25.4], "dpi": 4097 }),
            "4097 × 4097 pixels; each side is 1 to 4096",
        ),
        (json!({ "what": "view", "file": file("x.png"), "pane": 0 }), "counted from 1"),
    ] {
        let (is_error, content) = client.call("figure", arguments.clone());
        assert!(is_error && format!("{content:?}").contains(why), "{arguments}: {content:?}");
    }
    assert!(!dir.join("x.svg").exists() && !dir.join("x.png").exists() && !dir.join("x.json").exists());
    client.finish();
}

#[test]
fn gpu_mcp_figure_returns_the_png_it_wrote() {
    use base64::Engine as _;
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("mcp figure png");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (mut client, _) = Client::start();
    client.text("scene_load", json!({ "scene": "comb" }));
    client.text("scene_set", json!({ "path": "duration", "value": 200.0 }));
    let file = dir.join("p.png").display().to_string();
    let (is_error, content) =
        client.call("figure", json!({ "what": "periodogram", "file": file, "dpi": 150 }));
    assert!(!is_error, "{content:?}");
    assert_eq!((&content[0]["type"], &content[1]["type"]), (&json!("text"), &json!("image")));
    assert_eq!(content[1]["mimeType"], "image/png");
    let bytes =
        base64::engine::general_purpose::STANDARD.decode(content[1]["data"].as_str().unwrap()).unwrap();
    assert_eq!(bytes, std::fs::read(dir.join("p.png")).unwrap(), "the picture returned is the file written");
    let (_, size) = cav_render::decode_png(&bytes).unwrap();
    assert_eq!(size, [502, 354], "85 × 60 mm at 150 pixels per inch");
    // A view of the scene, as a figure.
    let file = dir.join("v.png").display().to_string();
    let (is_error, content) =
        client.call("figure", json!({ "what": "view", "file": file, "preset": "screen" }));
    assert!(!is_error && content[1]["type"] == "image", "{content:?}");
    // A picture exactly at this server's limit is drawn: 1040.384 mm at 100 pixels per inch.
    let file = dir.join("wide.png").display().to_string();
    let arguments =
        json!({ "what": "signal", "file": file, "preset": "slide", "size_mm": [1040.384, 60], "dpi": 100 });
    let (is_error, content) = client.call("figure", arguments);
    assert!(!is_error, "{content:?}");
    let (_, size) = cav_render::decode_png(&std::fs::read(dir.join("wide.png")).unwrap()).unwrap();
    assert_eq!(size, [4096, 236]);
    // Control: a vector figure returns no picture.
    let file = dir.join("p.svg").display().to_string();
    let (_, content) = client.call("figure", json!({ "what": "periodogram", "file": file }));
    assert_eq!(content.len(), 1);
    client.finish();
}

/// TASK-S7-09, row U1 (MCP's face): `scene_set` of `bodies[N].contact` gives the body the console's
/// `spawn … contact` gives (the same JSON), says it invalidates the forward stage, and refuses a
/// restitution above 1 in words naming it. Control: `contact analytic` is another body.
#[test]
fn mcp_sets_contact_as_the_console_does() {
    let (mut client, _) = Client::start();
    client.text("scene_load", json!({ "scene": "void" }));
    client.text("command", json!({ "line": "seek 1" }));
    client.text("command", json!({ "line": "spawn box at 0 0 3 v 1 0 0 contact" }));
    let with: Value =
        serde_json::from_str(&client.text("scene_get", json!({ "path": "bodies[0]" }))).unwrap();
    client.text("command", json!({ "line": "undo" }));
    client.text("command", json!({ "line": "spawn box at 0 0 3 v 1 0 0" }));
    let said = client.text("scene_set", json!({ "path": "bodies[0].contact", "value": {} }));
    assert_eq!(said, "set bodies[0].contact {}\ninvalidates: forward");
    let set: Value = serde_json::from_str(&client.text("scene_get", json!({ "path": "bodies[0]" }))).unwrap();
    assert_eq!(set, with);
    let (is_error, content) =
        client.call("scene_set", json!({ "path": "bodies[0].contact.restitution", "value": 1.5 }));
    let said = content[0]["text"].as_str().unwrap_or_default().to_owned();
    assert!(is_error && said.contains("restitution"), "{said}");
    // Control: another collider is another body; the dynamics' tier is set by the same tool.
    client.text("scene_set", json!({ "path": "bodies[0].contact.collider", "value": "Analytic" }));
    let analytic: Value =
        serde_json::from_str(&client.text("scene_get", json!({ "path": "bodies[0]" }))).unwrap();
    assert_ne!(analytic, with);
    let said = client.text("scene_set", json!({ "path": "dynamics", "value": { "tier": "Reference" } }));
    assert!(said.starts_with("set dynamics"), "{said}");
    let log = client.text("log", json!({ "last": 5 }));
    assert!(log.contains("dynamics"), "{log}");
    client.finish();
}

/// The MCP tool and arguments that do what a row of the debug table does, or None for a row
/// nothing handles (the control of `mcp_has_a_face_for_every_debug_row` plants one).
fn mcp_face(id: &str) -> Option<(&'static str, Value)> {
    Some(match id {
        "overlay.lod_cut"
        | "overlay.leaf_bounds"
        | "overlay.octree_depth"
        | "overlay.bands"
        | "overlay.cache"
        | "overlay.audio_rays"
        | "overlay.audio_probes"
        | "overlay.fluid_slice"
        | "overlay.fluid_volume"
        | "overlay.fluid_streamlines"
        | "overlay.fluid_surface"
        | "overlay.fluid_octree"
        | "overlay.fluid_response"
        | "overlay.fluid_contribution" => ("debug_view", json!({ "id": id, "state": "on" })),
        "counters.cache" | "counters.stream" | "counters.read" => ("profile_counters", json!({ "set": id })),
        "profile.start" => ("profile_start", json!({ "level": "counters" })),
        "profile.stop" => ("profile_stop", json!({})),
        "profile.status" => ("profile_summary", json!({ "status": true })),
        "profile.summary" => ("profile_summary", json!({})),
        "profile.span" => ("profile_span", json!({ "name": "mcp.command" })),
        "profile.diff" => ("profile_diff", json!({ "a": "a.json", "b": "b.json" })),
        _ => return None,
    })
}

#[test]
fn mcp_has_a_face_for_every_debug_row() {
    // PR-I1: every row of the table is an MCP tool or an argument of one.
    let (mut client, _) = Client::start();
    let listed = client.request("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let rows = cav_engine::debug::rows();
    let faceless: Vec<&str> =
        rows.iter().map(|r| r.id.as_str()).filter(|id| mcp_face(id).is_none()).collect();
    assert!(faceless.is_empty(), "rows with no MCP tool: {faceless:?}");
    for row in rows {
        let (tool, arguments) = mcp_face(&row.id).unwrap();
        let listing = tools
            .iter()
            .find(|t| t["name"] == tool)
            .unwrap_or_else(|| panic!("{}: no tool `{tool}`", row.id));
        // The arguments the face passes are ones the tool declares.
        for key in arguments.as_object().unwrap().keys() {
            assert!(
                listing["inputSchema"]["properties"].get(key).is_some(),
                "{}: `{tool}` has no argument `{key}`",
                row.id
            );
        }
    }
    // The views and counter sets answer for real.
    for row in rows.iter().filter(|r| !matches!(r.kind, cav_engine::debug::Kind::Profile(_))) {
        let (tool, arguments) = mcp_face(&row.id).unwrap();
        let answer = client.text(tool, arguments);
        assert!(answer.contains(&row.id) || answer.contains("overlay"), "{}: {answer}", row.id);
    }
    // And the table itself, listed by the same tool.
    let table: Value = serde_json::from_str(&client.text("debug_view", json!({}))).unwrap();
    assert_eq!(table["rows"].as_array().unwrap().len(), rows.len());
    // A view's state is the pane's: on, then off, then asked (every view the loop above switched on is put back first).
    for row in rows.iter().filter(|r| matches!(r.kind, cav_engine::debug::Kind::View(_))) {
        client.text("debug_view", json!({ "id": row.id, "state": "off" }));
    }
    assert_eq!(client.text("debug_view", json!({ "id": "overlay.bands", "state": "on" })), "overlay bands");
    assert_eq!(client.text("debug_view", json!({ "id": "overlay.bands" })), "overlay.bands is on in pane 1");
    client.text("debug_view", json!({ "id": "overlay.bands", "state": "off" }));
    assert_eq!(
        client.text("debug_view", json!({ "id": "overlay.bands", "pane": 1 })),
        "overlay.bands is off in pane 1"
    );
    let (is_error, _) = client.call("debug_view", json!({ "id": "overlay.bands", "state": "dim" }));
    assert!(is_error);
    let (is_error, content) = client.call("debug_view", json!({ "id": "counters.read", "state": "on" }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("not a view"), "{content:?}");
    // Control: a row added to the table with no tool is found by the check above.
    assert!(mcp_face("overlay.not_yet_wired").is_none());
    client.finish();
}

#[test]
fn mcp_profile_session_counts_the_frames_driven() {
    let (mut client, _) = Client::start();
    // Nothing recorded yet.
    let status: Value =
        serde_json::from_str(&client.text("profile_summary", json!({ "status": true, "format": "json" })))
            .unwrap();
    assert_eq!((status["recording"].as_bool(), status["kept_frames"].is_null()), (Some(false), true));
    let (is_error, content) = client.call("profile_summary", json!({}));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("no recording is kept"), "{content:?}");

    // PR-I2: start, a scripted command sequence, stop, summary: the frames driven are counted.
    client.text("profile_start", json!({ "level": "spans" }));
    client.text("command", json!({ "line": "load town; stats" }));
    client.text("command", json!({ "line": "panes 2; view top @2" }));
    client.text("command", json!({ "line": "seek 0.5" }));
    let said = client.text("profile_stop", json!({}));
    assert!(said.contains("after 3 frame(s)"), "{said}");
    let summary: Value =
        serde_json::from_str(&client.text("profile_summary", json!({ "format": "json" }))).unwrap();
    assert_eq!(summary["schema"], "cav-profile/1");
    assert_eq!(summary["frames"]["n"], 3, "{summary}");
    let spans = summary["spans"].as_array().unwrap();
    assert!(spans.iter().any(|s| s["name"] == "mcp.command" && s["count"] == 3), "the three calls are spans");
    assert!(
        spans.iter().all(|s| s["file"].is_string() && s["line"].as_u64().unwrap() > 0),
        "each span carries file and line"
    );
    let text = client.text("profile_summary", json!({}));
    assert!(text.lines().count() <= 40 && text.starts_with("PROFILE ok frames=3"), "{text}");

    // One span's tree from the slowest frame holding it.
    let tree: Value =
        serde_json::from_str(&client.text("profile_span", json!({ "name": "mcp.command" }))).unwrap();
    assert_eq!(tree["root"], "mcp.command");
    assert!(tree["nodes_shown"].as_u64().unwrap() >= 2, "the console's script is inside it: {tree}");
    assert!(tree["node_cap"] == 200 && tree["cut_at_node_cap"] == false);
    let (is_error, content) = client.call("profile_span", json!({ "name": "mcp.comand" }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("mcp.command"), "{content:?}");

    // Saved, and compared with itself: no work moved.
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("mcp-profile.json");
    client.text("profile_start", json!({ "level": "counters" }));
    client.text("command", json!({ "line": "stats" }));
    client.text("profile_stop", json!({ "save": file.to_str().unwrap() }));
    let diff: Value = serde_json::from_str(
        &client.text("profile_diff", json!({ "a": file.to_str().unwrap(), "b": file.to_str().unwrap() })),
    )
    .unwrap();
    assert_eq!(diff["verdict"], "work-unchanged");
    let counters: Value = serde_json::from_str(&client.text("profile_counters", json!({}))).unwrap();
    assert_eq!(counters["sets"].as_array().unwrap().len(), 3, "all three counter sets");

    // Control: stopping before driving anything gives no frames.
    client.text("profile_start", json!({}));
    client.text("profile_stop", json!({}));
    let empty: Value =
        serde_json::from_str(&client.text("profile_summary", json!({ "format": "json" }))).unwrap();
    assert_eq!(empty["frames"]["n"], 0);
    // A recording that is limited stops by itself.
    client.text("profile_start", json!({ "frames": 2 }));
    for _ in 0..4 {
        client.text("command", json!({ "line": "stats" }));
    }
    let limited: Value =
        serde_json::from_str(&client.text("profile_summary", json!({ "format": "json" }))).unwrap();
    assert_eq!(limited["frames"]["n"], 2);
    client.finish();
}

#[test]
fn mcp_profile_answers_are_capped_and_say_so() {
    let (mut client, _) = Client::start();
    client.text("profile_start", json!({ "level": "detail" }));
    client.text("command", json!({ "line": "load town; stats" }));
    client.text("profile_stop", json!({}));
    // PR-I3: each answer is within its stated cap on `town`.
    let json_summary = client.text("profile_summary", json!({ "format": "json" }));
    assert!(json_summary.len() <= 16 * 1024, "{} bytes", json_summary.len());
    assert!(client.text("profile_summary", json!({})).lines().count() <= 40);
    let tree = client.text("profile_span", json!({ "name": "mcp.command", "format": "json" }));
    assert!(tree.len() <= 32 * 1024, "{} bytes", tree.len());
    assert!(
        client.text("profile_span", json!({ "name": "mcp.command", "format": "text" })).lines().count() <= 40
    );
    for set in ["counters.cache", "counters.stream", "counters.read"] {
        assert!(client.text("profile_counters", json!({ "set": set, "format": "json" })).len() <= 8 * 1024);
        assert!(
            client.text("profile_counters", json!({ "set": set, "format": "text" })).lines().count() <= 10
        );
    }
    // Control: a limit of 10 bytes truncates, with the marker, never silently.
    for (tool, arguments) in [
        ("profile_summary", json!({ "format": "json", "limit": 10 })),
        ("profile_span", json!({ "name": "mcp.command", "limit": 10 })),
        ("profile_counters", json!({ "set": "counters.read", "limit": 10 })),
    ] {
        let answer: Value = serde_json::from_str(&client.text(tool, arguments.clone())).unwrap();
        assert_eq!(answer["cap_bytes"], 10, "{tool}: the cap is stated");
        assert!(answer["truncated"].is_object(), "{tool}: {answer}");
    }
    // A cap cannot be raised past the tool's own.
    let raised: Value = serde_json::from_str(
        &client.text("profile_summary", json!({ "format": "json", "limit": 100000000 })),
    )
    .unwrap();
    assert_eq!(raised["cap_bytes"], 16 * 1024);
    let (is_error, _) = client.call("profile_summary", json!({ "format": "xml" }));
    assert!(is_error);
    // All the sets at once: the whole is capped and says so, as each set is (control: a set alone
    // is within 8 KiB, the whole within 24 KiB; mutant: dropping the wrapper's `cap_json`).
    let all: Value = serde_json::from_str(&client.text("profile_counters", json!({}))).unwrap();
    assert_eq!(all["cap_bytes"], 3 * 8 * 1024);
    assert_eq!(all["sets"].as_array().unwrap().len(), 3);
    let squeezed: Value =
        serde_json::from_str(&client.text("profile_counters", json!({ "limit": 400 }))).unwrap();
    assert_eq!(squeezed["cap_bytes"], 400);
    assert!(squeezed["truncated"]["dropped"]["sets"].as_u64().unwrap() >= 1, "{squeezed}");
    assert!(client.text("profile_counters", json!({ "format": "text" })).lines().count() <= 30);
    client.finish();
}

#[test]
fn mcp_profile_paths_with_spaces_and_a_pane_that_does_not_exist() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("profile dir with space");
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b) = (dir.join("a b.json"), dir.join("b b.json"));
    let (mut client, _) = Client::start();
    for file in [&a, &b] {
        let _ = std::fs::remove_file(file);
        client.text("profile_start", json!({ "level": "counters" }));
        client.text("command", json!({ "line": "stats" }));
        // Mutant: splicing the path into the line bare gives "`profile stop` takes `save <file>`".
        let said = client.text("profile_stop", json!({ "save": file.to_str().unwrap() }));
        assert!(said.contains("summary written to") && file.exists(), "{said}");
    }
    let diff = client.text(
        "profile_diff",
        json!({ "a": a.to_str().unwrap(), "b": b.to_str().unwrap(), "format": "text" }),
    );
    assert!(diff.starts_with("DIFF"), "{diff}");
    // A name carrying more words is one name, not a flag: it is looked up whole.
    let (is_error, content) = client.call("profile_span", json!({ "name": "x --limit 5" }));
    assert!(is_error && content[0]["text"].as_str().unwrap().contains("x --limit 5"), "{content:?}");
    // Control: a path with a quote is refused, not spliced.
    let (is_error, _) = client.call("profile_diff", json!({ "a": "a\"b", "b": "c" }));
    assert!(is_error);
    // A pane the engine does not have is a refusal, not an engine failure.
    let (is_error, content) = client.call("debug_view", json!({ "id": "overlay.bands", "pane": 99 }));
    let text = content[0]["text"].as_str().unwrap();
    assert!(
        is_error && text.contains("does not exist") && !text.contains("failed inside the engine"),
        "{text}"
    );
    client.finish();
}
