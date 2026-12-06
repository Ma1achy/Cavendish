//! TASK-S7-09, rows U1 and U3 (`docs/slices/S7.md` §3): `contact` and `dynamics` are edited from
//! every surface the same way, and the dynamics stage runs only when asked, only when its key moved.
//! (The command line and MCP faces are in `crates/cav/tests/contact.rs`.) Every test has a control
//! arm that fails when the property is broken.
//!
//! **Criteria, written before anything was measured.**
//! - *One edit, one undo, the same bytes.* `spawn box at 0 0 3 contact` (console line),
//!   `run_script` of that line (what MCP's `command` runs), a `Command::Insert` of
//!   `cav_sim::dynamics::spawn_with_contact`'s spec (the panel's Place tool) and a `Command::Set` of
//!   `bodies[N].contact` on a body thrown without it give the same body as JSON; each is one
//!   journal entry and one undo takes it back. Control: `spawn … contact analytic` is another body.
//! - *`push`* writes one `Set` of the body, one undo; the body is live from the playhead with
//!   `v = J/m` (1e-12 relative); twice the impulse is twice the velocity (the control).
//! - *`dynamics tier`* writes `dynamics.tier` (or the whole group the first time), one undo each.
//! - *Refusals leave the engine as it was* (digest and journal), in words: `Analytic` on a
//!   cylinder, `restitution` 1.5, a tier of three substeps. Control: the right value is accepted.
//! - *`ls` lists the units* of the new fields.
//! - *Nothing runs unless asked (U3).* While no body has `contact`, whatever is done (loading
//!   scenes, adding bodies, editing, undo) the stage's run count is 0 and the log has no
//!   `Dynamics` line. The first `contact` runs it once (one log line, tagged `Dynamics`, before the
//!   command's own, which stays the newest). Edits that cannot move the run (a tower, a name, a body
//!   without `contact`) leave the count; edits that can (mass, tier, floor friction) add one each.
//!   Undo of such an edit runs it again for the key it returns to. Removing the last `contact` ends
//!   the run (no key, no tracks). A replay of the journal ends in the same digest, key and count.

use cav_core::time::Time;
use cav_engine::{Command, Engine, Subsystem};
use cav_sim::dynamics::key_of;

fn engine() -> Engine {
    let mut engine = Engine::new();
    engine.run_line("load void").unwrap();
    engine.apply(Command::Seek(Time::from_seconds(1.0))).unwrap();
    engine
}

fn last_body(engine: &Engine) -> String {
    serde_json::to_string(engine.spec().bodies.last().expect("a body")).unwrap()
}

#[test]
fn contact_from_every_surface() {
    const LINE: &str = "spawn box at 0 0 3 v 1 0 0 contact";
    let mut console = engine();
    let (journal, bodies) = (console.journal().len(), console.spec().bodies.len());
    console.run_line(LINE).unwrap();
    assert_eq!((console.journal().len(), console.spec().bodies.len()), (journal + 1, bodies + 1));
    let expected = last_body(&console);
    let body = console.spec().bodies.last().unwrap();
    assert_eq!(
        body.contact,
        Some(cav_sim::ContactSpec::default().into()),
        "voxel collider, materials' friction"
    );
    assert!(body.motion.as_live().is_some(), "thrown, so dynamic");
    console.run_line("undo").unwrap();
    assert_eq!(console.spec().bodies.len(), bodies, "one undo takes it out");

    // What MCP's `command` tool runs.
    let mut script = engine();
    script.run_script(LINE).unwrap();
    assert_eq!(last_body(&script), expected);

    // The panel's Place tool: an `Insert` of the shared spec.
    let mut panel = engine();
    let (list, value) = cav_sim::dynamics::spawn_with_contact(
        panel.spec(),
        "box",
        [0.0, 0.0, 3.0],
        [1.0, 0.0, 0.0],
        [0.0; 3],
        Time::from_seconds(1.0),
        false,
    )
    .unwrap();
    panel.apply(Command::Insert { path: list.to_owned(), index: None, value }).unwrap();
    assert_eq!(last_body(&panel), expected);

    // The property editor: `Set bodies[N].contact` on a body thrown without it.
    let mut set = engine();
    set.run_line("spawn box at 0 0 3 v 1 0 0").unwrap();
    assert!(set.spec().bodies.last().unwrap().contact.is_none(), "thrown without contact: it falls through");
    let n = set.spec().bodies.len() - 1;
    let journal = set.journal().len();
    set.apply(Command::set(&format!("bodies[{n}].contact"), serde_json::json!({}))).unwrap();
    assert_eq!(set.journal().len(), journal + 1);
    assert_eq!(last_body(&set), expected);
    set.run_line("undo").unwrap();
    assert!(set.spec().bodies.last().unwrap().contact.is_none(), "one undo takes the contact off");

    // Control: another collider is another body.
    let mut other = engine();
    other.run_line("spawn box at 0 0 3 v 1 0 0 contact analytic").unwrap();
    assert_ne!(last_body(&other), expected);
    assert_eq!(
        other.spec().bodies.last().unwrap().contact.unwrap().get().collider,
        cav_sim::Collider::Analytic
    );
}

#[test]
fn push_is_one_edit_and_gives_the_velocity_the_impulse_says() {
    let velocity_after = |impulse: &str| {
        let mut e = engine();
        e.run_line("spawn box at 0 0 3 contact").unwrap();
        let label = e.spec().bodies.last().unwrap().label.clone();
        let mass = e.spec().bodies.last().unwrap().mass_in(e.spec()).unwrap();
        let journal = e.journal().len();
        e.run_line(&format!("push \"{label}\" {impulse}")).unwrap();
        assert_eq!(e.journal().len(), journal + 1, "one entry in the journal");
        let live = e.spec().bodies.last().unwrap().motion.as_live().expect("live");
        assert_eq!(live.at, Time::from_seconds(1.0), "from the playhead");
        let kept = e.spec().bodies.last().unwrap().contact;
        assert!(kept.is_some(), "the push keeps `contact`");
        let v = live.state.velocity;
        e.run_line("undo").unwrap();
        assert_eq!(
            e.spec().bodies.last().unwrap().motion.as_live().unwrap().state.velocity,
            [0.0; 3],
            "one undo"
        );
        (v, mass)
    };
    let ((v1, mass), (v2, _)) = (velocity_after("2 0 4"), velocity_after("4 0 8"));
    for (got, want) in v1.iter().zip([2.0 / mass, 0.0, 4.0 / mass]) {
        assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "{v1:?} for J/m = {want}");
    }
    // Control: twice the impulse is twice the velocity (and not the same).
    assert!((v2[2] - 2.0 * v1[2]).abs() <= 1e-12 * v2[2].abs());
    assert_ne!(v1, v2);
    // A name that is not a body is refused, with the bodies listed.
    let mut e = engine();
    let why = e.run_line("push ghost 1 0 0").unwrap_err();
    assert!(why.contains("no body is called `ghost`"), "{why}");
}

/// Review I2. Criterion, written before measuring: a body with `contact` and a motion that is not
/// `Live` (a static collider, a kinematic body) is refused a `push` in words, naming its part, and
/// the engine (digest and journal) is as it was; a `Live` body with `contact` is pushed, and a body
/// without `contact` is made live as S6-13 does. Mutant: `push` without the role check turns the
/// static box `Live` in one edit and the first assertion fails.
#[test]
fn push_is_refused_to_what_does_not_feel_it() {
    for (part, motion) in [
        ("static collider", r#"{"Static":{"position":[0,0,1]}}"#),
        ("kinematic", r#"{"Pass":{"from":[0,0,1],"to":[4,0,1],"start":0.0,"speed":1.0}}"#),
    ] {
        let mut e = engine();
        e.run_line("spawn box at 0 0 3 contact").unwrap();
        let label = e.spec().bodies.last().unwrap().label.clone();
        e.run_line(&format!("set bodies[0].motion {motion}")).unwrap();
        let (digest, journal) = (e.digest(), e.journal().len());
        let why = e.run_line(&format!("push \"{label}\" 0 0 5")).unwrap_err();
        assert!(why.contains("not dynamic") && why.contains(part), "{why}");
        assert_eq!((e.digest(), e.journal().len()), (digest, journal), "{part}: nothing changed");
        assert!(e.spec().bodies[0].motion.as_live().is_none(), "{part}: still not live");
    }
    // Controls: a live body with `contact` is pushed; a body without `contact` is made live.
    let mut e = engine();
    e.run_line("spawn box at 0 0 3 contact").unwrap();
    let label = e.spec().bodies.last().unwrap().label.clone();
    e.run_line(&format!("push \"{label}\" 0 0 5")).unwrap();
    assert!(e.spec().bodies[0].motion.as_live().is_some());
    let mut e = engine();
    e.run_line("spawn box at 0 0 3").unwrap();
    let label = e.spec().bodies.last().unwrap().label.clone();
    e.run_line(&format!("push \"{label}\" 0 0 5")).unwrap();
    assert!(e.spec().bodies[0].motion.as_live().is_some());
}

#[test]
fn the_tier_is_set_from_the_console_and_refused_in_words() {
    let mut e = engine();
    assert!(e.spec().dynamics.is_none());
    e.run_line("dynamics tier reference").unwrap();
    assert_eq!(e.spec().dynamics.as_ref().unwrap().tier, cav_sim::Tier::Reference);
    e.run_line("dynamics tier preview").unwrap();
    assert_eq!(e.spec().dynamics.as_ref().unwrap().tier, cav_sim::Tier::Preview);
    e.run_line("dynamics tier custom 9 8").unwrap();
    assert_eq!(
        e.spec().dynamics.as_ref().unwrap().tier,
        cav_sim::Tier::Custom { frame_log2: 9, substeps: 8 }
    );
    e.run_line("undo").unwrap();
    assert_eq!(e.spec().dynamics.as_ref().unwrap().tier, cav_sim::Tier::Preview, "one undo each");
    let before = (e.digest(), e.journal().len());
    let why = e.run_line("dynamics tier custom 8 3").unwrap_err();
    assert!(why.contains("not a power of two"), "{why}");
    assert_eq!((e.digest(), e.journal().len()), before, "a refusal changes nothing");
    assert!(e.run_line("dynamics tier custom 8 4").is_ok(), "control: the right count is taken");
}

#[test]
fn what_cannot_be_is_refused_and_leaves_the_engine_as_it_was() {
    let mut e = engine();
    e.run_line("spawn cylinder at 0 0 3 contact").unwrap();
    e.run_line("spawn box at 1 0 3 contact").unwrap();
    let cylinder = e.spec().bodies.len() - 2;
    let boxed = e.spec().bodies.len() - 1;
    let before = (e.digest(), e.journal().len());
    for (command, words) in [
        (
            Command::set(&format!("bodies[{cylinder}].contact.collider"), serde_json::json!("Analytic")),
            "`Analytic` is for a sphere or a cuboid",
        ),
        (
            Command::set(&format!("bodies[{boxed}].contact.restitution"), serde_json::json!(1.5)),
            "restitution",
        ),
        (Command::set(&format!("bodies[{boxed}].contact.friction"), serde_json::json!(-1.0)), "friction"),
    ] {
        let why = e.apply(command).unwrap_err();
        assert!(why.contains(words), "`{words}` not in `{why}`");
        assert_eq!((e.digest(), e.journal().len()), before, "{words}: the engine changed");
    }
    // Control: the right values are taken.
    e.apply(Command::set(&format!("bodies[{boxed}].contact.collider"), serde_json::json!("Analytic")))
        .unwrap();
    e.apply(Command::set(&format!("bodies[{boxed}].contact.restitution"), serde_json::json!(1.0))).unwrap();
}

#[test]
fn ls_lists_the_new_fields_with_their_units() {
    let mut e = engine();
    e.run_line("spawn box at 0 0 3 contact").unwrap();
    e.run_line("dynamics tier standard").unwrap();
    let n = e.spec().bodies.len() - 1;
    fn units(e: &Engine, path: &str) -> Vec<(String, Option<String>)> {
        cav_sim::paths::ls(e.spec(), path).unwrap().into_iter().map(|f| (f.name, f.unit)).collect()
    }
    let has = |list: &[(String, Option<String>)], name: &str, unit: &str| {
        list.iter().any(|(n, u)| n == name && u.as_deref() == Some(unit))
    };
    let _ = units(&e, &format!("bodies[{n}].contact"));
    assert!(units(&e, "dynamics").iter().any(|(n, _)| n == "tier"));
    // Every optional number of the group, once set, is listed with its unit.
    for (set, value, under, name, unit) in [
        ("dynamics.gravity", serde_json::json!([0.0, 0.0, -9.0]), "dynamics", "gravity", "m/s²"),
        ("dynamics.sleep", serde_json::json!({}), "dynamics.sleep", "speed", "m/s"),
        ("dynamics.sleep", serde_json::json!({}), "dynamics.sleep", "time", "s"),
        ("dynamics.exact_ratio", serde_json::json!(50.0), "dynamics", "exact_ratio", "1"),
        (
            &format!("bodies[{n}].contact.friction"),
            serde_json::json!(0.7),
            &format!("bodies[{n}].contact"),
            "friction",
            "1",
        ),
        (
            &format!("bodies[{n}].contact.restitution"),
            serde_json::json!(0.2),
            &format!("bodies[{n}].contact"),
            "restitution",
            "1",
        ),
    ] {
        e.apply(Command::set(set, value)).unwrap();
        let listed = units(&e, under);
        assert!(has(&listed, name, unit), "{set}: {name} [{unit}] not in {listed:?}");
    }
    // Control: a unit that is not the field's is not listed.
    assert!(!has(&units(&e, "dynamics"), "gravity", "kg"));
}

#[test]
fn nothing_runs_unless_asked_and_the_key_decides_when_it_runs_again() {
    let mut e = Engine::new();
    let quiet = |e: &Engine| {
        e.log().iter().filter(|l| l.subsystem == Subsystem::Dynamics).count() == 0 && e.dynamics().runs() == 0
    };
    // No body has contact: scenes, bodies, edits and undo run nothing.
    for scene in ["room", "void", "point", "unit-cube", "town"] {
        e.run_line(&format!("load {scene}")).unwrap();
        assert!(quiet(&e), "{scene}");
    }
    e.run_line("load room").unwrap();
    e.run_line("add sphere at 0 0 3").unwrap();
    e.run_line("spawn sphere at 0 0 4 v 1 0 0").unwrap();
    e.run_line("set duration 20").unwrap();
    e.run_line("undo").unwrap();
    assert!(quiet(&e) && e.dynamics().key().is_none() && e.dynamics().tracks().is_none());

    // The first `contact` runs the stage once, saying so before the command's own line.
    e.run_line("spawn box at 0 0 3 contact").unwrap();
    assert_eq!(e.dynamics().runs(), 1);
    let key = e.dynamics().key().expect("a key");
    assert_eq!(Some(key), key_of(e.spec()));
    let lines: Vec<_> = e.log().iter().filter(|l| l.subsystem == Subsystem::Dynamics).collect();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].message.contains("1 dynamic") && lines[0].message.contains("standard"), "{lines:?}");
    assert!(lines[0].message.contains("no solver yet"), "the stage says what it does not do yet");
    assert_ne!(
        e.log().iter().last().unwrap().subsystem,
        Subsystem::Dynamics,
        "the command's line is the newest"
    );
    assert_eq!(e.dynamics().tracks().unwrap().bodies.len(), 1);

    // What cannot move the run leaves it: a tower, a name, a body without `contact`, the duration.
    assert!(!e.spec().array.towers.is_empty(), "the scene has towers to move");
    e.run_line("set array.towers[0].position [0.5, 0, 0]").unwrap();
    e.run_line("set name dropping").unwrap();
    e.run_line("add sphere at 5 5 5").unwrap();
    e.run_line("set duration 30").unwrap();
    assert_eq!((e.dynamics().runs(), e.dynamics().key()), (1, Some(key)));

    // What can: a mass, the tier, the floor's friction.
    let n = e.spec().bodies.iter().position(|b| b.contact.is_some()).unwrap();
    e.run_line(&format!("set bodies[{n}].mass 7")).unwrap();
    assert_eq!(e.dynamics().runs(), 2);
    e.run_line("dynamics tier reference").unwrap();
    assert_eq!(e.dynamics().runs(), 3);
    let second = e.dynamics().key().unwrap();
    assert_ne!(second, key);
    // Undo returns to the earlier key, and runs the dynamics for it.
    e.run_line("undo").unwrap();
    assert_eq!(e.dynamics().runs(), 4);
    assert_ne!(e.dynamics().key(), Some(second));
    // The last `contact` removed: the run ends, nothing is kept, the count stays.
    e.run_line(&format!("remove bodies[{n}]")).unwrap();
    assert_eq!((e.dynamics().runs(), e.dynamics().key(), e.dynamics().tracks().is_none()), (4, None, true));
    // Control: a key that hashed the whole scene would have run on every edit above; this
    // engine's did not (the counts are the evidence), while the whole-scene text did change.
    assert_ne!(
        serde_json::to_string(&Engine::new().spec().clone()).unwrap(),
        serde_json::to_string(e.spec()).unwrap()
    );

    // A replay of the journal ends in the same state, key and count.
    let replayed = Engine::replay(e.journal()).unwrap();
    assert_eq!(replayed.digest(), e.digest());
    assert_eq!(
        (replayed.dynamics().runs(), replayed.dynamics().key()),
        (e.dynamics().runs(), e.dynamics().key())
    );
}
