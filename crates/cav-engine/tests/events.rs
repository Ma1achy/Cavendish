//! TASK-S6-14, row E4: a chain of events replays. Criterion (written before measuring): ten rules
//! chained through `Fired`, a region and an instant: the firings' instants and order are the same
//! after a replay from the journal and after an undo and redo; the read scene is the same;
//! an edit of a rule is one undo; the console's `events` lists them. Control: moving the region
//! changes the first firing.
use cav_core::time::Time;
use cav_engine::{Command, Engine, Subsystem};
use cav_sim::events::{Action, Condition, Region, Repeat, RuleSpec};
use cav_sim::{BodySpec, Motion, SceneSpec};

fn chain(x: f64) -> SceneSpec {
    let mut s = SceneSpec::room();
    s.duration = 40.0;
    s.bodies = vec![BodySpec::moving(
        "p",
        1.0,
        Motion::Pass { from: [-20.0, 0.0, 1.0], to: [20.0, 0.0, 1.0], start: 0.0, speed: 1.0 },
    )];
    let spawn = |l: &str| Action::Spawn(Box::new(BodySpec::point(l, 1.0, [1.0, 1.0, 1.0])));
    let mut rules = vec![RuleSpec {
        label: "r0".into(),
        when: Condition::Enters {
            body: "p".into(),
            region: Region::Box { centre: [x, 0.0, 1.0], half: [1.0; 3] },
            whole: false,
        },
        after: 0.0,
        repeat: Repeat::Once,
        then: vec![spawn("m0")],
    }];
    for k in 1..10 {
        rules.push(RuleSpec {
            label: format!("r{k}"),
            when: Condition::Fired { rule: format!("r{}", k - 1) },
            after: 0.25,
            repeat: Repeat::Once,
            then: vec![spawn(&format!("m{k}"))],
        });
    }
    s.events = rules;
    s
}

fn instants(e: &Engine) -> Vec<(String, Time)> {
    e.firings().iter().map(|f| (f.label.clone(), f.instant)).collect()
}

#[test]
fn a_chain_of_events_replays() {
    let mut e = Engine::new();
    e.apply(Command::load(chain(-10.0))).unwrap();
    let first = instants(&e);
    assert_eq!(first.len(), 10);
    assert!(first.windows(2).all(|w| w[0].1 < w[1].1));
    assert_eq!(e.read_scene().bodies.len(), 11, "p and ten spawned bodies");
    assert_eq!(e.spec().bodies.len(), 1, "the authored scene is not edited");
    assert!(e.log().iter().any(|l| l.subsystem == Subsystem::Events && l.message.contains("`r0`")));
    assert!(e.events_words().contains("10 rule(s)"));
    // Replay from the journal.
    let again = Engine::replay(e.journal()).unwrap();
    assert_eq!(instants(&again), first);
    assert_eq!(again.read_scene(), e.read_scene());
    // One edit of a rule is one undo, and redo comes back to the same firings.
    e.apply(Command::Set {
        path: "events[0].when.Enters.region.Box.centre".into(),
        value: serde_json::json!([-5.0, 0.0, 1.0]),
        continues: false,
    })
    .unwrap();
    let moved = instants(&e);
    assert_ne!(moved, first, "control: moving the region moves the firings");
    e.apply(Command::Undo).unwrap();
    assert_eq!(instants(&e), first);
    e.apply(Command::Redo).unwrap();
    assert_eq!(instants(&e), moved);
}

// ---------------------------------------------------------------------------------------------
// TASK-S29-06, row E7: the rules on readings, towers and the record are edited from every
// surface. Criterion (written before measuring): a reading rule's level set from the console
// (`set events[0].when.Reading.level {"Below": …}`) and by `Command::Set` (which is what `cav set`
// and MCP's `scene_set` send) gives the same scene bytes, the same firings and one undo each; the
// firing moves with the level (control: another level fires at another instant); a rule that
// marks the dataset and one that records are listed by `events`; a command that changes nothing in
// a scene with a reading rule does not read its shots again (the firings are the same object-for-
// object and the marks are in the read scene).
mod readings {
    use super::*;
    use cav_sim::events::{Level, ReadingChannel};

    fn scene(level: f64) -> SceneSpec {
        let mut s = SceneSpec::room();
        s.array.towers.truncate(1);
        s.duration = 4000.0;
        s.bodies = vec![BodySpec::moving(
            "p",
            100.0,
            Motion::Pass { from: [80.0, 0.0, 0.0], to: [8.0, 0.0, 0.0], start: 0.0, speed: 0.04 },
        )];
        s.events = vec![
            RuleSpec {
                label: "fall".into(),
                when: Condition::Reading {
                    tower: "tower 1".into(),
                    channel: ReadingChannel::Gradiometer,
                    level: Level::Below(level),
                },
                after: 0.0,
                repeat: Repeat::Once,
                then: vec![Action::Mark("fell".into()), Action::Record(false)],
            },
            RuleSpec {
                label: "again".into(),
                when: Condition::Fired { rule: "fall".into() },
                after: 100.0,
                repeat: Repeat::Once,
                then: vec![Action::Record(true), Action::Mark("again".into())],
            },
        ];
        s
    }

    #[test]
    fn rules_from_every_surface() {
        let mut console = Engine::new();
        console.apply(Command::load(scene(-2.0e-3))).unwrap();
        let first = instants(&console);
        assert_eq!(first.len(), 2, "both rules fire: {first:?}");
        assert!(console.events_words().contains("2 rule(s)"));
        let marks = console.read_scene().array.pieces.as_ref().unwrap().marks.len();
        assert_eq!(marks, 2, "the marks are in the scene the rules make");
        // A command that changes nothing in the scene leaves the firings as they were.
        console.run_line("set name same").unwrap();
        assert_eq!(instants(&console), first);

        console.run_line(r#"set events[0].when.Reading.level {"Below": -0.02}"#).unwrap();
        let mut command = Engine::new();
        command.apply(Command::load(scene(-2.0e-3))).unwrap();
        command
            .apply(Command::Set {
                path: "events[0].when.Reading.level".into(),
                value: serde_json::json!({ "Below": -0.02 }),
                continues: false,
            })
            .unwrap();
        // Both surfaces leave the same scene (the console's earlier `set name` aside).
        let mut a = serde_json::to_value(console.spec()).unwrap();
        a["name"] = serde_json::to_value(command.spec().name.clone()).unwrap();
        assert_eq!(a, serde_json::to_value(command.spec()).unwrap());
        assert_eq!(instants(&console), instants(&command));
        assert_ne!(instants(&command), first, "control: another level fires at another instant");
        // One undo each.
        command.apply(Command::Undo).unwrap();
        assert_eq!(instants(&command), first);
        console.apply(Command::Undo).unwrap();
        assert_eq!(
            instants(&console),
            first,
            "the console's edit is one undo (the earlier `set name` is another)"
        );
    }
}
