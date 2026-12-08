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
