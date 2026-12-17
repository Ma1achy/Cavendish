//! The look of a pane (TASK-S21-06): set by a console line, kept by the session's journal, a
//! view's own and never undone, kept by `view home`, and the scene's when the pane has none.

use cav_engine::{Command, Engine, ViewCommand};
use cav_sim::look::LookSpec;

#[test]
fn a_pane_starts_in_the_data_look_and_the_line_sets_it() {
    let mut engine = Engine::new();
    assert_eq!(engine.view(0).look, None);
    assert_eq!(engine.view(0).effective_look(engine.spec()), LookSpec::data());
    engine.run_line("lighting beauty").unwrap();
    assert_eq!(engine.view(0).look, Some(LookSpec::beauty()));
    engine.run_line("lighting data").unwrap();
    assert_eq!(engine.view(0).look, Some(LookSpec::data()));
    engine.run_line("lighting scene").unwrap();
    assert_eq!(engine.view(0).look, None);
    // A word that is no look is refused in words and changes nothing.
    let why = engine.run_line("lighting glossy").unwrap_err();
    assert!(why.contains("not a look"), "{why}");
    assert_eq!(engine.view(0).look, None);
}

#[test]
fn the_look_is_per_pane() {
    let mut engine = Engine::new();
    engine.run_line("split right").unwrap();
    engine.run_line("lighting beauty @2").unwrap();
    assert_eq!(engine.view(1).look, Some(LookSpec::beauty()));
    // Control: the other pane is untouched.
    assert_eq!(engine.view(0).look, None);
}

#[test]
fn the_session_keeps_the_look_and_a_replay_restores_it() {
    let mut engine = Engine::new();
    engine.run_line("lighting beauty").unwrap();
    let Some(Command::View(ViewCommand::Lighting { pane: 0, look: Some(look) })) =
        engine.journal().last().cloned()
    else {
        panic!("the journal's last command is the lighting")
    };
    assert_eq!(*look, LookSpec::beauty());
    let line = cav_engine::describe(engine.journal().last().unwrap(), 0);
    assert!(line.starts_with("lighting beauty"), "{line}");
    let replayed = Engine::replay(engine.journal()).unwrap();
    assert_eq!(replayed.view(0).look, Some(LookSpec::beauty()));
    // Control: a journal without the line replays to the default.
    let without: Vec<Command> = engine
        .journal()
        .iter()
        .filter(|c| !matches!(c, Command::View(ViewCommand::Lighting { .. })))
        .cloned()
        .collect();
    assert_eq!(Engine::replay(&without).unwrap().view(0).look, None);
}

#[test]
fn home_and_undo_leave_the_look_alone() {
    let mut engine = Engine::new();
    engine.run_line("lighting beauty").unwrap();
    engine.run_line("view home").unwrap();
    assert_eq!(engine.view(0).look, Some(LookSpec::beauty()), "home is the camera's");
    engine.run_line("set name other").unwrap();
    engine.run_line("undo").unwrap();
    assert_eq!(engine.view(0).look, Some(LookSpec::beauty()), "a view's setting is never undone");
}

#[test]
fn the_scene_carries_a_look_its_panes_follow() {
    let mut engine = Engine::new();
    // Written as the record the beauty look is, so that a layer added later changes nothing here.
    let beauty_json = serde_json::to_string(&LookSpec::beauty()).unwrap();
    engine.run_line(&format!("set look {beauty_json}")).unwrap();
    assert_eq!(engine.spec().look, LookSpec::beauty());
    assert_eq!(engine.view(0).effective_look(engine.spec()), LookSpec::beauty());
    // A pane that chose the data look keeps it.
    engine.run_line("lighting data").unwrap();
    assert_eq!(engine.view(0).effective_look(engine.spec()), LookSpec::data());
    // The scene file writes the look, and a scene in the data look writes nothing of it.
    let text = serde_json::to_string(engine.spec()).unwrap();
    assert!(text.contains(&format!("\"look\":{beauty_json}")), "{text}");
    let back: cav_sim::SceneSpec = serde_json::from_str(&text).unwrap();
    assert_eq!(back.look, LookSpec::beauty());
    engine.run_line("set look {}").unwrap();
    assert!(!serde_json::to_string(engine.spec()).unwrap().contains("\"look\""));
}
