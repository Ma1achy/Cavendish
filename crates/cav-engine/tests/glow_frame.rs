//! The engine hands the renderer a world's glow beside its colours (TASK-S21-07).

use std::time::Duration;

use cav_engine::{Command, Engine};
use cav_sim::{GlowMode, GlowSpec};

#[test]
fn the_frame_holds_the_worlds_glow_and_unchanged_colours() {
    // Criteria: a scene whose world has a glowing material gives a frame with a glow row for it
    // (non-zero radiance, kind 1) and the colours the same as the scene without; a scene with no
    // glow gives an empty glow palette. Control: the two frames' glow palettes differ.
    let run = |glow: bool| {
        let mut scene = cav_sim::dev::world_box();
        if glow {
            let world = scene.world.as_mut().expect("a world scene");
            world.materials[0].glow =
                Some(GlowSpec { colour: "#ff6a20".into(), radiance: 40.0, mode: GlowMode::Surface });
        }
        let mut engine = Engine::new();
        engine.hold_workers(true);
        engine.apply(Command::load(scene)).unwrap();
        assert!(engine.settle_world(Duration::from_secs(30)));
        let frame = engine.streaming().frame().unwrap().clone();
        (frame.colours, frame.glow)
    };
    let (plain_colours, plain_glow) = run(false);
    let (lit_colours, lit_glow) = run(true);
    assert!(plain_glow.is_empty());
    assert_eq!(plain_colours, lit_colours);
    assert!(lit_glow[0][..3].iter().any(|v| *v > 1.0) && lit_glow[0][3] == 1.0);
    assert_ne!(plain_glow, lit_glow);
}
