//! TASK-S25-41's debug views, for a scene whose matter is the world (no voxel bodies): each of
//! `overlay.leaf_bounds`, `overlay.octree_depth` and `overlay.cache` gives the pane's LOD frame the
//! boxes its row names, and a client that takes one picture waits for the read they come from.
//!
//! Pass criteria, written before the run: with a view off the frame has no boxes (the control);
//! `cache` has one box for each octree node; `leaf_bounds` has one box for each level-0 node and
//! no other; `octree_depth` has the same boxes as `cache` with the levels counted from the root
//! down, so that the root is 0 and the chunks are the deepest.

use std::time::Duration;

use cav_engine::{Command, Engine};
use cav_sim::dev;
use cav_sim::world::lod_view::LodBox;

const LONG: Duration = Duration::from_secs(120);

fn boxes(engine: &mut Engine) -> Vec<LodBox> {
    engine.frame(0).unwrap().lod.expect("a scene with a world has a frame").boxes.clone()
}

fn show(engine: &mut Engine, id: &str, on: bool) {
    engine.run_line(&format!("debug show {id} {}", if on { "on" } else { "off" })).unwrap();
}

#[test]
fn the_world_views_of_the_debug_table_draw_the_octree() {
    let mut engine = Engine::new();
    // Rolling ground 80 m across at 50 cm: many chunks, so the octree has levels above them.
    let mut spec = dev::world_box();
    let world = spec.world.as_mut().expect("a world");
    world.pitch = 0.5;
    world.supersample = 1;
    world.pieces = vec![cav_sim::world::PieceSpec {
        label: "hills".into(),
        material: 0,
        kind: cav_sim::world::PieceKind::Terrain {
            lo: [-40.0, -40.0],
            hi: [40.0, 40.0],
            bottom: -3.0,
            level: -1.0,
            relief: 1.5,
            wavelength: 30.0,
            seed: 3,
        },
    }];
    engine.apply(Command::load(spec)).unwrap();
    // What a one-picture client does: no `settle` of the signal, only the overlays' wait.
    show(&mut engine, "overlay.cache", true);
    assert!(engine.settle_overlays(LONG), "the world's read arrives");
    let cache = boxes(&mut engine);
    assert!(!cache.is_empty(), "the cache view outlines the octree");
    let top = cache.iter().map(|b| b.level).max().unwrap();
    assert!(top > 0, "the octree has levels above its chunks, or the views below are not told apart");
    let chunks = cache.iter().filter(|b| b.level == 0).count();

    show(&mut engine, "overlay.cache", false);
    assert!(boxes(&mut engine).is_empty(), "control: the view off draws nothing");

    show(&mut engine, "overlay.leaf_bounds", true);
    let leaves = boxes(&mut engine);
    assert_eq!(leaves.len(), chunks, "one box for each leaf of the octree");
    assert!(leaves.iter().all(|b| b.level == 0));
    show(&mut engine, "overlay.leaf_bounds", false);
    assert!(boxes(&mut engine).is_empty(), "control: the view off draws nothing");

    show(&mut engine, "overlay.octree_depth", true);
    let depth = boxes(&mut engine);
    assert_eq!(depth.len(), cache.len(), "every node, as the cache view");
    assert_eq!(depth.iter().map(|b| b.level).min(), Some(0), "the root is at depth 0");
    assert_eq!(depth.iter().map(|b| b.level).max(), Some(top), "the chunks are the deepest");
    for (d, c) in depth.iter().zip(&cache) {
        assert_eq!((d.boxed, d.level), (c.boxed, top - c.level), "the same node, its level counted down");
    }
    show(&mut engine, "overlay.octree_depth", false);
    assert!(boxes(&mut engine).is_empty(), "control: the view off draws nothing");
}

#[test]
fn a_pane_with_no_overlay_does_not_wait_for_the_read() {
    let mut engine = Engine::new();
    engine.apply(Command::load(dev::world_box())).unwrap();
    // The control for the wait: nothing asks for the read, so nothing is waited for.
    let started = std::time::Instant::now();
    assert!(engine.settle_overlays(Duration::from_secs(0)));
    assert!(started.elapsed() < Duration::from_secs(1));
    // The tint of the world by level is the renderer's: it needs no read either.
    show(&mut engine, "overlay.lod_cut", true);
    assert!(engine.settle_overlays(Duration::from_secs(0)));
}

#[test]
fn audio_rays_and_probes_debug_views_toggle_independently() {
    let mut engine = Engine::new();
    assert!(!engine.view(0).overlay.audio_rays);
    assert!(!engine.view(0).overlay.audio_probes);

    show(&mut engine, "overlay.audio_rays", true);
    assert!(engine.view(0).overlay.audio_rays);
    assert!(!engine.view(0).overlay.audio_probes);

    show(&mut engine, "overlay.audio_probes", true);
    assert!(engine.view(0).overlay.audio_rays);
    assert!(engine.view(0).overlay.audio_probes);

    show(&mut engine, "overlay.audio_rays", false);
    assert!(!engine.view(0).overlay.audio_rays);
    assert!(engine.view(0).overlay.audio_probes);

    show(&mut engine, "overlay.audio_probes", false);
    assert!(!engine.view(0).overlay.audio_rays);
    assert!(!engine.view(0).overlay.audio_probes);
}
