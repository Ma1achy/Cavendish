//! TASK-S25-41's debug views on the world of `town`: a picture of the town with each of the views
//! of the table that draw for a world differs from the plain picture, and with the view off is the
//! plain picture again.
//!
//! Written before any run (this needs the adapter, `cargo xtask gpu`): `overlay.cache`,
//! `overlay.leaf_bounds` and `overlay.octree_depth` draw outlines of the octree's nodes, so their
//! pictures differ from the plain one in some pixels, and from one another (the leaves are a subset
//! of the nodes, and the depth colours run the other way from the cache's levels); `overlay.lod_cut`
//! and `overlay.bands` tint the world by level, so they differ from the plain picture too. A view
//! switched off gives the plain picture byte for byte (the control). The pictures are taken as
//! `cav render town --view iso` takes them: the world's read is waited for first.

use std::time::Duration;

use cav_engine::{Command, Engine};
use cav_gpu::Gpu;
use cav_render::Renderer;

const LONG: Duration = Duration::from_secs(300);
const SIZE: [u32; 2] = [640, 360];

/// The pane's picture, as the headless render takes it.
fn picture(engine: &mut Engine, gpu: &Gpu, renderer: &Renderer) -> Vec<u8> {
    engine.settle_overlays(LONG);
    assert!(engine.settle_world(LONG), "the world is resident");
    renderer.render_rgba(gpu, engine.frame(0).unwrap(), SIZE).unwrap()
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[test]
fn gpu_the_debug_views_draw_for_the_world_of_town() {
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    let mut engine = Engine::new();
    engine.apply(Command::load(cav_sim::load("town").expect("the town scene"))).unwrap();
    engine.run_line("view iso").unwrap();
    let plain = picture(&mut engine, &gpu, &renderer);

    let mut shown: Vec<(&str, Vec<u8>)> = Vec::new();
    for id in
        ["overlay.cache", "overlay.leaf_bounds", "overlay.octree_depth", "overlay.lod_cut", "overlay.bands"]
    {
        engine.run_line(&format!("debug show {id} on")).unwrap();
        let on = picture(&mut engine, &gpu, &renderer);
        let changed = differing(&plain, &on);
        println!("{id}: {changed} bytes differ from the plain picture");
        assert!(changed > 0, "{id} draws nothing for the world");
        engine.run_line(&format!("debug show {id} off")).unwrap();
        let off = picture(&mut engine, &gpu, &renderer);
        assert!(off == plain, "control: with {id} off the picture is the plain one");
        shown.push((id, on));
    }
    // The three outlines are told apart: the leaves are only the chunks' boxes, and the depth view
    // colours the nodes by depth where the cache colours them by level.
    let by = |id: &str| &shown.iter().find(|(i, _)| *i == id).expect("shown").1;
    assert!(differing(by("overlay.cache"), by("overlay.leaf_bounds")) > 0, "leaves are not the whole octree");
    assert!(differing(by("overlay.cache"), by("overlay.octree_depth")) > 0, "depth runs the other way");
}
