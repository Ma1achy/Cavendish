//! E6 (`docs/slices/S25.md` §3, TASK-S25-12): render LOD and read LOD from one cut, switched
//! within a frame of the data being there.
//!
//! A pane's LOD view of a tower draws the cut that tower's read made (`LodFrame::list`, made from
//! the read's own cut with no walk of its own: L1, `a_tower_s_lod_view_is_its_cut`); the renderer
//! draws exactly its entries (`gpu_a_tower_s_lod_view_draws_its_list`). Here: when what the list
//! names is resident (another pane draws the same tower's view), switching a pane between the
//! camera and the tower changes what it draws on the very next frame, and asks the streaming for
//! nothing.

use std::collections::BTreeSet;

use cav_core::voxel::world::ChunkKey;
use cav_engine::{Command, Engine, ViewCommand};
use cav_gpu::Gpu;
use cav_render::world::{frustum_planes, visible};
use cav_render::{Camera, PaneTarget, Renderer};
use cav_sim::world::lod_view::LodView;

const LONG: std::time::Duration = std::time::Duration::from_secs(300);
type Item = (u8, ChunkKey);

/// What pane 0 draws next frame, and how many chunks and bricks the streaming has still to make
/// after the frame's poll.
fn draw(engine: &mut Engine, gpu: &Gpu, renderer: &Renderer, target: &PaneTarget) -> (BTreeSet<Item>, usize) {
    engine.poll();
    let pending = engine.streaming().pending();
    renderer.draw(gpu, target, engine.frame(0).unwrap()).unwrap();
    (renderer.world_drawn().into_iter().collect(), pending)
}

#[test]
fn gpu_lod_view_switches_within_a_frame() {
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, [480, 270]);
    let mut engine = Engine::new();
    // Rolling ground 240 m across at 50 cm round the array, which the camera's clipmap draws at
    // coarser levels than the tower's read does.
    let mut spec = cav_sim::dev::world_box();
    let world = spec.world.as_mut().expect("a world");
    world.pitch = 0.5;
    world.supersample = 1;
    // A coarse screen-space error, so that the camera draws the far ground by bricks.
    world.lod.error_px = 64.0;
    world.pieces = vec![cav_sim::world::PieceSpec {
        label: "hills".into(),
        material: 0,
        kind: cav_sim::world::PieceKind::Terrain {
            lo: [-120.0, -120.0],
            hi: [120.0, 120.0],
            bottom: -3.0,
            level: -1.0,
            relief: 1.5,
            wavelength: 60.0,
            seed: 3,
        },
    }];
    engine.apply(Command::load(spec)).unwrap();
    engine.run_line("panes 2").unwrap();
    // Pane 1 shows tower 2's cut, so what it names is made and kept resident.
    engine.apply(Command::View(ViewCommand::LodView { pane: 1, view: LodView::Tower(1) })).unwrap();
    assert!(engine.settle(LONG), "the world's read arrives");
    assert!(engine.settle_world(LONG), "both panes' worlds are made");
    // Both panes drawn whole (the renderer's copies of what each draws made: its meshes are data
    // too), then pane 0 by the camera.
    renderer.draw_complete(&gpu, &target, engine.frame(1).unwrap()).unwrap();
    renderer.draw_complete(&gpu, &target, engine.frame(0).unwrap()).unwrap();
    let (by_camera, _) = draw(&mut engine, &gpu, &renderer, &target);
    assert!(!by_camera.is_empty(), "the camera draws the world");
    // Switched to the tower: the next frame draws the cut's entries (the bricks among them in the
    // camera's frustum; the chunks all, culled on the GPU), and nothing was asked of the
    // streaming.
    engine.apply(Command::View(ViewCommand::LodView { pane: 0, view: LodView::Tower(1) })).unwrap();
    let list: Vec<Item> = engine.frame(0).unwrap().lod.unwrap().list.clone().expect("a tower's list");
    let (by_tower, pending) = draw(&mut engine, &gpu, &renderer, &target);
    assert_eq!(pending, 0, "the switch asked the streaming for something");
    let view = engine.frame(0).unwrap().view.clone();
    let camera = Camera::new(&view, 480.0 / 270.0);
    let grid = engine.frame(0).unwrap().world.unwrap().grid.unwrap();
    let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|v| v as f32));
    let seen = |(level, key): Item| {
        let b = grid.brick_box(level, key);
        let lo = b.lo - camera.origin;
        level == 0 || visible(&planes, [lo.x as f32, lo.y as f32, lo.z as f32], grid.brick_side(level) as f32)
    };
    let wanted: BTreeSet<Item> = list.iter().copied().filter(|e| seen(*e)).collect();
    println!("camera {} drawn, tower {} drawn of {} entries", by_camera.len(), by_tower.len(), list.len());
    assert!(!wanted.is_empty());
    assert!(by_tower == wanted, "the frame after the switch draws the tower's cut");
    assert!(by_tower != by_camera, "the control: the camera's levels are not the tower's");
    // And back: the next frame is the camera's again, with nothing asked.
    engine.apply(Command::View(ViewCommand::LodView { pane: 0, view: LodView::Camera })).unwrap();
    let (again, pending) = draw(&mut engine, &gpu, &renderer, &target);
    assert_eq!(pending, 0);
    assert!(again == by_camera, "back on the camera, the same as before");
    // Control: with no pane keeping the tower's cut, the switch has to ask the streaming.
    engine.apply(Command::View(ViewCommand::LodView { pane: 1, view: LodView::Camera })).unwrap();
    assert!(engine.settle_world(LONG));
    engine.apply(Command::View(ViewCommand::LodView { pane: 0, view: LodView::Tower(1) })).unwrap();
    assert!(engine.streaming().pending() > 0, "the cut's entries were let go and are asked for again");
}
