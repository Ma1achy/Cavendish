//! TASK-S21-07 (T1, T2 of `docs/research/emissive-light.md` §8), the GPU half: a world whose
//! materials glow is drawn to the same bytes as the same world without glow. The only look
//! today is the data look (S21-06's beauty look is not in yet), so "the data look is unchanged"
//! is: bytes equal with and without glow, in a near and a far view. The GPU tier: `cargo xtask gpu`.
//!
//! The beauty-look control arm ("the beauty look with `Glow` differs at the emitting pixels")
//! belongs to the task that adds that look reading the buffer; here the control is that the
//! comparison can see a difference at all (a changed colour changes the bytes).

use std::sync::Arc;

use cav_core::voxel::world::ChunkCells;
use cav_gpu::Gpu;
use cav_render::{Frame, Renderer};
use cav_sim::world::clipmap::{WorldFrame, level_count, levels, lod_centre, ring};
use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
use cav_sim::{DrawStyle, GlowMode, GlowSpec, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

fn spec(glow: bool, colour: &str) -> WorldSpec {
    let mut grass = MaterialSpec::plain("grass", 1800.0, colour);
    if glow {
        grass.glow = Some(GlowSpec { colour: "#ff6a20".into(), radiance: 40.0, mode: GlowMode::Surface });
    }
    WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![grass],
        pieces: vec![PieceSpec {
            label: "hills".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-120.0, -120.0],
                hi: [120.0, 120.0],
                bottom: -3.0,
                level: -1.0,
                relief: 1.5,
                wavelength: 60.0,
                seed: 3,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    }
}

/// The world's frame as the engine hands it, for `v`: its chunks and bricks, colours and glow.
fn frame_of(spec: &WorldSpec, v: &ViewSpec) -> WorldFrame {
    let world = World::new(spec);
    let grid = world.grid;
    let extent = world.extent().unwrap();
    let n = ring(spec.lod.error_px);
    let centre = lod_centre(v);
    let count = level_count(&grid, &extent, centre, n);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: world.colours.clone(),
        glow: world.glow.clone(),
        ring: n,
        levels: count,
        extent: Some(extent),
        world: spec.hash(),
        ..WorldFrame::default()
    };
    for level in levels(&grid, centre, n, count) {
        for key in level.keys(grid.bricks_of(level.level, &extent)) {
            if level.level == 0 {
                if let Some(chunk) = world.chunk(key).unwrap() {
                    frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
                }
            } else if let Some(brick) = world.brick(level.level, key) {
                frame.bricks_mut().insert((level.level, key), Arc::new(brick));
            }
        }
    }
    frame
}

fn view() -> ViewSpec {
    let mut v =
        ViewSpec::framing(&SceneSpec::room(), NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    v.target = [0.0, 0.0, 2.0];
    v.yaw = 200.0;
    v.pitch = 8.0;
    v.distance = 6.0;
    v
}

#[test]
fn gpu_glow_materials_leave_the_data_look_s_bytes_alone() {
    // Criteria (written first): the picture of the hills with the material glowing equals, byte
    // for byte, the picture without the glow, in the near and far field (every pixel). Control:
    // a different colour for the material changes the picture in more than 1000 pixels, so the
    // comparison sees differences.
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();
    let v = view();
    let size = [480, 270];
    let draw = |frame: &WorldFrame| {
        let f = Frame {
            scene: &scene,
            view: &v,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: Some(frame),
            lod: None,
        };
        renderer.render_rgba(&gpu, f, size).unwrap()
    };
    let plain = frame_of(&spec(false, "#40c040"), &v);
    let lit = frame_of(&spec(true, "#40c040"), &v);
    assert!(plain.glow.is_empty() && !lit.glow.is_empty());
    let without = draw(&plain);
    let with = draw(&lit);
    assert!(without == with, "a glowing material changed the data look's picture");
    let other = draw(&frame_of(&spec(false, "#c04040"), &v));
    let differing = without.chunks(4).zip(other.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(differing > 1000, "control: {differing} pixels differ for another colour");
}
