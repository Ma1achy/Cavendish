//! K2 (`docs/slices/S25.md` §3, TASK-S24-03), the picture: `town` drawn a long way from the origin
//! is the picture drawn at the origin. The GPU tier: `cargo xtask gpu`; every test has `gpu_` in
//! its name. Pass criteria, written before the first run:
//!
//! 1. `town` (cut to a 96 m window and a dyadic pitch of 0.125 m, the lattice's chunk side then
//!    4 m) moved by `2²⁴` m east and `2²³` m south, drawn from the camera moved with it: the
//!    pixels are **identical** (tolerance 0).
//! 2. Moved by `1e7` m east and `−7e6` m north (not dyadic): at most 1 pixel in 10⁴ differs by
//!    more than 2/255 in any channel (a rounded `f32` near the 1e-7 relative of a view, not of the
//!    distance from the origin).
//! 3. Controls: the GPU's numbers formed the old way (absolute corners as `f32`, then offset) are
//!    off by at least one cell at `2²⁴` m (`brick_offsets_are_formed_in_f64_and_the_same_far_away` in `cav-core`);
//!    and a camera left at the origin while the world is moved draws a different picture.

use std::sync::Arc;

use cav_core::voxel::world::{ChunkCells, WorldGrid};
use cav_gpu::Gpu;
use cav_render::{Frame, Renderer};
use cav_sim::world::clipmap::{WorldFrame, level_count, levels, lod_centre, ring};
use cav_sim::world::{PieceKind, World};
use cav_sim::{DrawStyle, NamedView, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [480, 270];

/// `town` cut to a 96 m window at a dyadic pitch: the terrain and the road clipped, the
/// buildings wholly inside kept.
fn town() -> SceneSpec {
    let mut spec = dev::town();
    let world = spec.world.as_mut().unwrap();
    world.pitch = 0.125;
    world.pieces.retain_mut(|p| match &mut p.kind {
        PieceKind::Terrain { lo, hi, .. } => {
            *lo = [-48.0, -48.0];
            *hi = [48.0, 48.0];
            true
        }
        PieceKind::Box { centre, size } => {
            if p.label == "road" {
                size[0] = 96.0;
                centre[0] = 0.0;
                true
            } else {
                (0..2).all(|a| (centre[a].abs() + 0.5 * size[a]) <= 48.0)
            }
        }
    });
    spec
}

/// The camera over the window: from the south-west, 40 m out, aimed `by` further on.
fn view(spec: &SceneSpec, by: [f64; 3]) -> ViewSpec {
    let mut v = ViewSpec::framing(spec, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    v.target = [by[0], by[1], 2.0 + by[2]];
    v.yaw = 225.0;
    v.pitch = 25.0;
    v.distance = 40.0;
    v
}

/// The world's frame made resident for `v`, as the engine's streaming would.
fn resident(spec: &SceneSpec, v: &ViewSpec) -> WorldFrame {
    let world_spec = spec.world.as_ref().unwrap();
    let world = World::new(world_spec);
    let grid: WorldGrid = world.grid;
    let extent = world.extent().unwrap();
    let n = ring(world_spec.lod.error_px);
    let centre = lod_centre(v);
    let count = level_count(&grid, &extent, centre, n);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: world.colours.clone(),
        ring: n,
        levels: count,
        extent: Some(extent),
        world: world_spec.hash(),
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

/// `spec` drawn from `v`, with its world resident.
fn picture(gpu: &Gpu, renderer: &Renderer, spec: &SceneSpec, v: &ViewSpec) -> Vec<u8> {
    let world = resident(spec, v);
    let frame = Frame {
        scene: spec,
        view: v,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: cav_sim::PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&world),
        lod: None,
    };
    // The first frame streams the meshes in; the second is the picture of what is resident.
    let _ = renderer.render_rgba(gpu, Frame { world: Some(&world), ..frame_like(&frame) }, SIZE);
    renderer.render_rgba(gpu, frame, SIZE).expect("render")
}

/// A copy of `f` (a `Frame` holds references only).
fn frame_like<'a>(f: &Frame<'a>) -> Frame<'a> {
    Frame {
        scene: f.scene,
        view: f.view,
        highlight: None,
        time: f.time,
        content: cav_sim::PaneContent::Scene,
        span: None,
        voxels: None,
        world: f.world,
        lod: None,
    }
}

/// The fraction of pixels differing by more than `tolerance` in some channel.
fn differ(a: &[u8], b: &[u8], tolerance: u8) -> f64 {
    let n = a.len() / 4;
    let count = (0..n).filter(|i| (0..3).any(|c| a[4 * i + c].abs_diff(b[4 * i + c]) > tolerance)).count();
    count as f64 / n as f64
}

/// Fails with the differing pixels listed and a mask picture (`far-<label>-mask.ppm`, differing
/// pixels red over the near picture, in `CARGO_TARGET_TMPDIR`) when `a` and `b` differ by more
/// than `tolerance` anywhere beyond `allowed` (a fraction of the pixels).
fn same(label: &str, a: &[u8], b: &[u8], tolerance: u8, allowed: f64) {
    let n = a.len() / 4;
    let wrong: Vec<usize> =
        (0..n).filter(|i| (0..3).any(|c| a[4 * i + c].abs_diff(b[4 * i + c]) > tolerance)).collect();
    if wrong.len() as f64 / n as f64 <= allowed {
        return;
    }
    let mut ppm = format!("P6\n{} {}\n255\n", SIZE[0], SIZE[1]).into_bytes();
    for i in 0..n {
        let hit = wrong.binary_search(&i).is_ok();
        ppm.extend(if hit { [255, 0, 0] } else { [a[4 * i] / 2, a[4 * i + 1] / 2, a[4 * i + 2] / 2] });
    }
    let path = format!("{}/far-{label}-mask.ppm", env!("CARGO_TARGET_TMPDIR"));
    let _ = std::fs::write(&path, ppm);
    let listed: Vec<String> = wrong
        .iter()
        .take(40)
        .map(|i| {
            let (x, y) = (i % SIZE[0] as usize, i / SIZE[0] as usize);
            format!("({x},{y}) near {:?} far {:?}", &a[4 * i..4 * i + 3], &b[4 * i..4 * i + 3])
        })
        .collect();
    panic!("{label}: {} of {n} pixels differ (mask: {path}): {listed:?}", wrong.len());
}

#[test]
fn gpu_town_draws_the_same_far_from_the_origin() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let near_spec = town();
    let near = picture(&gpu, &renderer, &near_spec, &view(&near_spec, [0.0; 3]));
    assert!(near.chunks(4).any(|p| p[..3] != near[..3]), "a picture with something in it");

    // 1. Dyadic: the same pixels.
    let shift = [16_777_216.0, -8_388_608.0, 0.0];
    let far_spec = near_spec.shifted(shift).unwrap();
    let far = picture(&gpu, &renderer, &far_spec, &view(&far_spec, shift));
    same("2^24", &near, &far, 0, 0.0);

    // 2. 1e7 m, not dyadic: within this task's rule (1 in 10⁴ over 2/255).
    let shift = [1.0e7, -7.0e6, 0.0];
    let planet_spec = near_spec.shifted(shift).unwrap();
    let planet = picture(&gpu, &renderer, &planet_spec, &view(&planet_spec, shift));
    same("1e7", &near, &planet, 2, 1e-4);

    // 3. Control: the camera left at the origin does not see the moved world.
    let lost = picture(&gpu, &renderer, &far_spec, &view(&far_spec, [0.0; 3]));
    assert!(differ(&near, &lost, 0) > 0.1, "control: a camera that is not moved draws another picture");
}
