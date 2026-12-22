//! What the GPU is fed, on the CPU (TASK-S24-03, K2): the world's resident frame for `town` cut to
//! a 96 m window at 0.125 m (the scene of `gpu_far`), built at the origin and moved by `2²⁴` m, is
//! the same: the same levels, ring and keys, and the same chunks' and bricks' cells. Criterion,
//! written first: no difference anywhere. Control: a frame made for another camera differs (the
//! comparison can fail). Added after `gpu_town_draws_the_same_far_from_the_origin` failed on the
//! owner's GPU with 4 pixels of 129,600 differing.

use std::sync::Arc;

use cav_core::voxel::world::{ChunkCells, WorldGrid};
use cav_sim::world::clipmap::{WorldFrame, level_count, levels, lod_centre, ring};
use cav_sim::world::{PieceKind, World};
use cav_sim::{DrawStyle, NamedView, Projection, SceneSpec, ViewSpec, dev};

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

/// A difference between two frames, described, or `None`.
fn compare(a: &WorldFrame, b: &WorldFrame) -> Option<String> {
    if (a.ring, a.levels) != (b.ring, b.levels) {
        return Some(format!("ring/levels {:?} vs {:?}", (a.ring, a.levels), (b.ring, b.levels)));
    }
    let (mut ka, mut kb): (Vec<_>, Vec<_>) =
        (a.chunks.keys().copied().collect(), b.chunks.keys().copied().collect());
    ka.sort();
    kb.sort();
    if ka != kb {
        return Some(format!("chunk keys differ: {} vs {}", ka.len(), kb.len()));
    }
    for k in &ka {
        if format!("{:?}", a.chunks[k]) != format!("{:?}", b.chunks[k]) {
            return Some(format!("chunk {k:?} differs"));
        }
    }
    let (mut ba, mut bb): (Vec<_>, Vec<_>) =
        (a.bricks.keys().copied().collect(), b.bricks.keys().copied().collect());
    ba.sort();
    bb.sort();
    if ba != bb {
        return Some(format!("brick keys differ: {} vs {}", ba.len(), bb.len()));
    }
    for k in &ba {
        if format!("{:?}", a.bricks[k]) != format!("{:?}", b.bricks[k]) {
            return Some(format!("brick {k:?} differs"));
        }
    }
    None
}

#[test]
fn the_resident_frame_is_the_same_far_from_the_origin() {
    let near_spec = town();
    let near = resident(&near_spec, &view(&near_spec, [0.0; 3]));
    assert!(!near.chunks.is_empty() && !near.bricks.is_empty());
    let shift = [16_777_216.0, -8_388_608.0, 0.0];
    let far_spec = near_spec.shifted(shift).unwrap();
    let far = resident(&far_spec, &view(&far_spec, shift));
    assert_eq!(compare(&near, &far), None, "2^24 m away");
    // Control: a frame for another camera is a different frame.
    let other = resident(&near_spec, &view(&near_spec, [30.0, 0.0, 0.0]));
    assert!(compare(&near, &other).is_some(), "control: another camera, another frame");
}
