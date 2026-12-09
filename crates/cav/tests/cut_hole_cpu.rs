//! A CPU check of the one hole the build PC found at frame 130 of the cut flight over `town` cut to
//! 50 m, HIGH, at 160 m/s (TASK-S25-63): is the cut drawn at that view a partition of the world's
//! matter (no gap that no node draws, no overlap)? No GPU. Slow in the dev profile (about 30 s), so
//! ignored: `cargo test -p cav --test cut_hole_cpu -- --ignored --nocapture`.

mod common;

use std::sync::Arc;

use cav_engine::world::Streaming;
use cav_sim::world::World;
use cav_sim::world::cut::{WorldCut, partition_defects};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, ViewSpec};

/// `HIGH` of `gpu_holes`: radius 30 m, 45 degrees down, 56 m behind its target.
fn high(template: &ViewSpec, along: f64) -> ViewSpec {
    let angle = along / 30.0;
    let mut v = template.clone();
    v.target = [30.0 * angle.cos(), 30.0 * angle.sin(), 0.0];
    v.yaw = (angle + std::f64::consts::FRAC_PI_2).to_degrees() + 180.0;
    v.pitch = 45.0;
    v.distance = 56.0;
    v
}

#[test]
#[ignore = "a CPU check of the PC's frame-130 hole"]
fn the_cut_at_frame_130_is_a_partition() {
    let whole = cav_sim::load("town").unwrap();
    for (name, spec) in [("town cut to 50 m", cav_sim::dev::cut_down(&whole, 50.0)), ("town", whole)] {
        let mut bare = spec.clone();
        bare.array.towers.clear();
        let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
        let contents = [PaneContent::Scene];
        let mut s = Streaming::default();
        s.use_cut = true;
        let first = high(&template, 0.0);
        s.refresh(&bare, std::slice::from_ref(&first), &contents);
        while s.pending() > 0 {
            s.step(usize::MAX, f64::INFINITY);
            if s.take_cut_dirty() {
                s.refresh(&bare, std::slice::from_ref(&first), &contents);
            }
        }
        let world = Arc::new(World::new(bare.world.as_ref().unwrap()));
        let source = WorldCut::new(&world).expect("matter");
        let mut previous = first.clone();
        for f in 1..=135 {
            let view = high(&template, f as f64 * 160.0 / 60.0);
            let mut panned = previous.clone();
            panned.target = view.target;
            s.refresh(&bare, std::slice::from_ref(&panned), &contents);
            s.refresh(&bare, std::slice::from_ref(&view), &contents);
            previous = view.clone();
            s.step(6, f64::INFINITY);
            if s.take_cut_dirty() {
                s.refresh(&bare, std::slice::from_ref(&view), &contents);
            }
            if (125..=135).contains(&f) {
                let list = s.cut_list(0).unwrap();
                let (holes, overlaps) = partition_defects(&source, list);
                println!("{name}: frame {f}: {} nodes, {holes} holes, {overlaps} overlaps", list.len());
                assert_eq!((holes, overlaps), (0, 0), "{name}: the cut at frame {f} is not a partition");
                if let Some(ground) = common::Ground::of(&spec) {
                    let (past, bare_over, bare_without) = twin(&world, &view, &ground, list);
                    println!(
                        "{name}: frame {f}: {past} pixels look past the world's edge; pixels over the world \
                         with no node under them: {bare_over} with the cut, {bare_without} without its finest nodes"
                    );
                    assert_eq!(bare_over, 0, "{name}: the cut leaves ground uncovered at frame {f}");
                    assert!(
                        bare_without > 0,
                        "control: without the finest nodes the rule finds uncovered ground"
                    );
                    if f == 130 {
                        // The 50 m world's edge is in view at frame 130; the whole town's is not.
                        assert_eq!(
                            past > 0,
                            name.contains("cut to"),
                            "{name}: the edge in view at frame 130"
                        );
                    }
                }
            }
        }
    }
}

/// The CPU twin of the flight's hole count for the picture of `view`: `(pixels looking past the
/// world's edge, pixels over the world with no node of `list` under their ground point, the same
/// with the finest level's nodes taken out of `list`)`. A pixel's ground point is where its
/// centre's ray meets the ground plane; a node is under it when its box holds that point.
fn twin(
    world: &World,
    view: &ViewSpec,
    ground: &common::Ground,
    list: &[cav_sim::world::cut::NodeKey],
) -> (usize, usize, usize) {
    let size = [480u32, 270];
    let over = common::over_the_world(view, size, ground);
    let finest = list.iter().map(|n| n.0).min().unwrap_or(0);
    let grid = world.grid();
    /// A node's level, xy corners and z range.
    type Footprint = (u8, [f64; 2], [f64; 2], [f64; 2]);
    let boxes: Vec<Footprint> = list
        .iter()
        .map(|&(l, k)| {
            let b = grid.brick_box(l, k);
            (l, [b.lo.x, b.lo.y], [b.hi.x, b.hi.y], [b.lo.z, b.hi.z])
        })
        .collect();
    let covered = |at: [f64; 2], skip_finest: bool| {
        boxes.iter().any(|(l, lo, hi, z)| {
            !(skip_finest && *l == finest)
                && (0..2).all(|k| (lo[k]..=hi[k]).contains(&at[k]))
                && (z[0]..=z[1]).contains(&ground.z)
        })
    };
    let (mut past, mut bare, mut bare_without) = (0, 0, 0);
    for (i, over) in over.iter().enumerate() {
        if !over {
            past += 1;
            continue;
        }
        let (x, y) = ((i % 480) as f64 + 0.5, (i / 480) as f64 + 0.5);
        let at = common::ground_hit(view, size, ground, x, y).expect("over the world");
        bare += usize::from(!covered(at, false));
        bare_without += usize::from(!covered(at, true));
    }
    (past, bare, bare_without)
}
