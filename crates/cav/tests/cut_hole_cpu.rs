//! A CPU check of the one hole the build PC found at frame 130 of the cut flight over `town` cut to
//! 50 m, HIGH, at 160 m/s (TASK-S25-63): is the cut drawn at that view a partition of the world's
//! matter (no gap that no node draws, no overlap)? No GPU. Slow in the dev profile (about 30 s), so
//! ignored: `cargo test -p cav --test cut_hole_cpu -- --ignored --nocapture`.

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
            }
        }
    }
}
