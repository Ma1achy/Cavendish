//! `TASK-S25-55` (the LOD transitions measured first, `docs/research/lod-transitions.md` §6, §8;
//! `docs/slices/S25.md` §7.49): the GPU side of the **before** numbers. **Built and checked on a
//! machine with no GPU; first run on the owner's PC** (the report lists what to run).
//!
//! What it measures, on the real renderer and the real streaming:
//!
//! * **The swap log** (`WorldGpu::swap_log`): over a 600-frame climb, dive and sweep of the
//!   `town` at the application's page rate of building (and, as the control that separates the
//!   streaming from the cut, with every frame's streaming finished first), which node changed
//!   level in which frame, from what to what; how many swaps a node had, how many of them were
//!   coarsenings, how many came back. The text of each log is written to
//!   `target/lod-swaps/` for the record.
//! * **What the nearest level-3 item is** (note §8 item 1, the owner's orange slabs): per frame,
//!   the distance of the nearest level-3 item and whether it was a stand-in; the most stand-ins
//!   a frame had by level.
//! * **The far field cut** (§8 item 2): the frames whose notes say the far field was cut.
//! * **Pictures** (§8 item 3): the town tinted by level and untinted from eye heights of 2, 20
//!   and 100 m, and with the stand-ins hidden, when `CAV_LOD_OUT` names a folder.
//!
//! Criteria, written first. `swap_log_counts_what_moves_and_nothing_else`: with the camera still
//! and the streaming finished, the log holds no swap (the instrument has no noise of its own);
//! with the camera flying it holds some (the control arm of that criterion: an instrument that
//! counts nothing would pass the first half). The flights' own numbers are **measurements**, not
//! asserted: `LT-7` (`TASK-S25-60`) turns them into pass-or-fail on the day the handover is
//! one-way; until then the test says only that they were measured and writes them.

use cav_core::Vec3;
use cav_core::voxel::Aabb;
use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::{PaneTarget, Renderer};
use cav_sim::world::clipmap::{lod_centre, ring};
use cav_sim::world::lod_audit::Flight;
use cav_sim::world::lod_view::WorldOverlay;
use cav_sim::world::swap_log::SwapLog;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// Builds a frame at the application's page rate (`cav_engine::world::MAX_BUILDS_PER_POLL` is
/// the native one; the page's is smaller), as `gpu_holes.rs` does.
const PAGE: usize = 6;
/// Meshes made a frame at the page rate.
const PAGE_MESHES: usize = 48;

/// How a flight's streaming runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Streamed {
    /// `PAGE` builds a frame: what the application does when the camera moves faster than it builds.
    AtPageRate,
    /// Every frame's streaming finished before it is drawn: only the cut changes.
    Finished,
}

/// The town's extent for the flights, metres.
fn extent() -> Aabb {
    Aabb::new(Vec3::new(-100.0, -100.0, -6.0), Vec3::new(100.0, 100.0, 24.0))
}

/// The view with its eye at `eye` looking along `yaw` degrees, pitched 25° down.
fn view_from(template: &ViewSpec, eye: Vec3, tinted: bool) -> ViewSpec {
    let mut v = template.clone();
    v.yaw = 45.0;
    v.pitch = 25.0;
    v.distance = 1.0;
    let back = Vec3::from_array(v.basis().0);
    let target = eye - back * v.distance;
    v.target = target.to_array();
    if tinted {
        v.overlay.world = WorldOverlay::Level;
    }
    debug_assert!((lod_centre(&v) - eye).length() < 1e-9);
    v
}

/// What one flight left.
struct Report {
    log: SwapLog,
    /// The nearest level-3 item's distance by frame, and whether it stood in.
    nearest_l3: Vec<Option<(f64, bool)>>,
    /// The most stand-ins a frame had, by level 0 to 5.
    most_stand_ins: [usize; 6],
    /// Frames whose notes said the far field was cut.
    cut_frames: usize,
}

fn fly(gpu: &Gpu, spec: &SceneSpec, flight: Flight, wobble: f64, how: Streamed, tinted: bool) -> Report {
    let renderer = Renderer::new(gpu);
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.swap_log = Some(Box::default());
        if how == Streamed::AtPageRate {
            world.meshes_a_frame = Some(PAGE_MESHES);
        }
    }
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    let contents = [PaneContent::Scene];
    let extent = extent();
    let grid = cav_sim::world::World::new(spec.world.as_ref().expect("a world")).grid;
    let mut report =
        Report { log: SwapLog::new(), nearest_l3: Vec::new(), most_stand_ins: [0; 6], cut_frames: 0 };
    let first = view_from(&template, flight.at(0, &extent, wobble), tinted);
    streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    for f in 0..600u32 {
        let eye = flight.at(f, &extent, wobble);
        let view = view_from(&template, eye, tinted);
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        match how {
            Streamed::AtPageRate => {
                streaming.step(PAGE, f64::INFINITY);
            }
            Streamed::Finished => {
                while streaming.pending() > 0 {
                    streaming.step(usize::MAX, f64::INFINITY);
                }
            }
        }
        let frame = cav_render::Frame {
            scene: &bare,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: None,
        };
        renderer.draw(gpu, &target, frame).unwrap();
        let world = renderer.world_parts().1.lock().unwrap();
        let mut nearest: Option<(f64, bool)> = None;
        let mut stand = [0usize; 6];
        for &(level, key, standing) in &world.items {
            if standing {
                stand[usize::from(level).min(5)] += 1;
            }
            if level == 3 {
                let b = grid.brick_box(3, key);
                let c = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
                let d =
                    Vec3::new(c(eye.x, b.lo.x, b.hi.x), c(eye.y, b.lo.y, b.hi.y), c(eye.z, b.lo.z, b.hi.z))
                        .length();
                if nearest.is_none_or(|(n, _)| d < n) {
                    nearest = Some((d, standing));
                }
            }
        }
        for l in 0..6 {
            report.most_stand_ins[l] = report.most_stand_ins[l].max(stand[l]);
        }
        report.nearest_l3.push(nearest);
        drop(world);
        if renderer.world_counts().1.iter().any(|n| n.starts_with("far field cut")) {
            report.cut_frames += 1;
        }
    }
    report.log = *renderer.world_parts().1.lock().unwrap().swap_log.take().expect("the log was set");
    report
}

fn record(name: &str, report: &Report) {
    let t = report.log.tally();
    let nearest = report.nearest_l3.iter().flatten().map(|(d, _)| *d).fold(f64::INFINITY, f64::min);
    let standing = report.nearest_l3.iter().flatten().filter(|(_, s)| *s).count();
    println!(
        "LT-7 gpu {name}: {t:?}; nearest level-3 item {nearest:.1} m, a stand-in in {standing} frames; most stand-ins a frame by level {:?}; far field cut in {} frames",
        report.most_stand_ins, report.cut_frames
    );
    let dir = std::path::Path::new("target/lod-swaps");
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(format!("{name}.txt")), report.log.to_text());
}

#[test]
fn gpu_swap_log_counts_what_moves_and_nothing_else() {
    let spec = cav_sim::load("town").expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    // A still camera (the sweep's first frame held) over a finished streaming.
    let renderer = Renderer::new(&gpu);
    renderer.world_parts().1.lock().unwrap().swap_log = Some(Box::default());
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let view = view_from(&template, Flight::Sweep.at(0, &extent(), 0.0), true);
    let mut streaming = Streaming::default();
    streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    for _ in 0..30 {
        let frame = cav_render::Frame {
            scene: &bare,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: None,
        };
        renderer.draw_complete(&gpu, &target, frame).unwrap();
    }
    let still = renderer.world_parts().1.lock().unwrap().swap_log.take().unwrap();
    println!("still camera: {:?}", still.tally());
    assert_eq!(
        still.tally().swaps,
        0,
        "a still camera over a finished streaming changed what is drawn: {:?}",
        still.swaps()
    );
    assert_eq!(ring(4.0), 16, "the audits assume today's ring");
    // Control arm: the same instrument over a flight records swaps.
    let moving = fly(&gpu, &spec, Flight::Sweep, 4.0, Streamed::Finished, true);
    assert!(moving.log.tally().swaps > 0, "the swap log counted nothing over a 600-frame sweep");
    assert_eq!(moving.log.frames(), 600);
}

fn flights(scene: &str, how: Streamed) {
    let spec = cav_sim::load(scene).expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    for flight in Flight::ALL {
        let report = fly(&gpu, &spec, flight, 4.0, how, true);
        record(&format!("{scene}-{flight:?}-{how:?}").to_lowercase(), &report);
        assert_eq!(report.log.frames(), 600);
    }
}

#[test]
fn gpu_swap_log_town_flights_at_the_page_rate() {
    flights("town", Streamed::AtPageRate);
}

#[test]
fn gpu_swap_log_town_flights_with_the_streaming_finished() {
    flights("town", Streamed::Finished);
}

/// The same flights over `stress-1e10` (review: the town alone is not the far field the cut
/// matters for); the flights' path is the town's extent, which the kilometre scene contains.
#[test]
fn gpu_swap_log_stress_flights_at_the_page_rate() {
    flights("stress-1e10", Streamed::AtPageRate);
}

#[test]
fn gpu_swap_log_stress_flights_with_the_streaming_finished() {
    flights("stress-1e10", Streamed::Finished);
}

/// The pictures of §8 item 3 and, with the stand-ins hidden, of item 1: written when `CAV_LOD_OUT`
/// names a folder; the test passes without one (nothing to write).
#[test]
fn gpu_the_town_tinted_and_untinted_at_three_eye_heights() {
    let Ok(out) = std::env::var("CAV_LOD_OUT") else { return };
    let spec = cav_sim::load("town").expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    let size = [960u32, 540];
    let target = PaneTarget::new(&gpu, size);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    for height in [2.0, 20.0, 100.0] {
        for tinted in [false, true] {
            for hidden in [false, true] {
                let view = view_from(&template, Vec3::new(0.0, -40.0, height), tinted);
                renderer.world_parts().1.lock().unwrap().stand_ins_hidden = hidden;
                let mut streaming = Streaming::default();
                streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
                while streaming.pending() > 0 {
                    streaming.step(usize::MAX, f64::INFINITY);
                }
                let frame = cav_render::Frame {
                    scene: &bare,
                    view: &view,
                    highlight: None,
                    time: cav_core::time::Time::ZERO,
                    content: PaneContent::Scene,
                    span: None,
                    voxels: None,
                    world: streaming.frame(),
                    lod: None,
                };
                renderer.draw_complete(&gpu, &target, frame).unwrap();
                let rgba = gpu.read_rgba8(target.texture()).unwrap();
                let name = format!(
                    "{out}/town-h{height:.0}-{}-{}.png",
                    if tinted { "tinted" } else { "plain" },
                    if hidden { "no-stand-ins" } else { "all" }
                );
                std::fs::write(name, cav_render::encode_png(&rgba, size).unwrap()).unwrap();
            }
        }
    }
}
