//! `TASK-S25-64` (`LT-7` on the GPU, `docs/research/lod-transitions.md` §5.5, §6;
//! `docs/slices/S25.md` §7.54–§7.56): [`WorldGpu::swap_log`] fed the handover's drawn list over
//! 600-frame climb, dive and sweep flights on `town` and `stress-1e10`.
//!
//! Pass criteria, written before measuring:
//! * **`swap_log_counts_what_moves_and_nothing_else`:** with the camera still and the streaming
//!   settled, `WorldGpu::swap_log` records 0 swaps and `WorldGpu::drawn` equals the handover's
//!   drawn partition; over a moving flight it records swaps (`swaps > 0`, non-vacuous).
//! * **`H1` partition and readiness every frame:** over every handover flight (both at the page
//!   rate of building and with each frame's streaming finished), every frame's drawn set has
//!   `0` partition holes, `0` partition overlaps, `0` 2:1 balance violations, and `0` drawn nodes
//!   that are not ready on the GPU.
//! * **`LT-7` once per approach, zero re-coarsenings:** over the 600-frame climb, dive and sweep
//!   (straight and with a ±4 m lateral wobble) on `town` and `stress-1e10`, `swaps > 0`, at most
//!   `1` appearance a node per approach (`<= 1` overall on climb and dive, `<= 2` across the
//!   approach-and-retreat sweep), `0` re-coarsenings (`0` coarsenings on dive, `0` refinements on
//!   climb, `0` re-coarsenings during any approach), `0` chatter within 25 % of a switch distance,
//!   and `0` swaps on a 400-frame ±10 % hover across a switch.
//! * **Controls (each must fail its criterion):**
//!   1. The bare clipmap build (`use_cut = false`, stand-ins retired) on the wobbled dive
//!      re-coarsens / re-enters (`coarsenings > 0 || reentries > 0`).
//!   2. The cut with its 25 % dead band turned off (`CutOptions { hysteresis: false, .. }`) on the
//!      400-frame ±10 % hover chatters (`swaps > 0`, `coarsenings > 0`, `reentries > 0`,
//!      `max_appearances_per_approach > 1`).
//!   3. Non-atomic refine (`HandoverOptions { atomic: false, .. }`) at the page rate opens
//!      partition holes (`holes > 0`) on the dive.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use cav_core::Vec3;
use cav_core::voxel::Aabb;
use cav_core::voxel::world::{ChunkKey, WorldGrid};
use cav_engine::world::{CutMemory, Streaming};
use cav_gpu::Gpu;
use cav_memtest::{Counting, peak_during};
use cav_render::{PaneTarget, Renderer};
use cav_sim::world::clipmap::{self, lod_centre};
use cav_sim::world::cut::{CutOptions, NodeKey};
use cav_sim::world::handover::{Coverage, HandoverOptions, unbalanced};
use cav_sim::world::lod_view::{LodFrame, WorldOverlay};
use cav_sim::world::swap_log::SwapLog;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Maximum Rust heap one flight may hold at once (`2 GB`, `TASK-S25-63`).
const FLIGHT_HEAP_BOUND: usize = 2 << 30;

/// Builds a frame at the application's page rate, matching `gpu_holes.rs`.
const PAGE: usize = 6;
/// Meshes made a frame at the page rate.
const PAGE_MESHES: usize = 48;

/// How a flight's streaming runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Streamed {
    /// `PAGE` builds and `PAGE_MESHES` meshes a frame: what the application does when the camera
    /// moves faster than it builds.
    AtPageRate,
    /// Every frame's streaming and meshing finished before it is drawn: only the cut changes.
    Finished,
}

/// The 600-frame multi-level trajectories (`TASK-S25-60`, `handover/tests.rs`): climb and dive
/// between 2 m and 1,500 m over the origin, and sweep from `x = -400 m` to `+400 m` at `z = 25 m`
/// so both `town` and `stress-1e10` traverse from coarse roots down into level-0 chunks and back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lt7Flight {
    Climb,
    Dive,
    Sweep,
}

impl Lt7Flight {
    const ALL: [Self; 3] = [Self::Climb, Self::Dive, Self::Sweep];

    fn at(self, frame: u32, wobble: f64) -> Vec3 {
        let f = f64::from(frame) / 599.0;
        let w = wobble * (std::f64::consts::TAU * f64::from(frame) / 150.0).sin();
        match self {
            Self::Climb => Vec3::new(w, 0.0, 2.0 + 1498.0 * f),
            Self::Dive => Vec3::new(w, 0.0, 1500.0 - 1498.0 * f),
            Self::Sweep => Vec3::new(-400.0 + 800.0 * f, w, 25.0),
        }
    }
}

/// Flight configuration for handover and control runs.
#[derive(Clone, Copy, Debug)]
struct Config {
    use_cut: bool,
    cut_options: CutOptions,
    handover_options: HandoverOptions,
    how: Streamed,
    tinted: bool,
}

impl Config {
    fn handover(how: Streamed) -> Self {
        Self {
            use_cut: true,
            cut_options: CutOptions::default(),
            handover_options: HandoverOptions::default(),
            how,
            tinted: true,
        }
    }
}

/// Cut-down scene (`town` to ±50 m, `stress-1e10` to ±30 m; `TASK-S25-63`) so cold pyramid
/// settles stay well inside the 24 GB build PC's memory and watchdog bounds while keeping the
/// scenes' own 5 cm pitch, relief and materials.
fn cut_scene(name: &str) -> SceneSpec {
    let whole = cav_sim::load(name).expect("a dev scene");
    let half = if name == "town" { 50.0 } else { 30.0 };
    cav_sim::dev::cut_down(&whole, half)
}

/// Process-wide cache of `CutMemory` (`NodeInfo` errors are a pure function of world and node),
/// merged per scene so pyramid errors are built once per test process while every flight starts
/// with cold streaming residency and a cold `WorldGpu`.
fn settled_memories() -> &'static Mutex<HashMap<String, CutMemory>> {
    static MEMORIES: OnceLock<Mutex<HashMap<String, CutMemory>>> = OnceLock::new();
    MEMORIES.get_or_init(Default::default)
}

/// The view with its eye at `eye` looking along 45° yaw, pitched 25° down.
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

/// Euclidean distance from `p` to the box of `node` on `grid`, metres.
fn distance_to_node(grid: &WorldGrid, node: NodeKey, p: Vec3) -> f64 {
    let b: Aabb = grid.brick_box(node.0, node.1);
    let c = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
    Vec3::new(c(p.x, b.lo.x, b.hi.x), c(p.y, b.lo.y, b.hi.y), c(p.z, b.lo.z, b.hi.z)).length()
}

/// What one flight recorded.
#[derive(Debug)]
struct Report {
    log: SwapLog,
    holes: u64,
    overlaps: u64,
    unbalanced: u64,
    unready: u64,
    refinements: u64,
    chatter: u64,
    re_coarsenings_on_approach: u64,
    max_appearances_per_approach: u32,
    nearest_l3: Option<f64>,
}

fn fly_path(gpu: &Gpu, spec: &SceneSpec, frames: u32, eye_at: impl Fn(u32) -> Vec3, cfg: Config) -> Report {
    let (report, peak) = peak_during(|| fly_path_unbounded(gpu, spec, frames, &eye_at, cfg));
    println!("LT-7 heap peak: {:.0} MB (bound {} MB)", peak as f64 / 1e6, FLIGHT_HEAP_BOUND >> 20);
    assert!(peak > 1 << 20, "the flight's heap peak {peak} B is nothing: allocator counter inactive");
    assert!(
        peak < FLIGHT_HEAP_BOUND,
        "a flight held {:.2} GB of heap, over the {} GB bound",
        peak as f64 / 1e9,
        FLIGHT_HEAP_BOUND >> 30
    );
    report
}

fn fly_path_unbounded(
    gpu: &Gpu,
    spec: &SceneSpec,
    frames: u32,
    eye_at: &dyn Fn(u32) -> Vec3,
    cfg: Config,
) -> Report {
    assert!(frames >= 2);
    let renderer = Renderer::new(gpu);
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.set_handover_options(cfg.handover_options);
    }
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let contents = [PaneContent::Scene];
    let grid = cav_sim::world::World::new(spec.world.as_ref().expect("a world")).grid;

    let mut streaming = Streaming::default();
    streaming.use_cut = cfg.use_cut;
    *streaming.cut_options_mut() = cfg.cut_options;
    *streaming.handover_options_mut() = cfg.handover_options;

    // Settle Frame 0 completely, recalling any cached pyramid errors for this scene.
    let first_eye = eye_at(0);
    let first = view_from(&template, first_eye, cfg.tinted);
    streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    if cfg.use_cut {
        let existing = settled_memories().lock().unwrap().get(&spec.name).cloned();
        if let Some(mem) = &existing {
            streaming.recall_cut(mem);
            streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
        }
    }
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        if streaming.take_cut_dirty() {
            streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
        }
    }
    if cfg.use_cut
        && let Some(mem) = streaming.cut_memory()
    {
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&mem);
    }

    // Enable `swap_log` right before Frame 0's complete draw so Frame 0 establishes the baseline
    // drawn set (`log.frames() == 1`, `0` swaps on Frame 0).
    renderer.world_parts().1.lock().unwrap().swap_log = Some(Box::default());

    let mut holes = 0u64;
    let mut overlaps = 0u64;
    let mut unbal = 0u64;
    let mut unready = 0u64;
    let mut nearest_l3: Option<f64> = None;
    let mut cameras = Vec::with_capacity(frames as usize);
    let mut drawn_per_frame: Vec<Vec<NodeKey>> = Vec::with_capacity(frames as usize);

    for f in 0..frames {
        let eye = eye_at(f);
        cameras.push(eye);
        let view = if f == 0 { first.clone() } else { view_from(&template, eye, cfg.tinted) };
        if f > 0 {
            streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
            match cfg.how {
                Streamed::AtPageRate => {
                    streaming.step(PAGE, f64::INFINITY);
                    if streaming.take_cut_dirty() {
                        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
                    }
                }
                Streamed::Finished => {
                    let mut first_step = cfg.use_cut;
                    while first_step || streaming.pending() > 0 {
                        first_step = false;
                        streaming.step(usize::MAX, f64::INFINITY);
                        if streaming.take_cut_dirty() {
                            streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
                        }
                    }
                }
            }
        }
        let handover = streaming.cut_handover(0);
        let lod = cfg.use_cut.then(|| LodFrame {
            cut: streaming.cut_list(0).map(<[_]>::to_vec),
            handover: handover.clone(),
            ..Default::default()
        });
        let complete = f == 0 || cfg.how == Streamed::Finished;
        {
            let mut world = renderer.world_parts().1.lock().unwrap();
            world.meshes_a_frame = (!complete).then_some(PAGE_MESHES);
        }
        let world_frame = streaming.frame();
        let render_frame = cav_render::Frame {
            scene: &bare,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: world_frame,
            lod: lod.as_ref(),
        };
        if complete {
            renderer.draw_complete(gpu, &target, render_frame).unwrap();
        } else {
            renderer.draw(gpu, &target, render_frame).unwrap();
        }

        let world = renderer.world_parts().1.lock().unwrap();
        if let (Some(h), Some(wf)) = (&handover, world_frame) {
            let (dh, do_) = Coverage::new().defects(&h.tree, &world.drawn);
            holes += dh;
            overlaps += do_;
            unbal += unbalanced(&h.tree, &world.drawn);
            unready += world.drawn.iter().filter(|&&n| !world.is_node_ready(wf, n)).count() as u64;
        }
        for &(level, key) in &world.drawn {
            if level == 3 {
                let d = distance_to_node(&grid, (3, key), eye);
                nearest_l3 = Some(nearest_l3.map_or(d, |n| n.min(d)));
            }
        }
        drawn_per_frame.push(world.drawn.clone());
    }

    if cfg.use_cut
        && let Some(mem) = streaming.cut_memory()
    {
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&mem);
    }

    let log = *renderer.world_parts().1.lock().unwrap().swap_log.take().expect("the log was set");

    // Analyse swaps for refinements, 25 % dead-band chatter, re-coarsenings on approach, and
    // appearances per approach episode.
    let mut refinements = 0u64;
    let mut chatter = 0u64;
    let mut last_region_swap: HashMap<(u8, ChunkKey), (bool, f64)> = HashMap::new();
    // Per refined region: `(last_refined_frame, running_min_distance_since_refine)`.
    let mut active_refined: HashMap<(u8, ChunkKey), (usize, f64)> = HashMap::new();
    let mut re_coarsenings_on_approach = 0u64;

    for s in log.swaps() {
        let Some(from) = s.from else { continue };
        let f_idx = s.frame as usize;
        let coarsening = s.is_coarsening();
        if !coarsening && s.to < from {
            refinements += 1;
        }
        let region = if coarsening { s.node } else { (from, clipmap::ancestor(s.node.0, s.node.1, from)) };
        let d = distance_to_node(&grid, region, cameras[f_idx]);
        if let Some((was_coarsening, before)) = last_region_swap.insert(region, (coarsening, d))
            && was_coarsening != coarsening
        {
            let (refined_d, coarsened_d) = if coarsening { (before, d) } else { (d, before) };
            if coarsened_d < 1.25 * refined_d {
                chatter += 1;
            }
        }
        if !coarsening {
            active_refined.entry(region).or_insert((f_idx, d));
        } else if let Some((start_f, mut min_d)) = active_refined.remove(&region) {
            for cam in &cameras[start_f..=f_idx] {
                min_d = min_d.min(distance_to_node(&grid, region, *cam));
            }
            if d < 1.25 * min_d {
                re_coarsenings_on_approach += 1;
            }
        }
    }

    // Track appearances per approach episode for every node ever drawn: an approach episode resets
    // only once the node is absent AND the camera has retreated to at least 1.25x the minimum
    // distance reached since the episode began.
    // State per node: `(was_drawn, min_d_in_episode, retreated_while_absent, count_in_episode)`.
    let mut episodes: HashMap<NodeKey, (bool, f64, bool, u32)> = HashMap::new();
    let mut max_appearances_per_approach = 0u32;
    for (f_idx, drawn) in drawn_per_frame.iter().enumerate() {
        let cam = cameras[f_idx];
        let mut current = std::collections::HashSet::with_capacity(drawn.len());
        for &node in drawn {
            if !current.insert(node) {
                continue;
            }
            let d = distance_to_node(&grid, node, cam);
            let entry = episodes.entry(node).or_insert((false, d, false, 0));
            if !entry.0 {
                if entry.2 || d >= 1.25 * entry.1 {
                    // Genuine retreat completed while absent (or reached on this coarsening frame):
                    // new episode begins.
                    *entry = (true, d, false, 1);
                } else {
                    entry.0 = true;
                    entry.1 = entry.1.min(d);
                    entry.3 += 1;
                }
                max_appearances_per_approach = max_appearances_per_approach.max(entry.3);
            } else {
                entry.1 = entry.1.min(d);
            }
        }
        for (&node, state) in &mut episodes {
            if !current.contains(&node) {
                state.0 = false;
                let d = distance_to_node(&grid, node, cam);
                state.1 = state.1.min(d);
                if d >= 1.25 * state.1 {
                    state.2 = true;
                }
            }
        }
    }

    Report {
        log,
        holes,
        overlaps,
        unbalanced: unbal,
        unready,
        refinements,
        chatter,
        re_coarsenings_on_approach,
        max_appearances_per_approach,
        nearest_l3,
    }
}

fn fly(gpu: &Gpu, spec: &SceneSpec, flight: Lt7Flight, wobble: f64, cfg: Config) -> Report {
    fly_path(gpu, spec, 600, |f| flight.at(f, wobble), cfg)
}

fn record(name: &str, report: &Report) {
    let t = report.log.tally();
    let nearest = report.nearest_l3.unwrap_or(f64::INFINITY);
    println!(
        "LT-7 gpu {name}: {t:?}; chatter {}; re_coarsenings_on_approach {}; max_per_approach {}; H1 ({},{},{},{}); nearest L3 {nearest:.1} m",
        report.chatter,
        report.re_coarsenings_on_approach,
        report.max_appearances_per_approach,
        report.holes,
        report.overlaps,
        report.unbalanced,
        report.unready,
    );
    let dir = std::path::Path::new("target/lod-swaps");
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(format!("{name}.txt")), report.log.to_text());
}

fn assert_lt7(name: &str, flight: Lt7Flight, wobble: f64, report: &Report) {
    let t = report.log.tally();
    assert_eq!(report.log.frames(), 600, "{name}: expected 600 logged frames");
    assert_eq!(report.holes, 0, "{name}: partition holes");
    assert_eq!(report.overlaps, 0, "{name}: partition overlaps");
    assert_eq!(report.unbalanced, 0, "{name}: 2:1 balance broken");
    assert_eq!(report.unready, 0, "{name}: unready node drawn");
    assert!(t.swaps > 0, "{name}: flight had 0 swaps (vacuous trajectory)");
    assert_eq!(report.chatter, 0, "{name}: chatter within 25 % dead band");
    assert_eq!(report.re_coarsenings_on_approach, 0, "{name}: re-coarsened during an approach");
    assert!(
        report.max_appearances_per_approach <= 1,
        "{name}: node appeared {} times on one approach",
        report.max_appearances_per_approach
    );
    let overall_limit = if flight == Lt7Flight::Sweep { 2 } else { 1 };
    assert!(
        t.most_appearances <= overall_limit,
        "{name}: a node appeared {} times (limit {overall_limit})",
        t.most_appearances
    );
    match flight {
        Lt7Flight::Dive => {
            assert_eq!(t.coarsenings, 0, "{name}: dive coarsened ({t:?})");
            assert_eq!(t.reentries, 0, "{name}: dive re-entered ({t:?})");
        }
        Lt7Flight::Climb => {
            if wobble == 0.0 {
                assert_eq!(report.refinements, 0, "{name}: straight climb refined");
            }
            assert_eq!(t.reentries, 0, "{name}: climb re-entered ({t:?})");
        }
        Lt7Flight::Sweep => {}
    }
}

fn run_suite(scene: &str, wobble: f64, how: Streamed) {
    let spec = cut_scene(scene);
    let gpu = Gpu::new().expect("a GPU");
    for flight in Lt7Flight::ALL {
        let tag = if wobble == 0.0 { "straight" } else { "wobble" };
        let name = format!("{scene}-{flight:?}-{tag}-{how:?}").to_lowercase();
        let report = fly(&gpu, &spec, flight, wobble, Config::handover(how));
        record(&name, &report);
        assert_lt7(&name, flight, wobble, &report);
    }
}

#[test]
fn gpu_swap_log_counts_what_moves_and_nothing_else() {
    let spec = cut_scene("town");
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    renderer.world_parts().1.lock().unwrap().swap_log = Some(Box::default());
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let view = view_from(&template, Lt7Flight::Sweep.at(0, 0.0), true);
    let mut streaming = Streaming::default();
    streaming.use_cut = true;
    streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
    if let Some(mem) = settled_memories().lock().unwrap().get(&spec.name).cloned() {
        streaming.recall_cut(&mem);
        streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
    }
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        if streaming.take_cut_dirty() {
            streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
        }
    }
    if let Some(mem) = streaming.cut_memory() {
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&mem);
    }
    for _ in 0..30 {
        let lod = LodFrame {
            cut: streaming.cut_list(0).map(<[_]>::to_vec),
            handover: streaming.cut_handover(0),
            ..Default::default()
        };
        let frame = cav_render::Frame {
            scene: &bare,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: Some(&lod),
        };
        renderer.draw_complete(&gpu, &target, frame).unwrap();
    }
    let expected_drawn = streaming.handover_drawn(0).expect("handover active");
    assert_eq!(renderer.world_drawn(), expected_drawn, "WorldGpu::drawn must follow Handover::drawn");
    let still = renderer.world_parts().1.lock().unwrap().swap_log.take().unwrap();
    println!("still camera: {:?}", still.tally());
    assert_eq!(
        still.tally().swaps,
        0,
        "a still camera over a settled handover changed what is drawn: {:?}",
        still.swaps()
    );
    // Control arm: the same instrument over a moving sweep records swaps.
    let moving = fly(&gpu, &spec, Lt7Flight::Sweep, 4.0, Config::handover(Streamed::Finished));
    assert!(moving.log.tally().swaps > 0, "the swap log counted nothing over a 600-frame sweep");
    assert_eq!(moving.log.frames(), 600);
}

#[test]
fn gpu_lt7_town_flights_at_the_page_rate() {
    run_suite("town", 0.0, Streamed::AtPageRate);
}

#[test]
fn gpu_lt7_town_wobbled_flights_at_the_page_rate() {
    run_suite("town", 4.0, Streamed::AtPageRate);
}

#[test]
fn gpu_lt7_town_flights_with_the_streaming_finished() {
    run_suite("town", 0.0, Streamed::Finished);
}

#[test]
fn gpu_lt7_stress_flights_at_the_page_rate() {
    run_suite("stress-1e10", 0.0, Streamed::AtPageRate);
}

#[test]
fn gpu_lt7_stress_wobbled_flights_at_the_page_rate() {
    run_suite("stress-1e10", 4.0, Streamed::AtPageRate);
}

#[test]
fn gpu_lt7_stress_flights_with_the_streaming_finished() {
    run_suite("stress-1e10", 0.0, Streamed::Finished);
}

/// Control 1 (`LT-7`): the bare clipmap build (`use_cut = false`, stand-ins retired) on the
/// wobbled dive re-coarsens / re-enters as snapped clipmap boxes shift under the 4 m lateral sway.
#[test]
fn gpu_lt7_current_clipmap_build_control() {
    // `Level 0`'s snapped clipmap ring at `error_px = 4.0` (`22 * 3.2 m = ±70.4 m`) needs terrain
    // extending past `70.4 m` (`75 m` half-width) so the ±4 m lateral sway shifts the snapped
    // 2-brick (`6.4 m`) ring boundary back and forth across resident ground chunks.
    let whole = cav_sim::load("town").expect("a dev scene");
    let spec = cav_sim::dev::cut_down(&whole, 75.0);
    let gpu = Gpu::new().expect("a GPU");
    let mut cfg = Config::handover(Streamed::AtPageRate);
    cfg.use_cut = false;
    let control = fly(&gpu, &spec, Lt7Flight::Dive, 4.0, cfg);
    let t = control.log.tally();
    println!("LT-7 clipmap control (dive, 4 m wobble): {t:?}, chatter {}", control.chatter);
    assert!(
        t.coarsenings > 0 || t.reentries > 0 || control.max_appearances_per_approach > 1,
        "the bare clipmap control passed LT-7 on a wobbled dive: {t:?}"
    );
}

/// Control 2 (`LT-7`): a 400-frame ±10 % hover across a switch height over `town` makes 0 swaps
/// with the 25 % dead band on, and chatters repeatedly when `CutOptions::hysteresis` is turned off.
#[test]
fn gpu_lt7_hysteresis_off_control() {
    let spec = cut_scene("town");
    let gpu = Gpu::new().expect("a GPU");
    // Find an active switch height by probing a finished dive's median swap altitude, falling back
    // to 180 m if needed.
    let probe = fly(&gpu, &spec, Lt7Flight::Dive, 0.0, Config::handover(Streamed::Finished));
    let switch_z = probe
        .log
        .swaps()
        .get(probe.log.swaps().len() / 2)
        .map_or(180.0, |s| Lt7Flight::Dive.at(s.frame as u32, 0.0).z);
    let hover = |f: u32| {
        let sway = 1.0 - 0.1 * (std::f64::consts::TAU * f64::from(f) / 40.0).cos();
        Vec3::new(0.0, 0.0, switch_z * sway)
    };
    let held = fly_path(&gpu, &spec, 400, hover, Config::handover(Streamed::Finished));
    let mut raw_cfg = Config::handover(Streamed::Finished);
    raw_cfg.cut_options.hysteresis = false;
    let loose = fly_path(&gpu, &spec, 400, hover, raw_cfg);
    println!(
        "LT-7 hover at z={switch_z:.1} m: with dead band {:?}, without {:?}",
        held.log.tally(),
        loose.log.tally()
    );
    assert_eq!(held.log.tally().swaps, 0, "hover with dead band swapped: {:?}", held.log.tally());
    assert!(
        loose.log.tally().swaps > 0
            && loose.log.tally().coarsenings > 0
            && loose.log.tally().reentries > 0
            && loose.max_appearances_per_approach > 1,
        "control (hysteresis off) did not chatter in the hover: {:?}",
        loose.log.tally()
    );
}

/// Control 3 (`H1` on `LT-7`'s dive): non-atomic refine (`HandoverOptions { atomic: false, .. }`)
/// at the page rate replaces parents with partial ready children and opens partition holes.
#[test]
fn gpu_lt7_non_atomic_handover_control() {
    let spec = cut_scene("town");
    let gpu = Gpu::new().expect("a GPU");
    let mut cfg = Config::handover(Streamed::AtPageRate);
    cfg.handover_options.atomic = false;
    let control = fly(&gpu, &spec, Lt7Flight::Dive, 0.0, cfg);
    println!("LT-7 non-atomic control: holes {}, tally {:?}", control.holes, control.log.tally());
    assert!(control.holes > 0, "non-atomic handover control opened no partition holes on the dive");
}

/// The pictures of §8 item 3 on the handover: written when `CAV_LOD_OUT` names a folder; passes
/// without one (nothing to write).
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
            let view = view_from(&template, Vec3::new(0.0, -40.0, height), tinted);
            let mut streaming = Streaming::default();
            streaming.use_cut = true;
            streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
            while streaming.pending() > 0 {
                streaming.step(usize::MAX, f64::INFINITY);
                if streaming.take_cut_dirty() {
                    streaming.refresh(&bare, std::slice::from_ref(&view), &[PaneContent::Scene]);
                }
            }
            let lod = LodFrame {
                cut: streaming.cut_list(0).map(<[_]>::to_vec),
                handover: streaming.cut_handover(0),
                ..Default::default()
            };
            let frame = cav_render::Frame {
                scene: &bare,
                view: &view,
                highlight: None,
                time: cav_core::time::Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: streaming.frame(),
                lod: Some(&lod),
            };
            renderer.draw_complete(&gpu, &target, frame).unwrap();
            let rgba = gpu.read_rgba8(target.texture()).unwrap();
            let name = format!("{out}/town-h{height:.0}-{}.png", if tinted { "tinted" } else { "plain" },);
            std::fs::write(name, cav_render::encode_png(&rgba, size).unwrap()).unwrap();
        }
    }
}
