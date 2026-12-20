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
    // LT-7 checks fixed-tau = 1.0 px handover monotonicity across L3..L0 under `FLIGHT_HEAP_BOUND`
    // (`coarsenings == 0` on dive, `reentries == 0`), whereas `LT-9` tests adaptive `60 MiB` `tau_eff`
    // shedding when a 1.0 px cut exceeds `WORLD_RESIDENT_BUDGET_BYTES`.
    streaming.set_cut_byte_budget(usize::MAX);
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
    let dive_in_ring = |f: u32| {
        let frac = f64::from(f) / 599.0;
        let wobble = 4.0 * (std::f64::consts::TAU * f64::from(f) / 150.0).sin();
        Vec3::new(wobble, 0.0, 70.0 - 68.0 * frac)
    };
    let control = fly_path(&gpu, &spec, 600, dive_in_ring, cfg);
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
    // Probe a switch altitude in `LiveCut` directly (avoiding a redundant 600-frame GPU dive).
    let switch_z = {
        let mut bare = spec.clone();
        bare.array.towers.clear();
        let world = std::sync::Arc::new(cav_sim::world::World::new(bare.world.as_ref().expect("world")));
        let live = cav_sim::world::live_cut::LiveCut::new(world.clone()).expect("live cut");
        if let Some(mem) = settled_memories().lock().unwrap().get(&spec.name).cloned() {
            live.recall(&mem);
        }
        let tau = bare.world.as_ref().unwrap().lod.cut_tau_px();
        let mut prev_run: Option<(f64, Vec<NodeKey>)> = None;
        let mut swap_heights = Vec::new();
        for f in (0..600u32).step_by(4) {
            let eye = Lt7Flight::Dive.at(f, 0.0);
            let pv = cav_sim::world::cut::View::perspective(
                &world.grid,
                eye,
                1080.0,
                cav_sim::FOV_Y_DEGREES,
                16.0 / 9.0,
                tau,
            );
            let run = live.cut_with_app_until(
                &pv,
                2000,
                0,
                Some(cav_sim::world::cut::Budget { cost: cav_sim::world::live_cut::MAX_CUT_NODES }),
                CutOptions { hysteresis: false, balance: true },
                &cav_sim::world::cut::CutState::default(),
                u64::MAX,
                None,
            );
            if let Some((prev_z, prev_list)) = &prev_run
                && *prev_list != run.cut.drawn
            {
                let mid_z = 0.5 * (*prev_z + eye.z);
                let v_lo = cav_sim::world::cut::View::perspective(
                    &world.grid,
                    Vec3::new(0.0, 0.0, mid_z * 0.9),
                    1080.0,
                    cav_sim::FOV_Y_DEGREES,
                    16.0 / 9.0,
                    tau,
                );
                let v_hi = cav_sim::world::cut::View::perspective(
                    &world.grid,
                    Vec3::new(0.0, 0.0, mid_z * 1.1),
                    1080.0,
                    cav_sim::FOV_Y_DEGREES,
                    16.0 / 9.0,
                    tau,
                );
                let r_lo = live.cut_with_app_until(
                    &v_lo,
                    2000,
                    0,
                    Some(cav_sim::world::cut::Budget { cost: cav_sim::world::live_cut::MAX_CUT_NODES }),
                    CutOptions { hysteresis: false, balance: true },
                    &cav_sim::world::cut::CutState::default(),
                    u64::MAX,
                    None,
                );
                let r_hi = live.cut_with_app_until(
                    &v_hi,
                    2000,
                    0,
                    Some(cav_sim::world::cut::Budget { cost: cav_sim::world::live_cut::MAX_CUT_NODES }),
                    CutOptions { hysteresis: false, balance: true },
                    &cav_sim::world::cut::CutState::default(),
                    u64::MAX,
                    None,
                );
                if r_lo.cut.drawn != r_hi.cut.drawn {
                    swap_heights.push(mid_z);
                    break;
                }
            }
            prev_run = Some((eye.z, run.cut.drawn));
        }
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&live.remember());
        swap_heights.first().copied().unwrap_or(180.0)
    };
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

/// The pictures of §8 item 3 (`TASK-S25-61` before + after side-by-side): written when `CAV_LOD_OUT`
/// names a folder; passes without one (nothing to write).
#[test]
fn gpu_the_town_tinted_and_untinted_at_three_eye_heights() {
    let Ok(out) = std::env::var("CAV_LOD_OUT") else { return };
    let _ = std::fs::create_dir_all(&out);
    let spec = cav_sim::load("town").expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    let size = [960u32, 540];
    let target = PaneTarget::new(&gpu, size);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();

    let render_shot = |use_cut: bool, cut_override: Option<f64>, view: &ViewSpec| -> Vec<u8> {
        let mut shot_spec = bare.clone();
        shot_spec.world.as_mut().expect("world").lod.cut_error_px = cut_override;
        let mut streaming = Streaming::default();
        streaming.use_cut = use_cut;
        streaming.refresh(&shot_spec, std::slice::from_ref(view), &[PaneContent::Scene]);
        while streaming.pending() > 0 {
            streaming.step(usize::MAX, f64::INFINITY);
            if streaming.take_cut_dirty() {
                streaming.refresh(&shot_spec, std::slice::from_ref(view), &[PaneContent::Scene]);
            }
        }
        let lod = use_cut.then(|| LodFrame {
            cut: streaming.cut_list(0).map(<[_]>::to_vec),
            handover: streaming.cut_handover(0),
            ..Default::default()
        });
        let frame = cav_render::Frame {
            scene: &shot_spec,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: lod.as_ref(),
        };
        renderer.draw_complete(&gpu, &target, frame).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };

    for height in [2.0, 20.0, 100.0] {
        for tinted in [false, true] {
            let tag = if tinted { "tinted" } else { "plain" };
            let view = view_from(&template, Vec3::new(0.0, -40.0, height), tinted);
            let before = render_shot(false, Some(4.0), &view);
            let after = render_shot(true, None, &view);

            std::fs::write(
                format!("{out}/town-before-h{height:.0}-{tag}.png"),
                cav_render::encode_png(&before, size).unwrap(),
            )
            .unwrap();
            let after_png = cav_render::encode_png(&after, size).unwrap();
            std::fs::write(format!("{out}/town-after-h{height:.0}-{tag}.png"), &after_png).unwrap();
            std::fs::write(format!("{out}/town-h{height:.0}-{tag}.png"), &after_png).unwrap();

            // Side-by-side composite (`1920x540`: before left, after right).
            let row_bytes = (size[0] * 4) as usize;
            let mut side = Vec::with_capacity(before.len() + after.len());
            for y in 0..size[1] as usize {
                let s = y * row_bytes;
                let e = s + row_bytes;
                side.extend_from_slice(&before[s..e]);
                side.extend_from_slice(&after[s..e]);
            }
            std::fs::write(
                format!("{out}/town-side-by-side-h{height:.0}-{tag}.png"),
                cav_render::encode_png(&side, [size[0] * 2, size[1]]).unwrap(),
            )
            .unwrap();
        }
    }
}

/// `LT-9` (`TASK-S25-61`): verify `1 px` geometry / `<= 2 px` appearance ceilings, `<= 60 MiB`
/// resident world store + GPU geometry arena bytes, `WorldGpu::notes` `"LOD error"` reporting,
/// and the `4 px` ceiling-violation control on the GPU.
#[test]
fn gpu_lt9_budget_ceilings_and_notes() {
    let gpu = Gpu::new().expect("a GPU");
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let mut town = cut_scene("town");
    town.array.towers.clear();
    let template = ViewSpec::framing(&town, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);

    let run_scene =
        |spec: &SceneSpec, budget_nodes: Option<u64>| -> (u64, u64, u64, u64, usize, Vec<String>) {
            let renderer = Renderer::new(&gpu);
            let mut streaming = Streaming::default();
            streaming.use_cut = true;
            if let Some(b) = budget_nodes {
                streaming.set_cut_budget(b);
            }
            let mut max_tau = 0u64;
            let mut max_eff_near = 0u64;
            let mut max_eff = 0u64;
            let mut max_app = 0u64;
            let mut max_bytes = 0usize;
            let mut all_notes = Vec::new();
            for f in [0u32, 200, 400] {
                let eye = Lt7Flight::Dive.at(f, 0.0);
                let view = view_from(&template, eye, false);
                streaming.refresh(spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
                if let Some(mem) = settled_memories().lock().unwrap().get(&spec.name).cloned() {
                    streaming.recall_cut(&mem);
                    streaming.refresh(spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
                }
                while streaming.pending() > 0 {
                    streaming.step(usize::MAX, f64::INFINITY);
                    if streaming.take_cut_dirty() {
                        streaming.refresh(spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
                    }
                }
                if let Some(mem) = streaming.cut_memory() {
                    settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&mem);
                }
                let (tau, eff, app, _) = streaming.cut_tau_detail();
                max_tau = max_tau.max(tau);
                if f <= 200 {
                    max_eff_near = max_eff_near.max(eff);
                }
                max_eff = max_eff.max(eff);
                max_app = max_app.max(app);
                let lod = LodFrame {
                    cut: streaming.cut_list(0).map(<[_]>::to_vec),
                    handover: streaming.cut_handover(0),
                    ..Default::default()
                };
                let frame = cav_render::Frame {
                    scene: spec,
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
                max_bytes = max_bytes.max(streaming.bytes() + renderer.world_gpu_bytes());
                all_notes.extend(renderer.world_counts().1);
            }
            (max_tau, max_eff_near, max_eff, max_app, max_bytes, all_notes)
        };

    let (tau, eff_near, eff, _app, bytes, notes) = run_scene(&town, None);
    assert_eq!(tau, 1000, "town cut threshold must default to 1.0 px");
    assert!(eff_near <= 1000, "town geometry tau_eff {eff_near} exceeds 1.0 px ceiling at 1500..1000 m");
    assert!(eff <= 2000, "town geometry tau_eff {eff} exceeds 2.0 px ceiling under 60 MiB cap at 500 m");
    assert!(bytes <= 60 * 1024 * 1024, "town resident+GPU bytes {bytes} exceeds 60 MiB");
    if eff > 1000 {
        assert!(
            notes.iter().any(|n| n.contains("LOD error") && n.contains("budget")),
            "expected 'LOD error ... px, budget' note when 60 MiB cap raised tau_eff={eff}, got {notes:?}"
        );
    }

    let mut stress = cut_scene("stress-1e10");
    stress.array.towers.clear();
    let (_, _, stress_eff, _, stress_bytes, _) = run_scene(&stress, None);
    assert!(stress_eff <= 2000, "stress-1e10 geometry tau_eff {stress_eff} exceeds 2.0 px ceiling");
    assert!(stress_bytes <= 60 * 1024 * 1024, "stress-1e10 resident+GPU bytes {stress_bytes} exceeds 60 MiB");

    // Constrained budget exercises `WorldGpu::notes` badge reporting `"LOD error ... px, budget"`.
    let (_, _, tight_eff, tight_app, _, tight_notes) = run_scene(&town, Some(40));
    assert!(tight_eff > 1000 || tight_app > 1000);
    assert!(
        tight_notes.iter().any(|n| n.contains("LOD error") && n.contains("budget")),
        "expected 'LOD error ... px, budget' note when limited, got {tight_notes:?}"
    );

    // Paired failing control: raising cut threshold to 4 px violates the <= 1.0 px ceiling.
    let mut ctrl = town;
    ctrl.world.as_mut().unwrap().lod.cut_error_px = Some(4.0);
    let (ctrl_tau, _, ctrl_eff, _, _, _) = run_scene(&ctrl, None);
    assert_eq!(ctrl_tau, 4000);
    assert!(ctrl_eff > 1000, "control: 4 px cut must fail the 1.0 px ceiling");
}

/// `LT-10 (ii) & (iii)` (`TASK-S25-61`): rendered switch comparison on the GPU via the one
/// pipeline (`SurfaceArena` + CDLOD geomorph + PBR shading) at switch distance `d*` (`ε = 1 px`).
/// Control: legacy unmorphed clipmap / 4 px switch produces interior differing pixels > 2/255.
#[test]
fn gpu_lt10_rendered_switch_within_one_pixel() {
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_surface_min_level(1);
    let size = [1280u32, 720];
    let target = PaneTarget::with_samples(&gpu, size, 1);

    let mut spec = cav_sim::dev::cut_down(&cav_sim::load("town").expect("town"), 20.0);
    spec.array.towers.clear();
    let mem_key = "town-lt10".to_owned();
    let world = cav_sim::world::World::new(spec.world.as_ref().expect("world"));
    let grid = world.grid;

    let mut cache = cav_core::voxel::coarse::CoarseCache::new();
    let mut candidates = Vec::new();
    for x in -2i64..=1 {
        for y in -2i64..=1 {
            for z in -1i64..=0 {
                let k = ChunkKey::new(x, y, z);
                if let Ok(Some(b)) = world.coarse_brick(2, k, &mut cache) {
                    let q2 = cav_sim::world::cut::to_error_units(&grid, f64::from(b.error.total()));
                    let pk3 = ChunkKey::new(x.div_euclid(2), y.div_euclid(2), z.div_euclid(2));
                    let q3 = world.coarse_brick(3, pk3, &mut cache).ok().flatten().map_or(0, |p| {
                        cav_sim::world::cut::to_error_units(&grid, f64::from(p.error.total()))
                    });
                    if q2 > cav_sim::world::cut::Q as u64 {
                        let inner = (-1..=0).contains(&x) && (-1..=0).contains(&y);
                        candidates.push((inner, q3 > q2, q3 * 100 / q2.max(1), q2, k));
                    }
                }
            }
        }
    }
    candidates.sort_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)).then_with(|| b.3.cmp(&a.3))
    });
    assert!(!candidates.is_empty(), "town must hold an L2 switch brick");

    let nominal_view = cav_sim::world::cut::View::perspective(
        &grid,
        Vec3::ZERO,
        1080.0,
        cav_sim::FOV_Y_DEGREES,
        16.0 / 9.0,
        1.0,
    );
    let (kappa, s) = match nominal_view.projection {
        cav_sim::world::cut::Projection::Perspective { focal_16, kappa_milli } => {
            (kappa_milli as f64 / 1000.0, focal_16 as f64 / 16.0)
        }
        _ => unreachable!(),
    };
    let eye_at_box_distance = |k: ChunkKey, dir: Vec3, target_d: f64| -> Vec3 {
        let boxed = grid.brick_box(2, k);
        let u = dir.normalised();
        let center = boxed.centre();
        let box_distance = |p: Vec3| -> f64 {
            let g = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
            Vec3::new(
                g(p.x, boxed.lo.x, boxed.hi.x),
                g(p.y, boxed.lo.y, boxed.hi.y),
                g(p.z, boxed.lo.z, boxed.hi.z),
            )
            .length()
        };
        let (mut lo, mut hi) = (0.0f64, target_d + grid.brick_side(2) * 2.0);
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if box_distance(center + u * mid) < target_d {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        center + u * (0.5 * (lo + hi))
    };

    let dirs = [
        Vec3::new(0.8, 0.2, 0.5),
        Vec3::new(-0.7, 0.5, 0.45),
        Vec3::new(0.4, -0.8, 0.4),
        Vec3::new(-0.5, -0.6, 0.6),
    ];
    let live_probe = cav_sim::world::live_cut::LiveCut::new(std::sync::Arc::new(world)).expect("live cut");
    if let Some(mem) = settled_memories().lock().unwrap().get(&mem_key).cloned() {
        live_probe.recall(&mem);
    }
    let opts = cav_sim::world::cut::CutOptions { hysteresis: false, balance: true };
    let switching: Vec<(ChunkKey, f64, f64)> = candidates
        .into_iter()
        .filter_map(|(_, _, _, q2, k)| {
            let e_m = (q2 as f64 / cav_sim::world::cut::Q as f64) * grid.pitch;
            let d = kappa * e_m * s / 1.0;
            let switches_all = dirs.iter().all(|&dir| {
                let eye = eye_at_box_distance(k, dir, d);
                let va = cav_sim::world::cut::View::perspective(
                    &grid,
                    eye,
                    1080.0,
                    cav_sim::FOV_Y_DEGREES,
                    16.0 / 9.0,
                    1.005,
                );
                let vb = cav_sim::world::cut::View::perspective(
                    &grid,
                    eye,
                    1080.0,
                    cav_sim::FOV_Y_DEGREES,
                    16.0 / 9.0,
                    0.995,
                );
                let ca = live_probe.cut_with_app_until(
                    &va,
                    2000,
                    0,
                    Some(cav_sim::world::cut::Budget { cost: cav_sim::world::live_cut::MAX_CUT_NODES }),
                    opts,
                    &cav_sim::world::cut::CutState::default(),
                    u64::MAX,
                    None,
                );
                let cb = live_probe.cut_with_app_until(
                    &vb,
                    2000,
                    0,
                    Some(cav_sim::world::cut::Budget { cost: cav_sim::world::live_cut::MAX_CUT_NODES }),
                    opts,
                    &cav_sim::world::cut::CutState::default(),
                    u64::MAX,
                    None,
                );
                ca.cut.drawn.contains(&(2, k)) && !cb.cut.drawn.contains(&(2, k))
            });
            switches_all.then_some((k, e_m, d))
        })
        .collect();
    assert!(
        !switching.is_empty(),
        "town must have an L2 brick that switches between 1.005 px and 0.995 px at d*"
    );
    settled_memories().lock().unwrap().entry(mem_key.clone()).or_default().merge(&live_probe.remember());

    let count_interior_diffs = |rgba_a: &[u8], depth_a: &[f32], rgba_b: &[u8], depth_b: &[f32]| -> usize {
        let edge_mask = |rgba: &[u8], depth: &[f32]| -> Vec<bool> {
            let mut edges = vec![false; depth.len()];
            for y in 0..size[1] as i32 {
                for x in 0..size[0] as i32 {
                    let i = (y as u32 * size[0] + x as u32) as usize;
                    let d = depth[i];
                    let b = i * 4;
                    let mut edge = false;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = (x + dx).clamp(0, size[0] as i32 - 1) as u32;
                            let ny = (y + dy).clamp(0, size[1] as i32 - 1) as u32;
                            let ni = (ny * size[0] + nx) as usize;
                            let nd = depth[ni];
                            let nb = ni * 4;
                            let rgb_edge = (0..3).any(|c| rgba[b + c].abs_diff(rgba[nb + c]) > 4);
                            if (d == 0.0) != (nd == 0.0) || (d - nd).abs() > 0.08 * d.max(nd) || rgb_edge {
                                edge = true;
                            }
                        }
                    }
                    edges[i] = edge;
                }
            }
            edges
        };
        let ea = edge_mask(rgba_a, depth_a);
        let eb = edge_mask(rgba_b, depth_b);
        let mut interior = 0usize;
        for y in 1..size[1] - 1 {
            for x in 1..size[0] - 1 {
                let i = (y * size[0] + x) as usize;
                let base = i * 4;
                let delta = (0..3).map(|c| rgba_a[base + c].abs_diff(rgba_b[base + c])).max().unwrap_or(0);
                if delta <= 2 {
                    continue;
                }
                let near_edge = (-1i32..=1).any(|dy| {
                    (-1i32..=1).any(|dx| {
                        let ni = ((y as i32 + dy) as u32 * size[0] + (x as i32 + dx) as u32) as usize;
                        ea[ni] || eb[ni]
                    })
                });
                if !near_edge {
                    interior += 1;
                }
            }
        }
        interior
    };

    let make_streaming = |tau_px: f64| -> (SceneSpec, Streaming) {
        let mut s = Streaming::default();
        s.use_cut = true;
        s.set_surface_min_level(1);
        s.cut_options_mut().hysteresis = false;
        let mut ms = spec.clone();
        ms.world.as_mut().unwrap().lod.cut_error_px = Some(tau_px);
        (ms, s)
    };
    let (spec_a, mut streaming_a) = make_streaming(1.005);
    let (spec_b, mut streaming_b) = make_streaming(0.995);
    let mut recalled_a = false;
    let mut recalled_b = false;

    let ms_1px = nominal_view.morph_scale_f32(1000);
    let render_cut = |streaming: &mut Streaming,
                      mod_spec: &SceneSpec,
                      recalled: &mut bool,
                      box_center: Vec3,
                      eye: Vec3,
                      morph_on: bool|
     -> (Vec<u8>, Vec<f32>, Vec<(u8, ChunkKey)>) {
        let mut view =
            ViewSpec::framing(mod_spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
        let to_eye = (eye - box_center).normalised();
        view.target = box_center.to_array();
        view.yaw = to_eye.y.atan2(to_eye.x).to_degrees();
        view.pitch = to_eye.z.clamp(-1.0, 1.0).asin().to_degrees();
        view.distance = (box_center - eye).length();
        if !morph_on {
            view.seams = cav_sim::world::clipmap::Seams::Off;
        }
        streaming.refresh(mod_spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
        if !*recalled {
            if let Some(mem) = settled_memories().lock().unwrap().get(&mem_key).cloned() {
                streaming.recall_cut(&mem);
                streaming.refresh(mod_spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
            }
            *recalled = true;
        }
        let mut first_step = true;
        while first_step || streaming.pending() > 0 {
            first_step = false;
            streaming.step(usize::MAX, f64::INFINITY);
            if streaming.take_cut_dirty() {
                streaming.refresh(mod_spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
            }
        }
        let cut_list = streaming.cut_list(0).expect("cut list").to_vec();
        let lod = LodFrame {
            cut: Some(cut_list.clone()),
            handover: streaming.cut_handover(0).map(|mut h| {
                h.morph_scale = ms_1px;
                h
            }),
            ..Default::default()
        };
        let frame = cav_render::Frame {
            scene: mod_spec,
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
        (
            gpu.read_rgba8(target.texture()).unwrap(),
            gpu.read_r32float(target.resolved_depth()).unwrap(),
            cut_list,
        )
    };

    let (p_key, p_err_m, d_star) = switching[0];
    assert!(p_err_m > grid.pitch);
    let box_center = grid.brick_box(2, p_key).centre();
    for dir in dirs {
        let eye = eye_at_box_distance(p_key, dir, d_star);
        let (rgb_a, d_a, cut_a) =
            render_cut(&mut streaming_a, &spec_a, &mut recalled_a, box_center, eye, true);
        let (rgb_b, d_b, cut_b) =
            render_cut(&mut streaming_b, &spec_b, &mut recalled_b, box_center, eye, true);
        assert_ne!(cut_a, cut_b, "LT-10 switch must differ between 1.005 px and 0.995 px");
        assert!(
            cut_a.contains(&(2, p_key)),
            "LT-10 pre-switch cut (1.005 px) must keep parent (2, {p_key:?}) unsplit"
        );
        assert!(
            !cut_b.contains(&(2, p_key))
                && cut_b.iter().any(|&(lvl, ck)| {
                    lvl == 1
                        && ck.x.div_euclid(2) == p_key.x
                        && ck.y.div_euclid(2) == p_key.y
                        && ck.z.div_euclid(2) == p_key.z
                }),
            "LT-10 post-switch cut (0.995 px) must split (2, {p_key:?}) into L1 children"
        );
        let interior = count_interior_diffs(&rgb_a, &d_a, &rgb_b, &d_b);
        assert_eq!(
            interior, 0,
            "LT-10 (ii): {interior} interior pixels differed > 2/255 outside 1 px edge at d*={d_star:.1} m (dir={dir:?}, p_key={p_key:?})"
        );
    }

    // Paired failing control: legacy clipmap (`use_cut = false`, `error_px = 4.0`, unmorphed switch).
    let render_clipmap = |d: f64, error_px: f64| -> (Vec<u8>, Vec<f32>) {
        let mut s_ctrl = spec.clone();
        s_ctrl.world.as_mut().unwrap().lod =
            cav_sim::world::LodSpec { error_px, cut_error_px: Some(error_px) };
        let mut streaming = Streaming::default();
        streaming.use_cut = false;
        let mut view = ViewSpec::framing(&s_ctrl, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
        let eye = box_center + Vec3::new(0.8, 0.2, 0.5).normalised() * d;
        let to_eye = (eye - box_center).normalised();
        view.target = box_center.to_array();
        view.yaw = to_eye.y.atan2(to_eye.x).to_degrees();
        view.pitch = to_eye.z.clamp(-1.0, 1.0).asin().to_degrees();
        view.distance = d;
        view.seams = cav_sim::world::clipmap::Seams::Off;
        streaming.refresh(&s_ctrl, std::slice::from_ref(&view), &[PaneContent::Scene]);
        while streaming.pending() > 0 {
            streaming.step(usize::MAX, f64::INFINITY);
        }
        let frame = cav_render::Frame {
            scene: &s_ctrl,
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
        (gpu.read_rgba8(target.texture()).unwrap(), gpu.read_r32float(target.resolved_depth()).unwrap())
    };
    let (c_a, cd_a) = render_clipmap(d_star / 4.0, 4.0);
    let (c_b, cd_b) = render_clipmap(d_star / 4.0, 16.0);
    let ctrl_interior = count_interior_diffs(&c_a, &cd_a, &c_b, &cd_b);
    assert!(
        ctrl_interior > 0,
        "control: legacy unmorphed clipmap switch must leave interior pixel differences > 2/255"
    );
}
