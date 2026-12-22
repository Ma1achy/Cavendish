//! `TASK-S25-64` (partition form of G1 and stand-in overlap, `docs/research/lod-transitions.md`
//! §5.5, §6; `docs/slices/S25.md` §7.54–§7.56): while flying over `town` and `stress-1e10` at
//! native, page and off-the-frame streaming rates (and at 1,000–3,000 m/s), the renderer's drawn
//! set follows [`cav_sim::world::handover::Handover`] and on every frame:
//! * **`partition_holes == 0` and `partition_overlaps == 0`**
//!   ([`cav_sim::world::handover::Coverage::defects`] on `WorldGpu::drawn`),
//! * **`unbalanced == 0`** ([`cav_sim::world::handover::unbalanced`] on `WorldGpu::drawn`),
//! * **`unready == 0`** (every node in `WorldGpu::drawn` is resident, meshed and uploaded on the
//!   GPU), and
//! * **`pixel_holes == 0`** (no background pixel over the world's ground in the rendered frame).
//!
//! Controls (each must fail its criterion):
//! 1. **The current bare clipmap build** (`use_cut = false`, stand-ins deleted) at the page rate
//!    opens rendered holes (`pixel_holes > 0`) as clipmap rings snap before replacements are built.
//! 2. **Non-atomic refine** (`HandoverOptions { atomic: false, .. }`) on a multi-level dive at the
//!    page rate (and off the frame under bounded per-frame meshing) opens partition holes
//!    (`partition_holes > 0`).
//! 3. **Impatient unready** (`HandoverOptions { wait: false, .. }`) on a multi-level dive draws
//!    nodes that are not yet ready (`unready > 0`).
//! 4. **Overlap and 2:1 balance checkers** flag a planted parent-over-children overlap
//!    (`overlaps > 0`) and a planted 2-level neighbour step (`unbalanced > 0`).
//!
//! Also keeps the seam-band and rest-fringe GPU tests (`gpu_the_band_*`, `gpu_a_still_camera_*`,
//! `gpu_a_one_shot_picture_*`) until `TASK-S25-59` retires the band pass.

mod common;

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use cav_core::voxel::world::ChunkKey;
use cav_engine::world::{CutMemory, Streaming};
use cav_gpu::Gpu;
use cav_memtest::{Counting, peak_during};
use cav_render::{PaneTarget, Renderer};
use cav_sim::world::clipmap::ancestor;
use cav_sim::world::cut::{CutSource, NodeKey};
use cav_sim::world::handover::{Coverage, HandoverOptions, unbalanced};
use cav_sim::world::lod_view::LodFrame;
use cav_sim::world::swap_log::SwapLog;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Maximum Rust heap one flight may hold at once (`2 GB`, `TASK-S25-63`).
const FLIGHT_HEAP_BOUND: usize = 2 << 30;

/// For each hole pixel, the bricks and chunks of a frame's draw lists whose boxes the pixel's ray
/// crosses, nearest first (`FrameDump::covering`).
fn cover_report(dump: &cav_render::world::FrameDump, size: [u32; 2], holes: &[(u32, u32)]) -> Vec<String> {
    let mut lines = Vec::new();
    for &(x, y) in holes {
        let hits = dump.covering(size, x, y, 0.0);
        lines.push(format!("COVER ({x},{y}): {} boxes on the ray", hits.len()));
        for (t, i) in hits {
            lines.push(format!(
                "COVER   t {t:.5} {} L{} {:?} lo {:?} side {} selected {} in_order {} mode {} quads {:?} octants {:08b}",
                i.kind,
                i.level,
                i.key,
                i.lo,
                i.side,
                u8::from(i.selected),
                u8::from(i.in_order),
                i.mode,
                i.quads,
                i.octants
            ));
        }
    }
    lines
}

fn holes(rgba: &[u8], size: [u32; 2], sky: [u8; 3]) -> Vec<bool> {
    let [w, h] = size.map(|v| v as usize);
    let world = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        rgba[i..i + 3] != sky
    };
    let mut left = vec![false; w * h];
    let mut right = vec![false; w * h];
    let mut up = vec![false; w * h];
    let mut down = vec![false; w * h];
    for y in 0..h {
        let mut seen = false;
        for x in 0..w {
            left[y * w + x] = seen;
            seen |= world(x, y);
        }
        seen = false;
        for x in (0..w).rev() {
            right[y * w + x] = seen;
            seen |= world(x, y);
        }
    }
    for x in 0..w {
        let mut seen = false;
        for y in 0..h {
            up[y * w + x] = seen;
            seen |= world(x, y);
        }
        seen = false;
        for y in (0..h).rev() {
            down[y * w + x] = seen;
            seen |= world(x, y);
        }
    }
    (0..w * h).map(|i| !world(i % w, i / w) && left[i] && right[i] && up[i] && down[i]).collect()
}

/// Reversed-Z depth-buffer hole detector (`TASK-S25-47`, `WL-R1`).
fn depth_holes_where(depth: &[f32], size: [u32; 2], is_world: impl Fn(f32) -> bool) -> Vec<bool> {
    let [w, h] = size.map(|v| v as usize);
    let world = |x: usize, y: usize| is_world(depth[y * w + x]);
    let mut left = vec![false; w * h];
    let mut right = vec![false; w * h];
    let mut up = vec![false; w * h];
    let mut down = vec![false; w * h];
    for y in 0..h {
        let mut seen = false;
        for x in 0..w {
            left[y * w + x] = seen;
            seen |= world(x, y);
        }
        seen = false;
        for x in (0..w).rev() {
            right[y * w + x] = seen;
            seen |= world(x, y);
        }
    }
    for x in 0..w {
        let mut seen = false;
        for y in 0..h {
            up[y * w + x] = seen;
            seen |= world(x, y);
        }
        seen = false;
        for y in (0..h).rev() {
            down[y * w + x] = seen;
            seen |= world(x, y);
        }
    }
    (0..w * h).map(|i| !world(i % w, i / w) && left[i] && right[i] && up[i] && down[i]).collect()
}

fn depth_holes(depth: &[f32], size: [u32; 2]) -> Vec<bool> {
    depth_holes_where(depth, size, |d| d > 0.0)
}

#[test]
fn only_holes_over_the_world_count_in_a_cut_down_world() {
    let spec = cut_scene("town");
    let ground = common::Ground::of(&spec).expect("a terrain");
    let size = [480u32, 270];
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut view = template;
    view.pitch = 45.0;
    view.distance = 56.0;
    view.yaw = 90.0;
    view.target = [0.0, 0.0, 0.0];
    let over = common::over_the_world(&view, size, &ground);
    let at = |x: usize, y: usize| over[y * 480 + x];
    assert!(at(240, 200), "low in the picture the ground is under the camera's gaze, inside the square");
    let forward = cav_render::Camera::new(&view, 16.0 / 9.0).forward;
    let flat = (forward.x.hypot(forward.y)).max(1e-9);
    view.target = [50.0 * forward.x / flat, 50.0 * forward.y / flat, 0.0];
    let over = common::over_the_world(&view, size, &ground);
    let outside = over.iter().filter(|o| !**o).count();
    assert!(outside > over.len() / 4, "the world's far edge is in view: {outside} pixels past it");
    assert!(over.iter().any(|o| *o), "the near ground is still over the world");
    let near = over.iter().position(|o| *o).unwrap();
    let far = over.iter().position(|o| !*o).unwrap();
    let mut mask = vec![false; over.len()];
    mask[near] = true;
    mask[far] = true;
    let kept = common::holes_over_the_world(&mask, &view, size, &ground);
    assert!(kept[near] && !kept[far]);
    assert_eq!(mask.iter().filter(|h| **h).count(), 2, "control: both are in the mask");
}

#[test]
fn the_detector_finds_a_hole_and_not_the_sky() {
    let sky = [10, 20, 30];
    let size = [9u32, 7];
    let mut rgba = vec![0u8; 9 * 7 * 4];
    let mut depth = vec![0.0f32; 9 * 7];
    for y in 0..7 {
        for x in 0..9 {
            let inside = (1..8).contains(&x) && (1..6).contains(&y);
            let hole = (x, y) == (4, 3);
            let notch = x == 6 && y == 1;
            let hit = inside && !hole && !notch;
            let c = if hit { [200, 100, 50] } else { sky };
            rgba[(y * 9 + x) * 4..(y * 9 + x) * 4 + 3].copy_from_slice(&c);
            depth[y * 9 + x] = if hit { 0.02 / 50.0 } else { 0.0 };
        }
    }
    let mask = holes(&rgba, size, sky);
    assert_eq!(mask.iter().filter(|h| **h).count(), 1);
    assert!(mask[3 * 9 + 4]);
    assert!(!mask[9 + 6], "a notch open to the sky is the silhouette's edge");

    let dmask = depth_holes(&depth, size);
    assert_eq!(dmask, mask);
    let legacy_fwd_mask = depth_holes_where(&depth, size, |d| d < 1.0);
    assert_eq!(
        legacy_fwd_mask.iter().filter(|h| **h).count(),
        0,
        "control: Forward-Z sky=1.0 misses 0.0 hole"
    );
}

/// A camera's path over the world: a circle of `radius` metres (when `climb <= distance`), or a
/// vertical triangle wave between `distance` and `climb` metres (starting from `climb` and diving
/// first when `from_top` is `true`, so multi-level refinement is exercised from frame 1).
#[derive(Clone, Copy, Debug)]
struct Path {
    radius: f64,
    pitch: f64,
    distance: f64,
    spin: f64,
    climb: f64,
    from_top: bool,
}

const LOW: Path = Path { radius: 30.0, pitch: 30.0, distance: 24.0, spin: 0.0, climb: 0.0, from_top: false };
const HIGH: Path = Path { radius: 30.0, pitch: 45.0, distance: 56.0, spin: 0.0, climb: 0.0, from_top: false };
const SPIN: Path =
    Path { radius: 12.0, pitch: 30.0, distance: 24.0, spin: 360.0, climb: 0.0, from_top: false };
/// Multi-level dive from 1,200 m down to 12 m over the origin (refining across L5 -> L0) and back.
const DIVE_FROM_TOP: Path =
    Path { radius: 0.0, pitch: 89.0, distance: 12.0, spin: 0.0, climb: 1200.0, from_top: true };
/// Multi-level dive with a 90 deg/s turn from 1,200 m down to 12 m and back up (approach + retreat).
const DIVE_TURN_FROM_TOP: Path =
    Path { radius: 0.0, pitch: 65.0, distance: 12.0, spin: 90.0, climb: 1200.0, from_top: true };

fn camera_at(template: &ViewSpec, path: Path, along: f64, seconds: f64) -> ViewSpec {
    if path.climb > path.distance {
        let span = path.climb - path.distance;
        let shifted = if path.from_top { along + span } else { along };
        let phase = shifted.rem_euclid(2.0 * span);
        let mut view = template.clone();
        view.target = [path.radius, 0.0, 0.0];
        view.yaw = 90.0 + path.spin * seconds;
        view.pitch = path.pitch;
        view.distance = path.distance + if phase < span { phase } else { 2.0 * span - phase };
        return view;
    }
    let angle = if path.radius.abs() < 1e-9 { 0.0 } else { along / path.radius };
    let mut view = template.clone();
    view.target = [path.radius * angle.cos(), path.radius * angle.sin(), 0.0];
    view.yaw = (angle + std::f64::consts::FRAC_PI_2).to_degrees() + 180.0 + path.spin * seconds;
    view.pitch = path.pitch;
    view.distance = path.distance;
    view
}

/// How the engine and renderer draw the flight: the handover as built, or one of its control arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// The cut + [`cav_sim::world::handover::Handover`] with all invariants active.
    Handover,
    /// Control 1: the bare clipmap build (`use_cut = false`, stand-ins deleted).
    CurrentClipmapBuild,
    /// Control 2: `HandoverOptions { atomic: false, .. }` (refines partial ready children).
    NonAtomicRefine,
    /// Control 3: `HandoverOptions { wait: false, .. }` (draws unready nodes immediately).
    ImpatientUnready,
}

impl Mode {
    fn uses_cut(self) -> bool {
        self != Self::CurrentClipmapBuild
    }

    fn handover_options(self) -> HandoverOptions {
        match self {
            Self::Handover | Self::CurrentClipmapBuild => HandoverOptions::default(),
            Self::NonAtomicRefine => HandoverOptions { atomic: false, ..HandoverOptions::default() },
            Self::ImpatientUnready => HandoverOptions { wait: false, ..HandoverOptions::default() },
        }
    }
}

/// Partition and pixel defect counts recorded across one flight.
#[derive(Debug, Default)]
struct PartitionFlight {
    frames: usize,
    partition_holes: u64,
    partition_overlaps: u64,
    unbalanced: u64,
    unready: u64,
    pixel_holes: usize,
    frames_with_pixel_holes: usize,
    worst_pixel_holes: usize,
    worst_frame: usize,
    swaps: u64,
}

impl PartitionFlight {
    fn assert_clean(&self, label: &str) {
        assert_eq!(self.frames, 240, "{label}: expected 240 frames");
        assert_eq!(self.partition_holes, 0, "{label}: partition holes ({self:?})");
        assert_eq!(self.partition_overlaps, 0, "{label}: partition overlaps ({self:?})");
        assert_eq!(self.unbalanced, 0, "{label}: 2:1 balance broken ({self:?})");
        assert_eq!(self.unready, 0, "{label}: drawn node not ready on GPU ({self:?})");
        assert_eq!(self.pixel_holes, 0, "{label}: rendered hole pixels over the world ({self:?})");
    }
}

const NATIVE: usize = cav_engine::world::MAX_BUILDS_PER_POLL;
const PAGE: usize = 6;
const NATIVE_MESHES: usize = cav_render::world::MAX_MESHES_PER_DRAW;
const PAGE_MESHES: usize = 48;
const OFF_FRAME: usize = usize::MAX;

fn settled_memories() -> &'static Mutex<HashMap<String, CutMemory>> {
    static MEMORIES: OnceLock<Mutex<HashMap<String, CutMemory>>> = OnceLock::new();
    MEMORIES.get_or_init(Default::default)
}

fn is_cut_down(spec: &SceneSpec) -> bool {
    spec.name
        .rsplit_once('-')
        .is_some_and(|(_, half)| half.strip_suffix('m').is_some_and(|n| n.parse::<f64>().is_ok()))
}

fn cut_scene(name: &str) -> SceneSpec {
    let whole = cav_sim::load(name).expect("a dev scene");
    let half = if name == "town" { 50.0 } else { 30.0 };
    cav_sim::dev::cut_down(&whole, half)
}

fn picture(name: &str) -> Option<String> {
    std::env::var("CAV_HOLES_OUT").ok().map(|dir| format!("{dir}/{name}.png"))
}

fn fly(
    spec: &SceneSpec,
    path: Path,
    speed: f64,
    builds: usize,
    mode: Mode,
    mesh_cap_override: Option<usize>,
    png: Option<&str>,
) -> PartitionFlight {
    let (flight, peak) =
        peak_during(|| fly_unbounded(spec, path, speed, builds, mode, mesh_cap_override, png));
    println!("heap peak of the flight: {:.0} MB (bound {} MB)", peak as f64 / 1e6, FLIGHT_HEAP_BOUND >> 20);
    assert!(peak > 1 << 20, "the flight's heap peak {peak} B is nothing: the counter is not counting");
    assert!(
        peak < FLIGHT_HEAP_BOUND,
        "a flight held {:.2} GB of heap, over the {} GB bound",
        peak as f64 / 1e9,
        FLIGHT_HEAP_BOUND >> 30
    );
    flight
}

fn fly_unbounded(
    spec: &SceneSpec,
    path: Path,
    speed: f64,
    builds: usize,
    mode: Mode,
    mesh_cap_override: Option<usize>,
    png: Option<&str>,
) -> PartitionFlight {
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    let renderer = Renderer::new(gpu);
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();

    let mut streaming = Streaming::default();
    streaming.use_cut = mode.uses_cut();
    *streaming.handover_options_mut() = mode.handover_options();
    let off_frame = builds == OFF_FRAME;
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.set_handover_options(mode.handover_options());
        world.swap_log = Some(Box::default());
        world.meshes_a_frame = mesh_cap_override
            .or_else(|| (!off_frame).then_some(if builds == NATIVE { NATIVE_MESHES } else { PAGE_MESHES }));
    }
    if off_frame {
        streaming.set_background(true);
        renderer.set_background_meshing(true);
    }

    let contents = [PaneContent::Scene];
    let draw = |view: &ViewSpec,
                world: Option<&cav_sim::world::clipmap::WorldFrame>,
                lod: Option<&LodFrame>,
                complete: bool| {
        let frame = cav_render::Frame {
            scene: &bare,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world,
            lod,
        };
        if complete {
            renderer.draw_complete(gpu, &target, frame).unwrap();
        } else {
            renderer.draw(gpu, &target, frame).unwrap();
        }
        gpu.read_rgba8(target.texture()).unwrap()
    };

    let first = camera_at(&template, path, 0.0, 0.0);
    let empty = draw(&first, None, None, true);
    let sky = [empty[0], empty[1], empty[2]];
    assert!(empty.chunks(4).all(|p| p[..3] == sky), "the bare scene is the background alone");

    streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    if mode.uses_cut()
        && let Some(memory) = settled_memories().lock().unwrap().get(&spec.name).cloned()
    {
        streaming.recall_cut(&memory);
        streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    }
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        if streaming.take_cut_dirty() {
            streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
        }
    }
    if mode.uses_cut()
        && let Some(memory) = streaming.cut_memory()
    {
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&memory);
    }

    let first_lod = mode.uses_cut().then(|| LodFrame {
        cut: streaming.cut_list(0).map(<[_]>::to_vec),
        handover: streaming.cut_handover(0),
        ..Default::default()
    });
    draw(&first, streaming.frame(), first_lod.as_ref(), true);

    let ground = if mode.uses_cut() || is_cut_down(spec) { common::Ground::of(spec) } else { None };
    let mut flight = PartitionFlight::default();
    let mut previous = first;
    let mut worst_rgba = Vec::new();

    for f in 1..=240 {
        let view = camera_at(&template, path, f as f64 * speed / 60.0, f as f64 / 60.0);
        let mut panned = previous.clone();
        panned.target = view.target;
        streaming.refresh(&bare, std::slice::from_ref(&panned), &contents);
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        previous = view.clone();
        if off_frame {
            streaming.step(NATIVE, cav_engine::world::STEP_MILLISECONDS);
        } else {
            streaming.step(builds, f64::INFINITY);
        }
        if streaming.take_cut_dirty() {
            streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        }
        let handover = streaming.cut_handover(0);
        let lod = mode.uses_cut().then(|| LodFrame {
            cut: streaming.cut_list(0).map(<[_]>::to_vec),
            handover: handover.clone(),
            ..Default::default()
        });
        let rgba = draw(&view, streaming.frame(), lod.as_ref(), false);

        {
            let world = renderer.world_parts().1.lock().unwrap();
            if let (Some(h), Some(wf)) = (&handover, streaming.frame()) {
                let (dh, do_) = Coverage::new().defects(&h.tree, &world.drawn);
                flight.partition_holes += dh;
                flight.partition_overlaps += do_;
                flight.unbalanced += unbalanced(&h.tree, &world.drawn);
                flight.unready += world.drawn.iter().filter(|&&n| !world.is_node_ready(wf, n)).count() as u64;
            }
        }

        let mask = if let Some(ground) = ground {
            let over = common::over_the_world(&view, size, &ground);
            over.iter().zip(rgba.chunks(4)).map(|(o, p)| *o && p[..3] == sky).collect()
        } else {
            holes(&rgba, size, sky)
        };
        let n = mask.iter().filter(|h| **h).count();
        flight.frames += 1;
        flight.pixel_holes += n;
        flight.frames_with_pixel_holes += usize::from(n > 0);
        if n > flight.worst_pixel_holes {
            flight.worst_pixel_holes = n;
            flight.worst_frame = f;
            worst_rgba = rgba;
        }
    }

    if mode.uses_cut()
        && let Some(memory) = streaming.cut_memory()
    {
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&memory);
    }
    if let Some(log) = renderer.world_parts().1.lock().unwrap().swap_log.take() {
        flight.swaps = log.tally().swaps;
    }
    if let (Some(out_path), false) = (png, worst_rgba.is_empty()) {
        std::fs::write(out_path, cav_render::encode_png(&worst_rgba, size).unwrap()).unwrap();
    }
    flight
}

fn check_partition_flights(scene: &str, builds: usize, paths: &[(&str, Path)], speeds: &[f64]) {
    let spec = cut_scene(scene);
    for &(name, path) in paths {
        for &speed in speeds {
            let started = std::time::Instant::now();
            let label = format!("{scene}-{name}-{speed}-{builds}");
            let flight = fly(&spec, path, speed, builds, Mode::Handover, None, picture(&label).as_deref());
            println!("Partition {label}: {flight:?} in {:.1} s", started.elapsed().as_secs_f64());
            flight.assert_clean(&label);
        }
    }
}

fn check_fast_partition_flights(scene: &str, builds: usize, flights: &[(&str, Path, f64)]) {
    let spec = cut_scene(scene);
    for &(name, path, speed) in flights {
        let rate = if builds == PAGE { "page" } else { "off-frame" };
        let label = format!("{scene}-{name}-{speed}-{rate}");
        let started = std::time::Instant::now();
        let flight = fly(&spec, path, speed, builds, Mode::Handover, None, picture(&label).as_deref());
        println!("Partition fast {label}: {flight:?} in {:.1} s", started.elapsed().as_secs_f64());
        flight.assert_clean(&label);
    }
}

const CIRCLES: [(&str, Path, f64); 6] = [
    ("low", LOW, 1000.0),
    ("low", LOW, 3000.0),
    ("high", HIGH, 1000.0),
    ("high", HIGH, 3000.0),
    ("spin", SPIN, 1000.0),
    ("spin", SPIN, 3000.0),
];

const DIVES: [(&str, Path, f64); 6] = [
    ("dive", DIVE_FROM_TOP, 300.0),
    ("dive", DIVE_FROM_TOP, 1000.0),
    ("dive", DIVE_FROM_TOP, 3000.0),
    ("dive-turn", DIVE_TURN_FROM_TOP, 300.0),
    ("dive-turn", DIVE_TURN_FROM_TOP, 1000.0),
    ("dive-turn", DIVE_TURN_FROM_TOP, 3000.0),
];

// ---- Native build rate (`NATIVE`) ---------------------------------------------------------------

#[test]
fn gpu_drawn_partition_while_flying_over_town_low() {
    check_partition_flights("town", NATIVE, &[("low", LOW)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_town_high() {
    check_partition_flights("town", NATIVE, &[("high", HIGH)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_town_spin() {
    check_partition_flights("town", NATIVE, &[("spin", SPIN)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_town_dive() {
    check_partition_flights("town", NATIVE, &[("dive-top", DIVE_FROM_TOP)], &[300.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_a_terrain_low() {
    check_partition_flights("stress-1e10", NATIVE, &[("low", LOW)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_a_terrain_high() {
    check_partition_flights("stress-1e10", NATIVE, &[("high", HIGH)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_a_terrain_spin() {
    check_partition_flights("stress-1e10", NATIVE, &[("spin", SPIN)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_while_flying_over_a_terrain_dive() {
    check_partition_flights("stress-1e10", NATIVE, &[("dive-top", DIVE_FROM_TOP)], &[300.0]);
}

// ---- Page build rate (`PAGE = 6`, `PAGE_MESHES = 48`) -------------------------------------------

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_town_low() {
    check_partition_flights("town", PAGE, &[("low", LOW)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_town_high() {
    check_partition_flights("town", PAGE, &[("high", HIGH)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_town_spin() {
    check_partition_flights("town", PAGE, &[("spin", SPIN)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_town_dive() {
    let spec = cut_scene("town");
    let flight = fly(&spec, DIVE_FROM_TOP, 300.0, PAGE, Mode::Handover, None, None);
    println!("Partition town dive at page rate: {flight:?}");
    flight.assert_clean("town-dive-page");
    assert!(flight.swaps > 0, "multi-level dive must transition levels: {flight:?}");
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_a_terrain_low() {
    check_partition_flights("stress-1e10", PAGE, &[("low", LOW)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_a_terrain_high() {
    check_partition_flights("stress-1e10", PAGE, &[("high", HIGH)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_a_terrain_spin() {
    check_partition_flights("stress-1e10", PAGE, &[("spin", SPIN)], &[10.0, 40.0, 160.0]);
}

#[test]
fn gpu_drawn_partition_at_a_page_s_rate_over_a_terrain_dive() {
    let spec = cut_scene("stress-1e10");
    let flight = fly(&spec, DIVE_FROM_TOP, 300.0, PAGE, Mode::Handover, None, None);
    println!("Partition terrain dive at page rate: {flight:?}");
    flight.assert_clean("terrain-dive-page");
    assert!(flight.swaps > 0, "multi-level dive must transition levels: {flight:?}");
}

// ---- Off-the-frame background threads and background meshing (`OFF_FRAME`) ----------------------

#[test]
fn gpu_drawn_partition_off_the_frame_over_town_circles() {
    check_partition_flights(
        "town",
        OFF_FRAME,
        &[("low", LOW), ("high", HIGH), ("spin", SPIN)],
        &[40.0, 160.0],
    );
}

#[test]
fn gpu_drawn_partition_off_the_frame_over_town_dive() {
    check_partition_flights("town", OFF_FRAME, &[("dive-top", DIVE_FROM_TOP)], &[300.0]);
}

#[test]
fn gpu_drawn_partition_off_the_frame_over_a_terrain_circles() {
    check_partition_flights(
        "stress-1e10",
        OFF_FRAME,
        &[("low", LOW), ("high", HIGH), ("spin", SPIN)],
        &[40.0, 160.0],
    );
}

#[test]
fn gpu_drawn_partition_off_the_frame_over_a_terrain_dive() {
    check_partition_flights("stress-1e10", OFF_FRAME, &[("dive-top", DIVE_FROM_TOP)], &[300.0]);
}

// ---- Fast flights (1,000 and 3,000 m/s) ---------------------------------------------------------

#[test]
fn gpu_drawn_partition_flying_fast_over_town_off_the_frame() {
    check_fast_partition_flights("town", OFF_FRAME, &CIRCLES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_town_off_the_frame_diving() {
    check_fast_partition_flights("town", OFF_FRAME, &DIVES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_town_at_a_page_s_rate() {
    check_fast_partition_flights("town", PAGE, &CIRCLES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_town_at_a_page_s_rate_diving() {
    check_fast_partition_flights("town", PAGE, &DIVES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_a_terrain_off_the_frame() {
    check_fast_partition_flights("stress-1e10", OFF_FRAME, &CIRCLES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_a_terrain_off_the_frame_diving() {
    check_fast_partition_flights("stress-1e10", OFF_FRAME, &DIVES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_a_terrain_at_a_page_s_rate() {
    check_fast_partition_flights("stress-1e10", PAGE, &CIRCLES);
}

#[test]
fn gpu_drawn_partition_flying_fast_over_a_terrain_at_a_page_s_rate_diving() {
    check_fast_partition_flights("stress-1e10", PAGE, &DIVES);
}

// ---- Partition form of `gpu_no_stand_in_over_what_is_ready` (approach + retreat, 0 overlap) -----

#[test]
fn gpu_drawn_partition_never_overlaps_or_draws_unready_over_town() {
    // 600 m/s over 240 frames (2,400 m) traverses the full 1,200 m -> 12 m dive AND the 12 m ->
    // 1,200 m climb in one flight, exercising both atomic refine and atomic coarsen under page
    // rate limits with zero overlap and zero unready nodes.
    let spec = cut_scene("town");
    for (name, path) in [("dive", DIVE_FROM_TOP), ("dive-turn", DIVE_TURN_FROM_TOP)] {
        let flight = fly(&spec, path, 600.0, PAGE, Mode::Handover, None, None);
        println!("Partition overlap check town {name}: {flight:?}");
        flight.assert_clean(&format!("town-{name}-roundtrip"));
        assert!(flight.swaps > 0, "town {name} roundtrip must swap levels");
    }
}

#[test]
fn gpu_drawn_partition_never_overlaps_or_draws_unready_over_a_terrain() {
    let spec = cut_scene("stress-1e10");
    for (name, path) in [("dive", DIVE_FROM_TOP), ("dive-turn", DIVE_TURN_FROM_TOP)] {
        let flight = fly(&spec, path, 600.0, PAGE, Mode::Handover, None, None);
        println!("Partition overlap check terrain {name}: {flight:?}");
        flight.assert_clean(&format!("terrain-{name}-roundtrip"));
        assert!(flight.swaps > 0, "terrain {name} roundtrip must swap levels");
    }
}

// ---- Failing Control Arms -----------------------------------------------------------------------

#[test]
fn gpu_drawn_partition_current_clipmap_build_control() {
    // Control 1: the current bare clipmap build (`use_cut = false`, stand-ins retired) drops inner
    // clipmap rings as soon as the camera descends or crosses ring snaps before the 6-builds/frame
    // streaming queue finishes the replacements, leaving rendered holes where `Mode::Handover` on
    // the exact same flight has zero defects and zero pixel holes.
    for scene in ["town", "stress-1e10"] {
        let spec = cut_scene(scene);
        let control = fly(&spec, DIVE_FROM_TOP, 300.0, PAGE, Mode::CurrentClipmapBuild, None, None);
        println!("Control CurrentClipmapBuild {scene}: {control:?}");
        assert!(
            control.pixel_holes > 0,
            "bare clipmap build without stand-ins left 0 holes on {scene} dive: {control:?}"
        );
        let fixed = fly(&spec, DIVE_FROM_TOP, 300.0, PAGE, Mode::Handover, None, None);
        fixed.assert_clean(&format!("{scene}-handover-vs-clipmap-control"));
    }
}

#[test]
fn gpu_drawn_partition_non_atomic_refine_control() {
    // Control 2: non-atomic refine (`HandoverOptions { atomic: false, .. }`) replaces a parent as
    // soon as any subset of its children is ready, opening partition holes on the dive over both
    // `town` and `stress-1e10`.
    for scene in ["town", "stress-1e10"] {
        let spec = cut_scene(scene);
        let control = fly(&spec, DIVE_FROM_TOP, 300.0, PAGE, Mode::NonAtomicRefine, None, None);
        println!("Control NonAtomicRefine {scene}: {control:?}");
        assert!(
            control.partition_holes > 0,
            "non-atomic refine control left 0 partition holes on {scene}: {control:?}"
        );
    }
}

#[test]
fn gpu_drawn_partition_impatient_unready_control() {
    // Control 3: impatient handover (`HandoverOptions { wait: false, .. }`) draws wanted children
    // before they are resident, meshed and uploaded on the GPU (`unready > 0`).
    let spec = cut_scene("town");
    let control = fly(&spec, DIVE_FROM_TOP, 300.0, PAGE, Mode::ImpatientUnready, None, None);
    println!("Control ImpatientUnready town: {control:?}");
    assert!(control.unready > 0, "impatient handover control drew 0 unready nodes: {control:?}");
}

#[test]
fn gpu_drawn_partition_off_the_frame_non_atomic_control() {
    // Control 4: off-the-frame background streaming and meshing with `atomic: false` and a 4-mesh
    // per-frame GPU upload cap cannot upload all 8 children of a refining octree parent in one
    // frame, opening partition holes (`partition_holes > 0`), whereas `Mode::Handover` under the
    // exact same 4-mesh cap holds the parent cleanly (`partition_holes == 0`, `pixel_holes == 0`).
    let spec = cut_scene("town");
    let control = fly(&spec, DIVE_FROM_TOP, 300.0, OFF_FRAME, Mode::NonAtomicRefine, Some(4), None);
    println!("Control OFF_FRAME NonAtomicRefine town: {control:?}");
    assert!(
        control.partition_holes > 0,
        "off-the-frame non-atomic control left 0 partition holes: {control:?}"
    );
    let fixed = fly(&spec, DIVE_FROM_TOP, 300.0, OFF_FRAME, Mode::Handover, Some(4), None);
    fixed.assert_clean("town-off-frame-4mesh-handover");
}

#[test]
fn gpu_drawn_partition_overlap_and_unbalanced_controls() {
    // Control 5: verifies that the GPU partition overlap and 2:1 balance checkers catch a planted
    // ancestor-over-children overlap (`overlaps > 0`, what stand-ins used to cause without stencil
    // regions) and a planted 2-level neighbour jump (`unbalanced > 0`) on a real GPU-drawn frame.
    let spec = cut_scene("town");
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, [480, 270]);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let view = camera_at(&template, HIGH, 0.0, 0.0);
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
    let handover = streaming.cut_handover(0).expect("handover");
    let lod = LodFrame {
        cut: streaming.cut_list(0).map(<[_]>::to_vec),
        handover: Some(handover.clone()),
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
    let drawn = renderer.world_drawn();
    let mut cov = Coverage::new();
    assert_eq!(cov.defects(&handover.tree, &drawn), (0, 0));
    assert_eq!(unbalanced(&handover.tree, &drawn), 0);

    // Plant an ancestor over a drawn node -> `overlaps > 0`.
    let fine = *drawn.iter().min_by_key(|n| n.0).expect("non-empty drawn set");
    assert!(fine.0 < handover.tree.top_level(), "HIGH cut refines below top_level");
    let mut overlapping = drawn.clone();
    overlapping.push((fine.0 + 1, ancestor(fine.0, fine.1, fine.0 + 1)));
    let (_, overlaps) = cov.defects(&handover.tree, &overlapping);
    assert!(overlaps > 0, "planted ancestor over ready children was not caught as an overlap");

    // Plant a 2-level step by coarsening one root's neighbourhood while keeping a fine neighbour ->
    // `unbalanced > 0`.
    let octant_children = |level: u8, key: ChunkKey| {
        (0..8i64).map(move |i| {
            (
                level - 1,
                ChunkKey::new(2 * key.x + (i & 1), 2 * key.y + ((i >> 1) & 1), 2 * key.z + ((i >> 2) & 1)),
            )
        })
    };
    let top = handover.tree.top_level();
    let mut two_step: Vec<NodeKey> = handover.tree.roots().into_iter().map(|k| (top, k)).collect();
    if top >= 2 {
        let r0 = two_step.remove(0);
        let c1: Vec<NodeKey> =
            octant_children(r0.0, r0.1).filter(|&(l, k)| !handover.tree.info(l, k).empty).collect();
        let first_c1 = c1[0];
        two_step.extend(c1.into_iter().skip(1));
        two_step.extend(
            octant_children(first_c1.0, first_c1.1).filter(|&(l, k)| !handover.tree.info(l, k).empty),
        );
        if two_step.iter().any(|n| n.0 == top) && two_step.iter().any(|n| n.0 <= top - 2) {
            assert!(
                unbalanced(&handover.tree, &two_step) > 0,
                "planted 2-level step was not caught by unbalanced()"
            );
        }
    }
}

#[test]
fn gpu_drawn_partition_across_two_panes_at_different_altitudes() {
    // Criteria (`[B1]`): two stationary camera panes on the same `WorldGpu` at very different
    // altitudes (Pane 0 at 2.5 m drawing L0 chunks, Pane 1 at 500 m drawing coarse bricks only)
    // drawing alternately in the same frame hold independent balanced ready partitions with `0`
    // pixel holes, `incomplete == false`, `0` L0 slot evictions, and `0` false swaps in
    // `WorldGpu::swap_log` and `WorldGpu::pane_swap_log`; control: interleaving both partitions
    // into one un-scoped `SwapLog` logs false swaps every frame.
    let spec = cut_scene("town");
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::with_samples(&gpu, 1);
    let size = [480u32, 270];
    let target = PaneTarget::with_samples(&gpu, size, 1);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let ground = common::Ground::of(&spec);

    let mut low_view = camera_at(&template, LOW, 0.0, 0.0);
    low_view.distance = 2.5;
    let mut high_view = camera_at(&template, HIGH, 0.0, 0.0);
    high_view.distance = 500.0;
    let views = [low_view, high_view];
    let contents = [PaneContent::Scene, PaneContent::Scene];

    let sky = {
        let empty_frame = cav_render::Frame {
            scene: &bare,
            view: &views[0],
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: None,
            lod: None,
        };
        renderer.draw_complete(&gpu, &target, empty_frame).unwrap();
        let empty = gpu.read_rgba8(target.texture()).unwrap();
        [empty[0], empty[1], empty[2]]
    };

    let mut streaming = Streaming::default();
    streaming.use_cut = true;
    streaming.refresh(&bare, &views, &contents);
    if let Some(mem) = settled_memories().lock().unwrap().get(&spec.name).cloned() {
        streaming.recall_cut(&mem);
        streaming.refresh(&bare, &views, &contents);
    }
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        if streaming.take_cut_dirty() {
            streaming.refresh(&bare, &views, &contents);
        }
    }
    if let Some(mem) = streaming.cut_memory() {
        settled_memories().lock().unwrap().entry(spec.name.clone()).or_default().merge(&mem);
    }

    let draw_pane = |pane: usize, streaming: &Streaming, complete: bool| -> (Vec<NodeKey>, u64) {
        let ho = streaming.cut_handover(pane).expect("cut handover");
        let sid = ho.gpu_ready.stream_id();
        let lod = LodFrame {
            cut: streaming.cut_list(pane).map(<[_]>::to_vec),
            handover: Some(ho.clone()),
            ..Default::default()
        };
        let wf = streaming.frame().expect("world frame");
        let frame = cav_render::Frame {
            scene: &bare,
            view: &views[pane],
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: Some(wf),
            lod: Some(&lod),
        };
        if complete {
            renderer.draw_complete(&gpu, &target, frame).unwrap();
        } else {
            renderer.draw(&gpu, &target, frame).unwrap();
        }
        let rgba = gpu.read_rgba8(target.texture()).unwrap();
        let mask = if let Some(ground) = ground {
            let over = common::over_the_world(&views[pane], size, &ground);
            over.iter().zip(rgba.chunks(4)).map(|(o, p)| *o && p[..3] == sky).collect()
        } else {
            holes(&rgba, size, sky)
        };
        let px_holes = mask.iter().filter(|h| **h).count();
        assert_eq!(px_holes, 0, "pane {pane} showed {px_holes} background hole pixels");
        let drawn = renderer.world_drawn();
        assert_eq!(Coverage::new().defects(&ho.tree, &drawn), (0, 0), "pane {pane} partition defects");
        assert_eq!(unbalanced(&ho.tree, &drawn), 0, "pane {pane} unbalanced");
        let wg = renderer.world_parts().1.lock().unwrap();
        assert!(drawn.iter().all(|&n| wg.is_node_ready(wf, n)), "pane {pane} drew an unready node");
        (drawn, sid)
    };

    // Initial settle draw of both panes.
    let (d0_init, sid0) = draw_pane(0, &streaming, true);
    let (d1_init, sid1) = draw_pane(1, &streaming, true);
    assert_ne!(sid0, sid1);
    assert_ne!(d0_init, d1_init);
    assert!(d0_init.iter().any(|n| n.0 == 0), "low pane 0 must draw L0 chunks");

    let dropped_before = {
        let mut wg = renderer.world_parts().1.lock().unwrap();
        wg.swap_log = Some(Box::new(SwapLog::new()));
        wg.dropped_meshes()
    };

    let mut interleaved_control = SwapLog::new();
    for _ in 0..8 {
        let (d0, _) = draw_pane(0, &streaming, false);
        assert!(!renderer.world_incomplete(), "pane 0 must stay complete once settled");
        let (d1, _) = draw_pane(1, &streaming, false);
        assert!(!renderer.world_incomplete(), "pane 1 must stay complete once settled");
        assert_eq!(d0, d0_init);
        assert_eq!(d1, d1_init);
        interleaved_control.observe(&d0);
        interleaved_control.observe(&d1);
    }

    let wg = renderer.world_parts().1.lock().unwrap();
    assert_eq!(wg.dropped_meshes(), dropped_before, "alternating panes must not evict L0 slots");
    assert!(wg.swap_log.as_ref().unwrap().swaps().is_empty(), "stationary pane 0 logged false swaps");
    assert!(wg.pane_swap_log(sid1).unwrap().swaps().is_empty(), "stationary pane 1 logged false swaps");
    assert!(
        !interleaved_control.swaps().is_empty(),
        "control: unscoped SwapLog across 2.5 m and 500 m panes must log false swaps"
    );
}

// ---- LT-6 Smooth Coarse Surface & CDLOD Geomorph GPU Seam Gates (`TASK-S25-59`) ------------------

#[test]
#[ignore = "reads CAV_HOLES_DUMP_FILE, a file a run with CAV_HOLES_DUMP made"]
fn analyse_a_frame_dump() {
    let path = std::env::var("CAV_HOLES_DUMP_FILE").expect("CAV_HOLES_DUMP_FILE");
    let text = std::fs::read_to_string(path).expect("the dump file");
    let mut size = [0u32; 2];
    let mut pixels = Vec::new();
    let mut rest = String::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "S" => size = [f[1].parse().unwrap(), f[2].parse().unwrap()],
            "H" => pixels.push((f[1].parse().unwrap(), f[2].parse().unwrap())),
            _ => {
                rest += line;
                rest.push('\n');
            }
        }
    }
    let dump = cav_render::world::FrameDump::from_text(&rest).expect("the dump's lines");
    for line in cover_report(&dump, size, &pixels) {
        println!("{line}");
    }
}

fn count_sky_pixels(rgba: &[u8], sky_rgba: &[u8]) -> usize {
    rgba.chunks(4).zip(sky_rgba.chunks(4)).filter(|(p, bg)| p[..3] == bg[..3]).count()
}

fn lt6_smooth_two_to_one_fixture() -> (cav_sim::world::clipmap::WorldFrame, LodFrame) {
    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::clipmap::WorldFrame;
    use cav_sim::world::coarse::CoarseSurfaceMemo;
    use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
    use std::sync::Arc;

    let world_spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("stone", 2400.0, "#8a8478")],
        pieces: vec![PieceSpec {
            label: "waves".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-192.0, -192.0],
                hi: [192.0, 256.0],
                bottom: -16.0,
                level: 16.0,
                relief: 4.5,
                wavelength: 16.0,
                seed: 11,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 4.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let hash = world_spec.hash();
    let world = World::new(&world_spec);
    let mut memo = CoarseSurfaceMemo::default();
    let mut mesher = cav_core::voxel::coarse::mesh::Mesher::default();
    let mut frame = WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        ring: 4,
        levels: 3,
        extent: world.extent(),
        world: hash,
        ..WorldFrame::default()
    };
    let mut list = Vec::new();
    for kx in 0..2 {
        for ky in -4..6 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some((_, surface)) = world
                .coarse_surface_linked_cached(
                    1,
                    key,
                    &mut memo.bricks,
                    &mut memo.parent_surfaces,
                    &mut mesher,
                )
                .unwrap()
            {
                frame.surfaces.insert((1, key), Arc::new(surface));
            } else {
                frame.empty.insert((1, key));
            }
            list.push((1, key));
        }
    }
    for kx in -3..0 {
        for ky in -2..3 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some(surface) = world.coarse_surface(2, key, &mut memo.bricks, &mut mesher).unwrap() {
                frame.surfaces.insert((2, key), Arc::new(surface));
            } else {
                frame.empty.insert((2, key));
            }
            list.push((2, key));
        }
    }
    (frame, LodFrame { list: Some(list), ..LodFrame::default() })
}

#[test]
fn gpu_lt6_smooth_two_to_one_cut_has_zero_holes_across_morph_factors() {
    // LT-6 (`docs/research/lod-transitions.md` §4.2, §4.4, §6): across a 2:1-balanced `L1 <-> L2`
    // smooth-surface cut (`SurfaceArena`) over curved terrain (`wavelength = 16 m, relief = 4.5 m`)
    // viewed obliquely across the shared `x = 0` boundary so 100 % of the viewport covers ground,
    // boundary pinning (`m = 1` facing coarser) + `coarse_stitches` produce 0 sky/hole pixels for
    // `fixed_morph` in `[None, 0.0, 0.25, 0.5, 0.75, 1.0]`.
    use cav_sim::world::clipmap::{Seams, WorldFrame};

    let (frame, lod) = lt6_smooth_two_to_one_fixture();
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    renderer.set_surface_min_level(1);
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let scene = SceneSpec { world: None, ..SceneSpec::room() };
    let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 32.0, 14.0];
    view.yaw = 0.0;
    view.pitch = 28.0;
    view.distance = 24.0;
    view.seams = Seams::Dither;

    let render_arm = |world_opt: Option<&WorldFrame>, fixed: Option<f32>| {
        renderer.world_parts().1.lock().unwrap().fixed_morph = fixed;
        let f = cav_render::Frame {
            scene: &scene,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: world_opt,
            lod: world_opt.map(|_| &lod),
        };
        renderer.draw_complete(&gpu, &target, f).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };

    let sky = render_arm(None, None);
    for fixed in [None, Some(0.0), Some(0.25), Some(0.5), Some(0.75), Some(1.0)] {
        let rgba = render_arm(Some(&frame), fixed);
        let sky_px = count_sky_pixels(&rgba, &sky);
        assert_eq!(
            sky_px, 0,
            "LT-6: 2:1 smooth L1<->L2 seam leaked {sky_px} sky pixels at fixed_morph={fixed:?}"
        );
    }
    renderer.world_parts().1.lock().unwrap().fixed_morph = None;
}

#[test]
fn gpu_lt6_smooth_two_to_one_cut_unpinned_control_cracks() {
    // Paired failing control (`LT-6` (i)): `force_face_morph_zero = true` unpins the `2:1`
    // boundary (`m = 0`), opening T-junction cracks (`control_holes > 0`) on the exact same frame.
    use cav_sim::world::clipmap::{Seams, WorldFrame};

    let (frame, lod) = lt6_smooth_two_to_one_fixture();
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    renderer.set_surface_min_level(1);
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let scene = SceneSpec { world: None, ..SceneSpec::room() };
    let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 32.0, 14.0];
    view.yaw = 0.0;
    view.pitch = 28.0;
    view.distance = 24.0;
    view.seams = Seams::Dither;

    let render_arm = |world_opt: Option<&WorldFrame>, force_zero: bool| {
        {
            let mut w = renderer.world_parts().1.lock().unwrap();
            w.fixed_morph = Some(0.0);
            w.force_face_morph_zero = force_zero;
        }
        let f = cav_render::Frame {
            scene: &scene,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: world_opt,
            lod: world_opt.map(|_| &lod),
        };
        renderer.draw_complete(&gpu, &target, f).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };

    let sky = render_arm(None, false);
    let control_rgba = render_arm(Some(&frame), true);
    let control_holes = count_sky_pixels(&control_rgba, &sky);
    {
        let mut w = renderer.world_parts().1.lock().unwrap();
        w.fixed_morph = None;
        w.force_face_morph_zero = false;
    }
    println!("LT-6 GPU L1<->L2 unpinned control holes = {control_holes}");
    assert!(
        control_holes > 0,
        "control: force_face_morph_zero = true must open T-junction cracks along the 2:1 seam"
    );
}

#[test]
fn gpu_lt6_unbalanced_two_level_smooth_cut_control_cracks() {
    // Paired failing control (`LT-6` (ii)): an unbalanced 2-level `L1 <-> L3` (`1 m` vs `4 m`
    // cells) smooth-surface step violates 2:1 balance (leaving `coarser_27 == 0` because pinning
    // operates strictly across `2:1` `level ± 1` interfaces) and leaks sky cracks (`holes > 0`).
    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::clipmap::{Seams, WorldFrame};
    use cav_sim::world::coarse::CoarseSurfaceMemo;
    use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
    use std::sync::Arc;

    let world_spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("stone", 2400.0, "#8a8478")],
        pieces: vec![PieceSpec {
            label: "waves".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-256.0, -256.0],
                hi: [192.0, 256.0],
                bottom: -16.0,
                level: 16.0,
                relief: 4.5,
                wavelength: 16.0,
                seed: 11,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 4.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let hash = world_spec.hash();
    let world = World::new(&world_spec);
    let mut memo = CoarseSurfaceMemo::default();
    let mut mesher = cav_core::voxel::coarse::mesh::Mesher::default();
    let mut frame = WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        ring: 4,
        levels: 4,
        extent: world.extent(),
        world: hash,
        ..WorldFrame::default()
    };
    let mut list = Vec::new();
    for kx in 0..2 {
        for ky in -4..6 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some((_, surface)) = world
                .coarse_surface_linked_cached(
                    1,
                    key,
                    &mut memo.bricks,
                    &mut memo.parent_surfaces,
                    &mut mesher,
                )
                .unwrap()
            {
                frame.surfaces.insert((1, key), Arc::new(surface));
            } else {
                frame.empty.insert((1, key));
            }
            list.push((1, key));
        }
    }
    // Unbalanced `L3` (`128 m` bricks, `4 m` cells) directly abutting `L1` across `x = 0`.
    for kx in -2..0 {
        for ky in -2..2 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some(surface) = world.coarse_surface(3, key, &mut memo.bricks, &mut mesher).unwrap() {
                frame.surfaces.insert((3, key), Arc::new(surface));
            } else {
                frame.empty.insert((3, key));
            }
            list.push((3, key));
        }
    }
    let lod = LodFrame { list: Some(list), ..LodFrame::default() };

    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    renderer.set_surface_min_level(1);
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let scene = SceneSpec { world: None, ..SceneSpec::room() };
    let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 32.0, 14.0];
    view.yaw = 0.0;
    view.pitch = 28.0;
    view.distance = 24.0;
    view.seams = Seams::Off;

    let sky_f = cav_render::Frame {
        scene: &scene,
        view: &view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: None,
        lod: None,
    };
    renderer.draw_complete(&gpu, &target, sky_f).unwrap();
    let sky = gpu.read_rgba8(target.texture()).unwrap();

    let world_f = cav_render::Frame {
        scene: &scene,
        view: &view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&frame),
        lod: Some(&lod),
    };
    renderer.draw_complete(&gpu, &target, world_f).unwrap();
    let rgba = gpu.read_rgba8(target.texture()).unwrap();
    let holes = count_sky_pixels(&rgba, &sky);
    println!("LT-6 GPU unbalanced 2-level L1<->L3 control holes = {holes}");
    assert!(holes > 0, "control: unbalanced L1<->L3 2-level step must leak sky cracks");
}

fn lt6_l1_to_l0_fixture() -> (cav_sim::world::clipmap::WorldFrame, LodFrame) {
    use cav_core::voxel::world::{ChunkCells, ChunkKey};
    use cav_sim::world::clipmap::WorldFrame;
    use cav_sim::world::coarse::CoarseSurfaceMemo;
    use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
    use std::sync::Arc;

    let world_spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("earth", 2000.0, "#7c6e5a")],
        pieces: vec![PieceSpec {
            label: "waves".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-192.0, -192.0],
                hi: [192.0, 192.0],
                bottom: -8.0,
                level: 8.0,
                relief: 2.3,
                wavelength: 10.0,
                seed: 11,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 4.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let hash = world_spec.hash();
    let world = World::new(&world_spec);
    let mut memo = CoarseSurfaceMemo::default();
    let mut mesher = cav_core::voxel::coarse::mesh::Mesher::default();
    let mut frame = WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        ring: 4,
        levels: 2,
        extent: world.extent(),
        world: hash,
        ..WorldFrame::default()
    };
    let mut list = Vec::new();
    for kx in 0..8 {
        for ky in -8..8 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some(chunk) = world.chunk(key).unwrap() {
                frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
            } else {
                frame.empty.insert((0, key));
            }
            list.push((0, key));
        }
    }
    for kx in -4..0 {
        for ky in -4..4 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some((_, surface)) = world
                .coarse_surface_linked_cached(
                    1,
                    key,
                    &mut memo.bricks,
                    &mut memo.parent_surfaces,
                    &mut mesher,
                )
                .unwrap()
            {
                frame.surfaces.insert((1, key), Arc::new(surface));
            } else {
                frame.empty.insert((1, key));
            }
            list.push((1, key));
        }
    }
    (frame, LodFrame { list: Some(list), ..LodFrame::default() })
}

fn lt6_l1_to_l0_holes(frame: &cav_sim::world::clipmap::WorldFrame, lod: &LodFrame, no_skirts: bool) -> usize {
    use cav_sim::world::clipmap::Seams;
    let gpu = Gpu::new().expect("a GPU");
    let renderer = Renderer::new(&gpu);
    renderer.set_surface_min_level(1);
    let size = [480u32, 270];
    let target = PaneTarget::new(&gpu, size);
    let scene = SceneSpec { world: None, ..SceneSpec::room() };
    let mut total = 0;
    for yaw in [0.0, 180.0] {
        let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        view.target = [0.0, 16.0, 7.5];
        view.yaw = yaw;
        view.pitch = 28.0;
        view.distance = 16.0;
        view.seams = Seams::Dither;
        renderer.world_parts().1.lock().unwrap().disable_finer_skirts = no_skirts;
        let sky_frame = cav_render::Frame {
            scene: &scene,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: None,
            lod: None,
        };
        renderer.draw_complete(&gpu, &target, sky_frame).unwrap();
        let sky = gpu.read_rgba8(target.texture()).unwrap();

        let world_frame = cav_render::Frame {
            scene: &scene,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: Some(frame),
            lod: Some(lod),
        };
        renderer.draw_complete(&gpu, &target, world_frame).unwrap();
        let rgba = gpu.read_rgba8(target.texture()).unwrap();
        total += count_sky_pixels(&rgba, &sky);
    }
    renderer.world_parts().1.lock().unwrap().disable_finer_skirts = false;
    total
}

#[test]
fn gpu_lt6_l1_to_l0_skirts_seal_greedy_to_smooth_transition() {
    let (frame, lod) = lt6_l1_to_l0_fixture();
    let holes = lt6_l1_to_l0_holes(&frame, &lod, false);
    assert_eq!(holes, 0, "LT-6: L1<->L0 skirted transition leaked {holes} sky pixels");
}

#[test]
fn gpu_lt6_l1_to_l0_skirts_disabled_control_leaks() {
    let (frame, lod) = lt6_l1_to_l0_fixture();
    let control_holes = lt6_l1_to_l0_holes(&frame, &lod, true);
    println!("LT-6 GPU L1<->L0 unskirted control holes = {control_holes}");
    assert!(
        control_holes > 0,
        "control: disable_finer_skirts = true must expose gaps at the cubic-to-smooth L0<->L1 step"
    );
}

#[test]
fn gpu_lt6_still_and_one_shot_town_renders_are_deterministic_without_dither() {
    // LT-8 (`docs/research/lod-transitions.md` §4.2, §6, retiring `REST_FRAMES`, `at_rest`, and
    // screen-dither fringes): on `town` (`use_cut = true`), frame 1, frame 30, and a fresh one-shot
    // `draw_complete` with `Seams::Dither` produce 0 differing pixels (no temporal rest timer or
    // dithered fringe).
    use cav_sim::world::clipmap::Seams;

    let spec = cav_sim::load("town").expect("a dev scene");
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut view = ViewSpec::framing(&spec, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.distance = 150.0;
    view.seams = Seams::Dither;

    let mut streaming = Streaming::default();
    streaming.use_cut = true;
    streaming.set_surface_min_level(1);
    let contents = [PaneContent::Scene];
    streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
    loop {
        while streaming.pending() > 0 {
            streaming.step(usize::MAX, f64::INFINITY);
            if streaming.take_cut_dirty() {
                streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
            }
        }
        if !streaming.take_cut_dirty() {
            break;
        }
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
    }
    let lod = LodFrame {
        cut: streaming.cut_list(0).map(<[_]>::to_vec),
        handover: streaming.cut_handover(0),
        ..Default::default()
    };

    let gpu = Gpu::new().expect("a GPU");
    let size = [640u32, 360];
    let count_diff = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();

    let renderer = Renderer::new(&gpu);
    renderer.set_surface_min_level(1);
    let target = PaneTarget::new(&gpu, size);
    let draw_view = |r: &Renderer, t: &PaneTarget, v: &ViewSpec, complete: bool| {
        let f = cav_render::Frame {
            scene: &bare,
            view: v,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: Some(&lod),
        };
        if complete {
            r.draw_complete(&gpu, t, f).unwrap();
        } else {
            r.draw(&gpu, t, f).unwrap();
        }
    };
    draw_view(&renderer, &target, &view, true);
    let frame_1 = gpu.read_rgba8(target.texture()).unwrap();
    for _ in 2..=30 {
        draw_view(&renderer, &target, &view, false);
    }
    let frame_30 = gpu.read_rgba8(target.texture()).unwrap();
    assert_eq!(count_diff(&frame_1, &frame_30), 0, "still camera changed pixels between frame 1 and 30");

    let one_shot_renderer = Renderer::new(&gpu);
    one_shot_renderer.set_surface_min_level(1);
    let one_shot_target = PaneTarget::new(&gpu, size);
    draw_view(&one_shot_renderer, &one_shot_target, &view, true);
    let one_shot = gpu.read_rgba8(one_shot_target.texture()).unwrap();
    assert_eq!(count_diff(&frame_1, &one_shot), 0, "one-shot render differs from settled still render");

    // Single-variable failing control (`I2`): planting a frame-indexed temporal morph perturbation
    // (`plant_temporal_morph_jitter = true`) breaks still-camera frame-to-frame determinism.
    renderer.world_parts().1.lock().unwrap().plant_temporal_morph_jitter = true;
    draw_view(&renderer, &target, &view, false);
    let jitter_a = gpu.read_rgba8(target.texture()).unwrap();
    draw_view(&renderer, &target, &view, false);
    let jitter_b = gpu.read_rgba8(target.texture()).unwrap();
    renderer.world_parts().1.lock().unwrap().plant_temporal_morph_jitter = false;
    let jitter_diff = count_diff(&jitter_a, &jitter_b);
    println!("LT-8 still town temporal-jitter control: {jitter_diff} differing pixels");
    assert!(
        jitter_diff > 0,
        "control: planted frame-indexed morph jitter must fail still-camera determinism"
    );
}

#[test]
fn gpu_lt6_town_geomorph_disabled_control_differs() {
    // Active-displacement check on `town` at 150 m: enabling CDLOD geomorph (`Seams::Dither`)
    // genuinely displaces transition vertices relative to unmorphed `Seams::Off`.
    use cav_sim::world::clipmap::Seams;

    let spec = cav_sim::load("town").expect("a dev scene");
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut view = ViewSpec::framing(&spec, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.distance = 150.0;
    view.seams = Seams::Dither;

    let mut streaming = Streaming::default();
    streaming.use_cut = true;
    streaming.set_surface_min_level(1);
    let contents = [PaneContent::Scene];
    streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
    loop {
        while streaming.pending() > 0 {
            streaming.step(usize::MAX, f64::INFINITY);
            if streaming.take_cut_dirty() {
                streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
            }
        }
        if !streaming.take_cut_dirty() {
            break;
        }
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
    }
    let lod = LodFrame {
        cut: streaming.cut_list(0).map(<[_]>::to_vec),
        handover: streaming.cut_handover(0),
        ..Default::default()
    };

    let gpu = Gpu::new().expect("a GPU");
    let size = [640u32, 360];
    let renderer = Renderer::new(&gpu);
    renderer.set_surface_min_level(1);
    let target = PaneTarget::new(&gpu, size);
    let render_seams = |seams: Seams| {
        let mut v = view.clone();
        v.seams = seams;
        let f = cav_render::Frame {
            scene: &bare,
            view: &v,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: Some(&lod),
        };
        renderer.draw_complete(&gpu, &target, f).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };
    let morphed = render_seams(Seams::Dither);
    let unmorphed = render_seams(Seams::Off);
    let differs = morphed.chunks(4).zip(unmorphed.chunks(4)).filter(|(x, y)| x != y).count();
    println!("LT-6 town at 150 m: morphed vs unmorphed = {differs} differing pixels");
    assert!(differs > 0, "control: CDLOD geomorph must morph transition vertices on town at 150 m");
}
