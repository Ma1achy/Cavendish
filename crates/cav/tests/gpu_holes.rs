//! G1 (`docs/slices/S25.md` §3, TASK-S25-17): no holes in the world while the camera flies, the
//! owner's report of 28 Nov 2026 (gaps between levels of detail, between chunks, between far
//! bricks and near meshes).
//!
//! The streaming (`cav_engine::world::Streaming`) and the renderer are driven frame by frame as
//! the application drives them, the streaming's work a frame fixed (a count, not a time), and each
//! frame read back. A **hole pixel** is a pixel exactly the background's colour with a pixel of
//! the world on its row both left and right, and on its column both above and below (inside the
//! world's silhouette). Holes on the silhouette's own edge, open to the sky, are not counted: the
//! detector's stated blind spot (§6).

mod common;

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_memtest::{Counting, peak_during};
use cav_render::{PaneTarget, Renderer};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// The hole pixels of `rgba` (`size` pixels, rows top to bottom) against the background colour
/// `sky`: background pixels with a non-background pixel on their row on both sides and on their
/// column above and below. Returns a mask, one entry a pixel.
/// For each hole pixel, the bricks and chunks of a frame's draw lists whose boxes the pixel's ray
/// crosses, nearest first (`FrameDump::covering`): kind (`C` drawn chunk, `B` brick the GPU holds,
/// `U` wanted and not ready), level and key, its box, whether it was selected, a stand-in, in the
/// draw order, drawn whole, its band mode and mesh size. `margin` grows each box (metres).
fn cover_report(dump: &cav_render::world::FrameDump, size: [u32; 2], holes: &[(u32, u32)]) -> Vec<String> {
    let mut lines = Vec::new();
    for &(x, y) in holes {
        let hits = dump.covering(size, x, y, 0.0);
        lines.push(format!("COVER ({x},{y}): {} boxes on the ray", hits.len()));
        for (t, i) in hits {
            lines.push(format!(
                "COVER   t {t:.5} {} L{} {:?} lo {:?} side {} selected {} stand_in {} in_order {} whole {} mode {} quads {:?} octants {:08b}",
                i.kind, i.level, i.key, i.lo, i.side, u8::from(i.selected), u8::from(i.stand_in),
                u8::from(i.in_order), u8::from(i.whole), i.mode, i.quads, i.octants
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
    // For each pixel whether a world pixel lies before it along its row (left) or column (above),
    // and after it (right, below).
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

/// Reversed-Z depth-buffer hole detector (`TASK-S25-47`, `WL-R1`): sky / infinite far plane is
/// cleared to `0.0` (with conservative `min` MSAA resolve preserving `0.0` whenever any sample is
/// uncovered), so a depth hole is a `depth <= 0.0` pixel enclosed left, right, above and below by
/// `depth > 0.0` world pixels.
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
    // The cut-down town's ground: a 100 m square, its lowest surface at -0.55 m. A camera 56 m out
    // at 45 degrees looks down on it; one pixel low in the picture sees the ground near the target
    // (over the world); with the target at the edge the far half sees past it.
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
    // Move the target to the edge: the far half of the picture looks past it.
    let forward = cav_render::Camera::new(&view, 16.0 / 9.0).forward;
    let flat = (forward.x.hypot(forward.y)).max(1e-9);
    view.target = [50.0 * forward.x / flat, 50.0 * forward.y / flat, 0.0];
    let over = common::over_the_world(&view, size, &ground);
    let outside = over.iter().filter(|o| !**o).count();
    assert!(outside > over.len() / 4, "the world's far edge is in view: {outside} pixels past it");
    assert!(over.iter().any(|o| *o), "the near ground is still over the world");
    // A mask with one hole on the near ground and one past the edge keeps the first only; control:
    // the unfiltered mask has both.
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
    // A 9×7 picture: a world block with one background pixel inside it (a hole), a notch open to
    // the sky on its top edge (not a hole), and the sky around.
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

    // Reversed-Z depth detector (`sky == 0.0`, world `> 0.0`) agrees pixel-for-pixel; control:
    // legacy Forward-Z sky check (`d < 1.0` treated as world) mistakes `0.0` sky for foreground
    // geometry and misses the interior hole.
    let dmask = depth_holes(&depth, size);
    assert_eq!(dmask, mask);
    let legacy_fwd_mask = depth_holes_where(&depth, size, |d| d < 1.0);
    assert_eq!(
        legacy_fwd_mask.iter().filter(|h| **h).count(),
        0,
        "control: Forward-Z sky=1.0 misses 0.0 hole"
    );
}

/// A camera's path: along a circle of `radius` metres round the array, looking along the way
/// it goes (turned a further `spin` degrees a second) and down at `pitch` degrees from
/// `distance` metres behind its target. Every path keeps every ray of the frame on the town's
/// ground (no sky in the frame), so that any background pixel inside the picture is a hole.
#[derive(Clone, Copy, Debug)]
struct Path {
    radius: f64,
    pitch: f64,
    distance: f64,
    spin: f64,
    /// When above `distance`: a climb and dive instead of a circle, the eye going up and down the
    /// view's ray between `distance` and `climb` metres from a fixed target (straight up and down
    /// for a pitch of 90°), turning `spin` degrees a second (TASK-S25-19).
    climb: f64,
}

/// Low over the ground: the near field, chunk by chunk (the frame from about 8 m to 54 m ahead).
const LOW: Path = Path { radius: 30.0, pitch: 30.0, distance: 24.0, spin: 0.0, climb: 0.0 };
/// Higher, over the near field's edge: the frame from about 21 m to 77 m ahead of the eye, 40 m
/// up, across the change from level 0 to level 1 (town's ring is 16 chunks, 51 m).
const HIGH: Path = Path { radius: 30.0, pitch: 45.0, distance: 56.0, spin: 0.0, climb: 0.0 };
/// Low and turning a whole turn a second as it goes: what comes into view was never drawn by
/// this renderer (the streaming's own stand-ins are all there is).
const SPIN: Path = Path { radius: 12.0, pitch: 30.0, distance: 24.0, spin: 360.0, climb: 0.0 };

/// Straight down and up between 15 m and 600 m over the array, as the owner flew with Space and
/// Shift (TASK-S25-19).
const DIVE: Path = Path { radius: 30.0, pitch: 89.0, distance: 15.0, spin: 0.0, climb: 600.0 };
/// The same, looking 60° down and turning a quarter turn a second: a dive and a turn at once.
const DIVE_TURN: Path = Path { radius: 30.0, pitch: 60.0, distance: 15.0, spin: 90.0, climb: 600.0 };

/// The camera `along` metres along `path`, `seconds` into the flight.
fn camera_at(template: &ViewSpec, path: Path, along: f64, seconds: f64) -> ViewSpec {
    if path.climb > path.distance {
        // A triangle wave between `distance` and `climb` metres from the target.
        let span = path.climb - path.distance;
        let phase = along.rem_euclid(2.0 * span);
        let mut view = template.clone();
        view.target = [path.radius, 0.0, 0.0];
        view.yaw = 90.0 + path.spin * seconds;
        view.pitch = path.pitch;
        view.distance = path.distance + if phase < span { phase } else { 2.0 * span - phase };
        return view;
    }
    let angle = along / path.radius;
    let mut view = template.clone();
    view.target = [path.radius * angle.cos(), path.radius * angle.sin(), 0.0];
    view.yaw = (angle + std::f64::consts::FRAC_PI_2).to_degrees() + 180.0 + path.spin * seconds;
    view.pitch = path.pitch;
    view.distance = path.distance;
    view
}

/// Which of TASK-S25-17's fixes a flight has: all of them, or one taken out (the control arms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fixes {
    /// Everything as the application has it.
    All,
    /// The streaming drops what is no longer wanted at once (`Streaming::without_stand_ins`).
    NoStreamingStandIns,
    /// The renderer stands in only what it has a copy of (`WorldGpu::without_resident_stand_ins`).
    NoResidentStandIns,
    /// A stand-in brick is dithered by the seams' band (`WorldGpu::stand_ins_dithered`).
    StandInsDithered,
    /// Off the frame, a stand-in let go as soon as what it covers is handed to a thread
    /// (`Streaming::stand_ins_go_when_handed_out`, the S25 interim review's I1).
    StandInsGoWhenHandedOut,
    /// A brick in the seams' band dithered even where nothing finer is drawn under it
    /// (`WorldGpu::band_dithered_without_finer`, TASK-S25-19).
    BandDitheredWithoutFiner,
    /// A coarse brick's band dithered over every octant, also those with nothing finer drawn
    /// (`WorldGpu::dither_without_finer_octant`, the dive's frame 151).
    DitherWithoutFinerOctant,
    /// The camera's pane draws and the streaming wants the cut (`cav_sim::world::cut`,
    /// TASK-S25-63), not the clipmap: what the application draws now, every fix on.
    Cut,
    /// [`Self::Cut`] with the streaming dropping what is no longer wanted at once and the
    /// renderer standing in only what it has a copy of: the cut's control (its handover is the
    /// stand-ins until TASK-S25-60 replaces them).
    CutWithoutStandIns,
}

impl Fixes {
    /// Whether the camera draws the cut.
    fn cut(self) -> bool {
        matches!(self, Self::Cut | Self::CutWithoutStandIns)
    }
}

/// What one flight found: frames, the frames with a hole, the hole pixels in all and in the
/// worst frame, and that frame's number.
#[derive(Debug, Default)]
struct Flight {
    frames: usize,
    frames_with: usize,
    holes: usize,
    worst: usize,
    worst_frame: usize,
    /// Every background pixel of every frame, inside the silhouette or not: the paths keep the
    /// sky out of the frame, so any is a hole, open to the frame's edge where the detector cannot
    /// see it (S5's streaming left the near ground missing up to the bottom edge). Recorded, not
    /// held: the far field's budget may leave its farthest bricks out at a frame's far corner
    /// (`MAX_BRICK_OVERDRAW`, said in the renderer's notes), which G1 does not count.
    background: usize,
    /// The hole pixels of the frames whose far field met its budget (`MAX_BRICK_OVERDRAW`, its
    /// farthest bricks left out and said in the renderer's notes): a stated bound, counted apart
    /// off the frame, where the threads' timing makes such frames happen.
    cut_holes: usize,
}

/// How many chunks and bricks the streaming makes a frame: natively (the most a step makes,
/// `MAX_BUILDS_PER_POLL`) and at a page's rate (one thread, a few a frame: the rate at which a
/// region waits many frames for its level, what the owner saw).
const NATIVE: usize = cav_engine::world::MAX_BUILDS_PER_POLL;
/// See [`NATIVE`].
const PAGE: usize = 6;
/// How many meshes the renderer makes a frame: natively its cap (`MAX_MESHES_PER_DRAW`, which
/// binds before its 4 ms there), and in a page what one thread makes in its 4 ms (a mesh about
/// 0.08 ms: `docs/slices/S4.md` §7.10). Counts, not times, so that every run is the same.
const NATIVE_MESHES: usize = cav_render::world::MAX_MESHES_PER_DRAW;
/// See [`NATIVE_MESHES`].
const PAGE_MESHES: usize = 48;
/// As the native application runs (the S25 interim review's I1): chunks and bricks made, and
/// meshes made, on background threads (`Streaming::set_background`,
/// `Renderer::set_background_meshing`), a step held to the engine's 6 ms. Not the same frame by
/// frame on every run: judged over the whole flight.
const OFF_FRAME: usize = usize::MAX;

/// What the first view of each world and camera settled to, kept for the other flights of the test
/// process (see [`fly`]).
fn settled_memories()
-> &'static std::sync::Mutex<std::collections::HashMap<String, cav_engine::world::CutMemory>> {
    static MEMORIES: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, cav_engine::world::CutMemory>>,
    > = std::sync::OnceLock::new();
    MEMORIES.get_or_init(Default::default)
}

/// Flies `frames` frames of `spec` along `path` at `speed` m/s (a frame a sixtieth of a second),
/// the streaming making at most `builds` a frame (a count, not a time, so that the run is the
/// same on every machine), and counts the hole pixels; `png` gets the worst frame.
#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most heap one flight may hold at once (the world, the cut, the staged meshes, the readbacks),
/// bytes. The build PC (24 GB) ran out of memory over the cut flights (TASK-S25-63); measured on the
/// town at 160 m/s: 0.97 GB before the pyramid was bounded during a settle, 0.32 GB after, so 2 GB is
/// room for the renderer's CPU copies and none for a leak. Counted by [`Counting`] (the Rust heap:
/// the driver's own memory is not in it).
const FLIGHT_HEAP_BOUND: usize = 2 << 30;

/// [`fly_unbounded`] under the heap bound: the flight's peak heap is printed and must stay under
/// [`FLIGHT_HEAP_BOUND`]. Control: the bound is the one the measurement is judged by, and a flight
/// that held nothing would show a peak far below any real world's (asserted above 1 MB).
fn fly(spec: &SceneSpec, path: Path, speed: f64, builds: usize, fixes: Fixes, png: Option<&str>) -> Flight {
    let (flight, peak) = peak_during(|| fly_unbounded(spec, path, speed, builds, fixes, png));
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
    fixes: Fixes,
    png: Option<&str>,
) -> Flight {
    let began = std::time::Instant::now();
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    let renderer = Renderer::new(gpu);
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    // The world alone: no towers, so that every pixel not the background's is the world's.
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    streaming.use_cut = fixes.cut();
    streaming.without_stand_ins = matches!(fixes, Fixes::NoStreamingStandIns | Fixes::CutWithoutStandIns);
    streaming.stand_ins_go_when_handed_out = fixes == Fixes::StandInsGoWhenHandedOut;
    let off_frame = builds == OFF_FRAME;
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.without_resident_stand_ins =
            matches!(fixes, Fixes::NoResidentStandIns | Fixes::CutWithoutStandIns);
        // The control takes out every stand-in mechanism: the streaming's, the renderer's resident
        // copies and its retired copies.
        world.without_stand_ins = fixes == Fixes::CutWithoutStandIns;
        world.stand_ins_dithered = fixes == Fixes::StandInsDithered;
        world.band_dithered_without_finer = fixes == Fixes::BandDitheredWithoutFiner;
        world.dither_without_finer_octant = fixes == Fixes::DitherWithoutFinerOctant;
        // `CAV_BAND_OVER_SKY=1`: every flight with the band's pass over the sky mask, to see which
        // tests of this file the mask is what holds (a measurement; not set in a normal run).
        world.band_pass_over_the_sky = std::env::var("CAV_BAND_OVER_SKY").is_ok();
        // The control arm also brings back the old culling against a dithered neighbour, whose cracks
        // this arm used to find (the faces are kept now, so dithering alone leaves no hole).
        world.cull_against_dithered = fixes == Fixes::BandDitheredWithoutFiner;
        world.meshes_a_frame =
            (!off_frame).then_some(if builds == NATIVE { NATIVE_MESHES } else { PAGE_MESHES });
    }
    if off_frame {
        streaming.set_background(true);
        renderer.set_background_meshing(true);
    }
    let contents = [PaneContent::Scene];
    let draw = |view: &ViewSpec,
                world: Option<&cav_sim::world::clipmap::WorldFrame>,
                cut: Option<&[cav_engine::world::Entry]>,
                complete: bool| {
        // The camera's cut, handed over as the engine hands it (`LodFrame::cut`).
        let lod = cut.map(|list| cav_sim::world::lod_view::LodFrame {
            cut: Some(list.to_vec()),
            ..Default::default()
        });
        let frame = cav_render::Frame {
            scene: &bare,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world,
            lod: lod.as_ref(),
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
    let setup = began.elapsed().as_secs_f64();
    let settle_began = std::time::Instant::now();
    // The first view made whole and drawn whole, as a load does.
    streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    // The first view's settle is the same every time a world is flown from it (a node's `E` is of its
    // world), and over the town it is 1,692 builds, 28 s: the first flight makes it, the others of
    // the test adopt it (`a_recalled_cut_settles_with_no_builds_to_the_same_list`). What the flight
    // learns after the load is not kept, so every flight meets what it would meet cold.
    let settled = format!("{:?}{:?}", spec.world, first);
    let kept = settled_memories().lock().unwrap().get(&settled).cloned();
    if let Some(memory) = &kept {
        streaming.recall_cut(memory);
        streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    }
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        // What a cut learnt changes what the camera wants: the engine's poll asks again.
        if streaming.take_cut_dirty() {
            streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
        }
    }
    if kept.is_none()
        && let Some(memory) = streaming.cut_memory()
    {
        settled_memories().lock().unwrap().insert(settled, memory);
    }
    let settle = settle_began.elapsed().as_secs_f64();
    let draw_began = std::time::Instant::now();
    draw(&first, streaming.frame(), streaming.cut_list(0), true);
    println!(
        "G1 phase: device and empty draw {setup:.1} s; settle {settle:.1} s ({} memory); first draw {:.1} s",
        if kept.is_some() { "adopted" } else { "made" },
        draw_began.elapsed().as_secs_f64()
    );
    // Where the frames' time goes, every 30 frames: the streaming (refresh, step) against the draw
    // and its read-back and hole count.
    let (mut stream_s, mut draw_s) = (0.0f64, 0.0f64);
    let ground = if fixes.cut() || is_cut_down(spec) { common::Ground::of(spec) } else { None };
    let mut flight = Flight::default();
    let mut rule = RuleCount::default();
    let mut previous = first.clone();
    let mut worst_rgba = Vec::new();
    for f in 1..=240 {
        let view = camera_at(&template, path, f as f64 * speed / 60.0, f as f64 / 60.0);
        let frame_began = std::time::Instant::now();
        // As the engine does: a refresh a view command, so a pan then an orbit.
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
        stream_s += frame_began.elapsed().as_secs_f64();
        let drawn = std::time::Instant::now();
        let rgba = draw(&view, streaming.frame(), streaming.cut_list(0), false);
        draw_s += drawn.elapsed().as_secs_f64();
        let mut mask = holes(&rgba, size, sky);
        if let Some(ground) = ground {
            // A cut-down world ends at its edge: only background whose ray meets the ground inside
            // it is a hole (`common`).
            let (skyward, past) = common::dropped_by(&mask, &view, size, &ground);
            rule.raw += mask.iter().filter(|h| **h).count();
            rule.skyward += skyward;
            rule.past_edge += past;
            // The rule's own check: the pixels it calls over the world are the world's, drawn.
            let over = common::over_the_world(&view, size, &ground);
            rule.over += over.iter().filter(|o| **o).count();
            rule.over_background +=
                over.iter().zip(rgba.chunks(4)).filter(|(o, p)| **o && p[..3] == sky).count();
            // A hole is background over the world, enclosed in the picture or not: a missing
            // brick open to the picture's edge is as much a hole (the enclosure test alone could
            // not see it).
            mask = over.iter().zip(rgba.chunks(4)).map(|(o, p)| *o && p[..3] == sky).collect();
        }
        let n = mask.iter().filter(|h| **h).count();
        let open = rgba.chunks(4).filter(|p| p[..3] == sky).count();
        if n > 0 && flight.frames_with < 3 {
            // The first three frames with a hole are described (each costs four redraws).
            describe_holes(&renderer, gpu, &target, &bare, &view, &streaming, &mask, &rgba, size, sky, f);
        }
        let any = open > 0 && std::env::var("CAV_HOLES_SHOTS").is_ok_and(|v| v == "any");
        if let Some(prefix) = png.and_then(|p| p.strip_suffix(".png"))
            && (any || shots().contains(&f))
        {
            // The frame with its hole pixels in magenta and any other background pixel in cyan,
            // for the record (`CAV_HOLES_SHOTS`).
            let mut marked = rgba.clone();
            for (pixel, hole) in marked.chunks_mut(4).zip(&mask) {
                if *hole {
                    pixel.copy_from_slice(&[255, 0, 255, 255]);
                } else if pixel[..3] == sky {
                    pixel.copy_from_slice(&[0, 255, 255, 255]);
                }
            }
            let shot = format!("{prefix}-f{f:03}-{n}holes.png");
            std::fs::write(shot, cav_render::encode_png(&marked, size).unwrap()).unwrap();
        }
        let asked = {
            std::env::var("CAV_HOLES_AT").ok().and_then(|v| {
                // `CAV_HOLES_AT=151:385,26;469,82`: a frame and pixels to report on whether or
                // not they are holes in this run (the threads' timing differs from run to run).
                let (frame, pixels) = v.split_once(':')?;
                let pixels: Vec<(u32, u32)> = pixels
                    .split(';')
                    .filter_map(|p| {
                        let (x, y) = p.split_once(',')?;
                        Some((x.parse().ok()?, y.parse().ok()?))
                    })
                    .collect();
                (frame.parse::<usize>().ok()? == f).then_some(pixels)
            })
        };
        if n > 0 || asked.is_some() {
            // Where the hole pixels sit, for a rerun on another GPU: the frame drawn again with the
            // level overlay, and for each of the first few hole pixels the level colours of itself
            // and its four neighbours (two levels alternating means the seams' band; one level, a
            // crack in a brick's own mesh).
            let mut tinted = view.clone();
            tinted.overlay.bands = true;
            let levels = draw(&tinted, streaming.frame(), streaming.cut_list(0), false);
            let colour = |x: usize, y: usize| {
                let i = (y * size[0] as usize + x) * 4;
                [levels[i], levels[i + 1], levels[i + 2]]
            };
            for i in (0..mask.len()).filter(|i| mask[*i]).take(8) {
                let (x, y) = (i % size[0] as usize, i / size[0] as usize);
                let around = [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)];
                let around: Vec<[u8; 3]> = around
                    .iter()
                    .filter(|(a, b)| *a < size[0] as usize && *b < size[1] as usize)
                    .map(|&(a, b)| colour(a, b))
                    .collect();
                println!(
                    "HOLE frame {f} ({x},{y}) level colours: itself {:?}, left/right/up/down {around:?}",
                    colour(x, y)
                );
            }
            // A map of the first hole's surroundings (`.` background, `X` a hole, a letter for each
            // distinct level colour in order of first sight), up to 31 across and 15 down.
            if let Some(first) = mask.iter().position(|h| *h) {
                let (cx, cy) = (first % size[0] as usize, first / size[0] as usize);
                let mut letters: Vec<[u8; 3]> = Vec::new();
                println!("HOLE frame {f} map around ({cx},{cy}), columns from {}:", cx.saturating_sub(15));
                for y in cy.saturating_sub(7)..(cy + 8).min(size[1] as usize) {
                    let mut row = String::new();
                    for x in cx.saturating_sub(15)..(cx + 16).min(size[0] as usize) {
                        let c = colour(x, y);
                        row.push(if mask[y * size[0] as usize + x] {
                            'X'
                        } else if c == sky {
                            '.'
                        } else {
                            let at = letters.iter().position(|l| *l == c).unwrap_or_else(|| {
                                letters.push(c);
                                letters.len() - 1
                            });
                            char::from(b'a' + at.min(25) as u8)
                        });
                    }
                    println!("HOLE   {row}");
                }
                println!("HOLE   letters {letters:?}");
            }
            // Which pass wrote each pixel around the first hole, for a rerun on another GPU: the
            // frame drawn again with `tint_by_region = 5`, each pixel's red, green and blue then
            // the digits (pass, level, whole) of the fragment that wrote it. Pass 0 is the opaque
            // and stand-in pipelines, 1 the band's ready pass, 2 the band's own pass.
            if let Some(first) = mask.iter().position(|h| *h) {
                renderer.world_parts().1.lock().unwrap().tint_by_region = 5;
                let passes = draw(&view, streaming.frame(), streaming.cut_list(0), false);
                renderer.world_parts().1.lock().unwrap().tint_by_region = 0;
                let digits = |x: usize, y: usize| {
                    let i = (y * size[0] as usize + x) * 4;
                    [0, 1, 2].map(|k| (f32::from(passes[i + k]) * 7.0 / 255.0).round() as u8)
                };
                let (cx, cy) = (first % size[0] as usize, first / size[0] as usize);
                let mut codes: Vec<[u8; 3]> = Vec::new();
                println!("HOLE frame {f} pass map around ({cx},{cy}) (a letter per (pass, level, whole)):");
                for y in cy.saturating_sub(7)..(cy + 8).min(size[1] as usize) {
                    let mut row = String::new();
                    for x in cx.saturating_sub(15)..(cx + 16).min(size[0] as usize) {
                        let i = (y * size[0] as usize + x) * 4;
                        row.push(if mask[y * size[0] as usize + x] {
                            'X'
                        } else if passes[i..i + 3] == sky {
                            '.'
                        } else {
                            let d = digits(x, y);
                            let at = codes.iter().position(|l| *l == d).unwrap_or_else(|| {
                                codes.push(d);
                                codes.len() - 1
                            });
                            char::from(b'a' + at.min(25) as u8)
                        });
                    }
                    println!("HOLE   {row}");
                }
                println!("HOLE   letters (pass, level, whole): {codes:?}");
                for i in (0..mask.len()).filter(|i| mask[*i]).take(8) {
                    let (x, y) = (i % size[0] as usize, i / size[0] as usize);
                    let near: Vec<[u8; 3]> =
                        [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)]
                            .iter()
                            .filter(|(a, b)| *a < size[0] as usize && *b < size[1] as usize)
                            .map(|&(a, b)| digits(a, b))
                            .collect();
                    println!(
                        "HOLE frame {f} ({x},{y}) written by (pass, level, whole), left/right/up/down: {near:?}"
                    );
                }
            }
            // Which brick (and octant) draws the pixels around each hole, for a rerun on another
            // GPU: the frame drawn once more with `tint_by_region = 6` (a fragment as its slot index
            // and octant, `slot_notes` naming the slots), and for each brick its mask and the drawn
            // coarse items beneath it. A hole pixel written by no brick shows as the sky colour.
            if flight.frames_with == 0 && mask.iter().any(|h| *h) {
                renderer.world_parts().1.lock().unwrap().tint_by_region = 6;
                let bytes = draw(&view, streaming.frame(), streaming.cut_list(0), false);
                let (notes, drawn) = {
                    let mut w = renderer.world_parts().1.lock().unwrap();
                    w.tint_by_region = 0;
                    (w.slot_notes.clone(), w.drawn.clone())
                };
                let width = size[0] as usize;
                let mut named: Vec<u32> = Vec::new();
                for i in (0..mask.len()).filter(|i| mask[*i]).take(8) {
                    let (x, y) = (i % width, i / width);
                    for (label, (a, b)) in [
                        ("left", (x.wrapping_sub(1), y)),
                        ("right", (x + 1, y)),
                        ("up", (x, y.wrapping_sub(1))),
                        ("down", (x, y + 1)),
                    ] {
                        if a >= width || b >= size[1] as usize || mask[b * width + a] {
                            continue;
                        }
                        let at = (b * width + a) * 4;
                        let slot = u32::from(bytes[at]) | (u32::from(bytes[at + 1]) << 8);
                        let octant = bytes[at + 2] & 7;
                        let held = bytes[at + 2] >> 3 & 1;
                        let what = notes.iter().find(|n| n.0 == slot);
                        println!(
                            "HOLE frame {f} ({x},{y}) {label} ({a},{b}): slot {slot} octant {octant} (mask has it: {held}) brick {what:?}"
                        );
                        if what.is_some() && !named.contains(&slot) {
                            named.push(slot);
                        }
                    }
                }
                for slot in named {
                    let Some(&(_, level, key, octants, whole)) = notes.iter().find(|n| n.0 == slot) else {
                        continue;
                    };
                    let beneath: Vec<_> = drawn
                        .iter()
                        .filter(|(l, k)| {
                            *l < level && cav_sim::world::clipmap::ancestor(*l, *k, level) == key
                        })
                        .collect();
                    println!(
                        "HOLE frame {f} slot {slot}: level {level} key {key:?} whole {whole} octant mask {octants:08b}; drawn coarse items beneath it: {beneath:?}"
                    );
                }
            }
            // Which fragment fills each hole pixel when the band is drawn in one pass, and when
            // its own pass is let over the sky mask: the pass map (`tint_by_region = 5`) at the
            // hole pixels of the first draw. That fragment is what the split pass loses.
            if flight.frames_with == 0 && mask.iter().any(|h| *h) {
                for (label, set) in [
                    (
                        "in one pass",
                        &(|w: &mut cav_render::world::WorldGpu, on: bool| w.band_in_one_pass = on)
                            as &dyn Fn(&mut cav_render::world::WorldGpu, bool),
                    ),
                    ("over the sky mask", &|w, on| w.band_pass_over_the_sky = on),
                ] {
                    {
                        let mut w = renderer.world_parts().1.lock().unwrap();
                        set(&mut w, true);
                        w.tint_by_region = 5;
                    }
                    let passes = draw(&view, streaming.frame(), streaming.cut_list(0), false);
                    {
                        let mut w = renderer.world_parts().1.lock().unwrap();
                        set(&mut w, false);
                        w.tint_by_region = 0;
                    }
                    for i in (0..mask.len()).filter(|i| mask[*i]).take(8) {
                        let at = i * 4;
                        let d = [0, 1, 2].map(|k| (f32::from(passes[at + k]) * 7.0 / 255.0).round() as u8);
                        let sky_here = passes[at..at + 3] == sky;
                        println!(
                            "HOLE frame {f} ({},{}) with the band {label}: (pass, level, whole) {d:?}{}",
                            i % size[0] as usize,
                            i / size[0] as usize,
                            if sky_here { " (still background)" } else { "" }
                        );
                    }
                }
            }
            // Which bricks cover each hole pixel in world space, and which are in the draw lists:
            // the frame's draw lists dumped (`WorldGpu::dump_frame`), each hole pixel's ray tested
            // against every box. With `CAV_HOLES_DUMP=<path>` the dump goes to a file too (the hole
            // pixels, the picture's size, the matrix and the items), for `analyse_a_frame_dump`.
            if (flight.frames_with == 0 && mask.iter().any(|h| *h)) || asked.is_some() {
                renderer.world_parts().1.lock().unwrap().dump_frame = true;
                draw(&view, streaming.frame(), streaming.cut_list(0), false);
                let dump = {
                    let mut w = renderer.world_parts().1.lock().unwrap();
                    w.dump_frame = false;
                    w.frame_dump.take()
                };
                if let Some(dump) = dump {
                    let width = size[0] as usize;
                    let pixels: Vec<(u32, u32)> = asked.clone().unwrap_or_else(|| {
                        (0..mask.len())
                            .filter(|i| mask[*i])
                            .take(8)
                            .map(|i| ((i % width) as u32, (i / width) as u32))
                            .collect()
                    });
                    for line in cover_report(&dump, size, &pixels) {
                        println!("HOLE frame {f} {line}");
                    }
                    if let Ok(path) = std::env::var("CAV_HOLES_DUMP") {
                        let mut text = format!("S {} {}\n", size[0], size[1]);
                        for (x, y) in &pixels {
                            text += &format!("H {x} {y}\n");
                        }
                        text += &dump.to_text();
                        std::fs::write(&path, text).unwrap();
                        println!("HOLE frame {f} draw lists written to {path}");
                    }
                }
            }
            // Which draw-time knob closes the first frame's holes, for a rerun on another GPU: the
            // same view drawn again with one knob flipped at a time (a knob that empties the
            // frame's holes names the pass at fault; none does means a crack in the quads' own
            // coverage). The drawn levels are listed too.
            if flight.frames_with == 0 {
                let mut levels_drawn = [0usize; 16];
                for (level, _) in &renderer.world_parts().1.lock().unwrap().drawn {
                    levels_drawn[usize::from(*level).min(15)] += 1;
                }
                println!("HOLE frame {f} chunks drawn by level: {levels_drawn:?}");
                let count = |label: &str, set: &dyn Fn(&mut cav_render::world::WorldGpu, bool)| {
                    set(&mut renderer.world_parts().1.lock().unwrap(), true);
                    let again = draw(&view, streaming.frame(), streaming.cut_list(0), false);
                    set(&mut renderer.world_parts().1.lock().unwrap(), false);
                    let holes = holes(&again, size, sky).iter().filter(|h| **h).count();
                    println!("HOLE frame {f} redrawn with {label}: {holes} hole pixels (first draw {n})");
                };
                count("nothing changed", &|_, _| {});
                count("the band's second pass skipped", &|w, on| w.band_pass_skipped = on);
                count("the band in one pass", &|w, on| w.band_in_one_pass = on);
                count("the band's pass over the sky mask", &|w, on| w.band_pass_over_the_sky = on);
                count("stand-ins hidden", &|w, on| w.stand_ins_hidden = on);
                count("buried faces drawn", &|w, on| w.buried_faces_drawn = on);
                count("the octant gate off", &|w, on| w.dither_without_finer_octant = on);
                count("the thin faces unwidened", &|w, on| w.thin_faces_unwidened = on);
                count("no band skip", &|w, on| {
                    w.band_skip = if on {
                        cav_render::world::BandSkip::Never
                    } else {
                        cav_render::world::BandSkip::AsBuilt
                    };
                });
            }
        }
        flight.frames += 1;
        if f % 30 == 0 {
            println!(
                "G1 phase: frame {f}: streaming {stream_s:.1} s, draw and read-back {draw_s:.1} s so far; since start {:.1} s",
                began.elapsed().as_secs_f64()
            );
        }
        if renderer.world_counts().1.iter().any(|n| n.starts_with("far field cut")) {
            flight.cut_holes += n;
        }
        flight.background += open;
        flight.holes += n;
        flight.frames_with += usize::from(n > 0);
        if n > flight.worst {
            flight.worst = n;
            flight.worst_frame = f;
            worst_rgba = rgba;
        }
    }
    if let (Some(path), false) = (png, worst_rgba.is_empty()) {
        std::fs::write(path, cav_render::encode_png(&worst_rgba, size).unwrap()).unwrap();
    }
    if let Some(ground) = ground {
        println!("G1 hole rule over {ground:?}: {rule:?}");
    }
    flight
}

/// What the cut-down worlds' hole rule did over a flight (`common`): the hole pixels the detector
/// found, those dropped because a corner ray does not go down to the ground plane and because the
/// rays go down but not all inside the rectangle, and the pixels it called over the world with how
/// many of them were background (the rule is sound where that is a small part of them).
#[derive(Debug, Default)]
struct RuleCount {
    raw: usize,
    skyward: usize,
    past_edge: usize,
    over: usize,
    over_background: usize,
}

/// What is round each hole pixel of a frame, printed (the PC's frame-130 hole, TASK-S25-63): the
/// hole's position, the colours of the 5 x 5 pixels about it (`.` the background), and the drawn item
/// (level, key, stand-in) of each of its eight neighbours, found by drawing the same view again with
/// every item flat in a colour that numbers it (`tint_by_item`, the four codings of
/// `stand_in_overlap`). The draw is made again with the streaming as it is, no mesh made.
#[allow(clippy::too_many_arguments)]
fn describe_holes(
    renderer: &Renderer,
    gpu: &Gpu,
    target: &PaneTarget,
    bare: &SceneSpec,
    view: &ViewSpec,
    streaming: &Streaming,
    mask: &[bool],
    rgba: &[u8],
    size: [u32; 2],
    sky: [u8; 3],
    frame: usize,
) {
    use cav_render::world::colour_tag;
    let [w, h] = size.map(|v| v as usize);
    let lod = streaming
        .cut_list(0)
        .map(|list| cav_sim::world::lod_view::LodFrame { cut: Some(list.to_vec()), ..Default::default() });
    let (before_meshes, before_held) = {
        let world = renderer.world_parts().1.lock().unwrap();
        (world.meshes_a_frame, world.retired_held)
    };
    let mut pictures = Vec::new();
    let mut items = Vec::new();
    for coding in 1..=4u32 {
        {
            let mut world = renderer.world_parts().1.lock().unwrap();
            world.meshes_a_frame = Some(0);
            world.retired_held = true;
            world.tint_by_region = coding;
            world.tint_by_item = true;
        }
        let frame_to_draw = cav_render::Frame {
            scene: bare,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: streaming.frame(),
            lod: lod.as_ref(),
        };
        renderer.draw(gpu, target, frame_to_draw).unwrap();
        pictures.push(gpu.read_rgba8(target.texture()).unwrap());
        items = renderer.world_parts().1.lock().unwrap().items.clone();
    }
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        // As the flight had them (an off-frame flight has no limit on the meshes a frame).
        world.meshes_a_frame = before_meshes;
        world.retired_held = before_held;
        world.tint_by_region = 0;
        world.tint_by_item = false;
    }
    let item_at = |x: usize, y: usize| -> Option<(u8, cav_core::voxel::world::ChunkKey, bool)> {
        let at = (y * w + x) * 4;
        let rgb = |k: usize| [pictures[k][at], pictures[k][at + 1], pictures[k][at + 2]];
        let nine = |a: usize, b: usize| {
            let one = colour_tag(rgb(a), a as u32 + 1)?;
            (colour_tag(rgb(b), b as u32 + 1)? == one).then_some(one)
        };
        let index = (nine(0, 1)? | (nine(2, 3)? << 9)) as usize;
        items.get(index).copied()
    };
    for (i, _) in mask.iter().enumerate().filter(|(_, hole)| **hole) {
        let (x, y) = (i % w, i / w);
        println!("G1 hole: frame {frame} at pixel ({x}, {y}) of {w} x {h}; the view {view:?}");
        for dy in -2i64..=2 {
            let row: String = (-2i64..=2)
                .map(|dx| {
                    let (px, py) = (x as i64 + dx, y as i64 + dy);
                    if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                        return "  ----  ".to_string();
                    }
                    let at = (py as usize * w + px as usize) * 4;
                    if rgba[at..at + 3] == sky {
                        "   .    ".to_string()
                    } else {
                        format!(" {:02x}{:02x}{:02x} ", rgba[at], rgba[at + 1], rgba[at + 2])
                    }
                })
                .collect();
            println!("G1 hole:   {row}");
        }
        for (dx, dy) in [(-1i64, -1i64), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
            let (px, py) = (x as i64 + dx, y as i64 + dy);
            if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                continue;
            }
            let what = match item_at(px as usize, py as usize) {
                Some((level, key, stand_in)) => {
                    format!("level {level} {key:?}{}", if stand_in { " (stand-in)" } else { "" })
                }
                None if rgba[(py as usize * w + px as usize) * 4..][..3] == sky => "background".to_string(),
                None => "not decoded".to_string(),
            };
            println!("G1 hole:   neighbour ({dx:+}, {dy:+}): {what}");
        }
    }
}

/// The frames of every flight to keep as pictures, with their holes marked: `CAV_HOLES_SHOTS`, a
/// comma-separated list of frame numbers (none when unset); `any` keeps every frame with a
/// background pixel.
fn shots() -> Vec<usize> {
    std::env::var("CAV_HOLES_SHOTS")
        .map(|v| v.split(',').filter_map(|f| f.trim().parse().ok()).collect())
        .unwrap_or_default()
}

/// Where a flight's worst frame is written, when `CAV_HOLES_OUT` names a folder (the demo's
/// pictures); none otherwise.
fn picture(name: &str) -> Option<String> {
    std::env::var("CAV_HOLES_OUT").ok().map(|dir| format!("{dir}/{name}.png"))
}

/// G1 over one world at one rate of building: the given `paths` at 10, 40 and 160 m/s, zero hole
/// pixels in every frame. The native `town` and `stress-1e10` runs are split by path (`low`,
/// `high`, `spin`) so that each stays well inside its five-minute watchdog under CPU load
/// (TASK-S25-34: the nine flights together took 282 s over the terrain and 225 s over town).
fn no_holes(scene: &str, builds: usize, paths: &[(&str, Path)]) {
    no_holes_with(scene, builds, paths, Fixes::All);
}

/// Whether `spec` is a [`cut_scene`]'s world (`cav_sim::dev::cut_down` names it `<scene>-<half>m`): its
/// edge is in view in some flights, so its holes are judged by the ray rule whichever fixes it flies.
fn is_cut_down(spec: &SceneSpec) -> bool {
    spec.name
        .rsplit_once('-')
        .is_some_and(|(_, half)| half.strip_suffix('m').is_some_and(|n| n.parse::<f64>().is_ok()))
}

/// The world a cut flight flies over: `town` cut to 50 m either side of the origin and `stress-1e10`
/// (a kilometre at 5 cm) to 30 m ([`cav_sim::dev::cut_down`]). A settled cut builds a coarse brick
/// from every chunk under it, so what a flight costs before its first frame is the area: measured in
/// the dev profile here, `town` whole 61 s (83 s on the build PC), cut to 50 m 11 s; `stress-1e10`
/// cut to 50 m 67 s, to 100 m 229 s and whole more than 11 minutes, which is why its flights timed
/// out at 300 s (TASK-S25-63). The pitch, the materials and the hills are the scene's own; the
/// hole rule judges only background over the world (`common`), so a smaller world's open edge counts for
/// nothing. The clipmap's flights keep the whole scenes.
fn cut_scene(name: &str) -> SceneSpec {
    let whole = cav_sim::load(name).expect("a dev scene");
    let half = if name == "town" { 50.0 } else { 30.0 };
    cav_sim::dev::cut_down(&whole, half)
}

/// [`no_holes`] with the application's wants named: the clipmap's ([`Fixes::All`]) or the cut's
/// ([`Fixes::Cut`], TASK-S25-63).
fn no_holes_with(scene: &str, builds: usize, paths: &[(&str, Path)], fixes: Fixes) {
    let spec = if fixes.cut() { cut_scene(scene) } else { cav_sim::load(scene).expect("a dev scene") };
    let mut found = Vec::new();
    for &(name, path) in paths {
        for speed in [10.0, 40.0, 160.0] {
            let started = std::time::Instant::now();
            let label = format!("{scene}-{name}-{speed}-{builds}{}", if fixes.cut() { "-cut" } else { "" });
            let flight = fly(&spec, path, speed, builds, fixes, picture(&label).as_deref());
            println!("G1 {label}: {flight:?} in {:.1} s", started.elapsed().as_secs_f64());
            assert_eq!(flight.frames, 240);
            assert_eq!(flight.cut_holes, 0, "WL-M2 retired MAX_BRICK_OVERDRAW: {label} had cut_holes");
            if flight.holes > 0 {
                found.push((label, flight));
            }
        }
    }
    assert!(found.is_empty(), "holes in the world while flying: {found:?}");
}

const ALL_PATHS: [(&str, Path); 3] = [("low", LOW), ("high", HIGH), ("spin", SPIN)];

// The same flights with the cut as the application's wants (TASK-S25-63): G1 for what the
// application draws. Not run where they were written (no GPU): the owner's PC runs them.

#[test]
fn gpu_no_holes_while_flying_the_cut_over_town_low() {
    no_holes_with("town", NATIVE, &[("low", LOW)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_over_town_high() {
    no_holes_with("town", NATIVE, &[("high", HIGH)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_over_town_spin() {
    no_holes_with("town", NATIVE, &[("spin", SPIN)], Fixes::Cut);
}

// At a page's rate the three paths are three tests, each settling its own first view once and
// flying it at the three speeds: nine flights in one test were three settles and nine flights, past
// the watchdog on the build PC (TASK-S25-63).

#[test]
fn gpu_no_holes_while_flying_the_cut_over_town_at_a_page_s_rate_low() {
    no_holes_with("town", PAGE, &[("low", LOW)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_over_town_at_a_page_s_rate_high() {
    no_holes_with("town", PAGE, &[("high", HIGH)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_over_town_at_a_page_s_rate_spin() {
    no_holes_with("town", PAGE, &[("spin", SPIN)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_over_a_terrain_low() {
    no_holes_with("stress-1e10", NATIVE, &[("low", LOW)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_over_a_terrain_spin() {
    no_holes_with("stress-1e10", NATIVE, &[("spin", SPIN)], Fixes::Cut);
}

#[test]
fn gpu_no_holes_while_flying_the_cut_control() {
    // The cut's handover is the stand-ins (until TASK-S25-60): without them a flight at a page's
    // rate has holes in some frame, as the clipmap's controls do. If this finds none, the tests
    // above could not fail.
    // The flights the clipmap's controls find holes in, over the cut-down worlds the cut flights fly,
    // the fastest terrain flight first (it is the likeliest and the cheapest to settle).
    let town = cut_scene("town");
    let terrain = cut_scene("stress-1e10");
    // At a page's rate the small worlds' cut is rebuilt in time and the control finds nothing (the
    // build PC's run: no background pixel at all), so the flights go from the most starved: no build
    // at all after the first view (the stand-ins are then all that covers what the camera comes to
    // want), then one a frame, then a page's rate.
    let flights = [
        (&terrain, "terrain", LOW, 160.0, 0),
        (&town, "town", HIGH, 160.0, 0),
        (&terrain, "terrain", LOW, 160.0, 1),
        (&terrain, "terrain", LOW, 160.0, PAGE),
        (&town, "town", HIGH, 160.0, PAGE),
        (&terrain, "terrain", SPIN, 10.0, PAGE),
    ];
    let mut tried = Vec::new();
    let found = flights.iter().find(|(spec, name, path, speed, builds)| {
        let label = format!("{name}-control-cut-without-stand-ins-{builds}");
        let flight = fly(spec, *path, *speed, *builds, Fixes::CutWithoutStandIns, picture(&label).as_deref());
        println!("G1 control CutWithoutStandIns {name} {speed} m/s, {builds} builds a frame: {flight:?}");
        tried.push(flight.frames_with);
        flight.frames_with > 0
    });
    let Some((spec, name, path, speed, builds)) = found else {
        panic!("the cut without stand-ins finds no hole in any flight: frames with holes {tried:?}");
    };
    // The property the control guards: on the very flight where taking the stand-ins out leaves
    // holes, the cut with them has none.
    let with_stand_ins = fly(spec, *path, *speed, *builds, Fixes::Cut, None);
    println!(
        "G1 control arm: {name} {speed} m/s, {builds} builds a frame, with stand-ins: {with_stand_ins:?}"
    );
    assert_eq!(
        with_stand_ins.holes, 0,
        "the stand-ins leave a hole where the control's flight found them: {with_stand_ins:?}"
    );
}

#[test]
fn gpu_no_holes_while_flying_over_town_low() {
    no_holes("town", NATIVE, &[("low", LOW)]);
}

#[test]
fn gpu_no_holes_while_flying_over_town_high() {
    no_holes("town", NATIVE, &[("high", HIGH)]);
}

#[test]
fn gpu_no_holes_while_flying_over_town_spin() {
    no_holes("town", NATIVE, &[("spin", SPIN)]);
}

#[test]
fn gpu_no_holes_while_flying_over_town_at_a_page_s_rate() {
    no_holes("town", PAGE, &ALL_PATHS);
}

#[test]
fn gpu_no_holes_while_flying_over_a_terrain_low() {
    no_holes("stress-1e10", NATIVE, &[("low", LOW)]);
}

#[test]
fn gpu_no_holes_while_flying_over_a_terrain_high() {
    no_holes("stress-1e10", NATIVE, &[("high", HIGH)]);
}

#[test]
fn gpu_no_holes_while_flying_over_a_terrain_spin() {
    no_holes("stress-1e10", NATIVE, &[("spin", SPIN)]);
}

#[test]
fn gpu_no_holes_while_flying_over_a_terrain_at_a_page_s_rate() {
    no_holes("stress-1e10", PAGE, &ALL_PATHS);
}

/// G1 as the native application runs (the S25 interim review's I1) over one world: the three
/// paths at 10, 40 and 160 m/s, chunks and meshes made on threads, zero hole pixels over every
/// flight.
fn no_holes_off_the_frame(scene: &str) {
    let spec = cav_sim::load(scene).expect("a dev scene");
    let mut found = Vec::new();
    for (name, path) in [("low", LOW), ("high", HIGH), ("spin", SPIN)] {
        for speed in [10.0, 40.0, 160.0] {
            let label = format!("{scene}-{name}-{speed}-off-frame");
            let flight = fly(&spec, path, speed, OFF_FRAME, Fixes::All, picture(&label).as_deref());
            println!("G1 {label}: {flight:?}");
            assert_eq!(flight.cut_holes, 0, "WL-M2 retired MAX_BRICK_OVERDRAW: {label} had cut_holes");
            if flight.holes > 0 {
                found.push((label, flight));
            }
        }
    }
    assert!(found.is_empty(), "holes in the world while flying off the frame: {found:?}");
}

#[test]
fn gpu_no_holes_while_flying_off_the_frame_over_town() {
    no_holes_off_the_frame("town");
}

#[test]
fn gpu_no_holes_while_flying_off_the_frame_over_a_terrain() {
    no_holes_off_the_frame("stress-1e10");
}

#[test]
fn gpu_no_holes_while_flying_off_the_frame_control() {
    // The off-the-frame flights can see a hole outside the far field's cut frames: a fix taken
    // out (the stand-ins dithered) finds them there. I1's own control is the streaming's
    // `a_stand_in_stays_while_its_region_is_made_off_the_frame`: flown, the old rule's holes are
    // covered by the renderer's own copies in every flight tried (`docs/slices/S25.md` §7.9).
    // Over the cut-down worlds (a settled world's cost is its area, `cut_down`): the whole town's
    // settle alone was 83 s on the build PC, and the terrain's far longer.
    let town = cut_scene("town");
    let flight = fly(
        &town,
        HIGH,
        40.0,
        OFF_FRAME,
        Fixes::StandInsDithered,
        picture("town-control-off-frame").as_deref(),
    );
    println!("G1 control off the frame: {flight:?}");
    assert!(flight.holes > flight.cut_holes, "the stand-ins dithered off the frame: {flight:?}");
    // Flown for the record with the old rule (a stand-in let go when handed out).
    let terrain = cut_scene("stress-1e10");
    let flight = fly(&terrain, HIGH, 160.0, OFF_FRAME, Fixes::StandInsGoWhenHandedOut, None);
    println!("G1 the old rule off the frame {HIGH:?} 160: {flight:?}");
}

#[test]
fn gpu_no_holes_while_flying_controls() {
    // Each of TASK-S25-17's fixes taken out in turn finds holes in some frame of some flight at
    // a page's rate (where a region waits for its level longest): the flights tried in turn
    // until one has a hole.
    let town = cav_sim::load("town").expect("town");
    let terrain = cav_sim::load("stress-1e10").expect("stress-1e10");
    let flights =
        [(&town, "town", HIGH, 40.0), (&terrain, "terrain", SPIN, 10.0), (&terrain, "terrain", LOW, 160.0)];
    for fixes in [Fixes::NoStreamingStandIns, Fixes::NoResidentStandIns, Fixes::StandInsDithered] {
        let mut tried = Vec::new();
        let found = flights.iter().any(|(spec, name, path, speed)| {
            let label = format!("{name}-control-{fixes:?}");
            let flight = fly(spec, *path, *speed, PAGE, fixes, picture(&label).as_deref());
            println!("G1 control {fixes:?} {name} {path:?} {speed} m/s: {flight:?}");
            tried.push(flight.frames_with);
            flight.frames_with > 0
        });
        assert!(found, "{fixes:?} finds no hole in any flight: frames with holes {tried:?}");
    }
}

#[test]
#[ignore = "pictures for the record: CAV_HOLES_OUT and CAV_HOLES_SHOTS"]
fn pictures_of_the_flights() {
    // The same frames of the same flights, before TASK-S25-17 (this file on its parent commit,
    // without the fixes' flags) and after: town at speed and at a page's rate, and the terrain.
    let town = cav_sim::load("town").expect("town");
    let terrain = cav_sim::load("stress-1e10").expect("stress-1e10");
    for (spec, name, path, speed) in [
        (&town, "town-high", HIGH, 160.0),
        (&town, "town-low", LOW, 40.0),
        (&terrain, "terrain-spin", SPIN, 10.0),
        (&terrain, "terrain-low", LOW, 160.0),
        (&terrain, "terrain-high", HIGH, 160.0),
    ] {
        let label = format!("{name}-{speed}-page");
        let flight = fly(spec, path, speed, PAGE, Fixes::All, picture(&label).as_deref());
        println!("pictures {label}: {flight:?}");
    }
}

/// G1 at speed and climbing (TASK-S25-19, the owner's report of 1 Dec 2026): over one world at
/// one rate of building, the circles at 1,000 and 3,000 m/s, and the dive (straight down and up
/// between 15 and 600 m) and the dive with a turn at 160, 1,000 and 3,000 m/s: zero hole pixels
/// outside the frames whose far field met its budget (said, counted apart and recorded). Each
/// world and rate is two tests, [`CIRCLES`] and [`DIVES`], so that each stays well within its
/// five-minute watchdog on a loaded PC (TASK-S25-30: the twelve flights over the terrain at a
/// page's rate took 214 s alone in the tier's debug build and passed 300 s under load).
fn no_holes_fast(scene: &str, builds: usize, flights: &[(&str, Path, f64)]) {
    let spec = cav_sim::load(scene).expect("a dev scene");
    let mut found = Vec::new();
    for &(name, path, speed) in flights {
        let rate = if builds == PAGE { "page" } else { "off-frame" };
        let label = format!("{scene}-{name}-{speed}-{rate}");
        let flight = fly(&spec, path, speed, builds, Fixes::All, picture(&label).as_deref());
        println!("G1 {label}: {flight:?}");
        assert_eq!(flight.cut_holes, 0, "WL-M2 retired MAX_BRICK_OVERDRAW: {label} had cut_holes");
        if flight.holes > 0 {
            found.push((label, flight));
        }
    }
    assert!(found.is_empty(), "holes in the world at speed: {found:?}");
}

/// The circles of [`no_holes_fast`]: low, high and spinning, at 1,000 and 3,000 m/s.
const CIRCLES: [(&str, Path, f64); 6] = [
    ("low", LOW, 1000.0),
    ("low", LOW, 3000.0),
    ("high", HIGH, 1000.0),
    ("high", HIGH, 3000.0),
    ("spin", SPIN, 1000.0),
    ("spin", SPIN, 3000.0),
];

/// The dives of [`no_holes_fast`]: straight and with a turn, at 160, 1,000 and 3,000 m/s.
const DIVES: [(&str, Path, f64); 6] = [
    ("dive", DIVE, 160.0),
    ("dive", DIVE, 1000.0),
    ("dive", DIVE, 3000.0),
    ("dive-turn", DIVE_TURN, 160.0),
    ("dive-turn", DIVE_TURN, 1000.0),
    ("dive-turn", DIVE_TURN, 3000.0),
];

#[test]
fn gpu_no_holes_flying_fast_over_town_off_the_frame() {
    no_holes_fast("town", OFF_FRAME, &CIRCLES);
}

#[test]
fn gpu_no_holes_flying_fast_over_town_off_the_frame_diving() {
    no_holes_fast("town", OFF_FRAME, &DIVES);
}

#[test]
fn gpu_no_holes_flying_fast_over_town_at_a_page_s_rate() {
    no_holes_fast("town", PAGE, &CIRCLES);
}

#[test]
fn gpu_no_holes_flying_fast_over_town_at_a_page_s_rate_diving() {
    no_holes_fast("town", PAGE, &DIVES);
}

#[test]
fn gpu_no_holes_flying_fast_over_a_terrain_off_the_frame() {
    no_holes_fast("stress-1e10", OFF_FRAME, &CIRCLES);
}

#[test]
fn gpu_no_holes_flying_fast_over_a_terrain_off_the_frame_diving() {
    no_holes_fast("stress-1e10", OFF_FRAME, &DIVES);
}

#[test]
fn gpu_no_holes_flying_fast_over_a_terrain_at_a_page_s_rate() {
    no_holes_fast("stress-1e10", PAGE, &CIRCLES);
}

#[test]
fn gpu_no_holes_flying_fast_over_a_terrain_at_a_page_s_rate_diving() {
    no_holes_fast("stress-1e10", PAGE, &DIVES);
}

#[test]
fn gpu_no_holes_flying_fast_control() {
    // TASK-S25-19's fix taken out: a brick in the seams' band dithered where nothing finer is
    // drawn under it leaves holes on a dive.
    let town = cav_sim::load("town").expect("town");
    let flight = fly(
        &town,
        DIVE,
        160.0,
        PAGE,
        Fixes::BandDitheredWithoutFiner,
        picture("town-dive-control").as_deref(),
    );
    println!("G1 fast control: {flight:?}");
    assert!(flight.holes > flight.cut_holes, "the band dithered over nothing finds no hole: {flight:?}");
}

/// What [`band_over_nothing`] found over a flight: the pixels the band drew where nothing else is
/// drawn (sky without the band's pass, world with it), and the pixels its pass changed at all.
#[derive(Debug, Default)]
struct BandFlight {
    frames: usize,
    over_nothing: usize,
    worst: usize,
    worst_frame: usize,
    changed: usize,
}

/// Flies `path` at `speed` m/s over `scene` at a page's rate (the same on every run) and draws
/// each frame twice, the renderer's world set by `first` (meshing a page's worth) and then by
/// `second` (meshing nothing, so the two draw the same bricks); `compare` is given both frames'
/// RGBA bytes and the frame's number.
fn fly_drawing_twice(
    scene: &str,
    path: Path,
    speed: f64,
    first: impl Fn(&mut cav_render::world::WorldGpu),
    second: impl Fn(&mut cav_render::world::WorldGpu),
    mut compare: impl FnMut(&[u8], &[u8], usize, [u8; 3]),
) {
    let spec = cav_sim::load(scene).expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    let renderer = Renderer::new(gpu);
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    renderer.world_parts().1.lock().unwrap().meshes_a_frame = Some(PAGE_MESHES);
    let contents = [PaneContent::Scene];
    let draw = |view: &ViewSpec, world: Option<&cav_sim::world::clipmap::WorldFrame>, complete: bool| {
        let frame = cav_render::Frame {
            scene: &bare,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world,
            lod: None,
        };
        if complete {
            renderer.draw_complete(gpu, &target, frame).unwrap();
        } else {
            renderer.draw(gpu, &target, frame).unwrap();
        }
        gpu.read_rgba8(target.texture()).unwrap()
    };
    let set = |how: &dyn Fn(&mut cav_render::world::WorldGpu), meshes: usize| {
        let mut world = renderer.world_parts().1.lock().unwrap();
        how(&mut world);
        world.meshes_a_frame = Some(meshes);
    };
    let first_view = camera_at(&template, path, 0.0, 0.0);
    let empty = draw(&first_view, None, true);
    let sky = [empty[0], empty[1], empty[2]];
    streaming.refresh(&bare, std::slice::from_ref(&first_view), &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    draw(&first_view, streaming.frame(), true);
    let mut previous = first_view.clone();
    for f in 1..=240 {
        let view = camera_at(&template, path, f as f64 * speed / 60.0, f as f64 / 60.0);
        let mut panned = previous.clone();
        panned.target = view.target;
        streaming.refresh(&bare, std::slice::from_ref(&panned), &contents);
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        previous = view.clone();
        streaming.step(PAGE, f64::INFINITY);
        set(&first, PAGE_MESHES);
        let a = draw(&view, streaming.frame(), streaming.cut_list(0), false);
        set(&second, 0);
        let b = draw(&view, streaming.frame(), streaming.cut_list(0), false);
        compare(&a, &b, f, sky);
    }
}

/// Flies `path` at `speed` m/s over `scene` at a page's rate and draws each frame twice: as built
/// (or with the band in one pass, `one_pass`), and with the seams' band pass left out
/// (`WorldGpu::band_pass_skipped`). Counts the pixels that are the background without the band
/// and the world with it: the band drawn over nothing, a coarse silhouette's surplus dithered
/// against the sky (TASK-S25-27; what left G1's one hole pixel at the world's far edge).
fn band_over_nothing(scene: &str, path: Path, speed: f64, one_pass: bool) -> BandFlight {
    band_over_nothing_with(scene, path, speed, one_pass, false)
}

/// [`band_over_nothing`], with the band's pass let over the sky mask when `over_the_sky`
/// (`WorldGpu::band_pass_over_the_sky`).
fn band_over_nothing_with(
    scene: &str,
    path: Path,
    speed: f64,
    one_pass: bool,
    over_the_sky: bool,
) -> BandFlight {
    let mut found = BandFlight::default();
    fly_drawing_twice(
        scene,
        path,
        speed,
        |world| {
            world.band_in_one_pass = one_pass;
            world.band_pass_skipped = false;
            world.band_pass_over_the_sky = over_the_sky;
        },
        |world| {
            world.band_in_one_pass = false;
            world.band_pass_skipped = true;
            world.band_pass_over_the_sky = false;
        },
        |with, without, f, sky| {
            let mut over = 0;
            for (a, b) in with.chunks(4).zip(without.chunks(4)) {
                over += usize::from(a[..3] != sky && b[..3] == sky);
                found.changed += usize::from(a != b);
            }
            found.frames += 1;
            found.over_nothing += over;
            if over > found.worst {
                found.worst = over;
                found.worst_frame = f;
            }
        },
    );
    found
}

/// The pixels that differ between frames drawn with the band's limit as `skip` and never
/// limited (TASK-S25-29), over `flights` (paths and speeds over town at a page's rate); and the
/// most in one frame.
fn skip_differences(skip: cav_render::world::BandSkip, flights: &[(Path, f64)]) -> (usize, usize) {
    use cav_render::world::BandSkip;
    let (mut differ, mut worst) = (0, 0);
    for &(path, speed) in flights {
        fly_drawing_twice(
            "town",
            path,
            speed,
            |world| world.band_skip = skip,
            |world| world.band_skip = BandSkip::Never,
            |a, b, _, _| {
                let n = a.chunks(4).zip(b.chunks(4)).filter(|(p, q)| p != q).count();
                differ += n;
                worst = worst.max(n);
            },
        );
    }
    (differ, worst)
}

/// The seams' band's limit on the march (TASK-S25-29) changes no pixel: over the band's flights
/// (the dives with a turn at 160 and 1,000 m/s and the dive at 160, town, a page's rate), every
/// frame drawn with the skip is the frame drawn marching every fragment, byte for byte.
#[test]
fn gpu_the_band_skip_changes_no_pixel() {
    let flights = [(DIVE_TURN, 160.0), (DIVE_TURN, 1000.0), (DIVE, 160.0)];
    let (differ, worst) = skip_differences(cav_render::world::BandSkip::AsBuilt, &flights);
    println!("band skip: {differ} pixels differ, at most {worst} in a frame");
    assert_eq!(differ, 0, "the band's skip changed {differ} pixels");
}

/// Its controls: a limit that loses the band's first half or its last (in the band's pass), or
/// the samples just past the band's end (in the ready pass), is seen.
#[test]
fn gpu_the_band_skip_changes_no_pixel_control() {
    use cav_render::world::BandSkip;
    for fault in [BandSkip::FaultInTheBand, BandSkip::FaultInTheReady, BandSkip::FaultAtTheBandEnd] {
        // One flight each (the dive with a turn at 160 m/s), within the tier's time a test.
        let (differ, worst) = skip_differences(fault, &[(DIVE_TURN, 160.0)]);
        println!("band skip {fault:?}: {differ} pixels differ, at most {worst} in a frame");
        assert!(differ > 0, "the fault {fault:?} is not seen");
    }
}

/// The seams' band is drawn only over what is drawn (TASK-S25-27): over the dives with a turn
/// and the plain dive at a page's rate, where the band meets the world's edge against the sky,
/// no pixel is the world with the band's pass and the background without it, and the pass draws
/// something (else the property holds of nothing).
#[test]
fn gpu_the_band_is_drawn_only_over_what_is_drawn() {
    let mut drawn = 0;
    for (name, path, speed) in
        [("dive-turn", DIVE_TURN, 160.0), ("dive-turn", DIVE_TURN, 1000.0), ("dive", DIVE, 160.0)]
    {
        let flight = band_over_nothing("town", path, speed, false);
        println!("band {name} {speed}: {flight:?}");
        assert_eq!(flight.over_nothing, 0, "the band drawn over nothing, {name} at {speed} m/s: {flight:?}");
        drawn += flight.changed;
    }
    assert!(drawn > 0, "the band's pass drew nothing");
}

/// Its control: the band dithered in the ready pass, as before TASK-S25-27
/// (`WorldGpu::band_in_one_pass`), draws coarse samples where nothing else is drawn.
#[test]
fn gpu_the_band_is_drawn_only_over_what_is_drawn_control() {
    let flight = band_over_nothing("town", DIVE_TURN, 160.0, true);
    println!("band control: {flight:?}");
    assert!(flight.over_nothing > 0, "the band in one pass is drawn only over what is drawn: {flight:?}");
}

#[test]
#[ignore = "pictures for the record of TASK-S25-19: CAV_HOLES_OUT and CAV_HOLES_SHOTS"]
fn pictures_of_the_fast_flights() {
    // The dives before (TASK-S25-19's fix taken out) and after, the same frames.
    for scene in ["town", "stress-1e10"] {
        let spec = cav_sim::load(scene).expect("a dev scene");
        for (fixes, when) in [
            (Fixes::BandDitheredWithoutFiner, "before"),
            (Fixes::DitherWithoutFinerOctant, "octant gate off"),
            (Fixes::All, "after"),
        ] {
            let label = format!("{when}-{scene}-dive-160-page");
            let flight = fly(&spec, DIVE, 160.0, PAGE, fixes, picture(&label).as_deref());
            println!("pictures {label}: {flight:?}");
        }
    }
}

/// What [`stand_in_overlap`] found over one flight.
#[derive(Debug, Default, Clone, Copy)]
struct Overlap {
    /// Pixels where a stand-in drew over a ready item of its own region (the owner's z-fighting
    /// while moving, TASK-S25-20): the frame shows a stand-in of the region whose ready item the
    /// picture without the stand-ins shows there.
    over: usize,
    /// Frames with any such pixel.
    frames: usize,
    /// Pixels where a stand-in in front of a ready item of another region is not drawn
    /// (TASK-S25-23): the picture with every item tested by depth alone shows that stand-in, and
    /// the frame does not.
    missing: usize,
    /// Frames with any such pixel.
    missing_frames: usize,
    /// Pixels where a stand-in stands in front of a ready item of another region: what `missing`
    /// judges (zero would mean the flight tests nothing there).
    in_front: usize,
    /// Pixels where a stand-in stands in front of a ready item of its own region, and so is not
    /// drawn there by design (the region's rule; recorded, not judged).
    in_front_own: usize,
    /// Pixels the stand-ins filled: the background without them, the world with them.
    filled: usize,
    /// Pixels not judged because the colour codings disagree in one of the pictures. At one
    /// sample a pixel (since TASK-S25-26) no pixel is a blend, so none is expected.
    edges: usize,
    /// The most stand-in regions in a frame (the renderer's count).
    regions: usize,
    /// Frames where the renderer's regions passed its stencil's 255 values, so that some share
    /// one: `missing` is not judged there (stated, `MAX_STAND_IN_GROUPS`).
    shared_frames: usize,
}

/// A fault for [`stand_in_overlap`]'s controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fault {
    /// As built.
    None,
    /// The stand-ins drawn by depth alone, as before TASK-S25-21
    /// (`WorldGpu::stand_ins_over_the_ready`): `over` finds them.
    OverTheReady,
    /// One stencil value for every region, as from TASK-S25-21 to -23
    /// (`WorldGpu::one_stencil_value`): `missing` finds the stand-ins left out.
    OneStencilValue,
    /// The far bricks left out of the regions (`WorldGpu::far_left_out_of_regions`), a wiring
    /// fault the renderer's own region labels cannot show: `over` finds it, since the detector
    /// makes its regions from the drawn items' boxes (the second interim review's I3).
    FarLeftOutOfRegions,
}

/// A drawn item: its level, key, and whether it stands in (`WorldGpu::items`).
type Item = (u8, cav_core::voxel::world::ChunkKey, bool);

/// The stand-in regions of a frame's drawn items, made here from their boxes and nothing the
/// renderer decided (the rule of `clipmap::stand_in_groups`, with no cap): two items overlap when
/// one's box holds the other's (`clipmap::ancestor`); a region is the stand-ins connected under
/// overlap, joined also through a ready item that overlaps stand-ins of both. A ready item that
/// overlaps no stand-in has no region (`None`).
fn regions_by_boxes(items: &[Item]) -> Vec<Option<usize>> {
    use cav_sim::world::clipmap::{MAX_LEVELS, ancestor};
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let at: std::collections::HashMap<(u8, cav_core::voxel::world::ChunkKey), usize> =
        items.iter().enumerate().map(|(i, (level, key, _))| ((*level, *key), i)).collect();
    let mut parent: Vec<usize> = (0..items.len()).collect();
    let mut touched = vec![false; items.len()];
    for (i, &(level, key, standing)) in items.iter().enumerate() {
        touched[i] |= standing;
        for to in level + 1..MAX_LEVELS {
            if let Some(&j) = at.get(&(to, ancestor(level, key, to)))
                && (standing || items[j].2)
            {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                parent[a.max(b)] = a.min(b);
                touched[i] = true;
                touched[j] = true;
            }
        }
    }
    (0..items.len()).map(|i| touched[i].then(|| find(&mut parent, i))).collect()
}

/// The detector of stand-ins drawn wrong against what is ready, over a flight at a page's rate
/// (TASK-S25-20, -21, -23, -26). Each frame is drawn as it is, then, with nothing meshed and
/// nothing aged between, flat in a colour that numbers each drawn item (`tint_by_item`, four
/// codings: the number's low and high nine bits, each in two codings, which must agree) three
/// ways, at one sample a pixel so that no pixel is a blend (`edges` counts any that is not one
/// item's, and must be none): as drawn (F), without the stand-ins (R) and with every item tested by
/// depth alone (Z). Each number is an item `(level, key, standing)` of that picture's own list
/// (`WorldGpu::items`), and the regions are made here from the items' boxes
/// ([`regions_by_boxes`]), not taken from the renderer. With `r` the ready item R shows: a
/// stand-in in F of `r`'s region is drawn over its own region (`over`); a stand-in nearest of all
/// in Z, of another region than `r`, must be what F shows (`missing`). The extra prepares leave
/// the retired copies' ages alone (`retired_held`).
fn stand_in_overlap(spec: &SceneSpec, path: Path, speed: f64, fault: Fault) -> Overlap {
    use cav_render::world::colour_tag;
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    // One sample a pixel, so that no pixel is a blend of two items (the second interim review's
    // M8): every pixel is judged, `edges` must be none.
    let renderer = Renderer::with_samples(gpu, 1);
    let size = [480u32, 270];
    let target = PaneTarget::with_samples(gpu, size, 1);
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.meshes_a_frame = Some(PAGE_MESHES);
        world.stand_ins_over_the_ready = fault == Fault::OverTheReady;
        world.one_stencil_value = fault == Fault::OneStencilValue;
        world.far_left_out_of_regions = fault == Fault::FarLeftOutOfRegions;
    }
    let contents = [PaneContent::Scene];
    let draw = |view: &ViewSpec, world: Option<&cav_sim::world::clipmap::WorldFrame>, complete: bool| {
        let frame = cav_render::Frame {
            scene: &bare,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world,
            lod: None,
        };
        if complete {
            renderer.draw_complete(gpu, &target, frame).unwrap();
        } else {
            renderer.draw(gpu, &target, frame).unwrap();
        }
        gpu.read_rgba8(target.texture()).unwrap()
    };
    // One frame again, held: stand-ins hidden, drawn over the ready, the coding (0 to draw it as
    // it is), and by region rather than by item; the picture and the items it numbers.
    let again = |view: &ViewSpec,
                 world: Option<&cav_sim::world::clipmap::WorldFrame>,
                 hidden: bool,
                 over: bool,
                 coding: u32,
                 by_region: bool| {
        {
            let mut w = renderer.world_parts().1.lock().unwrap();
            w.meshes_a_frame = Some(0);
            w.retired_held = true;
            w.stand_ins_hidden = hidden;
            w.stand_ins_over_the_ready = over || fault == Fault::OverTheReady;
            w.tint_by_region = coding;
            w.tint_by_item = !by_region;
        }
        let rgba = draw(view, world, false);
        let mut w = renderer.world_parts().1.lock().unwrap();
        let items: Vec<Item> = w.items.clone();
        w.meshes_a_frame = Some(PAGE_MESHES);
        w.retired_held = false;
        w.stand_ins_hidden = false;
        w.stand_ins_over_the_ready = fault == Fault::OverTheReady;
        w.tint_by_region = 0;
        w.tint_by_item = false;
        (rgba, items)
    };
    let first = camera_at(&template, path, 0.0, 0.0);
    let empty = draw(&first, None, true);
    let sky = [empty[0], empty[1], empty[2]];
    streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    draw(&first, streaming.frame(), true);
    let mut found = Overlap::default();
    let mut previous = first.clone();
    // The item a pixel shows in a picture drawn in the four codings, if the codings agree.
    let item_at = |pictures: &[(Vec<u8>, Vec<Item>)], at: &std::ops::Range<usize>| -> Option<usize> {
        let rgb = |k: usize| -> [u8; 3] {
            [pictures[k].0[at.start], pictures[k].0[at.start + 1], pictures[k].0[at.start + 2]]
        };
        let nine = |a: usize, b: usize| {
            let one = colour_tag(rgb(a), a as u32 + 1)?;
            (colour_tag(rgb(b), b as u32 + 1)? == one).then_some(one)
        };
        let index = (nine(0, 1)? | (nine(2, 3)? << 9)) as usize;
        (index < pictures[0].1.len()).then_some(index)
    };
    for f in 1..=240 {
        let view = camera_at(&template, path, f as f64 * speed / 60.0, f as f64 / 60.0);
        let mut panned = previous.clone();
        panned.target = view.target;
        streaming.refresh(&bare, std::slice::from_ref(&panned), &contents);
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        previous = view.clone();
        streaming.step(PAGE, f64::INFINITY);
        let shown = draw(&view, streaming.frame(), streaming.cut_list(0), false);
        let (regions, shared) = renderer.world_parts().1.lock().unwrap().regions;
        found.regions = found.regions.max(regions);
        found.shared_frames += usize::from(shared > 0);
        let world = streaming.frame();
        let pictures = |hidden: bool, over: bool| -> Vec<(Vec<u8>, Vec<Item>)> {
            (1..=4).map(|coding| again(&view, world, hidden, over, coding, false)).collect()
        };
        let (fp, rp, zp) = (pictures(false, false), pictures(true, false), pictures(false, true));
        assert!(
            fp.iter().chain(&rp).chain(&zp).all(|(_, items)| items.len() < 1 << 18),
            "frame {f}: too many items to number"
        );
        assert_eq!(fp[0].1, zp[0].1, "frame {f}: F and Z draw the same items");
        // Each item's region by its index in F's list (Z's is the same list) and in R's.
        let region = regions_by_boxes(&fp[0].1);
        let in_f: std::collections::HashMap<Item, usize> =
            fp[0].1.iter().enumerate().map(|(i, item)| (*item, i)).collect();
        let r_region: Vec<Option<usize>> =
            rp[0].1.iter().map(|item| in_f.get(item).and_then(|&i| region[i])).collect();
        let (mut over, mut missing) = (0, 0);
        let mut marked = shown.clone();
        for p in 0..(size[0] * size[1]) as usize {
            let at = 4 * p..4 * p + 4;
            if rp[0].0[at.clone()][..3] == sky && rp[1].0[at.clone()][..3] == sky {
                found.filled += usize::from(fp[0].0[at.clone()][..3] != sky);
                continue;
            }
            let (Some(fi), Some(ri), Some(zi)) = (item_at(&fp, &at), item_at(&rp, &at), item_at(&zp, &at))
            else {
                found.edges += 1;
                continue;
            };
            let (fs, zs) = (fp[0].1[fi], zp[0].1[zi]);
            assert!(!rp[0].1[ri].2, "frame {f}: a stand-in drawn with the stand-ins hidden");
            // The ready item's region, from the boxes of what F drew (R draws a part of it).
            let r_region = r_region[ri];
            let bad = if fs.2 && r_region.is_some() && region[fi] == r_region {
                over += 1;
                true
            } else if zs.2 && region[zi] != r_region {
                found.in_front += 1;
                let left_out = shared == 0 && fs != zs;
                missing += usize::from(left_out);
                left_out
            } else {
                found.in_front_own += usize::from(zs.2);
                false
            };
            if bad {
                marked[at].copy_from_slice(&[255, 0, 255, 255]);
            }
        }
        if let Ok(dir) = std::env::var("CAV_OVERLAP_OUT")
            && std::env::var("CAV_OVERLAP_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(120) == f
        {
            let tag = format!("overlap-p{}-{fault:?}", path.pitch);
            let (without, _) = again(&view, world, true, false, 0, true);
            let (by_region, _) = again(&view, world, false, false, 1, true);
            for (name, rgba) in
                [("shown", &shown), ("without", &without), ("marked", &marked), ("regions", &by_region)]
            {
                let png = cav_render::encode_png(rgba, size).unwrap();
                std::fs::write(format!("{dir}/{tag}-{name}.png"), png).unwrap();
            }
        }
        found.over += over;
        found.frames += usize::from(over > 0);
        found.missing += missing;
        found.missing_frames += usize::from(missing > 0);
        if (over > 0 || missing > 0) && std::env::var("CAV_OVERLAP_OUT").is_ok() {
            println!("frame {f}: over {over}, missing {missing}");
        }
    }
    found
}

#[test]
fn gpu_no_stand_in_over_what_is_ready() {
    // TASK-S25-20 (the owner's z-fighting while moving), the criterion written first: over town,
    // diving and flying the circle high at 160 m/s at a page's rate, no pixel where a stand-in
    // draws over the finer level that is there. Met by TASK-S25-21 (the stand-ins drawn after
    // the ready items, only where those left the stencil unmarked; docs/slices/S25.md 7.13).
    // TASK-S25-23 (a stand-in in front of a farther ready item was not drawn): the same flights,
    // no pixel where a stand-in nearest of all, of another region than the ready item there, is
    // left out; "the finer level that is there" is the ready item of the stand-in's own region.
    let town = cav_sim::load("town").expect("town");
    let mut found = Vec::new();
    for (name, path) in [("dive", DIVE), ("high", HIGH)] {
        let fixed = stand_in_overlap(&town, path, 160.0, Fault::None);
        println!("stand-ins against the ready, {name}: {fixed:?}");
        assert!(fixed.filled > 0, "{name}: the stand-ins fill something, or the flight tests nothing");
        found.push((name, fixed));
    }
    assert!(found.iter().all(|(_, f)| f.edges == 0), "pixels left unjudged: {found:?}");
    assert!(found.iter().all(|(_, f)| f.over == 0), "stand-ins drawn over what is ready: {found:?}");
    assert!(found.iter().any(|(_, f)| f.in_front > 0), "no stand-in in front of another region: {found:?}");
    assert!(found.iter().all(|(_, f)| f.missing == 0), "stand-ins in front left out: {found:?}");
}

#[test]
fn gpu_no_stand_in_over_what_is_ready_control() {
    // The control: the stand-ins not tested against the stencil (as before TASK-S25-21) draw
    // over what is ready on the high circle (TASK-S25-20 measured 247,976 pixels there).
    let town = cav_sim::load("town").expect("town");
    let control = stand_in_overlap(&town, HIGH, 160.0, Fault::OverTheReady);
    println!("stand-ins over the ready, the control: {control:?}");
    assert!(control.over > 10_000, "the control finds the overlap: {control:?}");
}

#[test]
#[ignore = "a measurement (the second interim review's M7, docs/slices/S25.md 7.20): run by hand"]
fn gpu_stand_in_regions_at_speed() {
    // How many stand-in regions a frame has on the fast flights, where more regions wait at once,
    // against the stencil's 255 (past which regions share one value); and the detector's counts
    // there, beside the 160 m/s flights the tier judges.
    let town = cav_sim::load("town").expect("town");
    for speed in [1_000.0, 3_000.0] {
        for (name, path) in [("dive", DIVE), ("high", HIGH)] {
            let found = stand_in_overlap(&town, path, speed, Fault::None);
            println!("regions at speed, {name} at {speed} m/s: {found:?}");
        }
    }
}

#[test]
fn gpu_stand_in_regions_from_the_boxes_control() {
    // The control of the detector's own regions (the second interim review's I3): the far bricks
    // left out of the renderer's regions, so that every ready brick is its region 0 and a coarse
    // stand-in draws over a finer ready brick of its region. Judged by the renderer's own labels
    // (before TASK-S25-26) this passed; judged by the items' boxes, `over` finds it.
    let town = cav_sim::load("town").expect("town");
    let mut found = Vec::new();
    for (name, path) in [("dive", DIVE), ("high", HIGH)] {
        let control = stand_in_overlap(&town, path, 160.0, Fault::FarLeftOutOfRegions);
        println!("the regions' wiring fault, the control, {name}: {control:?}");
        found.push(control);
    }
    assert!(found.iter().map(|c| c.over).sum::<usize>() > 1_000, "the control finds it: {found:?}");
}

#[test]
fn gpu_a_stand_in_in_front_of_the_ready_is_drawn_control() {
    // The control of TASK-S25-23: one stencil value for every region (as from TASK-S25-21) leaves
    // out stand-ins in front of farther ready items.
    let town = cav_sim::load("town").expect("town");
    let mut found = Vec::new();
    for (name, path) in [("dive", DIVE), ("high", HIGH)] {
        let control = stand_in_overlap(&town, path, 160.0, Fault::OneStencilValue);
        println!("stand-ins in front left out, the control, {name}: {control:?}");
        found.push(control);
    }
    assert!(found.iter().map(|c| c.missing).sum::<usize>() > 1_000, "the control finds them: {found:?}");
    assert!(
        found.iter().all(|c| c.over == 0),
        "the control draws no stand-in over its own region: {found:?}"
    );
}

/// Reads the file `CAV_HOLES_DUMP` made (`CAV_HOLES_DUMP=<path>` on a run that found holes) and
/// prints for each hole pixel the boxes of the draw lists its ray crosses, with no GPU. The
/// picture and the hole pixels come from the file's `S` and `H` lines.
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

/// A measurement for the record (not a gate): the pixels the band's pass draws over nothing when
/// it is let over the sky mask (`WorldGpu::band_pass_over_the_sky`), over the flights of
/// [`gpu_the_band_is_drawn_only_over_what_is_drawn`]. What the dive's hole costs to close by
/// leaving the mask out: the sky fringe the mask exists to keep clean.
#[test]
#[ignore = "a measurement for the record: the band over the sky mask, over the band's flights"]
fn the_band_over_the_sky_mask_costs() {
    for (name, path, speed) in
        [("dive-turn", DIVE_TURN, 160.0), ("dive-turn", DIVE_TURN, 1000.0), ("dive", DIVE, 160.0)]
    {
        let masked = band_over_nothing_with("town", path, speed, false, false);
        let open = band_over_nothing_with("town", path, speed, false, true);
        println!("band {name} {speed}: masked {masked:?}; over the sky mask {open:?}");
    }
}

/// A measurement of the owner's look report (the town at 400 m, `cav render town --exec "zoom 400"`):
/// which level and band state the bricks behind the ragged edges of the back buildings are in.
/// Prints the draw list's bricks on the rays of a block of pixels; `CAV_LOOK_BOX=x0,y0,x1,y1`.
#[test]
#[ignore = "a measurement of the town at 400 m, by hand"]
fn the_town_at_400_m_which_bricks_the_ragged_edges_are() {
    let spec = cav_sim::load("town").expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    let renderer = Renderer::new(gpu);
    let size = [960u32, 540];
    let target = PaneTarget::new(gpu, size);
    let mut view = ViewSpec::framing(&spec, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.distance = 400.0;
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    let contents = [PaneContent::Scene];
    streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    renderer.world_parts().1.lock().unwrap().dump_frame = true;
    let mut dump = None;
    for _ in 0..4 {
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
        renderer.draw_complete(gpu, &target, frame).unwrap();
        {
            let mut w = renderer.world_parts().1.lock().unwrap();
            dump = w.frame_dump.take().or(dump);
            w.dump_frame = true;
        }
    }
    let dump = dump.expect("a dump");
    let mut by_level = std::collections::BTreeMap::<(u8, String, bool), usize>::new();
    for i in dump.items.iter().filter(|i| i.kind == 'B' && i.in_order) {
        *by_level.entry((i.level, i.mode.clone(), i.whole)).or_default() += 1;
    }
    for ((level, mode, whole), n) in &by_level {
        println!("LOOK bricks level {level} mode {mode} whole {whole}: {n}");
    }
    let (x0, y0, x1, y1) = std::env::var("CAV_LOOK_BOX")
        .ok()
        .map(|v| {
            let n: Vec<u32> = v.split(',').filter_map(|p| p.parse().ok()).collect();
            (n[0], n[1], n[2], n[3])
        })
        .unwrap_or((600, 195, 668, 255));
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for y in y0..y1 {
        for x in x0..x1 {
            for (_, i) in dump.covering(size, x, y, 0.0) {
                if i.kind == 'B' && i.in_order && i.quads.unwrap_or(0) > 0 {
                    let k = format!(
                        "L{} {:?} side {} mode {} whole {} quads {:?} octants {:08b}",
                        i.level,
                        i.key,
                        i.side,
                        i.mode,
                        u8::from(i.whole),
                        i.quads,
                        i.octants
                    );
                    *seen.entry(k).or_default() += 1;
                }
            }
        }
    }
    for (k, n) in &seen {
        println!("LOOK box ({x0},{y0})-({x1},{y1}) rays {n}: {k}");
    }
}

/// A still camera over `town` at `distance` metres for 120 frames (the world made, a frame drawn
/// each time): the pictures of the frame `early` and of the last, with the seams as `seams` and the
/// rest rule left out when `never_at_rest`.
fn still_town(
    distance: f64,
    seams: cav_sim::world::clipmap::Seams,
    never_at_rest: bool,
    early: usize,
) -> (Vec<u8>, Vec<u8>) {
    let spec = cav_sim::load("town").expect("a dev scene");
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    let renderer = Renderer::new(gpu);
    let size = [960u32, 540];
    let target = PaneTarget::new(gpu, size);
    let mut view = ViewSpec::framing(&spec, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.distance = distance;
    view.seams = seams;
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    let contents = [PaneContent::Scene];
    streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.never_at_rest = never_at_rest;
        world.meshes_a_frame = Some(PAGE_MESHES);
    }
    let (mut first, mut last) = (Vec::new(), Vec::new());
    for f in 1..=120 {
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
        if f == early || f == 120 {
            let rgba = gpu.read_rgba8(target.texture()).unwrap();
            if f == early {
                first = rgba;
            } else {
                last = rgba;
            }
        }
    }
    (first, last)
}

/// The owner's look report (the town at 400 m, the back buildings' ragged edges): a camera that has
/// not moved for 120 frames shows no dithered fringe. Its last frame is the frame with every brick
/// whole (the seams off) byte for byte, so no pixel of a silhouette is a mix of two levels; and the
/// frame at the start, before the camera has rested, is not (the band is there to see), so the
/// comparison measures something.
#[test]
fn gpu_a_still_camera_shows_no_dithered_fringe() {
    use cav_sim::world::clipmap::Seams;
    for distance in [400.0, 150.0] {
        let (_, whole) = still_town(distance, Seams::Off, false, 2);
        let (early, rested) = still_town(distance, Seams::Dither, false, 2);
        let count = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
        let (early_differs, rested_differs) = (count(&early, &whole), count(&rested, &whole));
        println!(
            "still town at {distance} m: before the rest {early_differs} pixels differ, rested {rested_differs}"
        );
        assert_eq!(
            rested_differs, 0,
            "{distance} m: a rested camera still shows the band: {rested_differs} pixels"
        );
        if distance > 300.0 {
            assert!(early_differs > 0, "{distance} m: the frame before the rest shows no band to remove");
        }
    }
}

/// Its control: with the rest rule left out (`WorldGpu::never_at_rest`) the band is still there
/// after 120 frames, so the test above fails when a brick at rest is dithered.
#[test]
fn gpu_a_still_camera_shows_no_dithered_fringe_control() {
    use cav_sim::world::clipmap::Seams;
    let (_, whole) = still_town(400.0, Seams::Off, false, 2);
    let (_, kept) = still_town(400.0, Seams::Dither, true, 2);
    let differs = kept.chunks(4).zip(whole.chunks(4)).filter(|(x, y)| x != y).count();
    println!("still town at 400 m with the band kept: {differs} pixels differ");
    assert!(differs > 0, "the band at rest is not seen without the rest rule");
}

/// A one-shot picture (`cav render`, the owner's town at 400 m on the GTX 1660 SUPER: the back
/// buildings' notched edges) has no transition to show: drawn once, whole, it is the frame with
/// every brick whole byte for byte. Control: with the rest rule left out
/// (`WorldGpu::never_at_rest`) the band's speckle is in the same picture.
#[test]
fn gpu_a_one_shot_picture_shows_no_dithered_fringe() {
    use cav_sim::world::clipmap::Seams;
    let spec = cav_sim::load("town").expect("a dev scene");
    let size = [960u32, 540];
    let once = |seams: Seams, never_at_rest: bool| {
        let gpu = Gpu::new().expect("a GPU");
        let gpu = &gpu;
        let renderer = Renderer::new(gpu);
        let target = PaneTarget::new(gpu, size);
        let mut view = ViewSpec::framing(&spec, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        view.distance = 400.0;
        view.seams = seams;
        let mut bare = spec.clone();
        bare.array.towers.clear();
        let mut streaming = Streaming::default();
        let contents = [PaneContent::Scene];
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        while streaming.pending() > 0 {
            streaming.step(usize::MAX, f64::INFINITY);
        }
        {
            let mut world = renderer.world_parts().1.lock().unwrap();
            world.never_at_rest = never_at_rest;
            world.at_rest = true;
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
        renderer.draw_complete(gpu, &target, frame).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };
    let whole = once(Seams::Off, false);
    let shot = once(Seams::Dither, false);
    let kept = once(Seams::Dither, true);
    let count = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
    println!(
        "one-shot town at 400 m: {} pixels differ from whole, {} with the band kept",
        count(&shot, &whole),
        count(&kept, &whole)
    );
    assert_eq!(count(&shot, &whole), 0, "a one-shot picture shows the band");
    assert!(count(&kept, &whole) > 0, "the control shows no band to remove");
}
