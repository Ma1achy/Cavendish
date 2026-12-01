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

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::{PaneTarget, Renderer};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// The hole pixels of `rgba` (`size` pixels, rows top to bottom) against the background colour
/// `sky`: background pixels with a non-background pixel on their row on both sides and on their
/// column above and below. Returns a mask, one entry a pixel.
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

#[test]
fn the_detector_finds_a_hole_and_not_the_sky() {
    // A 9×7 picture: a world block with one background pixel inside it (a hole), a notch open to
    // the sky on its top edge (not a hole), and the sky around.
    let sky = [10, 20, 30];
    let size = [9u32, 7];
    let mut rgba = vec![0u8; 9 * 7 * 4];
    for y in 0..7 {
        for x in 0..9 {
            let inside = (1..8).contains(&x) && (1..6).contains(&y);
            let hole = (x, y) == (4, 3);
            let notch = x == 6 && y == 1;
            let c = if inside && !hole && !notch { [200, 100, 50] } else { sky };
            rgba[(y * 9 + x) * 4..(y * 9 + x) * 4 + 3].copy_from_slice(&c);
        }
    }
    let mask = holes(&rgba, size, sky);
    assert_eq!(mask.iter().filter(|h| **h).count(), 1);
    assert!(mask[3 * 9 + 4]);
    assert!(!mask[9 + 6], "a notch open to the sky is the silhouette's edge");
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

/// Flies `frames` frames of `spec` along `path` at `speed` m/s (a frame a sixtieth of a second),
/// the streaming making at most `builds` a frame (a count, not a time, so that the run is the
/// same on every machine), and counts the hole pixels; `png` gets the worst frame.
fn fly(spec: &SceneSpec, path: Path, speed: f64, builds: usize, fixes: Fixes, png: Option<&str>) -> Flight {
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
    streaming.without_stand_ins = fixes == Fixes::NoStreamingStandIns;
    streaming.stand_ins_go_when_handed_out = fixes == Fixes::StandInsGoWhenHandedOut;
    let off_frame = builds == OFF_FRAME;
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.without_resident_stand_ins = fixes == Fixes::NoResidentStandIns;
        world.stand_ins_dithered = fixes == Fixes::StandInsDithered;
        world.band_dithered_without_finer = fixes == Fixes::BandDitheredWithoutFiner;
        world.meshes_a_frame =
            (!off_frame).then_some(if builds == NATIVE { NATIVE_MESHES } else { PAGE_MESHES });
    }
    if off_frame {
        streaming.set_background(true);
        renderer.set_background_meshing(true);
    }
    let contents = [PaneContent::Scene];
    let draw = |view: &ViewSpec, world: Option<&cav_sim::world::clipmap::WorldFrame>, complete: bool| {
        let frame = cav_render::Frame {
            scene: &bare,
            view,
            highlight: None,
            time: 0.0,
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
    let first = camera_at(&template, path, 0.0, 0.0);
    let empty = draw(&first, None, true);
    let sky = [empty[0], empty[1], empty[2]];
    assert!(empty.chunks(4).all(|p| p[..3] == sky), "the bare scene is the background alone");
    // The first view made whole and drawn whole, as a load does.
    streaming.refresh(&bare, std::slice::from_ref(&first), &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    draw(&first, streaming.frame(), true);
    let mut flight = Flight::default();
    let mut previous = first.clone();
    let mut worst_rgba = Vec::new();
    for f in 1..=240 {
        let view = camera_at(&template, path, f as f64 * speed / 60.0, f as f64 / 60.0);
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
        let rgba = draw(&view, streaming.frame(), false);
        let mask = holes(&rgba, size, sky);
        let n = mask.iter().filter(|h| **h).count();
        let open = rgba.chunks(4).filter(|p| p[..3] == sky).count();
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
        flight.frames += 1;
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
    flight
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

/// G1 over one world at one rate of building: both paths at 10, 40 and 160 m/s, zero hole
/// pixels in every frame.
fn no_holes(scene: &str, builds: usize) {
    let spec = cav_sim::load(scene).expect("a dev scene");
    let mut found = Vec::new();
    for (name, path) in [("low", LOW), ("high", HIGH), ("spin", SPIN)] {
        for speed in [10.0, 40.0, 160.0] {
            let started = std::time::Instant::now();
            let label = format!("{scene}-{name}-{speed}-{builds}");
            let flight = fly(&spec, path, speed, builds, Fixes::All, picture(&label).as_deref());
            println!("G1 {label}: {flight:?} in {:.1} s", started.elapsed().as_secs_f64());
            assert_eq!(flight.frames, 240);
            if flight.holes > 0 {
                found.push((label, flight));
            }
        }
    }
    assert!(found.is_empty(), "holes in the world while flying: {found:?}");
}

#[test]
fn gpu_no_holes_while_flying_over_town() {
    no_holes("town", NATIVE);
}

#[test]
fn gpu_no_holes_while_flying_over_town_at_a_page_s_rate() {
    no_holes("town", PAGE);
}

#[test]
fn gpu_no_holes_while_flying_over_a_terrain() {
    no_holes("stress-1e10", NATIVE);
}

#[test]
fn gpu_no_holes_while_flying_over_a_terrain_at_a_page_s_rate() {
    no_holes("stress-1e10", PAGE);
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
            // Off the frame the threads' timing can make the far field meet its budget at speed
            // (its farthest bricks left out, said in the renderer's notes): a stated bound,
            // counted apart and recorded (`docs/slices/S25.md` §7.9).
            if flight.holes > flight.cut_holes {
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
    let town = cav_sim::load("town").expect("town");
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
    let terrain = cav_sim::load("stress-1e10").expect("stress-1e10");
    for (path, speed) in [(SPIN, 10.0), (HIGH, 160.0)] {
        let flight = fly(&terrain, path, speed, OFF_FRAME, Fixes::StandInsGoWhenHandedOut, None);
        println!("G1 the old rule off the frame {path:?} {speed}: {flight:?}");
    }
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
/// outside the frames whose far field met its budget (said, counted apart and recorded).
fn no_holes_fast(scene: &str, builds: usize) {
    let spec = cav_sim::load(scene).expect("a dev scene");
    let mut found = Vec::new();
    let flights = [
        ("low", LOW, 1000.0),
        ("low", LOW, 3000.0),
        ("high", HIGH, 1000.0),
        ("high", HIGH, 3000.0),
        ("spin", SPIN, 1000.0),
        ("spin", SPIN, 3000.0),
        ("dive", DIVE, 160.0),
        ("dive", DIVE, 1000.0),
        ("dive", DIVE, 3000.0),
        ("dive-turn", DIVE_TURN, 160.0),
        ("dive-turn", DIVE_TURN, 1000.0),
        ("dive-turn", DIVE_TURN, 3000.0),
    ];
    for (name, path, speed) in flights {
        let rate = if builds == PAGE { "page" } else { "off-frame" };
        let label = format!("{scene}-{name}-{speed}-{rate}");
        let flight = fly(&spec, path, speed, builds, Fixes::All, picture(&label).as_deref());
        println!("G1 {label}: {flight:?}");
        if flight.holes > flight.cut_holes {
            found.push((label, flight));
        }
    }
    assert!(found.is_empty(), "holes in the world at speed: {found:?}");
}

#[test]
fn gpu_no_holes_flying_fast_over_town_off_the_frame() {
    no_holes_fast("town", OFF_FRAME);
}

#[test]
fn gpu_no_holes_flying_fast_over_town_at_a_page_s_rate() {
    no_holes_fast("town", PAGE);
}

#[test]
fn gpu_no_holes_flying_fast_over_a_terrain_off_the_frame() {
    no_holes_fast("stress-1e10", OFF_FRAME);
}

#[test]
fn gpu_no_holes_flying_fast_over_a_terrain_at_a_page_s_rate() {
    no_holes_fast("stress-1e10", PAGE);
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

#[test]
#[ignore = "pictures for the record of TASK-S25-19: CAV_HOLES_OUT and CAV_HOLES_SHOTS"]
fn pictures_of_the_fast_flights() {
    // The dives before (TASK-S25-19's fix taken out) and after, the same frames.
    for scene in ["town", "stress-1e10"] {
        let spec = cav_sim::load(scene).expect("a dev scene");
        for (fixes, when) in [(Fixes::BandDitheredWithoutFiner, "before"), (Fixes::All, "after")] {
            let label = format!("{when}-{scene}-dive-160-page");
            let flight = fly(&spec, DIVE, 160.0, PAGE, fixes, picture(&label).as_deref());
            println!("pictures {label}: {flight:?}");
        }
    }
}

/// What [`stand_in_overlap`] found over one flight.
#[derive(Debug, Default, Clone, Copy)]
struct Overlap {
    /// Pixels where a stand-in drew over what is ready: the picture without the stand-ins shows
    /// the world there with no background sample, and the picture with them differs.
    over: usize,
    /// Frames with any such pixel.
    frames: usize,
    /// Pixels the stand-ins filled: the background without them, the world with them.
    filled: usize,
    /// Pixels the picture without the stand-ins leaves partly background (an edge of what is
    /// ready over a hole): a stand-in may fill the background's samples there, so the pixel may
    /// differ and is not judged (the detector's blind spot, recorded).
    edges: usize,
}

/// TASK-S25-20's detector of a stand-in drawn over what is ready (z-fighting while moving), a
/// tier test since TASK-S25-21: a flight at a page's rate where each frame is drawn as it is, then
/// twice with the stand-ins left out (`stand_ins_hidden`, nothing meshed between), cleared to the
/// background and to magenta. A pixel the same in both of those has no background sample: the
/// world, ready, covers it whole, and there the frame as drawn must be the same (a stand-in may
/// fill a hole, never draw over the finer level that is there). `over_the_ready` is the control
/// (`WorldGpu::stand_ins_over_the_ready`: the stand-ins not tested against the ready items'
/// stencil, as before TASK-S25-21). The extra prepares a frame age the renderer's idle retired
/// copies faster than the application does (`RETIRED_PREPARES`); what each frame draws is
/// compared within the frame.
fn stand_in_overlap(spec: &SceneSpec, path: Path, speed: f64, over_the_ready: bool) -> Overlap {
    let gpu = Gpu::new().expect("a GPU");
    let gpu = &gpu;
    let renderer = Renderer::new(gpu);
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let mut streaming = Streaming::default();
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        world.meshes_a_frame = Some(PAGE_MESHES);
        world.stand_ins_over_the_ready = over_the_ready;
    }
    let contents = [PaneContent::Scene];
    let draw = |view: &ViewSpec, world: Option<&cav_sim::world::clipmap::WorldFrame>, complete: bool| {
        let frame = cav_render::Frame {
            scene: &bare,
            view,
            highlight: None,
            time: 0.0,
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
    for f in 1..=240 {
        let view = camera_at(&template, path, f as f64 * speed / 60.0, f as f64 / 60.0);
        let mut panned = previous.clone();
        panned.target = view.target;
        streaming.refresh(&bare, std::slice::from_ref(&panned), &contents);
        streaming.refresh(&bare, std::slice::from_ref(&view), &contents);
        previous = view.clone();
        streaming.step(PAGE, f64::INFINITY);
        let shown = draw(&view, streaming.frame(), false);
        {
            let mut world = renderer.world_parts().1.lock().unwrap();
            world.stand_ins_hidden = true;
            world.meshes_a_frame = Some(0);
        }
        let without = draw(&view, streaming.frame(), false);
        renderer.set_background_colour(Some([1.0, 0.0, 1.0]));
        let without_magenta = draw(&view, streaming.frame(), false);
        renderer.set_background_colour(None);
        {
            let mut world = renderer.world_parts().1.lock().unwrap();
            world.stand_ins_hidden = false;
            world.meshes_a_frame = Some(PAGE_MESHES);
        }
        let mut here = 0;
        let mut marked = shown.clone();
        for (((a, b), c), m) in
            shown.chunks(4).zip(without.chunks(4)).zip(without_magenta.chunks(4)).zip(marked.chunks_mut(4))
        {
            if b[..3] == sky {
                found.filled += usize::from(a[..3] != sky);
            } else if b[..3] != c[..3] {
                found.edges += 1;
            } else if a[..3] != b[..3] {
                here += 1;
                m.copy_from_slice(&[255, 0, 255, 255]);
            }
        }
        if let Ok(dir) = std::env::var("CAV_OVERLAP_OUT")
            && std::env::var("CAV_OVERLAP_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(120) == f
        {
            let control = if over_the_ready { "-control" } else { "" };
            let tag = format!("overlap-p{}{control}", path.pitch);
            for (name, rgba) in [("shown", &shown), ("without", &without), ("marked", &marked)] {
                let png = cav_render::encode_png(rgba, size).unwrap();
                std::fs::write(format!("{dir}/{tag}-{name}.png"), png).unwrap();
            }
        }
        found.over += here;
        found.frames += usize::from(here > 0);
        if here > 0 && std::env::var("CAV_OVERLAP_OUT").is_ok() {
            println!("overlap frame {f}: {here}");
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
    let town = cav_sim::load("town").expect("town");
    let mut found = Vec::new();
    for (name, path) in [("dive", DIVE), ("high", HIGH)] {
        let fixed = stand_in_overlap(&town, path, 160.0, false);
        println!("stand-ins over the ready, {name}: {fixed:?}");
        assert!(fixed.filled > 0, "{name}: the stand-ins fill something, or the flight tests nothing");
        found.push((name, fixed));
    }
    assert!(found.iter().all(|(_, f)| f.over == 0), "stand-ins drawn over what is ready: {found:?}");
}

#[test]
fn gpu_no_stand_in_over_what_is_ready_control() {
    // The control: the stand-ins not tested against the stencil (as before TASK-S25-21) draw
    // over what is ready on the high circle (TASK-S25-20 measured 247,976 pixels there).
    let town = cav_sim::load("town").expect("town");
    let control = stand_in_overlap(&town, HIGH, 160.0, true);
    println!("stand-ins over the ready, the control: {control:?}");
    assert!(control.over > 10_000, "the control finds the overlap: {control:?}");
}
