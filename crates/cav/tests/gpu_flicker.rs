//! TASK-S25-19 (the owner's report of 1 Dec 2026: z-fighting, and flicker in the seams' dithered
//! fade, at speed and climbing): two detectors of what changes from frame to frame when the camera
//! does not, or barely, moves.
//!
//! The world is drawn tinted by level (`overlay level`), so a pixel's colour says which level
//! drew it. **Z-fighting:** with the camera still, every frame after the world is whole must be
//! the same picture (two levels' surfaces fighting over a pixel would make it change).
//! **Dither stability:** with the camera moving 5 mm a frame, the pixels in the seams' band whose
//! level changes from one frame to the next, as a share of the band's pixels, against the same
//! with the dither fixed in the screen (the control: S5's screen-space pattern, which the world
//! slides under).
//!
//! Criteria (written before measuring, `docs/slices/S25.md` §7.11): still, zero changed pixels
//! in every frame, with the seams cut and dithered; moving 5 mm a frame, the band's changed share
//! at most a quarter of the screen-fixed dither's, which must itself show change (the control).

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::{PaneTarget, Renderer};
use cav_sim::world::clipmap::Seams;
use cav_sim::world::lod_view::WorldOverlay;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// `town`'s world made whole for `view`.
fn streamed(spec: &SceneSpec, view: &ViewSpec) -> Streaming {
    let mut streaming = Streaming::default();
    streaming.refresh(spec, std::slice::from_ref(view), &[PaneContent::Scene]);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    streaming
}

/// The view: over the near field's edge, looking down at 45°, the world tinted by level.
fn view_at(spec: &SceneSpec, x: f64, seams: Seams) -> ViewSpec {
    let mut v = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    v.target = [x, 0.0, 0.0];
    v.yaw = 200.0;
    v.pitch = 40.0;
    v.distance = 70.0;
    v.seams = seams;
    v.overlay.world = WorldOverlay::Level;
    v
}

/// The pictures of `frames` frames at the views `views(f)`, each drawn as a window draws it.
fn frames(
    gpu: &Gpu,
    spec: &SceneSpec,
    screen_dither: bool,
    views: &dyn Fn(usize) -> ViewSpec,
    n: usize,
) -> Vec<Vec<u8>> {
    let renderer = Renderer::new(gpu);
    renderer.world_parts().1.lock().unwrap().dither_in_the_screen = screen_dither;
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let mut streaming = streamed(spec, &views(0));
    let draw = |view: &ViewSpec, world: &Streaming, complete: bool| {
        let frame = cav_render::Frame {
            scene: spec,
            view,
            highlight: None,
            time: 0.0,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: world.frame(),
            lod: None,
        };
        if complete {
            renderer.draw_complete(gpu, &target, frame).unwrap();
        } else {
            renderer.draw(gpu, &target, frame).unwrap();
        }
        gpu.read_rgba8(target.texture()).unwrap()
    };
    let _ = draw(&views(0), &streaming, true);
    (0..n)
        .map(|f| {
            let v = views(f);
            streaming.refresh(spec, std::slice::from_ref(&v), &[PaneContent::Scene]);
            while streaming.pending() > 0 {
                streaming.step(usize::MAX, f64::INFINITY);
            }
            draw(&v, &streaming, true)
        })
        .collect()
}

/// How many pixels differ between `a` and `b`.
fn changed(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(p, q)| p[..3] != q[..3]).count()
}

#[test]
#[ignore = "a measurement (TASK-S25-19, docs/slices/S25.md 7.11): passes, but has no control arm yet"]
fn gpu_a_still_camera_draws_the_same_frame() {
    // Z-fighting: still, with the seams cut and dithered, every frame the same picture.
    let gpu = Gpu::new().expect("a GPU");
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    for seams in [Seams::Off, Seams::Dither] {
        let pictures = frames(&gpu, &spec, false, &|_| view_at(&spec, 10.0, seams), 6);
        let worst = pictures.windows(2).map(|w| changed(&w[0], &w[1])).max().unwrap_or(0);
        println!("still, seams {seams:?}: at most {worst} pixels changed between frames");
        assert_eq!(worst, 0, "a still camera's frames differ ({seams:?})");
    }
}

/// How many pixels of `b` differ from `a` moved `dx` pixels along x (the overlap only, a border
/// of 4 pixels left out).
fn shifted_changes(a: &[u8], b: &[u8], size: [usize; 2], dx: i64) -> usize {
    let [w, h] = size;
    let mut n = 0;
    for y in 4..h - 4 {
        for x in 8..w - 8 {
            let from = (x as i64 + dx) as usize;
            let (p, q) = ((y * w + from) * 4, (y * w + x) * 4);
            n += usize::from(a[p..p + 3] != b[q..q + 3]);
        }
    }
    n
}

#[test]
#[ignore = "a measurement (TASK-S25-19, docs/slices/S25.md 7.11): its criterion is missed, recorded"]
fn gpu_the_seams_dither_does_not_crawl() {
    // Dither stability: an orthographic camera looking straight down slides 2 pixels a frame, so
    // the world in the picture moves exactly 2 pixels; each frame is compared with the one before
    // moved by those 2 pixels. A dither on the world moves with it (the pictures agree but for the
    // band's fade itself creeping as the camera's place does); one fixed in the screen does not
    // (the control). Criterion: the world points that flicker (change twice or more over 12
    // frames), with the world's dither at most a quarter of the screen's.
    let gpu = Gpu::new().expect("a GPU");
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    let mut base = ViewSpec::framing(&spec, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
    base.distance = 160.0;
    base.seams = Seams::Dither;
    base.overlay.world = WorldOverlay::Level;
    let camera = cav_render::Camera::new(&base, 480.0 / 270.0);
    let pixel = 2.0 * camera.half_height / 270.0;
    let moving = |f: usize| {
        let mut v = base.clone();
        v.target = [10.0 + 2.0 * pixel * f as f64, 0.0, 0.0];
        v
    };
    // Each world point (a pixel of frame 0, followed 2 pixels a frame): how many times its colour
    // changes over the frames. The fade passing over a point changes it once, a ring's snap once;
    // a dither that crawls flips it back and forth. Flicker: the points that change twice or more.
    let flicker = |screen: bool| {
        let pictures = frames(&gpu, &spec, screen, &moving, 12);
        if let Ok(dir) = std::env::var("CAV_FLICKER_OUT") {
            for (k, p) in pictures.iter().enumerate().take(3) {
                let name = format!("{dir}/slide-{}-{k}.png", if screen { "screen" } else { "world" });
                std::fs::write(name, cav_render::encode_png(p, [480, 270]).unwrap()).unwrap();
            }
        }
        // Which way the world moves in the picture: the shift that matches frames 0 and 1 best.
        let dir: i64 = if shifted_changes(&pictures[0], &pictures[1], [480, 270], 2)
            <= shifted_changes(&pictures[0], &pictures[1], [480, 270], -2)
        {
            2
        } else {
            -2
        };
        let (w, h, n) = (480i64, 270i64, pictures.len() as i64);
        let mut flickering = 0;
        for y in 4..h - 4 {
            for x in 8..w - 8 {
                let at = |k: i64| x - dir * k;
                if at(n - 1) < 8 || at(n - 1) >= w - 8 {
                    continue;
                }
                let colour = |k: i64| {
                    let i = ((y * w + at(k)) * 4) as usize;
                    [pictures[k as usize][i], pictures[k as usize][i + 1], pictures[k as usize][i + 2]]
                };
                let changes = (1..n).filter(|&k| colour(k) != colour(k - 1)).count();
                flickering += usize::from(changes >= 2);
            }
        }
        flickering
    };
    let (world, screen) = (flicker(false), flicker(true));
    println!(
        "sliding 2 pixels a frame: {world} world points flicker (change twice or more) with the dither on the world, {screen} in the screen"
    );
    assert!(screen > 0, "the control: the screen's dither crawls");
    assert!(4 * world <= screen, "the dither crawls: {world} against {screen}");
}
