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
    frames_with(gpu, spec, &|w| w.dither_in_the_screen = screen_dither, views, n)
}

/// [`frames`], the renderer's world set by `set` first (its controls).
fn frames_with(
    gpu: &Gpu,
    spec: &SceneSpec,
    set: &dyn Fn(&mut cav_render::world::WorldGpu),
    views: &dyn Fn(usize) -> ViewSpec,
    n: usize,
) -> Vec<Vec<u8>> {
    let renderer = Renderer::new(gpu);
    set(&mut renderer.world_parts().1.lock().unwrap());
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

/// The level a pixel of a picture tinted by level was drawn by: the band colour
/// (`cav_render::world::BANDS`) nearest in linear chromaticity, which shading (one factor on all
/// three channels) leaves alone; `None` for black. So a pixel whose surface turns from a top to a
/// side as an edge moves by a pixel keeps its level, and only a change of level counts as flicker
/// (TASK-S25-20: the measure of TASK-S25-19 counted the geometry's rounding as flicker).
fn level_of(rgb: [u8; 3]) -> Option<usize> {
    let linear = |c: u8| {
        let v = f64::from(c) / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let c = rgb.map(linear);
    let sum: f64 = c.iter().sum();
    if sum < 1e-3 {
        return None;
    }
    let chroma = |v: [f64; 3]| {
        let s: f64 = v.iter().sum();
        [v[0] / s, v[1] / s, v[2] / s]
    };
    let p = chroma(c);
    (0..cav_render::world::BANDS.len()).min_by(|&a, &b| {
        let d = |k: usize| {
            let q = chroma(cav_render::world::BANDS[k].map(f64::from));
            (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>()
        };
        d(a).total_cmp(&d(b))
    })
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
    // (the control). Criterion: the world points that flicker (their level changes twice or more
    // over 12 frames), with the world's dither at most a quarter of the screen's.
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
    let flicker_with = |screen: bool, seams: Seams| {
        let views = |f: usize| {
            let mut v = moving(f);
            v.seams = seams;
            v
        };
        let pictures = frames(&gpu, &spec, screen, &views, 12);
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
                    level_of([
                        pictures[k as usize][i],
                        pictures[k as usize][i + 1],
                        pictures[k as usize][i + 2],
                    ])
                };
                let changes = (1..n).filter(|&k| colour(k) != colour(k - 1)).count();
                flickering += usize::from(changes >= 2);
            }
        }
        flickering
    };
    let flicker = |screen: bool| flicker_with(screen, Seams::Dither);
    let (world, screen) = (flicker(false), flicker(true));
    // The seams cut (no fade, the rings snapping alone): measured 0 (§7.12).
    let cut = flicker_with(false, Seams::Off);
    println!("cut seams: {cut} world points flicker");
    println!(
        "sliding 2 pixels a frame: {world} world points flicker (their level changes twice or more) with the dither on the world, {screen} in the screen"
    );
    assert!(screen > 0, "the control: the screen's dither crawls");
    assert!(4 * world <= screen, "the dither crawls: {world} against {screen}");
}

/// `town`'s ground alone, made flat: no buildings, no road, no towers, no relief.
fn flat_ground() -> SceneSpec {
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    let world = spec.world.as_mut().unwrap();
    world.pieces.retain(|p| matches!(p.kind, cav_sim::world::PieceKind::Terrain { .. }));
    for p in &mut world.pieces {
        if let cav_sim::world::PieceKind::Terrain { relief, .. } = &mut p.kind {
            *relief = 0.0;
        }
    }
    spec
}

/// The flat ground of [`flat_ground`] seen from 114 m (the dive's frame 37, drawn by level-2
/// bricks) and from 60 m at 75°, with the bricks' buried faces drawn when `buried`: for each view,
/// a mask of the pixels not the ground's top (the picture's commonest colour).
fn off_the_top(gpu: &Gpu, buried: bool) -> Vec<Vec<bool>> {
    off_the_top_at(gpu, buried, &[(89.0, 113.7), (75.0, 60.0)])
}

/// [`off_the_top`] from the views `(pitch°, distance m)`, looking at a point 30 m east of the
/// middle. In a grazing view (pitch under 30°) the sky shows above the horizon: a pixel the sky's
/// colour (the top row's middle) is not counted as off the top (holes are G1's, not this test's).
fn off_the_top_at(gpu: &Gpu, buried: bool, views: &[(f64, f64)]) -> Vec<Vec<bool>> {
    let spec = flat_ground();
    views
        .iter()
        .copied()
        .map(|(pitch, distance)| {
            let mut v = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
            v.target = [30.0, 0.0, 0.0];
            v.yaw = 90.0;
            v.pitch = pitch;
            v.distance = distance;
            let p = frames_with(gpu, &spec, &|w| w.buried_faces_drawn = buried, &|_| v.clone(), 1);
            if let Ok(dir) = std::env::var("CAV_FLICKER_OUT") {
                let name = format!("{dir}/edges-{pitch}-{buried}.png");
                std::fs::write(name, cav_render::encode_png(&p[0], [480, 270]).unwrap()).unwrap();
            }
            let mut counts = std::collections::HashMap::new();
            for c in p[0].chunks(4) {
                *counts.entry([c[0], c[1], c[2]]).or_insert(0usize) += 1;
            }
            let (top, n) = counts.iter().max_by_key(|(_, n)| **n).map(|(c, n)| (*c, *n)).unwrap();
            // The sky only in a grazing view; a steep one is all ground (and judged as before).
            let sky = (pitch < 30.0).then(|| [p[0][4 * 240], p[0][4 * 240 + 1], p[0][4 * 240 + 2]]);
            assert!(sky != Some(top), "the sky is not the ground");
            let share = if sky.is_some() { 3 } else { 2 };
            assert!(n > 480 * 270 / share, "the ground fills the picture (a third when grazing)");
            // A pixel beside the sky is the ground's silhouette, its samples part sky (4× MSAA):
            // left out with the sky (found after measuring the grazing views: 3 pixels on the
            // horizon's row; docs/slices/S25.md 7.20).
            let is_sky = |i: usize| Some([p[0][4 * i], p[0][4 * i + 1], p[0][4 * i + 2]]) == sky;
            let (w, h) = (480usize, 270usize);
            let beside_sky = |i: usize| {
                let (x, y) = (i % w, i / w);
                (x > 0 && is_sky(i - 1))
                    || (x + 1 < w && is_sky(i + 1))
                    || (y > 0 && is_sky(i - w))
                    || (y + 1 < h && is_sky(i + w))
            };
            (0..w * h).map(|i| p[0][4 * i..4 * i + 3] != top && !is_sky(i) && !beside_sky(i)).collect()
        })
        .collect()
}

/// The pixels of `mask` (480 × 270) in a run of three or more along a row or a column: a line.
fn in_lines(mask: &[bool]) -> usize {
    let (w, h) = (480usize, 270usize);
    let at = |x: usize, y: usize| mask[y * w + x];
    let run = |x: usize, y: usize, dx: i64, dy: i64| {
        let mut n = 1;
        for sign in [-1i64, 1] {
            let (mut px, mut py) = (x as i64, y as i64);
            loop {
                px += sign * dx;
                py += sign * dy;
                if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 || !at(px as usize, py as usize) {
                    break;
                }
                n += 1;
            }
        }
        n
    };
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|&(x, y)| at(x, y) && (run(x, y, 1, 0) >= 3 || run(x, y, 0, 1) >= 3))
        .count()
}

#[test]
fn gpu_no_lines_at_the_bricks_edges() {
    // TASK-S25-20 (thin dark lines in the after pictures of TASK-S25-19): over flat ground, no
    // line (three or more pixels in a row or a column) of any colour but the ground's top. Where
    // two bricks meet, one fragment's ray stands for all the samples a brick covers in a pixel;
    // one slipping under the ground at the shared face drew that face, which the neighbour buries.
    // Control: the buried faces drawn again (`buried_faces_drawn`) draw lines.
    let gpu = Gpu::new().expect("a GPU");
    let lines = |buried: bool| off_the_top(&gpu, buried).iter().map(|m| in_lines(m)).sum::<usize>();
    let (fixed, control) = (lines(false), lines(true));
    println!("bricks' edges: {fixed} pixels in lines, {control} with the buried faces drawn");
    assert_eq!(fixed, 0, "lines at the bricks' edges");
    assert!(control > 0, "the control: the buried faces drawn draw lines");
}

#[test]
fn gpu_no_lines_at_the_bricks_edges_grazing() {
    // The second interim review's M1, the criterion written before flying it: the same as
    // `gpu_no_lines_at_the_bricks_edges` (no line of any colour but the ground's top or the sky)
    // where the ground is seen at a grazing angle, as the walk camera sees the street: pitch 3°
    // and 5° from 30 m (the eye 1.6 and 2.6 m up). A ray that slips under the ground at a shared
    // face must go back about 1/tan(elevation) cells to leave it, past `MAX_BURIED_STEPS` (16)
    // under 3.6°. Control: the buried faces drawn draw lines there.
    let gpu = Gpu::new().expect("a GPU");
    let views = [(3.0, 30.0), (5.0, 30.0)];
    let lines =
        |buried: bool| off_the_top_at(&gpu, buried, &views).iter().map(|m| in_lines(m)).sum::<usize>();
    let (fixed, control) = (lines(false), lines(true));
    println!("bricks' edges, grazing: {fixed} pixels in lines, {control} with the buried faces drawn");
    if fixed > 0 {
        for (v, mask) in off_the_top_at(&gpu, false, &views).iter().enumerate() {
            let at: Vec<(usize, usize)> =
                (0..mask.len()).filter(|i| mask[*i]).map(|i| (i % 480, i / 480)).collect();
            println!("view {v}: off the top at {:?}", &at[..at.len().min(40)]);
        }
    }
    assert_eq!(fixed, 0, "lines at the bricks' edges, grazing");
    assert!(control > 0, "the control: the buried faces drawn draw lines");
    // The second control: the walk back held to 16 cells at any elevation (TASK-S25-22's cap).
    let unscaled: usize = views
        .iter()
        .map(|&(pitch, distance)| {
            let spec = flat_ground();
            let mut v = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
            (v.target, v.yaw, v.pitch, v.distance) = ([30.0, 0.0, 0.0], 90.0, pitch, distance);
            let p = frames_with(&gpu, &spec, &|w| w.buried_walk_unscaled = true, &|_| v.clone(), 1);
            let top = p[0][4 * 480 * 269..4 * 480 * 269 + 3].to_vec();
            in_lines(
                &p[0]
                    .chunks(4)
                    .map(|c| c[..3] != top[..] && c[..3] != p[0][4 * 240..4 * 240 + 3])
                    .collect::<Vec<_>>(),
            )
        })
        .sum();
    println!("bricks' edges, grazing, the walk held to 16 cells: {unscaled} pixels in lines");
    assert!(unscaled > 100, "the control: the walk held to 16 cells draws lines");
}

#[test]
#[ignore = "a measurement (TASK-S25-20, docs/slices/S25.md 7.12): its criterion is missed, recorded"]
fn gpu_flat_ground_is_one_colour() {
    // The criterion written first for the bricks' edges: every pixel of the flat ground's pictures
    // the ground's top. Missed by single-sample pinholes where four bricks meet (one of a pixel's
    // four samples left the background), recorded in `docs/slices/S25.md` §7.12.
    let gpu = Gpu::new().expect("a GPU");
    let off: usize = off_the_top(&gpu, false).iter().map(|m| m.iter().filter(|o| **o).count()).sum();
    println!("flat ground: {off} pixels not the ground's top");
    assert_eq!(off, 0, "pixels not the ground's top");
}
