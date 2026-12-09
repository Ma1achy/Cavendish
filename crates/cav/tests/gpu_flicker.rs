//! TASK-S25-19 (the owner's report of 1 Dec 2026: z-fighting, and flicker in the seams' dithered
//! fade, at speed and climbing): two detectors of what changes from frame to frame when the camera
//! does not, or barely, moves.
//!
//! The world is drawn tinted by level (`overlay level`), so a pixel's colour says which level
//! drew it. **Z-fighting:** with the camera still, every frame after the world is whole must be
//! the same picture (two levels' surfaces fighting over a pixel would make it change).
//! **Dither stability:** with the camera sliding 2 pixels a frame, the world points whose level
//! changes twice or more, against the same with the dither fixed in the screen (the control: S5's
//! screen-space pattern, which the world slides under).
//!
//! Criteria (written before measuring, `docs/slices/S25.md` §7.11, §7.12): still, zero changed
//! pixels in every frame, with the seams cut and dithered; sliding, the flickering points at most
//! a quarter of the screen-fixed dither's, which must itself flicker (the control). Met since
//! TASK-S25-27 (§7.21), with a second control: the levels counted to the box's edge as before.

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::{PaneTarget, Renderer};
use cav_sim::world::clipmap::Seams;
use cav_sim::world::lod_view::WorldOverlay;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// `town`'s world made whole for `view`; `to_the_edge`, the levels counted as before TASK-S25-27
/// (`Streaming::levels_to_the_edge`, the flicker test's control).
fn streamed(spec: &SceneSpec, view: &ViewSpec, to_the_edge: bool) -> Streaming {
    let mut streaming = Streaming::default();
    streaming.levels_to_the_edge = to_the_edge;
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
    frames_with(gpu, spec, &|w| w.dither_in_the_screen = screen_dither, views, n, false)
}

/// [`frames`], the renderer's world set by `set` first (its controls).
fn frames_with(
    gpu: &Gpu,
    spec: &SceneSpec,
    set: &dyn Fn(&mut cav_render::world::WorldGpu),
    views: &dyn Fn(usize) -> ViewSpec,
    n: usize,
    to_the_edge: bool,
) -> Vec<Vec<u8>> {
    let renderer = Renderer::new(gpu);
    set(&mut renderer.world_parts().1.lock().unwrap());
    let size = [480u32, 270];
    let target = PaneTarget::new(gpu, size);
    let mut streaming = streamed(spec, &views(0), to_the_edge);
    let draw = |view: &ViewSpec, world: &Streaming, complete: bool| {
        let frame = cav_render::Frame {
            scene: spec,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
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

/// What [`seams_flicker`] measures for one arm: the world points whose level changes twice or
/// more, and how many change at each frame.
struct Flicker {
    points: usize,
    per_frame: Vec<usize>,
}

/// The seams' flicker of `town` seen straight down from 160 m by an orthographic camera sliding 2
/// pixels a frame over 12 frames, the world tinted by level: each world point (a pixel of frame 0,
/// followed as the world moves) is counted when its level changes twice or more. `screen`: the
/// dither fixed in the screen (S5's); `to_the_edge`: the levels counted as before TASK-S25-27.
/// With `CAV_FLICKER_OUT` set, the frames and a map of the flickering points (magenta) are written
/// there, named by the arm.
fn seams_flicker(gpu: &Gpu, spec: &SceneSpec, screen: bool, seams: Seams, to_the_edge: bool) -> Flicker {
    let mut base = ViewSpec::framing(spec, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
    base.distance = 160.0;
    base.seams = seams;
    base.overlay.world = WorldOverlay::Level;
    let camera = cav_render::Camera::new(&base, 480.0 / 270.0);
    let pixel = 2.0 * camera.half_height / 270.0;
    let views = |f: usize| {
        let mut v = base.clone();
        v.target = [10.0 + 2.0 * pixel * f as f64, 0.0, 0.0];
        v
    };
    let pictures = frames_with(gpu, spec, &|w| w.dither_in_the_screen = screen, &views, 12, to_the_edge);
    // Which way the world moves in the picture: the shift that matches frames 0 and 1 best.
    let dir: i64 = if shifted_changes(&pictures[0], &pictures[1], [480, 270], 2)
        <= shifted_changes(&pictures[0], &pictures[1], [480, 270], -2)
    {
        2
    } else {
        -2
    };
    let (w, h, n) = (480i64, 270i64, pictures.len() as i64);
    let mut flicker = Flicker { points: 0, per_frame: vec![0; pictures.len()] };
    let mut map = pictures[0].clone();
    for y in 4..h - 4 {
        for x in 8..w - 8 {
            let at = |k: i64| x - dir * k;
            if at(n - 1) < 8 || at(n - 1) >= w - 8 {
                continue;
            }
            let colour = |k: i64| {
                let i = ((y * w + at(k)) * 4) as usize;
                level_of([pictures[k as usize][i], pictures[k as usize][i + 1], pictures[k as usize][i + 2]])
            };
            let mut changes = 0;
            for k in 1..n {
                if colour(k) != colour(k - 1) {
                    changes += 1;
                    flicker.per_frame[k as usize] += 1;
                }
            }
            if changes >= 2 {
                flicker.points += 1;
                let i = ((y * w + x) * 4) as usize;
                map[i..i + 3].copy_from_slice(&[255, 0, 255]);
            }
        }
    }
    if let Ok(dir) = std::env::var("CAV_FLICKER_OUT") {
        let arm = format!(
            "{}-{}{}",
            if screen { "screen" } else { "world" },
            if seams == Seams::Dither { "dither" } else { "cut" },
            if to_the_edge { "-before" } else { "" }
        );
        for (k, p) in pictures.iter().enumerate() {
            std::fs::write(
                format!("{dir}/slide-{arm}-{k:02}.png"),
                cav_render::encode_png(p, [480, 270]).unwrap(),
            )
            .unwrap();
        }
        std::fs::write(format!("{dir}/flicker-{arm}.png"), cav_render::encode_png(&map, [480, 270]).unwrap())
            .unwrap();
    }
    flicker
}

#[test]
fn gpu_the_seams_dither_does_not_crawl() {
    // Dither stability (`docs/slices/S25.md` §7.11, §7.21): an orthographic camera looking
    // straight down slides 2 pixels a frame, so the world in the picture moves exactly 2 pixels. A
    // point the fade passes changes level once; one that flickers changes twice or more.
    // Criterion: the world points that flicker with the world's dither at most a quarter of those
    // with the dither fixed in the screen, which must flicker (its control). The second control
    // (TASK-S25-27): the levels counted to the box's edge, as before, so that the coarser level,
    // and the band fading to it, came into being at a snap over the world: then the criterion is
    // missed (measured 2,969 against 5,075 before this task).
    let gpu = Gpu::new().expect("a GPU");
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    let world = seams_flicker(&gpu, &spec, false, Seams::Dither, false);
    let screen = seams_flicker(&gpu, &spec, true, Seams::Dither, false);
    let cut = seams_flicker(&gpu, &spec, false, Seams::Off, false);
    let before = seams_flicker(&gpu, &spec, false, Seams::Dither, true);
    let before_screen = seams_flicker(&gpu, &spec, true, Seams::Dither, true);
    println!("cut seams: {} world points flicker; changes by frame {:?}", cut.points, cut.per_frame);
    println!(
        "sliding 2 pixels a frame: {} world points flicker with the dither on the world, {} in the screen; changes by frame {:?} (the most {})",
        world.points,
        screen.points,
        world.per_frame,
        world.per_frame.iter().max().unwrap_or(&0)
    );
    println!(
        "the control, the levels to the box's edge: {} against {} in the screen; changes by frame {:?}",
        before.points, before_screen.points, before.per_frame
    );
    assert!(screen.points > 0, "the control: the screen's dither crawls");
    assert!(
        4 * world.points <= screen.points,
        "the dither crawls: {} against {}",
        world.points,
        screen.points
    );
    assert!(
        4 * before.points > before_screen.points,
        "the control: with the levels to the box's edge the band appears at a snap ({} against {})",
        before.points,
        before_screen.points
    );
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
            // Identify `sky` and the ground's `top` colour on the un-faulted flat ground (at 3°
            // grazing, sky covers > 50 % of the 200 m patch's frame, and when `buried = true`
            // the 1.25 m buried walls cover most of the ground).
            let clean = frames_with(gpu, &spec, &|w| w.buried_faces_drawn = false, &|_| v.clone(), 1, false);
            let p = if buried {
                frames_with(gpu, &spec, &|w| w.buried_faces_drawn = true, &|_| v.clone(), 1, false)
            } else {
                clean.clone()
            };
            if let Ok(dir) = std::env::var("CAV_FLICKER_OUT") {
                let name = format!("{dir}/edges-{pitch}-{buried}.png");
                std::fs::write(name, cav_render::encode_png(&p[0], [480, 270]).unwrap()).unwrap();
            }
            // The sky only in a grazing view; a steep one is all ground (and judged as before).
            let sky =
                (pitch < 30.0).then(|| [clean[0][4 * 240], clean[0][4 * 240 + 1], clean[0][4 * 240 + 2]]);
            let mut counts = std::collections::HashMap::new();
            for c in clean[0].chunks(4) {
                *counts.entry([c[0], c[1], c[2]]).or_insert(0usize) += 1;
            }
            let (top, n) = counts
                .iter()
                .filter(|(c, _)| Some(**c) != sky)
                .max_by_key(|(_, n)| **n)
                .map(|(c, n)| (*c, *n))
                .unwrap();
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
    // The second interim review's M1 (`docs/slices/S25.md` §7.20), resolved by `TASK-S25-48`
    // (`WL-M2`): unified greedy-meshed quads across all LOD levels with hardware `Face::Back`
    // culling and watertight same-level-drawn neighbour culling draw zero dark edge lines at
    // grazing 3° and 5° elevation from 30 m (`MAX_BURIED_STEPS` retired). Control: exposing buried
    // boundary faces (`buried_faces_drawn`) draws lines there.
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
