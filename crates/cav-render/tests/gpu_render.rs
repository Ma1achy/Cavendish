//! GPU tier: the renderer draws what the camera maths says, on the local adapter.
//! Every test here has `gpu_` in its name, which is how `cargo xtask gpu` finds it.

use cav_core::Vec3;
use cav_gpu::Gpu;
use cav_render::{BACKGROUND_SRGB, Camera, Frame, PAPER_SRGB, Renderer, tower_srgb};
use cav_sim::{DrawStyle, NamedView, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [800, 600];

struct Picture {
    rgba: Vec<u8>,
}

impl Picture {
    fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * SIZE[0] + x) * 4) as usize;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2]]
    }

    /// Whether any pixel within `reach` of `(x, y)` is within `tolerance` of `colour` per channel.
    fn has_near(&self, at: [f64; 2], reach: i64, colour: [u8; 3], tolerance: u8) -> bool {
        let (cx, cy) = (at[0].round() as i64, at[1].round() as i64);
        (-reach..=reach).any(|dy| {
            (-reach..=reach).any(|dx| {
                let (x, y) = (cx + dx, cy + dy);
                x >= 0
                    && y >= 0
                    && x < i64::from(SIZE[0])
                    && y < i64::from(SIZE[1])
                    && close(self.at(x as u32, y as u32), colour, tolerance)
            })
        })
    }

    /// The first and last rows that hold a pixel of `colour`.
    fn rows_of(&self, colour: [u8; 3], tolerance: u8) -> Option<(u32, u32)> {
        let rows: Vec<u32> =
            (0..SIZE[1]).filter(|&y| (0..SIZE[0]).any(|x| close(self.at(x, y), colour, tolerance))).collect();
        Some((*rows.first()?, *rows.last()?))
    }

    /// The fraction of pixels in rows `from..to` that are not the background.
    fn drawn_fraction(&self, rows: std::ops::Range<u32>, background: [u8; 3]) -> f64 {
        let total = f64::from(rows.len() as u32 * SIZE[0]);
        let drawn = rows
            .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
            .filter(|&(x, y)| !close(self.at(x, y), background, 1))
            .count();
        drawn as f64 / total
    }
}

fn close(a: [u8; 3], b: [u8; 3], tolerance: u8) -> bool {
    (0..3).all(|i| a[i].abs_diff(b[i]) <= tolerance)
}

fn setup() -> (Gpu, Renderer) {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    (gpu, renderer)
}

fn render(gpu: &Gpu, renderer: &Renderer, scene: &SceneSpec, view: &ViewSpec) -> Picture {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: cav_sim::PaneContent::Scene,
        span: None,
        voxels: None,
        world: None,
        lod: None,
    };
    Picture { rgba: renderer.render_rgba(gpu, frame, SIZE).expect("render") }
}

fn camera(view: &ViewSpec) -> Camera {
    Camera::new(view, f64::from(SIZE[0]) / f64::from(SIZE[1]))
}

/// A point on tower `n`'s baseline, `height` metres up.
fn on_tower(scene: &SceneSpec, n: usize, height: f64) -> Vec3 {
    Vec3::from_array(scene.array.towers[n].position) + Vec3::Z * height
}

#[test]
fn gpu_towers_appear_where_the_camera_projects_them() {
    let (gpu, renderer) = setup();
    let scene = SceneSpec::room();
    let framed = |named, projection| ViewSpec::framing(&scene, named, projection, DrawStyle::Flat);
    let views = [
        ("iso", framed(NamedView::Iso, Projection::Perspective)),
        ("iso, orthographic", framed(NamedView::Iso, Projection::Orthographic)),
        ("top", framed(NamedView::Top, Projection::Orthographic)),
        (
            "low from the south-east",
            ViewSpec { yaw: -60.0, pitch: 10.0, ..framed(NamedView::Iso, Projection::Perspective) },
        ),
    ];
    for (name, view) in views {
        let picture = render(&gpu, &renderer, &scene, &view);
        let camera = camera(&view);
        for n in 0..5 {
            // 7.3 m up: above the room, between ticks, so only the tower's own colour is there.
            let pixel = camera.pixel(on_tower(&scene, n, 7.3), SIZE).expect("in front of the camera");
            // Within 2 px, as a distance: not a 5 × 5 box, whose corners are 2.8 px away.
            let off = picture.distance_to(pixel, 8, tower_srgb(n), 8);
            assert!(off <= 2.0, "{name}: tower {} is {off:.2} px from {pixel:?}", n + 1);
            // Control arms: another tower's colour is not there, and 25 px to the side is empty,
            // so a renderer that put the towers elsewhere (or mirrored them) fails.
            assert!(
                !picture.has_near(pixel, 2, tower_srgb((n + 1) % 5), 8),
                "{name}: wrong tower at {pixel:?}"
            );
            let beside = [pixel[0] + 25.0, pixel[1] + 12.0];
            assert!(!picture.has_near(beside, 2, tower_srgb(n), 8), "{name}: tower {} smeared", n + 1);
        }
    }
}

#[test]
fn gpu_void_has_towers_and_no_room() {
    let (gpu, renderer) = setup();
    let room = SceneSpec::room();
    let void = dev::void();
    // The same camera for both, so the pictures differ only by the room.
    let view = ViewSpec::framing(&room, NamedView::Iso, Projection::Perspective, DrawStyle::Flat);
    let with_room = render(&gpu, &renderer, &room, &view);
    let without = render(&gpu, &renderer, &void, &view);
    let camera = camera(&view);
    // The middle of a ceiling edge of the room: an edge line with nothing else near it.
    let edge = camera.pixel(Vec3::new(5.0, 2.5, 3.0), SIZE).unwrap();
    let edge_colour = [0x5a, 0x5a, 0x5a];
    assert!(with_room.has_near(edge, 2, edge_colour, 10), "the room's edge is drawn at {edge:?}");
    assert!(!without.has_near(edge, 4, edge_colour, 60), "the void has no room edge");
    assert!(without.has_near(edge, 0, BACKGROUND_SRGB, 1), "the void is background there");
    // The towers are in both.
    for n in 0..5 {
        let pixel = camera.pixel(on_tower(&room, n, 7.3), SIZE).unwrap();
        assert!(
            with_room.has_near(pixel, 2, tower_srgb(n), 8) && without.has_near(pixel, 2, tower_srgb(n), 8)
        );
    }
    // The void's renderer copes with an empty world: nothing but towers and background above them.
    assert_eq!(without.drawn_fraction(0..40, BACKGROUND_SRGB), 0.0);
}

#[test]
fn gpu_render_is_deterministic() {
    let (gpu, renderer) = setup();
    let scene = dev::infinite_floor();
    let view = ViewSpec::home(&scene);
    let first = render(&gpu, &renderer, &scene, &view);
    let second = render(&gpu, &renderer, &scene, &view);
    assert!(first.rgba == second.rgba, "two renders of the same frame differ");
    // A second renderer on the same device gives the same picture: nothing depends on its history.
    let again = render(&gpu, &Renderer::new(&gpu), &scene, &view);
    assert!(first.rgba == again.rgba);
    // Control: the comparison sees a camera moved by a hundredth of a degree.
    let nudged = ViewSpec { yaw: view.yaw + 0.01, ..view };
    assert!(first.rgba != render(&gpu, &renderer, &scene, &nudged).rgba);
}

#[test]
fn gpu_orthographic_and_perspective_differ_as_expected() {
    let (gpu, renderer) = setup();
    let scene = dev::void();
    // From east-south-east, level with the middle of the towers: no tower hides another, and tower 2
    // (at x = +4) is nearer than tower 3 (at x = −4).
    let mut base = ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Flat);
    (base.yaw, base.pitch) = (-30.0, 0.0);
    base.frame(&scene);
    let height_of = |picture: &Picture, n: usize| {
        let (top, bottom) =
            picture.rows_of(tower_srgb(n), 8).unwrap_or_else(|| panic!("tower {} is not drawn", n + 1));
        f64::from(bottom - top)
    };
    // Orthographic: every tower is the same height on screen, whatever its distance.
    let ortho = render(&gpu, &renderer, &scene, &base);
    let heights: Vec<f64> = (0..5).map(|n| height_of(&ortho, n)).collect();
    for h in &heights {
        assert!((h - heights[0]).abs() <= 2.0, "orthographic heights differ: {heights:?}");
    }
    // Perspective: the nearer tower is taller by the ratio of the distances, as the CPU camera predicts.
    let mut view = ViewSpec { projection: Projection::Perspective, ..base };
    view.frame(&scene);
    let persp = render(&gpu, &renderer, &scene, &view);
    let camera = camera(&view);
    let predicted = |n: usize| {
        let (foot, head) = (
            camera.pixel(on_tower(&scene, n, 0.0), SIZE).unwrap(),
            camera.pixel(on_tower(&scene, n, scene.array.instrument.tower_height), SIZE).unwrap(),
        );
        foot[1] - head[1]
    };
    let (near, far) = (1, 2); // tower 2 at x = +4, tower 3 at x = −4
    let measured_ratio = height_of(&persp, near) / height_of(&persp, far);
    let predicted_ratio = predicted(near) / predicted(far);
    assert!(predicted_ratio > 1.15, "the test's geometry separates the towers: {predicted_ratio}");
    assert!(
        (measured_ratio / predicted_ratio - 1.0).abs() < 0.03,
        "perspective ratio {measured_ratio:.4}, predicted {predicted_ratio:.4}"
    );
    // Control: the orthographic picture does not show that ratio.
    assert!((height_of(&ortho, near) / height_of(&ortho, far) - 1.0).abs() < 0.02);
}

#[test]
fn gpu_every_style_is_distinct_and_paper_is_cream() {
    let (gpu, renderer) = setup();
    let scene = SceneSpec::room();
    let pictures: Vec<(DrawStyle, Picture)> = DrawStyle::ALL
        .into_iter()
        .map(|style| {
            let view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, style);
            (style, render(&gpu, &renderer, &scene, &view))
        })
        .collect();
    for (i, (a, picture_a)) in pictures.iter().enumerate() {
        for (b, picture_b) in &pictures[i + 1..] {
            assert!(picture_a.rgba != picture_b.rgba, "{a:?} and {b:?} draw the same picture");
        }
    }
    let of = |style: DrawStyle| &pictures.iter().find(|(s, _)| *s == style).unwrap().1;
    // The corner of the picture is background: cream paper, near-black otherwise.
    assert!(close(of(DrawStyle::Paper).at(2, 2), PAPER_SRGB, 1), "{:?}", of(DrawStyle::Paper).at(2, 2));
    for style in [DrawStyle::Shaded, DrawStyle::Flat, DrawStyle::XRay, DrawStyle::Wireframe] {
        assert!(close(of(style).at(2, 2), BACKGROUND_SRGB, 1), "{style:?}: {:?}", of(style).at(2, 2));
    }
    // Wireframe has no filled surfaces, so it draws fewer pixels than flat.
    let all = 0..SIZE[1];
    let (wire, flat) = (
        of(DrawStyle::Wireframe).drawn_fraction(all.clone(), BACKGROUND_SRGB),
        of(DrawStyle::Flat).drawn_fraction(all.clone(), BACKGROUND_SRGB),
    );
    assert!(wire > 0.005 && wire < 0.6 * flat, "wireframe {wire:.4}, flat {flat:.4}");
    // Paper is ink on cream: nothing on it is lighter than the paper, and something is dark.
    let paper = of(DrawStyle::Paper);
    let mut darkest = 255u8;
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let [r, g, b] = paper.at(x, y);
            assert!(r <= PAPER_SRGB[0] + 1 && g <= PAPER_SRGB[1] + 1 && b <= PAPER_SRGB[2] + 1);
            darkest = darkest.min(g);
        }
    }
    assert!(darkest < 0x60, "paper has ink: darkest green channel {darkest}");
    // Shaded differs from flat here; what shading must do is `gpu_shading_follows_the_light`.
    assert!(of(DrawStyle::Shaded).rgba != of(DrawStyle::Flat).rgba);
}

#[test]
fn gpu_infinite_floor_reaches_the_horizon() {
    let (gpu, renderer) = setup();
    let floor = dev::infinite_floor();
    let void = dev::void();
    // Low over the ground, looking north-west: the horizon crosses the picture.
    let view = ViewSpec {
        pitch: 8.0,
        ..ViewSpec::framing(&floor, NamedView::Iso, Projection::Perspective, DrawStyle::Flat)
    };
    let camera = camera(&view);
    // The horizon is where a ground point very far ahead projects to.
    let ahead = Vec3::new(camera.forward.x, camera.forward.y, 0.0).normalised();
    let far_point = camera.origin + ahead * 1.0e6 - Vec3::Z * camera.origin.z;
    let horizon = camera.pixel(far_point, SIZE).unwrap()[1].round() as u32;
    assert!(horizon > 60 && horizon < SIZE[1] - 200, "the horizon is in the picture: row {horizon}");

    let with_floor = render(&gpu, &renderer, &floor, &view);
    let without = render(&gpu, &renderer, &void, &view);
    // Below the horizon the floor fills the picture from edge to edge...
    let low = (horizon + 80)..SIZE[1];
    assert!(with_floor.drawn_fraction(low.clone(), BACKGROUND_SRGB) > 0.98);
    // ...including the picture's bottom corners, which a finite quad around the array would miss.
    for x in [0, SIZE[0] - 1] {
        assert!(
            !close(with_floor.at(x, SIZE[1] - 1), BACKGROUND_SRGB, 1),
            "the floor does not reach x = {x}"
        );
    }
    // Above the horizon there is no floor: the sky is background apart from the towers.
    let sky = 0..horizon.saturating_sub(40);
    assert!(with_floor.drawn_fraction(sky.clone(), BACKGROUND_SRGB) < 0.02);
    // Control: the void, from the same camera, has nothing below the horizon but the towers.
    assert!(without.drawn_fraction(low, BACKGROUND_SRGB) < 0.02);
    // The grid has lines: the floor is not one flat colour.
    let row = SIZE[1] - 30;
    let distinct: std::collections::HashSet<[u8; 3]> = (0..SIZE[0]).map(|x| with_floor.at(x, row)).collect();
    assert!(distinct.len() > 3, "the floor shows a grid: {} colours on a row", distinct.len());
}

impl Picture {
    /// The distance in pixels from `at` to the nearest pixel within `tolerance` of `colour`,
    /// looking no further than `reach` pixels; infinite if there is none.
    fn distance_to(&self, at: [f64; 2], reach: i64, colour: [u8; 3], tolerance: u8) -> f64 {
        let (cx, cy) = (at[0].round() as i64, at[1].round() as i64);
        let mut nearest = f64::INFINITY;
        for y in (cy - reach).max(0)..=(cy + reach).min(i64::from(SIZE[1]) - 1) {
            for x in (cx - reach).max(0)..=(cx + reach).min(i64::from(SIZE[0]) - 1) {
                if close(self.at(x as u32, y as u32), colour, tolerance) {
                    // Pixel centres are at half-integers.
                    let (dx, dy) = (x as f64 + 0.5 - at[0], y as f64 + 0.5 - at[1]);
                    nearest = nearest.min(dx.hypot(dy));
                }
            }
        }
        nearest
    }
}

cav_validate::case! {
    test: validation_gpu_towers_at_projected_pixels,
    name: "render.gpu_projection",
    subsystem: "render",
    slice: "S0",
    reference: ClosedForm,
    against: "the f64 camera's projection of a point on each tower; distance to the centre of the nearest pixel of that tower's colour, worst over five towers and four views. The measure resolves no finer than half a pixel's diagonal, 0.71 px",
    unit: Pixels,
    tolerance: 2.0,
    measure: {
        let (gpu, renderer) = setup();
        let scene = SceneSpec::room();
        let framed = |named, projection| ViewSpec::framing(&scene, named, projection, DrawStyle::Flat);
        let views = [
            framed(NamedView::Iso, Projection::Perspective),
            framed(NamedView::Iso, Projection::Orthographic),
            framed(NamedView::Top, Projection::Orthographic),
            ViewSpec { yaw: -60.0, pitch: 10.0, ..framed(NamedView::Iso, Projection::Perspective) },
        ];
        let mut worst = 0f64;
        for view in &views {
            let picture = render(&gpu, &renderer, &scene, view);
            let camera = camera(view);
            for n in 0..5 {
                let pixel = camera.pixel(on_tower(&scene, n, 7.3), SIZE).expect("in front of the camera");
                worst = worst.max(picture.distance_to(pixel, 12, tower_srgb(n), 8));
            }
        }
        cav_validate::Measured::Error(worst)
    },
}

cav_validate::case! {
    test: validation_gpu_render_is_deterministic,
    name: "render.gpu_determinism",
    subsystem: "render",
    slice: "S0",
    reference: Exact,
    against: "the same frame drawn twice, and by a second renderer on the same device; bytes that differ",
    unit: Count,
    tolerance: 0.0,
    measure: {
        let (gpu, renderer) = setup();
        let scene = dev::infinite_floor();
        let view = ViewSpec::home(&scene);
        let first = render(&gpu, &renderer, &scene, &view);
        let second = render(&gpu, &renderer, &scene, &view);
        let third = render(&gpu, &Renderer::new(&gpu), &scene, &view);
        let differing = |other: &Picture| first.rgba.iter().zip(&other.rgba).filter(|(a, b)| a != b).count();
        cav_validate::Measured::Error((differing(&second) + differing(&third)) as f64)
    },
}

cav_validate::case! {
    test: validation_gpu_perspective_ratio,
    name: "render.gpu_perspective_ratio",
    subsystem: "render",
    slice: "S0",
    reference: ClosedForm,
    against: "the ratio of the on-screen heights of a near and a far tower, as the f64 camera predicts it",
    unit: Relative,
    tolerance: 0.03,
    measure: {
        let (gpu, renderer) = setup();
        let scene = dev::void();
        let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Flat);
        (view.yaw, view.pitch) = (-30.0, 0.0);
        view.frame(&scene);
        let picture = render(&gpu, &renderer, &scene, &view);
        let camera = camera(&view);
        let measured = |n: usize| {
            let (top, bottom) = picture.rows_of(tower_srgb(n), 8).expect("the tower is drawn");
            f64::from(bottom - top)
        };
        let predicted = |n: usize| {
            let foot = camera.pixel(on_tower(&scene, n, 0.0), SIZE).unwrap();
            let head = camera.pixel(on_tower(&scene, n, scene.array.instrument.tower_height), SIZE).unwrap();
            foot[1] - head[1]
        };
        let (near, far) = (1, 2);
        cav_validate::Measured::Error(((measured(near) / measured(far)) / (predicted(near) / predicted(far)) - 1.0).abs())
    },
}

/// A scene with every range of the spec at its limit: a thousand towers a kilometre tall in a
/// ten-kilometre room, a thousand kilometres from the origin.
fn largest_scene() -> SceneSpec {
    use cav_sim::spec::limits;
    let mut scene = SceneSpec::room();
    scene.array.instrument.tower_height = limits::TOWER_HEIGHT;
    scene.array.instrument.ifo_separation = 500.0;
    let corner = limits::POSITION - limits::ROOM_SIZE;
    scene.array.towers = (0..limits::TOWERS)
        .map(|n| cav_sim::TowerSpec::at(&format!("t{n}"), [corner + 5.0 * n as f64, corner + 100.0, corner]))
        .collect();
    let room = scene.room.as_mut().unwrap();
    (room.origin, room.size) = ([corner; 3], [limits::ROOM_SIZE; 3]);
    scene.floor = Some(cav_sim::FloorSpec {
        friction: None,
        restitution: None,
        height: corner,
        kind: cav_sim::FloorKind::HalfSpace,
        density: 2400.0,
        gradient: None,
    });
    scene.validate().expect("the largest scene is a valid one");
    scene
}

#[test]
fn gpu_the_largest_valid_scene_renders() {
    let (gpu, renderer) = setup();
    let scene = largest_scene();
    let started = std::time::Instant::now();
    for (named, projection) in
        [(NamedView::Iso, Projection::Perspective), (NamedView::Top, Projection::Orthographic)]
    {
        let view = ViewSpec::framing(&scene, named, projection, DrawStyle::Shaded);
        let frame = Frame {
            scene: &scene,
            view: &view,
            highlight: Some(cav_sim::Target::Tower(500)),
            time: cav_core::time::Time::ZERO,
            content: cav_sim::PaneContent::Scene,
            span: None,
            voxels: None,
            world: None,
            lod: None,
        };
        let rgba = renderer.render_rgba(&gpu, frame, SIZE).expect("the largest valid scene must draw");
        let picture = Picture { rgba };
        // Something was drawn, and it is a picture rather than one flat colour. (The scene has an
        // infinite floor, so from above there may be no background left at all.)
        assert!(picture.drawn_fraction(0..SIZE[1], BACKGROUND_SRGB) > 0.01, "{named:?}: nothing is drawn");
        let colours: std::collections::HashSet<[u8; 3]> = (0..SIZE[1])
            .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
            .map(|(x, y)| picture.at(x, y))
            .collect();
        assert!(colours.len() > 8, "{named:?}: only {} colours", colours.len());
    }
    // Bounded work: the counts are capped (`marks_are_counted_and_capped`), which is what bounds
    // it; the time is printed, not asserted, since a busy machine is not a failing renderer.
    // (nextest's watchdog kills a test that hangs.)
    eprintln!("the largest valid scene drew from seven directions in {:?}", started.elapsed());
    // Control: the same code path refuses a scene outside the ranges before anything is built.
    let mut beyond = scene;
    beyond.array.instrument.tower_height = 3.0e6;
    assert!(beyond.validate().is_err());
}

/// An sRGB byte as linear light, 0 to 1.
fn linear(byte: u8) -> f64 {
    let c = f64::from(byte) / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// The void with only the towers at the given ground positions, in that order.
fn towers_at(positions: &[[f64; 2]]) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = positions
        .iter()
        .enumerate()
        .map(|(n, p)| cav_sim::TowerSpec::at(&format!("tower {}", n + 1), [p[0], p[1], 0.0]))
        .collect();
    scene
}

#[test]
fn gpu_xray_adds_what_is_behind_and_flat_hides_it() {
    let (gpu, renderer) = setup();
    // Seen from the south, one tower stands straight behind the other.
    let (near, far) = ([0.0, -4.0], [0.0, 4.0]);
    let both = towers_at(&[near, far]);
    let pixel_in = |scene: &SceneSpec, style: DrawStyle| {
        // The same camera for every scene: framed on the pair.
        let view = ViewSpec::framing(&both, NamedView::South, Projection::Orthographic, style);
        let at = camera(&view).pixel(on_tower(&both, 0, 7.3), SIZE).unwrap();
        render(&gpu, &renderer, scene, &view).at(at[0].round() as u32, at[1].round() as u32)
    };
    // Each order of drawing: the near tower first, and the far one first. With a depth test,
    // which of the two is hidden depends on the order; without one, neither is.
    for (first, second) in [(near, far), (far, near)] {
        let pair = towers_at(&[first, second]);
        let alone_first = towers_at(&[first]);
        let together = pixel_in(&pair, DrawStyle::XRay);
        let a = pixel_in(&alone_first, DrawStyle::XRay);
        // The second tower alone is drawn in the first tower's colour (colours go by index), so
        // take its light from the pair's second colour by drawing it second behind nothing:
        // a pair whose first tower is far off to the side.
        let aside = towers_at(&[[30.0, 0.0], second]);
        let b = pixel_in(&aside, DrawStyle::XRay);
        let background = linear(BACKGROUND_SRGB[0]);
        for channel in 0..3 {
            // Additive, depth off: the light of both towers, less the background counted twice.
            let expected = linear(a[channel]) + linear(b[channel]) - background;
            if expected < 0.95 {
                let found = linear(together[channel]);
                assert!(
                    (found - expected).abs() < 0.02,
                    "x-ray, channel {channel}: {found:.3} is not the sum {expected:.3} of the two towers"
                );
                assert!(
                    found > linear(a[channel]) + 0.005 && found > linear(b[channel]) + 0.005,
                    "and it is more than either"
                );
            }
        }
        // Control: with depth (flat), the same pixel is the nearer tower alone, whichever was drawn first.
        let nearer_index = if first == near { 0 } else { 1 };
        let flat = pixel_in(&pair, DrawStyle::Flat);
        assert!(
            close(flat, tower_srgb(nearer_index), 8),
            "flat: {flat:?} should be the nearer tower's colour"
        );
    }
}

#[test]
fn gpu_shading_follows_the_light() {
    let (gpu, renderer) = setup();
    let scene = dev::void();
    // Close on the upper launch-point sphere of tower 1, from the south: it fills a fifth of the picture.
    let sphere = on_tower(&scene, 0, scene.array.instrument.ifo_separation);
    let view = |style| ViewSpec {
        target: sphere.to_array(),
        yaw: -90.0,
        pitch: 0.0,
        distance: 1.0,
        projection: Projection::Perspective,
        style,
        colour: Default::default(),
        overlay: Default::default(),
        section: None,
        hidden: Vec::new(),
        body_draw: Default::default(),
        lod_view: Default::default(),
        seams: Default::default(),
        look: Default::default(),
    };
    let camera = camera(&view(DrawStyle::Shaded));
    // Two points on the sphere's face, half its radius out along each axis: up and to the west (towards the key
    // light, which comes from the south-west and above), and down and to the east (away from it).
    let lit = camera.pixel(sphere + Vec3::new(-0.08, 0.0, 0.08), SIZE).unwrap();
    let unlit = camera.pixel(sphere + Vec3::new(0.08, 0.0, -0.08), SIZE).unwrap();
    assert!((lit[0] - unlit[0]).abs() > 40.0, "the two samples are well apart on screen");
    let sample = |picture: &Picture, at: [f64; 2]| picture.at(at[0].round() as u32, at[1].round() as u32);
    let shaded = render(&gpu, &renderer, &scene, &view(DrawStyle::Shaded));
    let flat = render(&gpu, &renderer, &scene, &view(DrawStyle::Flat));
    let (bright, dark) = (sample(&shaded, lit), sample(&shaded, unlit));
    // The side facing the light is clearly brighter; a constant "lighting" would make them equal.
    assert!(
        i32::from(bright[1]) - i32::from(dark[1]) > 30,
        "shaded: towards the light {bright:?}, away from it {dark:?}"
    );
    // Both are the tower's hue: red over green over blue, as its colour is.
    for pixel in [bright, dark] {
        assert!(pixel[0] > pixel[1] && pixel[1] > pixel[2], "{pixel:?} is not the tower's colour, shaded");
    }
    // Control: flat is unlit. The same two points are the same colour, the tower's own.
    let (a, b) = (sample(&flat, lit), sample(&flat, unlit));
    assert!(close(a, b, 1) && close(a, tower_srgb(0), 2), "flat: {a:?} and {b:?}");
}

cav_validate::case! {
    test: validation_gpu_picture_is_the_same_10_km_from_the_origin,
    name: "render.gpu_local_frame_at_10_km",
    subsystem: "render",
    slice: "S0",
    reference: Exact,
    against: "end to end on the GPU: the infinite-floor scene moved by (10000, -7000, 300) m, camera and all, against the same scene at the origin; bytes of the picture that differ",
    unit: Count,
    tolerance: 0.0,
    measure: {
        let (gpu, renderer) = setup();
        let shift = [10_000.0, -7_000.0, 300.0];
        let at_origin = dev::infinite_floor();
        let mut far = at_origin.clone();
        for tower in &mut far.array.towers {
            for axis in 0..3 {
                tower.position[axis] += shift[axis];
            }
        }
        far.floor.as_mut().unwrap().height += shift[2];
        let view = ViewSpec { pitch: 12.0, ..ViewSpec::home(&at_origin) };
        let mut moved = view.clone();
        for axis in 0..3 {
            moved.target[axis] += shift[axis];
        }
        let a = render(&gpu, &renderer, &at_origin, &view);
        let b = render(&gpu, &renderer, &far, &moved);
        cav_validate::Measured::Error(a.rgba.iter().zip(&b.rgba).filter(|(x, y)| x != y).count() as f64)
    },
}

#[test]
fn gpu_a_body_appears_at_its_projected_pixel() {
    let (gpu, renderer) = setup();
    // The pass, flat (unshaded, so the body's colour is its own), looked at square-on from the south.
    let scene = dev::pass();
    let view = ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Flat);
    let cam = camera(&view);
    let centre = |time: f64| cam.pixel(Vec3::new(10.0, 0.0, -10.0 + 2.5 * time), SIZE).expect("in front");
    let at = |time: f64| {
        let frame = Frame {
            scene: &scene,
            view: &view,
            highlight: None,
            time: cav_core::time::Time::from_seconds(time),
            content: cav_sim::PaneContent::Scene,
            span: None,
            voxels: None,
            world: None,
            lod: None,
        };
        Picture { rgba: renderer.render_rgba(&gpu, frame, SIZE).expect("render") }
    };
    for time in [1.0, 5.0, 9.0] {
        let picture = at(time);
        let here = centre(time);
        assert!(
            picture.has_near(here, 2, cav_render::BODY_SRGB, 6),
            "t = {time}: no body within 2 px of {here:?}; the pixel there is {:?}",
            picture.at(here[0] as u32, here[1] as u32)
        );
    }
    // Control: the body is where it is at that time and not where it was. At 9 s nothing of its
    // colour is left where it stood at 1 s (the trail there is a thin line of another colour).
    let late = at(9.0);
    assert!(!late.has_near(centre(1.0), 2, cav_render::BODY_SRGB, 6));
    assert!((centre(9.0)[1] - centre(1.0)[1]).abs() > 50.0, "the two places are well apart in the picture");
}

#[test]
fn gpu_a_world_s_base_is_drawn() {
    // TASK-S5-13: a planet's curved grid and a plane's ground are in the picture where the camera
    // puts them; the same scenes as patches have neither.
    let (gpu, renderer) = setup();
    let planet = dev::planet();
    let mut patch = planet.clone();
    patch.world.as_mut().unwrap().base = cav_sim::world::BaseSpec::Patch;
    let view = ViewSpec {
        distance: 120.0,
        ..ViewSpec::framing(&planet, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded)
    };
    let (with, without) = (render(&gpu, &renderer, &planet, &view), render(&gpu, &renderer, &patch, &view));
    let camera = camera(&view);
    // Where a circle of latitude crosses a meridian, 50 m out along each of four meridians.
    let mut seen = 0;
    for m in [0u32, 6, 12, 18] {
        let phi = std::f64::consts::TAU * f64::from(m) / f64::from(cav_render::scene::PLANET_MERIDIANS);
        let Some(pixel) = camera.pixel(cav_render::scene::on_planet(2.0e4, 50.0, phi), SIZE) else {
            continue;
        };
        if pixel[0] < 2.0
            || pixel[1] < 2.0
            || pixel[0] > f64::from(SIZE[0]) - 3.0
            || pixel[1] > f64::from(SIZE[1]) - 3.0
        {
            continue;
        }
        let drawn = |p: &Picture| {
            (-2i64..=2).any(|dy| {
                (-2i64..=2).any(|dx| {
                    !close(
                        p.at((pixel[0] as i64 + dx) as u32, (pixel[1] as i64 + dy) as u32),
                        BACKGROUND_SRGB,
                        2,
                    )
                })
            })
        };
        assert!(drawn(&with), "the planet's grid at {pixel:?}");
        assert!(!drawn(&without), "the patch has no grid at {pixel:?}");
        seen += 1;
    }
    assert!(seen >= 2, "the crossings are in the picture: {seen}");
    // The plane: its ground fills the picture's lower rows; the patch's leaves them background.
    let plane = dev::plane();
    let mut flat = plane.clone();
    flat.world.as_mut().unwrap().base = cav_sim::world::BaseSpec::Patch;
    let view = ViewSpec::framing(&plane, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    let rows = SIZE[1] - 40..SIZE[1];
    let (on, off) = (render(&gpu, &renderer, &plane, &view), render(&gpu, &renderer, &flat, &view));
    assert!(
        on.drawn_fraction(rows.clone(), BACKGROUND_SRGB) > 0.9,
        "{}",
        on.drawn_fraction(rows.clone(), BACKGROUND_SRGB)
    );
    assert!(off.drawn_fraction(rows, BACKGROUND_SRGB) < 0.2);
}

#[test]
fn gpu_wl_r1_reversed_z_precision_and_zero_z_fighting() {
    // WL-R1 GPU exit (`docs/research/world-lod-and-town.md` §4.1, §6):
    // 1. Infinite Reversed-Z precision to 5 km: two voxel slabs whose front faces sit at
    //    `y = 5,000.00 m` (red) and `y = 5,000.05 m` (`5 cm` behind, blue) seen with `near = 0.02 m`
    //    have `0` z-fighting / wrong-layer pixels in BOTH draw orders, and `resolved_depth()` reads
    //    back `0.0` on sky and `near / z` (`> 0.0`) on the 5 km surface.
    // 2. Reversed-Z orthographic occlusion: nearer slab occludes farther slab in both draw orders
    //    with `resolved_depth(near) > resolved_depth(far) > 0.0`.
    // 3. Behind-camera thick-line near clipping (`vs_line`, `a.w - a.z < 0`): wireframe room edges
    //    straddling `y = -20 m .. +20 m` clip cleanly at `near` without inversion, while a wireframe
    //    room wholly behind the eye (`y = -25 m .. -10 m`) draws `0` pixels.
    // 4. Conservative `min` 4× MSAA depth resolve: antialiased silhouette pixels partially covering
    //    sky resolve `resolved_depth == 0.0` (preserving sky samples for hole/Hi-Z checks).
    // 5. Paired GPU controls:
    //    - Control A1: Forward-Z `Mat4` (`near = 0.02 m, far = 6,000 m`, `LessEqual`, clear `1.0`)
    //      collapses `5,000.00 m` and `5,000.05 m` to the same `f32` depth (`1 ULP = 74.5 m`),
    //      letting the `5 cm`-farther blue quad overwrite 100 % of the nearer red quad.
    //    - Control A2: Coplanar quads at `5 km` cleanly resolve with positive `reversed_z_depth_bias`
    //      (`+2`), whereas negated `reversed_z_depth_bias(-2, ...)` pushes the overlay behind (`0` px).
    //    - Control B: Un-reversed Forward-Z orthographic matrix under `GreaterEqual` inverts depth
    //      order so the farther quad overwrites the nearer quad.
    use std::sync::Arc;

    use cav_core::Mat4;
    use cav_gpu::wgpu::{self, util::DeviceExt};
    use cav_render::{COLOUR_FORMAT, PaneTarget, reversed_z_depth_bias};
    use cav_sim::voxel_view::{Colouring, LeafField, Overlay, voxel_frame};
    use cav_sim::{BodySpec, MaterialSpec, Motion, Orientation, ShapeKind, ShapeSpec};

    let (gpu, renderer_4x) = setup();
    let renderer_1x = Renderer::with_samples(&gpu, 1);
    let target_1x = PaneTarget::with_samples(&gpu, SIZE, 1);

    // ---- 1. End-to-end Renderer at 5 km (`near = 0.02 m`, 5 cm separation, both draw orders) ----
    let slab_shape = |mat_name: &str, width: f64, thick: f64, pitch: f64| {
        let mut s = ShapeSpec::new(ShapeKind::Cuboid { size: [width, thick, width] }, pitch, 1);
        s.material = Some(mat_name.into());
        s
    };
    let materials = vec![
        MaterialSpec::plain("red_slab", 2000.0, "#e03030"),
        MaterialSpec::plain("blue_slab", 2000.0, "#2060e0"),
    ];
    let make_slabs_scene =
        |front_first: bool, y_front: f64, y_back: f64, width: f64, thick: f64, pitch: f64| {
            let mut s = dev::void();
            s.array.towers.clear();
            s.materials = materials.clone();
            let red = BodySpec::shaped(
                "front",
                1.0,
                slab_shape("red_slab", width, thick, pitch),
                Motion::Static { position: [0.0, y_front + 0.5 * thick, 0.0] },
            );
            let blue = BodySpec::shaped(
                "back",
                1.0,
                slab_shape("blue_slab", width, thick, pitch),
                Motion::Static { position: [0.0, y_back + 0.5 * thick, 0.0] },
            );
            s.bodies = if front_first { vec![red, blue] } else { vec![blue, red] };
            s
        };
    let draw_vox_1x = |scene: &SceneSpec, view: &ViewSpec| -> (Vec<u8>, Vec<f32>) {
        let trees: Vec<_> = scene
            .bodies
            .iter()
            .map(|b| b.shape.as_ref().map(|sh| Arc::new(sh.tree(b.mass, &scene.materials).unwrap())))
            .collect();
        let vox = voxel_frame(
            scene,
            &trees,
            Colouring { field: LeafField::Material, tower: 0 },
            Overlay::default(),
            0.0,
        );
        let f = Frame {
            scene,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: cav_sim::PaneContent::Scene,
            span: None,
            voxels: Some(&vox),
            world: None,
            lod: None,
        };
        renderer_1x.draw_complete(&gpu, &target_1x, f).unwrap();
        renderer_1x.resolve_depth(&gpu, &target_1x);
        let rgba = gpu.read_rgba8(target_1x.texture()).unwrap();
        let depth = gpu.read_r32float(target_1x.resolved_depth()).unwrap();
        (rgba, depth)
    };

    let mut view_5km =
        ViewSpec::framing(&dev::void(), NamedView::South, Projection::Perspective, DrawStyle::Flat);
    view_5km.target = [0.0, 1.0, 0.0];
    view_5km.distance = 1.0; // eye at (0, 0, 0) looking +Y, `near = 0.02 m`
    view_5km.colour.field = LeafField::Material;

    let count_red_blue = |rgba: &[u8]| -> (usize, usize) {
        let (mut red, mut blue) = (0usize, 0usize);
        for px in rgba.as_chunks::<4>().0 {
            if px[0] > 180 && px[2] < 80 {
                red += 1;
            } else if px[2] > 180 && px[0] < 80 {
                blue += 1;
            }
        }
        (red, blue)
    };

    for front_first in [true, false] {
        let s5km = make_slabs_scene(front_first, 5_000.00, 5_000.05, 320.0, 20.0, 20.0);
        let (rgba, depth) = draw_vox_1x(&s5km, &view_5km);
        let (red_px, blue_px) = count_red_blue(&rgba);
        assert!(red_px >= 1_500, "front_first={front_first}: expected >= 1,500 red px at 5 km, got {red_px}");
        assert_eq!(blue_px, 0, "front_first={front_first}: {blue_px} z-fighting blue pixels at 5 km!");
        assert_eq!(depth[(2 * SIZE[0] + 2) as usize], 0.0, "sky clears to 0.0 in Reversed-Z");
        let centre_d = depth[((SIZE[1] / 2) * SIZE[0] + (SIZE[0] / 2)) as usize];
        let want_d = (0.02 / 5_000.0) as f32;
        assert!(
            centre_d > 0.0 && (centre_d - want_d).abs() < 2.0e-8,
            "5 km resolved depth {centre_d:e} != {want_d:e}"
        );
    }

    // ---- 2. End-to-end Reversed-Z Orthographic Occlusion & Depth Ordering ----
    let mut ortho_view = view_5km.clone();
    ortho_view.projection = Projection::Orthographic;
    ortho_view.target = [0.0, 30.0, 0.0];
    ortho_view.distance = 15.0;
    for front_first in [true, false] {
        let s_ortho = make_slabs_scene(front_first, 20.0, 40.0, 8.0, 2.0, 1.0);
        let (rgba, _) = draw_vox_1x(&s_ortho, &ortho_view);
        let (red_px, blue_px) = count_red_blue(&rgba);
        assert!(
            red_px >= 2_000 && blue_px == 0,
            "ortho front_first={front_first}: red={red_px}, blue={blue_px}"
        );
    }
    let mut side_by_side = make_slabs_scene(true, 20.0, 40.0, 4.0, 2.0, 1.0);
    side_by_side.bodies[0].motion = Motion::Static { position: [-4.0, 21.0, 0.0] };
    side_by_side.bodies[1].motion = Motion::Static { position: [4.0, 41.0, 0.0] };
    let (_, ortho_depth) = draw_vox_1x(&side_by_side, &ortho_view);
    let ortho_cam = Camera::new(&ortho_view, f64::from(SIZE[0]) / f64::from(SIZE[1]));
    let px_near = ortho_cam.pixel(Vec3::new(-4.0, 20.0, 0.0), SIZE).unwrap();
    let px_far = ortho_cam.pixel(Vec3::new(4.0, 40.0, 0.0), SIZE).unwrap();
    let d_ortho_near = ortho_depth[(px_near[1] as u32 * SIZE[0] + px_near[0] as u32) as usize];
    let d_ortho_far = ortho_depth[(px_far[1] as u32 * SIZE[0] + px_far[0] as u32) as usize];
    assert!(
        d_ortho_near > d_ortho_far && d_ortho_far > 0.0,
        "Reversed-Z ortho depth order broken: near={d_ortho_near}, far={d_ortho_far}"
    );

    // ---- 3. Behind-Camera Thick-Line Clipping (`vs_line` `a.w - a.z < 0`) ----
    let mut wire_view = view_5km.clone();
    wire_view.style = DrawStyle::Wireframe;
    let mut straddling_room = dev::void();
    straddling_room.array.towers.clear();
    straddling_room.room = Some(cav_sim::RoomSpec { origin: [-2.0, -20.0, -2.0], size: [4.0, 40.0, 4.0] });
    let straddling_pic = render(&gpu, &renderer_4x, &straddling_room, &wire_view);
    assert!(
        straddling_pic.drawn_fraction(0..SIZE[1], BACKGROUND_SRGB) > 0.002,
        "straddling behind-camera room lines failed to clip and draw"
    );
    let mut behind_room = straddling_room.clone();
    behind_room.room = Some(cav_sim::RoomSpec { origin: [-2.0, -25.0, -2.0], size: [4.0, 15.0, 4.0] });
    let behind_pic = render(&gpu, &renderer_4x, &behind_room, &wire_view);
    assert_eq!(
        behind_pic.drawn_fraction(0..SIZE[1], BACKGROUND_SRGB),
        0.0,
        "behind-camera lines leaked onto the screen"
    );

    // ---- 4. Conservative `min` 4× MSAA Depth Resolve on Silhouette Edges ----
    let target_4x = PaneTarget::new(&gpu, SIZE);
    let mut tilted_scene = dev::void();
    tilted_scene.array.towers.clear();
    tilted_scene.materials = vec![MaterialSpec::plain("red_slab", 2000.0, "#e03030")];
    let mut tilted_body = BodySpec::shaped(
        "tilted",
        1.0,
        slab_shape("red_slab", 6.0, 2.0, 1.0),
        Motion::Static { position: [0.0, 12.0, 0.0] },
    );
    tilted_body.orientation = Some(Orientation::Fixed { axis: [0.0, 1.0, 0.0], angle: 23.0 });
    tilted_scene.bodies = vec![tilted_body];
    let tilted_trees: Vec<_> = tilted_scene
        .bodies
        .iter()
        .map(|b| b.shape.as_ref().map(|sh| Arc::new(sh.tree(b.mass, &tilted_scene.materials).unwrap())))
        .collect();
    let tilted_vox = voxel_frame(
        &tilted_scene,
        &tilted_trees,
        Colouring { field: LeafField::Material, tower: 0 },
        Overlay::default(),
        0.0,
    );
    renderer_4x
        .draw_complete(
            &gpu,
            &target_4x,
            Frame {
                scene: &tilted_scene,
                view: &view_5km,
                highlight: None,
                time: cav_core::time::Time::ZERO,
                content: cav_sim::PaneContent::Scene,
                span: None,
                voxels: Some(&tilted_vox),
                world: None,
                lod: None,
            },
        )
        .unwrap();
    renderer_4x.resolve_depth(&gpu, &target_4x);
    let rgba_4x = gpu.read_rgba8(target_4x.texture()).unwrap();
    let depth_4x = gpu.read_r32float(target_4x.resolved_depth()).unwrap();
    let (mut interior_px, mut silhouette_px) = (0usize, 0usize);
    for (px, &d) in rgba_4x.as_chunks::<4>().0.iter().zip(depth_4x.iter()) {
        let rgb = [px[0], px[1], px[2]];
        if rgb == BACKGROUND_SRGB {
            assert_eq!(d, 0.0, "pure sky pixel resolved non-zero depth {d}");
        } else if px[0] >= 220 {
            interior_px += 1;
            assert!(d > 0.0, "fully covered MSAA pixel resolved sky depth 0.0");
        } else if px[0] > BACKGROUND_SRGB[0] + 15 && px[0] < 190 {
            // Partially-covered 4× MSAA silhouette pixel (1..3 samples body, >= 1 sample sky 0.0):
            // conservative `min` MUST preserve `0.0`!
            silhouette_px += 1;
            assert_eq!(
                d, 0.0,
                "MSAA silhouette pixel (rgb={rgb:?}) did not resolve conservative min 0.0: {d}"
            );
        }
    }
    assert!(
        interior_px >= 2_000 && silhouette_px >= 40,
        "interior={interior_px}, silhouette={silhouette_px}"
    );

    // ---- 5. Deterministic Failing GPU Controls (Forward-Z 5 km, DepthBias Sign, Un-Reversed Ortho) ----
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct RawGlobals {
        view_proj: [[f32; 4]; 4],
        eye_lit: [f32; 4],
        viewport_ground: [f32; 4],
        phase: [f32; 4],
        ground_surface: [f32; 4],
        ground_line: [f32; 4],
        background: [f32; 4],
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct RawVertex {
        pos: [f32; 3],
        normal: [f32; 3],
        colour: [f32; 4],
    }
    let quad_verts = |y: f32, half: f32, rgba: [f32; 4]| -> [RawVertex; 6] {
        let v = |x: f32, z: f32| RawVertex { pos: [x, y, z], normal: [0.0, -1.0, 0.0], colour: rgba };
        [v(-half, -half), v(half, -half), v(half, half), v(-half, -half), v(half, half), v(-half, half)]
    };
    let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("wl-r1 control"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../src/shaders.wgsl").into()),
    });
    let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let make_ctrl_pipe = |compare: wgpu::CompareFunction, bias: wgpu::DepthBiasState| {
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<RawVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(compare),
                stencil: wgpu::StencilState::default(),
                bias,
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOUR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let ctrl_size = [256u32, 256];
    let ctrl_col = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: ctrl_size[0], height: ctrl_size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOUR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let ctrl_depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: ctrl_size[0], height: ctrl_size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let (ctrl_col_view, ctrl_depth_view) = (
        ctrl_col.create_view(&wgpu::TextureViewDescriptor::default()),
        ctrl_depth.create_view(&wgpu::TextureViewDescriptor::default()),
    );

    let run_two_quads = |vp: Mat4,
                         clear_d: f32,
                         p1: &wgpu::RenderPipeline,
                         q1: &[RawVertex; 6],
                         p2: &wgpu::RenderPipeline,
                         q2: &[RawVertex; 6]|
     -> Vec<u8> {
        let g = RawGlobals {
            view_proj: vp.to_f32(),
            eye_lit: [0.0, 0.0, 0.0, 0.0],
            viewport_ground: [256.0, 256.0, 0.0, 1000.0],
            phase: [0.0; 4],
            ground_surface: [0.0; 4],
            ground_line: [0.0; 4],
            background: [0.0, 0.0, 0.0, 1.0],
        };
        let gbuf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&g),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: gbuf.as_entire_binding() }],
        });
        let mut verts = Vec::with_capacity(12);
        verts.extend_from_slice(q1);
        verts.extend_from_slice(q2);
        let vbuf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ctrl_col_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &ctrl_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_d),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_pipeline(p1);
            pass.draw(0..6, 0..1);
            pass.set_pipeline(p2);
            pass.draw(6..12, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        gpu.read_rgba8(&ctrl_col).unwrap()
    };

    let view_mat = Mat4::look_at(Vec3::ZERO, Vec3::Y, Vec3::Z);
    let f = 1.0 / (0.4f64).tan();
    let (near, far) = (0.02, 6_000.0);
    let r_fwd = far / (near - far);
    let fwd_persp = Mat4 {
        m: [[f, 0.0, 0.0, 0.0], [0.0, f, 0.0, 0.0], [0.0, 0.0, r_fwd, -1.0], [0.0, 0.0, r_fwd * near, 0.0]],
    };
    let rev_persp = Mat4::perspective(0.8, 1.0, near, far);

    let q_red_5000 = quad_verts(5_000.00, 1_200.0, [0.9, 0.02, 0.02, 1.0]);
    let q_blue_5000_05 = quad_verts(5_000.05, 1_200.0, [0.02, 0.05, 0.9, 1.0]);
    let q_green_coplanar = quad_verts(5_000.00, 1_200.0, [0.02, 0.9, 0.05, 1.0]);

    let pipe_fwd = make_ctrl_pipe(wgpu::CompareFunction::LessEqual, wgpu::DepthBiasState::default());
    let pipe_rev = make_ctrl_pipe(wgpu::CompareFunction::GreaterEqual, wgpu::DepthBiasState::default());
    let pipe_rev_pos_bias =
        make_ctrl_pipe(wgpu::CompareFunction::GreaterEqual, reversed_z_depth_bias(2, 1.5, 1e-4));
    let pipe_rev_neg_bias =
        make_ctrl_pipe(wgpu::CompareFunction::GreaterEqual, reversed_z_depth_bias(-2, -1.5, -1e-4));

    // Control A1: Forward-Z at 5 km collapses 5 cm separation -> blue overwrites red!
    let fwd_5km_rgba =
        run_two_quads(fwd_persp * view_mat, 1.0, &pipe_fwd, &q_red_5000, &pipe_fwd, &q_blue_5000_05);
    let (_, fwd_wrong_blue) = count_red_blue(&fwd_5km_rgba);
    assert!(
        fwd_wrong_blue > 5_000,
        "Control A1 failed: Forward-Z had only {fwd_wrong_blue} z-fighting px at 5 km"
    );

    // Reversed-Z on the exact same 5 km quads: 0 blue pixels!
    let rev_5km_rgba =
        run_two_quads(rev_persp * view_mat, 0.0, &pipe_rev, &q_red_5000, &pipe_rev, &q_blue_5000_05);
    let (rev_red, rev_wrong_blue) = count_red_blue(&rev_5km_rgba);
    assert!(rev_red > 5_000 && rev_wrong_blue == 0, "Reversed-Z 5 km: red={rev_red}, blue={rev_wrong_blue}");

    // Control A2: Coplanar 5 km quads with positive vs negative `DepthBiasState` in Reversed-Z.
    let pos_bias_rgba = run_two_quads(
        rev_persp * view_mat,
        0.0,
        &pipe_rev,
        &q_red_5000,
        &pipe_rev_pos_bias,
        &q_green_coplanar,
    );
    let green_pos = pos_bias_rgba.as_chunks::<4>().0.iter().filter(|p| p[1] > 180 && p[0] < 120).count();
    let red_leak = pos_bias_rgba.as_chunks::<4>().0.iter().filter(|p| p[0] > 180 && p[1] < 120).count();
    assert!(
        green_pos > 5_000 && red_leak == 0,
        "positive Reversed-Z DepthBias: green={green_pos}, red_leak={red_leak}"
    );

    let neg_bias_rgba = run_two_quads(
        rev_persp * view_mat,
        0.0,
        &pipe_rev,
        &q_red_5000,
        &pipe_rev_neg_bias,
        &q_green_coplanar,
    );
    let green_neg = neg_bias_rgba.as_chunks::<4>().0.iter().filter(|p| p[1] > 180 && p[0] < 120).count();
    assert_eq!(green_neg, 0, "Control A2: negative Reversed-Z DepthBias must push overlay behind base quad");

    // Control B: Un-reversed Forward-Z orthographic matrix under `GreaterEqual` inverts depth!
    let r_o = 1.0 / (0.1 - 100.0);
    let fwd_ortho = Mat4 {
        m: [[0.1, 0.0, 0.0, 0.0], [0.0, 0.1, 0.0, 0.0], [0.0, 0.0, r_o, 0.0], [0.0, 0.0, r_o * 0.1, 1.0]],
    };
    let q_red_20 = quad_verts(20.0, 6.0, [0.9, 0.02, 0.02, 1.0]);
    let q_blue_40 = quad_verts(40.0, 6.0, [0.02, 0.05, 0.9, 1.0]);
    let bad_ortho_rgba =
        run_two_quads(fwd_ortho * view_mat, 0.0, &pipe_rev, &q_red_20, &pipe_rev, &q_blue_40);
    let (_, bad_ortho_blue) = count_red_blue(&bad_ortho_rgba);
    assert!(
        bad_ortho_blue > 5_000,
        "Control B: un-reversed ortho did not invert occlusion ({bad_ortho_blue})"
    );
}
