//! GPU parity, MSAA emitter-edge anti-aliasing, `1x Rgba16Float` plain-average bloom resolve,
//! data-pane refusal, adapter format-feature fallback badge, and memory-ledger tests for the HDR
//! route and final pass (`TASK-S21-17`, `docs/slices/S21/TASK-S21-17-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_hdr --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator (`cargo test -p cav-render --test gpu_hdr`).
//!
//! ## Pre-registered pass criteria (`HDR-0`, `T-HDR1`, `T-HDR2`, `HDR-3`)
//! 1. **`HDR-0`, no-post byte identity:** with `HdrPost::OFF` (the default), every beauty pane and
//!    every data pane skips the HDR route (`!target.has_hdr_targets()`), `turned-box-60.png` is
//!    reproduced byte for byte, and renders of `room`, `void`, `infinite_floor`, `world_box` and
//!    `town` allocate zero `Rgba16Float` targets. *Control:* `EV = +1.0` on shaded beauty
//!    `world_box` allocates `Rgba16Float` targets and shifts `>= 1 000` pixels by `> 10` codes.
//! 2. **`T-HDR1`, forced HDR route (`bloom = 0, EV = 0`) parity (`<= 1` sRGB code):** across the
//!    5-face `daylight` cube, `SkyMode::Atmosphere` and `SkyMode::Analytic`, `world_box` and
//!    `town` in the beauty look (at both `4x` MSAA and `1x`), `HdrPost::FORCED_IDENTITY` agrees
//!    with `HdrPost::OFF` (the display route) within **`<= 1` sRGB code at every pixel** (`0`
//!    pixels differ by `>= 2` codes). *Controls:* `HdrControl::QuantiseRg11b10` shifts far more
//!    shaded/sky pixels (or exceeds `1` code), and `HdrControl::DoubleTone` shifts mid-tones by
//!    `>= 6` sRGB codes.
//! 3. **`T-HDR2`, 4x MSAA high-contrast emitter edge (`10.0` over `0.2`, `1 of 4` samples,
//!    `<= 2` sRGB codes) and `1x Rgba16Float` plain-average bloom resolve:** an oblique camera
//!    looking across the rear edge of a `+Z` world emitter ledge (`radiance = 10.0`) onto a `+X`
//!    background wall (`radiance = 0.2`) agrees with the display route within **`<= 2` sRGB codes**
//!    at every pixel (including `1-of-4` MSAA silhouette pixels near code `163`), while
//!    `target.read_hdr_resolved_rgb(&gpu)` reads back `2.65` on `1-of-4` edge pixels, `10.0` on
//!    interior emitter pixels, and `0.2` on background wall pixels. *Control:*
//!    `HdrControl::AverageBeforeTone` produces `~252` on `1-of-4` edge pixels (`>= 80` codes off).
//! 4. **`HDR-3`, data-pane refusal, format-feature badge fallback, and `PR-M3` / `PR-M2a` ledger:**
//!    data panes and unshaded styles skip the HDR route in `Renderer::draw` (`0` HDR bytes,
//!    byte-identical pixels) and are refused with `HdrRouteError::DataLookRefused` /
//!    `HdrRouteError::UnshadedStyleRefused` by `Renderer::draw_hdr_only`; `HdrControl::ForceUnavailable`
//!    falls back cleanly without panic and emits `"post: unavailable (no rgba16float 4x)"`; and
//!    8-cycle route toggles hold `PR-M3` and `PR-M2a` exact.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::photometry::{NightTone, Photometry, PreExposure};
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::daylight::Daylight;
use cav_render::exposure::ExposureUniform;
use cav_render::hdr::{HdrControl, HdrPost, HdrRouteError, unavailable_badge};
use cav_render::sky::SkyMode;
use cav_render::{Frame, PaneTarget, Renderer, decode_png};
use cav_sim::look::LookSpec;
use cav_sim::voxel_view::{Colouring, Overlay, VoxelFrame, voxel_frame};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{
    BodySpec, DrawStyle, Motion, NamedView, Orientation, PaneContent, Projection, SceneSpec, ShapeKind,
    ShapeSpec, ViewSpec, dev,
};

const SIZE: [u32; 2] = [320, 180];
const PITCH: f64 = 0.25;

fn set_daylight(renderer: &Renderer, daylight: Daylight) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight = daylight;
}

fn cube_frame(albedo: [u8; 3], world_id: u64) -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![albedo],
        ring: 16,
        levels: 1,
        world: world_id,
        ..WorldFrame::default()
    };
    let cells =
        ChunkCells { key, leaves: vec![Leaf { key: 0, level: 5, count: 1, material: 0 }], palette: vec![0] };
    frame.chunks_mut().insert(key, Arc::new(cells));
    frame
}

fn small_world_frame(spec: &SceneSpec) -> WorldFrame {
    let world_spec = spec.world.as_ref().expect("world scene");
    let world = World::new(world_spec);
    let mut chunks = BTreeMap::new();
    let mut bricks = BTreeMap::new();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let key = ChunkKey::new(x, y, z);
                if let Some(chunk) = world.chunk(key).expect("voxelise chunk") {
                    let cells = Arc::new(ChunkCells::of(&chunk));
                    if let Some(b) = world.brick(1, key.parent()) {
                        bricks.insert((1, key.parent()), Arc::new(b));
                    } else {
                        bricks.insert((1, key.parent()), Arc::new(Brick::of_cells(&cells)));
                    }
                    chunks.insert(key, cells);
                }
            }
        }
    }
    WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        glow: world.glow.clone(),
        colour_rules: world.colour_rules.clone(),
        ring: ring(world_spec.lod.error_px),
        levels: 2,
        extent: world.extent(),
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        world: world_spec.hash(),
        pending: 0,
        waiting: HashSet::new(),
        ..WorldFrame::default()
    }
}

fn make_frame<'a>(scene: &'a SceneSpec, view: &'a ViewSpec, world: Option<&'a WorldFrame>) -> Frame<'a> {
    Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod: None,
    }
}

fn pixel_diff_stats(a: &[u8], b: &[u8]) -> (usize, usize, u8) {
    assert_eq!(a.len(), b.len());
    let mut one_plus = 0usize;
    let mut two_plus = 0usize;
    let mut worst = 0u8;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        let d = (0..4).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        if d >= 1 {
            one_plus += 1;
        }
        if d >= 2 {
            two_plus += 1;
        }
        worst = worst.max(d);
    }
    (one_plus, two_plus, worst)
}

fn turned_box_scene() -> (SceneSpec, ViewSpec, VoxelFrame) {
    let mut s = dev::void();
    let shape = ShapeSpec::new(ShapeKind::Cuboid { size: [1.6, 0.6, 0.4] }, 0.05, 2);
    let mut body = BodySpec::shaped("box", 50.0, shape, Motion::Static { position: [3.0, 0.0, 1.0] });
    body.orientation = Some(Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 60.0 });
    s.bodies = vec![body];
    let trees: Vec<_> =
        s.bodies.iter().map(|b| Some(Arc::new(b.shape.as_ref().unwrap().tree(50.0, &[]).unwrap()))).collect();
    let voxels = voxel_frame(&s, &trees, Colouring::default(), Overlay::default(), 0.0);
    let view = ViewSpec::framing(&s, NamedView::Top, Projection::Orthographic, DrawStyle::Flat);
    (s, view, voxels)
}

#[test]
fn gpu_hdr0_no_post_is_byte_identical_across_golden_scenes_and_allocates_zero_hdr_targets() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_hdr_post(HdrPost::OFF);
    assert_eq!(renderer.hdr_post(), HdrPost::OFF);

    // 1. Anchored golden PNG (`turned-box-60.png`, 800 x 600) must match byte for byte.
    let golden_path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/turned-box-60.png");
    let (expected_golden, golden_size) =
        decode_png(&std::fs::read(golden_path).expect("read turned-box-60.png")).expect("decode golden");
    let (turned_scene, turned_view, turned_voxels) = turned_box_scene();
    let target_golden = PaneTarget::new(&gpu, golden_size);
    let mut golden_frame = make_frame(&turned_scene, &turned_view, None);
    golden_frame.voxels = Some(&turned_voxels);
    renderer.draw_complete(&gpu, &target_golden, golden_frame).expect("draw golden");
    assert!(!target_golden.has_hdr_targets(), "no-post draw must allocate 0 HDR targets");
    assert_eq!(target_golden.read_hdr_resolved_rgb(&gpu).unwrap(), None);
    let got_golden = gpu.read_rgba8(target_golden.texture()).expect("read golden");
    assert_eq!(got_golden, expected_golden, "turned-box-60.png golden bytes moved with post off");

    // 2. Golden dev scenes (`room`, `void`, `infinite_floor`, `world_box`, `town`) in both data and
    //    beauty looks with post off allocate zero HDR targets and render deterministically.
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);
    let town = dev::town();
    let town_world = small_world_frame(&town);
    let target = PaneTarget::new(&gpu, SIZE);

    let cases: [(&str, SceneSpec, Option<&WorldFrame>); 5] = [
        ("room", SceneSpec::room(), None),
        ("void", dev::void(), None),
        ("infinite_floor", dev::infinite_floor(), None),
        ("world_box", wb.clone(), Some(&wb_world)),
        ("town", town, Some(&town_world)),
    ];
    for (name, scene, wf) in &cases {
        for look in [LookSpec::data(), LookSpec::beauty()] {
            let mut v = ViewSpec::home(scene);
            v.look = Some(look);
            renderer.draw_complete(&gpu, &target, make_frame(scene, &v, *wf)).expect("draw_complete");
            assert!(
                !target.has_hdr_targets(),
                "{name} ({}): post off must never allocate Rgba16Float targets",
                look.name()
            );
            let a = gpu.read_rgba8(target.texture()).expect("read_rgba8");
            renderer.draw_complete(&gpu, &target, make_frame(scene, &v, *wf)).expect("draw_complete 2");
            let b = gpu.read_rgba8(target.texture()).expect("read_rgba8 2");
            assert_eq!(a, b, "{name} ({}): two no-post draws must be byte-identical", look.name());
        }
    }

    // Paired control: activating `EV = +1.0` on shaded beauty `world_box` takes the HDR route,
    // allocates `Rgba16Float` targets, and brightens >= 1 000 pixels by > 10 sRGB codes.
    let mut wb_beauty = ViewSpec::home(&wb);
    wb_beauty.look = Some(LookSpec::beauty());
    renderer.draw_complete(&gpu, &target, make_frame(&wb, &wb_beauty, Some(&wb_world))).unwrap();
    let baseline = gpu.read_rgba8(target.texture()).unwrap();

    let ev_plus_one =
        ExposureUniform::new(PreExposure::IDENTITY, 1.0, Photometry::DEFAULT, NightTone::Off).unwrap();
    renderer.set_hdr_post(HdrPost { exposure: ev_plus_one, ..HdrPost::OFF });
    renderer.draw_complete(&gpu, &target, make_frame(&wb, &wb_beauty, Some(&wb_world))).unwrap();
    assert!(target.has_hdr_targets(), "active EV=+1 beauty draw must allocate Rgba16Float targets");
    let brighter = gpu.read_rgba8(target.texture()).unwrap();
    let shifted_over_10 = baseline
        .as_chunks::<4>()
        .0
        .iter()
        .zip(brighter.as_chunks::<4>().0.iter())
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 10))
        .count();
    assert!(
        shifted_over_10 >= 1_000,
        "control EV=+1 must shift >= 1000 beauty pixels by > 10 codes, shifted {shifted_over_10}"
    );
}

#[test]
fn gpu_t_hdr1_forced_hdr_route_matches_display_route_within_one_code_on_golden_scenes() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);
    let town = dev::town();
    let town_world = small_world_frame(&town);
    let cube = cube_frame([200, 100, 50], 517);

    let mut cube_scene = SceneSpec::room();
    cube_scene.room = None;
    cube_scene.array.towers.clear();

    for samples in [4u32, 1u32] {
        let renderer = Renderer::with_samples(&gpu, samples);
        let compare = |label: &str, scene: &SceneSpec, view: &ViewSpec, wf: Option<&WorldFrame>| {
            renderer.set_hdr_post(HdrPost::OFF);
            let display = renderer.render_rgba(&gpu, make_frame(scene, view, wf), SIZE).unwrap();
            renderer.set_hdr_post(HdrPost::FORCED_IDENTITY);
            let forced = renderer.render_rgba(&gpu, make_frame(scene, view, wf), SIZE).unwrap();
            let (one_plus, two_plus, worst) = pixel_diff_stats(&display, &forced);
            assert_eq!(
                two_plus, 0,
                "T-HDR1 ({samples}x, {label}): expected 0 pixels differing by >= 2 sRGB codes, \
                 got {two_plus} (1-code pixels={one_plus}, worst={worst})"
            );
            assert!(worst <= 1, "T-HDR1 ({samples}x, {label}): worst diff {worst} > 1");
            one_plus
        };

        // 1. Five faces of the daylight cube (`LookSpec::beauty()`).
        for face in [NamedView::Top, NamedView::East, NamedView::West, NamedView::North, NamedView::South] {
            let mut v = ViewSpec::framing(&cube_scene, face, Projection::Perspective, DrawStyle::Shaded);
            v.target = [4.0, 4.0, 4.0];
            v.distance = 10.0;
            v.look = Some(LookSpec::beauty());
            compare(&format!("cube-{face:?}"), &cube_scene, &v, Some(&cube));
        }

        // 2. Both sky dome modes (`SkyMode::Atmosphere` and `SkyMode::Analytic`).
        for mode in [SkyMode::Atmosphere, SkyMode::Analytic] {
            renderer.sky_gpu().lock().unwrap_or_else(std::sync::PoisonError::into_inner).sky.mode = mode;
            let mut v = ViewSpec::home(&cube_scene);
            v.style = DrawStyle::Shaded;
            v.pitch = 22.0;
            v.look = Some(LookSpec::beauty());
            compare(&format!("sky-{mode:?}"), &cube_scene, &v, None);
        }
        renderer.sky_gpu().lock().unwrap_or_else(std::sync::PoisonError::into_inner).sky.mode =
            SkyMode::Atmosphere;

        // 3. `world_box` and `town` in the full beauty look (towers + world quads + AO + daylight +
        //    sky dome + froxel aerial perspective).
        let mut wb_view = ViewSpec::home(&wb);
        wb_view.style = DrawStyle::Shaded;
        wb_view.look = Some(LookSpec::beauty());
        let f16_wb_diff = compare("world_box-beauty", &wb, &wb_view, Some(&wb_world));

        let mut town_view = ViewSpec::home(&town);
        town_view.style = DrawStyle::Shaded;
        town_view.target = [0.0, 0.0, 8.0];
        town_view.yaw = -45.0;
        town_view.pitch = 16.0;
        town_view.distance = 220.0;
        town_view.look = Some(LookSpec::beauty());
        let f16_town_diff = compare("town-beauty", &town, &town_view, Some(&town_world));

        if samples == 4 {
            // Paired failing control 1 (`Rg11b10Ufloat` precision quantisation): shifts far more
            // pixels than `Rgba16Float` across `town` and `world_box`.
            renderer
                .set_hdr_post(HdrPost { control: HdrControl::QuantiseRg11b10, ..HdrPost::FORCED_IDENTITY });
            let rg11_town =
                renderer.render_rgba(&gpu, make_frame(&town, &town_view, Some(&town_world)), SIZE).unwrap();
            renderer.set_hdr_post(HdrPost::OFF);
            let disp_town =
                renderer.render_rgba(&gpu, make_frame(&town, &town_view, Some(&town_world)), SIZE).unwrap();
            let (rg11_one_plus, _, _) = pixel_diff_stats(&disp_town, &rg11_town);
            let total_px = (SIZE[0] * SIZE[1]) as usize;
            assert!(
                rg11_one_plus > f16_town_diff * 4 && rg11_one_plus * 10 > total_px,
                "Rg11b10Ufloat control must shift > 10 % of town pixels and > 4x rgba16float: \
                 rg11={rg11_one_plus} vs f16={f16_town_diff} of {total_px}"
            );

            // Paired failing control 2 (`DoubleTone` — applying `neutral_tone` twice): shifts
            // mid-tones by >= 6 sRGB codes (`two_plus > 1000`, failing `<= 1` code).
            renderer.set_hdr_post(HdrPost { control: HdrControl::DoubleTone, ..HdrPost::FORCED_IDENTITY });
            let double_wb =
                renderer.render_rgba(&gpu, make_frame(&wb, &wb_view, Some(&wb_world)), SIZE).unwrap();
            renderer.set_hdr_post(HdrPost::OFF);
            let disp_wb =
                renderer.render_rgba(&gpu, make_frame(&wb, &wb_view, Some(&wb_world)), SIZE).unwrap();
            let (_, double_two_plus, double_worst) = pixel_diff_stats(&disp_wb, &double_wb);
            assert!(
                double_two_plus > 1_000 && double_worst >= 6,
                "double-tone control must fail <= 1 code (f16={f16_wb_diff}): \
                 >=2={double_two_plus}, worst={double_worst}"
            );
        }
    }
}

fn leaf(at: [u32; 3], level: u8) -> Leaf {
    Leaf { key: morton::encode(at), level, count: 1, material: 0 }
}

/// Builds a 1-chunk step-ledge world of pure white albedo `[255, 255, 255]` (`1.0` linear):
/// - Background vertical wall at `x ∈ [0, 2 m]`, `y ∈ [0, 8 m]`, `z ∈ [0, 8 m]` whose `+X` face
///   (`normal = [1, 0, 0]`) receives `ambient = 0.2` and `cos_sun = 0.0` -> exact radiance `0.2`.
/// - Foreground ledge at `x ∈ [4, 6 m]`, `y ∈ [1, 7 m]`, `z ∈ [0, 2 m]` whose `+Z` top face
///   (`normal = [0, 0, 1]`) receives `sun = 9.8` + `ambient = 0.2` -> exact radiance `10.0`, and
///   whose rear edge `(x = 4 m, z = 2 m)` overlaps the `+X` wall directly with no visible side face.
fn emitter_step_world() -> WorldFrame {
    let key = ChunkKey::new(0, 0, 0);
    let mut leaves: Vec<Leaf> =
        (0..4).flat_map(|z| (0..4).map(move |y| leaf([0, 8 * y, 8 * z], 3))).collect();
    for y in [4u32, 12, 20] {
        leaves.push(leaf([16, y, 0], 3));
    }
    leaves.sort_by_key(|l| l.key);
    leaves.dedup_by_key(|l| l.key);
    let mut frame = WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 }),
        colours: vec![[255, 255, 255]],
        ring: 16,
        levels: 1,
        world: 2117,
        ..WorldFrame::default()
    };
    frame.chunks_mut().insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
    frame
}

#[test]
fn gpu_t_hdr2_emitter_msaa_edge_matches_display_route_within_two_codes_and_resolves_plain_average() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_hdr_post(HdrPost::OFF);
    set_daylight(
        &renderer,
        Daylight {
            sun_direction: [0.0, 0.0, 1.0],
            sun_colour: [9.8, 9.8, 9.8],
            sky: [0.2, 0.2, 0.2],
            ground: [0.2, 0.2, 0.2],
            horizon: [0.02, 0.02, 0.05],
            fog_density: 0.0,
        },
    );

    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    let world = emitter_step_world();

    // Oblique view from the east (`+X`) slightly yawed and pitched down so the rear edge
    // `(x = 4 m, z = 2 m)` of the `+Z` (`10.0`) top face cuts at a shallow diagonal across the
    // `+X` (`0.2`) background wall, producing `1-of-4`, `2-of-4`, and `3-of-4` MSAA edge pixels.
    let mut view = ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    view.target = [3.5, 4.0, 2.0];
    view.yaw += 11.0;
    view.pitch = 16.0;
    view.distance = 6.5;
    view.look = Some(LookSpec { daylight: true, ..LookSpec::data() });

    let target = PaneTarget::new(&gpu, SIZE);

    // 1. Display route (`HdrPost::OFF`).
    renderer.set_hdr_post(HdrPost::OFF);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&world))).unwrap();
    let display = gpu.read_rgba8(target.texture()).unwrap();

    // 2. Forced HDR route (`HdrPost::FORCED_IDENTITY`, per-sample `neutral_tone`).
    renderer.set_hdr_post(HdrPost::FORCED_IDENTITY);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&world))).unwrap();
    let hdr_bytes = gpu.read_rgba8(target.texture()).unwrap();
    let resolved_f16 = target
        .read_hdr_resolved_rgb(&gpu)
        .expect("readback 1x Rgba16Float")
        .expect("HDR route populated 1x Rgba16Float resolve");

    let (_, _, worst_diff) = pixel_diff_stats(&display, &hdr_bytes);
    assert!(
        worst_diff <= 2,
        "T-HDR2: forced HDR route must agree within <= 2 sRGB codes of display route across every \
         4x MSAA emitter edge pixel, got worst diff = {worst_diff}"
    );

    // Locate `1-of-4` MSAA edge pixels (`display` green code near `163`, where 1 sample hits `10.0`
    // and 3 samples hit `0.2`), interior emitter pixels (`254`), and background wall pixels (`110`).
    let mut one_of_four_indices = Vec::new();
    let mut emitter_interior_count = 0usize;
    let mut wall_bg_count = 0usize;
    for (idx, px) in display.as_chunks::<4>().0.iter().enumerate() {
        let g = px[1];
        if (161..=165).contains(&g) {
            one_of_four_indices.push(idx);
        } else if g >= 253 {
            assert!(
                (resolved_f16[idx][1] - 10.0).abs() <= 2.0e-2,
                "emitter interior f16={:?}",
                resolved_f16[idx]
            );
            emitter_interior_count += 1;
        } else if (109..=111).contains(&g) {
            assert!((resolved_f16[idx][1] - 0.2).abs() <= 2.0e-3, "wall bg f16={:?}", resolved_f16[idx]);
            wall_bg_count += 1;
        }
    }
    assert!(
        one_of_four_indices.len() >= 10 && emitter_interior_count >= 500 && wall_bg_count >= 500,
        "expected >= 10 1-of-4 MSAA edge pixels plus interior & wall regions: \
         1-of-4={}, emitter={}, wall={}",
        one_of_four_indices.len(),
        emitter_interior_count,
        wall_bg_count
    );

    // Verify `1x Rgba16Float` bloom resolve stores the exact plain linear average `2.65`
    // (`0.25 * 10.0 + 0.75 * 0.2`) on `1-of-4` MSAA edge pixels!
    let mut exact_265_count = 0usize;
    for &idx in &one_of_four_indices {
        let r_lin = resolved_f16[idx][1];
        if (r_lin - 2.65).abs() <= 1.5e-2 {
            exact_265_count += 1;
        }
    }
    assert!(
        exact_265_count >= 8,
        "expected >= 8 1-of-4 MSAA edge pixels to resolve plain linear average 2.65 in 1x Rgba16Float, \
         got {exact_265_count}"
    );

    // 3. Paired failing control (`HdrControl::AverageBeforeTone`): averaging the 4 HDR samples
    //    before `neutral_tone` loses edge anti-aliasing (`~252` vs `163`, `>= 80` sRGB codes off!).
    renderer.set_hdr_post(HdrPost { control: HdrControl::AverageBeforeTone, ..HdrPost::FORCED_IDENTITY });
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&world))).unwrap();
    let wrong_avg_bytes = gpu.read_rgba8(target.texture()).unwrap();
    let worst_on_1_of_4 = one_of_four_indices
        .iter()
        .map(|&idx| wrong_avg_bytes[idx * 4 + 1].abs_diff(display[idx * 4 + 1]))
        .max()
        .unwrap_or(0);
    assert!(
        worst_on_1_of_4 >= 80,
        "T-HDR2 control (average HDR samples before tone curve) must be ~89 codes off (>= 80), \
         got {worst_on_1_of_4}"
    );
}

#[test]
fn gpu_hdr3_data_pane_refusal_format_fallback_badge_and_eight_cycle_memory_ledger() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_hdr_post(HdrPost::OFF);
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);

    let mut data_view = ViewSpec::home(&wb);
    data_view.style = DrawStyle::Shaded;
    data_view.look = Some(LookSpec::data());

    let mut beauty_view = data_view.clone();
    beauty_view.look = Some(LookSpec::beauty());

    // 1. Baseline data-pane bytes with post off.
    let data_target = PaneTarget::new(&gpu, SIZE);
    renderer.set_hdr_post(HdrPost::OFF);
    renderer.draw_complete(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    let data_baseline = gpu.read_rgba8(data_target.texture()).unwrap();

    // 2. With `EV = +2.0` active on `Renderer`, drawing a data-look pane or any non-`Shaded` beauty
    //    pane skips the HDR route (`0` HDR targets allocated, byte-for-byte identical pixels).
    let ev_plus_two =
        ExposureUniform::new(PreExposure::IDENTITY, 2.0, Photometry::DEFAULT, NightTone::Off).unwrap();
    renderer.set_hdr_post(HdrPost { forced: true, exposure: ev_plus_two, ..HdrPost::OFF });
    renderer.draw_complete(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    assert!(!data_target.has_hdr_targets(), "data pane must never allocate HDR targets");
    assert_eq!(gpu.read_rgba8(data_target.texture()).unwrap(), data_baseline);

    for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
        let mut unshaded = beauty_view.clone();
        unshaded.style = style;
        let t = PaneTarget::new(&gpu, SIZE);
        renderer.set_hdr_post(HdrPost::OFF);
        renderer.draw_complete(&gpu, &t, make_frame(&wb, &unshaded, Some(&wb_world))).unwrap();
        let ref_bytes = gpu.read_rgba8(t.texture()).unwrap();

        renderer.set_hdr_post(HdrPost { forced: true, exposure: ev_plus_two, ..HdrPost::OFF });
        renderer.draw_complete(&gpu, &t, make_frame(&wb, &unshaded, Some(&wb_world))).unwrap();
        assert!(!t.has_hdr_targets(), "{style:?} must skip HDR targets");
        assert_eq!(gpu.read_rgba8(t.texture()).unwrap(), ref_bytes, "{style:?} bytes must not move");
    }

    // 3. Handing a data pane or unshaded pane directly to the HDR final pass (`draw_hdr_only`) is
    //    refused with a named error!
    assert_eq!(
        renderer.draw_hdr_only(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))),
        Err(HdrRouteError::DataLookRefused)
    );
    let mut flat_beauty = beauty_view.clone();
    flat_beauty.style = DrawStyle::Flat;
    assert_eq!(
        renderer.draw_hdr_only(&gpu, &data_target, make_frame(&wb, &flat_beauty, Some(&wb_world))),
        Err(HdrRouteError::UnshadedStyleRefused(DrawStyle::Flat))
    );

    // Paired failing control (`BypassDataRefusal` + `force_tone_all`): accepts the data pane and
    // shifts its colours away from `data_baseline`.
    renderer.set_hdr_post(HdrPost {
        forced: true,
        force_tone_all: true,
        control: HdrControl::BypassDataRefusal,
        ..HdrPost::OFF
    });
    assert!(renderer.draw_hdr_only(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))).is_ok());
    let bypassed_bytes = gpu.read_rgba8(data_target.texture()).unwrap();
    let (_, _, bypass_worst) = pixel_diff_stats(&data_baseline, &bypassed_bytes);
    assert!(bypass_worst >= 5, "bypassed data pane must shift colours, got worst={bypass_worst}");
    drop(data_target);

    // 4. Adapter format-feature fallback (`ForceUnavailable`): never panics, falls back to Display
    //    Route, and records `"post: unavailable (no rgba16float 4x)"` in `world_counts().1`.
    let fb_target = PaneTarget::new(&gpu, SIZE);
    renderer.set_hdr_post(HdrPost::OFF);
    renderer.draw_complete(&gpu, &fb_target, make_frame(&wb, &beauty_view, Some(&wb_world))).unwrap();
    let display_beauty = gpu.read_rgba8(fb_target.texture()).unwrap();

    renderer.set_hdr_post(HdrPost {
        forced: true,
        exposure: ev_plus_two,
        control: HdrControl::ForceUnavailable,
        ..HdrPost::OFF
    });
    renderer.draw_complete(&gpu, &fb_target, make_frame(&wb, &beauty_view, Some(&wb_world))).unwrap();
    assert!(!fb_target.has_hdr_targets(), "unsupported adapter fallback must keep Display targets");
    assert_eq!(gpu.read_rgba8(fb_target.texture()).unwrap(), display_beauty);
    let (_, notes) = renderer.world_counts();
    assert!(notes.contains(&unavailable_badge(4)), "expected unavailable badge in notes, got {notes:?}");
    drop(fb_target);

    // 5. `PR-M3` & `PR-M2a` 8-cycle memory ledger across Display <-> HDR route swaps and target drops.
    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            renderer.set_hdr_post(HdrPost::FORCED_IDENTITY);
            renderer.draw_complete(&gpu, &target, make_frame(&wb, &beauty_view, Some(&wb_world))).unwrap();
            assert!(target.has_hdr_targets());
            let _ = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();

            // Swap the same `PaneTarget` back to the Display Route (`HdrPost::OFF`) and verify the
            // `Rgba16Float` textures are released immediately.
            renderer.set_hdr_post(HdrPost::OFF);
            renderer.draw_complete(&gpu, &target, make_frame(&wb, &beauty_view, Some(&wb_world))).unwrap();
            assert!(!target.has_hdr_targets());
            let _ = gpu.read_rgba8(target.texture()).unwrap();
        }
        let backend = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        assert_eq!(ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes, 0);
        let pr_m3 = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(pr_m3.passed, "cycle {cycle} PR-M3 failed: {pr_m3:?}");
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak_report = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(
        leak_report.gpu_exact_passed && leak_report.passed,
        "PR-M2a 8-cycle GPU memory stability failed: cycle3={:?} vs cycle8={:?}",
        samples[2].gpu_by_kind,
        samples[7].gpu_by_kind
    );
}
