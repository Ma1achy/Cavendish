//! GPU integration tests for `PostSpec` in `LookSpec` (`TASK-S21-21`, `T-LOOK1b` and `T-LOOK1c`,
//! `docs/slices/S21/TASK-S21-21-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_post_look --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_post_look`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_gpu::Gpu;
use cav_render::bloom::{
    BloomControl, BloomPipelines, BloomPsf, BloomPyramid, encircled_energy_radius,
    image_encircled_energy_profile, resolve_psf_weights, target_encircled_energy,
};
use cav_render::hdr::{HdrControl, HdrPost, HdrRouteError};
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::{BloomPsfSpec, BloomSpec, LookError, LookSpec, PostQuality, PostSpec};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::world::lod_view::WorldOverlay;
use cav_sim::{DrawStyle, PaneContent, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];

fn small_world_frame(spec: &SceneSpec) -> WorldFrame {
    let world_spec = spec.world.as_ref().expect("world scene");
    let world = World::new(world_spec);
    let mut chunks = BTreeMap::new();
    let mut bricks = BTreeMap::new();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let key = cav_core::voxel::world::ChunkKey::new(x, y, z);
                if let Some(chunk) = world.chunk(key).expect("voxelise chunk") {
                    let cells = Arc::new(cav_core::voxel::world::ChunkCells::of(&chunk));
                    if let Some(b) = world.brick(1, key.parent()) {
                        bricks.insert((1, key.parent()), Arc::new(b));
                    } else {
                        bricks.insert(
                            (1, key.parent()),
                            Arc::new(cav_core::voxel::world::Brick::of_cells(&cells)),
                        );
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
        time: cav_core::time::Time::ZERO,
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
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        one_plus += usize::from(d >= 1);
        two_plus += usize::from(d >= 2);
        worst = worst.max(d);
    }
    (one_plus, two_plus, worst)
}

#[test]
fn gpu_t_look1b_data_look_with_post_is_refused_and_matches_colour_map_while_beauty_post_shifts() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    // Fresh `Renderer::new` with NO `set_hdr_post` override: `LookSpec::post` drives the HDR route.
    let renderer = Renderer::new(&gpu);
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);

    let mut data_view = ViewSpec::home(&wb);
    data_view.style = DrawStyle::Shaded;
    data_view.overlay.bands = true;
    data_view.overlay.world = WorldOverlay::Level;
    data_view.look = Some(LookSpec::data());

    let data_target = PaneTarget::new(&gpu, SIZE);
    renderer.draw_complete(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    assert!(!data_target.has_hdr_targets(), "data look must allocate zero HDR targets");
    assert_eq!(renderer.bloom_pyramid_info(), None);
    let data_pixels = gpu.read_rgba8(data_target.texture()).unwrap();

    // 1. Data look with any `post` field is refused by `LookSpec::validate` AND `draw_hdr_only`,
    //    and `Renderer::draw_complete` leaves the colour-map pixels byte-for-byte identical.
    let unvalidated_data_post = LookSpec { post: Some(PostSpec::beauty()), ..LookSpec::data() };
    assert_eq!(unvalidated_data_post.validate(), Err(LookError::PostOnDataLook));
    let data_post_view = ViewSpec { look: Some(unvalidated_data_post), ..data_view.clone() };

    assert_eq!(
        renderer.draw_hdr_only(&gpu, &data_target, make_frame(&wb, &data_post_view, Some(&wb_world))),
        Err(HdrRouteError::DataLookRefused)
    );
    renderer.draw_complete(&gpu, &data_target, make_frame(&wb, &data_post_view, Some(&wb_world))).unwrap();
    assert!(!data_target.has_hdr_targets(), "data look with post must never enter HDR route");
    assert_eq!(renderer.bloom_pyramid_info(), None);
    assert_eq!(
        gpu.read_rgba8(data_target.texture()).unwrap(),
        data_pixels,
        "T-LOOK1b: data look with post must equal colour map byte for byte"
    );

    // 2. Beauty look beside it (`LookSpec::beauty()`, driven purely by `LookSpec::post`) enters
    //    the HDR route, builds the 6-level bloom pyramid, and shifts colour-map pixels.
    let beauty_target = PaneTarget::new(&gpu, SIZE);
    let beauty_view = ViewSpec { look: Some(LookSpec::beauty()), ..data_view.clone() };
    renderer.draw_complete(&gpu, &beauty_target, make_frame(&wb, &beauty_view, Some(&wb_world))).unwrap();
    assert!(beauty_target.has_hdr_targets(), "beauty LookSpec::post must activate HDR targets");
    assert_eq!(renderer.bloom_pyramid_info(), Some((SIZE, 6)));
    let beauty_pixels = gpu.read_rgba8(beauty_target.texture()).unwrap();
    let (_, beauty_two_plus, beauty_worst) = pixel_diff_stats(&data_pixels, &beauty_pixels);
    assert!(
        beauty_two_plus >= 1_000 && beauty_worst >= 5,
        "beauty colour map must differ from data look: >=2={beauty_two_plus}, worst={beauty_worst}"
    );

    // 3. `SceneSpec::look` inheritance drives `Renderer` without `ViewSpec::look` (`EV = +1.0`).
    let mut scene_with_post = wb.clone();
    scene_with_post.look =
        LookSpec { post: Some(PostSpec { exposure_ev: 1.0, ..PostSpec::beauty() }), ..LookSpec::beauty() };
    let inherited_view = ViewSpec { look: None, ..data_view };
    renderer
        .draw_complete(&gpu, &beauty_target, make_frame(&scene_with_post, &inherited_view, Some(&wb_world)))
        .unwrap();
    let inherited_ev1_pixels = gpu.read_rgba8(beauty_target.texture()).unwrap();
    let (_, ev1_diff_vs_ev0, _) = pixel_diff_stats(&beauty_pixels, &inherited_ev1_pixels);
    assert!(
        ev1_diff_vs_ev0 >= 1_000,
        "SceneSpec::look EV=+1 must brighten >= 1000 pixels vs EV=0, got {ev1_diff_vs_ev0}"
    );

    // 4. `town` beauty look with `post` on vs `post: None` shifts pixels via `BloomPyramid`.
    let town = dev::town();
    let town_world = small_world_frame(&town);
    let mut town_view = ViewSpec::home(&town);
    town_view.style = DrawStyle::Shaded;
    town_view.target = [0.0, 0.0, 8.0];
    town_view.yaw = -45.0;
    town_view.pitch = 16.0;
    town_view.distance = 220.0;
    town_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });
    let town_no_post =
        renderer.render_rgba(&gpu, make_frame(&town, &town_view, Some(&town_world)), SIZE).unwrap();
    town_view.look = Some(LookSpec::beauty());
    let town_with_post =
        renderer.render_rgba(&gpu, make_frame(&town, &town_view, Some(&town_world)), SIZE).unwrap();
    let (town_one_plus, _, _) = pixel_diff_stats(&town_no_post, &town_with_post);
    assert!(
        town_one_plus >= 200,
        "town LookSpec::beauty() bloom must shift >= 200 pixels, got {town_one_plus}"
    );

    // 5. Paired failing control (`HdrControl::BypassDataRefusal`): bypassing the data-pane refusal
    //    forces the data look through the HDR route and shifts colour-map pixels (>= 5 codes).
    renderer.set_hdr_post(HdrPost {
        forced: true,
        force_tone_all: true,
        control: HdrControl::BypassDataRefusal,
        ..HdrPost::OFF
    });
    assert!(
        renderer.draw_hdr_only(&gpu, &data_target, make_frame(&wb, &data_post_view, Some(&wb_world))).is_ok()
    );
    let bypassed_pixels = gpu.read_rgba8(data_target.texture()).unwrap();
    let (_, _, bypass_worst) = pixel_diff_stats(&data_pixels, &bypassed_pixels);
    assert!(
        bypass_worst >= 5,
        "T-LOOK1b control (BypassDataRefusal) must shift data colour-map pixels by >= 5 codes, got {bypass_worst}"
    );
    renderer.clear_hdr_post();
}

#[test]
fn gpu_t_look1c_same_look_at_720p_and_1440p_preserves_pane_height_bloom_radii() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let pipelines = BloomPipelines::new(&gpu);
    let mut pyramid = BloomPyramid::new();

    // 1. Same `LookSpec` PSF fractions evaluated on GPU at `720p` and `1440p` pane heights:
    let side = 512u32;
    let centre = [256u32, 256u32];
    let mut impulse = vec![[0.0_f32; 3]; (side * side) as usize];
    impulse[(centre[1] * side + centre[0]) as usize] = [64.0, 64.0, 64.0];

    for (name, psf_spec) in [
        ("power_law_default", BloomPsfSpec::DEFAULT_POWER_LAW),
        ("gaussian_6_over_1080", BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 1080.0 }),
    ] {
        let psf = BloomPsf::from_spec(psf_spec).unwrap();
        let w720 = resolve_psf_weights(psf, 720, 6).unwrap();
        let w1440 = resolve_psf_weights(psf, 1440, 6).unwrap();

        let gpu_720 = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &impulse, [side, side], &w720, BloomControl::None)
            .unwrap();
        let gpu_1440 = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &impulse, [side, side], &w1440, BloomControl::None)
            .unwrap();

        let target_720 = target_encircled_energy(psf, 720).unwrap();
        let target_1440 = target_encircled_energy(psf, 1440).unwrap();
        let prof_720 = image_encircled_energy_profile(&gpu_720, [side, side], centre, target_720.len());
        let prof_1440 = image_encircled_energy_profile(&gpu_1440, [side, side], centre, target_1440.len());

        for (r_name, frac) in [("R50", 0.5), ("R90", 0.9)] {
            let r720_px = encircled_energy_radius(&prof_720, frac);
            let r1440_px = encircled_energy_radius(&prof_1440, frac);
            let h720 = r720_px / 720.0;
            let h1440 = r1440_px / 1440.0;
            let rel_diff = (h1440 - h720).abs() / (0.5 * (h1440 + h720));
            assert!(
                rel_diff <= 0.15,
                "T-LOOK1c GPU {name} {r_name}: 720p={h720:.6} vs 1440p={h1440:.6} (rel={rel_diff:.3})"
            );

            let t720 = encircled_energy_radius(&target_720, frac);
            let t1440 = encircled_energy_radius(&target_1440, frac);
            assert!((r720_px - t720).abs() / t720 <= 0.15);
            assert!((r1440_px - t1440).abs() / t1440 <= 0.15);

            // Paired failing control 1: pixel radii scale by ~2.0x between 720p and 1440p.
            let px_ratio = r1440_px / r720_px;
            assert!(
                (1.75..=2.25).contains(&px_ratio),
                "T-LOOK1c pixel control ({name} {r_name}): expected ~2x pixel ratio, got {px_ratio:.3}"
            );
        }
    }

    // 2. Paired failing control 2: a fixed 6.0 px radius at both 720p and 1440p differs by ~2.0x
    //    in pane-height units (> 60 %, failing <= 15 %).
    let fixed_720 = BloomPsf::from_spec(BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 720.0 }).unwrap();
    let fixed_1440 = BloomPsf::from_spec(BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 1440.0 }).unwrap();
    let g_fixed_720 = pipelines
        .evaluate_rgb(
            &gpu,
            &mut pyramid,
            &impulse,
            [side, side],
            &resolve_psf_weights(fixed_720, 720, 6).unwrap(),
            BloomControl::None,
        )
        .unwrap();
    let g_fixed_1440 = pipelines
        .evaluate_rgb(
            &gpu,
            &mut pyramid,
            &impulse,
            [side, side],
            &resolve_psf_weights(fixed_1440, 1440, 6).unwrap(),
            BloomControl::None,
        )
        .unwrap();
    let h90_720 =
        encircled_energy_radius(&image_encircled_energy_profile(&g_fixed_720, [side, side], centre, 96), 0.9)
            / 720.0;
    let h90_1440 = encircled_energy_radius(
        &image_encircled_energy_profile(&g_fixed_1440, [side, side], centre, 96),
        0.9,
    ) / 1440.0;
    let fixed_ratio = h90_720 / h90_1440;
    assert!(
        (1.75..=2.25).contains(&fixed_ratio),
        "T-LOOK1c fixed-pixel control must differ by ~2x in pane-height units, got {fixed_ratio:.3}"
    );

    // 3. End-to-end `Renderer` driven by `LookSpec::post` at 720p and 1440p builds the matching
    //    `BloomPyramid` extents and renders cleanly without error.
    let renderer = Renderer::new(&gpu);
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);
    let mut view = ViewSpec::home(&wb);
    view.style = DrawStyle::Shaded;
    view.look = Some(LookSpec {
        daylight: true,
        post: Some(PostSpec {
            exposure_ev: 0.0,
            bloom: BloomSpec {
                strength: 0.03,
                psf: BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 1080.0 },
                levels: 6,
                ..BloomSpec::beauty()
            },
            quality: PostQuality::Standard,
            ..PostSpec::default()
        }),
        ..LookSpec::data()
    });
    for size in [[1280, 720], [2560, 1440]] {
        let target = PaneTarget::new(&gpu, size);
        renderer.draw_complete(&gpu, &target, make_frame(&wb, &view, Some(&wb_world))).unwrap();
        assert!(target.has_hdr_targets());
        assert_eq!(renderer.bloom_pyramid_info(), Some((size, 6)));
    }
}
