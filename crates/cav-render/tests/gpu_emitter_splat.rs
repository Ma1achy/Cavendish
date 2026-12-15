//! GPU verification for the `< 6 px` emitter splat rule (`TASK-S21-20`, `T-BLM5`..`T-BLM5d`):
//! - `T-BLM5`: 128-step diagonal sub-pixel pan across non-integer sides `0.05..16 px`
//!   (`<= 1 %` flux swing and `<= 12 %` degree-5 detrended probe flicker at `3/6/12/24 px` for
//!   sides `< 6 px`; `<= 10 %` flux swing for sides `>= 6 px`; emitter core visibility; super-bright
//!   `> FRAMEBUFFER_CAP` flux conservation; paired failing controls `OnePixelFootprintOnly`,
//!   `NoRule`, and `samples = 1`).
//! - `T-BLM5b`: Option (b) `4 × 1080p` `Targets` VRAM delta `<= 200 MiB` (`Standard` & `High`),
//!   lazy `0 B` allocation when inactive, `PR-M3` & `PR-M2a`, and conservative `resolved_depth`
//!   occlusion behind an opaque wall (`SplatControl::IgnoreDepth` control).
//! - `T-BLM5d`: `LookSpec::data()` and unshaded draw styles ignore glowing emitters and splats
//!   bit for bit (`0` differing bytes, `0` HDR targets).
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_emitter_splat`)
//! and executed on the GTX 1660 SUPER by the coordinator.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::bloom::BloomPsf;
use cav_render::emitter_splat::{SplatControl, detrend_poly5_flicker, peak_to_peak_variation};
use cav_render::hdr::HdrPost;
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::{LookSpec, PostQuality, PostSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{
    DrawStyle, FOV_Y_DEGREES, FRAMING_ASPECT, NamedView, PaneContent, Projection, SceneSpec, ViewSpec,
};

const TEST_SIZE: [u32; 2] = [256, 256];
const PAN_STEPS: usize = 128;

fn empty_scene() -> SceneSpec {
    let mut s = SceneSpec::room();
    s.room = None;
    s.array.towers.clear();
    s.floor = None;
    s
}

fn single_emitter_world(radiance: f32) -> WorldFrame {
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::ZERO, pitch: 1.0, supersample: 1 }),
        colours: vec![[0, 0, 0]],
        glow: if radiance > 0.0 { vec![[radiance, radiance, radiance, 1.0]] } else { Vec::new() },
        ring: 16,
        levels: 1,
        world: if radiance > 0.0 { 2120 } else { 2121 },
        ..WorldFrame::default()
    };
    let leaves = vec![Leaf { key: morton::encode([0, 0, 0]), level: 0, count: 1, material: 0 }];
    frame.chunks.insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
    frame
}

fn emitter_plus_wall_world(radiance: f32) -> WorldFrame {
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::ZERO, pitch: 1.0, supersample: 1 }),
        // Black opaque matte occluder wall (`[0, 0, 0]`, `glow = 0`) so `resolve_scratch`
        // directly isolates any leaked emitter bloom without wall diffuse offset.
        colours: vec![[0, 0, 0], [0, 0, 0]],
        glow: vec![[radiance, radiance, radiance, 1.0], [0.0; 4]],
        ring: 16,
        levels: 1,
        world: 2122,
        ..WorldFrame::default()
    };
    // Opaque 11×11 wall at z = 6 covering the (5, 5, 0) emitter in top-down orthographic view
    // so every MSAA sample near the emitter sees wall depth without edge-sample leakage.
    let mut leaves = vec![Leaf { key: morton::encode([5, 5, 0]), level: 0, count: 1, material: 0 }];
    for y in 0..11_u32 {
        for x in 0..11_u32 {
            leaves.push(Leaf { key: morton::encode([x, y, 6]), level: 0, count: 1, material: 1 });
        }
    }
    leaves.sort_by_key(|l| l.key);
    frame.chunks.insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0, 1] }));
    frame
}

fn ortho_top_view(
    side_px: f64,
    emitter_centre_xy: [f64; 2],
    screen_px: [f64; 2],
    size: [u32; 2],
) -> ViewSpec {
    let aspect = f64::from(size[0]) / f64::from(size[1]);
    let slope = (0.5 * FOV_Y_DEGREES).to_radians().tan() * (FRAMING_ASPECT / aspect).max(1.0);
    let half_h_px = 0.5 * f64::from(size[1]);
    let distance = (half_h_px / side_px) / slope;
    let half_w_px = 0.5 * f64::from(size[0]);
    let mut v =
        ViewSpec::framing(&empty_scene(), NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
    v.distance = distance;
    v.target = [
        emitter_centre_xy[0] - (screen_px[0] - half_w_px) / side_px,
        emitter_centre_xy[1] + (screen_px[1] - half_h_px) / side_px,
        1.0,
    ];
    v.look = Some(LookSpec {
        emitter_light: true,
        ambient_occlusion: false,
        daylight: false,
        voxel_colour: false,
        sky: false,
        aerial_perspective: false,
        sun_shadows: false,
        post: Some(PostSpec::beauty()),
    });
    v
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

fn measure_pan(
    gpu: &Gpu,
    renderer: &Renderer,
    target: &PaneTarget,
    side_px: f64,
    flux: f64,
    measure_flicker: bool,
) -> (f64, [f64; 4], Vec<u8>) {
    let scene = empty_scene();
    let rad = (flux / (side_px * side_px)) as f32;
    let world = single_emitter_world(rad);
    let mut totals = Vec::with_capacity(PAN_STEPS);
    let mut probes: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(PAN_STEPS));
    let mut last_rgba = Vec::new();
    let radii = [3_usize, 6, 12, 24];

    for step in 0..PAN_STEPS {
        let t = 2.0 * (step as f64) / (PAN_STEPS as f64);
        let cx = 128.3 + t;
        let cy = 128.423 + 0.6 * t;
        let view = ortho_top_view(side_px, [0.5, 0.5], [cx, cy], TEST_SIZE);
        if step == 0 {
            let cam = Camera::new(&view, 1.0);
            let proj = cam.pixel(Vec3::new(0.5, 0.5, 1.0), TEST_SIZE).expect("in front");
            assert!(
                (proj[0] - cx).abs() < 1.0e-5 && (proj[1] - cy).abs() < 1.0e-5,
                "rig projection mismatch: got {proj:?} vs [{cx}, {cy}]"
            );
        }
        renderer.draw_complete(gpu, target, make_frame(&scene, &view, Some(&world))).unwrap();
        let resolved =
            target.read_hdr_resolved_rgb(gpu).unwrap().expect("HDR route resolve must be populated");
        let sum: f64 = resolved.iter().map(|c| f64::from(c[1])).sum();
        totals.push(sum);
        if measure_flicker {
            let bloom =
                renderer.read_hdr_bloom_rgb(gpu, TEST_SIZE).unwrap().expect("bloom must be populated");
            for (k, &r) in radii.iter().enumerate() {
                let idx = 129 * (TEST_SIZE[0] as usize) + (129 + r);
                probes[k].push(f64::from(bloom[idx][1]));
            }
        }
        if step == PAN_STEPS / 2 {
            last_rgba = gpu.read_rgba8(target.texture()).unwrap();
        }
    }
    let pp = peak_to_peak_variation(&totals);
    let flicker = probes.each_ref().map(|p| if p.is_empty() { 0.0 } else { detrend_poly5_flicker(p) });
    (pp, flicker, last_rgba)
}

#[test]
fn gpu_t_blm5_emitter_splat_rule_flux_flicker_and_controls() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_background_colour(Some([0.0; 3]));
    renderer.set_hdr_post(HdrPost {
        bloom_strength: 0.03,
        bloom_psf: BloomPsf::power_law_px(3.0, 64.0, TEST_SIZE[1]).unwrap(),
        ..HdrPost::OFF
    });
    let target = PaneTarget::new(&gpu, TEST_SIZE);

    let sub6 = [0.05_f64, 0.2, 0.5, 1.3, 2.5, 3.3, 4.37, 5.11, 5.7, 5.85];
    let ge6 = [6.22_f64, 6.96, 7.5, 8.44, 9.55, 11.4, 13.62, 15.84];

    for &side in &sub6 {
        let (pp, flicker, rgba) = measure_pan(&gpu, &renderer, &target, side, 40.0, true);
        assert!(pp <= 0.01, "T-BLM5 sub-6px side={side} flux p-p {:.4}% exceeded 1.0%", pp * 100.0);
        for (&r, &fl) in [3, 6, 12, 24].iter().zip(&flicker) {
            assert!(
                fl <= 0.12,
                "T-BLM5 sub-6px side={side} probe r={r} flicker {:.3}% exceeded 12.0%",
                fl * 100.0
            );
        }
        // Core visibility: emitter at ~1.3 px (or >= 0.5 px) keeps its visible core in Rgba8UnormSrgb.
        if side >= 1.0 {
            let max_code =
                rgba.as_chunks::<4>().0.iter().map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
            assert!(max_code >= 200, "T-BLM5 core at side={side} not visible (max={max_code})");
        }
    }

    for &side in &ge6 {
        let (pp, _flicker, _) = measure_pan(&gpu, &renderer, &target, side, 40.0, false);
        assert!(pp <= 0.10, "T-BLM5 side={side} (>= 6 px) flux p-p {:.3}% exceeded 10.0%", pp * 100.0);
    }

    // Super-bright emitter (`flux = 100_000 > FRAMEBUFFER_CAP = 60_000`) spreads via `splat_footprint`
    // without losing total bloom flux to half-float clamping.
    let super_scene = empty_scene();
    let super_world = single_emitter_world(400_000.0); // side = 0.5 -> area = 0.25 -> flux = 100_000
    let super_view = ortho_top_view(0.5, [0.5, 0.5], [128.35, 128.72], TEST_SIZE);
    renderer.draw_complete(&gpu, &target, make_frame(&super_scene, &super_view, Some(&super_world))).unwrap();
    let super_resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let super_sum: f64 = super_resolved.iter().map(|c| f64::from(c[1])).sum();
    assert!(
        (super_sum - 100_000.0).abs() / 100_000.0 <= 0.02,
        "super-bright splat must conserve 100k flux above 6e4 cap, got {super_sum:.1}"
    );

    // Paired failing controls (tightened to §1 exact bounds: >= 30%, >= 12%, >= 300%, >= 800%):
    renderer.set_splat_control(SplatControl::OnePixelFootprintOnly);
    let (pp_13, _, _) = measure_pan(&gpu, &renderer, &target, 1.3, 40.0, false);
    let (pp_33, _, _) = measure_pan(&gpu, &renderer, &target, 3.3, 40.0, false);
    assert!(pp_13 >= 0.30, "Control 1 (1px) at 1.3 px expected >= 30%, got {:.2}%", pp_13 * 100.0);
    assert!(pp_33 >= 0.12, "Control 1 (1px) at 3.3 px expected >= 12%, got {:.2}%", pp_33 * 100.0);

    renderer.set_splat_control(SplatControl::NoRule);
    let (pp_norule_02, _, _) = measure_pan(&gpu, &renderer, &target, 0.2, 40.0, false);
    assert!(
        pp_norule_02 >= 3.0,
        "Control 2 (NoRule 4x) at 0.2 px expected >= 300%, got {:.2}%",
        pp_norule_02 * 100.0
    );

    let renderer_1x = Renderer::with_samples(&gpu, 1);
    renderer_1x.set_background_colour(Some([0.0; 3]));
    renderer_1x.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    renderer_1x.set_splat_control(SplatControl::NoRule);
    let target_1x = PaneTarget::with_samples(&gpu, TEST_SIZE, 1);
    let (pp_1x_02, _, _) = measure_pan(&gpu, &renderer_1x, &target_1x, 0.2, 40.0, false);
    assert!(pp_1x_02 >= 8.0, "Control 3 (1 sample) at 0.2 px expected >= 800%, got {:.2}%", pp_1x_02 * 100.0);
}

#[test]
fn gpu_t_blm5b_bloom_exclusion_occlusion_and_four_1080p_vram_budget() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");

    // 1. Depth occlusion: 0.5 px emitter at (5.5, 5.5, 1.0) hidden under opaque 11x11 wall at z = 6.
    let renderer = Renderer::new(&gpu);
    renderer.set_background_colour(Some([0.0; 3]));
    renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    let occ_target = PaneTarget::new(&gpu, TEST_SIZE);
    let occ_scene = empty_scene();
    let occ_world = emitter_plus_wall_world(160.0); // side = 0.5 -> flux = 40.0
    let mut occ_view = ortho_top_view(0.5, [5.5, 5.5], [128.5, 128.5], TEST_SIZE);
    occ_view.target[2] = 6.0;

    renderer.set_splat_control(SplatControl::None);
    renderer.draw_complete(&gpu, &occ_target, make_frame(&occ_scene, &occ_view, Some(&occ_world))).unwrap();
    let occ_resolved = occ_target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let occ_sum: f64 = occ_resolved.iter().map(|c| f64::from(c[1])).sum();
    assert!(occ_sum <= 0.05, "occluded sub-6px emitter leaked bloom sum={occ_sum:.4}");

    renderer.set_splat_control(SplatControl::IgnoreDepth);
    renderer.draw_complete(&gpu, &occ_target, make_frame(&occ_scene, &occ_view, Some(&occ_world))).unwrap();
    let leak_resolved = occ_target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let leak_sum: f64 = leak_resolved.iter().map(|c| f64::from(c[1])).sum();
    assert!(leak_sum >= 20.0, "Control 5 (IgnoreDepth) expected bloom leak >= 20, got {leak_sum:.2}");
    renderer.clear_splat_control();
    drop(occ_target);

    // Regression: two sequential stack-allocated `PaneTarget`s dropped between draws without calling
    // `clear_bloom_pyramid()` must neither alias dropped depth views nor leak targets.
    #[inline(never)]
    fn draw_stack_pane(gpu: &Gpu, renderer: &Renderer, frame: Frame<'_>) -> f64 {
        let t = PaneTarget::new(gpu, TEST_SIZE);
        renderer.draw_complete(gpu, &t, frame).unwrap();
        let resolved = t.read_hdr_resolved_rgb(gpu).unwrap().unwrap();
        resolved.iter().map(|c| f64::from(c[1])).sum()
    }
    let unocc_world = single_emitter_world(160.0);
    let unocc_view = ortho_top_view(0.5, [0.5, 0.5], [128.5, 128.5], TEST_SIZE);
    let stack_unocc_sum =
        draw_stack_pane(&gpu, &renderer, make_frame(&occ_scene, &unocc_view, Some(&unocc_world)));
    assert!(stack_unocc_sum >= 35.0, "first stack pane expected >= 35 flux, got {stack_unocc_sum:.2}");
    let stack_occ_sum = draw_stack_pane(&gpu, &renderer, make_frame(&occ_scene, &occ_view, Some(&occ_world)));
    assert!(
        stack_occ_sum <= 0.05,
        "second sequential stack pane must sample its own depth view (not stale target), got {stack_occ_sum:.4}"
    );

    // 2. Lazy allocation: 0 B emitter splat buffers when inactive (no glow / data look / strength = 0).
    renderer.clear_bloom_pyramid();
    let mut ledger_clean = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger_clean);
    let plain_world = single_emitter_world(0.0);
    let plain_view = ortho_top_view(0.5, [0.5, 0.5], [128.5, 128.5], TEST_SIZE);
    let lazy_t = PaneTarget::new(&gpu, TEST_SIZE);
    renderer.draw_complete(&gpu, &lazy_t, make_frame(&occ_scene, &plain_view, Some(&plain_world))).unwrap();
    let mut ledger_no_glow = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger_no_glow);
    assert_eq!(
        ledger_no_glow.gpu_kind(GpuMemoryKind::Indirect).live_bytes,
        ledger_clean.gpu_kind(GpuMemoryKind::Indirect).live_bytes,
        "world without glow must allocate 0 indirect splat buffers"
    );
    drop(lazy_t);

    // 3. 4 × 1080p Targets VRAM delta (`<= 200 MiB`) at Standard & High with glowing emitters active.
    let size_1080 = [1920_u32, 1080];
    let glow_world = single_emitter_world(160.0);
    let mut view_1080 = ortho_top_view(0.5, [0.5, 0.5], [960.5, 540.5], size_1080);

    let r_disp = Renderer::new(&gpu);
    r_disp.set_background_colour(Some([0.0; 3]));
    r_disp.set_hdr_post(HdrPost::OFF);
    let disp_panes: Vec<_> = (0..4).map(|_| PaneTarget::new(&gpu, size_1080)).collect();
    for p in &disp_panes {
        r_disp.draw_complete(&gpu, p, make_frame(&occ_scene, &view_1080, Some(&glow_world))).unwrap();
    }
    let mut l_disp = MemoryLedger::empty();
    r_disp.memory(&gpu, &mut l_disp);
    let base_targets = l_disp.gpu_kind(GpuMemoryKind::Targets).live_bytes;
    drop(disp_panes);
    drop(r_disp);

    for quality in [PostQuality::Standard, PostQuality::High] {
        view_1080.look = Some(LookSpec {
            post: Some(PostSpec { quality, ..PostSpec::beauty() }),
            ..view_1080.look.unwrap()
        });
        let r_hdr = Renderer::new(&gpu);
        r_hdr.set_background_colour(Some([0.0; 3]));
        let hdr_panes: Vec<_> = (0..4).map(|_| PaneTarget::new(&gpu, size_1080)).collect();
        for p in &hdr_panes {
            r_hdr.draw_complete(&gpu, p, make_frame(&occ_scene, &view_1080, Some(&glow_world))).unwrap();
        }
        let mut l_hdr = MemoryLedger::empty();
        r_hdr.memory(&gpu, &mut l_hdr);
        let delta_targets = l_hdr.gpu_kind(GpuMemoryKind::Targets).live_bytes.saturating_sub(base_targets);
        let budget = 200 * 1024 * 1024;
        assert!(
            delta_targets <= budget,
            "T-BLM5b 4x1080p ({quality:?}) Targets delta {:.2} MiB exceeded 200 MiB",
            (delta_targets as f64) / 1048576.0
        );
        drop(hdr_panes);
    }

    // 4. 8-cycle PR-M3 & PR-M2a leak check with active < 6 px splats.
    let cycle_r = Renderer::new(&gpu);
    cycle_r.set_background_colour(Some([0.0; 3]));
    cycle_r.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    let cycle_world = single_emitter_world(160.0);
    let cycle_view = ortho_top_view(0.5, [0.5, 0.5], [128.3, 128.4], TEST_SIZE);
    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let t = PaneTarget::new(&gpu, TEST_SIZE);
            cycle_r.draw_complete(&gpu, &t, make_frame(&occ_scene, &cycle_view, Some(&cycle_world))).unwrap();
            let _ = gpu.read_rgba8(t.texture()).unwrap();
            cycle_r.clear_bloom_pyramid();
        }
        let backend = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        cycle_r.memory(&gpu, &mut ledger);
        assert_eq!(ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes, 0);
        let pr_m3 = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(pr_m3.passed, "cycle {cycle} PR-M3 failed: {pr_m3:?}");
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(leak.gpu_exact_passed && leak.passed, "PR-M2a 8-cycle splat leak: {leak:?}");
}

#[test]
fn gpu_t_blm5d_data_look_ignores_glowing_emitters_and_splats() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    let scene = empty_scene();
    let plain = single_emitter_world(0.0);
    let glowing = single_emitter_world(160.0);

    for style in [DrawStyle::Shaded, DrawStyle::Flat] {
        let mut v = ortho_top_view(0.5, [0.5, 0.5], [128.5, 128.5], TEST_SIZE);
        v.style = style;
        v.look = Some(LookSpec::data());
        let t_plain = PaneTarget::new(&gpu, TEST_SIZE);
        let t_glow = PaneTarget::new(&gpu, TEST_SIZE);
        renderer.draw_complete(&gpu, &t_plain, make_frame(&scene, &v, Some(&plain))).unwrap();
        renderer.draw_complete(&gpu, &t_glow, make_frame(&scene, &v, Some(&glowing))).unwrap();
        assert!(!t_plain.has_hdr_targets() && !t_glow.has_hdr_targets());
        assert_eq!(
            gpu.read_rgba8(t_plain.texture()).unwrap(),
            gpu.read_rgba8(t_glow.texture()).unwrap(),
            "T-BLM5d {style:?} data look must ignore glowing emitters and splats bit for bit"
        );
    }
}
