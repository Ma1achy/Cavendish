//! GPU integration tests for the bloom quality ladder, shared pyramid memory budget, caps, and
//! shift-variance swim (`TASK-S21-22`, `T-BLM6a`..`T-BLM6d`,
//! `docs/slices/S21/TASK-S21-22-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_bloom_ladder --no-run`)
//! and executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_bloom_ladder`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use cav_gpu::{Gpu, GpuOptions};
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::bloom::{
    BloomControl, BloomFilter, BloomPipelines, BloomPsf, BloomPyramid, bloom_box_pyramid_f32,
    bloom_box_swim_f32, bloom_pyramid_with_filter_f32, resolve_psf_weights,
};
use cav_render::gpu_time::GpuFrameTimes;
use cav_render::hdr::{HdrControl, HdrPost, PostCaps};
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::{LookSpec, PostQuality, PostSpec};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{DrawStyle, PaneContent, SceneSpec, ViewSpec, dev};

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

fn town_beauty_view(town: &SceneSpec, quality: PostQuality) -> ViewSpec {
    let mut view = ViewSpec::home(town);
    view.style = DrawStyle::Shaded;
    view.target = [0.0, 0.0, 8.0];
    view.yaw = -45.0;
    view.pitch = 16.0;
    view.distance = 220.0;
    view.look =
        Some(LookSpec { post: Some(PostSpec { quality, ..PostSpec::beauty() }), ..LookSpec::beauty() });
    view
}

fn median_of(mut vals: Vec<f64>) -> f64 {
    assert!(!vals.is_empty());
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) { 0.5 * (vals[mid - 1] + vals[mid]) } else { vals[mid] }
}

fn sum_scope(times: &GpuFrameTimes, name: &str) -> f64 {
    times.scopes.iter().filter(|s| s.name == name).map(|s| s.ms).sum()
}

fn gpu_bloom_swim(
    gpu: &Gpu,
    pipelines: &BloomPipelines,
    pyramid: &mut BloomPyramid,
    size: [u32; 2],
    weights: &[f32],
    filter: BloomFilter,
    prefilter: bool,
) -> f64 {
    let (w, h) = (size[0] as usize, size[1] as usize);
    let cy = h / 2;
    let x0 = (w / 2).saturating_sub(32).max(64).min(w.saturating_sub(65));
    let mut base_in = vec![[0.0_f32; 3]; w * h];
    base_in[cy * w + x0] = [1.0, 1.0, 1.0];
    let base = pipelines
        .evaluate_rgb_filtered(gpu, pyramid, &base_in, size, weights, filter, prefilter, BloomControl::None)
        .unwrap();
    let base_l1: f64 = base.iter().map(|c| f64::from(c[1].abs())).sum();
    let mut worst = 0.0_f64;
    for dx in 0..64usize {
        let mut shifted_in = vec![[0.0_f32; 3]; w * h];
        shifted_in[cy * w + (x0 + dx)] = [1.0, 1.0, 1.0];
        let b = pipelines
            .evaluate_rgb_filtered(
                gpu,
                pyramid,
                &shifted_in,
                size,
                weights,
                filter,
                prefilter,
                BloomControl::None,
            )
            .unwrap();
        let mut diff_l1 = 0.0_f64;
        for y in 0..h {
            for x in 0..w {
                let ref_val = if x >= dx { base[y * w + (x - dx)][1] } else { 0.0 };
                diff_l1 += f64::from((b[y * w + x][1] - ref_val).abs());
            }
        }
        worst = worst.max(diff_l1 / base_l1);
    }
    worst
}

#[test]
fn gpu_t_blm6a_quality_ladder_parity_energy_and_1080p_cost() {
    let gpu = Gpu::with_options(GpuOptions { timing: true, statistics: false })
        .expect("the GPU tier needs an adapter");
    let pipelines = BloomPipelines::new(&gpu);
    let mut pyramid = BloomPyramid::new();
    let bound_rel = 2.0_f64.powi(-10);

    // 1. Standalone GPU parity & energy for `Low` (`DualKawase`, L=4) and `High` (`binomial5 + Cod13`, L=7):
    let side = 256u32;
    let mut imp = vec![[0.0_f32; 3]; (side * side) as usize];
    imp[(128 * side + 128) as usize] = [40.0, 32.0, 24.0];

    let w4 = resolve_psf_weights(BloomPsf::DEFAULT_POWER_LAW, 1080, 4).unwrap();
    let gpu_low = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &imp,
            [side, side],
            &w4,
            BloomFilter::DualKawase,
            false,
            BloomControl::None,
        )
        .unwrap();
    let cpu_low = bloom_pyramid_with_filter_f32(
        &imp,
        [side, side],
        &w4,
        BloomFilter::DualKawase,
        false,
        BloomControl::None,
    );
    let low_sum: f64 = gpu_low.iter().map(|c| f64::from(c[1])).sum();
    assert!((low_sum / 32.0 - 1.0).abs() <= bound_rel, "GPU Low energy: {}", low_sum / 32.0);
    for (r, g) in cpu_low.iter().zip(gpu_low.iter()) {
        for c in 0..3 {
            let d = f64::from((g[c] - r[c]).abs());
            if r[c] >= 1.0e-3 {
                assert!(d / f64::from(r[c]) <= bound_rel, "GPU Low parity err {}", d / f64::from(r[c]));
            }
        }
    }
    // Paired controls on `Low`:
    let w4_uni = resolve_psf_weights(BloomPsf::uniform(4).unwrap(), 1080, 4).unwrap();
    let mut border = vec![[0.0_f32; 3]; (side * side) as usize];
    border[(128 * side) as usize] = [1.0, 1.0, 1.0];
    let gpu_low_zero = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &border,
            [side, side],
            &w4_uni,
            BloomFilter::DualKawase,
            false,
            BloomControl::None,
        )
        .unwrap();
    assert!(gpu_low_zero.iter().map(|c| f64::from(c[1])).sum::<f64>() < 0.75);
    let gpu_low_clamp = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &border,
            [side, side],
            &w4_uni,
            BloomFilter::DualKawase,
            false,
            BloomControl::ClampToEdge,
        )
        .unwrap();
    assert!(gpu_low_clamp.iter().map(|c| f64::from(c[1])).sum::<f64>() > 1.0);
    let gpu_low_add = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &imp,
            [side, side],
            &w4_uni,
            BloomFilter::DualKawase,
            false,
            BloomControl::UnnormalisedAdditive,
        )
        .unwrap();
    assert!((gpu_low_add.iter().map(|c| f64::from(c[1])).sum::<f64>() / 32.0 - 4.0).abs() <= 0.01);
    let wrong_box = bloom_box_pyramid_f32(&imp, [side, side], &w4);
    let box_rel = cpu_low
        .iter()
        .zip(wrong_box.iter())
        .filter(|(r, _)| r[0] >= 1.0e-2)
        .map(|(r, b)| (b[0] - r[0]).abs() / r[0])
        .fold(0.0_f32, f32::max);
    assert!(box_rel > 0.10);

    // `High` (`binomial5 + Cod13`, L=7): GPU pixel parity on 256^2 + interior energy on 2048^2 +
    // unprefiltered peak control:
    let w7 = resolve_psf_weights(BloomPsf::DEFAULT_POWER_LAW, 1080, 7).unwrap();
    let gpu_hi_small = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &imp,
            [side, side],
            &w7,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        )
        .unwrap();
    let cpu_hi_small =
        bloom_pyramid_with_filter_f32(&imp, [side, side], &w7, BloomFilter::Cod13, true, BloomControl::None);
    for (r, g) in cpu_hi_small.iter().zip(gpu_hi_small.iter()) {
        for c in 0..3 {
            let d = f64::from((g[c] - r[c]).abs());
            if r[c] >= 1.0e-3 {
                assert!(d / f64::from(r[c]) <= bound_rel, "GPU High parity err {}", d / f64::from(r[c]));
            }
        }
    }
    let gpu_no_pre = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &imp,
            [side, side],
            &w7,
            BloomFilter::Cod13,
            false,
            BloomControl::None,
        )
        .unwrap();
    let c_idx = (128 * side + 128) as usize;
    assert!((gpu_no_pre[c_idx][0] - gpu_hi_small[c_idx][0]).abs() / gpu_hi_small[c_idx][0] > 0.10);

    // `High` 3 px border non-gain vs `ClampToEdge` (`>= 1.05x`):
    let w6_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
    let mut border_hi = vec![[0.0_f32; 3]; (side * side) as usize];
    border_hi[(128 * side + 3) as usize] = [1.0, 1.0, 1.0];
    let gpu_hi_zero = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &border_hi,
            [side, side],
            &w6_uni,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        )
        .unwrap();
    assert!(gpu_hi_zero.iter().map(|c| f64::from(c[1])).sum::<f64>() < 0.90);
    let gpu_hi_clamp = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &border_hi,
            [side, side],
            &w6_uni,
            BloomFilter::Cod13,
            true,
            BloomControl::ClampToEdge,
        )
        .unwrap();
    assert!(gpu_hi_clamp.iter().map(|c| f64::from(c[1])).sum::<f64>() >= 1.05);

    let big = 2048u32;
    let mut imp_big = vec![[0.0_f32; 3]; (big * big) as usize];
    imp_big[(1024 * big + 1024) as usize] = [40.0, 32.0, 24.0];
    let gpu_hi_big = pipelines
        .evaluate_rgb_filtered(
            &gpu,
            &mut pyramid,
            &imp_big,
            [big, big],
            &w7,
            BloomFilter::Cod13,
            true,
            BloomControl::None,
        )
        .unwrap();
    let hi_big_ratio = gpu_hi_big.iter().map(|c| f64::from(c[1])).sum::<f64>() / 32.0;
    assert!((hi_big_ratio - 1.0).abs() <= bound_rel, "GPU High 2048^2 L=7 energy: {hi_big_ratio}");
    drop(imp_big);
    drop(gpu_hi_big);
    drop(pyramid);

    // 2. Full `Renderer` tier check & `1920 × 1080` beauty `town` timing:
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let town = dev::town();
    let town_world = small_world_frame(&town);
    let size_1080p = [1920, 1080];
    let target = PaneTarget::new(&gpu, size_1080p);

    // `Off` skips HDR targets and matches `post: None` bit-for-bit:
    let mut no_post_view = town_beauty_view(&town, PostQuality::Off);
    no_post_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });
    renderer.draw_complete(&gpu, &target, make_frame(&town, &no_post_view, Some(&town_world))).unwrap();
    let px_none = gpu.read_rgba8(target.texture()).unwrap();
    let off_view = town_beauty_view(&town, PostQuality::Off);
    renderer.draw_complete(&gpu, &target, make_frame(&town, &off_view, Some(&town_world))).unwrap();
    assert!(!target.has_hdr_targets(), "PostQuality::Off must allocate 0 HDR targets");
    assert_eq!(gpu.read_rgba8(target.texture()).unwrap(), px_none);

    if !renderer.gpu_timer().available() {
        eprintln!("gpu_t_blm6a timing: adapter `{}` lacks TIMESTAMP_QUERY", gpu.adapter_report());
        return;
    }

    // Warm up the GPU clocks (`P0`) before measuring any tier so `Low` is not timed on cold `P8`.
    let warm_view = town_beauty_view(&town, PostQuality::High);
    for _ in 0..12 {
        renderer.draw_complete(&gpu, &target, make_frame(&town, &warm_view, Some(&town_world))).unwrap();
        assert!(renderer.gpu_timer().settle(&gpu, Duration::from_secs(2)));
    }
    let _ = renderer.gpu_timer().drain_results();

    let measure_tier = |quality: PostQuality| -> (f64, f64, f64, Vec<f64>) {
        let view = town_beauty_view(&town, quality);
        let expected_levels = match quality {
            PostQuality::Off => unreachable!(),
            PostQuality::Low => 4,
            PostQuality::Standard => 6,
            PostQuality::High => 7,
        };
        let _ = renderer.gpu_timer().drain_results();
        for _ in 0..8 {
            renderer.draw_complete(&gpu, &target, make_frame(&town, &view, Some(&town_world))).unwrap();
            assert!(renderer.gpu_timer().settle(&gpu, Duration::from_secs(2)));
        }
        assert_eq!(renderer.bloom_pyramid_info(), Some((size_1080p, expected_levels)));
        let _ = renderer.gpu_timer().drain_results();
        for _ in 0..20 {
            renderer.draw_complete(&gpu, &target, make_frame(&town, &view, Some(&town_world))).unwrap();
            assert!(renderer.gpu_timer().settle(&gpu, Duration::from_secs(2)));
        }
        let samples = renderer.gpu_timer().drain_results();
        assert!(samples.len() >= 18, "expected >= 18 samples for {quality:?}, got {}", samples.len());
        let pre = median_of(samples.iter().map(|r| sum_scope(r, "gpu.bloom_prefilter")).collect());
        let down = median_of(samples.iter().map(|r| sum_scope(r, "gpu.bloom_down")).collect());
        let up = median_of(samples.iter().map(|r| sum_scope(r, "gpu.bloom_up")).collect());
        let res = median_of(samples.iter().map(|r| sum_scope(r, "gpu.hdr_resolve")).collect());
        let fin = median_of(samples.iter().map(|r| sum_scope(r, "gpu.hdr_final")).collect());
        let chains: Vec<f64> = samples
            .iter()
            .map(|r| {
                sum_scope(r, "gpu.bloom_prefilter")
                    + sum_scope(r, "gpu.bloom_down")
                    + sum_scope(r, "gpu.bloom_up")
            })
            .collect();
        let chain_med = median_of(chains.clone());
        let post_med = median_of(
            samples
                .iter()
                .map(|r| {
                    sum_scope(r, "gpu.hdr_resolve")
                        + sum_scope(r, "gpu.bloom_prefilter")
                        + sum_scope(r, "gpu.bloom_down")
                        + sum_scope(r, "gpu.bloom_up")
                        + sum_scope(r, "gpu.hdr_final")
                })
                .collect(),
        );
        let frame_med = median_of(samples.iter().map(|r| r.frame_ms).collect());
        eprintln!(
            "T-BLM6a 1080p {quality:?} on `{}`: resolve={res:.4}ms, prefilter={pre:.4}ms, \
             down={down:.4}ms, up={up:.4}ms, final={fin:.4}ms | chain={chain_med:.4}ms, \
             post_total={post_med:.4}ms, frame={frame_med:.4}ms",
            gpu.adapter_report()
        );
        (chain_med, post_med, frame_med, chains)
    };

    let (low_chain, _, _, _) = measure_tier(PostQuality::Low);
    let (std_chain, _, _, std_windows) = measure_tier(PostQuality::Standard);
    let (high_chain, _, _, _) = measure_tier(PostQuality::High);

    assert!(low_chain < high_chain, "Low ({low_chain:.4} ms) must cost less than High ({high_chain:.4} ms)");
    assert!((0.0..5.0).contains(&std_chain), "Standard 1080p bloom chain {std_chain:.4} ms out of range");
    let first_half = median_of(std_windows[..std_windows.len() / 2].to_vec());
    let second_half = median_of(std_windows[std_windows.len() / 2..].to_vec());
    assert!(
        second_half <= first_half * 1.25 + 0.05,
        "Standard 1080p stability: second={second_half:.4} ms vs first*1.25={:.4} ms",
        first_half * 1.25
    );
}

#[test]
fn gpu_t_blm6b_four_1080p_panes_share_chain_within_200_mib_and_per_pane_control_exceeds() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());

    let size = [1920u32, 1080u32];
    let limit_bytes: u64 = 200 * 1024 * 1024;
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);
    let mut data_view = ViewSpec::home(&wb);
    data_view.style = DrawStyle::Shaded;
    data_view.look = Some(LookSpec::data());

    let targets_live = || -> u64 {
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        ledger.gpu_kind(GpuMemoryKind::Targets).live_bytes
    };

    // 1. Baseline: 4 `1920 × 1080` panes in Display route (`4x depth` + `R32Float resolve` + `Rgba8`):
    let disp_panes: Vec<PaneTarget> = (0..4).map(|_| PaneTarget::new(&gpu, size)).collect();
    for p in &disp_panes {
        renderer.draw_complete(&gpu, p, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    }
    let targets_display = targets_live();
    drop(disp_panes);
    renderer.clear_bloom_pyramid();

    // 2. Shared chain (`Standard`, 6 levels) across 4 equal-sized `1920 × 1080` panes:
    let std_view = ViewSpec { look: Some(LookSpec::beauty()), ..data_view.clone() };
    let std_panes: Vec<PaneTarget> = (0..4).map(|_| PaneTarget::new(&gpu, size)).collect();
    for p in &std_panes {
        renderer.draw_complete(&gpu, p, make_frame(&wb, &std_view, Some(&wb_world))).unwrap();
    }
    let targets_std = targets_live();
    let delta_std = targets_std.saturating_sub(targets_display);
    let std_mib = (delta_std as f64) / f64::from(1u32 << 20);
    eprintln!("T-BLM6b 4×1080p Standard shared delta = {delta_std} B ({std_mib:.2} MiB <= 200 MiB)");
    assert!(delta_std <= limit_bytes, "4×1080p Standard shared delta {std_mib:.2} MiB exceeded 200 MiB");
    drop(std_panes);
    renderer.clear_bloom_pyramid();

    // 3. Shared chain (`High`, 7 levels + prefilter) across 4 equal-sized `1920 × 1080` panes:
    let high_view = ViewSpec {
        look: Some(LookSpec {
            post: Some(PostSpec { quality: PostQuality::High, ..PostSpec::beauty() }),
            ..LookSpec::beauty()
        }),
        ..data_view.clone()
    };
    let high_panes: Vec<PaneTarget> = (0..4).map(|_| PaneTarget::new(&gpu, size)).collect();
    for p in &high_panes {
        renderer.draw_complete(&gpu, p, make_frame(&wb, &high_view, Some(&wb_world))).unwrap();
    }
    let delta_high = targets_live().saturating_sub(targets_display);
    let high_mib = (delta_high as f64) / f64::from(1u32 << 20);
    eprintln!("T-BLM6b 4×1080p High shared delta     = {delta_high} B ({high_mib:.2} MiB <= 200 MiB)");
    assert!(delta_high <= limit_bytes, "4×1080p High shared delta {high_mib:.2} MiB exceeded 200 MiB");
    drop(high_panes);
    renderer.clear_bloom_pyramid();

    // 4. Paired failing control (`HdrControl::ChainPerPane`): one resolve + BloomPyramid per pane > 200 MiB:
    renderer.set_hdr_post(HdrPost {
        bloom_strength: 0.03,
        control: HdrControl::ChainPerPane,
        ..HdrPost::OFF
    });
    let ctrl_panes: Vec<PaneTarget> = (0..4).map(|_| PaneTarget::new(&gpu, size)).collect();
    for p in &ctrl_panes {
        renderer.draw_complete(&gpu, p, make_frame(&wb, &std_view, Some(&wb_world))).unwrap();
    }
    let delta_ctrl = targets_live().saturating_sub(targets_display);
    let ctrl_mib = (delta_ctrl as f64) / f64::from(1u32 << 20);
    eprintln!("T-BLM6b 4×1080p ChainPerPane control  = {delta_ctrl} B ({ctrl_mib:.2} MiB > 200 MiB)");
    assert!(
        delta_ctrl > limit_bytes,
        "T-BLM6b ChainPerPane control must exceed 200 MiB, got {ctrl_mib:.2} MiB"
    );
    renderer.clear_hdr_post();
    drop(ctrl_panes);
    renderer.clear_bloom_pyramid();

    // 5. 8 toggle/drop cycles satisfy `PR-M3` and `PR-M2a` (`0`-byte leak):
    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let p = PaneTarget::new(&gpu, [480, 270]);
            renderer.draw_complete(&gpu, &p, make_frame(&wb, &high_view, Some(&wb_world))).unwrap();
            renderer.clear_bloom_pyramid();
        }
        let backend = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        let pr_m3 = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(pr_m3.passed, "cycle {cycle} PR-M3 failed: {pr_m3:?}");
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(leak.gpu_exact_passed && leak.passed, "PR-M2a leak detected");
}

#[test]
fn gpu_t_blm6c_time_memory_pane_size_caps_web_phone_off_and_badges() {
    let gpu = Gpu::with_options(GpuOptions { timing: true, statistics: false })
        .expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let town = dev::town();
    let town_world = small_world_frame(&town);
    let size = [1920u32, 1080u32];
    let target = PaneTarget::new(&gpu, size);

    // 1. Web & phone defaults put uncustomised `LookSpec::beauty()` on `Off` (`0` HDR targets):
    let beauty_view = town_beauty_view(&town, PostQuality::Standard);
    for (name, caps) in [("web", PostCaps::web()), ("phone", PostCaps::phone())] {
        let off_target = PaneTarget::new(&gpu, [640, 360]);
        renderer.set_post_caps(caps);
        renderer
            .draw_complete(&gpu, &off_target, make_frame(&town, &beauty_view, Some(&town_world)))
            .unwrap();
        assert!(!off_target.has_hdr_targets(), "{name} default must be Off (0 HDR targets)");
        assert!(renderer.world_counts().1.iter().all(|n| !n.contains("capped")));
    }

    // 2. Pane size cap steps `High` down to `Standard` with badge, while `uncapped()` keeps `High`:
    let high_view = town_beauty_view(&town, PostQuality::High);
    renderer.reset_post_caps();
    renderer.set_post_caps(PostCaps { max_high_pixels: 1_500_000, ..PostCaps::uncapped() });
    renderer.draw_complete(&gpu, &target, make_frame(&town, &high_view, Some(&town_world))).unwrap();
    assert_eq!(renderer.bloom_pyramid_info(), Some((size, 6)));
    assert!(
        renderer.world_counts().1.iter().any(|n| n == "post: capped (pane size)"),
        "{:?}",
        renderer.world_counts().1
    );

    // 3. Per-pane memory cap steps `High` down to `Standard` with badge:
    renderer.reset_post_caps();
    renderer.set_post_caps(PostCaps { pane_memory_cap_bytes: Some(110 << 20), ..PostCaps::uncapped() });
    renderer.draw_complete(&gpu, &target, make_frame(&town, &high_view, Some(&town_world))).unwrap();
    assert_eq!(renderer.bloom_pyramid_info(), Some((size, 6)));
    assert!(
        renderer.world_counts().1.iter().any(|n| n == "post: capped (pane memory)"),
        "{:?}",
        renderer.world_counts().1
    );

    // 4. Per-frame time cap stays under budget with `"post: capped (frame time)"`, whereas the
    //    same scene with `uncapped()` exceeds the cap:
    if !renderer.gpu_timer().available() {
        eprintln!("gpu_t_blm6c timing: adapter lacks TIMESTAMP_QUERY");
        return;
    }

    let sample_ms = |view: &ViewSpec, n_warm: usize, n_meas: usize| -> Vec<f64> {
        let _ = renderer.gpu_timer().drain_results();
        for _ in 0..n_warm {
            renderer.draw_complete(&gpu, &target, make_frame(&town, view, Some(&town_world))).unwrap();
            assert!(renderer.gpu_timer().settle(&gpu, Duration::from_secs(2)));
        }
        let _ = renderer.gpu_timer().drain_results();
        for _ in 0..n_meas {
            renderer.draw_complete(&gpu, &target, make_frame(&town, view, Some(&town_world))).unwrap();
            assert!(renderer.gpu_timer().settle(&gpu, Duration::from_secs(2)));
        }
        renderer.gpu_timer().drain_results().into_iter().map(|r| r.frame_ms).collect()
    };

    renderer.reset_post_caps();
    renderer.set_post_caps(PostCaps::uncapped());
    let off_view = town_beauty_view(&town, PostQuality::Off);
    let t_off = median_of(sample_ms(&off_view, 4, 12));
    let t_high = median_of(sample_ms(&high_view, 4, 12));
    let cap_ms = t_off + 0.50 * (t_high - t_off).max(0.10);
    eprintln!("T-BLM6c time cap: T_off={t_off:.4}ms, T_high={t_high:.4}ms, cap={cap_ms:.4}ms");
    assert!(t_high > cap_ms, "T_high ({t_high:.4} ms) must exceed cap ({cap_ms:.4} ms)");
    assert!(renderer.world_counts().1.iter().all(|n| !n.contains("capped (frame time)")));

    renderer.reset_post_caps();
    renderer.set_post_caps(PostCaps { frame_time_cap_ms: Some(cap_ms), ..PostCaps::uncapped() });
    let capped_frames = sample_ms(&high_view, 6, 12);
    let t_capped_settled = median_of(capped_frames);
    eprintln!("T-BLM6c capped settled median = {t_capped_settled:.4}ms (<= {cap_ms:.4}ms)");
    assert!(
        t_capped_settled <= cap_ms,
        "capped settled median {t_capped_settled:.4} ms exceeded cap {cap_ms:.4} ms"
    );
    assert!(
        renderer.world_counts().1.iter().any(|n| n == "post: capped (frame time)"),
        "expected frame-time badge, got {:?}",
        renderer.world_counts().1
    );
}

#[test]
fn gpu_t_blm6d_swim_standard_and_high_on_gpu_and_box_control() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let pipelines = BloomPipelines::new(&gpu);
    let mut pyramid = BloomPyramid::new();
    let size = [256u32, 256u32];

    let w6_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
    let w7_pow = resolve_psf_weights(BloomPsf::DEFAULT_POWER_LAW, 1080, 7).unwrap();

    let swim_std = gpu_bloom_swim(&gpu, &pipelines, &mut pyramid, size, &w6_uni, BloomFilter::Cod13, false);
    let swim_high_6 = gpu_bloom_swim(&gpu, &pipelines, &mut pyramid, size, &w6_uni, BloomFilter::Cod13, true);
    let swim_high_7 = gpu_bloom_swim(&gpu, &pipelines, &mut pyramid, size, &w7_pow, BloomFilter::Cod13, true);
    let swim_box = bloom_box_swim_f32(size, &w6_uni);

    eprintln!(
        "T-BLM6d swim GPU: std_6={:.2}%, high_6={:.2}%, high_7_pow={:.2}%, box_6_ctrl={:.2}%",
        swim_std * 100.0,
        swim_high_6 * 100.0,
        swim_high_7 * 100.0,
        swim_box * 100.0
    );
    assert!(swim_std <= 0.06, "Standard GPU swim {:.2}% > 6.0%", swim_std * 100.0);
    assert!(swim_high_6 <= 0.045, "High (6-lvl uniform) GPU swim {:.2}% > 4.5%", swim_high_6 * 100.0);
    assert!(swim_high_7 <= 0.045, "High (7-lvl power-law) GPU swim {:.2}% > 4.5%", swim_high_7 * 100.0);
    assert!(swim_box >= 0.40, "2x2 box control swim {:.2}% < 40%", swim_box * 100.0);
}
