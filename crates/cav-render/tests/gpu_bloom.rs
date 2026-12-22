//! GPU energy conservation, border non-gain, per-pixel CPU `f32` parity (`<= 2^-10`), PSF `R50`
//! and `R90` encircled energy radii (`<= 15 %`), `strength = 0` forced-route byte identity, and
//! memory-ledger tests for the `Rgba16Float` bloom pyramid (`TASK-S21-19`,
//! `docs/slices/S21/TASK-S21-19-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_bloom --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_bloom`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::bloom::{
    BloomControl, BloomPipelines, BloomPsf, BloomPyramid, bloom_box_pyramid_f32, bloom_pyramid_f16,
    bloom_pyramid_f32, encircled_energy_radius, image_encircled_energy_profile, pyramid_byte_size,
    resolve_psf_weights, target_encircled_energy,
};
use cav_render::daylight::Daylight;
use cav_render::hdr::{HdrPost, HdrRouteError};
use cav_render::sky::SkyMode;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];
const PITCH: f64 = 0.25;

fn sum_green_f64(img: &[[f32; 3]]) -> f64 {
    img.iter().map(|c| f64::from(c[1])).sum()
}

fn exact_emitter_image(size: [u32; 2], cx: f64, cy: f64, side: f64, flux: f64) -> Vec<[f32; 3]> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    let mut img = vec![[0.0_f32; 3]; w * h];
    let radiance = flux / (side * side);
    let (x0, x1) = (cx - 0.5 * side, cx + 0.5 * side);
    let (y0, y1) = (cy - 0.5 * side, cy + 0.5 * side);
    let ix0 = (x0.floor() as i32 - 1).max(0);
    let ix1 = (x1.floor() as i32 + 2).min(w as i32);
    let iy0 = (y0.floor() as i32 - 1).max(0);
    let iy1 = (y1.floor() as i32 + 2).min(h as i32);
    for iy in iy0..iy1 {
        let oy = (y1.min(f64::from(iy + 1)) - y0.max(f64::from(iy))).max(0.0);
        for ix in ix0..ix1 {
            let ox = (x1.min(f64::from(ix + 1)) - x0.max(f64::from(ix))).max(0.0);
            let v = (radiance * ox * oy) as f32;
            img[(iy as usize) * w + (ix as usize)] = [v, v, v];
        }
    }
    img
}

fn leaf(at: [u32; 3], level: u8) -> Leaf {
    Leaf { key: morton::encode(at), level, count: 1, material: 0 }
}

fn set_daylight(renderer: &Renderer, daylight: Daylight) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight = daylight;
}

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
        world: 2119,
        ..WorldFrame::default()
    };
    frame.chunks_mut().insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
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

#[test]
fn gpu_t_blm1_energy_conservation_border_nongain_and_four_paired_failing_controls() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let pipelines = BloomPipelines::new(&gpu);
    let mut pyramid = BloomPyramid::new();

    // 1. Interior emitter far from the border on `1024 x 1024`:
    let n = 1024u32;
    let mut center = vec![[0.0_f32; 3]; (n * n) as usize];
    center[(512 * n + 512) as usize] = [40.0, 40.0, 40.0];

    let gauss = BloomPsf::gaussian_px(6.0, 1080).unwrap();
    let pow = BloomPsf::DEFAULT_POWER_LAW;

    let uni6 = BloomPsf::uniform(6).unwrap();
    for (levels, psf) in [(4usize, gauss), (6, gauss), (6, pow), (6, uni6)] {
        let weights = resolve_psf_weights(psf, 1080, levels).unwrap();
        let gpu_out = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &center, [n, n], &weights, BloomControl::None)
            .expect("GPU bloom eval");
        let cpu_f16 = bloom_pyramid_f16(&center, [n, n], &weights, BloomControl::None, false);

        let gpu_ratio = sum_green_f64(&gpu_out) / 40.0;
        let cpu_f16_ratio = sum_green_f64(&cpu_f16) / 40.0;
        println!(
            "T-BLM1 GPU (L={levels}): gpu_ratio={gpu_ratio:.7}, cpu_f16_ratio={cpu_f16_ratio:.7}, |gpu-1|={:.5e}",
            (gpu_ratio - 1.0).abs()
        );
        assert!(
            (gpu_ratio - 1.0).abs() <= 2.0_f64.powi(-10),
            "T-BLM1 GPU interior energy (L={levels}): |{gpu_ratio:.7} - 1| > 2^-10"
        );
        assert!(
            (gpu_ratio - cpu_f16_ratio).abs() <= 1.0e-6,
            "T-BLM1 GPU vs f16 CPU twin (L={levels}): gpu={gpu_ratio:.7} vs twin={cpu_f16_ratio:.7}"
        );
        if psf == uni6 {
            // Pin the owner-reported criterion disagreement (`TASK-S21-19-report.md` §4,
            // `plan/PROGRESS.md` "Questions for the owner"): 10-bit `Rgba16Float` intermediate
            // storage has 1 ULP = 2^-10 (~9.77e-4), so its quantized sum sits ~1.01e-4 from 1.0
            // (missing the plan's literal 1e-6 while holding §1's 2^-10 and matching the RNE f16
            // CPU twin within 1e-6).
            assert!(
                (gpu_ratio - 1.0).abs() > 1.0e-6,
                "expected Rgba16Float 6-level uniform sum to exceed literal 1e-6 rounding, got {gpu_ratio:.9}"
            );
        }
    }

    // 2. Paired Failing Control 1 (`UnnormalisedAdditive`, weight 1 per level, L = 6 -> ~6.00x):
    let w6_pow = resolve_psf_weights(pow, 1080, 6).unwrap();
    let gpu_add = pipelines
        .evaluate_rgb(&gpu, &mut pyramid, &center, [n, n], &w6_pow, BloomControl::UnnormalisedAdditive)
        .unwrap();
    let add_ratio = sum_green_f64(&gpu_add) / 40.0;
    assert!(
        (5.98..=6.02).contains(&add_ratio),
        "Control 1 (GPU additive weights=1, L=6) must gain ~6.00x, got {add_ratio:.5}"
    );

    // 3. Emitter 3 px from all 4 borders (`sum <= input`), vs Control 3 (`ClampToEdge` -> ~1.061x):
    let b_side = 256u32;
    let w6_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
    for (bx, by) in [(3u32, 128u32), (b_side - 4, 128), (128, 3), (128, b_side - 4)] {
        let mut border = vec![[0.0_f32; 3]; (b_side * b_side) as usize];
        border[(by * b_side + bx) as usize] = [16.0, 16.0, 16.0];
        let gpu_border = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &border, [b_side, b_side], &w6_uni, BloomControl::None)
            .unwrap();
        let r_border = sum_green_f64(&gpu_border) / 16.0;
        assert!(
            (0.40..0.90).contains(&r_border),
            "GPU emitter 3 px from border ({bx}, {by}) must have sum <= input (< 0.90), got {r_border:.6}"
        );
    }
    let mut near_1024 = vec![[0.0_f32; 3]; (n * n) as usize];
    near_1024[(512 * n + 3) as usize] = [16.0, 16.0, 16.0];
    let gpu_clamped = pipelines
        .evaluate_rgb(&gpu, &mut pyramid, &near_1024, [n, n], &w6_uni, BloomControl::ClampToEdge)
        .unwrap();
    let r_clamped = sum_green_f64(&gpu_clamped) / 16.0;
    assert!(
        r_clamped >= 1.05,
        "Control 3 (GPU ClampToEdge 3 px from border) must gain ~1.061x (>= 1.05), got {r_clamped:.6}"
    );

    // 4. Paired Failing Control 4 (`KarisFirstLevel` on a single pixel of flux 40 -> ~0.634, 37% loss):
    let gpu_karis = pipelines
        .evaluate_rgb(&gpu, &mut pyramid, &center, [n, n], &w6_uni, BloomControl::KarisFirstLevel)
        .unwrap();
    let r_karis = sum_green_f64(&gpu_karis) / 40.0;
    assert!(
        (0.62..=0.65).contains(&r_karis),
        "Control 4 (GPU Karis first level, flux 40) must drop to ~0.634, got {r_karis:.6}"
    );

    // 5. Sub-pixel pan invariance vs Paired Failing Control 5 (`HardThreshold1` -> 5..15% variation):
    let pan_size = [256u32, 256u32];
    let w_gauss = resolve_psf_weights(gauss, 1080, 6).unwrap();
    let mut lin_sums = Vec::with_capacity(16);
    let mut thr_sums = Vec::with_capacity(16);
    for s in 0..16 {
        let t = 2.0 * (f64::from(s) / 16.0);
        let im = exact_emitter_image(pan_size, 128.3 + t, 128.3 + 0.6 * t + 0.123, 2.5, 40.0);
        let g_lin =
            pipelines.evaluate_rgb(&gpu, &mut pyramid, &im, pan_size, &w_gauss, BloomControl::None).unwrap();
        lin_sums.push(sum_green_f64(&g_lin));
        let g_thr = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &im, pan_size, &w6_uni, BloomControl::HardThreshold1)
            .unwrap();
        thr_sums.push(sum_green_f64(&g_thr));
    }
    let pp = |vals: &[f64]| -> f64 {
        let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        (hi - lo) / mean
    };
    let gpu_lin_pp = pp(&lin_sums);
    let gpu_thr_pp = pp(&thr_sums);
    assert!(
        gpu_lin_pp <= 2.0_f64.powi(-10),
        "GPU unthresholded sub-pixel pan must conserve total energy within f16 rounding, got {gpu_lin_pp:.4e}"
    );
    assert!(
        (0.10..=0.17).contains(&gpu_thr_pp),
        "Control 5 (GPU hard threshold=1.0, side=2.5 px) must vary ~15 %, got {:.2} %",
        100.0 * gpu_thr_pp
    );
}

#[test]
fn gpu_t_blm2_rgba16float_pyramid_matches_cpu_f32_reference_within_two_to_minus_ten_per_pixel() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let pipelines = BloomPipelines::new(&gpu);
    let mut pyramid = BloomPyramid::new();
    let bound_rel = 2.0_f32.powi(-10); // 9.765625e-4

    for (size, levels, psf) in [
        ([512u32, 512u32], 4usize, BloomPsf::gaussian_px(6.0, 1080).unwrap()),
        ([512, 512], 6, BloomPsf::DEFAULT_POWER_LAW),
        ([320, 180], 6, BloomPsf::DEFAULT_POWER_LAW),
        ([512, 512], 7, BloomPsf::gaussian_px(8.0, 1080).unwrap()),
    ] {
        let (w, h) = (size[0] as usize, size[1] as usize);
        let mut img = vec![[0.0_f32; 3]; w * h];
        let (cx, cy) = (w / 2, h / 2);
        for dy in 0..4 {
            for dx in 0..4 {
                img[(cy + dy) * w + (cx + dx)] = [64.0, 32.0, 16.0];
            }
        }
        img[(cy - 20) * w + (cx - 24)] = [24.0, 48.0, 12.0];

        let weights = resolve_psf_weights(psf, 1080, levels).unwrap();
        let cpu_ref = bloom_pyramid_f32(&img, size, &weights, BloomControl::None);
        let gpu_got = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &img, size, &weights, BloomControl::None)
            .expect("GPU bloom eval");

        let mut worst_rel = 0.0_f32;
        let mut worst_abs_tail = 0.0_f32;
        let mut checked_normal = 0usize;
        for (r, g) in cpu_ref.iter().zip(gpu_got.iter()) {
            for (&rc, &gc) in r.iter().zip(g.iter()) {
                let diff = (gc - rc).abs();
                if rc >= 1.0e-3 {
                    worst_rel = worst_rel.max(diff / rc);
                    checked_normal += 1;
                } else {
                    worst_abs_tail = worst_abs_tail.max(diff);
                }
            }
        }
        assert!(checked_normal >= 500, "expected >= 500 normal-f16 channels, got {checked_normal}");
        assert!(
            worst_rel <= bound_rel,
            "T-BLM2 GPU vs CPU f32 ({size:?}, L={levels}): worst_rel={worst_rel:.5e} > 2^-10 ({bound_rel:.5e})"
        );
        assert!(
            worst_abs_tail <= 2.0e-5,
            "T-BLM2 GPU tail ({size:?}, L={levels}): worst_abs_tail={worst_abs_tail:.5e}"
        );

        // Paired failing control: naive 2x2 box pyramid diverges > 10 % (> 100 x 2^-10).
        let wrong_box = bloom_box_pyramid_f32(&img, size, &weights);
        let box_rel = gpu_got
            .iter()
            .zip(wrong_box.iter())
            .filter(|(g, _)| g[0] >= 1.0e-2)
            .map(|(g, b)| (b[0] - g[0]).abs() / g[0])
            .fold(0.0_f32, f32::max);
        assert!(box_rel > 0.10, "box downsample control must diverge > 10 %, got {box_rel:.4}");
    }
}

#[test]
fn gpu_t_blm3_psf_encircled_energy_radii_match_target_within_fifteen_percent_and_uniform_control_fails() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let pipelines = BloomPipelines::new(&gpu);
    let mut pyramid = BloomPyramid::new();

    let side = 512u32;
    let centre = [256u32, 256u32];
    let mut impulse = vec![[0.0_f32; 3]; (side * side) as usize];
    impulse[(centre[1] * side + centre[0]) as usize] = [64.0, 64.0, 64.0];

    let gauss6 = BloomPsf::gaussian_px(6.0, 1080).unwrap();
    let pow3 = BloomPsf::power_law_px(3.0, 64.0, 1080).unwrap();

    for (name, psf) in [("gaussian_sigma_6", gauss6), ("power_law_r0_3", pow3)] {
        let weights = resolve_psf_weights(psf, 1080, 6).unwrap();
        let target = target_encircled_energy(psf, 1080).unwrap();
        let gpu_bloom = pipelines
            .evaluate_rgb(&gpu, &mut pyramid, &impulse, [side, side], &weights, BloomControl::None)
            .unwrap();
        let realised = image_encircled_energy_profile(&gpu_bloom, [side, side], centre, 64);

        let r50_t = encircled_energy_radius(&target, 0.5);
        let r50_g = encircled_energy_radius(&realised, 0.5);
        let r90_t = encircled_energy_radius(&target, 0.9);
        let r90_g = encircled_energy_radius(&realised, 0.9);
        let err50 = (r50_g - r50_t).abs() / r50_t;
        let err90 = (r90_g - r90_t).abs() / r90_t;
        assert!(
            err50 <= 0.15 && err90 <= 0.15,
            "T-BLM3 GPU {name}: R50={r50_g:.2}/{r50_t:.2} ({:.1}%), R90={r90_g:.2}/{r90_t:.2} ({:.1}%)",
            100.0 * err50,
            100.0 * err90
        );
    }

    // Paired Failing Control 2 (`BloomPsf::uniform(6)`): GPU R90 ~ 43.5 px (fails <= 15 % by > 7x).
    let w_uni = resolve_psf_weights(BloomPsf::uniform(6).unwrap(), 1080, 6).unwrap();
    let gpu_uni = pipelines
        .evaluate_rgb(&gpu, &mut pyramid, &impulse, [side, side], &w_uni, BloomControl::None)
        .unwrap();
    let uni_prof = image_encircled_energy_profile(&gpu_uni, [side, side], centre, 64);
    let r90_uni = encircled_energy_radius(&uni_prof, 0.9);
    assert!(
        (40.0..=46.0).contains(&r90_uni),
        "Control 2 (GPU uniform weights 1/6) must give R90 ~ 43.5 px, got {r90_uni:.2} px"
    );
}

#[test]
fn gpu_t_blm4_strength_zero_is_bit_identical_to_forced_hdr_route_and_ledger_holds_across_cycles() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);
    let town = dev::town();
    let town_world = small_world_frame(&town);

    // 1. Capture `HdrPost::FORCED_IDENTITY` bytes BEFORE any bloom pyramid has ever been allocated.
    assert_eq!(renderer.bloom_pyramid_info(), None);

    let mut wb_beauty = ViewSpec::home(&wb);
    wb_beauty.style = DrawStyle::Shaded;
    wb_beauty.look = Some(LookSpec::beauty());

    let mut town_beauty = ViewSpec::home(&town);
    town_beauty.style = DrawStyle::Shaded;
    town_beauty.target = [0.0, 0.0, 8.0];
    town_beauty.yaw = -45.0;
    town_beauty.pitch = 16.0;
    town_beauty.distance = 220.0;
    town_beauty.look = Some(LookSpec::beauty());

    let mut step_scene = SceneSpec::room();
    step_scene.room = None;
    step_scene.floor = None;
    step_scene.array.towers.clear();
    let step_world = emitter_step_world();
    let mut step_view =
        ViewSpec::framing(&step_scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    step_view.target = [3.5, 4.0, 2.0];
    step_view.yaw += 11.0;
    step_view.pitch = 16.0;
    step_view.distance = 6.5;
    step_view.look = Some(LookSpec { daylight: true, ..LookSpec::data() });

    renderer.set_hdr_post(HdrPost::FORCED_IDENTITY);
    let forced_wb = renderer.render_rgba(&gpu, make_frame(&wb, &wb_beauty, Some(&wb_world)), SIZE).unwrap();
    let forced_town =
        renderer.render_rgba(&gpu, make_frame(&town, &town_beauty, Some(&town_world)), SIZE).unwrap();

    renderer.sky_gpu().lock().unwrap_or_else(std::sync::PoisonError::into_inner).sky.mode =
        SkyMode::Atmosphere;
    let mut sky_view = ViewSpec::home(&step_scene);
    sky_view.style = DrawStyle::Shaded;
    sky_view.pitch = 22.0;
    sky_view.look = Some(LookSpec::beauty());
    let forced_sky = renderer.render_rgba(&gpu, make_frame(&step_scene, &sky_view, None), SIZE).unwrap();
    assert_eq!(
        renderer.bloom_pyramid_info(),
        None,
        "bloom_strength = 0.0 must allocate 0 bloom pyramid textures"
    );

    // Emitter step scene (`radiance = 10.0` over `0.2` wall):
    let default_daylight =
        renderer.world_parts().1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight;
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
    let forced_step =
        renderer.render_rgba(&gpu, make_frame(&step_scene, &step_view, Some(&step_world)), SIZE).unwrap();

    // 2. Paired control: `bloom_strength = 0.03` allocates the `BloomPyramid` and spreads a linear
    //    veil onto the `0.2` wall beside the `10.0` emitter (`> 100` pixels lifted by `>= 2` codes).
    renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    let bloomed_step =
        renderer.render_rgba(&gpu, make_frame(&step_scene, &step_view, Some(&step_world)), SIZE).unwrap();
    assert_eq!(renderer.bloom_pyramid_info(), Some((SIZE, 6)));
    let veil_lifted = forced_step
        .as_chunks::<4>()
        .0
        .iter()
        .zip(bloomed_step.as_chunks::<4>().0.iter())
        .filter(|(base, bloomed)| base[1] < 140 && bloomed[1] >= base[1].saturating_add(2))
        .count();
    assert!(
        veil_lifted > 100,
        "active bloom_strength=0.03 must lift > 100 background pixels near the 10.0 emitter, got {veil_lifted}"
    );

    // 3. `T-BLM4`: EVEN WITH `BloomPyramid` warm and populated from `bloom_strength = 0.03`,
    //    returning to `bloom_strength = 0.0` (across `L in {4, 6, 7}` and `Gaussian` / `PowerLaw`)
    //    reproduces `HdrPost::FORCED_IDENTITY` **bit for bit** (`0` differing bytes)!
    for (levels, psf) in [
        (6u8, BloomPsf::DEFAULT_POWER_LAW),
        (4, BloomPsf::gaussian_px(6.0, 1080).unwrap()),
        (7, BloomPsf::gaussian_px(8.0, 1080).unwrap()),
    ] {
        renderer.set_hdr_post(HdrPost {
            forced: true,
            bloom_strength: 0.0,
            bloom_psf: psf,
            bloom_levels: levels,
            ..HdrPost::OFF
        });
        let got_step =
            renderer.render_rgba(&gpu, make_frame(&step_scene, &step_view, Some(&step_world)), SIZE).unwrap();
        assert_eq!(got_step, forced_step, "T-BLM4 emitter_step_world bytes differed at L={levels}");
    }

    set_daylight(&renderer, default_daylight);
    renderer.set_hdr_post(HdrPost {
        forced: true,
        bloom_strength: 0.0,
        bloom_psf: BloomPsf::gaussian_px(6.0, 1080).unwrap(),
        bloom_levels: 6,
        ..HdrPost::OFF
    });
    assert_eq!(
        renderer.render_rgba(&gpu, make_frame(&wb, &wb_beauty, Some(&wb_world)), SIZE).unwrap(),
        forced_wb,
        "T-BLM4 world_box bytes differed"
    );
    assert_eq!(
        renderer.render_rgba(&gpu, make_frame(&town, &town_beauty, Some(&town_world)), SIZE).unwrap(),
        forced_town,
        "T-BLM4 town bytes differed"
    );
    assert_eq!(
        renderer.render_rgba(&gpu, make_frame(&step_scene, &sky_view, None), SIZE).unwrap(),
        forced_sky,
        "T-BLM4 sky bytes differed"
    );

    // 4. Data-pane refusal and invalid-level refusal with active bloom:
    let mut data_view = wb_beauty.clone();
    data_view.look = Some(LookSpec::data());
    let data_target = PaneTarget::new(&gpu, SIZE);
    renderer.set_hdr_post(HdrPost::OFF);
    renderer.draw_complete(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    let data_baseline = gpu.read_rgba8(data_target.texture()).unwrap();

    renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    renderer.draw_complete(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    assert!(!data_target.has_hdr_targets(), "data pane must never allocate HDR targets under bloom");
    assert_eq!(gpu.read_rgba8(data_target.texture()).unwrap(), data_baseline);
    assert_eq!(
        renderer.draw_hdr_only(&gpu, &data_target, make_frame(&wb, &data_view, Some(&wb_world))),
        Err(HdrRouteError::DataLookRefused)
    );
    drop(data_target);

    renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, bloom_levels: 3, ..HdrPost::OFF });
    assert!(matches!(
        renderer.render_rgba_hdr_only(&gpu, make_frame(&wb, &wb_beauty, Some(&wb_world)), SIZE),
        Err(HdrRouteError::Bloom(_))
    ));

    // 5. Two equal-sized beauty panes share the single `BloomPyramid` (`0` extra chain bytes on pane 2),
    //    and 8 toggle/resize cycles satisfy `PR-M3` and `PR-M2a` (`0`-byte leak).
    renderer.clear_bloom_pyramid();
    let mut ledger_zero = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger_zero);
    let targets_before = ledger_zero.gpu_kind(GpuMemoryKind::Targets).live_bytes;

    renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
    let pane_a = PaneTarget::new(&gpu, SIZE);
    renderer.draw_complete(&gpu, &pane_a, make_frame(&wb, &wb_beauty, Some(&wb_world))).unwrap();
    let mut ledger_one = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger_one);
    let targets_after_one = ledger_one.gpu_kind(GpuMemoryKind::Targets).live_bytes;

    let pane_b = PaneTarget::new(&gpu, SIZE);
    renderer.draw_complete(&gpu, &pane_b, make_frame(&town, &town_beauty, Some(&town_world))).unwrap();
    let mut ledger_two = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger_two);
    let targets_after_two = ledger_two.gpu_kind(GpuMemoryKind::Targets).live_bytes;

    let chain_bytes = pyramid_byte_size(SIZE, 6);
    let px = u64::from(SIZE[0]) * u64::from(SIZE[1]);
    let resolve_bytes = 8 * px;
    // Per-pane HDR targets: `1x Rgba8UnormSrgb` (4 B/px) + `4x depth` (`4 * depth_bps`, i.e. 32 B/px
    // on `Depth32FloatStencil8` or 16 B/px on `Depth24PlusStencil8`) + `1x R32Float` resolved depth
    // (4 B/px) + `4x Rgba16Float` HDR scene (32 B/px) = `72 B/px` on `Depth32FloatStencil8`, while
    // both the `1x Rgba16Float` resolve scratch (8 B/px) and `BloomPyramid` are shared across
    // equal-sized panes (`TASK-S21-22`).
    let depth_bps = cav_gpu::memory::format_bytes_per_sample(cav_render::renderer::depth_format(&gpu.device));
    let pane_bpp = 4 + 4 * depth_bps + 4 + 32;
    let pane_only_bytes = pane_bpp * px;
    assert_eq!(
        targets_after_one - targets_before,
        pane_only_bytes + resolve_bytes + chain_bytes,
        "first HDR beauty pane must allocate {pane_only_bytes} per-pane bytes + {resolve_bytes} shared resolve + {chain_bytes} shared BloomPyramid bytes"
    );
    assert_eq!(
        targets_after_two - targets_after_one,
        pane_only_bytes,
        "second equal-sized pane must share the existing {resolve_bytes}-byte resolve and {chain_bytes}-byte BloomPyramid (0 extra scratch bytes)"
    );
    drop((pane_a, pane_b));

    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let t = PaneTarget::new(&gpu, [480, 270]);
            renderer.set_hdr_post(HdrPost { bloom_strength: 0.03, ..HdrPost::OFF });
            renderer.draw_complete(&gpu, &t, make_frame(&wb, &wb_beauty, Some(&wb_world))).unwrap();
            let _ = gpu.read_rgba8(t.texture()).unwrap();

            renderer.set_hdr_post(HdrPost::OFF);
            renderer.draw_complete(&gpu, &t, make_frame(&wb, &wb_beauty, Some(&wb_world))).unwrap();
            renderer.clear_bloom_pyramid();
            assert_eq!(renderer.bloom_pyramid_info(), None);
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
