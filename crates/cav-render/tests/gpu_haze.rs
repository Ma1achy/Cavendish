//! Volumetric haze around emitters from the S21-10 light volume (`TASK-S21-23`, `T-HAZE1`,
//! `docs/slices/S21/TASK-S21-23-report.md`).
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_haze`) and executed
//! on the build PC's GTX 1660 SUPER by the coordinator (`cargo test -p cav-render --test gpu_haze`).

use std::collections::{BTreeMap, BTreeSet};

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::ChunkKey;
use cav_gpu::Gpu;
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::haze::{HazeCaps, HazeControl, HazeParams, closed_form_point_haze};
use cav_render::light_shadow::VoxelSource;
use cav_render::light_volume::LightVolume;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

struct Lamps(BTreeMap<[i64; 3], Emission>);

impl EmitterField for Lamps {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .0
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.0.contains_key(&cell))
    }
}

fn bare_scene() -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    scene
}

fn make_frame<'a>(scene: &'a SceneSpec, view: &'a ViewSpec) -> Frame<'a> {
    Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: None,
        lod: None,
    }
}

fn build_and_fill_volume(
    gpu: &Gpu,
    pitch: f64,
    lamps: BTreeMap<[i64; 3], Emission>,
    solid_source: Option<(VoxelSource, [i64; 3], [i64; 3])>,
    eye: [f64; 3],
    fetch_target: [f64; 3],
) -> LightVolume {
    let lamp_cells: BTreeSet<[i64; 3]> = lamps.keys().copied().collect();
    let field = Lamps(lamps);
    let chunks: Vec<ChunkKey> =
        field.0.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&field, &chunks, 4, 1).expect("emitter tree");
    let has_shadows = solid_source.is_some();
    let light_scene = LightScene::new(
        &field,
        &tree,
        None,
        LightParams { shadows: has_shadows, ..LightParams::new(pitch, [0.0; 3]) },
    )
    .expect("light scene");

    let mut volume = LightVolume::new(gpu, pitch);
    volume.set_scene(gpu, &light_scene.flatten()).expect("set scene");
    let solid_bounds = solid_source.as_ref().map(|(_, lo, hi)| (*lo, *hi));
    if let Some((source, _, _)) = solid_source {
        volume.set_shadows(Some(source));
    }

    let solid_fn: Box<dyn Fn(usize, [i64; 3]) -> bool> = Box::new(move |level: usize, cell: [i64; 3]| {
        let vox = cav_render::light_volume::cell_voxels(level);
        if level == 0
            && lamp_cells.iter().any(|l| (0..3).all(|a| cell[a] * vox <= l[a] && l[a] < (cell[a] + 1) * vox))
        {
            return true;
        }
        if let Some((lo_v, hi_v)) = solid_bounds {
            let c_vox = [0, 1, 2].map(|a| cell[a] * vox + vox / 2);
            return (0..3).all(|a| lo_v[a] <= c_vox[a] && c_vox[a] < hi_v[a]);
        }
        false
    });

    let mut settled = false;
    for _ in 0..2_000 {
        let mut encoder =
            gpu.device.create_command_encoder(&cav_gpu::wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(gpu, &mut encoder, eye, 1 << 20, &*solid_fn);
        gpu.queue.submit([encoder.finish()]);
        volume.submitted();
        gpu.wait_idle().expect("wait idle during light volume fill");
        if fills.is_empty() {
            settled = true;
            break;
        }
    }
    assert!(settled, "LightVolume must finish filling all three levels");
    volume.set_fetch(gpu, &volume.fetch_for(fetch_target));
    gpu.wait_idle().expect("wait idle after fetch");
    volume
}

fn attach_volume(renderer: &Renderer, volume: Option<&LightVolume>) {
    renderer
        .world_parts()
        .1
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .set_light_volume(volume, Vec3::ZERO);
}

#[test]
fn gpu_t_haze1a_marched_plus_analytic_core_matches_closed_form_and_volume_only_control_fails() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    let scene = bare_scene();

    // Odd dimensions (`65 × 65` -> half `33 × 33`) put pixel `(16, 16)` on exact NDC `(0, 0)`.
    let size = [65u32, 65];
    let target = PaneTarget::with_samples(&gpu, size, 1);
    renderer.set_haze_caps(HazeCaps::uncapped());

    for &cell_m in &[0.5_f32, 1.0, 2.0] {
        let pitch = f64::from(cell_m) * 0.5;
        let mut lamp_map = BTreeMap::new();
        lamp_map.insert(
            [0, 0, 0],
            Emission::from_linear_rgb([180.0, 120.0, 60.0], true).expect("valid lamp emission"),
        );
        let volume = build_and_fill_volume(&gpu, pitch, lamp_map, None, [0.0; 3], [0.0; 3]);
        attach_volume(&renderer, Some(&volume));

        let core = volume.haze_cores()[0];
        let lamp_pos = core.pos_m;
        let power4 = core.power_over_4pi;
        let eps_m = core.eps_m;
        let half_dist = 14.0_f32 * cell_m;
        let t_max = 2.0 * half_dist;

        let mut worst_far = 0.0_f32;
        for &hc in &[0.25_f32, 0.5, 2.0, 3.0, 4.0] {
            let h = hc * cell_m;
            let mut view =
                ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
            view.target = [f64::from(lamp_pos[0] + h), f64::from(lamp_pos[1]), f64::from(lamp_pos[2])];
            view.distance = f64::from(half_dist);
            view.look =
                Some(LookSpec { haze: true, daylight: false, post: None, sky: false, ..LookSpec::data() });

            // `ViewSpec::South` puts eye at `(target.x, target.y - distance, target.z)` looking `+Y`.
            let ro = [lamp_pos[0] + h, lamp_pos[1] - half_dist, lamp_pos[2]];
            let rd = [0.0_f32, 1.0, 0.0];
            let closed = closed_form_point_haze(ro, rd, t_max, lamp_pos, power4, eps_m, 0.02);

            let prod = HazeParams {
                sigma_s: 0.02,
                max_distance_m: t_max,
                steps: 56,
                core_radius_cells: 1.75,
                core_eps_m: eps_m,
                warp_alpha: 1.0,
                control: HazeControl::None,
            };
            renderer.set_haze_params(prod);
            // Update `volume`'s fetch origin to match `view.target` so world & ray align identically.
            volume.set_fetch(&gpu, &volume.fetch_for(view.target));
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();

            let half = renderer.read_haze_half_res_rgb(&gpu).unwrap().expect("haze scratch allocated");
            let half_dims = renderer.haze_half_res_size().expect("half-res dims");
            assert_eq!(half_dims, [33, 33]);
            let centre_rgb = half[16 * 33 + 16];
            let err_prod = (centre_rgb[0] / closed[0] - 1.0).abs();

            if hc >= 2.0 {
                worst_far = worst_far.max(err_prod);
                assert!(
                    err_prod <= 0.10,
                    "T-HAZE1a c={cell_m}m h/c={hc}: got {} vs closed {} ({:.2}% > 10%)",
                    centre_rgb[0],
                    closed[0],
                    100.0 * err_prod
                );
            } else {
                assert!(
                    err_prod <= 0.10,
                    "T-HAZE1a subcell c={cell_m}m h/c={hc}: got {} vs closed {} ({:.2}% > 10%)",
                    centre_rgb[0],
                    closed[0],
                    100.0 * err_prod
                );

                // Paired failing control (`HazeControl::VolumeOnly`): disabling the analytic core causes
                // `23..81 %` error below one cell.
                renderer.set_haze_params(HazeParams { control: HazeControl::VolumeOnly, ..prod });
                renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();
                let vol_half =
                    renderer.read_haze_half_res_rgb(&gpu).unwrap().expect("haze scratch allocated");
                let vol_err = (vol_half[16 * 33 + 16][0] / closed[0] - 1.0).abs();
                if cell_m >= 1.0 {
                    assert!(
                        vol_err >= 0.23,
                        "T-HAZE1a control (VolumeOnly) c={cell_m}m h/c={hc} expected >=23% error, got {:.2}%",
                        100.0 * vol_err
                    );
                }
            }
        }
        assert!(
            worst_far <= 0.045,
            "T-HAZE1a measured worst error at h >= 2c for cell {cell_m}m was {:.2}% (> 4.5%)",
            100.0 * worst_far
        );
    }

    // Also verify default `60 m` warped `32`-step `HazeParams::default()` on `0.5 m` cells.
    let mut lamp_map = BTreeMap::new();
    lamp_map.insert([0, 32, 0], Emission::from_linear_rgb([180.0, 120.0, 60.0], true).unwrap());
    let vol_default = build_and_fill_volume(&gpu, 0.25, lamp_map, None, [0.0, 8.0, 0.0], [0.0; 3]);
    attach_volume(&renderer, Some(&vol_default));
    let core = vol_default.haze_cores()[0];
    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.target = [f64::from(core.pos_m[0] + 1.0), 10.0, f64::from(core.pos_m[2])];
    view.distance = 10.0; // eye at (x, 0, z), looking +Y across lamp at y=8.125 over [0, 60 m]
    view.look = Some(LookSpec { haze: true, daylight: false, post: None, sky: false, ..LookSpec::data() });
    renderer.set_haze_params(HazeParams::default());
    vol_default.set_fetch(&gpu, &vol_default.fetch_for(view.target));
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();
    let default_half = renderer.read_haze_half_res_rgb(&gpu).unwrap().unwrap();
    let closed_default = closed_form_point_haze(
        [core.pos_m[0] + 1.0, 0.0, core.pos_m[2]],
        [0.0, 1.0, 0.0],
        60.0,
        core.pos_m,
        core.power_over_4pi,
        core.eps_m,
        HazeParams::default().sigma_s,
    );
    let default_err = (default_half[16 * 33 + 16][0] / closed_default[0] - 1.0).abs();
    assert!(default_err <= 0.10, "default 60m warped march err {:.2}% > 10%", 100.0 * default_err);
}

#[test]
fn gpu_t_haze1b_pillar_shadow_shaft_visible_in_haze_at_expected_place() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    let scene = bare_scene();

    // Pitch `0.25 m` (`c_0 = 0.5 m`): lamp at `(0, 0, 12)` (`(0.125, 0.125, 3.125) m`),
    // solid pillar in voxels `x in 6..10, y in -6..6, z in -8..13` (`x in [1.5, 2.5],
    // y in [-1.5, 1.5], z in [-2.0, 3.25]` m). Above `z ≈ 3.3 m` is sunlit air; below is
    // the pillar's shadow cone for `x > 2.5 m`.
    let pitch = 0.25_f64;
    let mut lamp_map = BTreeMap::new();
    lamp_map.insert([0, 0, 12], Emission::from_linear_rgb([250.0, 200.0, 140.0], true).unwrap());
    let lo_v = [6i64, -6, -8];
    let hi_v = [10i64, 6, 13];
    let source: VoxelSource = Box::new(move |lo: [i64; 3], hi: [i64; 3]| {
        let mut out = Vec::new();
        for z in lo[2].max(lo_v[2])..hi[2].min(hi_v[2]) {
            for y in lo[1].max(lo_v[1])..hi[1].min(hi_v[1]) {
                for x in lo[0].max(lo_v[0])..hi[0].min(hi_v[0]) {
                    out.push([x, y, z]);
                }
            }
        }
        out
    });

    // Camera at `(3.5, 0.125, 3.375)` looking `+X` (`NamedView::West`) down the haze behind
    // the pillar: upper rows (`top_row = 4`) traverse sunlit air above the pillar top, while lower
    // rows (`shaft_row = 36`) traverse the dark shadow shaft behind the pillar.
    let mut shadow_view =
        ViewSpec::framing(&scene, NamedView::West, Projection::Perspective, DrawStyle::Shaded);
    shadow_view.target = [8.5, 0.125, 3.375];
    shadow_view.distance = 5.0;
    shadow_view.look =
        Some(LookSpec { haze: true, daylight: false, post: None, sky: false, ..LookSpec::data() });
    let eye_pos = [3.5, 0.125, 3.375];

    let shadowed = build_and_fill_volume(
        &gpu,
        pitch,
        lamp_map.clone(),
        Some((source, lo_v, hi_v)),
        eye_pos,
        shadow_view.target,
    );
    attach_volume(&renderer, Some(&shadowed));
    renderer.set_haze_caps(HazeCaps::uncapped());
    renderer.set_haze_params(HazeParams {
        sigma_s: 0.05,
        max_distance_m: 18.0,
        steps: 40,
        ..HazeParams::default()
    });

    let size = [160u32, 90];
    let target = PaneTarget::with_samples(&gpu, size, 1);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &shadow_view)).unwrap();
    let shadowed_half = renderer.read_haze_half_res_rgb(&gpu).unwrap().unwrap();
    let [hw, hh] = renderer.haze_half_res_size().unwrap();
    assert_eq!([hw, hh], [80, 45]);

    let shaft_row = 36usize;
    let top_row = 4usize;
    let mid_col = 40usize;
    let shaft_lum = shadowed_half[shaft_row * hw as usize + mid_col][0];
    let lit_above_lum = shadowed_half[top_row * hw as usize + mid_col][0];
    assert!(
        lit_above_lum > 0.01 && shaft_lum < 0.25 * lit_above_lum,
        "T-HAZE1b: pillar shadow trough {shaft_lum:.5} must be <25% of unoccluded haze above {lit_above_lum:.5}"
    );

    // Final composite RGBA image must also show brighter pixels above the pillar shadow than in the trough.
    let rgba_shadowed = gpu.read_rgba8(target.texture()).unwrap();
    let px = |r: usize, c: usize| -> u8 { rgba_shadowed[((r * 2) * size[0] as usize + (c * 2)) * 4] };
    assert!(
        px(top_row, mid_col) > px(shaft_row, mid_col) + 10,
        "T-HAZE1b: composited RGBA above shaft ({}) must clearly exceed shaft trough ({})",
        px(top_row, mid_col),
        px(shaft_row, mid_col)
    );

    // Paired failing control: unshadowed volume fills the shadow trough (`shaft_unshadowed > lit * 0.75`).
    let unshadowed = build_and_fill_volume(&gpu, pitch, lamp_map, None, eye_pos, shadow_view.target);
    attach_volume(&renderer, Some(&unshadowed));
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &shadow_view)).unwrap();
    let unshadowed_half = renderer.read_haze_half_res_rgb(&gpu).unwrap().unwrap();
    let unshadowed_lum = unshadowed_half[shaft_row * hw as usize + mid_col][0];
    assert!(
        unshadowed_lum > 3.0 * shaft_lum && unshadowed_lum >= 0.75 * lit_above_lum,
        "T-HAZE1b control: unshadowed haze ({unshadowed_lum:.5}) must lose the shadow shaft ({shaft_lum:.5}, lit={lit_above_lum:.5})"
    );
}

#[test]
fn gpu_t_haze1c_sixty_fixed_frames_identical_and_per_frame_dither_fails() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let scene = bare_scene();
    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.target = [2.0, 8.0, 1.0];
    view.distance = 10.0;
    view.look = Some(LookSpec::beauty());

    let mut lamp_map = BTreeMap::new();
    lamp_map.insert([0, 32, 4], Emission::from_linear_rgb([120.0, 90.0, 50.0], true).unwrap());
    let eye = {
        let (to_eye, _, _) = view.basis();
        [0, 1, 2].map(|a| view.target[a] + view.distance * to_eye[a])
    };
    let volume = build_and_fill_volume(&gpu, 0.25, lamp_map, None, eye, view.target);
    attach_volume(&renderer, Some(&volume));
    renderer.set_haze_caps(HazeCaps::uncapped());
    renderer.set_haze_params(HazeParams { sigma_s: 0.04, ..HazeParams::default() });

    let size = [160u32, 90];
    let target = PaneTarget::new(&gpu, size);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();
    let frame0 = gpu.read_rgba8(target.texture()).unwrap();
    let half0 = renderer.read_haze_half_res_rgb(&gpu).unwrap().unwrap();

    for f in 1..60u32 {
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();
        let next = gpu.read_rgba8(target.texture()).unwrap();
        assert_eq!(next, frame0, "T-HAZE1c: fixed-camera frame {f} differed from frame 0");
    }
    let half59 = renderer.read_haze_half_res_rgb(&gpu).unwrap().unwrap();
    assert_eq!(half59, half0, "T-HAZE1c: half-res haze scratch changed after 60 fixed frames");

    // Paired failing control (`HazeControl::PerFrameDither`): two fixed-camera frames differ.
    renderer.set_haze_params(HazeParams {
        sigma_s: 0.04,
        control: HazeControl::PerFrameDither,
        ..HazeParams::default()
    });
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();
    let dither0 = gpu.read_rgba8(target.texture()).unwrap();
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).unwrap();
    let dither1 = gpu.read_rgba8(target.texture()).unwrap();
    assert_ne!(
        dither0, dither1,
        "T-HAZE1c control (PerFrameDither): consecutive fixed-camera frames must differ"
    );
}

#[test]
fn gpu_t_haze1d_and_1e_data_look_unchanged_zero_bytes_haze_caps_and_ledger() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let scene = bare_scene();
    let size = [160u32, 90];

    let mut base_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    base_view.target = [1.5, 4.0, 1.0];
    base_view.distance = 8.0;
    let eye = {
        let (to_eye, _, _) = base_view.basis();
        [0, 1, 2].map(|a| base_view.target[a] + base_view.distance * to_eye[a])
    };
    let mut lamp_map = BTreeMap::new();
    lamp_map.insert([0, 16, 4], Emission::from_linear_rgb([150.0, 100.0, 60.0], true).unwrap());
    let volume = build_and_fill_volume(&gpu, 0.25, lamp_map, None, eye, base_view.target);

    // 1. Baseline without LightVolume attached -> haze_bytes == 0.
    attach_volume(&renderer, None);
    let baseline_data = renderer
        .render_rgba(
            &gpu,
            make_frame(&scene, &ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() }),
            size,
        )
        .unwrap();
    let baseline_flat = renderer
        .render_rgba(
            &gpu,
            make_frame(
                &scene,
                &ViewSpec { style: DrawStyle::Flat, look: Some(LookSpec::beauty()), ..base_view.clone() },
            ),
            size,
        )
        .unwrap();
    let baseline_xray = renderer
        .render_rgba(
            &gpu,
            make_frame(
                &scene,
                &ViewSpec { style: DrawStyle::XRay, look: Some(LookSpec::beauty()), ..base_view.clone() },
            ),
            size,
        )
        .unwrap();
    assert_eq!(renderer.haze_bytes(), 0);

    // 2. Attach LightVolume; data look, `look: None`, Flat/XRay, and `haze: false` must stay
    //    byte-for-byte identical with 0 haze bytes allocated.
    attach_volume(&renderer, Some(&volume));
    renderer.set_haze_params(HazeParams { sigma_s: 0.05, ..HazeParams::default() });
    let data_attached = renderer
        .render_rgba(
            &gpu,
            make_frame(&scene, &ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() }),
            size,
        )
        .unwrap();
    let none_attached = renderer
        .render_rgba(&gpu, make_frame(&scene, &ViewSpec { look: None, ..base_view.clone() }), size)
        .unwrap();
    let flat_attached = renderer
        .render_rgba(
            &gpu,
            make_frame(
                &scene,
                &ViewSpec { style: DrawStyle::Flat, look: Some(LookSpec::beauty()), ..base_view.clone() },
            ),
            size,
        )
        .unwrap();
    let xray_attached = renderer
        .render_rgba(
            &gpu,
            make_frame(
                &scene,
                &ViewSpec { style: DrawStyle::XRay, look: Some(LookSpec::beauty()), ..base_view.clone() },
            ),
            size,
        )
        .unwrap();
    assert_eq!(data_attached, baseline_data, "T-HAZE1d: data look must stay unchanged");
    assert_eq!(none_attached, baseline_data, "T-HAZE1d: default omitted look stays data look");
    assert_eq!(flat_attached, baseline_flat, "T-HAZE1d: Flat style leaves haze off");
    assert_eq!(xray_attached, baseline_xray, "T-HAZE1d: XRay style leaves haze off");
    assert_eq!(renderer.haze_bytes(), 0, "T-HAZE1d: 0 GPU bytes allocated when haze is off");

    // 3. `haze: false` vs `haze: true` in beauty look shifts pixels.
    let no_haze_beauty = renderer
        .render_rgba(
            &gpu,
            make_frame(
                &scene,
                &ViewSpec { look: Some(LookSpec { haze: false, ..LookSpec::beauty() }), ..base_view.clone() },
            ),
            size,
        )
        .unwrap();
    assert_eq!(renderer.haze_bytes(), 0, "T-HAZE1d: haze=false must allocate 0 haze GPU bytes");

    let beauty_view = ViewSpec { look: Some(LookSpec::beauty()), ..base_view.clone() };
    let with_haze_beauty = renderer.render_rgba(&gpu, make_frame(&scene, &beauty_view), size).unwrap();
    assert!(renderer.haze_bytes() > 0, "haze must allocate GPU resources lazily when active");
    assert_ne!(no_haze_beauty, with_haze_beauty, "LookSpec.haze=true must add visible lamp haze");

    // 4. Failing control (`HazeControl::ForceOnDataLook`): breaks data look byte-identity.
    renderer.set_haze_params(HazeParams {
        sigma_s: 0.05,
        control: HazeControl::ForceOnDataLook,
        ..HazeParams::default()
    });
    let forced_data = renderer
        .render_rgba(
            &gpu,
            make_frame(&scene, &ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() }),
            size,
        )
        .unwrap();
    assert_ne!(forced_data, baseline_data, "T-HAZE1d control (ForceOnDataLook) must fail identity");
    renderer.set_haze_params(HazeParams { sigma_s: 0.05, ..HazeParams::default() });

    // 5. `T-HAZE1e`: Desktop cap surfaces `"haze: capped (...)"` badge under tight pixel budget,
    //    while `HazeCaps::uncapped()` lifts it cleanly.
    renderer.set_haze_caps(HazeCaps {
        max_steps_per_ray: 32,
        max_half_res_pixels: 40 * 20, // smaller than 160x90 half-res (80x45 = 3600 px)
        max_steps_per_frame: 40 * 20 * 32,
        max_cores: 64,
        frame_time_cap_ms: None,
    });
    let _ = renderer.render_rgba(&gpu, make_frame(&scene, &beauty_view), size).unwrap();
    let (_, capped_notes) = renderer.world_counts();
    assert!(
        capped_notes.iter().any(|n| n.starts_with("haze: capped")),
        "T-HAZE1e: expected haze cap badge in {capped_notes:?}"
    );
    renderer.set_haze_caps(HazeCaps::uncapped());
    let _ = renderer.render_rgba(&gpu, make_frame(&scene, &beauty_view), size).unwrap();
    let (_, uncapped_notes) = renderer.world_counts();
    assert!(
        !uncapped_notes.iter().any(|n| n.starts_with("haze:")),
        "T-HAZE1e: uncapped control must clear haze badge, got {uncapped_notes:?}"
    );

    // 6. `PR-M3` & `PR-M2a` 8-cycle toggle/scratch drop memory stability.
    let mut pre_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut pre_ledger);
    let baseline_readback = pre_ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes;
    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, size);
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &beauty_view)).unwrap();
            assert!(renderer.haze_bytes() > 0);
            let data_view = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &data_view)).unwrap();
            renderer.clear_haze_scratch();
            renderer.clear_bloom_pyramid();
        }
        let backend = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        assert_eq!(ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes, baseline_readback);
        let pr_m3 = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(pr_m3.passed, "cycle {cycle} PR-M3 failed: {pr_m3:?}");
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak_report = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(
        leak_report.gpu_exact_passed && leak_report.passed,
        "PR-M2a 8-cycle haze memory stability failed: {leak_report:?}"
    );

    attach_volume(&renderer, None);
    drop(volume);
    renderer.clear_haze_gpu();
    assert_eq!(renderer.haze_bytes(), 0);
    let mut final_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut final_ledger);
    assert_eq!(final_ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes, 0);
}
