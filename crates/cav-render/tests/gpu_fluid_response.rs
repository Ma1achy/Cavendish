//! GPU integration tests for fluid tower response dot products and response/contribution
//! viewer overlays (`TASK-S8-03`, `docs/slices/S8/TASK-S8-03-report.md` §1 RC4–RC6).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_fluid_response --no-run`)
//! and executed on the build PC's GTX 1660 SUPER by the coordinator.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::fluid::vis::{FluidSliceSpec, FluidVisControl, FluidVisField, SliceAxis};
use cav_core::fluid::{
    FluidDims, FluidGridF64, FluidParams, FluidResponseControl, FluidResponseMap, FluidResponseSpec,
    SolidMask,
};
use cav_core::forward::{Channel, Instrument};
use cav_core::time::Time;
use cav_gpu::Gpu;
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::fluid_response::FluidResponseGpu;
use cav_render::fluid_vis::FluidVisSource;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::fluid_vis::{FluidFieldSpec, FluidSliceOverlaySpec, FluidVisSpec, FluidVolumeOverlaySpec};
use cav_sim::look::LookSpec;
use cav_sim::{Axis, DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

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

fn non_data_flat_look() -> LookSpec {
    LookSpec { sky: false, haze: false, clouds: false, daylight: false, post: None, ..LookSpec::beauty() }
}

#[test]
fn gpu_fluid_response_dot_product_matches_cpu_and_ledger() {
    let gpu = Gpu::new().expect("GPU adapter");
    let tower = Vec3::new(2.1, 0.0, 0.0);

    // Pre-register RC4 specifies 16^3 and 32^3, plus an odd-sized 13^3 grid (2197 cells,
    // partial tail workgroup < 256) to verify tail-padding and partial sums across all sizes.
    for (n, h, origin, readback_cells) in [
        (16usize, 0.25_f64, Vec3::new(-2.0, -2.0, 0.0), true),
        (32usize, 0.125_f64, Vec3::new(-2.0, -2.0, 0.0), true),
        (13usize, 0.3_f64, Vec3::new(-1.95, -1.95, 0.0), true),
    ] {
        let dims = FluidDims::new(n, n, n, h, origin).expect("dims");
        let spec =
            FluidResponseSpec::new(0, tower, Instrument::aion10(), Channel::Gradiometer).expect("spec");
        let resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).expect("resp");

        let mask = SolidMask::sealed_box(dims);
        let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).expect("grid");
        grid.add_thermal_blob(Vec3::new(-0.3, 0.2, 1.2), 0.7, 6.0);
        grid.add_thermal_blob(Vec3::new(0.4, -0.4, 2.0), 0.5, -2.5);

        let h3 = dims.h * dims.h * dims.h;
        let masses_f64: Vec<f64> = grid
            .theta
            .iter()
            .zip(grid.mask.vol_frac.iter())
            .map(|(&th, &vf)| -grid.params.rho0 * grid.params.beta * th * vf * h3)
            .collect();
        let masses_f32: Vec<f32> = masses_f64.iter().map(|&m| m as f32).collect();

        let cpu_f64 = resp.dot_mass(&masses_f64).expect("cpu f64 dot");
        let cpu_f32 = resp.dot_mass_f32(&masses_f32).expect("cpu f32 dot");
        let cpu_contrib = resp.contribute_mac_grid(&grid, None).expect("cpu contrib");

        let mut base_ledger = MemoryLedger::empty();
        gpu.memory(&mut base_ledger);
        let base_other = base_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes;
        let base_globals = base_ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes;
        let base_readback = base_ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes;

        let gpu_resp = FluidResponseGpu::new(&gpu, &resp).expect("gpu resp");
        let eval = gpu_resp
            .evaluate_masses(&gpu, &masses_f32, FluidResponseControl::None, readback_cells)
            .expect("gpu eval");
        assert_eq!(eval.workgroups, dims.cell_count().div_ceil(256) as u32);

        let rel_vs_f32 = (eval.total_phase_rad - cpu_f32).abs() / cpu_f32.abs().max(1e-20);
        let rel_vs_f64 = (f64::from(eval.total_phase_rad) - cpu_f64).abs() / cpu_f64.abs().max(1e-20);
        assert!(rel_vs_f32 < 1.0e-5, "{n}^3 GPU vs CPU f32 rel={rel_vs_f32:.3e}");
        assert!(rel_vs_f64 < 1.0e-4, "{n}^3 GPU vs CPU f64 rel={rel_vs_f64:.3e}");

        let cells = eval.cell_phase_rad.expect("cell readback");
        let max_cell_err = cells
            .iter()
            .zip(cpu_contrib.cell_phase_rad.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        let max_cell_scale = cpu_contrib.cell_phase_rad.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
        assert!(max_cell_err / max_cell_scale.max(1e-20) < 1.0e-4, "{n}^3 per-cell GPU parity failed");

        // Paired failing controls on every grid size: WrongSignControl and OmitGeometryWeightControl > 50%.
        for ctrl in [FluidResponseControl::WrongSignControl, FluidResponseControl::OmitGeometryWeightControl]
        {
            let bad_eval = gpu_resp.evaluate_masses(&gpu, &masses_f32, ctrl, false).expect("bad eval");
            let bad_rel = (f64::from(bad_eval.total_phase_rad) - cpu_f64).abs() / cpu_f64.abs();
            assert!(bad_rel > 0.5, "{n}^3 GPU control {ctrl:?} must fail, rel={bad_rel:.3e}");
        }

        // Verify tracked Other, Globals, and Readback GPU allocations all drop cleanly to baseline.
        let mut live_ledger = MemoryLedger::empty();
        gpu.memory(&mut live_ledger);
        assert!(live_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes > base_other);
        assert!(live_ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes > base_globals);
        assert!(live_ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes > base_readback);
        drop(gpu_resp);

        let mut restored_ledger = MemoryLedger::empty();
        gpu.memory(&mut restored_ledger);
        assert_eq!(restored_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes, base_other);
        assert_eq!(restored_ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes, base_globals);
        assert_eq!(restored_ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes, base_readback);
    }

    // 8-cycle allocate/dispatch/drop stability & leak check across 16^3 (PR-M2a).
    let dims = FluidDims::new(16, 16, 16, 0.25, Vec3::new(-2.0, -2.0, 0.0)).expect("dims");
    let spec = FluidResponseSpec::new(0, tower, Instrument::aion10(), Channel::Gradiometer).expect("spec");
    let resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).expect("resp");
    let masses_f32 = vec![0.01_f32; dims.cell_count()];
    let mut cycles = Vec::new();
    for cycle in 1..=8usize {
        let g = FluidResponseGpu::new(&gpu, &resp).expect("cycle resp");
        assert!(g.bytes_live() > 0);
        let _ = g.evaluate_masses(&gpu, &masses_f32, FluidResponseControl::None, false).expect("cycle eval");
        drop(g);
        let mut ledger = MemoryLedger::empty();
        gpu.memory(&mut ledger);
        let backend = gpu.backend_memory();
        if backend.total_bytes() > 0 {
            let check = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
            assert!(check.passed, "cycle {cycle}: backend mismatch");
        }
        cycles.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let report = evaluate_leak_cycles(&cycles, 64 << 20);
    assert!(report.gpu_exact_passed && report.passed, "leak report failed: {report:?}");
}

#[test]
fn gpu_fluid_response_and_contribution_viewer_parity() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = bare_scene();

    let dims = FluidDims::new(16, 16, 16, 0.25, Vec3::new(0.0, 0.0, 0.0)).expect("dims");
    let mut solid = vec![0u8; dims.cell_count()];
    for k in 6..10 {
        for j in 6..10 {
            for i in 6..10 {
                solid[dims.cell_idx(i, j, k)] = 1;
            }
        }
    }
    let mask = SolidMask::from_solid_cells(dims, &solid).expect("mask");
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).expect("grid");
    grid.add_thermal_blob(Vec3::new(1.5, 2.0, 2.2), 0.9, 8.0);
    let grid = Arc::new(grid);

    let tower = Vec3::new(4.2, 2.0, 0.0);
    let spec = FluidResponseSpec::new(0, tower, Instrument::aion10(), Channel::Gradiometer).expect("spec");
    let resp = Arc::new(FluidResponseMap::build(dims, spec, FluidResponseControl::None).expect("resp"));

    let size = [160u32, 90];
    let source = FluidVisSource::Grid64(Arc::clone(&grid));

    for &samples in &[1u32, 4] {
        let renderer = Renderer::with_samples(&gpu, samples);
        let target = PaneTarget::with_samples(&gpu, size, samples);
        renderer.set_background_colour(Some([0.0, 0.0, 0.0]));

        let mut base_view =
            ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Shaded);
        base_view.target = [2.0, 2.0, 2.0];
        base_view.distance = 2.0 / (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan();
        base_view.look = Some(LookSpec::data());

        // Disabled invariant: 0 differing pixels and 0 B fluid_vis VRAM.
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &base_view)).expect("base draw");
        let px_base = gpu.read_rgba8(target.texture()).expect("read base");
        renderer.set_fluid_vis(Some(source.clone()));
        renderer.set_fluid_response(Some(Arc::clone(&resp)));
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &base_view)).expect("disabled draw");
        let px_disabled = gpu.read_rgba8(target.texture()).expect("read disabled");
        assert_eq!(px_base, px_disabled, "disabled fluid response must produce 0 diff");
        assert_eq!(renderer.fluid_vis_bytes(), 0);

        // Slice parity (<= 1 LSB sRGB8) + solid masking for both TowerResponse and PhaseContribution.
        for (field_spec, field_core) in [
            (FluidFieldSpec::TowerResponse, FluidVisField::TowerResponse),
            (FluidFieldSpec::PhaseContribution, FluidVisField::PhaseContribution),
        ] {
            let mut v = base_view.clone();
            v.overlay.fluid = FluidVisSpec {
                slice: FluidSliceOverlaySpec {
                    enabled: true,
                    axis: Axis::Y,
                    fraction: 0.5,
                    field: field_spec,
                },
                ..FluidVisSpec::default()
            };
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &v)).expect("slice draw");
            let px_gpu = gpu.read_rgba8(target.texture()).expect("read slice");

            if samples == 1 {
                let cpu_slice = source.sample_slice_with_response(
                    &FluidSliceSpec {
                        axis: SliceAxis::Y,
                        fraction: 0.5,
                        field: field_core,
                        range_override: None,
                        resolution: Some([90, 90]),
                    },
                    Some(&resp),
                    None,
                    FluidVisControl::None,
                );
                let mut max_srgb_lsb = 0u8;
                let mut solid_checked = 0usize;
                let mut fluid_checked = 0usize;
                for row_img in 10..80usize {
                    let v_row = 89 - row_img;
                    for col_q in 10..80usize {
                        let x_px = 35 + col_q;
                        let p_idx = (row_img * size[0] as usize + x_px) * 4;
                        let s_idx = v_row * 90 + col_q;
                        if cpu_slice.solid[s_idx] {
                            solid_checked += 1;
                            assert_eq!(&px_gpu[p_idx..p_idx + 3], &[0, 0, 0]);
                        } else {
                            fluid_checked += 1;
                            for ch in 0..3 {
                                max_srgb_lsb = max_srgb_lsb
                                    .max(px_gpu[p_idx + ch].abs_diff(cpu_slice.srgb_rgba[s_idx][ch]));
                            }
                        }
                    }
                }
                assert!(solid_checked > 100 && fluid_checked > 1000);
                assert!(max_srgb_lsb <= 1, "{field_spec:?} max sRGB8 diff {max_srgb_lsb} > 1");
            }

            // Volume under LookSpec::data() stays 0 diff vs disabled, and renders non-zero under beauty flat look.
            let mut data_vol = base_view.clone();
            data_vol.overlay.fluid.volume = FluidVolumeOverlaySpec {
                enabled: true,
                field: field_spec,
                sigma: 2.0,
                steps: 32,
                uniform_slab: false,
            };
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &data_vol)).expect("data vol");
            let px_data_vol = gpu.read_rgba8(target.texture()).expect("read data vol");
            assert_eq!(px_base, px_data_vol, "{field_spec:?} volume must stay off in LookSpec::data()");

            let mut lit_vol = data_vol;
            lit_vol.look = Some(non_data_flat_look());
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &lit_vol)).expect("lit vol");
            let px_lit_vol = gpu.read_rgba8(target.texture()).expect("read lit vol");
            assert_ne!(px_base, px_lit_vol, "{field_spec:?} volume must render in non-data look");
        }

        // Paired failing controls on TowerResponse slice: WrongColourMapControl & OmitSolidMaskControl.
        let mut resp_view = base_view.clone();
        resp_view.overlay.fluid.slice = FluidSliceOverlaySpec {
            enabled: true,
            axis: Axis::Y,
            fraction: 0.5,
            field: FluidFieldSpec::TowerResponse,
        };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &resp_view)).expect("resp slice");
        let px_good = gpu.read_rgba8(target.texture()).expect("read good resp");

        renderer.set_fluid_vis_control(FluidVisControl::WrongColourMapControl);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &resp_view)).expect("wrong cm");
        let px_bad_cm = gpu.read_rgba8(target.texture()).expect("read bad cm");
        let max_cm_diff = px_good
            .as_chunks::<4>()
            .0
            .iter()
            .zip(px_bad_cm.as_chunks::<4>().0.iter())
            .flat_map(|(a, b)| (0..3).map(move |c| a[c].abs_diff(b[c])))
            .max()
            .unwrap_or(0);
        assert!(max_cm_diff > 50);

        renderer.set_fluid_vis_control(FluidVisControl::OmitSolidMaskControl);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &resp_view)).expect("omit mask");
        let px_omit = gpu.read_rgba8(target.texture()).expect("read omit");
        let ctr_idx = (45 * size[0] as usize + 80) * 4;
        assert!(px_omit[ctr_idx..ctr_idx + 3] != [0, 0, 0], "OmitSolidMaskControl must leak into solid");
        renderer.clear_fluid_vis_control();

        // Multi-tower zero-aliasing check (samples == 1): attach Tower 0 and Tower 1 and render
        // two panes simultaneously selecting tower 0 vs tower 1.
        if samples == 1 {
            let spec1 = FluidResponseSpec::new(
                1,
                Vec3::new(-0.2, 2.0, 0.0),
                Instrument::aion10(),
                Channel::Gradiometer,
            )
            .expect("spec1");
            let resp1 =
                Arc::new(FluidResponseMap::build(dims, spec1, FluidResponseControl::None).expect("resp1"));
            let mut per_tower = std::collections::BTreeMap::new();
            per_tower.insert(0usize, Arc::clone(&resp));
            per_tower.insert(1usize, Arc::clone(&resp1));
            renderer.set_fluid_responses(per_tower);

            let mut t0_view = resp_view.clone();
            t0_view.overlay.fluid.tower = 0;
            let mut t1_view = resp_view;
            t1_view.overlay.fluid.tower = 1;

            renderer.draw_complete(&gpu, &target, make_frame(&scene, &t0_view)).expect("tower 0 draw");
            let px_t0 = gpu.read_rgba8(target.texture()).expect("read t0");
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &t1_view)).expect("tower 1 draw");
            let px_t1 = gpu.read_rgba8(target.texture()).expect("read t1");
            assert_ne!(px_t0, px_t1, "Pane viewing tower 1 must differ from tower 0 (no aliasing)");
        }
    }
}
