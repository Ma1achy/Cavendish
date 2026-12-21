//! GPU integration tests for fluid slices, 3D volumetric rendering, and 3D RK4 streamlines
//! (`TASK-S8-06`, `docs/slices/S8/TASK-S8-06-report.md` §1 FV1–FV6).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_fluid_vis --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator.

use std::sync::Arc;

use cav_core::fluid::cavity::{HeatedCavityConfig, build_heated_cavity_grid};
use cav_core::fluid::vis::{
    FluidSliceSpec, FluidVisControl, FluidVisField, INFERNO_HEX, SliceAxis, hex_to_linear,
};
use cav_core::fluid::{FluidDims, FluidGridF64, FluidParams, SolidMask};
use cav_core::time::Time;
use cav_gpu::Gpu;
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::fluid_vis::FluidVisSource;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::fluid_vis::{
    FluidFieldSpec, FluidSliceOverlaySpec, FluidStreamlineColourBy, FluidStreamlinesOverlaySpec,
    FluidVisSpec, FluidVolumeOverlaySpec,
};
use cav_sim::look::{LookSpec, PostSpec};
use cav_sim::{
    Axis, BodySpec, DrawStyle, Motion, NamedView, PaneContent, Projection, SceneSpec, ShapeKind, ShapeSpec,
    ViewSpec,
};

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

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

fn build_plume_and_solid_grid() -> Arc<FluidGridF64> {
    let dims = FluidDims::new(16, 16, 16, 0.25, cav_core::Vec3::new(0.0, 0.0, 0.0)).expect("dims");
    let mut solid = vec![0u8; dims.cell_count()];
    for k in 6..10 {
        for j in 6..10 {
            for i in 6..10 {
                solid[dims.cell_idx(i, j, k)] = 1;
            }
        }
    }
    let mask = SolidMask::from_solid_cells(dims, &solid).expect("solid mask");
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).expect("fluid grid");
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let c = dims.cell_idx(i, j, k);
                if grid.mask.solid[c] != 0 {
                    // Plant extreme interior value so OmitSolidMaskControl visibly leaks hot colour.
                    grid.theta[c] = 99.0;
                    grid.p[c] = 50.0;
                } else {
                    let x = (i as f64 + 0.5) / dims.nx as f64;
                    let y = (j as f64 + 0.5) / dims.ny as f64;
                    let z = (k as f64 + 0.5) / dims.nz as f64;
                    grid.theta[c] = (1.0 - x) * (0.3 + 0.7 * z) + 0.25 * (y - 0.5);
                    grid.p[c] = (x - 0.5) * 2.0 + 0.5 * (z - 0.5);
                }
            }
        }
    }
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..=dims.nx {
                let u_idx = dims.u_idx(i, j, k);
                let x = i as f64 / dims.nx as f64;
                let z = (k as f64 + 0.5) / dims.nz as f64;
                grid.u[u_idx] = 0.5 * (z - 0.5) + 0.1 * x;
            }
        }
    }
    for k in 0..=dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let w_idx = dims.w_idx(i, j, k);
                let x = (i as f64 + 0.5) / dims.nx as f64;
                grid.w[w_idx] = 0.4 * (0.5 - x);
            }
        }
    }
    Arc::new(grid)
}

fn build_uniform_slab_grid() -> Arc<FluidGridF64> {
    let dims = FluidDims::new(8, 8, 8, 0.25, cav_core::Vec3::new(0.0, 0.0, 0.0)).expect("dims");
    let mask = SolidMask::sealed_box(dims);
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).expect("slab grid");
    grid.theta.fill(1.0);
    Arc::new(grid)
}

#[test]
fn gpu_fv_slice_cpu_gpu_parity_solids_and_disabled_invariant() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = bare_scene();
    let grid = build_plume_and_solid_grid();
    let source = FluidVisSource::Grid64(Arc::clone(&grid));

    let size = [160u32, 90];
    let renderer = Renderer::with_samples(&gpu, 1);
    let target = PaneTarget::with_samples(&gpu, size, 1);
    renderer.set_background_colour(Some([0.0, 0.0, 0.0]));

    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Shaded);
    view.target = [2.0, 2.0, 2.0];
    view.distance = 2.0 / (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan();
    view.look = Some(LookSpec::data());

    // Baseline without fluid attached (must yield 0 diff vs fluid attached + overlays off).
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("baseline draw");
    let px_no_fluid = gpu.read_rgba8(target.texture()).expect("read baseline");

    renderer.set_fluid_vis(Some(source.clone()));
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("disabled draw");
    let px_disabled = gpu.read_rgba8(target.texture()).expect("read disabled");
    assert_eq!(px_no_fluid, px_disabled, "FV5: disabled fluid overlays must yield 0 differing pixels");
    assert_eq!(renderer.fluid_vis_bytes(), 0, "FV5: disabled fluid overlays must allocate 0 B");

    // FV5 failing control: IgnoreFluidToggleControl must break 0-diff invariant.
    renderer.set_fluid_vis_control(FluidVisControl::IgnoreFluidToggleControl);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("ignore toggle draw");
    let px_ignore_toggle = gpu.read_rgba8(target.texture()).expect("read ignore toggle");
    assert_ne!(px_no_fluid, px_ignore_toggle, "IgnoreFluidToggleControl must diverge from baseline");
    renderer.clear_fluid_vis_control();

    // FV1 & FV2: all 5 fields + CPU-vs-GPU slice parity (<= 1 LSB sRGB8) across all three axes (X, Y, Z).
    for (axis, named, field) in [
        (Axis::Y, NamedView::South, FluidFieldSpec::Theta),
        (Axis::Y, NamedView::South, FluidFieldSpec::Speed),
        (Axis::Y, NamedView::South, FluidFieldSpec::Pressure),
        (Axis::X, NamedView::East, FluidFieldSpec::Vorticity),
        (Axis::Z, NamedView::Top, FluidFieldSpec::DensityAnomaly),
    ] {
        let mut v = ViewSpec::framing(&scene, named, Projection::Orthographic, DrawStyle::Shaded);
        v.target = [2.0, 2.0, 2.0];
        v.distance = view.distance;
        v.look = Some(LookSpec::data());
        v.overlay.fluid.slice = FluidSliceOverlaySpec { enabled: true, axis, fraction: 0.5, field };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &v)).expect("slice draw");
        let px = gpu.read_rgba8(target.texture()).expect("read slice");
        let non_bg = px.as_chunks::<4>().0.iter().filter(|c| c[0] > 0 || c[1] > 0 || c[2] > 0).count();
        assert!(non_bg > 500, "{axis:?}/{field:?}: expected non-zero slice pixels, got {non_bg}");
    }

    // Exact CPU-vs-GPU slice parity (<= 1 LSB sRGB8) and solid-masking on X, Y, and Z Theta slices.
    for (axis, slice_axis, named) in [
        (Axis::X, SliceAxis::X, NamedView::East),
        (Axis::Y, SliceAxis::Y, NamedView::South),
        (Axis::Z, SliceAxis::Z, NamedView::Top),
    ] {
        let mut v = ViewSpec::framing(&scene, named, Projection::Orthographic, DrawStyle::Shaded);
        v.target = [2.0, 2.0, 2.0];
        v.distance = view.distance;
        v.look = Some(LookSpec::data());
        v.overlay.fluid.slice =
            FluidSliceOverlaySpec { enabled: true, axis, fraction: 0.5, field: FluidFieldSpec::Theta };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &v)).expect("theta slice draw");
        let px_gpu = gpu.read_rgba8(target.texture()).expect("read theta slice");

        // In [160x90] ortho with half_height=2.0 and aspect=16/9, quad [0..4]^2 spans cols [35..125] x rows [0..90].
        let cpu_slice = source.sample_slice(
            &FluidSliceSpec {
                axis: slice_axis,
                fraction: 0.5,
                field: FluidVisField::Theta,
                range_override: None,
                resolution: Some([90, 90]),
            },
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
                    assert_eq!(
                        &px_gpu[p_idx..p_idx + 3],
                        &[0, 0, 0],
                        "{axis:?}: solid cell must remain masked"
                    );
                } else {
                    fluid_checked += 1;
                    let cpu_srgb = cpu_slice.srgb_rgba[s_idx];
                    for ch in 0..3 {
                        max_srgb_lsb = max_srgb_lsb.max(px_gpu[p_idx + ch].abs_diff(cpu_srgb[ch]));
                    }
                }
            }
        }
        assert!(solid_checked > 100 && fluid_checked > 1000, "{axis:?}");
        assert!(max_srgb_lsb <= 1, "{axis:?} CPU-vs-GPU slice parity max sRGB8 diff {max_srgb_lsb} > 1 LSB");
    }

    let mut slice_view = view.clone();
    slice_view.overlay.fluid.slice =
        FluidSliceOverlaySpec { enabled: true, axis: Axis::Y, fraction: 0.5, field: FluidFieldSpec::Theta };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &slice_view)).expect("theta y slice draw");
    let px_gpu = gpu.read_rgba8(target.texture()).expect("read theta y slice");

    // Paired failing controls on the same slice:
    // 1. OmitSolidMaskControl leaks theta=99 into solid centre pixels.
    renderer.set_fluid_vis_control(FluidVisControl::OmitSolidMaskControl);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &slice_view)).expect("omit mask draw");
    let px_omit = gpu.read_rgba8(target.texture()).expect("read omit mask");
    let ctr_idx = (45 * size[0] as usize + 80) * 4;
    assert!(
        px_omit[ctr_idx] > 100,
        "OmitSolidMaskControl must leak bright values into solid centre, got {:?}",
        &px_omit[ctr_idx..ctr_idx + 4]
    );

    // 2. WrongColourMapControl diverges > 50 sRGB on rendered slice pixels.
    renderer.set_fluid_vis_control(FluidVisControl::WrongColourMapControl);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &slice_view)).expect("wrong cmap draw");
    let px_wrong_cm = gpu.read_rgba8(target.texture()).expect("read wrong cmap");
    let max_srgb_diff = px_gpu
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_wrong_cm.as_chunks::<4>().0.iter())
        .flat_map(|(a, b)| (0..3).map(move |c| a[c].abs_diff(b[c])))
        .max()
        .unwrap_or(0);
    assert!(max_srgb_diff > 50, "WrongColourMapControl max_srgb_diff={max_srgb_diff} must exceed 50");
    renderer.clear_fluid_vis_control();

    // 4x MSAA target check (`PaneTarget::with_samples(..., 4)`).
    let renderer_4x = Renderer::with_samples(&gpu, 4);
    let target_4x = PaneTarget::with_samples(&gpu, size, 4);
    renderer_4x.set_background_colour(Some([0.0, 0.0, 0.0]));
    renderer_4x.set_fluid_vis(Some(source));
    renderer_4x.draw_complete(&gpu, &target_4x, make_frame(&scene, &slice_view)).expect("4x slice draw");
    let px_4x = gpu.read_rgba8(target_4x.texture()).expect("read 4x slice");
    let non_bg_4x = px_4x.as_chunks::<4>().0.iter().filter(|c| c[0] > 0 || c[1] > 0 || c[2] > 0).count();
    assert!(non_bg_4x > 500, "4x MSAA slice must render non-zero pixels");
}

#[test]
fn gpu_fv_beer_lambert_volume_data_look_and_depth_occlusion() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = bare_scene();
    let slab = build_uniform_slab_grid();
    let source = FluidVisSource::Grid64(slab);

    let size = [160u32, 90];
    let sigma = 0.6_f32;
    let path_len = 2.0_f32;
    let analytic_alpha = 1.0 - (-sigma * path_len).exp();
    let top_inferno_lin = hex_to_linear(INFERNO_HEX[16]);

    for &samples in &[1u32, 4] {
        let renderer = Renderer::with_samples(&gpu, samples);
        let target = PaneTarget::with_samples(&gpu, size, samples);
        renderer.set_background_colour(Some([0.0, 0.0, 0.0]));
        renderer.set_fluid_vis(Some(source.clone()));

        let mut vol_view =
            ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Shaded);
        vol_view.target = [1.0, 1.0, 1.0];
        vol_view.distance = 2.0 / (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan();
        vol_view.look = Some(non_data_flat_look());
        vol_view.overlay.fluid.volume = FluidVolumeOverlaySpec {
            enabled: true,
            field: FluidFieldSpec::Theta,
            sigma,
            steps: 64,
            uniform_slab: true,
        };

        renderer.draw_complete(&gpu, &target, make_frame(&scene, &vol_view)).expect("volume draw");
        let px = gpu.read_rgba8(target.texture()).expect("read volume");
        let ctr = (45 * size[0] as usize + 80) * 4;
        let obs_lin_r = srgb_u8_to_linear(px[ctr]);
        let obs_alpha = obs_lin_r / top_inferno_lin[0];
        let rel_err = (obs_alpha - analytic_alpha).abs() / analytic_alpha;
        assert!(
            rel_err <= 0.02,
            "FV4 ({samples}x MSAA): analytic alpha={analytic_alpha:.4}, observed={obs_alpha:.4} (rel={:.3})",
            rel_err
        );

        // Paired failing control: MissingStepLengthControl.
        renderer.set_fluid_vis_control(FluidVisControl::MissingStepLengthControl);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &vol_view)).expect("missing ds draw");
        let px_bad_ds = gpu.read_rgba8(target.texture()).expect("read bad ds");
        let bad_alpha = srgb_u8_to_linear(px_bad_ds[ctr]) / top_inferno_lin[0];
        let bad_err = (bad_alpha - analytic_alpha).abs() / analytic_alpha;
        assert!(bad_err > 0.20, "MissingStepLengthControl must err >20%, got {:.3}", bad_err);
        renderer.clear_fluid_vis_control();

        // FV4: strictly off under LookSpec::data().
        let mut data_view = vol_view.clone();
        data_view.look = Some(LookSpec::data());
        let mut data_off_view = data_view.clone();
        data_off_view.overlay.fluid.volume.enabled = false;

        renderer.draw_complete(&gpu, &target, make_frame(&scene, &data_off_view)).expect("data off");
        let px_data_off = gpu.read_rgba8(target.texture()).expect("read data off");
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &data_view)).expect("data vol");
        let px_data_on = gpu.read_rgba8(target.texture()).expect("read data vol");
        assert_eq!(px_data_off, px_data_on, "FV4 ({samples}x): volume must be 0 diff on LookSpec::data()");
        assert_eq!(renderer.fluid_vis_bytes(), 0, "data look must hold 0 B of volume GPU textures");

        // Paired failing control: ForceVolumeOnDataLook.
        renderer.set_fluid_vis_control(FluidVisControl::ForceVolumeOnDataLook);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &data_view)).expect("forced data vol");
        let px_forced = gpu.read_rgba8(target.texture()).expect("read forced data vol");
        assert_ne!(px_data_off, px_forced, "ForceVolumeOnDataLook must break LookSpec::data() isolation");
        renderer.clear_fluid_vis_control();

        // Exercise HDR route (`slice_hdr_pipeline` and `volume_hdr_pipeline`) at 1x and 4x MSAA.
        let mut hdr_view = vol_view.clone();
        hdr_view.look = Some(LookSpec { post: Some(PostSpec::beauty()), ..non_data_flat_look() });
        hdr_view.overlay.fluid.slice = FluidSliceOverlaySpec {
            enabled: true,
            axis: Axis::Y,
            fraction: 0.5,
            field: FluidFieldSpec::Theta,
        };
        if let Err(err) = renderer.draw_hdr_only(&gpu, &target, make_frame(&scene, &hdr_view)) {
            assert!(
                matches!(err, cav_render::hdr::HdrRouteError::AdapterUnsupported { .. }),
                "unexpected HDR failure at {samples}x: {err}"
            );
        } else {
            let px_hdr = gpu.read_rgba8(target.texture()).expect("read hdr fluid");
            let lit_hdr =
                px_hdr.as_chunks::<4>().0.iter().filter(|c| c[0] > 0 || c[1] > 0 || c[2] > 0).count();
            assert!(lit_hdr > 500, "HDR ({samples}x) slice+volume must draw non-zero pixels: {lit_hdr}");
        }
    }

    // FV6: Reversed-Z scene depth occlusion by solid foreground cuboid + IgnoreDepthControl (1x & 4x MSAA).
    let mut occ_scene = bare_scene();
    occ_scene.bodies.push(BodySpec::shaped(
        "occluder",
        50.0,
        ShapeSpec::new(ShapeKind::Cuboid { size: [1.0, 0.5, 1.0] }, 0.25, 1),
        Motion::Static { position: [1.0, -1.5, 1.0] },
    ));
    for &samples in &[1u32, 4] {
        let renderer = Renderer::with_samples(&gpu, samples);
        let target = PaneTarget::with_samples(&gpu, size, samples);
        renderer.set_background_colour(Some([0.0, 0.0, 0.0]));

        let mut occ_view =
            ViewSpec::framing(&occ_scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
        occ_view.target = [1.0, 1.0, 1.0];
        occ_view.distance = 6.0;
        occ_view.look = Some(non_data_flat_look());

        renderer.draw_complete(&gpu, &target, make_frame(&occ_scene, &occ_view)).expect("occluder base");
        let px_base = gpu.read_rgba8(target.texture()).expect("read occluder base");

        occ_view.overlay.fluid.volume = FluidVolumeOverlaySpec {
            enabled: true,
            field: FluidFieldSpec::Theta,
            sigma: 2.0,
            steps: 64,
            uniform_slab: true,
        };
        renderer.set_fluid_vis(Some(source.clone()));
        renderer.draw_complete(&gpu, &target, make_frame(&occ_scene, &occ_view)).expect("occluded vol");
        let px_occ = gpu.read_rgba8(target.texture()).expect("read occluded vol");
        let ctr = (45 * size[0] as usize + 80) * 4;
        assert_eq!(
            &px_base[ctr..ctr + 3],
            &px_occ[ctr..ctr + 3],
            "FV6 ({samples}x MSAA): foreground occluder centre pixel must not show volume behind it"
        );

        renderer.set_fluid_vis_control(FluidVisControl::IgnoreDepthControl);
        renderer.draw_complete(&gpu, &target, make_frame(&occ_scene, &occ_view)).expect("ignore depth vol");
        let px_bleed = gpu.read_rgba8(target.texture()).expect("read ignore depth");
        assert_ne!(
            &px_base[ctr..ctr + 3],
            &px_bleed[ctr..ctr + 3],
            "IgnoreDepthControl ({samples}x MSAA) must bleed volume through solid occluder"
        );
    }
}

#[test]
fn gpu_fv_heated_cavity_convection_streamlines_and_ledger() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = bare_scene();

    // Ra = 1e4 heated cavity stepped using `recommended_dt` (never exceeding explicit diffusion bound).
    let mut cavity = build_heated_cavity_grid(&HeatedCavityConfig::square(1.0e4, 16)).expect("cavity");
    for _ in 0..40 {
        let dt = cavity.recommended_dt(0.4, 0.01);
        cavity.step(dt).expect("cavity step");
    }
    let source = FluidVisSource::Grid64(Arc::new(cavity));

    let renderer = Renderer::with_samples(&gpu, 4);
    let target = PaneTarget::new(&gpu, [320, 180]);
    renderer.set_background_colour(Some([0.0, 0.0, 0.0]));
    renderer.set_fluid_vis(Some(source));

    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.5, 0.5 * (1.0 / 16.0), 0.5];
    view.distance = 1.8;
    view.look = Some(non_data_flat_look());

    // Streamlines alone (Speed and Theta).
    view.overlay.fluid = FluidVisSpec {
        streamlines: FluidStreamlinesOverlaySpec {
            enabled: true,
            axis: Axis::Y,
            fraction: 0.5,
            rake_u: 5,
            rake_v: 5,
            max_steps: 128,
            dt: 0.01,
            colour_by: FluidStreamlineColourBy::Speed,
        },
        ..FluidVisSpec::default()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("streamlines speed");
    let px_stream = gpu.read_rgba8(target.texture()).expect("read streamlines");
    let lit_stream = px_stream.as_chunks::<4>().0.iter().filter(|c| c[0] > 0 || c[1] > 0 || c[2] > 0).count();
    assert!(lit_stream > 20, "heated cavity streamlines must draw visible segments: {lit_stream}");
    assert_eq!(
        renderer.fluid_vis_bytes(),
        0,
        "streamlines use existing line buffer and must hold 0 B of 3D fluid textures"
    );

    // Full combo: slice + volume + theta streamlines on 4x MSAA, checked against per-kind GPU memory ledger.
    view.overlay.fluid = FluidVisSpec::default();
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("baseline disabled");
    let mut base_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut base_ledger);
    let base_other = base_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes;
    let base_globals = base_ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes;

    let mut cycles = Vec::new();
    for cycle in 1..=8usize {
        let field = if cycle % 2 == 1 { FluidFieldSpec::Theta } else { FluidFieldSpec::Speed };
        view.overlay.fluid.slice =
            FluidSliceOverlaySpec { enabled: true, axis: Axis::Y, fraction: 0.5, field };
        view.overlay.fluid.volume =
            FluidVolumeOverlaySpec { enabled: true, field, sigma: 1.5, steps: 32, uniform_slab: false };
        view.overlay.fluid.streamlines.colour_by = FluidStreamlineColourBy::Theta;
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("combo draw");
        let vis_bytes = renderer.fluid_vis_bytes();
        assert!(vis_bytes > 0);
        let mut on_ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut on_ledger);
        let other_delta = on_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes - base_other;
        let globals_delta = on_ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes - base_globals;
        assert_eq!(
            other_delta + globals_delta,
            vis_bytes,
            "cycle {cycle}: per-kind ledger delta ({other_delta} Other + {globals_delta} Globals) must equal fluid_vis_bytes ({vis_bytes})"
        );

        view.overlay.fluid = FluidVisSpec::default();
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view)).expect("off draw");
        assert_eq!(renderer.fluid_vis_bytes(), 0);

        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        assert_eq!(ledger.gpu_kind(GpuMemoryKind::Other).live_bytes, base_other);
        assert_eq!(ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes, base_globals);
        let backend = gpu.backend_memory();
        if backend.total_bytes() > 0 {
            let check = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
            assert!(
                check.passed,
                "cycle {cycle}: GPU ledger mismatch ledger={} backend={}",
                check.ledger_live_bytes, check.backend_bytes
            );
        }
        cycles.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak_report = evaluate_leak_cycles(&cycles, 64 << 20);
    assert!(
        leak_report.gpu_exact_passed && leak_report.passed,
        "PR-M2a 8-cycle fluid toggle leak detected: {leak_report:?}"
    );
}
