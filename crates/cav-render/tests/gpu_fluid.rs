//! GPU parity, conservation, hydrostatic rest, and memory-ledger tests for [`FluidGpu`]
//! (`TASK-S8-01`, `docs/slices/S8/TASK-S8-01-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_fluid --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator (`cargo xtask gpu`).

use std::time::Duration;

use cav_core::Vec3;
use cav_core::fluid::{FluidDims, FluidGridF32, FluidParams, PressureSolver, SolidMask};
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::{Gpu, GpuOptions, wgpu};
use cav_prof::memory::{GpuMemoryKind, MemoryLedger, check_gpu_ledger_vs_backend};
use cav_render::fluid::FluidGpu;
use cav_render::gpu_time::GpuTimer;

fn obstacle_mask(dims: FluidDims) -> SolidMask {
    let world_grid = WorldGrid { origin: Vec3::ZERO, pitch: dims.h, supersample: 1 };
    let mut leaves = Vec::new();
    for k in 8..10u32 {
        for j in 6..10u32 {
            for i in 6..10u32 {
                leaves.push(Leaf { key: morton::encode([i, j, k]), level: 0, count: 1, material: 0 });
            }
        }
    }
    leaves.sort_by_key(|l| l.key);
    let chunk = ChunkCells { key: ChunkKey::new(0, 0, 0), leaves, palette: vec![0] };
    SolidMask::from_world_chunks(dims, &world_grid, [&chunk]).expect("valid obstacle mask")
}

fn gpu_params() -> FluidParams {
    FluidParams {
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 8,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    }
}

fn max_abs_diff_slice(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0_f32, f32::max)
}

#[test]
fn gpu_fluid_matches_f32_cpu_twin_conserves_mass_and_projects_divergence() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let dims = FluidDims::new(16, 16, 16, 0.25, Vec3::ZERO).unwrap();
    let mask = obstacle_mask(dims);
    let params = gpu_params();
    let dt = 0.02;

    let mut cpu = FluidGridF32::new(dims, params, mask.clone()).unwrap();
    cpu.add_thermal_blob(Vec3::new(2.0, 2.0, 1.0), 0.7, 4.0);
    for k in 3..5 {
        for j in 7..9 {
            for i in 3..6 {
                let idx = dims.w_idx(i, j, k);
                if mask.az[idx] > 0.0 {
                    cpu.w[idx] = 0.5;
                }
            }
        }
    }
    let div_before = cpu.compute_divergence();
    assert!(div_before > 1e-1, "initial compressible impulse should have large divergence");
    let initial_mass = cpu.scalar_mass();
    let z0 = cpu.mean_theta_z();

    let mut gpu_fluid = FluidGpu::new(&gpu, &cpu);
    let mut gpu_readback = FluidGridF32::new(dims, params, mask.clone()).unwrap();

    for _ in 0..10 {
        cpu.step(dt).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        gpu_fluid.step(&gpu, &mut encoder, dt as f32, &params);
        gpu.queue.submit([encoder.finish()]);
    }
    gpu_fluid.read_state(&gpu, &mut gpu_readback).expect("read back fluid GPU state");

    let du = max_abs_diff_slice(&gpu_readback.u, &cpu.u);
    let dv = max_abs_diff_slice(&gpu_readback.v, &cpu.v);
    let dw = max_abs_diff_slice(&gpu_readback.w, &cpu.w);
    let dt_err = max_abs_diff_slice(&gpu_readback.theta, &cpu.theta);
    let dp = max_abs_diff_slice(&gpu_readback.p, &cpu.p);
    let worst = du.max(dv).max(dw).max(dt_err).max(dp);

    eprintln!(
        "gpu_fluid parity (16^3, 10 steps): du={du:.3e}, dv={dv:.3e}, dw={dw:.3e}, \
         dtheta={dt_err:.3e}, dp={dp:.3e}, worst={worst:.3e}"
    );
    assert!(worst < 1.0e-4, "GPU-vs-CPU f32 parity exceeded 1e-4: worst={worst:.3e}");

    let gpu_div = gpu_readback.compute_divergence();
    assert!(gpu_div <= 1.0e-5, "GPU max |div u| = {gpu_div:.3e} must be <= 1e-5");
    assert_eq!(gpu_readback.max_solid_face_velocity(), 0.0, "solid obstacle faces must remain 0.0");

    let rel_mass = (gpu_readback.scalar_mass() - initial_mass).abs() / initial_mass;
    assert!(rel_mass < 1.0e-5, "GPU scalar mass relative error {rel_mass:.3e} >= 1e-5");
    assert!(gpu_readback.mean_theta_z() > z0, "GPU buoyant parcel must rise");

    // Control 1: skipping projection on GPU leaves max |div u| > 1e-2.
    let mut unproj_cpu = FluidGridF32::new(dims, params, mask.clone()).unwrap();
    unproj_cpu.add_thermal_blob(Vec3::new(2.0, 2.0, 1.0), 0.7, 4.0);
    unproj_cpu.w[dims.w_idx(4, 7, 4)] = 0.5;
    let mut unproj_gpu = FluidGpu::new(&gpu, &unproj_cpu);
    unproj_gpu.skip_projection_control = true;
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    unproj_gpu.step(&gpu, &mut enc, dt as f32, &params);
    gpu.queue.submit([enc.finish()]);
    unproj_gpu.read_state(&gpu, &mut gpu_readback).expect("read unprojected GPU state");
    let unproj_div = gpu_readback.compute_divergence();
    assert!(unproj_div > 1.0e-2, "unprojected GPU control must fail divergence bound, got {unproj_div:.3e}");

    // Control 2: non-conservative scalar advection on GPU drifts in mass (> 1e-3 relative).
    let bad_params = FluidParams { non_conservative_scalar_control: true, ..params };
    let mut bad_cpu = FluidGridF32::new(dims, bad_params, mask).unwrap();
    bad_cpu.add_thermal_blob(Vec3::new(2.0, 2.0, 1.0), 0.7, 4.0);
    let bad_m0 = bad_cpu.scalar_mass();
    let mut bad_gpu = FluidGpu::new(&gpu, &bad_cpu);
    for _ in 0..20 {
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        bad_gpu.step(&gpu, &mut enc, dt as f32, &bad_params);
        gpu.queue.submit([enc.finish()]);
    }
    bad_gpu.read_state(&gpu, &mut gpu_readback).expect("read non-conservative GPU state");
    let bad_rel = (gpu_readback.scalar_mass() - bad_m0).abs() / bad_m0;
    assert!(bad_rel > 1.0e-3, "non-conservative GPU control must drift > 1e-3, got {bad_rel:.3e}");
}

#[test]
fn gpu_fluid_hydrostatic_rest_invariance_and_memory_ledger() {
    let gpu = Gpu::with_options(GpuOptions { timing: true, statistics: false })
        .expect("the GPU tier needs an adapter");
    let dims = FluidDims::new(16, 16, 16, 0.25, Vec3::ZERO).unwrap();
    let mask = obstacle_mask(dims);
    let params = gpu_params();
    let dt = 0.02;

    let cpu_rest = FluidGridF32::new(dims, params, mask.clone()).unwrap();
    let mut gpu_fluid = FluidGpu::new(&gpu, &cpu_rest);
    let mut readback = FluidGridF32::new(dims, params, mask).unwrap();

    let mut ledger_c3 = MemoryLedger::empty();
    let mut ledger_c8 = MemoryLedger::empty();
    for cycle in 1..=8 {
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        gpu_fluid.step(&gpu, &mut enc, dt, &params);
        gpu.queue.submit([enc.finish()]);
        gpu.wait_idle().expect("wait_idle");
        let _ = gpu.backend_memory();
        if cycle == 3 {
            gpu.memory(&mut ledger_c3);
        } else if cycle == 8 {
            gpu.memory(&mut ledger_c8);
        }
    }

    gpu_fluid.read_state(&gpu, &mut readback).expect("read rest GPU state");
    assert_eq!(readback.max_speed(), 0.0, "GPU hydrostatic rest must have exact zero velocity");
    assert_eq!(readback.compute_divergence(), 0.0);

    let mut ledger_after = MemoryLedger::empty();
    gpu.memory(&mut ledger_after);
    assert_eq!(ledger_after.gpu_kind(GpuMemoryKind::Readback).live_bytes, 0);
    assert_eq!(ledger_c3.gpu_live_bytes(), ledger_c8.gpu_live_bytes());
    assert_eq!(ledger_c8.gpu_live_bytes(), gpu_fluid.tracked_bytes());

    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(ledger_c8.gpu_live_bytes(), backend.total_bytes());
        assert!(check.passed, "PR-M3 ledger vs backend failed: {check:?}");
    }

    let timer = GpuTimer::new(&gpu);
    if timer.available() {
        for _ in 0..8 {
            let mut ft = timer.begin_frame(&gpu);
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            ft.frame_begin(&mut enc);
            gpu_fluid.step_timed(&gpu, &mut enc, dt, &params, Some(&mut ft));
            ft.frame_end(&mut enc);
            ft.resolve(&mut enc);
            gpu.queue.submit([enc.finish()]);
            ft.submitted(&gpu);
            assert!(timer.settle(&gpu, Duration::from_secs(2)), "GpuTimer settle timed out");
        }
    }
}
