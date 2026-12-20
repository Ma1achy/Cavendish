# TASK-S8-01: Uniform GPU fluid on the world volume

Branch: `task/TASK-S8-01` (off `origin/main` `93b6bca5`).
Specification: `docs/research/fluids.md` (§§1, 2, 7, 8, 10, 11, 12) and `docs/research/fluids/cavity.py`.
Crate placement:
- CPU `f64` & `f32` twins + world-voxel occupancy adapter: `cav-core::fluid` (`crates/cav-core/src/fluid.rs`).
- Core WebGPU compute solver + `fluid.wgsl`: `cav-render::fluid` (`crates/cav-render/src/fluid.rs`, `crates/cav-render/src/fluid.wgsl`), registered in `xtask/src/web.rs` `WGSL_MODULES`.
- GPU parity & conservation tests: `crates/cav-render/tests/gpu_fluid.rs`.

## 1. Pre-registration (pass criteria and controls, written before implementation)

`git log -- docs/slices/S8/TASK-S8-01-report.md` records this section committed prior to any Rust or WGSL implementation of `TASK-S8-01`. Tolerances below are fixed ahead of execution.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| F1 | Hydrostatic rest invariance | Uniform `theta = 0` (`T = T_0`) in a sealed 3D box (with and without solid obstacles) remains at exact `max |u| == 0.0` over 50 steps on CPU `f64`, CPU `f32`, and GPU | A 1 K warm parcel (`theta > 0`) or non-zero velocity impulse yields `max |u| > 0` with upward vertical velocity |
| F2 | Discrete divergence-free projection | Buoyant plume and obstacle flow projects to `max |div u| < 1e-10` on CPU `f64` (`MGPCG`) and `max |div u| <= 1e-5` (and `<= 1e-6` of pre-projection `max |div u*|`) on CPU `f32` and GPU; optional Helmholtz `lambda < 0` yields `div u = lambda * dt * p` | Skipping pressure projection leaves `max |div u| > 1e-2` and fails the divergence bound |
| F3 | Conservative flux-form scalar mass conservation | Sealed box with a hot blob conserves `sum(theta) * h^3` to relative error `< 1e-12` over 50 steps on CPU `f64` and `< 1e-5` on CPU `f32` / GPU | Non-conservative advective-form (`u · grad theta`) scalar transport drifts (`> 1e-3` relative error) and fails |
| F4 | World-voxel occupancy, solid no-penetration & buoyancy rise | `WorldGrid` / `ChunkCells` voxel occupancy maps cleanly to solid cell and open-face masks (`ax, ay, az`); normal velocity across every solid/obstacle face stays exact `0.0`; a hot parcel (`theta > 0`, `beta > 0`) rises (`mean_z` increases) | Flipping the sign of `beta` fails upward rise; omitting the obstacle mask allows non-zero flow across obstacle faces |
| F5 | Directional CFL check & Core WebGPU / WGSL compliance | Directional Courant check enforces `dt * sum(|u_d| / h) < 0.5`; `fluid.wgsl` validates under `naga` with `Capabilities::empty()` (core WebGPU), binds `<= 8` storage buffers per shader stage, passes `wgsl_grammar`, compiles on `wasm32-unknown-unknown`, and is listed in `xtask/src/web.rs` `WGSL_MODULES` | Excessive time step fails the directional CFL check; invalid WGSL fails `naga` parse/validation |
| F6 | GPU-vs-CPU `f32` parity (`gpu_fluid.rs`) | Multi-step 3D MAC buoyant plume with a solid obstacle on GPU matches the `f32` CPU twin within `< 1e-4` across `u, v, w, theta, p`, drives `max |div u|` down cleanly, preserves hydrostatic rest `== 0.0`, and conserves scalar mass in a sealed box (`< 1e-5` relative); all GPU allocations tracked via `cav_render::tracked` (`GpuLedger`) | Unprojected GPU control leaves `max |div u| > 1e-2` and fails the divergence check |
