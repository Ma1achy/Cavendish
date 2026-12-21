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


## 2. What was built and verified

### Implementation summary
- **`cav-core::fluid`** (`crates/cav-core/src/fluid/{mod,pressure,tests}.rs`, modularised across core MAC state/advection, multigrid/Krylov pressure solvers, and unit tests):
  - Generic staggered 3D MAC grid [`MacGrid<T>`] (`FluidGridF64` and `FluidGridF32` sharing a single discretisation) with face-centred velocities (`u, v, w`), cell-centred temperature anomaly (`theta = T - T_0`), kinematic pressure perturbation (`p = p' / rho_0`), discrete divergence (`div`), and solid cell / open-face fraction masks (`SolidMask` with `ax, ay, az`, `vol_frac`).
  - Explicit forward Euler time integration with conservative flux-form scalar advection (`AdvectionScheme::TvdVanLeer`, `Central`, `UpwindFirstOrder`) and staggered MAC momentum advection + explicit diffusion (`nu`, `kappa`), no-slip/free-slip tangential wall reflections, Boussinesq vertical buoyancy (`f_z = g * beta * theta_face`), and a deliberately broken `non_conservative_scalar_control` arm. Higher-order SSP-RK2/3 or BCG slope transport for the heated cavity benchmark is scheduled for `TASK-S8-04`.
  - Discrete Poisson–Helmholtz pressure projection (`-(div(a grad p) + lambda * p) = -(1/dt) div u*`, Neumann `dp/dn = 0` on closed walls, optional `helmholtz_lambda <= 0` hook) with four solvers: geometric `Mgpcg`, `Pcg`, geometric `Multigrid` V-cycle (exact twin of the GPU solver, with symmetric alternating coarsest smoothing), and `RbSor`.
  - `NaN`-propagating reductions (`nan_max`), directional Courant check (`dt * max_cell sum_d |u_d| / h < 0.5`), and `SolidMask::from_world_chunks` adapter mapping world `ChunkCells` (including `level > 0` merged leaves and negative `ChunkKey`s) and `WorldGrid` occupancy into solid cell and open-face masks.
- **`cav-render::fluid`** (`crates/cav-render/src/fluid.rs`, `crates/cav-render/src/fluid.wgsl`):
  - Core WebGPU compute solver (`FluidGpu`) executing `cs_advect_scalar`, `cs_advect_u`, `cs_advect_v`, `cs_advect_w`, `cs_divergence`, `cs_rb_smooth`, `cs_restrict_residual`, `cs_prolongate_add`, and `cs_project_u/v/w`.
  - `FluidGpu::new` validates `FluidParams`, enforces binary `0/1` `vol_frac` (fractional cut cells land in `TASK-S8-02`), and checks `max_storage_buffer_binding_size`. `FluidGpu::step` / `step_timed` validate `dt`, `omega`, and `PressureSolver` (`Multigrid` or `RbSor` via explicit `GpuPressureMode`, rejecting `Mgpcg`/`Pcg`), and document one-step-per-encoder submission when `dt`/`params` vary.
  - Declares 7 `var<storage,` bindings in `fluid.wgsl` (`<= 6` bound per compute pass, within WebGPU's 8-buffer default), packs `(ax, ay, az, is_fluid)` into a single `vec4<f32>` buffer per multigrid level, allocates all resources via `cav_render::tracked` (`GpuMemoryKind::Other`, `Globals`, `Readback`), and registers `("fluid", &["fluid.wgsl"])` in `xtask/src/web.rs` `WGSL_MODULES`.
- **GPU parity & conservation tests** (`crates/cav-render/tests/gpu_fluid.rs`):
  - `gpu_fluid_matches_f32_cpu_twin_conserves_mass_and_projects_divergence` (50-step obstacle-free & obstacle F3 conservation/parity, step-1 F2 `<= 1e-6 * div_before`, GPU Helmholtz parity & residual, validation checks, and paired unprojected/non-conservative controls) and `gpu_fluid_hydrostatic_rest_invariance_and_memory_ledger` (50-step F1 rest invariance with and without solid obstacles, `GpuLedger`/`PR-M3`, `GpuTimer`) — verified on the NVIDIA GeForce GTX 1660 SUPER (`2/2 passed` in `3.55 s`).

### Verification ledger (CPU, WebAssembly & GTX 1660 SUPER GPU)
- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Workspace clippy:** `cargo clippy --workspace --all-targets -- -D warnings` — passed (exit `0`, zero warnings across all 17 crates).
- **WebAssembly target:** `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features` — passed (exit `0`).
- **GTX 1660 SUPER GPU tests (`cargo test -p cav-render --test gpu_fluid -- --test-threads=1 --nocapture`):** **2 passed; 0 failed** in `3.55 s`:
  - `gpu_fluid_hydrostatic_rest_invariance_and_memory_ledger` — passed (50-step obstacle & obstacle-free rest invariance `== 0.0`, `GpuLedger`/`PR-M3` accounting, `GpuTimer`).
  - `gpu_fluid_matches_f32_cpu_twin_conserves_mass_and_projects_divergence` — passed; measured 50-step `16^3` obstacle GPU-vs-CPU `f32` parity: `du = 2.235e-8`, `dv = 2.980e-8`, `dw = 5.960e-8`, `dtheta = 2.384e-7`, `dp = 1.073e-7`, `worst = 2.384e-7` (`< 1e-4`), step-1 `<= 1e-6 * div_before`, Helmholtz parity & residual `< 1e-5`, and 50-step sealed-box scalar conservation `< 1e-5`.
- **Non-GPU unit & grammar tests (via `cargo-s25.ps1`):**
  - `cargo test -p cav-core --lib -- --skip slow_` — `495 passed; 0 failed; 21 ignored; 8 filtered out` (includes `f1`–`f5` and `NaN` propagation in `fluid::tests`).
  - `cargo test -p cav-render --lib -- --skip gpu_ --skip slow_` — `224 passed; 0 failed; 4 ignored; 18 filtered out` (includes `fluid::tests::f5_fluid_wgsl_validates_for_core_webgpu_and_storage_limit`).
  - `cargo test -p cav-render --test wgsl_grammar` — `3 passed; 0 failed` (including `every_shipped_wgsl_module_keeps_the_spec_s_operator_grammar` covering `fluid.wgsl`).
  - `cargo test -p xtask -- --skip slow_` — `71 passed; 0 failed; 2 filtered out` (includes `the_crates_depend_as_the_plan_says`, `every_library_crate_warns_of_missing_docs`, `only_cav_prof_alloc_permits_unsafe_code`, `the_committed_floors_file_names_both_tiers`, and `the_progress_grid_s_tasks_are_readable`).
- **Test floors & task status:** `xtask/floors.txt` updated to `quick 2369` (`+7`) and `gpu 242` (`+2`); `plan/tasks.yaml` updated with `TASK-S8-01` `status: done`.
