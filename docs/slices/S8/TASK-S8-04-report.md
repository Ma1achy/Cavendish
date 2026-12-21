# TASK-S8-04: Heated cavity within 1% (de Vahl Davis / Hortmann 1990)

Branch: `task/TASK-S8-04` (off `origin/main` `531e5795`).
Specification: `docs/research/fluids.md` (§§1, 4.1, 10, 11, 12) and `docs/research/fluids/cavity.py`.
Crate placement:
- Thermal boundary conditions, per-face wall slip, SSP-RK2/SSP-RK3 time integrators, diffusive stability checks, and `heated_cavity` benchmark helpers + reference tables: `cav-core::fluid` (`crates/cav-core/src/fluid/{mod,cavity,pressure,tests}.rs`).
- GPU parity boundary validation: `cav-render::fluid` (`crates/cav-render/src/fluid.rs`).

## 1. Pre-registration (pass criteria and controls, written before implementation)

`git log -- docs/slices/S8/TASK-S8-04-report.md` records this section committed prior to any Rust implementation of `TASK-S8-04`. Tolerances below are fixed ahead of execution and MUST NOT be altered after this commit.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| HC1 | Isothermal Dirichlet thermal walls, explicit diffusive stability, and GPU boundary guard | On a `(16, 1, 16)` 2D slab with `ThermalBoundary::Dirichlet(+0.5)` at `-x`, `ThermalBoundary::Dirichlet(-0.5)` at `+x`, `Adiabatic` on `-y/+y/-z/+z`, free-slip `-y/+y`, and `beta = 0.0`, the steady state matches the exact linear conduction profile `theta(x) = 0.5 - x/L` to `< 1e-10`, giving `\|Nu_hot - 1.0\| < 1e-10`, `\|Nu_cold - 1.0\| < 1e-10`, and `max \|u\| == 0.0`. Explicit diffusion stability enforcement rejects time steps violating `dt * max(nu, kappa) / h^2 >= limit`, `recommended_dt` satisfies both advective Courant and diffusive bounds, and `FluidGpu` explicitly rejects non-adiabatic thermal walls, non-`ForwardEuler` integrators, and per-face slip overrides with `FluidError::InvalidParams`. | Setting `beta = 0.0` at nominal `Ra = 1e4` yields `Nu == 1.0` and fails the convection Nusselt target (`Nu > 2.0`); an excessive diffusive time step fails `step` with `FluidError::DiffusionLimitExceeded`. |
| HC2 | Differentially heated cavity at `Ra = 1e3`, `Pr = 0.71` (`32 x 1 x 32` slab, `SspRk2`, `Central`) | Mean Nusselt number `Nu_mean = 0.5 * (Nu_hot + Nu_cold)` and mid-plane velocity maxima `u_max` (at `x = L/2`), `w_max` (at `z = L/2`) are each within **1%** (`relative error < 0.01`) of de Vahl Davis (1983) Table V (`Nu = 1.118`, `u_max = 3.649`, `w_max = 3.697`); thermal energy balance `\|Nu_hot - Nu_cold\| / Nu_mean < 0.01`; steady-state antisymmetry `max \|theta(i, 0, k) + theta(nx - 1 - i, 0, nz - 1 - k)\| < 1e-6`; discrete divergence `max \|div u\| < 1e-10`. | (a) Flipping the sign of `beta` (`-beta`) reverses circulation (`w(x < L/2, L/2) < 0` instead of `> 0`); (b) evaluating `Ra = 1e4` against the `Ra = 1e3` reference fails the 1% accuracy bound (`> 50%` error). |
| HC3 | Differentially heated cavity at `Ra = 1e4`, `Pr = 0.71` (`48 x 1 x 48` slab, `SspRk2`, `Central`) | `Nu_mean`, `u_max`, and `w_max` are each within **1%** (`relative error < 0.01`) of Hortmann, Peric & Scheuerer (1990) Table IV (`Nu = 2.24475`, `u_max = 16.1802`, `w_max = 19.6295`; also within 1% of de Vahl Davis 1983 `2.243`, `16.178`, `19.617`); thermal energy balance `\|Nu_hot - Nu_cold\| / Nu_mean < 0.01`; steady-state antisymmetry `< 1e-5`; discrete divergence `max \|div u\| < 1e-10`. | (a) Coarse `16 x 1 x 16` grid fails the 1% `Nu_mean` criterion against Hortmann; (b) `beta = 0.0` stays at `Nu == 1.0` and fails convection. |
| HC4 | Differentially heated cavity at `Ra = 1e5`, `Pr = 0.71` (`80 x 1 x 80` slab, `SspRk2`, `Central`, `slow_` tier) | `Nu_mean`, `u_max`, and `w_max` are each within **1%** (`relative error < 0.01`) of Hortmann et al. (1990) Table IV (`Nu = 4.52164`, `u_max = 34.7399`, `w_max = 68.6396`; also within 1% of de Vahl Davis 1983 `4.519`, `34.73`, `68.59`); thermal energy balance `\|Nu_hot - Nu_cold\| / Nu_mean < 0.01`; steady-state antisymmetry `< 1e-4`; discrete divergence `max \|div u\| < 1e-9`. | Coarse `32 x 1 x 32` grid fails the 1% `Nu_mean` criterion (`> 4%` error against Hortmann `4.52164`). |
| HC5 | Second-order spatial convergence, Richardson extrapolation, and `SspRk2`/`SspRk3` integration | Grid sequence `(16, 32, 64)` at `Ra = 1e3` exhibits observed spatial convergence order `p >= 1.8` in `Nu`; three-grid observed-order Richardson extrapolation at `Ra = 1e4` (`32, 48, 64` or `16, 32, 64`) lands within `0.3%` of Hortmann `2.24475`; `SspRk2` and `SspRk3` achieve expected temporal convergence on a smooth buoyancy-driven transient and preserve `TASK-S8-01` F1–F5 invariants (`f64` and `f32`). | First-order upwind scalar advection (`AdvectionScheme::UpwindFirstOrder`) on the same grid sequence degrades accuracy and fails the `<= 1%` / second-order convergence bound. |

## 2. What was built and verified

### Implementation summary
- **`cav-core::fluid`** (`crates/cav-core/src/fluid/{mod,cavity,tests}.rs`):
  - **Isothermal Dirichlet & adiabatic thermal walls:** Added `ThermalBoundary` (`Adiabatic`, `Dirichlet(f64)`), `DomainThermalBoundaries` (including `differentially_heated_x(theta_hot, theta_cold)`), and `boundary_thermal_flux` using the exact half-cell ghost-node diffusive flux `2 * kappa * (theta_wall - theta_cell) / h^2` in conservative flux form (`scalar_flux_x/y/z`), matching `docs/research/fluids/cavity.py`.
  - **Per-face tangential wall slip:** Added `WallFace`, `WallSlip` (`FromParams`, `NoSlip`, `FreeSlip`), and `DomainWallSlip` (including `DomainWallSlip::slab_y_free_slip()`) so a 2D `(nx, 1, nz)` slab runs through the identical 3D MAC solver with free-slip `-y/+y` faces and no-slip `-x/+x/-z/+z` cavity walls, while leaving `FluidParams::no_slip` 100% compatible with `TASK-S8-01`.
  - **Higher-order SSP-RK time integration & diffusive stability:** Added `TimeIntegrator` (`ForwardEuler` default, `SspRk2` Heun, `SspRk3` Shu–Osher) with simultaneous stage evaluation (`unprojected_simultaneous_substep`) and per-stage pressure projection, plus `active_diffusive_axes`, `diffusion_number`, `check_diffusion_stability` (`FluidError::DiffusionLimitExceeded`), and dimension-aware diffusive stability limiting in `recommended_dt` (`0.2 * h^2 / max(nu, kappa)` in 2D, `0.15 * h^2 / max(nu, kappa)` in 3D).
  - **Heated-cavity benchmark module (`cav_core::fluid::cavity`):** Implemented `HeatedCavityConfig`, `HeatedCavityMetrics` (`nu_hot`, `nu_cold`, `nu_mean`, `nu_midplane`, `energy_balance_rel`, `u_max`, `z_at_u_max`, `w_max`, `x_at_w_max`, `steady_residual`, `antisymmetry_error`, `max_div`, `steps`, `final_time`), `build_heated_cavity_grid`, `measure_heated_cavity`, `run_heated_cavity`, `richardson_extrapolate`, and published literature tables `DE_VAHL_DAVIS_1983` (Table V, p. 256) and `HORTMANN_1990` (Table IV, p. 202).
  - **Validation cases & unit tests:** Added `hc1`–`hc5` tests and three `cav_validate::case!` declarations (`fluid.heated_cavity_ra1e3`, `fluid.heated_cavity_ra1e4`, `fluid.heated_cavity_convergence_ra1e4`).
- **`cav-render::fluid`** (`crates/cav-render/src/fluid.rs`):
  - Added `validate_gpu_params` in `FluidGpu::new` and `FluidGpu::step_timed` so `FluidGpu` explicitly rejects non-adiabatic `thermal_bc`, per-face `wall_slip` overrides, and non-`ForwardEuler` integrators with `FluidError::InvalidParams`, preserving core WebGPU compliance and all `TASK-S8-01` GPU parity contracts, verified by `hc1_fluid_gpu_param_guard_rejects_cavity_only_options`.

### Measured heated-cavity benchmark results (`Pr = 0.71`, `SspRk2`, `Central`)

| Case | Grid | `Nu_mean` | `u_max` | `w_max` | Reference (`Nu`, `u_max`, `w_max`) | Relative errors (`Nu`, `u_max`, `w_max`) | Energy balance / Antisym / `max \|div u\|` |
|---|---|---|---|---|---|---|---|
| `Ra = 1e3` (`HC2`) | `32 x 1 x 32` | `1.12011` | `3.6469` | `3.7075` | dVD (1983): `1.118`, `3.649`, `3.697` | `+0.189%`, `-0.059%`, `+0.285%` | `1.98e-16` / `1.11e-16` / `1.43e-12` (`2300` steps, `t = 0.449`) |
| `Ra = 1e4` (`HC3`) | `48 x 1 x 48` | `2.25647` | `16.1838` | `19.6392` | Hortmann (1990): `2.24475`, `16.1802`, `19.6295` | `+0.522%`, `+0.022%`, `+0.049%` (`+0.600%` Nu vs dVD `2.243`) | `1.97e-16` / `1.11e-16` / `6.39e-13` (`4400` steps, `t = 0.382`) |
| `Ra = 1e5` (`HC4`, `slow_`) | `80 x 1 x 80` | `4.55137` | `34.7797` | `68.6109` | Hortmann (1990): `4.52164`, `34.7399`, `68.6396` | `+0.657%`, `+0.115%`, `-0.042%` (`+0.716%` Nu vs dVD `4.519`) | `0.00e0` / `1.11e-16` / `1.23e-12` (`10200` steps, `t = 0.319`) |

- **Convergence & Richardson extrapolation (`HC5`, `Ra = 1e4`):**
  - `16 x 1 x 16`: `Nu_mean = 2.37224` (`+5.679%` vs Hortmann)
  - `32 x 1 x 32`: `Nu_mean = 2.27247` (`+1.235%` vs Hortmann)
  - `64 x 1 x 64`: `Nu_mean = 2.25119` (`+0.287%` vs Hortmann)
  - Observed spatial order `p = 2.229`, three-grid Richardson extrapolation `Nu_extrap = 2.24542` (`+0.0298%` vs Hortmann `2.24475`, within `0.3%`).
  - Smooth temporal convergence (`16 x 1 x 16`, `T = 0.004`): `ForwardEuler` `3.104e-4` (ratio `2.03`), `SspRk2` `3.295e-6` (`p = 2.09`), `SspRk3` `7.408e-8` (`p = 3.16`).
- **Controls verified:**
  - `HC1` pure conduction (`beta_scale = 0.0` at nominal `Ra = 1e4`): `Nu_hot = 1.0`, `Nu_cold = 1.0` (`< 1e-10` error), `max |u| == 0.0`; fails convection target (`Nu > 2.0`); excessive diffusive `dt` rejected with `FluidError::DiffusionLimitExceeded`.
  - `HC2` flipped `beta` (`-1.0`): reverses vertical circulation (`w < -1.0` near hot `-x` wall); mismatched `Ra = 1e4` fails 1% accuracy against `Ra = 1e3` (`> 50%` error).
  - `HC3` coarse `16 x 1 x 16` control fails 1% accuracy (`+5.679%`); `HC4` coarse `32 x 1 x 32` control fails 1% accuracy (`> 4%`); `UpwindFirstOrder` at `Ra = 1e4` `32 x 1 x 32` degrades accuracy vs `Central`.

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Workspace clippy:** `cargo clippy --workspace --all-targets -- -D warnings` — passed (exit `0`, zero warnings across all 17 crates).
- **WebAssembly target:** `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features` — passed (exit `0`).
- **`cav-core` fluid suite (including `slow_`):** `cargo test -p cav-core --lib fluid::tests -- --nocapture` — `14 passed; 0 failed` in `185.79 s`.
- **`cav-core` non-slow suite:** `cargo test -p cav-core --lib -- --skip slow_` — `499 passed; 0 failed; 21 ignored; 12 filtered out` in `33.88 s`.
- **`cav-render` non-GPU/non-slow suite:** `cargo test -p cav-render --lib -- --skip gpu_ --skip slow_` — `225 passed; 0 failed; 4 ignored; 18 filtered out` in `28.82 s`.
- **WGSL grammar:** `cargo test -p cav-render --test wgsl_grammar` — `3 passed; 0 failed` in `0.05 s`.
- **GPU fluid test compile-check:** `cargo test -p cav-render --test gpu_fluid --no-run` — compiled cleanly (exit `0`).
- **`xtask` suite:** `cargo test -p xtask -- --skip slow_` — `71 passed; 0 failed; 2 filtered out` in `13.87 s`.
- **Test floors & task status:** `xtask/floors.txt` updated to `quick 2374` (`+5`) and `slow 91` (`+4`); `plan/tasks.yaml` updated with `TASK-S8-04` `status: done`.

