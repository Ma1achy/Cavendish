# TASK-S9-04: Fully refined equals uniform; at-rest on a graded grid

Branch: `feat/s9-04-uniform-parity-and-rest` (off `origin/main` `081fbf91`).
Specification: `plan/REBUILD.md` (§9.1a), `docs/research/fluids.md` (§§1, 4.2, 5, 12), `reference/design/voxel.md` (§9), and `plan/tasks.yaml` (`TASK-S9-04`).
Crate placement:
- Staggered uniform-parity advection/viscosity/time-integration upgrades on `OctreeFluidState` and `OctreeFluidParams`: `crates/cav-core/src/fluid/octree_projection.rs` (reusing `tvd_face_value` and `FluidParams` types from `crates/cav-core/src/fluid/mod.rs`).
- Multi-step uniform parity, multi-level graded hydrostatic rest with tower readout, air/water material readiness tests, and `cav_validate::case!`: `crates/cav-core/src/fluid/octree_parity_tests.rs` (wired as `#[cfg(test)] mod octree_parity_tests;` in `crates/cav-core/src/fluid/mod.rs`).

## 1. Pre-Registration

`git log -- docs/slices/S9/TASK-S9-04-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S9-04`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $(\mathcal{T}, \mathcal{F})$ be a 2:1 balanced octree (`OctreeGrid`, `OctreeFaces`) over cubic domain $\Omega = \mathbf{x}_0 + [0, L)^3$ with root level $L_{\max}$ and finest cell pitch $h_{\min} = L / 2^{L_{\max}}$.

1. **Multi-Step Uniform MAC Equivalence (`all leaves at level == 0`):**
   When every leaf sits at $\ell_i = 0$ ($h_i = h_{\min}$, $N_{\text{leaves}} = N^3$ with $N = 2^{L_{\max}}$), `OctreeFluidState` is isomorphic to the uniform staggered MAC solver `FluidGridF64` (`MacGrid<f64>`):
   - Every interior open face $f \in \mathcal{F}$ is `FaceKind::Equal` with equal-level neighbours, so scalar advection (`AdvectionScheme::{TvdVanLeer, Central, UpwindFirstOrder}`), explicit thermal diffusion ($\kappa$), staggered MAC momentum advection and viscous Laplacian ($\nu$, with domain `DomainWallSlip` and solid `no_slip` ghost reflections), Boussinesq buoyancy $g\beta\,\bar{\theta}_f$, time integration (`TimeIntegrator::{ForwardEuler, SspRk2, SspRk3}`), and MGPCG pressure projection $L p = -\frac{1}{\Delta t} D_{\text{vol}} \mathbf{u}^*$ evaluate the identical discrete operators step-for-step.
   - Across steps $n = 1, \dots, K$, with identical initial state and matched solver tolerance ($\text{tol} \le 10^{-13}$):
     $$\|\mathbf{u}_{\text{oct}}^n - \mathbf{u}_{\text{mac}}^n\|_\infty \le 10^{-12}\ \text{m/s}, \quad \|\theta_{\text{oct}}^n - \theta_{\text{mac}}^n\|_\infty \le 10^{-12}\ \text{K}, \quad \|p_{\text{oct}}^n - p_{\text{mac}}^n\|_\infty \le 10^{-12}\ \text{m}^2/\text{s}^2,$$
     and discrete divergence matches to $|D_{\max,\text{oct}}^n - D_{\max,\text{mac}}^n| \le 10^{-12}\ \text{s}^{-1}$ (with $D_{\max,\text{oct}}^n \le 10^{-11}\ \text{s}^{-1}$).
   - Coupling Boussinesq density anomalies $\Delta\rho_i^n = -\rho_0 \beta \theta_i^n$ to the exact cuboid tower response kernel (`OctreeResponseMap::contribute_fluid_state` vs `FluidResponseMap::contribute_mac_grid`), the predicted interferometer phase shift satisfies:
     $$\frac{|\Delta\phi_{\text{oct}}^n - \Delta\phi_{\text{mac}}^n|}{\max(|\Delta\phi_{\text{mac}}^n|, 10^{-30})} \le 10^{-12}.$$

2. **Well-Balanced Hydrostatic Rest & Zero Spurious Gravity Drift on Graded 2:1 Octrees:**
   Let $\mathcal{T}$ be a multi-level 2:1 balanced octree ($\ge 3$ active refinement levels with T-junctions normal to all three axes $X, Y, Z$) containing interior solid obstacles/cavities ($s_i = 0$ on solid leaves, $a_f = 0$ on closed faces). Starting from $\mathbf{u}^0 = \mathbf{0}$ and vertical thermal stratification $\theta^0(\mathbf{c}_i) = \theta_0(z_i)$:
   - For linear $\theta_0(z) = c_0 + c_1 z$ with `HydrostaticReference::None` (no background subtraction), and for nonlinear/general smooth profiles $\theta_0(z)$ with `HydrostaticReference::Profile` (and `HydrostaticReference::Linear` / `Quadratic`), face buoyancy
     $$b_f = g\beta\,\frac{\theta'_{L_f} + \theta'_{R_f}}{2}\,\frac{z_{R_f} - z_{L_f}}{\Delta_f}, \qquad \theta'_i = \theta_i - \theta_{\text{ref}}(z_i),$$
     lies identically in the image of the discrete face gradient $G$ on every equal-level and T-junction face ($\mathbf{b} = G\Phi$).
   - Consequently, over long multi-step runs ($n = 1, \dots, K$ with $K \in [20, 50]$ and $\nu > 0$):
     $$\|\mathbf{u}^n\|_\infty \le 10^{-12}\ \text{m/s}, \quad \max_i |(D\mathbf{u}^n)_i| \le 10^{-12}\ \text{s}^{-1}, \quad \frac{|M^n - M^0|}{\max(|M^0|, 1)} \le 10^{-13},$$
     where $M^n = \sum_{\text{fluid}} V_i \theta_i^n$, and the interferometer tower phase readout exhibits zero spurious drift:
     $$|\Delta\phi(t_n) - \Delta\phi(0)| \le 10^{-12}\ \text{rad}.$$

3. **Multi-Fluid Material Readiness (`REBUILD.md` §9.1a — Air and Water):**
   The same adaptive solver and response map satisfy both uniform-MAC parity (PR1–PR2) and graded-grid hydrostatic rest (PR3) without material-specific code paths for:
   - **Air:** $\rho_0 = 1.225\ \text{kg/m}^3$, $\beta = 3.4 \times 10^{-3}\ \text{K}^{-1}$ (with physical $\nu = 1.5 \times 10^{-5}\ \text{m}^2/\text{s}$ and diffusive/viscous transport).
   - **Water:** $\rho_0 = 1000.0\ \text{kg/m}^3$, $\beta = 2.1 \times 10^{-4}\ \text{K}^{-1}$ (with physical $\nu = 1.0 \times 10^{-6}\ \text{m}^2/\text{s}$ and diffusive/viscous transport).

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| PR1 | Multi-step uniform MAC parity (full physics, BCs, obstacles, integrators) | On fully refined `level == 0` octrees (empty box, interior solid obstacle, adiabatic & isothermal Dirichlet thermal BCs, no-slip & mixed `DomainWallSlip`, `TvdVanLeer`/`Central`/`UpwindFirstOrder`, `ForwardEuler`/`SspRk2`/`SspRk3`) over 15–20 steps with active advection, diffusion ($\kappa > 0$), viscosity ($\nu > 0$), and buoyancy: `||u_oct - u_mac||_inf <= 1e-12`, `||theta_oct - theta_mac||_inf <= 1e-12`, `||p_oct - p_mac||_inf <= 1e-12`, `|div_oct - div_mac| <= 1e-12` (`div_oct <= 1e-11`), and scalar mass error `<= 1e-13`. | **`OmitMomentumTermsControl`** (drops momentum advection and viscosity) and **`SkipProjectionControl`**: both break multi-step velocity/scalar parity (`> 1e-3`). |
| PR2 | Full-chain gravity-interferometer readout parity (`OctreeResponseMap` vs `FluidResponseMap`) | Across the multi-step uniform `level == 0` evolution (empty box and solid obstacle), `OctreeResponseMap::contribute_fluid_state` matches `FluidResponseMap::contribute_mac_grid` to relative error `<= 1e-12` (and `<= 1e-12` rad) at every step. | **`OmitGeometryWeightControl`** (uniform unit weights) and **`SkipProjectionControl`** (or coarsening a sub-region): break interferometer signal parity (`> 1e-2` relative error). |
| PR3 | Graded 2:1 octree hydrostatic rest with obstacles, stratifications & zero gravity drift | On multi-level graded 2:1 octrees (`>= 3` levels, T-junctions on all 3 axes, interior solid blocks/cavities) with linear $\theta_0(z)$ (`HydrostaticReference::None` and `Linear`) and nonlinear $\theta_0(z)$ (`HydrostaticReference::Profile` and `Quadratic`) over 30–50 steps: `||u||_inf <= 1e-12` m/s, `max |div u| <= 1e-12` 1/s, scalar mass error `<= 1e-13`, and tower interferometer drift `|Delta phi(t) - Delta phi(0)| <= 1e-12` rad. | **`NonWellBalancedBuoyancyControl`**: produces parasitic currents `||u||_inf >> 1e-4` m/s and non-zero spurious interferometer drift (`>> 1e-10` rad) on the exact same graded grid; **`UnbalancedTJunctionFluxControl`** breaks T-junction flux symmetry (`> 1e-2`). |
| PR4 | Multi-fluid material readiness (air & water parameters, REBUILD §9.1a) | Both air-like (`rho_0 = 1.225`, `beta = 3.4e-3`) and water-like (`rho_0 = 1000`, `beta = 2.1e-4`) parameterisations satisfy multi-step uniform MAC + interferometer parity (PR1–PR2, `<= 1e-12`) and 30-step graded-grid hydrostatic rest + zero gravity drift (PR3, `<= 1e-12`). | **`NonWellBalancedBuoyancyControl`** fails graded rest (`||u||_inf >> 1e-4` m/s) and **`OmitMomentumTermsControl`** breaks multi-step uniform parity (`> 1e-3`) for both air and water. |
| PR5 | Validation suite integration (`cav_validate::case!`) | `validation_octree_uniform_parity_and_graded_rest` (`fluid.octree_uniform_parity_and_graded_rest`) passes all uniform multi-step + interferometer parity (`<= 1e-12`), graded hydrostatic rest (`<= 1e-12`), and air + water gates. | **`NonWellBalancedBuoyancyControl`** fails the hydrostatic rest gate (`||u||_inf >> 1e-4` m/s). |


## 2. Implementation

### Implementation summary
- **Uniform-MAC parity upgrades on `OctreeFluidParams` & `OctreeFluidState`** (`crates/cav-core/src/fluid/octree_projection.rs`, reusing `tvd_face_value` and `boundary_thermal_flux` made `pub(crate)` in `crates/cav-core/src/fluid/mod.rs`):
  - Extended `OctreeFluidParams` with `advect_scheme: AdvectionScheme`, `wall_slip: DomainWallSlip`, and `time_integrator: TimeIntegrator` (copied 1-to-1 in `OctreeFluidState::from_uniform_mac`, with matching `helmholtz_lambda != 0.0` validation for `SspRk2`/`SspRk3`).
  - Added `OctreeProjectionControl::OmitMomentumTermsControl` as the paired failing control for multi-step momentum advection and viscosity parity.
  - Updated `OctreeFluidState::advect_diffuse_scalar_into` to apply exact `tvd_face_value` (`TvdVanLeer`, `Central`, `UpwindFirstOrder`) and `boundary_thermal_flux` along equal-level stencils (reusing `mod.rs`), falling back to Barth–Jespersen limited gradients across T-junctions.
  - Added `staggered_mac_momentum_step` (`transverse_mac_fluxes` / `transverse_mac_side`) evaluating the exact staggered MAC momentum advection, viscous Laplacian, and `DomainWallSlip` / `no_slip` ghost reflections on equal-level stencils while retaining conservative octree fluxes across T-junctions.
  - Added `TimeIntegrator::{ForwardEuler, SspRk2, SspRk3}` stage evaluation (`unprojected_simultaneous_substep` + `blend_state`) and directional per-leaf Courant checking in `check_stability`.
- **Verification suite & validation case** (`crates/cav-core/src/fluid/octree_parity_tests.rs`, wired in `crates/cav-core/src/fluid/mod.rs`):
  - Implemented `pr1`–`pr4` and `validation_octree_uniform_parity_and_graded_rest` (`fluid.octree_uniform_parity_and_graded_rest`), covering multi-step uniform MAC parity, `OctreeResponseMap` vs `FluidResponseMap` interferometer readout parity, 40-step multi-level graded 2:1 hydrostatic rest with solid blocks/cavities and zero gravity drift, and air/water material parameterisations. Zero `unsafe` code and zero `target_arch = "wasm32"` conditional compilation.

## 3. Verification Results

### Measured results (`cav-core::fluid::octree_parity_tests`, `0.520 s` across 5 tests)
- **PR1 (`pr1_multi_step_uniform_mac_parity_full_physics_and_controls`, `0.296 s`):**
  - Case A (`ForwardEuler`, `TvdVanLeer`, empty box, $\nu=3.0\times 10^{-3}$, $\kappa=4.0\times 10^{-3}$, 18 steps): `u_inf = 5.169e-15`, `theta_inf = 1.119e-13`, `p_inf = 2.968e-14`.
  - Case B (`SspRk2`, `Central`, interior obstacle, Dirichlet thermal BCs, `DomainWallSlip::slab_y_free_slip()`, 15 steps): `u_inf = 1.882e-15`, `theta_inf = 3.908e-14`, `p_inf = 7.077e-15`.
  - Case C (`SspRk3`, `UpwindFirstOrder`, free-slip, 15 steps): `u_inf = 2.280e-15`, `theta_inf = 2.309e-14`, `p_inf = 3.542e-14`.
  - Paired failing controls: `OmitMomentumTermsControl` (`u_inf = 6.678e-3`, `theta_inf = 1.850e-2`, both `> 1e-3`); `SkipProjectionControl` (`u_inf = 5.817e-2`, `theta_inf = 3.814e-1`, both `> 1e-3`).
- **PR2 (`pr2_uniform_gravity_interferometer_readout_parity_and_controls`, `0.281 s`):**
  - Empty box & solid obstacle over 16 steps (`AION-10` gradiometer): `worst_phi_rel = 2.745e-15` (`<= 1e-12`), `worst_phi_abs = 3.903e-18` rad (`<= 1e-12`), per-cell phase contribution `cell_err = 5.034e-13` (`<= 1e-12`).
  - Paired failing controls: `OmitGeometryWeightControl` `omit_geom_rel = 1.073e3` (`> 1e-2`); `SkipProjectionControl` `skip_phi_rel = 2.305e-2` (`> 1e-2`).
- **PR3 (`pr3_graded_octree_hydrostatic_rest_obstacles_and_zero_gravity_drift`, `0.280 s`):**
  - Multi-level graded 2:1 octree (`max_level = 4`, levels `{0, 1, 2, 3}`, T-junctions on all 3 axes `X, Y, Z`, two interior solid blocks/cavities) over 40 steps ($\Delta t = 0.05$ s, $\nu = 1.5\times 10^{-5}$):
    - `linear_none_ref` (`HydrostaticReference::None`): `||u||_inf = 1.210e-14` m/s, `max |div u| = 5.533e-14`, `mass_err = 0.000e0`, `drift = 1.388e-17` rad; `NonWellBalancedBuoyancyControl`: `bad_u = 6.736e-2` m/s, `bad_drift = 3.252e-6` rad.
    - `linear_with_ref` (`HydrostaticReference::Linear`): `||u||_inf = 0.000e0` m/s, `max |div u| = 0.000e0`, `mass_err = 0.000e0`, `drift = 0.000e0` rad; `NonWellBalancedBuoyancyControl`: `bad_u = 6.736e-2` m/s, `bad_drift = 3.252e-6` rad.
    - `quadratic_with_ref` (`HydrostaticReference::Quadratic`): `||u||_inf = 2.962e-17` m/s, `max |div u| = 4.937e-17`, `mass_err = 0.000e0`, `drift = 0.000e0` rad; `NonWellBalancedBuoyancyControl`: `bad_u = 6.266e-2` m/s, `bad_drift = 4.326e-6` rad.
    - `nonlinear_profile` (`HydrostaticReference::Profile`): `||u||_inf = 0.000e0` m/s, `max |div u| = 0.000e0`, `mass_err = 0.000e0`, `drift = 0.000e0` rad; `NonWellBalancedBuoyancyControl`: `bad_u = 9.439e-2` m/s, `bad_drift = 7.286e-6` rad.
    - `constant_diffusive` ($\kappa = 2.1\times 10^{-5}$, adiabatic): `||u||_inf = 7.707e-15` m/s, `max |div u| = 3.255e-14`, `mass_err = 0.000e0`, `drift = 6.939e-18` rad.
  - `UnbalancedTJunctionFluxControl` broke operator symmetry (`> 1e-2`), and `SkipBalanceControl` failed `check_balanced()` and was rejected by `OctreePoissonOperator::build`.
- **PR4 (`pr4_multi_fluid_air_and_water_parity_and_graded_rest`, `0.395 s`):**
  - **Air** ($\rho_0 = 1.225\ \text{kg/m}^3$, $\beta = 3.4\times 10^{-3}\ \text{K}^{-1}$): uniform parity `(u=4.462e-15, theta=1.172e-13, p=2.528e-14, phi=1.233e-15, bad_u=6.764e-3)`, 30-step graded rest nonlinear `(u=0.000e0, div=0.000e0, drift=0.000e0)`, 30-step graded rest linear non-zero-signal `(u=1.579e-16, div=1.110e-15, drift=0.000e0)`, `bad_u=4.760e-3`.
  - **Water** ($\rho_0 = 1000.0\ \text{kg/m}^3$, $\beta = 2.1\times 10^{-4}\ \text{K}^{-1}$): uniform parity `(u=3.246e-15, theta=9.237e-13, p=1.502e-14, phi=2.075e-15, bad_u=5.489e-3)`, 30-step graded rest nonlinear `(u=0.000e0, div=0.000e0, drift=0.000e0)`, 30-step graded rest linear non-zero-signal `(u=4.067e-16, div=2.734e-15, drift=0.000e0)`, `bad_u=2.940e-4`.
- **PR5 (`validation_octree_uniform_parity_and_graded_rest` / `fluid.octree_uniform_parity_and_graded_rest`, `0.227 s`):**
  - Passed (`<= 1e-12` across air & water uniform parity + interferometer readout + step-by-step graded hydrostatic rest; `NonWellBalancedBuoyancyControl` fails `> 1e-4` m/s and gravity drift `> 1e-9` rad).

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --tests -- -D warnings` — passed (exit `0`).
- **`cav-core` fluid quick suite (`cargo test -p cav-core --lib fluid -- --skip slow_ --skip gpu_`):** `51 passed; 0 failed; 0 ignored` (`533` filtered out) in `10.26 s` (`+5` quick tests in `fluid::octree_parity_tests`, `0.520 s` via `nextest`).
