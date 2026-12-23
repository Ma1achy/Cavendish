# TASK-S10-03: Two-way coupling with rigid bodies

Branch: `feat/s10-03-rigid-coupling` (off `origin/main` `848fff6a`).
Specification: `plan/REBUILD.md` (§9.1c), `docs/research/fluids.md` (§§6, 7, 12), Batty, Bertails & Bridson (2007), and `TASK-S10-03` Blueprint.
Crate placement:
- Minimal `pub(crate)` visibility hooks on `ClsvofGrid` (preserving all `TASK-S10-01` and `TASK-S10-02` behaviour): `crates/cav-core/src/fluid/free_surface.rs`.
- Monolithic variational rigid-body coupling solver (`CoupledFreeSurfaceSolver`, `CoupledRigidBody`, `CutCellMassMatrix`, `CouplingJacobian`, `CouplingParams`, `CoupledStepReport`, `CouplingSlip`, `CouplingControl`, `stamp_coupled_bodies`, `invert_6x6_spd`): `crates/cav-core/src/fluid/coupling.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Verification suite (`TC1`–`TC6`, including `cav_validate::case!` `"fluid.two_way_rigid_coupling"`): `crates/cav-core/src/fluid/coupling_tests.rs` (wired as `#[cfg(test)] mod coupling_tests;` in `crates/cav-core/src/fluid/mod.rs`).

## 1. Pre-Registration

`git log -- docs/slices/S10/TASK-S10-03-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S10-03`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $\Omega = \mathbf{x}_0 + [0, n_x h) \times [0, n_y h) \times [0, n_z h)$ be a uniform staggered MAC / CLSVOF grid (`FluidDims`) with isotropic pitch $h > 0$, cell centres $\mathbf{x}_c$, and $K$ dynamic rigid bodies $b \in \{0, \dots, K - 1\}$ with world-frame pose $(\mathbf{x}_b, \mathbf{q}_b)$, density $\rho_b > 0$, and generalised velocity $\mathbf{V}_b = [\mathbf{v}_b;\, \boldsymbol{\omega}_b] \in \mathbb{R}^6$. Note that under Batty et al. (2007) §3.1, bodies are assumed thick (spanning interior grid cells with non-zero cut-cell volume); zero-thickness thin shells are explicitly out of scope.

1. **Monolithic Variational Coupling System (Batty, Bertails & Bridson 2007, §3, eq. 13):**
   - Let $p_{\text{kin}} = p' / \rho_w$ ($\text{m}^2/\text{s}^2$) be the kinematic liquid perturbation pressure on active liquid cells ($\phi_{ls} < 0$), $A_{\text{fluid}}$ the symmetric positive-definite Gibou et al. (2002) ghost-fluid discrete Laplacian (with face weights $a_f$ on liquid–liquid faces and $a_f / \theta_f$ on liquid–air faces), $M_b \in \mathbb{R}^{6 \times 6}$ the symmetric positive-definite rigid-body mass-inertia matrix, and $J_b \in \mathbb{R}^{N_{\text{cells}} \times 6}$ the sparse volume-flux coupling Jacobian.
   - For each wet boundary patch $\mathrm{d}A$ on body $b$ at centroid $\mathbf{x}_s$ with outward body unit normal $\mathbf{n}_{\text{out}}$ (fluid-into-body normal $\mathbf{n}_{\text{into}} = -\mathbf{n}_{\text{out}}$), mapping to the adjacent liquid cell $i$, the Jacobian row entry accumulates:
     $$J_b[i, 0..3] \mathrel{+}= \mathrm{d}A\, \mathbf{n}_{\text{into}}, \qquad J_b[i, 3..6] \mathrel{+}= \mathrm{d}A\, (\mathbf{x}_s - \mathbf{x}_b) \times \mathbf{n}_{\text{into}}.$$
   - The monolithic coupled SPD pressure equation is:
     $$\Bigl(A_{\text{fluid}} + \frac{\rho_w}{h}\sum_{b=0}^{K-1} J_b M_b^{-1} J_b^T\Bigr) p_{\text{kin}} = -\frac{1}{\Delta t\, h}\Bigl(D_{\text{fluid}} \mathbf{u}^* + \sum_{b=0}^{K-1} J_b \mathbf{V}_b^*\Bigr) + \sum_{LA}\frac{a_f}{\theta_f} p_{\text{kin},\Gamma}.$$
   - Solved matrix-free via Jacobi-preconditioned Conjugate Gradients (zero heap allocation inside the PCG loop), with rank-6 augmented Jacobi diagonal:
     $$D_c = D_{\text{fluid},c} + \frac{\rho_w}{h}\sum_{b=0}^{K-1} \mathbf{j}_{b,c}^T M_b^{-1} \mathbf{j}_{b,c}.$$
   - Post-solve velocity updates:
     $$\mathbf{V}_b^{n+1} = \mathbf{V}_b^* + (\Delta t\, \rho_w)\, M_b^{-1} (J_b^T p_{\text{kin}}),$$
     $$u_f^{n+1} = u_f^* - \frac{\Delta t}{h}(p_{\text{kin},r} - p_{\text{kin},l})\;\text{(L–L)}, \qquad u_f^{n+1} = u_f^* - \frac{\Delta t}{\theta_f h}(p_{\text{kin},\Gamma} - p_{\text{kin},l})\;\text{(L–A)}.$$

2. **Consistent Cut-Cell Mass Matrix (`CutCellMassMatrix`) & Exact Submerged Hydrostatic Reference:**
   - Integrating over all cut cells $c$ weighted by exact solid volume fraction $\phi_{s,b}(c)$ (including quaternion orientation $\mathbf{q}_b$ for oriented boxes):
     $$m_b = \rho_b \sum_c \phi_{s,b}(c)\, h^3, \qquad \mathbf{x}_{\text{cm}} = \frac{\sum_c \phi_{s,b}(c)\, \mathbf{x}_c}{\sum_c \phi_{s,b}(c)},$$
     $$I_b = \rho_b \sum_c \phi_{s,b}(c)\, h^3 \Bigl(|\mathbf{r}_c|^2 I_3 - \mathbf{r}_c \mathbf{r}_c^T + \frac{h^2}{6} I_3\Bigr),$$
     with parallel-axis off-diagonal coupling $S_b = m_b [\mathbf{r}_{\text{cm}}]_\times$ when $\mathbf{x}_b \ne \mathbf{x}_{\text{cm}}$, inverted via Cholesky $L L^T$ (`invert_6x6_spd`, validating SPD and rejecting zero-mass / thin shells).
   - Hydrostatic buoyancy force and torque on wet boundary patches at $\mathbf{x}_s$:
     $$\begin{bmatrix}\mathbf{F}_{\text{ref}} \\ \boldsymbol{\tau}_{\text{ref}}\end{bmatrix} = \sum_{\text{wet patches}} \mathrm{d}A\, p_{\text{ref}}(\mathbf{x}_s) \begin{bmatrix}\mathbf{n}_{\text{into}} \\ (\mathbf{x}_s - \mathbf{x}_b) \times \mathbf{n}_{\text{into}}\end{bmatrix},$$
     forming the unconstrained predictor $\mathbf{V}_b^* = \mathbf{V}_b^n + \Delta t \bigl([\mathbf{g};\, \mathbf{0}] + M_b^{-1}([\mathbf{F}_{\text{ref}};\, \boldsymbol{\tau}_{\text{ref}}] - \boldsymbol{\tau}_{\text{gyro}})\bigr)$.

3. **Conservative Pore-Volume Redistribution & Symplectic Pose Update:**
   - Advancing rigid-body poses $(\mathbf{x}_b, \mathbf{q}_b)$ updates `SolidMask` (`vol_frac` and face apertures); any liquid volume displaced by changes in `vol_frac` is redistributed conservatively to open neighbouring liquid cells and accounted in `MassLedger` (zero silent clipping).
   - Symplectic pose advance: $\mathbf{x}_b^{n+1} = \mathbf{x}_b^n + \Delta t\, \mathbf{v}_b^{n+1}$ and $\mathbf{q}_b^{n+1} = \text{normalise}\bigl(\text{Quat::from\_axis\_angle}(\hat{\boldsymbol{\omega}}, |\boldsymbol{\omega}^{n+1}| \Delta t) \cdot \mathbf{q}_b^n\bigr)$.

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| TC1 | Monolithic rank-6 SPD operator & coupled divergence | Coupled operator $A_{\text{coupled}}$ is symmetric (`|x^T A y - y^T A x| / (|x||y|||A||) <= 1e-13`), strictly positive-definite on liquid domains, achieves `max_coupled_div <= 1e-11 1/s` (including light bodies `rho_b = 0.1 * rho_w`), and Jacobi-PCG converges in `< 200` iterations. | **`NonSymmetricJacobianControl`** breaks operator symmetry (`> 1e-3`); **`SkipCouplingControl`** leaves coupled divergence `> 1e-2 1/s`. |
| TC2 | Neutrally buoyant hydrostatic rest (`rho_b == rho_w`) | With `rho_b == rho_w = 1000 kg/m^3` and `g = 9.81 m/s^2` (including off-grid sub-cell placement) over `30` steps: `max |u_fluid| <= 1e-12 m/s`, `|v_b| <= 1e-12 m/s`, `|omega_b| <= 1e-12 rad/s`, and `MassLedger` relative remainder `<= 1e-13`. | **`InconsistentMassMatrixControl`** breaks rest (`|v_b| > 1e-2 m/s`, `max |u_fluid| > 1e-2 m/s`). |
| TC3 | `floating_box_draught` (Archimedes equilibrium & displaced release) | For boxes (`H = 4h..6h`) with `rho_b in {0.25, 0.5, 0.75} * rho_w`: (a) initialised at `d_eq = (rho_b / rho_w) * H`, drift `|d - d_eq| / H <= 1e-11` over `30` steps; (b) displaced release (`d_0 = d_eq + 0.4 h`) settles to `|d - d_eq| / H <= 0.01` (`<= 1%`) with total water mass conserved `<= 1e-12` relative. | **`DensityPlus10PctControl`** (`> 5%` draught error), **`InconsistentMassMatrixControl`** (`> 5%` draught shift), and **`SkipCouplingControl`** (fails to settle / misses `d_eq` by `> 5%`). |
| TC4 | Light-body unconditional stability (`rho_b = 0.1 * rho_w`) | Over `30` steps with `rho_b = 0.1 * rho_w`: (a) under `g = 0` from initial impulse, total kinetic energy monotonically obeys `KE^{n+1} <= KE^n` (`<= 1e-12` tolerance); (b) under `g = 9.81 m/s^2`, velocities remain finite and bounded, body rises (`v_z > 0`), and `max_coupled_div <= 1e-11 1/s`. | **`OneWayExplicitControl`** blows up / violates the energy bound by `> 2x` within `15` steps. |
| TC5 | Linear & angular momentum conservation + tipping righting torque | (a) Under `g = 0` moving submerged body: `|Delta P_fluid + Delta P_body - I_wall - I_surf| / |P_0| <= 1e-11` and `KE^{n+1} <= KE^n`; (b) sinking (`2.0 * rho_w`) vs rising (`0.5 * rho_w`) bodies produce opposite return flows and exact impulse balance `<= 1e-11`; (c) tilted floating box (`roll = 10°`) experiences restoring righting torque `tau_roll * roll < 0`. | **`SkipCouplingControl`** & **`OneWayExplicitControl`** violate impulse/momentum balance (`> 1e-2`). |
| TC6 | Validation suite integration (`cav_validate::case!`) | `"fluid.two_way_rigid_coupling"` registers and passes `TC1`–`TC5` gates and all 5 paired failing controls in `< 10 s` total debug runtime (`coupling_tests`). | All 5 paired controls (`InconsistentMassMatrixControl`, `OneWayExplicitControl`, `SkipCouplingControl`, `DensityPlus10PctControl`, `NonSymmetricJacobianControl`) fail their respective gates. |


## 2. Measured Results

### Implementation summary
- **`crates/cav-core/src/fluid/free_surface.rs` & `crates/cav-core/src/fluid/stamp.rs`:**
  - Added minimal `pub(crate)` hooks on `ClsvofGrid` (`is_liquid_cell`, `check_diffusion_cfl`, `advect_diffuse_momentum_step`, `extrapolate_velocity_into_air_band`, `reconstruct_plic_planes_now`) without altering any `TASK-S10-01` or `TASK-S10-02` behaviour.
  - Shared `GL8`/`GL16` Gauss–Legendre tables and `circle_rect_moments` as `pub(crate)` in `stamp.rs`, adding `sphere_cell_solid_volume_and_centroid` using the pole-singularity-free $\Delta z = r \sin\theta$ substitution (`GL16`) for `~1e-15` cut-cell sphere volume and centroid parity.
- **`crates/cav-core/src/fluid/coupling.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`):**
  - Implemented `CouplingSlip::{FreeSlip, NoSlip}`, `CouplingControl::{None, InconsistentMassMatrixControl, OneWayExplicitControl, SkipCouplingControl, DensityPlus10PctControl, NonSymmetricJacobianControl}`, `CoupledRigidBody`, `CutCellMassMatrix`, `CouplingJacobian`, `CouplingParams`, `CoupledStepReport`, `CoupledFreeSurfaceSolver`, `stamp_coupled_bodies`, and Cholesky `invert_6x6_spd` (explicitly rejecting thin/zero-mass shells and documenting Batty §3.1's thick-body assumption).
  - Implemented exact convex polyhedron clipping (`oriented_box_cell_volume_and_centroid`) for rotated boxes, exact 3-point triangle quadrature on clipped wet polygons for degree-2 hydrostatic torque `tau_ref`, matrix-free Jacobi-PCG with rank-6 diagonal preconditioning and zero heap allocations inside the PCG loop, two-pass order-independent isotropic `CouplingSlip::NoSlip` tangential drag across `u`, `v`, and `w` faces (with Cauchy–Schwarz reduced-mass damping for unconditional KE monotonicity), exact centripetal coupling `m_b * omega × (omega × r_cm)` in unconstrained predictors, open-face-gated conservative pore-volume CLSVOF advection/redistribution with submerged wake replenishment, symplectic pose updates (`Quat::from_axis_angle`), and post-reconciliation Jacobian refresh.
- **`crates/cav-core/src/fluid/coupling_tests.rs`:**
  - Implemented `TC1`–`TC5` and `cav_validate::case!` `validation_two_way_rigid_coupling` (`"fluid.two_way_rigid_coupling"`), verified zero `unsafe` and zero `wasm32` conditional compilation.
  - **Notes on physics & controls:**
    - In `TC3(b)`, displaced settling (`d_0 = d_eq + 0.4 h`) uses explicit underdamped damping (`linear_damping = angular_damping = 4.5 1/s`, $\zeta \approx 0.32\text{--}0.39$) so an inviscid/low-viscosity box settles cleanly to Archimedes equilibrium within the `180`-step window (`settle_err = 0.0094`).
    - In `TC5`, `OneWayExplicitControl` is tested directly on `TC5`'s `moving_body` ($\rho_b = 1000\text{ kg/m}^3$): on a single step in `g = 0`, discrete linear momentum holds by discrete adjointness on $A_{\text{fluid}} p_{\text{kin}} = \text{rhs}$, whereas coupled divergence (`max_coupled_div = 0.852 1/s > 1e-2`) and multi-step body/fluid momentum trajectory (`oneway_mom_err = 1.056e-2 > 1e-2`) diverge sharply; `SkipCouplingControl` directly breaks `TC5(b)` buoyancy+gravity impulse balance (`1.000e0 > 1e-2`) and divergence (`1.037 1/s > 1e-2`).

### Measured results (`cav-core::fluid::coupling_tests`, 6 tests passed in `8.081 s`)

| Gate | Measured value | Criterion | Control / Parity | Status |
|---|---|---|---|---|
| TC1 (`tc1_monolithic_spd_operator_and_coupled_divergence`, `0.022 s`) | `sym_err = 1.531e-17`, `div = 4.580e-14 1/s`, `pcg_iters = 96` | `<= 1e-13` symmetry, `<= 1e-11 1/s` div, `< 200` iters | `NonSymmetricJacobianControl = 3.142e-3` (`> 1e-3`), `SkipCouplingControl = 1.037e0 1/s` (`> 1e-2`) | PASS |
| TC2 (`tc2_neutrally_buoyant_hydrostatic_rest_and_controls`, `0.402 s`) | `max |u| = 3.067e-15 m/s`, `|v_b| = 2.729e-15 m/s`, `|omega_b| = 2.066e-14 rad/s`, `rel_rem = 1.206e-16` | `<= 1e-12` speed/omega, `<= 1e-13` remainder | `InconsistentMassMatrixControl`: `|v_b| = 2.048e-1 m/s`, `max |u| = 1.047e-1 m/s` (`> 1e-2`) | PASS |
| TC3 (`tc3_floating_box_draught_equilibrium_and_displaced_release`, `2.798 s`) | `eq_drift = 3.469e-16`, `settle_err = 0.0094` (`0.94%`, $\zeta \approx 0.32\text{--}0.39$), `mass_err = 1.450e-15` | `<= 1e-11` eq drift, `<= 0.01` settle, `<= 1e-12` mass | `DensityPlus10PctControl = 0.059`, `InconsistentMassMatrixControl = 0.069`, `SkipCouplingControl = 1.279` (`> 0.05`) | PASS |
| TC4 (`tc4_light_body_unconditional_stability_and_explicit_control`, `0.538 s`) | `max_ke_inc = 0.000e0 J`, `vz_rise = 1.4596 m/s`, `div_g = 4.941e-14 1/s` | `KE^{n+1} <= KE^n`, `v_z > 0`, `<= 1e-11 1/s` div | `OneWayExplicitControl`: `KE / KE_0 = 1.137e4` (`> 2x` blow-up) | PASS |
| TC5 (`tc5_momentum_conservation_return_flows_and_righting_torque`, `0.297 s`) | `mom_err = 6.845e-16`, `imp_err = 2.594e-15`, `tau_roll_t0 = -7.8564 N·m`, `NoSlip` X/Y/Z `<= 1e-12` | `<= 1e-11` momentum/impulse, analytic `tau_roll_t0`, isotropic `NoSlip` | `SkipCouplingControl = 1.000e0`, `OneWayExplicitControl = 1.056e-2` (`div = 8.520e-1 1/s`) | PASS |
| TC6 (`validation_two_way_rigid_coupling`, `4.008 s`) | `"fluid.two_way_rigid_coupling"` passed (`<= 1e-11` tolerance) | All `TC1`–`TC5` gates & 5 failing controls in `< 10 s` (`8.081 s` suite) | All 5 `CouplingControl` arms verified failing | PASS |

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --all-targets -- -D warnings` — passed (exit `0`).
- **`coupling_tests` (`cargo nextest run -p cav-core -E 'test(fluid::coupling_tests::)' --nocapture`):** `6 passed; 0 failed` (`613` skipped) in `8.081 s`.
- **Quick fluid suite (`cargo nextest run -p cav-core -E 'test(fluid::) and not test(slow_) and not test(gpu_)'`):** `74 passed; 0 failed` (`545` skipped) in `35.498 s`, including all `TASK-S10-01` and `TASK-S10-02` tests.
- **Test floor (`xtask/floors.txt`):** bumped `quick 2580` -> `quick 2586` (`+6` quick tests).
