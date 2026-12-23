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
