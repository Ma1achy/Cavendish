# TASK-S9-05: No step in the signal on regrid

Branch: `feat/s9-05-no-step-regrid` (off `origin/main` `603b70b3`).
Specification: `plan/REBUILD.md` (§9.1a), `docs/research/fluids.md` (§§3, 5, 12), `reference/design/voxel.md` (§9), and `plan/tasks.yaml` (`TASK-S9-05`).
Crate placement:
- Piecewise-linear dipole-augmented tower response (`OctreeResponseMap` dipole weights, `dot_density_anomaly_linear`, `contribute_fluid_state_linear`), hydrostatic perturbation transfer (`theta' = theta - theta_ref(z)`), `RegridEvent` ledger, and paired failing controls (`MonopoleOnlyReadoutControl`, `RawThetaTransferControl`, `PiecewiseConstantProlongControl`): `crates/cav-core/src/fluid/octree_refine.rs` (using solid-aware gradient reconstruction in `crates/cav-core/src/fluid/octree.rs` and `perturbation_scalar_mass` in `crates/cav-core/src/fluid/octree_projection.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Regrid signal continuity verification suite (`RS1`–`RS4`) and `cav_validate::case!` validation case (`RS5`, `"fluid.octree_no_step_on_regrid"`): `crates/cav-core/src/fluid/octree_regrid_continuity_tests.rs` (wired as `#[cfg(test)] mod octree_regrid_continuity_tests;` in `crates/cav-core/src/fluid/mod.rs`).

## 1. Pre-Registration

`git log -- docs/slices/S9/TASK-S9-05-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S9-05`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $(\mathcal{T}, \mathcal{F})$ be a 2:1 balanced octree (`OctreeGrid`, `OctreeFaces`) over cubic domain $\Omega = \mathbf{x}_0 + [0, L)^3$, with $N$ leaves $\ell \in \{0, \dots, N-1\}$ having centres $\mathbf{c}_\ell$, side lengths $h_\ell = 2^{\text{level}_\ell} h_{\min}$, regions $\Omega_\ell = \mathbf{c}_\ell + [-h_\ell/2, h_\ell/2)^3$, and volumes $V_\ell = h_\ell^3$. Because `OctreeResponseMap` integrates Cavendish's exact cuboid difference kernel (`cube_difference_paired`) over each leaf volume, monopole superposition $w_p = \sum_{m=0}^7 w_m$ already holds across octree splits to floating-point rounding (`~1e-15`). Spurious regrid steps $\delta(\Delta\phi) = \Delta\phi^+ - \Delta\phi^-$ arise from two mechanisms that are eliminated identically as follows:

1. **Piecewise-Linear Dipole-Augmented Tower Response (`OctreeResponseMap`):**
   Define the exact per-leaf density-anomaly monopole weight (`rad/(kg/m^3)`) and first-order dipole moment vector (`rad·m/(kg/m^3)`) about leaf centre $\mathbf{c}_\ell$:
   $$w_\ell = \int_{\Omega_\ell} R(\mathbf{x})\,dV, \qquad \mathbf{m}^{(1)}_\ell = \int_{\Omega_\ell} R(\mathbf{x}) (\mathbf{x} - \mathbf{c}_\ell)\,dV.$$
   Across any split of parent cell $p$ (side $h_p$) into 8 octant children $m \in \{0, \dots, 7\}$ at offsets $\mathbf{d}_m = \mathbf{c}_m - \mathbf{c}_p = \frac{h_p}{4}(\pm 1, \pm 1, \pm 1)$, exact integration obeys the identity:
   $$\mathbf{m}^{(1)}_p = \sum_{m=0}^7 \bigl(w_m \mathbf{d}_m + \mathbf{m}^{(1)}_m\bigr).$$
   Computing $\mathbf{m}^{(1)}_\ell$ via adaptive octant recursion (with exact `cube_difference_paired` near tower singularities and converged quadrature in analytic far regions) to `< 1e-13` relative accuracy—rather than a single-level sum $\sum_m w_m \mathbf{d}_m$ which captures only $3/4$ of the dipole—ensures machine-precision consistency across levels.

   Using the octree's reconstructed gradient $\mathbf{g}_\ell = \nabla_h(\Delta\rho)_\ell$ (exact on affine fields, Barth–Jespersen minmod-limited on non-affine fields, and excluding solid cells), the piecewise-linear readout is:
   $$C^{\text{lin}}_\ell = w_\ell\,\Delta\rho_\ell + \mathbf{m}^{(1)}_\ell \cdot \mathbf{g}_\ell \quad (0\ \text{on solid cells}), \qquad \Delta\phi^{\text{lin}} = \sum_{\ell=0}^{N-1} C^{\text{lin}}_\ell.$$
   On any affine field $\Delta\rho(\mathbf{x}) = a + \mathbf{g}\cdot\mathbf{x}$, conservative minmod-linear prolongation and restriction preserve $\Delta\rho_\ell = a + \mathbf{g}\cdot\mathbf{c}_\ell$ and $\mathbf{g}_\ell = \mathbf{g}$, so $\Delta\phi^{\text{lin}}$ is invariant (`delta_phi = 0` to `<= 1e-12`) across arbitrary multi-level refine/coarsen cycles, while smooth plumes improve from $O(h^2)$ regrid steps to $O(h^3\text{–}h^4)$. Existing monopole readout methods (`dot_density_anomaly`, `contribute_fluid_state`) remain unaltered, preserving `0.000e0` `GR1`/`PR2` uniform parity.

2. **Hydrostatic Perturbation Scalar Transfer (`HydrostaticReference`):**
   With Boussinesq background stratification $\theta_{\text{ref}}(z)$, density anomaly depends solely on the perturbation $\theta'_i = \theta_i - \theta_{\text{ref}}(z_i)$. Transferring $\theta'$ conservatively across coarsen/prolong operations and reconstructing $\theta_i = \theta_{\text{ref}}(z_i) + \theta'_i$ on the new leaf centres eliminates the $O(\tfrac{1}{32} h_p^2 \theta''_{\text{ref}}(z_p))$ curvature mismatch on `HydrostaticReference::{Quadratic, Profile}` while remaining algebraically identical for `None`, `Constant`, and `Linear`. At hydrostatic rest ($\theta_i = \theta_{\text{ref}}(z_i)$, $\mathbf{u} = \mathbf{0}$), $\theta'_i \equiv 0$ on both old and new grids, guaranteeing zero regrid velocity, zero divergence, zero phase jump, and zero subsequent drift.

3. **`RegridEvent` Ledger & Step-Jump Continuity Ratio:**
   Each adaptive regrid records a `RegridEvent` ledger entry `{ step, leaves_before, leaves_after, mass_before, mass_after, phi_before, phi_after, delta_phi_regrid }` with `delta_phi_regrid = phi_after - phi_before`. Across a dynamic trajectory with non-regrid steps $n \notin \{t_r\}$ and live regrid events $\{t_r\}$, the regrid step-jump ratio is:
   $$\gamma_{\text{jump}} = \frac{\max_{t_r} |\Delta\phi(t_r^+) - \Delta\phi(t_r^-)|}{\max_{n \notin \{t_r\}} |\Delta\phi_{n+1} - \Delta\phi_n|}.$$

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| RS1 | Constant & affine exact regrid continuity across multi-level refine/coarsen | Across forced multi-level refine and coarsen cycles covering near-tower leaves and T-junctions on all 3 axes (`X, Y, Z`): constant $\Delta\rho$ monopole signal jump `rel <= 1e-12`, affine $\Delta\rho(\mathbf{x}) = a + \mathbf{g}\cdot\mathbf{x}$ dipole-augmented signal jump `rel <= 1e-12`, and `mass_rel_err <= 1e-13`. | **`MonopoleOnlyReadoutControl`** incurs `> 1e-4` relative step on affine regrid; **`PiecewiseConstantProlongControl`** incurs `> 1e-2` relative step. |
| RS2 | Nonlinear `HydrostaticReference::{Quadratic, Profile}` regrid silence | On a multi-level graded 2:1 octree (`>= 3` levels, T-junctions on all 3 axes) starting from exact rest $\theta_i = \theta_{\text{ref}}(z_i)$, $\mathbf{u} = \mathbf{0}$ through forced refine + coarsen regrids and 20 post-regrid steps: `||u||_inf <= 1e-12` m/s, `max |div u| <= 1e-12` 1/s, `|phi+ - phi-| <= 1e-12` rad, post-regrid drift `<= 1e-12` rad, and $\theta'$ mass relative error `<= 1e-13`. | **`RawThetaTransferControl`** (transfers raw $\theta$ rather than $\theta'$) produces spurious currents `||u||_inf > 1e-5` m/s and regrid phase step `|phi+ - phi-| > 1e-9` rad. |
| RS3 | Dynamic buoyant plume crossing level boundaries (`>= 40` steps) | Evolving a buoyant thermal plume across coarse-to-fine and fine-to-coarse level boundaries over `>= 40` steps with multiple live `regrid_fluid_state_by_response` / `regrid_fluid_state_with_ledger` events: at every regrid $t_r$, step-jump ratio `|phi+ - phi-| / max_nonregrid |phi_{n+1} - phi_n| <= 0.1`, `mass_rel_err <= 1e-13`, `max_div_after <= 1e-11`, and the adaptive $\Delta\phi(t)$ trajectory tracks the uniform reference (`<= 5e-2` relative L2/final discrepancy). | **`NonConservativeRegridControl`** breaks mass conservation (`mass_rel_err > 1e-3`) and step continuity (jump ratio `> 1.0`); **`PiecewiseConstantProlongControl`** elevates regrid jump ratio above the continuity threshold (`> 0.1` or strictly worse than production). |
| RS4 | Multi-fluid air/water parity & `RegridEvent` ledger integrity | Both air ($\rho_0 = 1.225\ \text{kg/m}^3$, $\beta = 3.4\times 10^{-3}\ \text{K}^{-1}$) and water ($\rho_0 = 1000.0\ \text{kg/m}^3$, $\beta = 2.1\times 10^{-4}\ \text{K}^{-1}$) pass `RS1`–`RS3` through the exact same code path, returning `RegridEvent` ledger records matching pre/post `leaf_count`, `mass`, and `phi` to `<= 1e-14`. | **`MonopoleOnlyReadoutControl`**, **`RawThetaTransferControl`**, **`PiecewiseConstantProlongControl`**, and **`NonConservativeRegridControl`** each fail their respective checks for both air and water. |
| RS5 | Validation suite integration (`cav_validate::case!`) | `validation_octree_no_step_on_regrid` (`"fluid.octree_no_step_on_regrid"`) verifies `RS1`–`RS4` gates (affine continuity `<= 1e-12`, nonlinear rest silence `<= 1e-12`, live plume jump ratio `<= 0.1`, mass `<= 1e-13`, divergence `<= 1e-11`, ledger match `<= 1e-14`) for both air and water. | **`MonopoleOnlyReadoutControl`** and **`RawThetaTransferControl`** fail the continuity/silence gates. |


## 2. Implementation

### Implementation summary
- **Solid-aware gradient reconstruction (`crates/cav-core/src/fluid/octree.rs`):**
  - Added `OctreeGrid::reconstruct_gradient_with_solid` and `OctreeGrid::prolong_selected_with_solid` (delegated to by `reconstruct_gradient` / `prolong_selected` with `solid: None` to preserve existing behaviour identically), excluding solid cells (`solid[i] != 0`) from face stencils, 26-neighbourhood min/max bounds, and axial slope limiting.
- **Perturbation scalar mass (`crates/cav-core/src/fluid/octree_projection.rs`):**
  - Added `OctreeFluidState::perturbation_scalar_mass` computing $\sum_{\text{fluid}} V_i (\theta_i - \theta_{\text{ref}}(z_i))$ across fluid leaves.
- **Piecewise-linear dipole readout, perturbation transfer & `RegridEvent` ledger (`crates/cav-core/src/fluid/octree_refine.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`):**
  - Extended `OctreeResponseMap` with `dipole_weights_rad_m_per_kg_m3: Vec<Vec3>`, `build_with_dipole`, `build_readout_with_dipole`, `build_with_dipole_and_breaks`, `has_dipole_weights`, `dot_density_anomaly_linear`, `contribute_density_anomaly_linear`, `contribute_fluid_state_linear`, and `contribute_fluid_state_with_control`, leaving existing monopole readout paths (`dot_density_anomaly`, `contribute_fluid_state`) untouched to preserve `0.000e0` `GR1`/`PR2` parity.
  - Evaluated $\mathbf{m}^{(1)}_\ell = \int_{\Omega_\ell} R(\mathbf{x})(\mathbf{x} - \mathbf{c}_\ell)\,dV$ to machine precision via far-field Gauss–Legendre quadrature (`GL5`/`GL6`/`GL7`/`GL8`/`GL10` across `[16h, 6h, 3.5h, 2.0h, 1.1h]` thresholds using the cancellation-free `(upper - lower) * (b + a) / (ra * rb * (ra + rb))` difference kernel) and Divergence-Theorem closed-form integration (`oint r n dS + (s - c) int (1/r) dV` via `cube_potential`) with small-gap adaptive octant splitting (`point_inv_r_dipole_and_size` + `pair_dipole_within`) for near-tower and singular cells, alongside untouched-leaf cache reuse across regrids (`OctreeResponseMap::build_internal` / `MultiTowerResponseMap::remap_to_grid`).
  - Updated `regrid_fluid_state_by_response` (and `#[cfg(test)] regrid_fluid_state_to_target`) to transfer perturbation $\theta' = \theta - \theta_{\text{ref}}(z)$ conservatively across coarsening and prolongation, reconstructing $\theta_i = \theta_{\text{ref}}(z_i) + \theta'_i$ on the target grid; wired `GoalRefinementControl::{MonopoleOnlyReadoutControl, RawThetaTransferControl, PiecewiseConstantProlongControl}`.
  - Added `RegridEvent` ledger struct and `regrid_fluid_state_with_ledger` returning pre/post `leaf_count`, `mass`, `phi`, and `delta_phi_regrid`.
- **Verification suite (`crates/cav-core/src/fluid/octree_regrid_continuity_tests.rs`):**
  - Implemented `rs1`–`rs4` and `cav_validate::case!` `validation_octree_no_step_on_regrid` (`"fluid.octree_no_step_on_regrid"`), verifying crossover boundaries (`0.5h`–`14.5h`), small-gap `breaks_s`, solid-wall-adjacent splitting, genuine `Option<f64>` uniform-reference trajectory parity for both air and water, zero `unsafe`, and zero `wasm32` conditional compilation.

## 3. Verification Results

### Measured results (`cav-core::fluid::octree_regrid_continuity_tests`, 5 tests passed)
- **RS1 (`rs1_constant_and_affine_regrid_continuity_and_controls`, `3.985 s`):**
  - Octant dipole identity (`m_p` vs `sum_m (w_m d_m + m_m)` across near-tower singularity, GL crossover boundaries up to `14.5h`, and small-gap `breaks_s`): `dipole_split_rel = 2.668e-14` (`<= 1e-13`).
  - Constant field monopole jump across multi-level refine/shift/coarsen cycles: `const_rel = 9.843e-16` (`<= 1e-12`).
  - Affine field dipole-augmented jump (including T-junctions beside solid obstacle `[6, 8]^3`): `affine_rel = 1.574e-14` (`<= 1e-12`), `solid_affine_rel = 2.390e-15` (`<= 1e-12`), `mass_rel = 1.665e-14` (`<= 1e-13`).
  - Paired failing controls: `MonopoleOnlyReadoutControl` (via `contribute_fluid_state_with_control`) `monopole_ctrl = 1.816e0` (`> 1e-4`); `PiecewiseConstantProlongControl` `pwc_ctrl = 8.708e-1` (`> 1e-2`).
- **RS2 (`rs2_nonlinear_hydrostatic_regrid_silence_and_control`, `2.745 s`):**
  - Multi-level graded 2:1 octree (`HydrostaticReference::{Quadratic, Profile}`) through forced refine + live AMR coarsen + 20 post-regrid steps each: `||u||_inf = 1.852e-18` m/s (`<= 1e-12`), `max |div u| = 3.086e-18` 1/s (`<= 1e-12`), `|phi+ - phi-| = 2.527e-19` rad (`<= 1e-12`), `drift = 2.500e-19` rad (`<= 1e-12`), `theta'` `pert_mass = 3.553e-15` (`<= 1e-13`).
  - Paired failing control `RawThetaTransferControl`: `raw_bad_u = 5.773e-4` m/s (`> 1e-5`), `raw_bad_jump = 2.745e-3` rad (`> 1e-9`).
- **RS3 (`rs3_dynamic_buoyant_plume_crossing_levels_and_controls`, `7.299 s`):**
  - Buoyant thermal plume over `40` steps with `4` live regrids (`refined = 10`, `coarsened = 12`): `jump_ratio = 2.333e-2` (`<= 0.1`), `mass_err = 7.973e-16` (`<= 1e-13`), `max_div_after = 6.574e-14` (`<= 1e-11`), uniform-reference trajectory error `traj_err = 1.847e-2` (`<= 5e-2`).
  - Paired failing controls: `NonConservativeRegridControl` (`mass_err = 3.990e-2 > 1e-3`, `jump_ratio = 2.172e1 > 1.0`); `PiecewiseConstantProlongControl` (`pwc_jump = 3.776e-2 > 1.5 * 2.333e-2`).
- **RS4 (`rs4_multi_fluid_air_water_and_regrid_ledger_integrity`, `23.612 s`):**
  - **Air** ($\rho_0 = 1.225$, $\beta = 3.4\times 10^{-3}$): `rs1=(aff=1.574e-14, solid=2.390e-15, mono_ctrl=1.816e0, pwc_ctrl=8.708e-1)`, `rs2=(u=1.852e-18, jump=2.527e-19, raw_u=5.773e-4)`, `rs3=(jump_ratio=2.333e-2, mass_err=7.973e-16, div=6.574e-14, traj=1.847e-2, pwc_jump=3.776e-2)`.
  - **Water** ($\rho_0 = 1000.0$, $\beta = 2.1\times 10^{-4}$): `rs1=(aff=1.452e-14, solid=8.451e-15, mono_ctrl=1.816e0, pwc_ctrl=8.708e-1)`, `rs2=(u=1.144e-19, jump=1.274e-17, raw_u=3.574e-5)`, `rs3=(jump_ratio=2.197e-2, mass_err=6.803e-16, div=6.126e-14, traj=1.839e-2, pwc_jump=3.906e-2)`.
  - `RegridEvent` ledger entries matched pre/post `leaf_count`, `mass`, and `phi` to `<= 1e-14`.
- **RS5 (`validation_octree_no_step_on_regrid` / `"fluid.octree_no_step_on_regrid"`, `14.204 s`):**
  - Passed (`RS1`–`RS4` gates and paired failing controls verified for both air and water).

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --tests -- -D warnings` — passed (exit `0`).
- **`cav-core::fluid::octree_regrid_continuity_tests` (`cargo nextest run -p cav-core -E 'test(octree_regrid_continuity_tests)' --no-capture`):** `5 passed; 0 failed` (`0` slow, `596` skipped) in `51.859 s`.
- **`cav-core` fluid quick suite (`cargo test -p cav-core --lib fluid -- --skip slow_ --skip gpu_`):** `56 passed; 0 failed; 0 ignored` (`534` filtered out) in `27.05 s`.
