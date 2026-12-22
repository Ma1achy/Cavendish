# TASK-S9-03: Goal-oriented refinement by tower response

Branch: `feat/s9-03-goal-refinement` (off `origin/main` `6b72ee8a`).
Specification: `docs/research/fluids.md` (§§3, 5, 12), `reference/design/voxel.md` (§§9.3–9.5), and `plan/tasks.yaml` (`TASK-S9-03`).
Crate placement:
- Exact octree leaf tower response map (`OctreeResponseMap`, `MultiTowerResponseMap`), goal-oriented dual-weighted phase error indicator $\eta_\ell$, hysteresis + leaf-budget-capped 2:1 balanced refinement/coarsening, conservative `OctreeFluidState` regridding with `S9-02` `MGPCG` re-projection, and paired failing controls: `cav-core::fluid::octree_refine` (`crates/cav-core/src/fluid/octree_refine.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`).
- CPU unit tests and `cav_validate::case!` validation case: `crates/cav-core/src/fluid/octree_refine.rs` (`#[cfg(test)] mod tests`).

## 1. Pre-Registration

`git log -- docs/slices/S9/TASK-S9-03-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S9-03`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $(\mathcal{T}, \mathcal{F})$ be a 2:1 balanced octree (`OctreeGrid`, `OctreeFaces`) over cubic domain $\Omega = \mathbf{x}_0 + [0, L)^3$, with $N$ leaves $\ell \in \{0, \dots, N-1\}$ having centres $\mathbf{c}_\ell$, side lengths $h_\ell = 2^{\text{level}_\ell} h_{\min}$, and volumes $V_\ell = h_\ell^3$.

1. **Exact Octree Leaf Gravity Readout & Tower Response Map (`OctreeResponseMap`):**
   Using Cavendish's exact cuboid difference kernel (`cube_difference_paired`) integrated over the interferometer flight-time quadrature (`FluidResponseSpec`: tower position $\mathbf{x}_{\text{tower}}$, `Instrument`, `Channel`), define the per-leaf mass sensitivity $W_{\text{mass},\ell}$ (`rad/kg`) and exact volume-integrated density-anomaly response weight (`rad / (kg/m^3)`):
   $$w_\ell = \int_{\Omega_\ell} R(\mathbf{x})\,dV = V_\ell \, W_{\text{mass},\ell}, \qquad W_{\theta,\ell} = -\rho_0 \beta \, w_\ell \quad [\text{rad/K}].$$
   Define the spatial response gradient $\nabla R(\mathbf{c}_\ell)$ (`rad / (kg·m)`) by centred differences of the cuboid response kernel along each Cartesian axis. For a per-leaf density anomaly field $\Delta\rho_\ell$ (`kg/m^3`, e.g. Boussinesq $\Delta\rho_\ell = -\rho_0 \beta (\theta_\ell - \theta_{\text{ref}})$), the signed leaf contribution and total octree gravity signal are:
   $$C_\ell = w_\ell \, \Delta\rho_\ell, \qquad S_{\text{octree}} = \sum_{\ell=0}^{N-1} C_\ell,$$
   satisfying exact contribution conservation $\left|\sum_\ell C_\ell - S_{\text{octree}}\right| / \max(|S_{\text{octree}}|, 1) \le 10^{-13}$ and exact uniform-grid parity (`<= 1e-12`) against `FluidResponseMap` (`response.rs`) when all leaves sit at `level == 0`.

2. **Multi-Tower & Differential Gradiometer Response (`MultiTowerResponseMap`):**
   Given $M \ge 1$ tower response maps $\{w_{t,\ell}, \nabla R_{t,\ell}\}_{t=0}^{M-1}$:
   - **`MaxAbs` envelope:** $w^{\text{eff}}_\ell = \max_{t} |w_{t,\ell}|$ and $|\nabla R^{\text{eff}}_\ell| = \max_{t} |\nabla R_{t,\ell}|$.
   - **`WeightedDifference` ($\alpha \in \mathbb{R}^M$, e.g. $[1, -1]$ for gradiometer difference $R_1 - R_2$):**
     $$w^{\text{eff}}_\ell = \sum_{t=0}^{M-1} \alpha_t w_{t,\ell}, \qquad \nabla R^{\text{eff}}_\ell = \sum_{t=0}^{M-1} \alpha_t \nabla R_{t,\ell}, \qquad S_{\text{diff}} = \sum_{\ell=0}^{N-1} w^{\text{eff}}_\ell \, \Delta\rho_\ell.$$

3. **Goal-Oriented Error Indicator $\eta_\ell$ (Dual-Weighted Response Error Bound in SI Radians):**
   For each leaf $\ell$, measure the local density-anomaly variation $\Delta\rho_{\text{local}}(\ell)$ (`kg/m^3`) combining discrete face-neighbour gradient $\tfrac{1}{2} h_\ell |\nabla_h (\Delta\rho)_\ell|$ and local jump/curvature proxy $\Delta\rho_{\text{curv}}(\ell)$ across the leaf's interior neighbours. The goal-oriented indicator in exact SI gravity-signal units (`rad`) is:
   $$\eta_\ell = |w^{\text{eff}}_\ell| \cdot \Delta\rho_{\text{local}}(\ell) + |\nabla R^{\text{eff}}(\mathbf{c}_\ell)| \cdot h_\ell \cdot |\Delta\rho_\ell| \cdot V_\ell \quad [\text{rad}].$$
   Because $\eta_\ell$ weights both sub-cell density variation by $|w^{\text{eff}}_\ell|$ and local density magnitude by $|\nabla R^{\text{eff}}| h_\ell V_\ell$, a perturbation near a tower produces a large $\eta_\ell$ (even where locally smooth), whereas an identical plume far from the tower has orders-of-magnitude smaller $|w^{\text{eff}}_\ell|$ and $|\nabla R^{\text{eff}}|$ and stays coarse.

4. **Hysteresis, Budget Cap & Conservative Regridding (`GoalRefinementConfig`):**
   With validated thresholds $0 \le \tau_{\text{coarsen}} < \tau_{\text{refine}}$, level bounds `0 <= min_level <= max_level <= dims.max_level`, and budget `max_leaves >= 1`:
   - Leaves with $\eta_\ell > \tau_{\text{refine}}$ and `level > min_level` refine in descending $\eta_\ell$ priority order while strictly enforcing `leaf_count() <= max_leaves` and 2:1 balance (`check_balanced().is_ok()`).
   - Sibling octants of 8 leaves all with $\eta_\ell < \tau_{\text{coarsen}}$ and `level < max_level` conservatively restrict when 2:1 balance permits.
   - Leaves in $[\tau_{\text{coarsen}}, \tau_{\text{refine}}]$ hold their level (`0` chatter flips under small oscillations).
   - Regridding transfers `theta` via `OctreeGrid::coarsen_where` + `prolong_selected` (`mass_err <= 1e-13`), transfers `face_vel` conservatively across matched/coarsened/refined faces, and re-projects with `S9-02` `MGPCG` (`||D u||_inf <= 1e-11`), preserving hydrostatic rest (`||u||_inf <= 1e-12` m/s).

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| GR1 | Exact octree response readout, uniform parity, multi-tower & validation | Fully refined (`level == 0`) `OctreeResponseMap` weights and signal match `FluidResponseMap` to relative/max error `<= 1e-12`; signed leaf contributions conserve sum `|sum C_l - S_octree| <= 1e-13`; multi-tower `WeightedDifference([1, -1])` matches `S_1 - S_2` to `<= 1e-13`; invalid parameters (`NaN`, negative thresholds, `coarsen_threshold >= refine_threshold`, `max_leaves == 0`, mismatched buffer lengths) are refused with `FluidError::InvalidParams` / `FluidError::MaskMismatch`. | **`BlindGradientControl`** (uniform unit response weights) fails exact response parity against `FluidResponseMap` (`> 1e-1`). |
| GR2 | Goal-oriented refinement vs uniform & blind-gradient controls | Given two identical thermal/density plumes (equal amplitude and spatial profile), one near the tower and one far from the tower: goal-oriented refinement places strictly finer leaves (`min_level` finer and more fine leaves) in the near-tower plume ROI than the far plume ROI, preserves 2:1 balance (`check_balanced().is_ok()`), uses `>= 3x` fewer leaves than **`UniformGridControl`** at comparable/better signal accuracy, and achieves strictly smaller gravity-signal error (`>= 2x` lower error and lower error per leaf) than **`BlindGradientControl`** under the same `max_leaves` budget. | (a) **`UniformGridControl`**: requires `>= 3x` more leaves for the same finest pitch / signal accuracy. (b) **`BlindGradientControl`**: ignores tower response $R$, wastes half its fine leaf budget on the far plume, and incurs `>= 2x` larger gravity-signal error at the same `max_leaves` budget. |
| GR3 | Hysteresis dead-band stability & strict leaf-budget cap | Across repeated indicator perturbation cycles inside the hysteresis dead band `(coarsen_threshold, refine_threshold)`, topology undergoes `0` refine/coarsen flips (`chatter_flips == 0`); across all refinement passes `leaf_count() <= max_leaves` and `check_balanced().is_ok()` hold unconditionally. | **`NoHysteresisControl`** (`coarsen_threshold == refine_threshold`): exhibits `>= 4` refine/coarsen chatter flips under the identical oscillating indicator perturbations. |
| GR4 | Conservative regrid mass conservation, divergence-free re-projection & hydrostatic rest | Across goal-oriented adaptive regrids (refine + coarsen + 2:1 balance + `MGPCG` re-projection): scalar mass error `|M_after - M_before| / max(|M_before|, 1) <= 1e-13`; post-regrid divergence `||D u||_inf <= 1e-11`; hydrostatic rest (`u = 0`, constant/linear `theta(z)`) stays at rest (`||u||_inf <= 1e-12` m/s) through regrid and subsequent steps. | **`NonConservativeRegridControl`**: breaks scalar mass conservation across adaptive regrid (`> 1e-3` relative error). |
| GR5 | Validation suite integration (`cav_validate::case!`) | `validation_octree_goal_oriented_tower_refinement` (`fluid.octree_goal_oriented_tower_refinement`) passes all parity (`<= 1e-12`), mass conservation (`<= 1e-13`), divergence (`<= 1e-11`), and near-tower vs blind-control superiority gates. | **`BlindGradientControl`** fails signal-error gate at the shared leaf budget. |


## 2. Implementation

### Implementation summary
- **`cav-core::fluid::octree_refine`** (`crates/cav-core/src/fluid/octree_refine.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`, reusing `collect_flight_nodes`/`eval_cell_response` in `response.rs` and `solve_linear_gradient` in `octree.rs`):
  - **Exact octree leaf tower response & contribution maps (`OctreeResponseMap`, `OctreeContributionMap`):** Computes per-leaf cuboid mass sensitivity $W_{\text{mass},\ell}$ (`rad/kg`), exact volume-integrated density-anomaly weight $w_\ell = V_\ell W_{\text{mass},\ell}$ (`rad/(kg/m^3)`), centred-difference spatial gradient $\nabla R(\mathbf{c}_\ell)$ (`rad/(kg·m)`), and thermal sensitivity $W_{\theta,\ell} = -\rho_0 \beta w_\ell$, matching `FluidResponseMap` to machine precision at `level == 0` via `to_uniform_response_map` and evaluating Boussinesq `OctreeFluidState` contributions via `contribute_fluid_state` (with explicit `dims` and slice-length guards).
  - **Multi-tower & gradiometer ensemble (`MultiTowerResponseMap`, `ResponseCombineMode`):** Supports `MaxAbs` tower envelopes and linear `WeightedDifference` combinations (e.g. $R_1 - R_2$) with exact gradient vector superposition.
  - **Dual-weighted phase error indicator (`compute_goal_indicators`, `compute_goal_indicators_with_solid`, `GoalIndicatorBreakdown`):** Evaluates $\eta_\ell = |w^{\text{eff}}_\ell|\,\Delta\rho_{\text{local}}(\ell) + |\nabla R^{\text{eff}}(\mathbf{c}_\ell)|\,h_\ell\,|\Delta\rho_\ell|\,V_\ell$ in exact SI radians using 2:1 neighbour least-squares gradient reconstruction and face-jump/curvature variation, skipping solid cells and solid neighbours so uniform fluid beside obstacles produces zero artificial boundary indicator.
  - **Hysteresis, unconditional budget-capped 2:1 balanced refinement & conservative regridding (`GoalRefinementConfig`, `GoalRefinementControl`, `build_goal_oriented_grid_for_field`, `regrid_fluid_state_by_response`):** Enforces strict parameter validation (`NaN`, negative thresholds, `coarsen_threshold >= refine_threshold`, `max_leaves == 0`, `max_leaves` below `max_level` floor, level bounds), hysteresis dead-band stability, upfront `enforce_leaf_budget` coarsening when starting over budget, priority-ordered binary-searched `max_leaves` refinement under guaranteed 2:1 balance, homogeneous-only coarsening (`coarsen_homogeneous_pass`, never merging mixed solid/fluid sibling groups), exact piecewise-constant `solid` inheritance (`inherit_solid_on_split`), conservative `coarsen_where` + level-by-level minmod-linear `prolong_selected` scalar transfer, `open_frac`-weighted conservative face-velocity transfer across matched/coarsened/refined/split faces, and `S9-02` `OctreeMgHierarchy` `MGPCG` divergence-free re-projection.
  - **Paired failing controls (`GoalRefinementControl`):** `UniformGridControl`, `BlindGradientControl`, `NoHysteresisControl`, and `NonConservativeRegridControl`. Zero `unsafe` code, full `missing_docs` rustdoc coverage.

## 3. Verification Results

### Measured results (`cav-core::fluid::octree_refine::tests`, 5 tests passed)
- **GR1 (`gr1_octree_response_readout_matches_uniform_mac_grid_and_conserves_contributions`, `1.332 s`):**
  - Uniform `level == 0` parity against `FluidResponseMap`: `w_mass_err = 0.000e0`, `w_rho_err = 0.000e0`, `sig_err = 1.045e-15` (`<= 1e-12`).
  - Signed contribution sum conservation on graded octree: `sum_err = 0.000e0` (`<= 1e-13`).
  - Multi-tower `WeightedDifference([1.0, -1.0])` `effective_density_weights` differential signal `diff_err = 1.518e-18` (`<= 1e-13`) and `effective_grad_r_norm` verified against exact vector difference (`<= 1e-13`); `ResponseCombineMode::MaxAbs` verified per-leaf against `max(|w_0|, |w_1|)` and `max(|grad R_0|, |grad R_1|)` (`<= 1e-14`).
  - Invalid-parameter guards (`NaN`, negative `coarsen_threshold`, `coarsen_threshold >= refine_threshold`, `max_leaves == 0`, `max_leaves` below `max_level` floor, negative `rho0`, mismatched `dims` and slice lengths) cleanly refused with `Err(FluidError::InvalidParams(_))` / `Err(FluidError::MaskMismatch(_))`; both `OmitGeometryWeightControl` and uniform-weight `BlindGradientControl` fail parity (`> 1e-1`).
- **GR2 (`gr2_goal_oriented_refinement_targets_near_tower_plume_and_beats_blind_and_uniform_controls`, `3.224 s`):**
  - Two identical plumes (near tower vs far across room) with `budget = 480`:
    - Goal-oriented (`None`): `379` leaves (`10.8x` fewer than `UniformGridControl` `4096` leaves), near-plume ROI `(min_level = 0, fine_leaves = 132)`, far-plume ROI `(min_level = 1, fine_leaves = 0)`, relative gravity-signal error `goal_err = 5.014e-4` (`0.05%`), 2:1 balance verified.
    - `BlindGradientControl`: `477` leaves, relative gravity-signal error `blind_err = 4.009e-2` (`4.01%`, **`80.0x` worse** than goal-oriented at higher leaf count, and strictly worse error-per-leaf `goal_err * N_goal < blind_err * N_blind`).
    - `UniformGridControl`: `4096` leaves (`>= 3x` leaf count gate satisfied at `10.8x`).
- **GR3 (`gr3_hysteresis_prevents_refine_coarsen_chatter_and_respects_leaf_budget`, `6.167 s`):**
  - Across 5 amplitude oscillation steps inside the dead band: `hyst_flips = 0` (`0` chatter flips), vs `NoHysteresisControl` `no_hyst_flips = 5` (`>= 4` flips); hard budget cap verified (`capped_leaves = 106/110 <= 110`) with 2:1 balance intact; over-budget initial grid (`512` leaves -> `max_leaves = 100`) conservatively coarsens into budget (`mass_rel_err <= 1e-13`); impossible budget (`max_leaves = 4` with `max_level = 2`) rejected with `Err(FluidError::InvalidParams(_))`.
- **GR4 (`gr4_conservative_regrid_preserves_scalar_mass_and_reprojects_divergence_free`, `8.064 s`):**
  - Adaptive goal-oriented refine (`64 -> 449` leaves): `mass_err = 0.000e0` (`<= 1e-13`), post-regrid `MGPCG` divergence `div = 2.838e-14` (`<= 1e-11`); subsequent adaptive coarsening: `coarsen_mass_err = 0.000e0` (`<= 1e-13`), `div <= 1e-11`, 2:1 balance verified.
  - Interior solid-obstacle regrid (refine + coarsen): uniform fluid beside solid obstacle yields `local_delta_rho == 0.0`, solid volume preserved to `<= 1e-14` (mixed solid/fluid groups never merge), fluid `mass_rel_err <= 1e-13`, `MGPCG` `div <= 1e-11`.
  - Hydrostatic rest (linear $\theta(z)$, $\mathbf{u} = \mathbf{0}$) across regrid + 5 steps: `rest_u = 1.222e-14` m/s (`<= 1e-12`).
  - Paired failing control `NonConservativeRegridControl`: `bad_mass_err = 1.507e-1` (`> 1e-3`).
- **`validation_octree_goal_oriented_tower_refinement` (`cav_validate::case!` `fluid.octree_goal_oriented_tower_refinement`, `4.574 s`):**
  - Passed (`parity_err <= 1e-12`, `mass_rel_err <= 1e-13`, `max_div_after <= 1e-11`, near-tower vs blind/uniform control and error-per-leaf assertions passed).

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Workspace clippy:** `cargo clippy --workspace --all-targets --quiet -- -D warnings` — passed (exit `0`).
- **`cav-core` quick suite (`cargo nextest run -p cav-core -E 'not test(gpu_) and not test(slow_)'`):** `551 passed; 0 failed` (`39` skipped) in `81.569 s` (`+5` quick tests; `fluid::octree_refine::tests` `5/5` passed).
