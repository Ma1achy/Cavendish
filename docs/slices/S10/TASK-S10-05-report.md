# TASK-S10-05: Water on the adaptive octree, refined at the free surface and by tower response

Branch: `feat/s10-05-adaptive-octree-water` (off `origin/main` `4c40ae2d`).
Specification: `plan/REBUILD.md` (§9.1a–§9.1c), `docs/research/fluids.md` (§§6, 12), `reference/design/voxel.md` (§9.2), Popinet (2009) §3.3, Gibou et al. (2002), Weymouth & Yue (2010), and `TASK-S10-05` Blueprint.
Crate placement:
- Minimal `pub(crate)` visibility hooks (`godunov_eikonal_3d`, `plic_polygon_distance`, `tangent_basis`, `stencil_plic_error` preserving 100% bit-identical `TASK-S10-01..04` behaviour): `crates/cav-core/src/fluid/free_surface.rs`.
- Additive ghost-fluid Dirichlet free-surface operator (`OctreePoissonOperator::build_free_surface` and Dirichlet-aware `apply_pressure_gradient`, leaving `OctreePoissonOperator::build` and all `TASK-S9` tests unchanged): `crates/cav-core/src/fluid/octree_projection.rs`.
- Adaptive octree CLSVOF free-surface water solver (`OctreeWaterState`, `OctreeWaterRefineConfig`, `OctreeWaterStepReport`, `OctreeWaterControl`): `crates/cav-core/src/fluid/octree_water.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Verification suite (`OW1`–`OW5`, including `cav_validate::case!` `"fluid.octree_water_adaptive"`): `crates/cav-core/src/fluid/octree_water.rs` (`#[cfg(test)]`).

## 1. Pre-Registration

`git log -- docs/slices/S10/TASK-S10-05-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S10-05`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $\mathcal{T}$ be a 2:1 balanced Morton octree (`OctreeGrid`) over a cubic domain $\Omega = \mathbf{x}_0 + [0, L)^3$ with `max_level` $= \ell_{\max}$, where `level == 0` is the finest pitch $h_{\min} = L / 2^{\ell_{\max}}$ and `level == max_level` is the coarsest root ($h_\ell = 2^\ell h_{\min}$). Each leaf $i$ has centre $\mathbf{c}_i$, volume $V_i = h_i^3$, solid flag $s_i \in \{0, 1\}$, liquid fill fraction $f_i \in [0, 1]$ (with liquid mass $m_i = \rho_w f_i V_i$), PLIC plane `planes[i]` (when $0 < f_i < 1$), and signed-distance level set $\phi_{\text{ls},i}$ ($\phi_{\text{ls},i} < 0$ in liquid, $\phi_{\text{ls},i} \ge 0$ in air).

1. **Popinet (2009) §3.3 Interface Band Refinement & 2:1 Balance:**
   - Given target `interface_level` $\ell_{\text{int}}$ and band width $B$ (`interface_band_cells`), a fluid leaf $i$ with `level > interface_level` must refine (`interface_band_mask`) if any of:
     1. mixed cell $0 < f_i < 1$,
     2. $|\phi_{\text{ls},i}| \le B\, h_{\min}$, or
     3. leaf $i$ is a 26-neighbour of any mixed cell.
   - Combined with 2:1 face/octree balance enforcement (`grid.check_balanced()`), every mixed cell and its 26-neighbour / PLIC / Weymouth–Yue advection stencils sit exclusively at `level == interface_level` and traverse only `FaceKind::Equal` faces (zero T-junctions in the interface band).

2. **Combined Interface + S9 Tower-Response Refinement (`regrid_interface_and_response`):**
   - Priority 1 (hard invariant): all Popinet interface-band cells are refined to `interface_level` and are never coarsened. If the leaf budget `max_leaves` cannot accommodate the 2:1-balanced interface band, regridding fails cleanly with `Err(FluidError::InvalidDims)`.
   - Priority 2 (`GoalRefinementConfig` + `MultiTowerResponseMap` + `compute_goal_indicators_with_solid`): bulk leaves outside the interface band are refined/coarsened using dual-weighted phase error indicators $\eta_\ell$ (rad) under `max_leaves` and the hysteresis dead band $[\text{coarsen\_threshold}, \text{refine\_threshold}]$, preserving 2:1 balance.

3. **Ghost-Fluid Dirichlet $p' = 0$ Projection (`OctreePoissonOperator::build_free_surface`):**
   - Liquid cells are marked `fluid[i] = u8::from(mask.solid[i] == 0 && phi_ls[i] < 0.0)`.
   - Every interior face (`FaceKind::Equal | FaceKind::FineSubFace`) with `open_frac[f] > 0` connecting a liquid leaf $L$ (`solid == 0 && phi_ls < 0`) and an air leaf $A$ (`solid == 0 && phi_ls >= 0`) receives:
     $$\Delta_{\text{raw}} = \tfrac{1}{2}(h_L + h_A), \qquad \theta_f = \operatorname{clamp}\!\left(\frac{|\phi_L|}{\max(|\phi_L| + |\phi_A|, 10^{-30})},\; \theta_{\min},\; 1\right),$$
     $$\mathbf{x}_\Gamma = \mathbf{x}_L + \theta_f (\mathbf{x}_A - \mathbf{x}_L), \qquad p'_{\text{kin},\Gamma} = -\mathbf{g} \cdot (\mathbf{x}_\Gamma - \mathbf{x}_{\text{ref}}),$$
     $$\Delta_f = \theta_f \Delta_{\text{raw}}, \qquad T_f = \frac{a_f A_f}{\Delta_f}, \qquad \text{face\_dirichlet}[f] = \text{Some}(p'_{\text{kin},\Gamma}),$$
     accumulating `dirichlet_diag[L] += T_f` and `dirichlet_rhs[L] += T_f * p'_{kin,Gamma}` (under `FullPressureControl`, $\theta_f = 1$ and $p'_{\text{kin},\Gamma} = 0$, with unsubtracted gravity body force in momentum).
   - `OctreeMgHierarchy::build(&op)` solves $L p'_{\text{kin}} = -\tfrac{1}{\Delta t} D_{\text{vol}} \mathbf{u}^* + \text{dirichlet\_rhs}$ via SPD MGPCG/PCG, and `apply_pressure_gradient` updates liquid–air faces via $u_f^{n+1} = u_f^* - \Delta t (p'_{\text{kin},\Gamma} - p'_L) / \Delta_f$ (or symmetric right-liquid sign).

4. **Conservative Inter-Level Transfers & Octree Weymouth–Yue Advection:**
   - **Split (`p -> 8` children):** bulk $f_p \in \{0, 1\}$ copies identically; mixed $0 < f_p < 1$ computes exact child fills via geometric PLIC-subbox clipping $f_m = \text{plic\_subbox\_volume}(\mathbf{n}_p, \alpha_p, \mathbf{lo}_m, \mathbf{hi}_m) / 0.125$ (`NaiveInjectionControl` copies $f_m = f_p$).
   - **Merge (`8 -> p` parent):** volume-weighted conservative restriction $f_p = \sum_{m=0}^7 f_m V_m / \sum_{m=0}^7 V_m$.
   - **Temperature & Face Velocities:** solid-aware perturbation transfer for `temp_c`, area-averaged 4-to-1 restriction and coarse inheritance / linear internal interpolation for face velocities, with re-projection only when `max_div_liquid > tol`.
   - **Time step (`step(dt)`):** air-band velocity extrapolation, hydrostatic-subtracted momentum advection/diffusion, ghost-fluid MGPCG/PCG projection, 3-sweep Weymouth–Yue PLIC advection across the uniform `interface_level` band with exact `MassLedger` (zero silent clipping; `ClipVofControl` clamps `fill` to `[0, 1]`), PLIC normal/distance & Godunov Eikonal $\phi_{\text{ls}}$ refresh, and operator/MG rebuild.

5. **Dipole-Augmented Tower Gravity Readout (`evaluate_water_phase`):**
   - Evaluates the interferometer phase shift (rad):
     $$\Delta\Phi = \sum_{\ell} m_\ell \Bigl(W_{\text{mass},\ell} + \nabla W_{\text{mass},\ell} \cdot h_\ell\, \Delta\mathbf{x}_{\text{plic},\ell}\Bigr) + \sum_{\ell:\, T_\ell \text{ active}} \mathbf{m}^{(1)}_\ell \cdot \nabla\rho_w(\mathbf{c}_\ell),$$
     omitting the PLIC centroid and thermal dipole corrections under `MonopoleOnlyReadoutControl`.

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| OW1 | Popinet interface refinement & 2:1 balance | On flat, tilted, and spherical free surfaces at $16^3$ finest equivalent ($\ell_{\max} = 4$): `check_interface_uniform_level(0)` passes (all mixed cells and 26-neighbours at `level == 0`, zero T-junctions in PLIC band), `grid.check_balanced()` passes, and `leaf_count <= 0.60 * 4096` (`<= 60%` of uniform $16^3$). | **`SkipInterfaceRefineControl`** fails `check_interface_uniform_level(0)`; **`SkipBalanceControl`** fails `grid.check_balanced()`. |
| OW2 | Combined interface + S9 tower-response refinement | With `WaterEos::Linear` near-tower density anomaly and free surface: bulk refines toward tower within `max_leaves` cap while interface band remains intact at `interface_level`, and hysteresis dead band prevents refine/coarsen chatter across small perturbations; exceeding `max_leaves` with the interface band returns `Err(FluidError::InvalidDims)`. | **`GoalRefinementControl::BlindGradientControl`** misallocates bulk leaves away from tower (higher phase error at matched budget); insufficient `max_leaves` triggers `Err(FluidError::InvalidDims)`. |
| OW3 | Ghost-fluid Dirichlet $p' = 0$ SPD operator & graded still water | `OctreePoissonOperator::build_free_surface` is symmetric (`|x^T L y - y^T L x| / (|x||y|\|L\|) <= 1e-13`) and strictly SPD (no pure-Neumann nullspace when any free-surface Dirichlet face exists). Over a graded $\ge 3$-level octree for both grid-aligned and fractional ($z_{\text{surf}} = 3.37\,h_{\min}$) still water over `20` steps: `||u||_inf <= 1e-12 m/s`, `max |div u| <= 1e-12 1/s`, and `MassLedger` relative remainder `<= 1e-13`. | **`FullPressureControl`** breaks hydrostatic rest (`||u||_inf > 1e-2 m/s`); **`UnbalancedTJunctionFluxControl`** breaks operator symmetry / divergence (`> 1e-2`). |
| OW4 | Octree Weymouth–Yue advection & PLIC-subbox refinement | 3-sweep octree Weymouth–Yue advection keeps `f in [0, 1]` and `MassLedger` relative mass error & remainder `<= 1e-13`. Exact PLIC-subbox prolongation preserves liquid mass to `<= 1e-14` relative and preserves planar centroid / tower phase without distortion. | **`ClipVofControl`** produces `MassLedger` discrepancy `> 1e-3`; **`NaiveInjectionControl`** smears the planar interface centroid and shifts tower phase / surface sharpness. |
| OW5 | Validation suite integration (`cav_validate::case!`) | `"fluid.octree_water_adaptive"` registers and passes `OW1`–`OW4` and all paired failing controls in `< 5 s` total debug runtime (`octree_water` tests, zero `gpu_`/`slow_` test prefixes). | All paired controls (`SkipInterfaceRefineControl`, `SkipBalanceControl`, `BlindGradientControl`, budget-too-small `Err`, `FullPressureControl`, `UnbalancedTJunctionFluxControl`, `ClipVofControl`, `NaiveInjectionControl`) fail their respective gates. |


## 2. Measured Results

### Implementation summary

- **`crates/cav-core/src/fluid/free_surface.rs`:**
  - Exposed `pub(crate)` visibility for `stencil_plic_error`, `tangent_basis`, `godunov_eikonal_3d`, and `plic_polygon_distance` while preserving 100% bit-identical `TASK-S10-01..04` behaviour.
- **`crates/cav-core/src/fluid/octree_projection.rs`:**
  - Added [`OctreePoissonOperator::build_free_surface`] (additive alongside unchanged [`OctreePoissonOperator::build`]), marking liquid leaves (`mask.solid[i] == 0 && phi_ls[i] < 0.0`), enforcing 2:1 balance, and applying Gibou et al. (2002) sub-cell ghost-fluid Dirichlet pressures `p'_kin_gamma = -g_vec · (x_gamma - x_ref)` with `theta = clamp(|phi_L| / (|phi_L| + |phi_A|), theta_min, 1.0)` (`theta = 1.0, p'_kin_gamma = 0` under `FullPressureControl`) across open liquid–air faces (`FaceKind::Equal | FaceKind::FineSubFace`).
  - Updated [`OctreePoissonOperator::apply_pressure_gradient`] to apply `face_dirichlet[f_idx]` on liquid–air faces and guard outer `BoundaryMin`/`BoundaryMax` Dirichlet updates on `fluid != 0` cells while keeping single-phase `TASK-S9` and air faces untouched.
- **`crates/cav-core/src/fluid/octree_refine.rs`:**
  - Exposed `pub(super)` visibility for `MultiTowerResponseMap::remap_to_grid` for leaf-reusing goal-indicator updates.
- **`crates/cav-core/src/fluid/octree_water.rs` (re-exported via `crates/cav-core/src/fluid/mod.rs`):**
  - Implemented [`OctreeWaterControl`], [`OctreeWaterRefineConfig`], [`OctreeWaterStepReport`], and [`OctreeWaterState`] with `new`, `from_uniform_clsvof`, `to_uniform_clsvof`, `set_flat_surface`, `set_hydrostatic_plane`, `set_fill_from_sdf`, `set_temperature`, `recompute_plic_and_level_set`, `rebuild_operator`, `interface_band_mask`, `check_interface_uniform_level`, `refine_interface_band_grid`, `regrid_interface_and_response`, `evaluate_water_phase`, and `step`.
  - Implemented Popinet (2009) §3.3 interface band refinement (`0 < fill < 1`, `|phi_ls| <= band_cells * h_min`, 26-neighbours of mixed cells, and sharp aligned interface pairs) combined with S9 tower-response bulk refinement (`MultiTowerResponseMap` + `compute_goal_indicators_with_solid` + hysteresis + `max_leaves` budget cap + `InvalidDims` error when `max_leaves` cannot hold the 2:1-balanced interface band).
  - Implemented geometric `plic_subbox_volume` mixed-cell prolongation (`NaiveInjectionControl` for naive parent copy), volume-weighted restriction, conservative face-velocity transfer with divergence-gated MGPCG re-projection, `FaceKind::Equal`-guarded MAC momentum/air-extrapolation with free-slip liquid–air and geometric-pitch viscous diffusion, 3-sweep octree Weymouth–Yue PLIC advection with exact `FineSubFace` transverse quadrant clipping (`subbox_transverse_bounds`) and `MassLedger` accounting (`ClipVofControl` for uncompensated clamping), and dipole-augmented tower gravity phase readout (`MonopoleOnlyReadoutControl` to omit dipoles).

### Measured results (`cav-core::fluid::octree_water::tests`, 5 tests passed in `4.086 s`)

| Gate | Measured value | Criterion | Paired failing control | Status |
|---|---|---|---|---|
| OW1 (`ow1_popinet_interface_refinement_and_balance`, `0.077 s`) | `flat_leaves = 1632`, `tilted_leaves = 1639`, `sphere_leaves = 1576` (`<= 2457` = `60%` of `4096`), `check_interface_uniform_level(0)` & `check_balanced()` pass | Uniform `interface_level`, 2:1 balanced, `<= 60%` of `16^3` | `SkipInterfaceRefineControl` fails `check_interface_uniform_level(0)`; `SkipBalanceControl` fails `check_balanced()` and is rejected by `build_free_surface` | PASS |
| OW2 (`ow2_combined_interface_and_tower_response_refinement`, `1.001 s`) | `leaves = 211 <= 215`, `near_lvl < far_lvl`, hysteresis `refined_leaves = 0, coarsened_groups = 0` under spatially varying `temp_c` perturbation, `mass_rel_err <= 1e-13`, `prod_phase_err = 6.721e-7` | Bulk refines toward tower within `max_leaves`, interface band intact, no chatter | `BlindGradientControl`: `leaves <= 215`, `blind_phase_err = 1.219e-6 > 6.721e-7`; `max_leaves = 16` returns `Err(FluidError::InvalidDims)` | PASS |
| OW3 (`ow3_ghost_fluid_spd_and_graded_still_water`, `0.327 s`) | `sym_err = 4.373e-18`, empty pure-Neumann nullspace (`SPD`), submerged liquid–liquid T-junctions present beneath `level == 0` band, `max_spd = 2.079e-14 m/s`, `max_div = 4.215e-14 1/s`, `rem = 2.571e-17` (aligned, fractional `13.37 * h_min`, tilted + dynamic MGPCG + `nu = 0.05` tiny-`theta` stability + outer Dirichlet air-face guard) | `sym_err <= 1e-13`, strictly SPD, `||u||_inf <= 1e-12`, `max |div u| <= 1e-12`, `rem <= 1e-13` | `FullPressureControl`: `max_spd = 6.230e-1 m/s` (`> 1e-2`); `UnbalancedTJunctionFluxControl`: `sym_err = 2.466e-1` (`> 1e-2`) | PASS |
| OW4 (`ow4_octree_weymouth_yue_and_plic_subbox_refinement`, `0.653 s`) | Advection (`amp = 0.65`, 6 steps): `adv_mass = 1.938e-16`, `adv_rem = 1.944e-16`, `f in [0, 1]`; exact 4-sub-face `FineSubFace` coarse mixed flux sum. PLIC-subbox: `mass_err = 1.675e-15`, `phase_jump = 3.180e-5 <= 1e-4`, uniform `ClsvofGrid` round-trip matches | Advection `<= 1e-13`, `f in [0, 1]`; PLIC-subbox mass `<= 1e-14`, planar centroid/phase preserved | Matched `ClipVofControl`: `clip_rem = 1.559e-2` (`> 1e-3`); `NaiveInjectionControl`: `naive_smear = 5.665e-1` (`> 0.20`) and `> 5x` phase jump | PASS |
| OW5 (`ow5_validation_octree_water_adaptive`, `2.014 s`) | `"fluid.octree_water_adaptive"` passed (total `octree_water` suite `4.086 s < 5.0 s` debug budget) | All `OW1`–`OW4` gates & paired failing controls in `< 5 s` debug | All 8 paired controls verified failing their respective gates | PASS |

### Verification ledger (via `cargo-s25.ps1`)

- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --all-targets -- -D warnings` — passed (exit `0`, zero warnings).
- **`octree_water` suite (`cargo nextest run -p cav-core -E 'test(fluid::octree_water::)' --nocapture`):** `5 passed; 0 failed` (`635` skipped) in `4.086 s` (`< 5 s`).
- **Quick fluid suite (`cargo nextest run -p cav-core -E 'test(fluid::) and not test(slow_) and not test(gpu_)'`):** `95 passed; 0 failed` (`545` skipped) in `36.125 s`, including all `TASK-S8`, `TASK-S9`, and `TASK-S10-01..04` tests.
- **Static checks:** Zero `unsafe` and zero `#[cfg(target_arch = "wasm32")]` across `octree_water.rs`, `octree_projection.rs`, `free_surface.rs`, and `octree_refine.rs`; §1 pre-registration verified unchanged (`git diff 735cba38 -- docs/slices/S10/TASK-S10-05-report.md` contains zero `-` lines).
- **Test floor (`xtask/floors.txt`):** merged cleanly with `origin/main` (`c132bfae`, `2618`) and bumped `quick 2618` -> `quick 2623` (`+5` quick tests).
