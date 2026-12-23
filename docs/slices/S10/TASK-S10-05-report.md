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
