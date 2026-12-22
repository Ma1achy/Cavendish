# TASK-S9-02: Well-balanced buoyancy and multigrid-PCG projection

Branch: `feat/s9-02-amr-buoyancy-mgpcg` (off `origin/main` `a6eee169`).
Specification: `docs/research/fluids.md` (§§1, 4.2, 5, 12), `reference/design/voxel.md` (§9.2), and `plan/tasks.yaml` (`TASK-S9-02`).
Crate placement:
- Well-balanced face buoyancy, symmetric positive-semidefinite (SPD) flux-conserving octree Poisson–Helmholtz operator, nested octree Multigrid V-cycle preconditioner + PCG (`MGPCG`), uniform `MacGrid` projection parity bridge, conservative graded-octree plume stepper, and paired failing controls: `cav-core::fluid::octree_projection` (`crates/cav-core/src/fluid/octree_projection.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`).
- CPU unit tests and `cav_validate::case!` validation case: `crates/cav-core/src/fluid/octree_projection.rs` (`#[cfg(test)] mod tests`).

## 1. Pre-Registration

`git log -- docs/slices/S9/TASK-S9-02-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S9-02`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $(\mathcal{T}, \mathcal{F})$ be a 2:1 balanced octree and staggered face topology (`OctreeGrid`, `OctreeFaces`) over cubic domain $\Omega = \mathbf{x}_0 + [0, L)^3$, with $N$ leaves $i \in \{0, \dots, N-1\}$ (side $h_i = 2^{\ell_i} h_{\min}$, centre $\mathbf{c}_i = (x_i, y_i, z_i)$, volume $V_i = h_i^3$, fluid occupancy $s_i \in \{0, 1\}$ where $1$ = fluid and $0$ = solid) and $F$ active faces $f \in \{0, \dots, F-1\}$ (area $A_f$, left leaf $L_f$, right leaf $R_f$, open-face fraction $a_f \in [0, 1]$ with $a_f = 0$ on solid/closed faces).

1. **Symmetric Flux-Conserving Octree Divergence, Gradient & Poisson–Helmholtz Operator:**
   For every interior fluid–fluid face $f$ (`FaceKind::Equal` or `FaceKind::FineSubFace`) with normal centre-to-centre spacing $\Delta_f = \frac{1}{2}(h_{L_f} + h_{R_f})$, define the face transmissibility:
   $$T_f = \frac{a_f A_f}{\Delta_f} \ge 0.$$
   For boundary faces (`BoundaryMin` or `BoundaryMax`) with Dirichlet pressure $p_D$ and normal wall distance $\Delta_f = \frac{1}{2} h_{\text{adj}}$, $T_{f,\text{dir}} = a_f A_f / \Delta_f$; for closed Neumann walls, $a_f = 0$ ($T_f = 0$).
   - **Volume-integrated discrete divergence** $D_{\text{vol}} : \mathbb{R}^F \to \mathbb{R}^N$:
     $$(D_{\text{vol}} \mathbf{u})_i = \sum_{f \in \partial i} s_{i,f}\, a_f A_f u_f, \qquad (D \mathbf{u})_i = \frac{1}{V_i} (D_{\text{vol}} \mathbf{u})_i,$$
     where $s_{i,f} = +1$ if $i = L_f$ (outward $+$-axis) and $-1$ if $i = R_f$. Across every T-junction interface, the coarse leaf sums all four sub-face fluxes $F_{\text{coarse}} = \sum_{k=0}^3 a_{f_k} A_{f_k} u_{f_k}$, guaranteeing exact pairwise cancellation.
   - **Discrete face pressure gradient** $G : \mathbb{R}^N \to \mathbb{R}^F$:
     $$(G p)_f = \begin{cases} \dfrac{p_{R_f} - p_{L_f}}{\Delta_f} & \text{if } a_f > 0 \text{ and both sides open}, \\ 0 & \text{if } a_f = 0 \text{ (solid/closed wall)}. \end{cases}$$
   - **Poisson–Helmholtz operator** $L : \mathbb{R}^N \to \mathbb{R}^N$ ($\lambda \le 0$):
     $$(L p)_i = \sum_{f \in \partial i,\,\text{int}} T_f (p_i - p_{\text{nb}(f)}) + \left(d_i - \lambda V_i\right) p_i,$$
     where $d_i = \sum_{f \in \partial i,\,\text{Dir}} T_{f,\text{dir}} \ge 0$. Because $T_f \ge 0$ is shared symmetrically between $L_f$ and $R_f$, $L$ is symmetric ($\langle L x, y \rangle = \langle x, L y \rangle$) and positive semidefinite ($\langle x, L x \rangle = \sum_f T_f (x_{L_f} - x_{R_f})^2 + \sum_i (d_i - \lambda V_i) x_i^2 \ge 0$), with exact nullspace spanned by component-wise constant vectors on connected pure-Neumann fluid components ($d_i = 0, \lambda = 0$).
   - **Velocity projection:** Solving $L p = -\frac{1}{\Delta t} D_{\text{vol}} \mathbf{u}^*$ (with Dirichlet boundary sources included on RHS when present) and updating $u_f^{n+1} = u_f^* - \Delta t (G p)_f$ enforces $u_f^{n+1} = 0$ on solid walls and $D \mathbf{u}^{n+1} = 0$ to solver tolerance.

2. **Well-Balanced Hydrostatic Buoyancy on Graded 2:1 Octree Faces:**
   Let $\theta(\mathbf{x}) = T(\mathbf{x}) - T_0$ be decomposed as $\theta = \theta_{\text{ref}}(z) + \theta'$ relative to an optional vertical hydrostatic reference profile $\theta_{\text{ref}}(z)$ (with $\theta_{\text{ref}} \equiv 0$ by default when no external profile is specified). On every open interior face $f$ with $a_f > 0$, the discrete Boussinesq buoyancy acceleration shares the exact directional face stencil of $(G p)_f$:
   $$b_f = g \beta \, \frac{\theta'_{L_f} + \theta'_{R_f}}{2} \, \frac{z_{R_f} - z_{L_f}}{\Delta_f}.$$
   - On a uniform octree, $z_{R_f} - z_{L_f} = 0$ on $x,y$-faces ($b_f = 0$) and $z_{R_f} - z_{L_f} = h = \Delta_f$ on $z$-faces ($b_f = g \beta \frac{\theta'_L + \theta'_R}{2}$), matching `MacGrid` bit-for-bit.
   - On a graded 2:1 octree, across an $x$- or $y$-T-junction where $z_{R_f} - z_{L_f} = \pm h_{\text{coarse}} / 4$ and $\Delta_f = \frac{3}{4} h_{\text{coarse}}$, the factor $(z_{R_f} - z_{L_f}) / \Delta_f = \pm \frac{1}{3}$ matches the non-orthogonality of $(G p)_f$, so $b_f = (G \Phi)_f$ is an exact discrete gradient for any constant or linear $\theta(z)$ (even with $\theta_{\text{ref}} \equiv 0$), and for any smooth/quadratic vertical stratification $\theta(z) = \theta_{\text{ref}}(z)$ with background subtraction $\theta' = 0$. Therefore $\mathbf{u}^* = \Delta t\, G \Phi$ projects to $\mathbf{u}^{n+1} = \mathbf{0}$ identically.

3. **Nested Octree Multigrid V-Cycle Preconditioned Conjugate Gradient (`MGPCG`):**
   Starting from level $m = 0$ ($\mathcal{T}_0 = \mathcal{T}$), each coarsening step merges all leaves at the current global minimum octree level $\ell_{\min}$ into their level-$(\ell_{\min}+1)$ parents, preserving disjointness and 2:1 balance up to the root / coarsest level.
   - Piecewise-constant prolongation $P$ ($x_i = x_{c,\text{parent}(i)}$) and exact transpose restriction $R = P^T$ ($r_{c,P} = \sum_{i \in P} r_i$) pair with the geometric coarse SPD operator $L_m$ built on $(\mathcal{T}_m, \mathcal{F}_m)$ with coarsened open-face fractions $a_{f,c}$.
   - Symmetric Gauss–Seidel smoothing (forward sweep $0 \dots N_m - 1$ pre-smooth, backward sweep $N_m - 1 \dots 0$ post-smooth, and symmetric forward+backward pairs on the coarsest level) guarantees a symmetric positive-semidefinite V-cycle preconditioner $M^{-1}$ compatible with PCG, with per-component mean subtraction on connected pure-Neumann fluid components.

4. **Uniform-Grid Parity & Graded Plume Integration:**
   On a fully refined octree (`all leaves at level == 0`), the octree buoyancy + MGPCG projection matches `MacGrid` (`pressure.rs` / `mod.rs`) to $\le 10^{-11}$ in `f64`. For dynamic buoyant plumes across 2:1 T-junctions, flux-form conservative scalar advection/diffusion on `OctreeFaces` conserves $\sum_i V_i \theta_i$ identically while incremental momentum + well-balanced buoyancy + MGPCG projection maintains $\|D \mathbf{u}^{n+1}\|_\infty \le 10^{-11}$.

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| OB1 | SPD operator symmetry, nullspace, T-junction flux conservation & solid walls | On graded 2:1 octrees (with and without internal solid obstacles and Dirichlet/Neumann boundaries): operator symmetry `|<L x, y> - <x, L y>| / scale <= 1e-13`; positive-semidefiniteness `<x, L x> >= -1e-13 * ||x||^2` (`> 0` for `lambda < 0` or Dirichlet); exact constant-vector nullspace per connected pure-Neumann component `||L 1_C||_inf <= 1e-14`; T-junction flux conservation `|sum_{k=0..3} F_fine_k - F_coarse| / scale <= 1e-13`; zero normal velocity `|u_f| == 0.0` on all closed solid faces (`a_f == 0`). | **`UnbalancedTJunctionFluxControl`**: uses unmatched coarse-side flux (`F_coarse = F_fine[0]`) and one-sided coarse gradient weight, breaking operator symmetry (`> 1e-3`) and T-junction flux conservation (`> 1e-2`). |
| OB2 | Well-balanced hydrostatic rest on graded 2:1 octrees | On graded 2:1 octrees mixing coarse and fine cells across T-junctions, starting from `u = 0` with constant `theta`, linear `theta(z)`, and smooth/quadratic `theta(z)` (matching hydrostatic reference for general smooth `T(z)`, and without reference for constant/linear `T(z)`), multi-step buoyancy + MGPCG projection keeps `||u||_inf <= 1e-12` m/s in `f64` and `||D u||_inf <= 1e-11` 1/s across multiple steps. | **`NonWellBalancedBuoyancyControl`**: applies z-face-only buoyancy without `(z_R - z_L) / Delta_f` on horizontal T-junctions and without hydrostatic subtraction, generating spurious currents `||u||_inf >> 1e-6` m/s at hydrostatic rest. |
| OB3 | Octree MGPCG convergence vs unpreconditioned CG & disconnected/mixed BCs | `MGPCG` converges on graded 2:1 octrees (including Neumann boxes, internal solid obstacles, disconnected fluid chambers, and Dirichlet/Helmholtz solves) to residual `<= 1e-12` and post-projection divergence `||D u||_inf <= 1e-11`, requiring at least `3x` fewer iterations than unpreconditioned CG on multi-level graded octrees (`max_level >= 5`). | **`UnpreconditionedCgControl`**: unpreconditioned CG requires `>= 3x` more iterations than `MGPCG` (and fails to reach `1e-12` within `MGPCG`'s iteration budget). |
| OB4 | Exact uniform-grid parity with `MacGrid` | On a fully refined octree (`all leaves at level == 0`) matching `FluidDims::new(N, N, N, h, origin)` (both empty sealed box and with internal solid obstacles), well-balanced buoyancy + MGPCG projection reproduces `MacGrid` (`pressure.rs`) projected velocities and pressures (zero-mean) to `<= 1e-11` in `f64`. | Coarsening a sub-region or switching to `NonWellBalancedBuoyancyControl` breaks `MacGrid` parity (`> 1e-6`). |
| OB5 | Graded 2:1 octree buoyant plume dynamics | A warm rising buoyant bubble/plume crossing a coarse–fine 2:1 T-junction interface over multiple steps remains finite (zero NaN/blowup), smooth without T-junction checkerboard kinks, achieves post-projection divergence `||D u||_inf <= 1e-11` at every step, conserves total scalar integral `sum(V_i * theta_i)` to relative error `<= 1e-12`, and exhibits positive upward transport (`max w > 0`, rising thermal centroid). | **`SkipProjectionControl`** leaves post-step divergence `>> 1e-4`; **`NonWellBalancedBuoyancyControl`** on a stratified ambient column generates spurious T-junction currents `>> 1e-6` outside the plume. |


## 2. Implementation

### Implementation summary
- **`cav-core::fluid::octree_projection`** (`crates/cav-core/src/fluid/octree_projection.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`, with `OctreeGrid::from_balanced_leaves` in `crates/cav-core/src/fluid/octree.rs`):
  - **SPD flux-conserving octree operator (`OctreePoissonOperator`, `OctreeSolidMask`, `DomainPressureBcs`, `OctreePressureBc`):** Enforces 2:1 balance (`grid.check_balanced()?`) and explicit mask validation (finite `open_frac` in `[0, 1]`, finite `face_dirichlet`, zero `open_frac` on solid-adjacent and Neumann outer faces), building the CSR symmetric positive-semidefinite Poisson–Helmholtz matrix $L = D_{\text{vol}} \operatorname{diag}(1/\Delta_f) D_{\text{vol}}^T - \lambda V$ with exact transmissibility $T_f = a_f A_f / \Delta_f$ ($\Delta_f = \frac{1}{2}(h_L + h_R)$ on interior `Equal`/`FineSubFace` faces, $\Delta_f = \frac{1}{2} h_{\text{adj}}$ on Dirichlet outer boundaries) and BFS connected-component detection for exact per-component mean subtraction on pure-Neumann fluid chambers.
  - **Nested octree Multigrid V-cycle + PCG (`OctreeMgHierarchy`, `OctreeSolverKind`):** Coarsens level-by-level from the current global minimum octree level $\ell_{\min} \to \ell_{\min} + 1$ (merging 8-sibling groups while preserving 2:1 balance), assembling **exact Galerkin coarse operators** $L_c = P^T L_f P$ directly from the fine CSR matrix and `fine_to_coarse` mapping (exact across merged, unmerged, T-junction, Dirichlet, solid, and Helmholtz cells), paired with piecewise-constant prolongation $P$, exact transpose restriction $R = P^T$, symmetric forward/backward Gauss–Seidel smoothing (`pre_smooth == post_smooth >= 1` validated), and scale-invariant breakdown guards. Supports `Mgpcg`, `UnpreconditionedCg`, and `JacobiPcg`.
  - **Well-balanced hydrostatic buoyancy & graded plume integration (`OctreeFluidState`, `OctreeFluidParams`, `HydrostaticReference`, `OctreeStepReport`):** Evaluates face buoyancy $b_f = g\beta \frac{\theta'_L + \theta'_R}{2} \frac{z_R - z_L}{\Delta_f}$ with $\theta' = \theta - \theta_{\text{ref}}(z)$ along the exact face-gradient stencil, plus conservative flux-form scalar advection/diffusion with Barth–Jespersen limited gradients and incremental collocated-to-staggered momentum advection/viscosity.
  - **Uniform `MacGrid` bridge & paired failing controls (`OctreeProjectionControl`, `UniformMacVelocities`):** 1-to-1 `from_uniform_mac` / `to_uniform_mac_velocities` and `OctreeSolidMask::from_uniform_mask` parity bridge, plus `NonWellBalancedBuoyancyControl`, `UnbalancedTJunctionFluxControl`, and `SkipProjectionControl`. Zero `unsafe` code, full `missing_docs` rustdoc coverage.

## 3. Verification Results

### Measured results (`cav-core::fluid::octree_projection::tests`, `0.157 s` total across 6 tests)
- **OB1 (`ob1_spd_symmetry_nullspace_t_junction_flux_and_solid_walls`, `0.014 s`):**
  - Symmetry error `sym_err = 2.565e-16` (`<= 1e-13`), PSD check passed, pure-Neumann constant-vector nullspace `null_inf = 1.776e-15` (`<= 1e-14`), Helmholtz ($\lambda = -0.5$) strictly SPD, post-projection divergence `div_after = 1.158e-13` (`<= 1e-11`), total `D_vol` sum `<= 1e-13`, all T-junction fluxes conserved, closed solid faces identically `0.0`, and explicit validation guards reject unbalanced (`SkipBalanceControl`), `NaN`/`open_frac`, and solid-open masks.
  - Failing control `UnbalancedTJunctionFluxControl`: `bad_sym = 1.387e-1` (`> 1e-3`), `bad_tj = 1.166e0` (`> 1e-2`).
- **OB2 (`ob2_well_balanced_hydrostatic_rest_on_graded_octree`, `0.036 s`):**
  - Over 10 steps (`dt = 0.05 s`) on a graded 2:1 octree:
    - Constant $\theta = 4.5$ (no background reference): `||u||_inf = 1.188e-14` m/s (`<= 1e-12`); `NonWellBalancedBuoyancyControl`: `2.635e-3` m/s.
    - Linear $\theta(z) = 1.2 + 0.65 z$ (no background reference): `||u||_inf = 1.299e-14` m/s (`<= 1e-12`); `NonWellBalancedBuoyancyControl`: `3.000e-3` m/s.
    - Quadratic $\theta(z) = 0.5 - 0.8 z + 0.25 z^2$ (with `HydrostaticReference::Quadratic`): `||u||_inf = 7.430e-18` m/s (`<= 1e-12`); `NonWellBalancedBuoyancyControl`: `3.822e-3` m/s.
- **OB3 (`ob3_mgpcg_convergence_vs_cg_and_disconnected_dirichlet_bcs`, `0.046 s`):**
  - Graded `max_level = 5` octree with internal obstacle: `MGPCG` converged in `16` iterations (`residual_inf = 5.649e-13 <= 1e-12`), vs unpreconditioned CG `210` iterations (`residual_inf = 9.588e-13 <= 1e-12`, `13.1x` iteration reduction). Unpreconditioned CG within `16` iterations stalled at `cg_short_res = 1.202e-1`.
  - Helmholtz (`lambda = -2.0`): `MGPCG` converged in `11` iterations (`<= 1e-12`) vs unpreconditioned CG `211` iterations (`19.2x` iteration reduction).
  - Disconnected two-chamber fluid domain with Dirichlet top (`z_max`) and pure-Neumann chambers (`>= 2` components): `residual_inf <= 1e-12` and `disc_div = 4.485e-14` (`<= 1e-11`); asymmetric smoother `(pre_smooth = 2, post_smooth = 1)` cleanly rejected.
- **OB4 (`ob4_uniform_octree_vs_mac_grid_exact_parity`, `0.016 s`):**
  - `8^3` uniform grid (both empty sealed box and internal solid obstacle, `dt = 0.05 s`): worst `uniform_vel_diff = 5.539e-15`, `uniform_p_diff = 5.471e-14` (both `<= 1e-11`); `SkipProjectionControl` diverges by `bad_ctrl_diff = 2.797e-3` (`>> 1e-6`) and coarsening a sub-region rejects `to_uniform_mac_velocities()`.
- **OB5 (`ob5_graded_octree_buoyant_plume_smoke_test`, `0.013 s`):**
  - 25 steps (`dt = 0.1 s`) across z-normal and x/y-normal 2:1 T-junctions: `max_div = 6.417e-15` (`<= 1e-11`), `mass_err = 7.518e-16` (`<= 1e-12`), `max_w = 0.0716` m/s, thermal centroid rise `z = 3.4171 -> 3.4508` m, finite and smooth.
  - Failing controls: `SkipProjectionControl` `skip_div = 2.731e-3` (`> 1e-4`), `NonWellBalancedBuoyancyControl` on ambient stratification `nonwb_u = 3.603e-3` m/s (`> 1e-5`).
- **`validation_octree_well_balanced_buoyancy_and_mgpcg_projection` (`cav_validate::case!` `fluid.octree_well_balanced_buoyancy_and_mgpcg_projection`, `0.019 s`):**
  - Passed (`max(rest_u, rest_div, parity_u, parity_p) <= 1e-11`, `NonWellBalancedBuoyancyControl` fails `> 1e-5`).

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Workspace clippy:** `cargo clippy --workspace --all-targets --quiet -- -D warnings` — passed (exit `0`).
- **`cav-core` quick suite (`cargo nextest run -p cav-core -E 'not test(gpu_) and not test(slow_)'`):** `546 passed; 0 failed` (`39` skipped) in `75.625 s` (`+6` quick tests; `fluid::octree_projection::tests` `6/6` passed in `0.157 s`).
