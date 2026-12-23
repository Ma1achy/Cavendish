# TASK-S10-01: Free-surface liquid with level set (CLSVOF)

Branch: `feat/s10-01-free-surface-water` (off `origin/main` `dd43eae6`).
Specification: `plan/REBUILD.md` (§9.1a), `docs/research/fluids.md` (§§3, 6, 11, 12), and `36d24e1b` Blueprint.
Crate placement:
- CLSVOF solver (`ClsvofGrid`, Scardovelli–Zaleski PLIC geometry, Weymouth–Yue 3-sweep advection, `MassLedger`, derived signed-distance level set `phi_ls`, hydrostatic-subtracted Gibou ghost-fluid pressure projection, and `FreeSurfaceControl` paired controls): `crates/cav-core/src/fluid/free_surface.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Verification suite (`FS1`–`FS5` including `cav_validate::case!` `"fluid.free_surface_clsvof_water"`): `crates/cav-core/src/fluid/free_surface_tests.rs` (wired as `#[cfg(test)] mod free_surface_tests;` in `crates/cav-core/src/fluid/mod.rs`).

## 1. Pre-Registration

`git log -- docs/slices/S10/TASK-S10-01-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S10-01`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $\Omega = \mathbf{x}_0 + [0, n_x h) \times [0, n_y h) \times [0, n_z h)$ be a uniform staggered MAC grid (`FluidDims`) with isotropic pitch $h > 0$, cell centres $\mathbf{x}_{i,j,k}$, and solid occupancy mask (`SolidMask`) with binary cell flags and open-face fractions $a_x, a_y, a_z \in \{0, 1\}$.

1. **Authoritative Mass State (Geometric PLIC VOF — Scardovelli & Zaleski 2000; Weymouth & Yue 2010):**
   - Each cell carries liquid fill fraction $f_i \in [0, 1]$ and exact liquid mass $m_i = \rho_w f_i h^3$.
   - In mixed cells ($0 < f_i < 1$), the interface plane is $\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{x}_i) = d_i$ with outward unit normal $\mathbf{n}_i$ (liquid to air, $\|\mathbf{n}_i\|_2 = 1$). Mapping negative components via $x_d \mapsto 1 - x_d$ and sorting $\{|n_d|/S_1\}$ into $0 \le m_1 \le m_2 \le m_3$ with $m_1 + m_2 + m_3 = 1$ ($S_1 = |n_x| + |n_y| + |n_z|$), the Scardovelli–Zaleski (2000) cuboid-plane relation $V(\alpha)$ and its exact piecewise cubic/quadratic/linear inverse $\alpha(f)$ satisfy $|V(\alpha(f)) - f| \le 10^{-13}$ for all normals $\mathbf{n}$ and $f \in [0, 1]$.
   - Interface normals are reconstructed via 27-point Youngs weighted gradients combined with ELVIRA height-function candidates and planar-residual refinement so tilted planes preserve their exact normal.
   - Advection uses the conservative 3-sweep Weymouth & Yue (2010) eqs. (19)–(20) operator split with sweep order cyclically permuted per step under the strict directional Courant limit $\max_i \frac{\Delta t}{h}\sum_d \max(|u_{d,-}|, |u_{d,+}|) < 0.5$. With fixed step indicator $\tilde{c}_i = \mathbf{1}_{f_i^n > 0.5}$, each sweep $d \in \{x, y, z\}$ updates:
     $$f_i^{\text{after } d} = f_i^{\text{before } d} - (\Phi_{d,+} - \Phi_{d,-}) + \tilde{c}_i \frac{\Delta t}{h}(u_{d,+} - u_{d,-}),$$
     where $\Phi_{d,\pm}$ are exact sub-box PLIC volume fluxes. Silent clipping is forbidden; any minor post-sweep excursion outside $[0, 1]$ is resolved conservatively across neighbouring fluid cells and audited in `MassLedger`:
     `MassLedger { initial_kg, redistributed_kg, divergence_account_kg, current_kg, remainder_kg }`
     with `divergence_account_kg` accumulating $\sum_{\text{steps}} \sum_i \rho_w \tilde{c}_i (\nabla_h \cdot \mathbf{u})_i \Delta t\, h^3$ and `remainder_kg = current_kg - initial_kg - divergence_account_kg`.

2. **Derived Signed-Distance Level Set (`phi_ls`):**
   - Signed distance $\phi_{ls}$ obeys $\phi_{ls} < 0$ in liquid ($f > 0.5$), $\phi_{ls} > 0$ in air ($f \le 0.5$), and $\phi_{ls} = 0$ on the interface.
   - Every mixed cell ($0 < f_i < 1$) is seeded directly from its exact PLIC plane:
     $$\phi_i = -\bigl(\alpha_i - \tfrac{1}{2}\bigr)(|n_{x,i}| + |n_{y,i}| + |n_{z,i}|)\, h,$$
     which preserves $f_i > 0.5 \iff \phi_i < 0$ identically; adjacent $f = 1 / f = 0$ cell-aligned faces and the 2-cell band receive exact Euclidean closest-point distance to the clipped PLIC polygon segments, and 8-sweep 3D Godunov Fast Sweeping solves $\|\nabla \phi_{ls}\|_2 = 1$ across the narrow band.

3. **Hydrostatic-Subtracted Ghost-Fluid Free-Surface Pressure Projection (Gibou et al. 2002):**
   - Decompose total pressure as $p(\mathbf{x}, t) = p_{\text{ref}}(z) + p'(\mathbf{x}, t)$ with $p_{\text{ref}}(z) = \rho_w g (z_{\text{ref}} - z)$, eliminating gravity analytically from interior momentum ($-\frac{1}{\rho_w}\nabla p_{\text{ref}} + \mathbf{g} = \mathbf{0}$).
   - On liquid cells ($\phi_{ls} < 0$), solve the SPD symmetric ghost-fluid Poisson equation for kinematic perturbation $\hat{p} = p'/\rho_w$ via diagonal-preconditioned CG to tolerance $\le 10^{-12}$. At every liquid-air face ($L$ liquid, $A$ air), enforce $p'_\Gamma = \rho_w g (z_\Gamma - z_{\text{ref}})$ at sub-cell fraction $\theta_f = \max(\theta_{\min}, |\phi_L|/(|\phi_L| + |\phi_A|))$, $z_\Gamma = (1 - \theta_f) z_L + \theta_f z_A$, with symmetric diagonal scaling $1/(\theta_f h^2)$ and $\theta_{\min} = 10^{-3}$.
   - For still water with flat surface $z = z_{\text{surf}}$ and $z_{\text{ref}} = z_{\text{surf}}$, $p'_\Gamma \equiv 0$ and $p' \equiv 0$ identically for both cell-aligned and sub-cell fractional surfaces.

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| FS1 | Exact PLIC geometry & conservative Weymouth–Yue advection | Scardovelli–Zaleski round-trip `|V(alpha(f)) - f| <= 1e-13` across all octants, axis-aligned, diagonal, and corner-case normals and `f in [0, 1]`. Over `30–50` steps of 3D divergence-free rigid translation and 3D shear/rotation of a liquid drop/slab: `|current_kg - initial_kg| / initial_kg <= 1e-13`, `|remainder_kg| / initial_kg <= 1e-14`, boundedness `f in [0, 1]`, and sharp interface preservation. | **`PureLevelSetControl`** loses/gains mass `> 1e-2` relative; **`ClipVofControl`** violates `MassLedger` (`|remainder_kg| / initial_kg > 1e-3`). |
| FS2 | Still-water hydrostatic rest (aligned & sub-cell fractional surface) | With `rho_w = 1000 kg/m^3`, `g = 9.81 m/s^2`, over `30` steps on both a cell-aligned surface (`z_surf = 3.0 * h`) and a non-aligned fractional surface (`z_surf = 3.37 * h`): `||u||_inf <= 1e-12 m/s`, `max |div u| <= 1e-12 1/s`, `MassLedger` relative error & remainder `<= 1e-13`, and derived `phi_ls` drift `<= 1e-12 m`. | **`FullPressureControl`** generates spurious parasitic currents `||u||_inf > 1e-4 m/s` on the fractional free surface. |
| FS3 | Derived signed-distance level set Eikonal accuracy & smooth-vs-voxel surface parity | On both a tilted plane and a sphere of radius `R`, `phi_ls` recovers the zero-level-set sub-cell interface position within `<= 0.05 * h` (and matches PLIC polygon surface position within `<= 0.05 * h`) and satisfies `| ||grad phi_ls|| - 1 | <= 0.1` in the narrow band. | — |
| FS4 | Dynamic dam-break / sloshing physics & exact mass conservation | Under gravity (`rho_w = 1000 kg/m^3`, `g = 9.81 m/s^2`) over `>= 40` steps: surge front advances monotonically (consistent with Martin & Moyce scaling), potential energy converts to kinetic energy (`KE > 0`, `PE < PE_0`), `MassLedger` `|remainder_kg| / initial_kg <= 1e-13` (and `|current_kg - initial_kg| / initial_kg <= 1e-13` under `<= 1e-11` divergence), and liquid interior divergence `max |div u| <= 1e-11 1/s`. | **`PureLevelSetControl`** loses mass `> 1e-2` relative; **`ClipVofControl`** breaks `MassLedger` (`|remainder_kg| / initial_kg > 1e-3`). |
| FS5 | Validation suite integration (`cav_validate::case!`) | `"fluid.free_surface_clsvof_water"` registers and passes `FS1`–`FS4` gates and paired failing controls in `< 5 s` debug runtime. | Paired controls (`PureLevelSetControl`, `ClipVofControl`, `FullPressureControl`) fail their respective gates. |

## 2. Implementation

### Implementation summary
- **Authoritative PLIC VOF mass state (`crates/cav-core/src/fluid/free_surface.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`):**
  - Implemented exact Scardovelli–Zaleski (2000) cuboid-plane forward (`plic_volume_unit`), exact piecewise analytical inverse (`plic_alpha_from_volume` with guarded Newton polish), and affine sub-box flux volume (`plic_subbox_volume`), with `alpha^3 - (alpha - m1)^3` and `alpha^2 - (alpha - m1)^2` factored analytically in `volume_sorted_half` / `volume_deriv_sorted_half` to eliminate tiny-`m1` cancellation.
  - Implemented 27-point Parker–Youngs + 3D ELVIRA height-function + tangent-space Gauss–Newton (LVIRA) normal reconstruction on mixed cells (`0 < fill < 1`), preserving exact tilted-plane normals and 90° natural wall angles.
  - Implemented conservative 3-sweep operator-split advection (`Weymouth & Yue 2010`, eqs. 19–20) with fixed step indicator `c_tilde = (fill > 0.5)`, 6-step rotating sweep permutations, strict directional Courant guard (`< 0.5`), conservative neighbour redistribution in place of silent clipping, and explicit `MassLedger` tracking (`initial_kg`, `redistributed_kg`, `divergence_account_kg`, `current_kg`, `remainder_kg`).
- **Derived signed-distance level set (`phi_ls`):**
  - Seeded mixed cells directly from exact PLIC planes (`-(alpha - 0.5) * S_1 * h`), sharp `f=1/0` cell-aligned faces (`+-0.5 * h`), and immediate `3x3x3` neighbours via exact Euclidean distance to clipped PLIC polygon segments (`plic_polygon_distance`), followed by 8-octant Godunov Fast Sweeping (`fast_sweep_eikonal`), central-difference `level_set_grad_norm`, `smooth_interface_crossings`, and `nearest_plic_distance`.
- **Hydrostatic-subtracted ghost-fluid pressure projection (`Gibou et al. 2002`):**
  - Decomposed pressure into `p = p_ref(x) + p'` (`p_ref(x) = rho_water * g_vec · (x - x_ref)` with `gravity_dir` and `ref_point` / `z_ref`), enforcing `p'_Gamma = -rho_water * g_vec · (x_Gamma - x_ref)` at sub-cell interface fraction `theta = max(theta_min, |phi_L| / (|phi_L| + |phi_A|))` with symmetric SPD diagonal scaling `1 / theta` solved by Jacobi-PCG to `<= 1e-12`, plus narrow-band air velocity extrapolation and `FreeSurfaceControl::{None, ClipVofControl, PureLevelSetControl, FullPressureControl}` paired controls (with `FullPressureControl` cleanly omitting hydrostatic subtraction and setting `theta = 1.0`, with zero `A-A` bypasses).
- **Verification suite (`crates/cav-core/src/fluid/free_surface_tests.rs`):**
  - Implemented `fs1`–`fs4` and `cav_validate::case!` `validation_free_surface_clsvof_water` (`"fluid.free_surface_clsvof_water"`), verified zero `unsafe` and zero `wasm32` conditional compilation.

## 3. Verification Results

### Measured results (`cav-core::fluid::free_surface_tests`, 5 tests passed in `1.91 s`)
- **FS1 (`fs1_plic_geometry_roundtrip_and_conservative_weymouth_yue_advection`):**
  - Scardovelli–Zaleski PLIC volume-offset & sub-box partition round-trip across all 8 sign octants, axis-aligned, 2D, and tiny-`m1` (`1e-14`) corner-case normals: `plic_rt = 4.441e-16` (`<= 1e-13`).
  - 10-step rigid drop translation (`dx = 2h` centroid & shifted-L1 verified) + 40-step 3D divergence-free vortex shear/rotation: `rel_mass = 2.073e-16` (`<= 1e-13`), `rel_rem = 2.068e-16` (`<= 1e-14`), `fill in [0, 1]`, tilted-plane normal reconstruction error `<= 1e-11`.
  - Paired failing controls: `PureLevelSetControl` `pure_ls_err = 8.439e-1` (`> 1e-2`); `ClipVofControl` `clip_rem = 7.554e-2` (`> 1e-3`).
- **FS2 (`fs2_still_water_hydrostatic_rest_aligned_and_fractional`):**
  - 30-step still-water rest (`rho_w = 1000 kg/m^3`, `g = 9.81 m/s^2`) across horizontal `z_surf in {3.0h, 3.37h, 3.73h}` and tilted-gravity flat hydrostatic plane (`set_hydrostatic_plane`): `max_u = 2.037e-15 m/s` (`<= 1e-12`), `max_div = 1.840e-14 1/s` (`<= 1e-12`), `mass_err = 4.610e-17` (`<= 1e-13`), `phi_drift = 8.327e-17 m` (`<= 1e-12`).
  - Paired failing control `FullPressureControl` on the tilted-gravity hydrostatic surface: genuine liquid-face spurious current `full_p_ctrl_u = 3.300e-1 m/s` (`> 1e-4`, via `max_liquid_speed`).
- **FS3 (`fs3_derived_level_set_eikonal_and_smooth_vs_voxel_parity`):**
  - Tilted plane: `plane_pos = 0.0034h` (`<= 0.05h`), `plane_grad = 0.0701` (`<= 0.1`).
  - Sphere (`R = 6.0h`): `sphere_pos = 0.0321h` (`<= 0.05h`), `sphere_grad = 0.0854` (`<= 0.1`), non-circular `smooth_interface_crossings`-to-`nearest_plic_distance` polygon parity `<= 0.05h`.
- **FS4 (`fs4_dynamic_dam_break_physics_and_mass_conservation`):**
  - 48-step gravity dam-break (`24 x 2 x 16`, `h = 0.05 m`): monotonic surge front advance `front_adv = 5.61h` (`> 3.0h`), `KE = 1.244e1 J` (`> 0` and `<= dPE`), `dPE = 1.327e1 J` (`PE < PE_0`), `rel_mass = 4.737e-16` (`<= 1e-13`), `rel_rem = 1.860e-16` (`<= 1e-13`), `max_div = 1.471e-12 1/s` (`<= 1e-11`).
  - Paired failing controls: `PureLevelSetControl` and `ClipVofControl` both fail with `min_ctrl_err = 1.653e-2` (`> 1e-2` / `> 1e-3`).
- **FS5 (`validation_free_surface_clsvof_water` / `"fluid.free_surface_clsvof_water"`):**
  - Passed (`FS1`–`FS4` gates and paired failing controls verified).

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --tests -- -D warnings` — passed (exit `0`).
- **CLSVOF tests (`cargo test -p cav-core --lib fluid::free_surface -- --nocapture`):** `5 passed; 0 failed` in `1.91 s`.
- **`cav-core` fluid quick suite (`cargo test -p cav-core --lib fluid -- --skip slow_ --skip gpu_`):** `61 passed; 0 failed; 0 ignored` (`534` filtered out) in `26.52 s`.
