# TASK-S10-02: Full-density gravity read and displaced volume

Branch: `feat/s10-02-water-gravity` (off `origin/main` `d82da4c3`).
Specification: `plan/REBUILD.md` (§9.1a–§9.1b), `docs/research/fluids.md` (§§6, 9, 12), and `TASK-S10-02` Blueprint.
Crate placement:
- Minimal `vol_frac` mass integration update and exact stack-only PLIC liquid centroid offset (`plic_liquid_centroid_offset`): `crates/cav-core/src/fluid/free_surface.rs`.
- Full-density water gravity readout, EOS (`WaterEos`), PLIC-centroid response weights (`WaterResponseWeights`), exact submerged-body anomaly cancellation, `WaterGravitySource`, `MovingBallInWaterSource`, and paired failing controls (`WaterGravityControl`): `crates/cav-core/src/fluid/water_gravity.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Verification suite (`WG1`–`WG6`, including `cav_validate::case!` `"fluid.water_full_density_gravity"`): `crates/cav-core/src/fluid/water_gravity_tests.rs` (wired as `#[cfg(test)] mod water_gravity_tests;` in `crates/cav-core/src/fluid/mod.rs`).

## 1. Pre-Registration

`git log -- docs/slices/S10/TASK-S10-02-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S10-02`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $\Omega = \mathbf{x}_0 + [0, n_x h) \times [0, n_y h) \times [0, n_z h)$ be a uniform staggered MAC / CLSVOF grid (`FluidDims`) with isotropic pitch $h > 0$, cell centres $\mathbf{x}_c$, solid volume fraction $\phi_{s,c} \in [0, 1]$, fluid volume fraction $\text{vol\_frac}_c = 1 - \phi_{s,c}$, and liquid fill fraction $f_c \in [0, 1]$.

1. **Full-Density Two-Phase Mass and Water Equation of State (`WaterEos`):**
   - For liquid density $\rho_w(T_c)$ and optional ambient gas density $\rho_g \ge 0$, each cell's liquid mass is $m_{\text{liq},c} = \rho_w(T_c)\, f_c\, (1 - \phi_{s,c})\, h^3$ and two-phase fluid mass is:
     $$m_c = \bigl[\rho_w(T_c)\, f_c + \rho_g (1 - f_c)\bigr] (1 - \phi_{s,c})\, h^3.$$
   - `WaterEos` provides:
     - `Constant(rho)` (default `1000.0` kg/m$^3$),
     - `Linear { rho_ref_kg_m3, t_ref_c, beta_per_k }`: $\rho_w(T) = \rho_{\text{ref}} [1 - \beta (T - T_{\text{ref}})]$,
     - `Tanaka2001` (CIPM-2001, Tanaka et al., *Metrologia* 38, 301–309):
       $$\rho_w(T) = a_5 \left[1 - \frac{(T + a_1)^2 (T + a_2)}{a_3 (T + a_4)}\right],$$
       with $a_1 = -3.983035$, $a_2 = 301.797$, $a_3 = 522528.9$, $a_4 = 69.34881$, $a_5 = 999.974950$ kg/m$^3$ (maximum density $999.974950\text{ kg/m}^3$ at $3.983035\,^\circ\text{C}$),
     - `Custom(fn(f64) -> f64)`.

2. **Sub-Cell PLIC Liquid Centroid Offset (`plic_liquid_centroid_offset`):**
   - For a mixed cell ($0 < \alpha < 1$) with outward liquid-to-air normal $\mathbf{n}$ and Scardovelli–Zaleski plane offset $\alpha$, the liquid region in unit-cube coordinates $[0, 1]^3$ is $P = [0, 1]^3 \cap \{\mathbf{x} : \mathbf{n} \cdot \mathbf{x} \le s_{\text{unit}}\}$, where $s_{\text{unit}} = \alpha \|\mathbf{n}\|_1 + \sum_{n_d < 0} n_d$.
   - Clipping the six faces of $[0, 1]^3$ on stack-only buffers (`[Vec3; 12]`, zero heap allocation) and integrating volume $V$ and first moment by divergence-theorem tetrahedra yields the exact centroid offset $\Delta \mathbf{x}_l = \bar{\mathbf{x}} - (0.5, 0.5, 0.5) \in [-0.5, 0.5]^3$ (in cell-pitch units), returning $\mathbf{0}$ immediately for bulk cells ($\alpha \le 0$ or $\alpha \ge 1$).

3. **Submerged-Body Water Anomaly & Archimedes Displaced Volume:**
   - For a submerged rigid body of density $\rho_b$ with cell solid fraction $\phi_{s,c}$, liquid fill $f_c$, and background fill $f_{\text{bg},c}$ (default $1.0$), the factored gravitational mass anomaly in cell $c$ is:
     $$\Delta m_c = \Bigl[(\rho_b - \rho_w)\,\phi_{s,c} + \rho_w (1 - \phi_{s,c}) (f_c - f_{\text{bg},c})\Bigr] h^3.$$
   - Path 1 (`WaterGravitySource::from_submerged_body_grid`) cancels identically ($\Delta m_c = 0$) when $\rho_b = \rho_w$ and $f_c = f_{\text{bg},c} = 1$.
   - Path 2 (`MovingBallInWaterSource`) couples the analytic bare sphere (`forward::Mass` with mass $\rho_b V_{\text{sphere}}$) with the grid displaced-water mass $-\rho_w \phi_{s,c} h^3$.
   - In a closed tank of horizontal area $A_{\text{tank}}$, submerging a rigid volume $V_{\text{sub}}$ below the free surface conserves total water mass and raises the free surface by $\Delta z = V_{\text{sub}} / A_{\text{tank}}$, producing the exact three-term gravitational anomaly: bare body $+\rho_b V_{\text{sub}}$, displaced interior water $-\rho_w V_{\text{sub}}$, and surface-rise water $+\rho_w V_{\text{sub}}$.

4. **PLIC-Dipole Tower Response Weights (`WaterResponseWeights`):**
   - Extends `FluidResponseMap` ($W_{\text{mass},c}$ in $\text{rad/kg}$) with centred finite-difference spatial gradients $\nabla W_{\text{mass},c}$ ($\delta = 10^{-3} h$) in $\text{rad/(kg}\cdot\text{m)}$.
   - Single-pass zero-allocation CLSVOF readout evaluates:
     $$\Delta\Phi = \sum_c m_c \bigl(W_{\text{mass},c} + \nabla W_{\text{mass},c} \cdot (h\,\Delta\mathbf{x}_{l,c})\bigr),$$
     with the dipole term skipped on bulk cells ($f \le 0$ or $f \ge 1$) and under `MonopoleOnlyControl`.
   - `WaterGravitySource::from_clsvof` evaluates exact `cube_difference_paired` at PLIC-shifted cell centres $\mathbf{x}_c + h\,\Delta\mathbf{x}_{l,c}$ through `Reader::phase`.

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| WG1 | Full-density mass, `vol_frac`, and `WaterEos` | Cut-cell liquid mass (`ClsvofGrid::liquid_mass_kg` / `cell_masses_kg`) matches `rho_w * f * (1 - phi_s) * h^3` to `<= 1e-12` relative; two-phase mass (`rho_g = 1.204 kg/m^3`) matches to `<= 1e-13`; `Tanaka2001` peaks at `3.983 °C ± 0.01 °C` with `999.97495 ± 1e-4 kg/m^3` and evaluates `20 °C` as `998.2071 ± 1e-3 kg/m^3`. Existing `TASK-S10-01` tests remain passing. | **`IgnoreSolidVolFracControl`** deviates `> 1%` on cut-cell mass; **`IgnoreFillFractionControl`** deviates `> 10%` on fractional-fill water mass. |
| WG2 | Neutrally buoyant submerged body exact cancellation (`rho_b == rho_w`) | Path 1 cancels total mass, `|g|`, `|T_zz|`, and `Reader::phase` to `<= 1e-12` relative to the bare body. Path 2 (`MovingBallInWaterSource`) cancels to `< 1e-3` on `16^3` with spatial convergence order `p >= 1.8` across `8^3`, `12^3`, `16^3`. | **`OmitDisplacedWaterControl`** leaves `> 0.99` of bare signal; **`BodyDensityPlus10PctControl`** leaves `> 0.08` of bare signal. |
| WG3 | Archimedes submerged density sweep & closed-tank surface rise | Density sweep (`rho_b in {500, 1000, 2500, 7850} kg/m^3`) matches `(rho_b - rho_w) * V_cut` to `<= 1e-12` relative; closed-tank surface rise conserves total water mass to `<= 1e-12` relative, matches `Delta z = V_sub / A_tank` within `<= 1%`, and matches the three-term oracle through `Reader::phase` to `<= 1e-12` (grid three-term decomposition) and `< 1e-3` (analytic oracle). | **`OmitDisplacedWaterControl`** and **`BoussinesqOnlyControl`** fail the density-sweep / closed-tank surface-rise checks (`> 10%` error). |
| WG4 | `plic_liquid_centroid_offset` & smooth rising/falling tank level | `plic_liquid_centroid_offset` recovers clipped polyhedron volume to `<= 1e-13` across all 8 octants (axis-aligned and tilted planes), shifts toward `-normal` as `alpha: 1 -> 0`, and returns `Vec3::ZERO` for `alpha <= 0` or `alpha >= 1`. Rising/falling tank across 3 cell layers (`h = 0.1 m`, `20` sub-cell levels) matches exact analytic slab `forward::Source` through `Reader::phase` to `<= 2e-3` relative with smooth `dPhi/dz_surf` (`max jump < 1%`) and convergence order `p >= 1.8`. | **`MonopoleOnlyControl`** exhibits discontinuous `dPhi/dz_surf` jump `>= 1%` across cell boundaries; **`BoussinesqOnlyControl`** and **`IgnoreFillFractionControl`** fail the slab phase match (`> 10%` error). |
| WG5 | Standing-wave sloshing through exact `Tower` interferometer phase | Standing wave (`k = pi / L_x`, `eta = A cos(kx) cos(omega t)`) conserves total water mass to `<= 1e-12` relative, satisfies centred-tower odd symmetry to `<= 1e-12`, recovers offset-tower oscillation frequency within `<= 1%` of `sqrt(g k tanh(k H))`, and matches peak phase amplitude within `<= 3%` of the linear-wave integral. | **`BoussinesqOnlyControl`** (`> 90%` amplitude error), **`IgnoreFillFractionControl`** (staircase distortion / amplitude error `> 10%`), and depth-halved control (`> 5%` frequency shift). |
| WG6 | `WaterResponseWeights` parity & validation suite integration (`cav_validate::case!`) | `WaterResponseWeights::dot_clsvof` and `contribute_clsvof` satisfy exact `sum_c c_i == total_phase_rad` and match `Reader::phase` on bulk / cell-aligned / submerged-body grids to `<= 1e-12` relative (and fractional-fill PLIC dipole vs `WaterGravitySource` to `< 1e-3`, outperforming `MonopoleOnlyControl`). Validation case `"fluid.water_full_density_gravity"` registers and passes `WG1`–`WG5` gates and all paired failing controls in `< 10 s` debug runtime. | All paired failing controls (`OmitDisplacedWaterControl`, `IgnoreFillFractionControl`, `IgnoreSolidVolFracControl`, `BoussinesqOnlyControl`, `MonopoleOnlyControl`, `BodyDensityPlus10PctControl`) fail their respective gates. |


## 2. Measured Results

### Implementation summary
- **`crates/cav-core/src/fluid/free_surface.rs`:**
  - Updated `ClsvofGrid::liquid_mass_kg` and `ClsvofGrid::cell_masses_kg` to multiply by `self.mask.vol_frac[c]` (`1 - phi_solid`) rather than binary `if self.mask.solid[c] == 0`.
  - Added stack-only `plic_liquid_centroid_offset` (`[Vec3; 12]`, zero heap allocation) using exact convex-polyhedron clipping of `[0, 1]^3` against `n · x <= s_unit` and divergence-theorem tetrahedra shifted to the cut plane, returning `Vec3::ZERO` immediately for bulk cells (`alpha <= 0.0 || alpha >= 1.0`).
- **`crates/cav-core/src/fluid/water_gravity.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`):**
  - Implemented `WaterEos` (`Constant`, `Linear`, `Tanaka2001` CIPM-2001, `Custom`), `WaterGravityControl`, `WaterGravityParams`, `WaterResponseWeights` (with centred finite-difference `delta = 1e-3 * h` gradients `grad_mass_weights_rad_kg_m` and zero-allocation single-pass `dot_clsvof` / `dot_cell_masses_with_centroids`), `fill_water_cell_masses_into`, factored `fill_submerged_body_water_anomaly_into`, `WaterGravitySource`, and `MovingBallInWaterSource`.
- **`crates/cav-core/src/fluid/water_gravity_tests.rs`:**
  - Implemented `wg1`–`wg6` and `cav_validate::case!` `validation_water_full_density_gravity` (`"fluid.water_full_density_gravity"`), verified zero `unsafe` and zero `wasm32` conditional compilation.

### Measured results (`cav-core::fluid::water_gravity_tests`, 7 tests passed in `2.738 s`)

| Gate | Measured value | Criterion | Control / Parity | Status |
|---|---|---|---|---|
| WG1 (`wg1_full_density_mass_vol_frac_and_water_eos`, `0.011 s`) | `cut_mass_err = 2.300e-16`, `two_phase_err = 0.000e0` | `<= 1e-12` cut-cell, `<= 1e-13` two-phase, `Tanaka2001` peak & `20 °C` | `IgnoreSolidVolFracControl = 8.129e-2` (`> 1%`), `IgnoreFillFractionControl = 1.000e0` (`> 10%`) | PASS |
| WG2 (`wg2_neutrally_buoyant_submerged_body_exact_cancellation`, `0.258 s`) | Path 1 `worst = 0.000e0`; Path 2 (`16^3`) `worst = 5.750e-5`, order `4.93` | Path 1 `<= 1e-12`; Path 2 `< 1e-3` (`16^3`), `p >= 1.8` | `OmitDisplacedWaterControl > 0.99`, `BodyDensityPlus10PctControl = 0.1000` (`> 0.08`) | PASS |
| WG3 (`wg3_archimedes_density_sweep_and_closed_tank_surface_rise`, `0.067 s`) | `sweep_err = 1.414e-16`, `mass_cons = 2.624e-15`, `dz_err = 4.141e-16`, `three_term_err = 2.696e-16` | `<= 1e-12` sweep/mass/grid 3-term, `<= 1%` `Delta z`, `< 1e-3` analytic | `OmitDisplacedWaterControl` & `BoussinesqOnlyControl` fail (`> 10%`) | PASS |
| WG4 (`wg4_plic_centroid_exactness_and_smooth_tank_level`, `0.105 s`) | `vol_err = 4.441e-16`, `max_slab_err = 1.005e-4`, `max_plic_jump = 1.442e-3`, order `2.99` | `<= 1e-13` volume, `<= 2e-3` slab, `< 1%` jump, `p >= 1.8` | `MonopoleOnlyControl` `mono_jump = 1.666e-2` (`>= 1%`), `BoussinesqOnlyControl` & `IgnoreFillFractionControl` fail (`> 10%`) | PASS |
| WG5 (`wg5_standing_wave_sloshing_through_tower_phase`, `0.895 s`) | `mass_err = 1.692e-15`, `odd_sym_err = 8.031e-16`, `freq_err = 0.0032` (`0.32%`), `amp_err = 0.0057` (`0.57%`) | `<= 1e-12` mass/odd symmetry, `<= 1%` freq, `<= 3%` amp | `BoussinesqOnlyControl > 90%`, `IgnoreFillFractionControl > 10%`, depth-halved shift `0.2091` (`20.91% > 5%`) | PASS |
| WG6 (`wg6_water_response_weights_parity_and_controls`, `0.049 s`) | `aligned_err = 3.537e-16`, `sum_ci_err = 0.000e0`, `frac_dipole_vs_source = 1.242e-4` | `<= 1e-12` bulk/aligned/sum `c_i`, `< 1e-3` PLIC dipole vs `WaterGravitySource` | `MonopoleOnlyControl` `> 10x` worse on fractional surface | PASS |
| Validation (`validation_water_full_density_gravity`, `1.340 s`) | `"fluid.water_full_density_gravity"` passed (`<= 1e-11` tolerance) | All `WG1`–`WG6` gates & failing controls in `< 10 s` | All 6 `WaterGravityControl` arms verified failing | PASS |

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --all-targets -- -D warnings` — passed (exit `0`).
- **Quick fluid suite (`cargo nextest run -p cav-core -E 'test(fluid::) and not test(slow_) and not test(gpu_)'`):** `68 passed; 0 failed` (`545` skipped) in `33.633 s`, including all 5 `TASK-S10-01` `free_surface_tests` and all 7 `TASK-S10-02` `water_gravity_tests` (`2.738 s`).
- **Test floor (`xtask/floors.txt`):** bumped `quick 2573` -> `quick 2580` (`+7` quick tests).
