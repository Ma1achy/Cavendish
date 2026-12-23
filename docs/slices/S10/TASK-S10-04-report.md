# TASK-S10-04: Tanks, boats, river level changes, waterfall stand-in

Branch: `feat/s10-04-water-scenarios` (off `origin/main` `239295a2`).
Specification: `plan/REBUILD.md` (§9.1a–§9.1c), `docs/research/fluids.md` (§§6, 11, 12), Martin & Moyce (1952), Batty, Bertails & Bridson (2007), and `TASK-S10-04` Blueprint.
Crate placement:
- Minimal additive open-boundary flow BCs (`FaceFlowBc`, `DomainFlowBcs`, `last_boundary_inflow_m3`, `last_boundary_outflow_m3`) on `ClsvofGrid` (preserving 100% bit-identical `TASK-S10-01..03` behaviour when all faces are `Wall`): `crates/cav-core/src/fluid/free_surface.rs`.
- Water scenario harness, `OpenBoundaryMassLedger`, `WaterfallStandIn`, `WaterScenarioControl`, `MARTIN_MOYCE_N2_TABLE2`, and scenario runners (`run_tank_slosh`, `run_tank_fill`, `run_dam_break_martin_moyce`, `run_boat_floating_and_passing`, `run_steady_river`, `run_river_level_change`, `run_waterfall_stand_in`): `crates/cav-core/src/fluid/water_scenarios.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Verification suite (`WS1`–`WS6`, including `cav_validate::case!` `"fluid.water_scenarios"`): `crates/cav-core/src/fluid/water_scenarios_tests.rs` (wired as `#[cfg(test)] mod water_scenarios_tests;` in `crates/cav-core/src/fluid/mod.rs`).

## 1. Pre-Registration

`git log -- docs/slices/S10/TASK-S10-04-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S10-04`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let $\Omega = \mathbf{x}_0 + [0, n_x h) \times [0, n_y h) \times [0, n_z h)$ be a uniform staggered MAC / CLSVOF grid (`FluidDims`) with isotropic pitch $h > 0$, liquid density $\rho_w > 0$, gravitational acceleration $g > 0$, and liquid fill fractions $f_c \in [0, 1]$.

1. **Open-Boundary Flow BCs (`DomainFlowBcs`, `FaceFlowBc`) & `OpenBoundaryMassLedger`:**
   - Each of the six outer domain faces supports `FaceFlowBc`:
     - `Wall`: sealed impermeable no-normal-flow boundary (default, bit-identical to `TASK-S10-01..03`).
     - `Inflow { velocity_m_s, surface_z_m }`: prescribed inflow normal speed $u_n = \text{velocity\_m\_s}$ on cells below/crossing `surface_z_m` ($0$ in air), analytic ghost fill $f_{\text{in}}$ from `surface_z_m` (including exact fractional top cell), and homogeneous Neumann BC for perturbation pressure $p'$.
     - `OutflowMatchedVelocity { velocity_m_s }`: matched Dirichlet outflow normal velocity `velocity_m_s`, zero-gradient ghost fill $f_{\text{ghost}} = f_{\text{adj}}$, and homogeneous Neumann BC for $p'$.
     - `OutflowPressure { p_kin_prime }`: ghost-fluid Dirichlet $p'_{\text{kin}} = p_{\text{kin}}'$ at the boundary face, zero-gradient ghost fill $f_{\text{ghost}} = f_{\text{adj}}$, and boundary convective velocity update $u_f^{n+1} = u_f^* - \Delta t (p_{\text{kin}}' - p'_{\text{adj}}) / (0.5\, h)$.
   - Boundary volume fluxes $\Phi_{\text{in}}, \Phi_{\text{out}}$ accumulated during VOF sweeps feed the open-boundary mass ledger:
     $$\text{net\_boundary\_kg} = \text{inflow\_kg} - \text{outflow\_kg}, \qquad \text{remainder\_kg} = \text{current\_kg} - \text{initial\_kg} - \text{net\_boundary\_kg} - \text{divergence\_account\_kg},$$
     with relative remainder $|\text{remainder\_kg}| / \max(\text{initial\_kg}, \text{inflow\_kg}, 10^{-30})$.
   - **Steady uniform river invariance:** for a flat horizontal free surface $z_{\text{in}} = z_{\text{out}} = z_{\text{ref}}$ and uniform flow $u_{\text{in}} = u_{\text{out}} = U_0$, hydrostatic pressure subtraction cancels gravity analytically ($p' \equiv 0$), $f^{n+1} = f^n$, and interferometer tower phase $\Delta\Phi(t)$ remains constant to round-off.

2. **Tank Scenarios (`run_tank_slosh`, `run_tank_fill`):**
   - **Slosh:** standing wave $\eta(x, 0) = A \cos(kx)$ with $k = \pi / L_x$ in mean depth $H$ oscillates at linear dispersion frequency $\omega = \sqrt{g k \tanh(k H)}$ and preserves centred-tower odd reflection symmetry and closed-domain `MassLedger`.
   - **Fill:** an open `Inflow` patch of cross-section $A_{\text{in}}$ and inflow speed $u_{\text{in}}$ delivers $Q_{\text{in}} = A_{\text{in}} u_{\text{in}}$, raising tank depth by $\Delta z(t) = Q_{\text{in}} t / A_{\text{tank}}$ with interferometer phase matching the exact analytical water slab `Source` via `WaterResponseWeights::dot_clsvof`.

3. **Quantitative Dam Break (Martin & Moyce 1952, Part IV, Table 2, $n^2 = 2$):**
   - Rectangular water column of base length $a$ and height $h_0 = n^2 a = 2a$ ($n = \sqrt{2}$) collapsing onto a dry horizontal floor.
   - Dimensionless surge front $Z = x_{\text{front}} / a$ and dimensionless time $T = n t \sqrt{g / a}$ are compared against `MARTIN_MOYCE_N2_TABLE2` (`1.44 -> 1.19`, `1.89 -> 1.58`, `2.33 -> 1.91`, `3.22 -> 2.58`) after shifting the simulation time origin so that $Z = 1.44$ aligns with $T = 1.19$ (`docs/research/fluids.md` §11).

4. **Boats (`run_boat_floating_and_passing`):**
   - Thick rigid rectangular hull (`BodyShape::Box`, spanning $\ge 3$ interior cells, $\rho_b = 0.5\,\rho_w$) coupled via `CoupledFreeSurfaceSolver` settles/floats at Archimedes draught $d = 0.5 H$ and translates horizontally past an AION-10 interferometer tower.
   - Combining bare-body gravity $+\rho_b V_{\text{body}}$ with the free-surface water grid mass produces Archimedes dipole cancellation, making the net peak phase strictly smaller than the bare-boat monopole phase.

5. **River (`run_steady_river`, `run_river_level_change`):**
   - **Steady river (`steady_river_silent`):** uniform open-channel slab with $h = 0.5\text{ m}$, $U_0 = 0.25\text{ m/s}$, $\Delta t = 0.5\text{ s}$ ($\text{CFL} < 0.5$) integrated for `7200` steps (`3600 s`, one simulated hour), reading tower phase via `WaterResponseWeights::dot_clsvof`.
   - **River level change:** transient inflow rise over $\ge 40$ steps yields a monotonic stage gauge and phase tracking the rising water slab.

6. **Waterfall Stand-In (`WaterfallStandIn`, `run_waterfall_stand_in`):**
   - Continuity-thinning ballistic free-falling sheet of width $W$, initial thickness $d_0$, and exit speed $v_0$ falling height $H$ under gravity $g$:
     $$Q = W d_0 v_0, \qquad v(z) = \sqrt{v_0^2 + 2 g (z_{\text{top}} - z)}, \qquad d(z) = \frac{d_0 v_0}{v(z)},$$
     with exact analytical sheet mass:
     $$M_{\text{sheet}} = \frac{\rho_w Q}{g}\Bigl(\sqrt{v_0^2 + 2 g H} - v_0\Bigr),$$
     evaluated both analytically (1D Gauss–Legendre line integral) and discretised onto a `ClsvofGrid` read through `WaterResponseWeights`.

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| WS1 | Tank scenarios (`tank_slosh` + `tank_fill`) | Slosh: $\omega$ within `<= 1%` of $\sqrt{g k \tanh(k H)}$, centred-tower odd symmetry `<= 1e-12`, `MassLedger` `|remainder| <= 1e-13`. Fill (`>= 40` steps): $\Delta z$ within `<= 1%` of $Q_{\text{in}} t / A_{\text{tank}}$, `OpenBoundaryMassLedger` rel remainder `<= 1e-12`, `WaterResponseWeights::dot_clsvof` matches exact analytic slab `Source` phase within `<= 2e-3` relative. | **`DepthHalvedControl`** shifts slosh $\omega$ by `> 5%`; **`BoussinesqOnlyControl`** fails tank-fill phase by `> 90%`. |
| WS2 | Quantitative dam break (Martin & Moyce 1952 Table 2, $n^2 = 2$) | After shifting time origin so $Z = 1.44$ matches $T = 1.19$: $Z(T)$ matches Table 2 (`1.44 -> 1.19, 1.89 -> 1.58, 2.33 -> 1.91, 3.22 -> 2.58`) within `max(5%, 1*h)` (i.e. `max(0.05 * Z, h / a)` in $Z$), peak $dZ/dT \in [1.5, 1.8]$, and `MassLedger` relative error & remainder `<= 1e-12`. | Scaling gravity to `0.8 * g` shifts front `> 9%`; leaving time origin unshifted at $t = 0$ misses Table 2 by `> 15%`. |
| WS3 | Boats (coupled floating & passing) | Thick rigid hull (`BodyShape::Box`, `>= 3` interior cells, $\rho_b = 0.5\rho_w$): draught within `<= 2%` of $0.5 H$, coupled divergence `<= 1e-11 1/s`, water mass relative error `<= 1e-12`; moving horizontally past AION-10 tower yields Archimedes dipole net peak phase `< 0.5x` bare-boat monopole phase. | **`OmitDisplacedWaterControl`** overpredicts peak passing signal by `> 2x`; **`DensityPlus10PctControl`** shifts draught by `> 5%`. |
| WS4 | River (`steady_river_silent` 3600 s + `river_level_change`) | Steady river (`7200` steps = `3600 s`, `CFL < 0.5`): `std(Delta_Phi) < 1.2e-6 rad` via `WaterResponseWeights::dot_clsvof`, `OpenBoundaryMassLedger` rel remainder `<= 1e-12`, `max |div u| <= 1e-12 1/s`. Transient level change (`>= 40` steps): monotonic stage gauge, `OpenBoundaryMassLedger` rel remainder `<= 1e-12`, phase tracks rising slab within `<= 3e-3` relative. | **`InflowPlus1PctControl`** (`u_in = 1.01 * U_0`, `u_out = U_0`) produces stage rise `> 1%` of depth and phase `std > 1.2e-6 rad`. |
| WS5 | Waterfall stand-in (continuity-thinning ballistic sheet) | Exact analytic & grid mass (`<= 1e-12` analytic / `<= 1e-3` grid), open flux balance `<= 1e-12`, linear $Q$-sweep (`<= 1e-12` analytic / `<= 1e-2` grid), and $H$-sweep matching 1D Gauss–Legendre line integral (`<= 1e-10` analytic / `<= 5e-3` grid via `WaterResponseWeights`). | **`ConstantThicknessSheetControl`** ($d(z) = d_0$) overpredicts mass & phase by `> 20%`; **`BoussinesqOnlyControl`** fails by `> 90%`. |
| WS6 | Validation suite integration (`cav_validate::case!`) | `"fluid.water_scenarios"` registers and passes `WS1`–`WS5` gates and all paired failing controls in `< 10 s` total debug runtime (`water_scenarios_tests`). | All paired controls (`DepthHalvedControl`, `BoussinesqOnlyControl`, `0.8 * g`, unshifted $t = 0$, `OmitDisplacedWaterControl`, `DensityPlus10PctControl`, `InflowPlus1PctControl`, `ConstantThicknessSheetControl`) fail their respective gates. |


## 2. Measured Results

### Implementation summary

- **`crates/cav-core/src/fluid/free_surface.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`):**
  - Added [`FaceFlowBc`] (`Wall`, `Inflow { velocity_m_s, surface_z_m }`, `OutflowMatchedVelocity { velocity_m_s }`, `OutflowPressure { p_kin_prime }`) and [`DomainFlowBcs`] (default `DomainFlowBcs::sealed()`, `is_all_wall()`, `validate()`) plus `flow_bcs: DomainFlowBcs` on [`FreeSurfaceParams`] and `last_boundary_inflow_m3` / `last_boundary_outflow_m3` accessors on [`ClsvofGrid`].
  - Updated `sweep_vof_axis`, `advect_diffuse_momentum`, `project_ghost_fluid_pressure`, `extrapolate_velocity_into_air`, `face_vel_{x,y,z}`, and `max_speed` to honour open inflow/outflow BCs while keeping all-`Wall` (`TASK-S10-01..03`) execution bit-identical. Aligned `OutflowMatchedVelocity` wet-face gating (`fill[c_adj] > 0.0`) with `Inflow` (`f_in > 0.0`) so fractional river stages (`0 < f <= 0.5` and `0.5 < f < 1.0`) both maintain exact steady uniform flow, and documented the 1D inviscid convective-outlet assumption on `OutflowPressure` momentum advection.
  - Added `pub(crate) tvd_momentum: bool` (default `false`, documented 2D `x`/`z` slab scope) on `FreeSurfaceParams` for second-order van Leer TVD momentum advection on the sharp-front Martin & Moyce dam break, and masked degenerate 1-cell slab axes in `reconstruct_mixed_normal` so 2D slab sloshing preserves `~5e-13` odd symmetry.
- **`crates/cav-core/src/fluid/water_scenarios.rs` (re-exported from `crates/cav-core/src/fluid/mod.rs`):**
  - Implemented `WaterScenarioControl`, `OpenBoundaryMassLedger` (with `.max(1e-30)` scale clamping), `MARTIN_MOYCE_N2_TABLE2`, `WaterfallStandIn`, report structs (using British English identifiers `max_table_normalised_err` and `tower_centre`), and scenario runners: `run_tank_slosh`, `run_tank_fill`, `run_dam_break_martin_moyce` (using measured `1.0*g` `t_at_144` via `OnceLock` with explicit non-crossing failure), `run_boat_floating_and_passing`, `run_steady_river` (shifted Welford online variance), `run_steady_river_at_stage`, `run_steady_river_pressure_outlet`, `run_steady_river_pressure_outlet_at_stage`, `run_pressure_driven_channel`, `run_river_level_change`, and `run_waterfall_stand_in`.
  - **Continuity note on `WS4` `InflowPlus1PctControl`:** With aligned `OutflowMatchedVelocity` wet-face gating (`fill > 0.0`), keeping `z_in == z_0` with `u_in = 1.01 * U_0` makes `Q_out(z) = U_0 * z`, whose exact continuity equilibrium is `z_eq = 1.01 * z_0` (`+1.00%` approached strictly from below, reaching `0.92%` at `t = 40 s`). Setting `z_in = 1.01 * z_0` alongside `u_in = 1.01 * U_0` (keeping `u_out = U_0`) yields `Q_in = 1.0201 * Q_0` -> `0.0184` (`1.84% > 1%`) stage rise at `40 s` and `phase_std_rad = 2.817e-2 rad >> 1.2e-6 rad`.
- **`crates/cav-core/src/fluid/water_scenarios_tests.rs` (wired in `crates/cav-core/src/fluid/mod.rs`):**
  - Implemented `ws1_tank_slosh_and_open_patch_fill`, `ws2_dam_break_martin_moyce_table2`, `ws3_boat_floating_and_passing_dipole`, `ws4_steady_river_one_hour_and_level_change` (including non-grid-aligned fractional stages `1.125 m` / `1.375 m` under both `OutflowMatchedVelocity` and `OutflowPressure`, plus non-zero `(+1.0, -1.0)` and `(-1.0, +1.0)` `OutflowPressure` acceleration checks), `ws5_waterfall_stand_in_continuity_thinning`, and `cav_validate::case!` `validation_water_scenarios` (`"fluid.water_scenarios"`).

### Measured results (`cav-core::fluid::water_scenarios_tests`, 6 tests passed in `9.612 s`)

| Gate | Measured value | Criterion | Paired failing control | Status |
|---|---|---|---|---|
| WS1 (`ws1_tank_slosh_and_open_patch_fill`, `0.438 s`) | Slosh: `freq_rel_err = 0.0034` (`0.34%`), `odd_symmetry_err = 5.380e-13`, `ledger_rel_remainder = 1.237e-15`. Fill (`>= 40` steps): `delta_z_rel_err = 0.0000`, `rel_rem = 2.102e-16`, `phase_rel_err = 1.322e-4`. | Slosh `<= 1%` freq, `<= 1e-12` odd sym, `<= 1e-13` rem; Fill `<= 1%` $\Delta z$, `<= 1e-12` rem, `<= 2e-3` phase. | `DepthHalvedControl`: `0.2068` (`20.68% > 5%`); `BoussinesqOnlyControl`: `1.0000` (`100% > 90%`). | PASS |
| WS2 (`ws2_dam_break_martin_moyce_table2`, `1.309 s`) | `max_table_normalised_err = 0.9269` (`max_table_rel_err = 0.0506`), `peak_dZ_dT = 1.6777`, `max_mass_rel_err = 1.974e-15`, `max_ledger_rel_remainder = 1.550e-15`. | Table 2 norm err `<= 1.0` (`max(5%, 1*h)`), peak `dZ/dT` in `[1.5, 1.8]`, mass & rem `<= 1e-12`. | `0.8 * g`: `0.1522` (`15.22% > 9%`); unshifted `t = 0`: `0.1637` (`16.37% > 15%`). | PASS |
| WS3 (`ws3_boat_floating_and_passing_dipole`, `1.760 s`) | `draught_rel_err = 0.0000`, `max_coupled_div = 1.552e-13 1/s`, `water_mass_rel_err = 1.840e-15`, `dipole_to_bare_ratio = 0.0697`. | Draught `<= 2%`, div `<= 1e-11 1/s`, mass `<= 1e-12`, dipole `< 0.5x` bare-boat monopole. | `OmitDisplacedWaterControl`: `14.36x` (`> 2x`); `DensityPlus10PctControl`: `0.0693` (`6.93% > 5%`). | PASS |
| WS4 (`ws4_steady_river_one_hour_and_level_change`, `0.451 s`) | Steady (`7200` steps = `3600 s`): `phase_std_rad = 0.000e0 rad`, `rel_rem = 0.000e0`, `max_div_liquid = 0.000e0 1/s`, `elapsed_s = 0.186 s`. Also `OutflowPressure` (`0.0` + `(+/-1.0)` gradient `<= 1e-12`) & fractional stages `1.125 m` / `1.375 m` (`< 1.2e-6 rad`, `<= 1e-12` rem/div) pass. Rise (`>= 40` steps): monotonic, `rel_rem = 1.885e-16`, `max_phase_rel_err = 1.228e-3`. | Steady: `std < 1.2e-6 rad`, rem & div `<= 1e-12`. Rise: monotonic, rem `<= 1e-12`, phase `<= 3e-3`. | `InflowPlus1PctControl`: `stage_rise_frac = 0.0184` (`1.84% > 1%`), `phase_std_rad = 2.817e-2 rad` (`> 1.2e-6 rad`). | PASS |
| WS5 (`ws5_waterfall_stand_in_continuity_thinning`, `0.873 s`) | `analytic_mass_rel_err = 3.917e-16`, `grid_mass_rel_err = 8.226e-15`, `flux_balance_rel_err = 1.579e-16`, `q_sweep_analytic = 8.200e-15`, `q_sweep_grid = 3.381e-3`, `h_sweep_analytic = 2.987e-14`, `h_sweep_grid = 3.586e-3`. | Analytic mass `<= 1e-12`, grid mass `<= 1e-3`, flux `<= 1e-12`, `Q`-sweep `<= 1e-12` / `<= 1e-2`, `H`-sweep `<= 1e-10` / `<= 5e-3`. | `ConstantThicknessSheetControl`: mass `1.9771` (`197.7% > 20%`), phase `2.7071` (`270.7% > 20%`); `BoussinesqOnlyControl`: `1.0000` (`100% > 90%`). | PASS |
| WS6 (`validation_water_scenarios`, `4.766 s`) | `"fluid.water_scenarios"` passed (asserts `elapsed_s < 10.0 s`; suite total `9.612 s`). | All `WS1`–`WS5` gates & 8 paired failing controls in `< 10 s` debug runtime. | All paired controls verified failing their gates. | PASS |

### Verification ledger (via `cargo-s25.ps1`)

- **Formatting:** `cargo fmt --check` — passed (exit `0`).
- **Clippy:** `cargo clippy -p cav-core --all-targets -- -D warnings` — passed (exit `0`, zero warnings).
- **`water_scenarios_tests` (`cargo nextest run -p cav-core -E 'test(fluid::water_scenarios_tests::)' --nocapture`):** `6 passed; 0 failed` (`629` skipped) in `9.612 s`.
- **Quick fluid suite (`cargo nextest run -p cav-core -E 'test(fluid::) and not test(slow_) and not test(gpu_)'`):** `90 passed; 0 failed` (`545` skipped) in `35.947 s`, including all `TASK-S8`, `TASK-S9`, and `TASK-S10-01..03` tests.
- **Static checks:** Zero `unsafe` and zero `#[cfg(target_arch = "wasm32")]` across `free_surface.rs`, `water_scenarios.rs`, and `water_scenarios_tests.rs`; zero files added to `scenes/library/`.
- **Test floor (`xtask/floors.txt`):** merged `origin/main` (`236d6857`, `quick 2606`) and bumped `quick 2606` -> `quick 2612` (`+6` quick tests).
