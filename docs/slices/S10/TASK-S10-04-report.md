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
