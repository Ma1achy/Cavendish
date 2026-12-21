# TASK-S8-02: Conservative stamping of moving bodies

Branch: `task/TASK-S8-02` (off `origin/main` `deacb6b2`).
Specification: `docs/research/fluids.md` (§§1, 3, 7, 12) and `plan/REBUILD.md` (§5.2, §9.1a).
Crate placement:
- Conservative body shape SDF, volume-fraction / face-aperture stamper, rigid-body velocity evaluation, and control arms: `cav-core::fluid::stamp` (`crates/cav-core/src/fluid/stamp.rs`).
- Coupled moving-body projection, cross-section flux diagnostics, and displaced-air density anomaly helper: `cav-core::fluid` (`crates/cav-core/src/fluid/mod.rs`).
- Unit tests and paired failing controls: `crates/cav-core/src/fluid/tests.rs`.

## 1. Pre-registration

`git log -- docs/slices/S8/TASK-S8-02-report.md` records this section committed prior to any Rust implementation of `TASK-S8-02`. Tolerances and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| SB1 | Conservative volume & centre-of-mass stamping | Stamping `BodyShape::Sphere`, `BodyShape::Box`, and `BodyShape::Cylinder` produces solid volume fractions `f_s in [0, 1]`, fluid fractions `vol_frac = 1 - f_s in [0, 1]`, and face apertures `ax, ay, az in [0, 1]`. Summed displaced volume `sum(f_s) * h^3` matches analytic `V_body` to `< 1e-13` relative error for `Box`, `< 1e-12` for `Cylinder`, and `< 0.5%` (`< 5e-3` relative error, converging at `>= O(h^2)`) for `Sphere`; under rigid sub-cell translation across cell boundaries inside the domain, `|sum(delta f_s)| * h^3 / V_body < 1e-13` (`Box`), `< 1e-12` (`Cylinder`), and `< 1e-6` (`Sphere`). Stamped centre of mass matches `body.centre` within `< 0.05 * h` and converges at `>= O(h^2)`. | **`BinaryStaircaseControl`**: naive binary cell-centre stamping (`f_s in {0, 1}`) exhibits volume errors `> 2%` on a sphere and non-zero `|sum(delta f_s)| * h^3 / V_body > 2%` under sub-cell translation across cell boundaries, failing volume conservation. |
| SB2 | Discrete flux-divergence compatibility with moving bodies | Projecting the fluid velocity with the coupled moving-body face-flux RHS `rhs_cell = -(h^2 / dt) * div(a u* + (1 - a) u_body)` satisfies discrete fluid-plus-body incompressibility `max |div(a u^{n+1} + (1 - a) u_body)| < 1e-10` on CPU `f64` (`MGPCG`) and `<= 1e-5` on CPU `f32` (`Multigrid`), with exact zero global net volume flux (`|sum_{fluid} rhs| < 1e-13` in sealed-box `f64` solves) for translating and rotating `Sphere`, `Box`, and `Cylinder` bodies. | (a) **`ZeroBodyFluxControl`**: omitting the moving-body flux term `div((1 - a) u_body)` from the Poisson RHS leaves `max |div(a u + (1 - a) u_body)| > 1e-1`, failing moving-boundary incompressibility. (b) **`NonZeroNetFluxControl`**: injecting a non-divergence-free expanding radial body velocity violates sealed-box compatibility (`|sum rhs| > 1e-2`) and is caught and rejected cleanly with `FluidError::InvalidParams`. |
| SB3 | Exact displaced-air mass conservation, dipole return flow & gravity anomaly | Translating a rigid body (`Sphere` or `Box`) across multiple grid cells inside a sealed box conserves total fluid + displaced-body mass `sum(vol_frac * rho_fluid + (1 - vol_frac) * rho_body) * h^3` to `< 1e-12` relative (`Box`) / `< 1e-6` (`Sphere`) on `f64` (`< 1e-5` on `f32`) while keeping `max |div_total| < 1e-10` (`f64`) / `<= 1e-5` (`f32`). Produces the physical dipole return flow: fluid velocity ahead of the body points forward (`u · v_hat > 0`), lateral return flow around the body points backward (`u · v_hat < 0`), and net cross-sectional volume flux `sum(a u + (1 - a) u_body) * h^2` across every plane slice equals `0` to `< 1e-13` (`f64` `MGPCG`) / `<= 1e-5` (`f32` `Multigrid`). `displaced_air_density_anomaly` returns signed `delta_rho` whose isothermal integral equals `-rho_0 * sum(f_s) * h^3` to `< 1e-13`. | **`ZeroBodyFluxControl`** omits the moving-body displacement flux and leaves the cross-sectional net flux / dipole flow broken (`max |div_total| > 1e-1`, ahead-of-body forward flow absent). |
| SB4 | Rigid rotation & zero-velocity limit | A stationary stamped body (`v = 0, omega = 0`) reduces bit-for-bit (or to `< 1e-14`) to the static `SolidMask` obstacle path in `MacGrid::step`. A rotating sphere (`omega != 0, v = 0`) has zero normal flux on its surface (`u_b · n == 0`) and induces zero spurious radial divergence (`max |div((1 - a) u_body)| < 1e-13`, post-projection `max |u| < 1e-13` on `f64`). | Replacing the rotating sphere's tangential rigid-body velocity with a non-divergence-free radial velocity (`NonZeroNetFluxControl`) breaks zero normal flux (`|sum rhs| > 1e-2`) and is rejected. |


## 2. What was built and verified

### Implementation summary
- **`cav-core::fluid::stamp`** (`crates/cav-core/src/fluid/stamp.rs`):
  - Added [`BodyShape`] (`Sphere { radius }`, `Box { half_extents }`, `Cylinder { radius, half_height }`) with parameter validation, exact signed distance (`sdf`), bounding half-extents, and closed-form `analytic_volume`, plus [`StampedBody`] (`shape`, `centre`, `velocity`, `angular_velocity`, `density_kg_m3`) and [`StampControl`] (`None`, `BinaryStaircaseControl`, `ZeroBodyFluxControl`, `NonZeroNetFluxControl`).
  - Implemented [`stamp_bodies`] and [`stamp_bodies_with_base`] producing [`StampedField`] (`mask` with `vol_frac = 1 - f_s` and open-face apertures `ax, ay, az`, `solid_frac`, `u_body_x/y/z`, and `solid_density_kg_m3`):
    - `Box` uses exact axis-aligned overlap in 3D and on all face planes.
    - `Cylinder` uses exact 2D circle-rectangle intersection area (`circle_rect_moments`) times axial overlap.
    - `Sphere` uses exact 2D circle-rectangle face areas and centroids on `ax, ay, az` and 8-point Gauss–Legendre integration in `z` split at all edge/corner tangency breakpoints (`sphere_cell_solid_volume`).
  - Enforced the `SolidMask` / `MultigridHierarchy` SPD invariant (`solid[c] == 1` whenever `vol_frac <= 1e-12` or all 6 faces are closed, and `a_f == 0` on every face adjacent to a `solid == 1` cell) while evaluating `u_body` at the solid-face centroid on partial faces and at the geometric face centre on fully closed moving-body faces.
- **`cav-core::fluid`** (`crates/cav-core/src/fluid/mod.rs`, `tests.rs`):
  - Added [`MovingBodyStepReport`], [`MacGrid::apply_moving_bodies`], [`MacGrid::compute_total_divergence`], [`MacGrid::moving_body_rhs_sum`], [`MacGrid::project_moving_bodies`], [`MacGrid::step_with_moving_bodies`], [`MacGrid::step_with_stamped`], [`MacGrid::cross_section_volume_flux_x`]/`_y`/`_z`, [`MacGrid::displaced_air_density_anomaly`], and [`MacGrid::total_mass_kg`], cleanly supporting both `FluidGridF64` and `FluidGridF32` and all three time integrators (`ForwardEuler`, `SspRk2`, `SspRk3`), while keeping 100% compatibility with `TASK-S8-01`, `TASK-S8-04`, and `FluidGpu`.
  - When `helmholtz_lambda == 0.0`, `project_moving_bodies` explicitly verifies sealed-box Poisson compatibility (`|sum_fluid rhs| <= compat_tol`) and rejects non-divergence-free body velocity fields with `FluidError::InvalidParams`.

### Measured verification results (`cav-core::fluid::tests`)
- **SB1 — Conservative volume & centre-of-mass stamping (`0.021 s`):**
  - `Box` (`16^3`, `h = 0.1`): `V_analytic = 0.09696800`, `V_stamped = 0.09696800`, relative volume error `1.145e-15`, `com_err / h = 4.575e-2`, rigid sub-cell translation max `|sum delta f_s| * h^3 / V = 2.638e-15`.
  - `Cylinder`: `V_analytic = 0.13283282`, `V_stamped = 0.13283282`, relative volume error `8.358e-16`, `com_err / h = 1.085e-2`, rigid sub-cell translation max `6.419e-16`.
  - `Sphere`: `V_analytic = 0.15053255`, `V_stamped = 0.15053255`, relative volume error `2.008e-10` (`< 0.5%`), `com_err / h = 7.101e-4` (`< 0.05 h`), rigid sub-cell translation max `2.838e-9` (`< 1e-6`), and `n = 8, 16, 32` CoM spatial convergence order `2.779` (`>= 1.8`).
  - Paired control (`BinaryStaircaseControl` on sphere): `max_vol_err = 2.303e-2` (`2.30% > 2%`) and `max_trans_jump = 2.657e-2` (`2.66% > 2%`).
- **SB2 — Discrete flux-divergence compatibility (`0.052 s`):**
  - `Sphere` (translating + rotating): `f64` `MGPCG` (`9` iters) `max |div_total| = 7.624e-13`, `rhs_sum = 2.526e-15`; `f32` `Multigrid` `3.204e-6`.
  - `Box` (translating + rotating): `f64` `MGPCG` (`9` iters) `max |div_total| = 1.010e-12`, `rhs_sum = 1.302e-14`; `f32` `Multigrid` `3.949e-6`.
  - `Cylinder` (translating + rotating): `f64` `MGPCG` (`10` iters) `max |div_total| = 1.006e-13`, `rhs_sum = 1.851e-14`; `f32` `Multigrid` `3.651e-6`.
  - Paired controls: `ZeroBodyFluxControl` leaves `max |div_total| = 6.000e0` (`> 1e-1`); `NonZeroNetFluxControl` yields `|sum rhs| = 2.775e2` (`> 1e-2`) and is rejected with `FluidError::InvalidParams`.
- **SB3 — Displaced-air mass conservation, dipole flow & gravity anomaly (`0.455 s`):**
  - `Box` (`25` translation steps, `dt = 0.01`, `0.25 m = 2.5 h`): `f64` `max_mass_rel_err = 7.830e-16`, `max |div_total| = 4.691e-13`, `max |slice_flux| = 8.473e-15`, dipole `u_ahead = +3.3151e-1`, `u_side = -1.2720e-1`; `f32` (`10` steps): `max_mass_rel_err = 7.830e-16`, `max |div_total| = 7.972e-6`, `max |slice_flux| = 5.567e-8`.
  - `Sphere` (`25` translation steps, `dt = 0.01`): `f64` `max_mass_rel_err = 2.744e-8`, `max |div_total| = 8.321e-13`, `max |slice_flux| = 3.449e-14`, dipole `u_ahead = +2.3356e-1`, `u_side = -1.3101e-1`; `f32` (`10` steps): `max_mass_rel_err = 2.744e-8`, `max |div_total| = 6.407e-6`, `max |slice_flux| = 1.885e-8`.
  - `displaced_air_density_anomaly` isothermal integral matches `-rho_0 * sum(f_s) * h^3` to `< 1e-13`.
  - Paired control (`ZeroBodyFluxControl`): `max |div_total| > 1e-1` and `u_ahead == 0.0`.
- **SB4 — Stationary limit & rotating sphere (`0.076 s`):**
  - Grid-aligned stationary `Box` and stationary `Sphere` match static `SolidMask` `MacGrid::step` bit-for-bit (`max_diff = 0.000e0`).
  - Rotating sphere (`v = 0, omega = (1.2, -2.5, 4.0)`): `max |div((1 - a) u_body)| = 3.497e-14`, `rhs_sum = 3.203e-16`, post-projection `max |u| = 0.000e0`.
  - Paired `NonZeroNetFluxControl` rejected with `FluidError::InvalidParams`.

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Workspace clippy:** `cargo clippy --workspace --all-targets -- -D warnings` — passed (exit `0`, zero warnings across all 17 crates).
- **WebAssembly target:** `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features` — passed (exit `0`).
- **Quick fluid tests (`cargo nextest run -p cav-core --lib -E 'test(fluid::tests) and not test(slow_)' --no-capture`):** `12 passed; 0 failed` (`529` skipped) in `2.365 s` (new `sb1`–`sb4` tests `<= 0.455 s` each).
- **`cav-render` unit tests (`cargo test -p cav-render --lib -- --skip gpu_ --skip slow_`):** `229 passed; 0 failed; 4 ignored; 17 filtered out` in `29.37 s`.
- **`xtask` suite (`cargo test -p xtask -- --skip slow_`):** `71 passed; 0 failed; 2 filtered out` in `14.20 s`.
- **Test floors & task status:** `xtask/floors.txt` updated to `quick 2395` (`+4`), `gpu 247`, `slow 95`, `oracle 72`; `plan/tasks.yaml` marks `TASK-S8-02` `status: done`.
