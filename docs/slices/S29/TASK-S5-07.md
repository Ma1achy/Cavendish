# TASK-S5-07 report: analytic bodies by exact 1-D integrals

The record with the numbers is `docs/slices/S29.md` §7 (TASK-S5-07). This is the short report.

**Done.** `cav_core::analytic` (Carlson's `R_F`, `R_D`, `R_C` and the AGM; jets; graded Gauss order 12;
the ellipsoid, ring, rod, polygon sheet, disc and annulus, and revolved solids with their exact moments
and rounding class), `cav_core::voxel::revolved` (the voxel shapes that draw them), the schema
(`ShapeKind::{Cone, Torus, Ring, Rod, Sheet, Disc}`; `Sphere`, `Ellipsoid`, `Cylinder` read `Exact`), the
read (`ExactBody::analytic`, the probe, the weight), 116 fixtures at 50 digits
(`scripts/analytic_fixtures.py`), the oracles and their control arms, ARCHITECTURE, `a-source.md`,
`a-shape.md`.

**Tiers run here (CPU, no GPU):** `cargo test -p cav-core analytic` 22 passed (2 ignored diagnostics);
`cargo test -p cav-sim --test analytic_bodies` 6 passed; clippy `-D warnings` clean on `cav-core`,
`cav-sim`, `cav-engine`, `cav-render`, `cav-validate`; `cargo fmt` clean. `cargo xtask quick` cannot
run in this container (winit does not build for it, so clippy of `cav-app` fails before any test);
`cav-app` was edited by one match arm in `icons.rs` and could not be compiled here.

**Failing here and on `origin/main` alike** (checked in a clean worktree of `origin/main`): cav-core
`c3b_s_far_cells_are_within_their_terms`, `c3b_s_ledger_is_not_vacuous` ("torus cell 0: the fixture
is stale"), `the_linear_kernel_s_far_slope`; cav-sim `the_s1_scene_files_are_their_builders`,
`folders_save_and_cost_nothing_unused`, `validation_zero_offsets_are_the_old_schedule`. They hold
numbers made on another platform's maths library.

**For the coordinator on the owner's PC:**
1. `cargo xtask quick` (the part blocked here: `cav-app` clippy and its tests).
2. `cargo xtask validate --report --against <the previous slice's tag>`: two new cases,
   `analytic.bodies_are_their_50_digit_references` (cav-core) and `analytic.sphere_is_its_shell_theorem`
   (cav-sim). Check the report's diff.
3. `cargo xtask gpu` is not touched by this task; `cargo xtask demo S29` and its `analytic.png` /
   `analytic.svg` belong to TASK-S29-07, which should place the nine kinds of
   `cav-sim/tests/analytic_bodies.rs::kinds` beside their voxel versions. Look at a `Cone`, `Torus`,
   `Ring`, `Rod`, `Sheet` and `Disc` drawn as voxels (the thin four one pitch thick) and with `draw mesh`
   (`body_draw::surface`), which this session could not see.

**Missed or moved (nothing moved silently):** the thin-rod limit within 1e-14 (B2) cannot hold; the
oriented rod's digits within 1e-7 of its line; a point on a body's own surface to about 1e-11; the
hand-over's direction blindness. Each is in S29 §7 and the first and last are questions in
`plan/PROGRESS.md`.
