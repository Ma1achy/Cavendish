# TASK-S7-08 report: lattice moments

Branch `task/TASK-S7-08`. Record: `docs/slices/S7.md` §7, "TASK-S7-08".

## Built
- `cav-core::voxel::lattice`: `LatticeSums` (exact `i128` sums of one set of leaves: samples, first,
  second ×3 and third ×3 raw moments in half cells from the grid corner; `+` is exact, so any order
  and any thread split gives the same integers), `LatticeMoments` (per material, from a tree),
  `MassProperties::of_tree` (mass, centre, inertia, principal frame; lattice path for sampled trees,
  `VoxTree::body()` for cut or shared-cell trees, said by `MassSource`), `Principal::of` (fixed-order
  cyclic Jacobi, ascending, right-handed, fixed sign rule, `+ − × ÷ √` only) with `matrix`,
  `rotation` (quaternion) and `tensor`.
- `VoxTree::build_with_unit` (and `_within`): a subset of a parent's leaves takes the parent's
  `unit` bit for bit. `build` now shares one internal builder with it.
- Tests: `cav-core/src/voxel/lattice_tests.rs` (M1, Jacobi, refusals; plus a `slow_` 10⁶-leaf case),
  `cav-sim/tests/rigid_mass.rs` (M2, M3). Docs: ARCHITECTURE rows, `a-voxel-body.md` section.

## Results
All pass; numbers are in S7.md §7. Highlights: the sums equal a per-cell enumeration as integers for
40 trees; M2b order 2.03 and 2.06; M3 worst difference from `body()` 3.8e-16 (limit 1e-13);
all controls live.

## Deviations and calls
See S7.md §7: the denominator is 3 (half-cell units), central third moments are not made (overflow,
unneeded), a multi-weight body's mass is a fixed-order `f64` sum, M1's 10⁶-leaf case is a `slow_`
test, and 1,000 leaf orders run for trees up to 2,000 leaves (fewer above, by cost).
`tests.rs` had `shapes` made `pub(super)` so `lattice_tests` reuses its 25 shapes (one word changed).

## For the coordinator
No gpu test and no picture. Run `cargo xtask quick` and, for the slow tier,
`cargo test -p cav-core --lib slow_lattice`. `cargo xtask validate`/`oracle` were not run (no
validation case was added or changed; this task changes no read).

## Tiers run here
- `cargo clippy -p cav-core -p cav-sim --all-targets -- -D warnings`: clean; `cargo fmt`: clean.
- `cargo nextest` on cav-core and cav-sim (no `slow_`/`gpu_`): 434 of 440 pass. The 6 failures
  fail identically on `origin/main` (checked in a worktree), so they are pre-existing (Linux
  platform sin/cos or scene-file differences): `the_linear_kernel_s_far_slope`,
  `validation_c3b_s_far_cells_are_within_their_terms`, `validation_c3b_s_ledger_is_not_vacuous`,
  `folders_save_and_cost_nothing_unused`, `the_s1_scene_files_are_their_builders`,
  `validation_zero_offsets_are_the_old_schedule`. Not changed.
- `cargo xtask quick` as a whole did not finish here: workspace clippy fails compiling `winit`
  on this box (no X11/Wayland dev packages in the apt index: `libudev-dev`, `libasound2-dev`
  not found), and pyright reports 4 errors in `python/tests/test_figures.py` (numpy typing; file
  untouched). Both are environment, not this change.

## Open
Nothing blocks. S7-01 and S7-02 can use `MassProperties::of_tree`, `Principal::rotation`.
