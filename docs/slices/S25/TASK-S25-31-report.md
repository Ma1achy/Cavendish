# TASK-S25-31 report: the walk camera on the shared ray query's sweep

Branch `task/TASK-S25-31`. Notes: `docs/slices/S25.md` §7.31.

## Done
- `cav_core::voxel::ray::Occupancy::overlapping(min, max)`: the occupied cells whose open interior
  meets an open box. `cells_under` looks a brick up once a sub-block, not once a cell (the pick and
  the sweep are about 10× cheaper on a dense region; same cells, E8 unchanged).
- `walk::Occupancy` gains `voxels(region)`; the `Walker` sweeps its box through the ray query's
  occupancy for the world's voxels (`Near::clip_voxels`), and asks `overlapping` for what it is
  inside and what lifts it out. Boxes stay boxes (floor, room, net, bodies, spheres).
- S20's `SceneOccupancy` is retired: `cav-app/src/occupancy.rs` has `Matter`, whose `cover` makes
  the world's cells from the spec for the region of the move, with the same two formulas as before.
- `docs/ARCHITECTURE.md`, `docs/extending/something-the-camera-collides-with.md` (and the extending
  index and `plan/IDEAS.md`'s one reference) say `Matter`, the two kinds of answer (boxes, cells) and
  the tests that hold it.

## Criteria and results (written first; `docs/slices/S25.md` §7.31)
- Ten scripted walks (town, a world box, a room) against a fixture made from S20's own code at
  `d825c9e`: 336 samples, **0 m apart**; control (the voxels taken away) is more than 0.1 m off.
- The walker's own ten tasks, boxes against cells: worst frame **1.5e-16**; controls: cells cleared
  (falls for ever), a wall moved a cell (stops a cell later). The world's clip broken fails the test.
- `overlapping` against a brute force over 5,000 boxes, with a cleared-bit control.
- All 40 `s20` tests, `walk` and `occupancy` unit tests, and the `cav-core` ray tests pass.

## Cost
`slow_a_walker_step_in_town_is_timed`, release, this machine: S20's code 9.3 µs, now 47 to 56 µs
(S20's budget 50 µs; gate 500 µs). Debug 324 µs (was 15.6; gate 5,000). Ideas to bring it down are in
`plan/IDEAS.md`.

## For the coordinator
- No gpu test or picture: nothing this task changed is drawn.
- `cav-app` does not compile on Linux without a winit backend feature (`x11`, `wayland`); the
  builder added them to `crates/cav-app/Cargo.toml` and `Cargo.lock` locally and did not commit them.
- Two editor tests fail in this Linux container (`a_held_session_while_playing_is_one_undo`,
  `a_held_nudge_is_one_undo_and_esc_cancels_it`): they fail the same way on `d825c9e` (before this task), so they are not this task's.
- `cargo xtask quick` here: fmt and clippy (workspace, `-D warnings`) pass; it stops at pyright (four
  typing errors in `python/tests/test_figures.py` against this box's numpy stubs; no Python touched).
- `cargo test -p cav-core -p cav-app -p cav-engine --no-fail-fast`: besides the two editor tests,
  `cav-core` has three failures (`the_linear_kernel_s_far_slope`, `validation_c3b_s_far_cells_are_within_their_terms`,
  `validation_c3b_s_ledger_is_not_vacuous`: the platform's sin/cos) that fail the same way on `d825c9e`,
  and `cav-app`'s `gpu_ui` binary has four `gpu_*` tests that need a GPU (not run here). Everything else passes.
