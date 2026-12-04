# TASK-S25-31 report: the walk camera on the shared ray query's sweep

Branch `task/TASK-S25-31`. Notes: `docs/slices/S25.md` §7.32.

## Done
- `cav_core::voxel::ray::Occupancy::overlapping(min, max)` (top-down in `z`, breaking out of
  `cells_under` at `MAX_SWEEP_CELLS`) and `highest_overlapping(min, max)` (top-down pruning, never
  truncated by `MAX_SWEEP_CELLS`, zero allocation). `cells_under` looks a brick up once a
  sub-block, not once a cell (the pick and the sweep are about 5–10× cheaper on a dense region;
  same cells, E8 unchanged). Non-finite / infinite / huge coordinates are guarded (`0.0 * INFINITY`
  avoided and cell bounds clamped to `±MAX_CELL`).
- `walk::Occupancy` gains `voxels(region)`; the `Walker` sweeps its box's **leading face** through
  the ray query's occupancy for the world's voxels (`Near::clip_voxels`: `half[axis] = 0`, shrunk
  by `EPS` across the move and started `EPS` — or one ulp at planet offsets — behind the leading
  face so trailing walls never pin a walk away while sub-`EPS` coasting still clips; subdivided
  when `Cast::stopped` hits `MAX_SWEEP_CELLS`), and asks `highest_overlapping` for what it is
  inside and what lifts it out. Boxes stay boxes (floor, room, net, bodies, spheres, and any
  millimetre-pitch world piece past `MAX_COVER_CELLS`).
- S20's `SceneOccupancy` is retired: `cav-app/src/occupancy.rs` has `Matter`, whose `world_region`
  makes the world's cells from the spec up to `MAX_COVER_CELLS` (`64³`) finest cells per region and
  hands finer pieces past the cap to `solids` on the exact finest lattice (`voxel = pitch`).
- `docs/ARCHITECTURE.md`, `docs/extending/something-the-camera-collides-with.md` and
  `plan/IDEAS.md` describe `Matter`, the leading-face sweep, the fine-pitch cap, and the current
  scope limits (`WorldSpec::base` omitted, zero-density carvings solid, `pose.rotation` ignored).

## Criteria and results (written first; `docs/slices/S25.md` §7.32)
- Ten scripted walks (town, a world box, a room) against a fixture made from S20's own code at
  `d825c9e`: 336 samples, **0 m apart**; control (the voxels taken away) is more than 0.1 m off.
- The walker's own ten tasks, boxes against cells: worst frame **0.00e0**; controls: cells cleared
  (falls for ever), a wall moved a cell (stops a cell later). Mixed `solids` + `voxels` tie-break,
  sub-`EPS` coasting / grazing, `(EPS/2, EPS]` resting walk-away, `2²⁴` m offset, `MAX_SWEEP_CELLS`
  subdivision, and `MIN_PITCH = 1` mm worlds all tested with failing controls.
- `overlapping` and `highest_overlapping` against a brute force over 5,000 boxes, with cleared-bit
  and `> MAX_SWEEP_CELLS` controls.
- All `s20` tests, `walk` and `occupancy` unit tests, and the `cav-core` ray tests pass.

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
