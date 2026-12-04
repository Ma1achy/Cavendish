# TASK-S6-10 — motion trees: report

Branch `task/TASK-S6-10` (also pushed as `claude/task-s6-10-motion-trees-h33xqh`), from `main` at
`a61bf93`. Built on a cloud session (Linux, CPU only). The full record, with the numbers, is
`docs/slices/S6.md` §7 under "TASK-S6-10"; this file is the short form.

## What was built

A motion is a tree, written in the scene file as data (`docs/slices/S6.md` §2):

- **Primitives:** `Path` (polyline with rounded corner arcs, Catmull–Rom, Bézier; walked by arc length
  at a speed with a ramp), `Waypoints` (stops with dwells), `Keys` (keyframes: step, linear, cubic);
  the seven closed forms are leaves with their bytes unchanged.
- **Combinators:** `Sum`, `Sequence` (over windows, joints checked to 1 nm), `Repeat`, `Warp` (a clock
  mapped by a rate and offset, or eased in a window), `Reverse`, `Mirror`, `Scale`, `In` (another
  body's frame: a person walking on a train).
- **Derived through the tree:** kinks (`breaks`), period, frequency and quickest part, so the read's
  quadrature cuts and the drawn path are exact; a kink that is not listed fails a test (M2).
- **Time:** Every node evaluates at `cav_core::time::Time` and lists `Time` kinks (`Time::rem` for
  `Repeat`, integer span scaling + Dekker `two_product` + exact `i128` `divide_time` for `Warp`,
  `(-t).add_exact(2·about)` for `Reverse`, exact `i128` `try_copy_of` and `Time::from_periods` for repeat
  seams), held to the bit across `N = 1..10¹⁰` periods in `time_without_limit.rs` (including kink-cut
  `Repeat`s, non-power-of-two dyadic rates `1.5` and `3.0`, and `Reverse`).
- **Refusals in words:** a jump at a joint (path, time, gap in world metres under `Scale`, site
  `gravity`, body); a repeat that does not close or has more than `MAX_BREAKS` kinks (saturated for
  nested and sub-nanosecond repeats); subnormal separations/normals; a frame that is no body; a circle
  of frames; a frame under a `Sum`, `Mirror`, `Scale`, `Warp`, `Repeat` or `Reverse`.
- **Everywhere a body is placed asks `Poses`** (`SceneSpec::poses()`, `Poses::of(scene, n)`): read,
  forward contribution cache keys, bundle, probe, views (`leaf_phases_of` / `leaf_phase_of`),
  periodogram combs, drawing, camera, inspector, gizmo, occupancy, paper figure; `Poses` evaluates
  frame DAGs bottom-up in `O(bodies)` time and bounded stack.
- **Every surface:** panel (kind choosers start valid at any depth; `+` adds a valid next point, stop,
  key or piece), console, CLI and MCP all edit a tree by path; bounded (depth 16, 256 nodes, 4,096
  points, 100,000 kinks a body).

## Tests (all with control arms; numbers in S6.md §7)

M1 `composed_motions_equal_their_closed_forms`, M2 `every_kink_of_a_composed_motion_is_listed` and
`the_read_of_a_shot_spanning_a_kink_is_cut_at_it`, M3 `a_discontinuous_motion_is_refused_in_words`,
M4 `paths_go_at_their_speed`, M5 `a_walk_on_a_moving_train`, M6 the period and drawn-path tests, M7 the
nested get/set and caps test, the widget test, and one block each for console, CLI and MCP. All pass here.

## Calls worth a second look

`Warp` takes a `TimeMap` (rate/offset, or eased in a window); `Path` has a `ramp`; `Sequence` pieces see
the scene's clock and the body holds after the last; a `Repeat` must close and always lists its seam;
`In` under `Sum`, `Mirror`, `Scale`, `Warp`, `Repeat` or `Reverse` is refused; a frame's turn is not
checked at a joint; `Poses` is no longer `Copy`. Details: S6.md §7, "Where the plan and the criteria
were not followed as written".

## Checks run (build PC, Windows)

`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
`python scripts/style_check.py`, and the unit/integration test suites of `cav-core`, `cav-sim`,
`cav-engine`, `cav-render`, `cav-app` and `xtask` pass cleanly after merging `origin/main` and
answering both rounds of review on PR #334.

## Remaining GPU / web / oracle tiers on the coordinator's run

1. `cargo xtask quick` (confirm `xtask/floors.txt`, pyright, style, and recipe checks).
2. `cargo xtask gpu`: existing goldens (`turned-box-60.png` included) and the `cav`/MCP `gpu_*` tests
   with drawn paths through `Poses`.
3. `cargo xtask web`: C8 `web_equivalence` in Node/wasm with `periodic-laws`'s `Path`, `Repeat` of
   cubic `Keys`, and eased `Warp`.
4. `cargo xtask slow`, `cargo xtask oracle`, and `cargo xtask validate --report --against s5-the-world-octree`.
