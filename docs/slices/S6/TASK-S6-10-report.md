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
- **Refusals in words:** a jump at a joint (path, time, gap in metres, body); a repeat that does not
  close; a frame that is no body; a circle of frames; a frame under a `Sum`, `Mirror` or `Scale`.
- **Everywhere a body is placed asks `Poses`** (`SceneSpec::poses()`): read, bundle, probe, views,
  periodogram combs, drawing, camera, inspector, gizmo, occupancy, paper figure.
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
`In` under `Sum`, `Mirror` or `Scale` is refused; a frame's turn is not checked at a joint; `Poses` is no
longer `Copy`. Details: S6.md §7, "Where the plan and the criteria were not followed as written".

## Not run here / pre-existing

Quick tier: 926 of 936 pass; the failures left are pre-existing on `origin/main` (sin/cos on Linux, two
`cav-app` session tests, pyright numpy stubs). `cav-app` needs a winit x11/wayland feature to build on
Linux; I used a local, uncommitted tweak. No GPU, demo, `validate`, `slow` or `oracle` run.

## For the coordinator on the GPU PC

1. `cargo xtask gpu`: existing goldens and the `cav`/MCP `gpu_*` tests must pass unchanged (drawn paths
   now go through `Poses`); report, do not move a bar, if one differs.
2. Pictures: a train on a `Pass` with a walker `In` it on `Waypoints` with dwells (kinks at the train's
   and the walker's stops); a `Path` of each curve kind at 2 m/s.
3. `cargo xtask validate --report --against s5-the-world-octree`; no case should move.
4. `cargo xtask quick`, `slow`, `oracle`.
5. If TASK-S6-12 merges first: `Motion::position` takes `Time`, `breaks` returns `Time`; adapt
   `motion_tree.rs` (`Node::Plain` calls) on merge.
