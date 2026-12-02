# TASK-S6-06 report: shapes from 2-D profiles

Branch `task/TASK-S6-06` (also pushed to `claude/task-s6-06-shapes-030ycp`). Full record, criteria and
numbers: `docs/slices/S29.md` §7, "TASK-S6-06". Recipe: `docs/extending/a-shape.md`, "A shape from a
2-D profile". Architecture row added. Ideas not done: `plan/IDEAS.md`, "From TASK-S6-06".

## What is built
- `cav-core::voxel::profiled`: `Profile` (outline plus up to 64 holes; polygon, circle, rounded
  rectangle, flattened closed Catmull–Rom), `Extruded`, `Lathe` (revolve, whole turn or a wedge),
  `Swept` (parallel-transport frames, mitre at each bend, up to 512 segments). Each is a `Shape`
  (`contains`, conservative `cover`) with closed-form volume, centroid and second moments from the
  profile's moments (Green's theorem, Gauss–Legendre on edges and arcs).
- `cav-sim`: `ProfileSpec`, `OutlineSpec`, `SweepPath` (`profile.rs`); `ShapeKind::{Extrude, Revolve,
  Sweep}`; validation with refusals in words naming the field (open, zero area, self-crossing or
  folded outline with the two edges, hole outside/touching/inside another, bend over a right angle,
  profile too big for a bend, path near itself, angle outside (0, 1], profile crossing the axis).
- The three solids are in `voxel::tests::shapes()`, so every generic shape test (conservative cover,
  tree = raster, merged = unmerged, mass is the spec's, volume and inertia against the closed forms)
  runs on an extruded L and a revolved vase on each axis and a bent pipe.

## Exit B1 (criteria and measurements: S29.md §7)
- Extruded square = `Cuboid` leaf for leaf: yes, three pitches; control differs.
- Revolved rectangle = `Cylinder`: **0 differing leaves** over 3 axes × 3 pitches (surface cells
  listed: none).
- Revolved circle → Pappus: order **1.47** (RMS over 8 shifted grids, a/4 … a/64). **The single
  centred grid's order is 0.61 and misses the mark**: lattice counts are noisy, one grid's error can be
  luckily small. Recorded as such; every single-grid error is inside the first-order envelope.
- Swept circle, straight path = `Cylinder`: yes on x, y and z; control (path 8 cm short) differs.
- Control: the circle with coordinates swapped (the wrong axis) misses Pappus by > 50 %.

## Not done, and why (also in S29.md §7 and IDEAS)
1. `twist` on `Sweep` (a screw, not a prism: the closed forms and mitres no longer hold).
2. `Sweep.path` is the sweep's own `SweepPath`, not an S6 `Path` (TASK-S6-10's is not in `main`).
3. Exact skins for cut cells and `Exact` for an extruded polygon: refused in words for the three kinds
   (a triangulator with holes is missing). So is `draw mesh` (`body_draw::surface` refuses in words).

## What the coordinator must run on the owner's PC
- `cargo xtask quick` (not fully run here: see below), `cargo xtask oracle`, `cargo xtask gpu` (nothing
  of this task needs the GPU, but `cav-app` must be built there: it does not compile in this Linux
  container because `winit` has no backend feature in this workspace, so **`cav-app` and `cav-render`
  were not compiled here**; the new `ShapeKind` arms are in `cav-sim` only and `cav-app`'s icon match
  has a wildcard, but run `cargo clippy --workspace --all-targets` there).
- `cargo xtask validate --report`: no validation case was added (the tests are plain `#[test]`s), so
  the report should not change; check the diff is empty.
- Pictures (not made): `profiles.png` for the S29 demo (TASK-S29-07), from
  `docs/slices/S29/scenes/profiles.ron` (written by the ignored test `write_the_profiles_scene`),
  `draw voxels` only (no mesh drawing for these kinds).

## Tests run here
`cargo nextest` quick filter, workspace without `cav-app` (not buildable here): 727 run, 720 pass. Clippy `-D warnings` clean on the same set; `cargo xtask quick` itself fails here on `cav-app` (winit) and on pyright in `python/tests/test_figures.py` (numpy typing, not touched). The recipes check passes.

## Pre-existing failures here (same on `origin/main`)
Also `dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`, `read::tests::validation_zero_offsets_are_the_old_schedule`, `polyhedral::linear::tests::the_linear_kernel_s_far_slope` (platform maths). And:
`voxel::cut::tests::validation_c3b_s_far_cells_are_within_their_terms` and
`validation_c3b_s_ledger_is_not_vacuous` ("torus cell 0: the fixture is stale").

## Calls worth a second look
Order of Pappus measured on shift-averaged RMS (above); `Lathe` takes a square root in `contains`;
`angle` in turns (`x-unit: turn`); a hole checked against its outline by flattened arcs (16 chords a
quarter turn); a sweep refuses a bend over 90° rather than mitring it; the polygon cover is linear in
its corners (no edge bin).
