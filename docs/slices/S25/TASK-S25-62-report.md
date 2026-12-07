# TASK-S25-62 report: 3D structure test scenes first (`LT-11`)

Branch `task/TASK-S25-62`. Full notes: `docs/slices/S25.md` §7.48. Design: `docs/research/lod-transitions.md` §11 (the owner's requirement of 6 Dec 2026: bridges, trees,
arches and overhangs keep their shape at every level). No GPU was available; nothing was drawn.

## What is in it
- **`Layer::Structure { material, kind, at }`** in the recipe (`cav-core/src/recipe/structures.rs`): bridge (20 × 8 × 1 m deck, 3 m clearance, 1 m piers, 0.1 m posts every metre, 0.1 m rail),
  tree (trunk r 0.4 m, ten 0.1 m branches, canopy of 0.6 m clumps keyed by the seed), arch (ring 0.8 m, 6 m span, 2 m deep), overhang (cliff and a 1.5 m slab 3 m out over a 4.5 m cave),
  wall 0.3 m, pole 0.1 m, wire 0.1 m. Integer hashes and exactly rounded operations only (the transcendental scan covers the file); chunks equal the raster oracle; canonical bytes (layer tag 2);
  file form `LayerSpec::Structure`; `RECIPE_VERSION` unchanged.
- **`dev::thin3d`** (`scenes/dev/thin3d.ron`, in the library): the seven in a row on ground at 10 cm. **`structures::plaza_layers`** is the same row for the 3D town's plaza (`TASK-S25-53` has not
  landed: a test puts the row into today's `town`, building 3 and every piece unchanged; `-53` calls it with its plaza's corner).
- **CPU fixtures and measures** (`cav-sim/src/world/structures.rs`): each structure voxelised by the world's generator at 0.1 m on a 1 m ground; the four rules (height field, majority, any-cover, fraction + iso 0.5);
  exact Euclidean thickness; the true two-sided `E` per level (whole scene, and the feature's own with the ground excluded); air kept; recall; `Fixture::lt11`.
- **Walk camera**: collision boxes per structure (`Structure::boxes`) in `cav-app/src/occupancy.rs`, gaps open; a walker lands on the bridge's deck and stands under it.
- Docs: `docs/ARCHITECTURE.md`, `docs/extending/a-world-recipe.md` (a new structure, and the fixtures), `docs/slices/S25.md` §7.48.

## Criteria (written before measuring) and results
`LT-11`: at every level whose cell is at most a third of the gap, ≥ 95 % of the gap's air stays air **and** (recall ≥ 0.5 **or** the node's own `E` ≥ 0.8 × the feature's thickness); a scene without a gap has the
second check at every level.

| | 0.2 m | 0.4 m | 0.8 m | 1.6 m |
|---|---|---|---|---|
| bridge: air kept / recall / own E | 100 % / 1.00 / 0.10 | 100 % / 0.97 / 0.25 | 99 % / 0.84 / 0.39 | (92 % / 0.05 / 1.10, past gap/3) |
| arch ring: air / recall / own E | 100 % / 0.99 / 0.10 | 100 % / 0.88 / 0.10 | (beyond) | (beyond) |
| overhang slab: air / recall / own E | 100 % / 1.00 / 0.10 | 99 % / 0.96 / 0.18 | 99 % / 0.91 / 0.30 | (92 % / 0.35 / 1.30) |
| wall 0.3 m: recall / own E | 0.98 / 0.10 | 0.10 / 0.30 | 0.08 / 0.30 | 0.05 / 0.30 |
| pole 0.1 m, wire 0.1 m: recall / own E | 0.00 / 0.10 | 0.00 / 0.10 | 0.00 / 0.10 | 0.00 / 0.10 |
| tree trunk 0.8 m: recall / own E | 1.00 / 0.00 | 1.00 / 0.10 | 0.51 / 0.18 | 0.05 / 0.65 |

`LT-11` passes at all 17 applicable levels with the fraction field at lift 0; the fixture reproduces the research's bridge (100/100/99/92 % air kept). The wall, pole and wire are kept by their node's `E`, not by the shape.
**Controls** (all fail as required): the feature deleted — gap kept (≥ 99 %) and recall **0.00** at 0.2–0.8 m on all seven, own `E` under 0.8 t; the height field — 0 % of the gap kept at every applicable level;
a node that drops the feature with `E` = 0.1 × cell — fails the check at every level where that is under 0.8 t (all four levels for five scenes, 0.2 and 0.4 m for the pole and wire); any-cover fails the bridge's
gap at 0.4 m (93 %), majority the cave at 0.4 m (90 %). Further controls: the thickness against a brute-force distance (and a max-norm control that differs); the fixture's digest moves with one cell of lift;
the tree's silhouette (height field E > 2 m, volume > 3×; any-cover swells ≥ 1.2×); the collision boxes hold all the matter and keep the gaps.

## Finding for the owner / `-57` (not moved)
The verdicts depend on **where the scene sits against the cell faces**. Every structure raised by 0 to 15 fine cells in z (x and y are not swept): at lift 0, the audit's alignment, `LT-11` passes everywhere;
at the other lifts the failing set is exactly the bridge at 0.8 m (gap air kept 93.1 % at lifts 3 and 11) and **the tree's trunk at 0.8 m** (recall 0.485 to 0.494, own `E` 0.18 m against 0.64 m,
at lifts 5, 6, 7, 13, 14, 15). So "passes at all 17 applicable levels" holds at lift 0 only. `LT-11` as worded needs `-57`'s QEF placement to empty that set, or to say "at the audit's alignment".
Recorded as measured (`slow_the_alignment_sweep_is_recorded_for_every_structure`), criterion untouched.

## Tests
New: 6 in `cav-core` recipe tests (structure parts and air, canopy keyed by the seed, bytes and hash, chunks = oracle, collision boxes, the transcendental scan now covers `structures.rs`), 10 in
`cav-sim` `structures` (2 quick, 7 `slow_`, 1 plaza), 1 in `cav-app` (`a_recipe_bridge_is_walked_over_and_under`). `cargo fmt`, `cargo clippy --workspace --exclude cav-app --all-targets -D warnings` clean (cav-app clean too, with the temporary
`winit` x11 feature below). nextest on `cav-core`, `cav-sim`, `cav-engine`, `cav-memtest` (not gpu, not slow): 880 pass, 6 fail, **all six fail identically on `origin/main`** (Linux sin/cos and the like):
`polyhedral::linear::tests::the_linear_kernel_s_far_slope`, `voxel::cut::tests::validation_c3b_s_far_cells_are_within_their_terms`, `…validation_c3b_s_ledger_is_not_vacuous`,
`dev::tests::the_s1_scene_files_are_their_builders` (`cut-cells.ron`; `thin3d.ron` passes it), `spec::tests::folders_save_and_cost_nothing_unused`, `short_scenes::short_scenes_keep_their_bits`.
Memory: `slow_the_undo_history_is_bounded_by_bytes` passes (the change adds recipe layers only, no per-body or per-tower field). The recipes' name check (`xtask`) passes.
No speed claim is made, so no profiler spans were added.

## Environment notes
`cargo xtask quick` cannot run whole here: winit has no platform feature in this workspace on Linux (`cav-app`, and what links it, do not compile). I checked `cav-app` and ran its test with a temporary
`winit` x11/wayland dependency, reverted before committing.

## For the coordinator on the owner PC (GPU tier and pictures)
This task changes no shader, no mesh and no render code. Please run, on the owner PC: `cargo xtask quick` (full), `cargo xtask gpu` (nothing should move), and look at `thin3d` once
(`cav view thin3d`, or the app's library list): the bridge, tree, arch, overhang, wall, pole and wire should stand in a row on ground, gaps open, today at the existing coarse levels (the pictures are the
**before** for `TASK-S25-56` to `-61`: expect the any-cover swelling and the lost wire, which is what the levels then fix). Also: `cargo xtask oracle` is untouched by this branch.
