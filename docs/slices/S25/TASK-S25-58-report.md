# TASK-S25-58: the level selection rule

Branch `task/TASK-S25-58`. Notes: `docs/slices/S25.md` §7.52. Design: `docs/research/lod-transitions.md` §5.1, §10.
Built on `-55` (swap log, CPU simulator) and `-56` (coarse matter), whose branches are merged in (PRs 392, 393).

## What was built

| Piece | Where |
|---|---|
| The cut: `select`, `View` (perspective with `κ`, orthographic), `CutSource`, `Budget`, `CutOptions`, `CutState`, `partition_defects` | `crates/cav-sim/src/world/cut.rs` |
| A `World` as a `CutSource` (`WorldCut`: `E` and cost from the coarse bricks) | `crates/cav-sim/src/world/cut/source.rs` |
| `E_swap` stored in `CoarseError` (the thickness of the node-against-children difference, beside the chained geometry) | `crates/cav-core/src/voxel/coarse.rs` |
| Tests, controls, golden swap log | `crates/cav-sim/src/world/cut/tests.rs`; `crates/cav-sim/tests/golden/lod_cut_swaps.txt` |
| Recipe, ARCHITECTURE row | `docs/extending/a-level-selection.md`, `docs/ARCHITECTURE.md` |

The rule: refine while `ε = κ E s / d > τ` (1 px; `d` to the nearest point of the box; `κ` 1.41 for 16:9;
orthographic panes have no `d`); coarsen only when the **parent's** `ε ≤ 0.8 τ` (25 % in distance); 2:1 balance;
a function of the eye only (a turn changes nothing). Budget: largest `ε` first from the roots, the cut left has the
smallest maximum error `tau_eff_milli` (rises at once by ≥ 5 %, falls ≤ 2 % a frame), always a partition.
Decisions are integer (`u128`, `BTreeSet`): no `sin`, `ln`, `atan2`, no float, no hash order.

## Results (criteria written in the head of `cut/tests.rs` before measuring; every control fails)

| Criterion | Bound | The cut | Control (fails) |
|---|---|---|---|
| `LT-1 (a)` approaches with excursion < 25 %, target's level rises again (sway 5 %, 20 % wobble along the line; `slow_`) | 0 | **0 / 5** | the raw rule on the same paths **3 / 5**; today's boxes **32 / 150** (`-55`) |
| `LT-1 (b)` ±10 % hover, 400 steps, level changes | 0 | **0** | raw rule **30** |
| `LT-2` where level k begins, spread over 1,000 directions (`E` ∝ cell) | ≤ 1.15× | **1.07, 1.07, 1.08×** (levels 1–3) | a cube shell **1.69×** |
| `LT-2` neighbours differ by one level (a thin feature holds its nodes fine) | 1 | **1** | balance off **2** |
| `LT-10` invariant: every drawn node `ε ≤ 1 px`, no hole, no overlap | 0 / 0 | met, synthetic and a real world | a 4 px cut has nodes over 1 px; today's band 13.8 px (≥ 10 px at levels 1–3) |
| `LT-10 (i)` stored `E` ≥ brute-force thickness of the difference from the finest matter, less one cell (levels 1, 2 of a house, a 0.3 m wall and terrain at 0.2 m) | sound | met | `E = 0.1 cell` is below it at some node |
| `E` monotone up the tree on the real world | 0 violations | **0** of > 100 | an error halved at odd levels is seen |
| `LT-13` budget at 25 % of the need: holes / overlaps | 0 / 0 | **0 / 0**; `tau_eff` 2,436 against the optimum 2,437 milli-px (bisection of the rule, independent) | cutting the farthest leaves **259,008** holes |
| `LT-13` `tau_eff` falls ≤ 2 % a frame, rises ≥ 5 % at once | | met | |
| Orthographic: the cut does not depend on the eye's distance | equal | equal | a perspective pane differs |
| Golden swap log (90 frames, 9,058 swaps), identical in 4 threads | exact | exact | an `f32` build at 2²² bricks out differs from the integer one |

## Calls worth a second look

- **Not done here: the renderer and the engine's streaming still use `clipmap::levels`, `seam_band`, `seam_alpha`,
  `level_count_with` and the stand-ins.** Replacing them changes what the GPU draws and needs the gpu tier
  (hole detectors, flicker) to check; the retirements of the band pass and the stand-ins are `-59` and `-60`. The
  cut is a CPU module that can be asked of any `World` (`WorldCut`) and is the rule they will use. `-58`'s
  "replaced" clause is therefore open for the coordinator (listed below).
- `E_swap` is stored beside `geometry` in `CoarseError`; `geometry` was already `own + max child`, so `total()` is
  unchanged in value (`swap` ≤ `geometry`); it is recorded for `LT-10 (i)` and for the budget's reports.
- `LT-13`'s "changes by ≤ 5 % per frame" and §10.7's "rises at once" conflict; built: falls ≤ 2 %, rises ≥ 5 % at once.
  `LT-2`'s `ℓ(|p|)` form was tested as the spread of start distances and the one-level neighbour rule.
- `LT-1 (a)`'s test follows the target's level (as `-55` does), not every node: nodes behind the camera coarsen
  as the camera passes, which is not a re-coarsening on the approach.
- The test sources are `Slab` (a ground plane) and `Solid` with `E ∝ cell` at 5–25 % of a cell; real `E` comes
  from `WorldCut`. `LT-9`'s ceiling and the `-55` cost finding (60 MB against 131 MB at `τ_app` 1) are untouched.
- The golden fixture was written once by this task's first run (a new fixture, not a regenerated one).

## For the owner's PC (no GPU here)

Nothing in this task changes what is drawn, so no gpu test is required for it. When the renderer is moved onto the
cut (with `-59`, `-60`): `gpu_the_seams_dither_does_not_crawl`, `gpu_ring_seams_are_hidden`, G1
(`gpu_no_holes_while_flying_*`), `gpu_lod_swaps` on the town and `stress-1e10`, and `LT-10`'s rendered difference.

## Checks

- `cargo test -p cav-sim --lib world::cut`: 15 tests pass (about 9 s); `cargo test -p cav-core --lib coarse` 12 pass; `cargo test -p cav-sim --test lod_transitions_before` 7 pass; the recipes test (`cargo test -p xtask recipes`) passes.
- `cargo test -p cav-sim --lib -- --skip slow_`: 282 pass, 2 fail (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`), both named as pre-existing in `-55`'s report (platform sin/cos, fixtures); not touched.
- `cargo clippy --workspace --exclude cav-app --all-targets -- -D warnings` and `cargo fmt` clean (`cav-app` does not build on this box: no x11/wayland for winit).
- The slow memtest `slow_the_undo_history_is_bounded_by_bytes` passes (release): no scene field was added.
- `cargo xtask quick` not run in full (pyright and `cav-app` stop it on this box, as in `-55`'s report). GPU, demo and validate tiers not run (no GPU).

## Review of PR 402 (7 Dec)

IMPORTANT 1 (LT-1 (a) could not fail): the test now runs the raw rule on the same paths (3 of 5 re-coarsen, the cut 0 of 5), with a 20 % wobble along the line so that backward excursions under 25 % occur; setting `COARSEN_NUM` to 5 now fails it. MINOR: pane pinned (`the_pane_is_pinned_to_the_notes_numbers`; κ forced to 1000 fails it); `to_error_units` rounding up pinned (floor fails it); `E_swap` tested against a brute-force measure and `swap <= geometry`, and its doc says no decision reads it; failures counted and not memoised; `tan` documented; slack stated in 7.50; the invariant called a regression guard; 39 against 30 explained; the thread arm's comment says it checks purity; `TASK-S25-63` added for the unbuilt renderer and streaming part, `-58` stays open.
