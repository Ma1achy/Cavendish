# TASK-S25-55: LOD transitions measured first

Branch `task/TASK-S25-55`. Notes: `docs/slices/S25.md` §7.50. Design: `docs/research/lod-transitions.md`.
No engine behaviour changed: new code is the measuring instruments, one opt-in field on `WorldGpu` and tests.

## What was built

| Piece | Where | Purpose |
|---|---|---|
| `SwapLog` | `crates/cav-sim/src/world/swap_log.rs` | For each node that appears in a frame: `(node, frame, from, to)`; tallies (swaps, coarsenings, re-entries, most swaps a place). |
| CPU cut simulator | `crates/cav-sim/src/world/lod_audit.rs` | Today's `clipmap::levels` (real code), the raw distance rule and a 25 % dead-band rule as references; `approaches`, `hover`, `start_distances`, `fly_cut` (climb, dive, sweep; with `Matter`), `any_cover_error` (the real voxeliser on `Terrain`), `band_error_px`, `CostModel` (bricks and vertices of a cut by `(tau, tau_app)` on a real world's pieces). |
| Renderer hook | `WorldGpu::swap_log` (`crates/cav-render/src/world.rs`) | `Option<Box<SwapLog>>`, `None` in the application; given each prepared frame's drawn items. Costs nothing unless set; it is not part of the scene spec. |
| CPU criteria and controls | `crates/cav-sim/tests/lod_transitions_before.rs` | Bounds written first; each with the rule that passes and the control that fails. |
| GPU measurements | `crates/cav/tests/gpu_lod_swaps.rs` | Swap logs of three flights at the page rate and with the streaming finished, nearest level-3 item and whether it stands in, far-field-cut frames, tinted pictures. **Built and clippy-clean, not run (no GPU).** |
| Recipe | `docs/extending/a-lod-measurement.md`; row in `docs/ARCHITECTURE.md` | |

## Results (before)

Every bound was written in the head of the test before measuring. Controls fail as required.

| Criterion | Bound | Today's build | Raw distance | Dead band 25 % |
|---|---|---|---|---|
| `LT-1 (a)` approaches re-coarsening with excursion < 25 %, sway 5 % / 15 % (today 150 a row, others 1,000) | 0 | **32/150**, **84/87** | 0, **10/550** | 0, 0 |
| `LT-1 (b)` level changes in a ±10 % hover, 400 steps, levels 1, 2, 3 | 0 | **39, 39, 39** | **39, 39, 39** | 0, 0, 0 |
| `LT-2` where level k begins, worst of 12 cameras over 1,000 directions | ≤ 1.15× | **2.07, 2.05, 2.03×** | idealised rule 1.00× (vacuous) | **real node cut 1.27, 1.28, 1.28× (does not meet 1.15; geometric bound 1.30)** |
| `LT-7` chatter, climb / dive / sweep, 600 frames, ±4 m wobble, bricks with matter (re-measured after review; first run counted air) | 0 | **70 / 70 / 42** | **17 / 13 / 81** | **0 / 0 / 0** (by definition for a 25 % band; the controls are what can fail) |
| `LT-10` error at today's switch (any-cover, real voxeliser), level 1 / 2 / 3 | ≤ 1 px | town relief **14.1 / 14.1 / 8.3 px** (mean +0.55 / +0.66 / +0.37 cell, max 1.06 / 1.06 / 0.63), 10 m hill **45 px** (max 3.43 cells) | | |

The note's 13.8 px is confirmed as the arithmetic for 1.04 cells (13.3 to 14.3 px at every level, tested); the real voxeliser gives 1.06 cells on the town.
Today's `LT-7` is the CPU cut alone (no streaming); the GPU runs add what the streaming does.

### Cost counts, real pieces (`slow_the_cost_counts_per_tau_and_tau_app_on_the_town_and_stress_1e10`)

Camera at the middle, 2 m up. One vertex per surface cell seen from above; 28 bytes a vertex; caps 8,192 bricks, 12.6 M vertices; `LT-9` 60 MB.

| world | `tau`, `tau_app` | bricks | vertices | MB | fits caps | fits 60 MB |
|---|---|---|---|---|---|---|
| town | 1, 1 | 4,814 | 4.66 M | 131 | yes | **no** |
| town | 1, 2 | 4,682 | 4.54 M | 127 | yes | **no** |
| town | 2, 2 | 1,556 | 1.45 M | 41 | yes | yes |
| town | 4, 4 | 229 | 0.18 M | 5 | yes | yes |
| stress-1e10 | 1, 1 | **19,472** | **19.5 M** | 547 | **no** | no |
| stress-1e10 | 1, 2 | 6,210 | 6.05 M | 169 | yes | no |
| stress-1e10 | 2, 2 | 1,620 | 1.55 M | 43 | yes | yes |

Confirmed: at `tau_app` 1 px `stress-1e10` is over both caps (the note: 19.8 M vertices). All nine pairs for both worlds are in the test's output. The seven 3D scenes of `-62` add about 0.09 M vertices in the plaza (an estimate from their dimensions; the scenes are not built; `-62` replaces it).
**Finding:** the `LT-9` ceiling of 60 MB resident bytes and the default `tau` 1 px, `tau_app` 1 px cannot both stand even on the town (131 MB); only `tau` and `tau_app` both 2 px or coarser fit. For the owner: which gives.

### `LT-11`/`LT-12` before (today's any-cover)

From `thin3d_audit.py`, re-run here with a bit-identical log. Bridge gap kept at cells 0.2 / 0.4 / 0.8 / 1.6 m: 100 / 93 / 78 / 47 % (the criterion, ≥ 95 % at every cell ≤ gap/3, fails at 0.4 and 0.8 m); arch opening 91 / 89 / 49 / 0 %; stored mass over true mass on the bridge 1.00 / 1.25 / 1.72 / 2.60, on the arch up to 4.93 (`LT-12` wants 1.0000). The Rust fixtures wait for `-62` (not merged).

## Review of PR 392: what changed

See `docs/slices/S25.md` §7.50 (final paragraph) for each finding. Net: `LT-7` re-measured without air bricks (numbers above replace the first ones); `LT-2` shows the real cut misses 1.15 (bound not moved, owner's call); `LT-1 (a)` raw now a control at 1,000 approaches; `COST-3` asserts the finding; surface-cell undercount measured (0 % level 0, 15.7 % level 1); `SwapLog` documented and de-duplicated; `fly` renamed `fly_cut`; stress-1e10 gpu flights added. Not measured: `LT-11`/`LT-12` Rust fixtures (wait for `-62`), `LT-13`'s 1660 budget.

## Not done here, for the owner's PC (no GPU in the cloud box)

1. `cargo test -p cav --test gpu_lod_swaps -- --nocapture` (five tests; under a few minutes; includes the `stress-1e10` flights): the swap-log instrument's own control (a still camera records 0 swaps, a sweep records some); the flights' logs in `target/lod-swaps/*.txt`; the nearest level-3 item's distance and whether it is a stand-in (diagnosis of **(c)**), the frames in which the far field was cut (**(f)**).
2. `CAV_LOD_OUT=<folder> cargo test -p cav --test gpu_lod_swaps gpu_the_town_tinted -- --nocapture`: the town tinted and untinted at eye heights 2, 20, 100 m, with and without stand-ins.
3. Note §8 items 2 (a local edit of `MAX_BRICK_OVERDRAW` to 48: not a test), 4 (`gpu_the_seams_dither_does_not_crawl`, `gpu_ring_seams_are_hidden`, G1, E7's p50 on `main`) and 5 (vertex/byte counts on the GTX 1660 SUPER; `LT-10`'s rendered comparison).
4. No speed claim is made here; no `cav profile` run was needed.

Diagnoses of **(c)** (stand-ins vs cube shells vs whole-drawn ancestors) and **(f)** (far-field cut vs coarse surplus vs cracks) therefore stay open; the CPU box can say the cube shells are real (`LT-2`: 2.07×) and that today's boxes chatter without any streaming (`LT-7`), so (c)'s cube-shell candidate is measured, the other two are not.

## Calls worth a second look

- `LT-1 (b)` and `LT-7` as the CPU measures them differ from the note's wording (§7.50 lists them: hover counted after arrival; chatter, not "no node comes back").
- `LT-2` takes the worst camera (2.07×), not a typical one (the note's 1.75×).
- Cost vertices count surface cells seen from above of any-cover matter (today's), not a fraction field's surface-net vertices; it is an estimate of the latter to about a layer.
- The 60 MB `LT-9` ceiling against the cost table (above).

## Checks

- `cargo test -p cav-sim --test lod_transitions_before`: 6 quick tests (about 5 s) pass; the slow cost test (40 s) passes.
- `cargo clippy --workspace --exclude cav-app --all-targets -- -D warnings` clean; `cargo fmt` clean. `cav-app` does not compile on this Linux box (`winit` has no x11/wayland feature here), so it was not checked; it is untouched.
- `cargo nextest run --workspace --exclude cav-app -E 'not test(gpu_) and not test(slow_)'`: 1,140 pass, 7 fail. One was mine (the recipes test wanted an "Example to read" line in the new recipe) and is fixed. **Six fail identically on a clean `origin/main` (pre-existing, platform sin/cos or fixtures): `cav-core` `the_linear_kernel_s_far_slope`, `validation_c3b_s_far_cells_are_within_their_terms`, `validation_c3b_s_ledger_is_not_vacuous`; `cav-sim` `the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`, `short_scenes_keep_their_bits`.** None was changed.
- `cargo xtask quick` stops at pyright (4 errors in `python/tests/test_figures.py`, a file this task does not touch, numpy stub version of this box) and at `cav-app`'s winit; the Rust tests were run directly as above.
- The slow memtest `slow_the_undo_history_is_bounded_by_bytes` passes (no scene field was added; `WorldGpu::swap_log` is the renderer's, not the spec's).
- GPU, demo and validate tiers not run (no GPU).
