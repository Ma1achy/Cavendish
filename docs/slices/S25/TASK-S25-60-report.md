# TASK-S25-60: the one-way handover

Branch `task/TASK-S25-60`, PR 418. Notes: `docs/slices/S25.md` §7.54. Design: `docs/research/lod-transitions.md` §5.5, §6 `LT-7`.
Built on `-57` (smooth surfaces) and `-58` (the cut), both merged. **CPU only: the renderer is not on the cut yet (`-63`), so nothing the app draws changed.**

## What was built

| Piece | Where |
|---|---|
| `Handover` (`step(source, wanted, needed, ready) -> Step`), `Step { moves, waiting, held }`, `Move`, `HandoverOptions` (control switches), `Coverage::defects` (holes and overlaps in the drawn set's size), `unbalanced`, the exact 2:1 test `crowded` | `crates/cav-sim/src/world/handover.rs` |
| `Cut::needed`: the rule with no memory at the same `tau_eff`, so a node the dead band only holds is never refined late | `crates/cav-sim/src/world/cut.rs` (three helpers made `pub(crate)`) |
| Tests, criteria in the head, controls | `crates/cav-sim/src/world/handover/tests.rs`; `cut/tests.rs::the_needed_cut_is_the_memoryless_one_and_the_dead_band_holds_drawn_finer` |
| ARCHITECTURE row, recipe section, notes, the split | `docs/ARCHITECTURE.md`, `docs/extending/a-level-selection.md`, `docs/slices/S25.md` §7.54, `plan/tasks.yaml` (`TASK-S25-64` new; `-60`'s title says what is here) |

The rule: refine a drawn node into its children only when **all** its non-empty children are ready and 2:1 holds with them in; coarsen
children into their parent only when the parent is ready, all its non-empty children are drawn and 2:1 holds; nothing else changes the
picture; a node holds its last picture while its children are made. The roots draw as they become ready. Integer, `BTreeSet`, no float.

## Results (criteria written in the head of `handover/tests.rs` before measuring)

| Criterion | Bound | Measured | Control (fails) |
|---|---|---|---|
| `H1` every frame, warm-up from the roots included: holes, overlaps, nodes breaking 2:1, drawn nodes not ready (slab, with and without a wire, climb/dive/sweep, straight and ±4 m wobble) | 0 each | **0** | non-atomic refine: **1,958,355** holes; no 2:1 gate: **21,459**; no waiting: **1,678,491** unready (sums over frames) |
| `H2` a frame is its previous frame plus its moves, replayed | 0 failures | **0** | a tampered move kind: failures |
| `H3` a camera that stops reaches the cut in 40 frames | drawn = wanted | **yes** | a node never made: picture short of the cut, **0 holes**, `held > 0` |
| `LT-7` dive (slab): coarsenings, appearances a node | 0, 1 | **0, 1** (148 moves) | today's boxes, dive with a 4 m wobble: 512 coarsenings, 3,920 re-entries, 4 appearances, chatter 880 |
| `LT-7` climb (slab): refinements, appearances | 0, 1 | **0, 1** (120 moves) | same |
| `LT-7` sweep (slab): appearances | 2 (one approach, one retreat) | **2** (660 moves) | same |
| `LT-7` chatter with a ±4 m wobble (all three) | 0 | **0** | before `Cut::needed`: 3 pairs on the climb |
| `LT-7` hover ±10 % across a switch, 400 frames | 0 moves | **0** | the cut with no dead band: **84** moves |
| The real town (`WorldCut`), flights scaled to 1.5 km (`slow_`): H1, climb refinements, dive coarsenings, appearances, chatter | 0, 0, 0, 1 (2 sweep), 0 | **climb 1,405 moves, dive 1,413, sweep 2,177: all met** | the slab's controls |
| Same flight, four threads | identical moves | **identical** | n/a |

## Tiers (Linux, no GPU)

- `cargo test -p cav-sim --lib -- --skip slow_`: 379 pass, 2 fail (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`), **both also fail on a clean `origin/main`** (checked in a worktree): pre-existing, platform `sin`/`cos`. The `slow_` handover and cut tests were run in release: pass.
- `cargo fmt`, `cargo clippy -p cav-sim --all-targets -- -D warnings`: clean. `cargo check -p cav-engine -p cav-render --all-targets`: clean.
- The slow memtest `slow_the_undo_history_is_bounded_by_bytes`: passes (no spec or per-body field changed).
- `cargo xtask quick`: **cannot run here**: winit does not compile on this Linux box (`The platform you're compiling for is not supported by winit`, also on `origin/main`), and pyright reports 4 errors in `python/tests/test_figures.py` (untouched). The pieces it runs that apply to my change (fmt, clippy of the touched crate, the lib tests) were run by hand.
- Not run: gpu, demo, validate (no GPU); the validation report was not regenerated (nothing it covers changed).

## What the coordinator must do on the owner's PC

Nothing in this PR changes what the GPU draws, so no gpu test or picture is owed for it. **`TASK-S25-64`** (new) is the GPU half and is
owed after `-63`: wire `Handover::step` between `cut::select` and the renderer's upload (`ready` = resident, meshed and uploaded; `waiting`
is the streaming's queue; `drawn()` stays resident), delete `clipmap::stand_ins`, `stand_in_groups`, `StandInGroups`, the stencil regions, `region_tag`, the stand-in
pipelines, `whole_set`, the `without_stand_ins`-family switches and the engine's `Streaming::standing`, replace `gpu_no_holes_while_flying_*`
and `gpu_no_stand_in_over_what_is_ready` by their partition forms (the CPU forms are `H1`, `H2` here), feed `WorldGpu::swap_log` the handover's drawn
list, and run `LT-7` on the GPU on the town and `stress-1e10`; then close `-50` in the grid.

## Calls worth a second look

1. **Scope.** The brief asks for the retirements; they are split to `-64` because the renderer takes bricks from the clipmap, whose levels overlap in a band (not a partition), and deleting the stand-ins blind would break `main`. If the owner would rather have a blind attempt, it is `-64`.
2. `Cut::needed` is a change to the public result of `-58`'s cut (one more rule run a frame). The alternative (the handover refining held nodes late) chatters.
3. The town's flights are scaled to 1.5 km: in the audit's own flights (2 to 100 m, ±100 m) the town's cut does not change at all (every brick holds thin matter), so they would test nothing.
4. The streaming is a model (1 to 5 frames, let go when unused); the engine's real latencies and caps are `-64`'s to meet.
5. `crowded` reads a bare neighbour under a root as finer (it blocks); only at start, before a root is ready.
6. No counters or spans added (a step is 1 to 8 ms on the town in release; its integration adds them with `COUNTER_RULES` and the scanned count).
