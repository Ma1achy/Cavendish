# TASK-S25-63: the cut drawn

## What was built
- `cav_sim::world::live_cut::LiveCut`: the world as a persistent `CutSource` with a build allowance
  (provisional leaves, memoised failures, a pruned pyramid), budget `MAX_CUT_NODES` = 8192 nodes.
- `cav_engine::world::cuts::PaneCuts`: one `CutState` per camera pane, run on every refresh
  (allowance 0) and built in `Streaming::step`; spans `world.cut`, `world.cut_step`, counters
  `cut.nodes`, `cut.builds` (catalogue and `COUNTER_RULES` updated; scanned counters 44).
- `Streaming::use_cut` (off in the bare struct: the control; on in `Engine::new`;
  `CAV_CUT=1` or `Engine::set_cut(true)` turns it on in the application, which keeps the clipmap by default until the GPU tier has run on the cut), `LodFrame::cut`, and the renderer draws the cut
  through its existing list path.

## Results (CPU tiers, with controls)
| Property | Test | Control that fails |
|---|---|---|
| live cut = world cut; partition at every allowance | `live_cut/tests.rs` (6) | a far eye changes the cut |
| a hover changes nothing | `cuts::a_hover_across_a_switch...` | the raw rule (hysteresis off) does |
| 2:1 balance | `cuts::neighbours_differ_by_one_level` | a planted list reads 2 |
| budget raises `tau_eff`, never holes | `cuts::a_budget_of_nodes...` | the full budget is not limited |
| small move leaves the cut | `Streaming` test | the 3 km climb changes it |

## GPU tier for the coordinator (owner's PC; not run here)
`cargo test -p cav --test gpu_holes -- gpu_no_holes_while_flying_the_cut` (town low, high, spin,
page rate; terrain low, spin) and the control
`gpu_no_holes_while_flying_the_cut_control` (the cut without stand-ins must find a hole), and the
existing clipmap tests unchanged. Also `cargo xtask gpu` and the cut variants of the seams tests
are not written (see IDEAS).

## Pictures (not run here; the owner's PC)
The town drawn from the cut near and far, with and without the `lod_cut` overlay:
(The cut is opt-in, so `CAV_CUT=1`; without it the same commands draw the clipmap, the "before".)
```
CAV_CUT=1 cav render town --out near.png --exec "camera 40 20 2 -60 20 20"
CAV_CUT=1 cav render town --out near-cut.png --exec "camera 40 20 2 -60 20 20; debug show overlay.lod_cut on"
CAV_CUT=1 cav render town --out far.png --exec "camera 0 0 0 -60 25 400"
CAV_CUT=1 cav render town --out far-cut.png --exec "camera 0 0 0 -60 25 400; debug show overlay.lod_cut on"
```
(command names checked against the console's list; the pictures themselves are not seen.)

## Calls worth a second look
- The cut's `E` is from fraction-field bricks, the drawing any-cover: `LT-10` is not claimed.
- The bare `Streaming` keeps the clipmap, so every existing GPU test is the control.
- Builds run on the engine thread, at least one a step: release cost unmeasured (no profiler pair).
- The failed-build path has no test.
- Nominal pane: 1080 rows, 16:9; `τ = world.lod.error_px`.

## PC run: the flights' timeout
**PC run of PR 419: the seven cut flights timed out at 300 s (measured here, CPU only).** The time
was not the draw: a fresh load of the town's first view settled 1,692 coarse bricks, one
`select` pass each (a pass costs thousands of nodes), 87 s in release on this 4-core CPU against
the clipmap's 0.87 s, and every flight of a test paid it (3 speeds a path, 9 flights at a page's rate).
Two changes, neither touching what a flight checks: (1) `PaneCuts::complete()` and a timed step make a
batch of unknown nodes a pass (`a_batched_settle_is_the_one_build_a_pass_settle`: the same list and the
same nodes built as the one-build loop, over an approach and a climb; control: the loop needs
more than 20 times the passes, and the unsettled list differs from the settled one): the load fell
**87 s to 28-32 s**, which is the 1,692 builds themselves (about 16 ms each; one flight's 240 frames
then cost 7 s of CPU: refresh 4.1 s, step 1.4 s, re-ask 1.8 s). (2) The gpu flight tests make that
settle once a world and first camera, and the other flights of the test adopt it (`CutMemory`:
`a_recalled_cut_settles_with_no_builds_to_the_same_list` shows the adopting run builds nothing and
settles to the same list; control: without it the run builds as the first, and an empty memory changes
nothing). Only the load's memory is kept, not what a flight learnt, so every flight meets what it
would cold. Tried and dropped, measured: building the pass's unknown nodes at once on the pool's
threads (31.8 s then 44.3 s load: `coarse_brick` already uses the cores, so the outer
parallelism contended); a bigger pyramid cache (48 to 512 bricks: no gain). Expected on the PC, to be
confirmed there: the first flight of a test about 30 s plus its draws, each later flight about 7 s plus
its draws, so the page's rate test is about 30 + 9 x (7 + draws). GPU draw and readback time cannot be
measured here (no adapter).
