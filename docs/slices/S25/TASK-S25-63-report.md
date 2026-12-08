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
