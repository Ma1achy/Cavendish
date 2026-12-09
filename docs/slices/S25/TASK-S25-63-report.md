# TASK-S25-63: the cut drawn

## What was built
- `cav_sim::world::live_cut::LiveCut`: the world as a persistent `CutSource` with a build allowance
  (provisional leaves, memoised failures, a pruned pyramid), budget `MAX_CUT_NODES` = 8192 nodes.
- `cav_engine::world::cuts::PaneCuts`: one `CutState` per camera pane, run on every refresh
  (allowance 0) and built in `Streaming::step`; spans `world.cut`, `world.cut_step`, counters
  `cut.nodes`, `cut.builds` (catalogue and `COUNTER_RULES` updated; scanned counters 44).
- `Streaming::use_cut` (off in the bare struct (the control) and in `Engine::new`;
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

## PC run: memory of the flights
**PC run of PR 419: the PC ran critically short of memory over the cut flights (24 GB, `-j 1`).**
Measured here, CPU side only (`cut_flight_cost`, release, town, 160 m/s, 240 frames, peak resident set
from `/proc/self/status`; the renderer and driver memory cannot be measured here). **Before:** 961 MB
after the load and **967 MB** after the flight, the same in three flights one after another in a process
(969 MB: no growth, no leak), the scene itself 5 MB. The memory was the settle: a call of 256 builds
(`COMPLETE_BATCH`) held every pyramid brick it made (about 3.7 MB each at the town's pitch) until the
call ended. Not the per-frame readbacks (the 0.5 MB read-back buffer is dropped each call), nor the settle
memory the flights share (its key is 2.8 KB). **After:** the pyramid is let go of **during** a call,
finest bricks first (the map is ordered by level; the coarse ones are what the next builds share), down
to `MAX_BRICKS_IN_A_BATCH` = 128: **317 MB** after the load, **321 MB** after the flight (3.0 times
less), the load **41 s** against 29 s in the same container. Other bounds, measured: clearing the whole
pyramid at 128 bricks 324 MB / 69 s, at 48 bricks 302 MB / 77 s, batches of 32 builds 402 MB / 44 s, so
finest-first at 128 is the cheapest of those that bound it. `the_pyramid_is_bounded_during_a_call_and_the_cut_is_the_same`
(`cav-sim`) shows the pyramid never holds more than its bound and the cut is the unbounded one's;
control: with the bound out of the way the same call holds more. Every flight of `gpu_holes` now runs
under the counting allocator and fails if its heap peak passes 2 GB (`FLIGHT_HEAP_BOUND`); the peak is
printed (`heap peak of the flight`). The heap peak of a GPU flight, and the driver's own memory (the
renderer's resident meshes), are for the PC to print.

## PC run: the terrain, page-rate and control flights
**PC run of PR 419 (nextest -j 1, dev profile): the control and the terrain flights timed out at 300 s.**
The PC's phase prints: device and empty draw 0.6 s, **settle 83 s**, then 240 frames in 15 s (streaming
11.2 s, draw and read-back 1.7 s): the settle is the cost, not the draw. Measured here in the same dev
profile (`cut_flight_cost`; the build PC is about 1.4 times slower): `town` whole **61 s**; cut to 50 m
(`cav_sim::dev::cut_down`) **11-14 s**; `stress-1e10` (a kilometre at 5 cm) cut to 100 m **229 s**, to 50 m
**67 s**, to 30 m **27 s**, and whole more than 11 minutes (it was killed): a settled cut builds a coarse
brick from every chunk under it, so the settle goes with the area. Optimising `cav-sim` at level 3 in dev
did not help (64 s against 61 s), and building the pass's nodes in parallel was slower, so neither is kept.
**Change:** the cut flights fly `town` cut to 50 m and `stress-1e10` cut to 30 m (`cut_scene` in
`gpu_holes`; pitch, materials and hills are the scene's own; a hole is background over the world by the camera's rays (S25.md rounds 4 to 7), so a smaller world's open edge counts for nothing); the clipmap's flights keep the
whole scenes. The page-rate test is three tests, one a path, each settling its first view once for its
three speeds (nine flights in one test were three settles). The control tries terrain LOW at 160 m/s first
(the clipmap controls' own third flight), then town HIGH at 160, then terrain SPIN at 10, and still fails
if none has a hole; it prints `tried`. Expected on the build PC (to be confirmed there): terrain flight
about 36 s settle + 11 s of frames + draws, about 50 s; town flight about 19 s + 7 s, about 30 s; the page-rate
tests about 19 s + 3 x 9 s, about 45 s. Each flight prints its phases (`G1 phase: ...`).

## Frame-130 pixel (round 4)
CPU: the cut at frames 125–135 over the 50 m town is a partition (0 holes, 0 overlaps). The pixel is judged to be the cut-down world's far edge in view at HIGH; cut flights now count only background enclosed by world (`closed_holes`). The `G1 hole:` print remains for confirmation on the PC.

## Hole rule (round 5)
Round 4's enclosure rule hid the control's holes. Now a pixel is a hole only if all four corner rays meet the lowest ground plane inside the terrain rectangle (`tests/common`). CPU twin at frames 125–135: 0 uncovered ground pixels with the cut, tens of thousands without its finest nodes; 13 662 pixels past the edge at frame 130.

## Round 6
Holes in a cut-down world are now any background over the world by the ray rule, enclosed or not (the enclosure detector could not see a hole open to the picture's edge); each cut flight prints the rule's counts. The off-frame control flies cut-down worlds.
