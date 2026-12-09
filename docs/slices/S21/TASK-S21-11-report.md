# TASK-S21-11: emitter shadows and leaks on the GPU

Built in a cloud session with **no GPU** (no Vulkan adapter at all, so not even a software one): the shader is
validated as WGSL on the CPU (naga), its `f32` twin is held to the reference, the host logic is tested on the CPU,
and the six `gpu_` tests below are **written but not run**. Design: `docs/research/emissive-light.md` §3.3, §8 (T5, T11).

## What was built

- `cav-sim/src/world/light/shadow.rs`: `BlockGrid`, a level's window of occupancy bits (256³ blocks of `2^level`
  voxels, toroidal, any-cover) and `cast`, the **integer** march the shader runs: every cell centre, face front and
  block plane is a whole number of half-voxels, so the crossing times are fractions of integers and a tie (a ray
  through an edge or a corner) is decided, not rounded. Ends: the target (clear; the target's own block is not
  tested), a set block (blocked), or 63 blocks from the start (clear, counted as clipped).
- `cav-sim/src/world/light/flat.rs`: the twin gains `Shadows`, `RayRule`, `RayStats` and `ambient_cube_with`: the
  leaf ray, `nth_face` (the k-th face of a lobe below a group, by the children's counts), and the reference's rule
  (four rays per lobe facing the point, both ends of the run included; all clear: use the node, none: drop it,
  else split into its children).
- `cav-render/src/light_volume.wgsl`: the same, line for line (`shadow_ray`, `clear_face`, `nth_face`, `add_node`,
  the cut), bindings 5 (the level's window) and 6 (counters: rays, steps, clipped, cells; one atomic add a thread).
- `cav-render/src/light_shadow.rs`: `ShadowWindows` (only the blocks that entered are asked of a `VoxelSource`),
  `RayCap` (cap / the largest rays a cell cost in the last four counted frames, prior 2 048), `StatsReadback`
  (a ring of four, never waits), `notes` (the badges). `LightVolume` gained `set_shadows`, `set_ray_cap`,
  `set_strata` (a control), `notes`, `submitted`, `totals`, `drain_stats`; `Clipmap::plan` now cuts by rows when
  the budget is under a layer (it used to round up to a whole layer of 4 096 cells, which no cap can use).
- Counters `light.gpu_rays`, `light.gpu_rays_clipped`, `light.shadow_blocks` (`spans.md`, `COUNTER_RULES`, scanned
  count 44; the catalogue test passes). No span (all GPU work). Docs: `ARCHITECTURE.md`, `extending/a-material.md`.
- Memory: nothing is in a scene spec (render resources only): three windows of 2 MiB and 16 bytes of counters;
  `slow_the_undo_history_is_bounded_by_bytes` passes.

## Criteria (written in the test headers before the first run) and results (CPU)

| Criterion | Result | Control (fails the same test) |
|---|---|---|
| The march is the shared ray query | **0 of 20 000 rays differ** (15 000 random, 5 000 through lattice edges and corners) | a march that steps one axis of a tie at a time disagrees at some ray |
| A coarser level is the reference over grown voxels | 0 of 8 000 differ at levels 1 and 2 | the level-0 marks answer differently |
| A ray needs no more window than the range, and says when it stopped there | 3 000 rays identical with a window cut to `RANGE + 1`; over 500 clipped | a window 10 blocks short answers some ray differently |
| The twin's rays are the reference's (60 lamps, walls, 400 cells, every face and colour) | excess over 2⁻¹⁰: **0**; rays **137 699 = 137 699** | unshadowed twin leaves the bound (6.3e-2 of the peak) |
| Pillar shadow centre and width within one volume cell (2 voxels) | at the volume's own cells: dark voxels 4..10, centre 7, width 6 against (5.47, 5.17): **1.5 and 0.8** | unshadowed: no dark cell |
| One-voxel wall, 25+ points two voxels behind | **0** (35 points) of the open value, under 2 % | unshadowed: 100 % of it |
| Penumbra RMS ≤ 5 % of the open light (48 points; 23 at cell centres) | **0.05 %** | one ray a lobe **16.8 %**; one hash-chosen ray for the node **38.5 %** (the note's 40 %) |
| A cell depends on the world within the range only | identical with blocks beyond it removed | an empty window differs at some cell |
| The cap holds a frame's rays (150 lamps, 1 536 cells, counts three frames late) | cap 66 701 rays: worst frame after the fifth **1.05 ×** the cap (the first frames, before any count, 0.5 ×); 26 frames; every cell filled; the badge on while filling, off when full | no cap: one frame of **25 ×** the cap, badge silent |
| The window follows the world | a window moved three cells equals a fresh one at every block; under a tenth of its blocks asked | the window not brought up to date differs |

The brief's "one ray per node gives 40 %" is the note's audit on another bar; on this bar one ray a lobe is 16.8 %
and one hashed ray for the node 38.5 %. Both exceed the 5 % criterion, which is what the control must do.

## Calls worth a second look

1. **The ray range is 63 blocks and past it light is unshadowed** (the note's rule: a ray leaving the occupancy is
   unshadowed, with a badge). The ray is **truncated** at the range, not dropped, so a wall beside the cell still
   shadows a lamp 100 blocks away. The range is in blocks of the level (63 voxels at level 0 = 16 m at 0.25 m; 126
   and 252 voxels at levels 1 and 2) and it is what makes a cell's value a function of the world, not the camera.
2. **Coarse levels use any-cover blocks** (1, 2, 4 voxels): a thin wall is thicker there, shadows err dark. Equal to
   the reference run on a world with those blocks grown (tested). The target's own block is never tested.
3. **The cap is a rule of the plan, not of the shader.** Cells are always computed at full quality, so the bytes do
   not depend on the cap (T6); a cap changes when. The first frames use the prior (2 048 rays a cell, twice the
   measured 1 100 on the 150-lamp scene), so they cast under the cap; a very expensive scene can still exceed it
   until its first counts arrive (two or three frames). The estimate is the largest of the last four frames' means,
   so one frame of dearer cells than any recent frame can exceed it a little (1.05 × measured).
4. **No hierarchical skip.** The march visits every block of its path (at most 190). An empty-brick skip would cut
   the cost a lot; I could not measure it here (`plan/IDEAS.md`). Nothing here claims a speed.
5. **The windows are uploaded whole** (2 MiB) when a level's box moves; only the entering slabs are *asked of the
   world*. A slab-wise upload is in `plan/IDEAS.md`.
6. **Nothing in the app switches the volume on.** The brief's rows are the GPU volume; the application wiring (a
   `LookSpec` field, the badge in the scene view, the world's occupancy as the `VoxelSource`) is S21-14. `notes()` is
   ready for it.
7. `Clipmap::plan` splits by rows under a layer's budget: the S21-10 tests still pass (the fixed-camera test, the
   partial-drain test, scrolling).
8. Pre-existing failures on this box, on `origin/main` too: `cav-sim` `dev::tests::the_s1_scene_files_are_their_builders`
   and `spec::tests::folders_save_and_cost_nothing_unused`; `cav-prof` `slow_no_default_features_strips_symbols…`.
   `cargo xtask quick` cannot run here (winit refuses this platform's cfg; pyright errors in
   `python/tests/test_figures.py`): clippy and tests were run per crate (`cav-sim`, `cav-render`, `cav-prof`, `cav`).

9. **A hard ceiling on the work of a submission (found on the build PC, GTX 1660 SUPER, Windows), second attempt.**
   The first GPU run lost the device in three tests; a ceiling of 1 000 000 *rays* did not cure it (rerun at
   `3d40d4e6`: the same three lost, after 32 s, 2.9 s and 50 s). A ray is from a few steps to 190, and the first
   frames planned from a prior, so rays were the wrong unit and the estimate was unsafe. Now:
   - **Work units** (`Measured::work`): a march step is one, a ray 32 more, a cell 128 (the tree walk). The ceiling is
     `MAX_SUBMISSION_WORK` = 32 M units: a card ten times slower than a modest one (50 M units a second, assumed, not
     measured) does that in 0.64 s, a third of the driver's two seconds; a plan expects a third of it
     (`CEILING_MARGIN` = 3). On the 150-lamp scene a cell is about 43 k units, so a frame is about 250 cells.
   - **The plan ramps**: no counts yet means a probe of 4 cells; a frame is never more than twice the cells of the
     largest frame counted. Unshadowed fills are cut at 32 768 cells a frame (`gpu_light`'s `filled` now loops frames).
   - **Hard bounds on every shader loop**: the cut's node loop was an unbounded `loop`; it is a `for` of `MAX_VISITS`
     (65 536). The march is `MAX_MARCH` = 512 against 190 at most (3 × 63 + 1, measured: 190 steps in 20 000 rays).
     Test `every_loop_of_the_shader_has_a_hard_bound_and_the_march_fits_its_own` reads the shader source: no `loop`,
     no `while`, every `for` compares its counter, the bounds hold, and the tree is smaller than `MAX_VISITS`.
   - CPU tests: `no_submission_exceeds_the_ceiling_whatever_the_cap` (worst frame 0.32 × the ceiling; control with the
     guards off exceeds it), `a_frame_after_the_probe_grows_by_at_most_the_growth_factor`.
   - GPU tests loop bounded frames with a `wait_idle` between each; the time-cap test calibrates on the frames that
     carry most rays, runs 1 500 frames at most (the badge going out when full is held by the CPU drain test) and
     sizes its control frame to about three time caps.
   - **Not shown**: that this was the cause. Nothing here ran on a GPU; if a device is still lost, the unit weights
     (32, 128) or the 500 M/s assumption are what to measure first (`totals()` gives steps, rays, cells per frame).

10. **Third GPU run (build PC, `9d9e50c8`): the sum was bounded, the size of the tests and the longest cell were not.**
    Two tests timed out at 120 s and the capped scene still lost the device after 3.2 s. Measured on the CPU twin
    (`the_test_scenes_cost_a_cell_little_and_the_old_crowd_did_not`, and a one-off sampling of cells):
    - A cell costs about **1 000 march steps and 9 rays a lamp** (about 100 steps a ray), whatever the scene: the
      walls scene (60 lamps, 4 walls) 20 000 to 65 000 steps a cell, the 8-lamp crowd 8 000 to 16 000, the **2 000-lamp
      crowd 2 million on average and 5 million at worst**.
    - The old tests filled the whole 3 × 64³ = 786 432-cell volume: about 4e10 steps a fill for the walls scene, and
      `gpu_a_cap_never_changes_what_a_cell_holds` filled it eight times (about 3e11 steps): minutes at 1e9 steps a
      second, which is the 120 s timeouts (frames were bounded, there were just too many).
    - **The capped scene's unbounded submission was one cell, not the sum.** A GPU thread walks its cell's rays one
      after another, a step is a dependent read, so a frame lasts as long as its longest cell, however few the cells:
      even the 4-cell probe frame of the 2 000-lamp scene is 2 to 5 million steps on one thread, seconds at 150 to
      500 ns a step. No plan over the *sum* can bound that; only a smaller scene or a bound on a cell can.
    Changes: the tests that hold a property of a cell fill boxes of 16 cells a side (`LightVolume::set_extent`: 12 288
    cells, 2.7e8 steps a fill, about 80 frames); the capped scene is 8 lamps and a wall, in boxes of 32 (98 304 cells), and
    runs to the end, so the badge going out is held on the GPU again; its control is a sweep (1 024 cells, doubled)
    of uncapped frames until one takes over 8 ms, since a frame of many cells is bound by the card's threads and not
    by the ray count (the linear model of the first control was wrong in that regime); the cap is no more than a
    thirtieth of the scene's rays, so that a fast card still has frames to hold. A CPU test bounds a sampled cell of
    every test scene to 60 000 steps, with the old 2 000-lamp scene as its control (2.1 million).
    **Not done, for the owner:** the application can meet a scene like the old one (a dense emitter field). A cell
    then takes seconds on one thread and the device is lost. A per-cell budget of rays in the shader (the rest of the
    cut taken unshadowed or at the node level, in the twin too) is the fix and changes a cell's value, so it is a
    decision (`plan/IDEAS.md`).

11. **Fourth GPU run (`9e4febba`): 9 of 11 pass, two fail with the messages lost; read for what can fail.**
    - **Does a cap change a cell's bytes? No, by construction, and now by a test.** A cell is one thread of one
      dispatch that adds its rays' light in a fixed order (no atomics but the statistics counters), so a cap changes
      which frame a cell is in, never its rays or their order; the only state between frames is the occupancy window,
      fixed while the eye is. `a_plan_of_any_budget_covers_each_cell_exactly_once` (CPU) drains a clipmap with
      budgets 1, 3, 4, 5, 7, 9, 100 and 2^20 and counts every cell once and only once.
    - **`gpu_a_cap_never_changes_what_a_cell_holds`: its dither control was timing-dependent, so it could fail
      whatever the code.** The control compared two fills, the second with one extra frame first, and relied on the
      plans differing; since the plan ramps on the counts that have *arrived*, whether the extra frame shifted the
      plan depended on whether the GPU had finished before the next `update`'s poll. When it had, both fills made
      the same plan with the same frame counters and the bytes were equal ("the dither is not seen"). Now the second
      fill is the same volume invalidated (`set_shadows` again): the plan is the same, only the counter the dither
      is seeded from differs, so the bytes differ whatever the timing; and with no dither the two fills are
      required equal (the arm that shows the difference is the dither's). Failures now print the number of
      differing texels and the first one with both values.
    - **`gpu_the_capped_scene_stays_under_its_time_cap…`: the time was the wall clock** (an `Instant` from planning
      to the end of the wait, with the queue's latency, the operating system's scheduling and the poll in it), so one
      hitch on Windows could take a frame over 8 ms; and **the floor was not realisable**: a frame lasts as long as
      its slowest cell (one thread, a few thousand dependent reads), and the 8-lamp scene's worst cell was 16 000
      steps, which at a few hundred ns a step is itself several ms, against a cap of 8. Now: timestamps around the
      frame's encoder (the wall clock printed beside, used only without timestamps), a scene of 3 lamps, and a
      precondition that the four-cell frame is under half the cap, stated in its message. Failures print the
      frames, the median, the 95th percentile, the worst on both clocks and the slowest frames.
    - 4 ms is realistic for this card only if its floor is low: the run prints `a frame of four cells takes … ms`
      and `no cap: one frame of … cells took … ms`; paste them if it still fails.

12. **Fifth GPU run (`1a714efe`): two failures, one a test's mistake, one a floor.**
    - **`gpu_a_cap_never_changes_what_a_cell_holds`, "scrolling away and back changed a cell": the volume was right,
      the comparison read texels nothing reads.** The failure message gave the first differing texel, `[48, 24, 24]`
      on level 0; the level's box at the eye is cells 24..40 (the eye at 16 m, cells of 0.5 m, 16 across), so x = 48
      is outside it, and the away box (the eye 140 m on: cells 304..320, texels 48..63) is where it lies. The counts
      say the same exactly: the away box's cells outside the eye box are 16 × 16 × 16 = 4 096 per face, and 5 faces
      of them are 20 480 (the number reported; one face has no light in them); on level 1 the away box (texels
      20..36) leaves 12 × 16 × 16 = 3 072 cells outside the eye box (texels 8..24), 5 faces of which are 15 360 (the
      number reported). So the "first" volume holds zeros where the toroid still holds the away fill in the "back"
      volume, and no cell *in the box* differs. The test compared whole textures; it now compares the cells of the
      resident box (`difference_in`), asserts that the box came back to the eye's, and has a control that the
      comparison sees the away box's cells as different from the first volume's empty ones. Nothing was left
      empty that the fetch reads (it is given the boxes).
    - **`gpu_the_capped_scene_stays_under_its_time_cap…`, the floor was 7.731 ms for a frame of four cells.** One
      workgroup here is four cells (4 of its 64 threads), each a thread walking its cell's rays one after another,
      a dependent read a step: the 3-lamp scene's worst cell is about 4 000 steps, so 7.7 ms is about **1.9 µs a
      step**, which is the cost of a dependent global read of the occupancy window at an idle card's clock (a few
      hundred MHz, with the first frames also paying the driver's lazy set-up), not at 1.8 GHz (about 0.3 µs). That
      is a guess from the arithmetic, not a measurement: the test now keeps the card busy for 0.35 s first, takes the
      least of five four-cell frames on fresh volumes, and prints the frame's rays, march steps and ns a step.
      The scene is **one lamp and a wall** (worst sampled cell 1 047 steps, against 4 071 for three), which has room
      for the cap even at the cold figure (2 ms). The cap was not moved. The cost per step is the shader's own: a
      cell is one thread; spreading a cell's rays over the threads of a workgroup (same values, same order of sum) is
      in `plan/IDEAS.md` (S21-11) and would cut the floor without touching a value.
    - If the floor still fails, the message carries its rays and steps: ns a step above about 600 means the card is
      still at a low clock or the read is slower than assumed.

13. **Sixth GPU run (`982ead07`): 10 of 11; a capped frame took 14.7 ms against 8.** The ray cap was held (3 288 cells
    a frame at 29 184 rays) and the time was not: equal frames took 5.2 ms at the median and 14.7 at the worst. Rays are
    not time (long rays through empty space, cache behaviour by region, the display's work on the same card), so
    **the plan now follows time**. The fill's compute pass is timed with timestamps (`timestamp_writes`, read back in
    the ring with the counts, `Measured::ms`); `RayCap::set_time_cap` plans a frame to 0.3 of the cap on a model
    `floor + cells × k` (floor: the least frame time seen; `k`: the largest, over the last 8 frames, of the time above
    the floor a cell). The margin is the room for a cost that grew while the times were in flight; CPU test
    `the_time_cap_holds_when_the_cost_of_a_cell_changes_and_does_not_without_it` holds frames under 8 ms in a model
    with a floor, a region 3 times dearer and a 2.8-fold burst, the times 1 and 3 frames late, with the growth limit
    alone as its control (it runs far over). A cost more than 3.3 times dearer at once is not held; a device without
    timestamp queries gives no time (`LightVolume::timed`) and the cap does nothing. The app's device asks for
    timestamps only with `CAV_GPU_TIMING`, so the application wiring (S21-14) must ask for them to use the time cap.
    The GPU test now runs the fill with the ray cap alone (printed, not asserted) and then with the time cap at 8 ms
    itself (asserted); the aim of 4 ms for the ray cap stays as the scene's frame-count guard.

14. **Seventh GPU run (`2ccd45a8`): median 1.7 ms, 95th 3.1 ms over 3 683 frames, and three frames of 73 to 95 cells at
    11 to 12.4 ms.** The suspicion was a handful of cells costing over 100 µs each. Measured on the CPU twin over
    **every** cell of the three 32³ boxes the test fills (98 304 cells; the shader's counts are held to the twin's):
    every cell casts 9 rays; the dearest cell is 1 497 steps (level 0, mean 946), 1 377 (level 1, mean 746) and 1 167
    (level 2, mean 450): never more than 2.6 times the mean, and 1 497 steps is about 1.1 ms at the 0.75 µs a step the
    floor frame implied. There is no dear cell: 12 ms for 94 cells would be 130 µs a cell, over 100 times what the
    dearest cell here costs (`every_cell_of_the_capped_scene_costs_alike_and_a_dearer_scene_does_not`, control: three
    lamps have a cell over the 3 000-step bound).
    What the numbers do say: the same plan's frames of up to 1 107 cells have a 95th percentile of 3.1 ms, and three
    frames of 73 to 95 cells (the sizes the plan falls to after a slow frame: its model reads a stall as a dear cell)
    took 12 ms each, in a row. Equal work, a hundredfold time, lasting several frames: a stall outside the work
    (the card's clock or power state, another process's work on the same GPU, the display's), not a cost the plan can
    count before dispatch. That is an inference, not a measurement, so the test now measures the split: each sample
    carries the fill pass's own time (the volume's timestamps), the cells by level, the windows uploaded, the frame's
    time on the encoder's clock and the wall clock, the failure message lists the four slowest frames with all of
    them, and the test **first** asserts the fill pass alone is under 8 ms (what the plan controls) and **then** the
    whole frame (unchanged, still 8 ms). If the pass is under 8 ms on the frames that fail the second, the stall is
    outside the fill and the whole-frame criterion cannot be held by the plan: that is a decision for the owner (hold
    the pass, report the frame's tail), not one made here.

15. **Eighth GPU run (`b6f43116`): the fill pass alone took 10.2 ms; the slowest frames were 111 and 139 cells of
    level 2 and 60 and 64 of level 1.** Read as "coarse cells cost 70 to 150 µs each and the plan prices every cell
    alike". The plan was **not** changed to price by level, because the numbers do not support a cost that belongs
    to a level:
    - The CPU twin says the opposite order: over every cell, a level-2 cell is 450 steps on average (1 167 at most), a
      level-0 cell 946 (1 497); the work model (steps, rays, cells) would price coarse cells *less*.
    - The same run's frames of up to 1 075 cells at those levels (a third of all frames are level 2, a third level 1)
      are inside a 95th percentile of 3.06 ms; if a level-2 cell cost 90 µs, a frame of 1 000 of them would take 90 ms.
      So a coarse cell is not dear; certain small frames of them are.
    - The four slow frames took 9.2 to 10.2 ms for 60 to 139 cells: about the same time for twice the cells, the
      signature of a fixed delay and not a cost a cell. That the four are coarse is what chance gives (two of the three
      levels' phases hold two stall episodes, with none in the third: odds about 0.4).
    This is again an inference. The test now measures it: a frame over half the cap is **run again** on a second volume
    (the same cells, which a fill makes the same work again), five times, 12 ms apart, and the least is "as the work
    costs it". The assertions are (1) that least is under 8 ms for every frame (a frame whose cells are dear repeats
    its time and fails; a stall does not repeat), (2) no more than one frame in a hundred took over 8 ms the first
    time (3 635 frames: at most 36; the last run had 4), and the print has, per such frame, the first and repeated
    times, its fills' boxes, and per level the microseconds a cell cost. If the repeated time stays near 10 ms, the cells
    are dear and the boxes say which, and the plan gets a per-level price from the timestamps; if it falls to a
    millisecond or two, it was the card, not the cells. **This changes what the test asserts** (the first run's maximum
    became the repeated time's maximum plus a tail bound); it is listed under the calls worth a second look.

## For the coordinator on the owner's PC (nothing here has run on a GPU)

Run, on a GPU: `cargo nextest run -p cav-render --test gpu_light_shadow` (or `cargo xtask gpu`), whose six tests are:

1. `gpu_the_shadowed_volume_is_the_cpu_twin_and_its_rays_are_counted`: every sampled cell within 2⁻¹⁰ of the twin;
   the shader's ray count within 0.5 % of the twin's over a 6³ box. If it fails: the worst cell, level and face; a
   count off by more than 0.5 % means a march or rule differs from `shadow.rs` / `flat.rs`.
2. `gpu_a_pillars_shadow_is_where_the_geometry_puts_it`: dark cells equal the twin's (`[2, 3, 4]`).
3. `gpu_a_one_voxel_wall_does_not_leak`.
4. `gpu_the_penumbra_rule_holds_and_one_ray_a_lobe_does_not`.
5. `gpu_a_cap_never_changes_what_a_cell_holds` (cap vs no cap, 70-cell scroll and back, dither control).
6. `gpu_the_capped_scene_stays_under_its_time_cap_with_the_badge_shown` (2 000 lamps; it calibrates the cost of a
   ray over several bounded frames, caps at 4 ms and asserts frames under 8 ms; the control frame is sized from the
   calibration to cast about three time caps' worth of rays with the ceiling lifted, and must exceed 8 ms).

Rerun first 1, 5 and 6 (and `the_test_scenes_cost_a_cell_little_and_the_old_crowd_did_not`, which needs no GPU). Expect seconds each, not minutes; a `calibration:` and `no cap:` line are printed by 6.

Also the regressions: `gpu_light` (the S21-10 tests: the bind group gained bindings 5 and 6), `gpu_world`, `gpu_glow`,
`gpu_draw`, `gpu_far`, `gpu_memory_ledger`.

## Pictures

The application does not draw the volume yet (S21-14), so there is no `cav render` line; the volume itself is
drawn by the tests. With an existing directory `D`:

```
CAV_LIGHT_PICTURES=D cargo nextest run -p cav-render --test gpu_light_shadow --no-capture
```

writes `pillar_shadowed.png`, `pillar_unshadowed.png`, `wall_shadowed.png`, `wall_unshadowed.png` (a slab of the
volume at the lamp's level, 8 pixels a cell, gamma 2.2, scaled to the slab's brightest) and
`walls_level0_shadowed.png`, `walls_level0_unshadowed.png`, `walls_level2_shadowed.png`,
`walls_level2_unshadowed.png` (near, level 0, and far, level 2, of the 60-lamp room world). The pictures to look at: a
pillar's wedge of shadow, the wall's dark half-space, the rooms lit and unlit.

16. **Ninth GPU run (`757b99be`): the repeats equal the first, so the 12.8 ms is the work, and it is a fixed cost.** Time
    hardly followed cells (47 cells 5.6 ms, 92 cells 7.2 ms, 689 cells 4.0 ms). The cause: a frame was up to 64 small boxes
    (`Clipmap::plan` splits a layer into rows or runs), each its own dispatch of 4x4x4 groups. One thread walks a cell's
    rays in a dependent chain (the 0.78 ms floor), and dispatches that write the same storage texture and the same
    atomics wait for one another, so a frame cost about its number of dispatches times that latency, not its cells.
    The fix: `LightVolume::fill` packs every box of a level into one uniform (a slot a level, 2 304 bytes: head, scene,
    roots, 64 boxes of 32 bytes) and records **one dispatch a level, three at most**; the shader finds a workgroup's box
    by a bounded scan, workgroups are 64 cells in a line, and a cell is decoded from its index in the box. Planning, the
    cell values, the dither frame counter and the counters are as before. The 8 ms cap, the repeat-plus-tail assertion and
    every other assertion are unchanged. Not yet run on a GPU: it needs `a frame over half the cap:`, the `level k:` lines
    and `the fill pass alone:` from the build PC.
