# S25 second interim review

Reviewer: a fresh-context agent that did not build the slice. The code was read at `main`
`e77b4a1` (line numbers are there). No tier was run, because the PC was shared with a builder's
timing run. One probe was run (Chrome's shader compiler, I1); a second (I2's thread count) was
written but could not be run.

**In scope.** #306 (TASK-S25-19), #307 (TASK-S25-05), #308 (TASK-S25-20), #309 (TASK-S25-21),
#310 (TASK-S25-22), #311 (TASK-S25-08, the pool) and #312 (TASK-S25-23). #313 (TASK-S25-25) was
merged too and is not reviewed here, except where the pool reaches it.

**Against.** `docs/slices/S25.md` §3, §3.1, §3.2 and §7.10–§7.16; the first interim review
(`docs/slices/S25-review-interim.md`); CLAUDE.md's quality bar; `docs/ARCHITECTURE.md`.

Every finding below was checked against the code, the logs or a probe. I2 is the exception: it
rests on reading the code and rayon's semantics, and its probe still has to be run.

## Important

### I1. The world's shader does not compile in Chrome: `^` mixed with `*` without parentheses

- **Where.** `crates/cav-render/src/world_render.wgsl:394` (TASK-S25-19, the dither on the world's
  cells):
  `var threshold = hash_unit(in.brick ^ (c.x + 32u * (c.y + 32u * c.z)) * 2654435761u);`
- **What happens.** WGSL's grammar gives `^`, `&` and `|` unary expressions as operands only
  (`binary_xor_expression '^' unary_expression`); `a ^ (b) * c` is not a WGSL expression. naga
  (native, and every gpu test) parses it with C's precedence, as `a ^ ((b) * c)`, so nothing
  native sees it. In a page, wgpu's WebGPU backend hands the WGSL text to the browser, and Chrome
  and Edge compile it with Tint, which follows the grammar.
- **Probe.** The concatenated module (`world_render.wgsl` + `world_common.wgsl`, as
  `world.rs:1023` builds it) given to `createShaderModule` in Chrome headless with WebGPU (this
  PC, NVIDIA Turing), through the DevTools protocol. As it is on `main`, `getCompilationInfo`
  reports **1 error, line 394: "mixing '^' and '*' requires parenthesis"**. With only that
  expression parenthesised (the control), **0 errors**.
- **Failure scenario.** Since #306, the Pages build makes the world's pipelines from a module that
  Chrome and Edge refuse (`Renderer::new` makes them for every renderer, `renderer.rs`). Any frame
  that draws the world then records into an invalid pipeline. At the least, no chunk or brick is
  drawn in the page; since WebGPU invalidates the whole command buffer, the pane's frame is likely
  not submitted at all. The owner's fast-flight report came from the page, so this is the build
  he would look at next. No tier compiles WGSL to the spec: the gpu tier is native (naga), and
  `cargo xtask web` checks the wasm, not the browser's shader compiler. Firefox (naga) is
  unaffected.
- **Wanted.** Parenthesise: `in.brick ^ ((c.x + 32u * (c.y + 32u * c.z)) * 2654435761u)` (the
  value naga computes today, so no picture changes). Then a check that holds every shipped WGSL
  module to the spec's grammar in the quick or web tier, with a planted `a ^ b * c` as its
  control. naga cannot be that check, since it accepts this. Chrome headless (as in the probe)
  would do, or a lint that refuses a bitwise operator next to an arithmetic one without
  parentheses.

### I2. Nested pool steps run on up to eight threads whatever count is asked for

- **Where.** `crates/cav-sim/src/pool/workers_native.rs:12` makes the pool with
  `read::threads().clamp(8, MAX_WORKERS)` workers, at least 8. `pool::run`
  (`crates/cav-sim/src/pool.rs:69-75`) promises "on at most `threads` threads", but bounds only its
  own lanes. A step started inside another (each tower's read inside `read_world_in`'s
  `pool::map`, `world.rs:1139`; the leaves' blocks inside a tower, `world.rs:609`; the local
  expansion's samples) spawns its lanes on the same pool, and any idle worker steals them.
- **How it was checked.** By reading, against rayon's documented behaviour: `ThreadPool::scope`
  pushes `scope.spawn` jobs onto the current worker's deque, and any idle worker of the pool may
  steal them. A run-time probe was written but not run, because the build cache was locked by
  another agent and the retry was not permitted. The probe: `pool::on_threads(n, …)` with an outer
  `map(threads(), 8, …)` whose blocks each run an inner `map(threads(), 8, …)` of 20 ms sleeps,
  counting the most blocks running at once. The expected result is up to min(n², 8) for n = 2
  or 3. The builder should run it first; if it shows at most n, withdraw this finding.
- **Failure scenarios.**
  - On a machine with 4 cores, `read::threads()` is 3 ("the window keeps one"), but a world read
    keeps all 8 workers busy (3 towers' lanes × 3 lanes each, capped by the pool) on 4 cores: the
    window's frame is starved while a read runs. Before #311 the read used 3 threads (each step
    a `thread::scope` of 3, the towers one after another).
  - `CAV_THREADS=2` (documented as the read's thread count, `read.rs:772-777`) does not hold a
    world read to 2 threads.
  - E4 "on 1, 2 and 8 threads" runs its 2-thread arm on up to 8 threads. The bits are still
    compared (block order is fixed), so E4 itself holds, but the arm is not what it says.
  - X3 (§3.1: the pool's threads ≤ `read::threads()`) is not held; §7.15 records only that
    "cores − 2 while a window draws" is not built.
- **Wanted.** A bound that holds under nesting: a pool of exactly `read::threads()` workers (one
  pool a count, for tests), or a step inside a step that takes no more lanes than are free, and a
  test that counts the blocks running at once against the asked count (the probe above), its
  control the present pool.

### I3. The stand-in detector judges the renderer by the renderer's own regions

- **Where.** `crates/cav/tests/gpu_holes.rs:699-711` (`stand_in_overlap`, TASK-S25-23). A pixel is
  `over` only when F shows a stand-in whose region tag equals the region tag of the ready item R
  shows there. Both tags are the renderer's own `stand_in_groups` output
  (`crates/cav-render/src/world.rs:2193-2196`, written into the tag by `region_tag`).
- **What it cannot see.** A stand-in drawn over a ready item that the renderer put in a different
  region from it. That is exactly the fault class of the wiring around `stand_in_groups`: which
  items are passed as ready, at which level, keyed how.
- **Failure scenario.** A later change passes only the near chunks as ready (drops the
  `far.iter()` chain at `world.rs:2195`). Every ready brick is then region 0; a coarse stand-in
  brick over a finer ready brick of its region draws there (stencil 0 ≠ its region) — the owner's
  z-fighting, back. In the detector: R's tag is region 0, F's a stand-in of region g ≠ 0, so not
  `over`; Z's nearest is the stand-in (its ground a cell above), so it counts as `in_front`, and
  `missing` only if F differs from Z, which it does not. Every assertion of
  `gpu_no_stand_in_over_what_is_ready` passes. §7.13's detector (any difference from the picture
  without stand-ins) would have caught it; §7.16 restated it by region.
- **Why the unit test does not cover it.** `stand_in_groups_are_the_overlapping_regions` checks
  the function against a brute force, not what the renderer hands it.
- **Wanted.** The detector to find "own region" from geometry, not from the renderer's labels: for
  example, tag each item by its `(level, key)` (an index into the frame's item list read back
  from the renderer) and judge `over` as "F shows a stand-in whose box overlaps the box of the ready
  item R shows" (`clipmap::ancestor`). Its control: the wiring fault above (a test flag that drops
  the far items from the regions) is caught.

### I4. E7 against the baseline is recorded "at the line" where two of its three ratios are over it

- **Where.** `docs/slices/S25.md:997` (§7.16).
- **The numbers.** Frame p99 8.69 / 14.41 = **0.603×** against ≤ 0.6×; CPU p99 6.31 / 12.53 =
  **0.504×** against ≤ 0.5×; CPU p50 1.17 / 2.35 = 0.498× (met). The Met column says "at the line
  (main the same)", and `plan/PROGRESS.md:106-107` says "the frame within main's spread", which reads
  as met.
- **Also.** The baseline's runs were "earlier in the same session", not alternated with the
  after's (the first review's M6 asked for exactly this). §7.14's E7 row (`S25.md:915`,
  "yes (not quiet)") counts runs at 19–24 % load as met; the brief's quiet rule says such a
  measurement does not count.
- **Failure scenario.** The record (TASK-S25-15) carries E7 as met when, by the brief's own rule
  (§3.2: "a speed criterion that is missed is recorded as missed, never moved"), frame p99 and CPU
  p99 are missed by the slice's last quiet measurement. Rounding to two digits moved the criterion.
- **Wanted.** Mark both "no (0.603×, 0.504×)" until a quiet, alternated run says otherwise, and
  mark §7.14's not-quiet verdicts as not counted.

## Minor

### M1. The cap on the buried-face walk was tuned on two steep views; a grazing view is untested

- **Where.** `crates/cav-render/src/world_render.wgsl:36` (`MAX_BURIED_STEPS` = 16) and the walk
  at `:320-361`; the test views at `crates/cav/tests/gpu_flicker.rs:266` (pitch 89° from 114 m,
  pitch 75° from 60 m).
- **Why it matters.** A ray that slipped under the ground at a shared face by about a cell has to
  go back about `1 / tan(elevation)` cells to leave it. At 75° that is under one cell; at 3.6° it
  is 16, at 2° about 29. §7.14 found that 8 cells still left 5 line pixels at the steep views. Past
  the cap the entry face is kept, which is the line.
- **Failure scenario.** The walk camera (eye 1.7 m up) looking along the street: the ground past
  about 27 m is seen at under 3.6°, and the lines at the bricks' edges can come back there. No
  test looks.
- **Wanted.** A grazing view (for example pitch 3° and 5° over the flat ground) added to
  `gpu_no_lines_at_the_bricks_edges`, its criterion written before it is flown. If it fails, a cap
  scaled by the ray's elevation (the walk back is cheap where it ends early; the cost §7.14 found
  was bricks buried whole).

### M2. §7.10's V1 row says one value moved; four did

- **Where.** `docs/slices/S25.md:711`. `git diff 93e6d9d^1 93e6d9d -- docs/validation/report.json`
  moves `oracle.scaffold_single_mode_paths` (8.2224e-8 → 8.2140e-8) and also
  `oracle.script_scaffold_series` (2.05455191e-4 → 2.05455190e-4),
  `oracle.script_scaffold_multimode_series` (last digits) and `oracle.scaffold_multimode_paths`
  (1.02668e-9 → 1.02675e-9). "Every other case the same bits" is not true.
- **Impact.** All within their tolerances, by wide margins. But V1 asks for every moved value to
  be listed, and the record's claim was made from the report's four printed digits, not the bits.

### M3. E4b and E1b are met on runs above the quiet line, with no log kept

- **Where.** `docs/slices/S25.md:943-944` (§7.15). "Load 12–18 %": at least one run counted was
  over 15 %. E4b's median, 5.32×, is 6 % over its criterion, and one of its three runs is 4.41×.
- **Also.** No `measure.log` or `measure.ps1` for §7.13–§7.16 is in `docs/slices/S25/` (§7.1–§7.10
  kept theirs), so none of these numbers or their loads can be checked.
- **Wanted.** The logs committed; E4b run again quiet before the record calls it met.

### M4. The pool can hold a quick reading behind a series read

- **Where.** `crates/cav-sim/src/pool/workers_native.rs:25-33`. The engine's two forward threads
  (`cav-engine/src/forward/threads.rs`: the series and the playhead's reading) now share one
  pool. A thread waiting in a rayon scope runs other queued work meanwhile, including the other
  read's lanes; a lane loops until its step's blocks are gone, and `read_world_in`'s outer lane
  loops over towers (about a second each on town).
- **Failure scenario.** While the series reads town, a playhead reading whose scope's thread
  steals one of the series' tower lanes cannot return until that lane runs out of towers. Before
  #311 the two reads had threads of their own. Not measured here.
- **Wanted.** A measurement: a reading's wall time alone and beside a town series read, before
  and after #311. If it regresses, the reading on its own pool (or its steps on its own thread).

### M5. E4 has no control that a thread-dependent sum would be caught

- **Where.** `crates/cav-sim/src/world/store/tests.rs:250-272`. The pool's own tests show more
  than one thread takes blocks; nothing shows the read's comparison would see a sum made in
  completion order. A fault arm (a test flag that adds the leaves' blocks in the order they
  finish, `world.rs:597-610`) should make the 1-, 2- and 8-thread reads differ.

### M6. ARCHITECTURE and `cav-sim`'s header contradict the pool

- `docs/ARCHITECTURE.md:18`: `cav-sim` "must not … hold state between calls; … start threads
  that outlive a call". The pool's workers are made once and kept for the process
  (`pool/workers_native.rs:9`).
- `crates/cav-sim/src/lib.rs:24`: "Its one piece of state is [`assets`]". The pool is a second.
- The pool is a seam (`pool/workers_native.rs` / `workers_web.rs`, chosen at `pool.rs:62-67`) but
  is not in ARCHITECTURE's seams table (`docs/ARCHITECTURE.md:101-111`), which the recipe
  `docs/extending/the-web-build.md` step 2 asks for: the same gap as the first review's M8.

### M7. 255 stencil values with 192 measured, and only at 160 m/s

- **Where.** `crates/cav-sim/src/world/clipmap.rs` (`MAX_STAND_IN_GROUPS`); §7.16 measured the
  most regions in a frame at 192 (the dive at 160 m/s). The 1,000 and 3,000 m/s flights, where
  more regions wait at once, were not counted.
- **What happens past it.** The regions past 254 share 255 and mask each other as before -23, which
  is stated, said in the notes and safe (no hole, no stand-in over its own region). But groups are
  numbered in `standing`'s order, so which regions share changes from frame to frame: a nearer
  stand-in can show and hide frame by frame in that regime.
- **Wanted.** The regions counted on the fast flights; if they pass 255, said in §7.16.

### M8. The narrowed detectors leave a large unjudged set

- **Where.** §7.13 (`edges`: 49,099 unjudged pixels over the dive) and §7.16 (pixels where the two
  codings disagree). Both narrowings were made after the first measurement found pixels; both are
  recorded, and the controls still find millions. But the unjudged set is the very place a
  stand-in meets a ready item's edge.
- **Wanted.** The detector's pictures drawn at one sample a pixel (a `PaneTarget` without MSAA
  for the test), so that no pixel is mixed and nothing need be left out.

## Nits

- **`on_threads` and `with_asked` are not panic-safe** (`pool.rs:43-56`): a panic in `f` leaves
  `ASKED` set on that thread. Harmless today (only tests call `on_threads`), but a guard type is
  two lines.
- **`rayon = "1.11"`** (`Cargo.toml`) is not pinned with `=` as most of the workspace's
  dependencies are.
- **The exact test's points** (`kernel.rs`, `the_invariant_coefficients_are_q_terms_exactly`)
  check "more distinct `(σ₂, σ₃)` than coefficients", which does not by itself prove the
  polynomial identity (points on a curve could miss a difference); checking that the evaluation
  matrix has full rank would. With this many points it is very likely fine.
- **E3a's control** is a part in 10⁹, not one ulp (recorded as a departure in §7.10, with a sound
  reason).

## Checked and found sound

- **The invariant series.** `INVARIANT`'s supports are exactly the monomials `σ₂^i σ₃^j` with
  `2i + 3j ≤ l/2` (2, 3, 4, 5, 7, 8, 10 terms). The exact test re-derives `q_terms` in `i128`
  rationals (overflow would panic in a debug test, not pass silently) and compares at every
  rational point of the sphere with denominator ≤ 15, with a numerator-off-by-one control. The
  1e-15 test scales each term by the widest `s/2R` the kernel takes it at, which is the right
  reading of "within 1e-15 of the monopole". Horner's nesting (`kernel.rs:189-200`) is right, and
  `q` for `l < 4` or odd is 0 as `q_terms`' empty table gave.
- **The pool's determinism.** Every step combines by block index: `open` sorts by index, the
  leaves' blocks sum in block order, the towers come back from `map` in tower order, the body's
  pieces are sorted by index. The bits cannot depend on the threads. Panics reach the caller;
  poisoned slots are taken. No lock is held across a nested step (the `cuts[at]` guard ends with
  its `let … else`). `claim` is taken on the caller's thread before any pool step, never inside a
  lane, so a worker never blocks on it.
- **Native-only rayon.** `rayon` is a `cfg(not(target_arch = "wasm32"))` dependency of `cav-sim`
  only; `workers_web.rs` makes no thread and `read::threads()` is 1 in a page; the source check
  has a planted-spawn control.
- **The stencil scheme.** Ready items `Always`/`Replace` on depth pass, `Keep` on depth fail, so
  each sample holds the region of the nearest ready item; stand-ins `NotEqual`, write mask 0;
  cleared to 0 each pass; one pipeline a kind with the reference set a run. The runs are built in
  the order the draws and the quad starts are written, so `vs_quad`'s search still holds.
  `stand_in_groups` agrees with the brute force by reading too (holders found through ancestors,
  a ready item at or below the finest stand-in's level never a holder). Past 255 regions: shared,
  said in the notes, no holes.
- **The buried-face walk.** The neighbour across the entry face, the shift by 32 cells, the
  backward boundaries (`behind`), the face drawn (`face_of(a, −back[a])`), the step into the next
  brick and the fallback to the first hit at the cap are all right by reading.
- **The world-cell dither.** The brick's number is a hash of its key and level, stable as it moves
  slots; the threshold a PCG hash of it and the cell. The control (`dither_in_the_screen`) and the
  missed 0.25× criterion are recorded, with the question to the owner.
- **The depth with a stencil.** `Depth32FloatStencil8` asked for natively and in the page where
  the adapter has it, `Depth24PlusStencil8` otherwise; no pane or pipeline is left on the old
  `Depth32Float` (grep).
- **No tolerance moved and no oracle weakened** in #306–#312: `report.json` changed only in
  #307's four measured values (M2); `floors.txt` only rose, each rise commented.
