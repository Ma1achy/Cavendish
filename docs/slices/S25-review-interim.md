# S25 interim review (before the final review)

Reviewer: a fresh-context agent that did not build the slice. No GPU tiers were run; the
quick tier was run (result at the end). The code was read at `main` `973b94d`.

**In scope.** #290 (TASK-S25-02, the baseline), #293 (TASK-S24-02, 64-bit keys and region
format 2), #294 (TASK-S25-03, the world store), #295 (TASK-S25-04, the octree updated on edit),
#296 (TASK-S25-17, no gaps), #298 (TASK-S25-10, chunks off the frame) and #300 (TASK-S25-11, one
buffer). #301 (TASK-S25-12) was merged too but is not reviewed here.

**Against.** `docs/slices/S25.md` §3 and §7.1–§7.7, `plan/REBUILD.md`'s S25 row,
`docs/research/performance-plan.md`, CLAUDE.md's quality bar.

Every finding below was checked against the code or the logs. Line numbers are at `973b94d`.

## Important

### I1. Natively, a stand-in is dropped as soon as what it covers is handed to a maker thread, and G1 never flies that configuration

- **Where.** `crates/cav-engine/src/world.rs:612-629` (`let_stand_ins_go`), called at the end of
  `hand_out` (`world.rs:500`).
- **What happens.**
  - `let_stand_ins_go` works out what still needs a stand-in from `self.queue` alone (line 619).
  - In background mode (`set_background(true)`), `hand_out` pops wanted items off the queue
    into `maker.in_flight` (lines 488-497). The refresh also leaves in-flight items out of the
    queue (`world.rs:407-411`).
  - So any region whose replacement is being made counts as "no longer waiting", and its
    stand-in is removed from `frame.chunks` or `frame.bricks` (lines 621-627) that same step.
  - Meanwhile `frame.waiting` does list the in-flight items (`world.rs:421-422`). The renderer
    therefore sees the region as waiting while the streaming has already dropped the brick
    standing in for it.
- **Failure scenario.**
  1. The native app turns towards a region it never drew. `engine.rs:346` sets
     `world.set_background(true)`.
  2. The level-1 brick wanted there is handed to a maker thread.
  3. In the same step, the coarser resident brick kept by the stand-in rule is dropped. That
     rule is §7.5's fix 3: "the streaming now keeps what it no longer wants while something
     wanted and waiting overlaps it".
  4. The renderer never drew that brick, so it has no GPU copy of its own. The region is a hole
     until the thread returns.

  This is the owner's "gaps while moving" report, in the configuration the owner uses.
- **Why no test sees it.**
  - `crates/cav/tests/gpu_holes.rs:169` builds a plain `Streaming::default()`; nothing in that
    file calls `set_background` or `set_background_meshing`.
  - Every G1 flight and every G1 control therefore runs the in-frame path. There, `make()` takes
    in what it pops within the same step, so a queue-only test is correct on that path.
- **Records to correct.**
  - §7.6's row "E5b moving camera … G1 (§7.5) … unchanged" claims coverage that G1 does not give.
  - §7.5's departure ("on one thread is the page's rate of making and meshing") leaves the native
    background path unflown, without saying so.
- **Wanted.**
  - Count `queue ∪ in_flight` as waiting in `let_stand_ins_go`.
  - Add G1 flights with both background flags on, using the current behaviour as the control arm.
    The flights cannot be made deterministic frame by frame with threads, so for example drain
    the maker at fixed points, or judge "zero holes" over the flight rather than per frame.

### I2. E2b is recorded as waiting on TASK-S25-08, but by the slice's own numbers pooling the towers cannot bring it to 0.2×; it needs the owner's word

- **Where.** `plan/PROGRESS.md:34` ("E2b and E1b are recorded missed, not moved: both wait on the
  towers read side by side (TASK-S25-08)") and `docs/slices/S25.md:449-456`.
- **The arithmetic.**
  - After an edit, every tower's read is made again (§7.4 decision: every cut touches the edited
    chunk's ancestors).
  - So `edited ≈ R` (the five towers' reads) and `fresh ≈ R + B`, where `B` is the octree build
    and the voxelising the edit skips. From §7.4's medians, `B ≈ 12.89 − 11.87 = 1.0 s`.
  - The ratio is `R / (R + B)`. Reaching 0.2× needs `R ≤ 0.25 s` for all five towers together.
  - E3's own target is ≤ 0.33× of 2.3 s, about 0.76 s for tower 1 alone. Even with the towers
    perfectly parallel and E3 met, `R` stays near 0.8 s or more, so the ratio stays around 0.4–0.5
    or above.
  - TASK-S25-08 speeds up the numerator and the denominator's read term alike. Only "a patchable
    read" (`plan/IDEAS.md:443`) changes the shape.
- **Failure scenario.** The slice reaches its record (TASK-S25-15) with E2b missed and no
  question asked. The brief says a criterion "changes only with the owner's word, written into
  `plan/PROGRESS.md` as a question" (§3.2), and that has not happened.
- **Wanted.**
  - Correct the PROGRESS line.
  - Write the question for the owner now, with these numbers: keep E2b as a recorded miss,
    restate it (for example, the octree and the chunks after an edit ≤ 0.2×, which is met:
    18.6 ms against 785 ms), or fund a patchable read.
  - E1b (0.72×) may well be reachable through TASK-S25-08 and can stay as it is.

## Minor

### M1. Store-key completeness is tested only for box geometry

- **Where.** The keys are in `crates/cav-sim/src/world/store.rs:106-160`. Every key miss the
  tests exercise is a box moved, resized, added or removed:
  - `store/tests.rs:83-97`
  - `octree/edit_tests.rs:44-76`
  - `cav-engine/src/forward.rs`, `a_second_read_of_an_unchanged_world_is_kept`
- **What is untested.** Both E2 worlds have a `Patch` base (`cav-sim/src/dev.rs:650`, `734`).
  No test changes a material's density, a material index, a terrain piece, or the base.
- **What I checked.** By reading, the keys are complete: the grid, the base as JSON, and each
  piece's material index, density and kind as JSON, in order. `Aim`, `Instrument` and
  `WorldReadSpec` are destructured field by field. The tree key uses the voxeliser's own
  `bounds().overlaps` filter. `Overlap`'s wider bounds only decide whether the voxeliser runs,
  never what it makes. I found no input that serves a stale entry.
- **Failure scenario.** A later change drops `.float(density)` at `store.rs:124-126`, or stops
  hashing the base. Every test still passes. Changing a material's density in the inspector then
  serves the old octree and towers' reads: a wrong gravity reading, silently.
- **Wanted.** One test whose edits include a density change, a material swap, a terrain edit and
  a base change (plane density, then a sphere layer). Each must miss, and each must equal a fresh
  read.

### M2. A full quad buffer re-meshes every frame and never sets `full`, and the arena only fragments

- **Where.** `crates/cav-render/src/world.rs:1688-1706`.
- **The `full` gap.** When `QuadArena::take` returns `None`, the code pushes a note and
  `continue`s, but never records `self.full`. The vertex and slot caps do record it
  (lines 1666-1670). So the chunk stays in `to_mesh`: it is meshed and thrown away every frame,
  and the `idle` fingerprint never holds. That breaks S4's rule that nothing is re-meshed at a cap.
- **The fragmentation.** `QuadArena` (lines 297-332) never splits or merges blocks: a freed
  class-`c` block serves only class `c`, and `top` only grows. A long session whose mesh sizes
  shift can exhaust `top` with most of the 48 MiB free, and then chunks go undrawn.
- **Tests.** None reaches the full path, or reuses blocks across many frames.

### M3. Stale off-frame meshes are rejected by the code, but no test shows it

- **Where.**
  - The acceptance test is at `crates/cav-render/src/world.rs:1553-1558`: `Arc::ptr_eq` on the
    cells, and the neighbours unchanged.
  - The only test, `crates/cav/tests/gpu_off_frame.rs:23-62`, lets the streaming settle first,
    so neither condition can ever be false during it.
- **Failure scenario.** Delete the condition and every test passes. A mesh made before a
  neighbour arrived would then be accepted and show its buried faces.
- **Note.** The code is correct by reading: the returned tuple holds the `Arc`, so a reused
  address cannot fool `ptr_eq`.

### M4. E5b's same-world test never asserts that a late arrival was let go

- **Where.** `crates/cav-engine/src/world.rs:736-747`.
- **The gap.** After `step(64, ∞)`, about 2 × threads items are in flight. Nothing checks that
  any of them is outside `there`'s keep set.
- **The control does not break it.** The control (camera left where it was, lines 750-754) does
  not break the `keep.contains` filter at line 476.

### M5. E7's same-pixels control moves the camera rather than breaking the one-buffer path

- **Where.** `crates/cav/tests/gpu_one_buffer.rs:76-79`.
- **The gap.** Moving the camera 10 cm shows that the comparison can see a change, not that a
  fault in the path would be caught. The faults that matter are a wrong `draws` start, a block
  reused while live, or a wrong slot. One such arm would do: for example, an off-by-one in the
  draws' first quads under a test flag.

### M6. §7.7's numbers mix sets and count a run that was not quiet

- **Where.** `docs/slices/S25/onebuffer/measure.log`.
- **The after-runs.** "After" is the second set's runs (6.59, 6.27, 6.25). Its `fly-after-1`
  (line 21) is logged as "LOAD 51 % … not quiet" but is counted.
- **The before-runs.** "Before" is the first set's (14.63, 14.32, 19.00), about 20 minutes
  earlier, so before and after were not alternated.
- **A wrong number.** "After TASK-S25-10 alone it was 2.46": the log's S25-10 runs (lines 5, 8,
  11) give CPU p50 2.748, 2.582 and 2.459, a median of **2.58**.
- **The verdicts.** The ratios still hold with the second set's one quiet before-run (14.63).
  The record should say how the runs were chosen.

### M7. §7.2's E3 check departs from the quiet rule without saying so

- **Where.** `docs/slices/S25.md:348`.
- **The departure.** It was run at normal priority, with a 12 s window sampled every 0.8 s (the
  rule asks for 30 s at 1 s, below normal). The before-runs were at loads of 12–41 %.
- **Impact.** The row is informational ("no change expected"), but the departure should be
  marked as one.

### M8. The new seams are missing from ARCHITECTURE's seams table

- **Where.** `docs/ARCHITECTURE.md:101-110`.
- **What is missing.** `world/maker_native.rs` / `maker_web.rs` and `world/mesher_native.rs` /
  `mesher_web.rs` appear only in the "where things live" rows (lines 347-348). The recipe
  `docs/extending/the-web-build.md:62` (step 2) asks for a row in the seams table.

### M9. A panic on a maker thread strands its job

- **Where.** `crates/cav-engine/src/world/maker_native.rs:42-50`.
- **Failure scenario.**
  - A panic in `made` leaves its `Want` in `in_flight` for good. `refresh` filters in-flight
    items out of the queue (`world.rs:407-411`), so that chunk is never queued again,
    `pending()` stays above zero, and `settle_world` waits out its whole patience.
  - A panic while the cache's mutex is held poisons it. Caching then stops silently (`lock().ok()?`).

### M10. A region conversion is not atomic

- **Where.** `crates/cav-engine/src/world/cache_native.rs:104-105` (`create_new`, then
  `write_all`).
- **Failure scenario.**
  1. The process is killed, or the disk fills, during the write.
  2. A truncated format-2 file is left behind.
  3. From then on it is "a file that is there but cannot be read": that region's chunks are made
     again and never cached. The format-1 file is never tried again.
- **Wanted.** Write to a temporary name in the same folder and rename it.

## Nits

- **The `2^52` claim.** `crates/cav-core/src/voxel/world.rs:55` says `32·key + 31` "stays below
  `2^52`". At `key = MAX_KEY = 2^47` it is `2^52 + 31`. The property that matters (below 2⁵³,
  exact in `f64`) holds, and `ChunkKey::new`'s doc says 2⁵³. §7.2 repeats "below 2⁵²".
- **K1's control.** The control (`world.rs:971-980`) is arithmetic on `i32` in isolation. It
  passes whatever the code under test does. It records why the change was made rather than
  guarding it.
- **`claim` and cancellation.** `WorldStore::claim` (`store.rs:413-420`) waits without asking
  the caller's `cancelled`. Natively, a reading job for a newer world waits until the older
  read's current tower finishes (up to a tower's ~2 s). In a page, `Condvar::wait` is
  unsupported without threads; it is reachable only if a read panicked and left its key busy.
- **A comment in `Entries::put`.** At `store.rs:302-303`, "the newest fits by itself" does not
  hold for a tree: a new tree is evicted before any class-1 entry. That is harmless, but the
  comment is wrong.
- **floors.txt.** The TASK-S25-02 comment sits under the oracle block (`xtask/floors.txt:107`),
  but its tests are quick ones.
- **Long lines.** `crates/cav-render/src/world/mesher_native.rs:2` runs past the line width
  (rustfmt does not wrap comments).
- **Hash collisions.** The store's keys are 64-bit FNV-1a. A collision would serve a stale entry
  silently. The odds are negligible for the sizes here, but the choice is unrecorded.

## Checked and found sound

- **Key widening.**
  - `ChunkKey` is three `i64` within ±2⁴⁷, clamped in `bricks_of`.
  - Region format 2 is offset arithmetic throughout (`slot_position`, `KEY_BYTES`), with no
    leftover `12` or `18`.
  - The wire's item sizes (25, 33, 37) match the bytes read.
  - No key is narrowed to `i32` anywhere in `cav-*` (grep). The remaining `as f32` casts are of
    positions: TASK-S24-03's.
  - `convert_v1` checks the magic, the version, the hash, the region, the slot bounds, each
    record's key through `ChunkKey::checked`, its slot, and its decode, before anything is kept.
    It refuses rather than half-converting. Its tests include negative keys, five refusals and a
    real S5 fixture with a damaged-byte control.
- **Cache invalidation.** I found no stale path; see M1 for what I checked.
  - The tower read's key leaves out the readout. The sole guard is
    `a_world_read_does_not_depend_on_the_readout`, and that holds because `per` (which is in the
    key) does not depend on the readout: the engine test's hit counts show it.
  - An edit's octree (`update_with` and `assemble`) matches a fresh build. A parent is reused only
    when no descendant's chunk was made or vanished and its mask is unchanged. The dirty set
    propagates level by level, and the sums use the same order and arithmetic as a fresh build.
    Any held octree on the same grid and base is a valid `before`.
  - E2's main test asserts that the store took the update path. Its stale-ancestor control
    exercises every parent.
- **Threads.**
  - An old world's results cannot land in a new one: the maker is replaced on a hash change, its
    channel dropped, and the streaming reset.
  - Nothing on the frame joins a thread.
  - The queues are bounded: 2× threads for the maker, 16 a thread for the mesher.
  - Two reads of one world at once make it once, with a control.
- **Quads.** 29 bits in word 0 and a 16-bit slot for 8,192 slots. `vs_quad`'s binary search
  needs the draws sorted with the first start at 0, which they are.
- **Oracles and tolerances.**
  - No tolerance or oracle moved, and no §3 criterion was edited after #289 (`git diff 29a14bf
    HEAD`: the only removed line is "(To be filled by the measurements.)").
  - `docs/validation/` is unchanged since `s5-the-world-octree`, as §7 says. The report has not
    been regenerated and committed in this slice yet (TASK-S25-15).
  - The one changed assertion, the finest stand-in in `clipmap.rs`, is a recorded change of
    behaviour.
- **Records.**
  - E1b and E2b are recorded as missed, not moved.
  - The baseline's load exception (30–41 % floor) is recorded.
  - §7.6's medians match `offframe/measure.log`.
- **Docs.** ARCHITECTURE's rows for the store, the keys, the octree update, streaming and
  drawing are true to the code. `docs/extending/a-world-piece.md` step 7 is true to `WorldKeys`.
  Public items in `store.rs` and `region.rs` are documented with units where they have them.

## Tiers

`cargo xtask quick` (this worktree, 4 jobs, cold build): fmt and clippy clean, **825 of 825 pass, at the floor** (nextest 44.6 s; 534 s in all with the cold build, not a warm-budget measurement). The gpu, slow, oracle and validate tiers were not run.
