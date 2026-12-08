# A professional profiler and debug tooling, for people and for agents

> Research note for the profiler tasks TASK-S25-35 … 45 (the owner's ruling of 2 Dec 2026: Cavendish gets a
> proper, full profiler and debug tooling, usable in the app and headless, and designed first for the AI agents
> that do the optimisation work). Method note, not a slice brief. Written 2 Dec 2026 on branch
> `research/profiler`. GPU-free; no engine code was changed.
>
> **Sources.** Each reference in §12 carries a status: **S** = a search this session returned the passage or
> the page's summary (the page was not read in full); **M** = from memory, *not* checked, a pointer to read;
> **R** = this repository's own code or documents; **D** = derived here; **X** = measured here (§2.5).
> The measured numbers are from a cloud VM (Xeon 2.3 GHz, 4 vCPU, Linux), not the build PC: they are floors
> and orderings, not the build PC's numbers. The tasks re-measure on the PC before any bound is kept.
> The statistics (§6.3, §6.4) are checked by seeded simulations, `docs/research/profiler/stats_sim.py`
> (numpy and scipy; output `stats_sim.out.txt`): every power, false-flag and coverage figure quoted is that
> script's, and where a first draft of this note was wrong (n = 7 pairs with Benjamini–Hochberg detects
> nothing) the script shows it. Requirement ids carry the prefix `PR-` (profiler requirement) so they do not
> collide with the slices' own (G1, E7, …).

---

## 0. Answer in brief

1. **One facade, our own, thin: a `cav-prof` crate** (no dependencies but `web-time`; no `unsafe`) with
   `span!`, `count!`, `gauge!` and `tag!` macros. It records into per-thread buffers, with a compile-time
   switch (feature `prof`: off means the macros expand to nothing) and a run-time switch (one relaxed load).
   It writes a Chrome/Perfetto JSON trace and a versioned JSON summary of its own. **Not** `tracing` as the
   instrument: measured 155 ns a span with an empty registry and 1,100 to 1,340 ns with `tracing-chrome` (§2.5), two
   and a half to twenty times ours, and its model (events with formatted fields, a subscriber that sees each one) is
   not the one an agent needs (aggregates, counters, a schema). **Not** `puffin` as the instrument (122 ns,
   frame-oriented, `puffin_egui` pins an `egui` version while this workspace pins `=0.37.0`), though its
   scope macro is the shape we copy. **Tracy** (72 ns, live, the best viewer there is) is an optional back-end of the same macros, for a
   person on the dev PC; **no paid profiler is used** (the owner's ruling of 7 Dec 2026, §12);
   Optick is rejected (Windows only, last released 2020). The facade means no engine code names a vendor.
2. **Counts beside times, as a first-class kind.** Deterministic work counters (leaves read, nodes visited,
   series terms, kernel calls, bytes uploaded, draw calls, cache hits and misses, …) are exact and
   thread-count-independent, so an agent can prove a change does less work on a loaded Windows PC where a
   time proves nothing. The summary, the diff and the regression tier treat the two differently: counters
   are compared exactly, times statistically.
3. **GPU time with no stall, portable.** Today's timestamps (`renderer.rs`) create a query set and two
   buffers each frame and block on `device.poll(wait)` after submit, which makes the CPU columns of a timed
   run useless (S25 §7.1) and uses `TIMESTAMP_QUERY_INSIDE_PASSES`, which the page does not have. The plan: a
   ring of query sets, read back two or three frames late with `map_async`, pass-level `timestampWrites`
   everywhere (the web's `timestamp-query`, coarse: 100 µs in Chrome), the inner marks only natively;
   pipeline statistics natively and opt-in; a ledger of GPU bytes by buffer kind.
4. **Memory by two honest views, not one clever one.** The counting allocator (exact live, peak, count; per
   span: bytes and allocations made) in a crate that may hold the `unsafe`, off in shipped builds; and each
   subsystem *reporting its own resident bytes* against its cap. The gap between the two (unaccounted) is
   the leak detector, with a control that plants a leak.
5. **Outputs an agent can use without a viewer.** `cav profile run <scene> --script …` writes
   `trace.json` (Perfetto), `summary.json` (schema `cav-profile/1`, with a JSON Schema file) and `summary.txt`
   (≤ 40 lines): top spans by self and by total time with their call paths and source lines, the work
   counters, the frame histogram and the budget overruns, and **which spans differ in the slow frames**.
   `cav profile compare` alternates two binaries over **12 pairs of runs** and prints per-span change with 95 %
   intervals, flagging only what is significant by one stated rule (a paired *t* on log ratios, Benjamini–
   Hochberg over at most 20 spans, a 2 % size floor): power 0.94 at +5 % and σ = 3 %, false-flag rate 4 to 5.5 %
   with nothing changed, interval coverage 0.95 (§6.4). Seven pairs cannot do it (§6.4); exit codes and a
   one-line verdict are for scripts.
6. **The panel and the debug views come out of the same data.** The in-app panel (frame budget bar, CPU and
   GPU timeline of the last N frames, read share, preview/refine and bake/stream fronts, memory by
   subsystem, counters) and every debug view (overlays, leaf bounds, LOD cut, octree depth, bands, cache hit
   rates, stream queue) are reachable by console line, CLI and MCP tool, because they are rows of one table
   (principle 11), and each has a JSON form and a short text form.
7. **Regression guarding that cannot fail on the slow build PC.** A `perf` tier compares a run with a stored
   baseline: **work counters fail the tier** (they are machine-independent, so they are correctness-like);
   **times never fail on the build PC**, are recorded as a trend (`docs/perf/history.jsonl`), and fail only
   on a machine marked as the performance machine, with a noise model.
8. **Eleven tasks, TASK-S25-35 … 45** (§11; 31 to 33 went to the ray-query work and 34 is reserved for splitting
   the slow G1 flights), each with exits and tests that have a control arm: profiling on gives the same bits as
   off (control: a poison that reaches the engine's own hash is caught); overhead below a bound written before
   measuring, by arithmetic from microbenchmarks and counted sites, not by noisy whole-app pairs (control: a
   planted per-span delay trips it); a named-span attribution floor and trace totals that agree with `cav bench`
   (control: removing a hot span is seen); the summary detects a planted slowdown and does not flag a no-change
   run.

---

## 1. What exists today (read in the code, [R])

| What | Where | Gap for this note |
|---|---|---|
| GPU timestamps: five times per frame (`cull`, `ground and bodies`, `chunks`, `bricks`, `lines`) | `cav-render/src/renderer.rs` ~470–590, `world.rs` ~2737; enabled by `CAV_GPU_TIMING` in `cav-gpu/src/native.rs` | A query set and two buffers made **every frame**; `device.poll(wait_indefinitely)` right after submit (a stall); needs `TIMESTAMP_QUERY_INSIDE_PASSES` (native only); five fixed slots, no names; the result is a `[f64; 5]` read by the bench |
| `cav bench flythrough / read / tower / lod-radii` | `cav/src/bench.rs`, `main.rs` | CSV columns per frame (`ms, poll_ms, draw_ms, mesh_ms, … gpu_*_ms, cpu_ms`); p50/p99 trailer; no spans, no call paths, no counters beyond the CSV |
| `cargo xtask profile -- <program>` | `tools/sampler/` (S25-02) | A Windows **sampling** profiler (folded stacks, self/inclusive shares): finds *where*, not *how often* or *how much work*; stays, complementary |
| `cav-memtest::Counting` | `cav-memtest/src/lib.rs` | A counting allocator, **tests only**, "must not be linked by anything that ships"; live and peak, no counts, no attribution |
| `Streaming` counters | `cav-engine/src/world.rs` (`made`, `cached`, `let_go`, `bytes`, the queue) | Fields, not a registry; reachable only by `stats`-like queries |
| `stats` console command → `Stats` | `cav-engine/src/command.rs` ~919 | Scene facts only (towers, journal, digest), no performance |
| `--measure` | `cav-app/src/window/native.rs` | S20's budgets (a frame of the window's drawing, a walker's step) printed with no window and no GPU: the pattern of "a budget in code" |
| Overlays | `ViewCommand::Overlay`, the overlays popover (`cav-app/src/header.rs`), `LodFrame` boxes | Reachable from the console as view commands; the rest of the debug views (bands, leaf bounds, octree depth, stream queue) are not one table |
| MCP | `cav/src/mcp.rs`: nine tools (`scene_*`, `command`, `log`, `figure`, `render_view`); a test scans for the count | No profile tool; adding any changes that test's count (control for the scan stays) |
| The read's pool | `cav-sim/src/pool.rs`, `pool/workers_native.rs`: `rayon`, threads named `cav-read-{n}`; `CAV_THREADS`; no threads in a page | Thread attribution is half there (names); a step's parentage across threads is not recorded |
| Clock | `web_time::Instant` everywhere (std natively, `performance.now()` in a page); `unsafe_code = "forbid"` | The profiler's clock must be that one (no `rdtsc`, which is `unsafe`) unless a separate crate holds it (§2.5) |
| Budgets | REBUILD §5: "frame time, GPU memory and streaming bandwidth have stated budgets; the profiler shows them"; §9 principles | Never built; this note's panel and tier are that |

The S25 record shows what the missing tool costs: the read-beside frame p50 doubling (4.4 → 10.2 ms), the
GPU's own time doubling because the read's arrival changes the LOD frames, a flythrough's CPU columns
unusable under `CAV_GPU_TIMING`, E7 re-measured three times for noise, and the PC's load (30–41 % from the
agent itself) discovered by hand. Each is a thing the tools below make a number and not a story.

---

## 2. CPU instrumentation

### 2.1 What is instrumented

A **span** is a named interval on one thread, with a static callsite (name, module, file, line), a start
and a duration, and up to two small arguments (a tower index, τ, a chunk key, an LOD level). Nesting on
one thread is the call path. Names are `subsystem.operation`, stable across versions (they are the keys of
every diff), listed in one catalogue (`docs/profile/spans.md`, a test checks that every name in the code
is in it and every name in it is in the code):

| Group | Spans (levels) |
|---|---|
| frame | `frame` (L0, the root of every frame, native and page), `frame.poll`, `frame.update`, `frame.encode`, `frame.submit`, `frame.ui` |
| render passes (CPU side) | `render.cull`, `render.scene`, `render.chunks`, `render.bricks`, `render.lines`, `render.readback` (L1) |
| read | `read.tower` (L1, arg tower), `read.walk`, `read.chunk_open`, `read.leaf_block` (L2, arg τ-class), `read.reduce`, `read.contribution`, `read.reading` |
| kernel | **no spans**: `kernel.*` are counters (calls, series terms, regime counts). A span inside the cube kernel would cost more than the kernel call |
| octree, chunks | `octree.build`, `octree.update` (edit), `chunk.voxelise`, `chunk.make`, `chunk.mesh`, `lod.cut` |
| bake | `bake.step` (a shot's batch), `bake.signal`, `bake.reduce` |
| streaming | `stream.refresh`, `stream.make` (worker threads), `stream.arrive`, `stream.evict` |
| store | `store.region_read`, `store.region_write`, `store.compress` |
| interfaces | `mcp.<tool>`, `console.<command>`, `cli.<command>`, `engine.apply` (commands), `engine.query` |
| UI | `ui.panel.<id>` (L1) |

Levels: **L0** always when profiling is on (frame, phases: a handful a frame); **L1** subsystem operations
(milliseconds to tens of µs; up to a few hundred a frame); **L2** fine (per chunk, per leaf block: tens to
thousands a frame, on only with `--detail`); never per kernel call or per voxel. The **rule of grain**,
one rule for the note, the catalogue and PR-P7: an **L0 or L1 span lasts at least 20 µs** at its median
(about 300 times its own cost of 62 ns, §2.5, so the span itself is ≤ 0.3 % of what it measures), an
**L2 span at least 5 µs** (≤ 1.2 %); anything shorter is a counter. This is why the kernel has none.

`count!` and `gauge!` (§5) are the other two kinds. `tag!("scene", "town")` sets a run-level key
(scene, parameters, threads, τ), which is how "the scene and parameters that produced them" travel with
every span of the run without being repeated in each.

### 2.2 Compile-time and run-time switches (zero cost when off)

- **Compile time.** Cargo feature `prof` on `cav-prof` (forwarded by `cav-engine`, `cav-sim`, `cav-render`,
  `cav`, `cav-app`). Without it every macro expands to `()` and the crate has no code at all. Checked two
  ways (PR-P3): a `cfg` unit test that a probe function using every macro is the empty function, and a
  symbol check on the release binary (no `PROF_STATE` and no `cav_prof` symbol in a build without the
  feature). With it, a site costs a relaxed `AtomicU8` load and a branch while the run-time switch is off:
  0.1 ns more than no site at all in the microbenchmark (0.5 against 0.4 ns, §2.5), which is below the
  noise of the measurement and is bounded by arithmetic (§2.5), not by timing the whole app.
- **Run time.** `PROF_STATE`: off / counters / spans / spans+detail. Set by `cav profile`, `CAV_PROF=…`, the
  `profile` console line, the MCP tools and the panel's button; changeable while running (that is how an
  agent profiles the running app: start, wait, stop, fetch).
- **Which builds have `prof`.** Recommendation: **native builds have it compiled in, off by default** (so
  any binary the agent has can be profiled without a rebuild, which saves a build per question), the page
  does not (binary size; the page has `--features prof` when profiling it). TASK-S25-35's overhead exits
  (§2.5, PR-P2) are the check: the off cost by arithmetic (ns a site × sites a frame) and a code-size bound;
  if either fails, the default flips to opt-in and one line says why.
- **`tracing`'s own static filters** (`max_level_off` and its `release_` variants) do remove disabled
  callsites from the binary [S: docs.rs level_filters], so `tracing` is *capable* of zero cost; that is not
  why it is not chosen (§2.4).

### 2.3 Threads, rayon and the read's steps

- Each thread has its own buffer (a `thread_local!` `Vec` of fixed-size **32-byte** records: callsite id
  `u32`, thread `u16`, depth `u16`, start `u64`, duration `u64`, two `u32` arguments; the one record size
  used everywhere in this note) and registers its name once (`cav-read-3`, `cav-maker-1`, `cav-mesh-0`, `main`,
  `egui`): the pool already names its threads. No lock on the hot path; a buffer is drained into the per-name
  histograms and the frame ring when it fills or at a frame's end, and when the thread exits (the drain is
  in the cost measured in §2.5).
- **A step's children run on other threads.** `pool` hands a closure to `rayon`; a span opened there has no
  parent on its own thread. The fix is a captured **context**: `let ctx = cav_prof::context()` where the
  step is made, `cav_prof::adopt(ctx)` at the closure's start, which records the parent span's id on the
  child's first span. The summary then reports, per span: **wall** (the span's interval), **work** (the sum
  of the durations of its descendants across threads) and **parallelism** (work ÷ wall); a step that asked
  for 8 threads and got 2.3 is one line of the hot-spot report. Self time of a span is its duration less
  its *same-thread* children; a parent that waits for the pool has large self wait, reported as `wait`, not as work.
- **Perfetto's JSON importer drops overlapping complete events on one track** [S: Perfetto docs], so each
  thread is its own `tid`, GPU gets its own track(s), and flow events (`s`/`f`) link a step to its children.
- **The page** has no threads (`read::threads()` is 1): the same spans, one track, and the clock is
  `performance.now()`: coarsened by the browser (to 100 µs in a context without cross-origin isolation, 5 µs
  with it [M, to check]), so the page's span times are for a gross picture and its **counters are exact**,
  which is the argument for counters again.

### 2.4 The choices

| Option | Per-span cost (X) | Viewer | Agents can read it | Verdict |
|---|---|---|---|---|
| **Own facade (`cav-prof`)** | 62 ns with `Instant`; 30 ns with a TSC clock; 0.5 ns off | Perfetto (JSON), the panel, a text summary | **Yes**, it is the schema | **Chosen.** Smallest; the data model (spans, counters, gauges, tags, parentage across threads) is the one needed; no vendor in engine code |
| `tracing` + `tracing-subscriber` | 155 ns (empty registry); 0.8 ns with no subscriber | none | no; events, not aggregates | Rejected as the instrument. Its ecosystem (`tracing-tracy`, `tracing-chrome`) is its strength, and we reach Tracy another way |
| `tracing` + `tracing-chrome` | **1,100 to 1,340 ns** | Perfetto | trace only | Rejected: 18 to 22× ours; a writer thread and per-event allocation. Fine for a rare trace, not for a frame with 300 spans |
| `puffin` (+ `puffin_egui`, `puffin_http`) | 122 ns on; 0.9 ns off (`puffin` 0.20) | its egui viewer, `puffin_viewer` | its own format | Rejected as the instrument: frame-based, no counters, a pinned `egui`. Worth copying: the macro shape, the global on/off |
| `tracy-client` (`tracing-tracy` is the adapter) | 72 ns, no viewer connected (X); about 15 ns a zone claimed by Tracy's own docs [S, secondhand] | **Tracy** (the best live viewer: zones, memory, plots, GPU zones, lock contention) | its capture format, not ours | **Optional back-end**, a feature `tracy` for the dev PC (needs a C++ compiler at build; the viewer runs on the owner's machine) |
| Optick (`optick`) | not measured | Optick | no | Rejected: Windows only in practice; last release 2020 [S] |
| `cargo flamegraph` / the sampler | sampling, no per-call cost | folded stacks | text | Stays (`xtask profile`); finds the hot function without instrumenting |
| `wgpu-profiler` | GPU only | Chrome JSON, Tracy | trace | **Read, not adopted**: the ring-of-queries design in §3 is its design; we need the same on our own types and with the page's constraints; adopting it adds a crate whose version follows `wgpu`'s major (this repo pins `=30.0.2`) |

The cloud VM's `Instant::now()` costs 25 ns a read (50 ns for the pair), a virtualised clock; Windows'
`QueryPerformanceCounter` is of the same order [M]. The cost is the clock, not the record: the push of a
32-byte record into a thread-local buffer, drain included, with a TSC clock is 30 ns, the same with
`Instant` 62 ns. `rdtsc` is `unsafe` and the
workspace forbids that, so the choice is: start with `Instant` (it is the one clock that also works in the
page), and if the overhead exit fails, move the clock into the small crate that may hold `unsafe` (§4.2).

### 2.5 Measured: the cost of a span (X), and the bounds that follow

Source: `docs/research/profiler/spanbench.rs` (a scratch crate, not part of the workspace; its `Cargo.toml`
is kept as `spanbench.Cargo.toml.txt`), output `spanbench.out.txt`. A span around a 0.4 ns body, two
million iterations, median of seven, release, an idle 4-vCPU VM. The record is the design's 32 bytes and the
buffer is **drained** (into a per-name log₂ histogram) every 4,096 spans, so a frame's end work is in the
number; the first version of the benchmark (24-byte record, a never-drained 2 M-entry buffer, `puffin` 0.19)
flattered the push and is kept as `spanbench-first-version.out.txt` (TSC 35, `Instant` 57 ns).

| | ns a span |
|---|---|
| the body alone | 0.4 |
| own, compiled in, run-time **off** | 0.5 |
| own, **on**, TSC clock, 32-byte record, drained | 30.4 |
| own, **on**, `Instant`, 32-byte record, drained | 61.9 |
| `Instant::now()` + `elapsed()` alone | 50.0 |
| `tracing` span, no subscriber | 0.8 |
| `tracing` span, empty `Registry` | 154.5 |
| `tracing` span, `Registry` + `tracing-chrome` to `/dev/null` | **1,341** (min 1,097) |
| `puffin` 0.20 scope, off / on | 0.9 / 121.7 |
| `tracy-client` span, no viewer | 71.9 |

**The bounds, written before TASK-S25-35 measures on the PC, and how each is judged.** A whole-app A/B on
the build PC cannot resolve effects of 0.5 %: S25 §7.1 records the same read taking 66.7 s and 50.0 s on
that PC, and §6.4's own minimum detectable effect with 12 pairs at σ = 3 % is 4.6 %. So the small bounds are
**arithmetic from measured parts**, and the whole-app pair is a check that can only *fail* them by evidence:

| Bound (share of the flythrough's frame p50, read off) | Judged by | Written value |
|---|---|---|
| **Compiled in, run-time off** (PR-P2a) | (ns a site on the PC, from the microbenchmark run there) × (sites executed a frame, **counted** by one run with state on: the profiler's own `prof.sites` counter) ÷ p50. At most 5,000 sites a frame | **≤ 0.1 %** (0.5 ns × 5,000 = 2.5 µs of 4.4 ms is 0.06 %); **and** the release binary's `.text` with `prof` on, state off, no more than **2 %** above the build without it, and the build without it has no `prof` symbol (code check) |
| **Counters only** (PR-P2b) | ns a counter add × counter adds a frame, counted | **≤ 0.5 %** |
| **Spans on, L0 + L1** (PR-P2c) | (ns a span on the PC, drain included, microbenchmark) × (spans a frame, counted) ÷ p50. 300 spans × 62 ns = 19 µs is 0.4 % | **≤ 1 %** |
| **Spans on with `--detail`** (PR-P2d) | the same with the L2 count (at most 5,000 a frame) | **≤ 5 %** |
| **End-to-end check** (PR-P2e) | 12 alternated pairs, off against spans-on, §6.4's rule: the check **fails only if the interval's lower end is above the bound** (confidently over); an interval that straddles the bound is reported `unresolved` with the run's MDE, which is not a pass of the arithmetic and not a failure of it | the bounds above |

- **Control (PR-P2):** a build with a deliberate 2 µs spin in every span is run through the same
  arithmetic: it must fail PR-P2c (2 µs × 300 = 0.6 ms is 14 % of 4.4 ms), and a build with a planted 200 ns delay
  on every *site* must fail PR-P2a. A bound that these cannot trip is not a bound.
- The VM numbers are not carried to the PC; they set the order. If the PC's `Instant` pair costs more than
  100 ns, PR-P2c is re-stated with the PC's number written first, in the slice's notes, and the 1 % is kept.
- **Tracy compiled in** (TASK-S25-44, PR-T2): a span with no viewer ≤ 150 ns on the PC and PR-P2c's
  arithmetic ≤ 2 %. Built and measured in `docs/slices/S25.md` §7 (TASK-S25-44).

### 2.6 Determinism with profiling on

The forward model's bits must not depend on whether anyone is looking. By construction:

1. **The profiler reads the clock and writes to its own memory, and nothing else.** No span or counter
   returns a value the engine uses; the macros are statements. A lint-style test greps that no engine code
   reads a counter back (`cav_prof::read` is only called from `cav-prof`'s outputs, the panel, the MCP tools).
2. **No effect on scheduling that changes arithmetic.** The pool's block order and reductions are fixed
   (the read's bits are independent of thread count by S25-08 and -28); the profiler adds no `rayon` call,
   no extra thread on the read's path (the trace writer thread runs at the end), and takes no lock the
   workers share.
3. **No effect on floating-point state.** No `f32`/`f64` arithmetic on the engine's values; the profiler's
   own statistics are computed after the run on its own data.

Tests (TASK-S25-35, extended by -36) **(PR-P1)**: the bundle hash, the signal hash (`59fc4145077f10b7`
style: the S25 record's), the leaves-read ledger, and a headless render's pixels on `town` (GPU tier)
identical with `PROF_STATE` off, counters, spans and spans+detail, at 1 and 8 threads.

**Control, which has to reach the engine's own hash.** A thread-local the test reads would prove only that
the comparison can see a thread-local. So the poison goes where the bits are made: a test-only feature
`prof-poison` of `cav-prof` makes `cav_prof::poison(x: f64) -> f64` return `x` unchanged when the state is
off and `x` plus one ulp when it is on; with the feature, `cav-sim`'s read wraps each leaf block's partial
sum in it (`let sum = cav_prof::poison(sum)`, one `cfg`-gated line, absent without the feature, like the
other controls' hooks in the engine). The read's bundle hash, signal hash and ledger sum then differ between
state off and state on, and **PR-P1 must go red on that build**: the control is that the test run
against the poisoned build fails, and a second control that the same comparison between two *different*
scenes also differs (the hashes can tell). Without the poison feature the profiler's own code has no
path to an engine value (the lint-style test of point 1).

---

## 3. GPU

### 3.1 What the 1660 SUPER and the page give

| Capability | Vulkan / DX12 (build PC, native) | Page (WebGPU) |
|---|---|---|
| `TIMESTAMP_QUERY`: timestamps written at a pass's start and end (`timestampWrites`) | yes on both [S: wgpu docs; the card's `timestampPeriod` is 1 ns on NVIDIA [M]] | **optional feature `timestamp-query`**; Chrome quantises to **100 µs** unless the "WebGPU developer features" flag is on [S: Chrome docs] |
| `TIMESTAMP_QUERY_INSIDE_ENCODERS` (a write between commands) | yes; implied by passes' | native only [S: wgpu-types docs "native only"] |
| `TIMESTAMP_QUERY_INSIDE_PASSES` (a write inside a render or compute pass, between draws) | Vulkan, DX12; Metal only on AMD and Intel GPUs, not Apple's [S: wgpu-types 29.0.1] | **no**; Dawn has it behind an experimental flag [S: Dawn docs] |
| `PIPELINE_STATISTICS_QUERY` (vertex, fragment, compute invocations) | Vulkan, DX12 (and Metal per 27.0.1's docs) [S: wgpu-types 27.0.1]; 29+ not confirmed here | **no** (native only) |
| `Device::get_internal_counters()` (wgpu's own live buffers, textures, memory allocations) | with wgpu's `counters` cargo feature [S: wgpu-types counters] | n/a |
| Allocator report (the sub-allocator's blocks) | `AllocatorReport` exists in the HAL's allocator [S]; whether `Device` exposes it in 30.0.2 not confirmed | n/a |

**Consequence for the code today:** the renderer asks for `INSIDE_PASSES` and writes marks inside the one
render pass (so as not to split the stencil-carrying pass S25-21/-23 rely on). That works on the PC and
cannot on the page. The design below keeps the inner marks natively and falls back to the pass's total.

### 3.2 The design

- **A ring of `N = 3` frames of timing resources**: one `QuerySet` of `Q` timestamps (Q = 64), one resolve
  buffer (`QUERY_RESOLVE | COPY_SRC`) and one readback buffer (`MAP_READ | COPY_DST`) per frame slot, made
  once. A frame writes into its slot, resolves and copies at its end of encoding; after submit the slot's
  `map_async` is requested; the callback (driven by the poll the app already does each frame, a
  non-blocking `poll(Poll)`) marks it ready. A frame's numbers are read **two to three frames later**.
  No `wait_indefinitely`, so a timed run's CPU columns are valid, and the hole in S25 §7.1's "(CPU columns
  include the read-back, not used)" is closed.
- **Named scopes, not slots.** `gpu_scope!(encoder_or_pass, "render.bricks")` allocates the next two query
  indices from the frame's slot (begin, end) and records the name's callsite id on the CPU. A pass-level
  scope uses `RenderPassTimestampWrites` / `ComputePassTimestampWrites` (needs only `TIMESTAMP_QUERY`,
  works on the page); a scope **inside** a pass (chunks vs bricks within the world's pass) uses
  `pass.write_timestamp` only where `INSIDE_PASSES` is present, else it is absent and the parent scope
  stands. Compute dispatches (the cull, the future GPU walk): each in its own compute pass with
  `timestampWrites`, which also removes the need for `INSIDE_ENCODERS`.
- **Overflow and absence are visible.** More scopes than `Q`: the extra scopes are counted (`gpu.scopes_dropped`)
  and never silently lost; no `TIMESTAMP_QUERY`: the panel says `GPU time: unavailable (adapter)`, and
  the counters (below) still work.
- **GPU work counters**, per frame, exact and deterministic given the same views: `gpu.passes`,
  `gpu.dispatches`, `gpu.draw_calls`, `gpu.indirect_draws`, `gpu.bytes_uploaded` (every `write_buffer`,
  `create_buffer_init`, texture write, counted at one choke point in `cav-render`), `gpu.buffers_created`
  (the renderer today makes `globals`, `triangles` and `lines` buffers *per frame*: a counter that shows it,
  and a task that might remove it), `gpu.bricks_marched`, `gpu.chunks_drawn`.
- **Pipeline statistics** (native, opt-in `--gpu-stats`): fragment-shader invocations for the bricks pass
  are the march's cost in work, not in time, and are as noise-free as a counter; vertex and compute
  invocations for the others. Cost is higher than timestamps, so never on by default.
- **Which GPU "bound" you are**: `summary.txt` carries a line `bound: GPU (gpu 8.1 ms > cpu 5.2 ms up to submit)`
  or `CPU`, from the two columns S25 §7.1 already tabulates.

### 3.3 GPU memory

A thin ledger in `cav-render`: `tracked::buffer(kind, label, size, usage)` and `tracked::texture(…)` return
the wgpu object inside a guard that adds to `live[kind]` and `peak[kind]` and subtracts on drop. Kinds
(a closed enum): `WorldBricks`, `ChunkMeshes`, `Indirect`, `Globals`, `Targets` (colour, depth, MSAA),
`Readback`, `Staging`, `Ui`, `Other`. Per-kind live bytes, peak bytes, and count; plus
`bytes_uploaded` per frame. Cross-check against the backend: with wgpu's `counters` feature the internal
counters' memory fields (texture memory, memory allocations) give an independent total; a test asserts the
ledger's total is within a stated tolerance of it (the sub-allocator's rounding is the difference), and the
control creates a buffer outside the ledger and sees the gap.

### 3.4 Correlating CPU and GPU

The GPU clock is not the CPU's. What can be done without `VK_EXT_calibrated_timestamps` or DX12's
`GetClockCalibration` (not exposed by wgpu, to confirm): the GPU frame's *duration* and its scopes'
*offsets within the frame* are exact (differences of one clock); where the frame sits on the CPU axis is
bounded: after the CPU's `queue.submit` returned and before the CPU saw the frame's completion
(`on_submitted_work_done`). The trace places the GPU track's frame start at submit + the measured minimum
latency (the smallest "ready minus submit − gpu duration" seen, a standard lower-envelope estimate), labels
the track `GPU (aligned at submit)`, and draws a flow arrow from the CPU `frame.submit` span to the GPU
frame. The uncertainty (submit-to-done minus duration) is a field in the JSON, not a footnote. The summary
never subtracts a CPU time from a GPU time; it compares durations.

---

## 4. Memory

### 4.1 Two views

1. **The allocator's.** Live bytes, peak, number of allocations, total allocated, and for each span the bytes and
   allocations made on its thread while it was open (`alloc_bytes`, `alloc_count`: a per-thread counter
   read at span start and end, exact for that thread). Peak is exact for blocks of ≥ 4 KiB (a global atomic
   updated only for large blocks, which carry the megabytes) and sampled at span ends for the small ones; the
   summary says so.
2. **The owners'.** Each subsystem implements `fn memory(&self, ledger: &mut MemoryLedger)` reporting its
   resident bytes under a name and, if it has one, its cap: the octree, the world store's chunks, the
   `Streaming` bytes against its `Caps`, the mesh cache, the forward store's signals, the region cache's
   buffers, the UI's textures, the GPU ledger's kinds. The budgets are data (a `budgets.ron`: name, cap,
   warn fraction) and the panel shows each as used/cap.
3. **Unaccounted** = allocator live − Σ owners' reports. This is a *definition*, so "owners + unaccounted =
   live" is not a test of anything and is not one (it was in a first draft as M2's first half). What can
   fail is the pair of facts below: that unaccounted does not grow (§4.3), and that each owner's report is
   honest, checked against the allocator **independently** (PR-M2b): building one owner's structure alone
   (the octree, a chunk set, the mesh cache) under `alloc_bytes` must give within **10 %** of what its
   `memory()` reports (control: a report that leaves out a `Vec` of 20 % of the structure fails).

Why not tag every allocation with a subsystem (a header on each block, a thread-local "current subsystem"
tag): the header costs memory and cache on a per-block basis; a freed block's subsystem can differ from
the thread's current tag, so the books drift; and the owners already know their own sizes. The spans'
`alloc_bytes` give *who allocated*, the owners give *who holds*.

### 4.2 Where the allocator lives

The workspace forbids `unsafe`; `cav-memtest` holds the two `unsafe` functions of the counting allocator,
"for tests only". The profiler needs the same in a profiling build, so: **`cav-prof-alloc`**, a crate of
its own beside it (unsafe allowed, the two pass-through functions and nothing else, per-thread shards for
the counts, a global atomic for large blocks), linked only under the feature `prof-alloc` of `cav` and
`cav-app`, **off in release builds**; `cav-memtest` becomes a re-export of it so there is one allocator.
(The clock for a `fast-clock` feature, if the overhead exit needs it, goes in the same crate: one place
with `unsafe`.) Overhead is measured like a span's and has a bound: `PR-M1` in §11 governs (arithmetic ≤ 1 %,
end-to-end failing only when confidently over), control a deliberate extra atomic on every allocation.

### 4.3 Leaks

A leak is live bytes that grow with repetition of something that should be neutral. Test (PR-M2a): load a
scene, run, unload (or edit and undo), **8 cycles**; record `live` after each at a quiescent point (workers
held, streaming idle); discard cycles 1–2 (caches warming) and fit the slope over 3–8. Two gates, both
written before measuring, because a relative gate alone is blind on a big heap: `cav run town` has about
1.09 GB resident (S25 §7.1; the streaming cap is 512 MiB), where 1 MiB a cycle is 0.1 %.

- **Gate A (total):** slope of allocator live ≤ **0.25 % of cycle-1's live bytes per cycle**
  (2.7 MB at town's 1.09 GB).
- **Gate B (unaccounted, absolute):** slope of unaccounted ≤ **256 KiB per cycle**. Unaccounted is small and
  stable (tens of MB), so this is the sharp detector; Gate A is the backstop for a leak the owners also
  report.
- **GPU:** the ledger's live bytes and buffer count by kind equal cycle 3's at cycle 8, exactly.
- **Control:** the planted leak is **sized from the measured cycle-1 live**, not a constant: three times the
  larger gate, `max(3 × 0.0025 × live₁, 768 KiB)` bytes a cycle (8.2 MB at town's 1.09 GB; 768 KiB on a
  small scene), made by a test-only hook that holds each cycle's allocation. Both gates must trip on it, and
  a second control, a leak of a third of Gate B (85 KiB), must **not** trip (the gate is not hair-trigger).
  If the clean run itself exceeds a gate, that is a finding about the engine (something grows), recorded
  and fixed, not a reason to move the gate.

The same measure runs as the `perf` tier's memory row.

---

## 5. Counters, gauges and the work they prove

| Class | Meaning | Compared by `diff` as |
|---|---|---|
| `work.*` | **Deterministic** given scene, parameters, seed and the script's mode (below), independent of thread count and timing | **exactly**: any change is reported with its ratio and flagged |
| `state.*` | Depends on timing or order but bounded: `stream.cache_hits` / `misses` (the worker race), `stream.let_go`, `stream.queue` lengths, `pool.steals`, and — in the asynchronous scripts — what streaming and meshing produce in a frame | statistically, from repeated runs; never an exact gate |
| `gauge.*` | A value sampled each frame (queue length, resident bytes, bake front, preview/refine level) | as a series, p50/p99 |

**Which counter is `work.*` depends on the script**, because the flythrough's draw is not a pure function of
the camera: S25 §7.1 records that with the read beside, "the read's arrival changes the LOD frames", and
which chunks are resident when a frame is drawn is a race between the camera and the makers. A first draft
listed `gpu.draw_calls`, `gpu.bytes_uploaded` and `mesh.vertices` as `work.*` everywhere; the perf tier would
then have failed on any machine merely faster or slower. The rule:

| Script | `work.*` (exact) | `state.*` (statistical) |
|---|---|---|
| `read` (`cav bench tower`-like: one tower or all, a tolerance) | `read.leaves_read`, `read.nodes_visited`, `read.series_terms`, `read.kernel_calls` by regime, `read.chunks_opened`, `octree.nodes_built`, `world.chunks_made` | none of the draw counters exist |
| `bake` (`cav run`: the signal) | the same read counters, `bake.shots`, `bake.steps` | — |
| `flythrough --drain` (**synchronous drain**: before each scripted frame the script waits for the streaming and meshing queues to empty and holds the read off, as `settle_world` does) | all read counters, **and** `gpu.draw_calls`, `gpu.dispatches`, `gpu.bytes_uploaded`, `mesh.vertices`, `mesh.chunks_meshed`, `stream.made` per scripted frame | `stream.cache_hits` / `misses`, `pool.steals`, timings |
| `flythrough` (asynchronous, as the app runs; `--read off|beside`) | the read counters only (the read is independent of the camera) | `gpu.*` draw and upload counters, `mesh.*`, `stream.*` |

PR-P5 and PR-R1 test this in the open: `flythrough --drain` at `CAV_THREADS=1` and 8 and with two cores
loaded by a spinner gives **identical** `work.*`, and the asynchronous `flythrough` is run under the same
loads and its `gpu.draw_calls` is *expected to differ* (the test asserts that it does: the control that the
classification is needed, and the one that fails if someone re-declares it `work`).

- **Increment at block grain, not call grain.** A kernel call count is `add(calls_in_this_leaf_block)` once
  per block of a few hundred calls, or derived from what the loop returns (the walk already returns its node
  count; `LeavesRead` is in the ledger). Thread-local plain integers, flushed at span end and thread exit;
  no shared atomic on the hot path (an atomic on every call would contend across eight workers).
- **Thread-count independence is a test.** The `work.*` set of `bench tower town τ=1e-2` is identical at
  `CAV_THREADS=1` and 8 (control: a counter planted to count *steals*, declared `work`, must fail the
  test, proving the test can see non-determinism; it is then re-declared `state`).
- **Why this matters for the agent.** On a loaded Windows PC the same read has taken 66.7 s and 50.0 s in
  two runs (S25 §7.1: 66.71, 49.73, 49.98 s); the leaves read were 688,799 every time. "This change reads
  4.8× fewer leaves" is proved by one run; "this change is 3 % faster" needs twelve alternated pairs and a
  quiet enough machine (§6.4: at σ = 3 % the smallest change seen reliably is 4.6 %). The
  hot-spot report therefore lists, for each hot span, its counters per call (leaves per call, terms per
  leaf), so the next question — *what work is this span doing too much of?* — is answered in the same file.

---

## 6. Outputs

### 6.1 The commands

```
cav profile run <scene> --script flythrough|read|bake|exec:<file> [--frames N] [--tower n] [--tolerance τ]
                        [--read off|beside] [--threads n] [--detail] [--gpu-stats] [--out DIR]
cav profile show   <summary.json> [--top N] [--json]
cav profile compare --a <cav-binary> --b <cav-binary> --pairs 12 [--max-pairs 20] [--resolution 5%] -- <the run's arguments>
cav profile diff   <a.json> <b.json> [--threshold 2%] [--fail-on regression|work|any]
cav profile calibrate [--pairs 10]       # A/A: this machine's noise floor and load baseline
cav profile flame  <summary.json>        # folded stacks for a flamegraph (text)
```

`run` writes `DIR/trace.json` (Perfetto-openable), `DIR/summary.json`, `DIR/summary.txt`; the last line of
stdout is the **one-line verdict**:

```
PROFILE ok scene=town script=flythrough frames=600 p50=4.41ms p99=15.4ms budget=16.7ms(info) over=12(2.0%) bound=CPU top=read.leaf_block:41%self rc=0
PROFILE over-budget scene=town script=flythrough frames=600 p50=4.41ms p99=15.4ms budget=10ms(enforced) over=41(6.8%) rc=2
```

**Exit codes, written so that `set -e` scripts behave.** **0 means "nothing to stop for"**, whatever the
verdict word says. `run`: **0** it ran (a `--budget-ms` or data budget not given, or met; without one the
verdict shows `budget=…(info)` and the overruns are reported, not enforced); **1** error (bad arguments, a
scene that does not load; the message on stderr); **2** it ran and an *enforced* budget was exceeded.
`diff` and `compare`: **0** no significant regression: the verdict word is `unchanged` or `improved`, and an
improvement is **not** a failure; **2** a significant regression (a time span flagged slower, or a `work.*`
counter that rose); **4** inconclusive (too few usable pairs, or noise too large for the stated resolution
on the hottest spans: more pairs or a quieter machine); **1** error. **3** exists only with `--fail-on any`
(stop on *any* significant change, an improvement or a fall in work included, for a script that must
re-baseline on purpose). `--fail-on work` makes only a rise in a `work.*` counter exit 2 and shows timing
changes without failing (the mode for a loaded machine, and the build PC's). The verdict line says why in
one line (`DIFF regression: render.bricks +6.1% [3.9,8.4] | work: gpu.draw_calls +0, read.leaves_read +0 | n=12 mde=4.6%`).

### 6.2 `summary.json`, schema `cav-profile/1`

Stable and versioned: `schema` is `"cav-profile/1"`; additions within `/1` are new optional fields only; a
removed or re-meaned field is `/2`, and `cav profile diff` reads both. A JSON Schema file
(`docs/profile/schema-1.json`, made from the Rust types by `schemars`, which the workspace already uses
for scenes) is checked by a test (generated = committed; a sample validates).

```
{ schema, build{git, dirty, profile, features[], rustc, wgpu, os},
  host{cpu, cores, threads_used, gpu{name, backend, driver}, load{before, during_mean, during_max, canary_ms}},
  run{ command, scene, params{tolerance, tower, frames, read_mode, seed…}, tags{}, started, wall_s },
  frames{ n, budget_ms, hist{edges_ms[], counts[]}, p50, p90, p99, max, over_budget{n, worst[{frame, ms, top_span}]},
          bound, read_share },
  spans[{ id, name, module, file, line, level, count, total_ns, self_ns, work_ns, wall_ns, parallelism,
          p50_ns, p90_ns, p99_ns, max_ns, alloc_bytes, alloc_count, counters_per_call{name→x},
          paths[{path, self_ns, count}] (top 3) }],
  counters[{ name, class, unit, value, per_frame{p50,p99}? }],
  gauges[{ name, unit, p50, p99, max, series? }],
  gpu{ available, scopes[{name, count, total_ns, p50_ns, p99_ns, max_ns}], align_uncertainty_ns, stats? },
  memory{ allocator{live, peak, allocs, unaccounted}, subsystems[{name, bytes, cap, peak}], gpu_kinds[{kind, live, peak, count}] },
  hotspots[{ rank, name, why, self_pct, count, path, file, line, counters_per_call }],
  slow_frames{ n_slow, excess_ms, spread_ms, distinct, entries[{name, extra_ms, share_of_excess, slow_frames_led}], isolated_hitches[{span, frame, ms, ratio_to_p50}] },
  verdict{ text, exit } }
```

Percentiles from a per-name log-bucket histogram: buckets 1 % wide from 1 µs to 100 s is
ln(10⁸)/ln(1.01) = 1,851, so **about 1,900 `u32` buckets ≈ 7.6 KB a name, 200 names ≈ 1.5 MB**, a
percentile exact to the bucket's 1 % width (not "3 significant digits", which would need ten times the
buckets); no raw events are kept except for the trace.

`summary.txt` is the same in ≤ 40 lines: the verdict, the frame line, the budget overruns, the top eight
spans by self time and the top five by count (name, count, self %, total, p50/p99, `file:line`, the
heaviest path), the work counters, memory by subsystem against its cap, the bound, and the
slow-frame differential. `cav profile show --json` and the text come from one function over the same
struct, so they cannot disagree (a test renders both and checks every number in the text is in the JSON).

### 6.3 The hot-spot report (what an agent reads first)

The few spans worth looking at, chosen by rule and stated: **(a)** self time ≥ 3 % of the run (the
usual suspects, with their heaviest call path, e.g. `read.tower > read.contribution > read.leaf_block`);
**(b)** count × per-call self ≥ 3 % with count ≥ 10,000 (death by a thousand calls: listed with "reduce
the count or the grain"); **(c)** parallelism below 50 % of the threads asked on a step above 5 % of wall
(a serial section); **(d)** the **slow-frame differential**, which answers the p99 question the flythrough
work kept asking (what *is* different in the 15 ms frames?). Each entry carries file:line, counters per
call and the run's scene and parameters.

**(d) with its significance rule** (a first draft ranked spans by "share in the slowest 1 % of frames ≥ 1.5×
the median's", which on 600 frames is six frames and has no significance: with rare 4× hitches scattered
over random span-frames, 76 % of simulated runs produced an entry). The rule, simulated in
`stats_sim.py` §7 (600 frames, 40 spans, 15 % jitter, 400 runs each):

1. **Enough frames:** at least 200, else the section says `too few frames (n)` and stops.
2. **The slow set** is the slowest `max(20, 1 %)` frames by frame time (20 of 600).
3. **They must be distinct.** Their mean excess over the other frames must be at least `max(0.5 ms, 3 σ̂)`,
   with σ̂ = 1.4826 × the median absolute deviation of the other frames' times. Otherwise there is no entry:
   the slowest frames are the ordinary tail of the jitter, and the report says so (`slow frames not
   distinct: +0.9 ms, 2.1 σ̂`).
4. **An entry is a span** whose extra ms in the slow frames is at least **0.25 ms** and **20 % of the
   excess**, and which is the largest contributor (over its own median) in **at least 3 of the slow
   frames**: a cause that recurs, not a one-off.
5. **Isolated hitches** (one span-frame at ≥ 3× that span's p50, the worst five) are listed separately and are
   never entries.

Simulated: a flat workload gave an entry in **0 of 400** runs; 20 isolated 4× hitches gave an entry in
12.5 % of runs, and **every** entry was a span that really hitched in three or more of the slowest frames
(0 entries for a span that never hitched, in 400 runs); one span stalling 6 ms in 25 frames was found and
ranked first in **400 of 400**. (An independence-permutation p-value was tried first and abandoned: a span
whose stalls cause the slow frames is also heavy-tailed in the shuffled data, so the test could never
separate a cause from its own variance.)

**Controls (PR-P10):** a planted hot span (a spin of 30 % of a frame in `read.walk`) ranks first in (a); a
planted recurring stall ranks first in (d); a deliberately flat workload produces **no entry in any of
(a)–(d)**; scattered hitches produce none in (d) beyond spans that did hitch three times (the control for
"the report always says something").

### 6.4 Comparing two builds: noise-aware, alternated

The 15 % quiet rule of S25 was **not met for a whole session** (30–41 % mean load, the agent itself,
S25 §7.1). The method must work on that PC, not wait for a quiet one, and must say so when it cannot.

**One rule, stated once.** A first draft combined a sign-flip gate, a percentile-bootstrap interval, a
threshold and a minimum detectable effect, and the combination had no stated power. `stats_sim.py` (§1, §2,
§4) showed three defects: with **7 pairs the exact sign-flip test's smallest p is 2/128 = 0.0156, and
Benjamini–Hochberg at 5 % over *m* spans needs a smallest p of 0.05/*m***, so the power at +5 % and σ = 3 % is
0.93 for *m* = 1, **0.06 for *m* = 5 and 0.00 for *m* = 20 and 100**; a percentile bootstrap of the median
covers **0.877** of the time at 7 pairs (0.941 at 12), not 0.95; and "interval wholly above +2 %" has power 0.66
at 7 pairs before any BH (the reviewer's simulation; `stats_sim.py` reproduces the other two). The rule that replaces it:

1. **The pairs.** `compare` runs A, B, A, B, … in **pairs, default 12** (24 runs; the order within a pair
   alternating), so slow drift (thermal, boost clocks, another process) falls on both. The unit is the pair's
   **log ratio** `d = ln(x_B / x_A)` of a span's total self time per frame (per run for the read and bake
   scripts). A pair is **dropped** when the host's load during either run exceeded twice the calibration's
   median or its canary moved by more than 3 σ of the calibration's; `n_used` is printed. **Fewer than 8
   usable pairs is `inconclusive`** (exit 4), never a guess. If the hottest spans' MDE (below) exceeds the
   asked `--resolution` (default 5 %), `compare` adds pairs four at a time up to `--max-pairs` (20).
2. **Which spans are tested.** The up-to-**20** spans with the largest self time in A that are at least 1 %
   of the run; *m* is that number, printed. The rest are listed, untested.
3. **The test.** For each tested span a **paired t-test on its `d`** (n_used − 1 degrees of freedom), two-sided;
   the *m* p-values go through **Benjamini–Hochberg at 5 %**.
4. **The flag.** A span is flagged **iff** BH rejects it **and** |mean `d`| ≥ ln(1.02) (the size floor θ,
   default 2 %, `--threshold`). Its direction is the sign of the mean.
5. **The interval** printed is the **t-interval** of the mean `d`, 95 %, back-transformed to a percentage.
   Measured coverage **0.954 at 7 pairs, 0.950 at 12, 0.948 at 16** (the bootstrap is not used).
6. **Per-span MDE.** For each span, the smallest effect that this sample would have seen:
   `MDE_j = (t₁₋₀.₀₅/(2m) + t₀.₉) · s_j / √n_used`, with `s_j` the sample standard deviation of that
   span's own `d` (so short, noisy spans have a larger MDE than the root: the first draft took one value
   from the root span for all). A span that is *not* flagged is `unchanged` only if `MDE_j ≤ --resolution`,
   else `unresolved`. The formula is slightly optimistic: at δ = MDE the simulated power is 0.88, not 0.90
   (0.876, 0.876, 0.878; `stats_sim.py` §6; it is 0.72 where the 2 % floor binds, at σ = 1.5 %). If nothing is
   flagged and one of the three hottest spans is `unresolved`, the verdict is `inconclusive`.
7. **Work counters** are compared exactly on the same pairs: identical in all pairs → unchanged; changed →
   flagged with the ratio, never subject to noise (and the class rules of §5 decide which counters are
   exact in which script). This is the part an agent can use on any machine.
8. **Sensitivity, reported not gating:** the signed-rank *p* beside each flagged span. Under heavy tails
   (10 % of pairs hit by a 15 % spike) the paired t's power falls from 0.94 to 0.56 (signed-rank 0.62); the
   gate that guards against it is the load/canary drop in (1), not a different test.

**What the rule delivers (simulated, seeded; `stats_sim.out.txt`), paired t on `d`, BH over m ≤ 20, floor 2 %:**

| | n = 7 | 8 | 10 | **12** | 14 | 16 |
|---|---|---|---|---|---|---|
| power at +5 %, σ = 3 %, one real change among m = 20 | 0.45 | 0.58 | 0.83 | **0.94** | 0.98 | 0.995 |
| the same, m = 5 | 0.74 | 0.85 | 0.95 | **0.99** | 1.00 | 1.00 |

At σ = 6 % the same rule's power at +5 % is 0.26 at 12 pairs and 0.61 at 20, which is what `inconclusive`
(and the MDE of 9 %) is for. False flags with nothing changed (m = 20): any false flag in 0.0 % of runs at
σ = 1 %, **4.1 % at σ = 3 %, 5.5 % at σ = 6 %** (the BH level, 5 % ± 0.3 % of simulation error);
with 4 of the 20 spans really +5 %, the mean false discovery proportion is 0.024 (bound 0.05). A run-to-run
drift shared by all spans (σ_c = 2 %) leaves the false-flag rate at 4.4 %, but when it happens it moves
every span at once: that is what the canary and the load drop are for, and why a `compare` verdict prints the
canary's change next to the flags (a 5 % slower canary on B explains a 5 % slowdown).

**The machine's noise floor and the load baseline.**
- `cav profile calibrate` runs A against A (default 10 pairs) and stores, in `target/prof/noise.json`, the
  spread `s` of each span's `d` against the span's duration and the host's load, so that `compare` can say
  before it starts what a given pair count can resolve (and so a run on the PC at 35 % load prints
  `mde=7.8%` and does not pretend).
- **The Windows background-load baseline.** On Windows: `GetSystemTimes` sampled at 1 Hz (the sampler tool
  already links `windows-sys`; the profiler reads the system's idle fraction, minus its own process's CPU
  from `GetProcessTimes`), on Linux `/proc/stat`. The run records `before`, `during_mean`, `during_max`.
  The agent's own load is part of what it must account for, so `compare` prints it: "load 31 % mean,
  A 29 %, B 34 %: B ran slower and busier".
- **Canary.** Before and after each run a fixed 20 ms integer spin is timed (`load.canary_ms`): the machine's
  momentary speed. A test checks that it tracks a planted background spinner.

**As built (TASK-S25-40):** a pair is dropped for load above `max(2 × the calibration's median, median + 10 points)` and for a canary more than 3 of the calibration's deviations away, the deviation never taken under 1 % of the mean (the literal "twice the median" and "3 σ" drop every pair on a quiet machine); fewer than 8 usable pairs flags no timing; a span only one build ran is listed `appeared`/`vanished` and read by the verdict.

**Statistics tests (PR-S), every one with its control.**
- **PR-S1 (synthetic, seeded):** pair log-ratios from `N(δ, σ)`; at δ = 0, σ ∈ {1, 3, 6} %, *m* = 20, 12
  pairs, 6,000 draws: runs with a false flag ≤ **6 %** (simulation error 0.3 %); at δ = +5 %, σ = 3 %, *m* = 20:
  detection ≥ **90 %** (0.94 measured here); at σ = 6 %, the verdict is `unresolved`/`inconclusive`, never
  `unchanged`. **Control:** the same test run on the first draft's rule (7 pairs, sign-flip, BH) must fail
  the 90 % criterion (it measures 0.00), and an unpaired mean-of-ratios version must flag noise.
- **PR-S2 (planted slowdown, real):** `CAV_PROF_PLANT=read.walk:+50%` busy-waits in the span after its work;
  `compare` of the planted build against the unplanted flags `read.walk` (and no unrelated span), exit 2.
  **Control:** planted `+0 %` flags nothing.
- **PR-S3 (A/A, real) and its flake policy.** A real A/A comparison *cannot* be asserted at the statistical
  level without flaking about one run in twenty (the false-flag rate is 4 to 5.5 %, by design). So the real
  test uses a **size floor of 10 %** (`--threshold 10%`, at which a false flag needs a mean `d` of 10 %, six
  standard errors at σ = 6 %, a chance below 10⁻⁷ over 20 spans by the simulation's own model) and **exact counters**, and
  asserts exit 0 or 4, never 2: a loaded PC returns 4 (inconclusive) and the test **reports `skipped:
  inconclusive` loudly** rather than passing silently; the tier counts skips and a run where every real
  test skipped is flagged. Its planted twin (PR-S2 at +50 %) must exit 2 and **must not pass on 4**: if the
  machine is too noisy to see +50 %, it skips the same way, never passes. The statistical claims live in
  PR-S1, which is deterministic. **Control:** an A/A with a planted +50 % in B returns 2.
- **PR-S4 (counters):** a `work.*` counter changed by one in the files is flagged by `diff`, exit 2 for a
  rise (**Control:** unchanged files give 0; a fall gives 0, and 3 under `--fail-on any`).

### 6.5 Perfetto and Tracy

`trace.json` is the Chrome Trace Event Format: `X` complete events per span with `args` (callsite file:line,
the span's arguments, `alloc_bytes`), `C` counter events for gauges, `M` metadata for thread and GPU track
names, `s`/`f` flow events for adoption and CPU→GPU. Perfetto's UI opens it directly (a "legacy, best effort"
format [S: Perfetto docs], which is fine here: a stable, simple, widely read one; the agent reads the
summary, the person opens the trace). **A cap in bytes, not events**: the file stops at **100 MB** or 1 million events, whichever
comes first, then the writer counts `trace.dropped` and the summary says the trace is truncated. An `X` event
with its `args` (file, line, arguments, `alloc_bytes`) is about **200 bytes** of JSON (202 measured on a sample
line; 107 without `args`), so 100 MB is about 500,000 events with args, and Perfetto's web UI is
comfortable at that size and not much beyond it (the first draft's "4 million events, ~100 MB" was off by
seven times). A 600-frame flythrough at L1 is about 200,000 events, 36 MB.
The **live Tracy** connection (`--features tracy`, `cav profile run --tracy`, `CAV_TRACY=1`, or the panel's toggle) maps
spans to zones, counters to plots, GPU scopes to GPU zones (calibrated by the same estimate as §3.4), and
allocations to Tracy's memory view; it is an extra for the person on the dev PC, never needed by the agent.

---

## 7. In the app

### 7.1 The profiler panel

A dockable panel (a panel of the layout data, `docs/extending/a-tool-or-panel.md`; id `profiler`), dense and
in the owner's style: **no prose in the chrome** (labels, units and numbers only; a tooltip may say what a
row means). Rows, top to bottom, all drawn from the live ring of the last N = 512 frames and the same
`MemoryLedger` and counters the summary uses:

1. **Frame budget bar**: a stacked bar of the last frame: `poll | update | encode | submit | ui | wait`,
   a line at the budget (16.7 ms, set in data), the bar red past it; beside it `p50 4.4  p99 15.4  over 12`
   and the frame-time histogram (log axis) of the ring.
2. **CPU timeline / flame** of a chosen frame (click a bar in the frame strip below), one lane per thread
   (`main`, `cav-read-0…`, makers, mesher), spans coloured by group, hover for name, file:line, self, total,
   counters per call; a **frame strip** of the last 512 frames as thin bars (the slow ones red) to choose from.
3. **GPU lane(s)** under the CPU lanes, aligned at submit and marked so (§3.4), per pass; absent with a dash
   and `n/a` when the adapter has none.
4. **Read share**: the fraction of the window's CPU spent in `read.*` over the last second, as a number and
   a sparkline (the S25 "beside" finding: the read takes the cores).
5. **Fronts**: preview/refine (current level against asked), **bake front** (shots done / total, the playhead
   against the baked time), **stream front** (queue length, resident chunks / cap, made/s, let go), as gauges
   with sparklines.
6. **Memory by subsystem**: bars of used/cap per owner; GPU bytes by kind; allocator live/peak/unaccounted.
7. **Counters**: a sortable table of `work.*`, `state.*`, `gauge.*` with per-frame p50/p99 and the delta since
   the last "mark" (a button: zero the display, not the data).
8. **Controls**: record / stop (a trace file under `target/prof/`), detail level, GPU stats, capture the last
   N frames, "copy summary" (text) and "save summary" (JSON). Each control is an action in `actions.ron`
   with a console line (below).

A headless **screenshot of the panel** is the usual route (`cav-app --screenshot --panel profiler
--frames-from <summary.json|ring file>`), drawn from a stored fixture so pictures are reproducible and the
panel can be reviewed without a GPU or a running scene. Tests: the panel draws from a fixture ring with a
stated shape (the frame at index 37 is 22 ms), the budget bar's pixels are red in that frame and not in a
neighbour (control: the budget set to 30 ms makes the same frame not red); text labels contain only labels
and numbers (a scan of the panel's strings against the "no prose" rule, as other panels' data tests do).

### 7.2 Debug views and counters from the console, CLI and MCP

One data table, `ui/debug.ron` (principle 11): each row is a **view** or a **counter set** with an id, a
label, its kind and a console line. They are `ViewCommand`s or queries on the one engine API, so the
GUI, `cav exec`, the CLI and MCP all drive the same thing:

| id | What | Kind |
|---|---|---|
| `overlay.lod_cut` | the render and read cut's boxes (today's LOD overlay) | pane view |
| `overlay.leaf_bounds` | leaf boxes of the selected chunk or tower's walk | pane view |
| `overlay.octree_depth` | colour by octree depth | pane view |
| `overlay.bands` | the seams' fade bands and the stand-in regions (S25-17/-23/-27) | pane view |
| `overlay.cache` | resident / missing / queued chunks coloured | pane view |
| `counters.cache` | hit/miss/let-go, rates over the last second | query |
| `counters.stream` | the stream queue (length, oldest wait, made/s) | query |
| `counters.read` | leaves, nodes, terms by regime for the last read | query |
| `profile.*` | start, stop, status, summary, span tree (§8) | query/command |

Console: `debug list`, `debug show <id> [on|off]`, `debug dump <counters-id> [--json]`,
`profile start|stop|status|summary [--json]|span <name> [--json]`. Each query has a JSON form with the
schema (`cav-debug/1`) and a text form of at most 10 lines. A test enumerates the table and asserts every row
parses on the console, appears in the CLI's `--help`, is one MCP tool or one argument of one (control: a
row added to the table with no handler fails the test).

---

## 8. MCP: profile the running app

New tools (the test that scans for the tool count is updated, its control — a bare tool without the
answered wrapper — stays):

| Tool | Does |
|---|---|
| `profile_start` {detail, gpu_stats, frames?, seconds?} | sets `PROF_STATE`, starts the ring/recording |
| `profile_stop` {save?} | stops, finishes the summary, optionally writes a trace file and returns its path |
| `profile_summary` {format: text/json, top?} | the summary of the last recording (JSON `cav-profile/1` or the ≤ 40-line text) |
| `profile_span` {name, frame?, depth?} | one span's tree (children, counters, file:line) for the chosen frame or the slowest; small JSON |
| `profile_counters` {set?} | the `cav-debug/1` counters now |
| `profile_diff` {a, b} | two summary files → the verdict and per-span changes |
| `debug_view` {id, on/off, pane?} | a debug view |
| `render_view` (existing) with `panel: profiler` | a screenshot of the panel (PNG) |

Responses are small by design (an agent's context is the scarce thing): the summary is ≤ 40 lines or ≤ 16 KB
JSON; `profile_span` returns at most 200 nodes and says so. An agent's loop in a few calls:
`profile_start` → drive the app (`command`s) → `profile_stop` → `profile_summary` → pick a span →
`profile_span` → change code → rebuild → repeat → `cav profile compare`.

---

## 9. Regression guarding: the `perf` tier

- **`cargo xtask perf`** runs a short fixed set (the flythrough at 300 frames **with `--drain`**, so its draw and upload
  counters are `work.*` (§5); `bench tower τ=1e-2`; a small bake; the leak cycle) with `cav profile run`, compares with `docs/perf/baseline.json` (a
  `cav-profile/1` summary per case, with the build's git hash and the host description) and appends the
  run to `docs/perf/history.jsonl` (one line: date, git, machine, p50/p99, the top counters). It is run
  by the owner's loop at the end of a slice (like `validate`), not in `quick`.
- **What can fail.** (1) **Work counters** differing from the baseline beyond a per-counter tolerance
  (default exact) **fail** the tier on any machine: a change in work is a change of the code's behaviour and
  is either intended (refresh the baseline in the same PR with a line saying why) or a bug. (2) **Memory**:
  the leak slope and peak against the subsystem caps fail on any machine. (3) **Times.** A machine is the performance machine only if it says so: a `perf-machine.ron` naming it
  (or `CAV_PERF_STRICT=1`). Anywhere else, including the build PC, times are *recorded only*, a warning is
  printed when §6.4's rule flags a regression, and it is **never a failure**. On the performance machine a
  regression flagged by §6.4 beyond the budgets stored in the baseline fails. The owner's ruling (the build PC is correctness-only; targets measured on a
  faster GPU later) is thereby in code, not in a habit.
- **The trend.** `docs/perf/history.jsonl` and a plot (`cargo xtask perf --plot` writes an SVG with
  `cav-plot`, by case, p50 and p99 against the commit), kept in the validation report's style, so a slow
  decay of the frame time across slices is a picture the owner can look at.
- **Controls.** The tier is run on a build with a planted +50 % busy-wait in `read.walk` and a planted
  extra leaf read: the first is *warned* on the build PC and *failed* with `CAV_PERF_STRICT=1`; the second
  *fails* the counter check on both. A no-change run passes both. A baseline file with a counter changed by
  hand must fail (the check is reading it).

---

## 10. Design for agents first: the checklist

- Every view has a stable, versioned JSON form (with a schema) **and** a short text form (a test renders both
  from one struct).
- Counts beside times; counters are exact and say whether they are deterministic.
- Spans carry file:line and the scene and parameters of the run; callsite names are stable keys listed in
  the catalogue.
- An automatic hot-spot report (§6.3) with call paths and the slow-frame differential.
- A/B over 12 pairs with intervals and a flag only for what is significant (one stated rule, §6.4);
  `inconclusive` and `unresolved` are answers; exit codes where 0 never means "stop" and a one-line verdict.
- Small answers: every MCP profile response fits an agent's context (caps stated).
- A headless screenshot of the panel from fixtures.
- A recipe, `docs/extending/profiling.md`, short enough to read in a minute (below), kept true by the slice
  that changes it.

The recipe's skeleton (TASK-S25-37 writes it; later tasks keep it true):

```
# Profiling and comparing a change (for agents)
1. Where does the time go?       cav profile run town --script flythrough --frames 600 --out target/prof/a
                                 cav profile show target/prof/a/summary.json        # top spans, counters, verdict
2. What work is it doing?        look at work.* counters per call in the hot spot, then profile_span / cav profile show --span <name>
3. Change code, rebuild release; keep the old binary (target/prof/bin-a).
4. Did it help?                  cav profile compare --a target/prof/bin-a/cav --b target/release/cav --pairs 12 -- run town --script flythrough
                                 exit 0 no regression (read the verdict word: unchanged or improved), 2 regression,
                                 4 inconclusive (read the load line and the MDE; a loaded PC often is)
5. Work counters are exact: if `read.leaves_read` fell, it does less work whatever the times say
   (`--fail-on work` judges only those, the mode for a loaded machine).
6. Before the PR: cargo xtask perf
```

---

## 11. Task split (continues S25: after TASK-S25-33 (the ray-query work, merged) and the reserved TASK-S25-34 (the slow G1 flights), the profiler's are TASK-S25-35 to 45)

In order; each measured before the next starts; branch `task/<id>`, one PR each. The first three
are useful to the S25 speed work still open (-29's pass costs, the next E7 measurement). Requirement ids
carry the prefix `PR-` (profiler requirement), so `PR-P1` cannot be mistaken for a slice's `P1` or `G1`.

| id | Task | Exits and tests (every test has a control arm) |
|---|---|---|
| **TASK-S25-35** | **`cav-prof`: the facade.** `span!`, `count!`, `gauge!`, `tag!`, `context`/`adopt`; per-thread 32-byte buffers; feature `prof` and `PROF_STATE`; the frame ring; histograms; no deps but `web-time`; the page builds with it off and compiles with it on; the `prof-poison` hook. | **PR-P1** bits: bundle hash, signal hash, leaves-read ledger identical with state off / counters / spans / detail at 1 and 8 threads (control: with `prof-poison`, whose poison reaches the read's own block sums, the test goes **red**; two scenes' hashes differ). **PR-P2a–e** the overhead bounds of §2.5 by arithmetic from microbenchmarks run on the PC and counted sites (off ≤ 0.1 % and `.text` ≤ +2 %; counters ≤ 0.5 %; spans ≤ 1 %; detail ≤ 5 %) with the end-to-end pair failing only when confidently over (control: a 2 µs spin per span fails P2c, a 200 ns delay per site fails P2a). **PR-P3** zero cost compiled out (the empty probe function and no `cav_prof` symbol in a release build). Per-span cost measured on the PC and recorded. |
| **TASK-S25-36** | **Instrument the engine.** Spans and counters through the read, walk, chunk trees, kernel (counters only), bake, streaming, world store, octree, frame and each render pass, MCP and console; `docs/profile/spans.md` the catalogue; `Streaming`'s counters moved to the registry; the pool's `context`/`adopt`; the counter classes of §5 per script. | **PR-P4** every name in code is in the catalogue and conversely (control: a span added with no catalogue line fails). **PR-P5** `work.*` counters identical at `CAV_THREADS=1` and 8 and under two spinner-loaded cores, per the script table of §5 (`read`, `bake`, `flythrough --drain`), and equal to the ledger's leaves and nodes; the asynchronous `flythrough`'s `gpu.draw_calls` is asserted to *differ* across the loads (control: a planted steals counter declared `work` fails; declaring the draw counters `work` in the asynchronous script fails). **PR-P6a** attribution floor: on the town flythrough (read off) the median over frames of Σ(named L1 spans directly under `frame`) ÷ the frame's duration is **≥ 90 %**, and for each `read.tower` the union of its named children's wall is ≥ 90 % of its own (floor written now; **control:** the same check on a build with the macros of the two hottest L1 spans removed (the baseline summary's top two by self time, whose share the test first asserts is ≥ 15 % together) falls below the floor and fails). **PR-P6b** clock and nesting: per thread, every child inside its parent and siblings disjoint, starts non-decreasing, no negative or over-an-hour duration (control: a guard dropped out of order is flagged). A first draft's "Σ self = root" is **not** a test: it holds by telescoping whatever is instrumented. **PR-P7** the grain rule (§2.1) on the town flythrough summary: every L0/L1 span's p50 ≥ **20 µs** and every L2 span's ≥ **5 µs** (control: a span planted in the kernel loop fails). |
| **TASK-S25-37** | **Outputs and `cav profile run`.** Trace writer (Chrome/Perfetto JSON, 100 MB / 1 M events cap, flows), `summary.json` `cav-profile/1` with its JSON Schema file, `summary.txt`, `show`, the hot-spot report and the slow-frame differential (§6.3), exit codes and the one-line verdict (§6.1), scripts `flythrough` (async and `--drain`), `read`, `bake`, `exec`; the host load sampler (Windows `GetSystemTimes`/`GetProcessTimes`, Linux `/proc/stat`) and canary; `docs/extending/profiling.md`. | **PR-P8** the trace's totals agree with `cav bench` **on the right quantity**: the mean of the `frame` span's wall vs the CSV's `ms` mean within **1 %**; for the read, the **union of the `read.tower` intervals** (the read's wall, since towers run side by side, S25-08) vs `bench tower`'s / `cav run`'s read seconds within **2 %**, and Σ `read.tower` durations (the work) vs the process CPU time of the read's threads within **5 %** (control: the same checks on a trace with a span's duration inflated by 5 % fail the 1 % check; comparing Σ durations to wall is asserted to be off by roughly the thread count). **PR-P9** schema: generated = committed, a sample validates, text and JSON agree on every number (control: a number changed in one fails). **PR-P10** the hot-spot report of §6.3 (a planted 30 % span first; a planted recurring stall first in (d); a flat workload no entry; scattered hitches no entry beyond spans that did hitch three times). **PR-P11** the trace obeys Perfetto's rules (no overlapping `X` on a track; byte cap honoured, `trace.dropped` counted; control: a planted overlap is flagged). One test per exit code of §6.1. |
| **TASK-S25-38** | **GPU time without a stall.** The ring of query sets and read-back buffers, named scopes, pass-level `timestampWrites`, inner marks where `INSIDE_PASSES`, the page's fallback (pass total; `timestamp-query` where offered; 100 µs quantisation recorded), GPU counters (passes, dispatches, draws, bytes uploaded, buffers created, **`gpu.blocking_polls`**), pipeline statistics natively and opt-in, the CPU↔GPU alignment and its uncertainty, GPU lanes in the trace and the summary's `bound` line; `CAV_GPU_TIMING` kept as an alias. Begins by compiling the calls against wgpu 30.0.2 (§12). | gpu tier: **PR-G1** with GPU timing on, **`gpu.blocking_polls` is 0 in every frame** (an exact counter, the structural proof of "no stall"; control: the old `poll(wait)` in a test build gives 1 a frame and fails), and the flythrough's CPU p50 with timing on against off is reported by §6.4's rule (it **fails only when the interval's lower end is above 3 %**, `unresolved` otherwise; at 30–40 % load a 3 % effect is below the 4.6 % MDE and a pass-by-noise would be meaningless). **PR-G2** the passes' GPU times summed over the whole-frame pair: **0.85 ≤ Σ scopes ÷ frame ≤ 1.02** per frame at p50 (the gaps between passes are below the floor; scopes cannot exceed the frame by more than a timer tick; written before measuring; control: the hottest scope (bricks, ~86 % of the frame in S25 §7.1) dropped from the code falls below 0.85). **PR-G3** counters equal across two runs of the same drained scripted views (draws, bytes) and equal to a count made by the test's own wrapper. The coordinator runs these on the PC; CPU tests cover the ring's bookkeeping with a fake device (slot reuse, overflow counted, ready order). |
| **TASK-S25-39** | **Memory.** `cav-prof-alloc` (counting allocator in a crate that may hold `unsafe`, feature `prof-alloc`, off in release, `cav-memtest` re-exports it); per-span `alloc_bytes/count`; `MemoryLedger` and the owners' reports; GPU ledger by kind with a cross-check to wgpu's counters; `budgets.ron`; the leak cycle (§4.3). | **PR-M1** allocator overhead by arithmetic as PR-P2: (ns an allocation on the PC from a microbenchmark) × (allocations a run, counted) ÷ the run's wall **≤ 1 %**, end-to-end only failing when confidently over (control: an extra atomic per allocation fails). **PR-M2a** the leak cycle with **both gates**, the planted leak sized at three times the larger gate from the measured cycle-1 live, plus the one-third leak that must not trip (§4.3). **PR-M2b** each owner's report within **10 %** of the allocator's independent measure of building it alone (control: a report omitting a `Vec` of 20 % fails). (The identity "owners + unaccounted = live" holds by definition and is **not** a test.) **PR-M3** the GPU ledger within **10 % + 4 MiB** of wgpu's own counters' buffer and texture memory (control: a 64 MiB buffer made outside the ledger shows a gap above it). **PR-M4** each subsystem's cap is its `Caps` (one source) and the budget check says over/under correctly (control: a cap set to 1 byte reports over). |
| **TASK-S25-40** | **`compare`, `diff`, `calibrate`.** Alternated pairs of two binaries (default 12, up to 20), the paired t on log ratios with BH over at most 20 spans and the 2 % floor, the t-interval, per-span MDE, `unresolved`, the A/A calibration, load and canary, exit codes of §6.1, the one-line verdict. | **PR-S1** synthetic, seeded: false flag ≤ 6 % at δ = 0 for σ ∈ {1, 3, 6} %, m = 20, 12 pairs, 6,000 draws; detection ≥ 90 % at +5 %, σ = 3 %, m = 20 (0.94 here); `unresolved`/`inconclusive`, not `unchanged`, at σ = 6 %; interval coverage 0.95 ± 0.01 (**controls:** the first draft's rule, 7 pairs with sign-flip and BH, fails the 90 % criterion; an unpaired mean-of-ratios flags noise). **PR-S2** planted slowdown (`CAV_PROF_PLANT=read.walk:+50%`): `read.walk` flagged, nothing unrelated, exit 2 (control: planted +0 % flags nothing). **PR-S3** A/A real at `--threshold 10%` with exact counters: exit 0, or 4 reported loudly as a skip, never 2; the planted +50 % twin exits 2 and never passes on 4 (control: the twin). **PR-S4** a `work.*` counter changed by one is flagged, exit 2 for a rise (control: unchanged files give 0; a fall gives 0, and 3 under `--fail-on any`). |
| **TASK-S25-41** | **Debug views and counters on every interface, and the MCP tools.** `ui/debug.ron`; `debug` and `profile` console lines; CLI `cav profile …` wired; MCP `profile_start/stop/summary/span/counters/diff`, `debug_view`; `cav-debug/1` JSON and the ≤ 10-line text for each; the page's profile (spans off, counters on). | **PR-I1** every row of the table is a console line, a CLI argument and an MCP tool or argument (control: a row with no handler fails). **PR-I2** an MCP session: `profile_start`, a scripted `command` sequence, `profile_stop`, `profile_summary` returns a valid `cav-profile/1` whose frame count equals the frames driven (control: stopping before driving gives 0 frames). **PR-I3** size caps: every response ≤ its stated limit on `town` (control: a limit set to 10 bytes truncates with the stated marker, never silently). **PR-I4** the tool-count scan updated, its bare-tool control kept. |
| **TASK-S25-42** | **The profiler panel.** Frame budget bar, CPU/GPU timeline for the last N frames, frame strip, read share, preview/refine and bake/stream fronts, memory by subsystem, counters table, controls, as layout data; the headless screenshot of the panel from a fixture; a pass of dense, label-only styling per the owner. | **PR-U1** from a fixture ring, the 22 ms frame's bar is red and a 9 ms frame's is not (control: budget 30 ms makes both not red). **PR-U2** the strings of the panel are labels, numbers and units only (scan; control: a sentence added fails). **PR-U3** the panel costs ≤ 0.3 ms of the frame with the ring full (S20's `--measure` pattern; control: a deliberately slow draw fails). **PR-U4** screenshots: panel on `town` flythrough (GPU, the PC), on the fixture (CPU), light and dark. Listed for the coordinator. |
| **TASK-S25-43** | **The `perf` tier.** `cargo xtask perf`, `docs/perf/baseline.json`, `history.jsonl`, the plot, the strict-machine switch; `work.*` counters (drained scripts) and leaks fail anywhere, times only on the marked machine. | **PR-R1** a no-change run passes in both modes; a planted counter change fails in both; a planted +50 % time is *warned* on the build PC and *fails* under `CAV_PERF_STRICT=1` (control: the strict flag unset must not fail). **PR-R2** a hand-edited baseline counter fails. **PR-R3** the history line is valid JSON with the host and git hash (schema). **PR-R4** the tier is outside `quick`; `quick`'s floor unchanged except for the new unit tests. |
| **TASK-S25-44** | **Optional back-end: live Tracy** (free; no paid tool, §12.8). Feature `tracy` (spans → zones, counters → plots, GPU scopes → GPU zones, allocations → memory); `cav profile run --tracy`; the panel's toggle; nothing in the engine names a vendor. | **PR-T1** with the feature off the crate graph has no `tracy-client` (a `cargo tree` check; control: the feature on shows it). **PR-T2** with `tracy` on and no viewer, a span costs **≤ 150 ns** on the PC and PR-P2c's arithmetic gives **≤ 2 %** of the flythrough's p50 (written now; control: the 2 µs spin fails it). **PR-T3** the owner connects Tracy on the dev PC (a manual line in the report; no CI). |
| **TASK-S25-45** | **The profiler's record.** The measurements on the PC (the §2.5 table redone, the overhead bounds, the host noise floor from `calibrate`), `docs/ARCHITECTURE.md` (the profiler's place: crate, allowed dependencies, the switches), `docs/extending/profiling.md` and the recipe for adding a span, a counter, a gauge, a panel row and a debug view, the validation report regenerated against the previous tag, PROGRESS. | **PR-V1** the report regenerated, no case dropped, no tolerance moved. **PR-V2** the recipe followed by a fresh agent (a reviewer run) profiles and compares a planted change in the stated commands and gets the right verdict. |

Order and dependencies: 35 → 36 → 37 (the first usable tool) → 38, 39 (independent) → 40 → 41 → 42 → 43 →
44 → 45. 40 needs 37's files; 42 needs 38 and 39 for the GPU lane and the memory rows (it can draw from
fixtures before); 43 needs 40. Nothing here waits on the open S25 speed tasks or blocks them.

---

## 12. Risks, choices worth a second look, and what to ask

1. **`prof` compiled in by default on native builds.** PR-P2a and the `.text` bound decide; it flips to
   opt-in if either fails. (A binary the agent already has can be profiled without a rebuild: the reason to try.)
2. **Own facade against `tracing`.** The cost is the 2.5–20× of §2.4 and the data model. The price of our own
   is a crate to maintain (about 1,500 lines, Chrome writer included) and no `tracing-*` ecosystem; the Tracy
   back-end recovers the one part of that ecosystem worth having.
3. **The page's timers.** Coarse; spans on the page are a gross picture; counters exact. A page profile is
   for finding the one thing the page does differently (S17), not for 2 % comparisons.
4. **The clock's `unsafe`.** If PR-P2c fails with `Instant`, the TSC clock (30 against 62 ns) goes into the
   crate that may hold `unsafe`; calibrated against `Instant` at start, with the page keeping `performance.now`.
5. **wgpu 30.0.2's API** was not read here (the docs found were 27–29): TASK-S25-38 begins by compiling the
   timestamp, pipeline-statistics and counters calls against 30.0.2 and writes one line on what changed.
6. **Twelve pairs is 24 runs.** A flythrough of 600 frames is tens of seconds, so a `compare` is minutes; a
   `read` at τ = 1e-6 is 18 s a run on the PC (S25 §7.1) and 24 runs is seven minutes; `bake` of `town` is 20 s
   and eight. That is the price of a verdict that means something at σ = 3 %; `--fail-on work` needs one pair.
   On a quieter machine `calibrate` shows a smaller σ and the pair count can fall.
7. **Which scripts.** `flythrough`, `read` and `bake` exist as benches (`bake` = `cav run`'s signal). A
   scripted *edit* (S25-04's) and a *seek* script are easy follow-ups; listed in `plan/IDEAS.md` by the tasks.
8. **Paid profilers are ruled out (the owner, 7 Dec 2026).** Only free tools are used: our own `cav-prof` and
   the optional Tracy back-end (free and open source, needs a C++ compiler; whether to run it is the owner's
   choice). No paid tool is built for, listed as an idea, or asked about. The plan works without Tracy.
9. **No physics questions for George.**

---

## 13. References

| Status | Reference |
|---|---|
| S | `tracing` level filters (`max_level_*`, `release_max_level_*`): <https://docs.rs/tracing/0.1.24/src/tracing/level_filters.rs.html> |
| S | `wgpu-profiler`: scopes from timer queries, Chrome trace and Tracy export, the features it needs: <https://github.com/Wumpf/wgpu-profiler>, <https://docs.rs/crate/wgpu-profiler/0.27.0> |
| S | wgpu-types `Features` (timestamp and pipeline-statistics features, supported platforms): <https://docs.rs/wgpu-types/29.0.1/wgpu_types/struct.FeaturesWGPU.html>, <https://docs.rs/wgpu-types/27.0.1/wgpu_types/struct.Features.html> |
| S | wgpu internal counters (`InternalCounters`, `counters` feature): <https://wgpu.rs/doc/wgpu_types/counters/index.html> |
| S | Dawn: timestamp query inside passes (experimental): <https://dawn.googlesource.com/dawn.git/+/chromium/6594/docs/dawn/features/timestamp_query_inside_passes.md> |
| S | Chrome: WebGPU timestamp queries, 100 µs quantisation, the developer-features flag: <https://developer.chrome.com/docs/web-platform/webgpu/developer-features>, <https://groups.google.com/a/chromium.org/g/blink-dev/c/dtYJ0MQYMlU> |
| S | Perfetto: opening Chrome JSON traces; no overlapping `B`/`E`/`X`; flow events; legacy status: <https://perfetto.dev/docs/getting-started/other-formats> |
| S | `puffin` 0.20 (scopes 50–200 ns, `set_scopes_on`, `puffin_egui`, `puffin_http`), the version measured: <https://docs.rs/crate/puffin/0.20.0/source/README.md> |
| S | `tracy-client` and Tracy's zone cost (secondhand): <https://docs.rs/crate/tracy-client/0.18.4>, <https://redirect.github.com/nagisa/rust_tracy_client> |
| S | `optick`: <https://docs.rs/crate/optick/latest> |
| M | Paired *t*-test and its interval on log ratios, Benjamini–Hochberg (1995, JRSS B 57), Wilcoxon signed-rank: standard statistics, to cite properly when TASK-S25-40's slice notes are written; their behaviour here is `stats_sim.py`'s, not a citation |
| M | Windows `QueryPerformanceCounter` cost, `GetSystemTimes`, `GetProcessTimes`; Vulkan `VK_EXT_calibrated_timestamps`, DX12 `GetClockCalibration`; browsers' `performance.now()` coarsening |
| R | `docs/slices/S25.md` §7.1 (the baseline, the load, the flythrough columns), `plan/REBUILD.md` §5 and §2, `crates/cav-render/src/renderer.rs`, `crates/cav-gpu/src/native.rs`, `crates/cav/src/bench.rs`, `crates/cav/src/mcp.rs`, `crates/cav-sim/src/pool*`, `crates/cav-memtest` |
| X | `docs/research/profiler/spanbench.rs`, `spanbench.out.txt`, `spanbench-first-version.out.txt` (this note's §2.5); `stats_sim.py`, `stats_sim.out.txt` (§6.3, §6.4) |
