# A professional profiler and debug tooling, for people and for agents

> Research note for the profiler tasks TASK-S25-31 … 41 (the owner's ruling of 2 Dec 2026: Cavendish gets a
> proper, full profiler and debug tooling, usable in the app and headless, and designed first for the AI agents
> that do the optimisation work). Method note, not a slice brief. Written 2 Dec 2026 on branch
> `research/profiler`. GPU-free; no engine code was changed.
>
> **Sources.** Each reference in §12 carries a status: **S** = a search this session returned the passage or
> the page's summary (the page was not read in full); **M** = from memory, *not* checked, a pointer to read;
> **R** = this repository's own code or documents; **D** = derived here; **X** = measured here (§2.5).
> The measured numbers are from a cloud VM (Xeon 2.3 GHz, 4 vCPU, Linux), not the build PC: they are floors
> and orderings, not the build PC's numbers. The tasks re-measure on the PC before any bound is kept.

---

## 0. Answer in brief

1. **One facade, our own, thin: a `cav-prof` crate** (no dependencies but `web-time`; no `unsafe`) with
   `span!`, `count!`, `gauge!` and `tag!` macros. It records into per-thread buffers, with a compile-time
   switch (feature `prof`: off means the macros expand to nothing) and a run-time switch (one relaxed load).
   It writes a Chrome/Perfetto JSON trace and a versioned JSON summary of its own. **Not** `tracing` as the
   instrument: measured 150 ns a span with an empty registry and 1,090 ns with `tracing-chrome` (§2.5), five
   to twenty times ours, and its model (events with formatted fields, a subscriber that sees each one) is
   not the one an agent needs (aggregates, counters, a schema). **Not** `puffin` as the instrument (121 ns,
   frame-oriented, `puffin_egui` pins an `egui` version while this workspace pins `=0.37.0`), though its
   scope macro is the shape we copy. **Tracy** (65 ns, live, the best viewer there is) and **Superluminal**
   (Windows, sampling plus markers) are optional back-ends of the same macros, for a person on the dev PC;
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
   `cav profile compare` alternates two binaries over repeated runs and prints per-span change with 95 %
   intervals, flagging only what is significant; exit codes and a one-line verdict are for scripts.
6. **The panel and the debug views come out of the same data.** The in-app panel (frame budget bar, CPU and
   GPU timeline of the last N frames, read share, preview/refine and bake/stream fronts, memory by
   subsystem, counters) and every debug view (overlays, leaf bounds, LOD cut, octree depth, bands, cache hit
   rates, stream queue) are reachable by console line, CLI and MCP tool, because they are rows of one table
   (principle 11), and each has a JSON form and a short text form.
7. **Regression guarding that cannot fail on the slow build PC.** A `perf` tier compares a run with a stored
   baseline: **work counters fail the tier** (they are machine-independent, so they are correctness-like);
   **times never fail on the build PC**, are recorded as a trend (`docs/perf/history.jsonl`), and fail only
   on a machine marked as the performance machine, with a noise model.
8. **Eleven tasks, TASK-S25-31 … 41** (§11), each with exits and tests that have a control arm: profiling
   on gives the same bits as off (control: a planted perturbation is caught); overhead below a bound written
   before measuring (control: a planted per-span delay trips it); trace totals agree with `cav bench`
   (control: a span dropped from the code is seen); the summary detects a planted slowdown and does not flag
   a no-change run.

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
thousands a frame, on only with `--detail`); never per kernel call or per voxel. The **rule of grain**:
a span is only worth it if it lasts at least 50× its own cost (§2.5): about 3 µs at 57 ns, so spans below
~20 µs are counters. This is why the kernel has none.

`count!` and `gauge!` (§5) are the other two kinds. `tag!("scene", "town")` sets a run-level key
(scene, parameters, threads, τ), which is how "the scene and parameters that produced them" travel with
every span of the run without being repeated in each.

### 2.2 Compile-time and run-time switches (zero cost when off)

- **Compile time.** Cargo feature `prof` on `cav-prof` (forwarded by `cav-engine`, `cav-sim`, `cav-render`,
  `cav`, `cav-app`). Without it every macro expands to `()` and the crate has no code at all: a test
  compiles a probe crate both ways and compares the assembled function (or, cheaper, that
  `cargo expand`-free `cfg` tests see the macros as empty). With it, the cost is a relaxed `AtomicU8` load
  and a branch per site (measured 0.2 ns more than none: 0.6 against 0.4 ns, §2.5) while the run-time
  switch is off.
- **Run time.** `PROF_STATE`: off / counters / spans / spans+detail. Set by `cav profile`, `CAV_PROF=…`, the
  `profile` console line, the MCP tools and the panel's button; changeable while running (that is how an
  agent profiles the running app: start, wait, stop, fetch).
- **Which builds have `prof`.** Recommendation: **native builds have it compiled in, off by default** (so
  any binary the agent has can be profiled without a rebuild, which saves a build per question), the page
  does not (binary size; the page has `--features prof` when profiling it). TASK-S25-31's overhead exit
  (§11) is the check: compiled-in-and-off within the bound of compiled-out on the benches; if it is not,
  the default flips to opt-in and one line says why.
- **`tracing`'s own static filters** (`max_level_off` and its `release_` variants) do remove disabled
  callsites from the binary [S: docs.rs level_filters], so `tracing` is *capable* of zero cost; that is not
  why it is not chosen (§2.4).

### 2.3 Threads, rayon and the read's steps

- Each thread has its own buffer (a `thread_local!` `Vec` of fixed-size records, 32 bytes: callsite id,
  start, duration, two args) and registers its name once (`cav-read-3`, `cav-maker-1`, `cav-mesh-0`, `main`,
  `egui`): the pool already names its threads. No lock on the hot path; buffers are drained at a frame's end
  (the ring of last N frames for the panel) and when the thread exits.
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
| **Own facade (`cav-prof`)** | 56 ns with `Instant`; 31 ns with a TSC clock; 0.6 ns off | Perfetto (JSON), the panel, a text summary | **Yes**, it is the schema | **Chosen.** Smallest; the data model (spans, counters, gauges, tags, parentage across threads) is the one needed; no vendor in engine code |
| `tracing` + `tracing-subscriber` | 147 ns (empty registry); 0.6 ns with no subscriber | none | no; events, not aggregates | Rejected as the instrument. Its ecosystem (`tracing-tracy`, `tracing-chrome`) is its strength, and we reach Tracy another way |
| `tracing` + `tracing-chrome` | **1,092 ns** | Perfetto | trace only | Rejected: 19× ours; a writer thread and per-event allocation. Fine for a rare trace, not for a frame with 300 spans |
| `puffin` (+ `puffin_egui`, `puffin_http`) | 117 ns on; 2.1 ns off | its egui viewer, `puffin_viewer` | its own format | Rejected as the instrument: frame-based, no counters, a pinned `egui`. Worth copying: the macro shape, the global on/off |
| `tracy-client` (`tracing-tracy` is the adapter) | 65 ns, no viewer connected (X); about 15 ns a zone claimed by Tracy's own docs [S, secondhand] | **Tracy** (the best live viewer: zones, memory, plots, GPU zones, lock contention) | its capture format, not ours | **Optional back-end**, a feature `tracy` for the dev PC (needs a C++ compiler at build; the server runs on the owner's machine) |
| Superluminal (`superluminal-perf`) | not measured; markers only, a no-op off Windows [S] | Superluminal (paid, Windows, sampling plus markers) | no | **Optional markers** under a feature `superluminal`, three lines of code in the facade; the owner's choice whether to own the tool |
| Optick (`optick`) | not measured | Optick | no | Rejected: Windows only in practice; last release 2020 [S] |
| `cargo flamegraph` / the sampler | sampling, no per-call cost | folded stacks | text | Stays (`xtask profile`); finds the hot function without instrumenting |
| `wgpu-profiler` | GPU only | Chrome JSON, Tracy | trace | **Read, not adopted**: the ring-of-queries design in §3 is its design; we need the same on our own types and with the page's constraints; adopting it adds a crate whose version follows `wgpu`'s major (this repo pins `=30.0.2`) |

The cloud VM's `Instant::now()` costs 24 ns a read (49 ns for the pair), a virtualised clock; Windows'
`QueryPerformanceCounter` is of the same order [M]. The cost is the clock, not the record: the push into a
thread-local vector with a TSC clock is 31 ns, the same with `Instant` 56 ns. `rdtsc` is `unsafe` and the
workspace forbids that, so the choice is: start with `Instant` (it is the one clock that also works in the
page), and if the overhead exit fails, move the clock into the small crate that may hold `unsafe` (§4.2).

### 2.5 Measured: the cost of a span (X)

Source: `docs/research/profiler/spanbench.rs` (a scratch crate, not part of the workspace; its
`Cargo.toml` is kept as `spanbench.Cargo.toml.txt`), output `spanbench.out.txt`. A span around a
0.4 ns body, two million iterations, median of seven, release, an idle 4-vCPU VM.

| | ns a span |
|---|---|
| the body alone | 0.4 |
| own, compiled in, run-time **off** | 0.6 |
| own, **on**, TSC clock, thread-local push (24-byte record) | 31.4 |
| own, **on**, `Instant`, thread-local push | 56.3 |
| `Instant::now()` + `elapsed()` alone | 49.2 |
| `tracing` span, no subscriber | 0.6 |
| `tracing` span, empty `Registry` | 147.5 |
| `tracing` span, `Registry` + `tracing-chrome` to `/dev/null` | **1,092** |
| `puffin` scope, off / on | 2.1 / 117.2 |
| `tracy-client` span, no viewer | 64.6 |

What follows, written as criteria for TASK-S25-31 **before it measures on the PC**:

- A frame with 300 L1 spans at 57 ns is 17 µs, 0.4 % of the flythrough's 4.4 ms p50: a bound of **3 %**
  for spans on (L0 + L1) is generous, **8 %** with `--detail`, **1 %** counters only, **0.5 %** compiled in
  and off (against compiled out). All as the ratio of medians of alternated runs, with its 95 % interval
  (§6.4), judged at the upper end of the interval.
- Control: a build with a deliberate 2 µs spin in every span must *fail* the 3 % bound on the same benches.
- The VM numbers are not carried to the PC; they set the order: the facade is a few tens of ns, `tracing`
  with a Chrome writer is a microsecond. If the PC's `Instant` is slower than 60 ns, the bounds are
  re-stated with the PC's number written first.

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

Tests (TASK-S25-31, extended by -32): the bundle hash, the signal hash (`59fc4145077f10b7` style: the S25
record's), the leaves-read ledger, and a headless render's pixels on `town` (GPU tier) identical with
`PROF_STATE` off, counters, spans and spans+detail, at 1 and 8 threads. **Control:** a test-only feature
`prof-poison` that makes the profiler's span-end add one ulp to a thread-local the test reads — a test that
cannot see that perturbation is not a test; with it, the equality test must fail. A second control: the
same comparison between two *different* scenes must differ (the hash can tell).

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
3. **Unaccounted** = allocator live − Σ owners' reports. Not zero (the stack of the standard library,
   `String`s, `HashMap` overhead nobody reports), but **stable**; the leak detector watches its slope.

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
with `unsafe`.) Overhead is measured like a span's and has a bound: ≤ 3 % on `bench tower τ=1e-2` wall with
the allocator on, control a deliberate extra atomic on every allocation.

### 4.3 Leaks

A leak is live bytes that grow with repetition of something that should be neutral. Test: load a scene,
run, unload (or edit and undo), `k = 6` times; record `live` after each at a quiescent point (workers held,
streaming idle); fit the slope over cycles 2–6. **Pass:** slope ≤ 1 % of cycle-1's live bytes per cycle and
GPU ledger live bytes by kind back to cycle-1's. **Control:** a test-only hook leaks 1 MiB a cycle; the
test must see it. The same measure runs as the `perf` tier's memory row.

---

## 5. Counters, gauges and the work they prove

| Class | Meaning | Compared by `diff` as |
|---|---|---|
| `work.*` | **Deterministic** given scene, parameters and seed, independent of thread count and timing: `read.leaves_read`, `read.nodes_visited`, `read.series_terms`, `read.kernel_calls` (by regime), `read.chunks_opened`, `octree.nodes_built`, `mesh.vertices`, `gpu.draw_calls`, `gpu.bytes_uploaded` (per scripted frame) | **exactly**: any change is reported with its ratio and flagged |
| `state.*` | Depends on timing or order but bounded: `stream.cache_hits` / `misses` (the worker race), `stream.let_go`, queue lengths, `pool.steals` | statistically, from repeated runs; never an exact gate |
| `gauge.*` | A value sampled each frame (queue length, resident bytes, bake front, preview/refine level) | as a series, p50/p99 |

- **Increment at block grain, not call grain.** A kernel call count is `add(calls_in_this_leaf_block)` once
  per block of a few hundred calls, or derived from what the loop returns (the walk already returns its node
  count; `LeavesRead` is in the ledger). Thread-local plain integers, flushed at span end and thread exit;
  no shared atomic on the hot path (an atomic on every call would contend across eight workers).
- **Thread-count independence is a test.** The `work.*` set of `bench tower town τ=1e-2` is identical at
  `CAV_THREADS=1` and 8 (control: a counter planted to count *steals*, declared `work`, must fail the
  test, proving the test can see non-determinism; it is then re-declared `state`).
- **Why this matters for the agent.** On a loaded Windows PC the same read has taken 66.7 s and 50.0 s in
  two runs (S25 §7.1: 66.71, 49.73, 49.98 s); the leaves read were 688,799 every time. "This change reads
  4.8× fewer leaves" is proved by one run; "this change is 3 % faster" needs seven alternated runs. The
  hot-spot report therefore lists, for each hot span, its counters per call (leaves per call, terms per
  leaf), so the next question — *what work is this span doing too much of?* — is answered in the same file.

---

## 6. Outputs

### 6.1 The commands

```
cav profile run <scene> --script flythrough|read|bake|exec:<file> [--frames N] [--tower n] [--tolerance τ]
                        [--read off|beside] [--threads n] [--detail] [--gpu-stats] [--out DIR]
cav profile show   <summary.json> [--top N] [--json]
cav profile compare --a <cav-binary> --b <cav-binary> --runs 7 [--noise-floor] -- <the run's arguments>
cav profile diff   <a.json> <b.json> [--threshold 2%] [--fail-on regression|any|work]
cav profile calibrate [--runs 10]        # A/A: this machine's noise floor and load baseline
cav profile flame  <summary.json>        # folded stacks for a flamegraph (text)
```

`run` writes `DIR/trace.json` (Perfetto-openable), `DIR/summary.json`, `DIR/summary.txt`; the last line of
stdout is the **one-line verdict**:

```
PROFILE ok scene=town script=flythrough frames=600 p50=4.41ms p99=15.4ms budget=16.7ms over=12(2.0%) bound=CPU top=read.leaf_block:41%self rc=0
```

Scripts: `run` exits **0** (ran, within budget or no budget asked), **1** (error: bad arguments, a scene
that does not load; the message on stderr), **2** (ran but a stated budget was exceeded, `--budget-ms` or
the data budget). `diff` and `compare`: **0** no significant change; **2** a significant regression (a time
or a work counter); **3** significant improvement(s) only; **4** inconclusive (the noise is too large for
the stated resolution: more runs or a quieter machine); **1** error. The verdict line says why in one line
(`DIFF regression: render.bricks +6.1% [3.9,8.4] work: gpu.draw_calls +0, read.leaves_read +0`).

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
  slow_frames{ n, spans_over_represented[{name, ratio, extra_ms_per_frame}] },
  verdict{ text, exit } }
```

Percentiles from a per-name log-bucket histogram (3 significant digits, 1 µs to 100 s: about 2,000 u32
buckets ≈ 8 KB a name; 200 names ≈ 1.6 MB), exact to 1 %; no raw events are kept except for the trace.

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
(a serial section); **(d)** the **slow-frame differential**: spans whose share of the slowest 1 % of
frames is at least 1.5× their share of the median frames, with extra ms per frame — this is the p99
question the flythrough work kept asking (what *is* different in the 15 ms frames?), asked of the data by
default. Each entry carries file:line, counters per call and the run's scene and parameters. A test plants a
known hot span (a spin of 30 % of a frame in `read.walk`) and asserts the report ranks it first, and runs a
profile of a deliberately flat workload and asserts (a)–(d) produce *no* entries rather than the top of
the noise (control for "the report always says something").

### 6.4 Comparing two builds: noise-aware, alternated

The 15 % quiet rule of S25 was **not met for a whole session** (30–41 % mean load, the agent itself,
S25 §7.1). The method must work on that PC, not wait for a quiet one.

- **Alternated runs.** `compare` runs A, B, A, B, … (n ≥ 5 pairs, default 7; the order within a pair
  alternating) so slow drift (thermal, boost clocks, another process) falls on both. The unit of analysis
  is the **pair's log ratio** per span: `log(B_i / A_i)` of its total self time per frame (or per call).
- **The estimate and its interval.** The Hodges–Lehmann median of the pair log-ratios, a 95 % **paired
  bootstrap** (percentile) interval over the pairs, reported as a percentage change `[lo, hi]`. With 7 pairs
  the exact sign-flip test's smallest two-sided p is 2/128 ≈ 0.016, so the bootstrap is a report, the
  sign-flip is the gate.
- **What is flagged.** A span is flagged when its interval lies wholly outside ±`max(threshold, MDE)`,
  where the threshold defaults to 2 % and **MDE** is the machine's minimum detectable effect from
  `calibrate` (A against A, 10 pairs: the pooled spread of the pair log-ratios of the root span; stored in
  `target/prof/noise.json` with the host's load). Across the ~hundred spans tested, **Benjamini–Hochberg at
  5 %** controls the false discoveries; only spans with self ≥ 1 % of the run are tested, the rest are
  listed unflagged. A pair is dropped when the host's load during either of its runs exceeded twice the
  calibration's median (the loads are in the files); `n_used` is printed, and below 4 pairs the verdict is
  *inconclusive* (exit 4), never a guess.
- **Canary.** Before and after each run a fixed 20 ms integer spin is timed (`load.canary_ms`): the machine's
  momentary speed. It is a covariate, not a filter: the report lists the canary's change between A and B
  (a 5 % slower canary on B explains a 5 % slowdown), and `compare` prints it beside the verdict. A test
  checks that the canary tracks a planted background spinner.
- **Work counters** are compared exactly on the same pairs: identical in all pairs → "unchanged"; changed
  → flagged with the ratio, never subject to noise. This is the part an agent can use on any machine.
- **The Windows background-load baseline.** On Windows: `GetSystemTimes` sampled at 1 Hz (the sampler tool
  already links `windows-sys`; the profiler reads the system's idle fraction, minus its own process's CPU
  from `GetProcessTimes`), on Linux `/proc/stat`. The run records `before`, `during_mean`, `during_max`.
  The agent's own load is part of what it must account for, so `compare` prints it: "load 31 % mean,
  A 29 %, B 34 %: B ran slower and busier".
- **Statistics tests (controls).** (i) *Synthetic, seeded*: pair log-ratios drawn from `N(δ, σ)`, σ from the
  calibration's range (1–6 %): at δ = 0, the flag rate over 2,000 draws ≤ 5 % (per span before BH, ≤ 5 %
  per run after); at δ = +5 % and σ = 3 %, n = 7, detection ≥ 90 %; at δ = +5 % and σ = 15 %, the verdict is
  *inconclusive*, not "no change". (ii) *Planted slowdown, real*: `CAV_PROF_PLANT=read.walk:+50%` busy-waits
  in the span after its work; `compare` of the planted build against itself-unplanted must flag
  `read.walk` (and not an unrelated span) in 7 of 7 alternated runs on a small scene. (iii) *A/A real*:
  seven alternated runs of one build must return exit 0 or 4 — never 2 or 3; the test passes on
  inconclusive (a loaded machine) but its planted-arm twin must return 2 and must **not** pass on
  inconclusive. Neither tolerance is moved to pass: if (iii) flakes, the threshold stays and the
  load gate gets stricter.

### 6.5 Perfetto and Tracy

`trace.json` is the Chrome Trace Event Format: `X` complete events per span with `args` (callsite file:line,
the span's arguments, `alloc_bytes`), `C` counter events for gauges, `M` metadata for thread and GPU track
names, `s`/`f` flow events for adoption and CPU→GPU. Perfetto's UI opens it directly (a "legacy, best effort"
format [S: Perfetto docs], which is fine here: a stable, simple, widely read one; the agent reads the
summary, the person opens the trace). **A cap**: 4 million events (~100 MB), then the writer stops and
counts `trace.dropped` — a trace of a 600-frame flythrough at L1 is about 200k events.
The **live Tracy** connection (`--features tracy`, `cav profile run --tracy`, or the panel's toggle) maps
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

- **`cargo xtask perf`** runs a short fixed set (the flythrough at 300 frames, `bench tower τ=1e-2`, a
  small bake, a leak cycle) with `cav profile run`, compares with `docs/perf/baseline.json` (a
  `cav-profile/1` summary per case, with the build's git hash and the host description) and appends the
  run to `docs/perf/history.jsonl` (one line: date, git, machine, p50/p99, the top counters). It is run
  by the owner's loop at the end of a slice (like `validate`), not in `quick`.
- **What can fail.** (1) **Work counters** differing from the baseline beyond a per-counter tolerance
  (default exact) **fail** the tier on any machine: a change in work is a change of the code's behaviour and
  is either intended (refresh the baseline in the same PR with a line saying why) or a bug. (2) **Memory**:
  the leak slope and peak against the subsystem caps fail on any machine. (3) **Times** on a machine not
  marked as the performance machine (`perf.machine = "build-pc"` in `perf-machine.ron` or the `CAV_PERF_STRICT`
  variable unset): *recorded only*, a warning printed when the §6.4 test flags a regression, **never a
  failure**. On the machine marked as the performance machine, a flagged regression beyond the budgets
  stored in the baseline fails. The owner's ruling (the build PC is correctness-only; targets measured on a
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
- A/B with intervals and a flag only for what is significant; `inconclusive` is an answer; exit codes and a
  one-line verdict.
- Small answers: every MCP profile response fits an agent's context (caps stated).
- A headless screenshot of the panel from fixtures.
- A recipe, `docs/extending/profiling.md`, short enough to read in a minute (below), kept true by the slice
  that changes it.

The recipe's skeleton (TASK-S25-33 writes it; later tasks keep it true):

```
# Profiling and comparing a change (for agents)
1. Where does the time go?       cav profile run town --script flythrough --frames 600 --out target/prof/a
                                 cav profile show target/prof/a/summary.json        # top spans, counters, verdict
2. What work is it doing?        look at work.* counters per call in the hot spot, then profile_span / cav profile show --span <name>
3. Change code, rebuild release; keep the old binary (target/prof/bin-a).
4. Did it help?                  cav profile compare --a target/prof/bin-a/cav --b target/release/cav --runs 7 -- run town --script flythrough
                                 exit 0 same, 2 regression, 3 improvement, 4 inconclusive (read the load line)
5. Work counters are exact: if `read.leaves_read` fell, it does less work whatever the times say.
6. Before the PR: cargo xtask perf
```

---

## 11. Task split (continues S25: the highest id in `plan/tasks.yaml` is TASK-S25-30)

In order; each measured before the next starts; branch `task/<id>`, one PR each. The profiler's first
three tasks are useful to the S25 speed work still open (-29's pass costs, the next E7 measurement).

| id | Task | Exits and tests (every test has a control arm) |
|---|---|---|
| **TASK-S25-31** | **`cav-prof`: the facade.** `span!`, `count!`, `gauge!`, `tag!`, `context`/`adopt`; per-thread buffers; feature `prof` and `PROF_STATE`; the frame ring; histograms; no deps but `web-time`; page builds with it off and compiles with it on. | **P1** bits: bundle hash, signal hash, leaves-read ledger identical with state off/counters/spans/detail at 1 and 8 threads (control: `prof-poison` changes a bit and the test fails; two scenes' hashes differ). **P2** overhead bounds written in §2.5 (compiled-in-off 0.5 %, counters 1 %, spans 3 %, detail 8 %) on the flythrough p50 and `bench tower`, alternated 7 pairs, upper end of the 95 % interval (control: a 2 µs spin per span fails the 3 % bound). **P3** zero cost compiled out (a probe crate has no profiler symbols). Per-span cost measured on the PC and recorded. |
| **TASK-S25-32** | **Instrument the engine.** Spans and counters through the read, walk, chunk trees, kernel (counters only), bake, streaming, world store, octree, frame and each render pass, MCP and console; `docs/profile/spans.md` the catalogue; counters in `Streaming` moved to the registry; the pool's `context`/`adopt`. | **P4** every name in code is in the catalogue and conversely (control: a span added with no catalogue line fails). **P5** `work.*` counters identical at `CAV_THREADS=1` and 8 on `bench tower town τ=1e-2`, and equal to the ledger's leaves/nodes (control: a planted steals counter declared `work` fails). **P6** self-time conservation: per thread, Σ self = the root's duration within 0.1 % (control: a span removed from a hot path leaves unattributed time that the check sees). **P7** no span shorter than the grain rule in L1 on the town flythrough (a check of the summary: p50 ≥ 3 µs for every L1 span; control: a span planted in the kernel loop fails). |
| **TASK-S25-33** | **Outputs and `cav profile run`.** Trace writer (Chrome/Perfetto JSON, caps, flows), `summary.json` `cav-profile/1` with its JSON Schema file, `summary.txt`, `show`, the hot-spot report and the slow-frame differential, exit codes and the one-line verdict; scripts `flythrough`, `read`, `bake`, `exec`; the host load sampler (Windows `GetSystemTimes`/`GetProcessTimes`, Linux `/proc/stat`) and canary; `docs/extending/profiling.md`. | **P8** the trace's totals agree with `cav bench`: Σ `frame` durations vs the CSV's `ms` mean within **1 %**, `read.tower` total vs `bench tower`'s read seconds within **2 %**, on the same run (control: the check run against a trace with a span's duration inflated by 5 % fails). **P9** schema: generated = committed, a sample validates, text and JSON agree on every number (control: a number changed in one fails). **P10** the hot-spot report ranks a planted 30 % span first and reports nothing on a flat workload (§6.3). **P11** trace opens: parsed by a JSON check for the Perfetto rules (no overlapping `X` on a track; control: a planted overlap is flagged). Exit codes by a test per code. |
| **TASK-S25-34** | **GPU time without a stall.** The ring of query sets and read-back buffers, named scopes, pass-level `timestampWrites`, inner marks where `INSIDE_PASSES`, the page's fallback (pass total; `timestamp-query` where offered; 100 µs quantisation recorded), GPU counters (passes, dispatches, draws, bytes uploaded, buffers created), pipeline statistics natively and opt-in, the CPU↔GPU alignment and its uncertainty, GPU lanes in the trace and the summary's `bound` line; `CAV_GPU_TIMING` kept as an alias. | gpu tier: **G-P1** with GPU timing on, the flythrough's CPU p50 within **3 %** of off (the old design failed this: the stall) — control: the old `poll(wait)` in a test build fails it. **G-P2** each pass's GPU time summed within **10 %** of the frame's GPU time from one timestamp pair around the whole frame (control: a pass's scope dropped from the code). **G-P3** counters equal across two runs of the same scripted views (draws, bytes) and equal to a count made by the test's own wrapper. The coordinator runs these on the PC; CPU tests cover the ring's bookkeeping with a fake device (slot reuse, overflow counted, ready order). |
| **TASK-S25-35** | **Memory.** `cav-prof-alloc` (counting allocator in a crate that may hold `unsafe`, feature `prof-alloc`, off in release, `cav-memtest` re-exports it); per-span `alloc_bytes/count`; `MemoryLedger` and the owners' reports; GPU ledger by kind with a cross-check to wgpu's counters; `budgets.ron`; the leak cycle. | **M1** allocator overhead ≤ 3 % on `bench tower τ=1e-2` (control: an extra atomic per allocation fails). **M2** Σ owners' reports + unaccounted = allocator live, by construction and unaccounted stable (slope ≤ 1 % a cycle) over six load/unload cycles (control: a planted 1 MiB-per-cycle leak is found). **M3** GPU ledger within a stated tolerance of wgpu's counters (control: a buffer created outside the ledger shows the gap). **M4** each subsystem's cap is its `Caps` (one source) and the budget check says over/under correctly (control: a cap set to 1 byte reports over). |
| **TASK-S25-36** | **`compare`, `diff`, `calibrate`.** Alternated runs of two binaries, paired log-ratio estimates, Hodges–Lehmann and the paired bootstrap, sign-flip gate, Benjamini–Hochberg, the MDE from the A/A calibration, load and canary covariates, exit codes 0/2/3/4/1 and the one-line verdict. | **S1** synthetic, seeded: false-flag rate ≤ 5 % at δ = 0 over 2,000 draws; detection ≥ 90 % at +5 % with σ = 3 %, n = 7; *inconclusive* (not "no change") at σ = 15 % (control: a version using the unpaired mean flags noise). **S2** planted slowdown (`CAV_PROF_PLANT=read.walk:+50%`): flagged in 7 of 7 runs, no unrelated span flagged (control: planted +0 not flagged). **S3** A/A real: exit 0 or 4, never 2 or 3 (control twin: the planted build must give 2 and must not pass on 4). **S4** a counter changed by one in the files is flagged by `diff` with exit 2 (control: unchanged files give 0). |
| **TASK-S25-37** | **Debug views and counters on every interface, and the MCP tools.** `ui/debug.ron`; `debug` and `profile` console lines; CLI `cav profile …` wired; MCP `profile_start/stop/summary/span/counters/diff`, `debug_view`; `cav-debug/1` JSON and the ≤ 10-line text for each; the page's profile (spans off, counters on). | **I1** every row of the table is a console line, a CLI argument and an MCP tool or argument (control: a row with no handler fails). **I2** an MCP session: `profile_start`, a scripted `command` sequence, `profile_stop`, `profile_summary` returns a valid `cav-profile/1` whose frame count equals the frames driven (control: stopping before driving gives 0 frames). **I3** size caps: every response ≤ its stated limit on `town` (control: a limit set to 10 bytes truncates with the stated marker, never silently). **I4** the tool-count scan updated, its bare-tool control kept. |
| **TASK-S25-38** | **The profiler panel.** Frame budget bar, CPU/GPU timeline for the last N frames, frame strip, read share, preview/refine and bake/stream fronts, memory by subsystem, counters table, controls, as layout data; the headless screenshot of the panel from a fixture; a pass of dense, label-only styling per the owner. | **U1** from a fixture ring, the 22 ms frame's bar is red and a 9 ms frame's is not (control: budget 30 ms makes both not red). **U2** the strings of the panel are labels, numbers and units only (scan; control: a sentence added fails). **U3** the panel costs ≤ 0.3 ms of the frame with the ring full (S20's `--measure` pattern; control: a deliberately slow draw fails). **U4** screenshots: panel on `town` flythrough (GPU, the PC), on the fixture (CPU), light and dark. Listed for the coordinator. |
| **TASK-S25-39** | **The `perf` tier.** `cargo xtask perf`, `docs/perf/baseline.json`, `history.jsonl`, the plot, the strict-machine switch; counters and leaks fail anywhere, times only on the marked machine. | **R1** a no-change run passes on both modes; a planted counter change fails on both; a planted +50 % time is *warned* on the build PC and *fails* under `CAV_PERF_STRICT` (control: the strict flag unset must not fail). **R2** a hand-edited baseline counter fails. **R3** the history line is valid JSON with the host and git hash (schema). **R4** the tier is outside `quick`; `quick`'s floor unchanged except for the new unit tests. |
| **TASK-S25-40** | **Optional back-ends: live Tracy and Superluminal markers.** Feature `tracy` (spans → zones, counters → plots, GPU scopes → GPU zones, allocations → memory) and `superluminal` (markers); `cav profile run --tracy`; the panel's toggle; nothing in the engine names a vendor. | **T1** with the features off the crate graph has neither `tracy-client` nor `superluminal-perf` (a `cargo tree` check; control: the feature on shows it). **T2** with `tracy` on, a run's spans with no viewer connected cost ≤ the §2.5 bound plus 5 % (control: the 2 µs spin). **T3** the owner connects Tracy on the dev PC (a manual line in the report; no CI). |
| **TASK-S25-41** | **The profiler's record.** The measurements on the PC (the §2.5 table redone, the overhead bounds, the host noise floor from `calibrate`), `docs/ARCHITECTURE.md` (the profiler's place: crate, allowed dependencies, the switches), `docs/extending/profiling.md` and the recipe for adding a span, a counter, a gauge, a panel row and a debug view, the validation report regenerated against the previous tag, PROGRESS. | **V1** the report regenerated, no case dropped, no tolerance moved. **V2** the recipe followed by a fresh agent (a reviewer run) profiles and compares a planted change in the stated commands and gets the right verdict. |

Order and dependencies: 31 → 32 → 33 (the first usable tool) → 34, 35 (independent) → 36 → 37 → 38 → 39 →
40 → 41. 36 needs 33's files; 38 needs 34 and 35 for the GPU lane and the memory rows (it can draw from
fixtures before); 39 needs 36. Nothing here waits on the open S25 speed tasks or blocks them.

---

## 12. Risks, choices worth a second look, and what to ask

1. **`prof` compiled in by default on native builds.** The bound in P2 decides; flips to opt-in if it
   fails. (A binary the agent already has can be profiled without a rebuild: the reason to try.)
2. **Own facade against `tracing`.** The cost is the 5–20× of §2.4 and the data model. The price of our own
   is a crate to maintain (about 1,500 lines, Chrome writer included) and no `tracing-*` ecosystem; the Tracy
   back-end recovers the one part of that ecosystem worth having.
3. **The page's timers.** Coarse; spans on the page are a gross picture; counters exact. A page profile is
   for finding the one thing the page does differently (S17), not for 2 % comparisons.
4. **The clock's `unsafe`.** If P2 fails with `Instant`, the TSC clock (31 against 56 ns) goes into the
   crate that may hold `unsafe`; calibrated against `Instant` at start, with the page keeping `performance.now`.
5. **wgpu 30.0.2's API** was not read here (the docs found were 27–29): TASK-S25-34 begins by compiling the
   timestamp, pipeline-statistics and counters calls against 30.0.2 and writes one line on what changed.
6. **The statistics are small-n.** Seven pairs, paired, with a sign-flip gate: the conservative choice; more
   runs buy resolution. `calibrate`'s MDE tells the agent how small a change *this machine* can see.
7. **Which scripts.** `flythrough`, `read` and `bake` exist as benches (`bake` = `cav run`'s signal). A
   scripted *edit* (S25-04's) and a *seek* script are easy follow-ups; listed in `plan/IDEAS.md` by the tasks.
8. **For the owner.** Superluminal (paid) and Tracy (free, needs a C++ compiler): whether to own either. The
   plan works without both.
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
| S | `puffin` (scopes 50–200 ns, `set_scopes_on`, `puffin_egui`, `puffin_http`): <https://docs.rs/crate/puffin/0.20.0/source/README.md> |
| S | `tracy-client` and Tracy's zone cost (secondhand): <https://docs.rs/crate/tracy-client/0.18.4>, <https://redirect.github.com/nagisa/rust_tracy_client> |
| S | `superluminal-perf` (Embark): <https://github.com/EmbarkStudios/superluminal-perf-rs>; `optick`: <https://docs.rs/crate/optick/latest> |
| M | Hodges–Lehmann estimator; the paired bootstrap; Benjamini–Hochberg (1995): standard statistics, to cite properly when TASK-S25-36's note is written |
| M | Windows `QueryPerformanceCounter` cost, `GetSystemTimes`, `GetProcessTimes`; Vulkan `VK_EXT_calibrated_timestamps`, DX12 `GetClockCalibration`; browsers' `performance.now()` coarsening |
| R | `docs/slices/S25.md` §7.1 (the baseline, the load, the flythrough columns), `plan/REBUILD.md` §5 and §2, `crates/cav-render/src/renderer.rs`, `crates/cav-gpu/src/native.rs`, `crates/cav/src/bench.rs`, `crates/cav/src/mcp.rs`, `crates/cav-sim/src/pool*`, `crates/cav-memtest` |
| X | `docs/research/profiler/spanbench.rs`, `spanbench.out.txt` (this note's §2.5) |
