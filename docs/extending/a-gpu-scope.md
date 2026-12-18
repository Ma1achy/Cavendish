# Timing a pass or a part of one on the GPU

**Example to read:** the scene pass in `Renderer::draw_things` (`crates/cav-render/src/renderer.rs`),
which has a pass-level scope (`gpu.scene`) and four inner ones (`gpu.scene.ground_bodies`, `.chunks`,
`.bricks`, `.lines`), and the ring in `crates/cav-render/src/gpu_time.rs`.

GPU time is read from timestamp queries the pass itself writes, into a ring of three frames of
query sets and read-back buffers (`GpuTimer`, `SLOTS`). A frame's numbers arrive two or three
frames later, at the poll `GpuTimer::begin_frame` makes without waiting, so a timed frame costs the
CPU no stall (`gpu.blocking_polls` counts every wait; a drawn frame makes none: `PR-G1`).

## A scope on a whole pass (works on the page too)

1. Get the frame's timing: `let mut timing = self.timer.begin_frame(gpu);` (once a frame, before
   encoding; the renderer already does).
2. Give the pass its writes: `timestamp_writes: timing.render_writes("gpu.my_pass")` in the
   `RenderPassDescriptor`, or `timing.compute_writes("gpu.my_pass")` in the `ComputePassDescriptor`.
   The name starts `gpu.`. It needs only `TIMESTAMP_QUERY`, which the page asks for
   (`cav-app`'s `platform/web.rs`) and Chrome quantises to 100 µs (`GpuTimer::quantum_ms`).
3. That is all: `FrameTiming::resolve` and `FrameTiming::submitted` (already called at the end of
   the frame) resolve it, copy it and ask for the map. Without timestamp queries every call
   returns `None` and the pass is drawn as before.

## A scope inside a pass (native only)

1. Write a mark between two draws: `let a = timing.mark(&mut pass);` (an index, or `None` where the
   adapter cannot write inside a pass, which is the page).
2. Close the scope: `timing.between("gpu.my_pass.part", a, b)` between two marks, or against the
   pass's own edges with `FrameTiming::pass_edges`. A scope with either end absent is not recorded;
   the pass's scope stands.
3. A frame has `QUERIES` (64) indices: a scope costs two, a mark one. More are counted
   (`gpu.scopes_dropped`) and never silently lost.

## In the live viewer

A scope that is read back is also sent, with no code of its own, to the live viewer's GPU timeline
when the stream is on (`send_to_live_view` in `gpu_time.rs`; `docs/extending/a-live-viewer.md`).
Each `GpuScopeTime` carries its `start_ms` from the frame's start for that, so a scope's start is
derived from its own first timestamp (`derive`) and a new scope needs nothing more.

## Tests that hold it

- The ring's bookkeeping, the index allocator and the conversion to milliseconds are CPU tests in
  `gpu_time.rs` (`slots_are_reused_in_turn_and_full_means_untimed_not_waiting`,
  `overflowing_scopes_are_counted_and_never_overlap_indices`,
  `scopes_sum_to_the_frame_within_the_stated_band`).
- On the GPU tier, `crates/cav/tests/gpu_time.rs`: `gpu_timing_makes_no_blocking_poll_a_frame`,
  `gpu_scopes_sum_to_the_frame` (the passes' scopes sum to 0.85 to 1.02 of the frame: a pass left
  without a scope fails it) and `gpu_counters_equal_across_runs_and_the_rings_own_count`.
- If your pass is a new top-level pass of the frame, add its name to nothing: the sum picks up every
  pass-level scope, so the `PR-G2` check covers it.

## Turning timing on

Natively `CAV_GPU_TIMING=1` (timestamps) and `CAV_GPU_STATS=1` (pipeline statistics of the scene
pass, costlier, never on by default) at `Gpu::new`, or `Gpu::with_options(GpuOptions { .. })` in a
test. The page has timing wherever the browser offers `timestamp-query`.

## Notes
- `gpu.scene.bricks` runs from the end of the level-0 chunk draws to the lines, covering the far
  coarse-surface (`SurfaceArena`) and coarse-brick (`QuadArena`) draws, as the bench's bricks column
  always did.
- Read every frame's numbers with `GpuTimer::drain_results` (the newest alone: `Renderer::gpu_timing`).
- A scope is allocated only for a pass that will run; a scope whose timestamps were never written is
  dropped by `derive`, so an absent pass is absent, not a zero-length one.
