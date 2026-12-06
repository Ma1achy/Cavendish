# TASK-S25-38 report: GPU time without a stall

Branch `task/TASK-S25-38`. Cloud builder, no GPU: **built, linted and CPU-tested; the GPU tier has
not been run.** Record: `docs/slices/S25.md` §7.46. Design: `docs/research/profiler.md` §3, §11.

## What changed
- `cav-render/src/gpu_time.rs` (new): the ring (`SLOTS` = 3 frames of query set, resolve buffer,
  read-back buffer), `Ring` / `Allocator` / `derive` (no device, CPU-tested), `GpuTimer`,
  `FrameTiming` (`render_writes`, `compute_writes`, `mark`, `between`, `pass_edges`,
  `statistics_begin/end`, `resolve`, `submitted`), `GpuFrameTimes`, `Alignment`.
- `renderer.rs`: the per-frame query set and `wait_indefinitely` are replaced by the ring;
  `gpu.cull`, `gpu.scene`, `gpu.depth_resolve` at pass level and four inner scopes of the scene pass
  (native); `Renderer::gpu_timing()` and `gpu_timer()` replace `gpu_times()`. `world.rs`: `cull`
  takes the pass's writes, `draw` takes the frame's timing and returns the chunks/bricks mark.
- `cav-gpu`: `GpuOptions` (`CAV_GPU_TIMING`, `CAV_GPU_STATS`), `Gpu::with_options`,
  `Gpu::wait_idle` (the one blocking poll, counted), `blocking_polls()`, `timestamp_quantum_ms`
  (page: 0.1 ms). `cav-app` web platform asks the page's device for `timestamp-query`.
- Counters `gpu.blocking_polls`, `gpu.scopes_dropped` catalogued (`docs/profile/spans.md`,
  `COUNTER_RULES`); `pr_p4`'s counter count 30 to 32.
- `cav bench flythrough` reads its five GPU columns from the ring (two to three frames late).
- Docs: `docs/ARCHITECTURE.md` (crate row and a "where things live" row), new recipe
  `docs/extending/a-gpu-scope.md` (linked from the README table), `plan/IDEAS.md` (two ideas).

## Results (CPU)
- `cargo nextest run -p cav-gpu -p cav-render -p cav-prof -p cav -E 'not test(gpu_) and not test(slow_)'`:
  all pass (including 8 new `gpu_time::tests`, `pr_p4_catalogue…` at 32 counters); `-p xtask` 45/45
  (the recipes check and the web-seams check included). `cargo clippy` clean for these crates;
  `cargo check --target wasm32-unknown-unknown` clean for `cav-gpu`, `cav-render`, `cav-app`.
- Not run: `cargo xtask quick` as a whole. Here `cargo clippy --workspace` fails in `winit` ("platform
  not supported": its Linux backend features are not enabled) and pyright reports four errors in
  `python/tests/test_figures.py` (numpy stubs): both are in code this task did not touch (pre-existing).
- Speed: **no speed claim is made** (nothing could be timed here). The design's claim, no stall, is
  structural: PR-G1 counts blocking waits exactly.

## For the coordinator: run on the owner's PC (`cargo xtask gpu` runs all `gpu_` tests)
New, in `crates/cav/tests/gpu_time.rs` (all need an adapter with `TIMESTAMP_QUERY`, which the GTX 1660
SUPER has):
1. `gpu_timing_makes_no_blocking_poll_a_frame` (PR-G1, with the blocking control and the counter).
2. `gpu_scopes_sum_to_the_frame` (PR-G2; prints the median share, the frame p50 and the alignment).
3. `gpu_counters_equal_across_runs_and_the_rings_own_count` (PR-G3).
4. `gpu_pipeline_statistics_are_opt_in_and_count_the_scene_pass` (prints a line and does not check
   the statistics if the adapter lacks `PIPELINE_STATISTICS_QUERY`).
Existing GPU tests touched indirectly (renderer draw path, `WorldGpu::cull`/`draw` signatures): run the
whole tier, in particular `gpu_world_culling_matches_the_cpu` (`cav-render/tests/gpu_world.rs`, call
updated), `gpu_no_holes_while_flying_*`, `gpu_one_buffer`, `gpu_off_frame`, and `gpu_pr_p1/p5/p6a_and_p7`
(`prof_tests.rs`, the counter set grew by `gpu.blocking_polls`).
Please also: (a) `CAV_GPU_TIMING=1 cav bench flythrough town` once and read the `gpu_*` columns against
the old numbers (E7: bricks about 0.8 to 1.0 ms p50), and with and without `CAV_GPU_TIMING` compare the
CPU p50 (the research's "fails only above 3 %" rule needs TASK-S25-40's `compare`; until then report the
two medians); (b) report anything the three PR-G prints show that looks wrong (a pass share outside
0.85 to 1.02 is a finding, not a number to adjust).

## Known gaps and choices worth a second look
- Trace GPU lanes and the `bound:` summary line are left to TASK-S25-37 (the data is
  `Renderer::gpu_timing()`); the page's pass scopes are untested (no browser here).
- PR-G3's independent count covers passes and dispatches only (see §7.46 and `plan/IDEAS.md`).
- The bench's own once-a-frame `device.poll(wait)` is the harness measuring wall time, deliberately not
  routed through `Gpu::wait_idle`, so `gpu.blocking_polls` is the engine's own waits.
- The alignment's `done` instant is when a poll saw the work finished, so `slack_ms` is an upper bound;
  the lower-envelope absorbs it, and it is stated as such in the doc comments.

## Review fixes (PR 377)
See `docs/slices/S25.md` §7.46 ("Review of 377"). Mutants used, each failing its new CPU test:
the `derive` filter for unwritten scopes removed; a missing work-done instant read as 0 ms; `Results::push`
keeping only the newest. GPU tests to run beyond the list above: all of `gpu_time.rs` again, in
particular `gpu_counters_equal_across_runs_and_the_rings_own_count` (never run, was unable to pass
before the fix) and `gpu_timing_makes_no_blocking_poll_a_frame` (now asserts exactly 30).
