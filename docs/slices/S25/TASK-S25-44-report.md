# TASK-S25-44: the optional live Tracy back-end

Owner ruling of 7 Dec 2026 applied: **free tools only**. Only Tracy is built; every mention of any
paid profiler was removed from code, docs, `plan/tasks.yaml` and `plan/PROGRESS.md`, and
`docs/research/profiler.md` §12.8 records that paid tools are ruled out. Full notes: `docs/slices/S25.md` §7.49.

## What was built
- `cav-prof` feature `tracy` (off by default; absent from the crate graph when off) and
  `cav_prof::live`: spans to zones, counters/gauges to plots, frame marks, thread names, GPU scopes
  to GPU zones (`gpu_frame`, nested by the pure `plan_gpu_zones`), allocations to the memory view
  (`live::Allocator`, used by `cav` and `cav-app`). Switch: `CAV_TRACY=1` or `live::set_enabled`.
  Client built `ondemand` and `only-localhost` (verified: listens on 127.0.0.1:8086). Viewer: Tracy 0.15.x.
- `cav-render`: `GpuScopeTime::start_ms` (scope start from the frame start) and `send_to_live_view`.
- Docs: `docs/extending/a-live-viewer.md` (new), `a-gpu-scope.md`, README index, ARCHITECTURE rows.

## Results (criteria written first; this Linux VM)
- PR-T1 passes: `tests/graph.rs`; control (feature on shows `tracy-client`) passes.
- PR-T2 passes: 89.6 to 92.8 ns a span with no viewer (stream off, feature on: 76 to 85 ns), bound 150 ns;
  300 spans = 0.61 % of 4.4 ms, bound 2 %. Control: planted 2 us spin gives 2.2 us and fails both.
- Zones, GPU nesting and `start_ms` tests, each with a control arm, pass.
- `slow_the_undo_history_is_bounded_by_bytes` passes. No scene-spec field was added.
- Clippy `--workspace --exclude cav-app --all-targets -D warnings` clean; `cav-app` type-checked with
  `tracy`, `tracy,prof-alloc` and default using a temporary local winit X11 feature (reverted).
- CPU tests of cav-prof, cav-render, cav, xtask: all pass except the `gpu_*` ones (no GPU here).

## Pre-existing on Linux (not changed)
`cav-app` does not compile (winit has no platform feature; same on `main`), so `cargo xtask quick`
stops at clippy there; pyright reports 4 numpy typing errors in `python/tests/test_figures.py`;
`slow_no_default_features_strips_symbols_*` fails for the winit reason; `deep_span_nesting_*` is flaky
under `cargo test` threads on `main` too (passes under nextest).

## Not done
- `cav profile run --tracy` and the panel toggle: those commands/panel (TASK-S25-37, -42) are not on
  `main`. When -37 merges, add `cav_prof::live::set_enabled(true)` for `--tracy`; `CAV_TRACY=1` works now.

## For the coordinator on the owner PC
1. `cargo xtask gpu` (the GPU timer changed only by an added field, `start_ms`; the gpu_time tests must stay green).
2. PR-T3 by hand: `cargo build --release -p cav --features tracy`; run
   `CAV_TRACY=1 target/release/cav bench flythrough --scene town --frames 600`; connect Tracy 0.15.x to
   127.0.0.1; confirm zones, plots, GPU timeline (zones nested in `gpu.scene`) and the memory view; screenshot welcome.
3. On the PC, `cargo test -p cav-prof --features tracy --test live_cost --release -- --nocapture` for the PC's span cost (bound 150 ns).
