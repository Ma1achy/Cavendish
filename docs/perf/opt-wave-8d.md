# Optimisation Wave 8D — Instant Complex-Scene Web Loading, 60 FPS Vsync & Allocator Stability

All changes in Wave 8D are **100% lossless** (zero close-up resolution, silhouette, shadow, `LT-5`/`LT-12` mass invariant, or `1e-12` gravity compromises) and backed by paired `--release` CPU benchmarks recorded on `opt/wave8d-instant-web-load-and-vsync`.

## Summary of Changes

1. **Task 1 — Instant Complex-Scene Web World Loading (`cav-core`, `cav-sim`, `cav-engine`, `cav-app`)**:
   - **Early over-budget fast path, sparse `L4+` protection & `0.45 * subcell` sample inset (`cav-core`, `cav-sim`)**:
     - Added `exceeds_chunk_budget_children` and `BuildOutcome` in [`source.rs`](../../crates/cav-core/src/voxel/coarse/source.rs) before recursive `level >= 3` (`*budget < max_chunks`) chunk builds in `build_uncached`, avoiding voxelising up to `320` full-resolution `32³` L0 chunks before discovering an over-budget subtree and discarding it into `sample_pieces`.
     - Added target-independent `World::coarse_chunk_budget` in [`coarse.rs`](../../crates/cav-sim/src/world/coarse.rs): keeps `L1..L3` at `COARSE_CHUNK_BUDGET` (`320`, preserving 100% of `LT-5`/`LT-6`/`LT-12` exactness), uses a small exact budget (`16` chunks) on `L4+` when `base.is_none()` so sparse/thin features build accurately while dense terrain/forest bricks fast-path to `sample_pieces`, removes the redundant `2 * cell` query-box inflation in `CoarseWorld::sample`, and insets `CoarseWorld::probe` by `0.45 * subcell` so phantom edge overlaps do not trigger false mixed probes.
     - Updated [`live_cut.rs`](../../crates/cav-sim/src/world/live_cut.rs), [`source.rs`](../../crates/cav-sim/src/world/cut/source.rs), and [`wire.rs`](../../crates/cav-engine/src/world/wire.rs) via `BuildOutcome` so an over-budget `sample_pieces` miss on a non-empty subtree is never recorded as `empty: true` (preventing `CutTree` from pruning sparse/thin structures below it).
   - **Piggybacked Bricks on `KIND_CUT_ERROR_WITH_BRICK` & Deferral of Provisional Coarse Meshing (`cav-engine`)**:
     - Added `KIND_CUT_ERROR_WITH_BRICK` (`cut_error_with_brick_request` / `decode_cut_error_with_brick_answer`) in [`wire.rs`](../../crates/cav-engine/src/world/wire.rs) and wired [`maker_web.rs`](../../crates/cav-engine/src/world/maker_web.rs) + [`world.rs`](../../crates/cav-engine/src/world.rs) so `1 <= level < surface_min_level` cut evaluations piggyback their compact visual `Brick`, eliminating duplicate `KIND_MAKE_ONE` round-trips when those nodes remain in `cut.drawn`.
     - Deferred queueing `KIND_MAKE_ONE` for unknown provisional `level > 0` cut-pane nodes (`!cuts.is_known(w)`) under finite async Web Worker streaming (`!infinite && !maker::can_wait()`), while exempting `non_cut_wants` and `settle_step`, and bounded `step_cut_errors_bg` concurrency when `KIND_MAKE_ONE` chunks are waiting so near-camera `L0` chunks interleave promptly.
   - **Camera-Nearest Provisional Ordering & `Lane` Spatial Worker Affinity (`cav-engine`, `cav-app`)**:
     - Sorted `PaneCut::provisional_nodes` in [`cuts.rs`](../../crates/cav-engine/src/world/cuts.rs) by normalised distance to camera centre `(dist / brick_side, Reverse(level), key)` so foreground terrain/village nodes resolve ahead of distant boundary mountains.
     - Added `wire::request_affinity` (hashing `L0..L2` to their shared `L2` ancestor and `L3+` to `(level, key)`) and `Lane::send_kind_with_affinity` in [`lane.rs`](../../crates/cav-app/src/lane.rs) + [`platform/web.rs`](../../crates/cav-app/src/platform/web.rs), keeping per-worker `SharedCoarseMemo` warm across sibling jobs while falling back immediately to any idle worker when the preferred slot is busy.

2. **Task 2 — 60 FPS Web Vsync Repaint Fix (`cav-app`)**:
   - Replaced `ctx.request_repaint_after(Duration::from_millis(16))` when `streaming().pending() > 0 || surface.busy()` in [`shell.rs`](../../crates/cav-app/src/shell.rs) with `ctx.request_repaint()` so browsers and vsynced displays no longer miss the `16.67 ms` vsync and lock to ~42 FPS (`23.6–24.6 ms`).
   - Guarded the `30 ms` `SignalState::Stale || Standing::Stale` background poll so it runs only when idle (`!playing && !benchmarking && pending == 0 && !surface.busy()`).

3. **Task 3 — Windows 144-Byte TLS Flake Fix (`cav-prof-alloc`)**:
   - Warmed up thread-local CRT/`std` state (`std::thread::current()`, `snapshot()`, `format!`, initial `Vec`) on a dedicated thread before recording the `before` snapshot and deferred formatted assertions until after `after = snapshot()` in [`allocator_behaviour.rs`](../../crates/cav-prof-alloc/tests/allocator_behaviour.rs), preserving exact `assert_eq!(after.live_bytes, before.live_bytes)` byte-for-byte verification.

## Paired `--release` CPU Benchmarks (`opt_wave8d_bench_web_world_load`)

Measured natively in `--release` across a simulated 6-worker Web Worker pool (`wire::serve` with independent per-worker `WORKER_WORLDS` and `SharedCoarseMemo`s, hero cameras from `alpine-valley.ron` and `aegean-village.ron`) BEFORE vs AFTER Wave 8D:

### 1. Per-Level Single-Node `KIND_CUT_ERROR` Latency (Cold Worker, `--release`)

| Scene | Level | BEFORE (ms) | AFTER (ms) | Speedup |
|---|---:|---:|---:|---:|
| `alpine-valley` | `L5` | 1154.05 | **89.26** | **12.9×** |
| `alpine-valley` | `L4` | 1710.09 | **70.69** | **24.2×** |
| `alpine-valley` | `L3` | 543.58 | **73.10** | **7.4×** |
| `aegean-village` | `L5` | 504.63 | **35.14** | **14.4×** |
| `aegean-village` | `L4` | 361.57 | **15.49** | **23.3×** |
| `aegean-village` | `L3` | 111.72 | **326.68** | 0.34× (exact `<=320` L3 warm cache trade-off) |

*(Note: on `aegean-village`, the sampled `L3` node had `<= 320` mixed chunks so it built exact L0 children into `SharedCoarseMemo` (`326.68 ms`), warming subsequent `L2`/`L1` and `L0` streaming lookups while `L4`/`L5` sped up by `14–24×`.)*

### 2. End-to-End 6-Worker Web Streaming Settle (`--release`)

| Scene | Metric | BEFORE | AFTER | Speedup |
|---|---|---:|---:|---:|
| `alpine-valley` | First visible chunk/brick | 24,400.8 ms | **725.1 ms** | **33.7×** |
| `alpine-valley` | First 32 visible chunks/bricks | 51,753.7 ms | **2,736.6 ms** | **18.9×** |
| `alpine-valley` | `PaneCuts` settle (`provisional == 0`) | > 60,000 ms (timed out) | **46,378.4 ms** | settled |
| `aegean-village` | First visible chunk/brick | 20,099.0 ms | **1,145.7 ms** | **17.5×** |
| `aegean-village` | First 32 visible chunks/bricks | 27,617.6 ms | **1,663.3 ms** | **16.6×** |
| `aegean-village` | `PaneCuts` settle (`provisional == 0`) | 42,229.0 ms | **11,548.2 ms** | **3.7×** |
