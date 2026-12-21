# Optimisation Wave 6 — Multi-Core Browser Web Worker Pool & Zero-Freeze Scene Loading

Base commit: `ae57015b` (`origin/main`)  
Branch: `opt/wave6-browser-multicore-zero-freeze`

Every optimisation in Wave 6 is **100% lossless** (bit-identical voxel chunks, coarse bricks, dual surface meshes, emitter trees, flattened light scenes, cut selection partitions, and `1e-12` forward physics).

## Summary of Lossless Optimisations

1. **Multi-Core Browser Web Worker Pool & Binary World/Light Wire Codec (`cav-core`, `cav-sim`, `cav-engine`, `cav-render`, `cav-app`):**
   - Added lossless binary wire codecs for `SurfaceMesh` (`crates/cav-core/src/voxel/coarse/mesh.rs`), `EmitterTree` (`crates/cav-sim/src/world/emitters.rs`), and `FlatLight` (`crates/cav-sim/src/world/light/flat.rs`), plus `cav_engine::world::wire` (`crates/cav-engine/src/world/wire.rs`).
   - Worker-side caching is keyed by `WorldSpec::full_spec_hash()` (combining `WorldSpec::hash()` with `base` and full `materials` including `colour`, `glow`, `colour_rules`, `blend`, and `sway` while leaving disk region-cache keys untouched).
   - Each worker caches `MAX_WORKER_WORLDS = 1` `(Arc<World>, Arc<SharedCoarseMemo>)` capped at `WORKER_MEMO_MAX_BYTES = 24 MiB` alongside its thread-local `SURFACE_MESHER`. `WorldSpec` JSON is transferred once per world load (`KIND_SET_WORLD`); subsequent `(level, ChunkKey)` chunk/brick/surface jobs (`KIND_MAKE_ONE`) and initial emitter-tree builds (`KIND_LIGHT_TREE`) send only the `world_key` and compact job header.
   - Upgraded `cav_app::lane::Lane` (`crates/cav-app/src/lane.rs`) and `crates/cav-app/src/platform/web.rs` to manage a multi-worker Dedicated Web Worker pool of `N = navigator.hardwareConcurrency.clamp(2, 6)` workers sharing the compiled `WebAssembly.Module` with zero `SharedArrayBuffer` via `post_message_with_transfer` `ArrayBuffer` transfers (single copy from WASM linear memory into the transferred JS `ArrayBuffer` without structured-clone duplication).
   - Prioritized latency-sensitive `JobKind::Forward` jobs ahead of `JobKind::World`, reserved at least 1 ready worker slot for `Forward` when `ready_slots >= 2`, kept strict LRU parity between `Lane::slot.worlds` and `WORKER_WORLDS` gated on `has_world`, and guarded `cav_engine::world::Streaming` against re-queueing or repeating notes on `Made::Refused`.

2. **Zero-Freeze Frame-0 `AutoLightVolume` Initial Build (`cav-render`):**
   - Extracted a clean target seam (`crates/cav-render/src/world/auto_light_native.rs` and `auto_light_web.rs`) plus `cav_render::world::auto_light_wire` (`crates/cav-render/src/world.rs`).
   - Preserves the exact synchronous path whenever `complete == true` or `!self.background_auto_light` (offline renders, `draw_complete`, and deterministic GPU tests).
   - On native interactive frames (`!complete && self.background_auto_light`), dispatches builds to a single persistent lazily-started background worker thread (`OnceLock` + `Mutex` + `Condvar` 1-slot replaceable latest-job mailbox with an `Arc<AtomicBool>` cancel flag so rapid scene switches supersede old builds cleanly without spawning unbounded OS threads). On `wasm32`, dispatches to the Web Worker pool or falls back to a non-blocking `AwaitingEmissiveChunks` / resident-only incremental path when no worker pool is installed.
   - Captures launch-time `(occ, occ_print, glow_print, last_frame_rev)` so mid-flight chunk arrivals or glow edits before readiness reconcile immediately on completion, and rebuilds `sim_world` unconditionally on material glow/appearance changes.

3. **Eliminated Per-Frame `World::new` in Scene Properties Inspector (`cav-engine`, `cav-app`):**
   - Cached `world_cells: Option<f64>` once in `cav_engine::world::Streaming` during `world_reset` (and on appearance-key updates) and exposed `Streaming::world_cells()` (`crates/cav-engine/src/world.rs`).
   - Updated `panels::world_rows` (`crates/cav-app/src/panels.rs`) to consume the cached count instead of calling `World::new(world).cells(world)` every frame while the inspector is open.

4. **Bounded `PaneCuts::step` Frame Overruns & Multi-Pane Fairness (`cav-engine`):**
   - Reduced `TIMED_BATCH` from `4` to `1` in `crates/cav-engine/src/world/cuts.rs`, added per-pane deadline checks once `made > 0`, and added a round-robin `next_pane` cursor so multi-pane mosaics advance fairly across panes while keeping `COMPLETE_BATCH = 256` unchanged for offline `PaneCuts::complete`.

## Paired CPU Release Measurements (`--release`)

| Benchmark (`--release -- --ignored --nocapture`) | Before (`ae57015b` / sync baseline) | After (`opt/wave6`) | Speedup / Reduction |
| --- | ---: | ---: | --- |
| `opt_wave6_bench_auto_light_frame0` (`alpine-valley` frame-0 `prepare_auto_light` setup) | `454.30 ms` (sync UI stall) | `315.5 us` (non-blocking dispatch) | **1,440×** (`-99.93%` frame-0 stall) |
| `opt_wave6_bench_auto_light_frame0` (`aegean-village` frame-0 `prepare_auto_light` setup) | `298.80 ms` (sync UI stall) | `245.2 us` (non-blocking dispatch) | **1,219×** (`-99.92%` frame-0 stall) |
| `opt_wave6_bench_world_rows` (`alpine-valley`, 200 iters per call) | `32,970,950 ns/call` (`32.97 ms`) | `1,593 ns/call` (`1.59 us`) | **20,697.4×** |
| `opt_wave6_bench_wire_codec` (`alpine-valley`, 16 distinct `L0` chunks: fresh `World::new` + chunk vs cached worker + wire round-trip) | `97,910 us/chunk` (`97.91 ms`) | `8,384 us/chunk` (`8.38 ms`) | **11.7×** (`-91.4%` per chunk) |

## Verification Summary

- Added +6 quick unit tests and updated `xtask/floors.txt` (`quick 2439 -> 2445`, `gpu 255`, `slow 97`, `oracle 72` after merging `origin/main`):
  - `cav-engine::world::wire::tests::world_wire_codec_is_bit_identical_and_reuses_worker_cache`
  - `cav-engine::world::tests::refused_chunk_is_noted_once_and_never_requeued`
  - `cav-engine::world::cuts::tests::cuts_step_respects_tight_budget_without_batching_past_deadline`
  - `cav-render::world::tests::auto_light_interactive_frame0_is_nonblocking_and_discards_stale_world`
  - `cav-app::panels::tests::world_rows_uses_cached_cells_without_rebuilding_world`
  - `cav-app::lane::tests::multi_worker_lane_scales_slots_prioritizes_forward_and_caches_world_once`
- GTX 1660 SUPER hardware GPU verification (`--test-threads=1`, **23/23 passed**):
  - `cav-render` `gpu_auto_light`: **2/2 passed** (`gpu_auto_light_enables_shadows_and_full_extent_for_large_emitter_sets`, `gpu_auto_light_interactive_pending_and_occ_invalidation`, `33.20 s`)
  - `cav-render` `gpu_light`: **8/8 passed** (`18.70 s`)
  - `cav-render` `gpu_light_ladder`: **5/5 passed** (`6.89 s`)
  - `cav-render` `gpu_relight`: **2/2 passed** (`10.05 s`)
  - `cav-render` `gpu_sun_shadows`: **3/3 passed** (`4.98 s`)
  - `cav-render` `gpu_fluid_vis`: **3/3 passed** (`6.97 s`)
