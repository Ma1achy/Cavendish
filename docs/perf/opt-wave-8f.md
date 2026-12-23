# Optimisation Wave 8F — 60 FPS Complex-Scene Streaming Engine & Smooth GPU Light-Volume Budget

All changes in Wave 8F are **100% lossless** (preserving exact handover/cut semantics, occupancy/light parity, shadow accuracy, and simulation state) and backed by paired `--release` CPU benchmarks recorded off `origin/main` (`49c172dc`) on branch `opt/wave8f-60fps-streaming-and-light`.

## Summary of Changes

1. **Eliminate `engine_step` `O(resident_chunks)` Growth (`cav-sim`, `cav-engine`)**:
   - **Skip redundant `refresh_world_cuts()` on `cut_dirty` (`crates/cav-engine/src/engine.rs`)**: Extracted `Engine::sync_lods_cuts()` so `Engine::poll()` and `Engine::settle_world()` only sync updated `cut_list` / `cut_handover` stamps into `self.lods` (`set_cuts_stamped`) when `cut_dirty` originated from `Streaming::step()`, reserving full `refresh_world_cuts()` (`Streaming::refresh_with_rev`) for camera, scene spec, or LOD view changes.
   - **Coalesce & cache `sync_cut_wants` (`crates/cav-engine/src/world.rs`, `crates/cav-engine/src/world/cuts.rs`, `crates/cav-sim/src/world/handover.rs`)**:
     - Removed duplicate per-step `sync_cut_wants` work in `Streaming::step_inner` (`cut_bricks` / `hand_out` coalesced via `needs_sync_cut_wants`).
     - Added `PaneCuts::step_handover_with_state` accepting `cpu_rev = self.frame.revision` so settled or CPU/GPU-unchanged handovers skip re-walking `Handover::step_checking_change` (`2.50 ms -> ~0 us` on steady frames).
     - Added persistent `SyncScratch` + `PaneAncestorCache` (reusing `HashMap` / `HashSet` / `Vec` capacities, sorting `wanted` in a reusable `Vec`, reading `Handover::drawn_set()` directly in `O(1)` for `next_back()`, and caching `cut_set` / ancestor / coarsening / GPU-bridge sets across frames).
     - Switched internal per-step scratch sets inside `Handover::step_checking_change` and `Coverage::defects` from `BTreeSet` to `HashSet` (keeping `Handover::drawn` and `parents` deterministic `BTreeSet`s).
   - **`O(1)` incremental `resident_world_bytes_estimate()` (`crates/cav-engine/src/world.rs`)**: Maintained incremental byte counters (`gpu_surf_bytes`, `gpu_chunk_bytes`, `gpu_fallback_brick_bytes`) across insert, replace, retain, and reset transitions, verified against `resident_world_bytes_estimate_slow()`.

2. **Eliminate `render_prep` `O(frame.empty)` & Redundant Fingerprint Scans (`cav-sim`, `cav-render`)**:
   - **Incremental `EmptyL0Journal` (`crates/cav-sim/src/world/clipmap.rs`, `crates/cav-engine/src/world.rs`, `crates/cav-render/src/world.rs`)**: Appends new `L0` empty keys on `forget_empty` (with fallback sync if external tests mutate `frame.empty` manually), letting `AutoLightCpu::sync_known_empty_l0` skip scanning 20,000+ `frame.empty` entries on every streaming arrival while preserving exact Wave 8E carve-to-empty / place-back semantics.
   - **Shared `GpuReady` reporting & fast occupancy diff (`crates/cav-sim/src/world/lod_view.rs`, `crates/cav-render/src/world.rs`)**:
     - Added `GpuReady::report_shared` with `Arc<BTreeSet<Entry>>` + `Arc::ptr_eq` fast path and removed `frame.empty` hashing from `ReadyReportKey` (`PaneCuts::step_handover_with_empty` treats `frame.empty` directly on the engine side).
     - Merged `diff_occupancy_voxel_boxes` and `diff_chunk_keys` into a single lockstep scan `diff_occupancy_voxel_boxes_with_keys`, added a `last_occ_ptrs` fast path in `AutoLightCpu::check_frame_changes`, and probed `candidate_l0` directly when `candidate_l0.len() * 8 < frame.chunks.len()`.

3. **Smooth 60 FPS GPU Light-Volume Budget, Pipeline Caching & Direct `ShadowWindows` Fill (`cav-render`)**:
   - **Cross-scene `LightVolumePipelines` cache (`crates/cav-render/src/light_volume.rs`, `crates/cav-render/src/world.rs`)**: Extracted `Arc<LightVolumePipelines>` and stored `light_volume_pipelines: Option<Arc<LightVolumePipelines>>` on `WorldGpu` across `reset_for_world` (`LightVolume::new_with_pipelines`), avoiding WebGPU/Dawn pipeline recompilation across scene loads.
   - **Direct `BlockGrid` fill for `ShadowWindows` (`crates/cav-render/src/light_shadow.rs`, `crates/cav-render/src/light_volume.rs`, `crates/cav-render/src/world.rs`)**: Added `DirectVoxelSource` (`ShadowWindows::set_direct_source`, `LightVolume::set_shadows_direct`) wired to `fill_shadow_block_grid_from_maps`, eliminating `Vec<[i64; 3]>` allocations during initial shadow window fills and camera scrolls.
   - **Smooth 60 FPS interactive `AutoLightVolume` budget (`crates/cav-render/src/world.rs`)**: Kept `complete == true` offline/test fills at `2_048` cells with lifted caps, and bounded interactive incremental (`defer_encoder && !complete`) frames to `INTERACTIVE_LIGHT_CELLS_BUDGET = 512`, `ray_cap = Some(24_000)`, `ceiling = 1_200_000`, `time_cap = Some(4.0)` (`ramp = false`), preserving bit-identical converged light volumes without `[CrGpuMain]` stalls.

## Paired `--release` CPU Benchmarks

Measured natively in `--release` on `alpine-valley`:

### 1. Streaming Engine Benchmarks (`opt_wave8f_bench_streaming_engine`, `chunks=1067, bricks=1803, surfaces=0`)

| Benchmark | BEFORE (`49c172dc`) | AFTER (Wave 8F) | Speedup | Reduction |
|---|---:|---:|---:|---:|
| `sync_cut_wants` (mean/call) | 4,209.72 µs | **309.89 µs** | **13.6×** | -92.6% |
| `Engine::poll` (`cut_dirty = true`) | 14,273.91 µs | **47.58 µs** | **300.0×** | -99.67% |
| `resident_world_bytes_estimate` | 10,065.4 ns | **0.0 ns** | **∞ (`O(1)`)** | -100.0% |

### 2. Render Prep & Shadow Window Benchmarks (`opt_wave8f_bench_render_prep_and_shadow`, `empty=20000, chunks=139, bricks=32`)

| Benchmark | BEFORE (`49c172dc`) | AFTER (Wave 8F) | Speedup | Reduction |
|---|---:|---:|---:|---:|
| `known_empty_l0` arrival update | 427.47 µs | **44.91 µs** | **9.52×** | -89.5% |
| `ShadowWindows` initial fill + scroll | 115.13 ms | **34.51 ms** | **3.34×** | -70.0% |
