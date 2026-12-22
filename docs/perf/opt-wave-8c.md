# Optimisation Wave 8C — 60 FPS UI, Benchmark Layout & Render Allocation Wins

All changes in Wave 8C are **100% lossless** (zero quality, resolution, feature, or numerical compromises) and backed by paired `--release` CPU benchmarks recorded on `opt/wave8c-ui-60fps-and-render-wins`.

## Summary of Changes

1. **Item 1 — Zero-Clone `Shell::ui` & Revision-Keyed Caches (`cav-engine`, `cav-sim`, `cav-app`)**:
   - Stored `spec: Arc<SceneSpec>` and `baseline: Arc<SceneSpec>` inside [`Engine`](../../crates/cav-engine/src/engine.rs) with `spec_arc()`, `baseline_arc()`, and `baseline_rev()`, eliminating whole-scene deep clones across steady frames.
   - Added [`cav_sim::paths::entry_from_value`](../../crates/cav-sim/src/paths.rs) and `leaves_from_value` (shared by `entry` and `leaves` with zero duplicated logic).
   - Added revision-keyed lazy caches on [`Shell`](../../crates/cav-app/src/shell.rs) for `spec_value()` (`spec_rev`), `baseline_value()` (`baseline_rev`), `cached_leaves()` (`spec_rev`), and `problem_counts()` (`(log.total(), log.len())`).
   - Replaced per-frame `spec.clone()` calls in `outliner.rs`, `inspector.rs`, and `editors.rs` with `spec_arc()` and `reading_arc()`, avoided `SceneSpec` JSON serialisation in `inspector::header` via direct `header_display_name(&spec, target)`, deduplicated parent path checks in `editors::gate`, skipped O(N²) `row_texts` scans when `!renaming` in `outliner::item`, and short-circuited empty undo/redo formatting in `dialogs::history_words`.

2. **Item 2 — `Profiler & Benchmark` Window Layout Polish (`cav-app`)**:
   - Reordered `profiler_bench::draw_window` so `draw_benchmark_controls` (Run Active Scene, Run Complex Suite, Stop, scene pickers) and `draw_export_bar` (Copy JSON, Download JSON) appear near the top right below the live FPS header and sparkline, above `draw_subsystems`.
   - Compacted the GPU pass readout in `draw_subsystems` to the top 4 passes sorted descending plus a collapsible `"All GPU passes (N)"` 4-column grid.

3. **Item 3 — Zero-Clone `AutoLightVolume` Streaming & Fused Encoder (`cav-sim`, `cav-engine`, `cav-render`)**:
   - Converted `WorldFrame::chunks` and `WorldFrame::bricks` in [`clipmap.rs`](../../crates/cav-sim/src/world/clipmap.rs) to `Arc<BTreeMap<...>>` with `chunks_mut()` / `bricks_mut()` (`Arc::make_mut` copy-on-write on mutation).
   - Updated [`AutoLightVolume`](../../crates/cav-render/src/world.rs), `AutoLightLaunch`, and `AutoFloodVolume` to snapshot occupancy maps via O(1) `Arc::clone` instead of deep-cloning the full maps on streaming arrival.
   - Added `WorldGpu::prepare_auto_light_for_encoder`, `encode_auto_light`, and `finish_auto_light_submit` so interactive `begin_fade`, `step_fade`, and clipmap `update` compute/copy passes encode directly into the main frame `CommandEncoder` in [`renderer.rs`](../../crates/cav-render/src/renderer.rs) before world culling and scene rendering, eliminating separate `queue.submit` calls on streaming frames.

4. **Item 4 — Indirect Skip for Redundant End-of-Frame Hi-Z & `PrepareScratch` Reuse (`cav-render`)**:
   - Expanded `Persistent::dispatch_indirect` in `world.rs` to write 16 per-mip indirect workgroup counts inside `world_cull.wgsl` (`cs_scan_draws_phase2`). When Phase-1 Hi-Z ran and neither `fluid_slice` nor opaque `lines` wrote depth in Phase 2, `gpu.hiz` dispatches via `dispatch_workgroups_indirect` so frames with zero Phase-2 rescued clusters (`total_c == 0`) execute zero resolve/downsample workgroups while keeping `target.resolved_depth` and `hiz_history` valid and identical.
   - Moved remaining temporary `Vec` / `HashSet` / `HashMap` buffers (`coarse_mesh_buf`, `coarse_sway_buf`, `near_ptr`, `taken`, `stale_sent`, `refused_notes`, `batch_occluders`, `drawn_set`, `drawn_l0_seal`, `drawn_coarse_seal`, `has_finer_set`, `to_seal`, `surface_masks`) into `PrepareScratch` and guarded `todo` culling setup when `todo.is_empty()`.

## Paired `--release` CPU Benchmarks

Measured natively in `--release` before Wave 8C edits (`e058037d`) and after Wave 8C edits under identical harness settings (`[1440, 900]`, `NoSurface`, 5 warm-up frames + 200 measured frames, `hold_workers(true)`, `set_background_streaming(false)`):

### 1. Headless `Shell::ui` Mean Frame Time (`opt_wave8c_bench_shell_ui`)

| Scene | Selection | BEFORE Mean (ms) | AFTER Mean (ms) | Speedup | Reduction |
|---|---|---:|---:|---:|---:|
| `sway-garden` | `None` | 13.3072 | **0.8535** | **15.6×** | -93.6% |
| `sway-garden` | `Body(1)` | 897.4634 | **9.5761** | **93.7×** | -98.9% |
| `aegean-village` | `None` | 90.3620 | **54.4809** | **1.66×** | -39.7% |
| `aegean-village` | `Body(1)` | 2562.5184 | **63.9771** | **40.1×** | -97.5% |
| `alpine-valley` | `None` | 136.7545 | **65.0208** | **2.10×** | -52.5% |
| `alpine-valley` | `Body(1)` | 5933.3450 | **74.8518** | **79.3×** | -98.7% |

### 2. `ShadowOccupancy` Streaming Snapshot Cost (`opt_wave8c_bench_shadow_occupancy_snapshot`, 500 iterations)

| Scene | Resident Maps | BEFORE Mean (µs) | AFTER Mean (µs) | Speedup | Reduction |
|---|---|---:|---:|---:|---:|
| `alpine-valley` | 234 chunks, 209 bricks | 12.077 | **0.065** | **185.8×** | -99.5% |
| `aegean-village` | 224 chunks, 179 bricks | 8.351 | **0.058** | **144.0×** | -99.3% |

*(Note: In `opt_wave8c_bench_shell_ui`, `set_background_streaming(false)` forces synchronous world chunk/cut builds inside `Engine::poll()` on `aegean-village` and `alpine-valley`, accounting for the remaining ~54–65 ms/frame in that headless harness; in interactive runtime `background_streaming` is `true`, leaving pure `Shell::ui` panel cost at ~0.85 ms as measured on settled `sway-garden`. In `opt_wave8c_bench_shadow_occupancy_snapshot`, the microbenchmark measures read-only snapshot overhead; during active streaming, the first mutation after a snapshot performs one CoW `BTreeMap` clone inside `Streaming` while subsequent batch mutations and static/launch snapshots remain O(1).)*
