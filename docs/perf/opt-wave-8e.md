# Optimisation Wave 8E — Web AutoLight Streaming Freeze Fix & Direct Shadow Window Fill

All changes in Wave 8E are **100% lossless** (zero `T10` incremental relighting parity, shadow, or `rel-fade` compromises) and backed by paired `--release` CPU benchmarks recorded on `fix/web-autolight-stream-freeze`.

## Summary of Changes

1. **Skip Redundant `World::new` + `emitter_tree.update_chunks` on Streaming Chunk Arrivals (`cav-render`)**:
   - Tracked `full_world_tree: bool` on [`AutoLightCpu`](../../crates/cav-render/src/world.rs) inside [`AutoLightVolume`](../../crates/cav-render/src/world.rs) (set to `!resident_only`, so `true` on Web `AutoLightJob::Remote` and Native `AutoLightJob::Native`, `false` only on resident-only fallback without Web Workers).
   - Fixed `has_interactive_chunk_edit` in `AutoLightCpu::update_occupancy`:
     - Pure streaming chunk arrivals (`!prev_snapshot.chunks.contains_key(&k) && frame.chunks.contains_key(&k)`) and camera-move streaming evictions (`prev_snapshot.chunks.contains_key(&k) && !frame.chunks.contains_key(&k) && !frame.empty.contains(&(0, k))`) are **not** interactive edits (`has_interactive_chunk_edit == false`).
     - Real interactive edits (`prev_snapshot.chunks.contains_key(&k)` replaced with a different `Arc<ChunkCells>`, resident chunk carved to `frame.empty`, or `world_spec` change) still set `has_interactive_chunk_edit = true` and trigger `emitter_tree.update_chunks`, `LightScene::new`, `update_scene_incremental`, and `RelightFade`.
   - Gated `emitter_tree.update_chunks` on `need_emitter_update = !self.full_world_tree || has_interactive_chunk_edit || spec_changed || self.emitter_tree.is_empty()` and filtered `emitter_dirty_chunks` to interactively edited chunks when `full_world_tree && !spec_changed && !emitter_tree.is_empty()`, eliminating synchronous main-thread `World::new` + 7-neighbour voxelisation on streaming chunk arrivals while keeping resident-only fallback (`full_world_tree == false`) intact.
   - Added `last_spec: Option<Box<WorldSpec>>` equality fast-path in `AutoLightCpu::spec_hash_if_changed` so unchanged `world_spec` frames skip `WorldSpec::full_spec_hash()` (`WorldSpec::hash()`'s per-arrival RON prefab parsing and JSON serialisation, saving `~5.6–8.1 ms` natively per arrival).

2. **Coalesced Direct `BlockGrid` Shadow Window Occupancy Updates (`cav-render`)**:
   - Added `coalesce_overlapping_boxes` and `update_shadow_windows_boxes_direct` in [`light_volume.rs`](../../crates/cav-render/src/light_volume.rs) plus `fill_shadow_block_grid_from_maps` in [`world.rs`](../../crates/cav-render/src/world.rs), wired via `LightVolume::invalidate_occupancy_with_block_filler`.
   - Coalesces overlapping multi-LOD `occ_voxel_boxes` per shadow level in `update_shadow_windows_boxes_direct` (leaving legacy `update_shadow_windows_boxes` uncoalesced) and writes `L0` leaves and coarse `L1..L6` brick cells directly via `BlockGrid::set` / `BlockGrid::set_box`. `fill_shadow_block_grid_from_maps` matches `collect_solid_voxels_from_maps` + `mark_voxel` bit-for-bit under `span <= 256` / `MAX_SHADOW_VOXELS` and is strictly more exact when `span > 256` or when large coarse bricks would otherwise truncate at `MAX_SHADOW_VOXELS` (`2,000,000`).

## Paired `--release` CPU Benchmarks (`opt_wave8e_bench_autolight_stream_arrival`)

Measured natively in `--release` on `alpine-valley` and `aegean-village`:

### 1. Streaming Chunk Arrival `AutoLight` Update Cost (Emitter-Adjacent Arrival, `sim_world == None`)

| Scene | BEFORE Mean (ms) | AFTER Mean (µs) | Speedup | Reduction |
|---|---:|---:|---:|---:|
| `alpine-valley` | 240.24 | **45.1** | **5,330.9×** | -99.98% |
| `aegean-village` | 223.42 | **45.0** | **4,969.0×** | -99.98% |

### 2. 64-Box `ShadowWindows` Occupancy Batch Update (`48` L0 chunks + `16` L1–L4 coarse bricks)

| Scene | Voxels Marked (BEFORE) | BEFORE (ms) | AFTER (ms) | Speedup | Reduction |
|---|---:|---:|---:|---:|---:|
| `alpine-valley` | 10,825,523 | 190.07 | **10.19** | **18.7×** | -94.6% |
| `aegean-village` | 11,997,110 | 215.89 | **9.54** | **22.6×** | -95.6% |
