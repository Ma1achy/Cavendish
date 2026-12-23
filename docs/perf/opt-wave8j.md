# Optimisation Wave 8J — Incremental Toroidal Scroll Patching, Spatial Stamp Indexing, Zero-Churn `RigGpu`, Gated `WorldGpu` Handover, & Coalesced `engine_step` Cut Refreshes

All Wave 8J optimisations are **100% lossless** (bit-identical `BlockGrid` fine & macro occupancy words, identical `LightVolume` and `SunShadow` GPU `occ` buffer contents, identical rig bone descriptors/LOD thresholds/poses, identical handover decisions & rendered meshes, and identical world cut partitions & resident budgets).

## Summary of Changes

### Tier 1 — Eliminate X/Y Toroidal Scroll `2–6 MiB` Upload & Scan Pathology

1. **Incremental `sync_macro`, GPU `occ[k]` Delta-Patching, & Spatial Occupancy Lookup ([shadow.rs](../../crates/cav-sim/src/world/light/shadow.rs), [light_shadow.rs](../../crates/cav-render/src/light_shadow.rs), [light_volume.rs](../../crates/cav-render/src/light_volume.rs), [world.rs](../../crates/cav-render/src/world.rs))**:
   - **`BlockGrid` lane-granular macro dirtiness (`shadow.rs`)**: Replaced the coarse all-Z fallback flag (`macro_recompute_z`) with a `[[u8; 64]; 64]` bitmask (`macro_recompute_wx`, 1 bit per `wx in 0..8` inside each `(mz, my)` macro row) plus `dirty_macro_z: u64`. Clearing/filling voxels or X/Y toroidal scrolls now recomputes only the `4×4×4` fine cells whose words actually changed instead of scanning all `524,288` fine words (`2 MiB`).
   - **`ShadowWindows` touched-box tracking & `LightVolume` `OCC_PATCH_WGSL` delta-patch pass (`light_shadow.rs`, `light_volume.rs`)**: Added `grid_mut_dirty_box()` + `touched_boxes()` on `ShadowWindows` and a `2`-storage-buffer core-WebGPU compute shader (`OCC_PATCH_WGSL`, `MAX_OCC_PATCH_PAIRS = 65_536`) in `LightVolume`. On incremental X/Y toroidal scrolls or localized edits, `LightVolume::fill` compares only words touched by `touched_boxes(k)` against `occ_uploaded` and dispatches sparse `(word_idx, word_val)` pairs instead of re-uploading `2 MiB` per scrolled level.
   - **Cached `ShadowSpatialIndex` (`world.rs`)**: Added `ShadowSpatialIndex` (`OnceLock`-cached `(x, y)` chunk & brick buckets + `has_finer` lookup) on `ShadowOccupancy` and `fill_shadow_block_grid_from_occupancy` for `AutoLightVolume` and `ShadowWindows`, avoiding linear/1D range scans and per-voxel `BTreeMap` `has_finer_resident` lookups during 1-block scroll strips.

2. **Incremental `SunShadowWindows` Spatial Stamp Index, Macro Lanes, & Streaming Bounds ([sun_shadow.rs](../../crates/cav-render/src/sun_shadow.rs))**:
   - **`StampLookup` `(x, y)` spatial column buckets**: `StampLookup::build` now indexes chunk keys and brick keys per `(x, y)` column, so `stamp_boxes` on thin X/Y scroll strips visits only chunks/bricks intersecting each stamped `Box3`.
   - **Lane-granular `dirty_macro_wx` (`[[u8; 1024]; SUN_SHADOW_LEVELS]`)**: `rebuild_dirty_macro_slabs` recomputes only the dirty `(mz, my, wx)` macro lanes touched by `entering_boxes` or `clear_box` instead of scanning all `524,288` fine words on every 1-block X shift.
   - **Incremental `occ_changed` streaming bounds**: When `occ_changed && !reset` in `sync_world_frame`, modified chunks/bricks are clipped into `entering_boxes[k]` and `dirty_macro_wx[k]`, routing removed/replaced items and finer arrivals under any `prev_bricks` ancestor (`1..=max_prev_brick_lvl`, including level `5+`) through `clear_box` + `stamp_boxes` while keeping `pure_entering_only[k] = true`, preserving the sparse `delta_patch` upload path without ghost solid bits.

### Tier 2 — Eliminate `render_prep` CPU Churn

3. **`RigGpu` Zero-Churn Fast Path ([rig.rs](../../crates/cav-render/src/rig.rs))**:
   - Switched `rig.rs` hash maps to `FastHashMap`.
   - Cached `rig_min_pitch` inside `CachedBodyPoseKey` with exact structural `==` checks (`c.materials == scene.materials`, `self.rig != body.rig`) so neither in-place mutations nor allocator ABA can serve stale data.
   - Added bounded `rig_palette_cache` keyed by `(rig_slot, materials_hash)` sharing `(palette, sway_palette, bone_key_base)` across streaming `ensure_bone_mesh_budgeted` calls.
   - Replaced full-buffer `rig_quad_refs` rebuild/upload per bone completion with `build_quad_refs_dirty_range`, rebuilding and uploading only `[prefix_quads..]` at `prefix_quads * 8` bytes.

4. **Gate `WorldGpu::prepare_handover_with_hiz` ([world.rs](../../crates/cav-render/src/world.rs))**:
   - Switched `WorldGpu::fingerprint` from `DefaultHasher` to `KeyHasher`.
   - Gated the `near` / `to_mesh` + `fingerprint` + L0 upload pass (when `todo` is empty, still draining any in-flight coarse bricks), the `far_keys` rebuild + sort + upload pass, and `handover.step_checking_change` behind exact input stamp keys (`frame.world`, `frame.revision`, `handover_in.list_stamp`, `handover_in.handover_stamp`, `seal_cache_epoch`, `drawn_epoch`, `stream_id`, `complete`).

### Tier 3 — Coalesce & Bound `engine_step` Cut Refreshes

5. **Coalesced `step_cut_errors_bg` & In-Place `sync_lods_cuts` ([cuts.rs](../../crates/cav-engine/src/world/cuts.rs), [lod.rs](../../crates/cav-engine/src/lod.rs), [world.rs](../../crates/cav-engine/src/world.rs), [engine.rs](../../crates/cav-engine/src/engine.rs))**:
   - Added `PaneCuts::refresh_known_until(deadline)` so background worker answer draining stops cleanly at `STEP_MILLISECONDS` (`3.0 ms`), coalescing `refresh_known` once after draining answers rather than per answer, with `pending_bg_cut_refresh` carryover if a deadline cut occurs.
   - Coalesced `sync_cut_wants` + `enforce_byte_budget` so one poll never runs redundant cut passes, and added `PaneCuts::handover_frame_into`, `PaneCuts::cut_tree_matches`, and `Lods::set_cuts_stamped_in_place` so `Engine::sync_lods_cuts` reuses allocations in place and `Engine::poll()` runs `sync_lods_cuts` at most once per poll even when both `cut_dirty` and `lods.stale` fire together.

## Verification & Parity Results

### New Quick CPU Tests Added (6 total, `xtask/floors.txt` `2612 -> 2618`)

1. `cav-sim::world::light::shadow::tests::incremental_sync_macro_matches_full_recompute_across_xy_scrolls_and_edits`
2. `cav-render::light_shadow::tests::occ_patch_shader_validates_in_core_web_and_shadow_windows_tracks_touched_boxes`
3. `cav-render::world::tests::shadow_spatial_index_matches_brute_force_grid_and_fingerprint_is_deterministic`
4. `cav-render::sun_shadow::tests::incremental_sun_shadow_scroll_macro_and_streaming_match_full_rebuild`
5. `cav-render::rig::tests::rig_fast_path_min_pitch_palette_cache_and_suffix_quad_refs_match_full_rebuild`
6. `cav-engine::world::tests::coalesced_cut_refresh_and_in_place_sync_lods_cuts_match_full_refresh`

### Hardware GTX 1660 SUPER GPU Verification (`86e450b1`)

- **`56 / 56` targeted hardware GPU tests passed** on NVIDIA GeForce GTX 1660 SUPER (`cargo nextest run -j 1` across `gpu_sun_shadows`, `gpu_instanced_rigs`, `gpu_light_shadow`, `gpu_relight`, `gpu_light`, `gpu_world`, and `cav-render --lib` `gpu_` tests) with `0` failures and `0` regressions.

### Live Chrome WebGPU 60 FPS Measurements (1280×720, 300 frames, GTX 1660 SUPER)

| Scene | Before (`236d6857`, Wave 8I) | After (`86e450b1`, + Wave 8J) | Gain |
|---|---|---|---|
| `sway-garden` | `85.1 FPS` (`100% ≥60`) | **`85.5 FPS`** (`p50 11.7`, `p95 13.4`, `max 14.6 ms`, **`100% ≥60`**) | `+0.4 FPS` (display-capped) |
| `lighting-plaza` | `85.2 FPS` (`100% ≥60`) | **`85.5 FPS`** (`p50 11.7`, `p95 13.5`, `max 15.4 ms`, **`100% ≥60`**) | `+0.3 FPS` (display-capped) |
| `aegean-village` | `71.9 FPS` (`83% ≥60`) | **`80.1 FPS`** (`p50 11.4`, `p95 22.0`, `max 43.2 ms`, **`88% ≥60`**) | **`+8.2 FPS` (`+11.4%`)**; `engine_step p95 7.80 -> 2.70 ms`, `render_prep 3.95 -> 1.47 ms` |
| `alpine-valley` | `66.7 FPS` (`75% ≥60`) | **`75.5 FPS`** (`p50 11.4`, `p95 27.5`, `max 51.4 ms`, **`85% ≥60`**) | **`+8.8 FPS` (`+13.2%`)**; `render_prep p95 8.40 -> 2.10 ms` (**4× faster**), `render_submit p95 9.80 -> 1.30 ms` (**7.5× faster**) |
| `tree-arboretum` | `52.8 FPS` | **`55.7 FPS`** (`p50 17.8`, `p95 23.3`, `max 44.5 ms`) | **`+2.9 FPS` (`+5.5%`)**; `engine_step p95 7.40 -> 4.90 ms` (remaining `render_prep` is static `Layer::Forest` world-voxel trees, retired next in the Unified Articulated Trees PR) |
