# Optimisation Wave 5 — Profile-First 100% Lossless CPU & Allocation Push

Base commit: `5341d183` (`origin/main`)  
Branch: `opt/wave5-profile-driven-120fps`  

Every optimisation in Wave 5 is **100% lossless** (bit-identical rendering, mesh geometry, AO bytes, shadow occupancy, cut partitions, and `1e-12` physics).

## Summary of Lossless Optimisations

1. **Monotonic `WorldFrame::revision` + `O(1)` Steady-Frame Fingerprint & Eviction Bypass (`cav-sim`, `cav-engine`, `cav-render`):**
   - Added `WorldFrame::revision: u64` (`0` for unversioned test fixtures, monotonic nonzero maintained by `cav_engine::world::Streaming` whenever `chunks`, `bricks`, `surfaces`, `empty`, `colours`, `glow`, `colour_rules`, or `world` change — not on `waiting`/`pending` updates).
   - `AutoLightVolume::update_from_chunks`, `AutoFloodVolume` (`prepare_auto_light`), `SunShadowWindows::sync_world_frame`, `WorldGpu::prepare_handover_with_hiz` (`SealCacheKey`, `empty_fp`, eviction sweeps), `WorldGpu::prepare_list_with_hiz` (`idle` fingerprint), and `WorldGpu::upload_frame_buffers` (`palette`, `glow_palette`, `colour_rules` hashes) all fast-path in `O(1)` when `frame.revision != 0` matches the cached `(world, revision)`.
   - Unversioned `WorldFrame` literals (`revision == 0`) continue using exact structural fingerprinting.
   - `AutoLightVolume::update_from_chunks` also avoids running `diff_chunk_keys` unless `diff_occupancy_voxel_boxes` reported non-empty changed boxes.

2. **Zero-Allocation `WorldGpu` Frame Prep & `Handover` Iteration (`cav-sim`, `cav-render`):**
   - Added `Handover::drawn_into(&mut Vec<NodeKey>)` and `Handover::drawn_iter()` in `cav-sim::world::handover`.
   - `WorldGpu::prepare_handover_with_hiz` uses `step_checking_change` + `drawn_into` + `drawn_iter`, reuses `PrepareScratch::drawn_tmp` (swapped with `self.drawn`), eliminates the per-cache-miss `drawn_coarse_vec` allocation, skips redundant top/bottom eviction passes on steady frames, and skips `build_has_finer_set` when `self.surfaces` is empty.
   - `WorldGpu::prepare_list_with_hiz` reuses `self.scratch` (`PrepareScratch`) across frames instead of allocating ~10 temporary `Vec`/`HashSet` collections per frame, skips `build_has_finer_set` when `self.surfaces` is empty, and skips `unready_items` collection when `self.dump_frame` is false.

3. **Zero-Allocation Visual Sway Material Sync & Audio Overlay Guard (`cav-render`):**
   - Added `WorldGpu::sync_visual_sway_from_materials` and `set_wind_state`: `Renderer::draw_with_world_route_depth` hashes `MaterialSpec::sway` in-place (0 allocations) instead of allocating `sway_rules` + `canonical_sway_rules` `Vec`s every frame.
   - `Renderer::draw_with_world_route_depth` skips locking and cloning `audio_overlay` when both `overlay.audio_rays` and `overlay.audio_probes` are false.

4. **Engine `Lods::refresh` & `CutHandover` Stamp Cache (`cav-engine`):**
   - `Lods::refresh` caches `(LodView, WorldOverlay)` + `ReadView` `Arc` pointer per pane so camera orbits/pans/zooms do not discard and rebuild `LodFrame`s or wipe attached cut handovers.
   - `PaneCuts::cut_stamp` + `Lods::set_cuts_stamped` skip cloning `CutTree`, `wanted`, `needed`, and `initial` (`CutHandover`) on camera drags when the active cut and handover partition have not changed.
   - `Streaming::refresh_with_rev` reuses `asked_scratch` instead of allocating a fresh `Vec<u64>` every refresh.

5. **Bit-Parallel AO Mesher Upgrade (`cav-render`):**
   - `ao_mesh::greedy_mesh_chunk_ao_with_sway_into` lazily transposes `occ` into `occ_x` once per chunk via `transpose32` when `±x` (`axis == 0`) faces are exposed, replacing per-slice `34×34` bit-extraction loops with an `O(1)` slice borrow.
   - Packs `(material + 1, ao_byte, sway_byte)` into `u32` and tracks `zero_ao_rows` on uniform rigid chunks for single-instruction `trailing_ones` + bitmask greedy merging.

6. **Steady-Frame UI Allocation Cuts (`cav-app`):**
   - `Shell::ui_inner` compares `(spec.name, unsaved)` against `title_said` without allocating `format!("Cavendish · ...")` every frame.
   - `panels::footer` borrows the latest log entry (`&str`) instead of cloning `LogEntry`, and only calls `shell.history_words()` when an edit toast is actually displayed.

## Paired CPU Release Measurements (`--release`)

Measured via `cargo test --release -p cav-render --lib -- --ignored opt_wave5_bench ao_cost --nocapture` (2,000 iterations per microbenchmark on 512 resident chunks derived from `town`; `baseline` exercises the exact pre-Wave-5 unversioned `revision == 0` / allocating path, `after` exercises Wave 5):

| Benchmark (Release CPU) | Baseline (`5341d183` / `rev = 0` path) | Wave 5 (`opt/wave5-profile-driven-120fps`) | Speedup / Reduction |
| --- | ---: | ---: | --- |
| `SunShadowWindows::sync_world_frame` (512 chunks, steady/small pan) | 7,077 ns / call | 265 ns / call | **26.7×** (`-96.3%`) |
| Steady-frame fingerprints (`occupancy_fingerprint` + `glow_fingerprint` + `frame_seal_fingerprint`, 512 chunks) | 8,400 ns / frame | `O(1)` (`~1 ns`) | **Eliminated** |
| Visual sway sync with active `oak_foliage` material (`sway_rules` + `canonical_sway_rules` vs `sync_visual_sway_from_materials`) | 146 ns / frame (2 `Vec` allocs) | 38 ns / frame (**0 allocs**) | **3.9×** (`0` heap allocs) |
| `ao_cost_on_the_town` (128 town chunks, 1,809 AO quads) | 0.020 ms / chunk | 0.021 ms / chunk | Within measurement jitter (`1.77×` quads) |

## Verification Status

- New quick unit tests added (+6, `xtask/floors.txt` updated off `origin/main` `64d0de51`: `quick 2416 -> 2422`, `gpu 252`, `slow 97`, `oracle 72`):
  - `cav-sim::world::handover::tests::drawn_into_and_drawn_iter_match_drawn`
  - `cav-engine::world::tests::streaming_bumps_frame_revision_on_content_changes_only`
  - `cav-engine::engine::tests::lods_refresh_and_cut_stamp_cache_preserve_payload_across_camera_orbits`
  - `cav-render::sun_shadow::tests::sync_world_frame_revision_fast_path_matches_full_fingerprint`
  - `cav-render::world::ao_mesh::tests::ao_fast_axis_x_transpose_and_zero_ao_merge_match_cell_by_cell`
  - `cav-render::world::tests::sync_visual_sway_from_materials_matches_set_visual_sway_and_tracks_changes`
- **Dedicated GTX 1660 SUPER GPU regression verification (`--test-threads=1`, `15/15 passed`):**
  - `gpu_ao`: **2/2 passed** (`5.25 s`)
  - `gpu_light_ladder`: **5/5 passed** (`8.65 s`)
  - `gpu_relight`: **2/2 passed** (`11.27 s`)
  - `gpu_sun_shadows`: **3/3 passed** (`6.78 s`)
  - `gpu_sway_nopop`: **3/3 passed** (`40.11 s`)
