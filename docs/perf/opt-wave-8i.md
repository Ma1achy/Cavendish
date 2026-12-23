# Optimisation Wave 8I — Eliminating Periodic `AutoLightVolume` GPU Stall Spikes for Locked ≥ 60 FPS

All throttling, queue-backpressure, cache, and macro-occupancy changes in Wave 8I are **100% lossless** (identical lighting accuracy, shadow fidelity, resolution, MSAA, and converged clipmap voxel bytes; scheduling changes *when* clipmap cells fill, never *what* final values they converge to), while §7 restores the configured `max_nodes` cut bound on `fast_partial_vis` to match `FlatLight` and the non-interleaved shader path.

## Summary of Changes

### Tier 1 — Eliminate GPU Queue Stalls (Time-Slicing & Backpressure)

1. **Separate `air_cells` vs `solid_cells` in `stats` ([light_volume.wgsl](../../crates/cav-render/src/light_volume.wgsl), [light_shadow.rs](../../crates/cav-render/src/light_shadow.rs))**:
   - Removed `atomicAdd(&stats[3], 1u)` from the `fast_partial_vis` solid early-out branch so `stats[3]` counts shaded **air** cells only.
   - `RayCap::observe` returns early when `m.cells == 0`, so 100%-solid batches never lower `floor_ms`, dilute `rpc`/`wpc`/`decayed_slope_ms`, or blindly double `cells_allowed`.

2. **Tighten Interactive `AutoLightVolume` Budget & Re-Enable Ramp Probe ([world.rs](../../crates/cav-render/src/world.rs), [light_volume.rs](../../crates/cav-render/src/light_volume.rs), [light_shadow.rs](../../crates/cav-render/src/light_shadow.rs))**:
   - `INTERACTIVE_LIGHT_CELLS_BUDGET`: `512` → `64`
   - `INTERACTIVE_LIGHT_RAY_CAP`: `24_000` → `8_000`
   - `INTERACTIVE_LIGHT_CEILING`: `1_200_000` → `600_000`
   - `INTERACTIVE_LIGHT_TIME_CAP_MS`: `4.0` → `3.0` (`3.0 × 0.3 = 0.9 ms` target, `≤ 3.0 ms` ceiling)
   - Re-enabled `vol.set_ramp(true)` with `prior_rays_per_cell = 512.0` (`by_ceiling = floor(600_000 / (3 × 512 × 96)) = 4`, `by_cap = floor(8_000 / 512) = 15`), so frame 0 probes exact `PROBE_CELLS = 4` (1 warp) instead of `16–93` blind air cells, and solid-only probe batches continue probing `4` cells until the first air cell calibrates `RayCap`.
   - Updated `Clipmap::plan` to clamp tight sub-row runs with `left.max(1)` instead of `left.max(4)` so budgets `< 4` cells do not overshoot.

3. **In-Flight Stats Backpressure ([light_shadow.rs](../../crates/cav-render/src/light_shadow.rs), [light_volume.rs](../../crates/cav-render/src/light_volume.rs), [world.rs](../../crates/cav-render/src/world.rs))**:
   - Added `StatsReadback::in_flight`, `RayCap::should_wait_for_readback`, `LightVolume::set_interactive_backpressure` (default `false` so headless/offline `complete` fills never stall), `LightVolume::stats_in_flight`, `LightVolume::should_wait_for_readback`, and `LightVolume::last_update_waited`.
   - In interactive mode (`interactive_backpressure == true` and shadows active), `LightVolume::update` / `update_lazy` harvest/poll stats and skip encoding another `cs_fill` pass when:
     - `in_flight >= 1` before the first calibrated air-cell readback lands,
     - `in_flight >= 1` and the last timed GPU pass exceeded `time_cap_ms`, or
     - `in_flight >= 2` (hard cap preventing multi-frame GPU queue backlog).
   - Preserved `active.last_target` and kept `auto_light_pending == true` in `world.rs` whenever `last_update_waited()` is `true`, so settled camera moves are never dropped and `harvest()` keeps polling until the in-flight readback lands.

4. **Prevent `AutoLightOccStep::Overflow` on Streaming Bursts ([world.rs](../../crates/cav-render/src/world.rs))**:
   - Raised `diff_occupancy_voxel_boxes_with_keys` `max_boxes` in `AutoLightCpu::update_occupancy` from `64` → `512` so normal streaming bursts apply incremental updates instead of calling `invalidate_shadows()`.

### Tier 2 — Shader Speedups & `max_nodes` Cut Bound

5. **Direct-Mapped 16-Entry Packed `ray_cache` ([light_volume.wgsl](../../crates/cav-render/src/light_volume.wgsl))**:
   - Replaced the 4-entry FIFO (`array<vec3<i32>, 4>` + `array<u32, 4>`) with a 16-entry direct-mapped packed `array<u32, 16>` (`64 B/thread`, `4×` capacity, O(1) lookup, warm across emitter roots, RGB channels, and `eps` retries) packing `delta = front - (cur_ph >> 1)` in `[-512, 511]³` (`30` coord bits + bit `30` valid + bit `31` clear flag) with exact fallback to `shadow_ray` outside `[-512, 511]³`.

6. **4³-Block Hierarchical Macro-Occupancy in `shadow_ray` ([shadow.rs](../../crates/cav-sim/src/world/light/shadow.rs), [light_volume.rs](../../crates/cav-render/src/light_volume.rs), [light_volume.wgsl](../../crates/cav-render/src/light_volume.wgsl))**:
   - Appended the `64³`-bit (`8,192 u32` = `32 KiB`) OR-reduced `4³` macro-occupancy bitset after `WINDOW_WORDS` (`524,288 u32` = `2 MiB`) inside each existing `occ[k]` storage buffer (`OCC_TOTAL_WORDS = 532,480`), keeping stage storage buffers at `5 ≤ 8` (core WebGPU compliant) and preserving `occ[0][0..WINDOW_WORDS]` for `TopKGpu`.
   - Maintained `macro_words` and `dirty_macro_z` (`u64`) inside `BlockGrid` across `set`, `set_word_mask`, `set_box`, `clear_box`, `mark_all_z_dirty`, and `sync_macro`, uploading only dirty `512 B` macro Z-slabs.
   - Added exact integer DDA macro-skipping in `shadow_ray` (`macro_get`) advancing `(idx, n)` directly to the macro exit face whenever `ne < de`, `ne <= range`, and all intermediate crossings remain within `range`.

7. **Restore `max_nodes` Enforcement on `fast_partial_vis` ([light_volume.wgsl](../../crates/cav-render/src/light_volume.wgsl))**:
   - Restored `LightVolumeParams::max_nodes` (`fill.caps.x`, default `256`) enforcement and `eps *= 2.0` retries (plus `fault == 5` support) on the interleaved R/G/B `fast_partial_vis` path, matching `FlatLight::ambient_cube_with` and the non-interleaved shader path while bounding tree traversal near dense emitter clusters.

### Tier 3 — Secondary CPU Smoothness Budgets

8. **Terrain Streaming Step Budget ([cav-engine/src/world.rs](../../crates/cav-engine/src/world.rs))**: `STEP_MILLISECONDS` `6.0` → `3.0` ms.
9. **Interactive Rig Build Budget ([rig.rs](../../crates/cav-render/src/rig.rs))**: `INTERACTIVE_RIG_BUILD_BUDGET_MS` `4.0` → `2.0` ms.

## Verification & Parity Results

### CPU Macro-Skip Parity & Step Reduction (`macro_skip_is_bit_identical_to_fine_dda_across_randomized_and_edge_rays`)

2,000 randomized + edge/corner/toroidal-wrap/same-macro/range-clipping rays per level (`8,000` rays total across levels `0, 1, 2, 4`):

| Level | Rays Tested | Mismatches vs Fine DDA | Fine DDA Steps | Macro-Skip Steps | Step Reduction |
|---|---:|---:|---:|---:|---:|
| `0` | 2,000 | **0** | 122,060 | 36,620 | **3.33×** |
| `1` | 2,000 | **0** | 122,762 | 36,857 | **3.33×** |
| `2` | 2,000 | **0** | 122,803 | 36,902 | **3.33×** |
| `4` | 2,000 | **0** | 121,136 | 36,530 | **3.32×** |

### New Quick CPU Tests Added (7 total, `xtask/floors.txt` `2599 -> 2606`)

1. `cav-sim::world::light::shadow::tests::macro_skip_is_bit_identical_to_fine_dda_across_randomized_and_edge_rays`
2. `cav-render::light_shadow::tests::solid_only_batches_never_poison_ray_cap`
3. `cav-render::light_shadow::tests::interactive_backpressure_gates_until_readback_lands_and_caps_in_flight`
4. `cav-render::light_shadow::tests::interactive_probe_starts_at_probe_cells_and_solid_only_keeps_probe_pace`
5. `cav-render::light_volume::tests::light_volume_wgsl_validates_in_core_web_and_storage_limit`
6. `cav-render::light_volume::tests::packed_ray_cache_tag_and_hash_parity`
7. `cav-render::world::tests::auto_light_backpressure_preserves_settled_camera_move_until_readback_lands`

### Live Chrome WebGPU 60 FPS Measurements (GTX 1660 SUPER)

| Metric | Before (Wave 8H) | After (Wave 8I) |
|---|---|---|
| Periodic `AutoLightVolume` stall spike (ms) | `80–417 ms` | *Pending coordinator GTX 1660 SUPER + live Chrome WebGPU probe* |
| Sustained frame rate (`aegean-village` / `alpine-valley`) | — | *Pending coordinator live probe* |
