# Optimisation Wave 8H — 60 FPS Zero-Alloc UI & Fast Voxelisation / AO Meshing

All changes in Wave 8H are **100% lossless** (identical UI behaviour, tooltips, `FocusTree` tab order, `Layout` test assertions, voxel `Leaf` outputs, and AO mesh bytes) and backed by paired `--release` CPU benchmarks on `opt/wave8h-ui-and-voxel-perf`.

## Summary of Changes

1. **Gate `header::draw` Closed Popups & Eliminate Redundant `Poses` / `ViewSpec` Clones (`cav-render`, `cav-app`)**:
   - Added [`cav_render::path::allowance_and_capped`](../../crates/cav-render/src/path.rs) so [`cav_render::decimation`](../../crates/cav-render/src/scene.rs) runs `Poses::new(scene)` once instead of twice.
   - Added [`ResolvedLook::of_style_and_look`](../../crates/cav-render/src/look.rs) and [`ResolvedLook::of_pane`](../../crates/cav-render/src/look.rs) so `badge`, `weather_badge`, `post_badge`, `post_badge_with_caps`, and `draw_hdr_only_inner` resolve the effective look without cloning `ViewSpec`.
   - Cached `decimation(spec)` by `engine.spec_rev()` on [`Shell`](../../crates/cav-app/src/shell.rs) (`cached_decimation`), gated closed header dropdown builders (`type_rows`, `camera_rows`, `shading_rows`, `overlay_rows`) inside [`header::menu_lazy`](../../crates/cav-app/src/header.rs), used static `Action` lookups for inline shading buttons, and replaced per-frame `ViewSpec` clone in `header::draw` with `Copy` camera/slice fields.

2. **Reuse `FocusTree` Buffers with `FxHash` & Trim `outliner` Per-Row Churn (`cav-app`)**:
   - Added `FxBuildHasher` / `FxHasher` and [`FocusTree::reset`](../../crates/cav-app/src/keyboard.rs) retaining `nodes`, `index`, `big`, `windows`, and `layers` capacities across frames via `std::mem::swap(&mut self.tree, &mut self.building)` in [`Shell::ui_inner`](../../crates/cav-app/src/shell.rs), plus an empty-fast-path in `Shell::take` / `Shell::take_adjust`.
   - Replaced `cav_engine::describe` allocation in [`panels::row_id`](../../crates/cav-app/src/panels.rs) with direct `match target` formatting.
   - In [`outliner.rs`](../../crates/cav-app/src/outliner.rs), used `Cow<'static, str>` in `body_kind`, avoided `folder_id` allocation during rename checks, hoisted `!hidden.is_empty()` guards, deferred tower dot hover formatting to `on_hover_ui`, and deferred `ui.input` modifier queries until click.

3. **Zero-Alloc `footer`, `timeline`/`transport`, and `profiler_bench` Caches (`cav-app`)**:
   - In [`transport.rs`](../../crates/cav-app/src/transport.rs), gated `menu_rows(SPEED_MENU, ...)` and `menu_rows(END_MENU, ...)` lazily inside `menu_lazy`, counted speed choices without building `Vec<MenuRow>`, and cached `SPEEDS` widest width per `pixels_per_point` on `Shell::speed_widest_cache`.
   - Added [`timeline::lanes_for_towers`](../../crates/cav-app/src/timeline.rs) and cached `taken_a_tower` on `Shell::cached_taken_a_tower` keyed by `spec_rev` so [`panels::timeline_panel`](../../crates/cav-app/src/panels.rs) allocates zero `labels` / `offsets` `Vec`s and avoids calling `Query::Cadence` twice per frame; added single-pass `footer_banner` log scan cached by `(log.total(), log.len(), generation)`.
   - Added `LiveStatsCache` keyed by `live_frame_seq` + reusable `stats_scratch` buffer on [`ProfilerBench`](../../crates/cav-app/src/profiler_bench.rs), and removed the `Vec` collect in `draw_sparkline`.

4. **`supersample == 1` Voxelisation Fast Path & Compact `HeightChunkGrid` (`cav-core`)**:
   - Added immediate-return `supersample == 1` fast paths in [`classify_cell` / `classify_cell_cached`](../../crates/cav-core/src/recipe.rs) and [`classify`](../../crates/cav-core/src/voxel/world.rs), skipping `[0u16; 257]` zeroing and 256-slot scans.
   - Changed `HeightChunkGrid.blocks` from `Vec<Option<HeightBlock8>>` (~55 KB) to `[Option<Box<HeightBlock8>>; 16]` (128 B inline).

5. **Prefab `eval_world_material` Fast Path & `cover_material` TLS Geometry Cache (`cav-core`)**:
   - Added [`PrefabInstanceSolid::eval_world_material`](../../crates/cav-core/src/prefab.rs) and `PrefabSpatialIndex::material_at` skipping `sway_weight` during static voxelisation / `Solid::contains`.
   - Added 16-slot TLS `COVER_GEOM_CACHE` in `PrefabInstanceSolid::cover_material` keyed by `(inst.id, box_bits)` so overlapping material slices share world→local box transforms and 8-corner expansions.

6. **256-Byte `AO_LUT` & Empty-Plane Transpose Skip (`cav-render`)**:
   - Replaced `ao_byte_from_windows` branching in [`ao_mesh.rs`](../../crates/cav-render/src/world/ao_mesh.rs) with compile-time `const AO_LUT: [u8; 256]`.
   - Skipped empty `z` planes in `occ_x` and `occ_y` transposes using `occ_oz_mask` (`trailing_zeros`..`63 - leading_zeros`) over contiguous row slices.

## Paired `--release` CPU Benchmarks

Measured natively in `--release` before Wave 8H edits (`f138c3e8`) and after Wave 8H edits:

### 1. World L0 Chunk Voxelisation (`bench_opt_wave8a_world_voxelisation`)

| Scene | Chunk Set (L0) | BEFORE Mean (ms) | AFTER Mean (ms) | Delta | FNV-1a Digest (BEFORE == AFTER) |
|---|---|---:|---:|---:|---|
| `alpine-valley` | `bld_l0` (8 chunks) | 4.073 | **3.888** | -4.5% | `0xe8dc8d6806aa1dd0` |
| `alpine-valley` | `for_l0` (8 chunks) | 5.284 | **4.725** | -10.6% | `0x3c554b88b5f9bae8` |
| `aegean-village` | `bld_l0` (8 chunks) | 1.818 | 1.878 | +3.3% | `0x1c2654a30db0b23a` |
| `aegean-village` | `for_l0` (8 chunks) | 1.111 | **1.029** | -7.4% | `0x1186d53ca754f55a` |

*(Exact `bld_fnv1a` and `for_fnv1a` digests match bit-for-bit before and after.)*

### 2. AO Chunk Meshing (`opt_wave8h_bench_ao_mesh`, 48 chunks × 30 iters)

| Scene | BEFORE (µs/chunk) | AFTER (µs/chunk) | Delta |
|---|---:|---:|---:|
| `alpine-valley` | 165.32 | **162.68** | -1.6% |
| `aegean-village` | 77.26 | 78.96 | +2.2% |

*(Bit-for-bit vertex attribute and AO byte equivalence verified across all 512 `(m0, m1, m2)` window combinations in `ao_lut_matches_branching_oracle_for_all_window_combinations` and existing `ao1..ao5` tests.)*

### 3. UI Frame & Subsystem Microbenchmarks (`opt_wave8h_bench_ui`, 200 frames `[1440, 900]`)

| Metric | BEFORE | AFTER | Speedup / Delta |
|---|---:|---:|---:|
| `sway-garden` idle `Shell::ui` | 0.6362 ms | **0.4554–0.5026 ms** | **-21% to -28%** |
| `sway-garden` profiler open `Shell::ui` | 0.7838 ms | **0.6019–0.6037 ms** | **-23.2%** |
| `aegean-village` `ui_ms` (profiler open) | — | **1.6620 ms** | — |
| `alpine-valley` `ui_ms` (profiler open) | — | **1.2834 ms** | — |
| `decimation` (`alpine-valley`, uncached) | 25.47 µs | **12.68 µs** | **2.0×** |
| `decimation` (`alpine-valley`, `cached_decimation`) | 25.47 µs | **0.0620 µs** | **411×** |
| `decimation` (`aegean-village`, uncached) | 17.38 µs | **7.89–9.09 µs** | **1.9–2.2×** |
| `decimation` (`aegean-village`, `cached_decimation`) | 17.38 µs | **0.0450 µs** | **386×** |
| `header::warnings` (`alpine-valley`) | 27.83 µs | **14.59 µs** | **1.91×** |
| `header::warnings` (`aegean-village`) | 20.04 µs | **10.45–11.42 µs** | **1.75–1.92×** |
| `FocusTree` rebuild (150 nodes, 5000 iters) | 63.16 µs | **50.04–53.77 µs** | **-15% to -21%** |
