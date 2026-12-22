# Optimisation Wave 8A — Fast World Load & Voxelisation

Base commit: `ecdaaf59` (`origin/main`)  
Branch: `opt/wave8a-fast-world-voxelisation`

Every optimisation in Wave 8A is **100% lossless** (bit-identical `ChunkCells`, `Brick`s, voxel materials, cutout precedence, and `1e-12` physical accuracy across `alpine-valley`, `aegean-village`, `tree-arboretum`, `lighting-plaza`, and all `cav-core` / `cav-sim` / `cav-engine` tests).

## Summary of Lossless Optimisations

1. **Prefab Compilation Deduplication & Shared Recipe Surface Compilation (`cav-sim`, `cav-core`):**
   - Deduplicated loaded `PrefabSpec` (by prefab name) and `Arc<CompiledPrefab>` (by `(prefab_name, &inst.palette)` `BTreeMap`) in both `build_world_prefab_index` and `validate_world_prefabs` (`crates/cav-sim/src/world/prefab.rs`), sharing a single `Arc<CompiledPrefab>` across identical-palette instances (`54` unique compilations instead of `113` in `alpine-valley`, and 1-to-1 per unique `(prefab, palette)` in `aegean-village`) and deferring `format!("world.instances[{n}]...")` path formatting to error paths only.
   - Deduplicated identical terrain `Expr` compilation (`Expr::summary` + `Expr::compile`) across `Layer::HeightField` and `Layer::Forest` layers inside `Generator::new` (`crates/cav-core/src/recipe.rs`, `crates/cav-core/src/recipe/forest.rs`) and removed the redundant `RecipeSpec::recipe()` reconstruction in `World::new` (`crates/cav-sim/src/world.rs`).

2. **Prefab `Cover::Inside`, `O(P²)` `overlaps_material` Elimination & 8-Slot Point-Eval Cache (`crates/cav-core/src/prefab.rs`):**
   - Added a compact `part_bounds: Vec<Aabb>` reverse painter's-order scan in `CompiledPrefab::eval_local` so the highest-index matching part or cutout returns immediately.
   - Precomputed per-material part lists (`material_slots` + `material_parts`) and per-part `occluders_after` (overlapping later cutouts or different-material parts) at `CompiledPrefab::new` compile time, eliminating `O(P²)` `overlaps_material` scans.
   - Added conservative exact `Cover::Inside` in `PrefabInstanceSolid::cover_material`, `PrefabLocalMaterialSolid::cover`, and `PrefabSpatialIndex::cover_material` (using a `2·pad` margin on `Cuboid` and `RotatedBox` parts, verifying zero later interference and zero shadowing from earlier instances, with fast `max_solid_box_min_dim` early-exit to `Cover::Mixed` for coarse blocks).
   - Added an 8-slot direct-mapped `thread_local!` `Cell` point-eval cache in `PrefabInstanceSolid::eval_world` keyed by monotonic `AtomicU64` instance ID and `[x.to_bits(), y.to_bits(), z.to_bits()]` so multi-material prefab slices never recompute `world_to_local` + `eval_local` at the same sample point.

3. **3-Tone `ForestEvaluator` Early-Out & Bough Bounds Pruning (`crates/cav-core/src/recipe/forest.rs`):**
   - Added immediate `FoliageTone::Tip` early-exit in `CachedTree::foliage_tone` across both `apex_boughs` and `branch_boughs`, tone-dominance pruning in `in_noisy_bough_toned_if_above` when `cur_tone` is already `Shade` or `Mid` (preserving exact ULP parity), and axis-by-axis early rejection in `bough_overlaps_box`. (`TONE_CACHE` and `FOLIAGE_COVER_CACHE` were already present on `origin/main`.)

## Paired CPU Release Measurements (`--release`)

Measured with `cargo test -p cav-sim --lib --release bench_opt_wave8a_world_voxelisation -- --ignored --nocapture` (median of 5 iterations for `validate()` / `World::new()`, mean per chunk/brick over 3 passes across 8 building `L0` + 4 `L1` + 2–4 `L2` and 8 forest `L0` + 4 `L1` + 3 `L2`).

| Scene & Metric | Before (`ecdaaf59`) | After (`opt/wave8a`) | Speedup / Change | Combined `L0+L1+L2` FNV-1a Bit-Digest Parity |
| --- | ---: | ---: | ---: | --- |
| `alpine-valley` `WorldSpec::validate()` | `9.975 ms` | `7.534 ms` | **1.32×** (`-24.5%`) | — |
| `alpine-valley` `World::new()` | `32.169 ms` | `11.166 ms` | **2.88×** (`-65.3%`) | — |
| `alpine-valley` Building `L0` (`8` chunks) | `5.430 ms/chunk` | `4.068 ms/chunk` | **1.33×** (`-25.1%`) | `0xfb86e5ec1ece01f3` (**0-bit diff**) |
| `alpine-valley` Building `L1` (`4` bricks) | `13.671 ms/brick` | `11.869 ms/brick` | **1.15×** (`-13.2%`) | `0xfb86e5ec1ece01f3` (**0-bit diff**) |
| `alpine-valley` Building `L2` (`2` bricks) | `16.715 ms/brick` | `16.538 ms/brick` | **1.01×** (`-1.1%`) | `0xfb86e5ec1ece01f3` (**0-bit diff**) |
| `alpine-valley` Forest `L0` (`8` chunks) | `5.370 ms/chunk` | `5.121 ms/chunk` | **1.05×** (`-4.6%`) | `0x3c554b88b5f9bae8` (**0-bit diff**) |
| `alpine-valley` Forest `L1` (`4` bricks) | `8.766 ms/brick` | `8.521 ms/brick` | **1.03×** (`-2.8%`) | `0x3c554b88b5f9bae8` (**0-bit diff**) |
| `alpine-valley` Forest `L2` (`3` bricks) | `10.799 ms/brick` | `10.588 ms/brick` | **1.02×** (`-2.0%`) | `0x3c554b88b5f9bae8` (**0-bit diff**) |
| `aegean-village` `WorldSpec::validate()` | `7.194 ms` | `5.245 ms` | **1.37×** (`-27.1%`) | — |
| `aegean-village` `World::new()` | `23.555 ms` | `6.267 ms` | **3.76×** (`-73.4%`) | — |
| `aegean-village` Building `L0` (`8` chunks) | `3.968 ms/chunk` | `1.861 ms/chunk` | **2.13×** (`-53.1%`) | `0x42261b3a4688782a` (**0-bit diff**) |
| `aegean-village` Building `L1` (`4` bricks) | `6.400 ms/brick` | `6.411 ms/brick` | **1.00×** (`+0.2%`) | `0x42261b3a4688782a` (**0-bit diff**) |
| `aegean-village` Building `L2` (`4` bricks) | `9.037 ms/brick` | `9.346 ms/brick` | **0.97×** (`+3.4%`) | `0x42261b3a4688782a` (**0-bit diff**) |
| `aegean-village` Forest `L0` (`8` chunks) | `1.107 ms/chunk` | `1.083 ms/chunk` | **1.02×** (`-2.2%`) | `0x1186d53ca754f55a` (**0-bit diff**) |
| `aegean-village` Forest `L1` (`4` bricks) | `2.841 ms/brick` | `2.927 ms/brick` | **0.97×** (`+3.0%`) | `0x1186d53ca754f55a` (**0-bit diff**) |
| `aegean-village` Forest `L2` (`3` bricks) | `5.586 ms/brick` | `5.734 ms/brick` | **0.97×** (`+2.6%`) | `0x1186d53ca754f55a` (**0-bit diff**) |

## New Quick Unit Tests (+3)

1. `cav-core::recipe::tests::prefab_cover_inside_eval_cache_and_cutout_parity`
2. `cav-sim::world::tests::prefab_deduplication_shares_compiled_arc_across_identical_palettes`
3. `cav-sim::world::tests::alpine_and_aegean_building_and_forest_chunks_match_brute_force_and_tone_parity`
