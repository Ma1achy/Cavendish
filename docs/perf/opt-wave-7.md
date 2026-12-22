# Optimisation Wave 7 — Multi-Core Browser Voxel Meshing, Non-Blocking Cut Evaluation & Runtime Load Optimisation

Base commit: `4a659fa5` (`origin/main` merged cleanly into `opt/wave7-browser-worker-meshing-and-runtime`)  
Branch: `opt/wave7-browser-worker-meshing-and-runtime`

Every optimisation in Wave 7 is **100% lossless** (bit-identical voxel chunk and coarse brick quad arrays, identical baked AO and sway metadata, bit-identical LOD cut partitions, identical `f64` IEEE-754 modal wind-sway poses, and bit-identical 64-bit `WorldSpec::hash()` keys).

## Summary of Lossless Optimisations

1. **Multi-Core Browser Voxel Chunk & Coarse Brick Meshing (`cav-render`, `cav-app`):**
   - Created `crates/cav-render/src/world/mesh_wire.rs` implementing a bounds-checked binary wire codec (`KIND_MESH_CHUNK`, `MeshWorkerCache`, `NeighbourSkirt`, `PackedChunkMesh` 8 B/quad) and `Remote` trait, plus worker-side `serve` with hostile input guards (length limits, Morton `[0..32]` leaf coordinate bounds, rigid/total skirt bitmask consistency, trailing checks, invalid flag refusal).
   - Replaced full 6-neighbour `32^3` `ChunkCells` payloads on the wire with compact 1-voxel `NeighbourSkirt` boundary slices (`Empty`, `Solid { rigid }` as 1 byte each, or 1024-bit occupancy skirt) — **96.3×–199.0× smaller neighbour transfers** and **9.1× smaller quad replies** with **0-bit diff** against direct synchronous greedy+AO+colour+sway meshing.
   - Wired `crates/cav-render/src/world/mesher_web.rs` (`AVAILABLE = true`) onto the existing `2..6` Dedicated Web Worker pool (`cav_app::lane::Lane`, `JobKind::Mesh`, `Forward` highest priority with 1 reserved slot and alternating fair round-robin between `World` and `Mesh`, zero `SharedArrayBuffer`) and updated `crates/cav-app/web/worker.js`, `platform/web.rs`, `mesher_native.rs`, and `WorldGpu` to handle both L0 chunks and L1..L3 brick meshing across `prepare` and `prepare_list_with_hiz` with owning-`Arc` refusal tracking and cancellation on `Drop`.

2. **Eliminated 18+ Second `alpine-valley` Browser Main-Thread Cut Freeze (`cav-sim`, `cav-engine`):**
   - Added `KIND_CUT_ERROR` wire messages in `crates/cav-engine/src/world/wire.rs`, dispatching unknown provisional `NodeKey`s onto the Web Worker pool using each worker's cached `(Arc<World>, Arc<SharedCoarseMemo>)` and `LiveCut::node_error_from_brick`.
   - Added `CutMemory::insert`, `LiveCut::is_known`, `LiveCut::top_level`, `PaneCuts::provisional_nodes`, `PaneCuts::record_external_builds`, and zero-build `PaneCuts::refresh_known` (`allowance = 0`) across `crates/cav-sim/src/world/live_cut.rs` and `crates/cav-engine/src/world/cuts.rs`.
   - Fixed `LiveCut::count_provisional` and `PaneCuts::provisional_nodes` so unknown coarse ancestors forced open by 2:1 `balance()` are still resolved coarsest-first before `provisional()` reaches `0`, guaranteeing exact bit-identity with synchronous `PaneCuts::complete()`.
   - Wired `Streaming::step_cut_errors_bg` into `Streaming::step_inner` when running on `wasm32` (`use_bg && !maker::can_wait() && !infinite`), keeping `complete()` / `complete_until()` and desktop `background == false` paths untouched.

3. **Zero-Allocation / Bit-Sparse Voxel Meshing & Lazy `occ_y` AO (`cav-render`):**
   - `crates/cav-render/src/world.rs`: bit-sparse sway prepass + `all_free` postpass (`WorldSwayScratch`) avoiding dense per-voxel scans on rigid/uniform chunks (`-24.6%` sway L0 meshing on `alpine-valley`, `-27.7%` on `aegean-village`), direct `PackedChunkMesh` output path without intermediate `Mesh` allocation when per-chunk draws are off, and shared `upload_brick_data` / `ensure_coarse_brick` helpers.
   - `crates/cav-render/src/world/ao_mesh.rs`: lazy `occ_y` construction via SIMD/SWAR-friendly `transpose32` inside `AoScratch` plus `greedy_mesh_chunk_ao_with_sway_skirts_into` (`-18.9%` L0 `mesh+pack` on `alpine-valley`).

4. **Faster Scene Load, Validation & Hashing (`cav-sim`):**
   - `crates/cav-sim/src/rig/sway.rs` & `rig.rs`: replaced `O(n^3)` `is_ancestor` boolean matrix scans in `solve_plane_modes`, `include_mean_lean`, and `project_harmonics` with compact ascending `ancestors` chains; transposed eigenvector storage (`jacobi_symmetric_transposed`) for contiguous inner updates and split-range row scans (`-20.7%` cold `from_ron` validate on `alpine-valley`, **0-bit IEEE-754 diff**); and added a bounded (`128`-entry, bit-exact `.to_bits()`) `CompiledSway` cache (`Arc<CompiledSway>` in `CompiledGait::Sway`), cutting repeated `Command::Load` re-validation and `CompiledRig::new` by **37×–113×**.
   - `crates/cav-sim/src/world/prefab.rs`: deduplicated `load_prefab` and shared `Arc<CompiledPrefab>` across instances in `build_world_prefab_index` (**2.48× faster `World::new`** on `alpine-valley`).
   - `crates/cav-sim/src/world.rs`: replaced `WorldSpec::chunk_text()` `String` allocation with direct `serde_json::to_writer(&mut FnvWriter, ...)` streaming and deduplicated prefab loads (**3.24× faster `spec_cache_key`**).

## Paired CPU Release Measurements (`--release`)

### Browser Cut Evaluation & Scene Load (`alpine-valley`, `opt_wave7_bench_cut_and_load`)

| Benchmark (`--release -- --ignored --nocapture`) | Before | After (`opt/wave7`) | Speedup / Reduction |
| --- | ---: | ---: | ---: |
| `PaneCuts::step(6.0)` (sync `TIMED_BATCH = 1` step) vs 1 async UI dispatch+recall tick (`bg_dispatch + bg_recall_refresh`, idle ticks skip `refresh_known`) | `1,561.09 ms` (sync UI stall) | `134.7 us` (`25.7 us` + `109.0 us`) | **11,589×** (`-99.991%`) |
| `SceneSpec::validate()` (on `Command::Load` after `from_ron`) | `202.29 ms` | `14.69 ms` | **13.77×** (`-92.7%`) |
| `rig.validate()` across 26 expanded `TreeRigSpec` trees | `190.83 ms` | `5.15 ms` | **37.05×** (`-97.3%`) |
| `RigSpec::compiled()` across 26 trees (`CompiledRig::new`) | `187.31 ms` | `1.66 ms` | **112.84×** (`-99.1%`) |
| Cold `cav_sim::load("alpine-valley")` (`from_ron`) | `211.26 ms` | `167.55 ms` | **1.26×** (`-20.7%`) |
| `World::new` (`alpine-valley`, 113 prefab instances) | `32.47 ms` | `13.09 ms` | **2.48×** (`-59.7%`) |
| `wire::spec_cache_key` (`hash()` + `full_spec_hash()`) | `28.74 ms` | `8.88 ms` | **3.24×** (`-69.1%`) |

### Voxel Meshing & Binary Wire Codec (`opt_wave7_bench`)

| Benchmark (`--release -- --ignored --nocapture`) | Before | After (`opt/wave7`) | Speedup / Reduction |
| --- | ---: | ---: | ---: |
| `alpine-valley` 64 L0 chunks (`mesh+pack`, 66,691 quads) | `19.83 ms` | `16.09 ms` | **1.23×** (`-18.9%`) |
| `alpine-valley` L0 sway meshing (`55` sway chunks) | `18.85 ms` | `14.22 ms` | **1.33×** (`-24.6%`) |
| `alpine-valley` 32 coarse bricks (`55,649` quads) | `9.43 ms` | `8.36 ms` | **1.13×** (`-11.3%`) |
| `alpine-valley` wire neighbour payload (full 6 neighbours vs skirts) | `6,359,957 B` | `66,048 B` | **96.3× smaller** (`-98.96%`) |
| `alpine-valley` wire quad payload (full `Mesh` vs `PackedChunkMesh`) | `4,860,865 B` | `533,976 B` | **9.1× smaller** (`-89.01%`) |
| `aegean-village` L0 sway meshing (`11` sway chunks) | `2.82 ms` | `2.04 ms` | **1.38×** (`-27.7%`) |
| `aegean-village` 32 coarse bricks (`19,101` quads) | `3.90 ms` | `3.38 ms` | **1.15×** (`-13.3%`) |
| `aegean-village` wire neighbour payload (full 6 neighbours vs skirts) | `2,114,125 B` | `10,624 B` | **199.0× smaller** (`-99.50%`) |
| `aegean-village` wire quad payload (full `Mesh` vs `PackedChunkMesh`) | `1,616,982 B` | `178,328 B` | **9.1× smaller** (`-88.97%`) |

## Verification Summary

- Added +6 quick unit tests (`xtask/floors.txt`: `quick 2470 -> 2476`, `gpu 257`, `slow 97`, `oracle 72`):
  - `cav-sim::world::tests::sway_cache_and_world_hash_are_bit_identical`
  - `cav-engine::world::tests::maker_web_cut_errors_recall_nonblockingly_and_handle_refusals`
  - `cav-render::world::mesh_wire::tests::mesh_wire_codec_and_skirts_are_bit_identical_and_reject_hostile_bytes`
  - `cav-render::world::tests::sway_and_ao_occ_y_optimizations_match_reference_bit_for_bit`
  - `cav-render::world::tests::mesher_web_dispatches_cancels_stale_and_handles_refusals`
  - `cav-app::lane::tests::mesh_jobs_respect_forward_priority_and_reserve_slot`
