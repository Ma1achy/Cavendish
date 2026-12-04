# TASK-S25-46 report — Bitwise world greedy meshing, cached body greedy meshing and persistent scene buffers

## Summary

Built `TASK-S25-46` (`WL-M1` and `WL-M4` of `docs/research/world-lod-and-town.md` §2.3, §2.5, §6;
`docs/slices/S25.md` §7.37):

1. **Zero-allocation bitwise binary greedy meshing (`crates/cav-render/src/world.rs`,
   `crates/cav-render/src/world/mesher_native.rs`; `WL-M1`):**
   - Added thread-local `MesherScratch` (`cells`, padded `34 × 34` `u64` occupancy columns, active
     `exposed`/`exposed_t` `u32` bit matrices and local slice palette tables) plus `greedy_mesh_into`,
     `greedy_mesh_chunk_into` and `greedy_mesh_chunk` (`#![forbid(unsafe_code)]`, no `target_arch`
     branches, `wasm32` portable).
   - Replaced byte-by-byte occupancy scanning and heap `Vec` temporaries (`58.8 KiB` per `greedy_mesh`
     call plus `7 × 32 KiB` `ChunkCells` material expansions) with carry-free SWAR byte-MSB packing
     (`0x0102_0408_1020_4080`), solid-row fast paths, single-material chunk fast paths, `O(1)` solid
     neighbour face skipping, lazy rim-touching neighbour reads, 5-step bitwise `transpose32`
     (Warren, *Hacker's Delight* §7-3), and `u32::trailing_zeros` / `trailing_ones` slice rectangle
     merging in exact `greedy_mesh_by_cells` order (`emit_quad` centralised so `TASK-S25-48` flips
     negative-axis winding across `emit_quad`, `pack_quads`, `unpack_quad`, `vs_chunk` and `vs_quad`
     together).
2. **Cached body-local greedy meshing (`crates/cav-sim/src/voxel_view.rs`,
   `crates/cav-render/src/scene.rs`; `WL-M4`):**
   - Added `Cube::key: u32` and `BodyCubes::grid: Grid` so `scene.rs` meshes full-tree voxel bodies
     on exact integer Morton lattice coordinates `[0..1024)³` (depths `0..=10`, single-word `≤ 64`
     and multi-word `> 64` spans) without floating-point cancellation far from the origin.
   - Added plane-sweep bitwise interior-face culling and coplanar equal-RGBA rectangle merging into
     body-local `BodyLocalMesh`, cached in LRU `BODY_MESH_CACHE` (`MAX_BODY_MESH_CACHE_ENTRIES = 64`,
     `MAX_BODY_MESH_CACHE_BYTES = 16 MiB`, `S25.md` §3.1 X9) so rigid translations, `Spin` turns and
     `10 km` camera-origin shifts transform cached body-local triangles without re-meshing leaves.
   - Preserved `MeshOverVoxels` and `Wireframe` per-leaf `box_edges` and 2D `Section` cut-plane
     insets (`SECTION_GAP = 0.04` at `scene.rs:705`).
3. **Persistent grow-only `SceneBuffers` (`crates/cav-render/src/renderer.rs`; `WL-M4`):**
   - Replaced all per-frame `device.create_buffer_init` and `device.create_bind_group` calls in
     `Renderer::draw` with persistent `COPY_DST` buffers (`uniform`, `triangles`, `lines`, `picks`)
     grown by powers of two (`4 KiB` floor, capped at `limits.max_buffer_size`) and updated via
     `queue.write_buffer` (`Renderer::scene_buffer_stats`).

## Verification & Measurements

| Criterion | Pre-written gate | Measured | Paired failing control |
|---|---|---|---|
| `WL-M1` exactness (`the_bit_mesher_is_the_cell_mesher`, `wl_m1_bitwise_greedy_mesh_*`) | Bit-identical vertices, indices and `pack_quads` vs `greedy_mesh_by_cells`; `0` pixel diffs across 6 axes | Exact bit match on 60 random multi-material chunks + 128 `town` L0 chunks (`1,023` quads) | `CLEAR_HEIGHT = false` emits `6,039` extra quads and `2,300,257` overdrawn unit faces |
| `WL-M1` inner ops & warm heap (`greedy_memory.rs`) | `≥ 20×` fewer inner ops; `0 B` warm heap | `50,490,229` → **`673,001`** ops (**`75.0×`**); **`0 B`** peak warm heap | Legacy heap mesher allocates **`58,784 B`** peak |
| `WL-M1` release throughput (`measure_wl_m1_town_meshing_throughput`, 128 `town` L0 chunks) | `≥ 3.0×` speedup | Slices: `3.822 ms` → **`0.942 ms` (`4.06×`)**; full `ChunkCells`: `6.934 ms` → **`2.070 ms` (`3.35×`)** | Un-optimised heap mesher takes `3.822 ms` / `6.934 ms` |
| `WL-M4` body triangle reduction & boundary exactness (`scene.rs`) | `≥ 3.0×` (`Phase`), `≥ 8.0×` (`Material`), exact exposed boundary | `dev::sphere` (`81,216` naive tris): **`4,586` (`17.71×`)** `Phase`, **`4,344` (`18.70×`)** `Material`; `0` missing/extra unit faces | `naive_cuboid_body_triangles` emits `81,216` tris (`1.00×`, `52,176` interior faces) |
| `WL-M4` pose cache, `MeshOverVoxels`, `Section` & LRU cap (`scene.rs`, `greedy_memory.rs`) | Rigid pose hits cache; wireframe & `Section` insets intact; `≤ 64` entries / `≤ 16 MiB` | `1` miss + `7` hits across translation/spin/`10 km` shift; exact lines & `SECTION_GAP` insets; `≤ 64` entries / `≤ 16 MiB` across 96 trees | Uncached rebuild misses every frame; un-inset cuboids fail cut-plane check |
| `WL-M4` persistent `SceneBuffers` (`renderer.rs`) | `0` `create_buffer_init` in `renderer.rs`; `0` warm steady-frame buffer/bind-group creations | `0` `.create_buffer_init(` sites; `4` cold creations → **`0`** across steady frames | Per-frame `create_buffer_init` allocates `40` buffers across 10 frames |

## GPU Tests for Coordinator Verification

- `cargo test -p cav-render --test gpu_world gpu_wl_m1_bitwise_greedy_mesh_six_axis_views`
- `cargo test -p cav-render --test gpu_draw gpu_wl_m4_persistent_scene_buffers_and_six_axis_body_views`
- Existing regression checks in `cav-render`: `gpu_each_draw_mode_draws`, `gpu_a_turned_body_draws_turned`, `gpu_the_world_draws_the_same_from_one_buffer`, `gpu_world_culling_matches_the_cpu`
