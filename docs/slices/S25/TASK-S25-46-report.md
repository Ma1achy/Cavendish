# TASK-S25-46 report — Bitwise world greedy meshing, cached body greedy meshing and persistent scene buffers

## Summary

Built `TASK-S25-46` (`WL-M1` and `WL-M4` of `docs/research/world-lod-and-town.md` §2.3, §2.5, §6;
`docs/slices/S25.md` §7.39):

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
   - Added `Cube::key: u32` and `BodyCubes::grid: Grid` so `scene.rs` meshes filled voxel bodies
     (`Shaded`, `Flat`, `Paper`, `XRay` when `draw != BodyDraw::MeshOverVoxels` and
     `!cubes.cubes.is_empty()`) on exact integer Morton lattice coordinates `[0..1024)³` (depths
     `0..=10`, single-word `≤ 64` and multi-word `> 64` spans) without floating-point cancellation
     far from the origin.
   - Added plane-sweep bitwise interior-face culling and coplanar equal-sRGB rectangle merging on
     reusable thread-local `BodyMesherScratch` into body-local `BodyLocalMesh`, cached in LRU
     `BODY_MESH_CACHE` (`MAX_BODY_MESH_CACHE_ENTRIES = 64`, `MAX_BODY_MESH_CACHE_BYTES = 16 MiB`,
     `S25.md` §3.1 X9) so rigid translations, `Spin` turns, `10 km` camera-origin shifts and 3D
     `CutAway` camera orbits reuse cached body-local meshes without re-meshing leaves.
   - `BodyDraw::MeshOverVoxels` and `DrawStyle::Wireframe` skip `BodyLocalMesh` to preserve exact
     per-leaf `box_edges`, and 2D `Section` plan views preserve `SECTION_GAP = 0.04` cut-plane
     insets (`scene.rs:705`).
3. **Persistent grow-only `SceneBuffers` (`crates/cav-render/src/renderer.rs`; `WL-M4`):**
   - Replaced all three per-frame `device.create_buffer_init` calls and the per-frame globals
     `create_bind_group` in `Renderer::draw_things` with three persistent `COPY_DST` buffers:
     fixed-size `globals` (`size_of::<Globals>() = 160 B`, allocated once with its `1` `bind_group`)
     plus two grow-only vertex buffers (`triangles` and `lines`, `GrowBuffer` starting at
     `MIN_SCENE_BUFFER_BYTES = 4096` and growing by powers of two up to `limits.max_buffer_size`),
     updated via `queue.write_buffer` (`Renderer::scene_buffer_stats`).

## Verification & Measurements

| Criterion | Pre-written gate | Measured | Paired failing control |
|---|---|---|---|
| `WL-M1` exactness (`the_bit_mesher_is_the_cell_mesher`, `wl_m1_bitwise_greedy_mesh_*`, `gpu_wl_m1_*`) | Bit-identical vertices, indices and `pack_quads` vs `greedy_mesh_by_cells`; `0` pixel diffs across 6 axes | Exact bit match on all 10 reference chunks (6 random multi-material, 1 ground, 2 full, 1 empty) + 128 `town` L0 chunks (`1,023` quads); 6-axis GPU parity vs `cell_mesher_reference` & `per_chunk_draw` | `CLEAR_HEIGHT = false` emits `6,039` extra quads / `2,300,257` overdrawn unit faces; GPU `draw_offsets_off_by_one` & distinct views fail pixel equality |
| `WL-M1` inner ops & warm heap (`greedy_memory.rs`) | `≥ 20×` fewer inner ops; `0 B` warm heap | `50,490,229` → **`673,001`** ops (**`75.0×`**); **`0 B`** peak warm heap | Legacy scratch vectors allocate **`> 50 KiB`** peak |
| `WL-M1` release throughput (`measure_wl_m1_town_meshing_throughput`, 128 L0 chunks of S5's 2.5D `town`) | `≥ 3.0×` speedup | Slices: `3.822 ms` → **`0.942 ms` (`4.06×`)**; full `ChunkCells`: `6.934 ms` → **`2.070 ms` (`3.35×`)** | Pre-S25-46 heap mesher takes `3.822 ms` / `6.934 ms` |
| `WL-M4` body triangle reduction & 6-axis pixel parity (`scene.rs`, `gpu_draw.rs`) | `≥ 3.0×` (`Phase`), `≥ 8.0×` (`Material`), exact boundary & 6-axis GPU parity vs naive cuboids | `dev::sphere` (`81,216` naive tris): **`4,586` (`17.71×`)** `Phase`, **`4,344` (`18.70×`)** `Material`; `0` missing/extra unit faces; 6-axis 1-spp `Flat` `0`-byte diff & `Shaded` silhouette/`≤ 1/255` match | `naive_cuboid_body_triangles` emits `81,216` tris (`1.00×`, `52,176` interior faces); GPU missing-leaf & distinct-view controls fail pixel equality |
| `WL-M4` pose/`CutAway` cache, `MeshOverVoxels`, `Section` & LRU caps (`scene.rs`, `greedy_memory.rs`) | Rigid pose & `CutAway` hit cache; wireframe & `Section` insets intact; `≤ 64` entries & `≤ 16 MiB` | `1` miss + `7` hits across pose/`10 km` shifts; `1` miss + `1` hit on 3D `CutAway`; `84` colourings stay `≤ 64` entries; `20 × ~1.07 MiB` meshes evict to `14` (`≤ 16 MiB`) & `> 16 MiB` entry refused | Uncached rebuild misses every frame; unbounded byte sum (`~21.4 MiB`) exceeds `MAX_BODY_MESH_CACHE_BYTES` |
| `WL-M4` persistent `SceneBuffers` (`renderer.rs`, `gpu_draw.rs`) | `0` `create_buffer_init` in `renderer.rs`; `0` warm steady-frame buffer/bind-group creations | `0` `.create_buffer_init(` sites; `2` grow-only allocs across `500` frames; 12 GPU frames + `sphere` → `unit_cube` tail test match cold `Renderer` byte-for-byte | Per-frame `create_buffer_init` allocates `499` buffers across `500` frames |

## GPU Verification on Build PC (`GTX 1660 SUPER`, Vulkan)

- **84 / 84** `gpu_` tests pass (`gpu_wl_m1_bitwise_greedy_mesh_six_axis_views`,
  `gpu_wl_m4_persistent_scene_buffers_and_six_axis_body_views` with `tower: 1` `Phase` and
  `Material`-vs-`Phase` cache invalidation control, all G1 flight/stand-in/band/flicker tests,
  `gpu_the_world_draws_the_same_from_one_buffer`, `gpu_each_draw_mode_draws`, and
  `gpu_a_turned_body_draws_turned`).
- **Golden image note (`crates/cav-render/tests/golden/turned-box-60.png`):** greedy-merging the
  `1.6 × 0.6 × 0.4 m` cuboid's 24 coplanar top-face leaf quads into one straight `1.6 × 0.6 m`
  quad removed 7 intermediate `f32`/subpixel vertex snaps along the 60°-turned oblique edge,
  changing **1 of 480,000** (`800 × 600`) pixels at `(591, 275)` from `(15, 41, 78, 255)` to
  `(10, 10, 10, 255)`. Visually inspected and re-recorded per `gpu_turned.rs:120-124`.
