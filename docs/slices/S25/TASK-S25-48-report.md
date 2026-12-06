# TASK-S25-48 report — Unified greedy-meshed 8-byte quads across all LOD levels `0..11`, retiring `frag_depth` and the 34.14 MB brick store

## Summary

Built `TASK-S25-48` (`WL-M2` and `WL-M3` of `docs/research/world-lod-and-town.md` §2.1–2.4, §6;
`docs/slices/S25.md` §7.35, §7.45):

1. **Exact octree-merged per-cell coarse `Brick::cells` (`crates/cav-core/src/voxel/{world.rs,ray.rs}`,
   `crates/cav-engine/src/world.rs`; `WL-M3`):**
   - Added `pub cells: ChunkCells` to `Brick`, populated in Morton octant order by `brick_of_pieces`
     (merging 8 equal child leaves into octree `Leaf`s), `Brick::of_chunk`, and `Brick::of_cells`, so
     coarse LOD bricks (`levels 1..11`) carry exact per-cell (`32³`) palette materials rather than
     `4×4×4` (`8³`-cell) smeared sub-block materials (`Brick::materials` is retained only for the
     standalone `march` parity kernel and `WL-M3`'s smearing control `Brick::smeared_subblock_cells`).
   - Updated `Streaming` (`cav-engine/src/world.rs`) to track exact heap footprint via `Brick::bytes()`
     and `Occupancy::new` (`cav-core/src/voxel/ray.rs`) to drop `cells` capacity on pure ray-occupancy
     copies.
2. **Unified 8-byte `QuadArena` quads across all LOD levels `0..11`, lockstep `-axis` CCW winding +
   `Face::Back` culling, watertight same-level-drawn neighbour culling, and `frag_depth` retirement
   (`crates/cav-render/src/{world.rs,world_render.wgsl,world_cull.wgsl,renderer.rs}`,
   `xtask/src/web.rs`, `crates/cav/tests/{gpu_flicker.rs,gpu_holes.rs}`; `WL-M2`):**
   - Meshes every visible coarse brick (`level 1..11`) through the bitwise greedy mesher
     (`greedy_mesh_chunk_into`) into 8-byte `QuadArena` quads, scaled in `vs_quad` and `vs_chunk` by
     `(grid.brick_side(level) as f32) / 32.0` (`pitch * 2^level`) with `cell >= 32` snapped to the
     exact `f64`-computed upper corner (`slot.hi_pad.xyz`) for 0-ULP inter-brick seams, and
     frustum-culled per slot in `world_cull.wgsl`.
   - Flipped negative-axis (`-X, -Y, -Z`, `(face & 1) == 0`) quad corner order to counter-clockwise
     (`FrontFace::Ccw`) in lockstep across `emit_quad`, `greedy_mesh_by_cells_counted`, `pack_quads`,
     `unpack_quad`, `vs_chunk` and `vs_quad`, and enabled `cull_mode: Some(wgpu::Face::Back)` on all
     eight world quad/chunk pipelines in `WorldPipelines`.
   - Enforced watertight same-level-drawn neighbour face culling (`around_l0` and `around_coarse`):
     boundary faces cull **only** against 6-neighbours actually drawn at the **same** LOD level (and
     opaque on the shared face so `whole` bricks never expose unready finer regions behind dithered
     hole-rim bricks), never against resident-but-undrawn chunks or bricks across an LOD step.
   - Preserved intermediate `main` green sequencing (`docs/research/world-lod-and-town.md:270-274`):
     `shade_quad` shades `band(level)` across all levels `0..11`, `BandMode` (`Opaque`, `SeamOpaque`,
     `BandReadyOnly`, `BandBoth`) separates Pass 1 (`alpha < 1` `fs_quad_band_ready` with `+2`
     forward Reversed-Z `DepthBiasState` vs `alpha == 1` `fs_chunk` with `0` or `+2` bias) from Pass 2
     (`0 < alpha < 1` `fs_quad_band` with `+4` forward bias and `Greater` between fixed-function
     clip-Z `1.0` `depth_near` and `0.0` `depth_far` sky masks, preserving `BandSkip`
     `AsBuilt`/`Never`/planted faults with zero pixel difference, including under-camera `blends`
     bricks during dives/climbs: PR #370 `I1`), and `stand_in_groups` region stencil continues across
     all levels `0..11`.
   - PR #370 review & `wt-verify` GPU fixes (`I1`, `M1`, `M2`, grazing sky/top, L0 arrival/departure,
     `16.8` subpixel T-junction skirt): split Pass 1 / Pass 2 `BandMode` with deterministic CPU
     verification on under-camera `blends` bricks at `[30, 0, 85]` over `town` (`I1`), evicted idle
     retired/unseen coarse bricks on `QuadArena::take` exhaustion while keeping `gb.count = u32::MAX`
     when full (`M1`), reused `WorldGpu::slots_buf` across frames (`M2`), sealed rate-capped and
     off-frame L0 neighbour arrival/departure (`promotable_staged_keys` + synchronous
     `is_unsealed_l0`), added a lockstep `8e-3 * cell` in-plane tangential T-junction micro-skirt in
     `vs_quad` and `vs_chunk`, and selected `top`
     after excluding `sky` on clean ground in `gpu_no_lines_at_the_bricks_edges_grazing`.
   - Retired `fs_brick`, `fs_brick_band`, `@builtin(frag_depth)` (`100 %` hardware Early-Z on
     `fs_chunk`), `MAX_BRICK_OVERDRAW`, `MAX_BURIED_STEPS`, and the `34.14 MB` `store` + `0.13 MB`
     `around` GPU buffers; raised `MAX_CHUNK_SLOTS` and `MAX_BRICK_SLOTS` from `8,192` to `16,384`
     each (`MAX_WORLD_SLOTS = 32,768`); un-ignored `gpu_no_lines_at_the_bricks_edges_grazing` (`3°`
     and `5°` grazing views); and asserted `flight.cut_holes == 0` across `G1` flights in
     `crates/cav/tests/gpu_holes.rs`.

## Verification & Measurements

| Criterion | Pre-written gate | Measured | Paired failing control |
|---|---|---|---|
| `WL-M2` Early-Z & GPU store (`wl_m2_zero_frag_depth_backface_cull_and_arena_footprint`) | `0` `frag_depth` / `fs_brick` / `MAX_BURIED_STEPS` / `MAX_BRICK_OVERDRAW`; `0 B` brick store; `8,192` slots `<= 20 MiB` in `QuadArena` | **`0`** occurrences; `brick_store_bytes() == 0`; `8,192` `L0..L3` `town` slots = **`334,856` quads = `2,678,848 B` (`2.55 MiB`, `12.8×` smaller)** | Planted `@builtin(frag_depth)` caught; retired `8,192`-slot `store + around` = **`34,275,328 B` (`32.69 MiB > 20 MiB`)** |
| `WL-M2` CCW winding & `Face::Back` (`wl_m2_all_six_faces_wind_ccw_and_cw_negative_control_culls_walls`) | All 6 faces wind outward CCW (`> 0` normal dot & 2D NDC signed area in persp & ortho across `L0..L11`, `< 0` from behind) | **`100 %` (`96 / 96`)** front-facing triangles positive, **`100 %` (`96 / 96`)** back-facing triangles negative across `L0, L1, L5, L11` | Legacy CW `-axis` (`flip_neg = false`) yields negative NDC area on **`48 / 48` (`100 %`)** `-X, -Y, -Z` triangles |
| `WL-M2` same-level-drawn neighbour culling (`wl_m2_same_level_drawn_neighbour_culling_seals_lod_steps`) | `0` leaked rays across `L0 \| L1` step with resident-but-undrawn `L1` neighbour | **`0 / 512` (`0.0 %`)** leaked rays | Culling against resident-but-undrawn `L1` `(0, 0, 0)` leaks **`380 / 512` (`74.2 %`)** T-junction rays |
| `WL-M2` under-camera `blends` split (`wl_m2_under_camera_blend_bricks_never_route_to_opaque_fs_chunk`, PR #370 `I1`) | `0` under-camera `blends` bricks in `!band_ready` (`fs_chunk`) runs under `AsBuilt`, and `0` in `band_runs` (`Pass 2`) | Eye `[30, 0, 85]` over `town`: **`0 / 220`** under-camera `blends` bricks in `fs_chunk` (`220 / 220` in `fs_quad_band_ready`), **`0 / 220`** in `band_runs` (`BandMode::BandReadyOnly`) | Un-split `near_d < end && far_d > start` control misroutes **`220 / 220` (`100 %`)** (`180 / 220` under pre-fix half-brick margin) to `fs_chunk` |
| `WL-M2` L0 arrival/departure sealing (`wl_m2_l0_rate_capped_and_off_frame_neighbours_never_leave_unsealed_walls`) | `0` drawn L0 chunks with `around[f] == true` when neighbour `nb` is undrawn across rate-capped (`most = 2`), wave-staged, and ring-shift steps | **`0`** unbacked culled walls across all steps; wave staging holds `A` until `B` arrives and promotes `[A, B]` atomically | Pre-fix `near_keys` culling leaves `1` unbacked wall on arrival; `truncate(2)` leaves `2` unbacked walls on departure |
| `WL-M2` `16.8` subpixel T-junction skirt (`wl_m2_tangential_pad_seals_16_8_subpixel_t_junctions_across_lod_step`) | Bit-exact `vs_quad == vs_chunk` padded positions across all 6 faces; `0` leaked `16.8` subpixel probes across `L1 \| L0` seam (`eye.x == 0` & `416`-cell ring) | **`0`-ULP** `vs_quad == vs_chunk` parity; **`0`** leaked `16.8` subpixel T-junction probes | Unpadded (`pad = 0.0`) `16.8` fixed-point rasterisation leaks subpixel T-junction cracks (`> 0`) |
| `WL-M3` exact coarse `Brick::cells` (`wl_m3_coarse_bricks_preserve_exact_per_cell_materials_and_subblock_control_smears`) | `0.0 %` per-cell mismatch vs `Solid::cover` oracle across `L1, L2, L3`; octree leaf compression | **`0` mismatches (`0.0 %`)** across `2,939,584` L1 (`381,630` leaves, `7.70×`), `399,744` L2 (`105,800` leaves, `3.78×`) and `55,156` L3 (`20,870` leaves, `2.64×`) occupied cells | `4×4×4` (`8³`-cell) sub-block table smears **`16.6 %`** of L1, **`23.7 %`** of L2 and **`35.6 %`** of L3 exposed faces (`>= 15 %`) |
| `WL-M3` coarse greedy quads (`wl_m3_coarse_greedy_quads_match_per_cell_reference_without_subblock_smear`) | `0.0 %` unit-face material mismatch vs `greedy_mesh_by_cells` on `L1..L3` | **`0` wrong unit faces (`0.0 %`)** across `56,764` L1, `31,436` L2 and `7,124` L3 unit faces | `8³` sub-block table smears **`24.2 %`** of L1, **`23.5 %`** of L2 and **`30.1 %`** of L3 greedy unit faces (`>= 15 %`) |
| `WL-M2` & `WL-M3` GPU (`gpu_wl_m2_wl_m3_unified_lod_quads_and_exact_coarse_materials` + `gpu_no_lines_at_the_bricks_edges_grazing`) | `Face::Back`, 6-axis `L0..L2` `vs_quad == per_chunk == by_cells`, `0` LOD-step depth holes, `0` grazing lines at `3°–5°`, `0` L2 smeared px | Ready for GPU verification in `wt-verify` | `cw_negative_faces` culls `West/South/Bottom`; `cull_against_undrawn_resident` leaks depth holes; `buried_faces_drawn` draws lines; `smear_coarse_subblock_materials` smears `>= 15 %` L2 px |

## GPU Tests for Coordinator Verification

- `cargo nextest run -p cav-render --test gpu_world gpu_wl_m2_wl_m3_unified_lod_quads_and_exact_coarse_materials`
- `cargo nextest run -p cav --test gpu_flicker gpu_no_lines_at_the_bricks_edges_grazing`
- Regression checks across unified world rendering, seams, stand-ins, culling and flights:
  - `cargo nextest run -p cav-render --test gpu_world`
  - `cargo nextest run -p cav --test gpu_one_buffer`
  - `cargo nextest run -p cav --test gpu_flicker`
  - `cargo nextest run -p cav --test gpu_streaming`
  - `cargo nextest run -p cav --test gpu_holes`

## PR #370 verifier fixes (seam-hole count, control C)

`gpu_wl_m2_wl_m3` failed on the build PC at `22bf4bbb`: control B leaked 0 holes (the open-sky fill hid
them) and control C smeared 0 %. Fixed in the test and its scene, not the renderer (details and the CPU
measurement of why control C was vacuous: `docs/slices/S25.md` §7.45, "verifier fixes").

- Holes: `depth_holes` against the same area drawn wholly at L0; no flood fill, no enclosure test.
  Control B and a missing skirt are caught; the counter's own control is
  `wl_m2_the_hole_counter_sees_what_an_open_sky_fill_hid`.
- Control C: a stripe wall (`smear_wall_spec`) whose every sub-block mixes two materials; checked on the
  CPU by `wl_m3_the_smear_wall_shows_a_smear_and_the_exact_bricks_do_not`.
- Skirt guards: `set_corner_bits` shared by `make_buffers` and the test; `TANGENT_PAD` checked against
  the WGSL literal.

### GPU tests the owner's PC must run for this fix
- `cargo nextest run -p cav-render --test gpu_world --run-ignored all gpu_wl_m2_wl_m3` (the one that
  failed; expect watertight arms 0, control B > 0, control C: >= 12 stripe edges exact, <= 2 smeared,
  >= 30 % differing).
- Then the whole `cargo nextest run -p cav-render --test gpu_world` and `cargo xtask gpu`.
- If the watertight arms now show holes, that is a real hole the old counter hid: report the count and the
  view; do not widen the 1 % threshold.
