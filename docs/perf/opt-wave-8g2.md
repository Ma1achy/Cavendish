# Optimisation Wave 8G Part 2 — Steady-State GPU Shader & Geometry Pipeline Wins

All changes in Wave 8G Part 2 are **100% lossless** and strictly **core WebGPU compatible** (zero extensions such as `float32-filterable`, zero `read_write` storage textures, zero subgroups, zero `indirect-first-instance`, `<= 4` write-only storage textures per dispatch, `<= 8` storage buffers per shader stage, `<= 1.25 KiB` workgroup shared memory, and uniform `workgroupBarrier()`).

## Summary of Changes

1. **Multi-Mip Workgroup Hi-Z Pyramid Downsampler (11 -> 3 Downsample Dispatches) ([`world_hiz.wgsl`](../../crates/cav-render/src/world_hiz.wgsl), [`world_cull.wgsl`](../../crates/cav-render/src/world_cull.wgsl), [`world.rs`](../../crates/cav-render/src/world.rs), [`renderer.rs`](../../crates/cav-render/src/renderer.rs))**:
   - Replaced up to 10 serialized per-mip `cs_hiz_downsample` dispatches (20 across two-phase Hi-Z) with fused multi-mip compute entry points `cs_hiz_downsample_2`, `cs_hiz_downsample_3`, and `cs_hiz_downsample_4` (keeping `cs_hiz_downsample` for any 1-mip tail).
   - Uses two ping-pong `var<workgroup>` `f32` tiles (`wg_tile`: `256` `f32`s = `1024 B`; `wg_tile_b`: `64` `f32`s = `256 B`; **`1,280 B` total** `<= 4 KiB`), `<= 4` write-only `r32float` `texture_storage_2d` bindings per pass, and strictly uniform top-level `workgroupBarrier()`.
   - Handles odd border texels (`2×2`, `3×2`, `2×3`, `3×3` reduction) along right/bottom edges identically to [`hiz_downsample_cpu`](../../crates/cav-render/src/world.rs) by dispatching `(W_K, H_K, 1)` workgroups where border workgroups (`wg_id + 1 == W_K`) expand across any trailing odd width/height (`<= 15 × 15` first-mip local block).
   - Updated `world_cull.wgsl::write_scan_outputs` indirect dispatch args (`compact_indirect` slots `1..15`) and `PaneTarget::encode_hiz_pyramid_and_cull` so a `1920 × 1080` pyramid downsamples all 10 levels (`11` mips total) in **`3` dispatches (`4 + 4 + 2`)** instead of `10`.

2. **Precomputed `128 × 64` 2D RGB `aerial_transmittance` LUT ([`atmosphere.wgsl`](../../crates/cav-render/src/atmosphere.wgsl), [`atmosphere.rs`](../../crates/cav-render/src/atmosphere.rs), [`aerial.wgsl`](../../crates/cav-render/src/aerial.wgsl), [`aerial.rs`](../../crates/cav-render/src/aerial.rs), [`clouds_dome_composite.wgsl`](../../crates/cav-render/src/clouds_dome_composite.wgsl), [`sky.rs`](../../crates/cav-render/src/sky.rs))**:
   - Added compute pass 5 `cs_aerial_transmittance` in `AtmosphereGpu::rebuild_timed_with_lights` (executed only when atmosphere or observer altitude changes — **0 ms** on camera rotation) writing a `128 × 64` `Rgba32Float` (`131,072 B` = `128 KiB`) table of `T_rgb(log_d, dir_z)` with split-horizon zenith mapping (`0..31` = `[-1, 0]`, `32..63` = `[0, 1]`, `AERIAL_TRANS_K = 1.0`, `AERIAL_TRANS_MIN_D = 32.0 m`, `max_d >= 45,000.0 m`).
   - Replaced the per-fragment 4-step spherical ray march (`11 exp() + 4 sqrt() + loop`) in `aerial.wgsl::aerial_transmittance` (shared by `world_render.wgsl`, `rig.wgsl`, and `clouds_dome_composite.wgsl`) with a single core-WebGPU manual 4-tap `textureLoad` bilinear lookup (`0 exp`, `0 sqrt`, `0 loop`) bound at `@group(2) @binding(2)` (`Float { filterable: false }`), with a `1 × 1` white `(1, 1, 1, 1)` fallback texture in `AerialDummy`.
   - Replaced `log(d / min_d)` in `aerial_inscatter` and `dc_fast_aerial_inscatter` with `log2(d * inv_min_d) * aerial.depth.y`, and replaced `base * sqrt(base)` in `height_fog_phase_cs` with `(base * base) * inverseSqrt(base)`.

3. **Indexed 4-Vertex Quad Pulling (`vs_quad` & `vs_rig`) & `2.25 KiB` `vc_smooth_noise3` Lattice Table ([`world_render.wgsl`](../../crates/cav-render/src/world_render.wgsl), [`world_cull.wgsl`](../../crates/cav-render/src/world_cull.wgsl), [`world.rs`](../../crates/cav-render/src/world.rs), [`rig.wgsl`](../../crates/cav-render/src/rig.wgsl), [`rig.rs`](../../crates/cav-render/src/rig.rs), [`voxel_colour.wgsl`](../../crates/cav-render/src/voxel_colour.wgsl), [`ao.rs`](../../crates/cav-render/src/ao.rs))**:
   - Switched both `vs_quad` (opaque chunks & LOD bricks) and `vs_rig` (articulated instanced rigs) from 6 non-indexed vertices/quad to **4 vertices/quad** (-33% vertex shader invocations per quad) using one static **`768 B`** `Uint16` cluster index buffer (`quad_cluster_index_array()`, `[0,1,2, 0,2,3, ...]` for 64 quads) with `draw_indexed_indirect` (20-byte `DrawIndexedIndirectArgs` with `first_instance == 0` and `base_vertex = n_chunk_c * 256` for bricks) and `draw_indexed` for batched rig draws.
   - Preserved bit-exact outward CCW winding and AO diagonal flip across all 6 faces (`±x, ±y, ±z`) via `+1 mod 4` cyclic corner rotation prior to negative-axis `(y, x)` swap, and reused `out.clip` in `thin_face_offset` instead of re-projecting the current corner.
   - Replaced `8 × 288`-step per-vertex PCG hashing in `vc_gradient_tint` / `rig_vc_gradient_tint` with a precomputed `var<private>` `array<vec4<f32>, 144>` lattice table (`2,304 B`, **`0` extra bindings**, preserving `<= 8` storage buffers/stage and keeping `vs_piece`'s `@group(0)` uniform layout untouched).

4. **Bloom & HDR Final Interior Hardware-Bilinear Fast Path ([`bloom.wgsl`](../../crates/cav-render/src/bloom.wgsl), [`bloom.rs`](../../crates/cav-render/src/bloom.rs), [`hdr.wgsl`](../../crates/cav-render/src/hdr.wgsl), [`hdr.rs`](../../crates/cav-render/src/hdr.rs))**:
   - Bound a core-WebGPU `FilterMode::Linear` `ClampToEdge` sampler for `Rgba16Float` (`HDR_FORMAT`) `bloom_src` / `hdr_bloom`.
   - On strictly interior fragments (outer 2-texel pane margin excluded, `!clamp_edge`, `thr == 0.0`):
     - `fs_bloom_down`: **`36` `textureLoad` -> `13` `textureSampleLevel`** exact dyadic `0.5`-texel `box2x2` taps (both standard and Karis paths).
     - `fs_bloom_up` & `hdr_bloom_tent_up`: **`16` `textureLoad` -> `9` `textureSampleLevel`** exact `{0.25, 0.75}` subtexel `3×3` tent taps.
   - Retains the exact `textureLoad` zero-outside path on the 2-texel border and under `ClampToEdge` / `HardThreshold1` test controls so `T-BLM1`..`T-BLM3` energy conservation stays bit-accurate.

## Paired CPU Verification & Core WebGPU Checks

| Check / Test | Scope Verified |
|---|---|
| `hiz_multimip_wgsl_validates_in_naga_and_matches_cpu_downsample_on_odd_sizes` | Naga `Capabilities::empty()` validation (`world_hiz.wgsl`, `world_cull.wgsl`), `<= 4` write-only storage textures, `1,280 B` workgroup memory, zero samplers, `<= 3` dispatches, bit-identical reduction vs `hiz_downsample_cpu` across `[1,1]..[320,180]`. |
| `aerial_transmittance_lut_matches_spherical_march_within_1e4` | `< 1e-4` linear RGB parity vs 4-step spherical march across `[1.75 m, 120 m, 2500 m]`, `[0..1600 m]`, `clear_50km` & `hillaire_default` (`< 5e-4` in `2.6 km` mist), `0 exp / 0 sqrt / 0 loop` in `aerial_transmittance`, `inverseSqrt` parity. |
| `indexed_quad_ao_rotation_and_negative_swap_match_winding_on_all_six_faces` | All `6` faces × `256` AO states outward CCW winding `+1.0` & exact diagonal cut; `384`-entry `u16` cluster indices; `<= 8` storage buffers in `world_render.wgsl` & `rig.wgsl`. |
| `vc_smooth_noise3_lattice_tables_are_bit_identical_in_world_and_rig` | Bit-identical `f32::to_bits()` match for all `576` `VC_LATTICE` and `RIG_VC_LATTICE` floats vs `lattice_hash` + `smooth_noise3`. |
| `bloom_interior_bilinear_matches_exact_cod13_and_tent9_and_validates_in_naga` | Naga `Capabilities::empty()` validation (`bloom.wgsl`, `hdr.wgsl`), `<= 1e-5` exact parity vs `down_cod13_f32` (normal & Karis) and `tent_upsample_pixel_f32` on even & odd panes, plus border fallback boundary check. |
| `every_shipped_wgsl_module_keeps_the_spec_s_operator_grammar` | WGSL §8.19 strict precedence compliance across all shipped shaders (`wgsl_grammar`). |
