# TASK-S25-51: 64-quad cluster compaction and Two-Phase Reversed-Z Hi-Z GPU occlusion culling — Pre-registration & Report

> **Strict Pre-registration Notice:** Section 1 below was committed alone in its own commit **before** any engine, core, sim, render, CLI, shader, or test change for `TASK-S25-51`, and MUST NEVER be altered afterwards. Any adjustments or findings discovered during implementation or GPU measurement belong solely in Section 2+.

---

## 1. Pre-registered pass criteria

All criteria target full compatibility with the unified world renderer (`QuadArena` for `L0..L3`, `SurfaceArena` with CDLOD geomorph for `L4+`, hardware `Face::Back` culling, `0` world `discard` tokens, `0` `@builtin(frag_depth)` tokens, and no-op stencil state under `LT-8`), core WebGPU (`wasm32-unknown-unknown`) limits (`<= 8` storage buffers per shader stage, unfilterable `R32Float` bound with `TextureSampleType::Float { filterable: false }` and `textureLoad` only, no desktop-only features), and zero weakening of MSAA, shadow fidelity, resolution, visuals, or `1e-12` physics accuracy.

### 1.1 `WL-O1`: 64-quad cluster compaction & zero binary-search loads (`docs/research/world-lod-and-town.md` §4.2, §6)

1. **Cluster compaction & `O(1)` lookup (`cav_render::world::tests::wl_o1_world_shaders_use_cluster_compaction_with_zero_binary_search`):**
   - `world_cull.wgsl` compacts frustum- and Hi-Z-visible 64-quad clusters (`384` vertices per cluster) and 64-triangle smooth surface clusters (`192` vertices per cluster) into `compact_indirect` (`draw_indirect`) and `visible_clusters`.
   - `world_render.wgsl` (`vs_quad` and `vs_surface`) performs `O(1)` lookup into `visible_clusters` with `0` binary-search loops or storage-buffer search loads.
   - **Paired failing control:** a shader fragment using a binary search loop (`while` / `(lo + hi) / 2u`) is flagged by the source check.

2. **Vertex reduction & zero vertices for culled slots (`crates/cav-render/tests/gpu_world.rs :: gpu_wl_o1_cluster_compaction_cuts_vs_quad_vertices`):**
   - On a world draw where most chunks lie outside the frustum or behind occluders, `vs_quad` launches strictly `384 * visible_quad_clusters` vertices (`0` vertices for culled slots), achieving a **`>= 10×`** vertex reduction relative to full-arena `pass.draw(6 * start..6 * end, 0..1)`.
   - **Paired failing control:** full-arena `pass.draw` launches vertices across every resident slot (including frustum-culled slots) and fails the `>= 10×` reduction and zero-culled-vertex checks.

### 1.2 Unfilterable `R32Float` Min-Depth Hi-Z Pyramid (`textureLoad` only, odd-mip border handling)

1. **Conservative MSAA min-depth resolve & odd-mip pyramid dimensions (`cav_render::world::tests::hiz_odd_mip_dimensions_and_conservative_downsample_cover_every_texel`):**
   - Mip `0` resolves the scene Reversed-Z depth attachment via conservative `min` across all MSAA samples (`textureLoad` on `texture_depth_multisampled_2d` when `samples > 1`, or `texture_depth_2d` at `samples == 1`).
   - Mip chain dimensions follow `next(w) = (w / 2).max(1)` up to `mip_count = max(w, h).ilog2() + 1`.
   - Each downsample step `k -> k+1` reduces `3` texels along any odd source axis (`2×2`, `3×2`, `2×3`, or `3×3` conservative `min`) at the border texel so **zero** far-depth border texels are ever dropped, and the CPU reference twin matches the WGSL kernel across even, odd, prime, and `1`-pixel edge dimensions.

2. **Conservative mip selection (`cav_render::world::tests::hiz_mip_selection_covers_aabb_within_two_by_two_texels`):**
   - Selecting `mip = clamp(ceil_log2(max(p1.x - p0.x, p1.y - p0.y)), 0, max_mip)` and sampling `min(p >> mip, mip_size - 1)` covers **100%** of the projected screen AABB's mip-`0` texels within at most a **`2×2`** texel footprint (`<= 4` `textureLoad` calls).
   - **Paired failing control:** naive `2×2` downsampling without odd-axis border reduction drops edge far-depth texels (`0.0` sky / deeper background), and `uv * mip_size` indexing misses interior texels on odd dimensions.

3. **Core WebGPU Naga shader validation (`cav_render::world::tests::hiz_wgsl_shaders_validate_with_naga_and_avoid_filterable_samplers`):**
   - `world_cull.wgsl`, `world_hiz.wgsl`, `depth_resolve.wgsl`, and `world_render.wgsl` validate cleanly under `naga`, contain zero filtering samplers on `r32float` textures, and bind `<= 8` storage buffers per compute/render stage.

### 1.3 `WL-O2`: Two-Phase Reversed-Z Hi-Z GPU occlusion culling & multi-viewport safety

1. **Two-Phase culling, bypasses, and multi-camera safety:**
   - **Phase-1 Bypass:** A frustum-visible slot bypasses Hi-Z rejection (is marked Phase-1 visible) whenever `!prev_hiz_valid` (frame 0, pane resize, world change, projection change, or camera cut), whenever any corner of its expanded AABB (`4.0 * cell` for `level >= 1`, sway padding for `level == 0`) has `clip.w <= prev_near` (or `clip.w - clip.z <= 0.0`), or whenever its projected `prev_view_proj` UV bounding box extends outside `[0, 1]^2`.
   - **Phase-1 Draw & Hi-Z Build:** Phase-1 visible clusters render into Pass 1a (`LoadOp::Clear`), then mip `0` depth resolve and the full Hi-Z mip pyramid are built from Pass 1a's depth buffer.
   - **Phase-2 Rescue & Final Hi-Z Refresh:** `cs_cull_phase2` re-tests ONLY Phase-1 Hi-Z-rejected slots against the current-frame Phase-1 Hi-Z pyramid using `curr_view_proj` (also rescuing any slot whose expanded AABB straddles the current near plane); rescued clusters draw in Pass 1b (`LoadOp::Load` on colour and depth), after which the final depth resolve and Hi-Z pyramid update for next frame (and downstream clouds/haze/rain/HDR passes).
   - **Multi-viewport / multi-camera isolation:** Each `PaneTarget` owns its own Hi-Z mip pyramid and history (`renderer_id`, `world_id`, `projection`, `prev_view_proj`, `prev_origin`, `prev_near`, `valid`), transforming `prev_view_proj` into `curr_origin`-relative space in `f64` on CPU so multiple panes never corrupt one another's history.

2. **`>= 40%` occluded-slot cull rate, `G1 == 0` holes, and paired failing controls:**
   - **GPU occlusion + rescue suite (`crates/cav-render/tests/gpu_world.rs :: gpu_wl_o2_two_phase_hiz_culls_occluded_town_and_rescues_disocclusions`):**
     - On an occluded 3D scene (`town` with foreground occluders concealing subterranean/interior/back-block slots), Two-Phase Hi-Z culls **`>= 40%`** of frustum-visible occluded slots (`occluded_culled_slots / frustum_visible_slots >= 0.40` via GPU `compact_indirect` telemetry) with **`0` pixel holes** and **`0` depth holes**, rescues newly disoccluded slots via Phase 2 (`phase2_rescued_slots > 0`) on sudden camera pan/rotation with **`0` holes**, preserves multi-pane isolation across two `PaneTarget`s, and maintains `behind_near_bypass` on near-plane-straddling clusters.
     - **Paired failing control 1 (1-phase Hi-Z):** disabling Phase-2 rescue (`hiz_disable_phase2_rescue = true`) leaves measurable disocclusion holes (`> 0` pixel/depth holes) on sudden camera pan/spin.
     - **Paired failing control 2 (no behind-near bypass):** disabling behind-near bypass (`hiz_disable_behind_near_bypass = true`) wrongly rejects near-plane-straddling clusters in Phase 1 (and leaves holes when Phase 2 is off).
   - **Full flight hole suite (`crates/cav/tests/gpu_holes.rs`):** `low`, `high`, `spin`, `dive`, and `dive_turn` flights on `town` pass with **`0` pixel holes** and **`0` partition defects** with Two-Phase Hi-Z active.

### 1.4 Build, WebGPU, profiler parity & bookkeeping

- `cargo check --workspace --tests` and `cargo check --target wasm32-unknown-unknown -p cav-app` succeed with zero warnings.
- Zero uncatalogued `cav_prof::span!` macros (`PR-P4`); `gpu_time.rs` (`PR-G1`–`PR-G3`) pass-count and dispatch-count invariants remain exact.
- `plan/tasks.yaml` marks `TASK-S25-51` as `status: done`, `xtask/floors.txt` reflects any verified `quick` test delta, and Section 2 of this report records the implementation summary and observed non-GPU test results.

---

## 2. Implementation summary & verification

Pre-registration commit (§1): `452c8c7a7714e135fc3d1cc18d55f16ab8122102` (`452c8c7a`), unmodified after creation.

### 2.1 Key changes

- **Unfilterable `R32Float` Hi-Z compute mip-0 resolve & downsample kernel (`crates/cav-render/src/world_hiz.wgsl`, `xtask/src/web.rs`):** Added `cs_hiz_resolve_msaa` (reading `texture_depth_multisampled_2d` via `textureNumSamples` + `textureLoad`) and `cs_hiz_resolve_single` (reading `texture_depth_2d` via `textureLoad`), writing conservative `min`-depth directly into mip `0` via `textureStore`, followed by `cs_hiz_downsample` (`@workgroup_size(8, 8)`) with zero filtering samplers. When source width or height is odd (`(src_size & 1u) != 0u`), the border thread conservatively reduces `3` texels along the odd axis (`2×2`, `3×2`, `2×3`, or `3×3`) so zero far-depth border texels are dropped. Registered `("world_hiz", &["world_hiz.wgsl"])` in `WGSL_MODULES` in `xtask/src/web.rs`.
- **Two-Phase Reversed-Z Hi-Z culling in compute (`crates/cav-render/src/world_cull.wgsl`, `crates/cav-render/src/world.rs`):**
  - Expanded `CullUniform` / `struct Cull` with `prev_view_proj`, `curr_view_proj`, `prev_hiz`, `curr_hiz` (`HIZ_FLAG_ENABLE`, `HIZ_FLAG_BEHIND_NEAR_BYPASS`, `HIZ_FLAG_OFFSCREEN_BYPASS`, `HIZ_FLAG_ORTHO`), and `hiz_params` (`prev_near`, `curr_near`, `HIZ_SCREEN_PAD_PX = 1.5`), binding the pyramid at `@group(2) @binding(0) var hiz_tex: texture_2d<f32>;`.
  - Shared `slot_cull_pad(i, slot)` reads `slot.hi_pad.w` sway padding for all `QuadArena` draws (`i < cull.counts.z`, both `L0` chunks and fallback `level >= 1` bricks) and applies `max(margin, sway_pad)` (matching CPU `visible_inflated`) without misinterpreting `SurfaceArena`'s `vert_base` bits in `hi_pad.w`.
  - `WorldGpu::upload_frame_buffers` writes `p.cull_uniform` once per frame (via `build_cull_uniform` and `prepare_list_with_hiz` / `prepare_handover_with_hiz`) so `gpu.bytes_uploaded` counts `CullUniform` once with zero duplicate writes.
  - To stay within core WebGPU's `8` storage-buffer per-stage limit without allocating a 9th buffer, Phase-2 candidate and occluded flags reuse the upper bits of `draw_clusters[i]` (`CLUSTER_P2_CAND_BIT = 0x80000000u`, `CLUSTER_P2_CULLED_BIT = 0x40000000u`), while dual prefix counts pack into `wg_vis` (`16`-bit lanes per 256-thread workgroup).
  - Phase 1 (`cs_cull`) runs frustum culling plus conservative `hiz_box_occluded` against previous-frame Hi-Z (`prev_view_proj` shifted into `curr_origin`-relative space in `f64` via `shift_view_proj_to_origin`), bypassing Hi-Z rejection on cold history (`!prev_hiz_valid`), near-plane straddling (`clip.w <= near`), or off-screen UV extents (`[0, 1]^2`). Frustum-visible occluded draws are queued as Phase-2 candidates with `indirect[i].instance_count = 0u`.
  - Phase 2 (`encode_cull_phase2_in_pass` running `cs_cull_phase2` + `cs_scan_draws_phase2` + `cs_scatter_clusters`) re-tests only Phase-2 candidates against the current-frame Phase-1 Hi-Z pyramid (`curr_view_proj`, honouring `HIZ_FLAG_BEHIND_NEAR_BYPASS`), restoring `indirect[i].instance_count = 1u` (preserving `emitter_splat` parity) and compacting rescued `64`-item clusters for Pass 1b. Telemetry (`frustum_visible_slots`, `phase1_hiz_culled_slots`, `phase2_rescued_slots`, `phase1_clusters`, `phase2_clusters`) writes into `compact_indirect[24..30]`, exposed via `WorldGpu::read_hiz_cull_stats`.
  - Multi-pane coarse brick sealing stability (`WorldGpu::ensure_coarse_brick` & `prepare_handover_with_hiz`): skip `far_keys` re-meshing of already-uploaded `GpuBrick`s before `Handover::step` (mirroring `self.surfaces`) and keep shared coarse brick boundary faces open (`other_pane_needs_open`) whenever another active pane draws `key` without drawing neighbour `nb`, preventing alternating-altitude re-mesh ping-pong (`gpu_holes::gpu_drawn_partition_across_two_panes_at_different_altitudes`).
  - Added pure CPU reference twins and helpers (`hiz_mip_count`, `hiz_mip_size`, `hiz_downsample_cpu`, `hiz_select_mip_and_footprint`, `shift_view_proj_to_origin`) plus test-only failing-control toggles on `WorldGpu` (`hiz_culling_disabled`, `hiz_disable_phase2_rescue`, `hiz_disable_behind_near_bypass`, `hiz_disable_offscreen_bypass`, preserved across `reset_for_world`).
- **Per-pane Hi-Z pyramid & Two-Phase draw orchestration (`crates/cav-render/src/renderer.rs`, `crates/cav/tests/gpu_time.rs`):**
  - Allocated mip-chained `R32Float` depth targets per `PaneTarget` (`mip_level_count = hiz_mip_count(size)`, `STORAGE_BINDING | TEXTURE_BINDING | RENDER_ATTACHMENT | COPY_SRC`, mip `0` for `resolved_depth_view`, full mip view for `cs_cull`/`cs_cull_phase2`, per-mip `TextureView`s for `encode_hiz_pyramid_and_cull`).
  - Added per-`PaneTarget` `HizHistory` keyed by `Renderer.id`, `world_id`, `projection`, distance threshold (`<= 1000.0 m`), and forward dot product (`>= 0.0`) so multi-viewport renders and camera cuts never mix Hi-Z history across panes.
  - Gated `want_world_hiz` on `world_draw.is_some_and(WorldDraw::has_items)` (skipping `depth_resolve`, `encode_hiz_pyramid_and_cull`, `hiz_cull_bg`, and `h.valid` on empty worlds), skipped `hiz_cull_bg` lookup unless `want_world_hiz && prev_hiz_valid`, and skipped end-of-frame Hi-Z rebuild (`build_next_hiz = false`) on one-shot headless helpers (`render_rgba`, `render_png`, `render_depth`, `render_rgba_hdr_only`).
  - Folded mip-0 compute depth resolve + downsample + Phase-2 cull into `"gpu.hiz_phase1"`, and final mip-0 compute resolve + downsample into `"gpu.hiz"`, keeping MSAA colour & stencil stored across Pass 1a (`"gpu.scene"`) -> Pass 1b (`"gpu.scene_phase2"`, `LoadOp::Load` on colour/depth/stencil, resolving MSAA once on the display route). Updated `gpu.*` counters and `gpu_time.rs` (`SIZE = [1280, 720]` for `PR-G2`, `"gpu.cull" | "gpu.cull_phase2" | "gpu.hiz" | "gpu.hiz_phase1"` in `ring_counts` for `PR-G3`).
- **Tests, floors & task metadata:**
  - Added `5` CPU unit tests in `crates/cav-render/src/world.rs`: `wl_o1_world_shaders_use_cluster_compaction_with_zero_binary_search`, `hiz_odd_mip_dimensions_and_conservative_downsample_cover_every_texel`, `hiz_mip_selection_covers_aabb_within_two_by_two_texels`, `hiz_shift_view_proj_matches_previous_camera_origin`, and `hiz_wgsl_shaders_validate_with_naga_and_avoid_filterable_samplers`.
  - Added `2` GPU integration tests in `crates/cav-render/tests/gpu_world.rs`: `gpu_wl_o1_cluster_compaction_cuts_vs_quad_vertices` (end-to-end indirect `RenderPass` execution covering both `QuadArena` `384`-vert and `SurfaceArena` `192`-vert cluster compaction vs full-arena control, using Morton keys in test slab helpers) and `gpu_wl_o2_two_phase_hiz_culls_occluded_town_and_rescues_disocclusions` (`127×75` odd-mip GPU-vs-CPU parity at both `1×` and `4×` MSAA, `>= 40%` occluded cull on `4×` MSAA + real `cav_sim::load("town")` cut-down `±50 m` occlusion check with byte-identical colour vs frustum-only reference, Phase-2 disocclusion rescue + `1`-phase control, unconfounded `behind_near_bypass` control, unconfounded `offscreen_bypass` control, and two-`PaneTarget` isolation).
  - Updated `xtask/floors.txt` (`quick` baseline and `gpu 232 -> 234`) and `plan/tasks.yaml` (`TASK-S25-51` marked `status: done`).

### 2.2 Observed verification results (`cargo-s25.ps1` after final source edit)

1. `cargo fmt --all -- --check`: **passed** (exit `0`).
2. `cargo clippy --workspace --all-targets -- -D warnings`: **passed** in `1m 02s` (`0` warnings, `0` errors).
3. `cargo check --target wasm32-unknown-unknown -p cav-app`: **passed** in `24.39 s` (`0` warnings).
4. `cargo nextest run -p cav-render --lib`: **`229` passed (`1` slow), `4` skipped** in `60.600 s`, including all `5` new `TASK-S25-51` unit tests.
5. `cargo nextest run -p xtask`: **`73` passed, `0` skipped** in `13.506 s`.
6. Targeted **GTX 1660 SUPER** GPU tests (`-j 1`):
   - `cav-render::gpu_world -E 'test(gpu_wl_o)'`: **`2/2` passed** in `7.252 s` (`gpu_wl_o1_cluster_compaction_cuts_vs_quad_vertices` `2.716 s`, `gpu_wl_o2_two_phase_hiz_culls_occluded_town_and_rescues_disocclusions` `4.535 s`).
   - `cav::gpu_time`: **`4/4` passed** in `12.812 s`:
     - `gpu_counters_equal_across_runs_and_the_rings_own_count` (`4.225 s`): `PR-G3` matched `38` passes and `23` dispatches (`gpu.blocking_polls = 0`, `gpu.bytes_uploaded = 2275976`, `gpu.draw_calls = 30`, `gpu.indirect_draws = 30`).
     - `gpu_pipeline_statistics_are_opt_in_and_count_the_scene_pass` (`1.973 s`): `1096238` fragment, `149760` vertex invocations.
     - `gpu_scopes_sum_to_the_frame` (`3.453 s`): **`PR-G2: median pass share 0.906 over 399 frames (without the scene pass 0.671); frame p50 0.559 ms`** at `1280×720`.
     - `gpu_timing_makes_no_blocking_poll_a_frame` (`3.160 s`): `PR-G1: 0` blocking polls across `120` frames (`119` results, `0` untimed).
   - `cav::gpu_holes -E 'test(gpu_drawn_partition_across_two_panes_at_different_altitudes)'`: **passed** in `2.309 s` (`1/1` passed, `45` filtered out).

### 2.3 Full coordinator GTX 1660 SUPER GPU suite

- `cargo nextest run -p cav-render --test gpu_world -p cav --test gpu_holes --test gpu_time -j 1` (after merging `origin/main` `7a32c4e7`, floor `quick 2318`, `gpu 234`): **`66` passed (`5` slow), `0` failed, `1` skipped** in `1457.486 s`:
  - `cav::gpu_holes`: **`45/45` passed** (all terrain and town `G1` low/high/spin/dive/circles/fast flights, two-pane alternating altitudes, `LT-6` skirts/geomorph/determinism, and all paired failing controls).
  - `cav::gpu_time`: **`4/4` passed** (`PR-G1`, `PR-G2`, `PR-G3`, pipeline statistics).
  - `cav-render::gpu_world`: **`17/17` passed** (`gpu_wl_o1`, `gpu_wl_o2`, `gpu_ring_seams_are_hidden`, `gpu_wl_m1`, `gpu_wl_m2_wl_m3`, `validation_gpu_lt10_rendered_switch`, `gpu_world_culling_matches_the_cpu`, and all neighbour/cap/brick tests).

