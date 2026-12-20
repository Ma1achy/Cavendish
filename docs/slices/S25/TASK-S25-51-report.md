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
