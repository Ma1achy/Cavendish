# Performance & Lighting Note: Unified Rig Batching (`1,378 -> 1`), Dynamic Tree Lighting Parity, Forest Sway Calibration & Screen-Pixel Distance LODs

This note documents the lossless rendering, lighting parity, sway calibration, and distance-LOD upgrades implemented on `feat/rig-batch-lighting-and-sway` (`docs/perf/feat-rig-batch-lighting-sway.md`), preserving Core WebGPU compliance, close-up voxel detail, shadow accuracy, and `1e-12` physical dynamics.

---

## 1. Unified Single-Draw Rig Batching (`1,378` -> `1` Draw Call)

- **Files:** `crates/cav-render/src/rig.rs`, `crates/cav-render/src/rig.wgsl`, `crates/cav-render/src/renderer.rs`
- **Previous behaviour:** `RigGpu::prepare_frame_buffers` sorted instances by `mesh_id` and emitted one `RigDrawBatch` per unique bone mesh. On `alpine-valley` (26 articulated unique-seed `BodySpec` trees, `1,392` bone instances across `1,378` unique bone meshes), `draw_rig_batches` issued **`1,378` separate `pass.draw(...)` calls** per frame, burning substantial CPU submission time.
- **Change:**
  - Added `@group(0) @binding(4) var<storage, read> rig_quad_refs: array<vec2<u32>>` (`[quad_index, instance_index]` pairs per active quad) in `rig.wgsl` and `RigGpuBuffers::quad_refs` in `rig.rs`.
  - `vs_rig` indexes `ref = rig_quad_refs[vertex_index / 6u]`, loads `quad = rig_quads[ref.x]` and `inst = rig_instances[ref.y]`, and expands each quad directly in vertex shader space (`buffers: &[]`, `first_instance == 0`) so all rig instances across all meshes render in **1 single `pass.draw(0..rig.vertex_count, 0..1)`**.
  - Added topology-change caching (`uploaded_quad_refs_gen`, `uploaded_quad_refs_mesh_ids`) in `RigGpu::build_quad_refs_if_dirty`: steady-state swaying frames upload **0 bytes of `rig_quad_refs`**, streaming only `rig_instances` transforms and the compact `GpuRigWind` uniform.

---

## 2. Dynamic Tree / Rig Lighting Parity (`rig.wgsl`)

- **Files:** `crates/cav-render/src/rig.wgsl`, `crates/cav-render/src/scene.rs`, `crates/cav-render/src/rig.rs`, `crates/cav-render/src/sun_shadow.wgsl`, `crates/cav-render/src/world_render.wgsl`, `crates/cav-render/src/world.rs`, `xtask/src/web.rs`
- **Changes:**
  - **Zero-VRAM Per-Vertex Voxel AO (`scene.rs` + `rig.rs` + `rig.wgsl`):** When meshing local bone voxel grids (`build_rig_bone_local_mesh`), `greedy_mesh_blocks(..., compute_ao = true)` evaluates exact 4-corner voxel ambient occlusion (`ao::vertex_occlusion`), preserves equal-AO greedy merge invariants (`ao::constant_along_u` / `constant_along_v`), packs the 4×2-bit AO byte into bits `8..15` of `GpuRigQuad.coords[3]`, flips quad diagonals according to AO anisotropy (`rig_ao_flips`), and evaluates the same curved AO factor in `fs_rig` when `look.ambient_occlusion` is active.
  - **`LightVolume` 3-Lobe Emissive Lighting (`@group(1)`):** Bound world `light_layout()` / `light_dummy` to `RigPipelines` and evaluated `light_irradiance_3` (`rig_light_irradiance_3`) in `fs_rig`, illuminating dynamic articulated trees beside lanterns and glowing windows at night identically to voxel chunks.
  - **Sun & Cloud Shadow Reception (`@group(3)`):** Parameterised `sun_shadow_visibility_from_eye(pos, normal, cell_m, eye_xyz)` in `sun_shadow.wgsl` (shared with `world_render.wgsl`), bound `sun_shadow_layout()` + `clouds_shadow.wgsl` (`cloud_shadow_visibility`) to `@group(3)`, and multiplied direct solar irradiance cleanly while preserving emissive/ambient light and keeping data/flat/x-ray/paper looks unshaded.
  - Registered all shared WGSL fragments (`rig.wgsl`, `tone.wgsl`, `light_fetch.wgsl`, `aerial.wgsl`, `sun_shadow.wgsl`, `clouds_shadow.wgsl`) in `rig::render_source()` and `xtask/src/web.rs::WGSL_MODULES`.

---

## 3. Static Forest Foliage & Grass Sway Recalibration

- **Files:** `scenes/library/alpine-valley.ron`, `scenes/library/aegean-village.ron`, `scenes/library/tree-arboretum.ron`, `scenes/library/lighting-plaza.ron`
- **Root cause:** `canonical_sway_rules` inherits the first `SwayKind::Foliage` (and first `Grass`) rule onto sibling materials of that class; earlier library scenes authored small amplitudes (`0.05..0.08 m`) paired with large `height_scale_m` (`10..18 m`), yielding only ~`3–5 mm` motion across static LOD trees.
- **Change:** Recalibrated `Foliage` (`amplitude_m: 0.32..0.44`, `height_scale_m: 6.0..7.5`, `frequency_hz: 0.52..0.58`, `wavenumber_rad_per_m: 0.075..0.085`, `flutter_amplitude_m: 0.045..0.065`, `fade_distance_m: 200..220 m`) and `Grass` (`amplitude_m: 0.14..0.15`, matching `sway-garden.ron`), producing visible `10–25 cm` forest canopy sway across static LOD trees while staying strictly below the `1 + L <= 1.25` LOD swap Lipschitz threshold (`vsw_7_library_forest_foliage_sway_is_visible_and_lipschitz_safe`).

---

## 4. Screen-Pixel-Error Distance LODs for Articulated Trees (`L0` / `L1` / `L2`)

- **Files:** `crates/cav-render/src/rig.rs`, `crates/cav-render/src/scene.rs`, `crates/cav-render/src/renderer.rs`
- **Changes:**
  - Added `lod_shift` (`0` full-res `L0`, `1` 2× coarser `L1`, `2` 4× coarser `L2`) to `build_rig_bone_local_mesh` using dominant-material consolidation per coarse voxel cell (`coarse_cells` scratch buffer in `BodyMesherScratch`).
  - Added `RigLod` + `select_rig_lod` with hysteresis (`L0 -> L1` below `1.2 px`, `L1 -> L0` above `1.5 px`; `L1 -> L2` below `0.45 px`, `L2 -> L1` above `0.60 px`), keeping `complete == true` renders (`draw_complete` / `cav render` / figures) at exact full-resolution `L0` while enabling smooth automatic LOD selection during interactive camera movement.

---

## 5. Paired `--release` CPU Benchmark (`alpine-valley`)

Command executed via `cargo-s25.ps1`:

```powershell
cargo test --release -p cav-render --lib rig::tests::bench_alpine_valley_rig_batch_and_lod -- --ignored --nocapture
```

Results across `60` warm frames (`26` articulated unique-seed `BodySpec` trees, `1,392` bone instances, `1,378` unique `L0` bone meshes):

| Metric / Camera View | Legacy (`L0` per-mesh batching) | Batched + LOD (`feat/rig-batch-lighting-and-sway`) | Delta |
|---|---:|---:|---|
| GPU draw calls (`alpine-valley`) | `1,378` batches | **`1` draw call** | **`-99.93%` (`1,378×` fewer draws)** |
| Close hero view (`L0`, `[26, 0, 0]`) | `159,035` quads | `159,035` quads (`1.348 ms` CPU prepare) | Lossless `L0` close-up |
| Valley overview (`240 m`, `focal_px=1304`, `[18, 8, 0]`) | `159,035` quads | `126,414` quads (`1.370 ms` CPU prepare) | **`-20.5%` quads** |
| Distant panorama (`420 m`, `focal_px=869`, `[0, 18, 8]`) | `159,035` quads | `41,576` quads (`1.361 ms` CPU prepare) | **`-73.9%` quads (`3.83×` fewer)** |

---

## 6. Verification Scope

- Unit suites verified CPU-only (`cargo nextest run`, Naga WebGPU Core WGSL validation, AO bit-parity against `world::ao_mesh::Padded`, unified 1-draw batching + topology caching, `RigLod` hysteresis + distance reduction, and library sway Lipschitz bounds).
- Hardware GPU suites (`gpu_instanced_rigs`, `gpu_sway`, `gpu_sway_nopop`, `gpu_ao`) compiled cleanly via `--no-run` and are deferred to hardware coordinator execution.
