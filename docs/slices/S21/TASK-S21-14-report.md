# TASK-S21-14: The Emissive Quality Ladder & Cheap Flood-Fill Tier (`T11`, `T15`) — Pre-registration & Report

> **Strict Pre-registration Notice:** Section 1 below was committed alone in its own commit **before** any Rust, WGSL, test, or metadata file of `TASK-S21-14` was created or modified, and MUST NEVER be altered afterwards. Any measurements, findings, or implementation notes belong solely in Section 2+.

Branch `task/TASK-S21-14`. Brief: `plan/tasks.yaml` (`TASK-S21-14`); `docs/research/emissive-light.md` (§§3.2, 3.4, 6, 8 `T11`, `T15`); `docs/research/emissive-light/REPORT.md`; `docs/research/emissive-light/emissive_audit.out.txt`.

---

## 1. Pre-registered pass criteria (committed before any engine or shader code)

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `EL-Q1` (`T15`) | Incremental two-queue BFS RGB flood-fill bit-identity | In `FloodFillVolume` (`cav_sim::world::light::flood`), running `100` deterministic seeded random edits—covering adding emitters, removing emitters, recolouring emitters across independent R/G/B channels, placing solid occluders, and removing solid occluders—produces a 3-channel integer light-level grid (`[u8; 3]` per cell) that is **bit-for-bit identical** (`0` differing cells across all `3` channels) to a fresh from-scratch BFS rebuild after every edit and at the end of the sequence. | **Control A (add-only queue without removal BFS):** skipping the removal queue when a lamp is removed or covered leaves non-zero ghost light in cells where the from-scratch rebuild is `0`. |
| `EL-Q2` (`T15`) | Flood-fill error statistics reproduced within `5 %` | Against the recorded audit (`docs/research/emissive-light.md` §0, §3.2; `emissive_audit.out.txt`) and the exact `LightScene` reference (`E_MIN = 2⁻¹⁰ · π`): **(a)** on an unobstructed single emitter (`level0 = 20, drop = 1`), the octahedral reach ratio `axis_reach / diagonal_reach` matches the recorded `1.828` (`1.83`) within `5 %` (`[1.737, 1.919]`), and the best-scaled RMS log error vs `1/r²` over `r ∈ [1, 12]` matches the recorded `0.369` within `5 %` (`[0.350, 0.388]`); **(b)** on the fixed benchmark scene against `LightScene`, the three T15 statistics—`octahedral_reach_ratio`, `lit_below_e_min_share` (share of flood-lit cells where reference irradiance is `< E_MIN`), and `mean_log2_error` (mean `|log2(E_flood / E_ref)|` over mutually lit cells)—are computed, recorded on the first run in `docs/validation/` and Section 2, and held within `5 %` of their recorded baseline values; **(c)** flood fill leaks through a 1-cell hole and around a corner as documented (`emissive_audit.out.txt` line 12). | **Control B (wrong step loss `drop = 2` instead of `1`):** halving reach per step alters the recorded octahedral reach ratio / lit-cell share / mean `log₂` error outside the `5 %` band. **Control C (`max`-combining / single-channel assumption):** two coloured emitters combined by `max` err up to `~49.8 %` vs linear channel addition. |
| `EL-Q3` | 5-rung emissive quality ladder (`LookSpec`, schema, widgets, backwards compatibility, `Data` look invariance) | `EmissiveQuality` (`Off`, `GlowOnly`, `FloodFill`, `LightVolume`, `TopK`) is wired into `LookSpec` (`emissive_quality: Option<EmissiveQuality>` defaulting to `None`, resolved with `emitter_light` so `LookSpec::data()` has `Off` and serialises to `"{}"`, `LookSpec::beauty()` has `LightVolume`, and legacy `LookSpec { emitter_light: true, .. }` / all existing `scenes/library/*.ron` and `scenes/dev/*.ron` parse, validate, and resolve to `LightVolume` unchanged). `LookSpec::layers()` lists every schema field (`every_field_of_the_record_is_a_layer` passes), `cav-app` provides a widget for every field (`every_schema_field_has_a_widget` passes), `ResolvedLook` disables emissive glow and lighting on `LookSpec::data()` and non-`Shaded` draw styles (`0 B` emissive light-volume VRAM on `Data` and `Off`), and `LookSpec` RON/JSON/path edits round-trip cleanly. | **Control:** omitting a row from `LookSpec::layers()` breaks `every_field_of_the_record_is_a_layer`; omitting `Data` / non-`Shaded` gating leaks glow or light-volume VRAM into `LookSpec::data()` or `DrawStyle::Flat`. |
| `EL-Q4` (`T11`) | GPU rendering & VRAM behaviour across all 5 rungs (`Off`, `GlowOnly`, `FloodFill`, `LightVolume`, `TopK`) | On the GPU (`WorldGpu` / `Renderer`): **(a)** `Off` allocates `0 B` of light-volume / flood-fill / top-K VRAM and renders emitting faces dark/unlit identical to `LookSpec::data()`; **(b)** `GlowOnly` allocates `0 B` of light-volume / flood-fill / top-K VRAM while emitting surfaces show linear `L_e` glow and neighbouring surfaces receive `0` emitter irradiance; **(c)** `FloodFill` uploads the CPU two-queue RGB flood-fill 3D `Rgba16Float` volume (`2.0 MiB` at `64³`, `0` compute dispatches, `0 B` shadow-window buffers), lights neighbouring surfaces, and removes ghost light cleanly when a lamp is removed; **(d)** `LightVolume` renders the full 3-level shadowed clipmap; **(e)** `TopK` runs `LightVolume` plus per-pixel shadowed top-K (`K = 2..=4`) emitters with `prev_view_proj` temporal accumulation, golden-ratio blue-noise jittered voxel shadow rays, and 3×3 spatial filtering under `TopKCaps` (native & web/phone per-frame caps, emitting a clear badge when capped/stepped down, and allocating `0 B` of top-K history VRAM on rungs `0..=3`). | **Controls:** (i) allocating light-volume or top-K buffers when `emissive_quality` is `Off` or `GlowOnly` fails the `0 B` VRAM assertion; (ii) skipping removal in `FloodFill` leaves ghost light on GPU readback/render after lamp removal; (iii) switching `TopK` caps off (`TopKControl::Uncapped`) exceeds the synthetic/low-budget per-frame cap where the capped path holds it and emits its badge. |
| `EL-Q5` | WGSL / WebGPU hygiene, `wasm32`, `cav-prof`, and workspace build | All new/modified WGSL passes `naga` validation, stays within core WebGPU limits (`<= 8` storage buffers per shader stage, bounded loops, `0` `discard` and `0` `frag_depth` in world render shaders), `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`, and non-GPU unit/integration tests (`cav-core`, `cav-sim`, `cav-render --lib`, `cav-engine`, `cav-app`, `xtask`) pass with zero `unsafe` and zero uncatalogued `cav_prof::span!` macros. | — |

---

## 2. Implementation summary & verification results

### 2.1 Architecture & changes implemented

- **CPU incremental two-queue RGB flood fill (`crates/cav-sim/src/world/light/flood.rs`, `crates/cav-sim/src/world/light/flood_tests.rs`, `crates/cav-render/src/light_flood.rs`):**
  - Implemented `FloodFillVolume` (3 independent `[u8; 3]` light channels, standard `max_level = 15`, `drop_per_step = 1`, `det_pow_f64` for `0.8^(max_level - lvl)` without platform `f64::powi`, range `assert!` in `idx`), with `apply_edits` executing the remove-then-add two-queue BFS (`remove_q` followed by `add_q`) plus `add_only_control: bool` as the paired failing control (`T15`).
  - Added GPU upload wrapper `FloodLightVolume` (`crates/cav-render/src/light_flood.rs`): single `64³` `Rgba16Float` 3D texture (`2_097_152` bytes texels + `16` bytes dummy views + `160`-byte `FetchUniform` = `2_097_328` bytes total, `peak_from_glow` scaled by `π`, zero shadow/clipmap buffers or compute dispatches), incremental occupancy + camera-walk (`AutoFloodVolume::last_target`) updates via `update_from_chunks` / `diff_occupancy_voxel_boxes`, and `light_fetch.wgsl` (`light_flood_raw` / `light_flood_irradiance` with `light.on.x == 2u`) + single-fade `haze.wgsl` + `world_render.wgsl` (`light.on.x >= 1u`) support.
  - Recorded `T15` benchmark validation baseline in [`docs/validation/t15-flood-fill.md`](../../validation/t15-flood-fill.md).
- **5-rung emissive quality ladder (`crates/cav-sim/src/look.rs`, `crates/cav-render/src/look.rs`, `crates/cav-app/src/editors.rs`):**
  - Added `EmissiveQuality` (`Off`, `GlowOnly`, `FloodFill`, `LightVolume`, `TopK`) and `LookSpec::emissive_quality: Option<EmissiveQuality>` (default `None` so `LookSpec::data()` still serialises to `{}` and legacy `(emitter_light: true)` `.ron` scenes in `scenes/library/*.ron` and `scenes/dev/*.ron` parse, validate, and resolve to `LightVolume` unchanged).
  - Merged `origin/main` (`93b6bca5`, `TASK-S21-41` `SkySpec`): combined `LookSpec::layers()` (`[Layer; 15]`), `LookError::EmissiveQualityOnDataLook` + `LookControl::AcceptEmissiveQualityOnDataLook`, `LookSpec::badge()`, `ResolvedLook::of()`, `hdr.rs`, and `cav-app/src/editors.rs` (`("look.emissive_quality", None)` starter).
- **Rung 4 `TopK` & Renderer/World wiring (`crates/cav-render/src/light_topk.rs`, `topk.wgsl`, `topk_composite.wgsl`, `world.rs`, `renderer.rs`, `xtask/src/web.rs`):**
  - Implemented `TopKGpu` (`K <= 4` nearest emissive candidates, half-res compute voxel DDA shadow march through `occ0`, continuity-guarded normal reconstruction, tangential/outward jitter for face lobes `lobe < 6`, golden-ratio blue-noise spatial/frame jitter, `f64` `shift_view_proj_to_origin` temporal reprojection with half-res `R32Float` `prev_depth` disocclusion rejection, and depth-bilateral 3×3 composite).
  - Pre-built `comp_display` unconditionally at `samples = 1` for 1-sample Display colour targets and `comp_hdr` at `hdr_samples` (`4x` / `1x` MSAA) on HDR routes; keyed per-pane `TopKScratch` instances cleanly by monotonic `PaneTarget::id()` + weak `life_token` (zero raw pointer address caches or ABA).
  - Registered `topk.wgsl` and `topk_composite.wgsl` in `xtask/src/web.rs` (`WGSL_MODULES`), governed `TopKGpu` under `TopKCaps` (`desktop()` / `web()` / `uncapped()`), `TopKCapState` (with sticky hysteresis note when stepped down to `0`), and `TopKControl` (`Uncapped`, `ForceZeroHistory`), releasing `TopK` & light-volume VRAM back to `0 B` on rungs `0..=3` / `Data`.

### 2.2 Measured `T15` error statistics & audit reproduction

Measured by `cav_sim::world::light::flood_tests::t15_audit_octahedral_reach_rms_log_leak_and_error_stats_within_5_percent`:

| Metric | Recorded reference / baseline | Measured | Relative delta | Status |
|---|---|---|---|---|
| `emissive_audit.out.txt` octahedral reach ratio (`max_level = 20, drop = 1`) | `1.828` | `1.828276` | `+0.015 %` | Pass (`<= 5 %`) |
| `emissive_audit.out.txt` best-scaled RMS log error vs `1/r²` (`r ∈ [1, 12]`) | `0.369` | within `[0.350, 0.388]` | `<= 5 %` | Pass (`<= 5 %`) |
| `FloodFillVolume::standard` octahedral reach (`max_level = 15, drop = 1`) | `2.020726` (`14 / (4√3)`) | `2.020726` | `< 1e-6` | Pass |
| Benchmark `octahedral_reach_ratio` (`32³` 1-cell-hole room vs `LightScene`) | `1.828276` | `1.828276` | `0.000 %` | Pass (`<= 5 %`) |
| Benchmark `lit_below_e_min_share` (`flood_lit = 3805`, `mutually_lit = 3001`) | `0.211301` | `0.211301` | `0.000 %` | Pass (`<= 5 %`) |
| Benchmark `mean_log2_error` (`|log2(E_flood / E_ref)|`) | `1.981047` | `1.981047` | `0.000 %` | Pass (`<= 5 %`) |
| 1-cell-hole wall leak (`level0 = 20`, hole at `(22, 20, 20)`) | `14` aligned, `8` off-line | `14` aligned, `8` off-line | exact | Pass |
| Control C (`max()` distinct-colour `[20, 14, 0]` + `[14, 20, 0]` overlap) | `(0.20, 0.50]` error vs sum | `(0.20, 0.50]` | fails linear addition | Pass (control fails as expected) |
| Paired failing controls (`add_only_control`, `drop = 2`) | fails bit-identity / 5 % band | ghost light remains / `> 5 %` shift | — | Pass (controls fail as expected) |

### 2.3 Non-GPU verification results

All non-GPU checks ran via `cargo-s25.ps1` after the final code edit and passed (`xtask/floors.txt` updated to `quick 2368`, `gpu 245` after merging `origin/main` `93b6bca5`):

| Check | Scope | Result |
|---|---|---|
| Quick tier (`cargo xtask quick`) | `fmt --all --check`, `fmt (oracle)`, `fmt (sampler)`, Python style/`pyright`/HRTF, `clippy --workspace --all-targets -- -D warnings` (compiling `gpu_light_ladder.rs`), all workspace non-GPU/non-slow tests (`every_field_of_the_record_is_a_layer`, `every_schema_field_has_a_widget`, `scenes/library/*.ron`, `scenes/dev/*.ron`) | **Passed** (`2368/2368` passed) |
| Web target (`cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`) | Browser WASM compilation | **Passed** |
| WGSL / WebGPU hygiene (`topk_wgsl_shaders_validate_with_naga_and_stay_within_browser_limits`, `hiz_wgsl_shaders_validate_with_naga_and_avoid_filterable_samplers`) | `naga` validation + storage/sampler/discard limits | **Passed** |

New non-GPU quick tests added (`+6` -> `xtask/floors.txt` `quick 2368`):
- `cav_sim::world::light::flood_tests::t15_incremental_two_queue_equals_from_scratch_bit_for_bit_over_100_random_edits`
- `cav_sim::world::light::flood_tests::t15_audit_octahedral_reach_rms_log_leak_and_error_stats_within_5_percent`
- `cav_sim::look::tests::emissive_quality_ladder_ron_schema_backwards_compat_and_data_refusal`
- `cav_render::look::tests::emissive_quality_ladder_resolves_across_rungs_and_draw_styles`
- `cav_render::light_topk::tests::topk_wgsl_shaders_validate_with_naga_and_stay_within_browser_limits`
- `cav_render::light_topk::tests::topk_caps_desktop_web_adaptive_step_down_and_uncapped_control`

### 2.4 GTX 1660 SUPER GPU verification results (`5/5` passed in `7.07 s`)

Executed on the build PC's NVIDIA GeForce GTX 1660 SUPER via `cargo test -p cav-render --test gpu_light_ladder -- --test-threads=1 --nocapture` and registered in `xtask/floors.txt` (`+5` -> `gpu 247`, `quick 2385` after merging `origin/main` `e8a6f3f3`) in [`crates/cav-render/tests/gpu_light_ladder.rs`](../../../crates/cav-render/tests/gpu_light_ladder.rs):
- `gpu_t11_t15_emissive_quality_ladder_vram_and_renders` — **Passed** (all 5 rungs `Data 0 B == Off 0 B`, `GlowOnly 0 B`, `FloodFill ~2.0 MiB` + zero pending clipmap work, `LightVolume`, `TopK` shadowed delta over `LightVolume`, and step-down VRAM release to `0 B`)
- `gpu_t15_flood_fill_incremental_remove_and_add_only_ghost_control` — **Passed**
- `gpu_t15_flood_fill_camera_walk_stays_world_anchored` — **Passed**
- `gpu_t11_topk_caps_web_profile_and_uncapped_control` — **Passed** (with persistent `PaneTarget`s isolating `ForceZeroHistory` at `frame_index == 1` via `draw_complete`, plus `TopKCaps::web()` and `Uncapped` control)
- `gpu_t11_topk_msaa4_display_and_hdr_routes` — **Passed** (4× MSAA Display + HDR + two simultaneously live `PaneTarget`s)
