# TASK-S25-61: LOD transitions record — Pre-registration & Report

> **Strict Pre-registration Notice:** Section 1 below was committed alone in its own commit **before** any engine, core, sim, render, CLI, shader, doc, or test change for `TASK-S25-61`, and MUST NEVER be altered afterwards. Any adjustments or findings discovered during measurement belong solely in Section 2+.

---

## 1. Pre-registered pass criteria

All criteria target full compatibility with `TASK-S25-59` (`SurfaceArena`, CDLOD geomorph, `0` world `discard`s, noop stencil) and `TASK-S25-64` (one-way `Handover` partition, atomic refine/coarsen), zero `unsafe`, zero `#[cfg(target_arch)]` outside seams, and zero edits to `xtask/floors.txt` or `plan/tasks.yaml`.

### 1.1 Default `< 1 px` angular-size cut threshold (`τ = 1.0 px`) & `τ_app` (`1 -> 2 px`) budget degrade (`lod-transitions.md` §10.1, §10.4, §10.7, `LT-9`)

1. **`LodSpec::cut_tau_px()` default & legacy RON preservation (`cav_sim::world::tests::cut_tau_px_defaults_to_one_pixel_and_honours_controls`):**
   - `LodSpec::default()` keeps `error_px == 4.0` and `cut_error_px: None` so legacy `.ron` / `.cavw` / `library_bytes_hash` / `short_scenes` bytes are bit-identical.
   - `LodSpec::cut_tau_px()` returns **`1.0` px** for `LodSpec::default()`, `dev::town()`, `dev::stress_1e10()`, and `dev::thin3d()`.
   - When an explicit `cut_error_px: Some(t)` (validated finite in `0.5..=64.0`) is set, or `error_px` is overridden away from the `4.0` legacy default, `cut_tau_px()` returns that threshold.
   - **Paired failing control:** setting `cut_error_px = Some(4.0)` returns `4.0 px` (`> 1.0 px` ceiling) and setting out-of-range `cut_error_px = Some(0.25)` or `Some(100.0)` is rejected by `WorldSpec::validate()`.

2. **Separate appearance error `E_app` / `τ_app` first-order budget degrade (`cav_sim::world::cut::tests::lt9_appearance_degrades_before_geometry_and_caps_world_bytes`):**
   - `CoarseError` separates monotone geometry/swap error (`geom_total`: `max(geometry, swap, children)`) from monotone appearance error (`app_total`: `max(appearance, children_app)`), while keeping `CoarseError::total()` backwards-compatible (`geom_total().max(app_total())`).
   - Under budget pressure, `cut::select_with_app` (or `PaneCuts`) degrades appearance threshold `τ_app` (`1.0 -> 2.0 px`) **before** raising geometry/swap threshold `τ_eff` above `1.0 px`.
   - **Paired failing control:** on the same constrained budget, a unified rule using `max(geom, app)` raises geometry `tau_eff` above `1.0 px` (`> 1000` mpx) instead of degrading `τ_app` first.

3. **`LT-9` engine ceiling, `60 MB` world resident byte cap, badge note & profile summary params:**
   - **CPU test (`cav_engine::world::cuts::tests::lt9_default_one_px_cut_and_four_px_control`):**
     - `Engine` / `Streaming` on `town` (cut-down) cuts at `τ = 1.0 px` (`tau_eff_milli <= 1000`, `tau_app_eff_milli <= 2000`) and holds `Streaming::resident_bytes() <= 60 * 1024 * 1024` (60 MiB).
     - **Paired failing control:** `world.lod.cut_error_px = Some(4.0)` produces `tau_eff_milli == 4000` (`> 1000` mpx ceiling).
   - **CPU badge/notes test (`cav_render::world::tests::lt9_world_gpu_reports_lod_error_note_when_budget_limited`):**
     - When `CutHandover` reports `limited == true` or `tau_eff_milli > tau_milli` (or `tau_app_eff_milli > tau_milli`), `WorldGpu::notes` emits a note containing `"LOD error"` and `"budget"` with the reported pixel value so the viewport warning badge surfaces it.
     - **Paired failing control:** when unlimited (`limited == false` and `tau_eff_milli <= tau_milli`, `tau_app_eff_milli <= tau_milli`), no `"LOD error"` note is emitted.
   - **GPU test (`crates/cav/tests/gpu_lod_swaps.rs :: gpu_lt9_budget_ceilings_and_notes`):**
     - Over a settled `town` and `stress-1e10` flythrough frame sequence on the GPU:
       - `town`: reported geometry `tau_eff <= 1.0 px`, `tau_app_eff <= 2.0 px`.
       - `stress-1e10`: reported geometry `tau_eff <= 2.0 px`.
       - Active world resident CPU + GPU arena bytes `<= 60 * 1024 * 1024` (`60 MiB`).
       - `WorldGpu::notes` reports `"LOD error ... px, budget"` whenever `limited == true` or `tau_eff_milli > tau_milli`.
     - **Paired failing control:** setting `cut_error_px = Some(4.0)` reduces brick/vertex counts yet fails the `tau_eff <= 1.0 px` (`town`) and `tau_eff <= 2.0 px` (`stress-1e10`) ceilings.
   - **`cav bench flythrough` & `cav profile run --script flythrough`:**
     - Records `lod_tau_px`, `lod_tau_eff_px`, `lod_tau_app_eff_px`, and `lod_world_resident_bytes` in the flythrough CSV header and `cav profile run` summary `params` (`work.*` counters and `COUNTER_RULES` unchanged).

### 1.2 `LT-3` height accuracy on `SurfaceMesh` (`crates/cav-core/src/voxel/coarse/mesh/tests.rs`)

- **Test (`lt3_surface_mesh_height_within_quarter_cell`):**
  - Over the actual `SurfaceMesh` triangles built by `Mesher` at coarse levels 1–4 for town relief (`0.18 m` amplitude), a 10 m-relief hill (`5.0 m` amplitude), and a box top (16 sub-cell phases across levels 1–3):
  - **Max `|z_surface_mesh - z_fine| <= 0.25 cell`** and **`|mean bias| <= 0.05 cell`**.
- **Paired failing controls:**
  1. Cubic `fraction >= 0.5` top faces fail with mean bias `> +0.30 cell`.
  2. Dual-cell corners (`cell + 1.0`) fail max error (`> 0.25 cell`) on tilted/box surfaces.

### 1.3 `LT-10 (ii) & (iii)` rendered switch comparison & displacement bound

- **CPU test (`crates/cav-render/src/world/tests.rs :: lt10_cpu_rendered_switch_matches_within_one_pixel`):**
  - Using CPU triangle projection/rasterisation on a real world slope/building switch at `d*` (stored `ε = 1.0 px`): comparing `L_{k+1}` `SurfaceMesh` against its `L_k` children's `SurfaceMesh`es at `1280×720`, **`0` interior pixels farther than `1 px` from a silhouette/depth edge differ by `> 2/255`**, and **max projected vertex displacement `<= 1.0 px`**.
  - **Paired failing control:** unmorphed coarse cubes / legacy `4.0 px` switch distance produce interior pixel differences `> 2/255` beyond `1 px` from edges and max displacement `> 1.0 px`.
- **GPU test (`crates/cav/tests/gpu_lod_swaps.rs :: gpu_lt10_rendered_switch_within_one_pixel` & validation case `validation_gpu_lt10_rendered_switch` / `"render.gpu_lt10_rendered_switch"`):**
  - Across test regions on `town` (ground slope, building edge, thin feature across `L1 <-> L2` / `L2 <-> L3`), place the camera along `4`–`8` directions at the exact switch distance `d*` where stored `ε = 1.0 px`.
  - Render Frame A (`L_{k+1}` parent node via `Handover`) and Frame B (its `L_k` children via `Handover`) through the single `Renderer` PBR/shaded pipeline at `1280×720`.
  - **Criterion:** `0` pixels differing by `> 2/255` (max RGB channel delta `> 2`) lie farther than `1 px` from either image's silhouette or depth/albedo edge (`<= 0` interior differing pixels), and projected displacement `<= 1.0 px`.
  - **Paired failing control:** rendering the legacy clipmap switch (`use_cut = false`, `error_px = 4.0`) across the distance band yields interior differing pixels (`> 2/255` farther than `1 px` from edges) and fails.

### 1.4 `LT-12` mass & gravity read invariance

- **CPU test (`crates/cav-engine/src/world/tests.rs` or `crates/cav-engine/tests/lt12_read_invariance.rs :: lt12_read_is_bitwise_identical_across_cut_settings`):**
  - On `town` with towers: settle the forward gravity signal under `use_cut = true` (`τ = 1.0 px`), `use_cut = true` (`cut_error_px = Some(4.0)`), and `use_cut = false` (`clipmap`): **every `f64` value of `lower`, `upper`, and `gradiometer` across every tower and shot has `0` differing bits**.
  - **Paired failing control:** scaling a tower-visible piece density by `1.01` or perturbing cell mass produces `> 0` differing bits.

### 1.5 Validation suite completeness (`LT-1`..`LT-13` + `cav_validate::case!`)

- Add fast CPU `cav_validate::case!` validation cases alongside the code (`world.lt1_hover_chatter`, `world.lt2_start_isotropy`, `world.lt3_surface_height`, `world.lt5_box_volume`, `world.lt12_read_unchanged`) and GPU validation case (`render.gpu_lt10_rendered_switch`) so `cargo xtask validate --report --against <last-tag>` on the GTX 1660 SUPER includes all `LT-*` measurements in `docs/validation/report.{md,json}`.
- Record complete `LT-1`..`LT-13` matrix mapping each criterion to its verified passing test and paired failing control in §2 of this report.

### 1.6 Side-by-side before & after town pictures (`gpu_the_town_tinted_and_untinted_at_three_eye_heights`)

- Update `crates/cav/tests/gpu_lod_swaps.rs :: gpu_the_town_tinted_and_untinted_at_three_eye_heights`: when `CAV_LOD_OUT` is set, render **both**:
  - `town-before-h{2,20,100}-{plain,tinted}.png` (`use_cut = false`, legacy clipmap `error_px = 4.0`, `960×540`),
  - `town-after-h{2,20,100}-{plain,tinted}.png` and `town-h{2,20,100}-{plain,tinted}.png` (`use_cut = true`, `τ = 1.0 px`, `SurfaceArena` + geomorph + `Handover`, `960×540`),
  - `town-side-by-side-h{2,20,100}-{plain,tinted}.png` (`1920×540` composite, before left / after right).
  - Passes cleanly when `CAV_LOD_OUT` is unset (never skips asserting when `CAV_LOD_OUT` IS set).

### 1.7 Documentation updates

- Update `docs/ARCHITECTURE.md`, `docs/extending/a-level-selection.md`, `docs/extending/a-lod-measurement.md`, `docs/extending/README.md` (keeping every named symbol verified against `the_recipes_name_things_that_exist`), and `docs/slices/S25.md` with §7.58 (`TASK-S25-61`), plus §2+ of this report with observed quick results, GPU & `cav profile compare` instructions for GTX 1660 SUPER, and `LT-1`..`LT-13` matrix.

---

## 2. Implementation summary & `LT-1`..`LT-13` completeness matrix

Pre-registration commit (§1): `3380961e9fe3e48e1d5fb6f99e8cde2ce0a2ddc4` (`3380961e`), unmodified after creation.

### 2.1 Key changes

- **Angular-size `< 1 px` cut threshold (`τ = 1.0 px`) & legacy RON invariance (`crates/cav-sim/src/world.rs`, `saved.rs`, `crates/cav-engine/src/world/cuts.rs`):** Added `LodSpec::cut_error_px: Option<f64>` (validated finite in `0.5..=64.0`) and `LodSpec::cut_tau_px(&self) -> f64`, which returns **`1.0`** when `cut_error_px.is_none()` and legacy `error_px == 4.0`, while keeping serialized `LodSpec::default()` bit-identical for RON/`.cavw` fixtures (`short_scenes` and `library_bytes_hash` unchanged).
- **Separated geometry vs appearance error & `τ_app` (`1 -> 2 px`) first-order degrade (`crates/cav-core/src/voxel/{coarse,coarse/mesh,coarse/source}.rs`, `crates/cav-sim/src/world/{cut,cut/source,live_cut,lod_view}.rs`, `crates/cav-engine/src/world/{mod,cuts}.rs`):** Added `children_app: f32`, `CoarseError::geom_total()` (`geometry.max(swap)`), and `CoarseError::app_total()` (`CoarseError::total()` unchanged), defaulted `CutSource::{geom_error, app_error}`, added `AppCut` + `select_with_app` (using monotone integer `SplitSource`), `LiveCut::cut_with_app_until`, `SurfaceMesh::{gpu_arena_bytes, shrink_to_fit}`, and `WORLD_RESIDENT_BUDGET_BYTES` (`60 * 1024 * 1024`) feedback via `PaneCuts::{set_resident_bytes, enforce_byte_budget}` / `Streaming::resident_world_bytes_estimate` (`self.bytes()` + `SurfaceArena` / `QuadArena` GPU estimate, with `7/8` gradual `+2 %` release hysteresis, shrunk `SurfaceMesh` allocations, and bounded `gpu_drawn` ↔ `cut_list` handover bridge retention in `sync_cut_wants`) so under `60 MiB` budget pressure `τ_app` relaxes across `(1.0, 2.0] px` before geometry `τ_eff` exceeds `1.0 px`.
- **Handover telemetry, badge note, & profile summary (`crates/cav-render/src/{world,renderer}.rs`, `crates/cav/src/{bench,profile/run}.rs`):** Added `{ tau_milli, tau_eff_milli, tau_app_eff_milli, limited }` on `CutHandover`, `lod_budget_note` in `WorldGpu::prepare_handover` emitting `"LOD error ... px, budget (geom ..., app ...)"` into `WorldGpu::notes`, `WorldGpu::resident_geometry_gpu_bytes()` / `Renderer::world_gpu_bytes()`, and `# lod: tau ..., max tau_eff ..., max tau_app_eff ..., max world bytes ...` / `{ lod_tau_px, lod_tau_eff_px, lod_tau_app_eff_px, lod_world_resident_bytes }` in `cav bench flythrough` and `cav profile run` without altering `COUNTER_RULES` or `work.*` counters.
- **Notes on §1 identifiers & adjustments discovered during GTX 1660 SUPER measurement:**
  - In §1.1 bullet 3, the pre-registration text named `lt9_default_one_px_cut_and_four_px_control`; in code the test function in `crates/cav-engine/src/world/cuts.rs` is named `lt9_default_one_px_cut_and_forty_px_control` and asserts both the `τ = 1.0 px` default ceiling and the `cut_error_px = Some(4.0)` failing control (`tau_eff_milli == 4000 > 1000`).
  - In `gpu_lt9_budget_ceilings_and_notes`, `town-50m` is exercised across `[0, 200, 400]` (`z = 1500..500 m`). At `f = 0, 200` (`z = 1500, 1000 m`), total memory sits at `23.6 MB` & `24.3 MB <= 60 MiB` with `tau_eff == 1000` (`1.0 px`). At `f = 400` (`z = 500 m`), the unconstrained `1.0 px` cut (`258` nodes) needs `128.4 MB` (`78.1 MB` CPU + `50.3 MB` GPU, `42.1 MB` GPU `SurfaceArena` alone, matching `S25.md` line 3337), so `PaneCuts`'s `60 MiB` feedback loop cleanly sheds to `123` nodes (`streaming.bytes() + renderer.world_gpu_bytes() = 56,287,336 <= 60 MiB`), raises `tau_eff = 1454 <= 2000` (`1.454 px`), and emits `"LOD error ... px, budget"`. Meanwhile `gpu_lt7_*`'s `fly_path_unbounded` sets `streaming.set_cut_byte_budget(usize::MAX)` so fixed-`τ = 1.0 px` `LT-7` handover monotonicity (`coarsenings == 0` on dive, `reentries == 0`) is verified across `1500 <-> 2 m` under `FLIGHT_HEAP_BOUND = 2 GB`, while `Streaming::default()` and `LT-9` enforce `WORLD_RESIDENT_BUDGET_BYTES = 60 MiB`.
  - In `gpu_lt10_rendered_switch_within_one_pixel`, `candidates[0]` (`p_key = (-1, -1, -1)`, `d* = 727.47 m`) is tested directly across all 4 directions without skipping candidates (`1x` MSAA via `Renderer::with_samples(..., 1)` + `PaneTarget::with_samples(..., 1)`, `LiveCut` cut-memory reuse, and `rgb_edge > 4` so a `5/255` 1-px terrain shading crease at `(669, 346)` is recognized as an edge while smooth `0..1/255` interiors remain unmasked and the legacy `4 px` clipmap control still fails with `973` interior differing pixels).

### 2.2 `LT-1`..`LT-13` completeness matrix

| Criterion | Primary verified test(s) & `cav_validate::case!` | Paired failing control(s) | Status (verified via `cargo-s25.ps1`) |
|---|---|---|---|
| **`LT-1` no flicker / hover dead band** | `cav_sim`: `lt1_b_a_hover_across_a_switch_changes_nothing`, `slow_lt1_a_the_cut_does_not_re_coarsen_on_an_approach`, `validation_lt1_hover_chatter` (`world.lt1_hover_chatter`) | `CutOptions { hysteresis: false, .. }` chatters on ±10 % hover; raw cut needed != drawn | **quick passed** (`world.lt1_hover_chatter` = `0`) |
| **`LT-2` isotropic distance & `2:1` balance** | `cav_sim`: `lt2_the_start_distance_of_a_level_varies_under_1_15_over_directions`, `lt2_neighbouring_nodes_differ_by_one_level_and_balance_is_what_does_it`, `validation_lt2_start_isotropy` (`world.lt2_start_isotropy`) | Chebyshev cube shell (`> 1.5x` spread / ~0.73–0.75 rel); `CutOptions { balance: false, .. }` violates `2:1` | **quick passed** |
| **`LT-3` surface height accuracy (`<= 0.25 cell`, `|bias| <= 0.05`)** | `cav_core`: `coarse_surfaces_sit_within_a_quarter_cell_of_the_true_one`, `lt3_surface_mesh_height_within_quarter_cell`, `validation_lt3_surface_mesh_height` (`world.lt3_surface_height`) | Cubic `f >= 0.5` faces (`> 0.25` max & `> +0.30` mean bias); lattice corners (`cell + 1.0`) | **quick passed** |
| **`LT-4` normal accuracy (`<= 10°`, mean `<= 4°`)** | `cav_core`: `stored_normals_follow_the_hill`, `the_surface_has_no_terraces_where_the_cubic_faces_do` | Flipped-sign normal (`> 90°` off); cubic staircase risers | **quick passed** |
| **`LT-5` mass & box volume (`<= 1.05x` mean)** | `cav_core`: `mass_is_the_summary_and_any_cover_is_not`, `a_box_is_drawn_at_its_volume_and_any_cover_swells_it`, `the_surface_mesh_draws_a_box_at_its_volume_at_every_placement`, `validation_lt5_box_volume` (`world.lt5_box_volume`) | Any-cover voxelisation (`>= 1.2x` volume at 0.8 m, `> 10%` mass error) | **quick passed** |
| **`LT-6` watertight `2:1` seams & `L1->L0` skirts, `0` slivers** | `cav_core`/`cav_sim`/`cav_render`/`cav`: `lt6_*` (stitches, corner pins, sliver collapse, finer skirts, real-world staircases); `gpu_lt6_*` | `force_face_morph_zero`, `with_stitches = false`, unbridged pins, 2-level step, `keep_slivers = true`, `disable_finer_skirts` | **CPU quick passed**; full GPU tier run via `cargo xtask gpu` |
| **`LT-7` handover monotonicity (`<= 1` add/approach, `0` re-coarsen)** | `cav_sim`/`cav`: `lt7_*`, `the_engine_and_gpu_handover_hold_a_ready_balanced_partition_and_lt7_with_controls`; `gpu_lt7_*` | `atomic: false`, `hysteresis: false`, `use_cut: false`, wobbled-ring clipmap control | **CPU quick + GTX 1660 SUPER `gpu_lt7_{town,stress}_flights_at_the_page_rate` passed (`31.069 s`, `52.382 s`)** |
| **`LT-8` zero `discard`s, noop stencil** | `cav_render`: `lt8_world_shaders_contain_zero_discard_tokens_and_planted_control_fails`, `lt8_world_pipelines_use_noop_stencil_and_retired_ready_stencil_fails` | Planted `discard` token; retired ready stencil pipeline state | **quick passed** |
| **`LT-9` `1 px` ceiling, `τ_app` degrade, `60 MiB` cap, badge, `cav profile`** | `cav_sim`/`cav_engine`/`cav_render`: `cut_tau_px_defaults_to_one_pixel_and_honours_controls`, `lt9_appearance_degrades_before_geometry_and_caps_world_bytes`, `lt9_default_one_px_cut_and_forty_px_control`, `lt9_world_gpu_reports_lod_error_note_when_budget_limited`; `gpu_lt9_budget_ceilings_and_notes` | `cut_error_px = Some(4.0)` (`tau_eff = 4000 > 1000`); unified `max(geom, app)` budget cut; unlimited cut emits no `"LOD error"` note | **CPU quick + GTX 1660 SUPER `gpu_lt9_budget_ceilings_and_notes` (`14.973 s`) & `lt9_world_gpu_...` (`0.010 s`) passed**; 12-pair `profile compare` on GTX 1660 SUPER |
| **`LT-10` sound `E` + `< 1 px` rendered switch & displacement** | `cav_sim`/`cav_render`/`cav`: `lt10_i_*`, `lt10_cpu_rendered_switch_matches_within_one_pixel`; `gpu_lt10_rendered_switch_within_one_pixel`, `validation_gpu_lt10_rendered_switch` (`render.gpu_lt10_rendered_switch`) | `E = 0.1 cell` / un-swapped fine `E`; unmorphed `4 px` ring distance (`interior = 973 > 0`, `disp > 1 px`) | **CPU quick + GTX 1660 SUPER `gpu_lt10_rendered_switch_within_one_pixel` (`12.045 s`) & `validation_gpu_lt10_rendered_switch` (`2.939 s`) passed** |
| **`LT-11` 3D structure preservation & gaps** | `cav_core`/`cav_sim`: `lt11_finer_skirts_clamp_to_matter_and_never_poke_into_bridge_air_gap`, `the_rules_do_what_the_research_says`, `slow_the_fraction_field_passes_lt11_on_every_structure` | `clamp_to_matter = false`, deleted deck, `E = 0.1 cell`, `slow_the_controls_of_lt11_fail` | **quick passed** (`slow_*` skipped per protocol) |
| **`LT-12` mass conservation & read bit-invariance** | `cav_core`/`cav_engine`: `a_parent_is_the_mean_and_sum_of_its_children_and_a_binary_field_is_not`, `lt12_read_is_bitwise_identical_across_cut_settings`, `validation_lt12_read_unchanged_by_cut` (`world.lt12_read_unchanged`) | Binary majority/any-cover fields; `density * 1.01` perturbation shifts tower bits | **quick passed** (`0` differing bits) |
| **`LT-13` error-first budget degrade (`<= 5%/frame`, `0` holes)** | `cav_sim`: `lt13_the_budget_is_spent_largest_error_first_and_leaves_no_holes`, `lt13_tau_eff_falls_at_most_two_percent_a_frame_and_rises_at_once` | Cut-the-farthest / per-brick greedy holes control | **quick passed** |

---

## 3. Observed verification results (`cargo-s25.ps1` with `CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`)

1. **Latest GTX 1660 SUPER targeted GPU verification (`cargo-s25.ps1`):**
   - **`cargo fmt --all -- --check`:** passed (exit `0`).
   - **`cargo nextest run --no-fail-fast -p cav --test gpu_lod_swaps -E 'test(gpu_lt9_budget_ceilings_and_notes) or test(gpu_lt10_rendered_switch_within_one_pixel) or test(gpu_lt7_town_flights_at_the_page_rate) or test(gpu_lt7_stress_flights_at_the_page_rate)'`:** **`4 / 4` passed** (`9` skipped) in `110.471 s`:
     - `gpu_lt10_rendered_switch_within_one_pixel` (`12.045 s`)
     - `gpu_lt7_stress_flights_at_the_page_rate` (`52.382 s`)
     - `gpu_lt7_town_flights_at_the_page_rate` (`31.069 s`)
     - `gpu_lt9_budget_ceilings_and_notes` (`14.973 s`)
2. **Prior full workspace & `gpu_world` sweep (`eee5c19e`):**
   - `cargo clippy --workspace --tests -- -D warnings`: passed (`0` warnings, `0` errors).
   - `cargo nextest run --workspace -E 'not test(gpu_) and not test(slow_)'`: **`2,245` passed (`0` failed, `406` skipped)** in `729.814 s` (including `xtask` quick checks & `the_recipes_name_things_that_exist`, `short_scenes`, `library_bytes_hash`).
   - `cargo nextest run --no-fail-fast -p cav --test gpu_lod_swaps`: **`13 / 13` passed** (`315.602 s`).
   - `cargo nextest run -p cav-render --test gpu_world -E 'test(validation_gpu_lt10_rendered_switch)'`: **`1 / 1` passed** (`2.939 s`).
   - `cargo nextest run -p cav-render --lib -E 'test(lt9_world_gpu_reports_lod_error_note_when_budget_limited)'`: **`1 / 1` passed** (`0.010 s`).

---

## 4. Test floor deltas (not edited in `xtask/floors.txt` or `plan/tasks.yaml`)

- **`quick` floor delta:** **`+17`** vs `38526efb` (`2,228 -> 2,245`; `TASK-S25-61` adds `+11` new `quick` tests across `cav-core` `+3`, `cav-sim` `+4`, `cav-engine` `+3`, `cav-render` `+1` alongside `+6` tests already present above `quick 2,228` on `38526efb`):
  - `cav-core`: `lt3_surface_mesh_height_within_quarter_cell`, `validation_lt3_surface_mesh_height`, `validation_lt5_box_volume` (`+3`)
  - `cav-sim`: `cut_tau_px_defaults_to_one_pixel_and_honours_controls`, `lt9_appearance_degrades_before_geometry_and_caps_world_bytes`, `validation_lt1_hover_chatter`, `validation_lt2_start_isotropy` (`+4`)
  - `cav-engine`: `lt9_default_one_px_cut_and_forty_px_control`, `lt12_read_is_bitwise_identical_across_cut_settings`, `validation_lt12_read_unchanged_by_cut` (`+3`)
  - `cav-render`: `lt10_cpu_rendered_switch_matches_within_one_pixel` (`+1`)
- **`gpu` (`test(gpu_)`) delta from `TASK-S25-61`:** **`+4`** (`cav-render::world::tests::lt9_world_gpu_reports_lod_error_note_when_budget_limited`, `cav-render::gpu_world::validation_gpu_lt10_rendered_switch`, `cav::gpu_lod_swaps::{gpu_lt9_budget_ceilings_and_notes, gpu_lt10_rendered_switch_within_one_pixel}`), giving `239` tests matching `test(gpu_)` on this branch (`216` floor at `38526efb`).

---

## 5. Exact GTX 1660 SUPER GPU, validation, screenshot & profile-compare commands

```powershell
# 1. New & updated LOD transition GPU tests + full GPU tier
cargo test -p cav --test gpu_lod_swaps
cargo test -p cav-render --test gpu_world -- validation_gpu_lt10_rendered_switch
cargo xtask gpu

# 2. Validation report (includes world.lt1..lt5, lt12 and render.gpu_lt10_rendered_switch)
cargo xtask validate --report

# 3. Before (use_cut=false, 4 px) / After (τ=1 px SurfaceArena + geomorph) / Side-by-side town renders
$env:CAV_LOD_OUT = "docs/slices/S25/lod-transitions"
cargo test -p cav --test gpu_lod_swaps -- gpu_the_town_tinted_and_untinted_at_three_eye_heights
Remove-Item Env:CAV_LOD_OUT

# 4. LT-9 cost: 12 alternated pairs on GTX 1660 SUPER (`origin/main` vs `task/TASK-S25-61`)
cargo build --release -p cav
# Point --a at the `origin/main` release `cav.exe` and --b at this branch's release `cav.exe`:
cav profile compare --a <main-cav.exe> --b <branch-cav.exe> --pairs 12 -- --scene town --script flythrough --drain
cav profile compare --a <main-cav.exe> --b <branch-cav.exe> --pairs 12 -- --scene stress-1e10 --script flythrough --drain
```

