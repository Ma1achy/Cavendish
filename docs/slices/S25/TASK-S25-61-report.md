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
