# TASK-S25-65: Sway no-pop fixtures (`sway.md §4.6`, `lod-transitions.md §10`)

> **Strict Pre-registration Notice:** Section 1 below is committed alone in its own commit **before** any engine, core, sim, render, shader, doc, or test code for `TASK-S25-65`, and MUST NEVER be altered afterwards. Results, exact measurements, test counts, and implementation notes belong solely in Section 2+.

---

## 1. Pre-registration

All criteria hold zero `unsafe`, zero non-test `.unwrap()`, `missing_docs` clean, `WGSL_MODULES` / `wgsl_grammar` compliance, `LookSpec::data()` bit-identical zero displacement, and strict avoidance of `gpu_` or `slow_` substrings in `quick` test names.

### 1.1 Swaying tree & swaying flag `LT` fixtures (`cav_sim::sway_lt`)

1. **Tree `LT` fixture (`sway_tree_lt_scene`):**
   - A `WorldSpec` (`pitch = 0.2 m`, `cut_error_px = Some(1.0)`) containing a rigid stone ground slab (`z ∈ [-2.0, 0.0] m`, `SwayKind::None`) and a `Structure::Tree` (`SwayKind::Foliage`, `amplitude_m = 0.35 m`, `flutter_amplitude_m = 0.03 m`, `fade_distance_m = 72.0 m`, `height_scale_m = 12.0 m`) driven by an authored `SwayWindSpec` gust field.
2. **Flag `LT` fixture (`sway_flag_lt_scene`):**
   - A `WorldSpec` (`pitch = 0.2 m`, `cut_error_px = Some(1.0)`) containing a rigid stone ground slab (`z ∈ [-2.0, 0.0] m`, `SwayKind::None`), an elevated `ClothSail` flag banner (`amplitude_m = 0.20 m`, `stiffness = 0.4`, `wavenumber_rad_per_m = 0.6 rad/m`, `flutter_amplitude_m = 0.015 m`, `fade_distance_m = 200.0 m`) clear of rigid world voxels so every corner shares the continuous field (`pin = 1.0`), and a static rigid timber flagpole `BodySpec` (`Motion::Static`) driven by an authored `SwayWindSpec` gust field.

### 1.2 Pure rest-position sway & `(1 + L)` swap-error bound

- **Pure function of `(x_0, t)`:** On both the tree and flag `LT` fixtures, `world_sway_displace` (across `QuadArena` `vs_quad` / `vs_chunk` and `SurfaceArena` `eval_surface_vertex`) and its CPU twin `sway_displace` evaluate a pure function `u(x_0, t)` of rest position `x_0` and time `t`, independent of LOD level `l` at all swap distances (`dist_m >= fade_distance_m` where foliage flutter is strictly `0.0`, and identically for `ClothSail` at all distances).
- **Analytic Lipschitz bound (`sway_lipschitz_bound`):** From the spatial Jacobian `‖∇_{x_0} u(x_0, t)‖_2`, the analytic Lipschitz constant `L` satisfies `L <= 0.25` (`1 + L <= 1.25`, within the `25 %` LOD dead band) at swap distances, and bounds every sampled finite-difference / pairwise ratio `‖u(p_0, t) - u(q_0, t)‖ / ‖p_0 - q_0‖ <= L` across the fixture geometry and gust phases.
- **Swap-error bound `e_sway <= (1 + L) * e_rest`:** Across `L0 <-> L1` and `L1 <-> L2` LOD transitions and multiple gust phases `t > 0`, the displaced surface swap error `e_sway` between fine and coarse representations satisfies `e_sway <= (1 + L) * e_rest`.

### 1.3 600-frame gust no-pop / no-flicker hash (CPU & GPU)

- **Trajectory & gust:** A 600-frame radial camera approach (`f = 0..600`) spanning multiple LOD swaps (`L2 -> L1 -> L0` and into near flutter on the tree and flag fixtures) paired with a time-varying wind gust `t_f = f / 60.0` s (`0.0..10.0` s).
- **No-pop criterion:** At every LOD swap frame `f` (`cut_f != cut_{f-1}`), comparing the render of `cut_{f-1}` against `cut_f` at the identical camera pose and gust time `(cam_f, t_f)` yields:
  - `0` interior pixels differing by `> 2/255` farther than `1 px` from either image's silhouette, depth, or RGB edge (`LT-10 (ii)` criterion), and
  - projected vertex swap jump `<= 1.0 px` under the `1 px` rule (`κ = 1.41`, `s = 1713 px` at `1080` rows, `τ = 1.0 px`).
- **No-flicker criterion:** Under `LiveCut` + `Handover` with `25 %` hysteresis, `SwapLog` records `swaps > 0`, `coarsenings == 0`, `reentries == 0`, `chatter == 0`, `holes == 0`, `overlaps == 0`, and `unbalanced == 0`.
- **Deterministic 600-frame hash:** The 600-frame sequence hash (FNV-1a over per-frame drawn cuts, swap events, and rendered/displaced samples) is bit-identical across repeated runs.
- **GPU integration test (`crates/cav-render/tests/gpu_sway_nopop.rs`):** Exercises the 600-frame gust approach on both tree and flag `LT` fixtures on GPU, asserting `0` swap frames with interior pixel jumps `> 2/255` beyond `1 px` edges, `0` LOD flicker/coarsenings, deterministic 600-frame sequence hash, and the `LevelDependentSwayControl` failing control popping above threshold on GPU. (Compile-checked with `--no-run`; GPU execution run by coordinator.)

### 1.4 Picking & collision at rest geometry

- **Bit-identical rest-geometry queries:** Picking rays (`World::cast` / `cav_core::voxel::ray::Occupancy::cast` / `cav_app::tools::pick`) and walk box sweeps (`cav_core::voxel::ray::Occupancy::sweep` / `cav_app::occupancy::Matter` / `Walker`) aimed at the swaying tree trunk/canopy and swaying flag banner/pole return bit-identical hit cells, hit positions, and distances (`0` differing bits) between calm (`U = 0`, `t = 0`) and active gust (`U > 0`, `t > 0`) frames.
- **Paired failing control:** Perturbing the query by the sway displacement vector `u(x_0, t)` shifts hit distances/positions by `> 0` bits.

### 1.5 Paired failing controls

1. **`PerLeafRandomPhaseControl`:** Per-leaf / per-voxel random-phase flutter (`L >= 1.14`, `1 + L >= 2.14` on the `40,000`-point canopy crown and fixture surfaces) exceeds `1 + L <= 1.25` and violates the smooth `(1 + L_smooth) * e_rest` swap-error bound.
2. **`LevelDependentSwayControl`:** Making sway displacement depend on the LOD level index `l` (`(1 + l) * u(x_0, t)`, controlled via `SwayLtControl::LevelDependentSwayControl` / `WorldGpu::level_dependent_sway_control` / `w.band.w > 0.5`) produces a swap jump exceeding the `1 px` rule's threshold (`> 1.0 px` displacement and `> 0` interior differing pixels `> 2/255`) at LOD swap boundaries on both CPU and GPU.

---

## 2. Results & Verification

### 2.1 Implemented Architecture

- **Fixtures & 600-frame gust/pick queries (`crates/cav-sim/src/sway_lt.rs`):**
  - Added `SwayLtFixtureKind` (`Tree`, `Flag`), `SwayLtControl` (`None`, `PerLeafRandomPhaseControl`, `LevelDependentSwayControl`), `sway_tree_lt_scene()`, `sway_flag_lt_scene()`, `sway_lt_approach_eye()` (exponential radial approach from `2400 m` to `24 m` over `600` frames), `run_600_frame_gust_cut()`, and `rest_pick_and_collision_bits()` (including static `flagpole` `BodySpec` ray/sweep invariance on `Flag`, plus `u(x_0, t)` displaced-ray control).
  - In `sway_flag_lt_scene`, the `ClothSail` banner (`z = 4.0..8.0 m`) sits clear of the rigid stone slab (`z <= 0`) alongside the static rigid `flagpole` `BodySpec`, ensuring banner vertices evaluate continuous `pin = 1.0` rest-position sway across `L0/L1/L2` without cell-size-dependent pin transitions.
- **Shader, culling & uniform support (`crates/cav-render/src/sway.wgsl`, `crates/cav-render/src/world_render.wgsl`, `crates/cav-render/src/world_cull.wgsl`, `crates/cav-render/src/world.rs`, `crates/cav-render/src/renderer.rs`, `crates/cav-render/src/sway.rs`):**
  - Added `sway_apply_level_control` (`w.band.w > 0.5 && level > 0u`) inside `world_sway_displace` (`sway.wgsl`) wired from `WorldGpu::level_dependent_sway_control` (`false` in production).
  - Enabled visual sway in `SurfaceArena` (`eval_surface_vertex` in `world_render.wgsl`) via `world_sway_displace` (`pin = 1.0`, because `SurfaceArena` has no packed corner pin mask) while preserving rest `out.local` (zero light-volume/shadow/AO flicker) and keeping `LookSpec::data()` displacement at `0` bit-for-bit.
  - Propagated per-frame active visual-sway conservative padding `wind2[3]` (`SwayRule::max_displacement_m(speed, gust)`, with worst-case `SwayRule::max_amplitude_m()` covering peak wind/gust/billow) into `CullUniform.hiz_params.w`, adding it cleanly on top of the `4.0 * cell` CDLOD morph margin in both `world_cull.wgsl` (`slot_cull_pad`) and CPU culling (`world.rs`).
  - Added analytic Jacobian Lipschitz estimator `sway_lipschitz_bound` and `sway_apply_level_control` in `cav_render::sway`.
- **Lipschitz, CPU no-pop & GPU test suites (`crates/cav-render/src/sway_lt.rs`, `crates/cav-render/tests/gpu_sway_nopop.rs`, `crates/cav-app/tests/editor/s25.rs`):**
  - Added `measure_sway_lipschitz_and_swap_error`, `count_non_sky_interior_pixels`, `count_interior_pixel_diffs_rgba`, `verify_600_frame_gust_cpu_nopop`, and `measure_level_control_swap_pop`.
  - Added `crates/cav-app/tests/editor/s25.rs::sway_lt_picking_and_walk_collision_use_rest_geometry` verifying bit-identical app picking (`cav_app::tools::pick`, viewport clicks) and `Walker` collision (`cav_app::occupancy::Matter`) across calm and active gust frames on `Tree`, `flag-banner`, and `flagpole` (`BodySpec 0`).
  - Added `crates/cav-render/tests/gpu_sway_nopop.rs` with three GPU tests using a dedicated `compare_renderer` so forward `WorldGpu::swap_log` and Hi-Z history stay unpolluted, resolving depth (`resolve_depth`) only on swap frames, asserting non-vacuous `count_non_sky_interior_pixels > 0`, `LookSpec::data()` calm-vs-gust bit-identity on both `QuadArena` and `SurfaceArena`, and strictly `ctrl_diffs > 0` for `LevelDependentSwayControl` (`--no-run` compiled locally; GPU hardware execution left to coordinator).

### 2.2 Measured Numerical Results

#### Analytic Lipschitz Bound & `(1 + L)` Swap-Error Bound (`measure_sway_lipschitz_and_swap_error`, `d = 150.0 m`)

| Fixture | Gust `t` (s) | Analytic `L` | `1 + L` | Measured `L` | Level diff (m) | `e_rest` (m) | `e_sway` (m) | `e_sway / e_rest` | Bound `(1 + L) * e_rest` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Tree | `0.50` | `0.0394` | `1.0394` | `0.0231` | `< 1e-6` (`0.0`) | `1.7777` | `1.7740` | `0.9980` | `<= 1.8477` |
| Tree | `2.35` | `0.0318` | `1.0318` | `0.0312` | `< 1e-6` (`0.0`) | `1.7777` | `1.7726` | `0.9971` | `<= 1.8342` |
| Tree | `6.40` | `0.0345` | `1.0345` | `0.0166` | `< 1e-6` (`0.0`) | `1.7777` | `1.7751` | `0.9986` | `<= 1.8390` |
| Flag | `0.50` | `0.1702` | `1.1702` | `0.1674` | `< 1e-6` (`0.0`) | `0.6758` | `0.6676` | `0.9878` | `<= 0.7908` |
| Flag | `2.35` | `0.1355` | `1.1355` | `0.1086` | `< 1e-6` (`0.0`) | `0.6758` | `0.6922` | `1.0243` | `<= 0.7674` |
| Flag | `6.40` | `0.1478` | `1.1478` | `0.1401` | `< 1e-6` (`0.0`) | `0.6758` | `0.6699` | `0.9912` | `<= 0.7757` |

Both fixtures satisfy `L <= 0.25` (`1 + L <= 1.25`), `measured L <= analytic L`, zero level dependence at swap range, and `e_sway <= (1 + L) * e_rest` across all tested gust phases.

#### 600-Frame Gust No-Pop & Hysteresis No-Flicker Hashes

| Layer / Fixture | Swaps | Coarsenings / Re-entries | Holes / Overlaps / Unbalanced | Worst interior diffs (`> 2/255`) | Worst projected swap disp | 600-frame deterministic hash |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `cav-sim` cut (`Tree`, `L0..L2`) | `32` | `0` / `0` | `0` / `0` / `0` | — | — | `0x05378ccf6fed8cbf` |
| `cav-sim` cut (`Flag`, `L0..L2`) | `21` | `0` / `0` | `0` / `0` / `0` | — | — | `0xc4c8d2f3fb1a5963` |
| `cav-render` CPU rasterised (`Tree`) | `8` | `0` / `0` | `0` / `0` / `0` | `0` | `0.0570 px` | `0x17721677b666aaa9` |
| `cav-render` CPU rasterised (`Flag`) | `6` | `0` / `0` | `0` / `0` / `0` | `0` | `0.3433 px` | `0x74be2df9964952fd` |

#### Rest-Geometry Picking & Walk Collision Invariance

- **`cav_sim::sway_lt` (`World::cast` + `Occupancy::sweep`, calm `t = 0.0` vs gust `t ∈ {0.5, 2.35, 6.8, 9.75}`):**
  - `Tree`: `4/4` ray hits and walk sweep (`[73, 74, 1]`) bit-identical across all gust timestamps (`digest = 0xc6d0225e4bb09afd`).
  - `Flag`: `5/5` ray hits (`flag-banner` + `flagpole` `BodySpec 0`) and walk sweeps (`[73, 72, 25]` + flagpole sweep) bit-identical across all gust timestamps (`digest = 0x44d19d04d667703b`).
  - Paired control perturbed by active sway displacement `u(x_0, 2.35)` at the hit point shifted `World::cast` hit `(cell, t.to_bits())`.
- **`cav_app` (`tools::pick`, viewport click `shell.world_pick`, `occupancy::Matter` + `Walker`):** bit-identical `Picked` coordinates/targets and walker `feet`/`velocity` bits across calm (`wind = None`) and gust (`t ∈ {0.5, 2.35}`) for `Tree`, `Flag` banner, and `flagpole` (`Body(0)`).

#### Paired Failing Controls

| Control | Fixture | Measured Outcome | Criterion Verification |
| --- | --- | --- | --- |
| `PerLeafRandomPhaseControl` | `Tree` | `L = 1.1765`, `1 + L = 2.1765`; witness pair `0.0510 -> 0.1103 m` vs `(1 + L_smooth) * e_rest = 0.0526 m` | Breaks `1 + L <= 1.25` and `(1 + L_smooth) * e_rest` |
| `PerLeafRandomPhaseControl` | `Flag` | `L = 1.1765`, `1 + L = 2.1765`; witness pair `0.0510 -> 0.1110 m` vs `(1 + L_smooth) * e_rest = 0.0579 m` | Breaks `1 + L <= 1.25` and `(1 + L_smooth) * e_rest` |
| `LevelDependentSwayControl` (`d = 150 m`) | `Tree` | `level_diff = 0.2390 m`, jump `= 3.85 px` | Pops `> 1.0 px` at swap distance |
| `LevelDependentSwayControl` (`d = 150 m`) | `Flag` | `level_diff = 0.1742 m`, jump `= 2.81 px` | Pops `> 1.0 px` at swap distance |
| `LevelDependentSwayControl` (600f `tau = 16.0` sweep + `L1->L0 @ 18 m`) | `Tree` | `12.80 px` sweep max; `5058` interior diffs (`70685` non-sky interior px), `28.74 px` @ `18 m` | Pops `> 1.0 px` and `> 0` interior diffs |
| `LevelDependentSwayControl` (600f `tau = 16.0` sweep + `L1->L0 @ 18 m`) | `Flag` | `9.92 px` sweep max; `786` interior diffs (`37412` non-sky interior px), `18.09 px` @ `18 m` | Pops `> 1.0 px` and `> 0` interior diffs |

### 2.3 Verification Commands & Floors (Merged with `origin/main` `5341d183`)

All Cargo invocations ran via `C:\src\Cavendish-orch\cargo-s25.ps1`:

- `cargo fmt --all -- --check`: passed (`0` diffs).
- `cargo clippy --workspace --all-targets -- -D warnings`: passed (`0` warnings).
- `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`: passed.
- `cargo test -p cav-sim --lib -- --skip slow_`: `512 passed; 0 failed; 9 ignored; 37 filtered out` (including `3/3` `sway_lt::tests`).
- `cargo test -p cav-render --lib -- --skip gpu_ --skip slow_`: `235 passed; 0 failed; 4 ignored; 17 filtered out` (including `2/2` `sway_lt::tests`).
- `cargo test -p cav-render --test wgsl_grammar`: `3 passed; 0 failed`.
- `cargo test -p cav-render --test sway`: `7 passed; 0 failed`.
- `cargo test -p cav-render --test gpu_sway_nopop --no-run`: compiled cleanly (`3` GPU tests added; hardware execution left to coordinator).
- `cargo test -p cav-app --test editor s25::sway_lt_picking_and_walk_collision_use_rest_geometry -- --nocapture`: `1 passed; 0 failed`.
- `cargo test -p xtask -- --skip slow_`: `71 passed; 0 failed; 2 filtered out`.
- `xtask/floors.txt` updated off `origin/main` (`bafc84c6`): `quick 2404 -> 2410` (`+6`), `gpu 249 -> 252` (`+3`), `slow 95`, `oracle 72`.
- `plan/tasks.yaml`: `TASK-S25-65` marked `status: done`.

### 2.4 Dedicated GPU Hardware Verification (NVIDIA GeForce GTX 1660 SUPER)

Executed via `C:\src\Cavendish-orch\cargo-s25.ps1` (`cargo test -p cav-render --test gpu_sway_nopop -- --test-threads=1`):

- **Root-cause fixes uncovered by real GPU execution:**
  1. `crates/cav-render/src/world.rs` (`WorldGpu::prepare_list_with_hiz`): added `|| frame.empty.contains(&(level, key))` alongside `resident || frame.waiting.contains(&(level, key))` when resolving ancestor fallbacks for explicit cut lists, matching `WorldGpu::is_node_ready`. Previously, verified-empty `L0` sibling chunks caused their coarse `L1` parent brick to be re-inserted on top of already-refined `L0` children.
  2. `crates/cav-render/tests/gpu_sway_nopop.rs`: constructed `World::new(world_spec).with_coarse_mode(CoarseMode::Fraction)` (the production `TASK-S25-56` iso-0.5 coarse mode instead of the legacy `AnyCover` swelling control arm) and ensured the `LevelDependentSwayControl` snapshot captures a swap covering the swaying `target_pt`.
- **GTX 1660 SUPER result (`3 passed; 0 failed; finished in 27.21 s`):**
  - `gpu_sway_tree_600_frame_gust_nopop_and_controls`: **PASS** (`0` interior pixel diffs `> 2/255` across all 600 frames, `0` coarsenings/re-entries, deterministic 600-frame GPU hash, `LookSpec::data()` bit-identical, `LevelDependentSwayControl` pops `> 0` interior pixels).
  - `gpu_sway_flag_600_frame_gust_nopop_and_controls`: **PASS** (same checks).
  - `gpu_sway_surface_arena_l1_l2_nopop_and_level_control`: **PASS** (`L1 <-> L2` `SurfaceArena` gust swap `0` interior diffs, `LookSpec::data()` frozen, `LevelDependentSwayControl` pops `> 0` interior pixels on both `Tree` and `Flag`).
