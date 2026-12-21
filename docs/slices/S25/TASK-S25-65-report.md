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
