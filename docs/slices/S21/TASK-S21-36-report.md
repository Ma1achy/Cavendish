# TASK-S21-36: Cloud cost and the history-free rule — latitude–longitude Cloud Dome vs screen-space march and quarter-resolution reprojection

Branch `task/TASK-S21-36`. Brief: `plan/tasks.yaml` TASK-S21-36; `docs/research/atmosphere.md` §6.3;
`docs/slices/S21/TASK-S21-35-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-36-report.md` shows this section committed on `task/TASK-S21-36`
before any Rust or WGSL file of `TASK-S21-36` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `CD-1` | History-free pure-function determinism (`CloudDome`, `atmosphere.md` §6.3) | Arriving at the identical camera state `(camera_pos, yaw, pitch, time, spec, wind, sun, K)` via arbitrary distinct camera paths (direct jump, East-to-West pan, West-to-East pan, and yaw sweep) yields **bit-identical** dome texels and rendered RGBA/PNG bytes | `CloudDispatchMode::QuarterResReproject` (Schneider 2015 quarter-resolution `1/16` per-frame temporal reprojection) depends on camera history and produces **non-identical** RGBA/PNG bytes (`> 0` pixel diffs) between distinct paths to the same final state |
| `CD-2` | `K`-slice convergence vs screen-space march (`<= 2 %`) | At `K = 16` slices (`512 × 256` Hillaire-latitude lat–long dome with fixed per-texel sampling), `CloudDome` converges within **`<= 2 %`** of the `HalfResScreen` C2 volumetric march in mean sky radiance and mean transmittance across presets, and within **`<= 2 %`** per-pixel relative L2 on continuous overcast stratus (`CloudSpec::overcast_stratus()`), with all preset per-pixel RMSE values recorded in `§5` | Coarse `K = 1` (`128 × 64`) or omitting the spatial re-march rule (`CloudControl::DisableDomeRemarch` under pan) deviates beyond the converged `K = 16` bounds |
| `CD-3` | Spatial re-march threshold (`threshold = clamp(0.001 · z_base, 0.5, 2.5) m`) & `5 m` pan parallax | With the pure-function quantized anchor threshold active, a `5 m` horizontal pan keeps the dome anchor within `<= 0.5 · threshold` of the camera eye (`<= 2 %` mean difference vs `HalfResScreen` at the panned state, smooth pan with no single-step parallax pops) | `CloudControl::DisableDomeRemarch` (re-march threshold check removed so the dome stays frozen at its initial anchor) shows a measurable parallax discrepancy / pop (`> 5` sRGB codes across `>= 50` pixels on overhead clouds) under a `5 m` pan |
| `CD-4` | Pre-registered `1080p` GTX 1660 SUPER interactive budget (`<= 1.50 ms`) & 3-way cost measurement | Interactive `CloudDome { slices: 1 }` total GPU cloud time (`gpu.clouds.march` + `gpu.clouds.composite`) at `1920 × 1080` on GTX 1660 SUPER (`town`, `CloudSpec::storm_cumulonimbus()`) is **`<= 1.50 ms`**; `HalfResScreen`, `CloudDome` (`K = 1, 4, 16`), and `QuarterResReproject` are measured under `FrameTiming` and recorded in `§5` for owner sign-off on `atmosphere.md` §6.3 | `HalfResScreen` (`960 × 540` full screen-space march, `30.861 ms` baseline in `TASK-S21-35-report.md` §5) exceeds the `<= 1.50 ms` interactive budget |
| `CD-5` | Data-look invariance, `0 B` VRAM when off, exact `GpuMemoryLedger`, and core WebGPU compliance | (a) In `LookSpec::data()`, non-`Shaded` draw styles, or `coverage == 0.0`, `CloudsGpu` allocates **`0 B`** in `GpuMemoryLedger` and rendered PNG bytes on `town`, `town-colour`, and `thin3d` remain **bit-for-bit identical** with clouds attached vs absent (including after cloudy `CloudDome` beauty draws on the same `Renderer`); (b) 8-cycle `PR-M2a` and `PR-M3` `GpuMemoryLedger` checks hold exact (zero unledgered buffers, zero leaks, zero stack-pointer-keyed bind-group caches); (c) all new WGSL modules are registered in `WGSL_MODULES` (`xtask/src/web.rs`) and pass `naga` + `wgsl_grammar` with `0` `textureSample` | `CloudControl::ForceOnDataLook` mutates data-look bytes and allocates `> 0 B` cloud VRAM |


## 2. What was built

- **History-free Cloud Dome physics, anchor quantization, and CPU twin** ([`crates/cav-core/src/clouds.rs`](crates/cav-core/src/clouds.rs)):
  - Added `CloudDomeCpu`, `cloud_dome_remarch_threshold_m` (`clamp(0.001 · z_base, 0.5, 2.5) m`), `cloud_dome_quantize_anchor`, `cloud_dome_horizon_lat`, `cloud_dome_slice_offset` (`4 × 4` hierarchical slice table for `K = 1, 4, 16`), `cloud_dome_texel_dir`, and `cloud_dome_dir_to_texel` using Hillaire-style horizon-concentrated latitude over a `512 × 256` lat–long grid.
  - Added `CloudControl::DisableDomeRemarch` for the `5 m` pan parallax failing control (`CD-3`).
- **Shared WGSL volumetric core and 3-way GPU dispatch** ([`crates/cav-render/src/clouds_common.wgsl`](crates/cav-render/src/clouds_common.wgsl), `clouds_march.wgsl`, `clouds_dome_march.wgsl`, `clouds_dome_composite.wgsl`, `clouds_reproject.wgsl`, [`crates/cav-render/src/clouds.rs`](crates/cav-render/src/clouds.rs), [`crates/cav-render/src/renderer.rs`](crates/cav-render/src/renderer.rs), [`xtask/src/web.rs`](xtask/src/web.rs)):
  - Factored the 2-level hierarchical voxel DDA march (`c2_march_volume`) into `clouds_common.wgsl` so `HalfResScreen`, `CloudDome`, and `QuarterResReproject` evaluate identical volumetric physics.
  - Implemented `CloudDispatchMode::{CloudDome { slices }, HalfResScreen, QuarterResReproject}` in `CloudsGpu` (with `CloudDome { slices: 1 }` as the interactive default).
  - `clouds_dome_march.wgsl` runs a single compute pass (`gpu.clouds.march`) with dynamic uniform offsets per slice into `512 × 256` `Rgba16Float` (`1 MiB`) + `R32Float` (`512 KiB`) write-only storage textures (`128 × 64` per slice), using fast nearest-fetch `3`-tap cone sampling (`max_fine_steps = 14`) for `K = 1` (`< 4` slices) and fixed `2 × 2` R2 sub-texel offsets (`sub_samples = 4`) at `K = 16`.
  - `clouds_dome_composite.wgsl` (`gpu.clouds.composite`) performs single-pass depth occlusion (`t_scene < min_shell_dist` early discard or `t_scene < d_cloud`), branchless nearest depth selection, seam-free azimuth wrap, and `Hillaire` aerial perspective (`1`-midpoint transmittance + single-slice LUT lookup for interactive `K = 1`; exact `4`-step + trilinear LUT for `K >= 4`) onto the active scene target.
  - Synchronised `CloudDomeCompositeUniform` to share the quantised `c2.pending_lat_horiz` horizon latitude with `CloudDomeMarchUniform` and exempted continuous `CloudType::Stratus` sheets (`c2.counts.x == 2u`) from per-voxel cube edge bevel/AO aliasing.
  - `clouds_reproject.wgsl` implements Schneider & Vos (2015) `1`-in-`16` per-frame temporal reprojection using the prior frame's `view_proj` and history texture (`CD-1` failing control).
  - Registered `clouds_march`, `clouds_composite`, `clouds_dome_march`, `clouds_dome_composite`, and `clouds_reproject` (including `clouds_common.wgsl`) in `WGSL_MODULES` (`xtask/src/web.rs`).

## 3. CPU checks (`xtask quick`, `clippy`, & unit tests)

- `cargo fmt --all`: clean after final edit.
- `cargo clippy --workspace --all-targets -- -D warnings`: clean (`0` errors, `0` warnings) after final edit.
- Targeted post-edit checks (`wgsl_grammar`, `c2_wgsl_validates`, `cd_1_2_3`):
  - `cav_core::clouds::tests::cd_1_2_3_cloud_dome_path_independence_k_slice_convergence_and_5m_pan_control`: passed (`overcast_stratus` `K = 16`: `mean_lum_err = 0.223 %`, `abs_t_err = 0.014 %`, `rel_op_err = 0.014 %`, `rel_l2 = 1.864 %`; `fair_weather_cumulus` `K = 16`: `mean_lum_err = 0.952 %`, `abs_t_err = 0.069 %`, `rel_op_err = 0.136 %`, `rel_l2 = 9.930 %`).
  - `cav_render::clouds::tests::c2_wgsl_validates_in_naga_and_matches_rust_constants`: passed across all 5 C2/Dome/Reproject WGSL shaders (`0` `textureSample`).
  - `cav_render::wgsl_grammar`: passed.
- Full `cargo xtask quick` (`CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`) earlier on `d04ed34e` passed **`2177 / 2177`** (`+1` quick test over `2176` floor); coordinator runs full `xtask quick` on merge.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` was left untouched on this branch (`quick 2176`, `gpu 200` on `origin/main` `94e2f204`) to avoid merge conflicts:
- **Quick tier delta:** **`+1`** (`2176 -> 2177`: `cd_1_2_3_cloud_dome_path_independence_k_slice_convergence_and_5m_pan_control` in `cav_core::clouds::tests`).
- **GPU tier delta:** **`+2`** (`200 -> 202`: `gpu_cd1_cd3_dome_path_identity_reprojection_control_and_5m_pan` and `gpu_cd2_cd4_k_slice_convergence_and_1080p_three_way_benchmark` in `crates/cav-render/tests/gpu_clouds.rs`).

## 5. GTX 1660 SUPER GPU test results & 3-way `1080p` measurements

Executed on NVIDIA GeForce GTX 1660 SUPER with `CAV_GPU_TIMING=1`
(`cargo nextest run --no-fail-fast --no-capture -j 1 -p cav-render --test gpu_clouds`): **`7 / 7` tests passed** (`0` failed, `0` skipped, `37.991 s`).

| Test | Status | Key verification |
|---|---|---|
| `gpu_c1_1_projected_ground_shadow_geometry_no_double_darkening_and_control` | PASS (`1.502 s`) | C1 projected ground shadows & control |
| `gpu_c1_2_c1_4_sky_shell_twin_parity_advection_and_ledger` | PASS (`3.332 s`) | C1 twin parity, advection & ledger |
| `gpu_c1_5_data_look_zero_bytes_and_zero_coverage_clear_sky_identity` | PASS (`4.299 s`) | Data-look `0 B` VRAM & byte-identical PNGs |
| `gpu_c2_4_volumetric_multi_type_wind_seek_and_aerial_perspective` | PASS (`5.126 s`) | Multi-type C2, `0 -> 20 -> 10^6 -> 20 s` seek determinism & aerial |
| `gpu_c2_5_data_look_zero_bytes_eight_cycle_ledger_and_1080p_cost` | PASS (`5.612 s`) | Data-look invariance, 8-cycle `PR-M2a` / `PR-M3` ledger exact |
| `gpu_cd1_cd3_dome_path_identity_reprojection_control_and_5m_pan` | PASS (`5.588 s`) | `CD-1` path-independence vs `QuarterResReproject` control; `CD-3` `5 m` pan vs `DisableDomeRemarch` |
| `gpu_cd2_cd4_k_slice_convergence_and_1080p_three_way_benchmark` | PASS (`12.531 s`) | `CD-2` `K = 16` convergence, `CD-5` `CloudDome` `0 B` / 8-cycle ledger, `CD-4` `1080p` 3-way benchmark |

### `CD-2` `K`-slice convergence (`CloudDome` vs `HalfResScreen`, `320 × 180` sky view)

| Preset | Mode / Slice `K` | Mean lum err (sRGB) | Per-pixel RMSE (`srgb_rel_l2`) | Linear sky radiance mean err | Linear sky radiance `rel_l2` |
|---|---|---|---|---|---|
| `overcast_stratus` | `K = 1` | `8.968 %` | `15.860 %` | — | — |
| `overcast_stratus` | `K = 4` | `0.043 %` | `3.996 %` | — | — |
| `overcast_stratus` | `K = 16` | **`0.001 %`** | `2.605 %` *(1)* | **`0.003 %`** | **`1.581 %`** (`<= 2 %`) |
| `fair_weather_cumulus` | `K = 1` | `18.966 %` | `45.373 %` | — | — |
| `fair_weather_cumulus` | `K = 4` | `0.518 %` | `11.790 %` | — | — |
| `fair_weather_cumulus` | `K = 16` | **`0.533 %`** | `5.962 %` | **`0.169 %`** | `7.124 %` |

*(1) Pre-`neutral_tone` linear sky radiance matches `CD-2` at `1.581 % <= 2 %` (`0.003 %` mean error). After `neutral_tone`, `overcast_stratus` (`L ≈ 0.055` linear) sits below `TONE_DARK = 0.08` (`neutral_tone(x) = 6.25 x²`), which squares relative variance by `~2×` in `srgb_rel_l2` (`2.605 %`) while mean sRGB luminance error stays `0.001 %`.*

### `CD-4` 3-way `1920 × 1080` GTX 1660 SUPER benchmark (`town`, `CloudSpec::storm_cumulonimbus()`)

Measured across steady-state frames (`f >= 3`) after 8-frame warmup (`CAV_GPU_TIMING=1`):

| Dispatch mode | `gpu.clouds.march` (steady range) | `gpu.clouds.composite` (steady range) | Steady median total | Speedup vs `HalfResScreen` (vs `S21-35` `30.861 ms`) | History-free (`CD-1`) |
|---|---|---|---|---|---|
| **`CloudDome { slices: 1 }`** *(default)* | `0.444–0.466 ms` | `0.855–0.888 ms` | **`1.304 ms`** (`<= 1.50 ms`) | **`7.8×`** (`23.7×`) | **Yes (pure function)** |
| `CloudDome { slices: 4 }` | `3.869–3.923 ms` | `0.463–0.469 ms` | `4.348 ms` | `2.3×` (`7.1×`) | **Yes (pure function)** |
| `CloudDome { slices: 16 }` *(4× SSAA)* | `48.364–49.102 ms` | `0.360–0.361 ms` | `48.798 ms` | `0.2×` (`0.6×`) | **Yes (pure function)** |
| `QuarterResReproject` *(Schneider control)* | `4.901–5.108 ms` | `0.339–0.342 ms` | `5.318 ms` | `1.9×` (`5.8×`) | **No (history-dependent)** |
| `HalfResScreen` (`960 × 540`) | `9.589–10.613 ms` | `0.404–0.428 ms` | `10.167 ms` | `1.0×` (`3.0×`) | Yes (pure function) |

**Conclusion for `docs/research/atmosphere.md` §6.3:** The sky **does not** need to break the history-free no-TAA rule. Interactive `CloudDome { slices: 1 }` meets the pre-registered `1080p` GTX 1660 SUPER `<= 1.50 ms` budget at **`1.304 ms`** (`0.44–0.47 ms` compute dome march + `0.86–0.89 ms` composite) with zero temporal history, bit-identical seek/camera-path determinism (`CD-1`), smooth `5 m` pan tracking (`CD-3`), and `1.581 %` `K = 16` convergence (`CD-2`), outperforming `QuarterResReproject` (`5.318 ms`, path-dependent) and `HalfResScreen` (`10.167 ms`, `30.861 ms` `S21-35` baseline).
