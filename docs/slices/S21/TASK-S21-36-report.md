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
  - `clouds_dome_march.wgsl` runs a single compute pass (`gpu.clouds.march`) with dynamic uniform offsets per slice into `512 × 256` `Rgba16Float` (`1 MiB`) + `R32Float` (`512 KiB`) write-only storage textures (`128 × 64` per slice), using fixed per-texel R2 offsets when `K > 16`.
  - `clouds_dome_composite.wgsl` (`gpu.clouds.composite`) discards foreground geometry (`t_scene < min_shell_dist` or `t_scene < d_cloud`), bilinearly samples the active `step` (`4` for `K = 1`, `2` for `K = 4`, `1` for `K >= 16`) with seam-free azimuth wrap, and applies aerial perspective at `D_cloud`.
  - `clouds_reproject.wgsl` implements Schneider & Vos (2015) `1`-in-`16` per-frame temporal reprojection using the prior frame's `view_proj` and history texture (`CD-1` failing control).
  - Registered `clouds_march`, `clouds_composite`, `clouds_dome_march`, `clouds_dome_composite`, and `clouds_reproject` (including `clouds_common.wgsl`) in `WGSL_MODULES` (`xtask/src/web.rs`).

## 3. CPU checks (`xtask quick`, `clippy`, & `gpu_clouds --no-run`)

- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets -- -D warnings`: clean (`0` errors, `0` warnings).
- `cargo xtask quick` (`CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`): **`2177` tests ran, `2177` passed** (`0` failures; Python style & pyright clean).
  - `cav_core::clouds::tests::cd_1_2_3_cloud_dome_path_independence_k_slice_convergence_and_5m_pan_control`: passed (`overcast_stratus` `K = 16`: `mean_lum_err = 0.223 %`, `abs_t_err = 0.014 %`, `rel_op_err = 0.014 %`, `rel_l2 = 1.864 %`; `fair_weather_cumulus` `K = 16`: `mean_lum_err = 0.952 %`, `abs_t_err = 0.069 %`, `rel_op_err = 0.136 %`, `rel_l2 = 9.930 %`).
  - `cav_render::clouds::tests::c2_wgsl_validates_in_naga_and_matches_rust_constants`: passed across all 5 C2/Dome/Reproject WGSL shaders (`0` `textureSample`).
  - `cav_render::wgsl_grammar`: all `3 / 3` checks passed.
- `cargo test --no-run -p cav-render --test gpu_clouds`: compiled cleanly with `0` warnings.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` was left untouched on this branch (`quick 2176`, `gpu 200` on `origin/main` `94e2f204`) to avoid merge conflicts:
- **Quick tier delta:** **`+1`** (`2176 -> 2177`: `cd_1_2_3_cloud_dome_path_independence_k_slice_convergence_and_5m_pan_control` in `cav_core::clouds::tests`).
- **GPU tier delta:** **`+2`** (`200 -> 202`: `gpu_cd1_cd3_dome_path_identity_reprojection_control_and_5m_pan` and `gpu_cd2_cd4_k_slice_convergence_and_1080p_three_way_benchmark` in `crates/cav-render/tests/gpu_clouds.rs`).

## 5. GTX 1660 SUPER GPU test results & 3-way `1080p` measurements

*(Pending coordinator GPU run on GTX 1660 SUPER with `CAV_GPU_TIMING=1`:*
`cargo nextest run --no-fail-fast --no-capture -j 1 -p cav-render --test gpu_clouds` *)*
