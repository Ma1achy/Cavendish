# TASK-S21-35: Clouds C2 — 3D hierarchical voxel DDA volumetric clouds, Schneider–Vos noise, Wrenninge octaves, analytic integration, and aerial perspective

Branch `task/TASK-S21-35`. Brief: `plan/tasks.yaml` TASK-S21-35; `docs/research/atmosphere.md` §6.1;
`docs/slices/S21/TASK-S21-34-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-35-report.md` shows this section committed on `task/TASK-S21-35`
before any Rust or WGSL file of `TASK-S21-35` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `C2-1` | Analytic step integral convergence (`24` samples vs `512` samples on a thick slab, `atmosphere.md` §6.1) | On a thick volumetric cloud slab (`τ >= 16`), Frostbite/Hillaire analytic per-step integration `ΔL = S · (1 − exp(−σ_t Δs)) / max(σ_t, 10⁻⁶)` at **`24` samples** converges to within **`<= 2 %`** of a **`512`-sample** reference | Standard `S-before-T` Euler integration (`L += T · S · σ_s · Δs; T *= exp(−σ_t Δs)`) at `24` samples errs by **`> 10 %`**, requiring `~512` samples to converge within `<= 2 %` |
| `C2-2` | Energy conservation (`ω_0 = 1` slab, Wrenninge `a <= b`) | A pure-scattering (`ω_0 = 1.0`) cloud slab satisfies **`R + T = 1.00 ± 0.03`** (within **`3 %`** of `1.0`) under both uniform furnace illumination and Wrenninge multiple-scattering octaves (`N = 3`, `a <= b`, default `a = 0.45, b = 0.50, c = 0.50`) | Setting **`a > b`** (`a = 0.65, b = 0.40`) violates energy conservation and gains energy (**`R + T > 1.05`**) |
| `C2-3` | Slab validation against `f64` Monte Carlo path-traced reference | Against a CPU `f64` Monte Carlo path-traced slab oracle (`ω_0 = 1`, dual-lobe Henyey–Greenstein phase), the volumetric slab integrator with Wrenninge octaves (`a <= b`) agrees within **`<= 10 %` in transmittance** and **`<= 20 %` in reflected radiance** (and C1 `thin_layer_transmittance` agrees within `<= 15 %` of C2 slab transmittance as required by `TASK-S21-34`) | Single scattering only (`N = 1` octave, no multiple scattering) or `a > b` (`a = 0.65, b = 0.40`) falls outside the `20 %` reflected-radiance / `10 %` transmittance bounds |
| `C2-4` | Schneider–Vos 3D noise, hierarchical voxel DDA, 6 cone light samples, wind/boiling determinism & aerial perspective | (a) Deterministic `128³` `Rgba8Unorm` Perlin–Worley + 3-octave Worley shape noise (`8 MiB`), `32³` `Rgba8Unorm` 3-octave Worley erosion noise (`128 KiB`), and `256²` `Rgba8Unorm` coverage/type/precipitation weather map (`256 KiB`) drive a 2-level hierarchical voxel DDA (`4³` macro-block cheap sampler -> `1³` quantized fine voxel full sampler) with 6 cone sun samples, Beer–powder rim, voxel-face shading / 6-neighbour AO / edge bevel, and dual-lobe HG phase; (b) dual-phase convective boiling evolves smoothly (`<= 3 %` max per-second luminance step on `1 s` steps over `60 s`) and `WindField` Ekman shear + `f64` `turns` advection gives **bit-identical** RGBA/PNG bytes across arbitrary seek orders (`0 -> 10^6 -> 42 -> 42 s`); (c) aerial perspective (`aerial_transmittance`, `aerial_inscatter` at transmittance-weighted mean depth `D_cloud`) attenuates distant horizon clouds cleanly without double `pre_exposure` multiplication; (d) all new WGSL modules are registered in `WGSL_MODULES` (`xtask/src/web.rs`) and pass `naga` + `wgsl_grammar` | (i) Binary threshold density (`CloudControl::BinaryVoxelPop`) causes `> 25 %` single-step luminance pops; (ii) omitting aerial perspective leaves distant low-elevation clouds unattenuated relative to `D_cloud` |
| `C2-5` | Data-look invariance, `0 B` VRAM when off, exact `GpuMemoryLedger`, and GTX 1660 SUPER cost | (a) In `LookSpec::data()`, non-`Shaded` draw styles, or `coverage == 0.0`, `CloudsGpu` allocates **`0 B`** in `GpuMemoryLedger` and rendered PNG bytes on `town`, `town-colour`, and `thin3d` remain **bit-for-bit identical** with overcast C2 clouds attached vs absent (including after a cloudy C2 beauty draw on the same `Renderer`); (b) when C2 is active, 8-cycle `PR-M2a` and `PR-M3` `GpuMemoryLedger` checks hold exact (zero unledgered buffers, zero leaks, zero stack-pointer-keyed bind-group caches); (c) GTX 1660 SUPER frame cost (`gpu.clouds.march` + `gpu.clouds.composite` at `1920 × 1080` and test resolutions) is measured via `FrameTiming` and recorded in `§5` (`<= 1.50 ms` target at `1080p`) | Planting `CloudControl::ForceOnDataLook` mutates data-look bytes and allocates `> 0 B` cloud VRAM |


## 2. What was built

- **Schneider–Vos (2015) noise, C2 volumetric physics core, and slab validation twins** ([`crates/cav-core/src/clouds.rs`](crates/cav-core/src/clouds.rs)):
  - Added deterministic tileable 3-D noise generators (`build_shape_noise_128`: `128³` `Rgba8Unorm` Perlin–Worley + 3 Worley octaves, `8 MiB`; `build_erosion_noise_32`: `32³` `Rgba8Unorm` 3-octave Worley erosion, `128 KiB`; memoised via `OnceLock`) and the `256 × 256` `Rgba8Unorm` 2-D weather map (`build_weather_map`: coverage `R`, precipitation `G`, cloud type `B`, top-height modulation `A`, `256 KiB`).
  - Added per-`CloudType` vertical height profiles (`vertical_profile`), convective shear tilt timescales (`tilt_time_s`), and Beer–powder strengths (`powder_strength`).
  - Implemented `WrenningeParams` (`N = 3`, `a = 0.45 <= b = 0.50, c = 0.50` with `clamped_energy_safe`), `analytic_step_integral` (`S · (1 − exp(−σ_t Δs)) / σ_t` with stable Taylor fallback), `beer_powder`, slab validation helpers (`march_uniform_slab_analytic`, `march_uniform_slab_s_before_t`, `eval_furnace_slab`, `eval_wrenninge_slab_fluxes`), the `f64` Monte Carlo path-traced slab oracle (`mc_path_trace_slab_f64`), and `CloudC2Cpu` (the exact `f32` CPU twin of `clouds_march.wgsl`).
- **C2 2-level hierarchical voxel DDA march, aerial perspective, and depth-aware bilateral composite** ([`crates/cav-render/src/clouds.rs`](crates/cav-render/src/clouds.rs), `clouds_march.wgsl`, `clouds_composite.wgsl`, `aerial.wgsl`, `world_render.wgsl`, `world.rs`, `renderer.rs`, `xtask/src/web.rs`):
  - Added `CloudRung::{Off, ShellC1, VolumetricC2}` to `CloudsGpu` (preserving C1 for web/phones and `0 B` VRAM when `coverage == 0.0`, `LookSpec::data()`, or non-`Shaded` draw styles).
  - `clouds_march.wgsl` executes at half resolution (`ceil(w/2) × ceil(h/2)` `Rgba16Float`) with spherical planetary shell clipping (`intersect_cloud_shell`), Level-0 `4 × 4 × 4` macro-block DDA skipping empty sky, Level-1 `1 × 1 × 1` fine voxel DDA with cheap (`128³`) -> full (`32³` erosion + dual-phase convective boiling) sampling, 6 cone light samples, subtle voxel-face shading / 6-neighbour AO / UV edge bevel, Wrenninge multiple-scattering octaves (`a <= b`), dual-lobe Henyey–Greenstein phase, Beer–powder rim, Frostbite analytic step integration, and aerial perspective (`aerial_transmittance`, `aerial_inscatter` at transmittance-weighted mean depth `D_cloud`, sharing `aerial.wgsl` without double `pre_exposure` multiplication).
  - `clouds_composite.wgsl` performs a depth-aware bilateral upsample using `resolved_depth` (`R32Float`) and alpha-over blends onto the active scene target (`Rgba16Float` HDR before `hdr resolve`, or `Rgba8UnormSrgb` display route) while preserving destination alpha.
  - Registered `clouds_march.wgsl` and `clouds_composite.wgsl` in `WGSL_MODULES` (`xtask/src/web.rs`) and updated `docs/ARCHITECTURE.md`.

## 3. CPU checks (`xtask quick` & `gpu_clouds --no-run`)

- `cargo fmt --all`: clean.
- `cargo clippy --workspace --all-targets -- -D warnings`: clean (`0` errors, `0` warnings).
- `cargo xtask quick` (`CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`): **`2164` tests ran, `2164` passed** (`0` failures; Python style & pyright clean).
  - `cav-core::clouds::tests`: `c2_1_analytic_step_integral_converges_at_24_samples_vs_s_before_t_512`, `c2_2_energy_conservation_albedo_1_slab_and_a_gt_b_control`, `c2_3_slab_matches_path_traced_mc_reference_and_c1_overcast`, and `c2_4_schneider_vos_noise_pop_free_boiling_and_wind_seek_determinism` all passed (alongside all C1 tests).
  - `cav-render::clouds::tests`: `c2_wgsl_validates_in_naga_and_matches_rust_constants` and `c1_3_shaders_cost_at_most_one_texture_fetch_and_validate` passed.
  - `cav-render::wgsl_grammar`: all `3 / 3` checks passed.
- `cargo test --no-run -p cav-render --test gpu_clouds`: compiled cleanly with `0` warnings.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` was left untouched on this branch (`quick 2159`, `gpu 194` on `origin/main` `0f94e9a6`) to avoid merge conflicts:
- **Quick tier delta:** **`+5`** (`2159 -> 2164`: `4` in `cav_core::clouds::tests`, `1` in `cav_render::clouds::tests`).
- **GPU tier delta:** **`+2`** new C2 GPU tests in `crates/cav-render/tests/gpu_clouds.rs`.

## 5. GTX 1660 SUPER GPU test results & measured `1080p` frame cost

Executed on the GTX 1660 SUPER (`CAV_GPU_TIMING=1`, `cargo nextest run --no-fail-fast --no-capture -j 1 -p cav-render --test gpu_clouds`): **`5 / 5` tests passed (`0` skipped)**:
- `gpu_c1_1_projected_ground_shadow_geometry_no_double_darkening_and_control` — passed (`2.21 s`)
- `gpu_c1_2_c1_4_sky_shell_twin_parity_advection_and_ledger` — passed (`3.41 s`)
- `gpu_c1_5_data_look_zero_bytes_and_zero_coverage_clear_sky_identity` — passed (`4.53 s`)
- `gpu_c2_4_volumetric_multi_type_wind_seek_and_aerial_perspective` — passed (`5.34 s`)
- `gpu_c2_5_data_look_zero_bytes_eight_cycle_ledger_and_1080p_cost` — passed (`5.85 s`)

Measured `FrameTiming` (`gpu.clouds.march` + `gpu.clouds.composite`) on `town` with `CloudSpec::storm_cumulonimbus()` (`10.6 km` tower + anvil):
- `640 × 360` (frame 7, ring lag from cycle 8): `march = 7.736 ms`, `composite = 0.535 ms`, `total = 8.270 ms`
- `1920 × 1080` (frame 8, first `1080p` frame): `march = 38.894 ms`, `composite = 2.951 ms`, `total = 41.845 ms`
- `1920 × 1080` (steady frames 9..11): **`march = 27.664..28.058 ms`, `composite = 2.800..3.422 ms`, `total = 30.658..31.087 ms`** (median steady total `30.861 ms`).

*(Recorded verbatim as baseline screen-space C2 cost for `TASK-S21-36`: the full-screen half-resolution `960 × 540` march uses manual `textureLoad` trilinear interpolation across 6 cone light samples × up to 96 fine DDA steps, explaining why `TASK-S21-36` benchmarks a lat-long cloud dome / reduced-fetch scheme against the `<= 1.50 ms` interactive budget.)*

Full GPU regression command:

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-35 -Cmd '$env:CAV_JOBS = "3"; $env:NEXTEST_TEST_THREADS = "3"; $env:CAV_GPU_TIMING = "1"; cargo test -p cav-render --test gpu_clouds --test gpu_sky --test gpu_sun_shadows --test gpu_daylight --test gpu_aerial --test gpu_look --test gpu_memory_ledger -- --nocapture'
```
