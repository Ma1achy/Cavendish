# TASK-S21-34: Clouds C1 — 2D voxel-cell cloud shell, wind advection, silver lining, overcast, and projected ground shadows

Branch `task/TASK-S21-34`. Brief: `plan/tasks.yaml` TASK-S21-34; `docs/research/atmosphere.md` §6.2 & §6.4;
`docs/extending/a-look-layer.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-34-report.md` shows this section committed on `task/TASK-S21-34`
before any Rust or WGSL file of `TASK-S21-34` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `C1-1` | Projected ground shadow geometry (`offset = h / tan(elevation)` within `1` cell, `atmosphere.md` §6.2 & §6.4) | For a cloud shell at altitude `h` (`m` AGL) above a flat ground plane under sun elevation `e > 3°` and azimuth `φ`, the projected cloud shadow lands along `-sun_dir.xy` at horizontal offset `h / tan(e)` within **`<= 1` voxel cell** (`64 m` for `16 384 m / 256`) on both the CPU `f32` twin and the GPU `world_render` draw (`gpu_clouds.rs`), multiplying `sun_vis` alone so overlapping S21-03 building shadows suffer zero double darkening (`<= 1` sRGB code difference vs building shadow alone) and S21-10 lamps stay unchanged (`0 %` change) | Planting `CloudControl::IgnoreSunElevation` (ignoring `h / tan(e)` and dropping the shadow vertically at `dx = 0, dy = 0`) places the ground shadow directly below the cloud instead of offset by `h / tan(e)`, missing the true shadow footprint by **`> 10` cells** (`> 640 m` at `h = 1 200 m, e = 30°`) |
| `C1-2` | Overcast (`coverage = 1.0`) thin-layer transmittance & sunset/silver-lining lighting (`atmosphere.md` §6.2) | Under `coverage = 1.0` (`Overcast`), every sky cell is covered (`density > 0`) and the transmitted sun factor follows the two-stream thin-layer transmittance `T_thin(τ, g_eff) = 1 / (1 + 0.75 * (1 - g_eff) * τ)` within **`<= 1e-5`** on CPU (`<= 15 %` of the volumetric layer once `TASK-S21-35` lands) and dims the ground sun term proportionally; dual-lobe Henyey–Greenstein (`g0 > 0, g1 < 0`) creates a strictly brighter forward silver lining looking toward the sun (`cos θ > 0.95`) than perpendicular (`cos θ = 0`) by **`>= 1.5×`** in linear radiance; at solar elevation `2°`, Hillaire `Transmittance` shifts cloud top colour to warm sunset (`B / R < 0.05`) | (i) Replacing `T_thin` with unattenuated `1.0` or Beer-Lambert `exp(-τ)` at `τ = 16` misses the thin-layer transmittance by **`> 80 %`**; (ii) isotropic phase (`g0 = g1 = 0`) removes the forward silver lining (`ratio == 1.0 < 1.5×`); (iii) constant white `[1, 1, 1]` sun keeps `B / R >= 0.8` at `2°` sunset |
| `C1-3` | At most one texture fetch per pixel & core WebGPU WGSL hygiene | In both `clouds_c1.wgsl` (`fs_sky` shell evaluation) and `clouds_shadow.wgsl` (`cloud_shadow_visibility` ground shadow lookup), the cloud layer executes **at most `1` texture fetch per pixel** (`textureLoad` on `cloud_coverage_tex`, `0` `textureSample` calls, core WebGPU without `float32-filterable`), all new `.wgsl` files are registered in `WGSL_MODULES` (`xtask/src/web.rs`), and pass `naga` validation plus `wgsl_grammar` | Adding a second texture fetch (`textureLoad`/`textureSample`) or omitting a `.wgsl` file from `WGSL_MODULES` fails the static WGSL fetch-count / `WGSL_MODULES` gate |
| `C1-4` | Wind-coupled deterministic advection & bit-identical repeatability (`WindField`) | `CloudWindProfile` couples to `cav_core::wind::WindField` / `WindSpec` with Ekman-spiral altitude veering and modular `f64` `time::turns` advection (`0` drift up to `t = 10^8 s`); at wind speed `U(z) > 0`, cloud pattern translates downwind by `U(z) · Δt ± 1` cell over `Δt = 20 s`; two consecutive GPU frames and arbitrary seek paths (`0 -> 10^6 -> 42 -> 42 s`) produce **bit-for-bit identical** PNG/RGBA bytes | Unwrapped `f32` accumulation or ignoring `WindField` breaks seek determinism or leaves cloud centroid stationary (`0` cells moved under `U = 15 m/s, Δt = 20 s`) |
| `C1-5` | `coverage = 0` clear-sky identity, data-look invariance & `0 B` VRAM | (a) With `coverage == 0.0` (clear sky), `LookSpec::beauty()` allocates **`0 B`** for `CloudsGpu` and produces **bit-for-bit identical** PNG/RGBA bytes to `clouds: false` (`clear sky`); (b) with `LookSpec::data()` (or `None`, or non-`Shaded` draw styles `Flat`, `Wireframe`, `XRay`, `Paper`), even with `CloudSpec::overcast_stratus()` attached, `CloudsGpu` allocates **`0 B`** in `GpuLedger` and rendered PNG bytes on `town`, `town-colour`, and `thin3d` remain **bit-for-bit identical** to pre-`TASK-S21-34` (including after a cloudy beauty draw on the same `Renderer`); (c) `LookSpec::clouds` (`bool`, `false` in `data()`, `true` in `beauty()`, `shifts_colours: true` in `LookSpec::layers()`) round-trips through JSON, RON, and `JsonSchema` | (i) Setting `coverage > 0.0` (`FairWeatherCumulus` or `OvercastStratus`) alters `>= 500` sky/ground pixels away from clear sky; (ii) planting `CloudControl::ForceOnDataLook` mutates data-look bytes and allocates `> 0 B` VRAM |


## 2. What was built

- **Shared cloud & wind physics core** ([`crates/cav-core/src/clouds.rs`](crates/cav-core/src/clouds.rs)):
  - Added `CloudType` (`Cumulus`, `Stratocumulus`, `Stratus`, `Altocumulus`, `Cirrus`, `Cumulonimbus`) with meteorological altitude bounds, anisotropic `TASK-S21-35` voxel pitches, Hess–Koepke–Schult extinctions, single-scatter albedos, dual-lobe Henyey–Greenstein phase parameters `(g0, g1, w)`, and C1 optical depths, plus `CloudSpec` (`clear()`, `fair_weather_cumulus()`, `overcast_stratus()`, `breezy_cirrus()`, `storm_cumulonimbus()`).
  - Added `CloudWindProfile`, coupled to `cav_core::wind::WindSpec` / `AnalyticWind` and `WindField`, modelling Ekman-spiral veering (`22°`, `H_ekman = 1 200 m`), power-law shear (`α_c = 0.14`), optional jet ramp, and zero-drift `f64` modular advection via `cav_core::time::turns`.
  - Implemented deterministic `256 × 256` quantized voxel-cell coverage tile generation (`build_coverage_tile`), two-stream `thin_layer_transmittance(τ, g_eff)`, `dual_lobe_hg`, Hillaire direct solar transmittance at cloud altitude, and `CloudC1Cpu` (the `f32` CPU twin of `clouds_c1.wgsl` and `clouds_shadow.wgsl`).
- **`LookSpec::clouds` & `ResolvedLook::clouds`** ([`crates/cav-sim/src/look.rs`](crates/cav-sim/src/look.rs), [`crates/cav-render/src/look.rs`](crates/cav-render/src/look.rs)):
  - Added `clouds: bool` (`false` in `LookSpec::data()`, `true` in `LookSpec::beauty()`, `shifts_colours: true` in `LookSpec::layers()`), resolved behind `DrawStyle::Shaded` in `ResolvedLook::of`.
- **C1 GPU cloud shell & projected ground shadows** ([`crates/cav-render/src/clouds.rs`](crates/cav-render/src/clouds.rs), `clouds_c1.wgsl`, `clouds_shadow.wgsl`, `sky.rs`, `sky.wgsl`, `sun_shadow.rs`, `sun_shadow.wgsl`, `world_render.wgsl`, `world.rs`, `renderer.rs`, `xtask/src/web.rs`):
  - `CloudsGpu` lazily allocates its `256 × 256` `R8Unorm` (`64 KiB`) coverage texture and uniforms (`96 B` sky + `64 B` shadow) only when `ResolvedLook::clouds` is true and `coverage > 0.0` (staying at `0 B` in `LookSpec::data()`, non-`Shaded` styles, and clear sky `coverage = 0.0`).
  - `clouds_c1.wgsl` evaluates the curved spherical shell at `altitude_m` AGL inside `fs_sky` (`@group(1)` of `SkyPipelines`) with **1 `textureLoad` fetch per pixel**, Hillaire solar transmittance, sky ambient, dual-lobe HG silver lining, overcast deck at `coverage = 1.0`, and smooth horizon fade.
  - `clouds_shadow.wgsl` projects ground shadows along `sun_dir` (`offset = h / tan(elevation)`) inside `@group(3)` of `WorldPipelines` with **1 `textureLoad` fetch per pixel**, multiplying `sun_vis` alone in `shade_lit` / `shade_ao_shadowed` (no double darkening with S21-03 building shadows, no effect on S21-10 lamps or sky ambient).
  - Registered `clouds_c1.wgsl` and `clouds_shadow.wgsl` in `WGSL_MODULES` (`xtask/src/web.rs`) and documented the layer in `docs/ARCHITECTURE.md`.

## 3. CPU checks (`xtask quick` & `gpu_clouds --no-run`)

- `cargo fmt --all`: clean.
- `cargo xtask quick` (`CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`): **`2141` tests ran, `2141` passed** (`0` failures; `clippy --workspace --all-targets -- -D warnings` clean; Python style & pyright clean).
  - `cav-core::clouds::tests`: `c1_1_projected_shadow_lands_at_h_over_tan_elevation_within_one_cell`, `c1_2_overcast_thin_layer_transmittance_silver_lining_and_sunset_tint`, `c1_4_c1_5_wind_advection_determinism_and_zero_coverage_identity` all passed.
  - `cav-render::clouds::tests`: `c1_3_shaders_cost_at_most_one_texture_fetch_and_validate` passed (`1` `textureLoad` fetch/px and `0` `textureSample` calls in both `clouds_c1.wgsl` and `clouds_shadow.wgsl`; `naga` validation passed on both `sky::shader_source()` and `world::render_source()`).
  - `cav-render::look::tests`: `clouds_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field` passed; `cav-sim::look::tests::every_field_of_the_record_is_a_layer` and `the_badge_needs_a_colour_map_and_a_layer_that_shifts_it` passed.
  - `cav-render::wgsl_grammar`: all `3 / 3` checks passed.
- `cargo test --no-run -p cav-render --test gpu_clouds`: compiled cleanly with `0` warnings.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` was left untouched on this branch (`quick 2136`, `gpu 181` on `origin/main` `89257e80`) to avoid merge conflicts:
- **Quick tier delta:** **`+5`** (`2136 -> 2141`: `3` in `cav_core::clouds::tests`, `1` in `cav_render::clouds::tests`, `1` in `cav_render::look::tests`).
- **GPU tier delta:** **`+3`** new GPU tests in `crates/cav-render/tests/gpu_clouds.rs`.

## 5. Coordinator GPU test command (GTX 1660 SUPER)

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-34 -Cmd '$env:CAV_JOBS = "3"; $env:NEXTEST_TEST_THREADS = "3"; cargo test -p cav-render --test gpu_clouds --test gpu_sky --test gpu_sun_shadows --test gpu_daylight --test gpu_aerial --test gpu_look --test gpu_memory_ledger -- --nocapture'
```
