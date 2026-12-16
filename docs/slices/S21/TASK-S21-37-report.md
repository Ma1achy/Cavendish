# TASK-S21-37: Cloud shadow map and aerial-perspective coupling

Branch `task/TASK-S21-37`. Brief: `plan/tasks.yaml` TASK-S21-37; `docs/research/atmosphere.md` §§6.1, 6.4;
`docs/slices/S21/TASK-S21-35-report.md`.

## 1. Pre-registered pass criteria (committed before any implementation code)

`git log -- docs/slices/S21/TASK-S21-37-report.md` shows this section committed on `task/TASK-S21-37`
before any Rust or WGSL file of `TASK-S21-37` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `CS-1` | World-snapped `256 × 256` 2-D volumetric cloud transmittance map (`exp(-τ)` within `2 %`, `atmosphere.md` §6.4) | In `CloudRung::VolumetricC2`, `CloudsGpu` computes a world-texel-snapped `256 × 256` `R32Float` 2-D transmittance map (`clouds_shadow_map.wgsl`, `32 × 32` workgroups of `8 × 8`, core WebGPU `r32float` write-only storage + `textureLoad`) around the camera by marching the C2 3-D cloud density (`c2_sample_cheap` + `c2_sample_full`) along `sun_dir` from cloud base to cloud top and storing `exp(-τ)`. Both the CPU `f32` twin (`CloudShadowMapCpu`) and GPU surface pixels under optical depth `τ` receive `exp(-τ)` of the unshadowed direct sun within **`<= 2 %`** (and within `<= 2` sRGB codes on GPU), with zero texel crawl under sub-texel camera movement (`< 64 m`), while `CloudRung::ShellC1` preserves `C1-1` (`h / tan(elev)`) | `CloudControl::IgnoreSunElevation` projects cloud shadows vertically (`dx = dy = 0`) instead of along `sun_dir`, placing the shadow footprint off the true `h / tan(elev)` ground spot (`> 10` cells / `> 2 %` error) |
| `CS-2` | Overcast transmittance removes direct sun shadow term (`atmosphere.md` §§6.1, 6.4) | Under an overcast cloud layer (`WeatherSpec::overcast()` / `CloudSpec::overcast_stratus()`, `coverage = 1.0`), the 2-D transmittance map attenuates direct ground sunlight per the layer's transmittance (`exp(-τ)` in C2, `thin_layer_transmittance(τ, g_eff)` in C1), removing the direct-sun shadow term (`T_c < 0.02` for thick C2 stratus, `<= 2` sRGB codes vs ambient-only + `T_c` direct sun on GPU) while leaving sky ambient intact | Bypassing cloud shadow (`clouds: false` or `T = 1.0`) leaves full direct sunlight on the ground under overcast (`> 25` sRGB codes too bright) |
| `CS-3` | Product with S21-03 occupancy shadows (zero double darkening) & zero lamp flicker (`world_render.wgsl`, `@group(3)`) | Cloud transmittance is bound in `@group(3) @binding(2..3)` alongside S21-03 occupancy shadows (within WebGPU's 4-bind-group limit) and multiplies `sun_vis` alone (`sun_vis = sun_shadow_visibility * cloud_shadow_visibility`). Where an S21-03 building shadow (`sun_vis = 0`) meets a cloud shadow (`T_c < 1`), the surface receives `ambient` only with zero double darkening (`<= 1` sRGB code difference vs building shadow alone); S21-10 lamp irradiance (`light_irradiance`) on the ground varies **`0 %`** (`0` sRGB codes difference) under moving clouds | `CloudControl::ShadowOnLampLight` (multiplying cloud shadow onto S21-10 lamp irradiance) causes ground lamp illumination to drop and flicker under moving clouds (`> 10 %` / `> 5` sRGB codes variation between clear gap and cloud overhead) |
| `CS-4` | Cloud aerial perspective at `D_cloud` & in-scatter coupling (`atmosphere.md` §6.1 Eqs. 21 & 22) | `clouds_march.wgsl` accumulates the transmittance-weighted mean depth `D_cloud = Σ T_n (1 − exp(−σ_t,n Δs_n)) d_n / max(1 − T_cloud, 10⁻⁵)` and applies `aerial_transmittance(rd.z, D_cloud)` and `aerial_inscatter(u, v, D_cloud)` (Eq. 21), while `clouds_composite.wgsl` attenuates background sky / scene aerial in-scatter by `T_cloud` and replaces it with `L_cloud_aerial` (Eq. 22: `L_AP · T_cloud + L_cloud_aerial`). Distant low-elevation clouds behind dense foreground fog (`V = 2..5 km`) match the fog luminance (`<= fog_luminance + 2 %`) and agree with the CPU `f32` twin within `<= 2` sRGB codes; all new and modified WGSL modules validate in `naga`, pass `wgsl_grammar`, use zero `textureSample`, and are registered in `WGSL_MODULES` (`xtask/src/web.rs`) | `CloudControl::DisableAerialPerspective` (omitting `D_cloud` aerial coupling) leaves a distant cloud behind foreground fog unattenuated and **brighter than the fog in front of it** (`> 10 %` / `> 10` sRGB codes brighter than `L_sky`) |
| `CS-5` | Data-look byte invariance & exact `0 B` VRAM (`GpuMemoryLedger`) | In `LookSpec::data()`, `None`, and non-`Shaded` draw styles (`Flat`, `Wireframe`, `XRay`, `Paper`), even with `WeatherSpec::storm()` or `CloudSpec::overcast_stratus()` active, `CloudsGpu` allocates **`0 B`** in `GpuMemoryLedger` and rendered PNG bytes on `town`, `town-colour`, and `thin3d` remain **bit-for-bit identical** before and after a cloudy C2 beauty draw on the same `Renderer`; 8-cycle `PR-M2a` and `PR-M3` `GpuMemoryLedger` checks with C2 shadow map + aerial coupling active hold exact (`0` leaks, zero stack-pointer-keyed bind-group caches) | `CloudControl::ForceOnDataLook` mutates data-look PNG bytes and allocates `> 0 B` cloud VRAM |

## 2. What was built

- **World-snapped `256 × 256` C2 volumetric cloud transmittance map & CPU twin** ([`crates/cav-core/src/clouds.rs`](crates/cav-core/src/clouds.rs), [`crates/cav-render/src/clouds_density.wgsl`](crates/cav-render/src/clouds_density.wgsl), [`crates/cav-render/src/clouds_shadow_map.wgsl`](crates/cav-render/src/clouds_shadow_map.wgsl), [`crates/cav-render/src/clouds.rs`](crates/cav-render/src/clouds.rs)):
  - Extracted the C2 `CloudC2Uniform` header and shared 3-D density sampling routines (`c2_sample_weather_256`, `c2_sample_shape_128`, `c2_sample_erosion_32`, `c2_sample_cheap`, `c2_sample_full`) into `clouds_density.wgsl` so `clouds_march.wgsl` and `clouds_shadow_map.wgsl` share one canonical density implementation.
  - Added compute kernel `cs_cloud_shadow_map` (`@workgroup_size(8, 8, 1)`, `32 × 32` dispatch) writing a core WebGPU `texture_storage_2d<r32float, write>` `256 × 256` transmittance map (`CLOUD_SHADOW_MAP_BYTES = 256 KiB`) around the camera by snapping the world origin to integer texel multiples (`texel_m = domain_size_m / 256`) and aligning `shadow_origin_wrapped_uv` to `clouds_march.wgsl` phase, marching `CLOUD_SHADOW_MAP_STEPS = 64` midpoint steps along `sun_dir` from cloud base to top and storing `exp(-τ)`.
  - Added `CloudShadowMapCpu` (`build`, `trace_sun_tau`, `eval_ground_shadow`) and `CloudC2Cpu::eval_sky_aerial` in `cav_core::clouds`, plus `CloudControl::ShadowOnLampLight` for paired `CS-3` failing-control testing.
  - Added `ShadowMapCacheKey` dirty-tracking and `resource_gen` monotonic generation tracking to `CloudsGpu` (plus `read_c2_shadow_map` test helper) so static overcast/calm frames skip redundant compute dispatches while returning **`0 B`** cloud VRAM on `LookSpec::data()`, `None`, or non-`Shaded` draw styles.
- **`@group(3)` product shadow coupling without double darkening or lamp flicker** ([`crates/cav-render/src/clouds_shadow.wgsl`](crates/cav-render/src/clouds_shadow.wgsl), [`crates/cav-render/src/world_render.wgsl`](crates/cav-render/src/world_render.wgsl), [`crates/cav-render/src/world.rs`](crates/cav-render/src/world.rs), [`crates/cav-render/src/renderer.rs`](crates/cav-render/src/renderer.rs)):
  - Extended `clouds_shadow.wgsl` (bound in `@group(3) @binding(2..3)` alongside S21-03 occupancy shadows, preserving WebGPU's 4-bind-group limit and keeping `C1-3` single-`textureLoad` static count) with mode `1u` for `R32Float` bilinear `textureLoad` cloud transmittance lookup with 16-texel edge fade and in-layer height scaling.
  - Combined cloud transmittance multiplicatively onto direct `sun_vis` alone (`sun_vis = sun_vis * cloud_vis`) in `world_render.wgsl` `shade_lit`, leaving sky ambient and S21-10 `light_irradiance` completely unaffected (unless `CloudControl::ShadowOnLampLight` is active for `CS-3` control verification).
  - Updated `CloudShadowGroupCache` key with `resource_gen` so recreated C2 buffers/views never collide on heap pointer reuse after `clear_gpu()`.
- **Aerial perspective at `D_cloud` & in-scatter replacement** ([`crates/cav-render/src/clouds_march.wgsl`](crates/cav-render/src/clouds_march.wgsl), [`crates/cav-render/src/clouds_composite.wgsl`](crates/cav-render/src/clouds_composite.wgsl)):
  - Verified Hillaire (2016) Eq. 21 transmittance-weighted mean depth `D_cloud` attenuation/in-scatter application in `clouds_march.wgsl` and Eq. 22 background sky/aerial transmittance modulation `L_AP · T_cloud + L_cloud_aerial` in `clouds_composite.wgsl`.
- **Web build registration & GPU test coverage** ([`xtask/src/web.rs`](xtask/src/web.rs), [`crates/cav-render/tests/gpu_clouds.rs`](crates/cav-render/tests/gpu_clouds.rs)):
  - Registered `clouds_shadow_map` (`["clouds_density.wgsl", "clouds_shadow_map.wgsl"]`) and prepended `clouds_density.wgsl` to `clouds_march` in `WGSL_MODULES` (`18 -> 19` modules).
  - Added 3 GPU tests (`gpu_cs_1_cs_2_volumetric_shadow_map_exp_tau_overcast_and_snap`, `gpu_cs_3_no_double_darkening_lamp_invariance_and_flicker_control`, `gpu_cs_4_cs_5_aerial_d_cloud_fog_coupling_data_invariance_and_ledger`).

## 3. CPU checks (`xtask quick` & `gpu_clouds --no-run`)

- `cargo fmt --all`: clean.
- `cargo test -p cav-core clouds::tests`: `10 / 10` passed (including `cs_1_volumetric_shadow_map_matches_exp_minus_tau_and_snap_stability`, `cs_2_overcast_removes_sun_term_and_c2_shadow_map_matches_reference`, and `cs_3_cs_4_product_no_double_darkening_and_aerial_d_cloud_coupling`).
- `cargo test -p cav-render --lib clouds::tests`: `2 / 2` passed (`c1_3_shaders_cost_at_most_one_texture_fetch_and_validate`, `c2_wgsl_validates_in_naga_and_matches_rust_constants`).
- `cargo test -p cav-render --test wgsl_grammar`: `3 / 3` passed across all WGSL modules (including `clouds_density.wgsl`, `clouds_shadow_map.wgsl`, `clouds_march.wgsl`, `clouds_shadow.wgsl`, and `world_render.wgsl`).
- `cargo clippy --workspace --all-targets -- -D warnings`: `0` errors, `0` warnings.
- `cargo test --no-run -p cav-render --test gpu_clouds`: compiled cleanly with `0` errors.
- `cargo xtask quick` (`CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`): **`2195` tests run, `2195` passed (`0` failures; `11` slow; Python style & pyright clean)**.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` was left untouched on this branch (`quick 2192`, `gpu 205` on `origin/main` `acb14faa`) per workflow rules:
- **Quick tier delta:** **`+3`** (`2192 -> 2195`: 3 new tests in `cav_core::clouds::tests`).
- **GPU tier delta:** **`+3`** (3 new `gpu_cs_*` tests in `crates/cav-render/tests/gpu_clouds.rs`).

## 5. Coordinator GPU test command (`GTX 1660 SUPER`)

Pending GPU execution by the coordinator:

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-37 -Cmd '$env:CAV_JOBS = "3"; $env:NEXTEST_TEST_THREADS = "3"; $env:CAV_GPU_TIMING = "1"; cargo test -p cav-render --test gpu_clouds --test gpu_sky --test gpu_sun_shadows --test gpu_daylight --test gpu_aerial --test gpu_look --test gpu_memory_ledger --test gpu_weather -- --nocapture'
```
