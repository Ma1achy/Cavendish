# TASK-S21-33: The Milky Way as the cheap rung (`atmosphere.md` §5.3)

Branch `task/TASK-S21-33`. Brief: `plan/tasks.yaml` TASK-S21-33; `docs/research/atmosphere.md` §§2.2, 3.3, 4.4, 5.3, 5.4, 8.5, 10; `docs/slices/S21/TASK-S21-31-report.md`; `docs/slices/S21/TASK-S21-32-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-33-report.md` shows this section committed on `task/TASK-S21-33` before any Rust, WGSL, or fixture file of `TASK-S21-33` was created or modified. No tolerance below may be weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `MW-1` | Deterministic `4096×2048` half-float map, web rung, and `MemoryLedger` accounting (`atmosphere.md` §5.3) | Generate a deterministic, original (CC0) analytic/procedural galactic-coordinate `(l, b)` equirectangular `Rgba16Float` (`8 B/texel`) Milky Way map at **`4096 × 2048`** (`Desktop` rung, **`67 108 864 B` = `64.0 MiB`**) and **`1024 × 512`** (`Web` rung, **`4 194 304 B` = `4.0 MiB`**, `16×` smaller on `wasm32`), modelling galactic bulge, thin/thick disk with spiral/star-cloud modulation, Great Rift dust lanes with selective reddening, LMC/SMC, and isotropic high-latitude floor. All texels are finite non-negative binary16 values in `[0, 65 504]`, tracked via `tracked::texture` (`GpuMemoryKind::Other`), passing `PR-M3` and `PR-M2a` (`8` cycles, `0`-byte leak) | Unledgered `64 MiB` `Rgba16Float` allocation trips `PR-M3`; using `Desktop` (`64 MiB`) on `wasm32` exceeds the `<= 8 MiB` web texture budget |
| `MW-2` | Mean radiance within `<= 5 %` of the Jensen sum (`3×10⁻⁸ + 1×10⁻⁸ = 4.0×10⁻⁸ W/(m²·sr)`) | Solid-angle-weighted (`cos b` strip area) spherical mean photopic radiance of the post-`f16`-quantised map, converted via `BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W = 234.0 lm/W` and `Photometry::DEFAULT`, equals **`4.0 × 10⁻⁸ W/(m²·sr)`** (`9.36 × 10⁻⁶ cd/m²`, `~2.9405 × 10⁻¹⁰` un-pre-exposed unit whites) within **`<= 5.0 %`** on both `4096 × 2048` and `1024 × 512` maps and via GPU rendered readout (`NightSky::OFF`) | **`MilkyWayControl::Unscaled`:** omitting the Jensen mean-calibration factor leaves the unscaled procedural map off by the measured factor (`> 100×`, `>> 5 %`) |
| `MW-3` | Map plus catalogue within `<= 10 %` of total, zero double-counting of catalogue stars | Discrete BSC5 catalogue stars (`V <= 6.0`) are excluded from the map, and when `milky_way.enabled == true`, `NightSky` suppresses its isotropic `integrated_starlight + galactic_light` term (`4.0 × 10⁻⁸ W/(m²·sr)`) so the galactic budget is never counted twice. On CPU twin and GPU (`HDR` render, `NightSky::OFF`, `Sun = -25°`): **(a)** `map + catalogue` integrated flux over a test field / sphere matches `expected_map_flux + catalogue_flux` within **`<= 10.0 %`**; **(b)** at a bright star's pixel / splat footprint (e.g. Sirius `HR 2491` and Vega `HR 7001`), rendered pixel radiance does **not** exceed `catalogue_flux_at_pixel + local_map_mean` (within `2 %` bilinear/splat tolerance; never doubled) | **`MilkyWayControl::WithCatalogueStars`:** baking unremoved catalogue stars into the map while still splatting catalogue stars on top **doubles** the flux at a bright star (`~2.0×`, `>= 1.8×` the catalogue-only flux) |
| `MW-4` | Galactic-to-ICRS/local orientation agreement within `<= 0.1°` at the Galactic Centre (`atmosphere.md` §5.3) | Exact IAU 1958 / J2000 ICRS-to-galactic matrix (`RA_NGP = 192.85948°`, `Dec_NGP = +27.12825°`, `l_NCP = 122.93192°`) composed with `star_icrs_to_local_matrix(clock)`: **(a)** J2000 Galactic Centre `(RA_GC = 266.405°, Dec_GC = -28.936°)` maps to `(l = 0°, b = 0°)` within `<= 0.05°`; **(b)** on CPU twin and rendered GPU HDR image (`4096 × 2048`), the Galactic Centre bulge peak aligns with a synthetic/catalogue marker at `(RA_GC, Dec_GC)` within **`<= 0.1°`** across 2026 epochs; **(c)** galactic plane (`|b| < 5°`, bulge `|l| < 15°`) is `>= 3×` brighter than galactic poles (`|b| > 75°`) and shows dark-rift dust attenuation | Omitting the ICRS-to-galactic rotation (sampling equirectangular map directly in unrotated ICRS or local ENU) misplaces the Galactic Centre peak by **`> 10°`** (`>> 0.1°`) |
| `MW-5` | Atmospheric transmittance extinction, S21-31 twilight/night continuity, and S21-32 star compatibility | Evaluated in `sky.wgsl` for atmosphere-exiting rays only (`lat >= lat_horiz`, `0.0` below geometric horizon), attenuated by `TransmittanceLut` (`sample_transmittance_lut_raw`), pre-exposed by `exposure_scale`, and gated by `night_on` under `HardSwitchMinus18`. At `5°` elevation (`Atmosphere::clear_50km()`), Milky Way radiance matches `TOA_map * TransmittanceLut::sample(h0, sin(5°))` within **`<= 2.0 %`**, reddens relative to zenith, and preserves S21-31's `-17.9°` to `-18.1°` handover continuity (`<= 2.0 %` step) | Disabling transmittance (`SkyMode::Analytic` vs `Atmosphere` at `5°`) leaves `5°` elevation at `100 %` TOA flux (`> 3×` brighter in G); `HardSwitchMinus18` steps `> 20 %` across `-18°` |
| `MW-6` | Data-look `0 B` VRAM invariance, `wasm32` build, `naga`/Tint WGSL hygiene | `Sky::default()` keeps `milky_way.enabled == false` (preserving bare-sky parity tests), while `LookSpec::solar` enables `sg.sky.milky_way.enabled = true`. `LookSpec::data()`, `LookSpec::default()`, and non-`Shaded` draw styles allocate **`0 B`** of Milky Way GPU resources and emit byte-identical PNGs even when `sky.milky_way.enabled = true` is configured on `Renderer::sky_gpu()`. `sky_milky_way.wgsl` compiles under `naga`, passes `wgsl_grammar`, has zero `"glow"` identifiers and zero `textureSample` calls, is registered in `xtask/src/web.rs` `WGSL_MODULES`, and `cav-app` builds cleanly on `wasm32-unknown-unknown` | `LookSpec::data()` with `milky_way.enabled = true` emits `0` differing bytes vs `milky_way.enabled = false`; omitting `sky_milky_way.wgsl` from `WGSL_MODULES` fails `xtask`'s check |


## 2. What was built

- **Deterministic galactic-coordinate Milky Way generator & astrometry (`crates/cav-core/src/sky/milky_way.rs`, `crates/cav-core/src/sky/milky_way_native.rs`, `crates/cav-core/src/sky/milky_way_web.rs`, `crates/cav-core/src/sky/night.rs`, `crates/cav-core/src/photometry/chain.rs`, re-exported from `crates/cav-core/src/sky.rs`):**
  - Implemented an original (CC0) deterministic galactic-coordinate `(l, b)` surface-brightness model combining a triaxial galactic bulge, thin/thick stellar disk with Cygnus/Scutum/Carina star-cloud modulation, Great Rift interstellar dust extinction with selective reddening, Large and Small Magellanic Clouds, and an isotropic high-latitude faint-star/extragalactic floor—with discrete BSC5 catalogue stars (`V <= 6.0`) excluded.
  - Added `MilkyWayRung::{Desktop, Web, Custom}` (`4096 × 2048` `Rgba16Float` = `67 108 864 B` = `64.0 MiB` default on native via `milky_way_native.rs`; `1024 × 512` `Rgba16Float` = `4 194 304 B` = `4.0 MiB` default on `wasm32` via `milky_way_web.rs`, respecting `xtask::web::seams::only_the_seams_name_the_target`) and `MilkyWayControl::{None, Unscaled, WithCatalogueStars, Unrotated}`.
  - Calibrated the solid-angle-weighted spherical mean photopic radiance to Jensen (2001) §6 (`JENSEN_MILKY_WAY_W_M2_SR = 3.0 × 10⁻⁸ + 1.0 × 10⁻⁸ = 4.0 × 10⁻⁸ W/(m²·sr)` at `234.0 lm/W`), storing texel-normalised `Rgba16Float` values via shared `cav_core::photometry::chain::f16_to_bits` (reused in `crates/cav-render/src/bloom.rs`) with `TARGET_TEXEL_MEAN_F16 = 5.0 × 10⁻⁵` so diffuse dark rifts stay in IEEE binary16 normal/high-precision range while retaining headroom below `F16_MAX` (`65 504`) for the `WithCatalogueStars` control.
  - Implemented exact IAU 1958 / J2000 ICRS-to-galactic transformation (`RA_NGP = 192.85948°`, `Dec_NGP = +27.12825°`, `l_NCP = 122.93192°`) composed with `star_icrs_to_local_matrix(clock)` (`local_to_galactic_matrix`) so the Milky Way rotates in lockstep with catalogue stars across precession, GMST, and geodetic site orientation.
  - Added `NightSky::broadband_zodiacal_only_unit_whites` so when `milky_way.enabled == true`, `NightSky` suppresses its isotropic `integrated_starlight + galactic_light` budget (`4.0 × 10⁻⁸ W/(m²·sr)`) and avoids double-counting the galactic background.
- **Milky Way sky-pass shader & lazy GPU resources (`crates/cav-render/src/sky_milky_way.wgsl`, `crates/cav-render/src/sky.wgsl`, `crates/cav-render/src/sky.rs`, `crates/cav-render/src/hdr.rs`, `crates/cav-render/src/renderer.rs`, `xtask/src/web.rs`):**
  - Added `@group(2)` (`MilkyWayUniform` `64 B` + `milky_way_tex: texture_2d<f32>`) to `SkyPipelines` and `SkyDiscSplatPipelines` (`fs_sky_disc_readd` -> `sample_sky_only`), backed by a tiny `MilkyWaySkyDummy` (`64 B` uniform + `1 × 1` `Rgba16Float` = `8 B` texture) when disabled.
  - Sampled via wrapped-longitude / clamped-latitude bilinear `textureLoad` in `sky_milky_way.wgsl` (zero `textureSample`, zero `"glow"` identifiers), attenuated by `TransmittanceLut` (`sample_transmittance_lut_raw`), pre-exposed by `exposure_scale`, evaluated only on atmosphere-exiting rays (`lat >= lat_horiz`), and gated by `night_on` under `HandoverControl::HardSwitchMinus18`.
  - Kept `Sky::default().milky_way.enabled == false` for bare-sky parity tests and `0 B` lazy allocation until `frame.draw_sky && self.sky.milky_way.enabled`, while `Renderer::draw_with_world_route` enables `sg.sky.milky_way.enabled = true` whenever `LookSpec::solar` (`--tod`) is active.
  - Registered `sky_milky_way.wgsl` in `xtask/src/web.rs` `WGSL_MODULES` (`"sky"`, `"sky_disc_splat"`, `"sky_stars"`).

## 3. CPU and GPU verification results (GTX 1660 SUPER)

All checks ran via `cargo-s25.ps1`:
- `cargo fmt --all -- --check`: **passed**
- `cargo clippy -p cav-core -p cav-render -p cav-sim --all-targets -- -D warnings`: **passed** (`0` warnings)
- `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features --lib --bins`: **passed**
- `cargo nextest run -p xtask -E 'test(only_the_seams_name_the_target)'`: **passed**
- `cargo nextest run -p cav-core -p cav-render -p cav-sim -E 'not test(/gpu_/) and not test(/slow_/)'`: **passed**, including `wgsl_grammar`, `cav_core::sky::tests::mw1_mw2_mw3_mw4_milky_way_map_calibration_orientation_and_controls`, and `cav_render::sky::tests::mw_milky_way_wgsl_validates_with_naga_and_cpu_twin_passes`.
- `cargo nextest run -p cav-render --test gpu_milky_way --test gpu_stars --test gpu_twilight_and_night_sky -j 1`: **`7 / 7` passed** (`0` skipped) on GTX 1660 SUPER:
  - `gpu_mw1_mw6_data_look_zero_vram_solar_and_memory_ledger`: **passed**
  - `gpu_mw2_mw4_mw5_milky_way_mean_orientation_extinction_and_controls`: **passed**
  - `gpu_mw3_no_star_doubling_and_with_catalogue_stars_control`: **passed**
  - `gpu_st4_st5_star_splat_flux_pan_flicker_extinction_and_controls`: **passed**
  - `gpu_st6_catalogue_dusk_night_solar_and_data_look_zero_vram`: **passed**
  - `gpu_tw1_tw3_twilight_luts_earth_shadow_moon_and_night_sky_parity`: **passed**
  - `gpu_tw5_data_look_zero_vram_invariance_and_memory_ledger`: **passed**

Measured CPU telemetry (`cargo test -p cav-core sky::tests::mw -- --nocapture` and `cav-render`):

| Check | Measured result | Gate / Control verified |
|---|---|---|
| `MW-1` Desktop & Web `Rgba16Float` maps | Desktop `4096×2048` (`67 108 864 B` = `64.0 MiB`); Web `1024×512` (`4 194 304 B` = `4.0 MiB`) | All texels finite non-negative binary16 |
| `MW-2` Jensen mean radiance (`4.0×10⁻⁸ W/(m²·sr)`) | Desktop error `0.000 %`, Web error `0.000 %` (`<= 5.0 %`) | `MilkyWayControl::Unscaled`: `6.562e8×` off |
| `MW-3` No catalogue-star double-counting | Clean map at Sirius `< 1e-4×` star texel radiance; CPU twin `map + star` matches exact sum | `MilkyWayControl::WithCatalogueStars`: injects `> 0.2×` Sirius spike per texel |
| `MW-4` Galactic Centre orientation (`<= 0.1°`) | `4096×2048` GC peak offset `0.0621°`, bulge/pole `72.6×` (`>= 3×`), Great Rift darker than flanking plane; CPU twin `3×3` centroid `<= 0.1°` | `MilkyWayControl::Unrotated`: misses GC peak (`> 2×` dimmer at GC) |
| `MW-5` & `MW-6` Continuity & WGSL hygiene | `-17.9°`..`-18.1°` `0.1°` step `<= 2.0 %` with `MilkyWay + NightSky`; `naga` valid, zero `"glow"`, zero `textureSample` | `wasm32-unknown-unknown` `cav-app` check passes |

## 4. Test floor delta (`xtask/floors.txt` untouched)

Per orchestrator rules, `xtask/floors.txt` and `plan/tasks.yaml` were left untouched; new tests added:
- **CPU / quick tier (`+2`):**
  - `cav_core::sky::tests::mw1_mw2_mw3_mw4_milky_way_map_calibration_orientation_and_controls`
  - `cav_render::sky::tests::mw_milky_way_wgsl_validates_with_naga_and_cpu_twin_passes`
- **GPU tier (`+3`):**
  - `gpu_mw2_mw4_mw5_milky_way_mean_orientation_extinction_and_controls`
  - `gpu_mw3_no_star_doubling_and_with_catalogue_stars_control`
  - `gpu_mw1_mw6_data_look_zero_vram_solar_and_memory_ledger`

## 5. Modified and created files

- Created:
  - `crates/cav-core/src/sky/milky_way.rs`
  - `crates/cav-core/src/sky/milky_way_native.rs`
  - `crates/cav-core/src/sky/milky_way_web.rs`
  - `crates/cav-render/src/sky_milky_way.wgsl`
  - `crates/cav-render/tests/gpu_milky_way.rs`
  - `docs/slices/S21/TASK-S21-33-report.md` (§1 pre-registered at `20e96ff9`)
- Modified:
  - `crates/cav-core/src/photometry/chain.rs`, `crates/cav-core/src/sky.rs`, `crates/cav-core/src/sky/night.rs`, `crates/cav-core/src/sky/tests.rs`
  - `crates/cav-render/src/bloom.rs`, `crates/cav-render/src/hdr.rs`, `crates/cav-render/src/sky.rs`, `crates/cav-render/src/sky.wgsl`, `crates/cav-render/src/renderer.rs`
  - `xtask/src/web.rs`

## 6. Verification command log

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-33 -Cmd "cargo nextest run -p cav-render --test gpu_milky_way --test gpu_stars --test gpu_twilight_and_night_sky -j 1"
```
