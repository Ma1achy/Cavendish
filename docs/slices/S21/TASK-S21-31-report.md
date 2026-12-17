# TASK-S21-31: Twilight and the night sky (`atmosphere.md` §§4.4, 5.4)

Branch `task/TASK-S21-31`. Brief: `plan/tasks.yaml` TASK-S21-31; `docs/research/atmosphere.md` §§2.2, 2.3, 3.3, 4.4, 5.2, 5.4, 8.5, 10; `docs/slices/S21/TASK-S21-26-report.md`; `docs/slices/S21/TASK-S21-27-report.md`; `docs/slices/S21/TASK-S21-28-report.md`; `docs/slices/S21/TASK-S21-30-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-31-report.md` shows this section committed on `task/TASK-S21-31` before any Rust or WGSL file of `TASK-S21-31` was created or modified. No tolerance below may be weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `TW-1` | Continuous twilight-to-night handover (`+10°` to `-20°` in `0.1°` steps), Moon + Sun as lights in the LUT atmosphere, and the Earth's shadow (`atmosphere.md` §§4.4, 5.2, 5.4) | **(a) Continuous `+10°` to `-20°` sweep (`301` steps of `0.1°`):** evaluating the pre-exposed sky dome (`Sky` + `NightSky` emission + atmosphere-matched `PreExposure` from horizontal illuminance in `SkyMode::Atmosphere`, `Atmosphere::clear_50km()`, `observer_height_m = 1.6 m`) from `+10.0°` down to `-20.0°` in `0.1°` solar elevation steps produces **no neighbour luminance step over `2.0 %`** (`|L[k + 1] − L[k]| / max(L[k + 1], L[k]) <= 0.02`) at the zenith (`dir = [0, 0, 1]`) and on the hemispherical sky-dome mean, while un-exposed radiance falls monotonically; **(b) Earth's shadow:** during twilight (`sun_elev ∈ [-6°, -2°]`), the anti-solar sky exhibits the rising Earth's shadow crescent below the sunlit upper arch (`L_anti(2° elev) < L_anti(10° elev)` and `L_anti(2° elev) < L_solar(2° elev)`); **(c) Moon and Sun both as lights:** both `sun_direction` and `moon_direction` / `moon_irradiance_over_sun` drive single and multiple scattering in `SkyViewLut` (`cs_sky_view`) and `AerialPerspectiveLut` (`cs_aerial`), yielding smooth Rayleigh-blue moonlit twilight and night skies | **`HandoverControl::HardSwitchMinus18`:** switching twilight scattering off / night-sky emission on at `-18.0°` solar elevation produces a neighbour luminance step strictly **`> 2.0 %`** (expected `> 20 %`) across `-18.0°` |
| `TW-2` | Direct-sun transmittance table and ozone shift (`atmosphere.md` §4.4, M5) | `TransmittanceLut::build(&Atmosphere::hillaire_default())` at `h0 = 1.0 m` reproduces the full direct-sun transmittance table of `atmosphere.md` §4.4 (`90°, 30°, 10°, 5°, 2°, 0°`) within `<= 1e-3` of the `4 096`-step `f64` spherical integral across `(R, G, B)`, monotone from `90°` to `0°`, with **`B / R` at `2°` = `0.019 ± 0.003`** (`[0.016, 0.022]`) and **ozone changing `G / B` at `5°` by `24 %`** (`24.4 % ± 2 %`, `[22 %, 26 %]`) | **`no ozone` (`ozone_absorption_per_m = [0.0; 3]`):** gives the wrong `G / B` at `5°` (`~4.88` instead of `3.92`, `~24 %` error, failing a `<= 5 %` `G / B` check) |
| `TW-3` | Night-sky emission terms as separate data fields and moonless zenith luminance within `2×` of Jensen's sum (`atmosphere.md` §§2.2, 5.4) | **(a) Separate data fields:** `NightSky` (`cav_core::sky`) and `NightSkySpec` (`cav_sim::night_sky`, `Serialize`, `Deserialize`, `JsonSchema`, RON/JSON round-trip, `#[serde(default, deny_unknown_fields)]`, `x-unit` tags, path-named `SpecError` validation) expose each of Jensen (2001) §6's four terms independently (`airglow_w_m2_sr = 5.1e-8`, `zodiacal_w_m2_sr = 1.2e-7`, `integrated_starlight_w_m2_sr = 3.0e-8`, `galactic_light_w_m2_sr = 1.0e-8`, plus `airglow_layer_height_m = 90_000.0`); zeroing `airglow_w_m2_sr` lowers moonless zenith luminance independently (`~40 %`) while keeping the remaining terms active; **(b) Stated conversion:** airglow (557.7 nm O I line-dominated plus 589/630 nm lines) converts at `500 lm/W` (`2.55 × 10⁻⁵ cd/m²` TOA); broadband visible-band zodiacal, integrated starlight, and galactic terms convert at `234 lm/W` (`1361 × 93.7 / (0.40 × 1361)` -> `2.81 × 10⁻⁵`, `7.02 × 10⁻⁶`, `2.34 × 10⁻⁶ cd/m²` TOA); Jensen TOA zenith sum = **`6.29 × 10⁻⁵ cd/m²`** (`1.98 × 10⁻⁹` unit whites at `1 unit white = 1e5 / π cd/m²`); **(c) Zenith luminance:** at astronomical night (`Sun = -25°`, Moon down, `Atmosphere::clear_50km()`), moonless zenith luminance (attenuated by `TransmittanceLut`, with van Rhijn airglow shell) lies within **`[0.5×, 2.0×]`** (`factor 2`) of Jensen's sum (`6.29 × 10⁻⁵ cd/m²`) | **`NightSky::OFF`:** disabling night-sky emission drops moonless zenith luminance to `0.0 cd/m²`, failing the `[0.5×, 2.0×]` Jensen check |
| `TW-4` | 61 days from 22 May without astronomical night show no stars (`atmosphere.md` §3.3) | At `Site::BEECROFT` (`51.76° N, 1.26° W, 60 m`), for all `61` days from **22 May to 21 July** (`2026-05-22..=2026-07-21`), `twilight_minutes` has `night == 0` (`sun_altitude_deg > -18.0°`, solstice minimum `~-14.8°`), `SkyClock::is_astronomical_night` is `false` at every minute of all 61 days, and astronomical-night star visibility is `0.0` (no stars), while `21 May` and `22 July` have `night > 0` | Lower-latitude (`39.76° N`) or winter-solstice (`21 Dec`) control reaches `sun_altitude_deg <= -18.0°` (`night > 0`, stars visible) |
| `TW-5` | `data` look invariance, `0 B` VRAM, GPU parity, and WGSL hygiene (`atmosphere.md` §8.5) | `LookSpec::data()`, `LookSpec::default()`, and non-`Shaded` styles (`Flat`, `Wireframe`, `XRay`, `Paper`) allocate **`0 B`** of sky/atmosphere/splat GPU resources and emit byte-identical PNGs with twilight / night-sky / Moon configured; `PR-M3` / `PR-M2a` ledger holds exact (`0` leaks over 8 cycles); GPU LUT parity `<= 1e-3` and rendered sky parity `<= 2` sRGB codes (`gpu_twilight_and_night_sky.rs`); all WGSL modules pass `naga`, `wgsl_grammar`, and `WGSL_MODULES` checks | `LookSpec::beauty()` (`sky: true`) allocates LUTs and shifts background sky pixels; omitting any WGSL file from `WGSL_MODULES` fails `xtask`'s registry check |


## 2. What was built

- **Continuous LUT twilight physics and Earth's shadow (`crates/cav-core/src/atmosphere.rs`, `crates/cav-core/src/atmosphere/reference.rs`, `crates/cav-render/src/atmosphere.wgsl`):**
  - Replaced `MultiScatteringLut`'s artificial `-11.5°..-18°` linear fade ramp with physical `-0.45..1.0` (`MULTI_SCATTER_MU_S_MIN = -0.45`, covering `-26.74°..+90°` solar elevation) and log-space `x_s` interpolation between positive texel columns (`sample_raw` and WGSL `lookup_multiscatter`), allowing `Ψ_ms` to vanish geometrically before `-25°`.
  - Replaced uniform `dz` binning in `MultiScatteringLut::build`, `cs_multiscatter`, and `reference::white_furnace_radiance` with a normalised horizon-resolving `8`-node quadrature (`multiscatter_polar_node_weight`, `dz = v (0.15 + 0.85 v²)`) that resolves grazing twilight rays at `h0 = 0.5 m` while conserving white-furnace energy identically (`A4`).
  - Added finite solar-disc penumbra attenuation (`sample_sun_penumbra_with` / `lookup_transmittance_sun_penumbra`, smoothstep across `±0.00465047 rad` around `mu_horiz`) to single and multiple scattering in `MultiScatteringLut`, `SkyViewLut`, and `AerialPerspectiveLut` (`cs_sky_view`, `cs_aerial`), removing point-sun terminator steps while keeping `TransmittanceLut::sample` sharp at `mu_horiz` (`A1`, `TW-2`).
  - Added `SkyViewLut::horizontal_illuminance_lux` / `AtmosphereLuts::horizontal_illuminance_lux` and `PreExposure::from_illuminance_lux` (`crates/cav-core/src/photometry.rs`) so camera pre-exposure tracks the LUT atmosphere + Moon + `NightSky` emission continuously (`<= 1.66 %` per `0.1°` step across `+10°..-20°`).
- **Night-sky emission terms and astronomical night gate (`crates/cav-core/src/sky/night.rs`, `crates/cav-core/src/sky.rs`, `crates/cav-sim/src/night_sky.rs`):**
  - Added `NightSky` (`airglow_w_m2_sr`, `zodiacal_w_m2_sr`, `integrated_starlight_w_m2_sr`, `galactic_light_w_m2_sr`, `airglow_layer_height_m`), van Rhijn airglow shell brightening (`90 km`), luminous-efficacy conversion (`500 lm/W` airglow, `234 lm/W` broadband continuum), `HandoverControl::{None, HardSwitchMinus18}`, `SkyClock::is_astronomical_night`, and `astronomical_star_visibility`.
  - Created `NightSkySpec` in `crates/cav-sim/src/night_sky.rs` (`Serialize`, `Deserialize`, `JsonSchema`, `#[serde(default, deny_unknown_fields)]`, `x-unit` metadata, path-named `SpecError` validation), re-exported from `cav-sim`.
- **Sky pass & GPU twin parity (`crates/cav-render/src/sky.rs`, `crates/cav-render/src/sky.wgsl`, `crates/cav-render/tests/gpu_twilight_and_night_sky.rs`):**
  - Extended `Sky` and `SkyUniform` (`86 × 16 = 1376 B`) with `night_sky` and `handover_control`, applying `TransmittanceLut`-attenuated `NightSky` emission when rays exit the atmosphere (`lat >= lat_horiz`) and in the below-horizon ground bounce in both `sky.wgsl` (`sample_sky_view_lut`) and `Sky::sample_sky_only`.
  - Kept zero `0 B` allocation and byte-for-byte PNG invariance on `LookSpec::data()`, `LookSpec::default()`, and non-`Shaded` styles (`gpu_twilight_and_night_sky.rs`).

## 3. CPU results (`cargo fmt`, `clippy`, `wgsl_grammar`, GPU `--no-run`, `cargo xtask quick`)

All static hygiene and CPU verification checks ran after the final code edit via `cargo-s25.ps1` (`$env:CAV_JOBS = "3"`, `$env:NEXTEST_TEST_THREADS = "3"`):
- `cargo fmt --all --check`: **passed**
- `cargo clippy --workspace --all-targets -- -D warnings`: **passed** (`0` warnings)
- GPU test binary compilation (`cargo test --no-run -p cav-render --test gpu_twilight_and_night_sky --test gpu_atmosphere --test gpu_sky --test gpu_sky_discs --test gpu_aerial`): **all 5 binaries compiled cleanly** (`gpu_twilight_and_night_sky` contains `2` tests).
- `cargo xtask quick`: **`2192 / 2192` passed** (`394` skipped), including `naga` shader validation across all renderer crates, `wgsl_grammar` (`3/3`), `every_library_crate_warns_of_missing_docs`, Python style/pyright checks, and all `tw1`–`tw4` / `night_sky` unit tests.

Measured CPU verification figures:

| Check | Measured result | Paired failing control |
|---|---|---|
| `TW-1` `+10°` to `-20°` (`0.1°` steps), Earth's shadow, Moon + Sun | Zenith max step **`1.543 %`**, dome-mean max step **`1.659 %`** (`<= 2.0 %`); `-4°` Earth's shadow `L_anti(2°) = 4.314e-5 < L_anti(10°) = 5.967e-5`; Moon + Sun scatter positive in `SkyViewLut` & `AerialPerspectiveLut` | `HandoverControl::HardSwitchMinus18`: **`85.95 %`** step across `-18.0°` (`> 2.0 %`) |
| `TW-2` transmittance table & ozone shift | Max error vs `4 096`-step reference = **`3.468e-4`** (`<= 1e-3`); monotone `90° -> 0°`; `B/R` at `2°` = **`0.0187`** (`0.019 ± 0.003`); `G/B` at `5°` = `3.916` | `no ozone`: `G/B` at `5°` = **`4.873`** (**`+24.45 %`** error, fails `<= 5 %`) |
| `TW-3` Jensen components & moonless zenith | Jensen TOA sum = `6.294e-5 cd/m²`; ground zenith = **`5.129e-5 cd/m²`** (**`0.815×`**, within `[0.5×, 2.0×]`); zeroing `airglow_w_m2_sr` alone -> `3.051e-5 cd/m²` | `NightSky::OFF`: **`0.0 cd/m²`** |
| `TW-4` 61 days without astronomical night | `Site::BEECROFT` days `141..=201` (`22 May..21 Jul`, `61` days): `night == 0`, `is_astronomical_night == false`, star visibility `0.0` at all `1 440` min/day; `21 May` & `22 Jul` have `night > 0` | `39.76° N` (`21 Jun`) and `Site::BEECROFT` (`21 Dec`) reach `night > 0`, stars visible (`> 0.9`) |

## 4. Test floor delta (`xtask/floors.txt` untouched)

Per orchestrator rules, `xtask/floors.txt` and `plan/tasks.yaml` were not modified on this branch; deltas over baseline (`quick 2186, gpu 203`):
- **Quick tier (`+6` -> `2192`):**
  - `cav_core::atmosphere::tests::tw1_twilight_plus10_to_minus20_continuous_earth_shadow_and_moon_plus_sun`
  - `cav_core::atmosphere::tests::tw2_direct_sun_transmittance_table_and_ozone_shift`
  - `cav_core::sky::tests::tw3_night_sky_components_conversion_and_moonless_zenith_within_2x_of_jensen`
  - `cav_core::sky::tests::tw4_61_days_from_22_may_without_astronomical_night_show_no_stars`
  - `cav_sim::night_sky::tests::night_sky_spec_defaults_ron_json_schema_and_validation`
  - `cav_render::sky::tests::tw1_sky_dome_continuous_plus10_to_minus20_and_hard_switch_control`
- **GPU tier (`+2` -> `205`, compiled cleanly with `--no-run` for coordinator execution):**
  - `gpu_tw1_tw3_twilight_luts_earth_shadow_moon_and_night_sky_parity`
  - `gpu_tw5_data_look_zero_vram_invariance_and_memory_ledger`

## 5. Modified and created files

- Created:
  - `crates/cav-core/src/sky/night.rs`
  - `crates/cav-sim/src/night_sky.rs`
  - `crates/cav-render/tests/gpu_twilight_and_night_sky.rs`
  - `docs/slices/S21/TASK-S21-31-report.md` (§1 pre-registered at `a3a19575`)
- Modified:
  - `crates/cav-core/src/atmosphere.rs`, `crates/cav-core/src/atmosphere/reference.rs`, `crates/cav-core/src/atmosphere/tests.rs`
  - `crates/cav-core/src/photometry.rs`
  - `crates/cav-core/src/sky.rs`, `crates/cav-core/src/sky/tests.rs`
  - `crates/cav-sim/src/lib.rs`
  - `crates/cav-render/src/atmosphere.wgsl`, `crates/cav-render/src/sky.rs`, `crates/cav-render/src/sky.wgsl`

## 6. Coordinator GPU test command

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-31 -Cmd "cargo test -p cav-render --test gpu_twilight_and_night_sky --test gpu_atmosphere --test gpu_sky --test gpu_sky_discs --test gpu_aerial -- --nocapture"
```
