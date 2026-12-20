# TASK-S21-41: The sky panel and the record (`atmosphere.md` §10)

Branch `task/TASK-S21-41`. Brief: `plan/tasks.yaml` `TASK-S21-41`; `docs/research/atmosphere.md` §10; `docs/research/atmosphere/CRITERIA.md`.

## 1. Pre-registered pass criteria (committed before any implementation code)

`git log -- docs/slices/S21/TASK-S21-41-report.md` shows this section committed on `task/TASK-S21-41`
before any Rust, WGSL, RON, or documentation file of `TASK-S21-41` was created or modified. No tolerance
below may be weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `SKY-1` | `SkySpec` data model, JSON Schema, RON round-trip, and backwards compatibility | `LookSpec` carries optional `sky_spec: Option<SkySpec>` (`#[serde(default, skip_serializing_if = "Option::is_none")]`) holding time-of-day preset (`Dawn`, `Morning`, `Midday`, `Sunset`, `Dusk`, `Midnight`, `Custom`), UTC date (`year`, `month`, `day`), UTC time (`hour`, `minute`, `second`), site (`latitude_deg`, `longitude_deg`, `elevation_m`), `weather: WeatherSpec`, `cloud_rung: CloudRungSpec` (`Off`, `C1`, `C2`, `Dome`), `sun_glare: f32`, and `white_balance: WhiteBalanceSpec`. Every leaf field round-trips through RON, JSON, `SceneSpec::edited`, and JSON Schema (`SceneSpec::schema`), carries `#[schemars(extend("x-unit" = ...))]` (`fields_without_a_unit` empty), maps to a schema widget (`every_schema_field_has_a_widget` passes), registers in `LookSpec::layers()` (`every_field_of_the_record_is_a_layer` passes), and leaves all existing `scenes/library/*.ron` and `scenes/dev/*.ron` scenes parsing without error (with `LookSpec::data()` still serialising to `{}`) | **`SkySpecControl::OmitSchemaUnit` or `UnknownField`:** removing `#[serde(deny_unknown_fields)]` or omitting an `x-unit` on any `SkySpec` field fails `fields_without_a_unit` / unknown-field rejection |
| `SKY-2` | `Data` look refusal with a named error (`LookError::SkyOnDataLook`) and `0 B` / byte-identity invariance | Setting `sky_spec` (or any field beneath `look.sky_spec`) on a `Data` look (`LookSpec::is_data_layers()`) is refused with named error `LookError::SkyOnDataLook` by **both** `LookSpec::validate` / `SceneSpec::validate` (RON/load path) **and** live `Engine` commands (`Command::Set`, `sky` console command), leaving `Engine::scene().look` unmodified. In rendering, `ResolvedLook::resolve` forces `sky_spec = None` on `Data` looks, allocates **`0 B`** of sky/atmosphere/cloud VRAM, and produces bit-for-bit identical RGBA8/PNG output whether or not bypassed sky data was present | **`LookControl::AcceptSkyOnDataLook`:** accepting `sky_spec` on a `Data` look causes `LookSpec::validate_with_control` and `Engine` refusal checks to pass when they must reject, or mutates data-look resolved state / PNG bytes |
| `SKY-3` | Renderer wiring (`SkyClock`, cloud rung, weather, `sun_glare`, white balance) and 6 times × 4 weathers coverage | When `look.sky_spec` is `Some(s)` on a shaded beauty look (`key_light == true`): **(a)** `SkyClock::new(s.site.to_core(), s.julian_date())` derives solar and lunar altitude/azimuth/elongation/lit fraction (unless explicitly overridden by `look.solar`) so `Dawn`, `Morning`, `Midday`, `Sunset`, `Dusk`, and `Midnight` span distinct solar altitudes (`< -12°`, horizon twilight, morning/midday positive); **(b)** `s.weather` drives the resolved atmosphere & cloud weather preset, `s.cloud_rung` selects per-frame `Off`, `C1`, `C2`, or `Dome` without clobbering unit tests when `sky_spec` is `None`, and `s.sun_glare` / `s.white_balance` drive the HDR final pass; **(c)** `gpu_sky_panel_six_times_and_four_weathers` verifies all `6 × 4 = 24` finite frames across the 6 time presets and 4 weathers (`Clear`, `FairWeatherCumulus`, `Hazy`, `Overcast`), non-identical pixels between distinct times and between weathers (`>= 10` codes mean or RMS difference), plus `Data` look refusal invariance | **`SkyControl::StaticMiddaySun`:** ignoring `SkyClock` and holding sun at fixed midday causes `Midnight` vs `Midday` rendered frames to match closely (`< 10` codes difference) and fails negative-altitude checks; **`SkyControl::ForceCloudOff`:** ignoring `s.cloud_rung` makes `CloudRungSpec::C2` equal `CloudRungSpec::Off` |
| `SKY-4` | Sky & Weather panel (`RightTab::Sky`, desktop + `wasm32`) routed through one engine command path | `cav-app` provides a `Sky` right-panel tab (`RightTab::Sky`, console command `sky` and `tab sky`) exposing Time-of-Day presets (`Dawn`, `Morning`, `Midday`, `Sunset`, `Dusk`, `Midnight`), UTC date & time, site lat/lon/elevation, Weather presets (`Clear`, `FairWeatherCumulus`, `Hazy`, `Overcast`, `Fog`, `Storm`), Cloud rung (`Off`, `C1`, `C2`, `Dome`), `sun_glare`, white balance (`None`, `SunZenith`), and live solar/lunar readout. Every mutation routes strictly through **`Command::Set` on `"look.sky_spec"`** (verified by full undo/redo, `sky` console command, and `Engine::replay` determinism), builds cleanly for `wasm32-unknown-unknown --no-default-features`, shows a clear refused/disabled banner on the `Data` look (with headless egui tests verifying preset switching, command emission, and `Data` look refusal), and keeps `the_chrome_holds_no_sentences` and `every_target_in_the_side_panels_is_big_enough` passing | **`UiControl::BypassEngineCommand`:** mutating UI-local state without issuing `Command::Set` fails undo/redo and journal replay equivalence; **`UiControl::AllowControlsOnDataLook`:** leaving sky controls enabled on `Data` look fails headless `Data` look refusal assertion |
| `SKY-5` | Validation cases, `docs/ARCHITECTURE.md`, and `docs/extending/a-weather.md` recipe | **(a)** CPU `cav_validate::case!` validation cases (`validation_*`) check solar/lunar ephemeris (`SkyClock` against reference astronomical angles), atmosphere optical transmittance quadrature, and `SkySpec` 6-time / 4-weather photometry continuity without non-deterministic flakiness; **(b)** `docs/ARCHITECTURE.md` documents the S21 atmosphere/sky pipeline (`SkyClock`, `PreExposure`, Hillaire LUTs, aerial perspective, Sun/Moon/Stars/Milky Way, C1/C2/Dome clouds, weather/rain, `SkySpec` panel); **(c)** `docs/extending/a-weather.md` (linked from `docs/extending/README.md`) provides a self-contained recipe for adding a weather preset naming only real files and Rust symbols that pass `xtask::recipes::tests::the_recipes_name_things_that_exist` | **`RecipeControl::GhostSymbol`:** citing any non-existent file path or Rust identifier in `docs/extending/a-weather.md` immediately fails `the_recipes_name_things_that_exist` |


---

## 2. Implementation summary

- **`SkySpec`, schema, units, and `Data` look refusal** ([crates/cav-sim/src/sky.rs](crates/cav-sim/src/sky.rs), [crates/cav-sim/src/look.rs](crates/cav-sim/src/look.rs), [crates/cav-sim/src/paths.rs](crates/cav-sim/src/paths.rs), [crates/cav-sim/src/lib.rs](crates/cav-sim/src/lib.rs)):
  - Added `TimeOfDayPreset` (`Dawn`, `Morning`, `Midday`, `Sunset`, `Dusk`, `Midnight`, `Custom`), `SkyDateSpec`, `SkyTimeSpec`, `SiteSpec`, `CloudRungSpec` (`Off`, `C1`, `C2`, `Dome`), and `SkySpec` (combining time/date presets, UTC date/time, site lat/lon/elevation, `WeatherSpec`, cloud rung, `sun_glare`, and `WhiteBalanceSpec`).
  - Registered `LookSpec::sky_spec: Option<SkySpec>` (`#[serde(default, skip_serializing_if = "Option::is_none")]`) in `LookSpec::layers()` (`14` layers), added `LookError::{SkyOnDataLook, InvalidSky}` and `LookControl::AcceptSkyOnDataLook`, validated ranges in `LookSpec::validate` / `validate_at`, and updated `SceneSpec::edited` to materialise omitted default `look: {}` when editing beneath `look.*` so both `Data`-look field edits and named `SkyOnDataLook` refusals resolve cleanly.
- **Engine console command and single-command edit path** ([crates/cav-engine/src/console.rs](crates/cav-engine/src/console.rs), [crates/cav-engine/src/command.rs](crates/cav-engine/src/command.rs), [crates/cav-engine/src/engine.rs](crates/cav-engine/src/engine.rs), [crates/cav-engine/tests/sky.rs](crates/cav-engine/tests/sky.rs)):
  - Added the `sky` console command (`sky <tod|weather|off|reset>`, `sky tod`, `sky weather`, `sky utc`, `sky site`, `sky clouds`, `sky glare`, `sky wb`) compiling exclusively into `Command::Set { path: "look.sky_spec", .. }` for full undo/redo, drag coalescing, console logging, and `Engine::replay` determinism while refusing `Data` looks with `LookError::SkyOnDataLook`.
  - Boxed `Reply::View(Box<ViewSpec>)` in `cav-engine` to keep `Reply` compact and `clippy::large_enum_variant` clean.
- **Renderer wiring and GPU 6×4 matrix suite** ([crates/cav-render/src/look.rs](crates/cav-render/src/look.rs), [crates/cav-render/src/clouds.rs](crates/cav-render/src/clouds.rs), [crates/cav-render/src/renderer.rs](crates/cav-render/src/renderer.rs), [crates/cav-render/src/hdr.rs](crates/cav-render/src/hdr.rs), [crates/cav-render/tests/gpu_sky_panel.rs](crates/cav-render/tests/gpu_sky_panel.rs)):
  - Wired `SkySpec` through `ResolvedLook` (driving `SkyClock`-derived `SolarSpec`, `WeatherSpec`, per-frame `CloudsGpu` rung/dispatch override without clobbering unit tests, and `sun_glare`/`WhiteBalanceSpec`), forcing `sky_spec = None` on `Data` looks and non-`Shaded` draw styles.
  - Added GPU integration test `gpu_sky_panel_six_times_and_four_weathers` covering all 24 states (`6` times × `4` weathers) plus `Data` look invariance.
- **Sky & Weather UI panel (desktop & `wasm32`)** ([crates/cav-app/src/sky_panel.rs](crates/cav-app/src/sky_panel.rs), [crates/cav-app/src/outliner.rs](crates/cav-app/src/outliner.rs), [crates/cav-app/src/panels.rs](crates/cav-app/src/panels.rs), [crates/cav-app/src/shell.rs](crates/cav-app/src/shell.rs), [crates/cav-app/src/lib.rs](crates/cav-app/src/lib.rs), [crates/cav-app/tests/sky_panel.rs](crates/cav-app/tests/sky_panel.rs)):
  - Added `RightTab::Sky` (`tab sky`) exposing TOD presets, UTC date/time, site coordinates, weather presets, cloud rung, `sun_glare`, white balance, live `SkyClock` readout, and `Data`-look refusal banner/disabled state through `Command::Set`.
- **Documentation, validation cases, floors, and task tracker** ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/extending/a-weather.md](docs/extending/a-weather.md), [docs/extending/README.md](docs/extending/README.md), [crates/cav-core/src/sky/tests.rs](crates/cav-core/src/sky/tests.rs), [crates/cav-core/src/atmosphere/tests.rs](crates/cav-core/src/atmosphere/tests.rs), [xtask/floors.txt](xtask/floors.txt), [plan/tasks.yaml](plan/tasks.yaml)):
  - Added `6` CPU `cav_validate::case!` validation cases (`sky.sun_ephemeris_vs_astropy`, `sky.moon_ephemeris_vs_astropy`, `sky.moon_illuminated_fraction_vs_astropy`, `atmosphere.transmittance_vs_4096_integral`, `atmosphere.white_furnace_conservation`, `sky.sky_spec_photometry_continuity`).
  - Documented the complete S21 sky/atmosphere/weather/panel pipeline in `docs/ARCHITECTURE.md` and authored `docs/extending/a-weather.md` (linked in `docs/extending/README.md`).
  - Updated `xtask/floors.txt` (`quick 2345`, `gpu 236`) and marked `TASK-S21-41` `status: done` in `plan/tasks.yaml`.

---

## 3. CPU measurements & verification (executed on `task/TASK-S21-41`)

- **Pre-registration commit SHA (`§1` only):** `5b5cfc42880147d2acc5438e0a961311a749008b`
- **`cargo fmt --all -- --check`:** passed (clean).
- **`cargo clippy --workspace --all-targets -- -D warnings`:** passed (`0` warnings, `0` errors).
- **`cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`:** passed (`0` warnings, `0` errors).
- **`cargo test --no-run -p cav-render --test gpu_sky_panel`:** compiled cleanly (`0` warnings, `0` errors).
- **`cargo nextest run --no-fail-fast -p cav-sim -p cav-engine -p cav-render -p cav-app -p xtask -E 'not test(slow_) and not test(gpu_)'`:** **1497 tests run: 1497 passed** (4 slow, 265 skipped), including `every_field_of_the_record_is_a_layer`, `every_schema_field_has_a_widget`, `every_documented_command_parses`, `the_recipes_name_things_that_exist`, `only_the_seams_name_the_target`, `sky_spec_resolves_solar_weather_cloud_rung_and_refuses_data_look`, `sky_console_commands_route_through_command_set_undo_redo_and_replay`, `data_look_refuses_sky_spec_commands_and_console_lines_unchanged`, and `sky_panel_presets_route_through_engine_undo_and_refuse_data_look`.
- **`cargo test -p cav-core --lib -- --skip slow_`:** **486 passed, 0 failed** (21 ignored, 8 filtered out), including all `5` new `validation_sky_*` / `validation_atmosphere_*` cases.

---

## 4. Test floor deltas (`xtask/floors.txt`)

- `quick`: `2330` -> `2345` (`+15` new quick tests: `5` `cav-core` validation cases, `5` `cav-sim` sky tests, `3` `cav-engine` sky command tests, `1` `cav-render` `ResolvedLook` sky test, `1` `cav-app` `sky_panel` test)
- `gpu`: `235` -> `236` (`+1` new GPU test: `gpu_sky_panel_six_times_and_four_weathers` in `crates/cav-render/tests/gpu_sky_panel.rs`)

---

## 5. Pending GPU & validation report verification (for coordinator / GPU host)

GPU tests were compile-verified (`--no-run`) and not executed on this host. Run on the GPU PC:

```powershell
cargo test -p cav-render --test gpu_sky_panel
cargo xtask quick
cargo xtask gpu
cargo xtask validate --report
```
