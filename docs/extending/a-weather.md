# Adding a weather preset

**Example to read:** `WeatherPreset::FairWeatherCumulus` and `WeatherSpec::fair_weather_cumulus()` in
`crates/cav-sim/src/weather.rs`; `SkySpec::with_weather_preset()` in `crates/cav-sim/src/sky.rs`;
`ResolvedLook::of()` in `crates/cav-render/src/look.rs`; `Renderer::draw_with_world_route_depth()` in
`crates/cav-render/src/renderer.rs`; `sky_panel::draw()` in `crates/cav-app/src/sky_panel.rs`; and
`crates/cav-render/tests/gpu_weather.rs`. The design is `docs/research/atmosphere.md` §§7 & 10.

Every weather state is one validated `WeatherSpec` record carried by `LookSpec::weather` or
`SkySpec::weather`. Clear air, haze, radiation fog, overcast decks, cumulus, and storms share one
spherical atmosphere medium (`WeatherSpec::to_atmosphere_with_rain()`), one cloud deck specification
(`CloudWeatherSpec::to_cloud_spec()`), and one wind profile (`WeatherSpec::to_cloud_wind_profile()`).
Do not add a second fog shader or a separate weather renderer.

## The files to touch, in order

1. **Add the variant and preset parameters in `crates/cav-sim/src/weather.rs`.**
   - Add the new enum variant `WeatherPreset::MyWeather` to `WeatherPreset`, append it to
     `WeatherPreset::ALL` (bumping its `[Self; 6]` length), and add its display string in
     `WeatherPreset::name()` plus lowercase aliases in `WeatherPreset::parse()`.
   - Add a `const fn` constructor `WeatherSpec::my_weather()` setting ambient Koschmieder
     `visibility_m`, optional `ground_fog` (`GroundFogSpec`), `clouds` (`CloudWeatherSpec`), optional
     `wind` (`WeatherWindSpec`), `precipitation_mm_h`, `ground_wetness`, and `rainbow`.
   - Wire `WeatherPreset::MyWeather => Self::my_weather()` into `WeatherSpec::from_preset()`.
   - Keep `WeatherSpec::validate()` satisfied (`visibility_m` in `10..=1e7 m`, `layer_top_m >
     layer_base_m`, `coverage` in `0..=1`, `precipitation_mm_h` in `0..=500 mm/h`).

2. **Expose the preset in the console and Sky panel.**
   - `crates/cav-engine/src/console.rs`: `sky <word>` and `sky weather <word>` already call
     `WeatherPreset::parse()`, so every alias added in step 1 automatically compiles to
     `Command::Set { path: "look.sky_spec", .. }`; update the `"sky"` `CommandDoc` `usage` line in
     `COMMANDS` to list the new preset name.
   - `crates/cav-app/src/sky_panel.rs`: `sky_panel::draw()` iterates over `WeatherPreset::ALL`;
     add a concise short label arm for `WeatherPreset::MyWeather` inside that match so button chrome
     stays compact on both desktop and `wasm32`.
   - Verify no `Data`-look leak: `LookSpec::validate()` must continue refusing both
     `LookError::WeatherOnDataLook` and `LookError::SkyOnDataLook`, and `ResolvedLook::of()` must force
     `weather` and `sky_spec` to `None` when `LookSpec::is_data_layers()` is `true`.

3. **Verify atmosphere and cloud lowering in `crates/cav-render/`.**
   - Confirm `WeatherSpec::to_atmosphere_with_rain()` drives `AtmosphereGpu` via
     `SkyFrame::atmosphere_override` and `WeatherSpec::to_cloud_spec()` drives `CloudsGpu::prepare()`
     in `crates/cav-render/src/renderer.rs`.
   - If the new preset uses rain or elevated clouds, check `WeatherSpec::to_cloud_wind_profile()`
     and ensure pre-exposure continuity across twilight (`Daylight::from_solar_photometric()`).

4. **Add tests and recipe verification.**
   - Update `crates/cav-sim/src/look.rs` (`wth4_wth5_look_weather_schema_round_trip_badge_and_data_refusal`)
     and `crates/cav-sim/src/sky.rs` (`sky_spec_round_trips_through_ron_json_schema_and_path_edits`) —
     both iterate `WeatherPreset::ALL` automatically.
   - Add or extend a GPU rendering check in `crates/cav-render/tests/gpu_weather.rs` or
     `crates/cav-render/tests/gpu_sky_panel.rs` (`gpu_sky_panel_six_times_and_four_weathers`) and a
     headless UI button check in `crates/cav-app/tests/sky_panel.rs`.
   - Run `cargo test -p cav-sim`, `cargo test -p cav-engine --test sky`, `cargo test -p cav-app --test sky_panel`,
     and `cargo test -p xtask` (`the_recipes_name_things_that_exist`).
