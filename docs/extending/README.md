# Extending Cavendish

A recipe for each kind of thing that can be added. Each names one existing example to read
beside it, lists the files to touch in order, and says which tests then hold the addition. Read
`docs/ARCHITECTURE.md` first for where things live, and `CONTRIBUTING.md` for the rules on tests.

| To add | Recipe | Read this example |
|---|---|---|
| the rigid solver: an analytic shape, a row of the soft step, a rule of contact | [a-contact-body.md](a-contact-body.md) | `World::step_frame` and `soft_substep` in `crates/cav-sim/src/dynamics/world.rs` |
| a kind of motion (with how its path is drawn), or a field of a body | [a-body-or-a-motion.md](a-body-or-a-motion.md) | `Motion::Linear` in `crates/cav-sim/src/motion.rs` |
| an event: a condition or an action of a rule (*when, do*), with its crossing and its resolved form | [an-event-action.md](an-event-action.md) | `Action::Material` in `crates/cav-sim/src/events/resolve.rs` |
| something with mass that is not a point or a sphere | [a-source.md](a-source.md) | `Slab` in `crates/cav-core/src/forward.rs` and `SourceId::Floor` in `crates/cav-sim/src/read.rs` |
| a plot a pane can show, and export as a figure | [a-plot.md](a-plot.md) | the flight diagram (`PaneContent::Flight`) |
| a layer of the beauty look (sun and sky, tone curve, fog, ambient occlusion, colour) | [a-look-layer.md](a-look-layer.md) | `crates/cav-render/src/daylight.rs` and `daylight.wgsl`; `LookSpec` in `crates/cav-sim/src/look.rs` |
| a view type a viewport can show, a control of a viewport's header, or a layout of the figure (a mosaic) | [a-view-or-a-layout.md](a-view-or-a-layout.md) | the Analysis layout in `crates/cav-app/ui/layouts.ron`; `Mosaic` in `crates/cav-sim/src/mosaic.rs` |
| a column of a dataset, with its role (what a model may be shown) | [a-dataset-field.md](a-dataset-field.md) | `shots.phase` in `REFERENCE`, `crates/cav-data/src/fields.rs` |
| a kind of noise on a tower (white, coloured from a PSD, shared, a line, a drift), keyed by shot | [a-noise-kind.md](a-noise-kind.md) | `Psd::Lorentzian` in `crates/cav-sim/src/noise.rs` |
| a parameter family of the likelihood, or a non-learned baseline and its CRB row | [a-baseline.md](a-baseline.md) | `fit()` in `crates/cav-infer/src/baseline.rs` and `Study` in `crates/cav-infer/src/report.rs` |
| a command, with its console, CLI and MCP faces | [a-command.md](a-command.md) | `Command::Compare` and the console's `compare` |
| a debug view (a pane overlay) or a counter set, with its console, CLI and MCP faces | [a-debug-view.md](a-debug-view.md) | the row `overlay.bands` of `crates/cav-engine/ui/debug.ron` |
| a dev scene | [a-dev-scene.md](a-dev-scene.md) | `staggered` in `crates/cav-sim/src/dev.rs` |
| a validation case | [a-validation-case.md](a-validation-case.md) | `timing.offset_shifts_one_tower` in `crates/cav-sim/src/read.rs` |
| a shape a body can be made of | [a-shape.md](a-shape.md) | `Ellipsoid` in `crates/cav-core/src/voxel/shape.rs` |
| a body made of voxels | [a-voxel-body.md](a-voxel-body.md) | `platonic_row` in `crates/cav-sim/src/dev.rs` |
| static matter in the world volume: a kind of piece, or a material | [a-world-piece.md](a-world-piece.md) | `PieceKind::Terrain` in `crates/cav-sim/src/world.rs` |
| a generated world: a recipe of layers and expressions, the same chunk bits everywhere | [a-world-recipe.md](a-world-recipe.md) | `Layer::HeightField` and `Expr::Value` in `crates/cav-core/src/recipe.rs` |
| where the Sun or Moon is at a time and site (a better ephemeris, a site, a phase), for the sky and the tide | [a-sky-body.md](a-sky-body.md) | `SkyClock` in `crates/cav-core/src/sky.rs` |
| a weather preset (Koschmieder visibility, ground fog, cloud deck, wind, rain, Sky panel button) | [a-weather.md](a-weather.md) | `WeatherPreset::FairWeatherCumulus` and `WeatherSpec::fair_weather_cumulus()` in `crates/cav-sim/src/weather.rs` |
| a light or emitter whose strength is physical (lux, cd/m²), its exposure, its cap, or the night tone | [a-photometric-source.md](a-photometric-source.md) | `PreExposure::of` in `crates/cav-core/src/photometry.rs` |
| the spherical atmosphere medium (Rayleigh, Koschmieder Mie visibility, ozone, ground albedo) or its four CPU/GPU lookup tables | [an-atmosphere-medium.md](an-atmosphere-medium.md) | `AtmosphereLuts::build` in `crates/cav-core/src/atmosphere.rs` and `AtmosphereGpu` in `crates/cav-render/src/atmosphere.rs` |
| a physical sound generator or deterministic DSP stage in `cav-audio` (`+ - * / sqrt` only, `128`-sample `BlockRing`, `>= 30 ms` ramps, `SourceId`-ordered sum) | [an-audio-stage.md](an-audio-stage.md) | `AudioRenderer::render_callback` in `crates/cav-audio/src/render.rs` and `DelayLine::read` in `crates/cav-audio/src/delay.rs` |
| a wind field, vertical mean shear profile, or keyed gust spectrum (`WindField`) | [a-wind-field.md](a-wind-field.md) | `AnalyticWind::new` in `crates/cav-core/src/wind.rs` |
| a vehicle class, a car's fitted layout, or a measured vehicle held out of the fit | [a-vehicle.md](a-vehicle.md) | `car_parts()` in `crates/cav-sim/src/vehicle/classes.rs` |
| a material (the library or a scene's own), or a body of several | [a-material.md](a-material.md) | `scenes/materials.ron` |
| a layer of the look (how a pane's world is lit and finished: AO, sun, sky, tone, fog, colour), with the data look unchanged and the badge | [a-look-layer.md](a-look-layer.md) | `emitter_light` in `crates/cav-sim/src/look.rs` |
| a density function on a material, or a new kind of one | [a-density-function.md](a-density-function.md) | `crates/cav-core/src/density/tests.rs` |
| a timed pass of the frame, or a part of one, on the GPU (a scope, a mark, a counter) | [a-gpu-scope.md](a-gpu-scope.md) | the scene pass in `Renderer::draw_things`, `crates/cav-render/src/gpu_time.rs` |
| a case of the perf tier (a script held to a stored baseline: counters and leaks fail, times are recorded) | [a-perf-case.md](a-perf-case.md) | `CASES` in `xtask/src/perf.rs` |
| something the profiler streams live to a viewer (Tracy): a new kind of event, or running a viewer | [a-live-viewer.md](a-live-viewer.md) | `crates/cav-prof/src/live.rs` |
| anything a browser page cannot do (threads, files, waiting on the GPU) | [the-web-build.md](the-web-build.md) | `crates/cav-engine/src/forward/inline.rs` |
| something the first-person camera collides with (a new kind of matter) | [something-the-camera-collides-with.md](something-the-camera-collides-with.md) | `Matter::sphere` in `crates/cav-app/src/occupancy.rs` |
| a profiling script, a field of the profile summary, or a hot-spot rule | [profiling.md](profiling.md) | `crates/cav/src/profile/run.rs` |
| to the window: an action (menu item, key, palette entry), a button of the transport, a tool (its flyout, its options row), a layout, a panel or window, a starter | [a-tool-or-panel.md](a-tool-or-panel.md) | `proj-toggle` in `crates/cav-app/ui/actions.ron`; the Place tool |
| a layer of a look (the beauty look's ambient occlusion, sun, sky, tone curve, fog, colour or glow): a field of `LookSpec`, its badge row, its resolved switch and its shader branch, with the data look left byte for byte as it was | [a-look-layer.md](a-look-layer.md) | `ambient_occlusion` in `crates/cav-sim/src/look.rs` and `crates/cav-render/src/ao.rs` |
| a measure of the level of detail (a rule, a flight, a criterion with its control arm, the swap log) | [a-lod-measurement.md](a-lod-measurement.md) | `lod_transitions_before.rs` in `crates/cav-sim/tests` |
| the level selection rule (a cut of the brick octree by screen-space error, its source of `E`, a criterion with its control, the golden swap log) | [a-level-selection.md](a-level-selection.md) | `cut/tests.rs` in `crates/cav-sim/src/world` |

Whatever you add: every public item documented with its unit and frame; a test with a control
arm; and if its size can be set by a scene, a view or a command, a bound and a row in the table
of `docs/slices/S2.md` §3.1.

Every function, test and case a recipe names is checked against the code by a test (`xtask`:
`the_recipes_name_things_that_exist`), so a rename fails `quick` until the recipe follows it.
