# Adding a sound generator or DSP stage (`cav-audio`)

**Example to read:** `AudioRenderer::render_callback` in `crates/cav-audio/src/render.rs`,
`DirectModel::build_tick_snapshot` in `crates/cav-audio/src/direct.rs`,
`HrtfSet::from_cavhrtf_bytes` and `HrirConvolver::process_sample` in `crates/cav-audio/src/hrtf.rs`,
`AmbisonicBus::decode_and_add_block` in `crates/cav-audio/src/ambisonics.rs`,
`AirMedium::alpha_db_per_m` in `crates/cav-audio/src/air.rs`,
`trace_occlusion_and_diffraction` in `crates/cav-audio/src/occlusion.rs`,
`HeadShadowShelf::process` in `crates/cav-audio/src/panning.rs`, `DelayLine::read` in
`crates/cav-audio/src/delay.rs`, `Ramp::try_new` in `crates/cav-audio/src/ramp.rs`, and
`evaluate_audio_budget` / `AudioQuality::from_rung` / `DirectModel::build_debug_overlay` in
`crates/cav-audio/src/quality.rs` and `crates/cav-audio/src/direct.rs`;
the tests that hold them are in `crates/cav-audio/src/tests.rs`,
`crates/cav-engine/tests/debug_overlays.rs`, `crates/cav-render/src/scene.rs`, and
`crates/cav-app/tests/shell.rs`
(`sa1_iso9613_air_absorption_and_10_distances_1_to_200m_hold_with_controls`,
`sa3_r2_voxel_transmission_coincidence_flanking_and_doorway_controls`,
`sa4a_portable_fresnel_quadrature_and_paraxial_half_plane_within_0_2_db`,
`sa4b_and_c_slots_3lambda_kirchhoff_multi_edge_and_arrival_delay`,
`occ9_body_occluders_sa6_sa7_r2_and_cpu_ray_cost`,
`sa5_hrtf_white_noise_itd_ild_licence_and_controls_hold`,
`hrtf_time_aligned_interpolation_eliminates_wide_angle_comb_filtering`,
`sa5b_ambisonic_order3_vs_order1_itd_and_diffuse_bus_hold`,
`sa6_gain_ramp_splatter_is_below_minus_60_db_and_short_controls_fail`,
`sa6_and_sa7_hrtf_orbit_splatter_and_diffuse_bus_byte_identity_hold`,
`sa7_bytes_are_identical_across_runs_callbacks_1_to_1500_and_threads`,
`sa8_delay_line_doppler_passes_cubic_and_sinc16_and_fails_nearest_and_linear`,
`sa8_r1_direct_renderer_trajectory_doppler_and_controls_hold`,
`r1_woodworth_itd_and_head_shadow_shelf_match_kemar_and_controls_fail`,
`audio_quality_ladder_caps_over_budget_badges_and_controls`,
`output_mode_headphones_vs_speakers_and_debug_overlay_extraction_hold`,
`audio_rays_and_probes_debug_views_toggle_independently`,
`audio_overlay_draws_listener_sources_rays_and_probes_and_nothing_when_off`,
`s31_11_quality_ladder_badges_over_budget_control_output_mode_and_overlays`,
`sa19_sonification_audification_earcons_bus_isolation_and_controls`, and
`s31_12_sonification_toggle_badges_and_journal_isolation`). The design is
`docs/research/audio.md` §§2.1, 2.2, 2.3, 2.6, 3.4, 4.1, 6.1, 7, 8, 9.1 and 9.2; the records are
`docs/slices/S31/TASK-S31-02-report.md`, `docs/slices/S31/TASK-S31-03-report.md`,
`docs/slices/S31/TASK-S31-04-report.md`, `docs/slices/S31/TASK-S31-05-report.md`,
`docs/slices/S31/TASK-S31-11-report.md`, and `docs/slices/S31/TASK-S31-12-report.md`.

## The rules

1. **No I/O and no engine dependency.** `crates/cav-audio/Cargo.toml` depends on `cav-core` alone (held by
   `the_crates_depend_as_the_plan_says` in `xtask/src/workspace.rs`). Device output (`cpal` behind
   `crates/cav-app/src/audio/native.rs` and `crates/cav-app/src/audio/web.rs`), Web Audio worklets and WAV file
   writing (`crates/cav/src/audio_cli.rs`) belong in `cav-app` and `cav`, which pass plain `TickSnapshot` values in.
2. **Bit-exact arithmetic only.** Every calculation on the audio path uses only `+`, `-`, `*`, `/` and
   `sqrt` of `f64`, integers, `cav_core::trig` (`sin_turns()`, `cos_turns()`, `sin_cos_turns()`),
   `cav_core::portable` (`ln()`, `exp()`), `portable_asin()` and `cav_core::cadence::keyed`. Never call `mul_add`
   or platform `libm` float transcendentals: the source scan `bit_exact_source_scan_and_resource_bounds_hold`
   rejects them so native and WebAssembly builds produce the same bits.
3. **Fixed internal block and deterministic voice order.** Host callbacks of arbitrary length go through
   `BlockRing` (`BLOCK_LEN`, `SOFTWARE_LATENCY_SAMPLES`), so DSP blocks always step on `128`-sample boundaries.
   Per-voice blocks may be rendered in parallel across worker threads, and are always summed in ascending
   `SourceId` order.
4. **Control ticks on the audio sample clock.** `ControlTick` runs every `CONTROL_TICK_SAMPLES` (`1 024`
   samples at `SAMPLE_RATE_HZ`) on `SampleClock`, independent of engine `Time` and `0.05 s` solver steps;
   poses between engine keyframes are read through `PoseTrack::sample_tick`
   (`control_tick_between_engine_steps_reads_interpolated_pose`).
5. **Click-free ramps and physical power.** Control-rate target changes smooth through `Ramp` of at least
   `MIN_RAMP_SAMPLES` (`30 ms` = `1 440` samples at `48 kHz`), keeping out-of-band splatter below `-60 dB`.
   Every `Generator` in `crates/cav-audio/src/source.rs` is a pure function of the integer sample index whose
   mean-square output equals `SoundSource::total_ear_power_watts`
   (`sound_source_power_spectrum_and_free_field_intensity_are_consistent`).
6. **Bounded before allocation and open-licenced.** Check counts against `MAX_SOURCES`,
   `MAX_DELAY_SAMPLES`, `MAX_SAMPLE_TABLE_LEN`, `MAX_HRTF_FILE_BYTES`, `MAX_HRTF_DIRECTIONS`,
   `MAX_HRIR_TAPS`, `MAX_HRIR_ABS_TAP`, `MAX_AMBISONIC_CHANNELS`, `MAX_OFFLINE_FRAMES`,
   `MAX_SLAB_MARCH_CELLS`, `MAX_FACE_WALK_CELLS`, `MAX_EDGE_SPAN_CELLS`,
   `MAX_CORNER_GRAPH_NODES`, `MAX_CORNER_ASTAR_EXPANSIONS`, `MAX_DYNAMIC_BODY_OCCLUDERS`,
   `MAX_WORLD_MATERIALS`, and record any new user-sized allocation in `docs/slices/S2.md` §3.1.
   Any HRTF dataset must pass `HrtfLicence::from_wire_code` (refusing `CIPIC`, `HUTUBS`,
   `SteamAudio` and `Unverified`) and run direct time-domain FIR convolution with zero FFT
   block-size dependence.

7. **Quality rungs, caps, output modes and debug overlays (`TASK-S31-11`).**
   - `AudioQuality::ALL` maps 1-to-1 to `QualityRung`; per-platform resource/timing limits live in
     `AudioCaps::desktop` and `AudioCaps::web` (`crates/cav-audio/src/quality.rs`).
     Every rung checks CPU tick/quantum time, `late_ticks`, GPU time (`0.0 ms` on `R0`–`R4`), and
     source/HRTF/probe counts via `evaluate_audio_budget` so over-budget or capped rungs always raise a
     badge in `crates/cav-app/src/header.rs` and `crates/cav-app/src/panels.rs`.
   - `AudioOutputMode::spatial_mode_for` and `AudioOutputMode::diffuse_order_for` select either
     headphone binaural rendering (`AudioOutputMode::Headphones`) or constant-power stereo speaker
     panning without HRTF (`AudioOutputMode::Speakers`).
   - Listener, source, ray, and probe overlays are bounded by `MAX_AUDIO_OVERLAY_RAYS` and
     `MAX_AUDIO_OVERLAY_PROBES`, toggled via `ViewField::AudioRays` and `ViewField::AudioProbes` in
     `crates/cav-engine/ui/debug.ron`, extracted with `DirectModel::build_debug_overlay` into
     `cav_sim::audio::AudioOverlayFrame` (`crates/cav-sim/src/audio.rs`), and rendered in `cav-render`
     through `with_audio_overlay` (`crates/cav-render/src/scene.rs`) without mutating scene undo history.

## Steps to add a generator or per-voice stage

1. Pre-register the pass criterion and its failing control arm in `docs/slices/S31/` before measuring.
2. Add the generator variant to `Generator` in `crates/cav-audio/src/source.rs` (normalised to
   `SoundSource::total_ear_power_watts`) or the per-voice stage inside `crates/cav-audio/src/render.rs`,
   smoothing any control-tick parameter with `Ramp::try_new`.
3. Wire any new rung budget, cap reason, output mode, or overlay field in
   `crates/cav-audio/src/quality.rs`, `crates/cav-engine/ui/debug.ron`, `crates/cav-app/ui/actions.ron`,
   and `crates/cav-app/src/audio_scene.rs`.
4. Add a unit test with a paired failing control in `crates/cav-audio/src/tests.rs` (plus
   `crates/cav-app/tests/shell.rs` for chrome/badges/overlays) and run
   `verify_byte_identity()` across callback sizes `1 … 1 500` and `1, 2, 6` threads.
