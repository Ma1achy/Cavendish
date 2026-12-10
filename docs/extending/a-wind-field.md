# Adding or changing a wind field

**Example to read:** `cav_core::wind` (`crates/cav-core/src/wind.rs`): `WindField`, `AnalyticWind`,
`WindSpec` and `MeanProfile`; held by `crates/cav-core/src/wind/tests.rs`. The design is
`docs/research/sway.md` §5 and the record is `docs/slices/S6/TASK-S6-33-report.md`.

**One trait for analytic gusts and coupled air.** `WindField::velocity` takes a world-frame position
(`Vec3`, metres: `x` east, `y` north, `z` up) and a scene instant (`Time`) and returns a 3-D air
velocity (`Vec3`, metres per second) with `&self` and no mutable state. `AnalyticWind` implements it
in closed form for `Gait` sway rigs, dynamic tree joints and cloth; S14's air solver implements the
same trait so moving structures take their relative velocity through one interface.

## The rules

1. **No mutable state.** Evaluation takes `&self` and `(x, t)` alone. Random frequencies, phases and
   cross-wind wavenumbers are pure functions of `(seed, STREAM_WIND, substream, mode)` through
   `cav_core::cadence::keyed`, so scrubbing forward, backward, out of order or across worker threads
   gives identical `f64` bits (`wnd1_seekable_scrub_order_threads_and_time_spans_are_bit_identical`).
2. **Time without cancellation.** Phases are reduced through `cav_core::time::turns` after applying
   Taylor's streamwise advection delay via `Time::add_exact`, never `f * t.seconds()`, so a thirty-year
   timeline keeps sub-ulp phase fidelity.
3. **Same bits on every platform.** Sines and cosines go through `cav_core::trig::cos_turns`, and
   logarithms, exponentials and normal quantiles go through `cav_core::portable`. No platform
   transcendental and no `mul_add` may appear (`cav_core::recipe::banned_calls`, checked by
   `wnd5_wind_module_calls_no_platform_transcendentals_or_mul_add`).
4. **Cap caller-set work.** Any harmonic count or grid dimension is bounded before allocation
   (`MAX_WIND_MODES`, checked in `WindSpec::validate`, returning `WindError`).
5. **Ground and calm limits.** Wind vanishes at and below ground plus zero-plane displacement, and
   `AnalyticWind::calm` (or `CalmWind`) returns exact `Vec3::ZERO` (`+0.0` bits) everywhere
   (`wnd4_vertical_shear_profiles_calm_limits_and_parameter_validation`).

## Adding a spectrum, a shear profile or a new `WindField`

1. For a vertical shear law, add a variant to `MeanProfile` beside `MeanProfile::LogLaw` and
   `MeanProfile::PowerLaw`, validate its parameters in `WindSpec::validate`, and evaluate it with
   `cav_core::portable` primitives.
2. For a gust spectrum, provide its dimensionless reduced form beside `kaimal_u_reduced()`,
   `kaimal_v_reduced()`, `kaimal_w_reduced()` and `kaimal_u_variance_fraction()`, and integrate each
   log-bin's variance so single-seed band energy and multi-seed FFT periodograms match the target
   within the stated tolerance (`wnd2a_modal_quadrature_matches_kaimal_within_five_percent`,
   `wnd2b_time_series_fft_psd_matches_kaimal_within_five_percent`).
3. For steady-state modal consumers (`AnalyticWind::u_harmonics`, `AnalyticWind::v_harmonics`,
   `AnalyticWind::harmonic_phase_turns`, consumed by `Gait::Sway` and `SwaySpec` in
   `crates/cav-sim/src/rig/sway.rs` and checked by
   `swy4_seekable_scrub_order_threads_time_spans_sdof_response_and_taylor_advection` in
   `crates/cav-sim/tests/sway.rs`), keep harmonic frequencies, amplitudes and frozen-turbulence
   wavenumbers accessible without stepping (`wnd3_frozen_turbulence_advection_delay_and_crosswind_coherence`).
4. Pre-register the pass criterion and its failing control arm in the slice report before measuring,
   then run `cargo test -p cav-core --lib wind::` and `cargo test -p xtask`.
