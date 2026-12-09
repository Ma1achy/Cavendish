# TASK-S21-27: the photometric unit and pre-exposure (T-EXP3)

Branch `task/TASK-S21-27`. Brief: `plan/tasks.yaml` TASK-S21-27; `docs/research/atmosphere.md` §2 and §8.2 to §8.4;
the measurement `docs/research/atmosphere/m4_ladder.py` (output `m4_ladder.out`).

## 1. Pass criteria (written 9 Dec 2026, before the module existed)

`git log -- docs/slices/S21/TASK-S21-27-report.md` shows this section first. The module is
`cav_core::photometry` (pure arithmetic, an `f32` twin of the WGSL) and `cav-render`'s `exposure.wgsl` with its
uniform. S21-17 (the HDR route and the final pass) and S21-18 (exposure) are **not on main**; this task does not
wait for them: it builds the unit, the pre-exposure, the cap and the night tone as functions with a twin, and the
chain they sit in is modelled in the tests as the stages the brief names (pre-exposure in the light, an
`rgba16float` store, a 4-sample plain average, the final pass's `2^EV` in `f32`, a neutral curve, the sRGB encode).
The `f16` store is emulated by `f16_round` (round to nearest even, subnormals, overflow to infinity), itself held to
all 65 536 bit patterns. Numbers below are the brief's or the note's `m4_ladder.out`; none is moved after a run.

| # | Property | Pass | Control (the broken variant must fail the same test) |
|---|---|---|---|
| U1 | The unit white is defined in lux: `from_lux(unit_white_lux)` is 1; a white (albedo 1) lit by illuminance `E` has radiance `E / pi` cd/m², so `from_cd_m2(unit_white_lux / pi)` is 1 and `to_cd_m2` inverts it | default 1e5 lx; 1e5 lx is exactly 1.0, a round trip within 1e-12 relative; a unit of 2e5 lx halves every ratio exactly | reading lux as cd/m² (no `1/pi`) is out by a factor 3.14 |
| U2 | The ladder in the unit, from the module's own functions, against `m4_ladder.out` | sun disc `pi / omega` for diameters 0.527 to 0.545 deg within 4.55e4 to 4.65e4 (the note: 4.57e4 to 4.62e4); full-Moon white `0.26 lx` is 2.60e-6 within 0.5 %; moonless floor 1 mlx is 1.0e-8 within 0.5 %; the day-to-moonlit span is 18.6 stops within 0.05 | a disc diameter 10 % larger moves the sun disc by more than 5 % (the note: 14.5 %) |
| F1 | `f16_round` is IEEE binary16 round-to-nearest-even | every one of the 65 536 patterns survives widening and rounding back (NaNs as NaN); the midpoint of every adjacent pair of finite values goes to the even-mantissa one, a value one `f32` ulp above it to the upper, one below to the lower; values from 65 520 up are infinite and 65 519.99 is 65 504; values below 2^-25 are 0 | a truncating conversion fails the midpoint test (half of all midpoints) |
| F2 | The format's limits the note quotes | largest 65 504; the moonlit white 2.6e-6 stores with a relative step of 2.3 % (2.29 to 2.31); the moonless sky 1e-8 stores as 0; the sun's centre 5.4e4 stores within 0.05 % and 1.08e5 stores as infinity | n/a (a measurement of the format; the controls of C1 use it) |
| E1 | Pre-exposure is a pure function of the sky state | `PreExposure::of(SkyLight, Photometry)` called twice, and on two `SkyLight`s that differ only in a field the function must not read (none exists: the type is the whole input), gives the same bits; the same instant's `SkyClock` gives the same bits | a pixel-metered exposure (the frame's mean) gives sky bytes that differ by more than 8 codes between a frame with a lamp and one without; the pre-exposed sky bytes are identical |
| E2 | The meaning of the number: a white lit by the brightest light lands at the key (`0.5` unit-whites, a sun at 30 deg) at every sky state that is not at the bright end | `e_p = 0` for every sun altitude of 30 deg or more (the day is the unchanged EV 0 look); between sun 30 deg and the floor, the reference white (illuminance over `unit_white_lux`, times `2^e_p`) is within 1e-9 of 0.5; at the bright end (e_p = 0) the reference white is between 0.5 and 1.09; `0 <= e_p <= 28` for every state; a full Moon at the zenith with the Sun down is 17.5 to 17.6; the moonless sky 25.5 to 25.7 | a sky-state-independent constant exposure leaves the full-Moon reference white at 2.6e-6 (13.7 stops under the key) |
| E3 | Continuity: no pop as the Sun or Moon crosses the horizon, or at the horizon of the table | over a year at the default site, minute steps from midnight to midnight on 24 days (the 21st of every month, two per month at the 6th), `|d e_p|` at most 0.35 EV a minute (the physics: the Sun climbs at most 0.25 deg a minute, the twilight slope is 1.15 EV per degree: 0.29) | a hard switch (sun term when the Sun is up, Moon term otherwise) jumps by more than 3 EV at the horizon |
| E4 | Monotone: with the Moon down, lowering the Sun never lowers `e_p` | 2 000 sun altitudes from +90 to -90 deg: `e_p` non-decreasing as the altitude falls | the illuminance taken from `|sin h|` (the sign of the altitude dropped) falls in `e_p` below the horizon: the test sees a decrease |
| E5 | The pre-exposed ladder lands in the format's good range | at the noon, civil-twilight, full-Moon and moonless states: the state's own brightest quantity times `2^e_p` is in `[0.25, 1.1]` (noon: the sun's white 0.88 to 1.0; civil twilight, full Moon, moonless: the reference white 0.5), and the quantity the note says is lost without it (the moonlit white at the full-Moon state, the moonless sky at the moonless state) is at least 6.1e-5 after the multiply and at most 65 504 | the same two quantities at EV 0 with no pre-exposure: the moonless sky stores 0 and the moonlit white stores with a step over 2 % |
| X1 | The exposure range and its named errors | `EXPOSURE_EV_RANGE` is -24 to +24 (it holds the 18.6 stops of a sunlit street to a moonlit one with 5 to spare); `validate_ev` accepts -24, 0 and 24 and refuses NaN, both infinities, 1e30, -24.01 and 24.01 each with its own named variant; EV 0 is the scale 1.0 bit for bit | a range of -8 to +8 (S21-18's) refuses the 18.6 stops (control: `validate_ev_in(-8..=8, 18.6)` is an error) |
| C1 | No `inf` and no `NaN` anywhere in the chain, EV 0 to +3, sun in frame | for exposure `e` in 0, 0.5, ..., 3 applied (a) as pre-exposure and (b) as the final pass's EV: the sun disc's centre radiance 5.7e4 (and its limb samples), pre-exposed, capped, stored in `f16`, averaged over 4 samples in `f16`, exposed in `f32`, curved and encoded: every stage finite, the 8-bit pixel at the centre 255 | the same chain with no cap stores infinity from `e = 1` (5.7e4 x 2 = 1.14e5 above 65 520): the test asserts it does |
| C2 | The cap loses no energy where it matters | `disc_emission` returns the framebuffer value at most `FRAMEBUFFER_CAP` (6e4) per channel, hue kept (channel ratios within 1e-6), and the bloom's flux equal to the **uncapped** radiance times the disc's area in pixels within 1e-6 relative, for the sun at 16 px across (the note: 9.7e6 pixel-whites at 5.7e4 times 200 px^2) at `e` 0, 1, 2, 3; the flux the splat carries is split over a power-of-two square footprint so that no texel exceeds the cap and the sum of the texels is the flux within 1e-6 | the flux of the capped raster alone (cap x area) loses 47 % at `e = 1` (more than 40 %); an unspread splat of 9.7e6 x 0.003 x 2^e overflows `f16` for `e` of 1 and over |
| G1 | The sky gradient reaches the 8-bit encode with at least 64 distinct codes (the brief) | a ramp of 1 024 samples from a quarter of the level to the level (two stops), the level a moonlit white 2.6e-6 (full Moon at the zenith, Sun down: `e_p` from the sky state) and the moonless sky 1e-8: grey, and a sky colour (0.4, 0.6, 1.0) in each channel; stored in `f16` with the pre-exposure, curved by the neutral curve, sRGB-encoded: at least 64 distinct codes in the green channel, in each of the three states; the codes never decrease along the ramp | the S21-18 multiply-only route (store the radiance in `f16`, multiply by `2^e` in the final pass): at most 40 codes at the moonlit level (the f16 subnormal spacing 5.96e-8 gives 33 values across the ramp) and exactly 1 at the moonless level (all zero) |
| G2 | The same sky state gives the same bytes on two runs | the gradient's 8-bit bytes of G1, run twice, are equal (`==` on the bytes), and equal with a bright lamp in the frame (the pre-exposure does not read pixels) | the pixel-metered control of E1 |
| N1 | The night tone option (`NightTone::BlueShift`; the note's §5.5 `post.scotopic`, off in the data look) | `Off` is the identity bit for bit for every input; `BlueShift` above 3 cd/m² of scene luminance is the identity bit for bit; below 0.01 cd/m² the output is the luminance times a fixed bluish tint with the luminance kept to 1e-5 relative; between them the weight never increases with luminance (1 000 samples); the output is finite and non-negative for every non-negative input; a grey input becomes bluer, not redder; its scene luminance is read through the pre-exposure (`cd_per_stored`), so the same scene is the same output at any pre-exposure | a shift with no luminance gate changes a daylight colour by more than 1 %; one that reads the exposed value as the scene luminance gives a different answer at two pre-exposures |
| W1 | The WGSL and its uniform | `exposure.wgsl` parses and validates in naga on its own with a stub entry; every constant in it equals the Rust one (cap, tint, the two luminance thresholds); the `ExposureUniform` is 16 bytes, 4 `f32`, with the field order the WGSL reads; `wgsl_grammar` covers the file | a constant edited in a copy of the text is caught |
| D1 | The data look unchanged | no shader of the world, no uniform of the world and no scene or look field is touched by this task (the module is added; nothing calls it in the app yet); `PreExposure::IDENTITY.apply` and `scale_for_ev(0)` are the identity bit for bit over every `f32` class (zero, subnormal, normal, the largest finite); the gpu tier's existing golden tests are listed as the check that no picture moved | n/a (the identity is the property) |
| M1 | Memory | no field in `SceneSpec`, `ViewSpec`, a body or a tower; the module is arithmetic and constants, so a scene that does not use it costs nothing; `slow_the_undo_history_is_bounded_by_bytes` still passes | n/a |

### 1b. Corrections to the criteria above, found by the first CPU run (the criteria were not moved to pass)

Each is an arithmetic slip of mine against the note's own numbers, not a property weakened; the module's
behaviour was not changed to meet them.

- **U2**: the row read "sun disc `pi / omega` for diameters 0.527 to 0.545 deg within 4.55e4 to 4.65e4". The note's
  4.57e4 and 4.62e4 are the two routes' *means*; its own solid angles at the two ends are 6.645e-5 and 7.106e-5 sr, which
  are 4.73e4 and 4.42e4. Checked instead: the mean diameter 0.536 deg within 4.55e4 to 4.65e4, the two ends within
  4.40e4 to 4.75e4, and the two solid angles within 0.1 %.
- **C2**: the control read "an unspread splat of 9.7e6 x 0.003 x 2^e overflows `f16` for `e` of 1 and over". 9.7e6 x 0.003
  is 2.9e4, so at +1 stop it is 5.8e4 (under 65 520) and the overflow starts at +2. Checked: overflow from +2; at +1 the
  splat is within 4 % of the largest finite value (and the capped sun itself overflows from +1, as C1 says).

GPU tier (written here, not run in the cloud; the coordinator runs them): the tests of §4, each with a control
arm that fails on a conforming GPU whatever it does with subnormals (the arms assert a property of the readback
that the broken variant cannot have, not an exact subnormal value).

Calls recorded, not criteria: the sun's `1e5 lx` and the unit are the same number by default and are two fields so
that a later weather or atmosphere (S21-28, S21-38) can lower the sun without moving the unit; the twilight
illuminances and the Moon's phase law are the note's [N] values used for the pre-exposure only (a ±1.5-stop error
there is trimmed by the final EV and the automatic meter), and S21-31 replaces them with the atmosphere's own.

## 2. What was built

| Piece | Where |
|---|---|
| `Photometry` (the unit white in lux, the sun's lux), `from_lux`, `from_cd_m2`, `to_cd_m2`, `disc_radiance`, `disc_solid_angle` | `crates/cav-core/src/photometry.rs` |
| `SkyLight` (the sines of the two altitudes, the Moon's phase angle; `SkyLight::of(&SkyState)`), `PreExposure::of`, `apply`, `scale`, `reference_white`; `air_mass`, `direct_transmittance` | the same |
| `EXPOSURE_EV_RANGE` (-24 to +24), `validate_ev`, `validate_ev_in`, `ExposureError` (four named cases), `scale_for_ev` | the same |
| `cap_rgb` (6e4, hue kept), `disc_emission` (framebuffer value and uncapped flux), `disc_area_px`, `splat_footprint` | the same |
| `NightTone` (`Off`, `BlueShift`), `night_weight`, `night_tone`, `scene_luminance_cd_m2`, `exposed` (the twin of `expo_final`) | the same |
| `chain`: `f16_round` (IEEE binary16 by rounding, subnormals, overflow), `f16_from_bits`, the neutral curve, sRGB, `final_pass` | `crates/cav-core/src/photometry/chain.rs` |
| `exposure.wgsl` (`expo_pre`, `expo_cap`, `expo_night_weight`, `expo_night_tone`, `expo_final`; own names) and `ExposureUniform` (16 bytes) | `crates/cav-render/src/exposure.rs`, `exposure.wgsl`, `exposure/tests.rs` |
| the gpu tests | `crates/cav-render/tests/gpu_exposure.rs` |
| docs | `docs/ARCHITECTURE.md` (a row), `docs/extending/a-photometric-source.md` (new) and its row in the index, a pointer in `a-sky-body.md`; `plan/tasks.yaml` S21-18 and S21-21 (the range); `plan/IDEAS.md` |

**Where it meets the tasks that are waiting on PR 370.** Nothing in `world.rs`, `world_render.wgsl`, `renderer.rs`, a
scene spec, a look or a uniform of the world's was touched, so PR 370's, S21-02's and S21-06's merges have no hunk of this
task's to resolve (the only shared file edits are `lib.rs` of the two crates, `ARCHITECTURE.md`, the extending index,
`S21.md`, `plan/tasks.yaml` and `plan/IDEAS.md`, each a line or a row). The joins, for whoever merges them:

- **S21-02's `Daylight`** (sun, sky, ground, horizon colours in `WorldUniform::daylight`): where the six `vec4`s are filled,
  multiply the sun, sky and ground colours by `PreExposure::apply` (the horizon colour is the clear colour of the pane and
  is multiplied the same way); `daylight.wgsl` is unchanged. At `e_p = 0` (any sun of 30 degrees or more) the numbers are
  bit for bit what they were, so the golden pictures of a day do not move.
- **S21-06's `LookSpec`**: the pre-exposure belongs to a layer field of the beauty look (`exposure`, default off, so the
  data look is unchanged by construction and the badge lists it); `ResolvedLook` carries `Option<ExposureUniform>`; the data
  look resolves to `None` and the draw builds none. `Photometry` is plain `f64` data without serde (cav-core takes none); the
  spec that holds it (`SkySpec`, S21-41, or `PostSpec`, S21-21) mirrors its two fields with serde and `deny_unknown_fields`.
- **S21-17's final pass**: bind an `ExposureUniform` and call `expo_final` where `2^EV` is applied, before the tone curve;
  the cap (`expo_cap`) goes where an emitter's colour is written into the `rgba16float` target.
- **S21-20's splat rule and S21-30's sun disc**: take the bloom flux from `disc_emission(..).flux` (uncapped) and size the
  splat with `splat_footprint`. **A finding for them:** the sun's flux is 1.1e7 pixel-whites at 16 px across, so a splat
  stored in `rgba16float` at `sun_glare` 0.003 is 3.4e4 at EV 0 and **overflows from +2 stops of pre-exposure** (C2): the
  splat must be spread (as `splat_footprint` does) or kept in `f32`.

## 3. Results (CPU tier, run here)

`cargo test -p cav-core --lib photometry` (16 tests) and `cargo test -p cav-render` (`exposure::tests`, 3; and
`gpu_exposure`'s `the_exposure_test_shaders_validate_in_naga`, which parses and validates the test shaders in naga, so a slip in
a shader written without a GPU shows before the owner's PC). All pass. The figures:

| # | Result |
|---|---|
| U1 | unit 1e5 lx, sun 1.0 exactly; a unit of 2e5 halves every ratio exactly; lux read as cd/m² is out by pi (control fails as it must) |
| U2 | sun disc at 0.536 deg 4.57e4; 4.73e4 at 0.527 and 4.42e4 at 0.545 (the note's solid angles to 0.1 %); the control, a diameter 10 % larger, moves it 17.4 % (the note's 14.5 % was at its own diameter; the bound is 5 %); moonlit white 2.60e-6, moonless 1.00e-8, the span 18.55 stops |
| F1 | all 65 536 patterns survive; every midpoint of 31 743 adjacent pairs goes to even, one ulp above to the upper and below to the lower; the truncating control fails about half of them |
| F2 | the moonlit white's step is 2.29 %; the moonless sky stores 0; 5.4e4 stores within 0.05 %; 1.08e5 stores as infinity |
| E1 | the same bits twice and from a clock split differently; a metered exposure moves the sky by more than 8 codes when a lamp enters the frame (control), the sky-state exposure by 0 |
| E2 | 0 for every sun of 30 degrees or more; the reference white is 0.5 to 1e-9 between there and the floor; full Moon 17.548 stops, moonless 25.575; a quarter Moon is 0.091 of a full one; a constant exposure leaves the moonlit white 13.7 stops under the key |
| E3 | the largest step in a minute over 24 days (the 6th and 21st of every month) is **0.294 EV** against the bound 0.35 (the twilight slope times the Sun's fastest climb: 0.287); the hard switch jumps over 3 EV |
| E4 | non-decreasing over 2 000 altitudes; the control (sign dropped) decreases |
| E5 | the brightest quantity of each of four states times `2^e_p` is in [0.25, 1.1]; the moonlit white and the moonless sky are in [6.1e-5, 65 504] and store to 11 bits; at EV 0 they store with 2.3 % steps and as 0 |
| X1 | -24 to +24; the named errors; whole stops exact; the control (-8 to 8) refuses 18.6 |
| C1 | finite at every stage for e from 0 to 3 as pre-exposure and as EV, the sun's centre white; the uncapped sun stores infinity from +1 stop; an unspread splat of 0.003 of the flux overflows from +2 |
| C2 | the capped raster loses 47.4 % of a sun at +1 stop, 73.7 % at +2, 86.8 % at +3; the splat's footprint is 2, 2, 4 texels a side; the flux is the uncapped radiance times 201.6 px² to 1e-6 |
| G1 | green codes: noon 115 (grey) and 98 (sky colour); moonlit 99 and 83; moonless 100 and 83 (bar 64); the multiply-only control: **34 codes** at the moonlit level, **1** at the moonless |
| G2 | the same bytes twice, and with a lamp in the frame, in four states |
| N1 | off and a bright scene are the identity bit for bit; below 0.01 cd/m² luminance times the tint to 1e-6; the weight never increases; a grey goes blue; two pre-exposures give one scene luminance; both controls fail |
| W1 | the include validates alone and used; every constant equals Rust's; an edited cap and an edited tint are caught; a type error is refused |
| D1 | `IDENTITY.apply`, `scale_for_ev(0)` and `NightTone::Off` change no bit over eleven classes of `f32` |
| M1 | no scene, view, body or tower field; `slow_the_undo_history_is_bounded_by_bytes` is flaky on this box on `main` itself (below) |

## 4. GPU tests and pictures for the coordinator (the owner's PC; not run here)

No picture. Run `cargo xtask gpu`, which runs these four (`crates/cav-render/tests/gpu_exposure.rs`, criteria in its header,
written before any run, tolerances unchanged by any run):

1. `gpu_the_half_float_store_keeps_a_night_when_the_light_carries_the_exposure`: a 1 024 pixel ramp in `rgba16float`; the
   pre-exposed route is within 1.05e-3 of the `f32` arithmetic and keeps at least 64 codes at the moonlit and moonless
   levels; **control arm:** the multiply-only route keeps at most 40 codes (moonlit) and exactly 1 (moonless, all zero). The
   control asserts a bound that holds whether the card keeps subnormals (34 codes) or flushes them (fewer).
2. `gpu_the_cap_keeps_the_sun_finite_where_the_uncapped_sun_overflows`: at +1 stop the capped ramp is finite and at most 6e4;
   **control arm:** the uncapped last pixel (1.14e5) does not read back as a finite number within 1 % of 1.14e5 (infinity,
   NaN, or a clamp to 65 504 all pass the control, so it does not depend on the card's overflow rule); and with no
   pre-exposure the same uncapped sun is finite.
3. `gpu_the_wgsl_functions_are_the_rust_twin`: 4 096 cases of `expo_cap`, `expo_night_tone` and `expo_final` against
   `cap_rgb`, `night_tone` and `exposed` (1e-5 and 3e-4); **control arms** (each must break its bound on a case): a cap of
   65 000, a blue tint 1 % off, a mesopic ceiling of 4 cd/m².
4. `gpu_the_chain_is_finite_and_repeatable_from_ev_0_to_3_with_the_sun_in_frame`: the disc, then the final pass into
   `Rgba8UnormSrgb`, for 0 to +3 stops as pre-exposure and as EV: finite, the sun's centre white, a sky pixel within 2
   codes of the reference final pass, two runs the same bytes; **control arm:** uncapped from +1 stop is not a finite
   number near its value.

Also run the whole gpu tier as it stands (`gpu_render`, `gpu_world`, `gpu_light`, `gpu_look` if present): no shader, uniform
or pipeline of the world changed, so no byte should move; a change would be a surprise to explain.

## 5. Calls worth a second look

- **The key** is half a unit white (a sun at 30 degrees), so a full-Moon night opens 17.5 stops and a moonless one 25.6,
  and a day does not change at all. The note's 18.6 is the unit white's illuminance over the Moon's, not a key.
- **The sky's illuminance** is a bounded table and law: 400 lx at the horizon and 3.4 lx at -6 degrees [N], a straight line in
  log between and beyond, the Moon's phase law from Krisciunas and Schaefer [N, recalled], a 1 mlx night floor [N], the direct
  beam smoothed by `exp(-0.1 (m - 2))` (`direct_transmittance`, not a measurement). Good to about 1.5 stops against
  recalled figures; the final EV and the automatic meter trim the rest; S21-28 to -31 replace it.
- **The night tint** (0.878, 1.002, 1.343) and the 0.01 and 3 cd/m² thresholds are looks for the owner and S21-40 [G].
- **Two criteria were corrected** (§1b), both arithmetic slips of mine; the module was not changed to meet them.
- **The sun's cap** is 6e4, 5 % over the limb-darkened centre 5.7e4 of the note (which used the u = 1 law); S21-30 sets the
  cap after measuring the polynomial.
- **The final EV range** is -24 to +24 because the chain's night is mostly the pre-exposure's; a manual EV alone from a
  sunlit street to a moonlit one needs 18.6.
- **No dither** here (S21-40 owns the fixed pattern against banding); G1 counts codes without one.
- **S21-17 and S21-18 are not on main**, so the chain is modelled, not wired; the integration is described in §2.

## 6. Checks run (and what is not clean here, not caused by this task)

Passed: `cargo fmt --all --check`; `cargo clippy --workspace --exclude cav-app --all-targets -- -D warnings`;
`cargo nextest run -p cav-core -p cav-render -p cav-sim -E 'not test(gpu_) and not test(slow_)'` apart from the six below;
`cargo test -p cav --bins -- prof` (58 pass; its three `gpu_` tests need an adapter). No profiler span or counter was added
(pure arithmetic, no speed claim), so `docs/profile/spans.md`, `COUNTER_RULES` and the scanned-counter count in `prof_tests.rs`
are unchanged.

Not clean on this box, **each failing the same way on a clean `origin/main` (checked in a worktree)**:
`cargo xtask quick` stops at pyright (four numpy-typing errors in `python/tests/test_figures.py`) and at clippy for `cav-app`
(`winit` has no backend feature here); six tests: `polyhedral::linear::tests::the_linear_kernel_s_far_slope`,
`voxel::cut::tests::validation_c3b_s_far_cells_are_within_their_terms`, `validation_c3b_s_ledger_is_not_vacuous`,
`cav-sim dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused` and
`short_scenes::short_scenes_keep_their_bits` (the platform's sin and cos). `cav-memtest`'s
`slow_the_undo_history_is_bounded_by_bytes` is **flaky here on `main` as well**: in eight runs on a clean `origin/main` it passed
twice (live +16 MiB, 17 256 048 bytes) and failed six times by 85 KB (18 653 224 bytes against 18 567 690 allowed); on this
branch it gave exactly the same two figures. This task adds no field to a spec, so it cannot move either figure.
