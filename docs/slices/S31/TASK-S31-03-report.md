# TASK-S31-03: `R1` direct sound (distance, ISO 9613-1 air absorption, exact-trajectory Doppler, Woodworth-ITD + head-shadow shelf, `cpal` host, `cav audio render`)

Branch `task/TASK-S31-03`. Brief: `plan/tasks.yaml` TASK-S31-03; `docs/research/audio.md` §§2.1, 2.6, 2.8, 3.4,
6.1, 6.2 (`SA-1`, `SA-6`, `SA-8`), 9.1, 9.2; reference audits `docs/research/audio/audio_air.py`
(`audio_air.out.txt`), `docs/research/audio/audio_hrtf.py` (`audio_hrtf.out.txt`), and
`docs/research/audio/audio_signal.py` (`audio_signal.out.txt`).

## 1. Pass criteria (written and committed before any code edit)

`git log -- docs/slices/S31/TASK-S31-03-report.md` shows this section committed on `task/TASK-S31-03` before any
Rust source, manifest, or doc outside this file was touched. No criterion or tolerance below is moved after
running.

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| SA-1a | **ISO 9613-1:1993 atmospheric absorption `alpha(f, T, RH, p)`** | At `101.325 kPa` and `70 % RH`, octave-band centre attenuation `alpha` (`63, 125, 250, 500, 1 000, 2 000, 4 000, 8 000 Hz`) agrees with ISO 9613-2 Table 2 at `10 °C` (`[0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0] dB/km`) and `20 °C` (`[0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6] dB/km`) within **`<= max(3 % of table, 0.05 dB/km)`** (`audio_air.py` A1); across all `8` climates `{0, 10, 20, 35} °C × {30, 70} % RH` and all `8` audible octave bands (`64` points), portable `AirMedium` agrees with ISO 9613-1:1993 Eqs. (3)–(5) within **`<= max(3 %, 0.05 dB/km)`** (and `< 1e-9 dB/km` against IEEE `f64` reference equations); `c(20 °C) = 331.3 sqrt(1 + T / 273.15)` agrees with `343.21 m/s` within `0.02 m/s` | Omitting the nitrogen vibrational relaxation term moves `4 kHz` (`20 °C, 70 % RH`) by `~ -19.8 %` (`> 15 %`, fails `<= 3 %`); reading `70 % RH` as a `0.70` fraction moves `4 kHz` (`20 °C`) by `~ -69.4 %` (`> 50 %`, fails `<= 3 %`) |
| SA-1b | **Free-field `1 / r` distance law + air absorption over 10 distances `1 … 200 m`** | Across 10 distances `[1, 2, 4, 8, 16, 32, 64, 100, 150, 200] m` (`r_0 = 1.0 m`), both `DirectModel` and the steady-state RMS level rendered through `AudioRenderer` (`R1`) for octave-centre tones (`125 Hz … 8 000 Hz` across `(10 °C, 70 % RH)`, `(20 °C, 70 % RH)` and `(35 °C, 30 % RH)`) agree with `20 lg(r_0 / r) - alpha(f) r` within **`<= 0.05 dB`** at every distance, and clamp below `MIN_DISTANCE_M = 0.25 m` | An intensity `1 / r` amplitude law (`1 / sqrt(r)` pressure, `3.0103 dB` per doubling) misses at `>= 2 m` by `> 3.0 dB` (`> 23 dB` at `200 m`); omitting air absorption (`alpha = 0`) at `4 kHz, 200 m` misses by `> 4.5 dB`; uncalibrated 1-pole `OnePoleBands` at `1 kHz` / `4 kHz`, `200 m` misses `<= 0.05 dB` (`> 0.20 dB`) |
| SA-8 (R1) | **Exact-trajectory retarded-time Doppler through `R1`** | A `1 000 Hz` and a `6 000 Hz` point source moving along `x(t) = v t` (`v = 20 m/s`, closest approach `b = 2 m` at `t = 0`, `c = 343.2 m/s`, `48 000 Hz`) rendered end-to-end through `R1` `1 024`-sample `ControlTick` snapshots (solving `t_e + r(t_e) / c = t`) and `AudioRenderer` achieve **`<= -60.0 dB`** MSE re exact `sin(2 pi f t_e) / r(t_e)` at `1 kHz` and **`<= -40.0 dB`** at `6 kHz` over `t in (-0.5, 0.5) s` for both `Cubic` and `Sinc16`; instantaneous observed frequency at `t = -0.9 s` agrees with `f c / (c + v_r)` (`1 061.52 Hz`) within **`<= 0.20 Hz`** | `DelayKind::Nearest` fails `<= -60.0 dB` at `1 kHz` (`~ -28.5 dB`) and `<= -40.0 dB` at `6 kHz` (`~ -13.0 dB`); `DelayKind::Linear` fails `<= -40.0 dB` at `6 kHz` (`~ -25.2 dB`); tick-chord (`21.33 ms`) linear delay interpolation without sub-tick trajectory curvature fails `<= -40.0 dB` at `6 kHz` (`> -15 dB`); stationary delay gives `1 000.00 Hz` (`> 60 Hz` off) |
| SA-6 (R1) | **Click-free `R1` gain & panning transitions** | Through `R1` (`AudioRenderer` with Woodworth-ITD + head-shadow shelf), a `-20 dB` distance/gain transition with `>= 30 ms` ramps and a `360°/s` continuous azimuth orbit around a `1 000 Hz` source keep out-of-band spectral splatter (`\|f - f_0\| > 100 Hz` re carrier, `100 ms` Hann window) **`<= -60.0 dB`** | A `0 ms` gain step leaks `~ -16.8 dB` (`> -60 dB`); a `20 ms` ramp leaks `~ -53.8 dB` (`> -60 dB`); stepping fractional ear delay once per `1 024`-sample tick without interpolation leaks `> -35 dB` (`> -60 dB`) |
| R1-KEMAR | **Woodworth-ITD panning + head-shadow shelf vs KEMAR compact table** | Woodworth ITD `(a / c)(theta + sin theta)` (`a = 0.1024 m`, `theta = arcsin(\|u\|)`) matches the horizontal KEMAR ITD table (`0°, 30°, 60°, 90°, 120°, 150°, 180°`, `audio_hrtf.out.txt` E1) within **`<= 40.0 µs` RMS**, and upsampled cross-correlation ITD measured from rendered binaural white noise at `30°, 60°, 90°` agrees with the model's Woodworth ITD within **`<= 1/16` sample (`<= 1.5 µs` at `48 kHz`)**; the head-shadow shelf gives exact `0.00 dB` ILD at `0°` and `180°`, `-> 0 dB` at DC (`< 0.5 dB` at `31.5 Hz`), and matches the 25-point horizontal KEMAR ILD table (`{0°, 30°, 60°, 90°, 120°} × {500, 1 000, 2 000, 4 000, 8 000 Hz}`, `audio_hrtf.out.txt` E2) within **`<= 3.0 dB` RMS** overall and **`<= 2.5 dB` RMS** at `90°` | Equal-power panning (`SpatialMode::EqualPower`): ITD is `0 µs` (`293 … 703 µs` error, fails `<= 40 µs`) and frequency-flat ILD fails the 25-point KEMAR ILD table (`> 6.0 dB` RMS); swapped ears invert ITD (`< -250 µs`) and ILD (`< -3 dB`); Woodworth ITD without head-shadow shelf (`0 dB` ILD) misses KEMAR ILD by `> 10.0 dB` RMS |
| R1-CLI & HOST | **`cav audio render` CLI & `cav-app` `cpal` host** | `cav audio render <scene> --out <file.wav>` requires zero GPU, writes a valid `48 000 Hz` 24-bit stereo RIFF/WAVE, produces **`0` differing bytes** across two runs and across `--threads 1` vs `--threads 4`, changes output bytes when `--humidity`, `--temperature` or `--exec` camera view changes, and refuses unknown scenes, missing/non-`.wav` `--out`, or out-of-range `--duration` / `--temperature` / `--humidity` without creating `--out`; `cav-app` confines `cpal` to `audio/native.rs` (`only_the_seams_name_the_target` and `wasm32` clippy clean), `cav` links `cav-audio` without linking `cpal` or window crates, `Shell::run("audio")` stays out of the engine journal, and absent audio hardware degrades gracefully without panic | Different `--humidity` (`10` vs `70`) or camera orientation (`view east` vs `view north`) alters rendered WAV bytes; invalid CLI flags return non-zero exit status and leave no file; non-finite/`> 1.0` samples handed to the `cpal` buffer formatter clamp cleanly whereas raw unchecked conversion would emit `NaN` or wrap |
| C-ARITH & SA-7 | **Portable bit-exact arithmetic, domain refusals & `SA-7` on `R1`** | Non-test source scan of `crates/cav-audio/src/*.rs` and `crates/cav-core/src/acoustics.rs` finds **`0`** `.mul_add(` or platform `libm` calls (`portable_asin` uses only `+ - * / sqrt`, `AirMedium` uses only `+ - * / sqrt` and `cav_core::portable::{ln, exp}`); `verify_byte_identity` on a moving multi-source `R1` scene (Doppler + ISO 9613-1 + Woodworth ITD + head-shadow shelf) yields **`0` differing `f64` and WAV bytes** across callback sizes `1 ..= 1 500` and `1, 2, 6` threads; out-of-domain `AirMedium` values (`NaN`, `±inf`, `T notin [-80, 100] °C`, `RH notin [0, 100] %`, `p notin [1, 1 000] kPa`) return `Err(AudioError::…)` | Synthetic `.asin(`, `.atan2(`, `.exp(`, `.ln(`, `.powf(` snippets are caught by the scanner; invalid `AirMedium` arguments return `Err` |

### 1b. Three measurement discoveries from the first CPU runs (no tolerance loosened)

1. **Minimum-phase ITD coupling of `HeadShadowShelf` (`+45.6 … +80.7 µs`).** `HeadShadowShelf` is a
   causal 3-band first-order crossover (`OnePoleBands<3>` at `200 Hz` and `2 800 Hz`). Because the
   far ear attenuates frequencies above `200 Hz` and `2 800 Hz` while the near ear boosts them,
   Bode's gain-phase relation introduces a causal minimum-phase interaural lag (`+45.6 µs` at `30°`,
   `+71.6 µs` at `60°`, `+80.7 µs` at `90°`) in the `<= 1.5 kHz` duplex ITD band. Applying full
   Woodworth delay `(a / c)(theta + sin theta)` on top of the causal shelf therefore double-counted
   low-frequency head delay (`351.6 µs` vs `305.4 µs` at `30°`). Adding
   `head_shadow_itd_bias_seconds` (24-point raised-cosine ITD-band quadrature + 3 Newton steps on the
   exact rational shelf transfer function, `+ - * /` and `cav_core::trig` only, exact `0.0` at
   `u = 0`) decomposes total binaural delay into minimum-phase shelf delay plus pure excess delay,
   bringing rendered white-noise cross-correlation ITD within **`< 0.7 µs`** (`< 1/30` sample, well
   within `1/16` sample = `1.30 µs`) of Woodworth across `30°, 60°, 90°`.
2. **Fractional-delay passband droop at `8 kHz` (`Cubic` `-0.185 dB` vs `Sinc16` `< 0.001 dB`).**
   4-tap cubic Lagrange interpolation has worst-case passband droop `20 lg(9 sqrt(3) / 16) =
   -0.226 dB` at `8 kHz` (`f_s = 48 kHz`), which showed up at `1 m` as `-0.1845 dB`. Setting
   `DirectConfig::default()`'s `delay_kind` to `DelayKind::Sinc16` (matching `docs/research/audio.md`
   §9.2: `R1` direct sound uses 16-tap Kaiser sinc while `R2` reflections use 4-tap cubic) removed
   passband droop completely.
3. **Half-octave `4 kHz -> 8 kHz` air-absorption slope at `200 m` (`23.9 dB` drop).** At `200 m` in
   cool or dry air (`10 °C, 70 % RH` or `20 °C, 30 % RH`), ISO 9613-1 attenuation drops by `17.1 …
   23.9 dB` between `4 kHz` and `8 kHz` (`0.5` octaves above the `5 656.9 Hz` crossover). A 2-biquad
   (4th-order) Butterworth shelf has a physical ceiling of `15.4 dB` in half an octave (`u_6 -> 0`).
   Using 4 cascaded identical biquad sections per crossover (`30.8 dB` half-octave range, calibrated
   in 16 Gauss-Seidel passes via `+ - * / sqrt` with `0`-ulp flat unity pass-through) reduced the
   worst rendered `SA-1b` error across all 180 `(3 climates × 6 bands × 10 distances 1..200 m)` runs
   to **`0.0040 dB`** (against the `<= 0.05 dB` gate).

## 2. What was built

| Piece | Where |
|---|---|
| `AirMedium` (portable bit-exact ISO 9613-1:1993 Eqs. 3–5, `sound_speed_from_temperature_c`, domain refusals on `T`, `RH`, `p`, `free_field_level_db`, `band_air_absorption_gains`, and `SA-1` control-arm helpers) | `crates/cav-audio/src/air.rs` |
| `portable_asin` (`< 4.5e-16 rad` via `+ - * / sqrt`), `listener_basis`, `listener_pose_from_camera_basis`, `woodworth_itd_seconds` (`WOODWORTH_HEAD_RADIUS_M = 0.1024 m`), `HeadShadowShelf`, `head_shadow_ear_gains`, `head_shadow_ild_db`, `head_shadow_itd_bias_seconds`, `SpatialMode`, KEMAR reference tables | `crates/cav-audio/src/panning.rs` |
| `BandFilterKind` (`OnePole`, `OctaveShelf`) and 8-band calibrated Butterworth high-shelf cascade `OctaveShelfBank` (`0`-ulp unity pass-through, `< 1e-5 dB` band-centre calibration across `63 Hz … 8 kHz`) | `crates/cav-audio/src/bands.rs` |
| `RetardedSolution`, `solve_retarded_time` (safeguarded Newton on `t_e + \|p_s(t_e) - p_l(t)\| / c = t`), `solve_retarded_time_from_poses`, `DistanceGainLaw`, `DirectConfig`, `DirectModel` (9 sub-tick `128`-sample Hermite delay and `1 / r` gain knots per `1 024`-sample `ControlTick`) | `crates/cav-audio/src/direct.rs` |
| `BinauralParams`, dual-ear fractional delay lines + stereo `HeadShadowShelf` + negative-time source pre-rolling + bounded `MAX_LATE_TICK_EVENTS = 256` / `late_tick_count` and expired `TickSnapshot` pruning in `AudioRenderer` | `crates/cav-audio/src/render.rs`, `crates/cav-audio/src/lib.rs` |
| `SA-1`, `SA-8 (R1)`, `R1-KEMAR`, and `SA-6` / `SA-7 (R1)` unit & control-arm tests (`+4` tests in `cav-audio`) | `crates/cav-audio/src/tests.rs` |
| Target-neutral scene -> `R1` bridge and lock-free `LiveAudioFeed` / `AudioCallbackWorker` (`AudioHostState`, `AudioControlMessage`, UI-thread `Box<AudioRenderer>` build & reclaim ring, pose-only `sync_frame` continuation, `listener_pose_of_view`, `scene_sources_and_poses`, `build_scene_tick_snapshot`, `write_frames_{f32,f64,i16,u16}` + unit test), `cpal` native output host (`audio/native.rs`), `wasm32` stub (`audio/web.rs`), and `Shell`'s `audio` console command (`+1` test in `cav-app`) | `crates/cav-app/src/audio_scene.rs`, `crates/cav-app/src/audio/native.rs`, `crates/cav-app/src/audio/web.rs`, `crates/cav-app/src/lib.rs`, `crates/cav-app/src/shell.rs`, `crates/cav-app/tests/shell.rs` |
| Headless `cav audio render <scene> --out <file.wav>` CLI subcommand (`24`-bit `48 kHz` stereo WAV, zero GPU, zero `cpal` link) and CLI determinism + physics + refusal test (`+1` test in `cav`) | `crates/cav/src/audio_cli.rs`, `crates/cav/src/main.rs`, `crates/cav/tests/cli.rs` |
| Workspace dependency rules (`cav-audio` in `cav-app` and `cav`; `cpal` forbidden in `cav` and `cav-audio`) and architecture/recipe docs | `Cargo.toml`, `crates/cav-app/Cargo.toml`, `crates/cav/Cargo.toml`, `xtask/src/workspace.rs`, `docs/slices/S2.md`, `docs/ARCHITECTURE.md`, `docs/extending/an-audio-stage.md`, `docs/slices/S31.md` |

## 3. Results (CPU, `cargo test -p cav-audio -- --nocapture` + `cav-app` + `cav` + `xtask`)

| # | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| SA-1a | ISO 9613-2 Table 2 (`10 °C` & `20 °C`, `70 % RH`) all 16 points within table rounding (`20 °C, 70 % RH`: `1 kHz = 4.978`, `4 kHz = 23.086`, `8 kHz = 77.633 dB/km`); portable vs IEEE `f64` ISO Eqs. (3)–(5) across all 64 `(8 climates × 8 bands)` points: **`5.68e-14 dB/km`**; `c(20 °C) = 343.2146 m/s`, `c(0 °C) = 331.3000 m/s` | `<= max(3 %, 0.05 dB/km)`; `c` within `0.02 m/s` | Omitting nitrogen at `4 kHz` (`20 °C, 70 %`): **`-19.8 %`** (fails `<= 3 %`); `RH` passed as `0.70` fraction: **`-69.4 %`** (fails `<= 3 %`) |
| SA-1b | Rendered `R1` steady-state RMS across 180 `(3 climates × 6 bands 125..8 000 Hz × 10 distances 1..200 m)` runs: worst error **`0.0040 dB`**; near-field clamp exact below `0.25 m` | `<= 0.05 dB` | Intensity `1 / r` amplitude law (`3.01 dB/doubling`): **`+3.01 dB`** at `2 m`, **`+23.01 dB`** at `200 m` (fails); omitting air absorption at `4 kHz, 200 m`: **`+4.62 dB`** (fails); uncalibrated 1-pole `OnePoleBands`: **`0.144 dB`** (`1 kHz`) / **`0.888 dB`** (`4 kHz`, fails `<= 0.05 dB`) |
| SA-8 (R1) | End-to-end `R1` (`20 m/s` pass, `b = 2 m`): `1 kHz` `Cubic` **`-106.2 dB`**, `Sinc16` **`-74.4 dB`**; `6 kHz` `Cubic` **`-44.4 dB`**, `Sinc16` **`-71.4 dB`**; Doppler frequency at `t = -0.9 s`: **`1 061.65 Hz`** vs `1 061.52 Hz` (**`+0.13 Hz`**) | `<= -60.0 dB` at `1 kHz`, `<= -40.0 dB` at `6 kHz`, `<= 0.20 Hz` | `Nearest`: **`-28.5 dB`** (`1 kHz`) / **`-13.0 dB`** (`6 kHz`, fails); `Linear` at `6 kHz`: **`-25.2 dB`** (fails); tick-chord (`21.33 ms`) linear delay without sub-tick curvature at `6 kHz`: **`+3.2 dB`** (fails); stationary delay: **`1 000.00 Hz`** (`61.5 Hz` off) |
| SA-6 (R1) | Lateral (`az = 60°`, `r = 3 m`) `-20 dB` gain transition through `R1` (`WoodworthHeadShadow` + `OctaveShelf`): **`-61.97 dB`** (`30 ms`) and **`-68.99 dB`** (`50 ms`, worst ear); `360°/s` continuous azimuth orbit around `1 kHz` source through `R1`: **`-71.20 dB`** splatter | `<= -60.0 dB` | `R1` `0 ms` gain step: **`-16.41 dB`** (`> -20 dB`, fails, and refused in production); `R1` `20 ms` ramp: **`-53.84 dB`** (fails `<= -60 dB`, and refused in production); tick-stepped uninterpolated fractional ear delay: **`-33.05 dB`** (fails) |
| R1-KEMAR | `portable_asin` max error: **`4.44e-16 rad`**; Woodworth ITD (`a = 0.1024 m`) vs KEMAR horizontal ITD (`0°..180°`): **`35.8 µs` RMS**, rendered white-noise cross-correlation ITD at `30°, 60°, 90°` within **`<= 1/16` sample (`<= 1.30 µs`)**; `HeadShadowShelf` vs 25-point KEMAR ILD table: **`2.75 dB` RMS** overall, **`1.58 dB` RMS** at `90°`, `0.00 dB` at `0°/180°`, `< 0.5 dB` at `31.5 Hz` | `<= 40.0 µs` RMS, `<= 1/16` sample, `<= 3.0 dB` 25-pt RMS, `<= 2.5 dB` `90°` RMS | `EqualPower`: `0 µs` ITD (`293 … 703 µs` error) and **`15.02 dB`** 25-pt ILD RMS (fails); swapped ears: ITD `< -290 µs` (sign inverted); `WoodworthNoShelf` (`0 dB` ILD): **`10.21 dB`** 25-pt ILD RMS (fails) |
| R1-CLI & HOST | `cav audio render pass --out … --duration 0.25`: valid `72 044`-byte 24-bit `48 kHz` stereo WAV (`20.0 °C / 70 % RH` default), **`0` differing bytes** across two process runs and `--threads 1` vs `--threads 4`; `Shell::run("audio")` starts in `R0` off, transitions cleanly without touching the engine journal, pose-only edits keep the active `AudioRenderer` phase-continuous without rebuilding, UI-built `Box<AudioRenderer>` allocations are reclaimed on the UI thread, and `cpal` is confined to `cav-app`'s `audio/native.rs` seam | `0` differing bytes; `0` journal entries; `wasm32` & `xtask` clean | `--humidity 15` vs default `70` and `--exec "view north"` alter WAV bytes; `10` malformed CLI invocations return non-zero and create no file; raw unchecked buffer cast leaks `NaN` / `> 1.0` |
| C-ARITH & SA-7 | `10` non-test `.rs` modules in `cav-audio` + `cav_core::acoustics`: **`0`** `.mul_add(` or platform `libm` calls; moving multi-source `R1` `verify_byte_identity` (`10` runs across `1..=1 500` callback sizes and `1, 2, 6` threads): **`0` differing `f64` bytes** (`0xbc571d013ecfe59b`) and **`0` differing WAV bytes**; all out-of-domain `AirMedium` inputs return `Err` | `0` forbidden ops; `0` differing bytes | Synthetic `.mul_add` / `libm` snippets caught by scanner; out-of-domain `T`, `RH`, `p` refused |

## 4. Where the plan, the note and the build disagree

- **`cav-audio` stays independent of `cav-sim`.** `docs/research/audio.md` §9.1 allows `cav-audio` to
  depend on `cav-core` and `cav-sim`, whereas `crates/cav-audio` continues to depend on `cav-core`
  alone (`("cav-audio", &["cav-core"])` in `xtask/src/workspace.rs`); `cav-app` (`audio_scene.rs`) and
  `cav` (`audio_cli.rs`) translate `SceneSpec`, `Poses` and `ViewSpec` into plain `SoundSource`s and
  `TickSnapshot`s, keeping `cav-audio` free of `serde` and scene-graph rebuilds.
- **Headless CLI binary (`cav`) does not link `cpal`.** Live hardware output via `cpal` lives solely
  in `cav-app`'s native seam (`crates/cav-app/src/audio/native.rs`), while `xtask/src/workspace.rs`
  `MUST_NOT_LINK` holds both `cav` and `cav-audio` free of `cpal`.
- **Sub-tick Hermite trajectory knots inside `TickSnapshot`.** Evaluating delay only once per
  `1 024`-sample (`21.33 ms`) control tick and interpolating linearly across the tick leaves a
  `1.14 cm` sagitta at `20 m/s, b = 2 m` (`+3.2 dB` error at `6 kHz`, failing `SA-8`'s `-40 dB` gate).
  `BinauralParams` therefore carries the 9 internal `128`-sample block-boundary `(value,
  derivative)` Hermite knots per tick — still pure plain data computed once per `ControlTick` on the
  control plane, achieving `-71.4 dB` (`Sinc16`) and `-44.4 dB` (`Cubic`) at `6 kHz`.

## 5. Calls worth a second look

1. `head_shadow_itd_bias_seconds` (`crates/cav-audio/src/panning.rs`): pre-compensates the pure excess
   delay for the causal minimum-phase IIR shelf's `<= 1.5 kHz` phase delay so the composite binaural
   waveform matches Woodworth ITD without adding linear-phase FIR latency at `u = 0`.
2. `OctaveShelfBank` (`crates/cav-audio/src/bands.rs`): 7 crossovers × 4 identical DF2T biquads
   calibrated via 16 Gauss-Seidel passes (`+ - * / sqrt` only), giving `0`-ulp flat unity pass-through
   when all 8 bands share one gain and `0.0040 dB` max rendered `SA-1` error out to `200 m`.
3. `LiveAudioFeed` & `AudioCallbackWorker` (`crates/cav-app/src/audio_scene.rs`, `audio/native.rs`):
   `AudioHost` opens `cpal` only when `audio on` (`audio r1`) is issued (default `R0` off opens no
   device), builds and reclaims `Box<AudioRenderer>` instances on the UI thread (rebuilding only
   when `SoundSource`s change so pose-only body drags never reset phase or delay lines), caps
   `late_ticks` at pre-reserved `MAX_LATE_TICK_EVENTS = 256` alongside uncapped `late_tick_count`,
   prunes expired `TickSnapshot`s after UI hitches, and degrades to `AudioHostState::Unavailable` on
   headless hosts with no sound card.

## 6. For the coordinator

- **Quick-tier floor bump (`xtask/floors.txt`):** **`+6` new quick tests** (`+4` in `cav-audio`, `+1`
  in `cav-app`, `+1` in `cav` `--test cli`; `0` `slow_` tests, `0` `gpu_` tests). Leave `xtask/floors.txt`
  to be bumped by `+6` on `main` at merge.
- No GPU test or screenshot applies (100 % pure CPU / headless audio).
- No profiler span/counter or `SceneSpec` field was added, so `cav-prof` rules and `cav-memtest`
  undo-history byte budgets are untouched.
- Commands run via `cargo-s25.ps1` and results:
  - `cargo fmt --check`: clean.
  - `cargo clippy -p cav-core -p cav-audio -p cav-app -p cav -p xtask --tests -- -D warnings`: clean (`0` warnings).
  - `cargo clippy --target wasm32-unknown-unknown -p cav-app --no-default-features --lib --bins -- -D warnings`: clean (`0` warnings).
  - `cargo test -p cav-audio -- --nocapture`: `13 passed, 0 failed`.
  - `cargo test -p cav-app --lib audio_scene` + `the_data_files_are_valid` + `--test shell the_console_shows_answers_and_keeps_window_commands_out_of_the_engine`: `3 passed, 0 failed`.
  - `cargo test -p cav --test cli cli_audio_render`: `1 passed, 0 failed`.
  - `cargo test -p xtask`: `72 passed, 0 failed` (including `the_crates_depend_as_the_plan_says`,
    `every_library_crate_warns_of_missing_docs`, `only_cav_prof_alloc_permits_unsafe_code`,
    `only_the_seams_name_the_target`, `slow_nothing_that_runs_without_a_window_links_one` and
    `the_recipes_name_things_that_exist`).
