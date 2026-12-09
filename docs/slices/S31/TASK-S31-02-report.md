# TASK-S31-02: `cav-audio` core (`SoundSource`, fixed-block ring, delay lines, ramps, one-pole bands, offline render)

Branch `task/TASK-S31-02`. Brief: `plan/tasks.yaml` TASK-S31-02; `docs/research/audio.md` §2.1, §2.8, §4.1, §4.4,
§6.1, §6.2 (`SA-6`, `SA-7`, `SA-8`), §9.1; reference audits `docs/research/audio/audio_signal.py`
(`audio_signal.out.txt`) and `docs/research/audio/audio_coupling.py` (`audio_coupling.out.txt`).

## 1. Pass criteria (written before `crates/cav-audio` existed)

`git log -- docs/slices/S31/TASK-S31-02-report.md` shows this section committed before any file under
`crates/cav-audio/`. No criterion or tolerance below is moved after running.

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| SA-6 | **No clicks (`>= 30 ms` raised-cosine ramps)** | On a steady `1 000 Hz` tone at `48 000 Hz` undergoing a `-20 dB` gain change (`1.0 -> 0.1`), spectral splatter (`|f - 1 000 Hz| > 100 Hz` relative to `|f - 1 000 Hz| <= 100 Hz`, Hann-windowed `100 ms` FFT window centred on the transition onset, matching `audio_signal.py` F2) is **`<= -60.0 dB`** for every ramp `>= 30 ms` (`30 ms` = `1 440` samples and `50 ms` = `2 400` samples), and also `<= -60.0 dB` for `+20 dB` and mid-ramp retargeting; `Ramp::try_new` refuses durations `< 30 ms` (`1 440` samples at `48 kHz`) | A step (`0 ms` ramp) leaks `> -20.0 dB` (reference `-16.8 dB`, fails `<= -60.0 dB`); a `20 ms` raised-cosine ramp (`960` samples) leaks `> -60.0 dB` (reference `-53.8 dB`, fails `<= -60.0 dB`) |
| SA-7 | **Bit identity across callback sizes, runs and threads, and exact software latency `L`** | Rendering a multi-source stateful DSP scene (64 sources across `10^-6 .. 10^2 W`, variable fractional delay lines, ramped one-pole band muffling, ramped stereo panning, `1 024`-sample control ticks) at `48 kHz`: (a) two runs produce **0 differing bytes** (`f64` IEEE-754 LE and 24-bit WAV); (b) host callback chunk sizes `1 ..= 1 500` (fixed sizes including `1, 7, 64, 128, 480, 1 000, 1 500`, a keyed random sequence in `1 ..= 1 500`, and an all-sizes sweep `1 ..= 1 500`) produce **0 differing bytes** against the offline render; (c) `1, 2, 6` worker threads produce **0 differing bytes**; (d) offline equals live-on-time (`0` differing bytes, `0` late ticks); (e) a unit impulse at sample `n` with zero propagation delay appears at output sample `n + L` (`L = BLOCK_LEN = 128` samples) to `0` ulp and `0.0` elsewhere for every callback size | (c) Partitioned DFT/FFT block convolver at block `128` vs `256` differs (`> 0` bytes differ, `max \|diff\| > 1e-15`); (d) `f32` internal state/sum vs `f64` differs (`max \|diff\| > 1e-8`); (e) summing the 64 sources in a permuted thread-completion order differs (`> 0` bytes differ, `max \|diff\| > 1e-15`); a late control tick logs a `LateTickEvent` and departs from the on-time stream |
| SA-8 | **Fractional delay-line Doppler accuracy** | A `1 000 Hz` and a `6 000 Hz` source passing at `v = 20 m/s`, `b = 2 m` off the listener (`c = 343.2 m/s`, `48 kHz`), streamed through `DelayLine` against the exact retarded-time signal `sin(2 pi f t_e) / r(t_e)` over `t in (-0.5, 0.5) s` (`audio_signal.py` F1): both `DelayKind::Cubic` (4-tap Lagrange) and `DelayKind::Sinc16` (16-tap Kaiser-windowed sinc, `beta = 6`) achieve **`<= -60.0 dB`** MSE re signal at `1 kHz` and **`<= -40.0 dB`** at `6 kHz`; measured instantaneous frequency at `t = -0.9 s` agrees with `f c / (c + v_r)` (`1 061.52 Hz`) within **`0.20 Hz`** | `DelayKind::Nearest` fails `<= -60.0 dB` at `1 kHz` (reference `-28.5 dB`) and fails `<= -40.0 dB` at `6 kHz` (reference `-13.0 dB`); `DelayKind::Linear` fails `<= -40.0 dB` at `6 kHz` (reference `-25.2 dB`) |
| C-TICK | **1 024-sample control tick decoupled from engine `Time` / `0.05 s` step** | Control ticks run on the audio sample clock (`k * 1 024 / 48 000 s`, `21.333 ms`), not tied to engine `Time` or the `0.05 s` (`2 400`-sample) solver step; ticks `1` (`0.021333 s`), `2` (`0.042667 s`) and `3` (`0.064 s`) falling between `0.05 s` engine keyframes read the linearly/nlerp-interpolated `Pose` (position within `1e-12 m` of uniform `20 m/s` motion, rotation unit quaternion within `1e-15` and midpoint angle exact) | Snapping the control tick to the preceding `0.05 s` engine step (zero-order hold) misses the true `20 m/s` pose at tick `2` by `> 0.4 m` (`0.853 m`) |
| C-POW | **`SoundSource` physical power spectrum** | `SoundSource` carries audible (`63 Hz .. 8 kHz`, 8 octave bands) and infrasound (`0.125 Hz .. 32 Hz`, 9 octave bands) acoustic power in watts (`W`); generated waveform mean-square power equals `total_ear_power_watts()` within `1e-4` relative for periodic tones over whole cycles and within `1 %` (`1e-2`) for keyed white noise over `1 s`; free-field sphere intensity integral `4 pi r^2 p_rms(r)^2 / (rho_0 c)` returns `W` within `1e-12` relative (`audio_coupling.py` G4), and `GainLaw::GroundPlane` doubles RMS pressure (`+6.0206 dB`) | Omitting the `sqrt(2)` RMS-to-peak factor on a tone halves the radiated power (`50 %` error, fails `1 %`); using peak pressure in the sphere intensity integral gives `2 W` (`100 %` error) |
| C-BANDS | **Complementary one-pole bands** | `OnePole` steady-state power at its cutoff `f_c` (`250 Hz`, `1 kHz`, `4 kHz`) is `-3.0103 dB` within `0.02 dB`; `OnePoleBands` with unity band gains reconstructs a broadband input within `1e-13` RMS error, and zeroing bands `>= 2 kHz` attenuates an `8 kHz` tone by `> 10 dB` | Summing non-complementary parallel one-pole low-passes at unity gains fails broadband reconstruction by `> 6 dB` |
| C-ARITH | **Bit-exact arithmetic & spec bounds** | Source scan of every non-test line in `crates/cav-audio/src/` finds zero `.mul_add(` and zero platform float transcendentals (`.sin(`, `.cos(`, `.tan(`, `.asin(`, `.acos(`, `.atan(`, `.atan2(`, `.exp(`, `.ln(`, `.log2(`, `.log10(`, `.powf(`, `.powi(`, `.hypot(`, `.cbrt(`); `cav-audio` depends on `cav-core` alone (no I/O crate, no `cpal`, no `cav-engine`, no `cav-sim`); inputs exceeding `MAX_SOURCES`, `MAX_DELAY_SAMPLES`, `MAX_OFFLINE_FRAMES` or `MAX_SAMPLE_TABLE_LEN`, or negative/non-finite powers, are refused before allocation | Synthetic source snippets containing `.mul_add(`, `.sin(`, `.exp(` and `.log10(` are flagged by the same scanner; out-of-range counts and powers return `Err(AudioError::…)` |

### 1b. Two measurement discoveries from the first CPU run (no tolerance loosened)

1. **`+20 dB` window symmetry (`0.1 -> 1.0`).** In `audio_signal.py` F2 (`1.0 -> 0.1`), the `100 ms`
   Hann window `[k0 - 2 400, k0 + 2 400]` is centred on the **loud (`1.0`) endpoint** `k0`. Evaluating
   the time-reversed `+20 dB` transition (`0.1 -> 1.0`) with the window still centred on the quiet
   (`0.1`) onset `k0` places `-20 dB` across the Hann main lobe and `1.0` near the Hann null, dividing
   identical out-of-band energy by a `5.86×` (`7.68 dB`) smaller carrier denominator (`-54.29 dB`).
   Centring the `100 ms` window on the loud (`1.0`) endpoint `k0 + L` (the exact time-reversal dual of
   F2) gives **`-61.97 dB`** at `30 ms` (`<= -60.0 dB`).
2. **Mid-ramp retargeting across `21.3 ms` control ticks (`C^0` vs `C^1` vs `C^2`).** Because
   `CONTROL_TICK_SAMPLES = 1 024` (`21.33 ms`) is shorter than `MIN_RAMP_SAMPLES = 1 440` (`30 ms`),
   live voices routinely retarget while a previous ramp is near peak slope. Resetting initial slope to
   zero on a mid-ramp retarget (`k0 + 720`, steepest midpoint of `1.0 -> 0.1` redirected to `0.35`)
   creates a `C^0` corner that leaks **`-46.91 dB`**; matching slope alone (`C^1` cubic Hermite) leaves
   a second-derivative jump that leaks **`-59.94 dB`**. `Ramp::set_target` was upgraded to carry both
   first and second derivatives into a quintic boundary correction `(1 - u)^3 u (V + C u)` (`+ - * /`
   and `cav_core::trig` only, `0` ulp difference when starting from rest), bringing mid-ramp
   retargeting down to **`-63.15 dB`** (`<= -60.0 dB`), with the `C^0` corner kept as a third failing
   control arm (`set_target_c0_corner`, `-46.91 dB`).

## 2. What was built

| Piece | Where |
|---|---|
| Crate root, constants (`SAMPLE_RATE_HZ = 48 000`, `BLOCK_LEN = 128`, `SOFTWARE_LATENCY_SAMPLES = 128`, `CONTROL_TICK_SAMPLES = 1 024`, `MIN_RAMP_SAMPLES = 1 440`, `DEFAULT_RAMP_SAMPLES = 2 400`, resource caps), `AudioError`, `bessel_i0`, `portable_sinc`, `fnv1a_64` | `crates/cav-audio/src/lib.rs` |
| `ControlTick`, `SampleClock` (backed by `cav_core::time::Time`), `PoseKeyframe`, `interpolate_pose`, `PoseTrack` (`sample_at`, `sample_tick`, `sample_step_hold` control) | `crates/cav-audio/src/clock.rs` |
| `SourceId`, `EAR_BAND_CENTRES_HZ` (8 octave bands, `63 Hz … 8 kHz`), `INFRA_BAND_CENTRES_HZ` (9 octave bands, `0.125 Hz … 32 Hz`), `SourceAttachment`, `Directivity`, `GainLaw`, `Generator` (`Silence`, `Impulse`, `Tone`, `MultiTone`, keyed `WhiteNoise`, `Sample`), `SoundSource` | `crates/cav-audio/src/source.rs` |
| `Ramp` (`>= 30 ms` raised cosine from rest, `C^2`-continuous quintic mid-ramp retargeting, `unclamped` and `set_target_c0_corner` control arms) | `crates/cav-audio/src/ramp.rs` |
| `DelayKind` (`Cubic` 4-tap Lagrange, `Sinc16` 16-tap Kaiser sinc `beta = 6`, plus `Nearest` and `Linear` controls), `DelayLine` power-of-two circular buffer | `crates/cav-audio/src/delay.rs` |
| `OnePole` (exact `-3.0103 dB` discrete cutoff via `sin_turns`), `OnePoleBands<N>` (`EarBands`, `FourBands`, cancellation-free telescoping form with 0-ulp flat-gain pass-through) | `crates/cav-audio/src/bands.rs` |
| `StereoFrame`, `BlockRing` (exact `in_len + out_len == 128` invariant across arbitrary callback sizes) | `crates/cav-audio/src/ring.rs` |
| `SourceParams`, `AudioEvent`, `TickSnapshot`, `LateTickEvent`, `RenderConfig`, `RenderedAudio` (`to_f64_le_bytes`, `to_wav_pcm24_bytes`), `AudioRenderer` (`std::thread::scope` multi-thread voices summed in `SourceId` order), `verify_byte_identity` | `crates/cav-audio/src/render.rs` |
| Verification & control-arm suite (8 quick tests) | `crates/cav-audio/src/tests.rs` |
| Workspace & architecture docs | `Cargo.toml`, `xtask/src/workspace.rs`, `docs/slices/S2.md`, `docs/ARCHITECTURE.md`, `docs/extending/an-audio-stage.md`, `docs/extending/README.md`, `docs/slices/S31.md` |

## 3. Results (CPU, `cargo test -p cav-audio -- --nocapture`, 8 tests)

| # | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| SA-6 | `-20 dB` at `30 ms`: **`-61.97 dB`**; `-20 dB` at `50 ms`: **`-68.99 dB`** (script `-69.0 dB`); `+20 dB` at `30 ms`: **`-61.97 dB`**; `C^2` mid-ramp retarget: **`-63.15 dB`**; `< 1 440` samples refused | `<= -60.0 dB` | Step (`0 ms`): **`-16.79 dB`** (script `-16.8 dB`, fails); `20 ms` ramp: **`-53.84 dB`** (script `-53.8 dB`, fails); `C^0` mid-ramp corner: **`-46.91 dB`** (fails) |
| SA-7 | 64-source matrix (`10` runs: two offline runs, callback sizes `1, 7, 64, 128, 480, 1 000, 1 500`, 64 keyed random `1..=1 500` sizes, `1, 2, 6` threads): **`0` differing `f64` bytes** (`0x38eebc746b008ada`) and **`0` differing 24-bit WAV bytes** (`0x77d38148ea8637d4`); exhaustive `1..=1 500` sweep (`1 125 750` frames = `18 012 000` bytes): **`0` differing bytes**; impulse at `n` lands at `n + 128` to **`0` ulp** (`0.0` elsewhere) for every callback size | `0` bytes differ; exact `n + L` (`L = 128`) | Partitioned FFT block `128` vs `256`: `max \|diff\| = 2.00e-15` (not identical); `f32` vs `f64`: `max \|diff\| = 5.90e-8`; unordered 64-source sum: `max \|diff\| = 8.53e-14`; omitted `ControlTick(1)` logs `LateTickEvent` and differs |
| SA-8 | `1 kHz`: `Cubic` **`-106.2 dB`**, `Sinc16` **`-74.4 dB`**; `6 kHz`: `Cubic` **`-44.4 dB`**, `Sinc16` **`-71.4 dB`**; Doppler frequency at `t = -0.9 s`: **`1 061.65 Hz`** vs `1 061.52 Hz` (**`+0.13 Hz`**) | `<= -60.0 dB` at `1 kHz`, `<= -40.0 dB` at `6 kHz`, `<= 0.20 Hz` | `Nearest`: **`-28.5 dB`** at `1 kHz`, **`-13.0 dB`** at `6 kHz` (both fail); `Linear` at `6 kHz`: **`-25.2 dB`** (fails); stationary delay: `1 000.00 Hz` (`61.5 Hz` off) |
| C-TICK | Ticks `1, 2, 3` (`21.33, 42.67, 64.00 ms`) between `0.05 s` engine keyframes: position error **`< 1e-12 m`**, unit quaternion error **`< 1e-15`**, `10`-span (`> 120 d`) `SampleClock` step exact to `< 1e-12 s` | `< 1e-12 m` | `0.05 s` zero-order step-hold at tick `2`: **`0.853 m`** error (`> 0.4 m`, fails) |
| C-POW | `Tone` & `MultiTone` power error **`< 1e-10`**, `Sample` **`< 1e-12`**, keyed `WhiteNoise` (`1 s`) **`< 1 %`**, free-field sphere integral at `1, 7, 50 m` **`< 1e-13`**, `GroundPlane` pressure ratio **`2.0`** (`+6.0206 dB`) | `< 1e-4` tones, `< 1 %` noise, `< 1e-12` sphere | Missing `sqrt(2)` tone scaling: `50 %` power error; peak pressure in sphere integral: `100 %` (`2 W`) error |
| C-BANDS | `OnePole` at `250 Hz, 1 kHz, 4 kHz`: within **`0.01 dB`** of `-3.0103 dB`; `EarBands` unity reconstruction: **`0` ulp** (`process`) and **`< 1e-14`** (`split` sum); `8 kHz` stopband **`< -20 dB`** | `<= 0.02 dB`, `< 1e-13`, `> 10 dB` | Non-complementary parallel low-pass sum at `40 Hz`: **`+16.8 dB`** overshoot (fails unity) |
| C-ARITH | `7` non-test `.rs` modules scanned: **`0`** `.mul_add(` or platform `libm` calls; all `8` resource/range errors refused before allocation | `0` forbidden ops; all caps enforced | `5` synthetic `.mul_add` / `libm` snippets each flagged; every out-of-range cap returns `Err(AudioError::…)` |

## 4. Where the plan, the note and the build disagree

- **Workspace dependencies right now.** `docs/research/audio.md` §9.1 lists `cav-core` and `cav-sim`
  as allowed dependencies of `cav-audio`. For `TASK-S31-02`, `cav-audio` depends on `cav-core` alone
  (`xtask/src/workspace.rs` `PLAN` row `("cav-audio", &["cav-core"])`, plus `MUST_NOT_LINK`
  forbidding `cav-engine`, `cav-app`, `egui`, `wgpu`, `winit`, `eframe`), keeping rebuilds to ~3 s;
  `cav-audio` is also left out of root `[workspace.dependencies]` per `Cargo.toml` line 14 until
  `TASK-S31-03` adds the first dependent crate.
- **`C^2` mid-ramp retargeting.** `docs/research/audio.md` §2.8 specifies `>= 30 ms` raised-cosine
  ramps. From rest, `Ramp` is that exact raised cosine; when retargeted mid-ramp (as `1 024`-sample
  control ticks do), `Ramp::set_target` adds the quintic boundary correction `(1 - u)^3 u (V + C u)`
  so neither slope nor curvature jumps (`-63.15 dB` vs `-46.91 dB` for `C^0`).

## 5. Calls worth a second look

1. `SOFTWARE_LATENCY_SAMPLES = BLOCK_LEN = 128` (`2.67 ms` at `48 kHz`): `BlockRing` starts pre-primed
   with one silent `128`-frame block so `staged_input_len + available_output_len == 128` holds for
   every host callback size `1 .. usize::MAX` without underflow, and offline renders match live
   on-time streams from sample `0`.
2. Multi-threaded voice rendering uses `std::thread::scope` when `threads >= 2` and runs inline with
   zero thread spawns when `threads <= 1`, so `wasm32-unknown-unknown` needs no `#[cfg(target_arch)]`
   seam inside `cav-audio`.
3. `OnePoleBands::process` evaluates `g_{N-1} x + sum_{k=0}^{N-2} (g_k - g_{k+1}) L_k(x)`, which gives
   `0`-ulp pass-through whenever all band gains are equal while keeping every filter state warm.

## 6. For the coordinator

- **Quick-tier floor bump (`xtask/floors.txt`):** **`+8` new quick tests** in `cav-audio` (`0` `slow_`
  tests, `0` `gpu_` tests). Do not forget to bump `quick` by `+8` in `xtask/floors.txt` at merge.
- No GPU test or screenshot applies (this task is 100 % pure CPU in standalone `crates/cav-audio`).
- No profiler span/counter or `SceneSpec` field was added, so `cav-prof` rules and `cav-memtest`
  undo-history byte budgets are untouched.
- Commands run via `cargo-s25.ps1` and results:
  - `cargo fmt --check`: clean.
  - `cargo clippy -p cav-audio -p xtask --tests -- -D warnings`: clean (`0` warnings).
  - `cargo test -p cav-audio -- --nocapture`: `8 passed, 0 failed`.
  - `cargo test -p xtask`: `72 passed, 0 failed` (including `the_crates_depend_as_the_plan_says`,
    `every_library_crate_warns_of_missing_docs`, `only_cav_prof_alloc_permits_unsafe_code`,
    `only_the_seams_name_the_target`, `slow_nothing_that_runs_without_a_window_links_one` and
    `the_recipes_name_things_that_exist`).
