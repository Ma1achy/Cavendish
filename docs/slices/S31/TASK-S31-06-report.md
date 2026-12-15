# TASK-S31-06: `R3` late reverberation — world-snapped probe field, coarse stair-step normals, and FDN reverb

Branch `task/TASK-S31-06`. Brief: `plan/tasks.yaml` TASK-S31-06; `docs/research/audio.md` §§2.4,
2.5, 6.2 (`SA-2`, `SA-2b`, `SA-6`, `SA-7`, `SA-9`, `SA-10`), 7, 9.1, 9.2; `docs/research/lod-transitions.md`
§5.2; reference audit `docs/research/audio/audio_room.py` (`audio_room.out.txt`).

## 1. Pre-registered pass criteria (written and committed before any code edit)

`git log -- docs/slices/S31/TASK-S31-06-report.md` shows this section committed on `task/TASK-S31-06`
before any Rust source, manifest, scene, or other documentation file was created or modified. No
criterion or tolerance below is moved after measuring.

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| SA-2 | **Closed-room decay (`<= 2 %` renewal, `<= 5 %` Eyring `alpha <= 0.2`, Schroeder `<= 1 %`, `4 096 × 24` probe accuracy)** | (a) In a voxelised `10 × 8 × 6 m` closed room (`V = 480 m^3`, `S = 376 m^2`, `0.25 m` pitch, Lambert diffuse walls `s = 1.0`, `m_air = 0`), total-energy traced `T60` at `alpha in {0.05, 0.10, 0.20, 0.30, 0.50}` agrees within **`<= 2.0 %`** of the renewal equation `(1 - alpha) E[exp(gamma tau)] = 1` on the traced chords and within **`<= 5.0 %`** of Eyring `0.161 V / (-S ln(1 - alpha))` for `alpha <= 0.20`; receiver-sphere (`r = 0.5 m`) Schroeder backward-integrated `T20 × 3` (`-5` to `-25 dB`) agrees within **`<= 1.0 %`** of the total-energy traced `T60`; traced mean chord agrees within **`<= 1.0 %`** of `4 V / S = 5.106 m`. (b) With `4 kHz` ISO 9613-1 air absorption (`20 °C`, `70 % RH`, `alpha = 0.10`, `s = 1.0`), traced `T60` agrees within **`<= 3.0 %`** of Eyring with `4 m V` (`0.161 V / (-S ln(1 - alpha) + 4 m V)`). (c) Across voxel pitches `{0.50, 0.25, 0.125} m` at `alpha = 0.20, s = 1.0`, traced `T60` varies by **`<= 2.0 %`**; with a `2 × 2 × 2 m` obstacle inside, traced `T60` agrees within **`<= 5.0 %`** of Eyring. (d) The `4 096`-ray, `24`-bounce probe tracer (`PROBE_RAYS = 4 096`, `PROBE_MAX_BOUNCES = 24`, fixed-point `u64` integer histogram) recovers per-band `T60` within **`<= 5.0 %`** of the renewal-equation reference across `alpha in {0.05, 0.10, 0.20, 0.30, 0.50}` | (i) **Sabine at `alpha = 0.70`**: `0.161 V / (S * 0.70)` is off by **`> 25.0 %`** from the traced `T60`; (ii) **energy-as-amplitude bug** at `alpha = 0.20` (`(1 - alpha)^2` per bounce): **`~ -46 %`** (`> 25.0 %` off Eyring); (iii) **specular-only empty box** (`s = 0.0`, `alpha = 0.20`): differs from diffuse Lambert / Eyring by **`> 5.0 %`** (`~ +10.7 %` vs Eyring); (iv) **non-Lambert diffuse bounce law** at `alpha = 0.50` (`BounceLaw::NonLambertGrazing` or `NonLambertNormal`, independent of the renewal-equation check): differs from Lambert `T60` at `alpha = 0.50` by **`> 5.0 %`** |
| SA-2b | **Stair-step normals from coarse LOD nodes (`125 Hz` mirror vs `2 kHz` Lambert)** | On a `30°` sloped wall of `0.10 m` voxels carrying [`cav_core::voxel::coarse::CoarseBrick`] octahedral normals at a coarse LOD level (`0.40 m` cells): (a) at **`125 Hz`** (`< 500 Hz`, Rayleigh `k h_r ≈ 0.23 < 1`), reflected energy peaks within **`<= 5.0°`** of the true mirror direction about the analytic `30°` wall normal; (b) at **`2 000 Hz`** (`>= 500 Hz`, Rayleigh `k h_r ≈ 3.66 > 1`), stair-step roughness switches to Lambert scattering (effective scattering **`>= 0.50`**), spreading reflected energy across the outgoing hemisphere | Reflecting at `125 Hz` about the raw voxel **stair normal** (`use_coarse_normals = false`) sends reflected energy **`±60°`** away from the true mirror direction (`< 5 %` energy within `5°` of true mirror, failing `<= 5.0°`) |
| SA-9 | **World-snapped probe field is a pure function (`4 096 × 24`, fixed-point, trilinear, `100` edits)** | (a) `ProbeField` (`4 096` rays, `24` bounces, counter-based `cav_core::cadence::keyed` RNG, `u64` fixed-point integer histograms) yields **`0` differing bits** across forward, reverse, and shuffled probe build orders and across `1`, `2`, and `6` threads (both across probes and across rays within a probe); (b) `sample_trilinear` at any listener position yields **`0` differing bits** regardless of the previous listener position or path; (c) applying **`100` random deterministic voxel edits** incrementally (dirtying probes whose ray reach or coarse-normal halo overlaps each edit and rebuilding only dirty probes) yields **`0` differing bits** across every probe compared against a fresh `ProbeField::build` on the final edited world | (i) **History-dependent probe field** (snapped to the previous listener position or blended with prior state): differs between paths `A -> P` and `B -> P` (`> 0` differing bits); (ii) **float accumulation in thread/non-deterministic order** (accumulating ray energies into `f64` bins across threads in interleaved/reversed order): differs in low-order bits (`> 0` differing bits) |
| SA-10 | **FDN reverb `T60` per band (`<= 5 %` of target)** | The 8-line Hadamard FDN (`N = 8` mutually prime delay lines, Jot per-line per-band decay gains `g_{i,b} = 10^(-3 m_i / (f_s T60[b]))`, calibrated 8-octave-band shelf bank per line) evaluated on an impulse via per-band Schroeder backward integration (`T20 × 3`, `-5` to `-25 dB`) achieves measured `T60` within **`<= 5.0 %`** of target `T60[b]` in every octave band `63 Hz … 8 kHz` for both uniform and sloped frequency-dependent decay profiles | Line gains **unmatched to line lengths** (all 8 lines given the gain of a single fixed delay length rather than each line's own `m_i`): measured `T60` per band is off by **`> 20.0 %`** from the target |
| R3 & SA-6/SA-7 | **End-to-end `R3` rendering, click-free room transitions, `SA-7` byte identity, bounds & CLI/App** | (a) `DirectModel(QualityRung::R3)` + `AudioRenderer` renders the probe-driven FDN tail (via `AmbisonicBus` when HRTF/ambisonics is active, or decorrelated stereo otherwise) with **`0`** differing `f64` and 24-bit WAV bytes across `verify_byte_identity` (`1, 2, 6` threads, callback sizes `1 … 1 500`), and `<= -60.0 dB` spectral splatter (`SA-6`) across room `T60` transitions; (b) non-test source scan of `crates/cav-audio/src/*.rs` finds **`0`** forbidden float ops (`mul_add` / platform `libm`), **`0`** `unsafe`, zero `HashMap` iteration into floats/outputs, and all `R3` bounds recorded in `docs/slices/S2.md` §3.1; (c) `cav audio render --rung r3` writes deterministic `0`-diff WAV bytes without GPU, `Shell::run("audio r3")` toggles `R3` cleanly, `wasm32` clippy and `xtask quick` pass clean | `--rung r2` vs `--rung r3` WAV differs on a reverberant walled scene (`R2` lacks the late FDN tail); `--rung r9` is rejected cleanly without writing `--out` |

## 2. What was built

| Piece | Where |
|---|---|
| `Occupancy::chunk_keys` and exact hierarchy-rebuilding `Occupancy::with_cell_edits` (`full` brick splitting on clear); public `CoarseBrick::compute_normals` | `crates/cav-core/src/voxel/ray.rs`, `crates/cav-core/src/voxel/coarse.rs` |
| `QualityRung::R3`, `AcousticWorld::with_coarse_bricks`, `with_built_coarse_normals` (`~0.4 m` coarse level + cross-brick Sobel boundary normals, `MAX_COARSE_NORMAL_BRICKS = 4 096`), `with_cell_edits`, and `surface_normal_and_scattering` (`< 500 Hz` coarse octahedral normal, `>= 500 Hz` Rayleigh stair scattering) | `crates/cav-audio/src/occlusion.rs` |
| World-snapped `ProbeField` (`PROBE_RAYS = 4 096`, `PROBE_MAX_BOUNCES = 24`, counter-based `cav_core::cadence::keyed` RNG, `u64` `2^40` fixed-point integer histograms, `BTreeMap` probes, pure-function `sample_trilinear`, reach-AABB incremental `apply_edits`), `solve_renewal_t60_s`, `schroeder_t20_x3`, and 8-line Jot/Walsh–Hadamard `FdnReverb` (`FDN_DELAY_SAMPLES = [907, 1 109, 1 361, 1 657, 2 027, 2 473, 3 019, 3 691]`, calibrated 7-stage shelf filter per line with `Ramp`-smoothed numerators) | `crates/cav-audio/src/reverb.rs`, `crates/cav-audio/src/lib.rs` |
| `DirectConfig::probe_spacing_m` / `reverb_wet_scale`, `DirectModel::build_probe_field`, `TickSnapshot::reverb`, and `AudioRenderer` `fdn_reverb` + `reverb_wet_ramp` (encoding 8 cube-corner directions into `AmbisonicBus` when present or orthonormal Walsh stereo otherwise) | `crates/cav-audio/src/direct.rs`, `crates/cav-audio/src/render.rs` |
| `Shell::run("audio r3")` toggle, `AudioScene` live `R3` coarse-normal + probe build, and `cav audio render --rung r3` CLI support | `crates/cav-app/src/audio_scene.rs`, `crates/cav-app/src/shell.rs`, `crates/cav/src/audio_cli.rs` |
| End-to-end `SA-2`, `SA-2b`, `SA-9`, `SA-10`, `R3` bounds, and CLI `R3` test suites; architecture, slice, and cap documentation | `crates/cav-audio/src/tests.rs`, `crates/cav/tests/cli.rs`, `docs/slices/S2.md`, `docs/slices/S31.md`, `docs/ARCHITECTURE.md` |

## 3. Results (CPU, `cav-audio` + `cav-core` + `cav-app` + `cav` CLI + `wasm32` + `xtask quick`)

| # | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| SA-2 | Empty room (`0.25 m`, `s = 1.0`, `m_air = 0`): `alpha = 0.05` (`tot = 4.049, rec = 4.060, ren = 4.059, eyr = 4.007, mfp = 5.096`), `alpha = 0.10` (`1.994, 1.979, 1.994, 1.951, 5.102`), `alpha = 0.20` (`0.962, 0.970, 0.955, 0.921, 5.103`), `alpha = 0.30` (`0.614, 0.612, 0.610`), `alpha = 0.50` (`0.331, 0.329, 0.329`) — all within `<= 2 %` renewal, `<= 5 %` Eyring (`alpha <= 0.20`), `<= 1 %` receiver Schroeder & mean chord; `4 096 × 24` production probes within `<= 5 %` of renewal across all five `alpha` values; `4 kHz` air absorption (`alpha = 0.10`) **`1.581 s`** vs Eyring+4mV **`1.551 s`** (`+1.93 %`); pitch invariance `{0.50, 0.25, 0.125} m` = **`[0.9635, 0.9635, 0.9635] s`** (`<= 0.01 %` spread); `2 × 2 × 2 m` obstacle **`0.911 s`** vs Eyring **`0.869 s`** (**`4.88 %`**) | `<= 2 %` renewal; `<= 5 %` Eyring (`alpha <= 0.20`); `<= 1 %` Schroeder & chord; `<= 3 %` 4 kHz air; `<= 2 %` pitch; `<= 5 %` obstacle & `4 096 × 24` probes | (i) Sabine at `alpha = 0.70`: **`+46.5 %`** off traced (`> +25 %`); (ii) energy-as-amplitude at `alpha = 0.20`: **`-45.8 %`** off Eyring (`< -25 %`); (iii) specular box (`s = 0.0`, `alpha = 0.20`): **`10.2 %`** off Eyring (`> 5 %`); (iv) non-Lambert bounce at `alpha = 0.50`: **`16.4 %`** off Lambert (`lam = 0.330 s` vs `nonlam = 0.276 s`, `> 5 %`) |
| SA-2b | `30°` sloped wall (`0.10 m` voxels, `0.40 m` coarse `CoarseBrick` normals): at `125 Hz`, `s_125 = 0.000`, median outgoing error **`3.37°`** (`<= 5.0°`, `69.5 %` within `5°`); at `2 000 Hz`, Rayleigh effective scattering **`s_2k = 1.000`** (`>= 0.50`), spreading energy across hemisphere (`0.8 %` within `5°`) | `<= 5.0°` peak at `125 Hz`; `s >= 0.50` & spread at `2 kHz` | Stair normal (`use_coarse_normals = false` at `125 Hz`): **`76.6 %`** within `±2°` of `60°` off true mirror (`0.0 %` within `5°` of mirror) |
| SA-9 | `20`-probe two-room lattice (`Room A` `alpha = 0.06`, partition, `Room B` `alpha = 0.45`): **`0`** differing bits across forward, reverse, and shuffled probe orders and across `1`, `2`, and `6` threads; **`0`** differing bits across trilinear sample paths; **`100`** random deterministic voxel edits rebuilt **`93 / 200`** dirty probes (keeping `Room A` clean) with **`0`** differing bits vs fresh `ProbeField::build` | `0` differing bits across order, thread count, path, and `100` incremental edits | (i) History-dependent listener mix: **`2.110 s`** vs **`1.198 s`** (`> 0.05 s`); (ii) float accumulation in reversed thread order: **`8`** differing octave outputs across `EAR_BANDS` |
| SA-10 | 8-line Hadamard FDN impulse response (`2 048`-pt Hann STFT + Schroeder `T20 × 3`): uniform `0.80 s` max error **`1.46 %`** (stereo Walsh projection `4.08 %`); sloped `[1.80, 1.50, 1.20, 0.95, 0.75, 0.55, 0.40, 0.28] s` max error **`1.89 %`** (stereo `4.12 %`) across `63 Hz … 8 kHz` | `<= 5.0 %` per band for uniform and sloped `T60` targets | Gains fixed to line `0` length across all 8 lines: minimum error across all 8 bands **`122.7 %`** (`ctrl[4] = 1.839 s` vs `0.800 s`, `> 20 %`) |
| R3 & SA-6/SA-7 | Woodworth `R3` `SA-7` byte diffs **`(0, 0)`**, HRTF + `AmbisonicBus` `SA-7` byte diffs **`(0, 0)`**, room `T60` transition splatter **`-62.86 dB`** (`<= -60.0 dB`), late tail RMS `R3 = 3.855e-3` vs `R2 = 4.191e-16`; non-test source scan **`0`** forbidden ops / `0` `unsafe` (`S2.md` §3.1 `A31`); `cav audio render --rung r3` `0`-diff WAV (`1` vs `2` threads); `Shell::run("audio r3")` + `wasm32` clippy + `cargo xtask quick` (**`2 116 / 2 116`** passed) clean | `(0, 0)` byte diffs; `<= -60.0 dB` splatter; clean scan, `wasm32`, CLI, and `xtask quick` | `cav audio render --rung r2` vs `--rung r3` differs on walled room; `--rung r9` refused cleanly without creating `--out` |

## 4. Where the plan, the note and the build disagree

- **Grazing coarse-normal reflections in room corners:** On flat rooms with coarse-LOD `1.0 m` Sobel
  normals, shallow wall-corner hits can reflect a candidate direction slightly back into the voxel
  face (`candidate · stair_normal <= 1e-3`). Guarding reflected outgoing vectors with
  `ensure_into_air` (falling back to `reflect_specular(dir_in, stair_normal)`) prevents rays from
  burning all 24 bounces inside one solid wall corner.
- **Bounce-cap attrition threshold (`5 %` vs `1 %`) on `24`-bounce probes:** In low-absorption rooms
  with probes positioned near a corner, a tiny `1 %` tail of short corner chords can hit `24`
  bounces early and truncate `fit_t60_from_total_energy` before decay establishes. Raising the
  cutoff detection threshold from `1 %` to `5 %` ignores corner outliers while still stopping well
  before the `24`-bounce median attrition cliff on `SA-2`.
- **`SA-10` multi-line modal averaging for impulse-based Schroeder `T20 × 3`:** Sparse `5`-frequency
  DFT probing suffers single-mode beat bias (`±6 %`) on a single-impulse FDN response, particularly
  at `125 Hz` on steep decay slopes. Summing full-band `2 048`-pt Hann FFT bin energy via
  `cav_core::spectrum::fft` across all `8` orthonormal FDN lines (`process_sample_lines`) captures
  every resonant mode (`<= 1.89 %` error), with stereo Walsh projection also holding `<= 4.12 %`.
- **`cav audio render --rung r3` probe extent & camera placement:** Headless scenes without `--exec`
  place `ViewSpec::home` outside the bounding box of the room geometry; tests inside a closed room
  use `--exec "camera ..."`, and `R3` builds only the `8` probes spanning the enclosing trilinear
  cell (`Aabb::new(pos, pos)`) for fast CLI/live responsiveness.

## 5. Calls worth a second look

1. **Coarse-normal Sobel blending at thin (`1`-coarse-cell) interior corners:** `CoarseBrick` Sobel
   normals are designed for graded terrain/sloped walls (`SA-2b`); on axis-aligned `1`-coarse-cell
   concrete boxes, corner cells see mixed wall/ceiling occupancy (`alignment < 0.995`) and trigger
   `< 500 Hz` / `>= 500 Hz` branch splits. That is physically benign with `ensure_into_air`, though
   future acoustic worlds could optionally skip branch splits on thin edge-junction cells if
   probe-build throughput becomes hot.
2. **Release-mode probe build time & `quick` timings:** `cli_audio_render_r3_room_reverb_determinism_and_contrast`
   (`14.328 s` in debug due to `2×` full `4 096 × 24` unoptimized probe traces + world voxelisation)
   and `sa2_closed_room_decay_renewal_eyring_and_probes` (`12.679 s` for `32_768`-ray receiver
   Schroeder convergence at `alpha >= 0.20`) are the two new quick tests just over `10 s`, while
   `sa9_` (`8.887 s`), `r3_end_to_end` (`6.308 s`), `sa2_room_air...` (`3.899 s`), `sa10_`
   (`0.575 s`), and `sa2b_` (`0.029 s`) are under `10 s`.

## 6. For the coordinator

- **Quick-tier floor bump (`xtask/floors.txt`):** **`+7` new quick tests** (`+6` in
  `crates/cav-audio/src/tests.rs` and `+1` in `crates/cav/tests/cli.rs`; `2 116` ran vs `2 109`
  floor; `0` new `slow_` or `gpu_` tests). `xtask/floors.txt` and `plan/tasks.yaml` were left
  untouched on this branch per instructions.
- Commands run cleanly after final code edit via `C:\src\Cavendish-orch\cargo-s25.ps1`
  (`$env:CAV_JOBS = "3"; $env:NEXTEST_TEST_THREADS = "3";`):
  - `cargo test -p cav-audio -- --nocapture sa2_ sa2b_ sa9_ sa10_ r3_ bit_exact`: `8` passed, `0` failed (`13.36 s`).
  - `cargo clippy --target wasm32-unknown-unknown -p cav-app --no-default-features --lib --bins -- -D warnings`: clean (`0` warnings/errors, `9.64 s`).
  - `cargo xtask quick`: `2 116` ran, `2 116` passed (`0` failed; `xtask: quick: 2116 tests ran, floor 2109`).
