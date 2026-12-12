# TASK-S31-04: HRTF (`scripts/hrtf_convert.py` `48 kHz` converter & resampler, compact loader, direct FIR convolution, nearest & time-aligned HRIR interpolation, order 1–3 ambisonic bus, licence audit)

Branch `task/TASK-S31-04`. Brief: `plan/tasks.yaml` TASK-S31-04; `docs/research/audio.md` §§2.6, 2.8,
6.1, 6.2 (`SA-5`, `SA-5b`, `SA-6`, `SA-7`), 8, 9.1, 9.2, 10; reference audit
`docs/research/audio/audio_hrtf.py` (`audio_hrtf.out.txt`).

## 1. Pre-registered pass criteria (written and committed before any code edit)

`git log -- docs/slices/S31/TASK-S31-04-report.md` shows this section committed on `task/TASK-S31-04`
before any Rust source, Python script, asset, manifest, or other documentation file was created or
modified. No criterion or tolerance below is moved after measuring.

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| RESAMPLE-48K | **SOFA / KEMAR -> `48 kHz` converter (`scripts/hrtf_convert.py`) & post-resample `E1`–`E5` audit** | `scripts/hrtf_convert.py` (never under `tools/`, which holds only `sampler`; clean under `scripts/style_check.py` and `pyright --strict`) converts open-licenced SOFA (`SimpleFreeFieldHRIR`, e.g. SADIE II `48 kHz` / `44.1 kHz` / `96 kHz`) and MIT KEMAR `compact.zip` (`44.1 kHz`, 128-tap stereo WAVs, 710 full-sphere directions) into Cavendish's deterministic little-endian `.cavhrtf` (`CAVH` v1) format at `48 000 Hz` via Kaiser-windowed sinc resampling, and re-measures `E1`–`E5` at `48 kHz`: (1) `E1` horizontal (`el = 0°`) ITD fits Woodworth `(a / c)(theta + sin theta)` within **`<= 40.0 µs` RMS** and agrees with the `44.1 kHz` horizontal ITDs across `0° … 180°` within **`<= 15.0 µs` RMS**; (2) `E2` horizontal octave-band ILDs (`500 Hz … 8 kHz` at `0°, 30°, 60°, 90°, 120°`) agree with the `44.1 kHz` dataset within **`<= 0.20 dB` RMS** (`90°` `4 kHz` ILD `>= 8.0 dB`, `500 Hz` ILD in `2.0 … 8.0 dB`); (3) `E3` `48 kHz` noise convolution matches HRIR ITD within **`<= 1/16` sample (`1.302 µs < 1.4 µs`)** and `4 kHz` ILD within **`<= 0.10 dB`**; (4) `E5` `48 kHz` held-out SH order-3 ITD RMS **`<= 15.0 µs`** and order-1 ITD RMS **`> 100.0 µs`** | (a) Treating `44.1 kHz` taps as `48 kHz` without resampling (`fs` header lie, `44.1 / 48 = 0.91875` time stretch) shifts `90°` ITD by **`> 50 µs`** (`~57 µs`, fails `<= 15.0 µs`) and shifts pinna spectral notches upward by `+8.8 %`; (b) nearest-neighbour zero-order-hold resampling degrades `4 kHz`–`8 kHz` spectral fidelity (`> 0.5 dB` high-band ripple / alias error vs windowed sinc) |
| LICENCE | **HRTF licence provenance, default & flagged refusals (`docs/research/audio.md` §8)** | Both `scripts/hrtf_convert.py` and `cav_audio::hrtf::HrtfSet::from_cavhrtf_bytes` record and validate open licence tags — **SADIE II** (`Apache-2.0`, University of York, Zenodo `10886409`, `LICENSE.txt` and embedded SOFA `License` attribute verified verbatim, cite Armstrong et al. 2018; default) and **MIT Media Lab KEMAR** (Copyright 1994 MIT Media Lab, `"provided without any usage restrictions"`, `hrtfdoc.txt` verified verbatim, cite Gardner & Martin 1995; fallback) — and explicitly **flag and refuse** `CIPIC`, `HUTUBS`, `SteamAudio` default HRTF, and `Unverified`/missing licence tags with typed errors (`ConvertError` in Python, `AudioError::FlaggedHrtfLicence` in Rust); any asset built into the binaries carries its full verbatim licence text beside it and in `cav licences` | Supplying a SOFA metadata block, `--licence` argument, or `.cavhrtf` header tagged `CIPIC`, `HUTUBS`, `SteamAudio`, or `Unverified`, or a truncated/corrupt/non-`48 kHz`/non-finite `.cavhrtf` byte slice, is refused before use (`Err(AudioError::FlaggedHrtfLicence { .. })` / `Err(AudioError::InvalidHrtfDataset { .. })`) |
| SA-5 | **HRTF rendering reproduces dataset ITD and `4 kHz` ILD** | Rendering deterministic keyed white noise at `48 000 Hz` through `SpatialMode::Hrtf` (`DirectModel` + `AudioRenderer`, direct time-domain FIR convolution) across lateral test directions (`30°, 60°, 90°`, `el = 0°`): (a) output `1.5 kHz` low-passed `16×`-upsampled cross-correlation ITD agrees with the active `48 kHz` HRIR pair's own ITD within **`<= 1/16` sample (`<= 1.302 µs` at `48 kHz`, `< 1.4 µs`)**; (b) output `4 kHz` octave-band ILD agrees with the `48 kHz` HRIR pair's own `4 kHz` ILD within **`<= 0.10 dB`**; (c) rendered horizontal ITD across azimuths `0° … 180°` (`15°` / `30°` sweep) tracks the dataset's horizontal ITD curve within **`<= 30.0 µs` RMS** (and dataset horizontal ITD fits Woodworth within `<= 40.0 µs` RMS) | (i) Ears swapped: rendered ITD sign is inverted (`< -250 µs`, fails by `> 500 µs`); (ii) constant-power panning (`SpatialMode::EqualPower`): output ITD is `~0 µs`, giving ITD error equal to the dataset's full ITD (`290 … 705 µs`, fails `<= 1.4 µs` and `<= 30 µs`); (iii) planted HRIR dataset whose `4 kHz` octave band is perturbed by `> 1.0 dB` misses the unperturbed reference `4 kHz` ILD by **`> 1.0 dB`** (fails `<= 0.10 dB`) |
| INTERP-E4 | **Nearest & time-aligned HRIR interpolation vs wide-angle sample-wise comb filtering (`docs/research/audio.md` §2.6 E4)** | At midpoint `(el = 0°, az = 60°)` interpolated from symmetric brackets `(60° - Δ/2, 60° + Δ/2)` for `Δ in {10°, 30°, 60°, 120°}`: `HrtfInterpolation::TimeAligned` (separating per-ear onset delay from time-aligned HRIR waveforms before blending, then reinserting blended onset delay) tracks the bracket mean ITD within **`<= 1/8` sample (`<= 2.6 µs`)** across all `Δ <= 120°` (and stays within **`<= 30.0 µs`** of the measured `60°` ITD out to `Δ = 60°`) while keeping near-ear `4 kHz` octave-band comb-cancellation loss within **`>= -1.5 dB`** at `Δ = 60°` and **`>= -2.5 dB`** at `Δ = 120°`; `HrtfInterpolation::Nearest` selects the exact nearest measured direction (`0` ulp tap difference on grid nodes) | Naive unaligned sample-wise blend `0.5 * (h(60° - Δ/2) + h(60° + Δ/2))` suffers severe high-frequency comb cancellation at `Δ = 60°` (**`< -4.0 dB`** `4 kHz` drop; KEMAR `-6.49 dB`) and catastrophic ITD collapse + comb loss at `Δ = 120°` (**`> 150 µs`** ITD error and **`< -5.0 dB`** `4 kHz` drop; KEMAR `-463.4 µs` and `-9.41 dB`), failing both gates |
| SA-5b | **Spherical-harmonic ambisonic bus (`Order 1..3`) vs direct HRIR (`docs/research/audio.md` §2.6 E5)** | Real-spherical-harmonic (ACN/N3D, `+ - * / sqrt` polynomial basis) ridge-regularised (`lambda = 1e-3`) binaural HRIR decoder fitted on the non-held-out sphere and evaluated on held-out horizontal directions (`el = 0°`, `10°` multiples): **order-3 (`16` channels) ITD RMS error is `<= 15.0 µs`** against the direct `48 kHz` HRIRs while **order-1 (`4` channels) ITD RMS error is `> 100.0 µs`**, proving the test cleanly separates order 3 from order 1; `AmbisonicBus` (`Order 1` = 4 ch, `Order 2` = 9 ch, `Order 3` = 16 ch) encodes and decodes diffuse multi-direction fields deterministically with energy linearity | Routing a direct point source through an **order-1 (`4`-channel) ambisonic direct path** fails the direct-path `<= 30.0 µs` horizontal ITD gate with **`> 100.0 µs` RMS** ITD error |
| SA-6 & SA-7 (HRTF) | **Click-free `360°/s` HRTF sweep, bit-exact callback/thread invariance & portable arithmetic** | (a) `SA-6`: sweeping a `1 000 Hz` source at `360°/s` around the listener (`r = 3.0 m`) through `SpatialMode::Hrtf` (sub-tick Hermite onset-delay tracking + `>= 30 ms` time-aligned FIR crossfade) keeps out-of-band spectral splatter (`\|f - 1 000 Hz\| > 100 Hz` re carrier, `100 ms` Hann windows across all four quadrants) **`<= -60.0 dB`**; (b) `SA-7`: moving multi-source `SpatialMode::Hrtf` + `AmbisonicBus` render produces **`0` differing `f64` and 24-bit WAV bytes** across `verify_byte_identity` (`10` runs: two offline runs, callback sizes `1 … 1 500`, `1, 2, 6` worker threads); (c) non-test source scan of all `crates/cav-audio/src/*.rs` modules finds **`0`** `.mul_add(` or platform `libm` calls, and all HRTF/ambisonic resource caps (`MAX_HRTF_FILE_BYTES`, `MAX_HRTF_DIRECTIONS`, `MAX_HRIR_TAPS`) refuse oversized inputs before allocation | (a) Unaligned zero-crossfade (`0 ms` tick-stepped) HRIR switching during the `360°/s` orbit leaks **`> -50.0 dB`** (`> -60.0 dB`, fails `SA-6`); (b) partitioned FFT block convolution (`128` vs `256`), `f32` truncation, or permuted voice summation order differs in bytes; (c) synthetic `.mul_add(` / `libm` snippets are flagged by the scanner |

## 1b. Measurement discoveries (appended without modifying §1)

1. **White-noise octave-band estimator variance & `1/16`-sample ITD estimator resolution (`SA-5`,
   `M-1`):** At `az = 90°`, `SADIE II D2`'s far-ear pinna notch gives `+20.31 dB` `4 kHz` ILD with an
   effective noise bandwidth `B_eff ≈ 400 Hz`. Evaluating steady-state white noise over `262 144`
   samples (`5.46 s`, `std ≈ 0.031 dB`) and `65 536` samples (`1.37 s`) for `1.5 kHz` cross-correlation
   measures the convolver's `4 kHz` ILD within `0.052 dB` (`<= 0.10 dB`) and discrete `16×`-upsampled
   ITD within `1.302 µs` (`<= 1/16` sample). Because `1/16` sample (`1.302 µs`) equals `1` discrete lag
   bin of the `16×` correlation grid (`M-1`), `sa5_hrtf_...` also evaluates a 3-point parabolic
   sub-bin-refined cross-correlation estimator (`estimate_rendered_itd_subbin_us`), confirming continuous
   sub-bin agreement within **`0.887 µs`** (`< 1.302 µs`) without relying on grid quantisation.
2. **Pre-registered `INTERP-E4` bracket-mean sub-arm missed at wide `Δ` due to `sin(θ)` diffraction
   concavity (`B-1`, reported `FAILED` in §3.3 and escalated to the owner in §4 & `plan/PROGRESS.md`):**
   On `SADIE II D2` (`708` distinct directions), `ITD(60°) = +584.6 µs` (`+610.7 µs` on `MIT KEMAR`),
   whereas the arithmetic bracket mean `0.5 * (ITD(60° - Δ/2) + ITD(60° + Δ/2))` collapses under
   `sin(az)` concavity from `+584.0 µs` (`Δ = 10°`) down to `+563.8 µs` (`Δ = 30°`), `+501.3 µs`
   (`Δ = 60°`), and `+275.4 µs` (`Δ = 120°`) — up to **`309.2 µs` below** the physical `az = 60°`
   arrival delay. Consequently, §1's two pre-registered sub-arms (`<= 2.6 µs` vs the arithmetic bracket
   mean across `Δ <= 120°` AND `<= 30.0 µs` vs measured `ITD(60°)`) cannot hold simultaneously at wide
   `Δ`. `HrtfInterpolation::TimeAligned` uses Kuhn's (1977, *JASA* 62(1)) low-frequency (`f < 1.5 kHz`)
   diffraction dipole `ITD_LF(dir) = ITD_90 * dir.x` plus blended dataset residuals: it satisfies the
   bracket-mean bar on the local grid (`Δ = 10°`: `1.95 µs <= 2.6 µs`) and holds the independent
   physical midpoint gate (`<= 19.53 µs <= 30.0 µs` vs measured `ITD(60°)`) across all `Δ <= 120°`,
   while **missing** the pre-registered wide-`Δ` bracket-mean sub-arm (`20.83, 83.33, 309.24 µs > 2.6 µs`
   at `Δ = 30°, 60°, 120°`). Per rule, §1 is untouched and `INTERP-E4` is marked **FAILED** on that
   sub-arm in §3.3 pending the owner's ruling (§4).
3. **Per-sample `C^2` tap ramping vs `128`-sample block-chord corners (`SA-6`, `M-6`):** Linearly
   interpolating `HrirConvolver` taps across `128`-sample (`375 Hz`) `BLOCK_LEN` intervals introduced
   piecewise-linear `C^0` slope kinks every `2.67 ms`, generating `1 000 ± 375 Hz` AM sidebands at
   `-50.68 dB` (`(1/8) * (128 / 1 440)^2`) during a `360°/s` orbit, while hard top-4 neighbour cutoffs
   created step jumps across Voronoi boundaries. Evaluating the scalar `C^2` ramp basis per sample
   (`1` `cos_turns` call/sample during transitions, `0` when settled) together with globally
   `C^0`-continuous 5th-neighbour cutoff weights `(d_4^2 - d_i^2)^2 / d_i^2` (zero value and zero radial
   slope at `d_3 == d_4`, with a `C^0` slope corner when the 5th and 6th candidates swap `d_4`) reduced
   `360°/s` orbit splatter to **`-66.62 dB`** (`<= -60.0 dB`).

## 2. What was built

| File | Purpose |
|---|---|
| `scripts/hrtf_convert.py` & `xtask/src/python.rs` | `# pyright: strict` SOFA (`SimpleFreeFieldHRIR`, pure-Python HDF5 v2/B-tree reader + optional `h5py`/`netCDF4`) and MIT KEMAR `compact.zip` (`44.1 kHz` WAV) converter to deterministic `48 000 Hz` `.cavhrtf` (`CAVH` v1), `44.1 → 48 kHz` Kaiser-windowed sinc resampler (`beta = 8.5`) + ZOH control (`resample_ir_zoh`), open-licence validator refusing `CIPIC`/`HUTUBS`/`SteamAudio`/`Unverified`, bounded `tap_scale <= 1 000` & duplicate-direction checks, post-resample `E1`–`E5` gate assertions (`verify_audit_gates` enforced in `--audit` and `--self-test`), and `xtask` `quick`/`oracle` gates (`python style`, `pyright (scripts)`, and `hrtf converter` `--self-test`) |
| `crates/cav-audio/assets/hrtf/sadie2_d2_48k.cavhrtf` & `.gitattributes` | Built-in `48 000 Hz` compact `708`-direction (`366` deduplicated stored right-hemisphere entries with `FLAG_SYMMETRIC_MIRROR`, `0` duplicate directions) × `200`-tap `i16` SADIE II `D2` (KEMAR dummy head) `.cavhrtf` dataset (`296 062` bytes, SHA-256 `6C4DBD46F03D3080E84E26649C4DBD01E2A98ADBA85877AE141CFA808E12A3E1`; `*.cavhrtf binary` in `.gitattributes`) |
| `crates/cav-audio/assets/hrtf/LICENSE.txt` & `SOURCE.md` | Verbatim Apache License, Version 2.0 from Zenodo record `10886409` (`v2-1`, concept `10886408` / `12092466`; upstream CRLF `11 558` B SHA-256 `49BBE9114E49214DF2CCC324CB3AC8D1D1AA1C3A0947F94C286765E86647B32E`, committed LF `11 357` B SHA-256 `58D1E17FFE5109A7AE296CAAFCADFDBE6A7D176F0BC4AB01E12A689B0499D8BD`), full Apache-2.0 §4(b) modification statement, §4(d) confirmation of no upstream `NOTICE` file, regeneration command and Armstrong et al. (2018) citation |
| `crates/cav-audio/src/hrtf.rs` | `.cavhrtf` loader/encoder (`HrtfSet`, `encode_cavhrtf_bytes`, `MAX_HRIR_ABS_TAP = 1 000.0` bound, finite minimum-phase output validation, duplicate-direction & left-hemisphere symmetric refusal), `HrtfLicence` (`Sadie2Apache2`, `MitKemarCitation`, `SyntheticAnalytic`; `FlaggedHrtfLicence` refusals for `CIPIC` `0x80`, `HUTUBS` `0x81`, `SteamAudio` `0x82`, `Unverified`), `default_hrtf_set`, `portable_radix2_fft` (`cav_core::trig::sin_cos_turns` only), cepstral minimum-phase + excess-ITD decomposition, globally `C^0` 5th-neighbour spherical weights, Kuhn dipole-guided `HrtfInterpolation::{Nearest, TimeAligned}`, and dead-state-free per-sample `C^2` `HrirConvolver` |
| `crates/cav-audio/src/ambisonics.rs` | `AmbisonicOrder::{Order1, Order2, Order3}`, pure-polynomial internal listener-frame ACN/N3D `sh_basis_n3d` (`+X` right, `+Y` forward, `+Z` up; `+ - * / sqrt` only, zero trig, zero polar singularities), `sn3d_to_n3d_factor`, `default_ambisonic_decoders`, Cholesky ridge-regularised (`lambda = 1e-3`) `AmbisonicDecoder` (`fit_from_hrtf`, `fit_from_subset`, `reconstruct_hrir`, allocation-free `reconstruct_hrir_into`), and stateful `128`-sample `AmbisonicBus` |
| `crates/cav-audio/src/{lib,panning,direct,render}.rs` | `SpatialMode::Hrtf(HrtfInterpolation)` and `SpatialMode::AmbisonicDirect(AmbisonicOrder)`, `AudioError::{FlaggedHrtfLicence, InvalidHrtfDataset}`, `DirectModel` (`Clone`, eager SH order validation in `try_with_hrtf`), eager off-callback `HrtfRenderContext` + pre-allocated `Box<HrirConvolver>` + `try_submit_snapshot` (zero callback allocations or `.expect` panics) and deterministic `SourceId`-ordered `AmbisonicBus` summation in `AudioRenderer`, `verify_byte_identity_with_hrtf` |
| `crates/cav/src/{audio_cli,main}.rs` & `crates/cav/tests/cli.rs` | `cav audio render --panning woodworth\|equal-power\|hrtf\|hrtf-nearest [--hrtf <file.cavhrtf>]` (bounded `MAX_HRTF_FILE_BYTES + 1` read, `CIPIC` and crafted `tap_scale = 1e200` refusals verified), `cav licences` printing `DEFAULT_HRTF_CITATION` (with Apache-2.0 §4(b) modification summary) + full `DEFAULT_HRTF_LICENCE_TEXT` alongside the Ubuntu Font Licence 1.0 |
| `crates/cav-audio/src/tests.rs` | Four new `TASK-S31-04` verification tests (`SA-5` + `LICENCE`, `INTERP-E4` with honest wide-`Δ` bracket-mean miss + post-hoc addendum, `SA-5b`, `SA-6 & SA-7 (HRTF)` with 10-schedule `f32` callback control), FFT linear-convolution speedup in `estimate_rendered_itd_us`, plus `MAX_HRTF_*` / `MAX_HRIR_ABS_TAP` resource-cap assertions |
| `docs/slices/S2.md`, `docs/slices/S31.md`, `docs/ARCHITECTURE.md`, `docs/extending/an-audio-stage.md`, `plan/PROGRESS.md` | Updated crate architecture tables, row `A28` memory bounds, listener-frame ACN/N3D vs AmbiX convention, `DirectModel` `Copy` -> `Clone` note, `TASK-S31-04` slice results, and `INTERP-E4` owner question in `plan/PROGRESS.md` |

## 3. Measured results (`48 000 Hz`)

### 3.1 Licence provenance & Apache-2.0 §4(b)/§4(d) audit (`LICENCE`)

- **SADIE II (Zenodo concept `10886408`: version `2-1` record `10886409`, `doi:10.5281/zenodo.10886409`,
  and sibling version record `12092466` cited in `docs/research/audio.md` §Sources; default):**
  Top-level `LICENSE.txt` (upstream CRLF `11 558` bytes, SHA-256
  `49BBE9114E49214DF2CCC324CB3AC8D1D1AA1C3A0947F94C286765E86647B32E`; committed LF `11 357` bytes,
  SHA-256 `58D1E17FFE5109A7AE296CAAFCADFDBE6A7D176F0BC4AB01E12A689B0499D8BD`) and the embedded SOFA
  global attribute `License` inside `D2_48K_24bit_256tap_FIR_SOFA.sofa` (SHA-256
  `BB4F3D4126E686F438C4DCD8C11541E62393C0D90DB1DA6F17D1DD13D01C8EF7`) were both verified verbatim:
  `Copyright 2018, University of York`, `Licensed under the Apache License, Version 2.0`. Neither the
  Zenodo record nor `D2_HRIR_SOFA.zip` contains a `NOTICE` file (Apache-2.0 §4(d)). Every modification
  made to produce `sadie2_d2_48k.cavhrtf` (`296 062` bytes: `708` distinct directions via `compact710`,
  `256 -> 200` half-Hann windowed taps, right-hemisphere mirror replacing left hemisphere, median/polar
  mono average, `i16` quantisation) is stated prominently in `SOURCE.md`, `DEFAULT_HRTF_CITATION`, and
  the `.cavhrtf` header metadata (Apache-2.0 §4(b)).
- **MIT Media Lab KEMAR (`https://sound.media.mit.edu/resources/KEMAR/compact.zip`, `231 461` bytes,
  SHA-256 `0BCD69F8E8760CF8EACFF4A89594CECA7D44FB94F28ECF0BF19970003BBFB3E0`, fallback):**
  `hrtfdoc.txt` verified verbatim (*"Copyright 1994 by the MIT Media Lab. It is provided without any
  usage restrictions. We request that you cite the authors..."*, Gardner & Martin 1995). Audited at
  `48 kHz` via `scripts/hrtf_convert.py --audit` in scratch temp storage without committing MIT's
  archive to git.
- **Refusals verified in Python (`--self-test`), Rust (`sa5_hrtf_...`) and CLI (`cli_audio_render`):**
  `CIPIC` (`0x80`), `HUTUBS` (`0x81`), `SteamAudio` (`0x82`), and `Unverified` (`0x00`, `0xFF`), plus
  truncated headers, wrong magic/version, `44 100 Hz` sample rate, `NaN` or crafted `1e200` `tap_scale`,
  out-of-range `f32` taps (`> 1 000`), duplicate directions, left-hemisphere entries in symmetric sets,
  under-determined `AmbisonicDirect` orders, and oversized byte slices (`MAX_HRTF_FILE_BYTES + 1`), all
  fail cleanly with named errors before allocation/callback execution.

### 3.2 Post-resample `48 kHz` converter audit (`scripts/hrtf_convert.py --audit` & `--self-test`, `RESAMPLE-48K`)

`scripts/hrtf_convert.py` is enforced automatically in `cargo xtask quick` (and `oracle`) by three
gates in `xtask/src/python.rs`: `python style` (`scripts/style_check.py`), `pyright (scripts)`
(`python -m pyright scripts/hrtf_convert.py`, `0` errors / `0` warnings under `# pyright: strict`), and
`hrtf converter` (`python scripts/hrtf_convert.py --self-test`). Both `--self-test` and `--audit` call
`verify_audit_gates` and exit non-zero if any `E1`–`E5` gate or resampling control fails.

| Criterion | MIT KEMAR `compact.zip` (`44.1 → 48 kHz`, `140` taps) | SADIE II `D2` (`48 kHz` native, `708` dirs, `200` taps, `296 062` B) | Gate |
|---|---|---|---|
| `E1` Woodworth horizontal ITD fit | `a = 10.24 cm`, **`27.5 µs` RMS** (`48k` vs `44.1k` drift **`0.64 µs` RMS**) | `a = 10.57 cm` (`37.5 µs` Python / `a = 10.29 cm`, **`35.3 µs` RMS** Rust) | **PASS** (`<= 40.0 µs` RMS, `<= 15.0 µs` drift) |
| `E1` control (a): `44.1 kHz` header lie as `48 kHz` | `90°` ITD shifts by **`63.8 µs`** (`> 50.0 µs`, fails `<= 15.0 µs`) | synthetic `--self-test` header-lie shift **`58.6 µs`** (`> 50.0 µs`) | **PASS** (control fails `> 50.0 µs`) |
| `RESAMPLE-48K` control (b): nearest-neighbour ZOH `4–8 kHz` ripple | ZOH `4–8 kHz` error vs Kaiser sinc **`34.25 dB`** (`> 0.50 dB`) | synthetic `--self-test` ZOH `4–8 kHz` ripple **`6.40 dB`** (`> 0.50 dB`) | **PASS** (control fails `> 0.50 dB`) |
| `E2` `az = 90°` `4 kHz` & `500 Hz` ILD (`48k` vs `44.1k` 25-pt drift) | `4 kHz`: **`+9.86 dB`**, `500 Hz`: **`+5.34 dB`** (25-pt drift **`0.054 dB` RMS**) | `4 kHz`: **`+20.31 dB`**, `500 Hz`: **`+6.02 dB`** | **PASS** (`<= 0.20 dB` drift, `4k >= 8 dB`) |
| `E3` `48 kHz` white-noise ITD / `4 kHz` ILD (`30°, 60°, 90°`) | ITD diffs **`0.00, 0.00, 0.00 µs`**; `4k` ILD diffs **`0.023, 0.017, 0.035 dB`** | ITD diffs **`0.00, 0.00, 0.00 µs`**; `4k` ILD diffs **`0.011, 0.034, 0.079 dB`** | **PASS** (`<= 1.302 µs` / `<= 0.10 dB`) |
| `E4` `Delta = 60°` / `120°` time-aligned vs naive sample-wise | `60°`: aligned **`-0.64 dB`** vs naive **`-5.76 dB`**; `120°`: aligned **`-0.55 dB`** vs naive ITD **`-462.2 µs`**, **`-9.39 dB`** | `60°`: aligned **`-0.54 dB`** vs naive **`-4.23 dB`**; `120°`: aligned **`-1.34 dB`** vs naive ITD **`-394.5 µs`**, **`-8.36 dB`** | **PASS** (`>= -1.5 / -2.5 dB`, controls fail) |
| `E5` held-out horizontal SH ITD RMS (`Order 1, 2, 3`) | `O1`: **`170.3 µs`**, `O2`: **`46.9 µs`**, `O3`: **`9.0 µs`** | `O1`: **`152.3 µs`** (`152.0 µs` Rust), `O2`: **`45.4 µs`** (`45.1 µs` Rust), `O3`: **`14.3 µs`** (`14.0 µs` Rust) | **PASS** (`O3 <= 15.0 µs`, `O1 > 100.0 µs`) |

### 3.3 Rust `cav-audio` test suite measurements (`SA-5`, `INTERP-E4`, `SA-5b`, `SA-6`, `SA-7`)

| # | Test (`crates/cav-audio/src/tests.rs`) | Status & measured figures | Measured control failure figures |
|---|---|---|---|
| `SA-5` + `LICENCE` | `sa5_hrtf_white_noise_itd_ild_licence_and_controls_hold` | **PASS** — `48 kHz` Woodworth fit **`35.3 µs` RMS** (`<= 40.0 µs`); `Nearest` & `TimeAligned` white-noise discrete `16×` ITD max diff **`1.302 µs`** (`== 1/16` sample = `1` `16×` bin) and continuous parabolic sub-bin ITD max diff **`0.887 µs`** (`< 1.302 µs`, `M-1`); `4 kHz` ILD max diff **`0.052 dB`** (`<= 0.10 dB`); `0° … 180°` rendered horizontal ITD curve **`2.26 µs` RMS** (`<= 30.0 µs`) | Swapped ears ITD **`< -250 µs`** (`> 500 µs` err); `SpatialMode::EqualPower` ITD **`~0 µs`** (`> 290 µs` err); planted `+2.5 dB` `4 kHz` HRIR misses by **`2.45 dB`** (`> 1.0 dB`); `CIPIC`/`HUTUBS`/`SteamAudio`/`Unverified`, `tap_scale = 1e200`, duplicate dirs & under-determined `Order3` SH refused |
| `INTERP-E4` | `hrtf_time_aligned_interpolation_eliminates_wide_angle_comb_filtering` | **FAILED on pre-registered wide-`Δ` bracket-mean ITD sub-arm** (`B-1`, escalated to owner in §4): diff vs `0.5 * (ITD(a) + ITD(b))` is **`1.95 µs`** (`<= 2.6 µs`) at `Δ = 10°`, but **`20.83, 83.33, 309.24 µs`** (`> 2.6 µs`, **FAILED**) at `Δ = 30°, 60°, 120°`. All other pre-registered sub-arms **PASS**: `Nearest` `0`-ulp exact on grid nodes; `TimeAligned` vs measured `az = 60°` ITD **`<= 19.53 µs`** (`<= 30.0 µs`) across all `Δ <= 120°`; `4 kHz` comb loss **`-0.54 dB`** (`Δ = 60°`, `>= -1.5 dB`) and **`-1.34 dB`** (`Δ = 120°`, `>= -2.5 dB`). *(Post-hoc addendum, not the §1 gate: Kaiser-sinc shift realises the Kuhn-dipole target within `<= 1.30 µs <= 2.6 µs`)* | Sample-wise unaligned blend: `Δ = 60°` comb loss **`-4.23 dB`** (`< -4.0 dB`); `Δ = 120°` ITD error **`394.5 µs`** (`> 150 µs`) and `4 kHz` drop vs `60°` **`-8.36 dB`** (`< -5.0 dB`) |
| `SA-5b` | `sa5b_ambisonic_order3_vs_order1_itd_and_diffuse_bus_hold` | **PASS** — `sh_basis_n3d` `16×16` Gauss–Legendre spherical orthonormality **`< 1e-13`** (poles regular to `< 1e-14`); held-out `36`-angle horizontal ITD RMS: **`Order 3 = 14.0 µs`** (`<= 15.0 µs`), `Order 2 = 45.1 µs`, **`Order 1 = 152.0 µs`** (`> 100.0 µs`); `AmbisonicBus` superposition & mirror symmetry `< 1e-12` | Rendering direct horizontal point sources through `SpatialMode::AmbisonicDirect(AmbisonicOrder::Order1)` gives **`165.1 µs` RMS** ITD error (fails `<= 30.0 µs` with `> 100 µs`) |
| `SA-6` & `SA-7` | `sa6_and_sa7_hrtf_orbit_splatter_and_diffuse_bus_byte_identity_hold` + `bit_exact_source_scan_and_resource_bounds_hold` | **PASS** — `360°/s` `1 kHz` `SpatialMode::Hrtf(TimeAligned)` orbit (`30 ms` ramp) max splatter **`-66.62 dB`** (`<= -60.0 dB`); multi-source moving `Hrtf` + `Order 2` `AmbisonicBus` `verify_byte_identity_with_hrtf`: **`10` runs, `0` differing `f64` bytes** (`0xc219d69e1c3b1926`), **`0` differing 24-bit WAV bytes** (`0x5e824c279b193b12`); **`0`** `.mul_add(` or `libm` calls across all `13` non-test `cav-audio/src/*.rs` modules | `0 ms` tick-stepped unaligned `Nearest` HRIR switch leaks **`-23.96 dB`** (`> -50 dB`, fails `SA-6`); `f32` callback-boundary accumulator run across all `10` `SA-7` callback/thread schedules fails both vs `f64` reference (`> 100 000` `f64` B, `> 1 000` WAV B) and across callback sizes (`> 10 000` `f64` B, `> 100` WAV B) |

## 4. Disagreements between plan, research note, and build (including question for the owner)

- **For the owner (`INTERP-E4` pre-registered wide-`Δ` bracket-mean miss, recorded in
  `plan/PROGRESS.md`):** §1 pre-registered two simultaneous ITD conditions for
  `HrtfInterpolation::TimeAligned` at midpoint `(el = 0°, az = 60°)` interpolated from
  `(60° - Δ/2, 60° + Δ/2)`: (1) tracking the arithmetic bracket mean `0.5 * (ITD(a) + ITD(b))` within
  `<= 1/8` sample (`<= 2.6 µs`) across all `Δ <= 120°`, and (2) staying within `<= 30.0 µs` of the
  measured `az = 60°` HRIR's ITD (`+584.6 µs` on `SADIE II D2`, `+610.7 µs` on `MIT KEMAR`). Those two
  targets contradict each other at wide `Δ`: horizontal head-diffraction ITD `ITD(θ) ≈ (3a/c) sin θ` is
  strictly concave on `(0°, 180°)`, so the chord average `0.5 * (ITD(60° - Δ/2) + ITD(60° + Δ/2))`
  collapses to `+501.3 µs` at `Δ = 60°` (`83.3 µs` too small) and `+275.4 µs` at `Δ = 120°` (`309.2 µs`
  too small — pulling a `60°` lateral source more than halfway toward the median plane!). Physically, a
  source at `az = 60°` should keep `az = 60°`'s diffraction ITD (`~+585 µs`), not the collapsed chord
  average, which is why `HrtfSet` uses Kuhn's (1977) spherical dipole `ITD_90 * dir.x` plus blended
  dataset residuals (`1.95 µs <= 2.6 µs` vs the bracket mean on the dataset's local `Δ = 10°` grid, and
  `<= 19.53 µs <= 30.0 µs` vs the actual measured `60°` HRIR across all `Δ <= 120°`). **Proposed
  replacement criterion for owner approval:** *"tracks the bracket-mean ITD within `<= 1/8` sample
  (`2.6 µs`) on the dataset's local grid (`Δ <= 10°`) and stays within `<= 30.0 µs` of the measured
  midpoint `ITD(60°)` across all `Δ <= 120°`"*. §1 is left untouched and §3.3 marks the wide-`Δ`
  bracket-mean sub-arm **FAILED** until the owner rules.
- **SADIE II Apache-2.0 verification & Zenodo record IDs (`10886409` vs `12092466`, `M-4`):**
  `docs/research/audio.md` §§8 and 11 marked SADIE II's top-level `LICENSE.txt` as *"verify before
  shipping"* and §Sources cited Zenodo record `12092466`. Querying Zenodo confirmed that `10886409`
  (version `2-1`, from which `D2_48K_24bit_256tap_FIR_SOFA.sofa` and `LICENSE.txt` were fetched) and
  `12092466` share the same Zenodo concept record `10886408` (*SADIE II Database*, University of York),
  carry verbatim Apache License, Version 2.0 (`Copyright 2018, University of York`), and have no
  upstream `NOTICE` file. `SADIE II D2` (`48 kHz`, `708` distinct directions, `200` taps) is embedded as
  the default `.cavhrtf` dataset with all Apache-2.0 §4(b) modifications documented in `SOURCE.md`, while
  `MIT KEMAR` `compact.zip` (`44.1 → 48 kHz`) is supported and audited through `scripts/hrtf_convert.py`.
- **Internal listener-frame ACN/N3D vs external AmbiX (`M-8`) & SOFA azimuth handedness:** AES69-2015
  SOFA and external AmbiX B-format use counter-clockwise azimuth (`+X` front, `+Y` left, `+Z` up, SN3D
  in AmbiX), whereas `audio_hrtf.py` and `cav-audio` use Cavendish's listener frame (`+X` right ear,
  `+Y` forward gaze, `+Z` up; clockwise azimuth from `+Y`) with orthonormal **N3D** normalisation
  (`ACN 1` = `+X`, `ACN 2` = `+Z`, `ACN 3` = `+Y`). `scripts/hrtf_convert.py` maps
  `az_cav = (-az_sofa) % 360.0`, and `ambisonics.rs` documents that `AmbisonicBus` is an internal
  listener-frame ACN/N3D bus (not external AmbiX B-format).
- **`DirectModel` `Copy` -> `Clone` (`M-9`) & eager off-callback construction (`I-4`):** `DirectModel`
  now owns `Option<Arc<HrtfSet>>` and therefore derives `Clone` rather than `Copy` (`DirectConfig`
  remains `Copy`). Both `DirectModel::try_with_hrtf` and `AudioRenderer::try_with_hrtf_and_ambisonics`
  decode the `HrtfSet`, compute cepstral minimum-phase taps, fit all supported `AmbisonicDecoder` orders
  and pre-allocate per-voice `HrirConvolver` buffers eagerly at construction (off the audio callback
  thread), returning `Err(AudioError::InvalidHrtfDataset)` rather than allocating or panicking inside
  `render_callback`.
- **`cav_core::spectrum::fft` vs `portable_radix2_fft` & test helper speedup:** `cav_core::spectrum::fft`
  calls platform `f64::sin_cos` (used only in `tests.rs`, including replacing the `O(N · taps)`
  time-domain low-pass in `estimate_rendered_itd_us` with exact linear-convolution FFT for fast `262 144`-sample
  test runs); non-test `crates/cav-audio/src/hrtf.rs` uses `portable_radix2_fft` built exclusively on
  `cav_core::trig::sin_cos_turns` (`+ - * /` only) so native and `wasm32` produce identical bits.

## 5. Calls worth a second look at merge

1. **Owner ruling on `INTERP-E4`'s wide-`Δ` bracket-mean wording (§4 & `plan/PROGRESS.md`):** Decide
   whether to restate `INTERP-E4`'s wide-`Δ` target against the physical midpoint `ITD(60°)` (`<= 30 µs`
   across `Δ <= 120°`, keeping `<= 2.6 µs` vs the bracket mean for local grid `Δ <= 10°`).
2. **Live `cav-app` default spatialiser remains `SpatialMode::WoodworthHeadShadow` until `TASK-S31-05`
   / `-07`:** `SpatialMode::Hrtf(HrtfInterpolation::TimeAligned)` is wired end-to-end in `DirectModel`,
   `AudioRenderer`, and `cav audio render --panning hrtf|hrtf-nearest [--hrtf <file.cavhrtf>]`;
   `cav-app`'s `R1` live feed keeps `WoodworthHeadShadow` by default until `R2`/`R3` quality-rung
   switching (`TASK-S31-05`, `-06`, `-07`) exposes the rung selector in the UI/console.
3. **Embedded asset size (`296 062` bytes):** `sadie2_d2_48k.cavhrtf` stores `366` deduplicated
   right-hemisphere directions (`708` distinct full-sphere directions) × `2` ears × `200` `i16` taps,
   keeping the binary footprint under `290 KiB` while retaining the full pre/post ringing of SADIE II's
   `256`-tap linear-phase FIRs.

## 6. Coordinator merge notes (left untouched on this branch per guardrails)

- **`xtask/floors.txt`:** `+4` `quick` unit tests in `crates/cav-audio/src/tests.rs`
  (`sa5_hrtf_white_noise_itd_ild_licence_and_controls_hold`,
  `hrtf_time_aligned_interpolation_eliminates_wide_angle_comb_filtering`,
  `sa5b_ambisonic_order3_vs_order1_itd_and_diffuse_bus_hold`,
  `sa6_and_sa7_hrtf_orbit_splatter_and_diffuse_bus_byte_identity_hold`; CLI assertions were added to
  existing `cli_prints_the_font_licence` and
  `cli_audio_render_writes_bit_identical_wav_responds_to_physics_and_refuses_bad_inputs`, `+0` slow,
  `+0` gpu).
- **`plan/tasks.yaml`:** mark `TASK-S31-04` `done` at merge time.
