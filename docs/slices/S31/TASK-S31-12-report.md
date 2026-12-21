# TASK-S31-12: Sonification of readings and events (`SA-19`)

Branch `task/TASK-S31-12`. Brief: `plan/tasks.yaml` `TASK-S31-12`; `docs/research/audio.md` §§6.1, 6.2 (`SA-19`), 7, 9.1, 9.2.

## 1. Pre-registration

`git log -- docs/slices/S31/TASK-S31-12-report.md` shows this section committed alone on
`task/TASK-S31-12` before any Rust source, UI data file, or other documentation file was created
or modified. No pass criterion, tolerance, or control arm below is altered after measuring.

| # | Property | Pass criterion | Control arm (must fail the same check) |
|---|---|---|---|
| SA-19-AUDIFY | **Audification by time compression `s` and bit-identical replay** | Given a sinusoidal reading line at frequency `f0` Hz sampled at `f_s_in` Hz and compressed by factor `s` at `48 000 Hz`, the audified waveform's dominant FFT peak lies within `1` FFT bin (`± df`, where `df = 48 000 / N_fft`) of `s * f0` across multiple `(f0, s)` pairs (e.g. `(0.15 Hz, 400x) -> 60 Hz`, `(0.20 Hz, 1 000x) -> 200 Hz`, `(0.25 Hz, 1 600x) -> 400 Hz`, `(0.40 Hz, 2 000x) -> 800 Hz`), with DC removed and samples bounded in `[-1.0, 1.0]`. Replaying across repeated runs and across arbitrary callback sizes (`1, 64, 128, 480, 1 000, 1 499`) through `BlockRing` yields `0` differing bytes (`fnv1a` identical) using portable bit-exact arithmetic (`+ - * / sqrt` and `cav_core::trig` only). | `SonificationControl::UniformToneControl`: emits a fixed uniform `440 Hz` tone independent of the input reading and `s`, failing `|f_peak - s * f0| <= df` on every `(f0, s)` pair with `s * f0 != 440 Hz`. |
| SA-19-EARCONS | **Discrete event earcons: bounded, click-free, spectrally distinct, sample-exact** | `EarconKind::{ShotTick, LockAcquired, ThresholdCrossing, Warning, ReadingUpdate}` triggered at explicit `sample_offset` values produce deterministic waveforms bounded in `[-1.0, 1.0]`, with smooth raised-cosine attack (`>= 5 ms`) and release (`>= 10 ms`) envelopes (`0.0` strictly before `sample_offset + SOFTWARE_LATENCY_SAMPLES` through `BlockRing`, non-zero onset at the exact sample offset, `0.0` after `duration_samples`, and click-free edge transitions with max sample-to-sample step matching continuous carrier slope), and mutually distinct dominant spectral peak frequencies across all five kinds. | An un-ramped step-gated burst (zero attack/release ramp) exhibits a step onset discontinuity above the smooth envelope bound, and a mis-timed / un-offset trigger emits non-zero energy prior to `sample_offset`. |
| SA-19-BUS-BADGE | **Dedicated separate bus, silence when disabled, and explicit badge (`cav-audio` & `cav-app`)** | `SonificationBus` renders on its own dedicated stereo bus (never routed through `AudioRenderer`, HRTF, occlusion, probe-field reverb, FDN, or infrasound acoustic-gravity coupling; physical world-bus bytes and engine readings remain bit-identical whether sonification is enabled or disabled). When disabled, `is_active() == false`, `badge() == None`, and output is strictly `0.0` (`0` non-zero samples). When active, `SonificationBus::badge()` returns `Some("sonification...")` (`"sonification (audification)"`, `"sonification (earcons)"`, or `"sonification"`), and `cav-app` surfaces the `"sonification"` badge in `header::warnings` and `panels::status_parts` without mutating `Engine::journal` or `SceneSpec`. | `SonificationControl::MixedIntoWorldWithoutBadgeControl`: mixes sonification directly into the physical world audio buffer and suppresses the `"sonification"` badge, failing both the world-bus bit-identity isolation check and the active badge presence check. |

## 2. Implementation & Results

### What was built

| Piece | Where |
|---|---|
| `sonification` module (`AudificationConfig`, `Audifier` with DC removal, peak normalisation, raised-cosine edge fades, and `Sinc16`/`Cubic` interpolation; `EarconKind`, `EarconEvent`, `EarconSynth` with `>= 5 ms` raised-cosine attack and `>= 10 ms` release; `SonificationSettings`, `SonificationBus` on `128`-frame `BlockRing`, `SonificationControl::{Normal, UniformToneControl, MixedIntoWorldWithoutBadgeControl}`, `A34` bounds) | `crates/cav-audio/src/sonification.rs`, `crates/cav-audio/src/lib.rs`, `docs/slices/S2.md` |
| Dedicated sonification bus isolation & controls on `AudioHost` (native `cpal` & `wasm32` `AudioWorklet` seams), `AudioCallbackWorker` final DAC mix, `header::warnings`, `panels::status_parts`, `Shell` `audio sonify …` commands, and `Scene/Audio` actions | `crates/cav-app/src/audio_scene.rs`, `crates/cav-app/src/audio/{native,web}.rs`, `crates/cav-app/src/header.rs`, `crates/cav-app/src/panels.rs`, `crates/cav-app/src/shell.rs`, `crates/cav-app/ui/actions.ron` |
| `SA-19` unit/integration tests and paired controls + shell/badge/journal isolation tests | `crates/cav-audio/src/tests.rs` (`sa19_sonification_audification_earcons_bus_isolation_and_controls`), `crates/cav-app/tests/shell.rs` (`s31_12_sonification_toggle_badges_and_journal_isolation`) |
| Architecture & extending docs + task tracking & quick tier floor (`2369 -> 2371`) | `docs/ARCHITECTURE.md`, `docs/extending/an-audio-stage.md`, `plan/tasks.yaml`, `xtask/floors.txt` |

### Measured `SA-19` Results (`48 000 Hz`, `N_FFT = 16 384`, `df = 2.930 Hz`)

| Check | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| Audification `(0.15 Hz, fs_in=2.0 Hz, s=400x)` | Peak bin `20` = `58.594 Hz` (expected `60.00 Hz`, error `1.406 Hz <= 2.930 Hz`) | Within `1` FFT bin of `s * f0` | `UniformToneControl`: bin `150` = `439.453 Hz` (error `379.453 Hz > 1` bin) |
| Audification `(0.20 Hz, fs_in=0.5 Hz, s=1000x)` | Peak bin `68` = `199.219 Hz` (expected `200.00 Hz`, error `0.781 Hz <= 2.930 Hz`) | Within `1` FFT bin of `s * f0` | `UniformToneControl`: bin `150` = `439.453 Hz` (error `239.453 Hz > 1` bin) |
| Audification `(0.25 Hz, fs_in=2.0 Hz, s=1600x)` | Peak bin `137` = `401.367 Hz` (expected `400.00 Hz`, error `1.367 Hz <= 2.930 Hz`) | Within `1` FFT bin of `s * f0` | `UniformToneControl`: bin `150` = `439.453 Hz` (error `39.453 Hz > 1` bin) |
| Audification `(0.40 Hz, fs_in=2.0 Hz, s=2000x)` | Peak bin `273` = `799.805 Hz` (expected `800.00 Hz`, error `0.195 Hz <= 2.930 Hz`) | Within `1` FFT bin of `s * f0` | `UniformToneControl`: bin `150` = `439.453 Hz` (error `360.547 Hz > 1` bin) |
| Determinism & callback sizes (`1, 64, 128, 480, 1000, 1499`) | `offline_1 = 0xf0ccf3ba4f2522ad`, `offline_2 = 0xf0ccf3ba4f2522ad`, `chunked = 0xf0ccf3ba4f2522ad` (`0` differing bytes) | Bit-identical across runs & callback sizes | Unordered/unbuffered state excluded by `BlockRing` |
| Discrete earcons (`offset = 500`, `BlockRing` onset `628`) | `ShotTick`: `1680` samp, onset `4.92e-7`, peak `1760.74 Hz`; `LockAcquired`: `6720` samp, onset `3.45e-8`, peak `987.30 Hz`; `ThresholdCrossing`: `3840` samp, onset `2.22e-7`, peak `1245.12 Hz`; `Warning`: `7920` samp, onset `3.32e-8`, peak `331.05 Hz`; `ReadingUpdate`: `2880` samp, onset `4.56e-8`, peak `524.41 Hz` | Bounded in `[-1, 1]`, exact sample offset (`0.0` before `628` and after duration), smooth edges, distinct spectra | `UnrampedStepControl`: onset step `> 0.05` (`> 10^5`× larger than ramped onset) |
| Bus isolation & badges (`cav-audio` & `cav-app`) | Disabled bus outputs all `0.0` (`badge() == None`); active bus surfaces `"sonification (...)"` in `SonificationBus`, `header::warnings`, and `status_part("sonification")`; physical world audio buffer unchanged; `Engine::journal` untouched (`baseline_journal_len` invariant) | Separate bus, `0` when off, `"sonification"` badge when active | `MixedIntoWorldWithoutBadgeControl`: `badge() == None`, `status_badge() == None`, and world buffer digest altered |

### Verification summary

- Pre-registration §1 commit SHA: `1480eb71f0600c6b225dbdd4c72b1b4d3a35442e` (`git diff 1480eb71..HEAD -- docs/slices/S31/TASK-S31-12-report.md` confirms §1 untouched).
- New quick tests (`+2`, `0` new `gpu_`/`slow_` tests): `cav-audio` (`sa19_sonification_audification_earcons_bus_isolation_and_controls`) and `cav-app` (`s31_12_sonification_toggle_badges_and_journal_isolation`); `xtask/floors.txt` updated `quick 2369 -> 2371`.
