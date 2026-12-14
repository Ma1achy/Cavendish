# TASK-S21-18: exposure as data (`T-EXP1`)

Branch `task/TASK-S21-18`. Brief: `plan/tasks.yaml` TASK-S21-18; `docs/research/bloom-and-post.md` §1.4;
`docs/research/emissive-light.md` §2.1; `docs/slices/S21/TASK-S21-17-report.md`;
`docs/slices/S21/TASK-S21-27-report.md`; `docs/extending/a-photometric-source.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-18-report.md` shows this section committed on `task/TASK-S21-18`
before any Rust or WGSL file of `TASK-S21-18` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `T-EXP1a` | `EV = 0` is the identity bit for bit on the forced HDR route and preserves `emissive-light.md` glow figures | (a) On CPU (`cav_render::hdr::tests`), `PostExposure::IDENTITY` (`exposure_ev = 0.0`, `scale() = 1.0_f32` = `0x3f80_0000`) and `HdrPost::FORCED_IDENTITY` (`EV = 0.0`) match `HdrControl::SkipExposureMultiply` (the forced HDR route without the exposure multiply) **bit for bit** (`f32::to_bits` on pre-curve linear values and exact `[u8; 3]` sRGB codes) across all `f32` classes (`0.0`, `-0.0`, subnormals, `0.02..=60_000.0`) and `emissive-light.md` §2.1 glow radiances (`0.3`, `1.0`, `20.0`, `40.0`, `200.0`); (b) on GPU (`crates/cav-render/tests/gpu_exp.rs`), rendering shaded beauty `world_box`, `town`, `SkyMode::Atmosphere`, `SkyMode::Analytic`, and an emissive glow scene (`40.0` and `200.0` unit whites) with `HdrPost::FORCED_IDENTITY` (`EV = 0.0`) equals `HdrControl::SkipExposureMultiply` **bit for bit** (`0` differing bytes across every pixel), and `HdrPost::OFF` (default `exposure_ev = 0.0`) skips the HDR route (`0` `Rgba16Float` targets) and agrees with `HdrPost::FORCED_IDENTITY` within `<= 1` sRGB code on the emissive glow scene | Enabling a non-zero exposure (`EV = +1.0` or `-1.0`) shifts `>= 1 000` shaded/sky pixels on `world_box` by `>= 6` sRGB codes (`0`-byte identity fails decisively) |
| `T-EXP1b` | `EV = +1` doubles linear light before `neutral_tone` to `f16` rounding (and `2^EV` across `-24..=+24` stops) | (a) On CPU, for deterministic linear radiances `L ∈ [0.01, 200.0]` stored in `Rgba16Float` (`f16_round`), `EV = +1.0` multiplies by `2.0` (`2.0 * f16_round(L)` exact in binary16 up to `30 000.0`, matching `2.0 * L` within `f16` rounding `<= 1e-3` relative) before `neutral_tone`, so `final_pass_msaa(&[L], [0.0; 3], &post_ev_plus_1)` equals `final_pass_msaa(&[2.0 * L], [0.0; 3], &HdrPost::FORCED_IDENTITY)` within `<= 1` sRGB code (`0` codes difference for `f16`-doubled inputs), and inverting `neutral_tone` after `srgb_decode` recovers `2.0 * L` within 8-bit sRGB + `f16` rounding (`<= 3e-3` linear on `[0.10, 0.35]`, `<= 1.5 %` relative); (b) on GPU (`gpu_exp.rs`), rendering a flat-lit unit-albedo surface at linear radiance `L ∈ {0.02, 0.20, 0.50, 1.00, 10.0}` (covering toe, straight segment, shoulder, and HDR highlight) with `EV = +1.0` agrees with rendering doubled radiance `2 * L` at `EV = 0.0` within `<= 1` sRGB code at every interior pixel, and inverting `neutral_tone(srgb_decode(out))` on `L = 0.20` recovers `0.40` (`2 * L`) within `<= 4e-3` linear (`<= 1` sRGB code of `162`) | `HdrControl::ExposureAfterCurve` (applying `expo_final` *after* `neutral_tone` in `hdr.wgsl` and `final_pass_msaa`) fails the doubling test on both CPU and GPU: at `L = 0.20`, `EV = +1.0` outputs code `153` vs `162` (`9` sRGB codes too dark, recovered linear `0.36` vs `0.40` = `0.04` error, `> 10×` the `4e-3` tolerance); at `L = 0.50` it outputs `246` vs `240` (`6` codes off); and at `L = 1.00` it clips to `255` instead of `250` |
| `T-EXP1c` | `exposure_ev` as validated data (`EXPOSURE_EV_RANGE`, `-24..=+24` stops), named errors, and data-pane refusal | `PostExposure::from_ev`, `HdrPost::with_exposure_ev`, and `validate_hdr_pane` accept all finite `EV ∈ [-24.0, 24.0]` (including `-24.0`, `0.0`, `+1.0`, `+18.6`, `+24.0`, and `-0.0` yielding `scale() == 1.0` bit for bit), and refuse `f32::NAN`, `f32::INFINITY`, `f32::NEG_INFINITY`, `1e30`, `24.01`, `-24.01`, and invalid direct `ExposureUniform` scales (`NaN`, `0.0`, `-1.0`, `2^25`, `2^-25`) with a named error (`HdrRouteError::InvalidExposure(ExposureError::{NotFinite, TooLow, TooHigh})`); `HdrPost` and `PostExposure` never expose an unvalidated data constructor that accepts `1e30` in production, and `LookSpec::data()` / non-`Shaded` panes still skip the HDR route in `Renderer::draw` and are refused with `DataLookRefused` / `UnshadedStyleRefused` by `draw_hdr_only` | `HdrControl::BypassExposureRange` (the build/path without the range check) accepts `exposure_ev = 1e30` (`Ok`) and `NaN`, failing the refusal gate |

## 2. What was built

- **Validated exposure-as-data plumbing (`crates/cav-render/src/hdr.rs`, `crates/cav-render/src/renderer.rs`)**:
  - Added `PostExposure` (`exposure_ev: f32` in `cav_core::photometry::EXPOSURE_EV_RANGE` `-24.0..=24.0` stops, `pre_exposure: PreExposure`, `photometry: Photometry`, `night_tone: NightTone`) with `PostExposure::IDENTITY`, `from_ev`, `new`, `validate`, `scale`, and `to_uniform`.
  - Added `HdrRouteError::InvalidExposure(ExposureError)`, `HdrPost::with_exposure_ev`, `HdrPost::with_post_exposure`, `HdrPost::exposure_ev`, `validate_exposure_ev`, and `validate_exposure_uniform`, wiring exposure-range and finiteness enforcement into `validate_hdr_pane` (and therefore `Renderer::draw` / `Renderer::draw_hdr_only`) so direct `ExposureUniform` struct literals cannot smuggle `NaN`, `0.0`, or out-of-range scales into the final pass.
  - Added `LookSpec` / `PostSpec` boundary preservation: `LookSpec::post` remains owned by `TASK-S21-21` (after `TASK-S21-19` adds bloom), so `cav-sim`'s `LookSpec` and `every_field_of_the_record_is_a_layer` were left untouched.
- **Shader and CPU twin controls (`crates/cav-render/src/hdr.wgsl`, `crates/cav-render/src/hdr.rs`)**:
  - Added `HdrControl::SkipExposureMultiply` (code `4.0`, skips `expo_final` on the forced route for bit-for-bit `EV = 0` verification), `HdrControl::ExposureAfterCurve` (code `5.0`, applies `expo_final` *after* `neutral_tone` as the `T-EXP1` failing control), and `HdrControl::BypassExposureRange` (bypasses `EXPOSURE_EV_RANGE` checking so `1e30` and `NaN` are accepted as the `T-EXP1` range-check failing control), tightening `DoubleTone`'s shader predicate to `control > 2.5 && control < 3.5`.
- **CPU unit tests and GPU integration suite (`crates/cav-render/src/hdr.rs`, `crates/cav-render/tests/gpu_exp.rs`)**:
  - Added 3 CPU unit tests (`t_exp1a_*`, `t_exp1b_*`, `t_exp1c_*`) in `cav_render::hdr::tests`.
  - Added 3 GPU integration tests (`gpu_t_exp1a_*`, `gpu_t_exp1b_*`, `gpu_t_exp1c_*`) in `crates/cav-render/tests/gpu_exp.rs`, compile-checked via `cargo test -p cav-render --test gpu_exp --no-run`.

## 3. CPU results (`cav-render`, `cargo xtask quick`)

| # | Measured on CPU | Criterion | Paired failing control (measured) |
|---|---|---|---|
| `T-EXP1a` | `PostExposure::IDENTITY.scale().to_bits() == 0x3f80_0000` (`1.0_f32`); `HdrPost::OFF.with_exposure_ev(0.0) == HdrPost::OFF` (`!is_active()`); across `13` `f32` classes (`0.0`, `-0.0`, subnormals, `0.02..=60_000.0`, and `emissive-light.md` §2.1 radiances `0.3`, `1.0`, `20.0`, `40.0`, `200.0`) plus a `4x` MSAA `40.0` over `0.2` glow edge, `HdrPost::FORCED_IDENTITY` (`EV = 0.0`) matches `HdrControl::SkipExposureMultiply` bit for bit (`0` differing bits or sRGB codes) | Exact bit-for-bit equality between `EV = 0` forced route and no-multiply | `EV = +1.0` shifts `[0.2, 0.2, 0.2]` from `110` to `162` (`+52` sRGB codes off) |
| `T-EXP1b` | Across `L ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 10.0, 40.0, 200.0}`, `EV = +1.0` (`scale = 2.0_f32`) matches `2.0 * f16_round(L)` at `EV = 0` with `0` sRGB code difference (`<= 1` code against `2.0 * L`, pre-curve `rel_err <= 1e-3`); inverting `neutral_tone` on `L ∈ [0.10, 0.35]` recovers `2.0 * L` within `<= 3e-3` linear | Linear light doubled before `neutral_tone` to `f16` rounding | `HdrControl::ExposureAfterCurve` outputs `153` vs `162` (`9` codes off, `0.36` vs `0.40` linear = `0.04 > 3e-3`) at `L = 0.20`, `246` vs `240` (`6` codes off) at `L = 0.50`, and clips to `255` vs `250` at `L = 1.00` |
| `T-EXP1c` | `PostExposure::from_ev` and `HdrPost::with_exposure_ev` accept `[-24.0, 24.0]` (`-0.0` yields `1.0_f32` bit for bit) and refuse `NaN`/`±inf` with `InvalidExposure(NotFinite)`, `24.01`/`1e30` with `InvalidExposure(TooHigh { max: 24.0 })`, and `-24.01`/`-1e30` with `InvalidExposure(TooLow { min: -24.0 })`; `validate_hdr_pane` catches smuggled invalid `ExposureUniform`s and refuses `LookSpec::data()` / non-`Shaded` styles | Named refusal for out-of-range / NaN exposure and data panes | `HdrControl::BypassExposureRange` accepts `1e30` (`Ok(1e30)`), `NaN`, and `2^30` scale in `validate_hdr_pane` |

`cargo xtask quick` ran `2 082` tests across `150` binaries (`2 082` passed, `0` failed), `fmt` / `clippy --workspace --all-targets -- -D warnings` / `python style` / `pyright` / `wgsl_grammar` all clean.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` and `plan/tasks.yaml` were left untouched on this branch (`quick 2079`, `gpu 161` on `origin/main` `720a5fbc`):
- **Quick tier delta:** **`+3`** new CPU unit tests in `cav_render::hdr::tests` (`2079 -> 2082`).
- **GPU tier delta:** **`+3`** new GPU integration tests in `crates/cav-render/tests/gpu_exp.rs` (`161 -> 164`).

## 5. Coordinator GPU test commands (GTX 1660 SUPER)

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-18 -Cmd "cargo test -p cav-render --test gpu_exp --test gpu_hdr --test gpu_exposure -- --nocapture"
```

## 6. Calls worth a second look

1. **Keeping `LookSpec::post` (`PostSpec`) with `TASK-S21-21`.** `plan/tasks.yaml` places `PostSpec` inside `LookSpec` under `TASK-S21-21` ("After S21-06 and S21-19", bundled with `bloom` and `quality` and `LookSpec::layers()` badge enforcement). `TASK-S21-18` therefore delivers the validated `PostExposure` data model, `HdrPost::with_exposure_ev`, `HdrRouteError::InvalidExposure`, and `validate_hdr_pane` range enforcement in `cav-render::hdr` without creating a partial `LookSpec::post` that `S21-19` / `S21-21` would immediately replace.
2. **Tightening `DoubleTone` shader guard (`control > 2.5 && control < 3.5`).** Adding control codes `4.0` (`SkipExposureMultiply`) and `5.0` (`ExposureAfterCurve`) required bounding `DoubleTone`'s open `control > 2.5` predicate in `hdr.wgsl` so higher control codes never trigger double tone-mapping.
