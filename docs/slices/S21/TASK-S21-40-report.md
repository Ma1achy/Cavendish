# TASK-S21-40: The day against the tone curve, bloom and the lamps (`atmosphere.md` §8)

Branch `task/TASK-S21-40`. Brief: `plan/tasks.yaml` `TASK-S21-40`; `docs/research/atmosphere.md` §§2.3–2.4, 5.5, 8; `docs/research/bloom-and-post.md` §§1, 4.1, 6.

## 1. Pre-registered pass criteria (committed before any implementation code)

`git log -- docs/slices/S21/TASK-S21-40-report.md` shows this section committed on `task/TASK-S21-40`
before any Rust or WGSL file of `TASK-S21-40` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `DAY-1` | 24-hour sweep at 4 weathers (`Clear`, `FairWeatherCumulus`, `Hazy`, `Overcast`), finiteness, and `<= 0.1 EV` exposure continuity (`atmosphere.md` §§8.1–8.2) | Across a 24-hour UTC sweep (`289` steps at `5`-minute intervals `0..=1440` min at `Site::BEECROFT` on an equinox day `2026-03-21` spanning sun above `+30°`, civil/nautical/astronomical twilight, moonlit night, and moonless night) for all four weather presets (`Clear`, `FairWeatherCumulus`, `Hazy`, `Overcast`): **(a)** every CPU and GPU frame (pre-exposure, LUTs, `Rgba16Float` HDR target, metered `EV`, and 8-bit sRGB pixels) is finite (zero `NaN`, zero `Inf`), including `EV ∈ [0, +3]` sun-in-frame; **(b)** `PreExposure` tracks weather- and cloud-attenuated sky/sun/moon/night-sky horizontal illuminance continuously with zero horizon pops (`<= 0.35 EV/min`, `<= 1.75 EV` per `5`-min step); **(c)** with `AutoExposureSpec::Instant` on a shaded beauty scene (`sky + ground`), the metered residual exposure `EV_auto` from the 256-bin `log2` luminance histogram `50%..95%` window changes by **`<= 0.1 EV`** per `5` simulated minutes across the entire 24-hour sweep at all four weathers | **`PreExposureControl::Disabled` (`PreExposure::IDENTITY`):** disabling pre-exposure flushes the moonless night sky (`~1e-8 < 5.96e-8` `f16` subnormal floor) to exact `0.0` in `Rgba16Float`; **`HandoverControl::HardSwitchMinus18`:** a hard twilight-to-night switch at `-18°` produces a **`> 0.5 EV`** (`> 20%`) step across `-18°`, failing `<= 0.1 EV` continuity |
| `DAY-2` | Night exposure, moon-only night without lamps, and lamps at night metering the lit road with `< 5%` emitter rejection (`atmosphere.md` §§8.2–8.3, `bloom-and-post.md` §1.4) | **(a) Deterministic histogram meter:** the 256-bin integer `log2` luminance histogram (`cs_luminance_histogram`) matches the CPU `f32` twin (`meter_luminance_histogram`) identically across `1` and `6` workgroups and across repeated runs; an emitter covering `< 5%` (`1%..3%`) of pixels shifts the `50%..95%` target by **`< 0.01 EV`**; `AutoExposureSpec::Instant` gives bit-for-bit identical PNGs regardless of prior frames; `AutoExposureSpec::Adaptive` steps on a fixed `1/60 s` virtual `dt`. **(b) Moon-only night vs lamps at night (`gpu_day_sweep.rs`):** on a moon-only night (`SolarSpec::night()`, Moon `+38°`, no lamps in metering window), `PreExposure` + `AutoExposureSpec::Instant` keeps the Moon disc (`>= 240` codes) and night sky (`> 20` codes) visible; with a street lamp (`radiance = 40`, `< 5%` of pixels) lighting the road (`~5..20 lux`, `~2e-4..6e-4` unit-whites) in frame, the meter rejects the lamp core (`< 5%`) and meters the **lit road**, dropping `EV_auto` by **`>= 3.0 EV`** vs moon-only night so the lit road lands in mid-tones (`30..220` codes) while the unlit moonlit sky darkens (`<= 15` codes) | **`AutoExposureControl::GeometricMeanNoRejection`:** full-frame geometric mean without `50%..95%` percentile emitter rejection shifts target EV by **`>= 0.10 EV`** for a `2000`-radiance emitter at `1%` coverage (failing `< 0.01 EV`); **`PreExposureControl::Disabled`:** disabling pre-exposure flushes the moonless night sky to `0.0` in `Rgba16Float` |
| `DAY-3` | Fixed (deterministic, non-temporal) spatial dither at the 8-bit sRGB encode (`atmosphere.md` §8.4) | The final pass (`hdr.wgsl` + CPU twin) applies a **fixed** spatial `±0.5` LSB triangular-PDF hash dither (`[-0.5, +0.5)` LSB in sRGB code space, scalar across RGB so grey remains neutral) before hardware `Rgba8UnormSrgb` encoding. A sky gradient (CPU `f32` chain and GPU `gpu_day_sweep.rs` across day, moonlit night, and moonless night) reaches **`>= 64` distinct codes**, stays within `<= 1` sRGB code of the undithered display route (`T-HDR1`), and produces **bit-for-bit identical** RGBA8 / PNG bytes on every repeated frame (`frame_0 == frame_1 == frame_2`) | **`DitherControl::Temporal` (`HdrControl::TemporalDither`):** per-frame temporal dither causes consecutive renders of the exact same fixed scene and time to produce **different** PNG/RGBA8 bytes (`frame_0 != frame_1`); **`PreExposureControl::Disabled`:** without pre-exposure, moonlit/moonless sky gradients collapse to `<= 40` / `1` distinct codes |
| `DAY-4` | White balance as data (`WhiteBalanceSpec::None` or `SunZenith`) (`atmosphere.md` §2.4) | `WhiteBalanceSpec` (`None`, `SunZenith`) is data on `PostSpec` (`#[serde(default)]`, RON/JSON/Schema/`SceneSpec::edited` round-trip). `None` is identity `[1, 1, 1]`. `SunZenith` divides out the clear-sky solar-zenith noon illuminant (`Atmosphere::clear_50km()` at `90°` solar altitude, luminance-preserving), sending a neutral grey/white Lambertian surface at solar noon (`90°`) to neutral within **`<= 2` sRGB codes** (`max(R, G, B) - min(R, G, B) <= 2` on CPU twin and GPU) while keeping low sunset (`3.5°`) warm (`R > B + 20` codes) | **`WhiteBalanceSpec::None`:** at solar noon (`90°`), a neutral white/grey surface stays tinted by the un-balanced zenith illuminant (`max(R, G, B) - min(R, G, B) >= 4` sRGB codes, failing `<= 2` codes) |
| `DAY-5` | Scotopic Purkinje/rod-vision option (`ScotopicSpec`), `data` look invariance (`0 B` VRAM), and WGSL hygiene (`atmosphere.md` §§5.5, 8.5) | `ScotopicSpec` (`Off`, `BlueShift`) and `AutoExposureSpec` (`Off`, `Instant`, `Adaptive`) are data on `PostSpec`, with `#[schemars(extend("x-unit" = ...))]` on every numeric field of `LookSpec` / `PostSpec` / `WhiteBalanceSpec` / `ScotopicSpec`, `SceneSpec::edited` round-trip, `fields_without_a_unit` empty, and `every_schema_field_has_a_widget` passing. `ScotopicSpec::BlueShift` drives `ExposureUniform.night = 1.0`, shifting dark scenes (`< 3.0 cd/m²`, e.g. moonlit/moonless night) toward luminance-preserving bluish rod vision (`B > R` on grey) while leaving bright daylight (`>= 3.0 cd/m²`) unchanged (`<= 1` code vs `Off`). `LookSpec::data()` refuses any `post` with `LookError::PostOnDataLook`, allocates **`0 B`** of HDR/bloom/auto-exposure VRAM, uses **zero pointer-keyed GPU bind-group caches**, keeps data-look PNGs byte-identical with `solar`/`weather`/`post` set, passes `PR-M2a` / `PR-M3`, and keeps `naga`, `wgsl_grammar`, and `WGSL_MODULES` (`xtask/src/web.rs`) green | **`LookControl::AcceptPostOnDataLook` / `HdrControl::BypassDataRefusal`:** mutates data-look PNG bytes and/or allocates non-zero HDR VRAM on data looks |

---

## 2. Implementation summary

- **Photometry, histogram meter, white balance, and CPU dither twin** ([crates/cav-core/src/photometry.rs](crates/cav-core/src/photometry.rs), [crates/cav-core/src/photometry/chain.rs](crates/cav-core/src/photometry/chain.rs), [crates/cav-core/src/atmosphere.rs](crates/cav-core/src/atmosphere.rs), [crates/cav-core/src/clouds.rs](crates/cav-core/src/clouds.rs)):
  - Added `sun_zenith_white_balance`, `histogram_bin`, `histogram_bin_log2`, `reduce_luminance_histogram` (`50%..95%` percentile window vs `GeometricMeanNoRejection` control), `adaptive_ev_step` (`1/60 s` virtual `dt`), `dither_offset_lsb`, `dither_srgb_to_linear`, and `to_code_dithered` (`±0.45` LSB triangular-PDF spatial hash vs `Temporal` control).
  - Added `MultiScatteringLut::sky_hemispherical_illuminance` and `SkyViewLut::sky_diffuse_irradiance_unit_whites` for physical zenith + 24-hour diffuse/direct illuminance integration.
  - Capped the C1/C2 cloud night ambient floor in pre-exposed space (`<= 0.06` unit whites) with smooth twilight transitions so night `PreExposure` never overflows `f16` on `FairWeatherCumulus` and `Overcast`.
- **Look data schema** ([crates/cav-sim/src/look.rs](crates/cav-sim/src/look.rs)):
  - Added `WhiteBalanceSpec` (`None`, `SunZenith`), `ScotopicSpec` (`Off`, `BlueShift`), and `AutoExposureSpec` (`Off`, `Instant`, `Adaptive`) on `PostSpec` (`#[serde(default)]`, RON/JSON/Schema/`SceneSpec::edited` round-trip, `#[schemars(extend("x-unit" = ...))]`, registered in `LookSpec::layers()` and refused on `LookSpec::data()` with `LookError::PostOnDataLook`).
- **GPU auto-exposure, final-pass white balance & fixed dither, photometric `Daylight`, and `Renderer` wiring** ([crates/cav-render/src/auto_exposure.wgsl](crates/cav-render/src/auto_exposure.wgsl), [crates/cav-render/src/auto_exposure.rs](crates/cav-render/src/auto_exposure.rs), [crates/cav-render/src/hdr.wgsl](crates/cav-render/src/hdr.wgsl), [crates/cav-render/src/hdr.rs](crates/cav-render/src/hdr.rs), [crates/cav-render/src/daylight.rs](crates/cav-render/src/daylight.rs), [crates/cav-render/src/world.rs](crates/cav-render/src/world.rs), [crates/cav-render/src/world_render.wgsl](crates/cav-render/src/world_render.wgsl), [crates/cav-render/src/renderer.rs](crates/cav-render/src/renderer.rs), [xtask/src/web.rs](xtask/src/web.rs)):
  - Implemented GPU `cs_luminance_clear`, `cs_luminance_histogram` (grid-stride + workgroup shared atomics, keyed by monotonic `u64` `source_id` with zero pointer-keyed caches), and `cs_luminance_reduce`.
  - Updated `HdrFinalUniform` (`64 B`) and `hdr.wgsl` (`@binding(4) auto_expo`, `wb` diagonal multiply, and `hdr_dither_to_linear`).
  - Wired `Daylight::from_solar_photometric`, `Daylight::noon_zenith_illuminant`, `Daylight::sun_zenith_white_balance`, `WorldGpu::set_pre_exposure` (scaling uploaded `glow_palette` + `light_irradiance` via `w.forward.w`), `Sky::exposure_scale`, and `HazeParams::sigma_s` pre-exposure inside `Renderer`.
  - Created GPU integration suite [crates/cav-render/tests/gpu_day_sweep.rs](crates/cav-render/tests/gpu_day_sweep.rs) (`gpu_day1`..`gpu_day5`).

---

## 3. CPU measurements & verification (executed on `task/TASK-S21-40`)

- **Pre-registration commit SHA (`§1` only):** `291bbfd1d36b64b0cf3f591e65515f4d0f2f6a9c`
- **`cargo fmt --all`:** passed (clean).
- **`cargo clippy --workspace --all-targets -- -D warnings`:** passed (`0` warnings, `0` errors).
- **`cargo test --no-run -p cav-render --test gpu_day_sweep`:** compiled cleanly (`0` warnings, `0` errors).
- **`cargo xtask quick` (`CAV_JOBS=3`, `NEXTEST_TEST_THREADS=3`):** **2220 tests run: 2220 passed** (10 slow skipped, 409 gpu skipped; includes `cav-app::shell::every_schema_field_has_a_widget`, `auto_exposure::tests::auto_exposure_wgsl_validates_in_naga`, `photometry::tests::s21_40_*`, `daylight::tests::s21_40_*`, `hdr::tests::s21_40_*`).
- **Measured CPU photometric white-balance numbers (`daylight::tests::s21_40_photometric_24h_four_weathers_smooth_and_zenith_wb_neutral`):**
  - Clear `90°` solar zenith illuminant: `[1.0655332, 1.0181196, 0.97844267]`
  - `WhiteBalanceSpec::SunZenith` gain: `[0.9622742, 1.0070871, 1.0479256]`
  - Neutral `0.6`-albedo surface at `90°`: `WhiteBalanceSpec::None` = `[203, 199, 195]` (`8` codes spread `>= 4`); `WhiteBalanceSpec::SunZenith` = `[200, 200, 200]` (`0` codes spread `<= 2`).

---

## 4. Test floor deltas (`xtask/floors.txt` left untouched for coordinator)

- `quick`: `2214` -> `2220` (`+6` new quick tests)
- `gpu`: `215` -> `220` (`+5` new GPU tests in `crates/cav-render/tests/gpu_day_sweep.rs`)

---

## 5. Pending GPU verification (for coordinator / GPU host)

GPU tests were compile-verified (`--no-run`) and not executed on this host. Run on the GPU PC:

```powershell
cargo test -p cav-render --test gpu_day_sweep
```
