# TASK-S21-32: Stars from a catalogue (`atmosphere.md` §5.3)

Branch `task/TASK-S21-32`. Brief: `plan/tasks.yaml` TASK-S21-32; `docs/research/atmosphere.md` §§2.2, 3.3, 4.4, 5.3, 8.5, 10; `docs/slices/S21/TASK-S21-20-report.md`; `docs/slices/S21/TASK-S21-26-report.md`; `docs/slices/S21/TASK-S21-30-report.md`; `docs/slices/S21/TASK-S21-31-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-32-report.md` shows this section committed on `task/TASK-S21-32` before any Rust, WGSL, or fixture file of `TASK-S21-32` was created or modified. No tolerance below may be weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `ST-1` | Public-domain Yale BSC5 catalogue, magnitude range, and irradiance law (`atmosphere.md` §5.3) | Embed public-domain **Yale Bright Star Catalogue (5th Revised Ed., Hoffleit & Warren 1991, NASA ADC / CDS V/50)** stars down to `V <= 6.0` (`5 080` stars, compact static binary `<= 200 KB`): **(a)** **Sirius** (`HR 2491`, `V = -1.46`) is the brightest star in the catalogue, and naked-eye stars down to `V = 6.0` are present; **(b)** magnitude-to-irradiance uses `E' = 10^(0.4 * (-m_v - 19.0 + 0.4)) W/m²` (discounted `0.4 mag` for simulated atmosphere), converted via `SOLAR_LUMINOUS_EFFICACY_LM_W = 93.7 lm/W` to `(unit-whites) · sr` (`π * (E' * 93.7 / unit_white_lux)`), matching the closed-form formula to `< 1e-12` relative across `m ∈ {-1.6, -1.46, 0.0, 3.0, 6.0}` | **(Control 1) Truncating at `V <= 4.0` or omitting the `+0.4` atmospheric discount:** misses faint naked-eye stars (`m ∈ (4.0, 6.0]`) or under-predicts TOA irradiance by `10^(-0.16) ≈ 30.8 %` (`> 5 %`) |
| `ST-2` | `B-V` colour temperature and Planckian linear sRGB chromaticity (`atmosphere.md` §5.3) | Convert `B-V` to effective temperature via Ballesteros (2012) `T_eff = 4600 * (1 / (0.92 * (B-V) + 1.7) + 1 / (0.92 * (B-V) + 0.62)) K`, integrate Planck `B(λ, T_eff)` against CIE 1931 2° CMFs (`380..=780 nm`) into linear sRGB, and normalise to unit photopic luminance (`LUMA · rgb == 1.0 ± 1e-5`): hot O/B/A stars (`B-V <= 0.0`, e.g. Spica `-0.23`, Rigel `-0.03`, Sirius `0.00`) have `B > R`, solar-type stars (`B-V ≈ 0.60`, e.g. Polaris) are near-neutral, and cool K/M stars (`B-V >= 1.5`, e.g. Aldebaran `1.54`, Betelgeuse `1.85`) have `R > B` | **(Control 2) Constant white `[1, 1, 1]` ignoring `B-V`:** fails colour separation (`B/R == 1.0` for both Rigel and Betelgeuse instead of `B/R > 1.2` vs `R/B > 1.5`) |
| `ST-3` | J2000 -> horizontal `(alt, az)` accuracy (`<= 0.05°`) for ten named stars (`plan/tasks.yaml`) | Transforming J2000 ICRS `(RA, Dec)` (applying BSC5 proper motion + Lieske 1979 precession to date + `SkyClock` GMST and geodetic site rotation) to local ENU `(east, north, up)` agrees within **`<= 0.05°`** (in `|Δalt|`, `|Δaz · cos(alt)|`, and great-circle angular separation) against an independent IAU 2006 / ERFA-grade reference (`astropy`-equivalent IAU P03 precession + IAU 2000B nutation + ERA + annual aberration) at `Site::BEECROFT` across multiple 2026 epochs for all ten named stars: **Sirius, Vega, Polaris, Betelgeuse, Rigel, Arcturus, Capella, Altair, Aldebaran, Spica** | **(Control 3) Omitting J2000-to-date precession:** raw J2000 vectors without precession at `2026` miss by `> 0.30°` (`> 0.05°`) |
| `ST-4` | Atmospheric extinction by `TransmittanceLut` (`atmosphere.md` §5.3) | Above the geometric horizon (`μ >= sin_horiz`), each star is attenuated by `TransmittanceLut` (`256 × 64` LUT); below the geometric horizon (`μ < sin_horiz`), `0.0`. At `Atmosphere::clear_50km()`, a star at **`5°`** elevation matches `TOA_flux * TransmittanceLut::sample(h0, sin(5°))` within **`<= 2.0 %`** on GPU (`resolve_scratch` sum) and is markedly dimmer and redder than at zenith (`90°`, `T_5° / T_90° < 0.4` in G and `B/R < 0.25`) | **`StarControl::NoTransmittance`:** bypassing `TransmittanceLut` leaves a star at `5°` elevation at `100 %` TOA flux (`> 3×` brighter than LUT-attenuated flux, failing the `5°` extinction check) |
| `ST-5` | Sub-pixel bilinear emitter splat rule: `<= 2 %` flux conservation across three magnitudes, zero pan flicker, and `330–390 %` rasterised control (`TASK-S21-20`, `atmosphere.md` §5.3) | Drawn via the **bilinear emitter splat rule** (`2 × 2` bilinear footprint, widening via `splat_footprint` when `max_flux > FRAMEBUFFER_CAP`): **(a)** on both CPU twin and GPU (`gpu_stars.rs`, `resolve_scratch` sum), integrated flux equals transmitted catalogue flux within **`<= 2.0 %`** at three magnitudes (`m ∈ {-1.46, 1.5, 4.5}`); **(b)** across a `128`-step `2 px` diagonal pan `(cx0 + t, cy0 + 0.6 t)`, flux variation `(max - min) / mean` is **`<= 2.0 %`** and degree-5 detrended bloom probe flicker at `3, 6, 12, 24 px` is **`<= 12.0 %`**; **(c)** super-bright pre-exposed stars (`> FRAMEBUFFER_CAP`) spread without `Rgba16Float` `inf`/`NaN` overflow and opaque foreground geometry (`depth > 0.0`) occludes stars cleanly (`0` bloom leak) | **`StarControl::RasterisedNoSplat`:** naive pixel-centre point-sampled rasterisation (`r = 0.31 px`) exhibits **`>= 300 %`** (`~330–390 %`) flux variation and flicker under the same `128`-step sub-pixel pan |
| `ST-6` | Dusk & night sky integration, data-look `0 B` invariance, `PR-M3`/`PR-M2a` ledger, and WGSL hygiene | **(a)** Wired into `Sky` and `Renderer` so `LookSpec::solar` (`--tod dusk|night`) automatically enables `Sky.stars` and applies sky-state `PreExposure`, rendering crisp stars alongside the Moon disc and twilight sky while `Sky::default()` stays unchanged (`stars.enabled == false`) for bare-sky parity tests; **(b)** `LookSpec::data()`, `LookSpec::default()`, and non-`Shaded` draw styles (`Flat`, `Wireframe`, `XRay`, `Paper`) allocate **`0 B`** of star GPU resources and emit byte-identical PNGs; `PR-M3` and `PR-M2a` (8 cycles) pass with `0`-byte leaks; **(c)** `sky_stars.wgsl` compiles under `naga`, passes `wgsl_grammar`, has zero `"glow"` identifiers and zero `textureSample` calls in compute/vertex shaders, uses zero pointer-keyed bind-group caches, and is registered in `xtask/src/web.rs` `WGSL_MODULES` | `LookSpec::data()` with stars configured on `Sky` emits identical bytes (`0` differing bytes) vs stars off; omitting `sky_stars.wgsl` from `WGSL_MODULES` fails `xtask`'s registry check |


## 2. What was built

- **Public-domain bright-star catalogue & photometry (`crates/cav-core/src/sky/stars.rs`, `crates/cav-core/src/sky/bsc5_stars.bin`, re-exported from `crates/cav-core/src/sky.rs`):**
  - Embedded `5 080` stars (`V <= 6.00`, sorted brightest-first starting with Sirius `HR 2491`, `V = -1.46`) from the public-domain **Yale Bright Star Catalogue (5th Revised Ed., Hoffleit & Warren 1991, NASA ADC / CDS V/50)** in a compact `142 240 B` (`138.9 KiB`) static binary (`bsc5_stars.bin`, using MK spectral type fallback for the `53` stars omitting `B-V`).
  - Implemented `star_irradiance_w_m2` (`E' = 10^(0.4 * (-m_v - 19.0 + 0.4)) W/m²`), `star_flux_uw_sr` (`π * E' * 93.7 / unit_white_lux`), Ballesteros (2012) `bv_to_temperature_k`, Planck `380..=780 nm` integration against Wyman–Sloan–Shirley (2013) CIE 1931 2° CMFs -> D65 linear sRGB normalised to unit photopic luminance (`LUMA · rgb == 1.0`), BSC5 proper motion propagation (`star_icrs_at_epoch`), Lieske (1979) J2000-to-date precession (`j2000_to_mean_of_date`), `star_local_position`, and `star_icrs_to_local_matrix`.
  - Generated IAU 2006 Capitaine P03 + nutation + ERA + annual aberration reference fixture `crates/cav-core/tests/fixtures/sky/stars_iau_ref.csv` via `scripts/stars_reference.py` (`astropy` was not installed in the local Python environment).
- **Sub-pixel bilinear star splat shader & pipelines (`crates/cav-render/src/sky_stars.wgsl`, `crates/cav-render/src/sky.rs`, `crates/cav-render/src/hdr.rs`, `xtask/src/web.rs`):**
  - Added `StarField`, `StarSpecimen`, `StarControl::{None, RasterisedNoSplat, NoTransmittance}`, `SkyStarsPipelines`, `SkyStarsState`, and `HdrSkyStarsContext`:
    1. `cs_star_splat` (`@workgroup_size(64)`): transforms star J2000 ICRS directions to local ENU via `StarUniform.icrs_to_local`, culls below `sin_horiz` and outside viewport frustum, evaluates exact perspective pixel solid angle `Ω_px = dA_tan * d_fwd^3`, attenuates via `TransmittanceLut` (`sample_transmittance_lut_raw`), applies `splat_footprint` for super-bright pre-exposed stars (`> FRAMEBUFFER_CAP`), culls foreground-occluded stars against `resolved_depth`, and writes `StarSplatInstance`s + indirect args.
    2. `vs_star_splat` / `fs_star_bloom`: additive bilinear `2×2` (or `fp_side + 1`) splat onto `1x Rgba16Float` `resolve_scratch` before `bloom.encode_filtered` (skipped when `bloom_strength == 0.0`).
    3. `vs_star_splat` / `fs_star_readd`: additive hardware-depth-tested (`CompareFunction::Equal` at `ndc_z = 0.0`) re-add onto `4x Rgba16Float` `scene_view`, preserving 4x-MSAA foreground silhouettes.
  - Zero pointer-keyed GPU bind-group caches, zero `textureSample` in compute/vertex shaders, zero `"glow"` identifiers, lazy `0 B` buffer allocation when `stars.enabled == false` / `LookSpec::data()` / non-`Shaded` draw styles, and registered `("sky_stars", &["tone.wgsl", "clouds_c1.wgsl", "sky.wgsl", "sky_stars.wgsl"])` in `xtask/src/web.rs` `WGSL_MODULES` (`24` modules).
- **Dusk & night solar wiring (`crates/cav-render/src/renderer.rs`):**
  - Updated `Renderer::draw_with_world_route` so `LookSpec::solar` (`--tod sunrise|midday|sunset|dusk|night`) enables `sg.sky.stars.enabled = true` and sets `sg.sky.exposure_scale = PreExposure::of(sky_light, sg.sky.photometry).scale()` (while keeping `Sky::default()` at `stars.enabled == false` so existing bare-sky parity tests remain untouched, and keeping `clouds_exposure = 1.0` when `look.solar.is_some()`).

## 3. CPU results (`cargo xtask quick`, `cav-core`, `cav-render`, `--no-run`)

All checks ran via `cargo-s25.ps1` after the final code edit (`$env:CAV_JOBS = "3"`, `$env:NEXTEST_TEST_THREADS = "3"`):
- `cargo fmt --all --check`, `fmt (oracle)`, `fmt (sampler)`: **passed**
- `cargo clippy --workspace --all-targets -- -D warnings`: **passed** (`0` warnings)
- Python `style_check` (`241` files) and `pyright`: **passed** (`0` errors, `0` warnings)
- `cargo test --no-run -p cav-render --test gpu_stars`: **compiled cleanly** (`2` GPU tests)
- `cargo xtask quick`: **`2 219 / 2 219` passed** (`406` skipped), including `every_library_crate_warns_of_missing_docs`, `only_the_seams_name_the_target`, `cav_core::sky::tests::st1..st3`, and `cav_render::sky::tests::st_*`.

Measured CPU telemetry:

| Check | Measured result | Gate / Control verified |
|---|---|---|
| `ST-1` BSC5 catalogue & irradiance | `5 080` stars (`142 240 B`), Sirius `HR 2491` `V = -1.46` brightest, reaches `V = 6.0`, `E'` formula exact (`< 1e-12` rel) | Dropping `+0.4` atmospheric discount under-predicts by `~30.8 % > 25 %` |
| `ST-2` `B-V` colour & Planckian sRGB | `LUMA · rgb == 1.0 ± 1e-5`; Spica/Rigel/Sirius `B > R`; Polaris near-neutral; Aldebaran/Betelgeuse `R > B` | Spectral colour separation verified |
| `ST-3` 10 named stars (`<= 0.05°`) | Worst angular separation across 4 epochs (`40` checks): **`0.00751°`** (`<= 0.05°`) | Omitting J2000 precession: **`0.3798°`** (`> 0.30°`) |
| `ST-4` & `ST-5` CPU twin & WGSL `naga` | `naga` valid; `128`-step pan var **`0.262 %`** (`<= 2 %`), probe flicker `<= 12 %`; `5°` LUT extinction `T_G = 0.112` (`<= 2 %` vs LUT) | `StarControl::RasterisedNoSplat`: **`320.3 %`** pan var (`>= 300 %`); `NoTransmittance`: `> 3×` brighter in G |

## 4. Test floor delta (`xtask/floors.txt` untouched)

Per orchestrator rules, `xtask/floors.txt` and `plan/tasks.yaml` were left untouched; deltas over baseline (`quick 2214`, `gpu 215`):
- **Quick tier (`+5` -> `2219`):**
  - `cav_core::sky::tests::st1_bright_star_catalogue_and_irradiance_law`
  - `cav_core::sky::tests::st2_bv_colour_temperature_and_planck_srgb`
  - `cav_core::sky::tests::st3_ten_named_stars_j2000_to_horizontal_within_0_05_deg`
  - `cav_render::sky::tests::st_stars_wgsl_validates_with_naga_and_matches_constants`
  - `cav_render::sky::tests::st_cpu_twin_star_splat_flux_pan_flicker_extinction_and_controls`
- **GPU tier (`+2` -> `217`, compiled with `--no-run` for coordinator execution):**
  - `gpu_st4_st5_star_splat_flux_pan_flicker_extinction_and_controls`
  - `gpu_st6_catalogue_dusk_night_solar_and_data_look_zero_vram`

## 5. Modified and created files

- Created:
  - `crates/cav-core/src/sky/bsc5_stars.bin`
  - `crates/cav-core/src/sky/stars.rs`
  - `crates/cav-core/tests/fixtures/sky/stars_iau_ref.csv`
  - `crates/cav-render/src/sky_stars.wgsl`
  - `crates/cav-render/tests/gpu_stars.rs`
  - `scripts/stars_reference.py`
  - `docs/slices/S21/TASK-S21-32-report.md` (§1 pre-registered at `7b2b8a5a`)
- Modified:
  - `crates/cav-core/src/sky.rs`, `crates/cav-core/src/sky/tests.rs`
  - `crates/cav-render/src/sky.rs`, `crates/cav-render/src/hdr.rs`, `crates/cav-render/src/renderer.rs`
  - `xtask/src/web.rs`

## 6. Coordinator GPU test command (GTX 1660 SUPER)

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-32 -Cmd "cargo test -p cav-render --test gpu_stars --test gpu_sky --test gpu_sky_discs --test gpu_twilight_and_night_sky --test gpu_memory_ledger -- --nocapture"
```
