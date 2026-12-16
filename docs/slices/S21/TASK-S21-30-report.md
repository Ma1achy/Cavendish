# TASK-S21-30: Sun and Moon discs (`atmosphere.md` §§5.1, 5.2)

Branch `task/TASK-S21-30`. Brief: `plan/tasks.yaml` TASK-S21-30; `docs/research/atmosphere.md` §§2.2, 3.4, 4.4, 5.1, 5.2, 8.2, 8.5, 10, 11.5; `docs/slices/S21/TASK-S21-20-report.md`; `docs/slices/S21/TASK-S21-26-report.md`; `docs/slices/S21/TASK-S21-27-report.md`; `docs/slices/S21/TASK-S21-28-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-30-report.md` shows this section committed on `task/TASK-S21-30` before any Rust or WGSL file of `TASK-S21-30` was created or modified. No tolerance below may be weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `SD-1` | Analytic circle-quad pixel coverage, integrated flux conservation, and zero sub-pixel pan flicker (`atmosphere.md` §5.1; `TASK-S21-20`) | Across a `128`-step `2 px` diagonal pan (`t = 2 s / 128`, `(cx0 + t, cy0 + 0.6 t)`) of a disc from sub-pixel (`0.05..5.85 px`) to resolved (`6.22..16.0 px`): **(a)** unattenuated integrated disc flux equals `(π / Ω) × Ω` (`π` unit-white·sr, or `(π / Ω) × area_px` pixel-whites) within **`<= 1.0 %`** for both uniform and limb-darkened discs; **(b)** sub-pixel pan flux variation `(max - min) / mean` is **`<= 1.0 %`** across all sides `0.05..16.0 px`, and degree-5 detrended bloom probe flicker at `3, 6, 12, 24 px` is **`<= 12.0 %`**; **(c)** super-bright flux above `FRAMEBUFFER_CAP` (`60 000`) spreads via `splat_footprint` without `Rgba16Float` `inf`/`NaN` overflow while the framebuffer core stays hue-capped at `<= 60 000` across EV `0..+3` | **`DiscControl::RasterisedNoSplat`:** point-sampled rasterised disc without analytic coverage or `S21-20` splat rule flickers by **`>= 300 %`** (`~330–460 %`) under sub-pixel pan |
| `SD-2` | Three-channel solar limb darkening table, centre/mean measurement, framebuffer cap, and transmittance dimming (`atmosphere.md` §§2.2, 4.4, 5.1, 8.2) | **(a)** Neckel & Labs (1994) P5 polynomial tabulated as a `65`-knot 3-channel table (`(680, 550, 440) nm`, nonzero edge), normalised per channel so its exact disc integral equals `1.0` to `< 1e-4`; **(b)** measure `centre / mean` for the chosen polynomial across `(R, G, B)` (replacing the `1.25` Neckel `u = 1` placeholder) and verify `FRAMEBUFFER_CAP` (`6.0e4`) against the measured centre radiance so EV `0..+3` stays finite while uncapped flux routes to bloom; **(c)** dimmed by the `256 × 64` `TransmittanceLut` along the view ray (`B / R < 0.05` red sunset disc at `2°` solar elevation; `0.0` below the geometric Earth horizon) | **`DiscControl::NoLimbDarkening`:** disabling limb darkening yields `centre / mean == 1.0` in all three channels; omitting `TransmittanceLut` dimming leaves `B / R > 0.5` at `2°` elevation |
| `SD-3` | Moon phase from elongation, Hapke–Lommel–Seeliger BRDF, ROLO scale (`<= 10 %`), crescent earthshine (`<= 20 %`), and Moon as second directional light (`atmosphere.md` §§2.2, 3.4, 5.2) | **(a)** Full-Moon disc scale anchored to Kieffer & Stone (2005) ROLO disk-equivalent reflectance (`A_550 = 0.12`) narrows the note's `33 %` two-route gap against corrected Hillaire (`0.26 lx / Ω_M`) to **`<= 10 %`**; **(b)** Moon phase from `SkyClock`'s `elongation_rad` (`φ = π − elongation`) with Jensen (2001) §4.2 Hapke–Lommel–Seeliger BRDF (`g = 0.6`, `t = 0.1`, spectral ramp `70 %` at `340 nm` to `135 %` at `740 nm`) gives zero limb darkening at full Moon (`edge / centre >= 0.99`) and monotonic crescent phase; **(c)** crescent earthshine (`φ ∈ [120°, 165°]`) agrees with Jensen Eq. 1 within **`<= 20 %`**; **(d)** the Moon acts as a second directional light in `SkyViewLut` and `AerialPerspectiveLut`, scattering moonlight through the atmosphere | Keeping Hillaire's `7.11e-5 sr` unattenuated gap leaves **`~33 % > 10 %`**; disabling earthshine gives `0.0` dark-side radiance (`100 %` error `> 20 %`); disabling Moon atmosphere light drops moonlit sky (`Sun < -18°`, `Full Moon` up) to `0.0` |
| `SD-4` | `sun_glare` strength, data-look invariance, `0 B` VRAM, WGSL hygiene, and sun-in-frame picture (`atmosphere.md` §§5.1, 8.2, 8.5, 11.5) | **(a)** `BloomSpec::sun_glare` (default `0.003`, one tenth of `0.03`) independently scales the Sun disc's bloom via `S21-20`'s splat rule without changing lamp bloom (`0.03`), and round-trips through JSON, RON, and `JsonSchema` (`x-unit = "1"`); **(b)** `LookSpec::data()` and non-`Shaded` draw styles draw no discs and allocate `0 B` of sky/splat GPU resources (byte-identical PNGs), `PR-M3` / `PR-M2a` ledger checks hold exact (`0` leak over 8 cycles), and all WGSL modules compile in `naga`, pass `wgsl_grammar`, and are registered in `xtask/src/web.rs` `WGSL_MODULES`; **(c)** coordinator render command produces a `1920 × 1080` picture with the Sun in frame (`sun_glare = 0.003` vs `0.03`) for owner selection | Raising `sun_glare` to `0.03` increases solar bloom halo radiance `~10×` over `0.003`; omitting a new `.wgsl` file from `WGSL_MODULES` fails `xtask`'s WGSL registry check |


## 2. What was built

- **Analytic Sun & Moon disc photometry and coverage (`crates/cav-core/src/sky/disc.rs`, exported via `crates/cav-core/src/sky.rs`):**
  - Exact 2-D Green's-theorem circle–quad coverage and overlap centroid (`circle_quad_coverage_and_centroid`, `circle_quad_coverage`) projecting each pixel corner quadrilateral onto the disc's tangent plane and integrating signed triangle/arc moments around the unit disc boundary, giving zero sub-pixel pan flicker across `0.05..16.0 px`.
  - Neckel & Labs (1994) P5 5th-order solar limb-darkening polynomial tabulated at `65` knots `μ = i / 64` across `(680, 550, 440)` nm (`LimbDarkeningTable::neckel_labs_p5`, nonzero edge, unit disc mean), paired with a 65-knot radial flux potential `H(r²) = (0.5 / r²) ∫₀^{r²} f(√(1 − τ)) dτ` (`radial_flux_table`, `circle_quad_limb_coverage`) so integrated limb-darkened pixel flux equals `(π / Ω) × Ω = π` unit-white·sr to `< 1 %` from `0.05 px` to `32 px` without limb-slope Jensen quadrature bias.
  - Kieffer & Stone (2005) ROLO Full-Moon reflectance (`A_550 = 0.12`, spectral ramp `70 %` at `340 nm` to `135 %` at `740 nm`), Jensen (2001) §4.2 Hapke–Lommel–Seeliger lunar BRDF (`g = 0.6`, `t = 0.1`, analytical `lommel_seeliger_phase_integral`), Jensen Eq. 1 crescent earthshine (`0.19 · 0.5 · Φ_LS(π − φ)`), and `moon_atmosphere_irradiance_over_sun` for driving atmospheric scattering.
- **Moon as second directional light in atmosphere LUTs (`crates/cav-core/src/atmosphere.rs`, `crates/cav-render/src/atmosphere.rs`, `crates/cav-render/src/atmosphere.wgsl`):**
  - Added `build_with_lights` on `SkyViewLut`, `AerialPerspectiveLut`, and `AtmosphereLuts` (plus `AtmosphereGpu::rebuild_timed_with_lights` and `AtmosphereUniform` grown to `208 B` / `13 × 16 B`) evaluating lunar Rayleigh/Mie single scattering and directional multiple-scattering contributions alongside the Sun in `cs_sky_view` and `cs_aerial`.
  - Added astronomical twilight fade (`μ_s ∈ [-0.31, -0.20]`) in `MultiScatteringLut::sample_raw` and `lookup_multiscatter` so moonless astronomical night (`Sun < -18°`) falls cleanly to exact `0.0` while `>= -11.5°` (including `-3°` LUT parity tests) stays bit-identical.
- **Sky pass, transmittance dimming, and bloom splat/re-add (`crates/cav-render/src/sky.rs`, `sky.wgsl`, `sky_disc_splat.wgsl`, `hdr.rs`, `renderer.rs`, `xtask/src/web.rs`):**
  - Extended `Sky`, `MoonDisc`, `DiscControl`, and `SkyUniform` (`85 × 16 = 1360 B`) with `transmittance_lut` binding (`@group(0) @binding(2)`, using a `1 × 1` `[1.0; 4]` placeholder in `Analytic` mode) so solar and lunar discs are attenuated by the `256 × 64` `TransmittanceLut` above the geometric horizon and return `0.0` below it.
  - Implemented `SkyDiscSplatPipelines` and `SkyDiscSplatState` (`cs_sky_disc_splat` `@workgroup_size(2)`, additive `"sky disc bloom splat"` onto `resolve_scratch` weighted by `sun_glare / bloom_strength`, and `"sky disc scene readd"` onto `hdr_targets.scene_view` at `ndc_z = 0.0` `CompareFunction::Equal`), keeping lazy `0 B` allocation under `LookSpec::data()`, non-`Shaded` draw styles, `PostQuality::Off`, and `bloom_strength == 0.0`.
  - Registered `("sky_disc_splat", &["tone.wgsl", "sky.wgsl", "sky_disc_splat.wgsl"])` in `xtask/src/web.rs` `WGSL_MODULES` (`16` modules).
- **Bloom sun-glare setting (`crates/cav-sim/src/look.rs`):**
  - Added `DEFAULT_SUN_GLARE = 0.003` and `BloomSpec::sun_glare` (validated in `0.0..=0.25`, `x-unit = "1"`, `#[serde(default = "default_sun_glare")]`), round-tripping through JSON, RON, `JsonSchema`, and `SceneSpec::edited`.

## 3. CPU results (`cargo fmt`, `clippy`, `cargo xtask quick`, `wgsl_grammar`, GPU `--no-run`)

All CPU and static hygiene checks ran cleanly after the final code edit via `cargo-s25.ps1`:
- `cargo fmt --all --check`: **passed**
- `cargo clippy --workspace --all-targets -- -D warnings`: **passed** (`0` warnings)
- `cargo xtask quick`: **`2159 / 2159` passed** (`382` ignored/skipped), including Python style/pyright checks, `wgsl_grammar` (`3/3`), `only_the_seams_name_the_target`, `every_library_crate_warns_of_missing_docs`, `t_look1a_post_spec_ron_schema_units_and_validation`, `sd1`–`sd3`, and `sd_cpu_twin_disc_flux_limb_transmittance_and_moon`.
- GPU binary compilation (`cargo test --no-run -p cav-render --test gpu_sky_discs --test gpu_sky --test gpu_atmosphere --test gpu_emitter_splat --test gpu_hdr --test gpu_bloom --test gpu_post_look --test gpu_memory_ledger`): **all 8 binaries compiled cleanly** (`gpu_sky_discs` lists `3` tests).

Measured CPU verification telemetry (`cav-core` & `cav-render`):

| Check | Measured result | Criterion / control |
|---|---|---|
| `SD-1` analytic pan & raster control | Exact Green's-theorem coverage pan swing `< 0.05 %` and integrated flux within `< 0.1 %` (`0.2..14.0 px`, P5 on & off) | `0.62 px` point-sampled raster control: `min=0, max=1, mean=0.312, var=320.0 % >= 300 %` |
| `SD-2` Neckel–Labs P5 `centre/mean` & `FRAMEBUFFER_CAP` | `centre/mean = [1.1962, 1.2498, 1.3165]`, `edge/mean = [0.4149, 0.3259, 0.2007]`; `Neckel96 u=1 G = 1.2515`; TOA centre `[55311.68, 57788.20, 60873.30]` (50 km zenith transmitted `< 5.1e4 < FRAMEBUFFER_CAP = 60 000`, `8.4 %` below `F16_MAX = 65 504`) | `LimbDarkeningTable::UNIFORM` gives `[1.0, 1.0, 1.0]`; `2°` sunset `B/R < 0.05` vs `NoTransmittance` `> 0.5`; `-2°` returns `[0, 0, 0]` |
| `SD-3` Moon ROLO scale & earthshine | `toa_G = 0.1530`, `50 km` `zenith_T_G = 0.8078`, `ground_G = 0.1236` vs corrected Hillaire `0.1273` (`ground gap = 2.96 % <= 10 %`); Full-Moon disc flat (`< 1e-5`); crescent earthshine within `<= 20 %` of Jensen Eq. 1 across `120°..165°` | Unfixed `7.11e-5 sr` Hillaire control: `0.1149` (`gap = 33.21 % > 20 %`); `earthshine = false` control: `[0.0; 3]` |
| `SD-3` Moon atmospheric second light (`Sun = -25°`) | `sv_on = [1.941e-8, 2.795e-8, 4.860e-8]` (Rayleigh blue `B > G > R > 0`), `ap_on = [6.011e-8, 5.863e-8, 6.670e-8, 0.4803]` | Moon irradiance `[0, 0, 0]`: `sv_off = [0.0; 3]`, `ap_off[0..3] = [0.0; 3]` (bit-identical to `AtmosphereLuts::build`) |

## 4. Test floor delta (`xtask/floors.txt` untouched)

Per orchestrator rules, `xtask/floors.txt` and `plan/tasks.yaml` were not modified on this branch; expected deltas over baseline (`quick 2154, gpu 191`):
- **Quick tier (`+5` -> `2159`):**
  - `cav_core::sky::tests::sd1_circle_quad_coverage_integrated_flux_and_pan_invariance`
  - `cav_core::sky::tests::sd2_limb_darkening_p5_integral_centre_to_mean_and_cap_headroom`
  - `cav_core::sky::tests::sd3_moon_rolo_scale_hapke_brdf_and_jensen_earthshine`
  - `cav_core::atmosphere::tests::sd3_moon_as_second_directional_light_in_sky_view_and_aerial_luts`
  - `cav_render::sky::tests::sd_cpu_twin_disc_flux_limb_transmittance_and_moon`
- **GPU tier (`+3` -> `194`, compiled cleanly with `--no-run` for coordinator execution):**
  - `gpu_sd1_analytic_disc_pan_flux_flicker_super_bright_and_raster_control`
  - `gpu_sd2_sd3_limb_darkening_transmittance_reddening_and_moon_second_light`
  - `gpu_sd4_sun_glare_data_look_invariance_and_memory_ledger`

## 5. Modified and created files

- Created:
  - `crates/cav-core/src/sky/disc.rs`
  - `crates/cav-render/src/sky_disc_splat.wgsl`
  - `crates/cav-render/tests/gpu_sky_discs.rs`
  - `docs/slices/S21/TASK-S21-30-report.md` (§1 committed at `40b64424`)
- Modified:
  - `crates/cav-core/src/sky.rs`, `crates/cav-core/src/sky/tests.rs`
  - `crates/cav-core/src/atmosphere.rs`, `crates/cav-core/src/atmosphere/tests.rs`
  - `crates/cav-sim/src/look.rs`
  - `crates/cav-render/src/atmosphere.rs`, `crates/cav-render/src/atmosphere.wgsl`
  - `crates/cav-render/src/sky.rs`, `crates/cav-render/src/sky.wgsl`
  - `crates/cav-render/src/hdr.rs`, `crates/cav-render/src/renderer.rs`
  - `crates/cav-render/tests/gpu_post_look.rs`
  - `xtask/src/web.rs`

## 6. Coordinator GPU test & owner `sun_glare` render commands

1. Execute GPU verification suites on the build PC's GTX 1660 SUPER:

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-30 -Cmd "cargo test -p cav-render --test gpu_sky_discs --test gpu_sky --test gpu_atmosphere --test gpu_emitter_splat --test gpu_hdr --test gpu_bloom --test gpu_post_look --test gpu_memory_ledger -- --nocapture"
```

2. Render `1920 × 1080` sun-in-frame comparison PNGs (`Daylight::BEAUTY` Sun direction `[-0.45113, -0.55138, 0.70175]`, placing the Sun `~9.6°` above screen centre in the upper sky) at default `sun_glare = 0.003` vs `0.03` for owner `sun_glare` selection:

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-30 -Cmd 'cargo run -p cav -- render town --out sun_glare_003.png --proj persp --style shaded --size 1920x1080 --exec "lighting beauty; orbit 50.7 -35"; cargo run -p cav -- render town --out sun_glare_03.png --proj persp --style shaded --size 1920x1080 --exec "lighting beauty; set look.post.bloom.sun_glare 0.03; orbit 50.7 -35"'
```
