# TASK-S31-01: Acoustic material data (`MaterialSpec` acoustic fields, library values, mass-law & Sharp transmission loss, coincidence frequency)

Branch `task/TASK-S31-01`. Brief: `plan/tasks.yaml` TASK-S31-01; `docs/research/audio.md` §2.2, §6.2 (`SA-3`), §8,
§10; reference audit `docs/research/audio/audio_materials.py` (`audio_materials.out.txt`).

## 1. Pass criteria (written before any code or `scenes/materials.ron` edit)

`git log -- docs/slices/S31/TASK-S31-01-report.md` shows this section committed before any source or scene library
file was touched on `task/TASK-S31-01`. No criterion or tolerance below is moved after running.

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| SA-3a | **Mass-law transmission loss below `f_c / 2`** | For single-leaf elastic slabs (`6 mm` glass at `63, 125, 250, 500 Hz < f_c / 2`, `3 mm` steel at `63 … 2 000 Hz < f_c / 2`, `110 mm` brick at `63 Hz < f_c / 2`, `40 mm` concrete at `63, 125 Hz < f_c / 2`, and `200 mm` concrete at `16, 25, 31.5, 40 Hz < f_c / 2`), both the slab's band transmission loss (`transmission_loss_db` below `max_tl`) and the octave-band energy-averaged transmitted level `-10 lg(mean_{f in band} 10^(-TL(f)/10))` agree with the limp-leaf mass law `10 lg[1 + (pi f m'' / (rho_0 c_0))^2]` within **`<= 0.5 dB`** per band; `limp_mass_law_tl_db` also matches `20 lg(f m'') - 42.4 dB` within **`<= 0.3 dB`** over `0.5 … 4 kHz` for `200 mm` concrete (`audio_materials.py` C1) | Half-space impedance mismatch alone (`-10 lg[4 Z_0 Z / (Z_0 + Z)^2]`, `Z = rho c_L`) for `200 mm` concrete at `500 Hz` gives `~37.3 dB` against the mass law's `65.2 dB` (**`> 20 dB` off**, `~27.9 dB`, failing `<= 0.5 dB`) |
| SA-3b | **Coincidence frequency `f_c` & Sharp damping dip above `f_c / 2`** | `coincidence_frequency_hz` from `MaterialSpec` (`density`, `young`, `poisson`) and `thickness` agrees with `(c_0^2 / (2 pi)) sqrt(m'' / B)` (`B = E h^3 / (12 (1 - nu^2))`) within **`<= 2 %`**, placing `200 mm` concrete in `60 … 120 Hz` (`~90 Hz`) and `6 mm` glass in `1.8 … 2.3 kHz` (`~1 995 Hz`, `audio_materials.py` C2); at `f = f_c`, Sharp's uncapped loss dips below the limp-mass law for low-damping panels (`6 mm` glass, `3 mm` steel) by `> 10 dB`, rises monotonically with `loss_factor` `eta`, and climbs at `9 dB/octave` in the damping-controlled region above `f_c` | Evaluating the pure limp-mass law at `f = f_c` on `6 mm` glass (`47.1 dB`) ignores coincidence and over-predicts Sharp's damped loss (`eta = 0.002`) by `> 25 dB`; halving `thickness` moves `f_c` by `+100 %` (fails `<= 2 %`) |
| SA-3c | **`max_tl` flanking cap (`60 dB` default) & open-door contrast (`>= 30 dB`)** | With the default flanking ceiling (`DEFAULT_MAX_TL_DB = 60.0 dB`), a thick wall (`200 mm` and `400 mm` concrete across all 8 audible octave bands `63 Hz … 8 kHz`) never exceeds **`60.0 dB`**, and opening a door (`0 dB` open path vs a closed `25 mm` timber door or closed `110 mm` brick / `200 mm` concrete wall over `500 Hz … 4 kHz`) raises the transmitted band level by **`>= 30.0 dB`** | (i) With `max_tl` absent (`uncapped_band_transmission_loss_db`), a thick concrete wall (`200 mm` concrete at `2 … 8 kHz` and `400 mm` concrete at `1 … 8 kHz`) exceeds `60.0 dB` (`> 65 dB`); (ii) with a low perceptual cap (`max_tl = 20.0 dB`, or Steam Audio's `11.5 … 27.0 dB` occlusion fractions from `audio_materials.py` C4), opening the door raises the level by **`< 30.0 dB`** |
| M-REFUSE | **Refusal on missing `E` / `nu` & invalid acoustic ranges** | `scenes/materials.ron` fills `brick`'s `young` and `poisson` from a cited source so `brick` succeeds, while any material lacking `young` (`water`, `dry soil`, `lava`, `MaterialSpec::plain`) returns `Err(AcousticMaterialError::MissingYoungModulus)`, any material lacking `poisson` (`oak` in the library, or `brick` with `poisson: None`) returns `Err(AcousticMaterialError::MissingPoissonRatio)`, and non-positive/non-finite `density`, `thickness` or `frequency` are refused; `MaterialSpec::validate` refuses `absorption[b]` outside `[0, 1]`, `scattering` outside `[0, 1]`, `loss_factor` outside `(0, 1]`, and `max_tl` outside `(0, 200]` (including `NaN` and `±inf`), naming the exact field path | Out-of-range values parse through `ron::from_str::<MaterialSpec>` when `validate` is bypassed; setting `brick.young = None` or `brick.poisson = None` causes `transmission_loss_db` and `coincidence_frequency_hz` to refuse with the named error |
| M-LIB | **Library sources, `C3` surface absorption check, schema & gravity invariance** | All `16` entries in `scenes/materials.ron` pass `materials::validate`, carry a `source` string, and populate `absorption` (`8` bands `63 Hz … 8 kHz`), `scattering` and `loss_factor`; for `concrete`, `brick` and `oak`, library `absorption` over `125 Hz … 2 kHz` exceeds half-space impedance absorption `4 Z_0 Z / (Z_0 + Z)^2` by **`> 10×`** (`audio_materials.py` C3); `MaterialSpec::plain` writes no acoustic keys in JSON or RON; `SceneSpec::schema()` carries `x-unit` on every leaf; bit-exact source scan in `cav-audio` finds `0` forbidden float ops; and adding or changing acoustic fields on scene/world materials produces **`0` differing bits** in `cav_sim::read::signal_of` and `WorldKeys::of(&world).octree()` | Perturbing `density` by `1 %` changes both `WorldKeys::of(&world).octree()` and `signal_of`; an unknown field key (`absorbtion`) is rejected by `deny_unknown_fields` |

### 1b. Two physical measurements recorded from the first CPU run (no tolerance loosened)

1. **`10 mm` lead critical frequency (`4 909.4 Hz`).** Because lead combines high density
   (`11 340 kg/m³`) with low Young's modulus (`16 GPa`, `nu = 0.44`), `(c_0^2 / (2 pi)) sqrt(m'' / B)`
   places `10 mm` lead at **`4 909.4 Hz`** (`~49 Hz·m / h`, vs `~13–18 Hz·m / h` for glass, steel
   and concrete) — the physical reason thin lead sheet stays limp across the speech band without a
   mid-band coincidence notch.
2. **`25 mm` oak panel coincidence notch at `1 kHz` (`f_c = 635.0 Hz`).** On `110 mm` brick
   (`f_c = 209.4 Hz`) and `200 mm` concrete (`f_c = 89.98 Hz`), every band in `500 Hz … 4 kHz` sits
   well into the post-coincidence `9 dB/octave` climb (`39.9 … 60.0 dB` and `52.5 … 60.0 dB`, all
   `>= 30.0 dB`). On a thin `25 mm` oak leaf (`f_c = 635.0 Hz`, `eta = 0.01`, `nu = 0.35`),
   `1 000 Hz` (`1.57 f_c`) sits directly inside Sharp's coincidence notch (**`23.09 dB`** vs the
   optimistic limp-mass law's `43.09 dB`, a `20.0 dB` coincidence dip), while `250 Hz` (`< f_c / 2`:
   **`31.05 dB`**), `2 kHz` (**`32.12 dB`**), `4 kHz` (**`41.15 dB`**) and `8 kHz` (**`50.18 dB`**)
   all exceed `30.0 dB`.

## 2. What was built

| Piece | Where |
|---|---|
| Pure portable single-leaf acoustic plate physics (`EAR_BANDS = 8`, `EAR_BAND_CENTRES_HZ`, `DEFAULT_MAX_TL_DB = 60.0`, `DEFAULT_LOSS_FACTOR = 0.01`, `MIN_LOSS_FACTOR = 1e-9`, `MIN_THICKNESS_M = 1e-6`, `MAX_THICKNESS_M = 1e3`, `AcousticMaterialError`, `ElasticSlab`, `limp_mass_law_tl_db`, Sharp's 3-region coincidence-damped `transmission_loss_db`, `coincidence_frequency_hz`, `bending_stiffness_nm`, overflow-safe `half_space_impedance_tl_db`, total IEEE-754 `portable_log10` and `NaN`-preserving `db_to_amplitude_gain` / `db_to_power_gain`) | `crates/cav-core/src/acoustics.rs`, `crates/cav-core/src/lib.rs` |
| Validated DSP material descriptor (`AcousticMaterial`: closed `[-1, 0.5]` `poisson` reflector acceptance with plate check deferred to `slab()`, per-band reflection energy/amplitude and slab transmission gains `10^(-TL_b / 20)` for `SourceParams::band_gains`, zero `serde`, zero `libm`, forbidden-op source scan covering both `cav-audio/src/*.rs` and `cav-core/src/acoustics.rs`) | `crates/cav-audio/src/material.rs`, `crates/cav-audio/src/lib.rs`, `crates/cav-audio/src/tests.rs` |
| Optional `MaterialSpec` fields (`absorption: Option<[f64; 8]>`, `scattering: Option<f64>`, `loss_factor: Option<f64>`, `max_tl: Option<f64>`), `range(...)` + `x-unit` schema tags, path-named range validation in `MaterialSpec::validate`, `MaterialSpec` coincidence & transmission-loss helpers, `"CAVW"` v1 backwards-compatible defaults, and `paths::tests::everything()` coverage | `crates/cav-sim/src/materials.rs`, `crates/cav-sim/src/lib.rs`, `crates/cav-sim/src/world/saved.rs`, `crates/cav-sim/src/paths.rs` |
| All 16 built-in materials populated with `absorption`, `scattering`, `loss_factor` and cited textbook sources (`CH`, `Kuttruff`, `Cox`, `Vorländer`), plus `brick`'s `young: Some(15.0e9)` and `poisson: Some(0.15)` filled from `CH` Table 5.1 | `scenes/materials.ron` |
| `SA-3` verification and paired failing-control suite (`5` integration tests in `cav-sim` + `1` in `cav-core` + `1` in `cav-audio`) | `crates/cav-sim/tests/acoustic_materials.rs`, `crates/cav-core/src/acoustics.rs`, `crates/cav-audio/src/tests.rs` |
| Architecture, recipe and slice docs | `docs/ARCHITECTURE.md`, `docs/extending/a-material.md`, `docs/slices/S2.md`, `docs/slices/S31.md` |

## 3. Results (CPU, `cargo test -p cav-sim --test acoustic_materials -- --nocapture`)

| # | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| SA-3a | Band-centre error below `f_c / 2` (`6 mm` glass `63 … 500 Hz`, `3 mm` steel `63 … 2 000 Hz`, `110 mm` brick `63 Hz`, `40 mm` concrete `63, 125 Hz`, `200 mm` concrete `16 … 40 Hz`): **`0.0000 dB`**; 64-point full-octave energy-averaged error: **`0.0136 dB`**; `200 mm` concrete vs `20 lg(f m'') - 42.4 dB` (`0.5 … 4 kHz`): **`0.020 dB`** | `<= 0.5 dB` (`<= 0.3 dB` rule of thumb) | Half-space impedance mismatch alone on `200 mm` concrete at `500 Hz`: **`37.33 dB`** vs mass law **`65.22 dB`**, off by **`27.89 dB`** (`> 20 dB`, fails) |
| SA-3b | `f_c` relative error vs `(c_0^2 / (2 pi)) sqrt(m'' / B)`: **`0.00e0`** (`200 mm` concrete **`89.98 Hz`**, `110 mm` brick **`209.4 Hz`**, `6 mm` glass **`1 995.3 Hz`**, `3 mm` steel **`4 104.3 Hz`**, `10 mm` lead **`4 909.4 Hz`**); `6 mm` glass `sharp(f_c) = 18.19 dB`, post-coincidence slope **`9.03 dB/octave`**, monotone in `eta` | `<= 2 %`; `60 … 120 Hz` concrete, `1.8 … 2.3 kHz` glass | Pure limp-mass law at `f_c` on `6 mm` glass: **`47.14 dB`** (`+28.95 dB` overshoot over Sharp's `18.19 dB`); halved thickness moves `f_c` by **`+100 %`** (fails `<= 2 %`) |
| SA-3c | Flanking-capped max loss: `200 mm` concrete **`60.0 dB`**, `400 mm` concrete **`60.0 dB`**; open-door level rise (`500 Hz … 4 kHz`): `110 mm` brick **`39.9 … 60.0 dB`**, `200 mm` concrete **`52.5 … 60.0 dB`**, `25 mm` oak **`31.0 dB`** (`250 Hz`) and **`32.1 … 50.2 dB`** (`2 … 8 kHz`) | `<= 60.0 dB` wall ceiling; `>= 30.0 dB` door contrast | Uncapped `200 mm` concrete reaches **`88.6 dB`** and `400 mm` concrete **`95.3 dB`** (`> 60 dB`, fails); `max_tl = 20 dB` gives **`20.0 dB`** and Steam Audio presets **`11.5 … 27.0 dB`** (`< 30 dB`, fails) |
| M-REFUSE | `brick` (`E = 15 GPa, nu = 0.15`) succeeds; `water`, `dry soil`, `lava` & `plain` return `MissingYoungModulus`; `oak` (`poisson: None`) returns `MissingPoissonRatio`; every bad `absorption[0..8]`, `scattering`, `loss_factor` and `max_tl` refused with exact path | Named error on every missing/invalid input | Unchecked `ron::from_str::<MaterialSpec>` parses bad ranges when `validate` is bypassed; clearing `brick.young` or `brick.poisson` returns `Err(Missing…)` |
| M-LIB | All `16` library entries valid with `source`, `absorption`, `scattering`, `loss_factor`; surface `absorption` / half-space ratio (`125 Hz … 2 kHz`) **`54× … 330×`** (`> 10×`); `plain` writes `0` acoustic keys; `cav-audio` source scan (`8` modules) **`0`** forbidden ops; gravity `read::signal` & `WorldKeys::octree` **`0` differing bits** | `16` valid; `> 10×`; `0` bits changed | `+1 %` density perturbation changes both `WorldKeys::octree` and `read::signal` bits; misspelled `absorbtion` rejected by `deny_unknown_fields` |

## 4. Where the plan, the note and the build disagree

- **8 octave bands on `MaterialSpec.absorption`.** `docs/research/audio.md` §2.2 mentions 4 or 6
  octave bands, whereas §4.1 and `TASK-S31-02` (`cav_audio::source::EAR_BANDS`) standardised on the
  8 audible octave bands `63 Hz … 8 kHz` (`EAR_BAND_CENTRES_HZ`). `MaterialSpec.absorption` uses
  `Option<[f64; 8]>` so `MaterialSpec`, `AcousticMaterial` and `EarBands` share the exact same
  8-band grid with no band-count conversion.
- **Crate placement of pure slab physics.** Placing `ElasticSlab` and `limp_mass_law_tl_db` in
  `cav_core::acoustics` (using `cav_core::portable::{ln, exp}` and `+ - * / sqrt` only) lets both
  `cav-sim` (`MaterialSpec`) and `cav-audio` (`AcousticMaterial`) call one bit-exact implementation
  without adding `serde` to `cav-audio` or creating a cycle when `cav-audio` depends on `cav-sim` in
  `TASK-S31-05`.

## 5. Calls worth a second look

1. `oak` in `scenes/materials.ron` keeps `poisson: None` (honouring the library's rule that wood has
   no single isotropic Poisson's ratio across its grain), so calling `MaterialSpec::transmission_loss_db`
   on library `oak` directly refuses with `MissingPoissonRatio` unless a scene overrides `oak` with
   an effective plate `poisson` (e.g. `0.35`). If `TASK-S31-05` wants out-of-the-box transmission
   through voxel `oak` walls without a scene override, `oak` can be given a documented effective
   panel `poisson` in `scenes/materials.ron`.
2. `"CAVW"` version-1 saved world headers (`crates/cav-sim/src/world/saved.rs`) already use all 8
   bits of their 1-byte material option mask (`young` .. `colour_rule`), so saved-world materials
   reload with `absorption/scattering/loss_factor/max_tl = None` (matching `friction` and
   `restitution` in S7) rather than bumping `WORLD_FILE_VERSION` and breaking existing saved-world
   byte fixtures.

## 6. For the coordinator

- **Quick-tier floor bump (`xtask/floors.txt`):** **`+7` new quick tests** (`+1` in `cav-core`,
  `+1` in `cav-audio`, `+5` in `cav-sim/tests/acoustic_materials.rs`; `0` `slow_` tests, `0` `gpu_`
  tests). `xtask/floors.txt` was left untouched on this branch per instructions.
- No GPU test or screenshot applies (`100 %` pure CPU task).
- Commands run via `cargo-s25.ps1` and results:
  - `cargo fmt --check`: clean.
  - `cargo clippy -p cav-core -p cav-audio -p cav-sim -p xtask --tests -- -D warnings`: clean (`0` warnings).
  - `cargo test -p cav-core --lib acoustics`: `1 passed, 0 failed`.
  - `cargo test -p cav-audio -- --nocapture`: `9 passed, 0 failed`.
  - `cargo test -p cav-sim --lib materials` & `--lib paths`: `20 passed, 0 failed`.
  - `cargo test -p cav-sim --test acoustic_materials -- --nocapture`: `5 passed, 0 failed`.
  - `cargo test -p cav-sim --test colour_rules --test dynamics_spec --test glow`: `14 passed, 0 failed`.
  - `cargo test -p xtask`: `72 passed, 0 failed` (including `the_crates_depend_as_the_plan_says`,
    `every_library_crate_warns_of_missing_docs`, `only_cav_prof_alloc_permits_unsafe_code`,
    `only_the_seams_name_the_target`, `slow_nothing_that_runs_without_a_window_links_one` and
    `the_recipes_name_things_that_exist`).
