# TASK-S31-13: Audio Medium Coupling (`SA-13`)

Branch `task/TASK-S31-13`. Brief: `plan/tasks.yaml` TASK-S31-13; `docs/research/audio.md` §§5.1,
6.2 (`SA-13`), 9, 11; `docs/research/audio/audio_air.py`.

## 1. Pre-registered pass criteria (written and committed before any code edit)

`git log -- docs/slices/S31/TASK-S31-13-report.md` shows this section committed on
`task/TASK-S31-13` before any Rust source, configuration, or other documentation file was created
or modified. No criterion or tolerance below is moved after measuring.

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| SA-13-ARC | **Curved RK4 ray arc in linear `c(z)` (`§5.1`, `§6.2`)** | The curved geometric-acoustics RK4 ray tracer (`dx/dt = c(x) n_hat + u(x)`, `dp/dt = -|p| grad(c) - (grad u)^T p`, zero wind) in linear `c(z) = c_0 + g * z` (tested for `g = ±0.5 s^-1` over `300 m`, `g = -0.05 s^-1` over `1 000 m`, and inclined launch `theta_0 != 0`) lands within **`1e-9 m`** of the closed-form circular arc of radius `R = c(z_0) / (|g| cos theta_0)` | **Control 1 (straight-ray control):** a straight unrefracted ray in `g = 0.5 s^-1` after `300 m` misses the circular arc by `~69.0 m` (`>> 1e-9 m`). **Control 2a (flipped Snell sign):** flipping the sign of `dp/dt` fails arc landing (`>> 1e-9 m`) |
| SA-13-SHADOW | **Upward-refracting shadow-zone distance (`§5.1`, `§6.2`)** | In an upward-refracting profile over flat ground `z = 0` (both `dc/dz < 0` and upwind wind shear `du/dz`), the traced grazing shadow-zone distance equals `sqrt(2 R) * (sqrt(h_s) + sqrt(h_r))` within **`3%`** | **Control 2b (flipped Snell sign):** flipping the refraction sign bends rays downward into the ground instead of upward, failing shadow-zone geometry (`>> 3%` / no upward-refracting shadow boundary) |
| SA-13-SPEED | **Temperature-dependent sound speed `c(T)` (`§5.1`, `§6.2`)** | Sound speed `c(T_C)` evaluated from temperature `T_C` (and `MacGrid` perturbation `theta = T - T_0`) agrees within **`1e-4`** relative error with `331.3 * sqrt(1 + T_C / 273.15)` across physical atmospheric temperatures (`-80 °C ..= 100 °C`) | Evaluating `c` at fixed `T_0 = 20 °C` across extreme atmospheric temperatures (`-80 °C`, `+100 °C`) exceeds `1e-4` relative error by `> 1 000x` |
| SA-13-WIND | **`MacGrid<f64>` `(T, u)` clipmap & coupled wind convection (`§5.1`, `§6.2`)** | World-snapped, listener-centred `(T, u)` medium clipmap built directly from `cav_core::fluid::MacGrid<f64>` (trilinear / smooth interpolation of `theta` and staggered velocity `(u, v, w)`, plus `f16` compact packing view) drives curved RK4 rays matching the exact Hamiltonian ray equations (`dx/dt = c n_hat + u`, `dp/dt = -|p| grad(c) - (grad u)^T p`, conserving `H = c|p| + u·p = 1` and Snell slowness `p_x` in stratified shear) and bending rays downward downwind and upward upwind | **Control 2c (flipped wind-shear Snell sign):** reversing the sign of `-(grad u)^T p` bends downwind rays upward and upwind rays downward (`>> 1e-9 m` / wrong direction) |
| SA-13-OFF | **Bit-identical coupling switch-off (`§5.1`, `§6.2`)** | When medium coupling is disabled or fed a uniform quiescent field (`T` uniform matching `AirMedium`, `u = 0`), `DirectModel::build_tick_snapshot`, `AudioRenderer::render_offline` bytes (`to_f64_le_bytes()`), and occlusion results are **bit-identical** (`0` differing bits) to the uncoupled tracer | **Control 3 (non-zero off-state residue):** a coupling-off path that leaves a non-zero `(T, u)` perturbation or gradient residue produces `> 0` differing bits against the uncoupled tracer |
| HYGIENE | **Bit-exact arithmetic, crate boundaries, lint & test floors** | `cav-audio` depends only on `cav-core` (`xtask/src/workspace.rs`); zero `unsafe`, zero non-test `.unwrap()`, zero `.mul_add(` or platform `libm` calls on the bit-exact audio path (`bit_exact_source_scan_and_resource_bounds_hold`), `missing_docs` clean, British English throughout, no `gpu_` or `slow_` substrings in new `quick` test names; `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`, and quick `cargo test` suites pass | Adding a forbidden float op or workspace edge violates `bit_exact_source_scan_and_resource_bounds_hold` or `xtask` workspace boundary tests |


## 2. What was built

| Piece | Where |
|---|---|
| Trilinear staggered `(theta, u, v, w)` medium sampling on `MacGrid<T>` (`sample_theta_trilinear`, `sample_velocity_trilinear`, `sample_medium_trilinear`) | `crates/cav-core/src/fluid/mod.rs` |
| World-snapped, listener-centred `(T, u)` medium clipmap (`MediumClipmap`, `MediumClipmapConfig`, `MediumClipmap::from_mac_grid`, `PackedMediumClipmapF16` 2 MiB at `64^3`, bit-exact IEEE-754 `f16` pack/unpack), analytic profiles (`AnalyticMediumProfile`), and `sound_speed_and_derivative_from_temperature_c` | `crates/cav-audio/src/medium.rs` |
| Curved geometric-acoustics RK4 Hamiltonian ray tracer (`dx/dt = c(x) n_hat + u(x)`, `dp/dt = -|p| grad(c) - (grad u)^T p`, `trace_curved_ray`, `trace_curved_ray_to_plane`, `solve_curved_eigenray`, `solve_curved_eigenray_outcome`, `EigenrayOutcome`, `trace_shadow_zone_distance_m`, `closed_form_linear_arc`) and `CurvedRayControl` arms | `crates/cav-audio/src/medium.rs` |
| `DirectConfig::medium_coupling`, `DirectModel::with_medium` / `set_medium`, curved eigenray delay/direction/wall-clearance/shadow-zone integration with strict no-op fast path when disabled or uniform quiescent and `OutOfRange` straight-ray fallback | `crates/cav-audio/src/direct.rs`, `crates/cav-audio/src/lib.rs` |
| `SA-13` validation cases, `MacGrid` trilinear sampling test, and paired failing controls | `crates/cav-core/src/fluid/tests.rs`, `crates/cav-audio/src/tests.rs` |

## 3. Measured results

| # | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| SA-13-ARC | `validation_sa13_curved_arc_and_sound_speed`: worst landing error across `g = -0.5, +0.5 s^-1` (`300 m`), `g = -0.05 s^-1` (`1 000 m`), and `theta_0 = 10°` (`200 m`) is `2.7000623958883807e-13 m`; `max |H - 1| < 1e-12` | `<= 1e-9 m` | **Control 1 (`StraightRayControl`):** `69.031 m` error at `300 m`, `g = 0.5 s^-1`. **Control 2a (`FlippedSnellSignControl`):** `135.640 m` error |
| SA-13-SHADOW | `validation_sa13_shadow_zone_distance`: `d_a = 165.650 / 165.699 m` (`0.00029` rel), `d_b = 109.458 / 109.553 m` (`0.00087` rel), `d_wind = 165.622 / 165.702 m` (`0.00048` rel); worst `0.087%` | `<= 3%` (`0.03` rel) | **Control 2b (`FlippedSnellSignControl`):** `None` (no upward-refracting shadow boundary; rays bend downward into the ground) |
| SA-13-SPEED | `validation_sa13_curved_arc_and_sound_speed`: `worst_c_rel = 0e0` across `-80 °C ..= 100 °C`; `dc/dT` agrees with finite differences to `< 1e-8` | `<= 1e-4` relative | Fixed `20 °C` control evaluated at `-80 °C` misses by `> 20%` (`> 2 000x` over `1e-4`) |
| SA-13-WIND | `sa13_mac_grid_clipmap_wind_convection_and_hamiltonian` & `sa13_direct_model_eigenray_refracts_delay_arrival_dir_and_shadow`: `MacGrid<f64>` `(T, u)` resampled into world-snapped clipmap reproduces linear fields (`< 1e-12`), conserves `|H - 1| < 1e-11` and Snell `p_x` (`< 1e-13`), bends downwind rays downward / faster and upwind rays upward / slower, and silences `DirectModel` in the refractive shadow zone | Exact Hamiltonian convection & `MacGrid<f64>` clipmap | **Control 2c (`FlippedSnellSignControl`):** bends downwind rays upward (`z > launch_z + 0.1 m`) |
| SA-13-OFF | `validation_sa13_off_is_bit_identical`: `diff_bits_unif = 0` (uniform quiescent clipmap) and `diff_bits_dis = 0` (disabled with non-uniform medium) across `TickSnapshot` and `RenderedAudio::to_f64_le_bytes()` | `0` differing bits | **Control 3 (`NonZeroOffResidueControl`):** `45 969` differing bits |
| HYGIENE | `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`, `cav-audio` (`51/51` lib, `1/1` integration + `1` ignored web-equiv), `cav-core` (`506/506` quick lib + `11/11` `paper_elements`), `cav-sim` (`521+` quick suites), `xtask` (`73/73`), and `bit_exact_source_scan_and_resource_bounds_hold` all pass cleanly | Zero warnings, bit-exact, wasm32 & boundary clean | Source scanner & workspace boundary tests active |

## 4. For the coordinator

- **Pre-registration §1 commit SHA:** `fb4e4aca` (`docs(S31): pre-register TASK-S31-13 §1 (SA-13)`, unmodified afterwards).
- **New quick tests (`+6` total, `0` new `gpu_`/`slow_` tests):**
  - `cav-core`: `fluid::tests::mac_grid_trilinear_medium_sampling_reproduces_linear_fields_and_respects_solids` (`+1`)
  - `cav-audio`: `tests::validation_sa13_curved_arc_and_sound_speed`, `tests::validation_sa13_shadow_zone_distance`, `tests::validation_sa13_off_is_bit_identical`, `tests::sa13_mac_grid_clipmap_wind_convection_and_hamiltonian`, `tests::sa13_direct_model_eigenray_refracts_delay_arrival_dir_and_shadow` (`+5`)
- Updated `plan/tasks.yaml` (`TASK-S31-13` `status: done`) and `xtask/floors.txt` (`quick 2410` -> `2416`).
