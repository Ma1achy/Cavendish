# TASK-S21-23: volumetric haze around lamps from the light volume (`T-HAZE1`)

Branch `task/TASK-S21-23`. Brief: `plan/tasks.yaml` TASK-S21-23; `docs/research/bloom-and-post.md` §5, §7;
`docs/research/bloom-and-post/glow_volume.py` (`glow_volume.out.txt`); `docs/research/emissive-light.md` §5, §8;
`docs/extending/a-look-layer.md`; `docs/slices/S21/TASK-S21-11-report.md`; `docs/slices/S21/TASK-S21-21-report.md`;
`docs/slices/S21/TASK-S21-22-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-23-report.md` shows this section committed on `task/TASK-S21-23`
before any Rust or WGSL file of `TASK-S21-23` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `T-HAZE1a` | Half-resolution ray march through the S21-10 clipmap + analytic core (`atan`) (`bloom-and-post.md` §5; `glow_volume.py`; `plan/tasks.yaml` TASK-S21-23) | (a) A half-resolution pass (`ceil(width / 2) × ceil(height / 2)` `Rgba16Float`) marches each ray from the camera up to `min(depth_hit_distance, max_distance_m)` through the S21-10 3-level clipmap (`light_0`, `light_1`, `light_2` + `LightFetch`), integrating `σ_s E(x) / (4π)` where `E(x)` is the trilinear, solid-cell-masked scalar irradiance `sqrt((E_{+x} + E_{-x})² + (E_{+y} + E_{-y})² + (E_{+z} + E_{-z})²)` blended across the clipmap's `RAMP_START..RAMP_END` seams; (b) for a closest approach `h >= 2 c` at cell sizes `c ∈ {0.5, 1.0, 2.0} m` (40 random lamp sub-cell offsets and ray directions each, on both CPU `f32` twin and GPU), the marched integral agrees with the closed-form `(σ_s Φ / (4π)²) (atan(t_1 / s) − atan(t_0 / s)) / s` (`s = sqrt(h² + ε²)`) within **`<= 10 %`** (expected `<= 4.5 %` from `glow_volume.py`); (c) for sub-cell closest approaches `h < 1 c` (`h / c ∈ {0.25, 0.5}`), suppressing the volume step overlap inside `r < R_core` (`1.75 c`) and adding the nearest emitters' closed-form `atan` core holds the total integral within **`<= 10 %`** of the closed form on both CPU `f32` twin and GPU | `HazeControl::VolumeOnly` (omitting the analytic `atan` core) fails for `h < 1 c` at `c = 1.0 m` and `2.0 m` by **`23 %` to `81 %`** (far exceeding `10 %`) |
| `T-HAZE1b` | Shadowed volume shafts behind a pillar (`emissive-light.md` §8 T5; `bloom-and-post.md` §5) | With an S21-11 shadowed `LightVolume` (`shadows: true`) and a solid pillar between a lamp and the camera's sight-line (`h >= 2 c`), a distinct dark shadow shaft appears in the haze at the geometrically expected pixel/ray span behind the pillar (haze radiance inside the shadow trough drops to `< 25 %` of adjacent unoccluded haze rays beside the pillar on both CPU twin and GPU) | Disabling shadows in the `LightVolume` (`shadows: false`) leaves no shadow shaft (`trough >= 75 %` of adjacent rays), failing the shaft check |
| `T-HAZE1c` | Deterministic fixed-camera frames (`60` frames identical) (`plan/tasks.yaml` TASK-S21-23) | Rendering `60` consecutive frames at a fixed camera with `haze` active produces **bit-for-bit identical** RGBA8 bytes across all `60` frames (zero per-frame noise, zero temporal history) | `HazeControl::PerFrameDither` (adding a per-frame deterministic hash jitter along the ray) produces differing bytes across consecutive fixed-camera frames, failing bit-identity |
| `T-HAZE1d` | `LookSpec::haze` field, `data` look invariance, and lazy `GpuMemoryLedger` bounds (`0 B` unused; `PR-M3` & `PR-M2a`) | (a) `LookSpec` gains `pub haze: bool` (`false` and skipped on serialisation in `LookSpec::data()`, `true` in `LookSpec::beauty()`, included in `LookSpec::layers()` with `shifts_colours: true` so `lit:` badges include `haze` over colour maps), and `ResolvedLook::haze` is `true` only when `style == DrawStyle::Shaded && look.haze`; (b) `LookSpec::data()`, non-`Shaded` draw styles (`Flat`, `Wireframe`, `XRay`, `Paper`), and `LookSpec { haze: false, ..LookSpec::beauty() }` allocate **`0` haze GPU bytes** (`renderer.haze_bytes() == 0`) and render **bit-for-bit identical** RGBA8 bytes whether or not a `LightVolume` is attached (and after haze draws); (c) when active, `HazeGpu` tracks every buffer and shared half-resolution `Rgba16Float` texture (`~4.15 MiB` at `1920 × 1080` + uniform + `<= 64`-core storage buffer) in `GpuMemoryLedger` (`PR-M3` exact and `8`-cycle `PR-M2a` `0`-byte leak) | (i) `HazeControl::ForceOnDataLook` allocates haze targets and shifts data-look pixels (`!=` baseline); (ii) omitting `"haze"` from `LookSpec::layers()` fails `every_field_of_the_record_is_a_layer` |
| `T-HAZE1e` | Runtime haze cap (`HazeCaps`) and cap badge (`plan/tasks.yaml` TASK-S21-23) | `HazeCaps` bounds march steps per ray (`max_steps_per_ray`, `max_steps_per_frame` across `max_half_res_pixels`, `max_cores`, and optional `frame_time_cap_ms` ignoring stale pre-decision `GpuTimer` frames) via deterministic `HazePlan`; an oversized/over-budget pane (or a frame exceeding `frame_time_cap_ms`) steps down march steps (`32 -> 16 -> 8 -> 0`) and emits a `"haze: capped (...)"` badge in `Renderer::world_counts()` | `HazeCaps::uncapped()` keeps full unthrottled step/core counts on oversized/slow panes and emits no cap badge |

## 2. What was implemented

1. **`LookSpec::haze` and `ResolvedLook::haze` (`crates/cav-sim/src/look.rs`, `crates/cav-render/src/look.rs`).**
   Added `pub haze: bool` (`#[serde(default, skip_serializing_if = "std::ops::Not::not")]`) to `LookSpec`: `false` in `LookSpec::data()`, `true` in `LookSpec::beauty()`, registered in `LookSpec::layers() -> [Layer; 9]` with `shifts_colours: true`, and gated by `!self.haze` in `is_data_layers()`. Resolved into `ResolvedLook::haze = (style == DrawStyle::Shaded) && look.haze` and included in `cav_render::look::badge`.
2. **Half-resolution clipmap march and analytic `atan` cores (`crates/cav-render/src/haze.{rs,wgsl}`, `crates/cav-render/src/haze_composite.wgsl`).**
   - `fs_haze_march` renders to a shared lazily allocated half-resolution (`ceil(width / 2) × ceil(height / 2)`) `Rgba16Float` texture, reconstructing camera rays from `HazeUniform` and conservative `R32Float` depth (`resolved_depth`), and integrating deterministic quadratic-warped midpoints (`32` steps default over `60.0 m`, `\alpha = 0.3`) through the S21-10 3-level clipmap (`light_0`, `light_1`, `light_2` + `LightFetch`).
   - `haze_cube_level` computes the solid-cell-masked (`v0.a < 0.5`) trilinear mix of the six ambient-cube faces and reduces them to scalar irradiance via the rotationally invariant `L^2` pair norm `sqrt((E_{+x}+E_{-x})^2 + (E_{+y}+E_{-y})^2 + (E_{+z}+E_{-z})^2)`, blended seamlessly across clipmap `RAMP_START..RAMP_END`.
   - For the nearest `<= 64` emitters extracted from `FlatLight` (`extract_cores_from_flat`, `select_nearest_cores`), rays within `R_core = 1.75 c_0` replace cell-averaged volume samples (suppressed smoothly by step-overlap fraction) with the closed-form segment integral using portable `haze_atan_signed`, gated by `e_peak > 0.02 * e_expected` so occluded pillars remain dark.
   - `fs_haze_comp` bilinearly upsamples the half-resolution texture and additively blends `(rgb, 0)` onto the scene target after `"depth resolve"` and **before** `hdr.encode` (so HDR panes evaluate bloom, `exposure_ev`, and per-sample `neutral_tone` on `scene + haze`).
   - Registered `"haze"` (`tone.wgsl`, `light_fetch.wgsl`, `haze.wgsl`) and `"haze_composite"` (`haze_composite.wgsl`) in `xtask/src/web.rs` `WGSL_MODULES`.
3. **`LightVolume`, `WorldGpu`, `Renderer`, and `HazeCaps` (`crates/cav-render/src/{light_volume.rs,world.rs,renderer.rs}`).**
   - `LightVolume::set_scene` extracts and stores `HazeCore` records; `WorldGpu::set_light_volume` pairs the light-fetch bind group, cores, grid origin, and finest cell size (preserved across `reset_for_world`).
   - When `ResolvedLook::haze` is `false` or no light volume is attached, `HazeGpu` stays `None` (`0 B` in `GpuMemoryLedger`, `0` extra render passes).
   - `HazeCaps` and `HazeCapState` throttle oversized or slow panes deterministically (`"haze: capped (...)"` surfaced through `Renderer::world_counts()`).
   - Scoped `glow_view` in `crates/cav-render/tests/gpu_exp.rs` (`haze: false`) so `T-EXP1a` Display post-tone vs HDR pre-tone `EV = 0` parity remains isolated from pre-tone haze addition.

## 3. CPU checks and test deltas

All workspace CPU checks passed on Windows after the final code edit (through `C:\src\Cavendish-orch\cargo-s25.ps1` with `CAV_JOBS = 3`, `NEXTEST_TEST_THREADS = 3`):

- `cargo fmt --check` (workspace, `oracle`, `sampler`): **passed** (also clean via `cargo xtask quick`).
- `cargo clippy --workspace --all-targets -- -D warnings`: **passed** (clean via `cargo xtask quick`).
- `cargo test -p cav-render --test wgsl_grammar`: **3 passed, 0 failed** (after final shader edit, included in `quick`).
- `cargo test --no-run -p cav-render --test gpu_haze --test gpu_exp --test gpu_look --test gpu_post_look`: **compiled cleanly** with zero errors and zero warnings.
- `cargo xtask quick`: **2 136 passed, 0 failed** (`373` `gpu_` / skipped tests).
  - Baseline floor in `xtask/floors.txt`: `2 131` (`quick`) and `181` (`gpu`).
  - **`+quick` delta: `+5`** (`cav_render::haze::tests::{t_haze1a_..., t_haze1b_..., t_haze1c_and_1e_..., haze_wgsl_parses_in_naga_and_matches_rust_constants}` + `cav_render::look::tests::haze_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field`).
  - **`+gpu` delta: `+4`** in `crates/cav-render/tests/gpu_haze.rs` (`gpu_t_haze1a_...`, `gpu_t_haze1b_...`, `gpu_t_haze1c_...`, `gpu_t_haze1d_and_1e_...`).

## 4. Acceptance criteria verification matrix

| Criterion | Status (Builder) | Where verified |
|---|---|---|
| `T-HAZE1a` | CPU `f32` twin passed (`<= 4.5 %` for `h >= 2c`, `<= 10 %` for `h < 1c`, `VolumeOnly` control failed); GPU binary compiled | `cav_render::haze::tests::t_haze1a_...`; `crates/cav-render/tests/gpu_haze.rs` |
| `T-HAZE1b` | CPU `f32` twin passed (`< 5 %` trough vs lit, unshadowed control failed); GPU binary compiled | `cav_render::haze::tests::t_haze1b_...`; `crates/cav-render/tests/gpu_haze.rs` |
| `T-HAZE1c` | CPU `f32` twin passed (`60` identical frames, `PerFrameDither` control differed); GPU binary compiled | `cav_render::haze::tests::t_haze1c_and_1e_...`; `crates/cav-render/tests/gpu_haze.rs` |
| `T-HAZE1d` | `LookSpec::haze` serde/layers/badge CPU tests passed; `0 B` lazy ledger & control wired; GPU binary compiled | `cav_sim::look::tests::*`, `cav_render::look::tests::*`, `crates/cav-render/tests/gpu_haze.rs` |
| `T-HAZE1e` | `HazeCaps` / `HazeCapState` CPU tests passed (`32 -> 16 -> 8 -> 0`, stale `GpuTimer` guard); GPU binary compiled | `cav_render::haze::tests::t_haze1c_and_1e_...`; `crates/cav-render/tests/gpu_haze.rs` |

## 5. Coordinator GPU test commands (GTX 1660 SUPER)

GPU tests were NOT run by the builder; execute on the build PC's GTX 1660 SUPER via:

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-23 -Cmd "cargo test -p cav-render --test gpu_haze --test gpu_exp --test gpu_look --test gpu_post_look --test gpu_hdr --test gpu_memory_ledger -- --nocapture"
```

## 6. Calls worth a second look

1. **Ambient-cube pair `L^2` norm instead of naive `2/3` face sum.** Reducing the six stored ambient-cube faces via `(2/3) * sum_f E_f` varies from `2/3` on-axis to `2 / sqrt(3) ≈ 1.155` along `(1,1,1)`, creating `10.1–10.9 %` error at `h >= 2 c` and failing `T-HAZE1a`. Using `sqrt((E_{+x} + E_{-x})^2 + (E_{+y} + E_{-y})^2 + (E_{+z} + E_{-z})^2)` is exact across all 3D angles (`<= 2.13 %` worst error with solid-cell masking in `t_haze1a`).
2. **Smooth step-overlap suppression inside `R_core = 1.75 c_0`.** A hard midpoint distance cutoff at `2 c_0` introduced tangent step-skipping spikes up to `~10 %` right at `h = 2 c_0`. Setting `R_core = 1.75 c_0` and subtracting the analytical chord overlap fraction `[t_a, t_b] ∩ [t_0, t_1]` keeps rays with `h >= 2 c_0` purely in the marched volume (`<= 4.5 %`) while holding `h < 1 c_0` continuous across the handoff.
3. **Scoping `glow_view` in `gpu_exp.rs` (`haze: false`).** `T-EXP1a` compares Display-route post-tone output (`HdrPost::OFF`) against HDR-route pre-tone output (`HdrPost::FORCED_IDENTITY`) within `<= 1` sRGB code on a `40.0`/`200.0` cube with an attached `LightVolume`. Because additive volumetric haze executes before `neutral_tone` on the HDR route (`tone(scene + haze)` vs `tone(scene) + haze` on Display), `glow_view` scopes `haze: false` to keep `T-EXP1a` isolated, while `gpu_haze.rs` covers haze on both routes.

