# Performance Note: Optimisation Wave 8B — GPU Shader/Pass Wins, Progressive 512 × 256 Clouds & `lighting-plaza` Night Calibration

This note records the lossless GPU, shader, and calibration improvements implemented in **Wave 8B** (`opt/wave8b-gpu-60fps-crisp-clouds`), preserving Core WebGPU compliance, exact resolution, MSAA, shadow fidelity, and `1e-12` physical accuracy across every subsystem.

---

## 1. Progressive `512 × 256` `CloudDome` at 1-Slice/Frame Cost

- **Files:** `crates/cav-render/src/clouds.rs`, `crates/cav-render/src/renderer.rs`, `crates/cav-core/src/clouds.rs`
- **Previous behaviour:** Under `CloudDispatchMode::CloudDome { slices: 1 }`, `CloudsDomeState` marched only slice `0` (`128 × 64` = `1/16` of the `512 × 256` dome) and forced `fast_dome_slice = true` with `max_fine_steps = 14`, stretching `8,192` texels over the full `360° × 180°` sky (~3°/texel).
- **Change:**
  - Removed the `s < 4` degradation in `encode_c2`: every `CloudDome` slice now marches at full fidelity (`fast_dome_slice = false`, `max_fine_steps = CLOUD_MAX_FINE_STEPS = 96`) with hardware trilinear sampling.
  - Added `sky_cloud_rung_override` in `clouds.rs` (wired through `renderer.rs::draw_things` with `complete`): single-shot complete draws (`draw_complete` / `cav render` / figures) request all `16` slices (`512 × 256`, `step_size = 1`), while interactive streaming frames request `1` progressive slice per frame without altering explicit `CloudsGpu::dispatch_mode` test overrides.
  - Added `DomeHardKey` (quantised world anchor, observer altitude, weather spec, sun direction, scatter/wind parameters, and full `counts` flags/steps/octaves — excluding `origin_wrapped_uv` wind drift and `boil_params`), resetting progressive state only on hard scene/anchor/weather/sun changes, backward/non-finite seeks, or scaled wind-displacement jumps `> 40.0 m` (`wind_speed * spec.wind_scale * dt > 40.0`, avoiding spurious resets on slow `< 2 fps` software/mobile frames).
  - Coupled low-sun and overcast `PreExposure` amplification (`exposure_scale > 1.0`) in `cav-core/src/clouds.rs` (`CloudC2Cpu::build_inner`) to horizontal cloud-deck slant self-shadowing (`deck_slant`), diffuse twilight sky continuity, and a gentle astronomical-twilight taper (`-10.4° .. -27.4°`), eliminating the `> 0.1 EV` sunrise/sunset spikes exposed once full `96`-step horizon clouds resolved instead of truncating at `14` steps while keeping `exposure_scale <= 1.0` bit-identical.
  - For `slices < 16` (default `1` slice/frame = `128 × 64` = `16 × 8` workgroups), slices advance progressively `0 -> 1 -> … -> 15` over 16 frames to populate all `131,072` texels (`512 × 256`, `16×` texel density vs persistent `128 × 64`). Because `dome_slice_offset` already orders slices `0..4` over `(0, 0), (2, 2), (2, 0), (0, 2)`, stepping `CloudDomeCompositeUniform` `step_size` (`4 -> 2 -> 1` at `completed_slices` `1 / 4 / 16`) reads strictly valid marched texels on every frame while maintaining `CD-1` camera-rotation invariance.
  - Once all `16` slices complete and `DomeCacheKey` is unchanged, dome marching drops to `0` passes (`0` dispatches); under active wind/boil drift it rolls smoothly at `slices` slice(s)/frame. Fixed full-dome calls (`slices >= 16`) still march atomically in a single frame.

---

## 2. Shared 3-Lobe `LightVolume` Fetch & `haze.wgsl` Axis-Pair Linearity

- **Files:** `crates/cav-render/src/light_fetch.wgsl`, `crates/cav-render/src/world_render.wgsl`, `crates/cav-render/src/haze.wgsl`, `crates/cav-render/src/haze.rs`
- **Changes:**
  - Added `light_level_3` / `light_irradiance_3` (`light_fetch.wgsl`) and `world_light_irradiance_3` (`world_render.wgsl`, replacing the dead 1-lobe wrapper) for `shade_lit_normal`. Oblique fragment normals previously invoked `world_light_irradiance` up to `3×` per fragment, redundantly recomputing clipmap level selection, `edge_fade`, `floor`/`fract` trilinear weights, wrapped `(c0 + o) & 63` coordinates, and `v.a < 0.5` solid masks. The shared path computes clipmap geometry and tests the single per-corner air bit once across all active lobes (`weight > 1e-4`), using a single `inv_kept = 1.0 / max(kept, 1.0e-4)` reciprocal and preserving exact masked/unmasked irradiance maths (`light_level` and `light_irradiance` remain untouched for single-lobe callers).
  - Updated `haze_cube_level` (`haze.wgsl`) to apply `trilinear(f0) + trilinear(f1) == trilinear(f0 + f1)` across the three opposite face pairs (`+x/-x`, `+y/-y`, `+z/-z`), reducing live vector accumulators from `6` to `3`, and accumulating the unweighted fallback sum `px, py, pz` during the single 8-corner loop (eliminating the second `48`-`textureLoad` fallback loop when `kept <= 1e-4`). Verified algebraically against the 6-face reference within `1e-5 * max(|ref|, 1.0)` in `haze_cube_level_axis_pair_single_pass_matches_six_face_sum`.
  - Added `last_uniform` and `last_cores` dirty-checking in `HazeGpu::prepare` (`haze.rs`), skipping redundant `write_buffer` uploads on steady frames and halting `frame_index` churn unless `control == HazeControl::PerFrameDither`.

---

## 3. `SunShadow` `32³` Empty-Macroblock Skip Grid

- **Files:** `crates/cav-render/src/sun_shadow.rs`, `crates/cav-render/src/sun_shadow.wgsl`
- **Changes:**
  - Appended a `32 × 32 × 32` 1-bit-per-`8 × 8 × 8`-block occupancy grid (`SUN_MACRO_WORDS_PER_LEVEL = 1024` `u32` words = `4 KiB`/level, `12 KiB` total across all 3 clipmap levels) at `SUN_MACRO_WORD_OFFSET = 1_572_864` inside the existing `@binding(1)` `sun_occ` storage buffer (`SUN_SHADOW_BUFFER_BYTES = 6,303,744 B`), incurring zero new bind-group entries and full `GpuMemoryLedger` accounting.
  - Maintained synchronously in `SunShadowWindows` (`rebuild_dirty_macro_slabs`) and `SunShadowGpu::prepare` (both full-level uploads and incremental `cs_patch` updates via `pending_patches`).
  - Integrated macroblock jumping into `sun_shadow_visibility` (`sun_shadow.wgsl`) and CPU `SunShadowWindows::trace_cpu_with_steps`, tracking `logical_steps` and simultaneous-tie-aware `dda_steps` (`sun_macro_dda_steps`) accurately across `max_steps` / `max_level_steps` boundaries, exact 45°/rational diagonals, and `k = 0 -> 1 -> 2` level transitions.
- **Measured Parity & DDA Step Reduction:**
  - `sun_shadow_macroblock_skip_matches_voxel_dda_bit_for_bit_across_rays_and_patches`: `0`-bit mismatch across diagonal, grazing, oblique, nearly horizontal rays and incremental add/clear patches.
  - `sun_shadow_clear_box_partial_and_final_voxel_updates_macro_occ`: verifies partial `BlockGrid::clear_box` keeps the macroblock bit set (`1`) until the final voxel inside that `8 × 8 × 8` block is cleared (`0`).
  - `sun_shadow_macroblock_skip_preserves_step_caps_and_diagonal_ties`: verifies `0`-bit mismatch at `max_steps = 10` (`x = 128..139` empty, `x = 140` solid), production caps `(128, 64)` across `k = 0 -> 1 -> 2`, exact `[1, 1, 0]` / `[1, 1, 1]` diagonals, and rational `[2, 1, 0]` ties.
  - `sun_shadow_scene_macroblock_step_reduction_parity` (`507` rays per showcase scene, `0`-bit mismatch vs voxel-by-voxel `trace_cpu`):
    - **`alpine-valley`:** `58,135` -> `13,788` loop iterations (**`76.28%` reduction**)
    - **`aegean-village`:** `13,326` -> `3,681` loop iterations (**`72.38%` reduction**)

---

## 4. Single-Pass `AutoExposure` & Uniform Dirty-Checking

- **Files:** `crates/cav-render/src/auto_exposure.rs`, `crates/cav-render/src/hdr.rs`
- **Changes:**
  - Merged `clear`, `histogram`, and `reduce` compute dispatches into a single `wgpu::ComputePass` (`"auto exposure"`, `FrameTiming` scope `"gpu.auto_exposure"`), cutting compute pass begins from `3 -> 1` per frame while keeping all `3` dispatches ordered cleanly by WebGPU implicit pass barriers.
  - Added `last_uniform` dirty-checking to `AutoExposureGpu` (`32 B` `AutoExposureUniform`) and `HdrPipelines` (`64 B` `HdrFinalUniform`), eliminating `96 B/frame` of steady-state uniform `write_buffer` calls.

---

## 5. `lighting-plaza` Night Radiance Calibration

- **File:** `scenes/library/lighting-plaza.ron`
- **Change:** Recalibrated emissive glow materials and bloom strength for moonlit night exposure (`sun_altitude_deg: -14.0`, `moon_altitude_deg: 26.0`, `precipitation_mm_h: 1.5`, `ground_wetness: 0.85`):
  - `lamp-glow.glow.radiance`: `0.06` -> `0.0032`
  - `window-glow.glow.radiance`: `0.015` -> `0.0009`
  - `lantern-cool.glow.radiance`: `0.05` -> `0.0030`
  - `post.bloom.strength`: `0.04` -> `0.03`

---

## 6. Verification Summary

- **Hardware GTX 1660 SUPER GPU suites (`cargo nextest run -j 1 -p cav-render --test gpu_day_sweep --test gpu_clouds`):**
  - `gpu_clouds`: **10/10 passed** (including `CD-1`, `CD-2`, `CD-3`, `CD-4`, `C1`, `C2`, `CS`).
  - `gpu_day_sweep`: **5/5 passed** (`gpu_day1` across all 4 weathers × 288 5-min steps `<= 0.1 EV`, `gpu_day2..5` passed).
- **Formatting, linting, WASM & CPU test suites (`cargo-s25.ps1`):**
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets --quiet -- -D warnings`
  - `cargo clippy --target wasm32-unknown-unknown -p cav-app --no-default-features --lib --bins --quiet -- -D warnings`
  - `cargo nextest run -p cav-core -p cav-render -p cav-sim -p xtask -E 'not test(gpu_) and not test(slow_)'`
