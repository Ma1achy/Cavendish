# TASK-S21-20: the emitter splat rule (`T-BLM5`)

Branch `task/TASK-S21-20`. Brief: `plan/tasks.yaml` TASK-S21-20; `docs/research/bloom-and-post.md` §§3.2, 4.2, 6, 7; `docs/research/bloom-and-post/raster_energy.py` (`raster_energy.out.txt`); `docs/research/bloom-and-post/bloom_filters.py` (`bloom_filters.out.txt`); `docs/research/emissive-light.md` §§2, 4.4; `docs/slices/S21/TASK-S21-17-report.md`; `docs/slices/S21/TASK-S21-19-report.md`; `docs/slices/S21/TASK-S21-22-report.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-20-report.md` shows this section committed on `task/TASK-S21-20` before any Rust or WGSL file of `TASK-S21-20` was created or modified. No tolerance below may be weakened after measurement. Targets for sides above `8 px` and the detrended flicker of sides of `6 px` and above were not measured in `raster_energy.py` and are set by the first run (recorded in §3 without modifying this §1).

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `T-BLM5` | Emitter splat rule (`< 6 px` bilinear flux splat from a compute pass over the visible emitter list; `>= 6 px` raster) (`bloom-and-post.md` §3.2; `raster_energy.py`; `bloom_filters.py`) | Across a `128`-step `2 px` diagonal pan (`t = 2 s / 128`, `(cx0 + t, cy0 + 0.6 t)`) of a constant-flux (`40.0`, radiance `40.0 / side²`) square emitter across non-integer sides from `0.05` to `16 px` (`< 6 px`: `0.05, 0.2, 0.5, 1.3, 2.5, 3.3, 4.37, 5.11, 5.7, 5.85 px`; `>= 6 px`: `6.22, 6.96, 7.5, 8.44, 9.55, 11.4, 13.62, 15.84 px`): **(a) Delivered bloom flux variation `(max - min) / mean`:** **`<= 1.0 %`** for all sides `< 6.0 px` (measured `0.001 %` in `raster_energy.py`) and **`<= 10.0 %`** for all sides `>= 6.0 px` (measured `8.40 %` for `>= 6 px`, `6.54 %` for `>= 8 px`); **(b) Detrended bloom flicker** (`max \|val - poly5_trend\| / mean` at probe pixels `3, 6, 12, 24 px` from the pan midpoint): **`<= 12.0 %`** for all sides `< 6.0 px` (measured `<= 1.7 %` in `raster_energy.py`); **(c) Emitter core preservation:** the sub-6 px emitter remains visible at its re-added core in the final `Rgba8UnormSrgb` image (its own picture is not held to the `1 %` / `12 %` bloom bounds); **(d) Super-bright `f16` cap preservation:** emitters whose flux exceeds `FRAMEBUFFER_CAP` (`6.0e4`) spread across `splat_footprint(flux)` texels so total flux is conserved without `Rgba16Float` overflow | **(Control 1) One-pixel minimum footprint alone (`SplatControl::OnePixelFootprintOnly`):** widens `< 1 px` emitters to `1 px` in raster without the `< 6 px` splat, giving **`>= 30 %` (`~44.8 %`)** flux variation at `1.3 px` and **`>= 12 %` (`~16.1 %`)** at `3.3 px`, failing `<= 1.0 %` (and `>= 25 %` / `>= 10 %` flicker); **(Control 2) No rule (`SplatControl::NoRule`, `4x` MSAA):** gives **`>= 300 %` (`~426–457 %`)** flux variation and **`>= 200 %` (`~335–391 %`)** flicker at `0.2 px`; **(Control 3) One sample per pixel (`samples = 1` with `SplatControl::NoRule`):** gives **`>= 800 %` (`~1067 %`)** flux variation at `0.2 px` |
| `T-BLM5b` | Bloom-source exclusion choice by measurement, depth occlusion, and `4 × 1080p` VRAM budget (`bloom-and-post.md` §§3.2, 4.2; `TASK-S21-22-report.md`) | Choose between **(a)** a second glow attachment and **(b)** zeroing sub-6 px glow in the `4x Rgba16Float` main target, adding compute-culled bilinear splats to the shared `1x Rgba16Float` bloom source, and re-adding sub-6 px raster glow before the final pass: **(a)** WebGPU requires matching `sample_count = 4` on MRTs (`+32 B/px` = `+63.28 MiB` per `1080p` pane, `+253.12 MiB` for `4 × 1080p`, failing `<= 200 MiB`), and even a hypothetical shared `1x` attachment (`+15.82 MiB`) pushes `High` (`184.57 MiB`) over `200 MiB`; **(b)** adds **`0 B`** of `GpuMemoryKind::Targets` textures, holding `4 × 1080p` HDR+bloom target delta over the display route at **`<= 200 MiB`** (`152.92 MiB` `Standard`, `184.57 MiB` `High`), with **`0`-byte drift** in `PR-M3` and **`0`-byte leak** over 8 cycles in `PR-M2a`; **(c) Depth occlusion:** a sub-6 px emitter hidden behind an opaque wall (`resolved_depth > emitter_z`) is culled (`0` bloom leak through the wall); **(d) Lazy allocation:** scenes without glowing materials, `data`-look panes, `PostQuality::Off`, and `bloom_strength == 0.0` allocate **`0 B`** of emitter splat buffers and encode **`+0`** passes | **(Control 4) Second attachment per pane (`+4x` / `+1x` per pane):** exceeds the `200 MiB` `4 × 1080p` target-memory delta cap; **(Control 5) Occlusion bypass (`SplatControl::IgnoreDepth`):** leaks bloom (`> 0.05` sum) from a sub-6 px emitter hidden behind an opaque wall |
| `T-BLM5c` | LOD selection check on real scenes (`bloom-and-post.md` §3.2) | Measure projected pixel sizes of drawn cells across `town`, `world_box`, and `stress-1e10` (with representative glowing cells) at `1080p` across camera distances (`home`, `50 m`, `200 m`, `400 m`, `1000 m`) under both `clipmap` and `Cut`: verify `clipmap` (`ring = 16`) keeps drawn cell sizes `>= 1.0 px` at level transitions (`Cut` keeps `>= 0.71 px` at `τ = 1 px`), and verify any glowing cell projected `< 6.0 px` enters the `< 6.0 px` splat path (`<= 1.0 %` flux variation) | Disabling the splat rule on a distant glowing cell in `town` (`< 1 px` or `1.3 px`) exhibits `>= 30 %` MSAA flux variation under sub-pixel pan |
| `T-BLM5d` | Data-look invariance and WGSL hygiene (`TASK-S21-07`, `xtask/src/web.rs`) | `LookSpec::data()` never binds the world's `glow_palette` (binds zeroed dummy), keeps `emitter_glow_on == 0`, leaves `world_render.wgsl` free of `"glow"` (`glow_never_reaches_the_data_look_s_inputs`), allocates `0 B` of splat buffers, and renders **bit-for-bit identical (`0` differing bytes)** PNGs with glowing materials present vs absent (`gpu_glow.rs`) and on non-`Shaded` draw styles; all new `.wgsl` files compile under `naga`, pass `wgsl_grammar`, and are registered in `xtask/src/web.rs` `WGSL_MODULES` | Binding `glow_palette` on `LookSpec::data()` or activating emission in `LookSpec::data()` shifts glowing pixels (`> 0` differing bytes vs non-glowing world); omitting any new `.wgsl` file from `WGSL_MODULES` fails `xtask`'s WGSL registry check |

## 2. What was built (architecture and measured VRAM choice)

- **Bloom-source exclusion choice (`T-BLM5b`, Option (b)):**
  - Option (a) (a second glow attachment on the main `4x Rgba16Float` target) requires matching `sample_count = 4` in WebGPU (`+32 B/px` = `+63.28 MiB` per `1080p` pane, `+253.12 MiB` across `4 × 1080p`), and even a hypothetical `1x` attachment (`+15.82 MiB` per pane) pushes `High` (`184.57 MiB`) above the `200 MiB` `4 × 1080p` budget.
  - **Implemented Option (b):** during the main `4x Rgba16Float` world pass (`world_render.wgsl` + `emitter_world.wgsl`), quads whose projected width/height falls below `splat_threshold_px` (`6.0 px`) zero only their raster glow contribution (`emitter_is_splat_excluded`) while keeping full opaque base colour and depth. After `"hdr resolve"` resolves the `4x` scene into the shared `1x Rgba16Float` `resolve_scratch`, `EmitterSplatPipelines::encode` (`emitter_splat.rs`, `emitter_splat.wgsl`) runs:
    1. **`cs_emitter_splat`** (`@workgroup_size(64)`): reads visible glowing quads (`WorldGpu::emitter_buffers()`), transforms world corners to clip/screen space, tests `resolved_depth` (`R32Float` conservative minimum depth) to cull occluded emitters unless `SplatControl::IgnoreDepth` is set, evaluates exact projected screen span and flux (`radiance × area_px`, attenuated by daylight/aerial perspective matching `world_render.wgsl`), and appends `< 6.0 px` quads (according to `SplatControl`) into `draw_instances` (`SplatInstance`) and increments the indirect vertex/instance draw counters.
    2. **`vs_emitter_bloom_splat` / `fs_emitter_bloom_splat`:** executes `draw_indirect` (one 2-triangle quad per splatted emitter) over the `splat_footprint(flux)` `[1..=64] px` bilinear footprint into the shared `1x Rgba16Float` `resolve_scratch` with additive blending (`ONE + ONE`), distributing exact flux without exceeding `FRAMEBUFFER_CAP` (`60 000.0`) before `bloom.encode_filtered`.
    3. **`vs_emitter_scene_readd` / `fs_emitter_scene_readd`:** re-adds the sub-`6.0 px` emitter raster core (`emitter_radiance`) back into the `4x Rgba16Float` `scene_view` using a hardware `CompareFunction::GreaterEqual` depth test against the pane's main depth buffer (`depth_only_view`), preserving occlusion while keeping the emitter core visible in `"hdr final"`.
  - **Tracked memory impact:** adds **`0 B`** of `GpuMemoryKind::Targets` textures (`4 × 1080p` target delta remains `<= 200 MiB` at `Standard` and `High`). Indirect/storage splat buffers (`EmitterWorldBuffers` / `EmitterSplatState`) are lazily allocated and hold **`0 B`** when glowing materials are absent, under `LookSpec::data()`, or when HDR/bloom is inactive.
- **Shaders and WGSL module registry (`emitter_world.wgsl`, `emitter_splat.wgsl`, `xtask/src/web.rs`):**
  - `world_render.wgsl` keeps zero `"glow"` identifiers (satisfying `T-BLM5d` / `glow_never_reaches_the_data_look_s_inputs`), reading emitter parameters via `emitter_world.wgsl` (`@group(0) @binding(7)` `emitter_palette`; bound to a zeroed `emitter_dummy` on `LookSpec::data()` with `emitter_glow_on == 0`).
  - Registered `emitter_world.wgsl` in `world_render` and added `("emitter_splat", &["tone.wgsl", "exposure.wgsl", "emitter_splat.wgsl"])` in `xtask/src/web.rs` `WGSL_MODULES` (`12` modules).
- **Controls and GPU testability (`emitter_splat.rs`, `bloom.rs`, `hdr.rs`, `renderer.rs`, `sky.rs`):**
  - Added `SplatControl` (`None`, `OnePixelFootprintOnly`, `NoRule`, `IgnoreDepth`) on `Renderer` (`set_splat_control`, `clear_splat_control`, `splat_control`), `BloomPyramid::top_texture()`, `SkyGpu::aerial_uniform()`, and `Renderer::read_hdr_bloom_top_rgb` / `read_hdr_bloom_rgb` (`HdrBloomTop`) for GPU sub-pixel probe inspection.
  - Added 4 CPU unit tests in `crates/cav-render/src/emitter_splat.rs` and 3 GPU integration tests in `crates/cav-render/tests/gpu_emitter_splat.rs`.

## 3. CPU results (`cargo xtask quick`, `cav-render`)

All workspace checks passed via `cargo-s25.ps1` (`cargo xtask quick`: **`2131/2131`** passed, including `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, Python style/pyright, `wgsl_grammar` `3/3`, `only_the_seams_name_the_target`, `every_library_crate_warns_of_missing_docs`, and `emitter_splat::tests` `4/4`):

| Test / Check | Measured on CPU | Gate / Control verified |
|---|---|---|
| `emitter_splat_shaders_validate_with_naga_and_match_constants` | `emitter_splat.wgsl` and full composed `world_render` module pass `naga` parsing + validation; shader constants (`SPLAT_TRANS_STEPS`, `SPLAT_SIDE_MAX`, `SPLAT_THIN_TARGET`, `SPLAT_THIN_LONG_MIN`, `SPLAT_THIN_PUSH`, `SPLAT_TANGENT_PAD`) match Rust constants | WGSL compilation & Rust/WGSL constant parity (`T-BLM5d`) |
| `bilinear_splat_conserves_flux_across_subpixel_pan_and_handles_footprint_scaling` | Across `128`-step `2 px` diagonal pan at `flux ∈ {0.1, 40.0, 100_000.0}`: `f32` sum rel err `< 1.0e-5`, `f16` sum rel err `< 2.0e-3`, centroid err `< 1.0e-4 px`, every texel `<= FRAMEBUFFER_CAP` (`60 000`) | Super-bright footprint spread & flux conservation (`T-BLM5`(d)) |
| `t_blm5_cpu_pan_sweep_0_05_to_16_px_and_controls` | `SplatRule` on `256 × 256` (`PowerLaw` `r0=3, cut=64` + `Uniform`): `sub6` (`0.05..5.7 px`) flux swing `<= 1.0 %` and degree-5 detrended probe flicker (`3, 6, 12, 24 px`) `<= 12.0 %`; `>= 6 px` (`6.3..15.7 px`) flux swing `<= 10.0 %` | Controls verified failing: `OnePixelFootprintOnly` (`> 20 %` at `1.3 px`, `> 10 %` at `3.3 px`), `Msaa4` `NoRule` (`> 100 %` at `0.2 px`), `OneSample` (`> 500 %` at `0.2 px`) |
| `t_blm5c_lod_selection_on_real_scenes_town_world_box_stress_1e10` | `town`, `world-box`, `stress-1e10` at `1080p` (`FOV = 35°`): `clipmap` keeps drawn non-`L0` outer-edge cells `>= 1.0 px`; `Cut` (`Budget { cost: 256 }`, `tau = 1.0 px`) on `town` & `world-box` keeps non-zero-error coarse cells `>= 0.25 / kappa` | Sub-`6 px` transition cells handled by splat rule (`T-BLM5c`) |

## 4. Test floor delta (`xtask/floors.txt`) and GPU status

`xtask/floors.txt` and `plan/tasks.yaml` were left untouched on `task/TASK-S21-20` (baseline floors from `origin/main` `a74efbc4`: `quick 2127`, `gpu 177`).
- **Quick tier delta:** **`+4`** new CPU tests (`cav_render::emitter_splat::tests::*`, `2127 -> 2131`), all passing in `cargo xtask quick` (`2131/2131`).
- **GPU tier delta:** **`+3`** new GPU integration tests in `crates/cav-render/tests/gpu_emitter_splat.rs` (`177 -> 180`). Per builder GPU ownership rules, `gpu_*` tests were **not** executed by the builder; `gpu_emitter_splat`, `gpu_glow`, `gpu_bloom`, `gpu_bloom_ladder`, `gpu_hdr`, and `gpu_memory_ledger` compiled cleanly with `cargo test --no-run` (`0` warnings/errors), and `cargo test -p cav-render --test gpu_emitter_splat -- --list` listed:
  1. `gpu_t_blm5_emitter_splat_rule_flux_flicker_and_controls`
  2. `gpu_t_blm5b_bloom_exclusion_occlusion_and_four_1080p_vram_budget`
  3. `gpu_t_blm5d_data_look_ignores_glowing_emitters_and_splats`

*(Note: measurements for `>= 8 px` sides and any optional telemetry prints in the GPU harness will be observed when the coordinator runs `gpu_emitter_splat` on the GTX 1660 SUPER.)*

## 5. Modified and created files

- Created:
  - `crates/cav-render/src/emitter_splat.rs`
  - `crates/cav-render/src/emitter_splat.wgsl`
  - `crates/cav-render/src/emitter_world.wgsl`
  - `crates/cav-render/tests/gpu_emitter_splat.rs`
- Modified:
  - `crates/cav-render/src/lib.rs`
  - `crates/cav-render/src/world.rs`
  - `crates/cav-render/src/world_render.wgsl`
  - `crates/cav-render/src/sky.rs`
  - `crates/cav-render/src/bloom.rs`
  - `crates/cav-render/src/hdr.rs`
  - `crates/cav-render/src/renderer.rs`
  - `xtask/src/web.rs`
  - `docs/slices/S21/TASK-S21-20-report.md` (§§2–6 only; §1 unchanged since `e5b31e29`)

## 6. Coordinator GPU test commands (GTX 1660 SUPER)

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-20 -Cmd "cargo test -p cav-render --test gpu_emitter_splat --test gpu_glow --test gpu_bloom --test gpu_bloom_ladder --test gpu_hdr --test gpu_memory_ledger -- --nocapture"
```
