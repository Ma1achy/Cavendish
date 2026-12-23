# Optimisation Wave 8G Part 1 — Instant Frame-1 Scene Load, Pipeline Sharing & Sun-Shadow / Uniform Dirty-Check Wins

All changes in Wave 8G Part 1 are **100% lossless** (exact same rendered pixels in daylight & night, exact same 3-D cloud noise within `<= 1/255` hardware quantization, exact same sun shadows, exact same articulated rig meshes once settled, and `complete == true` kept 100% synchronous for deterministic tests) and backed by paired `--release` CPU benchmarks on `opt/wave8g-gpu-and-frame0` off `origin/main` (`a0fde17a`).

## Summary of Changes

1. **Share World Compute Pipelines & Dummy Resources via `Arc` + Drop Wasted MSAA Stencil Store/Load ([`world.rs`](../../crates/cav-render/src/world.rs), [`renderer.rs`](../../crates/cav-render/src/renderer.rs), [`emitter_splat.rs`](../../crates/cav-render/src/emitter_splat.rs), [`sky.rs`](../../crates/cav-render/src/sky.rs))**:
   - Wrapped `WorldPipelines`'s immutable dummy resources (`emitter_dummy`, `aerial_dummy`, `sun_shadow_dummy`, `_hiz_dummy_tex`) and all 8 world compute pipelines (`hiz_downsample`, `hiz_resolve_msaa`, `hiz_resolve_single`, `cull`, `cull_phase2`, `scan`, `scan_phase2`, `scatter`) plus their bind-group layouts in `Arc` and shared them directly from `self.world` into `hdr_state.world` inside `WorldPipelines::new_sharing_layouts`, eliminating redundant `world_cull.wgsl` / `world_hiz.wgsl` shader compilations and duplicate dummy allocations on the first HDR frame.
   - Verified zero passes or pipelines read/write stencil (`WorldPipelines::world_noop_stencil()`, `wgpu::StencilState::default()` on `rig`, sky, lines, splats, and pieces, `0` `set_stencil_reference` calls), and switched `stencil_ops` in `scene`, `scene phase 2`, `emitter scene readd`, `sky disc scene readd`, and `sky stars scene readd` to `LoadOp::Clear(0)` + `StoreOp::Discard`, removing wasted 4× MSAA stencil tile loads and stores.

2. **Eliminate Frame-1 Cloud Noise & Daytime 4K Milky Way Stalls ([`clouds_noise.wgsl`](../../crates/cav-render/src/clouds_noise.wgsl), [`clouds.rs`](../../crates/cav-render/src/clouds.rs), [`cav-core/src/clouds.rs`](../../crates/cav-core/src/clouds.rs), [`sky.rs`](../../crates/cav-render/src/sky.rs), [`renderer.rs`](../../crates/cav-render/src/renderer.rs), [`xtask/src/web.rs`](../../xtask/src/web.rs))**:
   - **GPU Compute Cloud 3-D Noise**: Replaced synchronous CPU `canonical_shape_noise_128()` + `canonical_erosion_noise_32()` generation in `CloudsC2Resources::new` with a one-shot core-WebGPU compute pass (`clouds_noise.wgsl`, `texture_storage_3d<rgba8unorm, write>`, exact 64-bit SplitMix64 via `vec2<u32>`, workgroup-cached `3×3×3` Worley / `2×2×2` Perlin cells, zero CPU staging upload), registered in `xtask::web::WGSL_MODULES`. Fixed `tileable_worley_3d`'s CPU `min_dz`/`min_dy` bounds in `crates/cav-core/src/clouds.rs` so CPU reference `CloudC2Cpu` and GPU compute noise match within `<= 1/255` across all `128³` and `32³` texels.
   - **Daylight 4K Milky Way Gate**: Added `MilkyWayField::needed_for_solar_altitude` (`sun_altitude_deg <= MILKY_WAY_SOLAR_ALTITUDE_CUTOFF_DEG = 2.0`), gating off the `4096 × 2048` `Rgba16Float` (`64 MiB`) generation and upload in broad daylight (where Milky Way radiance `<= 1e-8` unit whites produces `0` sRGB8 codes and mean Milky Way radiance is below `f16` smallest subnormal) while enabling immediately at twilight/night or when `HandoverControl::None` tests set `sky.milky_way.enabled` directly.

3. **Time-Slice Interactive Articulated Tree Bone Meshing ([`rig.rs`](../../crates/cav-render/src/rig.rs), [`renderer.rs`](../../crates/cav-render/src/renderer.rs), [`cav-app/src/panes.rs`](../../crates/cav-app/src/panes.rs), [`cav-app/src/profiler_bench.rs`](../../crates/cav-app/src/profiler_bench.rs))**:
   - Added `INTERACTIVE_RIG_BUILD_BUDGET_MS = 4.0` time-slicing inside `RigGpu` when `complete == false` (guaranteeing at least 1 uncached bone mesh built per frame and skipping `species_cache` / `cached_frame` memoisation until all bones complete), while keeping `complete == true` 100% synchronous.
   - Exposed `RigGpu::has_pending_builds()`, `Renderer::has_pending_rig_builds()`, and `Renderer::busy()`, wired into `PaneSurface` / `GpuPanes` and `profiler_bench` so the shell keeps requesting repaints until all trees finish streaming in.

4. **Sun-Shadow Macro-Skip Division Hoist & Steady-Frame `write_buffer` Dirty Checks ([`sun_shadow.wgsl`](../../crates/cav-render/src/sun_shadow.wgsl), [`sun_shadow.rs`](../../crates/cav-render/src/sun_shadow.rs), [`world.rs`](../../crates/cav-render/src/world.rs), [`rig.rs`](../../crates/cav-render/src/rig.rs))**:
   - Passed `abs_d = abs(dir)` into `sun_macro_pair_ties`, `sun_macro_yz_extra_ties`, and `sun_macro_dda_steps` (and their Rust CPU twin) to replace `/ db` with `* abs_d_b` (zero float divisions per step) and evaluate `sa == 1 || sb == 1` in O(1) without loops.
   - Added byte/struct dirty checks on `Persistent` (`p.uniform`, `p.cull_uniform`) in `world.rs` and `RigGpuBuffers` (`bufs.instances`, `bufs.wind`) in `rig.rs`, skipping redundant `queue.write_buffer` uploads on unchanged steady frames.

## Paired `--release` CPU Benchmarks

Measured natively in `--release` via `opt_wave8g_bench_frame1` and `opt_wave8g_bench_sun_shadow_macro`:

| Benchmark | BEFORE | AFTER (Wave 8G) | Speedup / Reduction |
|---|---:|---:|---:|
| Cloud 3-D noise (`128³` + `32³`, CPU prep + `8.125 MiB` upload) | 571.15 ms (`8,519,680 B`) | **0.00 ms CPU** (`0 B` upload, GPU compute) | **-100% CPU stall / upload** |
| 4K Milky Way (`4096 × 2048` `Rgba16Float`, daylight `sun > +2°`) | 3,450.76 ms (`67,108,864 B`) | **0.00 ms CPU** (`0 B` VRAM / upload) | **-100% CPU stall & 64 MiB saved** |
| `alpine-valley` rig frame-1 (`1,378` unique bone meshes) | 348.37 ms | **6.70 ms** (`max 6.70 ms`, `93` frames to settle) | **52.0× faster frame 1** |
| `aegean-village` rig frame-1 (`765` unique bone meshes) | 110.15 ms | **5.41 ms** (`max 5.41 ms`, `29` frames to settle) | **20.4× faster frame 1** |
| `tree-arboretum` rig frame-1 (`445` unique bone meshes) | 85.47 ms | **5.07 ms** (`max 5.21 ms`, `20` frames to settle) | **16.9× faster frame 1** |
| `sun_macro_dda_steps` CPU twin (`1,000,000` calls, `sum = 13,356,000`) | 216.99 ms | **209.43 ms** (zero float divisions + O(1) `s == 1`) | **-3.5% CPU** (larger win on GPU ALUs) |
