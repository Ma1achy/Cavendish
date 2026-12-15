# TASK-S21-03: Direct sun cast shadows through a camera-centred coarse occupancy volume

Branch `task/TASK-S21-03`. Brief: `plan/tasks.yaml` TASK-S21-03; `docs/research/voxel-lighting.md` §§5.2, 8, 9, 10 (test 8, 9);
`docs/slices/S21/TASK-S21-11-report.md`; `docs/extending/a-look-layer.md`.

## 1. Pre-registered pass criteria (committed before any engine or shader code)

`git log -- docs/slices/S21/TASK-S21-03-report.md` shows this section committed on `task/TASK-S21-03`
before any Rust or WGSL file of `TASK-S21-03` was created or modified. No tolerance below may be
weakened after measurement.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `SS-1` | `LookSpec::sun_shadows` as data, schema, `ResolvedLook`, and `lit:` badge (`a-look-layer.md`) | (a) `LookSpec` gains `sun_shadows: bool` (`#[serde(default, skip_serializing_if = "std::ops::Not::not")]`, `false` in `LookSpec::data()` writing `"{}"` / `"()"`, `true` in `LookSpec::beauty()`, included in `LookSpec::is_data_layers()`); (b) `LookSpec::layers()` adds `"sun_shadows"` with `shifts_colours: true`; `every_field_of_the_record_is_a_layer`, `every_path_gets_and_sets`, and `every_schema_field_has_a_widget` pass, and RON/JSON round-trips hold; (c) `ResolvedLook::of` sets `sun_shadows = (style == DrawStyle::Shaded) && look.sun_shadows`, and `cav_render::look::badge` reports `"sun_shadows"` over a colour map when `world_drawn` | (i) `LookSpec::data()` and non-`Shaded` styles (`Flat`, `Wireframe`, `XRay`, `Paper`) resolve `sun_shadows == false` and emit no badge; (ii) omitting `"sun_shadows"` from `LookSpec::layers()` fails `every_field_of_the_record_is_a_layer` |
| `SS-2` | Data-look, non-`Shaded`, and sun-shadows-off byte invariance with `0` bytes allocated (`voxel-lighting.md` §8) | When `ResolvedLook::sun_shadows == false` (`LookSpec::data()`, `None`, non-`Shaded` styles, or `LookSpec { sun_shadows: false, ..LookSpec::beauty() }`), `WorldGpu` allocates **`0` bytes** for the sun-shadow occupancy volume (`sun_shadow_bytes() == 0`), binds the zeroed dummy group, and renders **byte-for-byte identical** pixels (`0` differing bytes) to pre-shadow draws on `world_box`, `town`, `town-colour`, and `thin3d`, including after a `sun_shadows: true` beauty draw on the same `Renderer` | (i) `LookSpec::beauty()` (`sun_shadows: true`) in `DrawStyle::Shaded` on a scene with a shadow-casting wall allocates the `6 MiB` occupancy buffer and darkens shadowed pixels by `>= 10` sRGB codes relative to `sun_shadows: false`; (ii) forcing `sun_shadow` active on `Flat` or `data()` alters pixels instead of preserving byte identity |
| `SS-3` | Cast shadow accuracy against CPU `Occupancy::cast` / `BlockGrid` twin across `level == 0` chunks and `level >= 1` coarse bricks (`voxel-lighting.md` §5.2, §10 test 8) | Reusing `ShadowWindows` / `BlockGrid` (`256^3` toroidal bit-grids at 3 levels `[base, base + 2, base + 4]`) populated from `WorldFrame` chunks and coarse bricks, the GPU fragment march (`sun_shadow.wgsl`) matches the CPU `f32` twin (`sun_shadow.rs`) within **`<= 2` sRGB codes** per channel and matches `Occupancy::cast` shadow boundaries (wall of height `H` at elevation `theta` casts a shadow of length `H / tan(theta)` within `+-1` voxel; overhang casts shadow underneath; coarse bricks cast shadows across `level == 0` and `level >= 1` joins). Consecutive frames are byte-identical, and `PR-M3` `GpuLedger` matches `wgpu` backend counters with zero drift over 8 cycles | (i) Shifting the shadow window by 1 block or turning `sun_shadows: false` moves/removes the shadow (`> 10` sRGB codes in the umbra); (ii) omitting coarse `frame.bricks` from `ShadowWindows` leaves coarse-brick scenes (`level >= 1`) unshadowed (`> 10` sRGB codes error in shadow); (iii) altering `sun_shadow.wgsl` constants or removing the include fails `naga` validation / literal tests |
| `SS-4` | Zero self-shadowing acne on sunlit flat surfaces and back-face terminator (`voxel-lighting.md` §5.2, §10 test 8) | Across flat sunlit faces (`dot(n, sun_dir) > 0`) on all 6 axes (`+-X, +-Y, +-Z`), on both `level == 0` chunks and `level >= 1` coarse bricks, at both steep (`60 deg`) and grazing (`10 deg`) elevations, **`0`** sunlit flat-surface fragments self-shadow (`acne_count == 0` on `10 000`-point CPU sweep and `<= 1` sRGB code vs unshadowed twin on `1x` / `4x` MSAA GPU renders); faces with `dot(n, sun_dir) <= 0` skip the ray (`0` steps) | `SunShadowControl::ZeroOffset` (disabling the normal/cell offset and self-block skip) produces self-shadowing acne (`> 5 %` of sunlit flat fragments falsely shadowed on CPU and `> 50` darkened pixels on GPU) |
| `SS-5` | Bounded loop steps (`MAX_SUN_SHADOW_STEPS = 128`) and graceful volume-edge fade (`EDGE_FADE_BLOCKS = 16`) | Every loop in `sun_shadow.wgsl` has a compile-time hard bound (`<= MAX_SUN_SHADOW_STEPS = 128`, verified by source scan with zero `loop`/`while`), and `sun_shadow.wgsl` is registered in `xtask/src/web.rs` `WGSL_MODULES` and validates under `naga`. Inside the coarsest level (`edge_dist <= 112` blocks), shadow is exact (`0.0` or `1.0`); across the outer `EDGE_FADE_BLOCKS = 16` blocks (`112..128`), shadow fades smoothly to `1.0` (unshadowed) with no hard step discontinuity | (i) `SunShadowControl::HardEdgeClip` (disabling the outer 16-block fade) opens a hard step (`> 10` sRGB codes across 1 block) at the volume edge; (ii) an unbounded `loop` fails the shader loop-bound scan |
| `SS-6` | Per-frame ray/step budget cap (`SunShadowBudget`) with cap badge (`voxel-lighting.md` §5.2, §9, §10 test 9) | `SunShadowBudget` enforces per-frame `max_rays_per_frame` (default `1920 * 1080 = 2 073 600` rays/frame) and `max_steps_per_frame` (default `2 073 600 * 128`), clamping `effective_steps` deterministically (zero fixed-camera flicker) and emitting `"sun shadows capped: ..."` in `WorldGpu::notes` whenever the budget binds. On GPU, a tight budget (`max_steps = 8` or `max_rays_per_frame = 3 600` on `320 x 180`) clips long distant shadows and surfaces the cap badge, while lifting the budget restores full shadows and clears the badge | `SunShadowControl::IgnoreBudgetCap` leaves long shadows unclipped and emits no cap badge even when `pixels > max_rays_per_frame` or `steps > max_steps_per_frame` |

## 2. What was built

- **Shared `BlockGrid` & `ShadowWindows` reuse (`crates/cav-sim/src/world/light/shadow.rs`, `crates/cav-render/src/light_shadow.rs`)**:
  - Extracted fast word-wise `BlockGrid::fill_box` and exposed `BlockGrid::set_box(lo, hi)` alongside `clear_box`, verified across toroidal wrap-around boundaries (`set_box_and_clear_box_match_per_block_set_across_toroidal_wrap`).
  - Extended `ShadowWindows` (`TASK-S21-11`) with `with_levels`, `set_levels`, `sync_box_with`, `resident`, and `grid_mut_dirty` so sun shadows reuse the exact same toroidal `256³` bit-grid window infrastructure without duplicating window eviction or toroidal bookkeeping.
- **Look data, schema & resolution (`crates/cav-sim/src/look.rs`, `crates/cav-render/src/look.rs`)**:
  - Added `LookSpec::sun_shadows: bool` (`false` in `LookSpec::data()`, `true` in `LookSpec::beauty()`, `#[serde(default, skip_serializing_if = "std::ops::Not::not")]`, included in `is_data_layers()` and `layers()` with `shifts_colours: true`).
  - Added `ResolvedLook::sun_shadows = (style == DrawStyle::Shaded) && look.sun_shadows` and updated `cav_render::look::badge`.
- **Sun shadow CPU twin, budget planner & `@group(3)` GPU module (`crates/cav-render/src/sun_shadow.rs`, `crates/cav-render/src/sun_shadow.wgsl`)**:
  - Implemented `SunShadowWindows` (`sync_world_frame` stamping both `frame.chunks` and `frame.bricks` while skipping brick sub-cells overlapped by finer resident nodes so coarse bricks never smear fine chunks), `choose_shadow_levels` (target-centred `[base, base + 2, base + 4]`), `lower_uniform` (`128`-byte `SunShadowUniform`), and exact `f32` CPU twin `trace_cpu`.
  - Implemented `SunShadowBudget` (`DEFAULT_MAX_FRAME_SHADOW_RAYS = 1920 * 1080`, `MAX_SUN_SHADOW_STEPS = 128`, `MAX_LEVEL_STEPS = 64`, `EDGE_FADE_BLOCKS = 16.0`), deterministic `SunShadowPlan` with `"sun shadows capped: ..."` note, lazily allocated `SunShadowGpu` (`SUN_SHADOW_BUFFER_BYTES = 6 MiB`, `0` bytes allocated via `SunShadowDummy` when `sun_shadows` is off or non-`Shaded`), and `SunShadowControl` planted controls (`ZeroOffset`, `HardEdgeClip`, `OmitCoarseBricks`, `ShiftWindowOneBlock`, `IgnoreBudgetCap`, `ForceOnDataLook`).
  - Registered `"sun_shadow.wgsl"` in `xtask/src/web.rs` `WGSL_MODULES`.
- **World renderer & shader integration (`crates/cav-render/src/{world,renderer,lib}.rs`, `daylight.wgsl`, `world_render.wgsl`)**:
  - Bound `@group(3)` across `WorldPipelines`, added `WorldGpu::sun_shadow_budget`, `sun_shadow_bytes()`, `sun_shadow_windows()`, and `Renderer::sun_shadow_bytes()`.
  - Added `daylight_light_shadowed` (`daylight.wgsl`) and `shade_ao_shadowed` (`sun_shadow.wgsl`, leaving `ao.wgsl`'s untouched `shade_ao` intact) so `sun_vis` attenuates only the direct sun beam and never alters sky ambient or `light_irradiance`.
- **GPU verification suite (`crates/cav-render/tests/gpu_sun_shadows.rs`)**:
  - Added `+3` GPU tests (`gpu_ss2_...`, `gpu_ss3_ss4_...`, `gpu_ss5_ss6_...`), compile-checked via `--no-run` for coordinator execution on GTX 1660 SUPER.

## 3. CPU results (`cargo xtask quick`, `cav-sim`, `cav-render`, `cav-app`, `xtask`)

All checks ran through `C:\src\Cavendish-orch\cargo-s25.ps1` after the final code edit:

| # | Measured on CPU | Criterion | Paired failing control (measured) |
|---|---|---|---|
| `SS-1` | `LookSpec::data()` omits `sun_shadows` (`"{}"` / `"()"`); `LookSpec::beauty()` serialises `"sun_shadows":true`; `every_field_of_the_record_is_a_layer`, `every_path_gets_and_sets`, `every_schema_field_has_a_widget`, `cav_render::look::tests::sun_shadows_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field`, `cav-app` (`72/72` in `xtask`), and `cav-sim` (`502/502` lib tests + integration binaries) pass | `LookSpec::sun_shadows`, schema, widgets, `ResolvedLook`, and `lit:` badge | `LookSpec::data()` and non-`Shaded` styles (`Flat`, `Wireframe`, `XRay`, `Paper`) resolve `sun_shadows == false` and emit no badge |
| `SS-2` | `SunShadowUniform::off()` is `128` zero bytes (`bytemuck::bytes_of` all `0`); `trace_cpu(&off, ...)` returns `1.0` cleanly | Off uniform all zero, `0` shadow-volume bytes until active | GPU control (`SunShadowControl::ForceOnDataLook` + beauty `sun_shadows: true`) encoded in `gpu_ss2` |
| `SS-3` | Floor + solid wall (`H = 1.0 m` at `pitch = 0.1 m`, `45°` sun) matches `Occupancy::cast` on every floor sample `vx = 0..30` (`err < 1e-5`); overhang eave (`x = 14..18, z = 10..12`) casts `< 0.01` umbra underneath (`x = 1.45, z = 0.8`); coarse L1 brick pillar `(1, (2, 0, 0))` casts `< 0.05` shadow without smearing fine `level == 0` chunks; `BlockGrid::set_box` matches per-voxel `set` across toroidal wraps | Matches `Occupancy::cast` / `BlockGrid` across `level == 0` and coarse bricks | `OmitCoarseBricks` leaves coarse-brick umbra lit (`1.0`); `ShiftWindowOneBlock` moves shadow boundary (`ok = 1.0` vs `shifted = 0.0`); removing `sun_shadow.wgsl` breaks `naga` |
| `SS-4` | **`> 10 000`** sunlit flat samples (`10 404` samples across all `6` axis normals, steep `60°` and grazing `10°` sun elevations, fine `cell_m = 0.1`, overview `shift = 1`, and coarse `cell_m = 0.4` bricks): **`0`** self-shadowing acne fragments (`acne_count == 0`); `dot(n, dir) <= 0` returns `1.0` in `0` steps | `0` acne on `10 000`-point sweep across `6` axes, LODs, steep & grazing | `SunShadowControl::ZeroOffset` produces **`> 25 %`** self-shadowed flat fragments (`acne > 2 600 / 10 404`) |
| `SS-5` | `world::render_source()` validates under `naga::valid::Validator::all()`; `MAX_SUN_SHADOW_STEPS = 128`, `MAX_LEVEL_STEPS = 64`, `EDGE_FADE_BLOCKS = 16.0`, `SUN_OCC_WORDS_PER_LEVEL = 524288` match WGSL literals; `0` unbounded `loop`/`while` tokens; outer fade at `-120` blocks gives `vis ≈ 0.50` (`[0.4, 0.6]`) | Bounded loops (`<= 128`), `WGSL_MODULES` + `naga`, smooth 16-block fade | Drifting `MAX_SUN_SHADOW_STEPS` fails literal check; removing `sun_shadow.wgsl` fails `naga`; `HardEdgeClip` gives binary `0.0` at `-120` blocks |
| `SS-6` | `SunShadowBudget::default().plan([1920, 1080])` returns `max_steps = 128, capped = false, note = None`; `[2560, 1440]` and tight budget (`200 x 100`, cap `1000` rays / `20 000` steps -> `max_steps = 1`) set `capped = true` and emit `"sun shadows capped: ..."` | Deterministic ray/step cap + `"sun shadows capped: ..."` badge | `SunShadowControl::IgnoreBudgetCap` keeps `max_steps = 64, capped = false, note = None` on the same tight budget |

- **`cargo xtask quick` summary:** **`2116 tests run: 2116 passed (8 slow), 361 skipped`** (`fmt`, `fmt (oracle)`, `fmt (sampler)`, `clippy --workspace --all-targets -- -D warnings`, Python style, `pyright`, `xtask` (`72/72`), `cav-render --lib` (`169/169`)).
- **GPU compile-check (`cargo test -p cav-render --tests --no-run` + `--test gpu_sun_shadows -- --list`):** all integration targets including `gpu_sun_shadows.rs` (`3` GPU tests) compiled with `0` warnings.

## 4. Test floor delta (`xtask/floors.txt`)

`xtask/floors.txt` and `plan/tasks.yaml` were left untouched on this branch (`quick 2109`, `gpu 170` from `origin/main`):
- **Quick tier delta:** **`+7`** new CPU quick tests (`+1` in `cav_sim::world::light::shadow_tests`, `+1` in `cav_render::look::tests`, `+5` in `cav_render::sun_shadow::tests`; `2109 -> 2116`, directly verified by `cargo xtask quick`).
- **GPU tier delta:** **`+3`** new GPU integration tests in `crates/cav-render/tests/gpu_sun_shadows.rs` (`170 -> 173`).

## 5. Coordinator GPU test & 1080p verification commands (GTX 1660 SUPER)

### 5.1 GPU test suites

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-03 -Cmd "cargo test -p cav-render --test gpu_sun_shadows --test gpu_daylight --test gpu_sky --test gpu_aerial --test gpu_hdr --test gpu_post_look --test gpu_voxel_colour --test gpu_look --test gpu_ao --test gpu_memory_ledger -- --nocapture"
```

### 5.2 1080p before/after sun-shadow comparison renders (`town-colour`, `thin3d`, and Alpine scene)

```powershell
powershell -NoProfile -File C:\src\Cavendish-orch\cargo-s25.ps1 -Worktree C:\src\Cavendish-orch\wt\TASK-S21-03 -Cmd "cargo build -p cav"

# After (`LookSpec::beauty()`, sun_shadows: true) vs Before (`sun_shadows: false`) on town-colour and thin3d:
C:\src\Cavendish\.claude\shared-target\s25\debug\cav.exe render town-colour --size 1920x1080 --out C:\src\Cavendish-orch\wt\TASK-S21-03\town-colour-sun-after.png --exec "lighting beauty"
C:\src\Cavendish\.claude\shared-target\s25\debug\cav.exe render town-colour --size 1920x1080 --out C:\src\Cavendish-orch\wt\TASK-S21-03\town-colour-sun-before.png --exec "set look {\"emitter_light\":true,\"ambient_occlusion\":true,\"daylight\":true,\"voxel_colour\":true,\"sky\":true,\"aerial_perspective\":true,\"sun_shadows\":false}; lighting scene"
C:\src\Cavendish\.claude\shared-target\s25\debug\cav.exe render thin3d --size 1920x1080 --out C:\src\Cavendish-orch\wt\TASK-S21-03\thin3d-sun-after.png --exec "lighting beauty"
C:\src\Cavendish\.claude\shared-target\s25\debug\cav.exe render thin3d --size 1920x1080 --out C:\src\Cavendish-orch\wt\TASK-S21-03\thin3d-sun-before.png --exec "set look {\"emitter_light\":true,\"ambient_occlusion\":true,\"daylight\":true,\"voxel_colour\":true,\"sky\":true,\"aerial_perspective\":true,\"sun_shadows\":false}; lighting scene"
```

*(Delete any temporary `.png` files after coordinator visual inspection so the working tree remains clean.)*

## 6. Calls worth a second look

1. **Target-centred adaptive `[base, base + 2, base + 4]` shifts (`choose_shadow_levels`).** Home/overview cameras (`town-colour`, `thin3d`) place `eye` `~200–400 m` away from `view.target` with `pitch = 0.1–0.25 m`, where `Streaming` holds coarse `Brick`s instead of fine `level == 0` chunks. Centring on `view.target` and scaling shifts `[base, base + 2, base + 4]` so `128 * block_m[2] >= 0.75 * view.distance` keeps the entire scene inside the coarse volume while `stamp_brick` skips sub-cells overlapped by resident `frame.chunks` or `frame.empty` so coarse bricks never smear fine chunks.
2. **Normal-plane `self_block` exclusion against grazing-ray acne on coarse blocks.** Whenever `block_m > cell_m` (coarse LOD bricks or `shift >= 1`), offsetting only by `0.5 * cell_m` allows grazing sun rays to step horizontally into coplanar neighbour blocks inside the same `any-cover` slab. Skipping hits with `dot(idx - self_block, normal) <= 0.5` enforces `0` self-shadow acne across all `6` axis normals, coarse LODs, and grazing sun angles down to `10°`.
3. **Keeping `ao.wgsl`'s original `shade_ao` untouched (`shade_ao_shadowed` in `sun_shadow.wgsl`).** `ao::tests::the_shader_is_this_module_s_twin` checks exact WGSL substrings (`return shade(base, normal);`) in `ao.wgsl`. Routing `shade_lit` through `shade_ao_shadowed` inside `sun_shadow.wgsl` leaves `ao.wgsl` cleanly unchanged and preserves direct-sun/ambient separation.

