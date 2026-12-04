# TASK-S25-47 report — Infinite Reversed-Z `f32` projection across world, scene, ortho, lines and frustum

## Summary

Built `TASK-S25-47` (`WL-R1` of `docs/research/world-lod-and-town.md` §4.1, §6;
`docs/slices/S25.md` §7.40):

1. **Infinite Reversed-Z `Mat4::perspective` & Reversed-Z `Mat4::orthographic`
   (`crates/cav-core/src/maths.rs`):**
   - `Mat4::perspective` maps `ndc_z = near / (-z_view)` (`z_clip = near`, `w_clip = -z_view`:
     `1.0` at `near`, approaching `0.0` at infinity with zero `1.0 - near / z` mantissa
     cancellation and zero far-plane clipping).
   - `Mat4::orthographic` maps `near -> 1.0` and `far -> 0.0` (`r = 1.0 / (far - near)`,
     `m[3][2] = r * far`) so perspective and orthographic views share one
     `CompareFunction::GreaterEqual` + clear `0.0` depth pipeline.
2. **Reversed-Z near-plane thick-line clipping (`crates/cav-render/src/shaders.wgsl`):**
   - Updated `vs_line` (`shaders.wgsl:70-85`) from `a.z < 0.0` to `da = a.w - a.z < 0.0` and
     `db = b.w - b.z < 0.0` (`z_clip <= w_clip`), interpolating from the in-front endpoint
     (`mix(b, a, db / (db - da))`, `a.w = a.z`) so behind-camera segments out to `10,000 km`
     preserve full `f32` precision and never divide by `w <= 0`.
3. **Finite infinite-far plane guard in `frustum_planes` (`crates/cav-render/src/world.rs`):**
   - Guarded Gribb–Hartmann normalisation when `norm_sq <= 1e-60` (under Infinite Reversed-Z, row
     `r2` is `[0, 0, 0, near]` with zero spatial normal), outputting finite `[0.0, 0.0, 0.0, 1.0]`
     instead of overflowing `f32` to `INFINITY` via `.max(1e-300)`.
4. **Reversed-Z depth state, `fs_brick` / `fs_brick_band`, conservative `min` MSAA depth resolve &
   `Depth24PlusStencil8` adaptive-`near` fallback (`crates/cav-gpu/src/lib.rs`,
   `crates/cav-render/src/{camera.rs,depth_resolve.wgsl,lib.rs,renderer.rs,world.rs,world_render.wgsl}`,
   `crates/cav/tests/gpu_holes.rs`, `xtask/src/web.rs`):**
   - Switched all opaque scene and world pipelines to `CompareFunction::GreaterEqual` with depth
     clear `0.0`; updated `fs_depth_near` (`1.0`), `fs_depth_far` (`0.0`),
     `MAX_BAND_DEPTH = 1.0 - 1.0e-6` and dithered seam-band coplanar ray step (`0.01 * cell`) so
     `SE1` and `G1` stay green on intermediate `main` until `TASK-S25-48` retires `frag_depth`;
     added `reversed_z_depth_bias` (positive = forward towards camera, negative = back away).
   - Added `depth_resolve.wgsl` (registered in `WGSL_MODULES` in `xtask/src/web.rs`),
     `PaneTarget::resolved_depth` (`R32Float`, 1 sample/pixel, cached bind group),
     `Renderer::render_depth` and `Gpu::read_r32float`, resolving multisampled depth via
     conservative `min` so any uncovered sky sample (`0.0`) stays `0.0` for hole detection
     (`gpu_holes.rs` `depth_holes`) and `TASK-S25-51`'s Hi-Z pyramid.
   - Added cancellation-free `planet_altitude`, `scene_camera_altitude`, `adaptive_near_depth24`
     and `Camera::for_scene` (`near = max(base_near, altitude * 1e-4)` when `!is_float_depth`,
     keeping `Patch` scenes at `0.0` for `K2` local-frame invariance).

## Verification & Measurements

| Criterion | Pre-written gate | Measured | Paired failing control |
|---|---|---|---|
| `WL-R1` `f32` depth ULP (`wl_r1_infinite_reversed_z_f32_ulp_bound_and_forward_z_control`) | `dz <= 1.25e-7 * z` across `0.05 m … 10,000 km`; `0 / 1,000` biased coplanar fights | Worst `dz / z = 1.192e-7` (`0.09095 mm` at `1 km`, `0.460 mm` at `4.5 km`, `0.451 m` at `6,371 km`); **`0 / 1,000`** fights | Forward-Z (`near = 0.02 m`): `2,980.22 mm` at `1 km` (**`32,768×` coarser**, `> 30,000×` over bound from `1.25 km`, `451 / 1,000` fights, clips `100 km`) |
| `WL-R1` Reversed-Z ortho (`wl_r1_reversed_z_orthographic_maps_near_one_far_zero_and_preserves_occlusion`) | `near -> 1.0`, `far -> 0.0`, `z_front > z_back` under `GreaterEqual` | Exact `1.0` / `0.0` on `[0.1, 500]` and `[-5000, 5000]`; `z_front > z_back > 0` | Un-reversed `orthographic` gives `z_front < z_back`, inverting `GreaterEqual` occlusion |
| `WL-R1` `vs_line` near clip (`wl_r1_vs_line_near_clip_handles_behind_camera_endpoints`) | Clean clip across behind-camera endpoints (`w > 0`, `ndc_z == 1.0`, exact `ndc_x`) | Exact within `1e-4` across `d = -0.5 m`, `0.0 m` and `-10,000 km` in perspective & ortho | Legacy `a.z < 0.0` leaves `w <= 0`, dividing by zero at `d = 0` and mirroring `ndc_x < 0` |
| `WL-R1` `frustum_planes` (`wl_r1_frustum_planes_guard_infinite_far_and_cull_accurately`) | Finite `f32` planes; culls behind `near` & off-axis; keeps to `10,000 km` | All 6 planes finite `f32` (`planes[4] == [0, 0, 0, 1]`), keeps `0.5 m … 10,000 km` | Unguarded `.max(1e-300)` on `r2` overflows `f32` to `INFINITY` |
| `WL-R1` `Depth24PlusStencil8` fallback (`wl_r1_depth24_adaptive_near_prevents_planetary_sky_underflow`) | `u24 > 0` at planetary horizon across `0.5 m … 10,000 km` altitude | `u24 >= 6 > 0` across all altitudes on `R = 6,371 km`; `K2` `Patch` untouched | Fixed `near = 0.02 m` underflows `u24` to `0` past `335.5 km` / `671.1 km` |
| `WL-R1` GPU (`gpu_wl_r1_reversed_z_precision_and_zero_z_fighting`) | `0` z-fighting px at `5 km` (`5 cm` gap & forward `DepthBiasState`), ortho occlusion, behind-camera line clip, `0.0` MSAA `min` silhouette resolve | **`0` z-fighting px** (`85 / 85` workspace `gpu_` tests green on `GTX 1660 SUPER`, Vulkan) | Forward-Z `5 km` overwrites `> 5,000` px; negative `DepthBiasState` draws `0` px; un-reversed ortho inverts `> 5,000` px |

## GPU Tests for Coordinator Verification

- `cargo nextest run -p cav-render --test gpu_render gpu_wl_r1_reversed_z_precision_and_zero_z_fighting`
- Regression checks across world, ortho, lines and holes:
  - `cargo nextest run -p cav-render --test gpu_render`
  - `cargo nextest run -p cav-render --test gpu_world`
  - `cargo nextest run -p cav-render --test gpu_turned`
  - `cargo nextest run -p cav --test gpu_flicker`
  - `cargo nextest run -p cav --test gpu_holes -E "test(gpu_the_band_is_drawn_only_over_what_is_drawn) or test(gpu_no_stand_in_over_what_is_ready) or test(gpu_no_holes_while_flying_over_town_high)"`
