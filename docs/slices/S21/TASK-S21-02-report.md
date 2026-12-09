# TASK-S21-02: sun and sky light in linear light, a neutral tone curve and distance fog to the sky colour

Built on the mesh renderer (PR 370) and the look as data (PR 435, merged into this branch). The layer is the
beauty look's `daylight` field; the data look is untouched.

## What was built

- `LookSpec::daylight` (`cav-sim/src/look.rs`): one field, on in `beauty()`, off in `data()`, its row in `layers()`.
- `ResolvedLook::daylight` (`cav-render/src/look.rs`): the field, in a shaded draw only.
- `cav-render/src/daylight.rs`: the numbers as data (`Daylight::BEAUTY`), the arithmetic in `f32` (the twin), and its tests.
- `cav-render/src/daylight.wgsl`: the same arithmetic on the GPU, in its own file, appended to `world_render.wgsl`.
  Called from `shade` (light) and `shade_quad` (tone curve, then fog). `WorldUniform::daylight`: six `vec4`s at the end.
- The pane is cleared to the horizon colour in the beauty look (`WorldDraw::sky`), so the fog meets the sky with no seam.
- Docs: `docs/extending/a-look-layer.md`, an ARCHITECTURE row, the extending index.

The arithmetic: `colour = albedo * (sun * max(n.l, 0) + mix(ground, sky, 0.5 + 0.5 n_z))` (+ emitter glow), then the
Khronos PBR Neutral curve, then `mix(colour, horizon, 1 - exp(-rho d))`. Defaults: sun (1, 0.92, 0.78) along the
key light's old direction, sky (0.26, 0.36, 0.55), ground (0.14, 0.12, 0.10), horizon (0.62, 0.72, 0.85),
rho = 0 (**fog off by default**, see the owner's decision below). These are data, for the owner to retune.

## Pass criteria and results (CPU tier, run here)

| Criterion (written before the tests) | Test | Control arm | Result |
|---|---|---|---|
| C1 off is all zero in the uniform and the identity, bit for bit; look resolves to it only in beauty + lit | `off_is_zero_and_the_identity`, `daylight_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field` | on is neither; flat, data and emitter-only resolve to none | pass |
| C2 sums are in linear light | `the_sum_is_in_linear_light` | sun and ambient added as sRGB values differ by more than 5 % | pass |
| C3 sun and sky: away from the sun only ambient; up and down differ | `the_sun_and_the_sky_light_a_face_by_where_it_looks` | constant ambient cannot tell up from down | pass |
| C4 curve: identity less 0.04 under the knee, continuous, strictly increasing, under 1 to 1000, hue kept | `the_tone_curve_keeps_the_middle_and_holds_the_top` | a clamp is not strictly increasing | pass |
| C5 fog: 0 at 0, `1 - exp(-rho d)`, the horizon colour at 12/rho; last | `the_fog_fades_to_the_horizon_and_comes_last` | fog before the curve misses the horizon by over 0.03 | pass |
| C6 shader: constants equal; module validates with the layer | `the_wgsl_holds_the_constants_of_the_curve`, `the_render_module_validates_with_the_layer` | edited constant caught; module without the layer fails | pass |
| faces of a cube order as light does | `the_beauty_numbers_order_the_faces_of_a_cube` | no sun: gap far smaller | pass |

The cav-sim look tests, the cav-engine `lighting` tests and `wgsl_grammar` pass; the WGSL parses and validates in naga.

## GPU tests the coordinator must run on the owner's PC (not run here)

`cargo xtask gpu` (all in `crates/cav-render/tests/gpu_daylight.rs`, criteria in its header):
`gpu_the_data_look_is_the_picture_it_was` (data pixel = the old key light on the CPU, +-1),
`gpu_the_beauty_look_is_the_cpu_twin` (+-2, five faces distinct, layer-off = data bytes, flat unchanged),
`gpu_the_fog_fades_to_the_sky` (twin at density 0.1; thick fog = the sky row),
`gpu_the_fog_distance_is_the_eyes_in_perspective_and_the_depth_in_orthographic` (an off-centre pixel in each projection at density 0.1; the wrong distance's twin is 6 and 8 levels off, 9 and 12 unrounded, asserted by the CPU test `the_fog_distance_cases_are_told_apart_by_five_levels`; with the shader taking the eye's distance in orthographic the test fails by 8 levels on lavapipe). Also `gpu_look.rs`, whose emitter
criteria now use an emitter-only look (the beauty look also shifts every colour now; the property is unchanged).
The tolerances were chosen before any run and have not been tried on a GPU; if one fails, explain it first.

## Run here on lavapipe (software Vulkan; indicative, not the owner's card)

`cargo test -p cav-render` ran the gpu tests on lavapipe: `gpu_the_data_look_is_the_picture_it_was`,
`gpu_the_beauty_look_is_the_cpu_twin` and `gpu_the_fog_fades_to_the_sky` pass (the twin within +-2). One
assertion of mine was wrong at first (the east and north faces both turn from the sun and share the ambient, so
they are equal by design); the test now says so. `gpu_look`'s emitter test fails on lavapipe with 0 changed pixels
**also on the commit before my work** (the merge of S21-06 into the mesh renderer), so it is not this task's; it
needs the owner's card. `slow_the_undo_history_is_bounded_by_bytes` passes. `cargo xtask quick` cannot build
`winit` in this container; the crates' own tests (`cav-render`, `cav-sim`, `cav-engine`), `cargo fmt` and clippy on
the files touched pass.

## Pictures

Rendered here on lavapipe (software Vulkan), not the owner's card, so treat them as indicative:
`docs/slices/S21/pictures/S21-02-town-{data,beauty}-{12,400}.png` (near 12 m, far 400 m).
To make them on the PC: `cav render town --out out.png --size 960x540 --exec "lighting beauty; zoom 12"`
(and `lighting data`, `zoom 400`).

## Calls worth a second look

- Bodies (the triangle pipeline), lines and the ground grid keep the old key light; only the world's meshes take the layer.
- The beauty look now clears to the horizon colour, not the style's background.
- Fog is plain exponential by distance from the eye (depth along the view in an orthographic view). **Owner's decision on
  PR 437: fog is off by default (`fog_density` 0).** At 0.0015 per metre the look check found the town at 400 m washed to
  a pastel (`S21-02-town-beauty-400-fogged-before.png`, kept for the record; the new `S21-02-town-beauty-400.png` has
  fog off). The arithmetic, its tests and the setting (`WorldGpu::daylight`) stay; the fog tests use a `FOGGY`
  density. A physically based sky, aerial perspective and height fog replace it later (`docs/research/atmosphere.md`,
  TASK-S21-26 onward). There is no sky gradient in this PR (the sky is the flat horizon colour; S21-04 owns the gradient).
- `xtask/floors.txt` kept this branch's `quick 1834` after the merge with S21-06; `cargo xtask quick` prints the true count.
- Review fixes (PR 437): clippy's `chunks_exact(4)` in `gpu_look.rs` is now `as_chunks::<4>()`, and `cargo clippy -p cav-render --all-targets -D warnings` is clean; the tone curve's dark ramp and its continuity at 0.08 are tested (a 6.0 coefficient fails them); the fog distance is tested off-centre and orthographic; `Daylight`'s units are written down. The data anchor's +-1 and the other tolerances were written before any run; a card that trips them gets an explanation first, not a wider bound.
- The emitter arm of `gpu_look.rs` has not been seen to pass anywhere (it fails on lavapipe before this task too): the owner's card must run it.
- No profiler counters or spans were added; the layer is arithmetic in the existing fragment shader (no speed claim made).
