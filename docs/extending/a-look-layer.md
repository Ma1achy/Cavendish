# Adding a layer to the look

**Example to read:** `emitter_light` (TASK-S21-06), `ambient_occlusion` (TASK-S21-01), `daylight` (TASK-S21-02),
`voxel_colour` (TASK-S21-05), `sky` (TASK-S21-04), and `aerial_perspective` (TASK-S21-29) in `crates/cav-sim/src/look.rs`,
resolved by `crates/cav-render/src/look.rs` and acted on in `crates/cav-render/src/world.rs`, `crates/cav-render/src/ao.rs`,
`ao.wgsl`, `crates/cav-render/src/daylight.rs`, `daylight.wgsl`, `crates/cav-render/src/aerial.rs`, `aerial.wgsl`,
`crates/cav-render/src/sky.rs`, `sky.wgsl`, `crates/cav-render/tests/gpu_ao.rs`, `crates/cav-render/tests/gpu_daylight.rs`,
`crates/cav-render/tests/gpu_aerial.rs`, and `crates/cav-render/tests/gpu_sky.rs`.

A **look** is how a pane's world is lit and finished on its way to the screen. There are two named looks and
one record. The **data look** is the identity on colour maps: every layer off, the picture the renderer drew
before looks existed, bit for bit. The **beauty look** has the layers on. A `LookSpec` field is one layer; its
default is its value in the data look, so a file written before the layer existed reads as the data look and
a data look writes nothing (`docs/research/voxel-lighting.md` §8, `docs/research/emissive-light.md` §2.2).

A pane has `ViewSpec::look: Option<LookSpec>` (its own, never undone, set by `lighting data|beauty|scene
[@N]`, the View ▸ Lighting menu, kept in the session's journal as that line); a scene has `SceneSpec::look`
(`set look {"emitter_light": true}`) which a pane with no look of its own follows
(`ViewSpec::effective_look`; the renderer writes it into the view it prepares with `look::with_scene_look`,
which borrows when nothing changes).

## To add a layer (ambient occlusion, sun, sky, tone curve, fog, voxel colour, shadows)

1. **The field**, in `cav-sim/src/look.rs`, documented with its unit: a plain value whose default is the data
   look's (a `bool` off, a strength `0.0`), `#[serde(default, skip_serializing_if = …)]` so the data look
   writes nothing. `LookSpec` is `Copy` and sits inline in every `ViewSpec` and the scene: keep a layer a few
   bytes; a table or a curve belongs behind an `Arc` or in its own asset, not here.
2. **Its row in `LookSpec::layers`** (the array's length grows by one): its name, whether it is on, and
   whether, on, it shifts colours. A layer that shifts colours turns the badge on
   (`lit: colours shifted …`, shown in a pane's header over a colour map); a background-only layer that never touches
   a drawn surface (`LookSpec::sky`, which only shades uncovered Reversed-Z `depth == 0.0` samples) sets
   `shifts_colours: false`. The test `every_field_of_the_record_is_a_layer` fails until the row is there, so a layer
   cannot slip past the badge.
3. **Its value in `LookSpec::beauty`** (and in nothing else: the data look is `LookSpec::data()`, which must
   stay every layer off).
4. **Its switch in `cav-render/src/look.rs`**: a field of `ResolvedLook` and one line of `ResolvedLook::of`
   (and include it in `look::badge` if it shifts colours). This is where a layer meets the draw; keep `world.rs`'s
   part to reading that field (a bind group chosen, a uniform value in `WorldUniform`). Put the layer's shader
   code in a `.wgsl` file of its own appended to `render_source` (and listed in `xtask/src/web.rs`'s `WGSL_MODULES`),
   falling back to the old expression untouched when the component is 0 so the data look keeps the exact same bytes.
   Order of the light: lit colour (`albedo × light`, ambient scaled by AO, plus emitter glow) → aerial perspective
   (`aerial_apply` in `crates/cav-render/src/aerial.wgsl`: `colour * T_rgb + π · L_inscatter` in linear unit whites
   when `ResolvedLook::aerial_perspective` is on) → shared Khronos PBR Neutral tone curve (`neutral_tone` in
   `crates/cav-render/src/tone.wgsl`: run in `crates/cav-render/src/daylight.wgsl` and `crates/cav-render/src/sky.wgsl`
   in the display route, or per MSAA sample after linear bloom mixing from
   `crates/cav-render/src/bloom.rs` and `crates/cav-render/src/bloom.wgsl` in `crates/cav-render/src/hdr.wgsl`'s
   final pass when `crates/cav-render/src/hdr.rs`'s `Rgba16Float` HDR route is active) → background sky
   (`WorldDraw::sky` when `ResolvedLook::sky` is off; `SkyGpu` fullscreen triangle at Reversed-Z `depth == 0.0` in
   `crates/cav-render/src/sky.rs` when `ResolvedLook::sky` is on).
5. **Baked into the geometry?** If the layer needs data in the meshes (AO does), put the byte in the quad's
   word 1 (the free bits are listed on `pack_quads`), mesh with it only when a pane's look asks
   (`WorldGpu::bake_ao` is the pattern: set by the first such pane, kept, and a mesh made without it is made
   again), and keep the data look's meshes the plain ones.
6. **The tests, each with its control arm**: the data look's bytes are unchanged by the layer (a `gpu_` test
   beside `crates/cav-render/tests/gpu_look.rs`, `gpu_ao.rs`, and `gpu_daylight.rs`: the same picture with the layer
   present and absent, compared byte for byte; *control*: the beauty look with it differs); the layer's own property
   (a CPU twin where the layer has a formula, plus a test checking the shader's literals against the twin); the badge
   shows (`look::badge`). Never move a tolerance or regenerate a picture to pass.
7. **The docs**: the layer's row in `docs/ARCHITECTURE.md`'s look entry and its note in the slice's section 7.

A layer that is not a colour at all (a pane's wireframe, say) is a draw style, not a look.
