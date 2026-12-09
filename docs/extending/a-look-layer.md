# Adding a layer to the look

**Example to read:** `emitter_light` in `crates/cav-sim/src/look.rs`, resolved by
`crates/cav-render/src/look.rs` and acted on in `crates/cav-render/src/world.rs`.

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
   (`lit: colours shifted …`, shown in a pane's header over a colour map). The test
   `every_field_of_the_record_is_a_layer` fails until the row is there, so a layer cannot slip past the badge.
3. **Its value in `LookSpec::beauty`** (and in nothing else: the data look is `LookSpec::data()`, which must
   stay every layer off).
4. **Its switch in `cav-render/src/look.rs`**: a field of `ResolvedLook` and one line of `ResolvedLook::of`.
   This is where a layer meets the draw; keep world.rs's part to reading that field (a bind group chosen, a
   uniform value). If the layer needs a uniform, append it to the world's uniform struct and keep the data
   look's value the identity (a multiplier of 1, a curve of none) so the shader's arithmetic is unchanged.
5. **The tests, each with its control arm**: the data look's bytes are unchanged by the layer (a gpu test
   beside `crates/cav-render/tests/gpu_look.rs`: the same picture with the layer present and absent,
   compared byte for byte; *control*: the beauty look with it differs); the layer's own property (a CPU twin
   where the layer has a formula); the badge shows (`LookSpec::badge`). Never move a tolerance or regenerate
   a picture to pass.
6. **The docs**: the layer's row in `docs/ARCHITECTURE.md`'s look entry and its note in the slice's section 7.

A layer that is not a colour at all (a pane's wireframe, say) is a draw style, not a look.
