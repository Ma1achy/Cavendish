# Adding a layer to a look

**Example to read:** `ambient_occlusion` (TASK-S21-01): `LookSpec::ambient_occlusion` in
`crates/cav-sim/src/look.rs`, `ResolvedLook::ambient_occlusion` in `crates/cav-render/src/look.rs`,
`crates/cav-render/src/ao.rs` and `ao.wgsl`, and `crates/cav-render/tests/gpu_ao.rs`.

A look is a record of layers (`LookSpec`), the *data look* every layer off, the *beauty look* the layers
that make the world look good (`docs/research/voxel-lighting.md` §8). The data look is the identity on a
colour map and must stay byte for byte the picture the renderer made before the layer existed. A layer
multiplies or adds to a colour; it never touches a field's value.

1. **The field.** In `cav-sim/src/look.rs` add a field to `LookSpec`: documented, `#[serde(default,
   skip_serializing_if = ...)]` with its data-look value as the default (so old files read as the data
   look and a data look writes nothing). Set it in `LookSpec::beauty()` and give it a row in
   `LookSpec::layers()` saying whether it shifts colours (it does if it multiplies or adds light: then a pane
   that shows a colour map under it says so in a badge). `every_field_of_the_record_is_a_layer` fails until
   the row exists.
2. **The switch.** In `cav-render/src/look.rs` add the field to `ResolvedLook` and one line to
   `ResolvedLook::of`, saying which draw styles it applies to (a layer that lights has nothing to do in
   a flat draw). The data look must resolve to the old picture: extend
   `the_data_look_resolves_to_the_picture_before_looks`.
3. **The uniform.** The shader reads the look from `World.look` (`world_render.wgsl`, `WorldUniform.look`
   in `world.rs`): one component a layer, **0 for off**. Put the layer's shader code in a file of its own
   appended to the render module (`render_source`), in functions that read nothing when the component is 0
   and fall back to the old expression, **written as it was** (`shade_ao` returns `shade(...)` untouched),
   so that the compiler gives the data look the same bytes.
4. **Baked into the geometry?** If the layer needs data in the meshes (AO does), put the byte in the quad's
   word 1 (the free bits are listed on `pack_quads`), mesh with it only when a pane's look asks
   (`WorldGpu::bake_ao` is the pattern: set by the first such pane, kept, and a mesh made without it is made
   again), and keep the data look's meshes the plain ones.
5. **The tests.** A CPU twin of the rule with exact hand-worked cases and a control that fails when the rule
   is broken (`ao.rs`, `ao_mesh.rs`); a test that reads the shader's literals against the twin
   (`the_shader_is_this_module_s_twin`); a `gpu_` test that the data look is unchanged and the beauty look
   moves the right pixels, with a control arm (`gpu_ao.rs`; run on a machine with a GPU by `cargo xtask gpu`).
6. **The docs.** A row in `docs/ARCHITECTURE.md`; the layer in the slice's results.
