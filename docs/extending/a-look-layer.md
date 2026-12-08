# A layer of the beauty look (sun, sky, tone, fog, and the ones after them)

**Example to read:** the daylight layer of TASK-S21-02: `LookSpec::daylight` (`crates/cav-sim/src/look.rs`),
`crates/cav-render/src/daylight.rs` (the numbers as data, the arithmetic in `f32`, the tests) and
`crates/cav-render/src/daylight.wgsl` (the same arithmetic on the GPU).

A look is a record of switches (`LookSpec`); the **data look** has every layer off and is the picture the renderer
drew before looks existed, byte for byte; the **beauty look** has them on and shifts colours, which a pane that
shows a colour map says in a badge. A layer touches the renderer in four places, and nowhere else:

1. **The switch.** A `bool` field of `LookSpec` (default `false`, not written to a file when `false`), its row in
   `LookSpec::layers` (with `shifts_colours`), and `true` in `LookSpec::beauty`. The test
   `every_field_of_the_record_is_a_layer` fails until the row exists.
2. **The resolution.** A field of `ResolvedLook` (`cav-render/src/look.rs`) set in `ResolvedLook::of`, `false`
   unless the draw is lit and the field is on. Its test: the data look resolves to none; the flat style resolves to
   none; the layer alone resolves to itself and nothing else.
3. **The numbers.** A plain struct of the layer's constants (`Daylight`) with a `uniform(on)` that is all zero when
   off. The renderer writes the block into the world's uniform each frame (`WorldUniform::daylight`); a field
   added there goes at the end, in `vec4`s, and in the WGSL `struct World` in the same place.
4. **The shader.** The layer's functions live in their own `.wgsl` file, appended to `world_render.wgsl` in
   `world::render_source`, and are called from `shade` (the light) and `shade_quad` (the finish). Each is the
   identity, **bit for bit**, when the uniform's `on` is 0: `if w.daylight[0].x < 0.5 { return colour; }`.

**Tests that every layer carries.** A Rust twin of the arithmetic, tested for its properties with a control arm
each (an edited copy of the formula, a version in the wrong colour space, a clamp for a curve); a test that the
constants in the `.wgsl` are the Rust ones (`constants_agree`); a test that the whole render module parses and
validates with the layer and not without it; and a `gpu_` test that draws a known scene in the data look (the
old formula, computed on the CPU, is the anchor) and the beauty look (the twin is the anchor).

**Order of the light.** Lit colour (`albedo × light`, plus the glow of emitters) → the tone curve → the fog. The
curve comes after the glow is added, and the fog last, so that a face at the far end is the colour the pane is
cleared to (`WorldDraw::sky`).
