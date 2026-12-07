# TASK-S21-07: glow as material data

Builder session, cloud box (no GPU). Design: `docs/research/emissive-light.md` §2, §7, §8 (T1, T2). Nothing is lit yet:
this task is the **data** (the field, its schema, its per-cell scale and its upload) and the proof that the data look cannot see it.

## What was built

| Piece | Where |
|---|---|
| `MaterialSpec.glow: Option<GlowSpec>` (`colour` hue, `radiance`, `mode` Surface/Volume); `validate` refuses a radiance that is NaN, infinite, 0, negative or above 1e4 and a hue that is not `#rrggbb` or is black, each by path (`materials[0].glow.radiance`) | `cav-sim/src/materials.rs` |
| `GlowSpec::linear_rgb`: `radiance ×` the hue scaled to luminance 1 (hue and brightness separate) | same |
| The JSON schema (derived: `x-unit` on `radiance`) and the library (`lava`, radiance 40) | `materials.rs`, `scenes/materials.ron` |
| `glow_palette(materials)`: `[r, g, b, kind]` a material, **empty when nothing glows**; `World::glow`, `WorldFrame::glow`, copied by the engine | `materials.rs`, `world.rs`, `world/clipmap.rs`, `cav-engine/src/world.rs` |
| The saved-world file keeps the glow (material mask bit 6, after the source); a world without glow has the bytes it always had | `world/saved.rs` |
| The palette uploaded **to a buffer of its own** (`world glow palette`, 4 KiB, written only when a frame has glow or to clear it); the colour palette is now `colour_palette(colours)`, a function of the colours alone; no shader binds the glow buffer | `cav-render/src/world.rs` |
| Per-cell scale byte in the near mesh: `ChunkVertex.attributes[2]`, `greedy_mesh_scaled_into` (merge only on equal material and scale), packed in bits 24 to 31 of a quad's word 1 (`pack_quads`, `unpack_quad`; `vs_quad` masks the material and takes the slot from the draw, so the shader is unchanged) | same |
| A body's sidecar: `GlowSidecar` (sparse `(key, level) → scale`, full where absent), `Extras::glow`, `Cube::glow` | `cav-core/src/voxel/glow.rs`, `cav-sim/src/voxel_view.rs` |

## Calls worth a second look

1. **The scale rides a merge-key remap, not the SWAR mesher.** The mesher's hot path is S25-46's, tuned and bit-checked; the scaled mesher gives each (material, scale) pair of a chunk an id, runs the unchanged mesher on the ids and maps the ids back on the vertices. A chunk has at most 255 ids, so if more (material, scale) pairs are present the fewest low bits of the scale are dropped (error below 2^k of 256, held by `more_glow_keys_than_ids_are_quantised_within_a_bound`). A chunk with no emitting cell takes the unscaled path, byte for byte.
2. **Nothing sets a non-full scale yet.** The world's cells carry a material only; the body sidecar and the scaled mesher are the places a later task (temperature, S13; editor, S22) writes them. `ChunkCells` has no scale store, so no world cell has a per-cell scale until one is added; materials that glow draw at the full scale (255) through `greedy_mesh_scaled_into` once a caller passes scales. **The world's mesh path in `WorldGpu` still calls the unscaled mesher** (so a world with glow materials draws exactly as before, which is what T1 needs); S21-08 or S21-09 switches it when the light reads the byte.
3. **`kind` 1/2 in the glow palette's alpha** rather than a separate mode array: one 16-byte row a material.
4. **The beauty-look control of T1** ("the beauty look with glow differs") cannot run here: S21-01 to 06 are not in the code (no beauty look exists), so the GPU golden's control is that the comparison sees a colour change. The beauty look arm is added by the task that makes a look read the buffer.
5. The library gains one entry, `lava`; `every_two_materials_look_apart` and the library-validity tests pass with it.

## Pass criteria (written before measuring) and results

| # | Criterion | Test | Control arm | Result |
|---|---|---|---|---|
| 1 | NaN, ∞, 0, negative, 1e30 and 1e4+1 radiance, a black hue, a bad hue refused with the path; 1e-6, 1, 1e4 accepted | `materials::a_glow_out_of_range_is_refused_by_name` | the same bad values *parse* from RON, so only `validate` refuses them | pass |
| 2 | linear RGB = radiance × a hue of luminance 1: doubling doubles every channel; two hues of one radiance have equal luminance; white at 40 is 40 | `materials::hue_and_brightness_are_separate` | the raw sRGB hues differ in luminance | pass |
| 3 | no glowing material → empty glow palette; colours the same with or without glow | `materials::the_glow_palette_…`, `tests/glow.rs`, `tests/glow_frame.rs` (the engine's frame) | a surface and a volume material differ in `kind` | pass |
| 4 | the colour palette uploaded is the same bytes with or without glow; the world shader never names glow; the glow buffer is zero past the materials | `world::tests::glow_never_reaches_the_data_look_s_inputs` | the glowing world's glow rows are not zero; the word `glow` would be found | pass |
| 5 | quads merge only on equal scale and carry it; no emitter → the unscaled mesh byte for byte; word 1 above the slot is 0 without glow; round trip | `world::tests::a_glow_scale_splits_the_merge_and_rides_the_vertex`, `a_packed_quad_carries…` | the unscaled mesher merges the two-scale row into one quad | pass |
| 6 | 256 (material, scale) keys quantise by one bit, error ≤ 1; 254 are exact | `more_glow_keys_than_ids_are_quantised_within_a_bound` | the 254-key case is exact | pass |
| 7 | the saved world round trips its glow; a world without it saves the bytes of the same world with the glow stripped; an unknown mode byte is refused | `tests/glow.rs::a_saved_world_keeps_its_glow…` | the bytes with glow differ | pass |
| 8 | a cube of a glowing body has scale 255, a dimmed cell its sidecar's, a non-glowing body 0 even with an entry; the frame is the same in every other field | `tests/glow.rs::a_cube_carries…`, `glow::tests` (cav-core) | no glow field → all 0 | pass |
| 9 | **GPU:** a world with glowing materials renders the same bytes as without | `cav-render/tests/gpu_glow.rs` | another colour changes > 1000 pixels | **not run here** |

Memory: `GlowSpec` is on `MaterialSpec`, which a scene holds a handful of (at most 255), never one per body or tower; the body sidecar is a side map held in `Extras` (`None` costs a pointer); `World::glow` and `WorldFrame::glow` are empty vectors without glow. See the memtest line below.

## For the coordinator (owner's PC)

- GPU tier: `cargo xtask gpu`, in particular `gpu_glow` (new: `crates/cav-render/tests/gpu_glow.rs`) and the existing `gpu_world`, `gpu_draw`, `gpu_memory_ledger` (a field was added to `WorldFrame` and `Extras`; the palette buffer is new, so the ledger's wgpu cross-check `PR-M3` must still agree: the buffer is made with `tracked::buffer`).
- No pictures or demos are needed: nothing looks different.
- Regenerate nothing; the validation report is unchanged by this task (no read changed) but the slice's end-of-slice regeneration is the coordinator's.

## Not done

- The WGSL does not read glow (S21-06's beauty look and S21-10's volume do).
- `cav-app` could not be compiled on this box (the winit crate rejects the platform here); it uses `MaterialSpec` only through its spec list and `plain`, and I changed no file in it.

## Tiers run on the cloud box

- `cargo fmt`, `cargo clippy -p cav-core -p cav-sim -p cav-engine -p cav-render --all-targets -- -D warnings`: clean. `scripts/style_check.py`: clean.
- `cargo test`: `cav-render --lib` (61 pass), `cav-sim --test glow --test body_draw`, `cav-engine --test glow_frame --test world_saving`, `cav-core --lib glow`: pass. `cav-sim --lib`: 284 pass, 2 fail (`dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`); **both fail identically on `origin/main`** (checked in a clean worktree), the platform's `sin`/`cos`, pre-existing and not touched.
- `slow_the_undo_history_is_bounded_by_bytes` (`cav-memtest --test spec_bounds`, release): pass.
- `cargo xtask quick` and `cav-app` were not run: `winit` does not build on this box. The workspace-wide check fails only there.
- `origin/main` merged at the end (already up to date at the last merge).
