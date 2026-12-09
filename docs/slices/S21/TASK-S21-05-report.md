# TASK-S21-05: voxel colour

Built in a cloud session with **no GPU**: the shader is validated as WGSL on the CPU (naga, and the operator-grammar
lint) and held to its Rust twin; the three `gpu_voxel_colour` tests and the pictures below have **not been run**.

## What was built

- **The rule, as data** (`cav-sim/src/materials.rs`): `MaterialSpec.colour_rule: Option<ColourRuleSpec>` with a
  lightness `jitter` (0 to 1) and an optional `blend` (`BlendSpec`: `to` a label of another material of the same list,
  a `height` range in metres above the origin plane, and a face set `All`/`Steep`/`Flat`). `validate` refuses by path a
  jitter out of range or NaN, a height range that does not rise or is not finite, a blend to nothing, to itself or to a
  label not in the list (a scene's `materials` and a world's, `check_blend_targets`), and a blend with neither height
  nor faces (a constant mix). Kept in the saved-world file (material mask bit 7; a world with none has the bytes it had).
- **The table** (`materials::colour_rules`): two rows a material, **empty when no material has a rule**, so a scene that
  does not use the feature carries and uploads nothing (`World::colour_rules`, `WorldFrame::colour_rules`). It is a
  `Vec` beside `glow`, not an inline per-body or per-tower field: the memory rule is kept by construction.
- **One field in the look**: `LookSpec.voxel_colour` (a layer of the beauty look only, `shifts_colours: true`, so the
  S21-06 badge names it over a colour map); `ResolvedLook::voxel_colour`. Merged from `origin/task/TASK-S21-06`.
- **The shader** (`cav-render/src/voxel_colour.wgsl`, appended to the world's render module by `render_source`): in its
  own file; `world_render.wgsl` has a `colour` vec4 in its uniform and **one line** in `shade_quad`. The jitter is
  `1 + j (h - 1/2) / (1 + level)`, `h` a PCG hash of the brick's stable hash (`slot_brick_hash`: its key and level) and
  the cell's index in the brick; the blend is `mix(own, target, smoothstep(height) x faces)` at the cell's centre.
  Everything is **computed per fragment from the cell, never stored**, so a greedy-merged quad varies cell by cell and a
  re-mesh changes nothing. The table is a 512-row uniform at binding 6 of bind group 0, written only for a pane whose
  look has the layer and whose world has a rule (`rules_on`), so the data look writes nothing and its branch is not taken.
- **The twin** (`cav-render/src/voxel_colour.rs`): the same arithmetic in `f32`, in the same order.
- **A scene to look at**: `town-colour` (`cav-sim/src/dev.rs`, `scenes/dev/town-colour.ron`): `town` with ground jitter 0.12
  and rock on its steep faces, concrete 0.06, asphalt 0.05, brick 0.12, and a `rock` material that is no piece's, only the
  ground's blend target. A scene of its own so that `town`'s and `stress-1e10`'s files and the **anchored bytes** of
  `folders_save_and_cost_nothing_unused` are untouched (a first attempt that put the rules on `town` moved that hash and
  was backed out; the new scene is listed in the test's `ADDED_SINCE_THE_ANCHOR`, as `thin3d` is: no value was moved).
  In the data look it is the picture of `town`.

## Criteria (written before measuring) and results

| Criterion | Result | Control (fails when the property is broken) |
|---|---|---|
| The hash is pure, even (mean within 0.01 of 1/2, each tenth within 15 %), depends on every axis and on the brick | pass (CPU, 32 768 cells) | hashes ignoring z, ignoring y, ignoring the brick, or halving the range are each found by the same check |
| The jitter is within `1 +- j/2/(1+level)`, uses 95 % of it, keeps the hue to 1e-6, is the base bit for bit at `j = 0` | pass (levels 0, 1, 3, 7) | the unfaded level-0 spread is wider than level 3's bound by 1.5x |
| The blend is the material's own below the range, the target's above, the average at the middle, rising, and faces `Steep`/`Flat` colour only theirs | pass | the two face sets colour the other faces |
| No rule is the identity, bit for bit, any face, level, height | pass | a jitter 0.5 rule is not the identity |
| A bad rule is refused by path; the mended rule is accepted; a world's list is checked too | pass (`cav-sim/tests/colour_rules.rs`) | each fault named in the test |
| File forms: no key without a rule; a rule round-trips; a typo refused. Saved world keeps it, without a rule keeps its bytes, unknown flags refused | pass | the two worlds' bytes differ |
| The compiled world holds the table beside the colours, empty without a rule, colours equal either way | pass | the rows are not all zero |
| The shader's literals are the twin's (11 lines held as text), the render module is valid WGSL (naga), the grammar lint passes | pass | each line removed is told; a call to a missing function is refused |
| The data look is byte for byte what it was; the beauty look differs; a new world hash changes nothing | **GPU, not run** (`gpu_the_data_look_is_what_it_was_and_a_new_world_hash_changes_nothing`) | the beauty look differs from the data look in >= 200 pixels |
| The shader is the twin cell by cell (1024 cells, +-3 of 255) | **GPU, not run** (`gpu_the_shader_is_the_twin_cell_by_cell`) | no rule: one colour; another brick's hash disagrees on >= 1/3 of the cells |
| The blend follows height and face on the east wall and the top | **GPU, not run** (`gpu_the_blend_follows_the_height_and_the_face`) | heights shifted 5 m disagree on >= 8 rows; the face sets swapped |

## Calls worth a second look

1. **The slope is the face's.** A voxel surface has no slope below the cell, so `Steep` means "does not face up". On a
   gentle hill the stair-step walls take the rock colour. A real slope is in `plan/IDEAS.md`.
2. **The jitter's fade with level, `1 / (1 + level)`, is mine** (the note says "to be judged by eye"). Look at the town
   at 100 m and 400 m (the pictures below).
3. **Hash input**: the brick's stable hash plus the cell's index in it, not the cell's integer world coordinates, which the
   shader does not have (a slot's origin is a target-relative float). It is stable under the camera and a re-mesh and
   includes the level, as the note asks; two bricks with the same `slot_brick_hash` would share a pattern (not seen).
4. **Voxel bodies are not varied** (their shader has no cell index); the colour of a body in the beauty look is its
   material's. In `plan/IDEAS.md`.
5. **The layer applies in every draw style**, not only the shaded one: it is a colour, not a light.
6. **Heights are f32 metres from the world's origin plane**: exact to a millimetre within 10 km of it.
7. `town-colour` is a new library scene (a second copy of `town`'s world in the library); `ADDED_SINCE_THE_ANCHOR` in
   `spec.rs` gained its name, the sanctioned way for a new scene (no hash value was changed).

## For the coordinator on the owner's PC

GPU tests (run on GTX 1660 SUPER): `cargo test -p cav-render --test gpu_voxel_colour` (three tests: `gpu_the_shader_is_the_twin_cell_by_cell`
— `0 of 1024` cells off the twin, visiting all `48` 8-bit sRGB lattice points `ΔR + ΔG + ΔB + 1 = 14 + 22 + 11 + 1` along
`#4a7a3a × [0.8, 1.2]`; `gpu_the_blend_follows_the_height_and_the_face` — orthographic `half_height` set to `5.5` m around
`TARGET_Z = 5.0` m so `z = 0..8` m fits inside `640 × 640`; `gpu_the_data_look_is_what_it_was_and_a_new_world_hash_changes_nothing`),
and the existing `gpu_look` and the world's golden `gpu_*` (the data look moves 0 bytes).

## Pictures

Before (the data look, as today) and after (the beauty look); near, far and the town. From the repository's root:

```
cav render town-colour --out docs/slices/S21/s21-05-near-before.png --size 1280x720 --exec "style shaded; camera 0 12 1 200 25 8"
cav render town-colour --out docs/slices/S21/s21-05-near-after.png  --size 1280x720 --exec "style shaded; lighting beauty; camera 0 12 1 200 25 8"
cav render town-colour --out docs/slices/S21/s21-05-far-before.png  --size 1280x720 --exec "style shaded; camera 0 0 5 215 30 160"
cav render town-colour --out docs/slices/S21/s21-05-far-after.png   --size 1280x720 --exec "style shaded; lighting beauty; camera 0 0 5 215 30 160"
cav render town-colour --out docs/slices/S21/s21-05-town-before.png --size 1280x720 --exec "style shaded; camera -34 40 8 215 25 90"
cav render town-colour --out docs/slices/S21/s21-05-town-after.png  --size 1280x720 --exec "style shaded; lighting beauty; camera -34 40 8 215 25 90"
```

The `camera` arguments are `x y z yaw pitch distance` (target in metres, angles in degrees): adjust them if a view
misses the buildings. Look for: cell-sized lightness patches on the ground, the road and the brick; rock-grey faces on the
ground's steps; no sparkle in the far view (the fade).

## Checks run here

See the slice notes (`docs/slices/S21.md` section 7) for the list and the pre-existing failures on this box.


## Checks run here (no GPU, no winit)

- `cargo test -p cav-render --lib` (95 passed, 1 ignored) and `--test wgsl_grammar`; `cargo test -p cav-sim --test colour_rules` (4); `cargo test -p cav-engine -- --skip gpu_` (all pass); `cargo test -p cav prof_tests` (the three non-gpu pass; no counter or span was added); `slow_the_undo_history_is_bounded_by_bytes` passes (the rule is a `Vec` beside `glow`, not an inline field).
- `cargo clippy --workspace --exclude cav-app --all-targets -- -D warnings` and `cargo fmt --check`: clean.
- `cargo test -p cav-sim --lib` (465 passed): two failures, both **pre-existing on this Linux box** (the platform's sin/cos): `dev::the_s1_scene_files_are_their_builders` (`cut-cells`) and `spec::folders_save_and_cost_nothing_unused`, whose hash is `11535635088860653287` on `origin/main` and on this branch alike (checked in a worktree of main).
- `cargo xtask quick` cannot finish here: `cav-app` does not compile (winit's platform) and pyright fails on `python/tests/test_figures.py`, neither near this change.
- No speed claim is made: the data look takes one uniform branch; the beauty look's added cost is unmeasured (no GPU). The coordinator should read `gpu.scene` before and after on the owner's PC.

## Merge notes

Built on `task/TASK-S25-48` (PR 370) and merged `origin/task/TASK-S21-06` (the `LookSpec`); both merge again when they move, and `origin/main` was merged last at the head of this branch. After 370 and S21-06 merge, their commits drop out of this PR's diff.

## Review round 2 (PR 436)

- **Heights are validated as the GPU gets them (f32).** A range finite and rising in f64 (`[-1e300, 1e300]`,
  `[1.0, 1.000000000001]`, `[1e38, 1e39]`) became infinite or two equal edges in f32 and `smoothstep` gave NaN.
  `ColourRuleSpec::validate` now requires `|edge| <= MAX_BLEND_HEIGHT` (1e7 m) and `from < to` after the cast
  to f32; test `a_bad_rule_is_refused_with_its_path_and_the_mended_rule_is_not` has each case plus accepted
  controls. Reverting the check makes the test fail.
- The text-match test is renamed `the_shader_still_says_the_twins_arithmetic` and says it is a text guard only; its
  control plants a changed constant in each line. The real guard is the GPU twin test (not run here).
- GPU test 4 is renamed: it changes the world hash only, it does not evict and re-mesh.
- `slot_brick_hash` folds `key.x as u32`, so bricks 2^32 apart in a coordinate alias: unreachable at world scale, noted.
- The jitter factor can exceed 1 (up to 1 + jitter/2 = 1.5); the framebuffer clamps it, so no clamp is added.
- The `--against` validation report is the slice close-out's, not this task's.
