# TASK-S21-06: looks as data

A beauty look and a data look (the identity on colour maps), switchable per pane, with a badge when lighting
shifts colours, saved in the scene and the session. Built on a branch from `main` at 89929c0; CPU tiers only
(the cloud box has no GPU).

## What was built

| Piece | Where |
|---|---|
| `LookSpec`: one record, every field a layer defaulting to its data-look value; `data()`, `beauty()`, `layers()`, `shifts_colours()`, `badge()`, `name()`/`parse()` | `crates/cav-sim/src/look.rs` |
| A pane's own look (`ViewSpec::look: Option<LookSpec>`, `effective_look`) and the scene's (`SceneSpec::look`, stage `nothing`) | `view.rs`, `spec.rs` |
| `lighting data\|beauty\|scene [@N]` (`ViewCommand::Lighting`: a view's, never undone, in the journal as its line), View ▸ Lighting | `cav-engine` `command.rs`, `console.rs`, `engine.rs`; `cav-app/ui/actions.ron`, `header.rs` |
| The renderer's resolution, in its own module: `ResolvedLook::of`, `with_scene_look` (borrows unless the scene's look must be written in) | `crates/cav-render/src/look.rs` |
| The one layer today, `emitter_light`: the light volume's fetch group is bound only when the pane's look has it; else the off group | `world.rs` (`WorldDraw::emitter_light`, one `filter` at the bind) |
| The badge `lit: colours shifted wherever emitters light them (the beauty look: emitter_light); …` in the pane's header notes, from `cav_render::look::badge`: the resolved look (style included), a world drawn, and the world's level tint shown (`overlay bands\|level`). Voxel-body legends do not count: the volume does not light bodies | `cav-render/src/look.rs`; `header.rs` (`warnings`) |
| The recipe for the layers after this one | `docs/extending/a-look-layer.md`; `docs/ARCHITECTURE.md` |

**Shader changes: none.** The look decides which bind group group 1 is, per pane; `world_render.wgsl` is
untouched, and `world.rs` gains a field, a `lit` line and a `filter` (so PR 370's merge is three small hunks).
Later layers that need a uniform append to the world's uniform and keep the data look's value the identity
(recipe step 4).

## Pass criteria (written before measuring) and results

| # | Criterion | Control arm (fails when the property breaks) | Result |
|---|---|---|---|
| 1 | The default is the data look and writes nothing; both looks round-trip; an old file reads as data; a typo is refused | the beauty look is not the default and writes its layer | `look::tests` pass |
| 2 | Every field of `LookSpec` has a row in `layers()` (a layer cannot slip past the badge) | a record with an extra field differs from the table | pass |
| 3 | The badge needs a colour map and a layer that shifts it | the data look never shows it; the beauty look over no colour map does not | pass |
| 4 | The data look resolves to what the renderer did before looks (key light by style alone, no emitter light in any style) | the beauty look in a shaded draw differs | `cav-render` `look::tests` pass |
| 5 | A pane with no look follows the scene's; its own wins; a data scene copies nothing | unresolved, a beauty scene's pane is the data look | pass |
| 6 | `lighting` sets, clears and refuses; per pane; kept by the journal and its replay; `view home` and `undo` leave it; the scene's look is written and read, a data scene writes none | a journal without the line replays to the default; the other pane is untouched | `crates/cav-engine/tests/lighting.rs`, 5 tests, pass |
| 7 | **gpu:** the data look's bytes are those of a world without emitters (no look chosen = data = volume never attached), the beauty look differs in at least 200 pixels, none darker; scene look as default, pane's own wins; flat draws equal | the beauty look differing is the control of the first; the first fails if the gate is missing | **not run** (below) |

## For the coordinator on the owner's PC

Run `cargo xtask gpu` (or `cargo test -p cav-render --test gpu_look`). The test is
`gpu_the_look_decides_whether_the_emitters_light_the_world` (`crates/cav-render/tests/gpu_look.rs`): a full
8 m chunk, a lamp 1 m from its west face, the light volume filled and attached, drawn six ways. It was written
blind. If it fails on the first assertion, the gate in `WorldGpu::draw` is missing a path; if it fails on
the beauty count, check the frame of the position the fetch reads (S21-10 notes metres from the grid origin;
the test puts the target at the origin to avoid the question). Also re-run the existing `gpu_render`,
`gpu_world` and `cav` gpu tests: no picture should change (the data look is the default), and `gpu_render.rs`
only gained `look: Default::default()`. No picture is needed for a demo; the badge is a header note.

## Calls worth a second look

- `LookSpec` is a flat record of layers with two presets, not two records; a mixture reads `custom`.
- The scene carries a look (`set look {…}`, absent from files in the data look) and a pane may override it:
  chosen so a saved scene opens as its author looked at it, and a pane can still be the data look.
- Views are not saved in scene files today (only the journal holds them), so "saved in the scene" is the scene's
  `look`, and "in the session" is the journal's `lighting` line. A saved views list would carry the pane's field
  already (it is in `ViewSpec`'s serde).
- The badge counts a legend (`range` or a material list) as a colour map. The world's own materials are not
  yet a legend; when S21-05 adds voxel colour, the world's palette should count.
- Not done: the emitter volume is still not attached by the application (nothing calls `set_light` outside
  tests); the layer gates a bind that the app will make when S21-07/-11 wire it. `plan/IDEAS.md` below.

## Checks run

Passed here: `cargo test -p cav-sim -p cav-engine -p cav-render --lib --tests` (every non-gpu test), clippy with
`-D warnings` over the workspace, `cargo fmt`, the slow memtest `slow_the_undo_history_is_bounded_by_bytes`, the
`cav` bin's CPU `prof_tests` (`cargo test -p cav --bins -- prof`: 58 pass; its three `gpu_` tests need an adapter).

Not clean here, and not caused by this task: `cargo xtask quick` stops at pyright (four numpy-typing errors in
`python/tests/test_figures.py`, a numpy version on this box); two `cav-app` editor tests
(`a_held_nudge_is_one_undo_and_esc_cancels_it`, `a_held_session_while_playing_is_one_undo`) fail identically on
`origin/main` (checked in a clean worktree).

Details:

CPU: `cargo test -p cav-sim -p cav-engine -p cav-render`, `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo fmt`. No new profiler span or counter, so `docs/profile/spans.md`, `COUNTER_RULES` and `prof_tests`
are unchanged (the `cav` `prof_tests` were run). The memory test `slow_the_undo_history_is_bounded_by_bytes`:
see the PR. `LookSpec` is one byte, in the scene once and in each view; no per-body or per-tower field.
Linux note: `cav-app` does not build here without a `winit` backend feature (a pre-existing gap on this box); a
local x11 feature was added for checking and not committed.
