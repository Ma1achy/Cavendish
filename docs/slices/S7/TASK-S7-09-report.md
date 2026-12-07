# TASK-S7-09: the spec and the surfaces (contact, dynamics tiers, stage)

Spec, surfaces, tiers, materials, the stage and the commands, with no solver. Nothing runs unless a
body has `contact`. The criteria, results and calls are in `docs/slices/S7.md` §7 (TASK-S7-09).

## Built
- `cav-sim::dynamics` (`spec.rs`, `key.rs`, `mod.rs`): `ContactSpec`, `Collider`, `ContactRole`,
  `Tier` (Preview, Standard, Reference, Custom; frame 2^-n s, substeps a power of two), `SleepSpec`,
  `DynamicsSpec`, the pair rules (friction `√(μaμb)`, restitution the larger), validation in words,
  and the stage's cache key (`key_of`, FNV-1a over the canonical text of what can change the run).
- Fields: `BodySpec.contact`, `SceneSpec.dynamics`, `FloorSpec` and `Material` friction and
  restitution. All are skipped when absent, so older files keep their bytes.
- `cav-engine::dynamics`: the stage shell, run only when the key changes; `Subsystem::Dynamics`.
- Commands: `spawn … contact [analytic]`, `push <body> <jx> <jy> <jz>` (one edit, one undo,
  `Δv = J/m`), `dynamics tier …`; the same through `cav`, the MCP and the panel `Insert`.
- Inspector: a Contact card on bodies and a Dynamics card when nothing is selected.
- Docs: `docs/ARCHITECTURE.md`, `docs/extending/a-body-or-a-motion.md`, `a-material.md`.

## Tests run (CPU only, no gpu, demo or validate tier)
- 14 new quick tests (cav-sim 6, cav-engine 6, cav 2), each with a control arm; the key tests were
  mutation-checked. `every_schema_field_has_a_widget` extended. Floor raised 1283 → 1297.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all --check`: clean.
- Quick tier (`cargo nextest`, `not test(gpu_) and not test(slow_)`): 1297 run, 1289 passed, 8 failed.
  All 8 fail identically on a clean origin/main (pre-existing, not changed):
  `cav-core` `the_linear_kernel_s_far_slope`, `validation_c3b_s_far_cells_are_within_their_terms`,
  `validation_c3b_s_ledger_is_not_vacuous`; `cav-sim` `the_s1_scene_files_are_their_builders`,
  `folders_save_and_cost_nothing_unused`, `short_scenes_keep_their_bits`; `cav-app::editor`
  `a_held_nudge_is_one_undo_and_esc_cancels_it`, `a_held_session_while_playing_is_one_undo`.
- Two existing tests changed for the new surfaces, not weakened: the S19 card order gains
  `contact`; the `push` console example names the spawned `sphere`.

## Environment notes
- `cargo xtask quick` stops at pyright (4 errors in `python/tests/test_figures.py`, pre-existing and
  environmental), so clippy and nextest were run directly.
- cav-app does not build on this Linux container without a winit backend; a temporary dev-dependency
  was used locally and not committed.

## Calls worth a second look
See `docs/slices/S7.md` §7: `push` is an edit, not an `At`/`Impulse` rule (events are not on main);
no `Stage::Dynamics` variant; the key holds the whole world spec until the broad phase exists.

## For the coordinator
No gpu test and no picture are needed. Optional: look at the Contact and Dynamics inspector cards.
