# TASK-S11-02 report: fields and roles

Branch `task/TASK-S11-02` (also `claude/task-s11-02-fields-roles-wjc5tq`). Brief: `docs/slices/S11.md` §2, rows F1, F2, F4, §8 step 5. The record and the calls worth a second look are in `docs/slices/S11.md` §7, under "TASK-S11-02".

## Built
- New crate `crates/cav-data` (purpose and allowed dependencies at the top of `lib.rs`), `cav_data::fields`: `REFERENCE` (31 fields, 5 tables), `Field`, `Table`, `Role`, `Dtype`, `Axis`, `resolve`, `select`, `check_columns`, `listing`, typed `DatasetError` with stable codes.
- Generated from `REFERENCE`: `docs/datasets/fields.md`, `python/cavendish/_fields.pyi`, MCP `fields` tool (`crates/cav/src/mcp.rs`, ten tools now). `CAV_BLESS=1 cargo test -p cav-data` rewrites the files.
- `xtask` PLAN row for `cav-data`; `docs/ARCHITECTURE.md` rows; recipe `docs/extending/a-dataset-field.md`.

## Tests (all with control arms; criteria are in their doc comments, written before measuring)
- `cav-data`: 12 pass after the review (`the_roles_are_the_ones_the_plan_says`, `a_long_name_is_refused_before_it_is_searched`, `a_huge_page_number_is_an_empty_page`, `the_two_row_distance_is_the_matrix` added; `unknown_field_names_its_nearest` tightened), 8 before: (`every_field_has_a_role_unit_and_shape`, `a_column_outside_the_reference_is_refused`, `the_field_docs_and_stubs_are_generated`, `a_target_among_inputs_is_refused`, `unknown_field_names_its_nearest`, `only_kind_is_held_by_two_tables`, `the_listing_is_paged_and_typed`, `errors_carry_stable_distinct_codes`).
- `cav --test mcp -- --skip gpu_`: 8 pass, including `mcp_fields_pages_the_reference_and_types_its_errors`.
- `cargo test -p xtask`: 43 of 43 here (the reviewer's box had 42: `cargo tree --offline` missing a download); dependency table and recipes pass. clippy `-D warnings` clean on `cav-data`, `cav`, `xtask`; `cargo fmt --check` clean.
- The F1 control found a real fault on its first run (a `|` in `meta.log_r`'s description); fixed, not the check.

## Not run, and why
- `cargo xtask quick` as a whole: this cloud box fails in two places that are not this change: `winit` "platform not supported" (clippy of the whole workspace, `cav-app`), and pyright errors in untouched `python/tests/test_figures.py` (numpy typing in this environment). I did not change either.
- The four `gpu_mcp_*` tests fail here (no GPU); they need the owner's PC.
- Python tests `test_leaking_field`, `test_unknown_field`: need S11-01's extension. `cav fields` CLI: S11-04. The builder's call of `check_columns`: S11-13.

## For the coordinator (GPU tier)
Nothing new. Run the existing `gpu_mcp_*` tests in `crates/cav/tests/mcp.rs` as usual; no pictures.

## Calls worth a second look
See §7. Chiefly: the three extra error variants, `Meta` as a fifth table, `tracks.position@shot` as `[T, D, S, 3]`, snake_case error codes (S11-01 must mirror them), and that internal fields are not refused as targets.

## After the review (PR 342)
See `docs/slices/S11.md` §7, "Review of PR 342": the role map, `MAX_NAME_LEN` and `NameTooLong`, a two-row distance, saturating page arithmetic, a real alternative-resolver control for F4. Each fix was run with its change reverted and failed.
