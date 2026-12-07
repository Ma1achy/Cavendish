# Adding a dataset field: a column with a role

**Example to read:** `shots.phase` and `tracks.position@ref` in `REFERENCE`
(`crates/cav-data/src/fields.rs`), beside `select`.

A dataset column exists once, in `REFERENCE`. The page `docs/datasets/fields.md`, the Python stub
`python/cavendish/_fields.pyi` and MCP's `fields` tool are generated from it, and a builder that
writes a column that is not in it is refused (`check_columns`). The role decides whether a model may
be shown the column, so choosing it is the one real decision.

1. **Choose the role** (`plan/ML-AND-API.md` §2). Ask what a real instrument would have recorded:
   - `Observable`: it would have (a phase, a readout time, the shot mask). A model may take it as input.
   - `Target`: it is ground truth (a position, a mass). A model may be asked for it, and is shown it
     only with `allow_leak` and a reason.
   - `Nuisance`: it is part of the signal that a denoiser removes (a channel, a noise draw). A target
     for denoising, never an input.
   - `Internal`: numerics and debugging (a ledger, a Fisher matrix, a seed).
   When unsure, choose the stricter role: a field that is wrongly `Target` costs a reason in a call,
   a field that is wrongly `Observable` fools a model without a word.
2. **Add the row** to `REFERENCE` in `crates/cav-data/src/fields.rs`, in the table it belongs to.
   Give the dtype a shard stores, the shape **in one window** (`T` shots, `D` towers, `S` sources,
   `E` events, `P` parameters), the unit (`1` for a dimensionless number, `text` for text) and a
   description that states the frame and the edge cases (padding, absent sources). No `|` in it. The
   name must be new in its table; a bare name already held by another table makes both need
   qualifying, so prefer a name that is new everywhere.
3. **Regenerate**: `CAV_BLESS=1 cargo test -p cav-data` rewrites `docs/datasets/fields.md` and
   `python/cavendish/_fields.pyi`. Commit both. Without it `the_field_docs_and_stubs_are_generated`
   fails and says so.
4. **Write the column**: `read_window` (`crates/cav-data/src/window.rs`) fills every column of a window and
   calls `check_columns` at its end, so a column without a row fails the window naming it. Add the
   column in `read_window` beside its table's others. A time that must keep its exact span (an event's,
   the window's) takes a second I64 `*_span` column, as `events.start_span` and `meta.window_span` do. A
   column the read cannot give for a recorded run is NaN there, not absent (`source.rs`, `read_runs`).
5. **Add its line to the role map** in `the_roles_are_the_ones_the_plan_says`
   (`crates/cav-data/src/fields.rs`): the qualified name and the role, written by hand. This is the one
   guard of the role itself: `a_target_among_inputs_is_refused` checks that `select` obeys the table,
   not that the table is right, and the generated files follow whatever the row says once blessed.
   The test fails for a row missing from the map and for a role that differs, so a role changes in two
   places in one commit, on purpose.
6. **Other tests that hold it**: `every_field_has_a_role_unit_and_shape` (the row is complete),
   `a_column_outside_the_reference_is_refused` and `mcp_fields_pages_the_reference_and_types_its_errors`.
