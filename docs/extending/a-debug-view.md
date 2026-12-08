# Adding a debug view or a counter set, with its console, CLI and MCP faces

**Example to read:** the row `overlay.bands` and the row `counters.cache` of
`crates/cav-engine/ui/debug.ron`, `ViewField::Bands` in `crates/cav-engine/src/debug.rs`, and the
host's `Host::counters` in `crates/cav-debug/src/lib.rs`.

The debug views and counter sets are one data table, read by the console, `cav debug`, the MCP
tools and (with the panel of TASK-S25-42) the window. A **view** is a pane overlay switched by
`debug show <id> on|off`; a **counter set** is a query, `debug dump <id>`, over the profiler's
counters and gauges by name prefix; a **profile** row is one of the console's `profile` verbs.
Every answer has a JSON form (`cav-debug/1`, compact, capped, the cap stated) and a text form of
at most ten lines.

## A view (an overlay a pane draws)

1. **Draw it.** If it is a new overlay, give `Overlay` (`crates/cav-sim/src/voxel_view.rs`) a
   field (documented, `#[serde(default)]`, left out when off, so that old journals and scenes read
   the same) or a `WorldOverlay` variant, and draw it where the others are drawn
   (`crates/cav-render/src/scene.rs`). It is a view's state: journalled, never undone.
2. **Name what switches it.** Add a variant to `ViewField` and its arms in `ViewField::is_on` and
   `ViewField::set` (`crates/cav-engine/src/debug.rs`): `set` changes only its own field.
3. **The row.** Add it to `crates/cav-engine/ui/debug.ron`: `id` (`overlay.…`), `label`, `about`,
   `kind: View(YourField)` and `line`, the console line that switches it on.
4. **Its faces.** The console, the CLI's `--help` and `debug list` are made from the row, so there
   is nothing more to write for them. The MCP face is `debug_view`, which takes any view's id: add
   the id to `mcp_face` in `crates/cav/tests/mcp.rs`.

## A counter set (a query over counters)

1. **Count it.** The counters and gauges are the profiler's (`cav_prof::count!`,
   `cav_prof::gauge!`), catalogued in `docs/profile/spans.md`; a set only selects by name prefix.
2. **The row.** In `ui/debug.ron` the row is `kind: Counters(())`; its set goes in
   `ui/debug_counters.ron` under the same id, `(counters: ["prefix."], gauges: [...], rates: [...])`.
   That file is compiled in only with `prof`, so a build without the profiler holds no profiler
   name (`PR-P3`); put no counter name in `debug.ron`. A rate is
   `Share(label, part, other)` (a hit rate over the run) or `PerSecond(label, counter)` (since the
   set was last read), and `line` is `debug dump <id>`.
3. **Its faces.** `profile_counters` takes the id as `set`; add it to `mcp_face`.

## Always

- `every_row_has_a_console_handler` (`cav-engine`) parses each row's line and checks it is the
  request its kind makes, and fails for a row that is not (its control plants three);
  `mcp_has_a_face_for_every_debug_row` and `cli_debug_has_every_row_of_the_table` (`cav`) do the
  same for MCP and the command line.
- An answer is capped: `cap_json` and `cap_text` state what they dropped, and
  `a_cap_is_stated_and_never_silent` holds them to it. A new answer type uses them.
- The engine never reads the profiler's values (a source scan holds every engine crate to it, so
  that profiling cannot change a number): what reads them is the `DebugHost` the client installs
  (`cav_debug::install`), not the engine.
