# TASK-S25-41: debug views and counters on every interface; the MCP profile tools

Branch `task/TASK-S25-41`. Slice entry: `docs/slices/S25.md` §7.44. Recipe: `docs/extending/a-debug-view.md`.
Requirements: `docs/research/profiler.md` §7.2, §8, §11 (`PR-I1` .. `PR-I4`).

## What the owner and an agent can now do

- `debug list | show <id> [on|off] | dump <id> [--json]` and `profile start | stop | status | summary |
  span <name> | diff <a> <b>` on the console (the window's console, `cav exec`, MCP `command`).
- `cav debug list|dump|show|profile` on the command line (`cav debug --help` prints every row).
- Seven MCP tools: `profile_start`, `profile_stop`, `profile_summary`, `profile_span`,
  `profile_counters`, `profile_diff`, `debug_view` (17 tools in all).
- One table, `crates/cav-engine/ui/debug.ron`, 14 rows (5 views, 3 counter sets, 6 profile verbs). A
  row added to it with no handler fails a test on each of the three interfaces.
- Every answer has `cav-debug/1` JSON (compact, one line) and a text form of at most 10 lines (a
  counter set) or 40 (summary, span tree, diff). Every response is capped; the cap is in the JSON
  (`cap_bytes`), what a cap dropped is in `truncated`, and text ends in a line saying what it left out.

## Design in four lines

1. The engine owns the table, the console grammar and the caps, and never reads a profiler value
   (the `PR-P1` source scan forbids it in every engine crate). A client installs a `DebugHost`.
2. `cav-debug` (new crate) is that host, over `cav-prof`: counter sets by name prefix with the change
   since the last read, a recording (start, stop, frame limits), the `cav-profile/1` summary, a span's
   tree and a diff. `cav`, and the window's `Shell`, install it.
3. A recording counts frames: the window's frame, or one script run in a headless session (an MCP
   `command` call, a `cav exec` line). A script that starts or stops a recording is not itself a frame.
4. A view row says which field of `Overlay` it sets; `debug show … on|off` produces the pane's
   overlay with that field changed and the others kept, as an ordinary view command.

## Tests (each with its control arm)

| Test | Crate | Property | Control |
|---|---|---|---|
| `every_row_has_a_console_handler` | cav-engine | each row's line parses to the request its kind makes | planted rows: unknown id, a view row with a non-view line, a verb that does not exist, an unknown kind in the RON |
| `a_view_switches_its_own_field_and_no_other` | cav-engine | on/off changes one field; shared `world` field replaced, not mixed | off for the cut leaves another world overlay alone |
| `a_cap_is_stated_and_never_silent`, `text_is_capped_in_lines_and_in_bytes_with_a_marker` | cav-engine | JSON within its cap, `truncated` says what went; text ends in a marker | a 10-byte cap is reported, not obeyed silently |
| `a_counter_set_answers_in_ten_lines_and_in_capped_json` | cav-engine | ≤ 10 lines; hit share and per-second rate right; JSON ≤ cap, never past the interface's | empty reading gives `n/a`, not 0 |
| `a_counter_set_reads_its_own_counters_and_the_change_since` | cav-debug | prefix selection and delta since the last read | `stream.made` is absent from `counters.read` |
| `a_recording_counts_the_frames_driven_and_its_summary_is_valid` | cav-debug | frames = frames driven; summary valid; text = JSON's verdict | stop before driving: 0 frames; a summary missing a key or on `/2` is invalid |
| `a_frames_limit_stops_the_recording_by_itself` | cav-debug | `frames 2` of 5 counts 2 | no limit counts all 5 |
| `a_span_tree_has_its_children_self_times_and_a_stated_cap` | cav-debug | children, self = duration less children, file and line; 300 children come back as 200 nodes, flagged | unknown name and frame refused with the names that exist |
| `a_summary_over_its_cap_says_what_it_dropped` | cav-debug | counters dropped are counted in `truncated` | 10 bytes: envelope kept whole with a note |
| `a_diff_is_exact_about_work_and_makes_no_claim_about_one_run_s_time` | cav-debug | a work counter up by one is `work-rose`; down is `work-fell` | a span twice as slow with the same work is `work-unchanged`; a state counter is not work |
| `mcp_has_a_face_for_every_debug_row` | cav | every row is a tool or an argument the tool declares | an unwired id has no face |
| `mcp_profile_session_counts_the_frames_driven` (`PR-I2`) | cav | start, three `command` calls, stop, summary: 3 frames; span tree; save and diff | start then stop: 0 frames; a frames limit stops it |
| `mcp_profile_answers_are_capped_and_say_so` (`PR-I3`) | cav | each answer within its cap on `town` | limit 10 gives `cap_bytes: 10` and `truncated`; a limit past the cap is held to it |
| `cli_debug_has_every_row_of_the_table`, `cli_debug_dumps_counters_and_profiles_in_one_shot` | cav | every id in `--help`; table lists all; view and counter lines run under `exec`; one-shot profile gives 3 frames | a misspelt id is refused with the nearest ids |
| `every_tool_runs_where_a_panic_is_an_answer`, `mcp_lists_its_tools_with_their_arguments` (`PR-I4`) | cav | 17 tools, each under `answered` | the bare-tool control is kept |
| `pr_p4_catalogue_matches_every_workspace_span_counter_and_gauge` | cav | the new `cli.debug` and seven `mcp.*` spans are in `docs/profile/spans.md` | the existing planted-span control |
| `the_recipes_name_things_that_exist` | xtask | the new recipe names only what exists | the existing control |

## For the coordinator to run on the owner's PC

No gpu-tier test or picture is new. Worth one look by eye (not a gate): in the window,
`debug show overlay.bands on`, `overlay.lod_cut` and `overlay.cache` on `town` draw the overlays the
rows name (`overlay.cache` is the octree's boxes; see below), and `profile start`, a few seconds of
use, `profile stop`, `profile summary` in the console gives a summary with the window's frames.
`cav-app` does not compile on Linux (its winit has no x11 or wayland feature); here it was checked with
those added locally and removed, so its own tests (`cargo xtask quick` on Windows) are for the PC.

## Calls worth a second look

- `overlay.cache` is the kept octree by level, not resident/missing/queued colours (`plan/IDEAS.md`).
- `cav-debug` is a new crate, because the reading cannot live in the engine (`PR-P1`'s scan) and both
  `cav` and `cav-app` need it. The alternative, a module in `cav` and another in `cav-app`, was two copies.
- A headless "frame" is one script run. The summary's `frames.driven` says what was counted.
- The summary is the subset of `cav-profile/1` a snapshot holds; TASK-S25-37's writer replaces
  `cav_debug::summary::build`. Likely merge touch points with the parallel profiler tasks: `mcp.rs`
  (tool list and count), `main.rs` (`USAGE`, one `debug` arm), `docs/profile/spans.md`
  (rows), `docs/slices/S25.md` §7.44 (renumber), `Cargo.toml` and `Cargo.lock`.
- `profile start` takes `level`, not `detail`/`gpu_stats` (-38 adds the latter).
- `cargo xtask quick` does not complete on this Linux box for reasons outside this change: clippy
  builds `cav-app`, whose winit has no x11/wayland feature, and pyright objects to the numpy installed
  here (`python/tests/test_figures.py`). In its place: `cargo clippy -p cav-engine -p cav-debug -p cav
  --all-targets -- -D warnings` clean, `cargo fmt` clean, and `cargo nextest run` over `cav-engine`,
  `cav-debug`, `cav`, `cav-prof`, `xtask`, `cav-sim` (no `gpu_`/`slow_`): all pass except three
  `cav-sim` tests that fail identically on `origin/main` (`the_s1_scene_files_are_their_builders`,
  `folders_save_and_cost_nothing_unused`, `short_scenes_keep_their_bits`: pre-existing, the platform's
  sin/cos). The workspace's dependency table (`xtask/src/workspace.rs`, `plan/REBUILD.md` §3.1) has the
  new crate's row.
- Pre-existing, not mine: on Linux `cargo test -p cav --bin cav` run in one process fails
  `pr_p5_work_counters…` (the profiler's process-wide state shared by tests); alone, and under
  nextest's one process per test, it passes.

## Review round 1 (PR 382)

Fixed, each with a test whose control fails on the stated mutant: out-of-range pane refused
(`check_pane` always true); `profile diff` bounded to a regular file (`is_file` guard removed);
quoted words for paths and names (`console::word` bare); all-sets `profile_counters` capped and
stated; the window's `profile start` frame not counted (`partial` skip off); dropped-span note and
a bounded span walk; gauges before counters; `cav debug profile` docs and its empty frame; `save`
documented as written as named; the `cav-app` row of `plan/REBUILD.md` §3.1. PR-I3 reworded (§7.44).
Not changed: the mixed `work-rose` verdict word, the `compiled_in()` probe, the `mcp_face` control.
