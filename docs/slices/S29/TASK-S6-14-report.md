# TASK-S6-14: events and triggers as data (rows E1–E4, E7 in part, T3)

## What a scene can now say
`SceneSpec.events: [RuleSpec { label, when, after, repeat, then }]`, not written when empty.
- **Conditions:** `At(Time)`, `Shot { tower, k }` (the shot's launch), `Enters` / `Leaves { body, region, whole }`, `Meet { a, b, distance }`, `Fired { rule }`. Regions: `Box`, `Sphere`, `HalfSpace`, `Cylinder`, each with an exact 1-Lipschitz signed distance.
- **Actions:** `Spawn`, `Remove`, `Motion` (pre-baked: a `Sequence` joint; live: a new segment), `Impulse` (via `live::impulse_in`; a zero impulse hands a body to the live law), `Material`, `Density` (a derived scene material `name~2`).
- **Resolver** `events::resolve(spec) -> Resolved { scene (no rules), firings }`: earliest candidate by `(instant, rule, count)`; only rules watching a touched body are scanned again. `SceneSpec::resolved()` is called by `read::signal_of`, `reading_in`, `bundle::write_with`, `Forward::schedule`; the engine keeps the resolved scene in a box (`None` without rules), draws it through `Engine::frame`, logs firings (`Subsystem::Events`), exposes `Engine::firings()` and the console `events`. Rule edits are ordinary `Set`s (one undo); firings are derived.
- **Crossings:** conservative advancement on `Motion::speed_bound` / `speed_until` (closed per kind and combinator; `Keys` Hermite by its Bézier hull; a pass is zero before it starts and after it stops), then bisection on `Time` to 2⁻³⁰ s; fires at the right end.

## Criteria (written in `crates/cav-sim/tests/events.rs` and `crates/cav-engine/tests/events.rs` before measuring) and results
- Regions exact, Lipschitz at 4×10⁴ pairs; Chebyshev control below truth. **Met.**
- **E1** timed spawn = body with `appears: t`, bit for bit, t = 5 s and 1e9 s; control: 1 s late differs. **Met.**
- **E2** firings within [0, 1e-9] s after the analytic crossing: pass into a box, circle out of/into a sphere, pendulum across a half-space, live ball into a box, two passes meeting; at 0 and 1e9 s; a 10 µs excursion found; a touch (sd = 0 exactly) does not fire, 1e-6 m inside does; a fixed 1/60 s scan misses the excursion and is 9.9 ms late on a wide box. **Met.**
- **E3** Pass → Circular → Live: resolved bodies equal the bodies written by hand and every channel is the same bits; material, density, remove, impulse likewise; a joint 1 ms off differs. **Met.**
- **E4** (`a_chain_of_events_replays`): ten chained rules; same firings after journal replay, undo and redo. **Met** (thread counts: the resolver is single-threaded and pure; not separately varied).
- Words: unknown body, spawn with `appears`, repeat on an instant, zero-delay cycle, cascade of 65 (limit 64 resolves), jump joint, no speed bound: each refused naming the rule. Speed bounds ≥ sampled speed over 10⁵ instants for 11 kinds and ≤ 4× of it. **Met.**
- **T3:** 64 rules, 8 oscillators, 86,400 s, 174 firings: 13.6 ms in release (cloud box); the criterion (≤ 2 % of the read) holds by orders of magnitude. No `cav bench resolve` command was added; measured by a throwaway test.
- Memtest `slow_the_undo_history_is_bounded_by_bytes` passes (the feature adds one empty `Vec` to the spec).
- `cav-sim` full suite: 3 failures, two pre-existing (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`), the third (`every_leaf_has_a_unit…`) was mine and is fixed. `cav-engine` suite passes. fmt and clippy `-D warnings` clean for cav-sim, cav-engine, cav, cav-render.

## Where it parts from the brief (one line each)
- A rule fires on a *transition*; a body that appears or is spawned inside a region has not entered it. Armed from the instant of its last action.
- Live `at` in a rule's motion is replaced by the firing instant (the author cannot know it).
- A switched joint may be `2·v·2⁻³⁰` m apart (`JointSlack`), since both motions meet at the crossing, not at the firing.
- Stepped live bodies' speed bound is a guard (1.5 × max(|v| + h|a|)), not a proof; flights are exact.
- Grazing: after 64 floor-sized steps the step floor doubles to 2⁻¹² s, else a 2 s slide is 2×10⁹ steps.
- `After` re-arms from the action instant; a leave-and-re-enter inside `after` is not seen.
- Segments are appended bodies `label#n`; per-body views of the signal index them after the scene's own.
- No dedicated rules card in the inspector: the generic path editor edits every field (`set events[0].when …`).

## For the coordinator on the owner PC
`cav-app` and the GPU do not build here (winit), so nothing in them was touched or run. Please run: `cargo xtask quick`, `cargo xtask gpu`, `cargo xtask oracle`; `cargo test -p cav-app --test shell every_schema_field_has_a_widget` (the schema gained `events`); and look at a scene with a spawning rule (Engine::frame now returns the resolved scene, so spawned bodies should be drawn; the voxel trees are of the authored bodies only, check a spawned voxel body draws). Not done (TASK-S29-06): `Reading` conditions, `Schedule`/`Record`/`Mark`/`Noise`, the lanes' firing marks (`gpu_firings_draw_on_the_lanes`), the inspector card; `dev-events` scene and L5's wasm half.

## Merge fix: `log` abridges each entry (the answer cap no longer depends on the schema's size)

Merged with main and the other open PRs on the owner's PC, `the_log_lists_five_schema_answers` failed:
five schemas (963,180 bytes) left under a tenth of the 1 MiB answer cap, and the app's
`an_answer_is_one_log_entry_and_log_is_not_echoed` listed 4 of `log 5`. The schema grows with every
slice, so holding five whole schemas under nine tenths of the cap was a test of the schema's size, not
of the property. The design is changed, not the numbers: `log` now prints each entry abridged to
`MAX_ENTRY_LINES` (24) lines and `MAX_ENTRY_BYTES` (8 KiB), then one line saying how many lines and
bytes were left out. The log keeps the whole entry (an answer is still one entry); `cav exec` still
prints an answer whole. So `log N` fits in the cap for any N up to a few hundred, at any schema size.

- Engine test renamed `the_log_lists_five_long_answers_whatever_their_size`: the schema, three
  answers of 250 kB and a 2 MiB line, `log 5` lists five, under a quarter of the cap, each marked as
  abridged. Control: the five whole answers are over the cap, so only the abridging lets them fit.
- App test: a second arm with five 400 kB answers (control: 2 MB whole, over the cap); `log 5` lists
  five and leaves the log as it was.
- The whole-schema size bound was removed because it guarded nothing the abridging does not now hold.
  No tolerance or fixture moved. Floors: no test added or removed (one renamed), so quick stays 1656.
