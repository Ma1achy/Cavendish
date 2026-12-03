# TASK-S11-11 — channels and the ULDM tone (report)

**What was built.** `cav_sim::channels` (`Channel { Target, Ambient }`, `Injection::Tone`, `Towers`, `add4`);
`BodySpec.channel` and `SceneSpec.injections` (neither written when default/empty); `Signal` carries
`targets`, `ambient`, `uldm`, `noise`, and its `gradiometer` is formed only as
`((targets + ambient) + uldm) + noise` (`Signal::add_in`, `add_for`, `inject`, `add_noise`); the engine's
`assemble` keeps each source's channel; `channel.npy` `(T_max, D, 4)`; `BUNDLE_VERSION` 6.

**Bundle version.** Main is at 4 and TASK-S29-03 takes 5, so this task takes 6 (the brief's number). Whoever merges
second must check the number and the doc line in `bundle.rs`.

**Tests (all pass; each has a control arm).** `crates/cav-sim/tests/channels.rs`: `channels_sum_to_the_phase` (N6),
`scenes_with_no_tone_or_ambient_keep_their_bits` (old running sum, bit for bit), `uldm_has_no_comb` and
`a_tone_at_a_billion_seconds_is_its_closed_form` (N7), `injections_and_channels_are_validated_and_round_trip`;
`bundle::tests::a_bundle_holds_the_channels`.

**Calls worth a second look.**
- The floor and the world are always `Target`, so a scene with no ambient body keeps its old bits (V1). A body
  declared ambient reorders the rounding for that scene by design.
- The tone is on ΔΦ only, not on the two interferometers.
- Populations (S6) are not in `main`: they take `channel` when they land (recipe step 6a).
- `short_scenes_keep_their_bits` hashes every `.npy` of a bundle; the fixture is never regenerated, so the hash now
  skips the new `channel.npy` (held by the tests above). No fixture or tolerance changed.
- The N7 tone-at-1e9 s test calls `Injection::phase` with a `Time` directly, since the schedule's shots are still
  `f64` seconds until TASK-S29-03.

**Pre-existing on Linux (fail identically on origin/main):** `dev::the_s1_scene_files_are_their_builders`,
`spec::folders_save_and_cost_nothing_unused` (same hash value on main), `short_scenes_keep_their_bits` (exact-solids).

**GPU tier / pictures for the coordinator:** none (no render or GPU change). Run `cargo xtask oracle` and
`validate --report` as usual: the `bundle.round_trip` case now lists 20 files.

## Review fixes (second pass)
- Bundle file counts 19 -> 20 in `cav-engine/tests/forward.rs` (39 -> 41), `cav/tests/cli.rs` (19 -> 20 and 22 -> 23),
  `cav-memtest/tests/spec_bounds.rs`, `cav-plot/tests/figures.rs` (29 -> 30); all four targets pass.
- `cav-engine/tests/channels.rs`: the engine's assembly against a cold read, the exported bundle, and that editing a
  tone or a body's channel recomputes no body; mutating `inject_all`, the channel passed to `add_in` and the key's
  handling of `channel` each fail them (checked). Found on the way: `add injections …` was refused on a scene with
  none (the empty list is not written); `paths::insert` now makes it.
- Memory: the four channels made every signal hold four more arrays, and `slow_the_forward_store_stays_within_its_budget`
  failed (373 MiB). A signal now holds its channels apart only when it needs to (an ambient body, a tone, noise);
  until then the targets are the gradiometer itself (old memory, old bits). `Signal::part` and `parts` read them.
- World scenes: `slow_scenes_with_a_world_keep_their_bits_and_sum_their_channels`. Phase reduced by `fract`;
  bounds stated in `channels.rs`; measured control count (23 of 27) and the `channel.npy` fixture status in S11 §7;
  the merger note left the bundle's doc; `{:e}` in the frequency message. Floors raised (quick 1076, slow 77).
- Environment: `cav-app` cannot compile here (winit refuses this target), so whole-workspace clippy and
  `cargo xtask quick` could not run; clippy is clean for cav-sim, cav-engine, cav, cav-plot, cav-memtest.
