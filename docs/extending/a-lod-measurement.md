# A measure of the level of detail

**Example to read:** `the_hover_criterion_lt1b_passes_the_dead_band_and_fails_the_raw_rule_and_the_boxes`
in `crates/cav-sim/tests/lod_transitions_before.rs`.

Use this to add a criterion about how the world's levels change (once on approach, in order,
invisible at the switch, no chatter), and to check it against today's build and against the
rule that is meant to pass it. The instruments are `cav_sim::world::lod_audit` and
`cav_sim::world::swap_log`.

1. **Write the bound first**, in the head of the test, in numbers and units (frames, bricks of
   level 0, metres, pixels of a 1080-row pane). Do not measure before it is written.
2. **Name the rules.** Today's clipmap is `Rule::Today` (the real `clipmap::levels`, not a copy).
   A reference that is not in the engine is a [`PointRule`] (a function of distance, with or
   without a dead band) or a [`ReferenceCut`] (a cut of the octree by distance). A new candidate
   rule goes in beside them, in `lod_audit.rs`; it is not built into the renderer until its slice.
3. **Write the measure** as a function of a rule that returns a count (`approaches`, `hover`,
   `start_distances`, `fly_cut`, `band_error_px`, `CostModel::count`). Randomness is `Rng`
   (SplitMix64: a function of the seed on every platform); frames are 600 for a flight.
4. **Write the test with its control arm**: the rule that must meet the bound is asserted to
   meet it, and the rule that must fail it (today's build, or the raw rule) is asserted to fail
   it. A test whose control passes guards nothing; do not move the bound to make a control fail.
5. **On the GPU**, set `WorldGpu::swap_log = Some(Box::default())` on the renderer's world
   (`Renderer::world_parts`), draw the frames, take the log back (`swap_log.take()`); its
   `tally()` and `to_text()` are comparable with the CPU's because both use `SwapLog::observe`.
   Frustum culling makes items appear and disappear at the screen's edge (`from` is `None` for
   an item over a place nothing drew): keep the view's direction fixed or count only swaps with
   a `from`. Put the test in `crates/cav/tests/gpu_lod_swaps.rs`; its name has `gpu_` in it.
   For `LT-9` budget/resident-byte ceilings and `LT-10` rendered switch verification, see
   `gpu_lt9_budget_ceilings_and_notes`, `gpu_lt10_rendered_switch_within_one_pixel`, and
   `gpu_the_town_tinted_and_untinted_at_three_eye_heights` in `crates/cav/tests/gpu_lod_swaps.rs`
   plus `lt10_cpu_rendered_switch_matches_within_one_pixel` in `crates/cav-render/src/world.rs`.
6. Record the numbers in the slice notes with the control's.
