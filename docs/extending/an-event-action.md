# Adding an event: a condition or an action

**Example to read:** `Action::Material` in `crates/cav-sim/src/events/resolve.rs` (`State::apply`) beside this, and
`docs/slices/S29.md` §2 "Events".

An event is data (`RuleSpec`, `crates/cav-sim/src/events.rs`). The resolver turns a scene with rules
into a scene without them; the read, the renderer and the bundle only ever see the second. So an
action is **an edit of the scene from an instant on**, written as the data a person would write by
hand, and its test says exactly that.

## A new action
1. A variant of `Action` in `events.rs`, documented with units and frames; its fields' `x-unit`s
   (the paths test `every_leaf_has_a_unit_or_is_dimensionless_and_a_stage` holds them).
2. `Action::body()` if it names a body; the checks in `events::validate` (labels, numbers).
3. An arm in `State::apply` (`events/resolve.rs`). Use `current` to find the body's segment at the
   instant, `split` to end the old segment and start a new one (`label#n`, `appears` = instant), or
   edit in place (a `Motion` is a `Sequence` joint, `join`). Add the body's label to `affected` so
   rules watching it are scanned again from the instant. Refuse in words, naming the body.
4. A test in `crates/cav-sim/tests/events.rs`: the resolved bodies equal the bodies written by hand,
   every channel the same bits, with a control arm that a changed hand-written scene breaks.

## A new condition
1. A variant of `Condition`, validated in `events::validate`.
2. A function `h(t)` that is below zero while the condition holds, with `|ḣ| ≤ v` for a speed bound
   `v` (a signed distance is 1-Lipschitz). Add it to `State::scan_motion`, or give a firing time
   directly as `At` and `Shot` do (`scan_rule`).
3. Any body it watches must have `Poses::speed_until`; a motion without a bound is refused in
   words, never scanned by guessing.
4. A test that the firing is within 1e-9 s of the analytic crossing, near 0 s and near 1e9 s, and a
   control that a fixed scan at 1/60 s misses a short excursion.

Not done here: reading conditions and the tower, record and noise actions (TASK-S29-06).
