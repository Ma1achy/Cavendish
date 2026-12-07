# A level selection rule

**Example to read:** `lt1_b_a_hover_across_a_switch_changes_nothing` in
`crates/cav-sim/src/world/cut/tests.rs`.

Use this to change how the world picks which bricks to draw (the cut of `crates/cav-sim/src/world/cut.rs`),
to give it a new source of `E`, or to add a criterion. Design: `docs/research/lod-transitions.md` §5.1, §10.

1. **What the rule reads.** A `CutSource` answers, per node `(level, key)`, `NodeInfo`: empty or
   not, `E` in 1/256 finest cells (`to_error_units`, rounded **up**) and a cost. `E` must be
   monotone (a parent's at least each child's): the stored `CoarseError::total` is; `WorldCut`
   adapts a `World`. A test source is a few lines (`Solid`, `Slab` in the tests).
2. **What the rule decides.** `select()` takes a `View` (`View::perspective` or
   `View::orthographic`: an eye, `s`, `κ`, `τ`), the last frame's `CutState`, an optional `Budget`
   and `CutOptions { balance, hysteresis }`, and returns a `Cut`: the drawn nodes (a partition,
   ascending), the cost, the reported `tau_eff_milli` and whether the budget set it. Feed
   `Cut::state()` back next frame; a cut with no state is the rule alone.
3. **Keep it integer.** The decision `(κ E s)² > (16 τ d)²` and every set are integers and
   `BTreeSet`s: no `sin`, `ln`, `atan2`, no hash order, no float in a comparison. A float in the
   deciding path fails the golden swap log on another platform (`an_f32_cut_differs_from_the_integer_one_far_from_the_origin`
   shows what a float build does). The only floats are the conversions at the edge (`View::perspective`,
   `to_error_units`).
4. **A criterion** is a function of a flight or an eye and a count, written in the head of the
   test **before** it is measured, with the control arm that must fail it (the raw rule, balance off,
   cutting the farthest nodes, an `E` from the cell size alone). Use `SwapLog` for swaps and
   `partition_defects` for holes.
5. **The golden swap log** (`crates/cav-sim/tests/golden/lod_cut_swaps.txt`) is a function of the
   rule. If a change to the rule moves it, say why in the slice notes and rewrite it once, by
   hand, from the new run: never to make a failing run pass.
6. Update `docs/ARCHITECTURE.md`'s row and the slice notes.
