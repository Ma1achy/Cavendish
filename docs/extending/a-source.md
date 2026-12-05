# Adding a source: something with mass that is not a point or a sphere

**Example to read:** `Slab` (and `AxialDisc`) in `crates/cav-core/src/forward.rs`, and how the
floor becomes one in `crates/cav-sim/src/read.rs` (`SourceId::Floor`, `sources`, `contribution`).

A source is what the flight integral sums against. It answers one question: at an instant, what
is the difference of its potential between the upper and the lower arm of each interferometer?

## In `cav-core`: the kernel

1. Implement `cav_core::forward::Source` for your type:

   ```rust
   fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: f64) -> [f64; 2];
   ```

   It returns `(V(upper arm) − V(lower arm)) / G` for each interferometer, in kilograms per metre:
   `[lower interferometer, upper interferometer]`. `tower` is the tower's base in the world's
   frame (metres); `heights` are the two launch points' heights above it; `lower` and `upper` are
   the two arms' rise above their own launch point; `time` is seconds on the scene's clock.
   **Form the difference without cancellation**: work with offsets from the tower, and write
   `1/a − 1/b` as `(b² − a²)/(ab(a + b))` as `Mass` does. It must be exactly zero when `lower`
   equals `upper`.
2. If the source is not smooth in time (it appears, stops, starts), list the instants in
   `Source::breaks`, as `Mass` does.
3. Test it in `forward.rs` against something known another way: a closed form, or a sum of point
   masses (`a_disc_on_the_axis_matches_rings_of_point_masses` is the pattern), with a control arm.

## In `cav-sim`: the scene

4. Put what describes it in the spec (`crates/cav-sim/src/spec.rs`): a new optional part like
   `floor`, or a new kind of body; doc, unit and range on every field; a check in `validate`.
   A new field of the scene itself takes `#[serde(default)]` (files written before it must
   still load) and its place in `SceneSpec`'s `Default`; then every dev scene file gains it:
   rewrite them from their builders and read the diff ([a-dev-scene.md](a-dev-scene.md)).
5. Give it an identity: a variant of `SourceId` in `read.rs`, and its place in `sources()`. The
   order of `sources()` is the order contributions are summed in, which is part of what makes a
   signal the same bits every time: add to the end unless there is a reason.
6. Read it in `contribution()`: for each tower and each of its own shots (`shots.count(tower)`:
   towers may have different numbers) that it takes, `readers.of(tower).read_to(…)` at
   `shots.readout(tower, k)` (a `Time`; `k` is the position in these shots, which for a window of a
   long run is `shots.global(tower, k)` in the run: key any random draw by the run's number), written at `shots.starts[tower] + k`; untaken shots are exactly
   zero. Each tower's reader is its own instrument's, and each tower's shots are its own schedule's
   (`ArraySpec::schedule_of`: its start, end, count, jitter, gaps and windows): never assume two towers
   have the same number of shots or the same launch times. Ask the `cancelled` closure between shots.
   Report the estimate per tower, and a `Warning::about(tower, …)` for anything a person should
   know. If your source is the same for every shot (as the slab is), read it once per tower.
6a. Say which channel it is part of (TASK-S11-11). The signal's ΔΦ is the sum of four channels,
   `((targets + ambient) + uldm) + noise` (`cav_sim::channels`); a source's phase goes into
   `targets` or `ambient`. `read::channel_of` answers it: a body by its own `channel` field
   (`Target` by default, written in a scene only when it is `Ambient`), the floor and the world
   always `Target`. A new kind of source needs an arm there and nothing else: **sum it with
   `Signal::add_for(spec, source, &contribution)`**, never into `signal.gradiometer` itself, which
   `Signal` forms from the channels so that the channels add up to it bit for bit. A new
   *population* of sources (S6) takes a `channel` field the same way, defaulting to `Ambient`.
   A thing that is not matter (a tone) is an `Injection`, not a source: add a variant in
   `channels.rs`, with its `phase(tower, readout)` and its `validate`. A source whose phase is
   in a channel other than the two matter ones belongs in `uldm` or `noise`, which only
   `inject_all` and `add_noise` write.
7. Tell the engine what its contribution depends on: `key()` in
   `crates/cav-engine/src/forward.rs` hashes the part of the spec a source is made from. A source
   whose key leaves something out is served stale from the cache. (The compiler asks for the
   arm; it cannot ask whether the arm names everything.)

## Tests that then hold it

- A null or a closed form as a validation case beside `validation_infinite_floor_null` in
  `read.rs` (recipe: [a-validation-case.md](a-validation-case.md)).
- `engine.cached_sum_equals_cold_run` and `dragging_one_body_recomputes_that_body_only`
  (`crates/cav-engine/tests/forward.rs`): add an edit of your source and see it recomputed, and
  only it.
- `engine.thread_count` (`read.rs`): add a scene with your source.
- If its cost can be set by a field (a resolution, a count), a bound and a test in
  `crates/cav-memtest/tests/spec_bounds.rs`.

- A scene of your source with one body declared `Ambient` and a tone: `channels_sum_to_the_phase`
  (`crates/cav-sim/tests/channels.rs`) loops over the library; add yours if it is not there.

- A new field of the scene shows wherever the scene's fields are listed: update
  `paths::tests::ls_lists_children_with_kind_unit_range_and_doc`,
  `console::tests::queries_render_as_text` and `cli_get_set_ls_edit_a_file`, and
  `dev::tests::the_s1_scene_files_are_their_builders` fails until the files are rewritten.

Followed on 24 Nov 2026 from step 4 on, with a made-up source (a second slab, `ceiling`, read
with the existing `Slab` kernel; steps 1 to 3, a new kernel, were not exercised): the compiler
asked for the field in `SceneSpec`'s default and for the arm in `key()`, in that order, and
`quick` then failed in the four tests just named, which the first form of this recipe did not
mention. Nothing fails if the new source is left out of `sources()`: it is then simply never
read, so the null or closed form of the first bullet is what shows it is there.

## A source from a closed-form field: the Rayleigh wave (TASK-S12-06)

A field that has a closed form in space, and a phase in time, is best kept in two layers:

- **A kernel with no scene and no time** in `cav-core`, as `cav_core::rayleigh` is: it returns the
  *amplitude* of the field at a point (the potential, the acceleration, the gradient) for one wave,
  at the phase where the wave's reference displacement is `+cos θ`, with the frame, units and sign
  convention in the module's top. Test it against the literature's forms *and* against a sum of
  what makes it (there, the layered sheets), each with a control that breaks the property, and
  keep a test of every sign (Harms's Eq. 39 as printed is not traction-free: the test holds the
  corrected sign and the printed one's failure).
- **A `Source` in `cav-sim`** that multiplies the amplitude by `cos θ` or `sin θ` with `θ` made
  in turns from the exactly reduced time by `cav_core::trig::sin_cos_turns`, so that the same bits
  come natively and in wasm. `exp` in the kernel is the platform's (not yet portable): if a web page
  differs, that is where to look ([S12.md](../slices/S12.md) §6).

The fields of a wave are given as the coefficient of `cos θ` or `sin θ` so that the caller owns the
phase; the vertical gradient `Γ_zz` is `∂a_z/∂z` with `a = −∇V`, `V = −G∫ρ/r`, the repository's
convention. A gradiometer's read is the difference of the potential between two heights, not the
gradient at one, so `Source::difference` calls `potential_below` or `potential_above` at the two arm
points, by which side of the surface each is on.

## Things that go wrong

- Differencing two large potentials: the gradiometer's signal is the small difference of two
  nearly equal numbers, and a kernel that subtracts them loses it. `forward.precision_far` is the
  test that finds this.
- A source that allocates per call: `difference` is called millions of times a second.
- Forgetting step 7: everything works until the second edit.

## An analytic body: a closed form or an exact 1-D integral (TASK-S5-07)

**Example to read:** `Ellipsoid` (closed form), `Revolved` (a 1-D integral) in
`crates/cav-core/src/analytic.rs`, and `ShapeKind::analytic` in `crates/cav-sim/src/shape.rs`.
Method and the proofs of its bounds: `docs/research/s29-analytic-bodies.md`.

A uniform body whose potential reduces to Carlson's `R_F`, `R_D`, `R_C` or the AGM needs no voxels.

1. **The kernel**, in `cav-core/src/analytic/`: a function of the field point written once over
   [`Real`](../../crates/cav-core/src/analytic/real.rs) (`f64` for the read, a `Jet` for `g` and `T`),
   in `+ − × ÷ √` only (no `sin`, `ln`, `powf`, `hypot`: `norm2`; a logarithm or arctangent through
   `rc`), with its stopping rules on values. A function of `(ρ, z)` uses `Jet<2>` so the axis is a
   point; `axisymmetric_field` makes Cartesian `g`, `T` of it.
2. **`impl Analytic`**: `potential` (`V/G = −density·U`), `attraction` (`g = ∇U`), exact `moments`
   about the centroid, `measure` (volume, area or length), `reach` (a rigorous bound),
   `size`, `cost`, and a **`Rounding`** class: `Flat` if `U` keeps relative ε at every distance,
   else `Rounding::Grows` with its constant and power. Measure the arm difference at R = 3 … 1e5 against 50 digits
   (`rounding_classes_hold_their_laws`) and set the law so that it bounds the error where it
   matters. An axis along x or y is `Turned::new(body, axis)`. A body with an orientation (S6) is read
   near through `difference_along`, which the trait gives from `potential`.
3. **The oracles**: 50-digit references from an independent reduction in
   `scripts/analytic_fixtures.py` (fixtures, not Python at test time); `U` and `g` to 1e-14 (a 1-D
   integral 1e-13), Laplace outside and Poisson inside from `T`, the sphere or thin limit,
   moments against a closed form. **Every one has a control arm**: the same kernel at half the order,
   without its cancellation-free form, without a term, which must fail.
4. **The scene**: a `ShapeKind` variant (`shape.rs`: `name`, `KINDS`, `validate`, `analytic`,
   `is_exact`, a voxel proxy in `solid_drawn` for drawing, a surface in `body_draw.rs`, a size in
   `starters.rs`). A body with no volume is `is_thin` (read Exact only, weighs its mass over its
   length or area). The read (`ExactBody::analytic`) and the probe need nothing more.
5. `cav-sim/tests/analytic_bodies.rs`: add it to `kinds()`; it is then placed, weighed, read, read
   far, and its voxel version (if it has volume) is held to converge.
