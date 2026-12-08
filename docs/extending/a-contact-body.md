# Adding to the rigid solver: an analytic shape, a force, a rule of contact

**Example to read:** `crates/cav-sim/src/dynamics/` (`body.rs`, `analytic.rs`, `solver.rs`,
`world.rs`) and its tests, `crates/cav-sim/tests/rigid_dynamics.rs`. How a scene turns on contact
is [a body that collides](a-body-or-a-motion.md#a-body-that-collides-contact); this recipe is what
happens once a `World` has the bodies. Read `docs/slices/S7.md` §2 first.

## How a frame goes

`World::step_frame` runs whole substeps of `Params::substep()` seconds while anything is in contact
and one closed-form leap while nothing is. A body is in **Flight** (a closed form from a segment
start: bit-equal to S29's `live::flight`; no state to integrate, so a long fall has no drift) or in
**Contact** (stepped by the soft step). Per cut of the step:

1. the time of impact of every flight body against everything (`first_impact`, conservative
   advancement over the pair's gap, to 1e-13 m); the substep is cut there;
2. the stop of a sliding contact (`first_stop`) cuts it too, so the stick is at its instant;
3. `advance`: contact bodies take one soft substep (`soft_substep`: gravity, warm start, one
   biased sweep, positions, relax sweeps to convergence, restitution), flight bodies move in closed
   form;
4. at an impact cut, `impact_pass` solves the touching pairs at that instant (friction on the
   Coulomb cone, normal to no approach, then Poisson's restitution `e` times the compression
   impulse) and each body goes into Contact or leaves in a new Flight segment (speed above
   `2|g|h`, the threshold).

## A new analytic shape

1. A variant of `Shape` in `body.rs` (`bound()`, the mass and inertia in the constructors).
2. `collide(a, b, range)` in `analytic.rs` for each partner: a `Manifold` with the normal from `a`
   to `b`, the gap (negative when overlapping) and up to four `ContactPoint`s, each with a **stable
   `id`** (the warm start is keyed by `(a, b, id)`; an id that jumps between frames throws the cache
   away and the pile jitters). The test is `analytic.rs`'s own: every pair, touching, apart, deep.
3. A closest-feature gap that is exact (the time of impact trusts it) and monotone in distance.
4. Spec side: `BodySpec::is_analytic_solid` and its refusal in words.

## A new rule in the rows

Rows are in `solver.rs` (`make_rows`, `prepare`, `solve_friction`, `solve_normal`,
`solve_restitution`). What to keep true:

- **Impulses are applied to both bodies at the contact midpoint** (`ra`, `rb` from one point), so
  Σp and ΣL are exact to rounding (`momentum_and_energy_budgets`).
- **Nothing iterates a hash map**: the cache is a `BTreeMap`, the pair list is sorted, and no
  `mul_add` or platform trig is used, so the same bits come out in the page.
- **Every approximation says how big it is**: the margin `2⁻¹⁰ m`, the relax cap of 32 sweeps, the
  push-out cap of 3 m/s are in `Params`; a test measures each.
- **A warm start is from a whole substep only**: a cut of 1e-8 s that pushed a body out makes an
  "impulse per second" of 1e8 that the next whole substep would apply.
- A new row type gets a control arm: the test that fails when the row is wrong (see
  `PositionBias::Baumgarte`, the control of the energy budget).

## Tests that then hold it

`cargo test -p cav-sim --test rigid_dynamics`: free fall (F1), the bounce times (F2), two spheres
(F3), the cradle (F4), the budgets and the pile (Q1), the sliding stop (Q2), the incline (Q3).
Each opens with its pass criterion, written before measuring. Never move one to pass; explain it.
