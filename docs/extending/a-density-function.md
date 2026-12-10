# Adding a density function, or a kind of one

**Example to read:** the tests in `crates/cav-core/src/density/tests.rs` (every kind exact on its
pieces, D1's exact moments, D7's adaptive rule) and `crates/cav-sim/tests/density.rs` (a field in a
scene). The design is `docs/slices/S6.md` §2 "Density functions"; the method and its sources are
`docs/research/s6-density-and-skinning.md` §2–3.

A material's density may vary with position: `MaterialSpec::field`
(`crates/cav-sim/src/materials.rs`) adds a field to its `density`, kg/m³, at each point of the
frame of the body it is in (metres from the body's centre, x east, y north, z up when the body is
unturned). A material without one is read exactly as before: its tree has no graded leaves.

```ron
materials: [(
    label: "graded rock", density: 2600.0, colour: "#806040",
    field: Some(Sum([
        Polynomial(terms: [(powers: (0, 0, 1), coefficient: -40.0)]),
        Noise(kind: Perlin, wavelength: 0.5, amplitude: 80.0, seed: 7),
    ])),
)],
```

## How a field is read

Never point by point at read time. When a body's tree is built (`ShapeSpec::tree_within`), each
leaf gets the exact moments of the density over its cell, to third order
(`cav_core::density::grade`), and the read takes those (`cav_core::voxel::graded`). So a field costs
build time, not read time, and the GPU never sees it.

- Each kind says where it is a polynomial and of what degree (`Field::planes`, `Field::degree`).
  The integrator splits a cell at those planes and uses Gauss–Legendre with `⌈(d + 4)/2⌉` points an
  axis, exact for the moments to third order. Cut cells are clipped at the same planes, cut into
  tetrahedra and integrated by the collapsed rule.
- A field finer than the cell (more than `MAX_CELL_PIECES` parts) is estimated once, `n` against
  `n + 2`; a field with no structure (`degree() == None`) is bisected until they agree. Either way
  the cell's estimate goes into the ledger's `density` line (the bundle's manifest), never silently.
- A cell whose density cannot be shown to stay above 0 is refused, naming the body and the cell:
  the nodes and corners first (a density found below 0), then an interval bound over the cell
  (`Field::range`, bisected three times): a polynomial by interval arithmetic, noise by its range
  (improved noise 1.05 × its amplitude, `PERLIN_RANGE`), a hash, piecewise or texture by the values
  it takes in the box, sums and products by theirs. A new kind gives its `range`; without one the
  check is of the nodes and corners only, which cannot see a dip between them.
- A field with curvature (anything but a polynomial of degree ≤ 1) is graded on the finest cells
  only: a merged leaf would read its curvature as a quadrupole and an octupole and lose it near
  an arm (2.2e-2 rad measured at 0.45 m). A body of such a field needs its cells to fit the leaf
  and byte caps, and is refused in words, before it is made, where they do not.
- Determinism: integer hashes, `floor`, `+`, `−`, `×` only, and rules made without the platform's
  cosine, so a body weighs the same bits everywhere. Never call `sin`, `exp`, `powf` or the like in
  a kind's `at`; the golden digest (`noise_is_the_golden_digest`) pins the noise.

## A new kind of field

1. Add a variant to `cav_core::density::DensityField` with its numbers' units in its
   documentation, its checks in `DensityField::check` (every count capped, every spacing at least
   1e-9 m), and its arms in `Field::at`, `Field::degree`, `Field::planes`, `Field::range` (a sound
   enclosure of its values over a box: the negative-density check) and `Field::jet` (bounds on its
   value and first and second derivatives over a box: what shrinks a curved body's ledger with its
   curvature; `None` where it has none, and the ledger then falls back to the leaf's mass, 1e3 to 1e6
   times looser). If it is not a polynomial between planes, `degree` returns `None` and it is
   integrated adaptively: say so.
2. Add the matching variant to `cav_sim::materials::DensityFieldSpec`, with `x-unit`s, and to its
   `core()`.
3. Add it to `every_kind_is_exact_on_its_pieces` (its exact rule against two more points an axis),
   with a control that hides its planes and fails.
4. If it hashes, give it a golden digest with a control, as D5 does.

## What a field cannot do yet

- Live in a world's materials (refused: the world's chunks read uniform leaves), or in a part's
  material, or in a body with parts.
- Be turned as a standalone shaped `BodySpec` (a voxel body with `shape`, a field and an
  `orientation`): `read::voxel_body`, `voxel_view` and `probe` refuse it in words ("a turned body
  whose material has a density field is not audited on a standalone body yet (read it Exact with a
  linear field, put it on a rig, or leave it unturned)"). An `Exact` body with a linear field, or a
  graded bone on an articulated `Rigged` skeleton (`GradedCube::difference_along` and
  `Rigged::graded_ledger`, TASK-S6-31), may be turned.
- Ride on a curved solid read by exact cut cells (`Second`): its pieces are not polyhedra. Read it
  `Sampled`, or make it a polyhedron or a mesh (`Pieces`).
- Be read `Exact` unless it is a polynomial of degree ≤ 1 (TASK-S6-07's review: refused in words
  otherwise; TASK-S6-16's closed form is linear); read other fields as `Pieces`.
- Be read without a cost to its curvature near a tower: a graded leaf's residual (all but its
  best linear density) is left out within two half-diagonals of an arm point, and its high orders
  beyond. Both are bounded (`GradedLedger`) and the bound is added to the read's estimate; it is
  loose by 1e3 or so (it takes the residual's absolute mass from the field's second derivatives
  and adds absolute values over the leaves, which cannot see their signs): measured 2e-5 rad against
  1e-8 near a curved cube, and it scales with the curvature. A field with no `jet` falls back to the
  leaf's mass alone, which does not. A linear field has none.
