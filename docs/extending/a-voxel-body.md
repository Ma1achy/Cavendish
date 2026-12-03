# Adding a body made of voxels

**Example to read:** `platonic_row()` in `crates/cav-sim/src/dev.rs`, and the dev scene file
`scenes/dev/platonic-row.ron`; read exactly, `exact_solids()` and `scenes/dev/exact-solids.ron`.

A body made of voxels is a `BodySpec` with a `shape`: a solid of uniform density, centred on the
body's position, voxelised at `pitch` metres with `supersample³` sample points a voxel, its mass
the body's `mass` to rounding however it voxelises. The read takes it leaf by leaf, each leaf a
uniform cube (`cav_core::voxel::kernel`), exact to rounding: no point approximation and no level
of detail. Its motion is any `Motion`; the body does not turn.

## In a scene file

```ron
(
    label: "plate",
    mass: 2400.0,
    radius: 0.0,
    shape: Some((
        kind: Cuboid(size: (2.0, 2.0, 0.25)),
        pitch: 0.125,
        supersample: 2,
    )),
    motion: Static(position: (0.4, 0.0, -1.0)),
    appears: None,
    vanishes: None,
)
```

`radius` must be 0 for a body with a shape. From the console: `set bodies[0].shape.pitch 0.05`;
`add bodies {...}` with the JSON form; `colour height`, `overlay leaves` to look at it.

## Choosing the pitch

- **At most 1024 voxels across** the shape's widest side (one tree, 30-bit keys): a finer pitch
  is refused, naming `bodies[n].shape.pitch`.
- **What the read costs** is leaves × flight nodes: a body of 10,000 leaves at one AION-10 tower
  is a few tens of milliseconds a shot; the read refuses a body whose leaves × nodes would pass
  `MAX_KERNEL_WORK` (2×10⁹ cube evaluations). A body that never moves (`Static`, with no
  `appears` or `vanishes`) is read once a tower.
- **What the pitch buys:** a voxel sphere of radius r at r/16 reads as the analytic sphere to
  2×10⁻⁷ at 1.6 m (`voxel.sphere_reads_as_the_sphere`). A box on a grid that fits its faces is
  exact: choose the pitch so that each side is a whole number of voxels.
- **Supersampling** weighs the voxels the surface cuts: 4 (the default) is 64 points a voxel.

## Read exactly, with no voxels: `representation`

A shape's `representation` says how the forward model reads it. `Sampled`, the default, is the
voxels above, and a shape that keeps it does not write the field (files made before it keep their
bytes). `Exact` reads the solid itself, with no voxels (`cav_sim::exact`):

```ron
shape: Some((
    kind: Platonic(solid: Icosahedron, edge: 0.6),
    pitch: 0.05,
    supersample: 4,
    material: None,
    parts: [],
    representation: Exact,
)),
```

- **What it takes:** a polyhedron (`Cuboid`, `Platonic`, `Polyhedron`) or a closed mesh (`Mesh`,
  `Triangles`) of at most `MAX_EXACT_FACES` (10,000) triangles, of one material and with no parts.
  A curved solid, a body with parts or a bigger mesh is refused in words, naming
  `bodies[n].shape.representation` (a mesh file's triangles are counted when it is read).
- **How it is read:** near, by the polyhedral closed form (`cav_core::polyhedral`); far, by its
  exact moments to the octupole, with a rigorous bound on the rest added to the read's estimate. The
  switch is `exact::CLOSED_WITHIN` (in the solid's sizes and the arms' widest separation).
- **What it costs:** about 50 ns a triangle a point. `exact-solids` (the five Platonic solids) reads in 0.01 s
  where `platonic-row`, the same solids as voxels, takes 1.8 s.
- **What it weighs:** its `mass` with no material; with one, the material's density times the
  solid's exact volume.
- In `draw voxels` (the default) it is drawn as its cells at `pitch`; `draw mesh` draws its own
  faces (`cav_sim::body_draw`).
- From the console: `set bodies[0].shape.representation Exact`. In the inspector: the Shape card's
  Read row.

### Exact skins: what a boundary cell carries (S5)

Between `Sampled` and `Exact`, the body stays voxels but each cell its surface cuts is clipped
exactly (`cav_core::voxel::cut`) and read by what it carries:

| `representation` | A cut cell is read as | Order at 1.5 m (C2, `docs/slices/S5.md` §7.6: an aligned and a turned cube, an icosahedron; `Sampled` 0.95) |
|---|---|---|
| `Fill` | a cube at the cell's centre weighing its exact piece | 1.99 |
| `Centroid` | that cube moved to the piece's centroid | 2.96 to 3.71 |
| `Second` | a point at the centroid with the piece's quadrupole (the cube within `PRISM_WITHIN` cells) | 3.81 to 4.92 |
| `Pieces` | within `PIECE_WITHIN` (3) cells of an arm the clipped piece by the polyhedral kernel; beyond, `Second` and the piece's octupole | exact near; beyond, within its ledger |

- `Pieces` takes polyhedra and meshes only (a curved solid's pieces are not polyhedra: refused in
  words). Its read has a **ledger**, `TreeBody::ledger()`, which returns `Option<PiecesLedger>`
  (`None` for a body read as `Second`): a `Source` whose reading through the flight bounds what the
  far cells' moments leave out, per interferometer. Rounding is not in it. It is sound and loose
  (`docs/slices/S5.md` §7.20, §7.22): at the worst arm point the body's error is about 1/160 of it,
  in the upper interferometer's phase 1/160 to 1/180, in the lower one's (whose arms start level
  with the solid) 1/1,800 on the icosahedron and 1/28,600 on the torus mesh.
- Every cell exact (`TreeBody::with_pieces_within(.., f64::INFINITY, ..)`) is the body to about
  1e-15 (C3a); it costs a polyhedral read per cut cell per arm point, which is what the reach saves.
- A new shape gets cut cells by giving its clipper ([a shape](a-shape.md), step 1).

## As a dev scene

Follow [a-dev-scene.md](a-dev-scene.md): a builder in `crates/cav-sim/src/dev.rs` using
`BodySpec::shaped(label, mass, ShapeSpec::new(kind, pitch, supersample), motion)` (then set
`representation` or `material` on it), added to the list of the slice you are in (`S5_SCENES` as
of S5; `S3_SCENES` holds S3's), a `LIBRARY` line, and the file written from the builder. Keep the leaves to a few
thousand: `quick` parses every library scene, and the application reads the one it loads.

## What the body weighs when it is a rigid body (S7)

A body's mass, centre and inertia for the dynamics are `MassProperties::of_tree(&tree)`
(`cav-core/src/voxel/lattice.rs`). For a tree of sampled counts they come from `LatticeMoments`:
exact integer sums per material (the count of samples and the first, second and third moments, each
leaf a uniform cube, in half cells from the grid's corner), so they do not depend on the order of
the leaves or on the number of threads, and the pieces of a body add up to the whole as integers.
The mass is `N × unit` with one rounding. A tree with cut cells (`Fill`, `Centroid`, `Second`,
`Pieces`) or cells two materials share has `f64` piece masses that no integer sum holds: its
properties are `VoxTree::body()`'s, and `MassProperties::source` says `Moments`. The principal
frame is a fixed-order Jacobi (`Principal::of`). To make the tree of a part of a body (a piece cut
away), use `VoxTree::build_with_unit` with the parent's `unit`, not `build` with the piece's mass.
The body weighed is the body the read reads (every leaf a uniform cube of `count × 8^level × unit`),
not a solid of the cells that are more than half full.

## Tests that then hold it

- `cav-sim`, `tests/voxel_bodies.rs`: `a_voxel_body_round_trips_and_edits_by_path` shows the
  pattern for a scene with a shape; `validation_slow_a_voxel_sphere_reads_as_the_sphere` and
  `validation_the_plate_is_the_prism` hold a body's reading to a closed form.
- `dev::tests::the_s1_scene_files_are_their_builders` holds the file to the builder.
- `tests/exact_bodies.rs`: an `Exact` body against its voxels, the cube kernel, superposition and its caps.
- `tests/voxel_view.rs`: what a view draws of it (cubes, the legend's range, overlays).
- `cav-core`, `voxel/lattice_tests.rs` (M1) and `cav-sim`, `tests/rigid_mass.rs` (M2, M3): the integer sums
  against an enumeration of every cell, in any order and on any number of threads; the mass
  properties against the closed forms and against `body()`.

## Things that go wrong

- A mesh file that is not closed: the body is not read, and the warning names the first open
  edge. Every edge must be in exactly two triangles, once each way.
- A body near a tower at a coarse pitch: the voxels are the body, so a coarse sphere is a
  lumpy sphere. Halve the pitch and see that the reading settles.
- A shape that moves fast near a tower: the read halves its panels until it settles, and each
  halving costs every leaf again.
