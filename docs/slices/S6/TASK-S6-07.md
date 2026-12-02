# TASK-S6-07 — density as a function of position

Notes and results for one task of S6. The slice brief is `docs/slices/S6.md`; its rows for this
task are **D1–D8 and D10** (§3), its design §2 "Density functions", its strand B §8. Research:
**[D]** `docs/research/s6-density-and-skinning.md` §1.3, §2, §3, with its scripts
(`density_bench.py`: B1, B2, B5, B6). Built beside TASK-S6-16's linear kernel
(`docs/slices/S6/TASK-S6-16.md`), which it uses near.

## 1. What the owner can newly do

- **Give a material a density that varies with position.** `MaterialSpec::field` adds to its
  density, kg/m³, at each point of the body's frame: a polynomial (degree ≤ 3), improved Perlin or
  value noise, an integer hash, piecewise values along an axis, a sampled 3-D texture, and sums and
  products of these (`DensityFieldSpec`, `crates/cav-sim/src/materials.rs`). Every voxel weighs its
  exact integral; a body weighs the same bits on every platform.
- **Read it.** Each leaf carries the exact moments of its density to third order; the read takes
  its best linear density exactly and the rest as a quadrupole and an octupole
  (`cav_core::voxel::graded`). A graded polyhedron or mesh read `Pieces` takes each cut cell's best
  linear density by TASK-S6-16's closed form near. An `Exact` body with a linear field is read by
  that closed form near and its graded moments far.
- **Grade the floor.** `floor.gradient`, kg/m⁴, positive denser downward: read as the slab of the
  same column mass, and the Probe's field inside it follows.
- **See it and know how well it was done.** Colour by `density` (the leaf's mean); the bundle's
  manifest has a `density` line for each body (the worst cell's estimated error and where, the
  cells estimated and capped), `null` for a body without a field.
- **Any other function**, from Rust, through `cav_core::density::Field`: integrated by `n` against
  `n + 2` with bisection, its estimate in the ledger.

## 2. Method (as built)

**The core (`cav_core::density`).** `DensityField` is data; `Field` is what the integrator asks of
it: its value, its degree along each axis between its planes, and those planes in a range. A box is
split at the planes and integrated by Gauss–Legendre of `⌈(d + 4)/2⌉` points an axis, exact for the
moments to third order (D1, D6). A cut cell's signed convex parts (the clipper's own, through the
new `voxel::cut::piece_parts`) are clipped at the same planes, fanned into tetrahedra and integrated
by the collapsed (Duffy) product rule, exact with `⌈(D + 3)/2⌉` points for total degree `D`. A field
of no structure is integrated `n = 5` against `n = 7` and bisected to `MAX_DENSITY_BISECTIONS`
(D7); a structured field finer than the cell (past `MAX_CELL_PIECES`) is estimated once without
bisecting. The rules' nodes are Newton's from a series cosine, not the platform's, so the masses are
the same bits everywhere; the noise is the B2 port, operation for operation (D5).

**The tree.** `VoxTree::graded` is a side table, one `Moments` a leaf in the leaves' order (the brief
said "keyed as `cut_of` is"; a parallel table is simpler and as cheap; empty for a uniform body).
`leaf_mass` and `leaf_moments` take it first when it is not empty, so nodes, merged leaves and the
far field all see the graded moments, and a body without a field takes exactly the old path.

**The read (`cav_core::voxel::graded`).** A graded leaf's best linear density (`ρ̄`, and
`g = 12 F/(V s²)` from its first moment `F` about its centre) is read at every distance as exactly
as the uniform kernel reads a cube: `ρ̄` by the cube kernel itself; the zero-mean part `g·x` within
`LINEAR_CUBE_WITHIN` = 5 sides of the nearer arm point by Holstein's closed form on a unit cube
scaled, and beyond by the cheapest of three that keeps what it leaves out within `ε` of the leaf's
monopole `M/R` (the rounding the cube kernel allows itself), each judged by `moments_bound`: its
dipole and octupole (leaving out from the fifth order), a 4³ Gauss–Legendre point set (from the
seventh) or a 5³ one (from the ninth). The rest (the residual's second and third moments) is read
as a quadrupole and an octupole beyond two half-diagonals. This differs from the brief's "a uniform
cube at the leaf's centre and its departure": the departure leaves out its fourth and fifth orders,
`(gs/ρ)(s/R)⁴`, far more than D8's 1e-12 for a merged leaf near a tower. A first version halved the
zero-mean part until its dipole and octupole sufficed; it met D8 but took 400 s for it, so the point
sets replaced it before anything was committed.

## 3. Requirements, traced to tests

The criteria are the brief's, written before measuring. "Scale" for a moment is mass × size^order.

| Row | Test (crate) | Criterion | Control | Measured |
|---|---|---|---|---|
| D1 | `polynomial_moments_are_exact` (cav-core) | graded cuboid and graded tetrahedron (cut cells), degree 0–3: tree's body moments against double-double exact ≤ 1e-15 of scale | `n − 1` rule misses ≥ 1e-6 | (§4) |
| D2a | `d2_the_graded_sphere_s_closed_form_is_its_quadrature` (cav-core) | ball `ρ₀ + kz` by quadrature vs point mass + `p_z = 4πka⁵/15`, U, g, G_zz at 1.5–10 radii ≤ 1e-14 | dipole left out ≥ 1e-6 | (§4) |
| D2b | case `density.graded_sphere` (cav-core) | Pieces geodesic ball, pitch a/16, `ka = 0.1ρ₀`, towers 2–10 radii: error vs closed form ≤ 1.1 × uniform's | grading's moments dropped ≥ 100 × bound | (§4) |
| D3 | `validation_a_graded_slab_is_its_column` (cav-sim) | floor gradient = slab of same column mass ≤ 1e-15, gradiometer 0; voxel slab 10→400 m converges, order ≥ 1 | σ at the top's density misses | (§4) |
| D4 | `durso_trotta_2017_table_1` (oracle) | g_z at Table 1's 16 points off the top face ≤ 1e-9 relative; 12 on it recorded | cubic term dropped ≥ 1e-6 | (§4) |
| D5 | `noise_is_the_golden_digest` (cav-core) | SHA-256 of B2's 4,096 values = `716059dd…303319e` | fade term by term changes it | (§4) |
| D6 | `lattice_noise_is_integrated_exactly` (cav-core) | improved and value noise, split: n = 5 vs n = 7 ≤ 1e-16 of scale | unsplit n = 4 misses ≥ 1e-3 | (§4) |
| D7 | `quadrature_bounds_hold` (cav-core) | sinusoid observed/DLMF ∈ [0.5, 1]; ledger ≥ worst true; capped counted | bound with n + 1 leaves the range | (§4) |
| D8 | `graded_trees_merge_losslessly` (cav-core) | merged vs unmerged, one shot at three towers, ≤ 1e-12 | merged leaves uniform at their mass ≥ 1e-6 | (§4) |
| D10 | `negative_cells_are_refused` (cav-sim), `bundles_carry_the_density_line` (cav-sim) | below 0 refused naming body and cell; manifest `density` per body | a gentler field reads; an estimated field reports its cell | (§4) |
| exit | `a_material_without_a_field_reads_as_before` (cav-sim) | no field: no graded leaves, file unchanged | a zero field grades every leaf | (§4) |

Also: `every_kind_is_exact_on_its_pieces`, `negative_density_is_refused_naming_the_cell` (cav-core),
`a_linear_leaf_reads_as_its_closed_form_at_every_distance` (graded.rs),
`slow_an_exact_body_with_a_linear_field_reads_as_its_pieces` (cav-sim).

## 4. Results

Measured on this PC (`cav-core` optimised in every profile), 2 Dec 2026. Every row's control fails
as it must.

| Row | Measured | Verdict |
|---|---|---|
| D1 | cuboid worst 4.5e-16, tetrahedron (cut cells) worst 5.3e-16 of scale, degrees 0–3; the `n − 1` rule misses by ≥ 1e-6 | met |
| D2a | U and g ≤ 2.2e-16; G_zz ≤ 7.1e-16 of `|g|/r` (and of itself) at 1.5–10 radii | met (§5: G_zz's scale) |
| D2b | graded 1.32e-7 rad against uniform 1.29e-7 rad: ratio 1.023 ≤ 1.1; control 1.63e-3 rad (12,600× the bound) | met (a polyhedron, §5) |
| D3a | the floor's gradient equals the slab of its column mass to 1e-15 at each interferometer; gradiometer 0; the top's density misses by 11 % | met |
| D3b | relative error 0.584, 0.287, 0.149, 0.0755, 0.0378, 0.0189 at 10, 25, 50, 100, 200, 400 m; order 0.999 (200–400 m), 0.993 (50–400 m), 0.94 fitted over all six (the case); against the top's column it stalls at 0.04–0.10 | order 1 within 0.1: met as a case; "≥ 1" literally: missed by 0.001, as an edge term `h/L` approaches order 1 from below (§5) |
| D4 | 16 points off the top face: worst 4.3e-11 (40 m cells); 12 on it recorded, 7.2e-4 to 2.9e-3; cubic term dropped misses | met (§4.1) |
| D5 | SHA-256 = `716059dd…303319e` natively (Windows); the term-by-term fade changes it | met natively; the wasm half and the generator lint not done (§6) |
| D6 | improved noise 3.6e-17, value noise 5.6e-17 of scale (n = 5 against 7, split); unsplit n = 4 misses by ≥ 1e-3 | met |
| D7 | observed/bound 0.42, 0.47, 0.51, 0.55 (h/λ = 1, n = 1–4), 0.63–0.67 (1/2), 0.97–0.98 (1/4), 0.91–0.92 (1/8); `n + 1` leaves the range; the adaptive rule's ledger 1.0e-14 ≥ the worst true 4.7e-16; a step's cells reach the cap and are counted | the bound holds everywhere; the lower edge 0.5 is **missed** at h/λ = 1, n = 1 and 2 (§5) |
| D8 | merged against unmerged 3.7e-16 (sphere and cuboid, 16 cells across, three towers); control 3.1e-4 and 5.7e-4 | met |
| D10 | a cell below 0 refused naming the body and the cell; the manifest's `density` per body, `null` without a field; an estimated field reports its cell | met |
| exit | a material without a field: no graded leaves, the same tree and bits, no `field` in its file; a zero field grades every leaf and reads the same to 1e-12 | met |

**The zero-mean part's hand-over** (`the_linear_part_s_hand_over`: a unit cube, a 10 % gradient,
over the leaf's monopole difference). The closed form: 3.1e-15, 6.6e-14, 1.9e-13, 7.6e-13, 6.5e-13,
6.5e-12, 1.8e-10 at 2, 3, 4, 5, 6, 10, 20 sides (it grows as Holstein's class says). The 5³ point
set: 1.0e-9, 6.3e-12, 9.0e-14, 7.8e-15, 3.4e-15, 6.8e-17 at the same. The criterion first written
(closed ≤ 1e-13 within, points ≤ 1e-15 beyond) is met by no hand-over; it is held instead to
`DIFFERENCE_EPSILON` (1e-12, the uniform kernel's own allowance for its closed form) within and
beyond, at 5 sides. (First written as 1e-14 beyond, from the one direction above, 7.8e-15 and so
1.3× inside it: no margin. The second review (M-c) and the first one's fix (M2) measured six
directions and two gaps: the 5³ set at 5 sides is **7.0e-13**, 1.3e-13 at 6 sides, 1.3e-15 at 10;
the closed form 6.2e-13 at 4.9 sides and 9.3e-13 at 5. The two curves cross at about 7e-13, so no
hand-over does better than that, and the gate beyond is the same 1e-12 as within, `POINTS_LIMIT`
in `graded.rs`: 1.4× over the worst measured, not 1.3× over a number measured once.)

**An improvement on the way.** The Gauss–Legendre rules are now symmetric to the bit and their
weights sum to 2. A constant density's mass came out about 3 ulps off a cell (D1 6e-16 at degree 0,
D6 1.4e-16 against its 1e-16, both first runs) and now does not (D1 2e-19 at degree 0, D6 3.6e-17).
The moments are summed with Neumaier's compensation.

### 4.1 D4

`durso_trotta_2017_table_1` (oracle). The fixture is Table 1's analytical column, transcribed from
the page image and checked twice against a 400 dpi render, with its header quoting the prism, the
law, the sign and G. The first check: Zhang & Jiang's Eq. 54, converted, is Eq. 162 term by term.
The prism is cut into cells 40 m on a side, 250 × 250 × 200 of them, each layer's moments exact
from one `box_moments` call. Each cell's `g_z` is summed to third order with compensation.

- The 16 points off the top face: worst **4.3e-11** relative against ≤ 1e-9. **Met.**
- The same run at 50 m gave 1.05e-10, and at 25 m 6.6e-12. The error falls as `s⁴`, the fourth
  order a cube leaves out, so the pitch sets the error until the oracle's own 15 digits. 40 m is
  the pitch where the left-out orders are below 1e-10 of `g_z`, as the row asks. The run takes
  40 s on 4 threads (138 s on one passed the oracle tier's limit of 120 s a test).
- The 12 points on the top face or its edge are recorded, not gated: 7.2e-4 to 2.9e-3. Cells
  touching the point are read through their moments, which do not converge there.
- Control: the cubic term dropped misses by ≥ 1e-6.

### 4.2 The validation report

Regenerated against `s5-the-world-octree` after merging main: 161 of 161 pass, held to that tag's
149. The two new cases are `density.graded_sphere` (1.023 against 1.1) and
`density.graded_slab_is_its_column` (0.0189 against 2.5e-2, order 0.94 against 1 ± 0.1). The other
new rows are main's (`trig.sin_cos_turns`, `world.series_order_within_its_ledger`). One value
moved: `world.departures_on_a_plane`, from 1.078e-13 to 1.064e-13 within its 1e-9. That case reads
a world whose materials carry no field, so it takes none of this task's code. The change came with
main (S25's budgeted series order) since the report was last written.

Regenerated again after merging TASK-S6-09 from main: 164 of 164 pass, held to the same 149.
Against main's report the only change is the two density cases, added; no other value moved.

## 5. Where this differs from the brief

- **The graded leaf's read** (§2): the best linear density read exactly instead of a cube and its
  departure, which could not meet D8.
- **The side table** is parallel to the leaves, not keyed as `cut_of` is.
- **D1's cut-cell half** is not the brief's "a sphere at pitch a/8 against 40-digit face integrals":
  it is a graded tetrahedron (its cut cells), against double-double exact moments of the tetrahedron
  per monomial (`tetra_raw`, about 32 digits), which tests the same collapsed rule on the same kind
  of piece without a face-integral generator for a curved solid (a sphere's cut cells cannot be
  graded yet). Recorded in the review (M5).
- **D2b** had been put in the slow tier (`validation_slow_…`) with no reason written. Measured:
  2.5 s (`cav-core` is optimised in every profile), so the review (M4) put it back in the quick
  tier the brief names, as `validation_a_graded_sphere_is_a_point_and_a_dipole`. D3b stays slow
  (34 s, below).
- **D2b** reads a geodesic polyhedron (42 vertices), not a sphere: `Pieces` takes polyhedra only,
  and a curved solid's cut cells cannot be graded yet. Its reference is the linear closed form of
  the same polyhedron (TASK-S6-16), not the sphere's point and dipole, which D2a checks.
- **D2a's G_zz** is measured against `|g|/r`, the tensor's scale, because G_zz itself passes near
  zero in one of the directions. Both are printed, and both are within 1e-14 once the reference is
  summed in double-double, as [D] B5 summed with `fsum`.
- **D3b** is a convergence case, `density.graded_slab_is_its_column`: order 1 ± 0.1, with the
  error at 400 m within 2.5e-2. That number was set after measuring 1.9e-2, because the brief gave
  none. The case is in the slow tier (34 s: a 400 m slab of 40,000 leaves), so the brief's
  `validation_a_graded_slab_is_its_column` is named `validation_slow_…`. Its control is the top's
  density, to which the slab does not converge.
- **D7**: [D] says the ratio stays "between 0.6 and 0.985", but its own output (B6) has 0.43 at
  h/λ = 1, n = 1. The brief's lower edge came from that sentence and is missed there. The test
  pins the two values so that a change is seen.
- **D8** is at 16 cells across, not S3's 32, at the same positions: 32 took 10 s in `quick`.
- **The floor's gradient** is read for a slab. A half-space with one reads as before: its
  gradiometer reads nothing either way, and its interferometers read infinity. A negative gradient
  on a half-space is refused.
- **An `Exact` body** takes a field of degree ≤ 1, per the instruction that mesh bodies use
  TASK-S6-16's closed form near and moments far. Any other field is refused for `Exact`, in words.
- **The negative check** refuses a density below 0 at any quadrature node or box corner, not only
  a cell whose mass is below 0, because `moments_bound` assumes matter that is never negative.

## 6. Open

- **D5's wasm half and the generator lint.** No wasm test was run here. S25's `Expression`
  (TASK-S24-05) does not exist yet, so there is no `Expression` kind and no lint to refuse
  `f64::sin`. The `Field` trait is where an expression plugs in.
- **The residual near a tower** is bounded since the review (§7, I1) but the bound is loose: it
  takes the residual's absolute mass as at most `2m + (Σ|g|) s V/4`, so near a curved body it is
  1e-2 rad where the measured error is 1e-8. Tightening it with the field's own range is in
  `plan/IDEAS.md`.
- **Refused in words:** curved solids' cut cells, parts, a part's material, a world's material, a
  turned graded voxel body, an `Exact` body with a field of degree above 1 (each tested, §7 I3).
- **A turned graded voxel body** (TASK-S6-09 merged meanwhile) is refused in words: its graded
  leaves have no read along a turned line yet (`GradedCube::difference_along`, and the graded
  pieces' linear form along the line). A turned `Exact` body with a linear field is read: its
  closed form takes the two points in the body's frame, and its moments are turned as any.
- **Speed.** A graded leaf costs a cube and, nearer than about 140 sides, a 64- or 125-point set:
  some 5 to 40 times a uniform leaf. The build costs 27 to 64 nodes a cell for a polynomial, and up
  to 125 nodes times the lattice cells in a cell for noise. The time per million cells (the
  brief's §5) is not measured yet: TASK-S6-19.
- **The bundle** carries the `density` line without a version bump, since it is an added key. S6's
  planned version 4 (with `source_orientation.npy`) can take it.

## 7. The review's fixes (this PR)

The fresh review of this task (I1 to I4, M1 to M10 and the nits) is answered in
`docs/slices/S6/TASK-S6-07-fix-report.md`: what was measured, what was chosen and why, what
moved. In short:

- **I1.** A field with curvature is graded on the finest cells (`VoxTree::unmerged`, called by
  `ShapeSpec`), a linear one keeps its merged leaves. What a leaf's read leaves out of the
  residual is bounded (`GradedCube::residual_bound`, summed by `GradedLedger`) and added to the
  audited estimate, as `ExactBound` is. Measured: merged against unmerged, the reviewer's cube,
  2.2e-2 rad (quadratic) and 1.2e-2 (noise) at (0.45, 0, 1.2) m, 9.0e-6 and 3.6e-5 at (1.5, 0.5,
  2), 3.6e-7 and 1.2e-6 at (4, 1, 3); the unmerged tree against twice as fine 1.1e-8 and 2.6e-9,
  3e-11 and 5e-11, 1e-12 and 1e-12. The bound holds at each.
- **I2, I3, I4.** The tests, each with its control (fix report §3).
- **M1 to M10 and the nits.** The fix report, §4.
