# The world read, end to end: accuracy and cost of the layered read

For the polyhedral-gravity paper (`docs/papers/polyhedral-gravity/`, draft 6), at the owner's 8 Dec 2026
decision to extend it. The paper's future work (§7.1) says the layered read (clipped pieces within a few
cells of an arm, cut-cell moments beyond, node moments far away) "is therefore a projection, to be measured
once the walk is complete". This note measures what exists. Scripts, data and the criteria (written and
committed before any measurement, with two dated amendments before any data run) are in
[`paper-worldread/`](paper-worldread/); the harness is `oracle/tests/worldread.rs`; the proposed paper text
is [`sections/worldread.tex`](../papers/polyhedral-gravity/sections/worldread.tex) with its figures, tables
and [`worldread.bib`](../papers/polyhedral-gravity/sections/worldread.bib). Nothing was submitted, uploaded
or sent to anyone; `paper.tex`, `refs.bib`, `plan/tasks.yaml` and the README's table are untouched.
Every number is tagged **[measured]** (a run of the harness, in `paper-worldread/data/`) or **[derived]**
(by formula or from the source); a number with neither is a quotation, with its source. Every table is in
[`data/tables.md`](paper-worldread/data/tables.md), written by `analyse.py` from the JSON lines.

**Short answer.**
- **Where there are pieces, the layered read holds its tolerance, and holds the budget table.** On the
  paper's five bodies at h = 1/64 m and 1.5 m, exact pieces within 3 cells and second + third moments
  beyond read at 2.5×10⁻¹⁰–3.1×10⁻¹⁰ rad [measured], against 2.0×10⁻⁸ for `Second` in the budget table
  (a factor 64 below it, on every body). With the whole body at its exact moments the layered read
  `L(τ)` (root octupole where its bound allows, else the least reach whose ledger allows, else every cell
  exact) was never above τ + 2×10⁻¹² rad in 1,776 to 1,832 reads for each of τ = 10⁻⁴, 10⁻⁶, 10⁻⁸, 10⁻¹⁰
  [measured].
- **Third moments buy 10–80 times at 1.5 m and 1.4–15 times at 10 m on four of the five bodies.** With the
  reach held at 3 cells the octupole lowers the error by those factors (the aligned cube has none: its third
  moment is zero) [measured]. For the whole body read as one point they bring the clearance for 10⁻⁸ rad to
  0.4–0.67 of the quadrupole's on all eight asymmetric shapes: half or less on seven (bunny 50 → 25 m, Spot
  50 → 20 m, teapot 25 → 12 m), Suzanne 30 → 20 m [measured].
  They cost about 1.8 times the time of the pieces read without them (median over 204 timings, range
  0.7–4.4) [measured]; the root read's octupole costs nothing visible (4–16 µs either way).
- **The ledger is sound and loose.** Of 22,738 reads with a finite non-zero omitted-order bound (18,128 on the
  five bodies, 4,610 on the ten shapes), ten have the error above it, all on the shapes' bracket at 30 m, where
  the error is the closed form's own rounding (2.08×10⁻¹² rad, 8×10⁻¹⁴ above the allowance) [measured]. The
  bound is a median 1,537 times the error (1,619 on the five bodies, 1,192 on the shapes), so the written
  criterion (at most 1,000 times) **fails**: 42 % of reads are within it (40 % and 46 %) [measured]. Soundness is the property the walk
  needs; the looseness costs reads (below).
- **The cost is the problem, not the accuracy.** One tower's read takes 4–16 µs from the root's moments,
  12–85 ms from `Second` and 30–115 ms from pieces at 10 m, but the layered read at 10⁻⁸ rad at 0.3 m from
  the surface reads every cell exactly: 2.2–16 s [measured]. The whole mesh by the closed form takes
  6.7 µs per triangle (median, range 4.3–13): 66 µs for a cube, 9.7 ms for a 1,280-triangle sphere, 380–490 ms
  for the 48,000–70,000-triangle scans [measured]. `L(τ)` and the pieces reads cost more than the whole mesh on
  every body here that has pieces (`L(10⁻⁸)` is 1.5–2.4 times the mesh at 10 m on the teapot, Spot and bracket);
  `Second` costs about 2 µs per cut cell (1.5–4.4) [measured] and so beats the whole mesh where
  triangles exceed about 0.3 times the cut cells [derived]: by 1.7–2.9 times on the teapot, Spot and bracket
  (error 2×10⁻¹³–8×10⁻¹³ at 10 m) and 13–32 times on the scans, not on the sphere, torus, Suzanne or cubes
  [measured]. The crossover lies between 4,096 and 5,280 triangles at about 10,000 cut cells; no body lies
  between 6,646 and 47,974.
- **The engine declines the pieces of the four dense scans.** The bunny, dragon, Armadillo and Buddha
  (48,000–70,000 triangles) at 32 and 64 cells across would pass `MAX_PIECE_TRIANGLES` = 4,000,000, so
  `Pieces` does not exist for them at those pitches: only `Second`, `Centroid` and root reads [measured]. For
  them the layered read stops at `Second`'s accuracy (3×10⁻⁷–2×10⁻⁶ rad at 3 cm from the surface, 8×10⁻¹⁰–4×10⁻⁹
  at 1 m).
- **What does not exist.** There is no walk over a body's own tree: the engine's `Summary` walk is the world
  octree's. The layered read here is a ladder of reaches and one root, chosen per tower by the ledger.
  A per-node, per-arm acceptance (the §7.1 sketch) is not built, and the 1,000-fold slack of the ledger is
  the reason to expect it needs a tighter bound first.

## 1. What is measured, and how

**Reference and read.** Every phase is the gradiometer (lower − upper) of AION-10's flight read,
`cav_core::forward::Reader` with Gauss order 6 on panels of at most 0.4 s, the benchmark's rule, so the
read's own quadrature error cancels in the difference. The reference is the same flight over the closed form
(`Faceted`, Werner & Scheeres) of the same mesh: every error below is therefore the representation's, not
the mesh's (the real-read note puts the facet error of a decimated mesh at 0.19–0.43 rad) [measured]. The error of a case is the RMS
over lattice placements (four for the paper's five bodies, two for the shapes) of the worst of three
directions (two for the shapes), the paper's measure (`oracle/tests/benchmark.rs::rms_worst`).

**Bodies and towers.**
- The paper's five bodies (aligned cube, rotated cube, icosahedron, plate, sphere; the fixtures
  `paper/polyhedral/<name>/`) at h = 1/16, 1/32 and 1/64 m, the benchmark's three directions and four
  placements, density 2,700 kg m⁻³.
- Ten shapes (the shapes study's meshes, repaired; downloaded in the session, never committed;
  `export_meshes.py`): a 5,120-triangle sphere, torus, teapot, Suzanne, bunny, Spot, bracket, dragon,
  Armadillo, Buddha, at 32 and 64 cells across the largest extent, two directions, two placements.
- Towers: the benchmark's 1.5 m (the five bodies only); the **near** family, whose arms pass 0.03, 0.1, 0.3
  and 1 m from the body's surface (by its support function along the tower's direction); the **far** family,
  5, 10 and 30 m from the origin. The root read has its own finer grid of 17 clearances from 1 to 100 m.

**The variants** (`oracle/tests/worldread.rs`): `Centroid`; `Second` (cut-cell second moments); `Pieces`
(exact clipped pieces within `reach` cells of an arm point, else `Second` plus the octupole, and each with and
without the octupole, at reaches 0, 3, 6, 12, 24 and every cell); the root read (the body as a point at its
exact mass, centre, second and third moments from `Faceted::moments`, to order 0, 2 or 3, with an omitted-order
bound from `moments_bound` with A_l = M·r^l, r the farthest vertex from the centre of mass); the layered read
`L(τ)`; the whole mesh; `ExactBody` (closed form near, moments far; `cav-sim/src/exact.rs`).

**The layered read** `L(τ)` for a tower: the root octupole if its omitted-order bound is at most τ; else the
least reach of {0, 3, 6, 12, 24} cells whose `PiecesLedger` bound is at most τ; else every cell exact. The
bounds are evaluated through the reader along the flight, the same quantity the walk would test.

**Rounding allowance.** The closed form's own rounding, 2×10⁻¹² rad (FLOOR in `analyse.py`; the budget
table's 1.4×10⁻¹²), is added to every "error ≤ bound" test, so that a read at rounding is not called
wrong.

## 2. Results, each against its criterion

The criteria are `paper-worldread/CRITERIA.md`, as committed before the data.

| | criterion | result |
|---|---|---|
| W1 | `Pieces` (3 cells + octupole) ≤ 2.0×10⁻⁸ on each of the five bodies at 1.5 m, 1/64 m; control: `Centroid` above it | **passes**: 2.5×10⁻¹⁰, 2.5, 2.8, 3.1, 2.5×10⁻¹⁰; control passes: 4.9×10⁻⁶, 1.1×10⁻⁶, 1.9×10⁻⁷, 5.1×10⁻⁶, 3.5×10⁻⁸ [measured] |
| W2 | octupole lowers the error on ≥ 4 of 5 bodies, never raises it above 2× | **passes**: 4 of 5 at 1.5 m and at 10 m, largest ratio with/without 1.00. Its written control (a wrong cell's octupole added) **was not built**: the octupole-off read is the comparison, and the harness's own control (reach 0, no octupole, is not at rounding) guards the read |
| W3 | octupole's reach ≤ without; does not grow with pitch | **passes at 1.5 m** (text below): the reach to 10⁻⁸ rad falls from every cell (1/16 m) to 0 (1/32, 1/64 m). At 0.03 m it is not monotone on the aligned cube (24 cells at 1/16 m, every cell at 1/32 m, 24 at 1/64 m): the rotation of the lattice placement of a face-aligned body, not a trend; recorded, not tuned [measured] |
| W4 | error ≤ ledger everywhere; ledger ≤ 1,000 × error above 1×10⁻¹² | **half passes**: sound on 22,738 reads except ten at the rounding floor (above); **looseness fails**: median 1,537×, 42 % within 1,000 (five bodies 1,619×, 40 %; shapes 1,192×, 46 %) [measured] |
| W5 | root distance(octupole) ≤ (quadrupole) ≤ (monopole), strictly less for τ = 10⁻⁸ on the asymmetric shapes; bound ≥ error beyond 2r; control fails | **passes**: strict on all eight asymmetric shapes; bound held on 2,265 reads; the bound started two orders late was below the error on 295 reads [measured] |
| W6 | `L(τ)` ≤ τ at τ = 10⁻⁶, 10⁻⁸, ≤ ledger | **passes where it exists**: 0 of 1,800 and 0 of 1,776 reads above τ; the four dense scans have no pieces, so `L(10⁻⁸)` is defined on 336 of the shapes' 392 reads. The "≤ ledger" half was tested too: of 7,184 `L(τ)` reads, 4 exceed their ledger by the same bracket rounding as above, and 208 every-cell reads (ledger 0) err by rounding, up to 3.7×10⁻¹¹ rad, which is above the 2×10⁻¹² allowance but below τ for every τ used [measured] |
| W6 cost | recorded; whole mesh cheaper for 4,000-triangle bodies, dearer for a scan | **confirmed for the first, not for the second as a layered read**: below |
| W7 | `cav run` agrees with the harness within 2× and `Pieces` < `Second` | **passes**: ratios 0.95–1.11 on icosahedron, Spot, bracket; `Pieces` 6–17× below `Second` [measured] |

### 2.1 The paper's five bodies (W1, W2, W3)

Budget geometry, h = 1/64 m, tower 1.5 m, RMS over four placements [measured]:

| body | `Centroid` | `Second` = pieces 3 cells | pieces + octupole | every cell | gain |
|---|---|---|---|---|---|
| aligned cube | 4.9e-6 | 2.5e-10 | 2.5e-10 | 3.6e-12 | 1.0 |
| rotated cube | 1.1e-6 | 2.0e-8 | 2.5e-10 | 3.9e-13 | 80 |
| icosahedron | 1.9e-7 | 1.6e-8 | 2.8e-10 | 4.3e-13 | 59 |
| plate | 5.1e-6 | 3.2e-9 | 3.1e-10 | 4.8e-13 | 10 |
| sphere | 3.5e-8 | 1.4e-8 | 2.5e-10 | 5.6e-13 | 58 |

`Second`'s worst, 2.0×10⁻⁸ on the rotated cube, is the budget table's value, and the table's 5.1×10⁻⁶ for
fill + centroid is the plate's here. The layered read lands at 2.5×10⁻¹⁰–3.1×10⁻¹⁰ on all five: the floor is
set by the octupole's omitted fourth order from cells outside the reach, which is the same size on every
body. At 10 m the gain is 6, 15, 1.4 and 6 on the rotated cube, icosahedron, plate and sphere. Reading
every cell exact gives 3.9×10⁻¹³–5.6×10⁻¹³ (the aligned cube 3.6×10⁻¹²).

**Reach to 10⁻⁸ rad.** At 1.5 m the answer with the octupole is 0 cells (no pieces at all) on all five bodies at
1/32 and 1/64 m; without it, every cell on the rotated cube, icosahedron and sphere (and the plate at 1/32 m);
at 1/16 m both need every cell. At 0.03 m from the surface it needs 12–24 cells with the octupole (aligned and
rotated cube 24, icosahedron 12, plate 12, sphere 24 at 1/64 m) and every cell without it on the four rotated
bodies (the aligned cube 24 either way); at 0.1 m, 24, 24, 12, 12 and 0 cells. The reach is cells, not
metres: at 1/64 m it is 0.19–0.38 m [derived], about the same as the clearances the near family asks.

### 2.2 The near family

Error against clearance at h = 1/64 m (Figure `worldread-near`): at 0.03 m from the surface `Second` is
3×10⁻⁸–3×10⁻⁵ on the five bodies, pieces within 3 cells + octupole 3×10⁻⁸–3.4×10⁻⁷, 12 cells 5×10⁻⁹–4.5×10⁻⁸; at
1 m the two pieces reads are 2.1×10⁻¹⁰–2.5×10⁻¹⁰, while `Second` is 2.1×10⁻¹⁰ on the aligned cube and
1.4×10⁻⁸–1.5×10⁻⁸ on the rotated cube, icosahedron and sphere, 2.5×10⁻⁹ on the plate [measured]. Nothing short of every cell reaches the budget's 10⁻¹² at 3 cm.
So the layered read near the surface is below the table's `Second` value (2×10⁻⁸) at reach 0 (octupole only)
from 0.3 m outward on all five bodies, from 0.1 m on three of them (the plate and the aligned cube need a
reach of 12 cells), and from 3 cm only on the icosahedron, plate, rotated cube and sphere at a reach of 12 cells;
the closed form's 1.4×10⁻¹² only by every cell.

### 2.3 The ledger (W4)

On 22,738 reads with a finite non-zero bound (the five bodies 18,128, the ten shapes 4,610), error above
bound + 2×10⁻¹²: 0 on the five bodies and 10 on the shapes [measured]. All ten are the bracket, 30 m, direction 1, pitch 1/64 m, reaches 0–24 with the octupole:
error 2.080×10⁻¹² against a bound of 6×10⁻¹⁵. The same reading with every cell exact (no moment read at all)
errs by 1.0–2.7×10⁻¹² and `Second` by 2.079×10⁻¹², on both placements [measured]: this is the reader's and
the closed form's rounding on a 0.31 m thick bracket at R/s ≈ 100 (the paper's ε(R/s)²), not an omitted
order. The allowance is not moved; the ten reads are reported.
The looseness: bound / error where the error exceeds 10⁻¹² rad, median 1,619 on the five bodies (18,995
reads over both populations: median 1,537, 42 % within 1,000), 1,192 on the shapes; 90th percentile about 10⁴.
The medians for the pieces read without the octupole, 2,128 (five bodies) and 2,192 (shapes), against 817 and
970 with it, are population by population. This is the "bounds add,
errors cancel" of the paper's earlier finding (`papersurface` §3) in a form that can be read off.

### 2.4 The root read (W5)

Least clearance from the surface beyond which the error stays at most τ, by order (monopole / quadrupole /
octupole) [measured]:

| body | τ = 10⁻⁶ | τ = 10⁻⁸ |
|---|---|---|
| sphere, icosahedron, cubes (no third moment) | the same at all orders: 1.5–15 m | 3–30 m |
| plate | 50 / 12 / 12 | 100 / 20 / 20 |
| torus | > 100 / 30 / 30 | > 100 / 70 / 70 |
| teapot | 30 / 10 / 6 | 100 / 25 / 12 |
| Suzanne | 30 / 15 / 8 | 70 / 30 / 20 |
| bunny | 50 / 15 / 10 | > 100 / 50 / 25 |
| Spot | 50 / 20 / 12 | > 100 / 50 / 20 |
| bracket | 50 / 12 / 10 | > 100 / 50 / 20 |
| dragon | 50 / 15 / 8 | 100 / 50 / 20 |
| Armadillo | 50 / 20 / 10 | 100 / 50 / 20 |
| Buddha | 50 / 15 / 8 | 100 / 30 / 15 |

Every centrosymmetric body (cubes, icosahedron, plate, sphere, torus) has zero third moment (largest third
moment 3×10⁻¹⁶–3×10⁻¹² of the quadrupole's; amendment to W5), so orders 2 and 3 coincide on them [measured].
On the eight asymmetric shapes the octupole roughly halves the clearance at 10⁻⁸ (strictly less on all
eight). The bound held on 2,265 reads beyond twice the radius, and exceeds the error by a factor 50–70 on the
plate's monopole read at 5–30 m [measured]. Started two orders late it fails on 295 reads (Figure `worldread-root`). At 10 m from the
origin the root octupole errs by 5×10⁻⁸–1.4×10⁻⁶ rad on the asymmetric shapes and 1.3×10⁻³ on the torus, so
even this much distance is not "far" for a 10⁻⁸ target: the root is the answer only from 12–25 m of
clearance for an asymmetric shape (the torus 70 m).

### 2.5 The layered read and what it costs (W6)

`L(τ)` over the five bodies and the ten shapes [measured]:

| τ | reads | worst error | above τ | root | pieces: reach 0 / 12–24 / every cell |
|---|---|---|---|---|---|
| 10⁻⁴ | 1,832 | 1.5×10⁻⁶ | 0 | 328 | 1,093 / 388 / 0 |
| 10⁻⁶ | 1,800 | 6.1×10⁻⁹ | 0 | 164 | 701 / 112 / 823 |
| 10⁻⁸ | 1,776 | 6.3×10⁻¹¹ | 0 | 0 | 588 / 0 / 1,188 |
| 10⁻¹⁰ | 1,776 | 3.7×10⁻¹¹ | 0 | 0 | 314 / 0 / 1,462 |

At τ = 10⁻⁸ and below the root is never accepted (the farthest tower is 30 m from the origin, short of the
12–100 m clearances of §2.4) and two thirds of the reads fall to every cell exact. That is consistent with the
1,000-fold looseness of the ledger, which asks for more pieces than an error of 10⁻¹⁰ needs; it was not
tested (no run read the error at the rung below the one chosen). The read is right, and probably dearer
than it needs to be. The worst error at τ = 10⁻¹⁰, 3.7×10⁻¹¹, is the rounding of every cell exact on the shapes.

**Cost** (one tower's read, both interferometers, Gauss order 6, one thread, least of three; milliseconds;
the tower 10 m from the origin) [measured]:

| body | triangles | whole mesh | `Second` | pieces + oct. | root | `L(10⁻⁶)` | `L(10⁻⁸)` |
|---|---|---|---|---|---|---|---|
| cube (aligned) | 12 | 0.066 | 35 | 74 | 0.004 | 187 | 117 |
| sphere | 1,280 | 9.7 | 47 | 113 | 0.007 | 249 | 202 |
| teapot | 6,646 | 54 | 19 | 30 | 0.006 | 87 | 80 |
| Spot | 5,856 | 35 | 21 | 50 | 0.004 | 86 | 83 |
| bracket | 5,280 | 34 | 18 | 38 | 0.004 | 70 | 73 |
| bunny | 69,664 | 487 | 38 | none | 0.005 | none | none |
| dragon | 49,138 | 448 | 17 | none | 0.004 | none | none |
| Armadillo | 59,996 | 449 | 19 | none | 0.004 | none | none |
| Buddha | 47,974 | 381 | 12 | none | 0.004 | none | none |

At 0.3 m from the surface `L(10⁻⁸)` reads every cell: 2.2–16 s per tower (about 10⁴ cut cells), against
33–54 ms for the whole mesh of a 5,000–6,600-triangle shape and 0.07 ms for a cube [measured]. That is the
cost of the read the engine has: each cut cell is visited at every Gauss node of the flight. The paper's earlier
guess (the whole mesh is cheaper for a 4,000-triangle body within 1.5 m) is right, and stronger than it
said: the whole mesh is cheaper by two to three orders for the closest passes, and by a factor 2–3 at 10 m for
shapes of about 5,000 triangles. The expected gain from layering exists only for the scans, and there `Pieces`
is declined, so the choice is between `Second` (12–38 ms at 10 m, error 1.6×10⁻¹³–1.3×10⁻¹² there
[measured]) and the whole mesh (380–490 ms). At 0.3 m clearance `Second` is 13–16 times cheaper than the
whole mesh and 9×10⁻⁹–5.7×10⁻⁸ off (Buddha, dragon, Armadillo, bunny). For a scan that is the layered read that exists.

**Ranking of cost** for the shapes at 10 m: root 4–16 µs ≪ `Second` 12–85 ms < pieces + octupole 30–113 ms <
`L(10⁻⁶)` 70–250 ms < every cell 6–16 s. Pieces + octupole costs 1.8 times pieces without (median) [measured].

### 2.6 `cav run` against the harness (W7)

Nine scene files (`scenes.py`; the icosahedron at 1/16 m, Spot and the bracket at 1/32 m; `Second`, `Pieces`,
`Exact`; three towers 1.5 m away), run by `cav run` (`cav_runs.py`), compared with the harness on the same
scenes [measured]: the error against `Exact` per tower agrees to 0.95–1.11 on every entry, with
`Pieces` below `Second` on all three bodies (e.g. Spot 3.8×10⁻⁹ against 2.8×10⁻⁸ on the first tower). So the harness reads what the
engine's CLI reads; the paper's numbers can be regenerated from `cav run` bundles.

## 3. Caveats

- **Representation error only.** The reference is the closed form of the same mesh; the mesh's own error against
  the real body (0.19–0.43 rad for the decimated shapes) and the position, density and orientation
  uncertainty of the paper's §5.2 dwarf everything here (the paper's table: 1 mm of position is 20–600 σ,
  while 10⁻⁸ rad is 2×10⁻⁴ σ for one shot's noise 5×10⁻⁵ rad).
- **Few bodies, one tower geometry family.** The shapes have two placements, two directions and two pitches;
  the paper's five have four placements and three directions. The tower geometry is vertical-arm AION-10 with
  the benchmark's directions.
- **Timings** are one thread on a shared 4-core cloud machine, least of three; they are repeatable to about 30 % and
  fine for orders of magnitude only. The engine's reads are a flat sum over cut cells: no cell-level
  acceptance, so the cost grows with cells × flight nodes.
- **Pieces memory.** The first run of the shapes ran out of memory (13.9 GB) on the bracket with four
  threads; the bracket was rerun with one thread. Not a result.
- **The bound's slack** is not a defect of this harness: the ledger sums worst-case omitted orders over cells.
- The walk itself is not measured, because it is not built for a body's tree; the numbers say what a walk would
  have to beat.

## 4. Verdict on the §7.1 projection

"Whether the layered read holds the representation error near the values of Table 1" — yes: the layered
read with the third moment is 64 times below the table's `Second` value at 1.5 m and meets any τ from 10⁻⁴ to
10⁻¹⁰ rad on 1,776 reads without exception. "What third moments cost and buy" — they buy a factor 1.4–80 in
accuracy at the same reach (or about half the reach, or 0.4–0.67 of the root's distance), for 1.8 times the
time. What the projection did not say: with the engine's reads as they are, the layered read is slower than the
whole mesh on every body here that has pieces (by up to three orders near the surface), moments alone beat the
mesh from about 5,000 triangles up, and the scans' pieces are not available.

## 5. Citations checked (8 Dec 2026)

Checked against Crossref (title, authors, journal, volume, pages, DOI) and agreeing with `refs.bib`:
Barnes & Hut 1986, *Nature* 324:446 (10.1038/324446a0); Salmon & Warren 1994, *J. Comput. Phys.* 111:136
(10.1006/jcph.1994.1050); Dehnen 2014, *Comput. Astrophys. Cosmol.* 1:1 (10.1186/s40668-014-0001-7).
The two in-repository reports (`papersurface`, `paperrealread`) and the new `paperworldread` are
`techreport` entries pointing at this repository.

## 6. For the editor

- `sections/worldread.tex` replaces §7.1 ("Future work: the world octree and its read", `sec:future`), keeping
  its first paragraph (what Cavendish stores) and moving what is measured out of the future. It needs
  `\tagM`, `\tagD`, the bib keys in `worldread.bib` (all but `paperworldread` are already in `refs.bib`) and the
  files `figures/worldread-near.pdf`, `figures/worldread-root.pdf`, `tables/worldread-{budget,root,layered,cost}.tex`.
- The sentence in the paper's limitations section, "Table 1 is therefore a projection", is then false and
  has to go with §7.1.
- Not merged: `paper.tex` is not edited.
- Placement: `\input{tables/worldread-*}` and `\includegraphics{figures/worldread-*}` resolve from `paper.tex` only if
  `sections/tables/` and `sections/figures/` are used as `\input{sections/tables/…}`, or the files are moved beside
  `paper.tex`; the section's `\label{sec:worldread}` replaces `sec:future`, so `paper.tex`'s reference to
  `sec:future` (in the limitations section) must be renamed, and the data-availability paragraph's citation list may add
  `paperworldread`.

## 7. Ideas not done (`plan/IDEAS.md` is not edited here: other sessions write it)

- A walk over a body's own tree with per-node, per-arm acceptance, which is what would make cost fall with
  accuracy; the ledger's 1,000-fold slack suggests a tighter bound (use the cancellation of cells' signs, or
  the measured error of the previous reach) first.
- Pieces for scans: `MAX_PIECE_TRIANGLES` = 4,000,000 is hit at 64 cells across by a 48,000-triangle mesh; clip
  only the cells within the reach of an arm (the piece count within 3 cells is small), instead of every cut
  cell.
- The root read's bound is 50–70 times the error on the plate; the exact moments of the real mass
  distribution would let a tighter bound be taken.
- Re-run the cost table with the SIMD kernel and on the build PC.

## 8. Reproduction

`paper-worldread/README.md` has the table of files; the commands are these (CPU only, no GPU tiers; hours in total).
`python3 -I docs/research/paper-worldread/export_meshes.py <dir>` (downloads the ten meshes, pinned by the shapes
study), then
`CAV_WORLDREAD_MESHES=<dir> CAV_WORLDREAD_BODIES=<names> CAV_WORLDREAD_OUT=<stem> cargo test --manifest-path oracle/Cargo.toml --test worldread <test> -- --ignored --nocapture`
with `<test>` one of `the_layered_read_for_the_paper` (accuracy, cost; `CAV_WORLDREAD_MODES`,
`CAV_WORLDREAD_THREADS`), `the_root_read_for_the_paper`, `the_scenes_agree`; `scenes.py`, `cav_runs.py`;
then `python3 -I analyse.py --paper docs/papers/polyhedral-gravity/sections`. The harness's fast test,
`the_harness_reads_what_it_says`, runs in `cargo test`.
