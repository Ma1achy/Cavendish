# TASK-S6-07 — the fresh review's fixes

Branch `task/TASK-S6-07`, PR #329. The review's findings I1 to I4 (important), M1 to M10 and the
nits, each with what was measured, what was chosen and why. The task's own notes are
`docs/slices/S6/TASK-S6-07.md` (§7 points here). Where this differs from the review's suggestion,
it says so.

## 1. I1: a curved field read merged is wrong near an arm

**Reproduced first** (`a_merged_leaf_of_a_curved_field_is_bounded_and_the_unmerged_tree_converges`,
`crates/cav-core/src/density/tests.rs`): a 0.5 m cube at pitch 1/16 m is one merged leaf; the same
cells unmerged (512 leaves); 2500 kg/m³ plus `4000x² − 3000z²`, or improved noise of wavelength 0.2 m
and amplitude 800 (seed 7); one AION-10 shot, gradiometer channel, the cube at the reviewer's three
offsets from the tower.

| Offset (m) | quadratic: merged − unmerged | noise | unmerged − twice as fine (quadratic, noise) |
|---|---|---|---|
| (0.45, 0, 1.2) | 2.2e-2 rad | 1.2e-2 | 1.1e-8, 2.6e-9 |
| (1.5, 0.5, 2) | 9.0e-6 | 3.6e-5 | 3.4e-11, 5.3e-11 |
| (4, 1, 3) | 3.6e-7 | 1.2e-6 | 1.3e-12, 1.2e-12 |

The quadratic column is the reviewer's to the digit (2.2e-2, 9e-6, 3.6e-7); the noise column is
mine (a different seed from theirs). A linear field: merged equals unmerged (D8, 3.7e-16).

**The fix, both of the previous builder's halves, chosen by this measurement:**

(a) *Do not merge the leaves of a curved field.* `VoxTree::unmerged(budget)` rebuilds a tree with
every leaf at level 0, keeping its cut cells, units, shared cells and density (`build_within`,
`build_layered` or `build_cut` as it was made). `ShapeSpec::graded` calls it when
`field.linear()` is `None`; a linear field keeps its merged leaves (its residual is zero, so
nothing is lost, and D3b's 400 m slab stays at 40,000 leaves). The count of finest cells is checked
against `MAX_LEAVES` and the byte budget *before* anything is made, and refused in words with the
numbers ("a density that curves is graded cell by cell … use a coarser pitch or a linear field").
Tested: `a_field_with_curvature_is_graded_on_the_finest_cells` (quadratic: 512 leaves, all level 0,
`graded_curved`; linear: 1 leaf; the byte-budget refusal, with the linear tree fitting the same
budget as its control).

(b) *Bound what the read leaves out, and put it in the estimate.* `GradedCube::residual_bound` is
the most the left-out part of the residual can change a leaf's difference: within
`RESIDUAL_WITHIN` reaches of the nearer arm point the whole residual's absolute mass over the
distance of each arm point from the cube (or `gap × mass/d²` along the line, the smaller), and
infinite where an arm point is in the cube; beyond, `moments_bound` of the residual's absolute mass
from the fourth order. The residual's absolute mass is at most `2m + (Σ|g_a|) s V/4` (density never
negative, so `∫|ρ| = m`; the best linear density's absolute mass is at most `m + Σ|g_a| ∫|x_a|`).
`TreeBody::graded_ledger()` returns a `GradedLedger` (a `Source`, as `PiecesLedger` is): the sum
over graded cubes, and, for a graded `Pieces` body, over the cut cells read near by the best linear
closed form (their residual's absolute mass, `m + (|a| + Σ|b_i| s/2) V`, over the distance from the
cell). `VoxelBody::read` reads it through the same flight and adds it to `audited.estimate`, as
`ExactBound` is added. `VoxTree::graded_curved` says whether there is a residual; a linear field's
tree has none and no ledger (so a linear field's estimate is unchanged).

*Measured:* the bound holds at every offset and field (criterion (1) of the test: merged less
unmerged ≤ the two bounds): merged leaf 2.8e2, 2.2e-1, 4.3e-3 rad; the unmerged tree 1.5e-2,
4.5e-5, 9.8e-7 rad, against measured 1e-8, 3e-11, 1e-12. **It is loose**, by 6 orders near: the
residual's absolute mass is taken as `2m`, where for a smooth field it is a few per cent of `m`.
That is the price of a bound that needs nothing of the field but `ρ ≥ 0`; a tighter one from the
field's own range (`Field::range`, which M3 added) is in `plan/IDEAS.md`. The read's *estimate*
near a curved body is therefore a bound of order 1e-2 rad where the error is 1e-8; the estimate is
not marked unsettled (as `ExactBound`'s is not) and the docs say so. `a_curved_field_reports_what_it_leaves_out`
(cav-sim): the scene's estimate at (0.45, 0, 1.2) is at least the read's distance from the same
body at twice the resolution, and a linear field's stays at the quadrature's.

*Not done:* the review suggested "splitting or refusing in words where it exceeds the tolerance".
The estimate is the report; there is no per-tower refusal, because a tower can move and the bound
is only known at a read. A tower whose arm point is inside a curved graded body gets an infinite
estimate, which `read.rs` already counts as not settled.

## 2. I2: D8 could not catch I1

`a_merged_leaf_of_a_curved_field_is_bounded_and_the_unmerged_tree_converges` (above): the
quadratic and the noise, merged against unmerged against the bound, the unmerged against twice as
fine against its own bound, the loss at the near tower asserted (≥ 1e-3 rad: why a curved field is
not merged) and that the merged bound covers it. Controls: the loss itself (a leaf with no ledger
would claim 0 against it); `a_linear_field_has_no_residual_to_bound` (a linear field has no ledger,
the same leaf declared curved has). The linear D8 is unchanged (1e-12, 3.7e-16 measured).

## 3. I3: the refusals, each with its control

| Refusal | Test | Control |
|---|---|---|
| a turned graded voxel body | `a_turned_graded_body_is_refused_in_words` (cav-sim) | the same unturned reads; a turned body without a field reads |
| a field on a world's material | `a_world_material_cannot_carry_a_field` | the same world without one validates |
| a part's material, a body with parts | `a_part_s_material_or_a_body_with_parts_cannot_carry_a_field` | plain materials voxelise; no parts, the field voxelises |
| an `Exact` body with a curved field | `an_exact_body_takes_only_a_linear_field` | the linear field reads |
| a curved solid's cut cells | `a_curved_solid_s_cut_cells_cannot_be_graded` (cav-sim, a sphere read `Second`: validation refuses `Pieces` for it first) and `a_curved_solid_s_cut_cells_are_refused_without_pieces` (cav-core: `grade` with none) | the sphere `Sampled` and a polyhedron `Pieces` grade |
| the Probe inside a graded floor slab | `the_probe_inside_a_graded_slab_is_its_column` | the slab at its top's density misses at depth by ≥ 1e-3 |
| a turned `Exact` body with a linear field | `a_turned_exact_body_with_a_linear_field_is_the_unturned_one_rotated` (7.0e-16 against the unturned body rotated about the vertical) | the unturned body at the same place, and the turned body without its field, each differ by ≥ 1e-4 |

## 4. I4 and the minors

**I4.** `d2_a_radial_density_is_a_point_outside_and_its_enclosed_mass_inside`: ρ = ρ₀ + k r²,
a = 2 m. Outside at 1.5 to 10 radii: the potential and attraction of the point mass 4π(ρ₀a³/3 + k
a⁵/5), by shells about the centre; inside at 0.1 to 0.9 radii: G M(r)/r² towards the centre by
spheres about the point itself (its integrand has no singularity), worst relative 9.3e-16 inside.
Controls: the whole mass used inside, the mean density's mass used outside, each ≥ 1e-3.

**M1.** `ratios[2..4] ≥ 0.5` asserted; the brief's D7 row corrected (0.42 at h/λ = 1, n = 1 and
2).

**M2.** The hand-over's gate was 1e-14 against 7.8e-15 measured in one direction. Over six
directions and two gaps the 5³ point set at 5 sides is **7.0e-13**, the closed form at 4.9 sides
6.2e-13: the curves cross there, so no hand-over does better. The gate beyond the hand-over is now
`DIFFERENCE_EPSILON` (1e-12), as it is within, with 1.4× margin over the worst measured, and the
reason is in the code. *This moves a tolerance upward, from 1e-14 to 1e-12, because the first one was
set from a single direction; the measurement is above.*

**M3.** The negative-density check was of quadrature nodes and box corners (and not of a cut
piece's vertices). `Field::range` gives a sound enclosure over a box: interval arithmetic for a
polynomial, the lattice values touched for value noise and hash, 1.05 × amplitude for improved noise
(`PERLIN_RANGE`: the worst gradient assignment's supremum is 1.0363 on a 101-point grid, rounded up
by 1.3 %), the pieces' values for piecewise, the samples touched for a texture, sums and products by
theirs. `grade` bisects a box three times where the bound is below 0 and refuses a cell it cannot
show above 0 ("cannot be shown to keep the density above 0"), for boxes, cut cells (the cell's
block) and `convex_moments` (the pieces' vertices' box). A field with no `range` (a caller's own)
keeps the nodes-and-corners check, said so. `a_dip_between_the_nodes_is_refused_by_the_interval_bound`:
a cubic whose 4-point rule misses its dip of −1 kg/m³ (every node and corner above 0) is refused;
the control (−999) is graded; a noise whose bound exceeds the base is refused, 1500 over 2000 is
not. `the_range_of_each_field_encloses_it`: 200 points in each of four boxes for every kind, all
inside their range (a narrowed range is violated in 14 of 32 cases, at least a quarter required).
*A conservative consequence:* improved noise of amplitude above about 0.95 of the base is refused
even where its own values stay above 0.

**M4, M5.** Recorded in the notes' §5: D2b was in the slow tier with no reason; measured 2.5 s, it
is back in the quick tier the brief names (`validation_a_graded_sphere_is_a_point_and_a_dipole`).
D1's cut-cell half is a graded tetrahedron against double-double exact moments per monomial, not a
sphere at pitch a/8 against 40-digit face integrals (a sphere's cut cells cannot be graded).

**M6.** The runs of spaces inside the negative-density message (`density.rs`) and the
`density_means` string (`bundle.rs`) removed, so none goes into a manifest. (`shape.rs:691` has the
same fault in a message that is not this task's; left.)

**M7.** `docs/ARCHITECTURE.md`'s density row describes the real design: closed form within 5 sides,
the 4³ or 5³ point set or the dipole and octupole beyond, no halving; the ledger; the finest cells
for a curved field.

**M8.** `TreeBody::single` (the leaf-phase read of the voxel view) now reads a graded leaf as the
graded cube it is, so a leaf's phases sum to the body's read. The Probe's `g` took each leaf for a
uniform cube of its mass; beyond three sides it now adds the graded leaf's dipole
(`the_probe_adds_a_graded_leaf_s_dipole_beyond_three_sides`: 1.7e-5 against the linear closed form
of the whole cube, where the mean-density cube alone is 5.9e-3 off); within three sides it is still
the mean-density cube (recorded in the code; the Probe's `g` is a display value).

**M9.** The grading's ledger is kept on the tree (`VoxTree::density_ledger`), and a bundle lent the
tree reads it there; `ShapeSpec::density_ledger` builds the tree once and returns it (it graded a
second time). A tree whose grading kept none is graded again, tested.

**M10.** `a_material_without_a_field_reads_as_before` pins the three channels to the values the
same scene gave at the merge-base of this task (7dad963, read there in a worktree to the last bit:
−13.77342490356126, 11.406214141124751, −25.179639044686013 rad), to 1e-9.

**Nits.** `ledger.estimated` counts cells the adaptive rule integrated (a flag, not `error > 0`),
and `at` names the first of them; a test. `best_linear`'s dropped sliver gradient: recorded in its
documentation and by a test; the residual bound already covers it, since the sliver's residual is
its whole density's departure from its mean, within the `m + (|a| + …) V` taken. The extension
recipe `docs/extending/a-density-function.md`: the turned-body refusal added, the residual bullet
corrected, the range check and the finest-cells rule added.

**Not done.** D3b against `Faceted::field_linear` on a finite graded prism (the review said
"optionally").

## 5. The merge with main

Conflicts in `cav-core/src/lib.rs`, `cav-sim/src/exact.rs`, `read.rs`, `shape.rs`,
`ARCHITECTURE.md`, `xtask/floors.txt` and `docs/validation/` (main moved `ExactBody` to
`Box<dyn Analytic>` (S29), and `solid_drawn(pitch)`). Taken from main: `exact.rs` (then the linear
read re-added as a `graded: Option<(Vec3, Faceted)>`, since `field_linear` needs the polyhedron),
the validation report (regenerated is the coordinator's, below). An `Exact` body with a field now
needs a polyhedron or a mesh and says so; `ShapeSpec::graded` clips the same solid the tree was
drawn from (`solid_drawn`).

## 6. Pre-existing failures

`the_linear_kernel_s_far_slope` (polyhedral::linear), `validation_c3b_s_far_cells_are_within_their_terms`
and `validation_c3b_s_ledger_is_not_vacuous` (voxel::cut: "torus cell 0: the fixture is stale") fail
on this Linux box on origin/main too (checked in a worktree at the merge-base: the same three). They
use the platform's sin and cos; not touched.

## 7. For the coordinator (on the owner's PC)

- `cargo xtask quick`, `gpu` and `oracle` could not be run here (winit has no X11 or Wayland
  feature on this Linux box, so `cav-app` does not build; pyright fails on
  `python/tests/test_figures.py`, untouched). Clippy (all but `cav-app`), fmt and the tests of
  cav-core and cav-sim were run by hand.
- `xtask/floors.txt` after the merge is an estimate (quick 937, gpu 69, oracle 70); set it to the
  counts measured.
- Regenerate the validation report: `cargo xtask validate --report --against s5-the-world-octree`
  (main's was taken in the merge conflict, not regenerated). `density.graded_sphere` is now in the
  quick tier.
- No gpu-tier test or picture was added by these fixes.

## 8. The second review (I-1 and the minors)

**I-1, the bound did not depend on the curvature.** Right: `residual_mass = 2m + Σ|g| s V/4` is the
same for a field scaled by 1e-6. The review's remedy (the field's range plus the linear part's
spread) would not have shrunk either: the range of ρ over a leaf includes the linear variation, so
`range − linear spread` does not cancel. What does: bound the residual through *second derivatives*.

- `Field::jet(lo, hi)` (new, default `None`): bounds on `|f|`, each `|∂_a f|`, each `|∂_a∂_b f|`
  over a box: a polynomial by differentiating its terms and bounding the powers, improved and value
  noise by constants (worst gradient assignment's supremum over a cell on a 61-point grid, rounded
  up 5 %: 4.886 and 22.06 for improved noise, 3.75 and 14.06 for value noise, in lattice units),
  hash, piecewise and texture inside one piece or texel (else `None`), sums and products by Leibniz.
- `density::residual_mass`: with `T` the Taylor polynomial of degree 1 at the block's centre,
  `|ρ − T| ≤ ½ Σ H_ab h_a h_b =: E` over the block. `ρ_lin` is the L² projection `Pρ` and `PT = T`,
  so `ρ − ρ_lin = (I − P)(ρ − T)`, which a projection does not lengthen: `‖ρ − ρ_lin‖₂ ≤ E √W`
  and `∫|ρ − ρ_lin| ≤ W E` over the matter of volume `W` (the block, or a cut cell's piece: no
  sliver condition is needed). `grade` returns it for each leaf (`Graded::residual`, kept on the
  tree as `graded_residual`), and the leaf's bound is the smaller of it and the old mass-only one.
  (My first version took the sup through `√10` and the piece's least eigenvalue: 4e4 over the
  error; the L² route above is 2e3.)

*Measured* (`the_curved_field_s_bound_follows_the_curvature`; the 1/16 tree against the 1/32 one,
largest of the two phases and the gradiometer):

| Offset | error | bound before | bound now | now over error |
|---|---|---|---|---|
| (0.45, 0, 1.2) | 1.06e-8 | 1.55e-2 | 2.06e-5 | 1.9e3 |
| (4, 1, 3) | 1.34e-12 | not measured | 1.32e-9 | 9.8e2 |
| (20, 0, 3) | 3.4e-16 | 2.7e-10 | 3.59e-13 | 1.1e3 |
| the field × 1e-6, near | 7e-15 (rounding) | 1.55e-2 | 2.06e-11 | — |

The bound now scales with the curvature (the 1e-6 field's is 1.0e-6 of the field's, asserted within
a factor of 2); the control is the leaf's mass alone, 1e3 or more above it. The review suggested a
factor of 1e3 between bound and error; the test uses **5e3**, set after the first version's
measurement (4e4) and the second's (2e3): what is left is a sum of absolute values over 512 leaves,
which cannot see their signs. The estimate of the scene near the reviewer's cube is 2.06e-5 rad
(error 1.06e-8). For improved noise of wavelength 0.2 m the bound is 6e-3 near (error 2.7e-9) and
is only 2.5× under the mass alone there (a leaf is 0.3 of a wavelength): it covers every error
(`a_noise_field_s_bound_covers_its_error_and_beats_the_mass_alone`, and
`the_jet_of_each_field_bounds_its_differences` checks every kind's jet against differences, with a
control that a Hessian 100× smaller is violated).

**M-a.** `a_graded_pieces_body_s_cut_cells_are_in_the_ledger`: a graded `Pieces` icosahedron of edge
0.6 m at 0.3 m and 0.15 m, the quadratic, a coarse rule: the two trees' difference (1.05e-3) is
within the bounds added (1.87), and with the cut cells' residual bounds set to 0 the coarse bound is
0 (the cut cells are all of it), so it is the cut-cell part that covers the error.

**M-b.** Reproduced (an icosahedron of edge 0.6 m, `Sampled`, 0.2 m pitch, at (0.6, 0, 1.2)):
`settled == false`. It is *not* the node budget (328 leaves against a share of 2e9). Each graded
leaf's residual enters the read at two half-diagonals from an arm point, a step of order 1e-6 rad
that the flight's rules cannot settle to 1e-10 (the same kind of step as `Pieces`' switch from the
exact piece to the moments: a uniform `Pieces` body at 1/8 m at this place is unsettled too, 1.6e-8).
The 0.39 rad estimate is the bound. Documented, not removed: the warning for a body with a curved
field now says so ("its density field has curvature: …") and the word "quadrature" is gone from
"its estimate is", since it includes the bound. `slow_a_curved_field_near_a_tower_says_why_it_did_not_settle`
(the control: the linear field settles, and its words have none of that).

**M-c.** The notes' §4 on the hand-over: the 1e-14 beyond is now 1e-12 with the measured reason.
**M-d.** `Field::range` of a texture scans every sample under the box (no cap, no fallback needed:
the total over the leaves is the texture's size) so a coarse cell over a fine texture keeps its sound
check; noise and hash over many lattice cells still fall back to their whole range.
**M-e.** `a_merged_leaf_of_a_curved_field_…` is `slow_…` (both fields, the finer tree), with a quick
`a_merged_leaf_of_a_quadratic_is_bounded`; `a_curved_field_reports_what_it_leaves_out` is quick at
pitch 1/8 against 1/16 and `slow_…_at_the_reviewers_pitch` is the 1/16 against 1/32. The quick tier
gains tests, so `xtask/floors.txt` should be raised to the counts measured.
**Nits.** `VoxTree::unmerged` has its `# Panics`; the recipe lists the `Field::range` and
`Field::jet` arms; D2(a)'s radial gate is 1e-14 (measured 9.3e-16); the comment of
`a_curved_field_reports_what_it_leaves_out` says what its control is (the linear field's estimate).
