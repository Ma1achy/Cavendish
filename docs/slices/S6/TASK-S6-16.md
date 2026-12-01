# TASK-S6-16 — the linear-density polyhedron (near-field kernel)

Notes and results for one task of S6. The slice brief is `docs/slices/S6.md` (branch
`plan/s6-brief`), and its row for this task is **D9**. Research: **[D]**
`docs/research/s6-density-and-skinning.md` (§1.2 Decision, §1.3 oracles, §1.4 the fixture) with
`s6-density-and-skinning/h99_target.py` (the 54 potentials without a closed form); **[B]**
`docs/research/paper-benchmarks.md` and its `literature-notes.md` (the edge forms). This was built
as the first part of TASK-S6-07, before the brief split it out.

## 1. What the owner can newly do

- **The exact gravity of a polyhedron whose density varies linearly in space**, `ρ(x) = a + b·x`:
  `Faceted::field_linear(a, b, point)` (`cav_core::polyhedral::linear`) gives the potential, the
  attraction and the full gradient tensor. `Faceted::linear_mass_and_centre` gives the exact mass
  and centre of mass. S6 uses it for the near field of graded cells and of skinned tetrahedra (the
  brief's §2).
- With `b = 0` it is the uniform kernel plus Werner & Scheeres' tensor, so a uniform polyhedron's
  gradient tensor is now available too. Before this, `Faceted` had no tensor.

There is no demo or screenshot: nothing in the app calls the kernel yet (the brief's other rows do).

## 2. Method

Holstein 2003's split (eq. 3–4) about the observation point: `U/G = ρ(p)·I + b·W`. Every piece is
written on the uniform kernel's own per-point terms. The refactor moved `Faceted::field`'s
per-vertex `r`, per-edge `L_e` (log1p and the `r₀²` form) and per-face `(h_f, ω_f, S_f)` into
`point_terms`/`face_terms`, which both kernels call. They run the same operations in the same order,
so the uniform kernel's bits did not change: every uniform test and validation case is unchanged and
passes. The new edge terms, `J_e = ∫_e r dl` and `c_e = ∫_e r⃗/r dl`, use Pohánka's edge-length
forms (`b − a = ℓ(l₁ + l₂)/(a + b)`, and `l₂b − l₁a` written as a sum of positive parts), so nothing
new cancels. The module documentation has the derivation. A test-only hook (`point_terms_by`) puts
Holstein's vertex-form logarithm (eq. D-1) in place of the line form, for D9's control.

## 3. Requirements, each traced to a named test

All in `crates/cav-core/src/polyhedral/linear/tests.rs`. The fixture is Holstein 1999's target in
units of `α = 24`, with `Gρ̄ = 1` and Holstein 2003's density (C-5), as [D] §1.4 defines it. The
criteria were written before the runs.

| Row | Requirement | Test / case | Criterion | Control arm (must fail) | Measured |
|---|---|---|---|---|---|
| L1 | Holstein 2003 Tables 2–3: all 54 ten-figure potentials | `holstein_2003_tables`; case `polyhedral.linear_holstein_2003_potentials` | 0 of 54 off by more than 5e-11 absolute | gradient sign flipped; uniform density of the same mass; vertex 7 moved by 1e-6 α: each misses ≥ 50 of 54 | 0 misses; worst 4.7e-11 |
| L1b | Holstein's exact field and tensor at both centres | case `polyhedral.linear_holstein_2003_derivatives` | 0 of 18 off by more than half a unit of the 11th figure | flipped gradient misses ≥ 16 | 0; worst 0.81 half-units |
| L2 | Holstein 1999 Table 2 (uniform; 23 rows × 4 tracks, out to d = 205 α) | case `polyhedral.holstein_1999_uniform_table` | 0 of 92 off by more than half a unit of the 6th figure, uniform kernel and linear with b = 0 | vertex 7 moved by 1e-3 α misses ≥ 46 | 0 + 0; worst 0.994 half-units |
| L3 | b = 0 is the uniform kernel | case `polyhedral.linear_uniform_limit` | bit for bit (±0 equal) in V, g, Σω at 44 points | a gradient of 1e-12 ρ per α differs at > 30 | 0 differ |
| L4 | Laplace outside, Poisson inside with the local density; symmetry | case `polyhedral.linear_laplace_and_poisson`, `poisson_catches_a_missing_term_and_the_wrong_density` | `\|tr T + ρ(p)Σω\|` and `\|T_ik − T_ki\|` ≤ 1e-13 of \|T\| at 44 points (≥ 5 in, ≥ 5 out); −4π at the centroid to 1e-13; linear in z on a vertical traverse to 1e-12 | without ∇∇(b·W): off by > 1e-3; the centroid's density in place of the local one: off by > 1e-3 | within 1e-13 |
| L5 | mass and centre of mass are the exact fractions | case `polyhedral.linear_mass_and_centre` | M = 1375/1296, centre (389, 1607, −6323)/8514 (rationals from the vertices), to 1e-15 | the uniform body's centre off by > 1e-2; a flipped gradient's mass off by > 0.1 | within 1e-15 |
| L6 | the far field is a point mass plus dipole | case `polyhedral.linear_far_field_mass_and_dipole` | the residual at 4–32 sizes falls with order 2.0 ± 0.15 in s/R; ≤ 1e-3 at 32 | dipole reversed: order 1 ± 0.15 | passes |
| L7 | attraction and tensor are the potential's derivatives; a second body | `the_attraction_and_tensor_are_the_potential_s_derivatives`, `a_box_with_a_gradient_matches_its_quadrature` | five-point differences (step 1e-3 α) within 1e-8; a graded unit box within 1e-9 of 16³ Gauss–Legendre | the tensor without ∇∇(b·W) is > 1e-3 off | g 1.5e-10, T 6.7e-11 |
| L8a | where the closed form holds (the hand-over) | case `polyhedral.linear_near_field`, `the_near_field_bound_is_where_the_error_reaches_it` | worst relative error of V, g, T ≤ 1e-9 within `LINEAR_EXACT_WITHIN` sizes over 16 directions, against volume quadrature | the same check at 10× the distance fails | 4.8e-10 within 20 sizes |
| L8b | D9's slope criterion | `the_linear_kernel_s_far_slope` | on Holstein's diagonal, 24 distances from 50 to 5000 sizes, every standard error < 0.3: every slope ≤ 3.3 for U, g_x, g_y, T_zz and ≤ 4.3 for g_z, T_xz, T_yz | the vertex form (D-1): every slope ≥ 3.8 and ≥ 4.8 | line: at most 2.95 and 4.10; vertex: at least 4.05 and 5.12 (§4) |

I changed L7's step from 1e-4 to 1e-3 α (Holstein's own step) before any pass. At 1e-4 the
five-point rule was already limited by the potential's rounding: the error grew as the step shrank
(4e-10 at 3e-4, 1.3e-9 at 1e-4, 1.6e-9 at 5e-5). That is the linear kernel's extra order of
rounding, about 3e-14 relative at 4 α. It is not a fault in the derivatives.

### Against the brief's D9

- **Met:** the 54 potentials to 5e-11 (L1). The uniform limit: D9 asks 1e-15 relative, and this is
  bit for bit (L3). `T_xy = T_yx` and the trace: D9 asks 1e-12, and these hold to 1e-13 (L4). The
  test name `holstein_2003_tables`. The hand-over is measured, not taken from [D] (L8a).
- **Differs: the hand-over's reference.** D9 says "against exact moments". At 20 sizes a moment
  expansion truncated at third order leaves about (s/R)⁴ ≈ 1e-6, so it cannot judge 1e-9. L8a uses
  volume quadrature instead: Gauss–Legendre on Duffy-collapsed tetrahedra, which far from the body
  is a reference to rounding. A high-order moment read could take its place once S6 has one.
- **Met: the slopes** (L8b), once the fit uses 24 distances. The first fit used five, and a
  single lucky low error set the slope: it gave `T_zz` 3.96 and the vertex control's `g_z` 4.47,
  both outside D9. That test was ignored in the first push. It now runs (§4).
- **Not built:** `oracle.durso_2014_linear` (D'Urso 2014 as an independent closed form, oracle tier).
  It is in `plan/IDEAS.md`.
- **API:** `Faceted::field_linear(a, b, point)` as the brief names it, returning `LinearField`
  (`potential`, `attraction`, `tensor`, `solid_angle`).

## 4. How the error grows, and the T_zz slope (`slope_study`, ignored: a measurement)

**Outcome: there was no defect, and D9 is met.** The 3.96 for `T_zz` (and 4.47 for the vertex
control's `g_z`) were artefacts of fitting five distances. `the_linear_kernel_s_far_slope` now fits
24 distances, runs in `quick` and passes, with its control. D9's limits are Holstein's predicted
classes plus a margin of 0.3, and I left them as they were.

**What D9 rests on.** Holstein 2003 gives the absolute error as `O(εAδ^{min(λ,p)−1})` (eq. 26).
The relative error is `δ^{(3+φ)−min(λ,p)}` (eq. 28, p. 159), where `δ` is the target size over the
distance and `φ = 1` for a foreshortened component. Table 1 (p. 160) sets the classes: the line
method `−(3+φ)` and the vertex method `−(4+φ)`, for the field and for the tensor alike. Eqs. 40–44
(p. 163) take a point source on a horizontal traverse and give the groups: `∂_z V` is foreshortened
against `(∂_x V, ∂_y V)`, and `(∂_zx V, ∂_zy V)` against `∂_zz V`. The text then says "the
remaining terms (V, ∂_x V, ∂_y V, ∂_zz V) follow the unforeshortened … error slope", 4 for the vertex
method (Fig. 1) and 3 for the line method (Fig. 2, p. 163). So `T_zz` is predicted, and measured by
Holstein, at the unforeshortened line slope of 3. D9's ≤ 3.3 is that value with a margin, not a
guess. (Holstein & Ketteridge 1996, the uniform taxonomy, gives the field's foreshortening in its abstract,
but does not treat the tensor's components one by one.)

**Why five points misled.** A rounding error swings by orders of magnitude from one distance to the
next. At 100 sizes `T_zz`'s error was 1.2e-10, against 3.6e-8 for `T_xx` at the same point; at 300
it was 7.5e-7. With five points that one lucky low point set the fitted slope. The fit now uses 24
log-spaced distances from 50 to 5000 sizes. That range is above the floor (about 1e-12 at 50 sizes)
and below saturation (relative errors of order 1 past about 3000 sizes for `g_z`). The fit reports
its standard error, and the test requires every standard error to be below 0.3.

**Slopes ± standard error**, 24 distances from 50 to 5000 sizes, each component against its own
value, measured against volume quadrature:

| track | kernel | V | g_x | g_y | g_z | T_xx | T_yy | T_zz | T_xy | T_xz | T_yz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Holstein's diagonal (1, 1, 0) | line (the kernel) | 2.95±0.12 | 2.72±0.20 | 2.95±0.16 | 3.83±0.21 | 2.87±0.16 | 3.05±0.10 | **2.86±0.10** | 3.14±0.14 | 3.90±0.13 | 4.10±0.11 |
| | vertex (D-1) | 4.05±0.16 | 5.12±0.12 | 5.12±0.12 | **5.18±0.17** | 5.12±0.12 | 5.12±0.12 | 5.13±0.13 | 5.11±0.12 | 7.12±0.12 | 7.12±0.12 |
| | uniform (b = 0) | 2.28±0.17 | 2.01±0.17 | 2.13±0.13 | 2.83±0.20 | 1.93±0.14 | 1.92±0.14 | 1.89±0.13 | 1.71±0.13 | 2.68±0.16 | 2.96±0.13 |
| horizontal (1, −0.4, 0) | line | 2.93±0.14 | 2.91±0.13 | 3.11±0.11 | 4.07±0.16 | 3.23±0.16 | 3.37±0.13 | 3.01±0.15 | 3.31±0.16 | 3.84±0.17 | 3.81±0.14 |
| | vertex | 4.04±0.09 | 3.95±0.14 | 3.97±0.19 | 5.15±0.14 | 3.96±0.11 | 4.00±0.09 | 3.93±0.13 | 4.24±0.11 | 5.20±0.09 | 5.14±0.13 |
| | uniform | 1.79±0.17 | 1.89±0.11 | 1.88±0.12 | 3.13±0.15 | 1.72±0.15 | 2.15±0.12 | 1.81±0.12 | 2.04±0.19 | 2.84±0.17 | 2.94±0.14 |
| elevated (0.48, −0.31, 0.82), nothing foreshortened | line | 3.01±0.15 | 2.80±0.15 | 2.99±0.16 | 3.26±0.22 | 3.07±0.20 | 3.06±0.20 | 3.04±0.12 | 2.76±0.08 | 2.81±0.16 | 2.97±0.09 |
| | vertex | 4.05±0.18 | 3.83±0.13 | 4.19±0.21 | 3.99±0.19 | 3.89±0.16 | 3.90±0.15 | 3.95±0.16 | 4.03±0.13 | 3.96±0.22 | 4.20±0.25 |
| | uniform | 1.99±0.14 | 1.97±0.14 | 1.90±0.13 | 1.93±0.12 | 2.01±0.12 | 1.92±0.13 | 1.91±0.12 | 2.13±0.15 | 2.25±0.17 | 1.99±0.15 |

What the table shows:
- **Holstein's classes, on every track.** Line about 3 unforeshortened and 4 foreshortened; vertex
  about 4 and 5; the uniform kernel about 2 and 3. Off the horizontal plane (the elevated track)
  nothing is foreshortened, and every component is near 3, 4 and 2 respectively. The split about the
  observation point adds one order, as Holstein says (Conclusion, p. 164).
- **`T_zz` is not special.** It sits at 2.86 ± 0.10, 3.01 ± 0.15 and 3.04 ± 0.12 on the three tracks,
  and the uniform kernel's `T_zz` sits at 1.8–1.9.
- **By term, on all three tracks** (ρ(p)·T0_zz, 2 g_z A0_z, ∇∇(b·W)_zz): each term's error over
  \|T_zz\| has slope 2.8–3.1, each about ±0.15. No term loses more than the class predicts, even
  though the terms reach 5e3 × \|T_zz\| at 5000 sizes on the diagonal (the split's cancellation).
- **The vertex control on the diagonal (option (c) of the review).** Its unforeshortened slopes are
  about 5 there, one above Holstein's 4; on the other horizontal track they are 4. That is a property
  of the control. Holstein's target has facet 7 in the plane x = y. On the diagonal the observation
  point lies in that facet's plane, behind its edges, where the vertex logarithm
  `ln((b + l₂)/(a + l₁))` cancels in `a + l₁`. The line form `2 artanh(ℓ/(a + b))` does not. The
  earlier 4.47 for its `g_z` was the five-point artefact; over 24 points it is 5.18 ± 0.17.

The worst of V, |g| and |T| on the diagonal is 1.1e-12 at 3 sizes, 4.2e-11 at 10, 8.6e-10 at 30,
3.4e-8 at 100, 7.4e-7 at 300 and 2.3e-5 at 10³ (`the_far_field_error_grows`). Over 16 directions the
worst error is 4.8e-10 within 20 sizes and 1.3e-9 within 30. So `LINEAR_EXACT_WITHIN = 20`, against
the uniform kernel's 10³: beyond 20 sizes a graded body must be read through its moments.

## 5. Performance

Budget: at most 3× `Faceted::field` per face per point. Measured
(`timing_against_the_uniform_kernel`, ignored, a 4,096-face torus, 400 points, the workspace's test
profile): uniform V and g 57–79 ns, linear V, g and T 105–121 ns per face per point. That is
**1.5–2.1×**, within budget.

## 6. Decided

- Holstein 2003's formulation on the uniform kernel's line-class edge terms ([D] §1.2), in a child
  module `polyhedral::linear` that shares the private per-point terms rather than copying them.
- The tensor is `[[f64; 3]; 3]` (`linear::Tensor`), with `t[i][k] = ∂a_k/∂p_i` and the
  attraction's sign (`−∇∇V/G`). Cavendish had no tensor type.
- Holstein 1999 Table 2 is checked in full (92 values); the research script checked 4 of its rows.
- Holstein 2003 Table 2's last block prints `V0−+` where the grid needs `V+−+`. It is placed by
  position, as in [D].

## 7. Open

- The hand-over against exact moments, once S6 has a moment read accurate to 1e-9 at 20 sizes.
- `oracle.durso_2014_linear` (`plan/IDEAS.md`).
