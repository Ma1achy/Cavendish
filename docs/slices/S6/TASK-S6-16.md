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
| L8b | D9's slope criterion | `the_linear_kernel_s_far_slope` (**ignored: D9 not met as written**, §4) | every slope ≤ 3.3 for U, g_x, g_y, T_zz and ≤ 4.3 for g_z, T_xz, T_yz; vertex form: every slope ≥ 3.8 and ≥ 4.8 | (the vertex form is the control) | T_zz 3.96; vertex g_z 4.47 |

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
- **Not met: the slopes** (L8b, `the_linear_kernel_s_far_slope`, written to D9 and marked ignored
  so that `quick` stays green; it fails when run). The line form meets every bound except `T_zz`,
  which has slope 3.96 against ≤ 3.3. In the vertex control, every component exceeds its bound except
  the foreshortened `g_z`, which has 4.47 against ≥ 4.8. D9's other components hold. Details in §4.
- **Not built:** `oracle.durso_2014_linear` (D'Urso 2014 as an independent closed form, oracle tier).
  It is in `plan/IDEAS.md`.
- **API:** `Faceted::field_linear(a, b, point)` as the brief names it, returning `LinearField`
  (`potential`, `attraction`, `tensor`, `solid_angle`).

## 4. How the error grows (`the_far_field_error_grows`, ignored: a measurement)

Relative error against volume quadrature on Holstein's horizontal diagonal `(1, 1, 0)/√2`, each
component against its own value. The slopes are fitted from 100 to 10⁴ sizes, where rounding
dominates:

| | V | g_x | g_y | g_z | T_xx | T_yy | T_zz | T_xy | T_xz | T_yz |
|---|---|---|---|---|---|---|---|---|---|---|
| line form (the kernel) | 2.81 | 2.65 | 2.99 | 4.24 | 2.98 | 3.11 | **3.96** | 2.83 | 3.76 | 4.24 |
| vertex form (D-1, control) | 4.29 | 5.04 | 5.04 | **4.47** | 5.05 | 5.04 | 5.04 | 5.05 | 7.04 | 7.04 |
| uniform (b = 0) | 1.90 | 1.53 | 1.75 | 3.35 | 2.41 | 2.31 | 2.28 | 1.81 | 2.83 | 2.97 |
| only Holstein's horizontal gradient | 2.77 | 2.59 | 2.60 | 4.21 | 3.50 | 2.78 | 3.37 | 2.69 | 3.85 | 4.11 |
| only its vertical gradient | 2.75 | 2.73 | 2.96 | 4.22 | 2.92 | 3.10 | 3.63 | 3.04 | 4.09 | 4.39 |

The worst of V, |g| and |T| is 1.1e-12 at 3 sizes, 4.2e-11 at 10, 8.6e-10 at 30, 3.4e-8 at 100,
7.4e-7 at 300 and 2.3e-5 at 10³. In the large, this is Holstein's line class (Fig. 2: 3 and 4),
one order better than the vertex form and one order worse than the uniform kernel, as [D] §1.2
predicted. The split adds about one to every slope against b = 0.

`T_zz` is the exception. On this track it grows as fast as the foreshortened components, and the
split adds 1.7 to it. With only the horizontal or only the vertical part of the gradient it is
3.4–3.6, and several other tensor slopes move by ±0.3 between the rows. Slopes fitted to rounding
noise over five points scatter that much. So `T_zz` exceeds 3.3, and the bound may be tighter than
the fit can judge. I have no explanation for `T_zz` yet. Either the criterion's grouping or its
margin is for the brief's author to decide, and I did not move it.

Over 16 directions the worst error is 4.8e-10 within 20 sizes and 1.3e-9 within 30. So
`LINEAR_EXACT_WITHIN = 20`, against the uniform kernel's 10³: beyond 20 sizes a graded body must be
read through its moments.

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

- D9's slope criterion for `T_zz`, and its vertex control for `g_z` (§4): for the brief's author.
- The hand-over against exact moments, once S6 has a moment read accurate to 1e-9 at 20 sizes.
- `oracle.durso_2014_linear` (`plan/IDEAS.md`).
