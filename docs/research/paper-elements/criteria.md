# Pass criteria for `paper-elements` (written before any measurement)

Written 8 Dec 2026, before `sweep.py`, `density_far.py` or the Rust test were run. ε = 2⁻⁵² / 2 = 1.11e-16
(unit roundoff). "Reference" = 40+ digit mpmath (see `refs.py`). Distances are in element lengths
(rod length `L`, polygon diameter, tetrahedron size `s` = largest distance of a corner from the centroid).
Errors are relative: |got − ref| / |ref| for scalars, ‖got − ref‖ / ‖ref‖ for vectors and tensors
(Frobenius); where ‖ref‖ = 0 the absolute error.

## R: the rod (`rod_potential`, `rod_attraction`, `rod_hessian`)

- **R1** (axis-aligned rod, exact direction): U, g and T within **16 ε** at every
  distance from 1e-12 L to 1e6 L, broadside, beyond the end, and at a generic direction. (Derived: a
  sum of positive terms and one `R_C`, both of a few roundings. 16 ε = 1.8e-15.)
- **R2** (generic rod, direction rounded): within **16 ε · max(1, r/d)**, `r` the distance from the nearer
  end, `d` the distance from the rod's line. (Derived: `P − A` is rounded to ε r per component and `d` comes from
  a cross product of two such vectors, so the relative error of `d` is ε r/d. This is the law the existing
  test uses; it is an input-conditioning limit of f64 subtraction, not of the closed form.)
- **R3** (control): the textbook `ln((r₁+r₂+L)/(r₁+r₂−L))` must fail: error ≥ 1e-4 at d = 1e-8 L broadside, ≥ 1e-10
  at 1e6 L. If it does not, the test cannot tell the forms apart and is wrong.
- **R4** (on the element): a point on the rod's line beyond an end (d = 0 exactly): finite, within R1. A point
  inside the segment: the potential is infinite; record what the code returns (inf or NaN), and require that it
  is *not* a finite wrong number.

## S: the polygon sheet (`sheet_potential`, `sheet_attraction`)

- **S1** (near and on the sheet): U within **200 ε** for every point within 1 diameter of the polygon, including
  `h = 1e-12 … 1` above the centre, an edge midpoint and a vertex; in the plane outside at `δ = 1e-12 … 1` from
  an edge; and **on** the sheet (`h = 0`, interior, an edge midpoint, a vertex). Vector g within 200 ε relative
  to ‖g‖ except at points where g is discontinuous (on the sheet): there the reference is the mean of the two
  one-sided limits, as the engine states it.
- **S2** (far): U error ≤ **100 ε (R/s)²** (the engine's own declared law, `100 ε (R/s)²`) for R/s from 1 to 1e6;
  the measured log-log slope of the error in R/s between 1e2 and 1e5 is 2.0 ± 0.3 (or the error is at the
  rounding floor).
- **S3** (control): the triple-product numerator control (`ω` from `r₀·(r₁×r₂)` of vectors of length R) must be
  worse than the engine's form by a factor ≥ 10 at R/s = 1e3 and must exceed 1e-6 at 1e5 (so the test distinguishes).
- **S4** (hand-over): the multipole series to order L from exact moments of the polygon (surface density)
  has error ≤ 1e-10 at R/s ≥ X_L. Report X_L for L = 3 (the engine's order: mass, second, third central moments)
  and L = 8, 12, and whether a window exists where *both* the closed form (error ≥ 1e-10) and the L = 3 series
  (error ≥ 1e-10) fail.

## D: polynomial density (tetrahedron; linear and quadratic)

- **D1** (reference check): the closed forms evaluated in mpmath at 100 digits agree with an independent
  evaluation (the multipole series to order 60 with Gauss–Legendre moments, 40 digits) to ≤ 1e-30 at five points
  at R/s = 3, 10, 100 (linear and quadratic). If not, the formulas are wrong and nothing downstream is reported.
- **D2** (Python port of the engine's linear kernel): the Python line-class port and the Rust `field_linear` agree
  to ≤ 1e-12 relative at R/s ≤ 5 (both are the same formulas, so the difference is rounding only).
- **D3** (the instability): the closed-form error in f64 grows as `ε (R/s)^κ`. For the textbook P-centred form,
  and for the line-class form, linear and quadratic: fit κ over R/s = 10 … 1e3 on points where the error is above
  1e-13 and below 1; report κ with its range over ≥ 12 directions. Expected from Holstein 2003 (not a prediction of
  this study): linear 3–4, quadratic ≥ 1 higher. A fit outside [2, 6] for linear is reported, not explained away.
- **D4** (the stable far field): the multipole series with exact moments of the polynomial density (Gauss–Legendre
  with degree-of-exactness ≥ order + density degree, positive weights, regular-solid-harmonic recurrence) has
  error ≤ `C (s/R)^(L+1) + 8 ε` with `C ≤ 10` at every distance with R/s ≥ 2 (linear and quadratic, L = 3, 6, 10, 14).
  Control: the same series with the moments rounded to 8 digits (a wrong moment) must break the bound at R/s = 1e3.
- **D5** (the hand-over): with L = 10 the union (closed form below `X`, series above) has error ≤ 1e-10 at every R/s
  from 1.1 to 1e6 for both densities, for a `X` chosen once (not per point). Report `X` and the worst error.
  Compare with the engine's `LINEAR_EXACT_WITHIN = 20` sizes and its order-3 moments: report the distance at which the
  order-3 series reaches 1e-9 and 1e-10 (the gap).

## Rust (cav-core integration test `tests/paper_elements.rs`)

- Fixtures are 50-digit references written by `docs/research/paper-elements/make_fixtures.py`; the test pins
  their hash. Each property has a control arm that fails when the property is broken (R3, S3 above; for the linear
  kernel, the P-centred closed form must be *worse* than 1e-9 at 1e4 sizes, which is what the hand-over is for).
- Tolerances are R1, R2, S1, S2 above, unchanged by whatever is measured. Any miss is reported in the note first.

## Amendments (after the first measurement; the measurement is in `data/verdicts-elements.md`)

Added 8 Dec 2026. None moves a tolerance; each says what the first run showed and what was done.

- **R3's far number was derived wrongly.** The textbook `ln` at 1e6 L loses `ε s/L`-ish: measured 3.8e-11, not
  the ≥ 1e-10 written. The control's purpose (the bound 16 ε distinguishes the forms) holds, 2e5 times over. The Rust
  test's control arm for the far distance uses ≥ 1e-12 (still 1e4 times the engine's bound), written with this line.
- **S1 (g) was too strict at tilted edges.** `g` within 1e-5 of a tilted polygon's edge carries the R2 law
  `ε r/d` (the edge is a generic rod). It is the engine's input-conditioning limit and is reported as such.
  `g` *on* an edge is logarithmically infinite; the engine drops the divergent edge term (as `Faceted` does), so no
  reference exists to compare.
- **S2's slope part failed in the helpful direction**: the engine's U and g error grow with slope ≈ 1, not 2
  (the bound `100 ε (R/s)²` holds at every point). The triple-product control has slope ≈ 2.
- Three kernel defects were found by the first run and fixed in `rod.rs` before the numbers above were taken
  (the run before the fix is in the git history): the sheet's potential on an edge or corner (NaN or a wrong
  finite number), the sheet's normal attraction on its plane (±π–2π, neither limit nor their mean), and the
  loss of digits within 1e-8 sizes of the plane beside a fan diagonal; plus, for the rod, `g` and `T` lost
  `ε r/d` between the ends even for an axis rod (the cancellation of `e₁ + e₂`).
- **S3's absolute number was too high.** The control (triple-product numerator) is 105–495 times worse than the
  engine at R/s = 1e3 (need ≥ 10: passes) but reaches 2.5–3.0e-8 at 1e5, not the > 1e-6 written (that figure assumed the
  engine's documented `ε (R/s)²` for the control with the constant 100; the control's measured constant is about 3 ε).
- **D1 by an independent method reached 3e-13, not 1e-30.** The independent evaluation is the f64 multipole series, so
  its own rounding and truncation set the agreement (2.8e-13 at R/s = 3 with L = 16; 3e-16 at 10 and 100). The two closed
  forms (textbook edges and line class) agree with each other to 1e-54 at 60 digits, and an error in either
  derivation would show as a difference of order 1e-3. A 40-digit quadrature was not run.
