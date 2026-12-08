# More of the derivation machine-checked

For the polyhedral-gravity paper (`docs/papers/polyhedral-gravity/`, draft 6), extension LEAN of the
owner's decision of 8 Dec 2026. Question: how much more of the paper's derivation can be checked in
Lean 4, soundly, in a session? Candidates: (a) the stable forms of the solid-angle numerator and the
edge logarithm; (b) the far-field rounding bound as a statement about floating point; (c) the
divergence theorem for a polyhedron. Proofs: `proofs/polyhedral-gravity/` (new files `Stability.lean`,
`Voxels.lean`). Scripts and data: [`paper-lean/`](paper-lean/). Proposed paper text, table and
figure: `docs/papers/polyhedral-gravity/sections/lean.tex`, `lean-table.tex`, `lean.bib`,
`figures/lean-rounding.pdf`. Tags: **[proven]** = checked by `lake build` (axioms: Lean's three only);
**[measured]**; **[derived]** = by hand from a proven statement or a cited source.

## Summary

1. **(a) was mostly done; one form was missing and is now proven.** `numerator_rule` (N = h·2A) and
   `edge_integral_log1p` were already in. New: the edge logarithm as 2·artanh(ℓ/(r₁+r₂)) with ℓ the
   edge's own length (`edge_integral_artanh`, `edge_length`) [proven]. So the ratio, log1p and
   artanh forms of the paper's §4.2 are one proven function.
2. **(b) Mathlib and core Lean have no floating-point arithmetic to build on**, so the far-field claim
   is proven over ℝ under the standard rounding model fl(x∘y) = (x∘y)(1+δ), |δ| ≤ ε ≤ 1/100
   (Higham 2002, eq. 2.4) [proven]:
   - `triple_error`: a·(b×c), evaluated left to right as the kernel does, is within 32 ε αβγ of exact
     for component bounds α, β, γ.
   - `numerator_error_ratio`: on the offsets (R,R,R) that is 32 ε R³; on (r₁, v₂−v₁, v₃−v₁) (R,s,s),
     equal in exact value by `triple_eq_edges`, it is 32 ε R s²: smaller by (s/R)². Upper bounds only.
   - `omega_error`, `omega_far_field`: through ω = 2 arctan(N/D) (arctan 1-Lipschitz) a far face with
     D ≥ κR³ has |Δ arctan| ≤ (32ε + 6ρ₀)/(κ(1−ρ₀))·(s/R)². D ≥ κR³ is a hypothesis; for a far face
     κ ≈ 4 [derived: D = r₁r₂r₃ + Σ r_i (r_j·r_k) ≈ 4R³ when all three offsets are nearly equal;
     not proven].
   - Measured in IEEE double against exact rational arithmetic: every error is ≤ 0.16 of its proved
     bound; the triple product's error is flat in s (R fixed), the numerator rule's falls as s²; the
     ratio is 37 at R/s = 10 and 4.6×10⁹ at 10⁵ [measured], within 3× of (R/s)² [derived from the
     measured]. Control arms fail as they should (§3).
3. **(c) the divergence theorem for a polyhedron is not proven; the account of what is missing is
   precise (§5).** What is new and sound: `voxel_potential`, the potential of a finite union of
   disjoint half-open boxes as the sum of the boxes' face integrals, no hypotheses beyond the point
   being outside every box [proven]. Shared faces are not cancelled.
4. **Table 3 now has 23 audited theorems (17 before).** The paper's statement that the derivation is
   machine-checked "with the divergence theorem for a general polyhedron as a hypothesis" stays true.

## 1. What was already there (read first)

`SolidAngle.lean`: `triple_eq_edges`, `numerator_rule` (the identity of the paper's eq. for N),
`height_const`, `vos_modulus`, `vos_ne_zero`. `Edge.lean`: `edge_integral`, `edge_integral_log1p`,
`gap_near_edge_vec`. `Box.lean`, `BoxFaces.lean`: box and rectangle with no hypotheses.
`Polyhedron.lean`: the general body *given* `DivergenceTheorem` and `GreenTheorem`. Before this
work: 17 theorems printed by `#print axioms`; now 23. The build is `lake exe cache get && lake build`
(about 1.5 min for the cache, 25 s for the build on the cloud box) [measured].

## 2. What is proven, and how it is built

**`edge_integral_artanh`** (`Stability.lean`). For 0 ≤ L and a point off the edge's line,
∫₀ᴸ dt/‖p − (a+t d)‖ = 2·artanh(L/(‖p−a‖+‖p−(a+L d)‖)). From `edge_integral`, the positivity of the gap
r₁+r₂−L (`gap_pos`) and Mathlib's `Real.artanh_eq_half_log`. `edge_length`: ‖(a+L d)−a‖ = L, so ℓ is
formed from the endpoints' difference, not from a difference of two near-equal logs.

**Rounding model.** `TripleRounding ε` carries the fourteen multipliers 1+δ of one evaluation of
a·(b×c): six products and three differences of the cross product, three products and two sums of
the dot product. `theta ε n = (1+ε)ⁿ − 1` bounds a product of n factors (1+δ) (`theta_step`, by
induction, θₙ(1+ε)+ε = θₙ₊₁); `sub_err` and `sum3_err` bound a rounded difference of products and a
rounded sum of three terms by θ₂(|a|+|b|) and θ₃Σ|xᵢ|. `triple_error` combines them: component
errors of b×c at most 2θ₂βγ; Σ|aₖ ĉₖ| ≤ 6(1+θ₂)αβγ; so the error is at most
θ₃·6(1+θ₂)·αβγ + 6θ₂·αβγ, and for ε ≤ 1/100, θ₂ ≤ 2.01 ε, θ₃ ≤ 3.031 ε (`theta2_le`, `theta3_le`)
this is ≤ 30.6 ε αβγ ≤ 32 ε αβγ [derived by hand from the proof's arithmetic; the Lean statement is
the 32].

Assumptions of the model, stated in the file and the paper: the inputs of each evaluation are exact
(the rounding of vᵢ − p itself, the "ε|p|" class of the paper's near-edge figure (`fig:far`, right), is not covered); no
underflow or overflow; the operation order is the one written in `tripleFl`. It is **not** a
theorem about IEEE hardware, about Lean's `Float`, nor about a compiler that fuses multiply-adds
(an FMA only changes the multipliers, still within the model with the same ε, but the Lean
statement does not say so).

**`voxel_potential`** (`Voxels.lean`). `integral_biUnion_finset` over disjoint half-open boxes
(`ioc lo hi = ∏ (loᵢ, hiᵢ]`), each integrable (continuous on the closed box, which is compact), then
`Measure.univ_pi_Ioc_ae_eq_Icc` turns each half-open integral into the closed one and `box_potential`
applies. Disjointness of half-open boxes is the natural hypothesis for voxels, which share faces.

## 3. Measured: the bounds against IEEE double (`paper-lean/rounding_check.py`)

Criteria written before the first run (they are in the script's docstring): (1) every measured
error ≤ its proved bound; (2) the numerator rule's error falls with the face as s², the triple
product's does not; (3) control arms must fail: the bound with constant 32 replaced by 0.01 is
exceeded, and the triple-product form exceeds the *rule's* bound at large R/s. Method: 2000 random
faces per R/s ∈ {1, 10, …, 10⁵}, R = 1, coordinates multiples of 2⁻⁴⁰ so that r₂ = r₁+e₂ is exact
and the two forms compute the same exact N; exact N and error in `fractions.Fraction`; ε = 2⁻⁵³.
Output `paper-lean/rounding_check.json` (seed 20261208), 0.6 s.

| R/s | mean error, triple product | mean error, numerator rule | ratio | (R/s)² | max error/bound, triple | max error/bound, rule | control: triple form / rule bound (max) |
|---|---|---|---|---|---|---|---|
| 1 | 5.1e-17 | 3.3e-17 | 1.6 | 1 | 0.054 | 0.096 | 0.14 |
| 10 | 1.3e-17 | 3.4e-19 | 37 | 1e2 | 0.057 | 0.141 | 12 |
| 100 | 1.2e-17 | 3.3e-21 | 3.6e3 | 1e4 | 0.083 | 0.114 | 1.9e3 |
| 1e3 | 1.1e-17 | 3.3e-23 | 3.4e5 | 1e6 | 0.070 | 0.155 | 2.3e5 |
| 1e4 | 1.1e-17 | 2.7e-25 | 4.2e7 | 1e8 | 0.069 | 0.141 | 1.9e7 |
| 1e5 | 1.1e-17 | 2.5e-27 | 4.6e9 | 1e10 | 0.061 | 0.091 | 1.5e9 |

All [measured]. Criteria 1–3 pass. The "constant 0.01" control is exceeded by 96.6–98.6 % of trials
at every ratio. Reading: the proved constant is loose by 6–20× (an observed error is rarely near
the worst case); the *scaling* is what is checked. The measured gain of the numerator rule is within 3× of
(R/s)² from R/s = 10 up, not equal to it: a constant, not a different power.

## 4. Floating-point in Lean: what exists (for (b))

- Mathlib: `Mathlib/Data/FP/Basic.lean` is "(experimental)", has no docs and no theorems about
  rounding, and carries `deprecated_module (since := "2026-10-02")`, "no replacement" [read in the
  pinned Mathlib v4.36.0]. Core Lean's `Float` is an opaque type implemented by the C library.
- External, not evaluated and not used: *FloatLib* (arXiv 2609.19352, a Lean 4 framework for
  specifying and verifying IEEE binary/decimal, posit and P3109 arithmetic; first author R. J.
  George, the full author list not retrieved); *FLoPS* (arXiv 2602.15965; Chang, Park, Lim,
  Nagarakatte; P3109 formats). I found these by search; I did not read them past their abstracts,
  and neither is cited in the paper text. A later session could try porting `triple_error` to one of
  them to discharge the "model, not hardware" caveat. Flocq (Coq) is the established precedent
  [Boldo & Melquiond 2011].
- Consequence for the paper: the claim is *about the standard model*, as in numerical-analysis
  texts (Higham 2002), and says so.

## 5. The divergence theorem for a polyhedron: what Mathlib lacks, precisely

Searched in the pinned Mathlib (`grep` of the whole tree) [measured on the checkout]:
- Has: the divergence theorem on a box in ℝⁿ⁺¹ (`MeasureTheory.integral_divergence_of_hasFDerivAt_off_countable`
  and its primed/`_of_equiv` variants; Kudryashov 2022), in the plane on a rectangle
  (`integral_divergence_prod_Icc_…`, `integral2_divergence_prod_…`); `euclideanHausdorffMeasure`
  (`Mathlib/Geometry/Euclidean/Volume/Measure.lean`, new in 2026); affine simplices (`Geometry/Euclidean/Simplex.lean`);
  `integral_image_eq_integral_abs_det_fderiv_smul` (change of variables).
- Lacks: any divergence/Gauss–Green theorem on a non-box set; a boundary integral of a field over the
  faces of a polytope; a polytope-with-boundary-measure object; the transformation of the divergence
  under an affine map (Piola: no hit for "piola"); cancellation of shared faces of a decomposition.
- Route for a convex polyhedron, with my estimate of the work (not measured): decompose into
  tetrahedra from an interior point (needs a convex-geometry decomposition lemma, not in Mathlib);
  carry each by an affine map from the standard simplex; the standard simplex is *not* a box, so
  either a Duffy-type collapse of a box onto the simplex (a change of variables with singular
  Jacobian) or a direct proof by Fubini and the 1-D fundamental theorem on the simplex; then
  Piola for the field, then face cancellation. I judged this longer than the session and did
  not start it. A smaller sound step that I did: gluing for unions of boxes (§2).
- Elsewhere: Green's theorem on polygonal cells is formalised in Isabelle/HOL (Abdulaziz & Paulson
  2019, 2D only); the search also pointed to HOL Light work on Stokes for polyhedral chains, which I
  could not check and do not cite.

## 6. Citations checked (publisher or proceedings record, 8 Dec 2026)

- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, ISBN
  978-0-89871-521-7, doi 10.1137/1.9780898718027; the model fl(x op y) = (x op y)(1+δ), |δ| ≤ u is
  eq. (2.4) per the book's description in two catalogue entries (I did not open the book; the eq.
  number is from the secondary source).
- Boldo & Melquiond, "Flocq", 20th IEEE ARITH, 2011, pp. 243–252, doi 10.1109/ARITH.2011.40 (IEEE
  Xplore and ACM records).
- Kudryashov, "Formalizing the Divergence Theorem and the Cauchy Integral Formula in Lean", ITP 2022,
  LIPIcs 237, 23:1–23:19, doi 10.4230/LIPIcs.ITP.2022.23 (sole author; Dagstuhl record).
- Abdulaziz & Paulson, "An Isabelle/HOL Formalisation of Green's Theorem", J. Autom. Reasoning 63
  (2019) 763–786, doi 10.1007/s10817-018-9495-z (Springer; the ITP 2016 version is LNCS 9807, 3–19).
- Already in `refs.bib` and unchanged: mathlib2020, moura2021, werner1994, holstein1996, holstein1999.

## 7. For the editor, and what I did not do

- The proposed section replaces the body of the Lean subsection (`sec:lean`) and Table 3 and adds one figure; the
  count "17 theorems" in the current text becomes 23. The Lean appendix could take one sentence on
  `voxel_potential`. `lean.tex` reuses `sec:lean`'s label, so it replaces the section, not adds one.
- I could not compile the LaTeX (no TeX in the cloud box); the section was written to the paper's
  macros (`\tagM`, `\tagD`, `\vr`) and checked by eye only. The figure was rendered and looked at.
- `cargo xtask quick` not run: no Rust touched.
- Not done: the divergence theorem for a polyhedron; face cancellation for `voxel_potential`;
  Σω = 4π inside; the Van Oosterom–Strackee formula itself; rounding of the *denominator* D and of
  forming vᵢ − p; the whole-kernel error bound (a sum over faces and edges).
- Ideas for `plan/IDEAS.md`: port `triple_error` to FloatLib or an IEEE model; bound the whole
  closed form's error, not one numerator; box-union face cancellation, then a polyhedron from
  voxels by taking a limit (a voxel body is a polyhedron).
