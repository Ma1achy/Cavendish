# Rods, sheets and polynomial density, for the polyhedral-gravity paper

Research note, 8 Dec 2026, for `docs/papers/polyhedral-gravity/` (owner's decision of 8 Dec to extend the paper). One of
several parallel parts; this one is **ELEMENTS**. The proposed paper text is
[`../papers/polyhedral-gravity/sections/elements.tex`](../papers/polyhedral-gravity/sections/elements.tex) (bibtex entries:
`sections/elements.bib`; figures and tables: `sections/elements/`). Scripts, data and figures:
[`paper-elements/`](paper-elements/). Pass criteria were committed before any measurement
([`criteria.md`](paper-elements/criteria.md), commit 0054180) and were amended only afterwards, in a dated section at its
end, never rewritten. Every number below is tagged **[measured]** (a run in this repository, the file named) or
**[derived]** (a calculation here or in the source cited). Nothing here has been submitted, uploaded or sent to anyone;
whether, where and with whom to publish is the owner's decision.

Unit roundoff `ε = 2⁻⁵³ = 1.11e-16`. Errors are relative unless said. `s` = the element's size (rod length `L`,
polygon diameter, tetrahedron: the largest distance of a corner from the centroid; the engine's `Faceted::size` is `2s`).

## Answer in brief

1. **The paper's stability result generalises, with a different exponent per element.** Written as sums of positive
   parts, the **rod** is flat (every digit at every distance), the **sheet** loses `ε R/s`, a **polyhedron** `ε (R/s)²`
   (the paper), and a polynomial density of degree `k` adds about `k` to the polyhedron's exponent. Measured: linear
   density `κ ≈ 2.8` (line-class edge functions) and `3.8` (vertex class); quadratic `κ ≈ 5.0` and `4.8`. [measured,
   `data/verdicts-density.md`]
2. **The far field of a polynomial density needs no closed form.** The multipole series with the *exact* moments of the
   density, by a positive-weight Gauss–Jacobi rule and the Legendre recurrence for `|d|ⁿPₙ`, is rounding-limited
   (`≤ 8e-16`) from `R/s ≈ 18` (order 10) or `5.6` (order 14) to `1e6` (it is good to `1e-10` from `R/s ≈ 6` and `3`; `data/table-density.md`), with truncation `≤ C (s/R)^{L+1}`, `C ≤ 8e-3`.
   Closed form below `R/s = 10`, series of order 10 above: worst `1.4e-14` (linear) and `6.1e-14` (quadratic) over
   `R/s = 1.1 … 1e6`. [measured, Python prototype]
3. **A gap exists for the engine's order-3 moments**: the series to third order reaches `1e-10` only at `R/s = 100`;
   the quadratic closed form is `1e-10` only to `R/s = 18`. Between, neither read is good. For linear density it just
   closes (closed form to 100). The engine's own switch (20 engine sizes = `R/s` 40) hands off to a series good to
   `8e-9 … 8e-10`. [measured]
4. **Measuring on and beside the elements found real defects in `rod.rs`, now fixed with guarding tests**: the sheet's
   potential on an edge or corner (NaN, or `−1687` for `3.07`); its normal attraction on its plane (0, π or 2π, neither
   limit nor mean); `1e-4` loss near a fan diagonal just above the sheet; and the rod's `g`, `T` losing `ε r/d` between
   the ends even for an axis rod (3–6e-9 at `d = 1e-8 L`). [measured]
5. **The engine's documented sheet law `ε (R/s)²` is an upper bound; the measured slope is 1** (error `9e-11` and
   `3e-10` for `U`, `g` at `1e6` diameters), so a sheet needs no hand-over in the spec's range. [measured]

## 1. Method

- **References.** `refs.py`, mpmath, 80 digits (50 for the sheet sweep: `sweep.py`), reading each f64 input exactly.
  - *Rod*: `U = ln((s+L)/(s−L))`; `g`, `T` by the closed forms, checked against `mp.diff` of `U` to `4e-83` and
    `7e-82` (`refs.selftest`).
  - *Sheet*: `U` by a **different reduction** from the engine's: the polygon is fanned from the foot of the point,
    each fan triangle's integral is `cross(a,b) ∫₀¹ dt/(√(|x(t)|²+h²) + |h|)`, a smooth positive integrand (no solid
    angle, no logarithm, no cancellation), by `mp.quad` with breakpoints at the nearest point of each edge line. `g` by
    the closed form, checked against the central difference of that `U` at 4 points to `7e-51`.
  - *Tetrahedron*: the divergence-theorem form of §3 at 140 digits, in two edge forms (textbook and line class) that
    agree to `5e-60` at 60 digits, and, independently, the f64 multipole series (agreement `3e-13` at `R/s = 3`, `3e-16`
    at 10 and 100). An independent 40-digit quadrature of the volume was **not** run (criteria amendment D1).
- **The engine, measured as built.** `crates/cav-core/examples/element_sweep.rs` (new) reads points on stdin and writes
  the kernels' values with `{:e}` (round-trip), so Python and Rust see the same f64. `sweep.py` builds points in mpmath,
  rounds once, and the reference is evaluated *at the rounded point*.
- **Points.** Rod: an axis rod (exact direction) and a generic one (`(0.1,0.2,0.3)→(0.7,−0.4,0.9)`), four families
  (broadside, beyond an end, across an end, generic direction) × 19 distances `1e-12 … 1e6` lengths, and the limit
  cases. Sheet: a 1 m square and an irregular tilted pentagon; above the centre, an edge midpoint and a corner, in the
  plane outside an edge, a generic direction (distances `1e-12 … 1e6` diameters) and on the sheet (centre, `1e-9` inside
  an edge, edge midpoint, corner). Tetrahedron: a scalene one off the origin, 12 directions × 27 distances
  `R/s = 1.1 … 1e6`, density `1 + b·x + ½ xᵀHx`.
- **Controls.** Rod: the textbook `ln` (`rod_potential_naive`), and `g` as `−2L(e₁+e₂)/D` written as the sum. Sheet: the
  triple-product numerator (the paper's control); the corner fan; the one-sided limit for the on-sheet value. Density:
  the textbook edge functions; the series with moments rounded to 8 digits; the uniform kernel (no gradient).

## 2. The rod

`U = λ ln((s+L)/(s−L)) = 2λL R_C(s², (s−L)(s+L))` (Werner & Scheeres 1997 eq. 7, written with Carlson 1995's `R_C`;
`rod.rs` header), with `s − L = (r₁−t₁) + (r₂−t₂)` and `r − t = d²/(r+t)`: a sum of positive numbers.

| rod | `U` | `g` | `T` | textbook `ln` (`U`) |
|---|---|---|---|---|
| exact direction, `1e-12 … 1e6 L` | `4.4e-16` | `5.1e-16` | `7.1e-16` | `2.8e-3` (beside), `3.8e-11` (at `1e6 L`) |
| rounded direction, error `/ ε·max(1, r/d)` | `3.3` | `4.6` | `7.1` | — |

[measured, `data/tables-elements.md`, `data/verdicts-elements.md`: R1 and R2 pass at `0.25 … 0.44` of the bound]

- **Criteria**: R1 (axis rod, `16 ε`) and R2 (generic, `16 ε·max(1,r/d)`, `r` the nearer end's distance) **pass**. R3
  (the control must fail) **fails as written** (the far number, `1e-10`, was derived wrongly; measured `3.8e-11`); the
  control still exceeds the engine's bound by `2e5`, and the Rust test uses `1e-12`, written in the criteria's
  amendments.
- **Defect 1 (fixed).** `g` and `T` lost `ε r/d` between the ends *even for an axis rod* (`g` `3e-9`, `T` `6e-9` at `d = 1e-8 L`
  before the fix) because `e₁ + e₂` adds two unit vectors whose components along the rod nearly cancel (to `d²/r²`).
  Fix: `t/r = ±(1 − d²/(r(r+|t|)))`, so with both `t ≥ 0` the difference is the difference of the small parts.
  [derived; measured before and after]
- **Defect 2 (fixed).** The part of the point across the rod was taken from end `A` always: beyond end `B` the rounding
  was `ε r_A / d`, not `ε r_near / d`. Now from the nearer end (`P − A` and `P − B` differ by `L û`, so either gives the
  same `ρ`, but the rounding of a subtraction is relative to its result). `g` error beyond/across the end at `1e-12 L`:
  `7e-5 → 5e-16`. [measured]
- **On the rod** (R4): the potential is infinite. `rod_potential` returns `4.87e19` (the step limit of `R_C(x, 0)`, a
  finite wrong number) on the segment and NaN at an end. Now documented; `rod_potential_or_infinite` returns `None`
  there. The engine's behaviour is not changed beyond the doc. [measured]
- The remaining `ε r/d` for a rounded direction is input conditioning: the point is rounded, the line through rounded
  ends passes `ε r` from it. It would need error-free subtraction of the coordinates (an idea, not done).

## 3. The sheet

`U = σ[Σ_e (n_e·r_e) L_e − hω]` (eq. 8), `ω` by van Oosterom–Strackee with the numerator `h·2A` from the triangle's own
corners.

| sheet | `U` | `g` | control |
|---|---|---|---|
| within one diameter, and on it | `9.6e-16` | `1.0e-13` (beside an edge: `ε r/d`) | corner fan `2.5e-5` |
| `1e6` diameters | `8.9e-11` | `3.1e-10` | triple product `2.5e-5` |

[measured] Fitted slope `1e2 … 1e5` diameters: `U` 1.27 (square) and 0.76 (pentagon), `g` 1.02 and 1.01; the triple-product
control 2.05 and 1.65. The bound `100 ε (R/s)²` holds at every point.

- **Criteria**: S2's bound passes; its slope part ("2.0 ± 0.3") fails *in the helpful direction*. S3's ratio part
  (control ≥ 10× worse at `1e3`: 105–495×) passes, its absolute part (> `1e-6` at `1e5`) fails (`3e-8`); S1 passes for `U`
  everywhere and for `g` except beside a tilted edge, where it follows `ε r/d` (amendments in `criteria.md`).
- **Defect 3 (fixed): edge or corner.** The edge term is `(n_e·r_e) L_e` with `n_e·r_e → 0` and `L_e → ∞`. `rod_potential`
  on the segment returns `4.87e19`; times a rounding `1e-17` it gave `−1687` for the true `3.07` at a pentagon's
  edge midpoint, NaN at a corner. Now a term whose logarithm is infinite is left out (as `Faceted` does): `U` within
  `5e-16` there. [measured]
- **Defect 4 (fixed): on the plane.** `ω = atan2(h·2A, den)` at `h = 0` is 0 or ±π by the sign of `den` and of the zero, so the
  normal attraction on the sheet was 0, π or 2π in size. Now `|h| ≤ 8ε(|p|+s)` ⇒ `ω = 0`: the mean of the two limits, as
  `Faceted` does. [measured]
- **Defect 5 (fixed): near the plane.** The corner fan's diagonals pass through the sheet; beside one the arctangent's
  denominator cancels to `h/s` of its terms: `2.5e-5` (straight above a square's centre) and `7e-5` (a generic direction)
  at `1e-12` of a diameter, (`7e-5` in the figure). Within `0.25 s` of the plane the angle is summed from the point's
  foot (a fan with no diagonal near the point); farther, the corner fan's numerator has no cancellation (the foot fan's
  would, by `R/s`). `g` there is now `≤ 2e-15`. [measured]
- **Why slope 1, not 2** [derived, not proven]: the paper's polyhedron has a second sum over faces whose terms of size
  `s²/R` cancel to `s³/R²`; a sheet has no second sum. The measured `ε R/s` is from `n_e·r_e` formed from vectors of length
  `R`. I did not prove the exponent; the fits are over two polygons.

## 4. Polynomial density

### 4.1 The closed form and why it loses `κ = 2 + k`

`ρ(x) = ρ_P + g·r + ½ rᵀH r` about the field point `P`; `U = ρ_P I + g·W + ½ H:Q` with `I = ∫1/r`, `W = ∫r⃗/r`,
`Q = ∫r⃗r⃗ᵀ/r`. For linear density this is Holstein 2003's split and the engine's `field_linear`. The reductions are
mine to the extent that I derived the quadratic one; they are checked, not assumed (§1):

```
I = ½ Σ_f h_f F_f      W = Σ_f n_f G_f
Q_ij = Σ_f n_fj [ h_f n_fi G_f + ⅓ Σ_e ν_ei K_e ] − δ_ij ¼ Σ_f h_f G_f
F_f = Σ_e (ν_e·r_e) L_e − |h_f| Ω_f     G_f = ⅓ [ Σ_e (ν_e·r_e) J_e + h_f² F_f ]
L_e = ∫_e 1/r    J_e = ∫_e r = ½[t_b b − t_a a + r₀² L_e]    K_e = ∫_e r³ = ¼(t_b b³ − t_a a³) + ¾ r₀² J_e
```

from `∇·(r⃗/r) = 2/r`, `∇r = r⃗/r`, `∂_j(r_i r) = δ_ij r + r_i r_j/r`, `∇·(r⃗ r) = 4r`, and in the face's plane
`∇_ξ·(ξ r) = 3r − h²/r`, `∇_ξ r³ = 3 r ξ`. [derived]

*Why a loss:* a degree-`k` monomial's integral is `O(R^{k−1} s³)` while the sum is `O(ρ̄V/R)`, so the split multiplies
the uniform pieces' rounding by `(R/s)^k`. [derived; Holstein 2003 p. 164 says the same in words, via `s6-density-and-skinning.md` §1.2]

**Measured** (12 directions, `R/s` 10 … 1e3 where the error is in `1e-13 … 1`; `data/verdicts-density.md`), median (range):

| form | linear | quadratic |
|---|---|---|
| vertex class (textbook `ln(t+r)`, `r₀² = r² − t²`, triple-product `Ω`) | 3.84 (3.58–4.19) | 4.82 (4.39–5.40) |
| line class (`artanh`, `r₀` from a cross product, `h·2A`, positive-part `J_e`) | 2.80 (2.39–3.41) | 4.97 (4.69–5.29) |
| engine `field_linear` (Rust), `U` | 2.98 (2.65–3.24) | — |

Prediction `κ = 2 + k` (line) and `3 + k` (vertex): linear 3 and 4, quadratic 4 and 5. Four of five agree. The line-class
*quadratic* is 5, not 4: `K_e` has no positive-part form here (`t_b b³ − t_a a³` is a difference), so it behaves as vertex class. A
stabilised `K_e` is the natural next step and is **not tested**. (Criterion D3: all fits in `[2, 6]`.)

| `R/s` | linear textbook | linear line | engine (Rust) | quad. textbook | quad. line | series `L=3` (quad.) | series `L=10` (quad.) |
|---|---|---|---|---|---|---|---|
| 10 | 9.0e-13 | 1.8e-13 | 1.6e-13 | 2.8e-12 | 6.7e-13 | 8.3e-7 | 3.8e-15 |
| 100 | 1.0e-8 | 9.4e-11 | 2.2e-10 | 1.8e-7 | 7.6e-8 | 8.3e-11 | 3.3e-16 |
| 1e3 | 4.7e-5 | 1.9e-7 | 1.1e-7 | 1.0e-2 | 6.4e-3 | 8.2e-15 | 3.5e-16 |
| 1e4 | 0.88 | 2.3e-4 | 1.9e-4 | 1.3e3 | 6.6e2 | 1.3e-16 | 1.7e-16 |
| 1e6 | 8.9e7 | 1.4e2 | — | 1.8e13 | 6.4e12 | 2.1e-16 | 2.1e-16 |

(the full table is `data/table-density.md`; the engine's column is `data/engine_linear.json`, worst over the 12 directions).
The engine keeps `1e-9` in `U` to `R/s = 178` and in `g` to 100 (grid of 4 per decade), against its constant
`LINEAR_EXACT_WITHIN = 20` engine sizes = 40: conservative by about 2–4 on this tetrahedron (D2 passes: the Python port
and the engine agree to `2.4e-14` at `R/s ≤ 5.6`).

### 4.2 The stable far field

`1/|x − P| = Σₙ |d|ⁿ Pₙ(d̂·û) / R^{n+1}`, `d = x − c`, converging for `R > s`. So
`U = Σ_{n ≤ L} R^{−(n+1)} ∫ ρ Πₙ dV + tail`, `Πₙ = |d|ⁿPₙ`, with `nΠₙ = (2n−1)(d·û)Π_{n−1} − (n−1)|d|²Π_{n−2}`. The
integral of a polynomial of degree `n + k` is exact by the conical-product Gauss–Jacobi rule (`m` points per axis,
`2m − 1` exact, **positive weights**), `Πₙ` at each node by the recurrence. [derived] Every term is bounded by
`M sⁿ/R^{n+1}`, `M = ∫|ρ|`, so there is no cancellation beyond the Legendre signs and the rounding is `≈ ε M/R` at every
distance; the tail is `≤ (M/R)(s/R)^{L+1}/(1 − s/R)`. [derived]

**Measured** (D4): `error ≤ C (s/R)^{L+1} + 8ε` with `C = 8.2e-3 (L=3), 1.7e-3 (6), 5.3e-4 (10), 3.5e-4 (14)` [fitted max over all
points; need ≤ 10: pass], the moments of a tetrahedron being concentrated inside the `s`-sphere. Floor `6.7e-16` (linear) and
`7.8e-16` (quadratic) from `R/s = 18` (`L=10`) or 5.6 (`L=14`) to `1e6`. **Control**: moments rounded to 8 digits give
`1.4e-9` at `R/s = 1e3`, `L=10` (exact: `7.6e-16`), so the bound sees a wrong moment.

**The hand-over** (D5): line-class closed form below `R/s = 10`, `L = 10` series above, worst `1.4e-14` (linear), `6.1e-14`
(quadratic) over `1.1 … 1e6`; with `L = 14`, switch at 5.6: `7e-15` and `8.8e-15`; with `L = 6`, switch at 31.6: `9.4e-13`
and `1.0e-11`. [measured, a single `X` per row, not per point]

**The gap** (first `R/s` from which the series stays `≤` the target; and the last the closed form holds):

| target | closed form, line | closed, textbook | series `L=3` | `L=6` | `L=10` | `L=14` |
|---|---|---|---|---|---|---|
| linear `1e-9` | to 178 | to 32 | from 56 | 10 | 5.6 | 3.2 |
| linear `1e-10` | to 100 | to 32 | from 100 | 18 | 5.6 | 3.2 |
| quadratic `1e-9` | to 32 | to 32 | from 56 | 10 | 5.6 | 3.2 |
| quadratic `1e-10` | to 18 | to 18 | from 100 | 18 | 5.6 | 3.2 |

A series of order 3 (what `Moments` holds) leaves a window at 18–100 for quadratic density where nothing is `1e-10`; order 6
closes it, order 10 with room. The series is **not in the engine**: it is a Python prototype (`density_far.py`). Its
natural home is the graded-body far read in `cav-sim`; whether to build it is the owner's call (§7).

## 5. What the code now does, and the tests

Changed (all in `crates/cav-core/src/analytic/rod.rs`, doc header updated to the measured laws):

- `Polygon` stores its `size`; `sheet_parts` leaves out an edge whose logarithm is infinite, sets `ω = 0` within
  `8ε(|p|+size)` of the plane, and sums the angle from the point's foot within `0.25 size` of the plane.
- `rod_terms` forms `e₁ + e₂` (`RodTerms::w`) from its small parts and the across-rod part from the nearer end.
- New `rod_potential_or_infinite`; `rod_potential`'s doc says what it returns on the segment.
- New example `crates/cav-core/examples/element_sweep.rs`.

New tests: `crates/cav-core/tests/paper_elements.rs` (11 tests), fixtures `tests/fixtures/elements.txt` (175 records, written by
`make_fixtures.py`, FNV-1a pinned: a hand edit fails `the_fixture_file_is_the_one_the_script_wrote`). **Mutation check**: with the
original `rod.rs` and a stub for `rod_potential_or_infinite`, **7 of 11 fail** (on-rod, which fails only through the stub; edge/corner, fan diagonal, on-plane mean, the
rod's `g`, the rod's flatness, the sheet's beside/far test); the other four test the textbook controls, the fixture hash and the linear
kernel, which were not changed. Each property has a control arm (the textbook `ln`; the unit-vector sum; the one-sided limit;
the corner fan; the uniform kernel). Existing analytic tests (21) pass.

`cargo test -p cav-core`: **3 failures, all pre-existing** (they fail identically on `a70b46d`, the base, without my changes):
`polyhedral::linear::tests::the_linear_kernel_s_far_slope`, `voxel::cut::tests::validation_c3b_s_far_cells_are_within_their_terms`,
`validation_c3b_s_ledger_is_not_vacuous` (the platform's `sin`/`cos`, a stale fixture). Left alone, as instructed. `cargo test -p cav-sim` (it uses `Rod` and `Sheet`): 452 pass, **2 fail, both also failing on `origin/main`**
(`dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`: scene-file bytes).
`cargo clippy -p cav-core -p cav-sim -p cav-validate -p cav-plot --all-targets -- -D warnings` and `cargo fmt` are clean.
`cargo xtask quick` **cannot finish on this Linux box and failed before my change too**: pyright reports 4 errors in
`python/tests/test_figures.py` (numpy `ArrayLike` stubs; a file I did not touch) and `cav-app` does not compile (`winit`
"platform not supported", the workspace targets Windows). Its fmt, style-check (182 files) and the Rust clippy of every other crate pass.

**For the coordinator (owner's PC):** none of this touches the GPU. No gpu-tier test, demo or picture is needed for this part.
`cargo xtask oracle` and `validate --report` were not run here (no GPU, and the brief says not to run those tiers); the sheet/rod
analytic validation case `analytic.bodies` (`validation_analytic_bodies_are_their_closed_forms`) passes on the CPU.

## 6. Citations (checked against Crossref, 8 Dec 2026)

| Source | Where used | Check |
|---|---|---|
| Werner & Scheeres 1997, *Celest. Mech. Dyn. Astron.* 65, 313–344, 10.1007/BF00053511 | rod (eq. 7), sheet (eq. 8) | in the paper's `refs.bib`; title, authors, volume, pages, year match Crossref. **Equation numbers are those the repository's `rod.rs` states; I did not re-read the paper.** |
| Carlson 1995, *Numer. Algorithms* 10, 13–26, 10.1007/BF02198293 | `R_C` (eq. 71) | matches Crossref. **Equation number from `rod.rs`'s header; not re-read.** |
| Holstein 2003, *Geophysics* 68(1), 157–167, 10.1190/1.1543203 | linear-density split, `κ` classes | matches (Crossref's date is the 2002 online date; the volume is 2003). **Second-hand through `s6-density-and-skinning.md` §1.2, which read it whole.** |
| Ren et al. 2018, *Surv. Geophys.* 39, 901–935, 10.1007/s10712-018-9467-1 | higher-order closed forms | matches; second-hand via the S6 note |
| D'Urso & Trotta 2017, *Surv. Geophys.* 38, 781–832, 10.1007/s10712-017-9411-9 | polynomial density | matches; second-hand via the S6 note |
| Pohánka 1998, *Geophys. Prospect.* 46, 391–404, 10.1046/j.1365-2478.1998.960335.x | edge-length form (in the bib file; not cited in the section text) | matches |
| D'Urso 2014, *Celest. Mech. Dyn. Astron.* 120, 349–372, 10.1007/s10569-014-9578-z | linear density (bib only) | matches; **a different paper from `durso2014` already in `refs.bib` (J. Geodesy 88, 13–29)** |
| Zhang & Jiang 2017, *Geophys. J. Int.* 210, 1176–1190, 10.1093/gji/ggx230 | f64 breakdown distances (bib only) | matches |
| Holstein & Ketteridge 1996; Holstein et al. 1999; van Oosterom & Strackee 1983 | as in the paper | already in `refs.bib`; not re-checked here |

I read none of the density sources myself; the exponent classes (`2+k`, `3+k`) are the S6 note's reading of Holstein, tested here. No
claim in the section rests on a page I have not seen, except those marked second-hand above.

## 7. Not verified, and calls worth a second look

- **One tetrahedron, 12 directions per density order.** The constants (the fitted `κ`, `C`) depend on shape; the exponents
  agreed with the prediction in four of five cases but the sample is one body. A cube and a sliver would be the next two.
- **The quadratic closed form is a Python port**, not the engine; there is no quadratic kernel in the engine.
- **A line-class `K_e`** (to bring the quadratic to `κ = 4`) is a prediction, not tested. Cubic density and the gradient tensor
  of the quadratic closed form are not measured.
- **The series is a prototype.** To use it for a graded body's far read it needs: the moments by the engine's own tetrahedron
  moments rather than a Gauss–Jacobi rule per call, the order and the switch chosen per body (`L = 10`, `R/s = 10` is the
  measured pair), and a test beside the existing `LINEAR_EXACT_WITHIN` ones. I did not touch `cav-sim`'s `exact.rs`.
- **Sheet slope 1** is measured on two polygons; the exponent is not proved.
- **The engine's third-order moments** are the order-3 series *in effect*; I did not read the far-read code path in `cav-sim` to
  confirm that it uses `Moments` alone for a graded body, so the 'gap' is the gap of the order-3 series, not a measured fact about the
  engine's far read.
- **Behaviour change.** The sheet now returns 0 for the normal attraction on its plane (it returned 0, π or 2π in size) and a finite
  `U` on an edge or corner (it returned NaN or a wrong value). Anything that relied on the old values would be relying on defects;
  the existing analytic tests pass. The engine's `Sheet` reports the Hessian by jets through `sheet_parts`, which now has the on-plane
  rule: on the plane the jet derivative of `hω` is zero, not the one-sided value. Worth a look by whoever owns `Sheet::field`.
- **For George / the owner:** nothing about the instrument is assumed here. Ideas not done (for `plan/IDEAS.md`, which I did not edit): error-free
  subtraction of the point from the rod's ends (removes `ε r/d`); a line-class `K_e`; the series in the engine; a `1e-30` independent
  quadrature for D1.

## Files

`docs/research/paper-elements/`: `criteria.md` (with amendments), `refs.py`, `sweep.py`, `analyse_elements.py`, `density_far.py`,
`engine_linear.py`, `analyse_density.py`, `make_fixtures.py`, `make_section_assets.py`; `data/` (`rod.json`, `sheet.json`, `density.json`,
`engine_linear.json`, `tables-elements.md`, `verdicts-elements.md`, `verdicts-density.md`, `table-density.md`); `figures/` (`rod.pdf`,
`sheet.pdf`, `density.pdf`). Run in this order, from that directory, with `python3 -I`: `sweep.py`, `analyse_elements.py`,
`density_far.py`, `engine_linear.py`, `analyse_density.py`, `make_fixtures.py`, `make_section_assets.py`, after
`cargo build -p cav-core --release --example element_sweep`. They need numpy, scipy, matplotlib and mpmath.
