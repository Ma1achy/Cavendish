# Analytic bodies by exact 1-D integrals: the ellipsoid, sheets, rods, rings, and solids of revolution

Research note, 2 Dec 2026, for TASK-S29-02 (`plan/tasks.yaml`), to be read before TASK-S5-07
(analytic bodies) and TASK-S6-06 (shapes from profiles) are built. The slice brief is
[`docs/slices/S29.md`](../slices/S29.md) §2 ("Shapes from profiles", "Analytic bodies") and §3 rows
B1–B3. Scripts and numbers: [`s29-analytic-bodies/`](s29-analytic-bodies/) (standard-library
Python: `carlson.py`, `jets.py`, `kernels.py`, `reference.py`, `bench.py`, `results.json`).

Convention throughout, as [`paper-benchmarks/common.py`](paper-benchmarks/common.py): G = 1,
density 1, `U = ∫dm/r` (positive), `g = ∇U` (points at the mass), `T = ∇∇U`, body frame, metres. The
read needs only `U` (the `Source` trait takes `V(upper) − V(lower)`, `crates/cav-core/src/forward.rs`);
`g` is for the Probe (`crates/cav-sim/src/probe.rs`) and `T` for the Laplace oracle.

## Summary

- **Four special functions do all of it.** `R_F`, `R_D` and `R_C` by Carlson's duplication, and
  the AGM. Each is + − × ÷ √ only, so the S29 portability criterion holds, and no new label joins
  `THROUGH_LIBM`. The logarithm and arctangent go through `R_C` (Carlson 1995 eqs (69)–(71)).
  Measured: within 1.5 ulp of 50 digits on Carlson's own check values.
- **Closed forms, flat rounding** (relative error ε of `U` at every distance from 1e-9 of the
  surface to 1e6 sizes; measured ≤ 4.7e-16):
  - the ellipsoid by Kellogg's integral in `R_F`, `R_D`, with `λ` from a monotone Newton;
  - the ring as Gauss's `m/M(r₁, r₂)`;
  - the rod as `2λL R_C(s², (s−L)(s+L))`, with `s − L` formed without cancellation. The textbook
    `ln` form, the control, loses every digit 1e-10 from the rod and 5.6e-11 at 1e6 lengths.
- **Closed form, growing rounding:** polygon and rectangle sheets by Werner & Scheeres eq. (8), one
  face of the polyhedral form. Its error grows as ε(R/s)², like `Faceted`'s, so it hands over to
  moments the same way.
- **1-D integrals of the ring kernel:**
  - the disc and annulus as rings over the radius (a positive sum, flat rounding);
  - every solid of revolution (cylinder, cone, torus, and S6-06's `Revolve` of any profile) by the
    divergence theorem, which leaves one integral along the profile of `J₀ = 4R_F(0, r₁², r₂²)` and
    `J₁` (two `R_D`).
  - Gauss–Legendre order 12 on panels graded toward the nearest profile point, no panel longer than
    a quarter of its piece. Measured ≤ 1.4e-15 at every point tried, near, on the axis, inside, and
    against Na et al.'s published cylinder table. Order 6, the control, misses by 1e-10 to 1e-13.
  - Rounding grows as `ΔU ≈ 16ε(R/s)^0.7·R/G`.
- **g and T** come from the same code run on second-order jets, with no new formula per body.
  Laplace and Poisson hold to ≤ 1.4e-15 |T| near.
- **Far away**, the exact moments are rationals × π for the named bodies, and exact Gauss sums of the
  profile for revolved ones. They go through S5's octupole summary with `A_l = M e^l`, switched by
  ExactBody's rule extended with "or the moments' bound is below 1e-12 of the difference".
- **Extrude a polygon** is already exact (`Faceted`). Revolve reduces to §3.6. Partial revolve,
  extruded curves and sweeps stay voxelised in S29 (§3.7).
- **What is missing:** the Rust costs (estimated 40 ns for the ring, 0.4 µs for the ellipsoid, 25–200
  µs for a revolved read near, against 55 ns a triangle for `Faceted`), and the disc and cylinder
  closed forms of Lass & Blitzer, Fukushima and Nabighian, which were not read (§7).

## References read

- Carlson, B. C. (1995) "Numerical computation of real or complex elliptic integrals", *Numer.
  Algorithms* 10, 13–26, [doi:10.1007/BF02198293](https://doi.org/10.1007/BF02198293); read as
  [arXiv:math/9409227](https://arxiv.org/abs/math/9409227), whose page numbers are cited.
- DLMF, [§19.16](https://dlmf.nist.gov/19.16), [§19.18](https://dlmf.nist.gov/19.18),
  [§19.23](https://dlmf.nist.gov/19.23), [§19.33](https://dlmf.nist.gov/19.33),
  [§19.36](https://dlmf.nist.gov/19.36).
- Kellogg, O. D. (1929) *Foundations of Potential Theory*, Springer, Berlin; read in the
  [Internet Archive scan](https://archive.org/details/foundationsofpot037624mbp) (pages as printed).
- Werner, R. A. & Scheeres, D. J. (1997) "Exterior gravitation of a polyhedron…", *Celest. Mech.
  Dyn. Astron.* 65, 313–344, [doi:10.1007/BF00053511](https://doi.org/10.1007/BF00053511) (owner's
  library, folder 01).
- Na, S.-H. et al. (2015) "Calculation of gravity due to a vertical cylinder using a spherical
  harmonic series and numerical integration", *Exploration Geophysics*,
  [doi:10.1071/EG14123](https://doi.org/10.1071/EG14123) (owner's library, folder 01).
- Bannikova, E. Yu., Vakulik, V. G. & Shulga, V. M. (2011) "Gravitational potential of a homogeneous
  circular torus: new approach", *MNRAS* 411, 557, [arXiv:1009.4324](https://arxiv.org/abs/1009.4324).
- Trefethen, L. N. (2008) "Is Gauss quadrature better than Clenshaw–Curtis?", *SIAM Review* 50,
  67–87, [doi:10.1137/060659831](https://doi.org/10.1137/060659831).
- Murray, Z. (2025) "Closed form expressions for the potentials and accelerations of generalized
  ring models", [arXiv:2512.16618](https://arxiv.org/abs/2512.16618) (equations (7)–(8) and
  validation only).

## 1. Criteria, written before measuring

These are this note's own pass marks for the measurements in §4 (the slice's marks are B2 and B3 of
S29 §3, which this note does not move):

- **C1** Carlson's own check values ([Carlson 1995](https://doi.org/10.1007/BF02198293), arXiv
  preprint pp. 12–13): every real one within 4 ulp of his 14 digits.
- **C2** A closed form (ellipsoid, ring, rod, polygon sheet) within 1e-14 relative of a 50-digit
  reference in `U` and `g`, at every point tried: near (to 1e-9 of the surface), on the axis, and to
  1e6 body sizes.
- **C3** A 1-D integral (disc, revolved solids) within 1e-13 relative at order 12, near and far; the
  same rule at half the order misses by at least 100 times as much somewhere (the control arm).
- **C4** Laplace outside and Poisson inside: `|tr T + 4π[inside]| ≤ 1e-12 |T|`.
- **C5** The naive rod formula (the control) misses C2 far away.
- **C6** Rounding class: the error of `U` stays flat with distance for the closed forms; for the
  divergence-theorem integrals it grows, and the power of `R/s` is measured.

## 2. The special functions, kept portable

Everything below is built from four functions, each a loop of + − × ÷ √ that IEEE 754 rounds
correctly on every platform, so native and wasm give the same bits when the order of operations is
fixed and no `mul_add` is contracted (the S29 rule, §3 row L5):

| function | definition | algorithm | source |
|---|---|---|---|
| `R_F(x,y,z)` | ½∫₀^∞ dt/√((t+x)(t+y)(t+z)) | duplication, then a degree-5 series | Carlson 1995 eq. (1) p. 2; eqs (9)–(14) pp. 5–6 |
| `R_D(x,y,z)` | (3/2)∫₀^∞ dt/(√((t+x)(t+y)) (t+z)^{3/2}) | duplication with a running sum | eq. (4) p. 3; eqs (35)–(41) p. 10 |
| `R_C(x,y)` | R_F(x,y,y) | duplication, a degree-7 series in one variable | eq. (3) p. 3; eqs (16)–(20) p. 7 |
| `M(x,y)` | the arithmetic–geometric mean | `x' = (x+y)/2, y' = √(xy)` | eqs (43)–(45) p. 11: `R_F(x,y,0) = π/(x_n + y_n)` |

- **Duplication** reduces the spread of the arguments by 4 a step and the truncation error by
  4⁶ = 4096 (Carlson 1995 p. 2). The stopping rule `4⁻ⁿQ < |A_n|` with `Q = (3r)^{-1/6} max|A₀ − x|`
  (eq. (9)) gives relative error below `r` (eq. (14)); Carlson assumes `r` above the machine
  precision so that rounding is negligible against truncation (p. 6). DLMF §19.36(i) gives longer
  series (19.36.1–2) that save a step.
- **The complete case is the slow one** (Carlson 1995 p. 2; DLMF §19.36(i)). Measured for
  `R_F(0, y, 1)`: 5 duplication steps at `y = 1`, 9 at `y = 1e-16` (each three square roots), against
  0 to 7 AGM steps (one square root each), both to 1e-16 (§4.1). So the AGM is the tool for
  `R_F(0,y,z)`, and duplication for `R_D`.
- **`R_G` is not computed by its own series.** DLMF §19.36(i): because of cancellation, compute it
  from `R_F` and `R_D` (Carlson 1995 eq. (7) p. 3). Nothing below needs it.
- **Elementary functions through `R_C`:** `ln(x/y) = (x−y) R_C(((x+y)/2)², xy)`,
  `arctan(x/y) = x R_C(y², y²+x²)`, `artanh(x/y) = x R_C(y², y²−x²)` (Carlson 1995 eqs (69)–(71)
  p. 15). The rod's logarithm and the sheet's solid angle use these, so no new kernel adds a label
  to `THROUGH_LIBM` ([S17](../slices/S17.md) R2).
- **Derivatives:** `∂R_F/∂z = −R_D(x,y,z)/6` (DLMF 19.18.1, by symmetry for any argument), and the
  complete integrals over a quarter period, with `y, z > 0` (DLMF 19.23.1, 19.23.3):
  `∫₀^{π/2} dθ/√(y cos²θ + z sin²θ) = R_F(0,y,z)`,
  `∫₀^{π/2} sin²θ dθ/(y cos²θ + z sin²θ)^{3/2} = R_D(0,y,z)/3`.

**Derivatives in general: jets.** Every kernel here is a program of + − × ÷ √. Run on a
second-order forward-mode number (value, gradient, Hessian in the three coordinates of the field
point: [`jets.py`](s29-analytic-bodies/jets.py)), the same code returns `U`, `g` and `T` of the very
function it computes, with no new formula per body; the duplication and AGM stopping rules follow
the value. That is the recommended route to `T` for every body, and to `g` where no shorter closed
form is given below (§4 checks it against closed forms and 50-digit differences). Cost: 43 times a
plain evaluation for `U, g, T` in CPython (§4.8). The Hessian's 6 entries make about 10–20 times
likely in Rust, an estimate. The read never pays it.

## 3. The bodies

### 3.1 Ring (radius a, mass m, in the plane z = 0)

- **U, closed.** With `r₁, r₂` the least and greatest distances from the point to the ring,
  `r₁² = (ρ−a)² + z²`, `r₂² = (ρ+a)² + z²`:
  `U = m / M(r₁, r₂)`, Gauss's result as Kellogg gives it (Kellogg 1929, §III.4 pp. 58–61, eq. (8):
  the potential is unchanged when `p, q` are replaced by their arithmetic and geometric means). It
  is `U = (2m/π) R_F(0, r₁², r₂²)` (Carlson 1995 eq. (45)), the usual `(2m/π) K(k)/r₂` with
  `k² = 4aρ/r₂²` (Bannikova et al. 2011 eqs (1)–(3) p. 2; Murray 2025 eq. (7)) made homogeneous. The
  homogeneous form never forms `1 − k²` (it is `r₁²/r₂²`), so nothing cancels near the ring.
- **g, closed.** By the chain rule on `R_F(0, r₁², r₂²)` with DLMF 19.18.1:
  `g_ρ = −(2m/3π) [D₁(ρ−a) + D₂(ρ+a)]`, `g_z = −(2m/3π) z (D₁ + D₂)`,
  `D₁ = R_D(0, r₂², r₁²)`, `D₂ = R_D(0, r₁², r₂²)`. Far away `D₁ ≈ D₂ ≈ 3π/(4r³)` (Carlson 1995 eq.
  (48)) and `g → −m x/r³`. Near the axis the `a` terms cancel to an absolute error of
  `ε a D ≈ ε|g|`; `g_ρ` is set to 0 on the axis.
- **T:** by jets through `U = (2m/π)R_F(0, r₁², r₂²)` (§2), checked by Laplace.
- **Stability.** Near the ring `r₁ → 0` and `U ~ (m/πr₂) ln(8r₂/r₁)`; the AGM and duplication both
  stay relative-accurate (§4.2). Far away both arguments agree and the AGM stops in one or two steps.
- **Rounding class:** flat (relative ε at every distance; §4.7).
- **Moments:** `M = m`, `S_xx = S_yy = m a²/2`, `S_zz = 0`, third moments 0, reach `a`.

### 3.2 Rod (segment A–B of length L, line density λ)

- **U, closed.** `U = λ ln((r₁+r₂+L)/(r₁+r₂−L))` (Werner & Scheeres 1997 eq. (7) p. 321; Kellogg
  1929 §III.3 Ex. 1 p. 56, whose equipotentials are the prolate spheroids with foci at the ends).
  Written `U = 2λL R_C(s², (s−L)(s+L))`, `s = r₁ + r₂` (Carlson 1995 eq. (71): it is
  `2λ artanh(L/s)`), with `s − L = (r₁ − t₁) + (r₂ − t₂)`, `t₁ = (P−A)·û` and `t₂ = (B−P)·û` the
  signed projections, and `r − t = d²/(r + t)` when `t ≥ 0`, `d` the distance from the line (taken
  from the cross product, not as `r² − t²`). Every term is then a sum of positive numbers.
- **g, closed.** `∇s = e₁ + e₂` (the unit vectors from the ends to P), so
  `g = −2λL (e₁ + e₂) / ((s−L)(s+L))`. Kellogg's geometric-mean form for points on the line
  (Kellogg 1929 pp. 4–5) is its special case.
- **T, closed.** With `D = (s−L)(s+L)`, `w = e₁ + e₂`:
  `T = 4λLs/D² · w wᵀ − (2λL/D) Σᵢ (I − eᵢeᵢᵀ)/rᵢ`.
- **Why the rewrite matters.** As written, `(s+L)/(s−L) → 1` far away and the logarithm of a number
  near 1 loses `ε s/L`; near the rod `s − L` is a difference of nearly equal numbers. The rewritten
  form is flat in both (§4.4: the naive form is the control).
- **Moments:** `M = λL`, `S_uu = M L²/12` along the rod, third 0, reach `L/2`.

### 3.3 Sheets: rectangle and polygon (surface density σ)

- **U, closed.** For a planar polygon with unit normal `n` (vertices anticlockwise about it),
  outward in-plane edge normals `n_e`, `r_e` from the point to any point of edge `e`, `h = n·(V₀−P)`
  and `ω` the signed solid angle (sign of `h`):
  `U = σ [Σ_e (n_e·r_e) L_e − h ω]` (Werner & Scheeres 1997 eq. (8) p. 321, from Green's theorem,
  eq. (3) p. 319), `L_e` the edge's rod potential (§3.2, per unit density). `ω` per fan triangle by
  van Oosterom–Strackee, `tan(ω/2) = r₁·(r₂×r₃)/(r₁r₂r₃ + r₁ r₂·r₃ + r₂ r₃·r₁ + r₃ r₁·r₂)`
  (Werner & Scheeres eq. (27) p. 333), its `atan2` through `R_C` (§2). This is one face of the
  polyhedral form `cav_core::polyhedral::Faceted` already uses; the rectangle is its four-edge case.
- **g, closed.** `g = σ [ω n − Σ_e n_e L_e]`: the normal part is the solid angle (Kellogg 1929 §I.6
  Ex. 2 p. 12: the normal attraction of a plane lamina is the density times the solid angle), the in-plane
  part the edge rods by Green's theorem.
- **T, closed.** `T = σ [n (∇ω)ᵀ − Σ_e n_e (∇L_e)ᵀ]`, `∇L_e` the rod's `g` (§3.2) and
  `∇ω = Σ_e (r_a × r_b)(r_a + r_b)/(r_a r_b (r_a r_b + r_a·r_b))`, the loop's Biot–Savart sum
  (checked against differences in §4.5).
- **The jump.** `g_n(+0) − g_n(−0) = −4πσ` through the sheet (Kellogg 1929 p. 11 and §III.3 Ex. 4 c) p. 56):
  an exact identity and a cheap test.
- **Moments:** fan triangles, `∫_T x xᵀ dA = (A/12)(Σ_k v_k v_kᵀ + s sᵀ)`, `s = Σ_k v_k`, the 2-D
  analogue of the Dirichlet moments `Faceted::moments` uses; reach the farthest vertex.

### 3.4 Disc and annulus sheets

- **U as a 1-D integral of rings:** `U = σ ∫_{a₀}^{a₁} s J₀(s) ds`, `J₀ = ∫₀^{2π} dφ/r =
  4R_F(0, r₁², r₂²)` the ring kernel of §3.1 for a ring of radius `s`. The integrand is positive,
  so the sum does not cancel. Its only singularity is the ring through the point's foot,
  `s = ρ ± i|z|` in the complex `s` plane, so Gauss–Legendre panels graded geometrically toward
  `s = ρ` (§3.6) converge at a fixed rate whatever `|z|`.
- **Closed forms exist** (the uniform disc in elliptic integrals of all three kinds, Lass & Blitzer
  1983, cited by Fukushima 2010 and Murray 2025; in Carlson form they need `R_J`). They are not
  recommended here: `R_J` costs an `R_C` per duplication step (Carlson 1995 eq. (23) p. 7) and its
  `p → 0` limit at the rim needs care, while the ring sum reuses the ring kernel and is tested by
  the same oracle. Neither paper was read (§6).
- **On the axis, closed:** `U = 2πσ(√(a² + z²) − |z|)` (Kellogg 1929 §III.3 Ex. 4 p. 56; Na et al.
  2015 eq. (2) p. A), the oracle.
- **Moments:** `M = σπ(a₁² − a₀²)`, `S_xx = S_yy = σπ(a₁⁴ − a₀⁴)/4`, third 0.

### 3.5 Ellipsoid (semi-axes a, b, c on x, y, z)

- **U, closed.** Kellogg 1929 §VII.6 pp. 192–194: outside, `U = πabc ∫_λ^∞ (1 − Σ xᵢ²/(aᵢ²+u))
  du/Δ(u)`, `Δ(u) = √((a²+u)(b²+u)(c²+u))`, `λ` the greatest root of `Σ xᵢ²/(aᵢ²+λ) = 1` (eq. (33)
  p. 194); inside, the same with `λ = 0`, a quadratic in the coordinates (eqs (34)–(36) p. 194). With
  `Aᵢ = aᵢ² + λ` and Carlson's definitions (1995 eqs (1), (4)):
  `∫_λ^∞ du/Δ = 2R_F(A₁, A₂, A₃)`, `∫_λ^∞ du/((aᵢ²+u)Δ) = (2/3) R_D(A_j, A_k, Aᵢ) =: Dᵢ`, so
  `U = πabc [2R_F(A₁,A₂,A₃) − Σ xᵢ² Dᵢ]`.
- **g, closed.** `gᵢ = −2πabc xᵢ Dᵢ` (the integrand vanishes at `u = λ`, so `λ`'s motion adds
  nothing). Inside, `−2πabc Dᵢ(0)` are DLMF's depolarisation factors (19.33.7: `L_c = V R_D(a²,b²,c²)`,
  `V = 4πabc/3`; their sum is 4π, 19.33.8, which is Poisson's equation).
- **T, closed.** `Tᵢⱼ = −2πabc [δᵢⱼ Dᵢ − xᵢ ∂ⱼλ / (Aᵢ Δ(λ))]`, `∂ⱼλ = (2xⱼ/Aⱼ) / Σ_k x_k²/A_k²`
  outside, the second term 0 inside. Since `Σᵢ Dᵢ = 2/Δ(λ)` (differentiate `1/Δ`), the trace is
  `−4π` inside and 0 outside.
- **λ.** `f(λ) = Σ xᵢ²/(aᵢ²+λ) − 1` is convex and decreasing; its root lies in
  `[r² − a_max², r² − a_min²]`, a bracket whose width does not grow with distance. Newton from the
  left end rises monotonically to the root and stops when a step no longer increases `λ` (+ − × ÷
  only). Far away `λ ≈ r²` to relative ε, so `U`'s relative error stays ε.
- **Limits:** the sphere (`R_F(x,x,x) = x^{-1/2}`, `R_D(x,x,x) = x^{-3/2}`, so `U = 4π/3r` outside,
  `2π(1 − r²/3)` inside, as Kellogg asks in Ex. 2 p. 195), the spheroids in elementary functions
  (Ex. 6 p. 195, through `R_C`), and the elliptic disc as `c → 0` (DLMF 19.33(ii)).
- **Stability:** the one subtraction, `2R_F − Σ xᵢ²Dᵢ`, is about 3 : 1 far away (both terms ∝ 1/√λ),
  so it loses under a bit at any distance. Near the surface outside, `λ → 0⁺` continuously.
- **Moments:** `M = 4πabc/3`, `S_xx = M a²/5`, `S_yy = M b²/5`, `S_zz = M c²/5`, third moments 0
  (central symmetry), reach `max(a,b,c)`.

### 3.6 Solids of revolution: cylinder, cone, torus, and any revolved profile

- **The reduction.** For uniform density, `U = ½ ∮_S n̂·(x'−x)/|x'−x| dS` (Werner & Scheeres 1997
  eq. (1) p. 317, from `∇'·(r/2r) = 1/r`, valid for "spheres, ellipsoids, torii, bricks, and
  polyhedra"). On a surface of revolution with profile `(s(t), z(t))` traversed anticlockwise in
  the `(s, z)` half-plane, outward normal `(n_s, n_z) ∝ (z_t, −s_t)` and `dS = s dφ dℓ`, the
  azimuth integrates in closed form. For the field point at `(ρ, 0, z₀)`:
  `n̂·(x'−x) = n_s s + n_z Δz − n_s ρ cos φ`, `Δz = z(t) − z₀`, so
  `U = ½ ∫ s [ (z_t s − s_t Δz) J₀ − z_t ρ J₁ ] dt`,
  `J₀ = ∫₀^{2π} dφ/r = 4R_F(0, r₁², r₂²)`,
  `J₁ = ∫₀^{2π} cos φ dφ/r = (4/3)[r₂² R_D(0, r₁², r₂²) − r₁² R_D(0, r₂², r₁²)]`,
  `r₁² = (s−ρ)² + Δz²`, `r₂² = (s+ρ)² + Δz²`: the ring kernels of §3.1. (J₁ from Carlson 1995 eq.
  (57) p. 14 made homogeneous: `∫₀^{π/2} sin²θ dθ/√(y cos²θ + z sin²θ) = (y/3) R_D(0, z, y)`.)
- **g:** `g = −∮ n̂/r dS` (the divergence theorem on `∇'(1/r)`): `g_ρ = −∫ s z_t J₁ dt`,
  `g_z = ∫ s s_t J₀ dt`. **T:** by jets through `U` (§2).
- **One kernel for every body.** The cylinder is the profile rectangle `(0,z₀)→(a,z₀)→(a,z₁)→(0,z₁)`,
  the cone a triangle, the torus a circle, a spheroid a half-ellipse on the axis, a revolved
  Catmull–Rom curve its cubic pieces. The axis contributes nothing (`s = 0`).
- **Quadrature.** On each profile piece the integrand is analytic except where `r₁ = 0`, the point
  `t* ± i d` (d the meridional distance from the point to the piece). Panels graded geometrically
  toward the foot `t*` (breakpoints `t* ± d·2^k`) see their singularity at least about their own
  length away; the Bernstein ellipse of every panel then has `ρ_B ≳ 4.6`, and the `(n+1)`-point
  Gauss error is at most `64M / (15(1 − ρ_B⁻²) ρ_B^{2n+2})` (Trefethen 2008, Theorem 4.5 eq. (4.14)
  p. 77, `M` the integrand's bound on the ellipse), about `4.6^{-2n}` per panel: 1e-16 at twelve
  points, 1e-8 at six. **And no panel longer than a quarter of its piece** (45° of a half-circle):
  the kernel is also singular where `r₂ = 0` or `s = 0` at complex `t`, which the real foot does not
  see. Without the cap, order 12 missed 1e-11 on the torus's axis and inside a spheroid; with it,
  every point tried is under 1.5e-15 (§4.6). Panels grow as `log₂(size/d)` near the surface (§4.6).
- **Rational parametrisation for arcs.** A circle or ellipse piece written with `cos θ, sin θ` needs
  trigonometry at nodes that move with the point. Writing it as `((1−t²)/(1+t²), 2t/(1+t²))` per
  quarter keeps the kernel to + − × ÷ √ (the S29 criterion). The script uses angles; the build should
  not.
- **On the axis, closed or 1-D smooth oracles:** a disc stack, `U(0, z) = 2π ∫ (√(s(z')² + (z−z')²) −
  |z−z'|) dz'`. Cylinder: closed (Na et al. 2015 eq. (4) p. B). Cone: one smooth integral. Torus:
  `2π ∫_{−b}^{b} [√(R₊² + t²) − √(R₋² + t²)] dz'`, `R± = R ± √(b² − z'²)`, smooth after
  `z' = b sin θ`.
- **Moments, exact from the profile** (Green's theorem in the half-plane): `V = π∮ s² dz`,
  `∫z dV = π∮ s² z dz`, `∫z² dV = π∮ s² z² dz`, `∫x² dV = (π/4)∮ s⁴ dz`, `∫z³ dV = π∮ s² z³ dz`,
  `∫x²z dV = (π/4)∮ s⁴ z dz`. On straight pieces these are polynomials of degree ≤ 5 in `t`, exact
  with 3 Gauss points; on cubic Catmull–Rom pieces degree ≤ 15, exact with 8. Closed forms for the
  named bodies: cylinder `M = πa²L`, `S_xx = Ma²/4`, `S_zz = ML²/12`, third 0; cone (apex `h` above
  the base) `M = πa²h/3`, centroid `h/4` above the base, `S_xx = 3Ma²/20`, `S_zz = 3Mh²/80`,
  `T_zzz = Mh³/160`, `T_xxz = T_yyz = −Ma²h/80` (z up, towards the apex; derived here, checked against
  the profile integrals in the script); torus `M = 2π²Rb²`, `S_xx = S_yy = M(R²/2 + 3b²/8)`,
  `S_zz = Mb²/4`, third 0, reach `R + b`.

### 3.7 How a profile reduces to these forms (TASK-S6-06)

- **Revolve (full turn):** §3.6 directly. A profile with holes adds each hole's boundary with the
  opposite orientation. A profile touching the axis is fine; one crossing it is refused (it is not a
  solid of revolution).
- **Revolve through an angle under 2π:** the azimuthal integrals become incomplete (`R_F` with all
  arguments non-zero, Carlson 1995 eqs (59)–(61) p. 14), and the two meridional end faces are planar
  regions with a curved boundary (Werner & Scheeres eq. (3): a boundary line integral and a solid
  angle). Still 1-D, but new code and new oracles: not for S29 (§7).
- **Extrude a polygon:** a polyhedron, read exactly by `Faceted` already (S5's `Exact`). No new
  kernel.
- **Extrude a curved profile** (circle, rounded rectangle, Catmull–Rom): the divergence theorem on a
  vertical prism leaves the two caps (planar regions: Werner & Scheeres eq. (3)) and the wall, where
  `n̂` is horizontal and the integral over the height is a vertical rod (§3.2) in closed form. So the
  extruded curve is a 1-D integral around the profile of rod kernels plus the caps' line integrals:
  the Talwani-type reduction that the polygon edge form is the straight-edge case of. The circle is
  the cylinder of §3.6, which is the cheaper route.
- **Sweep along a path:** no reduction to a fixed 1-D form unless the path is straight (an extrude)
  or a circular arc without twist (a partial revolve). It stays voxelised (S29 §2: the centroid fill).

## 4. Measurements

`python bench.py` in [`s29-analytic-bodies/`](s29-analytic-bodies/), standard library only, nine
seconds on the build PC (Ryzen 5 3600, one core); output in `bench.log` and `results.json`. Every
reference is 50-digit `decimal` arithmetic on the exact binary values of the f64 inputs, by a
different reduction from the kernel it checks (`reference.py`'s header). "err" is relative to the
reference.

### 4.1 Carlson's functions (C1: passed)

- Every real check value of Carlson 1995 pp. 12–13 agrees with his 14 digits (3e-15 to 3e-14, the
  table's own rounding), and with 50 digits within 0.3–1.5 ulp. Independent routes: `R_F(1,2,0)`
  against `π/(2M(1,√2))` 0.57 ulp; `R_C(9/4,2)` against `ln 2` 1.2 ulp; `R_C(0,1/4)` against `π`
  0.28 ulp.
- The complete case `R_F(0, y, 1)`: duplication 5, 6, 7, 8, 8, 9 steps at `y = 1, 1e-2, 1e-4, 1e-8,
  1e-12, 1e-16`; the AGM 0, 4, 5, 6, 6, 7 steps; both within 2.5e-16.

### 4.2 Ring, a = 1 (C2: passed)

| point | U err | g err (R_D) | g err (jets) | Laplace |tr T|/|T| |
|---|---|---|---|---|
| generic (1.5, 0.7) | 4.6e-17 | 3.0e-16 | 6.7e-16 | 1.1e-15 |
| near axis (1e-3, 0.5) | 9.5e-17 | 1.5e-16 | 6.2e-16 | 5.7e-14 |
| in plane inside / outside | 1.3e-16 | 1.2e-16 / 8.4e-17 | | ≤ 5.9e-16 |
| 1e-3, 1e-6, 1e-9 from the ring | 4.1e-16, 2.6e-16, 7.0e-17 | ≤ 4.7e-16 | ≤ 4.3e-16 | ≤ 6.5e-16 |
| far, R = 10, 1e3, 1e5, 1e6 | ≤ 1.7e-16 | ≤ 2.1e-16 | ≤ 5.5e-16 | ≤ 5.4e-16 |

The reference is the quarter-period integral by graded Gauss (not the AGM). It converges to 3e-43 or
better between 40 and 60 points, and the 50-digit AGM agrees with it to 6e-42. `g` from jets through
`R_F` agrees with the `R_D` closed form. Control: the AGM stopped two steps short misses by 9e-9 at
1e-6 from the ring.

### 4.3 Ellipsoid (3, 2, 1) (C2, C4: passed)

| point | U err | g err | |tr T + 4π[in]|/|T| |
|---|---|---|---|
| interior, centre | ≤ 2.3e-16 | 2.5e-16 | 0 |
| 1e-9 inside / outside the surface | 1.9e-16 / 1.4e-16 | 2.7e-16 / 1.0e-16 | 0 |
| on the z axis outside, generic | ≤ 7.4e-17 | ≤ 2.4e-16 | ≤ 3.3e-16 |
| far, R = 10 … 1e6 | ≤ 1.9e-16 | ≤ 4.5e-16 | ≤ 5.7e-16 |

The reference is Kellogg's integral, substituted to be analytic and integrated by Gauss at 60 and 90
points (they agree to 5e-46). The sphere limit (1, 1, 1) is exact to the last bit at r = 0.5, 2 and
1e6. The spheroid (2, 2, 1) against the revolved half-ellipse of §3.6 (an independent method)
agrees within 1e-15 inside, generic and at 1e-6 and 1e-9 from the surface on both sides, and within
1e-13 at R = 1e3 (the revolve's rounding, §4.7). Controls: `R_F`, `R_D` at `r = 1e-6` miss by
2–4e-9; `T` without the `∂λ` term has a trace of 2.6 |T|.

### 4.4 Rod, L = 1 (C2, C5: passed)

| point | R_C form | naive ln (control) |
|---|---|---|
| broadside, d = 1e-2, 1e-5, 1e-8, 1e-10 | ≤ 4.4e-16 | 5.4e-14, 3.6e-9, 2.8e-3, every digit lost |
| 1e-6 beyond an end; 1e-7 beside an end | 2.0e-16, 2.1e-16 | 1.6e-12, 9.8e-11 |
| far, R = 1e3, 1e5, 1e6 | ≤ 1.9e-16 | 1.0e-13, 3.6e-12, 5.6e-11 |
| far on the axis, R = 1e6 | 4.9e-17 | 5.6e-12 |

Laplace of the closed-form `T` ≤ 6.3e-16 everywhere.

### 4.5 Polygon sheets (C2 near: passed; C2 and C4 far, C6: missed, as for `Faceted`)

- Near (above, beside, 1e-7 off the plane), square and regular pentagon: U within 4.7e-16 of the
  50-digit eq. (8), and of a separate 48×48 Gauss rule over the fan triangles (the 24×24 rule had
  not converged: 5.6e-12). Laplace ≤ 6.8e-16. The jump `g_z(+0) − g_z(−0)` is −4π to the printed
  digits; without the `hω` term it is 0 (the control). `g` against 50-digit central differences:
  1.1e-10, the step's truncation.
- **Far, the error grows as ε(R/s)²**, as Faceted's does (S5 §7.1; paper-benchmarks Table A). For the
  pentagon (vertices not dyadic): U err 1.8e-12, 3.5e-10, 3.2e-8, 3.5e-6 at R = 1e3 … 1e6, a factor
  of 100 a decade; Laplace 1e-5 |T| at 1e6. The square's dyadic corners flatter it (1.7e-10 at 1e6),
  the effect exact-skin-and-partial-fill.md §"Changed after reading" warned of. This is the face form
  being a difference of edge terms of size `s` that sum to `s²/R`. C2 asked for 1e-14 to 1e6 sizes:
  missed beyond R ≈ 100 s. The hand-over to moments (§5.4) is what keeps the read right.

### 4.6 Disc and solids of revolution (C3, C4: passed with the panel cap; missed without it)

Disc (a = 1) by rings, order 12: within 7.7e-16 on the axis at z = 1, 1e-3, 1e-6, 1e3; at the rim
1e-6 off the plane 3.3e-16; in the plane outside 9.9e-16. Order 6 (the control) misses by 1e-11 at
the rim and 3.9e-12 at z = 1e-3.

Revolved solids, U against 50-digit references, by Gauss order per panel:

| body, point | reference | n = 3 | n = 6 | n = 12 | n = 16 |
|---|---|---|---|---|---|
| cylinder a = L = 1, axis z = 1 | closed (Na eq. 4) | 8.2e-9 | 4.9e-16 | 6.1e-16 | 9.9e-16 |
| cylinder, axis 1e-6 above the top | closed | 4.3e-9 | 1.5e-15 | 4.5e-16 | 6.4e-16 |
| cylinder, axis inside z = −0.5 | closed | 1.7e-7 | 1.3e-13 | 6.5e-16 | 1.1e-16 |
| cylinder, axis z = 1e3 | closed | 3.9e-15 | 4.5e-14 | 2.4e-13 | 3.0e-13 |
| cylinder, off axis (1.5, 0.5), (0.5, 0.6) | ring area sum | ≤ 6.8e-9 | ≤ 1.2e-14 | ≤ 1.4e-15 | ≤ 9.5e-16 |
| cone a = 1, h = 2, axis z = 2.5 | 1-D on axis | 1.9e-6 | 5.1e-11 | 4.4e-16 | 8.1e-16 |
| cone, axis 1e-6 past the apex | 1-D, graded | 1.1e-9 | 7.9e-16 | 1.1e-16 | 5.5e-16 |
| cone, axis inside z = 1 | 1-D on axis | 1.3e-5 | 7.0e-10 | 6.7e-16 | 1.5e-16 |
| cone, off axis (1.2, 1.0) | ring area sum | 8.5e-9 | 1.9e-13 | 3.6e-16 | 3.5e-16 |
| torus R = 1, b = 0.4, centre | 1-D on axis | 4.7e-6 | 2.8e-11 | 4.2e-16 | 2.7e-16 |
| torus, axis z = 0.5 | 1-D on axis | 6.8e-7 | 1.2e-11 | 2.7e-17 | 1.3e-16 |
| torus, (2, 0.3); hole (0.3, 0.2); above the tube (1, 0.6) | ring area sum, n = 80 | ≤ 2.7e-6 | ≤ 3.6e-10 | ≤ 3.4e-16 | ≤ 1.1e-15 |

- **Before the panel cap** order 12 missed C3 at three points: 6.3e-12 (torus axis z = 0.5), 3.4e-13
  (torus hole), 1.0e-11 (spheroid inside). Capping panels at a quarter of the piece fixed all three
  (cap 1/2 fixed two). Recorded as missed-then-fixed, with the cause in §3.6.
- **References.** Three of the first references were themselves short, and were found because the
  kernel's error stopped falling with the order: the cone past the apex (ungraded 1-D rule, 2e-12),
  the torus area sums at 40 points (1.8e-10 and 3e-9), and the sheet's 24×24 rule. Each was refined
  (grading; 80 points, whose change from 60 is 3e-30, 2.4e-14 and 6.4e-12; 48×48) and agrees with the
  kernel to 1e-15. The criterion was not moved; the reference was fixed.
- **Na et al. 2015 Table 1** (11 points, x = 0…10, z = 1): ours within 7.2e-7 of every tabulated
  six-digit value. At x = 0, ours (0.6201843) equals their own closed form eq. (4) to 6e-16, while
  their table says 0.620185.
- **Volumes and moments.** `π∮s²dz` equals the exact volume within 4.3e-16 (cylinder, cone, torus,
  spheroid). The cone's profile moments equal §3.6's closed forms within 9.3e-16, which checks the
  third-moment signs.
- **g and T by jets.** Laplace or Poisson ≤ 1.4e-15 |T| (cylinder, cone, torus, inside and out);
  jets' `g` agrees with the direct `g` integral within 3.9e-15.
- **Cost in kernels.** Order 12 with the cap: 108 ring kernels at R = 10 torus sizes, 168 at 0.1 m
  from the surface, 312 at 1e-3, 552 at 1e-6, 792 at 1e-9.

### 4.7 Rounding against distance (C6)

Relative error of `U` and of the arm difference `U(P + Gẑ) − U(P)`, G = 1 m, along (0.48, 0.6,
0.64)·R; bodies of size 1–3 m:

| R (m) | torus U | torus ΔU | ellipsoid U | ellipsoid ΔU | square sheet U | square sheet ΔU |
|---|---|---|---|---|---|---|
| 3 | 3.8e-16 | 1.1e-15 | 5.7e-16 | 2.8e-15 | 4.7e-16 | 1.4e-15 |
| 10 | 1.9e-15 | 1.4e-14 | 1.2e-16 | 1.7e-15 | 2.6e-15 | 1.1e-13 |
| 100 | 2.0e-15 | 1.7e-12 | 1.9e-16 | 1.3e-14 | 1.1e-14 | 2.8e-12 |
| 1e3 | 4.9e-14 | 2.4e-10 | 1.8e-17 | 9.7e-14 | 2.7e-14 | 1.6e-10 |
| 1e4 | 8.3e-13 | 7.9e-9 | 4.2e-17 | 4.9e-13 | 1.6e-12 | 2.8e-8 |
| 1e5 | 2.4e-11 | 6.8e-7 | 9.3e-17 | 2.4e-11 | 3.5e-12 | 8.4e-7 |

- **Flat class** (ellipsoid; ring and rod in §4.2 and §4.4): `U` at ε at every distance, so `ΔU`
  grows only as `ε R/G` (2.4e-11 at R/G = 1e5).
- **Divergence-theorem class** (revolved solids): `ΔU` ≈ `16ε (R/s)^0.7 (R/G)`, fitted between 1e3 and
  1e5 (s = 2.8 m). It is under 1e-9 to R ≈ 2 km for this torus.
- **Face class** (polygon sheets): ε(R/s)² in `U` (pentagon, §4.5), so ExactBody's existing rule
  `100ε(R/s)²·R/G` applies unchanged.

### 4.8 Cost

CPython µs per call (only the ratios mean anything; a point mass `1/r` = 1):

| kernel | × point mass |
|---|---|
| ring U by the AGM | 14 |
| ring g by two `R_D` | 110 |
| rod U, g, T | 100 |
| ellipsoid U, g, T | 330 |
| square sheet U, g, T | 700 |
| torus U by the 1-D rule, R = 10 / 1e-3 from the surface | 2.2e4 / 7.3e4 |
| torus U, g, T by jets, R = 10 | 9.5e5 (×43 the plain U) |

Estimated in Rust from operation counts (not measured; S29 §5 measures them): a square root or
division about 5 ns, so the ring's U is about 40 ns, the ellipsoid's U about 0.4 µs (about 70 roots
and divisions in one `R_F` and three `R_D` plus Newton). A revolved read is 100–800 ring kernels at
about 45 roots each, so 25–200 µs a point: about as much as a 500–3,500-triangle polyhedron at
`Faceted`'s 55 ns a triangle (paper-benchmarks Table D). That is affordable for a few exact bodies
near a tower and is why the far read must be the moments.

## 5. Recommendation

### 5.1 One shape for every analytic body

Generalise S5's `ExactBody` (`crates/cav-sim/src/exact.rs`) from `Faceted` to a small trait, so the
switch, the bound and the ledger stay as they are:

```rust
/// A uniform solid read without voxels: its own frame, metres; results per unit density, G = 1.
pub trait Analytic: Sync {
    fn potential(&self, point: Vec3) -> f64;              // U, m² (× density for kg/m)
    fn difference(&self, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64; // default: U(above) − U(below)
    fn moments(&self) -> Moments;                         // exact: mass, second, third about the centroid
    fn reach(&self) -> f64;                               // every bit of the body within this of the centroid
    fn rounding(&self) -> Rounding;                       // Flat, or Grows { power, constant }
}
```

`Faceted` is one implementor; the new ones are `Ellipsoid`, `Rod`, `Ring`, `Sheet` (polygon, and
disc/annulus), and `Revolved` (cylinder, cone, torus, and S6-06's `Revolve` of any profile). `g`
and `T` come from the same code on jets (`Jet3`, a value with gradient and Hessian, + − × ÷ √ only)
for the Probe and the tests; the read never pays for them.

### 5.2 Per body

| body | build | rounding class (§4.7) | near ↔ far hand-over (§5.4) |
|---|---|---|---|
| ellipsoid | Kellogg's form in `R_F`, `R_D` (§3.5), λ by monotone Newton | flat: ε in `U` | rule (b) only |
| ring | `m / M(r₁, r₂)` by the AGM; `g` by two `R_D` | flat | rule (b) only |
| rod | `2λL R_C(s², (s−L)(s+L))` with the cancellation-free `s − L` | flat | rule (b) only |
| disc / annulus sheet | rings over the radius, graded Gauss order 12, panel cap ¼ | flat (positive sum) | rule (b) only |
| polygon / rectangle sheet | Werner & Scheeres eq. (8), `ω` through `R_C` | ε(R/s)², as `Faceted` | (a) with `100ε(R/s)²·R/G`, or (b) |
| cylinder, cone, torus, any revolved profile | divergence theorem, ring kernels `J₀, J₁`, graded Gauss order 12, panel cap ¼ | `ΔU ≈ 16ε(R/s)^0.7·R/G` | (a) with that rule, or (b) |

Reasons, in order of weight:
1. **Each can be checked against a known answer at 50 digits** (§6), including near the surface
   and on the axis, and the 1-D integrals have a control (half the order) that fails.
2. **One elementary kernel.** The ring (`R_F`, `R_D` of `r₁², r₂²`) serves the ring, the disc, the
   annulus and every solid of revolution. The rod serves the rod, every polygon edge and (later) the
   walls of an extruded curve. So the special functions to build are four (`R_F`, `R_D`, `R_C`, AGM)
   and the oracles are shared.
3. **Portable by construction.** + − × ÷ √ only, constants (Gauss nodes and weights) as hex-float
   tables generated once by a script; arcs by the rational parametrisation. No label joins
   `THROUGH_LIBM`.
4. **Closed forms where they are cheap and stable, a 1-D integral where a closed form would need
   `R_J` or case analysis** (the disc's `Π`, the cylinder's incomplete integrals). The 1-D integral's
   error is bounded (Trefethen 2008 eq. (4.14)) and measured; the closed form's is ε.

Not recommended: the 2-D sum of rings over the cross-section (Bannikova et al. 2011 eq. (8)) for the
read: positive and flat in rounding, but 2-D (≈ 40× the kernels) and singular inside the body. Kept
as the test's 50-digit reference, where its cost does not matter.

### 5.3 The tests (S29 §3 rows B2, B3), each with its control arm

| test | reference (independent) | criterion | control arm |
|---|---|---|---|
| Carlson functions | Carlson 1995 pp. 12–13 values; `R_F(x,y,0)` by AGM at 50 digits; `R_C` against `ln 2`, `π` | ≤ 2 ulp (measured ≤ 1.5) | the same at `r = 1e-6` misses by ≥ 1e-9 (measured 2–4e-9 in the ellipsoid) |
| ring | 50-digit quarter-period quadrature (§4.2) as a fixture with SHA-256 | `U, g` ≤ 1e-14, near (1e-9) and far (1e6) | AGM stopped two steps early misses (9e-9 at 1e-6 from the ring) |
| rod | 50-digit `ln` form | ≤ 1e-14 everywhere | the naive `ln` misses by ≥ 1e-12 at R/L = 1e5 (3.6e-12, §4.4) |
| polygon sheet | 50-digit eq. (8); a 2-D Gauss rule off the plane; the jump `−4πσ` | ≤ 1e-13 near (R ≤ 10 s); the jump to 1e-12 | dropping `h ω` makes the jump 0 |
| disc | on-axis closed form at 50 digits; ring sum at 50 digits off axis | ≤ 1e-13 at order 12 | order 6 misses by ≥ 100× (1e-11 at the rim) |
| ellipsoid | Kellogg's integral at 50 digits (not Carlson); the sphere's shell theorem; spheroid = revolved half-ellipse | ≤ 1e-14; sphere limit ≤ 1e-14 | `R_F`, `R_D` at `r = 1e-6` miss 1e-12 (2–4e-9) |
| cylinder | Na et al. 2015 Table 1 (6 digits); on-axis closed form (50 digits); ring area sum (50 digits) | ≤ 1e-13 at order 12; Table 1 within 1e-6 | order 6 (1.3e-13 inside; order 3, 1.7e-7) |
| cone | on-axis 1-D at 50 digits; ring area sum | as the cylinder | order 6 (5e-11 on the axis) |
| torus | on-axis 1-D at 50 digits; ring area sum; thin-torus → ring limit | as the cylinder | order 6 (3.6e-10 above the tube); no panel cap (6e-12 on the axis) |
| all | Laplace outside, Poisson inside, `T` by jets | `|tr T + 4π[in]| ≤ 1e-12 |T|` | a `T` without the λ term (ellipsoid) fails |
| moments (B3) | rationals × π (§3) | mass and moments to 1e-15; far read within S5's octupole bound | an order left out exceeds the bound |

The 50-digit fixtures are Python standard-library scripts in `scripts/` (as TASK-S29-04 does for
trig), written once with their SHA-256.

### 5.4 The hand-over to the octree read far away

- **Moments** are exact (§3): rationals times `π` and the dimensions for the named bodies, and
  1-D profile integrals that Gauss–Legendre integrates exactly for straight and cubic pieces. The
  `Summary` gets `M`, the second and third central moments, `A_l = M e^l` with `e` the reach (a
  rigorous bound, as `ExactBody::new` does now).
- **The rule.** Read the near form until the first of:
  (a) its own rounding in the arm difference reaches 1e-9 (ExactBody's `CLOSED_WITHIN`, with each
  class's measured law, §4.7);
  (b) `Summary::bound` falls below 1e-12 of the monopole's difference, where the far read is as
  exact as the near one (`5(e/R)⁴ ≤ 1e-12`, about `R ≥ 1500 e` for the octupole).
  Beyond it, the moments, with the bound added to the ledger as now.
- **Flat-class bodies** (ellipsoid, ring, rod, disc): (a) never fires inside a world (ΔU's error is
  `ε R/G`, 2.4e-11 at 1e5 m), so (b) decides. It decides on cost, not accuracy.
- **Growing-class bodies.** For the torus of §4.7, (a) and (b) meet near 2 km. For a sheet, (a) with
  Faceted's law fires first.
- **Inside or near** (`R < 2e`): always the near read, as now.
- **Cost.** A revolved read costs 100–800 ring kernels a point (§4.6). A coarser switch, carrying the
  octupole bound in the ledger as the octree does (say `R ≥ 30 e`), would cut it; whether the
  ledger can afford that is a tuning call for the slice's measurements, not made here.

## 6. Validation cases the literature uses

- **Carlson's check values** (Carlson 1995 §3 pp. 12–13, 14 digits) and his consistency checks,
  the addition theorems eqs (49)–(54) pp. 13–14, which need no external numbers; e.g. eq. (54):
  `R_D(x,y,z) + R_D(y,z,x) + R_D(z,x,y) = 3/√(xyz)`.
- **Na et al. 2015** (Exploration Geophysics, doi:10.1071/EG14123; in the owner's library), Table 1
  p. D: the potential of a cylinder (R = L = GM = 1) at height 1 above its top, x = 0…10, from a
  505,000-element sum, "more than six significant figures" (p. A). Our cylinder agrees within 1e-6
  at every x, and at x = 0 their own closed form (their eq. (4)) agrees with ours, 0.620184 to six
  places, against their tabulated 0.620185 (§4.6): the table's last digit can be off by one.
- **Kellogg 1929**: the sphere as the ellipsoid's limit and the spheroids in elementary functions
  (Exs 2 and 6 p. 195), the disc on its axis and the jump of `−4πσ` (§III.3 Ex. 4 p. 56; text p. 11),
  the rod's equipotentials as confocal spheroids (Ex. 1 p. 56), Gauss's AGM for the ring (p. 61).
- **Bannikova, Vakulik & Shulga 2011** (MNRAS 411, 557, arXiv:1009.4324): the torus as a 2-D sum of
  thin rings (eq. (8) p. 2), checked by them against a direct volume integral; the outer potential
  is close to the central ring's (their S-approximation eq. (11), within 0.2 % for `r₀ = 0.5`,
  p. 4), the potential at the centre `≈ (GM/R)(1 − r₀²/8)` (eq. (16)). Figures only, no tables, so
  usable as a sanity check of the thin-torus limit, not as an oracle.
- **Murray 2025** (arXiv:2512.16618): ring and arc fields against direct quadrature and automatic
  differentiation (JAX), about 1e-13 near the ring (Figs 1–2); the same pattern as §5.3.
- **Laplace and Poisson**, used by every polyhedral paper read for S5 (Werner & Scheeres 1997
  eq. (17) p. 334) and here for every body.

## 7. What I could not verify

- **Lass & Blitzer 1983** (Celest. Mech. 30, 225, doi:10.1007/BF01232189) and **Fukushima 2010**
  (Celest. Mech. Dyn. Astron. 108, 339, doi:10.1007/s10569-010-9304-4), the disc's closed form and
  the precise ring/disc acceleration: not read (paywalled; the JAXA copy of Fukushima's workshop
  version is metadata only). The disc is recommended by rings, which does not depend on them.
- **Nabighian 1962** (the cylinder's `g_z` in elliptic integrals, cited by Na et al. p. A) and
  **Conway's** axisymmetric closed forms: not found or not read. A closed form for the cylinder off
  its axis would be a second oracle; the 50-digit ring area sum serves instead.
- **Kondratyev 2003/2007** (the torus on its axis, cited by Bannikova et al. p. 1): not read; the
  on-axis torus oracle here is derived (§3.6) and checked at 50 digits by two quadratures.
- **Chandrasekhar 1969** and **MacMillan 1930** for the ellipsoid: Kellogg's derivation was used
  instead (the scanned text's formulas are garbled in OCR; equation numbers and pages were read
  from the text around them, and the formulas re-derived and checked numerically against the sphere
  and a 50-digit quadrature of the defining integral).
- **Rust cost.** The costs in §4.8 are CPython's, as multiples of a point mass; the ns per kernel
  in Rust are estimates from operation counts until the slice measures them (S29 §5).
- **The gradient tensor by jets near the axis.** `ρ = √(x²+y²)` has no derivative at `ρ = 0`; the
  build should form the ring kernels from `ρ²` and `sρ` (both even in `ρ`), which the script does not
  do. Measured off the axis only.

## 8. Further questions (not chased)

- A partial revolve (angle under 2π) and the extruded curved profile (§3.7): 1-D, new oracles.
- Linear or polynomial density in an analytic body (TASK-S6-07): the ellipsoid's homoeoid
  structure (Kellogg §VII.6) and the ring's radial weight make some of these 1-D as well.
- Whether `R_D` by the longer DLMF series (19.36.2) saves a step at f64 in Rust.
- The ellipsoid's arm difference without the subtraction: `∫ g_z dz` along the arm in closed form
  would keep relative ε in the difference itself; not needed while `ε R/G` stays under 1e-12.
- A rigorous per-panel bound for the revolve rule (the `M` of Trefethen's eq. (4.14) near a log
  singularity), so the ledger can carry the quadrature's share as it carries the moments'.

## Reproducing

`cd docs/research/s29-analytic-bodies && python bench.py` (Python 3.10 or later, standard library
only; nine seconds). It prints every table above and writes `results.json`; `bench.log` is the run
these numbers come from.
