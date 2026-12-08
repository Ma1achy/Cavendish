/-
Why the two rewrites of the closed form are the stable ones: the edge logarithm in its
edge-length (artanh) form, and a real-number account of rounding error for the solid angle's
numerator.

Part 1 (edge logarithm). `edge_integral_artanh`: for a point off the line of an edge of length
`ℓ ≥ 0`, `∫ dt/r = 2 artanh (ℓ / (r₁ + r₂))` with `ℓ` the edge's own length (`edge_length`), which
is the form Cavendish evaluates (as `log1p (2ℓ / (r₁ + r₂ − ℓ))`, `edge_integral_log1p`).

Part 2 (rounding). Mathlib has no usable floating-point arithmetic (`Mathlib.Data.FP` is deprecated
"no replacement" and carries no theorems), so rounding is stated as an *explicit model over ℝ*:
every operation returns its exact result times `1 + δ`, `|δ| ≤ ε` (the standard model of Higham,
*Accuracy and Stability of Numerical Algorithms*, 2nd ed., eq. (2.4)); no underflow, no overflow.
The model is a hypothesis of the theorems, not a theorem about IEEE hardware. On it:

* `triple_error`: the triple product `a·(b×c)` evaluated in the obvious order has absolute error at
  most `32 ε |a|∞ |b|∞ |c|∞` (componentwise bounds), for `ε ≤ 1/100`.
* with `triple_eq_edges`, the same arithmetic on the offsets `rᵢ = vᵢ − p` (size `R`) gives error
  `ε R³`, and on `(r₁, v₂−v₁, v₃−v₁)` (sizes `R, s, s`) gives `ε R s²`: the numerator rule is a
  factor `(s/R)²` more accurate (`numerator_error_ratio`);
* `omega_error`: how an error in the numerator and a relative error in the denominator reach the
  half solid angle `arctan (N/D)`, using that `arctan` is 1-Lipschitz (`arctan_sub_arctan_le`).
-/
import Mathlib
import PolyhedralGravity.Edge
import PolyhedralGravity.SolidAngle

open Real Matrix

namespace PolyhedralGravity

/-! ## Part 1: the edge logarithm as an inverse hyperbolic tangent -/

/-- `ln ((s + ℓ)/(s − ℓ)) = 2 artanh (ℓ/s)` for `0 ≤ ℓ < s`. -/
theorem log_ratio_eq_two_artanh {s l : ℝ} (hl : 0 ≤ l) (hs : l < s) :
    Real.log ((s + l) / (s - l)) = 2 * Real.artanh (l / s) := by
  have hs0 : 0 < s := lt_of_le_of_lt hl hs
  have hx : l / s ∈ Set.Icc (-1 : ℝ) 1 := by
    constructor
    · have : 0 ≤ l / s := div_nonneg hl hs0.le
      linarith
    · rw [div_le_one hs0]; exact hs.le
  rw [Real.artanh_eq_half_log hx]
  have : (1 + l / s) / (1 - l / s) = (s + l) / (s - l) := by
    have : s - l ≠ 0 := (sub_pos.2 hs).ne'
    field_simp
  rw [this]
  ring

section Vector

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The edge's length is the norm of its vector: for `‖d‖ = 1` and `L ≥ 0`,
`‖(a + L d) − a‖ = L`. So the `ℓ` of the stable form is formed directly from the endpoints. -/
theorem edge_length {a d : E} (hd : ‖d‖ = 1) {L : ℝ} (hL : 0 ≤ L) :
    ‖(a + L • d) - a‖ = L := by
  rw [add_sub_cancel_left, norm_smul, hd, mul_one, Real.norm_eq_abs, abs_of_nonneg hL]

/-- **The edge term as `2 artanh (ℓ/(r₁+r₂))`**, with `ℓ = L ≥ 0` the edge length and
`r₁`, `r₂` the distances to its ends; the point is off the line. -/
theorem edge_integral_artanh {a d p : E} (hd : ‖d‖ = 1) (hoff : ∀ t : ℝ, p ≠ a + t • d)
    {L : ℝ} (hL : 0 ≤ L) :
    ∫ t in (0 : ℝ)..L, 1 / ‖p - (a + t • d)‖ =
      2 * Real.artanh (L / (‖p - a‖ + ‖p - (a + L • d)‖)) := by
  have hgap : 0 < ‖p - a‖ + ‖p - (a + L • d)‖ - L := by
    have hρ := rho2_pos hd hoff
    have hL' := norm_sub_line (p := p) (a := a) hd L
    have h0 := line_coords (p := p) (a := a) hd
    generalize inner ℝ (p - a) d = t₀ at hρ hL' h0
    generalize ‖p - a‖ ^ 2 - t₀ ^ 2 = ρ2 at hρ hL' h0
    rw [h0, hL']
    exact gap_pos hρ L
  rw [edge_integral hd hoff L]
  exact log_ratio_eq_two_artanh hL (by linarith)

end Vector

/-! ## Part 2: rounding in the numerator -/

/-- `arctan` is 1-Lipschitz (its derivative `1/(1+x²)` is at most 1). -/
theorem arctan_sub_arctan_le (x y : ℝ) : |Real.arctan x - Real.arctan y| ≤ |x - y| := by
  have hL : LipschitzWith 1 Real.arctan := by
    apply lipschitzWith_of_nnNorm_deriv_le (C := 1)
    · exact fun x => (Real.hasDerivAt_arctan x).differentiableAt
    · intro x
      rw [Real.deriv_arctan]
      simp only [one_div, nnNorm_inv]
      have : (1 : NNReal) ≤ ‖1 + x ^ 2‖₊ := by
        rw [← NNReal.coe_le_coe]
        simp only [coe_nnNorm, NNReal.coe_one, Real.norm_eq_abs]
        rw [abs_of_nonneg (by positivity)]
        nlinarith [sq_nonneg x]
      exact inv_le_one_of_one_le₀ this
  have := hL.dist_le_mul x y
  simpa [Real.dist_eq] using this


/-- `θₙ = (1+ε)ⁿ − 1`, the bound on `|∏ᵢ₌₁ⁿ (1+δᵢ) − 1|` when every `|δᵢ| ≤ ε`. -/
noncomputable def theta (ε : ℝ) (n : ℕ) : ℝ := (1 + ε) ^ n - 1

lemma theta_nonneg {ε : ℝ} (hε : 0 ≤ ε) (n : ℕ) : 0 ≤ theta ε n := by
  unfold theta
  have : (1 : ℝ) ≤ (1 + ε) ^ n := one_le_pow₀ (by linarith)
  linarith

lemma theta_mono {ε : ℝ} (hε : 0 ≤ ε) {m n : ℕ} (h : m ≤ n) : theta ε m ≤ theta ε n := by
  unfold theta
  have : (1 + ε) ^ m ≤ (1 + ε) ^ n := pow_le_pow_right₀ (by linarith) h
  linarith

/-- One more factor `(1+δ)` grows the deviation from 1 from `θₙ` to `θₙ₊₁`. -/
lemma theta_step {ε u δ : ℝ} {n : ℕ} (hε : 0 ≤ ε) (hu : |u - 1| ≤ theta ε n) (hδ : |δ| ≤ ε) :
    |u * (1 + δ) - 1| ≤ theta ε (n + 1) := by
  have h1 : u * (1 + δ) - 1 = (u - 1) * (1 + δ) + δ := by ring
  have h2 : |1 + δ| ≤ 1 + ε := by
    calc |1 + δ| ≤ |(1 : ℝ)| + |δ| := abs_add_le _ _
      _ ≤ 1 + ε := by simp; linarith
  calc |u * (1 + δ) - 1| = |(u - 1) * (1 + δ) + δ| := by rw [h1]
    _ ≤ |(u - 1) * (1 + δ)| + |δ| := abs_add_le _ _
    _ = |u - 1| * |1 + δ| + |δ| := by rw [abs_mul]
    _ ≤ theta ε n * (1 + ε) + ε := by
        gcongr
        exact theta_nonneg hε n
    _ = theta ε (n + 1) := by unfold theta; ring

lemma dev1 {ε δ : ℝ} (h : |δ| ≤ ε) : |(1 + δ) - 1| ≤ theta ε 1 := by
  simpa [theta] using h

lemma dev2 {ε a b : ℝ} (hε : 0 ≤ ε) (ha : |a| ≤ ε) (hb : |b| ≤ ε) :
    |(1 + a) * (1 + b) - 1| ≤ theta ε 2 := theta_step (n := 1) hε (dev1 ha) hb

lemma dev3 {ε a b c : ℝ} (hε : 0 ≤ ε) (ha : |a| ≤ ε) (hb : |b| ≤ ε) (hc : |c| ≤ ε) :
    |(1 + a) * (1 + b) * (1 + c) - 1| ≤ theta ε 3 := theta_step (n := 2) hε (dev2 hε ha hb) hc

/-- A difference of two rounded products, rounded: `((a(1+μ₁)) − (b(1+μ₂)))(1+σ)` is within
`θ₂ (|a| + |b|)` of `a − b`. -/
lemma sub_err {ε a b μ₁ μ₂ σ : ℝ} (hε : 0 ≤ ε) (h₁ : |μ₁| ≤ ε) (h₂ : |μ₂| ≤ ε) (hσ : |σ| ≤ ε) :
    |(a * (1 + μ₁) - b * (1 + μ₂)) * (1 + σ) - (a - b)| ≤ theta ε 2 * (|a| + |b|) := by
  have e : (a * (1 + μ₁) - b * (1 + μ₂)) * (1 + σ) - (a - b) =
      a * ((1 + μ₁) * (1 + σ) - 1) - b * ((1 + μ₂) * (1 + σ) - 1) := by ring
  rw [e]
  have u1 := dev2 hε h₁ hσ
  have u2 := dev2 hε h₂ hσ
  calc _ ≤ |a * ((1 + μ₁) * (1 + σ) - 1)| + |b * ((1 + μ₂) * (1 + σ) - 1)| := abs_sub _ _
    _ = |a| * |(1 + μ₁) * (1 + σ) - 1| + |b| * |(1 + μ₂) * (1 + σ) - 1| := by
        rw [abs_mul, abs_mul]
    _ ≤ |a| * theta ε 2 + |b| * theta ε 2 := by gcongr
    _ = theta ε 2 * (|a| + |b|) := by ring

/-- A length-3 dot product `((x₁(1+m₁) + x₂(1+m₂))(1+s₂) + x₃(1+m₃))(1+s₃)`, summed left to right
from exact products `xᵢ`, is within `θ₃ Σ|xᵢ|` of `Σ xᵢ`. -/
lemma sum3_err {ε x₁ x₂ x₃ m₁ m₂ m₃ s₂ s₃ : ℝ} (hε : 0 ≤ ε) (h₁ : |m₁| ≤ ε) (h₂ : |m₂| ≤ ε)
    (h₃ : |m₃| ≤ ε) (hs₂ : |s₂| ≤ ε) (hs₃ : |s₃| ≤ ε) :
    |((x₁ * (1 + m₁) + x₂ * (1 + m₂)) * (1 + s₂) + x₃ * (1 + m₃)) * (1 + s₃) - (x₁ + x₂ + x₃)| ≤
      theta ε 3 * (|x₁| + |x₂| + |x₃|) := by
  have e : ((x₁ * (1 + m₁) + x₂ * (1 + m₂)) * (1 + s₂) + x₃ * (1 + m₃)) * (1 + s₃) -
      (x₁ + x₂ + x₃) =
      x₁ * ((1 + m₁) * (1 + s₂) * (1 + s₃) - 1) + x₂ * ((1 + m₂) * (1 + s₂) * (1 + s₃) - 1) +
        x₃ * ((1 + m₃) * (1 + s₃) - 1) := by ring
  rw [e]
  have u1 := dev3 hε h₁ hs₂ hs₃
  have u2 := dev3 hε h₂ hs₂ hs₃
  have u3 := (dev2 hε h₃ hs₃).trans (theta_mono hε (by norm_num : 2 ≤ 3))
  calc _ ≤ |x₁ * ((1 + m₁) * (1 + s₂) * (1 + s₃) - 1)| +
        |x₂ * ((1 + m₂) * (1 + s₂) * (1 + s₃) - 1)| + |x₃ * ((1 + m₃) * (1 + s₃) - 1)| :=
        (abs_add_le _ _).trans (by gcongr; exact abs_add_le _ _)
    _ ≤ |x₁| * theta ε 3 + |x₂| * theta ε 3 + |x₃| * theta ε 3 := by
        simp only [abs_mul]; gcongr
    _ = _ := by ring

lemma theta2_le {ε : ℝ} (hε : 0 ≤ ε) (h : ε ≤ 1 / 100) : theta ε 2 ≤ 2.01 * ε := by
  unfold theta; nlinarith

lemma theta3_le {ε : ℝ} (hε : 0 ≤ ε) (h : ε ≤ 1 / 100) : theta ε 3 ≤ 3.031 * ε := by
  unfold theta; nlinarith [mul_nonneg hε hε, mul_nonneg (mul_nonneg hε hε) hε]

/-- The rounding multipliers `1 + δ` of one evaluation of `a·(b×c)`: six products and three
differences in the cross product, then three products and two sums in the dot product. -/
structure TripleRounding (ε : ℝ) where
  /-- the six products of the cross product -/
  p : Fin 6 → ℝ
  /-- the three differences of the cross product -/
  q : Fin 3 → ℝ
  /-- the three products of the dot product -/
  m : Fin 3 → ℝ
  /-- the two sums of the dot product -/
  s : Fin 2 → ℝ
  hp : ∀ i, |p i| ≤ ε
  hq : ∀ i, |q i| ≤ ε
  hm : ∀ i, |m i| ≤ ε
  hs : ∀ i, |s i| ≤ ε

/-- The cross product `b × c` evaluated with the given roundings: component `k` is
`(b_{k+1} c_{k+2} (1+p) − b_{k+2} c_{k+1} (1+p')) (1+q)`. -/
def crossFl {ε : ℝ} (b c : Fin 3 → ℝ) (r : TripleRounding ε) : Fin 3 → ℝ :=
  ![(b 1 * c 2 * (1 + r.p 0) - b 2 * c 1 * (1 + r.p 1)) * (1 + r.q 0),
    (b 2 * c 0 * (1 + r.p 2) - b 0 * c 2 * (1 + r.p 3)) * (1 + r.q 1),
    (b 0 * c 1 * (1 + r.p 4) - b 1 * c 0 * (1 + r.p 5)) * (1 + r.q 2)]

/-- The triple product `a·(b×c)` evaluated left to right with the given roundings. -/
def tripleFl {ε : ℝ} (a b c : Fin 3 → ℝ) (r : TripleRounding ε) : ℝ :=
  let w := crossFl b c r
  ((a 0 * w 0 * (1 + r.m 0) + a 1 * w 1 * (1 + r.m 1)) * (1 + r.s 0) +
      a 2 * w 2 * (1 + r.m 2)) * (1 + r.s 1)

/-- **Error of the triple product under the rounding model.** If the components of `a`, `b`, `c`
are bounded by `α`, `β`, `γ` and `ε ≤ 1/100`, the evaluated triple product is within
`32 ε α β γ` of `a·(b×c)`. -/
theorem triple_error {ε α β γ : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 1 / 100) (a b c : Fin 3 → ℝ)
    (r : TripleRounding ε) (ha : ∀ i, |a i| ≤ α) (hb : ∀ i, |b i| ≤ β) (hc : ∀ i, |c i| ≤ γ) :
    |tripleFl a b c r - a ⬝ᵥ (b ⨯₃ c)| ≤ 32 * ε * (α * β * γ) := by
  have hα : 0 ≤ α := (abs_nonneg _).trans (ha 0)
  have hβ : 0 ≤ β := (abs_nonneg _).trans (hb 0)
  have hγ : 0 ≤ γ := (abs_nonneg _).trans (hc 0)
  have hbc : ∀ i j, |b i * c j| ≤ β * γ := fun i j => by
    rw [abs_mul]; exact mul_le_mul (hb i) (hc j) (abs_nonneg _) hβ
  have θ2 := theta_nonneg hε 2
  have θ3 := theta_nonneg hε 3
  -- each component of the evaluated cross product
  have comp : ∀ (k : Fin 3), |crossFl b c r k - (b ⨯₃ c) k| ≤ 2 * theta ε 2 * (β * γ) := by
    intro k
    have key : ∀ (x y z w : ℝ) (p1 p2 q : ℝ), |x * y| ≤ β * γ → |z * w| ≤ β * γ → |p1| ≤ ε →
        |p2| ≤ ε → |q| ≤ ε →
        |(x * y * (1 + p1) - z * w * (1 + p2)) * (1 + q) - (x * y - z * w)| ≤
          2 * theta ε 2 * (β * γ) := by
      intro x y z w p1 p2 q h1 h2 hp1 hp2 hq
      have := sub_err (a := x * y) (b := z * w) hε hp1 hp2 hq
      calc _ ≤ theta ε 2 * (|x * y| + |z * w|) := this
        _ ≤ theta ε 2 * (β * γ + β * γ) := by gcongr
        _ = _ := by ring
    fin_cases k
    · simpa [crossFl, cross_apply] using key _ _ _ _ _ _ _ (hbc 1 2) (hbc 2 1) (r.hp 0) (r.hp 1) (r.hq 0)
    · simpa [crossFl, cross_apply] using key _ _ _ _ _ _ _ (hbc 2 0) (hbc 0 2) (r.hp 2) (r.hp 3) (r.hq 1)
    · simpa [crossFl, cross_apply] using key _ _ _ _ _ _ _ (hbc 0 1) (hbc 1 0) (r.hp 4) (r.hp 5) (r.hq 2)
  have hcross : ∀ k, |(b ⨯₃ c) k| ≤ 2 * (β * γ) := by
    intro k
    fin_cases k <;>
    · simp only [cross_apply, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
      first
        | exact (abs_sub _ _).trans (by linarith [hbc 1 2, hbc 2 1])
        | exact (abs_sub _ _).trans (by linarith [hbc 2 0, hbc 0 2])
        | exact (abs_sub _ _).trans (by linarith [hbc 0 1, hbc 1 0])
  set w := crossFl b c r with hw
  have hwb : ∀ k, |w k| ≤ 2 * (1 + theta ε 2) * (β * γ) := by
    intro k
    have h1 : |w k| ≤ |(b ⨯₃ c) k| + |w k - (b ⨯₃ c) k| := by
      calc |w k| = |(b ⨯₃ c) k + (w k - (b ⨯₃ c) k)| := by ring_nf
        _ ≤ _ := abs_add_le _ _
    have := hcross k
    have := comp k
    nlinarith
  -- the dot product's rounding
  have hdot := sum3_err (x₁ := a 0 * w 0) (x₂ := a 1 * w 1) (x₃ := a 2 * w 2) hε (r.hm 0) (r.hm 1)
    (r.hm 2) (r.hs 0) (r.hs 1)
  have hx : ∀ k, |a k * w k| ≤ α * (2 * (1 + theta ε 2) * (β * γ)) := fun k => by
    rw [abs_mul]; exact mul_le_mul (ha k) (hwb k) (abs_nonneg _) hα
  have hdiff : ∀ k, |a k * w k - a k * (b ⨯₃ c) k| ≤ α * (2 * theta ε 2 * (β * γ)) := fun k => by
    rw [← mul_sub, abs_mul]; exact mul_le_mul (ha k) (comp k) (abs_nonneg _) hα
  have hexact : a ⬝ᵥ (b ⨯₃ c) = a 0 * (b ⨯₃ c) 0 + a 1 * (b ⨯₃ c) 1 + a 2 * (b ⨯₃ c) 2 := by
    simp [dotProduct, Fin.sum_univ_three]
  have htr : tripleFl a b c r = ((a 0 * w 0 * (1 + r.m 0) + a 1 * w 1 * (1 + r.m 1)) *
      (1 + r.s 0) + a 2 * w 2 * (1 + r.m 2)) * (1 + r.s 1) := rfl
  rw [htr, hexact]
  set P := α * β * γ with hP
  have hP0 : 0 ≤ P := by positivity
  have t2 := theta2_le hε hε1
  have t3 := theta3_le hε hε1
  have S1 : |a 0 * w 0| + |a 1 * w 1| + |a 2 * w 2| ≤ 6 * (1 + theta ε 2) * P := by
    have := hx 0; have := hx 1; have := hx 2; rw [hP]; nlinarith
  have S2 : |a 0 * w 0 - a 0 * (b ⨯₃ c) 0| + |a 1 * w 1 - a 1 * (b ⨯₃ c) 1| +
      |a 2 * w 2 - a 2 * (b ⨯₃ c) 2| ≤ 6 * theta ε 2 * P := by
    have := hdiff 0; have := hdiff 1; have := hdiff 2; rw [hP]; nlinarith
  have tri : |((a 0 * w 0 * (1 + r.m 0) + a 1 * w 1 * (1 + r.m 1)) * (1 + r.s 0) +
      a 2 * w 2 * (1 + r.m 2)) * (1 + r.s 1) -
      (a 0 * (b ⨯₃ c) 0 + a 1 * (b ⨯₃ c) 1 + a 2 * (b ⨯₃ c) 2)| ≤
      |((a 0 * w 0 * (1 + r.m 0) + a 1 * w 1 * (1 + r.m 1)) * (1 + r.s 0) +
      a 2 * w 2 * (1 + r.m 2)) * (1 + r.s 1) - (a 0 * w 0 + a 1 * w 1 + a 2 * w 2)| +
      (|a 0 * w 0 - a 0 * (b ⨯₃ c) 0| + |a 1 * w 1 - a 1 * (b ⨯₃ c) 1| +
      |a 2 * w 2 - a 2 * (b ⨯₃ c) 2|) := by
    have e : a 0 * w 0 + a 1 * w 1 + a 2 * w 2 -
        (a 0 * (b ⨯₃ c) 0 + a 1 * (b ⨯₃ c) 1 + a 2 * (b ⨯₃ c) 2) =
        (a 0 * w 0 - a 0 * (b ⨯₃ c) 0) + (a 1 * w 1 - a 1 * (b ⨯₃ c) 1) +
          (a 2 * w 2 - a 2 * (b ⨯₃ c) 2) := by ring
    refine (abs_sub_le _ (a 0 * w 0 + a 1 * w 1 + a 2 * w 2) _).trans ?_
    rw [e]
    gcongr
    exact (abs_add_le _ _).trans (by gcongr; exact abs_add_le _ _)
  have h3 : theta ε 3 * (|a 0 * w 0| + |a 1 * w 1| + |a 2 * w 2|) ≤
      theta ε 3 * (6 * (1 + theta ε 2) * P) := by gcongr
  have hfin : theta ε 3 * (6 * (1 + theta ε 2) * P) + 6 * theta ε 2 * P ≤ 32 * ε * P := by
    have : theta ε 3 * (6 * (1 + theta ε 2)) + 6 * theta ε 2 ≤ 32 * ε := by nlinarith
    nlinarith
  linarith

/-- The exact triple product is at most `6 α β γ` in size (each cross component is at most `2βγ`). -/
theorem triple_abs_le {α β γ : ℝ} (a b c : Fin 3 → ℝ) (ha : ∀ i, |a i| ≤ α)
    (hb : ∀ i, |b i| ≤ β) (hc : ∀ i, |c i| ≤ γ) : |a ⬝ᵥ (b ⨯₃ c)| ≤ 6 * (α * β * γ) := by
  have hα : 0 ≤ α := (abs_nonneg _).trans (ha 0)
  have hβ : 0 ≤ β := (abs_nonneg _).trans (hb 0)
  have hγ : 0 ≤ γ := (abs_nonneg _).trans (hc 0)
  have hbc : ∀ i j, |b i * c j| ≤ β * γ := fun i j => by
    rw [abs_mul]; exact mul_le_mul (hb i) (hc j) (abs_nonneg _) hβ
  have hcross : ∀ k, |(b ⨯₃ c) k| ≤ 2 * (β * γ) := by
    intro k
    fin_cases k <;>
    · simp only [cross_apply, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
      first
        | exact (abs_sub _ _).trans (by linarith [hbc 1 2, hbc 2 1])
        | exact (abs_sub _ _).trans (by linarith [hbc 2 0, hbc 0 2])
        | exact (abs_sub _ _).trans (by linarith [hbc 0 1, hbc 1 0])
  have hk : ∀ k, |a k * (b ⨯₃ c) k| ≤ α * (2 * (β * γ)) := fun k => by
    rw [abs_mul]; exact mul_le_mul (ha k) (hcross k) (abs_nonneg _) hα
  have : a ⬝ᵥ (b ⨯₃ c) = a 0 * (b ⨯₃ c) 0 + a 1 * (b ⨯₃ c) 1 + a 2 * (b ⨯₃ c) 2 := by
    simp [dotProduct, Fin.sum_univ_three]
  rw [this]
  have := hk 0; have := hk 1; have := hk 2
  calc _ ≤ |a 0 * (b ⨯₃ c) 0| + |a 1 * (b ⨯₃ c) 1| + |a 2 * (b ⨯₃ c) 2| :=
        (abs_add_le _ _).trans (by gcongr; exact abs_add_le _ _)
    _ ≤ 6 * (α * β * γ) := by nlinarith

/-- **The two forms of the numerator.** For a face `v₁ v₂ v₃` and a point `p`, with the offsets
`rᵢ = vᵢ − p` bounded by `R` componentwise and the edge vectors `vⱼ − v₁` by `s`, the same
arithmetic evaluated on `(r₁, r₂, r₃)` (triple product) and on `(r₁, v₂−v₁, v₃−v₁)` (numerator rule,
equal by `triple_eq_edges`) has absolute error at most `32 ε R³` and `32 ε R s²` respectively. The
second is smaller by `(s/R)²`: that is the rewrite the paper makes for the far field. (Upper bounds
only: nothing here says the first form's error reaches its bound; the paper measures that.) -/
theorem numerator_error_ratio {ε R s : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 1 / 100)
    (v₁ v₂ v₃ p : Fin 3 → ℝ) (rA rB : TripleRounding ε)
    (hr : ∀ v ∈ ({v₁, v₂, v₃} : Set (Fin 3 → ℝ)), ∀ i, |(v - p) i| ≤ R)
    (he : ∀ v ∈ ({v₂, v₃} : Set (Fin 3 → ℝ)), ∀ i, |(v - v₁) i| ≤ s) :
    |tripleFl (v₁ - p) (v₂ - p) (v₃ - p) rA - (v₁ - p) ⬝ᵥ ((v₂ - p) ⨯₃ (v₃ - p))| ≤
        32 * ε * (R * R * R) ∧
    |tripleFl (v₁ - p) (v₂ - v₁) (v₃ - v₁) rB - (v₁ - p) ⬝ᵥ ((v₂ - p) ⨯₃ (v₃ - p))| ≤
        32 * ε * (R * s * s) := by
  constructor
  · exact triple_error hε hε1 _ _ _ rA (hr v₁ (by simp)) (hr v₂ (by simp)) (hr v₃ (by simp))
  · rw [triple_eq_edges]
    exact triple_error hε hε1 _ _ _ rB (hr v₁ (by simp)) (he v₂ (by simp)) (he v₃ (by simp))

/-- **From numerator error to solid-angle error.** `ω = 2 atan2 (N, D)` is `2 arctan (N/D)` for
`D > 0`. If `N̂` is within `ν` of `N` and `D̂ = D (1+ρ)` with `|ρ| ≤ ρ₀ < 1`, then
`|arctan (N̂/D̂) − arctan (N/D)| ≤ (ν + ρ₀ |N|) / (D (1 − ρ₀))`. -/
theorem omega_error {N D N' D' ν ρ ρ₀ : ℝ} (hD : 0 < D) (hρ₀ : ρ₀ < 1) (hρ : |ρ| ≤ ρ₀)
    (hD' : D' = D * (1 + ρ)) (hν : |N' - N| ≤ ν) :
    |Real.arctan (N' / D') - Real.arctan (N / D)| ≤ (ν + ρ₀ * |N|) / (D * (1 - ρ₀)) := by
  refine (arctan_sub_arctan_le _ _).trans ?_
  have h1 : 0 < 1 + ρ := by linarith [(abs_le.1 hρ).1]
  have h1' : 1 - ρ₀ ≤ 1 + ρ := by linarith [(abs_le.1 hρ).1]
  have hρ₀0 : 0 < 1 - ρ₀ := by linarith
  have hD'0 : 0 < D' := by rw [hD']; positivity
  have e : N' / D' - N / D = ((N' - N) - ρ * N) / (D * (1 + ρ)) := by
    rw [hD']; field_simp; ring
  rw [e, abs_div, abs_of_pos (by positivity : 0 < D * (1 + ρ))]
  have hnum : |(N' - N) - ρ * N| ≤ ν + ρ₀ * |N| := by
    calc _ ≤ |N' - N| + |ρ * N| := abs_sub _ _
      _ ≤ ν + ρ₀ * |N| := by rw [abs_mul]; gcongr
  have hden : D * (1 - ρ₀) ≤ D * (1 + ρ) := by gcongr
  have hnn : 0 ≤ ν + ρ₀ * |N| := (abs_nonneg _).trans hnum
  calc _ ≤ (ν + ρ₀ * |N|) / (D * (1 + ρ)) := by gcongr
    _ ≤ (ν + ρ₀ * |N|) / (D * (1 - ρ₀)) := by
        apply div_le_div_of_nonneg_left hnn (by positivity) hden

/-- **Far-field bound for a face's half solid angle with the numerator rule.** With
`D ≥ κ R³` (`κ > 0`), `|N| ≤ 6 R s²`, `|N̂ − N| ≤ 32 ε R s²` and `D̂` within relative `ρ₀`:
`|arctan (N̂/D̂) − arctan (N/D)| ≤ (32 ε + 6 ρ₀) / (κ (1 − ρ₀)) · (s/R)²`. Written for `R > 0`. -/
theorem omega_far_field {N D N' D' ε ρ ρ₀ R s κ : ℝ} (hR : 0 < R) (hκ : 0 < κ) (hD : κ * R ^ 3 ≤ D)
    (hρ₀ : ρ₀ < 1) (hρ : |ρ| ≤ ρ₀) (hρ₀0 : 0 ≤ ρ₀) (hD' : D' = D * (1 + ρ)) (hε : 0 ≤ ε)
    (hN : |N| ≤ 6 * (R * s * s)) (hν : |N' - N| ≤ 32 * ε * (R * s * s)) :
    |Real.arctan (N' / D') - Real.arctan (N / D)| ≤ (32 * ε + 6 * ρ₀) / (κ * (1 - ρ₀)) * (s / R) ^ 2 := by
  have hD0 : 0 < D := lt_of_lt_of_le (by positivity) hD
  refine (omega_error hD0 hρ₀ hρ hD' hν).trans ?_
  have hρ₀' : 0 < 1 - ρ₀ := by linarith
  have hnum : 32 * ε * (R * s * s) + ρ₀ * |N| ≤ (32 * ε + 6 * ρ₀) * (R * s * s) := by
    nlinarith [mul_nonneg hρ₀0 (sub_nonneg.2 hN), sq_nonneg s, mul_nonneg hR.le (mul_self_nonneg s)]
  have e : (32 * ε + 6 * ρ₀) / (κ * (1 - ρ₀)) * (s / R) ^ 2 =
      (32 * ε + 6 * ρ₀) * (R * s * s) / ((κ * R ^ 3) * (1 - ρ₀)) := by
    field_simp
  rw [e]
  have hRs : 0 ≤ R * s * s := by nlinarith [mul_nonneg hR.le (mul_self_nonneg s)]
  have hnn : 0 ≤ (32 * ε + 6 * ρ₀) * (R * s * s) := mul_nonneg (by linarith) hRs
  calc _ ≤ (32 * ε + 6 * ρ₀) * (R * s * s) / (D * (1 - ρ₀)) := by gcongr
    _ ≤ _ := by
        apply div_le_div_of_nonneg_left hnn (by positivity)
        gcongr

end PolyhedralGravity
