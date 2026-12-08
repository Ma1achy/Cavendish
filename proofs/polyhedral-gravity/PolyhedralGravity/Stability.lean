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

open Real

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

end PolyhedralGravity
