/-
A step towards the divergence theorem for a body that is a union of boxes (a voxel body).

Mathlib's divergence theorem is for one box. Here, a finite family of boxes `(lo k, hi k]` (half-open,
so that they can be disjoint as sets and still share faces) is glued: the potential of their union
at a point `p` outside every box is the sum over the boxes of `box_potential`'s face integrals.

`voxel_potential`: `∫_V dV/r = Σ_k Σ_i (½ h_{k,i}⁺ ∫_{F_{k,i}⁺} dS/r − ½ h_{k,i}⁻ ∫_{F_{k,i}⁻} dS/r)`.

What is **not** done: the faces that two boxes share appear twice, with opposite normals and equal
integrals, so they cancel and the sum collapses to the faces of the *boundary* of `V` only. That
combinatorial step (matching shared faces) is not formalised. It is why a general polyhedron still
needs the divergence theorem as a hypothesis (`Polyhedron.lean`).
-/
import Mathlib
import PolyhedralGravity.Box

open MeasureTheory Set

namespace PolyhedralGravity

/-- The half-open box `(lo, hi]`. -/
def ioc (lo hi : Fin 3 → ℝ) : Set (Fin 3 → ℝ) := Set.pi univ fun i => Ioc (lo i) (hi i)

lemma measurableSet_ioc (lo hi : Fin 3 → ℝ) : MeasurableSet (ioc lo hi) :=
  MeasurableSet.univ_pi fun _ => measurableSet_Ioc

lemma ioc_subset_Icc (lo hi : Fin 3 → ℝ) : ioc lo hi ⊆ Icc lo hi := fun _ hx =>
  ⟨fun i => (hx i (mem_univ i)).1.le, fun i => (hx i (mem_univ i)).2⟩

/-- **Potential of a union of disjoint boxes, as the sum of the boxes' face integrals.** -/
theorem voxel_potential {ι : Type*} (t : Finset ι) (lo hi : ι → Fin 3 → ℝ) (p : Fin 3 → ℝ)
    (hle : ∀ k ∈ t, lo k ≤ hi k) (hp : ∀ k ∈ t, p ∉ Icc (lo k) (hi k))
    (hdisj : (t : Set ι).PairwiseDisjoint fun k => ioc (lo k) (hi k)) :
    ∫ q in ⋃ k ∈ t, ioc (lo k) (hi k), 1 / edist p q =
      ∑ k ∈ t, ∑ i : Fin 3,
        (((hi k) i - p i) / 2 * (∫ y in Icc (lo k ∘ i.succAbove) (hi k ∘ i.succAbove),
            1 / edist p (i.insertNth ((hi k) i) y)) -
          ((lo k) i - p i) / 2 * (∫ y in Icc (lo k ∘ i.succAbove) (hi k ∘ i.succAbove),
            1 / edist p (i.insertNth ((lo k) i) y))) := by
  have hint : ∀ k ∈ t, IntegrableOn (fun q => 1 / edist p q) (ioc (lo k) (hi k)) := fun k hk =>
    (((continuousOn_inv_edist_Icc (hp k hk)).integrableOn_compact isCompact_Icc)).mono_set
      (ioc_subset_Icc _ _)
  rw [integral_biUnion_finset t (fun k _ => measurableSet_ioc _ _) hdisj hint]
  apply Finset.sum_congr rfl
  intro k hk
  have hae : ioc (lo k) (hi k) =ᵐ[volume] Icc (lo k) (hi k) := by
    unfold ioc
    exact Measure.univ_pi_Ioc_ae_eq_Icc
  rw [setIntegral_congr_set hae]
  exact box_potential (hle k hk) (hp k hk)

end PolyhedralGravity
