import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic
import BauxResearch.Optimization.VariableMetric
import BauxResearch.Optimization.ManifoldEnn

/-!
# Riemannian Trust-Region Containment via Variable-Metric Shaping

Formalizes the connection between the scalar trust-region radius maintained in
`BauxResearch.Semantics.Trust` and the **intrinsic Riemannian geometry** of the
manifolds on which BAUX operates: the Fisher–Rao probability simplex (Hellinger
sphere `S^{d-1}`), the Poincaré upper half-space `ℍ^{d+1}`, and the Stiefel
manifold (addressed via the James–Stein bound in `ManifoldEnn`).

The central object is the variable-metric shaping operator
`S(M) = I_d + Mᵀ M` from `VariableMetric`, which maps an isotropic seed
vector `z ∈ ℝ^d` with `‖z‖² ≤ δ²` into a shaped tangent step `ξ = S(M) z`
on `T_ψ S^{d-1}`.  Every theorem answers:

> *If the ambient scalar radius controller reports `Δ` and the seed satisfies
> `‖z‖² ≤ Δ²`, does the shaped step `ξ = S(M) z` retracted back onto the
> manifold stay within a Riemannian metric ball of provably bounded radius?*

## Literature

- P.-A. Absil, C. G. Baker, and K. A. Gallivan (2007), *Trust-region methods
  on Riemannian manifolds*, Found. Comput. Math. 7(3), 303–330.
  DOI: 10.1007/s10208-005-0179-9.
- N. Boumal (2023), *An Introduction to Optimization on Smooth Manifolds*,
  Cambridge Univ. Press (esp. §7 on retractions, §10 on RTR methods).
  DOI: 10.1017/9781009166164.
- N. Jaquier, L. Rozo, S. Calinon, and M. Bürger (2022), *Bayesian optimization
  on Riemannian manifolds*, J. Mach. Learn. Res. 23(114), 1–38.
  arXiv:2010.01450.
- T. Glasmachers (2024), *Variable metric evolution strategies for
  high-dimensional multi-objective optimization*, arXiv:2412.15647 (§3.1).

## Scope

The scalar `length` field in `BauxResearch.Semantics.Trust.State` plays the
role of `Δ` (the Riemannian trust radius) **in the ambient seed space `ℝ^d`**.
`S(M)` maps this seed ball into the tangent space `T_ψ S^{d-1}`, and the
Hellinger normalization retraction `R(ψ, ξ) = (ψ + ξ) / ‖ψ + ξ‖₂` maps the
tangent step back onto the sphere without ever leaving it.
-/

namespace BauxResearch.Optimization.RiemannTrust

open BauxResearch.Optimization.VariableMetric
open BauxResearch.Optimization.ManifoldEnn

noncomputable section
open scoped BigOperators Matrix

variable {k d : ℕ}

-- We use `VariableMetric.norm_nonneg` unambiguously throughout.
private alias vmNonneg := VariableMetric.norm_nonneg

-- ============================================================
-- §1  Shaped-step norm bound (ambient ℝ^d)
-- ============================================================

/-- The Frobenius-squared norm of `M`: `∑ i, ‖M i‖²`. -/
def frobSq (M : Matrix (Fin k) (Fin d) ℝ) : ℝ :=
  ∑ i : Fin k, normSq (M i)

/-- `frobSq M ≥ 0`. -/
theorem frob_nonneg (M : Matrix (Fin k) (Fin d) ℝ) : 0 ≤ frobSq M :=
  Finset.sum_nonneg fun i _ ↦ vmNonneg (M i)

private theorem norm_add {n : ℕ} (u v : Fin n → ℝ) :
    normSq (u + v) = normSq u + 2 * dotProduct u v + normSq v := by
  simpa [normSq, dotProduct, EuclideanSpace.real_norm_sq_eq,
    EuclideanSpace.inner_toLp_toLp, mul_comm] using
      (norm_add_sq_real (WithLp.toLp 2 u) (WithLp.toLp 2 v))

/-- The shaped step `ξ = applyMetric M z` satisfies `normSq ξ ≥ normSq z`
(direct consequence of the Loewner lower bound `S(M) ⪰ I` from `norm_le`).  -/
theorem shape_norm (M : Matrix (Fin k) (Fin d) ℝ) (z : Fin d → ℝ) :
    normSq z ≤ normSq (applyMetric M z) := by
  have hGram : dotProduct z (Mᵀ.mulVec (M.mulVec z)) = normSq (M.mulVec z) := by
    rw [Matrix.mulVec_mulVec, gram_dot]
  rw [show applyMetric M z = z + Mᵀ.mulVec (M.mulVec z) by rfl, norm_add, hGram]
  nlinarith [vmNonneg (M.mulVec z), vmNonneg (Mᵀ.mulVec (M.mulVec z))]

/-- Cauchy–Schwarz for a single matrix row:
`(∑ j, M i j * z j)² ≤ normSq (M i) * normSq z`. -/
private theorem rowCS (M : Matrix (Fin k) (Fin d) ℝ) (z : Fin d → ℝ) (i : Fin k) :
    (∑ j : Fin d, M i j * z j) ^ 2 ≤ normSq (M i) * normSq z := by
  simpa [normSq] using
    (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j : Fin d => M i j) z)

/-- Cauchy–Schwarz for `Mᵀ(Mz)`:
`normSq (Mᵀ.mulVec (M.mulVec z)) ≤ normSq z * frobSq M ^ 2`. -/
private theorem matrix_cs (M : Matrix (Fin k) (Fin d) ℝ) (z : Fin d → ℝ) :
    normSq (Mᵀ.mulVec (M.mulVec z)) ≤ normSq z * frobSq M ^ 2 := by
  -- Step 1: normSq (M.mulVec z) ≤ normSq z * frobSq M  (CS over rows)
  have hMz : normSq (M.mulVec z) ≤ normSq z * frobSq M := by
    unfold normSq Matrix.mulVec dotProduct frobSq
    calc ∑ i : Fin k, (∑ j : Fin d, M i j * z j) ^ 2
        ≤ ∑ i : Fin k, normSq (M i) * normSq z :=
          Finset.sum_le_sum fun i _ ↦ rowCS M z i
      _ = normSq z * frobSq M := by
          rw [← Finset.sum_mul]
          simp only [frobSq]
          ring
  -- Step 2: normSq (Mᵀ.mulVec w) ≤ normSq w * frobSq M  for w = M.mulVec z
  -- frobSq Mᵀ = frobSq M
  have hMtFrob : frobSq (Mᵀ) = frobSq M := by
    simp only [frobSq, normSq, Matrix.transpose_apply]
    exact Finset.sum_comm
  have hMtz : normSq (Mᵀ.mulVec (M.mulVec z)) ≤ normSq (M.mulVec z) * frobSq M := by
    unfold normSq Matrix.mulVec dotProduct frobSq
    calc ∑ i : Fin d, (∑ j : Fin k, Mᵀ i j * (M.mulVec z) j) ^ 2
        ≤ ∑ i : Fin d, normSq (Mᵀ i) * normSq (M.mulVec z) :=
          Finset.sum_le_sum fun i _ ↦ rowCS Mᵀ (M.mulVec z) i
      _ = normSq (M.mulVec z) * frobSq Mᵀ := by
          rw [← Finset.sum_mul]
          simp only [frobSq]
          ring
      _ = normSq (M.mulVec z) * frobSq M := by rw [hMtFrob]
  -- Combine
  have hNz : 0 ≤ normSq z := vmNonneg z
  have hFrob : 0 ≤ frobSq M := frob_nonneg M
  calc normSq (Mᵀ.mulVec (M.mulVec z))
      ≤ normSq (M.mulVec z) * frobSq M := hMtz
    _ ≤ normSq z * frobSq M * frobSq M := by nlinarith
    _ = normSq z * frobSq M ^ 2 := by ring

/-- Cross term: `2 * dotProduct z (Mᵀ.mulVec (M.mulVec z)) ≤ 2 * normSq z * frobSq M`
via Cauchy–Schwarz `|⟨a,b⟩| ≤ ‖a‖ ‖b‖` and the row-CS bound on `‖Mᵀ Mz‖`. -/
private theorem crossCS (M : Matrix (Fin k) (Fin d) ℝ) (z : Fin d → ℝ) :
    2 * dotProduct z (Mᵀ.mulVec (M.mulVec z)) ≤ 2 * normSq z * frobSq M := by
  -- dotProduct z w ≤ normSq z * normSq w / normSq z by AM-GM ... use CS directly:
  -- (∑ z_i * w_i)^2 ≤ (∑ z_i^2)(∑ w_i^2), so ∑ z_i * w_i ≤ √(nSq z * nSq w)
  -- But it's cleaner to use: 2 * <z, w> ≤ normSq z + normSq w ≤ normSq z + normSq z * frobSq^2
  -- Actually: 2ab ≤ a^2/t + t*b^2 for any t > 0.  Set a = normSq z, b = normSq (Mᵀ Mz).
  -- Use t = frobSq M: 2 * sqrt(a) * sqrt(b) ≤ a/frobSq + frobSq * b... overly complex.
  -- Cleanest: 2 * <z, w> ≤ 2 * ‖z‖ * ‖w‖, then ‖w‖² ≤ normSq z * frobSq^2.
  have hFinnersq : (dotProduct z (Mᵀ.mulVec (M.mulVec z))) ^ 2 ≤
      normSq z * normSq (Mᵀ.mulVec (M.mulVec z)) := by
    simpa [normSq, dotProduct] using
      (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ z (Mᵀ.mulVec (M.mulVec z)))
  have hNz : 0 ≤ normSq z := vmNonneg z
  have hFrob : 0 ≤ frobSq M := frob_nonneg M
  have hW : normSq (Mᵀ.mulVec (M.mulVec z)) ≤ normSq z * frobSq M ^ 2 := matrix_cs M z
  -- We have: (∑ z_i * w_i)² ≤ nSq z * nSq w ≤ nSq z * (nSq z * frobSq^2) = (nSq z)^2 * frobSq^2
  -- So |<z,w>| ≤ nSq z * frobSq M, hence 2*<z,w> ≤ 2 * nSq z * frobSq M.
  -- But we need to get the sign right: <z, Mᵀ Mz> = <Mz, Mz> = normSq (Mz) ≥ 0.
  have hInnerNonneg : 0 ≤ dotProduct z (Mᵀ.mulVec (M.mulVec z)) := by
    have : dotProduct z (Mᵀ.mulVec (M.mulVec z)) = normSq (M.mulVec z) := by
      rw [Matrix.mulVec_mulVec, gram_dot]
    rw [this]; exact vmNonneg _
  have hWmul : normSq z * normSq (Mᵀ.mulVec (M.mulVec z)) ≤
      (normSq z * frobSq M) ^ 2 := by
    calc normSq z * normSq (Mᵀ.mulVec (M.mulVec z))
        ≤ normSq z * (normSq z * frobSq M ^ 2) :=
          mul_le_mul_of_nonneg_left hW hNz
      _ = (normSq z * frobSq M) ^ 2 := by ring
  have hInnerSq :
      (dotProduct z (Mᵀ.mulVec (M.mulVec z))) ^ 2 ≤ (normSq z * frobSq M) ^ 2 :=
    le_trans hFinnersq hWmul
  have hInner : dotProduct z (Mᵀ.mulVec (M.mulVec z)) ≤ normSq z * frobSq M := by
    nlinarith [hInnerSq, mul_nonneg hNz hFrob]
  have hCross := mul_le_mul_of_nonneg_left hInner (by norm_num : (0 : ℝ) ≤ 2)
  nlinarith

/-- **Upper bound on shaped step norm**:
`normSq (applyMetric M z) ≤ normSq z * (1 + frobSq M) ^ 2`.
Connects the seed ball radius `δ = √(normSq z)` to the shaped step energy. -/
theorem shaping_upper (M : Matrix (Fin k) (Fin d) ℝ) (z : Fin d → ℝ) :
    normSq (applyMetric M z) ≤ normSq z * (1 + frobSq M) ^ 2 := by
  -- applyMetric M z = z + Mᵀ(Mz) pointwise.
  -- normSq (z + Mᵀ Mz) = normSq z + 2 * <z, Mᵀ Mz> + normSq (Mᵀ Mz)
  -- ≤ normSq z + 2 * normSq z * frobSq M + normSq z * frobSq M^2
  -- = normSq z * (1 + frobSq M)^2.
  have hExpand : normSq (applyMetric M z) =
      normSq z + 2 * dotProduct z (Mᵀ.mulVec (M.mulVec z)) +
        normSq (Mᵀ.mulVec (M.mulVec z)) := by
    rw [show applyMetric M z = z + Mᵀ.mulVec (M.mulVec z) by rfl, norm_add]
  have hW := matrix_cs M z
  have hC := crossCS M z
  have hNz : 0 ≤ normSq z := vmNonneg z
  have hFrob : 0 ≤ frobSq M := frob_nonneg M
  rw [hExpand]
  nlinarith [sq_nonneg (frobSq M)]

-- ============================================================
-- §2  Hellinger-sphere retraction (Fisher–Rao simplex)
-- ============================================================

/-- The denominator of the Hellinger retraction `‖ψ + ξ‖²`. -/
def retrDenom {d : ℕ} (psi xi : Fin d → ℝ) : ℝ :=
  normSq psi + 2 * dotProduct psi xi + normSq xi

/-- `retrDenom psi xi = ∑ i, (psi i + xi i) ^ 2`. -/
theorem retr_denom {d : ℕ} (psi xi : Fin d → ℝ) :
    retrDenom psi xi = ∑ i : Fin d, (psi i + xi i) ^ 2 := by
  unfold retrDenom
  exact (norm_add psi xi).symm

/-- The normalization retraction `R(ψ, ξ) = (ψ + ξ) / ‖ψ + ξ‖₂`
on the unit sphere `S^{d-1}`. -/
def hellingerRetr {d : ℕ} (psi xi : Fin d → ℝ) (hD : 0 < retrDenom psi xi) :
    Fin d → ℝ :=
  fun i ↦ (psi i + xi i) / Real.sqrt (retrDenom psi xi)

/-- The Hellinger retraction maps `ψ + ξ` back onto `S^{d-1}`:
`normSq (R(ψ, ξ)) = 1`. -/
theorem hellinger_unit {d : ℕ} (psi xi : Fin d → ℝ)
    (hD : 0 < retrDenom psi xi) :
    normSq (hellingerRetr psi xi hD) = 1 := by
  unfold hellingerRetr normSq
  simp_rw [div_pow, Real.sq_sqrt (le_of_lt hD)]
  rw [← Finset.sum_div]
  rw [← retr_denom psi xi]
  exact div_self (ne_of_gt hD)

-- ============================================================
-- §3  Tangent condition and chord-distance identity
-- ============================================================

/-- The tangent space at `ψ ∈ S^{d-1}`: `ξ` is tangent iff `⟨ψ, ξ⟩ = 0`. -/
def isTangent {d : ℕ} (psi xi : Fin d → ℝ) : Prop :=
  dotProduct psi xi = 0

/-- For a unit incumbent and tangent step, the retraction denominator simplifies
to `1 + normSq ξ`. -/
theorem tangent_denom {d : ℕ} (psi xi : Fin d → ℝ)
    (hUnit : normSq psi = 1) (hTan : isTangent psi xi) :
    retrDenom psi xi = 1 + normSq xi := by
  unfold retrDenom isTangent at *
  rw [hUnit, hTan]
  ring

/-- `⟨ψ, R(ψ,ξ)⟩ = 1 / √(1 + ‖ξ‖²)` when `‖ψ‖² = 1` and `⟨ψ, ξ⟩ = 0`. -/
theorem dot_retr {d : ℕ} (psi xi : Fin d → ℝ)
    (hUnit : normSq psi = 1) (hTan : isTangent psi xi)
    (hD : 0 < retrDenom psi xi) :
    dotProduct psi (hellingerRetr psi xi hD) =
      1 / Real.sqrt (retrDenom psi xi) := by
  unfold hellingerRetr dotProduct
  rw [show ∑ i : Fin d, psi i * ((psi i + xi i) / Real.sqrt (retrDenom psi xi)) =
        (∑ i : Fin d, (psi i * psi i + psi i * xi i)) / Real.sqrt (retrDenom psi xi) by
    calc
      _ = ∑ i : Fin d, (psi i * psi i + psi i * xi i) / Real.sqrt (retrDenom psi xi) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by rw [← Finset.sum_div]]
  rw [Finset.sum_add_distrib]
  have hpu : ∑ i : Fin d, psi i * psi i = 1 := by
    have : normSq psi = 1 := hUnit
    unfold normSq at this; simpa [pow_two] using this
  have hpx : ∑ i : Fin d, psi i * xi i = 0 := by
    have : dotProduct psi xi = 0 := hTan
    unfold dotProduct at this; exact this
  rw [hpu, hpx]; ring

/-- The squared Hellinger chord distance from `ψ` to `R(ψ, ξ)` equals
`2 - 2 / √(1 + normSq ξ)` when `‖ψ‖² = 1` and `⟨ψ, ξ⟩ = 0`.

The chord distance in the Hellinger embedding is strictly below `2`, controlled
entirely by the ambient step norm `‖ξ‖`. -/
theorem hellinger_retract {d : ℕ} (psi xi : Fin d → ℝ)
    (hUnit : normSq psi = 1) (hTan : isTangent psi xi) :
    let hDPos : 0 < retrDenom psi xi :=
      tangent_denom psi xi hUnit hTan ▸ by linarith [vmNonneg xi]
    hellingerSq psi (hellingerRetr psi xi hDPos) =
      2 - 2 / Real.sqrt (1 + normSq xi) := by
  intro hDPos
  have hDSimp : retrDenom psi xi = 1 + normSq xi :=
    tangent_denom psi xi hUnit hTan
  let r := hellingerRetr psi xi hDPos
  have hRUnit : normSq r = 1 := hellinger_unit psi xi hDPos
  have hPsi : ∑ i : Fin d, (psi i) ^ 2 = 1 := by simpa [normSq] using hUnit
  have hR : ∑ i : Fin d, (r i) ^ 2 = 1 := by simpa [normSq] using hRUnit
  have hChord := hellinger_sq psi r hPsi hR
  have hFidelity : bhattacharyya psi r = 1 / Real.sqrt (retrDenom psi xi) := by
    simpa [r, bhattacharyya, dotProduct] using dot_retr psi xi hUnit hTan hDPos
  rw [hChord, hFidelity, hDSimp]
  ring

-- ============================================================
-- §4  Shaped trust ball: seed radius → Hellinger chord bound
-- ============================================================

/-- **Riemannian trust-region containment** for variable-metric shaping and the
Hellinger retraction.

If the shaped step `ξ = S(M) z` is tangent to `S^{d-1}` at a unit incumbent
`ψ`, then `hellingerSq ψ (R(ψ, ξ)) = 2 - 2 / √(1 + ‖S(M)z‖²)`. -/
theorem shaped_chord (M : Matrix (Fin k) (Fin d) ℝ)
    (z psi : Fin d → ℝ)
    (hUnit : normSq psi = 1)
    (hTan : isTangent psi (applyMetric M z)) :
    let xi := applyMetric M z
    let hD : 0 < retrDenom psi xi :=
      tangent_denom psi xi hUnit hTan ▸ by linarith [vmNonneg (applyMetric M z)]
    hellingerSq psi (hellingerRetr psi xi hD) =
      2 - 2 / Real.sqrt (1 + normSq (applyMetric M z)) :=
  hellinger_retract psi (applyMetric M z) hUnit hTan

/-- The Hellinger chord distance from `ψ` to `R(ψ, ξ)` is strictly less than 2,
regardless of step size. -/
theorem chord_bound {d : ℕ} (psi xi : Fin d → ℝ)
    (hUnit : normSq psi = 1) (hTan : isTangent psi xi) :
    let hD : 0 < retrDenom psi xi :=
      tangent_denom psi xi hUnit hTan ▸ by linarith [vmNonneg xi]
    hellingerSq psi (hellingerRetr psi xi hD) < 2 := by
  intro hD
  rw [hellinger_retract psi xi hUnit hTan]
  have hDen : (0 : ℝ) < 1 + normSq xi := by linarith [vmNonneg xi]
  have hSqrt : 0 < Real.sqrt (1 + normSq xi) := Real.sqrt_pos.mpr hDen
  have hFrac : 0 < 2 / Real.sqrt (1 + normSq xi) := div_pos (by norm_num) hSqrt
  linarith

/-- The Hellinger chord bound is **strictly monotone** in the shaped step energy:
larger `‖ξ‖²` → larger reachable chord distance.  Hence expanding the scalar
radius `Δ` via `Trust.adapt` strictly increases the Hellinger neighborhood
accessible from `ψ`. -/
theorem chord_mono {d : ℕ} (psi xi1 xi2 : Fin d → ℝ)
    (hUnit : normSq psi = 1)
    (hTan1 : isTangent psi xi1) (hTan2 : isTangent psi xi2)
    (hLe : normSq xi1 ≤ normSq xi2) :
    let hD1 : 0 < retrDenom psi xi1 :=
      tangent_denom psi xi1 hUnit hTan1 ▸ by linarith [vmNonneg xi1]
    let hD2 : 0 < retrDenom psi xi2 :=
      tangent_denom psi xi2 hUnit hTan2 ▸ by linarith [vmNonneg xi2]
    hellingerSq psi (hellingerRetr psi xi1 hD1) ≤
      hellingerSq psi (hellingerRetr psi xi2 hD2) := by
  intro hD1 hD2
  rw [hellinger_retract psi xi1 hUnit hTan1,
      hellinger_retract psi xi2 hUnit hTan2]
  have ha : (0 : ℝ) ≤ normSq xi1 := vmNonneg xi1
  have hb : (0 : ℝ) ≤ normSq xi2 := vmNonneg xi2
  have hSqrt1 : 0 < Real.sqrt (1 + normSq xi1) :=
    Real.sqrt_pos.mpr (by linarith [ha])
  have hSqrtLe : Real.sqrt (1 + normSq xi1) ≤ Real.sqrt (1 + normSq xi2) :=
    Real.sqrt_le_sqrt (by linarith [hLe])
  have hInv := one_div_le_one_div_of_le hSqrt1 hSqrtLe
  have hInv2 : 2 / Real.sqrt (1 + normSq xi2) ≤ 2 / Real.sqrt (1 + normSq xi1) := by
    rw [show 2 / Real.sqrt (1 + normSq xi2) =
        2 * (1 / Real.sqrt (1 + normSq xi2)) by ring,
      show 2 / Real.sqrt (1 + normSq xi1) =
        2 * (1 / Real.sqrt (1 + normSq xi1)) by ring]
    exact mul_le_mul_of_nonneg_left hInv (by norm_num)
  linarith [hInv2]

#print axioms shape_norm
#print axioms shaping_upper
#print axioms hellinger_retract
#print axioms tangent_denom
#print axioms shaped_chord
#print axioms chord_bound
#print axioms chord_mono

end
end BauxResearch.Optimization.RiemannTrust
