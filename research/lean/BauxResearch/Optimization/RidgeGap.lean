module

public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic

/-! Local block ridge optimality in exact real arithmetic.
For the orientation in emit_kacz, D is the transpose of the operator correction,
X is the block of observed inputs and R is its current target residual.
-/

@[expose] public section
noncomputable section
namespace BauxResearch.Optimization.RidgeGap

open Matrix

variable {r d p : Type*} [Fintype r] [Fintype d] [Fintype p]

/-- Squared Frobenius norm. -/
def energy (A : Matrix r p ℝ) : ℝ := (Aᵀ * A).trace

theorem energy_nonneg (A : Matrix r p ℝ) : 0 ≤ energy A := by
  simpa only [energy, conjTranspose_eq_transpose_of_trivial] using
    (posSemidef_conjTranspose_mul_self A).trace_nonneg

def cost (X : Matrix r d ℝ) (R : Matrix r p ℝ) (τ : ℝ) (D : Matrix d p ℝ) : ℝ :=
  energy (X * D - R) + τ * energy D

variable (X : Matrix r d ℝ) (R U : Matrix r p ℝ) (τ : ℝ)

/-- Residual of the small system, using the effective diagonal shift. -/
def defect : Matrix r p ℝ := X * (Xᵀ * U) - R + τ • U

private theorem expand (A B : Matrix r p ℝ) :
    energy (A + B) = energy A + energy B + 2 * (Aᵀ * B).trace := by
  have h : (Bᵀ * A).trace = (Aᵀ * B).trace := by
    rw [← trace_transpose (Bᵀ * A), transpose_mul, transpose_transpose]
  simp only [energy, transpose_add, Matrix.add_mul, Matrix.mul_add, trace_add, h]
  ring

/-- No exact solve or rank hypothesis. H is an arbitrary competing displacement. -/
theorem balance (H : Matrix d p ℝ) :
    cost X R τ (Xᵀ * U + H) + energy (defect X R U τ) =
      cost X R τ (Xᵀ * U) + energy (defect X R U τ + X * H) + τ * energy H := by
  have h : X * (Xᵀ * U + H) - R = X * (Xᵀ * U) - R + X * H := by
    rw [Matrix.mul_add]
    abel
  unfold cost
  rw [h, expand, expand (Xᵀ * U) H, expand (defect X R U τ)]
  unfold defect
  simp only [transpose_add, transpose_smul, transpose_mul, transpose_transpose,
    Matrix.add_mul, Matrix.smul_mul, Matrix.mul_assoc, trace_add, trace_smul, smul_eq_mul]
  ring

/-- A residual certificate against every dense competitor, including the optimum. -/
theorem gap (D : Matrix d p ℝ) :
    cost X R τ (Xᵀ * U) + τ * energy (D - Xᵀ * U) ≤
      cost X R τ D + energy (defect X R U τ) := by
  have h := balance X R U τ (D - Xᵀ * U)
  rw [add_sub_cancel] at h
  rw [h]
  gcongr
  exact le_add_of_nonneg_right (energy_nonneg _)

theorem certificate (hτ : 0 ≤ τ) (D : Matrix d p ℝ) :
    cost X R τ (Xᵀ * U) - cost X R τ D ≤ energy (defect X R U τ) := by
  linarith [gap X R U τ D, mul_nonneg hτ (energy_nonneg (D - Xᵀ * U))]

omit [Fintype p] in
/-- The certificate needs only the stored block Gram matrix and the small solve output. -/
theorem smallGram : defect X R U τ = (X * Xᵀ) * U - R + τ • U := by
  rw [Matrix.mul_assoc]
  rfl

/-- Existence and strict optimality for a positive shift, even for singular inputs. -/
theorem optimum (hτ : 0 < τ) :
    ∃ Z : Matrix r p ℝ, defect X R Z τ = 0 ∧
      ∀ D : Matrix d p ℝ, D ≠ Xᵀ * Z → cost X R τ (Xᵀ * Z) < cost X R τ D := by
  classical
  let K := X * Xᵀ + τ • (1 : Matrix r r ℝ)
  have hp : K.PosDef := by
    have h : (X * Xᵀ).PosSemidef := by
      simpa only [conjTranspose_eq_transpose_of_trivial] using
        posSemidef_self_mul_conjTranspose X
    exact PosDef.posSemidef_add h (PosDef.one.smul hτ)
  let Z := K⁻¹ * R
  have hz : K * Z = R := by
    unfold Z
    rw [← Matrix.mul_assoc, K.mul_nonsing_inv (K.isUnit_iff_isUnit_det.mp hp.isUnit),
      Matrix.one_mul]
  have he : defect X R Z τ = 0 := by
    unfold K at hz
    rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] at hz
    rw [smallGram, sub_add_eq_add_sub, hz, sub_self]
  refine ⟨Z, he, ?_⟩
  intro D hd
  have hn : energy (D - Xᵀ * Z) ≠ 0 := by
    simpa only [energy, conjTranspose_eq_transpose_of_trivial] using
      mt (trace_conjTranspose_mul_self_eq_zero_iff (A := D - Xᵀ * Z)).mp (sub_ne_zero.mpr hd)
  have hg := gap X R Z τ D
  have hzero : energy (0 : Matrix r p ℝ) = 0 := by simp [energy]
  rw [he, hzero, add_zero] at hg
  exact lt_of_lt_of_le (lt_add_of_pos_right _ (mul_pos hτ
    (lt_of_le_of_ne (energy_nonneg _) (Ne.symm hn)))) hg

/-- Two scalar layers start at weights (1,1), with target 1 + 2t and unit ridge.
Holding the other weight fixed, either local subproblem has unique minimizer t. -/
theorem localStep (t z : ℝ) (hz : z ≠ t) :
    ((1 + t) - (1 + 2 * t)) ^ 2 + t ^ 2 <
      ((1 + z) - (1 + 2 * t)) ^ 2 + z ^ 2 := by
  nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hz)]

/-- Committing both local optima at once worsens squared output error exactly above
this threshold for positive t. The mixed term t² is absent from both local fits. -/
theorem jointStep (t : ℝ) (ht : 0 < t) :
    (1 - (1 + 2 * t)) ^ 2 < ((1 + t) * (1 + t) - (1 + 2 * t)) ^ 2 ↔ 2 < t := by
  rw [show (1 - (1 + 2 * t)) ^ 2 = t ^ 2 * 4 by ring,
    show ((1 + t) * (1 + t) - (1 + 2 * t)) ^ 2 = t ^ 2 * t ^ 2 by ring,
    mul_lt_mul_iff_right₀ (sq_pos_of_pos ht)]
  constructor
  · intro h
    nlinarith
  · intro h
    nlinarith

/-- At target 9 each separate update reduces error, but their combination quadruples it. -/
theorem overshoot :
    (5 * 1 - 9 : ℝ) ^ 2 = 16 ∧ (1 * 1 - 9 : ℝ) ^ 2 = 64 ∧
      (5 * 5 - 9 : ℝ) ^ 2 = 256 := by norm_num

/-- No fixed positive multiplier protects all targets in this family. For any
multiplier a choose t = 4/a². Even the damped product overshoots the target. -/
theorem fixedStep (a : ℝ) (ha : 0 < a) :
    ∃ t : ℝ, 0 < t ∧ (1 - (1 + 2 * t)) ^ 2 <
      ((1 + a * t) * (1 + a * t) - (1 + 2 * t)) ^ 2 := by
  let t := 4 / a ^ 2
  have ht : 0 < t := by unfold t; positivity
  have hs : a ^ 2 * t = 4 := by unfold t; field_simp
  have he : (1 + a * t) * (1 + a * t) - (1 + 2 * t) = 2 * t + 2 * a * t := by
    linear_combination t * hs
  refine ⟨t, ht, ?_⟩
  rw [he, show (1 - (1 + 2 * t)) ^ 2 = (2 * t) ^ 2 by ring]
  exact pow_lt_pow_left₀ (by nlinarith [mul_pos ha ht]) (by positivity) (by decide)

/-- Dense MAC counts for the residual product G U versus applying X to Xᵀ U.
The Gram G and correction Xᵀ U are already available. Reductions and traffic excluded. -/
theorem workRatio (rows width cols : ℕ) :
    (rows * rows * cols) * width = (rows * width * cols) * rows := by ring

#print axioms fixedStep
#print axioms certificate
#print axioms optimum
#print axioms localStep
#print axioms jointStep
#print axioms overshoot

section Pair

variable (A B : Matrix r d ℝ) (C D : Matrix d p ℝ) (Y : Matrix r p ℝ)

/-- Interpolate two layer states with the same scalar at both layers. -/
def mix (s : ℝ) (M N : Matrix r d ℝ) := M + s • (N - M)

private theorem mixBound (M N : Matrix r p ℝ) {s : ℝ} (hs : 0 ≤ s) (h1 : s ≤ 1) :
    energy (mix s M N) ≤ (1 - s) * energy M + s * energy N := by
  have h : energy (mix s M N) + s * (1 - s) * energy (N - M) =
      (1 - s) * energy M + s * energy N := by
    have hn : energy N = energy M + energy (N - M) + 2 * (Mᵀ * (N - M)).trace := by
      rw [← expand, add_sub_cancel]
    rw [mix, expand, hn]
    simp only [energy, transpose_smul, Matrix.smul_mul, Matrix.mul_smul, trace_smul, smul_eq_mul]
    ring
  exact (le_add_of_nonneg_right
    (mul_nonneg (mul_nonneg hs (sub_nonneg.mpr h1)) (energy_nonneg _))).trans_eq h

def loss (M : Matrix r d ℝ) (N : Matrix d p ℝ) (target : Matrix r p ℝ) :=
  energy (M * N - target)

/-- A two-layer squared-loss bound from the four forward evaluations. -/
theorem corners {s : ℝ} (hs : 0 ≤ s) (h1 : s ≤ 1) :
    loss (mix s A B) (mix s C D) Y ≤
      (1 - s) * ((1 - s) * loss A C Y + s * loss A D Y) +
      s * ((1 - s) * loss B C Y + s * loss B D Y) := by
  have left (N : Matrix d p ℝ) :
      mix s A B * N - Y = mix s (A * N - Y) (B * N - Y) := by
    simp only [mix, Matrix.add_mul, Matrix.smul_mul, Matrix.sub_mul, sub_sub_sub_cancel_right]
    abel
  have right (M : Matrix r d ℝ) :
      M * mix s C D - Y = mix s (M * C - Y) (M * D - Y) := by
    simp only [mix, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_sub, sub_sub_sub_cancel_right]
    abel
  unfold loss
  rw [left, right A, right B]
  exact (mixBound _ _ hs h1).trans (add_le_add
    (mul_le_mul_of_nonneg_left (mixBound _ _ hs h1) (sub_nonneg.mpr h1))
    (mul_le_mul_of_nonneg_left (mixBound _ _ hs h1) hs))

/-- Strict joint improvement from a positive sum of the two unilateral gains.
The four losses use the same batch and target. No derivatives or line search. -/
theorem jointGain (g h : ℝ)
    (hg : g = 2 * loss A C Y - loss A D Y - loss B C Y)
    (hh : loss B D Y - loss A C Y ≤ h) (hp : 0 < g) (hn : 0 ≤ h) :
    let s := g / (2 * (g + h))
    loss (mix s A B) (mix s C D) Y ≤ loss A C Y - s * g / 2 := by
  let s := g / (2 * (g + h))
  have hs : 0 < s := by unfold s; positivity
  have h1 : s ≤ 1 := by
    unfold s
    exact (div_le_iff₀ (by positivity)).mpr (by linarith)
  have he : s * (2 * (g + h)) = g := div_mul_cancel₀ _ (by positivity)
  change loss (mix s A B) (mix s C D) Y ≤ loss A C Y - s * g / 2
  refine (corners A B C D Y hs.le h1).trans ?_
  have hq := mul_le_mul_of_nonneg_left hh (sq_nonneg s)
  linarith only [hq, congrArg (fun x : ℝ ↦ s * x) he,
    congrArg (fun x : ℝ ↦ s * (1 - s) * x) hg]

#print axioms jointGain

end Pair

end BauxResearch.Optimization.RidgeGap
end
