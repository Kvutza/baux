module

public import BauxResearch.Optimization.PolyPolar
import Mathlib.Tactic

/-!
# Gauge-Invariant Spectral Polar Descent (`GaugePolar`)

Exact gauge, noise, damping, centering and polylog-ratio algebra for diagonal
row/column reparametrizations of the spectral polar update:

1. `gauge_descent`: diagonal rescaling is an isometry for the Frobenius inner
   product, so descent alignment transfers between natural and pulled-back
   coordinates.
2. `gauge_equiv`: the induced normalized metric is exactly invariant under
   diagonal rescaling of the weights, while the update twists by the expected
   inverse diagonal factors.
3. `split_noise` / `split_var`: the exact parallelogram identity for the
   symmetric/antisymmetric split, and the zero-backprop split-token variance
   estimator when the two noise tokens are Frobenius-orthogonal.
4. `rel_damp`: the relative damped polar coefficient is nonnegative, contractive,
   bounded by `σ / τ`, gives `5×` bulk variance reduction once `σ ≤ τ / 2`, and
   has no dead zone.
5. `router_center`: row-mean centering removes the rank-one shared-direction
   bias and preserves every pairwise token difference.
6. `polylog_ratio`: the cubic polylog normalization cancels exactly and is
   strictly larger than one in the polylog regime.
-/

namespace BauxResearch.Optimization.GaugePolar

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar BauxResearch.Optimization.PolyPolar
open scoped BigOperators

/-! ### Bilinearity helpers for the Frobenius form -/

lemma frob_addl {m n : Type*} [Fintype m] [Fintype n] (A B C : Matrix m n ℝ) :
    frobInner (A + B) C = frobInner A C + frobInner B C := by
  simp [frobInner, Matrix.transpose_add, Matrix.add_mul, Matrix.trace_add]

lemma frob_addr {m n : Type*} [Fintype m] [Fintype n] (A B C : Matrix m n ℝ) :
    frobInner A (B + C) = frobInner A B + frobInner A C := by
  simp [frobInner, Matrix.mul_add, Matrix.trace_add]

lemma frob_subl {m n : Type*} [Fintype m] [Fintype n] (A B C : Matrix m n ℝ) :
    frobInner (A - B) C = frobInner A C - frobInner B C := by
  simp [frobInner, Matrix.transpose_sub, Matrix.sub_mul, Matrix.trace_sub]

lemma frob_subr {m n : Type*} [Fintype m] [Fintype n] (A B C : Matrix m n ℝ) :
    frobInner A (B - C) = frobInner A B - frobInner A C := by
  simp [frobInner, Matrix.mul_sub, Matrix.trace_sub]

lemma frob_smull {m n : Type*} [Fintype m] [Fintype n] (a : ℝ) (A B : Matrix m n ℝ) :
    frobInner (a • A) B = a * frobInner A B := by
  simp [frobInner, Matrix.transpose_smul, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul]

lemma frob_smulr {m n : Type*} [Fintype m] [Fintype n] (a : ℝ) (A B : Matrix m n ℝ) :
    frobInner A (a • B) = a * frobInner A B := by
  simp [frobInner, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]

lemma frobSwap {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    frobInner A B = frobInner B A := by
  unfold frobInner
  rw [← Matrix.trace_transpose (Aᵀ * B), Matrix.transpose_mul, Matrix.transpose_transpose]

lemma frobsq_smul {m n : Type*} [Fintype m] [Fintype n] (a : ℝ) (A : Matrix m n ℝ) :
    frobSq (a • A) = a ^ 2 * frobSq A := by
  unfold frobSq
  rw [frob_smull, frob_smulr]
  ring

lemma frobsq_add {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    frobSq (A + B) = frobSq A + 2 * frobInner A B + frobSq B := by
  unfold frobSq
  rw [frob_addl, frob_addr, frob_addr, frobSwap B A]
  ring

lemma frobsq_sub {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    frobSq (A - B) = frobSq A - 2 * frobInner A B + frobSq B := by
  unfold frobSq
  rw [frob_subl, frob_subr, frob_subr, frobSwap B A]
  ring

/-! ### Diagonal gauges -/

/-- Diagonal inverse square-root gauge `diag(1 / sqrt(v))`. -/
def invHalf {m : Type*} [DecidableEq m] (v : m → ℝ) : Matrix m m ℝ :=
  Matrix.diagonal (fun i ↦ 1 / Real.sqrt (v i))

lemma frobDiag {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (a : m → ℝ) (b : n → ℝ) (X Y : Matrix m n ℝ) :
    frobInner X (Matrix.diagonal a * Y * Matrix.diagonal b) =
      frobInner (Matrix.diagonal a * X * Matrix.diagonal b) Y := by
  rw [frob_sum, frob_sum]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  simp only [Matrix.mul_diagonal, Matrix.diagonal_mul]
  ring

/-- Pointwise form of the square-root gauge rescaling identity. -/
lemma invhalf_pt {m : Type*} {a v : m → ℝ} (ha : ∀ i, 0 < a i) (i : m) :
    (1 : ℝ) / Real.sqrt ((a i) ^ 2 * v i) = (a i)⁻¹ * (1 / Real.sqrt (v i)) := by
  rw [Real.sqrt_mul (sq_nonneg (a i)), Real.sqrt_sq (le_of_lt (ha i)), one_div, one_div,
    _root_.mul_inv_rev]
  exact mul_comm _ _

/-- The inverse square-root gauge is multiplicative under positive rescaling. -/
lemma invhalf_scale {m : Type*} [Fintype m] [DecidableEq m] {a v : m → ℝ}
    (ha : ∀ i, 0 < a i) :
    invHalf (fun i ↦ (a i) ^ 2 * v i) =
      Matrix.diagonal (fun i ↦ (a i)⁻¹) * invHalf v := by
  unfold invHalf
  rw [Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  exact invhalf_pt ha i

/-- A scalar gauge entry cancels against its two positive diagonal factors. -/
lemma scaleEntry (x y u m v : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) :
    x⁻¹ * u * (x * m * y) * (y⁻¹ * v) = u * m * v := by
  field_simp [hx, hy]

/-! ### 1. Gauge isometry for descent alignment -/

/-- Frobenius isometry of a diagonal gauge:
`⟨M, D_r U D_c⟩_F = ⟨D_r M D_c, U⟩_F`. Hence any descent alignment of the
normalized update transfers verbatim to the pulled-back update. -/
theorem gauge_descent {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M U : Matrix m n ℝ) (r : m → ℝ) (c : n → ℝ)
    (hr : ∀ i, 0 < r i) (hc : ∀ j, 0 < c j) :
    frobInner M (invHalf r * U * invHalf c) = frobInner (invHalf r * M * invHalf c) U := by
  have _ := hr
  have _ := hc
  simpa only [invHalf] using
    frobDiag (fun i ↦ 1 / Real.sqrt (r i)) (fun j ↦ 1 / Real.sqrt (c j)) M U

/-! ### 2. Exact gauge equivalence -/

/-- Exact invariance of the gauge-normalized metric and twist of the update under
positive diagonal rescaling `M₂ = D_a M D_b`. -/
theorem gauge_equiv {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M U : Matrix m n ℝ) (a : m → ℝ) (b : n → ℝ) (r : m → ℝ) (c : n → ℝ)
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) :
    invHalf (fun i ↦ (a i) ^ 2 * r i) *
        (Matrix.diagonal a * M * Matrix.diagonal b) *
          invHalf (fun j ↦ (b j) ^ 2 * c j) =
      invHalf r * M * invHalf c ∧
    invHalf (fun i ↦ (a i) ^ 2 * r i) * U * invHalf (fun j ↦ (b j) ^ 2 * c j) =
      Matrix.diagonal (fun i ↦ (a i)⁻¹) * (invHalf r * U * invHalf c) *
        Matrix.diagonal (fun j ↦ (b j)⁻¹) := by
  have hR := invhalf_scale (a := a) (v := r) ha
  have hC := invhalf_scale (a := b) (v := c) hb
  constructor
  · rw [hR, hC]
    apply Matrix.ext
    intro i j
    simp only [invHalf, Matrix.mul_diagonal, Matrix.diagonal_mul,
      Matrix.diagonal_mul_diagonal]
    exact scaleEntry (a i) (b j) (1 / Real.sqrt (r i)) (M i j) (1 / Real.sqrt (c j))
      (ha i).ne' (hb j).ne'
  · have hswap : Matrix.diagonal (fun j ↦ (b j)⁻¹) * invHalf c =
        invHalf c * Matrix.diagonal (fun j ↦ (b j)⁻¹) := by
      unfold invHalf
      rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
      congr 1
      funext j
      ring
    rw [hR, hC, hswap]
    simp only [Matrix.mul_assoc]

/-! ### 3. Exact split-token noise algebra -/

/-- Parallelogram identity for the symmetric/antisymmetric split of two noise
tokens: the split is an exact orthogonal decomposition of squared Frobenius
energy. -/
theorem split_noise {m n : Type*} [Fintype m] [Fintype n]
    (G1 G2 : Matrix m n ℝ) :
    frobSq ((1 / 2 : ℝ) • (G1 + G2)) + frobSq ((1 / 2 : ℝ) • (G1 - G2)) =
      (1 / 2 : ℝ) * (frobSq G1 + frobSq G2) := by
  simp only [frobsq_smul, frobsq_add, frobsq_sub]
  ring

/-- Zero-backprop split-token variance estimator: if the two tokens share a
common mean `Gstar` and have Frobenius-orthogonal noise `Z1, Z2`, then the
centered split average has exactly the split-difference variance. -/
theorem split_var {m n : Type*} [Fintype m] [Fintype n]
    (Gstar G1 G2 Z1 Z2 : Matrix m n ℝ)
    (h1 : G1 = Gstar + Z1) (h2 : G2 = Gstar + Z2)
    (hZ : frobInner Z1 Z2 = 0) :
    frobSq ((1 / 2 : ℝ) • (G1 + G2) - Gstar) =
      frobSq ((1 / 2 : ℝ) • (G1 - G2)) := by
  have hG : (1 / 2 : ℝ) • (G1 + G2) - Gstar = (1 / 2 : ℝ) • (Z1 + Z2) := by
    rw [h1, h2]
    ext i j
    simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  have hD : (1 / 2 : ℝ) • (G1 - G2) = (1 / 2 : ℝ) • (Z1 - Z2) := by
    rw [h1, h2]
    ext i j
    simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  rw [hG, hD]
  simp only [frobsq_smul, frobsq_add, frobsq_sub, hZ]
  ring

/-! ### 4. Relative damping -/

/-- Relative damped polar coefficient `φ = σ / sqrt(σ² + τ²)`: it is a
nonnegative contraction, bounded by `σ / τ`, gives `1/5` bulk variance beyond
the `σ ≤ τ / 2` regime, and never stalls for positive signal. -/
theorem rel_damp (σ τ : ℝ) (hσ : 0 ≤ σ) (hτ : 0 < τ) :
    let φ := σ / Real.sqrt (σ ^ 2 + τ ^ 2)
    (0 ≤ φ ∧ φ < 1) ∧ φ ≤ σ / τ ∧ (σ ≤ τ / 2 → φ ^ 2 ≤ 1 / 5) ∧
      (0 < σ → 0 < σ * φ) := by
  intro φ
  dsimp only [φ]
  have hden : 0 < σ ^ 2 + τ ^ 2 := by nlinarith [sq_nonneg σ, sq_pos_of_pos hτ]
  have hs : 0 < Real.sqrt (σ ^ 2 + τ ^ 2) := Real.sqrt_pos.mpr hden
  have hσs : σ < Real.sqrt (σ ^ 2 + τ ^ 2) := by
    rw [Real.lt_sqrt hσ]
    nlinarith [sq_pos_of_pos hτ]
  have hτs : τ ≤ Real.sqrt (σ ^ 2 + τ ^ 2) := by
    rw [Real.le_sqrt (le_of_lt hτ) hden.le]
    nlinarith [sq_nonneg σ]
  refine ⟨⟨div_nonneg hσ hs.le, ?_⟩, ?_, ?_, ?_⟩
  · rw [div_lt_one hs]
    exact hσs
  · exact div_le_div_of_nonneg_left hσ hτ hτs
  · intro hσ2
    rw [div_pow]
    have hsq : (Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 = σ ^ 2 + τ ^ 2 := Real.sq_sqrt hden.le
    rw [hsq, div_le_iff₀ hden]
    have h4 : 4 * σ ^ 2 ≤ τ ^ 2 := by
      have h2 : 0 ≤ τ / 2 := by linarith
      have hm := mul_le_mul hσ2 hσ2 hσ h2
      nlinarith [hm]
    nlinarith [h4]
  · intro hσpos
    exact mul_pos hσpos (div_pos hσpos hs)

/-! ### 5. Router mean-centering -/

/-- Row-mean centering removes the shared rank-one bias and preserves every
pairwise token difference. -/
theorem router_center {t d e : Type*} [Fintype t] [DecidableEq t] [Fintype d] [Fintype e]
    (X : Matrix t d ℝ) (mu : d → ℝ) (W : Matrix d e ℝ)
    (ht : 0 < Fintype.card t) :
    let C := centerMat t
    let Xshift := X + constRows t mu
    (C * Xshift) * W = (C * X) * W ∧
      ∀ i j : t, ((C * X) * W) i - ((C * X) * W) j = (X * W) i - (X * W) j := by
  intro C Xshift
  have hC : C * Xshift = C * X := by
    dsimp only [C, Xshift]
    rw [Matrix.mul_add, center_bias ht mu, add_zero]
  have hCY : (C * X) * W = C * (X * W) := by
    rw [Matrix.mul_assoc]
  have hrowE : ∀ (i : t) (k : e), (C * (X * W)) i k =
      (X * W) i k - (1 / (Fintype.card t : ℝ)) * ∑ l : t, (X * W) l k := by
    intro i k
    dsimp only [C]
    rw [Matrix.mul_apply]
    unfold centerMat
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, Matrix.of_apply,
      smul_eq_mul, sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp
  refine ⟨?_, ?_⟩
  · rw [hC]
  · intro i j
    funext k
    simp only [Pi.sub_apply]
    rw [hCY, hrowE i k, hrowE j k]
    ring

/-! ### 6. Polylog normalization ratio -/

/-- The cubic polylog normalization cancels exactly and exceeds one in the
`k + b < D` regime. -/
theorem polylog_ratio (D k b : ℝ) (hD : 0 < D) (hk : 0 < k) (hb : 0 < b) :
    (D * D * D) / (D * D * (k + b)) = D / (k + b) ∧
      (k + b < D → 1 < D / (k + b)) := by
  constructor
  · field_simp [hD.ne']
  · intro h
    exact (one_lt_div (by linarith)).mpr h

#print axioms gauge_descent
#print axioms gauge_equiv
#print axioms split_noise
#print axioms split_var
#print axioms rel_damp
#print axioms router_center
#print axioms polylog_ratio

end
end
end BauxResearch.Optimization.GaugePolar
