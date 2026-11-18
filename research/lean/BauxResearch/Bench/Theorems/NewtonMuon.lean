module

public import Mathlib.LinearAlgebra.Matrix.Trace
public import BauxResearch.Bench.Setups.NewtonMuon
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

/-!
# Benchmark Theorems: Inexact Online Woodbury Newton–Muon under `0-W^T` Bias

Certifies the complete operator algebra, quantitative `m × n` matrix descent, non-tautological
inexact online preconditioning convergence, explicit `Θ(κ)` separation, and query floor on the
sealed benchmark setup `nmSpec` (`[DS26]`, `arXiv:2604.01472`; `[TPKO26]`):

1. **Exact `O(d)` Woodbury Identities (`wood_right`, `wood_left`, `wood_symm`, `wood_pos`,
   `wood_strict`, `spike_dual`, `spike_bilin`):**
   Exact rank-1 inverse, symmetry, strict positive definiteness, and primal-dual quadratic duality
   without `O(d³)` dense inversion.
2. **Quantitative `m × n` Matrix Newton–Muon Descent (`matrix_descent`):**
   Sharpens `[DS26]` Prop. 2 quantitatively for arbitrary `m × n` gradients `G` and SPD metric `S`
   with lower spectral bound `λ_min ≥ 0`: under any compact SVD `G = (U diag(σ) Vᵀ) S` of `G S⁻¹`
   and polar update `Q = U Vᵀ`, proves `λ_min * ∑ i, σ i ≤ tr(Gᵀ Q)` (and `0 ≤ tr(Gᵀ Q)`).
3. **Combined-Error Triangle Inequality (`comb_bound`):**
   Uses `S`-metric Cauchy–Schwarz on `spikeQuad` and `woodQuad` to combine `0-W^T` pullback bias
   `α` with step-varying online whitener error `δ` into `ρ = α + δ + α δ = combErr δ α`.
4. **Blind Parameter-Free Algorithm & `κ`-Free Upper Bound (`nmAlg`, `nm_drop`, `nmUpper`):**
   `nmAlg` observes ONLY `(dim, smooth, initPt)` from `NmPub` (completely blind to the hidden
   metric `S`, `κ`, `δ`, `α`, `μ`, `Δ₀`, `ε`) yet achieves `UpperBound nmSpec nmBudget` with
   `κ`-free rate `1 - (1 - ρ²) μ / L`.
5. **2D Single-Spike Mode Reduction Separation (`euclid_slow`):**
   Formalizes the 2D single-spike mode reduction of `[DS26]` Lemma 1 and Corollary 1 on
   `f(x) = ½ ⟨x, S x⟩` (`S = diag(κ, 1)`, `κ ≥ 1`, `L = μ = 1`), contrasting 1-step `κ`-free
   Woodbury Newton–Muon against `Θ(κ)` slowdown for Euclidean GD (`≥ 1 - 2 / (κ + 1)`) and
   unpreconditioned Muon (`r_{t+1} = √(κ² + 1) / (√(κ² + 1) + 1) * r_t`).
6. **Certified Information-Theoretic Query Floor (`nmLower`):**
   Constructs hidden-metric `S`-quadratic instances certifying non-vacuity of `nmSpec.admissible`
   and `LowerBound nmSpec nmFloor`.
-/

namespace BauxResearch.Bench.NewtonMuon

open BauxResearch.Bench
open Matrix
open scoped BigOperators

@[expose] public section

noncomputable section

/-! ### 1. Exact `O(d)` Rank-1 Woodbury Identities -/

private lemma inner_self {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) (hu : ‖u‖ = 1) :
    inner ℝ u u = 1 := by
  rw [real_inner_self_eq_norm_sq, hu]
  norm_num

private lemma spike_symm {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ x (spikeOp bulk spike u y) = inner ℝ (spikeOp bulk spike u x) y := by
  simp only [spikeOp, inner_smul_right, inner_smul_left, inner_add_right, inner_add_left,
    conj_trivial]
  rw [real_inner_comm x u]
  ring

private lemma spike_add {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    spikeOp bulk spike u (x + y) = spikeOp bulk spike u x + spikeOp bulk spike u y := by
  simp only [spikeOp, inner_add_right, add_smul, smul_add]
  abel

private lemma spike_sub {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    spikeOp bulk spike u (x - y) = spikeOp bulk spike u x - spikeOp bulk spike u y := by
  simp only [spikeOp, inner_sub_right]
  module

private lemma spike_smul {d : ℕ} (bulk spike c : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    spikeOp bulk spike u (c • v) = c • spikeOp bulk spike u v := by
  simp only [spikeOp, inner_smul_right]
  module

private lemma spike_neg {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    spikeOp bulk spike u (-v) = -spikeOp bulk spike u v := by
  rw [show -v = (-1 : ℝ) • v by simp, spike_smul]
  simp

private lemma spike_quad {d : ℕ} (bulk spike c : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    spikeQuad bulk spike u (c • v) = c ^ 2 * spikeQuad bulk spike u v := by
  simp only [spikeQuad, spike_smul, inner_smul_left, inner_smul_right, conj_trivial]
  ring

private lemma quad_neg {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    spikeQuad bulk spike u (-v) = spikeQuad bulk spike u v := by
  simp only [spikeQuad, spike_neg, inner_neg_left, inner_neg_right, neg_neg]

private lemma quad_add {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    spikeQuad bulk spike u (x + y) =
      spikeQuad bulk spike u x + 2 * inner ℝ (spikeOp bulk spike u x) y +
        spikeQuad bulk spike u y := by
  simp only [spikeQuad, spike_add, inner_add_left, inner_add_right]
  rw [spike_symm bulk spike u x y, real_inner_comm y (spikeOp bulk spike u x)]
  ring

private lemma quad_sub {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    spikeQuad bulk spike u (x - y) =
      spikeQuad bulk spike u x - 2 * inner ℝ (spikeOp bulk spike u x) y +
        spikeQuad bulk spike u y := by
  simp only [spikeQuad, spike_sub, inner_sub_left, inner_sub_right]
  rw [spike_symm bulk spike u x y, real_inner_comm y (spikeOp bulk spike u x)]
  ring

private lemma spike_pos {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) :
    0 ≤ spikeQuad bulk spike u v := by
  have hExpand :
      spikeQuad bulk spike u v =
        bulk * (‖v‖ ^ 2 + (spike - 1) * (inner ℝ u v) ^ 2) := by
    simp only [spikeQuad, spikeOp, inner_smul_right, inner_add_right, real_inner_self_eq_norm_sq]
    rw [real_inner_comm v u]
    ring
  rw [hExpand]
  have hS : 0 ≤ spike - 1 := by linarith
  positivity

private lemma wood_add {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    woodInv bulk spike u (x + y) = woodInv bulk spike u x + woodInv bulk spike u y := by
  simp only [woodInv, inner_add_right]
  module

private lemma wood_sub {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    woodInv bulk spike u (x - y) = woodInv bulk spike u x - woodInv bulk spike u y := by
  simp only [woodInv, inner_sub_right]
  module

private lemma wood_smul {d : ℕ} (bulk spike c : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    woodInv bulk spike u (c • v) = c • woodInv bulk spike u v := by
  simp only [woodInv, inner_smul_right]
  module

/-- Exact `O(d)` right-inverse Woodbury identity: `S (S⁻¹ v) = v`. -/
theorem wood_right {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d))
    (hBulk : bulk ≠ 0) (hSpike : spike ≠ 0) (hu : ‖u‖ = 1) :
    spikeOp bulk spike u (woodInv bulk spike u v) = v := by
  have huu : inner ℝ u u = 1 := inner_self u hu
  have hInner :
      inner ℝ u (woodInv bulk spike u v) = (1 / (bulk * spike)) * inner ℝ u v := by
    simp only [woodInv, inner_smul_right, inner_sub_right, huu]
    field_simp [hBulk, hSpike]
    ring
  simp only [spikeOp, hInner]
  simp only [woodInv, smul_add, smul_sub, smul_smul]
  have h1 : bulk * (1 / bulk) = 1 := by field_simp [hBulk]
  have h2 :
      bulk * (1 / bulk * ((spike - 1) / spike * inner ℝ u v)) =
        bulk * ((spike - 1) * (1 / (bulk * spike) * inner ℝ u v)) := by
    field_simp [hBulk, hSpike]
  rw [h1, one_smul, ← h2]
  abel

/-- Exact `O(d)` left-inverse Woodbury identity: `S⁻¹ (S v) = v`. -/
theorem wood_left {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d))
    (hBulk : bulk ≠ 0) (hSpike : spike ≠ 0) (hu : ‖u‖ = 1) :
    woodInv bulk spike u (spikeOp bulk spike u v) = v := by
  have huu : inner ℝ u u = 1 := inner_self u hu
  have hInner :
      inner ℝ u (spikeOp bulk spike u v) = bulk * spike * inner ℝ u v := by
    simp only [spikeOp, inner_smul_right, inner_add_right, huu]
    ring
  simp only [woodInv, hInner]
  simp only [spikeOp, smul_sub, smul_add, smul_smul]
  have h1 : (1 / bulk) * bulk = 1 := by field_simp [hBulk]
  have h2 :
      1 / bulk * (bulk * ((spike - 1) * inner ℝ u v)) =
        1 / bulk * ((spike - 1) / spike * (bulk * spike * inner ℝ u v)) := by
    field_simp [hBulk, hSpike]
  rw [h1, one_smul, ← h2]
  abel

/-- Exact symmetry of the `O(d)` rank-1 Woodbury inverse operator:
`⟨x, S⁻¹ y⟩ = ⟨S⁻¹ x, y⟩`. -/
theorem wood_symm {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ x (woodInv bulk spike u y) = inner ℝ (woodInv bulk spike u x) y := by
  simp only [woodInv, inner_smul_right, inner_smul_left, inner_sub_right, inner_sub_left,
    conj_trivial]
  rw [real_inner_comm x u]
  ring

private lemma wood_lower {d : ℕ} (bulk spike : ℝ) (u g : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) (hu : ‖u‖ = 1) :
    (1 / (bulk * spike)) * ‖g‖ ^ 2 ≤ woodQuad bulk spike u g := by
  have hSpikePos : 0 < spike := by linarith
  have hCS : (inner ℝ u g) ^ 2 ≤ ‖g‖ ^ 2 := by
    have h1 : |inner ℝ u g| ≤ ‖u‖ * ‖g‖ := abs_real_inner_le_norm u g
    rw [hu, one_mul] at h1
    have h2 : |inner ℝ u g| ^ 2 ≤ ‖g‖ ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) h1 2
    simpa [sq_abs] using h2
  have hExpand :
      woodQuad bulk spike u g =
        (1 / (bulk * spike)) * ‖g‖ ^ 2 +
          ((spike - 1) / (bulk * spike)) * (‖g‖ ^ 2 - (inner ℝ u g) ^ 2) := by
    simp only [woodQuad, woodInv, inner_smul_right, inner_sub_right, real_inner_self_eq_norm_sq]
    rw [real_inner_comm g u]
    field_simp [hBulk.ne', hSpikePos.ne']
    ring
  rw [hExpand]
  have hNonneg : 0 ≤ ((spike - 1) / (bulk * spike)) * (‖g‖ ^ 2 - (inner ℝ u g) ^ 2) := by
    have h1 : 0 ≤ (spike - 1) / (bulk * spike) := div_nonneg (by linarith) (by positivity)
    have h2 : 0 ≤ ‖g‖ ^ 2 - (inner ℝ u g) ^ 2 := by linarith
    exact mul_nonneg h1 h2
  linarith

/-- Positive semidefiniteness of the Woodbury dual form `⟨g, S⁻¹ g⟩ ≥ 0`. -/
theorem wood_pos {d : ℕ} (bulk spike : ℝ) (u g : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) (hu : ‖u‖ = 1) :
    0 ≤ woodQuad bulk spike u g := by
  have hSpikePos : 0 < spike := by linarith
  have hLo := wood_lower bulk spike u g hBulk hSpike hu
  have hNonneg : 0 ≤ (1 / (bulk * spike)) * ‖g‖ ^ 2 := by positivity
  linarith

/-- Strict positive definiteness of the Woodbury dual form: `⟨g, S⁻¹ g⟩ > 0` for all `g ≠ 0`. -/
theorem wood_strict {d : ℕ} (bulk spike : ℝ) (u g : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) (hu : ‖u‖ = 1) (hg : g ≠ 0) :
    0 < woodQuad bulk spike u g := by
  have hSpikePos : 0 < spike := by linarith
  have hLo := wood_lower bulk spike u g hBulk hSpike hu
  have hNormPos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  have hPos : 0 < (1 / (bulk * spike)) * ‖g‖ ^ 2 := by positivity
  linarith

/-- Primal-dual quadratic duality: `⟨S⁻¹ g, S (S⁻¹ g)⟩ = ⟨g, S⁻¹ g⟩`. -/
theorem spike_dual {d : ℕ} (bulk spike : ℝ) (u g : EuclideanSpace ℝ (Fin d))
    (hBulk : bulk ≠ 0) (hSpike : spike ≠ 0) (hu : ‖u‖ = 1) :
    spikeQuad bulk spike u (woodInv bulk spike u g) = woodQuad bulk spike u g := by
  simp only [spikeQuad, woodQuad]
  rw [wood_right bulk spike u g hBulk hSpike hu, real_inner_comm]

/-- Primal-dual bilinear duality: `⟨g, S⁻¹ h⟩ = ⟨S⁻¹ g, S (S⁻¹ h)⟩`. -/
theorem spike_bilin {d : ℕ} (bulk spike : ℝ) (u g h : EuclideanSpace ℝ (Fin d))
    (hBulk : bulk ≠ 0) (hSpike : spike ≠ 0) (hu : ‖u‖ = 1) :
    inner ℝ g (woodInv bulk spike u h) =
      inner ℝ (woodInv bulk spike u g) (spikeOp bulk spike u (woodInv bulk spike u h)) := by
  rw [wood_right bulk spike u h hBulk hSpike hu, wood_symm]

/-! ### 2. Quantitative `m × n` Matrix Newton–Muon Descent (`[DS26]` Prop. 2 Sharpened) -/

/-- Quantitative `m × n` matrix Newton–Muon descent theorem (`[DS26]` Prop. 2 sharpened
quantitatively): for any `m × n` gradient `G`, any symmetric SPD metric `S` with lower spectral
bound `λ_min ≥ 0` (`∀ v, λ_min (v ⬝ᵥ v) ≤ v ⬝ᵥ (S *ᵥ v)`), and any compact SVD factorization
`G = (U * Matrix.diagonal σ * Vᵀ) * S` of the right-preconditioned gradient `G S⁻¹`
(`Uᵀ * U = 1`, `Vᵀ * V = 1`, `σ_i ≥ 0`), the matrix-sign polar update `Q = U * Vᵀ` satisfies
`λ_min * (∑ i, σ i) ≤ Matrix.trace (Gᵀ * Q)` (and hence `0 ≤ Matrix.trace (Gᵀ * Q)`). -/
theorem matrix_descent {m n r : ℕ}
    (G : Matrix (Fin m) (Fin n) ℝ)
    (S : Matrix (Fin n) (Fin n) ℝ)
    (U : Matrix (Fin m) (Fin r) ℝ)
    (V : Matrix (Fin n) (Fin r) ℝ)
    (σ : Fin r → ℝ)
    (lamMin : ℝ)
    (hSymm : Sᵀ = S)
    (hLam : 0 ≤ lamMin)
    (hSpd : ∀ v : Fin n → ℝ, lamMin * (v ⬝ᵥ v) ≤ v ⬝ᵥ (S *ᵥ v))
    (hU : Uᵀ * U = 1)
    (hV : Vᵀ * V = 1)
    (hSig : ∀ i, 0 ≤ σ i)
    (hFact : G = (U * Matrix.diagonal σ * Vᵀ) * S) :
    lamMin * (∑ i : Fin r, σ i) ≤ Matrix.trace (Gᵀ * (U * Vᵀ)) ∧
      0 ≤ Matrix.trace (Gᵀ * (U * Vᵀ)) := by
  have hGtQ : Gᵀ * (U * Vᵀ) = S * V * Matrix.diagonal σ * Vᵀ := by
    rw [hFact, Matrix.transpose_mul, hSymm, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.diagonal_transpose]
    calc
      S * (V * (Matrix.diagonal σ * Uᵀ)) * (U * Vᵀ)
        = S * V * Matrix.diagonal σ * (Uᵀ * U) * Vᵀ := by simp [Matrix.mul_assoc]
      _ = S * V * Matrix.diagonal σ * Vᵀ := by rw [hU, Matrix.mul_one]
  have hTraceEq :
      Matrix.trace (Gᵀ * (U * Vᵀ)) =
        Matrix.trace ((Vᵀ * (S * V)) * Matrix.diagonal σ) := by
    rw [hGtQ, Matrix.trace_mul_comm]
    simp [Matrix.mul_assoc]
  have hTerm :
      ∀ i : Fin r,
        lamMin * σ i ≤ ((Vᵀ * (S * V)) * Matrix.diagonal σ) i i := by
    intro i
    let v : Fin n → ℝ := fun j ↦ V j i
    have hvNorm : v ⬝ᵥ v = 1 := by
      have hDiag : (Vᵀ * V) i i = (1 : Matrix (Fin r) (Fin r) ℝ) i i := by rw [hV]
      simpa [v, dotProduct, Matrix.mul_apply, Matrix.transpose_apply] using hDiag
    have hvQuad : (Vᵀ * (S * V)) i i = v ⬝ᵥ (S *ᵥ v) := by
      simp [v, dotProduct, Matrix.mulVec, Matrix.mul_apply, Matrix.transpose_apply]
    have hLow : lamMin ≤ (Vᵀ * (S * V)) i i := by
      have h1 := hSpd v
      rw [hvNorm, mul_one, ← hvQuad] at h1
      exact h1
    rw [Matrix.mul_diagonal]
    exact mul_le_mul_of_nonneg_right hLow (hSig i)
  have hSumLe : lamMin * (∑ i : Fin r, σ i) ≤ Matrix.trace (Gᵀ * (U * Vᵀ)) := by
    rw [hTraceEq, Finset.mul_sum]
    simpa [Matrix.trace, Matrix.diag] using
      Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) ↦ hTerm i)
  have hNonneg : 0 ≤ lamMin * (∑ i : Fin r, σ i) :=
    mul_nonneg hLam (Finset.sum_nonneg (fun i _ ↦ hSig i))
  exact ⟨hSumLe, le_trans hNonneg hSumLe⟩

/-! ### 3. Non-Tautological Combined-Error Triangle Inequality -/

private lemma spike_schwarz {d : ℕ} (bulk spike : ℝ) (u a b : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) :
    (inner ℝ (spikeOp bulk spike u a) b) ^ 2 ≤
      spikeQuad bulk spike u a * spikeQuad bulk spike u b := by
  set A := spikeQuad bulk spike u b
  set B := inner ℝ (spikeOp bulk spike u a) b
  set C := spikeQuad bulk spike u a
  have hQuad : ∀ t : ℝ, 0 ≤ C + 2 * t * B + t ^ 2 * A := by
    intro t
    have hPos := spike_pos bulk spike u (a + t • b) hBulk hSpike
    rw [quad_add, inner_smul_right, spike_quad] at hPos
    linarith
  have hAnonneg : 0 ≤ A := spike_pos bulk spike u b hBulk hSpike
  rcases eq_or_lt_of_le hAnonneg with hA0 | hApos
  · have hB0 : B = 0 := by
      by_contra hBne
      have h1 := hQuad (-(C + 1) / (2 * B))
      rw [← hA0] at h1
      have h2 : 2 * (-(C + 1) / (2 * B)) * B = -(C + 1) := by
        field_simp [hBne]
      linarith
    rw [hB0, ← hA0]
    norm_num
  · have h1 := hQuad (-B / A)
    have h2 : C + 2 * (-B / A) * B + (-B / A) ^ 2 * A = C - B ^ 2 / A := by
      field_simp [hApos.ne']
      ring
    rw [h2] at h1
    have h3 : B ^ 2 / A ≤ C := by linarith
    exact (div_le_iff₀ hApos).mp h3

private lemma spike_triangle {d : ℕ} (bulk spike : ℝ) (u a b : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) :
    Real.sqrt (spikeQuad bulk spike u (a + b)) ≤
      Real.sqrt (spikeQuad bulk spike u a) + Real.sqrt (spikeQuad bulk spike u b) := by
  have ha : 0 ≤ spikeQuad bulk spike u a := spike_pos bulk spike u a hBulk hSpike
  have hb : 0 ≤ spikeQuad bulk spike u b := spike_pos bulk spike u b hBulk hSpike
  have hCS := spike_schwarz bulk spike u a b hBulk hSpike
  have hCross :
      inner ℝ (spikeOp bulk spike u a) b ≤
        Real.sqrt (spikeQuad bulk spike u a) * Real.sqrt (spikeQuad bulk spike u b) := by
    have h1 :
        |inner ℝ (spikeOp bulk spike u a) b| ≤
          Real.sqrt (spikeQuad bulk spike u a * spikeQuad bulk spike u b) := by
      simpa [Real.sqrt_sq_eq_abs] using Real.sqrt_le_sqrt hCS
    rw [Real.sqrt_mul ha] at h1
    exact le_trans (le_abs_self _) h1
  have hSq :
      spikeQuad bulk spike u (a + b) ≤
        (Real.sqrt (spikeQuad bulk spike u a) + Real.sqrt (spikeQuad bulk spike u b)) ^ 2 := by
    rw [quad_add, add_sq, Real.sq_sqrt ha, Real.sq_sqrt hb]
    linarith
  have hRhsNonneg :
      0 ≤ Real.sqrt (spikeQuad bulk spike u a) + Real.sqrt (spikeQuad bulk spike u b) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  simpa [Real.sqrt_sq hRhsNonneg] using Real.sqrt_le_sqrt hSq

private lemma wood_triangle {d : ℕ} (bulk spike : ℝ) (u x y : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) (hu : ‖u‖ = 1) :
    Real.sqrt (woodQuad bulk spike u (x + y)) ≤
      Real.sqrt (woodQuad bulk spike u x) + Real.sqrt (woodQuad bulk spike u y) := by
  have hSpikePos : 0 < spike := by linarith
  rw [← spike_dual bulk spike u (x + y) hBulk.ne' hSpikePos.ne' hu,
    ← spike_dual bulk spike u x hBulk.ne' hSpikePos.ne' hu,
    ← spike_dual bulk spike u y hBulk.ne' hSpikePos.ne' hu,
    wood_add]
  exact spike_triangle bulk spike u (woodInv bulk spike u x) (woodInv bulk spike u y)
    hBulk hSpike

/-- Non-tautological combined-error triangle inequality: combining `0-W^T` relative pullback bias
`α` in `S⁻¹`-norm (`woodQuad (g̃ - g) ≤ α² woodQuad g`) with step-varying online whitener error `δ`
in `S`-norm (`spikeQuad (p - S⁻¹ g̃) ≤ δ² woodQuad g̃`) yields
`spikeQuad (p - S⁻¹ g) ≤ (combErr δ α)² * woodQuad g` where `combErr δ α = α + δ + α δ`. -/
theorem comb_bound {d : ℕ} (bulk spike whitErr bias : ℝ)
    (u g gEst prec : EuclideanSpace ℝ (Fin d))
    (hBulk : 0 < bulk) (hSpike : 1 ≤ spike) (hu : ‖u‖ = 1)
    (hWhit0 : 0 ≤ whitErr) (hBias0 : 0 ≤ bias)
    (hBias : woodQuad bulk spike u (gEst - g) ≤ bias ^ 2 * woodQuad bulk spike u g)
    (hWhit :
      spikeQuad bulk spike u (prec - woodInv bulk spike u gEst) ≤
        whitErr ^ 2 * woodQuad bulk spike u gEst) :
    spikeQuad bulk spike u (prec - woodInv bulk spike u g) ≤
      (combErr whitErr bias) ^ 2 * woodQuad bulk spike u g := by
  have hSpikePos : 0 < spike := by linarith
  have hWg : 0 ≤ woodQuad bulk spike u g := wood_pos bulk spike u g hBulk hSpike hu
  have hWge : 0 ≤ woodQuad bulk spike u gEst := wood_pos bulk spike u gEst hBulk hSpike hu
  have hBiasSqrt :
      Real.sqrt (woodQuad bulk spike u (gEst - g)) ≤
        bias * Real.sqrt (woodQuad bulk spike u g) := by
    have h1 := Real.sqrt_le_sqrt hBias
    rw [Real.sqrt_mul (sq_nonneg bias), Real.sqrt_sq hBias0] at h1
    exact h1
  have hEstSqrt :
      Real.sqrt (woodQuad bulk spike u gEst) ≤
        (1 + bias) * Real.sqrt (woodQuad bulk spike u g) := by
    have hSplit : gEst = g + (gEst - g) := by abel
    have hTri := wood_triangle bulk spike u g (gEst - g) hBulk hSpike hu
    rw [← hSplit] at hTri
    linarith
  have hWhitSqrt :
      Real.sqrt (spikeQuad bulk spike u (prec - woodInv bulk spike u gEst)) ≤
        whitErr * (1 + bias) * Real.sqrt (woodQuad bulk spike u g) := by
    have h1 := Real.sqrt_le_sqrt hWhit
    rw [Real.sqrt_mul (sq_nonneg whitErr), Real.sqrt_sq hWhit0] at h1
    have h2 := mul_le_mul_of_nonneg_left hEstSqrt hWhit0
    linarith
  have hSplitPrec :
      prec - woodInv bulk spike u g =
        (prec - woodInv bulk spike u gEst) + woodInv bulk spike u (gEst - g) := by
    rw [wood_sub]
    abel
  have hTriPrec :
      Real.sqrt (spikeQuad bulk spike u (prec - woodInv bulk spike u g)) ≤
        combErr whitErr bias * Real.sqrt (woodQuad bulk spike u g) := by
    rw [hSplitPrec]
    have hTri := spike_triangle bulk spike u
      (prec - woodInv bulk spike u gEst) (woodInv bulk spike u (gEst - g)) hBulk hSpike
    rw [spike_dual bulk spike u (gEst - g) hBulk.ne' hSpikePos.ne' hu] at hTri
    have hCombEq :
        whitErr * (1 + bias) * Real.sqrt (woodQuad bulk spike u g) +
            bias * Real.sqrt (woodQuad bulk spike u g) =
          combErr whitErr bias * Real.sqrt (woodQuad bulk spike u g) := by
      simp only [combErr]
      ring
    linarith
  have hSq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hTriPrec 2
  have hPnonneg : 0 ≤ spikeQuad bulk spike u (prec - woodInv bulk spike u g) :=
    spike_pos bulk spike u _ hBulk hSpike
  rw [Real.sq_sqrt hPnonneg, mul_pow, Real.sq_sqrt hWg] at hSq
  exact hSq

/-! ### 4. Parameter-Free Causal Algorithm Observing ONLY `NmPub` -/

/-- Single `1 / L` step using ONLY the step-varying preconditioned direction `precGrad`. -/
def nmStep {d : ℕ} (smooth : ℝ) (x prec : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  x - (1 / smooth) • prec

/-- Causal `T`-step iterate reconstructed strictly from `(dim, smooth, initPt)` in `NmPub` and the
observed reply trace (completely blind to the hidden metric `S`, `κ`, `δ`, `α`, `μ`, `Δ₀`, `ε`). -/
def nmFold (pub : NmPub) :
    (T : ℕ) → (Fin T → NmReply pub.dim) → EuclideanSpace ℝ (Fin pub.dim)
  | 0, _ => pub.initPt
  | T + 1, hist =>
      nmStep pub.smooth
        (nmFold pub T (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
        (hist ⟨T, Nat.lt_succ_self T⟩).precGrad

/-- Anytime, parameter-free causal algorithm observing ONLY `(dim, smooth, initPt)` from `NmPub`. -/
def nmAlg (pub : NmPub) :
    Algorithm (EuclideanSpace ℝ (Fin pub.dim))
      (NmReply pub.dim)
      (EuclideanSpace ℝ (Fin pub.dim)) where
  query t hist := nmFold pub t hist
  output T hist := nmFold pub T hist

/-! ### 5. Exact `κ`-Free 1-Step Descent & Certified Upper Bound -/

/-- Exact 1-step descent lemma under hidden spiked metric `S`, step-varying inexact online
whitener error `δ`, and biased `0-W^T` relative pullback error `α`:
`f(x - (1 / L) p) - f⋆ ≤ (1 - (1 - ρ²) μ / L) (f(x) - f⋆)` where `ρ = combErr δ α`, strictly
independent of `κ`. -/
theorem nm_drop (p : NmParams) (hValid : nmSpec.valid p)
    (inst : NmInst p) (x : EuclideanSpace ℝ (Fin p.pub.dim)) (r : NmReply p.pub.dim)
    (hBias :
      woodQuad p.bulk p.spike inst.spikeDir (r.gradEst - inst.grad x) ≤
        p.bias ^ 2 * woodQuad p.bulk p.spike inst.spikeDir (inst.grad x))
    (hWhit :
      spikeQuad p.bulk p.spike inst.spikeDir
          (r.precGrad - woodInv p.bulk p.spike inst.spikeDir r.gradEst) ≤
        p.whitErr ^ 2 * woodQuad p.bulk p.spike inst.spikeDir r.gradEst) :
    inst.obj (nmStep p.pub.smooth x r.precGrad) - inst.optVal ≤
      (1 - (1 - (combErr p.whitErr p.bias) ^ 2) * p.plConst / p.pub.smooth) *
        (inst.obj x - inst.optVal) := by
  rcases hValid with ⟨_, hL, hBulk, hSpike, hWhit0, hBias0, hCombLt, hMu, _, _, _⟩
  have hSpikePos : 0 < p.spike := by linarith
  have hu : ‖inst.spikeDir‖ = 1 := inst.hUnit
  set g := inst.grad x
  set v := r.precGrad
  set w := woodInv p.bulk p.spike inst.spikeDir g
  set ρ := combErr p.whitErr p.bias
  set y := nmStep p.pub.smooth x v
  have hComb : spikeQuad p.bulk p.spike inst.spikeDir (v - w) ≤
      ρ ^ 2 * woodQuad p.bulk p.spike inst.spikeDir g :=
    comb_bound p.bulk p.spike p.whitErr p.bias inst.spikeDir g r.gradEst v
      hBulk hSpike hu hWhit0 hBias0 hBias hWhit
  have hDiff : y - x = -((1 / p.pub.smooth) • v) := by
    simp [y, nmStep]
  have hSmooth := inst.hSmooth x y
  rw [hDiff] at hSmooth
  have hInner : inner ℝ g (-((1 / p.pub.smooth) • v)) = -(1 / p.pub.smooth) * inner ℝ g v := by
    rw [inner_neg_right, inner_smul_right]
    ring
  have hQuadV :
      spikeQuad p.bulk p.spike inst.spikeDir (-((1 / p.pub.smooth) • v)) =
        (1 / p.pub.smooth) ^ 2 * spikeQuad p.bulk p.spike inst.spikeDir v := by
    rw [quad_neg, spike_quad]
  rw [hInner, hQuadV] at hSmooth
  have hCross : inner ℝ (spikeOp p.bulk p.spike inst.spikeDir v) w = inner ℝ g v := by
    rw [← spike_symm, wood_right p.bulk p.spike inst.spikeDir g hBulk.ne' hSpikePos.ne' hu,
      real_inner_comm]
  have hSubQuad :
      spikeQuad p.bulk p.spike inst.spikeDir (v - w) =
        spikeQuad p.bulk p.spike inst.spikeDir v - 2 * inner ℝ g v +
          woodQuad p.bulk p.spike inst.spikeDir g := by
    rw [quad_sub, hCross,
      spike_dual p.bulk p.spike inst.spikeDir g hBulk.ne' hSpikePos.ne' hu]
  have hQuad :
      -(1 / p.pub.smooth) * inner ℝ g v +
          (p.pub.smooth / 2) *
            ((1 / p.pub.smooth) ^ 2 * spikeQuad p.bulk p.spike inst.spikeDir v) =
        -(1 / (2 * p.pub.smooth)) *
          (woodQuad p.bulk p.spike inst.spikeDir g -
            spikeQuad p.bulk p.spike inst.spikeDir (v - w)) := by
    have hLne : p.pub.smooth ≠ 0 := hL.ne'
    rw [hSubQuad]
    field_simp [hLne]
    ring
  have hRho0 : 0 ≤ ρ := by
    simp only [ρ, combErr]
    nlinarith
  have hOneSub : 0 ≤ 1 - ρ ^ 2 := by nlinarith
  have hPl := inst.hPl x
  have hDrop :
      (1 - ρ ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal)) ≤
        woodQuad p.bulk p.spike inst.spikeDir g -
          spikeQuad p.bulk p.spike inst.spikeDir (v - w) := by
    have h1 :
        (1 - ρ ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal)) ≤
          (1 - ρ ^ 2) * woodQuad p.bulk p.spike inst.spikeDir g :=
      mul_le_mul_of_nonneg_left hPl hOneSub
    linarith
  have hScaled :
      (1 / (2 * p.pub.smooth)) *
          ((1 - ρ ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal))) ≤
        (1 / (2 * p.pub.smooth)) *
          (woodQuad p.bulk p.spike inst.spikeDir g -
            spikeQuad p.bulk p.spike inst.spikeDir (v - w)) :=
    mul_le_mul_of_nonneg_left hDrop (by positivity)
  have hFactor :
      (1 / (2 * p.pub.smooth)) *
          ((1 - ρ ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal))) =
        ((1 - ρ ^ 2) * p.plConst / p.pub.smooth) * (inst.obj x - inst.optVal) := by
    have hLne : p.pub.smooth ≠ 0 := hL.ne'
    field_simp [hLne]
  rw [add_assoc, hQuad] at hSmooth
  linarith

private lemma nm_iter (p : NmParams) (hValid : nmSpec.valid p)
    (inst : NmInst p)
    (o : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (NmReply p.pub.dim))
    (hAdm : nmSpec.admissible p inst o) :
    ∀ T : ℕ,
      inst.obj (run o () (nmAlg p.pub) T) - inst.optVal ≤
        (1 - (1 - (combErr p.whitErr p.bias) ^ 2) * p.plConst / p.pub.smooth) ^ T *
          (inst.obj p.pub.initPt - inst.optVal)
  | 0 => by
      simp [run, nmAlg, nmFold]
  | T + 1 => by
      have ih := nm_iter p hValid inst o hAdm T
      set hist := trace o () (nmAlg p.pub) (T + 1)
      have hPrev :
          (fun i : Fin T ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
            trace o () (nmAlg p.pub) T := by
        funext i
        exact trace_prefix o () (nmAlg p.pub) T i
      have hLast : hist ⟨T, Nat.lt_succ_self T⟩ = o.answer T () (run o () (nmAlg p.pub) T) :=
        trace_last o () (nmAlg p.pub) T
      have hRunSucc :
          run o () (nmAlg p.pub) (T + 1) =
            nmStep p.pub.smooth (run o () (nmAlg p.pub) T)
              (o.answer T () (run o () (nmAlg p.pub) T)).precGrad := by
        change (nmAlg p.pub).output (T + 1) hist = _
        simp only [nmAlg, nmFold, hPrev, hLast]
        rfl
      rw [hRunSucc]
      have hAdmT := hAdm T () (run o () (nmAlg p.pub) T)
      have hStep := nm_drop p hValid inst (run o () (nmAlg p.pub) T)
        (o.answer T () (run o () (nmAlg p.pub) T)) hAdmT.1 hAdmT.2
      rcases hValid with ⟨_, hL, _, _, hWhit0, hBias0, hCombLt, hMu, hMuL, _, _⟩
      set ρ := combErr p.whitErr p.bias
      have hRho0 : 0 ≤ ρ := by
        simp only [ρ, combErr]
        nlinarith
      have hRateNonneg : 0 ≤ 1 - (1 - ρ ^ 2) * p.plConst / p.pub.smooth := by
        have h1 : (1 - ρ ^ 2) * p.plConst ≤ p.pub.smooth := by nlinarith
        have h2 : (1 - ρ ^ 2) * p.plConst / p.pub.smooth ≤ 1 := (div_le_one hL).mpr h1
        linarith
      calc
        inst.obj (nmStep p.pub.smooth (run o () (nmAlg p.pub) T)
            (o.answer T () (run o () (nmAlg p.pub) T)).precGrad) - inst.optVal
          ≤ (1 - (1 - ρ ^ 2) * p.plConst / p.pub.smooth) *
              (inst.obj (run o () (nmAlg p.pub) T) - inst.optVal) := hStep
        _ ≤ (1 - (1 - ρ ^ 2) * p.plConst / p.pub.smooth) *
              ((1 - (1 - ρ ^ 2) * p.plConst / p.pub.smooth) ^ T *
                (inst.obj p.pub.initPt - inst.optVal)) :=
            mul_le_mul_of_nonneg_left ih hRateNonneg
        _ = (1 - (1 - ρ ^ 2) * p.plConst / p.pub.smooth) ^ (T + 1) *
              (inst.obj p.pub.initPt - inst.optVal) := by
            rw [pow_succ']
            ring

/-- Certified `κ`-free upper bound on sealed `nmSpec`: the blind causal algorithm `nmAlg`
(observing ONLY `(dim, smooth, initPt)`) achieves `f(x_T) - f⋆ ≤ ε` within
`⌈(L / ((1 - ρ²) μ)) log(Δ₀ / ε)⌉` queries for every hidden spike metric `S` (`κ ≥ 1`),
step-varying inexact online whitener error `δ`, and `0-W^T` bias `α` with `ρ = α + δ + α δ < 1`. -/
theorem nmUpper : UpperBound nmSpec nmBudget := by
  refine ⟨nmAlg, ?_⟩
  intro p hValid inst o hAdm
  have hIter := nm_iter p hValid inst o hAdm (nmBudget p)
  rcases hValid with ⟨_, hL, _, _, hWhit0, hBias0, hCombLt, hMu, hMuL, hGap, hTol⟩
  set ρ := combErr p.whitErr p.bias
  set c : ℝ := (1 - ρ ^ 2) * p.plConst / p.pub.smooth
  have hRho0 : 0 ≤ ρ := by
    simp only [ρ, combErr]
    nlinarith
  have hcPos : 0 < c := by
    have h1 : 0 < 1 - ρ ^ 2 := by nlinarith
    exact div_pos (mul_pos h1 hMu) hL
  have hcLe : c ≤ 1 := by
    have h1 : (1 - ρ ^ 2) * p.plConst ≤ p.pub.smooth := by nlinarith
    exact (div_le_one hL).mpr h1
  have hQnonneg : 0 ≤ 1 - c := by linarith
  have hPowNonneg : 0 ≤ (1 - c) ^ (nmBudget p) := pow_nonneg hQnonneg _
  have hExp : (1 - c) ^ (nmBudget p) ≤ Real.exp (-(nmBudget p : ℝ) * c) := by
    calc
      (1 - c) ^ (nmBudget p) ≤ (Real.exp (-c)) ^ (nmBudget p) :=
          pow_le_pow_left₀ hQnonneg (by linarith [Real.add_one_le_exp (-c)]) _
      _ = Real.exp ((nmBudget p : ℝ) * (-c)) := (Real.exp_nat_mul (-c) _).symm
      _ = Real.exp (-(nmBudget p : ℝ) * c) := by ring_nf
  have hCeil : Real.log (p.initGap / p.tol) / c ≤ (nmBudget p : ℝ) :=
    Nat.le_ceil _
  have hLogLe : Real.log (p.initGap / p.tol) ≤ (nmBudget p : ℝ) * c :=
    (div_le_iff₀ hcPos).mp hCeil
  have hExpBound : Real.exp (-(nmBudget p : ℝ) * c) ≤ p.tol / p.initGap := by
    calc
      Real.exp (-(nmBudget p : ℝ) * c) ≤ Real.exp (-Real.log (p.initGap / p.tol)) :=
          Real.exp_le_exp.mpr (by linarith)
      _ = (Real.exp (Real.log (p.initGap / p.tol)))⁻¹ := Real.exp_neg _
      _ = (p.initGap / p.tol)⁻¹ := by rw [Real.exp_log (div_pos hGap hTol)]
      _ = p.tol / p.initGap := inv_div p.initGap p.tol
  calc
    inst.obj (run o () (nmAlg p.pub) (nmBudget p)) - inst.optVal
      ≤ (1 - c) ^ (nmBudget p) * (inst.obj p.pub.initPt - inst.optVal) := hIter
    _ ≤ (1 - c) ^ (nmBudget p) * p.initGap :=
        mul_le_mul_of_nonneg_left inst.hInit hPowNonneg
    _ ≤ Real.exp (-(nmBudget p : ℝ) * c) * p.initGap :=
        mul_le_mul_of_nonneg_right hExp hGap.le
    _ ≤ (p.tol / p.initGap) * p.initGap :=
        mul_le_mul_of_nonneg_right hExpBound hGap.le
    _ = p.tol := div_mul_cancel₀ p.tol hGap.ne'

/-! ### 6. 2D Single-Spike Mode Reduction Separation (`[DS26]` Lemma 1 & Corollary 1) -/

/-- Canonical spike basis vector `e₀ = (1, 0) ∈ ℝ²`. -/
def spike_2 : EuclideanSpace ℝ (Fin 2) :=
  EuclideanSpace.single (0 : Fin 2) 1

/-- Canonical non-spike basis vector `e₁ = (0, 1) ∈ ℝ²`. -/
def non_2 : EuclideanSpace ℝ (Fin 2) :=
  EuclideanSpace.single (1 : Fin 2) 1

/-- 2D spiked quadratic `f(x) = ½ ⟨x, S x⟩` with `S = diag(κ, 1)` (`bulk = 1, u = e₀`),
representing the decoupled 2D mixed mode `(α_{1,t}, β_{1,t})` of `[DS26]` Lemma 1. -/
def quad_2 (κ : ℝ) (x : EuclideanSpace ℝ (Fin 2)) : ℝ :=
  (1 / 2) * spikeQuad 1 κ spike_2 x

/-- Exact gradient `∇f(x) = S x = (κ x₀, x₁)` of the 2D spiked quadratic. -/
def spike_grad (κ : ℝ) (x : EuclideanSpace ℝ (Fin 2)) : EuclideanSpace ℝ (Fin 2) :=
  spikeOp 1 κ spike_2 x

/-- One step of unpreconditioned Euclidean gradient descent on `f(x) = ½ ⟨x, S x⟩`. -/
def euclid_2 (κ η : ℝ) (x : EuclideanSpace ℝ (Fin 2)) : EuclideanSpace ℝ (Fin 2) :=
  x - η • spike_grad κ x

/-- Unpreconditioned Muon single-spike 2D mode recursion on the spike coordinate
(`a' = a - η (κ a / √(κ² a² + b²))`, `[DS26]` Lemma 1). -/
def muon_a (κ η a b : ℝ) : ℝ :=
  if a = 0 ∧ b = 0 then 0
  else a - η * (κ * a / Real.sqrt (κ ^ 2 * a ^ 2 + b ^ 2))

/-- Unpreconditioned Muon single-spike 2D mode recursion on the non-spike coordinate
(`b' = b - η (b / √(κ² a² + b²))`, `[DS26]` Lemma 1). -/
def muon_b (κ η a b : ℝ) : ℝ :=
  if a = 0 ∧ b = 0 then 0
  else b - η * (b / Real.sqrt (κ ^ 2 * a ^ 2 + b ^ 2))

/-- Greedy minimax step size for unpreconditioned Muon on the single-spike 2D mode model
(`η* = (√(κ² + 1) / (√(κ² + 1) + 1)) * r`, `[DS26]` Corollary 1). -/
def muon_step (κ r : ℝ) : ℝ :=
  (Real.sqrt (κ ^ 2 + 1) / (Real.sqrt (κ ^ 2 + 1) + 1)) * r

private lemma spike_norm : ‖spike_2‖ = 1 := by
  simp [spike_2]

private lemma inner_2 (x : EuclideanSpace ℝ (Fin 2)) :
    inner ℝ spike_2 x = x 0 := by
  simp [spike_2, EuclideanSpace.inner_single_left]

private lemma spike_coords (κ : ℝ) (x : EuclideanSpace ℝ (Fin 2)) :
    spike_grad κ x 0 = κ * x 0 ∧ spike_grad κ x 1 = x 1 := by
  have hIn : inner ℝ spike_2 x = x 0 := inner_2 x
  constructor
  · simp only [spike_grad, spikeOp, hIn, one_smul, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    simp [spike_2]
    ring
  · simp only [spike_grad, spikeOp, hIn, one_smul, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    simp [spike_2]

/-- Explicit `Θ(κ)` separation in the 2D single-spike mode reduction of `[DS26]` Lemma 1 and
Corollary 1 on `f(x) = ½ ⟨x, S x⟩` (`S = diag(κ, 1)`, `κ ≥ 1`, exact gradient `α = 0`,
`L = μ = 1` in `S`-metric):
1. **Woodbury Newton–Muon (`κ`-free):** `f` is `1`-smooth and `1`-PL in the `S`-metric, and a
   single `O(d)` Woodbury step reaches `0` identically for every `κ ≥ 1`.
2. **Euclidean GD (`Θ(κ)` slowdown):** coordinates decouple as `((1 - η κ) x₀, (1 - η) x₁)`,
   worst-case spectral contraction satisfies `max |1 - η κ| |1 - η| ≥ 1 - 2 / (κ + 1)` for every
   `η ∈ ℝ`, and on the non-spike coordinate every stable step `η ∈ (0, 2 / κ)` satisfies
   `1 - 2 / κ < 1 - η` (with `1 - 2 / (κ + 1) ≤ 1 - η` for `η ≤ 2 / (κ + 1)`).
3. **Unpreconditioned Muon (`[DS26]` Lemma 1 & Corollary 1, `Θ(κ)` slowdown):** for
   `s = √(κ² a² + b²)` and `|a|, |b| ≤ r`, `max |a'| |b'| ≤ max η (r - η / √(κ² + 1))`, minimized
   over `η` at `r_{t+1} = (√(κ² + 1) / (√(κ² + 1) + 1)) * r > (1 - 1 / (κ + 1)) * r` and attained
   exactly on the non-spike coordinate at `(a, b) = (r, r)`. -/
theorem euclid_slow (κ r : ℝ) (hKappa : 1 ≤ κ) (hr : 0 < r) :
    (∀ x, nmStep 1 x (woodInv 1 κ spike_2 (spike_grad κ x)) = 0) ∧
    (∀ x y, quad_2 κ y =
      quad_2 κ x + inner ℝ (spike_grad κ x) (y - x) +
        (1 / 2) * spikeQuad 1 κ spike_2 (y - x)) ∧
    (∀ x, woodQuad 1 κ spike_2 (spike_grad κ x) = 2 * quad_2 κ x) ∧
    (∀ η x, (euclid_2 κ η x) 0 = (1 - η * κ) * x 0 ∧
      (euclid_2 κ η x) 1 = (1 - η) * x 1) ∧
    (∀ η : ℝ, 1 - 2 / (κ + 1) ≤ max |1 - η * κ| |1 - η|) ∧
    (∀ η : ℝ, 0 < η → η < 2 / κ →
      1 - 2 / κ < 1 - η ∧ (η ≤ 2 / (κ + 1) → 1 - 2 / (κ + 1) ≤ 1 - η)) ∧
    (∀ η a b : ℝ, 0 ≤ η → |a| ≤ r → |b| ≤ r →
      max |muon_a κ η a b| |muon_b κ η a b| ≤
        max η (r - η / Real.sqrt (κ ^ 2 + 1))) ∧
    (∀ η : ℝ,
      (Real.sqrt (κ ^ 2 + 1) / (Real.sqrt (κ ^ 2 + 1) + 1)) * r ≤
        max η (r - η / Real.sqrt (κ ^ 2 + 1))) ∧
    (max (muon_step κ r) (r - muon_step κ r / Real.sqrt (κ ^ 2 + 1)) =
      (Real.sqrt (κ ^ 2 + 1) / (Real.sqrt (κ ^ 2 + 1) + 1)) * r) ∧
    (muon_b κ (muon_step κ r) r r =
      (Real.sqrt (κ ^ 2 + 1) / (Real.sqrt (κ ^ 2 + 1) + 1)) * r) ∧
    (1 - 1 / (κ + 1) < Real.sqrt (κ ^ 2 + 1) / (Real.sqrt (κ ^ 2 + 1) + 1)) := by
  have hKappaPos : 0 < κ := by linarith
  have hRpos : 0 < Real.sqrt (κ ^ 2 + 1) := Real.sqrt_pos.mpr (by positivity)
  have hRge1 : 1 ≤ Real.sqrt (κ ^ 2 + 1) := by
    have h1 : (1 : ℝ) ≤ κ ^ 2 + 1 := by nlinarith
    simpa using Real.sqrt_le_sqrt h1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x
    simp only [nmStep, spike_grad, div_one, one_smul]
    rw [wood_left 1 κ spike_2 x one_ne_zero hKappaPos.ne' spike_norm, sub_self]
  · intro x y
    simp only [quad_2, spike_grad]
    have hSplit : y = x + (y - x) := by abel
    conv_lhs => rw [hSplit]
    rw [quad_add]
    ring
  · intro x
    simp only [woodQuad, quad_2, spike_grad, spikeQuad]
    rw [wood_left 1 κ spike_2 x one_ne_zero hKappaPos.ne' spike_norm, real_inner_comm]
    ring
  · intro η x
    have hc := spike_coords κ x
    constructor
    · simp only [euclid_2, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, hc.1]
      ring
    · simp only [euclid_2, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, hc.2]
      ring
  · intro η
    have h1 : η * κ - 1 ≤ max |1 - η * κ| |1 - η| :=
      le_trans (by rw [← neg_sub]; exact neg_le_abs _) (le_max_left _ _)
    have h2 : 1 - η ≤ max |1 - η * κ| |1 - η| :=
      le_trans (le_abs_self _) (le_max_right _ _)
    have hDenPos : 0 < κ + 1 := by linarith
    have hComb :
        (1 / (κ + 1)) * (η * κ - 1) + (κ / (κ + 1)) * (1 - η) = 1 - 2 / (κ + 1) := by
      field_simp [hDenPos.ne']
      ring
    have hW1 : 0 ≤ 1 / (κ + 1) := by positivity
    have hW2 : 0 ≤ κ / (κ + 1) := by positivity
    have hSum : (1 / (κ + 1)) + (κ / (κ + 1)) = 1 := by
      field_simp [hDenPos.ne']
      ring
    have hM1 := mul_le_mul_of_nonneg_left h1 hW1
    have hM2 := mul_le_mul_of_nonneg_left h2 hW2
    have hM :
        (1 / (κ + 1)) * (η * κ - 1) + (κ / (κ + 1)) * (1 - η) ≤
          ((1 / (κ + 1)) + (κ / (κ + 1))) * max |1 - η * κ| |1 - η| := by
      linarith
    rw [hComb, hSum, one_mul] at hM
    exact hM
  · intro η _ hEtaLt
    constructor
    · linarith
    · intro hLe
      linarith
  · intro η a b hEta ha hb
    by_cases hZero : a = 0 ∧ b = 0
    · simp only [muon_a, muon_b, hZero, and_self, ↓reduceIte, abs_zero, max_self]
      exact le_trans hEta (le_max_left _ _)
    · have hSsqPos : 0 < κ ^ 2 * a ^ 2 + b ^ 2 := by
        rcases not_and_or.mp hZero with ha0 | hb0
        · have h1 : 0 < κ ^ 2 * a ^ 2 := mul_pos (sq_pos_of_pos hKappaPos) (sq_pos_of_ne_zero ha0)
          nlinarith [sq_nonneg b]
        · have h1 : 0 < b ^ 2 := sq_pos_of_ne_zero hb0
          nlinarith [sq_nonneg (κ * a)]
      set s : ℝ := Real.sqrt (κ ^ 2 * a ^ 2 + b ^ 2)
      have hsPos : 0 < s := Real.sqrt_pos.mpr hSsqPos
      have hsLe : s ≤ Real.sqrt (κ ^ 2 + 1) * r := by
        have haSq : a ^ 2 ≤ r ^ 2 := by nlinarith [abs_le.mp ha]
        have hbSq : b ^ 2 ≤ r ^ 2 := by nlinarith [abs_le.mp hb]
        have hInside : κ ^ 2 * a ^ 2 + b ^ 2 ≤ (κ ^ 2 + 1) * r ^ 2 := by
          have h1 : κ ^ 2 * a ^ 2 ≤ κ ^ 2 * r ^ 2 :=
            mul_le_mul_of_nonneg_left haSq (sq_nonneg κ)
          linarith
        calc
          s = Real.sqrt (κ ^ 2 * a ^ 2 + b ^ 2) := rfl
          _ ≤ Real.sqrt ((κ ^ 2 + 1) * r ^ 2) := Real.sqrt_le_sqrt hInside
          _ = Real.sqrt (κ ^ 2 + 1) * Real.sqrt (r ^ 2) := Real.sqrt_mul (by positivity) _
          _ = Real.sqrt (κ ^ 2 + 1) * r := by rw [Real.sqrt_sq hr.le]
      have hKAle : κ * |a| ≤ s := by
        have h1 : (κ * |a|) ^ 2 ≤ κ ^ 2 * a ^ 2 + b ^ 2 := by
          rw [mul_pow, sq_abs]
          nlinarith [sq_nonneg b]
        simpa [s, Real.sqrt_sq (mul_nonneg hKappaPos.le (abs_nonneg a))] using Real.sqrt_le_sqrt h1
      have hBle : |b| ≤ s := by
        have h1 : b ^ 2 ≤ κ ^ 2 * a ^ 2 + b ^ 2 := by
          nlinarith [sq_nonneg (κ * a)]
        simpa [s, Real.sqrt_sq_eq_abs] using Real.sqrt_le_sqrt h1
      have hStepA : |muon_a κ η a b| ≤ max η (r - η / Real.sqrt (κ ^ 2 + 1)) := by
        have hEq : muon_a κ η a b = (1 - η * κ / s) * a := by
          simp only [muon_a, hZero, ↓reduceIte]
          ring
        rw [hEq, abs_mul]
        by_cases hCase : η * κ ≤ s
        · have hFacNonneg : 0 ≤ 1 - η * κ / s := by
            have h1 : η * κ / s ≤ 1 := (div_le_one hsPos).mpr hCase
            linarith
          have hFacLe : 1 - η * κ / s ≤ 1 - η / (Real.sqrt (κ ^ 2 + 1) * r) := by
            have h1 : η / (Real.sqrt (κ ^ 2 + 1) * r) ≤ η / s :=
              div_le_div_of_nonneg_left hEta hsPos hsLe
            have h2 : η / s ≤ η * κ / s := by
              have h3 : η ≤ η * κ := by nlinarith
              exact div_le_div_of_nonneg_right h3 hsPos.le
            linarith
          have hRhsNonneg : 0 ≤ 1 - η / (Real.sqrt (κ ^ 2 + 1) * r) := by
            have h1 : η ≤ Real.sqrt (κ ^ 2 + 1) * r := by nlinarith
            have h2 : η / (Real.sqrt (κ ^ 2 + 1) * r) ≤ 1 :=
              (div_le_one (mul_pos hRpos hr)).mpr h1
            linarith
          have hBound : (1 - η * κ / s) * |a| ≤ r - η / Real.sqrt (κ ^ 2 + 1) := by
            calc
              (1 - η * κ / s) * |a|
                ≤ (1 - η / (Real.sqrt (κ ^ 2 + 1) * r)) * |a| :=
                  mul_le_mul_of_nonneg_right hFacLe (abs_nonneg a)
              _ ≤ (1 - η / (Real.sqrt (κ ^ 2 + 1) * r)) * r :=
                  mul_le_mul_of_nonneg_left ha hRhsNonneg
              _ = r - η / Real.sqrt (κ ^ 2 + 1) := by
                  field_simp [hRpos.ne', hr.ne']
          rw [abs_of_nonneg hFacNonneg]
          exact le_trans hBound (le_max_right _ _)
        · have hGe : s ≤ η * κ := le_of_not_ge hCase
          have hFacNonpos : 1 - η * κ / s ≤ 0 := by
            have h1 : 1 ≤ η * κ / s := (one_le_div hsPos).mpr hGe
            linarith
          rw [abs_of_nonpos hFacNonpos]
          have hBound : -(1 - η * κ / s) * |a| ≤ η := by
            have h1 : (η * κ / s) * |a| = η * (κ * |a| / s) := by ring
            have h2 : κ * |a| / s ≤ 1 := (div_le_one hsPos).mpr hKAle
            have h3 : η * (κ * |a| / s) ≤ η := by nlinarith
            nlinarith [abs_nonneg a]
          exact le_trans hBound (le_max_left _ _)
      have hStepB : |muon_b κ η a b| ≤ max η (r - η / Real.sqrt (κ ^ 2 + 1)) := by
        have hEq : muon_b κ η a b = (1 - η / s) * b := by
          simp only [muon_b, hZero, ↓reduceIte]
          ring
        rw [hEq, abs_mul]
        by_cases hCase : η ≤ s
        · have hFacNonneg : 0 ≤ 1 - η / s := by
            have h1 : η / s ≤ 1 := (div_le_one hsPos).mpr hCase
            linarith
          have hFacLe : 1 - η / s ≤ 1 - η / (Real.sqrt (κ ^ 2 + 1) * r) := by
            have h1 : η / (Real.sqrt (κ ^ 2 + 1) * r) ≤ η / s :=
              div_le_div_of_nonneg_left hEta hsPos hsLe
            linarith
          have hRhsNonneg : 0 ≤ 1 - η / (Real.sqrt (κ ^ 2 + 1) * r) := by
            have h1 : η ≤ Real.sqrt (κ ^ 2 + 1) * r := le_trans hCase hsLe
            have h2 : η / (Real.sqrt (κ ^ 2 + 1) * r) ≤ 1 :=
              (div_le_one (mul_pos hRpos hr)).mpr h1
            linarith
          have hBound : (1 - η / s) * |b| ≤ r - η / Real.sqrt (κ ^ 2 + 1) := by
            calc
              (1 - η / s) * |b|
                ≤ (1 - η / (Real.sqrt (κ ^ 2 + 1) * r)) * |b| :=
                  mul_le_mul_of_nonneg_right hFacLe (abs_nonneg b)
              _ ≤ (1 - η / (Real.sqrt (κ ^ 2 + 1) * r)) * r :=
                  mul_le_mul_of_nonneg_left hb hRhsNonneg
              _ = r - η / Real.sqrt (κ ^ 2 + 1) := by
                  field_simp [hRpos.ne', hr.ne']
          rw [abs_of_nonneg hFacNonneg]
          exact le_trans hBound (le_max_right _ _)
        · have hGe : s ≤ η := le_of_not_ge hCase
          have hFacNonpos : 1 - η / s ≤ 0 := by
            have h1 : 1 ≤ η / s := (one_le_div hsPos).mpr hGe
            linarith
          rw [abs_of_nonpos hFacNonpos]
          have hBound : -(1 - η / s) * |b| ≤ η := by
            have h1 : (η / s) * |b| = η * (|b| / s) := by ring
            have h2 : |b| / s ≤ 1 := (div_le_one hsPos).mpr hBle
            have h3 : η * (|b| / s) ≤ η := by nlinarith
            nlinarith [abs_nonneg b]
          exact le_trans hBound (le_max_left _ _)
      exact max_le hStepA hStepB
  · intro η
    set R := Real.sqrt (κ ^ 2 + 1)
    have hDenPos : 0 < R + 1 := by linarith
    have h1 : η ≤ max η (r - η / R) := le_max_left _ _
    have h2 : r - η / R ≤ max η (r - η / R) := le_max_right _ _
    have hComb :
        (1 / (R + 1)) * η + (R / (R + 1)) * (r - η / R) = (R / (R + 1)) * r := by
      field_simp [hRpos.ne', hDenPos.ne']
      ring
    have hW1 : 0 ≤ 1 / (R + 1) := by positivity
    have hW2 : 0 ≤ R / (R + 1) := by positivity
    have hSum : 1 / (R + 1) + R / (R + 1) = 1 := by
      field_simp [hDenPos.ne']
      ring
    have hM1 := mul_le_mul_of_nonneg_left h1 hW1
    have hM2 := mul_le_mul_of_nonneg_left h2 hW2
    have hM :
        (1 / (R + 1)) * η + (R / (R + 1)) * (r - η / R) ≤
          (1 / (R + 1) + R / (R + 1)) * max η (r - η / R) := by
      linarith
    rw [hComb, hSum, one_mul] at hM
    exact hM
  · set R := Real.sqrt (κ ^ 2 + 1)
    have hDenPos : 0 < R + 1 := by linarith
    have hEq :
        r - muon_step κ r / R = (R / (R + 1)) * r := by
      simp only [muon_step]
      field_simp [hRpos.ne', hDenPos.ne']
      ring
    rw [hEq, muon_step, max_self]
  · set R := Real.sqrt (κ ^ 2 + 1)
    have hDenPos : 0 < R + 1 := by linarith
    have hNotZero : ¬ (r = 0 ∧ r = 0) := by
      intro h
      exact hr.ne' h.1
    have hSqrt : Real.sqrt (κ ^ 2 * r ^ 2 + r ^ 2) = R * r := by
      have hFac : κ ^ 2 * r ^ 2 + r ^ 2 = (κ ^ 2 + 1) * r ^ 2 := by ring
      rw [hFac, Real.sqrt_mul (by positivity), Real.sqrt_sq hr.le]
    simp only [muon_b, hNotZero, ↓reduceIte, hSqrt, muon_step]
    field_simp [hRpos.ne', hDenPos.ne', hr.ne']
    ring
  · set R := Real.sqrt (κ ^ 2 + 1)
    have hKappaLt : κ < R := by
      have hSq : κ ^ 2 < κ ^ 2 + 1 := by linarith
      simpa [R, Real.sqrt_sq hKappaPos.le] using Real.sqrt_lt_sqrt (sq_nonneg κ) hSq
    have hDen1 : 0 < κ + 1 := by linarith
    have hDen2 : 0 < R + 1 := by linarith
    have hInv : 1 / (R + 1) < 1 / (κ + 1) :=
      one_div_lt_one_div_of_lt hDen1 (by linarith)
    have hEq : R / (R + 1) = 1 - 1 / (R + 1) := by
      field_simp [hDen2.ne']
      ring
    linarith

/-! ### 7. Certified Information-Theoretic Query Floor -/

private def spike_inst (p : NmParams) (hValid : nmSpec.valid p)
    (u : EuclideanSpace ℝ (Fin p.pub.dim)) (hu : ‖u‖ = 1)
    (center : EuclideanSpace ℝ (Fin p.pub.dim))
    (hRad :
      spikeQuad p.bulk p.spike u (p.pub.initPt - center) =
        2 * p.initGap / p.plConst) : NmInst p :=
  { spikeDir := u
    hUnit := hu
    obj := fun x ↦
      (p.plConst / 2) * spikeQuad p.bulk p.spike u (x - center)
    grad := fun x ↦
      p.plConst • spikeOp p.bulk p.spike u (x - center)
    optVal := 0
    hLower := fun x ↦ by
      rcases hValid with ⟨_, _, hBulk, hSpike, _, _, _, hMu, _, _, _⟩
      exact mul_nonneg (by positivity) (spike_pos _ _ _ _ hBulk hSpike)
    hInit := by
      rcases hValid with ⟨_, _, _, _, _, _, _, hMu, _, _, _⟩
      simp only [sub_zero, hRad]
      have hEq : (p.plConst / 2) * (2 * p.initGap / p.plConst) = p.initGap := by
        field_simp [hMu.ne']
      linarith
    hSmooth := fun x y ↦ by
      rcases hValid with ⟨_, _, hBulk, hSpike, _, _, _, _, hMuL, _, _⟩
      have hSplit : y - center = (x - center) + (y - x) := by abel
      rw [hSplit, quad_add, inner_smul_left]
      simp only [conj_trivial]
      have hQuadNonneg := spike_pos p.bulk p.spike u (y - x) hBulk hSpike
      nlinarith
    hPl := fun x ↦ by
      rcases hValid with ⟨_, _, hBulk, hSpike, _, _, _, hMu, _, _, _⟩
      have hSpikePos : 0 < p.spike := by linarith
      simp only [sub_zero, woodQuad, wood_smul, inner_smul_left, inner_smul_right, conj_trivial]
      rw [wood_left p.bulk p.spike u (x - center) hBulk.ne' hSpikePos.ne' hu, real_inner_comm]
      simp only [spikeQuad]
      ring_nf
      exact le_rfl }

/-- Certified information-theoretic lower bound: any nontrivial target `ε < Δ₀` strictly requires
at least one oracle query on `nmSpec` (simultaneously certifying non-vacuity of
`nmSpec.admissible`). -/
theorem nmLower : LowerBound nmSpec nmFloor := by
  intro make p hValid T hT
  dsimp only [nmSpec, nmFloor] at p hValid hT ⊢
  have hTolLt : p.tol < p.initGap := by
    by_contra hGe
    simp [hGe] at hT
  have hT0 : T = 0 := by
    simp only [hTolLt, ↓reduceIte] at hT
    exact Nat.lt_one_iff.mp hT
  subst hT0
  rcases hValid with ⟨hDim, hL, hBulk, hSpike, hWhit0, hBias0, hCombLt, hMu, hMuL, hGap, hTol⟩
  have hV : nmSpec.valid p :=
    ⟨hDim, hL, hBulk, hSpike, hWhit0, hBias0, hCombLt, hMu, hMuL, hGap, hTol⟩
  have hSpikePos : 0 < p.spike := by linarith
  let u : EuclideanSpace ℝ (Fin p.pub.dim) := EuclideanSpace.single ⟨0, hDim⟩ 1
  have hu : ‖u‖ = 1 := by
    simp [u]
  have huQuad : spikeQuad p.bulk p.spike u u = p.bulk * p.spike := by
    have huu : inner ℝ u u = 1 := inner_self u hu
    simp only [spikeQuad, spikeOp, inner_smul_right, inner_add_right, huu]
    ring
  let r : ℝ := Real.sqrt (2 * p.initGap / (p.plConst * p.bulk * p.spike))
  have hrSq : r ^ 2 = 2 * p.initGap / (p.plConst * p.bulk * p.spike) :=
    Real.sq_sqrt (by positivity)
  have hvQuad : spikeQuad p.bulk p.spike u (r • u) = 2 * p.initGap / p.plConst := by
    rw [spike_quad, huQuad, hrSq]
    field_simp [hMu.ne', hBulk.ne', hSpikePos.ne']
  have hRadPlus :
      spikeQuad p.bulk p.spike u (p.pub.initPt - (p.pub.initPt + r • u)) =
        2 * p.initGap / p.plConst := by
    rw [show p.pub.initPt - (p.pub.initPt + r • u) = -(r • u) by abel, quad_neg, hvQuad]
  have hRadMinus :
      spikeQuad p.bulk p.spike u (p.pub.initPt - (p.pub.initPt - r • u)) =
        2 * p.initGap / p.plConst := by
    rw [show p.pub.initPt - (p.pub.initPt - r • u) = r • u by abel, hvQuad]
  let inst1 := spike_inst p hV u hu (p.pub.initPt + r • u) hRadPlus
  let inst2 := spike_inst p hV u hu (p.pub.initPt - r • u) hRadMinus
  let o1 : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (NmReply p.pub.dim) :=
    ⟨fun _ _ x ↦ { gradEst := inst1.grad x, precGrad := woodInv p.bulk p.spike u (inst1.grad x) }⟩
  let o2 : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (NmReply p.pub.dim) :=
    ⟨fun _ _ x ↦ { gradEst := inst2.grad x, precGrad := woodInv p.bulk p.spike u (inst2.grad x) }⟩
  have hAdm1 : nmSpec.admissible p inst1 o1 := fun _ _ x ↦ by
    constructor
    · simp only [o1, inst1, spike_inst, sub_self, woodQuad, inner_zero_left]
      exact mul_nonneg (sq_nonneg _) (wood_pos _ _ _ _ hBulk hSpike hu)
    · simp only [o1, inst1, spike_inst, sub_self, spikeQuad, inner_zero_left]
      exact mul_nonneg (sq_nonneg _) (wood_pos _ _ _ _ hBulk hSpike hu)
  have hAdm2 : nmSpec.admissible p inst2 o2 := fun _ _ x ↦ by
    constructor
    · simp only [o2, inst2, spike_inst, sub_self, woodQuad, inner_zero_left]
      exact mul_nonneg (sq_nonneg _) (wood_pos _ _ _ _ hBulk hSpike hu)
    · simp only [o2, inst2, spike_inst, sub_self, spikeQuad, inner_zero_left]
      exact mul_nonneg (sq_nonneg _) (wood_pos _ _ _ _ hBulk hSpike hu)
  set xOut : EuclideanSpace ℝ (Fin p.pub.dim) := run o1 () (make p.pub) 0
  have hSame : run o2 () (make p.pub) 0 = xOut :=
    run_congr o2 o1 () (make p.pub) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  have hPara :
      spikeQuad p.bulk p.spike u (xOut - (p.pub.initPt + r • u)) +
          spikeQuad p.bulk p.spike u (xOut - (p.pub.initPt - r • u)) =
        2 * spikeQuad p.bulk p.spike u (xOut - p.pub.initPt) +
          2 * (2 * p.initGap / p.plConst) := by
    have h1 : xOut - (p.pub.initPt + r • u) = (xOut - p.pub.initPt) - r • u := by abel
    have h2 : xOut - (p.pub.initPt - r • u) = (xOut - p.pub.initPt) + r • u := by abel
    rw [h1, h2, quad_sub, quad_add, hvQuad]
    ring
  by_cases hBig1 :
      2 * p.initGap / p.plConst ≤
        spikeQuad p.bulk p.spike u (xOut - (p.pub.initPt + r • u))
  · refine ⟨inst1, o1, hAdm1, fun hOk ↦ ?_⟩
    have hVal : p.initGap ≤ inst1.obj xOut - inst1.optVal := by
      simp only [inst1, spike_inst, sub_zero]
      have hMul := mul_le_mul_of_nonneg_left hBig1 (by positivity : (0 : ℝ) ≤ p.plConst / 2)
      have hEq : (p.plConst / 2) * (2 * p.initGap / p.plConst) = p.initGap := by
        field_simp [hMu.ne']
      linarith
    have hOk' : inst1.obj xOut - inst1.optVal ≤ p.tol := hOk
    linarith
  · have hZnonneg := spike_pos p.bulk p.spike u (xOut - p.pub.initPt) hBulk hSpike
    have hBig2 :
        2 * p.initGap / p.plConst ≤
          spikeQuad p.bulk p.spike u (xOut - (p.pub.initPt - r • u)) := by
      linarith
    refine ⟨inst2, o2, hAdm2, fun hOk ↦ ?_⟩
    have hVal : p.initGap ≤ inst2.obj xOut - inst2.optVal := by
      simp only [inst2, spike_inst, sub_zero]
      have hMul := mul_le_mul_of_nonneg_left hBig2 (by positivity : (0 : ℝ) ≤ p.plConst / 2)
      have hEq : (p.plConst / 2) * (2 * p.initGap / p.plConst) = p.initGap := by
        field_simp [hMu.ne']
      linarith
    have hOk' : inst2.obj xOut - inst2.optVal ≤ p.tol := by
      rw [← hSame]
      exact hOk
    linarith

end

end

end BauxResearch.Bench.NewtonMuon
