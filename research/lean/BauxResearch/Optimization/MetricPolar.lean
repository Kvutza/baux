module

public import Mathlib.Analysis.Matrix.HermitianFunctionalCalculus
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Relativistic Metric-Polar Unification of Curvature-Weighted Target Propagation and Spectral LMOs

Formalizes the exact variational unification between curvature-weighted Gauss–Newton Target
Propagation (`CGTP`, Castiglione–Buckley–Simpson, arXiv:2610.26283) and blockwise spectral-norm
linear minimization oracles (`Monarch-Muon`, Miasnikov et al., arXiv:2610.17429; Muon tight
complexity, arXiv:2611.41906).

Given SPD input and pre-activation curvature metrics `P_L : Matrix m m ℝ`, `P_R : Matrix n n ℝ`,
curvature whitening `X = P_L^{1/2} ΔW P_R^{1/2}`, `M̃ = P_L^{-1/2} M P_R^{-1/2}` reduces the CGTP
quadratic model to `q(X) = ⟨M̃, X⟩_F + (1/2) ‖X‖_F²` and identifies the Mahalanobis-to-curvature
operator norm `sup_{uᵀ P_L⁻¹ u ≤ 1} ‖ΔWᵀ u‖_{P_R}` with `‖X‖_op`.

On the open curvature-operator ball `{X : Xᵀ X ≺ η² I}`, the **Relativistic Hemisphere Potential**
`Ψ_η(X) = η² tr(I - (I - η⁻² Xᵀ X)^{1/2})` has dual `Ψ_η*(M̃) = η² tr((I + η⁻² M̃ᵀ M̃)^{1/2} - I)`
and satisfies an exact five-line sum-of-squares Fenchel identity (`sos_id`) requiring neither SVD
nor von Neumann's trace inequality. Its unique SVD-free minimizer
`ΔW⋆(η) = -P_L^{-1/2} M̃ (I + η⁻² M̃ᵀ M̃)^{-1/2} P_R^{-1/2}` is strictly contained in the spectral
trust ball (`ball_strict`, `metric_ball`), strictly decreases the CGTP quadratic for every `η > 0`
and `M̃ ≠ 0` (`cgtp_neg`), achieves at least `8/9` of the exact SVD spectral-clipped decrease
pointwise on every singular value (`clip_ratio`), and smoothly interpolates between exact
second-order CGTP/KFAC (`σ ≪ η`) and Metric-Polar/Muon (`σ ≫ η`).
-/

namespace BauxResearch.Optimization.MetricPolar

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators MatrixOrder

section Helpers

variable {m n : Type*} [Fintype m] [Fintype n]

/-- Frobenius inner product `⟨A, B⟩_F = tr(Aᵀ B)` on real `m × n` matrices. -/
def frobInner (A B : Matrix m n ℝ) : ℝ :=
  (Aᵀ * B).trace

/-- Squared Frobenius norm `‖A‖_F² = tr(Aᵀ A)`. -/
def frobSq (A : Matrix m n ℝ) : ℝ :=
  frobInner A A

lemma frob_sum (A B : Matrix m n ℝ) :
    frobInner A B = ∑ j : n, ∑ i : m, A i j * B i j := by
  simp [frobInner, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]

lemma frob_sq (A : Matrix m n ℝ) :
    frobSq A = ∑ j : n, ∑ i : m, (A i j) ^ 2 := by
  simp [frobSq, frob_sum, sq]

theorem frob_nonneg (A : Matrix m n ℝ) : 0 ≤ frobSq A := by
  rw [frob_sq]
  exact Finset.sum_nonneg fun _ _ ↦ Finset.sum_nonneg fun _ _ ↦ sq_nonneg _

theorem frob_zero (A : Matrix m n ℝ) : frobSq A = 0 ↔ A = 0 := by
  rw [frob_sq]
  constructor
  · intro h
    ext i j
    have h1 : ∀ j' ∈ (Finset.univ : Finset n), ∑ i' : m, (A i' j') ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ ↦
        Finset.sum_nonneg fun _ _ ↦ sq_nonneg _).mp h
    have h2 : ∀ i' ∈ (Finset.univ : Finset m), (A i' j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ ↦ sq_nonneg _).mp (h1 j (Finset.mem_univ j))
    exact sq_eq_zero_iff.mp (h2 i (Finset.mem_univ i))
  · intro h
    subst h
    simp

omit [Fintype n] in
lemma gram_herm (M : Matrix m n ℝ) : (Mᵀ * M).IsHermitian := by
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
    (Matrix.posSemidef_conjTranspose_mul_self M).isHermitian

omit [Fintype n] in
lemma gram_psd (M : Matrix m n ℝ) : (Mᵀ * M).PosSemidef := by
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_conjTranspose_mul_self M

variable [DecidableEq m] [DecidableEq n]

omit [DecidableEq m] in
lemma gram_eigs (M : Matrix m n ℝ) (i : n) : 0 ≤ (gram_herm M).eigenvalues i :=
  (gram_psd M).eigenvalues_nonneg i

lemma unit_left {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    (hA.eigenvectorUnitary : Matrix n n ℝ) * (hA.eigenvectorUnitary : Matrix n n ℝ)ᵀ = 1 := by
  have h := Unitary.coe_mul_star_self hA.eigenvectorUnitary
  simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h

lemma unit_right {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    (hA.eigenvectorUnitary : Matrix n n ℝ)ᵀ * (hA.eigenvectorUnitary : Matrix n n ℝ) = 1 := by
  have h := Unitary.coe_star_mul_self hA.eigenvectorUnitary
  simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h

lemma cfc_def' {A : Matrix n n ℝ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    hA.cfc f = (hA.eigenvectorUnitary : Matrix n n ℝ) *
      diagonal (f ∘ hA.eigenvalues) * (hA.eigenvectorUnitary : Matrix n n ℝ)ᵀ := by
  simp [Matrix.IsHermitian.cfc, Unitary.conjStarAlgAut_apply,
    Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]

lemma cfc_trans {A : Matrix n n ℝ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    (hA.cfc f)ᵀ = hA.cfc f := by
  rw [cfc_def', Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.diagonal_transpose, Matrix.mul_assoc]

lemma cfc_herm {A : Matrix n n ℝ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    (hA.cfc f).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
  exact cfc_trans hA f

lemma cfc_mul {A : Matrix n n ℝ} (hA : A.IsHermitian) (f g : ℝ → ℝ) :
    hA.cfc f * hA.cfc g = hA.cfc (fun t ↦ f t * g t) := by
  set U : Matrix n n ℝ := ↑hA.eigenvectorUnitary
  rw [cfc_def', cfc_def', cfc_def']
  calc
    U * diagonal (f ∘ hA.eigenvalues) * Uᵀ * (U * diagonal (g ∘ hA.eigenvalues) * Uᵀ)
      = U * diagonal (f ∘ hA.eigenvalues) * ((Uᵀ * U) * diagonal (g ∘ hA.eigenvalues)) * Uᵀ := by
          simp only [Matrix.mul_assoc]
    _ = U * (diagonal (f ∘ hA.eigenvalues) * diagonal (g ∘ hA.eigenvalues)) * Uᵀ := by
          rw [unit_right hA, Matrix.one_mul, ← Matrix.mul_assoc]
    _ = U * diagonal ((fun t ↦ f t * g t) ∘ hA.eigenvalues) * Uᵀ := by
          rw [Matrix.diagonal_mul_diagonal]
          rfl

lemma cfc_add {A : Matrix n n ℝ} (hA : A.IsHermitian) (f g : ℝ → ℝ) :
    hA.cfc f + hA.cfc g = hA.cfc (fun t ↦ f t + g t) := by
  rw [cfc_def', cfc_def', cfc_def', ← Matrix.add_mul, ← Matrix.mul_add]
  congr 2
  ext i j
  by_cases h : i = j <;> simp [h]

lemma cfc_sub {A : Matrix n n ℝ} (hA : A.IsHermitian) (f g : ℝ → ℝ) :
    hA.cfc f - hA.cfc g = hA.cfc (fun t ↦ f t - g t) := by
  rw [cfc_def', cfc_def', cfc_def', ← Matrix.sub_mul, ← Matrix.mul_sub]
  congr 2
  ext i j
  by_cases h : i = j <;> simp [h]

lemma cfc_smul {A : Matrix n n ℝ} (hA : A.IsHermitian) (c : ℝ) (f : ℝ → ℝ) :
    c • hA.cfc f = hA.cfc (fun t ↦ c * f t) := by
  rw [cfc_def', cfc_def', ← Matrix.smul_mul, ← Matrix.mul_smul]
  congr 2
  ext i j
  by_cases h : i = j <;> simp [h]

lemma cfc_one {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    hA.cfc (fun _ ↦ 1) = 1 := by
  rw [cfc_def']
  have hd : diagonal ((fun _ : ℝ ↦ (1 : ℝ)) ∘ hA.eigenvalues) = (1 : Matrix n n ℝ) := by
    ext i j; simp [Matrix.diagonal_apply, Matrix.one_apply]
  rw [hd, Matrix.mul_one, unit_left hA]

lemma cfc_id {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    hA.cfc id = A := by
  rw [cfc_def']
  have hSpec := hA.spectral_theorem
  simpa [Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial] using hSpec.symm

lemma cfc_congr {A : Matrix n n ℝ} (hA : A.IsHermitian) {f g : ℝ → ℝ}
    (h : ∀ i : n, f (hA.eigenvalues i) = g (hA.eigenvalues i)) :
    hA.cfc f = hA.cfc g := by
  rw [cfc_def', cfc_def']
  congr 2
  ext i j
  by_cases hij : i = j
  · subst hij; simp [h i]
  · simp [hij]

lemma cfc_trace {A : Matrix n n ℝ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    (hA.cfc f).trace = ∑ i : n, f (hA.eigenvalues i) := by
  rw [cfc_def', Matrix.trace_mul_cycle, unit_right hA, Matrix.one_mul, Matrix.trace_diagonal]
  rfl

lemma cfc_posdef {A : Matrix n n ℝ} (hA : A.IsHermitian) {f : ℝ → ℝ}
    (hf : ∀ i : n, 0 < f (hA.eigenvalues i)) :
    (hA.cfc f).PosDef := by
  refine Matrix.posDef_iff_dotProduct_mulVec.mpr ⟨cfc_herm hA f, fun x hx ↦ ?_⟩
  rw [cfc_def']
  set U : Matrix n n ℝ := ↑hA.eigenvectorUnitary
  set y : n → ℝ := Uᵀ *ᵥ x
  have hy : y ≠ 0 := by
    intro h0
    apply hx
    have h1 : U *ᵥ y = 0 := by simp [h0]
    rw [show U *ᵥ y = (U * Uᵀ) *ᵥ x by simp [y, Matrix.mulVec_mulVec],
      unit_left hA, Matrix.one_mulVec] at h1
    exact h1
  have hQuad : star x ⬝ᵥ ((U * diagonal (f ∘ hA.eigenvalues) * Uᵀ) *ᵥ x) =
      ∑ i : n, f (hA.eigenvalues i) * (y i) ^ 2 := by
    calc
      star x ⬝ᵥ ((U * diagonal (f ∘ hA.eigenvalues) * Uᵀ) *ᵥ x)
        = x ⬝ᵥ (U *ᵥ (diagonal (f ∘ hA.eigenvalues) *ᵥ y)) := by
            simp [y, Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = (Uᵀ *ᵥ x) ⬝ᵥ (diagonal (f ∘ hA.eigenvalues) *ᵥ y) := by
            rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = y ⬝ᵥ (diagonal (f ∘ hA.eigenvalues) *ᵥ y) := rfl
      _ = ∑ i : n, f (hA.eigenvalues i) * (y i) ^ 2 := by
            simp [dotProduct, Matrix.mulVec_diagonal]
            exact Finset.sum_congr rfl fun i _ ↦ by ring
  rw [hQuad]
  obtain ⟨j, hj⟩ : ∃ j, y j ≠ 0 := Function.ne_iff.mp hy
  refine Finset.sum_pos' (fun i _ ↦ mul_nonneg (hf i).le (sq_nonneg _)) ?_
  exact ⟨j, Finset.mem_univ j, mul_pos (hf j) (sq_pos_of_ne_zero hj)⟩

lemma cfc_psd {A : Matrix n n ℝ} (hA : A.IsHermitian) {f : ℝ → ℝ}
    (hf : ∀ i : n, 0 ≤ f (hA.eigenvalues i)) :
    (hA.cfc f).PosSemidef := by
  refine Matrix.posSemidef_iff_dotProduct_mulVec.mpr ⟨cfc_herm hA f, fun x ↦ ?_⟩
  rw [cfc_def']
  set U : Matrix n n ℝ := ↑hA.eigenvectorUnitary
  set y : n → ℝ := Uᵀ *ᵥ x
  have hQuad : star x ⬝ᵥ ((U * diagonal (f ∘ hA.eigenvalues) * Uᵀ) *ᵥ x) =
      ∑ i : n, f (hA.eigenvalues i) * (y i) ^ 2 := by
    calc
      star x ⬝ᵥ ((U * diagonal (f ∘ hA.eigenvalues) * Uᵀ) *ᵥ x)
        = x ⬝ᵥ (U *ᵥ (diagonal (f ∘ hA.eigenvalues) *ᵥ y)) := by
            simp [y, Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = (Uᵀ *ᵥ x) ⬝ᵥ (diagonal (f ∘ hA.eigenvalues) *ᵥ y) := by
            rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = y ⬝ᵥ (diagonal (f ∘ hA.eigenvalues) *ᵥ y) := rfl
      _ = ∑ i : n, f (hA.eigenvalues i) * (y i) ^ 2 := by
            simp [dotProduct, Matrix.mulVec_diagonal]
            exact Finset.sum_congr rfl fun i _ ↦ by ring
  rw [hQuad]
  exact Finset.sum_nonneg fun i _ ↦ mul_nonneg (hf i) (sq_nonneg _)

/-- Positive-definite matrix square root `P^{1/2}` via spectral functional calculus. -/
def matSqrt {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    Matrix k k ℝ :=
  hP.isHermitian.cfc Real.sqrt

/-- Positive-definite inverse square root `P^{-1/2}` via spectral functional calculus. -/
def invSqrt {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    Matrix k k ℝ :=
  hP.isHermitian.cfc (fun t ↦ (Real.sqrt t)⁻¹)

lemma sqrt_sq {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    matSqrt hP * matSqrt hP = P := by
  rw [matSqrt, cfc_mul]
  calc
    hP.isHermitian.cfc (fun t ↦ Real.sqrt t * Real.sqrt t) = hP.isHermitian.cfc id := by
      refine cfc_congr hP.isHermitian fun i ↦ ?_
      exact Real.mul_self_sqrt (hP.eigenvalues_pos i).le
    _ = P := cfc_id hP.isHermitian

lemma sqrt_inv {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    matSqrt hP * invSqrt hP = 1 := by
  rw [matSqrt, invSqrt, cfc_mul]
  calc
    hP.isHermitian.cfc (fun t ↦ Real.sqrt t * (Real.sqrt t)⁻¹)
      = hP.isHermitian.cfc (fun _ ↦ 1) := by
          refine cfc_congr hP.isHermitian fun i ↦ ?_
          exact mul_inv_cancel₀ (Real.sqrt_pos.mpr (hP.eigenvalues_pos i)).ne'
    _ = 1 := cfc_one hP.isHermitian

lemma inv_sqrt {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    invSqrt hP * matSqrt hP = 1 := by
  rw [invSqrt, matSqrt, cfc_mul]
  calc
    hP.isHermitian.cfc (fun t ↦ (Real.sqrt t)⁻¹ * Real.sqrt t)
      = hP.isHermitian.cfc (fun _ ↦ 1) := by
          refine cfc_congr hP.isHermitian fun i ↦ ?_
          exact inv_mul_cancel₀ (Real.sqrt_pos.mpr (hP.eigenvalues_pos i)).ne'
    _ = 1 := cfc_one hP.isHermitian

lemma sqrt_trans {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    (matSqrt hP)ᵀ = matSqrt hP :=
  cfc_trans hP.isHermitian Real.sqrt

lemma inv_trans {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    (invSqrt hP)ᵀ = invSqrt hP :=
  cfc_trans hP.isHermitian (fun t ↦ (Real.sqrt t)⁻¹)

lemma inv_sq {k : Type*} [Fintype k] [DecidableEq k] {P : Matrix k k ℝ} (hP : P.PosDef) :
    invSqrt hP * invSqrt hP = P⁻¹ := by
  have hMul : P * (invSqrt hP * invSqrt hP) = 1 := by
    calc
      P * (invSqrt hP * invSqrt hP)
        = (matSqrt hP * matSqrt hP) * (invSqrt hP * invSqrt hP) := by rw [sqrt_sq hP]
      _ = matSqrt hP * ((matSqrt hP * invSqrt hP) * invSqrt hP) := by
            simp only [Matrix.mul_assoc]
      _ = matSqrt hP * (1 * invSqrt hP) := by rw [sqrt_inv hP]
      _ = matSqrt hP * invSqrt hP := by rw [Matrix.one_mul]
      _ = 1 := sqrt_inv hP
  have hDet : IsUnit P.det := isUnit_iff_ne_zero.mpr hP.det_pos.ne'
  calc
    invSqrt hP * invSqrt hP
      = 1 * (invSqrt hP * invSqrt hP) := (Matrix.one_mul _).symm
    _ = (P⁻¹ * P) * (invSqrt hP * invSqrt hP) := by rw [Matrix.nonsing_inv_mul _ hDet]
    _ = P⁻¹ * (P * (invSqrt hP * invSqrt hP)) := by rw [Matrix.mul_assoc]
    _ = P⁻¹ := by rw [hMul, Matrix.mul_one]

end Helpers

/-! ### 1. Curvature Whitening and Operator-Norm Equivalence -/

section Whitening

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Curvature-whitened gradient `M̃ = P_L^{-1/2} M P_R^{-1/2}`. -/
def whitenGrad {P_L : Matrix m m ℝ} {P_R : Matrix n n ℝ}
    (hL : P_L.PosDef) (hR : P_R.PosDef) (M : Matrix m n ℝ) : Matrix m n ℝ :=
  invSqrt hL * M * invSqrt hR

/-- Curvature-whitened weight step `X = P_L^{1/2} ΔW P_R^{1/2}`. -/
def whitenStep {P_L : Matrix m m ℝ} {P_R : Matrix n n ℝ}
    (hL : P_L.PosDef) (hR : P_R.PosDef) (Δ : Matrix m n ℝ) : Matrix m n ℝ :=
  matSqrt hL * Δ * matSqrt hR

/-- Unwhitened CGTP quadratic model `⟨M, Δ⟩_F + (1/2) tr(Δᵀ P_L Δ P_R)`. -/
def curvQuad (P_L : Matrix m m ℝ) (P_R : Matrix n n ℝ) (M Δ : Matrix m n ℝ) : ℝ :=
  frobInner M Δ + (1 / 2) * (Δᵀ * P_L * Δ * P_R).trace

/-- Isotropic quadratic model `⟨M̃, X⟩_F + (1/2) ‖X‖_F²` in whitened coordinates. -/
def cgtpQuad (M X : Matrix m n ℝ) : ℝ :=
  frobInner M X + (1 / 2) * frobSq X

/-- Exact curvature-whitening identity: the Kronecker-curved CGTP surrogate equals the isotropic
quadratic in whitened coordinates `X = P_L^{1/2} Δ P_R^{1/2}`, `M̃ = P_L^{-1/2} M P_R^{-1/2}`. -/
theorem whiten_quad {P_L : Matrix m m ℝ} {P_R : Matrix n n ℝ}
    (hL : P_L.PosDef) (hR : P_R.PosDef) (M Δ : Matrix m n ℝ) :
    curvQuad P_L P_R M Δ = cgtpQuad (whitenGrad hL hR M) (whitenStep hL hR Δ) := by
  unfold curvQuad cgtpQuad whitenGrad whitenStep frobSq frobInner
  have hLin : ((invSqrt hL * M * invSqrt hR)ᵀ * (matSqrt hL * Δ * matSqrt hR)).trace =
      (Mᵀ * Δ).trace := by
    calc
      ((invSqrt hL * M * invSqrt hR)ᵀ * (matSqrt hL * Δ * matSqrt hR)).trace
        = (invSqrt hR * Mᵀ * (invSqrt hL * matSqrt hL) * Δ * matSqrt hR).trace := by
            simp only [Matrix.transpose_mul, inv_trans, Matrix.mul_assoc]
      _ = (invSqrt hR * Mᵀ * Δ * matSqrt hR).trace := by
            rw [inv_sqrt hL, Matrix.mul_one]
      _ = (matSqrt hR * invSqrt hR * Mᵀ * Δ).trace := by
            rw [Matrix.trace_mul_comm]; simp only [Matrix.mul_assoc]
      _ = (Mᵀ * Δ).trace := by rw [sqrt_inv hR, Matrix.one_mul]
  have hQuad : ((matSqrt hL * Δ * matSqrt hR)ᵀ * (matSqrt hL * Δ * matSqrt hR)).trace =
      (Δᵀ * P_L * Δ * P_R).trace := by
    calc
      ((matSqrt hL * Δ * matSqrt hR)ᵀ * (matSqrt hL * Δ * matSqrt hR)).trace
        = (matSqrt hR * Δᵀ * (matSqrt hL * matSqrt hL) * Δ * matSqrt hR).trace := by
            simp only [Matrix.transpose_mul, sqrt_trans, Matrix.mul_assoc]
      _ = (matSqrt hR * Δᵀ * P_L * Δ * matSqrt hR).trace := by rw [sqrt_sq hL]
      _ = (matSqrt hR * matSqrt hR * Δᵀ * P_L * Δ).trace := by
            rw [Matrix.trace_mul_comm]; simp only [Matrix.mul_assoc]
      _ = (P_R * (Δᵀ * P_L * Δ)).trace := by rw [sqrt_sq hR]; simp only [Matrix.mul_assoc]
      _ = (Δᵀ * P_L * Δ * P_R).trace := by rw [Matrix.trace_mul_comm]
  rw [hLin, hQuad]

/-- Exact Mahalanobis-to-curvature operator-norm isometry: setting `v = P_L^{-1/2} u` and
`X = P_L^{1/2} Δ P_R^{1/2}` preserves both the Mahalanobis input norm `uᵀ P_L⁻¹ u = ‖v‖₂²` and
the curvature output norm `(Δᵀ u)ᵀ P_R (Δᵀ u) = ‖Xᵀ v‖₂²`. -/
theorem curv_norm {P_L : Matrix m m ℝ} {P_R : Matrix n n ℝ}
    (hL : P_L.PosDef) (hR : P_R.PosDef) (Δ : Matrix m n ℝ) (u : m → ℝ) :
    let v := (invSqrt hL) *ᵥ u
    let X := whitenStep hL hR Δ
    u ⬝ᵥ (P_L⁻¹ *ᵥ u) = v ⬝ᵥ v ∧
      (Δᵀ *ᵥ u) ⬝ᵥ (P_R *ᵥ (Δᵀ *ᵥ u)) = (Xᵀ *ᵥ v) ⬝ᵥ (Xᵀ *ᵥ v) := by
  intro v X
  constructor
  · calc
      u ⬝ᵥ (P_L⁻¹ *ᵥ u)
        = u ⬝ᵥ ((invSqrt hL * invSqrt hL) *ᵥ u) := by rw [inv_sq hL]
      _ = u ⬝ᵥ (invSqrt hL *ᵥ v) := by simp [v, Matrix.mulVec_mulVec]
      _ = ((invSqrt hL)ᵀ *ᵥ u) ⬝ᵥ v := by
            rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = v ⬝ᵥ v := by rw [inv_trans hL]
  · have hXv : Xᵀ *ᵥ v = matSqrt hR *ᵥ (Δᵀ *ᵥ u) := by
      calc
        Xᵀ *ᵥ v
          = (matSqrt hR * Δᵀ * matSqrt hL) *ᵥ (invSqrt hL *ᵥ u) := by
              simp [X, v, whitenStep, Matrix.transpose_mul, sqrt_trans, Matrix.mul_assoc]
        _ = (matSqrt hR * Δᵀ * (matSqrt hL * invSqrt hL)) *ᵥ u := by
              simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = (matSqrt hR * Δᵀ) *ᵥ u := by rw [sqrt_inv hL, Matrix.mul_one]
        _ = matSqrt hR *ᵥ (Δᵀ *ᵥ u) := by rw [Matrix.mulVec_mulVec]
    rw [hXv]
    calc
      (Δᵀ *ᵥ u) ⬝ᵥ (P_R *ᵥ (Δᵀ *ᵥ u))
        = (Δᵀ *ᵥ u) ⬝ᵥ ((matSqrt hR * matSqrt hR) *ᵥ (Δᵀ *ᵥ u)) := by rw [sqrt_sq hR]
      _ = (Δᵀ *ᵥ u) ⬝ᵥ (matSqrt hR *ᵥ (matSqrt hR *ᵥ (Δᵀ *ᵥ u))) := by
            rw [← Matrix.mulVec_mulVec]
      _ = ((matSqrt hR)ᵀ *ᵥ (Δᵀ *ᵥ u)) ⬝ᵥ (matSqrt hR *ᵥ (Δᵀ *ᵥ u)) := by
            rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = (matSqrt hR *ᵥ (Δᵀ *ᵥ u)) ⬝ᵥ (matSqrt hR *ᵥ (Δᵀ *ᵥ u)) := by rw [sqrt_trans hR]

end Whitening

/-! ### 2. Relativistic Hemisphere Potential and Exact Sum-of-Squares Fenchel Duality -/

section Relativistic

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]

/-- Spectral factor `Q = (I + η⁻² Mᵀ M)^{1/2}`. -/
def relQ (η : ℝ) (M : Matrix m n ℝ) : Matrix n n ℝ :=
  (gram_herm M).cfc (fun t ↦ Real.sqrt (1 + t / η ^ 2))

/-- Square root `Q^{1/2}` of the relativistic spectral factor. -/
def relHalf (η : ℝ) (M : Matrix m n ℝ) : Matrix n n ℝ :=
  (gram_herm M).cfc (fun t ↦ Real.sqrt (Real.sqrt (1 + t / η ^ 2)))

/-- Inverse square root `Q^{-1/2}` of the relativistic spectral factor. -/
def relInvhalf (η : ℝ) (M : Matrix m n ℝ) : Matrix n n ℝ :=
  (gram_herm M).cfc (fun t ↦ (Real.sqrt (Real.sqrt (1 + t / η ^ 2)))⁻¹)

/-- Inverse `Q^{-1} = (I + η⁻² Mᵀ M)^{-1/2}` of the relativistic spectral factor. -/
def relInv (η : ℝ) (M : Matrix m n ℝ) : Matrix n n ℝ :=
  (gram_herm M).cfc (fun t ↦ (Real.sqrt (1 + t / η ^ 2))⁻¹)

/-- SVD-free Relativistic Metric-Polar step `X⋆ = -M (I + η⁻² Mᵀ M)^{-1/2}` in whitened space. -/
def relStep (η : ℝ) (M : Matrix m n ℝ) : Matrix m n ℝ :=
  -(M * relInv η M)

/-- Hemisphere complementary root `C = (I - η⁻² Xᵀ X)^{1/2}`. -/
def relC (η : ℝ) (X : Matrix m n ℝ) : Matrix n n ℝ :=
  (gram_herm X).cfc (fun t ↦ Real.sqrt (1 - t / η ^ 2))

/-- Relativistic Hemisphere potential `Ψ_η(X) = η² tr(I - (I - η⁻² Xᵀ X)^{1/2})`. -/
def relPsi (η : ℝ) (X : Matrix m n ℝ) : ℝ :=
  η ^ 2 * (1 - relC η X).trace

/-- Matrix pseudo-Huber / relativistic nuclear dual `Ψ_η*(M) = η² tr((I + η⁻² Mᵀ M)^{1/2} - I)`. -/
def relDual (η : ℝ) (M : Matrix m n ℝ) : ℝ :=
  η ^ 2 * (relQ η M - 1).trace

/-- Spectral-ball admissibility condition `λ_i(Xᵀ X) ≤ η²` (`‖X‖_op ≤ η`). -/
def inBall (η : ℝ) (X : Matrix m n ℝ) : Prop :=
  ∀ i : n, (gram_herm X).eigenvalues i ≤ η ^ 2

/-- Full preconditioned Relativistic Metric-Polar weight update
`ΔW⋆ = -P_L^{-1/2} M̃ (I + η⁻² M̃ᵀ M̃)^{-1/2} P_R^{-1/2}`. -/
def metricStep [DecidableEq m] {P_L : Matrix m m ℝ} {P_R : Matrix n n ℝ}
    (hL : P_L.PosDef) (hR : P_R.PosDef) (η : ℝ) (M : Matrix m n ℝ) : Matrix m n ℝ :=
  invSqrt hL * relStep η (whitenGrad hL hR M) * invSqrt hR

lemma q_pos (η : ℝ) (M : Matrix m n ℝ) (i : n) :
    0 < 1 + (gram_herm M).eigenvalues i / η ^ 2 := by
  have h1 : 0 ≤ (gram_herm M).eigenvalues i / η ^ 2 :=
    div_nonneg (gram_eigs M i) (sq_nonneg η)
  linarith

lemma half_sq (η : ℝ) (M : Matrix m n ℝ) :
    relHalf η M * relHalf η M = relQ η M := by
  rw [relHalf, relQ, cfc_mul]
  refine cfc_congr (gram_herm M) fun i ↦ ?_
  exact Real.mul_self_sqrt (Real.sqrt_nonneg _)

lemma invhalf_sq (η : ℝ) (M : Matrix m n ℝ) :
    relInvhalf η M * relInvhalf η M = relInv η M := by
  rw [relInvhalf, relInv, cfc_mul]
  refine cfc_congr (gram_herm M) fun i ↦ ?_
  rw [← mul_inv, Real.mul_self_sqrt (Real.sqrt_nonneg _)]

lemma half_inv (η : ℝ) (M : Matrix m n ℝ) :
    relHalf η M * relInvhalf η M = 1 := by
  rw [relHalf, relInvhalf, cfc_mul]
  calc
    (gram_herm M).cfc (fun t ↦ Real.sqrt (Real.sqrt (1 + t / η ^ 2)) *
        (Real.sqrt (Real.sqrt (1 + t / η ^ 2)))⁻¹)
      = (gram_herm M).cfc (fun _ ↦ 1) := by
          refine cfc_congr (gram_herm M) fun i ↦ ?_
          exact mul_inv_cancel₀
            (Real.sqrt_pos.mpr (Real.sqrt_pos.mpr (q_pos η M i))).ne'
    _ = 1 := cfc_one (gram_herm M)

lemma inv_half (η : ℝ) (M : Matrix m n ℝ) :
    relInvhalf η M * relHalf η M = 1 := by
  rw [relInvhalf, relHalf, cfc_mul]
  calc
    (gram_herm M).cfc (fun t ↦ (Real.sqrt (Real.sqrt (1 + t / η ^ 2)))⁻¹ *
        Real.sqrt (Real.sqrt (1 + t / η ^ 2)))
      = (gram_herm M).cfc (fun _ ↦ 1) := by
          refine cfc_congr (gram_herm M) fun i ↦ ?_
          exact inv_mul_cancel₀
            (Real.sqrt_pos.mpr (Real.sqrt_pos.mpr (q_pos η M i))).ne'
    _ = 1 := cfc_one (gram_herm M)

lemma inv_mulhalf (η : ℝ) (M : Matrix m n ℝ) :
    relInv η M * relHalf η M = relInvhalf η M := by
  rw [relInv, relHalf, relInvhalf, cfc_mul]
  refine cfc_congr (gram_herm M) fun i ↦ ?_
  set a : ℝ := Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2)
  have haPos : 0 < a := Real.sqrt_pos.mpr (q_pos η M i)
  have hSq : Real.sqrt a * Real.sqrt a = a := Real.mul_self_sqrt haPos.le
  have hNe : Real.sqrt a ≠ 0 := (Real.sqrt_pos.mpr haPos).ne'
  calc
    a⁻¹ * Real.sqrt a = (Real.sqrt a * Real.sqrt a)⁻¹ * Real.sqrt a := by rw [hSq]
    _ = (Real.sqrt a)⁻¹ * ((Real.sqrt a)⁻¹ * Real.sqrt a) := by rw [mul_inv, mul_assoc]
    _ = (Real.sqrt a)⁻¹ := by rw [inv_mul_cancel₀ hNe, mul_one]

lemma inv_mulq (η : ℝ) (M : Matrix m n ℝ) :
    relInv η M * relQ η M = 1 := by
  rw [relInv, relQ, cfc_mul]
  calc
    (gram_herm M).cfc (fun t ↦ (Real.sqrt (1 + t / η ^ 2))⁻¹ * Real.sqrt (1 + t / η ^ 2))
      = (gram_herm M).cfc (fun _ ↦ 1) :=
          cfc_congr (gram_herm M) fun i ↦
            inv_mul_cancel₀ (Real.sqrt_pos.mpr (q_pos η M i)).ne'
    _ = 1 := cfc_one (gram_herm M)

lemma step_gram (η : ℝ) (M : Matrix m n ℝ) :
    (relStep η M)ᵀ * relStep η M =
      (gram_herm M).cfc (fun t ↦ t / (1 + t / η ^ 2)) := by
  have hQIT : (relInv η M)ᵀ = relInv η M := cfc_trans (gram_herm M) _
  calc
    (relStep η M)ᵀ * relStep η M
      = relInv η M * (Mᵀ * M) * relInv η M := by
          simp only [relStep, Matrix.transpose_neg, Matrix.transpose_mul, hQIT,
            Matrix.neg_mul, Matrix.mul_neg, neg_neg, Matrix.mul_assoc]
    _ = (gram_herm M).cfc (fun t ↦ (Real.sqrt (1 + t / η ^ 2))⁻¹) *
          (gram_herm M).cfc id *
          (gram_herm M).cfc (fun t ↦ (Real.sqrt (1 + t / η ^ 2))⁻¹) := by
          rw [relInv, cfc_id]
    _ = (gram_herm M).cfc (fun t ↦ (Real.sqrt (1 + t / η ^ 2))⁻¹ * t *
          (Real.sqrt (1 + t / η ^ 2))⁻¹) := by
          rw [cfc_mul, cfc_mul]; rfl
    _ = (gram_herm M).cfc (fun t ↦ t / (1 + t / η ^ 2)) := by
          refine cfc_congr (gram_herm M) fun i ↦ ?_
          set a : ℝ := 1 + (gram_herm M).eigenvalues i / η ^ 2
          have haPos : 0 < a := q_pos η M i
          have hSq : Real.sqrt a * Real.sqrt a = a := Real.mul_self_sqrt haPos.le
          calc
            (Real.sqrt a)⁻¹ * (gram_herm M).eigenvalues i * (Real.sqrt a)⁻¹
              = (gram_herm M).eigenvalues i * ((Real.sqrt a)⁻¹ * (Real.sqrt a)⁻¹) := by ring
            _ = (gram_herm M).eigenvalues i * (Real.sqrt a * Real.sqrt a)⁻¹ := by rw [← mul_inv]
            _ = (gram_herm M).eigenvalues i / a := by rw [hSq, div_eq_mul_inv]

lemma q_sq {η : ℝ} (hη : 0 < η) (M : Matrix m n ℝ) :
    Mᵀ * M + η ^ 2 • (1 : Matrix n n ℝ) = η ^ 2 • (relQ η M * relQ η M) := by
  have hη2 : η ^ 2 ≠ 0 := pow_ne_zero 2 hη.ne'
  calc
    Mᵀ * M + η ^ 2 • (1 : Matrix n n ℝ)
      = (gram_herm M).cfc id + η ^ 2 • (gram_herm M).cfc (fun _ ↦ 1) := by
          rw [cfc_id, cfc_one]
    _ = (gram_herm M).cfc (fun t ↦ t + η ^ 2 * 1) := by rw [cfc_smul, cfc_add]; rfl
    _ = (gram_herm M).cfc (fun t ↦ η ^ 2 * (Real.sqrt (1 + t / η ^ 2) *
          Real.sqrt (1 + t / η ^ 2))) := by
          refine cfc_congr (gram_herm M) fun i ↦ ?_
          rw [Real.mul_self_sqrt (q_pos η M i).le]
          field_simp [hη2]
          ring
    _ = η ^ 2 • (relQ η M * relQ η M) := by rw [relQ, cfc_mul, cfc_smul]

lemma c_sq {η : ℝ} (hη : 0 < η) {X : Matrix m n ℝ} (hX : inBall η X) :
    Xᵀ * X + η ^ 2 • (relC η X * relC η X) = η ^ 2 • (1 : Matrix n n ℝ) := by
  have hη2 : η ^ 2 ≠ 0 := pow_ne_zero 2 hη.ne'
  calc
    Xᵀ * X + η ^ 2 • (relC η X * relC η X)
      = (gram_herm X).cfc id + η ^ 2 • ((gram_herm X).cfc (fun t ↦
          Real.sqrt (1 - t / η ^ 2) * Real.sqrt (1 - t / η ^ 2))) := by
          rw [cfc_id, relC, cfc_mul]
    _ = (gram_herm X).cfc (fun t ↦ t + η ^ 2 * (Real.sqrt (1 - t / η ^ 2) *
          Real.sqrt (1 - t / η ^ 2))) := by rw [cfc_smul, cfc_add]; rfl
    _ = (gram_herm X).cfc (fun _ ↦ η ^ 2 * 1) := by
          refine cfc_congr (gram_herm X) fun i ↦ ?_
          have hNonneg : 0 ≤ 1 - (gram_herm X).eigenvalues i / η ^ 2 := by
            have hle : (gram_herm X).eigenvalues i / η ^ 2 ≤ 1 :=
              (div_le_one (sq_pos_of_pos hη)).mpr (hX i)
            linarith
          rw [Real.mul_self_sqrt hNonneg]
          field_simp [hη2]
          ring
    _ = η ^ 2 • (1 : Matrix n n ℝ) := by rw [← cfc_smul, cfc_one]

/-- **Exact Sum-of-Squares Fenchel Identity** (no SVD, no von Neumann trace inequality):
on the closed spectral ball `‖X‖_op ≤ η`,
`⟨M, X⟩_F + Ψ_η(X) + Ψ_η*(M) = (1/2) ‖X Q^{1/2} + M Q^{-1/2}‖_F²`
`+ (η²/2) ‖C Q^{1/2} - Q^{-1/2}‖_F²`. -/
theorem sos_id {η : ℝ} (hη : 0 < η) (M X : Matrix m n ℝ) (hX : inBall η X) :
    frobInner M X + relPsi η X + relDual η M =
      (1 / 2) * frobSq (X * relHalf η M + M * relInvhalf η M) +
      (η ^ 2 / 2) * frobSq (relC η X * relHalf η M - relInvhalf η M) := by
  set QH := relHalf η M
  set QIH := relInvhalf η M
  set Q := relQ η M
  set QI := relInv η M
  set C := relC η X
  have hQHT : QHᵀ = QH := cfc_trans (gram_herm M) _
  have hQIHT : QIHᵀ = QIH := cfc_trans (gram_herm M) _
  have hCT : Cᵀ = C := cfc_trans (gram_herm X) _
  have hQH2 : QH * QH = Q := half_sq η M
  have hQIH2 : QIH * QIH = QI := invhalf_sq η M
  have hQHI : QH * QIH = 1 := half_inv η M
  have hQIH_QH : QIH * QH = 1 := inv_half η M
  have hE1 : frobSq (X * QH + M * QIH) =
      (Q * (Xᵀ * X)).trace + 2 * (Mᵀ * X).trace + (QI * (Mᵀ * M)).trace := by
    unfold frobSq frobInner
    have hExp : (X * QH + M * QIH)ᵀ * (X * QH + M * QIH) =
        QH * (Xᵀ * X) * QH + QH * (Xᵀ * M) * QIH + QIH * (Mᵀ * X) * QH +
          QIH * (Mᵀ * M) * QIH := by
      simp only [Matrix.transpose_add, Matrix.transpose_mul, hQHT, hQIHT,
        Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
      abel
    rw [hExp, Matrix.trace_add, Matrix.trace_add, Matrix.trace_add]
    have t1 : (QH * (Xᵀ * X) * QH).trace = (Q * (Xᵀ * X)).trace := by
      calc
        (QH * (Xᵀ * X) * QH).trace = (QH * QH * (Xᵀ * X)).trace := by
          rw [Matrix.trace_mul_cycle]
        _ = (Q * (Xᵀ * X)).trace := by rw [hQH2]
    have t2 : (QH * (Xᵀ * M) * QIH).trace = (Mᵀ * X).trace := by
      calc
        (QH * (Xᵀ * M) * QIH).trace = (QIH * QH * (Xᵀ * M)).trace := by
          rw [Matrix.trace_mul_cycle]
        _ = (Xᵀ * M).trace := by rw [hQIH_QH, Matrix.one_mul]
        _ = ((Xᵀ * M)ᵀ).trace := (Matrix.trace_transpose _).symm
        _ = (Mᵀ * X).trace := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    have t3 : (QIH * (Mᵀ * X) * QH).trace = (Mᵀ * X).trace := by
      calc
        (QIH * (Mᵀ * X) * QH).trace = (QH * QIH * (Mᵀ * X)).trace := by
          rw [Matrix.trace_mul_cycle]
        _ = (Mᵀ * X).trace := by rw [hQHI, Matrix.one_mul]
    have t4 : (QIH * (Mᵀ * M) * QIH).trace = (QI * (Mᵀ * M)).trace := by
      calc
        (QIH * (Mᵀ * M) * QIH).trace = (QIH * QIH * (Mᵀ * M)).trace := by
          rw [Matrix.trace_mul_cycle]
        _ = (QI * (Mᵀ * M)).trace := by rw [hQIH2]
    rw [t1, t2, t3, t4]
    ring
  have hE2 : frobSq (C * QH - QIH) = (Q * (C * C)).trace - 2 * C.trace + QI.trace := by
    unfold frobSq frobInner
    have hExp : (C * QH - QIH)ᵀ * (C * QH - QIH) =
        QH * (C * C) * QH - QH * C * QIH - QIH * C * QH + QIH * QIH := by
      simp only [Matrix.transpose_sub, Matrix.transpose_mul, hQHT, hQIHT, hCT,
        Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]
      abel
    rw [hExp, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_sub]
    have t1 : (QH * (C * C) * QH).trace = (Q * (C * C)).trace := by
      calc
        (QH * (C * C) * QH).trace = (QH * QH * (C * C)).trace := by
          rw [Matrix.trace_mul_cycle]
        _ = (Q * (C * C)).trace := by rw [hQH2]
    have t2 : (QH * C * QIH).trace = C.trace := by
      calc
        (QH * C * QIH).trace = (QIH * QH * C).trace := by rw [Matrix.trace_mul_cycle]
        _ = C.trace := by rw [hQIH_QH, Matrix.one_mul]
    have t3 : (QIH * C * QH).trace = C.trace := by
      calc
        (QIH * C * QH).trace = (QH * QIH * C).trace := by rw [Matrix.trace_mul_cycle]
        _ = C.trace := by rw [hQHI, Matrix.one_mul]
    rw [t1, t2, t3, hQIH2]
    ring
  have hFirst : (Q * (Xᵀ * X)).trace + η ^ 2 * (Q * (C * C)).trace = η ^ 2 * Q.trace := by
    calc
      (Q * (Xᵀ * X)).trace + η ^ 2 * (Q * (C * C)).trace
        = (Q * (Xᵀ * X + η ^ 2 • (C * C))).trace := by
            rw [Matrix.mul_add, Matrix.mul_smul, Matrix.trace_add, Matrix.trace_smul, smul_eq_mul]
      _ = (Q * (η ^ 2 • (1 : Matrix n n ℝ))).trace := by rw [c_sq hη hX]
      _ = η ^ 2 * Q.trace := by rw [Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul, smul_eq_mul]
  have hLast : (QI * (Mᵀ * M)).trace + η ^ 2 * QI.trace = η ^ 2 * Q.trace := by
    calc
      (QI * (Mᵀ * M)).trace + η ^ 2 * QI.trace
        = (QI * (Mᵀ * M + η ^ 2 • (1 : Matrix n n ℝ))).trace := by
            rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one, Matrix.trace_add,
              Matrix.trace_smul, smul_eq_mul]
      _ = (QI * (η ^ 2 • (Q * Q))).trace := by rw [q_sq hη M]
      _ = η ^ 2 * (QI * Q * Q).trace := by
            rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Matrix.mul_assoc]
      _ = η ^ 2 * Q.trace := by rw [inv_mulq η M, Matrix.one_mul]
  have hLHS : frobInner M X + relPsi η X + relDual η M =
      (Mᵀ * X).trace + η ^ 2 * (Q.trace - C.trace) := by
    unfold frobInner relPsi relDual
    rw [Matrix.trace_sub, Matrix.trace_sub]
    ring
  rw [hLHS, hE1, hE2]
  linarith

/-- Global Fenchel–Young lower bound on the spectral ball `{‖X‖_op ≤ η}`. -/
theorem fenchel_bound {η : ℝ} (hη : 0 < η) (M X : Matrix m n ℝ) (hX : inBall η X) :
    -relDual η M ≤ frobInner M X + relPsi η X := by
  have hId := sos_id hη M X hX
  have h1 := frob_nonneg (X * relHalf η M + M * relInvhalf η M)
  have h2 := frob_nonneg (relC η X * relHalf η M - relInvhalf η M)
  have h3 : 0 ≤ η ^ 2 / 2 := div_nonneg (sq_nonneg η) (by norm_num)
  nlinarith

/-- Strict containment of `X⋆ = -M (I + η⁻² Mᵀ M)^{-1/2}` inside the open spectral trust ball
`η² I - X⋆ᵀ X⋆ ≻ 0` (`‖X⋆‖_op < η`). -/
theorem ball_strict {η : ℝ} (hη : 0 < η) (M : Matrix m n ℝ) :
    (η ^ 2 • (1 : Matrix n n ℝ) - (relStep η M)ᵀ * relStep η M).PosDef := by
  have hDiff : η ^ 2 • (1 : Matrix n n ℝ) - (relStep η M)ᵀ * relStep η M =
      (gram_herm M).cfc (fun t ↦ η ^ 2 / (1 + t / η ^ 2)) := by
    rw [step_gram η M, ← cfc_one (gram_herm M), cfc_smul, cfc_sub]
    refine cfc_congr (gram_herm M) fun i ↦ ?_
    set t := (gram_herm M).eigenvalues i
    set a : ℝ := 1 + t / η ^ 2
    have haPos : 0 < a := q_pos η M i
    have hη2 : η ^ 2 ≠ 0 := pow_ne_zero 2 hη.ne'
    have hNum : η ^ 2 + t = η ^ 2 * a := by
      simp only [a]; field_simp [hη2]
    rw [sub_eq_iff_eq_add, ← add_div, hNum]
    field_simp [haPos.ne']
  rw [hDiff]
  exact cfc_posdef (gram_herm M) fun i ↦ div_pos (sq_pos_of_pos hη) (q_pos η M i)

/-- The optimal step `X⋆ = relStep η M` lies in the spectral ball `inBall η`. -/
theorem step_ball {η : ℝ} (hη : 0 < η) (M : Matrix m n ℝ) :
    inBall η (relStep η M) := by
  intro i
  have hPosDef := ball_strict hη M
  set v : n → ℝ := fun j ↦ (gram_herm (relStep η M)).eigenvectorUnitary j i
  have hvNorm : v ⬝ᵥ v = 1 := by
    have h := congr_fun (congr_fun (unit_right (gram_herm (relStep η M))) i) i
    simpa [v, Matrix.mul_apply, Matrix.transpose_apply, dotProduct, Matrix.one_apply] using h
  have hvNe : v ≠ 0 := by
    intro h0; simp [h0] at hvNorm
  have hvEig : ((relStep η M)ᵀ * relStep η M) *ᵥ v =
      (gram_herm (relStep η M)).eigenvalues i • v := by
    simpa [v, Matrix.IsHermitian.eigenvectorUnitary_col_eq] using
      (gram_herm (relStep η M)).mulVec_eigenvectorBasis i
  have hQuad : 0 < star v ⬝ᵥ ((η ^ 2 • (1 : Matrix n n ℝ) -
      (relStep η M)ᵀ * relStep η M) *ᵥ v) :=
    (Matrix.posDef_iff_dotProduct_mulVec.mp hPosDef).2 hvNe
  have hEval : star v ⬝ᵥ ((η ^ 2 • (1 : Matrix n n ℝ) -
      (relStep η M)ᵀ * relStep η M) *ᵥ v) =
      η ^ 2 - (gram_herm (relStep η M)).eigenvalues i := by
    simp only [star_trivial, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
      hvEig, dotProduct_sub, dotProduct_smul, smul_eq_mul, hvNorm, mul_one]
  linarith

/-- Strict curvature-operator trust-ball containment for the preconditioned Metric-Polar step
`ΔW⋆ = metricStep hL hR η M`: `‖P_L^{1/2} ΔW⋆ P_R^{1/2}‖_op < η`. -/
theorem metric_ball [DecidableEq m] {P_L : Matrix m m ℝ} {P_R : Matrix n n ℝ}
    (hL : P_L.PosDef) (hR : P_R.PosDef) {η : ℝ} (hη : 0 < η) (M : Matrix m n ℝ) :
    (η ^ 2 • (1 : Matrix n n ℝ) -
      (whitenStep hL hR (metricStep hL hR η M))ᵀ *
        whitenStep hL hR (metricStep hL hR η M)).PosDef := by
  have hEq : whitenStep hL hR (metricStep hL hR η M) = relStep η (whitenGrad hL hR M) := by
    unfold whitenStep metricStep
    calc
      matSqrt hL * (invSqrt hL * relStep η (whitenGrad hL hR M) * invSqrt hR) * matSqrt hR
        = (matSqrt hL * invSqrt hL) * relStep η (whitenGrad hL hR M) *
            (invSqrt hR * matSqrt hR) := by simp only [Matrix.mul_assoc]
      _ = relStep η (whitenGrad hL hR M) := by
            rw [sqrt_inv hL, inv_sqrt hR, Matrix.one_mul, Matrix.mul_one]
  rw [hEq]
  exact ball_strict hη (whitenGrad hL hR M)

/-- Exact attainment of the Fenchel lower bound at `X⋆ = relStep η M`. -/
theorem step_attains {η : ℝ} (hη : 0 < η) (M : Matrix m n ℝ) :
    frobInner M (relStep η M) + relPsi η (relStep η M) = -relDual η M := by
  have hE1 : relStep η M * relHalf η M + M * relInvhalf η M = 0 := by
    calc
      relStep η M * relHalf η M + M * relInvhalf η M
        = -(M * (relInv η M * relHalf η M)) + M * relInvhalf η M := by
            simp only [relStep, Matrix.neg_mul, Matrix.mul_assoc]
      _ = -(M * relInvhalf η M) + M * relInvhalf η M := by rw [inv_mulhalf η M]
      _ = 0 := neg_add_cancel _
  have hXBall := step_ball hη M
  have hCSq : relC η (relStep η M) * relC η (relStep η M) = relInv η M * relInv η M := by
    have hη2 : η ^ 2 ≠ 0 := pow_ne_zero 2 hη.ne'
    have h1 := c_sq hη hXBall
    have h2 : (relStep η M)ᵀ * relStep η M + η ^ 2 • (relInv η M * relInv η M) =
        η ^ 2 • (1 : Matrix n n ℝ) := by
      rw [step_gram η M, relInv, cfc_mul, cfc_smul, cfc_add]
      calc
        (gram_herm M).cfc (fun t ↦ t / (1 + t / η ^ 2) +
            η ^ 2 * ((Real.sqrt (1 + t / η ^ 2))⁻¹ * (Real.sqrt (1 + t / η ^ 2))⁻¹))
          = (gram_herm M).cfc (fun _ ↦ η ^ 2 * 1) := by
              refine cfc_congr (gram_herm M) fun i ↦ ?_
              set t := (gram_herm M).eigenvalues i
              set a : ℝ := 1 + t / η ^ 2
              have haPos : 0 < a := q_pos η M i
              have hSq : Real.sqrt a * Real.sqrt a = a := Real.mul_self_sqrt haPos.le
              have hInvSq : (Real.sqrt a)⁻¹ * (Real.sqrt a)⁻¹ = a⁻¹ := by
                rw [← mul_inv, hSq]
              rw [hInvSq]
              have hNum : t + η ^ 2 = η ^ 2 * a := by
                simp only [a]; field_simp [hη2]; ring
              calc
                t / a + η ^ 2 * a⁻¹ = (t + η ^ 2) / a := by
                  rw [div_eq_mul_inv, ← add_mul, div_eq_mul_inv]
                _ = (η ^ 2 * a) / a := by rw [hNum]
                _ = η ^ 2 * 1 := by field_simp [haPos.ne']
        _ = η ^ 2 • (1 : Matrix n n ℝ) := by rw [← cfc_smul, cfc_one]
    have hSmulEq : η ^ 2 • (relC η (relStep η M) * relC η (relStep η M)) =
        η ^ 2 • (relInv η M * relInv η M) := add_left_cancel (h1.trans h2.symm)
    exact smul_right_injective (Matrix n n ℝ) hη2 hSmulEq
  have hCEq : relC η (relStep η M) = relInv η M := by
    set C := relC η (relStep η M)
    set R := relInv η M
    have hCH : C.IsHermitian := cfc_herm (gram_herm (relStep η M)) _
    have hRH : R.IsHermitian := cfc_herm (gram_herm M) _
    have hCPsd : C.PosSemidef := cfc_psd (gram_herm (relStep η M)) fun _ ↦ Real.sqrt_nonneg _
    have hRPos : R.PosDef := cfc_posdef (gram_herm M) fun i ↦
      inv_pos.mpr (Real.sqrt_pos.mpr (q_pos η M i))
    have hVec : ∀ i : n, R *ᵥ (fun k ↦ (hCH.eigenvectorUnitary : Matrix n n ℝ) k i) =
        C *ᵥ (fun k ↦ (hCH.eigenvectorUnitary : Matrix n n ℝ) k i) := by
      intro i
      set v : n → ℝ := fun k ↦ (hCH.eigenvectorUnitary : Matrix n n ℝ) k i
      set μ : ℝ := hCH.eigenvalues i
      have hμ : 0 ≤ μ := hCPsd.eigenvalues_nonneg i
      have hCv : C *ᵥ v = μ • v := by
        simpa [v, μ, Matrix.IsHermitian.eigenvectorUnitary_col_eq] using
          hCH.mulVec_eigenvectorBasis i
      have hR2v : (R * R) *ᵥ v = (μ ^ 2) • v := by
        rw [← hCSq, ← Matrix.mulVec_mulVec, hCv, Matrix.mulVec_smul, hCv, smul_smul, sq]
      set UR : Matrix n n ℝ := ↑hRH.eigenvectorUnitary
      set y : n → ℝ := URᵀ *ᵥ v
      have hRSpec : R = UR * diagonal hRH.eigenvalues * URᵀ := by
        have := hRH.spectral_theorem
        simpa [UR, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose,
          Matrix.conjTranspose_eq_transpose_of_trivial] using this
      have hR2Spec : R * R = UR * diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2) * URᵀ := by
        conv_lhs => rw [hRSpec]
        calc
          UR * diagonal hRH.eigenvalues * URᵀ * (UR * diagonal hRH.eigenvalues * URᵀ)
            = UR * diagonal hRH.eigenvalues * ((URᵀ * UR) * diagonal hRH.eigenvalues) * URᵀ := by
                simp only [Matrix.mul_assoc]
          _ = UR * (diagonal hRH.eigenvalues * diagonal hRH.eigenvalues) * URᵀ := by
                rw [unit_right hRH, Matrix.one_mul, ← Matrix.mul_assoc]
          _ = UR * diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2) * URᵀ := by
                rw [Matrix.diagonal_mul_diagonal]
                congr 2; ext j; simp [sq]
      have hRy : ∀ j : n, ((hRH.eigenvalues j) ^ 2 - μ ^ 2) * y j = 0 := by
        have hDiag : (R * R - (μ ^ 2) • (1 : Matrix n n ℝ)) *ᵥ v = 0 := by
          rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, hR2v, sub_self]
        have hUR : URᵀ *ᵥ ((R * R - (μ ^ 2) • (1 : Matrix n n ℝ)) *ᵥ v) = 0 := by
          simp [hDiag]
        have hStep : URᵀ *ᵥ ((R * R - (μ ^ 2) • (1 : Matrix n n ℝ)) *ᵥ v) =
            fun j ↦ ((hRH.eigenvalues j) ^ 2 - μ ^ 2) * y j := by
          rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub,
            Matrix.mulVec_smul, hR2Spec]
          have h1 : URᵀ *ᵥ ((UR * diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2) * URᵀ) *ᵥ v) =
              diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2) *ᵥ y := by
            calc
              URᵀ *ᵥ ((UR * diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2) * URᵀ) *ᵥ v)
                = ((URᵀ * UR) * diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2)) *ᵥ y := by
                    simp only [y, Matrix.mulVec_mulVec, Matrix.mul_assoc]
              _ = diagonal (fun j ↦ (hRH.eigenvalues j) ^ 2) *ᵥ y := by
                    rw [unit_right hRH, Matrix.one_mul]
          rw [h1]
          ext j
          change ((diagonal fun j ↦ (hRH.eigenvalues j) ^ 2) *ᵥ y - (μ ^ 2) • y) j =
            ((hRH.eigenvalues j) ^ 2 - μ ^ 2) * y j
          simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec_diagonal, sub_mul]
        intro j
        exact congr_fun (hStep.symm.trans hUR) j
      have hLin : ∀ j : n, hRH.eigenvalues j * y j = μ * y j := by
        intro j
        rcases mul_eq_zero.mp (hRy j) with hSqEq | hy0
        · have hRPosJ : 0 < hRH.eigenvalues j := hRPos.eigenvalues_pos j
          have hEq : hRH.eigenvalues j = μ := by nlinarith
          rw [hEq]
        · simp [hy0]
      calc
        R *ᵥ v = (UR * diagonal hRH.eigenvalues * URᵀ) *ᵥ v := by conv_lhs => rw [hRSpec]
        _ = UR *ᵥ (diagonal hRH.eigenvalues *ᵥ y) := by
              simp only [y, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = UR *ᵥ (μ • y) := by
          congr 1; ext j; simp [Matrix.mulVec_diagonal, hLin j]
        _ = μ • (UR *ᵥ (URᵀ *ᵥ v)) := by rw [Matrix.mulVec_smul]
        _ = μ • ((UR * URᵀ) *ᵥ v) := by rw [Matrix.mulVec_mulVec]
        _ = μ • v := by rw [unit_left hRH, Matrix.one_mulVec]
        _ = C *ᵥ v := hCv.symm
    have hMulEq : R * (hCH.eigenvectorUnitary : Matrix n n ℝ) =
        C * (hCH.eigenvectorUnitary : Matrix n n ℝ) := by
      ext r i
      have h := congr_fun (hVec i) r
      simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct] using h
    have hRC : R = C := by
      calc
        R = R * 1 := (Matrix.mul_one R).symm
        _ = R * ((hCH.eigenvectorUnitary : Matrix n n ℝ) *
              (hCH.eigenvectorUnitary : Matrix n n ℝ)ᵀ) := by rw [unit_left hCH]
        _ = (R * (hCH.eigenvectorUnitary : Matrix n n ℝ)) *
              (hCH.eigenvectorUnitary : Matrix n n ℝ)ᵀ := by rw [Matrix.mul_assoc]
        _ = (C * (hCH.eigenvectorUnitary : Matrix n n ℝ)) *
              (hCH.eigenvectorUnitary : Matrix n n ℝ)ᵀ := by rw [hMulEq]
        _ = C * ((hCH.eigenvectorUnitary : Matrix n n ℝ) *
              (hCH.eigenvectorUnitary : Matrix n n ℝ)ᵀ) := by rw [Matrix.mul_assoc]
        _ = C := by rw [unit_left hCH, Matrix.mul_one]
    exact hRC.symm
  have hE2 : relC η (relStep η M) * relHalf η M - relInvhalf η M = 0 := by
    rw [hCEq, inv_mulhalf η M, sub_self]
  have hId := sos_id hη M (relStep η M) hXBall
  rw [hE1, hE2] at hId
  simp only [frobSq, frobInner, Matrix.transpose_zero, Matrix.zero_mul, Matrix.trace_zero,
    mul_zero, add_zero] at hId
  unfold frobInner
  linarith

/-- **Unique global minimizer** and **1-strong convexity** of `X ↦ ⟨M, X⟩_F + Ψ_η(X)` on the
spectral ball `{‖X‖_op ≤ η}`:
`(⟨M, X⟩_F + Ψ_η(X)) - (⟨M, X⋆⟩_F + Ψ_η(X⋆)) ≥ (1/2) ‖X - X⋆‖_F²`, with equality iff `X = X⋆`. -/
theorem strong_convex {η : ℝ} (hη : 0 < η) (M X : Matrix m n ℝ) (hX : inBall η X) :
    (1 / 2) * frobSq (X - relStep η M) ≤
      (frobInner M X + relPsi η X) - (frobInner M (relStep η M) + relPsi η (relStep η M)) := by
  have hId := sos_id hη M X hX
  have hAtt := step_attains hη M
  have hE1Eq : X * relHalf η M + M * relInvhalf η M = (X - relStep η M) * relHalf η M := by
    have hMul : relStep η M * relHalf η M = -(M * relInvhalf η M) := by
      simp only [relStep, Matrix.neg_mul, Matrix.mul_assoc, inv_mulhalf η M]
    rw [Matrix.sub_mul, hMul, sub_neg_eq_add]
  have hQGe : frobSq (X - relStep η M) ≤ frobSq ((X - relStep η M) * relHalf η M) := by
    set D := X - relStep η M
    set Q := relQ η M
    have hDiff : frobSq (D * relHalf η M) - frobSq D = (D * (Q - 1) * Dᵀ).trace := by
      have hQHT : (relHalf η M)ᵀ = relHalf η M := cfc_trans (gram_herm M) _
      have h1 : frobSq (D * relHalf η M) - frobSq D = ((Q - 1) * (Dᵀ * D)).trace := by
        rw [frobSq, frobSq, frobInner, frobInner]
        have hA : ((D * relHalf η M)ᵀ * (D * relHalf η M)).trace = (Q * (Dᵀ * D)).trace := by
          calc
            ((D * relHalf η M)ᵀ * (D * relHalf η M)).trace
              = (relHalf η M * (Dᵀ * D) * relHalf η M).trace := by
                  simp only [Matrix.transpose_mul, hQHT, Matrix.mul_assoc]
            _ = ((relHalf η M * relHalf η M) * (Dᵀ * D)).trace := Matrix.trace_mul_cycle _ _ _
            _ = (Q * (Dᵀ * D)).trace := by rw [half_sq η M]
        rw [hA, Matrix.sub_mul, Matrix.one_mul, Matrix.trace_sub]
      rw [h1]
      calc
        ((Q - 1) * (Dᵀ * D)).trace = (((Q - 1) * Dᵀ) * D).trace := by rw [← Matrix.mul_assoc]
        _ = (D * ((Q - 1) * Dᵀ)).trace := Matrix.trace_mul_comm ((Q - 1) * Dᵀ) D
        _ = (D * (Q - 1) * Dᵀ).trace := by rw [← Matrix.mul_assoc]
    have hQSubPsd : (Q - 1).PosSemidef := by
      have hEq : Q - 1 = (gram_herm M).cfc (fun t ↦ Real.sqrt (1 + t / η ^ 2) - 1) := by
        rw [show Q = relQ η M by rfl, relQ, ← cfc_one (gram_herm M), cfc_sub]
      rw [hEq]
      refine cfc_psd (gram_herm M) fun i ↦ ?_
      have hGe1 : 1 ≤ 1 + (gram_herm M).eigenvalues i / η ^ 2 := by
        linarith [div_nonneg (gram_eigs M i) (sq_nonneg η)]
      have hSqrt : 1 ≤ Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2) := by
        simpa using Real.sqrt_le_sqrt hGe1
      linarith
    have hTrNonneg : 0 ≤ (D * (Q - 1) * Dᵀ).trace := by
      have hPsd : (D * (Q - 1) * Dᵀ).PosSemidef := by
        simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
          hQSubPsd.mul_mul_conjTranspose_same D
      exact hPsd.trace_nonneg
    linarith
  have h2 := frob_nonneg (relC η X * relHalf η M - relInvhalf η M)
  have h3 : 0 ≤ η ^ 2 / 2 := div_nonneg (sq_nonneg η) (by norm_num)
  rw [hE1Eq] at hId
  nlinarith

/-- Strict uniqueness of the Relativistic Metric-Polar minimizer on the spectral ball. -/
theorem unique_min {η : ℝ} (hη : 0 < η) (M X : Matrix m n ℝ) (hX : inBall η X)
    (hOpt : frobInner M X + relPsi η X = -relDual η M) :
    X = relStep η M := by
  have hSC := strong_convex hη M X hX
  rw [hOpt, step_attains hη M, sub_self] at hSC
  have h0 : frobSq (X - relStep η M) = 0 := le_antisymm (by linarith) (frob_nonneg _)
  exact sub_eq_zero.mp ((frob_zero _).mp h0)

/-! ### 3. Majorization of the CGTP Quadratic, Unconditional Descent, and 8/9 Spectral Efficiency -/

/-- Exact quadratic majorization: `Ψ_η(X) ≥ (1/2) ‖X‖_F²` everywhere on the spectral ball. -/
theorem psi_major {η : ℝ} (hη : 0 < η) (X : Matrix m n ℝ) (hX : inBall η X) :
    (1 / 2) * frobSq X ≤ relPsi η X := by
  have hη2Pos : 0 < η ^ 2 := sq_pos_of_pos hη
  have hTrX : frobSq X = ∑ i : n, (gram_herm X).eigenvalues i := by
    unfold frobSq frobInner
    simpa using (gram_herm X).trace_eq_sum_eigenvalues
  have hTrPsi : relPsi η X =
      ∑ i : n, η ^ 2 * (1 - Real.sqrt (1 - (gram_herm X).eigenvalues i / η ^ 2)) := by
    unfold relPsi relC
    rw [← cfc_one (gram_herm X), cfc_sub, cfc_trace, Finset.mul_sum]
  rw [hTrX, hTrPsi, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ ↦ ?_
  set t := (gram_herm X).eigenvalues i
  have ht0 : 0 ≤ t := gram_eigs X i
  have ht1 : t ≤ η ^ 2 := hX i
  set u := t / η ^ 2
  have hu0 : 0 ≤ u := div_nonneg ht0 hη2Pos.le
  have hu1 : u ≤ 1 := (div_le_one hη2Pos).mpr ht1
  have hSqrtLe : Real.sqrt (1 - u) ≤ 1 - u / 2 := by
    refine Real.sqrt_le_iff.mpr ⟨by linarith, ?_⟩
    nlinarith
  have hScalar : (1 / 2) * u ≤ 1 - Real.sqrt (1 - u) := by linarith
  have hMul := mul_le_mul_of_nonneg_left hScalar hη2Pos.le
  have htEq : η ^ 2 * u = t := mul_div_cancel₀ t hη2Pos.ne'
  nlinarith

/-- Exact spectral trace formula for the CGTP quadratic model at `X⋆ = relStep η M`. -/
theorem cgtp_drop (η : ℝ) (M : Matrix m n ℝ) :
    cgtpQuad M (relStep η M) =
      -∑ i : n,
        let t := (gram_herm M).eigenvalues i
        (t / (1 + t / η ^ 2)) * (Real.sqrt (1 + t / η ^ 2) - 1 / 2) := by
  unfold cgtpQuad frobSq frobInner
  have hLin : (Mᵀ * relStep η M).trace =
      -∑ i : n, (gram_herm M).eigenvalues i /
        Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2) := by
    have hProd : (Mᵀ * M) * relInv η M =
        (gram_herm M).cfc (fun t ↦ t * (Real.sqrt (1 + t / η ^ 2))⁻¹) := by
      conv_lhs => rw [← cfc_id (gram_herm M)]
      rw [relInv, cfc_mul]
      rfl
    calc
      (Mᵀ * relStep η M).trace
        = -((Mᵀ * M) * relInv η M).trace := by
            simp only [relStep, Matrix.mul_neg, Matrix.trace_neg, Matrix.mul_assoc]
      _ = -((gram_herm M).cfc (fun t ↦ t * (Real.sqrt (1 + t / η ^ 2))⁻¹)).trace := by
            rw [hProd]
      _ = -∑ i : n, (gram_herm M).eigenvalues i /
            Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2) := by
            rw [cfc_trace]; simp only [div_eq_mul_inv]
  have hQuad : ((relStep η M)ᵀ * relStep η M).trace =
      ∑ i : n, (gram_herm M).eigenvalues i / (1 + (gram_herm M).eigenvalues i / η ^ 2) := by
    rw [step_gram η M, cfc_trace]
  rw [hLin, hQuad, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib,
    ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  set t := (gram_herm M).eigenvalues i
  set a : ℝ := 1 + t / η ^ 2
  have haPos : 0 < a := q_pos η M i
  have hSq : Real.sqrt a * Real.sqrt a = a := Real.mul_self_sqrt haPos.le
  have hNe : Real.sqrt a ≠ 0 := (Real.sqrt_pos.mpr haPos).ne'
  calc
    -(t / Real.sqrt a) + 1 / 2 * (t / a)
      = -(t * Real.sqrt a / (Real.sqrt a * Real.sqrt a)) + (1 / 2) * (t / a) := by
          rw [mul_div_mul_right _ _ hNe]
    _ = -(t * Real.sqrt a / a) + (1 / 2) * (t / a) := by rw [hSq]
    _ = -(t / a * (Real.sqrt a - 1 / 2)) := by ring

/-- Dual majorization bound on CGTP quadratic decrease: `q(X⋆) ≤ -Ψ_η*(M)`. -/
theorem cgtp_dual {η : ℝ} (hη : 0 < η) (M : Matrix m n ℝ) :
    cgtpQuad M (relStep η M) ≤ -relDual η M := by
  have hMaj := psi_major hη (relStep η M) (step_ball hη M)
  have hAtt := step_attains hη M
  unfold cgtpQuad
  linarith

/-- Unconditional strict decrease of the CGTP quadratic model for every `η` and `M ≠ 0`. -/
theorem cgtp_neg (η : ℝ) {M : Matrix m n ℝ} (hM : M ≠ 0) :
    cgtpQuad M (relStep η M) < 0 := by
  rw [cgtp_drop η M]
  have hPosSum : 0 < ∑ i : n,
      ((gram_herm M).eigenvalues i / (1 + (gram_herm M).eigenvalues i / η ^ 2)) *
        (Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2) - 1 / 2) := by
    have hNonneg : ∀ i : n, 0 ≤
        ((gram_herm M).eigenvalues i / (1 + (gram_herm M).eigenvalues i / η ^ 2)) *
          (Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2) - 1 / 2) := by
      intro i
      have hGe1 : 1 ≤ Real.sqrt (1 + (gram_herm M).eigenvalues i / η ^ 2) := by
        simpa using Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 1 + (gram_herm M).eigenvalues i / η ^ 2 by
          linarith [div_nonneg (gram_eigs M i) (sq_nonneg η)])
      exact mul_nonneg (div_nonneg (gram_eigs M i) (q_pos η M i).le) (by linarith)
    have hTrPos : 0 < ∑ i : n, (gram_herm M).eigenvalues i := by
      have hF : 0 < frobSq M :=
        lt_of_le_of_ne (frob_nonneg M) (fun h ↦ hM ((frob_zero M).mp h.symm))
      have hTr : frobSq M = ∑ i : n, (gram_herm M).eigenvalues i := by
        unfold frobSq frobInner
        simpa using (gram_herm M).trace_eq_sum_eigenvalues
      linarith
    obtain ⟨j, _, hj⟩ : ∃ j ∈ (Finset.univ : Finset n), 0 < (gram_herm M).eigenvalues j := by
      by_contra hAll
      push Not at hAll
      have hLe : ∑ i : n, (gram_herm M).eigenvalues i ≤ 0 :=
        Finset.sum_nonpos fun i _ ↦ hAll i (Finset.mem_univ i)
      linarith
    refine Finset.sum_pos' (fun i _ ↦ hNonneg i) ⟨j, Finset.mem_univ j, ?_⟩
    have hGe1 : 1 ≤ Real.sqrt (1 + (gram_herm M).eigenvalues j / η ^ 2) := by
      simpa using Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 1 + (gram_herm M).eigenvalues j / η ^ 2 by
        linarith [div_nonneg (gram_eigs M j) (sq_nonneg η)])
    exact mul_pos (div_pos hj (q_pos η M j)) (by linarith)
  linarith

/-- Scalar quadratic decrease of exact SVD spectral clipping on singular value `σ ≥ 0`. -/
def clipDrop (η σ : ℝ) : ℝ :=
  σ * min σ η - (1 / 2) * (min σ η) ^ 2

/-- Scalar quadratic decrease of Relativistic Metric-Polar on singular value `σ ≥ 0`. -/
def relDrop (η σ : ℝ) : ℝ :=
  (σ ^ 2 / (1 + σ ^ 2 / η ^ 2)) * (Real.sqrt (1 + σ ^ 2 / η ^ 2) - 1 / 2)

/-- Scalar quadratic decrease of pure Polar LMO (`-η sign(σ)`) on singular value `σ ≥ 0`. -/
def polarDrop (η σ : ℝ) : ℝ :=
  η * σ - (1 / 2) * η ^ 2

/-- **Pure Polar overshoot tax**: on every singular value `σ < η`, pure Polar loses strictly
`(1/2) (η - σ)²` relative to exact spectral clipping (and becomes negative for `σ < η/2`). -/
theorem polar_tax {η σ : ℝ} (hσ : σ ≤ η) :
    clipDrop η σ - polarDrop η σ = (1 / 2) * (η - σ) ^ 2 := by
  unfold clipDrop polarDrop
  rw [min_eq_left hσ]
  ring

/-- **Pointwise `8/9` spectral efficiency theorem**: for EVERY `η > 0` and EVERY singular value
`σ ≥ 0`, the SVD-free Relativistic Metric-Polar step achieves at least `8/9` of the exact SVD
spectral-clipped quadratic decrease (exact minimum ratio `≈ 0.8949` at `σ/η ≈ 1.249`, approaching
`1` in both the Newton limit `σ/η → 0` and the Muon limit `σ/η → ∞`). -/
theorem clip_ratio {η σ : ℝ} (hη : 0 < η) (hσ : 0 ≤ σ) :
    (8 / 9 : ℝ) * clipDrop η σ ≤ relDrop η σ := by
  set u := σ / η
  have hu : 0 ≤ u := div_nonneg hσ hη.le
  have hσEq : σ = η * u := (mul_div_cancel₀ σ hη.ne').symm
  have hη2 : 0 < η ^ 2 := sq_pos_of_pos hη
  set s := Real.sqrt (1 + u ^ 2)
  have hsPos : 1 ≤ s := by
    have : (1 : ℝ) ≤ 1 + u ^ 2 := by nlinarith
    simpa [s] using Real.sqrt_le_sqrt this
  have hsSq : s ^ 2 = 1 + u ^ 2 := Real.sq_sqrt (by nlinarith)
  have hRelEq : relDrop η σ = η ^ 2 * ((u ^ 2 / s ^ 2) * (s - 1 / 2)) := by
    unfold relDrop
    have hFrac : σ ^ 2 / η ^ 2 = u ^ 2 := by rw [hσEq]; field_simp [hη.ne']
    rw [hFrac]
    have hs1 : Real.sqrt (1 + u ^ 2) = s := rfl
    rw [hs1, ← hsSq, hσEq]
    have hsNe : s ≠ 0 := by linarith
    field_simp [hsNe]
  rw [hRelEq]
  by_cases hle : σ ≤ η
  · have hu1 : u ≤ 1 := (div_le_one hη).mpr hle
    have hClipEq : clipDrop η σ = η ^ 2 * ((1 / 2) * u ^ 2) := by
      unfold clipDrop
      rw [min_eq_left hle, hσEq]
      ring
    rw [hClipEq]
    have hKey : (4 / 9 : ℝ) * u ^ 2 ≤ (u ^ 2 / s ^ 2) * (s - 1 / 2) := by
      have hsLe : s ≤ Real.sqrt 2 := by
        refine Real.sqrt_le_sqrt ?_
        nlinarith
      have hSq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      have hQuad : 8 * s ^ 2 - 18 * s + 9 ≤ 0 := by
        have h18 : 25 ^ 2 ≤ (18 * Real.sqrt 2) ^ 2 := by nlinarith [hSq2]
        have h25 : 25 ≤ 18 * Real.sqrt 2 := by nlinarith [Real.sqrt_nonneg 2]
        have hFac : 8 * s ^ 2 - 18 * s + 9 = (s - 1) * (8 * s - 10) - 1 := by ring
        have hEnd : (s - 1) * (8 * s - 10) ≤ (Real.sqrt 2 - 1) * (8 * Real.sqrt 2 - 10) := by
          have hNonneg : 0 ≤ Real.sqrt 2 - s := by linarith
          nlinarith [hsPos, hsLe, hSq2, h25]
        nlinarith [hFac, hEnd, hSq2, h25]
      have hs2Pos : 0 < s ^ 2 := by nlinarith
      have hFracLe : (4 / 9 : ℝ) ≤ (s - 1 / 2) / s ^ 2 := by
        rw [le_div_iff₀ hs2Pos]
        linarith
      have hMul := mul_le_mul_of_nonneg_left hFracLe (sq_nonneg u)
      calc
        (4 / 9 : ℝ) * u ^ 2 = u ^ 2 * (4 / 9 : ℝ) := by ring
        _ ≤ u ^ 2 * ((s - 1 / 2) / s ^ 2) := hMul
        _ = (u ^ 2 / s ^ 2) * (s - 1 / 2) := by ring
    nlinarith
  · push Not at hle
    have hu1 : 1 < u := (one_lt_div hη).mpr hle
    have hClipEq : clipDrop η σ = η ^ 2 * (u - 1 / 2) := by
      unfold clipDrop
      rw [min_eq_right hle.le, hσEq]
      ring
    rw [hClipEq]
    have hPoly : (16 * u ^ 3 + u ^ 2 + 16 * u - 8) ^ 2 ≤ (18 * u ^ 2 * s) ^ 2 := by
      have hSqExpand : (18 * u ^ 2 * s) ^ 2 = 324 * u ^ 4 * (1 + u ^ 2) := by
        calc
          (18 * u ^ 2 * s) ^ 2 = 324 * u ^ 4 * s ^ 2 := by ring
          _ = 324 * u ^ 4 * (1 + u ^ 2) := by rw [hsSq]
      rw [hSqExpand]
      set t := u - 1
      have ht : 0 ≤ t := by linarith
      have huT : u = t + 1 := by ring
      rw [huT]
      have hSos :
          324 * (t + 1) ^ 4 * (1 + (t + 1) ^ 2) -
            (16 * (t + 1) ^ 3 + (t + 1) ^ 2 + 16 * (t + 1) - 8) ^ 2 =
          68 * t ^ 6 + 376 * t ^ 5 + 271 * t ^ 4 + 508 * t ^ 3 + 13 * t ^ 2 +
            45 * (t - 2 / 3) ^ 2 + (20 * t ^ 2 - 3 / 2) ^ 2 + 3 / 4 := by ring
      have hNonneg : 0 ≤ 68 * t ^ 6 + 376 * t ^ 5 + 271 * t ^ 4 + 508 * t ^ 3 + 13 * t ^ 2 +
          45 * (t - 2 / 3) ^ 2 + (20 * t ^ 2 - 3 / 2) ^ 2 + 3 / 4 := by
        positivity
      linarith
    have hLin : 16 * u ^ 3 + u ^ 2 + 16 * u - 8 ≤ 18 * u ^ 2 * s := by
      have hRHS : 0 ≤ 18 * u ^ 2 * s := by positivity
      nlinarith
    have hMain : (8 / 9 : ℝ) * (u - 1 / 2) ≤ (u ^ 2 / s ^ 2) * (s - 1 / 2) := by
      have hs2Pos : 0 < s ^ 2 := by nlinarith
      rw [show (u ^ 2 / s ^ 2) * (s - 1 / 2) = (u ^ 2 * (s - 1 / 2)) / s ^ 2 by ring,
        le_div_iff₀ hs2Pos]
      nlinarith [hsSq, hLin]
    nlinarith

/-! ### 4. Curvature Condition-Number Separation Over Euclidean Muon and Dimensional Dilution -/

/-- **Curvature condition-number separation witness (`2 × 2` diagonal anisotropic curvature)**:
On `f(w) = (1/2) (κ w₀² + w₁²)` (`κ ≥ 1`) starting at `w = (1/κ, 1)` with gradient `g = (1, 1)`:
1. The exact curvature-preconditioned step `-P⁻¹ g = (-1/κ, -1)` hits `0` in one step.
2. Any Euclidean Polar/Muon step `-α (1, 1)` incurs loss at least `(κ - 1)² / (2 κ (κ + 1))`
   across ALL step sizes `α ∈ ℝ`. -/
theorem curv_sep {κ : ℝ} (hκ : 1 ≤ κ) :
    let f : ℝ × ℝ → ℝ := fun w ↦ (1 / 2) * (κ * w.1 ^ 2 + w.2 ^ 2)
    let w0 : ℝ × ℝ := (1 / κ, 1)
    let g0 : ℝ × ℝ := (1, 1)
    f (w0.1 - g0.1 / κ, w0.2 - g0.2) = 0 ∧
    ∀ α : ℝ, (κ - 1) ^ 2 / (2 * κ * (κ + 1)) ≤ f (w0.1 - α, w0.2 - α) := by
  have hκPos : 0 < κ := by linarith
  have hκ1Pos : 0 < κ + 1 := by linarith
  refine ⟨?_, fun α ↦ ?_⟩
  · dsimp only
    field_simp [hκPos.ne']
    ring
  · dsimp only
    have hQuad :
        (1 / 2) * (κ * (1 / κ - α) ^ 2 + (1 - α) ^ 2) - (κ - 1) ^ 2 / (2 * κ * (κ + 1)) =
        ((κ + 1) / 2) * (α - 2 / (κ + 1)) ^ 2 := by
      field_simp [hκPos.ne', hκ1Pos.ne']
      ring
    have hSq : 0 ≤ ((κ + 1) / 2) * (α - 2 / (κ + 1)) ^ 2 :=
      mul_nonneg (by linarith) (sq_nonneg _)
    linarith

/-- **Spectral-vs-Frobenius dilution separation on a `b × b` identity block**:
At `M = c • I_b` (`c > 0`, `b > 0`), the spectral-ball LMO (`-η I_b`) achieves `√b` times more
linear progress than any Frobenius-ball step of the same radius `‖Δ_frob‖_F = η`. -/
theorem dilut_sep {b : ℕ} (hb : 0 < b) {η c : ℝ} (hη : 0 < η) (hc : 0 < c) :
    let M : Matrix (Fin b) (Fin b) ℝ := c • (1 : Matrix (Fin b) (Fin b) ℝ)
    let Δ_op : Matrix (Fin b) (Fin b) ℝ := -(η • (1 : Matrix (Fin b) (Fin b) ℝ))
    let Δ_frob : Matrix (Fin b) (Fin b) ℝ := -((η / Real.sqrt b) • (1 : Matrix (Fin b) (Fin b) ℝ))
    frobSq Δ_frob = η ^ 2 ∧
      (-frobInner M Δ_op) = Real.sqrt b * (-frobInner M Δ_frob) := by
  have hbPos : (0 : ℝ) < b := Nat.cast_pos.mpr hb
  have hSqB : Real.sqrt (b : ℝ) ^ 2 = (b : ℝ) := Real.sq_sqrt hbPos.le
  have hNeB : Real.sqrt (b : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hbPos).ne'
  have hTr1 : (1 : Matrix (Fin b) (Fin b) ℝ).trace = (b : ℝ) := by
    simp [Matrix.trace, Matrix.diag]
  constructor
  · unfold frobSq frobInner
    rw [Matrix.transpose_neg, Matrix.transpose_smul, Matrix.transpose_one, Matrix.neg_mul,
      Matrix.mul_neg, neg_neg, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_one,
      Matrix.trace_smul, Matrix.trace_smul, hTr1, smul_eq_mul, smul_eq_mul]
    field_simp [hNeB]
    nlinarith [hSqB]
  · unfold frobInner
    rw [Matrix.transpose_smul, Matrix.transpose_one, Matrix.mul_neg, Matrix.mul_neg,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_one, Matrix.trace_neg, Matrix.trace_neg, Matrix.trace_smul, Matrix.trace_smul,
      Matrix.trace_smul, Matrix.trace_smul, hTr1, smul_eq_mul, smul_eq_mul, smul_eq_mul,
      smul_eq_mul, neg_neg, neg_neg]
    field_simp [hNeB]

end Relativistic

end
end
end BauxResearch.Optimization.MetricPolar
