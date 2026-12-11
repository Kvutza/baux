module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Push
import Mathlib.Tactic.Ring
import Mathlib.Tactic.SimpRw
import Mathlib.Tactic.SplitIfs

/-!
# Logarithmic-Depth Full-Rank Covariance and Spectral Phase Transitions

Formalizes the exact separation between dead-end dense/separable covariance parameterizations and
logarithmic-depth full-rank Lie-group covariance operators:

1. **Separable Multi-Way Kronecker Blindness (`bell_norm`, `kron_blind`, `kron_leak`):**
   Proves that on `ℝ^{m × m}` (`n = m²`), the maximally entangled unit vector `bellVec` has
   squared alignment at most `1 / m = 1 / √n` with EVERY separable rank-1 Kronecker eigenvector
   `a ⊗ b`, leaving at least `1 - 1 / √n` of the spike energy unscreened in `(a ⊗ b)⊥`.
2. **Exact `O(log n)`-Depth Orthogonal Dyadic Butterfly (`givens_orth`, `givens_elim`,
   `tree_orth`, `tree_elim`, `tree_spike`, `but_inv`, `but_det`, `kl_opt`):**
   Constructs the recursive `k`-stage (`k = log₂ n`) parallel `2 × 2` Givens butterfly `treeRot`
   on `ℝ^{2^k}`, proves exact orthogonality, proves exact rotation of ANY arbitrary vector
   `v ∈ ℝ^{2^k}` to `‖v‖ e₀`, derives the exact `O(log n)`-depth full-rank spike inverse
   `(λ I + q v vᵀ)⁻¹ = Qᵀ D⁻¹ Q` with zero `n × n` matrix, proves exact closed-form reverse
   inversion and determinant factorization of `m`-stage invertible butterflies, and establishes
   exact Gaussian KL whitening optimality `μ - 1 - log μ ≥ 0`.
3. **Full-Rank Spiked-Bulk Woodbury Deflation & Spectral Phase Transition (`wood_inv`,
   `spike_cond`, `geo_rank`, `zipf_rank`):**
   Proves exact full-rank `r`-spike Woodbury inversion (acting as `λ⁻¹ I` on the entire `n - r`
   bulk with zero low-rank truncation), bounds the preconditioned condition number by
   `1 + σ_r / λ`, proves strictly logarithmic rank `O(log(1/λ))` suffices on geometric spectra,
   and proves the exact power-law Zipf equivalence `1 + (C / (r + 1)^α) / λ ≤ 2 ↔ C / λ ≤ (r + 1)^α`.
-/

namespace BauxResearch.Optimization.LogCov

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. Refutation of Separable Kronecker Precision on Entangled Spikes -/

/-- Maximally entangled unit vector on `Fin m × Fin m` (`n = m²`): `1 / √m` on the diagonal,
`0` off-diagonal. -/
def bellVec (m : ℕ) : Fin m × Fin m → ℝ :=
  fun p ↦ if p.1 = p.2 then 1 / Real.sqrt (m : ℝ) else 0

/-- Exact unit norm of `bellVec` for every `m > 0`. -/
theorem bell_norm {m : ℕ} (hm : 0 < m) : bellVec m ⬝ᵥ bellVec m = 1 := by
  have hmPos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hSq : (Real.sqrt (m : ℝ)) ^ 2 = (m : ℝ) := Real.sq_sqrt hmPos.le
  simp only [dotProduct, bellVec, Fintype.sum_prod_type]
  have hRow : ∀ i : Fin m,
      ∑ j : Fin m, (if i = j then 1 / Real.sqrt (m : ℝ) else 0) *
        (if i = j then 1 / Real.sqrt (m : ℝ) else 0) = 1 / (m : ℝ) := by
    intro i
    rw [Finset.sum_eq_single i]
    · simp only [↓reduceIte]
      have hne : Real.sqrt (m : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hmPos).ne'
      field_simp [hne, hmPos.ne']
      exact hSq.symm
    · intro j _ hji
      simp [hji.symm]
    · intro hi
      exact (hi (Finset.mem_univ i)).elim
  simp_rw [hRow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hmPos.ne']

/-- Exact separable-Kronecker blindness: for any `m > 0` and any unit factors `a, b : Fin m → ℝ`,
the squared inner product of `a ⊗ b` with `bellVec m` is at most `1 / m` (`= 1 / √n`). -/
theorem kron_blind {m : ℕ} (hm : 0 < m) (a b : Fin m → ℝ)
    (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) :
    ((fun p : Fin m × Fin m ↦ a p.1 * b p.2) ⬝ᵥ bellVec m) ^ 2 ≤ 1 / (m : ℝ) := by
  have hmPos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hDot : (fun p : Fin m × Fin m ↦ a p.1 * b p.2) ⬝ᵥ bellVec m =
      (∑ i : Fin m, a i * b i) / Real.sqrt (m : ℝ) := by
    simp only [dotProduct, bellVec, Fintype.sum_prod_type]
    have hRow : ∀ i : Fin m,
        ∑ j : Fin m, a i * b j * (if i = j then 1 / Real.sqrt (m : ℝ) else 0) =
          a i * b i / Real.sqrt (m : ℝ) := by
      intro i
      rw [Finset.sum_eq_single i]
      · simp [div_eq_mul_inv]
      · intro j _ hji
        simp [hji.symm]
      · intro hi
        exact (hi (Finset.mem_univ i)).elim
    simp_rw [hRow, ← Finset.sum_div]
  rw [hDot, div_pow, Real.sq_sqrt hmPos.le]
  have hCS : (∑ i : Fin m, a i * b i) ^ 2 ≤
      (∑ i : Fin m, a i ^ 2) * (∑ i : Fin m, b i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
  have ha' : ∑ i : Fin m, a i ^ 2 = 1 := by
    simpa [dotProduct, sq] using ha
  have hb' : ∑ i : Fin m, b i ^ 2 = 1 := by
    simpa [dotProduct, sq] using hb
  rw [ha', hb', mul_one] at hCS
  exact div_le_div_of_nonneg_right hCS hmPos.le

/-- Exact residual leakage: projecting `bellVec m` onto any separable unit direction `u = a ⊗ b`
leaves residual norm squared at least `1 - 1 / m` (`= 1 - 1 / √n`) untouched in `u⊥`. -/
theorem kron_leak {m : ℕ} (hm : 0 < m) (a b : Fin m → ℝ)
    (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) :
    let u : Fin m × Fin m → ℝ := fun p ↦ a p.1 * b p.2
    let r : Fin m × Fin m → ℝ := bellVec m - (u ⬝ᵥ bellVec m) • u
    1 - 1 / (m : ℝ) ≤ r ⬝ᵥ r := by
  intro u r
  have hu : u ⬝ᵥ u = 1 := by
    simp only [u, dotProduct, Fintype.sum_prod_type]
    have hFact : ∑ i : Fin m, ∑ j : Fin m, a i * b j * (a i * b j) =
        (∑ i : Fin m, a i * a i) * (∑ j : Fin m, b j * b j) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ ↦ by ring
    rw [hFact]
    have ha' : ∑ i : Fin m, a i * a i = 1 := ha
    have hb' : ∑ j : Fin m, b j * b j = 1 := hb
    rw [ha', hb', mul_one]
  have hNorm : r ⬝ᵥ r = bellVec m ⬝ᵥ bellVec m - (u ⬝ᵥ bellVec m) ^ 2 := by
    simp only [r, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_eq_mul, hu, mul_one]
    have hSym : bellVec m ⬝ᵥ u = u ⬝ᵥ bellVec m := dotProduct_comm _ _
    rw [hSym]
    ring
  rw [hNorm, bell_norm hm]
  linarith [kron_blind hm a b ha hb]

/-! ### 2. Exact `O(log n)`-Depth Dyadic Orthogonal Butterfly and Spike Inversion -/

/-- Elementary `2 × 2` orthogonal Givens rotation mapping `(x, y)` to `(√(x² + y²), 0)`. -/
def givensMat (x y : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  let r := Real.sqrt (x ^ 2 + y ^ 2)
  if r = 0 then 1 else !![x / r, y / r; -y / r, x / r]

/-- Exact orthogonality of `givensMat x y` for every `(x, y) ∈ ℝ²`. -/
theorem givens_orth (x y : ℝ) :
    (givensMat x y)ᵀ * givensMat x y = 1 ∧ givensMat x y * (givensMat x y)ᵀ = 1 := by
  unfold givensMat
  dsimp only
  set r := Real.sqrt (x ^ 2 + y ^ 2) with hrDef
  by_cases hr : r = 0
  · simp [hr]
  · simp only [hr, ↓reduceIte]
    have hNonneg : 0 ≤ x ^ 2 + y ^ 2 := by positivity
    have hSq : r ^ 2 = x ^ 2 + y ^ 2 := Real.sq_sqrt hNonneg
    constructor <;>
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Fin.sum_univ_two] <;>
        field_simp [hr] <;>
        nlinarith [hSq]

/-- Exact elimination: `givensMat x y` rotates `![x, y]` to `![√(x² + y²), 0]`. -/
theorem givens_elim (x y : ℝ) :
    givensMat x y *ᵥ ![x, y] = ![Real.sqrt (x ^ 2 + y ^ 2), 0] := by
  unfold givensMat
  dsimp only
  set r := Real.sqrt (x ^ 2 + y ^ 2) with hrDef
  by_cases hr : r = 0
  · have hSq0 : x ^ 2 + y ^ 2 = 0 := by
      have h1 : r ^ 2 = x ^ 2 + y ^ 2 := Real.sq_sqrt (by positivity)
      rw [hr] at h1
      linarith
    have hx : x = 0 := by nlinarith
    have hy : y = 0 := by nlinarith
    simp [hr, hx, hy]
  · simp only [hr, ↓reduceIte]
    have hSq : r ^ 2 = x ^ 2 + y ^ 2 := Real.sq_sqrt (by positivity)
    ext i
    fin_cases i
    · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      field_simp [hr]
      linarith
    · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      field_simp [hr]
      ring

/-- Canonical dyadic pairing equivalence `Fin (2^k) × Fin 2 ≃ Fin (2^(k+1))`. -/
def splitEquiv (k : ℕ) : Fin (2 ^ k) × Fin 2 ≃ Fin (2 ^ (k + 1)) :=
  finProdFinEquiv.trans (finCongr (Nat.pow_succ 2 k).symm)

private theorem split_zero (k : ℕ) : splitEquiv k (0, 0) = 0 := by
  ext
  simp [splitEquiv, finProdFinEquiv]

/-- Parallel single butterfly stage of `2^k` disjoint `2 × 2` Givens rotations on `Fin (2^(k+1))`. -/
def stageMat (k : ℕ) (v : Fin (2 ^ (k + 1)) → ℝ) :
    Matrix (Fin (2 ^ (k + 1))) (Fin (2 ^ (k + 1))) ℝ :=
  Matrix.of fun i j ↦
    if ((splitEquiv k).symm i).1 = ((splitEquiv k).symm j).1 then
      let q := ((splitEquiv k).symm i).1
      givensMat (v (splitEquiv k (q, 0))) (v (splitEquiv k (q, 1)))
        ((splitEquiv k).symm i).2 ((splitEquiv k).symm j).2
    else 0

/-- Lift a `2^k × 2^k` matrix onto the even-lane subspace (`b = 0`) with identity on `b = 1`. -/
def liftEven (k : ℕ) (P : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ) :
    Matrix (Fin (2 ^ (k + 1))) (Fin (2 ^ (k + 1))) ℝ :=
  Matrix.of fun i j ↦
    if ((splitEquiv k).symm i).2 = 0 ∧ ((splitEquiv k).symm j).2 = 0 then
      P ((splitEquiv k).symm i).1 ((splitEquiv k).symm j).1
    else if i = j then 1 else 0

/-- Recursive `k`-stage (`k = log₂ n`) orthogonal binary-tree butterfly mapping `v` to `‖v‖ e₀`. -/
def treeRot : (k : ℕ) → (Fin (2 ^ k) → ℝ) → Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  | 0, v => Matrix.of fun _ _ ↦ if 0 ≤ v 0 then 1 else -1
  | k + 1, v =>
      let r : Fin (2 ^ k) → ℝ :=
        fun q ↦ Real.sqrt ((v (splitEquiv k (q, 0))) ^ 2 + (v (splitEquiv k (q, 1))) ^ 2)
      liftEven k (treeRot k r) * stageMat k v

private theorem stage_orth (k : ℕ) (v : Fin (2 ^ (k + 1)) → ℝ) :
    (stageMat k v)ᵀ * stageMat k v = 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, stageMat, Matrix.of_apply, Matrix.one_apply]
  rw [← (splitEquiv k).sum_comp]
  simp only [Equiv.symm_apply_apply, Fintype.sum_prod_type]
  by_cases hq : ((splitEquiv k).symm i).1 = ((splitEquiv k).symm j).1
  · rw [Finset.sum_eq_single ((splitEquiv k).symm i).1]
    · simp only [hq, ↓reduceIte]
      have hG := (givens_orth (v (splitEquiv k (((splitEquiv k).symm j).1, 0)))
        (v (splitEquiv k (((splitEquiv k).symm j).1, 1)))).1
      have hEntry := congrFun (congrFun hG ((splitEquiv k).symm i).2) ((splitEquiv k).symm j).2
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] at hEntry
      have hEq : (i = j) ↔ (((splitEquiv k).symm i).2 = ((splitEquiv k).symm j).2) := by
        constructor
        · intro hij; rw [hij]
        · intro hb; apply (splitEquiv k).symm.injective; exact Prod.ext hq hb
      simpa [hEq] using hEntry
    · intro q _ hqi
      refine Finset.sum_eq_zero fun b _ ↦ ?_
      simp [hqi]
    · intro hi; exact (hi (Finset.mem_univ _)).elim
  · have hij : i ≠ j := fun h ↦ hq (by rw [h])
    simp only [hij, ↓reduceIte]
    refine Finset.sum_eq_zero fun q _ ↦ Finset.sum_eq_zero fun b _ ↦ ?_
    by_cases h1 : q = ((splitEquiv k).symm i).1
    · have h2 : q ≠ ((splitEquiv k).symm j).1 := h1 ▸ hq
      simp [h2]
    · simp [h1]

private theorem lift_orth (k : ℕ) (P : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ)
    (hP : Pᵀ * P = 1) :
    (liftEven k P)ᵀ * liftEven k P = 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, liftEven, Matrix.of_apply, Matrix.one_apply]
  rw [← (splitEquiv k).sum_comp]
  simp only [Equiv.symm_apply_apply, Fintype.sum_prod_type]
  rcases Fin.exists_fin_two.mp ⟨((splitEquiv k).symm i).2, rfl⟩ with hi0 | hi1 <;>
  rcases Fin.exists_fin_two.mp ⟨((splitEquiv k).symm j).2, rfl⟩ with hj0 | hj1
  · have hSum : ∀ q : Fin (2 ^ k),
        ∑ b : Fin 2,
          (if b = 0 ∧ ((splitEquiv k).symm i).2 = 0 then P q ((splitEquiv k).symm i).1
            else if splitEquiv k (q, b) = i then 1 else 0) *
          (if b = 0 ∧ ((splitEquiv k).symm j).2 = 0 then P q ((splitEquiv k).symm j).1
            else if splitEquiv k (q, b) = j then 1 else 0) =
        P q ((splitEquiv k).symm i).1 * P q ((splitEquiv k).symm j).1 := by
      intro q
      rw [Fin.sum_univ_two]
      have h1i : splitEquiv k (q, 1) ≠ i := fun h ↦ by
        have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hi0] at this
      simp [hi0, hj0, h1i]
    simp_rw [hSum]
    have hEntry := congrFun (congrFun hP ((splitEquiv k).symm i).1) ((splitEquiv k).symm j).1
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] at hEntry
    have hEq : (i = j) ↔ (((splitEquiv k).symm i).1 = ((splitEquiv k).symm j).1) := by
      constructor
      · intro h; rw [h]
      · intro h; apply (splitEquiv k).symm.injective; exact Prod.ext h (by rw [hi0, hj0])
    simpa [hEq] using hEntry
  · have hij : i ≠ j := fun h ↦ by
      have : ((splitEquiv k).symm i).2 = ((splitEquiv k).symm j).2 := by rw [h]
      simp [hi0, hj1] at this
    simp only [hij, ↓reduceIte]
    refine Finset.sum_eq_zero fun q _ ↦ ?_
    rw [Fin.sum_univ_two]
    have h0j : splitEquiv k (q, 0) ≠ j := fun h ↦ by
      have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hj1] at this
    have h1i : splitEquiv k (q, 1) ≠ i := fun h ↦ by
      have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hi0] at this
    simp [hi0, hj1, h0j, h1i]
  · have hij : i ≠ j := fun h ↦ by
      have : ((splitEquiv k).symm i).2 = ((splitEquiv k).symm j).2 := by rw [h]
      simp [hi1, hj0] at this
    simp only [hij, ↓reduceIte]
    refine Finset.sum_eq_zero fun q _ ↦ ?_
    rw [Fin.sum_univ_two]
    have h0i : splitEquiv k (q, 0) ≠ i := fun h ↦ by
      have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hi1] at this
    have h1j : splitEquiv k (q, 1) ≠ j := fun h ↦ by
      have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hj0] at this
    simp [hi1, hj0, h0i, h1j]
  · have hRow : ∀ q : Fin (2 ^ k),
        ∑ b : Fin 2,
          (if b = 0 ∧ ((splitEquiv k).symm i).2 = 0 then P q ((splitEquiv k).symm i).1
            else if splitEquiv k (q, b) = i then 1 else 0) *
          (if b = 0 ∧ ((splitEquiv k).symm j).2 = 0 then P q ((splitEquiv k).symm j).1
            else if splitEquiv k (q, b) = j then 1 else 0) =
        if splitEquiv k (q, 1) = i ∧ splitEquiv k (q, 1) = j then 1 else 0 := by
      intro q
      rw [Fin.sum_univ_two]
      have h0i : splitEquiv k (q, 0) ≠ i := fun h ↦ by
        have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hi1] at this
      have h0j : splitEquiv k (q, 0) ≠ j := fun h ↦ by
        have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hj1] at this
      simp only [hi1, hj1, ↓reduceIte, h0i, h0j]
      by_cases h1 : splitEquiv k (q, 1) = i <;> by_cases h2 : splitEquiv k (q, 1) = j <;>
        simp [h1, h2]
    simp_rw [hRow]
    by_cases hij : i = j
    · subst hij
      rw [Finset.sum_eq_single ((splitEquiv k).symm i).1]
      · have hEq : splitEquiv k (((splitEquiv k).symm i).1, 1) = i := by
          apply (splitEquiv k).symm.injective
          rw [Equiv.symm_apply_apply]
          exact Prod.ext rfl hi1.symm
        simp [hEq]
      · intro q _ hq
        have hNe : splitEquiv k (q, 1) ≠ i := fun h ↦ hq (by
          have := congrArg (fun x ↦ ((splitEquiv k).symm x).1) h; simpa using this)
        simp [hNe]
      · intro hi; exact (hi (Finset.mem_univ _)).elim
    · simp only [hij, ↓reduceIte]
      refine Finset.sum_eq_zero fun q _ ↦ ?_
      have hFalse : ¬ (splitEquiv k (q, 1) = i ∧ splitEquiv k (q, 1) = j) :=
        fun ⟨h1, h2⟩ ↦ hij (h1.symm.trans h2)
      simp [hFalse]

/-- Exact orthogonality of the `k`-stage (`log₂ n`-depth) binary-tree butterfly `treeRot k v`. -/
theorem tree_orth (k : ℕ) (v : Fin (2 ^ k) → ℝ) :
    (treeRot k v)ᵀ * treeRot k v = 1 ∧ treeRot k v * (treeRot k v)ᵀ = 1 := by
  have hLeft : (treeRot k v)ᵀ * treeRot k v = 1 := by
    induction k with
    | zero =>
        ext i j
        have hi : i = 0 := Fin.ext (by omega)
        have hj : j = 0 := Fin.ext (by omega)
        subst hi; subst hj
        simp only [treeRot, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
          Matrix.one_apply, ↓reduceIte]
        rw [Finset.sum_eq_single (0 : Fin (2 ^ 0))
          (fun b _ hb ↦ (hb (Fin.ext (by omega))).elim)
          (fun h ↦ (h (Finset.mem_univ _)).elim)]
        split_ifs <;> ring
    | succ k ih =>
        unfold treeRot
        dsimp only
        set r : Fin (2 ^ k) → ℝ :=
          fun q ↦ Real.sqrt ((v (splitEquiv k (q, 0))) ^ 2 + (v (splitEquiv k (q, 1))) ^ 2)
        calc
          (liftEven k (treeRot k r) * stageMat k v)ᵀ *
              (liftEven k (treeRot k r) * stageMat k v)
              = (stageMat k v)ᵀ * ((liftEven k (treeRot k r))ᵀ * liftEven k (treeRot k r)) *
                stageMat k v := by
                rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
          _ = (stageMat k v)ᵀ * stageMat k v := by
                rw [lift_orth k (treeRot k r) (ih r), Matrix.mul_one]
          _ = 1 := stage_orth k v
  exact ⟨hLeft, mul_eq_one_comm.mp hLeft⟩

/-- Exact `O(log n)`-depth elimination: `treeRot k v` rotates ANY `v ∈ ℝ^{2^k}` to `‖v‖ e₀`. -/
theorem tree_elim (k : ℕ) (v : Fin (2 ^ k) → ℝ) :
    treeRot k v *ᵥ v = Real.sqrt (v ⬝ᵥ v) • Pi.single (0 : Fin (2 ^ k)) 1 := by
  induction k with
  | zero =>
      ext i
      have hi : i = 0 := Fin.ext (by omega)
      subst hi
      simp only [treeRot, Matrix.mulVec, dotProduct, Matrix.of_apply,
        Pi.smul_apply, Pi.single_eq_same, smul_eq_mul, mul_one]
      have hSum1 : ∀ f : Fin (2 ^ 0) → ℝ, ∑ x : Fin (2 ^ 0), f x = f 0 := fun f ↦
        Finset.sum_eq_single (0 : Fin (2 ^ 0))
          (fun b _ hb ↦ (hb (Fin.ext (by omega))).elim)
          (fun h ↦ (h (Finset.mem_univ _)).elim)
      rw [hSum1, hSum1, show v 0 * v 0 = (v 0) ^ 2 by ring, Real.sqrt_sq_eq_abs]
      split_ifs with h
      · rw [one_mul, abs_of_nonneg h]
      · push Not at h; rw [abs_of_neg h]; ring
  | succ k ih =>
      unfold treeRot
      dsimp only
      set r : Fin (2 ^ k) → ℝ :=
        fun q ↦ Real.sqrt ((v (splitEquiv k (q, 0))) ^ 2 + (v (splitEquiv k (q, 1))) ^ 2)
      have hStage : ∀ i : Fin (2 ^ (k + 1)),
          (stageMat k v *ᵥ v) i =
            if ((splitEquiv k).symm i).2 = 0 then r ((splitEquiv k).symm i).1 else 0 := by
        intro i
        simp only [Matrix.mulVec, dotProduct, stageMat, Matrix.of_apply]
        rw [← (splitEquiv k).sum_comp]
        simp only [Equiv.symm_apply_apply, Fintype.sum_prod_type]
        rw [Finset.sum_eq_single ((splitEquiv k).symm i).1]
        · simp only [↓reduceIte]
          have hG := congrFun
            (givens_elim (v (splitEquiv k (((splitEquiv k).symm i).1, 0)))
              (v (splitEquiv k (((splitEquiv k).symm i).1, 1))))
            ((splitEquiv k).symm i).2
          simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_two, Fin.isValue, Matrix.cons_val_zero,
            Matrix.cons_val_one, Matrix.cons_val_fin_one] at hG
          rw [Fin.sum_univ_two]
          rcases Fin.exists_fin_two.mp ⟨((splitEquiv k).symm i).2, rfl⟩ with hb0 | hb1
          · simp only [hb0, ↓reduceIte] at hG ⊢; exact hG
          · simp only [hb1, Fin.one_eq_zero_iff] at hG ⊢; exact hG
        · intro q _ hqi
          refine Finset.sum_eq_zero fun b _ ↦ ?_
          simp [Ne.symm hqi]
        · intro hi; exact (hi (Finset.mem_univ _)).elim
      have hNorm : r ⬝ᵥ r = v ⬝ᵥ v := by
        simp only [dotProduct, r]
        rw [← (splitEquiv k).sum_comp]
        simp only [Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun q _ ↦ ?_
        rw [Fin.sum_univ_two, ← sq, Real.sq_sqrt (by positivity)]
        ring
      rw [← Matrix.mulVec_mulVec]
      set w : Fin (2 ^ (k + 1)) → ℝ := stageMat k v *ᵥ v
      ext i
      simp only [Pi.smul_apply, smul_eq_mul]
      conv_lhs => simp only [Matrix.mulVec, dotProduct, liftEven, Matrix.of_apply]
      rw [← (splitEquiv k).sum_comp]
      simp only [Equiv.symm_apply_apply, Fintype.sum_prod_type]
      have hZero : splitEquiv k (0, 0) = 0 := split_zero k
      rcases Fin.exists_fin_two.mp ⟨((splitEquiv k).symm i).2, rfl⟩ with hi0 | hi1
      · have hInner : ∀ q : Fin (2 ^ k),
            ∑ b : Fin 2,
              (if ((splitEquiv k).symm i).2 = 0 ∧ b = 0 then
                  treeRot k r ((splitEquiv k).symm i).1 q
                else if i = splitEquiv k (q, b) then 1 else 0) * w (splitEquiv k (q, b)) =
            treeRot k r ((splitEquiv k).symm i).1 q * r q := by
          intro q
          rw [Fin.sum_univ_two, hStage (splitEquiv k (q, 0)), hStage (splitEquiv k (q, 1))]
          have h10 : (1 : Fin 2) ≠ 0 := by decide
          simp only [Equiv.symm_apply_apply, hi0, h10, ↓reduceIte, and_self, and_false,
            mul_zero, add_zero]
        rw [Finset.sum_congr rfl fun q _ ↦ hInner q]
        have hIH := congrFun (ih r) ((splitEquiv k).symm i).1
        rw [hNorm] at hIH
        simp only [Matrix.mulVec, Pi.smul_apply, smul_eq_mul] at hIH
        change (treeRot k r ((splitEquiv k).symm i).1) ⬝ᵥ r = _
        rw [hIH]
        have hEq0 : (((splitEquiv k).symm i).1 = 0) ↔ (i = 0) := by
          constructor
          · intro hq0
            have : (splitEquiv k).symm i = (0, 0) := Prod.ext hq0 hi0
            calc i = splitEquiv k ((splitEquiv k).symm i) := ((splitEquiv k).apply_symm_apply i).symm
              _ = splitEquiv k (0, 0) := by rw [this]
              _ = 0 := hZero
          · intro hiZero
            have : (splitEquiv k).symm i = (0, 0) := by
              rw [hiZero, ← hZero, Equiv.symm_apply_apply]
            exact congrArg Prod.fst this
        by_cases hiZero : i = 0
        · have hq0 : ((splitEquiv k).symm i).1 = 0 := hEq0.mpr hiZero
          rw [hq0, hiZero]
          simp
        · have hq0 : ((splitEquiv k).symm i).1 ≠ 0 := fun h ↦ hiZero (hEq0.mp h)
          simp [hiZero, hq0]
      · have hInner : ∀ q : Fin (2 ^ k),
            ∑ b : Fin 2,
              (if ((splitEquiv k).symm i).2 = 0 ∧ b = 0 then
                  treeRot k r ((splitEquiv k).symm i).1 q
                else if i = splitEquiv k (q, b) then 1 else 0) * w (splitEquiv k (q, b)) = 0 := by
          intro q
          rw [Fin.sum_univ_two, hStage (splitEquiv k (q, 0)), hStage (splitEquiv k (q, 1))]
          have h10 : (1 : Fin 2) ≠ 0 := by decide
          have hNe : i ≠ splitEquiv k (q, 0) := fun h ↦ by
            have := congrArg (fun x ↦ ((splitEquiv k).symm x).2) h; simp [hi1] at this
          simp only [Equiv.symm_apply_apply, hi1, h10, false_and, ↓reduceIte,
            hNe, zero_mul, mul_zero, add_zero]
        rw [Finset.sum_congr rfl fun q _ ↦ hInner q, Finset.sum_const_zero]
        have hiNe0 : i ≠ 0 := fun h ↦ by
          have : ((splitEquiv k).symm i).2 = 0 := by rw [h, ← hZero, Equiv.symm_apply_apply]
          simp [hi1] at this
        simp [hiNe0]

/-- Exact `O(log n)`-depth, `O(n)`-work full-rank spike inverse: for ANY unit vector
`v ∈ ℝ^{2^k}`, `λ > 0`, and `q ≥ 0`, `(λ I + q v vᵀ)⁻¹ = Qᵀ D⁻¹ Q` where `Q = treeRot k v`
has depth `k = log₂ n` and `D⁻¹` is diagonal (acting as `λ⁻¹` on the entire orthogonal bulk). -/
theorem tree_spike (k : ℕ) (v : Fin (2 ^ k) → ℝ) (hv : v ⬝ᵥ v = 1)
    {lam q : ℝ} (hLam : 0 < lam) (hq : 0 ≤ q) :
    let Q := treeRot k v
    let Dinv : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ :=
      Matrix.diagonal (fun i ↦ if i = 0 then 1 / (lam + q) else 1 / lam)
    (lam • (1 : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ) + q • Matrix.vecMulVec v v) *
        (Qᵀ * Dinv * Q) = 1 := by
  intro Q Dinv
  have hOrth := tree_orth k v
  have hElim : Q *ᵥ v = Pi.single (0 : Fin (2 ^ k)) 1 := by
    have h := tree_elim k v
    rw [hv, Real.sqrt_one, one_smul] at h
    exact h
  have hvEq : v = Qᵀ *ᵥ Pi.single (0 : Fin (2 ^ k)) 1 := by
    calc v = (1 : Matrix _ _ ℝ) *ᵥ v := (Matrix.one_mulVec v).symm
      _ = (Qᵀ * Q) *ᵥ v := by rw [hOrth.1]
      _ = Qᵀ *ᵥ (Q *ᵥ v) := (Matrix.mulVec_mulVec _ _ _).symm
      _ = Qᵀ *ᵥ Pi.single 0 1 := by rw [hElim]
  have hOuter : Matrix.vecMulVec v v =
      Qᵀ * Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then (1 : ℝ) else 0) * Q := by
    ext i j
    simp only [Matrix.vecMulVec_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.diagonal_apply]
    have hVi : v i = Q 0 i := by
      have h1 := congrFun hvEq i
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply] at h1
      rw [h1, Finset.sum_eq_single (0 : Fin (2 ^ k))]
      · simp
      · intro b _ hb; simp [Pi.single_eq_of_ne hb]
      · intro h0; exact (h0 (Finset.mem_univ _)).elim
    have hVj : v j = Q 0 j := by
      have h1 := congrFun hvEq j
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply] at h1
      rw [h1, Finset.sum_eq_single (0 : Fin (2 ^ k))]
      · simp
      · intro b _ hb; simp [Pi.single_eq_of_ne hb]
      · intro h0; exact (h0 (Finset.mem_univ _)).elim
    rw [hVi, hVj]
    rw [Finset.sum_eq_single (0 : Fin (2 ^ k))]
    · rw [Finset.sum_eq_single (0 : Fin (2 ^ k))]
      · simp
      · intro b _ hb; simp [hb]
      · intro h0; exact (h0 (Finset.mem_univ _)).elim
    · intro a _ ha
      have hIn : ∑ x : Fin (2 ^ k), Q x i * (if x = a then (if x = 0 then (1 : ℝ) else 0) else 0) =
          0 := by
        refine Finset.sum_eq_zero fun x _ ↦ ?_
        by_cases hx : x = a
        · subst hx; simp [ha]
        · simp [hx]
      rw [hIn, zero_mul]
    · intro h0; exact (h0 (Finset.mem_univ _)).elim
  have hS : lam • (1 : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ) + q • Matrix.vecMulVec v v =
      Qᵀ * Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then lam + q else lam) * Q := by
    have hI : lam • (1 : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ) =
        Qᵀ * Matrix.diagonal (fun _ : Fin (2 ^ k) ↦ lam) * Q := by
      rw [← Matrix.smul_one_eq_diagonal, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hOrth.1]
    have hQ : q • Matrix.vecMulVec v v =
        Qᵀ * (q • Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then (1 : ℝ) else 0)) * Q := by
      rw [hOuter, ← Matrix.smul_mul, ← Matrix.mul_smul]
    rw [hI, hQ, ← Matrix.add_mul, ← Matrix.mul_add]
    congr 2
    ext i j
    by_cases hij : i = j
    · subst hij; by_cases hi0 : i = 0 <;> simp [hi0]
    · simp [hij]
  have hDiag : Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then lam + q else lam) * Dinv = 1 := by
    ext i j
    simp only [Dinv, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply, Matrix.one_apply]
    by_cases hij : i = j
    · subst hij
      by_cases hi0 : i = 0
      · simp only [hi0, ↓reduceIte]; field_simp [(by linarith : lam + q ≠ 0)]
      · simp only [hi0, ↓reduceIte]; field_simp [hLam.ne']
    · simp [hij]
  rw [hS]
  calc
    (Qᵀ * Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then lam + q else lam) * Q) *
        (Qᵀ * Dinv * Q)
        = Qᵀ * Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then lam + q else lam) *
          (Q * Qᵀ) * Dinv * Q := by simp only [Matrix.mul_assoc]
    _ = Qᵀ * (Matrix.diagonal (fun i : Fin (2 ^ k) ↦ if i = 0 then lam + q else lam) * Dinv) * Q := by
          rw [hOrth.2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = Qᵀ * Q := by rw [hDiag, Matrix.mul_one]
    _ = 1 := hOrth.1

/-- Exact closed-form reverse inversion for any `m`-stage invertible butterfly factorization:
if each stage satisfies `F_j * Fi_j = 1`, then `(∏ F_j) * (∏_rev Fi_j) = 1`. -/
theorem but_inv {d : Type*} [Fintype d] [DecidableEq d]
    (fs : List (Matrix d d ℝ × Matrix d d ℝ))
    (hInv : ∀ p ∈ fs, p.1 * p.2 = 1) :
    (fs.map Prod.fst).prod * (fs.map Prod.snd).reverse.prod = 1 := by
  induction fs with
  | nil => simp
  | cons p ps ih =>
      have hp : p.1 * p.2 = 1 := hInv p List.mem_cons_self
      have hps : ∀ q ∈ ps, q.1 * q.2 = 1 := fun q hq ↦ hInv q (List.mem_cons_of_mem p hq)
      simp only [List.map_cons, List.prod_cons, List.reverse_cons, List.prod_append,
        List.prod_nil, mul_one]
      calc
        p.1 * (ps.map Prod.fst).prod * ((ps.map Prod.snd).reverse.prod * p.2)
            = p.1 * ((ps.map Prod.fst).prod * (ps.map Prod.snd).reverse.prod) * p.2 := by
              simp only [Matrix.mul_assoc]
        _ = p.1 * p.2 := by rw [ih hps, Matrix.mul_one]
        _ = 1 := hp

/-- Exact determinant factorization of an `m`-stage butterfly: `det (∏ F_j) = ∏ det F_j`,
yielding `O(m)` exact log-determinant evaluation for KL whitening without forming `S`. -/
theorem but_det {d : Type*} [Fintype d] [DecidableEq d] (fs : List (Matrix d d ℝ)) :
    fs.prod.det = (fs.map Matrix.det).prod := by
  induction fs with
  | nil => simp
  | cons A As ih => simp [Matrix.det_mul, ih]

/-- Exact Gaussian KL whitening optimality (`tr(P S Pᵀ) - n - log det(P S Pᵀ) ≥ 0` modewise):
for every `μ > 0`, `μ - 1 - log μ ≥ 0`, with equality iff `μ = 1`. -/
theorem kl_opt {μ : ℝ} (hμ : 0 < μ) :
    0 ≤ μ - 1 - Real.log μ ∧ (μ - 1 - Real.log μ = 0 ↔ μ = 1) := by
  constructor
  · linarith [Real.log_le_sub_one_of_pos hμ]
  · constructor
    · intro hEq
      by_contra hNe
      have hLt : Real.log μ < μ - 1 := Real.log_lt_sub_one_of_pos hμ hNe
      linarith
    · intro h1
      rw [h1, Real.log_one]
      ring

/-! ### 3. Full-Rank Spiked-Bulk Woodbury Deflation and Spectral Phase Transitions -/

/-- Exact full-rank `r`-spike Woodbury inverse: `S = λ I + U Q Uᵀ` has exact full-rank inverse
`λ⁻¹ (I - λ⁻¹ U M Uᵀ)` where `M = (Q⁻¹ + λ⁻¹ Uᵀ U)⁻¹`, acting as exact `λ⁻¹ I` on the
entire orthogonal bulk `ker(Uᵀ)` with zero low-rank truncation. -/
theorem wood_inv {d r : Type*} [Fintype d] [Fintype r] [DecidableEq d] [DecidableEq r]
    {lam : ℝ} (hLam : lam ≠ 0)
    (U : Matrix d r ℝ) (Q Qi M : Matrix r r ℝ)
    (hQ : Q * Qi = 1)
    (hM : (Qi + (1 / lam) • (Uᵀ * U)) * M = 1) :
    (lam • (1 : Matrix d d ℝ) + U * Q * Uᵀ) *
        ((1 / lam) • ((1 : Matrix d d ℝ) - (1 / lam) • (U * M * Uᵀ))) = 1 := by
  have h1 : (1 / lam) * lam = 1 := one_div_mul_cancel hLam
  have hCore : (Q * Qi + (1 / lam) • (Q * (Uᵀ * U))) * M = Q := by
    calc
      (Q * Qi + (1 / lam) • (Q * (Uᵀ * U))) * M
          = (Q * (Qi + (1 / lam) • (Uᵀ * U))) * M := by rw [Matrix.mul_add, Matrix.mul_smul]
      _ = Q * ((Qi + (1 / lam) • (Uᵀ * U)) * M) := Matrix.mul_assoc _ _ _
      _ = Q := by rw [hM, Matrix.mul_one]
  rw [hQ] at hCore
  have hCancel : M + (1 / lam) • (Q * (Uᵀ * U) * M) = Q := by
    simpa [Matrix.add_mul, Matrix.one_mul, Matrix.smul_mul] using hCore
  calc
    (lam • (1 : Matrix d d ℝ) + U * Q * Uᵀ) *
        ((1 / lam) • ((1 : Matrix d d ℝ) - (1 / lam) • (U * M * Uᵀ)))
        = (1 : Matrix d d ℝ) - (1 / lam) • (U * M * Uᵀ) +
          (1 / lam) • (U * Q * Uᵀ) -
          (1 / lam) • ((1 / lam) • (U * Q * Uᵀ * (U * M * Uᵀ))) := by
            rw [Matrix.mul_smul, Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub,
              Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_smul, Matrix.smul_mul,
              Matrix.one_mul, Matrix.mul_one, smul_add, smul_sub, smul_sub,
              smul_smul, h1, one_smul, smul_smul, smul_smul, Matrix.one_mul,
              show 1 / lam * (1 / lam) * lam = 1 / lam by rw [mul_assoc, h1, mul_one]]
            abel
    _ = (1 : Matrix d d ℝ) +
          (1 / lam) • (U * (Q - (M + (1 / lam) • (Q * (Uᵀ * U) * M))) * Uᵀ) := by
            have hMid :
                U * (Q - (M + (1 / lam) • (Q * (Uᵀ * U) * M))) * Uᵀ =
                  U * Q * Uᵀ - U * M * Uᵀ - (1 / lam) • (U * Q * Uᵀ * (U * M * Uᵀ)) := by
              rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add, Matrix.add_mul,
                Matrix.mul_smul, Matrix.smul_mul]
              have hAssoc : U * (Q * (Uᵀ * U) * M) * Uᵀ = U * Q * Uᵀ * (U * M * Uᵀ) := by
                simp only [Matrix.mul_assoc]
              rw [hAssoc]
              abel
            rw [hMid, smul_sub, smul_sub]
            abel
    _ = 1 := by rw [hCancel, sub_self, Matrix.mul_zero, Matrix.zero_mul, smul_zero, add_zero]

/-- Exact orthonormal-basis full-rank Woodbury inverse: when `Uᵀ U = I_r` and
`(λ I_r + C) K = I_r`, the operator `λ⁻¹ I_d - U (λ⁻¹ I_r - K) Uᵀ` is the exact
full-rank inverse of `λ I_d + U C Uᵀ`, acting as `λ⁻¹ I` on `ker(Uᵀ)` with zero
low-rank truncation and `O(r d)` application cost. -/
theorem wood_orth {d r : Type*} [Fintype d] [Fintype r] [DecidableEq d] [DecidableEq r]
    {lam : ℝ} (hLam : lam ≠ 0)
    (U : Matrix d r ℝ) (C K : Matrix r r ℝ)
    (hU : Uᵀ * U = 1)
    (hK : (lam • (1 : Matrix r r ℝ) + C) * K = 1) :
    (lam • (1 : Matrix d d ℝ) + U * C * Uᵀ) *
        ((1 / lam) • (1 : Matrix d d ℝ) - U * ((1 / lam) • (1 : Matrix r r ℝ) - K) * Uᵀ) = 1 := by
  have h1 : lam * (1 / lam) = 1 := mul_one_div_cancel hLam
  have hMid : (lam • (1 : Matrix r r ℝ) + C) * ((1 / lam) • (1 : Matrix r r ℝ) - K) =
      (1 / lam) • C := by
    rw [Matrix.mul_sub, hK, Matrix.add_mul, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
      smul_smul, h1, one_smul, Matrix.mul_smul, Matrix.mul_one]
    abel
  have hProd : (lam • (1 : Matrix d d ℝ) + U * C * Uᵀ) *
      (U * ((1 / lam) • (1 : Matrix r r ℝ) - K) * Uᵀ) = (1 / lam) • (U * C * Uᵀ) := by
    rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul]
    have hAssoc : U * C * Uᵀ * (U * ((1 / lam) • (1 : Matrix r r ℝ) - K) * Uᵀ) =
        U * (C * (Uᵀ * U) * ((1 / lam) • (1 : Matrix r r ℝ) - K)) * Uᵀ := by
      simp only [Matrix.mul_assoc]
    rw [hAssoc, hU, Matrix.mul_one]
    have hFactor : lam • (U * ((1 / lam) • (1 : Matrix r r ℝ) - K) * Uᵀ) +
        U * (C * ((1 / lam) • (1 : Matrix r r ℝ) - K)) * Uᵀ =
        U * ((lam • (1 : Matrix r r ℝ) + C) * ((1 / lam) • (1 : Matrix r r ℝ) - K)) * Uᵀ := by
      rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_add, Matrix.add_mul,
        Matrix.mul_smul, Matrix.smul_mul]
    rw [hFactor, hMid, Matrix.mul_smul, Matrix.smul_mul]
  rw [Matrix.mul_sub, hProd, Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul,
    Matrix.mul_smul, Matrix.mul_one, smul_smul, h1, one_smul]
  abel

/-- Exact full-rank inverse for the `[FTU23]` tail-floored Nyström operator: when `Uᵀ U = I_r`,
`(λ I_r + C) K = I_r`, and tail floor `τ ≠ 0`, the operator `τ⁻¹ I_d - U (τ⁻¹ I_r - K) Uᵀ` is the
exact inverse of `τ I_d + U ((λ - τ) I_r + C) Uᵀ` (which equals `λ I + C` on `range(U)` and `τ I`
on `ker(Uᵀ)`), eliminating unfloored `σ_r / λ` tail amplification at zero extra matrix cost. -/
theorem wood_tail {d r : Type*} [Fintype d] [Fintype r] [DecidableEq d] [DecidableEq r]
    {lam tau : ℝ} (hTau : tau ≠ 0)
    (U : Matrix d r ℝ) (C K : Matrix r r ℝ)
    (hU : Uᵀ * U = 1)
    (hK : (lam • (1 : Matrix r r ℝ) + C) * K = 1) :
    (tau • (1 : Matrix d d ℝ) + U * ((lam - tau) • (1 : Matrix r r ℝ) + C) * Uᵀ) *
        ((1 / tau) • (1 : Matrix d d ℝ) - U * ((1 / tau) • (1 : Matrix r r ℝ) - K) * Uᵀ) = 1 := by
  have hSplit : (tau • (1 : Matrix r r ℝ) + ((lam - tau) • (1 : Matrix r r ℝ) + C)) * K = 1 := by
    have hEq : tau • (1 : Matrix r r ℝ) + ((lam - tau) • (1 : Matrix r r ℝ) + C) =
        lam • (1 : Matrix r r ℝ) + C := by
      rw [← add_assoc, ← add_smul, add_sub_cancel]
    rw [hEq, hK]
  exact wood_orth hTau U ((lam - tau) • (1 : Matrix r r ℝ) + C) K hU hSplit

/-- Exact `[FTU23]` tail-floored Nyström spectral sandwich: for any valid bulk floor
`0 ≤ σ_tail ≤ σ_r` with `τ = λ + σ_tail`, whitening top-`r` modes by `(λ + σ_i)⁻¹` and tail
modes `i ≥ r` (`0 ≤ σ_i ≤ σ_r`) by `τ⁻¹` gives exact `1` on top-`r` modes and
`λ / τ ≤ w_i (λ + σ_i) ≤ (λ + σ_r) / τ` on every tail mode; at `σ_tail = σ_r`, every tail mode
lies in `[λ / (λ + σ_r), 1]` with zero tail amplification. -/
theorem ftu_cond (σ : ℕ → ℝ) (r : ℕ) {lam σ_tail : ℝ}
    (hLam : 0 < lam) (hFloor0 : 0 ≤ σ_tail)
    (hNonneg : ∀ i, 0 ≤ σ i) (hTail : ∀ i, r ≤ i → σ i ≤ σ r) :
    let tau : ℝ := lam + σ_tail
    let w : ℕ → ℝ := fun i ↦ if i < r then 1 / (lam + σ i) else 1 / tau
    (∀ i, i < r → w i * (lam + σ i) = 1) ∧
      (∀ i, r ≤ i → lam / tau ≤ w i * (lam + σ i) ∧ w i * (lam + σ i) ≤ (lam + σ r) / tau) := by
  intro tau w
  have hTauPos : 0 < tau := by dsimp only [tau]; linarith
  constructor
  · intro i hi
    simp only [w, hi, ↓reduceIte]
    have hPos : 0 < lam + σ i := by linarith [hNonneg i]
    exact one_div_mul_cancel hPos.ne'
  · intro i hi
    have hNot : ¬ i < r := Nat.not_lt.mpr hi
    simp only [w, hNot, ↓reduceIte]
    have hEq : (1 / tau) * (lam + σ i) = (lam + σ i) / tau := one_div_mul_eq_div tau (lam + σ i)
    rw [hEq]
    constructor
    · exact div_le_div_of_nonneg_right (by linarith [hNonneg i]) hTauPos.le
    · exact div_le_div_of_nonneg_right (by linarith [hTail i hi]) hTauPos.le

/-- Exact GPU-computable Gershgorin/Frobenius floor validity (`[FTU23]` + `spd_bound`):
for `λ > 0`, `σ_min ≥ 0`, and any spectral upper bound `U_inv ≥ (λ + σ_min)⁻¹` on
`(λ I_r + C)⁻¹` (such as `min(‖P⁻¹‖_∞, ‖P⁻¹‖_F)`), setting `τ⁻¹ = min(λ⁻¹, U_inv)` satisfies
`(λ + σ_min)⁻¹ ≤ τ⁻¹ ≤ λ⁻¹` and `τ⁻¹ > 0`, guaranteeing `M = τ⁻¹ I_r - (λ I_r + C)⁻¹ ⪰ 0`
and strict SPD tail-floored preconditioning with zero eigendecomposition. -/
theorem ftu_bound {lam σ_min u_inv : ℝ}
    (hLam : 0 < lam) (hSig : 0 ≤ σ_min) (hUpper : 1 / (lam + σ_min) ≤ u_inv) :
    let tau_inv : ℝ := min (1 / lam) u_inv
    0 < tau_inv ∧ 1 / (lam + σ_min) ≤ tau_inv ∧ tau_inv ≤ 1 / lam := by
  intro tau_inv
  have hDenPos : 0 < lam + σ_min := by linarith
  have hMinPos : 0 < 1 / (lam + σ_min) := one_div_pos.mpr hDenPos
  have hLeLam : 1 / (lam + σ_min) ≤ 1 / lam :=
    one_div_le_one_div_of_le hLam (by linarith)
  have hGe : 1 / (lam + σ_min) ≤ tau_inv := le_min hLeLam hUpper
  exact ⟨lt_of_lt_of_le hMinPos hGe, hGe, min_le_left _ _⟩

/-- Exact preconditioned condition-number bound of full-rank `r`-spike deflation:
exact whitening on the top `r` modes plus bulk scaling `λ⁻¹` on modes `i ≥ r` yields
`μ_i = 1` for `i < r` and `1 ≤ μ_i ≤ 1 + σ_r / λ` for all `i ≥ r`. -/
theorem spike_cond (σ : ℕ → ℝ) (r : ℕ) {lam : ℝ} (hLam : 0 < lam)
    (hNonneg : ∀ i, 0 ≤ σ i) (hTail : ∀ i, r ≤ i → σ i ≤ σ r) :
    let w : ℕ → ℝ := fun i ↦ if i < r then 1 / (lam + σ i) else 1 / lam
    (∀ i, i < r → w i * (lam + σ i) = 1) ∧
      (∀ i, r ≤ i → 1 ≤ w i * (lam + σ i) ∧ w i * (lam + σ i) ≤ 1 + σ r / lam) := by
  intro w
  constructor
  · intro i hi
    simp only [w, hi, ↓reduceIte]
    have hPos : 0 < lam + σ i := by linarith [hNonneg i]
    exact one_div_mul_cancel hPos.ne'
  · intro i hi
    have hNot : ¬ i < r := Nat.not_lt.mpr hi
    simp only [w, hNot, ↓reduceIte]
    have hEq : (1 / lam) * (lam + σ i) = 1 + σ i / lam := by
      field_simp [hLam.ne']
    rw [hEq]
    constructor
    · have h0 : 0 ≤ σ i / lam := div_nonneg (hNonneg i) hLam.le
      linarith
    · have hLe : σ i / lam ≤ σ r / lam := div_le_div_of_nonneg_right (hTail i hi) hLam.le
      linarith

/-- Geometric-spectrum logarithmic-rank theorem: if `σ_r ≤ C ρ^r` (`0 < ρ < 1`), then
`r ≥ log(C / λ) / log(1 / ρ)` (`O(log(1/λ))`) suffices to collapse the preconditioned condition
number to `1 + σ_r / λ ≤ 2`. -/
theorem geo_rank {C ρ lam σr : ℝ} {r : ℕ}
    (hC : 0 < C) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hLam : 0 < lam)
    (hDecay : σr ≤ C * ρ ^ r)
    (hLog : Real.log (C / lam) / Real.log (1 / ρ) ≤ (r : ℝ)) :
    1 + σr / lam ≤ 2 := by
  have hInvGt : 1 < 1 / ρ := (one_lt_div hρ0).mpr hρ1
  have hLogPos : 0 < Real.log (1 / ρ) := Real.log_pos hInvGt
  have hMul : Real.log (C / lam) ≤ (r : ℝ) * Real.log (1 / ρ) :=
    (div_le_iff₀ hLogPos).mp hLog
  have hExp : C / lam ≤ (1 / ρ) ^ r := by
    have h1 : Real.log (C / lam) ≤ Real.log ((1 / ρ) ^ r) := by
      rw [Real.log_pow]
      exact hMul
    have hExpLe := Real.exp_le_exp.mpr h1
    rw [Real.exp_log (div_pos hC hLam), Real.exp_log (pow_pos (div_pos one_pos hρ0) r)] at hExpLe
    exact hExpLe
  have hPow : C * ρ ^ r ≤ lam := by
    have hPos : 0 < ρ ^ r := pow_pos hρ0 r
    have h1 : C / lam * ρ ^ r ≤ 1 := by
      calc C / lam * ρ ^ r ≤ (1 / ρ) ^ r * ρ ^ r := mul_le_mul_of_nonneg_right hExp hPos.le
        _ = (1 / ρ * ρ) ^ r := (mul_pow _ _ _).symm
        _ = 1 ^ r := by rw [one_div_mul_cancel hρ0.ne']
        _ = 1 := one_pow r
    have h2 : C * ρ ^ r / lam ≤ 1 := by
      simpa [div_mul_eq_mul_div] using h1
    exact (div_le_one hLam).mp h2
  have hDiv : σr / lam ≤ 1 := (div_le_one hLam).mpr (hDecay.trans hPow)
  linarith

/-- Exact Zipf power-law phase transition (`arXiv:2603.26554`): for `σ_r = C / (r + 1)^α`,
the `O(1)` condition-number gate `1 + σ_r / λ ≤ 2` holds IF AND ONLY IF `C / λ ≤ (r + 1)^α`. -/
theorem zipf_rank {C α lam : ℝ} (r : ℕ) (hLam : 0 < lam) :
    1 + (C / ((r : ℝ) + 1) ^ α) / lam ≤ 2 ↔ C / lam ≤ ((r : ℝ) + 1) ^ α := by
  have hBase : (0 : ℝ) < (r : ℝ) + 1 := by positivity
  have hPow : (0 : ℝ) < ((r : ℝ) + 1) ^ α := Real.rpow_pos_of_pos hBase α
  constructor
  · intro h
    have h1 : C / ((r : ℝ) + 1) ^ α / lam ≤ 1 := by linarith
    have h2 : C / ((r : ℝ) + 1) ^ α ≤ lam := (div_le_one hLam).mp h1
    have h3 : C ≤ lam * ((r : ℝ) + 1) ^ α := (div_le_iff₀ hPow).mp h2
    exact (div_le_iff₀ hLam).mpr (by linarith)
  · intro h
    have h1 : C ≤ ((r : ℝ) + 1) ^ α * lam := (div_le_iff₀ hLam).mp h
    have h2 : C / ((r : ℝ) + 1) ^ α ≤ lam := (div_le_iff₀ hPow).mpr (by linarith)
    have h3 : C / ((r : ℝ) + 1) ^ α / lam ≤ 1 := (div_le_one hLam).mpr h2
    linarith

/-! ### 4. Shared-Ridge Preconditioning and Monotone SPD Congruence Whitening (`[Li24]`) -/

/-- Exact dimension-free, spectrum-free shared-ridge preconditioning bound:
for any eigenvalue `σ ≥ 0` and ridges `0 < λ₁ ≤ λ₂`, preconditioning `(G + λ₁ I)` with
`(G + λ₂ I)⁻¹` sandwiches every eigenvalue in `[λ₁ / λ₂, 1]`, bounding the condition number
by `λ₂ / λ₁` uniformly across all widths and flat or spiked spectra. -/
theorem shared_cond {σ lam1 lam2 : ℝ} (hσ : 0 ≤ σ) (h1 : 0 < lam1) (h12 : lam1 ≤ lam2) :
    lam1 / lam2 ≤ (σ + lam1) / (σ + lam2) ∧ (σ + lam1) / (σ + lam2) ≤ 1 := by
  have h2 : 0 < lam2 := lt_of_lt_of_le h1 h12
  have hDen : 0 < σ + lam2 := by linarith
  constructor
  · rw [div_le_div_iff₀ h2 hDen]
    nlinarith
  · exact (div_le_one hDen).mpr (by linarith)

private theorem stepRange {u U : ℝ} (hu : 0 < u) (hU : u ≤ U) (c : ℝ) (hc : 0 < c) :
    let eta := 1 / (c * max 1 U)
    let m := 1 - eta * (u - 1)
    1 - 1 / c ≤ m ∧ m ≤ 1 + 1 / c := by
  intro eta m
  have hMax : 1 ≤ max 1 U := le_max_left 1 U
  have hPos : 0 < max 1 U := zero_lt_one.trans_le hMax
  have he : 0 < eta := div_pos zero_lt_one (mul_pos hc hPos)
  have scale : eta * max 1 U = 1 / c := by
    dsimp only [eta]
    field_simp [hPos.ne', hc.ne']
  have hu' : eta * u ≤ 1 / c :=
    (mul_le_mul_of_nonneg_left (le_trans hU (le_max_right 1 U)) he.le).trans scale.le
  have he' : eta ≤ 1 / c := calc
    eta = eta * 1 := (mul_one _).symm
    _ ≤ eta * max 1 U := mul_le_mul_of_nonneg_left hMax he.le
    _ = 1 / c := scale
  dsimp only [m]
  constructor
  · linarith only [hu', he]
  · linarith only [he', mul_pos he hu]

/-- Exact SPD-preserving congruence step multiplier (`[Li24]`, eq. `update_quad2`) with
Gershgorin upper bound `U ≥ u`: `m = 1 - (u - 1) / (4 max(1, U)) ∈ [3/4, 5/4]`, guaranteeing
strict positive definiteness of `M P M` on every positive mode `u > 0`. -/
theorem cong_spd {u U : ℝ} (hu : 0 < u) (hU : u ≤ U) :
    let eta : ℝ := 1 / (4 * max 1 U)
    let m : ℝ := 1 - eta * (u - 1)
    (3 / 4 : ℝ) ≤ m ∧ m ≤ 5 / 4 := by
  intro eta m
  rw [show (3 / 4 : ℝ) = 1 - 1 / 4 by norm_num,
      show (5 / 4 : ℝ) = 1 + 1 / 4 by norm_num]
  exact stepRange hu hU 4 (by norm_num)

/-- Global monotone non-overshooting convergence from below (`0 < u ≤ 1`) under the
Gershgorin-bounded SPD congruence update `u' = u (1 - eta (u - 1))⁴`: for every `0 < eta ≤ 1/4`,
`u ≤ u' ≤ 1` (strictly increasing when `u < 1`, never overshooting `1`). -/
theorem cong_below {u eta : ℝ} (hu0 : 0 < u) (hu1 : u ≤ 1) (hEta0 : 0 < eta) (hEta : eta ≤ 1 / 4) :
    u ≤ u * (1 - eta * (u - 1)) ^ 4 ∧ u * (1 - eta * (u - 1)) ^ 4 ≤ 1 := by
  set t : ℝ := 1 - u
  have ht0 : 0 ≤ t := by linarith
  have hBaseGe1 : 1 ≤ 1 - eta * (u - 1) := by
    have : 0 ≤ eta * t := mul_nonneg hEta0.le ht0
    have hEq : 1 - eta * (u - 1) = 1 + eta * t := by dsimp [t]; ring
    linarith
  constructor
  · have hPow1 : (1 : ℝ) ≤ (1 - eta * (u - 1)) ^ 4 := one_le_pow₀ hBaseGe1
    nlinarith
  · have hStep : 1 - eta * (u - 1) ≤ 1 + t / 4 := by
      have hEq : 1 - eta * (u - 1) = 1 + eta * t := by dsimp [t]; ring
      nlinarith
    have hPowLe : (1 - eta * (u - 1)) ^ 4 ≤ (1 + t / 4) ^ 4 :=
      pow_le_pow_left₀ (by linarith) hStep 4
    have hUpper : u * (1 + t / 4) ^ 4 ≤ 1 := by
      have hId : 1 - u * (1 + t / 4) ^ 4 =
          t ^ 2 * (160 + 80 * t + 15 * t ^ 2 + t ^ 3) / 256 := by
        dsimp [t]; ring
      have hNum : 0 ≤ t ^ 2 * (160 + 80 * t + 15 * t ^ 2 + t ^ 3) / 256 := by positivity
      linarith
    have hMul : u * (1 - eta * (u - 1)) ^ 4 ≤ u * (1 + t / 4) ^ 4 :=
      mul_le_mul_of_nonneg_left hPowLe hu0.le
    linarith

/-- Global monotone non-undershooting convergence from above (`1 ≤ u ≤ U`) under the
Gershgorin-bounded SPD congruence update `u' = u (1 - eta (u - 1))⁴`: for `eta = 1 / (4 max(1, U))`,
`1 ≤ u' ≤ u` (strictly decreasing when `u > 1`, never undershooting `1`). -/
theorem cong_above {u U : ℝ} (hu1 : 1 ≤ u) (hU : u ≤ U) :
    let eta : ℝ := 1 / (4 * max 1 U)
    1 ≤ u * (1 - eta * (u - 1)) ^ 4 ∧ u * (1 - eta * (u - 1)) ^ 4 ≤ u := by
  intro eta
  have hMax1 : 1 ≤ max 1 U := le_max_left 1 U
  have hMaxU : u ≤ max 1 U := le_trans hU (le_max_right 1 U)
  have huPos : 0 < u := by linarith
  have hMaxPos : 0 < max 1 U := by linarith
  have hEtaPos : 0 < eta := by dsimp [eta]; positivity
  have hEtaLe : eta ≤ 1 / (4 * u) := by
    dsimp [eta]
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    linarith
  have hBaseLe1 : 1 - eta * (u - 1) ≤ 1 := by
    have : 0 ≤ eta * (u - 1) := mul_nonneg hEtaPos.le (by linarith)
    linarith
  have hBaseGe : 3 / 4 + 1 / (4 * u) ≤ 1 - eta * (u - 1) := by
    have hMul : eta * (u - 1) ≤ (1 / (4 * u)) * (u - 1) :=
      mul_le_mul_of_nonneg_right hEtaLe (by linarith)
    have hId : 1 - (1 / (4 * u)) * (u - 1) = 3 / 4 + 1 / (4 * u) := by
      field_simp [huPos.ne']; ring
    linarith
  have hLoPos : 0 ≤ 3 / 4 + 1 / (4 * u) := by positivity
  constructor
  · have hPowGe : (3 / 4 + 1 / (4 * u)) ^ 4 ≤ (1 - eta * (u - 1)) ^ 4 :=
      pow_le_pow_left₀ hLoPos hBaseGe 4
    have hPoly : 1 ≤ u * (3 / 4 + 1 / (4 * u)) ^ 4 := by
      have hId : u * (3 / 4 + 1 / (4 * u)) ^ 4 - 1 =
          (u - 1) ^ 2 * (81 * u ^ 2 + 14 * u + 1) / (256 * u ^ 3) := by
        field_simp [huPos.ne']; ring
      have hNonneg : 0 ≤ (u - 1) ^ 2 * (81 * u ^ 2 + 14 * u + 1) / (256 * u ^ 3) := by positivity
      linarith
    have hMul : u * (3 / 4 + 1 / (4 * u)) ^ 4 ≤ u * (1 - eta * (u - 1)) ^ 4 :=
      mul_le_mul_of_nonneg_left hPowGe huPos.le
    linarith
  · have hPowLe1 : (1 - eta * (u - 1)) ^ 4 ≤ 1 := by
      have hNonneg : 0 ≤ 1 - eta * (u - 1) := le_trans hLoPos hBaseGe
      calc (1 - eta * (u - 1)) ^ 4 ≤ 1 ^ 4 := pow_le_pow_left₀ hNonneg hBaseLe1 4
        _ = 1 := one_pow 4
    nlinarith

/-- Exact local quadratic convergence identity for the SPD congruence step at `eta = 1/4`:
`(1 + δ) (1 - δ / 4)⁴ - 1 = (-5/8) δ² + (5/16) δ³ - (15/256) δ⁴ + (1/256) δ⁵`
(linear error term cancels identically). -/
theorem cong_quad (δ : ℝ) :
    (1 + δ) * (1 - (1 / 4 : ℝ) * δ) ^ 4 - 1 =
      -(5 / 8 : ℝ) * δ ^ 2 + (5 / 16 : ℝ) * δ ^ 3 - (15 / 256 : ℝ) * δ ^ 4 +
        (1 / 256 : ℝ) * δ ^ 5 := by
  ring

/-- Left-Lie congruence (`[Li24]`, `Q' = M Q`, `A' = M A M` with `eta = 1 / (2 max(1, U))`):
strict positivity of the update multiplier `m = 1 - eta (u - 1) ∈ [1/2, 3/2]`, keeping
`Q ∈ GL^+(d, ℝ)` unconditionally. -/
theorem lie_spd {u U : ℝ} (hu : 0 < u) (hU : u ≤ U) :
    let eta : ℝ := 1 / (2 * max 1 U)
    let m : ℝ := 1 - eta * (u - 1)
    (1 / 2 : ℝ) ≤ m ∧ m ≤ 3 / 2 := by
  intro eta m
  rw [show (1 / 2 : ℝ) = 1 - 1 / 2 by norm_num,
      show (3 / 2 : ℝ) = 1 + 1 / 2 by norm_num]
  exact stepRange hu hU 2 (by norm_num)

/-- Global monotone non-overshooting convergence from below (`0 < u ≤ 1`) for the left-Lie
congruence `u' = u (1 - eta (u - 1))²` with `0 < eta ≤ 1/2`. -/
theorem lie_below {u eta : ℝ} (hu0 : 0 < u) (hu1 : u ≤ 1) (hEta0 : 0 < eta) (hEta : eta ≤ 1 / 2) :
    u ≤ u * (1 - eta * (u - 1)) ^ 2 ∧ u * (1 - eta * (u - 1)) ^ 2 ≤ 1 := by
  set t : ℝ := 1 - u
  have ht0 : 0 ≤ t := by linarith
  have hEq : 1 - eta * (u - 1) = 1 + eta * t := by dsimp [t]; ring
  have hBaseGe1 : 1 ≤ 1 - eta * (u - 1) := by
    have : 0 ≤ eta * t := mul_nonneg hEta0.le ht0
    linarith
  constructor
  · have hPow1 : (1 : ℝ) ≤ (1 - eta * (u - 1)) ^ 2 := one_le_pow₀ hBaseGe1
    nlinarith
  · have hStep : 1 - eta * (u - 1) ≤ 1 + t / 2 := by nlinarith
    have hPowLe : (1 - eta * (u - 1)) ^ 2 ≤ (1 + t / 2) ^ 2 :=
      pow_le_pow_left₀ (by linarith) hStep 2
    have hUpper : u * (1 + t / 2) ^ 2 ≤ 1 := by
      have hId : 1 - u * (1 + t / 2) ^ 2 = t ^ 2 * (3 + t) / 4 := by dsimp [t]; ring
      have hNum : 0 ≤ t ^ 2 * (3 + t) / 4 := by positivity
      linarith
    have hMul : u * (1 - eta * (u - 1)) ^ 2 ≤ u * (1 + t / 2) ^ 2 :=
      mul_le_mul_of_nonneg_left hPowLe hu0.le
    linarith

/-- Global monotone non-undershooting convergence from above (`1 ≤ u ≤ U`) for the left-Lie
congruence `u' = u (1 - eta (u - 1))²` with `eta = 1 / (2 max(1, U))`. -/
theorem lie_above {u U : ℝ} (hu1 : 1 ≤ u) (hU : u ≤ U) :
    let eta : ℝ := 1 / (2 * max 1 U)
    1 ≤ u * (1 - eta * (u - 1)) ^ 2 ∧ u * (1 - eta * (u - 1)) ^ 2 ≤ u := by
  intro eta
  have hMax1 : 1 ≤ max 1 U := le_max_left 1 U
  have hMaxU : u ≤ max 1 U := le_trans hU (le_max_right 1 U)
  have huPos : 0 < u := by linarith
  have hMaxPos : 0 < max 1 U := by linarith
  have hEtaPos : 0 < eta := by dsimp [eta]; positivity
  have hEtaLe : eta ≤ 1 / (2 * u) := by
    dsimp [eta]
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    linarith
  have hBaseLe1 : 1 - eta * (u - 1) ≤ 1 := by
    have : 0 ≤ eta * (u - 1) := mul_nonneg hEtaPos.le (by linarith)
    linarith
  have hBaseGe : 1 / 2 + 1 / (2 * u) ≤ 1 - eta * (u - 1) := by
    have hMul : eta * (u - 1) ≤ (1 / (2 * u)) * (u - 1) :=
      mul_le_mul_of_nonneg_right hEtaLe (by linarith)
    have hId : 1 - (1 / (2 * u)) * (u - 1) = 1 / 2 + 1 / (2 * u) := by
      field_simp [huPos.ne']; ring
    linarith
  have hLoPos : 0 ≤ 1 / 2 + 1 / (2 * u) := by positivity
  constructor
  · have hPowGe : (1 / 2 + 1 / (2 * u)) ^ 2 ≤ (1 - eta * (u - 1)) ^ 2 :=
      pow_le_pow_left₀ hLoPos hBaseGe 2
    have hPoly : 1 ≤ u * (1 / 2 + 1 / (2 * u)) ^ 2 := by
      have hId : u * (1 / 2 + 1 / (2 * u)) ^ 2 - 1 = (u - 1) ^ 2 / (4 * u) := by
        field_simp [huPos.ne']; ring
      have hNonneg : 0 ≤ (u - 1) ^ 2 / (4 * u) := by positivity
      linarith
    have hMul : u * (1 / 2 + 1 / (2 * u)) ^ 2 ≤ u * (1 - eta * (u - 1)) ^ 2 :=
      mul_le_mul_of_nonneg_left hPowGe huPos.le
    linarith
  · have hPowLe1 : (1 - eta * (u - 1)) ^ 2 ≤ 1 := by
      have hNonneg : 0 ≤ 1 - eta * (u - 1) := le_trans hLoPos hBaseGe
      calc (1 - eta * (u - 1)) ^ 2 ≤ 1 ^ 2 := pow_le_pow_left₀ hNonneg hBaseLe1 2
        _ = 1 := one_pow 2
    nlinarith

/-- Exact quadratic convergence of the left-Lie congruence at `eta = 1/2`:
`(1 + δ) (1 - δ / 2)² - 1 = (-3/4) δ² + (1/4) δ³` (linear error cancels identically). -/
theorem lie_quad (δ : ℝ) :
    (1 + δ) * (1 - (1 / 2 : ℝ) * δ) ^ 2 - 1 = -(3 / 4 : ℝ) * δ ^ 2 + (1 / 4 : ℝ) * δ ^ 3 := by
  ring

/-- Tight SPD spectral upper bound combination: if `u` is bounded above by any three valid
upper bounds `U₁, U₂, U₃` (specifically `‖A‖_∞`, `‖A‖_F`, and `1 + ‖A - I‖_F`), then
`u ≤ min U₁ (min U₂ U₃)`, so `cong_spd` and `cong_above` apply verbatim with zero extra
assumptions. -/
theorem spd_bound {u U₁ U₂ U₃ : ℝ} (h1 : u ≤ U₁) (h2 : u ≤ U₂) (h3 : u ≤ U₃) :
    u ≤ min U₁ (min U₂ U₃) :=
  le_min h1 (le_min h2 h3)

/-! ### 5. Exact Matrix-Free Block Kaczmarz Projection (`[GR15]`) -/

/-- Exact `[GR15]` orthonormalized block Kaczmarz error projection: given any forward linear map
`Y = Q W` with orthonormal block rows `Q * Qᵀ = 1` (produced by fused MGS QR on `X_b = L_b Q_b`
with `Y_tilde = L_b⁻¹ Y_b = Q_b W`), the matrix-free update `B' = B + (Y - Q Bᵀ)ᵀ Q` satisfies
`Wᵀ - B' = (Wᵀ - B) (1 - Qᵀ Q)` identically, with zero `m × m` matrix and zero Cholesky. -/
theorem kacz_proj {b m n : Type*} [Fintype b] [Fintype m] [Fintype n]
    [DecidableEq b] [DecidableEq m] [DecidableEq n]
    (Q : Matrix b m ℝ) (W : Matrix m n ℝ) (B : Matrix n m ℝ) :
    let Y : Matrix b n ℝ := Q * W
    let B' : Matrix n m ℝ := B + (Y - Q * Bᵀ)ᵀ * Q
    Wᵀ - B' = (Wᵀ - B) * (1 - Qᵀ * Q) := by
  intro Y B'
  dsimp only [B', Y]
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
  abel

/-- Exact Pythagorean monotone contraction for `[GR15]` orthonormalized block Kaczmarz:
when `Q * Qᵀ = 1`, the Frobenius error decomposes orthogonally as
`tr((E (1 - Qᵀ Q)) (E (1 - Qᵀ Q))ᵀ) + tr((E Qᵀ) (E Qᵀ)ᵀ) = tr(E Eᵀ)`,
guaranteeing monotone non-overshooting Frobenius descent on every block with zero step-size
or ridge hyperparameters. -/
theorem kacz_pyth {b m n : Type*} [Fintype b] [Fintype m] [Fintype n]
    [DecidableEq b] [DecidableEq m] [DecidableEq n]
    (Q : Matrix b m ℝ) (E : Matrix n m ℝ) (hQ : Q * Qᵀ = 1) :
    let P : Matrix m m ℝ := Qᵀ * Q
    Matrix.trace ((E * (1 - P)) * (E * (1 - P))ᵀ) + Matrix.trace ((E * Qᵀ) * (E * Qᵀ)ᵀ) =
      Matrix.trace (E * Eᵀ) := by
  intro P
  have hPT : Pᵀ = P := by
    dsimp only [P]
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  have hP2 : P * P = P := by
    dsimp only [P]
    calc
      Qᵀ * Q * (Qᵀ * Q) = Qᵀ * (Q * Qᵀ) * Q := by simp only [Matrix.mul_assoc]
      _ = Qᵀ * Q := by rw [hQ, Matrix.mul_one]
  have hIdem : (1 - P) * (1 - P)ᵀ = 1 - P := by
    rw [Matrix.transpose_sub, Matrix.transpose_one, hPT]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_one, hP2]
    abel
  have h1 : (E * (1 - P)) * (E * (1 - P))ᵀ = E * (1 - P) * Eᵀ := by
    rw [Matrix.transpose_mul]
    calc
      E * (1 - P) * ((1 - P)ᵀ * Eᵀ) = E * ((1 - P) * (1 - P)ᵀ) * Eᵀ := by
        simp only [Matrix.mul_assoc]
      _ = E * (1 - P) * Eᵀ := by rw [hIdem]
  have h2 : (E * Qᵀ) * (E * Qᵀ)ᵀ = E * P * Eᵀ := by
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    dsimp only [P]
    simp only [Matrix.mul_assoc]
  rw [h1, h2, ← Matrix.trace_add]
  congr 1
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one]
  abel

/-- Exact `[GR15]` dual-Gram block Kaczmarz error recursion on an `r`-row token block `X`:
for any forward linear map `Y = X W` and any dual Gram inverse approximation `K ∈ ℝ^{r × r}`,
the rank-`r` update `B' = B + (Y - X Bᵀ)ᵀ K X` satisfies
`Wᵀ - B' = (Wᵀ - B) (I_m - Xᵀ K X)` identically, with zero `m × m` covariance matrix. -/
theorem kacz_dual {b m n : Type*} [Fintype b] [Fintype m] [Fintype n]
    [DecidableEq b] [DecidableEq m] [DecidableEq n]
    (X : Matrix b m ℝ) (W : Matrix m n ℝ) (B : Matrix n m ℝ) (K : Matrix b b ℝ) :
    let Y : Matrix b n ℝ := X * W
    let B' : Matrix n m ℝ := B + (Y - X * Bᵀ)ᵀ * K * X
    Wᵀ - B' = (Wᵀ - B) * (1 - Xᵀ * K * X) := by
  intro Y B'
  dsimp only [B', Y]
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
  abel

/-- Unconditional monotone contraction of `[Li24]`-factored Dual Block Kaczmarz (`[GR15]` +
`lie_below`): for any `r`-row block `X` and left-Lie factor `Q` approaching `(X Xᵀ + ε I_r)⁻¹/²`
from below (`‖Xᵀ Qᵀ w‖² ≤ ‖w‖²` for every `w ∈ ℝ^r`, preserved for every step count `k ≥ 1` by
`lie_below`), setting `K = Qᵀ Q` guarantees exact non-overshooting Euclidean error contraction
`‖e - Xᵀ K X e‖² ≤ ‖e‖² - ‖Q X e‖² ≤ ‖e‖²` with zero Cholesky and zero step-size tuning. -/
theorem kacz_contract {b m : Type*} [Fintype b] [Fintype m]
    (X : Matrix b m ℝ) (Q : Matrix b b ℝ) (e : m → ℝ)
    (hBelow : ∀ w : b → ℝ,
      (Xᵀ *ᵥ (Qᵀ *ᵥ w)) ⬝ᵥ (Xᵀ *ᵥ (Qᵀ *ᵥ w)) ≤ w ⬝ᵥ w) :
    let u : b → ℝ := X *ᵥ e
    let w : b → ℝ := Q *ᵥ u
    let e' : m → ℝ := e - Xᵀ *ᵥ (Qᵀ *ᵥ w)
    e' ⬝ᵥ e' ≤ e ⬝ᵥ e - w ⬝ᵥ w ∧ e' ⬝ᵥ e' ≤ e ⬝ᵥ e := by
  intro u w e'
  have hCross : e ⬝ᵥ (Xᵀ *ᵥ (Qᵀ *ᵥ w)) = w ⬝ᵥ w := by
    calc e ⬝ᵥ (Xᵀ *ᵥ (Qᵀ *ᵥ w))
        = (X *ᵥ e) ⬝ᵥ (Qᵀ *ᵥ w) := by rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
      _ = u ⬝ᵥ (Qᵀ *ᵥ w) := rfl
      _ = (Q *ᵥ u) ⬝ᵥ w := by rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
      _ = w ⬝ᵥ w := rfl
  have hExpand : e' ⬝ᵥ e' = e ⬝ᵥ e - 2 * (w ⬝ᵥ w) +
      (Xᵀ *ᵥ (Qᵀ *ᵥ w)) ⬝ᵥ (Xᵀ *ᵥ (Qᵀ *ᵥ w)) := by
    dsimp only [e']
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (Xᵀ *ᵥ (Qᵀ *ᵥ w)) e, hCross]
    ring
  have hStep : e' ⬝ᵥ e' ≤ e ⬝ᵥ e - w ⬝ᵥ w := by
    linarith [hExpand, hBelow w]
  have hWNonneg : 0 ≤ w ⬝ᵥ w := by
    unfold dotProduct
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (w i)
  exact ⟨hStep, by linarith⟩

/-- Exact `P`-whitened Kalman/Kaczmarz error recursion on an `r`-row token block `X`:
for any forward linear map `Y = X W`, prior metric `P ∈ ℝ^{m × m}`, and dual inverse approximation
`K ∈ ℝ^{r × r}`, the update `B' = B + (Y - X Bᵀ)ᵀ K X P` satisfies
`Wᵀ - B' = (Wᵀ - B) (I_m - Xᵀ K X P)` identically. -/
theorem kalman_proj {b m n : Type*} [Fintype b] [Fintype m] [Fintype n]
    [DecidableEq b] [DecidableEq m] [DecidableEq n]
    (X : Matrix b m ℝ) (W : Matrix m n ℝ) (B : Matrix n m ℝ) (K : Matrix b b ℝ)
    (P : Matrix m m ℝ) :
    let Y : Matrix b n ℝ := X * W
    let B' : Matrix n m ℝ := B + (Y - X * Bᵀ)ᵀ * K * X * P
    Wᵀ - B' = (Wᵀ - B) * (1 - Xᵀ * K * X * P) := by
  intro Y B'
  dsimp only [B', Y]
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
  abel

/-- Unconditional Mahalanobis (`P⁻¹`-energy) contraction of `[Li24]`-factored `P`-whitened
Kalman/Kaczmarz (`[GR15]` + `lie_below`): for any PSD factor `P = Fᵀ F` (`F ∈ ℝ^{m × m}`),
error `e = Fᵀ v` (so `‖v‖² = eᵀ P⁻¹ e` when `P ≻ 0`), and left-Lie factor `Q` approaching
`(X P Xᵀ + ε I_r)⁻¹/²` from below (`‖(X Fᵀ)ᵀ Qᵀ w‖² ≤ ‖w‖²` for every `w ∈ ℝ^r`, preserved for
every `[Li24]` step count `k ≥ 1` by `lie_below`), setting `K = Qᵀ Q` guarantees that
`e' = e - P Xᵀ K X e` equals `Fᵀ v'` with strict `P⁻¹`-energy descent
`‖v'‖² ≤ ‖v‖² - ‖Q X e‖² ≤ ‖v‖²` and zero Cholesky or step-size tuning. -/
theorem kalman_contract {b m : Type*} [Fintype b] [Fintype m]
    (X : Matrix b m ℝ) (F : Matrix m m ℝ) (Q : Matrix b b ℝ) (v : m → ℝ)
    (hBelow : ∀ w : b → ℝ,
      ((X * Fᵀ)ᵀ *ᵥ (Qᵀ *ᵥ w)) ⬝ᵥ ((X * Fᵀ)ᵀ *ᵥ (Qᵀ *ᵥ w)) ≤ w ⬝ᵥ w) :
    let e : m → ℝ := Fᵀ *ᵥ v
    let w : b → ℝ := Q *ᵥ (X *ᵥ e)
    let e' : m → ℝ := e - (Fᵀ * F) *ᵥ (Xᵀ *ᵥ (Qᵀ *ᵥ w))
    let v' : m → ℝ := v - (X * Fᵀ)ᵀ *ᵥ (Qᵀ *ᵥ w)
    e' = Fᵀ *ᵥ v' ∧ v' ⬝ᵥ v' ≤ v ⬝ᵥ v - w ⬝ᵥ w ∧ v' ⬝ᵥ v' ≤ v ⬝ᵥ v := by
  intro e w e' v'
  have hw : w = Q *ᵥ ((X * Fᵀ) *ᵥ v) := by
    dsimp only [w, e]
    simp only [Matrix.mulVec_mulVec]
  have hMap : e' = Fᵀ *ᵥ v' := by
    dsimp only [e', v', e]
    simp only [Matrix.mulVec_sub, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.mulVec_mulVec, Matrix.mul_assoc]
  have hStep := kacz_contract (X * Fᵀ) Q v hBelow
  refine ⟨hMap, ?_, ?_⟩
  · simpa only [v', hw] using hStep.1
  · simpa only [v', hw] using hStep.2

/-! ### 6. Exact Matrix-Free CGLS (`[HS52]`) & Adaptive Block Kaczmarz (`[Nec19]`) -/

/-- Exact `[HS52]` CGLS residual contraction and orthogonality: for any residual `r ∈ ℝ^T`,
search image `u = X p ∈ ℝ^T` with `u ⬝ᵥ u > 0`, and step `α = (r ⬝ᵥ u) / (u ⬝ᵥ u)` (which
equals `‖g‖² / ‖u‖²` when `r ⬝ᵥ u = g ⬝ᵥ p = ‖g‖²`), the updated residual `r' = r - α • u`
satisfies exact orthogonality `r' ⬝ᵥ u = 0` and exact Pythagorean norm drop
`r' ⬝ᵥ r' = r ⬝ᵥ r - (r ⬝ᵥ u)² / (u ⬝ᵥ u) ≤ r ⬝ᵥ r`. -/
theorem cgls_step {t : Type*} [Fintype t] (r u : t → ℝ) (hu : 0 < u ⬝ᵥ u) :
    let α : ℝ := (r ⬝ᵥ u) / (u ⬝ᵥ u)
    let r' : t → ℝ := r - α • u
    r' ⬝ᵥ u = 0 ∧ r' ⬝ᵥ r' = r ⬝ᵥ r - (r ⬝ᵥ u) ^ 2 / (u ⬝ᵥ u) ∧ r' ⬝ᵥ r' ≤ r ⬝ᵥ r := by
  intro α r'
  have hOrth : r' ⬝ᵥ u = 0 := by
    dsimp only [r', α]
    rw [sub_dotProduct, smul_dotProduct, smul_eq_mul, div_mul_cancel₀ _ hu.ne', sub_self]
  have hDrop : r' ⬝ᵥ r' = r ⬝ᵥ r - (r ⬝ᵥ u) ^ 2 / (u ⬝ᵥ u) := by
    dsimp only [r', α]
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
      dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
      dotProduct_comm u r]
    field_simp [hu.ne']
    ring
  have hLe : r' ⬝ᵥ r' ≤ r ⬝ᵥ r := by
    rw [hDrop]
    have hNonneg : 0 ≤ (r ⬝ᵥ u) ^ 2 / (u ⬝ᵥ u) := div_nonneg (sq_nonneg _) hu.le
    linarith
  exact ⟨hOrth, hDrop, hLe⟩

/-- Exact `[Nec19]` Theorem 2 adaptive parallel block Kaczmarz contraction: for a consistent
row-normalized system `X w = y` with error `e = w - b`, residual `r = X e`, normal gradient
`g = Xᵀ r`, and adaptive step `α = (r ⬝ᵥ r) / (g ⬝ᵥ g)` (`δ = 1`), the inner product identity
`e ⬝ᵥ g = r ⬝ᵥ r` holds without knowing `w`, giving exact Euclidean error contraction
`‖e - α g‖² = ‖e‖² - ‖r‖⁴ / ‖g‖² ≤ ‖e‖²` in one pass over `b`. -/
theorem rbk_adapt {t m : Type*} [Fintype t] [Fintype m]
    (X : Matrix t m ℝ) (e : m → ℝ) (hg : 0 < (Xᵀ *ᵥ (X *ᵥ e)) ⬝ᵥ (Xᵀ *ᵥ (X *ᵥ e))) :
    let r : t → ℝ := X *ᵥ e
    let g : m → ℝ := Xᵀ *ᵥ r
    let α : ℝ := (r ⬝ᵥ r) / (g ⬝ᵥ g)
    let e' : m → ℝ := e - α • g
    e ⬝ᵥ g = r ⬝ᵥ r ∧ e' ⬝ᵥ e' = e ⬝ᵥ e - (r ⬝ᵥ r) ^ 2 / (g ⬝ᵥ g) ∧ e' ⬝ᵥ e' ≤ e ⬝ᵥ e := by
  intro r g α e'
  have hEG : e ⬝ᵥ g = r ⬝ᵥ r := by
    dsimp only [g, r]
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  have hDrop : e' ⬝ᵥ e' = e ⬝ᵥ e - (r ⬝ᵥ r) ^ 2 / (g ⬝ᵥ g) := by
    dsimp only [e', α]
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
      dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
      dotProduct_comm g e, hEG]
    field_simp [hg.ne']
    ring
  have hLe : e' ⬝ᵥ e' ≤ e ⬝ᵥ e := by
    rw [hDrop]
    have hNonneg : 0 ≤ (r ⬝ᵥ r) ^ 2 / (g ⬝ᵥ g) := div_nonneg (sq_nonneg _) hg.le
    linarith
  exact ⟨hEG, hDrop, hLe⟩

end

end

end BauxResearch.Optimization.LogCov
