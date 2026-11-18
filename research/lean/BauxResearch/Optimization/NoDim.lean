module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.FiniteDimensional.Defs
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic

/-!
# No-Dimensional Kernel Functionals, Affine Barrier, and Decision-Resolution Decoupling

Formalizes the complexity-decoupling theorems for full-ambient-space (`ℝ^D`) nonparametric
surrogates without low-dimensional subspaces or effective-rank assumptions:

1. **Exact Affine-Reproduction Barrier (`affine_hull`, `affine_dim`, `affine_fail`):**
   Reproducing every affine functional `a x + b` at `q ∈ E` via a `k`-point linear combination
   `∑ i, w i * (a (x i) + b)` with `∑ i, w i = 1` forces `∑ i, w i • x i = q`; exact affine
   reproduction across all `q ∈ E` forces `Module.finrank ℝ E + 1 ≤ k`, turning local `O(k³)`
   interpolation into `O(D³)`. An explicit counterexample (`affine_fail`) exhibits failure when
   `k ≤ D`.
2. **No-Dimensional Approximate Carathéodory in Any Real Hilbert Space (`diam_var`, `rad_var`,
   `carath_step`, `carath_nodim`, `signed_core`, `rkhs_gap`):**
   Over an arbitrary (possibly infinite-dimensional) real `InnerProductSpace ℝ H` (covering
   both RKHS `H` and Hilbert–Schmidt operator spaces `H ⊗ H`), proves the deterministic
   Adiprasito–Bárány–Mustafa–Terpai (`arXiv:1806.08725`) / Maurey–Phillips–Tai dimension-free
   approximation bound `‖M_r - M‖ ≤ Dp / √(2r)` and the uniform signed `L₁`-variation kernel
   coreset bound `|F(q) - F_r(q)| ≤ L₁ / √r` for all `q`, paired with an explicit `L₂`-vs-`L₁`
   separation counterexample (`rkhs_gap`) showing why standard RKHS `L₂` balls allow `‖α‖₁ = √n`.
3. **Merge-and-Reduce Telescoping & Decision-Resolution Elimination (`merge_bound`, `dec_regret`,
   `dec_rank`, `elim_sound`, `elim_margin`, `elim_slack`):**
   Proves `L`-level merge-and-reduce error telescoping `L * (ε / L) = ε`, `2ε` simple-regret
   preservation, strict ranking survival whenever gap `Δ > 2ε`, sound multi-resolution bracket
   elimination (`U q < L q_best → A q < A q_best`), margin-driven termination whenever
   `4ε < A q_star - A q`, and explicit Gate 2 misspecification slack bounds (`elim_slack`).
4. **Online Signed `L₁`-Variation Kernel Regression & Operator Variance Stability (`norma_avg`,
   `norma_core`, `sign_extrap`, `ogd_step`, `ogd_regret`, `var_stab`):**
   Proves that `λ`-strongly convex online kernel ridge regression (`normaIter`) unrolls exactly
   to `-(1 / (λ t)) ∑ e_s φ_s`, keeping total `L₁` weight bounded by `Me / λ` (independent of
   both `D` and `t`) and admitting an `r`-point uniform signed coreset with error `(Me / λ) / √r`
   and zero Gram matrix; proves signed extrapolation past `max y_i`, compressed strongly-convex
   OGD regret `(G² / λ) H_T + T (ε² / λ)`, and Choke Point B operator-resolvent variance stability
   `|λ ⟪φ, u_tilde⟫ - λ ⟪φ, u⟫| ≤ (ε / λ) ‖φ‖²` in any real Hilbert space `H`.
-/

namespace BauxResearch.Optimization.NoDim

@[expose] public section

noncomputable section

open scoped BigOperators RealInnerProductSpace

/-! ### 1. Exact Affine-Reproduction Dimension Barrier -/

section AffineBarrier

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- If weights reproduce every linear functional `a` at `q` in a finite-dimensional real
vector space `E` (in particular, every affine functional `a x + b`), then `q = ∑ i, w i • x i`. -/
theorem affine_hull [Module.Finite ℝ E] {k : ℕ} (x : Fin k → E) (w : Fin k → ℝ) (q : E)
    (hRepr : ∀ (a : E →ₗ[ℝ] ℝ) (b : ℝ), ∑ i : Fin k, w i * (a (x i) + b) = a q + b) :
    ∑ i : Fin k, w i • x i = q := by
  let bas := Module.finBasis ℝ E
  apply bas.ext_elem
  intro j
  have hj := hRepr (bas.coord j) 0
  simp only [add_zero] at hj
  rw [map_sum]
  simpa [LinearMap.map_smul, smul_eq_mul] using hj

/-- Exact ambient-dimension lower bound: reproducing every point `q ∈ E` as an affine
combination of `k` points `x : Fin k → E` requires `Module.finrank ℝ E + 1 ≤ k`. -/
theorem affine_dim [Module.Finite ℝ E] {k : ℕ} (x : Fin k → E)
    (hAll : ∀ q : E, ∃ w : Fin k → ℝ, (∑ i : Fin k, w i = 1) ∧ ∑ i : Fin k, w i • x i = q) :
    Module.finrank ℝ E + 1 ≤ k := by
  cases k with
  | zero =>
    obtain ⟨w, hSum, _⟩ := hAll 0
    simp at hSum
  | succ m =>
    let T : (Fin m → ℝ) →ₗ[ℝ] E :=
      { toFun := fun c ↦ ∑ j : Fin m, c j • (x j.succ - x 0)
        map_add' := fun c₁ c₂ ↦ by
          simp only [Pi.add_apply, add_smul, Finset.sum_add_distrib]
        map_smul' := fun r c ↦ by
          simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.smul_sum, mul_smul] }
    have hSurj : Function.Surjective T := by
      intro v
      obtain ⟨w, hSum, hComb⟩ := hAll (x 0 + v)
      refine ⟨fun j ↦ w j.succ, ?_⟩
      have hShift : ∑ i : Fin (m + 1), w i • (x i - x 0) = v := by
        calc
          ∑ i : Fin (m + 1), w i • (x i - x 0)
              = (∑ i : Fin (m + 1), w i • x i) - (∑ i : Fin (m + 1), w i) • x 0 := by
                simp only [smul_sub, Finset.sum_sub_distrib, Finset.sum_smul]
          _ = (x 0 + v) - (1 : ℝ) • x 0 := by rw [hComb, hSum]
          _ = v := by simp
      rw [Fin.sum_univ_succ] at hShift
      simpa [T, sub_self, smul_zero, zero_add] using hShift
    have hRange : LinearMap.range T = ⊤ := LinearMap.range_eq_top.mpr hSurj
    have hRank : Module.finrank ℝ E ≤ Module.finrank ℝ (Fin m → ℝ) := by
      calc
        Module.finrank ℝ E = Module.finrank ℝ (⊤ : Submodule ℝ E) :=
          (finrank_top ℝ E).symm
        _ = Module.finrank ℝ (LinearMap.range T) := by rw [hRange]
        _ ≤ Module.finrank ℝ (Fin m → ℝ) := LinearMap.finrank_range_le T
    rw [Module.finrank_fin_fun] at hRank
    omega

/-- Explicit structural-necessity counterexample (`k = 2 ≤ D = 2`): two points in `ℝ²` cannot
affinely reproduce `(0, 1)`. -/
theorem affine_fail :
    ∃ (x : Fin 2 → Fin 2 → ℝ) (q : Fin 2 → ℝ),
      ∀ w : Fin 2 → ℝ, ∑ i : Fin 2, w i = 1 → ∑ i : Fin 2, w i • x i ≠ q := by
  refine ⟨fun i ↦ ![if i = 0 then (0 : ℝ) else 1, 0], ![0, 1], fun w _ hEq ↦ ?_⟩
  have h1 := congrFun hEq 1
  simp at h1

end AffineBarrier

/-! ### 2. No-Dimensional Approximate Carathéodory in Any Real Hilbert Space -/

section HilbertCarath

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Exact Hilbert-space variance-diameter identity: for any probability weights `p` with mean
`M = ∑ i, p i • P i`, `∑ i, p i * ‖P i - M‖² = ½ ∑ i, ∑ j, p i * p j * ‖P i - P j‖² ≤ Dp² / 2`. -/
theorem diam_var {n : ℕ} (P : Fin n → H) (p : Fin n → ℝ) (Dp : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hSum : ∑ i : Fin n, p i = 1)
    (hDiam : ∀ i j, ‖P i - P j‖ ≤ Dp) (hDp : 0 ≤ Dp) :
    ∑ i : Fin n, p i * ‖P i - ∑ r : Fin n, p r • P r‖ ^ 2 ≤ Dp ^ 2 / 2 := by
  set M : H := ∑ r : Fin n, p r • P r
  have hZero : ∑ i : Fin n, p i • (P i - M) = 0 := by
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hSum, one_smul, M, sub_self]
  have hExp : ∀ i j : Fin n,
      ‖P i - P j‖ ^ 2 = ‖P i - M‖ ^ 2 - 2 * ⟪P i - M, P j - M⟫ + ‖P j - M‖ ^ 2 := by
    intro i j
    have hEq : P i - P j = (P i - M) - (P j - M) := by abel
    rw [hEq, norm_sub_sq_real]
  have hPair : ∑ i : Fin n, ∑ j : Fin n, p i * p j * ‖P i - P j‖ ^ 2 =
      2 * ∑ i : Fin n, p i * ‖P i - M‖ ^ 2 := by
    have hCross : ∑ i : Fin n, ∑ j : Fin n, p i * p j * ⟪P i - M, P j - M⟫ = 0 := by
      have hInner : ∀ i : Fin n,
          ∑ j : Fin n, p i * p j * ⟪P i - M, P j - M⟫ =
            p i * ⟪P i - M, ∑ j : Fin n, p j • (P j - M)⟫ := by
        intro i
        rw [inner_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ ↦ ?_
        rw [real_inner_smul_right]
        ring
      simp_rw [hInner, hZero, inner_zero_right, mul_zero, Finset.sum_const_zero]
    calc
      ∑ i : Fin n, ∑ j : Fin n, p i * p j * ‖P i - P j‖ ^ 2
          = ∑ i : Fin n, ∑ j : Fin n,
              (p i * p j * ‖P i - M‖ ^ 2 - 2 * (p i * p j * ⟪P i - M, P j - M⟫) +
                p i * p j * ‖P j - M‖ ^ 2) := by
            refine Finset.sum_congr rfl fun i _ ↦ Finset.sum_congr rfl fun j _ ↦ ?_
            rw [hExp i j]
            ring
      _ = (∑ i : Fin n, ∑ j : Fin n, p i * p j * ‖P i - M‖ ^ 2) -
            2 * (∑ i : Fin n, ∑ j : Fin n, p i * p j * ⟪P i - M, P j - M⟫) +
            (∑ i : Fin n, ∑ j : Fin n, p i * p j * ‖P j - M‖ ^ 2) := by
            simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      _ = (∑ i : Fin n, p i * ‖P i - M‖ ^ 2) * (∑ j : Fin n, p j) - 2 * 0 +
            (∑ i : Fin n, p i) * (∑ j : Fin n, p j * ‖P j - M‖ ^ 2) := by
            rw [hCross]
            congr 1
            · congr 1
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ ↦ ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ ↦ by ring
            · rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ ↦ ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ ↦ by ring
      _ = 2 * ∑ i : Fin n, p i * ‖P i - M‖ ^ 2 := by
            rw [hSum]
            ring
  have hBound : ∑ i : Fin n, ∑ j : Fin n, p i * p j * ‖P i - P j‖ ^ 2 ≤ Dp ^ 2 := by
    calc
      ∑ i : Fin n, ∑ j : Fin n, p i * p j * ‖P i - P j‖ ^ 2
          ≤ ∑ i : Fin n, ∑ j : Fin n, p i * p j * Dp ^ 2 := by
            refine Finset.sum_le_sum fun i _ ↦ Finset.sum_le_sum fun j _ ↦ ?_
            have hSq : ‖P i - P j‖ ^ 2 ≤ Dp ^ 2 := by
              nlinarith [norm_nonneg (P i - P j), hDiam i j]
            exact mul_le_mul_of_nonneg_left hSq (mul_nonneg (hp i) (hp j))
      _ = (∑ i : Fin n, p i) * (∑ j : Fin n, p j) * Dp ^ 2 := by
            simp only [← Finset.sum_mul, ← Finset.mul_sum]
      _ = Dp ^ 2 := by rw [hSum]; ring
  linarith

/-- Radius-based Hilbert-space variance bound: if `‖P i‖ ≤ R` for all `i`, then
`∑ i, p i * ‖P i - M‖² ≤ R²`. -/
theorem rad_var {n : ℕ} (P : Fin n → H) (p : Fin n → ℝ) (R : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hSum : ∑ i : Fin n, p i = 1)
    (hRad : ∀ i, ‖P i‖ ≤ R) (hR : 0 ≤ R) :
    ∑ i : Fin n, p i * ‖P i - ∑ r : Fin n, p r • P r‖ ^ 2 ≤ R ^ 2 := by
  set M : H := ∑ r : Fin n, p r • P r
  have hId : ∑ i : Fin n, p i * ‖P i - M‖ ^ 2 = (∑ i : Fin n, p i * ‖P i‖ ^ 2) - ‖M‖ ^ 2 := by
    have hInner : ∑ i : Fin n, p i * ⟪P i, M⟫ = ‖M‖ ^ 2 := by
      have h1 : ⟪M, M⟫ = ‖M‖ ^ 2 := real_inner_self_eq_norm_sq M
      rw [← h1]
      simp only [M, sum_inner, real_inner_smul_left]
    calc
      ∑ i : Fin n, p i * ‖P i - M‖ ^ 2
          = ∑ i : Fin n, (p i * ‖P i‖ ^ 2 - 2 * (p i * ⟪P i, M⟫) + p i * ‖M‖ ^ 2) := by
            refine Finset.sum_congr rfl fun i _ ↦ ?_
            rw [norm_sub_sq_real]
            ring
      _ = (∑ i : Fin n, p i * ‖P i‖ ^ 2) - 2 * (∑ i : Fin n, p i * ⟪P i, M⟫) +
            (∑ i : Fin n, p i) * ‖M‖ ^ 2 := by
            simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
              ← Finset.sum_mul]
      _ = (∑ i : Fin n, p i * ‖P i‖ ^ 2) - ‖M‖ ^ 2 := by
            rw [hInner, hSum]
            ring
  have hNorm : ∑ i : Fin n, p i * ‖P i‖ ^ 2 ≤ R ^ 2 := by
    calc
      ∑ i : Fin n, p i * ‖P i‖ ^ 2 ≤ ∑ i : Fin n, p i * R ^ 2 := by
        refine Finset.sum_le_sum fun i _ ↦ ?_
        have hSq : ‖P i‖ ^ 2 ≤ R ^ 2 := by nlinarith [norm_nonneg (P i), hRad i]
        exact mul_le_mul_of_nonneg_left hSq (hp i)
      _ = (∑ i : Fin n, p i) * R ^ 2 := (Finset.sum_mul _ _ _).symm
      _ = R ^ 2 := by rw [hSum, one_mul]
  have hM : 0 ≤ ‖M‖ ^ 2 := sq_nonneg _
  linarith

/-- Deterministic greedy step for Hilbert-space approximate Carathéodory: given any `S_t : H`,
there exists a vertex `j : Fin n` such that `‖(S_t + P j) - (t + 1) M‖² ≤ ‖S_t - t M‖² + V`. -/
theorem carath_step {n : ℕ} (P : Fin n → H) (p : Fin n → ℝ) (V : ℝ) (t : ℕ) (S_t : H)
    (hp : ∀ i, 0 ≤ p i) (hSum : ∑ i : Fin n, p i = 1)
    (hVar : ∑ i : Fin n, p i * ‖P i - ∑ r : Fin n, p r • P r‖ ^ 2 ≤ V) :
    ∃ j : Fin n,
      ‖(S_t + P j) - ((t + 1 : ℕ) : ℝ) • (∑ r : Fin n, p r • P r)‖ ^ 2 ≤
        ‖S_t - (t : ℝ) • (∑ r : Fin n, p r • P r)‖ ^ 2 + V := by
  set M : H := ∑ r : Fin n, p r • P r
  set u : H := S_t - (t : ℝ) • M
  have hZero : ∑ j : Fin n, p j • (P j - M) = 0 := by
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hSum, one_smul, M, sub_self]
  have hAvg : ∑ j : Fin n, p j * ‖u + (P j - M)‖ ^ 2 ≤ ‖u‖ ^ 2 + V := by
    have hCross : ∑ j : Fin n, p j * ⟪u, P j - M⟫ = 0 := by
      have h1 : ∑ j : Fin n, p j * ⟪u, P j - M⟫ = ⟪u, ∑ j : Fin n, p j • (P j - M)⟫ := by
        rw [inner_sum]
        refine Finset.sum_congr rfl fun j _ ↦ ?_
        rw [real_inner_smul_right]
      rw [h1, hZero, inner_zero_right]
    calc
      ∑ j : Fin n, p j * ‖u + (P j - M)‖ ^ 2
          = ∑ j : Fin n, (p j * ‖u‖ ^ 2 + 2 * (p j * ⟪u, P j - M⟫) + p j * ‖P j - M‖ ^ 2) := by
            refine Finset.sum_congr rfl fun j _ ↦ ?_
            rw [norm_add_sq_real]
            ring
      _ = (∑ j : Fin n, p j) * ‖u‖ ^ 2 + 2 * (∑ j : Fin n, p j * ⟪u, P j - M⟫) +
            ∑ j : Fin n, p j * ‖P j - M‖ ^ 2 := by
            simp only [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
      _ = ‖u‖ ^ 2 + ∑ j : Fin n, p j * ‖P j - M‖ ^ 2 := by rw [hSum, hCross]; ring
      _ ≤ ‖u‖ ^ 2 + V := by linarith
  by_contra hNone
  push Not at hNone
  have hGt : ∀ j : Fin n, ‖u‖ ^ 2 + V < ‖u + (P j - M)‖ ^ 2 := by
    intro j
    have hEq : (S_t + P j) - ((t + 1 : ℕ) : ℝ) • M = u + (P j - M) := by
      simp only [Nat.cast_add, Nat.cast_one, add_smul, one_smul, u]
      abel
    rw [← hEq]
    exact hNone j
  have hPos : ∃ j₀ : Fin n, 0 < p j₀ := by
    by_contra hAll0
    push Not at hAll0
    have hZeroSum : ∑ j : Fin n, p j = 0 :=
      Finset.sum_eq_zero fun j _ ↦ le_antisymm (hAll0 j) (hp j)
    linarith
  obtain ⟨j₀, hj₀⟩ := hPos
  have hStrict : (∑ j : Fin n, p j * (‖u‖ ^ 2 + V)) < ∑ j : Fin n, p j * ‖u + (P j - M)‖ ^ 2 := by
    refine Finset.sum_lt_sum (fun j _ ↦ mul_le_mul_of_nonneg_left (hGt j).le (hp j)) ?_
    exact ⟨j₀, Finset.mem_univ j₀, mul_lt_mul_of_pos_left (hGt j₀) hj₀⟩
  rw [← Finset.sum_mul, hSum, one_mul] at hStrict
  linarith

/-- Telescoping deterministic coreset existence under any variance bound `V ≥ 0`:
for every `r ≥ 1`, there exist `r` indices `idx : Fin r → Fin n` whose uniform average
satisfies `‖(1/r) ∑ s, P (idx s) - M‖ ≤ √(V / r)`. -/
private theorem carath_var {n r : ℕ} (P : Fin n → H) (p : Fin n → ℝ) (V : ℝ)
    (hr : 0 < r) (hp : ∀ i, 0 ≤ p i) (hSum : ∑ i : Fin n, p i = 1)
    (hVar : ∑ i : Fin n, p i * ‖P i - ∑ t : Fin n, p t • P t‖ ^ 2 ≤ V) :
    ∃ idx : Fin r → Fin n,
      ‖((r : ℝ)⁻¹ • ∑ s : Fin r, P (idx s)) - ∑ t : Fin n, p t • P t‖ ≤
        Real.sqrt (V / (r : ℝ)) := by
  set M : H := ∑ t : Fin n, p t • P t
  have hInd : ∀ m : ℕ, ∃ idx : Fin m → Fin n,
      ‖(∑ s : Fin m, P (idx s)) - (m : ℝ) • M‖ ^ 2 ≤ (m : ℝ) * V := by
    intro m
    induction m with
    | zero =>
      exact ⟨Fin.elim0, by simp⟩
    | succ k ih =>
      obtain ⟨idx, hBound⟩ := ih
      obtain ⟨j, hStep⟩ := carath_step P p V k (∑ s : Fin k, P (idx s)) hp hSum hVar
      let idx' : Fin (k + 1) → Fin n := Fin.snoc idx j
      refine ⟨idx', ?_⟩
      have hSnoc : ∑ s : Fin (k + 1), P (idx' s) = (∑ s : Fin k, P (idx s)) + P j := by
        rw [Fin.sum_univ_castSucc]
        simp [idx', Fin.snoc_castSucc, Fin.snoc_last]
      rw [hSnoc]
      push_cast at hStep ⊢
      change ‖(∑ s : Fin k, P (idx s)) + P j - ((k : ℝ) + 1) • M‖ ^ 2 ≤
          ‖(∑ s : Fin k, P (idx s)) - (k : ℝ) • M‖ ^ 2 + V at hStep
      linarith
  obtain ⟨idx, hSumSq⟩ := hInd r
  refine ⟨idx, ?_⟩
  have hrPos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr hr
  have hDiff : ((r : ℝ)⁻¹ • ∑ s : Fin r, P (idx s)) - M =
      (r : ℝ)⁻¹ • ((∑ s : Fin r, P (idx s)) - (r : ℝ) • M) := by
    rw [smul_sub, inv_smul_smul₀ hrPos.ne']
  rw [hDiff, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hrPos)]
  have hSq : ((r : ℝ)⁻¹ * ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖) ^ 2 ≤ V / (r : ℝ) := by
    have hDiv : ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖ ^ 2 / (r : ℝ) ^ 2 ≤
        ((r : ℝ) * V) / (r : ℝ) ^ 2 := div_le_div_of_nonneg_right hSumSq (sq_nonneg _)
    have hEq : ((r : ℝ) * V) / (r : ℝ) ^ 2 = V / (r : ℝ) := by
      field_simp [hrPos.ne']
    rw [hEq] at hDiv
    calc
      ((r : ℝ)⁻¹ * ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖) ^ 2
          = ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖ ^ 2 / (r : ℝ) ^ 2 := by ring
      _ ≤ V / (r : ℝ) := hDiv
  have hLhs : 0 ≤ (r : ℝ)⁻¹ * ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖ := by positivity
  calc
    (r : ℝ)⁻¹ * ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖
        = Real.sqrt (((r : ℝ)⁻¹ * ‖(∑ s : Fin r, P (idx s)) - (r : ℝ) • M‖) ^ 2) :=
          (Real.sqrt_sq hLhs).symm
    _ ≤ Real.sqrt (V / (r : ℝ)) := Real.sqrt_le_sqrt hSq

/-- Exact No-Dimensional Approximate Carathéodory Theorem in ANY real Hilbert space `H`
(Adiprasito–Bárány–Mustafa–Terpai `1806.08725`): for every `r ≥ 1`, there exists an `r`-point
uniform summary in `conv(P)` within distance `Dp / √(2r)`, completely independent of `dim(H)`. -/
theorem carath_nodim {n r : ℕ} (P : Fin n → H) (p : Fin n → ℝ) (Dp : ℝ)
    (hr : 0 < r) (hp : ∀ i, 0 ≤ p i) (hSum : ∑ i : Fin n, p i = 1)
    (hDiam : ∀ i j, ‖P i - P j‖ ≤ Dp) (hDp : 0 ≤ Dp) :
    ∃ idx : Fin r → Fin n,
      ‖((r : ℝ)⁻¹ • ∑ s : Fin r, P (idx s)) - ∑ t : Fin n, p t • P t‖ ≤
        Dp / Real.sqrt (2 * (r : ℝ)) := by
  have hVar := diam_var P p Dp hp hSum hDiam hDp
  obtain ⟨idx, hBound⟩ := carath_var P p (Dp ^ 2 / 2) hr hp hSum hVar
  refine ⟨idx, ?_⟩
  have hEq : Real.sqrt ((Dp ^ 2 / 2) / (r : ℝ)) = Dp / Real.sqrt (2 * (r : ℝ)) := by
    rw [div_div, Real.sqrt_div (sq_nonneg Dp), Real.sqrt_sq hDp]
  rwa [hEq] at hBound

/-- Uniform-over-`R^D` Signed `L₁`-Variation Kernel Coreset:
for ANY signed kernel functional `F(q) = ∑ i, α i * ⟪φ i, ψ q⟫` with `‖φ i‖ ≤ 1`, `‖ψ q‖ ≤ 1`,
and `L₁ = ∑ i, |α i|`, an `r`-point signed coreset approximates `F(q)` uniformly across ALL `q`
to error `L₁ / √r` (zero dependence on `D` or `n`). -/
theorem signed_core {Q : Type*} {n r : ℕ} (φ : Fin n → H) (ψ : Q → H) (α : Fin n → ℝ)
    (hn : 0 < n) (hr : 0 < r) (hφ : ∀ i, ‖φ i‖ ≤ 1) (hψ : ∀ q, ‖ψ q‖ ≤ 1) :
    ∃ (idx : Fin r → Fin n) (sgn : Fin r → ℝ),
      (∀ s, |sgn s| = 1) ∧
      ∀ q : Q,
        |((∑ i : Fin n, α i * ⟪φ i, ψ q⟫) -
          ((∑ i : Fin n, |α i|) / (r : ℝ)) * ∑ s : Fin r, sgn s * ⟪φ (idx s), ψ q⟫)| ≤
          (∑ i : Fin n, |α i|) / Real.sqrt (r : ℝ) := by
  set L1 : ℝ := ∑ i : Fin n, |α i|
  by_cases hL1 : L1 = 0
  · have hAll0 : ∀ i : Fin n, α i = 0 := by
      intro i
      have hAbs : |α i| = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun j _ ↦ abs_nonneg (α j))).mp hL1 i
          (Finset.mem_univ i)
      exact abs_eq_zero.mp hAbs
    refine ⟨fun _ ↦ ⟨0, hn⟩, fun _ ↦ 1, fun _ ↦ by norm_num, fun q ↦ ?_⟩
    simp [L1, hL1, hAll0]
  · have hL1Pos : 0 < L1 :=
      lt_of_le_of_ne (Finset.sum_nonneg fun i _ ↦ abs_nonneg (α i)) (Ne.symm hL1)
    let sg : Fin n → ℝ := fun i ↦ if 0 ≤ α i then 1 else -1
    let P : Fin n → H := fun i ↦ sg i • φ i
    let p : Fin n → ℝ := fun i ↦ |α i| / L1
    have hSgAbs : ∀ i, |sg i| = 1 := by
      intro i; dsimp [sg]; split_ifs <;> norm_num
    have hSgMul : ∀ i, |α i| * sg i = α i := by
      intro i; dsimp [sg]
      split_ifs with h
      · rw [abs_of_nonneg h, mul_one]
      · rw [abs_of_neg (not_le.mp h)]; ring
    have hp : ∀ i, 0 ≤ p i := fun i ↦ div_nonneg (abs_nonneg _) hL1Pos.le
    have hSum : ∑ i : Fin n, p i = 1 := by
      simp only [p, ← Finset.sum_div]
      exact div_self hL1Pos.ne'
    have hRad : ∀ i, ‖P i‖ ≤ 1 := by
      intro i
      dsimp [P]
      rw [norm_smul, Real.norm_eq_abs, hSgAbs i, one_mul]
      exact hφ i
    have hVar := rad_var P p 1 hp hSum hRad zero_le_one
    obtain ⟨idx, hCore⟩ := carath_var P p (1 ^ 2) hr hp hSum hVar
    refine ⟨idx, fun s ↦ sg (idx s), fun s ↦ hSgAbs (idx s), fun q ↦ ?_⟩
    set M : H := ∑ i : Fin n, p i • P i
    set Mr : H := (r : ℝ)⁻¹ • ∑ s : Fin r, P (idx s)
    have hM : L1 • M = ∑ i : Fin n, α i • φ i := by
      simp only [M, p, P, Finset.smul_sum, smul_smul]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      have hCoeff : L1 * (|α i| / L1 * sg i) = α i := by
        calc
          L1 * (|α i| / L1 * sg i) = (L1 * (|α i| / L1)) * sg i := by ring
          _ = |α i| * sg i := by rw [mul_div_cancel₀ _ hL1Pos.ne']
          _ = α i := hSgMul i
      rw [hCoeff]
    have hF : ∑ i : Fin n, α i * ⟪φ i, ψ q⟫ = ⟪L1 • M, ψ q⟫ := by
      rw [hM, sum_inner]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [real_inner_smul_left]
    have hFr : (L1 / (r : ℝ)) * ∑ s : Fin r, sg (idx s) * ⟪φ (idx s), ψ q⟫ = ⟪L1 • Mr, ψ q⟫ := by
      simp only [Mr, P, smul_smul, real_inner_smul_left, sum_inner, div_eq_mul_inv, mul_assoc]
    rw [hF, hFr, ← inner_sub_left, ← smul_sub]
    have hCS : |⟪L1 • (M - Mr), ψ q⟫| ≤ ‖L1 • (M - Mr)‖ * ‖ψ q‖ := abs_real_inner_le_norm _ _
    have hNorm : ‖L1 • (M - Mr)‖ = L1 * ‖Mr - M‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hL1Pos, norm_sub_rev]
    have hSqrt : Real.sqrt (1 ^ 2 / (r : ℝ)) = 1 / Real.sqrt (r : ℝ) := by
      rw [one_pow, Real.sqrt_div zero_le_one, Real.sqrt_one]
    rw [hSqrt] at hCore
    calc
      |⟪L1 • (M - Mr), ψ q⟫| ≤ ‖L1 • (M - Mr)‖ * ‖ψ q‖ := hCS
      _ ≤ ‖L1 • (M - Mr)‖ * 1 := mul_le_mul_of_nonneg_left (hψ q) (norm_nonneg _)
      _ = L1 * ‖Mr - M‖ := by rw [mul_one, hNorm]
      _ ≤ L1 * (1 / Real.sqrt (r : ℝ)) := mul_le_mul_of_nonneg_left hCore hL1Pos.le
      _ = L1 / Real.sqrt (r : ℝ) := by ring

/-- Gate 2 explicit `L₂`-vs-`L₁` separation counterexample (Choke Point A):
uniform weights `α i = 1 / √n` on `n ≥ 1` orthonormal modes have unit `L₂` RKHS norm (`∑ αᵢ² = 1`)
yet `L₁` total variation `∑ |αᵢ| = √n`, forcing `O(n / ε²)` Carathéodory coreset size under pure
`L₂` RKHS bounds. -/
theorem rkhs_gap (n : ℕ) (hn : 0 < n) :
    let α : Fin n → ℝ := fun _ ↦ 1 / Real.sqrt (n : ℝ)
    (∑ i : Fin n, α i ^ 2 = 1) ∧ (∑ i : Fin n, |α i| = Real.sqrt (n : ℝ)) := by
  intro α
  have hnPos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hSqPos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr hnPos
  constructor
  · simp only [α, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, div_pow,
      one_pow, Real.sq_sqrt hnPos.le]
    field_simp [hnPos.ne']
  · simp only [α, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      abs_of_pos (one_div_pos.mpr hSqPos)]
    calc
      (n : ℝ) * (1 / Real.sqrt (n : ℝ)) = (Real.sqrt (n : ℝ) * Real.sqrt (n : ℝ)) /
          Real.sqrt (n : ℝ) := by rw [Real.mul_self_sqrt hnPos.le, mul_one_div]
      _ = Real.sqrt (n : ℝ) := mul_div_cancel_right₀ _ hSqPos.ne'

end HilbertCarath

/-! ### 3. Merge-and-Reduce Telescoping and Decision-Resolution Decoupling -/

section DecisionComplexity

/-- Exact `L`-stage merge-and-reduce error telescoping: if each compression stage adds Hilbert
error at most `ε / L`, then `L` sequential stages accumulate total error at most `ε`. -/
theorem merge_bound {H : Type*} [NormedAddCommGroup H] {L : ℕ} (hL : 0 < L) (seq : Fin (L + 1) → H)
    {eps : ℝ} (hStep : ∀ t : Fin L, ‖seq t.succ - seq t.castSucc‖ ≤ eps / (L : ℝ)) :
    ‖seq (Fin.last L) - seq 0‖ ≤ eps := by
  have hTri : ∀ m : ℕ, ∀ (hm : m ≤ L),
      ‖seq ⟨m, Nat.lt_succ_of_le hm⟩ - seq 0‖ ≤ (m : ℝ) * (eps / (L : ℝ)) := by
    intro m
    induction m with
    | zero =>
      intro _
      simp
    | succ k ih =>
      intro hk
      have hkLe : k ≤ L := Nat.le_of_succ_le hk
      have hPrev := ih hkLe
      have hOne : ‖seq ⟨k + 1, Nat.lt_succ_of_le hk⟩ - seq ⟨k, Nat.lt_succ_of_le hkLe⟩‖ ≤
          eps / (L : ℝ) := hStep ⟨k, hk⟩
      have hAdd : seq ⟨k + 1, Nat.lt_succ_of_le hk⟩ - seq 0 =
          (seq ⟨k + 1, Nat.lt_succ_of_le hk⟩ - seq ⟨k, Nat.lt_succ_of_le hkLe⟩) +
            (seq ⟨k, Nat.lt_succ_of_le hkLe⟩ - seq 0) := by abel
      have hNorm := norm_add_le
        (seq ⟨k + 1, Nat.lt_succ_of_le hk⟩ - seq ⟨k, Nat.lt_succ_of_le hkLe⟩)
        (seq ⟨k, Nat.lt_succ_of_le hkLe⟩ - seq 0)
      rw [← hAdd] at hNorm
      have hCast : ((k + 1 : ℕ) : ℝ) * (eps / (L : ℝ)) =
          eps / (L : ℝ) + (k : ℝ) * (eps / (L : ℝ)) := by
        push_cast; ring
      rw [hCast]
      linarith
  have hFull := hTri L (le_refl L)
  have hLPos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hCancel : (L : ℝ) * (eps / (L : ℝ)) = eps := mul_div_cancel₀ eps hLPos.ne'
  simpa [Fin.last, hCancel] using hFull

/-- Decision-resolution regret bound: uniform acquisition error `ε` preserves the optimal
decision up to `2ε` simple acquisition regret. -/
theorem dec_regret {Q : Type*} (A A_hat : Q → ℝ) (q_hat q : Q) (eps : ℝ)
    (hApprox : ∀ x, |A x - A_hat x| ≤ eps) (hMax : A_hat q ≤ A_hat q_hat) :
    A q - A q_hat ≤ 2 * eps := by
  have h1 := (abs_le.mp (hApprox q)).2
  have h2 := (abs_le.mp (hApprox q_hat)).1
  linarith

/-- Decision-resolution ranking survival: any acquisition gap `Δ = A q₁ - A q₂ > 2ε` is
strictly preserved under `ε`-uniform approximation. -/
theorem dec_rank {Q : Type*} (A A_hat : Q → ℝ) (q₁ q₂ : Q) (eps : ℝ)
    (hApprox : ∀ x, |A x - A_hat x| ≤ eps) (hGap : 2 * eps < A q₁ - A q₂) :
    A_hat q₂ < A_hat q₁ := by
  have h1 := (abs_le.mp (hApprox q₁)).2
  have h2 := (abs_le.mp (hApprox q₂)).1
  linarith

/-- Sound multi-resolution bracket elimination: if `L x ≤ A x ≤ U x` and `U q < L q_best`,
then `A q < A q_best` (never eliminates the true maximizer). -/
theorem elim_sound {Q : Type*} (A L U : Q → ℝ) (q q_best : Q)
    (hEnc : ∀ x, L x ≤ A x ∧ A x ≤ U x) (hCut : U q < L q_best) :
    A q < A q_best :=
  lt_of_le_of_lt (hEnc q).2 (lt_of_lt_of_le hCut (hEnc q_best).1)

/-- Instance-dependent margin termination: any candidate `q` with gap `Δ = A q_star - A q > 4ε`
is provably eliminated (`U q < L q_star`) once bracket width satisfies `U x - L x ≤ 2ε`. -/
theorem elim_margin {Q : Type*} (A L U : Q → ℝ) (q q_star : Q) (eps : ℝ)
    (hEnc : ∀ x, L x ≤ A x ∧ A x ≤ U x)
    (hWidth : ∀ x, U x - L x ≤ 2 * eps)
    (hGap : 4 * eps < A q_star - A q) :
    U q < L q_star := by
  have h1 := (hEnc q).1
  have h2 := (hEnc q_star).2
  have hw1 := hWidth q
  have hw2 := hWidth q_star
  linarith

/-- Gate 2 explicit misspecification slack for multi-resolution elimination:
if the true acquisition `A` violates `[L, U]` by slack at most `δ` (`L x - δ ≤ A x ≤ U x + δ`),
then any eliminated candidate `U q < L q_best` cannot beat `q_best` by more than `2δ`. -/
theorem elim_slack {Q : Type*} (A L U : Q → ℝ) (q q_best : Q) (delta : ℝ)
    (hSlack : ∀ x, L x - delta ≤ A x ∧ A x ≤ U x + delta)
    (hCut : U q < L q_best) :
    A q - A q_best ≤ 2 * delta := by
  have h1 := (hSlack q).2
  have h2 := (hSlack q_best).1
  linarith

end DecisionComplexity

/-! ### 4. Online Signed L₁-Variation Kernel Regression & Operator Variance Stability -/

section OnlineKernel

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Online `λ`-strongly convex kernel ridge recursion (Pegasos / NORMA) in any real Hilbert
space `H`, with step size `η_t = 1 / (λ (t + 1))` and scalar residual `e t`. -/
def normaIter {V : Type*} [AddCommGroup V] [Module ℝ V]
    (φ : ℕ → V) (e : ℕ → ℝ) (lam : ℝ) : ℕ → V
  | 0 => 0
  | t + 1 =>
      ((t : ℝ) / ((t + 1 : ℕ) : ℝ)) • normaIter φ e lam t -
        (e t / (lam * ((t + 1 : ℕ) : ℝ))) • φ t

/-- Exact running-average identity for `normaIter`: for every `t ≥ 1`, the iterate equals
`-(1 / (λ t)) ∑_{s < t} e_s φ_s`, keeping total `L₁` weight bounded independently of `t` and `D`
and admitting streaming merge-and-reduce without a Gram matrix. -/
theorem norma_avg {V : Type*} [AddCommGroup V] [Module ℝ V]
    (φ : ℕ → V) (e : ℕ → ℝ) (lam : ℝ) (hLam : lam ≠ 0) :
    ∀ t : ℕ, 0 < t →
      normaIter φ e lam t = (-(1 / (lam * (t : ℝ)))) • ∑ s : Fin t, e s • φ s := by
  intro t ht
  induction t with
  | zero => exact (Nat.lt_irrefl 0 ht).elim
  | succ k ih =>
    cases k with
    | zero =>
      rw [normaIter, Fin.sum_univ_one]
      simp only [Fin.val_zero, Nat.cast_zero, zero_add, Nat.cast_one, zero_div, zero_smul,
        zero_sub, mul_one, smul_smul, ← neg_smul]
      congr 1
      ring
    | succ m =>
      have hm : 0 < m + 1 := Nat.succ_pos m
      have hPrev := ih hm
      rw [normaIter, hPrev, smul_smul]
      have hmPos : ((m + 1 : ℕ) : ℝ) ≠ 0 := by positivity
      have hm2Pos : ((m + 2 : ℕ) : ℝ) ≠ 0 := by positivity
      have hC1 : ((m + 1 : ℕ) : ℝ) / ((m + 2 : ℕ) : ℝ) *
          -(1 / (lam * ((m + 1 : ℕ) : ℝ))) = -(1 / (lam * ((m + 2 : ℕ) : ℝ))) := by
        field_simp [hLam, hmPos, hm2Pos]
      have hC2 : -(e (m + 1) / (lam * ((m + 2 : ℕ) : ℝ))) =
          -(1 / (lam * ((m + 2 : ℕ) : ℝ))) * e (m + 1) := by
        field_simp [hLam, hm2Pos]
      rw [hC1, sub_eq_add_neg, ← neg_smul, hC2, ← smul_smul, ← smul_add]
      congr 1
      symm
      rw [Fin.sum_univ_castSucc]
      rfl

/-- Dimension-free and horizon-free signed coreset for online `λ`-strongly convex kernel ridge
regression: with bounded residuals `|e s| ≤ Me`, an `r`-point signed coreset approximates
`⟪normaIter φ e lam t, ψ q⟫` uniformly across ALL `q` to error `(Me / λ) / √r`. -/
theorem norma_core {Q : Type*} {t r : ℕ} (φ : ℕ → H) (ψ : Q → H) (e : ℕ → ℝ)
    (lam Me : ℝ) (ht : 0 < t) (hr : 0 < r) (hLam : 0 < lam)
    (hφ : ∀ s : Fin t, ‖φ s‖ ≤ 1) (hψ : ∀ q, ‖ψ q‖ ≤ 1) (he : ∀ s : Fin t, |e s| ≤ Me) :
    ∃ (idx : Fin r → Fin t) (sgn : Fin r → ℝ) (L1 : ℝ),
      (∀ s, |sgn s| = 1) ∧ L1 ≤ Me / lam ∧
      ∀ q : Q,
        |⟪normaIter φ e lam t, ψ q⟫ -
          (L1 / (r : ℝ)) * ∑ s : Fin r, sgn s * ⟪φ (idx s), ψ q⟫| ≤
          (Me / lam) / Real.sqrt (r : ℝ) := by
  let α : Fin t → ℝ := fun s ↦ -(e s / (lam * (t : ℝ)))
  have htPos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht
  have hAvg := norma_avg φ e lam hLam.ne' t ht
  have hIter : normaIter φ e lam t = ∑ s : Fin t, α s • φ s := by
    rw [hAvg, Finset.smul_sum]
    refine Finset.sum_congr rfl fun s _ ↦ ?_
    rw [smul_smul]
    congr 1
    dsimp [α]
    ring
  have hL1 : ∑ s : Fin t, |α s| ≤ Me / lam := by
    calc
      ∑ s : Fin t, |α s| = ∑ s : Fin t, |e s| / (lam * (t : ℝ)) := by
        refine Finset.sum_congr rfl fun s _ ↦ ?_
        dsimp [α]
        rw [abs_neg, abs_div, abs_of_pos (mul_pos hLam htPos)]
      _ ≤ ∑ _s : Fin t, Me / (lam * (t : ℝ)) := by
        refine Finset.sum_le_sum fun s _ ↦ ?_
        exact div_le_div_of_nonneg_right (he s) (mul_pos hLam htPos).le
      _ = (t : ℝ) * (Me / (lam * (t : ℝ))) := by
        simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = Me / lam := by field_simp [hLam.ne', htPos.ne']
  obtain ⟨idx, sgn, hSgn, hBound⟩ :=
    signed_core (fun s : Fin t ↦ φ s) ψ α ht hr hφ hψ
  refine ⟨idx, sgn, ∑ s : Fin t, |α s|, hSgn, hL1, fun q ↦ ?_⟩
  have hInn : ⟪normaIter φ e lam t, ψ q⟫ = ∑ s : Fin t, α s * ⟪φ s, ψ q⟫ := by
    rw [hIter, sum_inner]
    refine Finset.sum_congr rfl fun s _ ↦ ?_
    rw [real_inner_smul_left]
  rw [hInn]
  have hSq : 0 ≤ Real.sqrt (r : ℝ) := Real.sqrt_nonneg _
  exact (hBound q).trans (div_le_div_of_nonneg_right hL1 hSq)

/-- Explicit signed-extrapolation separation vs. convex-hull surrogates (ENN / NW):
a signed `L₁`-bounded expansion (`∑ |αᵢ| = 3`) over labels `y = ![1, 0]` (`max y = 1`) predicts
`2 > max y` at a query correlated with `φ 0` and orthogonal to `φ 1`. -/
theorem sign_extrap :
    ∃ (α y : Fin 2 → ℝ) (k : Fin 2 → ℝ),
      (∑ i : Fin 2, |α i| = 3) ∧ (∀ i, |k i| ≤ 1) ∧
      (∀ i, y i ≤ 1) ∧ (1 < ∑ i : Fin 2, α i * k i) := by
  refine ⟨![2, -1], ![1, 0], ![1, 0], ?_, ?_, ?_, ?_⟩
  · norm_num [Fin.sum_univ_two]
  · intro i; fin_cases i <;> norm_num
  · intro i; fin_cases i <;> norm_num
  · norm_num [Fin.sum_univ_two]

/-- Single-step potential inequality for `λ`-strongly convex online gradient descent in any real
Hilbert space `H` using an `ε`-compressed gradient `g_tilde` (`‖g_tilde - g‖ ≤ ε`). -/
theorem ogd_step (w w_star g g_tilde : H) (f_w f_star lam eta G eps : ℝ)
    (hLam : 0 < lam) (hEta : 0 < eta)
    (hSC : f_w - f_star + (lam / 2) * ‖w - w_star‖ ^ 2 ≤ ⟪g, w - w_star⟫)
    (hErr : ‖g_tilde - g‖ ≤ eps) (hGrad : ‖g_tilde‖ ≤ G) :
    f_w - f_star ≤
      (1 / (2 * eta) - lam / 4) * ‖w - w_star‖ ^ 2 -
        (1 / (2 * eta)) * ‖(w - eta • g_tilde) - w_star‖ ^ 2 +
        (eta / 2) * G ^ 2 + eps ^ 2 / lam := by
  have hExp : ‖(w - eta • g_tilde) - w_star‖ ^ 2 =
      ‖w - w_star‖ ^ 2 - 2 * eta * ⟪g_tilde, w - w_star⟫ + eta ^ 2 * ‖g_tilde‖ ^ 2 := by
    have hEq : (w - eta • g_tilde) - w_star = (w - w_star) - eta • g_tilde := by abel
    rw [hEq, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos hEta,
      real_inner_smul_right, real_inner_comm]
    ring
  have hSplit : ⟪g_tilde, w - w_star⟫ = ⟪g, w - w_star⟫ + ⟪g_tilde - g, w - w_star⟫ := by
    rw [inner_sub_left]
    ring
  have hCS : -⟪g_tilde - g, w - w_star⟫ ≤ eps * ‖w - w_star‖ := by
    have h1 := abs_real_inner_le_norm (g_tilde - g) (w - w_star)
    have h2 : -⟪g_tilde - g, w - w_star⟫ ≤ |⟪g_tilde - g, w - w_star⟫| := neg_le_abs _
    have h3 : ‖g_tilde - g‖ * ‖w - w_star‖ ≤ eps * ‖w - w_star‖ :=
      mul_le_mul_of_nonneg_right hErr (norm_nonneg _)
    linarith
  have hYoung : eps * ‖w - w_star‖ ≤ (lam / 4) * ‖w - w_star‖ ^ 2 + eps ^ 2 / lam := by
    have hSq : 0 ≤ (lam * ‖w - w_star‖ / 2 - eps) ^ 2 / lam := div_nonneg (sq_nonneg _) hLam.le
    have hId : (lam / 4) * ‖w - w_star‖ ^ 2 + eps ^ 2 / lam - eps * ‖w - w_star‖ =
        (lam * ‖w - w_star‖ / 2 - eps) ^ 2 / lam := by
      field_simp [hLam.ne']
      ring
    linarith
  have hG2 : ‖g_tilde‖ ^ 2 ≤ G ^ 2 := by nlinarith [norm_nonneg g_tilde, hGrad]
  have hMain : 2 * eta * (f_w - f_star) ≤
      (1 - eta * lam / 2) * ‖w - w_star‖ ^ 2 - ‖(w - eta • g_tilde) - w_star‖ ^ 2 +
        eta ^ 2 * G ^ 2 + 2 * eta * (eps ^ 2 / lam) := by
    have hInn : f_w - f_star + (lam / 4) * ‖w - w_star‖ ^ 2 - eps ^ 2 / lam ≤
        ⟪g_tilde, w - w_star⟫ := by linarith
    have hMul : 2 * eta * (f_w - f_star + (lam / 4) * ‖w - w_star‖ ^ 2 - eps ^ 2 / lam) ≤
        2 * eta * ⟪g_tilde, w - w_star⟫ := mul_le_mul_of_nonneg_left hInn (by positivity)
    have hEtaG : eta ^ 2 * ‖g_tilde‖ ^ 2 ≤ eta ^ 2 * G ^ 2 :=
      mul_le_mul_of_nonneg_left hG2 (sq_nonneg eta)
    linarith
  have h2Eta : 0 < 2 * eta := by positivity
  have hDiv := div_le_div_of_nonneg_right hMain h2Eta.le
  have hL : 2 * eta * (f_w - f_star) / (2 * eta) = f_w - f_star := by
    field_simp [hEta.ne']
  have hR : ((1 - eta * lam / 2) * ‖w - w_star‖ ^ 2 - ‖(w - eta • g_tilde) - w_star‖ ^ 2 +
        eta ^ 2 * G ^ 2 + 2 * eta * (eps ^ 2 / lam)) / (2 * eta) =
      (1 / (2 * eta) - lam / 4) * ‖w - w_star‖ ^ 2 -
        (1 / (2 * eta)) * ‖(w - eta • g_tilde) - w_star‖ ^ 2 +
        (eta / 2) * G ^ 2 + eps ^ 2 / lam := by
    field_simp [hEta.ne', hLam.ne']
    ring
  rw [hL, hR] at hDiv
  exact hDiv

/-- `T`-step telescoped regret bound for compressed `λ`-strongly convex online gradient descent
with schedule `η_t = 2 / (λ (t + 1))` in any real Hilbert space `H`:
`∑_{t < T} (f_t(w_t) - f_t(w*)) ≤ (G² / λ) ∑_{t < T} 1 / (t + 1) + T (ε² / λ)`,
completely independent of ambient dimension `D`. -/
theorem ogd_regret {T : ℕ} (w : ℕ → H) (w_star : H) (g g_tilde : ℕ → H)
    (f_w f_star : ℕ → ℝ) (lam G eps : ℝ) (hLam : 0 < lam)
    (hUpd : ∀ t : ℕ, w (t + 1) = w t - (2 / (lam * ((t : ℝ) + 1))) • g_tilde t)
    (hSC : ∀ t : ℕ, f_w t - f_star t + (lam / 2) * ‖w t - w_star‖ ^ 2 ≤ ⟪g t, w t - w_star⟫)
    (hErr : ∀ t : ℕ, ‖g_tilde t - g t‖ ≤ eps) (hGrad : ∀ t : ℕ, ‖g_tilde t‖ ≤ G) :
    ∑ t : Fin T, (f_w t - f_star t) ≤
      (G ^ 2 / lam) * (∑ t : Fin T, 1 / ((t : ℝ) + 1)) + (T : ℝ) * (eps ^ 2 / lam) := by
  have hInd : ∀ m : ℕ,
      ∑ t : Fin m, (f_w t - f_star t) +
        (lam * (m : ℝ) / 4) * ‖w m - w_star‖ ^ 2 ≤
        (G ^ 2 / lam) * (∑ t : Fin m, 1 / ((t : ℝ) + 1)) + (m : ℝ) * (eps ^ 2 / lam) := by
    intro m
    induction m with
    | zero => simp
    | succ k ih =>
      have hk1 : (0 : ℝ) < (k : ℝ) + 1 := by positivity
      let eta : ℝ := 2 / (lam * ((k : ℝ) + 1))
      have hEta : 0 < eta := by positivity
      have hStep := ogd_step (w k) w_star (g k) (g_tilde k) (f_w k) (f_star k) lam eta G eps
        hLam hEta (hSC k) (hErr k) (hGrad k)
      rw [← hUpd k] at hStep
      have hC1 : 1 / (2 * eta) - lam / 4 = lam * (k : ℝ) / 4 := by
        dsimp [eta]
        field_simp [hLam.ne', hk1.ne']
        ring
      have hC2 : 1 / (2 * eta) = lam * (((k + 1 : ℕ) : ℝ)) / 4 := by
        dsimp [eta]
        push_cast
        field_simp [hLam.ne', hk1.ne']
        ring
      have hC3 : (eta / 2) * G ^ 2 = (G ^ 2 / lam) * (1 / ((k : ℝ) + 1)) := by
        dsimp [eta]
        field_simp [hLam.ne', hk1.ne']
      rw [hC1, hC2, hC3] at hStep
      rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc, mul_add]
      simp only [Fin.val_castSucc, Fin.val_last]
      push_cast at hStep ⊢
      linarith
  have hFull := hInd T
  have hNonneg : 0 ≤ (lam * (T : ℝ) / 4) * ‖w T - w_star‖ ^ 2 := by positivity
  linarith

/-- Choke Point B exact operator-resolvent variance stability in any real Hilbert space `H`:
if PSD covariance operators `C` and `C_tilde` (with `C_tilde` symmetric) satisfy
`‖C v - C_tilde v‖ ≤ ε ‖v‖`, and `(C + λ I) u = φ`, `(C_tilde + λ I) u_tilde = φ`,
then the scaled posterior variance `σ²(q) = λ ⟪φ, (C + λ I)⁻¹ φ⟫` satisfies
`|λ ⟪φ, u_tilde⟫ - λ ⟪φ, u⟫| ≤ (ε / λ) ‖φ‖²` uniformly across all `q ∈ ℝ^D`. -/
theorem var_stab (C C_tilde : H →ₗ[ℝ] H) (φ u u_tilde : H) (lam eps : ℝ)
    (hLam : 0 < lam) (hEps : 0 ≤ eps)
    (hPosC : ∀ v, 0 ≤ ⟪C v, v⟫) (hPosCt : ∀ v, 0 ≤ ⟪C_tilde v, v⟫)
    (hSymCt : ∀ x y, ⟪C_tilde x, y⟫ = ⟪x, C_tilde y⟫)
    (hDiff : ∀ v, ‖C v - C_tilde v‖ ≤ eps * ‖v‖)
    (hu : C u + lam • u = φ) (hut : C_tilde u_tilde + lam • u_tilde = φ) :
    |lam * ⟪φ, u_tilde⟫ - lam * ⟪φ, u⟫| ≤ (eps / lam) * ‖φ‖ ^ 2 := by
  have hBound : ∀ (A : H →ₗ[ℝ] H) (x : H),
      (∀ v, 0 ≤ ⟪A v, v⟫) → A x + lam • x = φ → ‖x‖ ≤ ‖φ‖ / lam := by
    intro A x hPos hx
    by_cases hx0 : ‖x‖ = 0
    · rw [hx0]; positivity
    · have hxPos : 0 < ‖x‖ := lt_of_le_of_ne (norm_nonneg x) (Ne.symm hx0)
      have hInn : lam * ‖x‖ ^ 2 ≤ ⟪φ, x⟫ := by
        have h1 : ⟪φ, x⟫ = ⟪A x, x⟫ + lam * ‖x‖ ^ 2 := by
          rw [← hx, inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
        linarith [hPos x]
      have hCS : ⟪φ, x⟫ ≤ ‖φ‖ * ‖x‖ :=
        (le_abs_self _).trans (abs_real_inner_le_norm φ x)
      have hMul : lam * ‖x‖ ≤ ‖φ‖ := by nlinarith
      exact (le_div_iff₀ hLam).mpr (by linarith)
  have huB : ‖u‖ ≤ ‖φ‖ / lam := hBound C u hPosC hu
  have hutB : ‖u_tilde‖ ≤ ‖φ‖ / lam := hBound C_tilde u_tilde hPosCt hut
  have hId : ⟪φ, u_tilde⟫ - ⟪φ, u⟫ = ⟪u_tilde, C u - C_tilde u⟫ := by
    calc
      ⟪φ, u_tilde⟫ - ⟪φ, u⟫ = ⟪φ, u_tilde - u⟫ := (inner_sub_right φ u_tilde u).symm
      _ = ⟪C_tilde u_tilde + lam • u_tilde, u_tilde - u⟫ := by rw [hut]
      _ = ⟪C_tilde u_tilde, u_tilde - u⟫ + lam * ⟪u_tilde, u_tilde - u⟫ := by
            rw [inner_add_left, real_inner_smul_left]
      _ = ⟪u_tilde, C_tilde (u_tilde - u)⟫ + ⟪u_tilde, lam • (u_tilde - u)⟫ := by
            rw [hSymCt, real_inner_smul_right]
      _ = ⟪u_tilde, C_tilde (u_tilde - u) + lam • (u_tilde - u)⟫ :=
            (inner_add_right _ _ _).symm
      _ = ⟪u_tilde, (C_tilde u_tilde + lam • u_tilde) - (C_tilde u + lam • u)⟫ := by
            congr 1
            rw [map_sub, smul_sub]
            abel
      _ = ⟪u_tilde, (C u + lam • u) - (C_tilde u + lam • u)⟫ := by rw [hut, hu]
      _ = ⟪u_tilde, C u - C_tilde u⟫ := by congr 1; abel
  have hFactor : lam * ⟪φ, u_tilde⟫ - lam * ⟪φ, u⟫ = lam * ⟪u_tilde, C u - C_tilde u⟫ := by
    rw [← mul_sub, hId]
  rw [hFactor, abs_mul, abs_of_pos hLam]
  calc
    lam * |⟪u_tilde, C u - C_tilde u⟫|
        ≤ lam * (‖u_tilde‖ * ‖C u - C_tilde u‖) :=
          mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) hLam.le
    _ ≤ lam * ((‖φ‖ / lam) * (eps * ‖u‖)) := by
          refine mul_le_mul_of_nonneg_left ?_ hLam.le
          exact mul_le_mul hutB (hDiff u) (norm_nonneg _) (by positivity)
    _ ≤ lam * ((‖φ‖ / lam) * (eps * (‖φ‖ / lam))) := by
          refine mul_le_mul_of_nonneg_left ?_ hLam.le
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          exact mul_le_mul_of_nonneg_left huB hEps
    _ = (eps / lam) * ‖φ‖ ^ 2 := by field_simp [hLam.ne']

end OnlineKernel

#print axioms affine_hull
#print axioms affine_dim
#print axioms affine_fail
#print axioms diam_var
#print axioms rad_var
#print axioms carath_nodim
#print axioms signed_core
#print axioms rkhs_gap
#print axioms merge_bound
#print axioms dec_regret
#print axioms dec_rank
#print axioms elim_sound
#print axioms elim_margin
#print axioms elim_slack
#print axioms norma_avg
#print axioms norma_core
#print axioms sign_extrap
#print axioms ogd_step
#print axioms ogd_regret
#print axioms var_stab

end

end
end BauxResearch.Optimization.NoDim
