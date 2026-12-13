module

public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.Tactic

/-!
# Noncommutative Rectangular Depth Remainder, Anti-Absorption, and Token Transport (`ChainTrust`)

Lifts scalar multi-layer coordination (`NatSpec.depth_rem`, `NatSpec.depth_drop`) to arbitrary
noncommutative rectangular linear chains, residual blocks, derivative-free nonlinear compositions,
common token-space transport, and discriminative centered-logit cross-entropy:

1. **Exact Noncommutative Rectangular Product Expansion (`chainProd`, `chainLin`, `prod_rem`,
   `id_rem`, `res_rem`, `chain_blowup`):**
   For arbitrary finite-dimensional normed spaces `E_0, ..., E_L` and noncommuting linear maps
   `W_i, Δ_i : E_i →L[ℝ] E_{i+1}` with `‖W_i‖ ≤ a_i`, `‖Δ_i‖ ≤ b_i`, proves the exact remainder
   bound `‖∏ (W_i + Δ_i) - ∏ W_i - ∑ P_{>i} Δ_i P_{<i}‖ ≤ ∏(a_i + b_i) - ∏ a_i - ∑ b_i ∏_{j≠i} a_j`,
   corollaries `e^ρ - 1 - ρ` (identity chains) and `e^a (e^ρ - 1 - ρ)` (residual chains), plus
   the exponential `c^{L-2}` failure witness for uncontrolled absolute caps.
2. **Simplicial Contraction & Quantitative Anti-Absorption (`res_drop`, `anti_absorb`):**
   Proves exact multi-layer contraction `‖dY - R‖ ≤ [1 - τ(1 - ε̄ - ζ)] ‖R‖`, quantitative
   per-layer output participation `‖u_i‖ ≥ (α_0 / L)(1 - c_i ‖R‖) ‖R‖` preventing Natural PC
   target absorption, and quadratic iteration `r_t ≤ C⁻¹ (C r_0)^{2^t}`.
3. **Exact Common Token-Space Transport & Realizability (`token_push`, `row_realize`):**
   Proves `H_L^+ = H_L ∏_{i < L} (I + α_i C)` (all transport factors commute even when the weight
   matrices do not!) and the exact realizability equivalence `(∃ A, A X = D) ↔ ker X ⊆ ker D`.
4. **Derivative-Free Nonlinear Depth Remainder (`nonlin_rem`, `nonlin_depth`, `abs_fail`):**
   Proves the nonlinear multi-layer remainder bound using only comparison linear maps (zero
   derivative queries), its depth-independent `(c e^{3a} + q e^{2a}) δ²` specialization, and the
   `|x|` counterexample proving Lipschitz continuity alone cannot yield a quadratic remainder.
5. **Discriminative Centered-Logit Cross-Entropy Comparison (`ce_quad`):**
   Proves `(p_min / 2) ‖z - z_*‖² ≤ CE(q, z) - CE(q, z_*) ≤ (p_max / 2) ‖z - z_*‖²` on any
   centered logit segment with probabilities in `[p_min, p_max]`.
-/

namespace BauxResearch.Optimization.ChainTrust

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. Exact Noncommutative Rectangular Product Expansion (`prod_rem`, `id_rem`, `res_rem`) -/

section ProductChain

/-- Ordered composition `W_{L-1} ∘ ... ∘ W_0 : E 0 →L[ℝ] E (Fin.last L)` over an arbitrary
rectangular chain of normed spaces `E : Fin (L + 1) → Type*`. -/
def chainProd : {L : ℕ} → {E : Fin (L + 1) → Type*} →
    [∀ i, NormedAddCommGroup (E i)] → [∀ i, NormedSpace ℝ (E i)] →
    ((i : Fin L) → E i.castSucc →L[ℝ] E i.succ) → (E 0 →L[ℝ] E (Fin.last L))
  | 0, _, _, _, _ => ContinuousLinearMap.id ℝ _
  | L + 1, E, _, _, W =>
      (W (Fin.last L)).comp
        (chainProd (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc))

/-- Exact first-order Fréchet sum `∑_{i < L} P_{>i} ∘ Δ_i ∘ P_{<i}` for a rectangular chain. -/
def chainLin : {L : ℕ} → {E : Fin (L + 1) → Type*} →
    [∀ i, NormedAddCommGroup (E i)] → [∀ i, NormedSpace ℝ (E i)] →
    ((i : Fin L) → E i.castSucc →L[ℝ] E i.succ) →
    ((i : Fin L) → E i.castSucc →L[ℝ] E i.succ) → (E 0 →L[ℝ] E (Fin.last L))
  | 0, _, _, _, _, _ => 0
  | L + 1, E, _, _, W, Δ =>
      (W (Fin.last L)).comp
        (chainLin (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc) (fun i ↦ Δ i.castSucc)) +
      (Δ (Fin.last L)).comp
        (chainProd (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc))

/-- Scalar first-order sum `∑_i b_i ∏_{j ≠ i} a_j`. -/
def scalarLin {L : ℕ} (a b : Fin L → ℝ) : ℝ :=
  ∑ i : Fin L, b i * ∏ j ∈ Finset.univ.erase i, a j

lemma prod_le : ∀ {L : ℕ} {E : Fin (L + 1) → Type*}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℝ (E i)]
    (W : (i : Fin L) → E i.castSucc →L[ℝ] E i.succ) (a : Fin L → ℝ),
    (∀ i, 0 ≤ a i) → (∀ i, ‖W i‖ ≤ a i) →
    ‖chainProd W‖ ≤ ∏ i : Fin L, a i
  | 0, _, _, _, _, _, _, _ => by
      simp only [chainProd, Finset.univ_eq_empty, Finset.prod_empty]
      exact ContinuousLinearMap.norm_id_le
  | L + 1, E, _, _, W, a, ha, hW => by
      simp only [chainProd]
      have ih := prod_le (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)
        (fun i ↦ a i.castSucc) (fun i ↦ ha i.castSucc) (fun i ↦ hW i.castSucc)
      have h1 : ‖(W (Fin.last L)).comp (chainProd (E := fun i ↦ E i.castSucc)
          (fun i ↦ W i.castSucc))‖ ≤
          ‖W (Fin.last L)‖ * ‖chainProd (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)‖ :=
        ContinuousLinearMap.opNorm_comp_le _ _
      have h2 : ‖W (Fin.last L)‖ * ‖chainProd (E := fun i ↦ E i.castSucc)
          (fun i ↦ W i.castSucc)‖ ≤ a (Fin.last L) * ∏ i : Fin L, a i.castSucc :=
        mul_le_mul (hW (Fin.last L)) ih (norm_nonneg _) (ha (Fin.last L))
      rw [Fin.prod_univ_castSucc, mul_comm]
      exact h1.trans h2

lemma scalin_succ {L : ℕ} (a b : Fin (L + 1) → ℝ) :
    scalarLin a b =
      a (Fin.last L) * scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc) +
        b (Fin.last L) * ∏ i : Fin L, a i.castSucc := by
  unfold scalarLin
  rw [Fin.sum_univ_castSucc, Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i _ ↦ ?_
    have hProd : ∏ j ∈ Finset.univ.erase i.castSucc, a j =
        a (Fin.last L) * ∏ j ∈ Finset.univ.erase i, a j.castSucc := by
      have hMem : Fin.last L ∈ Finset.univ.erase i.castSucc :=
        Finset.mem_erase.mpr ⟨(Fin.castSucc_lt_last i).ne', Finset.mem_univ _⟩
      rw [← Finset.mul_prod_erase _ _ hMem]
      congr 1
      refine Finset.prod_bij (fun (j : Fin (L + 1)) hj ↦
        ⟨j.val, by
          have hne : j ≠ Fin.last L := (Finset.mem_erase.mp hj).1
          have hlt := j.isLt
          have hne' : j.val ≠ L := fun h ↦ hne (Fin.ext h)
          omega⟩) ?_ ?_ ?_ ?_
      · intro j hj
        simp only [Finset.mem_erase, Finset.mem_univ, and_true]
        intro hEq
        have hne : j ≠ i.castSucc := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
        apply hne
        exact Fin.ext (by simpa using congrArg Fin.val hEq)
      · intro j₁ _ j₂ _ hEq
        exact Fin.ext (by simpa using congrArg Fin.val hEq)
      · intro k hk
        refine ⟨k.castSucc, ?_, Fin.ext rfl⟩
        rw [Finset.mem_erase, Finset.mem_erase]
        refine ⟨(Fin.castSucc_lt_last k).ne, ?_, Finset.mem_univ _⟩
        intro hEq
        have hne : k ≠ i := (Finset.mem_erase.mp hk).1
        exact hne (Fin.castSucc_injective L hEq)
      · intro j _
        rfl
    rw [hProd]; ring
  · congr 1
    refine Finset.prod_bij (fun (j : Fin (L + 1)) hj ↦
      ⟨j.val, by
        have hne : j ≠ Fin.last L := (Finset.mem_erase.mp hj).1
        have hlt := j.isLt
        have hne' : j.val ≠ L := fun h ↦ hne (Fin.ext h)
        omega⟩) ?_ ?_ ?_ ?_
    · intro _ _; exact Finset.mem_univ _
    · intro j₁ _ j₂ _ hEq; exact Fin.ext (by simpa using congrArg Fin.val hEq)
    · intro k _
      exact ⟨k.castSucc, Finset.mem_erase.mpr ⟨(Fin.castSucc_lt_last k).ne, Finset.mem_univ _⟩,
        Fin.ext rfl⟩
    · intro _ _; rfl

lemma lin_le : ∀ {L : ℕ} {E : Fin (L + 1) → Type*}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℝ (E i)]
    (W Δ : (i : Fin L) → E i.castSucc →L[ℝ] E i.succ) (a b : Fin L → ℝ),
    (∀ i, 0 ≤ a i) → (∀ i, 0 ≤ b i) → (∀ i, ‖W i‖ ≤ a i) → (∀ i, ‖Δ i‖ ≤ b i) →
    ‖chainLin W Δ‖ ≤ scalarLin a b
  | 0, _, _, _, _, _, _, _, _, _, _, _ => by
      simp [chainLin, scalarLin]
  | L + 1, E, _, _, W, Δ, a, b, ha, hb, hW, hΔ => by
      simp only [chainLin]
      rw [scalin_succ]
      have ihL := lin_le (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)
        (fun i ↦ Δ i.castSucc) (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)
        (fun i ↦ ha i.castSucc) (fun i ↦ hb i.castSucc)
        (fun i ↦ hW i.castSucc) (fun i ↦ hΔ i.castSucc)
      have ihP := prod_le (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)
        (fun i ↦ a i.castSucc) (fun i ↦ ha i.castSucc) (fun i ↦ hW i.castSucc)
      have h1 : ‖(W (Fin.last L)).comp (chainLin (E := fun i ↦ E i.castSucc)
          (fun i ↦ W i.castSucc) (fun i ↦ Δ i.castSucc))‖ ≤
          a (Fin.last L) * scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc) :=
        (ContinuousLinearMap.opNorm_comp_le _ _).trans
          (mul_le_mul (hW (Fin.last L)) ihL (norm_nonneg _) (ha (Fin.last L)))
      have h2 : ‖(Δ (Fin.last L)).comp (chainProd (E := fun i ↦ E i.castSucc)
          (fun i ↦ W i.castSucc))‖ ≤
          b (Fin.last L) * ∏ i : Fin L, a i.castSucc :=
        (ContinuousLinearMap.opNorm_comp_le _ _).trans
          (mul_le_mul (hΔ (Fin.last L)) ihP (norm_nonneg _) (hb (Fin.last L)))
      exact (norm_add_le _ _).trans (add_le_add h1 h2)

/-- **Theorem E (Exact Rectangular Noncommutative Product Expansion Remainder):**
For arbitrary finite-dimensional normed spaces `E_0, ..., E_L` and arbitrary noncommuting maps
`W_i, Δ_i : E_i →L[ℝ] E_{i+1}` with `‖W_i‖ ≤ a_i`, `‖Δ_i‖ ≤ b_i`,
`‖∏ (W_i + Δ_i) - ∏ W_i - ∑ P_{>i} Δ_i P_{<i}‖ ≤ ∏ (a_i + b_i) - ∏ a_i - ∑ b_i ∏_{j≠i} a_j`. -/
theorem prod_rem : ∀ {L : ℕ} {E : Fin (L + 1) → Type*}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℝ (E i)]
    (W Δ : (i : Fin L) → E i.castSucc →L[ℝ] E i.succ) (a b : Fin L → ℝ),
    (∀ i, 0 ≤ a i) → (∀ i, 0 ≤ b i) → (∀ i, ‖W i‖ ≤ a i) → (∀ i, ‖Δ i‖ ≤ b i) →
    ‖chainProd (fun i ↦ W i + Δ i) - chainProd W - chainLin W Δ‖ ≤
      (∏ i : Fin L, (a i + b i)) - (∏ i : Fin L, a i) - scalarLin a b
  | 0, _, _, _, _, _, _, _, _, _, _, _ => by
      simp [chainProd, chainLin, scalarLin]
  | L + 1, E, _, _, W, Δ, a, b, ha, hb, hW, hΔ => by
      set P := chainProd (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)
      set Pp := chainProd (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc + Δ i.castSucc)
      set Ln := chainLin (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc) (fun i ↦ Δ i.castSucc)
      set R := Pp - P - Ln
      have hPp : Pp = P + Ln + R := by dsimp only [R]; abel
      have hRemEq : chainProd (fun i ↦ W i + Δ i) - chainProd W - chainLin W Δ =
          (W (Fin.last L)).comp R + (Δ (Fin.last L)).comp Ln + (Δ (Fin.last L)).comp R := by
        show (W (Fin.last L) + Δ (Fin.last L)).comp Pp -
            (W (Fin.last L)).comp P - ((W (Fin.last L)).comp Ln + (Δ (Fin.last L)).comp P) =
          (W (Fin.last L)).comp R + (Δ (Fin.last L)).comp Ln + (Δ (Fin.last L)).comp R
        rw [hPp]
        ext x
        simp only [sub_apply, add_apply, ContinuousLinearMap.comp_apply, map_add]
        abel
      have ihR := prod_rem (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)
        (fun i ↦ Δ i.castSucc) (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)
        (fun i ↦ ha i.castSucc) (fun i ↦ hb i.castSucc)
        (fun i ↦ hW i.castSucc) (fun i ↦ hΔ i.castSucc)
      have ihL := lin_le (E := fun i ↦ E i.castSucc) (fun i ↦ W i.castSucc)
        (fun i ↦ Δ i.castSucc) (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)
        (fun i ↦ ha i.castSucc) (fun i ↦ hb i.castSucc)
        (fun i ↦ hW i.castSucc) (fun i ↦ hΔ i.castSucc)
      have hT1 : ‖(W (Fin.last L)).comp R‖ ≤
          a (Fin.last L) * ((∏ i : Fin L, (a i.castSucc + b i.castSucc)) -
            (∏ i : Fin L, a i.castSucc) -
            scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)) :=
        (ContinuousLinearMap.opNorm_comp_le _ _).trans
          (mul_le_mul (hW (Fin.last L)) ihR (norm_nonneg _) (ha (Fin.last L)))
      have hT2 : ‖(Δ (Fin.last L)).comp Ln‖ ≤
          b (Fin.last L) * scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc) :=
        (ContinuousLinearMap.opNorm_comp_le _ _).trans
          (mul_le_mul (hΔ (Fin.last L)) ihL (norm_nonneg _) (hb (Fin.last L)))
      have hT3 : ‖(Δ (Fin.last L)).comp R‖ ≤
          b (Fin.last L) * ((∏ i : Fin L, (a i.castSucc + b i.castSucc)) -
            (∏ i : Fin L, a i.castSucc) -
            scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)) :=
        (ContinuousLinearMap.opNorm_comp_le _ _).trans
          (mul_le_mul (hΔ (Fin.last L)) ihR (norm_nonneg _) (hb (Fin.last L)))
      have hTri : ‖(W (Fin.last L)).comp R + (Δ (Fin.last L)).comp Ln +
          (Δ (Fin.last L)).comp R‖ ≤
          ‖(W (Fin.last L)).comp R‖ + ‖(Δ (Fin.last L)).comp Ln‖ +
            ‖(Δ (Fin.last L)).comp R‖ :=
        (norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
      rw [hRemEq, Fin.prod_univ_castSucc, Fin.prod_univ_castSucc, scalin_succ]
      have hAlg : a (Fin.last L) * ((∏ i : Fin L, (a i.castSucc + b i.castSucc)) -
            (∏ i : Fin L, a i.castSucc) -
            scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)) +
          b (Fin.last L) * scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc) +
          b (Fin.last L) * ((∏ i : Fin L, (a i.castSucc + b i.castSucc)) -
            (∏ i : Fin L, a i.castSucc) -
            scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc)) =
          (∏ i : Fin L, (a i.castSucc + b i.castSucc)) * (a (Fin.last L) + b (Fin.last L)) -
            (∏ i : Fin L, a i.castSucc) * a (Fin.last L) -
            (a (Fin.last L) * scalarLin (fun i ↦ a i.castSucc) (fun i ↦ b i.castSucc) +
              b (Fin.last L) * ∏ i : Fin L, a i.castSucc) := by ring
      exact hTri.trans ((add_le_add (add_le_add hT1 hT2) hT3).trans_eq hAlg)

lemma prod_mono {ι : Type*} [DecidableEq ι] (s : Finset ι) (f g : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have hfa : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hfga : f a ≤ g a := hfg a (Finset.mem_insert_self a s)
    have hPs : 0 ≤ ∏ i ∈ s, f i := Finset.prod_nonneg fun i hi ↦ hf i (Finset.mem_insert_of_mem hi)
    have hI := ih (fun i hi ↦ hf i (Finset.mem_insert_of_mem hi))
      (fun i hi ↦ hfg i (Finset.mem_insert_of_mem hi))
    exact mul_le_mul hfga hI hPs (hfa.trans hfga)

lemma prod_sum : ∀ {L : ℕ} (z : Fin L → ℝ),
    (∀ i, 0 ≤ z i) → 1 + ∑ i : Fin L, z i ≤ ∏ i : Fin L, (1 + z i)
  | 0, _, _ => by simp
  | k + 1, z, hz => by
      rw [Fin.sum_univ_castSucc, Fin.prod_univ_castSucc]
      have h1 := prod_sum (fun i : Fin k ↦ z i.castSucc) (fun i ↦ hz i.castSucc)
      have hzn := hz (Fin.last k)
      have hsn : 0 ≤ ∑ i : Fin k, z i.castSucc := Finset.sum_nonneg fun i _ ↦ hz i.castSucc
      nlinarith

lemma scarem_mono : ∀ {L : ℕ} (x y : Fin L → ℝ),
    (∀ i, 0 ≤ x i) → (∀ i, x i ≤ y i) →
    (∏ i : Fin L, (1 + x i)) - 1 - (∑ i : Fin L, x i) ≤
      (∏ i : Fin L, (1 + y i)) - 1 - (∑ i : Fin L, y i)
  | 0, _, _, _, _ => by simp
  | L + 1, x, y, hx, hxy => by
      have ih := scarem_mono (fun i : Fin L ↦ x i.castSucc) (fun i ↦ y i.castSucc)
        (fun i ↦ hx i.castSucc) (fun i ↦ hxy i.castSucc)
      have hS : ∑ i : Fin L, x i.castSucc ≤ ∑ i : Fin L, y i.castSucc :=
        Finset.sum_le_sum fun i _ ↦ hxy i.castSucc
      have hSnn : 0 ≤ ∑ i : Fin L, x i.castSucc := Finset.sum_nonneg fun i _ ↦ hx i.castSucc
      have hRemNN : 0 ≤ (∏ i : Fin L, (1 + x i.castSucc)) - 1 - ∑ i : Fin L, x i.castSucc := by
        linarith [prod_sum (fun i : Fin L ↦ x i.castSucc) (fun i ↦ hx i.castSucc)]
      have hLast := hxy (Fin.last L)
      have hLx := hx (Fin.last L)
      rw [Fin.prod_univ_castSucc, Fin.prod_univ_castSucc,
        Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
      nlinarith

lemma exprem_mono {s ρ : ℝ} (hs : 0 ≤ s) (hsρ : s ≤ ρ) :
    Real.exp s - 1 - s ≤ Real.exp ρ - 1 - ρ := by
  have hMono : MonotoneOn (fun t : ℝ ↦ Real.exp t - 1 - t) (Set.Icc s ρ) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc s ρ) ?_ ?_ ?_
    · exact ((Real.continuous_exp.sub continuous_const).sub continuous_id).continuousOn
    · exact ((Real.differentiable_exp.sub (differentiable_const 1)).sub
        differentiable_id).differentiableOn
    · intro t ht
      have hdt : HasDerivAt (fun x : ℝ ↦ Real.exp x - 1 - x) (Real.exp t - 1) t := by
        have h1 := (Real.hasDerivAt_exp t).fun_sub (hasDerivAt_const t (1 : ℝ))
        have h2 := h1.fun_sub (hasDerivAt_id t)
        simpa using h2
      rw [hdt.deriv]
      have ht0 : 0 ≤ t := hs.trans (interior_subset ht).1
      linarith [Real.add_one_le_exp t]
  exact hMono ⟨le_rfl, hsρ⟩ ⟨hsρ, le_rfl⟩ hsρ

/-- **Corollary E1 (Noncommutative Identity-Chain Remainder):**
For `W_i = id` on a common normed space `V` and arbitrary noncommuting `Δ_i : V →L[ℝ] V` with
`∑ ‖Δ_i‖ ≤ ρ`, `‖∏ (I + Δ_i) - I - ∑ Δ_i‖ ≤ exp(ρ) - 1 - ρ`. -/
theorem id_rem {L : ℕ} {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (Δ : Fin L → V →L[ℝ] V) {ρ : ℝ} (hρ : ∑ i : Fin L, ‖Δ i‖ ≤ ρ) :
    ‖chainProd (E := fun _ : Fin (L + 1) ↦ V) (fun i ↦ ContinuousLinearMap.id ℝ V + Δ i) -
      chainProd (E := fun _ : Fin (L + 1) ↦ V) (fun _ ↦ ContinuousLinearMap.id ℝ V) -
      chainLin (E := fun _ : Fin (L + 1) ↦ V) (fun _ ↦ ContinuousLinearMap.id ℝ V) Δ‖ ≤
      Real.exp ρ - 1 - ρ := by
  have hMain := prod_rem (E := fun _ : Fin (L + 1) ↦ V)
    (fun _ ↦ ContinuousLinearMap.id ℝ V) Δ (fun _ ↦ (1 : ℝ)) (fun i ↦ ‖Δ i‖)
    (fun _ ↦ zero_le_one) (fun i ↦ norm_nonneg (Δ i))
    (fun _ ↦ ContinuousLinearMap.norm_id_le) (fun _ ↦ le_rfl)
  have hSc : scalarLin (fun _ : Fin L ↦ (1 : ℝ)) (fun i ↦ ‖Δ i‖) = ∑ i : Fin L, ‖Δ i‖ := by
    unfold scalarLin; simp
  have hProd1 : (∏ _i : Fin L, (1 : ℝ)) = 1 := by simp
  rw [hSc, hProd1] at hMain
  have hExp : ∏ i : Fin L, (1 + ‖Δ i‖) ≤ Real.exp (∑ i : Fin L, ‖Δ i‖) := by
    rw [Real.exp_sum]
    exact prod_mono Finset.univ _ _ (fun i _ ↦ by positivity) fun i _ ↦ by
      linarith [Real.add_one_le_exp ‖Δ i‖]
  have hsNN : 0 ≤ ∑ i : Fin L, ‖Δ i‖ := Finset.sum_nonneg fun i _ ↦ norm_nonneg _
  have hMono := exprem_mono hsNN hρ
  linarith

/-- **Corollary E2 (Noncommutative Residual-Chain Remainder):**
For residual layers `W_i = I + A_i` with `∑ ‖A_i‖ ≤ a` and `∑ ‖Δ_i‖ ≤ ρ`,
`‖∏ (I + A_i + Δ_i) - ∏ (I + A_i) - ∑ P_{>i} Δ_i P_{<i}‖ ≤ exp(a) (exp(ρ) - 1 - ρ)`. -/
theorem res_rem {L : ℕ} {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (A Δ : Fin L → V →L[ℝ] V) {a ρ : ℝ}
    (ha : ∑ i : Fin L, ‖A i‖ ≤ a) (hρ : ∑ i : Fin L, ‖Δ i‖ ≤ ρ) :
    let W : Fin L → V →L[ℝ] V := fun i ↦ ContinuousLinearMap.id ℝ V + A i
    ‖chainProd (E := fun _ : Fin (L + 1) ↦ V) (fun i ↦ W i + Δ i) -
      chainProd (E := fun _ : Fin (L + 1) ↦ V) W -
      chainLin (E := fun _ : Fin (L + 1) ↦ V) W Δ‖ ≤
      Real.exp a * (Real.exp ρ - 1 - ρ) := by
  intro W
  let ai : Fin L → ℝ := fun i ↦ 1 + ‖A i‖
  let bi : Fin L → ℝ := fun i ↦ ‖Δ i‖
  have hai : ∀ i, 1 ≤ ai i := fun i ↦ by dsimp only [ai]; linarith [norm_nonneg (A i)]
  have haiPos : ∀ i, 0 < ai i := fun i ↦ by linarith [hai i]
  have hWnorm : ∀ i, ‖W i‖ ≤ ai i := fun i ↦ by
    dsimp only [W, ai]
    exact (norm_add_le _ _).trans (add_le_add ContinuousLinearMap.norm_id_le le_rfl)
  have hMain := prod_rem (E := fun _ : Fin (L + 1) ↦ V) W Δ ai bi
    (fun i ↦ (haiPos i).le) (fun i ↦ norm_nonneg (Δ i)) hWnorm (fun _ ↦ le_rfl)
  set P := ∏ i : Fin L, ai i
  have hPpos : 0 < P := Finset.prod_pos fun i _ ↦ haiPos i
  let xi : Fin L → ℝ := fun i ↦ bi i / ai i
  have hFact : (∏ i : Fin L, (ai i + bi i)) - P - scalarLin ai bi =
      P * ((∏ i : Fin L, (1 + xi i)) - 1 - ∑ i : Fin L, xi i) := by
    have h1 : ∏ i : Fin L, (ai i + bi i) = P * ∏ i : Fin L, (1 + xi i) := by
      dsimp only [P, xi]
      rw [← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun i _ ↦ ?_
      field_simp [(haiPos i).ne']
    have h2 : scalarLin ai bi = P * ∑ i : Fin L, xi i := by
      unfold scalarLin
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      have hPe : P = ai i * ∏ j ∈ Finset.univ.erase i, ai j :=
        (Finset.mul_prod_erase Finset.univ ai (Finset.mem_univ i)).symm
      rw [hPe]
      dsimp only [xi]
      field_simp [(haiPos i).ne']
    rw [h1, h2]; ring
  have hXleB : ∀ i, xi i ≤ bi i := fun i ↦ by
    dsimp only [xi]
    exact div_le_self (norm_nonneg _) (hai i)
  have hMono1 := scarem_mono xi bi (fun i ↦ div_nonneg (norm_nonneg _) (haiPos i).le) hXleB
  have hExpB : ∏ i : Fin L, (1 + bi i) ≤ Real.exp (∑ i : Fin L, bi i) := by
    rw [Real.exp_sum]
    exact prod_mono Finset.univ _ _ (fun i _ ↦ by positivity) fun i _ ↦ by
      linarith [Real.add_one_le_exp (bi i)]
  have hMono2 := exprem_mono (Finset.sum_nonneg fun i _ ↦ norm_nonneg (Δ i)) hρ
  have hRemLe : (∏ i : Fin L, (1 + xi i)) - 1 - ∑ i : Fin L, xi i ≤ Real.exp ρ - 1 - ρ := by
    linarith [hMono1, hExpB, hMono2]
  have hPleExp : P ≤ Real.exp a := by
    have h1 : P ≤ Real.exp (∑ i : Fin L, ‖A i‖) := by
      rw [Real.exp_sum]
      exact prod_mono Finset.univ _ _ (fun i _ ↦ (haiPos i).le) fun i _ ↦ by
        dsimp only [ai]; linarith [Real.add_one_le_exp ‖A i‖]
    exact h1.trans (Real.exp_le_exp.mpr ha)
  have hExpRemNN : 0 ≤ Real.exp ρ - 1 - ρ := by linarith [Real.add_one_le_exp ρ]
  rw [hFact] at hMain
  exact hMain.trans ((mul_le_mul_of_nonneg_left hRemLe hPpos.le).trans
    (mul_le_mul_of_nonneg_right hPleExp hExpRemNN))

/-- Exponential depth-amplification failure witness for uncontrolled absolute caps:
for `W_i = c I` (`c > 1`) and `Δ_i = (ρ / L) I` (`L ≥ 2`), the exact second-order term
`(L (L - 1) / 2) c^{L-2} (ρ / L)²` is bounded below by `(1/4) c^{L-2} ρ²` and grows
exponentially in `L`. -/
theorem chain_blowup {L : ℕ} (hL : 2 ≤ L) {c ρ : ℝ} (hc : 1 < c) (hρ : 0 < ρ) :
    (1 / 4 : ℝ) * c ^ (L - 2) * ρ ^ 2 ≤
      ((L : ℝ) * ((L : ℝ) - 1) / 2) * c ^ (L - 2) * (ρ / (L : ℝ)) ^ 2 := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  have hLge2 : (2 : ℝ) ≤ L := by exact_mod_cast hL
  have hCnn : 0 ≤ c ^ (L - 2) := pow_nonneg (by linarith) _
  have hRatio : (1 / 4 : ℝ) ≤ ((L : ℝ) - 1) / (2 * (L : ℝ)) := by
    rw [div_le_div_iff₀ (by norm_num) (by positivity)]
    linarith
  have hEq : ((L : ℝ) * ((L : ℝ) - 1) / 2) * c ^ (L - 2) * (ρ / (L : ℝ)) ^ 2 =
      (((L : ℝ) - 1) / (2 * (L : ℝ))) * c ^ (L - 2) * ρ ^ 2 := by
    field_simp [hLpos.ne']
  rw [hEq]
  have hMul : 0 ≤ c ^ (L - 2) * ρ ^ 2 := mul_nonneg hCnn (sq_nonneg ρ)
  nlinarith

end ProductChain

/-! ### 2. Simplicial Contraction & Quantitative Anti-Absorption (`res_drop`, `anti_absorb`) -/

section Simplicial

/-- **Theorem F (Simplicial Multi-Layer Contraction with Explicit Defects):**
With `∑ α_i = 1` (`α_i ≥ 0`), `0 < τ ≤ 1`, per-layer output-space defect
`‖u_i - (τ α_i) • R‖ ≤ τ α_i ε_i ‖R‖`, and nonlinear cross-layer remainder
`‖dY - ∑ u_i‖ ≤ τ ζ ‖R‖`, proves `‖dY - R‖ ≤ [1 - τ(1 - ∑ α_i ε_i - ζ)] ‖R‖`. -/
theorem res_drop {ι V : Type*} [Fintype ι] [NormedAddCommGroup V] [NormedSpace ℝ V]
    (α ε : ι → ℝ) (hαsum : ∑ i : ι, α i = 1)
    {τ ζ : ℝ} (hτ0 : 0 ≤ τ) (hτ1 : τ ≤ 1)
    (R dY : V) (u : ι → V)
    (hLoc : ∀ i, ‖u i - (τ * α i) • R‖ ≤ τ * α i * ε i * ‖R‖)
    (hRem : ‖dY - ∑ i : ι, u i‖ ≤ τ * ζ * ‖R‖) :
    ‖dY - R‖ ≤ (1 - τ * (1 - (∑ i : ι, α i * ε i) - ζ)) * ‖R‖ := by
  have hSplit : dY - R =
      (-(1 - τ)) • R + (∑ i : ι, (u i - (τ * α i) • R)) + (dY - ∑ i : ι, u i) := by
    have hSumR : ∑ i : ι, (τ * α i) • R = τ • R := by
      rw [← Finset.sum_smul, ← Finset.mul_sum, hαsum, mul_one]
    rw [Finset.sum_sub_distrib, hSumR, neg_smul, sub_smul, one_smul]
    abel
  have h1 : ‖(-(1 - τ)) • R‖ = (1 - τ) * ‖R‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg (by linarith)]
  have h2 : ‖∑ i : ι, (u i - (τ * α i) • R)‖ ≤ τ * (∑ i : ι, α i * ε i) * ‖R‖ := by
    calc
      ‖∑ i : ι, (u i - (τ * α i) • R)‖
        ≤ ∑ i : ι, ‖u i - (τ * α i) • R‖ := norm_sum_le _ _
      _ ≤ ∑ i : ι, τ * α i * ε i * ‖R‖ := Finset.sum_le_sum fun i _ ↦ hLoc i
      _ = τ * (∑ i : ι, α i * ε i) * ‖R‖ := by
            rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ ↦ by ring
  have hTri : ‖dY - R‖ ≤ ‖(-(1 - τ)) • R‖ + ‖∑ i : ι, (u i - (τ * α i) • R)‖ +
      ‖dY - ∑ i : ι, u i‖ := by
    rw [hSplit]
    exact (norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
  have _ := hτ0
  linarith [hTri, h1, h2, hRem]

/-- **Theorem G (Quantitative Non-Absorption & Quadratic Functional Convergence):**
At full step `τ = 1`, `α_i ≥ α_0 / L`, `ε_i ≤ c_i ‖R‖`, and quadratic remainder
`‖dY - ∑ u_i‖ ≤ (1/2) e^{a + ρ} K² Xn ‖R‖²`:
(1) One-step quadratic contraction `‖dY - R‖ ≤ C ‖R‖²`;
(2) Quantitative anti-absorption on EVERY layer `i`: `‖u_i‖ ≥ (α_0 / L)(1 - c_i ‖R‖) ‖R‖`;
(3) Multi-step quadratic decay `r_t ≤ C⁻¹ (C r_0)^{2^t}` from `r_{t+1} ≤ C r_t²`. -/
theorem anti_absorb {ι V : Type*} [Fintype ι] [NormedAddCommGroup V] [NormedSpace ℝ V]
    (α c : ι → ℝ) (hαnn : ∀ i, 0 ≤ α i) (hαsum : ∑ i : ι, α i = 1)
    {L : ℕ} (hL : 0 < L) {α0 a ρ K Xn : ℝ}
    (hFloor : ∀ i, α0 / (L : ℝ) ≤ α i)
    (R dY : V) (u : ι → V)
    (hLoc : ∀ i, ‖u i - α i • R‖ ≤ α i * (c i * ‖R‖) * ‖R‖)
    (hRem : ‖dY - ∑ i : ι, u i‖ ≤ (1 / 2 : ℝ) * Real.exp (a + ρ) * K ^ 2 * Xn * ‖R‖ ^ 2) :
    let C := (∑ i : ι, α i * c i) + (1 / 2 : ℝ) * Real.exp (a + ρ) * K ^ 2 * Xn
    ‖dY - R‖ ≤ C * ‖R‖ ^ 2 ∧
    (∀ i, 0 ≤ 1 - c i * ‖R‖ → (α0 / (L : ℝ)) * (1 - c i * ‖R‖) * ‖R‖ ≤ ‖u i‖) ∧
    (∀ (r : ℕ → ℝ), 0 < C → (∀ t, 0 ≤ r t) → (∀ t, r (t + 1) ≤ C * r t ^ 2) →
      ∀ t : ℕ, r t ≤ C⁻¹ * (C * r 0) ^ (2 ^ t)) := by
  intro C
  have _ := hL
  refine ⟨?_, ?_, ?_⟩
  · have hDrop := res_drop α (fun i ↦ c i * ‖R‖) hαsum zero_le_one le_rfl R dY u
      (fun i ↦ by simpa only [one_mul] using hLoc i)
      (by
        have hEq : 1 * ((1 / 2 : ℝ) * Real.exp (a + ρ) * K ^ 2 * Xn * ‖R‖) * ‖R‖ =
            (1 / 2 : ℝ) * Real.exp (a + ρ) * K ^ 2 * Xn * ‖R‖ ^ 2 := by ring
        rw [hEq]; exact hRem)
    have hSumC : ∑ i : ι, α i * (c i * ‖R‖) = (∑ i : ι, α i * c i) * ‖R‖ := by
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun i _ ↦ by ring
    rw [hSumC] at hDrop
    have hRhs : (1 - 1 * (1 - (∑ i : ι, α i * c i) * ‖R‖ -
        (1 / 2 : ℝ) * Real.exp (a + ρ) * K ^ 2 * Xn * ‖R‖)) * ‖R‖ = C * ‖R‖ ^ 2 := by
      dsimp only [C]; ring
    linarith [hDrop, hRhs]
  · intro i hNonneg
    have hRev : ‖α i • R‖ - ‖u i‖ ≤ ‖α i • R - u i‖ := norm_sub_norm_le _ _
    have hSym : ‖α i • R - u i‖ = ‖u i - α i • R‖ := norm_sub_rev _ _
    have hNorm : ‖α i • R‖ = α i * ‖R‖ := by
      rw [norm_smul, Real.norm_of_nonneg (hαnn i)]
    have hLo : α i * (1 - c i * ‖R‖) * ‖R‖ ≤ ‖u i‖ := by
      have hl := hLoc i
      rw [hSym, hNorm] at hRev
      linarith
    have hMul : (α0 / (L : ℝ)) * (1 - c i * ‖R‖) * ‖R‖ ≤ α i * (1 - c i * ‖R‖) * ‖R‖ := by
      have h1 : (α0 / (L : ℝ)) * (1 - c i * ‖R‖) ≤ α i * (1 - c i * ‖R‖) :=
        mul_le_mul_of_nonneg_right (hFloor i) hNonneg
      exact mul_le_mul_of_nonneg_right h1 (norm_nonneg R)
    exact hMul.trans hLo
  · intro r hCpos hrnn hRec t
    have hMulC : C * r t ≤ (C * r 0) ^ (2 ^ t) := by
      induction t with
      | zero => simp
      | succ k ih =>
        have h1 : C * r (k + 1) ≤ (C * r k) ^ 2 := by
          have := mul_le_mul_of_nonneg_left (hRec k) hCpos.le
          linarith
        have h2 : (C * r k) ^ 2 ≤ ((C * r 0) ^ (2 ^ k)) ^ 2 :=
          pow_le_pow_left₀ (mul_nonneg hCpos.le (hrnn k)) ih 2
        rw [← pow_mul, ← pow_succ] at h2
        exact h1.trans h2
    calc
      r t = C⁻¹ * (C * r t) := by rw [← mul_assoc, inv_mul_cancel₀ hCpos.ne', one_mul]
      _ ≤ C⁻¹ * (C * r 0) ^ (2 ^ t) := mul_le_mul_of_nonneg_left hMulC (inv_nonneg.mpr hCpos.le)

end Simplicial

/-! ### 3. Exact Common Token-Space Transport & Realizability (`token_push`, `row_realize`) -/

section TokenTransport

variable {d m n T : Type*} [Fintype d] [Fintype m] [Fintype n] [Fintype T]
variable [DecidableEq d] [DecidableEq T]

/-- Forward hidden states `H_0 = X`, `H_{i+1} = W_i H_i` across a depth-`L` linear chain. -/
def chainHid {L : ℕ} (W : Fin L → Matrix d d ℝ) (X : Matrix d T ℝ) :
    (i : ℕ) → i ≤ L → Matrix d T ℝ
  | 0, _ => X
  | i + 1, hi => W ⟨i, by omega⟩ * chainHid W X i (by omega)

/-- Commuting token-space transport product `∏_{j < i} (I_T + α_j C)`. -/
def tokProd {L : ℕ} (α : Fin L → ℝ) (C : Matrix T T ℝ) : (i : ℕ) → i ≤ L → Matrix T T ℝ
  | 0, _ => 1
  | i + 1, hi => (1 + α ⟨i, by omega⟩ • C) * tokProd α C i (by omega)

omit [DecidableEq d] in
/-- **Theorem H (Exact Common Token-Space Transport Identity):**
When every layer satisfies the primal token-transport equation `Δ_i H_i = α_i H_{i+1} C`,
simultaneously updating ALL layers gives the exact closed-form trajectory
`H_i^+ = H_i * ∏_{j < i} (I_T + α_j C)` — all transport factors commute even when the weight
matrices `W_i` do NOT commute! -/
theorem token_push {L : ℕ} (W Δ : Fin L → Matrix d d ℝ) (X : Matrix d T ℝ)
    (α : Fin L → ℝ) (C : Matrix T T ℝ)
    (hTrans : ∀ (i : Fin L),
      Δ i * chainHid W X i.val (Nat.le_of_lt i.isLt) =
        α i • (chainHid W X (i.val + 1) i.isLt * C)) :
    ∀ (i : ℕ) (hi : i ≤ L),
      chainHid (fun j ↦ W j + Δ j) X i hi = chainHid W X i hi * tokProd α C i hi := by
  intro i
  induction i with
  | zero =>
    intro hi
    simp [chainHid, tokProd]
  | succ k ih =>
    intro hk
    have hk' : k ≤ L := by omega
    have hIH := ih hk'
    simp only [chainHid, tokProd]
    rw [hIH, Matrix.add_mul, ← Matrix.mul_assoc, ← Matrix.mul_assoc]
    have hTr := hTrans ⟨k, by omega⟩
    dsimp only [chainHid] at hTr
    rw [hTr, Matrix.smul_mul]
    calc
      W ⟨k, by omega⟩ * chainHid W X k hk' * tokProd α C k hk' +
          α ⟨k, by omega⟩ • (W ⟨k, by omega⟩ * chainHid W X k hk' * C * tokProd α C k hk')
        = W ⟨k, by omega⟩ * chainHid W X k hk' * (1 * tokProd α C k hk') +
          W ⟨k, by omega⟩ * chainHid W X k hk' * (α ⟨k, by omega⟩ • C * tokProd α C k hk') := by
            rw [Matrix.one_mul, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc, Matrix.mul_assoc]
      _ = W ⟨k, by omega⟩ * chainHid W X k hk' *
          ((1 + α ⟨k, by omega⟩ • C) * tokProd α C k hk') := by
            rw [← Matrix.mul_add, ← Matrix.add_mul]

omit [Fintype m] [DecidableEq T] in
/-- **Exact Linear Realizability Criterion (`row_realize`):**
Given `X ∈ ℝ^{n × T}` and desired output shift `D ∈ ℝ^{m × T}`, there exists a weight update
`A ∈ ℝ^{m × n}` achieving `A X = D` identically if and only if `ker X ⊆ ker D`. -/
theorem row_realize [DecidableEq n] [DecidableEq m] (X : Matrix n T ℝ) (D : Matrix m T ℝ) :
    (∃ A : Matrix m n ℝ, A * X = D) ↔ (∀ v : T → ℝ, X *ᵥ v = 0 → D *ᵥ v = 0) := by
  constructor
  · rintro ⟨A, hAX⟩ v hv
    rw [← hAX, ← Matrix.mulVec_mulVec, hv, Matrix.mulVec_zero]
  · intro hKer
    have hLe : LinearMap.ker X.mulVecLin ≤ LinearMap.ker D.mulVecLin := fun v hv ↦ by
      simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply] at hv ⊢
      exact hKer v hv
    let qMap : ((T → ℝ) ⧸ LinearMap.ker X.mulVecLin) →ₗ[ℝ] (m → ℝ) :=
      Submodule.liftQ (LinearMap.ker X.mulVecLin) D.mulVecLin hLe
    let rMap : LinearMap.range X.mulVecLin →ₗ[ℝ] (m → ℝ) :=
      qMap.comp (LinearMap.quotKerEquivRange X.mulVecLin).symm.toLinearMap
    obtain ⟨K, hCompl⟩ := Submodule.exists_isCompl (LinearMap.range X.mulVecLin)
    let proj : (n → ℝ) →ₗ[ℝ] LinearMap.range X.mulVecLin :=
      Submodule.projectionOnto _ K hCompl
    let g : (n → ℝ) →ₗ[ℝ] (m → ℝ) := rMap.comp proj
    refine ⟨LinearMap.toMatrix' g, ?_⟩
    apply Matrix.mulVec_injective
    ext v i
    have hEq : (LinearMap.toMatrix' g * X) *ᵥ v = g (X *ᵥ v) := by
      rw [← Matrix.mulVec_mulVec]
      change (Matrix.toLin' (LinearMap.toMatrix' g)) (X *ᵥ v) = g (X *ᵥ v)
      rw [Matrix.toLin'_toMatrix']
    have hVal : g (X *ᵥ v) = D *ᵥ v := by
      have hMem : X *ᵥ v ∈ LinearMap.range X.mulVecLin := ⟨v, rfl⟩
      have hProj : proj (X *ᵥ v) = ⟨X *ᵥ v, hMem⟩ :=
        Submodule.projectionOnto_apply_left hCompl ⟨X *ᵥ v, hMem⟩
      have hSymm : (LinearMap.quotKerEquivRange X.mulVecLin).symm ⟨X *ᵥ v, hMem⟩ =
          Submodule.Quotient.mk v := by
        apply (LinearMap.quotKerEquivRange X.mulVecLin).injective
        rw [LinearEquiv.apply_symm_apply]
        rfl
      change rMap (proj (X *ᵥ v)) = D *ᵥ v
      rw [hProj]
      change qMap ((LinearMap.quotKerEquivRange X.mulVecLin).symm ⟨X *ᵥ v, hMem⟩) = D *ᵥ v
      rw [hSymm]
      rfl
    exact congrFun (hEq.trans hVal) i

end TokenTransport

/-! ### 4. Derivative-Free Nonlinear Depth Remainder (`nonlin_rem`, `nonlin_depth`, `abs_fail`) -/

section NonlinearDepth

/-- Scalar Lipschitz envelope `D_0 = 0`, `D_{i+1} = M_i D_i + ‖b_i‖`. -/
def lipEnv {L : ℕ} (M bNorm : Fin L → ℝ) : (i : ℕ) → i ≤ L → ℝ
  | 0, _ => 0
  | i + 1, hi => M ⟨i, by omega⟩ * lipEnv M bNorm i (by omega) + bNorm ⟨i, by omega⟩

/-- **Theorem I (Derivative-Free Nonlinear Multi-Layer Depth Remainder):**
For arbitrary nonlinear layer maps `f_i, f_i^+ : E_i → E_{i+1}` with comparison linear maps
`A_i` (`‖A_i‖ ≤ a_i`), local shifts `b_i = f_i^+(h_i) - f_i(h_i)`, Lipschitz constants `M_i`, and
second-order regularity `‖f_i^+(h_i + v) - f_i(h_i) - A_i v - b_i‖ ≤ c_i ‖v‖² + q_i ‖v‖`,
the nonlinear deviation `e_i = (h_i^+ - h_i) - ℓ_i` satisfies
`‖e_L‖ ≤ ∑_{i < L} (∏_{j > i} a_j) (c_i D_i² + q_i D_i)` with zero derivative queries. -/
theorem nonlin_rem : ∀ {L : ℕ} {E : Fin (L + 1) → Type*}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℝ (E i)]
    (h hp ell : (i : Fin (L + 1)) → E i)
    (A : (i : Fin L) → E i.castSucc →L[ℝ] E i.succ)
    (b : (i : Fin L) → E i.succ)
    (a M c q : Fin L → ℝ),
    (∀ i, 0 ≤ a i) → (∀ i, 0 ≤ M i) → (∀ i, 0 ≤ c i) → (∀ i, 0 ≤ q i) →
    (∀ i, ‖A i‖ ≤ a i) →
    hp 0 = h 0 → ell 0 = 0 →
    (∀ i : Fin L, ‖(hp i.succ - h i.succ) - b i‖ ≤ M i * ‖hp i.castSucc - h i.castSucc‖) →
    (∀ i : Fin L, ell i.succ = A i (ell i.castSucc) + b i) →
    (∀ i : Fin L, ‖(hp i.succ - h i.succ) - A i (hp i.castSucc - h i.castSucc) - b i‖ ≤
      c i * ‖hp i.castSucc - h i.castSucc‖ ^ 2 + q i * ‖hp i.castSucc - h i.castSucc‖) →
    ‖hp (Fin.last L) - h (Fin.last L)‖ ≤ lipEnv M (fun i ↦ ‖b i‖) L le_rfl ∧
    ‖(hp (Fin.last L) - h (Fin.last L)) - ell (Fin.last L)‖ ≤
      ∑ i : Fin L,
        (∏ j ∈ Finset.univ.filter (fun j : Fin L ↦ i.val < j.val), a j) *
          (c i * lipEnv M (fun k ↦ ‖b k‖) i.val (Nat.le_of_lt i.isLt) ^ 2 +
            q i * lipEnv M (fun k ↦ ‖b k‖) i.val (Nat.le_of_lt i.isLt))
  | 0, _, _, _, h, hp, ell, _, _, _, _, _, _, _, _, _, _, _, h0, he0, _, _, _ => by
      simp [lipEnv, h0, he0]
  | L + 1, E, _, _, h, hp, ell, A, b, a, M, c, q, ha, hM, hc, hq, hA, h0, he0, hLip, hEll, hQuad => by
      have ih := nonlin_rem (E := fun i ↦ E i.castSucc)
        (fun i ↦ h i.castSucc) (fun i ↦ hp i.castSucc) (fun i ↦ ell i.castSucc)
        (fun i ↦ A i.castSucc) (fun i ↦ b i.castSucc)
        (fun i ↦ a i.castSucc) (fun i ↦ M i.castSucc)
        (fun i ↦ c i.castSucc) (fun i ↦ q i.castSucc)
        (fun i ↦ ha i.castSucc) (fun i ↦ hM i.castSucc)
        (fun i ↦ hc i.castSucc) (fun i ↦ hq i.castSucc)
        (fun i ↦ hA i.castSucc) h0 he0
        (fun i ↦ hLip i.castSucc) (fun i ↦ hEll i.castSucc) (fun i ↦ hQuad i.castSucc)
      have hEnvEq : ∀ (k : ℕ) (hk : k ≤ L),
          lipEnv (fun i : Fin L ↦ M i.castSucc) (fun i : Fin L ↦ ‖b i.castSucc‖) k hk =
            lipEnv M (fun i ↦ ‖b i‖) k (by omega) := by
        intro k
        induction k with
        | zero => intro _; rfl
        | succ m ihm =>
          intro hm
          simp only [lipEnv, Fin.castSucc_mk]
          rw [ihm (by omega)]
      have hDprev : ‖hp (Fin.last L).castSucc - h (Fin.last L).castSucc‖ ≤
          lipEnv M (fun i ↦ ‖b i‖) L (by omega) := by
        rw [← hEnvEq L le_rfl]
        exact ih.1
      have hDsucc : ‖hp (Fin.last (L + 1)) - h (Fin.last (L + 1))‖ ≤
          lipEnv M (fun i ↦ ‖b i‖) (L + 1) le_rfl := by
        change ‖hp (Fin.last L).succ - h (Fin.last L).succ‖ ≤ _
        have hEq : hp (Fin.last L).succ - h (Fin.last L).succ =
            ((hp (Fin.last L).succ - h (Fin.last L).succ) - b (Fin.last L)) + b (Fin.last L) := by
          abel
        rw [hEq]
        have h1 : ‖(hp (Fin.last L).succ - h (Fin.last L).succ) - b (Fin.last L) + b (Fin.last L)‖ ≤
            M (Fin.last L) * ‖hp (Fin.last L).castSucc - h (Fin.last L).castSucc‖ +
              ‖b (Fin.last L)‖ :=
          (norm_add_le _ _).trans (add_le_add (hLip (Fin.last L)) le_rfl)
        have h2 : M (Fin.last L) * ‖hp (Fin.last L).castSucc - h (Fin.last L).castSucc‖ +
            ‖b (Fin.last L)‖ ≤
            M (Fin.last L) * lipEnv M (fun i ↦ ‖b i‖) L (by omega) + ‖b (Fin.last L)‖ :=
          add_le_add (mul_le_mul_of_nonneg_left hDprev (hM (Fin.last L))) le_rfl
        simpa only [lipEnv, Fin.last] using h1.trans h2
      refine ⟨hDsucc, ?_⟩
      set dL := hp (Fin.last L).castSucc - h (Fin.last L).castSucc
      set eL := dL - ell (Fin.last L).castSucc
      have hDecomp : (hp (Fin.last (L + 1)) - h (Fin.last (L + 1))) - ell (Fin.last (L + 1)) =
          A (Fin.last L) eL +
            ((hp (Fin.last L).succ - h (Fin.last L).succ) - A (Fin.last L) dL - b (Fin.last L)) := by
        change (hp (Fin.last L).succ - h (Fin.last L).succ) - ell (Fin.last L).succ = _
        rw [hEll (Fin.last L)]
        dsimp only [eL, dL]
        rw [map_sub]
        abel
      have hStepE : ‖(hp (Fin.last (L + 1)) - h (Fin.last (L + 1))) - ell (Fin.last (L + 1))‖ ≤
          a (Fin.last L) * ‖eL‖ +
            (c (Fin.last L) * lipEnv M (fun k ↦ ‖b k‖) L (by omega) ^ 2 +
              q (Fin.last L) * lipEnv M (fun k ↦ ‖b k‖) L (by omega)) := by
        rw [hDecomp]
        have h1 : ‖A (Fin.last L) eL‖ ≤ a (Fin.last L) * ‖eL‖ :=
          (ContinuousLinearMap.le_opNorm _ _).trans
            (mul_le_mul_of_nonneg_right (hA (Fin.last L)) (norm_nonneg _))
        have h2 : ‖(hp (Fin.last L).succ - h (Fin.last L).succ) -
            A (Fin.last L) dL - b (Fin.last L)‖ ≤
            c (Fin.last L) * lipEnv M (fun k ↦ ‖b k‖) L (by omega) ^ 2 +
              q (Fin.last L) * lipEnv M (fun k ↦ ‖b k‖) L (by omega) := by
          have hq1 := hQuad (Fin.last L)
          have hsq : ‖dL‖ ^ 2 ≤ lipEnv M (fun k ↦ ‖b k‖) L (by omega) ^ 2 :=
            pow_le_pow_left₀ (norm_nonneg _) hDprev 2
          exact hq1.trans (add_le_add
            (mul_le_mul_of_nonneg_left hsq (hc (Fin.last L)))
            (mul_le_mul_of_nonneg_left hDprev (hq (Fin.last L))))
        exact (norm_add_le _ _).trans (add_le_add h1 h2)
      have hIHsum := mul_le_mul_of_nonneg_left ih.2 (ha (Fin.last L))
      rw [Fin.sum_univ_castSucc]
      have hEmptyLast : Finset.univ.filter (fun j : Fin (L + 1) ↦ (Fin.last L).val < j.val) = ∅ := by
        ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
          iff_false, not_lt, Fin.val_last]
        omega
      rw [hEmptyLast, Finset.prod_empty, one_mul]
      have hFilter : ∀ i : Fin L,
          a (Fin.last L) *
            (∏ j ∈ Finset.univ.filter (fun j : Fin L ↦ i.val < j.val), a j.castSucc) =
          ∏ j ∈ Finset.univ.filter (fun j : Fin (L + 1) ↦ i.castSucc.val < j.val), a j := by
        intro i
        have hMem : Fin.last L ∈ Finset.univ.filter (fun j : Fin (L + 1) ↦ i.castSucc.val < j.val) := by
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.val_castSucc, Fin.val_last]
          exact i.isLt
        rw [← Finset.mul_prod_erase _ _ hMem]
        congr 1
        refine Finset.prod_bij (fun (j : Fin L) _ ↦ j.castSucc) ?_ ?_ ?_ ?_
        · intro j hj
          simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
          exact ⟨(Fin.castSucc_lt_last j).ne, hj⟩
        · intro j₁ _ j₂ _ hEq; exact Fin.castSucc_injective L hEq
        · intro k hk
          simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and] at hk
          have hlt : k.val < L := by
            have hne : k.val ≠ L := fun h ↦ hk.1 (Fin.ext h)
            have := k.isLt; omega
          refine ⟨⟨k.val, hlt⟩, ?_, Fin.ext rfl⟩
          simp only [Finset.mem_filter, Finset.mem_univ, true_and]
          exact hk.2
        · intro _ _; rfl
      have hLeft : a (Fin.last L) *
          (∑ i : Fin L,
            (∏ j ∈ Finset.univ.filter (fun j : Fin L ↦ i.val < j.val), a j.castSucc) *
              (c i.castSucc * lipEnv (fun k : Fin L ↦ M k.castSucc)
                  (fun k : Fin L ↦ ‖b k.castSucc‖) i.val (Nat.le_of_lt i.isLt) ^ 2 +
                q i.castSucc * lipEnv (fun k : Fin L ↦ M k.castSucc)
                  (fun k : Fin L ↦ ‖b k.castSucc‖) i.val (Nat.le_of_lt i.isLt))) =
          ∑ i : Fin L,
            (∏ j ∈ Finset.univ.filter (fun j : Fin (L + 1) ↦ i.castSucc.val < j.val), a j) *
              (c i.castSucc * lipEnv M (fun k ↦ ‖b k‖) i.castSucc.val (Nat.le_of_lt i.castSucc.isLt) ^ 2 +
                q i.castSucc * lipEnv M (fun k ↦ ‖b k‖) i.castSucc.val (Nat.le_of_lt i.castSucc.isLt)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ ↦ ?_
        rw [hEnvEq i.val (Nat.le_of_lt i.isLt), ← mul_assoc, hFilter i]
        rfl
      have hLastVal : lipEnv M (fun k ↦ ‖b k‖) (Fin.last L).val (Nat.le_of_lt (Fin.last L).isLt) =
          lipEnv M (fun k ↦ ‖b k‖) L (by omega) := rfl
      rw [hLastVal]
      linarith [hStepE, hIHsum, hLeft]

/-- **Depth-Independent Nonlinear Remainder Specialization (`nonlin_depth`):**
When `a_i, M_i ≤ 1 + a/L`, `c_i ≤ c/L`, `q_i ≤ q δ / L`, `‖b_i‖ ≤ δ / L`, proves
`∑_{i < L} (∏_{j > i} a_j)(c_i D_i² + q_i D_i) ≤ (c e^{3a} + q e^{2a}) δ²` uniformly in `L ≥ 1`. -/
theorem nonlin_depth {L : ℕ} (hL : 1 ≤ L) {a c q δ : ℝ}
    (ha0 : 0 ≤ a) (hc0 : 0 ≤ c) (hq0 : 0 ≤ q) (hδ0 : 0 ≤ δ)
    (ai Mi biNorm ci qi : Fin L → ℝ)
    (hai0 : ∀ i, 0 ≤ ai i) (hMi0 : ∀ i, 0 ≤ Mi i) (hbi0 : ∀ i, 0 ≤ biNorm i)
    (hci0 : ∀ i, 0 ≤ ci i) (hqi0 : ∀ i, 0 ≤ qi i)
    (hai : ∀ i, ai i ≤ 1 + a / (L : ℝ))
    (hMi : ∀ i, Mi i ≤ 1 + a / (L : ℝ))
    (hbi : ∀ i, biNorm i ≤ δ / (L : ℝ))
    (hci : ∀ i, ci i ≤ c / (L : ℝ))
    (hqi : ∀ i, qi i ≤ q * δ / (L : ℝ)) :
    ∑ i : Fin L,
      (∏ j ∈ Finset.univ.filter (fun j : Fin L ↦ i.val < j.val), ai j) *
        (ci i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ^ 2 +
          qi i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt)) ≤
      (c * Real.exp (3 * a) + q * Real.exp (2 * a)) * δ ^ 2 := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  have h1a : 1 + a / (L : ℝ) ≤ Real.exp (a / (L : ℝ)) := by
    linarith [Real.add_one_le_exp (a / (L : ℝ))]
  have hPowExp : ∀ k : ℕ, k ≤ L → (1 + a / (L : ℝ)) ^ k ≤ Real.exp a := by
    intro k hk
    have h1 : (1 + a / (L : ℝ)) ^ k ≤ (Real.exp (a / (L : ℝ))) ^ k :=
      pow_le_pow_left₀ (by positivity) h1a k
    rw [← Real.exp_nat_mul] at h1
    have h2 : (k : ℝ) * (a / (L : ℝ)) ≤ a := by
      have hkL : (k : ℝ) ≤ L := by exact_mod_cast hk
      have : (k : ℝ) * (a / (L : ℝ)) = ((k : ℝ) / (L : ℝ)) * a := by ring
      rw [this]
      exact mul_le_of_le_one_left ha0 ((div_le_one hLpos).mpr hkL)
    exact h1.trans (Real.exp_le_exp.mpr h2)
  have hDnn : ∀ (k : ℕ) (hk : k ≤ L), 0 ≤ lipEnv Mi biNorm k hk := by
    intro k
    induction k with
    | zero => intro _; simp [lipEnv]
    | succ m ihm =>
      intro hm; simp only [lipEnv]
      exact add_nonneg (mul_nonneg (hMi0 _) (ihm (by omega))) (hbi0 _)
  have hDle : ∀ (k : ℕ) (hk : k ≤ L),
      lipEnv Mi biNorm k hk ≤ ((k : ℝ) / (L : ℝ)) * δ * Real.exp a := by
    intro k
    induction k with
    | zero => intro _; simp [lipEnv]
    | succ m ihm =>
      intro hm
      have hStep : lipEnv Mi biNorm (m + 1) hm ≤
          (1 + a / (L : ℝ)) * lipEnv Mi biNorm m (by omega) + δ / (L : ℝ) := by
        simp only [lipEnv]
        exact add_le_add (mul_le_mul_of_nonneg_right (hMi _) (hDnn m (by omega))) (hbi _)
      -- Tighter induction: show lipEnv k ≤ (δ / L) * ∑_{j < k} (1 + a/L)^j ≤ (k/L) δ exp(a)
      have hTight : ∀ (r : ℕ) (hr : r ≤ L),
          lipEnv Mi biNorm r hr ≤ (δ / (L : ℝ)) * ∑ j ∈ Finset.range r, (1 + a / (L : ℝ)) ^ j := by
        intro r
        induction r with
        | zero => intro _; simp [lipEnv]
        | succ t iht =>
          intro ht
          have h1 : lipEnv Mi biNorm (t + 1) ht ≤
              (1 + a / (L : ℝ)) * ((δ / (L : ℝ)) * ∑ j ∈ Finset.range t, (1 + a / (L : ℝ)) ^ j) +
                δ / (L : ℝ) := by
            simp only [lipEnv]
            exact add_le_add
              (mul_le_mul (hMi _) (iht (by omega)) (hDnn t (by omega)) (by positivity))
              (hbi _)
          have hSumEq : (1 + a / (L : ℝ)) * ((δ / (L : ℝ)) *
              ∑ j ∈ Finset.range t, (1 + a / (L : ℝ)) ^ j) + δ / (L : ℝ) =
              (δ / (L : ℝ)) * ∑ j ∈ Finset.range (t + 1), (1 + a / (L : ℝ)) ^ j := by
            rw [Finset.sum_range_succ', pow_zero, mul_add, mul_one, ← mul_assoc,
              mul_comm (1 + a / (L : ℝ)), mul_assoc, Finset.mul_sum]
            congr 1
            congr 1
            refine Finset.sum_congr rfl fun j _ ↦ by rw [pow_succ']
          linarith
      have hS := hTight (m + 1) hm
      have hSumLe : ∑ j ∈ Finset.range (m + 1), (1 + a / (L : ℝ)) ^ j ≤
          ((m + 1 : ℕ) : ℝ) * Real.exp a := by
        calc
          ∑ j ∈ Finset.range (m + 1), (1 + a / (L : ℝ)) ^ j
            ≤ ∑ _j ∈ Finset.range (m + 1), Real.exp a :=
                Finset.sum_le_sum fun j hj ↦ hPowExp j (by have := Finset.mem_range.mp hj; omega)
          _ = ((m + 1 : ℕ) : ℝ) * Real.exp a := by
                rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      have hMul := mul_le_mul_of_nonneg_left hSumLe (div_nonneg hδ0 hLpos.le)
      have hRew : (δ / (L : ℝ)) * (((m + 1 : ℕ) : ℝ) * Real.exp a) =
          (((m + 1 : ℕ) : ℝ) / (L : ℝ)) * δ * Real.exp a := by ring
      linarith
  have hDcap : ∀ i : Fin L, lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ≤ δ * Real.exp a := by
    intro i
    have h1 := hDle i.val (Nat.le_of_lt i.isLt)
    have hFrac : (i.val : ℝ) / (L : ℝ) ≤ 1 := (div_le_one hLpos).mpr (by exact_mod_cast i.isLt.le)
    have hMul : ((i.val : ℝ) / (L : ℝ)) * (δ * Real.exp a) ≤ 1 * (δ * Real.exp a) :=
      mul_le_mul_of_nonneg_right hFrac (by positivity)
    linarith
  have hTerm : ∀ i : Fin L,
      (∏ j ∈ Finset.univ.filter (fun j : Fin L ↦ i.val < j.val), ai j) *
        (ci i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ^ 2 +
          qi i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt)) ≤
        ((c * Real.exp (3 * a) + q * Real.exp (2 * a)) * δ ^ 2) / (L : ℝ) := by
    intro i
    set F := Finset.univ.filter (fun j : Fin L ↦ i.val < j.val)
    have hCard : F.card ≤ L := (Finset.card_le_univ F).trans (by simp)
    have hProdA : ∏ j ∈ F, ai j ≤ Real.exp a := by
      have h1 : ∏ j ∈ F, ai j ≤ ∏ _j ∈ F, (1 + a / (L : ℝ)) :=
        prod_mono F _ _ (fun j _ ↦ hai0 j) fun j _ ↦ hai j
      rw [Finset.prod_const] at h1
      exact h1.trans (hPowExp F.card hCard)
    have hDiNN := hDnn i.val (Nat.le_of_lt i.isLt)
    have hDi := hDcap i
    have hCterm : ci i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ^ 2 ≤
        (c / (L : ℝ)) * (δ * Real.exp a) ^ 2 :=
      mul_le_mul (hci i) (pow_le_pow_left₀ hDiNN hDi 2) (sq_nonneg _) (div_nonneg hc0 hLpos.le)
    have hQterm : qi i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ≤
        (q * δ / (L : ℝ)) * (δ * Real.exp a) :=
      mul_le_mul (hqi i) hDi hDiNN (by positivity)
    have hInnerNN : 0 ≤ ci i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ^ 2 +
        qi i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) :=
      add_nonneg (mul_nonneg (hci0 i) (sq_nonneg _)) (mul_nonneg (hqi0 i) hDiNN)
    have hMul := mul_le_mul hProdA (add_le_add hCterm hQterm) hInnerNN (Real.exp_pos a).le
    have hExp2 : Real.exp a * Real.exp a = Real.exp (2 * a) := by
      rw [← Real.exp_add]; congr 1; ring
    have hExp3 : Real.exp a * (Real.exp a) ^ 2 = Real.exp (3 * a) := by
      rw [sq, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have hEq : Real.exp a * ((c / (L : ℝ)) * (δ * Real.exp a) ^ 2 +
        (q * δ / (L : ℝ)) * (δ * Real.exp a)) =
        ((c * Real.exp (3 * a) + q * Real.exp (2 * a)) * δ ^ 2) / (L : ℝ) := by
      rw [mul_pow, ← hExp3, ← hExp2]; ring
    linarith
  calc
    ∑ i : Fin L,
      (∏ j ∈ Finset.univ.filter (fun j : Fin L ↦ i.val < j.val), ai j) *
        (ci i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt) ^ 2 +
          qi i * lipEnv Mi biNorm i.val (Nat.le_of_lt i.isLt))
      ≤ ∑ _i : Fin L, ((c * Real.exp (3 * a) + q * Real.exp (2 * a)) * δ ^ 2) / (L : ℝ) :=
          Finset.sum_le_sum fun i _ ↦ hTerm i
    _ = (c * Real.exp (3 * a) + q * Real.exp (2 * a)) * δ ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
            mul_div_cancel₀ _ hLpos.ne']

/-- Counterexample showing Lipschitz continuity alone (`f(x) = |x|`, 1-Lipschitz) CANNOT yield a
quadratic remainder bound `| |x| - a x | ≤ C x²` on any neighborhood of `0`. -/
theorem abs_fail : ¬ ∃ (a C r : ℝ), 0 < r ∧ ∀ x : ℝ, |x| ≤ r → |(|x| - a * x)| ≤ C * x ^ 2 := by
  rintro ⟨a, C, r, hr, hB⟩
  set C' : ℝ := max C 0
  set t : ℝ := min r (1 / (2 * (C' + 1)))
  have htPos : 0 < t := lt_min hr (by positivity)
  have htLe : t ≤ r := min_le_left _ _
  have htSmall : (C' + 1) * t ≤ 1 / 2 := by
    have h1 : t ≤ 1 / (2 * (C' + 1)) := min_le_right _ _
    have hPos : 0 < C' + 1 := by positivity
    have h2 := mul_le_mul_of_nonneg_left h1 hPos.le
    have hEq : (C' + 1) * (1 / (2 * (C' + 1))) = 1 / 2 := by field_simp [hPos.ne']
    linarith
  have hPos := hB t (by rw [abs_of_pos htPos]; exact htLe)
  have hNeg := hB (-t) (by rw [abs_neg, abs_of_pos htPos]; exact htLe)
  rw [abs_of_pos htPos] at hPos
  rw [abs_neg, abs_of_pos htPos] at hNeg
  have h1 : |1 - a| * t ≤ C' * t ^ 2 := by
    have hEq : t - a * t = (1 - a) * t := by ring
    rw [hEq, abs_mul, abs_of_pos htPos] at hPos
    have hCC : C * t ^ 2 ≤ C' * t ^ 2 := mul_le_mul_of_nonneg_right (le_max_left C 0) (sq_nonneg t)
    exact hPos.trans hCC
  have h2 : |1 + a| * t ≤ C' * t ^ 2 := by
    have hEq : t - a * (-t) = (1 + a) * t := by ring
    have hSq : (-t) ^ 2 = t ^ 2 := by ring
    rw [hEq, hSq, abs_mul, abs_of_pos htPos] at hNeg
    have hCC : C * t ^ 2 ≤ C' * t ^ 2 := mul_le_mul_of_nonneg_right (le_max_left C 0) (sq_nonneg t)
    exact hNeg.trans hCC
  have hSum : (2 : ℝ) * t ≤ (|1 - a| + |1 + a|) * t := by
    have hTri : (2 : ℝ) ≤ |1 - a| + |1 + a| := by
      have : (2 : ℝ) = |(1 - a) + (1 + a)| := by norm_num
      rw [this]; exact abs_add_le _ _
    exact mul_le_mul_of_nonneg_right hTri htPos.le
  have hCtr : 2 * t ≤ 2 * C' * t ^ 2 := by linarith
  have hDiv : 1 ≤ C' * t := by nlinarith [htPos]
  linarith [htSmall, htPos]

end NonlinearDepth

/-! ### 5. Discriminative Centered-Logit Cross-Entropy Comparison (`ce_quad`) -/

section CrossEntropy

/-- Softmax probability vector `p_i(z) = exp(z_i) / ∑_j exp(z_j)`. -/
def smProb {V : Type*} [Fintype V] (z : V → ℝ) (i : V) : ℝ :=
  Real.exp (z i) / ∑ j : V, Real.exp (z j)

/-- Cross-entropy `CE(q, z) = log(∑_j exp(z_j)) - ∑_i q_i z_i`. -/
def ceLoss {V : Type*} [Fintype V] (q z : V → ℝ) : ℝ :=
  Real.log (∑ j : V, Real.exp (z j)) - ∑ i : V, q i * z i

/-- **Theorem J (Discriminative Centered-Logit Cross-Entropy Quadratic Comparison):**
For centered logits `z, z_*` (`∑ z_i = 0`, `∑ z_*_i = 0`) and target distribution `q = softmax(z_*)`,
if every softmax probability along the segment `z(t) = z_* + t (z - z_*)` (`t ∈ [0, 1]`) lies in
`[p_min, p_max]`, then
`(p_min / 2) ∑ (z_i - z_*_i)² ≤ CE(q, z) - CE(q, z_*) ≤ (p_max / 2) ∑ (z_i - z_*_i)²`. -/
theorem ce_quad {V : Type*} [Fintype V] [Nonempty V]
    (z zstar : V → ℝ) (hz : ∑ i : V, z i = 0) (hzs : ∑ i : V, zstar i = 0)
    {pmin pmax : ℝ}
    (hSeg : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ i : V,
      pmin ≤ smProb (fun j ↦ zstar j + t * (z j - zstar j)) i ∧
      smProb (fun j ↦ zstar j + t * (z j - zstar j)) i ≤ pmax) :
    let q := smProb zstar
    let vSq := ∑ i : V, (z i - zstar i) ^ 2
    (pmin / 2) * vSq ≤ ceLoss q z - ceLoss q zstar ∧
    ceLoss q z - ceLoss q zstar ≤ (pmax / 2) * vSq := by
  intro q vSq
  let v : V → ℝ := fun i ↦ z i - zstar i
  have hvSum : ∑ i : V, v i = 0 := by
    dsimp only [v]; rw [Finset.sum_sub_distrib, hz, hzs, sub_self]
  let Z : ℝ → ℝ := fun t ↦ ∑ i : V, Real.exp (zstar i + t * v i)
  have hZpos : ∀ t : ℝ, 0 < Z t := fun t ↦
    Finset.sum_pos (fun i _ ↦ Real.exp_pos _) Finset.univ_nonempty
  let g : ℝ → ℝ := fun t ↦ ceLoss q (fun i ↦ zstar i + t * v i)
  let g1 : ℝ → ℝ := fun t ↦ ∑ i : V, (smProb (fun j ↦ zstar j + t * v j) i - q i) * v i
  let g2 : ℝ → ℝ := fun t ↦
    let p := smProb (fun j ↦ zstar j + t * v j)
    let m := ∑ j : V, p j * v j
    ∑ i : V, p i * (v i - m) ^ 2
  have hZderiv : ∀ t : ℝ, HasDerivAt Z (∑ i : V, Real.exp (zstar i + t * v i) * v i) t := by
    intro t
    have hEach : ∀ i ∈ (Finset.univ : Finset V),
        HasDerivAt (fun x : ℝ ↦ Real.exp (zstar i + x * v i))
          (Real.exp (zstar i + t * v i) * v i) t := by
      intro i _
      have hlin : HasDerivAt (fun x : ℝ ↦ zstar i + x * v i) (v i) t := by
        simpa using (hasDerivAt_const t (zstar i)).fun_add ((hasDerivAt_id t).mul_const (v i))
      exact hlin.exp
    simpa [Z] using HasDerivAt.fun_sum hEach
  have hgDeriv : ∀ t : ℝ, HasDerivAt g (g1 t) t := by
    intro t
    have hLog : HasDerivAt (fun x : ℝ ↦ Real.log (Z x))
        ((∑ i : V, Real.exp (zstar i + t * v i) * v i) / Z t) t :=
      (hZderiv t).log (hZpos t).ne'
    have hLin : HasDerivAt (fun x : ℝ ↦ ∑ i : V, q i * (zstar i + x * v i))
        (∑ i : V, q i * v i) t := by
      have hEach : ∀ i ∈ (Finset.univ : Finset V),
          HasDerivAt (fun x : ℝ ↦ q i * (zstar i + x * v i)) (q i * v i) t := by
        intro i _
        have h1 : HasDerivAt (fun x : ℝ ↦ zstar i + x * v i) (v i) t := by
          simpa using (hasDerivAt_const t (zstar i)).fun_add ((hasDerivAt_id t).mul_const (v i))
        exact h1.const_mul (q i)
      simpa using HasDerivAt.fun_sum hEach
    have hSub := hLog.fun_sub hLin
    have hEq : (∑ i : V, Real.exp (zstar i + t * v i) * v i) / Z t - ∑ i : V, q i * v i = g1 t := by
      dsimp only [g1, smProb, Z]
      rw [Finset.sum_div, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ ↦ by ring
    rw [hEq] at hSub
    exact hSub
  have hg1Deriv : ∀ t : ℝ, HasDerivAt g1 (g2 t) t := by
    intro t
    have hEach : ∀ i ∈ (Finset.univ : Finset V),
        HasDerivAt (fun x : ℝ ↦ (smProb (fun j ↦ zstar j + x * v j) i - q i) * v i)
          ((smProb (fun j ↦ zstar j + t * v j) i *
            (v i - ∑ j : V, smProb (fun k ↦ zstar k + t * v k) j * v j)) * v i) t := by
      intro i _
      have hNum : HasDerivAt (fun x : ℝ ↦ Real.exp (zstar i + x * v i))
          (Real.exp (zstar i + t * v i) * v i) t := by
        have hlin : HasDerivAt (fun x : ℝ ↦ zstar i + x * v i) (v i) t := by
          simpa using (hasDerivAt_const t (zstar i)).fun_add ((hasDerivAt_id t).mul_const (v i))
        exact hlin.exp
      have hDiv := hNum.fun_div (hZderiv t) (hZpos t).ne'
      have hSub := (hDiv.fun_sub (hasDerivAt_const t (q i))).mul_const (v i)
      have hEq : ((Real.exp (zstar i + t * v i) * v i * Z t -
            Real.exp (zstar i + t * v i) * ∑ j : V, Real.exp (zstar j + t * v j) * v j) /
            Z t ^ 2 - 0) * v i =
          (smProb (fun j ↦ zstar j + t * v j) i *
            (v i - ∑ j : V, smProb (fun k ↦ zstar k + t * v k) j * v j)) * v i := by
        dsimp only [smProb, Z]
        have hZne : (∑ j : V, Real.exp (zstar j + t * v j)) ≠ 0 := (hZpos t).ne'
        have hSumDiv : ∑ j : V, Real.exp (zstar j + t * v j) /
            (∑ k : V, Real.exp (zstar k + t * v k)) * v j =
            (∑ j : V, Real.exp (zstar j + t * v j) * v j) /
              (∑ k : V, Real.exp (zstar k + t * v k)) := by
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun j _ ↦ by ring
        rw [hSumDiv]
        field_simp [hZne]
        ring
      rw [hEq] at hSub
      exact hSub
    have hSum := HasDerivAt.fun_sum hEach
    have hSumEq : ∑ i : V,
        (smProb (fun j ↦ zstar j + t * v j) i *
          (v i - ∑ j : V, smProb (fun k ↦ zstar k + t * v k) j * v j)) * v i = g2 t := by
      set p := smProb (fun j ↦ zstar j + t * v j)
      set m := ∑ j : V, p j * v j
      have hpSum : ∑ i : V, p i = 1 := by
        dsimp only [p, smProb]
        rw [← Finset.sum_div, div_self (hZpos t).ne']
      have hCent : ∑ i : V, p i * (v i - m) = 0 := by
        have h1 : ∑ i : V, p i * (v i - m) = (∑ i : V, p i * v i) - m * (∑ i : V, p i) := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ ↦ by ring
        rw [h1, hpSum, mul_one, sub_self]
      have hDiff : ∑ i : V, p i * (v i - m) ^ 2 =
          ∑ i : V, p i * (v i - m) * v i - m * ∑ i : V, p i * (v i - m) := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ ↦ by ring
      dsimp only [g2]
      rw [hDiff, hCent, mul_zero, sub_zero]
    rw [hSumEq] at hSum
    exact hSum
  have hg2Bounds : ∀ t ∈ Set.Icc (0 : ℝ) 1, pmin * vSq ≤ g2 t ∧ g2 t ≤ pmax * vSq := by
    intro t ht
    set p := smProb (fun j ↦ zstar j + t * v j)
    set m := ∑ j : V, p j * v j
    have hpSum : ∑ i : V, p i = 1 := by
      dsimp only [p, smProb]
      rw [← Finset.sum_div, div_self (hZpos t).ne']
    have hShiftSq : ∑ i : V, (v i - m) ^ 2 = vSq + (Fintype.card V : ℝ) * m ^ 2 := by
      have h1 : ∑ i : V, (v i - m) ^ 2 =
          (∑ i : V, v i ^ 2) - 2 * m * (∑ i : V, v i) + ∑ _i : V, m ^ 2 := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ ↦ by ring
      rw [h1, hvSum, mul_zero, sub_zero, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have hLo : pmin * vSq ≤ g2 t := by
      have h1 : pmin * ∑ i : V, (v i - m) ^ 2 ≤ g2 t := by
        dsimp only [g2]
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ ↦ mul_le_mul_of_nonneg_right (hSeg t ht i).1 (sq_nonneg _)
      have hpminNN : 0 ≤ pmin → pmin * vSq ≤ pmin * ∑ i : V, (v i - m) ^ 2 := fun h0 ↦ by
        rw [hShiftSq]
        exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg m]) h0
      by_cases h0 : 0 ≤ pmin
      · exact (hpminNN h0).trans h1
      · push Not at h0
        have hg2NN : 0 ≤ g2 t := by
          dsimp only [g2]
          refine Finset.sum_nonneg fun i _ ↦ mul_nonneg ?_ (sq_nonneg _)
          exact div_nonneg (Real.exp_pos _).le (hZpos t).le
        have hvNN : 0 ≤ vSq := Finset.sum_nonneg fun i _ ↦ sq_nonneg _
        have hNeg : pmin * vSq ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h0.le hvNN
        exact hNeg.trans hg2NN
    have hHi : g2 t ≤ pmax * vSq := by
      have hVar : g2 t = (∑ i : V, p i * v i ^ 2) - m ^ 2 := by
        dsimp only [g2]
        have h1 : ∑ i : V, p i * (v i - m) ^ 2 =
            ∑ i : V, (p i * v i ^ 2 - 2 * m * (p i * v i) + m ^ 2 * p i) :=
          Finset.sum_congr rfl fun i _ ↦ by ring
        rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
          ← Finset.mul_sum, hpSum]
        change (∑ i : V, p i * v i ^ 2) - 2 * m * m + m ^ 2 * 1 = _
        ring
      have h2 : ∑ i : V, p i * v i ^ 2 ≤ pmax * vSq := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ ↦ mul_le_mul_of_nonneg_right (hSeg t ht i).2 (sq_nonneg _)
      linarith [hVar, h2, sq_nonneg m]
    exact ⟨hLo, hHi⟩
  have hg0 : g 0 = ceLoss q zstar := by simp [g]
  have hg1_0 : g1 0 = 0 := by simp [g1, q]
  have hg1_val : g 1 = ceLoss q z := by
    dsimp only [g, v]
    congr 1; funext i; ring
  -- Helper: if h(0) = 0, h'(0) = 0, and h''(t) ≥ 0 on [0, 1], then h(1) ≥ 0.
  have hQuadPos : ∀ (h h' h'' : ℝ → ℝ),
      h 0 = 0 → h' 0 = 0 →
      (∀ t, HasDerivAt h (h' t) t) →
      (∀ t, HasDerivAt h' (h'' t) t) →
      (∀ t ∈ Set.Icc (0 : ℝ) 1, 0 ≤ h'' t) →
      0 ≤ h 1 := by
    intro h h' h'' h0 h'0 hd1 hd2 hnn
    have hd1' : Differentiable ℝ h := fun t ↦ (hd1 t).differentiableAt
    have hd2' : Differentiable ℝ h' := fun t ↦ (hd2 t).differentiableAt
    have h'Mono : MonotoneOn h' (Set.Icc 0 1) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
        hd2'.continuous.continuousOn hd2'.differentiableOn ?_
      intro t ht
      rw [(hd2 t).deriv]
      exact hnn t (interior_subset ht)
    have hMono : MonotoneOn h (Set.Icc 0 1) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
        hd1'.continuous.continuousOn hd1'.differentiableOn ?_
      intro t ht
      rw [(hd1 t).deriv, ← h'0]
      exact h'Mono ⟨le_rfl, zero_le_one⟩ (interior_subset ht) (interior_subset ht).1
    rw [← h0]
    exact hMono ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_le_one
  refine ⟨?_, ?_⟩
  · have hLo := hQuadPos
      (fun t ↦ g t - g 0 - (pmin / 2) * vSq * t ^ 2)
      (fun t ↦ g1 t - pmin * vSq * t)
      (fun t ↦ g2 t - pmin * vSq)
      (by ring) (by rw [hg1_0]; ring)
      (fun t ↦ by
        have h1 := ((hgDeriv t).fun_sub (hasDerivAt_const t (g 0))).fun_sub
          (((hasDerivAt_pow 2 t).const_mul ((pmin / 2) * vSq)))
        have hEq : g1 t - 0 - (pmin / 2) * vSq * ((2 : ℕ) * t ^ (2 - 1)) = g1 t - pmin * vSq * t := by
          norm_num; ring
        rw [hEq] at h1; exact h1)
      (fun t ↦ by
        have h1 := (hg1Deriv t).fun_sub ((hasDerivAt_id t).const_mul (pmin * vSq))
        have hEq : g2 t - pmin * vSq * 1 = g2 t - pmin * vSq := by ring
        rw [hEq] at h1; exact h1)
      (fun t ht ↦ by linarith [(hg2Bounds t ht).1])
    rw [hg1_val, hg0] at hLo
    linarith
  · have hHi := hQuadPos
      (fun t ↦ (pmax / 2) * vSq * t ^ 2 - (g t - g 0))
      (fun t ↦ pmax * vSq * t - g1 t)
      (fun t ↦ pmax * vSq - g2 t)
      (by ring) (by rw [hg1_0]; ring)
      (fun t ↦ by
        have h1 := (((hasDerivAt_pow 2 t).const_mul ((pmax / 2) * vSq))).fun_sub
          ((hgDeriv t).fun_sub (hasDerivAt_const t (g 0)))
        have hEq : (pmax / 2) * vSq * ((2 : ℕ) * t ^ (2 - 1)) - (g1 t - 0) = pmax * vSq * t - g1 t := by
          norm_num; ring
        rw [hEq] at h1; exact h1)
      (fun t ↦ by
        have h1 := ((hasDerivAt_id t).const_mul (pmax * vSq)).fun_sub (hg1Deriv t)
        have hEq : pmax * vSq * 1 - g2 t = pmax * vSq - g2 t := by ring
        rw [hEq] at h1; exact h1)
      (fun t ht ↦ by linarith [(hg2Bounds t ht).2])
    rw [hg1_val, hg0] at hHi
    linarith

end CrossEntropy

end

end

end BauxResearch.Optimization.ChainTrust

#print axioms BauxResearch.Optimization.ChainTrust.prod_rem
#print axioms BauxResearch.Optimization.ChainTrust.id_rem
#print axioms BauxResearch.Optimization.ChainTrust.res_rem
#print axioms BauxResearch.Optimization.ChainTrust.chain_blowup
#print axioms BauxResearch.Optimization.ChainTrust.res_drop
#print axioms BauxResearch.Optimization.ChainTrust.anti_absorb
#print axioms BauxResearch.Optimization.ChainTrust.token_push
#print axioms BauxResearch.Optimization.ChainTrust.row_realize
#print axioms BauxResearch.Optimization.ChainTrust.nonlin_rem
#print axioms BauxResearch.Optimization.ChainTrust.nonlin_depth
#print axioms BauxResearch.Optimization.ChainTrust.abs_fail
#print axioms BauxResearch.Optimization.ChainTrust.ce_quad
