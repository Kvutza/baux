module

public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Wake–Sleep Gauss–Newton Target Propagation and Woodbury Flow

Formalizes the mathematical core of single-pass, derivative-free, transpose-free
Wake–Sleep Gauss–Newton Target Propagation with Frobenius-initialized Newton–Schulz
Woodbury preconditioning and pairwise inverse RoPE:

1. **Multi-Sample Wake–Sleep Contrastive Score (`wake_unbiased`, `wake_var`, `wake_gap`):**
   Proves exact unbiasedness of the `K`-sample contrastive score `e_y - (1/K) ∑_k e_{s_k}`
   with respect to the true softmax score `e_y - ∑_v p_v e_v`, exact `1/K` trace-variance
   reduction under independent sampling, and an explicit separation witness for `K ≥ 2`.
2. **Scale-Invariant Sphere Tangency (`proj_ortho`, `proj_align`, `proj_zero`):**
   Proves exact orthogonality `⟨Δ⊥, h⟩ = 0`, Pythagoras alignment `⟨Δ⊥, Δ⟩ = ‖Δ⊥‖² ≥ 0`,
   and annihilation of purely radial perturbations under RMSNorm tangent projection.
3. **Statistical Gauss–Newton Ridge Pullback (`ridge_opt`, `ridge_linear`, `ridge_pos`,
   `ridge_gap`):**
   Proves global variational optimality of the ridge normal equation `(Hᵀ H + τ I) G = Hᵀ X`
   for inverse reconstruction risk, proves exact linear-regime Gauss–Newton identification
   `(Wᵀ Xᵀ X W + τ I) G = Wᵀ (Xᵀ X)` without ever forming `Wᵀ`, proves universal strict
   positive alignment `⟨r, v⟩ ≥ τ ‖v‖² > 0` for all `τ > 0`, and gives a rank-deficient
   counterexample at `τ = 0`.
4. **Newton–Schulz Contraction and Frobenius Tightness (`ns_err`, `frob_bound`, `frob_trace`,
   `frob_gap`):**
   Proves exact quadratic residual squaring `I - A Y_k = (I - A Y₀)^(2^k)`, proves the
   operator-to-Frobenius bound `‖A u‖² ≤ ‖A‖_F² ‖u‖²` certifying `Y₀ = ‖A‖_F⁻¹ I` inside the
   convergence basin, proves `‖A‖_F² ≤ (tr A)²` for every Gram-plus-ridge matrix `Xᵀ X + τ I`,
   and exhibits the exact `√d` separation on `I_d`.
5. **Pairwise Inverse RoPE, Blended Whitening, and Streaming Log-Sum-Exp (`rope_inv`,
   `rope_adj`, `blend_pos`, `lse_shift`):**
   Proves exact orthogonality and isometric adjointness of `2 × 2` rotary blocks, strict
   positive alignment of blended Woodbury whitening `(1 - α) I + α (Xᵀ X + τ I)⁻¹`, and
   exact shift-invariance of streaming online log-sum-exp rescaling.
-/

namespace BauxResearch.Optimization.WakeFlow

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. Multi-Sample Wake–Sleep Contrastive Score and Variance Reduction -/

/-- Exact softmax feature expectation `μ(p, E) = ∑_v p_v e_v`. -/
def wakeMean {V d : Type*} [Fintype V] (p : V → ℝ) (E : V → d → ℝ) (r : d) : ℝ :=
  ∑ v : V, p v * E v r

/-- Exact negative cross-entropy gradient wrt hidden state: `Δ⋆(y) = e_y - ∑_v p_v e_v`. -/
def wakeScore {V d : Type*} [Fintype V] (p : V → ℝ) (E : V → d → ℝ) (y : V) (r : d) : ℝ :=
  E y r - wakeMean p E r

/-- `K`-sample Wake–Sleep contrastive estimator `e_y - (1/K) ∑_{k=1}^K e_{s_k}`. -/
def wakeEst {V d : Type*} {K : ℕ} (E : V → d → ℝ) (y : V) (s : Fin K → V) (r : d) : ℝ :=
  E y r - (1 / (K : ℝ)) * ∑ k : Fin K, E (s k) r

/-- Independent `K`-fold product probability mass `∏_k p(s_k)`. -/
def prodProb {V : Type*} [Fintype V] {K : ℕ} (p : V → ℝ) (s : Fin K → V) : ℝ :=
  ∏ k : Fin K, p (s k)

private lemma prod_sum {V : Type*} [Fintype V] (p : V → ℝ) (hp : ∑ v : V, p v = 1) (K : ℕ) :
    ∑ s : Fin K → V, prodProb p s = 1 := by
  have hProd : ∑ s : Fin K → V, ∏ k : Fin K, p (s k) = ∏ _k : Fin K, ∑ v : V, p v :=
    (Fintype.prod_sum fun (_ : Fin K) (v : V) ↦ p v).symm
  simp only [prodProb, hProd, hp, Finset.prod_const_one]

private lemma prod_marginal {V : Type*} [Fintype V] {K : ℕ} (p : V → ℝ)
    (hp : ∑ v : V, p v = 1) (f : V → ℝ) (j : Fin K) :
    ∑ s : Fin K → V, prodProb p s * f (s j) = ∑ v : V, p v * f v := by
  classical
  have hFactor :
      ∀ s : Fin K → V,
        prodProb p s * f (s j) =
          ∏ k : Fin K, (if k = j then p (s k) * f (s k) else p (s k)) := by
    intro s
    unfold prodProb
    have hj : j ∈ (Finset.univ : Finset (Fin K)) := Finset.mem_univ j
    rw [← Finset.mul_prod_erase Finset.univ (fun k ↦ p (s k)) hj]
    rw [← Finset.mul_prod_erase Finset.univ
      (fun k ↦ if k = j then p (s k) * f (s k) else p (s k)) hj]
    simp only [↓reduceIte]
    have hRest :
        ∏ k ∈ Finset.univ.erase j, (if k = j then p (s k) * f (s k) else p (s k)) =
          ∏ k ∈ Finset.univ.erase j, p (s k) := by
      refine Finset.prod_congr rfl fun k hk ↦ ?_
      simp [(Finset.mem_erase.mp hk).1]
    rw [hRest]
    ring
  simp_rw [hFactor]
  rw [← Fintype.prod_sum (fun (k : Fin K) (v : V) ↦ if k = j then p v * f v else p v)]
  have hj : j ∈ (Finset.univ : Finset (Fin K)) := Finset.mem_univ j
  rw [← Finset.mul_prod_erase Finset.univ _ hj]
  simp only [↓reduceIte]
  have hOne :
      ∏ k ∈ Finset.univ.erase j, ∑ v : V, (if k = j then p v * f v else p v) = 1 := by
    refine Finset.prod_eq_one fun k hk ↦ ?_
    simp [(Finset.mem_erase.mp hk).1, hp]
  rw [hOne, mul_one]

private lemma prod_pair {V : Type*} [Fintype V] {K : ℕ} (p : V → ℝ)
    (hp : ∑ v : V, p v = 1) (f : V → ℝ) {i j : Fin K} (hij : i ≠ j) :
    ∑ s : Fin K → V, prodProb p s * (f (s i) * f (s j)) =
      (∑ v : V, p v * f v) * (∑ v : V, p v * f v) := by
  classical
  have hFactor :
      ∀ s : Fin K → V,
        prodProb p s * (f (s i) * f (s j)) =
          ∏ k : Fin K, (if k = i ∨ k = j then p (s k) * f (s k) else p (s k)) := by
    intro s
    unfold prodProb
    have hi : i ∈ (Finset.univ : Finset (Fin K)) := Finset.mem_univ i
    have hj : j ∈ (Finset.univ.erase i) := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
    rw [← Finset.mul_prod_erase Finset.univ (fun k ↦ p (s k)) hi,
      ← Finset.mul_prod_erase (Finset.univ.erase i) (fun k ↦ p (s k)) hj]
    rw [← Finset.mul_prod_erase Finset.univ
      (fun k ↦ if k = i ∨ k = j then p (s k) * f (s k) else p (s k)) hi,
      ← Finset.mul_prod_erase (Finset.univ.erase i)
      (fun k ↦ if k = i ∨ k = j then p (s k) * f (s k) else p (s k)) hj]
    simp only [true_or, or_true, ↓reduceIte]
    have hRest :
        ∏ k ∈ (Finset.univ.erase i).erase j,
          (if k = i ∨ k = j then p (s k) * f (s k) else p (s k)) =
          ∏ k ∈ (Finset.univ.erase i).erase j, p (s k) := by
      refine Finset.prod_congr rfl fun k hk ↦ ?_
      have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
      have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
      simp [hki, hkj]
    rw [hRest]
    ring
  simp_rw [hFactor]
  rw [← Fintype.prod_sum (fun (k : Fin K) (v : V) ↦
    if k = i ∨ k = j then p v * f v else p v)]
  have hi : i ∈ (Finset.univ : Finset (Fin K)) := Finset.mem_univ i
  have hj : j ∈ (Finset.univ.erase i) := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
  rw [← Finset.mul_prod_erase Finset.univ _ hi,
    ← Finset.mul_prod_erase (Finset.univ.erase i) _ hj]
  simp only [true_or, or_true, ↓reduceIte]
  have hOne :
      ∏ k ∈ (Finset.univ.erase i).erase j,
        ∑ v : V, (if k = i ∨ k = j then p v * f v else p v) = 1 := by
    refine Finset.prod_eq_one fun k hk ↦ ?_
    have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
    have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
    simp [hki, hkj, hp]
  rw [hOne, mul_one]

/-- Exact unbiasedness of the `K`-sample Wake–Sleep contrastive estimator for every coordinate `r`
and every simplex distribution `p` (`∑_v p_v = 1`, `K > 0`). -/
theorem wake_unbiased {V d : Type*} [Fintype V] {K : ℕ} (hK : 0 < K)
    (p : V → ℝ) (hp : ∑ v : V, p v = 1) (E : V → d → ℝ) (y : V) (r : d) :
    ∑ s : Fin K → V, prodProb p s * wakeEst E y s r = wakeScore p E y r := by
  have hKne : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hK.ne'
  simp only [wakeEst, wakeScore, wakeMean, mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, prod_sum p hp K, one_mul]
  congr 1
  calc
    ∑ s : Fin K → V, prodProb p s * ((1 / (K : ℝ)) * ∑ k : Fin K, E (s k) r)
        = (1 / (K : ℝ)) * ∑ s : Fin K → V, ∑ k : Fin K, prodProb p s * E (s k) r := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun s _ ↦ ?_
            rw [← mul_assoc, mul_comm (prodProb p s), mul_assoc, Finset.mul_sum]
    _ = (1 / (K : ℝ)) * ∑ k : Fin K, ∑ s : Fin K → V, prodProb p s * E (s k) r := by
            rw [Finset.sum_comm]
    _ = (1 / (K : ℝ)) * ∑ _k : Fin K, ∑ v : V, p v * E v r := by
            congr 1
            exact Finset.sum_congr rfl fun k _ ↦ prod_marginal p hp (fun v ↦ E v r) k
    _ = ∑ v : V, p v * E v r := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hKne]

/-- Exact `1 / K` trace-variance reduction of `K`-sample i.i.d. Wake–Sleep contrastive estimation:
the expected squared Euclidean error around the exact cross-entropy score equals `(1 / K)` times
the single-draw readout feature variance. -/
theorem wake_var {V d : Type*} [Fintype V] [Fintype d] {K : ℕ} (hK : 0 < K)
    (p : V → ℝ) (hp : ∑ v : V, p v = 1) (E : V → d → ℝ) (y : V) :
    ∑ s : Fin K → V, prodProb p s *
        ∑ r : d, (wakeEst E y s r - wakeScore p E y r) ^ 2 =
      (1 / (K : ℝ)) * ∑ v : V, p v * ∑ r : d, (E v r - wakeMean p E r) ^ 2 := by
  classical
  have hKne : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hK.ne'
  have hCoord : ∀ r : d,
      ∑ s : Fin K → V, prodProb p s * (wakeEst E y s r - wakeScore p E y r) ^ 2 =
        (1 / (K : ℝ)) * ∑ v : V, p v * (E v r - wakeMean p E r) ^ 2 := by
    intro r
    set f : V → ℝ := fun v ↦ E v r - wakeMean p E r
    have hZero : ∑ v : V, p v * f v = 0 := by
      simp only [f, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul, wakeMean]
      ring
    have hDiff : ∀ s : Fin K → V,
        (wakeEst E y s r - wakeScore p E y r) ^ 2 =
          (1 / (K : ℝ) ^ 2) * ∑ i : Fin K, ∑ j : Fin K, f (s i) * f (s j) := by
      intro s
      have hLin : wakeEst E y s r - wakeScore p E y r =
          -(1 / (K : ℝ)) * ∑ k : Fin K, f (s k) := by
        simp only [wakeEst, wakeScore, f, Finset.sum_sub_distrib, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hKne]
        ring
      rw [hLin]
      have hSq : (-(1 / (K : ℝ)) * ∑ k : Fin K, f (s k)) ^ 2 =
          (1 / (K : ℝ) ^ 2) * (∑ k : Fin K, f (s k)) * (∑ k : Fin K, f (s k)) := by ring
      rw [hSq, mul_assoc, Finset.sum_mul_sum]
    simp_rw [hDiff]
    calc
      ∑ s : Fin K → V, prodProb p s *
            ((1 / (K : ℝ) ^ 2) * ∑ i : Fin K, ∑ j : Fin K, f (s i) * f (s j))
          = (1 / (K : ℝ) ^ 2) * ∑ i : Fin K, ∑ j : Fin K,
              ∑ s : Fin K → V, prodProb p s * (f (s i) * f (s j)) := by
              have hStep :
                  ∑ s : Fin K → V, prodProb p s *
                    ((1 / (K : ℝ) ^ 2) * ∑ i : Fin K, ∑ j : Fin K, f (s i) * f (s j)) =
                  (1 / (K : ℝ) ^ 2) * ∑ s : Fin K → V,
                    prodProb p s * ∑ i : Fin K, ∑ j : Fin K, f (s i) * f (s j) := by
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl fun s _ ↦ by ring
              rw [hStep]
              congr 1
              calc
                ∑ s : Fin K → V, prodProb p s * ∑ i : Fin K, ∑ j : Fin K, f (s i) * f (s j)
                    = ∑ s : Fin K → V, ∑ i : Fin K, ∑ j : Fin K,
                        prodProb p s * (f (s i) * f (s j)) := by
                          refine Finset.sum_congr rfl fun s _ ↦ ?_
                          simp_rw [Finset.mul_sum]
                _ = ∑ i : Fin K, ∑ s : Fin K → V, ∑ j : Fin K,
                        prodProb p s * (f (s i) * f (s j)) := Finset.sum_comm
                _ = ∑ i : Fin K, ∑ j : Fin K, ∑ s : Fin K → V,
                        prodProb p s * (f (s i) * f (s j)) :=
                          Finset.sum_congr rfl fun _ _ ↦ Finset.sum_comm
      _ = (1 / (K : ℝ) ^ 2) * ∑ i : Fin K, ∑ v : V, p v * (f v) ^ 2 := by
              congr 1
              refine Finset.sum_congr rfl fun i _ ↦ ?_
              rw [Finset.sum_eq_single i]
              · simp_rw [← sq]
                exact prod_marginal p hp (fun v ↦ (f v) ^ 2) i
              · intro j _ hji
                rw [prod_pair p hp f (Ne.symm hji), hZero, mul_zero]
              · intro hi; exact (hi (Finset.mem_univ i)).elim
      _ = (1 / (K : ℝ)) * ∑ v : V, p v * (f v) ^ 2 := by
              simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              field_simp [hKne]
  calc
    ∑ s : Fin K → V, prodProb p s * ∑ r : d, (wakeEst E y s r - wakeScore p E y r) ^ 2
        = ∑ r : d, ∑ s : Fin K → V,
            prodProb p s * (wakeEst E y s r - wakeScore p E y r) ^ 2 := by
            simp_rw [Finset.mul_sum]
            exact Finset.sum_comm
    _ = ∑ r : d, (1 / (K : ℝ)) * ∑ v : V, p v * (E v r - wakeMean p E r) ^ 2 :=
            Finset.sum_congr rfl fun r _ ↦ hCoord r
    _ = (1 / (K : ℝ)) * ∑ v : V, p v * ∑ r : d, (E v r - wakeMean p E r) ^ 2 := by
            rw [← Finset.mul_sum, Finset.sum_comm]
            congr 1
            refine Finset.sum_congr rfl fun v _ ↦ (Finset.mul_sum _ _ _).symm

/-- Explicit separation witness: on a balanced binary vocabulary (`p = (1/2, 1/2)`, `e = (1, -1)`),
single-sample contrastive variance equals `1`, whereas `K`-sample variance equals `1 / K`. -/
theorem wake_gap {K : ℕ} (hK : 2 ≤ K) :
    let p : Fin 2 → ℝ := fun _ ↦ (1 / 2 : ℝ)
    let E : Fin 2 → Fin 1 → ℝ := fun v _ ↦ if v = 0 then 1 else -1
    ∑ v : Fin 2, p v * ∑ r : Fin 1, (E v r - wakeMean p E r) ^ 2 = 1 ∧
      (1 / (K : ℝ)) * ∑ v : Fin 2, p v * ∑ r : Fin 1, (E v r - wakeMean p E r) ^ 2 < 1 := by
  intro p E
  have hV : ∑ v : Fin 2, p v * ∑ r : Fin 1, (E v r - wakeMean p E r) ^ 2 = 1 := by
    norm_num [p, E, wakeMean, Fin.sum_univ_two]
  refine ⟨hV, ?_⟩
  rw [hV, mul_one]
  have hK1 : (1 : ℝ) < (K : ℝ) := by exact_mod_cast (show 1 < K by omega)
  exact (div_lt_one (by linarith)).mpr hK1

/-! ### 2. Scale-Invariant Sphere Tangency (RMSNorm Residual Projection) -/

/-- Orthogonal projection of residual `r` onto the tangent hyperplane `h⊥` of the RMSNorm
sphere: `proj_⊥(r, h) = r - ((r · h) / (h · h)) h`. -/
def sphereProj {d : Type*} [Fintype d] (h r : d → ℝ) : d → ℝ :=
  r - ((r ⬝ᵥ h) / (h ⬝ᵥ h)) • h

/-- Exact tangency of the projected residual: `⟨proj_⊥(r, h), h⟩ = 0` whenever `‖h‖² > 0`. -/
theorem proj_ortho {d : Type*} [Fintype d] (h r : d → ℝ) (hh : 0 < h ⬝ᵥ h) :
    sphereProj h r ⬝ᵥ h = 0 := by
  simp only [sphereProj, sub_dotProduct, smul_dotProduct, smul_eq_mul]
  field_simp [hh.ne']
  ring

/-- Exact Pythagoras alignment identity: `⟨proj_⊥(r, h), r⟩ = ‖proj_⊥(r, h)‖² = ‖r‖² - (r·h)²/‖h‖² ≥ 0`. -/
theorem proj_align {d : Type*} [Fintype d] (h r : d → ℝ) (hh : 0 < h ⬝ᵥ h) :
    sphereProj h r ⬝ᵥ r = sphereProj h r ⬝ᵥ sphereProj h r ∧
      sphereProj h r ⬝ᵥ sphereProj h r = r ⬝ᵥ r - (r ⬝ᵥ h) ^ 2 / (h ⬝ᵥ h) ∧
      0 ≤ sphereProj h r ⬝ᵥ r := by
  have hOrth : sphereProj h r ⬝ᵥ h = 0 := proj_ortho h r hh
  have hEq : sphereProj h r ⬝ᵥ sphereProj h r = sphereProj h r ⬝ᵥ r := by
    conv_lhs => enter [2]; rw [sphereProj]
    rw [dotProduct_sub, dotProduct_smul, smul_eq_mul, hOrth, mul_zero, sub_zero]
  have hPyth : sphereProj h r ⬝ᵥ r = r ⬝ᵥ r - (r ⬝ᵥ h) ^ 2 / (h ⬝ᵥ h) := by
    simp only [sphereProj, sub_dotProduct, smul_dotProduct, smul_eq_mul]
    rw [dotProduct_comm h r]
    field_simp [hh.ne']
  have hNonneg : 0 ≤ sphereProj h r ⬝ᵥ sphereProj h r := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _
  exact ⟨hEq.symm, hEq.trans hPyth, hEq ▸ hNonneg⟩

/-- Exact annihilation of purely radial perturbations: `proj_⊥(c · h, h) = 0`. -/
theorem proj_zero {d : Type*} [Fintype d] (h : d → ℝ) (hh : 0 < h ⬝ᵥ h) (c : ℝ) :
    sphereProj h (c • h) = 0 := by
  ext i
  simp only [sphereProj, Pi.sub_apply, Pi.smul_apply, Pi.zero_apply, smul_dotProduct, smul_eq_mul]
  field_simp [hh.ne']
  ring

/-! ### 3. Statistical Gauss–Newton Ridge Pullback and Woodbury Normal Equations -/

/-- Frobenius squared norm `‖M‖_F² = ∑_{i,j} M_{i,j}²`. -/
def frobSq {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, M i j ^ 2

/-- Regularized inverse reconstruction risk `‖X - H G‖_F² + τ ‖G‖_F²`. -/
def ridgeRisk {T m n : Type*} [Fintype T] [Fintype m] [Fintype n]
    (H : Matrix T m ℝ) (X : Matrix T n ℝ) (τ : ℝ) (G : Matrix m n ℝ) : ℝ :=
  frobSq (X - H * G) + τ * frobSq G

private lemma frob_nonneg {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) :
    0 ≤ frobSq M :=
  Finset.sum_nonneg fun _ _ ↦ Finset.sum_nonneg fun _ _ ↦ sq_nonneg _

private lemma frob_inner {T m n : Type*} [Fintype T] [Fintype m] [Fintype n]
    (A : Matrix T n ℝ) (H : Matrix T m ℝ) (B : Matrix m n ℝ) :
    ∑ t : T, ∑ j : n, A t j * (H * B) t j = ∑ i : m, ∑ j : n, (Hᵀ * A) i j * B i j := by
  calc
    ∑ t : T, ∑ j : n, A t j * (H * B) t j
        = ∑ t : T, ∑ j : n, ∑ i : m, A t j * (H t i * B i j) := by
            refine Finset.sum_congr rfl fun t _ ↦ Finset.sum_congr rfl fun j _ ↦ ?_
            simp only [Matrix.mul_apply, Finset.mul_sum]
    _ = ∑ i : m, ∑ j : n, ∑ t : T, (H t i * A t j) * B i j := by
            rw [Finset.sum_comm]
            calc
              ∑ j : n, ∑ t : T, ∑ i : m, A t j * (H t i * B i j)
                  = ∑ j : n, ∑ i : m, ∑ t : T, A t j * (H t i * B i j) :=
                      Finset.sum_congr rfl fun _ _ ↦ Finset.sum_comm
              _ = ∑ i : m, ∑ j : n, ∑ t : T, A t j * (H t i * B i j) := Finset.sum_comm
              _ = ∑ i : m, ∑ j : n, ∑ t : T, (H t i * A t j) * B i j := by
                      refine Finset.sum_congr rfl fun _ _ ↦ Finset.sum_congr rfl fun _ _ ↦
                        Finset.sum_congr rfl fun _ _ ↦ by ring
    _ = ∑ i : m, ∑ j : n, (Hᵀ * A) i j * B i j := by
            refine Finset.sum_congr rfl fun i _ ↦ Finset.sum_congr rfl fun j _ ↦ ?_
            simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]

/-- Exact variational optimality of the statistical Gauss–Newton ridge pullback:
if `(Hᵀ H + τ I) G = Hᵀ X`, then for every perturbation `B`,
`ridgeRisk H X τ (G + B) = ridgeRisk H X τ G + ‖H B‖_F² + τ ‖B‖_F² ≥ ridgeRisk H X τ G`. -/
theorem ridge_opt {T m n : Type*} [Fintype T] [Fintype m] [Fintype n] [DecidableEq m]
    (H : Matrix T m ℝ) (X : Matrix T n ℝ) {τ : ℝ} (hτ : 0 ≤ τ)
    (G B : Matrix m n ℝ) (hNorm : (Hᵀ * H + τ • (1 : Matrix m m ℝ)) * G = Hᵀ * X) :
    ridgeRisk H X τ (G + B) = ridgeRisk H X τ G + frobSq (H * B) + τ * frobSq B ∧
      ridgeRisk H X τ G ≤ ridgeRisk H X τ (G + B) := by
  have hCross :
      ∑ t : T, ∑ j : n, (X - H * G) t j * (H * B) t j =
        τ * ∑ i : m, ∑ j : n, G i j * B i j := by
    rw [frob_inner]
    have hRes : Hᵀ * (X - H * G) = τ • G := by
      rw [Matrix.mul_sub, ← Matrix.mul_assoc]
      have hExpand : Hᵀ * H * G + τ • G = Hᵀ * X := by
        simpa [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_assoc] using hNorm
      rw [← hExpand]
      abel
    rw [hRes, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    simp only [Matrix.smul_apply, smul_eq_mul]
    ring
  have hQuad1 :
      frobSq (X - H * (G + B)) =
        frobSq (X - H * G) - 2 * (∑ t : T, ∑ j : n, (X - H * G) t j * (H * B) t j) +
          frobSq (H * B) := by
    simp only [frobSq, Matrix.mul_add, Matrix.sub_apply, Matrix.add_apply]
    have hTerm : ∀ t j,
        (X t j - ((H * G) t j + (H * B) t j)) ^ 2 =
          (X t j - (H * G) t j) ^ 2 - 2 * ((X t j - (H * G) t j) * (H * B) t j) +
            (H * B) t j ^ 2 := fun t j ↦ by ring
    simp_rw [hTerm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hQuad2 :
      frobSq (G + B) =
        frobSq G + 2 * (∑ i : m, ∑ j : n, G i j * B i j) + frobSq B := by
    simp only [frobSq, Matrix.add_apply]
    have hTerm : ∀ i j, (G i j + B i j) ^ 2 = G i j ^ 2 + 2 * (G i j * B i j) + B i j ^ 2 :=
      fun i j ↦ by ring
    simp_rw [hTerm, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hEq : ridgeRisk H X τ (G + B) = ridgeRisk H X τ G + frobSq (H * B) + τ * frobSq B := by
    simp only [ridgeRisk]
    rw [hQuad1, hQuad2, hCross]
    ring
  refine ⟨hEq, ?_⟩
  have hHB : 0 ≤ frobSq (H * B) := frob_nonneg _
  have hB : 0 ≤ τ * frobSq B := mul_nonneg hτ (frob_nonneg _)
  linarith

/-- Exact linear-regime Gauss–Newton identification without forming `Wᵀ`:
whenever `H = X W`, the purely forward cross-covariance satisfies `Hᵀ X = Wᵀ (Xᵀ X)` and
`(Hᵀ H + τ I) G = Hᵀ X` is identically `(Wᵀ Xᵀ X W + τ I) G = Wᵀ (Xᵀ X)`. -/
theorem ridge_linear {T m n : Type*} [Fintype T] [Fintype m] [Fintype n] [DecidableEq m]
    (X : Matrix T n ℝ) (W : Matrix n m ℝ) (τ : ℝ) (G : Matrix m n ℝ) :
    ((X * W)ᵀ * (X * W) + τ • (1 : Matrix m m ℝ)) * G = (X * W)ᵀ * X ↔
      (Wᵀ * (Xᵀ * X) * W + τ • (1 : Matrix m m ℝ)) * G = Wᵀ * (Xᵀ * X) := by
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

/-- Universal strict positive descent alignment of ridge Woodbury preconditioning:
for any `X`, any `τ > 0`, and any `v` solving `(Xᵀ X + τ I) v = r`,
`⟨r, v⟩ = ‖X v‖² + τ ‖v‖² ≥ τ ‖v‖²` (strictly positive whenever `v ≠ 0`). -/
theorem ridge_pos {T m : Type*} [Fintype T] [Fintype m] [DecidableEq m]
    (X : Matrix T m ℝ) {τ : ℝ} (hτ : 0 < τ) (v r : m → ℝ)
    (hSolve : (Xᵀ * X + τ • (1 : Matrix m m ℝ)) *ᵥ v = r) :
    r ⬝ᵥ v = (X *ᵥ v) ⬝ᵥ (X *ᵥ v) + τ * (v ⬝ᵥ v) ∧
      τ * (v ⬝ᵥ v) ≤ r ⬝ᵥ v ∧
      (0 < v ⬝ᵥ v → 0 < r ⬝ᵥ v) := by
  have hId : r ⬝ᵥ v = (X *ᵥ v) ⬝ᵥ (X *ᵥ v) + τ * (v ⬝ᵥ v) := by
    rw [← hSolve, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, add_dotProduct,
      smul_dotProduct, smul_eq_mul, ← Matrix.mulVec_mulVec, Matrix.mulVec_transpose,
      ← Matrix.dotProduct_mulVec, dotProduct_comm]
  have hXv : 0 ≤ (X *ᵥ v) ⬝ᵥ (X *ᵥ v) := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun _ _ ↦ mul_self_nonneg _
  refine ⟨hId, by linarith, fun hv ↦ ?_⟩
  have hPos : 0 < τ * (v ⬝ᵥ v) := mul_pos hτ hv
  linarith

/-- Explicit rank-deficient counterexample at `τ = 0`: the rank-1 activation matrix `X = !![1, 1; 0, 0]`
has a nonzero null vector `v = ![1, -1]` with `(Xᵀ X) v = 0`, whereas every `τ > 0` makes
`⟨(Xᵀ X + τ I) v, v⟩ = 2 τ > 0`. -/
theorem ridge_gap :
    let X : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 0, 0]
    let v : Fin 2 → ℝ := ![1, -1]
    (Xᵀ * X) *ᵥ v = 0 ∧
      0 < v ⬝ᵥ v ∧
      ∀ τ : ℝ, 0 < τ → 0 < ((Xᵀ * X + τ • (1 : Matrix (Fin 2) (Fin 2) ℝ)) *ᵥ v) ⬝ᵥ v := by
  intro X v
  have hNull : (Xᵀ * X) *ᵥ v = 0 := by
    ext i
    fin_cases i <;>
      norm_num [X, v, Matrix.mulVec, Matrix.mul_apply, dotProduct, Fin.sum_univ_two]
  have hv : 0 < v ⬝ᵥ v := by norm_num [v, dotProduct, Fin.sum_univ_two]
  refine ⟨hNull, hv, fun τ hτ ↦ ?_⟩
  have hPos := (ridge_pos X hτ v ((Xᵀ * X + τ • 1) *ᵥ v) rfl).2.2 hv
  exact hPos

/-! ### 4. Newton–Schulz Quadratic Contraction and Frobenius-Norm Tightness -/

/-- Single Newton–Schulz matrix inverse iteration `Y_{k+1} = Y_k (2 I - A Y_k)`. -/
def nsStep {d : Type*} [Fintype d] [DecidableEq d] (A Y : Matrix d d ℝ) : Matrix d d ℝ :=
  Y * ((2 : ℝ) • (1 : Matrix d d ℝ) - A * Y)

/-- `k`-step Newton–Schulz iterate starting from `Y₀`. -/
def nsIter {d : Type*} [Fintype d] [DecidableEq d] (A Y0 : Matrix d d ℝ) : ℕ → Matrix d d ℝ
  | 0 => Y0
  | k + 1 => nsStep A (nsIter A Y0 k)

/-- Exact quadratic residual contraction of Newton–Schulz: `I - A Y_k = (I - A Y₀)^(2^k)` for all `k`. -/
theorem ns_err {d : Type*} [Fintype d] [DecidableEq d] (A Y0 : Matrix d d ℝ) (k : ℕ) :
    (1 : Matrix d d ℝ) - A * nsIter A Y0 k = ((1 : Matrix d d ℝ) - A * Y0) ^ (2 ^ k) := by
  induction k with
  | zero =>
      simp [nsIter, pow_one]
  | succ k ih =>
      have hOneStep :
          (1 : Matrix d d ℝ) - A * nsStep A (nsIter A Y0 k) =
            ((1 : Matrix d d ℝ) - A * nsIter A Y0 k) *
              ((1 : Matrix d d ℝ) - A * nsIter A Y0 k) := by
        set M : Matrix d d ℝ := A * nsIter A Y0 k
        have hL : A * nsStep A (nsIter A Y0 k) = M * ((2 : ℝ) • 1 - M) := by
          simp only [nsStep, M, Matrix.mul_assoc]
        rw [hL]
        simp only [two_smul, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add, Matrix.mul_one,
          Matrix.one_mul]
        abel
      rw [nsIter, hOneStep, ih, ← pow_add, pow_succ, mul_two]

/-- Operator-norm bound by Frobenius norm: `‖A u‖² ≤ ‖A‖_F² ‖u‖²` for every matrix `A` and vector `u`. -/
theorem frob_bound {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) (u : n → ℝ) :
    (A *ᵥ u) ⬝ᵥ (A *ᵥ u) ≤ frobSq A * (u ⬝ᵥ u) := by
  have hRow : ∀ i : m, ((A *ᵥ u) i) ^ 2 ≤ (∑ j : n, A i j ^ 2) * (u ⬝ᵥ u) := by
    intro i
    simpa [Matrix.mulVec, dotProduct, sq] using
      Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset n) (fun j ↦ A i j) u
  calc
    (A *ᵥ u) ⬝ᵥ (A *ᵥ u) = ∑ i : m, ((A *ᵥ u) i) ^ 2 := by
        simp only [dotProduct, sq]
    _ ≤ ∑ i : m, (∑ j : n, A i j ^ 2) * (u ⬝ᵥ u) :=
        Finset.sum_le_sum fun i _ ↦ hRow i
    _ = frobSq A * (u ⬝ᵥ u) := by
        simp only [frobSq, Finset.sum_mul]

/-- Exact Frobenius-vs-trace tightness for every Gram-plus-ridge matrix `A = Xᵀ X + τ I` (`τ ≥ 0`):
`‖A‖_F² ≤ (tr A)²`, certifying that `Y₀ = ‖A‖_F⁻¹ I` is always at least as aggressive as `tr(A)⁻¹ I`
while staying strictly inside the Newton–Schulz spectral basin. -/
theorem frob_trace {T d : Type*} [Fintype T] [Fintype d] [DecidableEq d]
    (X : Matrix T d ℝ) {τ : ℝ} (hτ : 0 ≤ τ) :
    let A : Matrix d d ℝ := Xᵀ * X + τ • (1 : Matrix d d ℝ)
    frobSq A ≤ (Matrix.trace A) ^ 2 := by
  intro A
  have hEntry : ∀ i j : d, A i j ^ 2 ≤ A i i * A j j := by
    intro i j
    by_cases hij : i = j
    · subst hij; rw [sq]
    · have hOff : A i j = ∑ t : T, X t i * X t j := by
        simp [A, Matrix.add_apply, Matrix.mul_apply, hij]
      have hDi : ∑ t : T, X t i ^ 2 ≤ A i i := by
        have hEq : A i i = (∑ t : T, X t i ^ 2) + τ := by
          simp [A, Matrix.add_apply, Matrix.mul_apply, sq]
        linarith
      have hDj : ∑ t : T, X t j ^ 2 ≤ A j j := by
        have hEq : A j j = (∑ t : T, X t j ^ 2) + τ := by
          simp [A, Matrix.add_apply, Matrix.mul_apply, sq]
        linarith
      have hCS : (∑ t : T, X t i * X t j) ^ 2 ≤
          (∑ t : T, X t i ^ 2) * (∑ t : T, X t j ^ 2) :=
        Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun t ↦ X t i) (fun t ↦ X t j)
      have hNonnegI : 0 ≤ ∑ t : T, X t i ^ 2 := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
      have hNonnegJ : 0 ≤ ∑ t : T, X t j ^ 2 := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
      rw [hOff]
      calc
        (∑ t : T, X t i * X t j) ^ 2
            ≤ (∑ t : T, X t i ^ 2) * (∑ t : T, X t j ^ 2) := hCS
        _ ≤ A i i * (∑ t : T, X t j ^ 2) := mul_le_mul_of_nonneg_right hDi hNonnegJ
        _ ≤ A i i * A j j := mul_le_mul_of_nonneg_left hDj (le_trans hNonnegI hDi)
  calc
    frobSq A = ∑ i : d, ∑ j : d, A i j ^ 2 := rfl
    _ ≤ ∑ i : d, ∑ j : d, A i i * A j j :=
        Finset.sum_le_sum fun i _ ↦ Finset.sum_le_sum fun j _ ↦ hEntry i j
    _ = (∑ i : d, A i i) * (∑ j : d, A j j) := by
        simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    _ = (Matrix.trace A) ^ 2 := by
        simp only [Matrix.trace, Matrix.diag, sq]

/-- Exact `√d` tightness separation on the identity matrix `I_d`:
`‖I_d‖_F² = d`, whereas `(tr I_d)² = d²` (`‖I_d‖_F < tr I_d` strictly for every `d ≥ 2`). -/
theorem frob_gap {d : ℕ} (hd : 2 ≤ d) :
    frobSq (1 : Matrix (Fin d) (Fin d) ℝ) = (d : ℝ) ∧
      (Matrix.trace (1 : Matrix (Fin d) (Fin d) ℝ)) ^ 2 = (d : ℝ) ^ 2 ∧
      frobSq (1 : Matrix (Fin d) (Fin d) ℝ) < (Matrix.trace (1 : Matrix (Fin d) (Fin d) ℝ)) ^ 2 := by
  have hF : frobSq (1 : Matrix (Fin d) (Fin d) ℝ) = (d : ℝ) := by
    simp only [frobSq, Matrix.one_apply]
    simp
  have hT : (Matrix.trace (1 : Matrix (Fin d) (Fin d) ℝ)) ^ 2 = (d : ℝ) ^ 2 := by
    simp [Matrix.trace, Matrix.diag]
  refine ⟨hF, hT, ?_⟩
  rw [hF, hT]
  have hdR : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  nlinarith

/-! ### 5. Pairwise Inverse RoPE, Blended Woodbury Whitening, and Streaming Log-Sum-Exp -/

/-- Planar `2 × 2` rotary Givens block `R(c, s) = [[c, -s], [s, c]]`. -/
def ropeMat (c s : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![c, -s; s, c]

/-- Exact orthogonality of pairwise RoPE: whenever `c² + s² = 1`, `R(c, -s) R(c, s) = I₂`. -/
theorem rope_inv (c s : ℝ) (hUnit : c ^ 2 + s ^ 2 = 1) :
    ropeMat c (-s) * ropeMat c s = 1 ∧ ropeMat c s * ropeMat c (-s) = 1 := by
  constructor <;>
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [ropeMat, Matrix.mul_apply, Fin.sum_univ_two] <;>
      nlinarith

/-- Exact isometric adjointness of pairwise RoPE: `⟨R(c, s) u, v⟩ = ⟨u, R(c, -s) v⟩`,
so inverse RoPE pulls back rotated query/key targets identically. -/
theorem rope_adj (c s : ℝ) (u v : Fin 2 → ℝ) :
    (ropeMat c s *ᵥ u) ⬝ᵥ v = u ⬝ᵥ (ropeMat c (-s) *ᵥ v) := by
  simp [ropeMat, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  ring

/-- Strict positive-definiteness of blended Woodbury hidden whitening:
for any `α ∈ [0, 1)`, `τ > 0`, and `v` solving `(Xᵀ X + τ I) v = u`, the blended representation
`w = (1 - α) u + α v` satisfies `⟨u, w⟩ ≥ (1 - α) ‖u‖² > 0` for every `u ≠ 0`. -/
theorem blend_pos {T d : Type*} [Fintype T] [Fintype d] [DecidableEq d]
    (X : Matrix T d ℝ) {α τ : ℝ} (hα0 : 0 ≤ α) (hα1 : α < 1) (hτ : 0 < τ)
    (u v : d → ℝ) (hSolve : (Xᵀ * X + τ • (1 : Matrix d d ℝ)) *ᵥ v = u) :
    (1 - α) * (u ⬝ᵥ u) ≤ u ⬝ᵥ ((1 - α) • u + α • v) ∧
      (0 < u ⬝ᵥ u → 0 < u ⬝ᵥ ((1 - α) • u + α • v)) := by
  have hV : 0 ≤ u ⬝ᵥ v := by
    have hNonneg : 0 ≤ v ⬝ᵥ v := by
      simp only [dotProduct]
      exact Finset.sum_nonneg fun _ _ ↦ mul_self_nonneg _
    have hPos := (ridge_pos X hτ v u hSolve).2.1
    nlinarith
  have hSplit : u ⬝ᵥ ((1 - α) • u + α • v) = (1 - α) * (u ⬝ᵥ u) + α * (u ⬝ᵥ v) := by
    rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  have hExtra : 0 ≤ α * (u ⬝ᵥ v) := mul_nonneg hα0 hV
  refine ⟨by linarith, fun hu ↦ ?_⟩
  have hBase : 0 < (1 - α) * (u ⬝ᵥ u) := mul_pos (by linarith) hu
  linarith

/-- Exact shift-invariance of single-pass streaming online log-sum-exp rescaling:
multiplying a running shifted sum by `exp(m₁ - m₂)` preserves the exact partition function. -/
theorem lse_shift {ι : Type*} [Fintype ι] (x : ι → ℝ) (m1 m2 : ℝ) :
    Real.exp m2 * (Real.exp (m1 - m2) * ∑ i : ι, Real.exp (x i - m1)) =
      ∑ i : ι, Real.exp (x i) := by
  rw [← mul_assoc, ← Real.exp_add, add_sub_cancel, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  rw [← Real.exp_add, add_sub_cancel]

/-! ### 6. Nonlinear-Residual Gauss–Newton Decomposition, Exponential NS Rate, and Jeffreys Identity -/

/-- Exact perturbation identity of the statistical Gauss–Newton ridge pullback under nonlinear
residual `H = X W + Ξ`: whenever `(Hᵀ H + τ I) G = Hᵀ X`,
`(Wᵀ Xᵀ X W + τ I) G - Wᵀ (Xᵀ X) = Ξᵀ (X - H G) - (X W)ᵀ (Ξ G)`.
In particular, the deviation from the exact regularized Gauss–Newton pseudoinverse vanishes when
either `Ξ = 0` or `Ξ` is orthogonal to both the linear span `X W` and reconstruction error `X - H G`. -/
theorem ridge_decomp {T m n : Type*} [Fintype T] [Fintype m] [Fintype n] [DecidableEq m]
    (X : Matrix T n ℝ) (W : Matrix n m ℝ) (Ξ : Matrix T m ℝ) (τ : ℝ) (G : Matrix m n ℝ)
    (hNorm : ((X * W + Ξ)ᵀ * (X * W + Ξ) + τ • (1 : Matrix m m ℝ)) * G = (X * W + Ξ)ᵀ * X) :
    (Wᵀ * (Xᵀ * X) * W + τ • (1 : Matrix m m ℝ)) * G - Wᵀ * (Xᵀ * X) =
      Ξᵀ * (X - (X * W + Ξ) * G) - (X * W)ᵀ * (Ξ * G) := by
  have hExp :
      (X * W)ᵀ * (X * W) * G + (X * W)ᵀ * Ξ * G + Ξᵀ * ((X * W + Ξ) * G) + τ • G =
        (X * W)ᵀ * X + Ξᵀ * X := by
    have h1 := hNorm
    simp only [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul,
      Matrix.one_mul, Matrix.mul_assoc] at h1 ⊢
    abel_nf at h1 ⊢
    exact h1
  have hLHS :
      (Wᵀ * (Xᵀ * X) * W + τ • (1 : Matrix m m ℝ)) * G - Wᵀ * (Xᵀ * X) =
        (X * W)ᵀ * (X * W) * G + τ • G - (X * W)ᵀ * X := by
    simp only [Matrix.transpose_mul, Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul,
      Matrix.mul_assoc]
  have hRHS :
      Ξᵀ * (X - (X * W + Ξ) * G) - (X * W)ᵀ * (Ξ * G) =
        Ξᵀ * X - Ξᵀ * ((X * W + Ξ) * G) - (X * W)ᵀ * Ξ * G := by
    simp only [Matrix.mul_sub, Matrix.mul_assoc]
  rw [hLHS, hRHS]
  have hSub := congrArg (fun M ↦ M - (X * W)ᵀ * X - (X * W)ᵀ * Ξ * G - Ξᵀ * ((X * W + Ξ) * G)) hExp
  abel_nf at hSub ⊢
  exact hSub

/-- Exponential eigenvalue contraction bound for Frobenius-initialized Newton–Schulz:
for any eigenvalue `μ` and Frobenius upper bound `F` satisfying `0 ≤ μ ≤ F` (`0 < F`),
`(1 - μ / F)^(2^k) ≤ exp(-2^k * (μ / F))` for every step `k : ℕ`. -/
theorem ns_rate {μ F : ℝ} (hF : 0 < F) (hLe : μ ≤ F) (k : ℕ) :
    (1 - μ / F) ^ (2 ^ k) ≤ Real.exp (-(2 ^ k : ℝ) * (μ / F)) := by
  have hNonneg : 0 ≤ 1 - μ / F := by
    have : μ / F ≤ 1 := (div_le_one hF).mpr hLe
    linarith
  have h1 : 1 - μ / F ≤ Real.exp (-(μ / F)) := by
    linarith [Real.add_one_le_exp (-(μ / F))]
  calc
    (1 - μ / F) ^ (2 ^ k) ≤ (Real.exp (-(μ / F))) ^ (2 ^ k) :=
        pow_le_pow_left₀ hNonneg h1 (2 ^ k)
    _ = Real.exp (((2 ^ k : ℕ) : ℝ) * (-(μ / F))) := (Real.exp_nat_mul _ (2 ^ k)).symm
    _ = Real.exp (-(2 ^ k : ℝ) * (μ / F)) := by push_cast; ring_nf

/-- Exact Jeffreys-divergence quantitative ascent identity for exponentially tilted posteriors:
for any strictly positive simplex prior `a` (`∑ a_j = 1`, `a_j > 0`), agreements `r`, and `β > 0`,
with tilted posterior `h_j = a_j exp(β r_j) / Z`,
`β (∑ h_j r_j - ∑ a_j r_j) = KL(h ‖ a) + KL(a ‖ h) ≥ 0`. -/
theorem em_jeffreys {ι : Type*} [Fintype ι] (a r : ι → ℝ)
    (ha : ∀ j : ι, 0 < a j) (hSum : ∑ j : ι, a j = 1) (β : ℝ) :
    let Z : ℝ := ∑ k : ι, a k * Real.exp (β * r k)
    let h : ι → ℝ := fun j ↦ a j * Real.exp (β * r j) / Z
    β * (∑ j : ι, h j * r j - ∑ j : ι, a j * r j) =
      (∑ j : ι, h j * Real.log (h j / a j)) + (∑ j : ι, a j * Real.log (a j / h j)) := by
  intro Z h
  have hZpos : 0 < Z := by
    have hNonempty : Nonempty ι := by
      by_contra hEmpty
      have h0 : ∑ j : ι, a j = 0 := Finset.sum_eq_zero fun j _ ↦ (hEmpty ⟨j⟩).elim
      linarith
    exact Finset.sum_pos (fun k _ ↦ mul_pos (ha k) (Real.exp_pos _)) Finset.univ_nonempty
  have hhSum : ∑ j : ι, h j = 1 := by
    simp only [h, ← Finset.sum_div]
    exact div_self hZpos.ne'
  have hLog1 : ∀ j : ι, Real.log (h j / a j) = β * r j - Real.log Z := by
    intro j
    have hSimp : h j / a j = Real.exp (β * r j) / Z := by
      simp only [h]
      field_simp [(ha j).ne', hZpos.ne']
    rw [hSimp, Real.log_div (Real.exp_pos _).ne' hZpos.ne', Real.log_exp]
  have hLog2 : ∀ j : ι, Real.log (a j / h j) = Real.log Z - β * r j := by
    intro j
    have hSimp : a j / h j = Z / Real.exp (β * r j) := by
      simp only [h]
      field_simp [(ha j).ne', hZpos.ne', (Real.exp_pos _).ne']
    rw [hSimp, Real.log_div hZpos.ne' (Real.exp_pos _).ne', Real.log_exp]
  have hKL1 : ∑ j : ι, h j * Real.log (h j / a j) = β * (∑ j : ι, h j * r j) - Real.log Z := by
    simp_rw [hLog1, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hhSum, one_mul]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ ↦ by ring
  have hKL2 : ∑ j : ι, a j * Real.log (a j / h j) = Real.log Z - β * (∑ j : ι, a j * r j) := by
    simp_rw [hLog2, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hSum, one_mul]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ ↦ by ring
  rw [hKL1, hKL2]
  ring

end

end

end BauxResearch.Optimization.WakeFlow
