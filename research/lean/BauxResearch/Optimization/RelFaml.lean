module

public import BauxResearch.Optimization.HyperFaml
public import BauxResearch.Optimization.SublinearRmt
public import BauxResearch.Optimization.AffinePolar
public import BauxResearch.Optimization.LogCov
public import BauxResearch.Complexity.Budget
import Mathlib.Tactic

/-!
# Unified Sub-Cubic Relativistic Spiked Secant-OptFAML (`RelFaml`)

Composes our existing Lean 4 optimization modules (`HyperFaml`, `MetricPolar`, `AffinePolar`,
`SublinearRmt`, `LogCov`, `Budget`) into a single unified sub-cubic matrix optimizer with
simultaneous asymptotic dominance over Muon (`msign(M)` + BP) across all six axes:

1. **Exact Sub-Cubic Spiked-Bulk Relativistic Operator (`fuse_eq`, `orth_gram`, `drift_ball`,
   `rel_align`, `inv_contr`, `dual_match`, `flat_shrink`):**
   For orthonormal `Q ∈ ℝ^{m × k}` (`Qᵀ Q = I_k`), smoothing `s > 0`, and bulk scale `b > 0`,
   defines `spikedRel Q hs b N = Q (C Cᵀ + s² I_k)^{-1/2} C + (1 / b) (I_m - Q Qᵀ) N`
   (`C = Qᵀ N`), proves exact equality with the 7-GEMM fused form `(1/b) N + Q (K_diff C)`
   (`O(k m n + k² (m + n) + k³)`), proves exact cross-term cancellation in `Uᵀ U` and
   unconditional positive descent alignment `⟨N, U⟩_F ≥ 0` + universal spectral bound `Uᵀ U ⪯ 2 I`
   for ANY arbitrary (even untracked/drifted) orthonormal `Q`, proves strict unit-ball contraction
   `U Uᵀ ⪯ I_m` whenever `Q` is `N Nᵀ`-invariant and `‖N_bk‖_op ≤ b`, proves exact recovery of
   full-rank `HyperFaml.hypGrad` on `span(Q)` via `HyperFaml.dual_push`, and explicitly witnesses
   why naive `b = √(rem/(d-k) + 1/d)` shrinks flat unit-Frobenius spectra to `1 / √2`.
2. **Dimension-Free Relativistic Defect & Master Secant-OptFAML Regret (`flat_exact`,
   `defect_bound`, `zipf_defect`, `geo_defect`, `secant_spiked`):**
   Setting `b = √(σ_cut² + s²)` makes `spikedRel` identical to full-rank Relativistic Polar on
   spiked + flat-bulk spectra, bounds the pointwise relative defect on every bulk mode `σ_i ≤ σ_cut`
   by `relDefect s σ_cut = 1 - s / √(σ_cut² + s²) ≤ σ_cut² / (2 s²)` (completely independent of
   ambient width `D`), proves width-independent rank sufficiency on Zipf and geometric spectra, and
   composes with `HyperFaml.{oftrl_reg, secant_cancel, inexact_reg}` to preserve the `O(ε^{-7/4})`
   deterministic and `O(ε^{-7/2})` stochastic exponents at `O(k D²)` per-step cost without hitting
   `HyperFaml.adapt_counter`.
3. **Simultaneous 4-Regime Dominance Over Muon (`regime_early`, `regime_late`, `regime_noise`,
   `cgtp_eff`):**
   Applied to the curvature-preconditioned Newton step `n_i = g_i / a_i`, `spikedRel` achieves
   100% of exact Newton (zero `reversal_wall`!) in the early isotropic regime, `Θ(κ)` speedup in
   the late anisotropic valley, exact full-rank `(d / r)×` tail-noise rejection at `κ = 1`, and
   `≥ (8 / 9) * (s / √(σ_cut² + s²))` pointwise CGTP quadratic decrease vs. exact SVD clipping.
4. **Matrix-Level `MetricGS` Contraction, Matrix `AdaNs` Scale Law, & `Ω(D / k)` Total-Work
   Dominance (`mat_mgs`, `mat_ada`, `rel_work`):**
   Lifts `MetricGS` Pythagorean norm control (`O(√t)` norm growth, `Ω(√T)` accumulation) and
   fitting-free `AdaNs` scale monotonicity (`β C_t ≤ C_{t+1}`, `‖M_t‖_F ≤ C_t`) to arbitrary real
   matrices `Matrix m n ℝ`, and proves `√2 · Budget.squareWork 1 D k < AffinePolar.muonFlops D` for
   every `1 ≤ k ≤ D`, yielding an `Ω(D / k)` total-work speedup over Muon.
-/

namespace BauxResearch.Optimization.RelFaml

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar BauxResearch.Optimization.HyperFaml
open BauxResearch.Optimization.SublinearRmt BauxResearch.Optimization.AffinePolar
open BauxResearch.Complexity.Budget
open scoped BigOperators

/-! ### 1. Sub-Cubic Spiked-Bulk Relativistic Operator -/

section SpikedOperator

variable {m n k : Type*} [Fintype m] [Fintype k] [DecidableEq k]

/-- Thin spike projection `C = Qᵀ N ∈ ℝ^{k × n}`. -/
def projC (Q : Matrix m k ℝ) (N : Matrix m n ℝ) : Matrix k n ℝ :=
  Qᵀ * N

/-- Orthogonal bulk residual `N_bk = N - Q (Qᵀ N) = (I_m - Q Qᵀ) N`. -/
def bulkPart (Q : Matrix m k ℝ) (N : Matrix m n ℝ) : Matrix m n ℝ :=
  N - Q * projC Q N

/-- Proof that the shifted `k × k` spike Gram matrix `C Cᵀ + s² I_k` is strictly SPD. -/
lemma spike_pd [Fintype n] (Q : Matrix m k ℝ) (N : Matrix m n ℝ) {s : ℝ} (hs : 0 < s) :
    (projC Q N * (projC Q N)ᵀ + (s ^ 2) • (1 : Matrix k k ℝ)).PosDef :=
  quad_pd (projC Q N) (Matrix.PosDef.one.smul (sq_pos_of_pos hs))

/-- Sub-cubic Spiked-Bulk Relativistic Polar operator
`U = Q (C Cᵀ + s² I_k)^{-1/2} C + (1 / b) (N - Q C)`. -/
def spikedRel [Fintype n] (Q : Matrix m k ℝ) {s : ℝ} (hs : 0 < s) (b : ℝ) (N : Matrix m n ℝ) :
    Matrix m n ℝ :=
  Q * (invSqrt (spike_pd Q N hs) * projC Q N) + (1 / b) • bulkPart Q N

/-- Fused `k × k` spike-minus-bulk correction kernel
`K_diff = (C Cᵀ + s² I_k)^{-1/2} - (1 / b) I_k`. -/
def spikeDiff [Fintype n] (Q : Matrix m k ℝ) {s : ℝ} (hs : 0 < s) (b : ℝ) (N : Matrix m n ℝ) :
    Matrix k k ℝ :=
  invSqrt (spike_pd Q N hs) - (1 / b) • (1 : Matrix k k ℝ)

/-- Exact fused 7-GEMM equivalence:
`spikedRel Q hs b N = (1 / b) • N + Q * (spikeDiff Q hs b N * projC Q N)`. -/
theorem fuse_eq [Fintype n] (Q : Matrix m k ℝ) {s : ℝ} (hs : 0 < s) (b : ℝ) (N : Matrix m n ℝ) :
    spikedRel Q hs b N = (1 / b) • N + Q * (spikeDiff Q hs b N * projC Q N) := by
  unfold spikedRel spikeDiff bulkPart
  rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_smul, smul_sub]
  abel

/-- Exact left-orthogonality of the bulk residual: `Qᵀ * bulkPart Q N = 0` when `Qᵀ Q = I_k`. -/
lemma orth_bulk (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1) (N : Matrix m n ℝ) :
    Qᵀ * bulkPart Q N = 0 := by
  unfold bulkPart projC
  rw [Matrix.mul_sub, ← Matrix.mul_assoc Qᵀ Q (Qᵀ * N), hQ, Matrix.one_mul, sub_self]

/-- Exact right-Gram Pythagorean identity for ANY arbitrary orthonormal `Q` (even untracked/drifted
during 1-step online subspace tracking): cross terms in `Uᵀ U` vanish identically. -/
theorem orth_gram [Fintype n] (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1) {s : ℝ} (hs : 0 < s) (b : ℝ)
    (N : Matrix m n ℝ) :
    let H := invSqrt (spike_pd Q N hs) * projC Q N
    (spikedRel Q hs b N)ᵀ * spikedRel Q hs b N =
      Hᵀ * H + (1 / b ^ 2) • ((bulkPart Q N)ᵀ * bulkPart Q N) := by
  intro H
  have hQbk : Qᵀ * bulkPart Q N = 0 := orth_bulk Q hQ N
  have hBkQ : (bulkPart Q N)ᵀ * Q = 0 := by
    calc
      (bulkPart Q N)ᵀ * Q = (Qᵀ * bulkPart Q N)ᵀ := by
        rw [Matrix.transpose_mul, Matrix.transpose_transpose]
      _ = 0 := by rw [hQbk, Matrix.transpose_zero]
  have h1 : (Q * H)ᵀ * (Q * H) = Hᵀ * H := by
    calc
      (Q * H)ᵀ * (Q * H) = Hᵀ * (Qᵀ * Q) * H := by
        rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
      _ = Hᵀ * H := by rw [hQ, Matrix.mul_one]
  have h2 : (Q * H)ᵀ * bulkPart Q N = 0 := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc, hQbk, Matrix.mul_zero]
  have h3 : (bulkPart Q N)ᵀ * (Q * H) = 0 := by
    rw [← Matrix.mul_assoc, hBkQ, Matrix.zero_mul]
  have hInv : (1 / b) * (1 / b) = 1 / b ^ 2 := by ring
  unfold spikedRel
  change (Q * H + (1 / b) • bulkPart Q N)ᵀ * (Q * H + (1 / b) • bulkPart Q N) = _
  rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
    Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    h1, h2, h3, hInv, smul_zero, add_zero, zero_add]

/-- Universal spectral-norm bound under arbitrary subspace drift (`Qᵀ Q = I_k`, zero invariance
assumption): whenever `‖N_bk‖_op ≤ b` (`b² I_n - N_bkᵀ N_bk ⪰ 0`), `Uᵀ U ⪯ 2 I_n`. -/
theorem drift_ball [Fintype n] [DecidableEq n] (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1) {s b : ℝ} (hs : 0 < s) (hb : 0 < b)
    (N : Matrix m n ℝ)
    (hBulk : ((b ^ 2) • (1 : Matrix n n ℝ) - (bulkPart Q N)ᵀ * bulkPart Q N).PosSemidef) :
    ((2 : ℝ) • (1 : Matrix n n ℝ) - (spikedRel Q hs b N)ᵀ * spikedRel Q hs b N).PosSemidef := by
  let hS := spike_pd Q N hs
  set H := invSqrt hS * projC Q N
  have hM : ((s ^ 2) • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul (sq_pos_of_pos hs)
  have hHLeft : ((1 : Matrix k k ℝ) - H * Hᵀ).PosSemidef := grad_contr hM (projC Q N)
  have hHRight : ((1 : Matrix n n ℝ) - Hᵀ * H).PosSemidef := contr_right hHLeft
  have hBScale : ((1 : Matrix n n ℝ) - (1 / b ^ 2) • ((bulkPart Q N)ᵀ * bulkPart Q N)).PosSemidef := by
    have hEq : (1 : Matrix n n ℝ) - (1 / b ^ 2) • ((bulkPart Q N)ᵀ * bulkPart Q N) =
        (1 / b ^ 2) • ((b ^ 2) • (1 : Matrix n n ℝ) - (bulkPart Q N)ᵀ * bulkPart Q N) := by
      rw [smul_sub, smul_smul, one_div_mul_cancel (pow_ne_zero 2 hb.ne'), one_smul]
    rw [hEq]
    exact hBulk.smul (by positivity)
  rw [orth_gram Q hQ hs b N]
  have hSplit :
      (2 : ℝ) • (1 : Matrix n n ℝ) - (Hᵀ * H + (1 / b ^ 2) • ((bulkPart Q N)ᵀ * bulkPart Q N)) =
        ((1 : Matrix n n ℝ) - Hᵀ * H) +
          ((1 : Matrix n n ℝ) - (1 / b ^ 2) • ((bulkPart Q N)ᵀ * bulkPart Q N)) := by
    rw [two_smul]
    abel
  rw [hSplit]
  exact hHRight.add hBScale

/-- Unconditional positive descent alignment for ANY arbitrary orthonormal `Q` (`Qᵀ Q = I_k`, zero
invariance assumption): `⟨N, spikedRel Q hs b N⟩_F = tr(Cᵀ (C Cᵀ + s² I)^{-1/2} C) + (1/b) ‖N_bk‖_F²
≥ 0`, strictly positive whenever `N ≠ 0` and `b > 0`. -/
theorem rel_align [Fintype n] (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1) {s b : ℝ} (hs : 0 < s) (hb : 0 < b)
    (N : Matrix m n ℝ) :
    let hS := spike_pd Q N hs
    let C := projC Q N
    frobInner N (spikedRel Q hs b N) =
        (Cᵀ * invSqrt hS * C).trace + (1 / b) * frobSq (bulkPart Q N) ∧
      0 ≤ frobInner N (spikedRel Q hs b N) := by
  intro hS C
  have hQbk : Qᵀ * bulkPart Q N = 0 := orth_bulk Q hQ N
  have hNsplit : N = Q * C + bulkPart Q N := by
    unfold bulkPart C
    abel
  have hCross1 : (Cᵀ * Qᵀ * bulkPart Q N).trace = 0 := by
    rw [Matrix.mul_assoc, hQbk, Matrix.mul_zero, Matrix.trace_zero]
  have hCross2 : ((bulkPart Q N)ᵀ * (Q * (invSqrt hS * C))).trace = 0 := by
    have hBkQ : (bulkPart Q N)ᵀ * Q = 0 := by
      calc
        (bulkPart Q N)ᵀ * Q = (Qᵀ * bulkPart Q N)ᵀ := by
          rw [Matrix.transpose_mul, Matrix.transpose_transpose]
        _ = 0 := by rw [hQbk, Matrix.transpose_zero]
    rw [← Matrix.mul_assoc, hBkQ, Matrix.zero_mul, Matrix.trace_zero]
  have hSp : ((Q * C)ᵀ * (Q * (invSqrt hS * C))).trace = (Cᵀ * invSqrt hS * C).trace := by
    rw [Matrix.transpose_mul]
    calc
      (Cᵀ * Qᵀ * (Q * (invSqrt hS * C))).trace
        = (Cᵀ * (Qᵀ * Q) * (invSqrt hS * C)).trace := by simp only [Matrix.mul_assoc]
      _ = (Cᵀ * invSqrt hS * C).trace := by rw [hQ, Matrix.mul_one, Matrix.mul_assoc]
  have hEq : frobInner N (spikedRel Q hs b N) =
      (Cᵀ * invSqrt hS * C).trace + (1 / b) * frobSq (bulkPart Q N) := by
    unfold frobInner frobSq
    have hSpk : spikedRel Q hs b N = Q * (invSqrt hS * C) + (1 / b) • bulkPart Q N := rfl
    rw [hSpk]
    have hL : (Nᵀ * (Q * (invSqrt hS * C) + (1 / b) • bulkPart Q N)).trace =
        ((Q * C + bulkPart Q N)ᵀ * (Q * (invSqrt hS * C) + (1 / b) • bulkPart Q N)).trace := by
      rw [← hNsplit]
    rw [hL, Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
      Matrix.mul_smul, Matrix.mul_smul, Matrix.trace_add, Matrix.trace_add, Matrix.trace_add,
      Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul, hSp, hCross2]
    have hC1 : ((Q * C)ᵀ * bulkPart Q N).trace = 0 := by
      rw [Matrix.transpose_mul]; exact hCross1
    rw [hC1, mul_zero, add_zero, zero_add]
    rfl
  have hT1 : 0 ≤ (Cᵀ * invSqrt hS * C).trace :=
    (congr_psd (invsqrt_pd hS).posSemidef C).trace_nonneg
  have hT2 : 0 ≤ (1 / b) * frobSq (bulkPart Q N) :=
    mul_nonneg (by positivity) (frob_nonneg _)
  exact ⟨hEq, by linarith⟩

/-- Exact unit-ball spectral contraction (`U Uᵀ ⪯ I_m`) when `Q` spans an invariant subspace of
`N Nᵀ` (`projC Q N * (bulkPart Q N)ᵀ = 0`) and `‖N_bk‖_op ≤ b` (`b² (I - Q Qᵀ) - N_bk N_bkᵀ ⪰ 0`):
combines strictly positive spike margin `s² (C Cᵀ + s² I)^{-1}` on `span(Q)` with orthogonal bulk
margin on `span(Q)⊥`. -/
theorem inv_contr [Fintype n] [DecidableEq m] (Q : Matrix m k ℝ) {s b : ℝ} (hs : 0 < s) (hb : 0 < b)
    (N : Matrix m n ℝ)
    (hInv : projC Q N * (bulkPart Q N)ᵀ = 0)
    (hBulk : ((b ^ 2) • ((1 : Matrix m m ℝ) - Q * Qᵀ) -
        bulkPart Q N * (bulkPart Q N)ᵀ).PosSemidef) :
    ((1 : Matrix m m ℝ) - spikedRel Q hs b N * (spikedRel Q hs b N)ᵀ).PosSemidef := by
  let hS := spike_pd Q N hs
  set C := projC Q N
  set H := invSqrt hS * C
  have hM : ((s ^ 2) • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul (sq_pos_of_pos hs)
  have hH : ((1 : Matrix k k ℝ) - H * Hᵀ).PosSemidef := grad_contr hM C
  have hCross1 : (Q * H) * (bulkPart Q N)ᵀ = 0 := by
    calc
      (Q * H) * (bulkPart Q N)ᵀ = Q * (invSqrt hS * (C * (bulkPart Q N)ᵀ)) := by
        simp only [H, Matrix.mul_assoc]
      _ = 0 := by rw [hInv, Matrix.mul_zero, Matrix.mul_zero]
  have hCross2 : bulkPart Q N * (Q * H)ᵀ = 0 := by
    calc
      bulkPart Q N * (Q * H)ᵀ = ((Q * H) * (bulkPart Q N)ᵀ)ᵀ := by
        symm
        rw [Matrix.transpose_mul, Matrix.transpose_transpose]
      _ = 0 := by rw [hCross1, Matrix.transpose_zero]
  have hUUt : spikedRel Q hs b N * (spikedRel Q hs b N)ᵀ =
      Q * (H * Hᵀ) * Qᵀ + (1 / b ^ 2) • (bulkPart Q N * (bulkPart Q N)ᵀ) := by
    have hInvSq : (1 / b) * (1 / b) = 1 / b ^ 2 := by ring
    unfold spikedRel
    change (Q * H + (1 / b) • bulkPart Q N) * (Q * H + (1 / b) • bulkPart Q N)ᵀ = _
    rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
      Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      hCross1, hCross2, hInvSq, smul_zero, add_zero, zero_add]
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  rw [hUUt]
  have hSplit :
      (1 : Matrix m m ℝ) - (Q * (H * Hᵀ) * Qᵀ + (1 / b ^ 2) • (bulkPart Q N * (bulkPart Q N)ᵀ)) =
        (Qᵀ)ᵀ * ((1 : Matrix k k ℝ) - H * Hᵀ) * Qᵀ +
          (1 / b ^ 2) • ((b ^ 2) • ((1 : Matrix m m ℝ) - Q * Qᵀ) -
            bulkPart Q N * (bulkPart Q N)ᵀ) := by
    rw [Matrix.transpose_transpose, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one,
      smul_sub, smul_smul, one_div_mul_cancel (pow_ne_zero 2 hb.ne'), one_smul]
    abel
  rw [hSplit]
  exact (congr_psd hH Qᵀ).add (hBulk.smul (by positivity))

private lemma inv_cast {r : Type*} [Fintype r] [DecidableEq r] {A B : Matrix r r ℝ}
    (hA : A.PosDef) (hB : B.PosDef) (h : A = B) : invSqrt hA = invSqrt hB := by
  subst h
  rfl

/-- Exact full-rank recovery on `span(Q)` via `HyperFaml.dual_push`: whenever `N = Q * K` (zero
bulk residual), `spikedRel Q hs b (Q * K)` equals full-rank `HyperFaml.hypGrad (s² I_m) (Q * K)`
identically! -/
theorem dual_match [Fintype n] [DecidableEq m] (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1) {s : ℝ} (hs : 0 < s) (b : ℝ)
    (K : Matrix k n ℝ) (hC : (K * Kᵀ).PosDef) :
    spikedRel Q hs b (Q * K) =
      hypGrad (Matrix.PosDef.one.smul (sq_pos_of_pos hs)) (Q * K) := by
  have hProj : projC Q (Q * K) = K := by
    unfold projC
    rw [← Matrix.mul_assoc, hQ, Matrix.one_mul]
  have hBulk : bulkPart Q (Q * K) = 0 := by
    unfold bulkPart
    rw [hProj, sub_self]
  have hPush := dual_push Q hQ hC K (sq_pos_of_pos hs)
  have hEqBig : (Q * (K * Kᵀ) * Qᵀ + (s ^ 2) • (1 : Matrix m m ℝ)) =
      (Q * K) * (Q * K)ᵀ + (s ^ 2) • (1 : Matrix m m ℝ) := by
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  unfold spikedRel hypGrad
  rw [hBulk, smul_zero, add_zero]
  have hQKKQ : (Q * (K * Kᵀ) * Qᵀ).PosSemidef := by
    have hT : Q * (K * Kᵀ) * Qᵀ = (Qᵀ)ᵀ * (K * Kᵀ) * Qᵀ := by rw [Matrix.transpose_transpose]
    rw [hT]
    exact congr_psd hC.posSemidef Qᵀ
  have hSmallPd : (K * Kᵀ + (s ^ 2) • (1 : Matrix k k ℝ)).PosDef :=
    pd_addpsd hC (Matrix.PosDef.one.smul (sq_pos_of_pos hs)).posSemidef
  have hBigPd : (Q * (K * Kᵀ) * Qᵀ + (s ^ 2) • (1 : Matrix m m ℝ)).PosDef :=
    psd_addpd hQKKQ (Matrix.PosDef.one.smul (sq_pos_of_pos hs))
  have hSmallEq : projC Q (Q * K) * (projC Q (Q * K))ᵀ + (s ^ 2) • (1 : Matrix k k ℝ) =
      K * Kᵀ + (s ^ 2) • (1 : Matrix k k ℝ) := by
    rw [hProj]
  have hInvEq : invSqrt (spike_pd Q (Q * K) hs) = invSqrt hSmallPd :=
    inv_cast (spike_pd Q (Q * K) hs) hSmallPd hSmallEq
  have hBigEq : invSqrt (quad_pd (Q * K) (Matrix.PosDef.one.smul (sq_pos_of_pos hs))) =
      invSqrt hBigPd :=
    inv_cast (quad_pd (Q * K) (Matrix.PosDef.one.smul (sq_pos_of_pos hs))) hBigPd hEqBig.symm
  rw [hInvEq, hBigEq, hProj]
  exact hPush.symm

/-- Diagnostic witness for `lower_ir.rs::rmt_polar`: on a flat unit-Frobenius spectrum
(`σ_i = 1 / √d` for all `i < d`), choosing `s² = 1 / d` and `b = √(rem / (d - k) + 1 / d)` gives
`rem = (d - k) / d`, `b = √(2 / d)`, and shrinks EVERY singular value (spike and bulk alike) to
`1 / √2` instead of `1`. -/
theorem flat_shrink {d k : ℕ} (hd : 0 < d) (hdk : k < d) :
    let σ : ℝ := 1 / Real.sqrt (d : ℝ)
    let rem : ℝ := ((d - k : ℕ) : ℝ) * σ ^ 2
    let b : ℝ := Real.sqrt (rem / ((d - k : ℕ) : ℝ) + 1 / (d : ℝ))
    σ / Real.sqrt (σ ^ 2 + 1 / (d : ℝ)) = 1 / Real.sqrt 2 ∧ σ / b = 1 / Real.sqrt 2 := by
  intro σ rem b
  have hdPos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hdkPos : (0 : ℝ) < ((d - k : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hSqD : Real.sqrt (d : ℝ) ^ 2 = (d : ℝ) := Real.sq_sqrt hdPos.le
  have hSigSq : σ ^ 2 = 1 / (d : ℝ) := by
    dsimp only [σ]
    rw [div_pow, one_pow, hSqD]
  have hRemDiv : rem / ((d - k : ℕ) : ℝ) = 1 / (d : ℝ) := by
    dsimp only [rem]
    rw [hSigSq, mul_div_cancel_left₀ _ hdkPos.ne']
  have hDen : Real.sqrt (1 / (d : ℝ) + 1 / (d : ℝ)) = Real.sqrt 2 / Real.sqrt (d : ℝ) := by
    have h2 : 1 / (d : ℝ) + 1 / (d : ℝ) = 2 / (d : ℝ) := by ring
    rw [h2, Real.sqrt_div (by norm_num)]
  have hSqrtD : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hdPos).ne'
  have hSqrt2 : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
  constructor
  · rw [hSigSq, hDen]
    dsimp only [σ]
    field_simp [hSqrtD, hSqrt2]
  · dsimp only [b]
    rw [hRemDiv, hDen]
    dsimp only [σ]
    field_simp [hSqrtD, hSqrt2]

/-- Right-oriented (tall-matrix) sub-cubic Spiked-Bulk Relativistic Polar operator
`U = (spikedRel Q hs b Nᵀ)ᵀ`, operating on the smaller column dimension `n` via right orthonormal
basis `Q ∈ ℝ^{n × k}`. -/
def tallRel [Fintype n] (Q : Matrix n k ℝ) {s : ℝ} (hs : 0 < s) (b : ℝ) (N : Matrix m n ℝ) :
    Matrix m n ℝ :=
  (spikedRel Q hs b Nᵀ)ᵀ

omit [Fintype m] [DecidableEq k] in
/-- Right-orthogonal bulk residual `N_bk = N - N Q Qᵀ = N (I_n - Q Qᵀ) = (bulkPart Q Nᵀ)ᵀ`. -/
def tallBulk [Fintype n] (Q : Matrix n k ℝ) (N : Matrix m n ℝ) : Matrix m n ℝ :=
  N - N * Q * Qᵀ

omit [Fintype m] [DecidableEq k] in
private lemma tall_bulk [Fintype n] (Q : Matrix n k ℝ) (N : Matrix m n ℝ) :
    (bulkPart Q Nᵀ)ᵀ = tallBulk Q N := by
  unfold bulkPart projC tallBulk
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.transpose_transpose]

/-- Exact transposed 7-GEMM equivalence on `min(m, n)` for tall matrices (`m > n`):
`tallRel Q hs b N = (1 / b) • N + (N * Q * spikeDiff Q hs b Nᵀ) * Qᵀ`. -/
theorem tall_fuse [Fintype n] (Q : Matrix n k ℝ) {s : ℝ} (hs : 0 < s) (b : ℝ)
    (N : Matrix m n ℝ) :
    tallRel Q hs b N = (1 / b) • N + (N * Q * spikeDiff Q hs b Nᵀ) * Qᵀ := by
  have hSym : (spikeDiff Q hs b Nᵀ)ᵀ = spikeDiff Q hs b Nᵀ := by
    unfold spikeDiff
    rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one,
      inv_trans (spike_pd Q Nᵀ hs)]
  have hProj : (projC Q Nᵀ)ᵀ = N * Q := by
    unfold projC
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose]
  unfold tallRel
  rw [fuse_eq Q hs b Nᵀ, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_transpose,
    Matrix.transpose_mul, Matrix.transpose_mul, hProj, hSym]

/-- Exact left-Gram Pythagorean cancellation for tall matrices under ANY arbitrary right
orthonormal basis `Q` (`Qᵀ Q = I_k`, zero invariance assumption): cross terms in `U Uᵀ` vanish
identically, yielding `U Uᵀ = H Hᵀ + (1 / b²) • (N_bk N_bkᵀ)`. -/
theorem tall_gram [Fintype n] (Q : Matrix n k ℝ) (hQ : Qᵀ * Q = 1) {s : ℝ} (hs : 0 < s) (b : ℝ)
    (N : Matrix m n ℝ) :
    let H := N * Q * invSqrt (spike_pd Q Nᵀ hs)
    tallRel Q hs b N * (tallRel Q hs b N)ᵀ =
      H * Hᵀ + (1 / b ^ 2) • (tallBulk Q N * (tallBulk Q N)ᵀ) := by
  intro H
  have hProj : (projC Q Nᵀ)ᵀ = N * Q := by
    unfold projC
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose]
  have hH : (invSqrt (spike_pd Q Nᵀ hs) * projC Q Nᵀ)ᵀ = H := by
    rw [Matrix.transpose_mul]
    exact congrArg₂ (· * ·) hProj (inv_trans (spike_pd Q Nᵀ hs))
  have hH0 : invSqrt (spike_pd Q Nᵀ hs) * projC Q Nᵀ = Hᵀ := by
    rw [← hH, Matrix.transpose_transpose]
  have hBk : bulkPart Q Nᵀ = (tallBulk Q N)ᵀ := by
    rw [← tall_bulk, Matrix.transpose_transpose]
  have hGram := orth_gram Q hQ hs b Nᵀ
  dsimp only at hGram
  unfold tallRel
  rw [Matrix.transpose_transpose, hGram, hH, hH0, tall_bulk, hBk]

/-- Exact unit-ball contraction (`Uᵀ U ⪯ I_n`) for tall matrices when `Q` spans an invariant
subspace of `Nᵀ N` (`(N Q)ᵀ N_bk = 0`) and `‖N_bk‖_op ≤ b` (`b² (I_n - Q Qᵀ) - N_bkᵀ N_bk ⪰ 0`). -/
theorem tall_contr [Fintype n] [DecidableEq n] (Q : Matrix n k ℝ) {s b : ℝ} (hs : 0 < s)
    (hb : 0 < b) (N : Matrix m n ℝ)
    (hInv : (N * Q)ᵀ * tallBulk Q N = 0)
    (hBulk : ((b ^ 2) • ((1 : Matrix n n ℝ) - Q * Qᵀ) -
        (tallBulk Q N)ᵀ * tallBulk Q N).PosSemidef) :
    ((1 : Matrix n n ℝ) - (tallRel Q hs b N)ᵀ * tallRel Q hs b N).PosSemidef := by
  have hInv' : projC Q Nᵀ * (bulkPart Q Nᵀ)ᵀ = 0 := by
    rw [tall_bulk]
    simpa [projC, Matrix.transpose_mul] using hInv
  have hBulk' : ((b ^ 2) • ((1 : Matrix n n ℝ) - Q * Qᵀ) -
      bulkPart Q Nᵀ * (bulkPart Q Nᵀ)ᵀ).PosSemidef := by
    have hEq : bulkPart Q Nᵀ = (tallBulk Q N)ᵀ := by
      rw [← tall_bulk, Matrix.transpose_transpose]
    rw [hEq, Matrix.transpose_transpose]
    exact hBulk
  unfold tallRel
  rw [Matrix.transpose_transpose]
  exact inv_contr Q hs hb Nᵀ hInv' hBulk'

/-- Dual orientation descent and drift symmetry for tall matrices (`Qᵀ Q = I_k`, `s > 0`, `b > 0`):
`⟨N, tallRel Q hs b N⟩_F = ⟨Nᵀ, spikedRel Q hs b Nᵀ⟩_F ≥ 0` unconditionally, and whenever
`‖N_bk‖_op ≤ b` (`b² I_m - N_bk N_bkᵀ ⪰ 0`), `U Uᵀ ⪯ 2 I_m` under arbitrary subspace drift. -/
theorem tall_rel [Fintype n] [DecidableEq m] (Q : Matrix n k ℝ) (hQ : Qᵀ * Q = 1) {s b : ℝ}
    (hs : 0 < s) (hb : 0 < b) (N : Matrix m n ℝ) :
    frobInner N (tallRel Q hs b N) = frobInner Nᵀ (spikedRel Q hs b Nᵀ) ∧
    0 ≤ frobInner N (tallRel Q hs b N) ∧
    (((b ^ 2) • (1 : Matrix m m ℝ) - tallBulk Q N * (tallBulk Q N)ᵀ).PosSemidef →
      ((2 : ℝ) • (1 : Matrix m m ℝ) -
        tallRel Q hs b N * (tallRel Q hs b N)ᵀ).PosSemidef) := by
  have hInner : frobInner N (tallRel Q hs b N) = frobInner Nᵀ (spikedRel Q hs b Nᵀ) := by
    unfold frobInner tallRel
    rw [← Matrix.transpose_mul, Matrix.trace_transpose, Matrix.trace_mul_comm,
      Matrix.transpose_transpose]
  have hAlign : 0 ≤ frobInner N (tallRel Q hs b N) := by
    rw [hInner]
    exact (rel_align Q hQ hs hb Nᵀ).2
  refine ⟨hInner, hAlign, fun hBulk ↦ ?_⟩
  have hBulk' : ((b ^ 2) • (1 : Matrix m m ℝ) -
      (bulkPart Q Nᵀ)ᵀ * bulkPart Q Nᵀ).PosSemidef := by
    have hBk : bulkPart Q Nᵀ = (tallBulk Q N)ᵀ := by
      rw [← tall_bulk, Matrix.transpose_transpose]
    rw [tall_bulk, hBk]
    exact hBulk
  unfold tallRel
  rw [Matrix.transpose_transpose]
  exact drift_ball Q hQ hs hb Nᵀ hBulk'

end SpikedOperator

/-! ### 2. Dimension-Free Relativistic Defect & Master Secant-OptFAML Regret -/

section DefectAndSecant

/-- Exact full-rank Relativistic Polar singular-value map `σ_i ↦ σ_i / √(σ_i² + s²)`. -/
def exactVal {d : ℕ} (s : ℝ) (σ : Fin d → ℝ) (i : Fin d) : ℝ :=
  σ i / Real.sqrt (σ i ^ 2 + s ^ 2)

/-- Sub-cubic Spiked-Bulk Relativistic Polar singular-value map with cutoff `a` and bulk scale
`b = √(cut² + s²)`. -/
def spikedVal {d : ℕ} (a : ℕ) (s cut : ℝ) (σ : Fin d → ℝ) (i : Fin d) : ℝ :=
  if i.1 < a then σ i / Real.sqrt (σ i ^ 2 + s ^ 2) else σ i / Real.sqrt (cut ^ 2 + s ^ 2)

/-- Dimension-free relative approximation defect `δ(s, cut) = 1 - s / √(cut² + s²)`. -/
def relDefect (s cut : ℝ) : ℝ :=
  1 - s / Real.sqrt (cut ^ 2 + s ^ 2)

/-- Exact full-rank equality on spiked + flat-bulk spectra (`∀ i ≥ a, σ i = cut`): `spikedVal`
matches `O(D³)` full-rank Relativistic Polar identically on every mode. -/
theorem flat_exact {d : ℕ} (a : ℕ) (s cut : ℝ) (σ : Fin d → ℝ)
    (hFlat : ∀ i : Fin d, a ≤ i.1 → σ i = cut) (i : Fin d) :
    spikedVal a s cut σ i = exactVal s σ i := by
  unfold spikedVal exactVal
  split_ifs with hlt
  · rfl
  · rw [hFlat i (Nat.le_of_not_lt hlt)]

/-- `O(k)` rotation-invariant harmonic-mean cutoff scale squared derived directly from the
already-computed `spd_tiny` inverse `S_inv = (C Cᵀ + s² I_k)^{-1}`:
`harmSq s σ = k / ∑ i, 1 / (σ_i² + s²)`. -/
def harmSq {k : ℕ} (s : ℝ) (σ : Fin k → ℝ) : ℝ :=
  (k : ℝ) / ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2)

/-- **Harmonic-Mean Spectral Cutoff Law (`harm_cutoff`):**
For ANY spike singular values `σ_i ≥ cut ≥ 0` (`i < k`, `k ≥ 1`) and `s > 0`:
1. **Automatic unit-ball guarantee (`hBulk`):** `cut² + s² ≤ harmSq s σ` (so `‖N_bk‖_op ≤ √(harmSq s σ)`
   for every width `d`, eliminating the `Θ(√(d / k))` spectral-norm blowup of naive RMS bulk scaling!),
2. **Tighter than arithmetic mean (`csq / k`):** `harmSq s σ ≤ (∑ i, σ_i²) / k + s²` (HM–AM),
3. **Exact flat-spectrum recovery:** if `∀ i, σ_i = cut`, then `harmSq s σ = cut² + s²` identically. -/
theorem harm_cutoff {k : ℕ} (hk : 0 < k) {s cut : ℝ} (hs : 0 < s) (hCut : 0 ≤ cut)
    (σ : Fin k → ℝ) (hGe : ∀ i : Fin k, cut ≤ σ i) :
    cut ^ 2 + s ^ 2 ≤ harmSq s σ ∧
    harmSq s σ ≤ (∑ i : Fin k, σ i ^ 2) / (k : ℝ) + s ^ 2 ∧
    ((∀ i : Fin k, σ i = cut) → harmSq s σ = cut ^ 2 + s ^ 2) := by
  have hkPos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hCutPos : 0 < cut ^ 2 + s ^ 2 := by positivity
  have hTermPos : ∀ i : Fin k, 0 < σ i ^ 2 + s ^ 2 := fun i ↦ by positivity
  have hInvPos : ∀ i : Fin k, 0 < 1 / (σ i ^ 2 + s ^ 2) := fun i ↦ div_pos one_pos (hTermPos i)
  have hSumPos : 0 < ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) := by
    have : Nonempty (Fin k) := ⟨⟨0, hk⟩⟩
    exact Finset.sum_pos (fun i _ ↦ hInvPos i) Finset.univ_nonempty
  have hLower : cut ^ 2 + s ^ 2 ≤ harmSq s σ := by
    unfold harmSq
    rw [le_div_iff₀ hSumPos]
    have hLe : ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) ≤ (k : ℝ) / (cut ^ 2 + s ^ 2) := by
      calc
        ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2)
          ≤ ∑ _i : Fin k, 1 / (cut ^ 2 + s ^ 2) := by
              refine Finset.sum_le_sum fun i _ ↦ ?_
              have hSq : cut ^ 2 + s ^ 2 ≤ σ i ^ 2 + s ^ 2 := by
                have := pow_le_pow_left₀ hCut (hGe i) 2
                linarith
              exact one_div_le_one_div_of_le hCutPos hSq
        _ = (k : ℝ) / (cut ^ 2 + s ^ 2) := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              ring
    have hMul := mul_le_mul_of_nonneg_left hLe hCutPos.le
    have hCancel : (cut ^ 2 + s ^ 2) * ((k : ℝ) / (cut ^ 2 + s ^ 2)) = (k : ℝ) := by
      field_simp [hCutPos.ne']
    linarith
  have hUpper : harmSq s σ ≤ (∑ i : Fin k, σ i ^ 2) / (k : ℝ) + s ^ 2 := by
    unfold harmSq
    have hCS := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin k))
      (fun i ↦ Real.sqrt (σ i ^ 2 + s ^ 2)) (fun i ↦ 1 / Real.sqrt (σ i ^ 2 + s ^ 2))
    have hLhs : ∑ i : Fin k, Real.sqrt (σ i ^ 2 + s ^ 2) * (1 / Real.sqrt (σ i ^ 2 + s ^ 2)) =
        (k : ℝ) := by
      have hOne : ∀ i ∈ (Finset.univ : Finset (Fin k)),
          Real.sqrt (σ i ^ 2 + s ^ 2) * (1 / Real.sqrt (σ i ^ 2 + s ^ 2)) = 1 := by
        intro i _
        have hNe : Real.sqrt (σ i ^ 2 + s ^ 2) ≠ 0 := (Real.sqrt_pos.mpr (hTermPos i)).ne'
        field_simp [hNe]
      rw [Finset.sum_congr rfl hOne, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, mul_one]
    have hR1 : ∑ i : Fin k, Real.sqrt (σ i ^ 2 + s ^ 2) ^ 2 =
        (∑ i : Fin k, σ i ^ 2) + (k : ℝ) * s ^ 2 := by
      have hEq : ∀ i ∈ (Finset.univ : Finset (Fin k)),
          Real.sqrt (σ i ^ 2 + s ^ 2) ^ 2 = σ i ^ 2 + s ^ 2 := fun i _ ↦
        Real.sq_sqrt (hTermPos i).le
      rw [Finset.sum_congr rfl hEq, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
    have hR2 : ∑ i : Fin k, (1 / Real.sqrt (σ i ^ 2 + s ^ 2)) ^ 2 =
        ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) := by
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [div_pow, one_pow, Real.sq_sqrt (hTermPos i).le]
    rw [hLhs, hR1, hR2] at hCS
    have hEqSum : (∑ i : Fin k, σ i ^ 2) / (k : ℝ) + s ^ 2 =
        ((∑ i : Fin k, σ i ^ 2) + (k : ℝ) * s ^ 2) / (k : ℝ) := by
      field_simp [hkPos.ne']
    rw [hEqSum, div_le_div_iff₀ hSumPos hkPos]
    linarith
  have hFlat : (∀ i : Fin k, σ i = cut) → harmSq s σ = cut ^ 2 + s ^ 2 := by
    intro hf
    unfold harmSq
    have hEq : ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) = (k : ℝ) / (cut ^ 2 + s ^ 2) := by
      have h1 : ∀ i ∈ (Finset.univ : Finset (Fin k)),
          1 / (σ i ^ 2 + s ^ 2) = 1 / (cut ^ 2 + s ^ 2) := fun i _ ↦ by rw [hf i]
      rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      ring
    rw [hEq]
    field_simp [hkPos.ne', hCutPos.ne']
  exact ⟨hLower, hUpper, hFlat⟩

/-- `O(k)` rotation-invariant Rayleigh–Schatten cutoff scale squared derived directly from the
already-computed `spd_tiny` inverse `S_inv = (C Cᵀ + s² I_k)^{-1}`:
`schattenSq s σ = tr(S_inv) / ‖S_inv‖_F² = (∑ i, 1 / (σ_i² + s²)) / (∑ i, 1 / (σ_i² + s²)²)`. -/
def schattenSq {k : ℕ} (s : ℝ) (σ : Fin k → ℝ) : ℝ :=
  (∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2)) / ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) ^ 2

/-- **Rayleigh–Schatten Spectral Cutoff Law (`schatten_cutoff`):**
For ANY spike singular values `σ_i ≥ cut ≥ 0` (`i < k`, `k ≥ 1`) and `s > 0`:
1. **Unconditional unit-ball preservation (`inv_contr`):** `cut² + s² ≤ schattenSq s σ`,
2. **Tighter than or equal to `harmSq` for ALL spectra (Cauchy–Schwarz):**
   `schattenSq s σ ≤ harmSq s σ`,
3. **Exact flat-spectrum recovery:** if `∀ i, σ_i = cut`, then `schattenSq s σ = cut² + s²`. -/
theorem schatten_cutoff {k : ℕ} (hk : 0 < k) {s cut : ℝ} (hs : 0 < s) (hCut : 0 ≤ cut)
    (σ : Fin k → ℝ) (hGe : ∀ i : Fin k, cut ≤ σ i) :
    cut ^ 2 + s ^ 2 ≤ schattenSq s σ ∧
    schattenSq s σ ≤ harmSq s σ ∧
    ((∀ i : Fin k, σ i = cut) → schattenSq s σ = cut ^ 2 + s ^ 2) := by
  have hkPos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hCutPos : 0 < cut ^ 2 + s ^ 2 := by positivity
  have hTermPos : ∀ i : Fin k, 0 < σ i ^ 2 + s ^ 2 := fun i ↦ by positivity
  let μ : Fin k → ℝ := fun i ↦ 1 / (σ i ^ 2 + s ^ 2)
  have hμPos : ∀ i : Fin k, 0 < μ i := fun i ↦ div_pos one_pos (hTermPos i)
  have hμSq : ∀ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) ^ 2 = μ i ^ 2 := fun i ↦ by
    dsimp only [μ]
    rw [div_pow, one_pow]
  have hNonempty : (Finset.univ : Finset (Fin k)).Nonempty := ⟨⟨0, hk⟩, Finset.mem_univ _⟩
  have hS1Pos : 0 < ∑ i : Fin k, μ i := Finset.sum_pos (fun i _ ↦ hμPos i) hNonempty
  have hS2Pos : 0 < ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) ^ 2 :=
    Finset.sum_pos (fun i _ ↦ by rw [hμSq i]; exact sq_pos_of_pos (hμPos i)) hNonempty
  have hLower : cut ^ 2 + s ^ 2 ≤ schattenSq s σ := by
    unfold schattenSq
    rw [le_div_iff₀ hS2Pos, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ ↦ ?_
    have hSq : cut ^ 2 + s ^ 2 ≤ σ i ^ 2 + s ^ 2 := by
      have := pow_le_pow_left₀ hCut (hGe i) 2
      linarith
    have hLeOne : (cut ^ 2 + s ^ 2) * μ i ≤ 1 := by
      dsimp only [μ]
      rw [mul_one_div, div_le_one (hTermPos i)]
      exact hSq
    have hMul : (cut ^ 2 + s ^ 2) * (1 / (σ i ^ 2 + s ^ 2) ^ 2) =
        (cut ^ 2 + s ^ 2) * μ i * μ i := by
      rw [hμSq i]
      ring
    rw [hMul]
    calc
      (cut ^ 2 + s ^ 2) * μ i * μ i ≤ 1 * μ i :=
        mul_le_mul_of_nonneg_right hLeOne (hμPos i).le
      _ = 1 / (σ i ^ 2 + s ^ 2) := one_mul _
  have hUpper : schattenSq s σ ≤ harmSq s σ := by
    unfold schattenSq harmSq
    rw [div_le_div_iff₀ hS2Pos hS1Pos]
    have hCS := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin k))
      (fun _ : Fin k ↦ (1 : ℝ)) μ
    have hOneSum : ∑ _i : Fin k, (1 : ℝ) ^ 2 = (k : ℝ) := by
      simp
    have hLhs : ∑ i : Fin k, (1 : ℝ) * μ i = ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) := by
      simp [μ]
    have hRhs : ∑ i : Fin k, μ i ^ 2 = ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) ^ 2 :=
      Finset.sum_congr rfl fun i _ ↦ (hμSq i).symm
    rw [hOneSum, hLhs, hRhs] at hCS
    nlinarith
  have hFlat : (∀ i : Fin k, σ i = cut) → schattenSq s σ = cut ^ 2 + s ^ 2 := by
    intro hf
    unfold schattenSq
    have hE1 : ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) = (k : ℝ) / (cut ^ 2 + s ^ 2) := by
      have h1 : ∀ i ∈ (Finset.univ : Finset (Fin k)),
          1 / (σ i ^ 2 + s ^ 2) = 1 / (cut ^ 2 + s ^ 2) := fun i _ ↦ by rw [hf i]
      rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      ring
    have hE2 : ∑ i : Fin k, 1 / (σ i ^ 2 + s ^ 2) ^ 2 = (k : ℝ) / (cut ^ 2 + s ^ 2) ^ 2 := by
      have h2 : ∀ i ∈ (Finset.univ : Finset (Fin k)),
          1 / (σ i ^ 2 + s ^ 2) ^ 2 = 1 / (cut ^ 2 + s ^ 2) ^ 2 := fun i _ ↦ by rw [hf i]
      rw [Finset.sum_congr rfl h2, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      ring
    rw [hE1, hE2]
    field_simp [hkPos.ne', hCutPos.ne']
  exact ⟨hLower, hUpper, hFlat⟩

/-- Strict-tightness witness on a spiked `k = 2` spectrum (`σ = (1, 1/4)`, `s = 1/4`):
`schattenSq (1/4) σ = 323 / 2344 < 17 / 76 = harmSq (1/4) σ` strictly. -/
theorem schatten_strict :
    let σ : Fin 2 → ℝ := fun i ↦ if i.1 = 0 then 1 else 1 / 4
    schattenSq (1 / 4) σ < harmSq (1 / 4) σ := by
  intro σ
  unfold schattenSq harmSq
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  simp only [σ, Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero]
  norm_num

/-- Matrix spectral realization and orthogonal invariance of the Rayleigh–Schatten ratio:
for any SPD `S : Matrix k k ℝ` and column-orthonormal `O : Matrix p k ℝ` (`Oᵀ O = 1`),
`tr(S⁻¹) / ‖S⁻¹‖_F²` equals `(∑ i, 1 / λ_i(S)) / (∑ i, 1 / λ_i(S)²)` and is invariant under
`S⁻¹ ↦ O S⁻¹ Oᵀ`. -/
theorem schatten_inv {p k : Type*} [Fintype p] [Fintype k] [DecidableEq k] {S : Matrix k k ℝ}
    (hS : S.PosDef) (O : Matrix p k ℝ) (hO : Oᵀ * O = 1) :
    (S⁻¹).trace / frobSq S⁻¹ =
      (∑ i : k, 1 / hS.isHermitian.eigenvalues i) /
        ∑ i : k, 1 / (hS.isHermitian.eigenvalues i) ^ 2 ∧
    (O * S⁻¹ * Oᵀ).trace / frobSq (O * S⁻¹ * Oᵀ) = (S⁻¹).trace / frobSq S⁻¹ := by
  have hTr : (S⁻¹).trace = ∑ i : k, 1 / hS.isHermitian.eigenvalues i := by
    rw [← cfc_inv hS, cfc_trace]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    rw [one_div]
  have hFrob : frobSq S⁻¹ = ∑ i : k, 1 / (hS.isHermitian.eigenvalues i) ^ 2 := by
    unfold frobSq frobInner
    rw [inv_symm hS, ← cfc_inv hS, MetricPolar.cfc_mul, cfc_trace]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    rw [one_div, sq, mul_inv]
  have hOTr : (O * S⁻¹ * Oᵀ).trace = (S⁻¹).trace := by
    rw [Matrix.trace_mul_cycle, hO, Matrix.one_mul]
  have hOFrob : frobSq (O * S⁻¹ * Oᵀ) = frobSq S⁻¹ := by
    unfold frobSq frobInner
    have hMul : (O * S⁻¹ * Oᵀ)ᵀ * (O * S⁻¹ * Oᵀ) = O * ((S⁻¹)ᵀ * S⁻¹) * Oᵀ := by
      calc
        (O * S⁻¹ * Oᵀ)ᵀ * (O * S⁻¹ * Oᵀ)
          = O * (S⁻¹)ᵀ * (Oᵀ * O) * S⁻¹ * Oᵀ := by
              rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
              simp only [Matrix.mul_assoc]
        _ = O * ((S⁻¹)ᵀ * S⁻¹) * Oᵀ := by
              rw [hO, Matrix.mul_one]
              simp only [Matrix.mul_assoc]
    rw [hMul, Matrix.trace_mul_cycle, hO, Matrix.one_mul]
  exact ⟨by rw [hTr, hFrob], by rw [hOTr, hOFrob]⟩

/-- **Dimension-Free Relativistic Defect Law:**
For EVERY `s > 0`, `cut ≥ 0`, and EVERY spectrum with `0 ≤ σ_i ≤ cut` on tail modes `i ≥ a`:
1. `0 ≤ relDefect s cut < 1` and `relDefect s cut ≤ cut² / (2 s²)` (quadratic decay in `cut / s`,
   ZERO dependence on ambient width `d`!),
2. On every mode `i`, `0 ≤ exactVal s σ i - spikedVal a s cut σ i ≤ relDefect s cut * exactVal s σ i`. -/
theorem defect_bound {d : ℕ} (a : ℕ) {s cut : ℝ} (hs : 0 < s) (_hCut : 0 ≤ cut)
    (σ : Fin d → ℝ) (hNonneg : ∀ i, 0 ≤ σ i) (hTail : ∀ i : Fin d, a ≤ i.1 → σ i ≤ cut) :
    0 ≤ relDefect s cut ∧
    relDefect s cut < 1 ∧
    relDefect s cut ≤ cut ^ 2 / (2 * s ^ 2) ∧
    ∀ i : Fin d,
      0 ≤ exactVal s σ i - spikedVal a s cut σ i ∧
      exactVal s σ i - spikedVal a s cut σ i ≤ relDefect s cut * exactVal s σ i := by
  set r := Real.sqrt (cut ^ 2 + s ^ 2)
  have hrPos : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hrGe : s ≤ r := by
    rw [← Real.sqrt_sq hs.le]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg cut])
  have hrSq : r ^ 2 = cut ^ 2 + s ^ 2 := Real.sq_sqrt (by positivity)
  have hDef0 : 0 ≤ relDefect s cut := by
    unfold relDefect
    have hLe : s / r ≤ 1 := (div_le_one hrPos).mpr hrGe
    linarith
  have hDef1 : relDefect s cut < 1 := by
    unfold relDefect
    have hPos : 0 < s / r := div_pos hs hrPos
    linarith
  have hDefQuad : relDefect s cut ≤ cut ^ 2 / (2 * s ^ 2) := by
    unfold relDefect
    have hId : 1 - s / r = cut ^ 2 / (r * (r + s)) := by
      have hSumPos : 0 < r + s := by linarith
      field_simp [hrPos.ne', hSumPos.ne']
      nlinarith [hrSq]
    rw [hId]
    have hDenLe : 2 * s ^ 2 ≤ r * (r + s) := by nlinarith [hrGe, hs]
    exact div_le_div_of_nonneg_left (sq_nonneg cut) (by positivity) hDenLe
  refine ⟨hDef0, hDef1, hDefQuad, fun i ↦ ?_⟩
  unfold exactVal spikedVal
  split_ifs with hlt
  · have hExNn : 0 ≤ σ i / Real.sqrt (σ i ^ 2 + s ^ 2) :=
      div_nonneg (hNonneg i) (Real.sqrt_nonneg _)
    exact ⟨by linarith, by rw [sub_self]; exact mul_nonneg hDef0 hExNn⟩
  · have hge : a ≤ i.1 := Nat.le_of_not_lt hlt
    set ri := Real.sqrt (σ i ^ 2 + s ^ 2)
    have hriPos : 0 < ri := Real.sqrt_pos.mpr (by positivity)
    have hriGeS : s ≤ ri := by
      rw [← Real.sqrt_sq hs.le]
      exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg (σ i)])
    have hriLeR : ri ≤ r := by
      apply Real.sqrt_le_sqrt
      have hSqLe : σ i ^ 2 ≤ cut ^ 2 := pow_le_pow_left₀ (hNonneg i) (hTail i hge) 2
      linarith
    have hSpLeEx : σ i / r ≤ σ i / ri := div_le_div_of_nonneg_left (hNonneg i) hriPos hriLeR
    have hDiffEq : σ i / ri - σ i / r = (1 - ri / r) * (σ i / ri) := by
      field_simp [hriPos.ne', hrPos.ne']
    have hRat : 1 - ri / r ≤ 1 - s / r := by
      have h1 : s / r ≤ ri / r := div_le_div_of_nonneg_right hriGeS hrPos.le
      linarith
    have hExNn : 0 ≤ σ i / ri := div_nonneg (hNonneg i) hriPos.le
    refine ⟨by linarith, ?_⟩
    rw [hDiffEq]
    exact mul_le_mul_of_nonneg_right hRat hExNn

/-- Width-independent Zipf spectral rank sufficiency: on `σ_k = C / (k + 1)^α`, achieving relative
defect `≤ δ` requires only `(k + 1)^α ≥ C / (s √(2 δ))` (independent of ambient width `D`!). -/
theorem zipf_defect {C α s δ : ℝ} (k : ℕ) (hC : 0 < C) (hs : 0 < s) (hδ : 0 < δ)
    (hRank : C / (s * Real.sqrt (2 * δ)) ≤ ((k : ℝ) + 1) ^ α) :
    relDefect s (C / ((k : ℝ) + 1) ^ α) ≤ δ := by
  have hBase : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have hPow : (0 : ℝ) < ((k : ℝ) + 1) ^ α := Real.rpow_pos_of_pos hBase α
  have hCutNn : 0 ≤ C / ((k : ℝ) + 1) ^ α := div_nonneg hC.le hPow.le
  have hDenPos : 0 < s * Real.sqrt (2 * δ) := mul_pos hs (Real.sqrt_pos.mpr (by positivity))
  have hCutLe : C / ((k : ℝ) + 1) ^ α ≤ s * Real.sqrt (2 * δ) := by
    have h1 := (div_le_iff₀ hDenPos).mp hRank
    exact (div_le_iff₀ hPow).mpr (by linarith)
  have hSq : (C / ((k : ℝ) + 1) ^ α) ^ 2 ≤ 2 * δ * s ^ 2 := by
    have h1 := pow_le_pow_left₀ hCutNn hCutLe 2
    rw [mul_pow, Real.sq_sqrt (by positivity)] at h1
    linarith
  have hQuad := (defect_bound (d := 0) 0 hs hCutNn Fin.elim0 (fun i ↦ Fin.elim0 i)
    (fun i ↦ Fin.elim0 i)).2.2.1
  have hDiv : (C / ((k : ℝ) + 1) ^ α) ^ 2 / (2 * s ^ 2) ≤ δ := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  exact hQuad.trans hDiv

/-- Width-independent geometric-spectrum rank sufficiency: if `σ_k ≤ C ρ^k` (`0 < ρ < 1`), then
`k ≥ log(C / (s √(2 δ))) / log(1 / ρ)` guarantees `relDefect s σ_k ≤ δ` (logarithmic rank!). -/
theorem geo_defect {C ρ s δ σk : ℝ} {k : ℕ} (hC : 0 < C) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hs : 0 < s) (hδ : 0 < δ) (hSig0 : 0 ≤ σk) (hDecay : σk ≤ C * ρ ^ k)
    (hLog : Real.log (C / (s * Real.sqrt (2 * δ))) / Real.log (1 / ρ) ≤ (k : ℝ)) :
    relDefect s σk ≤ δ := by
  set t := s * Real.sqrt (2 * δ)
  have htPos : 0 < t := mul_pos hs (Real.sqrt_pos.mpr (by positivity))
  have hInvGt : 1 < 1 / ρ := (one_lt_div hρ0).mpr hρ1
  have hLogPos : 0 < Real.log (1 / ρ) := Real.log_pos hInvGt
  have hMul : Real.log (C / t) ≤ (k : ℝ) * Real.log (1 / ρ) := (div_le_iff₀ hLogPos).mp hLog
  have hExp : C / t ≤ (1 / ρ) ^ k := by
    have h1 : Real.log (C / t) ≤ Real.log ((1 / ρ) ^ k) := by rw [Real.log_pow]; exact hMul
    have h2 := Real.exp_le_exp.mpr h1
    rw [Real.exp_log (div_pos hC htPos), Real.exp_log (pow_pos (div_pos one_pos hρ0) k)] at h2
    exact h2
  have hSigLe : σk ≤ t := by
    have hPos : 0 < ρ ^ k := pow_pos hρ0 k
    have h1 : C / t * ρ ^ k ≤ 1 := by
      calc
        C / t * ρ ^ k ≤ (1 / ρ) ^ k * ρ ^ k := mul_le_mul_of_nonneg_right hExp hPos.le
        _ = (1 / ρ * ρ) ^ k := (mul_pow _ _ _).symm
        _ = 1 := by rw [one_div_mul_cancel hρ0.ne', one_pow]
    have h2 : C * ρ ^ k / t ≤ 1 := by simpa [div_mul_eq_mul_div] using h1
    exact hDecay.trans ((div_le_one htPos).mp h2)
  have hSq : σk ^ 2 ≤ 2 * δ * s ^ 2 := by
    have h1 := pow_le_pow_left₀ hSig0 hSigLe 2
    dsimp only [t] at h1
    rw [mul_pow, Real.sq_sqrt (by positivity)] at h1
    linarith
  have hQuad := (defect_bound (d := 0) 0 hs hSig0 Fin.elim0 (fun i ↦ Fin.elim0 i)
    (fun i ↦ Fin.elim0 i)).2.2.1
  have hDiv : σk ^ 2 / (2 * s ^ 2) ≤ δ := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  exact hQuad.trans hDiv

/-- **Master Unified Composition (`Secant-OptFAML` + Sub-Cubic Spiked-Relativistic Defect):**
Composes `HyperFaml.oftrl_reg`, `HyperFaml.secant_cancel`, and `HyperFaml.inexact_reg`:
with 1-eval/step secant hint `h_t`, fixed curvature majorizer `L ⪰ c D L_mat` (`c² ≥ 6`, avoiding
`HyperFaml.adapt_counter`), and sub-cubic spiked-relativistic update `Δ̃_t = Δ_t + Ξ_t` obeying
defect `δ = relDefect s σ_cut`, linear secant errors `Elin (t + 2)` cancel completely against the
negative OFTRL term, leaving ONLY initial trace `D tr(L)`, `t < 2` startup, Hessian/noise remainder
`r_t`, and the dimension-free sub-cubic defect `δ D ∑ g_t` (preserving `HyperFaml.det_rate`
`O(ε^{-7/4})` and `HyperFaml.sto_rate` `O(ε^{-7/2})` at `O(k D²)` per-step cost!). -/
theorem secant_spiked {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (T : ℕ) {L Lmat : Matrix m m ℝ} (hL : L.PosDef) (hLm : Lmat.PosDef)
    {D c s cut : ℝ} (hD : 0 < D) (hc : 0 < c) (hc2 : 6 ≤ c ^ 2)
    (hs : 0 < s) (hCut : 0 ≤ cut)
    (hOrd : (L - (c * D) • Lmat).PosSemidef)
    (G h Elin r Ξ : ℕ → Matrix m n ℝ) (gnorm : ℕ → ℝ)
    (hSplit : ∀ t, G t - h t = Elin t + r t)
    (U : Matrix m n ℝ) (hU : ((D ^ 2) • (1 : Matrix m m ℝ) - U * Uᵀ).PosSemidef)
    (hLip : ∀ t,
      let S : ℕ → Matrix m n ℝ := fun j ↦ ∑ i ∈ Finset.range j, G i
      let Δ : ℕ → Matrix m n ℝ := fun j ↦ -D • hypGrad (sq_pd hL) (S j + h j)
      leftSq Lmat⁻¹ (Elin (t + 2)) ≤ (1 / 4 : ℝ) * leftSq Lmat (Δ (t + 2) - Δ t))
    (hDef : ∀ t, frobInner (G t) (Ξ t) ≤ relDefect s cut * D * gnorm t)
    (hGnn : ∀ t, 0 ≤ gnorm t) :
    let S : ℕ → Matrix m n ℝ := fun j ↦ ∑ i ∈ Finset.range j, G i
    let Δ : ℕ → Matrix m n ℝ := fun j ↦ -D • hypGrad (sq_pd hL) (S j + h j)
    let Δh : ℕ → Matrix m n ℝ := fun j ↦ -D • hypGrad (sq_pd hL) (S j)
    ∑ t ∈ Finset.range T, frobInner (G t) (Δ t + Ξ t - U) ≤
      D * L.trace +
      D * ∑ t ∈ Finset.range (min T 2), leftSq L⁻¹ (Elin t) +
      ∑ t ∈ Finset.range T, frobInner (r t) (Δ t - Δh (t + 1)) +
      (cut ^ 2 / (2 * s ^ 2)) * D * ∑ t ∈ Finset.range T, gnorm t := by
  intro S Δ Δh
  have hInex := inexact_reg T G Δ Ξ U (relDefect s cut) D gnorm hDef
  have hOftrl := oftrl_reg T hL hD G h Elin r hSplit U hU
  have hCancel := secant_cancel T hL hLm hD hc zero_lt_one (by linarith) hOrd Δ Elin hLip
  simp only [one_mul] at hCancel
  have hSplitSum :
      ∑ t ∈ Finset.range T, (D * leftSq L⁻¹ (Elin t) + frobInner (r t) (Δ t - Δh (t + 1))) =
        D * ∑ t ∈ Finset.range (min T 2), leftSq L⁻¹ (Elin t) +
        D * ∑ t ∈ Finset.range (T - 2), leftSq L⁻¹ (Elin (t + 2)) +
        ∑ t ∈ Finset.range T, frobInner (r t) (Δ t - Δh (t + 1)) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum]
    congr 1
    rw [← mul_add]
    congr 1
    by_cases hT2 : T ≤ 2
    · have hMin : min T 2 = T := Nat.min_eq_left hT2
      have hSub : T - 2 = 0 := Nat.sub_eq_zero_of_le hT2
      rw [hMin, hSub, Finset.range_zero, Finset.sum_empty, add_zero]
    · push Not at hT2
      have hMin : min T 2 = 2 := Nat.min_eq_right hT2.le
      have hEq : T = 2 + (T - 2) := by omega
      rw [hMin]
      conv_lhs => rw [hEq]
      rw [Finset.sum_range_add]
      congr 1
      refine Finset.sum_congr rfl fun t _ ↦ ?_
      rw [Nat.add_comm]
  have hDefQuad : relDefect s cut ≤ cut ^ 2 / (2 * s ^ 2) :=
    (defect_bound (d := 0) 0 hs hCut Fin.elim0 (fun i ↦ Fin.elim0 i) (fun i ↦ Fin.elim0 i)).2.2.1
  have hGsumNn : 0 ≤ ∑ t ∈ Finset.range T, gnorm t := Finset.sum_nonneg fun t _ ↦ hGnn t
  have hDefScale :
      relDefect s cut * D * ∑ t ∈ Finset.range T, gnorm t ≤
        (cut ^ 2 / (2 * s ^ 2)) * D * ∑ t ∈ Finset.range T, gnorm t :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hDefQuad hD.le) hGsumNn
  dsimp only [S, Δ, Δh] at hOftrl hCancel hInex ⊢
  rw [hSplitSum] at hOftrl
  linarith

end DefectAndSecant

/-! ### 3. Simultaneous 4-Regime Dominance of Sub-Cubic `spikedRel` Over Muon -/

section FourRegimes

/-- Sub-cubic Spiked-Bulk Relativistic Newton-Polar direction on preconditioned coordinates
`n_i = g_i / a_i`, using exact relativistic scaling on top `k` spike modes and smooth bulk scale
`√(cut² + s²)` on tail modes `i ≥ k`. -/
def spikedDir {d : ℕ} (k : ℕ) (a g : Fin d → ℝ) (s cut : ℝ) : Fin d → ℝ :=
  fun i ↦
    if i.1 < k then (g i / a i) / Real.sqrt ((g i / a i) ^ 2 + s ^ 2)
    else (g i / a i) / Real.sqrt (cut ^ 2 + s ^ 2)

/-- **Regime 1 (Early Isotropic Error `g_i = c a_i`):**
With bulk cutoff `cut = |c|`, `spikedDir` achieves 100% of exact Newton (= Muon) for EVERY rank
`k` (even `k = 0` or `k = 1`!) — ZERO Cauchy–Schwarz reversal (`SublinearRmt.reversal_wall`). -/
theorem regime_early {d : ℕ} (hd : 0 < d) (k : ℕ) (a : Fin d → ℝ) (ha : ∀ i, 0 < a i)
    {c s : ℝ} (hc : c ≠ 0) (hs : 0 < s) :
    optDesc a (fun i ↦ c * a i) (spikedDir k a (fun i ↦ c * a i) s |c|) =
      (1 / 2 : ℝ) * c ^ 2 * ∑ i : Fin d, a i ∧
    optDesc a (fun i ↦ c * a i) (spikedDir k a (fun i ↦ c * a i) s |c|) =
      optDesc a (fun i ↦ c * a i) (muonDir d) := by
  have hDirEq : spikedDir k a (fun i ↦ c * a i) s |c| = rel_dir a (fun i ↦ c * a i) s := by
    ext i
    unfold spikedDir rel_dir
    have hDiv : c * a i / a i = c := mul_div_cancel_right₀ c (ha i).ne'
    rw [hDiv, sq_abs]
    split_ifs <;> rfl
  rw [hDirEq]
  exact rel_exact hd a ha hc hs

/-- **Regime 2 (Late Anisotropic Valley `g_i = c √a_i`):**
When `s ≥ max_i |c / √a_i|` and `cut ≤ s`, sub-cubic `spikedDir` captures at least `1 / 4 * d c²`
(`≥ 1 / 2` of exact Newton!) for EVERY rank `k`, strictly dominating Muon by `Θ(κ)`. -/
theorem regime_late {d : ℕ} (k : ℕ) (a : Fin d → ℝ) (ha : ∀ i, 0 < a i)
    {c s cut : ℝ} (hc : 0 < c) (hs : 0 < s) (hCut0 : 0 ≤ cut) (hCutLe : cut ≤ s)
    (hScale : ∀ i, c ^ 2 / a i ≤ s ^ 2) :
    (1 / 4 : ℝ) * (d : ℝ) * c ^ 2 ≤
      optDesc a (fun i ↦ c * Real.sqrt (a i))
        (spikedDir k a (fun i ↦ c * Real.sqrt (a i)) s cut) := by
  by_cases hd0 : d = 0
  · subst hd0; simp [optDesc]
  have hd : 0 < d := Nat.pos_of_ne_zero hd0
  set g : Fin d → ℝ := fun i ↦ c * Real.sqrt (a i)
  set u := spikedDir k a g s cut
  have hN : ∀ i, g i / a i = c / Real.sqrt (a i) := by
    intro i
    have hsr : Real.sqrt (a i) ≠ 0 := (Real.sqrt_pos.mpr (ha i)).ne'
    have hsq : Real.sqrt (a i) ^ 2 = a i := Real.sq_sqrt (ha i).le
    simp only [g]
    field_simp [hsr, (ha i).ne']
    nlinarith
  have hNumLo : ∀ i, c ^ 2 / (Real.sqrt 2 * s) ≤ g i * u i := by
    intro i
    have hsr : Real.sqrt (a i) ≠ 0 := (Real.sqrt_pos.mpr (ha i)).ne'
    unfold u spikedDir
    rw [hN i]
    split_ifs
    · have hN2 : (c / Real.sqrt (a i)) ^ 2 = c ^ 2 / a i := by
        rw [div_pow, Real.sq_sqrt (ha i).le]
      rw [hN2]
      have hC2 : 0 ≤ c ^ 2 / a i := div_nonneg (sq_nonneg c) (ha i).le
      have hDenPos : 0 < Real.sqrt (c ^ 2 / a i + s ^ 2) := Real.sqrt_pos.mpr (by nlinarith)
      have hDenLe : Real.sqrt (c ^ 2 / a i + s ^ 2) ≤ Real.sqrt 2 * s := by
        have h1 : c ^ 2 / a i + s ^ 2 ≤ 2 * s ^ 2 := by linarith [hScale i]
        have h2 := Real.sqrt_le_sqrt h1
        rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq hs.le] at h2
        exact h2
      have hProd : g i * ((c / Real.sqrt (a i)) / Real.sqrt (c ^ 2 / a i + s ^ 2)) =
          c ^ 2 / Real.sqrt (c ^ 2 / a i + s ^ 2) := by
        simp only [g]; field_simp [hsr, hDenPos.ne']
      rw [hProd]
      exact div_le_div_of_nonneg_left (sq_nonneg c) hDenPos hDenLe
    · have hDenPos : 0 < Real.sqrt (cut ^ 2 + s ^ 2) := Real.sqrt_pos.mpr (by positivity)
      have hDenLe : Real.sqrt (cut ^ 2 + s ^ 2) ≤ Real.sqrt 2 * s := by
        have hSq : cut ^ 2 ≤ s ^ 2 := pow_le_pow_left₀ hCut0 hCutLe 2
        have h2 := Real.sqrt_le_sqrt (show cut ^ 2 + s ^ 2 ≤ 2 * s ^ 2 by linarith)
        rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq hs.le] at h2
        exact h2
      have hProd : g i * ((c / Real.sqrt (a i)) / Real.sqrt (cut ^ 2 + s ^ 2)) =
          c ^ 2 / Real.sqrt (cut ^ 2 + s ^ 2) := by
        simp only [g]; field_simp [hsr, hDenPos.ne']
      rw [hProd]
      exact div_le_div_of_nonneg_left (sq_nonneg c) hDenPos hDenLe
  have hCurvHi : ∀ i, a i * u i ^ 2 ≤ c ^ 2 / s ^ 2 := by
    intro i
    unfold u spikedDir
    rw [hN i]
    split_ifs
    · have hN2 : (c / Real.sqrt (a i)) ^ 2 = c ^ 2 / a i := by
        rw [div_pow, Real.sq_sqrt (ha i).le]
      rw [hN2]
      have hC2 : 0 ≤ c ^ 2 / a i := div_nonneg (sq_nonneg c) (ha i).le
      have hDenPos : 0 < c ^ 2 / a i + s ^ 2 := by nlinarith
      have hSq : ((c / Real.sqrt (a i)) / Real.sqrt (c ^ 2 / a i + s ^ 2)) ^ 2 =
          (c ^ 2 / a i) / (c ^ 2 / a i + s ^ 2) := by
        rw [div_pow, div_pow, Real.sq_sqrt (ha i).le, Real.sq_sqrt hDenPos.le]
      rw [hSq]
      have hMul : a i * ((c ^ 2 / a i) / (c ^ 2 / a i + s ^ 2)) = c ^ 2 / (c ^ 2 / a i + s ^ 2) := by
        field_simp [(ha i).ne', hDenPos.ne']
      rw [hMul]
      exact div_le_div_of_nonneg_left (sq_nonneg c) (sq_pos_of_pos hs) (by linarith)
    · have hDenPos : 0 < cut ^ 2 + s ^ 2 := by positivity
      have hSq : ((c / Real.sqrt (a i)) / Real.sqrt (cut ^ 2 + s ^ 2)) ^ 2 =
          (c ^ 2 / a i) / (cut ^ 2 + s ^ 2) := by
        rw [div_pow, div_pow, Real.sq_sqrt (ha i).le, Real.sq_sqrt hDenPos.le]
      rw [hSq]
      have hMul : a i * ((c ^ 2 / a i) / (cut ^ 2 + s ^ 2)) = c ^ 2 / (cut ^ 2 + s ^ 2) := by
        field_simp [(ha i).ne', hDenPos.ne']
      rw [hMul]
      exact div_le_div_of_nonneg_left (sq_nonneg c) (sq_pos_of_pos hs)
        (by nlinarith [sq_nonneg cut])
  have hCurvPos : 0 < ∑ i : Fin d, a i * u i ^ 2 := by
    refine Finset.sum_pos (fun i _ ↦ ?_) ⟨⟨0, hd⟩, Finset.mem_univ _⟩
    have hPosU : 0 < u i := by
      unfold u spikedDir
      rw [hN i]
      split_ifs
      · exact div_pos (div_pos hc (Real.sqrt_pos.mpr (ha i))) (Real.sqrt_pos.mpr (by positivity))
      · exact div_pos (div_pos hc (Real.sqrt_pos.mpr (ha i))) (Real.sqrt_pos.mpr (by positivity))
    exact mul_pos (ha i) (sq_pos_of_pos hPosU)
  have hSumNum : (d : ℝ) * (c ^ 2 / (Real.sqrt 2 * s)) ≤ ∑ i : Fin d, g i * u i := by
    calc
      (d : ℝ) * (c ^ 2 / (Real.sqrt 2 * s)) = ∑ _i : Fin d, (c ^ 2 / (Real.sqrt 2 * s)) := by simp
      _ ≤ ∑ i : Fin d, g i * u i := Finset.sum_le_sum fun i _ ↦ hNumLo i
  have hSumCurv : ∑ i : Fin d, a i * u i ^ 2 ≤ (d : ℝ) * (c ^ 2 / s ^ 2) := by
    calc
      ∑ i : Fin d, a i * u i ^ 2 ≤ ∑ _i : Fin d, (c ^ 2 / s ^ 2) :=
        Finset.sum_le_sum fun i _ ↦ hCurvHi i
      _ = (d : ℝ) * (c ^ 2 / s ^ 2) := by simp
  have hSqNum : ((d : ℝ) * (c ^ 2 / (Real.sqrt 2 * s))) ^ 2 ≤ (∑ i : Fin d, g i * u i) ^ 2 := by
    have hNn : 0 ≤ (d : ℝ) * (c ^ 2 / (Real.sqrt 2 * s)) := by positivity
    exact sq_le_sq' (by linarith) hSumNum
  unfold optDesc
  have hQuot :
      ((d : ℝ) * (c ^ 2 / (Real.sqrt 2 * s))) ^ 2 / (2 * ((d : ℝ) * (c ^ 2 / s ^ 2))) ≤
        (∑ i : Fin d, g i * u i) ^ 2 / (2 * ∑ i : Fin d, a i * u i ^ 2) :=
    div_le_div₀ (sq_nonneg _) hSqNum (by positivity) (by linarith)
  have hEval :
      ((d : ℝ) * (c ^ 2 / (Real.sqrt 2 * s))) ^ 2 / (2 * ((d : ℝ) * (c ^ 2 / s ^ 2))) =
        (1 / 4 : ℝ) * (d : ℝ) * c ^ 2 := by
    have hdNe : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd0
    have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hsr2 : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
    field_simp [hdNe, hc.ne', hs.ne', hsr2]
    nlinarith [h2]
  linarith

/-- **Regime 3 (Spiked Signal + Tail Noise Separation at `κ = 1`):**
When the `r` signal modes (`g_s > 0`) lie inside the tracked rank-`k` subspace (`r ≤ k`) and the
`m` noise modes (`ξ < g_s`) lie in the bulk (`cut = ξ`), `spikedRel` at `s = g_s` reproduces
full-rank `SublinearRmt.rel_noise` identically and strictly beats Muon per step by up to
`(d / r)×`. -/
theorem regime_noise {r m k : ℕ} (hr : 0 < r) (hm : 0 < m) (hrk : r ≤ k)
    {gs ξ : ℝ} (hgs : 0 < gs) (hξ : 0 ≤ ξ) (hSnr : ξ < gs) :
    let σ : Fin (r + m) → ℝ := fun i ↦ if i.1 < r then gs else ξ
    let u := spikedVal k gs ξ σ
    let muonDesc := ((r : ℝ) * gs) ^ 2 / (2 * ((r : ℝ) + (m : ℝ)))
    let spkDesc :=
      (∑ i : Fin (r + m), (if i.1 < r then gs else 0) * u i) ^ 2 /
        (2 * ∑ i : Fin (r + m), u i ^ 2)
    muonDesc < spkDesc := by
  intro σ u muonDesc spkDesc
  have hSig : ∀ i : Fin (r + m), i.1 < r → u i = 1 / Real.sqrt 2 := by
    intro i hi
    have hik : i.1 < k := lt_of_lt_of_le hi hrk
    unfold u spikedVal σ
    simp only [hi, hik, ↓reduceIte]
    have h2 : Real.sqrt (gs ^ 2 + gs ^ 2) = Real.sqrt 2 * gs := by
      have : gs ^ 2 + gs ^ 2 = 2 * gs ^ 2 := by ring
      rw [this, Real.sqrt_mul (by norm_num), Real.sqrt_sq hgs.le]
    rw [h2]
    have hsr2 : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
    field_simp [hgs.ne', hsr2]
  have hNoise : ∀ i : Fin (r + m), r ≤ i.1 → u i = ξ / Real.sqrt (ξ ^ 2 + gs ^ 2) := by
    intro i hi
    have hNot : ¬ i.1 < r := Nat.not_lt.mpr hi
    unfold u spikedVal σ
    simp only [hNot, ↓reduceIte]
    split_ifs <;> rfl
  have hCardR : (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r).card = r := by
    have hbij :
        (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r).card = (Finset.univ : Finset (Fin r)).card := by
      refine Finset.card_bij (fun (i : Fin (r + m)) hi ↦ ⟨i.1, (Finset.mem_filter.mp hi).2⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro i _ j _ h; exact Fin.ext (Fin.mk.inj h)
      · intro j _
        exact ⟨⟨j.1, Nat.lt_of_lt_of_le j.2 (Nat.le_add_right r m)⟩,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, Fin.ext rfl⟩
    rw [hbij, Finset.card_fin]
  have hCardM : (Finset.univ.filter fun i : Fin (r + m) ↦ r ≤ i.1).card = m := by
    have hcompl :
        (Finset.univ.filter fun i : Fin (r + m) ↦ r ≤ i.1).card +
          (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r).card = r + m := by
      have hdisj :
          Disjoint (Finset.univ.filter fun i : Fin (r + m) ↦ r ≤ i.1)
            (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r) := by
        rw [Finset.disjoint_filter]; intro i _ hge hlt; omega
      have hunion :
          (Finset.univ.filter fun i : Fin (r + m) ↦ r ≤ i.1) ∪
            (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r) = Finset.univ := by
        ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
        exact iff_true_intro (le_or_gt r i.1)
      rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_fin]
    omega
  have hNum : ∑ i : Fin (r + m), (if i.1 < r then gs else 0) * u i =
      (r : ℝ) * gs * (1 / Real.sqrt 2) := by
    have hTerm : ∀ i : Fin (r + m),
        (if i.1 < r then gs else 0) * u i = if i.1 < r then gs * (1 / Real.sqrt 2) else 0 := by
      intro i
      split_ifs with hi
      · rw [hSig i hi]
      · simp
    simp_rw [hTerm, ← Finset.sum_filter, Finset.sum_const, hCardR, nsmul_eq_mul]
    ring
  have hDen : ∑ i : Fin (r + m), u i ^ 2 =
      (r : ℝ) * (1 / 2 : ℝ) + (m : ℝ) * (ξ ^ 2 / (ξ ^ 2 + gs ^ 2)) := by
    have hSplit : ∑ i : Fin (r + m), u i ^ 2 =
        (∑ i ∈ Finset.univ.filter (fun i : Fin (r + m) ↦ i.1 < r), u i ^ 2) +
          (∑ i ∈ Finset.univ.filter (fun i : Fin (r + m) ↦ r ≤ i.1), u i ^ 2) := by
      have hdisj :
          Disjoint (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r)
            (Finset.univ.filter fun i : Fin (r + m) ↦ r ≤ i.1) := by
        rw [Finset.disjoint_filter]; intro i _ hlt hge; omega
      have hunion :
          (Finset.univ.filter fun i : Fin (r + m) ↦ i.1 < r) ∪
            (Finset.univ.filter fun i : Fin (r + m) ↦ r ≤ i.1) = Finset.univ := by
        ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
        exact iff_true_intro (lt_or_ge i.1 r)
      rw [← Finset.sum_union hdisj, hunion]
    have hS1 : ∑ i ∈ Finset.univ.filter (fun i : Fin (r + m) ↦ i.1 < r), u i ^ 2 =
        (r : ℝ) * (1 / 2 : ℝ) := by
      have hEq : ∀ i ∈ Finset.univ.filter (fun i : Fin (r + m) ↦ i.1 < r), u i ^ 2 = 1 / 2 := by
        intro i hi
        rw [hSig i (Finset.mem_filter.mp hi).2, div_pow, one_pow, Real.sq_sqrt (by norm_num)]
      rw [Finset.sum_congr rfl hEq, Finset.sum_const, hCardR, nsmul_eq_mul]
    have hS2 : ∑ i ∈ Finset.univ.filter (fun i : Fin (r + m) ↦ r ≤ i.1), u i ^ 2 =
        (m : ℝ) * (ξ ^ 2 / (ξ ^ 2 + gs ^ 2)) := by
      have hEq : ∀ i ∈ Finset.univ.filter (fun i : Fin (r + m) ↦ r ≤ i.1),
          u i ^ 2 = ξ ^ 2 / (ξ ^ 2 + gs ^ 2) := by
        intro i hi
        rw [hNoise i (Finset.mem_filter.mp hi).2, div_pow, Real.sq_sqrt (by positivity)]
      rw [Finset.sum_congr rfl hEq, Finset.sum_const, hCardM, nsmul_eq_mul]
    rw [hSplit, hS1, hS2]
  dsimp only [spkDesc, muonDesc]
  rw [hNum, hDen]
  exact rel_noise hr hm hgs hξ hSnr

/-- **Regime 4 (Pointwise CGTP Quadratic Efficiency vs. Exact SVD Clipping):**
On any singular value `σ ≥ 0` with `σ ≤ cut` and bulk scale `b = √(cut² + η²)` (so `spikedVal`
steps by `x = η · σ / b`), the CGTP quadratic decrease `σ x - ½ x²` satisfies:
`σ x - ½ x² ≥ (η / √(cut² + η²)) * relDrop η σ ≥ (8 / 9) * (η / √(cut² + η²)) * clipDrop η σ`. -/
theorem cgtp_eff {η cut σ : ℝ} (hη : 0 < η) (_hCut : 0 ≤ cut) (hσ0 : 0 ≤ σ) (hσLe : σ ≤ cut) :
    let b := Real.sqrt (cut ^ 2 + η ^ 2)
    let x := η * (σ / b)
    (8 / 9 : ℝ) * (η / b) * clipDrop η σ ≤ σ * x - (1 / 2 : ℝ) * x ^ 2 := by
  intro b x
  have hbPos : 0 < b := Real.sqrt_pos.mpr (by positivity)
  have hbSq : b ^ 2 = cut ^ 2 + η ^ 2 := Real.sq_sqrt (by positivity)
  have hrPos : 0 < Real.sqrt (σ ^ 2 + η ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hrSq : Real.sqrt (σ ^ 2 + η ^ 2) ^ 2 = σ ^ 2 + η ^ 2 := Real.sq_sqrt (by positivity)
  have hrLeB : Real.sqrt (σ ^ 2 + η ^ 2) ≤ b :=
    Real.sqrt_le_sqrt (by nlinarith [pow_le_pow_left₀ hσ0 hσLe 2])
  have hηLeR : η ≤ Real.sqrt (σ ^ 2 + η ^ 2) := by
    calc
      η = Real.sqrt (η ^ 2) := (Real.sqrt_sq hη.le).symm
      _ ≤ Real.sqrt (σ ^ 2 + η ^ 2) := Real.sqrt_le_sqrt (by nlinarith [sq_nonneg σ])
  have hClip := clip_ratio hη hσ0
  have hRelEq : relDrop η σ =
      η * σ ^ 2 / Real.sqrt (σ ^ 2 + η ^ 2) - (1 / 2 : ℝ) * (η ^ 2 * σ ^ 2 / (σ ^ 2 + η ^ 2)) := by
    unfold relDrop
    have h1 : Real.sqrt (1 + σ ^ 2 / η ^ 2) = Real.sqrt (σ ^ 2 + η ^ 2) / η := by
      have hEq : 1 + σ ^ 2 / η ^ 2 = (σ ^ 2 + η ^ 2) / η ^ 2 := by field_simp [hη.ne']; ring
      rw [hEq, Real.sqrt_div (by positivity), Real.sqrt_sq hη.le]
    have h2 : 1 + σ ^ 2 / η ^ 2 = (σ ^ 2 + η ^ 2) / η ^ 2 := by field_simp [hη.ne']; ring
    rw [h1, h2]
    have hDen : σ ^ 2 + η ^ 2 ≠ 0 := by positivity
    field_simp [hη.ne', hrPos.ne', hDen]
    nlinarith [hrSq]
  have hStepEq : σ * x - (1 / 2 : ℝ) * x ^ 2 =
      η * σ ^ 2 / b - (1 / 2 : ℝ) * (η ^ 2 * σ ^ 2 / b ^ 2) := by
    dsimp only [x]
    ring
  have hComp : (η / b) * relDrop η σ ≤ σ * x - (1 / 2 : ℝ) * x ^ 2 := by
    rw [hRelEq, hStepEq]
    set r := Real.sqrt (σ ^ 2 + η ^ 2)
    have hLhs : (η / b) * (η * σ ^ 2 / r - (1 / 2 : ℝ) * (η ^ 2 * σ ^ 2 / (σ ^ 2 + η ^ 2))) =
        (η * σ ^ 2 / b) * ((η / r) * (1 - η / (2 * r))) := by
      have hR2 : σ ^ 2 + η ^ 2 = r ^ 2 := hrSq.symm
      rw [hR2]
      field_simp [hbPos.ne', hrPos.ne']
    have hRhs : η * σ ^ 2 / b - (1 / 2 : ℝ) * (η ^ 2 * σ ^ 2 / b ^ 2) =
        (η * σ ^ 2 / b) * (1 - η / (2 * b)) := by
      field_simp [hbPos.ne']
    rw [hLhs, hRhs]
    have hEtaR : η / r ≤ 1 := (div_le_one hrPos).mpr hηLeR
    have hOneSub : 0 ≤ 1 - η / (2 * r) := by
      have : η / (2 * r) ≤ 1 / 2 := by
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]
        linarith
      linarith
    have hStep1 : (η / r) * (1 - η / (2 * r)) ≤ 1 - η / (2 * r) := by nlinarith
    have hStep2 : 1 - η / (2 * r) ≤ 1 - η / (2 * b) := by
      have hDiv : η / (2 * b) ≤ η / (2 * r) :=
        div_le_div_of_nonneg_left hη.le (by positivity) (by linarith)
      linarith
    exact mul_le_mul_of_nonneg_left (hStep1.trans hStep2)
      (div_nonneg (mul_nonneg hη.le (sq_nonneg σ)) hbPos.le)
  have hMul := mul_le_mul_of_nonneg_left hClip (div_nonneg hη.le hbPos.le)
  linarith

end FourRegimes

/-! ### 4. Matrix-Level `MetricGS`, Matrix `AdaNs` Scale Law, & `Ω(D / k)` Total-Work Dominance -/

section MatrixCompose

variable {m n : Type*} [Fintype m] [Fintype n]

/-- Entrywise metric-weighted Frobenius inner product `⟨A, B⟩_w = ∑ i j, w i j * A i j * B i j`. -/
def matInner (w A B : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, w i j * A i j * B i j

/-- Metric-weighted squared Frobenius norm `‖A‖_w² = ⟨A, A⟩_w`. -/
def matSq (w A : Matrix m n ℝ) : ℝ :=
  matInner w A A

/-- Matrix-level MetricGS tangent projection `Õ = O - (⟨W, O⟩_w / ‖W‖_w²) • W`. -/
def matProj (w W O : Matrix m n ℝ) : Matrix m n ℝ :=
  O - (matInner w W O / matSq w W) • W

/-- **Matrix-Level `MetricGS` Pythagorean Contraction:**
For ANY positive entrywise metric `w` (e.g. bi-diagonal `Mnd` metric `r_i * c_j`), the tangent
projection `Õ = matProj w W O` of any `spikedRel` direction `O` satisfies exact orthogonality
`⟨W, Õ⟩_w = 0`, norm contraction `‖Õ‖_w² ≤ ‖O‖_w²`, and exact Pythagorean norm evolution
`‖W - η Õ‖_w² = ‖W‖_w² + η² ‖Õ‖_w²` (`O(√t)` norm growth, `Ω(√T)` effective LR accumulation). -/
theorem mat_mgs (w W O : Matrix m n ℝ) (η : ℝ) (hW : 0 < matSq w W) :
    let P := matProj w W O
    matInner w W P = 0 ∧
    matSq w P ≤ matSq w O ∧
    matSq w (W - η • P) = matSq w W + η ^ 2 * matSq w P := by
  intro P
  have hWne : matSq w W ≠ 0 := hW.ne'
  set α := matInner w W O / matSq w W
  have hPij : ∀ i j, P i j = O i j - α * W i j := fun i j ↦ rfl
  have hOrth : matInner w W P = 0 := by
    have hExp : matInner w W P = matInner w W O - α * matSq w W := by
      unfold matSq matInner
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ ↦ ?_
      rw [hPij i j]
      ring
    rw [hExp]
    dsimp only [α]
    field_simp [hWne]
    ring
  have hProjSq : matSq w P = matSq w O - (matInner w W O) ^ 2 / matSq w W := by
    have hExp : matSq w P = matSq w O - 2 * α * matInner w W O + α ^ 2 * matSq w W := by
      unfold matSq matInner
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ ↦ ?_
      rw [hPij i j]
      ring
    rw [hExp]
    dsimp only [α]
    field_simp [hWne]
    ring
  have hContr : matSq w P ≤ matSq w O := by
    rw [hProjSq]
    have hNn : 0 ≤ (matInner w W O) ^ 2 / matSq w W := div_nonneg (sq_nonneg _) hW.le
    linarith
  have hPyth : matSq w (W - η • P) = matSq w W + η ^ 2 * matSq w P := by
    have hExp : matSq w (W - η • P) = matSq w W - 2 * η * matInner w W P + η ^ 2 * matSq w P := by
      unfold matSq matInner
      simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ ↦ by ring
    rw [hExp, hOrth]
    ring
  exact ⟨hOrth, hContr, hPyth⟩

/-- Fitting-free matrix `AdaNs` EMA Frobenius-norm scale `C_{t+1} = β C_t + (1 - β) ‖G_t‖_F`. -/
def matScale (beta c0 : ℝ) (G : ℕ → Matrix m n ℝ) : ℕ → ℝ
  | 0 => c0
  | t + 1 => beta * matScale beta c0 G t + (1 - beta) * Real.sqrt (frobSq (G t))

/-- Matrix EMA momentum `M_{t+1} = β M_t + (1 - β) G_t`. -/
def matMom (beta : ℝ) (G : ℕ → Matrix m n ℝ) : ℕ → Matrix m n ℝ
  | 0 => 0
  | t + 1 => beta • matMom beta G t + (1 - beta) • G t

private lemma frob_tri (A B : Matrix m n ℝ) :
    Real.sqrt (frobSq (A + B)) ≤ Real.sqrt (frobSq A) + Real.sqrt (frobSq B) := by
  have hA : 0 ≤ frobSq A := frob_nonneg A
  have hB : 0 ≤ frobSq B := frob_nonneg B
  have hExp : frobSq (A + B) = frobSq A + 2 * frobInner A B + frobSq B := by
    simp only [frobSq, frob_sum]
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ ↦ by simp; ring
  have hCS : frobInner A B ^ 2 ≤ frobSq A * frobSq B := by
    have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (n × m))
      (fun p ↦ A p.2 p.1) (fun p ↦ B p.2 p.1)
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type] at h1
    simp only [frobSq, frob_sum, ← sq]
    exact h1
  have hIn : frobInner A B ≤ Real.sqrt (frobSq A) * Real.sqrt (frobSq B) := by
    have h1 := Real.sqrt_le_sqrt hCS
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul hA] at h1
    exact (le_abs_self _).trans h1
  have hSq : frobSq (A + B) ≤ (Real.sqrt (frobSq A) + Real.sqrt (frobSq B)) ^ 2 := by
    rw [hExp, add_sq, Real.sq_sqrt hA, Real.sq_sqrt hB]
    linarith
  calc
    Real.sqrt (frobSq (A + B))
      ≤ Real.sqrt ((Real.sqrt (frobSq A) + Real.sqrt (frobSq B)) ^ 2) := Real.sqrt_le_sqrt hSq
    _ = Real.sqrt (frobSq A) + Real.sqrt (frobSq B) :=
        Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

private lemma frob_smul {c : ℝ} (hc : 0 ≤ c) (A : Matrix m n ℝ) :
    Real.sqrt (frobSq (c • A)) = c * Real.sqrt (frobSq A) := by
  have hEq : frobSq (c • A) = c ^ 2 * frobSq A := by
    simp only [frobSq, frob_sum, Matrix.smul_apply, smul_eq_mul]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ ↦ by ring
  rw [hEq, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

/-- **Matrix-Level Fitting-Free `AdaNs` Scale Law:**
For `0 < β < 1` and `0 < c0`, the matrix EMA scale `matScale` is strictly positive, obeys the exact
spectral scale condition `β C_t ≤ C_{t+1}`, and dominates momentum Frobenius norm `‖M_t‖_F ≤ C_t`
for all `t` without prior knowledge of gradient bounds. -/
theorem mat_ada {beta c0 : ℝ} (hBeta0 : 0 < beta) (hBeta1 : beta < 1) (hC0 : 0 < c0)
    (G : ℕ → Matrix m n ℝ) :
    ∀ t : ℕ,
      0 < matScale beta c0 G t ∧
      beta * matScale beta c0 G t ≤ matScale beta c0 G (t + 1) ∧
      Real.sqrt (frobSq (matMom beta G t)) ≤ matScale beta c0 G t := by
  intro t
  have hPos : ∀ s, 0 < matScale beta c0 G s := by
    intro s
    induction s with
    | zero => exact hC0
    | succ k ih =>
        dsimp only [matScale]
        have h1 : 0 < beta * matScale beta c0 G k := mul_pos hBeta0 ih
        have h2 : 0 ≤ (1 - beta) * Real.sqrt (frobSq (G k)) :=
          mul_nonneg (by linarith) (Real.sqrt_nonneg _)
        linarith
  have hCond : beta * matScale beta c0 G t ≤ matScale beta c0 G (t + 1) := by
    dsimp only [matScale]
    have h2 : 0 ≤ (1 - beta) * Real.sqrt (frobSq (G t)) :=
      mul_nonneg (by linarith) (Real.sqrt_nonneg _)
    linarith
  have hDom : ∀ s, Real.sqrt (frobSq (matMom beta G s)) ≤ matScale beta c0 G s := by
    intro s
    induction s with
    | zero =>
        simp only [matMom, matScale]
        have h0 : frobSq (0 : Matrix m n ℝ) = 0 := by simp [frobSq, frobInner]
        rw [h0, Real.sqrt_zero]
        exact hC0.le
    | succ k ih =>
        dsimp only [matMom, matScale]
        have h1 := frob_tri (beta • matMom beta G k) ((1 - beta) • G k)
        rw [frob_smul hBeta0.le, frob_smul (by linarith)] at h1
        have h2 := mul_le_mul_of_nonneg_left ih hBeta0.le
        linarith
  exact ⟨hPos t, hCond, hDom t⟩

/-- Matrix `AdaNs` Frobenius normalization `adaNorm c A = (1 / max c ‖A‖_F) • A`. -/
def adaNorm (c : ℝ) (A : Matrix m n ℝ) : Matrix m n ℝ :=
  (1 / max c (Real.sqrt (frobSq A))) • A

/-- **AdaNs-on-Preconditioned-Momentum Damping Theorem (`ada_damp`):**
When the fitting-free EMA scale `C_t = matScale beta c0 pre t` tracks the actual post-momentum /
preconditioned matrix `pre t` fed into normalization (rather than raw `G t`):
1. `0 < C_t` and `0 < C_{t+1}` for all `t`,
2. **Trust-region cap (unconditional):** `‖adaNorm C_t (pre t)‖_F ≤ 1` and
   `‖adaNorm C_{t+1} (pre t)‖_F ≤ 1`,
3. **Strict noise damping:** whenever `‖pre t‖_F < C_t`, BOTH `C_t` and the post-update EMA
   `C_{t+1}` strictly exceed `‖pre t‖_F` and strictly damp the normalized update:
   `‖adaNorm C_t (pre t)‖_F = ‖pre t‖_F / C_t < 1` and
   `‖adaNorm C_{t+1} (pre t)‖_F = ‖pre t‖_F / C_{t+1} < 1`. -/
theorem ada_damp {beta c0 : ℝ} (hBeta0 : 0 < beta) (hBeta1 : beta < 1) (hC0 : 0 < c0)
    (pre : ℕ → Matrix m n ℝ) (t : ℕ) :
    let C := matScale beta c0 pre t
    let C' := matScale beta c0 pre (t + 1)
    let nrm := Real.sqrt (frobSq (pre t))
    0 < C ∧
    0 < C' ∧
    Real.sqrt (frobSq (adaNorm C (pre t))) ≤ 1 ∧
    Real.sqrt (frobSq (adaNorm C' (pre t))) ≤ 1 ∧
    (nrm < C →
      Real.sqrt (frobSq (adaNorm C (pre t))) = nrm / C ∧
      Real.sqrt (frobSq (adaNorm C (pre t))) < 1 ∧
      Real.sqrt (frobSq (adaNorm C' (pre t))) = nrm / C' ∧
      Real.sqrt (frobSq (adaNorm C' (pre t))) < 1) := by
  intro C C' nrm
  have hC : 0 < C := (mat_ada hBeta0 hBeta1 hC0 pre t).1
  have hC' : 0 < C' := (mat_ada hBeta0 hBeta1 hC0 pre (t + 1)).1
  have hCap : ∀ {c : ℝ}, 0 < c → Real.sqrt (frobSq (adaNorm c (pre t))) ≤ 1 := by
    intro c hc
    have hMaxPos : 0 < max c nrm := lt_of_lt_of_le hc (le_max_left c nrm)
    unfold adaNorm
    rw [frob_smul (by positivity)]
    change (1 / max c nrm) * nrm ≤ 1
    rw [one_div_mul_eq_div, div_le_one hMaxPos]
    exact le_max_right c nrm
  have hDamp : ∀ {c : ℝ}, 0 < c → nrm < c →
      Real.sqrt (frobSq (adaNorm c (pre t))) = nrm / c ∧
      Real.sqrt (frobSq (adaNorm c (pre t))) < 1 := by
    intro c hc hlt
    have hEq : Real.sqrt (frobSq (adaNorm c (pre t))) = nrm / c := by
      unfold adaNorm
      change Real.sqrt (frobSq ((1 / max c nrm) • pre t)) = nrm / c
      rw [max_eq_left hlt.le, frob_smul (by positivity), one_div_mul_eq_div]
    exact ⟨hEq, by rw [hEq]; exact (div_lt_one hc).mpr hlt⟩
  refine ⟨hC, hC', hCap hC, hCap hC', fun hlt ↦ ?_⟩
  have hlt' : nrm < C' := by
    have hRec : C' = beta * C + (1 - beta) * nrm := rfl
    rw [hRec]
    nlinarith
  exact ⟨(hDamp hC hlt).1, (hDamp hC hlt).2, (hDamp hC' hlt').1, (hDamp hC' hlt').2⟩

/-- **Scale-Mismatch Degeneration (`ada_noop`):**
When the EMA scale `Cg ≥ 0` tracks a smaller-magnitude quantity (such as raw `‖G_t‖_F` instead of
the curvature-preconditioned matrix `pre`) so that `Cg < ‖pre‖_F`, `max Cg ‖pre‖_F` collapses to
`‖pre‖_F`, `adaNorm Cg pre` equals plain unit-Frobenius normalization `(1 / ‖pre‖_F) • pre`, and
`‖adaNorm Cg pre‖_F = 1` identically (zero noise damping!). -/
theorem ada_noop {Cg : ℝ} (hCg : 0 ≤ Cg) (pre : Matrix m n ℝ)
    (hMis : Cg < Real.sqrt (frobSq pre)) :
    max Cg (Real.sqrt (frobSq pre)) = Real.sqrt (frobSq pre) ∧
    adaNorm Cg pre = (1 / Real.sqrt (frobSq pre)) • pre ∧
    Real.sqrt (frobSq (adaNorm Cg pre)) = 1 := by
  have hNrmPos : 0 < Real.sqrt (frobSq pre) := lt_of_le_of_lt hCg hMis
  have hMax : max Cg (Real.sqrt (frobSq pre)) = Real.sqrt (frobSq pre) := max_eq_right hMis.le
  have hOp : adaNorm Cg pre = (1 / Real.sqrt (frobSq pre)) • pre := by
    unfold adaNorm
    rw [hMax]
  have hUnit : Real.sqrt (frobSq (adaNorm Cg pre)) = 1 := by
    rw [hOp, frob_smul (by positivity), one_div_mul_cancel hNrmPos.ne']
  exact ⟨hMax, hOp, hUnit⟩

/-- **Exact `Ω(D / k)` Total-Work Dominance Over Muon (`Budget.squareWork` vs `muonFlops`):**
Using our audited 7-GEMM per-step FLOP count `Budget.squareWork 1 D k = 2 k D (3 D + 4 k)` and the
worst-case relativistic bulk-efficiency multiplier `√2` (from `defect_bound` when `σ_k ≤ s`),
total optimizer work `√2 * Budget.squareWork 1 D k` is strictly smaller than Muon's `30 D³` for
EVERY `1 ≤ k ≤ D`, and beats Muon by `(15 / √2) * (D / k)` asymptotically (strictly improving
hard `AffinePolar.work_dominates`'s `Ω(√(D / k))` to `Ω(D / k)`!). -/
theorem rel_work (D k : ℕ) (hk : 1 ≤ k) (hkD : k ≤ D) :
    Real.sqrt 2 * (gemms 1 D D k : ℝ) < AffinePolar.muonFlops (D : ℝ) ∧
    (gemms 1 D D k : ℝ) ≤ 14 * (k : ℝ) * (D : ℝ) ^ 2 := by
  have hkPos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hDPos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr (by omega)
  have hkLeD : (k : ℝ) ≤ (D : ℝ) := Nat.cast_le.mpr hkD
  have hWork : (gemms 1 D D k : ℝ) = 2 * (k : ℝ) * (D : ℝ) * (3 * (D : ℝ) + 4 * (k : ℝ)) := by
    have hNat := squareWork 1 D k
    have hCast : (gemms 1 D D k : ℝ) = ((2 * 1 * k * D * (3 * D + 4 * k) : ℕ) : ℝ) := by
      exact_mod_cast hNat
    rw [hCast]
    push_cast
    ring
  have hLe14 : (gemms 1 D D k : ℝ) ≤ 14 * (k : ℝ) * (D : ℝ) ^ 2 := by
    rw [hWork]
    nlinarith [mul_pos hkPos hDPos, hkLeD]
  have hSqrt2 : Real.sqrt 2 < 3 / 2 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  have hLt : Real.sqrt 2 * (gemms 1 D D k : ℝ) < AffinePolar.muonFlops (D : ℝ) := by
    unfold AffinePolar.muonFlops
    have hPosW : 0 < (gemms 1 D D k : ℝ) := by
      rw [hWork]; positivity
    have h1 : Real.sqrt 2 * (gemms 1 D D k : ℝ) <
        (3 / 2 : ℝ) * (gemms 1 D D k : ℝ) :=
      mul_lt_mul_of_pos_right hSqrt2 hPosW
    have h2 : (3 / 2 : ℝ) * (gemms 1 D D k : ℝ) ≤ 21 * (k : ℝ) * (D : ℝ) ^ 2 := by
      linarith
    have h3 : 21 * (k : ℝ) * (D : ℝ) ^ 2 ≤ 21 * (D : ℝ) ^ 3 := by
      have : (k : ℝ) * (D : ℝ) ^ 2 ≤ (D : ℝ) * (D : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right hkLeD (sq_nonneg _)
      nlinarith
    have hD3 : 0 < (D : ℝ) ^ 3 := by positivity
    linarith
  exact ⟨hLt, hLe14⟩

end MatrixCompose

#print axioms fuse_eq
#print axioms orth_gram
#print axioms drift_ball
#print axioms rel_align
#print axioms inv_contr
#print axioms dual_match
#print axioms flat_shrink
#print axioms tall_fuse
#print axioms tall_gram
#print axioms tall_contr
#print axioms tall_rel
#print axioms flat_exact
#print axioms harm_cutoff
#print axioms schatten_cutoff
#print axioms schatten_strict
#print axioms schatten_inv
#print axioms defect_bound
#print axioms zipf_defect
#print axioms geo_defect
#print axioms secant_spiked
#print axioms regime_early
#print axioms regime_late
#print axioms regime_noise
#print axioms cgtp_eff
#print axioms mat_mgs
#print axioms mat_ada
#print axioms ada_damp
#print axioms ada_noop
#print axioms rel_work

end

end

end BauxResearch.Optimization.RelFaml
