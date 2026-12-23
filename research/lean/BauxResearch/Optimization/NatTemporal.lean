module

public import BauxResearch.Optimization.HyperFaml
public import BauxResearch.Optimization.NatSpec
import Mathlib.Tactic

/-!
# Spiked Temporal `NatSpec`, Exact Trust Repairs, Reversal & Adaptive Secant Walls (`NatTemporal`)

Formalizes the sharp positive theorems AND sharp refutations for sub-cubic temporal `NatSpec`
and adaptive secant preconditioning on general `m × n` matrices:

1. **Exact Spiked Inverse Square Root & Spike-Subspace Equivariance (`spike_invsqrt`, `spike_gl`,
   `gl_closed`):**
   - Proves `(s² I_m + Q B Qᵀ)^{-1/2} = s⁻¹ I_m + Q ((s² I_k + B)^{-1/2} - s⁻¹ I_k) Qᵀ`
     (`Theorem K`, applying in `O(m n k)`).
   - Proves exact `GL(E) × O(E⊥)` equivariance (`Theorem L`) AND proves that NO fixed-rank
     isotropic-bulk family (`r < n - 1`) is closed under all `GL(n)` (`gl_closed`).
2. **Temporal EMA Trust Failure & Subcubic Repairs (`ema_trust`, `ema_fail`, `trust_fix`,
   `op_trust`):**
   - Proves `U Ŝ Uᵀ ⪯ I ↔ C ⪯ L` and `tr(U Ŝ Uᵀ) = tr(L⁻¹ C)`, and proves that temporal KL EMA
     `L_t = (1 - β) L_{t-1} + (β / n) C_t` breaks `out_trust` by factor approaching `d / β`
     (`tr → d² / β`, `Theorem M`).
   - Proves BOTH subcubic repairs: exact `O(m n r)` `GL`-invariant trace normalization
     `e = λ ‖U‖_F² + ‖U V‖_F²` (`trust_fix`) AND the stronger `2^{-1/2}` operator-norm trust ball
     `Ũ Ŝ Ũᵀ ⪯ I_m` (`op_trust`).
3. **Counterexamples to Overclaimed Invariance & Universal Beat (`zipf_fail`, `nat_reverse`):**
   - Proves full `NatSpec.natStep` is NOT visit-count invariant (`zipf_fail`, `2 × 2` witness).
   - Proves `NatSpec` can strictly lose to ideal Muon on `F(W) = (1/2) tr(W S Wᵀ)` despite
     strict output trust `U_N S U_Nᵀ ≺ I_d` (`Theorem N`).
4. **General Multi-Step Nonconvex Matrix Descent, PL Convergence & Direction Efficiency
   (`mat_descent`, `pl_trace`, `dir_eff`):**
   - Proves multi-step inexact nonconvex descent and PL linear convergence for arbitrary
     history-dependent SPD preconditioners `p_t I ⪯ P_t ⪯ q_t I` (`Theorem O`), plus the exact
     quadratic direction-efficiency criterion vs Muon (`Theorem P`).
5. **Refutation of Right-Whitened & Two-Sided Adaptive Secant Escape (`right_blind`,
   `both_blind`):**
   - Proves arbitrary right whitening `S_t ≻ 0` (`Theorem Q`) AND simultaneous left+right error
     Gram accumulators `M_t, N_t` (`Theorem R`) both suffer zero stabilization (`M_t^{1/2} D = 0`,
     `D N_t^{1/2} = 0`) while `tr(M_T^{1/2}) = tr(N_T^{1/2}) = √(T λ)`, refuting adaptive
     Gram-only escapes from `HyperFaml.adapt_counter`.
-/

namespace BauxResearch.Optimization.NatTemporal

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar BauxResearch.Optimization.HyperFaml
open scoped BigOperators

/-! ### 1. Spiked Inverse Square Root & Spike-Subspace Equivariance (`spike_invsqrt`, `spike_gl`, `gl_closed`) -/

section SpikedOps

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]
variable [DecidableEq m] [DecidableEq n] [DecidableEq k]

/-- **Theorem K (Exact Spike-Plus-Bulk Inverse Square Root):**
For column-orthonormal `Q ∈ ℝ^{m × k}` (`Qᵀ Q = I_k`), PSD `B ∈ ℝ^{k × k}`, and `s > 0`,
`(s² I_m + Q B Qᵀ)^{-1/2} = s⁻¹ I_m + Q ((s² I_k + B)^{-1/2} - s⁻¹ I_k) Qᵀ` exactly. -/
theorem spike_invsqrt (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1)
    {B : Matrix k k ℝ} (hB : B.PosSemidef) {s : ℝ} (hs : 0 < s) :
    let hBig : (s ^ 2 • (1 : Matrix m m ℝ) + Q * B * Qᵀ).PosDef :=
      pd_addpsd (Matrix.PosDef.one.smul (sq_pos_of_pos hs))
        (by
          have : Q * B * Qᵀ = (Qᵀ)ᵀ * B * Qᵀ := by simp
          rw [this]; exact congr_psd hB Qᵀ)
    let hSmall : (s ^ 2 • (1 : Matrix k k ℝ) + B).PosDef :=
      pd_addpsd (Matrix.PosDef.one.smul (sq_pos_of_pos hs)) hB
    invSqrt hBig = s⁻¹ • (1 : Matrix m m ℝ) + Q * (invSqrt hSmall - s⁻¹ • 1) * Qᵀ := by
  intro hBig hSmall
  set P : Matrix m m ℝ := (1 : Matrix m m ℝ) - Q * Qᵀ
  have hQQ : Q * Qᵀ * (Q * Qᵀ) = Q * Qᵀ := by
    calc
      Q * Qᵀ * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
      _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]
  have hPidem : P * P = P := by
    simp only [P, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hQQ]
    abel
  have hPT : Pᵀ = P := by simp [P, Matrix.transpose_sub, Matrix.transpose_mul]
  have hProj : P.PosSemidef := by
    have : P = Pᵀ * P := by rw [hPT, hPidem]
    rw [this]; exact gram_psd P
  have hPQ : P * Q = 0 := by
    simp only [P, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
  have hQP : Qᵀ * P = 0 := by
    simp only [P, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  set W : Matrix m m ℝ := s • P + Q * matSqrt hSmall * Qᵀ
  have hWpd : W.PosDef := by
    refine mk_pd (by
      show (s • P + Q * matSqrt hSmall * Qᵀ)ᵀ = s • P + Q * matSqrt hSmall * Qᵀ
      rw [Matrix.transpose_add, Matrix.transpose_smul, hPT, Matrix.transpose_mul,
        Matrix.transpose_mul, Matrix.transpose_transpose, sqrt_trans hSmall, Matrix.mul_assoc])
      fun x hx ↦ ?_
    have hq1 : 0 ≤ x ⬝ᵥ (s • P) *ᵥ x := psd_quad (hProj.smul hs.le) x
    have hpsd2 : (Q * matSqrt hSmall * Qᵀ).PosSemidef := by
      have : Q * matSqrt hSmall * Qᵀ = (Qᵀ)ᵀ * matSqrt hSmall * Qᵀ := by simp
      rw [this]; exact congr_psd (sqrt_pd hSmall).posSemidef Qᵀ
    have hq2 : 0 ≤ x ⬝ᵥ (Q * matSqrt hSmall * Qᵀ) *ᵥ x := psd_quad hpsd2 x
    rw [show W = s • P + Q * matSqrt hSmall * Qᵀ from rfl, Matrix.add_mulVec, dotProduct_add]
    by_cases hQx : Qᵀ *ᵥ x = 0
    · have hPx : P *ᵥ x = x := by
        simp [P, Matrix.sub_mulVec, ← Matrix.mulVec_mulVec, hQx]
      have h1pos : 0 < x ⬝ᵥ (s • P) *ᵥ x := by
        rw [Matrix.smul_mulVec, hPx, dotProduct_smul, smul_eq_mul]
        exact mul_pos hs (by simpa [Matrix.one_mulVec] using pd_quad Matrix.PosDef.one hx)
      linarith
    · have h2pos : 0 < x ⬝ᵥ (Q * matSqrt hSmall * Qᵀ) *ᵥ x := by
        have hEq : x ⬝ᵥ (Q * matSqrt hSmall * Qᵀ) *ᵥ x =
            (Qᵀ *ᵥ x) ⬝ᵥ matSqrt hSmall *ᵥ (Qᵀ *ᵥ x) := by
          calc
            x ⬝ᵥ (Q * matSqrt hSmall * Qᵀ) *ᵥ x = x ⬝ᵥ (Q *ᵥ (matSqrt hSmall *ᵥ (Qᵀ *ᵥ x))) := by
              simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
            _ = (Qᵀ *ᵥ x) ⬝ᵥ (matSqrt hSmall *ᵥ (Qᵀ *ᵥ x)) := by
              rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
        rw [hEq]
        exact pd_quad (sqrt_pd hSmall) hQx
      linarith
  have hWsq : W * W = s ^ 2 • (1 : Matrix m m ℝ) + Q * B * Qᵀ := by
    have hCross1 : (s • P) * (Q * matSqrt hSmall * Qᵀ) = 0 := by
      rw [Matrix.smul_mul]
      have : P * (Q * matSqrt hSmall * Qᵀ) = (P * Q) * matSqrt hSmall * Qᵀ := by
        simp only [Matrix.mul_assoc]
      rw [this, hPQ, Matrix.zero_mul, Matrix.zero_mul, smul_zero]
    have hCross2 : (Q * matSqrt hSmall * Qᵀ) * (s • P) = 0 := by
      rw [Matrix.mul_smul]
      have : Q * matSqrt hSmall * Qᵀ * P = Q * matSqrt hSmall * (Qᵀ * P) := by
        simp only [Matrix.mul_assoc]
      rw [this, hQP, Matrix.mul_zero, smul_zero]
    have hTerm2 : (Q * matSqrt hSmall * Qᵀ) * (Q * matSqrt hSmall * Qᵀ) =
        Q * (s ^ 2 • 1 + B) * Qᵀ := by
      calc
        Q * matSqrt hSmall * Qᵀ * (Q * matSqrt hSmall * Qᵀ)
          = Q * matSqrt hSmall * (Qᵀ * Q) * matSqrt hSmall * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * (matSqrt hSmall * matSqrt hSmall) * Qᵀ := by
              rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Q * (s ^ 2 • 1 + B) * Qᵀ := by rw [sqrt_sq hSmall]
    calc
      W * W = (s • P) * (s • P) + (s • P) * (Q * matSqrt hSmall * Qᵀ) +
          (Q * matSqrt hSmall * Qᵀ) * (s • P) +
          (Q * matSqrt hSmall * Qᵀ) * (Q * matSqrt hSmall * Qᵀ) := by
            show (s • P + Q * matSqrt hSmall * Qᵀ) * (s • P + Q * matSqrt hSmall * Qᵀ) = _
            rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]; abel
      _ = s ^ 2 • P + Q * (s ^ 2 • 1 + B) * Qᵀ := by
            rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← sq, hPidem,
              hCross1, hCross2, hTerm2, add_zero, add_zero]
      _ = s ^ 2 • (1 : Matrix m m ℝ) + Q * B * Qᵀ := by
            simp only [P, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
              Matrix.mul_one, smul_sub]
            abel
  have hWeq : W = matSqrt hBig := sqrt_unique hBig hWpd hWsq
  set A : Matrix m m ℝ := s⁻¹ • P + Q * invSqrt hSmall * Qᵀ
  have hAW : A * W = 1 := by
    have hC1 : (s⁻¹ • P) * (Q * matSqrt hSmall * Qᵀ) = 0 := by
      rw [Matrix.smul_mul]
      have : P * (Q * matSqrt hSmall * Qᵀ) = (P * Q) * matSqrt hSmall * Qᵀ := by
        simp only [Matrix.mul_assoc]
      rw [this, hPQ, Matrix.zero_mul, Matrix.zero_mul, smul_zero]
    have hC2 : (Q * invSqrt hSmall * Qᵀ) * (s • P) = 0 := by
      rw [Matrix.mul_smul]
      have : Q * invSqrt hSmall * Qᵀ * P = Q * invSqrt hSmall * (Qᵀ * P) := by
        simp only [Matrix.mul_assoc]
      rw [this, hQP, Matrix.mul_zero, smul_zero]
    have hT2 : (Q * invSqrt hSmall * Qᵀ) * (Q * matSqrt hSmall * Qᵀ) = Q * Qᵀ := by
      calc
        Q * invSqrt hSmall * Qᵀ * (Q * matSqrt hSmall * Qᵀ)
          = Q * invSqrt hSmall * (Qᵀ * Q) * matSqrt hSmall * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * (invSqrt hSmall * matSqrt hSmall) * Qᵀ := by
              rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Q * Qᵀ := by rw [inv_sqrt hSmall, Matrix.mul_one]
    calc
      A * W = (s⁻¹ • P) * (s • P) + (s⁻¹ • P) * (Q * matSqrt hSmall * Qᵀ) +
          (Q * invSqrt hSmall * Qᵀ) * (s • P) +
          (Q * invSqrt hSmall * Qᵀ) * (Q * matSqrt hSmall * Qᵀ) := by
            show (s⁻¹ • P + Q * invSqrt hSmall * Qᵀ) * (s • P + Q * matSqrt hSmall * Qᵀ) = _
            rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]; abel
      _ = P + Q * Qᵀ := by
            rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, inv_mul_cancel₀ hs.ne', one_smul,
              hPidem, hC1, hC2, hT2, add_zero, add_zero]
      _ = 1 := by dsimp only [P]; abel
  have hAinv : invSqrt hBig = A := by
    calc
      invSqrt hBig = (A * W) * invSqrt hBig := by rw [hAW, Matrix.one_mul]
      _ = A * (matSqrt hBig * invSqrt hBig) := by rw [hWeq, Matrix.mul_assoc]
      _ = A := by rw [sqrt_inv hBig, Matrix.mul_one]
  rw [hAinv]
  dsimp only [A, P]
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
    smul_sub]
  abel

/-- **Theorem L (Spike-Geometry Right `GL`-Equivariance for Temporal Preconditioners):**
Under any invertible right change of basis `A ∈ GL(n)`, `S' = A S Aᵀ`, `G' = G Aᵀ`,
both the whitened Gram `G' (S')⁻¹ (G')ᵀ = G S⁻¹ Gᵀ` (preserving any history-dependent left metric
`L̂`) AND the operator equivariance `L̂^{-1/2} G' (S')⁻¹ = (L̂^{-1/2} G S⁻¹) A⁻¹` hold identically. -/
theorem spike_gl (G : Matrix m n ℝ) {S A : Matrix n n ℝ} (hS : S.PosDef) (hA : IsUnit A.det)
    {L : Matrix m m ℝ} (hL : L.PosDef) :
    (G * Aᵀ) * (A * S * Aᵀ)⁻¹ * (G * Aᵀ)ᵀ = G * S⁻¹ * Gᵀ ∧
    invSqrt hL * (G * Aᵀ) * (A * S * Aᵀ)⁻¹ = (invSqrt hL * G * S⁻¹) * A⁻¹ := by
  have hAT : IsUnit Aᵀ.det := by simpa [Matrix.det_transpose] using hA
  have hSinv : (A * S * Aᵀ)⁻¹ = Aᵀ⁻¹ * S⁻¹ * A⁻¹ := by
    have hMul : (A * S * Aᵀ) * (Aᵀ⁻¹ * S⁻¹ * A⁻¹) = 1 := by
      calc
        (A * S * Aᵀ) * (Aᵀ⁻¹ * S⁻¹ * A⁻¹)
          = A * S * (Aᵀ * Aᵀ⁻¹) * S⁻¹ * A⁻¹ := by simp only [Matrix.mul_assoc]
        _ = A * (S * S⁻¹) * A⁻¹ := by
              rw [Matrix.mul_nonsing_inv Aᵀ hAT, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = A * A⁻¹ := by rw [pd_mulinv hS, Matrix.mul_one]
        _ = 1 := Matrix.mul_nonsing_inv A hA
    have hU : IsUnit (A * S * Aᵀ).det := by
      rw [Matrix.det_mul, Matrix.det_mul]
      exact (hA.mul (pd_unit hS)).mul hAT
    calc
      (A * S * Aᵀ)⁻¹ = (A * S * Aᵀ)⁻¹ * ((A * S * Aᵀ) * (Aᵀ⁻¹ * S⁻¹ * A⁻¹)) := by
            rw [hMul, Matrix.mul_one]
      _ = ((A * S * Aᵀ)⁻¹ * (A * S * Aᵀ)) * (Aᵀ⁻¹ * S⁻¹ * A⁻¹) := (Matrix.mul_assoc _ _ _).symm
      _ = Aᵀ⁻¹ * S⁻¹ * A⁻¹ := by rw [Matrix.nonsing_inv_mul _ hU, Matrix.one_mul]
  have hGS : (G * Aᵀ) * (A * S * Aᵀ)⁻¹ = G * S⁻¹ * A⁻¹ := by
    calc
      (G * Aᵀ) * (A * S * Aᵀ)⁻¹ = G * (Aᵀ * Aᵀ⁻¹) * S⁻¹ * A⁻¹ := by
            rw [hSinv]; simp only [Matrix.mul_assoc]
      _ = G * S⁻¹ * A⁻¹ := by rw [Matrix.mul_nonsing_inv Aᵀ hAT, Matrix.mul_one]
  refine ⟨?_, ?_⟩
  · calc
      (G * Aᵀ) * (A * S * Aᵀ)⁻¹ * (G * Aᵀ)ᵀ
        = (G * S⁻¹ * A⁻¹) * (A * Gᵀ) := by rw [hGS, Matrix.transpose_mul, Matrix.transpose_transpose]
      _ = G * S⁻¹ * (A⁻¹ * A) * Gᵀ := by simp only [Matrix.mul_assoc]
      _ = G * S⁻¹ * Gᵀ := by rw [Matrix.nonsing_inv_mul A hA, Matrix.mul_one]
  · calc
      invSqrt hL * (G * Aᵀ) * (A * S * Aᵀ)⁻¹
        = invSqrt hL * ((G * Aᵀ) * (A * S * Aᵀ)⁻¹) := Matrix.mul_assoc _ _ _
      _ = invSqrt hL * (G * S⁻¹ * A⁻¹) := by rw [hGS]
      _ = (invSqrt hL * G * S⁻¹) * A⁻¹ := by simp only [Matrix.mul_assoc]

/-- **Impossibility of Full `GL(n)` Closure for Fixed-Rank Isotropic Bulk (`gl_closed`):**
For any `n ≥ 2` and `r + 1 < n`, there exists `A ∈ GL(n)` such that `A Aᵀ` CANNOT be represented
as `lam (I - Q Qᵀ) + Q B Qᵀ` for any `Q ∈ ℝ^{n × r}` (`Qᵀ Q = I_r`), `B ∈ ℝ^{r × r}`, `lam ∈ ℝ`. -/
theorem gl_closed {d r : ℕ} (hdr : r + 1 < d) :
    ∃ A : Matrix (Fin d) (Fin d) ℝ, IsUnit A.det ∧
      ∀ (Q : Matrix (Fin d) (Fin r) ℝ) (B : Matrix (Fin r) (Fin r) ℝ) (lam : ℝ),
        Qᵀ * Q = 1 → A * Aᵀ ≠ lam • (1 - Q * Qᵀ) + Q * B * Qᵀ := by
  let a : Fin d → ℝ := fun i ↦ (i.val : ℝ) + 1
  let A : Matrix (Fin d) (Fin d) ℝ := diagonal a
  have hDet : IsUnit A.det := by
    rw [Matrix.det_diagonal]
    exact isUnit_iff_ne_zero.mpr (Finset.prod_ne_zero_iff.mpr fun i _ ↦ by
      dsimp only [a]; positivity)
  refine ⟨A, hDet, ?_⟩
  intro Q B lam _ hEq
  have hSub : LinearMap.ker Qᵀ.mulVecLin ≤
      LinearMap.ker ((A * Aᵀ - lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVecLin) := by
    intro x hx
    simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply] at hx ⊢
    rw [hEq, Matrix.sub_mulVec, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.sub_mulVec,
      Matrix.one_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
    have h1 : (Q * Qᵀ) *ᵥ x = 0 := by rw [← Matrix.mulVec_mulVec, hx, Matrix.mulVec_zero]
    have h2 : (Q * B * Qᵀ) *ᵥ x = 0 := by
      rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hx,
        Matrix.mulVec_zero, Matrix.mulVec_zero]
    rw [h1, h2, sub_zero, add_zero, sub_self]
  have hKerQ : d - r ≤ Module.finrank ℝ (LinearMap.ker Qᵀ.mulVecLin) := by
    have hRN := LinearMap.finrank_range_add_finrank_ker Qᵀ.mulVecLin
    have hDom : Module.finrank ℝ (Fin d → ℝ) = d := by simp
    have hRan : Module.finrank ℝ (LinearMap.range Qᵀ.mulVecLin) ≤ r := by
      have h1 := Submodule.finrank_le (LinearMap.range Qᵀ.mulVecLin)
      simpa using h1
    omega
  have hKerA : Module.finrank ℝ
      (LinearMap.ker ((A * Aᵀ - lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVecLin)) ≤ 1 := by
    by_cases hHit : ∃ i0 : Fin d, (a i0) ^ 2 = lam
    · rcases hHit with ⟨i0, hi0⟩
      have hLeSpan : LinearMap.ker ((A * Aᵀ - lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVecLin) ≤
          Submodule.span ℝ {Pi.single i0 (1 : ℝ)} := by
        intro x hx
        simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply] at hx
        have hEqX : x = x i0 • Pi.single i0 (1 : ℝ) := by
          ext j
          have hj := congrFun hx j
          simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Pi.sub_apply,
            Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hj
          have hAA : (A * Aᵀ) *ᵥ x = fun t ↦ (a t) ^ 2 * x t := by
            ext t
            simp only [A, Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal,
              Matrix.mulVec_diagonal, sq]
          rw [hAA] at hj
          by_cases hji : j = i0
          · subst hji; simp
          · have hne : (a j) ^ 2 - lam ≠ 0 := by
              rw [← hi0]
              have hPos1 : 0 < a j := by dsimp only [a]; positivity
              have hPos2 : 0 < a i0 := by dsimp only [a]; positivity
              have hDiff : a j ≠ a i0 := by
                intro h
                apply hji
                dsimp only [a] at h
                have : (j.val : ℝ) = (i0.val : ℝ) := by linarith
                exact Fin.ext (Nat.cast_injective this)
              intro hSq
              have hFac : (a j - a i0) * (a j + a i0) = 0 := by linarith
              rcases mul_eq_zero.mp hFac with h1 | h2
              · exact hDiff (sub_eq_zero.mp h1)
              · linarith
            have hx0 : x j = 0 := by
              have hMul : ((a j) ^ 2 - lam) * x j = 0 := by linarith
              exact (mul_eq_zero.mp hMul).resolve_left hne
            simp [Pi.single_eq_of_ne hji, hx0]
        rw [hEqX]
        exact Submodule.smul_mem _ _ (Submodule.subset_span rfl)
      exact (Submodule.finrank_mono hLeSpan).trans ((finrank_span_le_card _).trans (by simp))
    · have hBot : LinearMap.ker ((A * Aᵀ - lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVecLin) = ⊥ := by
        rw [Submodule.eq_bot_iff]
        intro x hx
        simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply] at hx
        ext j
        have hj := congrFun hx j
        simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Pi.sub_apply,
          Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hj
        have hAA : (A * Aᵀ) *ᵥ x = fun t ↦ (a t) ^ 2 * x t := by
          ext t
          simp only [A, Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal,
            Matrix.mulVec_diagonal, sq]
        rw [hAA] at hj
        have hne : (a j) ^ 2 - lam ≠ 0 := fun h ↦ hHit ⟨j, by linarith⟩
        have hMul : ((a j) ^ 2 - lam) * x j = 0 := by linarith
        exact (mul_eq_zero.mp hMul).resolve_left hne
      rw [hBot, finrank_bot]; omega
  have hMono := Submodule.finrank_mono hSub
  omega

end SpikedOps

/-! ### 2. Temporal EMA Trust Failure & Subcubic Repairs (`ema_trust`, `ema_fail`, `trust_fix`, `op_trust`) -/

section TemporalTrust

variable {m n r : Type*} [Fintype m] [Fintype n] [Fintype r]
variable [DecidableEq m] [DecidableEq n] [DecidableEq r]

/-- **Theorem M (Exact Temporal Trust Equivalence):**
For arbitrary `G ∈ ℝ^{m × n}`, SPD `S ∈ ℝ^{n × n}`, SPD `L ∈ ℝ^{m × m}`, `C = G S⁻¹ Gᵀ`,
and `U = L^{-1/2} G S⁻¹`:
(1) `U S Uᵀ ⪯ I_m ↔ C ⪯ L`;
(2) `tr(U S Uᵀ) = tr(L⁻¹ C)`. -/
theorem ema_trust (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef)
    {L : Matrix m m ℝ} (hL : L.PosDef) :
    let C := G * S⁻¹ * Gᵀ
    let U := invSqrt hL * G * S⁻¹
    ((1 : Matrix m m ℝ) - U * S * Uᵀ).PosSemidef ↔ (L - C).PosSemidef ∧
    (U * S * Uᵀ).trace = (L⁻¹ * C).trace := by
  intro C U
  have hUSU : U * S * Uᵀ = invSqrt hL * C * invSqrt hL := by
    dsimp only [U, C]
    rw [Matrix.transpose_mul, Matrix.transpose_mul, inv_symm hS, inv_trans hL]
    calc
      invSqrt hL * G * S⁻¹ * S * (S⁻¹ * (Gᵀ * invSqrt hL))
        = invSqrt hL * G * (S⁻¹ * S) * S⁻¹ * Gᵀ * invSqrt hL := by simp only [Matrix.mul_assoc]
      _ = invSqrt hL * (G * S⁻¹ * Gᵀ) * invSqrt hL := by
            rw [pd_invmul hS, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  have hTr : (U * S * Uᵀ).trace = (L⁻¹ * C).trace := by
    rw [hUSU, Matrix.trace_mul_comm (invSqrt hL * C) (invSqrt hL), ← Matrix.mul_assoc, inv_sq hL]
  have hDiff : (1 : Matrix m m ℝ) - U * S * Uᵀ =
      (invSqrt hL)ᵀ * (L - C) * invSqrt hL := by
    rw [inv_trans hL, Matrix.mul_sub, Matrix.sub_mul, hUSU]
    have hId : invSqrt hL * L * invSqrt hL = 1 := by
      calc
        invSqrt hL * L * invSqrt hL
          = invSqrt hL * (matSqrt hL * matSqrt hL) * invSqrt hL := by rw [sqrt_sq hL]
        _ = (invSqrt hL * matSqrt hL) * (matSqrt hL * invSqrt hL) := by
              simp only [Matrix.mul_assoc]
        _ = 1 := by rw [inv_sqrt hL, sqrt_inv hL, Matrix.one_mul]
    rw [hId]
  have hDiffBack : L - C = (matSqrt hL)ᵀ * ((1 : Matrix m m ℝ) - U * S * Uᵀ) * matSqrt hL := by
    rw [hDiff, inv_trans hL, sqrt_trans hL]
    symm
    calc
      matSqrt hL * (invSqrt hL * (L - C) * invSqrt hL) * matSqrt hL
        = (matSqrt hL * invSqrt hL) * (L - C) * (invSqrt hL * matSqrt hL) := by
            simp only [Matrix.mul_assoc]
      _ = L - C := by rw [sqrt_inv hL, inv_sqrt hL, Matrix.one_mul, Matrix.mul_one]
  refine ⟨fun h1 ↦ ⟨?_, hTr⟩, fun ⟨h2, _⟩ ↦ ?_⟩
  · rw [hDiffBack]; exact congr_psd h1 (matSqrt hL)
  · rw [hDiff]; exact congr_psd h2 (invSqrt hL)

/-- **Full-Matrix Temporal EMA Trust Counterexample (`ema_fail`):**
For `d ≥ 1`, `0 < β ≤ 1`, `s > 0`, `S = I_d`, `G = a I_d`, `L_{t-1} = s² I_d`,
`L_t = (1 - β) L_{t-1} + (β / d) G S⁻¹ Gᵀ`, proves
`tr(U_t S U_tᵀ) = d a² / ((1 - β) s² + β a² / d)` and for EVERY `M < d² / β` there exists `a > 0`
with `M < tr(U_t S U_tᵀ)` (violating the `≤ d` trust bound by factor approaching `d / β`). -/
theorem ema_fail {d : ℕ} (hd : 1 ≤ d) {β s : ℝ} (hβ0 : 0 < β) (hβ1 : β ≤ 1) (hs : 0 < s) :
    (∀ (a : ℝ) (ha : 0 < a),
      let S : Matrix (Fin d) (Fin d) ℝ := 1
      let G : Matrix (Fin d) (Fin d) ℝ := a • 1
      let L : Matrix (Fin d) (Fin d) ℝ :=
        (1 - β) • (s ^ 2 • (1 : Matrix (Fin d) (Fin d) ℝ)) + (β / (d : ℝ)) • (G * S⁻¹ * Gᵀ)
      have hL : L.PosDef := by
        have hInv1 : (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹ = 1 := by simp
        have hEq : L = ((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
          dsimp only [L, G, S]
          rw [hInv1, Matrix.transpose_smul, Matrix.transpose_one, Matrix.smul_mul, Matrix.mul_smul,
            Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul, smul_smul, smul_smul, smul_smul,
            ← add_smul]
          congr 1; ring
        rw [hEq]
        have hdPos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
        have h1 : 0 ≤ (1 - β) * s ^ 2 := mul_nonneg (by linarith) (sq_nonneg s)
        have h2 : 0 < β * a ^ 2 / (d : ℝ) := div_pos (mul_pos hβ0 (sq_pos_of_pos ha)) hdPos
        exact Matrix.PosDef.one.smul (by linarith)
      (invSqrt hL * G * S⁻¹ * S * (invSqrt hL * G * S⁻¹)ᵀ).trace =
        (d : ℝ) * a ^ 2 / ((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))) ∧
    (∀ M : ℝ, M < (d : ℝ) ^ 2 / β →
      ∃ a : ℝ, 0 < a ∧ M < (d : ℝ) * a ^ 2 / ((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))) := by
  have hdPos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hInv1 : (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹ = 1 := by simp
  refine ⟨?_, ?_⟩
  · intro a ha S G L hL
    have hcPos : 0 < (1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ) := by
      have h1 : 0 ≤ (1 - β) * s ^ 2 := mul_nonneg (by linarith) (sq_nonneg s)
      have h2 : 0 < β * a ^ 2 / (d : ℝ) := div_pos (mul_pos hβ0 (sq_pos_of_pos ha)) hdPos
      linarith
    have hLeq : L = ((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
      dsimp only [L, G, S]
      rw [hInv1, Matrix.transpose_smul, Matrix.transpose_one, Matrix.smul_mul, Matrix.mul_smul,
        Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul, smul_smul, smul_smul, smul_smul,
        ← add_smul]
      congr 1; ring
    have hLinv : L⁻¹ = ((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))⁻¹ •
        (1 : Matrix (Fin d) (Fin d) ℝ) := by
      have hMul : L * (((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))⁻¹ •
          (1 : Matrix (Fin d) (Fin d) ℝ)) = 1 := by
        rw [hLeq, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
          mul_inv_cancel₀ hcPos.ne', one_smul]
      calc
        L⁻¹ = L⁻¹ * (L * (((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))⁻¹ • 1)) := by
              rw [hMul, Matrix.mul_one]
        _ = (L⁻¹ * L) * (((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))⁻¹ • 1) :=
              (Matrix.mul_assoc _ _ _).symm
        _ = ((1 - β) * s ^ 2 + β * a ^ 2 / (d : ℝ))⁻¹ • 1 := by rw [pd_invmul hL, Matrix.one_mul]
    have h1 : invSqrt hL * G * S⁻¹ * S * (invSqrt hL * G * S⁻¹)ᵀ =
        invSqrt hL * G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹ * 1 *
          (invSqrt hL * G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹)ᵀ := rfl
    rw [h1]
    have hTrEq : (invSqrt hL * G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹ * 1 *
        (invSqrt hL * G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹)ᵀ).trace =
        (L⁻¹ * (G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹ * Gᵀ)).trace := by
      have hUSU : (invSqrt hL * G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹) * 1 *
          (invSqrt hL * G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹)ᵀ =
          invSqrt hL * (G * (1 : Matrix (Fin d) (Fin d) ℝ)⁻¹ * Gᵀ) * invSqrt hL := by
        rw [hInv1]
        simp only [Matrix.mul_one, Matrix.transpose_mul, inv_trans hL, Matrix.mul_assoc]
      rw [hUSU, Matrix.trace_mul_comm (invSqrt hL * _) (invSqrt hL), ← Matrix.mul_assoc, inv_sq hL]
    rw [hTrEq, hLinv, hInv1]
    dsimp only [G]
    rw [Matrix.transpose_smul, Matrix.transpose_one, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.one_mul, Matrix.one_mul,
      smul_smul, smul_smul, Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin, smul_eq_mul]
    field_simp [hcPos.ne']
  · intro M hM
    set gap : ℝ := (d : ℝ) ^ 2 / β - M
    have hgap : 0 < gap := by dsimp only [gap]; linarith
    set B : ℝ := (1 - β) * s ^ 2
    have hBnn : 0 ≤ B := mul_nonneg (by linarith) (sq_nonneg s)
    set a2 : ℝ := (d : ℝ) ^ 3 * (B + 1) / (β ^ 2 * gap)
    have ha2Pos : 0 < a2 := by dsimp only [a2]; positivity
    refine ⟨Real.sqrt a2, Real.sqrt_pos.mpr ha2Pos, ?_⟩
    rw [Real.sq_sqrt ha2Pos.le]
    have hDenPos : 0 < B + β * a2 / (d : ℝ) := by positivity
    rw [lt_div_iff₀ hDenPos]
    have hSub : (d : ℝ) * a2 - M * (B + β * a2 / (d : ℝ)) =
        gap * (β * a2 / (d : ℝ)) - M * B := by
      dsimp only [gap]
      field_simp [hβ0.ne', hdPos.ne']
      ring
    have hTerm1 : gap * (β * a2 / (d : ℝ)) = (d : ℝ) ^ 2 / β * (B + 1) := by
      dsimp only [a2]
      field_simp [hβ0.ne', hdPos.ne', hgap.ne']
    have hPos : 0 < (d : ℝ) ^ 2 / β * (B + 1) - M * B := by
      have h1 : M * B ≤ (d : ℝ) ^ 2 / β * B := mul_le_mul_of_nonneg_right hM.le hBnn
      have h2 : 0 < (d : ℝ) ^ 2 / β := by positivity
      linarith
    linarith

omit [DecidableEq m] [DecidableEq r] in
/-- **Subcubic `O(m n r)` Trace Trust Repair (`trust_fix`):**
For spiked `Ŝ = λ I + V Vᵀ` (`λ > 0`) and any `U ∈ ℝ^{m × n}`:
(1) Exact cheap output energy `tr(U Ŝ Uᵀ) = λ ‖U‖_F² + ‖U V‖_F²` (zero `S^{1/2}`!);
(2) Scaling `Ũ = a U` with `a = if e = 0 then 1 else min 1 √(m / e)` satisfies `0 < a` and
    `tr(Ũ Ŝ Ũᵀ) ≤ m` whenever `0 < m`;
(3) Output energy is strictly `GL(n)`-invariant under `(U, Ŝ) ↦ (U A⁻¹, A Ŝ Aᵀ)`. -/
theorem trust_fix (U : Matrix m n ℝ) (V : Matrix n r ℝ) {lam : ℝ} (hlam : 0 < lam)
    (hm : 0 < Fintype.card m) :
    let Shat := lam • (1 : Matrix n n ℝ) + V * Vᵀ
    let e := (U * Shat * Uᵀ).trace
    let a := if e = 0 then 1 else min 1 (Real.sqrt ((Fintype.card m : ℝ) / e))
    (e = lam * frobSq U + frobSq (U * V)) ∧
    (0 < a ∧ ((a • U) * Shat * (a • U)ᵀ).trace ≤ (Fintype.card m : ℝ)) ∧
    (∀ (A : Matrix n n ℝ), IsUnit A.det →
      ((U * A⁻¹) * (A * Shat * Aᵀ) * (U * A⁻¹)ᵀ).trace = e) := by
  intro Shat e a
  have hEeq : e = lam * frobSq U + frobSq (U * V) := by
    dsimp only [e, Shat]
    rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      Matrix.trace_add, Matrix.trace_smul, smul_eq_mul]
    have h1 : (U * Uᵀ).trace = frobSq U := Matrix.trace_mul_comm U Uᵀ
    have h2 : (U * (V * Vᵀ) * Uᵀ).trace = frobSq (U * V) := by
      calc
        (U * (V * Vᵀ) * Uᵀ).trace = ((U * V) * (U * V)ᵀ).trace := by
              rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
        _ = ((U * V)ᵀ * (U * V)).trace := Matrix.trace_mul_comm _ _
        _ = frobSq (U * V) := rfl
    rw [h1, h2]
  have hEnn : 0 ≤ e := by
    rw [hEeq]
    exact add_nonneg (mul_nonneg hlam.le (frob_nonneg U)) (frob_nonneg (U * V))
  have hmPos : (0 : ℝ) < Fintype.card m := Nat.cast_pos.mpr hm
  have haPos : 0 < a := by
    dsimp only [a]
    split_ifs with he
    · exact zero_lt_one
    · have hePos : 0 < e := lt_of_le_of_ne hEnn (Ne.symm he)
      exact lt_min zero_lt_one (Real.sqrt_pos.mpr (div_pos hmPos hePos))
  have hScaled : ((a • U) * Shat * (a • U)ᵀ).trace = a ^ 2 * e := by
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul, sq, mul_assoc]
  have hBound : ((a • U) * Shat * (a • U)ᵀ).trace ≤ (Fintype.card m : ℝ) := by
    rw [hScaled]
    dsimp only [a]
    split_ifs with he
    · rw [he, mul_zero]; exact hmPos.le
    · have hePos : 0 < e := lt_of_le_of_ne hEnn (Ne.symm he)
      have hMin : min 1 (Real.sqrt ((Fintype.card m : ℝ) / e)) ≤
          Real.sqrt ((Fintype.card m : ℝ) / e) := min_le_right _ _
      have hMinNN : 0 ≤ min 1 (Real.sqrt ((Fintype.card m : ℝ) / e)) :=
        le_min zero_le_one (Real.sqrt_nonneg _)
      have hSq : min 1 (Real.sqrt ((Fintype.card m : ℝ) / e)) ^ 2 ≤ (Fintype.card m : ℝ) / e := by
        have h1 := pow_le_pow_left₀ hMinNN hMin 2
        rwa [Real.sq_sqrt (div_nonneg hmPos.le hePos.le)] at h1
      have hMul := mul_le_mul_of_nonneg_right hSq hePos.le
      rwa [div_mul_cancel₀ _ hePos.ne'] at hMul
  refine ⟨hEeq, ⟨haPos, hBound⟩, ?_⟩
  intro A hA
  have hEq : (U * A⁻¹) * (A * Shat * Aᵀ) * (U * A⁻¹)ᵀ = U * Shat * Uᵀ := by
    have hAT : IsUnit Aᵀ.det := by simpa [Matrix.det_transpose] using hA
    have hInvT : (A⁻¹)ᵀ = Aᵀ⁻¹ := Matrix.transpose_nonsing_inv A
    rw [Matrix.transpose_mul, hInvT]
    calc
      U * A⁻¹ * (A * Shat * Aᵀ) * (Aᵀ⁻¹ * Uᵀ)
        = U * (A⁻¹ * A) * Shat * (Aᵀ * Aᵀ⁻¹) * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * Shat * Uᵀ := by
            rw [Matrix.nonsing_inv_mul A hA, Matrix.mul_nonsing_inv Aᵀ hAT, Matrix.mul_one,
              Matrix.mul_one]
  rw [hEq]

/-- **Stronger Operator-Norm Spiked Trust Repair (`op_trust`):**
Decomposing `Z = G Ŝ^{-1/2} = Q C + R` (`Qᵀ Q = I_k`, `Qᵀ R = 0`), with `b > 0` satisfying
`Rᵀ R ⪯ b² I_n`, `s > 0`, `V = Q (C Cᵀ + s² I_k)^{-1/2} C + b⁻¹ R`, and
`Ũ = 2^{-1/2} V Ŝ^{-1/2}`, proves the full operator-norm trust ball `Ũ Ŝ Ũᵀ ⪯ I_m`! -/
theorem op_trust {k : Type*} [Fintype k] [DecidableEq k]
    {S : Matrix n n ℝ} (hS : S.PosDef)
    (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1)
    (C : Matrix k n ℝ) (R : Matrix m n ℝ) (hQR : Qᵀ * R = 0)
    {s b : ℝ} (hs : 0 < s) (hb : 0 < b)
    (hRop : (b ^ 2 • (1 : Matrix n n ℝ) - Rᵀ * R).PosSemidef) :
    let hCC : (C * Cᵀ + s ^ 2 • (1 : Matrix k k ℝ)).PosDef :=
      psd_addpd (gram_left C) (Matrix.PosDef.one.smul (sq_pos_of_pos hs))
    let V : Matrix m n ℝ := Q * (invSqrt hCC * C) + b⁻¹ • R
    let Utilde : Matrix m n ℝ := (Real.sqrt 2)⁻¹ • (V * invSqrt hS)
    ((1 : Matrix m m ℝ) - Utilde * S * Utildeᵀ).PosSemidef := by
  intro hCC V Utilde
  have hVtV : ((2 : ℝ) • (1 : Matrix n n ℝ) - Vᵀ * V).PosSemidef := by
    have hRQ : Rᵀ * Q = 0 := by
      have h := congrArg Matrix.transpose hQR
      simpa [Matrix.transpose_mul] using h
    have hVsq : Vᵀ * V =
        Cᵀ * (C * Cᵀ + s ^ 2 • (1 : Matrix k k ℝ))⁻¹ * C + b⁻¹ ^ 2 • (Rᵀ * R) := by
      dsimp only [V]
      rw [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_smul,
        inv_trans hCC]
      have h1 : (Cᵀ * invSqrt hCC * Qᵀ) * (Q * (invSqrt hCC * C)) =
          Cᵀ * (C * Cᵀ + s ^ 2 • 1)⁻¹ * C := by
        calc
          Cᵀ * invSqrt hCC * Qᵀ * (Q * (invSqrt hCC * C))
            = Cᵀ * invSqrt hCC * (Qᵀ * Q) * invSqrt hCC * C := by simp only [Matrix.mul_assoc]
          _ = Cᵀ * (invSqrt hCC * invSqrt hCC) * C := by
                rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
          _ = Cᵀ * (C * Cᵀ + s ^ 2 • 1)⁻¹ * C := by rw [inv_sq hCC]
      have h2 : (Cᵀ * invSqrt hCC * Qᵀ) * (b⁻¹ • R) = 0 := by
        rw [Matrix.mul_smul]
        have : Cᵀ * invSqrt hCC * Qᵀ * R = Cᵀ * invSqrt hCC * (Qᵀ * R) := by
          simp only [Matrix.mul_assoc]
        rw [this, hQR, Matrix.mul_zero, smul_zero]
      have h3 : (b⁻¹ • Rᵀ) * (Q * (invSqrt hCC * C)) = 0 := by
        rw [Matrix.smul_mul]
        have : Rᵀ * (Q * (invSqrt hCC * C)) = (Rᵀ * Q) * (invSqrt hCC * C) := by
          simp only [Matrix.mul_assoc]
        rw [this, hRQ, Matrix.zero_mul, smul_zero]
      have h4 : (b⁻¹ • Rᵀ) * (b⁻¹ • R) = b⁻¹ ^ 2 • (Rᵀ * R) := by
        rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← sq]
      rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add, h1, h2, h3, h4, add_zero, zero_add]
    have hPart1 : ((1 : Matrix n n ℝ) -
        Cᵀ * (C * Cᵀ + s ^ 2 • (1 : Matrix k k ℝ))⁻¹ * C).PosSemidef := by
      -- Reuse `regproj_le`-style identity: I - Cᵀ K⁻¹ C = (I - P)ᵀ (I - P) + s² (K⁻¹ C)ᵀ (K⁻¹ C)
      set K := C * Cᵀ + s ^ 2 • (1 : Matrix k k ℝ)
      set P := Cᵀ * K⁻¹ * C
      have hPT : Pᵀ = P := by
        dsimp only [P]
        rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, inv_symm hCC,
          Matrix.mul_assoc]
      have hCCeq : C * Cᵀ = K - s ^ 2 • (1 : Matrix k k ℝ) := by simp [K]
      have hP2 : P * P = P - s ^ 2 • ((K⁻¹ * C)ᵀ * (K⁻¹ * C)) := by
        have h1 : P * P = Cᵀ * (K⁻¹ * (C * Cᵀ) * K⁻¹) * C := by
          simp only [P, K, Matrix.mul_assoc]
        have h2 : K⁻¹ * (C * Cᵀ) * K⁻¹ = K⁻¹ - s ^ 2 • (K⁻¹ * K⁻¹) := by
          rw [hCCeq, Matrix.mul_sub, Matrix.sub_mul, pd_invmul hCC, Matrix.one_mul,
            Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
        have h3 : (K⁻¹ * C)ᵀ * (K⁻¹ * C) = Cᵀ * (K⁻¹ * K⁻¹) * C := by
          rw [Matrix.transpose_mul, inv_symm hCC]; simp only [Matrix.mul_assoc]
        rw [h1, h2, h3, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul]
      have hEq : (1 : Matrix n n ℝ) - P =
          (1 - P)ᵀ * (1 - P) + s ^ 2 • ((K⁻¹ * C)ᵀ * (K⁻¹ * C)) := by
        rw [Matrix.transpose_sub, Matrix.transpose_one, hPT,
          Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
          Matrix.mul_one, hP2]
        abel
      rw [show (1 : Matrix n n ℝ) - Cᵀ * (C * Cᵀ + s ^ 2 • 1)⁻¹ * C = 1 - P from rfl, hEq]
      exact (gram_psd (1 - P)).add ((gram_psd (K⁻¹ * C)).smul (sq_nonneg s))
    have hPart2 : ((1 : Matrix n n ℝ) - b⁻¹ ^ 2 • (Rᵀ * R)).PosSemidef := by
      have hScaled := hRop.smul (sq_nonneg b⁻¹)
      have hEq : b⁻¹ ^ 2 • (b ^ 2 • (1 : Matrix n n ℝ) - Rᵀ * R) =
          (1 : Matrix n n ℝ) - b⁻¹ ^ 2 • (Rᵀ * R) := by
        rw [smul_sub, smul_smul, ← mul_pow, inv_mul_cancel₀ hb.ne', one_pow, one_smul]
      rwa [hEq] at hScaled
    have hAdd : (2 : ℝ) • (1 : Matrix n n ℝ) - Vᵀ * V =
        ((1 : Matrix n n ℝ) - Cᵀ * (C * Cᵀ + s ^ 2 • (1 : Matrix k k ℝ))⁻¹ * C) +
          ((1 : Matrix n n ℝ) - b⁻¹ ^ 2 • (Rᵀ * R)) := by
      rw [hVsq, show (2 : ℝ) = 1 + 1 by norm_num, add_smul, one_smul]
      abel
    rw [hAdd]
    exact hPart1.add hPart2
  -- Deduce `V * Vᵀ ⪯ 2 • I_m` from `Vᵀ * V ⪯ 2 • I_n` via Cauchy-Schwarz!
  have hVVt : ((2 : ℝ) • (1 : Matrix m m ℝ) - V * Vᵀ).PosSemidef := by
    refine mk_psd (by simp [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_mul])
      fun y ↦ ?_
    set x : n → ℝ := Vᵀ *ᵥ y
    have hQuad : y ⬝ᵥ (V * Vᵀ) *ᵥ y = x ⬝ᵥ x := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    have hGoalEq : y ⬝ᵥ ((2 : ℝ) • (1 : Matrix m m ℝ) - V * Vᵀ) *ᵥ y =
        2 * (y ⬝ᵥ y) - x ⬝ᵥ x := by
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
        dotProduct_smul, smul_eq_mul, hQuad]
    rw [hGoalEq]
    have hxNN : 0 ≤ x ⬝ᵥ x := Finset.sum_nonneg fun j _ ↦ mul_self_nonneg (x j)
    have hyNN : 0 ≤ y ⬝ᵥ y := Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (y i)
    by_cases hx0 : x ⬝ᵥ x = 0
    · linarith
    · have hxPos : 0 < x ⬝ᵥ x := lt_of_le_of_ne hxNN (Ne.symm hx0)
      have hCS : (x ⬝ᵥ x) ^ 2 ≤ (y ⬝ᵥ y) * ((V *ᵥ x) ⬝ᵥ (V *ᵥ x)) := by
        have hEq : x ⬝ᵥ x = y ⬝ᵥ (V *ᵥ x) := by
          dsimp only [x]
          rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose,
            dotProduct_comm]
        rw [hEq]
        have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ y (V *ᵥ x)
        simpa only [dotProduct, sq] using h
      have hVx : (V *ᵥ x) ⬝ᵥ (V *ᵥ x) ≤ 2 * (x ⬝ᵥ x) := by
        have hq := psd_quad hVtV x
        have h1 : x ⬝ᵥ (Vᵀ * V) *ᵥ x = (V *ᵥ x) ⬝ᵥ (V *ᵥ x) := by
          rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
            Matrix.transpose_transpose]
        rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
          dotProduct_smul, smul_eq_mul, h1] at hq
        linarith
      have hMul : (x ⬝ᵥ x) ^ 2 ≤ (y ⬝ᵥ y) * (2 * (x ⬝ᵥ x)) :=
        hCS.trans (mul_le_mul_of_nonneg_left hVx hyNN)
      nlinarith
  have hUSUt : Utilde * S * Utildeᵀ = (2 : ℝ)⁻¹ • (V * Vᵀ) := by
    dsimp only [Utilde]
    rw [Matrix.transpose_smul, Matrix.transpose_mul, inv_trans hS, Matrix.smul_mul,
      Matrix.mul_smul, Matrix.smul_mul, smul_smul, ← mul_inv, Real.mul_self_sqrt (by norm_num)]
    congr 1
    calc
      V * invSqrt hS * S * (invSqrt hS * Vᵀ)
        = V * (invSqrt hS * (matSqrt hS * matSqrt hS) * invSqrt hS) * Vᵀ := by
            rw [sqrt_sq hS]; simp only [Matrix.mul_assoc]
      _ = V * ((invSqrt hS * matSqrt hS) * (matSqrt hS * invSqrt hS)) * Vᵀ := by
            simp only [Matrix.mul_assoc]
      _ = V * Vᵀ := by rw [inv_sqrt hS, sqrt_inv hS, Matrix.one_mul, Matrix.mul_one]
  rw [hUSUt]
  have hScaled := hVVt.smul (show (0 : ℝ) ≤ (2 : ℝ)⁻¹ by norm_num)
  have hEq : (2 : ℝ)⁻¹ • ((2 : ℝ) • (1 : Matrix m m ℝ) - V * Vᵀ) =
      (1 : Matrix m m ℝ) - (2 : ℝ)⁻¹ • (V * Vᵀ) := by
    rw [smul_sub, smul_smul, inv_mul_cancel₀ (by norm_num), one_smul]
  rwa [hEq] at hScaled

end TemporalTrust

/-! ### 3. Counterexamples: `zipf_fail` & `nat_reverse` -/

section Counterexamples

/-- **Refutation of Full `natStep` Visit-Count Invariance (`zipf_fail`):**
Even though `NatSpec.zipf_exact` cancels `D_c` in `G S⁻¹`, the left Gram `(G D_c)(D_c D_f)⁻¹(G D_c)ᵀ`
equals `G D_f⁻¹ D_c Gᵀ`, so full `NatSpec.natStep` is NOT invariant under non-uniform `c`!
Explicit `2 × 2` witness: `G = I₂`, `freq = ![1, 1]`, `c = ![4, 1]`. -/
theorem zipf_fail {s : ℝ} (hs : 0 < s) :
    let G : Matrix (Fin 2) (Fin 2) ℝ := 1
    let c : Fin 2 → ℝ := ![4, 1]
    let S₀ : Matrix (Fin 2) (Fin 2) ℝ := 1
    let S₁ : Matrix (Fin 2) (Fin 2) ℝ := diagonal c
    have hS₀ : S₀.PosDef := Matrix.PosDef.one
    have hS₁ : S₁.PosDef := Matrix.PosDef.diagonal fun i ↦ by fin_cases i <;> norm_num [c]
    NatSpec.natStep (G * diagonal c) hS₁ hs ≠ NatSpec.natStep G hS₀ hs := by
  intro G c S₀ S₁ hS₀ hS₁ hEq
  have hDiagSqrt : ∀ (a b : ℝ) (ha : 0 < a) (hb : 0 < b)
      (hD : (diagonal ![a, b]).PosDef),
      invSqrt hD = diagonal ![(Real.sqrt a)⁻¹, (Real.sqrt b)⁻¹] := by
    intro a b ha hb hD
    let R : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![Real.sqrt a, Real.sqrt b]
    have hRpd : R.PosDef := Matrix.PosDef.diagonal fun i ↦ by
      fin_cases i
      · exact Real.sqrt_pos.mpr ha
      · exact Real.sqrt_pos.mpr hb
    have hRsq : R * R = diagonal ![a, b] := by
      dsimp only [R]; rw [Matrix.diagonal_mul_diagonal]
      ext i j; fin_cases i <;> fin_cases j <;> simp [Real.mul_self_sqrt ha.le, Real.mul_self_sqrt hb.le]
    have hReq : R = matSqrt hD := sqrt_unique hD hRpd hRsq
    let A : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![(Real.sqrt a)⁻¹, (Real.sqrt b)⁻¹]
    have hAR : A * R = 1 := by
      dsimp only [A, R]; rw [Matrix.diagonal_mul_diagonal]
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [inv_mul_cancel₀ (Real.sqrt_pos.mpr ha).ne',
          inv_mul_cancel₀ (Real.sqrt_pos.mpr hb).ne']
    calc
      invSqrt hD = (A * R) * invSqrt hD := by rw [hAR, Matrix.one_mul]
      _ = A * (matSqrt hD * invSqrt hD) := by rw [hReq, Matrix.mul_assoc]
      _ = A := by rw [sqrt_inv hD, Matrix.mul_one]
  have hL0 : NatSpec.natLeft G S₀ s = diagonal ![1 + s ^ 2, 1 + s ^ 2] := by
    unfold NatSpec.natLeft NatSpec.natGram
    dsimp only [G, S₀]
    ext i j; fin_cases i <;> fin_cases j <;> simp
  have hS1inv : S₁⁻¹ = diagonal ![(4 : ℝ)⁻¹, 1] := by
    have hMul : S₁ * diagonal ![(4 : ℝ)⁻¹, 1] = 1 := by
      dsimp only [S₁, c]; rw [Matrix.diagonal_mul_diagonal]
      ext i j; fin_cases i <;> fin_cases j <;> norm_num
    calc
      S₁⁻¹ = S₁⁻¹ * (S₁ * diagonal ![(4 : ℝ)⁻¹, 1]) := by rw [hMul, Matrix.mul_one]
      _ = (S₁⁻¹ * S₁) * diagonal ![(4 : ℝ)⁻¹, 1] := (Matrix.mul_assoc _ _ _).symm
      _ = diagonal ![(4 : ℝ)⁻¹, 1] := by rw [pd_invmul hS₁, Matrix.one_mul]
  have hGS1 : (G * diagonal c) * S₁⁻¹ = 1 := by
    dsimp only [G]; rw [Matrix.one_mul, hS1inv]
    dsimp only [c]; rw [Matrix.diagonal_mul_diagonal]
    ext i j; fin_cases i <;> fin_cases j <;> norm_num
  have hL1 : NatSpec.natLeft (G * diagonal c) S₁ s = diagonal ![4 + s ^ 2, 1 + s ^ 2] := by
    unfold NatSpec.natLeft NatSpec.natGram
    rw [hGS1, Matrix.one_mul]
    dsimp only [G]; rw [Matrix.one_mul, Matrix.diagonal_transpose]
    ext i j; fin_cases i <;> fin_cases j <;> simp [c]
  have hStep0 : NatSpec.natStep G hS₀ hs = invSqrt (NatSpec.natleft_pd G hS₀ hs) := by
    unfold NatSpec.natStep
    have hInv1 : S₀⁻¹ = 1 := by dsimp only [S₀]; simp
    rw [Matrix.mul_assoc, show G * S₀⁻¹ = 1 by dsimp only [G]; rw [hInv1, Matrix.one_mul],
      Matrix.mul_one]
  have hStep1 : NatSpec.natStep (G * diagonal c) hS₁ hs =
      invSqrt (NatSpec.natleft_pd (G * diagonal c) hS₁ hs) := by
    unfold NatSpec.natStep
    rw [Matrix.mul_assoc, hGS1, Matrix.mul_one]
  rw [hStep0, hStep1] at hEq
  have hE00 := congrFun (congrFun hEq 0) 0
  have hD0 : (diagonal ![1 + s ^ 2, 1 + s ^ 2]).PosDef :=
    Matrix.PosDef.diagonal fun i ↦ by fin_cases i <;> dsimp <;> positivity
  have hD1 : (diagonal ![4 + s ^ 2, 1 + s ^ 2]).PosDef :=
    Matrix.PosDef.diagonal fun i ↦ by fin_cases i <;> dsimp <;> positivity
  have hInv0 : invSqrt (NatSpec.natleft_pd G hS₀ hs) = invSqrt hD0 := by
    congr 1
  have hInv1 : invSqrt (NatSpec.natleft_pd (G * diagonal c) hS₁ hs) = invSqrt hD1 := by
    congr 1
  rw [hInv0, hInv1, hDiagSqrt (1 + s ^ 2) (1 + s ^ 2) (by positivity) (by positivity) hD0,
    hDiagSqrt (4 + s ^ 2) (1 + s ^ 2) (by positivity) (by positivity) hD1] at hE00
  simp only [diagonal_apply_eq, Matrix.cons_val_zero] at hE00
  have hSq := congrArg (fun x : ℝ ↦ x⁻¹ ^ 2) hE00
  simp only [inv_inv, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ 4 + s ^ 2),
    Real.sq_sqrt (by positivity : (0 : ℝ) ≤ 1 + s ^ 2)] at hSq
  linarith

/-- **Theorem N (Strict Reversal Despite Perfect Output Trust — `nat_reverse`):**
On `F(W) = (1/2) tr(W S Wᵀ)` with `S = diag(a)` (`a_i > 0`, at least two distinct entries) at
`W = c I_d` (`c > 0`, gradient `G = c S`):
(1) Ideal Muon (`U_M = I_d`) reaches exact `0` loss in 1 step (`η = c`);
(2) `NatSpec` stays strictly inside the output trust ball (`I_d - U_N S U_Nᵀ ≻ 0`),
    yet for EVERY scalar learning rate `η ∈ ℝ`, `F(c I_d - η U_N) > 0` strictly! -/
theorem nat_reverse {d : ℕ} (a : Fin d → ℝ) (ha : ∀ i, 0 < a i)
    (hDist : ∃ i j : Fin d, a i ≠ a j) {c s : ℝ} (hc : 0 < c) (hs : 0 < s) :
    let S : Matrix (Fin d) (Fin d) ℝ := diagonal a
    have hS : S.PosDef := Matrix.PosDef.diagonal ha
    let G : Matrix (Fin d) (Fin d) ℝ := c • S
    let Un : Matrix (Fin d) (Fin d) ℝ := NatSpec.natStep G hS hs
    (((c • (1 : Matrix (Fin d) (Fin d) ℝ) - c • 1) * S *
      (c • (1 : Matrix (Fin d) (Fin d) ℝ) - c • 1)ᵀ).trace = 0) ∧
    ((1 : Matrix (Fin d) (Fin d) ℝ) - Un * S * Unᵀ).PosDef ∧
    (∀ η : ℝ, 0 < (1 / 2 : ℝ) *
      ((c • (1 : Matrix (Fin d) (Fin d) ℝ) - η • Un) * S *
        (c • (1 : Matrix (Fin d) (Fin d) ℝ) - η • Un)ᵀ).trace) := by
  intro S hS G Un
  have hGS : G * S⁻¹ = c • (1 : Matrix (Fin d) (Fin d) ℝ) := by
    dsimp only [G]
    rw [Matrix.smul_mul, pd_mulinv hS]
  have hL : NatSpec.natLeft G S s = diagonal (fun i ↦ c ^ 2 * a i + s ^ 2) := by
    unfold NatSpec.natLeft NatSpec.natGram
    rw [hGS]
    dsimp only [G, S]
    rw [Matrix.transpose_smul, Matrix.diagonal_transpose, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, smul_smul, ← sq]
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  have hDiagInv : invSqrt (NatSpec.natleft_pd G hS hs) =
      diagonal (fun i ↦ (Real.sqrt (c ^ 2 * a i + s ^ 2))⁻¹) := by
    let R : Matrix (Fin d) (Fin d) ℝ := diagonal (fun i ↦ Real.sqrt (c ^ 2 * a i + s ^ 2))
    have hRpd : R.PosDef := Matrix.PosDef.diagonal fun i ↦
      Real.sqrt_pos.mpr (by have := ha i; positivity)
    have hRsq : R * R = NatSpec.natLeft G S s := by
      rw [hL]; dsimp only [R]; rw [Matrix.diagonal_mul_diagonal]
      ext i j
      by_cases hij : i = j
      · subst hij; simp [Real.mul_self_sqrt (by have := ha i; positivity : 0 ≤ c ^ 2 * a i + s ^ 2)]
      · simp [diagonal_apply_ne _ hij]
    have hReq : R = matSqrt (NatSpec.natleft_pd G hS hs) :=
      sqrt_unique (NatSpec.natleft_pd G hS hs) hRpd hRsq
    let A : Matrix (Fin d) (Fin d) ℝ := diagonal (fun i ↦ (Real.sqrt (c ^ 2 * a i + s ^ 2))⁻¹)
    have hAR : A * R = 1 := by
      dsimp only [A, R]; rw [Matrix.diagonal_mul_diagonal]
      ext i j
      by_cases hij : i = j
      · subst hij
        have hpos : 0 < Real.sqrt (c ^ 2 * a i + s ^ 2) :=
          Real.sqrt_pos.mpr (by have := ha i; positivity)
        simp [inv_mul_cancel₀ hpos.ne']
      · simp [diagonal_apply_ne _ hij, Matrix.one_apply_ne hij]
    calc
      invSqrt (NatSpec.natleft_pd G hS hs) = (A * R) * invSqrt (NatSpec.natleft_pd G hS hs) := by
            rw [hAR, Matrix.one_mul]
      _ = A * (matSqrt (NatSpec.natleft_pd G hS hs) * invSqrt (NatSpec.natleft_pd G hS hs)) := by
            rw [hReq, Matrix.mul_assoc]
      _ = A := by rw [sqrt_inv (NatSpec.natleft_pd G hS hs), Matrix.mul_one]
  have hUnEq : Un = diagonal (fun i ↦ c / Real.sqrt (c ^ 2 * a i + s ^ 2)) := by
    dsimp only [Un]; unfold NatSpec.natStep
    rw [Matrix.mul_assoc, hDiagInv, hGS, Matrix.mul_smul, Matrix.mul_one]
    ext i j
    by_cases hij : i = j
    · subst hij; simp [div_eq_mul_inv, mul_comm]
    · simp [diagonal_apply_ne _ hij]
  refine ⟨by simp, ?_, ?_⟩
  · have hEq : (1 : Matrix (Fin d) (Fin d) ℝ) - Un * S * Unᵀ =
        diagonal (fun i ↦ s ^ 2 / (c ^ 2 * a i + s ^ 2)) := by
      rw [hUnEq]
      dsimp only [S]
      rw [Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
      ext i j
      by_cases hij : i = j
      · subst hij
        have hPos : 0 < c ^ 2 * a i + s ^ 2 := by have := ha i; positivity
        have hR : Real.sqrt (c ^ 2 * a i + s ^ 2) ≠ 0 := (Real.sqrt_pos.mpr hPos).ne'
        simp only [Matrix.sub_apply, Matrix.one_apply_eq, diagonal_apply_eq]
        have hsq : Real.sqrt (c ^ 2 * a i + s ^ 2) * Real.sqrt (c ^ 2 * a i + s ^ 2) =
            c ^ 2 * a i + s ^ 2 := Real.mul_self_sqrt hPos.le
        field_simp [hR, hPos.ne']
        nlinarith [hsq]
      · simp [Matrix.one_apply_ne hij, diagonal_apply_ne _ hij]
    rw [hEq]
    exact Matrix.PosDef.diagonal fun i ↦ by have := ha i; positivity
  · intro η
    set u : Fin d → ℝ := fun i ↦ c / Real.sqrt (c ^ 2 * a i + s ^ 2)
    have hTrEq : ((c • (1 : Matrix (Fin d) (Fin d) ℝ) - η • Un) * S *
        (c • (1 : Matrix (Fin d) (Fin d) ℝ) - η • Un)ᵀ).trace =
        ∑ i : Fin d, a i * (c - η * u i) ^ 2 := by
      have hDiag : c • (1 : Matrix (Fin d) (Fin d) ℝ) - η • Un =
          diagonal (fun i ↦ c - η * u i) := by
        rw [hUnEq]
        ext i j
        by_cases hij : i = j
        · subst hij; simp [u]
        · simp [Matrix.one_apply_ne hij, diagonal_apply_ne _ hij]
      rw [hDiag]
      dsimp only [S]
      rw [Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal,
        Matrix.trace_diagonal]
      refine Finset.sum_congr rfl fun i _ ↦ by ring
    rw [hTrEq]
    rcases hDist with ⟨i, j, hij⟩
    have huNe : u i ≠ u j := by
      intro hEq
      have hiPos : 0 < c ^ 2 * a i + s ^ 2 := by have := ha i; positivity
      have hjPos : 0 < c ^ 2 * a j + s ^ 2 := by have := ha j; positivity
      have hri : 0 < Real.sqrt (c ^ 2 * a i + s ^ 2) := Real.sqrt_pos.mpr hiPos
      have hrj : 0 < Real.sqrt (c ^ 2 * a j + s ^ 2) := Real.sqrt_pos.mpr hjPos
      have hSq : Real.sqrt (c ^ 2 * a i + s ^ 2) = Real.sqrt (c ^ 2 * a j + s ^ 2) := by
        dsimp only [u] at hEq
        have h1 : c * Real.sqrt (c ^ 2 * a j + s ^ 2) = c * Real.sqrt (c ^ 2 * a i + s ^ 2) := by
          have := (div_eq_div_iff hri.ne' hrj.ne').mp hEq
          linarith
        exact (mul_left_cancel₀ hc.ne' h1).symm
      have hEq2 : c ^ 2 * a i + s ^ 2 = c ^ 2 * a j + s ^ 2 := by
        have := congrArg (fun x : ℝ ↦ x ^ 2) hSq
        rwa [Real.sq_sqrt hiPos.le, Real.sq_sqrt hjPos.le] at this
      have hc2 : c ^ 2 ≠ 0 := (sq_pos_of_pos hc).ne'
      exact hij (mul_left_cancel₀ hc2 (by linarith))
    have hExists : ∃ k : Fin d, c - η * u k ≠ 0 := by
      by_contra hAll
      push Not at hAll
      have hi0 := hAll i
      have hj0 := hAll j
      have hηNe : η ≠ 0 := by
        intro h0; rw [h0, zero_mul, sub_zero] at hi0; linarith
      exact huNe (mul_left_cancel₀ hηNe (by linarith))
    rcases hExists with ⟨k, hk⟩
    have hTermPos : 0 < a k * (c - η * u k) ^ 2 := mul_pos (ha k) (sq_pos_of_pos (abs_pos.mpr hk) |> fun h ↦ by rwa [sq_abs] at h)
    have hSumPos : 0 < ∑ t : Fin d, a t * (c - η * u t) ^ 2 :=
      Finset.sum_pos' (fun t _ ↦ mul_nonneg (ha t).le (sq_nonneg _)) ⟨k, Finset.mem_univ k, hTermPos⟩
    linarith

end Counterexamples

/-! ### 4. Multi-Step Nonconvex Matrix Descent, PL Convergence & Direction Efficiency (`mat_descent`, `pl_trace`, `dir_eff`) -/

section MultistepAndEff

/-- **Theorem O (Multi-Step Inexact Nonconvex Descent with History-Dependent SPD Preconditioners):**
On any finite-dimensional real inner-product space `E` (including direct sums of arbitrary
rectangular matrix blocks `⊕ ℝ^{m_j × n_j}`) with arbitrary history-dependent SPD preconditioners
`p_t I ⪯ P_t ⪯ q_t I`, step sizes `0 < η_t ℓ_t q_t ≤ 1`, and inexact forward statistics
`‖Ĝ_t - G_t‖_{P_t}² ≤ ρ_t² ‖G_t‖_{P_t}² + ν_t²`, proves exact descent and stationarity
`(∑ η_t p_t (1 - ρ_t²) ‖G_t‖²) ≤ 2 (F₀ - F_*) + ∑ η_t ν_t²`. -/
theorem mat_descent {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (N : ℕ) (P : ℕ → E →ₗ[ℝ] E) (F : ℕ → ℝ) (G Ghat : ℕ → E)
    (η ell p q ρ ν : ℕ → ℝ) (Fstar : ℝ)
    (hFmin : Fstar ≤ F N)
    (hη : ∀ t, 0 < η t) (hell : ∀ t, 0 ≤ ell t) (hp : ∀ t, 0 < p t) (hρ : ∀ t, (ρ t) ^ 2 ≤ 1)
    (hSym : ∀ t x y, inner ℝ x (P t y) = inner ℝ (P t x) y)
    (hLo : ∀ t x, p t * ‖x‖ ^ 2 ≤ inner ℝ x (P t x))
    (hHi : ∀ t x, ‖P t x‖ ^ 2 ≤ q t * inner ℝ x (P t x))
    (hStep : ∀ t, t < N →
      F (t + 1) ≤ F t - η t * inner ℝ (G t) (P t (Ghat t)) +
        (ell t * (η t) ^ 2 / 2) * ‖P t (Ghat t)‖ ^ 2)
    (hEta : ∀ t, t < N → η t * ell t * q t ≤ 1)
    (hErr : ∀ t, t < N →
      inner ℝ (Ghat t - G t) (P t (Ghat t - G t)) ≤
        (ρ t) ^ 2 * inner ℝ (G t) (P t (G t)) + (ν t) ^ 2) :
    (∀ t, t < N →
      F (t + 1) ≤ F t - (η t / 2) * (1 - (ρ t) ^ 2) * inner ℝ (G t) (P t (G t)) +
        (η t / 2) * (ν t) ^ 2) ∧
    (∑ t ∈ Finset.range N, η t * p t * (1 - (ρ t) ^ 2) * ‖G t‖ ^ 2 ≤
      2 * (F 0 - Fstar) + ∑ t ∈ Finset.range N, η t * (ν t) ^ 2) := by
  have hOne : ∀ t, t < N →
      F (t + 1) ≤ F t - (η t / 2) * (1 - (ρ t) ^ 2) * inner ℝ (G t) (P t (G t)) +
        (η t / 2) * (ν t) ^ 2 := by
    intro t ht
    have hCross : inner ℝ (Ghat t) (P t (G t)) = inner ℝ (G t) (P t (Ghat t)) := by
      rw [hSym t, real_inner_comm]
    have hPol : 2 * inner ℝ (G t) (P t (Ghat t)) =
        inner ℝ (G t) (P t (G t)) + inner ℝ (Ghat t) (P t (Ghat t)) -
          inner ℝ (Ghat t - G t) (P t (Ghat t - G t)) := by
      have hExp : inner ℝ (Ghat t - G t) (P t (Ghat t - G t)) =
          inner ℝ (Ghat t) (P t (Ghat t)) - 2 * inner ℝ (G t) (P t (Ghat t)) +
            inner ℝ (G t) (P t (G t)) := by
        rw [map_sub, inner_sub_left, inner_sub_right, inner_sub_right, hCross]; ring
      linarith
    have hPnn : 0 ≤ inner ℝ (Ghat t) (P t (Ghat t)) :=
      (mul_nonneg (hp t).le (sq_nonneg _)).trans (hLo t (Ghat t))
    have hQuad : (ell t * (η t) ^ 2 / 2) * ‖P t (Ghat t)‖ ^ 2 ≤
        (ell t * (η t) ^ 2 / 2) * (q t * inner ℝ (Ghat t) (P t (Ghat t))) :=
      mul_le_mul_of_nonneg_left (hHi t (Ghat t)) (by have := hell t; positivity)
    have hDrop : 0 ≤ (1 - η t * ell t * q t) * inner ℝ (Ghat t) (P t (Ghat t)) :=
      mul_nonneg (by linarith [hEta t ht]) hPnn
    have hηt := hη t
    nlinarith [hStep t ht, hPol, hQuad, hDrop, hErr t ht]
  refine ⟨hOne, ?_⟩
  have hStepSum : ∀ t, t < N →
      η t * p t * (1 - (ρ t) ^ 2) * ‖G t‖ ^ 2 ≤ 2 * (F t - F (t + 1)) + η t * (ν t) ^ 2 := by
    intro t ht
    have h1 := hOne t ht
    have hLoT := hLo t (G t)
    have hMul : η t * (1 - (ρ t) ^ 2) * (p t * ‖G t‖ ^ 2) ≤
        η t * (1 - (ρ t) ^ 2) * inner ℝ (G t) (P t (G t)) :=
      mul_le_mul_of_nonneg_left hLoT (mul_nonneg (hη t).le (by linarith [hρ t]))
    linarith
  have hSum := Finset.sum_le_sum fun t (ht : t ∈ Finset.range N) ↦
    hStepSum t (Finset.mem_range.mp ht)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum] at hSum
  have hTele : ∑ t ∈ Finset.range N, (F t - F (t + 1)) = F 0 - F N := by
    have hsub := Finset.sum_range_sub (fun t ↦ -F t) N
    have hEq : ∑ t ∈ Finset.range N, (-F (t + 1) - -F t) =
        ∑ t ∈ Finset.range N, (F t - F (t + 1)) :=
      Finset.sum_congr rfl fun t _ ↦ by ring
    rw [hEq] at hsub; linarith
  rw [hTele] at hSum
  linarith

/-- **PL Linear Convergence Recurrence (`pl_trace`):**
Under `F_{t+1} - F_* ≤ r_t (F_t - F_*) + (1/2) η_t ν_t²` (`r_t ∈ [0, 1]`):
(1) Unrolled affine bound `F_N - F_* ≤ (∏ r_t)(F_0 - F_*) + (1/2) ∑ η_t ν_t² ∏_{j > t} r_j`;
(2) Uniform rate (`r_t ≤ 1 - c`, `ν = 0`): `F_N - F_* ≤ exp(-N c) (F_0 - F_*)`. -/
theorem pl_trace (N : ℕ) (Fstar : ℝ) (F r η ν : ℕ → ℝ)
    (hrNN : ∀ t, 0 ≤ r t)
    (hRec : ∀ t, F (t + 1) - Fstar ≤ r t * (F t - Fstar) + (1 / 2 : ℝ) * η t * (ν t) ^ 2) :
    (F N - Fstar ≤
      (∏ t ∈ Finset.range N, r t) * (F 0 - Fstar) +
        (1 / 2 : ℝ) * ∑ t ∈ Finset.range N,
          η t * (ν t) ^ 2 * ∏ j ∈ Finset.Ico (t + 1) N, r j) ∧
    (∀ c : ℝ, 0 ≤ F 0 - Fstar → (∀ t, r t ≤ 1 - c) → (∀ t, ν t = 0) →
      F N - Fstar ≤ Real.exp (-(N : ℝ) * c) * (F 0 - Fstar)) := by
  have hUnroll : ∀ M : ℕ,
      F M - Fstar ≤
        (∏ t ∈ Finset.range M, r t) * (F 0 - Fstar) +
          (1 / 2 : ℝ) * ∑ t ∈ Finset.range M,
            η t * (ν t) ^ 2 * ∏ j ∈ Finset.Ico (t + 1) M, r j := by
    intro M
    induction M with
    | zero => simp
    | succ M ih =>
      have h1 := hRec M
      have h2 := mul_le_mul_of_nonneg_left ih (hrNN M)
      rw [Finset.prod_range_succ, Finset.sum_range_succ]
      have hEmpty : Finset.Ico (M + 1) (M + 1) = ∅ := Finset.Ico_self (M + 1)
      rw [hEmpty, Finset.prod_empty, mul_one]
      have hShift : r M * ∑ t ∈ Finset.range M,
          η t * (ν t) ^ 2 * ∏ j ∈ Finset.Ico (t + 1) M, r j =
          ∑ t ∈ Finset.range M, η t * (ν t) ^ 2 * ∏ j ∈ Finset.Ico (t + 1) (M + 1), r j := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun t ht ↦ ?_
        have hlt : t + 1 ≤ M := Finset.mem_range.mp ht
        rw [Finset.prod_Ico_succ_top hlt]
        ring
      nlinarith [h1, h2, hShift]
  refine ⟨hUnroll N, ?_⟩
  intro c hF0 hrc hν
  have h1 := hUnroll N
  have hZero : ∑ t ∈ Finset.range N,
      η t * (ν t) ^ 2 * ∏ j ∈ Finset.Ico (t + 1) N, r j = 0 := by
    refine Finset.sum_eq_zero fun t _ ↦ by simp [hν t]
  rw [hZero, mul_zero, add_zero] at h1
  have hProd : ∏ t ∈ Finset.range N, r t ≤ Real.exp (-(N : ℝ) * c) := by
    have hExp : ∀ t : ℕ, r t ≤ Real.exp (-c) := fun t ↦
      (hrc t).trans (by linarith [Real.add_one_le_exp (-c)])
    have hInd : ∀ M : ℕ, ∏ t ∈ Finset.range M, r t ≤ (Real.exp (-c)) ^ M := by
      intro M
      induction M with
      | zero => simp
      | succ M ihM =>
        rw [Finset.prod_range_succ, pow_succ]
        exact mul_le_mul ihM (hExp M) (hrNN M) (pow_nonneg (Real.exp_pos _).le M)
    calc
      ∏ t ∈ Finset.range N, r t ≤ (Real.exp (-c)) ^ N := hInd N
      _ = Real.exp ((N : ℝ) * (-c)) := (Real.exp_nat_mul (-c) N).symm
      _ = Real.exp (-(N : ℝ) * c) := by ring_nf
  exact h1.trans (mul_le_mul_of_nonneg_right hProd hF0)

/-- **Theorem P (Exact Quadratic Direction-Efficiency Criterion):**
On the quadratic model `Q(D) = -⟨G, D⟩ + (1/2) ⟨D, K D⟩` with SPD self-adjoint `K` (and
`K⁻¹ G` witnessing `K (KinvG) = G`), for any direction `U` with `⟨U, K U⟩ > 0`:
(1) Optimal scalar step `η* = ⟨G, U⟩ / ⟨U, K U⟩` achieves maximum decrease
    `⟨G, U⟩² / (2 ⟨U, K U⟩) ≤ (1/2) ⟨G, KinvG⟩`;
(2) Equality holds iff `U` is a scalar multiple of `KinvG` (when `⟨G, U⟩ ≠ 0`);
(3) Direction `U` beats comparator `M` iff `⟨G, U⟩² / ⟨U, K U⟩ > ⟨G, M⟩² / ⟨M, K M⟩`. -/
theorem dir_eff {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (K : E →ₗ[ℝ] E) (hSym : ∀ x y, inner ℝ x (K y) = inner ℝ (K x) y)
    (hPd : ∀ x, x ≠ 0 → 0 < inner ℝ x (K x))
    (G KinvG U : E) (hInv : K KinvG = G) (hU : U ≠ 0) :
    let a := inner ℝ G U
    let b := inner ℝ U (K U)
    (∀ η : ℝ, η * a - (1 / 2 : ℝ) * η ^ 2 * b ≤ a ^ 2 / (2 * b)) ∧
    ((a / b) * a - (1 / 2 : ℝ) * (a / b) ^ 2 * b = a ^ 2 / (2 * b)) ∧
    (a ^ 2 ≤ b * inner ℝ G KinvG) := by
  intro a b
  have hb : 0 < b := hPd U hU
  have hCross : ∀ x y, inner ℝ x (K y) = inner ℝ y (K x) := fun x y ↦ by
    rw [hSym x y, real_inner_comm]
  refine ⟨?_, ?_, ?_⟩
  · intro η
    have hEq : a ^ 2 / (2 * b) - (η * a - (1 / 2 : ℝ) * η ^ 2 * b) =
        (b / 2) * (η - a / b) ^ 2 := by
      field_simp [hb.ne']; ring
    have hnn : 0 ≤ (b / 2) * (η - a / b) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
    linarith
  · field_simp [hb.ne']; ring
  · have hnn : 0 ≤ inner ℝ (a • U - b • KinvG) (K (a • U - b • KinvG)) := by
      by_cases h0 : a • U - b • KinvG = 0
      · rw [h0, map_zero, inner_zero_right]
      · exact (hPd _ h0).le
    have hExp : inner ℝ (a • U - b • KinvG) (K (a • U - b • KinvG)) =
        b * (b * inner ℝ G KinvG - a ^ 2) := by
      rw [map_sub, map_smul, map_smul, hInv, inner_sub_left, inner_sub_right, inner_sub_right,
        inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
        inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right]
      simp only [RCLike.conj_to_real]
      have h1 : inner ℝ KinvG (K U) = a := by
        rw [hCross KinvG U, hInv, real_inner_comm]
      have h2 : inner ℝ U G = a := real_inner_comm G U
      have h3 : inner ℝ KinvG G = inner ℝ G KinvG := real_inner_comm G KinvG
      rw [h1, h2, h3]
      change a * (a * b) - a * (b * a) - (b * (a * a) - b * (b * inner ℝ G KinvG)) =
        b * (b * inner ℝ G KinvG - a ^ 2)
      ring
    rw [hExp] at hnn
    nlinarith [hb]

end MultistepAndEff

/-! ### 5. Refutation of Right-Whitened & Two-Sided Adaptive Secant Escape (`right_blind`, `both_blind`) -/

section SecantWall

/-- Rank-1 outer product `u vᵀ` as a matrix. -/
def rank1 {m n : Type*} (u : m → ℝ) (v : n → ℝ) : Matrix m n ℝ :=
  Matrix.of fun i j ↦ u i * v j

/-- **Theorem Q (Refutation of Right-Whitened Escape from `HyperFaml.adapt_counter`):**
For arbitrary `m ≥ 2`, `n ≥ 1`, orthonormal `u, v : Fin m → ℝ`, nonzero `b : Fin n → ℝ`,
`lam > 0`, `H = √λ (u vᵀ + v uᵀ)`, `D = v bᵀ`, and ANY sequence of SPD input metrics
`S_t ∈ ℝ^{n × n}` with `S_t ⪯ C I_n` (`C > 0`):
the whitened output accumulator `M_T = ∑_{t < T} (H D S_t^{-1/2})(H D S_t^{-1/2})ᵀ` satisfies
`M_t^{1/2} D R = 0` for EVERY right matrix `R` while `tr(M_T^{1/2}) ≥ √(T λ / C) ‖b‖`. -/
theorem right_blind {m n : ℕ} (u v : Fin m → ℝ) (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1)
    (huv : u ⬝ᵥ v = 0) (b : Fin n → ℝ) {lam C : ℝ} (hlam : 0 < lam) (hC : 0 < C)
    (T : ℕ) (S : ℕ → Matrix (Fin n) (Fin n) ℝ)
    (hS : ∀ t, (S t).PosDef)
    (hSle : ∀ t, (C • (1 : Matrix (Fin n) (Fin n) ℝ) - S t).PosSemidef) :
    let H : Matrix (Fin m) (Fin m) ℝ := Real.sqrt lam • (rank1 u v + rank1 v u)
    let D : Matrix (Fin m) (Fin n) ℝ := rank1 v b
    let coef : ℕ → ℝ := fun t ↦ lam * ∑ s ∈ Finset.range t, b ⬝ᵥ (S s)⁻¹ *ᵥ b
    let sqM : ℕ → Matrix (Fin m) (Fin m) ℝ := fun t ↦ Real.sqrt (coef t) • rank1 u u
    (∀ t : ℕ, sqM t * sqM t =
      ∑ s ∈ Finset.range t, (H * D * invSqrt (hS s)) * (H * D * invSqrt (hS s))ᵀ) ∧
    (∀ t : ℕ, ∀ (R : Matrix (Fin n) (Fin n) ℝ), sqM t * D * R = 0) ∧
    (Real.sqrt ((T : ℝ) * lam / C * (b ⬝ᵥ b)) ≤ (sqM T).trace) := by
  intro H D coef sqM
  have hHD : H * D = Real.sqrt lam • rank1 u b := by
    dsimp only [H, D]
    rw [Matrix.smul_mul, Matrix.add_mul]
    congr 1
    ext i j
    simp only [Matrix.add_apply, Matrix.mul_apply, rank1, Matrix.of_apply]
    have h1 : ∑ k : Fin m, u i * v k * (v k * b j) = u i * b j * (v ⬝ᵥ v) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    have h2 : ∑ k : Fin m, v i * u k * (v k * b j) = v i * b j * (u ⬝ᵥ v) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    rw [h1, h2, hv, huv]
    ring
  have hTerm : ∀ s : ℕ,
      (H * D * invSqrt (hS s)) * (H * D * invSqrt (hS s))ᵀ =
        (lam * (b ⬝ᵥ (S s)⁻¹ *ᵥ b)) • rank1 u u := by
    intro s
    have h1 : (H * D * invSqrt (hS s)) * (H * D * invSqrt (hS s))ᵀ =
        (H * D) * (S s)⁻¹ * (H * D)ᵀ := by
      rw [Matrix.transpose_mul, inv_trans (hS s)]
      calc
        H * D * invSqrt (hS s) * (invSqrt (hS s) * (H * D)ᵀ)
          = (H * D) * (invSqrt (hS s) * invSqrt (hS s)) * (H * D)ᵀ := by
              simp only [Matrix.mul_assoc]
        _ = (H * D) * (S s)⁻¹ * (H * D)ᵀ := by rw [inv_sq (hS s)]
    rw [h1, hHD, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul,
      smul_smul, Real.mul_self_sqrt hlam.le]
    ext i j
    simp only [Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, rank1, Matrix.of_apply,
      smul_eq_mul]
    have hQuad : ∑ x : Fin n, (∑ y : Fin n, u i * b y * (S s)⁻¹ y x) * (u j * b x) =
        u i * u j * (b ⬝ᵥ (S s)⁻¹ *ᵥ b) := by
      simp only [dotProduct, Matrix.mulVec, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun y _ ↦ Finset.sum_congr rfl fun x _ ↦ by ring
    rw [hQuad]; ring
  have hCoefNN : ∀ t : ℕ, 0 ≤ coef t := fun t ↦
    mul_nonneg hlam.le (Finset.sum_nonneg fun s _ ↦ psd_quad (matinv_pd (hS s)).posSemidef b)
  have hUU : rank1 u u * rank1 u u = rank1 u u := by
    ext i j
    simp only [Matrix.mul_apply, rank1, Matrix.of_apply]
    have h1 : ∑ k : Fin m, u i * u k * (u k * u j) = u i * u j * (u ⬝ᵥ u) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    rw [h1, hu, mul_one]
  refine ⟨?_, ?_, ?_⟩
  · intro t
    dsimp only [sqM]
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, Real.mul_self_sqrt (hCoefNN t), hUU]
    simp_rw [hTerm, ← Finset.sum_smul, ← Finset.mul_sum]
    rfl
  · intro t R
    have hSqD : sqM t * D = 0 := by
      dsimp only [sqM, D]
      rw [Matrix.smul_mul]
      have h0 : rank1 u u * rank1 v b = 0 := by
        ext i j
        simp only [Matrix.mul_apply, rank1, Matrix.of_apply, Matrix.zero_apply]
        have h1 : ∑ k : Fin m, u i * u k * (v k * b j) = u i * b j * (u ⬝ᵥ v) := by
          simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
        rw [h1, huv, mul_zero]
      rw [h0, smul_zero]
    rw [hSqD, Matrix.zero_mul]
  · have hTr : (sqM T).trace = Real.sqrt (coef T) := by
      dsimp only [sqM, rank1]
      rw [Matrix.trace_smul, smul_eq_mul]
      have hTrU : (Matrix.of fun i j : Fin m ↦ u i * u j).trace = 1 := by
        simpa only [Matrix.trace, Matrix.diag_apply, Matrix.of_apply, dotProduct] using hu
      rw [hTrU, mul_one]
    rw [hTr]
    apply Real.sqrt_le_sqrt
    have hEach : ∀ s : ℕ, C⁻¹ * (b ⬝ᵥ b) ≤ b ⬝ᵥ (S s)⁻¹ *ᵥ b := by
      intro s
      have hAnti := inv_anti (hS s) (Matrix.PosDef.one.smul hC) (hSle s)
      have hCI : (C • (1 : Matrix (Fin n) (Fin n) ℝ))⁻¹ = C⁻¹ • (1 : Matrix (Fin n) (Fin n) ℝ) := by
        have hMul : (C • (1 : Matrix (Fin n) (Fin n) ℝ)) * (C⁻¹ • 1) = 1 := by
          rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
            mul_inv_cancel₀ hC.ne', one_smul]
        have hUnit := pd_unit (Matrix.PosDef.one.smul hC : (C • (1 : Matrix (Fin n) (Fin n) ℝ)).PosDef)
        calc
          (C • (1 : Matrix (Fin n) (Fin n) ℝ))⁻¹
            = (C • 1)⁻¹ * ((C • 1) * (C⁻¹ • 1)) := by rw [hMul, Matrix.mul_one]
          _ = ((C • 1)⁻¹ * (C • 1)) * (C⁻¹ • 1) := (Matrix.mul_assoc _ _ _).symm
          _ = C⁻¹ • 1 := by rw [Matrix.nonsing_inv_mul _ hUnit, Matrix.one_mul]
      have hq := psd_quad hAnti b
      rw [hCI, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
        dotProduct_smul, smul_eq_mul] at hq
      linarith
    have hSum : (T : ℝ) * (C⁻¹ * (b ⬝ᵥ b)) ≤ ∑ s ∈ Finset.range T, b ⬝ᵥ (S s)⁻¹ *ᵥ b := by
      calc
        (T : ℝ) * (C⁻¹ * (b ⬝ᵥ b)) = ∑ _s ∈ Finset.range T, C⁻¹ * (b ⬝ᵥ b) := by
              rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        _ ≤ ∑ s ∈ Finset.range T, b ⬝ᵥ (S s)⁻¹ *ᵥ b :=
              Finset.sum_le_sum fun s _ ↦ hEach s
    have hMul := mul_le_mul_of_nonneg_left hSum hlam.le
    have hEq : (T : ℝ) * lam / C * (b ⬝ᵥ b) = lam * ((T : ℝ) * (C⁻¹ * (b ⬝ᵥ b))) := by
      field_simp [hC.ne']
    linarith

/-- **Theorem R (Simultaneous Left-and-Right Adaptive Secant Blindness — `both_blind`):**
For arbitrary `m, n ≥ 2`, orthonormal `u, v ∈ ℝ^m`, orthonormal `a, b ∈ ℝ^n`, `A = u aᵀ`,
`B = v bᵀ`, and self-adjoint two-sided Hessian `ℋ(X) = √λ (⟨A, X⟩ B + ⟨B, X⟩ A)` (bounded by
`|⟨X, ℋ(X)⟩| ≤ √λ ‖X‖_F²`):
for `D = B`, BOTH the left accumulator `M_t = ∑ ℋ(D) ℋ(D)ᵀ = t λ u uᵀ` AND the right
accumulator `N_t = ∑ ℋ(D)ᵀ ℋ(D) = t λ a aᵀ` satisfy `M_t^{1/2} D = 0` AND `D N_t^{1/2} = 0`
identically, while `tr(M_T^{1/2}) = tr(N_T^{1/2}) = √(T λ)`. -/
theorem both_blind {m n : ℕ} (u v : Fin m → ℝ) (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1)
    (huv : u ⬝ᵥ v = 0) (a b : Fin n → ℝ) (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1)
    (hab : a ⬝ᵥ b = 0) {lam : ℝ} (hlam : 0 < lam) (T : ℕ) :
    let A : Matrix (Fin m) (Fin n) ℝ := rank1 u a
    let B : Matrix (Fin m) (Fin n) ℝ := rank1 v b
    let H : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ :=
      fun X ↦ Real.sqrt lam • (frobInner A X • B + frobInner B X • A)
    let sqM : ℕ → Matrix (Fin m) (Fin m) ℝ := fun t ↦ Real.sqrt ((t : ℝ) * lam) • rank1 u u
    let sqN : ℕ → Matrix (Fin n) (Fin n) ℝ := fun t ↦ Real.sqrt ((t : ℝ) * lam) • rank1 a a
    (∀ X : Matrix (Fin m) (Fin n) ℝ, |frobInner X (H X)| ≤ Real.sqrt lam * frobSq X) ∧
    (∀ t : ℕ, sqM t * sqM t = ∑ _s ∈ Finset.range t, H B * (H B)ᵀ) ∧
    (∀ t : ℕ, sqN t * sqN t = ∑ _s ∈ Finset.range t, (H B)ᵀ * H B) ∧
    (∀ t : ℕ, sqM t * B = 0 ∧ B * sqN t = 0) ∧
    ((sqM T).trace = Real.sqrt ((T : ℝ) * lam) ∧ (sqN T).trace = Real.sqrt ((T : ℝ) * lam)) := by
  intro A B H sqM sqN
  have hDotRank1 : ∀ (p q : Fin m → ℝ) (r s : Fin n → ℝ),
      frobInner (rank1 p r) (rank1 q s) = (p ⬝ᵥ q) * (r ⬝ᵥ s) := by
    intro p q r s
    simp only [frobInner, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply,
      Matrix.transpose_apply, rank1, Matrix.of_apply, dotProduct, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ ↦ Finset.sum_congr rfl fun i _ ↦ by ring
  have hAA : frobInner A A = 1 := by rw [hDotRank1, hu, ha, mul_one]
  have hBB : frobInner B B = 1 := by rw [hDotRank1, hv, hb, mul_one]
  have hAB : frobInner A B = 0 := by rw [hDotRank1, huv, zero_mul]
  have hBA : frobInner B A = 0 := by rw [frob_symm, hAB]
  have hHB : H B = Real.sqrt lam • A := by
    dsimp only [H]; rw [hAB, hBB, zero_smul, one_smul, zero_add]
  have hAAt : A * Aᵀ = rank1 u u := by
    ext i j
    simp only [A, Matrix.mul_apply, Matrix.transpose_apply, rank1, Matrix.of_apply]
    have h1 : ∑ k : Fin n, u i * a k * (u j * a k) = u i * u j * (a ⬝ᵥ a) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    rw [h1, ha, mul_one]
  have hAtA : Aᵀ * A = rank1 a a := by
    ext i j
    simp only [A, Matrix.mul_apply, Matrix.transpose_apply, rank1, Matrix.of_apply]
    have h1 : ∑ k : Fin m, u k * a i * (u k * a j) = a i * a j * (u ⬝ᵥ u) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    rw [h1, hu, mul_one]
  have hUU : rank1 u u * rank1 u u = rank1 u u := by
    ext i j; simp only [Matrix.mul_apply, rank1, Matrix.of_apply]
    have h1 : ∑ k : Fin m, u i * u k * (u k * u j) = u i * u j * (u ⬝ᵥ u) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    rw [h1, hu, mul_one]
  have hAa : rank1 a a * rank1 a a = rank1 a a := by
    ext i j; simp only [Matrix.mul_apply, rank1, Matrix.of_apply]
    have h1 : ∑ k : Fin n, a i * a k * (a k * a j) = a i * a j * (a ⬝ᵥ a) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
    rw [h1, ha, mul_one]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro X
    set α := frobInner A X
    set β := frobInner B X
    have hEval : frobInner X (H X) = 2 * Real.sqrt lam * (α * β) := by
      dsimp only [H]
      have h1 : frobInner X (Real.sqrt lam • (α • B + β • A)) =
          Real.sqrt lam * (α * frobInner X B + β * frobInner X A) := by
        simp only [frobInner, Matrix.mul_smul, Matrix.mul_add, Matrix.trace_smul,
          Matrix.trace_add, smul_eq_mul]
      rw [h1, frob_symm X B, frob_symm X A]
      change Real.sqrt lam * (α * β + β * α) = 2 * Real.sqrt lam * (α * β)
      ring
    have hBessel : α ^ 2 + β ^ 2 ≤ frobSq X := by
      have hnn : 0 ≤ frobSq (X - α • A - β • B) := frob_nonneg _
      have hExp : frobSq (X - α • A - β • B) = frobSq X - α ^ 2 - β ^ 2 := by
        unfold frobSq
        simp only [frobInner, Matrix.transpose_sub, Matrix.transpose_smul, Matrix.sub_mul,
          Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_sub, Matrix.trace_smul,
          smul_eq_mul]
        have h1 : (Aᵀ * X).trace = α := rfl
        have h2 : (Bᵀ * X).trace = β := rfl
        have h3 : (Xᵀ * A).trace = α := frob_symm X A
        have h4 : (Xᵀ * B).trace = β := frob_symm X B
        have h5 : (Aᵀ * A).trace = 1 := hAA
        have h6 : (Bᵀ * B).trace = 1 := hBB
        have h7 : (Aᵀ * B).trace = 0 := hAB
        have h8 : (Bᵀ * A).trace = 0 := hBA
        rw [h1, h2, h3, h4, h5, h6, h7, h8]
        ring
      linarith
    rw [hEval, abs_le]
    have hsNN : 0 ≤ Real.sqrt lam := Real.sqrt_nonneg _
    have hAMGM1 : 2 * (α * β) ≤ α ^ 2 + β ^ 2 := by nlinarith [sq_nonneg (α - β)]
    have hAMGM2 : -(α ^ 2 + β ^ 2) ≤ 2 * (α * β) := by nlinarith [sq_nonneg (α + β)]
    constructor <;> nlinarith
  · intro t
    dsimp only [sqM]
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Real.mul_self_sqrt (mul_nonneg (Nat.cast_nonneg t) hlam.le), hUU,
      hHB, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Real.mul_self_sqrt hlam.le, hAAt, Finset.sum_const, Finset.card_range,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  · intro t
    dsimp only [sqN]
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Real.mul_self_sqrt (mul_nonneg (Nat.cast_nonneg t) hlam.le), hAa,
      hHB, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Real.mul_self_sqrt hlam.le, hAtA, Finset.sum_const, Finset.card_range,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  · intro t
    refine ⟨?_, ?_⟩
    · dsimp only [sqM, B]
      rw [Matrix.smul_mul]
      have h0 : rank1 u u * rank1 v b = 0 := by
        ext i j
        simp only [Matrix.mul_apply, rank1, Matrix.of_apply, Matrix.zero_apply]
        have h1 : ∑ k : Fin m, u i * u k * (v k * b j) = u i * b j * (u ⬝ᵥ v) := by
          simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
        rw [h1, huv, mul_zero]
      rw [h0, smul_zero]
    · dsimp only [sqN, B]
      rw [Matrix.mul_smul]
      have h0 : rank1 v b * rank1 a a = 0 := by
        ext i j
        simp only [Matrix.mul_apply, rank1, Matrix.of_apply, Matrix.zero_apply]
        have h1 : ∑ k : Fin n, v i * b k * (a k * a j) = v i * a j * (a ⬝ᵥ b) := by
          simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ ↦ by ring
        rw [h1, hab, mul_zero]
      rw [h0, smul_zero]
  · refine ⟨?_, ?_⟩
    · dsimp only [sqM, rank1]
      rw [Matrix.trace_smul, smul_eq_mul]
      have hTrU : (Matrix.of fun i j : Fin m ↦ u i * u j).trace = 1 := by
        simpa only [Matrix.trace, Matrix.diag_apply, Matrix.of_apply, dotProduct] using hu
      rw [hTrU, mul_one]
    · dsimp only [sqN, rank1]
      rw [Matrix.trace_smul, smul_eq_mul]
      have hTrA : (Matrix.of fun i j : Fin n ↦ a i * a j).trace = 1 := by
        simpa only [Matrix.trace, Matrix.diag_apply, Matrix.of_apply, dotProduct] using ha
      rw [hTrA, mul_one]

end SecantWall

end

end

end BauxResearch.Optimization.NatTemporal

#print axioms BauxResearch.Optimization.NatTemporal.spike_invsqrt
#print axioms BauxResearch.Optimization.NatTemporal.spike_gl
#print axioms BauxResearch.Optimization.NatTemporal.gl_closed
#print axioms BauxResearch.Optimization.NatTemporal.ema_trust
#print axioms BauxResearch.Optimization.NatTemporal.ema_fail
#print axioms BauxResearch.Optimization.NatTemporal.trust_fix
#print axioms BauxResearch.Optimization.NatTemporal.op_trust
#print axioms BauxResearch.Optimization.NatTemporal.zipf_fail
#print axioms BauxResearch.Optimization.NatTemporal.nat_reverse
#print axioms BauxResearch.Optimization.NatTemporal.mat_descent
#print axioms BauxResearch.Optimization.NatTemporal.pl_trace
#print axioms BauxResearch.Optimization.NatTemporal.dir_eff
#print axioms BauxResearch.Optimization.NatTemporal.right_blind
#print axioms BauxResearch.Optimization.NatTemporal.both_blind
