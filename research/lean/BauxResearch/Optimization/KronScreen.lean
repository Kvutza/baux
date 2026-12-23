module

public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Matrix.Order
import Mathlib.Tactic

/-!
# Exact GL(d) × GL(d) Kronecker Screening and Sherman–Morrison Leverage (arXiv:2603.26554)

Formalizes the algebraic core extending Kim et al. (2026, `arXiv:2603.26554`):

1. **Exact `GL(d) × GL(d)` Affine Invariance (`kron_inv`) vs. Polar Non-Invariance (`polar_fail`):**
   Proves that two-sided Kronecker conditioning `W_N = Σ_u⁻¹ G M_v⁻¹` preserves every logit
   `u_jᵀ W_N v_i` identically under arbitrary invertible anisotropic basis changes `u ↦ A u`,
   `v ↦ B v` (`A, B ∈ GL(d)`), whereas an explicit `2 × 2` anisotropic scaling (`polar_fail`)
   changes logits under the `O(d) × O(d)`-equivariant polar map (Muon).
2. **Exact Sherman–Morrison Rank-1 Screening & Leverage (`sm_inv`, `sm_logit`, `head_damp`):**
   Proves the exact rank-1 inverse identity for `M + q v vᵀ`, derives the exact leave-one-out
   signal-and-screening logit identity (`arXiv:2603.26554` Eq. line 2553) boosted by leverage
   `L_i = v_iᵀ M_{-i}⁻¹ v_i`, and proves the exact quadratic head-token interference damping
   identity `vᵀ (M + q v vᵀ)⁻² v = (vᵀ M⁻² v) / (1 + q vᵀ M⁻¹ v)²` (`arXiv:2603.26554` line 2606).
3. **Streaming Bayesian Precision Well-Conditioning (`stream_pd`):**
   Proves that accumulating streaming precision `S_t = ρ S₀ + M_v + λ I` with `ρ ≥ 0`, `λ > 0`,
   and PSD `S₀, M_v` is strictly `Matrix.PosDef` even in the small-batch rank-deficient regime
   `B < d^α`.
-/

namespace BauxResearch.Optimization.KronScreen

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators MatrixOrder

/-! ### 1. Exact GL(d) × GL(d) Affine Invariance vs. Polar Non-Invariance -/

/-- Exact `GL(d) × GL(d)` invariance of two-sided Kronecker conditioning:
under any invertible transformations `u ↦ A u` and `v ↦ B v` with transformed residual
`G' = A G Bᵀ` and transformed inverses `Sui' = (Aᵀ)⁻¹ Sui A⁻¹`, `Mvi' = (Bᵀ)⁻¹ Mvi B⁻¹`,
every logit `(A u_j)ᵀ (Sui' G' Mvi') (B v_i)` equals `u_jᵀ (Sui G Mvi) v_i` identically. -/
theorem kron_inv {d : Type*} [Fintype d] [DecidableEq d]
    (A Ai B Bi G Sui Mvi : Matrix d d ℝ) (u_j v_i : d → ℝ)
    (hAi : Ai * A = 1) (hBi : Bi * B = 1) :
    (A *ᵥ u_j) ⬝ᵥ
        ((((Aiᵀ * Sui * Ai) * (A * G * Bᵀ) * (Biᵀ * Mvi * Bi)) *ᵥ (B *ᵥ v_i))) =
      u_j ⬝ᵥ ((Sui * G * Mvi) *ᵥ v_i) := by
  have hAT : Aᵀ * Aiᵀ = 1 := by
    rw [← Matrix.transpose_mul, hAi, Matrix.transpose_one]
  have hBT : Bᵀ * Biᵀ = 1 := by
    rw [← Matrix.transpose_mul, hBi, Matrix.transpose_one]
  have hMid : (Aiᵀ * Sui * Ai) * (A * G * Bᵀ) * (Biᵀ * Mvi * Bi) =
      Aiᵀ * (Sui * G * Mvi) * Bi := by
    calc
      (Aiᵀ * Sui * Ai) * (A * G * Bᵀ) * (Biᵀ * Mvi * Bi)
          = Aiᵀ * Sui * (Ai * A) * G * (Bᵀ * Biᵀ) * Mvi * Bi := by
            simp only [Matrix.mul_assoc]
      _ = Aiᵀ * (Sui * G * Mvi) * Bi := by
            rw [hAi, hBT]
            simp only [Matrix.mul_one, Matrix.mul_assoc]
  rw [hMid]
  calc
    (A *ᵥ u_j) ⬝ᵥ ((Aiᵀ * (Sui * G * Mvi) * Bi) *ᵥ (B *ᵥ v_i))
        = (u_j ᵥ* Aᵀ) ⬝ᵥ ((Aiᵀ * (Sui * G * Mvi) * (Bi * B)) *ᵥ v_i) := by
          rw [Matrix.vecMul_transpose, Matrix.mulVec_mulVec]
          simp only [Matrix.mul_assoc]
    _ = u_j ⬝ᵥ (Aᵀ *ᵥ ((Aiᵀ * (Sui * G * Mvi)) *ᵥ v_i)) := by
          rw [hBi, Matrix.mul_one]
          exact (Matrix.dotProduct_mulVec u_j Aᵀ _).symm
    _ = u_j ⬝ᵥ (((Aᵀ * Aiᵀ) * (Sui * G * Mvi)) *ᵥ v_i) := by
          rw [Matrix.mulVec_mulVec]
          simp only [Matrix.mul_assoc]
    _ = u_j ⬝ᵥ ((Sui * G * Mvi) *ᵥ v_i) := by
          rw [hAT, Matrix.one_mul]

/-- Gate 2 explicit counterexample: the `O(d) × O(d)` polar map (`pol(G) = I₂` for positive
diagonal `G`) is NOT `GL(d) × GL(d)`-invariant under anisotropic scaling `A = diag(1, 2)`:
transformed logit `(A e₁)ᵀ I₂ (A e₁) = 4 ≠ 1 = e₁ᵀ I₂ e₁`. -/
theorem polar_fail :
    let A : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 2]
    let polG : Matrix (Fin 2) (Fin 2) ℝ := 1
    let e₁ : Fin 2 → ℝ := ![0, 1]
    (A *ᵥ e₁) ⬝ᵥ (polG *ᵥ (A *ᵥ e₁)) = 4 ∧ e₁ ⬝ᵥ (polG *ᵥ e₁) = 1 := by
  constructor <;> norm_num [dotProduct, Matrix.mulVec, Matrix.diagonal, Fin.sum_univ_two]

/-! ### 2. Exact Sherman–Morrison Screening & Head-Token Interference Damping -/

/-- Rank-1 outer-product action: `(a bᵀ) *ᵥ c = (b ⬝ᵥ c) • a`. -/
private theorem outer_mul {d : Type*} [Fintype d] (a b c : d → ℝ) :
    Matrix.vecMulVec a b *ᵥ c = (b ⬝ᵥ c) • a := by
  ext r
  simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct, Pi.smul_apply, smul_eq_mul]
  calc
    ∑ s : d, a r * b s * c s = a r * ∑ s : d, b s * c s := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ ↦ by ring
    _ = (∑ s : d, b s * c s) * a r := mul_comm _ _

/-- Exact Sherman–Morrison rank-1 inverse formula for `M + q v vᵀ`. -/
theorem sm_inv {d : Type*} [Fintype d] [DecidableEq d]
    (M Mi : Matrix d d ℝ) (v : d → ℝ) (q : ℝ)
    (hInv : M * Mi = 1) (hDenom : 1 + q * (v ⬝ᵥ (Mi *ᵥ v)) ≠ 0) :
    let denom := 1 + q * (v ⬝ᵥ (Mi *ᵥ v))
    let M1i := Mi - (q / denom) • Matrix.vecMulVec (Mi *ᵥ v) (Miᵀ *ᵥ v)
    (M + q • Matrix.vecMulVec v v) * M1i = 1 := by
  intro denom M1i
  have h1 : M * Matrix.vecMulVec (Mi *ᵥ v) (Miᵀ *ᵥ v) =
      Matrix.vecMulVec v (Miᵀ *ᵥ v) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.vecMulVec_apply]
    have hMiv : (M *ᵥ (Mi *ᵥ v)) i = v i := by
      rw [Matrix.mulVec_mulVec, hInv, Matrix.one_mulVec]
    calc
      ∑ r : d, M i r * ((Mi *ᵥ v) r * (Miᵀ *ᵥ v) j)
          = (∑ r : d, M i r * (Mi *ᵥ v) r) * (Miᵀ *ᵥ v) j := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun r _ ↦ by ring
      _ = (M *ᵥ (Mi *ᵥ v)) i * (Miᵀ *ᵥ v) j := rfl
      _ = v i * (Miᵀ *ᵥ v) j := by rw [hMiv]
  have h2 : Matrix.vecMulVec v v * Mi = Matrix.vecMulVec v (Miᵀ *ᵥ v) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.vecMulVec_apply, Matrix.mulVec, dotProduct,
      Matrix.transpose_apply]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ ↦ by ring
  have h3 : Matrix.vecMulVec v v * Matrix.vecMulVec (Mi *ᵥ v) (Miᵀ *ᵥ v) =
      (v ⬝ᵥ (Mi *ᵥ v)) • Matrix.vecMulVec v (Miᵀ *ᵥ v) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.vecMulVec_apply, Matrix.smul_apply, smul_eq_mul,
      dotProduct]
    calc
      ∑ r : d, v i * v r * ((Mi *ᵥ v) r * (Miᵀ *ᵥ v) j)
          = (∑ r : d, v r * (Mi *ᵥ v) r) * (v i * (Miᵀ *ᵥ v) j) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun r _ ↦ by ring
      _ = (v ⬝ᵥ (Mi *ᵥ v)) * (v i * (Miᵀ *ᵥ v) j) := rfl
  have hCoeff : q - q / denom - q * (q / denom) * (v ⬝ᵥ (Mi *ᵥ v)) = 0 := by
    dsimp [denom]
    field_simp [hDenom]
    ring
  have hExp : (M + q • Matrix.vecMulVec v v) * M1i =
      M * Mi - (q / denom) • (M * Matrix.vecMulVec (Mi *ᵥ v) (Miᵀ *ᵥ v)) +
        q • (Matrix.vecMulVec v v * Mi) -
        (q * (q / denom)) • (Matrix.vecMulVec v v * Matrix.vecMulVec (Mi *ᵥ v) (Miᵀ *ᵥ v)) := by
    dsimp [M1i]
    ext i j
    simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  rw [hExp, hInv, h1, h2, h3]
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  have hLin : (1 : Matrix d d ℝ) i j -
      q / denom * Matrix.vecMulVec v (Miᵀ *ᵥ v) i j +
      q * Matrix.vecMulVec v (Miᵀ *ᵥ v) i j -
      q * (q / denom) * ((v ⬝ᵥ (Mi *ᵥ v)) * Matrix.vecMulVec v (Miᵀ *ᵥ v) i j) =
      (1 : Matrix d d ℝ) i j +
        (q - q / denom - q * (q / denom) * (v ⬝ᵥ (Mi *ᵥ v))) *
          Matrix.vecMulVec v (Miᵀ *ᵥ v) i j := by ring
  rw [hLin, hCoeff, zero_mul, add_zero]

/-- Exact leave-one-out screening & leverage logit identity (`arXiv:2603.26554` line 2553):
adding spike `(q, u_i, v_i)` to `(G_loo, M_loo)` rescales the signal by leverage
`L_i = v_iᵀ M_loo⁻¹ v_i` and dampens cross-talk by `(1 + q L_i)⁻¹`. -/
theorem sm_logit {d : Type*} [Fintype d] [DecidableEq d]
    (G_loo Mi : Matrix d d ℝ) (u_i u_j v_i : d → ℝ) (q : ℝ)
    (hSym : Miᵀ = Mi) (hDenom : 1 + q * (v_i ⬝ᵥ (Mi *ᵥ v_i)) ≠ 0) :
    let L_i := v_i ⬝ᵥ (Mi *ᵥ v_i)
    let denom := 1 + q * L_i
    let M1i := Mi - (q / denom) • Matrix.vecMulVec (Mi *ᵥ v_i) (Miᵀ *ᵥ v_i)
    u_j ⬝ᵥ (((G_loo + q • Matrix.vecMulVec u_i v_i) * M1i) *ᵥ v_i) =
      (u_j ⬝ᵥ ((G_loo * Mi) *ᵥ v_i) + q * (u_j ⬝ᵥ u_i) * L_i) / denom := by
  intro L_i denom M1i
  have hM1v : M1i *ᵥ v_i = (1 / denom) • (Mi *ᵥ v_i) := by
    have hD : 1 + q * L_i ≠ 0 := hDenom
    have hDot : (Mi *ᵥ v_i) ⬝ᵥ v_i = L_i := dotProduct_comm _ _
    have hSub : M1i *ᵥ v_i = (Mi *ᵥ v_i) - (q / denom) • (L_i • (Mi *ᵥ v_i)) := by
      dsimp [M1i]
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, hSym, outer_mul, hDot]
    rw [hSub]
    ext r
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, denom]
    field_simp [hD]
    ring
  have hOuterV : Matrix.vecMulVec u_i v_i *ᵥ (Mi *ᵥ v_i) = L_i • u_i :=
    outer_mul u_i v_i (Mi *ᵥ v_i)
  rw [← Matrix.mulVec_mulVec, hM1v, Matrix.mulVec_smul, Matrix.add_mulVec, Matrix.smul_mulVec,
    hOuterV, dotProduct_smul, dotProduct_add, dotProduct_smul, dotProduct_smul,
    Matrix.mulVec_mulVec]
  simp only [smul_eq_mul]
  have hD : 1 + q * L_i ≠ 0 := hDenom
  dsimp [denom]
  field_simp [hD]

/-- Exact head-token interference damping (`arXiv:2603.26554` line 2606):
the squared inverse norm along `v` shrinks by `(1 + q vᵀ M⁻¹ v)²`, explaining why Kronecker
screening caps frequent-token cross-talk. -/
theorem head_damp {d : Type*} [Fintype d] [DecidableEq d]
    (Mi : Matrix d d ℝ) (v : d → ℝ) (q : ℝ)
    (hSym : Miᵀ = Mi) (hDenom : 1 + q * (v ⬝ᵥ (Mi *ᵥ v)) ≠ 0) :
    let L := v ⬝ᵥ (Mi *ᵥ v)
    let denom := 1 + q * L
    let M1i := Mi - (q / denom) • Matrix.vecMulVec (Mi *ᵥ v) (Miᵀ *ᵥ v)
    v ⬝ᵥ ((M1i * M1i) *ᵥ v) = (v ⬝ᵥ ((Mi * Mi) *ᵥ v)) / denom ^ 2 := by
  intro L denom M1i
  have hM1Sym : M1iᵀ = M1i := by
    simp only [M1i, Matrix.transpose_sub, Matrix.transpose_smul, hSym]
    congr 1
    congr 1
    ext i j
    simp [Matrix.transpose_apply, Matrix.vecMulVec_apply, mul_comm]
  have hM1v : M1i *ᵥ v = (1 / denom) • (Mi *ᵥ v) := by
    have hD : 1 + q * L ≠ 0 := hDenom
    have hDot : (Mi *ᵥ v) ⬝ᵥ v = L := dotProduct_comm _ _
    have hSub : M1i *ᵥ v = (Mi *ᵥ v) - (q / denom) • (L • (Mi *ᵥ v)) := by
      dsimp [M1i]
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, hSym, outer_mul, hDot]
    rw [hSub]
    ext r
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, denom]
    field_simp [hD]
    ring
  have hLhs : v ⬝ᵥ ((M1i * M1i) *ᵥ v) = (M1i *ᵥ v) ⬝ᵥ (M1i *ᵥ v) := by
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hM1Sym]
  have hRhs : v ⬝ᵥ ((Mi * Mi) *ᵥ v) = (Mi *ᵥ v) ⬝ᵥ (Mi *ᵥ v) := by
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hSym]
  rw [hLhs, hRhs, hM1v, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  have hD : 1 + q * L ≠ 0 := hDenom
  dsimp [denom]
  field_simp [hD]

/-! ### 3. Streaming Bayesian Precision Well-Conditioning (`B < d^α`) -/

/-- Streaming Bayesian precision `ρ S₀ + M_v + λ I` is strictly `Matrix.PosDef` for every
`ρ ≥ 0`, `λ > 0`, and PSD `S₀, M_v` — eliminating batch-size rank deficiency (`B < d^α`). -/
theorem stream_pd {d : Type*} [DecidableEq d]
    (S₀ M_v : Matrix d d ℝ) {rho lam : ℝ}
    (hS : S₀.PosSemidef) (hM : M_v.PosSemidef) (hRho : 0 ≤ rho) (hLam : 0 < lam) :
    (rho • S₀ + M_v + lam • (1 : Matrix d d ℝ)).PosDef := by
  have h1 : (rho • S₀).PosSemidef := hS.smul hRho
  have h12 : (rho • S₀ + M_v).PosSemidef := h1.add hM
  have h3 : (lam • (1 : Matrix d d ℝ)).PosDef := Matrix.PosDef.one.smul hLam
  refine ⟨h12.1.add h3.1, fun x hx ↦ ?_⟩
  have hA := h12.2 x
  have hB := h3.2 hx
  have hAdd : (x.sum fun i xi ↦ x.sum fun j xj ↦
      star xi * (rho • S₀ + M_v + lam • (1 : Matrix d d ℝ)) i j * xj) =
      (x.sum fun i xi ↦ x.sum fun j xj ↦ star xi * (rho • S₀ + M_v) i j * xj) +
        (x.sum fun i xi ↦ x.sum fun j xj ↦ star xi * (lam • (1 : Matrix d d ℝ)) i j * xj) := by
    simp only [Matrix.add_apply, mul_add, add_mul, Finsupp.sum_add]
  rw [hAdd]
  exact add_pos_of_nonneg_of_pos hA hB

#print axioms kron_inv
#print axioms polar_fail
#print axioms sm_inv
#print axioms sm_logit
#print axioms head_damp
#print axioms stream_pd

end

end
end BauxResearch.Optimization.KronScreen
