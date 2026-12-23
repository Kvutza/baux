module

public import BauxResearch.Optimization.HyperFaml
public import BauxResearch.Optimization.NatSpec
import Mathlib.Tactic

/-!
# Whitened Regularized Kaczmarz Velocity & Closed-Loop Nonconvex Descent (`VelMetric`)

Formalizes the exact `S`-metric coupled tracking dynamics for regularized, rank-deficient,
noncommuting `0-Wᵀ` block Kaczmarz with 2nd-order velocity extrapolation, together with its
width-scaling ceiling, time-varying metric stability, Rademacher whitening separation, and
non-circular closed-loop composition with nonconvex optimization:

1. **Exact `S`-Whitened Velocity Recursion (`vel_step`):**
   For drifting `W_t` with forward pairs `Y_t = W_t X_t`, whitened regularized innovation
   `I_{t+1} = S⁻¹ X_{t+1} (X_{t+1}ᵀ S⁻¹ X_{t+1} + λ I)⁻¹ (Y_{t+1}ᵀ - X_{t+1}ᵀ (B_t + V_t))`,
   `B_{t+1} = B_t + V_t + I_{t+1}`, `V_{t+1} = V_t + (γ/4) I_{t+1}`, proves the exact whitened
   recursion `e_{t+1} = (I - P_{t+1})(e_t + v_t)` and
   `v_{t+1} = v_t - (γ/4) P_{t+1}(e_t + v_t) - S^{1/2} a_t` with `0 ⪯ P_{t+1} ⪯ I`.
2. **Common Quadratic Lyapunov Contraction (`velQ`, `vel_drop`):**
   Using `Q_γ(e, v) = ‖e‖_F² + ‖e - (4/γ) v‖_F²` (which cancels the random noncommuting `P_{t+1}`
   identically from the second term!), proves `𝔼[Q_γ(e', v')] ≤ (1 - γ/4) Q_γ(e, v)` under ONLY
   persistent excitation `𝔼[2 P - P²] ⪰ γ I` — no isotropic projector assumption and no
   commutativity assumption.
3. **Steady-State Acceleration Tracking & Prediction Bound (`vel_mink`, `vel_track`):**
   Proves the `L²` Minkowski recurrence `q_{t+1} ≤ √(1 - γ/4) q_t + (4/γ) A_t`, exact
   `32 H η² / γ²` steady-state position bound, and `(√26 / 4)` prediction bound.
4. **Rank Excitation Cap & Time-Varying Metric Stability (`rank_cap`, `drift_stab`):**
   Proves the exact eigenvalue-free identity `tr(2 P - P²) = r - λ² ‖K⁻¹‖_F² ≤ r`, hence
   `γ ≤ r / n` (exposing the width-scaling bottleneck when `r = O(polylog n)`), and proves
   strict stability `δ < γ / (4 - γ)` under metric drift `S_{t+1} ⪯ (1 + δ) S_t`.
5. **Rademacher Activation-Distribution Whitening Separation (`spike_rate`):**
   Instantiates raw vs `S`-whitened block Kaczmarz on `S = diag(κ, 1, ..., 1)` with uniform
   Rademacher signs `x = S^{1/2} ξ`, proving the exact ratio `γ_white / γ_raw = Θ(κ)` and
   recovering `(κ + 1)/2` at `n = 2, λ → 0`.
6. **Non-Circular Closed-Loop Nonconvex Descent (`closed_step`, `closed_loop`):**
   Couples `vel_track` directly into smooth matrix optimization without assuming an exogenous
   relative tracking error, proving `O(1/N)` stationarity whenever
   `η ℓ q + 16384 K² R² q η² / γ⁴ ≤ 1`.
-/

namespace BauxResearch.Optimization.VelMetric

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar BauxResearch.Optimization.HyperFaml
open scoped BigOperators

section Core

variable {n m r Ω : Type*} [Fintype n] [Fintype m] [Fintype r] [Fintype Ω]

/-- Common quadratic Lyapunov energy `Q_γ(e, v) = ‖e‖_F² + ‖e - (4 / γ) v‖_F²`. -/
def velQ (γ : ℝ) (e v : Matrix n m ℝ) : ℝ :=
  frobSq e + frobSq (e - (4 / γ) • v)

/-- `S`-metric quadratic Lyapunov energy `Q_{S, γ}(E, V) = ‖E‖_S² + ‖E - (4 / γ) V‖_S²`. -/
def svelq (S : Matrix n n ℝ) (γ : ℝ) (E V : Matrix n m ℝ) : ℝ :=
  leftSq S E + leftSq S (E - (4 / γ) • V)

/-- Regularized block Kaczmarz projection operator `P = Z (Zᵀ Z + λ I)⁻¹ Zᵀ`. -/
def regProj [DecidableEq r] (Z : Matrix n r ℝ) (lam : ℝ) : Matrix n n ℝ :=
  Z * (Zᵀ * Z + lam • (1 : Matrix r r ℝ))⁻¹ * Zᵀ

lemma frobsq_nonneg (A : Matrix n m ℝ) : 0 ≤ frobSq A :=
  frob_nonneg A

lemma frob_addl (A B C : Matrix n m ℝ) :
    frobInner (A + B) C = frobInner A C + frobInner B C := by
  simp only [frobInner, Matrix.transpose_add, Matrix.add_mul, Matrix.trace_add]

lemma frob_addr (A B C : Matrix n m ℝ) :
    frobInner A (B + C) = frobInner A B + frobInner A C := by
  simp only [frobInner, Matrix.mul_add, Matrix.trace_add]

lemma frob_subl (A B C : Matrix n m ℝ) :
    frobInner (A - B) C = frobInner A C - frobInner B C := by
  simp only [frobInner, Matrix.transpose_sub, Matrix.sub_mul, Matrix.trace_sub]

lemma frob_subr (A B C : Matrix n m ℝ) :
    frobInner A (B - C) = frobInner A B - frobInner A C := by
  simp only [frobInner, Matrix.mul_sub, Matrix.trace_sub]

lemma frob_smull (c : ℝ) (A B : Matrix n m ℝ) :
    frobInner (c • A) B = c * frobInner A B := by
  simp only [frobInner, Matrix.transpose_smul, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul]

lemma frob_smulr (c : ℝ) (A B : Matrix n m ℝ) :
    frobInner A (c • B) = c * frobInner A B := by
  simp only [frobInner, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]

lemma frobsq_add (A B : Matrix n m ℝ) :
    frobSq (A + B) = frobSq A + 2 * frobInner A B + frobSq B := by
  unfold frobSq
  rw [frob_addl, frob_addr, frob_addr, frob_symm B A]
  ring

lemma frobsq_sub (A B : Matrix n m ℝ) :
    frobSq (A - B) = frobSq A - 2 * frobInner A B + frobSq B := by
  unfold frobSq
  rw [frob_subl, frob_subr, frob_subr, frob_symm B A]
  ring

lemma frobsq_smul (c : ℝ) (A : Matrix n m ℝ) :
    frobSq (c • A) = c ^ 2 * frobSq A := by
  unfold frobSq
  rw [frob_smull, frob_smulr]
  ring

lemma frob_cs (A B : Matrix n m ℝ) :
    frobInner A B ≤ Real.sqrt (frobSq A) * Real.sqrt (frobSq B) := by
  have h := NatSpec.frob_cs A B
  rw [← Real.sqrt_mul (frobsq_nonneg A)]
  calc
    frobInner A B ≤ |frobInner A B| := le_abs_self _
    _ = Real.sqrt (frobInner A B ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt (frobSq A * frobSq B) := Real.sqrt_le_sqrt h

lemma frobsq_suble (A B : Matrix n m ℝ) :
    frobSq (A - B) ≤ 2 * frobSq A + 2 * frobSq B := by
  have h := frobsq_nonneg (A + B)
  rw [frobsq_add] at h
  rw [frobsq_sub]
  linarith

lemma velq_nonneg (γ : ℝ) (e v : Matrix n m ℝ) : 0 ≤ velQ γ e v :=
  add_nonneg (frobsq_nonneg _) (frobsq_nonneg _)

lemma regk_pd [DecidableEq r] (Z : Matrix n r ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (Zᵀ * Z + lam • (1 : Matrix r r ℝ)).PosDef :=
  psd_addpd (gram_psd Z) (Matrix.PosDef.one.smul hlam)

lemma regproj_symm [DecidableEq r] (Z : Matrix n r ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (regProj Z lam)ᵀ = regProj Z lam := by
  have hK := regk_pd Z hlam
  unfold regProj
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, inv_symm hK,
    Matrix.mul_assoc]

lemma regproj_psd [DecidableEq r] (Z : Matrix n r ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (regProj Z lam).PosSemidef := by
  have hK := regk_pd Z hlam
  have hEq : regProj Z lam = (Zᵀ)ᵀ * (Zᵀ * Z + lam • 1)⁻¹ * Zᵀ := by
    simp [regProj]
  rw [hEq]
  exact congr_psd (matinv_pd hK).posSemidef Zᵀ

lemma regproj_le [DecidableEq n] [DecidableEq r] (Z : Matrix n r ℝ) {lam : ℝ}
    (hlam : 0 < lam) :
    ((1 : Matrix n n ℝ) - regProj Z lam).PosSemidef := by
  have hK := regk_pd Z hlam
  set K := Zᵀ * Z + lam • (1 : Matrix r r ℝ)
  set P := regProj Z lam
  have hPT : Pᵀ = P := regproj_symm Z hlam
  have hPsub : (1 : Matrix n n ℝ) - P =
      (1 - P)ᵀ * (1 - P) + lam • ((K⁻¹ * Zᵀ)ᵀ * (K⁻¹ * Zᵀ)) := by
    have hZ : Zᵀ * Z = K - lam • 1 := by simp [K]
    have hP2 : P * P = P - lam • (Z * (K⁻¹ * K⁻¹) * Zᵀ) := by
      have h1 : P * P = Z * (K⁻¹ * (Zᵀ * Z) * K⁻¹) * Zᵀ := by
        simp only [P, regProj, K, Matrix.mul_assoc]
      have h2 : K⁻¹ * (Zᵀ * Z) * K⁻¹ = K⁻¹ - lam • (K⁻¹ * K⁻¹) := by
        rw [hZ, Matrix.mul_sub, Matrix.sub_mul, pd_invmul hK, Matrix.one_mul,
          Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
      rw [h1, h2, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul]
      rfl
    have hTerm2 : (K⁻¹ * Zᵀ)ᵀ * (K⁻¹ * Zᵀ) = Z * (K⁻¹ * K⁻¹) * Zᵀ := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose, inv_symm hK]
      simp only [Matrix.mul_assoc]
    rw [hTerm2, Matrix.transpose_sub, Matrix.transpose_one, hPT,
      Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
      Matrix.mul_one, hP2]
    abel
  rw [hPsub]
  exact (gram_psd (1 - P)).add ((gram_psd (K⁻¹ * Zᵀ)).smul hlam.le)

/-! ### 1. Exact `S`-Whitened Velocity Recursion (`vel_step`) -/

omit [Fintype m] in
/-- **Theorem S (Exact `S`-Whitened Regularized Velocity Recursion):**
With `Y₁ = W₁ X₁`, `B̂₁ = B₀ + V₀`, `I₁ = S⁻¹ X₁ (X₁ᵀ S⁻¹ X₁ + λ I)⁻¹ (Y₁ᵀ - X₁ᵀ B̂₁)`,
`B₁ = B̂₁ + I₁`, `V₁ = V₀ + (γ / 4) I₁`, the whitened errors `e_t = S^{1/2}(B_t - W_tᵀ)` and
`v_t = S^{1/2}(V_t - (W_{t+1}ᵀ - W_tᵀ))` satisfy exact coupled dynamics
`e₁ = (I - P₁)(e₀ + v₀)` and `v₁ = v₀ - (γ / 4) P₁ (e₀ + v₀) - S^{1/2} a₀`,
with `P₁ = Z₁ (Z₁ᵀ Z₁ + λ I)⁻¹ Z₁ᵀ` symmetric and `0 ⪯ P₁ ⪯ I`. -/
theorem vel_step [DecidableEq n] [DecidableEq r] (W₀ W₁ W₂ : Matrix m n ℝ) (B₀ V₀ : Matrix n m ℝ)
    {S : Matrix n n ℝ} (hS : S.PosDef) (X₁ : Matrix n r ℝ)
    {lam : ℝ} (hlam : 0 < lam) (γ : ℝ) :
    let Y₁ := W₁ * X₁
    let K := X₁ᵀ * S⁻¹ * X₁ + lam • (1 : Matrix r r ℝ)
    let Bhat := B₀ + V₀
    let I₁ := S⁻¹ * X₁ * K⁻¹ * (Y₁ᵀ - X₁ᵀ * Bhat)
    let B₁ := Bhat + I₁
    let V₁ := V₀ + (γ / 4) • I₁
    let R := matSqrt hS
    let Z₁ := invSqrt hS * X₁
    let P₁ := regProj Z₁ lam
    let d₀ := W₁ᵀ - W₀ᵀ
    let d₁ := W₂ᵀ - W₁ᵀ
    let a₀ := d₁ - d₀
    let e₀ := R * (B₀ - W₀ᵀ)
    let v₀ := R * (V₀ - d₀)
    let e₁ := R * (B₁ - W₁ᵀ)
    let v₁ := R * (V₁ - d₁)
    e₁ = (1 - P₁) * (e₀ + v₀) ∧
    v₁ = v₀ - (γ / 4) • (P₁ * (e₀ + v₀)) - R * a₀ ∧
    P₁ᵀ = P₁ ∧ P₁.PosSemidef ∧ ((1 : Matrix n n ℝ) - P₁).PosSemidef := by
  intro Y₁ K Bhat I₁ B₁ V₁ R Z₁ P₁ d₀ d₁ a₀ e₀ v₀ e₁ v₁
  have hKeq : Z₁ᵀ * Z₁ + lam • (1 : Matrix r r ℝ) = K := by
    have hZZ : Z₁ᵀ * Z₁ = X₁ᵀ * S⁻¹ * X₁ := by
      dsimp only [Z₁]
      rw [Matrix.transpose_mul, inv_trans hS]
      calc
        X₁ᵀ * invSqrt hS * (invSqrt hS * X₁)
          = X₁ᵀ * (invSqrt hS * invSqrt hS) * X₁ := by simp only [Matrix.mul_assoc]
        _ = X₁ᵀ * S⁻¹ * X₁ := by rw [inv_sq hS]
    simp only [K, hZZ]
  have hPred : Bhat - W₁ᵀ = (B₀ - W₀ᵀ) + (V₀ - d₀) := by
    dsimp only [Bhat, d₀]; abel
  have hEV : e₀ + v₀ = R * (Bhat - W₁ᵀ) := by
    dsimp only [e₀, v₀]
    rw [← Matrix.mul_add, hPred]
  have hRes : Y₁ᵀ - X₁ᵀ * Bhat = -(X₁ᵀ * (Bhat - W₁ᵀ)) := by
    dsimp only [Y₁]
    rw [Matrix.transpose_mul, Matrix.mul_sub]
    abel
  have hRI : R * I₁ = -(P₁ * (e₀ + v₀)) := by
    have hRSinv : R * S⁻¹ = invSqrt hS := by
      rw [← inv_sq hS, ← Matrix.mul_assoc, sqrt_inv hS, Matrix.one_mul]
    have hXZ : Z₁ᵀ * (e₀ + v₀) = X₁ᵀ * (Bhat - W₁ᵀ) := by
      rw [hEV]
      dsimp only [Z₁]
      rw [Matrix.transpose_mul, inv_trans hS]
      calc
        X₁ᵀ * invSqrt hS * (R * (Bhat - W₁ᵀ))
          = X₁ᵀ * (invSqrt hS * R) * (Bhat - W₁ᵀ) := by simp only [Matrix.mul_assoc]
        _ = X₁ᵀ * (Bhat - W₁ᵀ) := by rw [inv_sqrt hS, Matrix.mul_one]
    calc
      R * I₁ = R * (S⁻¹ * X₁ * K⁻¹ * -(X₁ᵀ * (Bhat - W₁ᵀ))) := by
            dsimp only [I₁]; rw [hRes]
      _ = -(R * S⁻¹ * X₁ * K⁻¹ * (X₁ᵀ * (Bhat - W₁ᵀ))) := by
            simp only [Matrix.mul_neg, Matrix.mul_assoc]
      _ = -(Z₁ * K⁻¹ * (Z₁ᵀ * (e₀ + v₀))) := by
            rw [hRSinv, ← hXZ]
      _ = -(P₁ * (e₀ + v₀)) := by
            dsimp only [P₁, regProj]
            rw [hKeq]
            simp only [Matrix.mul_assoc]
  have hE1 : e₁ = (1 - P₁) * (e₀ + v₀) := by
    have hSplit : B₁ - W₁ᵀ = (Bhat - W₁ᵀ) + I₁ := by dsimp only [B₁]; abel
    calc
      e₁ = R * ((Bhat - W₁ᵀ) + I₁) := by dsimp only [e₁]; rw [hSplit]
      _ = R * (Bhat - W₁ᵀ) + R * I₁ := Matrix.mul_add _ _ _
      _ = (e₀ + v₀) - P₁ * (e₀ + v₀) := by rw [← hEV, hRI, sub_eq_add_neg]
      _ = (1 - P₁) * (e₀ + v₀) := by rw [Matrix.sub_mul, Matrix.one_mul]
  have hV1 : v₁ = v₀ - (γ / 4) • (P₁ * (e₀ + v₀)) - R * a₀ := by
    have hSplit : V₁ - d₁ = (V₀ - d₀) + (γ / 4) • I₁ - a₀ := by
      dsimp only [V₁, a₀]; abel
    calc
      v₁ = R * ((V₀ - d₀) + (γ / 4) • I₁ - a₀) := by dsimp only [v₁]; rw [hSplit]
      _ = R * (V₀ - d₀) + (γ / 4) • (R * I₁) - R * a₀ := by
            rw [Matrix.mul_sub, Matrix.mul_add, Matrix.mul_smul]
      _ = v₀ + (γ / 4) • (-(P₁ * (e₀ + v₀))) - R * a₀ := by rw [hRI]
      _ = v₀ - (γ / 4) • (P₁ * (e₀ + v₀)) - R * a₀ := by
            rw [smul_neg]; abel
  exact ⟨hE1, hV1, regproj_symm Z₁ hlam, regproj_psd Z₁ hlam, regproj_le Z₁ hlam⟩

/-! ### 2. Common Quadratic Lyapunov Contraction (`vel_drop`) -/

/-- **Theorem T (Common Quadratic Lyapunov Contraction for Arbitrary Regularized Blocks):**
For any finite probability distribution `p` on symmetric operators `P_ω` obeying ONLY
`𝔼[2 P - P²] ⪰ γ I` (`0 < γ ≤ 1`, no isotropic projector assumption and no commutativity),
the common energy `Q_γ(e, v) = ‖e‖_F² + ‖e - (4/γ) v‖_F²` satisfies exact contraction
`𝔼[Q_γ((I - P)(e + v), v - (γ/4) P (e + v))] ≤ (1 - γ/4) Q_γ(e, v)`. -/
theorem vel_drop [DecidableEq n] (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) (hsum : ∑ ω : Ω, p ω = 1)
    (P : Ω → Matrix n n ℝ) (hPsym : ∀ ω, (P ω)ᵀ = P ω)
    {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ ≤ 1)
    (hPE : (∑ ω : Ω, p ω • (2 • P ω - P ω * P ω) - γ • (1 : Matrix n n ℝ)).PosSemidef)
    (e v : Matrix n m ℝ) :
    ∑ ω : Ω, p ω * velQ γ ((1 - P ω) * (e + v)) (v - (γ / 4) • (P ω * (e + v))) ≤
      (1 - γ / 4) * velQ γ e v := by
  have _ := hp
  set u : Matrix n m ℝ := (1 / γ) • v
  have hvEq : v = γ • u := by
    simp only [u, smul_smul, mul_one_div_cancel hγ0.ne', one_smul]
  set z : Matrix n m ℝ := e + γ • u
  have hzEq : e + v = z := by rw [hvEq]
  have hCancel : ∀ ω : Ω,
      (1 - P ω) * z - (4 / γ) • (v - (γ / 4) • (P ω * z)) = z - (4 : ℝ) • u := by
    intro ω
    have hc1 : (4 / γ) * γ = 4 := div_mul_cancel₀ 4 hγ0.ne'
    have hc2 : (4 / γ) * (γ / 4) = 1 := by field_simp [hγ0.ne']
    have h4v : (4 / γ) • v = (4 : ℝ) • u := by rw [hvEq, smul_smul, hc1]
    have h4p : (4 / γ) • ((γ / 4) • (P ω * z)) = P ω * z := by rw [smul_smul, hc2, one_smul]
    rw [Matrix.sub_mul, Matrix.one_mul, smul_sub, h4v, h4p]
    abel
  have hOneStep : ∀ ω : Ω,
      frobSq ((1 - P ω) * z) = frobSq z - leftSq (2 • P ω - P ω * P ω) z := by
    intro ω
    have h1 : ((1 - P ω) * z)ᵀ * ((1 - P ω) * z) =
        zᵀ * z - zᵀ * (2 • P ω - P ω * P ω) * z := by
      rw [Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_one, hPsym ω]
      have hMid : (1 - P ω) * (1 - P ω) = 1 - (2 • P ω - P ω * P ω) := by
        rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
          Matrix.mul_one, two_smul]
        abel
      calc
        zᵀ * (1 - P ω) * ((1 - P ω) * z)
          = zᵀ * ((1 - P ω) * (1 - P ω)) * z := by simp only [Matrix.mul_assoc]
        _ = zᵀ * (1 - (2 • P ω - P ω * P ω)) * z := by rw [hMid]
        _ = zᵀ * z - zᵀ * (2 • P ω - P ω * P ω) * z := by
              rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul]
    unfold frobSq frobInner leftSq
    rw [h1, Matrix.trace_sub]
  have hSumExp : ∑ ω : Ω, p ω * velQ γ ((1 - P ω) * (e + v)) (v - (γ / 4) • (P ω * (e + v))) =
      frobSq z - leftSq (∑ ω : Ω, p ω • (2 • P ω - P ω * P ω)) z + frobSq (z - (4 : ℝ) • u) := by
    have hTerm : ∀ ω : Ω,
        p ω * velQ γ ((1 - P ω) * (e + v)) (v - (γ / 4) • (P ω * (e + v))) =
          p ω * (frobSq z + frobSq (z - (4 : ℝ) • u)) -
            p ω * leftSq (2 • P ω - P ω * P ω) z := by
      intro ω
      unfold velQ
      rw [hzEq, hCancel ω, hOneStep ω]
      ring
    simp_rw [hTerm, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul]
    have hLin : ∑ ω : Ω, p ω * leftSq (2 • P ω - P ω * P ω) z =
        leftSq (∑ ω : Ω, p ω • (2 • P ω - P ω * P ω)) z := by
      unfold leftSq
      rw [Matrix.mul_sum, Matrix.sum_mul, Matrix.trace_sum]
      refine Finset.sum_congr rfl fun ω _ ↦ ?_
      simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul]
    rw [hLin]
    ring
  have hPEz : γ * frobSq z ≤ leftSq (∑ ω : Ω, p ω • (2 • P ω - P ω * P ω)) z := by
    have hnn := left_nonneg hPE z
    unfold leftSq at hnn ⊢
    have hEq : zᵀ * (∑ ω : Ω, p ω • (2 • P ω - P ω * P ω) - γ • (1 : Matrix n n ℝ)) * z =
        zᵀ * (∑ ω : Ω, p ω • (2 • P ω - P ω * P ω)) * z - γ • (zᵀ * z) := by
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
    rw [hEq, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] at hnn
    unfold frobSq frobInner
    linarith
  have hUpper : ∑ ω : Ω, p ω * velQ γ ((1 - P ω) * (e + v)) (v - (γ / 4) • (P ω * (e + v))) ≤
      (1 - γ) * frobSq z + frobSq (z - (4 : ℝ) • u) := by
    rw [hSumExp]
    linarith
  have heEq : e = z - γ • u := by dsimp only [z]; abel
  have hQorig : velQ γ e v = frobSq (z - γ • u) + frobSq (z - (4 + γ) • u) := by
    unfold velQ
    have hc : (4 / γ) • v = (4 : ℝ) • u := by
      rw [hvEq, smul_smul, div_mul_cancel₀ 4 hγ0.ne']
    have h2 : e - (4 / γ) • v = z - (4 + γ) • u := by
      rw [heEq, hc, add_smul]
      abel
    rw [h2, heEq]
  have hLinSub : ∀ c : ℝ,
      frobSq (z - c • u) = frobSq z - 2 * c * frobInner z u + c ^ 2 * frobSq u := fun c ↦ by
    rw [frobsq_sub, frob_smulr, frobsq_smul]; ring
  have hDiff : velQ γ e v - ((1 - γ) * frobSq z + frobSq (z - (4 : ℝ) • u)) =
      γ * (frobSq (z - (2 : ℝ) • u) + (4 + 2 * γ) * frobSq u) := by
    rw [hQorig, hLinSub γ, hLinSub (4 + γ), hLinSub 4, hLinSub 2]
    ring
  have hPar : velQ γ e v = 2 * frobSq (z - (2 + γ) • u) + 8 * frobSq u := by
    rw [hQorig, hLinSub γ, hLinSub (4 + γ), hLinSub (2 + γ)]
    ring
  have hSplit : z - (2 + γ) • u = (z - (2 : ℝ) • u) - γ • u := by
    rw [add_smul]; abel
  have hQle : velQ γ e v ≤ 4 * (frobSq (z - (2 : ℝ) • u) + (4 + 2 * γ) * frobSq u) := by
    have hSub := frobsq_suble (z - (2 : ℝ) • u) (γ • u)
    rw [← hSplit, frobsq_smul] at hSub
    have hCoef : 8 + 4 * γ ^ 2 ≤ 4 * (4 + 2 * γ) := by nlinarith [hγ0, hγ1]
    have hU := frobsq_nonneg u
    nlinarith [hPar, hSub, hCoef, hU]
  nlinarith [hUpper, hDiff, hQle, hγ0]

/-! ### 3. Steady-State Acceleration Tracking & Prediction Bound (`vel_mink`, `vel_track`) -/

/-- Exact weighted `L²` Minkowski inequality for the inhomogeneous velocity energy:
shifting `v'(ω) ↦ v'(ω) - da(ω)` adds at most `(4 / γ) √(𝔼 ‖da‖_F²)` to `√(𝔼 Q_γ)`. -/
theorem vel_mink (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) {γ : ℝ} (hγ0 : 0 < γ)
    (e' v' da : Ω → Matrix n m ℝ) :
    Real.sqrt (∑ ω : Ω, p ω * velQ γ (e' ω) (v' ω - da ω)) ≤
      Real.sqrt (∑ ω : Ω, p ω * velQ γ (e' ω) (v' ω)) +
        (4 / γ) * Real.sqrt (∑ ω : Ω, p ω * frobSq (da ω)) := by
  set Qhom : ℝ := ∑ ω : Ω, p ω * velQ γ (e' ω) (v' ω)
  set Ada : ℝ := ∑ ω : Ω, p ω * frobSq (da ω)
  have hQnn : 0 ≤ Qhom :=
    Finset.sum_nonneg fun ω _ ↦ mul_nonneg (hp ω) (velq_nonneg γ _ _)
  have hAnn : 0 ≤ Ada :=
    Finset.sum_nonneg fun ω _ ↦ mul_nonneg (hp ω) (frobsq_nonneg _)
  have hShift : ∀ ω : Ω,
      velQ γ (e' ω) (v' ω - da ω) =
        velQ γ (e' ω) (v' ω) +
          2 * (4 / γ) * frobInner (e' ω - (4 / γ) • v' ω) (da ω) +
          (4 / γ) ^ 2 * frobSq (da ω) := by
    intro ω
    unfold velQ
    have h1 : e' ω - (4 / γ) • (v' ω - da ω) = (e' ω - (4 / γ) • v' ω) + (4 / γ) • da ω := by
      rw [smul_sub]; abel
    rw [h1, frobsq_add, frob_smulr, frobsq_smul]
    ring
  have hCross : ∑ ω : Ω, p ω * frobInner (e' ω - (4 / γ) • v' ω) (da ω) ≤
      Real.sqrt Qhom * Real.sqrt Ada := by
    have hPt : ∀ ω : Ω,
        p ω * frobInner (e' ω - (4 / γ) • v' ω) (da ω) ≤
          Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) * Real.sqrt (p ω * frobSq (da ω)) := by
      intro ω
      have hle : frobInner (e' ω - (4 / γ) • v' ω) (da ω) ≤
          Real.sqrt (frobSq (e' ω - (4 / γ) • v' ω)) * Real.sqrt (frobSq (da ω)) :=
        frob_cs _ _
      have hvw : frobSq (e' ω - (4 / γ) • v' ω) ≤ velQ γ (e' ω) (v' ω) := by
        unfold velQ; linarith [frobsq_nonneg (e' ω)]
      have hle2 : frobInner (e' ω - (4 / γ) • v' ω) (da ω) ≤
          Real.sqrt (velQ γ (e' ω) (v' ω)) * Real.sqrt (frobSq (da ω)) :=
        hle.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hvw) (Real.sqrt_nonneg _))
      have hmul := mul_le_mul_of_nonneg_left hle2 (hp ω)
      calc
        p ω * frobInner (e' ω - (4 / γ) • v' ω) (da ω)
          ≤ p ω * (Real.sqrt (velQ γ (e' ω) (v' ω)) * Real.sqrt (frobSq (da ω))) := hmul
        _ = (Real.sqrt (p ω) * Real.sqrt (velQ γ (e' ω) (v' ω))) *
              (Real.sqrt (p ω) * Real.sqrt (frobSq (da ω))) := by
              have hp2 : Real.sqrt (p ω) * Real.sqrt (p ω) = p ω := Real.mul_self_sqrt (hp ω)
              calc
                p ω * (Real.sqrt (velQ γ (e' ω) (v' ω)) * Real.sqrt (frobSq (da ω)))
                  = (Real.sqrt (p ω) * Real.sqrt (p ω)) *
                      (Real.sqrt (velQ γ (e' ω) (v' ω)) * Real.sqrt (frobSq (da ω))) := by rw [hp2]
                _ = (Real.sqrt (p ω) * Real.sqrt (velQ γ (e' ω) (v' ω))) *
                      (Real.sqrt (p ω) * Real.sqrt (frobSq (da ω))) := by ring
        _ = Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) * Real.sqrt (p ω * frobSq (da ω)) := by
              rw [← Real.sqrt_mul (hp ω), ← Real.sqrt_mul (hp ω)]
    have hSumPt := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) ↦ hPt ω
    have hCSfin : (∑ ω : Ω, Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) *
          Real.sqrt (p ω * frobSq (da ω))) ^ 2 ≤ Qhom * Ada := by
      have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun ω ↦ Real.sqrt (p ω * velQ γ (e' ω) (v' ω)))
        (fun ω ↦ Real.sqrt (p ω * frobSq (da ω)))
      have hL : ∑ ω : Ω, Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) ^ 2 = Qhom := by
        refine Finset.sum_congr rfl fun ω _ ↦
          Real.sq_sqrt (mul_nonneg (hp ω) (velq_nonneg γ _ _))
      have hR : ∑ ω : Ω, Real.sqrt (p ω * frobSq (da ω)) ^ 2 = Ada := by
        refine Finset.sum_congr rfl fun ω _ ↦
          Real.sq_sqrt (mul_nonneg (hp ω) (frobsq_nonneg _))
      rw [hL, hR] at h
      exact h
    have hSumNonneg : 0 ≤ ∑ ω : Ω, Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) *
        Real.sqrt (p ω * frobSq (da ω)) :=
      Finset.sum_nonneg fun ω _ ↦ mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hSqLe : ∑ ω : Ω, Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) *
        Real.sqrt (p ω * frobSq (da ω)) ≤ Real.sqrt Qhom * Real.sqrt Ada := by
      rw [← Real.sqrt_mul hQnn]
      calc
        ∑ ω : Ω, Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) * Real.sqrt (p ω * frobSq (da ω))
          = Real.sqrt ((∑ ω : Ω, Real.sqrt (p ω * velQ γ (e' ω) (v' ω)) *
              Real.sqrt (p ω * frobSq (da ω))) ^ 2) := (Real.sqrt_sq hSumNonneg).symm
        _ ≤ Real.sqrt (Qhom * Ada) := Real.sqrt_le_sqrt hCSfin
    exact hSumPt.trans hSqLe
  have hTot : ∑ ω : Ω, p ω * velQ γ (e' ω) (v' ω - da ω) ≤
      (Real.sqrt Qhom + (4 / γ) * Real.sqrt Ada) ^ 2 := by
    have hExp : ∑ ω : Ω, p ω * velQ γ (e' ω) (v' ω - da ω) =
        Qhom + 2 * (4 / γ) * (∑ ω : Ω, p ω * frobInner (e' ω - (4 / γ) • v' ω) (da ω)) +
          (4 / γ) ^ 2 * Ada := by
      have h1 : ∀ ω : Ω, p ω * velQ γ (e' ω) (v' ω - da ω) =
          p ω * velQ γ (e' ω) (v' ω) +
            2 * (4 / γ) * (p ω * frobInner (e' ω - (4 / γ) • v' ω) (da ω)) +
            (4 / γ) ^ 2 * (p ω * frobSq (da ω)) := fun ω ↦ by rw [hShift ω]; ring
      simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
      rfl
    rw [hExp]
    have hRhs : (Real.sqrt Qhom + (4 / γ) * Real.sqrt Ada) ^ 2 =
        Qhom + 2 * (4 / γ) * (Real.sqrt Qhom * Real.sqrt Ada) + (4 / γ) ^ 2 * Ada := by
      have h1 := Real.sq_sqrt hQnn
      have h2 := Real.sq_sqrt hAnn
      nlinarith
    rw [hRhs]
    have hPos : 0 ≤ 2 * (4 / γ) := by positivity
    linarith [mul_le_mul_of_nonneg_left hCross hPos]
  have hRhsNN : 0 ≤ Real.sqrt Qhom + (4 / γ) * Real.sqrt Ada := by positivity
  calc
    Real.sqrt (∑ ω : Ω, p ω * velQ γ (e' ω) (v' ω - da ω))
      ≤ Real.sqrt ((Real.sqrt Qhom + (4 / γ) * Real.sqrt Ada) ^ 2) := Real.sqrt_le_sqrt hTot
    _ = Real.sqrt Qhom + (4 / γ) * Real.sqrt Ada := Real.sqrt_sq hRhsNN

/-- **Theorem U (Second-Order Steady-State Tracking & Prediction Bound):**
(1) Unrolls `q_{t+1} ≤ √(1 - γ/4) q_t + (4/γ) A_t` into the exact convolution sum;
(2) Under uniform acceleration `A_j ≤ Amax`, proves `q_t ≤ (1 - γ/8)^t q_0 + 32 Amax / γ²`;
(3) Proves the prediction-error energy bound `‖e + v‖_F² ≤ (26/16) Q_γ(e, v)` (`‖e + v‖_F ≤ (√26/4) √Q_γ`). -/
theorem vel_track {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ ≤ 1)
    (q A : ℕ → ℝ) (hq0 : 0 ≤ q 0) (hA : ∀ j, 0 ≤ A j)
    (hRec : ∀ t, q (t + 1) ≤ Real.sqrt (1 - γ / 4) * q t + (4 / γ) * A t) :
    let r := Real.sqrt (1 - γ / 4)
    (∀ t : ℕ, q t ≤ r ^ t * q 0 + (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) ∧
    (∀ Amax : ℝ, 0 ≤ Amax → (∀ j, A j ≤ Amax) →
      ∀ t : ℕ, q t ≤ (1 - γ / 8) ^ t * q 0 + 32 * Amax / γ ^ 2) ∧
    (∀ (e v : Matrix n m ℝ), frobSq (e + v) ≤ (26 / 16 : ℝ) * velQ γ e v) := by
  intro r
  have hrNN : 0 ≤ r := Real.sqrt_nonneg _
  have hrLe : r ≤ 1 - γ / 8 := by
    dsimp only [r]
    rw [Real.sqrt_le_iff]
    constructor <;> nlinarith [hγ0, hγ1]
  have hUnroll : ∀ t : ℕ,
      q t ≤ r ^ t * q 0 + (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      have h1 := hRec t
      have h2 : r * q t ≤ r * (r ^ t * q 0 +
          (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) :=
        mul_le_mul_of_nonneg_left ih hrNN
      have hSumShift : r * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j + A t =
          ∑ j ∈ Finset.range (t + 1), r ^ (t - j) * A j := by
        rw [Finset.sum_range_succ, Nat.sub_self, pow_zero, one_mul, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun j hj ↦ ?_
        have hlt : j < t := Finset.mem_range.mp hj
        have hexp : t - 1 - j + 1 = t - j := by omega
        calc
          r * (r ^ (t - 1 - j) * A j) = (r ^ (t - 1 - j) * r) * A j := by ring
          _ = r ^ (t - 1 - j + 1) * A j := by rw [pow_succ]
          _ = r ^ (t - j) * A j := by rw [hexp]
      calc
        q (t + 1) ≤ r * q t + (4 / γ) * A t := h1
        _ ≤ r * (r ^ t * q 0 + (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) +
              (4 / γ) * A t := by linarith
        _ = r ^ (t + 1) * q 0 +
              (4 / γ) * (r * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j + A t) := by
              rw [pow_succ]; ring
        _ = r ^ (t + 1) * q 0 + (4 / γ) * ∑ j ∈ Finset.range (t + 1), r ^ (t - j) * A j := by
              rw [hSumShift]
  refine ⟨hUnroll, ?_, ?_⟩
  · intro Amax hAmax hAle t
    have hBase : 0 ≤ 1 - γ / 8 := by linarith
    have hPow : r ^ t ≤ (1 - γ / 8) ^ t := pow_le_pow_left₀ hrNN hrLe t
    have hGeom : ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ≤ Amax * (8 / γ) := by
      have hTerm : ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ≤
          ∑ j ∈ Finset.range t, (1 - γ / 8) ^ (t - 1 - j) * Amax := by
        refine Finset.sum_le_sum fun j _ ↦ mul_le_mul (pow_le_pow_left₀ hrNN hrLe _) (hAle j)
          (hA j) (pow_nonneg hBase _)
      have hRev : ∑ j ∈ Finset.range t, (1 - γ / 8) ^ (t - 1 - j) =
          ∑ k ∈ Finset.range t, (1 - γ / 8) ^ k := by
        simpa using (Finset.sum_range_reflect (fun k ↦ (1 - γ / 8) ^ k) t)
      have hGeoSum : ∑ k ∈ Finset.range t, (1 - γ / 8) ^ k ≤ 8 / γ := by
        have hId := geom_sum_mul (1 - γ / 8) t
        have hSub : 1 - γ / 8 - 1 = -(γ / 8) := by ring
        rw [hSub] at hId
        have hPowNN : 0 ≤ (1 - γ / 8) ^ t := pow_nonneg hBase t
        have h8 : 0 < γ / 8 := by linarith
        have hMul : (∑ k ∈ Finset.range t, (1 - γ / 8) ^ k) * (γ / 8) = 1 - (1 - γ / 8) ^ t := by
          linarith
        have hLe1 : (∑ k ∈ Finset.range t, (1 - γ / 8) ^ k) * (γ / 8) ≤ 1 := by linarith
        rw [le_div_iff₀ hγ0]
        linarith
      calc
        ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j
          ≤ (∑ j ∈ Finset.range t, (1 - γ / 8) ^ (t - 1 - j)) * Amax := by
              rw [Finset.sum_mul]; exact hTerm
        _ = (∑ k ∈ Finset.range t, (1 - γ / 8) ^ k) * Amax := by rw [hRev]
        _ ≤ (8 / γ) * Amax := mul_le_mul_of_nonneg_right hGeoSum hAmax
        _ = Amax * (8 / γ) := mul_comm _ _
    have h4 : 0 ≤ 4 / γ := by positivity
    have h1 := hUnroll t
    have h2 : r ^ t * q 0 ≤ (1 - γ / 8) ^ t * q 0 := mul_le_mul_of_nonneg_right hPow hq0
    have h3 : (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ≤ 32 * Amax / γ ^ 2 := by
      have hm := mul_le_mul_of_nonneg_left hGeom h4
      have hEq : (4 / γ) * (Amax * (8 / γ)) = 32 * Amax / γ ^ 2 := by field_simp [hγ0.ne']; ring
      linarith
    linarith
  · intro e v
    set w : Matrix n m ℝ := e - (4 / γ) • v
    have hEV : e + v = (1 + γ / 4) • e - (γ / 4) • w := by
      dsimp only [w]
      rw [add_smul, one_smul, smul_sub, smul_smul]
      have hc : (γ / 4) * (4 / γ) = 1 := by field_simp [hγ0.ne']
      rw [hc, one_smul]
      abel
    have hExp : frobSq (e + v) =
        (1 + γ / 4) ^ 2 * frobSq e - 2 * ((1 + γ / 4) * (γ / 4)) * frobInner e w +
          (γ / 4) ^ 2 * frobSq w := by
      rw [hEV, frobsq_sub, frob_smull, frob_smulr, frobsq_smul, frobsq_smul]
      ring
    have hQuad : 0 ≤ frobSq ((γ / 4) • e + (1 + γ / 4) • w) := frobsq_nonneg _
    rw [frobsq_add, frob_smull, frob_smulr, frobsq_smul, frobsq_smul] at hQuad
    have hCS : frobSq (e + v) ≤ ((1 + γ / 4) ^ 2 + (γ / 4) ^ 2) * velQ γ e v := by
      unfold velQ
      change frobSq (e + v) ≤ ((1 + γ / 4) ^ 2 + (γ / 4) ^ 2) * (frobSq e + frobSq w)
      nlinarith [hExp, hQuad]
    have hCoef : (1 + γ / 4) ^ 2 + (γ / 4) ^ 2 ≤ (26 / 16 : ℝ) := by nlinarith [hγ0, hγ1]
    exact hCS.trans (mul_le_mul_of_nonneg_right hCoef (velq_nonneg γ e v))

/-! ### 4. Rank Excitation Cap (`rank_cap`) & Time-Varying Metric Stability (`drift_stab`) -/

/-- **Eigenvalue-Free Rank Excitation Cap (`rank_cap`):**
For any rank-`r` regularized block operator `P = Z (Zᵀ Z + λ I_r)⁻¹ Zᵀ` (`λ > 0`),
(1) `tr(2 P - P²) = r - λ² ‖(Zᵀ Z + λ I_r)⁻¹‖_F² ≤ r` identically;
(2) Under any finite probability distribution obeying `𝔼[2 P - P²] ⪰ γ I_n`, `γ ≤ r / n`. -/
theorem rank_cap [DecidableEq n] [DecidableEq r] (Z : Ω → Matrix n r ℝ) {lam : ℝ} (hlam : 0 < lam)
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) (hsum : ∑ ω : Ω, p ω = 1)
    {γ : ℝ} (hn : 0 < Fintype.card n)
    (hPE : (∑ ω : Ω, p ω • (2 • regProj (Z ω) lam - regProj (Z ω) lam * regProj (Z ω) lam) -
      γ • (1 : Matrix n n ℝ)).PosSemidef) :
    (∀ ω : Ω, (2 • regProj (Z ω) lam - regProj (Z ω) lam * regProj (Z ω) lam).trace ≤
      (Fintype.card r : ℝ)) ∧
    γ ≤ (Fintype.card r : ℝ) / (Fintype.card n : ℝ) := by
  have hTr : ∀ ω : Ω,
      (2 • regProj (Z ω) lam - regProj (Z ω) lam * regProj (Z ω) lam).trace ≤
        (Fintype.card r : ℝ) := by
    intro ω
    set A := (Z ω)ᵀ * Z ω
    set K := A + lam • (1 : Matrix r r ℝ)
    have hK : K.PosDef := regk_pd (Z ω) hlam
    set P := regProj (Z ω) lam
    have hA : A = K - lam • (1 : Matrix r r ℝ) := by simp [K]
    have hKA : K⁻¹ * A = 1 - lam • K⁻¹ := by
      rw [hA, Matrix.mul_sub, pd_invmul hK, Matrix.mul_smul, Matrix.mul_one]
    have hTrP : P.trace = (K⁻¹ * A).trace := by
      unfold P regProj
      calc
        (Z ω * K⁻¹ * (Z ω)ᵀ).trace = ((Z ω)ᵀ * (Z ω * K⁻¹)).trace := Matrix.trace_mul_comm _ _
        _ = (A * K⁻¹).trace := by rw [← Matrix.mul_assoc]
        _ = (K⁻¹ * A).trace := Matrix.trace_mul_comm _ _
    have hTrP2 : (P * P).trace = ((K⁻¹ * A) * (K⁻¹ * A)).trace := by
      unfold P regProj
      calc
        (Z ω * K⁻¹ * (Z ω)ᵀ * (Z ω * K⁻¹ * (Z ω)ᵀ)).trace
          = ((Z ω)ᵀ * (Z ω * K⁻¹ * (Z ω)ᵀ * (Z ω * K⁻¹))).trace := by
              rw [← Matrix.mul_assoc (Z ω * K⁻¹ * (Z ω)ᵀ) (Z ω * K⁻¹) (Z ω)ᵀ,
                Matrix.trace_mul_comm]
        _ = ((A * K⁻¹ * A) * K⁻¹).trace := by simp only [A, Matrix.mul_assoc]
        _ = (K⁻¹ * (A * K⁻¹ * A)).trace := Matrix.trace_mul_comm _ _
        _ = ((K⁻¹ * A) * (K⁻¹ * A)).trace := by simp only [Matrix.mul_assoc]
    have hPoly : (2 : ℝ) • (K⁻¹ * A) - (K⁻¹ * A) * (K⁻¹ * A) =
        (1 : Matrix r r ℝ) - (lam ^ 2) • ((K⁻¹)ᵀ * K⁻¹) := by
      rw [hKA, inv_symm hK]
      rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
        Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_smul, smul_sub, smul_smul,
        smul_smul, sq]
      have h2l : (2 : ℝ) • (lam • K⁻¹) = (2 * lam) • K⁻¹ := smul_smul 2 lam K⁻¹
      have h21 : (2 : ℝ) • (1 : Matrix r r ℝ) = 1 + 1 := by
        rw [show (2 : ℝ) = 1 + 1 by norm_num, add_smul, one_smul]
      have h2k : lam • K⁻¹ + lam • K⁻¹ = (2 * lam) • K⁻¹ := by
        rw [← add_smul]; congr 1; ring
      rw [h21]
      calc
        1 + 1 - (2 * lam) • K⁻¹ - (1 - lam • K⁻¹ - (lam • K⁻¹ - (lam * lam) • (K⁻¹ * K⁻¹)))
          = 1 - (2 * lam) • K⁻¹ + (lam • K⁻¹ + lam • K⁻¹) - (lam * lam) • (K⁻¹ * K⁻¹) := by abel
        _ = 1 - (lam * lam) • (K⁻¹ * K⁻¹) := by rw [h2k]; abel
    have hEq : (2 • P - P * P).trace = (Fintype.card r : ℝ) - lam ^ 2 * frobSq K⁻¹ := by
      rw [Matrix.trace_sub, Matrix.trace_smul, hTrP, hTrP2]
      have h1 : (2 : ℕ) • (K⁻¹ * A).trace - ((K⁻¹ * A) * (K⁻¹ * A)).trace =
          ((2 : ℝ) • (K⁻¹ * A) - (K⁻¹ * A) * (K⁻¹ * A)).trace := by
        rw [Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul, nsmul_eq_mul]
        norm_num
      rw [h1, hPoly, Matrix.trace_sub, Matrix.trace_one, Matrix.trace_smul, smul_eq_mul]
      rfl
    rw [hEq]
    have hnn : 0 ≤ lam ^ 2 * frobSq K⁻¹ := mul_nonneg (sq_nonneg lam) (frobsq_nonneg K⁻¹)
    linarith
  refine ⟨hTr, ?_⟩
  have hTrPos : 0 ≤ (∑ ω : Ω, p ω • (2 • regProj (Z ω) lam -
      regProj (Z ω) lam * regProj (Z ω) lam) - γ • (1 : Matrix n n ℝ)).trace := by
    have hDiag : ∀ i : n, 0 ≤ (∑ ω : Ω, p ω • (2 • regProj (Z ω) lam -
        regProj (Z ω) lam * regProj (Z ω) lam) - γ • (1 : Matrix n n ℝ)) i i := fun i ↦ by
      have hq := psd_quad hPE (Pi.single i 1)
      simpa [Matrix.mulVec_single, dotProduct_single] using hq
    exact Finset.sum_nonneg fun i _ ↦ hDiag i
  rw [Matrix.trace_sub, Matrix.trace_sum, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul] at hTrPos
  have hSumLe : ∑ ω : Ω, (p ω • (2 • regProj (Z ω) lam -
      regProj (Z ω) lam * regProj (Z ω) lam)).trace ≤ (Fintype.card r : ℝ) := by
    have h1 : ∑ ω : Ω, (p ω • (2 • regProj (Z ω) lam -
        regProj (Z ω) lam * regProj (Z ω) lam)).trace =
        ∑ ω : Ω, p ω * (2 • regProj (Z ω) lam - regProj (Z ω) lam * regProj (Z ω) lam).trace := by
      refine Finset.sum_congr rfl fun ω _ ↦ by rw [Matrix.trace_smul, smul_eq_mul]
    rw [h1]
    calc
      ∑ ω : Ω, p ω * (2 • regProj (Z ω) lam - regProj (Z ω) lam * regProj (Z ω) lam).trace
        ≤ ∑ ω : Ω, p ω * (Fintype.card r : ℝ) :=
            Finset.sum_le_sum fun ω _ ↦ mul_le_mul_of_nonneg_left (hTr ω) (hp ω)
      _ = (Fintype.card r : ℝ) := by rw [← Finset.sum_mul, hsum, one_mul]
  have hnPos : (0 : ℝ) < Fintype.card n := Nat.cast_pos.mpr hn
  rw [le_div_iff₀ hnPos]
  linarith

/-- **Time-Varying Covariance Stability (`drift_stab`):**
Under metric drift `S₁ ⪯ (1 + δ) S₀` (`δ ≥ 0`), `Q_{S₁, γ}(E, V) ≤ (1 + δ) Q_{S₀, γ}(E, V)`,
and the coupled homogeneous contraction factor satisfies
`(1 + δ)(1 - γ / 4) < 1 ↔ δ < γ / (4 - γ)` for all `0 < γ ≤ 1`. -/
theorem drift_stab [DecidableEq n] {S₀ S₁ : Matrix n n ℝ} {δ γ : ℝ} (_hγ0 : 0 < γ)
    (hγ1 : γ ≤ 1) (hDrift : ((1 + δ) • S₀ - S₁).PosSemidef) (E V : Matrix n m ℝ) :
    svelq S₁ γ E V ≤ (1 + δ) * svelq S₀ γ E V ∧
    ((1 + δ) * (1 - γ / 4) < 1 ↔ δ < γ / (4 - γ)) := by
  have hMono : ∀ A : Matrix n m ℝ, leftSq S₁ A ≤ (1 + δ) * leftSq S₀ A := by
    intro A
    have hnn := left_nonneg hDrift A
    unfold leftSq at hnn ⊢
    have hEq : Aᵀ * ((1 + δ) • S₀ - S₁) * A = (1 + δ) • (Aᵀ * S₀ * A) - Aᵀ * S₁ * A := by
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul]
    rw [hEq, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] at hnn
    linarith
  refine ⟨?_, ?_⟩
  · unfold svelq
    linarith [hMono E, hMono (E - (4 / γ) • V)]
  · have hDen : 0 < 4 - γ := by linarith
    rw [lt_div_iff₀ hDen]
    constructor <;> intro h <;> nlinarith

/-! ### 5. Rademacher Activation-Distribution Whitening Separation (`spike_rate`) -/

/-- Sign entry `±1` for a Boolean Rademacher draw `b : Fin k → Bool`. -/
def radSign {k : ℕ} (b : Fin k → Bool) (i : Fin k) : ℝ :=
  if b i then 1 else -1

/-- Spiked diagonal covariance `S = diag(κ, 1, ..., 1)` on `Fin k`. -/
def spikeDiag (k : ℕ) (κ : ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  diagonal fun i : Fin k ↦ if i.val = 0 then κ else 1

/-- **Theorem V (Exact Rademacher Activation-Distribution Whitening Separation):**
On `S = diag(κ, 1, ..., 1)` (`k ≥ 2`, `κ ≥ 1`, `λ > 0`) with uniform Rademacher observations
`x(b) = S^{1/2} ξ(b)`:
(1) Raw expected dissipation is `𝔼[2 P_raw - P_raw²] = ((κ + k - 1 + 2 λ)/(κ + k - 1 + λ)²) S`,
    whose minimum eigenvalue is `γ_raw = (κ + k - 1 + 2 λ)/(κ + k - 1 + λ)²`;
(2) Whitened expected dissipation is `𝔼[2 P_white - P_white²] = ((k + 2 λ)/(k + λ)²) I`,
    whose minimum eigenvalue is `γ_white = (k + 2 λ)/(k + λ)²`;
(3) Their ratio satisfies `γ_white * (κ + k - 1) ≤ γ_white / γ_raw ≤ γ_white * (κ + k - 1 + λ)`
    (exact `Θ(κ)` whitening speedup, reducing to `(κ + 1) / 2` at `k = 2, λ → 0`). -/
theorem spike_rate {k : ℕ} (hk : 2 ≤ k) {κ lam : ℝ} (hκ : 1 ≤ κ) (hlam : 0 < lam) :
    let p : (Fin k → Bool) → ℝ := fun _ ↦ ((2 : ℝ) ^ k)⁻¹
    let xCol : (Fin k → Bool) → Matrix (Fin k) (Fin 1) ℝ :=
      fun b ↦ Matrix.of fun i _ ↦ (if i.val = 0 then Real.sqrt κ else 1) * radSign b i
    let zCol : (Fin k → Bool) → Matrix (Fin k) (Fin 1) ℝ :=
      fun b ↦ Matrix.of fun i _ ↦ radSign b i
    let γraw : ℝ := (κ + (k : ℝ) - 1 + 2 * lam) / (κ + (k : ℝ) - 1 + lam) ^ 2
    let γwhite : ℝ := ((k : ℝ) + 2 * lam) / ((k : ℝ) + lam) ^ 2
    (∑ b : Fin k → Bool, p b • (2 • regProj (xCol b) lam -
        regProj (xCol b) lam * regProj (xCol b) lam) = γraw • spikeDiag k κ) ∧
    (∑ b : Fin k → Bool, p b • (2 • regProj (zCol b) lam -
        regProj (zCol b) lam * regProj (zCol b) lam) = γwhite • (1 : Matrix (Fin k) (Fin k) ℝ)) ∧
    (γwhite * (κ + (k : ℝ) - 1) ≤ γwhite / γraw ∧
      γwhite / γraw ≤ γwhite * (κ + (k : ℝ) - 1 + lam)) := by
  intro p xCol zCol γraw γwhite
  have hkPos : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
  have h2k : (2 : ℝ) ^ k ≠ 0 := by positivity
  have hSignSq : ∀ (b : Fin k → Bool) (i : Fin k), radSign b i * radSign b i = 1 := by
    intro b i; unfold radSign; cases b i <;> norm_num
  have hRadSum : ∀ i j : Fin k,
      ∑ b : Fin k → Bool, radSign b i * radSign b j = if i = j then (2 : ℝ) ^ k else 0 := by
    intro i j
    by_cases hij : i = j
    · subst hij
      simp only [hSignSq, ↓reduceIte, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
        Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul, mul_one, Nat.cast_pow, Nat.cast_ofNat]
    · simp only [hij, ↓reduceIte]
      let flip : (Fin k → Bool) ≃ (Fin k → Bool) :=
        { toFun := fun b ↦ Function.update b i (! b i)
          invFun := fun b ↦ Function.update b i (! b i)
          left_inv := fun b ↦ by
            funext t
            by_cases ht : t = i
            · subst ht; simp
            · simp [Function.update_of_ne ht]
          right_inv := fun b ↦ by
            funext t
            by_cases ht : t = i
            · subst ht; simp
            · simp [Function.update_of_ne ht] }
      have hNeg : ∑ b : Fin k → Bool, radSign b i * radSign b j =
          -(∑ b : Fin k → Bool, radSign b i * radSign b j) := by
        calc
          ∑ b : Fin k → Bool, radSign b i * radSign b j
            = ∑ b : Fin k → Bool, radSign (flip b) i * radSign (flip b) j :=
                (Equiv.sum_comp flip (fun b ↦ radSign b i * radSign b j)).symm
          _ = ∑ b : Fin k → Bool, -(radSign b i * radSign b j) := by
                refine Finset.sum_congr rfl fun b _ ↦ ?_
                have h1 : radSign (flip b) i = -radSign b i := by
                  simp only [flip, radSign, Equiv.coe_fn_mk, Function.update_self]
                  cases b i <;> norm_num
                have h2 : radSign (flip b) j = radSign b j := by
                  simp only [flip, radSign, Equiv.coe_fn_mk,
                    Function.update_of_ne (Ne.symm hij)]
                rw [h1, h2]; ring
          _ = -(∑ b : Fin k → Bool, radSign b i * radSign b j) :=
                Finset.sum_neg_distrib (fun b ↦ radSign b i * radSign b j)
      linarith
  have hRank1 : ∀ (v : Matrix (Fin k) (Fin 1) ℝ) (q : ℝ),
      (∑ i : Fin k, (v i 0) ^ 2 = q) → 0 ≤ q →
      2 • regProj v lam - regProj v lam * regProj v lam =
        ((q + 2 * lam) / (q + lam) ^ 2) • (v * vᵀ) := by
    intro v q hq hqnn
    have hql : 0 < q + lam := by linarith
    have hK1 : vᵀ * v + lam • (1 : Matrix (Fin 1) (Fin 1) ℝ) =
        (q + lam) • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
      ext a b
      fin_cases a; fin_cases b
      simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply,
        Matrix.one_apply_eq, smul_eq_mul, mul_one]
      have : ∑ i : Fin k, v i 0 * v i 0 = q := by simpa [sq] using hq
      change (∑ i : Fin k, v i 0 * v i 0) + lam = q + lam
      linarith
    have hKinv : (vᵀ * v + lam • (1 : Matrix (Fin 1) (Fin 1) ℝ))⁻¹ =
        (q + lam)⁻¹ • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
      rw [hK1]
      have hMul : ((q + lam) • (1 : Matrix (Fin 1) (Fin 1) ℝ)) *
          ((q + lam)⁻¹ • (1 : Matrix (Fin 1) (Fin 1) ℝ)) = 1 := by
        rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
          mul_inv_cancel₀ hql.ne', one_smul]
      have hUnit : IsUnit (((q + lam) • (1 : Matrix (Fin 1) (Fin 1) ℝ)).det) := by
        simp [hql.ne']
      calc
        ((q + lam) • (1 : Matrix (Fin 1) (Fin 1) ℝ))⁻¹
          = ((q + lam) • 1)⁻¹ * (((q + lam) • 1) * ((q + lam)⁻¹ • 1)) := by
              rw [hMul, Matrix.mul_one]
        _ = (((q + lam) • 1)⁻¹ * ((q + lam) • 1)) * ((q + lam)⁻¹ • 1) :=
              (Matrix.mul_assoc _ _ _).symm
        _ = (q + lam)⁻¹ • 1 := by rw [Matrix.nonsing_inv_mul _ hUnit, Matrix.one_mul]
    have hP : regProj v lam = (q + lam)⁻¹ • (v * vᵀ) := by
      unfold regProj
      rw [hKinv, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
    have hVV : vᵀ * v = q • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
      ext a b; fin_cases a; fin_cases b
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply_eq,
        smul_eq_mul, mul_one]
      simpa [sq] using hq
    have hP2 : regProj v lam * regProj v lam = (q / (q + lam) ^ 2) • (v * vᵀ) := by
      rw [hP, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
      have hM : (v * vᵀ) * (v * vᵀ) = q • (v * vᵀ) := by
        calc
          (v * vᵀ) * (v * vᵀ) = v * (vᵀ * v) * vᵀ := by simp only [Matrix.mul_assoc]
          _ = v * (q • (1 : Matrix (Fin 1) (Fin 1) ℝ)) * vᵀ := by rw [hVV]
          _ = q • (v * vᵀ) := by rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
      rw [hM, smul_smul]
      congr 1
      field_simp [hql.ne']
    rw [hP2, hP]
    have h2 : (2 : ℕ) • ((q + lam)⁻¹ • (v * vᵀ)) = ((2 : ℝ) * (q + lam)⁻¹) • (v * vᵀ) := by
      rw [two_smul, ← add_smul]; ring_nf
    rw [h2, ← sub_smul]
    congr 1
    field_simp [hql.ne']
    ring
  have hXnorm : ∀ b : Fin k → Bool, ∑ i : Fin k, (xCol b i 0) ^ 2 = κ + (k : ℝ) - 1 := by
    intro b
    have hTerm : ∀ i : Fin k, (xCol b i 0) ^ 2 = if i.val = 0 then κ else 1 := by
      intro i
      dsimp only [xCol]
      simp only [Matrix.of_apply, mul_pow]
      have hs : (radSign b i) ^ 2 = 1 := by rw [sq, hSignSq]
      rw [hs, mul_one]
      split_ifs
      · exact Real.sq_sqrt (by linarith)
      · norm_num
    simp_rw [hTerm]
    have h0 : (⟨0, by omega⟩ : Fin k) ∈ (Finset.univ : Finset (Fin k)) := Finset.mem_univ _
    rw [← Finset.add_sum_erase _ _ h0]
    simp only [↓reduceIte]
    have hRest : ∑ x ∈ Finset.univ.erase (⟨0, by omega⟩ : Fin k),
        (if x.val = 0 then κ else 1) = (k : ℝ) - 1 := by
      have hEq : ∀ x ∈ Finset.univ.erase (⟨0, by omega⟩ : Fin k),
          (if x.val = 0 then κ else 1) = (1 : ℝ) := by
        intro x hx
        have hne : x ≠ ⟨0, by omega⟩ := (Finset.mem_erase.mp hx).1
        have hv : x.val ≠ 0 := fun h ↦ hne (Fin.ext h)
        simp [hv]
      rw [Finset.sum_congr rfl hEq, Finset.sum_const, Finset.card_erase_of_mem h0,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
        Nat.cast_sub (by omega : 1 ≤ k), Nat.cast_one]
    rw [hRest]; ring
  have hZnorm : ∀ b : Fin k → Bool, ∑ i : Fin k, (zCol b i 0) ^ 2 = (k : ℝ) := by
    intro b
    have hTerm : ∀ i : Fin k, (zCol b i 0) ^ 2 = 1 := fun i ↦ by
      dsimp only [zCol]; simp only [Matrix.of_apply, sq, hSignSq]
    simp_rw [hTerm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  refine ⟨?_, ?_, ?_⟩
  · have hEq : ∀ b : Fin k → Bool,
        p b • (2 • regProj (xCol b) lam - regProj (xCol b) lam * regProj (xCol b) lam) =
          γraw • (p b • (xCol b * (xCol b)ᵀ)) := fun b ↦ by
      rw [hRank1 (xCol b) (κ + (k : ℝ) - 1) (hXnorm b) (by linarith), smul_smul, smul_smul,
        mul_comm]
    simp_rw [hEq, ← Finset.smul_sum]
    congr 1
    ext i j
    simp only [Matrix.sum_apply, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Fin.sum_univ_one, xCol, Matrix.of_apply, smul_eq_mul, spikeDiag, diagonal_apply]
    have hFact : ∑ b : Fin k → Bool,
        p b * (((if i.val = 0 then Real.sqrt κ else 1) * radSign b i) *
          ((if j.val = 0 then Real.sqrt κ else 1) * radSign b j)) =
        ((2 : ℝ) ^ k)⁻¹ * (if i.val = 0 then Real.sqrt κ else 1) *
          (if j.val = 0 then Real.sqrt κ else 1) *
          ∑ b : Fin k → Bool, radSign b i * radSign b j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ ↦ by dsimp only [p]; ring
    rw [hFact, hRadSum i j]
    by_cases hij : i = j
    · subst hij
      simp only [↓reduceIte]
      have hcancel : ((2 : ℝ) ^ k)⁻¹ * (if i.val = 0 then Real.sqrt κ else 1) *
          (if i.val = 0 then Real.sqrt κ else 1) * (2 : ℝ) ^ k =
          (if i.val = 0 then Real.sqrt κ else 1) ^ 2 := by
        field_simp [h2k]
      rw [hcancel]
      split_ifs
      · exact Real.sq_sqrt (by linarith)
      · norm_num
    · simp [hij]
  · have hEq : ∀ b : Fin k → Bool,
        p b • (2 • regProj (zCol b) lam - regProj (zCol b) lam * regProj (zCol b) lam) =
          γwhite • (p b • (zCol b * (zCol b)ᵀ)) := fun b ↦ by
      rw [hRank1 (zCol b) (k : ℝ) (hZnorm b) hkPos.le, smul_smul, smul_smul, mul_comm]
    simp_rw [hEq, ← Finset.smul_sum]
    congr 1
    ext i j
    simp only [Matrix.sum_apply, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Fin.sum_univ_one, zCol, Matrix.of_apply, smul_eq_mul, Matrix.one_apply]
    have hFact : ∑ b : Fin k → Bool, p b * (radSign b i * radSign b j) =
        ((2 : ℝ) ^ k)⁻¹ * ∑ b : Fin k → Bool, radSign b i * radSign b j := by
      rw [Finset.mul_sum]
    rw [hFact, hRadSum i j]
    by_cases hij : i = j
    · simp [hij]
    · simp [hij]
  · set q : ℝ := κ + (k : ℝ) - 1
    have hqPos : 0 < q := by linarith
    have hql : 0 < q + lam := by linarith
    have hq2l : 0 < q + 2 * lam := by linarith
    have hgwPos : 0 < γwhite := by dsimp only [γwhite]; positivity
    have hgrPos : 0 < γraw := by dsimp only [γraw]; positivity
    have hInv : γraw⁻¹ = q + lam ^ 2 / (q + 2 * lam) := by
      have hgrEq : γraw = (q + 2 * lam) / (q + lam) ^ 2 := rfl
      rw [hgrEq, inv_div]
      field_simp [hq2l.ne']
      ring
    have hRatio : γwhite / γraw = γwhite * (q + lam ^ 2 / (q + 2 * lam)) := by
      rw [div_eq_mul_inv, hInv]
    have hRemNN : 0 ≤ lam ^ 2 / (q + 2 * lam) := by positivity
    have hRemLe : lam ^ 2 / (q + 2 * lam) ≤ lam := by
      rw [div_le_iff₀ hq2l]
      nlinarith [hqPos, hlam]
    rw [hRatio]
    constructor <;> nlinarith [hgwPos, hRemNN, hRemLe]

/-! ### 6. Non-Circular Closed-Loop Nonconvex Descent (`closed_step`, `closed_loop`) -/

/-- Matrix-level one-step smooth descent bridge connecting actual `W_{t+1} = W_t - η P_t Ĝ_t`
with an SPD left/right preconditioner `p I ⪯ P_t ⪯ q I` and forward-statistical target map `A_t`
directly to the polarization inequality of `closed_loop`. -/
theorem closed_step {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (P : E →ₗ[ℝ] E) {p q ell η θ K : ℝ}
    (hp : 0 < p) (_hq : 0 < q) (hell : 0 ≤ ell) (hη : 0 < η) (_hθ : 0 ≤ θ) (_hK : 0 ≤ K)
    (hSym : ∀ x y, inner ℝ x (P y) = inner ℝ (P x) y)
    (hLo : ∀ x, p * ‖x‖ ^ 2 ≤ inner ℝ x (P x))
    (hHi : ∀ x, ‖P x‖ ^ 2 ≤ q * inner ℝ x (P x))
    (F0 F1 : ℝ) (G Ghat A_ideal : E) (b : ℝ) (_hb : 0 ≤ b)
    (hSmooth : F1 ≤ F0 - η * inner ℝ G (P Ghat) + (ell * η ^ 2 / 2) * ‖P Ghat‖ ^ 2)
    (hBias : inner ℝ (A_ideal - G) (P (A_ideal - G)) ≤ θ ^ 2 * inner ℝ G (P G))
    (hSens : inner ℝ (Ghat - A_ideal) (P (Ghat - A_ideal)) ≤ K ^ 2 * b ^ 2) :
    F1 ≤ F0 - (η / 2) * ((1 - 2 * θ ^ 2) * inner ℝ G (P G) +
      (1 - η * ell * q) * inner ℝ Ghat (P Ghat) - 2 * K ^ 2 * b ^ 2) := by
  have hPnn : ∀ x, 0 ≤ inner ℝ x (P x) := fun x ↦ (mul_nonneg hp.le (sq_nonneg ‖x‖)).trans (hLo x)
  have hCrossSym : ∀ x y, inner ℝ x (P y) = inner ℝ y (P x) := fun x y ↦ by
    rw [hSym x y, real_inner_comm]
  have hTri : inner ℝ (Ghat - G) (P (Ghat - G)) ≤
      2 * inner ℝ (Ghat - A_ideal) (P (Ghat - A_ideal)) +
        2 * inner ℝ (A_ideal - G) (P (A_ideal - G)) := by
    set u := Ghat - A_ideal
    set v := A_ideal - G
    have hsum : Ghat - G = u + v := by dsimp only [u, v]; abel
    have hnn : 0 ≤ inner ℝ (u - v) (P (u - v)) := hPnn (u - v)
    have h1 : inner ℝ (u + v) (P (u + v)) =
        inner ℝ u (P u) + 2 * inner ℝ u (P v) + inner ℝ v (P v) := by
      rw [map_add, inner_add_left, inner_add_right, inner_add_right, hCrossSym v u]
      ring
    have h2 : inner ℝ (u - v) (P (u - v)) =
        inner ℝ u (P u) - 2 * inner ℝ u (P v) + inner ℝ v (P v) := by
      rw [map_sub, inner_sub_left, inner_sub_right, inner_sub_right, hCrossSym v u]
      ring
    rw [hsum, h1]; linarith
  have hPol : 2 * inner ℝ G (P Ghat) =
      inner ℝ G (P G) + inner ℝ Ghat (P Ghat) - inner ℝ (Ghat - G) (P (Ghat - G)) := by
    have hExp : inner ℝ (Ghat - G) (P (Ghat - G)) =
        inner ℝ Ghat (P Ghat) - 2 * inner ℝ G (P Ghat) + inner ℝ G (P G) := by
      rw [map_sub, inner_sub_left, inner_sub_right, inner_sub_right, hCrossSym Ghat G]
      ring
    linarith
  have hQuad : (ell * η ^ 2 / 2) * ‖P Ghat‖ ^ 2 ≤
      (ell * η ^ 2 / 2) * (q * inner ℝ Ghat (P Ghat)) :=
    mul_le_mul_of_nonneg_left (hHi Ghat) (by positivity)
  nlinarith [hSmooth, hPol, hTri, hBias, hSens, hQuad, hη]

/-- **Theorem W (Non-Circular Closed-Loop Tracking-to-Nonconvex-Descent Theorem):**
Couples the whitened regularized Kaczmarz velocity tracker directly with smooth matrix
optimization over horizon `N ≥ 1` WITHOUT assuming an exogenous relative tracking error:
if `η ℓ q + 16384 K² R² q η² / γ⁴ ≤ 1`, then
`(1 / N) ∑_{t < N} g_t² ≤ (2 (F₀ - F_*) / η + 16 K² Q₀ / γ) / (N (1 - 2 θ²))`. -/
theorem closed_loop (N : ℕ) (hN : 1 ≤ N)
    {η ell q γ θ K R Q0 Fstar : ℝ}
    (hη : 0 < η) (_hq : 0 < q) (hγ0 : 0 < γ) (hγ1 : γ ≤ 1)
    (hθ : 1 - 2 * θ ^ 2 > 0) (_hK : 0 ≤ K) (_hR : 0 ≤ R) (hQ0 : 0 ≤ Q0)
    (F g h b A : ℕ → ℝ)
    (hFmin : Fstar ≤ F N)
    (hb : ∀ t, 0 ≤ b t)
    (_hAnn : ∀ j, 0 ≤ A j)
    (hStep : ∀ t, t < N →
      F (t + 1) ≤ F t - (η / 2) *
        ((1 - 2 * θ ^ 2) * g t ^ 2 + (1 - η * ell * q) * h t ^ 2 - 2 * K ^ 2 * b t ^ 2))
    (hTrack : ∀ t, t < N →
      b t ≤ Real.sqrt (1 - γ / 4) ^ t * Real.sqrt Q0 +
        (4 / γ) * ∑ j ∈ Finset.range t, Real.sqrt (1 - γ / 4) ^ (t - 1 - j) * A j)
    (hAcc : ∑ j ∈ Finset.range (N - 1), A j ^ 2 ≤
      4 * R ^ 2 * q * η ^ 2 * ∑ t ∈ Finset.range N, h t ^ 2)
    (hEtaCond : η * ell * q + 16384 * K ^ 2 * R ^ 2 * q * η ^ 2 / γ ^ 4 ≤ 1) :
    (∑ t ∈ Finset.range N, g t ^ 2) / (N : ℝ) ≤
      (2 * (F 0 - Fstar) / η + 16 * K ^ 2 * Q0 / γ) / ((N : ℝ) * (1 - 2 * θ ^ 2)) := by
  set r : ℝ := Real.sqrt (1 - γ / 4)
  have hrNN : 0 ≤ r := Real.sqrt_nonneg _
  have hrSq : r ^ 2 = 1 - γ / 4 := Real.sq_sqrt (by linarith)
  have hrLe : r ≤ 1 - γ / 8 := by
    dsimp only [r]
    rw [Real.sqrt_le_iff]
    constructor <;> nlinarith [hγ0, hγ1]
  have h1mr : γ / 8 ≤ 1 - r := by linarith
  have h1mrPos : 0 < 1 - r := by linarith
  have hInvLe : 1 / (1 - r) ≤ 8 / γ := by
    rw [div_le_div_iff₀ h1mrPos hγ0]
    linarith
  have hGeoR : ∀ M : ℕ, ∑ k ∈ Finset.range M, r ^ k ≤ 1 / (1 - r) := by
    intro M
    have hId := geom_sum_mul r M
    have hPowNN : 0 ≤ r ^ M := pow_nonneg hrNN M
    have hMul : (∑ k ∈ Finset.range M, r ^ k) * (1 - r) = 1 - r ^ M := by linarith
    rw [le_div_iff₀ h1mrPos]
    linarith
  have hGeoR2 : ∑ t ∈ Finset.range N, (r ^ 2) ^ t ≤ 4 / γ := by
    have hId := geom_sum_mul (r ^ 2) N
    have hPowNN : 0 ≤ (r ^ 2) ^ N := pow_nonneg (sq_nonneg r) N
    have hMul : (∑ t ∈ Finset.range N, (r ^ 2) ^ t) * (γ / 4) = 1 - (r ^ 2) ^ N := by
      rw [hrSq] at hId ⊢; linarith
    rw [le_div_iff₀ hγ0]
    linarith
  have hBsq : ∀ t, t < N →
      b t ^ 2 ≤ 2 * (r ^ 2) ^ t * Q0 +
        (32 / γ ^ 2) * (1 / (1 - r)) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 := by
    intro t ht
    have hbt := hTrack t ht
    have hSq : b t ^ 2 ≤ (r ^ t * Real.sqrt Q0 +
        (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) ^ 2 :=
      pow_le_pow_left₀ (hb t) hbt 2
    have hTwo : (r ^ t * Real.sqrt Q0 +
        (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) ^ 2 ≤
        2 * (r ^ t * Real.sqrt Q0) ^ 2 +
          2 * ((4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) ^ 2 := by
      nlinarith [sq_nonneg (r ^ t * Real.sqrt Q0 -
        (4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j)]
    have hTerm1 : 2 * (r ^ t * Real.sqrt Q0) ^ 2 = 2 * (r ^ 2) ^ t * Q0 := by
      rw [mul_pow, Real.sq_sqrt hQ0, ← pow_mul, mul_comm t 2, pow_mul]; ring
    have hWCS : (∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) ^ 2 ≤
        (1 / (1 - r)) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 := by
      have hCS := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range t)
        (fun j ↦ Real.sqrt (r ^ (t - 1 - j)))
        (fun j ↦ Real.sqrt (r ^ (t - 1 - j)) * A j)
      have hL : ∑ j ∈ Finset.range t,
          Real.sqrt (r ^ (t - 1 - j)) * (Real.sqrt (r ^ (t - 1 - j)) * A j) =
          ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j := by
        refine Finset.sum_congr rfl fun j _ ↦ ?_
        rw [← mul_assoc, Real.mul_self_sqrt (pow_nonneg hrNN _)]
      have hR1 : ∑ j ∈ Finset.range t, Real.sqrt (r ^ (t - 1 - j)) ^ 2 =
          ∑ j ∈ Finset.range t, r ^ (t - 1 - j) := by
        refine Finset.sum_congr rfl fun j _ ↦ Real.sq_sqrt (pow_nonneg hrNN _)
      have hR2 : ∑ j ∈ Finset.range t, (Real.sqrt (r ^ (t - 1 - j)) * A j) ^ 2 =
          ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 := by
        refine Finset.sum_congr rfl fun j _ ↦ by
          rw [mul_pow, Real.sq_sqrt (pow_nonneg hrNN _)]
      rw [hL, hR1, hR2] at hCS
      have hRev : ∑ j ∈ Finset.range t, r ^ (t - 1 - j) = ∑ k ∈ Finset.range t, r ^ k := by
        simpa using (Finset.sum_range_reflect (fun k ↦ r ^ k) t)
      have hGeoT : ∑ j ∈ Finset.range t, r ^ (t - 1 - j) ≤ 1 / (1 - r) := by
        rw [hRev]; exact hGeoR t
      have hR2nn : 0 ≤ ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 :=
        Finset.sum_nonneg fun j _ ↦ mul_nonneg (pow_nonneg hrNN _) (sq_nonneg _)
      exact hCS.trans (mul_le_mul_of_nonneg_right hGeoT hR2nn)
    have hCoef : 2 * (4 / γ) ^ 2 = 32 / γ ^ 2 := by field_simp [hγ0.ne']; ring
    have hTerm2 : 2 * ((4 / γ) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j) ^ 2 ≤
        (32 / γ ^ 2) * (1 / (1 - r)) * ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 := by
      rw [mul_pow, ← mul_assoc, hCoef, mul_assoc]
      exact mul_le_mul_of_nonneg_left hWCS (by positivity)
    linarith [hSq, hTwo, hTerm1, hTerm2]
  have hSwap : ∀ M : ℕ,
      ∑ t ∈ Finset.range M, ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 =
        ∑ j ∈ Finset.range (M - 1), A j ^ 2 * ∑ k ∈ Finset.range (M - 1 - j), r ^ k := by
    intro M
    induction M with
    | zero => simp
    | succ M ih =>
      cases M with
      | zero => simp
      | succ m =>
        rw [Finset.sum_range_succ, ih]
        simp only [Nat.add_sub_cancel]
        rw [Finset.sum_range_succ (fun j ↦ A j ^ 2 * ∑ k ∈ Finset.range (m + 1 - j), r ^ k),
          show m + 1 - m = 1 by omega, Finset.sum_range_one, pow_zero, mul_one]
        have hSplit : ∑ j ∈ Finset.range m, A j ^ 2 * ∑ k ∈ Finset.range (m + 1 - j), r ^ k =
            (∑ j ∈ Finset.range m, A j ^ 2 * ∑ k ∈ Finset.range (m - j), r ^ k) +
              ∑ j ∈ Finset.range m, r ^ (m - j) * A j ^ 2 := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun j hj ↦ ?_
          have hjm : j < m := Finset.mem_range.mp hj
          have heq : m + 1 - j = (m - j) + 1 := by omega
          rw [heq, Finset.sum_range_succ]
          ring
        rw [hSplit, Finset.sum_range_succ (fun j ↦ r ^ (m - j) * A j ^ 2), Nat.sub_self,
          pow_zero, one_mul]
        ring
  have hSumB : ∑ t ∈ Finset.range N, b t ^ 2 ≤
      8 * Q0 / γ + (8192 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2 := by
    have h1 := Finset.sum_le_sum fun t (ht : t ∈ Finset.range N) ↦ hBsq t (Finset.mem_range.mp ht)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum] at h1
    have hQpart : ∑ t ∈ Finset.range N, 2 * (r ^ 2) ^ t * Q0 ≤ 8 * Q0 / γ := by
      have hPull : ∑ t ∈ Finset.range N, 2 * (r ^ 2) ^ t * Q0 =
          (2 * Q0) * ∑ t ∈ Finset.range N, (r ^ 2) ^ t := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ ↦ by ring
      rw [hPull]
      have hm := mul_le_mul_of_nonneg_left hGeoR2 (by linarith : 0 ≤ 2 * Q0)
      have hEq : (2 * Q0) * (4 / γ) = 8 * Q0 / γ := by ring
      linarith
    have hApart : (32 / γ ^ 2) * (1 / (1 - r)) *
        ∑ t ∈ Finset.range N, ∑ j ∈ Finset.range t, r ^ (t - 1 - j) * A j ^ 2 ≤
        (8192 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2 := by
      rw [hSwap N]
      have hInner : ∑ j ∈ Finset.range (N - 1), A j ^ 2 * ∑ k ∈ Finset.range (N - 1 - j), r ^ k ≤
          (1 / (1 - r)) * ∑ j ∈ Finset.range (N - 1), A j ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun j _ ↦ ?_
        rw [mul_comm (1 / (1 - r))]
        exact mul_le_mul_of_nonneg_left (hGeoR _) (sq_nonneg _)
      have hInv2 : (1 / (1 - r)) ^ 2 ≤ 64 / γ ^ 2 := by
        have hsq := pow_le_pow_left₀ (by positivity) hInvLe 2
        have hEq : (8 / γ) ^ 2 = 64 / γ ^ 2 := by field_simp [hγ0.ne']; ring
        linarith
      have hSumAnn : 0 ≤ ∑ j ∈ Finset.range (N - 1), A j ^ 2 :=
        Finset.sum_nonneg fun j _ ↦ sq_nonneg _
      have h2048 : (32 / γ ^ 2) * (1 / (1 - r)) *
          ((1 / (1 - r)) * ∑ j ∈ Finset.range (N - 1), A j ^ 2) ≤
          (2048 / γ ^ 4) * ∑ j ∈ Finset.range (N - 1), A j ^ 2 := by
        have hRew : (32 / γ ^ 2) * (1 / (1 - r)) *
            ((1 / (1 - r)) * ∑ j ∈ Finset.range (N - 1), A j ^ 2) =
            ((32 / γ ^ 2) * (1 / (1 - r)) ^ 2) * ∑ j ∈ Finset.range (N - 1), A j ^ 2 := by ring
        rw [hRew]
        have hC : (32 / γ ^ 2) * (1 / (1 - r)) ^ 2 ≤ 2048 / γ ^ 4 := by
          have hm := mul_le_mul_of_nonneg_left hInv2 (by positivity : 0 ≤ 32 / γ ^ 2)
          have hEq : (32 / γ ^ 2) * (64 / γ ^ 2) = 2048 / γ ^ 4 := by field_simp [hγ0.ne']; ring
          linarith
        exact mul_le_mul_of_nonneg_right hC hSumAnn
      have hMulAcc : (2048 / γ ^ 4) * ∑ j ∈ Finset.range (N - 1), A j ^ 2 ≤
          (8192 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2 := by
        have hm := mul_le_mul_of_nonneg_left hAcc (by positivity : 0 ≤ 2048 / γ ^ 4)
        have hEq : (2048 / γ ^ 4) * (4 * R ^ 2 * q * η ^ 2 * ∑ t ∈ Finset.range N, h t ^ 2) =
            (8192 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2 := by ring
        linarith
      have hStep1 : (32 / γ ^ 2) * (1 / (1 - r)) *
          ∑ j ∈ Finset.range (N - 1), A j ^ 2 * ∑ k ∈ Finset.range (N - 1 - j), r ^ k ≤
          (32 / γ ^ 2) * (1 / (1 - r)) *
            ((1 / (1 - r)) * ∑ j ∈ Finset.range (N - 1), A j ^ 2) :=
        mul_le_mul_of_nonneg_left hInner (by positivity)
      exact hStep1.trans (h2048.trans hMulAcc)
    linarith [h1, hQpart, hApart]
  have hStepRearr : ∀ t, t < N →
      (1 - 2 * θ ^ 2) * g t ^ 2 + (1 - η * ell * q) * h t ^ 2 - 2 * K ^ 2 * b t ^ 2 ≤
        2 * (F t - F (t + 1)) / η := by
    intro t ht
    have hs := hStep t ht
    rw [le_div_iff₀ hη]
    linarith
  have hSumStep := Finset.sum_le_sum fun t (ht : t ∈ Finset.range N) ↦
    hStepRearr t (Finset.mem_range.mp ht)
  have hTele : ∑ t ∈ Finset.range N, (2 * (F t - F (t + 1)) / η) =
      2 * (F 0 - F N) / η := by
    have hPull : ∑ t ∈ Finset.range N, (2 * (F t - F (t + 1)) / η) =
        (2 / η) * ∑ t ∈ Finset.range N, (F t - F (t + 1)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ ↦ by ring
    have hT : ∑ t ∈ Finset.range N, (F t - F (t + 1)) = F 0 - F N := by
      have hsub := Finset.sum_range_sub (fun t ↦ -F t) N
      have hEq : ∑ t ∈ Finset.range N, (-F (t + 1) - -F t) =
          ∑ t ∈ Finset.range N, (F t - F (t + 1)) := by
        refine Finset.sum_congr rfl fun t _ ↦ by ring
      rw [hEq] at hsub
      linarith
    rw [hPull, hT]; ring
  rw [hTele, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, ← Finset.mul_sum] at hSumStep
  have hFbound : 2 * (F 0 - F N) / η ≤ 2 * (F 0 - Fstar) / η :=
    div_le_div_of_nonneg_right (by linarith) hη.le
  have h2K : 2 * K ^ 2 * ∑ t ∈ Finset.range N, b t ^ 2 ≤
      16 * K ^ 2 * Q0 / γ +
        (16384 * K ^ 2 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2 := by
    have hm := mul_le_mul_of_nonneg_left hSumB (by positivity : 0 ≤ 2 * K ^ 2)
    have hEq : 2 * K ^ 2 * (8 * Q0 / γ +
        (8192 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2) =
        16 * K ^ 2 * Q0 / γ +
          (16384 * K ^ 2 * R ^ 2 * q * η ^ 2 / γ ^ 4) * ∑ t ∈ Finset.range N, h t ^ 2 := by ring
    linarith
  have hHnn : 0 ≤ ∑ t ∈ Finset.range N, h t ^ 2 := Finset.sum_nonneg fun t _ ↦ sq_nonneg _
  have hHdrop : 0 ≤ (1 - η * ell * q - 16384 * K ^ 2 * R ^ 2 * q * η ^ 2 / γ ^ 4) *
      ∑ t ∈ Finset.range N, h t ^ 2 :=
    mul_nonneg (by linarith) hHnn
  have hGsum : (1 - 2 * θ ^ 2) * ∑ t ∈ Finset.range N, g t ^ 2 ≤
      2 * (F 0 - Fstar) / η + 16 * K ^ 2 * Q0 / γ := by
    linarith [hSumStep, hFbound, h2K, hHdrop]
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr (by omega)
  have hDen : 0 < (N : ℝ) * (1 - 2 * θ ^ 2) := mul_pos hNpos hθ
  rw [div_le_div_iff₀ hNpos hDen]
  nlinarith [hGsum, hNpos]

end Core

end

end

end BauxResearch.Optimization.VelMetric

#print axioms BauxResearch.Optimization.VelMetric.vel_step
#print axioms BauxResearch.Optimization.VelMetric.vel_drop
#print axioms BauxResearch.Optimization.VelMetric.vel_mink
#print axioms BauxResearch.Optimization.VelMetric.vel_track
#print axioms BauxResearch.Optimization.VelMetric.rank_cap
#print axioms BauxResearch.Optimization.VelMetric.drift_stab
#print axioms BauxResearch.Optimization.VelMetric.spike_rate
#print axioms BauxResearch.Optimization.VelMetric.closed_step
#print axioms BauxResearch.Optimization.VelMetric.closed_loop
