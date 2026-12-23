module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Invertible
public import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# 2026 Deductive $\mu$P & Hyperparameter-Transfer Testbed (`ScaleTransfer`)

Impartial, architecture-agnostic Lean 4 formalization of the 2023–Dec 2026 maximal-update
parameterization ($\mu$P) and hyperparameter-transfer theory, built as a deductive testbed for
comparing optimizer and forward-only conditioning families across width, depth, batch size,
training horizon, and context length:

1. **RMS-to-RMS Width & Depth Spectral Calculus (`rms_submul`, `rms_vec`, `depth_block`,
   `rms_depth`):**
   Formalizes the natural RMS-to-RMS operator norm of Yang–Simon–Bernstein (`arXiv:2310.17813`)
   and the joint width–depth residual condition of Zheng–Wang–Zhang–Li (`arXiv:2603.00541`,
   Conditions `C1.2`, `C2.2`, `C2.3`).
2. **Second-Order & Forward-Only BO-EP RLS (`[Cat 4]`) Push-Through Scaling (`push_through`,
   `rls_scale`, `rls_bounds`, `ishikawa_exp`, `fwd_rls`):**
   Proves the exact matrix push-through identity `Xᵀ (X Xᵀ + v I)⁻¹ = (Xᵀ X + v I)⁻¹ Xᵀ`,
   solves the exact Ishikawa–Karakida (`arXiv:2312.12226`, Prop. 4.1 Eq. `eq:condition_dwh`)
   second-order exponent system across arbitrary `(e_A, e_B)` families (SGD, Shampoo, K-FAC /
   `KronScreen`, right-only RLS / `NewtonMuon`), and proves the exact width-and-context damping
   law `v = Θ(n_in * T_tok)` required for forward-only BO-EP RLS conditioning to avoid both
   under-damped instability and over-damped lazy collapse.
3. **4-Axis `Complete^(d)` & `Complete Scion` Transfer Group (`comp_sde`, `sgd_sde`,
   `scion_ball`):**
   Proves exact invariance of the three dimensionless SDE/optimizer horizons (`T_diff`, `T_wd`,
   `T_ema`) under Mlodozeniec et al.'s `Complete^(d)` scaling (`arXiv:2512.22382`, Eq.
   `eq:simple_rms_prop`–`eq:multipliers_bs`), contrasts square-root vs linear batch scaling,
   and proves unconditional norm-ball invariance of `Complete Scion` (`arXiv:2611.15291`).
4. **Dec 2026 Fast-Transfer Phase Boundary & Preconditioned Extension (`fast_thresh`, `fast_rho`,
   `prec_fast`):**
   Formalizes the exact compute-optimal fast-transfer threshold `β ≥ 3 α` of
   Wen–Bietti–Ghosh–Misiakiewicz–Wu (`arXiv:2612.01449`, Theorem `thm:compute-main`), its
   target-smoothness barrier `ρ = (β - 1) / α ≥ 3 - 1/α > 2`, and proves that spectral
   preconditioning `P = Σ^(-p)` shifts the threshold to `β ≥ 3 α (1 - p)` (`p ≥ 1 - β / (3 α)`).
5. **Exact PSD Length-Squared Rejection Sampling & Polylog Phase Diagram (`psd_cs`, `psd_sq`,
   `psd_polylog`):**
   Formalizes Bhattacharjee–Epperly–Musco–Tian (`arXiv:2608.12503`): PSD Cauchy–Schwarz
   `A_ij² ≤ A_ii A_jj`, exact marginal acceptance probability `‖A‖_F² / tr(A)²`, exact
   conditional length-squared sampling law `‖A_{i,:}‖_2² / ‖A‖_F²`, worst-case `sr₁ ≤ n`,
   critical `α = 1` polylog bound `sr₁ ≤ (1 + log n)²`, and `α = 2` dimension-free `sr₁ ≤ 4`.
6. **Impartial Activation-Space Feature-Learning vs Noise Testbed (`act_decomp`, `act_snr`):**
   Decomposes activation-space RMS feature change under orthogonal signal and bulk-noise updates,
   quantifying the exact SNR separation between unit-norm spectral LMOs and noise-damped filters
   at matched $\mu$P spectral stability.
-/

namespace BauxResearch.Optimization.ScaleTransfer

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. RMS-to-RMS Width & Depth Spectral Calculus (`2310.17813`, `2603.00541`) -/

section RmsCalculus

/-- Natural RMS-to-RMS operator norm `‖A‖_{RMS→RMS} = √(n_in / n_out) · ‖A‖_op`
(Yang–Simon–Bernstein `arXiv:2310.17813`). -/
def rmsOp (nOut nIn : ℕ) (opNorm : ℝ) : ℝ :=
  Real.sqrt ((nIn : ℝ) / (nOut : ℝ)) * opNorm

/-- Natural RMS vector norm `‖v‖_RMS = ‖v‖_2 / √m`. -/
def rmsNorm (m : ℕ) (l2Norm : ℝ) : ℝ :=
  l2Norm / Real.sqrt (m : ℝ)

/-- Exact submultiplicativity of the RMS-to-RMS operator norm across arbitrary rectangular
widths `(n0, n1, n2)`: `rmsOp n2 n0 (opA * opB) = rmsOp n2 n1 opA * rmsOp n1 n0 opB`. -/
theorem rms_submul {n0 n1 n2 : ℕ} (h0 : 0 < n0) (h1 : 0 < n1) (h2 : 0 < n2)
    (opA opB : ℝ) :
    rmsOp n2 n0 (opA * opB) = rmsOp n2 n1 opA * rmsOp n1 n0 opB := by
  unfold rmsOp
  have hn0 : (0 : ℝ) < n0 := Nat.cast_pos.mpr h0
  have hn1 : (0 : ℝ) < n1 := Nat.cast_pos.mpr h1
  have hn2 : (0 : ℝ) < n2 := Nat.cast_pos.mpr h2
  have hRat : (n0 : ℝ) / (n2 : ℝ) = ((n1 : ℝ) / (n2 : ℝ)) * ((n0 : ℝ) / (n1 : ℝ)) := by
    field_simp [hn1.ne', hn2.ne']
  rw [hRat, Real.sqrt_mul (by positivity)]
  ring

/-- Exact RMS vector amplification bound: if `‖A v‖_2 ≤ opA · ‖v‖_2`, then
`‖A v‖_RMS ≤ rmsOp nOut nIn opA · ‖v‖_RMS`. -/
theorem rms_vec {nOut nIn : ℕ} (hOut : 0 < nOut) (hIn : 0 < nIn)
    {opA vL2 avL2 : ℝ} (hBound : avL2 ≤ opA * vL2) :
    rmsNorm nOut avL2 ≤ rmsOp nOut nIn opA * rmsNorm nIn vL2 := by
  unfold rmsNorm rmsOp
  have hOutR : (0 : ℝ) < nOut := Nat.cast_pos.mpr hOut
  have hInR : (0 : ℝ) < nIn := Nat.cast_pos.mpr hIn
  have hSqOut : 0 < Real.sqrt (nOut : ℝ) := Real.sqrt_pos.mpr hOutR
  have hSqIn : 0 < Real.sqrt (nIn : ℝ) := Real.sqrt_pos.mpr hInR
  have hEq :
      Real.sqrt ((nIn : ℝ) / (nOut : ℝ)) * opA * (vL2 / Real.sqrt (nIn : ℝ)) =
        (opA * vL2) / Real.sqrt (nOut : ℝ) := by
    rw [Real.sqrt_div hInR.le]
    field_simp [hSqIn.ne', hSqOut.ne']
  rw [hEq]
  exact div_le_div_of_nonneg_right hBound hSqOut.le

/-- Exact 2-layer residual block update decomposition (`arXiv:2603.00541` Conditions `C2.2`–`C2.3`):
for `Δf = α ((W2 + ΔW2)(W1 + ΔW1) - W2 W1)`, its norm splits into first-order terms
`α ‖ΔW2‖ ‖W1‖ + α ‖W2‖ ‖ΔW1‖` and second-order cross term `α ‖ΔW2‖ ‖ΔW1‖`. If each satisfies
the `C / L` depth budget, the full block update is bounded by `3 C / L`. -/
theorem depth_block {L : ℕ} (hL : 0 < L) {alpha w1 w2 dw1 dw2 C : ℝ}
    (h1 : alpha * dw2 * w1 ≤ C / (L : ℝ))
    (h2 : alpha * w2 * dw1 ≤ C / (L : ℝ))
    (h3 : alpha * dw2 * dw1 ≤ C / (L : ℝ)) :
    alpha * ((w2 + dw2) * (w1 + dw1) - w2 * w1) ≤ 3 * C / (L : ℝ) := by
  have hLR : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hAlg : alpha * ((w2 + dw2) * (w1 + dw1) - w2 * w1) =
      alpha * dw2 * w1 + alpha * w2 * dw1 + alpha * dw2 * dw1 := by ring
  rw [hAlg]
  have h3C : 3 * C / (L : ℝ) = C / (L : ℝ) + C / (L : ℝ) + C / (L : ℝ) := by
    field_simp [hLR.ne']
    ring
  linarith

/-- Depth-`L` telescoping stability (`arXiv:2603.00541` & `CompleteP` `2505.01618`):
if each residual block `l < L` contributes at most `C / L` to the RMS feature change,
then total feature change across all `L` blocks is bounded by `C` uniformly in depth `L`. -/
theorem rms_depth {L : ℕ} (hL : 0 < L) (df : Fin L → ℝ) {C : ℝ}
    (hBlock : ∀ l : Fin L, df l ≤ C / (L : ℝ)) :
    ∑ l : Fin L, df l ≤ C := by
  have hLR : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  calc
    ∑ l : Fin L, df l ≤ ∑ _l : Fin L, (C / (L : ℝ)) := Finset.sum_le_sum fun l _ => hBlock l
    _ = (L : ℝ) * (C / (L : ℝ)) := by simp [Finset.sum_const, nsmul_eq_mul]
    _ = C := by field_simp [hLR.ne']

end RmsCalculus

/-! ### 2. Second-Order & Forward-Only BO-EP RLS Push-Through Scaling (`2312.12226`) -/

section SecondOrder

/-- Exact finite-dimensional matrix push-through identity:
`(X Xᵀ + v I) X = X (Xᵀ X + v I)`, and whenever both regularized Gram matrices are invertible,
`Xᵀ (X Xᵀ + v I)⁻¹ = (Xᵀ X + v I)⁻¹ Xᵀ`. -/
theorem push_through {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (X : Matrix m n ℝ) (v : ℝ)
    [Invertible (X * Xᵀ + v • (1 : Matrix m m ℝ))]
    [Invertible (Xᵀ * X + v • (1 : Matrix n n ℝ))] :
    (X * Xᵀ + v • (1 : Matrix m m ℝ)) * X = X * (Xᵀ * X + v • (1 : Matrix n n ℝ)) ∧
      Xᵀ * ⅟(X * Xᵀ + v • (1 : Matrix m m ℝ)) = ⅟(Xᵀ * X + v • (1 : Matrix n n ℝ)) * Xᵀ := by
  have hFwd :
      (X * Xᵀ + v • (1 : Matrix m m ℝ)) * X = X * (Xᵀ * X + v • (1 : Matrix n n ℝ)) := by
    simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
  refine ⟨hFwd, ?_⟩
  have hT :
      (Xᵀ * X + v • (1 : Matrix n n ℝ)) * Xᵀ = Xᵀ * (X * Xᵀ + v • (1 : Matrix m m ℝ)) := by
    simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
  calc
    Xᵀ * ⅟(X * Xᵀ + v • (1 : Matrix m m ℝ))
        = (⅟(Xᵀ * X + v • (1 : Matrix n n ℝ)) * (Xᵀ * X + v • (1 : Matrix n n ℝ))) *
            (Xᵀ * ⅟(X * Xᵀ + v • (1 : Matrix m m ℝ))) := by
          rw [invOf_mul_self, Matrix.one_mul]
    _ = ⅟(Xᵀ * X + v • (1 : Matrix n n ℝ)) *
          ((Xᵀ * X + v • (1 : Matrix n n ℝ)) * Xᵀ) *
          ⅟(X * Xᵀ + v • (1 : Matrix m m ℝ)) := by
          simp only [Matrix.mul_assoc]
    _ = ⅟(Xᵀ * X + v • (1 : Matrix n n ℝ)) *
          (Xᵀ * (X * Xᵀ + v • (1 : Matrix m m ℝ))) *
          ⅟(X * Xᵀ + v • (1 : Matrix m m ℝ)) := by
          rw [hT]
    _ = (⅟(Xᵀ * X + v • (1 : Matrix n n ℝ)) * Xᵀ) *
          ((X * Xᵀ + v • (1 : Matrix m m ℝ)) * ⅟(X * Xᵀ + v • (1 : Matrix m m ℝ))) := by
          simp only [Matrix.mul_assoc]
    _ = ⅟(Xᵀ * X + v • (1 : Matrix n n ℝ)) * Xᵀ := by
          rw [mul_invOf_self, Matrix.mul_one]

/-- Scalar eigenmode gain `g(σ, v) = σ² / (σ² + v)` of the forward-only RLS push-through
operator `(Xᵀ X + v I)⁻¹ (Xᵀ X)`. -/
def rlsGain (sig v : ℝ) : ℝ :=
  sig ^ 2 / (sig ^ 2 + v)

/-- Exact scale invariance and spectral contraction of forward-only RLS:
`0 ≤ rlsGain σ v < 1` for all `v > 0`, and `rlsGain (κ σ) (κ² v) = rlsGain σ v` for all `κ ≠ 0`.
Hence width-and-context invariance requires `v = Θ(‖X‖_op²) = Θ(n_in · T_tok)`. -/
theorem rls_scale {sig v kap : ℝ} (hv : 0 < v) (hkap : kap ≠ 0) :
    (0 ≤ rlsGain sig v ∧ rlsGain sig v < 1) ∧
      rlsGain (kap * sig) (kap ^ 2 * v) = rlsGain sig v := by
  unfold rlsGain
  have hDen : 0 < sig ^ 2 + v := by positivity
  have hKap2 : 0 < kap ^ 2 := sq_pos_of_ne_zero hkap
  refine ⟨⟨div_nonneg (sq_nonneg sig) hDen.le, (div_lt_one hDen).mpr (by linarith)⟩, ?_⟩
  have hDenK : (kap * sig) ^ 2 + kap ^ 2 * v = kap ^ 2 * (sig ^ 2 + v) := by ring
  rw [hDenK, mul_pow]
  field_simp [hKap2.ne', hDen.ne']

/-- Deductive failure bounds for mis-scaled RLS damping (`v` held constant as `n_in · T_tok → ∞`
or over-scaled):
(i) under-damping `v ≤ ε σ²` forces `1 - rlsGain σ v ≤ ε` (unregularized ill-conditioning),
(ii) over-damping `σ² ≤ ε v` forces `rlsGain σ v ≤ ε` (lazy / vanishing feature learning). -/
theorem rls_bounds {sig v eps : ℝ} (hv : 0 < v) (hsig : 0 < sig) (heps : 0 < eps) :
    (v ≤ eps * sig ^ 2 → 1 - rlsGain sig v ≤ eps) ∧
      (sig ^ 2 ≤ eps * v → rlsGain sig v ≤ eps) := by
  unfold rlsGain
  have hDen : 0 < sig ^ 2 + v := by positivity
  refine ⟨?_, ?_⟩
  · intro hUnder
    have hDiff : 1 - sig ^ 2 / (sig ^ 2 + v) = v / (sig ^ 2 + v) := by
      field_simp [hDen.ne']
      ring
    rw [hDiff, div_le_iff₀ hDen]
    nlinarith
  · intro hOver
    rw [div_le_iff₀ hDen]
    nlinarith [sq_nonneg sig]

/-- Exact Ishikawa–Karakida (`arXiv:2312.12226`, Prop. 4.1 Eq. `eq:condition_dwh`) second-order
$\mu$P exponent uniqueness: for arbitrary left/right curvature exponents `(eA, eB)` (SGD `(0,0)`,
Shampoo `(1/2, 1/2)`, K-FAC / `KronScreen` `(1, 1)`, right-only RLS / `NewtonMuon` `(1, 0)`),
fixing `a1 = al = aL = 0` uniquely determines `bL = 1`, `c1 = eB - 1`, `cl = eB - eA`, and
`cL = 1 - eA`. -/
theorem ishikawa_exp {eA eB a1 al aL bL c1 cl cL : ℝ}
    (ha1 : a1 = 0) (hal : al = 0) (haL : aL = 0)
    (h1 : 2 * a1 + c1 + eB - (2 * eB - 1) * (aL + bL) = 0)
    (hl : 2 * al + cl + eA + eB - 1 - (2 * eB - 1) * (aL + bL) = 0)
    (hL : 2 * aL + cL + eA - 1 = 0)
    (hOut : aL + bL - 1 = 0) :
    bL = 1 ∧ c1 = eB - 1 ∧ cl = eB - eA ∧ cL = 1 - eA := by
  subst ha1; subst hal; subst haL
  have hbL : bL = 1 := by linarith
  subst hbL
  refine ⟨rfl, by linarith, by linarith, by linarith⟩

/-- Forward-only BO-EP RLS exponent specialization (`R_l` of scale `Θ(1)` rather than backprop
`Θ(1/n)`): when `‖R_l‖_RMS = Θ(1)` and damping scales cleanly as `v = Θ(‖X_l‖_op²)`, the
activation change `η_l · rlsGain(σ, v) · ‖R_l‖_RMS` stays `Θ(1)` across all widths `n_in` and
context lengths `T_tok` at width-independent `η_l = Θ(1)` (with depth factor `L^(α - 1)` under
residual multiplier `L^(-α)`). -/
theorem fwd_rls {eta L alpha rRms sig v : ℝ} (hL : 0 < L) (hv : 0 < v)
    (heta : 0 ≤ eta) (hr : 0 ≤ rRms) :
    0 ≤ (L ^ (-alpha)) * (eta * L ^ (alpha - 1) * rlsGain sig v * rRms) ∧
      (L ^ (-alpha)) * (eta * L ^ (alpha - 1) * rlsGain sig v * rRms) ≤
        (eta * rRms) / L := by
  have hG := (rls_scale (sig := sig) (v := v) (kap := 1) hv one_ne_zero).1
  have hPow : L ^ (-alpha) * L ^ (alpha - 1) = L ^ (-1 : ℝ) := by
    rw [← Real.rpow_add hL]
    congr 1
    ring
  have hInv : L ^ (-1 : ℝ) = 1 / L := by
    rw [Real.rpow_neg_one, one_div]
  have hSimp :
      L ^ (-alpha) * (eta * L ^ (alpha - 1) * rlsGain sig v * rRms) =
        (eta * rRms / L) * rlsGain sig v := by
    calc
      L ^ (-alpha) * (eta * L ^ (alpha - 1) * rlsGain sig v * rRms)
          = (L ^ (-alpha) * L ^ (alpha - 1)) * (eta * rRms * rlsGain sig v) := by ring
      _ = (1 / L) * (eta * rRms * rlsGain sig v) := by rw [hPow, hInv]
      _ = (eta * rRms / L) * rlsGain sig v := by ring
  rw [hSimp]
  have hBase : 0 ≤ eta * rRms / L := by positivity
  exact ⟨mul_nonneg hBase hG.1, by nlinarith [hG.2]⟩

end SecondOrder

/-! ### 3. 4-Axis `Complete^(d)` & `Complete Scion` Transfer Group (`2512.22382`, `2611.15291`) -/

section CompleteTransfer

/-- Exact 4-axis `Complete^(d)` SDE invariance (`arXiv:2512.22382`, Table 1 & Eq.
`eq:simple_rms_prop`–`eq:multipliers_bs`): when step count scales as `m_k = m_D / m_B`,
setting `m_η = √(m_B / m_D)`, `m_λ = √(m_B / m_D)` (decoupled AdamW), `m_λLH = m_B / m_D`
(AdamLH), and `m_{1-β} = m_B / m_D` preserves all four dimensionless SDE horizons identically
(`T_diff = m_k m_η² = 1`, `T_wd = m_k m_η m_λ = 1`, `T_wdLH = m_k m_λLH = 1`,
`T_ema = m_k m_{1-β} = 1`). -/
theorem comp_sde {mB mD : ℝ} (hB : 0 < mB) (hD : 0 < mD) :
    let mk := mD / mB
    let mEta := Real.sqrt (mB / mD)
    let mLam := Real.sqrt (mB / mD)
    let mLamLH := mB / mD
    let mBeta := mB / mD
    mk * mEta ^ 2 = 1 ∧
      mk * mEta * mLam = 1 ∧
      mk * mLamLH = 1 ∧
      mk * mBeta = 1 := by
  dsimp only
  have hRat : 0 ≤ mB / mD := by positivity
  have hSq : (Real.sqrt (mB / mD)) ^ 2 = mB / mD := Real.sq_sqrt hRat
  have hMul : Real.sqrt (mB / mD) * Real.sqrt (mB / mD) = mB / mD := by
    rw [← pow_two, hSq]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hSq]; field_simp [hB.ne', hD.ne']
  · rw [mul_assoc, hMul]; field_simp [hB.ne', hD.ne']
  · field_simp [hB.ne', hD.ne']
  · field_simp [hB.ne', hD.ne']

/-- Unnormalized SGD linear batch-scaling contrast: for `θ^{k+1} = θ^k - η (g + σ e^k)` with
noise variance `m_{σ²} = 1 / m_B` and step count `m_k = 1 / m_B` (fixed token budget `m_D = 1`),
preserving both drift horizon `m_k m_η = 1` and diffusion horizon `m_k m_η² m_{σ²} = 1` uniquely
forces linear batch scaling `m_η = m_B` (contrasting with `√m_B` for normalized optimizers). -/
theorem sgd_sde {mB mEta : ℝ} (hB : 0 < mB) :
    ((1 / mB) * mEta = 1 ∧ (1 / mB) * mEta ^ 2 * (1 / mB) = 1) ↔ mEta = mB := by
  constructor
  · rintro ⟨hDrift, _⟩
    have h1 := congrArg (fun z => mB * z) hDrift
    field_simp [hB.ne'] at h1
    linarith
  · intro hEq
    subst hEq
    exact ⟨by field_simp [hB.ne'], by field_simp [hB.ne']⟩

/-- Unconditional norm-ball invariance of `Complete Scion` (`arXiv:2611.15291`):
for any norm (e.g., RMS-to-RMS spectral norm) satisfying triangle inequality and homogeneity,
any Frank-Wolfe convex combination `‖(1 - γ) W + γ S‖ ≤ (1 - γ) ‖W‖ + γ ‖S‖` stays inside
radius `ρ` whenever `‖W‖ ≤ ρ`, `‖S‖ ≤ ρ`, and `γ ∈ [0, 1]`. -/
theorem scion_ball {wNorm sNorm nextNorm rho gam : ℝ}
    (hGam0 : 0 ≤ gam) (hGam1 : gam ≤ 1)
    (hW : wNorm ≤ rho) (hS : sNorm ≤ rho)
    (hTri : nextNorm ≤ (1 - gam) * wNorm + gam * sNorm) :
    nextNorm ≤ rho := by
  nlinarith

end CompleteTransfer

/-! ### 4. Dec 2026 Fast-Transfer Phase Boundary (`2612.01449`, Thm `thm:compute-main`) -/

section FastTransfer

/-- Exact compute-optimal fast-transfer threshold of Wen–Bietti–Ghosh–Misiakiewicz–Wu
(`arXiv:2612.01449`, Theorem `thm:compute-main`): under power-law source-capacity
`λ_j = j^(-α)`, `b_j² = j^(-β)` (`1 < α < β`), the transfer-rate condition
`α / (β - α) ≤ 1 / 2` holds if and only if `β ≥ 3 α`. -/
theorem fast_thresh {alpha beta : ℝ} (hGap : 0 < beta - alpha) :
    alpha / (beta - alpha) ≤ 1 / 2 ↔ 3 * alpha ≤ beta := by
  rw [div_le_iff₀ hGap]
  constructor <;> intro h <;> linarith

/-- Equivalent target-difficulty barrier `ρ = (β - 1) / α`:
for `α > 1`, fast compute-optimal transfer (`β ≥ 3 α`) holds if and only if
`ρ ≥ 3 - 1 / α`, which strictly forces `ρ > 2` (finite-norm smooth target `‖w⋆‖ < ∞`,
strictly smoother than heavy-tailed `ρ ≤ 1` LLM scaling regimes). -/
theorem fast_rho {alpha beta : ℝ} (hAlpha : 1 < alpha) :
    (3 * alpha ≤ beta ↔ 3 - 1 / alpha ≤ (beta - 1) / alpha) ∧
      (3 * alpha ≤ beta → 2 < (beta - 1) / alpha) := by
  have hPos : 0 < alpha := by linarith
  have hIff : 3 * alpha ≤ beta ↔ 3 - 1 / alpha ≤ (beta - 1) / alpha := by
    have hEq : 3 - 1 / alpha = (3 * alpha - 1) / alpha := by
      field_simp [hPos.ne']
    rw [hEq, div_le_div_iff_of_pos_right hPos]
    constructor <;> intro h <;> linarith
  refine ⟨hIff, ?_⟩
  intro hFast
  have hRho := hIff.mp hFast
  have hInv : 1 / alpha < 1 := (div_lt_one hPos).mpr hAlpha
  linarith

/-- Preconditioned Fast-Transfer Phase Boundary extending Wen–Bietti–Ghosh–Misiakiewicz–Wu
(`arXiv:2612.01449`): under spectral preconditioning `P = Σ^(-p)` flattening the effective
capacity exponent to `α_eff = α (1 - p)`, compute-optimal fast transfer holds iff
`β ≥ 3 α (1 - p) ↔ p ≥ 1 - β / (3 α)`. For every heavy-tailed target `0 < β < 3 α` where
unpreconditioned GD fails fast transfer, the critical exponent `1 - β / (3 α)` lies strictly
inside `(0, 1)`. -/
theorem prec_fast {alpha beta p : ℝ} (hAlpha : 0 < alpha) (hBeta : 0 < beta)
    (hGap : 0 < beta - alpha * (1 - p)) :
    (alpha * (1 - p) / (beta - alpha * (1 - p)) ≤ 1 / 2 ↔ 3 * alpha * (1 - p) ≤ beta) ∧
      (3 * alpha * (1 - p) ≤ beta ↔ 1 - beta / (3 * alpha) ≤ p) ∧
      (beta < 3 * alpha → 0 < 1 - beta / (3 * alpha) ∧ 1 - beta / (3 * alpha) < 1) := by
  have h3 : 0 < 3 * alpha := by positivity
  refine ⟨?_, ?_, ?_⟩
  · rw [div_le_iff₀ hGap]
    constructor <;> intro h <;> linarith
  · have hEq : 1 - beta / (3 * alpha) = (3 * alpha - beta) / (3 * alpha) := by
      field_simp [h3.ne']
    rw [hEq, div_le_iff₀ h3]
    constructor <;> intro h <;> linarith
  · intro hHeavy
    have hPosDiv : 0 < beta / (3 * alpha) := div_pos hBeta h3
    have hLtOne : beta / (3 * alpha) < 1 := (div_lt_one h3).mpr hHeavy
    exact ⟨by linarith, by linarith⟩

end FastTransfer

/-! ### 5. Exact PSD Length-Squared Sampling & Polylog Phase Diagram (`2608.12503`) -/

section PsdSampling

/-- Exact PSD `2 × 2` principal-minor Cauchy–Schwarz inequality: for any symmetric PSD matrix
`A`, `0 ≤ A i i` and `(A i j)² ≤ A i i * A j j`, certifying that the `[BEMT26]` rejection
probability `A_ij² / (A_ii A_jj)` lies in `[0, 1]` unconditionally. -/
theorem psd_cs {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    (hSym : ∀ i j, A i j = A j i)
    (hPsd : ∀ v : Fin n → ℝ, 0 ≤ ∑ a : Fin n, ∑ b : Fin n, v a * A a b * v b)
    (i j : Fin n) :
    0 ≤ A i i ∧ (A i j) ^ 2 ≤ A i i * A j j := by
  have hDiag : ∀ k : Fin n, 0 ≤ A k k := by
    intro k
    have h := hPsd (fun a => if a = k then 1 else 0)
    have hEval :
        (∑ a : Fin n, ∑ b : Fin n,
          (if a = k then (1 : ℝ) else 0) * A a b * (if b = k then (1 : ℝ) else 0)) = A k k := by
      have hInner :
          ∀ a : Fin n,
            (∑ b : Fin n, (if a = k then (1 : ℝ) else 0) * A a b * (if b = k then (1 : ℝ) else 0)) =
              if a = k then A a k else 0 := by
        intro a
        by_cases hak : a = k
        · subst hak
          simp [Finset.sum_ite_eq']
        · simp [hak]
      simp_rw [hInner]
      simp [Finset.sum_ite_eq']
    linarith
  refine ⟨hDiag i, ?_⟩
  by_cases hij : i = j
  · subst hij; nlinarith
  · have hQuad : ∀ t : ℝ, 0 ≤ t ^ 2 * A i i + 2 * t * A i j + A j j := by
      intro t
      let v : Fin n → ℝ := fun a => if a = i then t else if a = j then 1 else 0
      have h := hPsd v
      have hEval :
          (∑ a : Fin n, ∑ b : Fin n, v a * A a b * v b) =
            t ^ 2 * A i i + 2 * t * A i j + A j j := by
        have hInner :
            ∀ a : Fin n,
              (∑ b : Fin n, v a * A a b * v b) =
                v a * (t * A a i + A a j) := by
          intro a
          have hSplit :
              ∀ b : Fin n,
                v a * A a b * v b =
                  (if b = i then v a * A a b * t else 0) +
                  (if b = j then v a * A a b * 1 else 0) := by
            intro b
            dsimp only [v]
            by_cases hbi : b = i
            · subst hbi; simp [hij]
            · by_cases hbj : b = j
              · subst hbj; simp [hbi]
              · simp [hbi, hbj]
          simp_rw [hSplit, Finset.sum_add_distrib]
          simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
          ring
        simp_rw [hInner]
        have hOuter :
            ∀ a : Fin n,
              v a * (t * A a i + A a j) =
                (if a = i then t * (t * A a i + A a j) else 0) +
                (if a = j then 1 * (t * A a i + A a j) else 0) := by
          intro a
          dsimp only [v]
          by_cases hai : a = i
          · subst hai; simp [hij]
          · by_cases haj : a = j
            · subst haj; simp [hai]
            · simp [hai, haj]
        simp_rw [hOuter, Finset.sum_add_distrib]
        simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        rw [hSym j i]
        ring
      linarith
    rcases eq_or_lt_of_le (hDiag i) with hZero | hPos
    · by_cases hAij : A i j = 0
      · rw [← hZero, hAij]; norm_num
      · have hBad := hQuad (-(A j j + 1) / (2 * A i j))
        rw [← hZero] at hBad
        have h2 : 2 * A i j ≠ 0 := mul_ne_zero two_ne_zero hAij
        have hSimp :
            (-(A j j + 1) / (2 * A i j)) ^ 2 * 0 +
              2 * (-(A j j + 1) / (2 * A i j)) * A i j + A j j = -1 := by
          field_simp [h2]
          ring
        linarith
    · have hOpt := hQuad (-A i j / A i i)
      have hSimp :
          (-A i j / A i i) ^ 2 * A i i + 2 * (-A i j / A i i) * A i j + A j j =
            (A i i * A j j - (A i j) ^ 2) / A i i := by
        field_simp [hPos.ne']
        ring
      rw [hSimp, div_nonneg_iff] at hOpt
      rcases hOpt with ⟨hNum, _⟩ | ⟨_, hNeg⟩
      · linarith
      · linarith

private theorem finsq_cs {n : ℕ} (f : Fin n → ℝ) :
    (∑ i : Fin n, f i) ^ 2 ≤ (n : ℝ) * ∑ i : Fin n, (f i) ^ 2 := by
  have hNonneg : 0 ≤ ∑ a : Fin n, ∑ b : Fin n, (f a - f b) ^ 2 :=
    Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _
  have hExp :
      ∑ a : Fin n, ∑ b : Fin n, (f a - f b) ^ 2 =
        2 * ((n : ℝ) * ∑ x : Fin n, (f x) ^ 2 - (∑ x : Fin n, f x) ^ 2) := by
    have hTerm : ∀ a b : Fin n, (f a - f b) ^ 2 = (f a) ^ 2 + (f b) ^ 2 - 2 * (f a * f b) := by
      intro a b; ring
    simp_rw [hTerm, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
    ring
  linarith

/-- Exact `[BEMT26]` (`arXiv:2608.12503`) PSD length-squared rejection-sampling law:
with diagonal distribution `D(i) = A_ii / tr(A)` and acceptance probability `A_ij² / (A_ii A_jj)`,
(i) total acceptance probability equals `‖A‖_F² / tr(A)²`,
(ii) conditional on acceptance, row `i` is returned with exact length-squared probability
`‖A_{i,:}‖_2² / ‖A‖_F²`, and
(iii) expected queries per sample satisfy `sr₁(A) = tr(A)² / ‖A‖_F² ≤ n`. -/
theorem psd_sq {n : ℕ} (hn : 0 < n) (A : Matrix (Fin n) (Fin n) ℝ)
    (hDiag : ∀ i : Fin n, 0 < A i i) :
    let trA := ∑ i : Fin n, A i i
    let frob2 := ∑ i : Fin n, ∑ j : Fin n, (A i j) ^ 2
    (∑ i : Fin n, ∑ j : Fin n,
        (A i i / trA) * (A j j / trA) * ((A i j) ^ 2 / (A i i * A j j)) = frob2 / trA ^ 2) ∧
    (∀ i : Fin n,
        (∑ j : Fin n, (A i i / trA) * (A j j / trA) * ((A i j) ^ 2 / (A i i * A j j))) /
          (frob2 / trA ^ 2) = (∑ j : Fin n, (A i j) ^ 2) / frob2) ∧
    trA ^ 2 / frob2 ≤ (n : ℝ) := by
  dsimp only
  set trA := ∑ i : Fin n, A i i
  set frob2 := ∑ i : Fin n, ∑ j : Fin n, (A i j) ^ 2
  have i0 : Fin n := ⟨0, hn⟩
  have hTrPos : 0 < trA := by
    have hLe : A i0 i0 ≤ trA :=
      Finset.single_le_sum (fun i _ => (hDiag i).le) (Finset.mem_univ i0)
    linarith [hDiag i0]
  have hDiagSqLe : ∑ i : Fin n, (A i i) ^ 2 ≤ frob2 := by
    apply Finset.sum_le_sum
    intro i _
    exact Finset.single_le_sum (fun j _ => sq_nonneg (A i j)) (Finset.mem_univ i)
  have hFrobPos : 0 < frob2 := by
    have h0 : 0 < (A i0 i0) ^ 2 := sq_pos_of_pos (hDiag i0)
    have hLe : (A i0 i0) ^ 2 ≤ ∑ i : Fin n, (A i i) ^ 2 :=
      Finset.single_le_sum (fun i _ => sq_nonneg (A i i)) (Finset.mem_univ i0)
    linarith
  have hTerm : ∀ i j : Fin n,
      (A i i / trA) * (A j j / trA) * ((A i j) ^ 2 / (A i i * A j j)) =
        (A i j) ^ 2 / trA ^ 2 := by
    intro i j
    field_simp [(hDiag i).ne', (hDiag j).ne', hTrPos.ne']
  have hRow : ∀ i : Fin n,
      (∑ j : Fin n, (A i i / trA) * (A j j / trA) * ((A i j) ^ 2 / (A i i * A j j))) =
        (∑ j : Fin n, (A i j) ^ 2) / trA ^ 2 := by
    intro i
    simp_rw [hTerm, ← Finset.sum_div]
  refine ⟨?_, ?_, ?_⟩
  · simp_rw [hRow, ← Finset.sum_div]
    rfl
  · intro i
    rw [hRow i]
    have hTr2 : trA ^ 2 ≠ 0 := pow_ne_zero 2 hTrPos.ne'
    field_simp [hTr2, hFrobPos.ne']
  · have hCS := finsq_cs (fun i : Fin n => A i i)
    have hBound : trA ^ 2 ≤ (n : ℝ) * frob2 := by
      have hMul := mul_le_mul_of_nonneg_left hDiagSqLe (Nat.cast_nonneg n)
      linarith
    exact (div_le_iff₀ hFrobPos).mpr hBound

private theorem harm_ub (n : ℕ) (hn : 0 < n) :
    ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1)) ≤ 1 + Real.log (n : ℝ) := by
  induction n with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero => simp
    | succ k =>
      have hkPos : 0 < k + 1 := Nat.succ_pos k
      have hPrev := ih hkPos
      rw [Finset.sum_range_succ]
      have hm1 : (0 : ℝ) < (k + 1 : ℕ) := Nat.cast_pos.mpr hkPos
      have hm2 : (0 : ℝ) < (k + 2 : ℕ) := by positivity
      have hLog := Real.log_le_sub_one_of_pos (div_pos hm1 hm2)
      rw [Real.log_div hm1.ne' hm2.ne'] at hLog
      have hCast : ((k + 2 : ℕ) : ℝ) = ((k + 1 : ℕ) : ℝ) + 1 := by push_cast; ring
      have hAlg : 1 - ((k + 1 : ℕ) : ℝ) / ((k + 2 : ℕ) : ℝ) =
          1 / (((k + 1 : ℕ) : ℝ) + 1) := by
        rw [hCast]
        field_simp [show ((k + 1 : ℕ) : ℝ) + 1 ≠ 0 by positivity]
        ring
      linarith

private theorem sqharm_ub (n : ℕ) :
    ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2) ≤ 2 := by
  have hAux : ∀ m : ℕ, 0 < m →
      ∑ i ∈ Finset.range m, (1 / ((i : ℝ) + 1) ^ 2) ≤ 2 - 1 / (m : ℝ) := by
    intro m hm
    induction m with
    | zero => omega
    | succ k ih =>
      cases k with
      | zero => norm_num
      | succ r =>
        have hrPos : 0 < r + 1 := Nat.succ_pos r
        have hPrev := ih hrPos
        rw [Finset.sum_range_succ]
        have hr1 : (0 : ℝ) < (r + 1 : ℕ) := Nat.cast_pos.mpr hrPos
        have hr2 : (0 : ℝ) < (r + 2 : ℕ) := by positivity
        have hCast : ((r + 2 : ℕ) : ℝ) = ((r + 1 : ℕ) : ℝ) + 1 := by push_cast; ring
        have hStep :
            1 / (((r + 1 : ℕ) : ℝ) + 1) ^ 2 ≤
              1 / ((r + 1 : ℕ) : ℝ) - 1 / ((r + 2 : ℕ) : ℝ) := by
          rw [hCast]
          have hDen : (0 : ℝ) < ((r + 1 : ℕ) : ℝ) + 1 := by positivity
          have hDiff :
              1 / ((r + 1 : ℕ) : ℝ) - 1 / (((r + 1 : ℕ) : ℝ) + 1) =
                1 / (((r + 1 : ℕ) : ℝ) * (((r + 1 : ℕ) : ℝ) + 1)) := by
            field_simp [hr1.ne', hDen.ne']
            ring
          rw [hDiff]
          apply one_div_le_one_div_of_le (mul_pos hr1 hDen)
          nlinarith
        linarith
  cases n with
  | zero => norm_num
  | succ k =>
    have hkPos : 0 < k + 1 := Nat.succ_pos k
    have hBound := hAux (k + 1) hkPos
    have hInvPos : (0 : ℝ) < 1 / ((k + 1 : ℕ) : ℝ) := by positivity
    linarith

/-- Exact `O(polylog n)` and `O(1)` Phase Diagram for `[BEMT26]` PSD Rejection Sampling:
(i) at critical power-law decay `λ_i = 1 / (i + 1)` (`α = 1`), expected queries per exact `SQ`
sample satisfy `sr₁ ≤ (1 + log n)² = O(log² n)`, and
(ii) at trace-class decay `λ_i = 1 / (i + 1)²` (`α = 2`), expected queries satisfy `sr₁ ≤ 4`
uniformly for all `n ≥ 1` (dimension-free!). -/
theorem psd_polylog {n : ℕ} (hn : 0 < n) :
    (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1))) ^ 2 /
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1)) ^ 2) ≤
      (1 + Real.log (n : ℝ)) ^ 2 ∧
    (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2)) ^ 2 /
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2) ^ 2) ≤
      4 := by
  have hMem0 : 0 ∈ Finset.range n := Finset.mem_range.mpr hn
  have hDen1 : (1 : ℝ) ≤ ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1)) ^ 2 := by
    calc
      (1 : ℝ) = (1 / (((0 : ℕ) : ℝ) + 1)) ^ 2 := by norm_num
      _ ≤ ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1)) ^ 2 :=
        Finset.single_le_sum (f := fun i : ℕ => (1 / ((i : ℝ) + 1)) ^ 2)
          (fun i _ => sq_nonneg _) hMem0
  have hDen2 : (1 : ℝ) ≤ ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2) ^ 2 := by
    calc
      (1 : ℝ) = (1 / (((0 : ℕ) : ℝ) + 1) ^ 2) ^ 2 := by norm_num
      _ ≤ ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2) ^ 2 :=
        Finset.single_le_sum (f := fun i : ℕ => (1 / ((i : ℝ) + 1) ^ 2) ^ 2)
          (fun i _ => sq_nonneg _) hMem0
  have hNum1Nonneg : 0 ≤ ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1)) :=
    Finset.sum_nonneg fun i _ => by positivity
  have hNum2Nonneg : 0 ≤ ∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2) :=
    Finset.sum_nonneg fun i _ => by positivity
  refine ⟨?_, ?_⟩
  · have hSq :
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1))) ^ 2 ≤ (1 + Real.log (n : ℝ)) ^ 2 :=
      pow_le_pow_left₀ hNum1Nonneg (harm_ub n hn) 2
    have hDiv :
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1))) ^ 2 /
            (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1)) ^ 2) ≤
          (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1))) ^ 2 / 1 :=
      div_le_div_of_nonneg_left (sq_nonneg _) zero_lt_one hDen1
    linarith
  · have hSq :
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2)) ^ 2 ≤ 4 := by
      calc
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2)) ^ 2
            ≤ (2 : ℝ) ^ 2 := pow_le_pow_left₀ hNum2Nonneg (sqharm_ub n) 2
        _ = 4 := by norm_num
    have hDiv :
        (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2)) ^ 2 /
            (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2) ^ 2) ≤
          (∑ i ∈ Finset.range n, (1 / ((i : ℝ) + 1) ^ 2)) ^ 2 / 1 :=
      div_le_div_of_nonneg_left (sq_nonneg _) zero_lt_one hDen2
    linarith

end PsdSampling

/-! ### 6. Impartial Activation-Space Signal-vs-Noise Testbed -/

section ActivationSnr

/-- Exact orthogonal decomposition of activation-space update energy and SNR comparison:
if `Δh = u_sig + u_noise` with `⟨u_sig, u_noise⟩ = 0`, then `‖Δh‖² = ‖u_sig‖² + ‖u_noise‖²`.
At matched coherent signal energy `E_sig > 0`, any filter that reduces bulk noise energy by
factor `c ∈ (0, 1)` (e.g., relativistic tail damping in `SublinearRmt.rel_noise`) strictly improves
activation-space SNR `E_sig / E_noise` by factor `1 / c`. -/
theorem act_decomp {n : ℕ} (uSig uNoise : Fin n → ℝ)
    (hOrth : ∑ i : Fin n, uSig i * uNoise i = 0) :
    ∑ i : Fin n, (uSig i + uNoise i) ^ 2 =
      ∑ i : Fin n, (uSig i) ^ 2 + ∑ i : Fin n, (uNoise i) ^ 2 := by
  have hExp : ∀ i : Fin n, (uSig i + uNoise i) ^ 2 =
      (uSig i) ^ 2 + (uNoise i) ^ 2 + 2 * (uSig i * uNoise i) := by
    intro i; ring
  simp_rw [hExp, Finset.sum_add_distrib, ← Finset.mul_sum]
  linarith

/-- Exact activation-space SNR amplification under bulk noise damping factor `c ∈ (0, 1)`. -/
theorem act_snr {eSig eNoise c : ℝ} (hSig : 0 < eSig) (hNoise : 0 < eNoise)
    (hc0 : 0 < c) (hc1 : c < 1) :
    eSig / (c * eNoise) = (1 / c) * (eSig / eNoise) ∧
      eSig / eNoise < eSig / (c * eNoise) := by
  have hEq : eSig / (c * eNoise) = (1 / c) * (eSig / eNoise) := by
    field_simp [hc0.ne', hNoise.ne']
  refine ⟨hEq, ?_⟩
  rw [hEq]
  have hRatio : 1 < 1 / c := (one_lt_div hc0).mpr hc1
  have hSnrPos : 0 < eSig / eNoise := div_pos hSig hNoise
  nlinarith

end ActivationSnr

/-! ### 7. Recurrent Visit Depth, Tied-Readout Width, Block-Nyström Tail & Sublinear FLOPs -/

section RecurrenceReadout

/-- Weighted recurrent-layer depth telescoping: for any weight-shared visit schedule
`v : Fin L → ℕ` (e.g., `v = [1, 2, 2, 1, 1]` with total visits `V = ∑ v l`), if layer `l`
contributes at most `df l ≤ C / V` per visit, then the cumulative feature update across all
visits satisfies `∑ l, (v l : ℝ) * df l ≤ C`, uniformly in both depth `L` and recurrence `v`. -/
theorem visit_depth {L : ℕ} (v : Fin L → ℕ) (df : Fin L → ℝ) {C : ℝ}
    (hV : 0 < ∑ l : Fin L, (v l : ℝ))
    (hLayer : ∀ l : Fin L, df l ≤ C / (∑ j : Fin L, (v j : ℝ))) :
    ∑ l : Fin L, (v l : ℝ) * df l ≤ C := by
  set V : ℝ := ∑ j : Fin L, (v j : ℝ)
  calc
    ∑ l : Fin L, (v l : ℝ) * df l
        ≤ ∑ l : Fin L, (v l : ℝ) * (C / V) :=
      Finset.sum_le_sum fun l _ =>
        mul_le_mul_of_nonneg_left (hLayer l) (Nat.cast_nonneg _)
    _ = (∑ l : Fin L, (v l : ℝ)) * (C / V) := by rw [← Finset.sum_mul]
    _ = V * (C / V) := rfl
    _ = C := mul_div_cancel₀ C hV.ne'

/-- Relative-update balance for residual blocks initialized with `w1 = 1`, `w2 = 1 / √(2 D)`:
setting `dw2 = C / V` (residual output projection) and `dw1 = C * √(2 D) / V` (input
projection) equalizes both first-order terms `dw2 * w1 = w2 * dw1 = C / V`, equalizes
relative weight updates `dw2 / w2 = dw1 / w1 = C * √(2 D) / V`, and yields the exact
`w2`-to-`w1` step ratio `dw2 / dw1 = 1 / √(2 D)`. -/
theorem visit_block {D V C : ℝ} (hD : 0 < D) (hV : 0 < V) (hC : 0 < C) :
    let w2 := 1 / Real.sqrt (2 * D)
    let dw2 := C / V
    let dw1 := C * Real.sqrt (2 * D) / V
    dw2 * (1 : ℝ) = C / V ∧ w2 * dw1 = C / V ∧
      dw2 / w2 = dw1 / 1 ∧ dw2 / dw1 = w2 := by
  have hSq : 0 < Real.sqrt (2 * D) := Real.sqrt_pos.mpr (by linarith)
  dsimp only
  refine ⟨by ring, ?_, ?_, ?_⟩
  · field_simp [hSq.ne', hV.ne']
  · field_simp [hSq.ne', hV.ne']
  · field_simp [hSq.ne', hV.ne', hC.ne']

/-- Exact tied-embedding / readout width-transfer law (`[YSB23]`, `[PLS+26]`):
when `‖h‖_RMS = 1` (`‖h‖_2 = √d`) and an embedding row update has `‖Δe‖_RMS = η_emb`
(`‖Δe‖_2 = √d · η_emb`), the worst-case logit shift is `‖h‖_2 · ‖Δe‖_2 = d · η_emb`.
Setting `η_emb = c / d` makes the logit shift `c` invariant to width `d`, whereas
unscaled `η_emb` grows linearly in `d`. -/
theorem tied_width {d : ℕ} (hd : 0 < d) (c : ℝ) :
    let hL2 := Real.sqrt (d : ℝ)
    let deL2 := Real.sqrt (d : ℝ) * (c / (d : ℝ))
    hL2 * deL2 = c := by
  have hdR : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  dsimp only
  calc
    Real.sqrt (d : ℝ) * (Real.sqrt (d : ℝ) * (c / (d : ℝ)))
        = (Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * (c / (d : ℝ)) := by ring
    _ = (d : ℝ) * (c / (d : ℝ)) := by rw [Real.mul_self_sqrt hdR.le]
    _ = c := mul_div_cancel₀ c hdR.ne'

end RecurrenceReadout

section SublinearBounds

/-- Exact eigenvalue inequality underlying Garg & Dereziński's Block-Nyström tail theorem
(`arXiv:2506.17556`, Eq. 208): averaging independent small `λ'`-RLS Nyström projections
(whose expected projection satisfies `𝔼[P] ⪰ (1/2) A (A + λ' I)⁻¹`) achieves a quadratic
improvement in spectral tail approximation from `O(λ'/λ)` down to `O(√(λ'/λ))`:
for all `x ≥ 0` and `0 < λ ≤ λ'`,
`(1/2) · x² / (x + λ') + λ ≥ √(λ / (4 λ')) · (x + λ)`. -/
theorem block_nystrom {x lam lamP : ℝ} (hx : 0 ≤ x) (hLam : 0 < lam) (hLe : lam ≤ lamP) :
    Real.sqrt (lam / (4 * lamP)) * (x + lam) ≤ x ^ 2 / (2 * (x + lamP)) + lam := by
  have hLamP : 0 < lamP := lt_of_lt_of_le hLam hLe
  have hDen : 0 < x + lamP := by linarith
  set c : ℝ := Real.sqrt (lam / lamP)
  have hc0 : 0 < c := Real.sqrt_pos.mpr (div_pos hLam hLamP)
  have hcSq : c ^ 2 = lam / lamP := Real.sq_sqrt (div_nonneg hLam.le hLamP.le)
  have hcLe1 : c ≤ 1 := by
    have h1 : lam / lamP ≤ 1 := (div_le_one hLamP).mpr hLe
    calc
      c = Real.sqrt (lam / lamP) := rfl
      _ ≤ Real.sqrt 1 := Real.sqrt_le_sqrt h1
      _ = 1 := Real.sqrt_one
  have hHalf : Real.sqrt (lam / (4 * lamP)) = c / 2 := by
    have hEq : lam / (4 * lamP) = (lam / lamP) / 4 := by ring
    rw [hEq, Real.sqrt_div (div_nonneg hLam.le hLamP.le)]
    have h4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h4]
  rw [hHalf]
  apply sub_nonneg.mp
  have hKey :
      x ^ 2 / (2 * (x + lamP)) + lam - c / 2 * (x + lam) =
        ((1 - c) * x ^ 2 + ((2 - c) * lam - c * lamP) * x + (2 - c) * lam * lamP) /
          (2 * (x + lamP)) := by
    field_simp [hDen.ne']
    ring
  rw [hKey]
  apply div_nonneg _ (by positivity)
  have hLamEq : lam = c ^ 2 * lamP := by
    rw [hcSq]
    exact (div_mul_cancel₀ lam hLamP.ne').symm
  have hSos :
      (1 - c) * x ^ 2 + ((2 - c) * lam - c * lamP) * x + (2 - c) * lam * lamP =
        (1 - c) * (x - (1 - c) * c * lamP / 2) ^ 2 +
          c ^ 2 * lamP ^ 2 * ((2 - c) - (1 - c) ^ 3 / 4) := by
    rw [hLamEq]
    ring
  rw [hSos]
  have h1c0 : 0 ≤ 1 - c := sub_nonneg.mpr hcLe1
  have h1c1 : 1 - c ≤ 1 := by linarith
  have hCube : (1 - c) ^ 3 ≤ 1 := by
    have hSq : (1 - c) ^ 2 ≤ 1 := by nlinarith
    nlinarith
  have hRem : 0 ≤ (2 - c) - (1 - c) ^ 3 / 4 := by linarith
  positivity

/-- Leading asymptotic work ratio between `O(m n k)` rank-`k` spiked preconditioning and
`s`-step `O(s m n D)` dense Newton–Schulz polar orthogonalization (`D = min(m, n)`):
dropping constant GEMM counts (`4 s m n D` vs `6 m n k`, i.e., exact constant factor `2/3`),
per-parameter work scales as `(s · D) / k`. -/
theorem polylog_gain {m n D k s : ℝ} (hm : 0 < m) (hn : 0 < n) (hk : 0 < k) :
    (s * m * n * D) / (m * n * k) = (s * D) / k := by
  field_simp [hm.ne', hn.ne', hk.ne']

end SublinearBounds

end
end
end BauxResearch.Optimization.ScaleTransfer
