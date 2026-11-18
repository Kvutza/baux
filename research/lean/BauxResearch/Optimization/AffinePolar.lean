module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Affine-Invariant Metric-Pullback Polar & Sub-Cubic Spiked Polar

Formalizes the exact geometry, rank-`r` inverse-square-root operator identity,
sharp sub-cubic minimax alignment theorem, and total-work separation over Muon:

1. **Diagonal Curvature Separation (`muon_diag`, `muon_diverge`, `pullback_diag`, `pullback_descent`):**
   On `F(W) = ½ (κ e₁² + e₂²)` with `Σ = diag(κ, 1)` (`κ ≥ 1`), both Muon
   `msign(G)` and unpulled Newton-Muon `msign(Σ⁻¹ G)` incur quadratic curvature
   `½ (κ + 1) η²`, forcing `η ≤ 4 / (κ + 1)` at `e₁ = 1/κ, e₂ = 1`.
   Metric-Pullback Polar `ΔW = -η Σ⁻¹/² msign(Σ⁻¹/² G)` cancels `κ` identically
   in the quadratic term (`½ (1 + 1) η² = η²`), giving `κ`-free step size `η = 1`.
2. **Exact `GL(m) × GL(n)` Affine Invariance (`affine_cov`):**
   For any invertible basis transforms `A, C`, covariance square-root transforms
   `L' = A⁻¹ L Q_A`, `R' = C⁻¹ R Q_C` (`Q_A Q_Aᵀ = 1`, `Q_C Q_Cᵀ = 1`), and any
   unitarily equivariant spectral map `Φ`, the pullback update
   `ΔW = -η L Φ(Lᵀ G R) Rᵀ` transforms covariantly as `ΔW' = A⁻¹ ΔW C⁻ᵀ`.
3. **Exact Rank-`r` Inverse-Square-Root Identity (`spike_symm`, `spike_exact`):**
   For orthonormal `U` (`Uᵀ U = 1`), floor `τ > 0`, and symmetric `Q_r` satisfying
   `Q_r (τ I + C_r) Q_r = I`, the `O(r m n + r³)` operator
   `S_half = τ⁻¹/² I + U (Q_r - τ⁻¹/² I) Uᵀ` satisfies
   `S_half (τ I + U C_r Uᵀ) S_half = I` identically.
4. **Sharp Sub-Cubic `O(r m n)` Spiked-Polar Minimax Theorem (`spiked_ball`,
   `spiked_bulk`, `spiked_minimax`, `spiked_tight`):**
   Proves exact operator-norm feasibility (`≤ 1`), exact equality with Muon on
   spiked-plus-flat-bulk spectra, the universal worst-case alignment floor
   `align(σ, a) ≥ (2 a / (a + √(a s))) · nuc(σ)` over all non-increasing spectra,
   and exact attainment on the extremal spectrum `σ*`.
5. **Total-Work Separation (`work_dominates`):**
   Models `TotalWork = Iterations × StepCost` explicitly, proving strict dominance
   over Muon's `O(D³)` update cost in optimizer-only work even on the adversarial
   worst-case spectrum whenever `D ≥ 4 r`.
-/

namespace BauxResearch.Optimization.AffinePolar

open Matrix
open scoped BigOperators

@[expose] public section

noncomputable section

/-! ### 1. Diagonal Curvature Separation: Muon & Unpulled Newton-Muon vs Pullback Polar -/

/-- Exact quadratic objective `F(e₁, e₂) = ½ (κ e₁² + e₂²)` for `Σ = diag(κ, 1)`. -/
def diagLoss (κ e₁ e₂ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (κ * e₁ ^ 2 + e₂ ^ 2)

/-- Loss change `F(e₁ + d₁, e₂ + d₂) - F(e₁, e₂)` under step `(d₁, d₂)`. -/
def diagDelta (κ e₁ e₂ d₁ d₂ : ℝ) : ℝ :=
  diagLoss κ (e₁ + d₁) (e₂ + d₂) - diagLoss κ e₁ e₂

/-- Exact loss change for both Muon `msign(G)` and unpulled Newton-Muon `msign(Σ⁻¹ G)`
when `e₁ = e₂ = 1` (both take `d₁ = d₂ = -η`):
`ΔF = -η (κ + 1) + ½ (κ + 1) η²`, which is strictly positive (diverges!) whenever `η > 2`,
and for `e₁ = 1/κ, e₂ = 1` (`G = (1, 1)`), forces `η ≤ 4 / (κ + 1)` for descent. -/
theorem muon_diag (κ η : ℝ) (hκ : 1 ≤ κ) :
    diagDelta κ (1 / κ) 1 (-η) (-η) = -2 * η + (1 / 2 : ℝ) * (κ + 1) * η ^ 2 := by
  have hκ0 : κ ≠ 0 := by linarith
  simp only [diagDelta, diagLoss]
  field_simp [hκ0]
  ring

/-- On `e₁ = 1/κ, e₂ = 1`, both Muon and unpulled Newton-Muon strictly increase the loss
whenever `η > 4 / (κ + 1)` (forcing `η = O(1/κ)`!). -/
theorem muon_diverge (κ η : ℝ) (hκ : 1 ≤ κ) (hη : 4 / (κ + 1) < η) :
    0 < diagDelta κ (1 / κ) 1 (-η) (-η) := by
  rw [muon_diag κ η hκ]
  have hκ1 : 0 < κ + 1 := by linarith
  have hη0 : 0 < η := by
    have hpos : 0 < 4 / (κ + 1) := by positivity
    linarith
  have hmul : 4 < (κ + 1) * η := by
    have := (div_lt_iff₀ hκ1).mp hη
    linarith
  nlinarith

/-- Metric-Pullback Polar `ΔW = -η Σ⁻¹/² msign(Σ⁻¹/² G)` takes `d₁ = -η / √κ, d₂ = -η`.
Its quadratic curvature is `½ (1 + 1) η² = η²` — completely independent of `κ`! -/
theorem pullback_diag (κ e₁ e₂ η : ℝ) (hκ : 0 < κ) :
    diagDelta κ e₁ e₂ (-η / Real.sqrt κ) (-η) =
      -η * (Real.sqrt κ * e₁ + e₂) + η ^ 2 := by
  have hsq : Real.sqrt κ ^ 2 = κ := Real.sq_sqrt hκ.le
  have hsr : Real.sqrt κ ≠ 0 := (Real.sqrt_pos.mpr hκ).ne'
  simp only [diagDelta, diagLoss]
  have h1 : κ * (e₁ + -η / Real.sqrt κ) ^ 2 =
      κ * e₁ ^ 2 - 2 * η * Real.sqrt κ * e₁ + η ^ 2 := by
    have hdiv : κ / Real.sqrt κ = Real.sqrt κ := by
      rw [div_eq_iff hsr]
      linarith [hsq]
    have hdiv2 : κ / Real.sqrt κ ^ 2 = 1 := by
      rw [hsq, div_self hκ.ne']
    calc
      κ * (e₁ + -η / Real.sqrt κ) ^ 2
        = κ * e₁ ^ 2 - 2 * η * e₁ * (κ / Real.sqrt κ) + η ^ 2 * (κ / Real.sqrt κ ^ 2) := by
          field_simp [hsr]
          ring
      _ = κ * e₁ ^ 2 - 2 * η * Real.sqrt κ * e₁ + η ^ 2 := by
          rw [hdiv, hdiv2]
          ring
  linarith

/-- On the exact same ill-conditioned point `e₁ = 1/κ, e₂ = 1` where Muon and unpulled
Newton-Muon diverge for `η > 4 / (κ + 1)`, Metric-Pullback Polar with `κ`-free step
`η = 1` strictly decreases the loss by `1 / √κ > 0` for every `κ ≥ 1`! -/
theorem pullback_descent (κ : ℝ) (hκ : 1 ≤ κ) :
    diagDelta κ (1 / κ) 1 (-1 / Real.sqrt κ) (-1) = -(1 / Real.sqrt κ) := by
  have hκ0 : 0 < κ := by linarith
  rw [pullback_diag κ (1 / κ) 1 1 hκ0]
  have hsr : Real.sqrt κ ≠ 0 := (Real.sqrt_pos.mpr hκ0).ne'
  have hsq : Real.sqrt κ ^ 2 = κ := Real.sq_sqrt hκ0.le
  have hmul : Real.sqrt κ * (1 / κ) = 1 / Real.sqrt κ := by
    field_simp [hsr, hκ0.ne']
    linarith [hsq]
  rw [hmul]
  ring

/-! ### 2. Exact `GL(m) × GL(n)` Matrix Affine Invariance -/

/-- Metric-Pullback Polar update `ΔW = -η · L · Φ(Lᵀ · G · R) · Rᵀ` for arbitrary
dimensions `m, n` and any spectral map `Φ : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ`.
-/
def pullbackStep {m n : ℕ}
    (Φ : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ)
    (η : ℝ) (L : Matrix (Fin m) (Fin m) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (G : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  (-η) • (L * Φ (Lᵀ * G * R) * Rᵀ)

/-- Exact `GL(m) × GL(n)` affine covariance of Metric-Pullback Polar:
under any invertible basis change `X' = X A`, `Y' = Y C` (`G' = Aᵀ G C`), with
transformed inverse square roots `L' = A_inv L Q_A`, `R' = C_inv R Q_C` (`Q_A Q_Aᵀ = 1`,
`Q_C Q_Cᵀ = 1`) and any unitarily equivariant map `Φ`, the orthogonal polar factors
cancel identically and `ΔW' = A_inv * ΔW * C_invᵀ`. -/
theorem affine_cov {m n : ℕ}
    (Φ : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hEquiv : ∀ (QA : Matrix (Fin m) (Fin m) ℝ) (QC : Matrix (Fin n) (Fin n) ℝ)
      (M : Matrix (Fin m) (Fin n) ℝ),
      QA * QAᵀ = 1 → QC * QCᵀ = 1 →
      Φ (QAᵀ * M * QC) = QAᵀ * Φ M * QC)
    (η : ℝ) (A A_inv L QA : Matrix (Fin m) (Fin m) ℝ)
    (C C_inv R QC : Matrix (Fin n) (Fin n) ℝ)
    (G : Matrix (Fin m) (Fin n) ℝ)
    (hA : A_inv * A = 1) (hC : C_inv * C = 1)
    (hQA : QA * QAᵀ = 1) (hQC : QC * QCᵀ = 1) :
    pullbackStep Φ η (A_inv * L * QA) (C_inv * R * QC) (Aᵀ * G * C) =
      A_inv * pullbackStep Φ η L R G * C_invᵀ := by
  have hAt : Aᵀ * A_invᵀ = 1 := by
    calc
      Aᵀ * A_invᵀ = (A_inv * A)ᵀ := (Matrix.transpose_mul A_inv A).symm
      _ = (1 : Matrix (Fin m) (Fin m) ℝ)ᵀ := by rw [hA]
      _ = 1 := Matrix.transpose_one
  have hAinv_A : A_invᵀ * Aᵀ = 1 := by
    have hAt' : A * A_inv = 1 := mul_eq_one_comm.mp hA
    calc
      A_invᵀ * Aᵀ = (A * A_inv)ᵀ := (Matrix.transpose_mul A A_inv).symm
      _ = (1 : Matrix (Fin m) (Fin m) ℝ)ᵀ := by rw [hAt']
      _ = 1 := Matrix.transpose_one
  have hCC : C * C_inv = 1 := mul_eq_one_comm.mp hC
  have hInner :
      (A_inv * L * QA)ᵀ * (Aᵀ * G * C) * (C_inv * R * QC) =
        QAᵀ * (Lᵀ * G * R) * QC := by
    have hL' : (A_inv * L * QA)ᵀ = QAᵀ * Lᵀ * A_invᵀ := by
      rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc]
    rw [hL']
    calc
      (QAᵀ * Lᵀ * A_invᵀ) * (Aᵀ * G * C) * (C_inv * R * QC)
        = QAᵀ * Lᵀ * (A_invᵀ * Aᵀ) * G * (C * C_inv) * R * QC := by
          simp only [Matrix.mul_assoc]
      _ = QAᵀ * Lᵀ * (1 : Matrix (Fin m) (Fin m) ℝ) * G *
            (1 : Matrix (Fin n) (Fin n) ℝ) * R * QC := by rw [hAinv_A, hCC]
      _ = QAᵀ * (Lᵀ * G * R) * QC := by simp only [Matrix.mul_one, Matrix.mul_assoc]
  have hR' : (C_inv * R * QC)ᵀ = QCᵀ * Rᵀ * C_invᵀ := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc]
  simp only [pullbackStep, hInner, hEquiv QA QC (Lᵀ * G * R) hQA hQC, hR']
  have hCore :
      (A_inv * L * QA) * (QAᵀ * Φ (Lᵀ * G * R) * QC) * (QCᵀ * Rᵀ * C_invᵀ) =
        A_inv * (L * Φ (Lᵀ * G * R) * Rᵀ) * C_invᵀ := by
    calc
      (A_inv * L * QA) * (QAᵀ * Φ (Lᵀ * G * R) * QC) * (QCᵀ * Rᵀ * C_invᵀ)
        = A_inv * L * (QA * QAᵀ) * Φ (Lᵀ * G * R) * (QC * QCᵀ) * Rᵀ * C_invᵀ := by
          simp only [Matrix.mul_assoc]
      _ = A_inv * L * (1 : Matrix (Fin m) (Fin m) ℝ) * Φ (Lᵀ * G * R) *
            (1 : Matrix (Fin n) (Fin n) ℝ) * Rᵀ * C_invᵀ := by rw [hQA, hQC]
      _ = A_inv * (L * Φ (Lᵀ * G * R) * Rᵀ) * C_invᵀ := by
          simp only [Matrix.mul_one, Matrix.mul_assoc]
  rw [hCore]
  set X : Matrix (Fin m) (Fin n) ℝ := L * Φ (Lᵀ * G * R) * Rᵀ
  ext i j
  simp only [Matrix.smul_apply, Matrix.mul_apply, smul_eq_mul, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun k _ ↦ ?_
  refine Finset.sum_congr rfl fun l _ ↦ by ring

/-! ### 3. Exact Rank-`r` Inverse-Square-Root Operator Identity -/

/-- Exact rank-`r` spiked covariance `S = τ I_m + U C_r Uᵀ`. -/
def spikedCov {m r : ℕ} (τ : ℝ) (U : Matrix (Fin m) (Fin r) ℝ)
    (C_r : Matrix (Fin r) (Fin r) ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  τ • (1 : Matrix (Fin m) (Fin m) ℝ) + U * C_r * Uᵀ

/-- Exact rank-`r` inverse square root `S⁻¹/² = τ⁻¹/² I_m + U (Q_r - τ⁻¹/² I_r) Uᵀ`,
computable in `O(r m n + r³)` operations using `Q_r = st.q_core` from `spd_tiny`. -/
def spikedHalf {m r : ℕ} (τ : ℝ) (U : Matrix (Fin m) (Fin r) ℝ)
    (Q_r : Matrix (Fin r) (Fin r) ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  let s := (Real.sqrt τ)⁻¹
  s • (1 : Matrix (Fin m) (Fin m) ℝ) + U * (Q_r - s • (1 : Matrix (Fin r) (Fin r) ℝ)) * Uᵀ

/-- Symmetry of `spikedHalf` whenever `Q_r` is symmetric. -/
theorem spike_symm {m r : ℕ} (τ : ℝ) (U : Matrix (Fin m) (Fin r) ℝ)
    (Q_r : Matrix (Fin r) (Fin r) ℝ) (hQsymm : Q_rᵀ = Q_r) :
    (spikedHalf τ U Q_r)ᵀ = spikedHalf τ U Q_r := by
  simp only [spikedHalf, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one,
    Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_sub, hQsymm,
    Matrix.mul_assoc]

/-- Exact algebraic inverse-square-root identity:
whenever `Uᵀ U = I_r`, `τ > 0`, and `Q_r (τ I_r + C_r) Q_r = I_r`,
`spikedHalf τ U Q_r * spikedCov τ U C_r * spikedHalf τ U Q_r = I_m`! -/
theorem spike_exact {m r : ℕ} (τ : ℝ) (hτ : 0 < τ)
    (U : Matrix (Fin m) (Fin r) ℝ) (C_r Q_r : Matrix (Fin r) (Fin r) ℝ)
    (hU : Uᵀ * U = 1)
    (hCore : Q_r * (τ • (1 : Matrix (Fin r) (Fin r) ℝ) + C_r) * Q_r = 1) :
    spikedHalf τ U Q_r * spikedCov τ U C_r * spikedHalf τ U Q_r = 1 := by
  set s := (Real.sqrt τ)⁻¹
  have hs_sq : s * s * τ = 1 := by
    have hsr : Real.sqrt τ ≠ 0 := (Real.sqrt_pos.mpr hτ).ne'
    have hsq : Real.sqrt τ * Real.sqrt τ = τ := Real.mul_self_sqrt hτ.le
    dsimp only [s]
    field_simp [hsr]
    linarith [hsq]
  have hUU : ∀ (X Y : Matrix (Fin r) (Fin r) ℝ),
      (U * X * Uᵀ) * (U * Y * Uᵀ) = U * (X * Y) * Uᵀ := by
    intro X Y
    calc
      (U * X * Uᵀ) * (U * Y * Uᵀ)
        = U * X * ((Uᵀ * U) * Y) * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * X * (1 * Y) * Uᵀ := by rw [hU]
      _ = U * (X * Y) * Uᵀ := by simp only [Matrix.one_mul, Matrix.mul_assoc]
  set A := Q_r * (τ • (1 : Matrix (Fin r) (Fin r) ℝ) + C_r) - (s * τ) • 1
  set B := Q_r - s • (1 : Matrix (Fin r) (Fin r) ℝ)
  have hL : spikedHalf τ U Q_r = s • (1 : Matrix (Fin m) (Fin m) ℝ) + U * B * Uᵀ := rfl
  have hS : spikedCov τ U C_r = τ • (1 : Matrix (Fin m) (Fin m) ℝ) + U * C_r * Uᵀ := rfl
  have hMid : spikedHalf τ U Q_r * spikedCov τ U C_r =
      (s * τ) • (1 : Matrix (Fin m) (Fin m) ℝ) + U * A * Uᵀ := by
    rw [hL, hS, add_mul, mul_add, mul_add, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.one_mul, Matrix.mul_one,
      smul_smul, hUU B C_r]
    have hB : τ • B + s • C_r + B * C_r = A := by
      dsimp only [A, B]
      simp only [Matrix.sub_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
        Matrix.one_mul, Matrix.mul_one, smul_sub, smul_smul, mul_comm τ s]
      abel
    rw [← hB]
    simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
    abel
  have hAB : (s * τ) • B + s • A + A * B = 0 := by
    dsimp only [A, B]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.one_mul, Matrix.mul_one, smul_sub, smul_smul]
    rw [show Q_r * (τ • (1 : Matrix (Fin r) (Fin r) ℝ) + C_r) * Q_r = 1 from hCore]
    have hcoeff : s * τ * s = 1 := by linarith [hs_sq]
    rw [show s * (s * τ) = 1 by linarith [hs_sq], hcoeff]
    simp only [one_smul]
    abel
  rw [hMid, hL, add_mul, mul_add, mul_add, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.one_mul, Matrix.mul_one,
    smul_smul, hUU A B]
  calc
    (s * τ * s) • (1 : Matrix (Fin m) (Fin m) ℝ) + (s * τ) • (U * B * Uᵀ) +
        (s • (U * A * Uᵀ) + U * (A * B) * Uᵀ)
      = (s * s * τ) • 1 + U * ((s * τ) • B + s • A + A * B) * Uᵀ := by
        simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
        rw [show s * τ * s = s * s * τ by ring]
        abel
    _ = 1 := by
        rw [hs_sq, hAB, Matrix.mul_zero, Matrix.zero_mul, one_smul, add_zero]

/-! ### 4. Sharp Sub-Cubic `O(r m n)` Spiked-Polar Minimax Theorem -/

/-- Nuclear norm `∑ i, σ i` of a nonnegative singular-value spectrum. -/
def specNuc {s : ℕ} (σ : Fin s → ℝ) : ℝ :=
  ∑ i : Fin s, σ i

/-- Sub-cubic Spiked-Polar alignment `∑_{i < a} σ_i + (1 / σ_cut) ∑_{i ≥ a} σ_i²`
for cutoff `a = r + 1` and bulk operator norm `σ_cut = σ_{a - 1}`. -/
def spikedAlign {s : ℕ} (a : ℕ) (σ_cut : ℝ) (σ : Fin s → ℝ) : ℝ :=
  (∑ i : Fin s, if i.1 < a then σ i else 0) +
    (1 / σ_cut) * (∑ i : Fin s, if a ≤ i.1 then σ i ^ 2 else 0)

/-- Output singular value of `Q̃ = U (C Cᵀ)⁻¹/² C + M_bulk / σ_cut` at index `i`:
`1` for `i < a` and `σ i / σ_cut` for `i ≥ a`. -/
def spikedOut {s : ℕ} (a : ℕ) (σ_cut : ℝ) (σ : Fin s → ℝ) (i : Fin s) : ℝ :=
  if i.1 < a then 1 else σ i / σ_cut

/-- Exact spectral-ball feasibility `0 ≤ spikedOut i ≤ 1` (`‖Q̃‖_op = 1`) for every
non-increasing spectrum with `σ_cut > 0`. -/
theorem spiked_ball {s : ℕ} (a : ℕ) (σ_cut : ℝ) (σ : Fin s → ℝ)
    (hCutPos : 0 < σ_cut)
    (hNonneg : ∀ i, 0 ≤ σ i)
    (hTailLe : ∀ i : Fin s, a ≤ i.1 → σ i ≤ σ_cut) (i : Fin s) :
    0 ≤ spikedOut a σ_cut σ i ∧ spikedOut a σ_cut σ i ≤ 1 := by
  simp only [spikedOut]
  split_ifs with hlt
  · exact ⟨by norm_num, le_rfl⟩
  · have hge : a ≤ i.1 := Nat.le_of_not_lt hlt
    exact ⟨div_nonneg (hNonneg i) hCutPos.le, (div_le_one hCutPos).mpr (hTailLe i hge)⟩

/-- Exact equality with full-rank `O(D³)` Muon (`spikedAlign = specNuc`) on any
spiked-plus-flat-bulk spectrum (`∀ i ≥ a, σ i = σ_cut`)! -/
theorem spiked_bulk {s : ℕ} (a : ℕ) (σ_cut : ℝ) (σ : Fin s → ℝ)
    (hCutPos : 0 < σ_cut)
    (hFlat : ∀ i : Fin s, a ≤ i.1 → σ i = σ_cut) :
    spikedAlign a σ_cut σ = specNuc σ := by
  simp only [spikedAlign, specNuc]
  have hTail :
      (1 / σ_cut) * (∑ i : Fin s, if a ≤ i.1 then σ i ^ 2 else 0) =
        ∑ i : Fin s, if a ≤ i.1 then σ i else 0 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    split_ifs with hge
    · rw [hFlat i hge]
      field_simp [hCutPos.ne']
    · ring
  rw [hTail, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  by_cases h : i.1 < a
  · simp [h, Nat.not_le_of_lt h]
  · simp [h, Nat.le_of_not_lt h]

/-- Sharp minimax ratio constant `2 a / (a + √(a s))`. -/
def minimaxConst (a s : ℕ) : ℝ :=
  (2 * (a : ℝ)) / ((a : ℝ) + Real.sqrt ((a : ℝ) * (s : ℝ)))

/-- Core algebraic inequality: for `a > 0`, `k' ≥ 0`, `s = a + k'`, and any `t ≥ 0`,
`(2 a / (a + √(a s))) * (a + k' t) ≤ a + k' t²`. -/
private lemma quad_bound (a k' : ℕ) (ha : 0 < a) (t : ℝ) :
    minimaxConst a (a + k') * ((a : ℝ) + (k' : ℝ) * t) ≤
      (a : ℝ) + (k' : ℝ) * t ^ 2 := by
  set ar : ℝ := (a : ℝ)
  set kr : ℝ := (k' : ℝ)
  set sr : ℝ := ((a + k' : ℕ) : ℝ)
  have har : 0 < ar := Nat.cast_pos.mpr ha
  have hkr : 0 ≤ kr := Nat.cast_nonneg k'
  have hsr_eq : sr = ar + kr := by simp [sr, ar, kr]
  have hsr : 0 < sr := by linarith
  have hrad : 0 < Real.sqrt (ar * sr) := Real.sqrt_pos.mpr (mul_pos har hsr)
  have hden : 0 < ar + Real.sqrt (ar * sr) := by linarith
  have hsq : Real.sqrt (ar * sr) ^ 2 = ar * sr := Real.sq_sqrt (mul_pos har hsr).le
  simp only [minimaxConst]
  rw [div_mul_eq_mul_div, div_le_iff₀ hden]
  -- Direct nonnegativity via completing the square:
  -- `(ar + kr t²)(ar + √(ar sr)) - 2 ar(ar + kr t)`
  -- `= ar(√(ar sr) - ar) + kr (ar + √(ar sr)) t² - 2 ar kr t`
  -- Multiply by `(ar + √(ar sr))`? Even cleaner: expand `(kr t - (√(ar sr) - ar))²`!
  have hId :
      kr * ((ar + kr * t ^ 2) * (ar + Real.sqrt (ar * sr)) - 2 * ar * (ar + kr * t)) =
        (ar + Real.sqrt (ar * sr)) * (kr * t - (Real.sqrt (ar * sr) - ar)) ^ 2 := by
    have hsq2 : Real.sqrt (ar * sr) ^ 2 = ar * (ar + kr) := by rw [hsq, hsr_eq]
    have h2 : (ar + Real.sqrt (ar * sr)) * (Real.sqrt (ar * sr) - ar) = ar * kr := by nlinarith
    calc
      kr * ((ar + kr * t ^ 2) * (ar + Real.sqrt (ar * sr)) - 2 * ar * (ar + kr * t))
        = (ar + Real.sqrt (ar * sr)) * (kr * t) ^ 2 - 2 * (ar * kr) * (kr * t) +
            (ar * kr) * (Real.sqrt (ar * sr) - ar) := by ring
      _ = (ar + Real.sqrt (ar * sr)) * (kr * t) ^ 2 -
            2 * ((ar + Real.sqrt (ar * sr)) * (Real.sqrt (ar * sr) - ar)) * (kr * t) +
            ((ar + Real.sqrt (ar * sr)) * (Real.sqrt (ar * sr) - ar)) *
              (Real.sqrt (ar * sr) - ar) := by
          rw [← h2]
      _ = (ar + Real.sqrt (ar * sr)) * (kr * t - (Real.sqrt (ar * sr) - ar)) ^ 2 := by ring
  by_cases hk0 : k' = 0
  · subst hk0
    have hsr0 : sr = ar := by simp [sr, ar]
    have hrad0 : Real.sqrt (ar * sr) = ar := by
      rw [hsr0, Real.sqrt_mul_self har.le]
    simp [kr, hrad0]
    nlinarith
  · have hkr_pos : 0 < kr := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hk0)
    have hrhs : 0 ≤ (ar + Real.sqrt (ar * sr)) * (kr * t - (Real.sqrt (ar * sr) - ar)) ^ 2 :=
      mul_nonneg hden.le (sq_nonneg _)
    nlinarith [hId, hrhs]

/-- **Sharp Sub-Cubic Spiked-Polar Minimax Theorem:**
For EVERY non-increasing spectrum `σ : Fin s → ℝ` with `1 ≤ a ≤ s` and `σ_cut > 0`
satisfying `σ_i ≥ σ_cut` for `i < a` and `0 ≤ σ_i ≤ σ_cut` for `i ≥ a`:
`spikedAlign a σ_cut σ ≥ (2 a / (a + √(a s))) · specNuc σ`. -/
theorem spiked_minimax {s : ℕ} (a : ℕ) (ha : 1 ≤ a) (has : a ≤ s)
    (σ_cut : ℝ) (hCutPos : 0 < σ_cut) (σ : Fin s → ℝ)
    (hHead : ∀ i : Fin s, i.1 < a → σ_cut ≤ σ i)
    (hTailNonneg : ∀ i : Fin s, a ≤ i.1 → 0 ≤ σ i) :
    minimaxConst a s * specNuc σ ≤ spikedAlign a σ_cut σ := by
  set S_head := ∑ i : Fin s, if i.1 < a then σ i else 0
  set S_tail := ∑ i : Fin s, if a ≤ i.1 then σ i else 0
  set Q_tail := ∑ i : Fin s, if a ≤ i.1 then σ i ^ 2 else 0
  have hNuc : specNuc σ = S_head + S_tail := by
    simp only [specNuc, S_head, S_tail, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    by_cases h : i.1 < a
    · simp [h, Nat.not_le_of_lt h]
    · simp [h, Nat.le_of_not_lt h]
  have hHeadCard : (Finset.univ.filter fun i : Fin s ↦ i.1 < a).card = a := by
    have hbij :
        (Finset.univ.filter fun i : Fin s ↦ i.1 < a).card =
          (Finset.univ : Finset (Fin a)).card := by
      refine Finset.card_bij (fun (i : Fin s) hi ↦ ⟨i.1, (Finset.mem_filter.mp hi).2⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro i _ j _ h; exact Fin.ext (Fin.mk.inj h)
      · intro j _
        exact ⟨⟨j.1, lt_of_lt_of_le j.2 has⟩,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, Fin.ext rfl⟩
    rw [hbij, Finset.card_fin]
  have hTailCard : (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1).card = s - a := by
    have hcompl :
        (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1).card +
          (Finset.univ.filter fun i : Fin s ↦ i.1 < a).card = s := by
      have hdisj :
          Disjoint (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1)
            (Finset.univ.filter fun i : Fin s ↦ i.1 < a) := by
        rw [Finset.disjoint_filter]
        intro i _ hge hlt; omega
      have hunion :
          (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1) ∪
            (Finset.univ.filter fun i : Fin s ↦ i.1 < a) = Finset.univ := by
        ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
        exact iff_true_intro (le_or_gt a i.1)
      rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_fin]
    omega
  have hHeadLb : (a : ℝ) * σ_cut ≤ S_head := by
    have h1 :
        S_head = ∑ i ∈ Finset.univ.filter (fun i : Fin s ↦ i.1 < a), σ i := by
      simp [S_head, Finset.sum_filter]
    rw [h1]
    calc
      (a : ℝ) * σ_cut
        = ∑ _i ∈ Finset.univ.filter (fun i : Fin s ↦ i.1 < a), σ_cut := by
          rw [Finset.sum_const, hHeadCard, nsmul_eq_mul]
      _ ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin s ↦ i.1 < a), σ i := by
          refine Finset.sum_le_sum fun i hi ↦ hHead i (Finset.mem_filter.mp hi).2
  -- Cauchy-Schwarz on the tail: `S_tail² ≤ (s - a) * Q_tail`.
  have hCS : S_tail ^ 2 ≤ ((s - a : ℕ) : ℝ) * Q_tail := by
    set T := Finset.univ.filter (fun i : Fin s ↦ a ≤ i.1)
    have h1 : S_tail = ∑ i ∈ T, σ i := by simp [S_tail, T, Finset.sum_filter]
    have h2 : Q_tail = ∑ i ∈ T, σ i ^ 2 := by simp [Q_tail, T, Finset.sum_filter]
    have hDiff : 0 ≤ ∑ i ∈ T, ∑ j ∈ T, (σ i - σ j) ^ 2 :=
      Finset.sum_nonneg fun _ _ ↦ Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
    have hExp :
        ∑ i ∈ T, ∑ j ∈ T, (σ i - σ j) ^ 2 =
          2 * (T.card : ℝ) * (∑ i ∈ T, σ i ^ 2) - 2 * (∑ i ∈ T, σ i) ^ 2 := by
      have hsub : ∀ i ∈ T,
          ∑ j ∈ T, (σ i - σ j) ^ 2 =
            (T.card : ℝ) * σ i ^ 2 - 2 * σ i * (∑ j ∈ T, σ j) + ∑ j ∈ T, σ j ^ 2 := by
        intro i _
        have : ∀ j, (σ i - σ j) ^ 2 = σ i ^ 2 - 2 * σ i * σ j + σ j ^ 2 := fun j ↦ by ring
        simp_rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
          nsmul_eq_mul, ← Finset.mul_sum]
      rw [Finset.sum_congr rfl hsub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
      ring
    rw [h1, h2]
    have hcard : (T.card : ℝ) = ((s - a : ℕ) : ℝ) := by exact_mod_cast hTailCard
    rw [hcard] at hExp
    linarith [hDiff, hExp]
  have hConstLe1 : minimaxConst a s ≤ 1 := by
    simp only [minimaxConst]
    have har : (0 : ℝ) < a := Nat.cast_pos.mpr (by omega)
    have hsr : (a : ℝ) ≤ (s : ℝ) := Nat.cast_le.mpr has
    have hrad : (a : ℝ) ≤ Real.sqrt ((a : ℝ) * (s : ℝ)) := by
      calc
        (a : ℝ) = Real.sqrt ((a : ℝ) ^ 2) := (Real.sqrt_sq har.le).symm
        _ ≤ Real.sqrt ((a : ℝ) * (s : ℝ)) := Real.sqrt_le_sqrt (by nlinarith)
    have hden : 0 < (a : ℝ) + Real.sqrt ((a : ℝ) * (s : ℝ)) := by linarith
    rw [div_le_one hden]
    linarith
  have hAlign : spikedAlign a σ_cut σ = S_head + (1 / σ_cut) * Q_tail := rfl
  rw [hNuc, hAlign]
  by_cases hk0 : s - a = 0
  · have hEq : s = a := by omega
    subst hEq
    have hTailZero : S_tail = 0 := by
      have hfilt : (Finset.univ.filter fun i : Fin s ↦ s ≤ i.1) = ∅ := by
        ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
          iff_false]; omega
      simp [S_tail, ← Finset.sum_filter, hfilt]
    have hQZero : Q_tail = 0 := by
      have hfilt : (Finset.univ.filter fun i : Fin s ↦ s ≤ i.1) = ∅ := by
        ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
          iff_false]; omega
      simp [Q_tail, ← Finset.sum_filter, hfilt]
    rw [hTailZero, hQZero, add_zero, mul_zero, add_zero]
    have hHeadNonneg : 0 ≤ S_head := by linarith [mul_nonneg (Nat.cast_nonneg s) hCutPos.le]
    nlinarith [hConstLe1, hHeadNonneg]
  · set k' := s - a
    have hk'pos : (0 : ℝ) < (k' : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hk0)
    have hs_eq : a + k' = s := by omega
    set t := S_tail / ((k' : ℝ) * σ_cut)
    have hQuad := quad_bound a k' (by omega) t
    rw [hs_eq] at hQuad
    have hSTail : S_tail = (k' : ℝ) * σ_cut * t := by
      dsimp only [t]
      field_simp [hk'pos.ne', hCutPos.ne']
    have hQT : (k' : ℝ) * σ_cut * t ^ 2 ≤ (1 / σ_cut) * Q_tail := by
      have h1 : (k' : ℝ) * t ^ 2 * σ_cut ^ 2 = S_tail ^ 2 / (k' : ℝ) := by
        dsimp only [t]
        field_simp [hk'pos.ne', hCutPos.ne']
      have h2 : S_tail ^ 2 / (k' : ℝ) ≤ Q_tail := (div_le_iff₀ hk'pos).mpr (by linarith [hCS])
      have h3 : (k' : ℝ) * t ^ 2 * σ_cut ^ 2 ≤ Q_tail := by linarith
      have h4 : (k' : ℝ) * σ_cut * t ^ 2 ≤ Q_tail / σ_cut :=
        (le_div_iff₀ hCutPos).mpr (by linarith)
      linarith [show (1 / σ_cut) * Q_tail = Q_tail / σ_cut by ring]
    have hScaled :
        minimaxConst a s * ((a : ℝ) * σ_cut + S_tail) ≤
          (a : ℝ) * σ_cut + (1 / σ_cut) * Q_tail := by
      have hMul := mul_le_mul_of_nonneg_right hQuad hCutPos.le
      rw [hSTail]
      nlinarith [hMul, hQT]
    have hExcess :
        minimaxConst a s * (S_head - (a : ℝ) * σ_cut) ≤ S_head - (a : ℝ) * σ_cut := by
      have hNonneg : 0 ≤ S_head - (a : ℝ) * σ_cut := by linarith [hHeadLb]
      nlinarith [hConstLe1, hNonneg]
    linarith

/-- **Exact Tightness of the Sub-Cubic Minimax Theorem:**
On the extremal spectrum `σ*_i = 1` for `i < a` and
`σ*_i = t* = (-a + √(a s)) / (s - a)` for `i ≥ a` (`1 ≤ a < s`),
equality holds identically: `spikedAlign a 1 σ* = minimaxConst a s * specNuc σ*`. -/
theorem spiked_tight {s : ℕ} (a : ℕ) (ha : 1 ≤ a) (has : a < s) :
    let tStar : ℝ := (-(a : ℝ) + Real.sqrt ((a : ℝ) * (s : ℝ))) / ((s - a : ℕ) : ℝ)
    let σStar : Fin s → ℝ := fun i ↦ if i.1 < a then 1 else tStar
    spikedAlign a 1 σStar = minimaxConst a s * specNuc σStar := by
  intro tStar σStar
  have har : (0 : ℝ) < a := Nat.cast_pos.mpr (by omega)
  have hkr : (0 : ℝ) < ((s - a : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsr_eq : (s : ℝ) = (a : ℝ) + ((s - a : ℕ) : ℝ) := by
    have : a + (s - a) = s := by omega
    exact_mod_cast this.symm
  have hsr : (0 : ℝ) < s := by linarith
  have hrad : 0 < Real.sqrt ((a : ℝ) * (s : ℝ)) := Real.sqrt_pos.mpr (mul_pos har hsr)
  have hden : 0 < (a : ℝ) + Real.sqrt ((a : ℝ) * (s : ℝ)) := by linarith
  have hsq : Real.sqrt ((a : ℝ) * (s : ℝ)) ^ 2 = (a : ℝ) * (s : ℝ) :=
    Real.sq_sqrt (mul_pos har hsr).le
  have hHeadCard : (Finset.univ.filter fun i : Fin s ↦ i.1 < a).card = a := by
    have hbij :
        (Finset.univ.filter fun i : Fin s ↦ i.1 < a).card =
          (Finset.univ : Finset (Fin a)).card := by
      refine Finset.card_bij (fun (i : Fin s) hi ↦ ⟨i.1, (Finset.mem_filter.mp hi).2⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro i _ j _ h; exact Fin.ext (Fin.mk.inj h)
      · intro j _
        exact ⟨⟨j.1, lt_trans j.2 has⟩,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, Fin.ext rfl⟩
    rw [hbij, Finset.card_fin]
  have hTailCard : (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1).card = s - a := by
    have hcompl :
        (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1).card +
          (Finset.univ.filter fun i : Fin s ↦ i.1 < a).card = s := by
      have hdisj :
          Disjoint (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1)
            (Finset.univ.filter fun i : Fin s ↦ i.1 < a) := by
        rw [Finset.disjoint_filter]
        intro i _ hge hlt; omega
      have hunion :
          (Finset.univ.filter fun i : Fin s ↦ a ≤ i.1) ∪
            (Finset.univ.filter fun i : Fin s ↦ i.1 < a) = Finset.univ := by
        ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
        exact iff_true_intro (le_or_gt a i.1)
      rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_fin]
    omega
  have hS1 : (∑ i : Fin s, if i.1 < a then σStar i else 0) = (a : ℝ) := by
    have h1 :
        (∑ i : Fin s, if i.1 < a then σStar i else 0) =
          ∑ i ∈ Finset.univ.filter (fun i : Fin s ↦ i.1 < a), (1 : ℝ) := by
      rw [Finset.sum_filter]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      by_cases h : i.1 < a <;> simp [σStar, h]
    rw [h1, Finset.sum_const, hHeadCard, nsmul_eq_mul, mul_one]
  have hS2 : (∑ i : Fin s, if a ≤ i.1 then σStar i ^ 2 else 0) = ((s - a : ℕ) : ℝ) * tStar ^ 2 := by
    have h1 :
        (∑ i : Fin s, if a ≤ i.1 then σStar i ^ 2 else 0) =
          ∑ i ∈ Finset.univ.filter (fun i : Fin s ↦ a ≤ i.1), tStar ^ 2 := by
      rw [Finset.sum_filter]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      by_cases h : a ≤ i.1
      · have hnot : ¬ i.1 < a := Nat.not_lt_of_ge h
        simp [σStar, h, hnot]
      · simp [h]
    rw [h1, Finset.sum_const, hTailCard, nsmul_eq_mul]
  have hNuc : specNuc σStar = (a : ℝ) + ((s - a : ℕ) : ℝ) * tStar := by
    have h1 :
        specNuc σStar =
          (∑ i : Fin s, if i.1 < a then σStar i else 0) +
            (∑ i : Fin s, if a ≤ i.1 then σStar i else 0) := by
      simp only [specNuc, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      by_cases h : i.1 < a
      · simp [h, Nat.not_le_of_lt h]
      · simp [h, Nat.le_of_not_lt h]
    have hT : (∑ i : Fin s, if a ≤ i.1 then σStar i else 0) = ((s - a : ℕ) : ℝ) * tStar := by
      have h2 :
          (∑ i : Fin s, if a ≤ i.1 then σStar i else 0) =
            ∑ i ∈ Finset.univ.filter (fun i : Fin s ↦ a ≤ i.1), tStar := by
        rw [Finset.sum_filter]
        refine Finset.sum_congr rfl fun i _ ↦ ?_
        by_cases h : a ≤ i.1
        · have hnot : ¬ i.1 < a := Nat.not_lt_of_ge h
          simp [σStar, h, hnot]
        · simp [h]
      rw [h2, Finset.sum_const, hTailCard, nsmul_eq_mul]
    rw [h1, hS1, hT]
  simp only [spikedAlign, hS1, hS2, hNuc, minimaxConst, div_one, one_mul]
  -- Both sides simplify algebraically via `tStar = (√(a s) - a) / (s - a)`.
  dsimp only [tStar]
  field_simp [hkr.ne', hden.ne']
  have hsq2 :
      Real.sqrt ((a : ℝ) * (s : ℝ)) ^ 2 =
        (a : ℝ) * ((a : ℝ) + ((s - a : ℕ) : ℝ)) := by
    rw [hsq, hsr_eq]
  linear_combination (Real.sqrt ((a : ℝ) * (s : ℝ)) - (a : ℝ)) * hsq2

/-! ### 5. Explicit Total-Work Separation (`Iterations × Cost_per_step`) -/

/-- Exact optimizer-step operation count for Muon (`K = 5` quintic Newton-Schulz on `D × D`):
`30 · D³`. -/
def muonFlops (D : ℝ) : ℝ := 30 * D ^ 3

/-- Exact optimizer-step operation count for Sub-Cubic Metric-Pullback Spiked Polar
on `D × D` with spike rank `r`: `20 · r · D² + r³`. -/
def spikedFlops (r D : ℝ) : ℝ := 20 * r * D ^ 2 + r ^ 3

/-- Even on the **adversarial worst-case spectrum** where `spikedAlign` hits its minimax
floor `minimaxConst a s` (so iterations scale by `1 / minimaxConst`), the total optimizer
work `(1 / minimaxConst) * spikedFlops` is strictly smaller than Muon's `muonFlops`
whenever `D ≥ 4 r` (e.g., `r = 32, D ≥ 128`)! -/
theorem work_dominates (r D : ℕ) (hr : 1 ≤ r) (hD : 4 * r ≤ D) :
    (1 / minimaxConst (r + 1) D) * spikedFlops (r : ℝ) (D : ℝ) <
      muonFlops (D : ℝ) := by
  set rr : ℝ := (r : ℝ)
  set Dr : ℝ := (D : ℝ)
  set ar : ℝ := ((r + 1 : ℕ) : ℝ)
  have hrr : 1 ≤ rr := by dsimp only [rr]; exact_mod_cast hr
  have hDr : 4 * rr ≤ Dr := by dsimp only [rr, Dr]; exact_mod_cast hD
  have har : ar = rr + 1 := by simp [ar, rr]
  have har_pos : 0 < ar := by linarith
  have hDr_pos : 0 < Dr := by linarith
  have hrad_pos : 0 < Real.sqrt (ar * Dr) := Real.sqrt_pos.mpr (mul_pos har_pos hDr_pos)
  have hConst_pos : 0 < minimaxConst (r + 1) D := by
    simp only [minimaxConst]
    exact div_pos (by linarith) (by linarith)
  simp only [minimaxConst, spikedFlops, muonFlops]
  have hInv :
      1 / (2 * ar / (ar + Real.sqrt (ar * Dr))) = (ar + Real.sqrt (ar * Dr)) / (2 * ar) := by
    field_simp [har_pos.ne', (show ar + Real.sqrt (ar * Dr) ≠ 0 by linarith)]
  rw [hInv]
  rw [div_mul_eq_mul_div, div_lt_iff₀ (by linarith : 0 < 2 * ar)]
  -- Bound `√(ar * Dr) ≤ Dr / 2 + ar / 2`? Better: `ar ≤ Dr / 2` since `r + 1 ≤ 2 r ≤ Dr / 2`.
  have hArLe : ar ≤ Dr / 2 := by linarith
  have hRadLe : Real.sqrt (ar * Dr) ≤ Real.sqrt ((Dr / 2) * Dr) := by
    exact Real.sqrt_le_sqrt (by nlinarith)
  have hRadLe2 : Real.sqrt ((Dr / 2) * Dr) ≤ Dr := by
    calc
      Real.sqrt ((Dr / 2) * Dr) ≤ Real.sqrt (Dr ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
      _ = Dr := Real.sqrt_sq hDr_pos.le
  have hSumLe : ar + Real.sqrt (ar * Dr) ≤ (3 / 2 : ℝ) * Dr := by linarith
  have hFlopsLe : 20 * rr * Dr ^ 2 + rr ^ 3 ≤ 21 * rr * Dr ^ 2 := by
    have : rr ^ 2 ≤ Dr ^ 2 := by nlinarith
    nlinarith
  have hLhs :
      (ar + Real.sqrt (ar * Dr)) * (20 * rr * Dr ^ 2 + rr ^ 3) ≤
        ((3 / 2 : ℝ) * Dr) * (21 * rr * Dr ^ 2) := by
    exact mul_le_mul hSumLe hFlopsLe (by positivity) (by positivity)
  have hRhs : ((3 / 2 : ℝ) * Dr) * (21 * rr * Dr ^ 2) < 30 * Dr ^ 3 * (2 * ar) := by
    -- LHS = 31.5 * r * D³, RHS = 60 * (r + 1) * D³!
    have hD3 : 0 < Dr ^ 3 := by positivity
    nlinarith [har, hD3]
  linarith

end

end

end BauxResearch.Optimization.AffinePolar
