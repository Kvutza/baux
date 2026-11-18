import BauxResearch.Bench.Setups.KaczVel

/-!
# Certified 2nd-Order Velocity-Extrapolated `0-W^T` Kaczmarz Theorems (`KaczVel`)

Proves four core results against `BauxResearch.Bench.Setups.KaczVel`:

1. **Exact 1st-Order Kaczmarz Ramp Lag Lower Bound (`first_exact`, `first_lag`):**
   On any constant-velocity ramp `W_t = W_0 + t • d` with `‖d‖ = G η`, 1st-order Kaczmarz starting
   from `e_0 = 0` obeys `‖e_t‖ = (G η / γ) (1 - (1 - γ)^t)` for all `t`, hence NEVER drops below
   `G η / (2 γ)` for all `t ≥ ⌈log 2 / γ⌉`.
2. **Exact `2 × 2` Quadratic Lyapunov Contraction (`lyap_equiv`, `lyap_contract`, `smooth_bound`):**
   For damped gain `κ = γ / 4` and `Q_γ(e, v) = ‖e‖² - (1 / γ) ⟨e, v⟩ + (4 / γ²) ‖v‖²`:
   - Explicit equivalence `(3 / 4)(‖e‖² + ‖v‖²) ≤ Q_γ(e, v) ≤ (5 / γ²)(‖e‖² + ‖v‖²)`,
   - Exact 1-step ramp contraction `Q_γ(e', v') ≤ (1 - γ / 8) Q_γ(e, v)` (zero ramp lag),
   - Smooth-trajectory bound under `‖a_t‖ ≤ H η²`: steady-state error `≤ 64 H η² / γ²`.
3. **Random-Projector Stochastic Stability (`rand_stable`, `rand_sharp`):**
   For any finite probability space of orthogonal projectors `P_ω` (`P_ω² = P_ω`, `P_ω* = P_ω`,
   `∑ p_ω P_ω = γ I`), proves the EXACT open stability condition `0 < κ < 2 γ / (2 - γ)` with
   explicit quadratic Lyapunov contraction `𝔼_ω[Q(e'_ω, v'_ω)] ≤ ρ_rand(γ, κ) Q(e, v)` (`ρ < 1`),
   plus sharpness `rand_sharp` at `2 γ / (2 - γ) ≤ κ < 2 γ`.
4. **Sealed Benchmark Bounds (`velUpper`, `velLower`):**
   Both registered cleanly against `velSpec` in `BauxResearch.Bench.Setups.KaczVel`.
-/

namespace BauxResearch.Bench.Theorems.KaczVel

open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Bench.Setups.KaczVel

noncomputable section

/-! ### 1. Exact 1st-Order Kaczmarz Ramp Lag Lower Bound -/

/-- 1st-order `0-W^T` Kaczmarz recursion `B_{t+1} = B_t + γ (W_t - B_t)`. -/
def firstIter {E : Type*} [AddCommGroup E] [Module ℝ E]
    (gamma : ℝ) (W : ℕ → E) (b0 : E) : ℕ → E
  | 0 => b0
  | t + 1 => firstIter gamma W b0 t + gamma • (W t - firstIter gamma W b0 t)

/-- Exact closed-form error of 1st-order Kaczmarz starting at `e_0 = 0` on any constant-velocity
ramp `W_t = w0 + t • d`: `e_t = -((1 - (1 - γ)^t) / γ) • d`. -/
theorem first_exact {E : Type*} [AddCommGroup E] [Module ℝ E]
    {gamma : ℝ} (hGam : gamma ≠ 0) (w0 d : E) :
    ∀ t : ℕ,
      firstIter gamma (fun k ↦ w0 + (k : ℝ) • d) w0 t - (w0 + (t : ℝ) • d) =
        -((1 - (1 - gamma) ^ t) / gamma) • d
  | 0 => by simp [firstIter]
  | t + 1 => by
      set W : ℕ → E := fun k ↦ w0 + (k : ℝ) • d
      have ih := first_exact hGam w0 d t
      have hStep : firstIter gamma W w0 (t + 1) - W (t + 1) =
          (1 - gamma) • (firstIter gamma W w0 t - W t) - d := by
        have hW : W (t + 1) = W t + d := by
          simp only [W, Nat.cast_add, Nat.cast_one, add_smul, one_smul, add_assoc]
        simp only [firstIter, hW]
        rw [sub_smul, one_smul, smul_sub, smul_sub]
        abel
      rw [hStep, ih, smul_smul]
      have hScalar :
          (1 - gamma) * -((1 - (1 - gamma) ^ t) / gamma) - 1 =
            -((1 - (1 - gamma) ^ (t + 1)) / gamma) := by
        field_simp [hGam]
        ring
      calc
        ((1 - gamma) * -((1 - (1 - gamma) ^ t) / gamma)) • d - d
            = ((1 - gamma) * -((1 - (1 - gamma) ^ t) / gamma) - 1) • d := by
                rw [sub_smul, one_smul]
        _ = (-((1 - (1 - gamma) ^ (t + 1)) / gamma)) • d := by rw [hScalar]

/-- Exact 1st-order Kaczmarz ramp lag identity and irreducible `Ω(G η / γ)` floor:
on `W_t = w0 + t • d` with `‖d‖ = G η` and `e_0 = 0`, `‖e_t‖ = (G η / γ) (1 - (1 - γ)^t)` for all
`t`, and `‖e_t‖ ≥ G η / (2 γ)` for all `t ≥ ⌈log 2 / γ⌉`. -/
theorem first_lag {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {gamma gEta : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1) (w0 d : E) (hd : ‖d‖ = gEta) :
    (∀ t : ℕ,
      ‖firstIter gamma (fun k ↦ w0 + (k : ℝ) • d) w0 t - (w0 + (t : ℝ) • d)‖ =
        (gEta / gamma) * (1 - (1 - gamma) ^ t)) ∧
    (∀ t : ℕ, Nat.ceil (Real.log 2 / gamma) ≤ t →
      gEta / (2 * gamma) ≤
        ‖firstIter gamma (fun k ↦ w0 + (k : ℝ) • d) w0 t - (w0 + (t : ℝ) • d)‖) := by
  have hExact : ∀ t : ℕ,
      ‖firstIter gamma (fun k ↦ w0 + (k : ℝ) • d) w0 t - (w0 + (t : ℝ) • d)‖ =
        (gEta / gamma) * (1 - (1 - gamma) ^ t) := by
    intro t
    rw [first_exact hGam0.ne' w0 d t, norm_smul, hd]
    have hPowLe : (1 - gamma) ^ t ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have hCoeffNonneg : 0 ≤ (1 - (1 - gamma) ^ t) / gamma := div_nonneg (by linarith) hGam0.le
    rw [Real.norm_eq_abs, abs_neg, abs_of_nonneg hCoeffNonneg]
    ring
  refine ⟨hExact, fun t ht ↦ ?_⟩
  rw [hExact t]
  have hgNonneg : 0 ≤ gEta := hd ▸ norm_nonneg d
  have hLogLe : Real.log 2 / gamma ≤ (t : ℝ) :=
    (Nat.le_ceil (Real.log 2 / gamma)).trans (Nat.cast_le.mpr ht)
  have hMul : Real.log 2 ≤ gamma * (t : ℝ) := by
    have h1 := (div_le_iff₀ hGam0).mp hLogLe
    linarith
  have hExpGe : (2 : ℝ) ≤ Real.exp (gamma * (t : ℝ)) := by
    calc
      (2 : ℝ) = Real.exp (Real.log 2) := (Real.exp_log (by norm_num)).symm
      _ ≤ Real.exp (gamma * (t : ℝ)) := Real.exp_le_exp.mpr hMul
  have hExpNeg : Real.exp (-(gamma * (t : ℝ))) ≤ 1 / 2 := by
    rw [Real.exp_neg, one_div]
    exact inv_anti₀ (by norm_num) hExpGe
  have hPowExp : (1 - gamma) ^ t ≤ Real.exp (-(gamma * (t : ℝ))) := by
    have hBase : 1 - gamma ≤ Real.exp (-gamma) := by
      simpa [sub_eq_add_neg, add_comm] using Real.add_one_le_exp (-gamma)
    calc
      (1 - gamma) ^ t ≤ (Real.exp (-gamma)) ^ t := pow_le_pow_left₀ (by linarith) hBase t
      _ = Real.exp ((t : ℝ) * (-gamma)) := (Real.exp_nat_mul (-gamma) t).symm
      _ = Real.exp (-(gamma * (t : ℝ))) := by ring_nf
  have hHalf : (1 / 2 : ℝ) ≤ 1 - (1 - gamma) ^ t := by linarith
  have hScale : gEta / (2 * gamma) = (gEta / gamma) * (1 / 2) := by ring
  rw [hScale]
  exact mul_le_mul_of_nonneg_left hHalf (div_nonneg hgNonneg hGam0.le)

/-! ### 2. Exact `2 × 2` Quadratic Lyapunov Contraction for `KaczVel` (`κ = γ / 4`) -/

/-- Explicit quadratic Lyapunov functional `Q_γ(e, v) = ‖e‖² - (1 / γ) ⟨e, v⟩ + (4 / γ²) ‖v‖²`
for 2nd-order velocity-extrapolated `0-W^T` Kaczmarz at gain `κ = γ / 4`. -/
def lyapQ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (gamma : ℝ) (e v : E) : ℝ :=
  ‖e‖ ^ 2 - (1 / gamma) * inner ℝ e v + (4 / gamma ^ 2) * ‖v‖ ^ 2

/-- Square-root Lyapunov norm `Φ_γ(e, v) = √(Q_γ(e, v))`. -/
def lyapPhi {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (gamma : ℝ) (e v : E) : ℝ :=
  Real.sqrt (lyapQ gamma e v)

private lemma lyap_sos {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam : 0 < gamma) (e v : E) :
    lyapQ gamma e v =
        ‖e - (1 / (2 * gamma)) • v‖ ^ 2 + (15 / (4 * gamma ^ 2)) * ‖v‖ ^ 2 ∧
      lyapQ gamma e v =
        (3 / 4 : ℝ) * ‖e‖ ^ 2 + ‖(1 / 2 : ℝ) • e - (1 / gamma) • v‖ ^ 2 +
          (3 / gamma ^ 2) * ‖v‖ ^ 2 ∧
      lyapQ gamma e v =
        (5 / 4 : ℝ) * ‖e‖ ^ 2 + (5 / gamma ^ 2) * ‖v‖ ^ 2 -
          ‖(1 / 2 : ℝ) • e + (1 / gamma) • v‖ ^ 2 := by
  have h1 : ‖e - (1 / (2 * gamma)) • v‖ ^ 2 =
      ‖e‖ ^ 2 - (1 / gamma) * inner ℝ e v + (1 / (4 * gamma ^ 2)) * ‖v‖ ^ 2 := by
    rw [norm_sub_sq_real, inner_smul_right, norm_smul, Real.norm_of_nonneg (by positivity)]
    field_simp [hGam.ne']
    ring
  have h2 : ‖(1 / 2 : ℝ) • e - (1 / gamma) • v‖ ^ 2 =
      (1 / 4 : ℝ) * ‖e‖ ^ 2 - (1 / gamma) * inner ℝ e v + (1 / gamma ^ 2) * ‖v‖ ^ 2 := by
    rw [norm_sub_sq_real, inner_smul_left, inner_smul_right, norm_smul, norm_smul,
      Real.norm_of_nonneg (by norm_num), Real.norm_of_nonneg (by positivity)]
    simp only [conj_trivial]
    field_simp [hGam.ne']
    ring
  have h3 : ‖(1 / 2 : ℝ) • e + (1 / gamma) • v‖ ^ 2 =
      (1 / 4 : ℝ) * ‖e‖ ^ 2 + (1 / gamma) * inner ℝ e v + (1 / gamma ^ 2) * ‖v‖ ^ 2 := by
    rw [norm_add_sq_real, inner_smul_left, inner_smul_right, norm_smul, norm_smul,
      Real.norm_of_nonneg (by norm_num), Real.norm_of_nonneg (by positivity)]
    simp only [conj_trivial]
    field_simp [hGam.ne']
    ring
  refine ⟨?_, ?_, ?_⟩
  · unfold lyapQ
    rw [h1]
    field_simp [hGam.ne']
    ring
  · unfold lyapQ
    rw [h2]
    field_simp [hGam.ne']
    ring
  · unfold lyapQ
    rw [h3]
    field_simp [hGam.ne']
    ring

/-- Explicit quadratic equivalence `(3 / 4)(‖e‖² + ‖v‖²) ≤ Q_γ(e, v) ≤ (5 / γ²)(‖e‖² + ‖v‖²)`
for all `γ ∈ (0, 1)`. -/
theorem lyap_equiv {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1) (e v : E) :
    (3 / 4 : ℝ) * (‖e‖ ^ 2 + ‖v‖ ^ 2) ≤ lyapQ gamma e v ∧
      lyapQ gamma e v ≤ (5 / gamma ^ 2) * (‖e‖ ^ 2 + ‖v‖ ^ 2) := by
  have ⟨_, hLo, hHi⟩ := lyap_sos hGam0 e v
  have hGamSq : gamma ^ 2 ≤ 1 := by nlinarith
  have hGamSqPos : 0 < gamma ^ 2 := by positivity
  have hInvGe1 : (1 : ℝ) ≤ 1 / gamma ^ 2 := (one_le_div hGamSqPos).mpr hGamSq
  have hLoV : (3 / 4 : ℝ) * ‖v‖ ^ 2 ≤ (3 / gamma ^ 2) * ‖v‖ ^ 2 := by
    have hCoeff : (3 / 4 : ℝ) ≤ 3 / gamma ^ 2 := by
      rw [le_div_iff₀ hGamSqPos]
      nlinarith
    exact mul_le_mul_of_nonneg_right hCoeff (sq_nonneg _)
  have hHiE : (5 / 4 : ℝ) * ‖e‖ ^ 2 ≤ (5 / gamma ^ 2) * ‖e‖ ^ 2 := by
    have hCoeff : (5 / 4 : ℝ) ≤ 5 / gamma ^ 2 := by
      rw [le_div_iff₀ hGamSqPos]
      nlinarith
    exact mul_le_mul_of_nonneg_right hCoeff (sq_nonneg _)
  refine ⟨?_, ?_⟩
  · rw [hLo]
    nlinarith [sq_nonneg ‖(1 / 2 : ℝ) • e - (1 / gamma) • v‖]
  · rw [hHi]
    nlinarith [sq_nonneg ‖(1 / 2 : ℝ) • e + (1 / gamma) • v‖]

private lemma lyap_nonneg {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam0 : 0 < gamma) (e v : E) : 0 ≤ lyapQ gamma e v := by
  rw [(lyap_sos hGam0 e v).1]
  positivity

private lemma lyap_sum {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1) (e v : E) :
    ‖e + v‖ ≤ 2 * lyapPhi gamma e v ∧ ‖e‖ ≤ 2 * lyapPhi gamma e v := by
  have ⟨_, hLo, _⟩ := lyap_sos hGam0 e v
  have hGamSq : gamma ^ 2 ≤ 1 := by nlinarith
  have hGamSqPos : 0 < gamma ^ 2 := by positivity
  have hInvGe1 : (1 : ℝ) ≤ 1 / gamma ^ 2 := (one_le_div hGamSqPos).mpr hGamSq
  have hSumSq : ‖e + v‖ ^ 2 ≤ 2 * ‖e‖ ^ 2 + 2 * ‖v‖ ^ 2 := by
    have h1 := norm_add_sq_real e v
    have h2 := norm_sub_sq_real e v
    nlinarith [sq_nonneg ‖e - v‖]
  have hFourQ : 3 * ‖e‖ ^ 2 + (12 / gamma ^ 2) * ‖v‖ ^ 2 ≤ 4 * lyapQ gamma e v := by
    rw [hLo]
    have h43 : 4 * (3 / gamma ^ 2 * ‖v‖ ^ 2) = 12 / gamma ^ 2 * ‖v‖ ^ 2 := by ring
    nlinarith [sq_nonneg ‖(1 / 2 : ℝ) • e - (1 / gamma) • v‖]
  have hV : (2 : ℝ) * ‖v‖ ^ 2 ≤ (12 / gamma ^ 2) * ‖v‖ ^ 2 := by
    have hC : (2 : ℝ) ≤ 12 / gamma ^ 2 := by
      rw [le_div_iff₀ hGamSqPos]
      nlinarith
    exact mul_le_mul_of_nonneg_right hC (sq_nonneg _)
  have hQnonneg : 0 ≤ lyapQ gamma e v := lyap_nonneg hGam0 e v
  have hSqSum : ‖e + v‖ ^ 2 ≤ (2 * lyapPhi gamma e v) ^ 2 := by
    unfold lyapPhi
    rw [mul_pow, Real.sq_sqrt hQnonneg]
    nlinarith [sq_nonneg ‖e‖]
  have hSqE : ‖e‖ ^ 2 ≤ (2 * lyapPhi gamma e v) ^ 2 := by
    unfold lyapPhi
    rw [mul_pow, Real.sq_sqrt hQnonneg]
    nlinarith [sq_nonneg ‖e‖, sq_nonneg ‖v‖]
  refine ⟨?_, ?_⟩
  · calc
      ‖e + v‖ = Real.sqrt (‖e + v‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
      _ ≤ Real.sqrt ((2 * lyapPhi gamma e v) ^ 2) := Real.sqrt_le_sqrt hSqSum
      _ = 2 * lyapPhi gamma e v := Real.sqrt_sq (by unfold lyapPhi; positivity)
  · calc
      ‖e‖ = Real.sqrt (‖e‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
      _ ≤ Real.sqrt ((2 * lyapPhi gamma e v) ^ 2) := Real.sqrt_le_sqrt hSqE
      _ = 2 * lyapPhi gamma e v := Real.sqrt_sq (by unfold lyapPhi; positivity)

private lemma lyap_tri {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam0 : 0 < gamma) (e1 v1 e2 v2 : E) :
    lyapPhi gamma (e1 + e2) (v1 + v2) ≤ lyapPhi gamma e1 v1 + lyapPhi gamma e2 v2 := by
  set x1 : E := e1 - (1 / (2 * gamma)) • v1
  set x2 : E := e2 - (1 / (2 * gamma)) • v2
  set c : ℝ := Real.sqrt 15 / (2 * gamma)
  have hcNonneg : 0 ≤ c := by positivity
  have hcSq : c ^ 2 = 15 / (4 * gamma ^ 2) := by
    dsimp only [c]
    rw [div_pow, Real.sq_sqrt (by norm_num), mul_pow]
    ring
  have hQ1 : lyapQ gamma e1 v1 = ‖x1‖ ^ 2 + (c * ‖v1‖) ^ 2 := by
    rw [(lyap_sos hGam0 e1 v1).1, mul_pow, hcSq]
  have hQ2 : lyapQ gamma e2 v2 = ‖x2‖ ^ 2 + (c * ‖v2‖) ^ 2 := by
    rw [(lyap_sos hGam0 e2 v2).1, mul_pow, hcSq]
  have hQ12 : lyapQ gamma (e1 + e2) (v1 + v2) = ‖x1 + x2‖ ^ 2 + (c * ‖v1 + v2‖) ^ 2 := by
    rw [(lyap_sos hGam0 (e1 + e2) (v1 + v2)).1, mul_pow, hcSq]
    have hX : e1 + e2 - (1 / (2 * gamma)) • (v1 + v2) = x1 + x2 := by
      simp only [x1, x2, smul_add]
      abel
    rw [hX]
  have hXle : ‖x1 + x2‖ ≤ ‖x1‖ + ‖x2‖ := norm_add_le x1 x2
  have hVle : c * ‖v1 + v2‖ ≤ c * ‖v1‖ + c * ‖v2‖ := by
    have := mul_le_mul_of_nonneg_left (norm_add_le v1 v2) hcNonneg
    linarith
  have hCS :
      ‖x1‖ * ‖x2‖ + (c * ‖v1‖) * (c * ‖v2‖) ≤
        lyapPhi gamma e1 v1 * lyapPhi gamma e2 v2 := by
    unfold lyapPhi
    rw [hQ1, hQ2, ← Real.sqrt_mul (by positivity)]
    have hLag : (‖x1‖ * ‖x2‖ + (c * ‖v1‖) * (c * ‖v2‖)) ^ 2 ≤
        (‖x1‖ ^ 2 + (c * ‖v1‖) ^ 2) * (‖x2‖ ^ 2 + (c * ‖v2‖) ^ 2) := by
      nlinarith [sq_nonneg (‖x1‖ * (c * ‖v2‖) - (c * ‖v1‖) * ‖x2‖)]
    calc
      ‖x1‖ * ‖x2‖ + (c * ‖v1‖) * (c * ‖v2‖)
          = Real.sqrt ((‖x1‖ * ‖x2‖ + (c * ‖v1‖) * (c * ‖v2‖)) ^ 2) :=
              (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt ((‖x1‖ ^ 2 + (c * ‖v1‖) ^ 2) * (‖x2‖ ^ 2 + (c * ‖v2‖) ^ 2)) :=
            Real.sqrt_le_sqrt hLag
  have hSq : lyapQ gamma (e1 + e2) (v1 + v2) ≤ (lyapPhi gamma e1 v1 + lyapPhi gamma e2 v2) ^ 2 := by
    have hPhi1 : lyapPhi gamma e1 v1 ^ 2 = ‖x1‖ ^ 2 + (c * ‖v1‖) ^ 2 := by
      unfold lyapPhi
      rw [Real.sq_sqrt (lyap_nonneg hGam0 e1 v1), hQ1]
    have hPhi2 : lyapPhi gamma e2 v2 ^ 2 = ‖x2‖ ^ 2 + (c * ‖v2‖) ^ 2 := by
      unfold lyapPhi
      rw [Real.sq_sqrt (lyap_nonneg hGam0 e2 v2), hQ2]
    have hXsq : ‖x1 + x2‖ ^ 2 ≤ (‖x1‖ + ‖x2‖) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hXle 2
    have hVsq : (c * ‖v1 + v2‖) ^ 2 ≤ (c * ‖v1‖ + c * ‖v2‖) ^ 2 :=
      pow_le_pow_left₀ (by positivity) hVle 2
    rw [hQ12]
    nlinarith
  unfold lyapPhi
  calc
    Real.sqrt (lyapQ gamma (e1 + e2) (v1 + v2))
        ≤ Real.sqrt ((lyapPhi gamma e1 v1 + lyapPhi gamma e2 v2) ^ 2) := Real.sqrt_le_sqrt hSq
    _ = lyapPhi gamma e1 v1 + lyapPhi gamma e2 v2 :=
        Real.sqrt_sq (by unfold lyapPhi; positivity)

/-- Exact 1-step deterministic quadratic Lyapunov contraction for `KaczVel` at gain `κ = γ / 4`:
on any constant-velocity ramp (`a_t = 0`), `Q_γ(e', v') ≤ (1 - γ / 8) Q_γ(e, v)` (zero ramp lag). -/
theorem lyap_contract {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1) (e v : E) :
    lyapQ gamma ((1 - gamma) • (e + v)) (v - (gamma ^ 2 / 4) • (e + v)) ≤
      (1 - gamma / 8) * lyapQ gamma e v := by
  set u : E := (1 / gamma) • v
  have hvEq : v = gamma • u := by
    simp only [u, smul_smul, mul_one_div_cancel hGam0.ne', one_smul]
  have hQeq : lyapQ gamma e v = ‖e‖ ^ 2 - inner ℝ e u + 4 * ‖u‖ ^ 2 := by
    unfold lyapQ
    rw [hvEq, inner_smul_right, norm_smul, Real.norm_of_nonneg hGam0.le]
    field_simp [hGam0.ne']
  set e' : E := (1 - gamma) • (e + v)
  set v' : E := v - (gamma ^ 2 / 4) • (e + v)
  set u' : E := (1 / gamma) • v'
  have hE' : e' = (1 - gamma) • e + (gamma * (1 - gamma)) • u := by
    simp only [e', hvEq, smul_add, smul_smul, mul_comm]
  have hU' : u' = (-(gamma / 4)) • e + (1 - gamma ^ 2 / 4) • u := by
    simp only [u', v', hvEq, smul_sub, smul_add, smul_smul]
    have h1 : 1 / gamma * gamma = 1 := one_div_mul_cancel hGam0.ne'
    have h2 : 1 / gamma * (gamma ^ 2 / 4) = gamma / 4 := by field_simp [hGam0.ne']
    have h3 : 1 / gamma * (gamma ^ 2 / 4 * gamma) = gamma ^ 2 / 4 := by field_simp [hGam0.ne']
    rw [h1, h2, h3, one_smul, neg_smul, sub_smul, one_smul]
    abel
  have hQ'eq : lyapQ gamma e' v' = ‖e'‖ ^ 2 - inner ℝ e' u' + 4 * ‖u'‖ ^ 2 := by
    have hv'Eq : v' = gamma • u' := by
      simp only [u', smul_smul, mul_one_div_cancel hGam0.ne', one_smul]
    have hNu' : ‖gamma • u'‖ = gamma * ‖u'‖ := by
      rw [norm_smul, Real.norm_of_nonneg hGam0.le]
    unfold lyapQ
    rw [hv'Eq, inner_smul_right, hNu']
    field_simp [hGam0.ne']
  have hNormE' : ‖e'‖ ^ 2 =
      (1 - gamma) ^ 2 * ‖e‖ ^ 2 + 2 * (gamma * (1 - gamma) ^ 2) * inner ℝ e u +
        (gamma * (1 - gamma)) ^ 2 * ‖u‖ ^ 2 := by
    rw [hE', norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right,
      Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg (by nlinarith)]
    simp only [conj_trivial]
    ring
  have hNormU' : ‖u'‖ ^ 2 =
      (gamma / 4) ^ 2 * ‖e‖ ^ 2 - 2 * ((gamma / 4) * (1 - gamma ^ 2 / 4)) * inner ℝ e u +
        (1 - gamma ^ 2 / 4) ^ 2 * ‖u‖ ^ 2 := by
    rw [hU', norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right,
      Real.norm_eq_abs, abs_neg, abs_of_nonneg (by positivity),
      Real.norm_of_nonneg (by nlinarith)]
    simp only [conj_trivial]
    ring
  have hInn' : inner ℝ e' u' =
      -((1 - gamma) * (gamma / 4)) * ‖e‖ ^ 2 +
        ((1 - gamma) * (1 - gamma ^ 2 / 4) - gamma * (1 - gamma) * (gamma / 4)) * inner ℝ e u +
        (gamma * (1 - gamma) * (1 - gamma ^ 2 / 4)) * ‖u‖ ^ 2 := by
    rw [hE', hU']
    simp only [inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
      real_inner_self_eq_norm_sq, conj_trivial]
    rw [real_inner_comm u e]
    ring
  set m11 : ℝ := 13 / 8 - gamma
  set m12 : ℝ := -(7 / 16) + (7 / 4) * gamma - gamma ^ 2
  set m22 : ℝ := 1 / 2 + (7 / 4) * gamma ^ 2 - gamma ^ 3
  have hDiff :
      (1 - gamma / 8) * lyapQ gamma e v - lyapQ gamma e' v' =
        gamma * (m11 * ‖e‖ ^ 2 + 2 * m12 * inner ℝ e u + m22 * ‖u‖ ^ 2) := by
    rw [hQeq, hQ'eq, hNormE', hNormU', hInn']
    dsimp only [m11, m12, m22]
    ring
  have hm11 : (1 / 2 : ℝ) ≤ m11 := by dsimp only [m11]; linarith
  have hm22 : (1 / 2 : ℝ) ≤ m22 := by
    dsimp only [m22]
    have h3 : 0 ≤ gamma ^ 2 * (7 / 4 - gamma) := mul_nonneg (sq_nonneg gamma) (by linarith)
    nlinarith
  have hm12Hi : m12 ≤ 1 / 2 := by
    dsimp only [m12]
    nlinarith [sq_nonneg (gamma - 7 / 8)]
  have hm12Lo : -(1 / 2 : ℝ) ≤ m12 := by
    dsimp only [m12]
    nlinarith [mul_nonneg hGam0.le (show 0 ≤ 7 / 4 - gamma by linarith)]
  have hCS : |inner ℝ e u| ≤ ‖e‖ * ‖u‖ := abs_real_inner_le_norm e u
  have hCross : -(‖e‖ * ‖u‖) ≤ 2 * m12 * inner ℝ e u := by
    have hAbs : |m12| ≤ 1 / 2 := abs_le.mpr ⟨hm12Lo, hm12Hi⟩
    have hProd : |2 * m12 * inner ℝ e u| ≤ ‖e‖ * ‖u‖ := by
      calc
        |2 * m12 * inner ℝ e u| = 2 * |m12| * |inner ℝ e u| := by
          rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        _ ≤ 2 * (1 / 2) * (‖e‖ * ‖u‖) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hAbs (by norm_num)) hCS (abs_nonneg _) (by norm_num)
        _ = ‖e‖ * ‖u‖ := by ring
    exact (abs_le.mp hProd).1
  have hQuad : 0 ≤ m11 * ‖e‖ ^ 2 + 2 * m12 * inner ℝ e u + m22 * ‖u‖ ^ 2 := by
    have h1 : (1 / 2 : ℝ) * ‖e‖ ^ 2 ≤ m11 * ‖e‖ ^ 2 :=
      mul_le_mul_of_nonneg_right hm11 (sq_nonneg _)
    have h2 : (1 / 2 : ℝ) * ‖u‖ ^ 2 ≤ m22 * ‖u‖ ^ 2 :=
      mul_le_mul_of_nonneg_right hm22 (sq_nonneg _)
    nlinarith [sq_nonneg (‖e‖ - ‖u‖)]
  have hNonneg : 0 ≤ (1 - gamma / 8) * lyapQ gamma e v - lyapQ gamma e' v' := by
    rw [hDiff]
    exact mul_nonneg hGam0.le hQuad
  linarith

private lemma phi_step {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1) (e v a : E) :
    lyapPhi gamma ((1 - gamma) • (e + v)) (v - (gamma ^ 2 / 4) • (e + v) - a) ≤
      (1 - gamma / 16) * lyapPhi gamma e v + (2 / gamma) * ‖a‖ := by
  set e' : E := (1 - gamma) • (e + v)
  set v' : E := v - (gamma ^ 2 / 4) • (e + v)
  have hSplit : lyapPhi gamma e' (v' - a) ≤ lyapPhi gamma e' v' + lyapPhi gamma 0 (-a) := by
    simpa only [add_zero, sub_eq_add_neg] using lyap_tri hGam0 e' v' 0 (-a)
  have hPert : lyapPhi gamma 0 (-a) = (2 / gamma) * ‖a‖ := by
    unfold lyapPhi lyapQ
    simp only [norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, inner_zero_left,
      mul_zero, sub_self, zero_add, norm_neg]
    have hEq : (4 / gamma ^ 2) * ‖a‖ ^ 2 = ((2 / gamma) * ‖a‖) ^ 2 := by ring
    rw [hEq, Real.sqrt_sq (by positivity)]
  have hRateSq : 1 - gamma / 8 ≤ (1 - gamma / 16) ^ 2 := by nlinarith [sq_nonneg gamma]
  have hQnonneg : 0 ≤ lyapQ gamma e v := lyap_nonneg hGam0 e v
  have hContract : lyapPhi gamma e' v' ≤ (1 - gamma / 16) * lyapPhi gamma e v := by
    unfold lyapPhi
    have h1 := lyap_contract hGam0 hGam1 e v
    have h2 : (1 - gamma / 8) * lyapQ gamma e v ≤ (1 - gamma / 16) ^ 2 * lyapQ gamma e v :=
      mul_le_mul_of_nonneg_right hRateSq hQnonneg
    calc
      Real.sqrt (lyapQ gamma e' v')
          ≤ Real.sqrt ((1 - gamma / 16) ^ 2 * lyapQ gamma e v) := Real.sqrt_le_sqrt (h1.trans h2)
      _ = Real.sqrt ((1 - gamma / 16) ^ 2) * Real.sqrt (lyapQ gamma e v) :=
            Real.sqrt_mul (sq_nonneg _) _
      _ = (1 - gamma / 16) * Real.sqrt (lyapQ gamma e v) := by
            rw [Real.sqrt_sq (by linarith)]
  linarith

/-- Smooth-trajectory tracking bound for `KaczVel` under acceleration bound `‖a_t‖ ≤ A = H η²`:
exponentially contracts initial error at rate `(1 - γ / 16)^t` to steady-state floor `64 A / γ²`. -/
theorem smooth_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma A : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1) (hA : 0 ≤ A)
    (e v a : ℕ → E)
    (hE : ∀ t, e (t + 1) = (1 - gamma) • (e t + v t))
    (hV : ∀ t, v (t + 1) = v t - (gamma ^ 2 / 4) • (e t + v t) - a t)
    (hAcc : ∀ t, ‖a t‖ ≤ A) :
    ∀ t : ℕ,
      lyapPhi gamma (e t) (v t) ≤
          (1 - gamma / 16) ^ t * lyapPhi gamma (e 0) (v 0) + 32 * A / gamma ^ 2 ∧
        ‖e t‖ ≤ 2 * (1 - gamma / 16) ^ t * (‖e 0‖ + (2 / gamma) * ‖v 0‖) + 64 * A / gamma ^ 2 ∧
        ‖e t + v t‖ ≤
          2 * (1 - gamma / 16) ^ t * (‖e 0‖ + (2 / gamma) * ‖v 0‖) + 64 * A / gamma ^ 2 := by
  have hPhi0 : lyapPhi gamma (e 0) (v 0) ≤ ‖e 0‖ + (2 / gamma) * ‖v 0‖ := by
    have hTri : lyapPhi gamma (e 0 + 0) (0 + v 0) ≤
        lyapPhi gamma (e 0) 0 + lyapPhi gamma 0 (v 0) :=
      lyap_tri hGam0 (e 0) 0 0 (v 0)
    have hLeft : lyapPhi gamma (e 0) 0 = ‖e 0‖ := by
      unfold lyapPhi lyapQ
      simp [Real.sqrt_sq (norm_nonneg _)]
    have hRight : lyapPhi gamma 0 (v 0) = (2 / gamma) * ‖v 0‖ := by
      unfold lyapPhi lyapQ
      simp only [norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        inner_zero_left, mul_zero, sub_self, zero_add]
      have hEq : (4 / gamma ^ 2) * ‖v 0‖ ^ 2 = ((2 / gamma) * ‖v 0‖) ^ 2 := by ring
      rw [hEq, Real.sqrt_sq (by positivity)]
    simpa only [add_zero, zero_add, hLeft, hRight] using hTri
  have hInd : ∀ t : ℕ,
      lyapPhi gamma (e t) (v t) ≤
        (1 - gamma / 16) ^ t * lyapPhi gamma (e 0) (v 0) + 32 * A / gamma ^ 2 := by
    intro t
    induction t with
    | zero =>
        simp only [pow_zero, one_mul]
        have : 0 ≤ 32 * A / gamma ^ 2 := by positivity
        linarith
    | succ t ih =>
        rw [hE t, hV t]
        have hStep := phi_step hGam0 hGam1 (e t) (v t) (a t)
        have hAccLe : (2 / gamma) * ‖a t‖ ≤ (2 / gamma) * A :=
          mul_le_mul_of_nonneg_left (hAcc t) (by positivity)
        have hMul : (1 - gamma / 16) * lyapPhi gamma (e t) (v t) ≤
            (1 - gamma / 16) *
              ((1 - gamma / 16) ^ t * lyapPhi gamma (e 0) (v 0) + 32 * A / gamma ^ 2) :=
          mul_le_mul_of_nonneg_left ih (by linarith)
        have hCancel : (1 - gamma / 16) * (32 * A / gamma ^ 2) + (2 / gamma) * A =
            32 * A / gamma ^ 2 := by
          field_simp [hGam0.ne']
          ring
        have hPow : (1 - gamma / 16) * ((1 - gamma / 16) ^ t * lyapPhi gamma (e 0) (v 0)) =
            (1 - gamma / 16) ^ (t + 1) * lyapPhi gamma (e 0) (v 0) := by
          rw [pow_succ']
          ring
        linarith
  intro t
  have hP := hInd t
  have ⟨hSum, hErr⟩ := lyap_sum hGam0 hGam1 (e t) (v t)
  have hPowNonneg : 0 ≤ (1 - gamma / 16) ^ t := pow_nonneg (by linarith) t
  have hBnd : 2 * lyapPhi gamma (e t) (v t) ≤
      2 * (1 - gamma / 16) ^ t * (‖e 0‖ + (2 / gamma) * ‖v 0‖) + 64 * A / gamma ^ 2 := by
    have h1 : (1 - gamma / 16) ^ t * lyapPhi gamma (e 0) (v 0) ≤
        (1 - gamma / 16) ^ t * (‖e 0‖ + (2 / gamma) * ‖v 0‖) :=
      mul_le_mul_of_nonneg_left hPhi0 hPowNonneg
    have h64 : 2 * (32 * A / gamma ^ 2) = 64 * A / gamma ^ 2 := by ring
    linarith
  exact ⟨hP, hErr.trans hBnd, hSum.trans hBnd⟩

/-! ### 3. Random-Projector Stochastic Stability (`0 < κ < 2 γ / (2 - γ)`) -/

/-- Exact quadratic Lyapunov weight `α(γ, κ)` for random orthogonal projectors. -/
def randAlpha (gamma kappa : ℝ) : ℝ :=
  kappa * (2 * gamma + (2 - gamma) * kappa) / (2 * (2 - gamma))

/-- Exact quadratic Lyapunov cross-weight `β(γ, κ)` for random orthogonal projectors. -/
def randBeta (gamma kappa : ℝ) : ℝ :=
  kappa * ((2 - gamma) * (1 + gamma) * kappa - 2 * gamma) / (2 * gamma * (2 - gamma))

/-- Exact expected error dissipation weight `w_e(γ, κ)` for random orthogonal projectors. -/
def errDrop (gamma kappa : ℝ) : ℝ :=
  gamma * kappa * (2 * gamma - (2 - gamma) * kappa) / (2 * (2 - gamma))

/-- Exact expected velocity dissipation weight `w_v(γ, κ)` for random orthogonal projectors. -/
def velDrop (gamma kappa : ℝ) : ℝ :=
  kappa * (1 + gamma) * (2 * gamma - (2 - gamma) * kappa) / (2 * gamma)

/-- Exact quadratic Lyapunov functional `Q(e, v) = α ‖e‖² + 2 β ⟨e, v⟩ + ‖v‖²` certifying
stochastic stability for ALL `0 < κ < 2 γ / (2 - γ)`. -/
def randQ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (gamma kappa : ℝ) (e v : E) : ℝ :=
  randAlpha gamma kappa * ‖e‖ ^ 2 + 2 * randBeta gamma kappa * inner ℝ e v + ‖v‖ ^ 2

/-- Explicit strict contraction factor `ρ_rand(γ, κ) < 1` for random orthogonal projectors. -/
def randRho (gamma kappa : ℝ) : ℝ :=
  1 - min (errDrop gamma kappa) (velDrop gamma kappa) /
    (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2)

private lemma rand_det {gamma kappa : ℝ}
    (hGam0 : 0 < gamma) (hGam1 : gamma < 1)
    (hKap0 : 0 < kappa) (hKapMax : kappa < 2 * gamma / (2 - gamma)) :
    0 < randAlpha gamma kappa - randBeta gamma kappa ^ 2 := by
  have h2mg : 0 < 2 - gamma := by linarith
  set u : ℝ := (2 - gamma) * kappa / (2 * gamma)
  have hu0 : 0 < u := by positivity
  have hu1 : u < 1 := by
    dsimp only [u]
    rw [div_lt_one (by positivity)]
    have h1 := (lt_div_iff₀ h2mg).mp hKapMax
    linarith
  have hKapEq : kappa = 2 * gamma * u / (2 - gamma) := by
    dsimp only [u]
    field_simp [hGam0.ne', h2mg.ne']
  set s : ℝ := 1 - gamma
  set t : ℝ := 1 - u
  have hs0 : 0 < s := by linarith
  have ht0 : 0 < t := by linarith
  have hPoly :
      (2 - gamma) ^ 2 * (1 + u) - 2 * u * ((1 + gamma) * u - 1) ^ 2 =
        t * (8 * (1 - t) ^ 2 + 1) +
        s * (8 * (1 - t) ^ 3 + 6 * t * (1 - t) + 2 * t ^ 2) +
        s ^ 2 * t * (2 * (1 - t) ^ 2 + 2 * (1 - t) + 1) := by
    have hgEq : gamma = 1 - s := by dsimp only [s]; ring
    have huEq : u = 1 - t := by dsimp only [t]; ring
    rw [hgEq, huEq]
    ring
  have hPolyPos : 0 < (2 - gamma) ^ 2 * (1 + u) - 2 * u * ((1 + gamma) * u - 1) ^ 2 := by
    rw [hPoly]
    have h1mt : 0 < 1 - t := by dsimp only [t]; linarith
    positivity
  have hDetEq :
      randAlpha gamma kappa - randBeta gamma kappa ^ 2 =
        2 * gamma ^ 2 * u / (2 - gamma) ^ 4 *
          ((2 - gamma) ^ 2 * (1 + u) - 2 * u * ((1 + gamma) * u - 1) ^ 2) := by
    unfold randAlpha randBeta
    rw [hKapEq]
    field_simp [hGam0.ne', h2mg.ne']
  rw [hDetEq]
  positivity

/-- Explicit positive-definiteness equivalence for `randQ` on the entire open stability region
`0 < κ < 2 γ / (2 - γ)`. -/
theorem rand_equiv {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {gamma kappa : ℝ} (hGam0 : 0 < gamma) (hGam1 : gamma < 1)
    (hKap0 : 0 < kappa) (hKapMax : kappa < 2 * gamma / (2 - gamma)) (e v : E) :
    ((randAlpha gamma kappa - randBeta gamma kappa ^ 2) /
        (2 * (randAlpha gamma kappa + 1))) * (‖e‖ ^ 2 + ‖v‖ ^ 2) ≤ randQ gamma kappa e v ∧
      randQ gamma kappa e v ≤
        (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2) * (‖e‖ ^ 2 + ‖v‖ ^ 2) := by
  set a : ℝ := randAlpha gamma kappa
  set b : ℝ := randBeta gamma kappa
  have h2mg : 0 < 2 - gamma := by linarith
  have haPos : 0 < a := by unfold a randAlpha; positivity
  have hDetPos : 0 < a - b ^ 2 := rand_det hGam0 hGam1 hKap0 hKapMax
  have hQ1 : randQ gamma kappa e v = (a - b ^ 2) * ‖e‖ ^ 2 + ‖b • e + v‖ ^ 2 := by
    unfold randQ
    rw [norm_add_sq_real, norm_smul, inner_smul_left, Real.norm_eq_abs, mul_pow, sq_abs]
    simp only [conj_trivial]
    dsimp only [a, b]
    ring
  have hQ2 : a * randQ gamma kappa e v = ‖a • e + b • v‖ ^ 2 + (a - b ^ 2) * ‖v‖ ^ 2 := by
    unfold randQ
    rw [norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right,
      Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
    simp only [conj_trivial]
    dsimp only [a, b]
    ring
  have hGeE : (a - b ^ 2) * ‖e‖ ^ 2 ≤ randQ gamma kappa e v := by
    rw [hQ1]
    nlinarith [sq_nonneg ‖b • e + v‖]
  have hGeV : ((a - b ^ 2) / a) * ‖v‖ ^ 2 ≤ randQ gamma kappa e v := by
    have hMul : (a - b ^ 2) * ‖v‖ ^ 2 ≤ a * randQ gamma kappa e v := by
      rw [hQ2]
      nlinarith [sq_nonneg ‖a • e + b • v‖]
    have hDiv := (div_le_iff₀ haPos).mpr
      (by linarith : (a - b ^ 2) * ‖v‖ ^ 2 ≤ randQ gamma kappa e v * a)
    simpa [div_mul_eq_mul_div] using hDiv
  have hC1 : (a - b ^ 2) / (a + 1) ≤ a - b ^ 2 := by
    rw [div_le_iff₀ (by linarith)]
    nlinarith
  have hC2 : (a - b ^ 2) / (a + 1) ≤ (a - b ^ 2) / a :=
    div_le_div_of_nonneg_left hDetPos.le haPos (by linarith)
  have hLo : ((a - b ^ 2) / (2 * (a + 1))) * (‖e‖ ^ 2 + ‖v‖ ^ 2) ≤ randQ gamma kappa e v := by
    have hE' : ((a - b ^ 2) / (a + 1)) * ‖e‖ ^ 2 ≤ (a - b ^ 2) * ‖e‖ ^ 2 :=
      mul_le_mul_of_nonneg_right hC1 (sq_nonneg _)
    have hV' : ((a - b ^ 2) / (a + 1)) * ‖v‖ ^ 2 ≤ ((a - b ^ 2) / a) * ‖v‖ ^ 2 :=
      mul_le_mul_of_nonneg_right hC2 (sq_nonneg _)
    have hHalf : ((a - b ^ 2) / (2 * (a + 1))) * (‖e‖ ^ 2 + ‖v‖ ^ 2) =
        (1 / 2) * (((a - b ^ 2) / (a + 1)) * ‖e‖ ^ 2) +
          (1 / 2) * (((a - b ^ 2) / (a + 1)) * ‖v‖ ^ 2) := by
      have ha1 : a + 1 ≠ 0 := by linarith
      field_simp [ha1]
    linarith
  have hHi : randQ gamma kappa e v ≤ (a + b ^ 2 + 2) * (‖e‖ ^ 2 + ‖v‖ ^ 2) := by
    have hSub : 0 ≤ ‖b • e - v‖ ^ 2 := sq_nonneg _
    rw [norm_sub_sq_real, norm_smul, inner_smul_left, Real.norm_eq_abs, mul_pow, sq_abs] at hSub
    simp only [conj_trivial] at hSub
    unfold randQ
    dsimp only [a, b]
    nlinarith [sq_nonneg ‖e‖, sq_nonneg ‖v‖]
  exact ⟨hLo, hHi⟩

private lemma proj_moments {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {Ω : Type*} [Fintype Ω] {gamma kappa : ℝ}
    (p : Ω → ℝ) (hSum : ∑ ω, p ω = 1)
    (P : Ω → (E →L[ℝ] E))
    (hIdem : ∀ ω x, P ω (P ω x) = P ω x)
    (hSym : ∀ ω x y, inner ℝ (P ω x) y = inner ℝ x (P ω y))
    (hMean : ∀ x, ∑ ω, p ω • P ω x = gamma • x)
    (e v : E) :
    let s : E := e + v
    (∑ ω, p ω * ‖s - P ω s‖ ^ 2 = (1 - gamma) * ‖s‖ ^ 2) ∧
    (∑ ω, p ω * inner ℝ (s - P ω s) (v - kappa • P ω s) = (1 - gamma) * inner ℝ s v) ∧
    (∑ ω, p ω * ‖v - kappa • P ω s‖ ^ 2 =
      ‖v‖ ^ 2 - 2 * kappa * gamma * inner ℝ s v + kappa ^ 2 * gamma * ‖s‖ ^ 2) := by
  intro s
  have hNormP : ∀ ω, ‖P ω s‖ ^ 2 = inner ℝ s (P ω s) := by
    intro ω
    rw [← real_inner_self_eq_norm_sq, hSym ω s (P ω s), hIdem ω s]
  have hMeanS : ∑ ω, p ω * inner ℝ s (P ω s) = gamma * ‖s‖ ^ 2 := by
    have h1 : ∑ ω, p ω * inner ℝ s (P ω s) = inner ℝ s (∑ ω, p ω • P ω s) := by
      rw [inner_sum]
      refine Finset.sum_congr rfl fun ω _ ↦ ?_
      rw [inner_smul_right]
    rw [h1, hMean s, inner_smul_right, real_inner_self_eq_norm_sq]
  have hMeanSV : ∑ ω, p ω * inner ℝ (P ω s) v = gamma * inner ℝ s v := by
    have h1 : ∑ ω, p ω * inner ℝ (P ω s) v = inner ℝ (∑ ω, p ω • P ω s) v := by
      rw [sum_inner]
      refine Finset.sum_congr rfl fun ω _ ↦ ?_
      rw [inner_smul_left]
      simp only [conj_trivial]
    rw [h1, hMean s, inner_smul_left]
    simp only [conj_trivial]
  refine ⟨?_, ?_, ?_⟩
  · have hPt : ∀ ω, ‖s - P ω s‖ ^ 2 = ‖s‖ ^ 2 - inner ℝ s (P ω s) := by
      intro ω
      rw [norm_sub_sq_real, hNormP ω]
      ring
    simp_rw [hPt, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hSum, one_mul, hMeanS]
    ring
  · have hPt : ∀ ω, inner ℝ (s - P ω s) (v - kappa • P ω s) = inner ℝ s v - inner ℝ (P ω s) v := by
      intro ω
      rw [inner_sub_left, inner_sub_right, inner_sub_right, inner_smul_right, inner_smul_right,
        real_inner_self_eq_norm_sq, hNormP ω]
      ring
    simp_rw [hPt, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hSum, one_mul, hMeanSV]
    ring
  · have hPt : ∀ ω, ‖v - kappa • P ω s‖ ^ 2 =
        ‖v‖ ^ 2 - 2 * kappa * inner ℝ (P ω s) v + kappa ^ 2 * inner ℝ s (P ω s) := by
      intro ω
      rw [norm_sub_sq_real, inner_smul_right, real_inner_comm v (P ω s), norm_smul,
        Real.norm_eq_abs, mul_pow, sq_abs, hNormP ω]
      ring
    simp_rw [hPt, mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.sum_mul, hSum, one_mul]
    have hT1 : ∑ ω, p ω * (2 * kappa * inner ℝ (P ω s) v) =
        2 * kappa * (∑ ω, p ω * inner ℝ (P ω s) v) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ω _ ↦ by ring
    have hT2 : ∑ ω, p ω * (kappa ^ 2 * inner ℝ s (P ω s)) =
        kappa ^ 2 * (∑ ω, p ω * inner ℝ s (P ω s)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ω _ ↦ by ring
    rw [hT1, hT2, hMeanSV, hMeanS]
    ring

/-- Random-projector stochastic stability theorem: for any finite probability space of orthogonal
projectors `P_ω` (`P_ω² = P_ω`, `P_ω* = P_ω`, `𝔼[P_ω] = γ I`) and ANY gain in the exact open
interval `0 < κ < 2 γ / (2 - γ)`, `randQ` strictly contracts in expectation with explicit factor
`randRho γ κ < 1`. -/
theorem rand_stable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {Ω : Type*} [Fintype Ω] {gamma kappa : ℝ}
    (p : Ω → ℝ) (hSum : ∑ ω, p ω = 1)
    (P : Ω → (E →L[ℝ] E))
    (hIdem : ∀ ω x, P ω (P ω x) = P ω x)
    (hSym : ∀ ω x y, inner ℝ (P ω x) y = inner ℝ x (P ω y))
    (hMean : ∀ x, ∑ ω, p ω • P ω x = gamma • x)
    (hGam0 : 0 < gamma) (hGam1 : gamma < 1)
    (hKap0 : 0 < kappa) (hKapMax : kappa < 2 * gamma / (2 - gamma)) :
    randRho gamma kappa < 1 ∧
      ∀ e v : E,
        ∑ ω, p ω * randQ gamma kappa ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v)) ≤
          randRho gamma kappa * randQ gamma kappa e v := by
  have h2mg : 0 < 2 - gamma := by linarith
  have hGap : 0 < 2 * gamma - (2 - gamma) * kappa := by
    have h1 := (lt_div_iff₀ h2mg).mp hKapMax
    linarith
  have hw1Pos : 0 < errDrop gamma kappa := by unfold errDrop; positivity
  have hw3Pos : 0 < velDrop gamma kappa := by unfold velDrop; positivity
  have haPos : 0 < randAlpha gamma kappa := by unfold randAlpha; positivity
  have hDenPos : 0 < randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2 := by positivity
  have hMinPos : 0 < min (errDrop gamma kappa) (velDrop gamma kappa) := lt_min hw1Pos hw3Pos
  have hRhoLt : randRho gamma kappa < 1 := by
    unfold randRho
    have : 0 < min (errDrop gamma kappa) (velDrop gamma kappa) /
        (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2) := div_pos hMinPos hDenPos
    linarith
  refine ⟨hRhoLt, fun e v ↦ ?_⟩
  have ⟨hM1, hM2, hM3⟩ := proj_moments (kappa := kappa) p hSum P hIdem hSym hMean e v
  have hExpQ :
      ∑ ω, p ω * randQ gamma kappa ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v)) =
        randQ gamma kappa e v - errDrop gamma kappa * ‖e‖ ^ 2 -
          velDrop gamma kappa * ‖v‖ ^ 2 := by
    have hSplit :
        ∑ ω, p ω * randQ gamma kappa ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v)) =
          randAlpha gamma kappa * (∑ ω, p ω * ‖(e + v) - P ω (e + v)‖ ^ 2) +
          2 * randBeta gamma kappa *
            (∑ ω, p ω * inner ℝ ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v))) +
          (∑ ω, p ω * ‖v - kappa • P ω (e + v)‖ ^ 2) := by
      simp only [randQ, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun ω _ ↦ by ring
    rw [hSplit, hM1, hM2, hM3, norm_add_sq_real, inner_add_left, real_inner_self_eq_norm_sq]
    unfold randQ randAlpha randBeta errDrop velDrop
    field_simp [hGam0.ne', h2mg.ne']
    ring
  have hDrop :
      min (errDrop gamma kappa) (velDrop gamma kappa) * (‖e‖ ^ 2 + ‖v‖ ^ 2) ≤
        errDrop gamma kappa * ‖e‖ ^ 2 + velDrop gamma kappa * ‖v‖ ^ 2 := by
    have h1 := mul_le_mul_of_nonneg_right
      (min_le_left (errDrop gamma kappa) (velDrop gamma kappa)) (sq_nonneg ‖e‖)
    have h2 := mul_le_mul_of_nonneg_right
      (min_le_right (errDrop gamma kappa) (velDrop gamma kappa)) (sq_nonneg ‖v‖)
    linarith
  have hQhi := (rand_equiv hGam0 hGam1 hKap0 hKapMax e v).2
  have hNormGe :
      randQ gamma kappa e v / (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2) ≤
        ‖e‖ ^ 2 + ‖v‖ ^ 2 :=
    (div_le_iff₀ hDenPos).mpr (by linarith)
  have hDropQ :
      (min (errDrop gamma kappa) (velDrop gamma kappa) /
          (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2)) * randQ gamma kappa e v ≤
        errDrop gamma kappa * ‖e‖ ^ 2 + velDrop gamma kappa * ‖v‖ ^ 2 := by
    have h1 := mul_le_mul_of_nonneg_left hNormGe hMinPos.le
    have hEq :
        min (errDrop gamma kappa) (velDrop gamma kappa) *
            (randQ gamma kappa e v / (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2)) =
          (min (errDrop gamma kappa) (velDrop gamma kappa) /
              (randAlpha gamma kappa + randBeta gamma kappa ^ 2 + 2)) * randQ gamma kappa e v := by
      ring
    linarith
  rw [hExpQ]
  unfold randRho
  linarith

/-- Positive-definite test functional at and above the critical threshold `κ ≥ 2 γ / (2 - γ)`. -/
def sharpQ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (gamma kappa : ℝ) (e v : E) : ℝ :=
  kappa ^ 2 * ‖e‖ ^ 2 + 2 * (kappa * (kappa - gamma) / gamma) * inner ℝ e v + ‖v‖ ^ 2

/-- Sharpness of the random-projector stability boundary `κ* = 2 γ / (2 - γ)`:
for any `2 γ / (2 - γ) ≤ κ < 2 γ`, `sharpQ` is strictly positive definite yet NEVER contracts in
expectation (`𝔼[sharpQ(e', v')] ≥ sharpQ(e, v)` for all `(e, v)`). -/
theorem rand_sharp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {Ω : Type*} [Fintype Ω] {gamma kappa : ℝ}
    (p : Ω → ℝ) (hSum : ∑ ω, p ω = 1)
    (P : Ω → (E →L[ℝ] E))
    (hIdem : ∀ ω x, P ω (P ω x) = P ω x)
    (hSym : ∀ ω x y, inner ℝ (P ω x) y = inner ℝ x (P ω y))
    (hMean : ∀ x, ∑ ω, p ω • P ω x = gamma • x)
    (hGam0 : 0 < gamma) (hGam1 : gamma < 1)
    (hKapGe : 2 * gamma / (2 - gamma) ≤ kappa) (hKapLt : kappa < 2 * gamma) :
    (∀ e v : E, 0 ≤ sharpQ gamma kappa e v ∧ (e ≠ 0 → 0 < sharpQ gamma kappa e v)) ∧
      ∀ e v : E,
        sharpQ gamma kappa e v ≤
          ∑ ω, p ω * sharpQ gamma kappa ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v)) := by
  have h2mg : 0 < 2 - gamma := by linarith
  have hKap0 : 0 < kappa := lt_of_lt_of_le (by positivity) hKapGe
  have hDetPos : 0 < kappa ^ 2 - (kappa * (kappa - gamma) / gamma) ^ 2 := by
    have hEq :
        kappa ^ 2 - (kappa * (kappa - gamma) / gamma) ^ 2 =
          kappa ^ 3 * (2 * gamma - kappa) / gamma ^ 2 := by
      field_simp [hGam0.ne']
      ring
    rw [hEq]
    have h2gk : 0 < 2 * gamma - kappa := by linarith
    positivity
  refine ⟨fun e v ↦ ?_, fun e v ↦ ?_⟩
  · set b : ℝ := kappa * (kappa - gamma) / gamma
    have hForm : sharpQ gamma kappa e v = (kappa ^ 2 - b ^ 2) * ‖e‖ ^ 2 + ‖b • e + v‖ ^ 2 := by
      unfold sharpQ
      rw [norm_add_sq_real, norm_smul, inner_smul_left, Real.norm_eq_abs, mul_pow, sq_abs]
      simp only [conj_trivial]
      dsimp only [b]
      ring
    rw [hForm]
    refine ⟨by positivity, fun he ↦ ?_⟩
    have hEpos : 0 < ‖e‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr he)
    nlinarith [sq_nonneg ‖b • e + v‖]
  · have ⟨hM1, hM2, hM3⟩ := proj_moments (kappa := kappa) p hSum P hIdem hSym hMean e v
    have hSplit :
        ∑ ω, p ω * sharpQ gamma kappa ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v)) =
          kappa ^ 2 * (∑ ω, p ω * ‖(e + v) - P ω (e + v)‖ ^ 2) +
          2 * (kappa * (kappa - gamma) / gamma) *
            (∑ ω, p ω * inner ℝ ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v))) +
          (∑ ω, p ω * ‖v - kappa • P ω (e + v)‖ ^ 2) := by
      simp only [sharpQ, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun ω _ ↦ by ring
    have hId :
        ∑ ω, p ω * sharpQ gamma kappa ((e + v) - P ω (e + v)) (v - kappa • P ω (e + v)) =
          sharpQ gamma kappa e v +
            (kappa * ((2 - gamma) * kappa - 2 * gamma) / gamma) * ‖v‖ ^ 2 := by
      rw [hSplit, hM1, hM2, hM3, norm_add_sq_real, inner_add_left, real_inner_self_eq_norm_sq]
      unfold sharpQ
      field_simp [hGam0.ne']
      ring
    rw [hId]
    have hExcess : 0 ≤ (2 - gamma) * kappa - 2 * gamma := by
      have h1 := (div_le_iff₀ h2mg).mp hKapGe
      linarith
    have hTerm : 0 ≤ (kappa * ((2 - gamma) * kappa - 2 * gamma) / gamma) * ‖v‖ ^ 2 := by
      positivity
    linarith

/-! ### 4. Sealed Benchmark Bounds (`velUpper` and `velLower` on `velSpec`) -/

/-- Causal `(B_t, V_t)` state reconstructed strictly from the `0-W^T` innovation trace `hist`
using only `VelPub`. -/
def velState (u : VelPub) : (t : ℕ) → (Fin t → EuclideanSpace ℝ (Fin u.dim)) →
    EuclideanSpace ℝ (Fin u.dim) × EuclideanSpace ℝ (Fin u.dim)
  | 0, _ => (0, 0)
  | t + 1, hist =>
      let st := velState u t (fun i ↦ hist i.castSucc)
      let delta := hist (Fin.last t)
      (st.1 + st.2 + delta, st.2 + (u.gamma / 4) • delta)

/-- Causal strictly `0-W^T` velocity-extrapolated Kaczmarz algorithm using only `VelPub`. -/
def velAlg (u : VelPub) :
    Algorithm (EuclideanSpace ℝ (Fin u.dim)) (EuclideanSpace ℝ (Fin u.dim))
      (EuclideanSpace ℝ (Fin u.dim)) where
  query := fun t hist ↦
    let st := velState u t hist
    st.1 + st.2
  output := fun T hist ↦
    let st := velState u T hist
    st.1 + st.2

private lemma vel_trace (u : VelPub) (inst : VelInst u)
    (o : Oracle Unit (EuclideanSpace ℝ (Fin u.dim)) (EuclideanSpace ℝ (Fin u.dim)))
    (hAns : ∀ t s q, o.answer t s q = u.gamma • (inst.traj t - q)) :
    ∀ t : ℕ,
      let st := velState u t (trace o () (velAlg u) t)
      let st' := velState u (t + 1) (trace o () (velAlg u) (t + 1))
      st' = (st.1 + st.2 + u.gamma • (inst.traj t - (st.1 + st.2)),
        st.2 + (u.gamma / 4) • (u.gamma • (inst.traj t - (st.1 + st.2)))) := by
  intro t
  have hPref : (fun i : Fin t ↦ trace o () (velAlg u) (t + 1) i.castSucc) =
      trace o () (velAlg u) t := by
    funext i
    exact trace_prefix o () (velAlg u) t i
  have hLast : trace o () (velAlg u) (t + 1) (Fin.last t) =
      u.gamma • (inst.traj t -
        ((velState u t (trace o () (velAlg u) t)).1 +
          (velState u t (trace o () (velAlg u) t)).2)) := by
    have hL := trace_last o () (velAlg u) t
    simpa only [Fin.last, queryAt, velAlg, hAns] using hL
  simp only [velState, hPref, hLast]

/-- Certified `0-W^T` velocity-extrapolated Kaczmarz upper bound against `velSpec`:
achieves `‖B_T^pred - W_T‖ ≤ tol` within `velBudget p` strictly `0-W^T` oracle queries. -/
theorem velUpper : UpperBound velSpec velBudget := by
  refine ⟨velAlg, fun p hVal inst o hAdm ↦ ?_⟩
  dsimp only [velSpec, velBudget] at p hVal inst o hAdm ⊢
  rcases hVal with ⟨_, hGam0, hGam1, hDrift0, hAcc0, hInit0, _, hFloorLt⟩
  set K : ℕ := Nat.ceil ((16 / p.gamma) *
    Real.log (4 * (p.initErr + p.driftCap / p.gamma) /
      (p.tol - 64 * p.accelCap / p.gamma ^ 2)))
  set st : ℕ → EuclideanSpace ℝ (Fin p.dim) × EuclideanSpace ℝ (Fin p.dim) :=
    fun t ↦ velState p t (trace o () (velAlg p) t)
  set e : ℕ → EuclideanSpace ℝ (Fin p.dim) := fun k ↦ (st (k + 1)).1 - inst.traj k
  set v : ℕ → EuclideanSpace ℝ (Fin p.dim) :=
    fun k ↦ (st (k + 1)).2 - (inst.traj (k + 1) - inst.traj k)
  set a : ℕ → EuclideanSpace ℝ (Fin p.dim) :=
    fun k ↦ (inst.traj (k + 2) - inst.traj (k + 1)) - (inst.traj (k + 1) - inst.traj k)
  have hStep : ∀ t, st (t + 1) =
      ((st t).1 + (st t).2 + p.gamma • (inst.traj t - ((st t).1 + (st t).2)),
        (st t).2 + (p.gamma / 4) • (p.gamma • (inst.traj t - ((st t).1 + (st t).2)))) :=
    vel_trace p inst o hAdm
  have hErec : ∀ k, e (k + 1) = (1 - p.gamma) • (e k + v k) := by
    intro k
    have hS := hStep (k + 1)
    have hB : (st (k + 2)).1 =
        (st (k + 1)).1 + (st (k + 1)).2 +
          p.gamma • (inst.traj (k + 1) - ((st (k + 1)).1 + (st (k + 1)).2)) := by
      simpa using congrArg Prod.fst hS
    have hPred : (st (k + 1)).1 + (st (k + 1)).2 - inst.traj (k + 1) = e k + v k := by
      dsimp only [e, v]
      abel
    have hNeg : inst.traj (k + 1) - ((st (k + 1)).1 + (st (k + 1)).2) = -(e k + v k) := by
      rw [← neg_sub, hPred]
    dsimp only [e]
    rw [hB, hNeg, sub_smul, one_smul, smul_neg]
    calc
      (st (k + 1)).1 + (st (k + 1)).2 + -(p.gamma • (e k + v k)) - inst.traj (k + 1)
          = ((st (k + 1)).1 + (st (k + 1)).2 - inst.traj (k + 1)) - p.gamma • (e k + v k) := by
              abel
      _ = (e k + v k) - p.gamma • (e k + v k) := by rw [hPred]
  have hVrec : ∀ k, v (k + 1) = v k - (p.gamma ^ 2 / 4) • (e k + v k) - a k := by
    intro k
    have hS := hStep (k + 1)
    have hV : (st (k + 2)).2 =
        (st (k + 1)).2 + (p.gamma / 4) •
          (p.gamma • (inst.traj (k + 1) - ((st (k + 1)).1 + (st (k + 1)).2))) := by
      simpa using congrArg Prod.snd hS
    have hPred : (st (k + 1)).1 + (st (k + 1)).2 - inst.traj (k + 1) = e k + v k := by
      dsimp only [e, v]
      abel
    have hNeg : inst.traj (k + 1) - ((st (k + 1)).1 + (st (k + 1)).2) = -(e k + v k) := by
      rw [← neg_sub, hPred]
    have hCoeff : (p.gamma / 4) * p.gamma = p.gamma ^ 2 / 4 := by ring
    dsimp only [v, a]
    rw [hV, hNeg, smul_smul, hCoeff, smul_neg]
    abel
  have hSm := (smooth_bound hGam0 hGam1 hAcc0 e v a hErec hVrec inst.hAccel K).2.2
  have hSt0 : st 0 = (0, 0) := rfl
  have hSt1 : st 1 = (p.gamma • inst.traj 0, (p.gamma ^ 2 / 4) • inst.traj 0) := by
    have hS := hStep 0
    rw [hSt0] at hS
    simp only [add_zero, sub_zero, zero_add, smul_smul] at hS
    have hC : p.gamma / 4 * p.gamma = p.gamma ^ 2 / 4 := by ring
    simpa only [hC] using hS
  have hE0 : ‖e 0‖ ≤ (1 - p.gamma) * p.initErr := by
    have hEq : e 0 = -((1 - p.gamma) • inst.traj 0) := by
      dsimp only [e]
      rw [hSt1, sub_smul, one_smul]
      abel
    rw [hEq, norm_neg, norm_smul, Real.norm_of_nonneg (by linarith)]
    exact mul_le_mul_of_nonneg_left inst.hInit (by linarith)
  have hV0 : ‖v 0‖ ≤ (p.gamma ^ 2 / 4) * p.initErr + p.driftCap := by
    have hEq : v 0 = (p.gamma ^ 2 / 4) • inst.traj 0 - (inst.traj 1 - inst.traj 0) := by
      dsimp only [v]
      rw [hSt1]
    rw [hEq]
    have hTri := norm_sub_le ((p.gamma ^ 2 / 4) • inst.traj 0) (inst.traj 1 - inst.traj 0)
    rw [norm_smul, Real.norm_of_nonneg (by positivity)] at hTri
    have h1 := mul_le_mul_of_nonneg_left inst.hInit (by positivity : 0 ≤ p.gamma ^ 2 / 4)
    have h2 := inst.hDrift 0
    linarith
  have hInitComb : ‖e 0‖ + (2 / p.gamma) * ‖v 0‖ ≤ 2 * (p.initErr + p.driftCap / p.gamma) := by
    have h1 := mul_le_mul_of_nonneg_left hV0 (by positivity : 0 ≤ 2 / p.gamma)
    have h2 : (2 / p.gamma) * ((p.gamma ^ 2 / 4) * p.initErr + p.driftCap) =
        (p.gamma / 2) * p.initErr + 2 * (p.driftCap / p.gamma) := by
      field_simp [hGam0.ne']
      ring
    nlinarith
  have hOutEq : run o () (velAlg p) (1 + K) - inst.traj (1 + K) = e K + v K := by
    have hAdd : 1 + K = K + 1 := Nat.add_comm 1 K
    rw [hAdd]
    change (st (K + 1)).1 + (st (K + 1)).2 - inst.traj (K + 1) = e K + v K
    dsimp only [e, v]
    abel
  set rem : ℝ := p.tol - 64 * p.accelCap / p.gamma ^ 2
  have hRemPos : 0 < rem := sub_pos.mpr hFloorLt
  set num : ℝ := 4 * (p.initErr + p.driftCap / p.gamma)
  have hNumNonneg : 0 ≤ num := by positivity
  have hDecay : (1 - p.gamma / 16) ^ K * num ≤ rem := by
    by_cases hBig : rem < num
    · have hRatioGt : 1 < num / rem := (one_lt_div hRemPos).mpr hBig
      have hKge : (16 / p.gamma) * Real.log (num / rem) ≤ (K : ℝ) := Nat.le_ceil _
      have hLogLe : Real.log (num / rem) ≤ (p.gamma / 16) * (K : ℝ) := by
        have h1 := mul_le_mul_of_nonneg_left hKge (by positivity : 0 ≤ p.gamma / 16)
        have h2 : (p.gamma / 16) * ((16 / p.gamma) * Real.log (num / rem)) =
            Real.log (num / rem) := by
          field_simp [hGam0.ne']
        linarith
      have hExpGe : num / rem ≤ Real.exp ((p.gamma / 16) * (K : ℝ)) := by
        calc
          num / rem = Real.exp (Real.log (num / rem)) :=
            (Real.exp_log (div_pos (lt_trans hRemPos hBig) hRemPos)).symm
          _ ≤ Real.exp ((p.gamma / 16) * (K : ℝ)) := Real.exp_le_exp.mpr hLogLe
      have hPowExp : (1 - p.gamma / 16) ^ K ≤ Real.exp (-((p.gamma / 16) * (K : ℝ))) := by
        have hBase : 1 - p.gamma / 16 ≤ Real.exp (-(p.gamma / 16)) := by
          simpa [sub_eq_add_neg, add_comm] using Real.add_one_le_exp (-(p.gamma / 16))
        calc
          (1 - p.gamma / 16) ^ K
              ≤ (Real.exp (-(p.gamma / 16))) ^ K := pow_le_pow_left₀ (by linarith) hBase K
          _ = Real.exp ((K : ℝ) * (-(p.gamma / 16))) := (Real.exp_nat_mul _ K).symm
          _ = Real.exp (-((p.gamma / 16) * (K : ℝ))) := by ring_nf
      have hExpInv : Real.exp (-((p.gamma / 16) * (K : ℝ))) ≤ rem / num := by
        rw [Real.exp_neg]
        have h1 := inv_anti₀ (div_pos (lt_trans hRemPos hBig) hRemPos) hExpGe
        simpa [inv_div] using h1
      have hPowLe : (1 - p.gamma / 16) ^ K ≤ rem / num := hPowExp.trans hExpInv
      have hMul := mul_le_mul_of_nonneg_right hPowLe hNumNonneg
      have hCancel : rem / num * num = rem := div_mul_cancel₀ rem (lt_trans hRemPos hBig).ne'
      linarith
    · push Not at hBig
      have hPowLe1 : (1 - p.gamma / 16) ^ K ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
      have h1 := mul_le_mul_of_nonneg_right hPowLe1 hNumNonneg
      linarith
  rw [hOutEq]
  have hPowNonneg : 0 ≤ (1 - p.gamma / 16) ^ K := pow_nonneg (by linarith) K
  have hInitScale :
      2 * (1 - p.gamma / 16) ^ K * (‖e 0‖ + (2 / p.gamma) * ‖v 0‖) ≤
        (1 - p.gamma / 16) ^ K * num := by
    have h1 := mul_le_mul_of_nonneg_left hInitComb
      (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hPowNonneg)
    dsimp only [num]
    linarith
  dsimp only [rem] at hDecay
  linarith

private def rampInst (p : VelPub) (hDim : 0 < p.dim) (hDrift0 : 0 ≤ p.driftCap)
    (hAcc0 : 0 ≤ p.accelCap) (hInit0 : 0 ≤ p.initErr) (sign : ℝ) (hSign : |sign| = 1) :
    VelInst p where
  traj t := (sign * (t : ℝ) * p.driftCap) • EuclideanSpace.single ⟨0, hDim⟩ (1 : ℝ)
  hInit := by simpa using hInit0
  hDrift t := by
    set u : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hDim⟩ (1 : ℝ)
    have hu : ‖u‖ = 1 := by simp [u]
    have hDiff :
        (sign * ((t + 1 : ℕ) : ℝ) * p.driftCap) • u - (sign * (t : ℝ) * p.driftCap) • u =
          (sign * p.driftCap) • u := by
      rw [← sub_smul]
      congr 1
      push_cast
      ring
    rw [hDiff, norm_smul, Real.norm_eq_abs, abs_mul, hSign, abs_of_nonneg hDrift0, hu]
    simp
  hAccel t := by
    set u : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hDim⟩ (1 : ℝ)
    have hZ :
        ((sign * ((t + 2 : ℕ) : ℝ) * p.driftCap) • u -
            (sign * ((t + 1 : ℕ) : ℝ) * p.driftCap) • u) -
          ((sign * ((t + 1 : ℕ) : ℝ) * p.driftCap) • u -
            (sign * (t : ℝ) * p.driftCap) • u) = 0 := by
      rw [← sub_smul, ← sub_smul, ← sub_smul]
      have h0 :
          (sign * ((t + 2 : ℕ) : ℝ) * p.driftCap - sign * ((t + 1 : ℕ) : ℝ) * p.driftCap) -
            (sign * ((t + 1 : ℕ) : ℝ) * p.driftCap - sign * (t : ℝ) * p.driftCap) = 0 := by
        push_cast
        ring
      rw [h0, zero_smul]
    rw [hZ, norm_zero]
    exact hAcc0

private def constInst (p : VelPub) (hDim : 0 < p.dim) (hDrift0 : 0 ≤ p.driftCap)
    (hAcc0 : 0 ≤ p.accelCap) (hInit0 : 0 ≤ p.initErr) (sign : ℝ) (hSign : |sign| = 1) :
    VelInst p where
  traj _ := (sign * p.initErr) • EuclideanSpace.single ⟨0, hDim⟩ (1 : ℝ)
  hInit := by
    set u : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hDim⟩ (1 : ℝ)
    have hu : ‖u‖ = 1 := by simp [u]
    rw [norm_smul, Real.norm_eq_abs, abs_mul, hSign, abs_of_nonneg hInit0, hu]
    simp
  hDrift _ := by simpa using hDrift0
  hAccel _ := by simpa using hAcc0

/-- Information-theoretic query lower bound on `velSpec`:
any causal algorithm fails in `< 2` queries whenever `tol < driftCap` (indistinguishable ramps
agreeing at `W_0 = 0`) and fails in `0` queries whenever `tol < initErr`. -/
theorem velLower : LowerBound velSpec velFloor := by
  intro make p hVal T hT
  dsimp only [velSpec, velFloor] at make p hVal hT ⊢
  rcases hVal with ⟨hDim, hGam0, _, hDrift0, hAcc0, hInit0, _, _⟩
  set u : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hDim⟩ (1 : ℝ)
  have hu : ‖u‖ = 1 := by simp [u]
  by_cases hDrift : p.tol < p.driftCap
  · simp only [hDrift, ↓reduceIte] at hT
    let instP := rampInst p hDim hDrift0 hAcc0 hInit0 1 (by norm_num)
    let instN := rampInst p hDim hDrift0 hAcc0 hInit0 (-1) (by norm_num)
    let oP : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)) :=
      ⟨fun t _ q ↦ p.gamma • (instP.traj t - q)⟩
    let oN : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)) :=
      ⟨fun t _ q ↦ p.gamma • (instN.traj t - q)⟩
    have hSame : run oP () (make p) T = run oN () (make p) T := by
      refine run_congr oP oN () (make p) T fun t ht ↦ ?_
      have ht0 : t = 0 := by omega
      subst ht0
      simp [oP, oN, instP, instN, rampInst]
    set xOut := run oP () (make p) T
    have hHge1 : (1 : ℝ) ≤ (velBudget p : ℝ) := by
      have : 1 ≤ velBudget p := by unfold velBudget; omega
      exact_mod_cast this
    have hSep : 2 * p.driftCap ≤ ‖instP.traj (velBudget p) - instN.traj (velBudget p)‖ := by
      have hDiff : instP.traj (velBudget p) - instN.traj (velBudget p) =
          (2 * (velBudget p : ℝ) * p.driftCap) • u := by
        simp only [instP, instN, rampInst, u, ← sub_smul]
        congr 1
        ring
      rw [hDiff, norm_smul, Real.norm_of_nonneg (by positivity), hu, mul_one]
      nlinarith
    have hTri : ‖instP.traj (velBudget p) - instN.traj (velBudget p)‖ ≤
        ‖xOut - instP.traj (velBudget p)‖ + ‖xOut - instN.traj (velBudget p)‖ := by
      have hEq : instP.traj (velBudget p) - instN.traj (velBudget p) =
          (xOut - instN.traj (velBudget p)) - (xOut - instP.traj (velBudget p)) := by abel
      rw [hEq]
      have := norm_sub_le (xOut - instN.traj (velBudget p)) (xOut - instP.traj (velBudget p))
      linarith
    by_cases hP : p.tol < ‖xOut - instP.traj (velBudget p)‖
    · refine ⟨instP, oP, fun _ _ _ ↦ rfl, fun hOk ↦ ?_⟩
      linarith
    · refine ⟨instN, oN, fun _ _ _ ↦ rfl, fun hOk ↦ ?_⟩
      rw [← hSame] at hOk
      linarith
  · simp only [hDrift, ↓reduceIte] at hT
    have hInitLt : p.tol < p.initErr := by
      by_contra hGe
      simp [hGe] at hT
    have hT0 : T = 0 := by
      simp only [hInitLt, ↓reduceIte] at hT
      exact Nat.lt_one_iff.mp hT
    subst hT0
    let instP := constInst p hDim hDrift0 hAcc0 hInit0 1 (by norm_num)
    let instN := constInst p hDim hDrift0 hAcc0 hInit0 (-1) (by norm_num)
    let oP : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)) :=
      ⟨fun t _ q ↦ p.gamma • (instP.traj t - q)⟩
    let oN : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)) :=
      ⟨fun t _ q ↦ p.gamma • (instN.traj t - q)⟩
    have hSame : run oP () (make p) 0 = run oN () (make p) 0 :=
      run_congr oP oN () (make p) 0 fun t ht ↦ (Nat.not_lt_zero t ht).elim
    set xOut := run oP () (make p) 0
    have hSep : ‖instP.traj (velBudget p) - instN.traj (velBudget p)‖ = 2 * p.initErr := by
      have hDiff : instP.traj (velBudget p) - instN.traj (velBudget p) =
          (2 * p.initErr) • u := by
        simp only [instP, instN, constInst, u, ← sub_smul]
        congr 1
        ring
      rw [hDiff, norm_smul, Real.norm_of_nonneg (by positivity), hu, mul_one]
    have hTri : ‖instP.traj (velBudget p) - instN.traj (velBudget p)‖ ≤
        ‖xOut - instP.traj (velBudget p)‖ + ‖xOut - instN.traj (velBudget p)‖ := by
      have hEq : instP.traj (velBudget p) - instN.traj (velBudget p) =
          (xOut - instN.traj (velBudget p)) - (xOut - instP.traj (velBudget p)) := by abel
      rw [hEq]
      have := norm_sub_le (xOut - instN.traj (velBudget p)) (xOut - instP.traj (velBudget p))
      linarith
    by_cases hP : p.tol < ‖xOut - instP.traj (velBudget p)‖
    · refine ⟨instP, oP, fun _ _ _ ↦ rfl, fun hOk ↦ ?_⟩
      linarith
    · refine ⟨instN, oN, fun _ _ _ ↦ rfl, fun hOk ↦ ?_⟩
      rw [← hSame] at hOk
      linarith

end

end BauxResearch.Bench.Theorems.KaczVel
