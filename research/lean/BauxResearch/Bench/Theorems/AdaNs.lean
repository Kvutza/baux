module

public import BauxResearch.Bench.Setups.AdaNs
public import Mathlib.Analysis.Convex.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic

/-!
# Benchmark Theorems: Fitting-Free Adaptive Spectral Smoothing (`AdaNs`)

Certifies the adaptive hyperbolic-link GBPA theory grounded in Li & Tsuchiya (`arXiv:2608.26288`,
Aug 2026) on the sealed `adaSpec` benchmark. Scope note: `adaSpec`, `adaUpper`, `beat_polar`, and
`adaLower` formalize the **rank-1 Euclidean vector (`ℝ^d`) hyperbolic-link** adaptive-scale
biased-oracle online-learning theorem (while `var_nonpos` and `penalty_bound` provide abstract
rank-`r` singular-value lemmas; full `m × n` matrix finite Newton-Schulz and online-to-nonconvex
conversion remain outside this setup):

1. **Fitting-Free EMA Gradient-Norm Scale (`scale_pos`, `scale_cond`, `scale_dom`, `scale_bound`):**
   Proves positivity, the exact spectral scale condition `β C_t ≤ C_{t+1}`, unit-ball momentum
   dominance `‖M_t‖ ≤ C_t`, and uniform cap `C_t ≤ max c_0 G` for
   `C_{t+1} = β C_t + (1 - β) ‖obs_t‖` without pre-run knowledge of `G` and without collapsing
   under sign-alternating gradient cancellation.
2. **Exact Spectral Scale-Condition Variation Inequality (`var_scalar`, `var_nonpos`):**
   Proves `c' φ(λ/c') - β c φ(λ/c) - (1 - β) λ h(λ/c') ≤ 0` for any convex `φ` on `[0, ∞)` with
   `φ 0 = 0` and subgradient `h`, lifted to arbitrary rank-`r` singular-value sums.
3. **Universal Pareto Tradeoff, Penalty Bound & Hyperbolic Link (`tradeoff_lb`, `penalty_bound`,
   `hyp_bounds`, `hyp_lip`, `hyp_conv`):**
   Proves `∫₀^{1/L} (1 - h) ≥ 1 / (2 L)`, the rank-`r` penalty bound
   `0 ≤ ∑ σ_i - c ∑ φ(σ_i / c) ≤ r c Δ`, and exact Lipschitz/convexity properties of `hypLink`.
4. **Adaptive Biased-Oracle GBPA Upper Bound & Sealed Causality (`gbpa_decomp`, `breg_bound`,
   `adaUpper`, `causal_lock`, `adaTight`):**
   Proves the exact time-varying momentum-GBPA telescoping identity, algebraic Bregman smoothness,
   `UpperBound adaSpec adaBudget` under arbitrary adaptive nonsmooth gradients and `0-W^T` bias
   `‖e_s‖ ≤ biasTol`, `causal_lock` (proving every succeeding algorithm must commit
   `acts s = queryAt o () a s` with zero retroactive peeking), and `TightBound adaSpec adaBudget
   adaBudget`.
5. **Exact-Polar Nonsmooth Failure, Strict Separation & Regret Floor (`polar_fails`, `beat_polar`,
   `beat_witness`, `regret_floor`, `adaLower`, `floor_nontriv`):**
   Proves exact-polar FTL incurs exact discounted regret `D (1 - β^{T-1}) / (1 - β)` on
   `altGrad s = (-1)^s`, whereas `adaAlg` achieves `≤ 3 D / √(1 - β)` on the identical adversary
   (strictly beating exact-polar whenever `3 √(1 - β) < 1 - β^{T-1}`, witnessed at `β = 15/16,
   T = 25`), plus a regret-only zero-query impossibility (`regret_floor`, `adaLower`).
-/

namespace BauxResearch.Bench.AdaNs

open BauxResearch.Bench
open scoped BigOperators

@[expose] public section

noncomputable section

/-! ### 1. Fitting-Free EMA Gradient-Norm Scale Law -/

/-- Positivity of the EMA gradient-norm scale `adaScale` whenever `0 < β < 1`, `0 < c_0`, and
`0 ≤ gnorms t`. -/
theorem scale_pos {beta c0 : ℝ} {gnorms : ℕ → ℝ}
    (hBeta0 : 0 < beta) (hBeta1 : beta < 1) (hC0 : 0 < c0)
    (hNonneg : ∀ t, 0 ≤ gnorms t) : ∀ t, 0 < adaScale beta c0 gnorms t
  | 0 => hC0
  | t + 1 => by
      have ih := scale_pos hBeta0 hBeta1 hC0 hNonneg t
      have h1 : 0 < beta * adaScale beta c0 gnorms t := mul_pos hBeta0 ih
      have h2 : 0 ≤ (1 - beta) * gnorms t := mul_nonneg (by linarith) (hNonneg t)
      dsimp only [adaScale]
      linarith

/-- Exact spectral scale condition `β C_t ≤ C_{t+1}` for the EMA gradient-norm scale (resolving
`arXiv:2608.26288`, Conclusion without pre-run knowledge of `G_op`). -/
theorem scale_cond {beta c0 : ℝ} {gnorms : ℕ → ℝ}
    (hBeta1 : beta ≤ 1) (hNonneg : ∀ t, 0 ≤ gnorms t) (t : ℕ) :
    beta * adaScale beta c0 gnorms t ≤ adaScale beta c0 gnorms (t + 1) := by
  have h2 : 0 ≤ (1 - beta) * gnorms t := mul_nonneg (by linarith) (hNonneg t)
  dsimp only [adaScale]
  linarith

/-- Unit-ball momentum dominance `‖M_t‖ ≤ C_t` for the EMA gradient-norm scale, proved by
induction via the triangle inequality. -/
theorem scale_dom {d : ℕ} {beta c0 : ℝ} {obs : ℕ → EuclideanSpace ℝ (Fin d)}
    (hBeta0 : 0 ≤ beta) (hBeta1 : beta ≤ 1) (hC0 : 0 ≤ c0) :
    ∀ t, ‖adaMom beta obs t‖ ≤ adaScale beta c0 (fun s ↦ ‖obs s‖) t
  | 0 => by simp [adaMom, adaScale, hC0]
  | t + 1 => by
      have ih := scale_dom (obs := obs) hBeta0 hBeta1 hC0 t
      have h1mb : 0 ≤ 1 - beta := by linarith
      calc
        ‖adaMom beta obs (t + 1)‖
          = ‖beta • adaMom beta obs t + (1 - beta) • obs t‖ := rfl
        _ ≤ ‖beta • adaMom beta obs t‖ + ‖(1 - beta) • obs t‖ := norm_add_le _ _
        _ = beta * ‖adaMom beta obs t‖ + (1 - beta) * ‖obs t‖ := by
            rw [norm_smul, norm_smul, Real.norm_of_nonneg hBeta0, Real.norm_of_nonneg h1mb]
        _ ≤ beta * adaScale beta c0 (fun s ↦ ‖obs s‖) t + (1 - beta) * ‖obs t‖ := by
            nlinarith
        _ = adaScale beta c0 (fun s ↦ ‖obs s‖) (t + 1) := rfl

/-- Uniform adaptive upper bound: whenever `gnorms s ≤ G` for all `s < t`, `C_t ≤ max c_0 G`. -/
theorem scale_bound {beta c0 G : ℝ} {gnorms : ℕ → ℝ}
    (hBeta0 : 0 ≤ beta) (hBeta1 : beta ≤ 1) :
    ∀ t, (∀ s < t, gnorms s ≤ G) → adaScale beta c0 gnorms t ≤ max c0 G
  | 0, _ => le_max_left c0 G
  | t + 1, hLe => by
      have ih := scale_bound (c0 := c0) hBeta0 hBeta1 t (fun s hs ↦ hLe s (Nat.lt_succ_of_lt hs))
      have ht : gnorms t ≤ max c0 G := le_trans (hLe t (Nat.lt_succ_self t)) (le_max_right c0 G)
      dsimp only [adaScale]
      nlinarith

/-! ### 2. Exact Spectral Scale-Condition Variation Inequality -/

/-- Scalar spectral scale-condition inequality (`arXiv:2608.26288`, Lemma `lem:scale-condition`):
for convex `φ` on `[0, ∞)` with `φ 0 = 0`, subgradient `h`, `0 < β`, `0 < c`, `0 < c'`,
`β c ≤ c'`, and `0 ≤ λ`, `c' φ(λ/c') - β c φ(λ/c) - (1 - β) λ h(λ/c') ≤ 0`. -/
theorem var_scalar {phi h : ℝ → ℝ} {beta c c' lam : ℝ}
    (hConv : ConvexOn ℝ (Set.Ici (0 : ℝ)) phi)
    (hPhi0 : phi 0 = 0)
    (hSubg : ∀ x y, 0 ≤ x → 0 ≤ y → phi x + h x * (y - x) ≤ phi y)
    (hBeta : 0 < beta) (hc : 0 < c) (hc' : 0 < c') (hCond : beta * c ≤ c') (hLam : 0 ≤ lam) :
    c' * phi (lam / c') - beta * c * phi (lam / c) - (1 - beta) * lam * h (lam / c') ≤ 0 := by
  set x := lam / c'
  set theta := beta * c / c'
  have hx : 0 ≤ x := div_nonneg hLam hc'.le
  have ht0 : 0 ≤ theta := by positivity
  have ht1 : theta ≤ 1 := (div_le_one hc').mpr hCond
  have h1mt : 0 ≤ 1 - theta := by linarith
  have hSum : theta + (1 - theta) = 1 := by ring
  have hLc : 0 ≤ lam / c := div_nonneg hLam hc.le
  have hComb : theta * (lam / c) + (1 - theta) * 0 = beta * x := by
    simp only [theta, x]
    field_simp [hc.ne', hc'.ne']
    ring
  have hIneq1 : phi (beta * x) ≤ theta * phi (lam / c) := by
    have hC := hConv.2 hLc (le_rfl : (0 : ℝ) ∈ Set.Ici (0 : ℝ)) ht0 h1mt hSum
    simp only [smul_eq_mul, hPhi0, mul_zero, add_zero] at hC
    rw [mul_zero, add_zero] at hComb
    rwa [hComb] at hC
  have hBx : 0 ≤ beta * x := mul_nonneg hBeta.le hx
  have hIneq2 := hSubg x (beta * x) hx hBx
  have hScalar : phi x - theta * phi (lam / c) - (1 - beta) * x * h x ≤ 0 := by nlinarith
  have hScaled := mul_nonpos_of_nonneg_of_nonpos hc'.le hScalar
  have hEq :
      c' * (phi x - theta * phi (lam / c) - (1 - beta) * x * h x) =
        c' * phi (lam / c') - beta * c * phi (lam / c) - (1 - beta) * lam * h (lam / c') := by
    simp only [x, theta]
    field_simp [hc'.ne']
  linarith

/-- Finite-rank singular-value lift of `var_scalar`: the spectral variation term over any `r`
nonnegative singular values is nonpositive whenever `β c ≤ c'`. -/
theorem var_nonpos {r : ℕ} {phi h : ℝ → ℝ} {beta c c' : ℝ} {sv : Fin r → ℝ}
    (hConv : ConvexOn ℝ (Set.Ici (0 : ℝ)) phi)
    (hPhi0 : phi 0 = 0)
    (hSubg : ∀ x y, 0 ≤ x → 0 ≤ y → phi x + h x * (y - x) ≤ phi y)
    (hBeta : 0 < beta) (hc : 0 < c) (hc' : 0 < c') (hCond : beta * c ≤ c')
    (hSv : ∀ i : Fin r, 0 ≤ sv i) :
    c' * (∑ i : Fin r, phi (sv i / c')) - beta * c * (∑ i : Fin r, phi (sv i / c)) -
      (1 - beta) * (∑ i : Fin r, sv i * h (sv i / c')) ≤ 0 := by
  have hRewrite :
      c' * (∑ i : Fin r, phi (sv i / c')) - beta * c * (∑ i : Fin r, phi (sv i / c)) -
          (1 - beta) * (∑ i : Fin r, sv i * h (sv i / c')) =
        ∑ i : Fin r,
          (c' * phi (sv i / c') - beta * c * phi (sv i / c) -
            (1 - beta) * sv i * h (sv i / c')) := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    ring
  rw [hRewrite]
  exact Finset.sum_nonpos fun i _ ↦ var_scalar hConv hPhi0 hSubg hBeta hc hc' hCond (hSv i)

/-! ### 3. Universal Spectral Smoothing Tradeoff, Penalty Bound & Hyperbolic Link -/

/-- Universal spectral smoothing Pareto lower bound (`arXiv:2608.26288`, Appendix B.2): every
integrable link `h` with `h(x) ≤ L x` on `[0, 1 / L]` obeys `∫₀^{1/L} (1 - h(u)) du ≥ 1 / (2 L)`.
Hence `Δ(h)` and `Lip(h)` cannot both be made arbitrarily small. -/
theorem tradeoff_lb {h : ℝ → ℝ} {lip : ℝ} (hLip : 0 < lip)
    (hInt : IntervalIntegrable h MeasureTheory.volume 0 (1 / lip))
    (hDom : ∀ x ∈ Set.Icc (0 : ℝ) (1 / lip), h x ≤ lip * x) :
    1 / (2 * lip) ≤ ∫ u in (0 : ℝ)..(1 / lip), (1 - h u) := by
  have hPos : (0 : ℝ) ≤ 1 / lip := by positivity
  have hLinInt :
      IntervalIntegrable (fun u : ℝ ↦ 1 - lip * u) MeasureTheory.volume 0 (1 / lip) :=
    (continuous_const.sub (continuous_const.mul continuous_id)).intervalIntegrable 0 (1 / lip)
  have hRhsInt : IntervalIntegrable (fun u : ℝ ↦ 1 - h u) MeasureTheory.volume 0 (1 / lip) :=
    intervalIntegrable_const.sub hInt
  have hMono :
      ∫ u in (0 : ℝ)..(1 / lip), (1 - lip * u) ≤ ∫ u in (0 : ℝ)..(1 / lip), (1 - h u) :=
    intervalIntegral.integral_mono_on hPos hLinInt hRhsInt (fun u hu ↦ by linarith [hDom u hu])
  have hEval : ∫ u in (0 : ℝ)..(1 / lip), (1 - lip * u) = 1 / (2 * lip) := by
    have hMulInt :
        IntervalIntegrable (fun u : ℝ ↦ lip * u) MeasureTheory.volume 0 (1 / lip) :=
      (continuous_const.mul continuous_id).intervalIntegrable 0 (1 / lip)
    rw [intervalIntegral.integral_sub intervalIntegrable_const hMulInt,
      intervalIntegral.integral_const, intervalIntegral.integral_const_mul, integral_id]
    simp only [smul_eq_mul, sub_zero, mul_one, zero_pow (by norm_num : 2 ≠ 0)]
    field_simp [hLip.ne']
    ring
  linarith

/-- Spectral smoothing penalty bound (`arXiv:2608.26288`, Lemma `lem:penalty-term`): for any
continuous link `h ≤ 1` on `[0, ∞)` with cumulative gap `∫₀^x (1 - h) ≤ δ`,
`0 ≤ ∑ σ_i - c ∑ φ_h(σ_i / c) ≤ r c δ`. -/
theorem penalty_bound {r : ℕ} {h : ℝ → ℝ} {c delta : ℝ} {sv : Fin r → ℝ}
    (hc : 0 < c) (hCont : Continuous h)
    (hLe1 : ∀ u, 0 ≤ u → h u ≤ 1)
    (hGap : ∀ x, 0 ≤ x → ∫ u in (0 : ℝ)..x, (1 - h u) ≤ delta)
    (hSv : ∀ i : Fin r, 0 ≤ sv i) :
    0 ≤ (∑ i : Fin r, sv i) - c * (∑ i : Fin r, ∫ u in (0 : ℝ)..(sv i / c), h u) ∧
      (∑ i : Fin r, sv i) - c * (∑ i : Fin r, ∫ u in (0 : ℝ)..(sv i / c), h u) ≤
        (r : ℝ) * c * delta := by
  have hTermEq : ∀ i : Fin r,
      sv i - c * (∫ u in (0 : ℝ)..(sv i / c), h u) =
        c * ∫ u in (0 : ℝ)..(sv i / c), (1 - h u) := by
    intro i
    have hIntH : IntervalIntegrable h MeasureTheory.volume 0 (sv i / c) :=
      hCont.intervalIntegrable 0 (sv i / c)
    rw [intervalIntegral.integral_sub intervalIntegrable_const hIntH,
      intervalIntegral.integral_const]
    simp only [smul_eq_mul, sub_zero, mul_one]
    field_simp [hc.ne']
  have hSumEq :
      (∑ i : Fin r, sv i) - c * (∑ i : Fin r, ∫ u in (0 : ℝ)..(sv i / c), h u) =
        ∑ i : Fin r, c * ∫ u in (0 : ℝ)..(sv i / c), (1 - h u) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ ↦ hTermEq i
  rw [hSumEq]
  constructor
  · refine Finset.sum_nonneg fun i _ ↦ ?_
    have hNonneg : 0 ≤ sv i / c := div_nonneg (hSv i) hc.le
    have hIntNonneg : 0 ≤ ∫ u in (0 : ℝ)..(sv i / c), (1 - h u) :=
      intervalIntegral.integral_nonneg hNonneg fun u hu ↦ by linarith [hLe1 u hu.1]
    exact mul_nonneg hc.le hIntNonneg
  · calc
      ∑ i : Fin r, c * ∫ u in (0 : ℝ)..(sv i / c), (1 - h u)
        ≤ ∑ _i : Fin r, c * delta := by
          refine Finset.sum_le_sum fun i _ ↦ ?_
          exact mul_le_mul_of_nonneg_left (hGap (sv i / c) (div_nonneg (hSv i) hc.le)) hc.le
      _ = (r : ℝ) * c * delta := by
          simp [mul_assoc]

/-- Pointwise bounds for the smooth hyperbolic link `hypLink a u = a u / √(1 + (a u)²)`:
vanishes at `0`, satisfies `0 ≤ hypLink a u < 1`, and is dominated by `a u`. -/
theorem hyp_bounds {a u : ℝ} (ha : 0 < a) (hu : 0 ≤ u) :
    hypLink a 0 = 0 ∧ 0 ≤ hypLink a u ∧ hypLink a u < 1 ∧ hypLink a u ≤ a * u := by
  have hDenGe1 : 1 ≤ Real.sqrt (1 + (a * u) ^ 2) := by
    have h1 : Real.sqrt 1 ≤ Real.sqrt (1 + (a * u) ^ 2) :=
      Real.sqrt_le_sqrt (by nlinarith [sq_nonneg (a * u)])
    simpa using h1
  have hDenPos : 0 < Real.sqrt (1 + (a * u) ^ 2) := by linarith
  have hAuNonneg : 0 ≤ a * u := mul_nonneg ha.le hu
  have hLtDen : a * u < Real.sqrt (1 + (a * u) ^ 2) := by
    have hSq : (a * u) ^ 2 < (Real.sqrt (1 + (a * u) ^ 2)) ^ 2 := by
      rw [Real.sq_sqrt (by positivity)]
      linarith
    nlinarith
  refine ⟨by simp [hypLink], div_nonneg hAuNonneg hDenPos.le,
    (div_lt_one hDenPos).mpr hLtDen, ?_⟩
  exact div_le_self hAuNonneg hDenGe1

private lemma hyp_mono {x y : ℝ} (hxy : x ≤ y) :
    0 ≤ y / Real.sqrt (1 + y ^ 2) - x / Real.sqrt (1 + x ^ 2) ∧
      y / Real.sqrt (1 + y ^ 2) - x / Real.sqrt (1 + x ^ 2) ≤ y - x := by
  set p := Real.sqrt (1 + x ^ 2)
  set q := Real.sqrt (1 + y ^ 2)
  have hp1 : 1 ≤ p := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg x])
  have hq1 : 1 ≤ q := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg y])
  have hp0 : 0 < p := by linarith
  have hq0 : 0 < q := by linarith
  have hpSq : p ^ 2 = 1 + x ^ 2 := Real.sq_sqrt (by positivity)
  have hqSq : q ^ 2 = 1 + y ^ 2 := Real.sq_sqrt (by positivity)
  constructor
  · have hCross : x * q ≤ y * p := by
      by_cases hx0 : 0 ≤ x
      · have hy0 : 0 ≤ y := le_trans hx0 hxy
        have hSq : (x * q) ^ 2 ≤ (y * p) ^ 2 := by
          rw [mul_pow, mul_pow, hpSq, hqSq]
          nlinarith [sq_nonneg x, sq_nonneg y]
        nlinarith [mul_nonneg hx0 hq0.le, mul_nonneg hy0 hp0.le]
      · push Not at hx0
        by_cases hy0 : 0 ≤ y
        · nlinarith [mul_nonpos_of_nonpos_of_nonneg hx0.le hq0.le, mul_nonneg hy0 hp0.le]
        · push Not at hy0
          have hSq : (-y * p) ^ 2 ≤ (-x * q) ^ 2 := by
            rw [mul_pow, mul_pow, hpSq, hqSq]
            nlinarith [sq_nonneg x, sq_nonneg y]
          nlinarith [mul_nonneg (show 0 ≤ -y by linarith) hp0.le,
            mul_nonneg (show 0 ≤ -x by linarith) hq0.le]
    have hDiv : x / p ≤ y / q := by
      rw [div_le_div_iff₀ hp0 hq0]
      exact hCross
    linarith
  · by_cases hx0 : 0 ≤ x
    · have hLe : p ≤ q := Real.sqrt_le_sqrt (by nlinarith)
      have hInv : x / q ≤ x / p := div_le_div_of_nonneg_left hx0 hp0 hLe
      have hStep : (y - x) / q ≤ y - x := div_le_self (by linarith) hq1
      calc
        y / q - x / p ≤ y / q - x / q := by linarith
        _ = (y - x) / q := by rw [sub_div]
        _ ≤ y - x := hStep
    · push Not at hx0
      by_cases hy0 : 0 ≤ y
      · have h1 : y / q ≤ y := div_le_self hy0 hq1
        have h2 : (-x) / p ≤ -x := div_le_self (by linarith) hp1
        have h3 : -(x / p) = (-x) / p := by rw [neg_div]
        linarith
      · push Not at hy0
        have hLe : q ≤ p := Real.sqrt_le_sqrt (by nlinarith)
        have hInv : (-y) / p ≤ (-y) / q := div_le_div_of_nonneg_left (by linarith) hq0 hLe
        have hY : y / q ≤ y / p := by
          have e1 : (-y) / p = -(y / p) := neg_div p y
          have e2 : (-y) / q = -(y / q) := neg_div q y
          linarith
        have hStep : (y - x) / p ≤ y - x := div_le_self (by linarith) hp1
        calc
          y / q - x / p ≤ y / p - x / p := by linarith
          _ = (y - x) / p := by rw [sub_div]
          _ ≤ y - x := hStep

/-- Exact global `a`-Lipschitz continuity of `hypLink a` on all of `ℝ`. -/
theorem hyp_lip {a : ℝ} (ha : 0 < a) (u v : ℝ) :
    |hypLink a u - hypLink a v| ≤ a * |u - v| := by
  simp only [hypLink]
  rcases le_total u v with hLe | hGe
  · have hM := hyp_mono (mul_le_mul_of_nonneg_left hLe ha.le)
    rw [abs_sub_comm, abs_of_nonneg hM.1, abs_sub_comm, abs_of_nonneg (by linarith)]
    linarith [hM.2]
  · have hM := hyp_mono (mul_le_mul_of_nonneg_left hGe ha.le)
    rw [abs_of_nonneg hM.1, abs_of_nonneg (by linarith)]
    linarith [hM.2]

/-- Scalar hyperbolic antiderivative `φ_a(x) = (√(1 + (a x)²) - 1) / a` with `φ_a' = hypLink a`
and `φ_a 0 = 0`. -/
def hypPot (a x : ℝ) : ℝ :=
  (Real.sqrt (1 + (a * x) ^ 2) - 1) / a

/-- Exact global subgradient inequality `φ_a(x) + hypLink a x * (y - x) ≤ φ_a(y)`. -/
theorem hyp_subg {a : ℝ} (ha : 0 < a) (x y : ℝ) :
    hypPot a x + hypLink a x * (y - x) ≤ hypPot a y := by
  set s := Real.sqrt (1 + (a * x) ^ 2)
  set s' := Real.sqrt (1 + (a * y) ^ 2)
  have hs : 0 < s := Real.sqrt_pos.mpr (by positivity)
  have hs' : 0 < s' := Real.sqrt_pos.mpr (by positivity)
  have hsSq : s ^ 2 = 1 + (a * x) ^ 2 := Real.sq_sqrt (by positivity)
  have hs'Sq : s' ^ 2 = 1 + (a * y) ^ 2 := Real.sq_sqrt (by positivity)
  have hCs : 1 + a ^ 2 * x * y ≤ s * s' := by
    have hDiff : (s * s') ^ 2 - (1 + a ^ 2 * x * y) ^ 2 = a ^ 2 * (x - y) ^ 2 := by
      rw [mul_pow, hsSq, hs'Sq]
      ring
    have hSqLe : (1 + a ^ 2 * x * y) ^ 2 ≤ (s * s') ^ 2 := by
      nlinarith [sq_nonneg (a * (x - y)), hDiff]
    nlinarith [mul_pos hs hs']
  have hNum : 0 ≤ s * s' - 1 - a ^ 2 * x * y := by linarith
  have hDiffEq :
      hypPot a y - hypPot a x - hypLink a x * (y - x) =
        (s * s' - 1 - a ^ 2 * x * y) / (a * s) := by
    have hP1 : hypPot a y = (s' - 1) / a := rfl
    have hP2 : hypPot a x = (s - 1) / a := rfl
    have hL : hypLink a x = a * x / s := rfl
    rw [hP1, hP2, hL]
    field_simp [ha.ne', hs.ne']
    nlinarith [hsSq]
  have hNonneg : 0 ≤ hypPot a y - hypPot a x - hypLink a x * (y - x) := by
    rw [hDiffEq]
    exact div_nonneg hNum (mul_pos ha hs).le
  linarith

/-- Convexity of `hypPot a` on `[0, ∞)` (proved directly from `hyp_subg`). -/
theorem hyp_conv {a : ℝ} (ha : 0 < a) : ConvexOn ℝ (Set.Ici (0 : ℝ)) (hypPot a) := by
  refine ⟨convex_Ici 0, ?_⟩
  intro x _ y _ t1 t2 ht1 ht2 hSum
  set z := t1 * x + t2 * y
  have h1 := hyp_subg ha z x
  have h2 := hyp_subg ha z y
  have hMul1 := mul_le_mul_of_nonneg_left h1 ht1
  have hMul2 := mul_le_mul_of_nonneg_left h2 ht2
  have hComb : t1 * (x - z) + t2 * (y - z) = 0 := by
    have h1' : t1 * (x - z) + t2 * (y - z) = (1 - (t1 + t2)) * z := by
      simp only [z]
      ring
    rw [h1', hSum]
    ring
  have hAdd :
      (t1 + t2) * hypPot a z + hypLink a z * (t1 * (x - z) + t2 * (y - z)) ≤
        t1 * hypPot a x + t2 * hypPot a y := by
    linarith
  rw [hSum, one_mul, hComb, mul_zero, add_zero] at hAdd
  simpa only [smul_eq_mul, z] using hAdd

/-! ### 4. Vector Smoothed Potential, Momentum-GBPA Telescoping, Upper Bound & Sealed Causality -/

/-- Smoothed Euclidean vector potential `Φ_{a, C}(M) = (√(C² + a² ‖M‖²) - C) / a`. -/
def adaPot {d : ℕ} (a c : ℝ) (M : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2) - c) / a

/-- Exact gradient `∇Φ_{a, C}(M) = (a / √(C² + a² ‖M‖²)) • M` (smooth everywhere, including `0`). -/
def adaGrad {d : ℕ} (a c : ℝ) (M : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (a / Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2)) • M

/-- Bregman divergence `B_{Φ_{a, C}}(M' ‖ M) = Φ(M') - Φ(M) - ⟨∇Φ(M), M' - M⟩`. -/
def adaBreg {d : ℕ} (a c : ℝ) (M' M : EuclideanSpace ℝ (Fin d)) : ℝ :=
  adaPot a c M' - adaPot a c M - inner ℝ (adaGrad a c M) (M' - M)

private lemma pot_eq {d : ℕ} {a c : ℝ} (hc : 0 < c) (M : EuclideanSpace ℝ (Fin d)) :
    adaPot a c M = c * hypPot a (‖M‖ / c) := by
  have hSqrt : Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2) = c * Real.sqrt (1 + (a * (‖M‖ / c)) ^ 2) := by
    have hInside : c ^ 2 + (a * ‖M‖) ^ 2 = c ^ 2 * (1 + (a * (‖M‖ / c)) ^ 2) := by
      field_simp [hc.ne']
    rw [hInside, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  simp only [adaPot, hypPot, hSqrt]
  ring

private lemma grad_inner {d : ℕ} {a c : ℝ} (hc : 0 < c) (M : EuclideanSpace ℝ (Fin d)) :
    inner ℝ M (adaGrad a c M) = ‖M‖ * hypLink a (‖M‖ / c) := by
  have hSqrt : Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2) = c * Real.sqrt (1 + (a * (‖M‖ / c)) ^ 2) := by
    have hInside : c ^ 2 + (a * ‖M‖) ^ 2 = c ^ 2 * (1 + (a * (‖M‖ / c)) ^ 2) := by
      field_simp [hc.ne']
    rw [hInside, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  simp only [adaGrad, hypLink, inner_smul_right, real_inner_self_eq_norm_sq, hSqrt]
  have hDenPos : 0 < Real.sqrt (1 + (a * (‖M‖ / c)) ^ 2) := Real.sqrt_pos.mpr (by positivity)
  field_simp [hc.ne', hDenPos.ne']

private lemma grad_norm {d : ℕ} {a c : ℝ} (ha : 0 < a) (hc : 0 < c)
    (M : EuclideanSpace ℝ (Fin d)) :
    ‖adaGrad a c M‖ ≤ 1 := by
  set r := Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2)
  have hrPos : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hrSq : r ^ 2 = c ^ 2 + (a * ‖M‖) ^ 2 := Real.sq_sqrt (by positivity)
  rw [adaGrad, norm_smul, Real.norm_of_nonneg (div_nonneg ha.le hrPos.le)]
  have hNumLe : a * ‖M‖ ≤ r := by
    have hSq : (a * ‖M‖) ^ 2 ≤ r ^ 2 := by nlinarith [sq_nonneg c]
    nlinarith [mul_nonneg ha.le (norm_nonneg M)]
  calc
    a / r * ‖M‖ = (a * ‖M‖) / r := by ring
    _ ≤ 1 := (div_le_one hrPos).mpr hNumLe

private lemma pot_gap {d : ℕ} {a c : ℝ} (ha : 0 < a) (hc : 0 < c)
    (M : EuclideanSpace ℝ (Fin d)) :
    ‖M‖ - adaPot a c M ≤ c / a := by
  set r := Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2)
  have hrPos : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hrSq : r ^ 2 = c ^ 2 + (a * ‖M‖) ^ 2 := Real.sq_sqrt (by positivity)
  have hGe : a * ‖M‖ ≤ r := by
    have hSq : (a * ‖M‖) ^ 2 ≤ r ^ 2 := by nlinarith [sq_nonneg c]
    nlinarith [mul_nonneg ha.le (norm_nonneg M)]
  have hEq : ‖M‖ - adaPot a c M = (c - (r - a * ‖M‖)) / a := by
    simp only [adaPot, r]
    field_simp [ha.ne']
    ring
  rw [hEq]
  exact div_le_div_of_nonneg_right (by linarith) ha.le

/-- Exact algebraic Bregman smoothness bound for `adaPot`:
`B_{Φ_{a, C}}(M' ‖ M) ≤ (a / (2 C)) ‖M' - M‖²` for every `a > 0`, `C > 0`, and `M, M'`. -/
theorem breg_bound {d : ℕ} {a c : ℝ} (ha : 0 < a) (hc : 0 < c)
    (M' M : EuclideanSpace ℝ (Fin d)) :
    adaBreg a c M' M ≤ (a / (2 * c)) * ‖M' - M‖ ^ 2 := by
  set r := Real.sqrt (c ^ 2 + (a * ‖M‖) ^ 2)
  set r' := Real.sqrt (c ^ 2 + (a * ‖M'‖) ^ 2)
  have hrGe : c ≤ r := by
    rw [← Real.sqrt_sq hc.le]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg (a * ‖M‖)])
  have hrPos : 0 < r := lt_of_lt_of_le hc hrGe
  have hrSq : r ^ 2 = c ^ 2 + (a * ‖M‖) ^ 2 := Real.sq_sqrt (by positivity)
  have hr'Sq : r' ^ 2 = c ^ 2 + (a * ‖M'‖) ^ 2 := Real.sq_sqrt (by positivity)
  have hNormId : ‖M'‖ ^ 2 - ‖M‖ ^ 2 = ‖M' - M‖ ^ 2 + 2 * inner ℝ M (M' - M) := by
    have hSplit : M' = M + (M' - M) := by abel
    have hExp : ‖M'‖ ^ 2 = ‖M‖ ^ 2 + 2 * inner ℝ M (M' - M) + ‖M' - M‖ ^ 2 := by
      conv_lhs => rw [hSplit]
      rw [norm_add_sq_real]
    linarith
  have hBregId : adaBreg a c M' M = (a ^ 2 * ‖M' - M‖ ^ 2 - (r' - r) ^ 2) / (2 * a * r) := by
    have hP1 : adaPot a c M' = (r' - c) / a := rfl
    have hP2 : adaPot a c M = (r - c) / a := rfl
    have hG : adaGrad a c M = (a / r) • M := rfl
    rw [adaBreg, hP1, hP2, hG, inner_smul_left, conj_trivial]
    field_simp [ha.ne', hrPos.ne']
    nlinarith [hrSq, hr'Sq, hNormId]
  rw [hBregId]
  have hNumLe : a ^ 2 * ‖M' - M‖ ^ 2 - (r' - r) ^ 2 ≤ a ^ 2 * ‖M' - M‖ ^ 2 := by
    nlinarith [sq_nonneg (r' - r)]
  have hStep1 :
      (a ^ 2 * ‖M' - M‖ ^ 2 - (r' - r) ^ 2) / (2 * a * r) ≤
        (a ^ 2 * ‖M' - M‖ ^ 2) / (2 * a * r) :=
    div_le_div_of_nonneg_right hNumLe (by positivity)
  have hStep2 : (a ^ 2 * ‖M' - M‖ ^ 2) / (2 * a * r) ≤ (a ^ 2 * ‖M' - M‖ ^ 2) / (2 * a * c) :=
    div_le_div_of_nonneg_left (by positivity) (by positivity) (by nlinarith)
  have hSimp : (a ^ 2 * ‖M' - M‖ ^ 2) / (2 * a * c) = (a / (2 * c)) * ‖M' - M‖ ^ 2 := by
    field_simp [ha.ne', hc.ne']
  linarith

/-- Exact momentum-GBPA telescoping identity (`arXiv:2608.26288`, Lemma `lem:momentum-gbpa`)
extended to arbitrary time-varying scales `C : ℕ → ℝ` and arbitrary observed gradient streams. -/
theorem gbpa_decomp {d : ℕ} {beta radius a : ℝ}
    (obs : ℕ → EuclideanSpace ℝ (Fin d)) (C : ℕ → ℝ) (hC : ∀ t, 0 < C t) :
    ∀ T' : ℕ,
      let M := adaMom beta obs
      let acts : Fin (T' + 1) → EuclideanSpace ℝ (Fin d) :=
        fun s ↦ -radius • adaGrad a (C s.val) (M s.val)
      (1 - beta) * (∑ s : Fin (T' + 1),
          beta ^ (T' - s.val) * inner ℝ (obs s.val) (acts s)) =
        radius * (-adaPot a (C T') (M (T' + 1)) +
          (∑ s : Fin (T' + 1),
            beta ^ (T' - s.val) * adaBreg a (C s.val) (M (s.val + 1)) (M s.val)) +
          (∑ s : Fin T',
            beta ^ (T' - 1 - s.val) *
              (adaPot a (C (s.val + 1)) (M (s.val + 1)) -
                beta * adaPot a (C s.val) (M (s.val + 1)) -
                (1 - beta) * inner ℝ (M (s.val + 1))
                  (adaGrad a (C (s.val + 1)) (M (s.val + 1))))))
  | 0 => by
      have hPot0 : adaPot a (C 0) (0 : EuclideanSpace ℝ (Fin d)) = 0 := by
        simp only [adaPot, norm_zero, mul_zero, zero_pow (by norm_num : 2 ≠ 0), add_zero,
          Real.sqrt_sq (hC 0).le, sub_self, zero_div]
      have hGrad0 : adaGrad a (C 0) (0 : EuclideanSpace ℝ (Fin d)) = 0 := by
        simp [adaGrad]
      simp [adaMom, adaBreg, hPot0, hGrad0]
  | T' + 1 => by
      set M := adaMom beta obs
      have ih := gbpa_decomp (beta := beta) (radius := radius) (a := a) obs C hC T'
      dsimp only at ih ⊢
      have hLhsSplit :
          (1 - beta) * (∑ s : Fin (T' + 2),
              beta ^ (T' + 1 - s.val) *
                inner ℝ (obs s.val) (-radius • adaGrad a (C s.val) (M s.val))) =
            beta * ((1 - beta) * (∑ s : Fin (T' + 1),
                beta ^ (T' - s.val) *
                  inner ℝ (obs s.val) (-radius • adaGrad a (C s.val) (M s.val)))) +
              (1 - beta) *
                inner ℝ (obs (T' + 1))
                  (-radius • adaGrad a (C (T' + 1)) (M (T' + 1))) := by
        rw [Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last, Nat.sub_self, pow_zero, one_mul]
        have hPre :
            ∑ s : Fin (T' + 1),
                beta ^ (T' + 1 - s.val) *
                  inner ℝ (obs s.val) (-radius • adaGrad a (C s.val) (M s.val)) =
              beta * ∑ s : Fin (T' + 1),
                beta ^ (T' - s.val) *
                  inner ℝ (obs s.val) (-radius • adaGrad a (C s.val) (M s.val)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun s _ ↦ ?_
          have hExp : T' + 1 - s.val = (T' - s.val) + 1 := by omega
          rw [hExp, pow_succ]
          ring
        rw [hPre]
        ring
      have hBregSplit :
          ∑ s : Fin (T' + 2),
              beta ^ (T' + 1 - s.val) * adaBreg a (C s.val) (M (s.val + 1)) (M s.val) =
            beta * (∑ s : Fin (T' + 1),
                beta ^ (T' - s.val) * adaBreg a (C s.val) (M (s.val + 1)) (M s.val)) +
              adaBreg a (C (T' + 1)) (M (T' + 2)) (M (T' + 1)) := by
        rw [Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last, Nat.sub_self, pow_zero, one_mul]
        congr 1
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun s _ ↦ ?_
        have hExp : T' + 1 - s.val = (T' - s.val) + 1 := by omega
        rw [hExp, pow_succ]
        ring
      have hVarSplit :
          ∑ s : Fin (T' + 1),
              beta ^ (T' + 1 - 1 - s.val) *
                (adaPot a (C (s.val + 1)) (M (s.val + 1)) -
                  beta * adaPot a (C s.val) (M (s.val + 1)) -
                  (1 - beta) * inner ℝ (M (s.val + 1))
                    (adaGrad a (C (s.val + 1)) (M (s.val + 1)))) =
            beta * (∑ s : Fin T',
                beta ^ (T' - 1 - s.val) *
                  (adaPot a (C (s.val + 1)) (M (s.val + 1)) -
                    beta * adaPot a (C s.val) (M (s.val + 1)) -
                    (1 - beta) * inner ℝ (M (s.val + 1))
                      (adaGrad a (C (s.val + 1)) (M (s.val + 1))))) +
              (adaPot a (C (T' + 1)) (M (T' + 1)) -
                beta * adaPot a (C T') (M (T' + 1)) -
                (1 - beta) * inner ℝ (M (T' + 1))
                  (adaGrad a (C (T' + 1)) (M (T' + 1)))) := by
        rw [Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero,
          one_mul]
        congr 1
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun s _ ↦ ?_
        have hExp : T' - s.val = (T' - 1 - s.val) + 1 := by omega
        rw [hExp, pow_succ]
        ring
      have hLastTerm :
          (1 - beta) *
              inner ℝ (obs (T' + 1)) (-radius • adaGrad a (C (T' + 1)) (M (T' + 1))) =
            radius * (-adaPot a (C (T' + 1)) (M (T' + 2)) +
              adaPot a (C (T' + 1)) (M (T' + 1)) +
              adaBreg a (C (T' + 1)) (M (T' + 2)) (M (T' + 1)) -
              (1 - beta) * inner ℝ (M (T' + 1))
                (adaGrad a (C (T' + 1)) (M (T' + 1)))) := by
        have hRec : (1 - beta) • obs (T' + 1) =
            (M (T' + 2) - M (T' + 1)) + (1 - beta) • M (T' + 1) := by
          have hM : M (T' + 2) = beta • M (T' + 1) + (1 - beta) • obs (T' + 1) := rfl
          rw [hM]
          module
        have hInner :
            (1 - beta) * inner ℝ (obs (T' + 1)) (adaGrad a (C (T' + 1)) (M (T' + 1))) =
              inner ℝ (M (T' + 2) - M (T' + 1)) (adaGrad a (C (T' + 1)) (M (T' + 1))) +
                (1 - beta) * inner ℝ (M (T' + 1)) (adaGrad a (C (T' + 1)) (M (T' + 1))) := by
          rw [← real_inner_smul_left, hRec, inner_add_left, real_inner_smul_left]
        have hSym :
            inner ℝ (M (T' + 2) - M (T' + 1)) (adaGrad a (C (T' + 1)) (M (T' + 1))) =
              inner ℝ (adaGrad a (C (T' + 1)) (M (T' + 1))) (M (T' + 2) - M (T' + 1)) :=
          real_inner_comm _ _
        have hBregDef :
            adaBreg a (C (T' + 1)) (M (T' + 2)) (M (T' + 1)) =
              adaPot a (C (T' + 1)) (M (T' + 2)) - adaPot a (C (T' + 1)) (M (T' + 1)) -
                inner ℝ (adaGrad a (C (T' + 1)) (M (T' + 1))) (M (T' + 2) - M (T' + 1)) := rfl
        rw [inner_smul_right]
        have hRearr :
            (1 - beta) * (-radius * inner ℝ (obs (T' + 1)) (adaGrad a (C (T' + 1)) (M (T' + 1)))) =
              -radius *
                ((1 - beta) * inner ℝ (obs (T' + 1)) (adaGrad a (C (T' + 1)) (M (T' + 1)))) := by
          ring
        rw [hRearr, hInner, hSym, hBregDef]
        ring
      rw [hLhsSplit, ih, hLastTerm, hBregSplit, hVarSplit]
      ring

private lemma mom_sum {d : ℕ} (beta : ℝ) (obs : ℕ → EuclideanSpace ℝ (Fin d)) :
    ∀ T : ℕ,
      adaMom beta obs T =
        (1 - beta) • ∑ s : Fin T, beta ^ (T - 1 - s.val) • obs s.val
  | 0 => by simp [adaMom]
  | T + 1 => by
      have ih := mom_sum beta obs T
      rw [adaMom, ih, Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero,
        one_smul]
      rw [smul_add, smul_comm beta (1 - beta), Finset.smul_sum]
      congr 1
      congr 1
      refine Finset.sum_congr rfl fun s _ ↦ ?_
      rw [smul_smul]
      have hExp : T - s.val = (T - 1 - s.val) + 1 := by omega
      rw [hExp, pow_succ']

private lemma geom_sum {beta : ℝ} (hBeta0 : 0 < beta) (hBeta1 : beta < 1) :
    ∀ T : ℕ,
      ∑ s : Fin T, beta ^ (T - 1 - s.val) = (1 - beta ^ T) / (1 - beta)
  | 0 => by simp
  | T + 1 => by
      have ih := geom_sum hBeta0 hBeta1 T
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero]
      have hPre :
          ∑ s : Fin T, beta ^ (T - s.val) = beta * ∑ s : Fin T, beta ^ (T - 1 - s.val) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun s _ ↦ ?_
        have hExp : T - s.val = (T - 1 - s.val) + 1 := by omega
        rw [hExp, pow_succ']
      rw [hPre, ih]
      have hNe : 1 - beta ≠ 0 := by linarith
      field_simp [hNe]
      ring

/-- Causal fold reconstructing `(M_t, C_t)` strictly from the reply prefix `hist : Fin t → ℝ^d × ℝ`
using the EMA gradient-norm recursion `C_{t+1} = β C_t + (1 - β) ‖obs_t‖`. -/
def adaFold {d : ℕ} (beta c0 : ℝ) :
    (t : ℕ) → (Fin t → EuclideanSpace ℝ (Fin d) × ℝ) → (EuclideanSpace ℝ (Fin d) × ℝ)
  | 0, _ => (0, c0)
  | t + 1, hist =>
      let prev := adaFold beta c0 t (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      let g := (hist ⟨t, Nat.lt_succ_self t⟩).1
      let mNext := beta • prev.1 + (1 - beta) • g
      let cNext := beta * prev.2 + (1 - beta) * ‖g‖
      (mNext, cNext)

/-- Causal adaptive hyperbolic GBPA action `(-radius) • ∇Φ_{L_H, C_t}(M_t)`. -/
def adaAct (pub : AdaPub) (t : ℕ) (hist : Fin t → EuclideanSpace ℝ (Fin pub.dim) × ℝ) :
    EuclideanSpace ℝ (Fin pub.dim) :=
  let st := adaFold pub.beta pub.initScale t hist
  (-pub.radius) • adaGrad pub.lipH st.2 st.1

/-- Fitting-free causal online learner for `adaSpec`, emitting both committed actions `acts` and
received per-round authentication receipts `tags` using only `AdaPub` and past oracle replies. -/
def adaAlg (pub : AdaPub) :
    Algorithm (EuclideanSpace ℝ (Fin pub.dim))
      (EuclideanSpace ℝ (Fin pub.dim) × ℝ)
      ((Fin pub.horizon → EuclideanSpace ℝ (Fin pub.dim)) × (Fin pub.horizon → ℝ)) where
  query t hist := adaAct pub t hist
  output T hist :=
    (fun s ↦
        if h : s.val ≤ T then
          adaAct pub s.val (fun i ↦ hist ⟨i.val, lt_of_lt_of_le i.isLt h⟩)
        else
          0,
      fun s ↦
        if h : s.val < T then (hist ⟨s.val, h⟩).2 else 0)

private lemma fold_eq {d : ℕ} (beta c0 : ℝ) (obs : ℕ → EuclideanSpace ℝ (Fin d))
    (tag : ℕ → ℝ) :
    ∀ t : ℕ,
      adaFold beta c0 t (fun i : Fin t ↦ (obs i.val, tag i.val)) =
        (adaMom beta obs t, adaScale beta c0 (fun k ↦ ‖obs k‖) t)
  | 0 => rfl
  | t + 1 => by
      have ih := fold_eq beta c0 obs tag t
      simp only [adaFold, ih]
      rfl

private lemma trace_le {Seed Query Reply Output : Type}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    ∀ (T k : ℕ) (hk : k ≤ T) (i : Fin k),
      trace o s a T ⟨i.val, lt_of_lt_of_le i.isLt hk⟩ = trace o s a k i
  | 0, 0, _, i => Fin.elim0 i
  | 0, _ + 1, hk, _ => (Nat.not_succ_le_zero _ hk).elim
  | T + 1, k, hk, i => by
      by_cases hEq : k = T + 1
      · subst hEq
        rfl
      · have hLe : k ≤ T := Nat.le_of_lt_succ (lt_of_le_of_ne hk hEq)
        have hStep := trace_prefix o s a T ⟨i.val, lt_of_lt_of_le i.isLt hLe⟩
        have ih := trace_le o s a T k hLe i
        exact hStep.trans ih

private lemma trace_apply {Seed Query Reply Output : Type}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    ∀ (T : ℕ) (i : Fin T),
      trace o s a T i = o.answer i.val s (queryAt o s a i.val)
  | 0, i => Fin.elim0 i
  | T + 1, i => by
      by_cases hi : i.val < T
      · have hPre := trace_prefix o s a T ⟨i.val, hi⟩
        have ih := trace_apply o s a T ⟨i.val, hi⟩
        exact hPre.trans ih
      · have hiLt := i.isLt
        have hiEq : i = ⟨T, Nat.lt_succ_self T⟩ := Fin.ext (by dsimp; omega)
        rw [hiEq]
        exact trace_last o s a T

/-- Direct certification that `adaAlg p` satisfies `adaSpec.succeeds` on every valid parameter
tuple and admissible `(inst, o)` within `adaBudget p = p.horizon` authenticated rounds. -/
theorem ada_succeeds (p : AdaPub) (hValid : adaSpec.valid p) (inst : AdaInst p)
    (o : Oracle Unit (adaSpec.Query p) (adaSpec.Reply p))
    (hAdm : adaSpec.admissible p inst o) :
    adaSpec.succeeds p inst (fun _ ↦ run o () (adaAlg p) (adaBudget p)) := by
  dsimp only [adaSpec] at hValid o hAdm ⊢
  rcases hValid with ⟨_, hBeta0, hBeta1, hRad, hLip, hDelta, hTrade, hC0, hBias0, hHor⟩
  set a := adaAlg p
  set T := adaBudget p
  set out := run o () a T
  set acts : Fin p.horizon → EuclideanSpace ℝ (Fin p.dim) := out.1
  set tags : Fin p.horizon → ℝ := out.2
  set obs : ℕ → EuclideanSpace ℝ (Fin p.dim) := fun t ↦
    if h : t < p.horizon then inst.grad t (acts ⟨t, h⟩) + inst.bias t else 0
  set tagFn : ℕ → ℝ := fun t ↦
    if h : t < p.horizon then inst.auth t (acts ⟨t, h⟩) else 0
  set M := adaMom p.beta obs
  set C := adaScale p.beta p.initScale (fun t ↦ ‖obs t‖)
  have hActsQuery : ∀ s : Fin p.horizon, acts s = queryAt o () a s.val := by
    intro s
    have hsLe : s.val ≤ T := by
      dsimp only [T, adaBudget]
      omega
    change (if h : s.val ≤ T then
        adaAct p s.val (fun i ↦ trace o () a T ⟨i.val, lt_of_lt_of_le i.isLt h⟩) else 0) =
      adaAct p s.val (trace o () a s.val)
    simp only [hsLe, ↓reduceDIte]
    congr 1
    funext i
    exact trace_le o () a T s.val hsLe i
  have hTraceEq : ∀ (k : ℕ) (hk : k ≤ T) (i : Fin k),
      trace o () a k i = (obs i.val, tagFn i.val) := by
    intro k hk i
    have hiLt : i.val < p.horizon := lt_of_lt_of_le i.isLt hk
    rw [trace_apply o () a k i, hAdm, ← hActsQuery ⟨i.val, hiLt⟩]
    simp only [obs, tagFn, hiLt, ↓reduceDIte]
  have hTagsOk : ∀ s : Fin p.horizon, tags s = inst.auth s.val (acts s) := by
    intro s
    change (if h : s.val < T then (trace o () a T ⟨s.val, h⟩).2 else 0) = _
    have hsLt : s.val < T := s.isLt
    simp only [hsLt, ↓reduceDIte]
    rw [hTraceEq T le_rfl ⟨s.val, hsLt⟩]
    simp only [tagFn, s.isLt, ↓reduceDIte]
  have hActsForm :
      ∀ s : Fin p.horizon, acts s = -p.radius • adaGrad p.lipH (C s.val) (M s.val) := by
    intro s
    have hsLe : s.val ≤ T := s.isLt.le
    rw [hActsQuery s]
    change adaAct p s.val (trace o () a s.val) = _
    have hFun : trace o () a s.val = fun i : Fin s.val ↦ (obs i.val, tagFn i.val) := by
      funext i
      exact hTraceEq s.val hsLe i
    rw [hFun, adaAct, fold_eq p.beta p.initScale obs tagFn s.val]
  have hCpos : ∀ t, 0 < C t := scale_pos hBeta0 hBeta1 hC0 (fun t ↦ norm_nonneg (obs t))
  have hFeas : ∀ s : Fin p.horizon, ‖acts s‖ ≤ p.radius := by
    intro s
    rw [hActsForm s, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos hRad]
    calc
      p.radius * ‖adaGrad p.lipH (C s.val) (M s.val)‖ ≤ p.radius * 1 :=
        mul_le_mul_of_nonneg_left (grad_norm hLip (hCpos s.val) (M s.val)) hRad.le
      _ = p.radius := mul_one _
  refine ⟨hTagsOk, hFeas, ?_⟩
  intro u hu
  obtain ⟨T', hHorEq⟩ := Nat.exists_eq_succ_of_ne_zero hHor.ne'
  have h1mb : 0 < 1 - p.beta := by linarith
  have hObsReg :
      ∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (obs s.val) (acts s - u) ≤
        (p.radius / (1 - p.beta)) *
          (C (p.horizon - 1) * p.deltaH +
            ∑ s : Fin p.horizon,
              p.beta ^ (p.horizon - 1 - s.val) *
                (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2) := by
    have hSplit :
        ∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (obs s.val) (acts s - u) =
          (∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (obs s.val) (acts s)) -
            inner ℝ (∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) • obs s.val) u := by
      rw [sum_inner, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun s _ ↦ ?_
      rw [inner_sub_right, real_inner_smul_left]
      ring
    have hComp :
        -(1 - p.beta) *
            inner ℝ (∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) • obs s.val) u ≤
          p.radius * ‖M p.horizon‖ := by
      have hMomEq : M p.horizon =
          (1 - p.beta) • ∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) • obs s.val :=
        mom_sum p.beta obs p.horizon
      have hNeg :
          -(1 - p.beta) *
              inner ℝ (∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) • obs s.val) u =
            inner ℝ (M p.horizon) (-u) := by
        rw [hMomEq, real_inner_smul_left, inner_neg_right]
        ring
      rw [hNeg]
      calc
        inner ℝ (M p.horizon) (-u) ≤ ‖M p.horizon‖ * ‖-u‖ := real_inner_le_norm _ _
        _ = ‖M p.horizon‖ * ‖u‖ := by rw [norm_neg]
        _ ≤ ‖M p.horizon‖ * p.radius := mul_le_mul_of_nonneg_left hu (norm_nonneg _)
        _ = p.radius * ‖M p.horizon‖ := mul_comm _ _
    have hGbpa := gbpa_decomp (beta := p.beta) (radius := p.radius) (a := p.lipH) obs C hCpos T'
    dsimp only at hGbpa
    have hVarNonpos :
        ∑ s : Fin T',
            p.beta ^ (T' - 1 - s.val) *
              (adaPot p.lipH (C (s.val + 1)) (M (s.val + 1)) -
                p.beta * adaPot p.lipH (C s.val) (M (s.val + 1)) -
                (1 - p.beta) * inner ℝ (M (s.val + 1))
                  (adaGrad p.lipH (C (s.val + 1)) (M (s.val + 1)))) ≤ 0 := by
      refine Finset.sum_nonpos fun s _ ↦ ?_
      refine mul_nonpos_of_nonneg_of_nonpos (pow_nonneg hBeta0.le _) ?_
      rw [pot_eq (hCpos (s.val + 1)), pot_eq (hCpos s.val), grad_inner (hCpos (s.val + 1))]
      have hV := var_scalar (hyp_conv hLip) (by simp [hypPot]) (fun x y _ _ ↦ hyp_subg hLip x y)
        hBeta0 (hCpos s.val) (hCpos (s.val + 1))
        (scale_cond hBeta1.le (fun t ↦ norm_nonneg (obs t)) s.val)
        (norm_nonneg (M (s.val + 1)))
      linarith
    have hGapLe : ‖M (T' + 1)‖ - adaPot p.lipH (C T') (M (T' + 1)) ≤ C T' * p.deltaH := by
      have hInv : 1 / p.lipH ≤ p.deltaH := (div_le_iff₀ hLip).mpr (by linarith)
      calc
        ‖M (T' + 1)‖ - adaPot p.lipH (C T') (M (T' + 1)) ≤ C T' / p.lipH :=
          pot_gap hLip (hCpos T') (M (T' + 1))
        _ = C T' * (1 / p.lipH) := by ring
        _ ≤ C T' * p.deltaH := mul_le_mul_of_nonneg_left hInv (hCpos T').le
    have hBregSum :
        ∑ s : Fin (T' + 1),
            p.beta ^ (T' - s.val) * adaBreg p.lipH (C s.val) (M (s.val + 1)) (M s.val) ≤
          ∑ s : Fin (T' + 1),
            p.beta ^ (T' - s.val) *
              (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 := by
      refine Finset.sum_le_sum fun s _ ↦ ?_
      have hB := breg_bound hLip (hCpos s.val) (M (s.val + 1)) (M s.val)
      have hMul := mul_le_mul_of_nonneg_left hB (pow_nonneg hBeta0.le (T' - s.val))
      linarith
    have hSumActsEq :
        ∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (obs s.val) (acts s) =
          ∑ s : Fin (T' + 1),
            p.beta ^ (T' - s.val) *
              inner ℝ (obs s.val) (-p.radius • adaGrad p.lipH (C s.val) (M s.val)) := by
      refine Finset.sum_equiv (finCongr hHorEq) (fun _ ↦ by simp) (fun s _ ↦ ?_)
      simp only [finCongr_apply, Fin.val_cast, hActsForm s]
      congr 2
      omega
    have hSumStabEq :
        ∑ s : Fin p.horizon,
            p.beta ^ (p.horizon - 1 - s.val) *
              (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 =
          ∑ s : Fin (T' + 1),
            p.beta ^ (T' - s.val) *
              (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 := by
      refine Finset.sum_equiv (finCongr hHorEq) (fun _ ↦ by simp) (fun s _ ↦ ?_)
      simp only [finCongr_apply, Fin.val_cast]
      congr 3
      omega
    have hScaledBound :
        (1 - p.beta) *
            (∑ s : Fin p.horizon,
              p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (obs s.val) (acts s - u)) ≤
          p.radius *
            (C (p.horizon - 1) * p.deltaH +
              ∑ s : Fin p.horizon,
                p.beta ^ (p.horizon - 1 - s.val) *
                  (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2) := by
      rw [hSplit, mul_sub, hSumActsEq, hGbpa, hSumStabEq]
      have hCT : C (p.horizon - 1) = C T' := congrArg C (by omega)
      have hMT : M p.horizon = M (T' + 1) := congrArg M hHorEq
      rw [hMT] at hComp
      rw [hCT]
      dsimp only [M] at hComp hGapLe hBregSum hVarNonpos ⊢
      nlinarith [hComp, hGapLe, hBregSum, hVarNonpos, hRad]
    rw [div_mul_eq_mul_div, le_div_iff₀ h1mb]
    linarith
  have hBiasSplit :
      adaRegret p.beta (fun s ↦ inst.grad s.val (acts s)) acts u =
        (∑ s : Fin p.horizon,
            p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (obs s.val) (acts s - u)) -
          ∑ s : Fin p.horizon,
            p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (inst.bias s.val) (acts s - u) := by
    simp only [adaRegret]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun s _ ↦ ?_
    have hObsS : obs s.val = inst.grad s.val (acts s) + inst.bias s.val := by
      simp only [obs, s.isLt, ↓reduceDIte]
    rw [hObsS, inner_add_left]
    ring
  have hBiasBound :
      -(∑ s : Fin p.horizon,
          p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (inst.bias s.val) (acts s - u)) ≤
        (p.radius / (1 - p.beta)) * (2 * p.biasTol) := by
    have hTerm : ∀ s : Fin p.horizon,
        -(p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (inst.bias s.val) (acts s - u)) ≤
          p.beta ^ (p.horizon - 1 - s.val) * (2 * p.radius * p.biasTol) := by
      intro s
      have hInner :
          -inner ℝ (inst.bias s.val) (acts s - u) ≤ 2 * p.radius * p.biasTol := by
        have hNeg : -inner ℝ (inst.bias s.val) (acts s - u) =
            inner ℝ (inst.bias s.val) (u - acts s) := by
          rw [← inner_neg_right]
          congr 1
          abel
        rw [hNeg]
        have hNormDiff : ‖u - acts s‖ ≤ 2 * p.radius := by
          calc
            ‖u - acts s‖ ≤ ‖u‖ + ‖acts s‖ := norm_sub_le u (acts s)
            _ ≤ p.radius + p.radius := add_le_add hu (hFeas s)
            _ = 2 * p.radius := by ring
        calc
          inner ℝ (inst.bias s.val) (u - acts s) ≤ ‖inst.bias s.val‖ * ‖u - acts s‖ :=
            real_inner_le_norm _ _
          _ ≤ p.biasTol * (2 * p.radius) :=
            mul_le_mul (inst.hBias s.val) hNormDiff (norm_nonneg _) hBias0
          _ = 2 * p.radius * p.biasTol := by ring
      have hMul := mul_le_mul_of_nonneg_left hInner (pow_nonneg hBeta0.le (p.horizon - 1 - s.val))
      linarith
    have hGeomLe :
        ∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) ≤ 1 / (1 - p.beta) := by
      rw [geom_sum hBeta0 hBeta1 p.horizon]
      exact div_le_div_of_nonneg_right (by linarith [pow_nonneg hBeta0.le p.horizon]) h1mb.le
    calc
      -(∑ s : Fin p.horizon,
          p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (inst.bias s.val) (acts s - u))
        = ∑ s : Fin p.horizon,
            -(p.beta ^ (p.horizon - 1 - s.val) * inner ℝ (inst.bias s.val) (acts s - u)) := by
          rw [← Finset.sum_neg_distrib]
      _ ≤ ∑ s : Fin p.horizon,
            p.beta ^ (p.horizon - 1 - s.val) * (2 * p.radius * p.biasTol) :=
          Finset.sum_le_sum fun s _ ↦ hTerm s
      _ = (∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val)) * (2 * p.radius * p.biasTol) := by
          rw [← Finset.sum_mul]
      _ ≤ (1 / (1 - p.beta)) * (2 * p.radius * p.biasTol) :=
          mul_le_mul_of_nonneg_right hGeomLe (by positivity)
      _ = (p.radius / (1 - p.beta)) * (2 * p.biasTol) := by ring
  change adaRegret p.beta (fun s ↦ inst.grad s.val (acts s)) acts u ≤ adaBound p obs
  simp only [adaBound]
  linarith [hBiasSplit, hObsReg, hBiasBound]

/-- Certified fitting-free adaptive upper bound on `adaSpec`: `adaAlg` achieves the full
time-varying adaptive GBPA regret bound under arbitrary adaptive nonsmooth gradients and `0-W^T`
bias `‖e_s‖ ≤ biasTol` within `adaBudget p = p.horizon` authenticated online rounds. -/
theorem adaUpper : UpperBound adaSpec adaBudget :=
  ⟨adaAlg, fun p hValid inst o hAdm ↦ ada_succeeds p hValid inst o hAdm⟩

/-- Sealed causality theorem: any algorithm succeeding across all admissible instances on `adaSpec`
MUST commit `(run o () a T).1 s = queryAt o () a s.val` at every round `s : Fin p.horizon`,
mathematically ruling out retroactive peeking at future gradients. -/
theorem causal_lock (p : AdaPub) (T : ℕ)
    (a : Algorithm (adaSpec.Query p) (adaSpec.Reply p) (adaSpec.Output p))
    (hAll : ∀ inst o, adaSpec.admissible p inst o →
      adaSpec.succeeds p inst (fun _ ↦ run o () a T))
    (inst : AdaInst p)
    (o : Oracle Unit (adaSpec.Query p) (adaSpec.Reply p))
    (hAdm : adaSpec.admissible p inst o)
    (s : Fin p.horizon) :
    (run o () a T).1 s = queryAt o () a s.val := by
  classical
  by_contra hNe
  let q : EuclideanSpace ℝ (Fin p.dim) := queryAt o () a s.val
  let inst' : AdaInst p :=
    { grad := inst.grad
      bias := inst.bias
      auth := fun t x ↦ if t = s.val ∧ x ≠ q then inst.auth t x + 1 else inst.auth t x
      hBias := inst.hBias }
  let o' : Oracle Unit (adaSpec.Query p) (adaSpec.Reply p) :=
    ⟨fun t _ x ↦ (inst'.grad t x + inst'.bias t, inst'.auth t x)⟩
  have hAdm' : adaSpec.admissible p inst' o' := fun _ _ _ ↦ rfl
  have hRunEq : run o () a T = run o' () a T := by
    refine run_congr o o' () a T fun t _ ↦ ?_
    have hO : o.answer t () (queryAt o () a t) =
        (inst.grad t (queryAt o () a t) + inst.bias t, inst.auth t (queryAt o () a t)) :=
      hAdm t () (queryAt o () a t)
    have hO' : o'.answer t () (queryAt o () a t) =
        (inst'.grad t (queryAt o () a t) + inst'.bias t, inst'.auth t (queryAt o () a t)) := rfl
    rw [hO, hO']
    dsimp only [inst']
    congr 1
    split_ifs with hC
    · exact (hC.2 (by rw [hC.1])).elim
    · rfl
  have hTag1 : (run o () a T).2 s = inst.auth s.val ((run o () a T).1 s) :=
    (hAll inst o hAdm).1 s
  have hTag2 : (run o' () a T).2 s = inst'.auth s.val ((run o' () a T).1 s) :=
    (hAll inst' o' hAdm').1 s
  rw [← hRunEq] at hTag2
  have hAuthDiff : inst'.auth s.val ((run o () a T).1 s) =
      inst.auth s.val ((run o () a T).1 s) + 1 := by
    dsimp only [inst']
    split_ifs with h
    · rfl
    · exact (h ⟨rfl, hNe⟩).elim
  linarith

/-- Certified exact minimax round-complexity tightness `TightBound adaSpec adaBudget adaBudget`:
every causal online learner requires at least `p.horizon` authenticated queries and `adaAlg`
achieves the full adaptive regret guarantee in exactly `p.horizon` queries. -/
theorem adaTight : TightBound adaSpec adaBudget adaBudget := by
  refine ⟨?_, adaUpper⟩
  intro make p hValid T hT
  dsimp only [adaSpec, adaBudget] at make p hValid hT ⊢
  have hBias0 : 0 ≤ p.biasTol := hValid.2.2.2.2.2.2.2.2.1
  let inst1 : AdaInst p := ⟨fun _ _ ↦ 0, fun _ ↦ 0, fun _ _ ↦ 0, fun _ ↦ by simpa using hBias0⟩
  let inst2 : AdaInst p :=
    ⟨fun _ _ ↦ 0, fun _ ↦ 0, fun t _ ↦ if t = T then 1 else 0, fun _ ↦ by simpa using hBias0⟩
  let o1 : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim) × ℝ) :=
    ⟨fun t _ x ↦ (inst1.grad t x + inst1.bias t, inst1.auth t x)⟩
  let o2 : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim) × ℝ) :=
    ⟨fun t _ x ↦ (inst2.grad t x + inst2.bias t, inst2.auth t x)⟩
  have hAdm1 : adaSpec.admissible p inst1 o1 := fun _ _ _ ↦ rfl
  have hAdm2 : adaSpec.admissible p inst2 o2 := fun _ _ _ ↦ rfl
  have hSame : run o1 () (make p) T = run o2 () (make p) T := by
    refine run_congr o1 o2 () (make p) T fun t ht ↦ ?_
    have hNe : t ≠ T := ht.ne
    simp [o1, o2, inst1, inst2, hNe]
  let sT : Fin p.horizon := ⟨T, hT⟩
  by_cases h0 : (run o1 () (make p) T).2 sT = 0
  · refine ⟨inst2, o2, hAdm2, fun hOk ↦ ?_⟩
    have hTag := hOk.1 sT
    rw [← hSame, h0] at hTag
    simp [inst2, sT] at hTag
  · refine ⟨inst1, o1, hAdm1, fun hOk ↦ ?_⟩
    have hTag := hOk.1 sT
    simp only [inst1] at hTag
    exact h0 hTag

/-! ### 5. Exact-Polar Nonsmooth Failure, Strict Separation & Regret Floor -/

/-- 1D alternating nonsmooth Lipschitz adversary `g_s = (-1)^s`. -/
def altGrad (s : ℕ) : ℝ :=
  (-1 : ℝ) ^ s

/-- Exact EMA momentum on `altGrad`: `M_0 = 0`, `M_{t+1} = β M_t + (1 - β) (-1)^t`. -/
def polarMom (beta : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => beta * polarMom beta t + (1 - beta) * altGrad t

/-- Exact-polar FTL scalar action `-D * sign(m)`. -/
def polarAct (radius m : ℝ) : ℝ :=
  if 0 < m then -radius else if m < 0 then radius else 0

private lemma polar_closed {beta : ℝ} (hBeta0 : 0 < beta) :
    ∀ t : ℕ, polarMom beta t =
      (1 - beta) * (-(-1 : ℝ) ^ t) * (1 - (-beta) ^ t) / (1 + beta)
  | 0 => by simp [polarMom]
  | t + 1 => by
      have ih := polar_closed hBeta0 t
      have hDen : 1 + beta ≠ 0 := by linarith
      simp only [polarMom, altGrad, ih]
      field_simp [hDen]
      have hPow1 : (-1 : ℝ) ^ (t + 1) = -(-1 : ℝ) ^ t := by rw [pow_succ]; ring
      have hPow2 : (-beta) ^ (t + 1) = -beta * (-beta) ^ t := by rw [pow_succ]; ring
      rw [hPow1, hPow2]
      ring

private lemma polar_sign {beta radius : ℝ} (hBeta0 : 0 < beta) (hBeta1 : beta < 1) (t : ℕ) :
    altGrad (t + 1) * polarAct radius (polarMom beta (t + 1)) = radius := by
  have hClosed := polar_closed hBeta0 (t + 1)
  have hAbsLt : |(-beta) ^ (t + 1)| < 1 := by
    rw [abs_pow, abs_neg, abs_of_pos hBeta0]
    exact pow_lt_one₀ hBeta0.le hBeta1 (Nat.succ_ne_zero t)
  have hFacPos : 0 < (1 - beta) * (1 - (-beta) ^ (t + 1)) / (1 + beta) := by
    have h1 : 0 < 1 - (-beta) ^ (t + 1) := by linarith [(abs_lt.mp hAbsLt).2]
    have h2 : 0 < 1 - beta := by linarith
    have h3 : 0 < 1 + beta := by linarith
    positivity
  have hEq : polarMom beta (t + 1) =
      (-(-1 : ℝ) ^ (t + 1)) * ((1 - beta) * (1 - (-beta) ^ (t + 1)) / (1 + beta)) := by
    rw [hClosed]
    ring
  rcases Nat.even_or_odd (t + 1) with ⟨k, hk⟩ | ⟨k, hk⟩
  · have hPow : (-1 : ℝ) ^ (t + 1) = 1 := by
      rw [hk, ← two_mul, pow_mul]
      norm_num
    have hNeg : polarMom beta (t + 1) < 0 := by
      rw [hEq, hPow]
      linarith
    have hNotPos : ¬ (0 < polarMom beta (t + 1)) := by linarith
    simp only [altGrad, polarAct, hPow, hNotPos, hNeg, ↓reduceIte, one_mul]
  · have hPow : (-1 : ℝ) ^ (t + 1) = -1 := by
      rw [hk, pow_succ, pow_mul]
      norm_num
    have hPos : 0 < polarMom beta (t + 1) := by
      rw [hEq, hPow]
      linarith
    simp only [altGrad, polarAct, hPow, hPos, ↓reduceIte]
    ring

/-- Exact-polar nonsmooth failure: on the 1D Lipschitz alternating adversary `g_s = (-1)^s`,
exact-polar FTL `X_s = -D * sign(M_s)` incurs exact discounted regret
`D (1 - β^{T-1}) / (1 - β)` (non-vanishing average regret `(1 - β) DReg_T → D` as `T → ∞`),
proving finite smoothing is strictly necessary. -/
theorem polar_fails {beta radius : ℝ} (hBeta0 : 0 < beta) (hBeta1 : beta < 1)
    (hRad : 0 < radius) {T : ℕ} (hT : 0 < T) :
    let e0 : EuclideanSpace ℝ (Fin 1) := EuclideanSpace.single 0 1
    let gSeq : Fin T → EuclideanSpace ℝ (Fin 1) := fun s ↦ altGrad s.val • e0
    let xSeq : Fin T → EuclideanSpace ℝ (Fin 1) :=
      fun s ↦ polarAct radius (polarMom beta s.val) • e0
    adaRegret beta gSeq xSeq 0 = radius * (1 - beta ^ (T - 1)) / (1 - beta) ∧
      (2 ≤ T → radius ≤ adaRegret beta gSeq xSeq 0) := by
  intro e0 gSeq xSeq
  obtain ⟨T', rfl⟩ := Nat.exists_eq_succ_of_ne_zero hT.ne'
  have he0 : inner ℝ e0 e0 = 1 := by
    rw [real_inner_self_eq_norm_sq]
    simp [e0]
  have hRegEq :
      adaRegret beta gSeq xSeq 0 = radius * (1 - beta ^ T') / (1 - beta) := by
    simp only [adaRegret, gSeq, xSeq, sub_zero, inner_smul_left, inner_smul_right, conj_trivial,
      he0, mul_one]
    rw [Fin.sum_univ_succ]
    have hZero : polarAct radius (polarMom beta 0) = 0 := by simp [polarMom, polarAct]
    simp only [Fin.val_zero, hZero, zero_mul, mul_zero, zero_add, Fin.val_succ, Nat.succ_sub_one]
    have hTail :
        ∑ i : Fin T',
            beta ^ (T' - (i.val + 1)) *
              (polarAct radius (polarMom beta (i.val + 1)) * altGrad (i.val + 1)) =
          (∑ i : Fin T', beta ^ (T' - 1 - i.val)) * radius := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [mul_comm (polarAct radius (polarMom beta (i.val + 1))) (altGrad (i.val + 1)),
        polar_sign hBeta0 hBeta1 i.val]
      have hSub : T' - (i.val + 1) = T' - 1 - i.val := by omega
      rw [hSub]
    rw [hTail, geom_sum hBeta0 hBeta1 T']
    ring
  refine ⟨hRegEq, ?_⟩
  intro hGe2
  rw [hRegEq]
  have hT'pos : 0 < T' := by omega
  have hPowLe : beta ^ T' ≤ beta := by
    calc
      beta ^ T' ≤ beta ^ 1 := pow_le_pow_of_le_one hBeta0.le hBeta1.le hT'pos
      _ = beta := pow_one beta
  have h1mb : 0 < 1 - beta := by linarith
  have hFrac : 1 ≤ (1 - beta ^ T') / (1 - beta) := (one_le_div h1mb).mpr (by linarith)
  calc
    radius = radius * 1 := (mul_one radius).symm
    _ ≤ radius * ((1 - beta ^ T') / (1 - beta)) := mul_le_mul_of_nonneg_left hFrac hRad.le
    _ = radius * (1 - beta ^ T') / (1 - beta) := by ring

private lemma const_scale {H : ℕ} (beta c0 : ℝ) (gnorms : ℕ → ℝ)
    (hNorm : ∀ t < H, gnorms t = c0) :
    ∀ t ≤ H, adaScale beta c0 gnorms t = c0
  | 0, _ => rfl
  | t + 1, ht => by
      have ih := const_scale beta c0 gnorms hNorm t (Nat.le_of_succ_le ht)
      rw [adaScale, ih, hNorm t (Nat.lt_of_succ_le ht)]
      ring

/-- Strict separation on the exact 1D alternating nonsmooth adversary `altGrad s = (-1)^s`:
with the EMA gradient-norm scale (`c_0 = 1`, tracking `‖obs_t‖ = 1` with zero collapse) and
balanced smoothing `lipH = 1 / √(1 - β)`, `adaAlg` achieves `adaRegret ≤ 3 D / √(1 - β)` against
every comparator `‖u‖ ≤ D`, strictly beating exact-polar FTL's `D (1 - β^{T-1}) / (1 - β)`
whenever `3 √(1 - β) < 1 - β^{T-1}`. -/
theorem beat_polar {beta radius : ℝ} (hBeta0 : 0 < beta) (hBeta1 : beta < 1)
    (hRad : 0 < radius) {T : ℕ} (hT : 0 < T) :
    let e0 : EuclideanSpace ℝ (Fin 1) := EuclideanSpace.single 0 1
    let gSeq : Fin T → EuclideanSpace ℝ (Fin 1) := fun s ↦ altGrad s.val • e0
    let xPol : Fin T → EuclideanSpace ℝ (Fin 1) :=
      fun s ↦ polarAct radius (polarMom beta s.val) • e0
    let p : AdaPub :=
      { dim := 1
        beta := beta
        radius := radius
        lipH := 1 / Real.sqrt (1 - beta)
        deltaH := Real.sqrt (1 - beta)
        initScale := 1
        biasTol := 0
        horizon := T }
    let inst : AdaInst p :=
      ⟨fun s _ ↦ altGrad s • e0, fun _ ↦ 0, fun _ _ ↦ 0, fun _ ↦ by simp [p]⟩
    let o : Oracle Unit (adaSpec.Query p) (adaSpec.Reply p) :=
      ⟨fun t _ x ↦ (inst.grad t x + inst.bias t, inst.auth t x)⟩
    let xAda : Fin T → EuclideanSpace ℝ (Fin 1) := (run o () (adaAlg p) (adaBudget p)).1
    adaSpec.valid p ∧
      (∀ u : EuclideanSpace ℝ (Fin 1), ‖u‖ ≤ radius →
        adaRegret beta gSeq xAda u ≤ 3 * radius / Real.sqrt (1 - beta)) ∧
      (3 * Real.sqrt (1 - beta) < 1 - beta ^ (T - 1) →
        ∀ u : EuclideanSpace ℝ (Fin 1), ‖u‖ ≤ radius →
          adaRegret beta gSeq xAda u < adaRegret beta gSeq xPol 0) := by
  intro e0 gSeq xPol p inst o xAda
  have h1mb : 0 < 1 - beta := by linarith
  have hSqPos : 0 < Real.sqrt (1 - beta) := Real.sqrt_pos.mpr h1mb
  have hSqSq : Real.sqrt (1 - beta) ^ 2 = 1 - beta := Real.sq_sqrt h1mb.le
  have hValid : adaSpec.valid p := by
    refine ⟨Nat.zero_lt_one, hBeta0, hBeta1, hRad, div_pos one_pos hSqPos, hSqPos, ?_,
      one_pos, le_rfl, hT⟩
    have hEq : 1 / Real.sqrt (1 - beta) * Real.sqrt (1 - beta) = 1 :=
      div_mul_cancel₀ 1 hSqPos.ne'
    linarith
  have hAdm : adaSpec.admissible p inst o := fun _ _ _ ↦ rfl
  have hSucc := ada_succeeds p hValid inst o hAdm
  have hUpper : ∀ u : EuclideanSpace ℝ (Fin 1), ‖u‖ ≤ radius →
      adaRegret beta gSeq xAda u ≤ 3 * radius / Real.sqrt (1 - beta) := by
    intro u hu
    have hReg0 := hSucc.2.2 u hu
    set obs : ℕ → EuclideanSpace ℝ (Fin 1) := fun t ↦
      if t < T then altGrad t • e0 else 0
    have hObsEq :
        (fun t ↦ if h : t < p.horizon then
            inst.grad t (xAda ⟨t, h⟩) + inst.bias t else 0) = obs := by
      funext t
      simp [obs, inst, p]
    have hReg : adaRegret beta gSeq xAda u ≤ adaBound p obs := by
      change adaRegret beta gSeq xAda u ≤
        adaBound p (fun t ↦
          if h : t < p.horizon then inst.grad t (xAda ⟨t, h⟩) + inst.bias t else 0) at hReg0
      rwa [hObsEq] at hReg0
    have he0Norm : ‖e0‖ = 1 := by simp [e0]
    have hObsNorm : ∀ t < T, ‖obs t‖ = 1 := by
      intro t ht
      simp only [obs, ht, ↓reduceIte, altGrad, norm_smul, Real.norm_eq_abs, abs_pow, abs_neg,
        abs_one, one_pow, he0Norm, mul_one]
    have hScale1 : ∀ t ≤ T, adaScale beta 1 (fun s ↦ ‖obs s‖) t = 1 :=
      const_scale beta 1 (fun s ↦ ‖obs s‖) hObsNorm
    set M := adaMom beta obs
    set C := adaScale beta 1 (fun s ↦ ‖obs s‖)
    have hStepNorm : ∀ s < T, ‖M (s + 1) - M s‖ ^ 2 ≤ 4 * (1 - beta) ^ 2 := by
      intro s hs
      have hDiffEq : M (s + 1) - M s = (1 - beta) • (obs s - M s) := by
        have hM : M (s + 1) = beta • M s + (1 - beta) • obs s := rfl
        rw [hM]
        module
      have hMle1 : ‖M s‖ ≤ 1 := by
        have hDom : ‖M s‖ ≤ C s :=
          scale_dom (obs := obs) (c0 := 1) hBeta0.le hBeta1.le zero_le_one s
        rwa [hScale1 s hs.le] at hDom
      have hSubLe : ‖obs s - M s‖ ≤ 2 := by
        calc
          ‖obs s - M s‖ ≤ ‖obs s‖ + ‖M s‖ := norm_sub_le _ _
          _ ≤ 1 + 1 := add_le_add (hObsNorm s hs).le hMle1
          _ = 2 := by norm_num
      have hNormLe : ‖M (s + 1) - M s‖ ≤ 2 * (1 - beta) := by
        rw [hDiffEq, norm_smul, Real.norm_of_nonneg h1mb.le]
        nlinarith
      calc
        ‖M (s + 1) - M s‖ ^ 2 ≤ (2 * (1 - beta)) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hNormLe 2
        _ = 4 * (1 - beta) ^ 2 := by ring
    have hStabLe :
        ∑ s : Fin T,
            beta ^ (T - 1 - s.val) *
              ((1 / Real.sqrt (1 - beta)) / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 ≤
          2 * Real.sqrt (1 - beta) := by
      have hTermLe : ∀ s : Fin T,
          beta ^ (T - 1 - s.val) *
              ((1 / Real.sqrt (1 - beta)) / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 ≤
            beta ^ (T - 1 - s.val) * (2 * (1 - beta) ^ 2 / Real.sqrt (1 - beta)) := by
        intro s
        rw [hScale1 s.val s.isLt.le]
        have hStep := hStepNorm s.val s.isLt
        have hCoeff : 0 ≤ beta ^ (T - 1 - s.val) * ((1 / Real.sqrt (1 - beta)) / (2 * 1)) := by
          positivity
        have hMul := mul_le_mul_of_nonneg_left hStep hCoeff
        have hEq :
            beta ^ (T - 1 - s.val) * ((1 / Real.sqrt (1 - beta)) / (2 * 1)) * (4 * (1 - beta) ^ 2) =
              beta ^ (T - 1 - s.val) * (2 * (1 - beta) ^ 2 / Real.sqrt (1 - beta)) := by
          field_simp [hSqPos.ne']
          ring
        linarith
      have hGeomLe : ∑ s : Fin T, beta ^ (T - 1 - s.val) ≤ 1 / (1 - beta) := by
        rw [geom_sum hBeta0 hBeta1 T]
        exact div_le_div_of_nonneg_right (by linarith [pow_nonneg hBeta0.le T]) h1mb.le
      calc
        ∑ s : Fin T,
            beta ^ (T - 1 - s.val) *
              ((1 / Real.sqrt (1 - beta)) / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2
          ≤ ∑ s : Fin T,
              beta ^ (T - 1 - s.val) * (2 * (1 - beta) ^ 2 / Real.sqrt (1 - beta)) :=
            Finset.sum_le_sum fun s _ ↦ hTermLe s
        _ = (∑ s : Fin T, beta ^ (T - 1 - s.val)) *
              (2 * (1 - beta) ^ 2 / Real.sqrt (1 - beta)) := by
            rw [← Finset.sum_mul]
        _ ≤ (1 / (1 - beta)) * (2 * (1 - beta) ^ 2 / Real.sqrt (1 - beta)) :=
            mul_le_mul_of_nonneg_right hGeomLe (by positivity)
        _ = 2 * Real.sqrt (1 - beta) := by
            field_simp [h1mb.ne', hSqPos.ne']
            nlinarith [hSqSq]
    have hBoundLe : adaBound p obs ≤ 3 * radius / Real.sqrt (1 - beta) := by
      simp only [adaBound, p, mul_zero, add_zero]
      have hCtop : C (T - 1) = 1 := hScale1 (T - 1) (Nat.sub_le T 1)
      have hInner :
          C (T - 1) * Real.sqrt (1 - beta) +
              ∑ s : Fin T,
                beta ^ (T - 1 - s.val) *
                  ((1 / Real.sqrt (1 - beta)) / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 ≤
            3 * Real.sqrt (1 - beta) := by
        rw [hCtop, one_mul]
        linarith [hStabLe]
      have hMul := mul_le_mul_of_nonneg_left hInner (div_nonneg hRad.le h1mb.le)
      have hEq : (radius / (1 - beta)) * (3 * Real.sqrt (1 - beta)) =
          3 * radius / Real.sqrt (1 - beta) := by
        field_simp [h1mb.ne', hSqPos.ne']
        nlinarith [hSqSq]
      linarith
    exact le_trans hReg hBoundLe
  refine ⟨hValid, hUpper, ?_⟩
  intro hGap u hu
  have hPol := (polar_fails hBeta0 hBeta1 hRad hT).1
  have hAda := hUpper u hu
  have hStrict :
      3 * radius / Real.sqrt (1 - beta) < radius * (1 - beta ^ (T - 1)) / (1 - beta) := by
    have hEq : 3 * radius / Real.sqrt (1 - beta) =
        (radius / (1 - beta)) * (3 * Real.sqrt (1 - beta)) := by
      field_simp [h1mb.ne', hSqPos.ne']
      nlinarith [hSqSq]
    have hEq2 : radius * (1 - beta ^ (T - 1)) / (1 - beta) =
        (radius / (1 - beta)) * (1 - beta ^ (T - 1)) := by ring
    rw [hEq, hEq2]
    exact mul_lt_mul_of_pos_left hGap (div_pos hRad h1mb)
  linarith

/-- Concrete quantitative separation witness (`β = 15/16`, `D = 1`, `T = 25`): `adaAlg` achieves
discounted regret `≤ 12` against every comparator `‖u‖ ≤ 1` on `altGrad`, strictly below
exact-polar FTL's discounted regret `> 12` against `u = 0`. -/
theorem beat_witness :
    let beta : ℝ := 15 / 16
    let e0 : EuclideanSpace ℝ (Fin 1) := EuclideanSpace.single 0 1
    let gSeq : Fin 25 → EuclideanSpace ℝ (Fin 1) := fun s ↦ altGrad s.val • e0
    let xPol : Fin 25 → EuclideanSpace ℝ (Fin 1) :=
      fun s ↦ polarAct 1 (polarMom beta s.val) • e0
    let p : AdaPub :=
      { dim := 1
        beta := beta
        radius := 1
        lipH := 1 / Real.sqrt (1 - beta)
        deltaH := Real.sqrt (1 - beta)
        initScale := 1
        biasTol := 0
        horizon := 25 }
    let inst : AdaInst p :=
      ⟨fun s _ ↦ altGrad s • e0, fun _ ↦ 0, fun _ _ ↦ 0, fun _ ↦ by simp [p]⟩
    let o : Oracle Unit (adaSpec.Query p) (adaSpec.Reply p) :=
      ⟨fun t _ x ↦ (inst.grad t x + inst.bias t, inst.auth t x)⟩
    let xAda : Fin 25 → EuclideanSpace ℝ (Fin 1) := (run o () (adaAlg p) (adaBudget p)).1
    ∀ u : EuclideanSpace ℝ (Fin 1), ‖u‖ ≤ 1 →
      adaRegret beta gSeq xAda u ≤ 12 ∧ 12 < adaRegret beta gSeq xPol 0 := by
  intro beta e0 gSeq xPol p inst o xAda u hu
  have hB0 : (0 : ℝ) < beta := by norm_num [beta]
  have hB1 : beta < 1 := by norm_num [beta]
  have hSqrt : Real.sqrt (1 - beta) = 1 / 4 := by
    have h1 : (1 : ℝ) - beta = (1 / 4 : ℝ) ^ 2 := by norm_num [beta]
    rw [h1, Real.sqrt_sq (by norm_num)]
  have hSep := beat_polar hB0 hB1 zero_lt_one (T := 25) (by norm_num)
  have hAda : adaRegret beta gSeq xAda u ≤ 3 * 1 / Real.sqrt (1 - beta) := hSep.2.1 u hu
  have hRhs12 : 3 * 1 / Real.sqrt (1 - beta) = 12 := by
    rw [hSqrt]
    norm_num
  have hPol := (polar_fails hB0 hB1 zero_lt_one (T := 25) (by norm_num)).1
  have hAda12 : adaRegret beta gSeq xAda u ≤ 12 := by linarith
  have hPol12 : 12 < adaRegret beta gSeq xPol 0 := by
    rw [hPol]
    norm_num [beta]
  exact ⟨hAda12, hPol12⟩

private lemma const_mom {d H : ℕ} (beta : ℝ) (g : EuclideanSpace ℝ (Fin d))
    (obs : ℕ → EuclideanSpace ℝ (Fin d)) (hObs : ∀ t < H, obs t = g) :
    ∀ t ≤ H, adaMom beta obs t = (1 - beta ^ t) • g
  | 0, _ => by simp [adaMom]
  | t + 1, ht => by
      have ih := const_mom beta g obs hObs t (Nat.le_of_succ_le ht)
      rw [adaMom, ih, hObs t (Nat.lt_of_succ_le ht), smul_smul, ← add_smul]
      congr 1
      rw [pow_succ']
      ring

/-- Regret-only zero-query impossibility: even if the `auth` receipt check is omitted entirely,
no fixed (zero-query) action sequence `acts` can satisfy `adaRegret ≤ adaBound` on both constant
adversaries `±a • e_0` whenever `adaFloor p = 1`. -/
theorem regret_floor (p : AdaPub) (hValid : adaSpec.valid p) (hFloor : adaFloor p = 1)
    (acts : Fin p.horizon → EuclideanSpace ℝ (Fin p.dim)) :
    let a := max p.initScale (8 * p.biasTol + 1)
    let e0 : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hValid.1⟩ 1
    ∃ sig : ℝ, (sig = 1 ∨ sig = -1) ∧
      let g : EuclideanSpace ℝ (Fin p.dim) := (sig * a) • e0
      let obs : ℕ → EuclideanSpace ℝ (Fin p.dim) := fun t ↦ if t < p.horizon then g else 0
      ∃ u : EuclideanSpace ℝ (Fin p.dim), ‖u‖ ≤ p.radius ∧
        adaBound p obs < adaRegret p.beta (fun _ ↦ g) acts u := by
  intro a e0
  have hCond :
      p.deltaH + p.beta ^ p.horizon + (p.lipH / 2) * p.beta ^ p.horizon +
          p.beta ^ (p.horizon - 1) * (p.lipH * (1 - p.beta) ^ 2 / (2 * p.initScale)) * a +
          2 * p.biasTol / a < 1 := by
    by_contra hGe
    simp [adaFloor, a, hGe] at hFloor
  rcases hValid with ⟨hDim, hBeta0, hBeta1, hRad, hLip, hDelta, _, hC0, hBias0, hHor⟩
  have haGeC0 : p.initScale ≤ a := le_max_left _ _
  have haPos : 0 < a := lt_of_lt_of_le hC0 haGeC0
  have h1mb : 0 < 1 - p.beta := by linarith
  have he0Norm : ‖e0‖ = 1 := by simp [e0]
  have he0Inner : inner ℝ e0 e0 = 1 := by
    rw [real_inner_self_eq_norm_sq, he0Norm, one_pow]
  set S : ℝ := ∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val) * inner ℝ e0 (acts s)
  have hFail : ∀ (sig : ℝ) (hSigAbs : |sig| = 1) (hSigS : 0 ≤ sig * S),
      let g : EuclideanSpace ℝ (Fin p.dim) := (sig * a) • e0
      let obs : ℕ → EuclideanSpace ℝ (Fin p.dim) := fun t ↦ if t < p.horizon then g else 0
      ∃ u : EuclideanSpace ℝ (Fin p.dim), ‖u‖ ≤ p.radius ∧
        adaBound p obs < adaRegret p.beta (fun _ ↦ g) acts u := by
    intro sig hSigAbs hSigS g obs
    refine ⟨(-sig * p.radius) • e0, ?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_neg, hSigAbs, one_mul,
        abs_of_pos hRad, he0Norm, mul_one]
    · have hgNorm : ‖g‖ = a := by
        simp only [g, norm_smul, Real.norm_eq_abs, abs_mul, hSigAbs, one_mul,
          abs_of_pos haPos, he0Norm, mul_one]
      have hSigSq : sig ^ 2 = 1 := by
        rw [← sq_abs, hSigAbs, one_pow]
      have hRegLower :
          (p.radius / (1 - p.beta)) * (a * (1 - p.beta ^ p.horizon)) ≤
            adaRegret p.beta (fun _ ↦ g) acts ((-sig * p.radius) • e0) := by
        have hEq :
            adaRegret p.beta (fun _ ↦ g) acts ((-sig * p.radius) • e0) =
              a * (sig * S) +
                p.radius * a * (∑ s : Fin p.horizon, p.beta ^ (p.horizon - 1 - s.val)) := by
          simp only [adaRegret, g, S, Finset.mul_sum]
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun s _ ↦ ?_
          rw [inner_sub_right, real_inner_smul_left, real_inner_smul_left,
            real_inner_smul_right, he0Inner]
          have hStep : sig * a * (-sig * p.radius * 1) = -(sig ^ 2 * (p.radius * a)) := by ring
          rw [hStep, hSigSq]
          ring
        rw [hEq, geom_sum hBeta0 hBeta1 p.horizon]
        have hNonneg : 0 ≤ a * (sig * S) := mul_nonneg haPos.le hSigS
        have hRhs :
            p.radius * a * ((1 - p.beta ^ p.horizon) / (1 - p.beta)) =
              (p.radius / (1 - p.beta)) * (a * (1 - p.beta ^ p.horizon)) := by ring
        linarith
      have hMomEq : ∀ t ≤ p.horizon, adaMom p.beta obs t = (1 - p.beta ^ t) • g :=
        const_mom p.beta g obs (fun t ht ↦ by simp [obs, ht])
      set M := adaMom p.beta obs
      set C := adaScale p.beta p.initScale (fun t ↦ ‖obs t‖)
      have hObsNorm : ∀ t < p.horizon, ‖obs t‖ = a := by
        intro t ht
        simp [obs, ht, hgNorm]
      have hDiffNorm : ∀ s < p.horizon, ‖M (s + 1) - M s‖ = (1 - p.beta) * p.beta ^ s * a := by
        intro s hs
        rw [hMomEq (s + 1) (Nat.succ_le_of_lt hs), hMomEq s hs.le, ← sub_smul,
          norm_smul, hgNorm]
        have hCoeff : (1 - p.beta ^ (s + 1)) - (1 - p.beta ^ s) = (1 - p.beta) * p.beta ^ s := by
          rw [pow_succ']
          ring
        rw [hCoeff, Real.norm_of_nonneg (mul_nonneg h1mb.le (pow_nonneg hBeta0.le s))]
      have hScaleTop : C (p.horizon - 1) ≤ a := by
        have hB := scale_bound (beta := p.beta) (c0 := p.initScale) (G := a)
          (gnorms := fun t ↦ ‖obs t‖) hBeta0.le hBeta1.le (p.horizon - 1)
          (fun s hs ↦ by
            have hsLt : s < p.horizon := by omega
            exact (hObsNorm s hsLt).le)
        rwa [max_eq_right haGeC0] at hB
      obtain ⟨H', hHorEq⟩ := Nat.exists_eq_succ_of_ne_zero hHor.ne'
      have hStabBound :
          ∑ s : Fin p.horizon,
              p.beta ^ (p.horizon - 1 - s.val) *
                (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 ≤
            a * ((p.lipH / 2) * p.beta ^ p.horizon +
              p.beta ^ (p.horizon - 1) * (p.lipH * (1 - p.beta) ^ 2 / (2 * p.initScale)) * a) := by
        have hSplit :
            ∑ s : Fin p.horizon,
                p.beta ^ (p.horizon - 1 - s.val) *
                  (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 =
              p.beta ^ (p.horizon - 1) * (p.lipH / (2 * p.initScale)) * ((1 - p.beta) * a) ^ 2 +
                ∑ k : Fin H',
                  p.beta ^ (H' - (k.val + 1)) *
                    (p.lipH / (2 * C (k.val + 1))) *
                      ((1 - p.beta) * p.beta ^ (k.val + 1) * a) ^ 2 := by
          have hCopy :
              ∑ s : Fin p.horizon,
                  p.beta ^ (p.horizon - 1 - s.val) *
                    (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 =
                ∑ s : Fin (H' + 1),
                  p.beta ^ (H' - s.val) *
                    (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2 := by
            refine Finset.sum_equiv (finCongr hHorEq) (fun _ ↦ by simp) (fun s _ ↦ ?_)
            simp only [finCongr_apply, Fin.val_cast]
            congr 3
            omega
          rw [hCopy, Fin.sum_univ_succ]
          congr 1
          · have hD0 := hDiffNorm 0 hHor
            simp only [Fin.val_zero, Nat.sub_zero, pow_zero, mul_one] at hD0 ⊢
            have hH' : H' = p.horizon - 1 := by omega
            rw [hH', hD0]
            rfl
          · refine Finset.sum_congr rfl fun k _ ↦ ?_
            have hkLt : k.val + 1 < p.horizon := by omega
            simp only [Fin.val_succ, hDiffNorm (k.val + 1) hkLt]
        rw [hSplit]
        have hTailTerm : ∀ k : Fin H',
            p.beta ^ (H' - (k.val + 1)) *
                (p.lipH / (2 * C (k.val + 1))) *
                  ((1 - p.beta) * p.beta ^ (k.val + 1) * a) ^ 2 ≤
              p.beta ^ k.val * (a * (p.lipH / 2) * (1 - p.beta) * p.beta ^ p.horizon) := by
          intro k
          have hkLt : k.val < p.horizon := by omega
          have hCLo : (1 - p.beta) * a ≤ C (k.val + 1) := by
            have hCkPos : 0 < C k.val :=
              scale_pos hBeta0 hBeta1 hC0 (fun t ↦ norm_nonneg (obs t)) k.val
            have hRec : C (k.val + 1) = p.beta * C k.val + (1 - p.beta) * ‖obs k.val‖ := rfl
            rw [hRec, hObsNorm k.val hkLt]
            nlinarith [mul_pos hBeta0 hCkPos]
          have hDivLe : p.lipH / (2 * C (k.val + 1)) ≤ p.lipH / (2 * ((1 - p.beta) * a)) :=
            div_le_div_of_nonneg_left hLip.le (by positivity) (by linarith)
          have hStep :=
            mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left hDivLe (pow_nonneg hBeta0.le (H' - (k.val + 1))))
              (sq_nonneg ((1 - p.beta) * p.beta ^ (k.val + 1) * a))
          have hPowEq :
              p.beta ^ (H' - (k.val + 1)) * (p.beta ^ (k.val + 1)) ^ 2 =
                p.beta ^ k.val * p.beta ^ p.horizon := by
            rw [← pow_mul, ← pow_add, ← pow_add]
            congr 1
            omega
          have hRhsEq :
              p.beta ^ (H' - (k.val + 1)) *
                  (p.lipH / (2 * ((1 - p.beta) * a))) *
                    ((1 - p.beta) * p.beta ^ (k.val + 1) * a) ^ 2 =
                p.beta ^ k.val * (a * (p.lipH / 2) * (1 - p.beta) * p.beta ^ p.horizon) := by
            have hRearr :
                p.beta ^ (H' - (k.val + 1)) *
                    (p.lipH / (2 * ((1 - p.beta) * a))) *
                      ((1 - p.beta) * p.beta ^ (k.val + 1) * a) ^ 2 =
                  (p.beta ^ (H' - (k.val + 1)) * (p.beta ^ (k.val + 1)) ^ 2) *
                    (p.lipH / (2 * ((1 - p.beta) * a)) * ((1 - p.beta) ^ 2 * a ^ 2)) := by ring
            rw [hRearr, hPowEq]
            field_simp [h1mb.ne', haPos.ne']
          linarith
        have hTailSum :
            ∑ k : Fin H',
                p.beta ^ (H' - (k.val + 1)) *
                  (p.lipH / (2 * C (k.val + 1))) *
                    ((1 - p.beta) * p.beta ^ (k.val + 1) * a) ^ 2 ≤
              a * ((p.lipH / 2) * p.beta ^ p.horizon) := by
          have hGeomK : ∑ k : Fin H', p.beta ^ k.val ≤ 1 / (1 - p.beta) := by
            have hRev : ∑ k : Fin H', p.beta ^ k.val = ∑ k : Fin H', p.beta ^ (H' - 1 - k.val) := by
              refine Finset.sum_equiv (Fin.revPerm) (fun _ ↦ by simp) (fun k _ ↦ ?_)
              simp only [Fin.revPerm_apply, Fin.val_rev]
              congr 1
              omega
            rw [hRev, geom_sum hBeta0 hBeta1 H']
            exact div_le_div_of_nonneg_right (by linarith [pow_nonneg hBeta0.le H']) h1mb.le
          calc
            ∑ k : Fin H',
                p.beta ^ (H' - (k.val + 1)) *
                  (p.lipH / (2 * C (k.val + 1))) *
                    ((1 - p.beta) * p.beta ^ (k.val + 1) * a) ^ 2
              ≤ ∑ k : Fin H',
                  p.beta ^ k.val * (a * (p.lipH / 2) * (1 - p.beta) * p.beta ^ p.horizon) :=
                Finset.sum_le_sum fun k _ ↦ hTailTerm k
            _ = (∑ k : Fin H', p.beta ^ k.val) *
                  (a * (p.lipH / 2) * (1 - p.beta) * p.beta ^ p.horizon) := by
                rw [← Finset.sum_mul]
            _ ≤ (1 / (1 - p.beta)) * (a * (p.lipH / 2) * (1 - p.beta) * p.beta ^ p.horizon) :=
                mul_le_mul_of_nonneg_right hGeomK (by positivity)
            _ = a * ((p.lipH / 2) * p.beta ^ p.horizon) := by
                field_simp [h1mb.ne']
        have hHeadEq :
            p.beta ^ (p.horizon - 1) * (p.lipH / (2 * p.initScale)) * ((1 - p.beta) * a) ^ 2 =
              a * (p.beta ^ (p.horizon - 1) *
                (p.lipH * (1 - p.beta) ^ 2 / (2 * p.initScale)) * a) := by
          field_simp [hC0.ne']
        linarith
      have hBoundLt :
          adaBound p obs < (p.radius / (1 - p.beta)) * (a * (1 - p.beta ^ p.horizon)) := by
        simp only [adaBound]
        have hBiasEq : 2 * p.biasTol = a * (2 * p.biasTol / a) := by
          field_simp [haPos.ne']
        have hInnerLt :
            C (p.horizon - 1) * p.deltaH +
                (∑ s : Fin p.horizon,
                  p.beta ^ (p.horizon - 1 - s.val) *
                    (p.lipH / (2 * C s.val)) * ‖M (s.val + 1) - M s.val‖ ^ 2) +
                2 * p.biasTol <
              a * (1 - p.beta ^ p.horizon) := by
          have hPenLe : C (p.horizon - 1) * p.deltaH ≤ a * p.deltaH :=
            mul_le_mul_of_nonneg_right hScaleTop hDelta.le
          have hStrict :
              a * (p.deltaH + (p.lipH / 2) * p.beta ^ p.horizon +
                  p.beta ^ (p.horizon - 1) *
                    (p.lipH * (1 - p.beta) ^ 2 / (2 * p.initScale)) * a +
                  2 * p.biasTol / a) <
                a * (1 - p.beta ^ p.horizon) :=
            mul_lt_mul_of_pos_left (by linarith) haPos
          linarith [hPenLe, hStabBound, hBiasEq, hStrict]
        exact mul_lt_mul_of_pos_left hInnerLt (div_pos hRad h1mb)
      linarith [hBoundLt, hRegLower]
  by_cases hS : 0 ≤ S
  · exact ⟨1, Or.inl rfl, hFail 1 (by norm_num) (by linarith)⟩
  · exact ⟨-1, Or.inr rfl, hFail (-1) (by norm_num) (by linarith)⟩

/-- Certified regret-only zero-query floor on `adaSpec`: whenever `adaFloor p = 1`, no zero-query
algorithm can meet `adaBound` even with trivial `auth = 0`. -/
theorem adaLower : LowerBound adaSpec adaFloor := by
  intro make p hValid T hT
  dsimp only [adaSpec] at make p hValid ⊢
  have hFloor : adaFloor p = 1 := by
    dsimp only [adaFloor] at hT ⊢
    split_ifs at hT ⊢
    · rfl
    · omega
  have hT0 : T = 0 := by
    rw [hFloor] at hT
    exact Nat.lt_one_iff.mp hT
  subst hT0
  have hBias0 : 0 ≤ p.biasTol := hValid.2.2.2.2.2.2.2.2.1
  set a := max p.initScale (8 * p.biasTol + 1)
  let e0 : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hValid.1⟩ 1
  let inst0 : AdaInst p := ⟨fun _ _ ↦ 0, fun _ ↦ 0, fun _ _ ↦ 0, fun _ ↦ by simpa using hBias0⟩
  let o0 : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim) × ℝ) :=
    ⟨fun t _ x ↦ (inst0.grad t x + inst0.bias t, inst0.auth t x)⟩
  set acts := (run o0 () (make p) 0).1
  obtain ⟨sig, _, u, hu, hLt⟩ := regret_floor p hValid hFloor acts
  let inst : AdaInst p :=
    ⟨fun _ _ ↦ (sig * a) • e0, fun _ ↦ 0, fun _ _ ↦ 0, fun _ ↦ by simpa using hBias0⟩
  let o : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim) × ℝ) :=
    ⟨fun t _ x ↦ (inst.grad t x + inst.bias t, inst.auth t x)⟩
  have hAdm : adaSpec.admissible p inst o := fun _ _ _ ↦ rfl
  have hSame : run o () (make p) 0 = run o0 () (make p) 0 :=
    run_congr o o0 () (make p) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  refine ⟨inst, o, hAdm, fun hOk ↦ ?_⟩
  have hReg0 := hOk.2.2 u hu
  have hObsEq :
      (fun t ↦ if h : t < p.horizon then
          inst.grad t ((run o () (make p) 0).1 ⟨t, h⟩) + inst.bias t else 0) =
        (fun t ↦ if t < p.horizon then (sig * a) • e0 else 0) := by
    funext t
    simp [inst]
  have hReg :
      adaRegret p.beta (fun _ ↦ (sig * a) • e0) acts u ≤
        adaBound p (fun t ↦ if t < p.horizon then (sig * a) • e0 else 0) := by
    rw [hObsEq] at hReg0
    simpa only [hSame, inst] using hReg0
  linarith

/-- Concrete non-vacuity witness for `adaFloor`: `dim = 1, β = 1/2, D = 1, L_H = 4, δ_H = 1/4,
c_0 = 1, biasTol = 0, H = 10` satisfies `adaSpec.valid`, `adaFloor = 1`, and `adaBudget = 10`. -/
def floorParam : AdaPub :=
  { dim := 1
    beta := 1 / 2
    radius := 1
    lipH := 4
    deltaH := 1 / 4
    initScale := 1
    biasTol := 0
    horizon := 10 }

/-- Certifies non-vacuity of `adaLower`: `adaFloor floorParam = 1 ≤ 10 = adaBudget floorParam`. -/
theorem floor_nontriv :
    adaSpec.valid floorParam ∧
      adaFloor floorParam = 1 ∧
      adaBudget floorParam = 10 ∧
      adaFloor floorParam ≤ adaBudget floorParam := by
  have hValid : adaSpec.valid floorParam := by
    simp only [adaSpec, floorParam]
    norm_num
  have hFloor : adaFloor floorParam = 1 := by
    simp only [adaFloor, floorParam]
    norm_num
  have hBudget : adaBudget floorParam = 10 := by
    simp only [adaBudget, floorParam]
  refine ⟨hValid, hFloor, hBudget, ?_⟩
  omega

end

end

end BauxResearch.Bench.AdaNs
