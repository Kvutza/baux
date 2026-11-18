import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic
import BauxResearch.Bench.Setups.MetricGs

/-!
# Benchmark Theorems: Metric-Geodesic Tangent Projection (`MetricGS`)

Certifies the complete asymptotic optimization theory of `MetricGS` on the sealed benchmark setup
`mgsSpec` (Glentis, Li, & Hong, `arXiv:2610.37647`, Oct 2026; bi-diagonal curvature metric
`MetricPolar.lean`, `[PGO26]`):

1. **Metric-Geodesic Pythagorean Identity (`mgs_pythag`, `mgs_traj`):**
   For `Õ_t = O_t - (⟨W_t, O_t⟩_M / ‖W_t‖_M²) W_t` and `W_{t+1} = W_t - η Õ_t`:
   `⟨W_t, Õ_t⟩_M = 0`, `‖Õ_t‖_M² ≤ ‖O_t‖_M² ≤ p`, exact Pythagorean norm update
   `‖W_{t+1}‖_M² = ‖W_t‖_M² + η² ‖Õ_t‖_M²`, and `O(√t)` norm growth `‖W_t‖_M² ≤ r₀² + p η² t`.
2. **Accumulation Upper Bound & Late-Window Law (`mgs_accum`, `mgs_late`, `mgsUpper`):**
   Proves `C_T^M ≥ (2 / (p η)) (√(r₀² + p η² T) - r₀) = Ω(√T)`, late-window lower bound
   `C_{2T}^M - C_T^M ≥ η T / √(r₀² + 2 p η² T)`, and `UpperBound mgsSpec mgsBudget` with
   quadratic budget `⌈A (A p / 4 + r₀ / η)⌉`.
3. **Exponential Separation & Query Floor (`vanilla_log`, `mgsLower`):**
   On the aligned radial adversary `O_t = -(√p / ‖W_t‖_M) W_t`, vanilla Muon grows linearly
   `‖W_t‖_M = r₀ + √p η t` and suffers logarithmic accumulation
   `C_T^van ≤ (1 / √p) log(1 + √p η T / r₀) + η / r₀`; `mgsLower` proves `LowerBound mgsSpec
   mgsFloor` certifying non-vacuity and information-theoretic necessity of `⌈A r₀ / η⌉` queries.
4. **Bi-Diagonal Metric Invariance & 2D Euclidean Counterexample (`mgs_invariant`, `euclid_leak`):**
   Certifies exact equivariance of `MetricGS` under `(W, M) ↦ (D W, D^{-2} M)` (independent of
   `κ = m_max / m_min`) and constructs an explicit 2D counterexample where Euclidean Gram–Schmidt
   has nonzero metric inner product `-(κ - 1)` and suffers linear `Ω(t η (κ - 1))` metric norm
   leakage while `MetricGS` has exact `0` first-order growth.
-/

namespace BauxResearch.Bench.MetricGs

open BauxResearch.Bench
open scoped BigOperators

noncomputable section

/-! ### 1. Diagonal Metric Algebra -/

private lemma inner_comm {d : ℕ} (w : Fin d → ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    mInner w u v = mInner w v u := by
  unfold mInner
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  ring

private lemma inner_sub {d : ℕ} (w : Fin d → ℝ) (u v z : EuclideanSpace ℝ (Fin d)) :
    mInner w u (v - z) = mInner w u v - mInner w u z := by
  unfold mInner
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  simp only [PiLp.sub_apply]
  ring

private lemma inner_smul {d : ℕ} (w : Fin d → ℝ) (c : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    mInner w u (c • v) = c * mInner w u v := by
  unfold mInner
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  simp only [PiLp.smul_apply, smul_eq_mul]
  ring

private lemma sq_nonneg' {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i)
    (u : EuclideanSpace ℝ (Fin d)) : 0 ≤ mSq w u := by
  unfold mSq mInner
  refine Finset.sum_nonneg fun i _ ↦ ?_
  have h1 : w i * u i * u i = w i * (u i) ^ 2 := by ring
  rw [h1]
  exact mul_nonneg (hw i).le (sq_nonneg _)

private lemma sq_sub {d : ℕ} (w : Fin d → ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    mSq w (u - v) = mSq w u - 2 * mInner w u v + mSq w v := by
  unfold mSq mInner
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  simp only [PiLp.sub_apply]
  ring

private lemma sq_smul {d : ℕ} (w : Fin d → ℝ) (c : ℝ) (u : EuclideanSpace ℝ (Fin d)) :
    mSq w (c • u) = c ^ 2 * mSq w u := by
  unfold mSq mInner
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ ↦ ?_
  simp only [PiLp.smul_apply, smul_eq_mul]
  ring

private lemma norm_sq {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i)
    (u : EuclideanSpace ℝ (Fin d)) : mNorm w u ^ 2 = mSq w u :=
  Real.sq_sqrt (sq_nonneg' w hw u)

private lemma norm_smul {d : ℕ} (w : Fin d → ℝ) {c : ℝ} (hc : 0 ≤ c)
    (u : EuclideanSpace ℝ (Fin d)) : mNorm w (c • u) = c * mNorm w u := by
  unfold mNorm
  rw [sq_smul, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

private lemma norm_pos {d : ℕ} (w : Fin d → ℝ) {u : EuclideanSpace ℝ (Fin d)}
    (h : 0 < mSq w u) : 0 < mNorm w u :=
  Real.sqrt_pos.mpr h

/-! ### 2. MetricGS Projection, Pythagorean Identity, and Trajectory Bound -/

/-- Metric-geodesic radial coefficient `⟨W, O⟩_M / ‖W‖_M²`. -/
def mgsCoeff {d : ℕ} (w : Fin d → ℝ) (W O : EuclideanSpace ℝ (Fin d)) : ℝ :=
  mInner w W O / mSq w W

/-- Metric-geodesic tangent projection `Õ = O - (⟨W, O⟩_M / ‖W‖_M²) W`. -/
def mgsProj {d : ℕ} (w : Fin d → ℝ) (W O : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  O - mgsCoeff w W O • W

/-- Single MetricGS update `W' = W - η Õ`. -/
def mgsStep {d : ℕ} (w : Fin d → ℝ) (η : ℝ) (W O : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  W - η • mgsProj w W O

/-- Causal MetricGS iterate reconstructed strictly from public data and reply history. -/
def mgsFold {d : ℕ} (w : Fin d → ℝ) (η : ℝ) (init : EuclideanSpace ℝ (Fin d)) :
    (T : ℕ) → (Fin T → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d)
  | 0, _ => init
  | T + 1, hist =>
      mgsStep w η
        (mgsFold w η init T (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
        (hist ⟨T, Nat.lt_succ_self T⟩)

/-- Iterative MetricGS trajectory `t ↦ W_t` against a direction map `dir`. -/
def mgsIter {d : ℕ} (w : Fin d → ℝ) (η : ℝ) (init : EuclideanSpace ℝ (Fin d))
    (dir : ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)) :
    ℕ → EuclideanSpace ℝ (Fin d)
  | 0 => init
  | t + 1 => mgsStep w η (mgsIter w η init dir t) (dir t (mgsIter w η init dir t))

/-- Anytime causal MetricGS algorithm observing only `MgsPub`. -/
def mgsAlg (pub : MgsPub) :
    Algorithm (EuclideanSpace ℝ (Fin pub.dim)) (EuclideanSpace ℝ (Fin pub.dim)) (MgsOut pub) where
  query t hist := mgsFold pub.weights pub.step pub.initPt t hist
  output T hist :=
    { steps := T
      traj := fun i ↦
        mgsFold pub.weights pub.step pub.initPt i.val
          (fun j ↦ hist ⟨j.val, lt_of_lt_of_le j.isLt (Nat.le_of_lt_succ i.isLt)⟩)
      dirs := hist }

/-- **Metric-Geodesic Pythagorean Identity:** `Õ` is strictly `M`-orthogonal to `W`, contracts
metric norm `‖Õ‖_M² ≤ ‖O‖_M² ≤ p`, and yields the exact zero-first-order Pythagorean update
`‖W - η Õ‖_M² = ‖W‖_M² + η² ‖Õ‖_M²`. -/
theorem mgs_pythag {d : ℕ} (w : Fin d → ℝ) (η p : ℝ) (W O : EuclideanSpace ℝ (Fin d))
    (hW : 0 < mSq w W) (hO : mSq w O ≤ p) :
    mInner w W (mgsProj w W O) = 0 ∧
      mSq w (mgsProj w W O) ≤ mSq w O ∧
      mSq w (mgsProj w W O) ≤ p ∧
      mSq w (mgsStep w η W O) = mSq w W + η ^ 2 * mSq w (mgsProj w W O) := by
  have hWne : mSq w W ≠ 0 := hW.ne'
  have hOrth : mInner w W (mgsProj w W O) = 0 := by
    rw [mgsProj, inner_sub, inner_smul, mgsCoeff]
    change mInner w W O - mInner w W O / mSq w W * mSq w W = 0
    field_simp [hWne]
    ring
  have hProjSq : mSq w (mgsProj w W O) = mSq w O - (mInner w W O) ^ 2 / mSq w W := by
    rw [mgsProj, sq_sub, inner_smul, inner_comm w O W, sq_smul, mgsCoeff]
    field_simp [hWne]
    ring
  have hContr : mSq w (mgsProj w W O) ≤ mSq w O := by
    rw [hProjSq]
    have hNonneg : 0 ≤ (mInner w W O) ^ 2 / mSq w W := div_nonneg (sq_nonneg _) hW.le
    linarith
  have hPyth : mSq w (mgsStep w η W O) = mSq w W + η ^ 2 * mSq w (mgsProj w W O) := by
    rw [mgsStep, sq_sub, inner_smul, sq_smul, hOrth]
    ring
  exact ⟨hOrth, hContr, le_trans hContr hO, hPyth⟩

/-- **Trajectory Norm Bound:** Under MetricGS with bounded directions `‖O_t‖_M² ≤ p`, squared metric
norm never shrinks below `r₀²` and grows at most linearly in `t` (`‖W_t‖_M = O(√t)`). -/
theorem mgs_traj {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i) (η r₀ p : ℝ)
    (init : EuclideanSpace ℝ (Fin d))
    (dir : ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (hr : 0 < r₀) (hInit : mNorm w init = r₀) (hBound : ∀ t W, mSq w (dir t W) ≤ p) :
    ∀ t : ℕ,
      r₀ ^ 2 ≤ mSq w (mgsIter w η init dir t) ∧
        mSq w (mgsIter w η init dir t) ≤ r₀ ^ 2 + p * η ^ 2 * (t : ℝ)
  | 0 => by
      have h0 : mSq w init = r₀ ^ 2 := by rw [← norm_sq w hw init, hInit]
      simp [mgsIter, h0]
  | t + 1 => by
      obtain ⟨hLo, hHi⟩ := mgs_traj w hw η r₀ p init dir hr hInit hBound t
      set W := mgsIter w η init dir t
      have hWpos : 0 < mSq w W := lt_of_lt_of_le (sq_pos_of_pos hr) hLo
      obtain ⟨_, _, hProjLe, hPyth⟩ := mgs_pythag w η p W (dir t W) hWpos (hBound t W)
      have hProjNonneg : 0 ≤ mSq w (mgsProj w W (dir t W)) := sq_nonneg' w hw _
      have hStepLo : r₀ ^ 2 ≤ mSq w (mgsStep w η W (dir t W)) := by
        rw [hPyth]
        nlinarith [sq_nonneg η]
      have hStepHi :
          mSq w (mgsStep w η W (dir t W)) ≤ r₀ ^ 2 + p * η ^ 2 * ((t + 1 : ℕ) : ℝ) := by
        rw [hPyth]
        have hTerm : η ^ 2 * mSq w (mgsProj w W (dir t W)) ≤ η ^ 2 * p :=
          mul_le_mul_of_nonneg_left hProjLe (sq_nonneg η)
        push_cast
        linarith
      exact ⟨hStepLo, hStepHi⟩

/-! ### 3. Accumulation Lower Bound, Late-Window Bound, and `mgsUpper` -/

/-- **MetricGS Accumulation Bound:** Effective learning-rate accumulation grows as `Ω(√T)`:
`C_T^M = ∑_{t=0}^{T-1} η / ‖W_t‖_M ≥ (2 / (p η)) (√(r₀² + p η² T) - r₀)`. -/
theorem mgs_accum {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i) (η r₀ p : ℝ)
    (init : EuclideanSpace ℝ (Fin d))
    (dir : ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (hη : 0 < η) (hr : 0 < r₀) (hp : 0 < p) (hInit : mNorm w init = r₀)
    (hBound : ∀ t W, mSq w (dir t W) ≤ p) (T : ℕ) :
    (2 / (p * η)) * (Real.sqrt (r₀ ^ 2 + p * η ^ 2 * (T : ℝ)) - r₀) ≤
      ∑ t ∈ Finset.range T, η / mNorm w (mgsIter w η init dir t) := by
  let a : ℕ → ℝ := fun t ↦ r₀ ^ 2 + p * η ^ 2 * (t : ℝ)
  have haPos : ∀ t : ℕ, 0 < a t := fun t ↦ by
    dsimp only [a]
    positivity
  have hTerm : ∀ t : ℕ,
      (2 / (p * η)) * (Real.sqrt (a (t + 1)) - Real.sqrt (a t)) ≤
        η / mNorm w (mgsIter w η init dir t) := by
    intro t
    obtain ⟨hLo, hHi⟩ := mgs_traj w hw η r₀ p init dir hr hInit hBound t
    have hDiff : a (t + 1) - a t = p * η ^ 2 := by
      dsimp only [a]
      push_cast
      ring
    have hStPos : 0 < Real.sqrt (a t) := Real.sqrt_pos.mpr (haPos t)
    have hS1Pos : 0 < Real.sqrt (a (t + 1)) := Real.sqrt_pos.mpr (haPos (t + 1))
    have hSumPos : 0 < Real.sqrt (a (t + 1)) + Real.sqrt (a t) := add_pos hS1Pos hStPos
    have hMono : Real.sqrt (a t) ≤ Real.sqrt (a (t + 1)) := by
      refine Real.sqrt_le_sqrt ?_
      linarith [mul_pos hp (sq_pos_of_pos hη)]
    have hRat :
        Real.sqrt (a (t + 1)) - Real.sqrt (a t) =
          p * η ^ 2 / (Real.sqrt (a (t + 1)) + Real.sqrt (a t)) := by
      rw [eq_div_iff hSumPos.ne']
      have hSq1 : Real.sqrt (a (t + 1)) ^ 2 = a (t + 1) := Real.sq_sqrt (haPos (t + 1)).le
      have hSq0 : Real.sqrt (a t) ^ 2 = a t := Real.sq_sqrt (haPos t).le
      nlinarith
    have hFracLe :
        p * η ^ 2 / (Real.sqrt (a (t + 1)) + Real.sqrt (a t)) ≤
          p * η ^ 2 / (2 * Real.sqrt (a t)) := by
      refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
      linarith
    have hStep1 :
        (2 / (p * η)) * (Real.sqrt (a (t + 1)) - Real.sqrt (a t)) ≤ η / Real.sqrt (a t) := by
      rw [hRat]
      have hMul := mul_le_mul_of_nonneg_left hFracLe (by positivity : (0 : ℝ) ≤ 2 / (p * η))
      have hEq :
          (2 / (p * η)) * (p * η ^ 2 / (2 * Real.sqrt (a t))) = η / Real.sqrt (a t) := by
        field_simp [hp.ne', hη.ne', hStPos.ne']
      linarith
    have hNormPos : 0 < mNorm w (mgsIter w η init dir t) :=
      norm_pos w (lt_of_lt_of_le (sq_pos_of_pos hr) hLo)
    have hNormLe : mNorm w (mgsIter w η init dir t) ≤ Real.sqrt (a t) :=
      Real.sqrt_le_sqrt hHi
    have hStep2 : η / Real.sqrt (a t) ≤ η / mNorm w (mgsIter w η init dir t) :=
      div_le_div_of_nonneg_left hη.le hNormPos hNormLe
    exact le_trans hStep1 hStep2
  have hSum :
      ∑ t ∈ Finset.range T, (2 / (p * η)) * (Real.sqrt (a (t + 1)) - Real.sqrt (a t)) ≤
        ∑ t ∈ Finset.range T, η / mNorm w (mgsIter w η init dir t) :=
    Finset.sum_le_sum fun t _ ↦ hTerm t
  have hTele :
      ∑ t ∈ Finset.range T, (2 / (p * η)) * (Real.sqrt (a (t + 1)) - Real.sqrt (a t)) =
        (2 / (p * η)) * (Real.sqrt (r₀ ^ 2 + p * η ^ 2 * (T : ℝ)) - r₀) := by
    rw [← Finset.mul_sum, Finset.sum_range_sub (fun t ↦ Real.sqrt (a t)) T]
    have ha0 : Real.sqrt (a 0) = r₀ := by
      simp [a, Real.sqrt_sq hr.le]
    rw [ha0]
  linarith

/-- **Late-Window Accumulation Law:** Over the second half `[T, 2T)`, MetricGS accumulates at least
`η T / √(r₀² + 2 p η² T) = Ω(√T)` effective learning rate (versus `O(1)` for vanilla Muon). -/
theorem mgs_late {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i) (η r₀ p : ℝ)
    (init : EuclideanSpace ℝ (Fin d))
    (dir : ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (hη : 0 < η) (hr : 0 < r₀) (hp : 0 < p) (hInit : mNorm w init = r₀)
    (hBound : ∀ t W, mSq w (dir t W) ≤ p) (T : ℕ) :
    η * (T : ℝ) / Real.sqrt (r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ)) ≤
      (∑ t ∈ Finset.range (2 * T), η / mNorm w (mgsIter w η init dir t)) -
        (∑ t ∈ Finset.range T, η / mNorm w (mgsIter w η init dir t)) := by
  have hSplit :
      (∑ t ∈ Finset.range (2 * T), η / mNorm w (mgsIter w η init dir t)) -
          (∑ t ∈ Finset.range T, η / mNorm w (mgsIter w η init dir t)) =
        ∑ k ∈ Finset.range T, η / mNorm w (mgsIter w η init dir (T + k)) := by
    rw [two_mul, Finset.sum_range_add]
    ring
  rw [hSplit]
  have hCapPos : 0 < Real.sqrt (r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ)) :=
    Real.sqrt_pos.mpr (by positivity)
  have hEach : ∀ k ∈ Finset.range T,
      η / Real.sqrt (r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ)) ≤
        η / mNorm w (mgsIter w η init dir (T + k)) := by
    intro k hk
    have hkLt : k < T := Finset.mem_range.mp hk
    obtain ⟨hLo, hHi⟩ := mgs_traj w hw η r₀ p init dir hr hInit hBound (T + k)
    have hNormPos : 0 < mNorm w (mgsIter w η init dir (T + k)) :=
      norm_pos w (lt_of_lt_of_le (sq_pos_of_pos hr) hLo)
    have hSqLe : mSq w (mgsIter w η init dir (T + k)) ≤ r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ) := by
      have hNat : ((T + k : ℕ) : ℝ) ≤ 2 * (T : ℝ) := by
        push_cast
        have : (k : ℝ) ≤ (T : ℝ) := Nat.cast_le.mpr hkLt.le
        linarith
      have hMul := mul_le_mul_of_nonneg_left hNat (by positivity : (0 : ℝ) ≤ p * η ^ 2)
      linarith
    have hNormLe :
        mNorm w (mgsIter w η init dir (T + k)) ≤
          Real.sqrt (r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ)) :=
      Real.sqrt_le_sqrt hSqLe
    exact div_le_div_of_nonneg_left hη.le hNormPos hNormLe
  have hSum := Finset.sum_le_sum hEach
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hSum
  have hEq :
      (T : ℝ) * (η / Real.sqrt (r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ))) =
        η * (T : ℝ) / Real.sqrt (r₀ ^ 2 + 2 * p * η ^ 2 * (T : ℝ)) := by
    ring
  linarith

private lemma trace_take {Seed Query Reply Output : Type}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    ∀ {T k : ℕ} (hk : k ≤ T) (j : Fin k),
      trace o s a T ⟨j.val, lt_of_lt_of_le j.isLt hk⟩ = trace o s a k j
  | 0, 0, _, j => Fin.elim0 j
  | 0, k + 1, hk, _ => (Nat.not_succ_le_zero k hk).elim
  | T + 1, k, hk, j => by
      rcases Nat.eq_or_lt_of_le hk with rfl | hlt
      · rfl
      · have hkLe : k ≤ T := Nat.le_of_lt_succ hlt
        have hPref := trace_prefix o s a T ⟨j.val, lt_of_lt_of_le j.isLt hkLe⟩
        exact hPref.trans (trace_take o s a hkLe j)

private lemma fold_iter (p : MgsPub) (inst : MgsInst p)
    (o : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)))
    (hAdm : mgsSpec.admissible p inst o) :
    ∀ t : ℕ,
      mgsFold p.weights p.step p.initPt t (trace o () (mgsAlg p) t) =
        mgsIter p.weights p.step p.initPt inst.dir t
  | 0 => rfl
  | t + 1 => by
      have ih := fold_iter p inst o hAdm t
      have hPrev :
          (fun i : Fin t ↦ trace o () (mgsAlg p) (t + 1) ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
            trace o () (mgsAlg p) t := by
        funext i
        exact trace_prefix o () (mgsAlg p) t i
      have hLast :
          trace o () (mgsAlg p) (t + 1) ⟨t, Nat.lt_succ_self t⟩ =
            inst.dir t (mgsIter p.weights p.step p.initPt inst.dir t) := by
        rw [trace_last, hAdm t () (queryAt o () (mgsAlg p) t)]
        change inst.dir t (mgsFold p.weights p.step p.initPt t (trace o () (mgsAlg p) t)) = _
        rw [ih]
      simp only [mgsFold, mgsIter, hPrev, hLast, ih]

/-- **Sealed Benchmark Upper Bound:** MetricGS achieves target effective learning-rate accumulation
`A` on every admissible `(inst, o)` within `mgsBudget p = ⌈A (A p / 4 + r₀ / η)⌉` queries. -/
theorem mgsUpper : UpperBound mgsSpec mgsBudget := by
  refine ⟨mgsAlg, ?_⟩
  intro p hValid inst o hAdm
  dsimp only [mgsSpec] at p inst o hValid hAdm ⊢
  rcases hValid with ⟨_, hw, hr, hInit, hη, hp, hA⟩
  set T := mgsBudget p
  set W : ℕ → EuclideanSpace ℝ (Fin p.dim) := mgsIter p.weights p.step p.initPt inst.dir
  have hTraj : ∀ i : Fin ((run o () (mgsAlg p) T).steps + 1),
      (run o () (mgsAlg p) T).traj i = W i.val := by
    intro i
    change mgsFold p.weights p.step p.initPt i.val
      (fun j ↦ trace o () (mgsAlg p) T
        ⟨j.val, lt_of_lt_of_le j.isLt (Nat.le_of_lt_succ i.isLt)⟩) = W i.val
    have hEq :
        (fun j : Fin i.val ↦ trace o () (mgsAlg p) T
          ⟨j.val, lt_of_lt_of_le j.isLt (Nat.le_of_lt_succ i.isLt)⟩) =
          trace o () (mgsAlg p) i.val := by
      funext j
      exact trace_take o () (mgsAlg p) (Nat.le_of_lt_succ i.isLt) j
    rw [hEq]
    exact fold_iter p inst o hAdm i.val
  have hDirs : ∀ t : Fin (run o () (mgsAlg p) T).steps,
      (run o () (mgsAlg p) T).dirs t = inst.dir t.val (W t.val) := by
    intro t
    change trace o () (mgsAlg p) T t = inst.dir t.val (W t.val)
    have hTake :
        trace o () (mgsAlg p) T t =
          trace o () (mgsAlg p) (t.val + 1) ⟨t.val, Nat.lt_succ_self t.val⟩ :=
      trace_take o () (mgsAlg p) t.isLt ⟨t.val, Nat.lt_succ_self t.val⟩
    rw [hTake, trace_last, hAdm t.val () (queryAt o () (mgsAlg p) t.val)]
    change inst.dir t.val (mgsFold p.weights p.step p.initPt t.val
      (trace o () (mgsAlg p) t.val)) = _
    rw [fold_iter p inst o hAdm t.val]
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact hTraj ⟨0, Nat.zero_lt_succ _⟩
  · intro t
    rw [hDirs t, hTraj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩]
  · intro t
    rw [hTraj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩, hTraj ⟨t.val + 1, Nat.succ_lt_succ t.isLt⟩,
      hDirs t]
    obtain ⟨hLo, _⟩ := mgs_traj p.weights hw p.step p.initRad p.dirSq p.initPt inst.dir hr hInit
      inst.hBound t.val
    have hWpos : 0 < mSq p.weights (W t.val) := lt_of_lt_of_le (sq_pos_of_pos hr) hLo
    obtain ⟨_, _, _, hPyth⟩ := mgs_pythag p.weights p.step p.dirSq (W t.val)
      (inst.dir t.val (W t.val)) hWpos (inst.hBound t.val (W t.val))
    refine ⟨⟨mgsCoeff p.weights (W t.val) (inst.dir t.val (W t.val)), rfl⟩, ?_⟩
    change mSq p.weights (W t.val) ≤ mSq p.weights (mgsStep p.weights p.step (W t.val) _)
    rw [hPyth]
    have hProjNonneg :
        0 ≤ mSq p.weights (mgsProj p.weights (W t.val) (inst.dir t.val (W t.val))) :=
      sq_nonneg' p.weights hw _
    nlinarith [sq_nonneg p.step]
  · have hAccumEq :
        mgsAccum p.weights p.step (run o () (mgsAlg p) T).traj =
          ∑ t ∈ Finset.range T, p.step / mNorm p.weights (W t) := by
      unfold mgsAccum
      have hCongr :
          (∑ t : Fin (run o () (mgsAlg p) T).steps,
              p.step / mNorm p.weights ((run o () (mgsAlg p) T).traj
                ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩)) =
            ∑ t : Fin (run o () (mgsAlg p) T).steps, p.step / mNorm p.weights (W t.val) := by
        refine Finset.sum_congr rfl fun t _ ↦ ?_
        rw [hTraj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩]
      rw [hCongr]
      exact Fin.sum_univ_eq_sum_range (fun t ↦ p.step / mNorm p.weights (W t)) T
    rw [hAccumEq]
    have hAcc := mgs_accum p.weights hw p.step p.initRad p.dirSq p.initPt inst.dir hη hr hp
      hInit inst.hBound T
    have hCeil : p.target * (p.target * p.dirSq / 4 + p.initRad / p.step) ≤ (T : ℝ) :=
      Nat.le_ceil _
    have hRadSq :
        (p.initRad + p.target * p.dirSq * p.step / 2) ^ 2 ≤
          p.initRad ^ 2 + p.dirSq * p.step ^ 2 * (T : ℝ) := by
      have hMul := mul_le_mul_of_nonneg_left hCeil
        (by positivity : (0 : ℝ) ≤ p.dirSq * p.step ^ 2)
      have hExp :
          p.initRad ^ 2 + p.dirSq * p.step ^ 2 *
              (p.target * (p.target * p.dirSq / 4 + p.initRad / p.step)) =
            (p.initRad + p.target * p.dirSq * p.step / 2) ^ 2 := by
        field_simp [hη.ne']
        ring
      linarith
    have hSqrt :
        p.initRad + p.target * p.dirSq * p.step / 2 ≤
          Real.sqrt (p.initRad ^ 2 + p.dirSq * p.step ^ 2 * (T : ℝ)) := by
      rw [← Real.sqrt_sq (by positivity : (0 : ℝ) ≤ p.initRad + p.target * p.dirSq * p.step / 2)]
      exact Real.sqrt_le_sqrt hRadSq
    have hTargetLe :
        p.target ≤
          (2 / (p.dirSq * p.step)) *
            (Real.sqrt (p.initRad ^ 2 + p.dirSq * p.step ^ 2 * (T : ℝ)) - p.initRad) := by
      have hSub :
          p.target * p.dirSq * p.step / 2 ≤
            Real.sqrt (p.initRad ^ 2 + p.dirSq * p.step ^ 2 * (T : ℝ)) - p.initRad := by
        linarith
      have hMul := mul_le_mul_of_nonneg_left hSub
        (by positivity : (0 : ℝ) ≤ 2 / (p.dirSq * p.step))
      have hSimp : (2 / (p.dirSq * p.step)) * (p.target * p.dirSq * p.step / 2) = p.target := by
        field_simp [hp.ne', hη.ne']
      linarith
    exact le_trans hTargetLe hAcc

/-! ### 4. Information-Theoretic Query Floor (`mgsLower`) -/

private lemma traj_mono {d : ℕ} (w : Fin d → ℝ) {steps : ℕ}
    (traj : Fin (steps + 1) → EuclideanSpace ℝ (Fin d))
    (hStep : ∀ t : Fin steps,
      mSq w (traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩) ≤
        mSq w (traj ⟨t.val + 1, Nat.succ_lt_succ t.isLt⟩)) :
    ∀ k (hk : k ≤ steps), mSq w (traj ⟨0, Nat.zero_lt_succ steps⟩) ≤
      mSq w (traj ⟨k, Nat.lt_succ_of_le hk⟩)
  | 0, _ => le_rfl
  | k + 1, hk =>
      le_trans (traj_mono w traj hStep k (Nat.le_of_succ_le hk))
        (hStep ⟨k, Nat.lt_of_succ_le hk⟩)

/-- **Sealed Benchmark Lower Bound:** No causal algorithm can succeed on `mgsSpec` in strictly
fewer than `mgsFloor p = ⌈A r₀ / η⌉` oracle queries (simultaneously certifying non-vacuity of
`mgsSpec.admissible`). -/
theorem mgsLower : LowerBound mgsSpec mgsFloor := by
  intro make p hValid T hT
  dsimp only [mgsSpec, mgsFloor] at make p hValid hT ⊢
  rcases hValid with ⟨hDim, hw, hr, hInit, hη, hp, hA⟩
  have hTreal : (T : ℝ) < p.target * p.initRad / p.step := Nat.lt_ceil.mp hT
  have hTcap : (T : ℝ) * (p.step / p.initRad) < p.target := by
    have h1 : (T : ℝ) * p.step < p.target * p.initRad := (lt_div_iff₀ hη).mp hTreal
    calc
      (T : ℝ) * (p.step / p.initRad) = (T : ℝ) * p.step / p.initRad := by ring
      _ < p.target * p.initRad / p.initRad := div_lt_div_of_pos_right h1 hr
      _ = p.target := mul_div_cancel_right₀ p.target hr.ne'
  let idx0 : Fin p.dim := ⟨0, hDim⟩
  let e0 : EuclideanSpace ℝ (Fin p.dim) :=
    WithLp.toLp 2 (fun i : Fin p.dim ↦ if i = idx0 then (1 : ℝ) else 0)
  let v : EuclideanSpace ℝ (Fin p.dim) := Real.sqrt (p.dirSq / p.weights idx0) • e0
  have hvSq : mSq p.weights v = p.dirSq := by
    rw [sq_smul, Real.sq_sqrt (div_nonneg hp.le (hw idx0).le)]
    have he0 : mSq p.weights e0 = p.weights idx0 := by
      unfold mSq mInner
      rw [Finset.sum_eq_single idx0]
      · simp [e0]
      · intro i _ hi
        simp [e0, hi]
      · intro hAbs
        exact (hAbs (Finset.mem_univ idx0)).elim
    rw [he0]
    exact div_mul_cancel₀ p.dirSq (hw idx0).ne'
  have hvNe : v ≠ 0 := by
    intro h0
    have hZero : mSq p.weights (0 : EuclideanSpace ℝ (Fin p.dim)) = 0 := by
      simp [mSq, mInner]
    rw [h0, hZero] at hvSq
    linarith
  let inst0 : MgsInst p :=
    { dir := fun _ _ ↦ 0
      hBound := fun _ _ ↦ by simp [mSq, mInner, hp.le] }
  let inst1 : MgsInst p :=
    { dir := fun t _ ↦ if t < T then 0 else v
      hBound := fun t _ ↦ by
        by_cases ht : t < T
        · simp [ht, mSq, mInner, hp.le]
        · simp [ht, hvSq] }
  let o0 : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)) :=
    ⟨fun t _ W ↦ inst0.dir t W⟩
  let o1 : Oracle Unit (EuclideanSpace ℝ (Fin p.dim)) (EuclideanSpace ℝ (Fin p.dim)) :=
    ⟨fun t _ W ↦ inst1.dir t W⟩
  have hAdm0 : mgsSpec.admissible p inst0 o0 := fun _ _ _ ↦ rfl
  have hAdm1 : mgsSpec.admissible p inst1 o1 := fun _ _ _ ↦ rfl
  set res := run o0 () (make p) T
  have hSame : run o1 () (make p) T = res :=
    run_congr o1 o0 () (make p) T fun t ht ↦ by simp [o0, o1, inst0, inst1, ht]
  by_cases hGt : T < res.steps
  · let tT : Fin res.steps := ⟨T, hGt⟩
    by_cases hDir0 : res.dirs tT = 0
    · refine ⟨inst1, o1, hAdm1, fun hOk ↦ ?_⟩
      have hOkRes : mgsSpec.succeeds p inst1 (fun _ ↦ res) := by
        have hFun : (fun s : Unit ↦ run o1 s (make p) T) = fun _ ↦ res := by
          funext s
          cases s
          exact hSame
        exact hFun ▸ hOk
      have hEq : res.dirs tT = inst1.dir T (res.traj ⟨T, Nat.lt_succ_of_lt hGt⟩) := hOkRes.2.1 tT
      have hInst1 : inst1.dir T (res.traj ⟨T, Nat.lt_succ_of_lt hGt⟩) = v := by
        simp [inst1]
      rw [hDir0, hInst1] at hEq
      exact hvNe hEq.symm
    · refine ⟨inst0, o0, hAdm0, fun hOk ↦ ?_⟩
      have hEq : res.dirs tT = inst0.dir T (res.traj ⟨T, Nat.lt_succ_of_lt hGt⟩) := hOk.2.1 tT
      have hInst0 : inst0.dir T (res.traj ⟨T, Nat.lt_succ_of_lt hGt⟩) = 0 := rfl
      rw [hInst0] at hEq
      exact hDir0 hEq
  · have hLe : res.steps ≤ T := Nat.le_of_not_lt hGt
    refine ⟨inst0, o0, hAdm0, fun hOk ↦ ?_⟩
    rcases hOk with ⟨hStart, _, hSteps, hGoal⟩
    have hInitSq : mSq p.weights (res.traj ⟨0, Nat.zero_lt_succ _⟩) = p.initRad ^ 2 := by
      rw [hStart, ← norm_sq p.weights hw p.initPt, hInit]
    have hEach : ∀ t : Fin res.steps,
        p.step / mNorm p.weights (res.traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩) ≤
          p.step / p.initRad := by
      intro t
      have hMono := traj_mono p.weights res.traj (fun j ↦ (hSteps j).2) t.val t.isLt.le
      rw [hInitSq] at hMono
      have hNormGe : p.initRad ≤ mNorm p.weights (res.traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩) := by
        rw [← Real.sqrt_sq hr.le]
        exact Real.sqrt_le_sqrt hMono
      exact div_le_div_of_nonneg_left hη.le hr hNormGe
    have hSumLe : mgsAccum p.weights p.step res.traj ≤ (res.steps : ℝ) * (p.step / p.initRad) := by
      unfold mgsAccum
      calc
        ∑ t : Fin res.steps,
            p.step / mNorm p.weights (res.traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩)
          ≤ ∑ _t : Fin res.steps, p.step / p.initRad := Finset.sum_le_sum fun t _ ↦ hEach t
        _ = (res.steps : ℝ) * (p.step / p.initRad) := by simp
    have hStepsLe : (res.steps : ℝ) * (p.step / p.initRad) ≤ (T : ℝ) * (p.step / p.initRad) :=
      mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hLe) (div_nonneg hη.le hr.le)
    linarith

/-! ### 5. Vanilla Muon Exponential Separation (`vanilla_log`) -/

/-- Vanilla Muon step `W' = W - η O` without tangent projection. -/
def vanStep {d : ℕ} (η : ℝ) (W O : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  W - η • O

/-- Aligned radial adversary `O = -(√p / ‖W‖_M) W` saturating `‖O‖_M² = p`. -/
def radDir {d : ℕ} (w : Fin d → ℝ) (p : ℝ) (W : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  -(Real.sqrt p / mNorm w W) • W

/-- Vanilla Muon trajectory under the aligned radial adversary `radDir`. -/
def vanIter {d : ℕ} (w : Fin d → ℝ) (η p : ℝ) (init : EuclideanSpace ℝ (Fin d)) :
    ℕ → EuclideanSpace ℝ (Fin d)
  | 0 => init
  | t + 1 => vanStep η (vanIter w η p init t) (radDir w p (vanIter w η p init t))

private lemma van_norm {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i) (η r₀ p : ℝ)
    (init : EuclideanSpace ℝ (Fin d)) (hη : 0 < η) (hr : 0 < r₀) (hp : 0 < p)
    (hInit : mNorm w init = r₀) :
    ∀ t : ℕ, mNorm w (vanIter w η p init t) = r₀ + Real.sqrt p * η * (t : ℝ)
  | 0 => by simp [vanIter, hInit]
  | t + 1 => by
      have ih := van_norm w hw η r₀ p init hη hr hp hInit t
      set W := vanIter w η p init t
      have hWpos : 0 < mNorm w W := by
        rw [ih]
        positivity
      have hStep :
          vanStep η W (radDir w p W) = (1 + η * Real.sqrt p / mNorm w W) • W := by
        ext i
        simp only [vanStep, radDir, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
        ring
      have hCoeff : 0 ≤ 1 + η * Real.sqrt p / mNorm w W := by positivity
      calc
        mNorm w (vanIter w η p init (t + 1))
          = mNorm w ((1 + η * Real.sqrt p / mNorm w W) • W) := by
              change mNorm w (vanStep η W (radDir w p W)) = _
              rw [hStep]
        _ = (1 + η * Real.sqrt p / mNorm w W) * mNorm w W := norm_smul w hCoeff W
        _ = mNorm w W + η * Real.sqrt p := by
            field_simp [hWpos.ne']
        _ = r₀ + Real.sqrt p * η * ((t + 1 : ℕ) : ℝ) := by
            rw [ih]
            push_cast
            ring

/-- **Vanilla Muon Exponential Separation:** On the aligned radial adversary `O_t = -(√p / ‖W_t‖_M)
W_t`, vanilla Muon suffers linear metric norm growth `‖W_t‖_M = r₀ + √p η t` and at most
logarithmic accumulation `C_T^van ≤ (1 / √p) log(1 + √p η T / r₀) + η / r₀` (requiring
`exp(Ω(A))` steps to reach target accumulation `A`, vs `O(A²)` for MetricGS). -/
theorem vanilla_log {d : ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 < w i) (η r₀ p : ℝ)
    (init : EuclideanSpace ℝ (Fin d))
    (hη : 0 < η) (hr : 0 < r₀) (hp : 0 < p) (hInit : mNorm w init = r₀) :
    (∀ t, mSq w (radDir w p (vanIter w η p init t)) = p) ∧
      (∀ t, mNorm w (vanIter w η p init t) = r₀ + Real.sqrt p * η * (t : ℝ)) ∧
      (∀ T : ℕ,
        (∑ t ∈ Finset.range T, η / mNorm w (vanIter w η p init t)) ≤
          (1 / Real.sqrt p) * Real.log (1 + Real.sqrt p * η * (T : ℝ) / r₀) + η / r₀) := by
  have hNorm := van_norm w hw η r₀ p init hη hr hp hInit
  have hSat : ∀ t, mSq w (radDir w p (vanIter w η p init t)) = p := by
    intro t
    set W := vanIter w η p init t
    have hWpos : 0 < mNorm w W := by
      rw [hNorm t]
      positivity
    rw [radDir, sq_smul, ← norm_sq w hw W]
    have hSqP : Real.sqrt p ^ 2 = p := Real.sq_sqrt hp.le
    field_simp [hWpos.ne']
    linarith
  have hAccum : ∀ T : ℕ,
      (∑ t ∈ Finset.range T, η / mNorm w (vanIter w η p init t)) ≤
        (1 / Real.sqrt p) * Real.log (1 + Real.sqrt p * η * (T : ℝ) / r₀) + η / r₀ := by
    intro T
    cases T with
    | zero =>
        simp only [Finset.range_zero, Finset.sum_empty, Nat.cast_zero, mul_zero, zero_div,
          add_zero, Real.log_one, zero_add]
        positivity
    | succ n =>
        let b : ℕ → ℝ := fun t ↦ r₀ + Real.sqrt p * η * (t : ℝ)
        have hbPos : ∀ t : ℕ, 0 < b t := fun t ↦ by
          dsimp only [b]
          positivity
        have hSpPos : 0 < Real.sqrt p := Real.sqrt_pos.mpr hp
        have hRewrite :
            ∑ t ∈ Finset.range (n + 1), η / mNorm w (vanIter w η p init t) =
              η / r₀ + ∑ k ∈ Finset.range n, η / b (k + 1) := by
          rw [Finset.sum_range_succ']
          have h0 : η / mNorm w (vanIter w η p init 0) = η / r₀ := by simp [hNorm 0]
          rw [h0, add_comm]
          congr 1
          refine Finset.sum_congr rfl fun k _ ↦ ?_
          rw [hNorm (k + 1)]
        have hLogStep : ∀ k : ℕ,
            η / b (k + 1) ≤ (1 / Real.sqrt p) * (Real.log (b (k + 1)) - Real.log (b k)) := by
          intro k
          have hRatioPos : 0 < b k / b (k + 1) := div_pos (hbPos k) (hbPos (k + 1))
          have hLogLe := Real.log_le_sub_one_of_pos hRatioPos
          rw [Real.log_div (hbPos k).ne' (hbPos (k + 1)).ne'] at hLogLe
          have hDiff : b k / b (k + 1) - 1 = -(Real.sqrt p * η / b (k + 1)) := by
            have hSub : b (k + 1) - b k = Real.sqrt p * η := by
              dsimp only [b]
              push_cast
              ring
            field_simp [(hbPos (k + 1)).ne']
            linarith
          rw [hDiff] at hLogLe
          have hStep : Real.sqrt p * η / b (k + 1) ≤ Real.log (b (k + 1)) - Real.log (b k) := by
            linarith
          have hMul := mul_le_mul_of_nonneg_left hStep
            (by positivity : (0 : ℝ) ≤ 1 / Real.sqrt p)
          have hCancel : (1 / Real.sqrt p) * (Real.sqrt p * η / b (k + 1)) = η / b (k + 1) := by
            field_simp [hSpPos.ne', (hbPos (k + 1)).ne']
          linarith
        have hSumLe :
            ∑ k ∈ Finset.range n, η / b (k + 1) ≤
              (1 / Real.sqrt p) * (Real.log (b n) - Real.log (b 0)) := by
          calc
            ∑ k ∈ Finset.range n, η / b (k + 1)
              ≤ ∑ k ∈ Finset.range n,
                  (1 / Real.sqrt p) * (Real.log (b (k + 1)) - Real.log (b k)) :=
                Finset.sum_le_sum fun k _ ↦ hLogStep k
            _ = (1 / Real.sqrt p) *
                  ∑ k ∈ Finset.range n, (Real.log (b (k + 1)) - Real.log (b k)) := by
                rw [← Finset.mul_sum]
            _ = (1 / Real.sqrt p) * (Real.log (b n) - Real.log (b 0)) := by
                rw [Finset.sum_range_sub (fun k ↦ Real.log (b k)) n]
        have hb0 : b 0 = r₀ := by simp [b]
        have hLogMono :
            Real.log (b n) - Real.log (b 0) ≤
              Real.log (1 + Real.sqrt p * η * ((n + 1 : ℕ) : ℝ) / r₀) := by
          rw [hb0, ← Real.log_div (hbPos n).ne' hr.ne']
          refine Real.log_le_log (div_pos (hbPos n) hr) ?_
          have hDiv : b n / r₀ = 1 + Real.sqrt p * η * (n : ℝ) / r₀ := by
            dsimp only [b]
            field_simp [hr.ne']
          rw [hDiv]
          have hCast : (n : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by
            push_cast
            linarith
          have hInc : Real.sqrt p * η * (n : ℝ) / r₀ ≤
              Real.sqrt p * η * ((n + 1 : ℕ) : ℝ) / r₀ := by
            refine div_le_div_of_nonneg_right ?_ hr.le
            exact mul_le_mul_of_nonneg_left hCast (by positivity)
          linarith
        have hScaled := mul_le_mul_of_nonneg_left hLogMono
          (by positivity : (0 : ℝ) ≤ 1 / Real.sqrt p)
        rw [hRewrite]
        linarith
  exact ⟨hSat, hNorm, hAccum⟩

/-! ### 6. Bi-Diagonal Metric Invariance (`mgs_invariant`) & 2D Counterexample (`euclid_leak`) -/

/-- Positive diagonal coordinate rescaling `(D u)_i = s_i u_i`. -/
def diagScale {d : ℕ} (s : Fin d → ℝ) (u : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun i ↦ s i * u i)

/-- Dual positive diagonal metric rescaling `(D^{-2} M)_i = w_i / s_i²`. -/
def scaleMetric {d : ℕ} (s w : Fin d → ℝ) : Fin d → ℝ :=
  fun i ↦ w i / (s i) ^ 2

/-- **Bi-Diagonal Metric Invariance:** Under any positive diagonal rescaling `W ↦ D W`,
`M ↦ D^{-2} M`, MetricGS preserves metric inner products, metric norms, equivariantly commutes
with tangent projection and weight updates, and produces identical accumulated effective learning
rate (completely independent of metric condition number `κ = m_max / m_min`). -/
theorem mgs_invariant {d : ℕ} (s w : Fin d → ℝ) (hs : ∀ i, 0 < s i) (η : ℝ)
    (W O : EuclideanSpace ℝ (Fin d)) (Oseq : ℕ → EuclideanSpace ℝ (Fin d)) (T : ℕ) :
    mInner (scaleMetric s w) (diagScale s W) (diagScale s O) = mInner w W O ∧
      mNorm (scaleMetric s w) (diagScale s W) = mNorm w W ∧
      mgsProj (scaleMetric s w) (diagScale s W) (diagScale s O) =
        diagScale s (mgsProj w W O) ∧
      mgsStep (scaleMetric s w) η (diagScale s W) (diagScale s O) =
        diagScale s (mgsStep w η W O) ∧
      (∀ t,
        mgsIter (scaleMetric s w) η (diagScale s W) (fun k _ ↦ diagScale s (Oseq k)) t =
          diagScale s (mgsIter w η W (fun k _ ↦ Oseq k) t)) ∧
      (∑ t ∈ Finset.range T,
          η / mNorm (scaleMetric s w)
            (mgsIter (scaleMetric s w) η (diagScale s W) (fun k _ ↦ diagScale s (Oseq k)) t)) =
        ∑ t ∈ Finset.range T,
          η / mNorm w (mgsIter w η W (fun k _ ↦ Oseq k) t) := by
  have hInner : ∀ u v : EuclideanSpace ℝ (Fin d),
      mInner (scaleMetric s w) (diagScale s u) (diagScale s v) = mInner w u v := by
    intro u v
    unfold mInner scaleMetric diagScale
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    have hsi : s i ≠ 0 := (hs i).ne'
    change w i / (s i) ^ 2 * (s i * u i) * (s i * v i) = w i * u i * v i
    field_simp [hsi]
  have hNorm : ∀ u : EuclideanSpace ℝ (Fin d),
      mNorm (scaleMetric s w) (diagScale s u) = mNorm w u := by
    intro u
    unfold mNorm mSq
    rw [hInner u u]
  have hProj : ∀ u v : EuclideanSpace ℝ (Fin d),
      mgsProj (scaleMetric s w) (diagScale s u) (diagScale s v) =
        diagScale s (mgsProj w u v) := by
    intro u v
    have hCoeff : mgsCoeff (scaleMetric s w) (diagScale s u) (diagScale s v) = mgsCoeff w u v := by
      unfold mgsCoeff mSq
      rw [hInner u v, hInner u u]
    ext i
    rw [mgsProj, mgsProj, hCoeff]
    simp only [diagScale, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
    change s i * v i - mgsCoeff w u v * (s i * u i) = s i * (v i - mgsCoeff w u v * u i)
    ring
  have hStep : ∀ u v : EuclideanSpace ℝ (Fin d),
      mgsStep (scaleMetric s w) η (diagScale s u) (diagScale s v) =
        diagScale s (mgsStep w η u v) := by
    intro u v
    ext i
    rw [mgsStep, mgsStep, hProj u v]
    simp only [diagScale, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
    change s i * u i - η * (s i * mgsProj w u v i) = s i * (u i - η * mgsProj w u v i)
    ring
  have hIter : ∀ t : ℕ,
      mgsIter (scaleMetric s w) η (diagScale s W) (fun k _ ↦ diagScale s (Oseq k)) t =
        diagScale s (mgsIter w η W (fun k _ ↦ Oseq k) t) := by
    intro t
    induction t with
    | zero => rfl
    | succ t ih =>
        simp only [mgsIter, ih]
        exact hStep _ (Oseq t)
  have hAccum :
      (∑ t ∈ Finset.range T,
          η / mNorm (scaleMetric s w)
            (mgsIter (scaleMetric s w) η (diagScale s W) (fun k _ ↦ diagScale s (Oseq k)) t)) =
        ∑ t ∈ Finset.range T,
          η / mNorm w (mgsIter w η W (fun k _ ↦ Oseq k) t) := by
    refine Finset.sum_congr rfl fun t _ ↦ ?_
    rw [hIter t, hNorm]
  exact ⟨hInner W O, hNorm W, hProj W O, hStep W O, hIter, hAccum⟩

/-- Euclidean Gram–Schmidt projection `O - (⟨W, O⟩₂ / ‖W‖₂²) W`. -/
def eucProj {d : ℕ} (W O : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  mgsProj (fun _ ↦ 1) W O

/-- Single Euclidean Gram–Schmidt step `W' = W - η Õ^euc`. -/
def eucStep {d : ℕ} (η : ℝ) (W O : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  W - η • eucProj W O

/-- 2D anisotropic diagonal metric `M = diag(κ, 1)` with condition number `κ > 1`. -/
def anisoWt (κ : ℝ) : Fin 2 → ℝ :=
  fun i ↦ if i.val = 0 then κ else 1

/-- Construct `(a, b) ∈ EuclideanSpace ℝ (Fin 2)`. -/
def pairVec (a b : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 (fun i : Fin 2 ↦ if i.val = 0 then a else b)

/-- 2D unit Euclidean-orthogonal adversary `(-b, a) / √(a² + b²)`. -/
def orthDir (W : EuclideanSpace ℝ (Fin 2)) : EuclideanSpace ℝ (Fin 2) :=
  let a := W 0
  let b := W 1
  let r := Real.sqrt (a ^ 2 + b ^ 2)
  pairVec (-b / r) (a / r)

/-- 2D Euclidean Gram–Schmidt trajectory starting at `(1, 1)` under `orthDir`. -/
def eucIter (η : ℝ) : ℕ → EuclideanSpace ℝ (Fin 2)
  | 0 => pairVec 1 1
  | t + 1 => eucStep η (eucIter η t) (orthDir (eucIter η t))

private lemma aniso_inner (κ : ℝ) (u v : EuclideanSpace ℝ (Fin 2)) :
    mInner (anisoWt κ) u v = κ * u 0 * v 0 + u 1 * v 1 := by
  unfold mInner anisoWt
  rw [Fin.sum_univ_two]
  simp

private lemma unit_inner (u v : EuclideanSpace ℝ (Fin 2)) :
    mInner (fun _ : Fin 2 ↦ (1 : ℝ)) u v = u 0 * v 0 + u 1 * v 1 := by
  unfold mInner
  rw [Fin.sum_univ_two]
  simp

private lemma pair_zero (a b : ℝ) : pairVec a b 0 = a := rfl

private lemma pair_one (a b : ℝ) : pairVec a b 1 = b := rfl

private lemma euc_invar {κ η : ℝ} (hκ : 1 < κ) (hη : 0 < η) (hηHalf : η ≤ 1 / 2)
    {T : ℕ} (hTη : (T : ℝ) * η ≤ 1 / 2) :
    ∀ k : ℕ, k ≤ T →
      1 ≤ eucIter η k 0 ∧
        1 - (k : ℝ) * η ≤ eucIter η k 1 ∧
        eucIter η k 0 ^ 2 + eucIter η k 1 ^ 2 = 2 + (k : ℝ) * η ^ 2 ∧
        mSq (anisoWt κ) (eucIter η 0) + (2 / 3) * η * (κ - 1) * (k : ℝ) ≤
          mSq (anisoWt κ) (eucIter η k)
  | 0, _ => by
      simp only [eucIter, pair_zero, pair_one, Nat.cast_zero, zero_mul, sub_zero, mul_zero,
        add_zero]
      norm_num
  | k + 1, hk => by
      obtain ⟨hA, hB, hR2, hLeak⟩ := euc_invar hκ hη hηHalf hTη k (Nat.le_of_succ_le hk)
      set W := eucIter η k
      set a := W 0
      set b := W 1
      set r := Real.sqrt (a ^ 2 + b ^ 2)
      have hkLe : (k : ℝ) * η ≤ 1 / 2 := by
        have h1 : (k : ℝ) ≤ (T : ℝ) := Nat.cast_le.mpr (Nat.le_of_succ_le hk)
        have h2 : (k : ℝ) * η ≤ (T : ℝ) * η := mul_le_mul_of_nonneg_right h1 hη.le
        linarith
      have hBhalf : 1 / 2 ≤ b := by linarith
      have hr2Pos : 0 < a ^ 2 + b ^ 2 := by
        have ha2 : 1 ≤ a ^ 2 := by nlinarith
        have hb2 : 0 ≤ b ^ 2 := sq_nonneg b
        linarith
      have hrPos : 0 < r := Real.sqrt_pos.mpr hr2Pos
      have hrSq : r ^ 2 = a ^ 2 + b ^ 2 := Real.sq_sqrt hr2Pos.le
      have hOrthUnit : mInner (fun _ : Fin 2 ↦ (1 : ℝ)) W (orthDir W) = 0 := by
        rw [unit_inner]
        change a * (-b / r) + b * (a / r) = 0
        ring
      have hProjEq : eucProj W (orthDir W) = orthDir W := by
        unfold eucProj mgsProj mgsCoeff
        rw [hOrthUnit, zero_div, zero_smul, sub_zero]
      have hNext0 : eucIter η (k + 1) 0 = a + η * b / r := by
        change (W - η • eucProj W (orthDir W)) 0 = a + η * b / r
        rw [hProjEq]
        simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
        change a - η * (-b / r) = a + η * b / r
        ring
      have hNext1 : eucIter η (k + 1) 1 = b - η * a / r := by
        change (W - η • eucProj W (orthDir W)) 1 = b - η * a / r
        rw [hProjEq]
        simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
        change b - η * (a / r) = b - η * a / r
        ring
      have hA1 : 1 ≤ eucIter η (k + 1) 0 := by
        rw [hNext0]
        have hInc : 0 ≤ η * b / r := div_nonneg (mul_nonneg hη.le (by linarith)) hrPos.le
        linarith
      have hB1 : 1 - ((k + 1 : ℕ) : ℝ) * η ≤ eucIter η (k + 1) 1 := by
        rw [hNext1]
        have haLeR : a ≤ r := by
          rw [← Real.sqrt_sq (by linarith : (0 : ℝ) ≤ a)]
          exact Real.sqrt_le_sqrt (by linarith [sq_nonneg b])
        have hRatio : a / r ≤ 1 := (div_le_one hrPos).mpr haLeR
        have hStepLe : η * a / r ≤ η := by
          calc
            η * a / r = η * (a / r) := by ring
            _ ≤ η * 1 := mul_le_mul_of_nonneg_left hRatio hη.le
            _ = η := mul_one η
        push_cast
        linarith
      have hR2next :
          eucIter η (k + 1) 0 ^ 2 + eucIter η (k + 1) 1 ^ 2 =
            2 + ((k + 1 : ℕ) : ℝ) * η ^ 2 := by
        rw [hNext0, hNext1]
        have hId :
            (a + η * b / r) ^ 2 + (b - η * a / r) ^ 2 =
              (a ^ 2 + b ^ 2) + η ^ 2 * ((a ^ 2 + b ^ 2) / r ^ 2) := by
          field_simp [hrPos.ne']
          ring
        rw [hId, hrSq, div_self hr2Pos.ne', mul_one, hR2]
        push_cast
        ring
      have hrLe : r ≤ 3 / 2 := by
        have hkEta2 : (k : ℝ) * η ^ 2 ≤ 1 / 4 := by
          have h1 : (k : ℝ) * η ^ 2 = ((k : ℝ) * η) * η := by ring
          rw [h1]
          have hkNonneg : 0 ≤ (k : ℝ) * η := by positivity
          calc
            ((k : ℝ) * η) * η ≤ (1 / 2) * (1 / 2) :=
              mul_le_mul hkLe hηHalf hη.le (by norm_num)
            _ = 1 / 4 := by norm_num
        have hSqLe : a ^ 2 + b ^ 2 ≤ (3 / 2 : ℝ) ^ 2 := by
          have : a ^ 2 + b ^ 2 = 2 + (k : ℝ) * η ^ 2 := hR2
          linarith
        rw [show (3 / 2 : ℝ) = Real.sqrt ((3 / 2 : ℝ) ^ 2) by
          rw [Real.sqrt_sq (by norm_num)]]
        exact Real.sqrt_le_sqrt hSqLe
      have hFracGe : 1 / 3 ≤ a * b / r := by
        rw [le_div_iff₀ hrPos]
        have hab : 1 / 2 ≤ a * b := by
          calc
            (1 / 2 : ℝ) = 1 * (1 / 2) := by ring
            _ ≤ a * b := mul_le_mul hA hBhalf (by norm_num) (by linarith)
        linarith
      have hStepLeak :
          mSq (anisoWt κ) W + (2 / 3) * η * (κ - 1) ≤
            mSq (anisoWt κ) (eucIter η (k + 1)) := by
        unfold mSq
        rw [aniso_inner, aniso_inner, hNext0, hNext1]
        have hQuad :
            κ * (a + η * b / r) * (a + η * b / r) + (b - η * a / r) * (b - η * a / r) =
              (κ * a * a + b * b) + 2 * η * (κ - 1) * (a * b / r) +
                η ^ 2 * (κ * (b / r) ^ 2 + (a / r) ^ 2) := by
          ring
        rw [hQuad]
        have hκPos : 0 < κ := by linarith
        have hSecNonneg : 0 ≤ η ^ 2 * (κ * (b / r) ^ 2 + (a / r) ^ 2) := by positivity
        have hCoeffPos : 0 ≤ 2 * η * (κ - 1) := by
          have : 0 < κ - 1 := by linarith
          positivity
        have hLinGe : (2 / 3) * η * (κ - 1) ≤ 2 * η * (κ - 1) * (a * b / r) := by
          calc
            (2 / 3) * η * (κ - 1) = (2 * η * (κ - 1)) * (1 / 3) := by ring
            _ ≤ (2 * η * (κ - 1)) * (a * b / r) := mul_le_mul_of_nonneg_left hFracGe hCoeffPos
        linarith
      have hLeakNext :
          mSq (anisoWt κ) (eucIter η 0) + (2 / 3) * η * (κ - 1) * ((k + 1 : ℕ) : ℝ) ≤
            mSq (anisoWt κ) (eucIter η (k + 1)) := by
        have hCast :
            (2 / 3) * η * (κ - 1) * ((k + 1 : ℕ) : ℝ) =
              (2 / 3) * η * (κ - 1) * (k : ℝ) + (2 / 3) * η * (κ - 1) := by
          push_cast
          ring
        linarith
      exact ⟨hA1, hB1, hR2next, hLeakNext⟩

/-- **Explicit 2D Counterexample (`euclid_leak`):** Under anisotropic metric `M = diag(κ, 1)` with
condition number `κ > 1`:
1. On `W₀ = (1, 1)`, `O₀ = (-1, 1)`, Euclidean Gram–Schmidt has nonzero metric inner product
   `⟨W₀, Õ^euc⟩_M = -(κ - 1)` (while `MetricGS` has exact `0`), causing exact first-order metric
   norm leakage `+2 η (κ - 1)` (while `MetricGS` has zero first-order growth and second-order term
   `4 κ / (κ + 1) < 4` independent of `κ`).
2. Iterating against the bounded unit Euclidean-orthogonal adversary `orthDir` (`‖O_t‖_M² ≤ κ`)
   causes strict linear `Ω(t η (κ - 1))` metric norm-squared leakage over all `T` with
   `T η ≤ 1/2`. -/
theorem euclid_leak {κ η : ℝ} (hκ : 1 < κ) (hη : 0 < η) :
    let w := anisoWt κ
    let W₀ := pairVec 1 1
    let O₀ := pairVec (-1) 1
    mInner w W₀ (eucProj W₀ O₀) = -(κ - 1) ∧
      mInner w W₀ (eucProj W₀ O₀) ≠ 0 ∧
      mInner w W₀ (mgsProj w W₀ O₀) = 0 ∧
      mSq w (eucStep η W₀ O₀) = mSq w W₀ + 2 * η * (κ - 1) + η ^ 2 * (κ + 1) ∧
      mSq w (mgsStep w η W₀ O₀) = mSq w W₀ + η ^ 2 * (4 * κ / (κ + 1)) ∧
      (∀ T : ℕ, η ≤ 1 / 2 → (T : ℝ) * η ≤ 1 / 2 →
        (∀ t, t ≤ T → mSq w (orthDir (eucIter η t)) ≤ κ) ∧
          mSq w (eucIter η 0) + (2 / 3) * η * (κ - 1) * (T : ℝ) ≤
            mSq w (eucIter η T)) := by
  intro w W₀ O₀
  have hUnitOrth : mInner (fun _ : Fin 2 ↦ (1 : ℝ)) W₀ O₀ = 0 := by
    rw [unit_inner]
    change (1 : ℝ) * (-1) + 1 * 1 = 0
    ring
  have hEucId : eucProj W₀ O₀ = O₀ := by
    unfold eucProj mgsProj mgsCoeff
    rw [hUnitOrth, zero_div, zero_smul, sub_zero]
  have hLeakInner : mInner w W₀ (eucProj W₀ O₀) = -(κ - 1) := by
    rw [hEucId]
    change mInner (anisoWt κ) W₀ O₀ = -(κ - 1)
    rw [aniso_inner]
    change κ * 1 * (-1) + 1 * 1 = -(κ - 1)
    ring
  have hLeakNe : mInner w W₀ (eucProj W₀ O₀) ≠ 0 := by
    rw [hLeakInner]
    linarith
  have hW0Sq : mSq w W₀ = κ + 1 := by
    unfold mSq
    change mInner (anisoWt κ) W₀ W₀ = κ + 1
    rw [aniso_inner]
    change κ * 1 * 1 + 1 * 1 = κ + 1
    ring
  have hO0Sq : mSq w O₀ = κ + 1 := by
    unfold mSq
    change mInner (anisoWt κ) O₀ O₀ = κ + 1
    rw [aniso_inner]
    change κ * (-1) * (-1) + 1 * 1 = κ + 1
    ring
  have hW0Pos : 0 < mSq w W₀ := by
    rw [hW0Sq]
    linarith
  obtain ⟨hMgsOrth, _, _, hMgsPyth⟩ := mgs_pythag w η (κ + 1) W₀ O₀ hW0Pos hO0Sq.le
  have hEucStep : mSq w (eucStep η W₀ O₀) = mSq w W₀ + 2 * η * (κ - 1) + η ^ 2 * (κ + 1) := by
    rw [eucStep, sq_sub, inner_smul, sq_smul, hLeakInner, hEucId, hO0Sq]
    ring
  have hMgsStep : mSq w (mgsStep w η W₀ O₀) = mSq w W₀ + η ^ 2 * (4 * κ / (κ + 1)) := by
    rw [hMgsPyth]
    have hProjSq : mSq w (mgsProj w W₀ O₀) = 4 * κ / (κ + 1) := by
      have hInner0 : mInner w W₀ O₀ = -(κ - 1) := by
        rw [← hEucId]
        exact hLeakInner
      rw [mgsProj, sq_sub, inner_smul, inner_comm w O₀ W₀, sq_smul, mgsCoeff, hInner0,
        hW0Sq, hO0Sq]
      have hk1 : κ + 1 ≠ 0 := by linarith
      field_simp [hk1]
      ring
    rw [hProjSq]
  refine ⟨hLeakInner, hLeakNe, hMgsOrth, hEucStep, hMgsStep, ?_⟩
  intro T hηHalf hTη
  refine ⟨?_, (euc_invar hκ hη hηHalf hTη T le_rfl).2.2.2⟩
  intro t ht
  obtain ⟨hA, _, _, _⟩ := euc_invar hκ hη hηHalf hTη t ht
  set W := eucIter η t
  set a := W 0
  set b := W 1
  set r := Real.sqrt (a ^ 2 + b ^ 2)
  have hr2Pos : 0 < a ^ 2 + b ^ 2 := by
    have ha2 : 1 ≤ a ^ 2 := by nlinarith
    linarith [sq_nonneg b]
  have hrSq : r ^ 2 = a ^ 2 + b ^ 2 := Real.sq_sqrt hr2Pos.le
  unfold mSq
  change mInner (anisoWt κ) (orthDir W) (orthDir W) ≤ κ
  rw [aniso_inner]
  change κ * (-b / r) * (-b / r) + (a / r) * (a / r) ≤ κ
  have hEq :
      κ * (-b / r) * (-b / r) + (a / r) * (a / r) = (κ * b ^ 2 + a ^ 2) / (a ^ 2 + b ^ 2) := by
    have hrPos : 0 < r := Real.sqrt_pos.mpr hr2Pos
    calc
      κ * (-b / r) * (-b / r) + (a / r) * (a / r) = (κ * b ^ 2 + a ^ 2) / r ^ 2 := by
        field_simp [hrPos.ne']
      _ = (κ * b ^ 2 + a ^ 2) / (a ^ 2 + b ^ 2) := by rw [hrSq]
  rw [hEq, div_le_iff₀ hr2Pos]
  nlinarith [sq_nonneg a]

end

end BauxResearch.Bench.MetricGs
