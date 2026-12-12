import BauxResearch.Bench.Setups.HyperRate

/-!
# Certified ε-Complexity Upper Bounds for Hyperbolic O2NC and Polar Express

Proves both sealed ε-complexity theorems against `BauxResearch.Bench.Setups.HyperRate`:

1. `detUpper : UpperBound detSpec detBudget`: certifies the deterministic 1-eval/step
   `O(Δ · L^{1/2} · L₂^{1/4} · ε^{-7/4})` query complexity from `HyperFaml.det_rate` together with
   exact token-level and window-averaged log-loss stability from
   `Forward.LossGeometry.{logitLipschitz, averageBound}`.
2. `polarUpper : UpperBound polarSpec polarBudget`: certifies exact `O(log(1/σ_min) + log log(1/δ))`
   Newton–Schulz odd-cubic iteration complexity via quadratic convergence
   `1 - s_{k+1} = (1 - s_k)² (1 + s_k / 2) ≤ (3 / 2) (1 - s_k)²` and the `HyperFaml.inexact_reg`
   additive defect law.
-/

namespace BauxResearch.Bench.Theorems.HyperRate

noncomputable section

open Matrix
open scoped BigOperators NNReal
open BauxResearch.Bench
open BauxResearch.Bench.Setups.HyperRate
open BauxResearch.Optimization
open BauxResearch.Forward

/-! ### 1. Deterministic 1-Eval/Step Matrix-Smooth Upper Bound (`detUpper`) -/

/-- Select the iterate-norm pair minimizing the observed dual gradient norm over `Fin K`. -/
def bestPair {α : Type} [Inhabited α] : (K : ℕ) → (Fin K → α × ℝ) → α × ℝ
  | 0, _ => (default, 0)
  | 1, h => h ⟨0, Nat.zero_lt_one⟩
  | K + 2, h =>
      let prev := bestPair (K + 1) (fun i ↦ h i.castSucc)
      let last := h (Fin.last (K + 1))
      if last.2 ≤ prev.2 then last else prev

private lemma best_spec {α : Type} [Inhabited α] :
    ∀ (K : ℕ), 0 < K → ∀ (h : Fin K → α × ℝ),
      (∃ i : Fin K, bestPair K h = h i) ∧ (∀ j : Fin K, (bestPair K h).2 ≤ (h j).2)
  | 0, hK, _ => (Nat.lt_irrefl 0 hK).elim
  | 1, _, h => by
      refine ⟨⟨⟨0, Nat.zero_lt_one⟩, rfl⟩, fun j ↦ ?_⟩
      have hj : j = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp j.isLt)
      subst hj
      exact le_rfl
  | K + 2, _, h => by
      have ih := best_spec (K + 1) (Nat.succ_pos K) (fun i ↦ h i.castSucc)
      rcases ih with ⟨⟨i0, hi0⟩, hLe⟩
      simp only [bestPair]
      by_cases hCmp : (h (Fin.last (K + 1))).2 ≤ (bestPair (K + 1) (fun i ↦ h i.castSucc)).2
      · simp only [hCmp, ↓reduceIte]
        refine ⟨⟨Fin.last (K + 1), rfl⟩, fun j ↦ ?_⟩
        by_cases hj : j.val < K + 1
        · exact hCmp.trans (hLe ⟨j.val, hj⟩)
        · have hEq : j = Fin.last (K + 1) := Fin.ext (by simp [Fin.last]; omega)
          rw [hEq]
      · simp only [hCmp, ↓reduceIte]
        refine ⟨⟨i0.castSucc, hi0⟩, fun j ↦ ?_⟩
        by_cases hj : j.val < K + 1
        · exact hLe ⟨j.val, hj⟩
        · have hEq : j = Fin.last (K + 1) := Fin.ext (by simp [Fin.last]; omega)
          rw [hEq]
          exact le_of_not_ge hCmp

/-- Step radius `D` and integer episode length `T` computed strictly from `DetPub`. -/
def detStep (u : DetPub) : ℝ × ℕ :=
  let e4 := u.eps / 4
  let D := e4 ^ ((3 : ℝ) / 4) * u.smooth ^ (-(1 : ℝ) / 2) * u.hess ^ (-(1 : ℝ) / 4)
  let T := Nat.floor (e4 ^ (-(1 : ℝ) / 4) * u.smooth ^ ((1 : ℝ) / 2) * u.hess ^ (-(1 : ℝ) / 4))
  (D, T)

/-- Causal deterministic 1-eval/step O2NC algorithm returning the minimum-gradient iterate. -/
def detAlg (u : DetPub) :
    Algorithm (ℝ × ℕ) (Matrix (Fin u.m) (Fin u.n) ℝ × ℝ) (Matrix (Fin u.m) (Fin u.n) ℝ) where
  query := fun _ _ ↦ detStep u
  output := fun K hist ↦ (bestPair K hist).1

private lemma trace_const {Seed Query Reply Output : Type}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output)
    (q0 : Query) (hQ : ∀ t hist, a.query t hist = q0) :
    ∀ (K : ℕ) (i : Fin K), trace o s a K i = o.answer i.val s q0
  | 0, i => Fin.elim0 i
  | K + 1, i => by
      by_cases hi : i.val < K
      · have hPref := trace_prefix o s a K ⟨i.val, hi⟩
        have hEq : (⟨i.val, Nat.lt_succ_of_lt hi⟩ : Fin (K + 1)) = i := Fin.ext rfl
        rw [← hEq, hPref]
        exact trace_const o s a q0 hQ K ⟨i.val, hi⟩
      · have hLast : i.val = K := by omega
        have hEq : (⟨K, Nat.lt_succ_self K⟩ : Fin (K + 1)) = i := Fin.ext hLast.symm
        rw [← hEq, trace_last, queryAt, hQ]

private lemma floor_half {x : ℝ} (hx : 1 ≤ x) :
    (1 : ℝ) ≤ (Nat.floor x : ℝ) ∧ x / 2 ≤ (Nat.floor x : ℝ) ∧ (Nat.floor x : ℝ) ≤ x := by
  have h0 : 0 ≤ x := by linarith
  have h1 : 1 ≤ Nat.floor x := Nat.le_floor (by simpa using hx)
  have hLe : (Nat.floor x : ℝ) ≤ x := Nat.floor_le h0
  have hLt : x < (Nat.floor x : ℝ) + 1 := Nat.lt_floor_add_one x
  have h1r : (1 : ℝ) ≤ (Nat.floor x : ℝ) := by exact_mod_cast h1
  exact ⟨h1r, by linarith, hLe⟩

/-- Certified deterministic 1-eval/step O2NC upper bound achieving `ε`-stationarity and exact
token/window log-loss Lipschitz stability in `detBudget p = ⌈Δ (ε/4)^{-7/4} L^{1/2} L₂^{1/4}⌉`
oracle evaluations. -/
theorem detUpper : UpperBound detSpec detBudget := by
  refine ⟨detAlg, fun p hVal inst o hAdm ↦ ?_⟩
  dsimp only [detSpec, detBudget] at p hVal inst o hAdm ⊢
  rcases hVal with ⟨hTok, _, hGap, hSm, hHess, hEps, hReg⟩
  rcases hAdm with ⟨_, hGapBnd, hO2nc, hAns⟩
  set e4 : ℝ := p.eps / 4
  have he4 : 0 < e4 := by positivity
  set D : ℝ := e4 ^ ((3 : ℝ) / 4) * p.smooth ^ (-(1 : ℝ) / 2) * p.hess ^ (-(1 : ℝ) / 4)
  set Tr : ℝ := e4 ^ (-(1 : ℝ) / 4) * p.smooth ^ ((1 : ℝ) / 2) * p.hess ^ (-(1 : ℝ) / 4)
  set Mr : ℝ := p.gap * e4 ^ (-(7 : ℝ) / 4) * p.smooth ^ ((1 : ℝ) / 2) * p.hess ^ ((1 : ℝ) / 4)
  have hDpos : 0 < D := by positivity
  have hTrpos : 0 < Tr := by positivity
  have hMrpos : 0 < Mr := by positivity
  have hTrGe1 : 1 ≤ Tr := by
    have h4 : (1 : ℝ) ≤ Tr ^ (4 : ℝ) := by
      have hPow : Tr ^ (4 : ℝ) = p.smooth ^ 2 / (e4 * p.hess) := by
        have h1 : (e4 ^ (-(1 : ℝ) / 4)) ^ (4 : ℝ) = e4⁻¹ := by
          rw [← Real.rpow_mul he4.le]
          norm_num
          exact Real.rpow_neg_one e4
        have h2 : (p.smooth ^ ((1 : ℝ) / 2)) ^ (4 : ℝ) = p.smooth ^ 2 := by
          rw [← Real.rpow_mul hSm.le]
          norm_num
        have h3 : (p.hess ^ (-(1 : ℝ) / 4)) ^ (4 : ℝ) = p.hess⁻¹ := by
          rw [← Real.rpow_mul hHess.le]
          norm_num
          exact Real.rpow_neg_one p.hess
        simp only [Tr]
        rw [Real.mul_rpow (by positivity) (by positivity),
          Real.mul_rpow (by positivity) (by positivity), h1, h2, h3]
        field_simp
      rw [hPow, one_le_div (by positivity)]
      dsimp only [e4]
      linarith
    by_contra hLt
    push Not at hLt
    have hLt4 : Tr ^ (4 : ℝ) < 1 := by
      calc
        Tr ^ (4 : ℝ) < (1 : ℝ) ^ (4 : ℝ) := Real.rpow_lt_rpow hTrpos.le hLt (by norm_num)
        _ = 1 := Real.one_rpow _
    linarith
  set Ti : ℕ := Nat.floor Tr
  have ⟨hTi1r, hTiHalf, hTiLe⟩ := floor_half hTrGe1
  have hTipos : 0 < Ti := Nat.le_floor (by simpa using hTrGe1)
  set K : ℕ := Nat.ceil Mr
  have hKpos : 0 < K := Nat.ceil_pos.mpr hMrpos
  have hKge : Mr ≤ (K : ℝ) := Nat.le_ceil Mr
  have hKposR : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hKpos
  have hStepEq : detStep p = (D, Ti) := rfl
  set hist := trace o () (detAlg p) K
  have hHist : ∀ i : Fin K,
      hist i = (inst.rollout D Ti i.val, inst.gnorm (inst.rollout D Ti i.val)) := by
    intro i
    have hT := trace_const o () (detAlg p) (detStep p) (fun _ _ ↦ rfl) K i
    rw [show hist i = trace o () (detAlg p) K i from rfl, hT, hAns, hStepEq]
  have hBest := best_spec K hKpos hist
  rcases hBest with ⟨⟨iBest, hiBest⟩, hMin⟩
  have hOutEq : run o () (detAlg p) K = inst.rollout D Ti iBest.val := by
    change (bestPair K hist).1 = inst.rollout D Ti iBest.val
    rw [hiBest, hHist iBest]
  have hBestNorm : (bestPair K hist).2 = inst.gnorm (inst.rollout D Ti iBest.val) := by
    rw [hiBest, hHist iBest]
  have hMinAvg : inst.gnorm (inst.rollout D Ti iBest.val) ≤
      (∑ t : Fin K, inst.gnorm (inst.rollout D Ti t.val)) / (K : ℝ) := by
    rw [le_div_iff₀ hKposR, ← hBestNorm]
    calc
      (bestPair K hist).2 * (K : ℝ) = ∑ _t : Fin K, (bestPair K hist).2 := by
        simp [mul_comm]
      _ ≤ ∑ t : Fin K, (hist t).2 := Finset.sum_le_sum fun t _ ↦ hMin t
      _ = ∑ t : Fin K, inst.gnorm (inst.rollout D Ti t.val) := by
        refine Finset.sum_congr rfl fun t _ ↦ ?_
        rw [hHist t]
  have hDesc := hO2nc D Ti K hDpos hTipos hKpos
  have hTerm1 : (detLoss inst inst.init - detLoss inst inst.opt) / (D * (K : ℝ)) ≤
      p.gap / (D * Mr) := by
    have h1 : (detLoss inst inst.init - detLoss inst inst.opt) / (D * (K : ℝ)) ≤
        p.gap / (D * (K : ℝ)) :=
      div_le_div_of_nonneg_right hGapBnd (by positivity)
    have h2 : p.gap / (D * (K : ℝ)) ≤ p.gap / (D * Mr) :=
      div_le_div_of_nonneg_left hGap.le (by positivity) (mul_le_mul_of_nonneg_left hKge hDpos.le)
    exact h1.trans h2
  have hTerm2 : p.smooth * D / (Ti : ℝ) ≤ 2 * (p.smooth * D / Tr) := by
    have hDiv : p.smooth * D / (Ti : ℝ) ≤ p.smooth * D / (Tr / 2) :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hTiHalf
    have hEq : p.smooth * D / (Tr / 2) = 2 * (p.smooth * D / Tr) := by field_simp
    exact hDiv.trans_eq hEq
  have hTerm3 : p.hess * (Ti : ℝ) ^ 2 * D ^ 2 ≤ p.hess * Tr ^ 2 * D ^ 2 :=
    mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Nat.cast_nonneg Ti) hTiLe 2) hHess.le)
      (sq_nonneg D)
  have hRate := HyperFaml.det_rate hGap hSm hHess (show 0 < (3 / 4 : ℝ) * p.eps by positivity)
  have hE3eq : ((3 / 4 : ℝ) * p.eps) / 3 = e4 := by dsimp only [e4]; ring
  have hRate' : p.gap / (D * Mr) + p.smooth * D / Tr + p.hess * Tr ^ 2 * D ^ 2 =
      (3 / 4 : ℝ) * p.eps := by
    simpa only [hE3eq, D, Tr, Mr] using hRate
  have hMid : p.smooth * D / Tr = e4 := by
    have hMul : p.smooth * D = e4 * Tr := by
      have r1 : e4 * e4 ^ (-(1 : ℝ) / 4) = e4 ^ ((3 : ℝ) / 4) := by
        calc
          e4 * e4 ^ (-(1 : ℝ) / 4) = e4 ^ (1 : ℝ) * e4 ^ (-(1 : ℝ) / 4) := by rw [Real.rpow_one]
          _ = e4 ^ ((3 : ℝ) / 4) := by rw [← Real.rpow_add he4]; norm_num
      have r2 : p.smooth * p.smooth ^ (-(1 : ℝ) / 2) = p.smooth ^ ((1 : ℝ) / 2) := by
        calc
          p.smooth * p.smooth ^ (-(1 : ℝ) / 2) =
              p.smooth ^ (1 : ℝ) * p.smooth ^ (-(1 : ℝ) / 2) := by rw [Real.rpow_one]
          _ = p.smooth ^ ((1 : ℝ) / 2) := by rw [← Real.rpow_add hSm]; norm_num
      calc
        p.smooth * D = e4 ^ ((3 : ℝ) / 4) * (p.smooth * p.smooth ^ (-(1 : ℝ) / 2)) *
            p.hess ^ (-(1 : ℝ) / 4) := by simp only [D]; ring
        _ = (e4 * e4 ^ (-(1 : ℝ) / 4)) * p.smooth ^ ((1 : ℝ) / 2) *
            p.hess ^ (-(1 : ℝ) / 4) := by rw [r1, r2]
        _ = e4 * Tr := by simp only [Tr]; ring
    rw [hMul]
    field_simp [hTrpos.ne']
  have hSumEps : p.gap / (D * Mr) + 2 * (p.smooth * D / Tr) + p.hess * Tr ^ 2 * D ^ 2 = p.eps := by
    dsimp only [e4] at hMid
    linarith only [hRate', hMid]
  refine ⟨?_, ?_, ?_⟩
  · rw [hOutEq]
    linarith
  · intro tok W'
    have hLip := LossGeometry.logitLipschitz (inst.targets tok)
    have hDist := hLip.dist_le_mul (inst.logits (run o () (detAlg p) K) tok) (inst.logits W' tok)
    simpa [Real.dist_eq] using hDist
  · intro W' r hLog
    have hAvg := LossGeometry.averageBound
      (inst.logits (run o () (detAlg p) K)) (inst.logits W') inst.targets
      (fun _ ↦ (p.logitLip : ℝ) * r) hLog
    have hTokPos : (0 : ℝ) < (p.tokens : ℝ) := Nat.cast_pos.mpr hTok
    have hConst : average (fun _ : Fin p.tokens ↦ (p.logitLip : ℝ) * r) = (p.logitLip : ℝ) * r := by
      unfold average
      simp [Finset.sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ hTokPos.ne']
    simpa only [detLoss, hConst, mul_assoc] using hAvg

/-! ### 2. `k`-Step Odd-Polynomial Polar Express Upper Bound (`polarUpper`) -/

/-- Newton–Schulz odd cubic coefficients `(3 / 2, -1 / 2, 0)`. -/
def cubicCoeff : ℝ × ℝ × ℝ := (3 / 2, -(1 / 2), 0)

/-- Scalar Newton–Schulz odd cubic contraction `s ↦ (3 / 2) s - (1 / 2) s³`. -/
def cubicMap (s : ℝ) : ℝ := (3 / 2) * s - (1 / 2) * s ^ 3

/-- Causal anytime Newton–Schulz Polar Express algorithm using only `PolarPub`. -/
def polarAlg (u : PolarPub) :
    Algorithm (List (ℝ × ℝ × ℝ))
      (Fin u.horizon → Matrix (Fin u.m) (Fin u.n) ℝ)
      (Fin u.horizon → Matrix (Fin u.m) (Fin u.n) ℝ) where
  query := fun t _ ↦ List.replicate t cubicCoeff
  output := fun T hist ↦
    if hT : 0 < T then hist ⟨T - 1, Nat.sub_lt hT Nat.zero_lt_one⟩ else fun _ ↦ 0

private lemma cubic_eval (s : ℝ) : oddEval cubicCoeff s = cubicMap s := by
  simp only [oddEval, cubicCoeff, cubicMap]
  ring

private lemma cubic_rep : ∀ (k : ℕ) (s : ℝ),
    oddCompose (List.replicate k cubicCoeff) s = cubicMap^[k] s
  | 0, _ => rfl
  | k + 1, s => by
      simp only [List.replicate_succ, oddCompose, cubic_eval, Function.iterate_succ_apply]
      exact cubic_rep k (cubicMap s)

/-- Exact cubic defect identity `1 - f(s) = (1 - s)² (1 + s / 2)`. -/
theorem cubic_id (s : ℝ) : 1 - cubicMap s = (1 - s) ^ 2 * (1 + s / 2) := by
  unfold cubicMap
  ring

/-- Quadratic convergence inequality `1 - f(s) ≤ (3 / 2) (1 - s)²` on `s ≤ 1`. -/
theorem cubic_quad {s : ℝ} (hs : s ≤ 1) : 1 - cubicMap s ≤ (3 / 2) * (1 - s) ^ 2 := by
  rw [cubic_id]
  nlinarith [sq_nonneg (1 - s)]

private lemma cubic_step {s : ℝ} (h0 : 0 < s) (h1 : s ≤ 1) :
    s ≤ cubicMap s ∧ cubicMap s ≤ 1 := by
  have hGe : 0 ≤ cubicMap s - s := by
    have : cubicMap s - s = (1 / 2) * s * (1 - s) * (1 + s) := by unfold cubicMap; ring
    rw [this]
    exact mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) h0.le) (by linarith)) (by linarith)
  have hLe : 0 ≤ 1 - cubicMap s := by
    rw [cubic_id]
    nlinarith [sq_nonneg (1 - s)]
  exact ⟨by linarith, by linarith⟩

private lemma cubic_iter {s : ℝ} (h0 : 0 < s) (h1 : s ≤ 1) :
    ∀ k : ℕ, s ≤ cubicMap^[k] s ∧ cubicMap^[k] s ≤ 1
  | 0 => ⟨le_rfl, h1⟩
  | k + 1 => by
      have ⟨hk0, hk1⟩ := cubic_iter h0 h1 k
      have hStep := cubic_step (lt_of_lt_of_le h0 hk0) hk1
      rw [Function.iterate_succ_apply']
      exact ⟨hk0.trans hStep.1, hStep.2⟩

private lemma cubic_mono {x y : ℝ} (hx0 : 0 ≤ x) (hxy : x ≤ y) (hy1 : y ≤ 1) :
    cubicMap x ≤ cubicMap y := by
  have hDiff : cubicMap y - cubicMap x = (1 / 2) * (y - x) * (3 - (y ^ 2 + y * x + x ^ 2)) := by
    unfold cubicMap
    ring
  have hy0 : 0 ≤ y := hx0.trans hxy
  have hx1 : x ≤ 1 := hxy.trans hy1
  have h3 : 0 ≤ 3 - (y ^ 2 + y * x + x ^ 2) := by nlinarith
  have hNonneg : 0 ≤ cubicMap y - cubicMap x := by
    rw [hDiff]
    nlinarith
  linarith

private lemma cubic_imono {x y : ℝ} (hx0 : 0 < x) (hxy : x ≤ y) (hy1 : y ≤ 1) :
    ∀ k : ℕ, cubicMap^[k] x ≤ cubicMap^[k] y
  | 0 => hxy
  | k + 1 => by
      have ih := cubic_imono hx0 hxy hy1 k
      have ⟨hxk0, _⟩ := cubic_iter hx0 (hxy.trans hy1) k
      have ⟨_, hyk1⟩ := cubic_iter (lt_of_lt_of_le hx0 hxy) hy1 k
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      exact cubic_mono (lt_of_lt_of_le hx0 hxk0).le ih hyk1

private lemma cubic_grow {s : ℝ} (h0 : 0 < s) (hHalf : s ≤ 1 / 2) :
    (11 / 8 : ℝ) * s ≤ cubicMap s := by
  have hDiff : cubicMap s - (11 / 8) * s = (1 / 8) * s * (1 - 4 * s ^ 2) := by
    unfold cubicMap
    ring
  have hNonneg : 0 ≤ cubicMap s - (11 / 8) * s := by
    rw [hDiff]
    have h4 : 0 ≤ 1 - 4 * s ^ 2 := by nlinarith
    exact mul_nonneg (mul_nonneg (by norm_num) h0.le) h4
  linarith

private lemma phase_ind {s : ℝ} (h0 : 0 < s) (h1 : s ≤ 1) :
    ∀ k : ℕ, (1 / 2 : ℝ) ≤ cubicMap^[k] s ∨ (11 / 8 : ℝ) ^ k * s ≤ cubicMap^[k] s
  | 0 => Or.inr (by simp)
  | k + 1 => by
      have ⟨hk0, hk1⟩ := cubic_iter h0 h1 k
      have hPos : 0 < cubicMap^[k] s := lt_of_lt_of_le h0 hk0
      rw [Function.iterate_succ_apply']
      rcases phase_ind h0 h1 k with hGe | hPow
      · left
        exact hGe.trans (cubic_step hPos hk1).1
      · by_cases hHalf : (1 / 2 : ℝ) ≤ cubicMap^[k] s
        · left
          exact hHalf.trans (cubic_step hPos hk1).1
        · right
          push Not at hHalf
          have hStep := cubic_grow hPos hHalf.le
          calc
            (11 / 8 : ℝ) ^ (k + 1) * s = (11 / 8) * ((11 / 8) ^ k * s) := by
              rw [pow_succ']; ring
            _ ≤ (11 / 8) * cubicMap^[k] s := mul_le_mul_of_nonneg_left hPow (by norm_num)
            _ ≤ cubicMap (cubicMap^[k] s) := hStep

private lemma phase_one {s : ℝ} (h0 : 0 < s) (h1 : s ≤ 1) :
    (1 / 2 : ℝ) ≤ cubicMap^[Nat.ceil (Real.log (1 / (2 * s)) / Real.log (11 / 8))] s := by
  set k1 := Nat.ceil (Real.log (1 / (2 * s)) / Real.log (11 / 8))
  rcases phase_ind h0 h1 k1 with hGe | hPow
  · exact hGe
  · have hLogPos : 0 < Real.log (11 / 8 : ℝ) := Real.log_pos (by norm_num)
    have hK1 : Real.log (1 / (2 * s)) / Real.log (11 / 8) ≤ (k1 : ℝ) := Nat.le_ceil _
    have hMul : Real.log (1 / (2 * s)) ≤ (k1 : ℝ) * Real.log (11 / 8) :=
      (div_le_iff₀ hLogPos).mp hK1
    have hExp : 1 / (2 * s) ≤ (11 / 8 : ℝ) ^ k1 := by
      have h1' : Real.exp (Real.log (1 / (2 * s))) ≤ Real.exp ((k1 : ℝ) * Real.log (11 / 8)) :=
        Real.exp_le_exp.mpr hMul
      rw [Real.exp_log (by positivity), Real.exp_nat_mul, Real.exp_log (by norm_num)] at h1'
      exact h1'
    have hHalf : (1 / 2 : ℝ) ≤ (11 / 8 : ℝ) ^ k1 * s := by
      have hMulS := mul_le_mul_of_nonneg_right hExp h0.le
      have hEq : (1 / (2 * s)) * s = 1 / 2 := by field_simp [h0.ne']
      linarith
    exact hHalf.trans hPow

private lemma quad_pow {s : ℝ} (hHalf : (1 / 2 : ℝ) ≤ s) (h1 : s ≤ 1) :
    ∀ j : ℕ, (3 / 2 : ℝ) * (1 - cubicMap^[j] s) ≤ (3 / 4 : ℝ) ^ (2 ^ j)
  | 0 => by simp; linarith
  | j + 1 => by
      have ih := quad_pow hHalf h1 j
      have ⟨_, hjk1⟩ := cubic_iter (by linarith) h1 j
      have hNonneg : 0 ≤ (3 / 2 : ℝ) * (1 - cubicMap^[j] s) := by linarith
      rw [Function.iterate_succ_apply']
      have hQ := cubic_quad hjk1
      have hSq : ((3 / 2 : ℝ) * (1 - cubicMap^[j] s)) ^ 2 ≤ ((3 / 4 : ℝ) ^ (2 ^ j)) ^ 2 :=
        pow_le_pow_left₀ hNonneg ih 2
      have hPowEq : ((3 / 4 : ℝ) ^ (2 ^ j)) ^ 2 = (3 / 4 : ℝ) ^ (2 ^ (j + 1)) := by
        rw [← pow_mul, pow_succ]
      rw [hPowEq] at hSq
      nlinarith

private lemma phase_two {s δ : ℝ} (hHalf : (1 / 2 : ℝ) ≤ s) (h1 : s ≤ 1) (hδ : 0 < δ) :
    1 - cubicMap^[Nat.ceil
      (Real.log (max 1 (Real.log (2 / (3 * δ)) / Real.log (4 / 3))) / Real.log 2)] s ≤ δ := by
  set k2 := Nat.ceil (Real.log (max 1 (Real.log (2 / (3 * δ)) / Real.log (4 / 3))) / Real.log 2)
  by_cases hBig : (1 / 2 : ℝ) ≤ δ
  · have ⟨hGe, _⟩ := cubic_iter (by linarith) h1 k2
    linarith
  · push Not at hBig
    have hLog43 : 0 < Real.log (4 / 3 : ℝ) := Real.log_pos (by norm_num)
    have hLog2 : 0 < Real.log (2 : ℝ) := Real.log_pos (by norm_num)
    have hRatioGt : (4 / 3 : ℝ) < 2 / (3 * δ) := by
      rw [lt_div_iff₀ (by positivity)]
      linarith
    have hLogGt : Real.log (4 / 3 : ℝ) < Real.log (2 / (3 * δ)) :=
      Real.log_lt_log (by norm_num) hRatioGt
    set r : ℝ := Real.log (2 / (3 * δ)) / Real.log (4 / 3)
    have hrGt1 : 1 < r := (one_lt_div hLog43).mpr hLogGt
    have hMax : max 1 r = r := max_eq_right hrGt1.le
    have hK2 : Real.log r / Real.log 2 ≤ (k2 : ℝ) := by
      simpa only [k2, r, hMax] using
        Nat.le_ceil (Real.log (max 1 (Real.log (2 / (3 * δ)) / Real.log (4 / 3))) / Real.log 2)
    have hMul2 : Real.log r ≤ (k2 : ℝ) * Real.log 2 := (div_le_iff₀ hLog2).mp hK2
    have hPow2 : r ≤ ((2 ^ k2 : ℕ) : ℝ) := by
      have h1' : Real.exp (Real.log r) ≤ Real.exp ((k2 : ℝ) * Real.log 2) :=
        Real.exp_le_exp.mpr hMul2
      rw [Real.exp_log (by linarith), Real.exp_nat_mul, Real.exp_log (by norm_num)] at h1'
      simpa using h1'
    have hMul43 : Real.log (2 / (3 * δ)) ≤ ((2 ^ k2 : ℕ) : ℝ) * Real.log (4 / 3) := by
      have hrEq : r * Real.log (4 / 3) = Real.log (2 / (3 * δ)) :=
        div_mul_cancel₀ _ hLog43.ne'
      have hStep := mul_le_mul_of_nonneg_right hPow2 hLog43.le
      linarith
    have hPow43 : 2 / (3 * δ) ≤ (4 / 3 : ℝ) ^ (2 ^ k2) := by
      have h1' : Real.exp (Real.log (2 / (3 * δ))) ≤
          Real.exp (((2 ^ k2 : ℕ) : ℝ) * Real.log (4 / 3)) :=
        Real.exp_le_exp.mpr hMul43
      rw [Real.exp_log (by positivity), Real.exp_nat_mul, Real.exp_log (by norm_num)] at h1'
      exact h1'
    have hPow34 : (3 / 4 : ℝ) ^ (2 ^ k2) ≤ (3 / 2) * δ := by
      have hInv : ((4 / 3 : ℝ) ^ (2 ^ k2))⁻¹ = (3 / 4 : ℝ) ^ (2 ^ k2) := by
        rw [← inv_pow]
        norm_num
      have hPos43 : 0 < (4 / 3 : ℝ) ^ (2 ^ k2) := by positivity
      rw [← hInv, inv_le_comm₀ hPos43 (by positivity)]
      have hEq : ((3 / 2) * δ)⁻¹ = 2 / (3 * δ) := by field_simp
      linarith
    have hQ := quad_pow hHalf h1 k2
    linarith

/-- Certified `k`-step Polar Express spectral conditioning upper bound: Newton–Schulz odd cubic
iteration drives `|1 - s_k| ≤ δ` for every singular value in `[σ_min, 1]` and certifies the
`HyperFaml.inexact_reg` additive defect law in `O(log(1/σ_min) + log log(1/δ))` iterations. -/
theorem polarUpper : UpperBound polarSpec polarBudget := by
  refine ⟨polarAlg, fun p hVal inst o hAdm ↦ ?_⟩
  dsimp only [polarSpec, polarBudget] at p hVal inst o hAdm ⊢
  rcases hVal with ⟨_, hSig0, hSig1, hDel0⟩
  rcases hAdm with ⟨hSpec, hErr, hAns⟩
  set k1 := Nat.ceil (Real.log (1 / (2 * p.sigMin)) / Real.log (11 / 8))
  set k2 := Nat.ceil (Real.log (max 1 (Real.log (2 / (3 * p.delta)) / Real.log (4 / 3))) /
    Real.log 2)
  have hKeq : 1 + k1 + k2 = (k1 + k2) + 1 := by omega
  set sched : List (ℝ × ℝ × ℝ) := List.replicate (k1 + k2) cubicCoeff
  have hLast : run o () (polarAlg p) (1 + k1 + k2) =
      fun i ↦ inst.exact i.val + inst.err sched i.val := by
    rw [hKeq]
    have hOut : run o () (polarAlg p) ((k1 + k2) + 1) =
        trace o () (polarAlg p) ((k1 + k2) + 1) ⟨k1 + k2, Nat.lt_succ_self (k1 + k2)⟩ := by
      change (if hT : 0 < (k1 + k2) + 1 then
        trace o () (polarAlg p) ((k1 + k2) + 1)
          ⟨(k1 + k2) + 1 - 1, Nat.sub_lt hT Nat.zero_lt_one⟩
        else fun _ ↦ 0) = _
      simp only [Nat.succ_pos, ↓reduceDIte, Nat.add_sub_cancel]
    rw [hOut, trace_last, hAns]
    have hTake : (queryAt o () (polarAlg p) (k1 + k2)).take (k1 + k2) = sched := by
      simp only [queryAt, polarAlg, sched, List.take_replicate, min_self]
    rw [hTake]
  have hCond : ∀ i : Fin p.rank, |1 - oddCompose sched (inst.sig i)| ≤ p.delta := by
    intro i
    rcases hSpec i with ⟨hLo, hHi⟩
    rw [show sched = List.replicate (k1 + k2) cubicCoeff from rfl, cubic_rep]
    have hIter1 := cubic_iter hSig0 hSig1 k1
    have hHalf : (1 / 2 : ℝ) ≤ cubicMap^[k1] p.sigMin := phase_one hSig0 hSig1
    have hSigMin : 1 - cubicMap^[k1 + k2] p.sigMin ≤ p.delta := by
      have hComp : cubicMap^[k1 + k2] p.sigMin = cubicMap^[k2] (cubicMap^[k1] p.sigMin) := by
        rw [Nat.add_comm, Function.iterate_add_apply]
      rw [hComp]
      exact phase_two hHalf hIter1.2 hDel0
    have hMono := cubic_imono hSig0 hLo hHi (k1 + k2)
    have hUpper := (cubic_iter (lt_of_lt_of_le hSig0 hLo) hHi (k1 + k2)).2
    have hNonneg : 0 ≤ 1 - cubicMap^[k1 + k2] (inst.sig i) := by linarith
    rw [abs_of_nonneg hNonneg]
    linarith
  refine ⟨sched, hLast, hCond, fun U ↦ ?_⟩
  exact HyperFaml.inexact_reg p.horizon inst.grad inst.exact (inst.err sched) U p.delta p.rad
    inst.gnorm (hErr sched p.delta hCond)

end

end BauxResearch.Bench.Theorems.HyperRate
