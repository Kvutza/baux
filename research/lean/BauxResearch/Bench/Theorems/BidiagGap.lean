import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic
import BauxResearch.Bench.Setups.BidiagGap

/-!
# Benchmark Theorems: Biased Relative-Error `0-W^T` Pullback & Bi-Diagonal Gap

Proves the baseline linear-convergence upper bound (`bidiagUpper`) and non-vacuous query floor
(`bidiagLower`) on the open-frontier setup `bidiagSpec`:

- **Parameter-free causal descent (`bidiagAlg`):** Uses ONLY `(dim, smooth, initPt)` from
  `BidiagPub` to take step `x_{t+1} = x_t - (1 / L) g_t`, never observing `α`, `μ`, `f⋆`, `Δ₀`,
  or `ε`.
- **Exact relative-error contraction (`step_drop`):** Because
  `2 ⟨∇f(x), g⟩ - ‖g‖² = ‖∇f(x)‖² - ‖g - ∇f(x)‖² ≥ (1 - α²) ‖∇f(x)‖²`,
  the `μ`-PL inequality yields exact geometric decay
  `f(x_{t+1}) - f⋆ ≤ (1 - (1 - α²) μ / L) (f(x_t) - f⋆)` for every `0 ≤ α < 1`.
- **Baseline complexity (`bidiagUpper`):** Certifies `f(x_T) - f⋆ ≤ ε` within
  `⌈(L / ((1 - α²) μ)) log(Δ₀ / ε)⌉` queries.
- **Query floor (`bidiagLower`):** Constructs explicit `L`-smooth `μ`-PL quadratic instances
  showing any target `ε < Δ₀` strictly requires at least one oracle call.
-/

namespace BauxResearch.Bench.BidiagGap

open BauxResearch.Bench

noncomputable section

/-- Single `1 / L` biased-pullback gradient step on `EuclideanSpace ℝ (Fin d)`. -/
def gdStep {d : ℕ} (smooth : ℝ) (x g : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  x - (1 / smooth) • g

/-- Causal `T`-step iterate reconstructed strictly from `(smooth, init)` and the reply trace. -/
def gdFold {d : ℕ} (smooth : ℝ) (init : EuclideanSpace ℝ (Fin d)) :
    (T : ℕ) → (Fin T → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d)
  | 0, _ => init
  | T + 1, hist =>
      gdStep smooth
        (gdFold smooth init T (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
        (hist ⟨T, Nat.lt_succ_self T⟩)

/-- Anytime, parameter-free `1 / L` descent algorithm observing only `BidiagPub`. -/
def bidiagAlg (pub : BidiagPub) :
    Algorithm (EuclideanSpace ℝ (Fin pub.dim))
      (EuclideanSpace ℝ (Fin pub.dim))
      (EuclideanSpace ℝ (Fin pub.dim)) where
  query t hist := gdFold pub.smooth pub.initPt t hist
  output T hist := gdFold pub.smooth pub.initPt T hist

private lemma step_drop (p : BidiagParams) (hValid : bidiagSpec.valid p)
    (inst : BidiagInst p) (x g : EuclideanSpace ℝ (Fin p.pub.dim))
    (hBias : ‖g - inst.grad x‖ ≤ p.bias * ‖inst.grad x‖) :
    inst.obj (gdStep p.pub.smooth x g) - inst.optVal ≤
      (1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth) * (inst.obj x - inst.optVal) := by
  rcases hValid with ⟨_, hL, hMu, _, hAlpha0, hAlpha1, _, _⟩
  set grad := inst.grad x
  set y := gdStep p.pub.smooth x g
  have hDiff : y - x = -((1 / p.pub.smooth) • g) := by
    simp [y, gdStep]
  have hSmooth := inst.hSmooth x y
  rw [hDiff] at hSmooth
  have hInner :
      inner ℝ grad (-((1 / p.pub.smooth) • g)) = -(1 / p.pub.smooth) * inner ℝ grad g := by
    rw [inner_neg_right, inner_smul_right]
    ring
  have hNorm :
      ‖-((1 / p.pub.smooth) • g)‖ ^ 2 = (1 / p.pub.smooth) ^ 2 * ‖g‖ ^ 2 := by
    rw [norm_neg, norm_smul, Real.norm_of_nonneg (by positivity), mul_pow]
  rw [hInner, hNorm] at hSmooth
  have hSubSq : ‖g - grad‖ ^ 2 = ‖g‖ ^ 2 - 2 * inner ℝ grad g + ‖grad‖ ^ 2 := by
    have h := norm_sub_sq_real g grad
    rw [real_inner_comm] at h
    exact h
  have hBiasSq : ‖g - grad‖ ^ 2 ≤ p.bias ^ 2 * ‖grad‖ ^ 2 := by
    have h1 : ‖g - grad‖ ^ 2 ≤ (p.bias * ‖grad‖) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hBias 2
    linarith [mul_pow p.bias ‖grad‖ 2]
  have hQuad :
      -(1 / p.pub.smooth) * inner ℝ grad g +
          (p.pub.smooth / 2) * ((1 / p.pub.smooth) ^ 2 * ‖g‖ ^ 2) =
        -(1 / (2 * p.pub.smooth)) * (‖grad‖ ^ 2 - ‖g - grad‖ ^ 2) := by
    have hLne : p.pub.smooth ≠ 0 := hL.ne'
    rw [hSubSq]
    field_simp [hLne]
    ring
  have hOneSub : 0 ≤ 1 - p.bias ^ 2 := by nlinarith
  have hPl := inst.hPl x
  have hDrop :
      (1 - p.bias ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal)) ≤
        ‖grad‖ ^ 2 - ‖g - grad‖ ^ 2 := by
    have h1 :
        (1 - p.bias ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal)) ≤
          (1 - p.bias ^ 2) * ‖grad‖ ^ 2 :=
      mul_le_mul_of_nonneg_left hPl hOneSub
    linarith
  have hScaled :
      (1 / (2 * p.pub.smooth)) *
          ((1 - p.bias ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal))) ≤
        (1 / (2 * p.pub.smooth)) * (‖grad‖ ^ 2 - ‖g - grad‖ ^ 2) :=
    mul_le_mul_of_nonneg_left hDrop (by positivity)
  have hFactor :
      (1 / (2 * p.pub.smooth)) *
          ((1 - p.bias ^ 2) * (2 * p.plConst * (inst.obj x - inst.optVal))) =
        ((1 - p.bias ^ 2) * p.plConst / p.pub.smooth) * (inst.obj x - inst.optVal) := by
    have hLne : p.pub.smooth ≠ 0 := hL.ne'
    field_simp [hLne]
  rw [add_assoc, hQuad] at hSmooth
  linarith

private lemma iter_drop (p : BidiagParams) (hValid : bidiagSpec.valid p)
    (inst : BidiagInst p)
    (o : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (EuclideanSpace ℝ (Fin p.pub.dim)))
    (hAdm : bidiagSpec.admissible p inst o) :
    ∀ T : ℕ,
      inst.obj (run o () (bidiagAlg p.pub) T) - inst.optVal ≤
        (1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth) ^ T *
          (inst.obj p.pub.initPt - inst.optVal)
  | 0 => by
      simp [run, bidiagAlg, gdFold]
  | T + 1 => by
      have ih := iter_drop p hValid inst o hAdm T
      set hist := trace o () (bidiagAlg p.pub) (T + 1)
      have hPrev :
          (fun i : Fin T ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
            trace o () (bidiagAlg p.pub) T := by
        funext i
        exact trace_prefix o () (bidiagAlg p.pub) T i
      have hLast : hist ⟨T, Nat.lt_succ_self T⟩ = o.answer T () (run o () (bidiagAlg p.pub) T) :=
        trace_last o () (bidiagAlg p.pub) T
      have hRunSucc :
          run o () (bidiagAlg p.pub) (T + 1) =
            gdStep p.pub.smooth (run o () (bidiagAlg p.pub) T)
              (o.answer T () (run o () (bidiagAlg p.pub) T)) := by
        change (bidiagAlg p.pub).output (T + 1) hist = _
        simp only [bidiagAlg, gdFold, hPrev, hLast]
        rfl
      rw [hRunSucc]
      have hStep := step_drop p hValid inst (run o () (bidiagAlg p.pub) T)
        (o.answer T () (run o () (bidiagAlg p.pub) T)) (hAdm T () _)
      rcases hValid with ⟨_, hL, hMu, hMuL, hAlpha0, hAlpha1, _, _⟩
      have hRateNonneg : 0 ≤ 1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth := by
        have h1 : (1 - p.bias ^ 2) * p.plConst ≤ p.pub.smooth := by nlinarith
        have h2 : (1 - p.bias ^ 2) * p.plConst / p.pub.smooth ≤ 1 := (div_le_one hL).mpr h1
        linarith
      calc
        inst.obj (gdStep p.pub.smooth (run o () (bidiagAlg p.pub) T)
            (o.answer T () (run o () (bidiagAlg p.pub) T))) - inst.optVal
          ≤ (1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth) *
              (inst.obj (run o () (bidiagAlg p.pub) T) - inst.optVal) := hStep
        _ ≤ (1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth) *
              ((1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth) ^ T *
                (inst.obj p.pub.initPt - inst.optVal)) :=
            mul_le_mul_of_nonneg_left ih hRateNonneg
        _ = (1 - (1 - p.bias ^ 2) * p.plConst / p.pub.smooth) ^ (T + 1) *
              (inst.obj p.pub.initPt - inst.optVal) := by
            rw [pow_succ']
            ring

/-- Baseline upper bound: parameter-free `1 / L` descent achieves `f(x_T) - f⋆ ≤ ε` within
`⌈(L / ((1 - α²) μ)) log(Δ₀ / ε)⌉` queries to any biased relative-error `0-W^T` oracle. -/
theorem bidiagUpper : UpperBound bidiagSpec bidiagBudget := by
  refine ⟨bidiagAlg, ?_⟩
  intro p hValid inst o hAdm
  have hIter := iter_drop p hValid inst o hAdm (bidiagBudget p)
  rcases hValid with ⟨_, hL, hMu, hMuL, hAlpha0, hAlpha1, hGap, hTol⟩
  set c : ℝ := (1 - p.bias ^ 2) * p.plConst / p.pub.smooth
  have hcPos : 0 < c := by
    have h1 : 0 < 1 - p.bias ^ 2 := by nlinarith
    exact div_pos (mul_pos h1 hMu) hL
  have hcLe : c ≤ 1 := by
    have h1 : (1 - p.bias ^ 2) * p.plConst ≤ p.pub.smooth := by nlinarith
    exact (div_le_one hL).mpr h1
  have hQnonneg : 0 ≤ 1 - c := by linarith
  have hPowNonneg : 0 ≤ (1 - c) ^ (bidiagBudget p) := pow_nonneg hQnonneg _
  have hExp : (1 - c) ^ (bidiagBudget p) ≤ Real.exp (-(bidiagBudget p : ℝ) * c) := by
    calc
      (1 - c) ^ (bidiagBudget p) ≤ (Real.exp (-c)) ^ (bidiagBudget p) :=
          pow_le_pow_left₀ hQnonneg (by linarith [Real.add_one_le_exp (-c)]) _
      _ = Real.exp ((bidiagBudget p : ℝ) * (-c)) := (Real.exp_nat_mul (-c) _).symm
      _ = Real.exp (-(bidiagBudget p : ℝ) * c) := by ring_nf
  have hCeil : Real.log (p.initGap / p.tol) / c ≤ (bidiagBudget p : ℝ) :=
    Nat.le_ceil _
  have hLogLe : Real.log (p.initGap / p.tol) ≤ (bidiagBudget p : ℝ) * c :=
    (div_le_iff₀ hcPos).mp hCeil
  have hExpBound : Real.exp (-(bidiagBudget p : ℝ) * c) ≤ p.tol / p.initGap := by
    calc
      Real.exp (-(bidiagBudget p : ℝ) * c) ≤ Real.exp (-Real.log (p.initGap / p.tol)) :=
          Real.exp_le_exp.mpr (by linarith)
      _ = (Real.exp (Real.log (p.initGap / p.tol)))⁻¹ := Real.exp_neg _
      _ = (p.initGap / p.tol)⁻¹ := by rw [Real.exp_log (div_pos hGap hTol)]
      _ = p.tol / p.initGap := inv_div p.initGap p.tol
  calc
    inst.obj (run o () (bidiagAlg p.pub) (bidiagBudget p)) - inst.optVal
      ≤ (1 - c) ^ (bidiagBudget p) * (inst.obj p.pub.initPt - inst.optVal) := hIter
    _ ≤ (1 - c) ^ (bidiagBudget p) * p.initGap :=
        mul_le_mul_of_nonneg_left inst.hInit hPowNonneg
    _ ≤ Real.exp (-(bidiagBudget p : ℝ) * c) * p.initGap :=
        mul_le_mul_of_nonneg_right hExp hGap.le
    _ ≤ (p.tol / p.initGap) * p.initGap :=
        mul_le_mul_of_nonneg_right hExpBound hGap.le
    _ = p.tol := div_mul_cancel₀ p.tol hGap.ne'

private def quadInst (p : BidiagParams) (hValid : bidiagSpec.valid p)
    (center : EuclideanSpace ℝ (Fin p.pub.dim))
    (hRad : ‖p.pub.initPt - center‖ ^ 2 = 2 * p.initGap / p.plConst) : BidiagInst p :=
  { obj := fun x ↦ (p.plConst / 2) * ‖x - center‖ ^ 2
    grad := fun x ↦ p.plConst • (x - center)
    optVal := 0
    hLower := fun x ↦ by
      have hMu := hValid.2.2.1
      positivity
    hInit := by
      have hMu := hValid.2.2.1
      simp only [sub_zero, hRad]
      have hEq : (p.plConst / 2) * (2 * p.initGap / p.plConst) = p.initGap := by
        field_simp [hMu.ne']
      linarith
    hSmooth := fun x y ↦ by
      rcases hValid with ⟨_, _, _, hMuL, _, _, _, _⟩
      have hSplit : y - center = (x - center) + (y - x) := by abel
      rw [hSplit, norm_add_sq_real, inner_smul_left]
      simp only [conj_trivial]
      nlinarith [sq_nonneg ‖y - x‖]
    hPl := fun x ↦ by
      have hMu := hValid.2.2.1
      simp only [sub_zero, norm_smul, Real.norm_of_nonneg hMu.le, mul_pow]
      ring_nf
      exact le_rfl }

/-- Baseline lower bound: any nontrivial target `ε < Δ₀` strictly requires at least one oracle
query on `bidiagSpec` (simultaneously certifying non-vacuity of `bidiagSpec.admissible`). -/
theorem bidiagLower : LowerBound bidiagSpec bidiagFloor := by
  intro make p hValid T hT
  dsimp only [bidiagSpec, bidiagFloor] at p hValid hT ⊢
  have hTolLt : p.tol < p.initGap := by
    by_contra hGe
    simp [hGe] at hT
  have hT0 : T = 0 := by
    simp only [hTolLt, ↓reduceIte] at hT
    exact Nat.lt_one_iff.mp hT
  subst hT0
  rcases hValid with ⟨hDim, hL, hMu, hMuL, hAlpha0, hAlpha1, hGap, hTol⟩
  have hV : bidiagSpec.valid p := ⟨hDim, hL, hMu, hMuL, hAlpha0, hAlpha1, hGap, hTol⟩
  let u : EuclideanSpace ℝ (Fin p.pub.dim) := EuclideanSpace.single ⟨0, hDim⟩ 1
  have huNorm : ‖u‖ = 1 := by
    simp [u]
  let r : ℝ := Real.sqrt (2 * p.initGap / p.plConst)
  have hrSq : r ^ 2 = 2 * p.initGap / p.plConst := Real.sq_sqrt (by positivity)
  have hRadPlus : ‖p.pub.initPt - (p.pub.initPt + r • u)‖ ^ 2 = 2 * p.initGap / p.plConst := by
    rw [show p.pub.initPt - (p.pub.initPt + r • u) = -(r • u) by abel,
      norm_neg, norm_smul, Real.norm_of_nonneg (Real.sqrt_nonneg _), huNorm, mul_one, hrSq]
  have hRadMinus : ‖p.pub.initPt - (p.pub.initPt - r • u)‖ ^ 2 = 2 * p.initGap / p.plConst := by
    rw [show p.pub.initPt - (p.pub.initPt - r • u) = r • u by abel,
      norm_smul, Real.norm_of_nonneg (Real.sqrt_nonneg _), huNorm, mul_one, hrSq]
  let inst1 := quadInst p hV (p.pub.initPt + r • u) hRadPlus
  let inst2 := quadInst p hV (p.pub.initPt - r • u) hRadMinus
  let o1 : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (EuclideanSpace ℝ (Fin p.pub.dim)) :=
    ⟨fun _ _ x ↦ inst1.grad x⟩
  let o2 : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (EuclideanSpace ℝ (Fin p.pub.dim)) :=
    ⟨fun _ _ x ↦ inst2.grad x⟩
  have hAdm1 : bidiagSpec.admissible p inst1 o1 := fun _ _ x ↦ by
    simp only [o1, sub_self, norm_zero]
    exact mul_nonneg hAlpha0 (norm_nonneg _)
  have hAdm2 : bidiagSpec.admissible p inst2 o2 := fun _ _ x ↦ by
    simp only [o2, sub_self, norm_zero]
    exact mul_nonneg hAlpha0 (norm_nonneg _)
  set xOut : EuclideanSpace ℝ (Fin p.pub.dim) := run o1 () (make p.pub) 0
  have hSame : run o2 () (make p.pub) 0 = xOut :=
    run_congr o2 o1 () (make p.pub) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  have hPara :
      ‖xOut - (p.pub.initPt + r • u)‖ ^ 2 + ‖xOut - (p.pub.initPt - r • u)‖ ^ 2 =
        2 * ‖xOut - p.pub.initPt‖ ^ 2 + 2 * (2 * p.initGap / p.plConst) := by
    have h1 : xOut - (p.pub.initPt + r • u) = (xOut - p.pub.initPt) - r • u := by abel
    have h2 : xOut - (p.pub.initPt - r • u) = (xOut - p.pub.initPt) + r • u := by abel
    rw [h1, h2, norm_sub_sq_real, norm_add_sq_real, norm_smul,
      Real.norm_of_nonneg (Real.sqrt_nonneg _), huNorm, mul_one, hrSq]
    ring
  by_cases hBig1 : 2 * p.initGap / p.plConst ≤ ‖xOut - (p.pub.initPt + r • u)‖ ^ 2
  · refine ⟨inst1, o1, hAdm1, fun hOk ↦ ?_⟩
    have hVal : p.initGap ≤ inst1.obj xOut - inst1.optVal := by
      simp only [inst1, quadInst, sub_zero]
      have hMul := mul_le_mul_of_nonneg_left hBig1 (by positivity : (0 : ℝ) ≤ p.plConst / 2)
      have hEq : (p.plConst / 2) * (2 * p.initGap / p.plConst) = p.initGap := by
        field_simp [hMu.ne']
      linarith
    have hOk' : inst1.obj xOut - inst1.optVal ≤ p.tol := hOk
    linarith
  · have hBig2 : 2 * p.initGap / p.plConst ≤ ‖xOut - (p.pub.initPt - r • u)‖ ^ 2 := by
      nlinarith [sq_nonneg ‖xOut - p.pub.initPt‖]
    refine ⟨inst2, o2, hAdm2, fun hOk ↦ ?_⟩
    have hVal : p.initGap ≤ inst2.obj xOut - inst2.optVal := by
      simp only [inst2, quadInst, sub_zero]
      have hMul := mul_le_mul_of_nonneg_left hBig2 (by positivity : (0 : ℝ) ≤ p.plConst / 2)
      have hEq : (p.plConst / 2) * (2 * p.initGap / p.plConst) = p.initGap := by
        field_simp [hMu.ne']
      linarith
    have hOk' : inst2.obj xOut - inst2.optVal ≤ p.tol := by
      rw [← hSame]
      exact hOk
    linarith

/-- Exact logarithmic-contraction query budget on `bidiagSpec`, replacing the loose linear
denominator `r = (1 - α²) μ / L` in `bidiagBudget` with `-log(1 - r)` (and handling the
one-step exact-contraction boundary `r = 1` cleanly). -/
def bidiagExact (p : BidiagParams) : ℕ :=
  let r := (1 - p.bias ^ 2) * p.plConst / p.pub.smooth
  if r = 1 then
    if p.tol < p.initGap then 1 else 0
  else
    Nat.ceil (Real.log (p.initGap / p.tol) / (-Real.log (1 - r)))

/-- Tighter upper bound on the sealed `bidiagSpec` setup using exact logarithmic contraction
`-log(1 - r)` in place of `r`. -/
theorem bidiagTight : UpperBound bidiagSpec bidiagExact := by
  refine ⟨bidiagAlg, ?_⟩
  intro p hValid inst o hAdm
  have hIter := iter_drop p hValid inst o hAdm (bidiagExact p)
  rcases hValid with ⟨_, hL, hMu, hMuL, hAlpha0, hAlpha1, hGap, hTol⟩
  set r : ℝ := (1 - p.bias ^ 2) * p.plConst / p.pub.smooth
  have hrPos : 0 < r := by
    have h1 : 0 < 1 - p.bias ^ 2 := by nlinarith
    exact div_pos (mul_pos h1 hMu) hL
  have hrLe : r ≤ 1 := by
    have h1 : (1 - p.bias ^ 2) * p.plConst ≤ p.pub.smooth := by nlinarith
    exact (div_le_one hL).mpr h1
  by_cases hr1 : r = 1
  · dsimp only [bidiagSpec]
    by_cases hNeed : p.tol < p.initGap
    · have hExact : bidiagExact p = 1 := by simp [bidiagExact, r, hr1, hNeed]
      rw [hExact] at hIter ⊢
      rw [hr1] at hIter
      norm_num at hIter
      linarith
    · have hExact : bidiagExact p = 0 := by simp [bidiagExact, r, hr1, hNeed]
      rw [hExact] at hIter ⊢
      have hGe : p.initGap ≤ p.tol := le_of_not_gt hNeed
      simp only [pow_zero, one_mul] at hIter
      linarith [inst.hInit]
  · have hQpos : 0 < 1 - r := sub_pos.mpr (lt_of_le_of_ne hrLe hr1)
    have hQlt : 1 - r < 1 := by linarith
    have hLogNeg : Real.log (1 - r) < 0 := Real.log_neg hQpos hQlt
    have hDenPos : 0 < -Real.log (1 - r) := neg_pos.mpr hLogNeg
    have hExact :
        bidiagExact p = Nat.ceil (Real.log (p.initGap / p.tol) / (-Real.log (1 - r))) := by
      simp [bidiagExact, r, hr1]
    have hCeil : Real.log (p.initGap / p.tol) / (-Real.log (1 - r)) ≤ (bidiagExact p : ℝ) := by
      rw [hExact]
      exact Nat.le_ceil _
    have hLogLe : Real.log (p.initGap / p.tol) ≤ (bidiagExact p : ℝ) * (-Real.log (1 - r)) :=
      (div_le_iff₀ hDenPos).mp hCeil
    have hPowEq :
        (1 - r) ^ (bidiagExact p) = Real.exp ((bidiagExact p : ℝ) * Real.log (1 - r)) := by
      rw [Real.exp_nat_mul, Real.exp_log hQpos]
    have hPowBound : (1 - r) ^ (bidiagExact p) ≤ p.tol / p.initGap := by
      rw [hPowEq]
      calc
        Real.exp ((bidiagExact p : ℝ) * Real.log (1 - r))
          ≤ Real.exp (-Real.log (p.initGap / p.tol)) :=
            Real.exp_le_exp.mpr (by linarith)
        _ = (Real.exp (Real.log (p.initGap / p.tol)))⁻¹ := Real.exp_neg _
        _ = (p.initGap / p.tol)⁻¹ := by rw [Real.exp_log (div_pos hGap hTol)]
        _ = p.tol / p.initGap := inv_div p.initGap p.tol
    have hPowNonneg : 0 ≤ (1 - r) ^ (bidiagExact p) := pow_nonneg hQpos.le _
    calc
      inst.obj (run o () (bidiagAlg p.pub) (bidiagExact p)) - inst.optVal
        ≤ (1 - r) ^ (bidiagExact p) * (inst.obj p.pub.initPt - inst.optVal) := hIter
      _ ≤ (1 - r) ^ (bidiagExact p) * p.initGap :=
          mul_le_mul_of_nonneg_left inst.hInit hPowNonneg
      _ ≤ (p.tol / p.initGap) * p.initGap :=
          mul_le_mul_of_nonneg_right hPowBound hGap.le
      _ = p.tol := div_mul_cancel₀ p.tol hGap.ne'

/-- Pointwise dominance: `bidiagExact` never exceeds `bidiagBudget` on any valid parameter tuple. -/
theorem bidiag_le : ∀ p, bidiagSpec.valid p → bidiagExact p ≤ bidiagBudget p := by
  intro p hValid
  rcases hValid with ⟨_, hL, hMu, hMuL, hAlpha0, hAlpha1, hGap, hTol⟩
  set r : ℝ := (1 - p.bias ^ 2) * p.plConst / p.pub.smooth
  have hrPos : 0 < r := by
    have h1 : 0 < 1 - p.bias ^ 2 := by nlinarith
    exact div_pos (mul_pos h1 hMu) hL
  have hrLe : r ≤ 1 := by
    have h1 : (1 - p.bias ^ 2) * p.plConst ≤ p.pub.smooth := by nlinarith
    exact (div_le_one hL).mpr h1
  by_cases hr1 : r = 1
  · by_cases hNeed : p.tol < p.initGap
    · have hExact : bidiagExact p = 1 := by simp [bidiagExact, r, hr1, hNeed]
      rw [hExact]
      have hLogPos : 0 < Real.log (p.initGap / p.tol) :=
        Real.log_pos ((one_lt_div hTol).mpr hNeed)
      have hPos : 0 < Real.log (p.initGap / p.tol) / r := div_pos hLogPos hrPos
      have hCeilPos : 0 < bidiagBudget p := Nat.ceil_pos.mpr hPos
      omega
    · have hExact : bidiagExact p = 0 := by simp [bidiagExact, r, hr1, hNeed]
      rw [hExact]
      exact Nat.zero_le _
  · have hQpos : 0 < 1 - r := sub_pos.mpr (lt_of_le_of_ne hrLe hr1)
    have hQlt : 1 - r < 1 := by linarith
    have hDenPos : 0 < -Real.log (1 - r) := neg_pos.mpr (Real.log_neg hQpos hQlt)
    have hExact :
        bidiagExact p = Nat.ceil (Real.log (p.initGap / p.tol) / (-Real.log (1 - r))) := by
      simp [bidiagExact, r, hr1]
    rw [hExact]
    by_cases hNeed : p.tol < p.initGap
    · have hLogPos : 0 < Real.log (p.initGap / p.tol) :=
        Real.log_pos ((one_lt_div hTol).mpr hNeed)
      have hLogBound : r ≤ -Real.log (1 - r) := by
        have h := Real.log_le_sub_one_of_pos hQpos
        linarith
      have hFracLe :
          Real.log (p.initGap / p.tol) / (-Real.log (1 - r)) ≤
            Real.log (p.initGap / p.tol) / r :=
        div_le_div_of_nonneg_left hLogPos.le hrPos hLogBound
      exact Nat.ceil_mono hFracLe
    · have hRatioLe : p.initGap / p.tol ≤ 1 := (div_le_one hTol).mpr (le_of_not_gt hNeed)
      have hLogNonpos : Real.log (p.initGap / p.tol) ≤ 0 :=
        Real.log_nonpos (div_pos hGap hTol).le hRatioLe
      have hFracNonpos : Real.log (p.initGap / p.tol) / (-Real.log (1 - r)) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg hLogNonpos hDenPos.le
      rw [Nat.ceil_eq_zero.mpr hFracNonpos]
      exact Nat.zero_le _

/-- Concrete valid witness (`L = 2, μ = 1, α = 0, Δ₀ = 10, ε = 1`, `r = 1 / 2`) demonstrating
a strict frontier improvement on sealed `bidiagSpec`: `bidiagExact = 4 < 5 = bidiagBudget`. -/
def beatParam : BidiagParams :=
  { pub := ⟨1, 2, 0⟩
    plConst := 1
    bias := 0
    initGap := 10
    tol := 1 }

/-- Strict frontier beat on sealed `bidiagSpec`:
`bidiagExact beatParam = 4 < 5 = bidiagBudget beatParam`. -/
theorem bidiag_beats :
    bidiagSpec.valid beatParam ∧
      bidiagExact beatParam = 4 ∧
      bidiagBudget beatParam = 5 ∧
      bidiagExact beatParam < bidiagBudget beatParam := by
  have hValid : bidiagSpec.valid beatParam := by
    simp only [bidiagSpec, beatParam]
    norm_num
  have hLog2Pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hExactEq : bidiagExact beatParam = Nat.ceil (Real.log 10 / Real.log 2) := by
    have hHalf : -Real.log (1 - (1 - (0 : ℝ) ^ 2) * 1 / 2) = Real.log 2 := by
      have h1 : (1 - (1 - (0 : ℝ) ^ 2) * 1 / 2) = (2 : ℝ)⁻¹ := by norm_num
      rw [h1, Real.log_inv, neg_neg]
    have hNe : (1 - (0 : ℝ) ^ 2) * 1 / 2 ≠ 1 := by norm_num
    simp only [bidiagExact, beatParam, hNe, ↓reduceIte, div_one, hHalf]
  have hExact4 : bidiagExact beatParam = 4 := by
    rw [hExactEq]
    have hLo : (3 : ℝ) < Real.log 10 / Real.log 2 := by
      rw [lt_div_iff₀ hLog2Pos]
      have h1 : (3 : ℝ) * Real.log 2 = Real.log ((2 : ℝ) ^ 3) := by
        rw [Real.log_pow]
        norm_num
      rw [h1]
      exact Real.log_lt_log (by positivity) (by norm_num)
    have hHi : Real.log 10 / Real.log 2 ≤ 4 := by
      rw [div_le_iff₀ hLog2Pos]
      have h1 : (4 : ℝ) * Real.log 2 = Real.log ((2 : ℝ) ^ 4) := by
        rw [Real.log_pow]
        norm_num
      rw [h1]
      exact Real.log_le_log (by positivity) (by norm_num)
    have hGe : 4 ≤ Nat.ceil (Real.log 10 / Real.log 2) := by
      have h3 : (3 : ℕ) < Nat.ceil (Real.log 10 / Real.log 2) := by
        exact_mod_cast (lt_of_lt_of_le hLo (Nat.le_ceil _))
      omega
    have hLe : Nat.ceil (Real.log 10 / Real.log 2) ≤ 4 := Nat.ceil_le.mpr hHi
    omega
  have hBudgetEq : bidiagBudget beatParam = Nat.ceil (2 * Real.log 10) := by
    simp only [bidiagBudget, beatParam]
    congr 1
    norm_num
    ring
  have hExp1Le : Real.exp 1 < 3 := by
    have hSub : (5 / 6 : ℝ) ≤ Real.exp (-1 / 6) := by
      linarith [Real.add_one_le_exp (-1 / 6 : ℝ)]
    have hPos : 0 < Real.exp (1 / 6) := Real.exp_pos _
    have hMul : (5 / 6 : ℝ) * Real.exp (1 / 6) ≤ 1 := by
      have h1 := mul_le_mul_of_nonneg_right hSub hPos.le
      rw [← Real.exp_add] at h1
      norm_num at h1
      exact h1
    have hLe65 : Real.exp (1 / 6) ≤ 6 / 5 := by linarith
    have hPow : Real.exp (1 / 6) ^ 6 ≤ (6 / 5 : ℝ) ^ 6 :=
      pow_le_pow_left₀ hPos.le hLe65 6
    have hExpPow : Real.exp (1 / 6) ^ 6 = Real.exp 1 := by
      rw [← Real.exp_nat_mul]
      norm_num
    rw [hExpPow] at hPow
    norm_num at hPow
    linarith
  have hBudget5 : bidiagBudget beatParam = 5 := by
    rw [hBudgetEq]
    have hLog100 : 2 * Real.log 10 = Real.log 100 := by
      have h1 : Real.log ((10 : ℝ) ^ 2) = 2 * Real.log 10 := by
        rw [Real.log_pow]
        norm_num
      norm_num at h1
      exact h1.symm
    rw [hLog100]
    have hLo : (4 : ℝ) < Real.log 100 := by
      rw [← Real.log_exp 4]
      refine Real.log_lt_log (Real.exp_pos 4) ?_
      have hExp4 : Real.exp 4 = Real.exp 1 ^ 4 := by
        rw [← Real.exp_nat_mul]
        norm_num
      rw [hExp4]
      have hLt : Real.exp 1 ^ 4 < (3 : ℝ) ^ 4 :=
        pow_lt_pow_left₀ hExp1Le (Real.exp_pos 1).le (by norm_num)
      norm_num at hLt
      linarith
    have hHi : Real.log 100 ≤ 5 := by
      rw [← Real.log_exp 5]
      refine Real.log_le_log (by positivity) ?_
      have hStep : (11 / 10 : ℝ) ≤ Real.exp (1 / 10) := by
        linarith [Real.add_one_le_exp (1 / 10 : ℝ)]
      have hPow : (11 / 10 : ℝ) ^ 50 ≤ Real.exp (1 / 10) ^ 50 :=
        pow_le_pow_left₀ (by norm_num) hStep 50
      have hExp5 : Real.exp (1 / 10) ^ 50 = Real.exp 5 := by
        rw [← Real.exp_nat_mul]
        norm_num
      rw [hExp5] at hPow
      norm_num at hPow
      linarith
    have hGe : 5 ≤ Nat.ceil (Real.log 100) := by
      have h4 : (4 : ℕ) < Nat.ceil (Real.log 100) := by
        exact_mod_cast (lt_of_lt_of_le hLo (Nat.le_ceil _))
      omega
    have hLe : Nat.ceil (Real.log 100) ≤ 5 := Nat.ceil_le.mpr hHi
    omega
  refine ⟨hValid, hExact4, hBudget5, ?_⟩
  omega

end

end BauxResearch.Bench.BidiagGap
