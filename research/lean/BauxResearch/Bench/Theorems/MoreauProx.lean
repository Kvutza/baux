import Mathlib.Tactic
import BauxResearch.Bench.Setups.MoreauProx

/-!
# Benchmark Theorems: `0-STE` Moreau Proximal Nonsmooth Training (`prox_step`)

Proves the baseline `O(Δ₀ / (γ ε²))` proximal-point upper bound (`proxUpper`) and sharp
zero-query impossibility floor (`proxLower`) on `proxSpec`:

- **Parameter-free causal proximal-point algorithm (`proxAlg`):** Uses ONLY `(dim, gamma, initPt)`
  from `ProxPub`, iterates `x_{t+1} = prox_{γ f}(x_t)` with ZERO subgradients, and outputs the
  visited iterate `x_t` minimizing `‖x_t - prox_{γ f}(x_t)‖²`.
- **Exact proximal-point telescoping descent (`prox_drop`, `prox_tele`):** Setting `z = x_t` in the
  variational definition of `prox_{γ f}` yields
  `f(x_{t+1}) + (1 / (2 γ)) ‖x_{t+1} - x_t‖² ≤ f(x_t)`, telescoping across `T` steps to
  `∑_{t < T} ‖x_t - x_{t+1}‖² ≤ 2 γ Δ₀`.
- **Upper bound (`proxUpper`):** Certifies `‖(x_out - prox_{γ f}(x_out)) / γ‖² ≤ ε²` within
  `⌈2 Δ₀ / (γ ε²)⌉` proximal queries.
- **Sharp non-vacuity floor (`proxLower`):** Constructs an explicit nonsmooth point-well instance
  `f(z) = if z = c then 0 else Δ₀` attaining `‖∇ M_γ(x_out)‖² = 2 Δ₀ / γ`, proving `T = 0` fails
  whenever `γ ε² < 2 Δ₀`.
-/

namespace BauxResearch.Bench.MoreauProx

open BauxResearch.Bench
open scoped BigOperators

noncomputable section

/-- Causal proximal-point query rule: `x_0 = init`, `x_{t+1} = hist t`. -/
def proxQuery {d : ℕ} (init : EuclideanSpace ℝ (Fin d)) :
    (t : ℕ) → (Fin t → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d)
  | 0, _ => init
  | t + 1, hist => hist ⟨t, Nat.lt_succ_self t⟩

/-- Causal best-iterate tracker returning `(x*, ‖x* - y*‖²)` minimizing `‖x_t - y_t‖²` over
`t < T` strictly from `init` and the reply trace `hist`. -/
def proxBest {d : ℕ} (init : EuclideanSpace ℝ (Fin d)) :
    (T : ℕ) → (Fin T → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d) × ℝ
  | 0, _ => (init, 0)
  | 1, hist => (init, ‖init - hist ⟨0, Nat.zero_lt_one⟩‖ ^ 2)
  | T + 2, hist =>
      let prev := proxBest init (T + 1) (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      let xCur := hist ⟨T, by omega⟩
      let yCur := hist ⟨T + 1, Nat.lt_succ_self (T + 1)⟩
      let curSq := ‖xCur - yCur‖ ^ 2
      if curSq ≤ prev.2 then (xCur, curSq) else prev

/-- Anytime, parameter-free `0-STE` Moreau proximal-point algorithm observing only `ProxPub`. -/
def proxAlg (pub : ProxPub) :
    Algorithm (EuclideanSpace ℝ (Fin pub.dim))
      (EuclideanSpace ℝ (Fin pub.dim))
      (EuclideanSpace ℝ (Fin pub.dim)) where
  query t hist := proxQuery pub.initPt t hist
  output T hist := (proxBest pub.initPt T hist).1

private lemma trace_iter (p : ProxParams) (inst : ProxInst p)
    (o : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (EuclideanSpace ℝ (Fin p.pub.dim)))
    (hAdm : proxSpec.admissible p inst o) :
    ∀ T : ℕ, ∀ i : Fin T,
      trace o () (proxAlg p.pub) T i = inst.prox^[i.val + 1] p.pub.initPt
  | 0, i => Fin.elim0 i
  | T + 1, i => by
      by_cases hi : i.val < T
      · have hPre := trace_prefix o () (proxAlg p.pub) T ⟨i.val, hi⟩
        simpa using hPre.trans (trace_iter p inst o hAdm T ⟨i.val, hi⟩)
      · have hLt := i.isLt
        have hiEq : i = ⟨T, Nat.lt_succ_self T⟩ := by
          ext
          dsimp
          omega
        subst hiEq
        rw [trace_last, hAdm]
        cases T with
        | zero =>
            simp [queryAt, proxAlg, proxQuery]
        | succ k =>
            have hQ :
                queryAt o () (proxAlg p.pub) (k + 1) =
                  trace o () (proxAlg p.pub) (k + 1) ⟨k, Nat.lt_succ_self k⟩ := by
              simp [queryAt, proxAlg, proxQuery]
            rw [hQ, trace_iter p inst o hAdm (k + 1) ⟨k, Nat.lt_succ_self k⟩]
            exact (Function.iterate_succ_apply' inst.prox (k + 1) p.pub.initPt).symm

private lemma best_spec {d : ℕ} (init : EuclideanSpace ℝ (Fin d))
    (prox : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)) :
    ∀ (m : ℕ) (hist : Fin (m + 1) → EuclideanSpace ℝ (Fin d)),
      (∀ i : Fin (m + 1), hist i = prox^[i.val + 1] init) →
      let res := proxBest init (m + 1) hist
      res.2 = ‖res.1 - prox res.1‖ ^ 2 ∧
        ∀ i : Fin (m + 1), res.2 ≤ ‖prox^[i.val] init - prox^[i.val + 1] init‖ ^ 2
  | 0, hist, hHist => by
      have h0 : hist 0 = prox init := by
        simpa using hHist 0
      refine ⟨by simp [proxBest, h0], fun i ↦ ?_⟩
      have hi : i = 0 := by ext; have hLt := i.isLt; omega
      subst hi
      simp [proxBest, h0]
  | m + 1, hist, hHist => by
      let prevHist : Fin (m + 1) → EuclideanSpace ℝ (Fin d) :=
        fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      have hPrevHist : ∀ i : Fin (m + 1), prevHist i = prox^[i.val + 1] init :=
        fun i ↦ hHist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      have ih := best_spec init prox m prevHist hPrevHist
      have hX : hist ⟨m, by omega⟩ = prox^[m + 1] init := hHist ⟨m, by omega⟩
      have hYiter : hist ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ = prox^[m + 2] init :=
        hHist ⟨m + 1, Nat.lt_succ_self (m + 1)⟩
      have hY : hist ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ = prox (prox^[m + 1] init) := by
        rw [hYiter]
        exact Function.iterate_succ_apply' prox (m + 1) init
      dsimp only [proxBest]
      set prev := proxBest init (m + 1) prevHist
      set xCur := hist ⟨m, by omega⟩
      set yCur := hist ⟨m + 1, Nat.lt_succ_self (m + 1)⟩
      set curSq := ‖xCur - yCur‖ ^ 2
      have hCurEq : curSq = ‖xCur - prox xCur‖ ^ 2 := by
        simp [curSq, xCur, yCur, hX, hY]
      have hCurAt : curSq = ‖prox^[m + 1] init - prox^[m + 2] init‖ ^ 2 := by
        simp [curSq, xCur, yCur, hX, hYiter]
      split_ifs with hLe
      · refine ⟨hCurEq, fun i ↦ ?_⟩
        by_cases hi : i.val < m + 1
        · exact hLe.trans (ih.2 ⟨i.val, hi⟩)
        · have hLt := i.isLt
          have hiEq : i.val = m + 1 := by omega
          rw [hiEq, hCurAt]
      · refine ⟨ih.1, fun i ↦ ?_⟩
        by_cases hi : i.val < m + 1
        · exact ih.2 ⟨i.val, hi⟩
        · have hLt := i.isLt
          have hiEq : i.val = m + 1 := by omega
          rw [hiEq, ← hCurAt]
          exact le_of_not_ge hLe

private lemma prox_drop (p : ProxParams) (inst : ProxInst p)
    (x : EuclideanSpace ℝ (Fin p.pub.dim)) :
    inst.obj (inst.prox x) + (1 / (2 * p.pub.gamma)) * ‖x - inst.prox x‖ ^ 2 ≤ inst.obj x := by
  have h := inst.hProx x x
  simpa [sub_self, norm_zero, norm_sub_rev] using h

private lemma prox_tele (p : ProxParams) (inst : ProxInst p) :
    ∀ T : ℕ,
      ∑ i : Fin T, (1 / (2 * p.pub.gamma)) *
          ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2 ≤
        inst.obj p.pub.initPt - inst.obj (inst.prox^[T] p.pub.initPt)
  | 0 => by simp
  | T + 1 => by
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last]
      have ih := prox_tele p inst T
      have hStep := prox_drop p inst (inst.prox^[T] p.pub.initPt)
      rw [← Function.iterate_succ_apply' inst.prox T p.pub.initPt] at hStep
      linarith

/-- Baseline `O(Δ₀ / (γ ε²))` upper bound: parameter-free `0-STE` Moreau proximal-point iteration
certifies `‖(x_out - prox_{γ f}(x_out)) / γ‖² ≤ ε²` within `⌈2 Δ₀ / (γ ε²)⌉` proximal calls. -/
theorem proxUpper : UpperBound proxSpec proxBudget := by
  refine ⟨proxAlg, ?_⟩
  intro p hValid inst o hAdm
  dsimp only [proxSpec] at p hValid inst o hAdm ⊢
  rcases hValid with ⟨_, hGam, hGap, hTol⟩
  set T : ℕ := proxBudget p
  have hRatioPos : 0 < 2 * p.initGap / (p.pub.gamma * p.tol ^ 2) := by positivity
  have hTge : 2 * p.initGap / (p.pub.gamma * p.tol ^ 2) ≤ (T : ℝ) := Nat.le_ceil _
  have hTposNat : 0 < T := by
    by_contra hZero
    have hT0 : T = 0 := by omega
    rw [hT0] at hTge
    norm_num at hTge
    linarith
  obtain ⟨m, hm⟩ : ∃ m : ℕ, T = m + 1 := Nat.exists_eq_succ_of_ne_zero hTposNat.ne'
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hTposNat
  have hHist :
      ∀ i : Fin (m + 1),
        trace o () (proxAlg p.pub) (m + 1) i = inst.prox^[i.val + 1] p.pub.initPt :=
    trace_iter p inst o hAdm (m + 1)
  have hBest := best_spec p.pub.initPt inst.prox m (trace o () (proxAlg p.pub) (m + 1)) hHist
  set res := proxBest p.pub.initPt (m + 1) (trace o () (proxAlg p.pub) (m + 1))
  have hOutEq : run o () (proxAlg p.pub) T = res.1 := by
    rw [hm]
    rfl
  have hSumMin :
      (T : ℝ) * res.2 ≤
        ∑ i : Fin (m + 1),
          ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2 := by
    calc
      (T : ℝ) * res.2 = ∑ _i : Fin (m + 1), res.2 := by
        simp [hm, Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i : Fin (m + 1),
            ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2 :=
        Finset.sum_le_sum fun i _ ↦ hBest.2 i
  have hTele := prox_tele p inst (m + 1)
  have hLower := inst.hLower (inst.prox^[m + 1] p.pub.initPt)
  have hGapBound :
      (1 / (2 * p.pub.gamma)) *
          ∑ i : Fin (m + 1),
            ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2 ≤
        p.initGap := by
    rw [Finset.mul_sum]
    linarith [hTele, inst.hInit, hLower]
  have hSumBound :
      ∑ i : Fin (m + 1),
          ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2 ≤
        2 * p.pub.gamma * p.initGap := by
    have hMul := mul_le_mul_of_nonneg_left hGapBound (by positivity : (0 : ℝ) ≤ 2 * p.pub.gamma)
    have hCancel :
        (2 * p.pub.gamma) * ((1 / (2 * p.pub.gamma)) *
          ∑ i : Fin (m + 1),
            ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2) =
          ∑ i : Fin (m + 1),
            ‖inst.prox^[i.val] p.pub.initPt - inst.prox^[i.val + 1] p.pub.initPt‖ ^ 2 := by
      field_simp [hGam.ne']
    linarith
  have hResLe : (T : ℝ) * res.2 ≤ 2 * p.pub.gamma * p.initGap := hSumMin.trans hSumBound
  have hMulTol : 2 * p.initGap ≤ (T : ℝ) * (p.pub.gamma * p.tol ^ 2) :=
    (div_le_iff₀ (by positivity : 0 < p.pub.gamma * p.tol ^ 2)).mp hTge
  have hScaled : (T : ℝ) * res.2 ≤ (T : ℝ) * (p.pub.gamma ^ 2 * p.tol ^ 2) := by
    nlinarith [hResLe, hMulTol, hGam]
  have hResSq : res.2 ≤ p.pub.gamma ^ 2 * p.tol ^ 2 :=
    le_of_mul_le_mul_left hScaled hTpos
  rw [hOutEq]
  have hGradSq :
      ‖proxGrad p.pub.gamma inst.prox res.1‖ ^ 2 = (1 / p.pub.gamma) ^ 2 * res.2 := by
    rw [proxGrad, norm_smul, Real.norm_of_nonneg (by positivity), mul_pow, hBest.1]
  rw [hGradSq]
  have hStep := mul_le_mul_of_nonneg_left hResSq (by positivity : (0 : ℝ) ≤ (1 / p.pub.gamma) ^ 2)
  have hSimp : (1 / p.pub.gamma) ^ 2 * (p.pub.gamma ^ 2 * p.tol ^ 2) = p.tol ^ 2 := by
    field_simp [hGam.ne']
  linarith

private def wellInst (p : ProxParams) (hValid : proxSpec.valid p)
    (center : EuclideanSpace ℝ (Fin p.pub.dim)) : ProxInst p :=
  { obj := fun x ↦ if x = center then 0 else p.initGap
    prox := fun x ↦ if ‖x - center‖ ^ 2 ≤ 2 * p.pub.gamma * p.initGap then center else x
    optVal := 0
    hLower := fun x ↦ by
      have hGap := hValid.2.2.1
      split_ifs <;> linarith
    hInit := by
      have hGap := hValid.2.2.1
      split_ifs <;> linarith
    hProx := fun x z ↦ by
      rcases hValid with ⟨_, hGam, hGap, _⟩
      have hInvPos : (0 : ℝ) ≤ 1 / (2 * p.pub.gamma) := by positivity
      by_cases hNear : ‖x - center‖ ^ 2 ≤ 2 * p.pub.gamma * p.initGap
      · have hCostLe : (1 / (2 * p.pub.gamma)) * ‖center - x‖ ^ 2 ≤ p.initGap := by
          rw [norm_sub_rev]
          have h1 := mul_le_mul_of_nonneg_left hNear hInvPos
          have h2 : (1 / (2 * p.pub.gamma)) * (2 * p.pub.gamma * p.initGap) = p.initGap := by
            field_simp [hGam.ne']
          linarith
        simp only [hNear, ↓reduceIte, zero_add]
        split_ifs with hz
        · subst hz
          simp
        · have hNonneg : (0 : ℝ) ≤ (1 / (2 * p.pub.gamma)) * ‖z - x‖ ^ 2 := by positivity
          linarith
      · have hFar : 2 * p.pub.gamma * p.initGap < ‖x - center‖ ^ 2 := lt_of_not_ge hNear
        have hXne : x ≠ center := by
          intro hEq
          subst hEq
          simp only [sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
            zero_pow] at hFar
          nlinarith [mul_pos hGam hGap]
        have hCostGt : p.initGap ≤ (1 / (2 * p.pub.gamma)) * ‖center - x‖ ^ 2 := by
          rw [norm_sub_rev]
          have h1 := mul_le_mul_of_nonneg_left hFar.le hInvPos
          have h2 : (1 / (2 * p.pub.gamma)) * (2 * p.pub.gamma * p.initGap) = p.initGap := by
            field_simp [hGam.ne']
          linarith
        simp only [hNear, ↓reduceIte, hXne, sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero,
          not_false_eq_true, zero_pow, mul_zero, add_zero]
        split_ifs with hz
        · subst hz
          simpa using hCostGt
        · have hNonneg : (0 : ℝ) ≤ (1 / (2 * p.pub.gamma)) * ‖z - x‖ ^ 2 := by positivity
          linarith }

/-- Sharp zero-query lower bound: whenever `γ ε² < 2 Δ₀`, `T = 0` strictly fails on an admissible
nonsmooth point-well `ProxInst` (simultaneously certifying non-vacuity of `proxSpec`). -/
theorem proxLower : LowerBound proxSpec proxFloor := by
  intro make p hValid T hT
  dsimp only [proxSpec, proxFloor] at make p hValid hT ⊢
  have hNeed : p.pub.gamma * p.tol ^ 2 < 2 * p.initGap := by
    by_contra hGe
    simp [hGe] at hT
  have hT0 : T = 0 := by
    simp only [hNeed, ↓reduceIte] at hT
    exact Nat.lt_one_iff.mp hT
  subst hT0
  rcases hValid with ⟨hDim, hGam, hGap, hTol⟩
  have hV : proxSpec.valid p := ⟨hDim, hGam, hGap, hTol⟩
  let oDummy : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (EuclideanSpace ℝ (Fin p.pub.dim)) :=
    ⟨fun _ _ x ↦ x⟩
  set xOut : EuclideanSpace ℝ (Fin p.pub.dim) := run oDummy () (make p.pub) 0
  let u : EuclideanSpace ℝ (Fin p.pub.dim) := EuclideanSpace.single ⟨0, hDim⟩ 1
  have huNorm : ‖u‖ = 1 := by simp [u]
  let r : ℝ := Real.sqrt (2 * p.pub.gamma * p.initGap)
  have hrSq : r ^ 2 = 2 * p.pub.gamma * p.initGap := Real.sq_sqrt (by positivity)
  let center : EuclideanSpace ℝ (Fin p.pub.dim) := xOut + r • u
  let inst := wellInst p hV center
  let o : Oracle Unit (EuclideanSpace ℝ (Fin p.pub.dim)) (EuclideanSpace ℝ (Fin p.pub.dim)) :=
    ⟨fun _ _ x ↦ inst.prox x⟩
  have hAdm : proxSpec.admissible p inst o := fun _ _ _ ↦ rfl
  have hSame : run o () (make p.pub) 0 = xOut :=
    run_congr o oDummy () (make p.pub) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  have hDiffSq : ‖xOut - center‖ ^ 2 = 2 * p.pub.gamma * p.initGap := by
    rw [show xOut - center = -(r • u) by simp [center], norm_neg, norm_smul,
      Real.norm_of_nonneg (Real.sqrt_nonneg _), huNorm, mul_one, hrSq]
  have hProxOut : inst.prox xOut = center := by
    simp [inst, wellInst, hDiffSq]
  refine ⟨inst, o, hAdm, fun hOk ↦ ?_⟩
  change ‖proxGrad p.pub.gamma inst.prox (run o () (make p.pub) 0)‖ ^ 2 ≤ p.tol ^ 2 at hOk
  have hOk' : ‖proxGrad p.pub.gamma inst.prox xOut‖ ^ 2 ≤ p.tol ^ 2 := by
    rwa [hSame] at hOk
  have hVal : ‖proxGrad p.pub.gamma inst.prox xOut‖ ^ 2 = 2 * p.initGap / p.pub.gamma := by
    rw [proxGrad, hProxOut, norm_smul, Real.norm_of_nonneg (by positivity), mul_pow, hDiffSq]
    field_simp [hGam.ne']
  rw [hVal] at hOk'
  have hLe : 2 * p.initGap ≤ p.tol ^ 2 * p.pub.gamma := (div_le_iff₀ hGam).mp hOk'
  linarith

end

end BauxResearch.Bench.MoreauProx
