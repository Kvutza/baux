import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic
import BauxResearch.Bench.Setups.WakeReadout

/-!
# Benchmark Theorems: Multi-Sample Wake–Sleep Readout & Ridge Projection

Certifies exact `K`-sample minimax tightness (`wakeUpper`, `wakeLower`, `wakeTight`) on
`wakeSpec`:

- `wakeUpper` proves exact unbiasedness, exact `1 / K` trace-variance reduction, exact RMSNorm
  sphere tangency + alignment, and ridge variational optimality in `K` oracle queries via
  `WakeFlow.wake_unbiased`, `WakeFlow.wake_var`, `WakeFlow.proj_ortho`, `WakeFlow.proj_align`,
  and `WakeFlow.ridge_opt`.
- `wakeLower` proves via the discrete Chapman–Robbins chi-squared inequality that no causal
  algorithm taking `T < K` samples can remain unbiased with `1 / K` trace-variance across all
  admissible softmax laws.
-/

namespace BauxResearch.Bench.WakeReadout

open Matrix
open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization.WakeFlow

noncomputable section

/-- Causal `K`-sample Wake–Sleep contrastive estimator with RMSNorm sphere projection. -/
def wakeAlg (pub : WakePub) : Algorithm Unit (Fin pub.vocab) (WakeOut pub) where
  query _ _ := ()
  output _ hist :=
    let est := wakeEst pub.embed pub.target hist
    { est := est
      tangent := sphereProj pub.hidden est }

private lemma trace_sample (p : WakeParams)
    (o : Oracle (Fin p.pub.samples → Fin p.pub.vocab) Unit (Fin p.pub.vocab))
    (hAdm : ∀ (t : ℕ) (ht : t < p.pub.samples) s q, o.answer t s q = s ⟨t, ht⟩)
    (s : Fin p.pub.samples → Fin p.pub.vocab) :
    ∀ (m : ℕ) (hm : m ≤ p.pub.samples) (i : Fin m),
      trace o s (wakeAlg p.pub) m i = s ⟨i.val, lt_of_lt_of_le i.isLt hm⟩
  | 0, _, i => Fin.elim0 i
  | m + 1, hm, i => by
      by_cases hi : i.val < m
      · have hPre := trace_prefix o s (wakeAlg p.pub) m ⟨i.val, hi⟩
        simpa [hi] using hPre.trans (trace_sample p o hAdm s m (Nat.le_of_succ_le hm) ⟨i.val, hi⟩)
      · have hiLt := i.isLt
        have hiEq : i = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext (by dsimp; omega)
        subst hiEq
        rw [trace_last o s (wakeAlg p.pub) m]
        exact hAdm m hm s _

/-- Upper bound: `K` readout samples achieve exact unbiasedness, exact `1 / K` trace-variance
reduction, orthogonal RMSNorm sphere tangency, and global ridge variational optimality. -/
theorem wakeUpper : UpperBound wakeSpec wakeBudget := by
  refine ⟨wakeAlg, ?_⟩
  intro p hValid inst o hAdm
  dsimp only [wakeSpec, wakeBudget] at p inst o hValid hAdm ⊢
  rcases hValid with ⟨hK, hTau, hHid, _⟩
  have hTrace : ∀ s : Fin p.pub.samples → Fin p.pub.vocab,
      trace o s (wakeAlg p.pub) p.pub.samples = s := by
    intro s
    funext i
    exact trace_sample p o hAdm s p.pub.samples le_rfl i
  have hEst : ∀ s, (run o s (wakeAlg p.pub) p.pub.samples).est =
      wakeEst p.pub.embed p.pub.target s := by
    intro s
    set hist := trace o s (wakeAlg p.pub) p.pub.samples
    change ((wakeAlg p.pub).output p.pub.samples hist).est = _
    rw [show hist = s from hTrace s]
    rfl
  have hTan : ∀ s, (run o s (wakeAlg p.pub) p.pub.samples).tangent =
      sphereProj p.pub.hidden (wakeEst p.pub.embed p.pub.target s) := by
    intro s
    set hist := trace o s (wakeAlg p.pub) p.pub.samples
    change ((wakeAlg p.pub).output p.pub.samples hist).tangent = _
    rw [show hist = s from hTrace s]
    rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r
    simp_rw [hEst]
    exact wake_unbiased hK inst.prob inst.hSum p.pub.embed p.pub.target r
  · simp_rw [hEst]
    exact wake_var hK inst.prob inst.hSum p.pub.embed p.pub.target
  · intro s
    rw [hTan s, hEst s]
    exact ⟨proj_ortho p.pub.hidden _ hHid, (proj_align p.pub.hidden _ hHid).1⟩
  · intro B
    exact (ridge_opt inst.actMat inst.inpMat hTau.le inst.ridgeGain B inst.hNorm).2

private lemma trace_dep {V Out : Type} {K : ℕ}
    (o : Oracle (Fin K → V) Unit V) (a : Algorithm Unit V Out)
    (s1 s2 : Fin K → V) :
    ∀ T : ℕ,
      (∀ t < T, ∀ q, o.answer t s1 q = o.answer t s2 q) →
      trace o s1 a T = trace o s2 a T
  | 0, _ => by
      funext i
      exact Fin.elim0 i
  | T + 1, hEq => by
      have hPrev : trace o s1 a T = trace o s2 a T :=
        trace_dep o a s1 s2 T (fun t ht q ↦ hEq t (Nat.lt_succ_of_lt ht) q)
      funext i
      by_cases hi : i.val < T
      · simp only [trace, hi, ↓reduceDIte]
        exact congrFun hPrev ⟨i.val, hi⟩
      · simp only [trace, hi, ↓reduceDIte]
        rw [hPrev]
        exact hEq T (Nat.lt_succ_self T) _

private lemma prod_one {V : Type*} [Fintype V] (prob : V → ℝ) (hSum : ∑ v : V, prob v = 1)
    (n : ℕ) :
    ∑ s : Fin n → V, prodProb prob s = 1 := by
  have h := (Fintype.prod_sum fun (_ : Fin n) (v : V) ↦ prob v).symm
  simp only [prodProb, h, hSum, Finset.prod_const_one]

private lemma sum_prefix {V : Type} [Fintype V] {T K : ℕ} (hTK : T ≤ K)
    (prob : V → ℝ) (hSum : ∑ v : V, prob v = 1) (g : (Fin T → V) → ℝ) :
    ∑ s : Fin K → V, prodProb prob s * g (fun i : Fin T ↦ s ⟨i.val, lt_of_lt_of_le i.isLt hTK⟩) =
      ∑ x : Fin T → V, prodProb prob x * g x := by
  let splitEquiv : (Fin T → V) × (Fin (K - T) → V) ≃ (Fin K → V) :=
    { toFun := fun xy k ↦
        if hk : k.val < T then xy.1 ⟨k.val, hk⟩ else xy.2 ⟨k.val - T, by omega⟩
      invFun := fun s ↦
        (fun i ↦ s ⟨i.val, lt_of_lt_of_le i.isLt hTK⟩,
         fun j ↦ s ⟨T + j.val, by omega⟩)
      left_inv := fun ⟨x, y⟩ ↦ by
        ext i
        · simp [i.isLt]
        · have hNot : ¬ T + i.val < T := by omega
          simp [hNot]
      right_inv := fun s ↦ by
        funext k
        by_cases hk : k.val < T
        · simp [hk]
        · have hEq : T + (k.val - T) = k.val := by omega
          simp [hk, hEq] }
  have hPref : ∀ (x : Fin T → V) (y : Fin (K - T) → V),
      (fun i : Fin T ↦ splitEquiv (x, y) ⟨i.val, lt_of_lt_of_le i.isLt hTK⟩) = x := by
    intro x y
    funext i
    simp [splitEquiv, i.isLt]
  have hProd : ∀ (x : Fin T → V) (y : Fin (K - T) → V),
      prodProb prob (splitEquiv (x, y)) = prodProb prob x * prodProb prob y := by
    intro x y
    unfold prodProb
    have hKeq : T + (K - T) = K := Nat.add_sub_cancel' hTK
    rw [← Fintype.prod_equiv (finCongr hKeq)
      (fun k : Fin (T + (K - T)) ↦ prob (splitEquiv (x, y) (finCongr hKeq k)))
      (fun k : Fin K ↦ prob (splitEquiv (x, y) k)) (fun _ ↦ rfl)]
    rw [Fin.prod_univ_add]
    congr 1
    · refine Finset.prod_congr rfl fun i _ ↦ ?_
      simp [splitEquiv, i.isLt]
    · refine Finset.prod_congr rfl fun j _ ↦ ?_
      have hNot : ¬ T + j.val < T := by omega
      simp [splitEquiv, hNot]
  calc
    ∑ s : Fin K → V, prodProb prob s * g (fun i : Fin T ↦ s ⟨i.val, lt_of_lt_of_le i.isLt hTK⟩)
      = ∑ xy : (Fin T → V) × (Fin (K - T) → V),
          prodProb prob (splitEquiv xy) *
            g (fun i : Fin T ↦ splitEquiv xy ⟨i.val, lt_of_lt_of_le i.isLt hTK⟩) :=
        (Fintype.sum_equiv splitEquiv _ _ (fun _ ↦ rfl)).symm
    _ = ∑ x : Fin T → V, ∑ y : Fin (K - T) → V, (prodProb prob x * g x) * prodProb prob y := by
          rw [Fintype.sum_prod_type]
          refine Finset.sum_congr rfl fun x _ ↦ Finset.sum_congr rfl fun y _ ↦ ?_
          rw [hPref x y, hProd x y]
          ring
    _ = ∑ x : Fin T → V, (prodProb prob x * g x) * ∑ y : Fin (K - T) → V, prodProb prob y := by
          refine Finset.sum_congr rfl fun x _ ↦ (Finset.mul_sum _ _ _).symm
    _ = ∑ x : Fin T → V, prodProb prob x * g x := by
          simp [prod_one prob hSum (K - T)]

private def binProb {V : Type*} [DecidableEq V] (u v : V) (q : ℝ) : V → ℝ :=
  fun w ↦ if w = u then q else if w = v then 1 - q else 0

private lemma bin_sum {V : Type*} [Fintype V] [DecidableEq V] {u v : V} (huv : u ≠ v) (q : ℝ) :
    ∑ w : V, binProb u v q w = 1 := by
  have hvu : v ≠ u := huv.symm
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ u)]
  have hvMem : v ∈ Finset.univ.erase u := Finset.mem_erase.mpr ⟨hvu, Finset.mem_univ v⟩
  rw [← Finset.add_sum_erase _ _ hvMem]
  have hRest : ∑ w ∈ (Finset.univ.erase u).erase v, binProb u v q w = 0 := by
    refine Finset.sum_eq_zero fun w hw ↦ ?_
    have hwv : w ≠ v := (Finset.mem_erase.mp hw).1
    have hwu : w ≠ u := (Finset.mem_erase.mp (Finset.mem_erase.mp hw).2).1
    simp [binProb, hwu, hwv]
  rw [hRest]
  simp only [binProb, ↓reduceIte, hvu, add_zero]
  ring

private lemma bin_nonneg {V : Type*} [DecidableEq V] (u v : V) {q : ℝ}
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (w : V) :
    0 ≤ binProb u v q w := by
  unfold binProb
  split_ifs <;> linarith

private lemma bin_collapse {V : Type*} [Fintype V] [DecidableEq V] {T : ℕ}
    {u v : V} (huv : u ≠ v) (q : ℝ) (g : (Fin T → V) → ℝ) :
    ∑ x : Fin T → V, prodProb (binProb u v q) x * g x =
      ∑ b : Fin T → Bool,
        (∏ i : Fin T, if b i then q else 1 - q) * g (fun i ↦ if b i then u else v) := by
  classical
  let toV : (Fin T → Bool) → (Fin T → V) := fun b i ↦ if b i then u else v
  have hInj : Function.Injective toV := by
    intro b1 b2 hEq
    funext i
    have hi := congrFun hEq i
    cases hb1 : b1 i <;> cases hb2 : b2 i <;> simp [toV, hb1, hb2, huv, huv.symm] at hi ⊢
  have hZero : ∀ x : Fin T → V, x ∉ Set.range toV → prodProb (binProb u v q) x * g x = 0 := by
    intro x hx
    have hBad : ∃ i : Fin T, x i ≠ u ∧ x i ≠ v := by
      by_contra hAll
      push Not at hAll
      apply hx
      refine ⟨fun i ↦ decide (x i = u), ?_⟩
      funext i
      by_cases hiu : x i = u
      · simp [toV, hiu]
      · simp only [toV, decide_eq_false hiu, Bool.false_eq_true, ↓reduceIte]
        exact (hAll i hiu).symm
    rcases hBad with ⟨i, hiu, hiv⟩
    have hPi : prodProb (binProb u v q) x = 0 := by
      unfold prodProb
      exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [binProb, hiu, hiv])
    rw [hPi, zero_mul]
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.image toV Finset.univ))]
  · rw [Finset.sum_image (fun b1 _ b2 _ h ↦ hInj h)]
    refine Finset.sum_congr rfl fun b _ ↦ ?_
    congr 1
    unfold prodProb
    refine Finset.prod_congr rfl fun i _ ↦ ?_
    cases hb : b i <;> simp [toV, binProb, hb, huv.symm]
  · intro x _ hx
    apply hZero x
    rintro ⟨b, rfl⟩
    exact hx (Finset.mem_image.mpr ⟨b, Finset.mem_univ b, rfl⟩)

private lemma pow_bound {x : ℝ} (hx : 0 ≤ x) :
    ∀ T : ℕ, (1 + x) ^ T - 1 ≤ (T : ℝ) * x * (1 + x) ^ T
  | 0 => by simp
  | T + 1 => by
      have ih := pow_bound hx T
      have h1 : (1 : ℝ) ≤ 1 + x := by linarith
      have hPowGe : (1 : ℝ) ≤ (1 + x) ^ (T + 1) := one_le_pow₀ h1
      have hExpand :
          (1 + x) ^ (T + 1) - 1 = (1 + x) * ((1 + x) ^ T - 1) + x := by
        rw [pow_succ']
        ring
      have hStep1 :
          (1 + x) * ((1 + x) ^ T - 1) ≤ (1 + x) * ((T : ℝ) * x * (1 + x) ^ T) :=
        mul_le_mul_of_nonneg_left ih (by linarith)
      have hStep2 : (1 + x) * ((T : ℝ) * x * (1 + x) ^ T) = (T : ℝ) * x * (1 + x) ^ (T + 1) := by
        rw [pow_succ']
        ring
      have hStep3 : x ≤ x * (1 + x) ^ (T + 1) := le_mul_of_one_le_right hx hPowGe
      push_cast
      linarith

/-- Lower bound: no causal algorithm taking strictly fewer than `K` samples can remain unbiased
with `1 / K` trace-variance across all admissible softmax laws. -/
theorem wakeLower : LowerBound wakeSpec wakeBudget := by
  intro make p hValid T hT
  dsimp only [wakeSpec, wakeBudget] at make p hValid hT ⊢
  rcases hValid with ⟨hK, hTau, _, u, v, r0, hEne⟩
  have huv : u ≠ v := fun h ↦ hEne (by rw [h])
  let canonO : Oracle (Fin p.pub.samples → Fin p.pub.vocab) Unit (Fin p.pub.vocab) :=
    ⟨fun t s _ ↦ if h : t < p.pub.samples then s ⟨t, h⟩ else u⟩
  have hAdmCanon : ∀ inst : WakeInst p, wakeSpec.admissible p inst canonO := by
    intro _ t ht s _
    simp [canonO, ht]
  let mkInst : (q : ℝ) → 0 ≤ q → q ≤ 1 → WakeInst p := fun q hq0 hq1 ↦
    { prob := binProb u v q
      hNonneg := bin_nonneg u v hq0 hq1
      hSum := bin_sum huv q
      actMat := 0
      inpMat := 0
      ridgeGain := 0
      hNorm := by simp }
  let prefVal : (Fin T → Fin p.pub.vocab) → WakeOut p.pub :=
    fun x ↦ run canonO (fun j ↦ if h : j.val < T then x ⟨j.val, h⟩ else u) (make p.pub) T
  have hDep : ∀ s : Fin p.pub.samples → Fin p.pub.vocab,
      run canonO s (make p.pub) T = prefVal (fun i : Fin T ↦ s ⟨i.val, lt_trans i.isLt hT⟩) := by
    intro s
    unfold run prefVal
    congr 1
    refine trace_dep canonO (make p.pub) s _ T fun t ht _ ↦ ?_
    have htK : t < p.pub.samples := lt_trans ht hT
    simp [canonO, htK, ht]
  by_contra hNoFail
  push Not at hNoFail
  have hSucc : ∀ (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1),
      wakeSpec.succeeds p (mkInst q hq0 hq1) (fun s ↦ run canonO s (make p.pub) T) :=
    fun q hq0 hq1 ↦ hNoFail (mkInst q hq0 hq1) canonO (hAdmCanon (mkInst q hq0 hq1))
  dsimp only [wakeSpec, mkInst] at hSucc
  have hScore : ∀ (q : ℝ) (r : Fin p.pub.dim),
      wakeMean (binProb u v q) p.pub.embed r =
        q * p.pub.embed u r + (1 - q) * p.pub.embed v r := by
    intro q r
    unfold wakeMean
    have hvu : v ≠ u := huv.symm
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ u)]
    have hvMem : v ∈ Finset.univ.erase u := Finset.mem_erase.mpr ⟨hvu, Finset.mem_univ v⟩
    rw [← Finset.add_sum_erase _ _ hvMem]
    have hRest :
        ∑ w ∈ (Finset.univ.erase u).erase v, binProb u v q w * p.pub.embed w r = 0 := by
      refine Finset.sum_eq_zero fun w hw ↦ ?_
      have hwv : w ≠ v := (Finset.mem_erase.mp hw).1
      have hwu : w ≠ u := (Finset.mem_erase.mp (Finset.mem_erase.mp hw).2).1
      simp [binProb, hwu, hwv]
    rw [hRest]
    simp [binProb, hvu]
  by_cases hT0 : T = 0
  · subst hT0
    have hU1 := (hSucc 1 (by norm_num) (by norm_num)).1 r0
    have hU0 := (hSucc 0 (by norm_num) (by norm_num)).1 r0
    have hConst : ∀ s : Fin p.pub.samples → Fin p.pub.vocab,
        (run canonO s (make p.pub) 0).est r0 = (prefVal Fin.elim0).est r0 := by
      intro s
      rw [hDep s]
      have hEq : (fun i : Fin 0 ↦ s ⟨i.val, lt_trans i.isLt hT⟩) = Fin.elim0 :=
        funext fun i ↦ Fin.elim0 i
      rw [hEq]
    simp_rw [hConst, ← Finset.sum_mul] at hU1 hU0
    rw [prod_one _ (bin_sum huv 1) _, one_mul] at hU1
    rw [prod_one _ (bin_sum huv 0) _, one_mul] at hU0
    unfold wakeScore at hU1 hU0
    rw [hScore 1 r0] at hU1
    rw [hScore 0 r0] at hU0
    have : p.pub.embed u r0 = p.pub.embed v r0 := by linarith
    exact hEne this
  · have hTpos : 0 < T := Nat.pos_of_ne_zero hT0
    have hTR : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hTpos
    have hKR : (T : ℝ) < (p.pub.samples : ℝ) := Nat.cast_lt.mpr hT
    have hRatioGt : (1 : ℝ) < (p.pub.samples : ℝ) / (T : ℝ) := (one_lt_div hTR).mpr hKR
    have hLogPos : 0 < Real.log ((p.pub.samples : ℝ) / (T : ℝ)) := Real.log_pos hRatioGt
    set x : ℝ := min (1 / 2 : ℝ) (Real.log ((p.pub.samples : ℝ) / (T : ℝ)) / (2 * (T : ℝ)))
    have hxPos : 0 < x := lt_min (by norm_num) (div_pos hLogPos (by positivity))
    have hxLeHalf : x ≤ 1 / 2 := min_le_left _ _
    have hxLeLog : x ≤ Real.log ((p.pub.samples : ℝ) / (T : ℝ)) / (2 * (T : ℝ)) := min_le_right _ _
    set δ : ℝ := Real.sqrt (x / 4)
    have hδPos : 0 < δ := Real.sqrt_pos.mpr (by linarith)
    have hδSq : 4 * δ ^ 2 = x := by
      rw [Real.sq_sqrt (by linarith)]
      ring
    have hδLt : δ < 1 / 2 := by
      have hSq : δ ^ 2 < (1 / 2 : ℝ) ^ 2 := by nlinarith
      nlinarith
    let toV : (Fin T → Bool) → (Fin T → Fin p.pub.vocab) := fun b i ↦ if b i then u else v
    let w0 : (Fin T → Bool) → ℝ := fun _ ↦ ∏ _i : Fin T, (1 / 2 : ℝ)
    let w1 : (Fin T → Bool) → ℝ := fun b ↦ ∏ i : Fin T, if b i then (1 / 2 + δ) else (1 / 2 - δ)
    have hw0Pos : ∀ b : Fin T → Bool, 0 < w0 b := fun _ ↦
      Finset.prod_pos fun _ _ ↦ by norm_num
    have hw0Sum : ∑ b : Fin T → Bool, w0 b = 1 := by
      rw [show (∑ b : Fin T → Bool, w0 b) = ∏ _i : Fin T, ∑ _a : Bool, (1 / 2 : ℝ) from
        (Fintype.prod_sum fun (_ : Fin T) (_ : Bool) ↦ (1 / 2 : ℝ)).symm]
      norm_num
    have hw1Sum : ∑ b : Fin T → Bool, w1 b = 1 := by
      have hBool : (∑ a : Bool, if a then (1 / 2 + δ) else (1 / 2 - δ)) = 1 := by
        simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true]
        ring
      rw [show (∑ b : Fin T → Bool, w1 b) =
          ∏ _i : Fin T, ∑ a : Bool, if a then (1 / 2 + δ) else (1 / 2 - δ) from
        (Fintype.prod_sum fun (_ : Fin T) (a : Bool) ↦
          if a then (1 / 2 + δ) else (1 / 2 - δ)).symm, hBool]
      simp
    have hChi :
        ∑ b : Fin T → Bool, (w1 b - w0 b) ^ 2 / w0 b = (1 + 4 * δ ^ 2) ^ T - 1 := by
      have hSplit : ∀ b : Fin T → Bool,
          (w1 b - w0 b) ^ 2 / w0 b = w1 b ^ 2 / w0 b - 2 * w1 b + w0 b := by
        intro b
        have hne : w0 b ≠ 0 := (hw0Pos b).ne'
        field_simp [hne]
        ring
      simp_rw [hSplit, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        hw1Sum, hw0Sum]
      have hSqSum : ∑ b : Fin T → Bool, w1 b ^ 2 / w0 b = (1 + 4 * δ ^ 2) ^ T := by
        have hTerm : ∀ b : Fin T → Bool,
            w1 b ^ 2 / w0 b =
              ∏ i : Fin T, if b i then 2 * (1 / 2 + δ) ^ 2 else 2 * (1 / 2 - δ) ^ 2 := by
          intro b
          simp only [w1, w0, ← Finset.prod_pow, ← Finset.prod_div_distrib]
          refine Finset.prod_congr rfl fun i _ ↦ ?_
          cases b i <;> simp <;> ring
        simp_rw [hTerm]
        rw [← Fintype.prod_sum fun (_ : Fin T) (a : Bool) ↦
          if a then 2 * (1 / 2 + δ) ^ 2 else 2 * (1 / 2 - δ) ^ 2]
        have hBool :
            (∑ a : Bool, if a then 2 * (1 / 2 + δ) ^ 2 else 2 * (1 / 2 - δ) ^ 2) =
              1 + 4 * δ ^ 2 := by
          simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true]
          ring
        simp_rw [hBool]
        simp
      rw [hSqSum]
      ring
    have hCoordCS : ∀ r : Fin p.pub.dim,
        δ ^ 2 * (p.pub.embed u r - p.pub.embed v r) ^ 2 ≤
          (∑ b : Fin T → Bool,
              w0 b * ((prefVal (toV b)).est r -
                wakeScore (binProb u v (1 / 2)) p.pub.embed p.pub.target r) ^ 2) *
            ((1 + 4 * δ ^ 2) ^ T - 1) := by
      intro r
      set μ0 : ℝ := wakeScore (binProb u v (1 / 2)) p.pub.embed p.pub.target r
      set err : (Fin T → Bool) → ℝ := fun b ↦ (prefVal (toV b)).est r - μ0
      have hUnb0 :
          ∑ b : Fin T → Bool, w0 b * (prefVal (toV b)).est r = μ0 := by
        have hU := (hSucc (1 / 2) (by norm_num) (by norm_num)).1 r
        simp_rw [hDep] at hU
        rw [sum_prefix hT.le _ (bin_sum huv (1 / 2)) (fun z ↦ (prefVal z).est r)] at hU
        rw [bin_collapse huv (1 / 2)] at hU
        have hW : ∀ b : Fin T → Bool,
            (∏ i : Fin T, if b i then (1 / 2 : ℝ) else 1 - 1 / 2) = w0 b := by
          intro b
          refine Finset.prod_congr rfl fun i _ ↦ ?_
          cases b i <;> norm_num
        simp_rw [hW] at hU
        exact hU
      have hUnb1 :
          ∑ b : Fin T → Bool, w1 b * (prefVal (toV b)).est r =
            wakeScore (binProb u v (1 / 2 + δ)) p.pub.embed p.pub.target r := by
        have hU := (hSucc (1 / 2 + δ) (by linarith) (by linarith)).1 r
        simp_rw [hDep] at hU
        rw [sum_prefix hT.le _ (bin_sum huv (1 / 2 + δ)) (fun z ↦ (prefVal z).est r)] at hU
        rw [bin_collapse huv (1 / 2 + δ)] at hU
        have hW : ∀ b : Fin T → Bool,
            (∏ i : Fin T, if b i then (1 / 2 + δ) else 1 - (1 / 2 + δ)) = w1 b := by
          intro b
          refine Finset.prod_congr rfl fun i _ ↦ ?_
          cases b i
          · simp
            ring
          · simp
        simp_rw [hW] at hU
        exact hU
      have hDiffMean :
          ∑ b : Fin T → Bool, (w1 b - w0 b) * err b =
            -δ * (p.pub.embed u r - p.pub.embed v r) := by
        have h1 :
            ∑ b : Fin T → Bool, (w1 b - w0 b) * err b =
              (∑ b : Fin T → Bool, w1 b * (prefVal (toV b)).est r) -
                (∑ b : Fin T → Bool, w0 b * (prefVal (toV b)).est r) -
                μ0 * ((∑ b : Fin T → Bool, w1 b) - (∑ b : Fin T → Bool, w0 b)) := by
          simp_rw [err, sub_mul, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
          ring
        rw [h1, hUnb1, hUnb0, hw1Sum, hw0Sum]
        unfold μ0 wakeScore
        rw [hScore (1 / 2 + δ) r, hScore (1 / 2) r]
        ring
      have hCS := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin T → Bool))
        (fun b ↦ Real.sqrt (w0 b) * err b)
        (fun b ↦ (w1 b - w0 b) / Real.sqrt (w0 b))
      have hLhs :
          (∑ b : Fin T → Bool,
              (Real.sqrt (w0 b) * err b) * ((w1 b - w0 b) / Real.sqrt (w0 b))) ^ 2 =
            δ ^ 2 * (p.pub.embed u r - p.pub.embed v r) ^ 2 := by
        have hCancel : ∀ b : Fin T → Bool,
            (Real.sqrt (w0 b) * err b) * ((w1 b - w0 b) / Real.sqrt (w0 b)) =
              (w1 b - w0 b) * err b := by
          intro b
          have hS : Real.sqrt (w0 b) ≠ 0 := (Real.sqrt_pos.mpr (hw0Pos b)).ne'
          field_simp [hS]
        simp_rw [hCancel]
        rw [hDiffMean]
        ring
      have hRhs1 :
          ∑ b : Fin T → Bool, (Real.sqrt (w0 b) * err b) ^ 2 =
            ∑ b : Fin T → Bool, w0 b * (err b) ^ 2 := by
        refine Finset.sum_congr rfl fun b _ ↦ ?_
        rw [mul_pow, Real.sq_sqrt (hw0Pos b).le]
      have hRhs2 :
          ∑ b : Fin T → Bool, ((w1 b - w0 b) / Real.sqrt (w0 b)) ^ 2 =
            (1 + 4 * δ ^ 2) ^ T - 1 := by
        rw [← hChi]
        refine Finset.sum_congr rfl fun b _ ↦ ?_
        rw [div_pow, Real.sq_sqrt (hw0Pos b).le]
      rw [hLhs, hRhs1, hRhs2] at hCS
      exact hCS
    set S : ℝ := ∑ r : Fin p.pub.dim, (p.pub.embed u r - p.pub.embed v r) ^ 2
    have hSpos : 0 < S := by
      have hTermPos : 0 < (p.pub.embed u r0 - p.pub.embed v r0) ^ 2 :=
        sq_pos_of_ne_zero (sub_ne_zero.mpr hEne)
      have hTermLe : (p.pub.embed u r0 - p.pub.embed v r0) ^ 2 ≤ S :=
        Finset.single_le_sum (f := fun r ↦ (p.pub.embed u r - p.pub.embed v r) ^ 2)
          (fun r _ ↦ sq_nonneg _) (Finset.mem_univ r0)
      linarith
    have hVarEq :
        ∑ r : Fin p.pub.dim, ∑ b : Fin T → Bool,
            w0 b * ((prefVal (toV b)).est r -
              wakeScore (binProb u v (1 / 2)) p.pub.embed p.pub.target r) ^ 2 =
          (1 / (p.pub.samples : ℝ)) * ((1 / 4 : ℝ) * S) := by
      have hV := (hSucc (1 / 2) (by norm_num) (by norm_num)).2.1
      simp_rw [hDep] at hV
      rw [sum_prefix hT.le _ (bin_sum huv (1 / 2))
        (fun z ↦ ∑ r : Fin p.pub.dim,
          ((prefVal z).est r -
            wakeScore (binProb u v (1 / 2)) p.pub.embed p.pub.target r) ^ 2)] at hV
      rw [bin_collapse huv (1 / 2)] at hV
      have hW : ∀ b : Fin T → Bool,
          (∏ i : Fin T, if b i then (1 / 2 : ℝ) else 1 - 1 / 2) = w0 b := by
        intro b
        refine Finset.prod_congr rfl fun i _ ↦ ?_
        cases b i <;> norm_num
      simp_rw [hW] at hV
      have hLhsSwap :
          ∑ r : Fin p.pub.dim, ∑ b : Fin T → Bool,
              w0 b * ((prefVal (toV b)).est r -
                wakeScore (binProb u v (1 / 2)) p.pub.embed p.pub.target r) ^ 2 =
            ∑ b : Fin T → Bool, w0 b *
              ∑ r : Fin p.pub.dim,
                ((prefVal (toV b)).est r -
                  wakeScore (binProb u v (1 / 2)) p.pub.embed p.pub.target r) ^ 2 := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun b _ ↦ (Finset.mul_sum _ _ _).symm
      rw [hLhsSwap]
      have hRhsVar :
          ∑ w : Fin p.pub.vocab, binProb u v (1 / 2) w *
              ∑ r : Fin p.pub.dim,
                (p.pub.embed w r - wakeMean (binProb u v (1 / 2)) p.pub.embed r) ^ 2 =
            (1 / 4 : ℝ) * S := by
        have hvu : v ≠ u := huv.symm
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ u)]
        have hvMem : v ∈ Finset.univ.erase u := Finset.mem_erase.mpr ⟨hvu, Finset.mem_univ v⟩
        rw [← Finset.add_sum_erase _ _ hvMem]
        have hRest :
            ∑ w ∈ (Finset.univ.erase u).erase v, binProb u v (1 / 2) w *
              ∑ r : Fin p.pub.dim,
                (p.pub.embed w r - wakeMean (binProb u v (1 / 2)) p.pub.embed r) ^ 2 = 0 := by
          refine Finset.sum_eq_zero fun w hw ↦ ?_
          have hwv : w ≠ v := (Finset.mem_erase.mp hw).1
          have hwu : w ≠ u := (Finset.mem_erase.mp (Finset.mem_erase.mp hw).2).1
          simp [binProb, hwu, hwv]
        rw [hRest]
        simp only [binProb, ↓reduceIte, hvu, add_zero]
        rw [show (1 - 1 / 2 : ℝ) = 1 / 2 by norm_num, ← mul_add, ← Finset.sum_add_distrib]
        rw [show (1 / 4 : ℝ) * S = (1 / 2 : ℝ) * ∑ r : Fin p.pub.dim,
            (1 / 2 : ℝ) * (p.pub.embed u r - p.pub.embed v r) ^ 2 by
          rw [← Finset.mul_sum]; unfold S; ring]
        congr 1
        refine Finset.sum_congr rfl fun r _ ↦ ?_
        rw [hScore (1 / 2) r]
        ring
      rw [hRhsVar] at hV
      exact hV
    have hSumCS :
        δ ^ 2 * S ≤
          (1 / (p.pub.samples : ℝ)) * ((1 / 4 : ℝ) * S) * ((1 + x) ^ T - 1) := by
      have h1 := Finset.sum_le_sum fun r (_ : r ∈ Finset.univ) ↦ hCoordCS r
      rw [← Finset.mul_sum, ← Finset.sum_mul, hVarEq, hδSq] at h1
      exact h1
    have hMain : (p.pub.samples : ℝ) * x ≤ (1 + x) ^ T - 1 := by
      have hKpos : (0 : ℝ) < (p.pub.samples : ℝ) := Nat.cast_pos.mpr hK
      have hMul :=
        mul_le_mul_of_nonneg_left hSumCS (by positivity : (0 : ℝ) ≤ 4 * (p.pub.samples : ℝ))
      have hL : 4 * (p.pub.samples : ℝ) * (δ ^ 2 * S) = ((p.pub.samples : ℝ) * x) * S := by
        rw [← hδSq]; ring
      have hR :
          4 * (p.pub.samples : ℝ) *
              ((1 / (p.pub.samples : ℝ)) * ((1 / 4 : ℝ) * S) * ((1 + x) ^ T - 1)) =
            ((1 + x) ^ T - 1) * S := by
        field_simp [hKpos.ne']
      rw [hL, hR] at hMul
      exact le_of_mul_le_mul_right hMul hSpos
    have hPow := pow_bound hxPos.le T
    have hKLe : (p.pub.samples : ℝ) ≤ (T : ℝ) * (1 + x) ^ T := by
      have h1 : (p.pub.samples : ℝ) * x ≤ ((T : ℝ) * (1 + x) ^ T) * x := by linarith
      exact le_of_mul_le_mul_right h1 hxPos
    have hExp : (1 + x) ^ T ≤ Real.exp ((T : ℝ) * x) := by
      calc
        (1 + x) ^ T ≤ (Real.exp x) ^ T :=
          pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp x]) T
        _ = Real.exp ((T : ℝ) * x) := (Real.exp_nat_mul x T).symm
    have hTxLt : (T : ℝ) * x < Real.log ((p.pub.samples : ℝ) / (T : ℝ)) := by
      have h1 : (T : ℝ) * x ≤ Real.log ((p.pub.samples : ℝ) / (T : ℝ)) / 2 := by
        have hMul := mul_le_mul_of_nonneg_left hxLeLog hTR.le
        have hSimp :
            (T : ℝ) * (Real.log ((p.pub.samples : ℝ) / (T : ℝ)) / (2 * (T : ℝ))) =
              Real.log ((p.pub.samples : ℝ) / (T : ℝ)) / 2 := by
          field_simp [hTR.ne']
        linarith
      linarith
    have hExpLt : Real.exp ((T : ℝ) * x) < (p.pub.samples : ℝ) / (T : ℝ) := by
      calc
        Real.exp ((T : ℝ) * x) < Real.exp (Real.log ((p.pub.samples : ℝ) / (T : ℝ))) :=
          Real.exp_lt_exp.mpr hTxLt
        _ = (p.pub.samples : ℝ) / (T : ℝ) := Real.exp_log (by positivity)
    have hKLt : (T : ℝ) * (1 + x) ^ T < (p.pub.samples : ℝ) := by
      calc
        (T : ℝ) * (1 + x) ^ T ≤ (T : ℝ) * Real.exp ((T : ℝ) * x) :=
          mul_le_mul_of_nonneg_left hExp hTR.le
        _ < (T : ℝ) * ((p.pub.samples : ℝ) / (T : ℝ)) := mul_lt_mul_of_pos_left hExpLt hTR
        _ = (p.pub.samples : ℝ) := mul_div_cancel₀ _ hTR.ne'
    linarith

/-- Certified `K`-sample minimax tightness for `wakeSpec`. -/
theorem wakeTight : TightBound wakeSpec wakeBudget wakeBudget :=
  ⟨wakeLower, wakeUpper⟩

end

end BauxResearch.Bench.WakeReadout
