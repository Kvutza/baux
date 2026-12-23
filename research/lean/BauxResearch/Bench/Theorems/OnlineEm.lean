import Mathlib.Tactic
import BauxResearch.Bench.Setups.OnlineEm

/-!
# Benchmark Theorems: Online Nonnegative Tensor-Chain EM

Certifies exact `T`-query minimax tightness (`emUpper`, `emLower`, `emTight`) on `emSpec`,
reusing `TensorEm.step_pos`, `TensorEm.step_simplex`, `TensorEm.push_nonneg`, and
`TensorEm.chain_sum`.
-/

namespace BauxResearch.Bench.OnlineEm

open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization.TensorEm

noncomputable section

/-- Causal fold of `T` online EM sufficient-statistic observations from the reply trace. -/
def emFold {r : ℕ} (gamma : ℝ) (init : Fin r → ℝ) :
    (T : ℕ) → (Fin T → Fin r → ℝ) → (Fin r → ℝ)
  | 0, _ => init
  | T + 1, hist =>
      onlineStep gamma
        (emFold gamma init T (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
        (hist ⟨T, Nat.lt_succ_self T⟩)

/-- Causal online tensor-chain EM algorithm using only `EmPub`. -/
def emAlg (pub : EmPub) : Algorithm Unit (Fin pub.rank → ℝ) (EmOut pub) where
  query _ _ := ()
  output T hist :=
    let stat := emFold pub.gamma pub.initStat T hist
    { stat := stat
      pushed := chainForward stat pub.cores }

private lemma fold_eq (p : EmPub) (inst : EmInst p)
    (o : Oracle Unit Unit (Fin p.rank → ℝ))
    (hAdm : ∀ t s q, o.answer t s q = inst.obs t) :
    ∀ T : ℕ, emFold p.gamma p.initStat T (trace o () (emAlg p) T) =
      emIter p.gamma p.initStat inst.obs T
  | 0 => rfl
  | T + 1 => by
      simp only [emFold, emIter]
      have hPrev :
          (fun i : Fin T ↦ trace o () (emAlg p) (T + 1) ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
            trace o () (emAlg p) T := by
        funext i
        exact trace_prefix o () (emAlg p) T i
      rw [hPrev, fold_eq p inst o hAdm T, trace_last o () (emAlg p) T, hAdm]

private lemma iter_pos {r : ℕ} (gamma : ℝ) (init : Fin r → ℝ) (obs : ℕ → Fin r → ℝ)
    (hG0 : 0 ≤ gamma) (hG1 : gamma < 1)
    (hInit : ∀ i, 0 < init i) (hObs : ∀ t i, 0 ≤ obs t i) :
    ∀ t i, 0 < emIter gamma init obs t i
  | 0, i => hInit i
  | t + 1, i => step_pos gamma _ _ hG0 hG1 (iter_pos gamma init obs hG0 hG1 hInit hObs t) (hObs t) i

private lemma iter_sum {r : ℕ} (gamma : ℝ) (init : Fin r → ℝ) (obs : ℕ → Fin r → ℝ)
    (hInit : ∑ i : Fin r, init i = 1) (hObs : ∀ t, ∑ i : Fin r, obs t i = 1) :
    ∀ t, ∑ i : Fin r, emIter gamma init obs t i = 1
  | 0 => hInit
  | t + 1 => step_simplex gamma _ _ (iter_sum gamma init obs hInit hObs t) (hObs t)

private lemma chain_nonneg {r : ℕ} (cores : List (Fin r → Fin r → ℝ)) :
    ∀ pi : Fin r → ℝ,
      (∀ i, 0 ≤ pi i) →
      (∀ M ∈ cores, ∀ i j, 0 ≤ M i j) →
      ∀ j, 0 ≤ chainForward pi cores j := by
  induction cores with
  | nil =>
      intro pi hPi _ j
      exact hPi j
  | cons head tail ih =>
      intro pi hPi hCores j
      simp only [chainForward, List.foldl_cons]
      refine ih (pushForward pi head) ?_ ?_ j
      · exact push_nonneg pi head hPi (hCores head List.mem_cons_self)
      · exact fun M hM ↦ hCores M (List.mem_cons_of_mem head hM)

/-- Upper bound: `T` causal oracle steps preserve strict positivity, unit simplex mass, and
nonnegative unit-mass tensor-chain contraction. -/
theorem emUpper : UpperBound emSpec emBudget := by
  refine ⟨emAlg, ?_⟩
  intro p hValid inst o hAdm
  rcases hValid with ⟨_, hG0, hG1, hInitPos, hInitSum, hCores⟩
  have hStat :
      (run o () (emAlg p) (emBudget p)).stat = emIter p.gamma p.initStat inst.obs p.steps :=
    fold_eq p inst o hAdm p.steps
  have hPos : ∀ i : Fin p.rank, 0 < (run o () (emAlg p) (emBudget p)).stat i := by
    rw [hStat]
    exact iter_pos p.gamma p.initStat inst.obs hG0.le hG1 hInitPos inst.hNonneg p.steps
  have hSum : ∑ i : Fin p.rank, (run o () (emAlg p) (emBudget p)).stat i = 1 := by
    rw [hStat]
    exact iter_sum p.gamma p.initStat inst.obs hInitSum inst.hSum p.steps
  refine ⟨hStat, hPos, hSum, rfl, ?_, ?_⟩
  · exact chain_nonneg p.cores _ (fun i ↦ (hPos i).le) (fun M hM ↦ (hCores M hM).1)
  · exact chain_sum _ p.cores hSum (fun M hM ↦ (hCores M hM).2)

private lemma iter_eq {r : ℕ} (gamma : ℝ) (init : Fin r → ℝ) (obs0 obs1 : ℕ → Fin r → ℝ) :
    ∀ T : ℕ, (∀ t < T, obs0 t = obs1 t) → emIter gamma init obs0 T = emIter gamma init obs1 T
  | 0, _ => rfl
  | T + 1, hEq => by
      simp only [emIter]
      rw [iter_eq gamma init obs0 obs1 T (fun t ht ↦ hEq t (Nat.lt_succ_of_lt ht)),
        hEq T (Nat.lt_succ_self T)]

private lemma iter_gap {r : ℕ} (gamma : ℝ) (init : Fin r → ℝ) (obs0 obs1 : ℕ → Fin r → ℝ)
    (T : ℕ) (i1 : Fin r) (hG0 : 0 < gamma) (hG1 : gamma < 1)
    (hPre : ∀ t < T, obs0 t = obs1 t)
    (hPost0 : ∀ t, T ≤ t → obs0 t i1 = 0)
    (hPost1 : ∀ t, T ≤ t → obs1 t i1 = 1) :
    ∀ k : ℕ,
      emIter gamma init obs0 (T + 1 + k) i1 < emIter gamma init obs1 (T + 1 + k) i1
  | 0 => by
      have hSame := iter_eq gamma init obs0 obs1 T hPre
      simp only [emIter, onlineStep, hSame, hPost0 T le_rfl, hPost1 T le_rfl]
      linarith
  | k + 1 => by
      have ih := iter_gap gamma init obs0 obs1 T i1 hG0 hG1 hPre hPost0 hPost1 k
      have hGe : T ≤ T + 1 + k := by omega
      have hIdx : T + 1 + (k + 1) = (T + 1 + k) + 1 := by omega
      rw [hIdx]
      simp only [emIter, onlineStep, hPost0 _ hGe, hPost1 _ hGe]
      have h1 : 0 < 1 - gamma := sub_pos.mpr hG1
      nlinarith

/-- Lower bound: strictly fewer than `T` oracle steps cannot identify the `T`-step Online EM
sufficient statistic when `γ ∈ (0, 1)` and `rank ≥ 2`. -/
theorem emLower : LowerBound emSpec emBudget := by
  intro make p hValid T hT
  dsimp only [emSpec, emBudget] at p hValid hT ⊢
  rcases hValid with ⟨hRank, hG0, hG1, _, _, _⟩
  let i0 : Fin p.rank := ⟨0, by omega⟩
  let i1 : Fin p.rank := ⟨1, by omega⟩
  let e0 : Fin p.rank → ℝ := fun i ↦ if i.val = 0 then 1 else 0
  let e1 : Fin p.rank → ℝ := fun i ↦ if i.val = 1 then 1 else 0
  have he0Nonneg : ∀ i, 0 ≤ e0 i := fun i ↦ by
    by_cases h : i.val = 0 <;> simp [e0, h]
  have he1Nonneg : ∀ i, 0 ≤ e1 i := fun i ↦ by
    by_cases h : i.val = 1 <;> simp [e1, h]
  have he0Sum : ∑ i : Fin p.rank, e0 i = 1 := by
    rw [Finset.sum_eq_single i0]
    · simp [e0, i0]
    · intro i _ hi
      have hne : i.val ≠ 0 := fun h ↦ hi (Fin.ext h)
      simp [e0, hne]
    · intro h; exact (h (Finset.mem_univ i0)).elim
  have he1Sum : ∑ i : Fin p.rank, e1 i = 1 := by
    rw [Finset.sum_eq_single i1]
    · simp [e1, i1]
    · intro i _ hi
      have hne : i.val ≠ 1 := fun h ↦ hi (Fin.ext h)
      simp [e1, hne]
    · intro h; exact (h (Finset.mem_univ i1)).elim
  let inst0 : EmInst p :=
    { obs := fun _ ↦ e0
      hNonneg := fun _ i ↦ he0Nonneg i
      hSum := fun _ ↦ he0Sum }
  let inst1 : EmInst p :=
    { obs := fun t ↦ if t < T then e0 else e1
      hNonneg := fun t i ↦ by
        split_ifs
        · exact he0Nonneg i
        · exact he1Nonneg i
      hSum := fun t ↦ by
        split_ifs
        · exact he0Sum
        · exact he1Sum }
  let o0 : Oracle Unit Unit (Fin p.rank → ℝ) := ⟨fun t _ _ ↦ inst0.obs t⟩
  let o1 : Oracle Unit Unit (Fin p.rank → ℝ) := ⟨fun t _ _ ↦ inst1.obs t⟩
  have hSame : run o0 () (make p) T = run o1 () (make p) T := by
    refine run_congr o0 o1 () (make p) T fun t ht ↦ ?_
    simp [o0, o1, inst0, inst1, ht]
  by_cases hOk : emSpec.succeeds p inst0 (fun s ↦ run o0 s (make p) T)
  · refine ⟨inst1, o1, fun _ _ _ ↦ rfl, fun hOk1 ↦ ?_⟩
    have hEq0 : (run o0 () (make p) T).stat = emIter p.gamma p.initStat inst0.obs p.steps := hOk.1
    have hEq1 : (run o1 () (make p) T).stat = emIter p.gamma p.initStat inst1.obs p.steps := hOk1.1
    have hGap := iter_gap p.gamma p.initStat inst0.obs inst1.obs T i1 hG0 hG1
      (fun t ht ↦ by simp [inst0, inst1, ht])
      (fun t _ ↦ by simp [inst0, e0, i1])
      (fun t ht ↦ by
        have hNot : ¬ t < T := Nat.not_lt.mpr ht
        simp [inst1, hNot, e1, i1])
      (p.steps - T - 1)
    have hSteps : T + 1 + (p.steps - T - 1) = p.steps := by omega
    rw [hSteps] at hGap
    rw [hSame, hEq1] at hEq0
    have hAt := congrFun hEq0 i1
    linarith
  · exact ⟨inst0, o0, fun _ _ _ ↦ rfl, hOk⟩

/-- Certified `T`-query minimax tightness for `emSpec`. -/
theorem emTight : TightBound emSpec emBudget emBudget :=
  ⟨emLower, emUpper⟩

end

end BauxResearch.Bench.OnlineEm
