import Mathlib.Tactic
import BauxResearch.Bench.Setups.GuardCtrl

/-!
# Benchmark Theorems: Guarded Commit, Beta Reliability & Boltzmann Occupation Center

Certifies exact 1-query minimax tightness (`guardUpper`, `guardLower`, `guardTight`) on
`guardSpec`, reusing `EnnCommit.commit_le`, `Reliability.BetaState.evidenceBound`,
`Reliability.calibDecay`, `SelfInteracting.boltzmann_dist`, and `SelfInteracting.energy_decomp`.
-/

namespace BauxResearch.Bench.GuardCtrl

open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization
open BauxResearch.Optimization.EnnCommit
open BauxResearch.Optimization.SelfInteracting

noncomputable section

private def initBeta : BetaState where
  adequate := 1
  inadequate := 1
  hAdequate := le_rfl
  hInadequate := le_rfl

/-- Causal one-query controller executing guarded commit, calibrated Beta update, Boltzmann
centering, and ENN denoising target evaluation. -/
def guardAlg (pub : GuardPub) : Algorithm Unit (GuardReply pub) (GuardOut pub) where
  query _ _ := ()
  output T hist :=
    if hT : 0 < T then
      let r := hist ⟨0, hT⟩
      { nextPt := scalarCommit r.incPt r.candPt (-r.incLoss) (-r.candLoss) pub.margin
        nextBeta :=
          if hD : 0 ≤ pub.decay then
            r.betaSt.update pub.decay 1 hD (by norm_num) (by norm_num)
          else
            r.betaSt
        boltzPt := boltzmannCenter pub.betaTemp r.archPts r.archLoss
        denoisePt := denoisingTarget r.weights r.archPts }
    else
      { nextPt := fun _ ↦ 0
        nextBeta := initBeta
        boltzPt := fun _ ↦ 0
        denoisePt := fun _ ↦ 0 }

/-- Upper bound: one oracle query certifies guarded monotone objective non-increase, steady-state
Beta evidence boundedness, geometric decay of inadequate evidence, Laplace concentration of the
Boltzmann center, and exact ENN denoising energy decomposition. -/
theorem guardUpper : UpperBound guardSpec guardBudget := by
  refine ⟨guardAlg, ?_⟩
  intro p hValid inst o hAdm
  dsimp only [guardSpec] at p inst o hValid hAdm ⊢
  rcases hValid with ⟨_, _, hMargin, hDec0, hDec1, hBeta0, hDiam0⟩
  set hist := trace o () (guardAlg p.pub) 1
  have hReply : hist ⟨0, Nat.lt_succ_self 0⟩ = guardReply inst := by
    dsimp only [hist]
    rw [trace_last o () (guardAlg p.pub) 0]
    exact hAdm 0 () _
  have hRun :
      run o () (guardAlg p.pub) (guardBudget p) =
        { nextPt := objectiveCommit inst.obj inst.incPt inst.candPt p.pub.margin
          nextBeta := inst.betaSt.update p.pub.decay 1 hDec0 (by norm_num) (by norm_num)
          boltzPt := boltzmannCenter p.pub.betaTemp inst.archPts inst.archLoss
          denoisePt := denoisingTarget inst.weights inst.archPts } := by
    change (guardAlg p.pub).output 1 hist = _
    simp only [guardAlg, Nat.zero_lt_one, ↓reduceDIte, hReply, guardReply, hDec0, objectiveCommit]
  rw [hRun]
  refine ⟨rfl, commit_le inst.obj inst.incPt inst.candPt p.pub.margin hMargin, ?_, ?_, ?_, ?_⟩
  · exact BetaState.evidenceBound inst.betaSt p.pub.decay 1 hDec0 hDec1
      (by norm_num) (by norm_num) inst.hBeta
  · exact calibDecay inst.betaSt p.pub.decay hDec0
  · intro j
    exact boltzmann_dist p.pub.betaTemp p.gap p.diam inst.archPts inst.archLoss
      inst.bestIdx j hBeta0 hDiam0 inst.hGap (fun s ↦ inst.hDiam s j)
  · intro u j
    exact energy_decomp inst.weights inst.archPts u j inst.hMass

private def mkInst (p : GuardParams) (hArch : 0 < p.pub.archSize)
    (hDec1 : p.pub.decay < 1) (hDiam0 : 0 ≤ p.diam) (c : ℝ) : GuardInst p :=
  let i0 : Fin p.pub.archSize := ⟨0, hArch⟩
  { obj := fun _ ↦ 0
    incPt := fun _ ↦ c
    candPt := fun _ ↦ c
    betaSt := initBeta
    hBeta := by
      have hPos : 0 < 1 - p.pub.decay := sub_pos.mpr hDec1
      have hEv : initBeta.evidence = 0 := by simp [initBeta, BetaState.evidence]
      rw [hEv]
      exact div_nonneg (by norm_num) hPos.le
    archPts := fun _ _ ↦ 0
    archLoss := fun s ↦ if s = i0 then 0 else p.gap
    bestIdx := i0
    hGap := fun s hs ↦ by simp [hs]
    hDiam := fun _ _ ↦ by simpa using hDiam0
    weights := fun s ↦ if s = i0 then 1 else 0
    hMass := by
      rw [Finset.sum_eq_single i0]
      · norm_num
      · intro i _ hi; simp [hi]
      · intro h; exact (h (Finset.mem_univ i0)).elim }

/-- Lower bound: zero oracle queries cannot identify the committed iterate across admissible
guarded-commit instances. -/
theorem guardLower : LowerBound guardSpec guardBudget := by
  intro make p hValid T hT
  dsimp only [guardSpec, guardBudget] at p hValid hT ⊢
  have hT0 : T = 0 := Nat.lt_one_iff.mp hT
  subst hT0
  rcases hValid with ⟨hDim, hArch, _, _, hDec1, _, hDiam0⟩
  let inst0 := mkInst p hArch hDec1 hDiam0 0
  let inst1 := mkInst p hArch hDec1 hDiam0 1
  let o0 : Oracle Unit Unit (GuardReply p.pub) := ⟨fun _ _ _ ↦ guardReply inst0⟩
  let o1 : Oracle Unit Unit (GuardReply p.pub) := ⟨fun _ _ _ ↦ guardReply inst1⟩
  have hSame : run o0 () (make p.pub) 0 = run o1 () (make p.pub) 0 :=
    run_congr o0 o1 () (make p.pub) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  let j0 : Fin p.pub.dim := ⟨0, hDim⟩
  by_cases hOk : guardSpec.succeeds p inst0 (fun s ↦ run o0 s (make p.pub) 0)
  · refine ⟨inst1, o1, fun _ _ _ ↦ rfl, fun hOk1 ↦ ?_⟩
    have h0 : (run o0 () (make p.pub) 0).nextPt j0 = 0 := by
      have hEq := congrFun hOk.1 j0
      simp only [inst0, mkInst, objectiveCommit, scalarCommit, accepts, ite_self] at hEq
      exact hEq
    have h1 : (run o1 () (make p.pub) 0).nextPt j0 = 1 := by
      have hEq := congrFun hOk1.1 j0
      simp only [inst1, mkInst, objectiveCommit, scalarCommit, accepts, ite_self] at hEq
      exact hEq
    rw [hSame] at h0
    linarith
  · exact ⟨inst0, o0, fun _ _ _ ↦ rfl, hOk⟩

/-- Certified 1-query minimax tightness for `guardSpec`. -/
theorem guardTight : TightBound guardSpec guardBudget guardBudget :=
  ⟨guardLower, guardUpper⟩

end

end BauxResearch.Bench.GuardCtrl
