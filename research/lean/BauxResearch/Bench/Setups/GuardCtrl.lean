import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import BauxResearch.Bench.Template
import BauxResearch.Optimization.EnnCommit
import BauxResearch.Optimization.Reliability
import BauxResearch.Optimization.SelfInteracting

/-!
# Sealed Benchmark Setup: Guarded Commit, Beta Reliability & Boltzmann Occupation Center

Quantifier-isolated `Setup` unifying three control invariants of BAUX's surrogate loop:
1. Guarded monotone scalar commit (`EnnCommit.commit_le`),
2. Discounted Beta adequacy evidence bound and calibrated geometric decay
   (`Reliability.BetaState.evidenceBound`, `Reliability.calibDecay`),
3. Self-interacting Boltzmann Laplace concentration and ENN denoising quadratic energy
   decomposition (`SelfInteracting.boltzmann_dist`, `SelfInteracting.energy_decomp`).
-/

namespace BauxResearch.Bench.GuardCtrl

open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization
open BauxResearch.Optimization.EnnCommit
open BauxResearch.Optimization.SelfInteracting

noncomputable section

/-- Public controller hyperparameters observed by the guarded-commit algorithm. -/
structure GuardPub where
  dim : ℕ
  archSize : ℕ
  margin : ℝ
  decay : ℝ
  betaTemp : ℝ

/-- Full parameter tuple adding hidden Boltzmann optimality gap and archive diameter. -/
structure GuardParams where
  pub : GuardPub
  gap : ℝ
  diam : ℝ

/-- Oracle snapshot supplying incumbent/candidate losses, Beta state, and weighted archive. -/
structure GuardReply (pub : GuardPub) where
  incPt : Fin pub.dim → ℝ
  candPt : Fin pub.dim → ℝ
  incLoss : ℝ
  candLoss : ℝ
  betaSt : BetaState
  archPts : Fin pub.archSize → Fin pub.dim → ℝ
  archLoss : Fin pub.archSize → ℝ
  weights : Fin pub.archSize → ℝ

/-- Controller output: committed iterate, updated Beta state, Boltzmann center, denoising target. -/
structure GuardOut (pub : GuardPub) where
  nextPt : Fin pub.dim → ℝ
  nextBeta : BetaState
  boltzPt : Fin pub.dim → ℝ
  denoisePt : Fin pub.dim → ℝ

/-- Admissible hidden objective, reliability state, and self-interacting archive instance. -/
structure GuardInst (p : GuardParams) where
  obj : (Fin p.pub.dim → ℝ) → ℝ
  incPt : Fin p.pub.dim → ℝ
  candPt : Fin p.pub.dim → ℝ
  betaSt : BetaState
  hBeta : betaSt.evidence ≤ 1 / (1 - p.pub.decay)
  archPts : Fin p.pub.archSize → Fin p.pub.dim → ℝ
  archLoss : Fin p.pub.archSize → ℝ
  bestIdx : Fin p.pub.archSize
  hGap : ∀ s, s ≠ bestIdx → archLoss bestIdx + p.gap ≤ archLoss s
  hDiam : ∀ s j, |archPts s j - archPts bestIdx j| ≤ p.diam
  weights : Fin p.pub.archSize → ℝ
  hMass : ∑ i : Fin p.pub.archSize, weights i ≠ 0

/-- Convert a hidden `GuardInst` into its observable one-step `GuardReply`. -/
def guardReply {p : GuardParams} (inst : GuardInst p) : GuardReply p.pub where
  incPt := inst.incPt
  candPt := inst.candPt
  incLoss := inst.obj inst.incPt
  candLoss := inst.obj inst.candPt
  betaSt := inst.betaSt
  archPts := inst.archPts
  archLoss := inst.archLoss
  weights := inst.weights

/-- Exact one-query budget for guarded commit, reliability update, and Boltzmann centering. -/
def guardBudget (_ : GuardParams) : ℕ := 1

/-- Sealed benchmark setup for guarded monotone commit, Beta reliability boundedness, and
self-interacting Boltzmann / ENN denoising invariants. -/
def guardSpec : Setup.{0, 0, 0} where
  Public := GuardPub
  Params := GuardParams
  pub := GuardParams.pub
  Seed _ := Unit
  Inst := GuardInst
  Query _ := Unit
  Reply := GuardReply
  Output := GuardOut
  valid p :=
    0 < p.pub.dim ∧
      0 < p.pub.archSize ∧
      0 ≤ p.pub.margin ∧
      0 ≤ p.pub.decay ∧ p.pub.decay < 1 ∧
      0 ≤ p.pub.betaTemp ∧
      0 ≤ p.diam
  admissible _ inst o := ∀ t s q, o.answer t s q = guardReply inst
  succeeds p inst out :=
    let res := out ()
    res.nextPt = objectiveCommit inst.obj inst.incPt inst.candPt p.pub.margin ∧
      inst.obj res.nextPt ≤ inst.obj inst.incPt ∧
      res.nextBeta.evidence ≤ 1 / (1 - p.pub.decay) ∧
      res.nextBeta.inadequate - 1 = p.pub.decay * (inst.betaSt.inadequate - 1) ∧
      (∀ j : Fin p.pub.dim,
        |res.boltzPt j - inst.archPts inst.bestIdx j| ≤
          p.diam * ((Finset.univ.erase inst.bestIdx).card : ℝ) *
            Real.exp (-p.pub.betaTemp * p.gap)) ∧
      (∀ (u : Fin p.pub.dim → ℝ) (j : Fin p.pub.dim),
        ∑ i : Fin p.pub.archSize, inst.weights i * (u j - inst.archPts i j) ^ 2 =
          (∑ i : Fin p.pub.archSize, inst.weights i) * (u j - res.denoisePt j) ^ 2 +
            ∑ i : Fin p.pub.archSize,
              inst.weights i * (inst.archPts i j - res.denoisePt j) ^ 2)

end

end BauxResearch.Bench.GuardCtrl
