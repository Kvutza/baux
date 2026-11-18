import Mathlib.Data.Matrix.Mul
import BauxResearch.Bench.Template
import BauxResearch.Optimization.WakeFlow

/-!
# Sealed Benchmark Setup: Multi-Sample Wake–Sleep Readout & Ridge Projection

Quantifier-isolated `Setup` for `K`-sample Wake–Sleep contrastive readout estimation paired with
RMSNorm sphere tangent projection and statistical Gauss–Newton ridge pullback optimality.

- `Public` exposes the vocabulary size `V`, hidden dimension `d`, sample count `K`, readout table
  `E`, target token `y`, hidden state `h`, and ridge damping `τ`.
- `Seed` carries the `K` i.i.d. readout draws `s : Fin K → Fin V`.
- Hidden `Inst` carries the unknown softmax distribution `p` and the ridge normal-equation triple
  `(H, X, G)`.
- `succeeds` requires exact unbiasedness, exact `1 / K` trace-variance reduction, exact RMSNorm
  sphere tangency + alignment, and global ridge variational optimality.
-/

namespace BauxResearch.Bench.WakeReadout

open Matrix
open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization.WakeFlow

noncomputable section

/-- Public parameters observed by the Wake–Sleep readout algorithm. -/
structure WakePub where
  vocab : ℕ
  dim : ℕ
  samples : ℕ
  embed : Fin vocab → Fin dim → ℝ
  target : Fin vocab
  hidden : Fin dim → ℝ
  tau : ℝ

/-- Full parameter tuple adding hidden batch size for the ridge normal equation. -/
structure WakeParams where
  pub : WakePub
  batch : ℕ

/-- Per-seed algorithm output: contrastive score estimate and sphere-tangent projection. -/
structure WakeOut (pub : WakePub) where
  est : Fin pub.dim → ℝ
  tangent : Fin pub.dim → ℝ

/-- Hidden softmax distribution and ridge pullback normal-equation instance. -/
structure WakeInst (p : WakeParams) where
  prob : Fin p.pub.vocab → ℝ
  hNonneg : ∀ v, 0 ≤ prob v
  hSum : ∑ v : Fin p.pub.vocab, prob v = 1
  actMat : Matrix (Fin p.batch) (Fin p.pub.dim) ℝ
  inpMat : Matrix (Fin p.batch) (Fin p.pub.dim) ℝ
  ridgeGain : Matrix (Fin p.pub.dim) (Fin p.pub.dim) ℝ
  hNorm :
    (actMatᵀ * actMat + p.pub.tau • (1 : Matrix (Fin p.pub.dim) (Fin p.pub.dim) ℝ)) *
      ridgeGain = actMatᵀ * inpMat

/-- Exact `K`-sample query budget for Wake–Sleep readout estimation. -/
def wakeBudget (p : WakeParams) : ℕ := p.pub.samples

/-- Sealed benchmark setup for `K`-sample Wake–Sleep readout unbiasedness, `1 / K` variance
reduction, RMSNorm sphere projection, and ridge variational optimality. -/
def wakeSpec : Setup.{0, 0, 0} where
  Public := WakePub
  Params := WakeParams
  pub := WakeParams.pub
  Seed p := Fin p.pub.samples → Fin p.pub.vocab
  Inst := WakeInst
  Query _ := Unit
  Reply pub := Fin pub.vocab
  Output := WakeOut
  valid p :=
    0 < p.pub.samples ∧
      0 < p.pub.tau ∧
      0 < p.pub.hidden ⬝ᵥ p.pub.hidden ∧
      ∃ u v : Fin p.pub.vocab, ∃ r : Fin p.pub.dim, p.pub.embed u r ≠ p.pub.embed v r
  admissible p _ o :=
    ∀ (t : ℕ) (ht : t < p.pub.samples) s q, o.answer t s q = s ⟨t, ht⟩
  succeeds p inst out :=
    (∀ r : Fin p.pub.dim,
      ∑ s : Fin p.pub.samples → Fin p.pub.vocab,
        prodProb inst.prob s * (out s).est r =
          wakeScore inst.prob p.pub.embed p.pub.target r) ∧
    (∑ s : Fin p.pub.samples → Fin p.pub.vocab,
      prodProb inst.prob s *
        ∑ r : Fin p.pub.dim,
          ((out s).est r - wakeScore inst.prob p.pub.embed p.pub.target r) ^ 2 =
      (1 / (p.pub.samples : ℝ)) *
        ∑ v : Fin p.pub.vocab, inst.prob v *
          ∑ r : Fin p.pub.dim,
            (p.pub.embed v r - wakeMean inst.prob p.pub.embed r) ^ 2) ∧
    (∀ s : Fin p.pub.samples → Fin p.pub.vocab,
      (out s).tangent ⬝ᵥ p.pub.hidden = 0 ∧
        (out s).tangent ⬝ᵥ (out s).est = (out s).tangent ⬝ᵥ (out s).tangent) ∧
    (∀ B : Matrix (Fin p.pub.dim) (Fin p.pub.dim) ℝ,
      ridgeRisk inst.actMat inst.inpMat p.pub.tau inst.ridgeGain ≤
        ridgeRisk inst.actMat inst.inpMat p.pub.tau (inst.ridgeGain + B))

end

end BauxResearch.Bench.WakeReadout
