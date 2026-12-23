import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Mul
import BauxResearch.Bench.Template
import BauxResearch.Optimization.ManifoldEnn
import BauxResearch.Optimization.RiemannTrust
import BauxResearch.Optimization.VariableMetric

/-!
# Sealed Benchmark Setup: Variable-Metric Riemannian Trust Region & Poincaré Envelope

Quantifier-isolated `Setup` for one-step variable-metric Riemannian trust-region containment on
the Fisher–Rao Hellinger sphere `S^{d-1}` paired with the Poincaré upper half-space conformal
branch-and-bound lower envelope.

- `Public` exposes only the shaping rank `k` and sphere dimension `d`.
- Hidden `Params` carries the ambient seed trust radius `delta`.
- Hidden `Inst` carries the local shaping matrix `M`, isotropic seed `z`, unit incumbent `ψ`, and
  Poincaré half-space query/candidate scales `(b, s_q, s)`.
-/

namespace BauxResearch.Bench.ManifoldTr

open BauxResearch.Bench
open BauxResearch.Optimization.ManifoldEnn
open BauxResearch.Optimization.RiemannTrust
open BauxResearch.Optimization.VariableMetric

noncomputable section

/-- Public dimensions observed by the Riemannian trust-region algorithm. -/
structure TrustPub where
  rank : ℕ
  dim : ℕ

/-- Parameter tuple pairing public dimensions with hidden seed trust-region radius `delta`. -/
structure TrustParams where
  pub : TrustPub
  delta : ℝ

/-- Local variable-metric and Poincaré half-space geometry snapshot returned by the oracle. -/
structure TrustReply (pub : TrustPub) where
  mat : Matrix (Fin pub.rank) (Fin pub.dim) ℝ
  seedVec : Fin pub.dim → ℝ
  basePt : Fin pub.dim → ℝ
  baseDist : ℝ
  qScale : ℝ
  ptScale : ℝ

/-- Algorithm output: retracted sphere candidate, chord cap, and Poincaré lower envelope. -/
structure TrustOut (pub : TrustPub) where
  nextPt : Fin pub.dim → ℝ
  chordCap : ℝ
  poincLow : ℝ

/-- Admissible Riemannian trust-region and Poincaré geometry instance. -/
structure TrustInst (p : TrustParams) where
  reply : TrustReply p.pub
  hUnit : normSq reply.basePt = 1
  hTan : isTangent reply.basePt (applyMetric reply.mat reply.seedVec)
  hBall : normSq reply.seedVec ≤ p.delta ^ 2
  hSeed : ∃ j : Fin p.pub.dim, reply.seedVec j ≠ 0
  hQpos : 0 < reply.qScale
  hSpos : 0 < reply.ptScale

/-- Exact oracle budget for one-step Riemannian trust-region & Poincaré certification. -/
def trustBudget (_ : TrustParams) : ℕ := 1

/-- Sealed benchmark setup for variable-metric Riemannian trust-region containment and Poincaré
conformal lower-envelope certification. -/
def trustSpec : Setup.{0, 0, 0} where
  Public := TrustPub
  Params := TrustParams
  pub := TrustParams.pub
  Seed _ := Unit
  Inst := TrustInst
  Query _ := Unit
  Reply := TrustReply
  Output := TrustOut
  valid p := 2 ≤ p.pub.dim ∧ 0 < p.delta
  admissible _ inst o := ∀ t s q, o.answer t s q = inst.reply
  succeeds p inst out :=
    let res := out ()
    let r := inst.reply
    let xi := applyMetric r.mat r.seedVec
    let rad := Real.sqrt (r.baseDist ^ 2 + r.qScale ^ 2)
    let cap := 2 - 2 / Real.sqrt (1 + p.delta ^ 2 * (1 + frobSq r.mat) ^ 2)
    normSq res.nextPt = 1 ∧
      hellingerSq r.basePt res.nextPt = res.chordCap ∧
      res.chordCap < 2 ∧
      res.chordCap ≤ cap ∧
      normSq r.seedVec ≤ dotProduct r.seedVec ((shapingMatrix r.mat).mulVec r.seedVec) ∧
      0 < dotProduct r.seedVec ((shapingMatrix r.mat).mulVec r.seedVec) ∧
      normSq xi ≤ p.delta ^ 2 * (1 + frobSq r.mat) ^ 2 ∧
      res.poincLow = halfspaceFloor rad r.qScale ∧
      res.poincLow ≤ halfspaceDelta r.baseDist r.qScale r.ptScale

end

end BauxResearch.Bench.ManifoldTr
