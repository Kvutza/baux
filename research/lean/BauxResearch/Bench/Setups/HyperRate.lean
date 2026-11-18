import BauxResearch.Bench.Template
import BauxResearch.Optimization.HyperFaml
import BauxResearch.Optimization.MetricPolar
import BauxResearch.Forward.LossGeometry

/-!
# Sealed Setups for Hyperbolic Deterministic Rate and Polar Express Spectral Conditioning

Defines two quantifier-isolated, minimizable `Setup` specifications connecting
`BauxResearch.Optimization.{HyperFaml, MetricPolar}` with `BauxResearch.Forward.LossGeometry`:

1. `detSpec`: Deterministic 1-eval/step matrix-smooth optimization (`HyperFaml.det_rate`,
   `Forward.LossGeometry.{logitLipschitz, averageBound}`) targeting dual gradient accuracy `ε > 0`
   with `O(Δ · L^{1/2} · L₂^{1/4} · ε^{-7/4})` query complexity.
2. `polarSpec`: `k`-step odd-polynomial Polar Express spectral conditioning (`s ↦ a s + b s³ + c s⁵`
   and Newton–Schulz odd cubic `s ↦ (3/2) s - (1/2) s³`) modeling `mnd-diag` (`k=0`),
   `mnd-polar2` (`k=2`), and `mnd-polar` (`k=5`) with `HyperFaml.inexact_reg` additive defect
   `δ_pol` and `O(log(1/σ_min) + log log(1/δ))` iteration complexity.
-/

namespace BauxResearch.Bench.Setups.HyperRate

noncomputable section

open Matrix
open scoped BigOperators NNReal
open BauxResearch.Bench
open BauxResearch.Optimization
open BauxResearch.Forward

/-! ### 1. Deterministic 1-Eval/Step Matrix-Smooth Optimization Setup (`detSpec`) -/

/-- Public dimensions, smoothness parameters, and target accuracy for deterministic O2NC. -/
structure DetPub where
  m : ℕ
  n : ℕ
  tokens : ℕ
  width : ℕ
  gap : ℝ
  smooth : ℝ
  hess : ℝ
  eps : ℝ
  logitLip : ℝ≥0

/-- Hidden deterministic matrix-smooth optimization instance (objective, minimizer, rollout). -/
structure DetInst (p : DetPub) where
  init : Matrix (Fin p.m) (Fin p.n) ℝ
  opt : Matrix (Fin p.m) (Fin p.n) ℝ
  logits : Matrix (Fin p.m) (Fin p.n) ℝ → Rows p.tokens p.width
  targets : Fin p.tokens → Fin p.width
  gnorm : Matrix (Fin p.m) (Fin p.n) ℝ → ℝ
  rollout : ℝ → ℕ → ℕ → Matrix (Fin p.m) (Fin p.n) ℝ

/-- Token-averaged log-loss objective derived from `Forward.logLoss`. -/
def detLoss {p : DetPub} (inst : DetInst p) (W : Matrix (Fin p.m) (Fin p.n) ℝ) : ℝ :=
  average (fun tok ↦ logLoss (inst.logits W tok) (inst.targets tok))

/-- Explicit `O(Δ · L^{1/2} · L₂^{1/4} · ε^{-7/4})` query budget from `HyperFaml.det_rate`. -/
def detBudget (p : DetPub) : ℕ :=
  Nat.ceil (p.gap * (p.eps / 4) ^ (-(7 : ℝ) / 4) *
    p.smooth ^ ((1 : ℝ) / 2) * p.hess ^ ((1 : ℝ) / 4))

/-- Sealed deterministic 1-eval/step matrix-smooth optimization setup (`Public` hides `opt`). -/
def detSpec : Setup.{0, 0, 0} where
  Public := DetPub
  Params := DetPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := DetInst
  Query := fun _ ↦ ℝ × ℕ
  Reply := fun u ↦ Matrix (Fin u.m) (Fin u.n) ℝ × ℝ
  Output := fun u ↦ Matrix (Fin u.m) (Fin u.n) ℝ
  valid := fun p ↦
    0 < p.tokens ∧ 0 < p.width ∧ 0 < p.gap ∧ 0 < p.smooth ∧ 0 < p.hess ∧ 0 < p.eps ∧
      p.eps * p.hess ≤ 4 * p.smooth ^ 2
  admissible := fun p inst o ↦
    (∀ W, 0 ≤ inst.gnorm W) ∧
    detLoss inst inst.init - detLoss inst inst.opt ≤ p.gap ∧
    (∀ (D : ℝ) (T K : ℕ), 0 < D → 0 < T → 0 < K →
      (∑ t : Fin K, inst.gnorm (inst.rollout D T t.val)) / (K : ℝ) ≤
        (detLoss inst inst.init - detLoss inst inst.opt) / (D * (K : ℝ)) +
          p.smooth * D / (T : ℝ) + p.hess * (T : ℝ) ^ 2 * D ^ 2) ∧
    (∀ t s q, o.answer t s q =
      (inst.rollout q.1 q.2 t, inst.gnorm (inst.rollout q.1 q.2 t)))
  succeeds := fun p inst out ↦
    let W := out ()
    inst.gnorm W ≤ p.eps ∧
    (∀ (tok : Fin p.tokens) (W' : Matrix (Fin p.m) (Fin p.n) ℝ),
      |logLoss (inst.logits W tok) (inst.targets tok) -
        logLoss (inst.logits W' tok) (inst.targets tok)| ≤
        2 * dist (inst.logits W tok) (inst.logits W' tok)) ∧
    (∀ (W' : Matrix (Fin p.m) (Fin p.n) ℝ) (r : ℝ),
      (∀ tok idx, |inst.logits W tok idx - inst.logits W' tok idx| ≤ (p.logitLip : ℝ) * r) →
      |detLoss inst W - detLoss inst W'| ≤ 2 * (p.logitLip : ℝ) * r)

/-! ### 2. `k`-Step Odd-Polynomial Polar Express Spectral Conditioning Setup (`polarSpec`) -/

/-- One odd quintic/cubic spectral map `s ↦ a s + b s³ + c s⁵`. -/
def oddEval (c : ℝ × ℝ × ℝ) (s : ℝ) : ℝ :=
  c.1 * s + c.2.1 * s ^ 3 + c.2.2 * s ^ 5

/-- Composition of a `k`-step odd-polynomial Polar Express schedule on a singular value `s`. -/
def oddCompose : List (ℝ × ℝ × ℝ) → ℝ → ℝ
  | [], s => s
  | c :: rest, s => oddCompose rest (oddEval c s)

/-- Public shape, spectral floor `σ_min ∈ (0, 1]`, and target polar defect `δ > 0`. -/
structure PolarPub where
  m : ℕ
  n : ℕ
  rank : ℕ
  horizon : ℕ
  rad : ℝ
  sigMin : ℝ
  delta : ℝ

/-- Hidden singular spectrum, gradient stream, exact polar steps, and schedule-indexed defects. -/
structure PolarInst (p : PolarPub) where
  sig : Fin p.rank → ℝ
  grad : ℕ → Matrix (Fin p.m) (Fin p.n) ℝ
  exact : ℕ → Matrix (Fin p.m) (Fin p.n) ℝ
  err : List (ℝ × ℝ × ℝ) → ℕ → Matrix (Fin p.m) (Fin p.n) ℝ
  gnorm : ℕ → ℝ

/-- Exact `O(log(1/σ_min) + log log(1/δ))` Newton–Schulz odd-cubic query budget for `polarSpec`. -/
def polarBudget (p : PolarPub) : ℕ :=
  1 + Nat.ceil (Real.log (1 / (2 * p.sigMin)) / Real.log (11 / 8)) +
    Nat.ceil (Real.log (max 1 (Real.log (2 / (3 * p.delta)) / Real.log (4 / 3))) / Real.log 2)

/-- Sealed `k`-step Polar Express setup: query `t` evaluates at most `t` odd-polynomial steps. -/
def polarSpec : Setup.{0, 0, 0} where
  Public := PolarPub
  Params := PolarPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := PolarInst
  Query := fun _ ↦ List (ℝ × ℝ × ℝ)
  Reply := fun u ↦ Fin u.horizon → Matrix (Fin u.m) (Fin u.n) ℝ
  Output := fun u ↦ Fin u.horizon → Matrix (Fin u.m) (Fin u.n) ℝ
  valid := fun p ↦ 0 < p.rad ∧ 0 < p.sigMin ∧ p.sigMin ≤ 1 ∧ 0 < p.delta
  admissible := fun p inst o ↦
    (∀ i : Fin p.rank, p.sigMin ≤ inst.sig i ∧ inst.sig i ≤ 1) ∧
    (∀ (sched : List (ℝ × ℝ × ℝ)) (δ : ℝ),
      (∀ i : Fin p.rank, |1 - oddCompose sched (inst.sig i)| ≤ δ) →
      ∀ t : ℕ, MetricPolar.frobInner (inst.grad t) (inst.err sched t) ≤
        δ * p.rad * inst.gnorm t) ∧
    (∀ t s q, o.answer t s q = fun i ↦ inst.exact i.val + inst.err (q.take t) i.val)
  succeeds := fun p inst out ↦
    ∃ sched : List (ℝ × ℝ × ℝ),
      out () = (fun i ↦ inst.exact i.val + inst.err sched i.val) ∧
      (∀ i : Fin p.rank, |1 - oddCompose sched (inst.sig i)| ≤ p.delta) ∧
      (∀ U : Matrix (Fin p.m) (Fin p.n) ℝ,
        ∑ t ∈ Finset.range p.horizon,
          MetricPolar.frobInner (inst.grad t) (inst.exact t + inst.err sched t - U) ≤
        ∑ t ∈ Finset.range p.horizon,
          MetricPolar.frobInner (inst.grad t) (inst.exact t - U) +
          p.delta * p.rad * ∑ t ∈ Finset.range p.horizon, inst.gnorm t)

end

end BauxResearch.Bench.Setups.HyperRate
