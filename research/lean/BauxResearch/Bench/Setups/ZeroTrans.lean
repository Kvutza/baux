import BauxResearch.Bench.Template
import BauxResearch.Optimization.BayesOp
import BauxResearch.Optimization.ForwardCredit
import BauxResearch.Optimization.ForwardLimits
import BauxResearch.Optimization.Residual

/-!
# Sealed Setups for Zero-Transpose Credit, Rademacher Probes, and Residual Coordinates

Defines four quantifier-isolated `Setup` specifications covering `BayesOp`, `ForwardCredit`,
`ForwardLimits`, and `Residual`:

1. `coupleSpec`: `O(E)`-invariant vector black-box coupling setup in a finite-dimensional real
   inner-product space `E` (`BayesOp.couple_wall`, `BayesOp.couple_gap`).
2. `dualSpec`: `0-W^T` dual operator-identification setup where the oracle reveals `(X, W X)` pairs
   without transpose access (`BayesOp.op_exact`, `BayesOp.op_align`, `ForwardCredit.dtp_align`).
3. `probeSpec`: `L`-layer Rademacher activation-probe setup gated by chained relative variance
   (`ForwardLimits.depth_var`, `ForwardLimits.depth_lower`).
4. `coordSpec`: Two-point residual coordinate-probe setup on translated unit quadratics
   (`Residual.correct_loss`, `Residual.slope_exact`).
-/

namespace BauxResearch.Bench.Setups.ZeroTrans

noncomputable section

open Matrix
open scoped BigOperators RealInnerProductSpace Classical
open BauxResearch.Bench
open BauxResearch.Optimization

/-! ### 1. Black-Box Coupling Setup (`BayesOp`) -/

/-- Public ambient inner-product space and output space for black-box coupling. -/
structure CouplePub where
  E : Type
  Y : Type
  [norm : NormedAddCommGroup E]
  [inner : InnerProductSpace ℝ E]
  [finDim : FiniteDimensional ℝ E]

/-- Hidden observation map and target radius paired with public space metadata. -/
structure CoupleParam where
  pub : CouplePub
  obs : pub.E → pub.Y
  rad : ℝ

/-- Hidden minimizer and orthogonal symmetry of an `O(E)`-invariant black-box instance. -/
structure CoupleInst (p : CoupleParam) where
  center : p.pub.E
  iso : p.pub.E → p.pub.E

/-- Dimension query floor `finrank ℝ E` for `coupleSpec`. -/
def coupleFloor (p : CoupleParam) : ℕ :=
  letI := p.pub.norm
  letI := p.pub.inner
  Module.finrank ℝ p.pub.E

/-- Sealed black-box coupling setup against `O(E)`-invariant vector oracles `r : E → Y`. -/
def coupleSpec : Setup.{1, 0, 0} where
  Public := CouplePub
  Params := CoupleParam
  pub := CoupleParam.pub
  Seed := fun _ ↦ Unit
  Inst := CoupleInst
  Query := fun u ↦ u.E
  Reply := fun u ↦ u.Y
  Output := fun u ↦ u.E
  valid := fun p ↦ 0 < p.rad
  admissible := fun p inst o ↦
    letI := p.pub.norm
    letI := p.pub.inner
    ‖inst.center‖ = p.rad ∧
    (∀ x y : p.pub.E, ⟪inst.iso x, inst.iso y⟫ = ⟪x, y⟫) ∧
    (∀ t s θ, o.answer t s θ = p.obs (inst.iso θ))
  succeeds := fun p inst out ↦
    letI := p.pub.norm
    ‖out () - inst.center‖ ^ 2 < p.rad ^ 2

/-! ### 2. `0-W^T` Dual Operator-Identification Setup (`BayesOp`, `ForwardCredit`) -/

/-- Public matrix dimensions `(m, n, s)` for transpose-free dual operator identification. -/
structure DualPub where
  m : ℕ
  n : ℕ
  s : ℕ

/-- Hidden forward linear operator `W` and full-row-rank activation batch `X`. -/
structure DualInst (p : DualPub) where
  weight : Matrix (Fin p.m) (Fin p.n) ℝ
  batch : Matrix (Fin p.n) (Fin p.s) ℝ

/-- Single forward-pair batch query budget for `dualSpec`. -/
def dualBudget (_ : DualPub) : ℕ := 1

/-- Sealed `0-W^T` dual identification setup: oracle returns `(X, W X)` and never `Wᵀ`. -/
def dualSpec : Setup.{0, 0, 0} where
  Public := DualPub
  Params := DualPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := DualInst
  Query := fun _ ↦ Unit
  Reply := fun u ↦ Matrix (Fin u.n) (Fin u.s) ℝ × Matrix (Fin u.m) (Fin u.s) ℝ
  Output := fun u ↦ Matrix (Fin u.n) (Fin u.m) ℝ
  valid := fun _ ↦ True
  admissible := fun _ inst o ↦
    IsUnit (inst.batch * inst.batchᵀ).det ∧
    ∀ t s q, o.answer t s q = (inst.batch, inst.weight * inst.batch)
  succeeds := fun p inst out ↦
    let what := out ()
    what = inst.weightᵀ ∧
    ∀ r : Fin p.m → ℝ,
      0 ≤ (inst.weightᵀ *ᵥ r) ⬝ᵥ (what *ᵥ r) ∧
      (inst.weightᵀ *ᵥ r) ⬝ᵥ (what *ᵥ r) = (inst.weight *ᵥ (what *ᵥ r)) ⬝ᵥ r

/-! ### 3. `L`-Layer Rademacher Activation-Probe Setup (`ForwardLimits`) -/

/-- Public width `d` and depth `L` for chained Rademacher activation probing. -/
structure ProbePub where
  d : ℕ
  L : ℕ

/-- Width, depth, and target relative-variance ceiling `bound = C`. -/
structure ProbeParam where
  d : ℕ
  L : ℕ
  bound : ℝ

/-- Hidden `L`-layer orthogonal Jacobian sequence and unit output residual. -/
structure ProbeInst (p : ProbeParam) where
  jac : Fin p.L → Matrix (Fin p.d) (Fin p.d) ℝ
  res : Fin p.d → ℝ

/-- Exact chained `k`-sample Rademacher MSE `𝔼[‖chainEst - exactPull‖²]`. -/
def probeVar (L k d : ℕ) (J : Fin L → Matrix (Fin d) (Fin d) ℝ) (r : Fin d → ℝ) : ℝ :=
  ForwardLimits.lExp L k d fun ΞL ↦
    (ForwardLimits.chainEst J ΞL r - ForwardLimits.exactPull J r) ⬝ᵥ
      (ForwardLimits.chainEst J ΞL r - ForwardLimits.exactPull J r)

/-- Probe-count floor `⌈(d - 1) L / C⌉` for `probeSpec`. -/
def probeFloor (p : ProbeParam) : ℕ :=
  Nat.ceil ((((p.d : ℝ) - 1) * (p.L : ℝ)) / p.bound)

/-- Sealed `L`-layer Rademacher activation-probe setup gated by relative variance `≤ C`. -/
def probeSpec : Setup.{0, 0, 0} where
  Public := ProbePub
  Params := ProbeParam
  pub := fun p ↦ ⟨p.d, p.L⟩
  Seed := fun _ ↦ Unit
  Inst := ProbeInst
  Query := fun _ ↦ Unit
  Reply := fun u ↦ Option (Fin u.d → ℝ)
  Output := fun u ↦ Fin u.d → ℝ
  valid := fun p ↦ 1 ≤ p.d ∧ 0 < p.L ∧ 0 < p.bound
  admissible := fun p inst o ↦
    (∀ (ℓ : Fin p.L) (u : Fin p.d → ℝ),
      ((inst.jac ℓ)ᵀ *ᵥ u) ⬝ᵥ ((inst.jac ℓ)ᵀ *ᵥ u) = u ⬝ᵥ u) ∧
    inst.res ⬝ᵥ inst.res = 1 ∧
    ∀ t s q,
      o.answer t s q =
        if probeVar p.L (t + 1) p.d inst.jac inst.res ≤ p.bound then
          some (ForwardLimits.exactPull inst.jac inst.res)
        else
          none
  succeeds := fun _ inst out ↦
    let err := out () - ForwardLimits.exactPull inst.jac inst.res
    err ⬝ᵥ err < 1

/-! ### 4. Residual Coordinate-Probe Setup (`Residual`) -/

/-- Public dimension, starting point, coordinate index, and nonzero step size. -/
structure CoordPub where
  d : ℕ
  x0 : Fin d → ℝ
  coord : Fin d
  step : ℝ

/-- Hidden translated quadratic minimizer `center`. -/
structure CoordInst (p : CoordPub) where
  center : Fin p.d → ℝ

/-- Single two-point residual query budget for `coordSpec`. -/
def coordBudget (_ : CoordPub) : ℕ := 1

/-- Sealed residual coordinate-probe setup evaluating `(f(x₁), f(x₂))` pairs. -/
def coordSpec : Setup.{0, 0, 0} where
  Public := CoordPub
  Params := CoordPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := CoordInst
  Query := fun u ↦ (Fin u.d → ℝ) × (Fin u.d → ℝ)
  Reply := fun _ ↦ ℝ × ℝ
  Output := fun u ↦ Fin u.d → ℝ
  valid := fun p ↦ p.step ≠ 0
  admissible := fun _ inst o ↦
    ∀ t s q, o.answer t s q = (Residual.loss inst.center q.1, Residual.loss inst.center q.2)
  succeeds := fun p inst out ↦
    (out () p.coord - inst.center p.coord) ^ 2 = 0 ∧
    Residual.loss inst.center (out ()) =
      Residual.loss inst.center p.x0 - (p.x0 p.coord - inst.center p.coord) ^ 2

end

end BauxResearch.Bench.Setups.ZeroTrans
