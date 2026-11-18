import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import BauxResearch.Bench.Template

/-!
# Sealed Benchmark Setup: Biased Relative-Error `0-W^T` Pullback & Bi-Diagonal Gap

Open-frontier `Setup` formalizing the H100 `slowrun_gpt2_100m` optimization bottleneck comparing
fast diagonal preconditioning (`mnd-diag`, `87,920 tok/s`, `ctx_gain=+0.0160`) against spectral
polar preconditioning (`mnd-polar`, `73,619 tok/s`, `ctx_gain=+0.3481`):

- An `L`-smooth, `μ`-Polyak–Łojasiewicz (PL) objective `f` on the real Hilbert space
  `EuclideanSpace ℝ (Fin d)` is accessed strictly through a biased relative-error `0-W^T` oracle
  satisfying `‖g - ∇f(x)‖ ≤ α ‖∇f(x)‖` (`0 ≤ α < 1`).
- **Strict information-flow isolation:** `Public` exposes ONLY `(dim, smooth, initPt)`. The
  algorithm does NOT observe the pullback relative-error level `α`, the PL constant `μ`, the
  optimal value `f⋆`, the initial suboptimality bound `Δ₀`, or the target accuracy `ε`.
- **Goal:** Drive suboptimality `f(x_T) - f⋆ ≤ ε` using strictly causal oracle queries.
-/

namespace BauxResearch.Bench.BidiagGap

open BauxResearch.Bench

noncomputable section

/-- Public problem data observed by the algorithm: ambient Hilbert dimension, smoothness `L`,
and initial iterate `x₀`. -/
structure BidiagPub where
  dim : ℕ
  smooth : ℝ
  initPt : EuclideanSpace ℝ (Fin dim)

/-- Full parameter tuple adding hidden PL constant `μ`, pullback relative-error bound `α`,
initial suboptimality bound `Δ₀`, and target accuracy `ε`. -/
structure BidiagParams where
  pub : BidiagPub
  plConst : ℝ
  bias : ℝ
  initGap : ℝ
  tol : ℝ

/-- Admissible `L`-smooth `μ`-PL objective instance on the real Hilbert space `ℝ^d`. -/
structure BidiagInst (p : BidiagParams) where
  obj : EuclideanSpace ℝ (Fin p.pub.dim) → ℝ
  grad : EuclideanSpace ℝ (Fin p.pub.dim) → EuclideanSpace ℝ (Fin p.pub.dim)
  optVal : ℝ
  hLower : ∀ x, optVal ≤ obj x
  hInit : obj p.pub.initPt - optVal ≤ p.initGap
  hSmooth :
    ∀ x y,
      obj y ≤ obj x + inner ℝ (grad x) (y - x) + (p.pub.smooth / 2) * ‖y - x‖ ^ 2
  hPl : ∀ x, 2 * p.plConst * (obj x - optVal) ≤ ‖grad x‖ ^ 2

/-- Baseline linear-convergence oracle budget under relative-error pullback distortion `α < 1`:
`⌈(L / ((1 - α²) μ)) * log(Δ₀ / ε)⌉`. -/
def bidiagBudget (p : BidiagParams) : ℕ :=
  Nat.ceil (Real.log (p.initGap / p.tol) / ((1 - p.bias ^ 2) * p.plConst / p.pub.smooth))

/-- Baseline information-theoretic query floor: any nontrivial target `ε < Δ₀` requires at least
one oracle query. -/
def bidiagFloor (p : BidiagParams) : ℕ :=
  if p.tol < p.initGap then 1 else 0

/-- Sealed benchmark setup for `L`-smooth `μ`-PL Hilbert-space optimization under a biased
relative-error `0-W^T` pullback oracle `‖g - ∇f(x)‖ ≤ α ‖∇f(x)‖`. -/
def bidiagSpec : Setup.{0, 0, 0} where
  Public := BidiagPub
  Params := BidiagParams
  pub := BidiagParams.pub
  Seed _ := Unit
  Inst := BidiagInst
  Query pub := EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := EuclideanSpace ℝ (Fin pub.dim)
  Output pub := EuclideanSpace ℝ (Fin pub.dim)
  valid p :=
    0 < p.pub.dim ∧
      0 < p.pub.smooth ∧
      0 < p.plConst ∧ p.plConst ≤ p.pub.smooth ∧
      0 ≤ p.bias ∧ p.bias < 1 ∧
      0 < p.initGap ∧
      0 < p.tol
  admissible p inst o :=
    ∀ t s x, ‖o.answer t s x - inst.grad x‖ ≤ p.bias * ‖inst.grad x‖
  succeeds p inst out :=
    inst.obj (out ()) - inst.optVal ≤ p.tol

end

end BauxResearch.Bench.BidiagGap
