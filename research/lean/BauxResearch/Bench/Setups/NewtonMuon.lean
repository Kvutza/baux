module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import BauxResearch.Bench.Template

/-!
# Sealed Benchmark Setup: Inexact Online Woodbury Newton–Muon under `0-W^T` Bias

Non-tautological general nonlinear spiked-metric optimization setup uniting:

1. **The Newton–Muon Optimizer (`[DS26]`, `arXiv:2604.01472`, §2–§3):** right-preconditioning by
   the forward activation covariance inverse `S⁻¹ = (Z Zᵀ)⁻¹` removes the activation spike
   condition number `κ ≥ 1`, and for arbitrary `m × n` matrices `G` and SPD `P = Ŝ⁻¹`,
   `msgn(G P)` satisfies quantitative guaranteed descent `tr(Gᵀ msgn(G P)) ≥ λ_min(P⁻¹) ‖G P‖_*`.
2. **Inexact, drifting online Woodbury whitener (`LogCov.wood_orth`, `VISION.md` `VQ-06`):**
   the true activation covariance `S` (its bulk `τ`, spike `κ`, and unit spike direction `u`) is
   **HIDDEN** inside `NmParams` / `NmInst` and never exposed in `NmPub`. At each step `t`, the
   oracle returns a biased `0-W^T` gradient `g_t` paired with a step-varying inexact preconditioned
   direction `p_t = P_t g_t` with relative `S`-metric error `δ` (breaking any static
   change-of-variables reduction to Euclidean GD).
3. **Biased `0-W^T` Kaczmarz relative pullback error (`[TPKO26]`, `VISION.md` `VQ-01`):** at each
   step `t`, `g_t` obeys `⟨g_t - ∇f(x), S⁻¹ (g_t - ∇f(x))⟩ ≤ α² ⟨∇f(x), S⁻¹ ∇f(x)⟩`.

**Strict information-flow isolation:** `Public` exposes ONLY `(dim, smooth, initPt)`. The hidden
metric `S` (`bulk, spike, spikeDir`), online whitener error `δ`, `0-W^T` pullback bias `α`,
nonlinear objective `f`, optimal value `f⋆`, PL constant `μ`, initial gap `Δ₀`, and tolerance `ε`
are all hidden inside `NmParams` / `NmInst`.
-/

namespace BauxResearch.Bench.NewtonMuon

@[expose] public section

noncomputable section

open BauxResearch.Bench
open scoped BigOperators

/-- Rank-1 spiked forward activation covariance operator `S v = τ (v + (κ - 1) ⟨u, v⟩ u)` on `ℝ^d`
with bulk scale `τ > 0`, spike ratio `κ ≥ 1`, and unit spike direction `u`. -/
def spikeOp {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  bulk • (v + (spike - 1) • (inner ℝ u v • u))

/-- Exact `O(d)` rank-1 Woodbury inverse operator
`S⁻¹ v = (1 / τ) (v - ((κ - 1) / κ) ⟨u, v⟩ u)` (zero `O(d³)` dense inversion). -/
def woodInv {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  (1 / bulk) • (v - ((spike - 1) / spike) • (inner ℝ u v • u))

/-- Spiked primal quadratic form `⟨v, S v⟩`. -/
def spikeQuad {d : ℕ} (bulk spike : ℝ) (u v : EuclideanSpace ℝ (Fin d)) : ℝ :=
  inner ℝ v (spikeOp bulk spike u v)

/-- Spiked dual quadratic form `⟨g, S⁻¹ g⟩` via the `O(d)` Woodbury inverse. -/
def woodQuad {d : ℕ} (bulk spike : ℝ) (u g : EuclideanSpace ℝ (Fin d)) : ℝ :=
  inner ℝ g (woodInv bulk spike u g)

/-- Step-varying oracle reply: biased `0-W^T` gradient `gradEst` paired with step-varying inexact
preconditioned direction `precGrad = P_t g_t` (never revealing the hidden metric `S` or `κ`). -/
structure NmReply (d : ℕ) where
  gradEst : EuclideanSpace ℝ (Fin d)
  precGrad : EuclideanSpace ℝ (Fin d)

/-- Public problem data observed by the optimizer: ONLY ambient dimension, `S`-smoothness `L`,
and initial iterate `x₀`. The hidden metric `S`, `δ`, `α`, `μ`, `Δ₀`, and `ε` are all hidden. -/
structure NmPub where
  dim : ℕ
  smooth : ℝ
  initPt : EuclideanSpace ℝ (Fin dim)

/-- Full parameter tuple adding hidden spike metric parameters `(bulk, spike)`, online whitener
relative error `δ`, `0-W^T` pullback bias `α`, PL constant `μ`, initial gap `Δ₀`, and `ε`. -/
structure NmParams where
  pub : NmPub
  bulk : ℝ
  spike : ℝ
  whitErr : ℝ
  bias : ℝ
  plConst : ℝ
  initGap : ℝ
  tol : ℝ

/-- General nonlinear `L`-smooth, `μ`-PL objective in a **hidden** spiked metric `S` whose
unit spike direction `spikeDir` is unknown to the algorithm. -/
structure NmInst (p : NmParams) where
  spikeDir : EuclideanSpace ℝ (Fin p.pub.dim)
  hUnit : ‖spikeDir‖ = 1
  obj : EuclideanSpace ℝ (Fin p.pub.dim) → ℝ
  grad : EuclideanSpace ℝ (Fin p.pub.dim) → EuclideanSpace ℝ (Fin p.pub.dim)
  optVal : ℝ
  hLower : ∀ x, optVal ≤ obj x
  hInit : obj p.pub.initPt - optVal ≤ p.initGap
  hSmooth :
    ∀ x y,
      obj y ≤
        obj x + inner ℝ (grad x) (y - x) +
          (p.pub.smooth / 2) * spikeQuad p.bulk p.spike spikeDir (y - x)
  hPl :
    ∀ x,
      2 * p.plConst * (obj x - optVal) ≤
        woodQuad p.bulk p.spike spikeDir (grad x)

/-- Combined relative preconditioned-direction error `ρ = α + δ + α δ` under online whitener
relative error `δ` and `0-W^T` pullback bias `α`. -/
def combErr (whitErr bias : ℝ) : ℝ :=
  bias + whitErr + bias * whitErr

/-- Certified `κ`-free query budget under inexact drifting online whitener error `δ` and biased
`0-W^T` pullback error `α`: `⌈(L / ((1 - ρ²) μ)) log(Δ₀ / ε)⌉` where `ρ = α + δ + α δ < 1`. -/
def nmBudget (p : NmParams) : ℕ :=
  let ρ := combErr p.whitErr p.bias
  Nat.ceil (Real.log (p.initGap / p.tol) / ((1 - ρ ^ 2) * p.plConst / p.pub.smooth))

/-- Information-theoretic query floor: any nontrivial target `ε < Δ₀` requires at least one
oracle query. -/
def nmFloor (p : NmParams) : ℕ :=
  if p.tol < p.initGap then 1 else 0

/-- Sealed benchmark setup for general nonlinear optimization in a **hidden** spiked metric `S`
using step-varying inexact online Woodbury preconditioning (`rel_err ≤ δ`) and biased `0-W^T`
pullback (`bias ≤ α`). -/
def nmSpec : Setup.{0, 0, 0} where
  Public := NmPub
  Params := NmParams
  pub := NmParams.pub
  Seed _ := Unit
  Inst := NmInst
  Query pub := EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := NmReply pub.dim
  Output pub := EuclideanSpace ℝ (Fin pub.dim)
  valid p :=
    0 < p.pub.dim ∧
      0 < p.pub.smooth ∧
      0 < p.bulk ∧
      1 ≤ p.spike ∧
      0 ≤ p.whitErr ∧
      0 ≤ p.bias ∧
      combErr p.whitErr p.bias < 1 ∧
      0 < p.plConst ∧ p.plConst ≤ p.pub.smooth ∧
      0 < p.initGap ∧
      0 < p.tol
  admissible p inst o :=
    ∀ t s x,
      let r := o.answer t s x
      let g := inst.grad x
      woodQuad p.bulk p.spike inst.spikeDir (r.gradEst - g) ≤
        p.bias ^ 2 * woodQuad p.bulk p.spike inst.spikeDir g ∧
      spikeQuad p.bulk p.spike inst.spikeDir
          (r.precGrad - woodInv p.bulk p.spike inst.spikeDir r.gradEst) ≤
        p.whitErr ^ 2 * woodQuad p.bulk p.spike inst.spikeDir r.gradEst
  succeeds p inst out :=
    inst.obj (out ()) - inst.optVal ≤ p.tol

end

end

end BauxResearch.Bench.NewtonMuon
