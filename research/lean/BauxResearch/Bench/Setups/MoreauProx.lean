import Mathlib.Analysis.InnerProductSpace.PiL2
import BauxResearch.Bench.Template

/-!
# Sealed Benchmark Setup: `0-STE` Moreau Proximal Nonsmooth Training (`prox_step`)

Open-frontier `Setup` formalizing BAUX's derivative-free `0-STE` Moreau proximal training loop
(`prox_step` in `lower_ir.rs` & `lower_mhc.rs`):

- A nonsmooth / weakly convex objective `f : E → ℝ` on the real Hilbert space
  `EuclideanSpace ℝ (Fin d)` is accessed strictly through its Moreau proximal operator
  `prox_{γ f}(x) ∈ argmin_z { f(z) + (1 / (2 γ)) ‖z - x‖² }` — ZERO subgradients and ZERO
  straight-through estimators (`0-STE`).
- **Strict information-flow isolation:** `Public` exposes ONLY `(dim, gamma, initPt)`. The
  algorithm does NOT observe `f`, its optimal value `f⋆`, the initial suboptimality bound `Δ₀`,
  or the target stationarity tolerance `ε`.
- **Goal:** Output `x_out` satisfying Moreau-envelope squared stationarity
  `‖(x_out - prox_{γ f}(x_out)) / γ‖² ≤ ε²` (equivalently `‖∇ M_γ(x_out)‖² ≤ ε²`).
-/

namespace BauxResearch.Bench.MoreauProx

open BauxResearch.Bench

noncomputable section

/-- Public problem data observed by the proximal algorithm: ambient Hilbert dimension `d`,
proximal step scale `γ > 0`, and initial iterate `x₀`. -/
structure ProxPub where
  dim : ℕ
  gamma : ℝ
  initPt : EuclideanSpace ℝ (Fin dim)

/-- Full parameter tuple adding hidden initial suboptimality bound `Δ₀` and Moreau-envelope
stationarity tolerance `ε`. -/
structure ProxParams where
  pub : ProxPub
  initGap : ℝ
  tol : ℝ

/-- Admissible nonsmooth objective paired with an exact Moreau proximal operator `prox_{γ f}`
on the real Hilbert space `ℝ^d` (requiring no differentiability or convexity of `f`). -/
structure ProxInst (p : ProxParams) where
  obj : EuclideanSpace ℝ (Fin p.pub.dim) → ℝ
  prox : EuclideanSpace ℝ (Fin p.pub.dim) → EuclideanSpace ℝ (Fin p.pub.dim)
  optVal : ℝ
  hLower : ∀ x, optVal ≤ obj x
  hInit : obj p.pub.initPt - optVal ≤ p.initGap
  hProx :
    ∀ x z,
      obj (prox x) + (1 / (2 * p.pub.gamma)) * ‖prox x - x‖ ^ 2 ≤
        obj z + (1 / (2 * p.pub.gamma)) * ‖z - x‖ ^ 2

/-- Moreau-envelope proximal-gradient mapping `G_γ(x) = (x - prox_{γ f}(x)) / γ`. -/
def proxGrad {d : ℕ} (gamma : ℝ)
    (prox : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (1 / gamma) • (x - prox x)

/-- Baseline proximal-point oracle budget achieving `‖∇ M_γ(x)‖² ≤ ε²`:
`⌈2 Δ₀ / (γ ε²)⌉`. -/
def proxBudget (p : ProxParams) : ℕ :=
  Nat.ceil (2 * p.initGap / (p.pub.gamma * p.tol ^ 2))

/-- Sharp zero-query floor: whenever `γ ε² < 2 Δ₀`, any algorithm must issue at least one
proximal oracle query. -/
def proxFloor (p : ProxParams) : ℕ :=
  if p.pub.gamma * p.tol ^ 2 < 2 * p.initGap then 1 else 0

/-- Sealed benchmark setup for `0-STE` Moreau proximal nonsmooth optimization on `ℝ^d`. -/
def proxSpec : Setup.{0, 0, 0} where
  Public := ProxPub
  Params := ProxParams
  pub := ProxParams.pub
  Seed _ := Unit
  Inst := ProxInst
  Query pub := EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := EuclideanSpace ℝ (Fin pub.dim)
  Output pub := EuclideanSpace ℝ (Fin pub.dim)
  valid p :=
    0 < p.pub.dim ∧
      0 < p.pub.gamma ∧
      0 < p.initGap ∧
      0 < p.tol
  admissible _ inst o :=
    ∀ t s x, o.answer t s x = inst.prox x
  succeeds p inst out :=
    ‖proxGrad p.pub.gamma inst.prox (out ())‖ ^ 2 ≤ p.tol ^ 2

end

end BauxResearch.Bench.MoreauProx
