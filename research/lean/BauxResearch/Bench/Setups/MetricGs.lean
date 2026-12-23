import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sqrt
import BauxResearch.Bench.Template

/-!
# Sealed Benchmark Setup: Metric-Geodesic Tangent Projection (`MetricGS`)

Formalizes the sealed iterative scale-invariant optimization setup grounded in Glentis, Li, & Hong
(`arXiv:2610.37647`, Oct 2026, *MuonGS: Pretraining LLMs with Relaxed Weight-Norm Control*) under
a positive diagonal curvature metric `M = diag(w_0, …, w_{d-1})` (`MetricPolar.lean`, `[PGO26]`):

- On `EuclideanSpace ℝ (Fin d)` equipped with diagonal positive weights `w_i > 0`, the metric inner
  product is `⟨u, v⟩_M = ∑ i, w_i u_i v_i`, squared norm `‖u‖_M² = ⟨u, u⟩_M`, and norm
  `‖u‖_M = √(‖u‖_M²)`.
- **Strict information-flow isolation:** `Public` exposes only the ambient dimension, diagonal
  metric weights, initial iterate and norm `r₀ = ‖W₀‖_M`, step size `η`, squared direction bound
  `p`, and target effective learning-rate accumulation `A`. The adversary's bounded direction map
  `O_t = inst.dir t W_t` (`‖O_t‖_M² ≤ p`) is hidden inside `MgsInst`.
- **Goal:** Produce an oracle-faithful, non-shrinking radial-controlled trajectory
  `W_{t+1} = W_t - η (O_t - γ_t W_t)` achieving accumulated effective learning rate
  `C_T^M = ∑_{t=0}^{T-1} η / ‖W_t‖_M ≥ A`.
-/

namespace BauxResearch.Bench.MetricGs

open BauxResearch.Bench
open scoped BigOperators

noncomputable section

/-- Diagonal metric inner product `⟨u, v⟩_M = ∑ i, w_i u_i v_i` on `ℝ^d`. -/
def mInner {d : ℕ} (w : Fin d → ℝ) (u v : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∑ i : Fin d, w i * u i * v i

/-- Squared diagonal metric norm `‖u‖_M² = ∑ i, w_i u_i²`. -/
def mSq {d : ℕ} (w : Fin d → ℝ) (u : EuclideanSpace ℝ (Fin d)) : ℝ :=
  mInner w u u

/-- Diagonal metric norm `‖u‖_M = √(‖u‖_M²)`. -/
def mNorm {d : ℕ} (w : Fin d → ℝ) (u : EuclideanSpace ℝ (Fin d)) : ℝ :=
  Real.sqrt (mSq w u)

/-- Public problem data observed by the optimizer: dimension, positive diagonal metric weights,
initial point and metric radius `r₀`, step size `η`, direction norm-squared bound `p`, and target
effective learning-rate accumulation `A`. -/
structure MgsPub where
  dim : ℕ
  weights : Fin dim → ℝ
  initPt : EuclideanSpace ℝ (Fin dim)
  initRad : ℝ
  step : ℝ
  dirSq : ℝ
  target : ℝ

/-- Hidden adversarial direction stream bounded in squared metric norm by `p = dirSq`. -/
structure MgsInst (p : MgsPub) where
  dir : ℕ → EuclideanSpace ℝ (Fin p.dim) → EuclideanSpace ℝ (Fin p.dim)
  hBound : ∀ t W, mSq p.weights (dir t W) ≤ p.dirSq

/-- Certified trajectory output recording step count, iterates `W_0, …, W_T`, and observed oracle
directions `O_0, …, O_{T-1}`. -/
structure MgsOut (p : MgsPub) where
  steps : ℕ
  traj : Fin (steps + 1) → EuclideanSpace ℝ (Fin p.dim)
  dirs : Fin steps → EuclideanSpace ℝ (Fin p.dim)

/-- Accumulated effective learning rate `C_T^M = ∑_{t=0}^{T-1} η / ‖W_t‖_M` along a trajectory. -/
def mgsAccum {d : ℕ} (w : Fin d → ℝ) (step : ℝ) {T : ℕ}
    (traj : Fin (T + 1) → EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∑ t : Fin T, step / mNorm w (traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩)

/-- MetricGS step budget `⌈A (A p / 4 + r₀ / η)⌉`, quadratic in target accumulation `A` (versus
exponential `exp(Ω(A))` for vanilla Muon). -/
def mgsBudget (p : MgsPub) : ℕ :=
  Nat.ceil (p.target * (p.target * p.dirSq / 4 + p.initRad / p.step))

/-- Information-theoretic query floor `⌈A r₀ / η⌉` for non-shrinking radial-controlled trajectories
starting at metric radius `r₀`. -/
def mgsFloor (p : MgsPub) : ℕ :=
  Nat.ceil (p.target * p.initRad / p.step)

/-- Sealed benchmark setup for scale-invariant optimization under a positive diagonal curvature
metric with bounded `M`-norm adversarial directions `‖O_t‖_M² ≤ p`. -/
def mgsSpec : Setup.{0, 0, 0} where
  Public := MgsPub
  Params := MgsPub
  pub := fun p ↦ p
  Seed _ := Unit
  Inst := MgsInst
  Query pub := EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := EuclideanSpace ℝ (Fin pub.dim)
  Output pub := MgsOut pub
  valid p :=
    0 < p.dim ∧
      (∀ i, 0 < p.weights i) ∧
      0 < p.initRad ∧
      mNorm p.weights p.initPt = p.initRad ∧
      0 < p.step ∧
      0 < p.dirSq ∧
      0 < p.target
  admissible _ inst o :=
    ∀ t s W, o.answer t s W = inst.dir t W
  succeeds p inst out :=
    let res := out ()
    res.traj ⟨0, Nat.zero_lt_succ _⟩ = p.initPt ∧
      (∀ t : Fin res.steps,
        res.dirs t = inst.dir t.val (res.traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩)) ∧
      (∀ t : Fin res.steps,
        let W := res.traj ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩
        let W' := res.traj ⟨t.val + 1, Nat.succ_lt_succ t.isLt⟩
        (∃ γ : ℝ, W' = W - p.step • (res.dirs t - γ • W)) ∧
          mSq p.weights W ≤ mSq p.weights W') ∧
      p.target ≤ mgsAccum p.weights p.step res.traj

end

end BauxResearch.Bench.MetricGs
