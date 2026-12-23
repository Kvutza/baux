import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import BauxResearch.Bench.Template

/-!
# Sealed Setup for 2nd-Order Velocity-Extrapolated `0-W^T` Kaczmarz (`velSpec`)

Quantifier-isolated `Setup` for tracking a smoothly moving dual operator trajectory
`W_t : ℕ → EuclideanSpace ℝ (Fin d)` strictly from projected forward-pair innovations
`Δ_t = γ (W_t - B_t^pred)` with ZERO access to `W_t` or its drift `W_{t+1} - W_t`:

- **Strict information-flow isolation:** `Public` exposes only `(dim, gamma, driftCap, accelCap,
  initErr, tol)` with `0 < gamma < 1`, `0 ≤ accelCap`, and `64 * accelCap / gamma ^ 2 < tol`.
  The hidden trajectory `W_t` and velocity are never exposed.
- **Strictly `0-W^T` oracle:** At step `t` and query `q`, the oracle returns only the projected
  innovation `γ • (W_t - q)`.
- **Horizon budget (`velBudget`):** `1 + ⌈(16 / γ) log (4 (E₀ + D₀ / γ) / (ε - 64 A / γ²))⌉`,
  achieving steady-state tracking accuracy `O(H η² / γ²)` and strictly beating 1st-order Kaczmarz's
  irreducible `Ω(G η / γ)` ramp lag whenever `64 H η² / γ² < tol < G η / (2 γ)`.
- **Information-theoretic floor (`velFloor`):** Any causal algorithm making fewer than 2 queries
  fails whenever `tol < driftCap`, and any 0-query algorithm fails whenever `tol < initErr`.
-/

namespace BauxResearch.Bench.Setups.KaczVel

open BauxResearch.Bench

noncomputable section

/-- Public parameters observed by a `0-W^T` trajectory tracker (never exposes `W_t`). -/
structure VelPub where
  dim : ℕ
  gamma : ℝ
  driftCap : ℝ
  accelCap : ℝ
  initErr : ℝ
  tol : ℝ

/-- Hidden smooth operator trajectory `W_t` with bounded initial norm, 1st-order drift `G η`, and
2nd-order acceleration `H η²`. -/
structure VelInst (p : VelPub) where
  traj : ℕ → EuclideanSpace ℝ (Fin p.dim)
  hInit : ‖traj 0‖ ≤ p.initErr
  hDrift : ∀ t, ‖traj (t + 1) - traj t‖ ≤ p.driftCap
  hAccel : ∀ t, ‖(traj (t + 2) - traj (t + 1)) - (traj (t + 1) - traj t)‖ ≤ p.accelCap

/-- Explicit minimizable horizon budget `1 + ⌈(16 / γ) log(4 (E₀ + D₀ / γ) / (ε - 64 A / γ²))⌉`
achieving `‖B_T^pred - W_T‖ ≤ tol` for 2nd-order velocity-extrapolated `0-W^T` Kaczmarz. -/
def velBudget (p : VelPub) : ℕ :=
  1 + Nat.ceil ((16 / p.gamma) *
    Real.log (4 * (p.initErr + p.driftCap / p.gamma) /
      (p.tol - 64 * p.accelCap / p.gamma ^ 2)))

/-- Information-theoretic query floor: tracking below `driftCap` requires at least 2 observations
(initial position and velocity), and tracking below `initErr` requires at least 1 observation. -/
def velFloor (p : VelPub) : ℕ :=
  if p.tol < p.driftCap then 2
  else if p.tol < p.initErr then 1
  else 0

/-- Sealed benchmark setup for 2nd-order velocity-extrapolated `0-W^T` Kaczmarz tracking. -/
def velSpec : Setup.{0, 0, 0} where
  Public := VelPub
  Params := VelPub
  pub := fun p ↦ p
  Seed _ := Unit
  Inst := VelInst
  Query pub := EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := EuclideanSpace ℝ (Fin pub.dim)
  Output pub := EuclideanSpace ℝ (Fin pub.dim)
  valid p :=
    0 < p.dim ∧
      0 < p.gamma ∧ p.gamma < 1 ∧
      0 ≤ p.driftCap ∧
      0 ≤ p.accelCap ∧
      0 ≤ p.initErr ∧
      0 < p.tol ∧
      64 * p.accelCap / p.gamma ^ 2 < p.tol
  admissible p inst o :=
    ∀ t s q, o.answer t s q = p.gamma • (inst.traj t - q)
  succeeds p inst out :=
    ‖out () - inst.traj (velBudget p)‖ ≤ p.tol

end

end BauxResearch.Bench.Setups.KaczVel
