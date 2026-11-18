module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import BauxResearch.Bench.Template

/-!
# Sealed Benchmark Setup: Fitting-Free Adaptive Spectral Smoothing (`AdaNs`)

Online nonsmooth discounted-regret setup grounded in Li & Tsuchiya (`arXiv:2608.26288`, Aug 2026,
*Muon with Finite Newton-Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization*),
formalizing the **rank-1 Euclidean vector (`ℝ^d`) hyperbolic-link** adaptive-scale biased-oracle
GBPA online-learning problem (while `var_nonpos` and `penalty_bound` in `Theorems/AdaNs.lean`
provide abstract rank-`r` singular-value lemmas; full `m × n` matrix finite Newton-Schulz and
online-to-nonconvex conversion remain outside this setup):

1. **Fitting-Free EMA Gradient-Norm Scale (`adaScale`):**
   Replaces the pre-run global norm constant `C_s = G_op` (flagged as an open gap in
   `arXiv:2608.26288`, Conclusion) with the causal EMA gradient-norm recursion
   `C_0 = c_0`, `C_{t+1} = β C_t + (1 - β) ‖obs_t‖`, simultaneously guaranteeing `β C_t ≤ C_{t+1}`,
   unit-ball dominance `‖M_t‖ ≤ C_t`, `C_t ≤ max c_0 G`, and non-collapse under sign-alternating
   gradient cancellation.
2. **Inexact / `0-W^T` Biased Gradient Oracle:**
   At each step `s`, the learner commits action `X_s` (`‖X_s‖ ≤ D`) and observes a biased
   subgradient `obs_s = g_s(X_s) + e_s` (`‖e_s‖ ≤ biasTol`), while regret is evaluated on the
   **true** discounted regret `∑_{s<H} β^{H-1-s} ⟨g_s(X_s), X_s - u⟩` over all `‖u‖ ≤ D`.
3. **Cryptographically Sealed Online Causality (`AdaInst.auth`):**
   Each hidden instance carries an unconstrained per-round action authenticator
   `auth : ℕ → ℝ^d → ℝ` echoed only for the single query `q_s` submitted at round `s`, forcing
   every succeeding algorithm to commit `acts s = queryAt o () a s` with zero retroactive peeking
   (certified by `causal_lock` in `Theorems/AdaNs.lean`) without modifying `Template.lean`.
-/

namespace BauxResearch.Bench.AdaNs

@[expose] public section

noncomputable section

open BauxResearch.Bench
open scoped BigOperators

/-- Fitting-free EMA gradient-norm scale: `C_0 = c_0`,
`C_{t+1} = β C_t + (1 - β) gnorms t`. Automatically enforces `β C_t ≤ C_{t+1}`,
momentum dominance `‖M_t‖ ≤ C_t`, uniform cap `C_t ≤ max c_0 G`, and non-collapse under
oscillatory gradient cancellation without pre-run knowledge of `G`. -/
def adaScale (beta c0 : ℝ) (gnorms : ℕ → ℝ) : ℕ → ℝ
  | 0 => c0
  | t + 1 => beta * adaScale beta c0 gnorms t + (1 - beta) * gnorms t

/-- Smooth hyperbolic spectral link `h_a(u) = a u / √(1 + (a u)²)` (`arXiv:2608.26288`,
Appendix B), achieving exact Lipschitz constant `a` and polar gap `1 / a`. -/
def hypLink (a u : ℝ) : ℝ :=
  a * u / Real.sqrt (1 + (a * u) ^ 2)

/-- Exponential moving average (EMA) momentum `M_0 = 0`,
`M_{t+1} = β M_t + (1 - β) obs_t`. -/
def adaMom {d : ℕ} (beta : ℝ) (obs : ℕ → EuclideanSpace ℝ (Fin d)) :
    ℕ → EuclideanSpace ℝ (Fin d)
  | 0 => 0
  | t + 1 => beta • adaMom beta obs t + (1 - beta) • obs t

/-- Discounted linear regret `∑_{s<T} β^{T-1-s} ⟨g_s, X_s - u⟩` against comparator `u`. -/
def adaRegret {d T : ℕ} (beta : ℝ)
    (grad acts : Fin T → EuclideanSpace ℝ (Fin d))
    (u : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∑ s : Fin T, beta ^ (T - 1 - s.val) * inner ℝ (grad s) (acts s - u)

/-- Public problem data observed by the online learner. The nonsmooth gradient map `grad`, the
`0-W^T` bias stream `bias`, and the per-round causality authenticator `auth` are hidden inside
`AdaInst`. -/
structure AdaPub where
  dim : ℕ
  beta : ℝ
  radius : ℝ
  lipH : ℝ
  deltaH : ℝ
  initScale : ℝ
  biasTol : ℝ
  horizon : ℕ

/-- Hidden rank-1 vector nonsmooth gradient adversary `grad`, `0-W^T` bias sequence `bias` bounded
by `p.biasTol`, and unconstrained per-round action authenticator `auth` sealing causal commitment.
No pre-run norm bound `G` on `grad` is exposed in `AdaPub`. -/
structure AdaInst (p : AdaPub) where
  grad : ℕ → EuclideanSpace ℝ (Fin p.dim) → EuclideanSpace ℝ (Fin p.dim)
  bias : ℕ → EuclideanSpace ℝ (Fin p.dim)
  auth : ℕ → EuclideanSpace ℝ (Fin p.dim) → ℝ
  hBias : ∀ t, ‖bias t‖ ≤ p.biasTol

/-- Adaptive discounted-regret certificate combining the fitting-free EMA-scale penalty
`C_{H-1} δ_H`, the time-varying Bregman stability sum, and the inexact-oracle bias term
`2 biasTol`. -/
def adaBound (p : AdaPub) (obs : ℕ → EuclideanSpace ℝ (Fin p.dim)) : ℝ :=
  let mom := adaMom p.beta obs
  let scale := adaScale p.beta p.initScale (fun t ↦ ‖obs t‖)
  (p.radius / (1 - p.beta)) *
    (scale (p.horizon - 1) * p.deltaH +
      (∑ s : Fin p.horizon,
        p.beta ^ (p.horizon - 1 - s.val) *
          (p.lipH / (2 * scale s.val)) * ‖mom (s.val + 1) - mom s.val‖ ^ 2) +
      2 * p.biasTol)

/-- Causal query budget `H`: one authenticated online round `0, …, H - 1` per horizon step. -/
def adaBudget (p : AdaPub) : ℕ :=
  p.horizon

/-- Regret-only zero-query floor: whenever the discounted tail, smoothing gap, and bias ratio
stay strictly below `1`, no zero-query learner can meet `adaBound` even with trivial `auth = 0`. -/
def adaFloor (p : AdaPub) : ℕ :=
  let a := max p.initScale (8 * p.biasTol + 1)
  if p.deltaH + p.beta ^ p.horizon + (p.lipH / 2) * p.beta ^ p.horizon +
      p.beta ^ (p.horizon - 1) * (p.lipH * (1 - p.beta) ^ 2 / (2 * p.initScale)) * a +
      2 * p.biasTol / a < 1
  then 1 else 0

/-- Sealed benchmark setup for fitting-free adaptive hyperbolic-link online learning on `ℝ^d`
under a biased nonsmooth gradient oracle with sealed causal action commitment. -/
def adaSpec : Setup.{0, 0, 0} where
  Public := AdaPub
  Params := AdaPub
  pub := fun p ↦ p
  Seed _ := Unit
  Inst := AdaInst
  Query pub := EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := EuclideanSpace ℝ (Fin pub.dim) × ℝ
  Output pub := (Fin pub.horizon → EuclideanSpace ℝ (Fin pub.dim)) × (Fin pub.horizon → ℝ)
  valid p :=
    0 < p.dim ∧
      0 < p.beta ∧
      p.beta < 1 ∧
      0 < p.radius ∧
      0 < p.lipH ∧
      0 < p.deltaH ∧
      1 ≤ p.lipH * p.deltaH ∧
      0 < p.initScale ∧
      0 ≤ p.biasTol ∧
      0 < p.horizon
  admissible _ inst o :=
    ∀ t s x, o.answer t s x = (inst.grad t x + inst.bias t, inst.auth t x)
  succeeds p inst out :=
    let acts := (out ()).1
    let tags := (out ()).2
    let obs : ℕ → EuclideanSpace ℝ (Fin p.dim) := fun t ↦
      if h : t < p.horizon then inst.grad t (acts ⟨t, h⟩) + inst.bias t else 0
    let gradSeq : Fin p.horizon → EuclideanSpace ℝ (Fin p.dim) := fun s ↦
      inst.grad s.val (acts s)
    (∀ s : Fin p.horizon, tags s = inst.auth s.val (acts s)) ∧
      (∀ s : Fin p.horizon, ‖acts s‖ ≤ p.radius) ∧
      ∀ u : EuclideanSpace ℝ (Fin p.dim), ‖u‖ ≤ p.radius →
        adaRegret p.beta gradSeq acts u ≤ adaBound p obs

end

end

end BauxResearch.Bench.AdaNs
