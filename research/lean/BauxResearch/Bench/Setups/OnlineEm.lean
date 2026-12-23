import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import BauxResearch.Bench.Template
import BauxResearch.Optimization.TensorEm

/-!
# Sealed Benchmark Setup: Online Nonnegative Tensor-Chain EM

Quantifier-isolated `Setup` for gradient-free online sufficient-statistic EM updates coupled with
left-to-right nonnegative tensor-chain contraction (`TensorEm`).

- `Public` exposes the state rank `r`, horizon `T`, step size `γ`, initial strictly positive
  simplex statistic `S₀`, and row-stochastic transition cores.
- Hidden `Inst` carries the stream of simplex sufficient-statistic observations `s_t`.
- `succeeds` certifies exact `T`-step trajectory tracking, strict positivity, unit simplex mass,
  and nonnegativity + unit mass after tensor-chain forward push.
-/

namespace BauxResearch.Bench.OnlineEm

open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization.TensorEm

noncomputable section

/-- Public configuration of an online nonnegative tensor-chain EM problem. -/
structure EmPub where
  rank : ℕ
  steps : ℕ
  gamma : ℝ
  initStat : Fin rank → ℝ
  cores : List (Fin rank → Fin rank → ℝ)

/-- Output produced after `T` online EM steps: updated statistic and chain-pushed law. -/
structure EmOut (pub : EmPub) where
  stat : Fin pub.rank → ℝ
  pushed : Fin pub.rank → ℝ

/-- Hidden stream of simplex sufficient-statistic observations. -/
structure EmInst (p : EmPub) where
  obs : ℕ → Fin p.rank → ℝ
  hNonneg : ∀ t i, 0 ≤ obs t i
  hSum : ∀ t, ∑ i : Fin p.rank, obs t i = 1

/-- Exact `t`-step Online EM sufficient-statistic recursion `S_{t+1} = (1 - γ) S_t + γ s_t`. -/
def emIter {r : ℕ} (gamma : ℝ) (init : Fin r → ℝ) (obs : ℕ → Fin r → ℝ) :
    ℕ → Fin r → ℝ
  | 0 => init
  | t + 1 => onlineStep gamma (emIter gamma init obs t) (obs t)

/-- Exact query budget for `T`-step online tensor-chain EM. -/
def emBudget (p : EmPub) : ℕ := p.steps

/-- Sealed benchmark setup for `T`-step online nonnegative tensor-chain EM preservation. -/
def emSpec : Setup.{0, 0, 0} where
  Public := EmPub
  Params := EmPub
  pub := id
  Seed _ := Unit
  Inst := EmInst
  Query _ := Unit
  Reply pub := Fin pub.rank → ℝ
  Output := EmOut
  valid p :=
    2 ≤ p.rank ∧
      0 < p.gamma ∧ p.gamma < 1 ∧
      (∀ i : Fin p.rank, 0 < p.initStat i) ∧
      (∑ i : Fin p.rank, p.initStat i = 1) ∧
      (∀ M ∈ p.cores, (∀ i j, 0 ≤ M i j) ∧ (∀ i, ∑ j, M i j = 1))
  admissible _ inst o := ∀ t s q, o.answer t s q = inst.obs t
  succeeds p inst out :=
    let res := out ()
    res.stat = emIter p.gamma p.initStat inst.obs p.steps ∧
      (∀ i : Fin p.rank, 0 < res.stat i) ∧
      (∑ i : Fin p.rank, res.stat i = 1) ∧
      res.pushed = chainForward res.stat p.cores ∧
      (∀ j : Fin p.rank, 0 ≤ res.pushed j) ∧
      (∑ j : Fin p.rank, res.pushed j = 1)

end

end BauxResearch.Bench.OnlineEm
