import BauxResearch.Bench.Template
import BauxResearch.Optimization.KernelBandit

/-!
# Sealed Setup for One-Observation Function-Valued Kernel Loss Estimation

Defines the quantifier-isolated benchmark specification for `KernelBandit`
(`Bubeck, Eldan, Lee, arXiv:1607.03084`):

* `banditSpec`: Given only the public finite action space `Ω`, smoothing kernel `K`, and
  maintained law `p`, each round issues `1` scalar value query observing `(X_t, loss(X_t))` at
  `X_t ~ q = K p` (encoded via `Setup.Seed := Arm u`) and outputs a function-valued estimator
  `ℓ̂ : Ω → ℝ` matching `K* loss` pointwise in expectation and satisfying kernel adjoint duality
  against any hidden test law `probe`.
-/

namespace BauxResearch.Bench.KernelZo

noncomputable section

open BauxResearch.Bench BauxResearch.Optimization
open scoped BigOperators

/-- Public finite action space, smoothing kernel `K`, and maintained distribution `p`. -/
structure BanditPub : Type 1 where
  Space : Type 0
  fin : Fintype Space
  kern : Space → Space → ℝ
  law : Space → ℝ

/-- Wrapper type carrying the bundled `Fintype` instance for `banditSpec`. -/
def Arm (u : BanditPub) : Type 0 := u.Space

instance (u : BanditPub) : Fintype (Arm u) := u.fin

/-- Kernel `K` viewed on `Arm u`. -/
def armKern (u : BanditPub) : Arm u → Arm u → ℝ := u.kern

/-- Maintained law `p` viewed on `Arm u`. -/
def armLaw (u : BanditPub) : Arm u → ℝ := u.law

/-- Hidden bandit instance: unknown loss function `loss` and hidden test law `probe`. -/
structure BanditInst (u : BanditPub) where
  loss : Arm u → ℝ
  probe : Arm u → ℝ

/-- Sealed setup for one-observation gradient-free function-valued kernel loss estimation:
the stochastic seed `s : Arm u` draws `X_t ~ q = K p`, the oracle reveals only `(s, loss s)`,
and the estimator must match `K* loss` pointwise and under adjoint duality in expectation. -/
def banditSpec : Setup.{1, 0, 0} where
  Public := BanditPub
  Params := BanditPub
  pub u := u
  Seed u := Arm u
  Inst u := BanditInst u
  Query _ := Unit
  Reply u := Arm u × ℝ
  Output u := Arm u → ℝ
  valid u := ∀ x : Arm u, KernelBandit.samplingLaw (armKern u) (armLaw u) x ≠ 0
  admissible _ inst o := ∀ t s q, o.answer t s q = (s, inst.loss s)
  succeeds u inst out :=
    let q := KernelBandit.samplingLaw (armKern u) (armLaw u)
    (∀ x : Arm u,
      ∑ s : Arm u, q s * out s x = KernelBandit.smoothedLoss (armKern u) inst.loss x) ∧
    (∑ x : Arm u, inst.probe x * (∑ s : Arm u, q s * out s x) =
      ∑ s : Arm u, KernelBandit.samplingLaw (armKern u) inst.probe s * inst.loss s)

/-- Exact query budget for `banditSpec`: 1 scalar value observation per round. -/
def banditBudget (_ : BanditPub) : ℕ := 1

end
end BauxResearch.Bench.KernelZo
