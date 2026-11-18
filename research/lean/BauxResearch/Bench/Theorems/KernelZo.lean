import BauxResearch.Bench.Setups.KernelZo

/-!
# One-Query Upper Bound for Function-Valued Kernel Loss Estimation

Proves the sealed benchmark upper bound for `banditSpec`:

* `banditUpper : UpperBound banditSpec banditBudget`: A single 1-query causal algorithm
  observing only `(X_t, loss(X_t))` builds the importance-weighted function-valued estimator
  `x ↦ (loss(X_t) * K(x, X_t)) / (K p)(X_t)`, achieving exact pointwise unbiasedness
  (`KernelBandit.estimator_unbiased`) and exact kernel adjoint duality
  (`KernelBandit.smoothed_duality`) with zero gradient queries.
-/

namespace BauxResearch.Bench.KernelZo

noncomputable section

open BauxResearch.Bench BauxResearch.Optimization
open scoped BigOperators

/-- One-query causal importance-weighted kernel loss estimator using only `(K, p)`. -/
def banditAlg (u : BanditPub) : Algorithm Unit (Arm u × ℝ) (Arm u → ℝ) where
  query _ _ := ()
  output T hist :=
    if hT : 0 < T then
      let obs := hist ⟨0, hT⟩
      fun x ↦ (obs.2 * armKern u x obs.1) /
        KernelBandit.samplingLaw (armKern u) (armLaw u) obs.1
    else
      fun _ ↦ 0

/-- Exact 1-query unbiasedness and adjoint duality for `banditSpec` via
`KernelBandit.estimator_unbiased` and `KernelBandit.smoothed_duality`. -/
theorem banditUpper : UpperBound banditSpec banditBudget := by
  refine ⟨banditAlg, fun (u : BanditPub) hValid (inst : BanditInst u)
      (o : Oracle (Arm u) Unit (Arm u × ℝ)) hAdm ↦ ?_⟩
  dsimp only [banditSpec, banditBudget] at hValid hAdm ⊢
  have hEst : ∀ s x : Arm u,
      run o s (banditAlg u) 1 x =
        KernelBandit.lossEstimator (armKern u)
          (KernelBandit.samplingLaw (armKern u) (armLaw u)) inst.loss s x := by
    intro s x
    have hLast : trace o s (banditAlg u) 1 ⟨0, Nat.zero_lt_one⟩ = (s, inst.loss s) := by
      have hL := trace_last o s (banditAlg u) 0
      simpa [queryAt, banditAlg, hAdm] using hL
    change (if hT : 0 < 1 then
        let obs := trace o s (banditAlg u) 1 ⟨0, hT⟩
        (obs.2 * armKern u x obs.1) /
          KernelBandit.samplingLaw (armKern u) (armLaw u) obs.1
      else 0) = _
    simp only [Nat.zero_lt_one, ↓reduceDIte, hLast]
    rfl
  have hUnb : ∀ x : Arm u,
      ∑ s : Arm u, KernelBandit.samplingLaw (armKern u) (armLaw u) s *
          run o s (banditAlg u) 1 x =
        KernelBandit.smoothedLoss (armKern u) inst.loss x := by
    intro x
    have hCongr :
        ∑ s : Arm u, KernelBandit.samplingLaw (armKern u) (armLaw u) s *
            run o s (banditAlg u) 1 x =
          ∑ s : Arm u, KernelBandit.samplingLaw (armKern u) (armLaw u) s *
            KernelBandit.lossEstimator (armKern u)
              (KernelBandit.samplingLaw (armKern u) (armLaw u)) inst.loss s x := by
      refine Finset.sum_congr rfl fun s _ ↦ ?_
      rw [hEst s x]
    rw [hCongr]
    exact KernelBandit.estimator_unbiased (armKern u)
      (KernelBandit.samplingLaw (armKern u) (armLaw u)) inst.loss x hValid
  refine ⟨hUnb, ?_⟩
  calc
    ∑ x : Arm u, inst.probe x *
        (∑ s : Arm u, KernelBandit.samplingLaw (armKern u) (armLaw u) s *
          run o s (banditAlg u) 1 x)
        = ∑ x : Arm u, inst.probe x * KernelBandit.smoothedLoss (armKern u) inst.loss x := by
          refine Finset.sum_congr rfl fun x _ ↦ ?_
          rw [hUnb x]
    _ = ∑ s : Arm u, KernelBandit.samplingLaw (armKern u) inst.probe s * inst.loss s :=
          KernelBandit.smoothed_duality (armKern u) inst.probe inst.loss

end
end BauxResearch.Bench.KernelZo
