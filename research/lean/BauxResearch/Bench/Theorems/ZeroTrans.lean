import BauxResearch.Bench.Setups.ZeroTrans

/-!
# Certified Upper and Lower Bounds for Zero-Transpose Credit and Residual Coordinates

Proves all four sealed benchmark theorems against `BauxResearch.Bench.Setups.ZeroTrans`:

1. `coupleLower : LowerBound coupleSpec coupleFloor` (`BayesOp.couple_wall`, `BayesOp.couple_gap`,
   `Template.run_congr`).
2. `dualUpper : UpperBound dualSpec dualBudget` (`BayesOp.op_exact`, `BayesOp.op_align`,
   `ForwardCredit.dtp_align`).
3. `probeLower : LowerBound probeSpec probeFloor` (`ForwardLimits.depth_unbiased`,
   `ForwardLimits.depth_var`, `ForwardLimits.depth_lower`, `Template.run_congr`).
4. `coordUpper : UpperBound coordSpec coordBudget` (`Residual.correct_loss`,
   `Residual.slope_exact`, `Residual.loss_update`).
-/

namespace BauxResearch.Bench.Theorems.ZeroTrans

noncomputable section

open Matrix
open scoped BigOperators RealInnerProductSpace Classical
open BauxResearch.Bench
open BauxResearch.Bench.Setups.ZeroTrans
open BauxResearch.Optimization

/-! ### 1. Black-Box Coupling Lower Bound (`< finrank ℝ E` Queries Fail) -/

/-- No causal algorithm observing only `(E, Y)` can beat the trivial error `rad²` across all
`O(E)`-invariant vector black-box oracles in strictly fewer than `finrank ℝ E` queries. -/
theorem coupleLower : LowerBound coupleSpec coupleFloor := by
  intro make p hRad T hT
  let _ := p.pub.norm
  let _ := p.pub.inner
  let _ := p.pub.finDim
  let a := make p.pub
  let o1 : Oracle Unit p.pub.E p.pub.Y := ⟨fun _ _ θ ↦ p.obs θ⟩
  let θ : Fin T → p.pub.E := fun i ↦ queryAt o1 () a i.val
  have hRank : T < Module.finrank ℝ p.pub.E := hT
  obtain ⟨u, hu, _, huEq, _, _⟩ := BayesOp.couple_wall θ hRank
  let x1 : p.pub.E := p.rad • u
  let x2 : p.pub.E := BayesOp.reflect u x1
  let o2 : Oracle Unit p.pub.E p.pub.Y := ⟨fun _ _ θ ↦ p.obs (BayesOp.reflect u θ)⟩
  have hx1Norm : ‖x1‖ = p.rad := by
    simp only [x1, norm_smul, Real.norm_eq_abs, abs_of_pos hRad, hu, mul_one]
  have hx2Norm : ‖x2‖ = p.rad := by
    have hSq : ‖x2‖ ^ 2 = ‖x1‖ ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
      exact BayesOp.reflect_inner u x1 x1 hu
    rw [hx1Norm] at hSq
    exact (sq_eq_sq₀ (norm_nonneg x2) hRad.le).mp hSq
  have hIn : ⟪u, x1⟫ = p.rad := by
    have hu2 : ⟪u, u⟫ = 1 := by
      rw [real_inner_self_eq_norm_sq, hu]
      norm_num
    simp only [x1, real_inner_smul_right, hu2, mul_one]
  set q : p.pub.E := run o1 () a T
  set q2 : p.pub.E := run o2 () a T
  have hRunEq : q = q2 := by
    refine run_congr o1 o2 () a T fun t ht ↦ ?_
    exact (huEq p.obs ⟨t, ht⟩).symm
  have hGap := BayesOp.couple_gap u x1 q hu
  rw [hIn] at hGap
  have hAdm1 : coupleSpec.admissible p ⟨x1, id⟩ o1 :=
    ⟨hx1Norm, fun _ _ ↦ rfl, fun _ _ _ ↦ rfl⟩
  have hAdm2 : coupleSpec.admissible p ⟨x2, BayesOp.reflect u⟩ o2 :=
    ⟨hx2Norm, fun x y ↦ BayesOp.reflect_inner u x y hu, fun _ _ _ ↦ rfl⟩
  by_cases h1 : ‖q - x1‖ ^ 2 < p.rad ^ 2
  · refine ⟨⟨x2, BayesOp.reflect u⟩, o2, hAdm2, ?_⟩
    show ¬ ‖q2 - x2‖ ^ 2 < p.rad ^ 2
    rw [← hRunEq]
    linarith
  · exact ⟨⟨x1, id⟩, o1, hAdm1, h1⟩

/-! ### 2. `0-W^T` Dual Operator Identification Upper Bound (`1` Forward-Pair Query) -/

/-- Causal `0-W^T` dual estimator forming `(X Xᵀ)⁻¹ (X Yᵀ)` from a single `(X, Y)` batch reply. -/
def dualAlg (u : DualPub) :
    Algorithm Unit (Matrix (Fin u.n) (Fin u.s) ℝ × Matrix (Fin u.m) (Fin u.s) ℝ)
      (Matrix (Fin u.n) (Fin u.m) ℝ) where
  query := fun _ _ ↦ ()
  output := fun T hist ↦
    if h : 0 < T then
      let pair := hist ⟨0, h⟩
      (pair.1 * pair.1ᵀ)⁻¹ * (pair.1 * pair.2ᵀ)
    else
      0

/-- Exact `0-W^T` dual recovery, positive pullback alignment, and forward-residual equivalence in
`1` forward-pair batch query without reading `Wᵀ`. -/
theorem dualUpper : UpperBound dualSpec dualBudget := by
  refine ⟨dualAlg, fun p _ inst o hAdm ↦ ?_⟩
  rcases hAdm with ⟨hUnit, hAns⟩
  have hStep : trace o () (dualAlg p) 1 ⟨0, Nat.zero_lt_one⟩ =
      (inst.batch, inst.weight * inst.batch) := by
    rw [trace_last o () (dualAlg p) 0]
    exact hAns 0 () _
  have hOut : run o () (dualAlg p) 1 =
      (inst.batch * inst.batchᵀ)⁻¹ * (inst.batch * (inst.weight * inst.batch)ᵀ) := by
    change (let pair := trace o () (dualAlg p) 1 ⟨0, Nat.zero_lt_one⟩
      (pair.1 * pair.1ᵀ)⁻¹ * (pair.1 * pair.2ᵀ)) = _
    rw [hStep]
    rfl
  have hInv : (inst.batch * inst.batchᵀ)⁻¹ * (inst.batch * inst.batchᵀ) = 1 :=
    Matrix.nonsing_inv_mul _ hUnit
  have hExact : (inst.batch * inst.batchᵀ)⁻¹ * (inst.batch * (inst.weight * inst.batch)ᵀ) =
      inst.weightᵀ :=
    BayesOp.op_exact inst.weight inst.batch _ hInv
  change run o () (dualAlg p) 1 = inst.weightᵀ ∧
    ∀ r : Fin p.m → ℝ,
      0 ≤ (inst.weightᵀ *ᵥ r) ⬝ᵥ (run o () (dualAlg p) 1 *ᵥ r) ∧
      (inst.weightᵀ *ᵥ r) ⬝ᵥ (run o () (dualAlg p) 1 *ᵥ r) =
        (inst.weight *ᵥ (run o () (dualAlg p) 1 *ᵥ r)) ⬝ᵥ r
  rw [hOut]
  refine ⟨hExact, fun r ↦ ⟨?_, ?_⟩⟩
  · have hInv0 :
        (inst.batch * inst.batchᵀ)⁻¹ *
          (inst.batch * inst.batchᵀ + (0 : ℝ) • (1 : Matrix (Fin p.n) (Fin p.n) ℝ)) = 1 := by
      simpa using hInv
    exact (BayesOp.op_align inst.weight inst.batch _ 0 r le_rfl hInv0).2
  · exact ForwardCredit.dtp_align inst.weight _ r

/-! ### 3. `L`-Layer Rademacher Probe Lower Bound (`Ω(d L)`) -/

private lemma pull_id (L d : ℕ) (r : Fin d → ℝ) :
    ForwardLimits.exactPull (fun _ : Fin L ↦ (1 : Matrix (Fin d) (Fin d) ℝ)) r = r := by
  induction L with
  | zero => rfl
  | succ k ih =>
    simp only [ForwardLimits.exactPull, Matrix.transpose_one, Matrix.one_mulVec]
    exact ih

private lemma lexp_const (L k d : ℕ) (c : ℝ) :
    ForwardLimits.lExp L k d (fun _ ↦ c) = c := by
  unfold ForwardLimits.lExp
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fun, Fintype.card_fun,
    Fintype.card_bool, Fintype.card_fin, Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  have hPos : (((2 : ℝ) ^ d) ^ k) ^ L ≠ 0 := by positivity
  field_simp [hPos]

private lemma lexp_sub (L k d : ℕ) (F G : (Fin L → Fin k → Fin d → Bool) → ℝ) :
    ForwardLimits.lExp L k d (fun ΞL ↦ F ΞL - G ΞL) =
      ForwardLimits.lExp L k d F - ForwardLimits.lExp L k d G := by
  unfold ForwardLimits.lExp
  rw [Finset.sum_sub_distrib, mul_sub]

private lemma lexp_add (L k d : ℕ) (F G : (Fin L → Fin k → Fin d → Bool) → ℝ) :
    ForwardLimits.lExp L k d (fun ΞL ↦ F ΞL + G ΞL) =
      ForwardLimits.lExp L k d F + ForwardLimits.lExp L k d G := by
  unfold ForwardLimits.lExp
  rw [Finset.sum_add_distrib, mul_add]

private lemma lexp_mul (L k d : ℕ) (c : ℝ) (F : (Fin L → Fin k → Fin d → Bool) → ℝ) :
    ForwardLimits.lExp L k d (fun ΞL ↦ c * F ΞL) = c * ForwardLimits.lExp L k d F := by
  unfold ForwardLimits.lExp
  rw [← Finset.mul_sum]
  ring

private lemma lexp_sum {ι : Type*} (s : Finset ι) (L k d : ℕ)
    (F : ι → (Fin L → Fin k → Fin d → Bool) → ℝ) :
    ForwardLimits.lExp L k d (fun ΞL ↦ ∑ i ∈ s, F i ΞL) =
      ∑ i ∈ s, ForwardLimits.lExp L k d (F i) := by
  unfold ForwardLimits.lExp
  rw [Finset.sum_comm, Finset.mul_sum]

private lemma probe_mse {L k d : ℕ} (hk : 0 < k) (r : Fin d → ℝ) (hr : r ⬝ᵥ r = 1) :
    probeVar L k d (fun _ : Fin L ↦ (1 : Matrix (Fin d) (Fin d) ℝ)) r =
      (1 + ((d : ℝ) - 1) / (k : ℝ)) ^ L - 1 := by
  set J : Fin L → Matrix (Fin d) (Fin d) ℝ := fun _ ↦ 1
  have hOrth : ∀ (ℓ : Fin L) (u : Fin d → ℝ), ((J ℓ)ᵀ *ᵥ u) ⬝ᵥ ((J ℓ)ᵀ *ᵥ u) = u ⬝ᵥ u := by
    intro ℓ u
    simp [J]
  have hPull : ForwardLimits.exactPull J r = r := pull_id L d r
  unfold probeVar
  rw [hPull]
  have hExp : ∀ ΞL : Fin L → Fin k → Fin d → Bool,
      (ForwardLimits.chainEst J ΞL r - r) ⬝ᵥ (ForwardLimits.chainEst J ΞL r - r) =
        (ForwardLimits.chainEst J ΞL r ⬝ᵥ ForwardLimits.chainEst J ΞL r -
          2 * (ForwardLimits.chainEst J ΞL r ⬝ᵥ r)) + (r ⬝ᵥ r) := by
    intro ΞL
    simp only [sub_dotProduct, dotProduct_sub]
    rw [dotProduct_comm r (ForwardLimits.chainEst J ΞL r)]
    ring
  have hCross :
      ForwardLimits.lExp L k d (fun ΞL ↦ ForwardLimits.chainEst J ΞL r ⬝ᵥ r) = r ⬝ᵥ r := by
    simp only [dotProduct, lexp_sum]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    have hComm :
        (fun ΞL : Fin L → Fin k → Fin d → Bool ↦ ForwardLimits.chainEst J ΞL r j * r j) =
        fun ΞL ↦ r j * ForwardLimits.chainEst J ΞL r j := by
      funext ΞL
      ring
    rw [hComm, lexp_mul, ForwardLimits.depth_unbiased hk J r j, hPull]
  simp_rw [hExp]
  rw [lexp_add, lexp_sub, lexp_mul, lexp_const,
    ForwardLimits.depth_var hk J hOrth r, hCross, hr]
  ring

/-- Keeping `L`-layer chained Rademacher activation-probe relative variance `≤ C` forces at least
`⌈(d - 1) L / C⌉ = Ω(d L)` probes per layer. -/
theorem probeLower : LowerBound probeSpec probeFloor := by
  intro make p ⟨hd, hL, hC⟩ T hT
  have hFloorPos : 0 < probeFloor p := Nat.zero_lt_of_lt hT
  have hRatioPos : 0 < (((p.d : ℝ) - 1) * (p.L : ℝ)) / p.bound :=
    Nat.ceil_pos.mp hFloorPos
  have hNumPos : 0 < ((p.d : ℝ) - 1) * (p.L : ℝ) := (div_pos_iff_of_pos_right hC).mp hRatioPos
  have hLpos : (0 : ℝ) < (p.L : ℝ) := Nat.cast_pos.mpr hL
  have hdGt : (1 : ℝ) < (p.d : ℝ) := by nlinarith
  have hdPos : 0 < p.d := by
    have : (0 : ℝ) < (p.d : ℝ) := by linarith
    exact_mod_cast this
  let J : Fin p.L → Matrix (Fin p.d) (Fin p.d) ℝ := fun _ ↦ 1
  let e0 : Fin p.d → ℝ := Pi.single ⟨0, hdPos⟩ 1
  have he0 : e0 ⬝ᵥ e0 = 1 := by
    simp [e0, dotProduct, Pi.single_apply]
  have hneg : (-e0) ⬝ᵥ (-e0) = 1 := by
    rw [neg_dotProduct, dotProduct_neg, neg_neg, he0]
  have hOrth : ∀ (ℓ : Fin p.L) (u : Fin p.d → ℝ),
      ((J ℓ)ᵀ *ᵥ u) ⬝ᵥ ((J ℓ)ᵀ *ᵥ u) = u ⬝ᵥ u := fun _ _ ↦ by simp [J]
  have hFailGate : ∀ (r : Fin p.d → ℝ), r ⬝ᵥ r = 1 → ∀ t : ℕ, t < T →
      ¬ (probeVar p.L (t + 1) p.d J r ≤ p.bound) := by
    intro r hr t ht hLe
    rw [probe_mse (Nat.succ_pos t) r hr] at hLe
    have hLow := ForwardLimits.depth_lower (Nat.succ_pos t) hd hLe
    have hStepLt : t + 1 < probeFloor p := lt_of_le_of_lt (Nat.succ_le_of_lt ht) hT
    have hRealLt : ((t + 1 : ℕ) : ℝ) < (((p.d : ℝ) - 1) * (p.L : ℝ)) / p.bound :=
      Nat.lt_ceil.mp hStepLt
    have hMul : p.bound * ((t + 1 : ℕ) : ℝ) < ((p.d : ℝ) - 1) * (p.L : ℝ) := by
      have h1 := (lt_div_iff₀ hC).mp hRealLt
      linarith
    linarith
  let o1 : Oracle Unit Unit (Option (Fin p.d → ℝ)) :=
    ⟨fun t _ _ ↦
      if probeVar p.L (t + 1) p.d J e0 ≤ p.bound then
        some (ForwardLimits.exactPull J e0)
      else
        none⟩
  let o2 : Oracle Unit Unit (Option (Fin p.d → ℝ)) :=
    ⟨fun t _ _ ↦
      if probeVar p.L (t + 1) p.d J (-e0) ≤ p.bound then
        some (ForwardLimits.exactPull J (-e0))
      else
        none⟩
  have hAdm1 : probeSpec.admissible p ⟨J, e0⟩ o1 := ⟨hOrth, he0, fun _ _ _ ↦ rfl⟩
  have hAdm2 : probeSpec.admissible p ⟨J, -e0⟩ o2 := ⟨hOrth, hneg, fun _ _ _ ↦ rfl⟩
  let a := make (probeSpec.pub p)
  set q : Fin p.d → ℝ := run o1 () a T
  set q2 : Fin p.d → ℝ := run o2 () a T
  have hRunEq : q = q2 := by
    refine run_congr o1 o2 () a T fun t ht ↦ ?_
    have h1 := hFailGate e0 he0 t ht
    have h2 := hFailGate (-e0) hneg t ht
    simp only [o1, o2, h1, h2, ↓reduceIte]
  have hQnn : 0 ≤ q ⬝ᵥ q := Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (q i)
  have hPara : (q - e0) ⬝ᵥ (q - e0) + (q - (-e0)) ⬝ᵥ (q - (-e0)) =
      2 * (q ⬝ᵥ q) + 2 * (e0 ⬝ᵥ e0) := by
    simp only [sub_neg_eq_add, sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add]
    rw [dotProduct_comm e0 q]
    ring
  have hPull1 : ForwardLimits.exactPull J e0 = e0 := pull_id p.L p.d e0
  have hPull2 : ForwardLimits.exactPull J (-e0) = -e0 := pull_id p.L p.d (-e0)
  by_cases h1 : (q - e0) ⬝ᵥ (q - e0) < 1
  · refine ⟨⟨J, -e0⟩, o2, hAdm2, ?_⟩
    show ¬ (q2 - ForwardLimits.exactPull J (-e0)) ⬝ᵥ (q2 - ForwardLimits.exactPull J (-e0)) < 1
    rw [← hRunEq, hPull2]
    linarith [hPara, he0, hQnn]
  · refine ⟨⟨J, e0⟩, o1, hAdm1, ?_⟩
    show ¬ (q - ForwardLimits.exactPull J e0) ⬝ᵥ (q - ForwardLimits.exactPull J e0) < 1
    rw [hPull1]
    exact h1

/-! ### 4. Residual Coordinate-Probe Upper Bound (`1` Two-Point Residual Query) -/

/-- Causal 1-step coordinate-recovery rule querying `(x0, probe x0 coord step)` once. -/
def coordAlg (u : CoordPub) :
    Algorithm ((Fin u.d → ℝ) × (Fin u.d → ℝ)) (ℝ × ℝ) (Fin u.d → ℝ) where
  query := fun _ _ ↦ (u.x0, Residual.probe u.x0 u.coord u.step)
  output := fun T hist ↦
    if h : 0 < T then
      let pair := hist ⟨0, h⟩
      Function.update u.x0 u.coord (u.x0 u.coord + u.step / 2 - ((pair.2 - pair.1) / u.step) / 2)
    else
      u.x0

/-- Exact 1-step zero-residual coordinate recovery on translated unit quadratics using
`Residual.correct_loss` and `Residual.slope_exact`. -/
theorem coordUpper : UpperBound coordSpec coordBudget := by
  refine ⟨coordAlg, fun p hp inst o hAdm ↦ ?_⟩
  have hStep : trace o () (coordAlg p) 1 ⟨0, Nat.zero_lt_one⟩ =
      (Residual.loss inst.center p.x0,
        Residual.loss inst.center (Residual.probe p.x0 p.coord p.step)) := by
    rw [trace_last o () (coordAlg p) 0]
    exact hAdm 0 () _
  have hSlope := Residual.slope_exact inst.center p.x0 p.coord p.step hp
  have hCorr := Residual.correct_loss inst.center p.x0 p.coord p.step hp
  have hOut : run o () (coordAlg p) 1 =
      Function.update p.x0 p.coord
        (p.x0 p.coord + p.step / 2 -
          Residual.slope (Residual.loss inst.center) p.x0 p.coord p.step / 2) := by
    change Function.update p.x0 p.coord
      (p.x0 p.coord + p.step / 2 -
        (((trace o () (coordAlg p) 1 ⟨0, Nat.zero_lt_one⟩).2 -
          (trace o () (coordAlg p) 1 ⟨0, Nat.zero_lt_one⟩).1) / p.step) / 2) = _
    rw [hStep]
    rfl
  have hCoordVal :
      p.x0 p.coord + p.step / 2 -
          Residual.slope (Residual.loss inst.center) p.x0 p.coord p.step / 2 =
        inst.center p.coord := by
    rw [hSlope]
    ring
  have hOutEq : run o () (coordAlg p) 1 = Function.update p.x0 p.coord (inst.center p.coord) := by
    rw [hOut, hCoordVal]
  change (run o () (coordAlg p) 1 p.coord - inst.center p.coord) ^ 2 = 0 ∧
    Residual.loss inst.center (run o () (coordAlg p) 1) =
      Residual.loss inst.center p.x0 - (p.x0 p.coord - inst.center p.coord) ^ 2
  rw [hOutEq]
  refine ⟨by simp, ?_⟩
  have hUpd := Residual.loss_update inst.center p.x0 p.coord (inst.center p.coord)
  have hLink :
      Residual.loss inst.center (Function.update p.x0 p.coord (inst.center p.coord)) =
        Residual.loss inst.center
            (Residual.correct (Residual.loss inst.center) p.x0 p.coord p.step) -
          p.step ^ 2 / 4 := by
    rw [hCorr, hUpd]
    ring
  linarith

end

end BauxResearch.Bench.Theorems.ZeroTrans
