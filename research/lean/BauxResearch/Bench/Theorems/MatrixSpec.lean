import BauxResearch.Bench.Setups.MatrixSpec

/-!
# Certified Upper and Lower Bounds for Hyperbolic FAML, Adaptive Accumulators, and Kaczmarz

Proves all three sealed benchmark theorems against `BauxResearch.Bench.Setups.MatrixSpec`:

1. `famlUpper : UpperBound famlSpec famlBudget` (`HyperFaml.faml_feas`, `HyperFaml.optfaml_reg`,
   `MetricPolar.whiten_quad`).
2. `adaptLower : LowerBound adaptSpec adaptFloor` (`HyperFaml.adapt_counter`).
3. `kaczUpper : UpperBound kaczSpec kaczBudget` (`SecantOnline.kacz_noisy`,
   `SecantOnline.kacz_count`, `SecantOnline.cone_cert`).
-/

namespace BauxResearch.Bench.Theorems.MatrixSpec

noncomputable section

open Matrix
open scoped BigOperators RealInnerProductSpace Classical
open BauxResearch.Bench
open BauxResearch.Bench.Setups.MatrixSpec
open BauxResearch.Optimization

private lemma trace_eval {Seed Query Reply Output : Type}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output)
    (f : ℕ → Reply) (hAns : ∀ t s' q, o.answer t s' q = f t) :
    ∀ (T : ℕ) (i : Fin T), trace o s a T i = f i.val
  | 0, i => Fin.elim0 i
  | T + 1, i => by
    by_cases hi : i.val < T
    · have hPref := trace_prefix o s a T ⟨i.val, hi⟩
      have hEq : (⟨i.val, Nat.lt_succ_of_lt hi⟩ : Fin (T + 1)) = i := Fin.ext rfl
      rw [← hEq, hPref]
      exact trace_eval o s a f hAns T ⟨i.val, hi⟩
    · have hLast : i.val = T := by omega
      have hEq : (⟨T, Nat.lt_succ_self T⟩ : Fin (T + 1)) = i := Fin.ext hLast.symm
      rw [← hEq, trace_last, hAns]

/-! ### 1. Scale-Free Noncommutative Hyperbolic FAML Upper Bound -/

/-- Causal scale-free hyperbolic FAML step computed strictly from past observed gradients. -/
def famlStep (u : FamlPub) (t : ℕ) (hist : Fin t → Matrix (Fin u.m) (Fin u.n) ℝ) :
    Matrix (Fin u.m) (Fin u.n) ℝ :=
  let S : Matrix (Fin u.m) (Fin u.n) ℝ := ∑ i : Fin t, hist i
  let M : Matrix (Fin u.m) (Fin u.m) ℝ := u.init + ∑ i : Fin t, hist i * (hist i)ᵀ
  if hM : M.PosDef then -u.rad • HyperFaml.hypGrad hM S else 0

/-- Causal projection-free scale-free hyperbolic FAML algorithm using only `FamlPub`. -/
def famlAlg (u : FamlPub) :
    Algorithm (Matrix (Fin u.m) (Fin u.n) ℝ) (Matrix (Fin u.m) (Fin u.n) ℝ)
      (Fin u.horizon → Matrix (Fin u.m) (Fin u.n) ℝ) where
  query := famlStep u
  output := fun T hist i ↦
    if hi : i.val ≤ T then
      famlStep u i.val fun j ↦ hist ⟨j.val, lt_of_lt_of_le j.isLt hi⟩
    else
      0

private lemma acc_pd (p : FamlPub) (hInit : p.init.PosDef)
    (G : ℕ → Matrix (Fin p.m) (Fin p.n) ℝ) : ∀ t : ℕ, (famlAcc p G t).PosDef
  | 0 => by simpa [famlAcc] using hInit
  | t + 1 => by
    have hEq : famlAcc p G (t + 1) = famlAcc p G t + G t * (G t)ᵀ := by
      unfold famlAcc
      rw [Finset.sum_range_succ, add_assoc]
    rw [hEq]
    exact HyperFaml.pd_addpsd (acc_pd p hInit G t) (HyperFaml.gram_left (G t))

/-- Projection-free spectral feasibility, scale-free noncommutative hyperbolic regret, and
curvature-whitened quadratic equivalence in `p.horizon` gradient queries. -/
theorem famlUpper : UpperBound famlSpec famlBudget := by
  refine ⟨famlAlg, fun p hVal inst o hAns ↦ ?_⟩
  dsimp only [famlSpec, famlBudget] at p hVal inst o hAns ⊢
  rcases hVal with ⟨hRad, hInit, _, _⟩
  have hM : ∀ t : ℕ, (famlAcc p inst.grad t).PosDef := acc_pd p hInit inst.grad
  have hTrace : ∀ i : Fin p.horizon, trace o () (famlAlg p) p.horizon i = inst.grad i.val :=
    trace_eval o () (famlAlg p) inst.grad hAns p.horizon
  let S : ℕ → Matrix (Fin p.m) (Fin p.n) ℝ := fun t ↦ ∑ s ∈ Finset.range t, inst.grad s
  have hOut : ∀ t : Fin p.horizon,
      run o () (famlAlg p) p.horizon t = -p.rad • HyperFaml.hypGrad (hM t.val) (S t.val) := by
    intro t
    have hLe : t.val ≤ p.horizon := Nat.le_of_lt t.isLt
    have hSum : (∑ j : Fin t.val, trace o () (famlAlg p) p.horizon
        ⟨j.val, lt_of_lt_of_le j.isLt hLe⟩) = S t.val := by
      simp_rw [hTrace]
      exact Fin.sum_univ_eq_sum_range inst.grad t.val
    have hAcc : p.init +
        (∑ j : Fin t.val,
          trace o () (famlAlg p) p.horizon ⟨j.val, lt_of_lt_of_le j.isLt hLe⟩ *
            (trace o () (famlAlg p) p.horizon ⟨j.val, lt_of_lt_of_le j.isLt hLe⟩)ᵀ) =
        famlAcc p inst.grad t.val := by
      simp_rw [hTrace]
      unfold famlAcc
      congr 1
      exact Fin.sum_univ_eq_sum_range (fun s ↦ inst.grad s * (inst.grad s)ᵀ) t.val
    change (if hi : t.val ≤ p.horizon then
      famlStep p t.val fun j ↦ trace o () (famlAlg p) p.horizon ⟨j.val, lt_of_lt_of_le j.isLt hi⟩
      else 0) = _
    have hEqGrad : ∀ {M₁ M₂ : Matrix (Fin p.m) (Fin p.m) ℝ} (h1 : M₁.PosDef) (h2 : M₂.PosDef),
        M₁ = M₂ → HyperFaml.hypGrad h1 (S t.val) = HyperFaml.hypGrad h2 (S t.val) := by
      rintro M₁ _ h1 h2 rfl
      rfl
    have hPos :
        (p.init +
          ∑ j : Fin t.val,
            trace o () (famlAlg p) p.horizon ⟨j.val, lt_of_lt_of_le j.isLt hLe⟩ *
              (trace o () (famlAlg p) p.horizon ⟨j.val, lt_of_lt_of_le j.isLt hLe⟩)ᵀ).PosDef :=
      hAcc.symm ▸ hM t.val
    simp only [hLe, ↓reduceDIte, famlStep, hPos, hSum]
    exact congrArg (-p.rad • ·) (hEqGrad _ _ hAcc)
  refine ⟨?_, ?_, ?_⟩
  · intro t
    rw [hOut t]
    exact HyperFaml.faml_feas (hM t.val) (S t.val) p.rad
  · intro hM0 hMT U hU
    have hMaj : ∀ t : ℕ,
        (famlAcc p inst.grad (t + 1) -
          (famlAcc p inst.grad t +
            (inst.grad t - (0 : Matrix (Fin p.m) (Fin p.n) ℝ)) *
              (inst.grad t - (0 : Matrix (Fin p.m) (Fin p.n) ℝ))ᵀ)).PosSemidef := by
      intro t
      have hZero :
          famlAcc p inst.grad (t + 1) -
            (famlAcc p inst.grad t +
              (inst.grad t - (0 : Matrix (Fin p.m) (Fin p.n) ℝ)) *
                (inst.grad t - (0 : Matrix (Fin p.m) (Fin p.n) ℝ))ᵀ) = 0 := by
        simp only [sub_zero, famlAcc, Finset.sum_range_succ]
        abel
      rw [hZero]
      exact Matrix.PosSemidef.zero
    have hReg := HyperFaml.optfaml_reg p.horizon inst.grad (fun _ ↦ 0)
      (famlAcc p inst.grad) hM hMaj hRad U hU
    have hSumEq :
        ∑ t : Fin p.horizon,
          MetricPolar.frobInner (inst.grad t.val) (run o () (famlAlg p) p.horizon t - U) =
        ∑ t ∈ Finset.range p.horizon,
          MetricPolar.frobInner (inst.grad t)
            (-p.rad • HyperFaml.hypGrad (hM t) (S t + 0) - U) := by
      have hPt : ∀ t : Fin p.horizon,
          MetricPolar.frobInner (inst.grad t.val) (run o () (famlAlg p) p.horizon t - U) =
          MetricPolar.frobInner (inst.grad t.val)
            (-p.rad • HyperFaml.hypGrad (hM t.val) (S t.val + 0) - U) := by
        intro t
        rw [hOut t, add_zero]
      simp_rw [hPt]
      exact Fin.sum_univ_eq_sum_range
        (fun t ↦ MetricPolar.frobInner (inst.grad t)
          (-p.rad • HyperFaml.hypGrad (hM t) (S t + 0) - U))
        p.horizon
    have hSqrtT : MetricPolar.matSqrt (hM p.horizon) = MetricPolar.matSqrt hMT := rfl
    have hSqrt0 : MetricPolar.matSqrt (hM 0) = MetricPolar.matSqrt hM0 := by
      congr 1
      simp [famlAcc]
    rw [hSumEq]
    simpa [hSqrtT, hSqrt0] using hReg
  · intro hL hR t
    exact MetricPolar.whiten_quad hL hR (inst.grad t.val) (run o () (famlAlg p) p.horizon t)

/-! ### 2. Output-Only Adaptive Accumulator Lower Bound (`HyperFaml.adapt_counter`) -/

/-- No causal algorithm can obtain strictly positive negative-term stabilization from an
output-only adaptive accumulator across all left-smooth `2 × 2` Hessians. -/
theorem adaptLower : LowerBound adaptSpec adaptFloor := by
  intro make p ⟨hLam, _⟩ T _
  let H : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j ↦ if i ≠ j then Real.sqrt p.lam else 0
  let Lmat : Matrix (Fin 2) (Fin 2) ℝ :=
    Matrix.of fun i j ↦ if i = 0 ∧ j = 0 then 1 else if i = 1 ∧ j = 1 then p.lam else 0
  let δ : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j ↦ if i = 1 ∧ j = 0 then 1 else 0
  let sqM : ℕ → Matrix (Fin 2) (Fin 2) ℝ :=
    fun t ↦ Matrix.of fun i j ↦ if i = 0 ∧ j = 0 then Real.sqrt ((t : ℝ) * p.lam) else 0
  let inst : AdaptInst p := ⟨H, Lmat, δ, sqM⟩
  let o : Oracle Unit (Matrix (Fin 2) (Fin 2) ℝ) (Matrix (Fin 2) (Fin 2) ℝ) :=
    ⟨fun t _ _ ↦ sqM t⟩
  let N : ℕ := run o () (make (adaptSpec.pub p)) T
  obtain ⟨hSmooth, hSq, _, hZero⟩ := HyperFaml.adapt_counter hLam N
  have hStepSq : MetricPolar.frobSq δ = 1 := by
    simp [δ, MetricPolar.frobSq, MetricPolar.frobInner, Matrix.trace, Matrix.diag_apply,
      Matrix.mul_apply, Fin.sum_univ_two]
  have hTrace : ∀ t : ℕ, (sqM t).trace = Real.sqrt ((t : ℝ) * p.lam) := fun t ↦
    (HyperFaml.adapt_counter hLam t).2.2.1
  refine ⟨inst, o, ⟨hSmooth, hStepSq, hSq, hTrace, fun _ _ _ ↦ rfl⟩, ?_⟩
  show ¬ (0 < ∑ t ∈ Finset.range N, (δᵀ * sqM t * δ).trace)
  rw [hZero]
  exact lt_irrefl 0

/-! ### 3. Online Dead-Zone RKHS Kaczmarz Upper Bound (`SecantOnline`) -/

/-- Causal dead-zone Kaczmarz iterate computed recursively from the prefix of oracle replies. -/
def kaczIter (u : KaczPub) {T : ℕ} (hist : Fin T → u.H × ℝ) : (k : ℕ) → k ≤ T → u.H
  | 0, _ =>
    letI := u.norm
    0
  | k + 1, hk =>
    letI := u.norm
    letI := u.inner
    let prev := kaczIter u hist k (Nat.le_of_succ_le hk)
    let pair := hist ⟨k, hk⟩
    let s := SecantOnline.deadZone (pair.2 - ⟪prev, pair.1⟫) u.eta
    prev + (s / ‖pair.1‖ ^ 2) • pair.1

/-- Output rule for `kaczAlg`, building iterates and active mistake indices from a reply trace. -/
def kaczOut (u : KaczPub) (T : ℕ) (hist : Fin T → u.H × ℝ) :
    (Fin (u.horizon + 1) → u.H) × Finset (Fin u.horizon) :=
  letI := u.norm
  letI := u.inner
  if hT : T = u.horizon then
    let fhat : Fin (u.horizon + 1) → u.H :=
      fun i ↦ kaczIter u hist i.val (hT.symm ▸ Nat.le_of_lt_succ i.isLt)
    let active : Finset (Fin u.horizon) :=
      Finset.univ.filter fun t : Fin u.horizon ↦
        let pair := hist ⟨t.val, hT.symm ▸ t.isLt⟩
        u.eps ≤
          |SecantOnline.deadZone (pair.2 - ⟪fhat t.castSucc, pair.1⟫) u.eta| / ‖pair.1‖
    (fhat, active)
  else
    (fun _ ↦ 0, ∅)

/-- Causal online dead-zone RKHS Kaczmarz algorithm returning iterates and active mistakes. -/
def kaczAlg (u : KaczPub) :
    Algorithm u.H (u.H × ℝ) ((Fin (u.horizon + 1) → u.H) × Finset (Fin u.horizon)) where
  query := fun t hist ↦ kaczIter u hist t le_rfl
  output := kaczOut u

private def kaczSeq (p : KaczPub) (inst : KaczInst p) : ℕ → p.H
  | 0 =>
    letI := p.norm
    0
  | k + 1 =>
    let _ := p.norm
    let _ := p.inner
    let prev := kaczSeq p inst k
    let φ := inst.feat k
    let s := SecantOnline.deadZone (inst.obs k - ⟪prev, φ⟫) p.eta
    prev + (s / ‖φ‖ ^ 2) • φ

private lemma iter_eq (p : KaczPub) (inst : KaczInst p) {T : ℕ}
    (hist : Fin T → p.H × ℝ) (hHist : ∀ i : Fin T, hist i = (inst.feat i.val, inst.obs i.val)) :
    ∀ (k : ℕ) (hk : k ≤ T), kaczIter p hist k hk = kaczSeq p inst k
  | 0, _ => rfl
  | k + 1, hk => by
    let _ := p.norm
    let _ := p.inner
    have hPrev := iter_eq p inst hist hHist k (Nat.le_of_succ_le hk)
    have hPair := hHist ⟨k, hk⟩
    simp only [kaczIter, kaczSeq, hPrev, hPair]

/-- Online dead-zone RKHS Kaczmarz achieves the exact adaptive mistake bound `|U| ε² ≤ B²`,
monotone potential preservation, and noise-robust tilted-cone certificates in `T` queries. -/
theorem kaczUpper : UpperBound kaczSpec kaczBudget := by
  refine ⟨kaczAlg, fun p hVal inst o hAdm ↦ ?_⟩
  dsimp only [kaczSpec, kaczBudget] at p hVal inst o hAdm ⊢
  rcases hVal with ⟨_, hB, hEps⟩
  let _ := p.norm
  let _ := p.inner
  rcases hAdm with ⟨hTarget, hFeat, hNoise, hAns⟩
  have hTrace : ∀ i : Fin p.horizon,
      trace o () (kaczAlg p) p.horizon i = (inst.feat i.val, inst.obs i.val) :=
    trace_eval o () (kaczAlg p) (fun t ↦ (inst.feat t, inst.obs t)) hAns p.horizon
  have hIter : ∀ i : Fin (p.horizon + 1),
      kaczIter p (trace o () (kaczAlg p) p.horizon) i.val (Nat.le_of_lt_succ i.isLt) =
        kaczSeq p inst i.val := fun i ↦
    iter_eq p inst (trace o () (kaczAlg p) p.horizon) hTrace i.val (Nat.le_of_lt_succ i.isLt)
  let V : ℕ → ℝ := fun k ↦ ‖inst.target - kaczSeq p inst k‖ ^ 2
  have hInit : V 0 ≤ p.bound ^ 2 := by
    have h0 : V 0 = ‖inst.target‖ ^ 2 := by simp [V, kaczSeq]
    rw [h0]
    nlinarith [norm_nonneg inst.target]
  have hStep : ∀ t : ℕ,
      V (t + 1) ≤ V t -
        (SecantOnline.deadZone (inst.obs t - ⟪kaczSeq p inst t, inst.feat t⟫) p.eta) ^ 2 /
          ‖inst.feat t‖ ^ 2 := fun t ↦
    SecantOnline.kacz_noisy inst.target (kaczSeq p inst t) (inst.feat t) (inst.obs t) p.eta
      (hFeat t) (hNoise t)
  have hMono : ∀ t : ℕ, V (t + 1) ≤ V t := fun t ↦ by
    have hSub : 0 ≤
        (SecantOnline.deadZone (inst.obs t - ⟪kaczSeq p inst t, inst.feat t⟫) p.eta) ^ 2 /
          ‖inst.feat t‖ ^ 2 := div_nonneg (sq_nonneg _) (sq_nonneg _)
    linarith [hStep t]
  have hLeInit : ∀ k : ℕ, V k ≤ V 0 := by
    intro k
    induction k with
    | zero => exact le_rfl
    | succ k ih => exact (hMono k).trans ih
  have hRad : ‖inst.target - kaczSeq p inst p.horizon‖ ≤ p.bound := by
    have hSq : ‖inst.target - kaczSeq p inst p.horizon‖ ^ 2 ≤ p.bound ^ 2 :=
      (hLeInit p.horizon).trans hInit
    have hAbs : |‖inst.target - kaczSeq p inst p.horizon‖| ≤ |p.bound| := sq_le_sq.mp hSq
    rwa [abs_of_nonneg (norm_nonneg _), abs_of_nonneg hB] at hAbs
  let res := run o () (kaczAlg p) p.horizon
  have hRes : res = kaczOut p p.horizon (trace o () (kaczAlg p) p.horizon) := rfl
  have hFhat : ∀ i : Fin (p.horizon + 1), res.1 i = kaczSeq p inst i.val := by
    intro i
    rw [hRes]
    simp only [kaczOut, ↓reduceDIte]
    exact hIter i
  have hMem : ∀ t : Fin p.horizon,
      t ∈ res.2 ↔
        p.eps ≤
          |SecantOnline.deadZone (inst.obs t.val - ⟪res.1 t.castSucc, inst.feat t.val⟫) p.eta| /
            ‖inst.feat t.val‖ := by
    intro t
    have hPair :
        trace o () (kaczAlg p) p.horizon ⟨t.val, t.isLt⟩ = (inst.feat t.val, inst.obs t.val) :=
      hTrace t
    rw [hRes]
    simp only [kaczOut, ↓reduceDIte, Finset.mem_filter, Finset.mem_univ, true_and, hPair]
  have hCount : (res.2.card : ℝ) * p.eps ^ 2 ≤ p.bound ^ 2 := by
    refine SecantOnline.kacz_count V res.2 p.bound p.eps hInit (sq_nonneg _) ?_ ?_
    · intro t ht
      have hGe := (hMem t).mp ht
      rw [hFhat t.castSucc] at hGe
      set s : ℝ :=
        SecantOnline.deadZone (inst.obs t.val - ⟪kaczSeq p inst t.val, inst.feat t.val⟫) p.eta
      have hSqGe : p.eps ^ 2 ≤ s ^ 2 / ‖inst.feat t.val‖ ^ 2 := by
        have hNormPos : 0 < ‖inst.feat t.val‖ := norm_pos_iff.mpr (hFeat t.val)
        have hGe' : p.eps ≤ |s| / ‖inst.feat t.val‖ := hGe
        have hMul : p.eps ^ 2 ≤ (|s| / ‖inst.feat t.val‖) ^ 2 := by
          nlinarith [div_nonneg (abs_nonneg s) hNormPos.le]
        simpa [div_pow, sq_abs] using hMul
      linarith [hStep t.val]
    · intro t _
      exact hMono t.val
  refine ⟨hMem, hCount, ?_, ?_⟩
  · rw [hFhat (Fin.last p.horizon)]
    exact hRad
  · intro t ψq
    rw [hFhat (Fin.last p.horizon)]
    exact SecantOnline.cone_cert id inst.target (kaczSeq p inst p.horizon) p.bound p.eta
      (inst.obs t.val) (inst.feat t.val) ψq hRad (hNoise t.val)

end

end BauxResearch.Bench.Theorems.MatrixSpec
