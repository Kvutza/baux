import BauxResearch.Bench.Setups.KaczDrift

/-!
# Certified ε-Complexity Upper Bound for Drifting-Operator `0-W^T` Pullback

Proves `driftUpper : UpperBound driftSpec driftBudget` against
`BauxResearch.Bench.Setups.KaczDrift`, uniting:

1. `BayesOp.op_ridge` (zero-forgetting `ρ = 0` ridge shrinkage identity),
2. `BayesOp.op_drift` (drifting-operator forgetting identity separating staleness from ridge),
3. `Forward.Transport.Residual.sinkhornEnergy` (finite-Sinkhorn Euclidean energy bound),
4. `BayesOp.res_bound` (depth-independent `L`-layer residual-chain error telescoping),
5. `Forward.SinkhornRatio.sinkhornRatio` (multiplicative Sinkhorn ratio propagation), and
6. `Forward.NormSensitivity.stateBound` (source RMS-normalized residual stream sensitivity).
-/

namespace BauxResearch.Bench.Theorems.KaczDrift

noncomputable section

open Matrix
open scoped BigOperators Classical
open BauxResearch.Bench
open BauxResearch.Bench.Setups.KaczDrift
open BauxResearch.Optimization
open BauxResearch.Forward
open BauxResearch.Forward.Transport
open BauxResearch.Forward.MixingSensitivity

/-- Round-robin layer probe schedule `t ↦ some (t mod depth)` using only `DriftPub`. -/
def driftQuery (u : DriftPub) (t : ℕ) : Option (Fin u.depth) :=
  if h : 0 < u.depth then some ⟨t % u.depth, Nat.mod_lt t h⟩ else none

/-- Reply indices in `Fin T` corresponding to probes of layer `ℓ`. -/
def layerHits (u : DriftPub) {T : ℕ} (hist : Fin T → Option (DriftReply u))
    (ℓ : Fin u.depth) : Finset (Fin T) :=
  Finset.univ.filter fun i ↦
    match hist i with
    | some r => r.layer = ℓ
    | none => False

/-- Causal `0-W^T` drifting-operator estimator for layer `ℓ` from forward-pair trace `hist`. -/
def driftOut (u : DriftPub) (T : ℕ) (hist : Fin T → Option (DriftReply u))
    (ℓ : Fin u.depth) : Matrix (Fin u.streams) (Fin u.streams) ℝ :=
  let hits := layerHits u hist ℓ
  if hNon : hits.Nonempty then
    let i0 := hits.min' hNon
    let G0 : Matrix (Fin u.streams) (Fin u.streams) ℝ :=
      match hist i0 with
      | some r => r.staleG
      | none => 0
    let Y0 : Matrix (Fin u.streams) (Fin u.streams) ℝ :=
      match hist i0 with
      | some r => r.staleY
      | none => 0
    let G1 : Matrix (Fin u.streams) (Fin u.streams) ℝ :=
      ∑ i ∈ hits, match hist i with
        | some r => r.freshX * r.freshXᵀ
        | none => 0
    let Y1 : Matrix (Fin u.streams) (Fin u.streams) ℝ :=
      ∑ i ∈ hits, match hist i with
        | some r => r.freshX * r.freshZᵀ
        | none => 0
    let S : Matrix (Fin u.streams) (Fin u.streams) ℝ :=
      u.rho • G0 + G1 + u.ridge • (1 : Matrix (Fin u.streams) (Fin u.streams) ℝ)
    S⁻¹ * (u.rho • Y0 + Y1)
  else
    0

/-- Causal round-robin `0-W^T` streaming operator-identification algorithm using only `DriftPub`. -/
def driftAlg (u : DriftPub) :
    Algorithm (Option (Fin u.depth)) (Option (DriftReply u))
      (Fin u.depth → Matrix (Fin u.streams) (Fin u.streams) ℝ) where
  query := fun t _ ↦ driftQuery u t
  output := driftOut u

private lemma dot_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ v ⬝ᵥ v := by
  simp only [dotProduct]
  exact Finset.sum_nonneg fun _ _ ↦ mul_self_nonneg _

private lemma norm_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ vecNorm v :=
  Real.sqrt_nonneg _

private lemma norm_smul {d : ℕ} (a : ℝ) (v : Fin d → ℝ) :
    vecNorm (a • v) = |a| * vecNorm v := by
  unfold vecNorm
  have hDot : (a • v) ⬝ᵥ (a • v) = a ^ 2 * (v ⬝ᵥ v) := by
    simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul]
    ring
  rw [hDot, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]

private lemma norm_neg {d : ℕ} (v : Fin d → ℝ) : vecNorm (-v) = vecNorm v := by
  simpa using norm_smul (-1) v

private lemma norm_add {d : ℕ} (u v : Fin d → ℝ) :
    vecNorm (u + v) ≤ vecNorm u + vecNorm v := by
  unfold vecNorm
  have hu : 0 ≤ u ⬝ᵥ u := dot_nonneg u
  have hv : 0 ≤ v ⬝ᵥ v := dot_nonneg v
  have hCS : (u ⬝ᵥ v) ^ 2 ≤ (u ⬝ᵥ u) * (v ⬝ᵥ v) := by
    simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have hDot : u ⬝ᵥ v ≤ Real.sqrt (u ⬝ᵥ u) * Real.sqrt (v ⬝ᵥ v) := by
    have h1 : u ⬝ᵥ v ≤ Real.sqrt ((u ⬝ᵥ v) ^ 2) := by
      rw [Real.sqrt_sq_eq_abs]
      exact le_abs_self _
    have h2 : Real.sqrt ((u ⬝ᵥ v) ^ 2) ≤ Real.sqrt ((u ⬝ᵥ u) * (v ⬝ᵥ v)) :=
      Real.sqrt_le_sqrt hCS
    rw [Real.sqrt_mul hu] at h2
    exact h1.trans h2
  have hExp : (u + v) ⬝ᵥ (u + v) = u ⬝ᵥ u + 2 * (u ⬝ᵥ v) + v ⬝ᵥ v := by
    simp only [add_dotProduct, dotProduct_add]
    rw [dotProduct_comm v u]
    ring
  have hSq : (u + v) ⬝ᵥ (u + v) ≤ (Real.sqrt (u ⬝ᵥ u) + Real.sqrt (v ⬝ᵥ v)) ^ 2 := by
    have hR : (Real.sqrt (u ⬝ᵥ u) + Real.sqrt (v ⬝ᵥ v)) ^ 2 =
        u ⬝ᵥ u + 2 * (Real.sqrt (u ⬝ᵥ u) * Real.sqrt (v ⬝ᵥ v)) + v ⬝ᵥ v := by
      nlinarith [Real.sq_sqrt hu, Real.sq_sqrt hv]
    linarith
  calc
    Real.sqrt ((u + v) ⬝ᵥ (u + v))
        ≤ Real.sqrt ((Real.sqrt (u ⬝ᵥ u) + Real.sqrt (v ⬝ᵥ v)) ^ 2) := Real.sqrt_le_sqrt hSq
    _ = Real.sqrt (u ⬝ᵥ u) + Real.sqrt (v ⬝ᵥ v) :=
        Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

private lemma norm_sub {d : ℕ} (u v : Fin d → ℝ) :
    vecNorm (u - v) ≤ vecNorm u + vecNorm v := by
  rw [sub_eq_add_neg]
  simpa [norm_neg] using norm_add u (-v)

private lemma norm_inv {d : ℕ} {S : Matrix (Fin d) (Fin d) ℝ} {c : ℝ} (hc : 0 < c)
    (hSym : Sᵀ = S) (hCoer : ∀ u : Fin d → ℝ, c * (u ⬝ᵥ u) ≤ u ⬝ᵥ (S *ᵥ u)) :
    S⁻¹ * S = 1 ∧ ∀ w : Fin d → ℝ, vecNorm (S⁻¹ *ᵥ w) ≤ (1 / c) * vecNorm w := by
  have hPD : S.PosDef := by
    refine Matrix.posDef_iff_dotProduct_mulVec.mpr ⟨?_, fun u hu ↦ ?_⟩
    · rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
      exact hSym
    · have hPos : 0 < u ⬝ᵥ u := by
        obtain ⟨j, hj⟩ : ∃ j, u j ≠ 0 := Function.ne_iff.mp hu
        refine Finset.sum_pos' (fun i _ ↦ mul_self_nonneg (u i)) ?_
        exact ⟨j, Finset.mem_univ j, mul_self_pos.mpr hj⟩
      have hQuad := hCoer u
      simpa using lt_of_lt_of_le (mul_pos hc hPos) hQuad
  have hUnit : IsUnit S.det := isUnit_iff_ne_zero.mpr hPD.det_pos.ne'
  have hLeft : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul S hUnit
  have hRight : S * S⁻¹ = 1 := Matrix.mul_nonsing_inv S hUnit
  refine ⟨hLeft, fun w ↦ ?_⟩
  set u : Fin d → ℝ := S⁻¹ *ᵥ w
  have hSu : S *ᵥ u = w := by
    dsimp only [u]
    rw [Matrix.mulVec_mulVec, hRight, Matrix.one_mulVec]
  by_cases hu0 : u = 0
  · rw [hu0]
    have hz : vecNorm (0 : Fin d → ℝ) = 0 := by simp [vecNorm]
    rw [hz]
    exact mul_nonneg (div_nonneg zero_le_one hc.le) (norm_nonneg w)
  · have huPos : 0 < u ⬝ᵥ u := by
      obtain ⟨j, hj⟩ : ∃ j, u j ≠ 0 := Function.ne_iff.mp hu0
      refine Finset.sum_pos' (fun i _ ↦ mul_self_nonneg (u i)) ?_
      exact ⟨j, Finset.mem_univ j, mul_self_pos.mpr hj⟩
    have hNormPos : 0 < vecNorm u := Real.sqrt_pos.mpr huPos
    have hCS : (u ⬝ᵥ w) ^ 2 ≤ (u ⬝ᵥ u) * (w ⬝ᵥ w) := by
      simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u w
    have hDot : u ⬝ᵥ w ≤ vecNorm u * vecNorm w := by
      unfold vecNorm
      have h1 : u ⬝ᵥ w ≤ Real.sqrt ((u ⬝ᵥ w) ^ 2) := by
        rw [Real.sqrt_sq_eq_abs]
        exact le_abs_self _
      have h2 : Real.sqrt ((u ⬝ᵥ w) ^ 2) ≤ Real.sqrt ((u ⬝ᵥ u) * (w ⬝ᵥ w)) :=
        Real.sqrt_le_sqrt hCS
      rw [Real.sqrt_mul huPos.le] at h2
      exact h1.trans h2
    have hQuad : c * (vecNorm u * vecNorm u) ≤ vecNorm u * vecNorm w := by
      have hSq : vecNorm u * vecNorm u = u ⬝ᵥ u := Real.mul_self_sqrt huPos.le
      rw [hSq]
      have hC := hCoer u
      rw [hSu] at hC
      exact hC.trans hDot
    have hDiv : c * vecNorm u ≤ vecNorm w := by
      nlinarith
    rw [one_div_mul_eq_div, le_div_iff₀ hc]
    linarith

private lemma sink_norm {streams : ℕ} (iters : ℕ) (floor cap : ℝ) (M : Square streams)
    (hFloor : 0 ≤ floor) (hCap : 0 ≤ cap) (hNonneg : ∀ r c, 0 ≤ M r c)
    (hRes : residual (sinkhorn iters floor M) ≤ cap) (v : Fin streams → ℝ) :
    vecNorm (sinkhorn iters floor M *ᵥ v) ≤ (1 + cap) * vecNorm v := by
  have hEn := Residual.sinkhornEnergy iters floor M hFloor hNonneg v
  have hDotL : (sinkhorn iters floor M *ᵥ v) ⬝ᵥ (sinkhorn iters floor M *ᵥ v) =
      ∑ row, (sinkhorn iters floor M *ᵥ v) row ^ 2 := by
    simp [dotProduct, sq]
  have hDotR : v ⬝ᵥ v = ∑ col, v col ^ 2 := by
    simp [dotProduct, sq]
  have hResNonneg : 0 ≤ residual (sinkhorn iters floor M) := Residual.nonnegative _
  have hSq : (1 + residual (sinkhorn iters floor M)) ^ 2 ≤ (1 + cap) ^ 2 := by nlinarith
  have hBound : (sinkhorn iters floor M *ᵥ v) ⬝ᵥ (sinkhorn iters floor M *ᵥ v) ≤
      ((1 + cap) * vecNorm v) ^ 2 := by
    rw [hDotL]
    have h1 : ∑ row, (sinkhorn iters floor M *ᵥ v) row ^ 2 ≤ (1 + cap) ^ 2 * (v ⬝ᵥ v) := by
      rw [hDotR]
      exact hEn.trans (mul_le_mul_of_nonneg_right hSq (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _))
    have h2 : ((1 + cap) * vecNorm v) ^ 2 = (1 + cap) ^ 2 * (v ⬝ᵥ v) := by
      unfold vecNorm
      rw [mul_pow, Real.sq_sqrt (dot_nonneg v)]
    linarith
  calc
    vecNorm (sinkhorn iters floor M *ᵥ v)
        ≤ Real.sqrt (((1 + cap) * vecNorm v) ^ 2) := Real.sqrt_le_sqrt hBound
    _ = (1 + cap) * vecNorm v :=
        Real.sqrt_sq (mul_nonneg (by linarith) (norm_nonneg v))

private lemma trace_alg {u : DriftPub}
    {o : Oracle Unit (Option (Fin u.depth)) (Option (DriftReply u))}
    (inst : DriftInst u)
    (hAns : ∀ t s q, o.answer t s q = q.map fun ℓ ↦
      { layer := ℓ
        staleG := inst.staleG ℓ
        staleY := inst.staleG ℓ * (inst.staleW ℓ)ᵀ
        freshX := inst.probe ℓ t
        freshZ := inst.currW ℓ * inst.probe ℓ t }) :
    ∀ (T : ℕ) (i : Fin T),
      trace o () (driftAlg u) T i = (driftQuery u i.val).map fun ℓ ↦
        { layer := ℓ
          staleG := inst.staleG ℓ
          staleY := inst.staleG ℓ * (inst.staleW ℓ)ᵀ
          freshX := inst.probe ℓ i.val
          freshZ := inst.currW ℓ * inst.probe ℓ i.val }
  | 0, i => Fin.elim0 i
  | T + 1, i => by
      by_cases hi : i.val < T
      · have hPref := trace_prefix o () (driftAlg u) T ⟨i.val, hi⟩
        have hEq : (⟨i.val, Nat.lt_succ_of_lt hi⟩ : Fin (T + 1)) = i := Fin.ext rfl
        rw [← hEq, hPref]
        exact trace_alg inst hAns T ⟨i.val, hi⟩
      · have hLast : i.val = T := by omega
        have hEq : (⟨T, Nat.lt_succ_self T⟩ : Fin (T + 1)) = i := Fin.ext hLast.symm
        rw [← hEq, trace_last, queryAt, hAns]
        rfl

private lemma hits_card (L K : ℕ) (hL : 0 < L) (ℓ : Fin L) :
    (Finset.univ.filter (fun i : Fin (L * K) ↦ i.val % L = ℓ.val)).card = K := by
  refine Finset.card_eq_of_equiv_fin ?_
  refine
    { toFun := fun ⟨i, _⟩ ↦
        ⟨i.val / L, Nat.div_lt_of_lt_mul i.isLt⟩
      invFun := fun j ↦
        ⟨⟨j.val * L + ℓ.val, by
            have hj : j.val + 1 ≤ K := j.isLt
            have hℓ : ℓ.val < L := ℓ.isLt
            have hMul : (j.val + 1) * L ≤ K * L := Nat.mul_le_mul_right L hj
            have hStep : j.val * L + ℓ.val < (j.val + 1) * L := by
              rw [Nat.add_mul, Nat.one_mul]
              omega
            have hComm : K * L = L * K := Nat.mul_comm K L
            omega⟩,
          by
            simp only [Finset.mem_filter, Finset.mem_univ, true_and]
            rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt ℓ.isLt]⟩
      left_inv := fun ⟨i, hi⟩ ↦ by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
        apply Subtype.ext
        apply Fin.ext
        have hEq := Nat.div_add_mod i.val L
        rw [hi, Nat.mul_comm] at hEq
        exact hEq
      right_inv := fun j ↦ by
        apply Fin.ext
        simp only
        rw [Nat.mul_comm j.val L, Nat.mul_add_div hL, Nat.div_eq_of_lt ℓ.isLt, Nat.add_zero] }

/-- Certified multi-step drifting-operator `0-W^T` pullback upper bound over an `L`-layer
Sinkhorn-doubly-stochastic residual graph, achieving total relative pullback error `≤ ε`,
multiplicative Sinkhorn ratio stability, and source RMS-state sensitivity in
`driftBudget p = depth · ⌈(c e^c (ρ gCap drift + λ wCap)) / (μ ε)⌉` forward-pair queries. -/
theorem driftUpper : UpperBound driftSpec driftBudget := by
  refine ⟨driftAlg, fun p hVal inst o hAdm ↦ ?_⟩
  dsimp only [driftSpec, driftBudget] at p hVal inst o hAdm ⊢
  rcases hVal with ⟨hDep, hStr, hWid, hFloor, hFac, hBr, hRho, hRidge, hDrift, hGcap, hWcap,
    hMu, hEps, hEpsCap⟩
  rcases hAdm with ⟨hSinkPos, hSinkRat, hSinkRes, hStalePsd, hDriftBnd, hWcapBnd, hProbeMu, hAns⟩
  set K : ℕ := Nat.ceil ((p.branch * Real.exp p.branch *
    (p.rho * p.gCap * p.drift + p.ridge * p.wCap)) / (p.mu * p.eps))
  set T : ℕ := p.depth * K
  have hNumPos : 0 < p.rho * p.gCap * p.drift + p.ridge * p.wCap := by
    have h1 : 0 ≤ p.rho * p.gCap * p.drift := mul_nonneg (mul_nonneg hRho hGcap) hDrift
    have h2 : 0 < p.ridge * p.wCap := mul_pos hRidge hWcap
    linarith
  have hKpos : 0 < K := by
    refine Nat.ceil_pos.mpr ?_
    have hExp : 0 < Real.exp p.branch := Real.exp_pos p.branch
    positivity
  have hKge : (p.branch * Real.exp p.branch *
      (p.rho * p.gCap * p.drift + p.ridge * p.wCap)) / (p.mu * p.eps) ≤ (K : ℝ) :=
    Nat.le_ceil _
  set hist := trace o () (driftAlg p) T
  have hHist : ∀ i : Fin T,
      hist i = some
        { layer := ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩
          staleG := inst.staleG ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩
          staleY := inst.staleG ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩ *
            (inst.staleW ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩)ᵀ
          freshX := inst.probe ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩ i.val
          freshZ := inst.currW ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩ *
            inst.probe ⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩ i.val } := by
    intro i
    have hT := trace_alg inst hAns T i
    simpa only [hist, driftQuery, hDep, ↓reduceDIte, Option.map_some] using hT
  set epsLay : ℝ := p.eps / (p.branch * Real.exp p.branch)
  have hExpPos : 0 < Real.exp p.branch := Real.exp_pos p.branch
  have hEpsLayPos : 0 < epsLay := by positivity
  have hEpsLayLe1 : epsLay ≤ 1 := (div_le_one (by positivity)).mpr hEpsCap
  have hLayerErr : ∀ (ℓ : Fin p.depth) (v : Fin p.streams → ℝ),
      vecNorm ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ v) ≤ epsLay * vecNorm v := by
    intro ℓ v
    set hits := layerHits p hist ℓ
    have hHitsEq : hits = Finset.univ.filter (fun i : Fin T ↦ i.val % p.depth = ℓ.val) := by
      ext i
      simp only [hits, layerHits, Finset.mem_filter, Finset.mem_univ, true_and, hHist i]
      exact ⟨fun h ↦ congrArg Fin.val h, fun h ↦ Fin.ext h⟩
    have hCard : hits.card = K := by
      rw [hHitsEq]
      exact hits_card p.depth K hDep ℓ
    have hNon : hits.Nonempty := Finset.card_pos.mp (hCard.symm ▸ hKpos)
    have hMemLayer : ∀ i ∈ hits, (⟨i.val % p.depth, Nat.mod_lt i.val hDep⟩ : Fin p.depth) = ℓ := by
      intro i hi
      rw [hHitsEq, Finset.mem_filter] at hi
      exact Fin.ext hi.2
    have hHitAt : ∀ i ∈ hits,
        hist i = some
          { layer := ℓ
            staleG := inst.staleG ℓ
            staleY := inst.staleG ℓ * (inst.staleW ℓ)ᵀ
            freshX := inst.probe ℓ i.val
            freshZ := inst.currW ℓ * inst.probe ℓ i.val } := by
      intro i hi
      have hL := hMemLayer i hi
      simpa only [hL] using hHist i
    set G1 : Matrix (Fin p.streams) (Fin p.streams) ℝ :=
      ∑ i ∈ hits, inst.probe ℓ i.val * (inst.probe ℓ i.val)ᵀ
    set S : Matrix (Fin p.streams) (Fin p.streams) ℝ :=
      p.rho • inst.staleG ℓ + G1 + p.ridge • (1 : Matrix (Fin p.streams) (Fin p.streams) ℝ)
    have hOutEq : run o () (driftAlg p) T ℓ =
        S⁻¹ * (p.rho • (inst.staleG ℓ * (inst.staleW ℓ)ᵀ) + G1 * (inst.currW ℓ)ᵀ) := by
      change driftOut p T hist ℓ = _
      simp only [driftOut, show layerHits p hist ℓ = hits from rfl, hNon, ↓reduceDIte]
      have hMin := hHitAt (hits.min' hNon) (Finset.min'_mem hits hNon)
      have hG1eq : (∑ i ∈ hits, match hist i with
          | some r => r.freshX * r.freshXᵀ
          | none => 0) = G1 := by
        refine Finset.sum_congr rfl fun i hi ↦ ?_
        rw [hHitAt i hi]
      have hY1eq : (∑ i ∈ hits, match hist i with
          | some r => r.freshX * r.freshZᵀ
          | none => 0) = G1 * (inst.currW ℓ)ᵀ := by
        rw [show G1 * (inst.currW ℓ)ᵀ =
            ∑ i ∈ hits, (inst.probe ℓ i.val * (inst.probe ℓ i.val)ᵀ) * (inst.currW ℓ)ᵀ from
          Finset.sum_mul _ _ _]
        refine Finset.sum_congr rfl fun i hi ↦ ?_
        rw [hHitAt i hi]
        dsimp only
        rw [Matrix.transpose_mul, Matrix.mul_assoc]
      rw [hMin, hG1eq, hY1eq]
    have hSymG0 : (inst.staleG ℓ)ᵀ = inst.staleG ℓ := by
      simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
        (hStalePsd ℓ).isHermitian
    have hSymG1 : G1ᵀ = G1 := by
      dsimp only [G1]
      rw [Matrix.transpose_sum]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    have hSymS : Sᵀ = S := by
      simp only [S, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one,
        hSymG0, hSymG1]
    set cCoer : ℝ := (K : ℝ) * p.mu + p.ridge
    have hcPos : 0 < cCoer := by positivity
    have hCoer : ∀ u : Fin p.streams → ℝ, cCoer * (u ⬝ᵥ u) ≤ u ⬝ᵥ (S *ᵥ u) := by
      intro u
      have hG0q : 0 ≤ u ⬝ᵥ (inst.staleG ℓ *ᵥ u) := by
        simpa using (Matrix.posSemidef_iff_dotProduct_mulVec.mp (hStalePsd ℓ)).2 u
      have hG1q : (K : ℝ) * p.mu * (u ⬝ᵥ u) ≤ u ⬝ᵥ (G1 *ᵥ u) := by
        have hSumMul : u ⬝ᵥ (G1 *ᵥ u) =
            ∑ i ∈ hits, u ⬝ᵥ ((inst.probe ℓ i.val * (inst.probe ℓ i.val)ᵀ) *ᵥ u) := by
          dsimp only [G1]
          rw [Matrix.sum_mulVec, dotProduct_sum]
        rw [hSumMul]
        calc
          (K : ℝ) * p.mu * (u ⬝ᵥ u) = ∑ _i ∈ hits, p.mu * (u ⬝ᵥ u) := by
            simp [Finset.sum_const, nsmul_eq_mul, hCard, mul_assoc]
          _ ≤ ∑ i ∈ hits, u ⬝ᵥ ((inst.probe ℓ i.val * (inst.probe ℓ i.val)ᵀ) *ᵥ u) :=
            Finset.sum_le_sum fun i _ ↦ hProbeMu ℓ i.val u
      have hExpS : u ⬝ᵥ (S *ᵥ u) = p.rho * (u ⬝ᵥ (inst.staleG ℓ *ᵥ u)) +
          u ⬝ᵥ (G1 *ᵥ u) + p.ridge * (u ⬝ᵥ u) := by
        simp only [S, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_add,
          dotProduct_smul, smul_eq_mul]
      rw [hExpS]
      have hRhoTerm : 0 ≤ p.rho * (u ⬝ᵥ (inst.staleG ℓ *ᵥ u)) := mul_nonneg hRho hG0q
      dsimp only [cCoer]
      nlinarith
    have ⟨hSinv, hInvNorm⟩ := norm_inv hcPos hSymS hCoer
    have hDiffEq : run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ =
        S⁻¹ * (p.rho • (inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) -
          p.ridge • (inst.currW ℓ)ᵀ) := by
      rw [hOutEq]
      by_cases hRho0 : p.rho = 0
      · let Xall : Matrix (Fin p.streams) ({ i : Fin T // i ∈ hits } × Fin p.batch) ℝ :=
          fun r c ↦ inst.probe ℓ c.1.val.val r c.2
        have hXgram : Xall * Xallᵀ = G1 := by
          ext r1 r2
          rw [Matrix.mul_apply, Fintype.sum_prod_type]
          simp only [Matrix.transpose_apply, Xall, G1, Matrix.sum_apply, Matrix.mul_apply]
          exact Finset.sum_coe_sort hits fun i ↦
            ∑ j : Fin p.batch, inst.probe ℓ i.val r1 j * inst.probe ℓ i.val r2 j
        have hSinv0 : S⁻¹ * (Xall * Xallᵀ +
            p.ridge • (1 : Matrix (Fin p.streams) (Fin p.streams) ℝ)) = 1 := by
          simpa only [S, hRho0, zero_smul, zero_add, hXgram] using hSinv
        have hRidgeId := BayesOp.op_ridge (inst.currW ℓ) Xall S⁻¹ p.ridge hSinv0
        have hYeq : Xall * (inst.currW ℓ * Xall)ᵀ = G1 * (inst.currW ℓ)ᵀ := by
          rw [Matrix.transpose_mul, ← Matrix.mul_assoc, hXgram]
        rw [hYeq] at hRidgeId
        simpa only [hRho0, zero_smul, zero_add, zero_sub, Matrix.mul_neg, Matrix.mul_smul]
          using hRidgeId
      · exact BayesOp.op_drift (inst.staleW ℓ) (inst.currW ℓ) (inst.staleG ℓ) G1 S⁻¹
          p.rho p.ridge hSinv
    have hVecErr : vecNorm ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ v) ≤
        ((p.rho * p.gCap * p.drift + p.ridge * p.wCap) / cCoer) * vecNorm v := by
      rw [hDiffEq, ← Matrix.mulVec_mulVec]
      have h1 := hInvNorm ((p.rho • (inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) -
          p.ridge • (inst.currW ℓ)ᵀ) *ᵥ v)
      have h2 : vecNorm ((p.rho • (inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) -
            p.ridge • (inst.currW ℓ)ᵀ) *ᵥ v) ≤
          (p.rho * p.gCap * p.drift + p.ridge * p.wCap) * vecNorm v := by
        rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec]
        have hTri := norm_sub
          (p.rho • ((inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) *ᵥ v))
          (p.ridge • ((inst.currW ℓ)ᵀ *ᵥ v))
        rw [norm_smul, norm_smul, abs_of_nonneg hRho, abs_of_pos hRidge] at hTri
        have hA := mul_le_mul_of_nonneg_left (hDriftBnd ℓ v) hRho
        have hB := mul_le_mul_of_nonneg_left (hWcapBnd ℓ v) hRidge.le
        linarith
      calc
        vecNorm (S⁻¹ *ᵥ ((p.rho • (inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) -
              p.ridge • (inst.currW ℓ)ᵀ) *ᵥ v))
            ≤ (1 / cCoer) * vecNorm ((p.rho • (inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) -
                p.ridge • (inst.currW ℓ)ᵀ) *ᵥ v) := h1
        _ ≤ (1 / cCoer) * ((p.rho * p.gCap * p.drift + p.ridge * p.wCap) * vecNorm v) :=
            mul_le_mul_of_nonneg_left h2 (by positivity)
        _ = ((p.rho * p.gCap * p.drift + p.ridge * p.wCap) / cCoer) * vecNorm v := by ring
    have hRatioLe : (p.rho * p.gCap * p.drift + p.ridge * p.wCap) / cCoer ≤ epsLay := by
      have hMul1 : (p.branch * Real.exp p.branch *
          (p.rho * p.gCap * p.drift + p.ridge * p.wCap)) / p.eps ≤ (K : ℝ) * p.mu := by
        have h1 := (div_le_iff₀ (mul_pos hMu hEps)).mp hKge
        rw [div_le_iff₀ hEps]
        linarith
      have hMul2 : (p.rho * p.gCap * p.drift + p.ridge * p.wCap) ≤ epsLay * ((K : ℝ) * p.mu) := by
        dsimp only [epsLay]
        have hDiv := (div_le_iff₀ hEps).mp hMul1
        have hDenPos : 0 < p.branch * Real.exp p.branch := by positivity
        rw [div_mul_eq_mul_div, le_div_iff₀ hDenPos]
        linarith
      have hMul3 : (p.rho * p.gCap * p.drift + p.ridge * p.wCap) ≤ epsLay * cCoer := by
        dsimp only [cCoer]
        have hExtra : 0 ≤ epsLay * p.ridge := mul_nonneg hEpsLayPos.le hRidge.le
        linarith
      exact (div_le_iff₀ hcPos).mpr hMul3
    exact hVecErr.trans (mul_le_mul_of_nonneg_right hRatioLe (norm_nonneg v))
  refine ⟨?_, ?_, ?_⟩
  · intro v
    set A := layerOp p inst (fun ℓ ↦ (inst.currW ℓ)ᵀ)
    set B := layerOp p inst (run o () (driftAlg p) T)
    have hLpos : (0 : ℝ) < (p.depth : ℝ) := Nat.cast_pos.mpr hDep
    have hβPos : 0 < branchScale p := by unfold branchScale; positivity
    have hβW : branchScale p * p.wCap ≤ p.branch / (3 * (p.depth : ℝ)) := by
      unfold branchScale
      have hFrac : p.wCap / (p.wCap + 1) ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
      have hEq : p.branch / (3 * (p.depth : ℝ) * (p.wCap + 1)) * p.wCap =
          (p.branch / (3 * (p.depth : ℝ))) * (p.wCap / (p.wCap + 1)) := by
        have hW1 : (p.wCap + 1 : ℝ) ≠ 0 := by linarith
        field_simp [hLpos.ne', hW1]
      rw [hEq]
      nlinarith [div_pos hBr (mul_pos (by norm_num : (0 : ℝ) < 3) hLpos)]
    have hβ1 : branchScale p ≤ p.branch / (3 * (p.depth : ℝ)) := by
      unfold branchScale
      have hDen : 3 * (p.depth : ℝ) ≤ 3 * (p.depth : ℝ) * (p.wCap + 1) := by nlinarith
      exact div_le_div_of_nonneg_left hBr.le (by positivity) hDen
    have hA : ∀ ℓ w, vecNorm (A ℓ *ᵥ w) ≤ (1 + p.branch / (p.depth : ℝ)) * vecNorm w := by
      intro ℓ w
      dsimp only [A, layerOp]
      rw [Matrix.add_mulVec, Matrix.smul_mulVec]
      have hTri := norm_add (sinkhorn p.iters p.floor (inst.sink ℓ) *ᵥ w)
        (branchScale p • ((inst.currW ℓ)ᵀ *ᵥ w))
      have hS := sink_norm p.iters p.floor (p.branch / (3 * (p.depth : ℝ))) (inst.sink ℓ)
        hFloor.le (by positivity) (hSinkPos ℓ) (hSinkRes ℓ) w
      rw [norm_smul, abs_of_pos hβPos] at hTri
      have hW := mul_le_mul_of_nonneg_left (hWcapBnd ℓ w) hβPos.le
      have hW2 : branchScale p * (p.wCap * vecNorm w) ≤
          (p.branch / (3 * (p.depth : ℝ))) * vecNorm w := by
        rw [← mul_assoc]
        exact mul_le_mul_of_nonneg_right hβW (norm_nonneg w)
      have hComb : (1 + p.branch / (3 * (p.depth : ℝ))) * vecNorm w +
          (p.branch / (3 * (p.depth : ℝ))) * vecNorm w ≤
          (1 + p.branch / (p.depth : ℝ)) * vecNorm w := by
        have hStep : p.branch / (3 * (p.depth : ℝ)) + p.branch / (3 * (p.depth : ℝ)) ≤
            p.branch / (p.depth : ℝ) := by
          have hPos : 0 ≤ p.branch / (3 * (p.depth : ℝ)) := by positivity
          have h3 : p.branch / (p.depth : ℝ) = 3 * (p.branch / (3 * (p.depth : ℝ))) := by
            field_simp [hLpos.ne']
          linarith only [hPos, h3]
        rw [← add_mul, add_assoc]
        exact mul_le_mul_of_nonneg_right (add_le_add_right hStep 1) (norm_nonneg w)
      linarith
    have hDiff : ∀ ℓ w, vecNorm ((A ℓ - B ℓ) *ᵥ w) ≤
        (p.branch * epsLay / (p.depth : ℝ)) * vecNorm w := by
      intro ℓ w
      have hSubEq : A ℓ - B ℓ =
          -(branchScale p • (run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ)) := by
        dsimp only [A, B, layerOp]
        rw [smul_sub]
        abel
      rw [hSubEq, Matrix.neg_mulVec, norm_neg, Matrix.smul_mulVec, norm_smul, abs_of_pos hβPos]
      have hE := mul_le_mul_of_nonneg_left (hLayerErr ℓ w) hβPos.le
      have hCoeff : branchScale p * epsLay ≤ p.branch * epsLay / (p.depth : ℝ) := by
        have h1 : branchScale p * epsLay ≤ (p.branch / (3 * (p.depth : ℝ))) * epsLay :=
          mul_le_mul_of_nonneg_right hβ1 hEpsLayPos.le
        have h2 : (p.branch / (3 * (p.depth : ℝ))) * epsLay ≤
            (p.branch / (p.depth : ℝ)) * epsLay := by
          have hFrac : p.branch / (3 * (p.depth : ℝ)) ≤ p.branch / (p.depth : ℝ) :=
            div_le_div_of_nonneg_left hBr.le hLpos (by linarith)
          exact mul_le_mul_of_nonneg_right hFrac hEpsLayPos.le
        have hEq : (p.branch / (p.depth : ℝ)) * epsLay = p.branch * epsLay / (p.depth : ℝ) := by
          ring
        linarith
      calc
        branchScale p * vecNorm ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ w)
            ≤ branchScale p * (epsLay * vecNorm w) := hE
        _ = (branchScale p * epsLay) * vecNorm w := by ring
        _ ≤ (p.branch * epsLay / (p.depth : ℝ)) * vecNorm w :=
            mul_le_mul_of_nonneg_right hCoeff (norm_nonneg w)
    have hB : ∀ ℓ w, vecNorm (B ℓ *ᵥ w) ≤ (1 + p.branch / (p.depth : ℝ)) * vecNorm w := by
      intro ℓ w
      have hSplit : B ℓ *ᵥ w = A ℓ *ᵥ w +
          branchScale p • ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ w) := by
        dsimp only [A, B, layerOp]
        rw [Matrix.add_mulVec, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec,
          Matrix.sub_mulVec, smul_sub]
        abel
      rw [hSplit]
      have hTri := norm_add (A ℓ *ᵥ w)
        (branchScale p • ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ w))
      rw [norm_smul, abs_of_pos hβPos] at hTri
      have hA1 : vecNorm (A ℓ *ᵥ w) ≤ (1 + 2 * (p.branch / (3 * (p.depth : ℝ)))) * vecNorm w := by
        dsimp only [A, layerOp]
        rw [Matrix.add_mulVec, Matrix.smul_mulVec]
        have hT := norm_add (sinkhorn p.iters p.floor (inst.sink ℓ) *ᵥ w)
          (branchScale p • ((inst.currW ℓ)ᵀ *ᵥ w))
        have hS := sink_norm p.iters p.floor (p.branch / (3 * (p.depth : ℝ))) (inst.sink ℓ)
          hFloor.le (by positivity) (hSinkPos ℓ) (hSinkRes ℓ) w
        rw [norm_smul, abs_of_pos hβPos] at hT
        have hW := mul_le_mul_of_nonneg_left (hWcapBnd ℓ w) hβPos.le
        have hW2 : branchScale p * (p.wCap * vecNorm w) ≤
            (p.branch / (3 * (p.depth : ℝ))) * vecNorm w := by
          rw [← mul_assoc]
          exact mul_le_mul_of_nonneg_right hβW (norm_nonneg w)
        linarith
      have hErr2 : branchScale p * vecNorm ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ w) ≤
          (p.branch / (3 * (p.depth : ℝ))) * vecNorm w := by
        have hE := mul_le_mul_of_nonneg_left (hLayerErr ℓ w) hβPos.le
        have hC : branchScale p * epsLay ≤ p.branch / (3 * (p.depth : ℝ)) := by
          have : branchScale p * epsLay ≤ branchScale p * 1 :=
            mul_le_mul_of_nonneg_left hEpsLayLe1 hβPos.le
          linarith
        calc
          branchScale p * vecNorm ((run o () (driftAlg p) T ℓ - (inst.currW ℓ)ᵀ) *ᵥ w)
              ≤ (branchScale p * epsLay) * vecNorm w := by linarith
          _ ≤ (p.branch / (3 * (p.depth : ℝ))) * vecNorm w :=
              mul_le_mul_of_nonneg_right hC (norm_nonneg w)
      have hSum : (1 + 2 * (p.branch / (3 * (p.depth : ℝ)))) * vecNorm w +
          (p.branch / (3 * (p.depth : ℝ))) * vecNorm w =
          (1 + p.branch / (p.depth : ℝ)) * vecNorm w := by
        have h3 : 3 * (p.branch / (3 * (p.depth : ℝ))) = p.branch / (p.depth : ℝ) := by
          field_simp [hLpos.ne']
        calc
          (1 + 2 * (p.branch / (3 * (p.depth : ℝ)))) * vecNorm w +
              (p.branch / (3 * (p.depth : ℝ))) * vecNorm w
              = (1 + 3 * (p.branch / (3 * (p.depth : ℝ)))) * vecNorm w := by ring
          _ = (1 + p.branch / (p.depth : ℝ)) * vecNorm w := by rw [h3]
      linarith
    have hRes := BayesOp.res_bound p.depth hDep A B p.branch epsLay hBr.le hEpsLayPos.le
      hA hB hDiff v
    have hCancel : p.branch * epsLay * Real.exp p.branch = p.eps := by
      dsimp only [epsLay]
      field_simp [hBr.ne', hExpPos.ne']
    simpa only [vecNorm, hCancel] using hRes
  · intro ℓ
    exact SinkhornRatio.sinkhornRatio p.iters p.floor p.factor (inst.sink ℓ) (inst.sinkAlt ℓ)
      hFloor hFac (hSinkRat ℓ)
  · intro ℓ
    exact NormSensitivity.stateBound hStr hWid (inst.stateA ℓ) (inst.stateB ℓ)

end

end BauxResearch.Bench.Theorems.KaczDrift
