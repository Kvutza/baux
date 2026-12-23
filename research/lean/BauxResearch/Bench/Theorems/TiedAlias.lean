module

public import BauxResearch.Bench.Setups.TiedAlias
import Mathlib.Tactic
import Mathlib.Topology.Order.IntermediateValue

/-!
# Benchmark Theorems: Coupled Nonconvex Tied-Embedding Alias-Pullback LMO (`TiedAlias`)

Certifies the exact AF-Muon (`[LHZ+26]`, `arXiv:2610.01395`) alias-pullback LMO existence,
optimality, Zipfian scale invariance, coupled nonconvex single-point stationarity upper bounds,
strict `min(c², d)×` speedup over SCION Sign, and information-theoretic query floor on `tiedSpec`:

1. **Unconditional Alias-Pullback LMO Existence & Geometry (`tau_exists`, `tiedLmo`,
   `tied_feas`, `tied_opt`, `tied_zero`, `tied_papr`, `tied_align`,
   `tied_scale`):**
   Proves existence of the exact multiplier `τ ≥ 0` via Mathlib's `intermediate_value_Icc` (handling
   both sparse `c² |supp(b)| ≤ d` and dense `d < c² |supp(b)|` supports without any unproved
   saturation assumption), defines `tiedLmo cap b` via `Classical.choose`, and proves unconditional
   feasibility, global KKT optimality, zero-row preservation, PAPR bound `≤ c²`, alignment
   `min(c, √d) ‖b‖ ≤ ⟨b, tiedLmo c b⟩`, and exact Zipfian row-scale invariance.
2. **Causal Single-Point Alias-Pullback Optimizer (`tiedAlg`, `signAlg`):**
   Literally calls `tiedLmo pub.cap` (and `tiedLmo 1` for the Sign baseline) at every step with
   zero second-moment state and returns the single queried table `E_{t_best}` minimizing observed
   coupled row-`ℓ₂` gradient norm `gradSum (hist t)` over `Fin T`.
3. **Coupled Nonconvex Upper Bounds & `9×` Interior Speedup (`tiedUpper`, `signUpper`,
   `tied_sign`, `tied_beats`):**
   Proves `UpperBound tiedSpec tiedBudget`, `UpperBound tiedSpec signBudget`, pointwise dominance
   `tiedBudget p ≤ signBudget p`, and concrete `c = 3, d = 16` witness `tiedBudget = 32 < 288 =
   signBudget` (exact `9×` speedup).
4. **Information-Theoretic Query Floor (`tiedLower`):**
   Constructs sparse-row coupled quadratics proving `LowerBound tiedSpec tiedFloor`.
-/

namespace BauxResearch.Bench.TiedAlias

open BauxResearch.Bench
open scoped BigOperators

@[expose] public section

noncomputable section

/-! ### 1. Exact Alias-Pullback LMO Existence (via IVT) & Geometry -/

/-- Entrywise cap feasibility of `clipVec`: for `cap ≥ 1` and `tau ≥ 0`, every coordinate satisfies
`|clipVec cap tau b j| ≤ cap`. -/
theorem clip_inf {d : ℕ} {cap tau : ℝ} (hCap : 1 ≤ cap) (hTau : 0 ≤ tau)
    (b : EuclideanSpace ℝ (Fin d)) (j : Fin d) :
    |clipVec cap tau b j| ≤ cap := by
  have hCap0 : 0 ≤ cap := by linarith
  simp only [clipVec, PiLp.toLp_apply]
  split_ifs with hPos hNeg
  · have hMin0 : 0 ≤ min cap (tau * b j) := le_min hCap0 (mul_nonneg hTau hPos.le)
    rw [abs_of_nonneg hMin0]
    exact min_le_left _ _
  · have hNeg0 : 0 ≤ -b j := by linarith
    have hMin0 : 0 ≤ min cap (tau * (-b j)) := le_min hCap0 (mul_nonneg hTau hNeg0)
    rw [abs_neg, abs_of_nonneg hMin0]
    exact min_le_left _ _
  · simp [hCap0]

/-- Exact Zipfian row-scale invariance of `clipVec`: for any `freq > 0`, scaling `b` by `freq`
and dividing `tau` by `freq` leaves `clipVec` unchanged. -/
theorem clip_scale {d : ℕ} (cap tau : ℝ) {freq : ℝ} (hFreq : 0 < freq)
    (b : EuclideanSpace ℝ (Fin d)) :
    clipVec cap (tau / freq) (freq • b) = clipVec cap tau b := by
  ext j
  simp only [clipVec, PiLp.toLp_apply, PiLp.smul_apply, smul_eq_mul]
  have hPosIff : 0 < freq * b j ↔ 0 < b j := mul_pos_iff_of_pos_left hFreq
  have hNegIff : freq * b j < 0 ↔ b j < 0 :=
    ⟨fun h ↦ by nlinarith, fun h ↦ mul_neg_of_pos_of_neg hFreq h⟩
  have hMul : tau / freq * (freq * b j) = tau * b j := by
    field_simp [hFreq.ne']
  have hNegMul : tau / freq * -(freq * b j) = tau * -b j := by
    field_simp [hFreq.ne']
  simp only [hPosIff, hNegIff, hMul, hNegMul]

/-- Exact KKT global optimality of `clipVec cap tau b` on the saturated row-RMS sphere: whenever
`tau > 0` and `‖clipVec cap tau b‖² = d`, `clipVec cap tau b` maximizes `⟨b, u⟩` over `rowFeas`. -/
theorem clip_opt {d : ℕ} {cap tau : ℝ} (hTau : 0 < tau)
    (b u : EuclideanSpace ℝ (Fin d))
    (hSat : ‖clipVec cap tau b‖ ^ 2 = (d : ℝ))
    (hFeas : rowFeas cap u) :
    inner ℝ b u ≤ inner ℝ b (clipVec cap tau b) := by
  set w := clipVec cap tau b
  have hCoord : ∀ j : Fin d,
      b j * u j - b j * w j ≤ (1 / (2 * tau)) * ((u j) ^ 2 - (w j) ^ 2) := by
    intro j
    have hUcap : -cap ≤ u j ∧ u j ≤ cap := abs_le.mp (hFeas.2 j)
    have hProdNonneg : 0 ≤ (u j - w j) * (w j - tau * b j) := by
      have hw : w j =
          if 0 < b j then min cap (tau * b j)
          else if b j < 0 then -min cap (tau * (-b j))
          else 0 := by
        simp [w, clipVec]
      rw [hw]
      split_ifs with hPos hNeg
      · by_cases hLe : tau * b j ≤ cap
        · rw [min_eq_right hLe]
          simp
        · push Not at hLe
          rw [min_eq_left hLe.le]
          have h1 : u j - cap ≤ 0 := by linarith [hUcap.2]
          have h2 : cap - tau * b j ≤ 0 := by linarith
          exact mul_nonneg_of_nonpos_of_nonpos h1 h2
      · by_cases hLe : tau * (-b j) ≤ cap
        · rw [min_eq_right hLe]
          have hEq : -(tau * -b j) - tau * b j = 0 := by ring
          rw [hEq, mul_zero]
        · push Not at hLe
          rw [min_eq_left hLe.le]
          have h1 : 0 ≤ u j - -cap := by linarith [hUcap.1]
          have h2 : 0 ≤ -cap - tau * b j := by linarith
          exact mul_nonneg h1 h2
      · have hZero : b j = 0 := le_antisymm (not_lt.mp hPos) (not_lt.mp hNeg)
        simp [hZero]
    have hId :
        (u j) ^ 2 - (w j) ^ 2 - 2 * tau * (b j * u j - b j * w j) =
          (u j - w j) ^ 2 + 2 * ((u j - w j) * (w j - tau * b j)) := by
      ring
    have hGe : 2 * tau * (b j * u j - b j * w j) ≤ (u j) ^ 2 - (w j) ^ 2 := by
      nlinarith [sq_nonneg (u j - w j), hProdNonneg, hId]
    have hInv : 0 < 1 / (2 * tau) := by positivity
    have hScaled := mul_le_mul_of_nonneg_left hGe hInv.le
    have hCancel : (1 / (2 * tau)) * (2 * tau * (b j * u j - b j * w j)) =
        b j * u j - b j * w j := by
      field_simp [hTau.ne']
    linarith
  have hSum := Finset.sum_le_sum (fun j (_ : j ∈ Finset.univ) ↦ hCoord j)
  have hLhs : ∑ j : Fin d, (b j * u j - b j * w j) = inner ℝ b u - inner ℝ b w := by
    rw [Finset.sum_sub_distrib, PiLp.inner_apply, PiLp.inner_apply]
    congr 1 <;> refine Finset.sum_congr rfl fun j _ ↦ ?_ <;> simp [mul_comm]
  have hRhs :
      ∑ j : Fin d, (1 / (2 * tau)) * ((u j) ^ 2 - (w j) ^ 2) =
        (1 / (2 * tau)) * (‖u‖ ^ 2 - ‖w‖ ^ 2) := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib,
      EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
    congr 1
    congr 1 <;> refine Finset.sum_congr rfl fun j _ ↦ by simp [Real.norm_eq_abs, sq_abs]
  rw [hLhs, hRhs, hSat] at hSum
  have hDiffNonpos : ‖u‖ ^ 2 - (d : ℝ) ≤ 0 := by linarith [hFeas.1]
  have hRhsNonpos : (1 / (2 * tau)) * (‖u‖ ^ 2 - (d : ℝ)) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by positivity) hDiffNonpos
  linarith

/-- Peak-to-average power ratio (PAPR) bound on the saturated alias-pullback sphere: any `u` with
`rowFeas cap u` and `‖u‖² = d` (`0 < d`) obeys `(u j)² / (‖u‖² / d) ≤ cap²`. -/
theorem papr_bound {d : ℕ} {cap : ℝ} (hd : 0 < d) (u : EuclideanSpace ℝ (Fin d))
    (hFeas : rowFeas cap u) (hSat : ‖u‖ ^ 2 = (d : ℝ)) (j : Fin d) :
    (u j) ^ 2 / (‖u‖ ^ 2 / (d : ℝ)) ≤ cap ^ 2 := by
  have hdPos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  rw [hSat, div_self hdPos.ne', div_one, ← sq_abs]
  exact pow_le_pow_left₀ (abs_nonneg _) (hFeas.2 j) 2

/-- Aligned alias-pullback witness `u0 = (min(cap, √d) / ‖b‖) • b`: satisfies `rowFeas cap u0`,
norm `min(cap, √d)`, inner product `min(cap, √d) * ‖b‖`, and exact `freq > 0` scale invariance. -/
theorem cap_feas {d : ℕ} {cap : ℝ} (hd : 0 < d) (hCap : 1 ≤ cap)
    {b : EuclideanSpace ℝ (Fin d)} (hb : b ≠ 0) :
    let u0 := (min cap (Real.sqrt (d : ℝ)) / ‖b‖) • b
    rowFeas cap u0 ∧
      ‖u0‖ = min cap (Real.sqrt (d : ℝ)) ∧
      inner ℝ b u0 = min cap (Real.sqrt (d : ℝ)) * ‖b‖ ∧
      ∀ {freq : ℝ}, 0 < freq →
        (min cap (Real.sqrt (d : ℝ)) / ‖freq • b‖) • (freq • b) = u0 := by
  intro u0
  set cEff : ℝ := min cap (Real.sqrt (d : ℝ))
  have hdGe1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hSqrtGe1 : 1 ≤ Real.sqrt (d : ℝ) := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_le_sqrt hdGe1
  have hcNonneg : 0 ≤ cEff := by
    have h1 : 1 ≤ cEff := le_min hCap hSqrtGe1
    linarith
  have hbPos : 0 < ‖b‖ := norm_pos_iff.mpr hb
  have huNorm : ‖u0‖ = cEff := by
    simp only [u0, cEff, norm_smul, Real.norm_of_nonneg (div_nonneg hcNonneg hbPos.le)]
    exact div_mul_cancel₀ _ hbPos.ne'
  have hFeasNorm : ‖u0‖ ^ 2 ≤ (d : ℝ) := by
    rw [huNorm]
    calc
      cEff ^ 2 ≤ (Real.sqrt (d : ℝ)) ^ 2 :=
        pow_le_pow_left₀ hcNonneg (min_le_right _ _) 2
      _ = (d : ℝ) := Real.sq_sqrt (by linarith)
  have hFeasInf : ∀ j : Fin d, |u0 j| ≤ cap := by
    intro j
    have hCoordLe : |b j| ≤ ‖b‖ := by
      simpa [Real.norm_eq_abs] using PiLp.norm_apply_le b j
    have hAbs : |u0 j| = (cEff / ‖b‖) * |b j| := by
      simp only [u0, cEff, PiLp.smul_apply, smul_eq_mul, abs_mul,
        abs_of_nonneg (div_nonneg hcNonneg hbPos.le)]
    rw [hAbs]
    calc
      (cEff / ‖b‖) * |b j| ≤ (cEff / ‖b‖) * ‖b‖ :=
        mul_le_mul_of_nonneg_left hCoordLe (div_nonneg hcNonneg hbPos.le)
      _ = cEff := div_mul_cancel₀ _ hbPos.ne'
      _ ≤ cap := min_le_left _ _
  have hInner : inner ℝ b u0 = cEff * ‖b‖ := by
    simp only [u0, cEff, inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp [hbPos.ne']
  have hScale : ∀ {freq : ℝ}, 0 < freq →
      (cEff / ‖freq • b‖) • (freq • b) = u0 := by
    intro freq hFreq
    rw [norm_smul, Real.norm_of_nonneg hFreq.le, smul_smul]
    simp only [u0, cEff]
    congr 1
    field_simp [hFreq.ne', hbPos.ne']
  exact ⟨⟨hFeasNorm, hFeasInf⟩, huNorm, hInner, hScale⟩

/-- Unconditional existence of an exact AF-Muon clipped-row LMO multiplier `τ ≥ 0` for every
`b : EuclideanSpace ℝ (Fin d)` and `cap ≥ 1`, proved via `intermediate_value_Icc` (dense support)
and direct sign saturation (sparse support or `b = 0`). No unproved saturation assumption. -/
theorem tau_exists {d : ℕ} {cap : ℝ} (hCap : 1 ≤ cap) (b : EuclideanSpace ℝ (Fin d)) :
    ∃ tau : ℝ, 0 ≤ tau ∧
      rowFeas cap (clipVec cap tau b) ∧
      ∀ u : EuclideanSpace ℝ (Fin d), rowFeas cap u →
        inner ℝ b u ≤ inner ℝ b (clipVec cap tau b) := by
  have hCap0 : 0 ≤ cap := by linarith
  set supp : Finset (Fin d) := Finset.univ.filter (fun j : Fin d ↦ b j ≠ 0)
  by_cases hSupp : supp.Nonempty
  · set tauMax : ℝ := supp.sup' hSupp (fun j ↦ cap / |b j|)
    have hTauMaxPos : 0 < tauMax := by
      rcases hSupp with ⟨j0, hj0⟩
      have hbj0 : b j0 ≠ 0 := (Finset.mem_filter.mp hj0).2
      have hPos : 0 < cap / |b j0| := div_pos (by linarith) (abs_pos.mpr hbj0)
      exact lt_of_lt_of_le hPos (Finset.le_sup' (fun j ↦ cap / |b j|) hj0)
    have hSatCoord : ∀ j : Fin d, b j ≠ 0 → cap ≤ tauMax * |b j| := by
      intro j hj
      have hMem : j ∈ supp := Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩
      have hLe : cap / |b j| ≤ tauMax := Finset.le_sup' (fun i ↦ cap / |b i|) hMem
      exact (div_le_iff₀ (abs_pos.mpr hj)).mp hLe
    by_cases hSparse : ‖clipVec cap tauMax b‖ ^ 2 ≤ (d : ℝ)
    · refine ⟨tauMax, hTauMaxPos.le, ⟨hSparse, clip_inf hCap hTauMaxPos.le b⟩, ?_⟩
      intro u hFeas
      rw [PiLp.inner_apply, PiLp.inner_apply]
      refine Finset.sum_le_sum fun j _ ↦ ?_
      have hUcap : -cap ≤ u j ∧ u j ≤ cap := abs_le.mp (hFeas.2 j)
      simp only [clipVec, PiLp.toLp_apply, RCLike.inner_apply, conj_trivial]
      split_ifs with hPos hNeg
      · have hGe : cap ≤ tauMax * b j := by
          simpa [abs_of_pos hPos] using hSatCoord j hPos.ne'
        rw [min_eq_left hGe]
        nlinarith [hUcap.2]
      · have hGe : cap ≤ tauMax * (-b j) := by
          simpa [abs_of_neg hNeg] using hSatCoord j hNeg.ne
        rw [min_eq_left hGe]
        nlinarith [hUcap.1]
      · have hZero : b j = 0 := le_antisymm (not_lt.mp hPos) (not_lt.mp hNeg)
        simp [hZero]
    · push Not at hSparse
      let phi : ℝ → ℝ := fun tau ↦ ‖clipVec cap tau b‖ ^ 2
      have hPhiEq : ∀ tau : ℝ, phi tau = ∑ j : Fin d, (clipVec cap tau b j) ^ 2 := by
        intro tau
        simp only [phi, EuclideanSpace.norm_sq_eq]
        refine Finset.sum_congr rfl fun j _ ↦ by simp [Real.norm_eq_abs, sq_abs]
      have hCont : Continuous phi := by
        have hFunEq : phi = fun tau ↦ ∑ j : Fin d, (clipVec cap tau b j) ^ 2 :=
          funext hPhiEq
        rw [hFunEq]
        have hTerm : ∀ j : Fin d, Continuous (fun tau : ℝ ↦ (clipVec cap tau b j) ^ 2) := by
          intro j
          have hCoordCont : Continuous (fun tau : ℝ ↦ clipVec cap tau b j) := by
            simp only [clipVec, PiLp.toLp_apply]
            split_ifs
            · exact continuous_const.min (continuous_id.mul continuous_const)
            · exact (continuous_const.min (continuous_id.mul continuous_const)).neg
            · exact continuous_const
          exact hCoordCont.pow 2
        refine Finset.induction_on (Finset.univ : Finset (Fin d)) ?_ ?_
        · simpa using (continuous_const : Continuous (fun _ : ℝ ↦ (0 : ℝ)))
        · intro a s ha ih
          have hStep : (fun tau : ℝ ↦ ∑ j ∈ insert a s, (clipVec cap tau b j) ^ 2) =
              fun tau : ℝ ↦ (clipVec cap tau b a) ^ 2 + ∑ j ∈ s, (clipVec cap tau b j) ^ 2 := by
            funext tau
            exact Finset.sum_insert ha
          rw [hStep]
          exact (hTerm a).add ih
      have hPhi0 : phi 0 = 0 := by
        rw [hPhiEq 0]
        refine Finset.sum_eq_zero fun j _ ↦ ?_
        simp only [clipVec, PiLp.toLp_apply, zero_mul, min_eq_right hCap0]
        split_ifs <;> norm_num
      have hDimPos : 0 < d := by
        rcases hSupp with ⟨j0, _⟩
        exact Fin.pos j0
      have hDimPosR : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hDimPos
      have hMemIcc : (d : ℝ) ∈ Set.Icc (phi 0) (phi tauMax) := by
        rw [hPhi0]
        exact ⟨hDimPosR.le, hSparse.le⟩
      have hIvt := intermediate_value_Icc hTauMaxPos.le hCont.continuousOn hMemIcc
      rcases hIvt with ⟨tau, hTauIcc, hPhiTau⟩
      have hTauPos : 0 < tau := by
        have hNe : tau ≠ 0 := by
          intro h0
          rw [h0, hPhi0] at hPhiTau
          linarith
        exact lt_of_le_of_ne hTauIcc.1 hNe.symm
      refine ⟨tau, hTauPos.le, ⟨hPhiTau.le, clip_inf hCap hTauPos.le b⟩, ?_⟩
      intro u hFeas
      exact clip_opt hTauPos b u hPhiTau hFeas
  · have hbZero : b = 0 := by
      ext j
      by_contra hj
      exact hSupp ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩⟩
    refine ⟨0, le_rfl, ?_, ?_⟩
    · have hClip0 : clipVec cap 0 b = 0 := by
        ext j
        simp [hbZero, clipVec]
      rw [hClip0]
      exact ⟨by simp, fun j ↦ by simp [hCap0]⟩
    · intro u _
      simp [hbZero]

/-- Exact AF-Muon alias-pullback LMO maximizer `arg max_{u ∈ C_c} ⟨b, u⟩`, selected from
`tau_exists` whenever `1 ≤ cap` (and `0` otherwise). -/
def tiedLmo {d : ℕ} (cap : ℝ) (b : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if h : 1 ≤ cap then clipVec cap (Classical.choose (tau_exists h b)) b else 0

/-- Unconditional alias-pullback feasibility `rowFeas cap (tiedLmo cap b)`. -/
theorem tied_feas {d : ℕ} {cap : ℝ} (hCap : 1 ≤ cap) (b : EuclideanSpace ℝ (Fin d)) :
    rowFeas cap (tiedLmo cap b) := by
  simp only [tiedLmo, hCap, ↓reduceDIte]
  exact (Classical.choose_spec (tau_exists hCap b)).2.1

/-- Unconditional global KKT optimality of `tiedLmo cap b` over `rowFeas cap`. -/
theorem tied_opt {d : ℕ} {cap : ℝ} (hCap : 1 ≤ cap)
    (b u : EuclideanSpace ℝ (Fin d)) (hFeas : rowFeas cap u) :
    inner ℝ b u ≤ inner ℝ b (tiedLmo cap b) := by
  simp only [tiedLmo, hCap, ↓reduceDIte]
  exact (Classical.choose_spec (tau_exists hCap b)).2.2 u hFeas

/-- Exact sparse-row safety: `tiedLmo cap 0 = 0` for every cap `cap : ℝ`. -/
theorem tied_zero {d : ℕ} (cap : ℝ) :
    tiedLmo cap (0 : EuclideanSpace ℝ (Fin d)) = 0 := by
  by_cases h : 1 ≤ cap
  · simp only [tiedLmo, h, ↓reduceDIte]
    ext j
    simp [clipVec]
  · simp [tiedLmo, h]

/-- Peak-to-average power ratio (PAPR) bound for `tiedLmo`: whenever `‖tiedLmo cap b‖² = d`
(`0 < d`, `1 ≤ cap`), every entry obeys `(tiedLmo cap b j)² / (‖tiedLmo cap b‖² / d) ≤ cap²`. -/
theorem tied_papr {d : ℕ} {cap : ℝ} (hd : 0 < d) (hCap : 1 ≤ cap)
    (b : EuclideanSpace ℝ (Fin d)) (hSat : ‖tiedLmo cap b‖ ^ 2 = (d : ℝ)) (j : Fin d) :
    (tiedLmo cap b j) ^ 2 / (‖tiedLmo cap b‖ ^ 2 / (d : ℝ)) ≤ cap ^ 2 :=
  papr_bound hd (tiedLmo cap b) (tied_feas hCap b) hSat j

/-- Unconditional alias-pullback alignment lower bound: for `0 < d` and `1 ≤ cap`,
`min(cap, √d) * ‖b‖ ≤ ⟨b, tiedLmo cap b⟩` for every `b` (including `b = 0`). -/
theorem tied_align {d : ℕ} {cap : ℝ} (hd : 0 < d) (hCap : 1 ≤ cap)
    (b : EuclideanSpace ℝ (Fin d)) :
    min cap (Real.sqrt (d : ℝ)) * ‖b‖ ≤ inner ℝ b (tiedLmo cap b) := by
  by_cases hb : b = 0
  · simp [hb]
  · have hAlign := cap_feas hd hCap hb
    have hOpt := tied_opt hCap b _ hAlign.1
    linarith [hAlign.2.2.1]

private lemma clip_eq {d : ℕ} {cap t1 t2 : ℝ}
    (b : EuclideanSpace ℝ (Fin d))
    (hEq : inner ℝ b (clipVec cap t1 b) = inner ℝ b (clipVec cap t2 b)) :
    clipVec cap t1 b = clipVec cap t2 b := by
  have hMono : ∀ {s1 s2 : ℝ}, s1 ≤ s2 →
      inner ℝ b (clipVec cap s1 b) = inner ℝ b (clipVec cap s2 b) →
      clipVec cap s1 b = clipVec cap s2 b := by
    intro s1 s2 hs hInner
    have hCoordLe : ∀ j : Fin d,
        b j * clipVec cap s1 b j ≤ b j * clipVec cap s2 b j := by
      intro j
      simp only [clipVec, PiLp.toLp_apply]
      split_ifs with hPos hNeg
      · have h1 : min cap (s1 * b j) ≤ min cap (s2 * b j) :=
          min_le_min_left cap (mul_le_mul_of_nonneg_right hs hPos.le)
        exact mul_le_mul_of_nonneg_left h1 hPos.le
      · have hNeg0 : 0 ≤ -b j := by linarith
        have h1 : min cap (s1 * (-b j)) ≤ min cap (s2 * (-b j)) :=
          min_le_min_left cap (mul_le_mul_of_nonneg_right hs hNeg0)
        nlinarith
      · simp
    have hSumEq :
        ∑ j : Fin d, b j * clipVec cap s1 b j = ∑ j : Fin d, b j * clipVec cap s2 b j := by
      have h1 : inner ℝ b (clipVec cap s1 b) = ∑ j : Fin d, b j * clipVec cap s1 b j := by
        rw [PiLp.inner_apply]
        refine Finset.sum_congr rfl fun j _ ↦ by simp [mul_comm]
      have h2 : inner ℝ b (clipVec cap s2 b) = ∑ j : Fin d, b j * clipVec cap s2 b j := by
        rw [PiLp.inner_apply]
        refine Finset.sum_congr rfl fun j _ ↦ by simp [mul_comm]
      linarith
    have hCoordEq :=
      (Finset.sum_eq_sum_iff_of_le (fun j (_ : j ∈ Finset.univ) ↦ hCoordLe j)).mp hSumEq
    ext j
    by_cases hbj : b j = 0
    · simp [clipVec, hbj]
    · exact mul_left_cancel₀ hbj (hCoordEq j (Finset.mem_univ j))
  rcases le_total t1 t2 with hLe | hGe
  · exact hMono hLe hEq
  · exact (hMono hGe hEq.symm).symm

/-- Exact Zipfian row-scale invariance of `tiedLmo`: for any `cap ≥ 1` and `freq > 0`,
`tiedLmo cap (freq • b) = tiedLmo cap b` (exact vector equality), preserving both the inner product
and global LMO optimality for `b`. -/
theorem tied_scale {d : ℕ} {cap freq : ℝ} (hCap : 1 ≤ cap) (hFreq : 0 < freq)
    (b : EuclideanSpace ℝ (Fin d)) :
    tiedLmo cap (freq • b) = tiedLmo cap b ∧
      inner ℝ b (tiedLmo cap (freq • b)) = inner ℝ b (tiedLmo cap b) ∧
      ∀ u : EuclideanSpace ℝ (Fin d), rowFeas cap u →
        inner ℝ b u ≤ inner ℝ b (tiedLmo cap (freq • b)) := by
  have hOptFreq : ∀ u : EuclideanSpace ℝ (Fin d), rowFeas cap u →
      inner ℝ b u ≤ inner ℝ b (tiedLmo cap (freq • b)) := by
    intro u hFeas
    have h1 := tied_opt hCap (freq • b) u hFeas
    rw [inner_smul_left, inner_smul_left] at h1
    simp only [conj_trivial] at h1
    exact le_of_mul_le_mul_left h1 hFreq
  have hInnerEq : inner ℝ b (tiedLmo cap (freq • b)) = inner ℝ b (tiedLmo cap b) := by
    apply le_antisymm
    · exact tied_opt hCap b (tiedLmo cap (freq • b)) (tied_feas hCap (freq • b))
    · exact hOptFreq (tiedLmo cap b) (tied_feas hCap b)
  have hVecEq : tiedLmo cap (freq • b) = tiedLmo cap b := by
    set t1 := Classical.choose (tau_exists hCap (freq • b))
    set t2 := Classical.choose (tau_exists hCap b)
    have hLhs : tiedLmo cap (freq • b) = clipVec cap (t1 * freq) b := by
      simp only [tiedLmo, hCap, ↓reduceDIte]
      have hScale := clip_scale cap (t1 * freq) hFreq b
      rw [mul_div_cancel_right₀ t1 hFreq.ne'] at hScale
      exact hScale
    have hRhs : tiedLmo cap b = clipVec cap t2 b := by
      simp only [tiedLmo, hCap, ↓reduceDIte]
      rfl
    rw [hLhs, hRhs] at hInnerEq ⊢
    exact clip_eq b hInnerEq
  exact ⟨hVecEq, hInnerEq, hOptFreq⟩

/-! ### 2. Causal Single-Point Alias-Pullback Optimizer (`tiedAlg`, `signAlg`) -/

/-- Single zero-second-moment table update calling `tiedLmo cap` on every row. -/
def lmoStep {V d : ℕ} (cap eta : ℝ)
    (E g : Fin V → EuclideanSpace ℝ (Fin d)) : Fin V → EuclideanSpace ℝ (Fin d) :=
  fun v ↦ E v - eta • tiedLmo cap (g v)

/-- Causal `T`-step iterate reconstructed strictly from `(cap, eta, init)` and the reply trace. -/
def lmoFold {V d : ℕ} (cap eta : ℝ) (init : Fin V → EuclideanSpace ℝ (Fin d)) :
    (T : ℕ) →
      (Fin T → Fin V → EuclideanSpace ℝ (Fin d)) →
      (Fin V → EuclideanSpace ℝ (Fin d))
  | 0, _ => init
  | T + 1, hist =>
      lmoStep cap eta
        (lmoFold cap eta init T (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
        (hist ⟨T, Nat.lt_succ_self T⟩)

/-- Index `t ∈ Fin (T + 1)` minimizing `gradSum (hist t)` across the observed reply trace. -/
def bestIdx {V d : ℕ} : (T : ℕ) →
    (Fin (T + 1) → Fin V → EuclideanSpace ℝ (Fin d)) → Fin (T + 1)
  | 0, _ => ⟨0, Nat.zero_lt_succ 0⟩
  | T + 1, hist =>
      let prev := bestIdx T (fun i ↦ hist ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      let prevIdx : Fin (T + 2) := ⟨prev.val, Nat.lt_succ_of_lt prev.isLt⟩
      let lastIdx : Fin (T + 2) := ⟨T + 1, Nat.lt_succ_self (T + 1)⟩
      if gradSum (hist lastIdx) ≤ gradSum (hist prevIdx) then lastIdx else prevIdx

/-- Causal zero-second-moment alias-pullback LMO optimizer with single-point min-gradient output,
literally calling `tiedLmo cap` at every step. -/
def lmoAlg (cap eta : ℝ) (pub : TiedPub) :
    Algorithm (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim))
      (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim))
      (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim)) where
  query t hist := lmoFold cap eta pub.initPt t hist
  output T hist :=
    match T, hist with
    | 0, _ => pub.initPt
    | T' + 1, hist =>
        let idx := bestIdx T' hist
        lmoFold cap eta pub.initPt idx.val (fun i ↦ hist ⟨i.val, lt_trans i.isLt idx.isLt⟩)

/-- Horizon-calibrated step size `η = √(2 Δ₀ / (max(T, 1) d L_tot))`. -/
def horizonStep (T : ℕ) (pub : TiedPub) : ℝ :=
  Real.sqrt (2 * pub.initGap / ((max T 1 : ℕ) * (pub.dim : ℝ) * pub.totalSmooth))

/-- AF-Muon interior clipped-row LMO algorithm (`c = pub.cap`, horizon `tiedBudget pub`). -/
def tiedAlg (pub : TiedPub) :
    Algorithm (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim))
      (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim))
      (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim)) :=
  lmoAlg pub.cap (horizonStep (tiedBudget pub) pub) pub

/-- SCION-style Sign-endpoint LMO algorithm (`c = 1`, horizon `signBudget pub`). -/
def signAlg (pub : TiedPub) :
    Algorithm (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim))
      (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim))
      (Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim)) :=
  lmoAlg 1 (horizonStep (signBudget pub) pub) pub

private lemma best_le {V d : ℕ} :
    ∀ (T : ℕ) (hist : Fin (T + 1) → Fin V → EuclideanSpace ℝ (Fin d)) (i : Fin (T + 1)),
      gradSum (hist (bestIdx T hist)) ≤ gradSum (hist i)
  | 0, _, i => by
      have hi : i = ⟨0, Nat.zero_lt_succ 0⟩ := Fin.eq_zero i
      rw [hi]
      exact le_rfl
  | T + 1, hist, i => by
      simp only [bestIdx]
      set prev := bestIdx T (fun j ↦ hist ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)
      set prevIdx : Fin (T + 2) := ⟨prev.val, Nat.lt_succ_of_lt prev.isLt⟩
      set lastIdx : Fin (T + 2) := ⟨T + 1, Nat.lt_succ_self (T + 1)⟩
      by_cases hi : i.val < T + 1
      · have ih := best_le T (fun j ↦ hist ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨i.val, hi⟩
        have hPrevLe : gradSum (hist prevIdx) ≤ gradSum (hist i) := ih
        split_ifs with hCmp
        · exact le_trans hCmp hPrevLe
        · exact hPrevLe
      · have hiLt := i.isLt
        have hiEq : i = lastIdx := Fin.ext (by dsimp [lastIdx]; omega)
        rw [hiEq]
        split_ifs with hCmp
        · exact le_rfl
        · linarith

private lemma trace_le.{u, v} {Seed : Type u} {Query Reply Output : Type v}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    ∀ (T k : ℕ) (hk : k ≤ T) (i : Fin k),
      trace o s a T ⟨i.val, lt_of_lt_of_le i.isLt hk⟩ = trace o s a k i
  | 0, 0, _, i => Fin.elim0 i
  | 0, _ + 1, hk, _ => (Nat.not_succ_le_zero _ hk).elim
  | T + 1, k, hk, i => by
      by_cases hEq : k = T + 1
      · subst hEq
        rfl
      · have hLe : k ≤ T := Nat.le_of_lt_succ (lt_of_le_of_ne hk hEq)
        have hStep := trace_prefix o s a T ⟨i.val, lt_of_lt_of_le i.isLt hLe⟩
        have ih := trace_le o s a T k hLe i
        exact hStep.trans ih

private lemma trace_apply.{u, v} {Seed : Type u} {Query Reply Output : Type v}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    ∀ (T : ℕ) (i : Fin T),
      trace o s a T i = o.answer i.val s (queryAt o s a i.val)
  | 0, i => Fin.elim0 i
  | T + 1, i => by
      by_cases hi : i.val < T
      · have hPre := trace_prefix o s a T ⟨i.val, hi⟩
        have ih := trace_apply o s a T ⟨i.val, hi⟩
        exact hPre.trans ih
      · have hiLt := i.isLt
        have hiEq : i = ⟨T, Nat.lt_succ_self T⟩ := Fin.ext (by dsimp; omega)
        rw [hiEq]
        exact trace_last o s a T

private lemma lmo_succ {p : TiedPub} (cap eta : ℝ) (inst : TiedInst p)
    (o : Oracle Unit (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim))
      (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)))
    (hAdm : tiedSpec.admissible p inst o) (t : ℕ) :
    queryAt o () (lmoAlg cap eta p) (t + 1) =
      lmoStep cap eta (queryAt o () (lmoAlg cap eta p) t)
        (inst.grad (queryAt o () (lmoAlg cap eta p) t)) := by
  set a := lmoAlg cap eta p
  have hPrev :
      (fun i : Fin t ↦ trace o () a (t + 1) ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
        trace o () a t := by
    funext i
    exact trace_prefix o () a t i
  have hLast : trace o () a (t + 1) ⟨t, Nat.lt_succ_self t⟩ =
      inst.grad (queryAt o () a t) := by
    rw [trace_last, hAdm]
  change lmoFold cap eta p.initPt (t + 1) (trace o () a (t + 1)) = _
  simp only [lmoFold, hPrev, hLast]
  rfl

private lemma lmo_drop {p : TiedPub} {cap eta : ℝ}
    (hd : 0 < p.dim) (hCap : 1 ≤ cap) (hEta : 0 ≤ eta)
    (inst : TiedInst p) (E : Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)) :
    inst.obj (lmoStep cap eta E (inst.grad E)) ≤
      inst.obj E - eta * min cap (Real.sqrt (p.dim : ℝ)) * gradSum (inst.grad E) +
        (eta ^ 2 / 2) * (p.dim : ℝ) * p.totalSmooth := by
  set E' := lmoStep cap eta E (inst.grad E)
  have hSmooth := inst.hSmooth E E'
  have hDiff : ∀ v : Fin p.vocab, E' v - E v = -(eta • tiedLmo cap (inst.grad E v)) := by
    intro v
    simp only [E', lmoStep]
    abel
  have hInnerSum :
      ∑ v : Fin p.vocab, inner ℝ (inst.grad E v) (E' v - E v) ≤
        -eta * min cap (Real.sqrt (p.dim : ℝ)) * gradSum (inst.grad E) := by
    have hTerm : ∀ v : Fin p.vocab,
        inner ℝ (inst.grad E v) (E' v - E v) ≤
          -(eta * min cap (Real.sqrt (p.dim : ℝ))) * ‖inst.grad E v‖ := by
      intro v
      rw [hDiff v, inner_neg_right, inner_smul_right]
      have hAlign := tied_align hd hCap (inst.grad E v)
      have hMul := mul_le_mul_of_nonneg_left hAlign hEta
      linarith
    calc
      ∑ v : Fin p.vocab, inner ℝ (inst.grad E v) (E' v - E v)
        ≤ ∑ v : Fin p.vocab, -(eta * min cap (Real.sqrt (p.dim : ℝ))) * ‖inst.grad E v‖ :=
          Finset.sum_le_sum fun v _ ↦ hTerm v
      _ = -(eta * min cap (Real.sqrt (p.dim : ℝ))) * ∑ v : Fin p.vocab, ‖inst.grad E v‖ := by
          rw [← Finset.mul_sum]
      _ = -eta * min cap (Real.sqrt (p.dim : ℝ)) * gradSum (inst.grad E) := by
          simp only [gradSum]
          ring
  have hQuadSum :
      (1 / 2) * ∑ v : Fin p.vocab, inst.rowSmooth v * ‖E' v - E v‖ ^ 2 ≤
        (eta ^ 2 / 2) * (p.dim : ℝ) * p.totalSmooth := by
    have hTerm : ∀ v : Fin p.vocab,
        inst.rowSmooth v * ‖E' v - E v‖ ^ 2 ≤
          inst.rowSmooth v * (eta ^ 2 * (p.dim : ℝ)) := by
      intro v
      rw [hDiff v, norm_neg, norm_smul, Real.norm_of_nonneg hEta, mul_pow]
      have hFeas := (tied_feas hCap (inst.grad E v)).1
      exact mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hFeas (sq_nonneg eta)) (inst.hRowNonneg v)
    calc
      (1 / 2) * ∑ v : Fin p.vocab, inst.rowSmooth v * ‖E' v - E v‖ ^ 2
        ≤ (1 / 2) * ∑ v : Fin p.vocab, inst.rowSmooth v * (eta ^ 2 * (p.dim : ℝ)) := by
          exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun v _ ↦ hTerm v) (by norm_num)
      _ = (1 / 2) * ((∑ v : Fin p.vocab, inst.rowSmooth v) * (eta ^ 2 * (p.dim : ℝ))) := by
          rw [← Finset.sum_mul]
      _ ≤ (1 / 2) * (p.totalSmooth * (eta ^ 2 * (p.dim : ℝ))) := by
          have hNonneg : 0 ≤ eta ^ 2 * (p.dim : ℝ) := by positivity
          exact mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right inst.hSmoothSum hNonneg) (by norm_num)
      _ = (eta ^ 2 / 2) * (p.dim : ℝ) * p.totalSmooth := by ring
  linarith

private lemma lmo_telescope {p : TiedPub} {cap eta : ℝ}
    (hd : 0 < p.dim) (hCap : 1 ≤ cap) (hEta : 0 ≤ eta)
    (inst : TiedInst p)
    (o : Oracle Unit (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim))
      (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)))
    (hAdm : tiedSpec.admissible p inst o) :
    ∀ T : ℕ,
      inst.obj (queryAt o () (lmoAlg cap eta p) T) - inst.obj p.initPt ≤
        -(eta * min cap (Real.sqrt (p.dim : ℝ))) *
            (∑ t : Fin T, gradSum (inst.grad (queryAt o () (lmoAlg cap eta p) t.val))) +
          (T : ℝ) * ((eta ^ 2 / 2) * (p.dim : ℝ) * p.totalSmooth)
  | 0 => by
      have h0 : queryAt o () (lmoAlg cap eta p) 0 = p.initPt := rfl
      simp [h0]
  | T + 1 => by
      have ih := lmo_telescope hd hCap hEta inst o hAdm T
      have hStep := lmo_drop hd hCap hEta inst (queryAt o () (lmoAlg cap eta p) T)
      rw [← lmo_succ cap eta inst o hAdm T] at hStep
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, Nat.cast_add, Nat.cast_one]
      linarith

private lemma min_sq {c : ℝ} {d : ℕ} (hc : 1 ≤ c) :
    (min c (Real.sqrt (d : ℝ))) ^ 2 = min (c ^ 2) (d : ℝ) := by
  have hc0 : 0 ≤ c := by linarith
  have hd0 : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
  have hSq : (Real.sqrt (d : ℝ)) ^ 2 = (d : ℝ) := Real.sq_sqrt hd0
  by_cases hLe : c ≤ Real.sqrt (d : ℝ)
  · have hSqLe : c ^ 2 ≤ (d : ℝ) := by
      calc
        c ^ 2 ≤ (Real.sqrt (d : ℝ)) ^ 2 := pow_le_pow_left₀ hc0 hLe 2
        _ = (d : ℝ) := hSq
    rw [min_eq_left hLe, min_eq_left hSqLe]
  · push Not at hLe
    have hSqLe : (d : ℝ) ≤ c ^ 2 := by
      calc
        (d : ℝ) = (Real.sqrt (d : ℝ)) ^ 2 := hSq.symm
        _ ≤ c ^ 2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) hLe.le 2
    rw [min_eq_right hLe.le, min_eq_right hSqLe, hSq]

private lemma lmo_succeeds {p : TiedPub} {cap : ℝ} {T : ℕ}
    (hValid : tiedSpec.valid p) (hCap : 1 ≤ cap) (hTpos : 0 < T)
    (hBudget :
      2 * (p.dim : ℝ) * p.totalSmooth * p.initGap /
          (min (cap ^ 2) (p.dim : ℝ) * p.tol ^ 2) ≤ (T : ℝ))
    (inst : TiedInst p)
    (o : Oracle Unit (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim))
      (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)))
    (hAdm : tiedSpec.admissible p inst o) :
    gradSum (inst.grad (run o () (lmoAlg cap (horizonStep T p) p) T)) ≤ p.tol := by
  rcases hValid with ⟨_, hDim, _, hLtot, hGap, hTol⟩
  set eta := horizonStep T p
  set a := lmoAlg cap eta p
  have hTmax : max T 1 = T := Nat.max_eq_left hTpos
  have hTposR : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hTpos
  have hDimR : (0 : ℝ) < (p.dim : ℝ) := Nat.cast_pos.mpr hDim
  have hEtaSq : eta ^ 2 = 2 * p.initGap / ((T : ℝ) * (p.dim : ℝ) * p.totalSmooth) := by
    simp only [eta, horizonStep, hTmax]
    exact Real.sq_sqrt (by positivity)
  have hEtaPos : 0 < eta := by
    simp only [eta, horizonStep, hTmax]
    exact Real.sqrt_pos.mpr (by positivity)
  obtain ⟨T', rfl⟩ := Nat.exists_eq_succ_of_ne_zero hTpos.ne'
  set idx := bestIdx T' (trace o () a (T' + 1))
  have hRunEq : run o () a (T' + 1) = queryAt o () a idx.val := by
    change lmoFold cap eta p.initPt idx.val
        (fun i ↦ trace o () a (T' + 1) ⟨i.val, lt_trans i.isLt idx.isLt⟩) =
      lmoFold cap eta p.initPt idx.val (trace o () a idx.val)
    congr 1
    funext i
    exact trace_le o () a (T' + 1) idx.val idx.isLt.le i
  have hMinGrad : ∀ t : Fin (T' + 1),
      gradSum (inst.grad (run o () a (T' + 1))) ≤
        gradSum (inst.grad (queryAt o () a t.val)) := by
    intro t
    have hBest := best_le T' (trace o () a (T' + 1)) t
    rw [trace_apply o () a (T' + 1) idx, trace_apply o () a (T' + 1) t, hAdm, hAdm] at hBest
    rwa [hRunEq]
  have hSumLower :
      ((T' + 1 : ℕ) : ℝ) * gradSum (inst.grad (run o () a (T' + 1))) ≤
        ∑ t : Fin (T' + 1), gradSum (inst.grad (queryAt o () a t.val)) := by
    calc
      ((T' + 1 : ℕ) : ℝ) * gradSum (inst.grad (run o () a (T' + 1)))
        = ∑ _t : Fin (T' + 1), gradSum (inst.grad (run o () a (T' + 1))) := by
          simp
      _ ≤ ∑ t : Fin (T' + 1), gradSum (inst.grad (queryAt o () a t.val)) :=
          Finset.sum_le_sum fun t _ ↦ hMinGrad t
  have hTele := lmo_telescope hDim hCap hEtaPos.le inst o hAdm (T' + 1)
  have hObjDiff : inst.obj p.initPt - inst.obj (queryAt o () a (T' + 1)) ≤ p.initGap := by
    linarith [inst.hInit, inst.hLower (queryAt o () a (T' + 1))]
  have hQuadEq :
      ((T' + 1 : ℕ) : ℝ) * ((eta ^ 2 / 2) * (p.dim : ℝ) * p.totalSmooth) = p.initGap := by
    rw [hEtaSq]
    field_simp [hTposR.ne', hDimR.ne', hLtot.ne']
  set cEff := min cap (Real.sqrt (p.dim : ℝ))
  have hcEffPos : 0 < cEff := by
    have hdGe1 : (1 : ℝ) ≤ (p.dim : ℝ) := by exact_mod_cast hDim
    have hSqrt1 : 1 ≤ Real.sqrt (p.dim : ℝ) := by
      rw [← Real.sqrt_one]
      exact Real.sqrt_le_sqrt hdGe1
    have h1 : 1 ≤ cEff := le_min hCap hSqrt1
    linarith
  have hProdBound :
      (eta * cEff) * (((T' + 1 : ℕ) : ℝ) * gradSum (inst.grad (run o () a (T' + 1)))) ≤
        2 * p.initGap := by
    have h1 :
        (eta * cEff) * (∑ t : Fin (T' + 1), gradSum (inst.grad (queryAt o () a t.val))) ≤
          2 * p.initGap := by
      linarith
    have h2 := mul_le_mul_of_nonneg_left hSumLower (mul_nonneg hEtaPos.le hcEffPos.le)
    linarith
  set gOut := gradSum (inst.grad (run o () a (T' + 1)))
  have hgOutNonneg : 0 ≤ gOut := Finset.sum_nonneg fun _ _ ↦ norm_nonneg _
  have hSqBound : gOut ^ 2 ≤ p.tol ^ 2 := by
    have hDenPos : 0 < eta * cEff * ((T' + 1 : ℕ) : ℝ) := by positivity
    have hLeDiv : gOut ≤ (2 * p.initGap) / (eta * cEff * ((T' + 1 : ℕ) : ℝ)) := by
      rw [le_div_iff₀ hDenPos]
      linarith
    have hSq1 : gOut ^ 2 ≤ ((2 * p.initGap) / (eta * cEff * ((T' + 1 : ℕ) : ℝ))) ^ 2 :=
      pow_le_pow_left₀ hgOutNonneg hLeDiv 2
    have hMinPos : 0 < min (cap ^ 2) (p.dim : ℝ) := by
      have hcSq1 : 1 ≤ cap ^ 2 := by nlinarith
      have hdGe1 : (1 : ℝ) ≤ (p.dim : ℝ) := by exact_mod_cast hDim
      have h1 : 1 ≤ min (cap ^ 2) (p.dim : ℝ) := le_min hcSq1 hdGe1
      linarith
    have hRhsEq :
        ((2 * p.initGap) / (eta * cEff * ((T' + 1 : ℕ) : ℝ))) ^ 2 =
          2 * (p.dim : ℝ) * p.totalSmooth * p.initGap /
            (min (cap ^ 2) (p.dim : ℝ) * ((T' + 1 : ℕ) : ℝ)) := by
      rw [div_pow, mul_pow, mul_pow, mul_pow, hEtaSq]
      dsimp only [cEff]
      rw [min_sq hCap]
      have hSuccPos : (0 : ℝ) < ((T' + 1 : ℕ) : ℝ) := by positivity
      field_simp [hSuccPos.ne', hDimR.ne', hLtot.ne', hGap.ne', hMinPos.ne']
    have hBudgetMul :=
      (div_le_iff₀ (by positivity : 0 < min (cap ^ 2) (p.dim : ℝ) * p.tol ^ 2)).mp hBudget
    have hDivTol :
        2 * (p.dim : ℝ) * p.totalSmooth * p.initGap /
            (min (cap ^ 2) (p.dim : ℝ) * ((T' + 1 : ℕ) : ℝ)) ≤ p.tol ^ 2 := by
      rw [div_le_iff₀ (by positivity : 0 < min (cap ^ 2) (p.dim : ℝ) * ((T' + 1 : ℕ) : ℝ))]
      nlinarith [hBudgetMul]
    linarith [hSq1, hRhsEq, hDivTol]
  nlinarith

/-! ### 3. Coupled Nonconvex Upper Bounds & Strict `9×` Interior Speedup -/

/-- Certified AF-Muon interior upper bound: `tiedAlg` (literally calling `tiedLmo pub.cap` at every
step with zero second-moment state) achieves single-point coupled stationarity
`∑ v, ‖∇_v F(E_out)‖₂ ≤ ε` within `tiedBudget p = ⌈2 d L_tot Δ₀ / (min(c², d) ε²)⌉` queries. -/
theorem tiedUpper : UpperBound tiedSpec tiedBudget := by
  refine ⟨tiedAlg, ?_⟩
  intro p hValid inst o hAdm
  have hDim : (0 : ℝ) < (p.dim : ℝ) := Nat.cast_pos.mpr hValid.2.1
  have hCap := hValid.2.2.1
  have hLtot := hValid.2.2.2.1
  have hGap := hValid.2.2.2.2.1
  have hTol := hValid.2.2.2.2.2
  have hMinPos : 0 < min (p.cap ^ 2) (p.dim : ℝ) := by
    have hcSq : 1 ≤ p.cap ^ 2 := by nlinarith
    have hd1 : (1 : ℝ) ≤ (p.dim : ℝ) := by exact_mod_cast hValid.2.1
    have h1 : 1 ≤ min (p.cap ^ 2) (p.dim : ℝ) := le_min hcSq hd1
    linarith
  have hTpos : 0 < tiedBudget p :=
    Nat.ceil_pos.mpr (by positivity)
  have hCeil :
      2 * (p.dim : ℝ) * p.totalSmooth * p.initGap /
          (min (p.cap ^ 2) (p.dim : ℝ) * p.tol ^ 2) ≤ (tiedBudget p : ℝ) :=
    Nat.le_ceil _
  exact lmo_succeeds hValid hCap hTpos hCeil inst o hAdm

/-- Certified Sign-endpoint (`c = 1`, SCION-style Sign) upper bound: `signAlg` (calling
`tiedLmo 1` at every step) achieves single-point coupled stationarity `≤ ε` within
`signBudget p = ⌈2 d L_tot Δ₀ / ε²⌉` queries. -/
theorem signUpper : UpperBound tiedSpec signBudget := by
  refine ⟨signAlg, ?_⟩
  intro p hValid inst o hAdm
  have hDim : (0 : ℝ) < (p.dim : ℝ) := Nat.cast_pos.mpr hValid.2.1
  have hLtot := hValid.2.2.2.1
  have hGap := hValid.2.2.2.2.1
  have hTol := hValid.2.2.2.2.2
  have hd1 : (1 : ℝ) ≤ (p.dim : ℝ) := by exact_mod_cast hValid.2.1
  have hMin1 : min ((1 : ℝ) ^ 2) (p.dim : ℝ) = 1 := by
    rw [one_pow, min_eq_left hd1]
  have hTpos : 0 < signBudget p :=
    Nat.ceil_pos.mpr (by positivity)
  have hCeil :
      2 * (p.dim : ℝ) * p.totalSmooth * p.initGap /
          (min ((1 : ℝ) ^ 2) (p.dim : ℝ) * p.tol ^ 2) ≤ (signBudget p : ℝ) := by
    rw [hMin1, one_mul]
    exact Nat.le_ceil _
  exact lmo_succeeds hValid le_rfl hTpos hCeil inst o hAdm

/-- Pointwise dominance: interior clipped-row LMO budget `tiedBudget p` never exceeds the
Sign-endpoint budget `signBudget p` on any valid coupled nonconvex problem. -/
theorem tied_sign : ∀ p, tiedSpec.valid p → tiedBudget p ≤ signBudget p := by
  intro p hValid
  rcases hValid with ⟨_, hDim, hCap, hLtot, hGap, hTol⟩
  have hd1 : (1 : ℝ) ≤ (p.dim : ℝ) := by exact_mod_cast hDim
  have hcSq : 1 ≤ p.cap ^ 2 := by nlinarith
  have hMinGe1 : 1 ≤ min (p.cap ^ 2) (p.dim : ℝ) := le_min hcSq hd1
  have hNumNonneg : 0 ≤ 2 * (p.dim : ℝ) * p.totalSmooth * p.initGap := by positivity
  have hDenLe : p.tol ^ 2 ≤ min (p.cap ^ 2) (p.dim : ℝ) * p.tol ^ 2 := by
    nlinarith [sq_pos_of_pos hTol]
  exact Nat.ceil_mono (div_le_div_of_nonneg_left hNumNonneg (sq_pos_of_pos hTol) hDenLe)

/-- Concrete witness (`V = 2, d = 16, c = 3, L_tot = 9, Δ₀ = 1, ε = 1`) demonstrating an exact
`9×` speedup of AF-Muon interior clipped-row LMO (`c = 3`) over SCION Sign (`c = 1`) on coupled
nonconvex tied-embedding optimization while capping `PAPR ≤ 9`. -/
def beatParam : TiedPub :=
  { vocab := 2
    dim := 16
    cap := 3
    totalSmooth := 9
    initGap := 1
    tol := 1
    initPt := fun _ ↦ 0 }

/-- Strict `9×` frontier beat of AF-Muon (`c = 3`) over SCION Sign (`c = 1`) at `d = 16`:
`tiedBudget beatParam = 32 < 288 = signBudget beatParam`. -/
theorem tied_beats :
    tiedSpec.valid beatParam ∧
      tiedBudget beatParam = 32 ∧
      signBudget beatParam = 288 ∧
      9 * tiedBudget beatParam = signBudget beatParam ∧
      tiedBudget beatParam < signBudget beatParam := by
  have hValid : tiedSpec.valid beatParam := by
    simp only [tiedSpec, beatParam]
    norm_num
  have hTied : tiedBudget beatParam = 32 := by
    simp only [tiedBudget, beatParam]
    norm_num
  have hSign : signBudget beatParam = 288 := by
    simp only [signBudget, beatParam]
    norm_num
  refine ⟨hValid, hTied, hSign, ?_, ?_⟩ <;> omega

/-! ### 4. Certified Information-Theoretic Query Floor -/

private def sparse_inst (p : TiedPub) (hValid : tiedSpec.valid p)
    (v0 : Fin p.vocab) (center : EuclideanSpace ℝ (Fin p.dim))
    (hRad : ‖p.initPt v0 - center‖ ^ 2 = 2 * p.initGap / p.totalSmooth) :
    TiedInst p :=
  { obj := fun E ↦ (p.totalSmooth / 2) * ‖E v0 - center‖ ^ 2
    grad := fun E v ↦ if v = v0 then p.totalSmooth • (E v0 - center) else 0
    rowSmooth := fun v ↦ if v = v0 then p.totalSmooth else 0
    optVal := 0
    hRowNonneg := fun v ↦ by
      split_ifs
      · exact hValid.2.2.2.1.le
      · exact le_rfl
    hSmoothSum := by
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, le_rfl]
    hLower := fun E ↦ by
      have hLtot := hValid.2.2.2.1
      positivity
    hInit := by
      have hLtot := hValid.2.2.2.1
      simp only [sub_zero, hRad]
      have hEq : (p.totalSmooth / 2) * (2 * p.initGap / p.totalSmooth) = p.initGap := by
        field_simp [hLtot.ne']
      linarith
    hSmooth := fun E E' ↦ by
      have hSumInner :
          ∑ v : Fin p.vocab,
              inner ℝ (if v = v0 then p.totalSmooth • (E v0 - center) else 0) (E' v - E v) =
            inner ℝ (p.totalSmooth • (E v0 - center)) (E' v0 - E v0) := by
        rw [Finset.sum_eq_single v0]
        · simp
        · intro v _ hv
          simp [hv]
        · intro h
          exact (h (Finset.mem_univ _)).elim
      have hSumQuad :
          ∑ v : Fin p.vocab, (if v = v0 then p.totalSmooth else 0) * ‖E' v - E v‖ ^ 2 =
            p.totalSmooth * ‖E' v0 - E v0‖ ^ 2 := by
        rw [Finset.sum_eq_single v0]
        · simp
        · intro v _ hv
          simp [hv]
        · intro h
          exact (h (Finset.mem_univ _)).elim
      rw [hSumInner, hSumQuad]
      have hSplit : E' v0 - center = (E v0 - center) + (E' v0 - E v0) := by abel
      rw [hSplit, norm_add_sq_real, inner_smul_left]
      simp only [conj_trivial]
      linarith }

/-- Information-theoretic query floor: whenever `ε² < 2 L_tot Δ₀`, no zero-query algorithm can
guarantee coupled stationarity `≤ ε` across all admissible instances on `tiedSpec`. -/
theorem tiedLower : LowerBound tiedSpec tiedFloor := by
  intro make p hValid T hT
  dsimp only [tiedSpec, tiedFloor] at p hValid hT ⊢
  have hTolSq : p.tol ^ 2 < 2 * p.totalSmooth * p.initGap := by
    by_contra hGe
    simp [hGe] at hT
  have hT0 : T = 0 := by
    simp only [hTolSq, ↓reduceIte] at hT
    exact Nat.lt_one_iff.mp hT
  subst hT0
  rcases hValid with ⟨hVocab, hDim, hCap, hLtot, hGap, hTol⟩
  have hV : tiedSpec.valid p := ⟨hVocab, hDim, hCap, hLtot, hGap, hTol⟩
  let v0 : Fin p.vocab := ⟨0, hVocab⟩
  let u : EuclideanSpace ℝ (Fin p.dim) := EuclideanSpace.single ⟨0, hDim⟩ 1
  have huNorm : ‖u‖ = 1 := by simp [u]
  let r : ℝ := Real.sqrt (2 * p.initGap / p.totalSmooth)
  have hrPos : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hrSq : r ^ 2 = 2 * p.initGap / p.totalSmooth := Real.sq_sqrt (by positivity)
  have hRadPlus : ‖p.initPt v0 - (p.initPt v0 + r • u)‖ ^ 2 = 2 * p.initGap / p.totalSmooth := by
    rw [show p.initPt v0 - (p.initPt v0 + r • u) = -(r • u) by abel,
      norm_neg, norm_smul, Real.norm_of_nonneg hrPos.le, huNorm, mul_one, hrSq]
  have hRadMinus : ‖p.initPt v0 - (p.initPt v0 - r • u)‖ ^ 2 = 2 * p.initGap / p.totalSmooth := by
    rw [show p.initPt v0 - (p.initPt v0 - r • u) = r • u by abel,
      norm_smul, Real.norm_of_nonneg hrPos.le, huNorm, mul_one, hrSq]
  let inst1 := sparse_inst p hV v0 (p.initPt v0 + r • u) hRadPlus
  let inst2 := sparse_inst p hV v0 (p.initPt v0 - r • u) hRadMinus
  let o1 : Oracle Unit (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim))
      (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)) :=
    ⟨fun _ _ E ↦ inst1.grad E⟩
  let o2 : Oracle Unit (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim))
      (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)) :=
    ⟨fun _ _ E ↦ inst2.grad E⟩
  have hAdm1 : tiedSpec.admissible p inst1 o1 := fun _ _ _ ↦ rfl
  have hAdm2 : tiedSpec.admissible p inst2 o2 := fun _ _ _ ↦ rfl
  set EOut := run o1 () (make p) 0
  have hSame : run o2 () (make p) 0 = EOut :=
    run_congr o2 o1 () (make p) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  have hTri :
      2 * r ≤ ‖EOut v0 - (p.initPt v0 + r • u)‖ + ‖EOut v0 - (p.initPt v0 - r • u)‖ := by
    have hDiff :
        (EOut v0 - (p.initPt v0 - r • u)) - (EOut v0 - (p.initPt v0 + r • u)) = (2 * r) • u := by
      rw [mul_smul, two_smul]
      abel
    have hNorm : ‖(2 * r) • u‖ = 2 * r := by
      rw [norm_smul, Real.norm_of_nonneg (by linarith), huNorm, mul_one]
    have hLe := norm_sub_le (EOut v0 - (p.initPt v0 - r • u)) (EOut v0 - (p.initPt v0 + r • u))
    rw [hDiff, hNorm] at hLe
    linarith
  have hTolLtLr : p.tol < p.totalSmooth * r := by
    have hSq : (p.totalSmooth * r) ^ 2 = 2 * p.totalSmooth * p.initGap := by
      rw [mul_pow, hrSq]
      field_simp [hLtot.ne']
    nlinarith [mul_pos hLtot hrPos]
  have hGradSum : ∀ (c : EuclideanSpace ℝ (Fin p.dim)) (hR : _),
      gradSum ((sparse_inst p hV v0 c hR).grad EOut) = p.totalSmooth * ‖EOut v0 - c‖ := by
    intro c hR
    simp only [gradSum, sparse_inst]
    have hEq :
        ∑ v : Fin p.vocab, ‖if v = v0 then p.totalSmooth • (EOut v0 - c) else 0‖ =
          ‖p.totalSmooth • (EOut v0 - c)‖ := by
      rw [Finset.sum_eq_single v0]
      · simp
      · intro v _ hv
        simp [hv]
      · intro h
        exact (h (Finset.mem_univ _)).elim
    rw [hEq, norm_smul, Real.norm_of_nonneg hLtot.le]
  by_cases hBig1 : r ≤ ‖EOut v0 - (p.initPt v0 + r • u)‖
  · refine ⟨inst1, o1, hAdm1, fun hOk ↦ ?_⟩
    have hOk' : gradSum (inst1.grad EOut) ≤ p.tol := hOk
    rw [hGradSum] at hOk'
    have hMul := mul_le_mul_of_nonneg_left hBig1 hLtot.le
    linarith
  · have hBig2 : r ≤ ‖EOut v0 - (p.initPt v0 - r • u)‖ := by linarith
    refine ⟨inst2, o2, hAdm2, fun hOk ↦ ?_⟩
    have hOk' : gradSum (inst2.grad EOut) ≤ p.tol := by
      rw [← hSame]
      exact hOk
    rw [hGradSum] at hOk'
    have hMul := mul_le_mul_of_nonneg_left hBig2 hLtot.le
    linarith

end

end

end BauxResearch.Bench.TiedAlias
