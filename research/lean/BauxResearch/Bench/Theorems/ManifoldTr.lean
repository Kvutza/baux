import Mathlib.Tactic
import BauxResearch.Bench.Setups.ManifoldTr

/-!
# Benchmark Theorems: Variable-Metric Riemannian Trust Region & Poincaré Envelope

Certifies exact 1-query minimax tightness (`trustUpper`, `trustLower`, `trustTight`) on
`trustSpec`, reusing `VariableMetric.norm_le`, `VariableMetric.shaping_pos`,
`RiemannTrust.hellinger_unit`, `RiemannTrust.shaped_chord`, `RiemannTrust.chord_bound`,
`RiemannTrust.shaping_upper`, and `ManifoldEnn.halfspace_bound`.
-/

namespace BauxResearch.Bench.ManifoldTr

open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization.ManifoldEnn
open BauxResearch.Optimization.RiemannTrust
open BauxResearch.Optimization.VariableMetric

noncomputable section

/-- Causal one-query Riemannian trust-region retraction and Poincaré lower-envelope rule. -/
def trustAlg (pub : TrustPub) : Algorithm Unit (TrustReply pub) (TrustOut pub) where
  query _ _ := ()
  output T hist :=
    if hT : 0 < T then
      let r := hist ⟨0, hT⟩
      let xi := applyMetric r.mat r.seedVec
      { nextPt :=
          if hD : 0 < retrDenom r.basePt xi then
            hellingerRetr r.basePt xi hD
          else
            r.basePt
        chordCap := 2 - 2 / Real.sqrt (1 + normSq xi)
        poincLow := halfspaceFloor (Real.sqrt (r.baseDist ^ 2 + r.qScale ^ 2)) r.qScale }
    else
      { nextPt := fun _ ↦ 0
        chordCap := 0
        poincLow := 0 }

/-- Upper bound: one oracle query certifies unit-sphere retraction, exact Hellinger chord
containment, variable-metric shaping bounds, and the Poincaré conformal lower envelope. -/
theorem trustUpper : UpperBound trustSpec trustBudget := by
  refine ⟨trustAlg, ?_⟩
  intro p hValid inst o hAdm
  dsimp only [trustSpec] at p inst o hValid hAdm ⊢
  set hist := trace o () (trustAlg p.pub) 1
  have hHist : hist = fun _ ↦ inst.reply := by
    funext i
    have hi : i = ⟨0, Nat.lt_succ_self 0⟩ := Fin.ext (by omega)
    subst hi
    dsimp only [hist]
    rw [trace_last o () (trustAlg p.pub) 0]
    exact hAdm 0 () _
  set r := inst.reply
  set xi := applyMetric r.mat r.seedVec
  have hD : 0 < retrDenom r.basePt xi := by
    rw [tangent_denom r.basePt xi inst.hUnit inst.hTan]
    linarith [BauxResearch.Optimization.VariableMetric.norm_nonneg xi]
  have hRun :
      run o () (trustAlg p.pub) (trustBudget p) =
        { nextPt := hellingerRetr r.basePt xi hD
          chordCap := 2 - 2 / Real.sqrt (1 + normSq xi)
          poincLow := halfspaceFloor (Real.sqrt (r.baseDist ^ 2 + r.qScale ^ 2)) r.qScale } := by
    change (trustAlg p.pub).output 1 hist = _
    rw [hHist]
    simp only [trustAlg, Nat.zero_lt_one, ↓reduceDIte, r, xi, hD]
  have hXiBound : normSq xi ≤ p.delta ^ 2 * (1 + frobSq r.mat) ^ 2 := by
    have hUp := shaping_upper r.mat r.seedVec
    have hFac : 0 ≤ (1 + frobSq r.mat) ^ 2 := sq_nonneg _
    exact le_trans hUp (mul_le_mul_of_nonneg_right inst.hBall hFac)
  have hCapLe :
      2 - 2 / Real.sqrt (1 + normSq xi) ≤
        2 - 2 / Real.sqrt (1 + p.delta ^ 2 * (1 + frobSq r.mat) ^ 2) := by
    have hSqrt1 : 0 < Real.sqrt (1 + normSq xi) :=
      Real.sqrt_pos.mpr (by linarith [BauxResearch.Optimization.VariableMetric.norm_nonneg xi])
    have hSqrtLe :
        Real.sqrt (1 + normSq xi) ≤
          Real.sqrt (1 + p.delta ^ 2 * (1 + frobSq r.mat) ^ 2) :=
      Real.sqrt_le_sqrt (by linarith [hXiBound])
    have hInv := one_div_le_one_div_of_le hSqrt1 hSqrtLe
    have hDiv :
        2 / Real.sqrt (1 + p.delta ^ 2 * (1 + frobSq r.mat) ^ 2) ≤
          2 / Real.sqrt (1 + normSq xi) := by
      have h1 :
          2 / Real.sqrt (1 + p.delta ^ 2 * (1 + frobSq r.mat) ^ 2) =
            2 * (1 / Real.sqrt (1 + p.delta ^ 2 * (1 + frobSq r.mat) ^ 2)) := by ring
      have h2 : 2 / Real.sqrt (1 + normSq xi) = 2 * (1 / Real.sqrt (1 + normSq xi)) := by ring
      rw [h1, h2]
      exact mul_le_mul_of_nonneg_left hInv (by norm_num)
    linarith
  have hRadSq : r.baseDist ^ 2 + r.qScale ^ 2 = (Real.sqrt (r.baseDist ^ 2 + r.qScale ^ 2)) ^ 2 :=
    (Real.sq_sqrt (by positivity)).symm
  rcases inst.hSeed with ⟨j0, hj0⟩
  rw [hRun]
  refine ⟨?_, ?_, ?_, hCapLe, norm_le r.mat r.seedVec,
    shaping_pos r.mat r.seedVec j0 hj0, hXiBound, rfl, ?_⟩
  · exact hellinger_unit r.basePt xi hD
  · exact shaped_chord r.mat r.seedVec r.basePt inst.hUnit inst.hTan
  · have hChord := chord_bound r.basePt xi inst.hUnit inst.hTan
    have hEq := shaped_chord r.mat r.seedVec r.basePt inst.hUnit inst.hTan
    linarith
  · exact halfspace_bound r.baseDist r.qScale r.ptScale
      (Real.sqrt (r.baseDist ^ 2 + r.qScale ^ 2)) inst.hQpos inst.hSpos hRadSq

private def mkInst (p : TrustParams) (hDim : 2 ≤ p.pub.dim) (hDelta : 0 < p.delta)
    (b : ℝ) : TrustInst p :=
  let e0 : Fin p.pub.dim → ℝ := fun i ↦ if i.val = 0 then 1 else 0
  let e1 : Fin p.pub.dim → ℝ := fun i ↦ if i.val = 1 then p.delta else 0
  let i0 : Fin p.pub.dim := ⟨0, by omega⟩
  let i1 : Fin p.pub.dim := ⟨1, by omega⟩
  { reply :=
      { mat := 0
        seedVec := e1
        basePt := e0
        baseDist := b
        qScale := 1
        ptScale := 1 }
    hUnit := by
      unfold normSq
      rw [Finset.sum_eq_single i0]
      · simp [e0, i0]
      · intro i _ hi
        have hne : i.val ≠ 0 := fun h ↦ hi (Fin.ext h)
        simp [e0, hne]
      · intro h; exact (h (Finset.mem_univ i0)).elim
    hTan := by
      unfold isTangent applyMetric dotProduct
      simp only [Matrix.zero_mulVec, Matrix.transpose_zero, add_zero]
      refine Finset.sum_eq_zero fun i _ ↦ ?_
      by_cases h0 : i.val = 0
      · simp [e0, e1, h0]
      · simp [e0, h0]
    hBall := by
      unfold normSq
      rw [Finset.sum_eq_single i1]
      · simp [e1, i1]
      · intro i _ hi
        have hne : i.val ≠ 1 := fun h ↦ hi (Fin.ext h)
        simp [e1, hne]
      · intro h; exact (h (Finset.mem_univ i1)).elim
    hSeed := ⟨i1, by simp [e1, i1, hDelta.ne']⟩
    hQpos := by norm_num
    hSpos := by norm_num }

/-- Lower bound: zero oracle queries cannot identify the Poincaré conformal lower envelope across
admissible trust-region instances. -/
theorem trustLower : LowerBound trustSpec trustBudget := by
  intro make p hValid T hT
  have hT0 : T = 0 := Nat.lt_one_iff.mp hT
  subst hT0
  rcases hValid with ⟨hDim, hDelta⟩
  let inst0 := mkInst p hDim hDelta 0
  let inst1 := mkInst p hDim hDelta (Real.sqrt 3)
  let o0 : Oracle Unit Unit (TrustReply p.pub) := ⟨fun _ _ _ ↦ inst0.reply⟩
  let o1 : Oracle Unit Unit (TrustReply p.pub) := ⟨fun _ _ _ ↦ inst1.reply⟩
  have hSame : run o0 () (make p.pub) 0 = run o1 () (make p.pub) 0 :=
    run_congr o0 o1 () (make p.pub) 0 (fun t ht ↦ (Nat.not_lt_zero t ht).elim)
  by_cases hOk : trustSpec.succeeds p inst0 (fun s ↦ run o0 s (make p.pub) 0)
  · refine ⟨inst1, o1, fun _ _ _ ↦ rfl, fun hOk1 ↦ ?_⟩
    have hLow0 : (run o0 () (make p.pub) 0).poincLow = 0 := by
      have hEq := hOk.2.2.2.2.2.2.2.1
      simp only [inst0, mkInst, halfspaceFloor] at hEq
      norm_num at hEq
      exact hEq
    have hLow1 : (run o1 () (make p.pub) 0).poincLow = 1 := by
      have hEq := hOk1.2.2.2.2.2.2.2.1
      simp only [inst1, mkInst, halfspaceFloor] at hEq
      have hSq3 : Real.sqrt 3 ^ 2 + 1 ^ 2 = (2 : ℝ) ^ 2 := by
        rw [Real.sq_sqrt (by norm_num)]
        norm_num
      rw [hSq3, Real.sqrt_sq (by norm_num)] at hEq
      norm_num at hEq
      exact hEq
    rw [hSame] at hLow0
    linarith
  · exact ⟨inst0, o0, fun _ _ _ ↦ rfl, hOk⟩

/-- Certified 1-query minimax tightness for `trustSpec`. -/
theorem trustTight : TightBound trustSpec trustBudget trustBudget :=
  ⟨trustLower, trustUpper⟩

end

end BauxResearch.Bench.ManifoldTr
