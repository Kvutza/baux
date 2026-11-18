import BauxResearch.Bench.Setups.DimSurf

/-!
# Lower and Upper Bounds for Affine Reproduction and Sublevel Potential Drift

Proves the sealed benchmark bounds for `affineSpec` and `sublvlSpec`:

* `affineLower : LowerBound affineSpec affineFloor`: Any adaptive causal algorithm making
  strictly fewer than `finrank ℝ E + 1` point queries fails to reproduce all affine functionals
  on `E`, proved via `NoDim.affine_dim` and causal oracle indistinguishability (`run_congr`).
* `sublvlUpper : UpperBound sublvlSpec sublvlBudget`: A parameter-free causal `(1+1)` guarded
  commit optimizer contracts `spatialSuboptimality` pathwise (`suboptimality_commit`) and hits
  the `eps`-sublevel within `⌈(d / c) log (V0 / eps)⌉` queries (`hitting_bound`).
-/

namespace BauxResearch.Bench.DimSurf

noncomputable section

open BauxResearch.Bench BauxResearch.Optimization
open scoped BigOperators

/-- Information-theoretic lower bound: `< finrank ℝ E + 1` queries cannot reproduce all affine
functionals on `E`, proved from `NoDim.affine_dim` and `run_congr`. -/
theorem affineLower : LowerBound affineSpec affineFloor := by
  intro make (u : SpacePub) _ T hT
  let inst0 : AffineInst u := { lin := 0, bias := 0 }
  let o0 : Oracle Unit (Space u) ℝ := { answer := fun _ _ _ ↦ 0 }
  have hAdm0 : affineSpec.admissible u inst0 o0 := by
    intro _ _ _
    simp [inst0, o0]
  let alg : Algorithm (Space u) ℝ (Space u → ℝ) := make u
  let xs : Fin T → Space u := fun i ↦ queryAt o0 () alg i.val
  have hSep : ∃ (a : Space u →ₗ[ℝ] ℝ) (b : ℝ) (q : Space u),
      (∀ i : Fin T, a (xs i) + b = 0) ∧ a q + b ≠ 0 := by
    cases T with
    | zero =>
        exact ⟨0, 1, 0, fun i ↦ Fin.elim0 i, by simp⟩
    | succ m =>
        let S : Submodule ℝ (Space u) :=
          Submodule.span ℝ (Set.range fun j : Fin m ↦ xs j.succ - xs 0)
        have hNeTop : S ≠ ⊤ := by
          intro hTop
          have hAll : ∀ q : Space u,
              ∃ w : Fin (m + 1) → ℝ, (∑ i : Fin (m + 1), w i = 1) ∧
                ∑ i : Fin (m + 1), w i • xs i = q := by
            intro q
            have hMem : q - xs 0 ∈ S := by
              rw [hTop]
              trivial
            rw [Submodule.mem_span_range_iff_exists_fun] at hMem
            obtain ⟨c, hc⟩ := hMem
            let w : Fin (m + 1) → ℝ := Fin.cons (1 - ∑ j : Fin m, c j) c
            refine ⟨w, ?_, ?_⟩
            · rw [Fin.sum_univ_succ]
              simp only [w, Fin.cons_zero, Fin.cons_succ]
              ring
            · have hShift : ∑ i : Fin (m + 1), w i • (xs i - xs 0) = q - xs 0 := by
                rw [Fin.sum_univ_succ]
                simp only [w, Fin.cons_zero, Fin.cons_succ, sub_self, smul_zero, zero_add]
                exact hc
              have hSum : ∑ i : Fin (m + 1), w i = 1 := by
                rw [Fin.sum_univ_succ]
                simp only [w, Fin.cons_zero, Fin.cons_succ]
                ring
              have hExp : ∑ i : Fin (m + 1), w i • (xs i - xs 0) =
                  (∑ i : Fin (m + 1), w i • xs i) - (∑ i : Fin (m + 1), w i) • xs 0 := by
                simp only [smul_sub, Finset.sum_sub_distrib, Finset.sum_smul]
              rw [hExp, hSum, one_smul] at hShift
              exact sub_left_inj.mp hShift
          have hDim := NoDim.affine_dim xs hAll
          have hFloor : m + 1 < Module.finrank ℝ (Space u) + 1 := hT
          omega
        have hNontriv : Nontrivial (Space u ⧸ S) :=
          Submodule.Quotient.nontrivial_iff.mpr hNeTop
        have hPos : 0 < Module.finrank ℝ (Space u ⧸ S) := Module.finrank_pos
        let bas := Module.finBasis ℝ (Space u ⧸ S)
        let idx : Fin (Module.finrank ℝ (Space u ⧸ S)) := ⟨0, hPos⟩
        let a : Space u →ₗ[ℝ] ℝ := (bas.coord idx).comp S.mkQ
        obtain ⟨v, hv⟩ := Submodule.mkQ_surjective S (bas idx)
        refine ⟨a, -a (xs 0), xs 0 + v, ?_, ?_⟩
        · intro i
          refine Fin.cases ?_ ?_ i
          · simp
          · intro j
            have hMem : xs j.succ - xs 0 ∈ S :=
              Submodule.subset_span ⟨j, rfl⟩
            have hZero : a (xs j.succ - xs 0) = 0 := by
              change bas.coord idx (S.mkQ (xs j.succ - xs 0)) = 0
              have hMk : S.mkQ (xs j.succ - xs 0) = 0 :=
                (Submodule.mkQ_apply S _).trans ((Submodule.Quotient.mk_eq_zero S).mpr hMem)
              rw [hMk, map_zero]
            rw [map_sub] at hZero
            linarith
        · have hAv : a v = 1 := by
            change bas.coord idx (S.mkQ v) = 1
            rw [hv, Module.Basis.coord_apply, Module.Basis.repr_self, Finsupp.single_eq_same]
          rw [map_add, hAv]
          linarith
  obtain ⟨a, b, q, hVanish, hNe⟩ := hSep
  let inst1 : AffineInst u := { lin := a, bias := b }
  let o1 : Oracle Unit (Space u) ℝ := { answer := fun _ _ x ↦ a x + b }
  have hAdm1 : affineSpec.admissible u inst1 o1 := fun _ _ _ ↦ rfl
  have hSame : run o0 () alg T = run o1 () alg T := by
    apply run_congr
    intro t ht
    have hV := hVanish ⟨t, ht⟩
    change (0 : ℝ) = a (queryAt o0 () alg t) + b
    exact hV.symm
  by_cases h0 : affineSpec.succeeds u inst0 (fun s ↦ run o0 s alg T)
  · refine ⟨inst1, o1, hAdm1, fun h1 ↦ ?_⟩
    have h0q : run o0 () alg T q = inst0.lin q + inst0.bias := h0 q
    have h1q : run o1 () alg T q = inst1.lin q + inst1.bias := h1 q
    rw [← hSame] at h1q
    simp only [inst0, inst1, LinearMap.zero_apply, zero_add] at h0q h1q
    exact hNe (h1q.symm.trans h0q)
  · exact ⟨inst0, o0, hAdm0, h0⟩

/-- Causal incumbent replay from `(cand, f inc, f cand)` oracle history using `scalarCommit`. -/
def replayState (u : SublvlPub) : (t : ℕ) → (Fin t → SublvlState u × ℝ × ℝ) → SublvlState u
  | 0, _ => u.x0
  | t + 1, hist =>
      let inc := replayState u t (fun i ↦ hist i.castSucc)
      let step := hist (Fin.last t)
      EnnCommit.scalarCommit inc step.1 (-step.2.1) (-step.2.2) u.margin

/-- Parameter-free causal `(1+1)` guarded objective-commit optimizer for `sublvlSpec`. -/
def sublvlAlg (u : SublvlPub) :
    Algorithm (SublvlState u) (SublvlState u × ℝ × ℝ) (SublvlState u) where
  query t hist := replayState u t hist
  output T hist := replayState u T hist

private theorem replay_path (p : SublvlParam) (inst : SublvlInst p)
    (o : Oracle Unit (SublvlState p.pub) (SublvlState p.pub × ℝ × ℝ))
    (hAns : ∀ t s inc, o.answer t s inc = (inst.cand t inc, inst.f inc, inst.f (inst.cand t inc))) :
    ∀ t : ℕ,
      replayState p.pub t (trace o () (sublvlAlg p.pub) t) =
        commitPath p.pub inst.f inst.cand t
  | 0 => rfl
  | t + 1 => by
      have ih := replay_path p inst o hAns t
      have hPref : (fun i : Fin t ↦ trace o () (sublvlAlg p.pub) (t + 1) i.castSucc) =
          trace o () (sublvlAlg p.pub) t := by
        funext i
        exact trace_prefix o () (sublvlAlg p.pub) t i
      have hLast : trace o () (sublvlAlg p.pub) (t + 1) (Fin.last t) =
          o.answer t () (replayState p.pub t (trace o () (sublvlAlg p.pub) t)) := by
        simpa [Fin.last, queryAt, sublvlAlg] using trace_last o () (sublvlAlg p.pub) t
      simp only [replayState, commitPath, hPref, hLast, ih, hAns, EnnCommit.objectiveCommit]

private theorem path_mono (p : SublvlParam) (inst : SublvlInst p) (hMargin : 0 ≤ p.pub.margin) :
    ∀ t : ℕ,
      SpatialSuboptimality.spatialSuboptimality inst.mu p.d inst.f
          (commitPath p.pub inst.f inst.cand t) ≤
        SpatialSuboptimality.spatialSuboptimality inst.mu p.d inst.f p.pub.x0
  | 0 => le_refl _
  | t + 1 =>
      le_trans
        (SpatialSuboptimality.suboptimality_commit inst.mu p.d inst.f
          (commitPath p.pub inst.f inst.cand t)
          (inst.cand t (commitPath p.pub inst.f inst.cand t))
          p.pub.margin hMargin)
        (path_mono p inst hMargin t)

/-- Dimension-linear hitting-time upper bound for `sublvlSpec` via `suboptimality_commit`
and `hitting_bound`. -/
theorem sublvlUpper : UpperBound sublvlSpec sublvlBudget := by
  refine ⟨sublvlAlg, fun (p : SublvlParam) hValid (inst : SublvlInst p)
      (o : Oracle Unit (SublvlState p.pub) (SublvlState p.pub × ℝ × ℝ)) hAdm ↦ ?_⟩
  dsimp only [sublvlSpec] at hValid hAdm ⊢
  rcases hValid with ⟨hMargin, hd, hV0, hEps, hc⟩
  rcases hAdm with ⟨hAns, hInit, hStep⟩
  have hPath : run o () (sublvlAlg p.pub) (sublvlBudget p) =
      commitPath p.pub inst.f inst.cand (sublvlBudget p) :=
    replay_path p inst o hAns (sublvlBudget p)
  have hHit : inst.phi (sublvlBudget p) ≤ Real.log p.eps := by
    by_contra hNot
    push Not at hNot
    have hLt := SpatialSuboptimality.hitting_bound inst.phi p.V0 p.eps p.c p.d (sublvlBudget p)
      hV0 hEps hc hd hInit (fun t _ ↦ hStep t) hNot
    have hCeil : ((p.d : ℝ) / p.c) * Real.log (p.V0 / p.eps) ≤ (sublvlBudget p : ℝ) :=
      Nat.le_ceil _
    linarith
  change SpatialSuboptimality.spatialSuboptimality inst.mu p.d inst.f
        (run o () (sublvlAlg p.pub) (sublvlBudget p)) ≤
      SpatialSuboptimality.spatialSuboptimality inst.mu p.d inst.f p.pub.x0 ∧
    ∃ T : ℕ, run o () (sublvlAlg p.pub) (sublvlBudget p) =
        commitPath p.pub inst.f inst.cand T ∧ inst.phi T ≤ Real.log p.eps
  rw [hPath]
  exact ⟨path_mono p inst hMargin (sublvlBudget p), sublvlBudget p, rfl, hHit⟩

end
end BauxResearch.Bench.DimSurf
