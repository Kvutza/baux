import BauxResearch.Bench.Setups.KronAffine

/-!
# Upper and Lower Bounds for Kronecker Conditioning and Polar Impossibility

Proves the sealed benchmark bounds for `kronSpec` and `polarSpec`:

* `kronUpper : UpperBound kronSpec kronBudget`: A single 3-query causal constructor using only
  `k : ℕ` achieves exact `GL(2^k) × GL(2^k)` logit invariance (`KronScreen.kron_inv`), strict
  streaming SPD well-conditioning (`KronScreen.stream_pd`), and `k`-stage orthogonal dyadic
  butterfly alignment (`LogCov.tree_orth`, `LogCov.tree_elim`).
* `polarLower : LowerBound polarSpec polarFloor`: Every causal algorithm fails below any finite
  query horizon `p.cap` due to `O(2) × O(2)` anisotropic polar non-invariance
  (`KronScreen.polar_fail`) and separable Kronecker Bell-state blindness (`LogCov.kron_blind`).
-/

namespace BauxResearch.Bench.KronAffine

noncomputable section

open Matrix BauxResearch.Bench BauxResearch.Optimization

/-- Decode the 3-query reply trace into `(logit, prec, rot)`. -/
def kronDecode (k : ℕ) (r0 r1 r2 : KronReply k) : KronOut k :=
  { logit := match r0 with
      | KronReply.frame G' Sui' Mvi' u' v' => u' ⬝ᵥ ((Sui' * G' * Mvi') *ᵥ v')
      | _ => 0
    prec := match r1 with
      | KronReply.prec S => S
      | _ => 0
    rot := match r2 with
      | KronReply.dir w => LogCov.treeRot k w
      | _ => 1 }

/-- Three-query causal Kronecker conditioning and dyadic butterfly algorithm using only `k`. -/
def kronAlg (k : ℕ) : Algorithm (Fin 3) (KronReply k) (KronOut k) where
  query t _ :=
    if t = 0 then 0 else if t = 1 then 1 else 2
  output T hist :=
    if hT : 3 ≤ T then
      kronDecode k (hist ⟨0, by omega⟩) (hist ⟨1, by omega⟩) (hist ⟨2, by omega⟩)
    else
      { logit := 0, prec := 0, rot := 1 }

/-- Exact 3-query attainability for `kronSpec` via `kron_inv`, `stream_pd`, and `tree_orth`. -/
theorem kronUpper : UpperBound kronSpec kronBudget := by
  refine ⟨kronAlg, fun (p : KronParam) hValid (inst : KronInst p.k)
      (o : Oracle Unit (Fin 3) (KronReply p.k)) hAdm ↦ ?_⟩
  dsimp only [kronSpec, kronBudget] at hValid hAdm ⊢
  rcases hValid with ⟨hRho, hLam⟩
  rcases hAdm with ⟨hAi, hBi, hS0, hMv, hAns0, hAns1, hAns2⟩
  have h0 : trace o () (kronAlg p.k) 3 ⟨0, by omega⟩ =
      KronReply.frame (inst.A * inst.G * inst.Bᵀ) (inst.Aiᵀ * inst.Sui * inst.Ai)
        (inst.Biᵀ * inst.Mvi * inst.Bi) (inst.A *ᵥ inst.u) (inst.B *ᵥ inst.v) := by
    have hP1 := trace_prefix o () (kronAlg p.k) 2 ⟨0, by omega⟩
    have hP0 := trace_prefix o () (kronAlg p.k) 1 ⟨0, by omega⟩
    have hL0 := trace_last o () (kronAlg p.k) 0
    rw [hP1, hP0, hL0]
    simpa [queryAt, kronAlg] using hAns0 0 ()
  have h1 : trace o () (kronAlg p.k) 3 ⟨1, by omega⟩ =
      KronReply.prec (p.rho • inst.S0 + inst.Mv + p.lam • (1 : Matrix _ _ ℝ)) := by
    have hP1 := trace_prefix o () (kronAlg p.k) 2 ⟨1, by omega⟩
    have hL1 := trace_last o () (kronAlg p.k) 1
    rw [hP1, hL1]
    simpa [queryAt, kronAlg] using hAns1 1 ()
  have h2 : trace o () (kronAlg p.k) 3 ⟨2, by omega⟩ = KronReply.dir inst.v := by
    have hL2 := trace_last o () (kronAlg p.k) 2
    rw [hL2]
    simpa [queryAt, kronAlg] using hAns2 2 ()
  have hRun : run o () (kronAlg p.k) 3 =
      { logit := (inst.A *ᵥ inst.u) ⬝ᵥ
          (((inst.Aiᵀ * inst.Sui * inst.Ai) * (inst.A * inst.G * inst.Bᵀ) *
            (inst.Biᵀ * inst.Mvi * inst.Bi)) *ᵥ (inst.B *ᵥ inst.v))
        prec := p.rho • inst.S0 + inst.Mv + p.lam • (1 : Matrix _ _ ℝ)
        rot := LogCov.treeRot p.k inst.v } := by
    have hOut : ∀ hist : Fin 3 → KronReply p.k,
        (kronAlg p.k).output 3 hist =
          kronDecode p.k (hist ⟨0, by omega⟩) (hist ⟨1, by omega⟩) (hist ⟨2, by omega⟩) :=
      fun hist ↦ by simp only [kronAlg, le_refl, ↓reduceDIte]
    rw [run, hOut, h0, h1, h2]
    rfl
  change (run o () (kronAlg p.k) 3).logit =
      inst.u ⬝ᵥ ((inst.Sui * inst.G * inst.Mvi) *ᵥ inst.v) ∧
    (run o () (kronAlg p.k) 3).prec.PosDef ∧
    ((run o () (kronAlg p.k) 3).rotᵀ * (run o () (kronAlg p.k) 3).rot = 1 ∧
      (run o () (kronAlg p.k) 3).rot * (run o () (kronAlg p.k) 3).rotᵀ = 1) ∧
    (run o () (kronAlg p.k) 3).rot *ᵥ inst.v =
      Real.sqrt (inst.v ⬝ᵥ inst.v) • Pi.single (0 : Fin (2 ^ p.k)) 1
  rw [hRun]
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact KronScreen.kron_inv inst.A inst.Ai inst.B inst.Bi inst.G inst.Sui inst.Mvi
      inst.u inst.v hAi hBi
  · exact KronScreen.stream_pd inst.S0 inst.Mv hS0 hMv hRho hLam
  · exact LogCov.tree_orth p.k inst.v
  · exact LogCov.tree_elim p.k inst.v

/-- Unconditional lower bound for `polarSpec` via `polar_fail` and `kron_blind`. -/
theorem polarLower : LowerBound polarSpec polarFloor := by
  intro make (p : PolarParam) hm T _
  dsimp only [polarSpec] at hm ⊢
  let inst : PolarInst p.m :=
    { A := Matrix.diagonal ![1, 2]
      polG := 1
      probe := ![0, 1]
      target := LogCov.bellVec p.m }
  let o : Oracle Unit (Fin p.m × Fin p.m) ℝ :=
    { answer := fun _ _ q ↦ inst.target q }
  refine ⟨inst, o, ⟨rfl, rfl, rfl, rfl, fun _ _ _ ↦ rfl⟩, ?_⟩
  intro hSucc
  rcases hSucc with hPol | ⟨ha, hb, hAlign⟩
  · have hFail := KronScreen.polar_fail
    dsimp only [inst] at hPol
    linarith [hFail.1, hFail.2]
  · have hBlind := LogCov.kron_blind hm (run o () (make p.m) T).a (run o () (make p.m) T).b ha hb
    dsimp only [inst] at hAlign
    exact not_lt_of_ge hBlind hAlign

end
end BauxResearch.Bench.KronAffine
