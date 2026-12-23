import BauxResearch.Bench.Template
import BauxResearch.Optimization.NoDim
import BauxResearch.Optimization.SpatialSuboptimality

/-!
# Sealed Setups for Affine Reproduction Barrier and Sublevel Potential Drift

Defines the quantifier-isolated benchmark specifications for `NoDim` and `SpatialSuboptimality`:

* `affineSpec`: Full-ambient-space `E` affine reproduction setup where an adaptive causal
  algorithm queries points `x_t ∈ E`, observes scalar values `a(x_t) + b`, and attempts exact
  affine reproduction across all `q ∈ E`.
* `sublvlSpec`: Measure-theoretic `(1+1)` sublevel potential-drift hitting setup where a
  parameter-free causal optimizer queries candidate evaluations under a guarded commit rule
  and contracts `spatialSuboptimality` until `Phi T ≤ log eps`.
-/

namespace BauxResearch.Bench.DimSurf

noncomputable section

open MeasureTheory BauxResearch.Bench BauxResearch.Optimization

/-- Public ambient finite-dimensional real vector space for `affineSpec`. -/
structure SpacePub : Type 1 where
  E : Type 0
  addGrp : AddCommGroup E
  modR : Module ℝ E
  finDim : Module.Finite ℝ E

/-- Wrapper type carrying the bundled finite-dimensional real vector space structure. -/
def Space (u : SpacePub) : Type 0 := u.E

instance (u : SpacePub) : AddCommGroup (Space u) := u.addGrp
instance (u : SpacePub) : Module ℝ (Space u) := u.modR
instance (u : SpacePub) : Module.Finite ℝ (Space u) := u.finDim

/-- Hidden affine functional `x ↦ lin x + bias` on `Space u`. -/
structure AffineInst (u : SpacePub) where
  lin : Space u →ₗ[ℝ] ℝ
  bias : ℝ

/-- Sealed setup for exact affine reproduction over any finite-dimensional real vector space `E`.
Any causal algorithm querying fewer than `finrank ℝ E + 1` points fails. -/
def affineSpec : Setup.{1, 0, 0} where
  Public := SpacePub
  Params := SpacePub
  pub u := u
  Seed _ := Unit
  Inst u := AffineInst u
  Query u := Space u
  Reply _ := ℝ
  Output u := Space u → ℝ
  valid _ := True
  admissible _ inst o := ∀ t s x, o.answer t s x = inst.lin x + inst.bias
  succeeds _ inst out := ∀ q, out () q = inst.lin q + inst.bias

/-- Exact ambient-dimension lower bound floor `finrank ℝ E + 1` for `affineSpec`. -/
def affineFloor (u : SpacePub) : ℕ :=
  Module.finrank ℝ (Space u) + 1

/-- Public state space, initial incumbent, and commit margin for `sublvlSpec`. -/
structure SublvlPub : Type 1 where
  State : Type 0
  meas : MeasurableSpace State
  x0 : State
  margin : ℝ

/-- Wrapper type carrying the bundled measurable space structure for `sublvlSpec`. -/
def SublvlState (u : SublvlPub) : Type 0 := u.State

instance (u : SublvlPub) : MeasurableSpace (SublvlState u) := u.meas

/-- Hidden parameter tuple for `sublvlSpec`: dimension `d`, initial volume `V0`, target `eps`,
and log-volume drift constant `c`. -/
structure SublvlParam : Type 1 where
  pub : SublvlPub
  d : ℕ
  V0 : ℝ
  eps : ℝ
  c : ℝ

/-- Hidden instance for `sublvlSpec`: measure `mu`, objective `f`, proposal kernel `cand`,
and log-volume potential `phi`. -/
structure SublvlInst (p : SublvlParam) where
  mu : Measure (SublvlState p.pub)
  f : SublvlState p.pub → ℝ
  cand : ℕ → SublvlState p.pub → SublvlState p.pub
  phi : ℕ → ℝ

/-- Guarded `(1+1)` objective-commit trajectory starting from `u.x0`. -/
def commitPath (u : SublvlPub) (f : SublvlState u → ℝ)
    (cand : ℕ → SublvlState u → SublvlState u) : ℕ → SublvlState u
  | 0 => u.x0
  | t + 1 =>
      let prev := commitPath u f cand t
      EnnCommit.objectiveCommit f prev (cand t prev) u.margin

/-- Sealed setup for measure-theoretic sublevel contraction and log-volume hitting time
under guarded `(1+1)` objective commit (`Akimoto et al., arXiv:2009.08647`). -/
def sublvlSpec : Setup.{1, 0, 0} where
  Public := SublvlPub
  Params := SublvlParam
  pub p := p.pub
  Seed _ := Unit
  Inst p := SublvlInst p
  Query u := SublvlState u
  Reply u := SublvlState u × ℝ × ℝ
  Output u := SublvlState u
  valid p := 0 ≤ p.pub.margin ∧ 0 < p.d ∧ 0 < p.V0 ∧ 0 < p.eps ∧ 0 < p.c
  admissible p inst o :=
    (∀ t s inc, o.answer t s inc = (inst.cand t inc, inst.f inc, inst.f (inst.cand t inc))) ∧
    inst.phi 0 = Real.log p.V0 ∧
    (∀ t, inst.phi (t + 1) - inst.phi t ≤ -(p.c / (p.d : ℝ)))
  succeeds p inst out :=
    SpatialSuboptimality.spatialSuboptimality inst.mu p.d inst.f (out ()) ≤
      SpatialSuboptimality.spatialSuboptimality inst.mu p.d inst.f p.pub.x0 ∧
    ∃ T : ℕ, out () = commitPath p.pub inst.f inst.cand T ∧ inst.phi T ≤ Real.log p.eps

/-- Dimension-linear hitting-time query budget `⌈(d / c) log (V0 / eps)⌉` for `sublvlSpec`. -/
def sublvlBudget (p : SublvlParam) : ℕ :=
  Nat.ceil (((p.d : ℝ) / p.c) * Real.log (p.V0 / p.eps))

end
end BauxResearch.Bench.DimSurf
