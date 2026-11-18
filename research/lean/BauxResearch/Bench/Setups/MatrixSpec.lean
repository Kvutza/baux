import BauxResearch.Bench.Template
import BauxResearch.Optimization.HyperFaml
import BauxResearch.Optimization.MetricPolar
import BauxResearch.Optimization.SecantOnline

/-!
# Sealed Setups for Hyperbolic FAML, Adaptive Accumulators, and Online Dead-Zone Kaczmarz

Defines three quantifier-isolated `Setup` specifications covering `HyperFaml`, `MetricPolar`, and
`SecantOnline`:

1. `famlSpec`: Scale-free noncommutative hyperbolic FAML matrix-optimization setup with curvature
   whitening (`HyperFaml.optfaml_reg`, `HyperFaml.faml_feas`, `MetricPolar.whiten_quad`).
2. `adaptSpec`: Output-only adaptive accumulator setup on left-smooth `2 × 2` Hessians
   (`HyperFaml.adapt_counter`).
3. `kaczSpec`: Online dead-zone RKHS Kaczmarz setup with bounded mistake count and noise-robust
   tilted-cone certificates (`SecantOnline.kacz_noisy`, `SecantOnline.kacz_count`,
   `SecantOnline.cone_cert`).
-/

namespace BauxResearch.Bench.Setups.MatrixSpec

noncomputable section

open Matrix
open scoped BigOperators RealInnerProductSpace Classical
open BauxResearch.Bench
open BauxResearch.Optimization

/-! ### 1. Scale-Free Noncommutative Hyperbolic FAML Setup (`HyperFaml`, `MetricPolar`) -/

/-- Public dimensions, horizon, radius, initial SPD accumulator, and curvature metrics. -/
structure FamlPub where
  m : ℕ
  n : ℕ
  horizon : ℕ
  rad : ℝ
  init : Matrix (Fin m) (Fin m) ℝ
  pLeft : Matrix (Fin m) (Fin m) ℝ
  pRight : Matrix (Fin n) (Fin n) ℝ

/-- Hidden adversarial stream of matrix gradients `G_t ∈ ℝ^{m × n}`. -/
structure FamlInst (p : FamlPub) where
  grad : ℕ → Matrix (Fin p.m) (Fin p.n) ℝ

/-- Canonical left-Gram accumulator `M_t = M_0 + ∑_{s < t} G_s G_sᵀ`. -/
def famlAcc (p : FamlPub) (G : ℕ → Matrix (Fin p.m) (Fin p.n) ℝ) (t : ℕ) :
    Matrix (Fin p.m) (Fin p.m) ℝ :=
  p.init + ∑ s ∈ Finset.range t, G s * (G s)ᵀ

/-- Horizon query budget `T = p.horizon` for `famlSpec`. -/
def famlBudget (p : FamlPub) : ℕ := p.horizon

/-- Sealed scale-free noncommutative hyperbolic FAML matrix-optimization setup. -/
def famlSpec : Setup.{0, 0, 0} where
  Public := FamlPub
  Params := FamlPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := FamlInst
  Query := fun u ↦ Matrix (Fin u.m) (Fin u.n) ℝ
  Reply := fun u ↦ Matrix (Fin u.m) (Fin u.n) ℝ
  Output := fun u ↦ Fin u.horizon → Matrix (Fin u.m) (Fin u.n) ℝ
  valid := fun p ↦ 0 < p.rad ∧ p.init.PosDef ∧ p.pLeft.PosDef ∧ p.pRight.PosDef
  admissible := fun _ inst o ↦ ∀ t s q, o.answer t s q = inst.grad t
  succeeds := fun p inst out ↦
    let Δ := out ()
    (∀ t : Fin p.horizon,
      ((p.rad ^ 2) • (1 : Matrix (Fin p.m) (Fin p.m) ℝ) - Δ t * (Δ t)ᵀ).PosSemidef) ∧
    (∀ (hM0 : p.init.PosDef) (hMT : (famlAcc p inst.grad p.horizon).PosDef)
      (U : Matrix (Fin p.m) (Fin p.n) ℝ),
      ((p.rad ^ 2) • (1 : Matrix (Fin p.m) (Fin p.m) ℝ) - U * Uᵀ).PosSemidef →
        ∑ t : Fin p.horizon, MetricPolar.frobInner (inst.grad t.val) (Δ t - U) ≤
          HyperFaml.phiSq * p.rad * (MetricPolar.matSqrt hMT).trace -
            ((1 + Real.sqrt 5) / 2) * p.rad * (MetricPolar.matSqrt hM0).trace) ∧
    (∀ (hL : p.pLeft.PosDef) (hR : p.pRight.PosDef) (t : Fin p.horizon),
      MetricPolar.curvQuad p.pLeft p.pRight (inst.grad t.val) (Δ t) =
        MetricPolar.cgtpQuad (MetricPolar.whitenGrad hL hR (inst.grad t.val))
          (MetricPolar.whitenStep hL hR (Δ t)))

/-! ### 2. Output-Only Adaptive Accumulator Setup (`HyperFaml`) -/

/-- Scale parameter `λ > 0` and query horizon ceiling `cap > 0` for `adaptSpec`. -/
structure AdaptParam where
  lam : ℝ
  cap : ℕ

/-- Left-smooth `2 × 2` Hessian, majorizer `L_mat`, unit step `δ`, and accumulator root. -/
structure AdaptInst (p : AdaptParam) where
  hess : Matrix (Fin 2) (Fin 2) ℝ
  lmat : Matrix (Fin 2) (Fin 2) ℝ
  step : Matrix (Fin 2) (Fin 2) ℝ
  sqM : ℕ → Matrix (Fin 2) (Fin 2) ℝ

/-- Query-horizon floor for `adaptSpec` (failure holds at every `T < cap`). -/
def adaptFloor (p : AdaptParam) : ℕ := p.cap

/-- Sealed output-only adaptive accumulator setup requiring strictly positive stabilization. -/
def adaptSpec : Setup.{0, 0, 0} where
  Public := ℝ
  Params := AdaptParam
  pub := AdaptParam.lam
  Seed := fun _ ↦ Unit
  Inst := AdaptInst
  Query := fun _ ↦ Matrix (Fin 2) (Fin 2) ℝ
  Reply := fun _ ↦ Matrix (Fin 2) (Fin 2) ℝ
  Output := fun _ ↦ ℕ
  valid := fun p ↦ 0 < p.lam ∧ 0 < p.cap
  admissible := fun p inst o ↦
    (∀ V : Matrix (Fin 2) (Fin 2) ℝ,
      |(Vᵀ * inst.hess * V).trace| ≤ (Vᵀ * inst.lmat * V).trace) ∧
    MetricPolar.frobSq inst.step = 1 ∧
    (∀ t : ℕ, inst.sqM t * inst.sqM t =
      (t : ℝ) • ((inst.hess * inst.step) * (inst.hess * inst.step)ᵀ)) ∧
    (∀ t : ℕ, (inst.sqM t).trace = Real.sqrt ((t : ℝ) * p.lam)) ∧
    (∀ t s q, o.answer t s q = inst.sqM t)
  succeeds := fun _ inst out ↦
    0 < ∑ t ∈ Finset.range (out ()), (inst.stepᵀ * inst.sqM t * inst.step).trace

/-! ### 3. Online Dead-Zone RKHS Kaczmarz Setup (`SecantOnline`) -/

/-- Public Hilbert space, horizon, noise radius `η`, target norm bound `B`, and margin `ε`. -/
structure KaczPub where
  H : Type
  [norm : NormedAddCommGroup H]
  [inner : InnerProductSpace ℝ H]
  horizon : ℕ
  eta : ℝ
  bound : ℝ
  eps : ℝ

/-- Hidden RKHS target `f`, nonzero feature stream `φ_t`, and noisy evaluations `y_t`. -/
structure KaczInst (p : KaczPub) where
  target : p.H
  feat : ℕ → p.H
  obs : ℕ → ℝ

/-- Horizon query budget `T = p.horizon` for `kaczSpec`. -/
def kaczBudget (p : KaczPub) : ℕ := p.horizon

/-- Sealed online dead-zone RKHS Kaczmarz setup requiring mistake bound and tilted-cone certs. -/
def kaczSpec : Setup.{1, 0, 0} where
  Public := KaczPub
  Params := KaczPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := KaczInst
  Query := fun u ↦ u.H
  Reply := fun u ↦ u.H × ℝ
  Output := fun u ↦ (Fin (u.horizon + 1) → u.H) × Finset (Fin u.horizon)
  valid := fun p ↦ 0 ≤ p.eta ∧ 0 ≤ p.bound ∧ 0 < p.eps
  admissible := fun p inst o ↦
    letI := p.norm
    letI := p.inner
    ‖inst.target‖ ≤ p.bound ∧
    (∀ t, inst.feat t ≠ 0) ∧
    (∀ t, |inst.obs t - ⟪inst.target, inst.feat t⟫| ≤ p.eta) ∧
    (∀ t s q, o.answer t s q = (inst.feat t, inst.obs t))
  succeeds := fun p inst out ↦
    letI := p.norm
    letI := p.inner
    let res := out ()
    let fhat := res.1
    let active := res.2
    (∀ t : Fin p.horizon,
      t ∈ active ↔
        p.eps ≤
          |SecantOnline.deadZone (inst.obs t.val - ⟪fhat t.castSucc, inst.feat t.val⟫) p.eta| /
            ‖inst.feat t.val‖) ∧
    (active.card : ℝ) * p.eps ^ 2 ≤ p.bound ^ 2 ∧
    ‖inst.target - fhat (Fin.last p.horizon)‖ ≤ p.bound ∧
    ∀ (t : Fin p.horizon) (ψq : p.H),
      |⟪inst.target, ψq⟫ -
        (inst.obs t.val + ⟪fhat (Fin.last p.horizon), ψq⟫ -
          ⟪fhat (Fin.last p.horizon), inst.feat t.val⟫)| ≤
        p.bound * ‖ψq - inst.feat t.val‖ + p.eta

end

end BauxResearch.Bench.Setups.MatrixSpec
