import BauxResearch.Bench.Template
import BauxResearch.Optimization.BayesOp
import BauxResearch.Forward.SinkhornRatio
import BauxResearch.Forward.Residual
import BauxResearch.Forward.NormSensitivity

/-!
# Sealed Setup for Multi-Step Drifting-Operator `0-W^T` Pullback Over Sinkhorn Residual Graphs

Defines `driftSpec`, a quantifier-isolated, minimizable `Setup` connecting:

1. `BauxResearch.Optimization.BayesOp.{op_ridge, op_drift, res_bound}`: transpose-free (`0-W^T`)
   ridge-regularized and drifting-operator dual identification across `L`-layer residual chains.
2. `BauxResearch.Forward.Transport.Residual.sinkhornEnergy`: finite-iteration Sinkhorn doubly
   stochastic residual energy certificate.
3. `BauxResearch.Forward.SinkhornRatio.sinkhornRatio`: multiplicative Sinkhorn ratio propagation.
4. `BauxResearch.Forward.NormSensitivity.stateBound`: source RMS-normalized residual stream state
   sensitivity.

The oracle reveals ONLY stale moments `(G₀, G₀ W₀ᵀ)` and fresh forward pairs `(X, W₁ X)` for the
probed layer `ℓ : Fin depth` (never `W₁ᵀ`), requiring total relative `L`-layer pullback error `≤ ε`
under ridge `λ` and operator drift `δ_W`.
-/

namespace BauxResearch.Bench.Setups.KaczDrift

noncomputable section

open Matrix
open scoped BigOperators
open BauxResearch.Bench
open BauxResearch.Optimization
open BauxResearch.Forward
open BauxResearch.Forward.Transport
open BauxResearch.Forward.MixingSensitivity

/-- Public architecture, Sinkhorn, drift, ridge, conditioning, and target-error parameters. -/
structure DriftPub where
  depth : ℕ
  streams : ℕ
  width : ℕ
  batch : ℕ
  iters : ℕ
  floor : ℝ
  factor : ℝ
  branch : ℝ
  rho : ℝ
  ridge : ℝ
  drift : ℝ
  gCap : ℝ
  wCap : ℝ
  mu : ℝ
  eps : ℝ

/-- Hidden `L`-layer Sinkhorn seeds, residual states, drifting operators, and probe batches. -/
structure DriftInst (p : DriftPub) where
  sink : Fin p.depth → Square p.streams
  sinkAlt : Fin p.depth → Square p.streams
  stateA : Fin p.depth → Rows p.streams p.width
  stateB : Fin p.depth → Rows p.streams p.width
  staleW : Fin p.depth → Matrix (Fin p.streams) (Fin p.streams) ℝ
  currW : Fin p.depth → Matrix (Fin p.streams) (Fin p.streams) ℝ
  staleG : Fin p.depth → Matrix (Fin p.streams) (Fin p.streams) ℝ
  probe : Fin p.depth → ℕ → Matrix (Fin p.streams) (Fin p.batch) ℝ

/-- Strictly `0-W^T` forward-pair reply for a single probed layer (never exposes `W₁ᵀ`). -/
structure DriftReply (u : DriftPub) where
  layer : Fin u.depth
  staleG : Matrix (Fin u.streams) (Fin u.streams) ℝ
  staleY : Matrix (Fin u.streams) (Fin u.streams) ℝ
  freshX : Matrix (Fin u.streams) (Fin u.batch) ℝ
  freshZ : Matrix (Fin u.streams) (Fin u.batch) ℝ

/-- Euclidean 2-norm `√(v ⬝ᵥ v)` on `Fin d → ℝ`. -/
def vecNorm {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  Real.sqrt (v ⬝ᵥ v)

/-- Residual branch scaling `c / (3 L (wCap + 1))` ensuring depth-independent `1 + c / L` cap. -/
def branchScale (p : DriftPub) : ℝ :=
  p.branch / (3 * (p.depth : ℝ) * (p.wCap + 1))

/-- Layer residual pullback operator `sinkhorn(M_ℓ) + β · Ŵ_ℓ` combining Sinkhorn transport with
the scaled branch operator. -/
def layerOp (p : DriftPub) (inst : DriftInst p)
    (what : Fin p.depth → Matrix (Fin p.streams) (Fin p.streams) ℝ) (ℓ : Fin p.depth) :
    Matrix (Fin p.streams) (Fin p.streams) ℝ :=
  sinkhorn p.iters p.floor (inst.sink ℓ) + branchScale p • what ℓ

/-- Explicit minimizable query budget in `(depth, drift, ridge, ε)` for `driftSpec`. -/
def driftBudget (p : DriftPub) : ℕ :=
  p.depth * Nat.ceil ((p.branch * Real.exp p.branch *
    (p.rho * p.gCap * p.drift + p.ridge * p.wCap)) / (p.mu * p.eps))

/-- Sealed multi-step drifting-operator `0-W^T` pullback setup over an `L`-layer Sinkhorn residual
graph targeting relative pullback error `≤ ε`. -/
def driftSpec : Setup.{0, 0, 0} where
  Public := DriftPub
  Params := DriftPub
  pub := fun p ↦ p
  Seed := fun _ ↦ Unit
  Inst := DriftInst
  Query := fun u ↦ Option (Fin u.depth)
  Reply := fun u ↦ Option (DriftReply u)
  Output := fun u ↦ Fin u.depth → Matrix (Fin u.streams) (Fin u.streams) ℝ
  valid := fun p ↦
    0 < p.depth ∧ 0 < p.streams ∧ 0 < p.width ∧ 0 < p.floor ∧ 1 ≤ p.factor ∧
      0 < p.branch ∧ 0 ≤ p.rho ∧ 0 < p.ridge ∧ 0 ≤ p.drift ∧ 0 ≤ p.gCap ∧
      0 < p.wCap ∧ 0 < p.mu ∧ 0 < p.eps ∧ p.eps ≤ p.branch * Real.exp p.branch
  admissible := fun p inst o ↦
    (∀ ℓ r c, 0 ≤ inst.sink ℓ r c) ∧
    (∀ ℓ, SinkhornRatio.Ratio p.factor (inst.sink ℓ) (inst.sinkAlt ℓ)) ∧
    (∀ ℓ, residual (sinkhorn p.iters p.floor (inst.sink ℓ)) ≤ p.branch / (3 * (p.depth : ℝ))) ∧
    (∀ ℓ, (inst.staleG ℓ).PosSemidef) ∧
    (∀ ℓ v,
      vecNorm ((inst.staleG ℓ * (inst.staleW ℓ - inst.currW ℓ)ᵀ) *ᵥ v) ≤
        p.gCap * p.drift * vecNorm v) ∧
    (∀ ℓ v, vecNorm ((inst.currW ℓ)ᵀ *ᵥ v) ≤ p.wCap * vecNorm v) ∧
    (∀ ℓ t u, p.mu * (u ⬝ᵥ u) ≤ u ⬝ᵥ ((inst.probe ℓ t * (inst.probe ℓ t)ᵀ) *ᵥ u)) ∧
    (∀ t s q, o.answer t s q = q.map fun ℓ ↦
      { layer := ℓ
        staleG := inst.staleG ℓ
        staleY := inst.staleG ℓ * (inst.staleW ℓ)ᵀ
        freshX := inst.probe ℓ t
        freshZ := inst.currW ℓ * inst.probe ℓ t })
  succeeds := fun p inst out ↦
    let A := layerOp p inst (fun ℓ ↦ (inst.currW ℓ)ᵀ)
    let B := layerOp p inst (out ())
    (∀ v : Fin p.streams → ℝ,
      vecNorm ((BayesOp.matProd p.depth A - BayesOp.matProd p.depth B) *ᵥ v) ≤
        p.eps * vecNorm v) ∧
    (∀ ℓ : Fin p.depth,
      SinkhornRatio.Ratio (p.factor ^ (4 ^ p.iters))
        (sinkhorn p.iters p.floor (inst.sink ℓ))
        (sinkhorn p.iters p.floor (inst.sinkAlt ℓ))) ∧
    (∀ ℓ : Fin p.depth,
      gridEnergy (fun stream col ↦
        Mixing.normState (inst.stateB ℓ) stream col -
          Mixing.normState (inst.stateA ℓ) stream col) ≤
        200000 * gridEnergy (fun stream col ↦
          inst.stateB ℓ stream col - inst.stateA ℓ stream col) +
        2 * NormSensitivity.scaleRadius (inst.stateA ℓ) (inst.stateB ℓ) ^ 2 *
          gridEnergy (inst.stateA ℓ))

end

end BauxResearch.Bench.Setups.KaczDrift
