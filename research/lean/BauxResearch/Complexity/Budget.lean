module

public import BauxResearch.Optimization.SublinearRmt
import Mathlib.Tactic

/-! Finite training budgets and the dense GEMMs in the RMT polar lowering.
The cost unit is one scalar arithmetic operation. Each multiply-add counts twice.
This excludes small SPD solves, casts, normalization, memory traffic and model work.
-/

@[expose] public section
namespace BauxResearch.Complexity.Budget

/-- Symbolic axes of the seven calls in `lower_ir.rs::rmt_polar`. -/
inductive Axis where
  | m | n | k
  deriving DecidableEq, Repr

open Axis

def calls : List (Axis × Axis × Axis) :=
  [(k, n, m), (k, k, n), (k, n, k), (m, n, k), (m, k, n), (k, k, m), (m, k, k)]

def extent (rows cols rank : Nat) : Axis → Nat
  | m => rows
  | n => cols
  | k => rank

def gemms (batch rows cols rank : Nat) : Nat :=
  let size := extent rows cols rank
  (calls.map fun (a, b, c) => 2 * batch * size a * size b * size c).sum

theorem workEq (batch rows cols rank : Nat) :
    gemms batch rows cols rank =
      batch * (6 * rank * rows * cols + 4 * rank ^ 2 * (rows + cols)) := by
  simp [gemms, calls, extent]
  ring

theorem squareWork (batch d rank : Nat) :
    gemms batch d d rank = 2 * batch * rank * d * (3 * d + 4 * rank) := by
  rw [workEq]
  ring

/-- Additional FP32 basis and shared identity allocated by alloc_rmt, excluding scratch. -/
def stateBytes (batch rows cols requested : Nat) : Nat :=
  let rank := max 1 (min (min requested rows) cols)
  4 * (batch * rows * rank + rank * rank)

#guard gemms 1 768 768 32 == 119537664
#guard stateBytes 2 768 16 32 == 99328

noncomputable section

def envelope (initial : ℝ) (factor drift : ℕ → ℝ) : ℕ → ℝ
  | 0 => initial
  | t + 1 => factor t * envelope initial factor drift t + drift t

/-- Only the transitions inside the observed horizon need to satisfy the inequality. -/
theorem pathBound (err factor drift : ℕ → ℝ) (steps : ℕ)
    (hf : ∀ t < steps, 0 ≤ factor t)
    (hs : ∀ t < steps, err (t + 1) ≤ factor t * err t + drift t) :
    err steps ≤ envelope (err 0) factor drift steps := by
  induction steps with
  | zero => exact le_refl _
  | succ t ih =>
    rw [envelope]
    have prev := ih (fun i hi => hf i (Nat.lt_succ_of_lt hi))
      (fun i hi => hs i (Nat.lt_succ_of_lt hi))
    exact (hs t (Nat.lt_succ_self t)).trans
      (add_le_add (mul_le_mul_of_nonneg_left prev (hf t (Nat.lt_succ_self t))) le_rfl)

/-- Recover the geometric horizon formula when both coefficients are constant. -/
theorem geometric (initial factor drift : ℝ) (steps : ℕ) :
    envelope initial (fun _ => factor) (fun _ => drift) steps =
      factor ^ steps * initial + drift * ∑ i ∈ Finset.range steps, factor ^ i := by
  induction steps with
  | zero => simp [envelope]
  | succ t ih =>
    rw [envelope, ih, Finset.sum_range_succ', pow_succ]
    simp only [pow_zero, pow_succ', ← Finset.mul_sum]
    ring

/-- A retrospective diagnostic. Fitting this quantity does not predict future drift. -/
def residual (err factor : ℕ → ℝ) (t : ℕ) : ℝ :=
  max 0 (err (t + 1) - factor t * err t)

theorem residualFits (err factor : ℕ → ℝ) (t : ℕ) (cap : ℝ) :
    residual err factor t ≤ cap ↔
      0 ≤ cap ∧ err (t + 1) ≤ factor t * err t + cap := by
  rw [residual, max_le_iff, sub_le_iff_le_add']

end
end BauxResearch.Complexity.Budget
