module

public import BauxResearch.Codegen.TensorIr
public import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# Whole-program tensor compilation

Rules over pure stores and real contractions. Device rounding and the accuracy
of a generated program on a particular input are separate runtime obligations.
-/

@[expose] public section

namespace BauxResearch.Semantics.Synthesis

/-- A tensor store indexed by physical root and linear element. -/
abbrev Store := Nat → Nat → ℝ

/-- An effect summary after quotienting linear SSA successors by root. -/
structure Effect where
  reads : List Nat
  writes : List Nat
  run : Store → Store

/-- A write can depend only on declared inputs. Other roots are unchanged. -/
structure Valid (a : Effect) : Prop where
  frame (s : Store) (i : Nat) : i ∉ a.writes → a.run s i = s i
  localize (s t : Store) : (∀ i ∈ a.reads, s i = t i) →
    ∀ j ∈ a.writes, a.run s j = a.run t j

/-- Read-after-write, write-after-read and write-after-write exclusions. -/
structure Apart (a b : Effect) : Prop where
  left (i : Nat) : i ∈ a.reads → i ∉ b.writes
  right (i : Nat) : i ∈ b.reads → i ∉ a.writes
  both (i : Nat) : i ∈ a.writes → i ∉ b.writes

/-- Independent dispatches commute even when their read sets overlap. -/
theorem commute {a b : Effect} (va : Valid a) (vb : Valid b) (h : Apart a b)
    (s : Store) : b.run (a.run s) = a.run (b.run s) := by
  funext i
  by_cases ha : i ∈ a.writes
  · rw [vb.frame _ i (h.both i ha)]
    exact va.localize s (b.run s) (fun j hj ↦ (vb.frame s j (h.left j hj)).symm) i ha
  rw [va.frame _ i ha]
  by_cases hb : i ∈ b.writes
  · exact vb.localize (a.run s) s (fun j hj ↦ va.frame s j (h.right j hj)) i hb
  rw [vb.frame _ i hb, vb.frame _ i hb, va.frame _ i ha]

/-- Move a producer past all intervening dispatches in one phase.
The arbitrary continuation includes the reader and every later phase. -/
theorem sink {a : Effect} (va : Valid a) (span : List Effect)
    (hs : ∀ b ∈ span, Valid b ∧ Apart a b) (s : Store) (next : Store → Store) :
    next (span.foldl (fun t b ↦ b.run t) (a.run s)) =
      next (a.run (span.foldl (fun t b ↦ b.run t) s)) := by
  induction span generalizing s with
  | nil => rfl
  | cons b tail ih =>
    obtain ⟨vb, h⟩ := hs b (by simp)
    simp only [List.foldl_cons, commute va vb h]
    exact ih (fun c hc ↦ hs c (List.mem_cons_of_mem _ hc)) (b.run s)

/-- Matrices used by the generated single-batch contraction kernels. -/
abbrev Mat (m n : Nat) := Matrix (Fin m) (Fin n) ℝ

open BauxResearch.Codegen.TensorIr

/-- Read a contiguous rank-two matrix without padding. -/
def matrix (m n : Nat) (data : Nat → ℝ) : Mat m n :=
  Matrix.of fun i j ↦ data (i.val * n + j.val)

/-- Connect the existing flat UOp semantics to the matrix algebra used in search. -/
theorem contract (m k n : Nat) (s : Store) (i : Fin m) (j : Fin n) :
    gemmDenote m n k 1 false false false 0 1 2 1 none [] [] s 2 (i.val * n + j.val) =
      (matrix m k (s 0) * matrix k n (s 1)) i j := by
  have hn := Nat.zero_lt_of_lt j.isLt
  have hi : i.val * n + j.val < m * n := by
    calc
      _ < i.val * n + n := Nat.add_lt_add_left j.isLt _
      _ = (i.val + 1) * n := (Nat.succ_mul i.val n).symm
      _ ≤ _ := Nat.mul_le_mul_right n i.isLt
  have hd : (i.val * n + j.val) / n = i.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
  have hm : (i.val * n + j.val) % n = j.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
  simp [gemmDenote, gemmAidx, gemmBidx, hi, Nat.div_eq_of_lt hi, Nat.mod_eq_of_lt hi,
    hd, hm, matrix, Matrix.mul_apply]

variable {m k n p : Nat}

/-- Local rotation for matrix-chain search. It preserves the ordered operands. -/
theorem rotate (a : Mat m k) (b : Mat k n) (c : Mat n p) :
    (a * b) * c = a * (b * c) := Matrix.mul_assoc a b c

open scoped Matrix

/-- The two dot-product pullbacks are adjoint to the product differential. -/
theorem pullback (a da : Mat m k) (b db : Mat k n) (g : Mat m n) :
    Matrix.trace (gᵀ * (da * b + a * db)) =
      Matrix.trace ((g * bᵀ)ᵀ * da) + Matrix.trace ((aᵀ * g)ᵀ * db) := by
  rw [Matrix.mul_add, Matrix.trace_add, Matrix.transpose_mul, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.transpose_transpose,
    ← Matrix.mul_assoc gᵀ da b, Matrix.trace_mul_cycle, Matrix.mul_assoc gᵀ a db]

/-- Adjoint pullback for `Y = A * Bᵀ` (`GemmOp::Nt`). -/
theorem pullbackNt (a da : Mat m k) (b db : Mat n k) (g : Mat m n) :
    Matrix.trace (gᵀ * (da * bᵀ + a * dbᵀ)) =
      Matrix.trace ((g * b)ᵀ * da) + Matrix.trace ((gᵀ * a)ᵀ * db) := by
  rw [Matrix.mul_add, Matrix.trace_add]
  congr 1
  · rw [← Matrix.mul_assoc gᵀ da bᵀ, Matrix.trace_mul_cycle, Matrix.transpose_mul]
  · rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.transpose_mul, Matrix.trace_mul_comm,
      ← Matrix.mul_assoc, Matrix.trace_mul_cycle]

/-- Adjoint pullback for `Y = Aᵀ * B` (`GemmOp::Tn`). -/
theorem pullbackTn (a da : Mat k m) (b db : Mat k n) (g : Mat m n) :
    Matrix.trace (gᵀ * (daᵀ * b + aᵀ * db)) =
      Matrix.trace ((b * gᵀ)ᵀ * da) + Matrix.trace ((a * g)ᵀ * db) := by
  rw [Matrix.mul_add, Matrix.trace_add]
  congr 1
  · rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.transpose_transpose, Matrix.trace_mul_cycle,
      Matrix.transpose_mul, Matrix.transpose_transpose]
  · rw [← Matrix.mul_assoc gᵀ aᵀ db, Matrix.transpose_mul]

/-- Adjoint pullback for `Y = Aᵀ * Bᵀ` (`GemmOp::Tt`). -/
theorem pullbackTt (a da : Mat k m) (b db : Mat n k) (g : Mat m n) :
    Matrix.trace (gᵀ * (daᵀ * bᵀ + aᵀ * dbᵀ)) =
      Matrix.trace ((bᵀ * gᵀ)ᵀ * da) + Matrix.trace ((gᵀ * aᵀ)ᵀ * db) := by
  rw [Matrix.mul_add, Matrix.trace_add]
  congr 1
  · rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.transpose_transpose, Matrix.transpose_transpose,
      Matrix.trace_mul_cycle, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.transpose_transpose]
  · rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.transpose_transpose, Matrix.transpose_transpose,
      Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose,
      Matrix.trace_mul_comm, ← Matrix.mul_assoc, Matrix.trace_mul_cycle]

/-- Accumulating gradients over a broadcast dimension is the adjoint of expansion. -/
theorem broadcast (v : Fin m → ℝ) (g : Mat m n) :
    (∑ i, ∑ j, v i * g i j) = ∑ i, v i * ∑ j, g i j := by
  simp only [Finset.mul_sum]

/-- When a `0-W^T` Kaczmarz dual operator `v` satisfies `v = wᵀ`, the dual
transport `g * v` reproduces the exact adjoint pullback of `x * w`. -/
theorem pullbackDual (x dx : Mat m k) (w dw : Mat k n) (v : Mat n k) (g : Mat m n)
    (hv : v = wᵀ) :
    Matrix.trace (gᵀ * (dx * w + x * dw)) =
      Matrix.trace ((g * v)ᵀ * dx) + Matrix.trace ((xᵀ * g)ᵀ * dw) := by
  rw [hv]
  exact pullback x dx w dw g

/-- Composing two custom-VJP primitives with adjoint pullbacks yields an
exact adjoint pullback for their sequential composition. -/
theorem customComp
    (jf : Mat m k → Mat m n) (pf : Mat m n → Mat m k)
    (jg : Mat m n → Mat m p) (pg : Mat m p → Mat m n)
    (hf : ∀ (dx : Mat m k) (gy : Mat m n),
      Matrix.trace (gyᵀ * jf dx) = Matrix.trace ((pf gy)ᵀ * dx))
    (hg : ∀ (dy : Mat m n) (gz : Mat m p),
      Matrix.trace (gzᵀ * jg dy) = Matrix.trace ((pg gz)ᵀ * dy))
    (dx : Mat m k) (gz : Mat m p) :
    Matrix.trace (gzᵀ * jg (jf dx)) = Matrix.trace ((pf (pg gz))ᵀ * dx) := by
  rw [hg (jf dx) gz, hf dx (pg gz)]

/-- Residual skip fan-out `y = x + f(x)` pulls back as `g + pull_f(g)`. -/
theorem residualPull
    (jf : Mat m n → Mat m n) (pf : Mat m n → Mat m n)
    (hf : ∀ (dx g : Mat m n),
      Matrix.trace (gᵀ * jf dx) = Matrix.trace ((pf g)ᵀ * dx))
    (dx g : Mat m n) :
    Matrix.trace (gᵀ * (dx + jf dx)) = Matrix.trace ((g + pf g)ᵀ * dx) := by
  rw [Matrix.mul_add, Matrix.trace_add, hf dx g, Matrix.transpose_add, Matrix.add_mul,
    Matrix.trace_add]

#print axioms commute
#print axioms sink
#print axioms contract
#print axioms rotate
#print axioms pullback
#print axioms pullbackNt
#print axioms pullbackTn
#print axioms pullbackTt
#print axioms broadcast
#print axioms pullbackDual
#print axioms customComp
#print axioms residualPull

end BauxResearch.Semantics.Synthesis
