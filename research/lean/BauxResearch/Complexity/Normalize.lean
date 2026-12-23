module

public import BauxResearch.Complexity.Quadratic
public import Mathlib.Tactic.Ring

/-! Normalize squared norms of linear combinations in real inner-product spaces. -/

public section
namespace BauxResearch.Complexity.Quadratic

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem addRight (x y : E) (b : ℝ) :
    ‖x + b • y‖ ^ 2 = expand (entries x y) (1, b) := by
  simpa only [one_smul] using scaled x y 1 b

theorem addLeft (x y : E) (a : ℝ) :
    ‖a • x + y‖ ^ 2 = expand (entries x y) (a, 1) := by
  simpa only [one_smul] using scaled x y a 1

/-- Expand squared norms of scaled sums and differences, then close polynomial
equalities or conjunctions of them. The caller unfolds any domain-specific definitions. -/
scoped macro "quad_norm" : tactic =>
  `(tactic| (
    simp -failIfUnchanged only [sub_eq_add_neg, ← neg_smul, scaled] <;>
    simp only [addRight, addLeft, expand, entries,
      real_inner_self_eq_norm_sq, div_eq_mul_inv, mul_inv_rev, ← inv_pow]
    (repeat' apply And.intro) <;> ring1))

/-- Squared error after a step, with the direction first in the inner product. -/
theorem stepSq (x y : E) (a : ℝ) :
    ‖x - a • y‖ ^ 2 = ‖x‖ ^ 2 - 2 * a * inner ℝ y x + a ^ 2 * ‖y‖ ^ 2 := by
  rw [real_inner_comm x y]
  quad_norm

example (x y : E) (a b : ℝ) :
    ‖a • x + b • y‖ ^ 2 + ‖a • x - b • y‖ ^ 2 =
      2 * (a ^ 2 * ‖x‖ ^ 2 + b ^ 2 * ‖y‖ ^ 2) := by
  quad_norm

example (x y : E) (a : ℝ) :
    ‖x - a • y‖ ^ 2 + ‖a • x + y‖ ^ 2 = (1 + a ^ 2) * (‖x‖ ^ 2 + ‖y‖ ^ 2) := by
  quad_norm

end BauxResearch.Complexity.Quadratic
