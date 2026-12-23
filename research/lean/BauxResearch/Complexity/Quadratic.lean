module

public import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring

/-!
# Shared quadratic expansion

Count calls to the real inner product, including self products. Scalar arithmetic,
allocation, elaboration and kernel reduction are outside this model.
-/

@[expose] public section
namespace BauxResearch.Complexity.Quadratic
noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The relative-error descent rate is at most one whenever the PL constant is
bounded by the smoothness constant. -/
theorem rateBound {a μ L : ℝ} (hμ : 0 < μ) (hμL : μ ≤ L) (hL : 0 < L) :
    (1 - a ^ 2) * μ / L ≤ 1 :=
  (div_le_one hL).mpr ((mul_le_of_le_one_left hμ.le (sub_le_self 1 (sq_nonneg a))).trans hμL)

abbrev Gram := ℝ × ℝ × ℝ
abbrev Weights := ℝ × ℝ

def expand (g : Gram) (w : Weights) : ℝ :=
  w.1 ^ 2 * g.1 + 2 * w.1 * w.2 * g.2.1 + w.2 ^ 2 * g.2.2

def entries (x y : E) : Gram := (inner ℝ x x, inner ℝ x y, inner ℝ y y)

theorem scaled (x y : E) (a b : ℝ) :
    ‖a • x + b • y‖ ^ 2 = expand (entries x y) (a, b) := by
  rw [norm_add_sq_real, inner_smul_left, inner_smul_right, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
  simp only [expand, entries, real_inner_self_eq_norm_sq, conj_trivial]
  ring

/-- One tick per call, following the operation-count approach of Nipkow (ITP 2015). -/
def probe (x y : E) : StateM ℕ ℝ := fun n ↦ (inner ℝ x y, n + 1)

def gram (x y : E) : StateM ℕ Gram := do
  let xx ← probe x x
  let xy ← probe x y
  let yy ← probe y y
  return (xx, xy, yy)

def separate (x y : E) : List Weights → StateM ℕ (List ℝ)
  | [] => pure []
  | w :: ws => do
    let g ← gram x y
    let rest ← separate x y ws
    return expand g w :: rest

def shared (x y : E) : List Weights → StateM ℕ (List ℝ)
  | [] => pure []
  | w :: ws => do
    let g ← gram x y
    return (w :: ws).map (expand g)

def target (x y : E) (w : Weights) : ℝ := ‖w.1 • x + w.2 • y‖ ^ 2

theorem direct (x y : E) (ws : List Weights) (n : ℕ) :
    (separate x y ws).run n = (ws.map (target x y), n + 3 * ws.length) := by
  induction ws generalizing n with
  | nil => rfl
  | cons w ws ih =>
    change (expand (entries x y) w :: ((separate x y ws).run (n + 3)).1,
      ((separate x y ws).run (n + 3)).2) = _
    rw [ih]
    simp only [List.map_cons, target, scaled, List.length_cons, Prod.mk.injEq, true_and]
    omega

theorem reuse (x y : E) (ws : List Weights) (n : ℕ) :
    (shared x y ws).run n = (ws.map (target x y), n + 3 * min 1 ws.length) := by
  cases ws with
  | nil => rfl
  | cons w ws =>
    have h : target x y = expand (entries x y) := by
      funext p
      exact scaled x y p.1 p.2
    rw [h]
    rfl

/-- Exact savings, including the empty batch and singleton boundary cases. -/
theorem savings (x y : E) (ws : List Weights) :
    (shared x y ws).run' 0 = (separate x y ws).run' 0 ∧
    ((shared x y ws).run 0).2 + 3 * (ws.length - 1) = ((separate x y ws).run 0).2 := by
  change ((shared x y ws).run 0).1 = ((separate x y ws).run 0).1 ∧ _
  rw [reuse, direct]
  exact ⟨rfl, by dsimp; omega⟩

/-- Reusing a Gram matrix pays off precisely from the second expansion onwards. -/
theorem cheaper (x y : E) (ws : List Weights) :
    ((shared x y ws).run 0).2 < ((separate x y ws).run 0).2 ↔ 2 ≤ ws.length := by
  have h := (savings x y ws).2
  omega

#print axioms scaled
#print axioms savings
#print axioms cheaper

end
end BauxResearch.Complexity.Quadratic
