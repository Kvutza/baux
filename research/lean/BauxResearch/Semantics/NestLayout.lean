module

public import Mathlib.Data.List.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Tactic

public section

/-!
# Categorical Foundations for CuTe Layouts (`[CSV26]`)

Formalizes flat layouts, colexicographic evaluation, column-major strides,
and morphisms in the category `Nest` (flat tuple morphisms `S → T`) from
Carlisle, Shah, Stern, and VanKoughnett (2026), *Categorical Foundations
for CuTe Layouts*, `arXiv:2601.05972` (`[CSV26]`).
-/

namespace BauxResearch.Semantics.NestLayout

/-- Positive-integer tuple representing a flat shape `S = (s_0, ..., s_{m-1})`. -/
abbrev Shape := List Nat

/-- Stride tuple `D = (d_0, ..., d_{m-1})`. -/
abbrev Stride := List Nat

/-- A flat layout `L = S : D` (`[CSV26]`, Definition 2.1.1). -/
structure FlatLayout where
  shape : Shape
  stride : Stride
  hLen : shape.length = stride.length
  hPos : ∀ s ∈ shape, 0 < s

/-- Total number of logical elements `size(S) = ∏ s_i`. -/
def shapeSize : Shape → Nat
  | [] => 1
  | s :: ss => s * shapeSize ss

theorem shapesz_pos (S : Shape) (hPos : ∀ s ∈ S, 0 < s) : 0 < shapeSize S := by
  induction S with
  | nil => simp [shapeSize]
  | cons s ss ih =>
    simp only [shapeSize]
    exact Nat.mul_pos (hPos s (by simp)) (ih (fun x hx => hPos x (by simp [hx])))

/-- Colexicographic evaluation of a flat layout `(s_0, ..., s_{m-1}) : (d_0, ..., d_{m-1})`
at linear index `idx` (`[CSV26]`, Definition 2.1.4). -/
def evalRaw : Shape → Stride → Nat → Nat
  | [], _, _ => 0
  | _, [], _ => 0
  | s :: ss, d :: ds, idx => (idx % s) * d + evalRaw ss ds (idx / s)

/-- Evaluate a `FlatLayout` at linear index `idx`. -/
def FlatLayout.eval (L : FlatLayout) (idx : Nat) : Nat :=
  evalRaw L.shape L.stride idx

/-- Column-major stride tuple `(1, s_0, s_0*s_1, ...)` scaled by `acc`. -/
def colStrides (acc : Nat) : Shape → Stride
  | [] => []
  | s :: ss => acc :: colStrides (acc * s) ss

theorem colstr_len (acc : Nat) (S : Shape) :
    (colStrides acc S).length = S.length := by
  induction S generalizing acc with
  | nil => rfl
  | cons s ss ih => simp [colStrides, ih]

/-- Canonical column-major flat layout `S : (1, s_0, s_0*s_1, ...)` (`[CSV26]`, Def. 2.1.2). -/
def colMajor (S : Shape) (hPos : ∀ s ∈ S, 0 < s) : FlatLayout where
  shape := S
  stride := colStrides 1 S
  hLen := (colstr_len 1 S).symm
  hPos := hPos

/-- Scaled column-major evaluation equals `acc * idx` for `idx < shapeSize S`. -/
theorem eval_colstr (acc : Nat) (S : Shape) (hPos : ∀ s ∈ S, 0 < s)
    (idx : Nat) (hIdx : idx < shapeSize S) :
    evalRaw S (colStrides acc S) idx = acc * idx := by
  induction S generalizing acc idx with
  | nil =>
    simp only [shapeSize] at hIdx
    have h0 : idx = 0 := Nat.lt_one_iff.mp hIdx
    simp [evalRaw, h0]
  | cons s ss ih =>
    have hs : 0 < s := hPos s (by simp)
    have hss : ∀ x ∈ ss, 0 < x := fun x hx => hPos x (by simp [hx])
    simp only [shapeSize] at hIdx
    have hDiv : idx / s < shapeSize ss :=
      Nat.div_lt_of_lt_mul (Nat.mul_comm s (shapeSize ss) ▸ hIdx)
    simp only [evalRaw, colStrides]
    rw [ih (acc * s) hss (idx / s) hDiv]
    have hmod := Nat.div_add_mod idx s
    calc
      idx % s * acc + acc * s * (idx / s)
          = acc * (s * (idx / s) + idx % s) := by ring
      _ = acc * idx := by rw [hmod]

/-- Column-major layout is the identity map on `Fin (shapeSize S)` (`[CSV26]`). -/
theorem eval_colmaj (S : Shape) (hPos : ∀ s ∈ S, 0 < s)
    (idx : Nat) (hIdx : idx < shapeSize S) :
    (colMajor S hPos).eval idx = idx := by
  simp only [FlatLayout.eval, colMajor]
  rw [eval_colstr 1 S hPos idx hIdx, one_mul]

/-- Prefix product `∏_{k < j} T_k` of a target shape `T`. -/
def prefixProd : Shape → Nat → Nat
  | [], _ => 1
  | _, 0 => 1
  | t :: ts, j + 1 => t * prefixProd ts j

/-- A flat morphism `f : S → T` in `Nest` (`[CSV26]`, Chapter 3):
each mode `i` of `S` maps either to `none` (broadcast / stride `0`)
or to `some j` (target mode `j < T.length` with `S[i] = T[j]`). -/
@[ext]
structure TupleMorph (S T : Shape) where
  map : Fin S.length → Option (Fin T.length)
  hMatch : ∀ (i : Fin S.length) (j : Fin T.length),
    map i = some j → S[i] = T[j]

/-- Composition `g ∘ f : S → U` in `Nest` (`[CSV26]`, Main Theorem 2). -/
def TupleMorph.comp {S T U : Shape} (g : TupleMorph T U) (f : TupleMorph S T) :
    TupleMorph S U where
  map i := (f.map i).bind g.map
  hMatch i k hk := by
    cases hfi : f.map i with
    | none => simp [hfi] at hk
    | some j =>
      simp only [hfi, Option.bind_some] at hk
      exact (f.hMatch i j hfi).trans (g.hMatch j k hk)

/-- Identity morphism `id : S → S` in `Nest`. -/
def TupleMorph.id (S : Shape) : TupleMorph S S where
  map i := some i
  hMatch _ _ h := by cases h; rfl

theorem TupleMorph.comp_idl {S T : Shape} (f : TupleMorph S T) :
    (TupleMorph.id T).comp f = f := by
  cases f; ext i; simp [TupleMorph.comp, TupleMorph.id]

theorem TupleMorph.comp_idr {S T : Shape} (f : TupleMorph S T) :
    f.comp (TupleMorph.id S) = f := by
  cases f; ext i; simp [TupleMorph.comp, TupleMorph.id]

theorem TupleMorph.comp_assoc {S T U V : Shape}
    (h : TupleMorph U V) (g : TupleMorph T U) (f : TupleMorph S T) :
    (h.comp g).comp f = h.comp (g.comp f) := by
  ext i
  simp [TupleMorph.comp, Option.bind_assoc]

/-- Encoded stride of mode `i` under morphism `f : S → T`:
`0` if `f.map i = none`, else `prefixProd T j` if `f.map i = some j`. -/
def TupleMorph.modeStride {S T : Shape} (f : TupleMorph S T) (i : Fin S.length) : Nat :=
  match f.map i with
  | none => 0
  | some j => prefixProd T j.val

/-- Encoded flat layout `L_f` of a `TupleMorph f : S → T` (`[CSV26]`). -/
def TupleMorph.toLayout {S T : Shape} (f : TupleMorph S T)
    (hPos : ∀ s ∈ S, 0 < s) : FlatLayout where
  shape := S
  stride := List.ofFn f.modeStride
  hLen := by simp
  hPos := hPos

/-- Adjacent-mode coalesce invariance (`[CSV26]`, Proposition 2.4.1 / Main Theorem 3):
merging two consecutive modes `(s0, s1)` with strides `(d, s0 * d)` into a single
mode `s0 * s1` with stride `d` preserves `evalRaw` identically for every `idx`. -/
theorem eval_coal (s0 s1 d : Nat) (ss : Shape) (ds : Stride) (idx : Nat) :
    evalRaw (s0 :: s1 :: ss) (d :: (s0 * d) :: ds) idx =
      evalRaw ((s0 * s1) :: ss) (d :: ds) idx := by
  simp only [evalRaw]
  rw [Nat.div_div_eq_div_mul]
  have hmod : idx % (s0 * s1) = idx % s0 + s0 * ((idx / s0) % s1) := Nat.mod_mul
  rw [hmod]
  ring

end BauxResearch.Semantics.NestLayout

end
