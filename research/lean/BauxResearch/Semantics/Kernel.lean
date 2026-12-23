module

public import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.GroupWithZero.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Soundness of Modal GPU Kernel Launch Contracts

Formalizes the three core static invariants enforced by `baux::semantics::kernel`
across Metal 4 and `cuda-oxide` dispatches (`[Rag13]`, `[Til19]`, `[IBR+22]`, `[LWD+24]`):

1. **Exact power-of-two scale algebra** (`scale_matmul`, `scale_cancel`,
   `prescale_bounds`, `prescale_exact`): proves exact cancellation of
   prescaled FP16 readout probabilities (`2^14 = 16384`) and non-overflow / normal-range
   FP16 representability at `V = 262,144`.
2. **Intra-dispatch modal non-aliasing** (`conflict_symm`, `disjoint_overlap`,
   `disjoint_allowed`): proves that pairwise conflict-free slots permit arbitrary
   shared reads while excluding all intra-dispatch RAW, WAR, and WAW byte overlaps.
3. **Tile grid coverage completeness and minimality** (`grid_covers`, `grid_minimal`):
   proves ceiling tile counts derived from a `TileSchedule` cover every element without
   wasting empty boundary threadgroups.
-/

namespace BauxResearch.Semantics.Kernel

public section

section ScaleAlgebra

/-- Exact power-of-two scale factor `2^k` over `ℝ`. -/
noncomputable def scaleVal (k : ℤ) : ℝ := (2 : ℝ) ^ k

theorem scale_pos (k : ℤ) : 0 < scaleVal k :=
  zpow_pos (by norm_num : (0 : ℝ) < 2) k

theorem scale_add (a b : ℤ) : scaleVal (a + b) = scaleVal a * scaleVal b := by
  unfold scaleVal
  exact zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0) a b

/-- Exact scale conservation across a bilinear matmul (`sa + sb`). -/
theorem scale_matmul (sa sb : ℤ) (a b : ℝ) :
    (scaleVal sa * a) * (scaleVal sb * b) = scaleVal (sa + sb) * (a * b) := by
  rw [scale_add]
  ring

/-- Exact cancellation when a consumer unscales by `-k`. -/
theorem scale_cancel (k : ℤ) (x : ℝ) :
    (scaleVal k * x) * scaleVal (-k) = x := by
  have h : scaleVal k * scaleVal (-k) = 1 := by
    rw [← scale_add, add_neg_cancel]
    unfold scaleVal
    simp
  calc (scaleVal k * x) * scaleVal (-k)
      = (scaleVal k * scaleVal (-k)) * x := by ring
    _ = 1 * x := by rw [h]
    _ = x := one_mul x

/-- Exact readout gradient invariance under `2^k` probability prescaling. -/
theorem prescale_exact (k : ℤ) (xp xy : ℝ) :
    (scaleVal k * xp - scaleVal k * xy) * scaleVal (-k) = xp - xy := by
  have h : scaleVal k * xp - scaleVal k * xy = scaleVal k * (xp - xy) := by ring
  rw [h, scale_cancel]

/-- Exact IEEE-754 FP16 range guarantee for `k = 14` (`2^14 = 16384`):
all probabilities `p ∈ [0, 1]` stay strictly below FP16 max finite (`65504`),
and uniform `1 / 262144` maps to `1 / 16`, well above FP16 smallest normal (`2^-14`). -/
theorem prescale_bounds (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    0 ≤ scaleVal 14 * p ∧ scaleVal 14 * p ≤ 16384 ∧ scaleVal 14 * p < 65504 ∧
      scaleVal 14 * ((1 : ℝ) / 262144) = 1 / 16 ∧
      (1 : ℝ) / 16 ≥ scaleVal (-14) := by
  have h14 : scaleVal 14 = 16384 := by unfold scaleVal; norm_num
  have hm14 : scaleVal (-14) = 1 / 16384 := by unfold scaleVal; norm_num
  rw [h14, hm14]
  refine ⟨by linarith, by linarith, by linarith, by norm_num, by norm_num⟩

end ScaleAlgebra

section ModalAliasing

/-- Byte-span access descriptor mirroring `baux::semantics::hazard::Access`. -/
structure SlotSpan where
  buf : ℕ
  lo : ℕ
  hi : ℕ
  write : Bool
  deriving DecidableEq, Repr

/-- Half-open byte-span overlap (`[lo1, hi1) ∩ [lo2, hi2) ≠ ∅`). -/
def spansOverlap (a b : SlotSpan) : Prop :=
  a.lo < a.hi ∧ b.lo < b.hi ∧ a.lo < b.hi ∧ b.lo < a.hi

/-- Intra-dispatch RAW / WAR / WAW conflict predicate. -/
def slotConflict (a b : SlotSpan) : Prop :=
  a.buf = b.buf ∧ (a.write = true ∨ b.write = true) ∧ spansOverlap a b

theorem slot_symm (a b : SlotSpan) : slotConflict a b ↔ slotConflict b a := by
  unfold slotConflict spansOverlap
  constructor <;> rintro ⟨hb, hw, h1, h2, h3, h4⟩
  · exact ⟨hb.symm, hw.symm, h2, h1, h4, h3⟩
  · exact ⟨hb.symm, hw.symm, h2, h1, h4, h3⟩

/-- Shared reads on overlapping spans never conflict. -/
theorem disjoint_allowed (a b : SlotSpan) (ha : a.write = false) (hb : b.write = false) :
    ¬ slotConflict a b := by
  unfold slotConflict
  rintro ⟨_, hw | hw, _⟩ <;> simp_all

/-- Pairwise non-aliasing contract across all bound slots of a dispatch. -/
def disjointSlots (slots : List SlotSpan) : Prop :=
  ∀ i j (hi : i < slots.length) (hj : j < slots.length),
    i ≠ j → ¬ slotConflict slots[i] slots[j]

/-- No byte written by slot `i` lies inside any other bound slot `j ≠ i` on the same buffer. -/
theorem disjoint_overlap (slots : List SlotSpan) (hdisj : disjointSlots slots)
    {i j : ℕ} (hi : i < slots.length) (hj : j < slots.length) (hne : i ≠ j)
    (hwr : slots[i].write = true) (hbuf : slots[i].buf = slots[j].buf) :
    ∀ byte : ℕ,
      ¬ (slots[i].lo ≤ byte ∧ byte < slots[i].hi ∧ slots[j].lo ≤ byte ∧ byte < slots[j].hi) := by
  intro byte ⟨h1, h2, h3, h4⟩
  apply hdisj i j hi hj hne
  exact ⟨hbuf, Or.inl hwr, by omega, by omega, by omega, by omega⟩

end ModalAliasing

section TileGrid

/-- Ceiling tile count `(n + tile - 1) / tile`. -/
def divCeil (n tile : ℕ) : ℕ := (n + tile - 1) / tile

/-- Ceiling tiling covers all `n` elements for every positive tile extent. -/
theorem grid_covers (n tile : ℕ) (ht : 0 < tile) : n ≤ divCeil n tile * tile := by
  unfold divCeil
  by_cases hn : n = 0
  · subst hn; simp
  · have h1 : n + tile - 1 = (n - 1) + tile := by omega
    rw [h1]
    have hdiv := Nat.div_add_mod (n - 1 + tile) tile
    have hmod := Nat.mod_lt (n - 1 + tile) ht
    rw [Nat.mul_comm] at hdiv
    omega

/-- Ceiling tiling allocates zero superfluous full empty tiles when `n > 0`. -/
theorem grid_minimal (n tile : ℕ) (hn : 0 < n) (ht : 0 < tile) :
    (divCeil n tile - 1) * tile < n := by
  unfold divCeil
  have hge : 1 ≤ (n + tile - 1) / tile := by
    rw [Nat.le_div_iff_mul_le ht]
    omega
  have hmul : ((n + tile - 1) / tile - 1) * tile = ((n + tile - 1) / tile) * tile - tile := by
    rw [Nat.sub_mul, one_mul]
  rw [hmul]
  have hle : ((n + tile - 1) / tile) * tile ≤ n + tile - 1 := by
    rw [Nat.mul_comm]
    exact Nat.mul_div_le (n + tile - 1) tile
  omega

end TileGrid

end

end BauxResearch.Semantics.Kernel
