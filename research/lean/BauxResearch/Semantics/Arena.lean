/-!
# Static arena planning, barrier-gated shared reuse, CTA splits, and shape anchors

This module formalizes the core soundness properties of `rust/crates/baux/semantics/src/arena.rs`:
1. Byte alignment (`alignUp`) monotonicity, divisibility, idempotence, and equivalence to the
   remainder-based formula in `arena.rs::align_up`.
2. Multi-lane execution liveness (`ArenaLane`, `LiveSpan`, `closeStep`, `liveOverlap`), including
   async copy/collective holdback and cross-lane isolation.
3. Static arena placement soundness (`ByteSpan`, `byteDisjoint`, `ValidPlacement`), proving
   simultaneous live ownership cannot collide on any byte address and stays strictly within `peak`.
4. Barrier-gated threadgroup shared-memory aliasing (`shared_legal`, mirroring CubeCL's
   `SharedLiveness` rule in `arena.rs::solve_shared`).
5. Race-free CTA row partitioning (`tileStart`, `disjoint_rows`, mirroring
   `DisjointSplit::rows`).
6. Exact integer-exponent shape bucketing (`next_2`, `anchorSize`, mirroring
   `arena.rs::anchor_size`) with zero overshoot on exact powers of two.
7. Late index-width lowering (`fits_bound`, mirroring `ViewSpec::fits_i32`).

The proofs model integer offset arithmetic and liveness intervals; device pointer provenance,
hardware memory consistency, and TLSF freelist pointer manipulation remain separate obligations.
-/

namespace BauxResearch.Semantics.Arena

/-! ## 1. Alignment -/

/-- Round `n` up to the next multiple of `align` (returning `n` unchanged when `align = 0`). -/
def alignUp (n align : Nat) : Nat :=
  if align = 0 then n else ((n + align - 1) / align) * align

/-- Rounding up by a positive alignment never decreases the size. -/
theorem align_ge (n align : Nat) (h : 0 < align) : n ≤ alignUp n align := by
  have hne : align ≠ 0 := Nat.ne_of_gt h
  simp only [alignUp, hne, ↓reduceIte]
  have hdiv := Nat.div_add_mod (n + align - 1) align
  have hmod := Nat.mod_lt (n + align - 1) h
  rw [Nat.mul_comm] at hdiv
  omega

/-- The result of `alignUp` is divisible by any positive alignment. -/
theorem align_dvd (n align : Nat) (h : 0 < align) : align ∣ alignUp n align := by
  have hne : align ≠ 0 := Nat.ne_of_gt h
  simp only [alignUp, hne, ↓reduceIte]
  exact Nat.dvd_mul_left align _

/-- Already-aligned sizes are fixed points of `alignUp`. -/
theorem align_idem (n align : Nat) (h : 0 < align) (hdvd : align ∣ n) :
    alignUp n align = n := by
  have hne : align ≠ 0 := Nat.ne_of_gt h
  simp only [alignUp, hne, ↓reduceIte]
  cases hdvd with
  | intro k hk =>
    subst hk
    have hsub : align * k + align - 1 = align * k + (align - 1) := by omega
    rw [hsub, Nat.mul_add_div h, Nat.div_eq_of_lt (by omega), Nat.add_zero, Nat.mul_comm]

/-- For `align > 1`, `alignUp` matches the remainder-based formula in `arena.rs::align_up`. -/
theorem align_rem (n align : Nat) (h : 1 < align) :
    alignUp n align = if n % align = 0 then n else n + (align - n % align) := by
  have hpos : 0 < align := by omega
  by_cases hrem : n % align = 0
  · simp only [hrem, ↓reduceIte]
    exact align_idem n align hpos (Nat.dvd_of_mod_eq_zero hrem)
  · simp only [hrem, ↓reduceIte]
    have hne : align ≠ 0 := Nat.ne_of_gt hpos
    simp only [alignUp, hne, ↓reduceIte]
    have hmodlt := Nat.mod_lt n hpos
    have hsplit : n = align * (n / align) + n % align := (Nat.div_add_mod n align).symm
    have hrew : n + align - 1 = align * (n / align + 1) + (n % align - 1) := by
      rw [Nat.mul_add, Nat.mul_one]
      omega
    have hremdiv : (n % align - 1) / align = 0 := Nat.div_eq_of_lt (by omega)
    rw [hrew, Nat.mul_add_div hpos, hremdiv, Nat.add_zero, Nat.mul_comm, Nat.mul_add, Nat.mul_one]
    omega

/-! ## 2. Multi-lane execution liveness -/

/-- Execution lane isolating compute scratch arenas from async copy and collective lanes. -/
inductive ArenaLane where
  | compute
  | copy
  | collective
  deriving Repr, DecidableEq

/-- Liveness interval `[first, last]` for one scratch buffer in a linearized schedule. -/
structure LiveSpan where
  id : Nat
  bytes : Nat
  first : Nat
  last : Nat
  lane : ArenaLane
  deriving Repr, DecidableEq

/-- Effective exclusive release step: `last + 1` on the compute lane, and
`last + 1 + (last - first + 1)` holdback on async copy and collective lanes. -/
def LiveSpan.closeStep (s : LiveSpan) : Nat :=
  match s.lane with
  | .compute => s.last + 1
  | .copy | .collective => s.last + 1 + (s.last - s.first + 1)

export LiveSpan (closeStep)

/-- Span `s` is live at execution step `t` under its half-open interval `[first, closeStep)`. -/
def LiveSpan.activeAt (s : LiveSpan) (t : Nat) : Prop :=
  s.first ≤ t ∧ t < s.closeStep

/-- Two non-empty spans overlap in liveness iff they share a lane and their half-open
intervals `[first, closeStep)` intersect. -/
def liveOverlap (a b : LiveSpan) : Prop :=
  0 < a.bytes ∧ 0 < b.bytes ∧ a.lane = b.lane ∧ a.first < b.closeStep ∧ b.first < a.closeStep

/-- Every span remains live strictly past its inclusive `last` step. -/
theorem close_last (s : LiveSpan) : s.last < s.closeStep := by
  unfold LiveSpan.closeStep
  cases s.lane <;> dsimp <;> omega

/-- Async copy and collective lanes enforce the full `last - first + 1` holdback window. -/
theorem async_ge (s : LiveSpan) (hasync : s.lane = .copy ∨ s.lane = .collective) :
    s.last + 1 + (s.last - s.first + 1) = s.closeStep := by
  cases hasync with
  | inl h => simp [LiveSpan.closeStep, h]
  | inr h => simp [LiveSpan.closeStep, h]

/-- Spans assigned to different execution lanes never overlap in liveness. -/
theorem lane_isolation (a b : LiveSpan) (hne : a.lane ≠ b.lane) : ¬ liveOverlap a b := by
  intro ⟨_, _, hlane, _, _⟩
  exact hne hlane

/-- Liveness overlap is symmetric. -/
theorem live_symm (a b : LiveSpan) : liveOverlap a b ↔ liveOverlap b a := by
  constructor <;> intro ⟨ha, hb, hlane, h1, h2⟩ <;> exact ⟨hb, ha, hlane.symm, h2, h1⟩

/-! ## 3. Static arena placement soundness -/

/-- Half-open byte interval `[offset, offset + bytes)` within an arena buffer. -/
structure ByteSpan where
  offset : Nat
  bytes : Nat
  deriving Repr, DecidableEq

/-- Byte address `p` is owned by the half-open interval `[s.offset, s.offset + s.bytes)`. -/
def ByteSpan.contains (s : ByteSpan) (p : Nat) : Prop :=
  s.offset ≤ p ∧ p < s.offset + s.bytes

/-- Two byte spans are disjoint (zero-byte spans are vacuously disjoint from every span). -/
def byteDisjoint (a b : ByteSpan) : Prop :=
  a.bytes = 0 ∨ b.bytes = 0 ∨ a.offset + a.bytes ≤ b.offset ∨ b.offset + b.bytes ≤ a.offset

/-- Byte disjointness is symmetric. -/
theorem byte_symm (a b : ByteSpan) : byteDisjoint a b ↔ byteDisjoint b a := by
  constructor
  · intro h
    cases h with
    | inl h => exact Or.inr (Or.inl h)
    | inr h =>
      cases h with
      | inl h => exact Or.inl h
      | inr h =>
        cases h with
        | inl h => exact Or.inr (Or.inr (Or.inr h))
        | inr h => exact Or.inr (Or.inr (Or.inl h))
  · intro h
    cases h with
    | inl h => exact Or.inr (Or.inl h)
    | inr h =>
      cases h with
      | inl h => exact Or.inl h
      | inr h =>
        cases h with
        | inl h => exact Or.inr (Or.inr (Or.inr h))
        | inr h => exact Or.inr (Or.inr (Or.inl h))

/-- Soundness certificate for a static arena placement, mirroring `ArenaPlan::verify`. -/
structure ValidPlacement {ι : Type u} (spans : ι → LiveSpan) (slots : ι → ByteSpan)
    (align peak : Nat) : Prop where
  alignPos : 0 < align
  bytesEq : ∀ i, (slots i).bytes = (spans i).bytes
  aligned : ∀ i, 0 < (slots i).bytes → align ∣ (slots i).offset
  withinPeak : ∀ i, 0 < (slots i).bytes → (slots i).offset + (slots i).bytes ≤ peak
  nonOverlap : ∀ i j, i ≠ j → liveOverlap (spans i) (spans j) → byteDisjoint (slots i) (slots j)

/-- In any valid placement, every byte `p` owned by an active span `i` at step `t` lies
strictly below `peak` and cannot simultaneously be owned by any distinct active span `j ≠ i`
in the same lane at step `t`. -/
theorem no_conflict {ι : Type u} {spans : ι → LiveSpan} {slots : ι → ByteSpan}
    {align peak : Nat} (hvalid : ValidPlacement spans slots align peak)
    {i : ι} {t p : Nat}
    (hact : (spans i).activeAt t)
    (hown : (slots i).contains p) :
    p < peak ∧
      ∀ j, j ≠ i → (spans j).lane = (spans i).lane → (spans j).activeAt t →
        ¬ (slots j).contains p := by
  have hiPos : 0 < (slots i).bytes := by
    unfold ByteSpan.contains at hown
    omega
  have hpPeak : p < peak := by
    have hfit := hvalid.withinPeak i hiPos
    unfold ByteSpan.contains at hown
    omega
  refine ⟨hpPeak, ?_⟩
  intro j hne hlane hactj hownj
  have hjPos : 0 < (slots j).bytes := by
    unfold ByteSpan.contains at hownj
    omega
  have hiSpanPos : 0 < (spans i).bytes := by
    rw [← hvalid.bytesEq i]
    exact hiPos
  have hjSpanPos : 0 < (spans j).bytes := by
    rw [← hvalid.bytesEq j]
    exact hjPos
  have hlive : liveOverlap (spans i) (spans j) := by
    refine ⟨hiSpanPos, hjSpanPos, hlane.symm, ?_, ?_⟩
    · exact Nat.lt_of_le_of_lt hact.1 hactj.2
    · exact Nat.lt_of_le_of_lt hactj.1 hact.2
  have hdisj := hvalid.nonOverlap i j hne.symm hlive
  unfold ByteSpan.contains at hown hownj
  cases hdisj with
  | inl h => omega
  | inr h =>
    cases h with
    | inl h => omega
    | inr h =>
      cases h with
      | inl h => omega
      | inr h => omega

/-! ## 4. Barrier-gated shared-memory aliasing -/

/-- CubeCL `SharedLiveness` reuse condition (`arena.rs::solve_shared`): span `b` may alias
span `a`'s threadgroup storage only when a workgroup barrier `k ∈ barriers` strictly follows
`a.last` and precedes or coincides with `b.first`. -/
def shared_legal (a b : LiveSpan) (barriers : List Nat) : Prop :=
  a.last < b.first ∧ ∃ k ∈ barriers, a.last < k ∧ k ≤ b.first

/-- Legal barrier-gated reuse guarantees disjoint compute-lane liveness intervals. -/
theorem shared_time (a b : LiveSpan) (barriers : List Nat)
    (hlegal : shared_legal a b barriers) :
    ¬ liveOverlap { a with lane := .compute } { b with lane := .compute } := by
  intro ⟨_, _, _, _, hba⟩
  have hlt : a.last < b.first := hlegal.1
  simp only [LiveSpan.closeStep] at hba
  omega

/-- Without any workgroup barrier, shared-memory reuse is never legal. -/
theorem shared_refuses (a b : LiveSpan) (barriers : List Nat)
    (hempty : barriers = []) : ¬ shared_legal a b barriers := by
  subst hempty
  intro ⟨_, _, hk, _⟩
  exact List.not_mem_nil hk

/-! ## 5. Race-free CTA row partition -/

/-- Starting row index of tile `idx` in a `DisjointSplit::rows` partition. -/
def tileStart (idx tileRows : Nat) : Nat := idx * tileRows

/-- When inner coordinates stay strictly below `stride0`, every element offset in an earlier
tile `a` is strictly below every element offset in a later tile `b`. -/
theorem disjoint_rows (tileRows stride0 innerMax a b ra rb ia ib : Nat)
    (hstride : innerMax < stride0) (hab : a < b)
    (hra : ra < tileRows) (hia : ia ≤ innerMax) :
    (tileStart a tileRows + ra) * stride0 + ia <
      (tileStart b tileRows + rb) * stride0 + ib := by
  unfold tileStart
  have hrow : a * tileRows + ra + 1 ≤ b * tileRows + rb := by
    have hstep : (a + 1) * tileRows ≤ b * tileRows := Nat.mul_le_mul_right tileRows hab
    rw [Nat.add_mul, Nat.one_mul] at hstep
    omega
  have hmul : (a * tileRows + ra + 1) * stride0 ≤ (b * tileRows + rb) * stride0 :=
    Nat.mul_le_mul_right stride0 hrow
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- Distinct tiles `a ≠ b` cannot address the same element offset. -/
theorem disjoint_ne (tileRows stride0 innerMax a b ra rb ia ib : Nat)
    (hstride : innerMax < stride0) (hne : a ≠ b)
    (hra : ra < tileRows) (hrb : rb < tileRows)
    (hia : ia ≤ innerMax) (hib : ib ≤ innerMax) :
    (tileStart a tileRows + ra) * stride0 + ia ≠
      (tileStart b tileRows + rb) * stride0 + ib := by
  cases Nat.lt_or_gt_of_ne hne with
  | inl hab =>
    exact Nat.ne_of_lt (disjoint_rows tileRows stride0 innerMax a b ra rb ia ib
      hstride hab hra hia)
  | inr hba =>
    exact Nat.ne_of_gt (disjoint_rows tileRows stride0 innerMax b a rb ra ib ia
      hstride hba hrb hib)

/-! ## 6. Exact integer-exponent shape anchor -/

/-- Smallest power of two at least `n`, matching Rust's `u64::next_power_of_two`. -/
def next_2 (n : Nat) : Nat :=
  if n ≤ 1 then 1 else 2 ^ (Nat.log2 (n - 1) + 1)

/-- Exact integer-exponent shape bucket clamped to `[max lo 1, max hi (max lo 1)]`,
mirroring `arena.rs::anchor_size`. -/
def anchorSize (n lo hi : Nat) : Nat :=
  let lo' := max lo 1
  let hi' := max hi lo'
  if n ≤ lo' then lo'
  else if hi' ≤ n then hi'
  else min (max (next_2 n) lo') hi'

/-- `next_2 n` is always at least `n`. -/
theorem next_ge (n : Nat) : n ≤ next_2 n := by
  unfold next_2
  split
  · omega
  · have hlt : n - 1 < 2 ^ (Nat.log2 (n - 1) + 1) := Nat.lt_log2_self
    omega

/-- `next_2 n` is the minimal power of two bounding `n` from above. -/
theorem next_pow (n m : Nat) (h : n ≤ 2 ^ m) : next_2 n ≤ 2 ^ m := by
  unfold next_2
  split
  · exact Nat.one_le_two_pow
  · have hnz : n - 1 ≠ 0 := by omega
    have hlt : Nat.log2 (n - 1) < m := (Nat.log2_lt hnz).2 (by omega)
    exact Nat.pow_le_pow_right (by decide : 0 < 2) hlt

/-- `next_2` is exact on powers of two with zero overshoot. -/
theorem pow_2 (k : Nat) : next_2 (2 ^ k) = 2 ^ k :=
  Nat.le_antisymm (next_pow (2 ^ k) k (Nat.le_refl _)) (next_ge (2 ^ k))

/-- `anchorSize` maps every in-range power of two `2 ^ k` to itself with zero
floating-point `ln(2^k)/ln(2)` overshoot. -/
theorem anchor_exact (k lo hi : Nat)
    (hlo : lo ≤ 2 ^ k) (hhi : 2 ^ k ≤ hi) (hpos : 1 ≤ lo) :
    anchorSize (2 ^ k) lo hi = 2 ^ k := by
  dsimp only [anchorSize]
  have hlo' : max lo 1 = lo := Nat.max_eq_left hpos
  have hhi' : max hi lo = hi := Nat.max_eq_left (Nat.le_trans hlo hhi)
  rw [hlo', hhi']
  split
  · omega
  · split
    · omega
    · rw [pow_2]
      omega

/-- `anchorSize` always lands within its clamped `[max lo 1, max hi (max lo 1)]` bounds. -/
theorem anchor_bounds (n lo hi : Nat) :
    max lo 1 ≤ anchorSize n lo hi ∧ anchorSize n lo hi ≤ max hi (max lo 1) := by
  dsimp only [anchorSize]
  split
  · omega
  · split <;> omega

/-! ## 7. Late index-width lowering (`ViewSpec::fits_i32`) -/

/-- If `endBytes / elemBytes ≤ 2^31 - 1` for `elemBytes > 0`, then every byte offset strictly
below `endBytes` maps to an element index strictly below `2^31` (fitting signed `i32`). -/
theorem fits_bound (endBytes elemBytes byteOff : Nat)
    (helem : 0 < elemBytes)
    (hfits : endBytes / elemBytes ≤ 2 ^ 31 - 1)
    (hbyte : byteOff < endBytes) :
    byteOff / elemBytes < 2 ^ 31 := by
  rw [Nat.div_lt_iff_lt_mul helem]
  have hdiv := Nat.div_add_mod endBytes elemBytes
  have hmod := Nat.mod_lt endBytes helem
  have hmul : elemBytes * (endBytes / elemBytes) ≤ elemBytes * (2 ^ 31 - 1) :=
    Nat.mul_le_mul_left elemBytes hfits
  have hmul' : elemBytes * (2 ^ 31 - 1) + elemBytes = 2 ^ 31 * elemBytes := by
    rw [Nat.mul_comm (2 ^ 31), ← Nat.mul_succ]
  omega

#print axioms align_ge
#print axioms align_dvd
#print axioms align_idem
#print axioms align_rem
#print axioms close_last
#print axioms async_ge
#print axioms lane_isolation
#print axioms live_symm
#print axioms byte_symm
#print axioms no_conflict
#print axioms shared_time
#print axioms shared_refuses
#print axioms disjoint_rows
#print axioms disjoint_ne
#print axioms next_ge
#print axioms next_pow
#print axioms pow_2
#print axioms anchor_exact
#print axioms anchor_bounds
#print axioms fits_bound

end BauxResearch.Semantics.Arena
