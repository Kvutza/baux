import BauxResearch.Semantics.Arena

/-!
# Execution plan linearity, intra-epoch hazard freedom, chunk streaming, and map fusion

This module formalizes the core compile-time soundness invariants of
`rust/crates/baux/semantics/src/plan.rs`, `rust/crates/baux/semantics/src/hazard.rs`,
`rust/crates/baux/semantics/src/arena.rs` (`BlockLayout`), and
`rust/crates/baux/semantics/src/ir/fuse.rs`:
1. Single-use FBIP linear ownership (`Ownership`, `consumeCount`, `use_consume`, `LinearValid`),
   proving `linear_consume`, `linear_no`, and persistent root
   reachability.
2. Intra-epoch RAW/WAR/WAW hazard freedom (`HazardAccess`, `byteOverlap`, `hazardConflict`,
   `EpochSafe`), proving symmetry, shared-read safety, buffer/byte disjointness, and full
   `epoch_free` backed by `ValidPlacement` from `BauxResearch.Semantics.Arena`.
3. Chunk-streaming constant scratch memory (`chunkBudget`, `chunk_const`), proving
   `O(1)` scratch budget independent of streamed chunk count.
4. Block-scaled low-bit storage compression (`block_bytes`, `block_scale`,
   `block_total`, `mxfp_16`), proving exact `204 MiB` MXFP4 vs `768 MiB` FP16 sizing for
   a `1M`-context KV cache.
5. Algebraic map-fusion semantic preservation (`IrExpr`, `evalExpr`, `substBuf`, `eval_buf`,
   `fuse_sound`), proving fused map evaluation matches two-stage producer/consumer execution.

The proofs model pure SSA ownership, integer byte intervals, and pure elementwise expressions;
device pointer provenance, hardware memory ordering, and IEEE-754 rounding remain separate
obligations.
-/

namespace BauxResearch.Semantics.Plan

open BauxResearch.Semantics.Arena

/-! ## 1. Linear single-use FBIP ownership -/

/-- Dense SSA value identifier mirroring `plan.rs::ValId`. -/
abbrev ValId := Nat

/-- Storage lifetime and aliasing contract mirroring `plan.rs::Ownership`. -/
inductive Ownership where
  | persistent
  | linear (src : ValId)
  | scratch
  deriving Repr, DecidableEq

/-- One linearized execution step recording read/write value identifiers and barrier flag. -/
structure PlanStep where
  reads : List ValId
  writes : List ValId
  lane : ArenaLane
  barrier : Bool
  deriving Repr, DecidableEq

private theorem count_elem? {α : Type u} (p : α → Bool) :
    ∀ (l : List α) (i : Nat) (a : α), l[i]? = some a → p a = true → 0 < l.countP p
  | [], _, _, h, _ => by simp at h
  | x :: xs, 0, a, h, hp => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h
    simp only [List.countP_cons, hp, ↓reduceIte]
    omega
  | x :: xs, i + 1, a, h, hp => by
    simp only [List.getElem?_cons_succ] at h
    have ih := count_elem? p xs i a h hp
    simp only [List.countP_cons]
    cases p x <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega

private theorem eq_one {α : Type u} (p : α → Bool) :
    ∀ (l : List α) (i j : Nat) (a b : α),
      l.countP p ≤ 1 →
      l[i]? = some a → p a = true →
      l[j]? = some b → p b = true →
      i = j
  | [], _, _, _, _, _, hi, _, _, _ => by simp at hi
  | _ :: _, 0, 0, _, _, _, _, _, _, _ => rfl
  | x :: xs, 0, j + 1, a, b, hle, hi, hpa, hj, hpb => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
    simp only [List.getElem?_cons_succ] at hj
    subst hi
    have hpos := count_elem? p xs j b hj hpb
    simp only [List.countP_cons, hpa, ↓reduceIte] at hle
    omega
  | x :: xs, i + 1, 0, a, b, hle, hi, hpa, hj, hpb => by
    simp only [List.getElem?_cons_succ] at hi
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hj
    subst hj
    have hpos := count_elem? p xs i a hi hpa
    simp only [List.countP_cons, hpb, ↓reduceIte] at hle
    omega
  | x :: xs, i + 1, j + 1, a, b, hle, hi, hpa, hj, hpb => by
    simp only [List.getElem?_cons_succ] at hi hj
    have hle' : xs.countP p ≤ 1 := by
      simp only [List.countP_cons] at hle
      cases hpx : p x <;> simp only [hpx, Bool.false_eq_true, ↓reduceIte] at hle <;> omega
    have hij := eq_one p xs i j a b hle' hi hpa hj hpb
    exact congrArg Nat.succ hij

/-- Number of value declarations in `owners` that linearly consume `src`. -/
def consumeCount (owners : List Ownership) (src : ValId) : Nat :=
  owners.countP (fun o => o == Ownership.linear src)

/-- Number of steps in `steps` that write value `v`. -/
def write_count (steps : List PlanStep) (v : ValId) : Nat :=
  steps.countP (fun st => st.writes.contains v)

/-- Step `st` linearly consumes `src` by writing some value `w` with `Ownership.linear src`. -/
def stepConsumes (owners : List Ownership) (st : PlanStep) (src : ValId) : Prop :=
  ∃ w ∈ st.writes, owners[w]? = some (Ownership.linear src)

/-- `src` is used after consumption if some step `s` linearly consumes `src` and a strictly later
step `t > s` reads or writes `src`. -/
def use_consume (owners : List Ownership) (steps : List PlanStep) (src : ValId) : Prop :=
  ∃ (s t : Nat) (st_s st_t : PlanStep),
    s < t ∧
    steps[s]? = some st_s ∧
    steps[t]? = some st_t ∧
    stepConsumes owners st_s src ∧
    (src ∈ st_t.reads ∨ src ∈ st_t.writes)

/-- Compile-time single-use FBIP linear ownership certificate enforced by `plan.rs::compile`. -/
structure LinearValid (owners : List Ownership) (steps : List PlanStep) : Prop where
  srcValid : ∀ v src, owners[v]? = some (Ownership.linear src) →
    src < v ∧ owners[src]? ≠ some Ownership.scratch
  singleConsume : ∀ src, consumeCount owners src ≤ 1
  singleWrite : ∀ v src, owners[v]? = some (Ownership.linear src) → write_count steps v ≤ 1
  noUseAfter : ∀ src, ¬ use_consume owners steps src

/-- Two declared linear successors of the same source `src` must have the same `ValId`. -/
theorem linear_unique {owners : List Ownership} {steps : List PlanStep}
    (hvalid : LinearValid owners steps) {v1 v2 src : ValId}
    (h1 : owners[v1]? = some (Ownership.linear src))
    (h2 : owners[v2]? = some (Ownership.linear src)) :
    v1 = v2 :=
  eq_one (fun o => o == Ownership.linear src) owners v1 v2
    (Ownership.linear src) (Ownership.linear src) (hvalid.singleConsume src)
    h1 (by simp) h2 (by simp)

/-- Under `LinearValid`, any two linear updates targeting the same source `src` must refer to the
exact same linear successor value and the exact same consuming step. -/
theorem linear_consume {owners : List Ownership} {steps : List PlanStep}
    (hvalid : LinearValid owners steps) {s1 s2 : Nat} {st1 st2 : PlanStep} {v1 v2 src : ValId}
    (hs1 : steps[s1]? = some st1) (hs2 : steps[s2]? = some st2)
    (hw1 : v1 ∈ st1.writes) (hw2 : v2 ∈ st2.writes)
    (hlin1 : owners[v1]? = some (Ownership.linear src))
    (hlin2 : owners[v2]? = some (Ownership.linear src)) :
    v1 = v2 ∧ s1 = s2 := by
  have hv : v1 = v2 := linear_unique hvalid hlin1 hlin2
  subst hv
  have hwle : steps.countP (fun st => st.writes.contains v1) ≤ 1 :=
    hvalid.singleWrite v1 src hlin1
  have hs : s1 = s2 :=
    eq_one (fun st => st.writes.contains v1) steps s1 s2 st1 st2
      hwle hs1 (List.contains_iff_mem.mpr hw1) hs2 (List.contains_iff_mem.mpr hw2)
  exact ⟨rfl, hs⟩

/-- Under `LinearValid`, once step `s` linearly updates `src`, no strictly later step `t > s` can
read or write the consumed value `src`. -/
theorem linear_no {owners : List Ownership} {steps : List PlanStep}
    (hvalid : LinearValid owners steps) {s t : Nat} {st_s st_t : PlanStep} {w src : ValId}
    (hlt : s < t)
    (hs : steps[s]? = some st_s) (ht : steps[t]? = some st_t)
    (hw : w ∈ st_s.writes) (hlin : owners[w]? = some (Ownership.linear src)) :
    src ∉ st_t.reads ∧ src ∉ st_t.writes := by
  constructor
  · intro hread
    exact hvalid.noUseAfter src ⟨s, t, st_s, st_t, hlt, hs, ht, ⟨w, hw, hlin⟩, Or.inl hread⟩
  · intro hwrite
    exact hvalid.noUseAfter src
      ⟨s, t, st_s, st_t, hlt, hs, ht, ⟨w, hw, hlin⟩, Or.inr hwrite⟩

/-- No linear declaration can reference itself (acyclic linear ownership chains). -/
theorem linear_acyclic {owners : List Ownership} {steps : List PlanStep}
    (hvalid : LinearValid owners steps) (v : ValId) :
    owners[v]? ≠ some (Ownership.linear v) := by
  intro hself
  exact Nat.lt_irrefl v (hvalid.srcValid v v hself).1

/-- Reflexive-transitive linear aliasing relation from value `v` back to ancestor `r`. -/
inductive LinearRoot (owners : List Ownership) : ValId → ValId → Prop where
  | refl (r : ValId) (hp : owners[r]? = some Ownership.persistent) : LinearRoot owners r r
  | step {v src r : ValId} (hlin : owners[v]? = some (Ownership.linear src))
      (hroot : LinearRoot owners src r) : LinearRoot owners v r

/-- Every declared non-scratch value in a `LinearValid` plan resolves to a persistent root
(matching `plan.rs::resolve_roots` termination and non-scratch soundness). -/
theorem linear_persistent {owners : List Ownership} {steps : List PlanStep}
    (hvalid : LinearValid owners steps) :
    ∀ v, v < owners.length → owners[v]? ≠ some Ownership.scratch →
      ∃ r, r ≤ v ∧ owners[r]? = some Ownership.persistent ∧ LinearRoot owners v r := by
  intro v
  induction v using Nat.strongRecOn with
  | ind v ih =>
    intro hlt hns
    have hget : owners[v]? = some owners[v] := List.getElem?_eq_getElem hlt
    cases ho : owners[v] with
    | persistent =>
      rw [ho] at hget
      exact ⟨v, Nat.le_refl v, hget, LinearRoot.refl v hget⟩
    | scratch =>
      rw [ho] at hget
      exact absurd hget hns
    | linear src =>
      rw [ho] at hget
      obtain ⟨hsrcLt, hsrcNs⟩ := hvalid.srcValid v src hget
      obtain ⟨r, hrLe, hrPers, hrChain⟩ := ih src hsrcLt (Nat.lt_trans hsrcLt hlt) hsrcNs
      exact ⟨r, Nat.le_trans hrLe (Nat.le_of_lt hsrcLt), hrPers, LinearRoot.step hget hrChain⟩

/-! ## 2. Intra-epoch hazard freedom -/

/-- Memory access descriptor mirroring `rust/crates/baux/semantics/src/hazard.rs::Access`. -/
structure HazardAccess where
  buf : Nat
  span : ByteSpan
  write : Bool
  deriving Repr, DecidableEq

/-- Two half-open byte spans overlap iff both are nonempty and share at least one byte
(mirroring `memory.rs::overlaps`). -/
def byteOverlap (a b : ByteSpan) : Prop :=
  0 < a.bytes ∧ 0 < b.bytes ∧ a.offset < b.offset + b.bytes ∧ b.offset < a.offset + a.bytes

/-- Byte overlap is symmetric. -/
theorem byte_symm (a b : ByteSpan) : byteOverlap a b ↔ byteOverlap b a := by
  constructor <;> intro ⟨ha, hb, h1, h2⟩ <;> exact ⟨hb, ha, h2, h1⟩

/-- Byte overlap is the exact logical negation of `Arena.byteDisjoint`. -/
theorem byte_disjoint (a b : ByteSpan) :
    byteOverlap a b ↔ ¬ byteDisjoint a b := by
  unfold byteOverlap byteDisjoint
  constructor
  · intro ⟨ha, hb, h1, h2⟩ hdisj
    rcases hdisj with h | h | h | h <;> omega
  · intro hndisj
    refine ⟨?_, ?_, ?_, ?_⟩
    · by_cases h : a.bytes = 0
      · exact absurd (Or.inl h) hndisj
      · omega
    · by_cases h : b.bytes = 0
      · exact absurd (Or.inr (Or.inl h)) hndisj
      · omega
    · by_cases h : b.offset + b.bytes ≤ a.offset
      · exact absurd (Or.inr (Or.inr (Or.inr h))) hndisj
      · omega
    · by_cases h : a.offset + a.bytes ≤ b.offset
      · exact absurd (Or.inr (Or.inr (Or.inl h))) hndisj
      · omega

/-- Two byte spans overlap iff there exists a byte address owned by both spans. -/
theorem byte_byte (a b : ByteSpan) :
    byteOverlap a b ↔ ∃ p, a.contains p ∧ b.contains p := by
  unfold byteOverlap ByteSpan.contains
  constructor
  · intro ⟨ha, hb, h1, h2⟩
    exact ⟨max a.offset b.offset, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩
  · intro ⟨p, ⟨ha1, ha2⟩, ⟨hb1, hb2⟩⟩
    exact ⟨by omega, by omega, by omega, by omega⟩

/-- Intra-epoch RAW, WAR, or WAW conflict predicate mirroring `hazard.rs::conflict`. -/
def hazardConflict (a b : HazardAccess) : Prop :=
  a.buf = b.buf ∧ (a.write = true ∨ b.write = true) ∧ byteOverlap a.span b.span

/-- Hazard conflict is symmetric across read/write access pairs. -/
theorem hazard_symm (a b : HazardAccess) : hazardConflict a b ↔ hazardConflict b a := by
  unfold hazardConflict
  constructor
  · intro ⟨hbuf, hw, hov⟩
    exact ⟨hbuf.symm, hw.symm, (byte_symm a.span b.span).mp hov⟩
  · intro ⟨hbuf, hw, hov⟩
    exact ⟨hbuf.symm, hw.symm, (byte_symm b.span a.span).mp hov⟩

/-- Shared reads never form a memory hazard. -/
theorem read_safe (a b : HazardAccess) (ha : a.write = false) (hb : b.write = false) :
    ¬ hazardConflict a b := by
  intro ⟨_, hw, _⟩
  cases hw with
  | inl h => rw [ha] at h; contradiction
  | inr h => rw [hb] at h; contradiction

/-- Accesses targeting distinct buffers never conflict. -/
theorem disjoint_safe (a b : HazardAccess) (hne : a.buf ≠ b.buf) :
    ¬ hazardConflict a b := by
  intro ⟨hbuf, _, _⟩
  exact hne hbuf

/-- Accesses targeting disjoint byte spans never conflict. -/
theorem disjoint_bytes (a b : HazardAccess) (hdisj : byteDisjoint a.span b.span) :
    ¬ hazardConflict a b := by
  intro ⟨_, _, hov⟩
  exact (byte_disjoint a.span b.span).mp hov hdisj

/-- Epoch flush predicate mirroring `hazard.rs::flush`: true iff any pending access conflicts with
any active access already recorded in the open epoch. -/
def hazardFlush (active pending : List HazardAccess) : Prop :=
  ∃ a ∈ active, ∃ b ∈ pending, hazardConflict a b

/-- Distinct synthetic buffer identifier for each scratch arena lane (disjoint from every
`persistentBuf`, mirroring `plan.rs::scratch_buffer`). -/
def scratchBuf (lane : ArenaLane) : Nat :=
  match lane with
  | .compute => 0
  | .copy => 1
  | .collective => 2

/-- Buffer identifier for persistent root `root`, strictly disjoint from all `scratchBuf` IDs. -/
def persistentBuf (root : ValId) : Nat :=
  root + 3

private theorem scratch_injective {l1 l2 : ArenaLane} (h : scratchBuf l1 = scratchBuf l2) :
    l1 = l2 := by
  cases l1 <;> cases l2 <;> simp [scratchBuf] at h <;> rfl

private theorem persistent_injective {r1 r2 : ValId} (h : persistentBuf r1 = persistentBuf r2) :
    r1 = r2 :=
  Nat.add_right_cancel h

private theorem persistent_buf (r : ValId) (l : ArenaLane) :
    persistentBuf r ≠ scratchBuf l := by
  cases l <;> simp [persistentBuf, scratchBuf]

/-- Storage target of a memory access inside an open barrier-free epoch. -/
inductive AccessTarget where
  | persistent (root : ValId) (bytes : Nat)
  | scratch (id : ValId)
  deriving Repr, DecidableEq

/-- One step's memory access inside an open barrier-free epoch. -/
structure EpochOp where
  step : Nat
  target : AccessTarget
  write : Bool
  deriving Repr, DecidableEq

/-- Lower an epoch operation to its concrete `HazardAccess` using arena `spans` and `slots`
(mirroring `plan.rs::check_hazards`). -/
def EpochOp.toHazard (spans : ValId → LiveSpan) (slots : ValId → ByteSpan)
    (op : EpochOp) : HazardAccess :=
  match op.target with
  | .persistent root bytes =>
    { buf := persistentBuf root, span := ⟨0, bytes⟩, write := op.write }
  | .scratch id =>
    { buf := scratchBuf (spans id).lane, span := slots id, write := op.write }

/-- Sufficiency certificate for an open barrier-free epoch at witness step `t`:
1. Scratch slots satisfy `Arena.ValidPlacement` across all lanes.
2. Every scratch value accessed in the open epoch is live at `t`.
3. Any persistent write targets a persistent root disjoint from all other steps in the epoch.
4. Any scratch write targets a scratch value not also accessed by another step in the epoch
   (forcing a barrier between producer and consumer steps on the same scratch value). -/
structure EpochSafe (spans : ValId → LiveSpan) (slots : ValId → ByteSpan)
    (align peak t : Nat) (ops : List EpochOp) : Prop where
  placement : ValidPlacement spans slots align peak
  scratchActive : ∀ op ∈ ops, ∀ id, op.target = .scratch id → (spans id).activeAt t
  persistentWriteDisjoint :
    ∀ a ∈ ops, ∀ b ∈ ops, a.step ≠ b.step →
      ∀ r1 n1 r2 n2, a.target = .persistent r1 n1 → b.target = .persistent r2 n2 →
        (a.write = true ∨ b.write = true) → r1 ≠ r2
  scratchWriteDisjoint :
    ∀ a ∈ ops, ∀ b ∈ ops, a.step ≠ b.step →
      ∀ id1 id2, a.target = .scratch id1 → b.target = .scratch id2 →
        (a.write = true ∨ b.write = true) → id1 ≠ id2

/-- In any `EpochSafe` open epoch, no RAW, WAR, or WAW hazard exists between any two operations
from distinct steps across persistent roots and TLSF-placed scratch arenas. -/
theorem epoch_free {spans : ValId → LiveSpan} {slots : ValId → ByteSpan}
    {align peak t : Nat} {ops : List EpochOp}
    (hsafe : EpochSafe spans slots align peak t ops)
    {a b : EpochOp} (ha : a ∈ ops) (hb : b ∈ ops) (hne : a.step ≠ b.step) :
    ¬ hazardConflict (a.toHazard spans slots) (b.toHazard spans slots) := by
  intro hconf
  cases hta : a.target with
  | persistent r1 n1 =>
    cases htb : b.target with
    | persistent r2 n2 =>
      simp only [EpochOp.toHazard, hta, htb, hazardConflict] at hconf
      have hr : r1 = r2 := persistent_injective hconf.1
      exact hsafe.persistentWriteDisjoint a ha b hb hne r1 n1 r2 n2 hta htb hconf.2.1 hr
    | scratch id2 =>
      simp only [EpochOp.toHazard, hta, htb, hazardConflict] at hconf
      exact persistent_buf r1 (spans id2).lane hconf.1
  | scratch id1 =>
    cases htb : b.target with
    | persistent r2 n2 =>
      simp only [EpochOp.toHazard, hta, htb, hazardConflict] at hconf
      exact persistent_buf r2 (spans id1).lane hconf.1.symm
    | scratch id2 =>
      simp only [EpochOp.toHazard, hta, htb, hazardConflict] at hconf
      have hlane : (spans id1).lane = (spans id2).lane := scratch_injective hconf.1
      have hidNe : id1 ≠ id2 :=
        hsafe.scratchWriteDisjoint a ha b hb hne id1 id2 hta htb hconf.2.1
      have hact1 : (spans id1).activeAt t := hsafe.scratchActive a ha id1 hta
      have hact2 : (spans id2).activeAt t := hsafe.scratchActive b hb id2 htb
      obtain ⟨p, hown1, hown2⟩ :=
        (byte_byte (slots id1) (slots id2)).mp hconf.2.2
      have hno := (no_conflict hsafe.placement hact1 hown1).2
        id2 hidNe.symm hlane.symm hact2
      exact hno hown2

/-- Consequently, `hazardFlush` never triggers when appending a new step `pending` to prior `active`
operations inside an `EpochSafe` epoch. -/
theorem epoch_flush {spans : ValId → LiveSpan} {slots : ValId → ByteSpan}
    {align peak t : Nat} {ops active pending : List EpochOp}
    (hsafe : EpochSafe spans slots align peak t ops)
    (hactSub : ∀ a ∈ active, a ∈ ops)
    (hpendSub : ∀ b ∈ pending, b ∈ ops)
    (hstepNe : ∀ a ∈ active, ∀ b ∈ pending, a.step ≠ b.step) :
    ¬ hazardFlush (active.map (EpochOp.toHazard spans slots))
        (pending.map (EpochOp.toHazard spans slots)) := by
  intro ⟨ha, hha, hb, hhb, hconf⟩
  rw [List.mem_map] at hha hhb
  obtain ⟨a, haMem, rfl⟩ := hha
  obtain ⟨b, hbMem, rfl⟩ := hhb
  exact epoch_free hsafe (hactSub a haMem) (hpendSub b hbMem)
    (hstepNe a haMem b hbMem) hconf

/-! ## 3. Chunk-streaming constant scratch memory -/

/-- Total resident memory required to execute a compiled plan across `chunks` streaming chunks:
persistent resident state plus a single reused scratch arena (`plan.rs::chunk_budget`). -/
def chunkBudget (persistent scratch _chunks : Nat) : Nat :=
  persistent + scratch

/-- Streaming `c1` chunks versus `c2` chunks (e.g. `1` chunk vs `256` chunks for `1M` context)
uses the exact same `O(1)` scratch budget, independent of context length. -/
theorem chunk_const (p s c1 c2 : Nat) :
    chunkBudget p s c1 = chunkBudget p s c2 :=
  rfl

/-- For any nonzero chunk count, chunk-streamed scratch memory never exceeds un-streamed
`chunks * s` allocation. -/
theorem chunk_unstreamed (p s chunks : Nat) (hc : 1 ≤ chunks) :
    chunkBudget p s chunks ≤ p + chunks * s := by
  unfold chunkBudget
  have hle : s ≤ chunks * s := by
    have hmul := Nat.mul_le_mul_right s hc
    rw [Nat.one_mul] at hmul
    exact hmul
  omega

/-! ## 4. Block-scaled layout compression (`BlockLayout`) -/

/-- Exact ceiling integer division `⌈n / d⌉` (returning `0` when `d = 0`). -/
def ceilDiv (n d : Nat) : Nat :=
  if d = 0 then 0 else (n + d - 1) / d

/-- Packed payload bytes `⌈numel * elemBits / 8⌉` (`arena.rs::BlockLayout::data_bytes`). -/
def block_bytes (elemBits numel : Nat) : Nat :=
  ceilDiv (numel * elemBits) 8

/-- Block-scale metadata bytes (`0` when `groupSize = 0`, else
`⌈numel / groupSize⌉ * scaleBytes`, mirroring `arena.rs::BlockLayout::scale_bytes`). -/
def block_scale (groupSize scaleBytes numel : Nat) : Nat :=
  if groupSize = 0 then 0 else ceilDiv numel groupSize * scaleBytes

/-- Total storage bytes `block_bytes + block_scale`, mirroring
`arena.rs::BlockLayout::total_bytes`. -/
def block_total (elemBits groupSize scaleBytes numel : Nat) : Nat :=
  block_bytes elemBits numel + block_scale groupSize scaleBytes numel

/-- For a `1M`-context KV cache (`numel = 3 * 1048576 * 64 * 2`), OCP MXFP4 (`4`-bit payload,
`32`-element groups, `1`-byte `E8M0` scale) occupies strictly less memory than FP16 (`768 MiB`)
and totals exactly `204 MiB` (`204 * 1024 * 1024` bytes). -/
theorem mxfp_16 :
    let numel := 3 * 1048576 * 64 * 2
    block_total 4 32 1 numel < block_total 16 0 0 numel ∧
      block_total 4 32 1 numel = 204 * 1024 * 1024 := by
  refine ⟨by decide, rfl⟩

/-- General compression ratio: whenever `numel` is a multiple of `32`, OCP MXFP4 uses `17/64` of
FP16 storage (`block_total 4 32 1 numel * 64 = block_total 16 0 0 numel * 17`). -/
theorem mxfp_exact (k : Nat) :
    block_total 4 32 1 (32 * k) * 64 = block_total 16 0 0 (32 * k) * 17 := by
  unfold block_total block_bytes block_scale ceilDiv
  simp only [Nat.reduceEqDiff, ↓reduceIte, Nat.mul_one, Nat.add_zero]
  have h1 : (32 * k * 4 + 8 - 1) / 8 = 16 * k := by omega
  have h2 : (32 * k + 32 - 1) / 32 = k := by omega
  have h3 : (32 * k * 16 + 8 - 1) / 8 = 64 * k := by omega
  rw [h1, h2, h3]
  omega

/-! ## 5. Algebraic map-fusion semantic preservation (`fuse.rs`) -/

/-- Minimal pure elementwise expression AST mirroring `semantics/src/ir/uop.rs::Expr`. -/
inductive IrExpr where
  | buf (id : Nat)
  | const (v : Int)
  | add (a b : IrExpr)
  | mul (a b : IrExpr)
  | sub (a b : IrExpr)
  | max (a b : IrExpr)
  | select (cond t f : IrExpr)
  deriving Repr, DecidableEq

/-- Evaluate a pure `IrExpr` at one logical element under buffer environment `env : Nat → Int`. -/
def evalExpr (env : Nat → Int) : IrExpr → Int
  | .buf id => env id
  | .const v => v
  | .add a b => evalExpr env a + evalExpr env b
  | .mul a b => evalExpr env a * evalExpr env b
  | .sub a b => evalExpr env a - evalExpr env b
  | .max a b => max (evalExpr env a) (evalExpr env b)
  | .select cond t f => if evalExpr env cond ≠ 0 then evalExpr env t else evalExpr env f

/-- Pure buffer-read substitution mirroring `semantics/src/ir/fuse.rs::subst_buf`. -/
def substBuf (e : IrExpr) (target : Nat) (rep : IrExpr) : IrExpr :=
  match e with
  | .buf id => if id = target then rep else .buf id
  | .const v => .const v
  | .add a b => .add (substBuf a target rep) (substBuf b target rep)
  | .mul a b => .mul (substBuf a target rep) (substBuf b target rep)
  | .sub a b => .sub (substBuf a target rep) (substBuf b target rep)
  | .max a b => .max (substBuf a target rep) (substBuf b target rep)
  | .select cond t f =>
    .select (substBuf cond target rep) (substBuf t target rep) (substBuf f target rep)

/-- Update buffer `dst` in `env` with the result of evaluating `expr`. -/
def runMap (env : Nat → Int) (dst : Nat) (expr : IrExpr) : Nat → Int :=
  fun i => if i = dst then evalExpr env expr else env i

/-- Fundamental substitution lemma: evaluating `substBuf e target rep` under `env` produces the
exact same integer as evaluating `e` with `target` bound to `evalExpr env rep`. -/
theorem eval_buf (env : Nat → Int) (e : IrExpr) (target : Nat) (rep : IrExpr) :
    evalExpr env (substBuf e target rep) =
      evalExpr (fun i => if i = target then evalExpr env rep else env i) e := by
  induction e with
  | buf id =>
    simp only [substBuf]
    by_cases h : id = target
    · simp [h, evalExpr]
    · simp [h, evalExpr]
  | const v => rfl
  | add a b iha ihb => simp only [substBuf, evalExpr, iha, ihb]
  | mul a b iha ihb => simp only [substBuf, evalExpr, iha, ihb]
  | sub a b iha ihb => simp only [substBuf, evalExpr, iha, ihb]
  | max a b iha ihb => simp only [substBuf, evalExpr, iha, ihb]
  | select cond t f ihc iht ihf => simp only [substBuf, evalExpr, ihc, iht, ihf]

/-- Algebraic map-fusion soundness (`fuse.rs::fuse_maps`): evaluating the fused consumer
expression `substBuf consumer prodOut producer` directly on `env` produces the exact identical
value as running `producer` into buffer `prodOut` followed by running `consumer` reading
`prodOut`. -/
theorem fuse_sound (env : Nat → Int) (prodOut : Nat) (producer consumer : IrExpr) :
    evalExpr env (substBuf consumer prodOut producer) =
      evalExpr (runMap env prodOut producer) consumer :=
  eval_buf env consumer prodOut producer

/-- Buffer-state map-fusion soundness: writing the fused expression to `consOut` yields the exact
same final value at `consOut` and at every non-eliminated buffer `i ≠ prodOut` as running the
unfused two-stage pipeline. -/
theorem fuse_eq (env : Nat → Int) (prodOut consOut : Nat)
    (producer consumer : IrExpr) :
    runMap env consOut (substBuf consumer prodOut producer) consOut =
      runMap (runMap env prodOut producer) consOut consumer consOut ∧
    ∀ i, i ≠ prodOut →
      runMap env consOut (substBuf consumer prodOut producer) i =
        runMap (runMap env prodOut producer) consOut consumer i := by
  constructor
  · simp only [runMap, ↓reduceIte]
    exact fuse_sound env prodOut producer consumer
  · intro i hne
    by_cases hc : i = consOut
    · simp only [runMap, hc, ↓reduceIte]
      exact fuse_sound env prodOut producer consumer
    · simp only [runMap, hc, hne, ↓reduceIte]

#print axioms linear_unique
#print axioms linear_consume
#print axioms linear_no
#print axioms linear_acyclic
#print axioms linear_persistent
#print axioms byte_symm
#print axioms byte_disjoint
#print axioms byte_byte
#print axioms hazard_symm
#print axioms read_safe
#print axioms disjoint_safe
#print axioms disjoint_bytes
#print axioms epoch_free
#print axioms epoch_flush
#print axioms chunk_const
#print axioms chunk_unstreamed
#print axioms mxfp_16
#print axioms mxfp_exact
#print axioms eval_buf
#print axioms fuse_sound
#print axioms fuse_eq

end BauxResearch.Semantics.Plan
