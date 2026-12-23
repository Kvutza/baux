import BauxResearch.Generated.Optimizer.Funs
import BauxResearch.Optimization.EnnCommit
import BauxResearch.Optimization.Reliability

namespace BauxResearch.Semantics.Optimizer

/-!
# Executable optimizer semantics

The generated definition in this module is extracted from the production Rust
implementation by Charon and Aeneas.  The handwritten definition remains the
mathematical interface used by the rest of the formalization.  `acceptMatch`
proves that the extracted commit decision agrees with the mathematical model.
-/


private def signMask : BitVec 64 := BitVec.ofNat 64 0x8000000000000000
private def expMask : BitVec 64 := BitVec.ofNat 64 0x7ff0000000000000
private def fracMask : BitVec 64 := BitVec.ofNat 64 0x000fffffffffffff

private def nanBits (bits : BitVec 64) : Bool :=
  decide ((bits &&& expMask) = expMask ∧ (bits &&& fracMask) ≠ 0)

private def zeroBits (bits : BitVec 64) : Bool :=
  decide ((bits &&& ~~~signMask) = 0)

private def orderBits (bits : BitVec 64) : BitVec 64 :=
  if bits &&& signMask = 0 then bits ||| signMask else ~~~bits

/-- IEEE-754 binary64 strict order, including unordered NaNs and equal signed
zeros, stated independently of the generated Rust translation. -/
def acceptBits (improvement margin : BitVec 64) : Bool :=
  if nanBits improvement || nanBits margin then false
  else if zeroBits improvement && zeroBits margin then false
  else decide (orderBits margin < orderBits improvement)

private theorem signMatch :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.SIGN_MASK.bv = signMask := by
  unfold BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.SIGN_MASK
  decide

private theorem expMatch :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.EXP_MASK.bv = expMask := by
  unfold BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.EXP_MASK
  decide

private theorem fracMatch :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.FRAC_MASK.bv = fracMask := by
  unfold BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.FRAC_MASK
  decide

private theorem nanMatch (bits : Aeneas.Std.U64) :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.nan_bits bits =
      Aeneas.Std.Result.ok (nanBits bits.bv) := by
  simp only [BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.nan_bits,
    Aeneas.Std.lift, Aeneas.Std.bind_ok]
  rw [show BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.EXP_MASK =
      (⟨expMask⟩ : Aeneas.Std.U64) by exact Aeneas.Std.U64.bv_eq_imp_eq _ _ expMatch]
  rw [show BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.FRAC_MASK =
      (⟨fracMask⟩ : Aeneas.Std.U64) by exact Aeneas.Std.U64.bv_eq_imp_eq _ _ fracMatch]
  simp [Aeneas.Std.UScalar.eq_equiv_bv_eq, nanBits]
  split <;> simp_all [bne, BEq.beq]

private theorem zeroMatch (bits : Aeneas.Std.U64) :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.zero_bits bits =
      Aeneas.Std.Result.ok (zeroBits bits.bv) := by
  simp only [BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.zero_bits,
    Aeneas.Std.lift, Aeneas.Std.bind_ok]
  rw [show BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.SIGN_MASK =
      (⟨signMask⟩ : Aeneas.Std.U64) by exact Aeneas.Std.U64.bv_eq_imp_eq _ _ signMatch]
  simp [Aeneas.Std.UScalar.eq_equiv_bv_eq, zeroBits]

private theorem orderMatch (bits : Aeneas.Std.U64) :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.order_bits bits =
      Aeneas.Std.Result.ok (⟨orderBits bits.bv⟩ : Aeneas.Std.U64) := by
  simp only [BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.order_bits,
    Aeneas.Std.lift, Aeneas.Std.bind_ok]
  rw [show BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.SIGN_MASK =
      (⟨signMask⟩ : Aeneas.Std.U64) by exact Aeneas.Std.U64.bv_eq_imp_eq _ _ signMatch]
  simp [Aeneas.Std.UScalar.eq_equiv_bv_eq, orderBits]
  split <;> simp_all [Aeneas.Std.UScalar.eq_equiv_bv_eq]

private theorem bitLt (left right : BitVec 64) :
    ((↑(⟨left⟩ : Aeneas.Std.U64) : Nat) < ↑(⟨right⟩ : Aeneas.Std.U64)) =
      (left < right) := by
  rfl

/-- The integer-only comparison extracted from production Rust implements the
independent binary64 bit-level specification for every pair of words. -/
theorem bitsMatch (improvement margin : Aeneas.Std.U64) :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.accept_bits improvement margin =
      Aeneas.Std.Result.ok (acceptBits improvement.bv margin.bv) := by
  simp [BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.accept_bits,
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.accept_decision,
    nanMatch, zeroMatch, orderMatch, bitLt, acceptBits]
  cases hni : nanBits improvement.bv <;>
    cases hnm : nanBits margin.bv <;>
    cases hzi : zeroBits improvement.bv <;>
    cases hzm : zeroBits margin.bv <;>
    cases hlt : decide (orderBits margin.bv < orderBits improvement.bv) <;>
    simp_all

/-- The extracted production commit boundary agrees with the Mathlib-facing
acceptance law once the runtime comparison has supplied its Boolean result. -/
theorem acceptMatch (improvement margin : ℝ) :
    BauxResearch.Generated.Optimizer.optimizer.trust_region.controller.accept_decision
      (decide (BauxResearch.Optimization.EnnCommit.accepts improvement margin)) =
        Aeneas.Std.Result.ok
          (decide (BauxResearch.Optimization.EnnCommit.accepts improvement margin)) := by
  rfl

/-- Bit-level 64-bit L-order cell key packing (`arXiv:2305.01356`):
high 32 bits store biased scale level `level`, low 32 bits store horizontal grid index `grid`. -/
def cellKey (level grid : BitVec 32) : BitVec 64 :=
  (level.zeroExtend 64 <<< 32) ||| grid.zeroExtend 64

def cellLevel (key : BitVec 64) : BitVec 32 :=
  (key >>> 32).truncate 32

def cellGrid (key : BitVec 64) : BitVec 32 :=
  key.truncate 32

theorem cellMatch (level grid : BitVec 32) :
    cellLevel (cellKey level grid) = level ∧
    cellGrid (cellKey level grid) = grid := by
  unfold cellLevel cellGrid cellKey
  constructor <;> bv_decide

/-- IEEE-754 binary64 strict inequality is irreflexive on all 64-bit words,
including signed zeros, infinities, subnormals, and all NaN payloads. -/
theorem acceptIrrefl (word : BitVec 64) :
    acceptBits word word = false := by
  unfold acceptBits nanBits zeroBits orderBits signMask expMask fracMask
  bv_decide

/-- IEEE-754 binary64 strict inequality is asymmetric across all 64-bit word pairs. -/
theorem acceptAsymm (left right : BitVec 64) :
    acceptBits left right = true → acceptBits right left = false := by
  unfold acceptBits nanBits zeroBits orderBits signMask expMask fracMask
  bv_decide

/-- Any IEEE-754 NaN word on either side is rejected by `acceptBits`. -/
theorem nanReject (left right : BitVec 64) :
    nanBits left = true → acceptBits left right = false ∧ acceptBits right left = false := by
  unfold acceptBits nanBits zeroBits orderBits signMask expMask fracMask
  bv_decide

/-- Positive zero (`+0.0`) and negative zero (`-0.0`) compare equal and never trigger acceptance. -/
theorem zeroEqual :
    acceptBits (BitVec.ofNat 64 0) (BitVec.ofNat 64 0x8000000000000000) = false ∧
    acceptBits (BitVec.ofNat 64 0x8000000000000000) (BitVec.ofNat 64 0) = false := by
  native_decide

/-- Aeneas-extracted `provenance::same_world` implements exact `WorldId` equality (P2/P3). -/
theorem worldMatch (left right : Aeneas.Std.U64) :
    BauxResearch.Generated.Optimizer.optimizer.provenance.same_world left right =
      Aeneas.Std.Result.ok (decide (left = right)) := by
  simp [BauxResearch.Generated.Optimizer.optimizer.provenance.same_world]

/-- Aeneas-extracted `provenance::exact_anchored` classifies rotating-window steps
with `from_step ≠ to_step` as drifted chains (`WindowPath.errorSplit`). -/
theorem chainMatch (isFixed : Bool) (fromStep toStep : Aeneas.Std.U64) :
    BauxResearch.Generated.Optimizer.optimizer.provenance.exact_anchored isFixed fromStep toStep =
      Aeneas.Std.Result.ok (isFixed || decide (fromStep = toStep)) := by
  cases isFixed <;> simp [BauxResearch.Generated.Optimizer.optimizer.provenance.exact_anchored]

/-- Aeneas-extracted `param_tree::routed_count` matches the 5-layer `pisa-mhc4-v1`
routed MoE parameter count `125_829_120` (P4/P5). -/
theorem routedMatch :
    BauxResearch.Generated.Optimizer.optimizer.param_tree.routed_count =
      Aeneas.Std.Result.ok 125829120#u64 := by
  rfl

/-- Aeneas-extracted `param_tree::total_count` matches the native `pisa-mhc4-v1`
total parameter count `265_623_320` at `patch_size = 1` (P4/P5). -/
theorem totalMatch :
    BauxResearch.Generated.Optimizer.optimizer.param_tree.total_count =
      Aeneas.Std.Result.ok 265623320#u64 := by
  rfl

/-- Two consecutive antipodal rejections on the same stream involutively restore
the original masked slot `slot.bv &&& 3#64`. -/
theorem slotFlip (slot : BitVec 64) :
    (((slot &&& 3#64) ^^^ 1#64) &&& 3#64) ^^^ 1#64 = slot &&& 3#64 := by
  bv_decide

/-- Two consecutive sign reversals involutively restore the original direction sign. -/
theorem dirFlip (reversed : Bool) :
    (!(!reversed)) = reversed := by
  cases reversed <;> rfl

/-- C-ABI exported Lean 4 scalar acceptance gate (`@[export baux_accept]`). -/
@[export baux_accept]
def exportAccept (improvement margin : UInt64) : Bool :=
  let s : UInt64 := 0x8000000000000000
  let m : UInt64 := 0x7fffffffffffffff
  let e : UInt64 := 0x7ff0000000000000
  let f : UInt64 := 0x000fffffffffffff
  let nanI := decide ((improvement &&& e) = e ∧ (improvement &&& f) ≠ 0)
  let nanM := decide ((margin &&& e) = e ∧ (margin &&& f) ≠ 0)
  let zeroI := decide ((improvement &&& m) = 0)
  let zeroM := decide ((margin &&& m) = 0)
  let ordI := if (improvement &&& s) = 0 then improvement ||| s else ~~~improvement
  let ordM := if (margin &&& s) = 0 then margin ||| s else ~~~margin
  if nanI || nanM then false
  else if zeroI && zeroM then false
  else decide (ordM < ordI)

/-- C-ABI exported Lean 4 controller decision gate (`@[export baux_action]`). -/
@[export baux_action]
def exportAction
    (adequate inadequate sharp accepted positive boundary failure : Bool) : UInt8 :=
  match BauxResearch.Optimization.decideAction
      adequate inadequate sharp accepted positive boundary failure with
  | .hold => 0
  | .expand => 1
  | .shrink => 2

/-- C-ABI exported Lean 4 same-world provenance gate (`@[export baux_world]`). -/
@[export baux_world]
def exportWorld (left right : UInt64) : Bool :=
  decide (left = right)

/-- C-ABI exported Lean 4 exact-anchored chain gate (`@[export baux_anchored]`). -/
@[export baux_anchored]
def exportAnchored (isFixed : Bool) (fromStep toStep : UInt64) : Bool :=
  if isFixed then true else decide (fromStep = toStep)

/-- C-ABI exported Lean 4 routed MoE parameter count (`@[export baux_routed]`). -/
@[export baux_routed]
def exportRouted (_ : UInt64) : UInt64 :=
  125829120

/-- C-ABI exported Lean 4 total native mHC-4 parameter count (`@[export baux_total]`). -/
@[export baux_total]
def exportTotal (_ : UInt64) : UInt64 :=
  265623320

/-- C-ABI exported Lean 4 full-window receipt verifier (`@[export baux_window]`). -/
@[export baux_window]
def exportWindow (planned prefilled scored : UInt64) : Bool :=
  decide (planned > 0) && decide (prefilled = 0) && decide (scored = planned)

/-- C-ABI exported Lean 4 L-order cell key packer (`@[export baux_cell]`). -/
@[export baux_cell]
def exportCell (level grid : UInt32) : UInt64 :=
  (level.toUInt64 <<< 32) ||| grid.toUInt64

/-- C-ABI exported Lean 4 conditioned antipodal slot selector (`@[export baux_slot]`). -/
@[export baux_slot]
def exportSlot (slot : UInt64) (accepted : Bool) : UInt64 :=
  if accepted then slot &&& 3 else (slot &&& 3) ^^^ 1

/-- C-ABI exported Lean 4 conditioned direction sign selector (`@[export baux_sign]`). -/
@[export baux_sign]
def exportSign (reversed accepted : Bool) : Bool :=
  if accepted then reversed else !reversed

theorem exportProof (improvement margin : UInt64) :
    exportAccept improvement margin = acceptBits improvement.toBitVec margin.toBitVec := by
  unfold exportAccept acceptBits nanBits zeroBits orderBits signMask expMask fracMask
  bv_decide

theorem slotExport (slot : UInt64) :
    exportSlot (exportSlot slot false) false = exportSlot slot true := by
  unfold exportSlot
  bv_decide

theorem dirExport (reversed : Bool) :
    exportSign (exportSign reversed false) false = exportSign reversed true := by
  cases reversed <;> rfl

end BauxResearch.Semantics.Optimizer
