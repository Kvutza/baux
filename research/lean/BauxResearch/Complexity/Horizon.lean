import Lean.Data.Json
import Std

/-!
Compare two runs differing only in credit assignment against a reference ensemble.
Usage with Lean --run: Horizon.lean REFERENCE.json SWEEP.json LEFT RIGHT TOKENS_PER_ROUND
The reference is descriptive. Its architecture and seeds may differ from the pair.
-/

namespace BauxResearch.Complexity.Horizon
open Lean

abbrev Check := Except String

private def number (j : Json) (key : String) : Check Rat := do
  let n ← (← j.getObjVal? key).getNum?
  return (n.mantissa : Rat) / 10 ^ n.exponent

private def decimal (r : Rat) : String :=
  let scaled := (r.num.natAbs * 1000000 + r.den / 2) / r.den
  let digits := toString (1000000 + scaled % 1000000)
  let sign := if r < 0 then "-" else ""
  s!"{sign}{scaled / 1000000}.{digits.drop 1}"

structure Point where
  step : Nat
  loss : Rat
  deriving Repr

private def selectRun (runs : Array Json) (tag : String) : Check Json := do
  let matchesTag := runs.filter fun row => row.getObjValD "tag" == .str tag
  unless matchesTag.size == 1 do throw s!"expected exactly one run for {tag}"
  let some row := matchesTag[0]? | throw "missing run"
  unless (← number (← row.getObjVal? "audit") "nonfinite") == 0 do throw "nonfinite run"
  return row

private def checkPair (a b : Json) : Check Nat := do
  let l ← a.getObjVal? "cfg"
  let r ← b.getObjVal? "cfg"
  let strip := fun (j : Json) => j.setObjVal! "tag" .null |>.setObjVal! "credit" .null
  unless strip l == strip r do throw "settings differ beyond tag and credit"
  if (← l.getObjVal? "credit") == (← r.getObjVal? "credit") then throw "same credit"
  for key in ["params", "initial_val", "initial_four", "bpt"] do
    unless (← number a key) == (← number b key) do throw s!"different {key}"
  return ← (← l.getObjVal? "rounds").getNat?

private def curve (run : Json) (last : Nat) : Check (Array Point) := do
  let mut prev := 0
  let mut data := #[]
  for p in ← (← run.getObjVal? "curve").getArr? do
    let t ← number p "round"
    unless t.den == 1 && t > 0 && t.num.toNat > prev do throw "invalid checkpoint order"
    prev := t.num.toNat
    let loss ← number p "four"
    unless loss ≥ 0 do throw "negative loss"
    data := data.push (Point.mk prev loss)
  let some p := data.back? | throw "empty curve"
  unless prev == last && p.loss == (← number run "final_four") do
    throw "incomplete or inconsistent endpoint"
  return data

private def atStep (xs : Array Point) (step : Nat) : Check Rat := do
  let some p := xs.find? (·.step == step) | throw s!"missing checkpoint {step}"
  return p.loss

/-- Trapezoid mean over the observed interval. No extrapolation to training step zero. -/
def meanGap (xs : List Point) : Check Rat := do
  let first :: rest := xs | throw "empty series"
  let mut prev := first
  let mut area : Rat := 0
  for p in rest do
    unless p.step > prev.step do throw "unordered series"
    area := area + (p.loss + prev.loss) * (p.step - prev.step : Nat) / 2
    prev := p
  if prev.step == first.step then throw "need two checkpoints"
  return area / (prev.step - first.step : Nat)

#guard (meanGap [⟨2, 0⟩, ⟨3, 2⟩, ⟨6, 4⟩]).toOption == some (5 / 2)
#guard (meanGap [⟨1, 0⟩, ⟨1, 1⟩]).isOk == false
#guard (atStep #[⟨1, 2⟩, ⟨3, 0⟩] 2).isOk == false

/-- First recorded checkpoint reaching a threshold, without assuming monotonic loss. -/
def firstHit (xs : Array Point) (target : Rat) : Option Nat :=
  (xs.find? (·.loss ≤ target)).map (·.step)

#guard firstHit #[⟨1, 2⟩, ⟨3, 1⟩, ⟨5, 3⟩] 1 == some 3
#guard firstHit #[⟨1, 2⟩, ⟨3, 1⟩] 0 == none

private def average (xs : Array Rat) : Rat :=
  xs.foldl (· + ·) 0 / xs.size

/-- Align by observed round. The two candidates must have the same grid, and
every reference run must contain every candidate checkpoint. -/
def compareRuns (ref sweep : Json) (left right : String) (tokens : Nat) :
    Check (Array String × Array String) := do
  if tokens == 0 then throw "zero token budget"
  let runs ← sweep.getArr?
  let a ← selectRun runs left
  let b ← selectRun runs right
  let last ← checkPair a b
  let l ← curve a last
  let r ← curve b last
  unless l.map (·.step) == r.map (·.step) do throw "different checkpoint grids"
  let refs ← (← ref.getObjVal? "records").getArr?
  if refs.isEmpty || refs.size != (← (← ref.getObjVal? "n").getNat?) then
    throw "incomplete reference ensemble"
  let mut baselines := #[]
  for base in refs do
    unless (← number base "bpt") == (← number a "bpt") do throw "different bytes per token"
    baselines := baselines.push (← curve base last)
  let mut rows := #["round,tokens,left_four,right_four,ref_mean,ref_min,ref_max,right_minus_left"]
  let mut pair : Array Point := #[]
  let mut gap : Array Point := #[]
  for p in l do
    let y ← atStep r p.step
    let ys ← baselines.mapM (atStep · p.step)
    let some first := ys[0]? | throw "missing reference"
    let avg := average ys
    let values := [p.loss, y, avg, ys.foldl min first, ys.foldl max first, y - p.loss]
    rows := rows.push s!"{p.step},{tokens * p.step},{String.intercalate "," (values.map decimal)}"
    pair := pair.push ⟨p.step, y - p.loss⟩
    gap := gap.push ⟨p.step, y - avg⟩
  let ab ← meanGap pair.toList
  let rb ← meanGap gap.toList
  let time ← refs.mapM (number · "avg_ms")
  let mut notes := #[s!"left={left} right={right} reference_runs={refs.size}"]
  let wins := pair.filter (·.loss > 0)
  notes := notes.push s!"left lower at {wins.size}/{pair.size} checkpoints"
  if let some step := firstHit l (← number b "final_four") then
    notes := notes.push s!"left reached right endpoint by {step * tokens} tokens"
  if let some step := firstHit r (← number a "final_four") then
    notes := notes.push s!"right reached left endpoint by {step * tokens} tokens"
  let target := average (← refs.mapM (number · "final_four"))
  let delta := (← number b "final_four") - (← number a "final_four")
  let excess := (← number b "final_four") - target
  if delta > 0 && excess > 0 then
    notes := notes.push s!"fraction of gap to tie reference={decimal (excess / delta)}"
  notes := notes.push s!"mean gap right-left={decimal ab} right-reference={decimal rb}"
  notes := notes.push s!"mean gap left-reference={decimal (rb - ab)}"
  let sizes ← refs.mapM (number · "params")
  let size ← number a "params"
  if sizes.any (· != size) then
    notes := notes.push "Different model sizes. Reference is descriptive only."
  notes := notes.push s!"reference mean step ms={decimal (average time)}"
  for run in [a, b] do
    let tag ← (← run.getObjVal? "tag").getStr?
    let ms ← number run "avg_ms"
    let ctx ← number run "ctx_gain"
    notes := notes.push s!"{tag} step ms={decimal ms} context gain={decimal ctx}"
  return (rows, notes)

private def readJson (path : String) : IO Json := do
  IO.ofExcept (Json.parse (← IO.FS.readFile path))

def run (args : List String) : IO Unit := do
  let [base, sweep, left, right, raw] := args
    | throw (IO.userError "expected reference sweep left right tokens-per-round")
  let some n := raw.toNat? | throw (IO.userError "invalid tokens per round")
  let (rows, notes) ← IO.ofExcept (compareRuns (← readJson base) (← readJson sweep) left right n)
  for row in rows do IO.println row
  for note in notes do IO.eprintln note

end BauxResearch.Complexity.Horizon

def main (args : List String) : IO Unit := BauxResearch.Complexity.Horizon.run args
