module

public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-! Interactive search for inexpensive arithmetic proofs. -/

public meta section
namespace BauxResearch.Complexity.Search
open Lean Elab Tactic

private def trial (tac : TSyntax `tactic) : TacticM (Option (Nat × Expr)) := do
  let initial ← saveState
  let goal ← getMainGoal
  try
    let start ← IO.getNumHeartbeats
    Term.withoutErrToSorry <| withoutRecover (evalTactic tac)
    unless (← getUnsolvedGoals).isEmpty do return none
    let cost := (← IO.getNumHeartbeats) - start
    let proof ← instantiateMVars (mkMVar goal)
    if proof.hasSorry || proof.hasExprMVar then return none
    return some (cost, proof)
  catch ex =>
    if ex.isInterrupt then throw ex
    return none
  finally
    initial.restore (restoreInfo := true)

private def inputs (proof : Expr) (args : Array Term) : TacticM (Array Term) := do
  let mut result := args
  for id in (collectFVars {} proof).fvarIds do
    let decl ← id.getDecl
    if !decl.isImplementationDetail && (← Meta.isProp decl.type) then
      result := result.push (mkIdent decl.userName)
  return result

private def restricted (hs : Array Term) (linear : Bool) : TacticM (TSyntax `tactic) := do
  if linear then
    `(tactic| linarith only [$hs,*])
  else
    `(tactic| nlinarith only [$hs,*])

-- Delete one premise at a time. A smaller premise set can still cost more.
private def prune (hs : Array Term) (linear : Bool) :
    TacticM (Option (Nat × TSyntax `tactic)) := do
  let full ← restricted hs linear
  let some (cost, _) ← trial full | return none
  let mut best := (cost, full)
  let mut kept := hs
  for i in [:hs.size] do
    let rest := kept.eraseIdxIfInBounds (hs.size - 1 - i)
    let tac ← restricted rest linear
    if let some (small, _) ← trial tac then
      kept := rest
      if small ≤ best.1 then best := (small, tac)
  return some best

/-- Compare arithmetic tactics on the focused goal. Replace the search with the
suggested tactic to avoid paying for the trials in later builds. Optional terms
are supplied to the arithmetic solvers. -/
scoped syntax "cheap?" (" [" term,* "]")? : tactic

elab_rules : tactic
  | `(tactic| cheap?%$tk $[[$args,*]]?) => focus do
    withMainContext do
      let args := (args.map (·.getElems)).getD #[]
      let mut wins : Array (Nat × TSyntax `tactic) := #[]
      for tac in #[← `(tactic| assumption), ← `(tactic| rfl), ← `(tactic| positivity),
          ← `(tactic| ring1)] do
        if let some (cost, _) ← trial tac then wins := wins.push (cost, tac)
      let linear ← if args.isEmpty then `(tactic| linarith) else `(tactic| linarith [$args,*])
      let nonlinear ← if args.isEmpty then `(tactic| nlinarith) else `(tactic| nlinarith [$args,*])
      for tac in #[linear, nonlinear] do
        if !wins.isEmpty && tac == nonlinear then break
        if let some (cost, proof) ← trial tac then
          wins := wins.push (cost, tac)
          let hs ← inputs proof args
          if let some candidate ← prune hs true then
            wins := wins.push candidate
          else if let some candidate ← prune hs false then
            wins := wins.push candidate
          break
      let some (cost, best) := (wins.qsort (fun a b => a.1 < b.1))[0]?
        | throwError "No arithmetic candidate closed the goal"
      Term.withoutErrToSorry <| withoutRecover (evalTactic best)
      unless (← getUnsolvedGoals).isEmpty do throwError "Incomplete tactic replay"
      Meta.Tactic.TryThis.addSuggestion tk best (origSpan? := ← getRef)
        (header := s!"Best trial ({cost / 1000} heartbeats): ")

end BauxResearch.Complexity.Search
end

open scoped BauxResearch.Complexity.Search

#guard_msgs (drop info) in
example (x y : Int) (h : x < y) : x ≤ y ∧ y = y := by
  constructor
  cheap?
  rfl

#guard_msgs (drop info) in
example (x : Int) : 0 ≤ x ^ 2 := by
  fail_if_success have : x < x := by cheap?
  cheap? [sq_nonneg x]
