import Lean

/-! Inspect checked theorem dependencies in the compiled research modules. -/
open Lean

private def loadProofs : IO Environment := do
  Lean.initSearchPath (← Lean.findSysroot)
  Lean.importModules #[{ module := `BauxResearch }, { module := `BauxResearch.Semantics.Optimizer }] {}

/-- Follow theorem statements and proof terms through local definitions. -/
private partial def visit (env : Environment) (n : Name) (seen : NameSet) : NameSet := Id.run do
  if seen.contains n then return seen
  let some idx := env.getModuleIdxFor? n | return seen
  unless (`BauxResearch).isPrefixOf env.header.moduleNames[idx.toNat]! do return seen
  let some info := env.find? n | return seen
  let mut acc := seen.insert n
  for dep in info.getUsedConstantsAsSet.toList do
    acc := visit env dep acc
  return acc

private def witnesses (env : Environment) : NameMap (List String) := Id.run do
  let mut hits : NameMap (List String) := {}
  for m in env.header.moduleNames do
    unless (`BauxResearch).isPrefixOf m && !(`BauxResearch.Generated).isPrefixOf m do continue
    let some idx := env.getModuleIdx? m | continue
    for n in env.header.moduleData[idx.toNat]!.constNames do
      if n.isInternal || (`BauxResearch.Generated).isPrefixOf n then continue
      let some (.thmInfo _) := env.find? n | continue
      for dep in (visit env n {}).toList do
        if (`BauxResearch.Generated).isPrefixOf dep then
          hits := hits.insert dep (n.toString :: (hits.find? dep).getD [])
  return hits

/-- Dependency evidence alone cannot establish that a test is redundant. -/
def main (args : List String) : IO Unit := do
  if args.isEmpty then throw <| IO.userError "expected extraction roots"
  let env ← loadProofs
  let hits := witnesses env
  let count := `BauxResearch.Generated.Optimizer.optimizer.param_tree.total_count
  unless ((hits.find? count).getD []).contains "BauxResearch.Semantics.Optimizer.totalMatch" do
    throw <| IO.userError "missing totalMatch witness for the parameter-count test"
  let mut rows := #[]
  let mut linked := 0
  let mut missing := 0
  for arg in args do
    let direct := arg.toName
    let alt := Name.str (Name.str direct.getPrefix "impl") direct.getString!
    let name := if env.contains direct then direct else alt
    let present := env.contains name
    let proofs := (hits.find? name).getD []
    if !proofs.isEmpty then linked := linked + 1
    if !present then missing := missing + 1
    rows := rows.push <| Json.mkObj [
      ("root", toJson arg), ("resolved", toJson present),
      ("theorems", toJson proofs)]
  IO.eprintln s!"{linked}/{args.length} roots in theorem dependencies, {missing} unresolved"
  IO.println <| Json.compress <| Json.mkObj [
    ("roots", toJson args.length), ("linked", toJson linked),
    ("unresolved", toJson missing), ("dependencies", Json.arr rows)]
