import BauxResearch.Complexity.Budget

open BauxResearch.Complexity.Budget

private def axis? (token : String) : Option Axis :=
  match token.trimAscii.toString with
  | "m" => some .m
  | "n" => some .n
  | "k" => some .k
  | _ => none

#guard axis? " rank " == none

private def shape? (call : String) : Option (Axis × Axis × Axis) := do
  let args := call.splitOn ","
  guard ((← args[8]?).trimAscii.toString == "batch")
  return (← axis? (← args[9]?), ← axis? (← args[10]?), ← axis? (← args[11]?))

/-- Source layout check for direct calls. This is deliberately not a Rust parser. -/
private def matchesLowering (src : String) : Bool := Id.run do
  let [_, rest] := src.splitOn "pub(crate) fn rmt_polar(" | return false
  let body :: _ :: _ := rest.splitOn "\n}" | return false
  let sites := (body.splitOn "emit_gemm(").drop 1
  return sites.mapM shape? == some calls && (body.splitOn "emit_gemm").length == calls.length + 1

#guard !matchesLowering ""
#guard shape? "0,1,2,3,4,5,6,7,batch,k,n,m," == some (.k, .n, .m)
#guard shape? "0,1,2,3,4,5,6,7,1,k,n,m," == none

def main (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "expected path to lower_ir.rs")
  let src ← IO.FS.readFile file
  unless matchesLowering src do
    throw (IO.userError "RMT GEMM sites differ from Budget.calls")
  IO.println "Seven direct RMT GEMM shapes match."
  for (d, k) in [(256, 8), (768, 32)] do
    IO.println s!"d={d} k={k} batch=1 FLOPs={gemms 1 d d k} stateBytes={stateBytes 1 d d k}"
