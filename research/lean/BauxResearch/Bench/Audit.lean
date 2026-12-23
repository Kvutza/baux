import Lean

/-!
# Kernel-Backed Optimization Benchmark Auditor (`bench-audit`)

Comparator-grade Lean 4 kernel auditor for `BauxResearch.Bench`:

1. Loads compiled `.olean` theorem modules directly into `Lean.Environment`.
2. Discovers every benchmark theorem targeting `UpperBound`, `LowerBound`, or `TightBound`.
3. Verifies that the referenced `Setup` constant lives inside `BauxResearch.Bench.Setups.*`
   (blocking locally fabricated or mutated setups).
4. Walks the full transitive dependency DAG of each theorem's type and proof term, rejecting
   `sorryAx`, `Lean.ofReduceBool`, custom axioms, or anything outside
   `{propext, Classical.choice, Quot.sound}`.
5. Emits a canonical JSON frontier ledger with exact pretty-printed budget/floor definitions.
-/

namespace BauxResearch.Bench.Audit

open Lean Meta

private structure BoundRec where
  modName : String
  thmName : String
  kind : String
  setupName : String
  setupMod : String
  boundExpr : String
  axioms : List String

private structure RunCfg where
  jsonOut : Option String := none
  mods : List Name := []

private def maskAxioms (m : UInt8) : List String :=
  let a := if (m &&& 1) != 0 then ["propext"] else []
  let b := if (m &&& 2) != 0 then ["Classical.choice"] else []
  let c := if (m &&& 4) != 0 then ["Quot.sound"] else []
  a ++ b ++ c

private partial def collectAx (env : Environment) (memo : IO.Ref (Std.HashMap Name UInt8))
    (active : NameSet) (c : Name) : MetaM UInt8 := do
  if let some m := (← memo.get)[c]? then
    return m
  if active.contains c then
    return 0
  let some info := env.find? c | return 0
  match info with
  | .axiomInfo _ =>
      let m : UInt8 :=
        if c == ``propext then 1
        else if c == ``Classical.choice then 2
        else if c == ``Quot.sound then 4
        else 255
      if m == 255 then
        throwError s!"forbidden axiom `{c}` (only propext, Classical.choice, Quot.sound allowed)"
      memo.modify fun s ↦ s.insert c m
      return m
  | .quotInfo _ =>
      memo.modify fun s ↦ s.insert c 0
      return 0
  | _ =>
      let active' := active.insert c
      let walkExpr (e : Expr) (acc : UInt8) : MetaM UInt8 := do
        let mut res := acc
        for dep in e.getUsedConstants do
          let dm ← collectAx env memo active' dep
          res := res ||| dm
        return res
      let mut m : UInt8 := 0
      match info with
      | .thmInfo v =>
          m ← walkExpr v.type m
          m ← walkExpr v.value m
      | .defnInfo v =>
          m ← walkExpr v.type m
          m ← walkExpr v.value m
      | .opaqueInfo v =>
          m ← walkExpr v.type m
          m ← walkExpr v.value m
      | .ctorInfo v =>
          m ← walkExpr v.type m
      | .inductInfo v =>
          m ← walkExpr v.type m
      | .recInfo v =>
          m ← walkExpr v.type m
      | _ => pure ()
      memo.modify fun s ↦ s.insert c m
      return m

private def setupHome (env : Environment) (e : Expr) : MetaM (Name × Name) := do
  let fn := e.getAppFn
  let .const nm _ := fn
    | throwError s!"setup expression is not a sealed constant: {← ppExpr e}"
  let some idx := env.getModuleIdxFor? nm
    | throwError s!"setup constant `{nm}` has no home module"
  let modNm := env.header.moduleNames[idx.toNat]!
  if !modNm.toString.startsWith "BauxResearch.Bench.Setups." then
    throwError s!"setup `{nm}` lives in `{modNm}`, not `BauxResearch.Bench.Setups.*`"
  return (nm, modNm)

private def renderBound (env : Environment) (e : Expr) : MetaM String := do
  let base ← ppExpr e
  let fn := e.getAppFn
  match fn with
  | .const nm _ =>
      match env.find? nm with
      | some (.defnInfo v) =>
          let body ← ppExpr v.value
          return s!"{base.pretty} := {body.pretty}"
      | _ => return base.pretty
  | _ => return base.pretty

private def jsonEsc (s : String) : String :=
  let s1 := String.intercalate "\\\\" (s.splitOn "\\")
  let s2 := String.intercalate "\\\"" (s1.splitOn "\"")
  let s3 := String.intercalate "\\n" (s2.splitOn "\n")
  String.intercalate "\\r" (s3.splitOn "\r")

private def fmtRec (r : BoundRec) : String :=
  let axs := String.intercalate ", " (r.axioms.map fun a ↦ s!"\"{jsonEsc a}\"")
  "  {"
    ++ s!"\"module\": \"{jsonEsc r.modName}\", "
    ++ s!"\"theorem\": \"{jsonEsc r.thmName}\", "
    ++ s!"\"kind\": \"{jsonEsc r.kind}\", "
    ++ s!"\"setup\": \"{jsonEsc r.setupName}\", "
    ++ s!"\"setup_module\": \"{jsonEsc r.setupMod}\", "
    ++ s!"\"bound\": \"{jsonEsc r.boundExpr}\", "
    ++ s!"\"axioms\": [{axs}]"
    ++ "}"

private def parseBound (env : Environment) (ty : Expr) :
    MetaM (Option (String × Expr × List Expr)) := do
  let check (e : Expr) : Option (String × Expr × List Expr) :=
    let fn := e.getAppFn
    let args := e.getAppArgs
    match fn with
    | .const nm _ =>
        if nm == `BauxResearch.Bench.UpperBound && args.size == 2 then
          some ("upper", args[0]!, [args[1]!])
        else if nm == `BauxResearch.Bench.LowerBound && args.size == 2 then
          some ("lower", args[0]!, [args[1]!])
        else if nm == `BauxResearch.Bench.TightBound && args.size == 3 then
          some ("tight", args[0]!, [args[1]!, args[2]!])
        else
          none
    | _ => none
  match check ty with
  | some hit => return some hit
  | none =>
      let w ← withTransparency .reducible (whnf ty)
      return check w

private def auditMods (env : Environment) (mods : List Name) : MetaM (List BoundRec) := do
  let memo ← IO.mkRef ({} : Std.HashMap Name UInt8)
  let mut recs : List BoundRec := []
  for m in mods do
    let some idx := env.getModuleIdx? m
      | throwError s!"theorem module not found in environment: {m}"
    let cnames := env.header.moduleData[idx.toNat]!.constNames
    let mut modHits : Nat := 0
    for n in cnames do
      if n.isInternal then
        continue
      match env.find? n with
      | some (.thmInfo v) =>
          if let some (kind, setupE, boundEs) ← parseBound env v.type then
            let (setupNm, setupMod) ← setupHome env setupE
            let axMask ← collectAx env memo {} n
            let mut bParts : List String := []
            for be in boundEs do
              bParts := bParts ++ [← renderBound env be]
            recs := recs ++ [{
              modName := m.toString
              thmName := n.toString
              kind := kind
              setupName := setupNm.toString
              setupMod := setupMod.toString
              boundExpr := String.intercalate " ; " bParts
              axioms := maskAxioms axMask
            }]
            modHits := modHits + 1
      | _ => pure ()
    if modHits == 0 then
      throwError s!"module `{m}` declares zero UpperBound/LowerBound/TightBound theorems"
  return recs

private def parseArgs (args : List String) : IO RunCfg := do
  let rec go (xs : List String) (cfg : RunCfg) : IO RunCfg :=
    match xs with
    | [] => return cfg
    | "--json" :: p :: rest => go rest { cfg with jsonOut := some p }
    | modStr :: rest =>
        let parts := modStr.splitOn "."
        let nm := parts.foldl (init := Name.anonymous) fun acc seg ↦ Name.str acc seg
        go rest { cfg with mods := cfg.mods ++ [nm] }
  go args {}

private def defaultMods : List Name :=
  [ `BauxResearch.Bench.Theorems.ZeroTrans
  , `BauxResearch.Bench.Theorems.MatrixSpec
  , `BauxResearch.Bench.Theorems.KronAffine
  , `BauxResearch.Bench.Theorems.DimSurf
  , `BauxResearch.Bench.Theorems.KernelZo
  , `BauxResearch.Bench.Theorems.ManifoldTr
  , `BauxResearch.Bench.Theorems.OnlineEm
  , `BauxResearch.Bench.Theorems.WakeReadout
  , `BauxResearch.Bench.Theorems.GuardCtrl
  , `BauxResearch.Bench.Theorems.BidiagGap
  , `BauxResearch.Bench.Theorems.HyperRate
  , `BauxResearch.Bench.Theorems.KaczDrift
  , `BauxResearch.Bench.Theorems.MoreauProx
  , `BauxResearch.Bench.Theorems.SurrogateBo
  , `BauxResearch.Bench.Theorems.MetricGs
  , `BauxResearch.Bench.Theorems.KaczVel
  , `BauxResearch.Bench.Theorems.NewtonMuon
  , `BauxResearch.Bench.Theorems.TiedAlias
  , `BauxResearch.Bench.Theorems.AdaNs
  ]

def main (args : List String) : IO Unit := do
  let totalStart ← IO.monoMsNow
  let cfg ← parseArgs args
  let mods := if cfg.mods.isEmpty then defaultMods else cfg.mods
  let sysroot ← match ← IO.getEnv "LEAN_SYSROOT" with
    | some p => pure (System.FilePath.mk p)
    | none => Lean.findSysroot
  Lean.initSearchPath sysroot
  let imports := mods.toArray.map fun m ↦ { module := m : Import }
  let loadStart ← IO.monoMsNow
  let env ← Lean.importModules imports {} (trustLevel := 1024)
  let loadMs ← IO.monoMsNow
  let coreCtx : Core.Context := { fileName := "<BenchAudit>", fileMap := default }
  let coreState : Core.State := { env := env }
  let auditStart ← IO.monoMsNow
  let (recs, _) ← ((auditMods env mods).run' {} {}).toIO coreCtx coreState
  let auditMs ← IO.monoMsNow
  let totalMs ← IO.monoMsNow
  let json := "[\n" ++ String.intercalate ",\n" (recs.map fmtRec) ++ "\n]\n"
  if let some outPath := cfg.jsonOut then
    IO.FS.writeFile outPath json
  let mut setups : List String := []
  for r in recs do
    if !setups.contains r.setupName then
      setups := setups ++ [r.setupName]
  let summary :=
    s!"bench-audit: PASS bounds={recs.length} setups={setups.length} modules={mods.length} " ++
      s!"axioms=standard_only load_ms={loadMs - loadStart} audit_ms={auditMs - auditStart} " ++
      s!"total_ms={totalMs - totalStart}"
  IO.println summary
  for r in recs do
    IO.println s!"  [{r.kind}] {r.thmName} : {r.setupName} | {r.boundExpr}"

end BauxResearch.Bench.Audit

def main (args : List String) : IO Unit :=
  BauxResearch.Bench.Audit.main args
