import Lake

open System Lake DSL

package baux_research where version := v!"0.1.0"

require mathlib from git "https://github.com/leanprover-community/mathlib4.git"@"v4.36.0"

require repl from git "https://github.com/leanprover-community/repl.git"@"v4.36.0"

require aeneas from git
  "https://github.com/AeneasVerif/aeneas.git"@"main"/"backends/lean"

require floatlib from git "https://github.com/lean-dojo/FloatLib.git"@"main"

@[default_target] lean_lib BauxResearch

@[default_target] lean_lib BauxCabi where
  roots := #[`BauxResearch.Semantics.Optimizer]
  libName := "baux__research_BauxResearch"
  defaultFacets := #[`lean_lib.static]

lean_exe «baux-research» where root := `Main

lean_exe «emit-tex» where
  root := `BauxResearch.Codegen.EmitTex
  supportInterpreter := true

lean_exe «bench-audit» where
  root := `BauxResearch.Bench.Audit
  supportInterpreter := true

target numericalShim pkg : FilePath := do
  let source ← inputFile (pkg.dir / "numerical.c") true
  buildLeanO (pkg.buildDir / "native" / "numerical.o") source #[]
    #["-fPIC", "-DLEAN_EXPORTING"]

lean_exe numerical where
  supportInterpreter := true
  root := `BauxResearch.Semantics.NumericalRuntime
  exeName := "libbaux_numerical.so"
  moreLinkObjs := #[numericalShim]
  moreLinkArgs := #["-shared"]
