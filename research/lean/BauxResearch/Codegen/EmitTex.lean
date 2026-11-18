import Lean

/-!
# Type-Directed Kernel-Backed Lean 4 to LaTeX Emitter

Walks compiled `.olean` modules directly through `Lean.Environment` and `Lean.Meta`:
1. Recursive precedence-aware `Expr -> LaTeX` compiler (`exprToTex`) over Mathlib
   algebra, norms, inner products, matrices, sums/products, quantifiers, and sets —
   zero raw `instHMul`/`OfNat`/`inst✝` leakage.
2. Classifies every local variable's Lean kernel type (`Matrix`, Hilbert vector,
   linear operator, `Set`/`Finset`/`Submodule`, ambient space, function, probability,
   scalar, IR kernel) and emits semantic `baux_math.sty` font-family macros
   (`\bMat`, `\bVec`, `\bOp`, `\bSet`, `\bSpc`, `\bFun`, `\bPrb`, `\bScl`, `\bNum`,
   `\bCode`) rendered via `unicode-math` under `tectonic`.
3. Hard-fails on `sorryAx` or any axiom outside `{propext, Classical.choice, Quot.sound}`.
4. Orders declarations topologically via `ConstantInfo.getUsedConstantsAsSet`.
5. Supports `report` (automatic technical ledger) and `paper` (Gate 3 publication mode
   with proof-DAG `\ref{...}` checking and zero-Lean-leak linting), plus `--tables`
   for `booktabs` empirical verification tables.
-/

namespace BauxResearch.Codegen.EmitTex

open Lean Meta

inductive Mode where
  | report
  | paper
  deriving BEq, Repr

inductive SymKind where
  | scl
  | vec
  | mat
  | op
  | set
  | fam
  | spc
  | funK
  | prb
  | code
  deriving BEq, Repr

structure DocTags where
  title : Option String := none
  kind : Option String := none
  label : Option String := none
  statement : Option String := none
  proof : Option String := none
  cites : List String := []
  prose : String := ""

structure DeclInfo where
  name : Name
  modName : Name
  shortName : String
  kind : String
  label : String
  title : String
  tags : DocTags
  vars : List (String × SymKind × String)
  hyps : List String
  bodyTex : String
  deps : List Name
  transDeps : List Name
  axioms : List Name

structure RunCfg where
  mode : Mode := .report
  theme : String := "bv"
  title : String := "BAUX Formalized Optimization Ledger"
  author : String := ""
  outPath : Option String := none
  tablePath : Option String := none
  onlyThms : Bool := false
  mods : List Name := []

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

private def hasSubstr (s sub : String) : Bool :=
  (s.splitOn sub).length > 1

private def replaceAll (s old new : String) : String :=
  String.intercalate new (s.splitOn old)

private def is_decl (env : Environment) (onlyThms : Bool) (n : Name) : Bool :=
  if n.isInternal then false
  else if Lean.isAuxRecursor env n then false
  else if Lean.isNoConfusion env n then false
  else if env.isProjectionFn n then false
  else
    let s := n.toString
    if hasSubstr s "._" || hasSubstr s "_private." || hasSubstr s ".match_" then false
    else if hasSubstr s ".proof_" || hasSubstr s ".eq_" || hasSubstr s ".inj" then false
    else if hasSubstr s ".rec" || hasSubstr s ".casesOn" || hasSubstr s ".below" then false
    else if hasSubstr s ".brecOn" || hasSubstr s ".sizeOf_spec" || hasSubstr s ".mk" then false
    else if hasSubstr s ".noConfusion" || hasSubstr s ".toCtorIdx" ||
            hasSubstr s ".ofNat_ctorIdx" then false
    else
      match n with
      | .str _ last =>
          if last.startsWith "inst" || last.startsWith "_" then false
          else
            match env.find? n with
            | some (.thmInfo _) => true
            | some (.defnInfo _) => !onlyThms
            | some (.inductInfo _) => !onlyThms
            | _ => false
      | _ => false

private def declKind (env : Environment) (n : Name) : String :=
  match env.find? n with
  | some (.thmInfo _) => "theorem"
  | some (.defnInfo _) => "definition"
  | some (.inductInfo _) => "definition"
  | _ => "remark"

private def shortId (n : Name) : String :=
  match n with
  | .str _ s => s
  | _ => n.toString

private def labelPrefix (kind : String) : String :=
  match kind with
  | "theorem" => "thm"
  | "lemma" => "lem"
  | "proposition" => "prop"
  | "corollary" => "cor"
  | "definition" => "def"
  | "example" => "ex"
  | _ => "rem"

private def cleanLabel (s : String) : String :=
  String.ofList <| s.toList.map fun c ↦
    if c.isAlphanum || c == ':' || c == '_' || c == '-' then c else '_'

private def texEscape (s : String) : String :=
  let rec go (cs : List Char) (acc : List Char) : List Char :=
    match cs with
    | [] => acc.reverse
    | '\\' :: rest => go rest ("\\textbackslash{}".toList.reverse ++ acc)
    | '{' :: rest => go rest ("\\{".toList.reverse ++ acc)
    | '}' :: rest => go rest ("\\}".toList.reverse ++ acc)
    | '$' :: rest => go rest ("\\$".toList.reverse ++ acc)
    | '&' :: rest => go rest ("\\&".toList.reverse ++ acc)
    | '%' :: rest => go rest ("\\%".toList.reverse ++ acc)
    | '#' :: rest => go rest ("\\#".toList.reverse ++ acc)
    | '_' :: rest => go rest ("\\_".toList.reverse ++ acc)
    | '^' :: rest => go rest ("\\^{}".toList.reverse ++ acc)
    | '~' :: rest => go rest ("\\~{}".toList.reverse ++ acc)
    | 'ℝ' :: rest => go rest ("$\\R$".toList.reverse ++ acc)
    | 'ℕ' :: rest => go rest ("$\\N$".toList.reverse ++ acc)
    | 'ℤ' :: rest => go rest ("$\\Z$".toList.reverse ++ acc)
    | 'ℂ' :: rest => go rest ("$\\C$".toList.reverse ++ acc)
    | '≤' :: rest => go rest ("$\\le$".toList.reverse ++ acc)
    | '≥' :: rest => go rest ("$\\ge$".toList.reverse ++ acc)
    | '≠' :: rest => go rest ("$\\ne$".toList.reverse ++ acc)
    | '∈' :: rest => go rest ("$\\in$".toList.reverse ++ acc)
    | '∉' :: rest => go rest ("$\\notin$".toList.reverse ++ acc)
    | '⊆' :: rest => go rest ("$\\subseteq$".toList.reverse ++ acc)
    | '∀' :: rest => go rest ("$\\forall$".toList.reverse ++ acc)
    | '∃' :: rest => go rest ("$\\exists$".toList.reverse ++ acc)
    | '∑' :: rest => go rest ("$\\sum$".toList.reverse ++ acc)
    | '∏' :: rest => go rest ("$\\prod$".toList.reverse ++ acc)
    | '×' :: rest => go rest ("$\\times$".toList.reverse ++ acc)
    | '·' :: rest => go rest ("$\\cdot$".toList.reverse ++ acc)
    | '•' :: rest => go rest ("$\\cdot$".toList.reverse ++ acc)
    | '∘' :: rest => go rest ("$\\circ$".toList.reverse ++ acc)
    | '→' :: rest => go rest ("$\\to$".toList.reverse ++ acc)
    | '↔' :: rest => go rest ("$\\iff$".toList.reverse ++ acc)
    | '↦' :: rest => go rest ("$\\mapsto$".toList.reverse ++ acc)
    | '∞' :: rest => go rest ("$\\infty$".toList.reverse ++ acc)
    | '√' :: rest => go rest ("$\\sqrt{\\cdot}$".toList.reverse ++ acc)
    | '‖' :: rest => go rest ("$\\|$".toList.reverse ++ acc)
    | '½' :: rest => go rest ("$\\tfrac{1}{2}$".toList.reverse ++ acc)
    | 'α' :: rest => go rest ("$\\alpha$".toList.reverse ++ acc)
    | 'β' :: rest => go rest ("$\\beta$".toList.reverse ++ acc)
    | 'γ' :: rest => go rest ("$\\gamma$".toList.reverse ++ acc)
    | 'δ' :: rest => go rest ("$\\delta$".toList.reverse ++ acc)
    | 'ε' :: rest => go rest ("$\\varepsilon$".toList.reverse ++ acc)
    | 'η' :: rest => go rest ("$\\eta$".toList.reverse ++ acc)
    | 'θ' :: rest => go rest ("$\\theta$".toList.reverse ++ acc)
    | 'κ' :: rest => go rest ("$\\kappa$".toList.reverse ++ acc)
    | 'λ' :: rest => go rest ("$\\lambda$".toList.reverse ++ acc)
    | 'μ' :: rest => go rest ("$\\mu$".toList.reverse ++ acc)
    | 'ν' :: rest => go rest ("$\\nu$".toList.reverse ++ acc)
    | 'ξ' :: rest => go rest ("$\\xi$".toList.reverse ++ acc)
    | 'ρ' :: rest => go rest ("$\\rho$".toList.reverse ++ acc)
    | 'σ' :: rest => go rest ("$\\sigma$".toList.reverse ++ acc)
    | 'τ' :: rest => go rest ("$\\tau$".toList.reverse ++ acc)
    | 'φ' :: rest => go rest ("$\\varphi$".toList.reverse ++ acc)
    | 'ψ' :: rest => go rest ("$\\psi$".toList.reverse ++ acc)
    | 'ω' :: rest => go rest ("$\\omega$".toList.reverse ++ acc)
    | 'Δ' :: rest => go rest ("$\\Delta$".toList.reverse ++ acc)
    | 'Λ' :: rest => go rest ("$\\Lambda$".toList.reverse ++ acc)
    | 'Σ' :: rest => go rest ("$\\Sigma$".toList.reverse ++ acc)
    | 'Ω' :: rest => go rest ("$\\Omega$".toList.reverse ++ acc)
    | 'ᵀ' :: rest => go rest ("$^{\\mathsf{T}}$".toList.reverse ++ acc)
    | '⁻' :: '¹' :: rest => go rest ("$^{-1}$".toList.reverse ++ acc)
    | '⁻' :: '²' :: rest => go rest ("$^{-2}$".toList.reverse ++ acc)
    | '²' :: rest => go rest ("$^2$".toList.reverse ++ acc)
    | '³' :: rest => go rest ("$^3$".toList.reverse ++ acc)
    | '⁰' :: rest => go rest ("$^0$".toList.reverse ++ acc)
    | '¹' :: rest => go rest ("$^1$".toList.reverse ++ acc)
    | '⁻' :: rest => go rest ("$^-$".toList.reverse ++ acc)
    | '₀' :: rest => go rest ("$_0$".toList.reverse ++ acc)
    | '₁' :: rest => go rest ("$_1$".toList.reverse ++ acc)
    | '₂' :: rest => go rest ("$_2$".toList.reverse ++ acc)
    | '₃' :: rest => go rest ("$_3$".toList.reverse ++ acc)
    | 'ᵢ' :: rest => go rest ("$_i$".toList.reverse ++ acc)
    | 'ⱼ' :: rest => go rest ("$_j$".toList.reverse ++ acc)
    | 'ₙ' :: rest => go rest ("$_n$".toList.reverse ++ acc)
    | 'ₜ' :: rest => go rest ("$_t$".toList.reverse ++ acc)
    | '–' :: rest => go rest ("--".toList.reverse ++ acc)
    | '—' :: rest => go rest ("---".toList.reverse ++ acc)
    | '⟨' :: rest => go rest ("$\\langle$".toList.reverse ++ acc)
    | '⟩' :: rest => go rest ("$\\rangle$".toList.reverse ++ acc)
    | '⟪' :: rest => go rest ("$\\langle$".toList.reverse ++ acc)
    | '⟫' :: rest => go rest ("$\\rangle$".toList.reverse ++ acc)
    | '∂' :: rest => go rest ("$\\partial$".toList.reverse ++ acc)
    | '⊗' :: rest => go rest ("$\\otimes$".toList.reverse ++ acc)
    | '⊕' :: rest => go rest ("$\\oplus$".toList.reverse ++ acc)
    | '≈' :: rest => go rest ("$\\approx$".toList.reverse ++ acc)
    | '±' :: rest => go rest ("$\\pm$".toList.reverse ++ acc)
    | '⬝' :: 'ᵥ' :: rest => go rest ("$\\cdot$".toList.reverse ++ acc)
    | 'ᵥ' :: rest => go rest acc
    | '✝' :: rest => go rest acc
    | c :: rest => go rest (c :: acc)
  String.ofList (go s.toList [])

private def stripTicks (s : String) : String :=
  let parts := s.splitOn "`"
  let rec go (xs : List String) (inCode : Bool) (acc : String) : String :=
    match xs with
    | [] => acc
    | h :: t =>
        let seg := if inCode then s!"\\texttt\{{texEscape h}}" else texEscape h
        go t (!inCode) (acc ++ seg)
  go parts false ""

private def parseTags (raw : Option String) : DocTags :=
  match raw with
  | none => {}
  | some doc =>
      let lines := (doc.splitOn "\n").map fun l ↦ l.trimAscii.toString
      let rec go (ls : List String) (cur : String) (buf : List String) (t : DocTags) : DocTags :=
        let flush (k : String) (b : List String) (acc : DocTags) : DocTags :=
          let txt :=
            (String.intercalate " " (b.reverse.filter fun x ↦ !x.isEmpty)).trimAscii.toString
          if txt.isEmpty then acc
          else match k with
            | "title" => { acc with title := some txt }
            | "kind" => { acc with kind := some txt.toLower }
            | "label" => { acc with label := some txt }
            | "statement" => { acc with statement := some txt }
            | "proof" => { acc with proof := some txt }
            | "cite" =>
                let cs := (txt.splitOn ",").map (fun x ↦ x.trimAscii.toString)
                { acc with cites := acc.cites ++ cs.filter (fun x ↦ !x.isEmpty) }
            | _ =>
                let prev := if acc.prose.isEmpty then txt else acc.prose ++ " " ++ txt
                { acc with prose := prev }
        match ls with
        | [] => flush cur buf t
        | l :: rest =>
            let checkTag (pfx : String) : Option String :=
              if l.startsWith pfx then some ((l.drop pfx.length).toString.trimAscii.toString)
              else none
            match checkTag "@title ",
                  checkTag "@kind ",
                  checkTag "@label ",
                  checkTag "@statement ",
                  checkTag "@proof ",
                  checkTag "@cite " with
            | some v, _, _, _, _, _ => go rest "title" [v] (flush cur buf t)
            | _, some v, _, _, _, _ => go rest "kind" [v] (flush cur buf t)
            | _, _, some v, _, _, _ => go rest "label" [v] (flush cur buf t)
            | _, _, _, some v, _, _ => go rest "statement" [v] (flush cur buf t)
            | _, _, _, _, some v, _ => go rest "proof" [v] (flush cur buf t)
            | _, _, _, _, _, some v => go rest "cite" [v] (flush cur buf t)
            | _, _, _, _, _, _ => go rest cur (l :: buf) t
      go lines "prose" [] {}

private def greekStem (s : String) : String :=
  match s with
  | "α" | "alpha" => "\\alpha"
  | "β" | "beta" => "\\beta"
  | "γ" | "gamma" => "\\gamma"
  | "δ" | "delta" => "\\delta"
  | "ε" | "eps" | "epsilon" => "\\varepsilon"
  | "η" | "eta" => "\\eta"
  | "θ" | "theta" => "\\theta"
  | "κ" | "kappa" => "\\kappa"
  | "λ" | "lam" | "lambda" => "\\lambda"
  | "μ" | "mu" => "\\mu"
  | "ν" | "nu" => "\\nu"
  | "ξ" | "xi" => "\\xi"
  | "ρ" | "rho" => "\\rho"
  | "σ" | "sig" | "sigma" => "\\sigma"
  | "τ" | "tau" => "\\tau"
  | "φ" | "phi" => "\\varphi"
  | "ψ" | "psi" => "\\psi"
  | "ω" | "omega" => "\\omega"
  | "Δ" | "Delta" => "\\Delta"
  | "Λ" | "Lambda" => "\\Lambda"
  | "Σ" | "Sigma" => "\\Sigma"
  | "Ω" | "Omega" => "\\Omega"
  | "ι" | "iota" => "\\iota"
  | other => other

private def normSub (s : String) : String :=
  let rec go (cs : List Char) (acc : List Char) : List Char :=
    match cs with
    | [] => acc.reverse
    | '₀' :: rest => go rest ('0' :: '_' :: acc)
    | '₁' :: rest => go rest ('1' :: '_' :: acc)
    | '₂' :: rest => go rest ('2' :: '_' :: acc)
    | '₃' :: rest => go rest ('3' :: '_' :: acc)
    | '₄' :: rest => go rest ('4' :: '_' :: acc)
    | '₅' :: rest => go rest ('5' :: '_' :: acc)
    | '₆' :: rest => go rest ('6' :: '_' :: acc)
    | '₇' :: rest => go rest ('7' :: '_' :: acc)
    | '₈' :: rest => go rest ('8' :: '_' :: acc)
    | '₉' :: rest => go rest ('9' :: '_' :: acc)
    | 'ᵢ' :: rest => go rest ('i' :: '_' :: acc)
    | 'ⱼ' :: rest => go rest ('j' :: '_' :: acc)
    | 'ₙ' :: rest => go rest ('n' :: '_' :: acc)
    | 'ₜ' :: rest => go rest ('t' :: '_' :: acc)
    | c :: rest => go rest (c :: acc)
  String.ofList (go s.toList [])

private def cleanVar (n : Name) : String :=
  let s := shortId n
  let s0 := (s.splitOn "._@").headD s
  let s1 := normSub (replaceAll s0 "✝" "")
  if s1.isEmpty then "x" else s1

private def symMacro (k : SymKind) (raw : String) : String :=
  let wrap (base : String) : String :=
    let g := greekStem base
    let isGreek := g.startsWith "\\"
    let isUpper := match base.toList with | c :: _ => c.isUpper | [] => false
    match k with
    | .scl => if isGreek then g else s!"\\bScl\{{g}}"
    | .vec => s!"\\bVec\{{g}}"
    | .mat => s!"\\bMat\{{g}}"
    | .op => s!"\\bOp\{{g}}"
    | .set => if isUpper then s!"\\bSet\{{g}}" else s!"\\bScl\{{g}}"
    | .fam => if isUpper then s!"\\bFam\{{g}}" else s!"\\bScl\{{g}}"
    | .spc => if isUpper then s!"\\bSpc\{{g}}" else s!"\\bScl\{{g}}"
    | .funK => if isGreek then g else s!"\\bFun\{{g}}"
    | .prb => s!"\\bPrb\{{g}}"
    | .code => s!"\\bCode\{{replaceAll g "_" "\\_"}}"
  -- Split `u_j` into semantic base `\bVec{u}` + subscript `_{j}`.
  match raw.splitOn "_" with
  | [base] =>
      -- Also split trailing single digit like `x0` -> `\bScl{x}_{0}` if short.
      let cs := base.toList
      if cs.length == 2 && cs[0]!.isAlpha && cs[1]!.isDigit then
        s!"{wrap (String.ofList [cs[0]!])}_\{{cs[1]!}}"
      else
        wrap base
  | base :: subs =>
      if base.isEmpty then wrap (replaceAll raw "_" "\\_")
      else
        let sub := String.intercalate "," subs
        let subTex :=
          if sub.length == 1 then sub
          else s!"\\mathrm\{{replaceAll sub "_" "\\_"}}"
        s!"{wrap base}_\{{subTex}}"
  | [] => wrap "x"

private def kindLabel (k : SymKind) : String :=
  match k with
  | .scl => "scalar"
  | .vec => "vector"
  | .mat => "matrix"
  | .op => "operator"
  | .set => "set"
  | .fam => "family"
  | .spc => "space"
  | .funK => "function"
  | .prb => "measure"
  | .code => "kernel"

private def is_ty (ty : Expr) : Bool :=
  match ty.getAppFn.constName? with
  | some nm => hasSubstr nm.toString "Matrix"
  | none => false

private def hasFintype (dom : Expr) : MetaM Bool := do
  if dom.getAppFn.constName? == some `Fin then
    return true
  let lctx ← getLCtx
  for decl in lctx do
    if !decl.isImplementationDetail then
      match decl.type.getAppFn.constName? with
      | some nm =>
          if hasSubstr nm.toString "Fintype" then
            if decl.type.getAppArgs.any fun a ↦ a == dom then
              return true
      | none => pure ()
  return false

private def classifyHead (ty : Expr) : MetaM (Option SymKind) := do
  match ty.getAppFn with
  | .const nm _ =>
      let s := nm.toString
      if hasSubstr s "Matrix" then return some .mat
      if hasSubstr s "ContinuousLinearMap" || hasSubstr s "LinearMap" then return some .op
      if hasSubstr s "Finset" || hasSubstr s "Submodule" || hasSubstr s "AffineSubspace" then
        return some .set
      if s == "Set" then
        match ty.getAppArgs.toList with
        | [inner] =>
            let inner' ← whnf inner
            if inner'.getAppFn.constName? == some `Set then return some .fam else return some .set
        | _ => return some .set
      if hasSubstr s "Measure" || hasSubstr s "PMF" then return some .prb
      if hasSubstr s "EuclideanSpace" then return some .vec
      if hasSubstr s "TensorIr" || hasSubstr s "Kernel" || hasSubstr s "Shape" ||
         hasSubstr s "Dim" || hasSubstr s "Op" then return some .code
      if s == "Real" || s == "Nat" || s == "Int" || s == "Float" || s == "Rat" || s == "Fin" then
        return some .scl
      return none
  | .fvar _ => return some .vec
  | _ => return none

/-- Classify a Lean kernel type into a semantic mathematical font family. -/
private def classifyType (ty : Expr) : MetaM SymKind := do
  if let some k ← classifyHead ty then
    return k
  let ty ← whnf ty
  if ty.isSort then
    return .spc
  if let some k ← classifyHead ty then
    return k
  if ty.isForall then
    let dom := ty.bindingDomain!
    let cod := ty.bindingBody!
    if !cod.hasLooseBVars then
      let codWhnf ← whnf cod
      if codWhnf.getAppFn.constName? == some `Real then
        if (← hasFintype dom) || (← hasFintype (← whnf dom)) then
          return .vec
        return .funK
      if codWhnf.isForall then
        return .funK
    return .funK
  return .scl

private def collectVec (e : Expr) : Option (List Expr) :=
  let rec go (fuel : Nat) (cur : Expr) (acc : List Expr) : Option (List Expr) :=
    match fuel with
    | 0 => none
    | fuel' + 1 =>
        let fn := cur.getAppFn
        let args := cur.getAppArgs
        match fn.constName? with
        | some `Matrix.vecEmpty => some acc.reverse
        | some `Matrix.vecCons =>
            if args.size == 4 then
              go fuel' args[3]! (args[2]! :: acc)
            else
              none
        | _ => none
  go 32 e []

private def parensIf (cond : Bool) (s : String) : String :=
  if cond then s!"({s})" else s

private def stripCast (e : Expr) : Expr :=
  let fn := e.getAppFn
  let args := e.getAppArgs
  match fn.constName? with
  | some `Nat.cast | some `Int.cast | some `Rat.cast | some `Fin.val =>
      if h : args.size > 0 then args[args.size - 1] else e
  | _ => e

/-- Direct precedence-aware recursive `Expr -> LaTeX` compiler using Lean's kernel
type information to emit semantic `baux_math.sty` font-family macros cleanly. -/
private partial def exprToTex (e : Expr) (prec : Nat := 0) : MetaM String := do
  let e := stripCast e
  match e with
  | .lit (.natVal n) => return toString n
  | .lit (.strVal s) => return s!"\\text\{{texEscape s}}"
  | .sort lvl =>
      if lvl.isZero then return "\\mathrm{Prop}" else return "\\mathrm{Type}"
  | .fvar fvarId =>
      let ldecl ← fvarId.getDecl
      let sk ← classifyType ldecl.type
      return symMacro sk (cleanVar ldecl.userName)
  | .const nm _ =>
      match nm with
      | `Real => return "\\R"
      | `Nat => return "\\N"
      | `Int => return "\\Z"
      | `Complex => return "\\C"
      | `Bool => return "\\{0,1\\}"
      | `True => return "\\top"
      | `False => return "\\bot"
      | `Finset.univ => return "\\bSet{I}"
      | _ =>
          let s := shortId nm
          let safe := replaceAll s "_" "\\_"
          return s!"\\mathrm\{{safe}}"
  | .lam name dom body bi =>
      withLocalDecl name bi dom fun fv ↦ do
        let vTex ← exprToTex fv 100
        let bTex ← exprToTex (body.instantiate1 fv) 0
        return parensIf (prec > 10) s!"{vTex} \\mapsto {bTex}"
  | .forallE name dom body bi =>
      if bi == BinderInfo.instImplicit then
        withLocalDecl name bi dom fun fv ↦ exprToTex (body.instantiate1 fv) prec
      else if !body.hasLooseBVars then
        if ← isProp dom then
          let lhs ← exprToTex dom 25
          let rhs ← exprToTex body 20
          return parensIf (prec > 20) s!"{lhs} \\implies {rhs}"
        else if body.getAppFn.constName? == some `Real then
          if dom.getAppFn.constName? == some `Fin && dom.getAppArgs.size >= 1 then
            let nTex ← exprToTex dom.getAppArgs[0]! 100
            return s!"\\R^\{{nTex}}"
          else if ← hasFintype dom then
            let dTex ← exprToTex dom 100
            return s!"\\R^\{{dTex}}"
          else
            let lhs ← exprToTex dom 25
            let rhs ← exprToTex body 20
            return parensIf (prec > 20) s!"{lhs} \\to {rhs}"
        else
          let lhs ← exprToTex dom 25
          let rhs ← exprToTex body 20
          return parensIf (prec > 20) s!"{lhs} \\to {rhs}"
      else
        withLocalDecl name bi dom fun fv ↦ do
          let vTex ← exprToTex fv 100
          let dTex ← exprToTex dom 0
          let bTex ← exprToTex (body.instantiate1 fv) 0
          if bi == BinderInfo.implicit && (← whnf dom).isSort then
            return bTex
          return parensIf (prec > 15) s!"\\forall {vTex} \\in {dTex},\\; {bTex}"
  | .letE name ty val body _ =>
      let val' := val
      exprToTex (body.instantiate1 val') prec
  | .mdata _ inner => exprToTex inner prec
  | .proj _ idx struct =>
      let sTex ← exprToTex struct 90
      return s!"{sTex}_\{{idx}}"
  | .app .. =>
      let fn := e.getAppFn
      let args := e.getAppArgs
      match fn.constName? with
      -- Literals and zero/one
      | some `OfNat.ofNat =>
          if h : args.size >= 2 then
            if is_ty args[0]! then
              match args[1]! with
              | .lit (.natVal 1) => return "\\bMat{I}"
              | _ => return (← exprToTex args[1] prec)
            else
              return (← exprToTex args[1] prec)
          else return "0"
      | some `Zero.zero => return "0"
      | some `One.one =>
          if args.size >= 1 && is_ty args[0]! then return "\\bMat{I}" else return "1"
      | some `Matrix.vecCons | some `Matrix.vecEmpty =>
          if let some elems := collectVec e then
            let es ← elems.mapM fun x ↦ exprToTex x 0
            return s!"[{String.intercalate ", " es}]"
      -- Logic & relations
      | some `Eq =>
          if args.size >= 3 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} = {b}"
      | some `Ne =>
          if args.size >= 3 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} \\ne {b}"
      | some `LE.le =>
          if args.size >= 4 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} \\le {b}"
      | some `LT.lt =>
          if args.size >= 4 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} < {b}"
      | some `GE.ge =>
          if args.size >= 4 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} \\ge {b}"
      | some `GT.gt =>
          if args.size >= 4 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} > {b}"
      | some `And =>
          if args.size == 2 then
            let a ← exprToTex args[0]! 35
            let b ← exprToTex args[1]! 35
            return parensIf (prec > 30) s!"{a} \\wedge {b}"
      | some `Or =>
          if args.size == 2 then
            let a ← exprToTex args[0]! 30
            let b ← exprToTex args[1]! 30
            return parensIf (prec > 25) s!"{a} \\vee {b}"
      | some `Iff =>
          if args.size == 2 then
            let a ← exprToTex args[0]! 25
            let b ← exprToTex args[1]! 25
            return parensIf (prec > 20) s!"{a} \\iff {b}"
      | some `Not =>
          if args.size == 1 then
            let a ← exprToTex args[0]! 80
            return s!"\\neg {a}"
      | some `Exists =>
          if args.size == 2 then
            match args[1]! with
            | .lam nm dom body bi =>
                let res ← withLocalDecl nm bi dom fun fv ↦ do
                  let vTex ← exprToTex fv 100
                  let dTex ← exprToTex dom 0
                  let bTex ← exprToTex (body.instantiate1 fv) 0
                  return parensIf (prec > 15) s!"\\exists {vTex} \\in {dTex},\\; {bTex}"
                return res
            | other =>
                let o ← exprToTex other 0
                return s!"\\exists {o}"
      -- Arithmetic
      | some `HAdd.hAdd | some `Add.add =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 50
            let b ← exprToTex args[args.size - 1]! 51
            return parensIf (prec > 50) s!"{a} + {b}"
      | some `HSub.hSub | some `Sub.sub =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 50
            let b ← exprToTex args[args.size - 1]! 55
            return parensIf (prec > 50) s!"{a} - {b}"
      | some `HMul.hMul | some `Mul.mul =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 60
            let b ← exprToTex args[args.size - 1]! 61
            return parensIf (prec > 60) s!"{a} \\cdot {b}"
      | some `HSMul.hSMul | some `SMul.smul =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 65
            let b ← exprToTex args[args.size - 1]! 65
            return parensIf (prec > 60) s!"{a}\\,{b}"
      | some `HDiv.hDiv | some `Div.div =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 0
            let b ← exprToTex args[args.size - 1]! 0
            return s!"\\frac\{{a}}\{{b}}"
      | some `HPow.hPow | some `Pow.pow =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 85
            let b ← exprToTex args[args.size - 1]! 0
            return s!"\{{a}}^\{{b}}"
      | some `Neg.neg =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 75
            return parensIf (prec > 70) s!"-{a}"
      | some `Inv.inv =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 85
            return s!"\{{a}}^{-1}"
      -- Norms, inner products, functions
      | some `Norm.norm =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 0
            return s!"\\norm\{{a}}"
      | some `abs =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 0
            return s!"\\abs\{{a}}"
      | some `Inner.inner =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 0
            let b ← exprToTex args[args.size - 1]! 0
            return s!"\\inner\{{a}, {b}}"
      | some `Real.sqrt =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 0
            return s!"\\sqrt\{{a}}"
      | some `Real.exp =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 0
            return s!"\\exp\\left({a}\\right)"
      | some `Real.log =>
          if args.size >= 1 then
            let a ← exprToTex args[args.size - 1]! 0
            return s!"\\log\\left({a}\\right)"
      | some `Max.max =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 0
            let b ← exprToTex args[args.size - 1]! 0
            return s!"\\max\\left({a}, {b}\\right)"
      | some `Min.min =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 0
            let b ← exprToTex args[args.size - 1]! 0
            return s!"\\min\\left({a}, {b}\\right)"
      | some `Dist.dist =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 0
            let b ← exprToTex args[args.size - 1]! 0
            return s!"\\mathrm\{dist}\\left({a}, {b}\\right)"
      -- Big operators (Finset.sum, Finset.prod)
      | some `Finset.sum =>
          if args.size >= 2 then
            let sExpr := args[args.size - 2]!
            let fExpr := args[args.size - 1]!
            let isUniv := sExpr.getAppFn.constName? == some `Finset.univ
            match fExpr with
            | .lam nm dom body bi =>
                let res ← withLocalDecl nm bi dom fun fv ↦ do
                  let idx ← exprToTex fv 100
                  let bTex ← exprToTex (body.instantiate1 fv) 55
                  if isUniv then
                    return parensIf (prec > 55) s!"\\sum_\{{idx}} {bTex}"
                  else
                    let sTex ← exprToTex sExpr 0
                    return parensIf (prec > 55) s!"\\sum_\{{idx} \\in {sTex}} {bTex}"
                return res
            | _ =>
                let sTex ← exprToTex sExpr 0
                let fTex ← exprToTex fExpr 70
                return parensIf (prec > 55) s!"\\sum_\{{sTex}} {fTex}"
      | some `Finset.prod =>
          if args.size >= 2 then
            let sExpr := args[args.size - 2]!
            let fExpr := args[args.size - 1]!
            let isUniv := sExpr.getAppFn.constName? == some `Finset.univ
            match fExpr with
            | .lam nm dom body bi =>
                let res ← withLocalDecl nm bi dom fun fv ↦ do
                  let idx ← exprToTex fv 100
                  let bTex ← exprToTex (body.instantiate1 fv) 65
                  if isUniv then
                    return parensIf (prec > 65) s!"\\prod_\{{idx}} {bTex}"
                  else
                    let sTex ← exprToTex sExpr 0
                    return parensIf (prec > 65) s!"\\prod_\{{idx} \\in {sTex}} {bTex}"
                return res
            | _ =>
                let sTex ← exprToTex sExpr 0
                let fTex ← exprToTex fExpr 70
                return parensIf (prec > 65) s!"\\prod_\{{sTex}} {fTex}"
      -- Matrices & linear algebra
      | some `Matrix =>
          if args.size >= 3 then
            let m ← exprToTex args[0]! 100
            let n ← exprToTex args[1]! 100
            let r ← exprToTex args[2]! 100
            return s!"{r}^\{{m} \\times {n}}"
      | some `Matrix.transpose =>
          if args.size >= 1 then
            let m ← exprToTex args[args.size - 1]! 85
            return s!"\{{m}}^\{\\mathsf\{T}}"
      | some `Matrix.mulVec =>
          if args.size >= 2 then
            let m ← exprToTex args[args.size - 2]! 65
            let v ← exprToTex args[args.size - 1]! 65
            return parensIf (prec > 60) s!"{m}\\,{v}"
      | some `Matrix.vecMul =>
          if args.size >= 2 then
            let v ← exprToTex args[args.size - 2]! 65
            let m ← exprToTex args[args.size - 1]! 65
            return parensIf (prec > 60) s!"{v}^\{\\mathsf\{T}} {m}"
      | some `dotProduct =>
          if args.size >= 2 then
            let u ← exprToTex args[args.size - 2]! 65
            let v ← exprToTex args[args.size - 1]! 65
            return parensIf (prec > 60) s!"{u}^\{\\mathsf\{T}} {v}"
      | some `Matrix.vecMulVec =>
          if args.size >= 2 then
            let u ← exprToTex args[args.size - 2]! 65
            let v ← exprToTex args[args.size - 1]! 65
            return parensIf (prec > 60) s!"{u}\\,{v}^\{\\mathsf\{T}}"
      | some `Matrix.PosDef =>
          if args.size >= 1 then
            let m ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{m} \\succ 0"
      | some `Matrix.PosSemidef =>
          if args.size >= 1 then
            let m ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{m} \\succeq 0"
      | some `Matrix.trace =>
          if args.size >= 1 then
            let m ← exprToTex args[args.size - 1]! 0
            return s!"\\Tr\\left({m}\\right)"
      | some `Matrix.diagonal =>
          if args.size >= 1 then
            let d ← exprToTex args[args.size - 1]! 0
            return s!"\\diag\\left({d}\\right)"
      -- Sets & membership
      | some `Membership.mem =>
          if args.size >= 2 then
            let s ← exprToTex args[args.size - 2]! 45
            let a ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} \\in {s}"
      | some `HasSubset.Subset =>
          if args.size >= 2 then
            let a ← exprToTex args[args.size - 2]! 45
            let b ← exprToTex args[args.size - 1]! 45
            return parensIf (prec > 40) s!"{a} \\subseteq {b}"
      | some `Fin =>
          if args.size >= 1 then
            let n ← exprToTex args[0]! 0
            return s!"[{n}]"
      | some `Finset.card =>
          if args.size >= 1 then
            let s ← exprToTex args[args.size - 1]! 0
            return s!"\\abs\{{s}}"
      | some `Fintype.card =>
          if args.size >= 1 then
            let s ← exprToTex args[0]! 0
            return s!"\\abs\{{s}}"
      | some `Finset.range =>
          if args.size >= 1 then
            let n ← exprToTex args[0]! 0
            return "\\{" ++ s!"0,\\dots,{n}-1" ++ "\\}"
      | some `Module.finrank =>
          if args.size >= 2 then
            let v ← exprToTex args[1]! 0
            return s!"\\dim\\left({v}\\right)"
      | some `LinearIndependent =>
          if args.size >= 1 then
            let v ← exprToTex args[args.size - 1]! 0
            return s!"\\mathrm\{LinIndep}\\left({v}\\right)"
      | some `affineSpan =>
          if args.size >= 1 then
            let s ← exprToTex args[args.size - 1]! 0
            return s!"\\mathrm\{aff}\\left({s}\\right)"
      | some `convexHull =>
          if args.size >= 1 then
            let s ← exprToTex args[args.size - 1]! 0
            return s!"\\mathrm\{conv}\\left({s}\\right)"
      | some `ite | some `dite =>
          if args.size >= 5 then
            let c ← exprToTex args[1]! 0
            let t ← exprToTex args[3]! 0
            let f ← exprToTex args[4]! 0
            return s!"\\mathrm\{if}\\;{c}\\;\\mathrm\{then}\\;{t}\\;\\mathrm\{else}\\;{f}"
      | _ => pure ()
      -- Generic function application: retain only explicit non-typeclass arguments.
      let fnTy ← inferType fn
      let mut curTy := fnTy
      let mut visArgs : List Expr := []
      for arg in args do
        curTy ← whnf curTy
        match curTy with
        | .forallE _ _ body bi =>
            if bi == BinderInfo.default then
              visArgs := visArgs ++ [arg]
            curTy := body.instantiate1 arg
        | _ =>
            visArgs := visArgs ++ [arg]
      let fTex ← exprToTex fn 90
      if visArgs.isEmpty then
        return fTex
      else
        let argTexs ← visArgs.mapM fun a ↦ exprToTex a 0
        return s!"{fTex}({String.intercalate ", " argTexs})"
  | _ => return "\\cdot"

private def is_sort (e : Expr) : MetaM Bool := do
  let ty ← whnf e
  return ty.isSort

private def maskAxioms (m : UInt8) : List Name :=
  let a := if (m &&& 1) != 0 then [``propext] else []
  let b := if (m &&& 2) != 0 then [``Classical.choice] else []
  let c := if (m &&& 4) != 0 then [``Quot.sound] else []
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
        throwError s!"forbidden axiom `{c}` (only standard axioms allowed)"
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
      | .recInfo v =>
          m ← walkExpr v.type m
      | .inductInfo v =>
          m ← walkExpr v.type m
          for ctor in v.ctors do
            let dm ← collectAx env memo active' ctor
            m := m ||| dm
      | _ => pure ()
      memo.modify fun s ↦ s.insert c m
      return m

private def inspectDecl (env : Environment) (memo : IO.Ref (Std.HashMap Name UInt8))
    (modName n : Name) : MetaM DeclInfo := do
  let some cinfo := env.find? n
    | throwError s!"declaration not found: {n}"
  let axMask ← collectAx env memo {} n
  let axioms := maskAxioms axMask
  let doc ← Lean.findDocString? env n
  let tags := parseTags doc
  let baseKind := tags.kind.getD (declKind env n)
  let sname := shortId n
  let defaultLabel := cleanLabel s!"{labelPrefix baseKind}:{shortId modName}_{sname}"
  let label := tags.label.getD defaultLabel
  let title := tags.title.getD (replaceAll sname "_" " ")
  let (vars, hyps, bodyTex) ← forallTelescope cinfo.type fun fvars body ↦ do
    let mut vs : List (String × SymKind × String) := []
    let mut hs : List String := []
    for fv in fvars do
      let ldecl ← fv.fvarId!.getDecl
      if ldecl.binderInfo == BinderInfo.instImplicit then
        continue
      let ty := ldecl.type
      if ← isProp ty then
        let ht ← exprToTex ty 0
        hs := hs ++ [ht]
      else
        if ldecl.binderInfo == BinderInfo.implicit && (← is_sort ty) then
          continue
        let sk ← classifyType ty
        let vn ← exprToTex fv 100
        let vt ← exprToTex ty 0
        vs := vs ++ [(vn, sk, vt)]
    let bt ← exprToTex body 0
    return (vs, hs, bt)
  let used := cinfo.getUsedConstantsAsSet.toList
  return {
    name := n
    modName := modName
    shortName := sname
    kind := baseKind
    label := label
    title := title
    tags := tags
    vars := vars
    hyps := hyps
    bodyTex := bodyTex
    deps := used
    transDeps := []
    axioms := axioms
  }

private def topoOrder (decls : List DeclInfo) : List DeclInfo :=
  let allNames := decls.map fun d ↦ d.name
  let filtered := decls.map fun d ↦
    { d with deps := d.deps.filter fun dep ↦ dep != d.name && allNames.contains dep }
  let rec visit (fuel : Nat) (rem : List DeclInfo) (done : List Name)
      (acc : List DeclInfo) : List DeclInfo :=
    match fuel, rem with
    | 0, _ => acc.reverse ++ rem
    | _, [] => acc.reverse
    | fuel' + 1, _ =>
        let (ready, waiting) := rem.partition fun d ↦
          d.deps.all fun dep ↦ done.contains dep
        if ready.isEmpty then
          match rem with
          | [] => acc.reverse
          | h :: t => visit fuel' t (h.name :: done) (h :: acc)
        else
          let done' := ready.foldl (init := done) fun s d ↦ d.name :: s
          visit fuel' waiting done' (ready.reverse ++ acc)
  let ordered := visit (filtered.length + 1) filtered [] []
  let rec addTrans (xs : List DeclInfo) (m : List (Name × List Name))
      (acc : List DeclInfo) : List DeclInfo :=
    match xs with
    | [] => acc.reverse
    | d :: rest =>
        let lookup (k : Name) : List Name :=
          match m.find? fun (n, _) ↦ n == k with
          | some (_, ds) => ds
          | none => []
        let raw := d.deps ++ d.deps.flatMap lookup
        let uniq := raw.foldl (init := []) fun u x ↦ if u.contains x then u else u ++ [x]
        let d' := { d with transDeps := uniq }
        addTrans rest ((d.name, uniq) :: m) (d' :: acc)
  addTrans ordered [] []

private def extractRefs (s : String) : List String :=
  let parts := s.splitOn "\\ref{"
  match parts with
  | [] => []
  | _ :: rest =>
      rest.filterMap fun chunk ↦
        match chunk.splitOn "}" with
        | lbl :: _ => some lbl
        | [] => none

private def leakTokens : List String :=
  [".lean", "sorry", "nlinarith", "linarith", "positivity", "BauxResearch.", "Finset.", "Matrix."]

private def auditPub (decls : List DeclInfo) : IO Unit := do
  let labelMap : List (String × Name) := decls.map fun d ↦ (d.label, d.name)
  for d in decls do
    if let some prf := d.tags.proof then
      for r in extractRefs prf do
        if let some (_, targetName) := labelMap.find? fun (lbl, _) ↦ lbl == r then
          if !d.transDeps.contains targetName && targetName != d.name then
            throw <| IO.userError
              s!"proof-DAG audit failed in {d.name}: \\ref\{{r}} not in Lean closure"
      for tok in leakTokens do
        if hasSubstr prf tok then
          throw <| IO.userError s!"Gate 3 leak in {d.name} @proof: `{tok}`"
    if let some stmt := d.tags.statement then
      for tok in leakTokens do
        if hasSubstr stmt tok then
          throw <| IO.userError s!"Gate 3 leak in {d.name} @statement: `{tok}`"

private def envName (kind : String) : String :=
  match kind with
  | "theorem" | "lemma" | "proposition" | "corollary" | "definition" | "example" | "remark" => kind
  | _ => "theorem"

private def breakTop (s pat : String) : String :=
  let rec go (fuel : Nat) (cs : List Char) (pDepth bDepth : Nat) (acc : String) : String :=
    match fuel, cs with
    | 0, _ => acc ++ String.ofList cs
    | _, [] => acc
    | fuel' + 1, c :: rest =>
        if pDepth == 0 && bDepth == 0 && (String.ofList (c :: rest)).startsWith pat then
          let tail := (c :: rest).drop pat.length
          go fuel' tail 0 0 (acc ++ " \\\\\n  " ++ pat.trimAscii.toString ++ " ")
        else
          let p' := if c == '(' then pDepth + 1 else if c == ')' then pDepth - 1 else pDepth
          let b' := if c == '{' then bDepth + 1 else if c == '}' then bDepth - 1 else bDepth
          go fuel' rest p' b' (acc.push c)
  let chars := s.toList
  go (chars.length + 1) chars 0 0 ""

private def breakMath (s : String) : String :=
  if s.length <= 95 then s
  else
    let s1 := breakTop s " \\wedge "
    let s2 := breakTop s1 " \\le "
    let s3 := breakTop s2 " = "
    s3

private def renderDecl (mode : Mode) (labelLookup : Name → Option String) (d : DeclInfo) : String :=
  let env := envName d.kind
  let head := s!"\\begin\{{env}}[{texEscape d.title}]\n\\label\{{d.label}}\n"
  let body :=
    match mode, d.tags.statement with
    | _, some stmt => stmt ++ "\n"
    | _, none =>
        let intro :=
          if d.tags.prose.isEmpty then ""
          else stripTicks d.tags.prose ++ "\n\n"
        let varLine :=
          if d.vars.isEmpty then ""
          else
            let vs := d.vars.map fun (vn, _, vt) ↦ s!"\\({vn} \\in {vt}\\)"
            s!"Let {String.intercalate ", " vs}. "
        let hypLine :=
          if d.hyps.isEmpty then ""
          else
            let hs := d.hyps.map fun h ↦ s!"\\({h}\\)"
            s!"Assume {String.intercalate "; " hs}. "
        let disp := breakMath d.bodyTex
        let concl :=
          if hasSubstr disp "\\\\" then
            s!"\\begin\{multline*}\n  {disp}\n\\end\{multline*}\n"
          else
            s!"\\[\n  {disp}\n\\]\n"
        intro ++ varLine ++ hypLine ++ concl
  let tail := s!"\\end\{{env}}\n"
  let proofBlock :=
    match mode, d.tags.proof with
    | _, some prf => s!"\\begin\{proof}\n{prf}\n\\end\{proof}\n"
    | .report, none =>
        let depRefs := d.deps.filterMap labelLookup
        let depLine :=
          if depRefs.isEmpty then "Direct derivation (kernel-checked)."
          else
            let refs := String.intercalate ", " (depRefs.map fun l ↦ s!"\\ref\{{l}}")
            s!"Kernel-verified from items {refs}."
        let axNames :=
          if d.axioms.isEmpty then "none"
          else String.intercalate ", "
            (d.axioms.map fun a ↦ s!"\\texttt\{\\footnotesize {texEscape a.toString}}")
        let kinds := d.vars.map fun (_, sk, _) ↦ kindLabel sk
        let uniqKinds := kinds.foldl (init := []) fun u x ↦ if u.contains x then u else u ++ [x]
        let kindStr :=
          if uniqKinds.isEmpty then ""
          else s!" Alphabets: {String.intercalate ", " uniqKinds}."
        s!"\\begin\{remark}[Verification metadata]\n\\raggedright {depLine} Axioms: {axNames}.{kindStr}\n\\end\{remark}\n"
    | .paper, none => ""
  head ++ body ++ tail ++ proofBlock

private def renderTables (raw : String) : String :=
  let lines := raw.splitOn "\n"
  let rec flush (title : String) (rows : List (List String)) (acc : String) : String :=
    match rows.reverse with
    | [] => acc
    | hdr :: data =>
        let cols := hdr.length
        let spec :=
          if cols <= 1 then "l"
          else "l" ++ String.ofList (List.replicate (cols - 1) 'r')
        let fmtRow (cells : List String) : String :=
          String.intercalate " & " (cells.map texEscape) ++ " \\\\"
        let hdrLine := fmtRow hdr
        let bodyLines := String.intercalate "\n" (data.map fmtRow)
        let szCmd := if cols >= 5 then "\\footnotesize\\setlength{\\tabcolsep}{4pt}" else "\\small"
        let block := String.intercalate "\n" [
          "\\begin{table}[ht]",
          "\\centering",
          s!"\\caption\{{texEscape title}}",
          szCmd,
          s!"\\begin\{tabular}\{{spec}}",
          "\\toprule",
          hdrLine,
          "\\midrule",
          bodyLines,
          "\\bottomrule",
          "\\end{tabular}",
          "\\end{table}\n"
        ]
        acc ++ block
  let rec go (ls : List String) (curTitle : String) (rows : List (List String))
      (acc : String) : String :=
    match ls with
    | [] => flush curTitle rows acc
    | l :: rest =>
        let tr := l.trimAscii.toString
        if tr.isEmpty then go rest curTitle rows acc
        else if tr.startsWith "# " then
          let acc' := flush curTitle rows acc
          go rest ((tr.drop 2).toString.trimAscii.toString) [] acc'
        else
          let cells := (tr.splitOn "|").map fun c ↦ c.trimAscii.toString
          go rest curTitle (cells :: rows) acc
  go lines "Empirical Benchmark" [] ""

private def legendBlock : String :=
  String.intercalate "\n" [
    "\\section*{Type-Directed Notation Convention}",
    "Every symbol below is classified directly by the Lean~4 kernel typechecker and rendered",
    "via semantic font-family macros in \\texttt{baux\\_math.sty}:",
    "\\begin{center}\\small",
    "\\begin{tabular}{llll}",
    "\\toprule",
    "Semantic Role & Macro & Sample & Kernel Type Class \\\\",
    "\\midrule",
    "Number system & \\texttt{\\textbackslash bNum} & $\\bNum{R}, \\bNum{N}, \\bNum{Z}$ & Real / Nat / Int \\\\",
    "Scalar & \\texttt{\\textbackslash bScl} & $\\bScl{\\lambda}, \\bScl{\\eta}, \\bScl{r}$ & Scalar real or natural \\\\",
    "Vector / Hilbert elem. & \\texttt{\\textbackslash bVec} & $\\bVec{x}, \\bVec{v}, \\bVec{u}$ & Hilbert / finite vector \\\\",
    "Matrix & \\texttt{\\textbackslash bMat} & $\\bMat{W}, \\bMat{G}, \\bMat{S}$ & Matrix $d \\times d$ \\\\",
    "Linear operator & \\texttt{\\textbackslash bOp} & $\\bOp{C}, \\bOp{T}$ & Bounded linear map \\\\",
    "Set / space / subspace & \\texttt{\\textbackslash bSet}, \\texttt{\\textbackslash bSpc} & $\\bSet{S}, \\bSpc{H}$ & Set / Finset / Space \\\\",
    "Probability / measure & \\texttt{\\textbackslash bPrb} & $\\bPrb{P}, \\bPrb{E}$ & Measure / expectation \\\\",
    "Verified IR kernel & \\texttt{\\textbackslash bCode} & $\\bCode{kacz}, \\bCode{kron}$ & Deep-embedded IR AST \\\\",
    "\\bottomrule",
    "\\end{tabular}",
    "\\end{center}\n"
  ]

private def preamble (cfg : RunCfg) (modCount declCount : Nat) : String :=
  let modeDesc :=
    match cfg.mode with
    | .report =>
        s!"Auto-generated from {modCount} Lean 4 modules ({declCount} kernel-checked declarations, zero sorry, standard axioms only) using type-directed semantic math alphabets."
    | .paper =>
        s!"Assembled from {modCount} formally verified modules ({declCount} declarations) with machine-checked proof dependency verification."
  let authorLine :=
    if cfg.author.isEmpty then ""
    else s!"\\author\{{texEscape cfg.author}}\n"
  String.intercalate "\n" [
    "\\documentclass[11pt,reqno]{amsart}",
    s!"\\usepackage[theme={cfg.theme}]\{baux_math}",
    "",
    "\\begin{document}",
    "",
    s!"\\title[{texEscape cfg.title}]\{{texEscape cfg.title}}",
    authorLine ++ "\\date{\\today}",
    "",
    "\\begin{abstract}",
    texEscape modeDesc,
    "\\end{abstract}",
    "",
    "\\maketitle",
    "",
    legendBlock
  ]

private def parseArgs (args : List String) : IO RunCfg := do
  let rec go (xs : List String) (cfg : RunCfg) : IO RunCfg :=
    match xs with
    | [] => return cfg
    | "--mode" :: "paper" :: rest => go rest { cfg with mode := .paper }
    | "--mode" :: "report" :: rest => go rest { cfg with mode := .report }
    | "--theme" :: th :: rest => go rest { cfg with theme := th }
    | "--title" :: t :: rest => go rest { cfg with title := t }
    | "--author" :: a :: rest => go rest { cfg with author := a }
    | "--out" :: p :: rest => go rest { cfg with outPath := some p }
    | "--tables" :: p :: rest => go rest { cfg with tablePath := some p }
    | "--theorems" :: rest => go rest { cfg with onlyThms := true }
    | modStr :: rest =>
        let parts := modStr.splitOn "."
        let nm := parts.foldl (init := Name.anonymous) fun acc seg ↦ Name.str acc seg
        go rest { cfg with mods := cfg.mods ++ [nm] }
  go args {}

private def inspectAll (env : Environment) (onlyThms : Bool) (mods : List Name) :
    MetaM (List DeclInfo) := do
  let memo ← IO.mkRef ({} : Std.HashMap Name UInt8)
  let mut out : List DeclInfo := []
  for m in mods do
    let some idx := env.getModuleIdx? m
      | throwError s!"module not found in environment: {m}"
    let cnames := env.header.moduleData[idx.toNat]!.constNames
    for n in cnames do
      if is_decl env onlyThms n then
        let info ← inspectDecl env memo m n
        out := out ++ [info]
  return out

def main (args : List String) : IO Unit := do
  let cfg ← parseArgs args
  let mods :=
    if cfg.mods.isEmpty then
      [`BauxResearch.Optimization.NoDim,
       `BauxResearch.Optimization.KronScreen,
       `BauxResearch.Optimization.SecantOnline,
       `BauxResearch.Codegen.TensorIr]
    else cfg.mods
  let sysroot ← match ← IO.getEnv "LEAN_SYSROOT" with
    | some p => pure (System.FilePath.mk p)
    | none => Lean.findSysroot
  Lean.initSearchPath sysroot
  let imports := mods.toArray.map fun m ↦ { module := m : Import }
  let env ← Lean.importModules imports {} (trustLevel := 1024)
  let coreCtx : Core.Context := { fileName := "<EmitTex>", fileMap := default }
  let coreState : Core.State := { env := env }
  let (rawDecls, _) ← ((inspectAll env cfg.onlyThms mods).run' {} {}).toIO coreCtx coreState
  let ordered := topoOrder rawDecls
  if cfg.mode == .paper then
    auditPub ordered
  let lookup (n : Name) : Option String :=
    (ordered.find? fun d ↦ d.name == n).map fun d ↦ d.label
  let mut body := preamble cfg mods.length ordered.length
  for m in mods do
    let secTitle := shortId m
    let secDecls := ordered.filter fun d ↦ d.modName == m
    if !secDecls.isEmpty then
      body := body ++ s!"\\section\{{texEscape secTitle}}\n"
      body := body ++ s!"\\label\{sec:{cleanLabel secTitle}}\n\n"
      for d in secDecls do
        body := body ++ renderDecl cfg.mode lookup d ++ "\n"
  if let some tp := cfg.tablePath then
    let tblRaw ← IO.FS.readFile tp
    body := body ++ "\\section{Empirical Verification}\n\\label{sec:empirical}\n\n"
    body := body ++ renderTables tblRaw
  body := body ++ "\\end{document}\n"
  match cfg.outPath with
  | some p =>
      IO.FS.writeFile p body
      IO.println s!"emitted {p} ({ordered.length} decls, {mods.length} mods, {body.length} bytes)"
  | none =>
      IO.println body

end BauxResearch.Codegen.EmitTex

def main (args : List String) : IO Unit :=
  BauxResearch.Codegen.EmitTex.main args
