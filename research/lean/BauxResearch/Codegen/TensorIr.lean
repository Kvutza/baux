module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import BauxResearch.Optimization.SecantOnline
import Mathlib.Tactic

/-!
# Typed Tensor IR with Verified Real Semantics, StableHLO Emitter, and Runtime-Shaped `#![no_std]` Rust

A minimal deep-embedded SSA numerical IR inside Lean 4 with four interpretations on the SAME AST:

1. **Exact Real Semantics (`evalReal`):** Denotes every SSA node over `ℝ`, proving mathematical
   correctness directly on the exact IR graph (`kacz_sound`, `cone_sound`, `kron_sound`,
   `kernels_valid`) for arbitrary dimension sizes.
2. **Executable Float Reference (`evalFloat`):** Computable IEEE-754 `Float` interpreter runnable
   directly via `lake env lean --run`.
3. **StableHLO MLIR Emitter (`emitHlo`):** Specializes symbolic dimensions to concrete static
   shapes and emits valid `stablehlo.*` MLIR for BAUX's pinned IREE (`llvm-cpu`, `metal-spirv`)
   and TVM GPU (`TvmExecutable::compile`) pipelines.
4. **Runtime-Shaped Zero-Alloc `#![no_std]` Rust Emitter (`emitRust`):** Preserves symbolic
   dimensions as runtime `usize` parameters (e.g., `kacz(n, ...)`, `cone(q, k, ...)`,
   `kron(d, o, t, ...)`) with `split_at_mut` over a caller-owned `scratch: &mut [f32]` buffer
   (zero `std`, zero `alloc`, zero `unsafe`, compatible with CPU, Metal host, `cuda-device`, and
   Charon/Aeneas extraction).
-/

namespace BauxResearch.Codegen.TensorIr

@[expose] public section

open scoped BigOperators

/-! ### 1. Symbolic/Concrete Dimensions, Shapes, Operations, and SSA Kernel Graph -/

inductive Dim where
  | lit (n : Nat) : Dim
  | sym (name : String) (val : Nat) : Dim
  deriving DecidableEq, Repr

def Dim.val : Dim → Nat
  | .lit n => n
  | .sym _ v => v

def Dim.rust : Dim → String
  | .lit n => toString n
  | .sym nm _ => nm

inductive Shape where
  | scl : Shape
  | vec (n : Dim) : Shape
  | mat (m n : Dim) : Shape
  deriving DecidableEq, Repr

def Shape.elems : Shape → Nat
  | .scl => 1
  | .vec n => n.val
  | .mat m n => m.val * n.val

def Shape.rustLen : Shape → String
  | .scl => "1"
  | .vec n => n.rust
  | .mat m n => s!"({m.rust} * {n.rust})"

def Shape.hloType : Shape → String
  | .scl => "tensor<f32>"
  | .vec n => s!"tensor<{n.val}xf32>"
  | .mat m n => s!"tensor<{m.val}x{n.val}xf32>"

inductive UnOp where
  | neg | abs | sqrt | exp | log | tanh | rsqrt
  deriving DecidableEq, Repr

inductive BinOp where
  | add | sub | mul | div | max | min
  deriving DecidableEq, Repr

inductive RedOp where
  | sum | max | min
  deriving DecidableEq, Repr

inductive Node where
  | arg (idx : Nat) (sh : Shape)
  | lit (num : Int) (den : Nat) (sh : Shape)
  | dimVal (d : Dim) (sh : Shape)
  | isDiag (m n : Dim)
  | un (op : UnOp) (x : Nat) (sh : Shape)
  | bin (op : BinOp) (x y : Nat) (sh : Shape)
  | select (c t f : Nat) (sh : Shape)
  | bcastRow (x : Nat) (m n : Dim)
  | bcastCol (x : Nat) (m n : Dim)
  | bcastScl (x : Nat) (sh : Shape)
  | matmul (x y : Nat) (m k n : Dim)
  | matmulT (x y : Nat) (m n k : Dim)
  | matmulTN (x y : Nat) (m n k : Dim)
  | redRow (op : RedOp) (x : Nat) (m n : Dim)
  deriving Repr

def Node.shape : Node → Shape
  | .arg _ sh => sh
  | .lit _ _ sh => sh
  | .dimVal _ sh => sh
  | .isDiag m n => .mat m n
  | .un _ _ sh => sh
  | .bin _ _ _ sh => sh
  | .select _ _ _ sh => sh
  | .bcastRow _ m n => .mat m n
  | .bcastCol _ m n => .mat m n
  | .bcastScl _ sh => sh
  | .matmul _ _ m _ n => .mat m n
  | .matmulT _ _ m n _ => .mat m n
  | .matmulTN _ _ m n _ => .mat m n
  | .redRow _ _ m _ => .vec m

structure Kernel where
  name : String
  dims : List (String × Nat)
  inputs : List (String × Shape)
  nodes : List Node
  outputs : List (String × Nat)
  deriving Repr

def nodeShape (nodes : List Node) (id : Nat) : Option Shape :=
  (nodes[id]?).map Node.shape

def nodeValid (inputs : List (String × Shape)) (nodes : List Node) (pos : Nat) : Node → Bool
  | .arg idx sh =>
      match inputs[idx]? with
      | some (_, s) => decide (s = sh)
      | none => false
  | .lit _ den _ => decide (0 < den)
  | .dimVal d _ => decide (0 < d.val)
  | .isDiag _ _ => true
  | .un _ x sh => decide (x < pos) && decide (nodeShape nodes x = some sh)
  | .bin _ x y sh =>
      decide (x < pos) && decide (y < pos) &&
        decide (nodeShape nodes x = some sh) && decide (nodeShape nodes y = some sh)
  | .select c t f sh =>
      decide (c < pos) && decide (t < pos) && decide (f < pos) &&
        decide (nodeShape nodes c = some sh) &&
        decide (nodeShape nodes t = some sh) &&
        decide (nodeShape nodes f = some sh)
  | .bcastRow x m _ => decide (x < pos) && decide (nodeShape nodes x = some (.vec m))
  | .bcastCol x _ n => decide (x < pos) && decide (nodeShape nodes x = some (.vec n))
  | .bcastScl x _ => decide (x < pos) && decide (nodeShape nodes x = some .scl)
  | .matmul x y m k n =>
      decide (x < pos) && decide (y < pos) &&
        decide (nodeShape nodes x = some (.mat m k)) &&
        decide (nodeShape nodes y = some (.mat k n))
  | .matmulT x y m n k =>
      decide (x < pos) && decide (y < pos) &&
        decide (nodeShape nodes x = some (.mat m k)) &&
        decide (nodeShape nodes y = some (.mat n k))
  | .matmulTN x y m n k =>
      decide (x < pos) && decide (y < pos) &&
        decide (nodeShape nodes x = some (.mat k m)) &&
        decide (nodeShape nodes y = some (.mat k n))
  | .redRow _ x m n =>
      decide (x < pos) && decide (0 < n.val) && decide (nodeShape nodes x = some (.mat m n))

def Kernel.wellTyped (kern : Kernel) : Bool :=
  let okNodes := (List.range kern.nodes.length).all fun pos ↦
    match kern.nodes[pos]? with
    | some nd => nodeValid kern.inputs kern.nodes pos nd
    | none => false
  let okOuts := kern.outputs.all fun (_, id) ↦ decide (id < kern.nodes.length)
  okNodes && okOuts

def Kernel.scratchLen (kern : Kernel) : Nat :=
  kern.nodes.foldl (fun acc nd ↦
    match nd with
    | .arg _ _ => acc
    | _ => acc + nd.shape.elems) 0

def Kernel.scratchExpr (kern : Kernel) : String :=
  let terms := kern.nodes.filterMap fun nd ↦
    match nd with
    | .arg _ _ => none
    | _ => some nd.shape.rustLen
  if terms.isEmpty then "0" else String.intercalate " + " terms

/-! ### 2. Concrete Optimization Kernels Defined in `TensorIr` -/

/-- Dead-zone RKHS Kaczmarz update kernel (`SecantOnline.kacz_noisy`) on `n` observations:
computes `s = max(e - eta, 0) - max(-e - eta, 0)`, `step = s / diag`, and
`nextRad = max(radSq - s^2 / diag, 0)`. -/
def kaczKernel (n : Nat) : Kernel :=
  let dn := Dim.sym "n" n
  let s := Shape.vec dn
  { name := "kacz"
    dims := [("n", n)]
    inputs := [("y", s), ("pred", s), ("eta", s), ("diag", s), ("rad_sq", s)]
    nodes := [
      .arg 0 s,                -- 0: y
      .arg 1 s,                -- 1: pred
      .arg 2 s,                -- 2: eta
      .arg 3 s,                -- 3: diag
      .arg 4 s,                -- 4: rad_sq
      .lit 0 1 s,              -- 5: 0
      .bin .sub 0 1 s,         -- 6: e = y - pred
      .bin .sub 6 2 s,         -- 7: e - eta
      .bin .max 7 5 s,         -- 8: pos = max(e - eta, 0)
      .un .neg 6 s,            -- 9: -e
      .bin .sub 9 2 s,         -- 10: -e - eta
      .bin .max 10 5 s,        -- 11: neg = max(-e - eta, 0)
      .bin .sub 8 11 s,        -- 12: s = pos - neg
      .bin .div 12 3 s,        -- 13: step = s / diag
      .bin .mul 12 12 s,       -- 14: s^2
      .bin .div 14 3 s,        -- 15: s^2 / diag
      .bin .sub 4 15 s,        -- 16: rad_sq - s^2 / diag
      .bin .max 16 5 s         -- 17: next_rad = max(rad_sq - s^2 / diag, 0)
    ]
    outputs := [("step", 13), ("next_rad", 17)] }

/-- Multi-anchor tilted RKHS cone enclosure kernel (`SecantOnline.cone_cert`, `cone_zoom`)
for `q` candidates and `k` retrieved anchors per candidate. -/
def coneKernel (q k : Nat) : Kernel :=
  let dq := Dim.sym "q" q
  let dk := Dim.sym "k" k
  let mqk := Shape.mat dq dk
  let vq := Shape.vec dq
  { name := "cone"
    dims := [("q", q), ("k", k)]
    inputs := [
      ("anchor_y", mqk),
      ("cand_pred", vq),
      ("anchor_pred", mqk),
      ("kern_dist", mqk),
      ("rad", mqk),
      ("noise", mqk)
    ]
    nodes := [
      .arg 0 mqk,              -- 0: anchor_y [q, k]
      .arg 1 vq,               -- 1: cand_pred [q]
      .arg 2 mqk,              -- 2: anchor_pred [q, k]
      .arg 3 mqk,              -- 3: kern_dist [q, k]
      .arg 4 mqk,              -- 4: rad [q, k]
      .arg 5 mqk,              -- 5: noise [q, k]
      .bcastRow 1 dq dk,       -- 6: broadcast cand_pred [q, k]
      .bin .sub 6 2 mqk,       -- 7: cand_pred - anchor_pred
      .bin .add 0 7 mqk,       -- 8: mu = anchor_y + cand_pred - anchor_pred
      .bin .mul 4 3 mqk,       -- 9: rad * kern_dist
      .bin .add 9 5 mqk,       -- 10: margin = rad * kern_dist + noise
      .bin .sub 8 10 mqk,      -- 11: lo_mat = mu - margin
      .bin .add 8 10 mqk,      -- 12: hi_mat = mu + margin
      .redRow .max 11 dq dk,   -- 13: low = max_j lo_mat
      .redRow .min 12 dq dk    -- 14: high = min_j hi_mat
    ]
    outputs := [("low", 13), ("high", 14)] }

/-- Streaming right-sided Kronecker precision & cross-covariance kernel (`KronScreen.stream_pd`):
computes `prec = rho * prior_s + x @ x^T + lam * eye` and `grad = res @ x^T`. -/
def kronKernel (d o t : Nat) : Kernel :=
  let dd := Dim.sym "d" d
  let do_ := Dim.sym "o" o
  let dt := Dim.sym "t" t
  let mdd := Shape.mat dd dd
  let mdt := Shape.mat dd dt
  let mot := Shape.mat do_ dt
  { name := "kron"
    dims := [("d", d), ("o", o), ("t", t)]
    inputs := [
      ("prior_s", mdd),
      ("act_x", mdt),
      ("res_r", mot),
      ("eye", mdd),
      ("rho", .scl),
      ("lam", .scl)
    ]
    nodes := [
      .arg 0 mdd,              -- 0: prior_s [d, d]
      .arg 1 mdt,              -- 1: act_x [d, t]
      .arg 2 mot,              -- 2: res_r [o, t]
      .arg 3 mdd,              -- 3: eye [d, d]
      .arg 4 .scl,             -- 4: rho []
      .arg 5 .scl,             -- 5: lam []
      .bcastScl 4 mdd,         -- 6: rho [d, d]
      .bcastScl 5 mdd,         -- 7: lam [d, d]
      .bin .mul 6 0 mdd,       -- 8: rho * prior_s
      .matmulT 1 1 dd dd dt,   -- 9: act_x @ act_x^T [d, d]
      .bin .add 8 9 mdd,       -- 10: rho * prior_s + act_x @ act_x^T
      .bin .mul 7 3 mdd,       -- 11: lam * eye
      .bin .add 10 11 mdd,     -- 12: prec = rho * prior_s + act_x @ act_x^T + lam * eye
      .matmulT 2 1 do_ dd dt   -- 13: grad = res_r @ act_x^T [o, d]
    ]
    outputs := [("prec", 12), ("grad", 13)] }

/-- Online Bayesian precision and message EMA kernel (`boep_prec_ema`, `boep_msg_ema`,
`boep_gram_ema`) on `n` elements: computes `ema_out = beta * ema_in + (1 - beta) * batch_p`
(reducing identically to `batch_p` at cold start `beta = 0`). -/
def precemaKernel (n : Nat) : Kernel :=
  let dn := Dim.sym "n" n
  let s := Shape.vec dn
  { name := "precema"
    dims := [("n", n)]
    inputs := [("batch_p", s), ("ema_in", s), ("beta", .scl)]
    nodes := [
      .arg 0 s,                -- 0: batch_p [n]
      .arg 1 s,                -- 1: ema_in [n]
      .arg 2 .scl,             -- 2: beta []
      .lit 1 1 s,              -- 3: 1 [n]
      .bcastScl 2 s,           -- 4: beta [n]
      .bin .sub 3 4 s,         -- 5: 1 - beta [n]
      .bin .mul 4 1 s,         -- 6: beta * ema_in [n]
      .bin .mul 5 0 s,         -- 7: (1 - beta) * batch_p [n]
      .bin .add 6 7 s          -- 8: ema_out = beta * ema_in + (1 - beta) * batch_p [n]
    ]
    outputs := [("ema_out", 8)] }

/-- Per-slice diagonal precision EMA and trace-normalized inverse kernel (`boep_diag_inv`) on
`b` slices of width `n`: computes `ema_out = beta * ema_in + (1 - beta) * batch_d`,
`mean[r] = (∑_c max(ema_out[r, c], 0)) / n`, `norm = max(ema_out, 0) / max(mean, floor)`,
and `inv_out = 1 / max(norm + ridge, floor)`. -/
def diaginvKernel (b n : Nat) : Kernel :=
  let db := Dim.sym "b" b
  let dn := Dim.sym "n" n
  let mbn := Shape.mat db dn
  let vb := Shape.vec db
  { name := "diaginv"
    dims := [("b", b), ("n", n)]
    inputs := [
      ("batch_d", mbn),
      ("ema_in", mbn),
      ("beta", .scl),
      ("ridge", .scl),
      ("floor", .scl)
    ]
    nodes := [
      .arg 0 mbn,              -- 0: batch_d [b, n]
      .arg 1 mbn,              -- 1: ema_in [b, n]
      .arg 2 .scl,             -- 2: beta []
      .arg 3 .scl,             -- 3: ridge []
      .arg 4 .scl,             -- 4: floor []
      .lit 1 1 mbn,            -- 5: 1 [b, n]
      .lit 0 1 mbn,            -- 6: 0 [b, n]
      .bcastScl 2 mbn,         -- 7: beta [b, n]
      .bin .sub 5 7 mbn,       -- 8: 1 - beta [b, n]
      .bin .mul 7 1 mbn,       -- 9: beta * ema_in [b, n]
      .bin .mul 8 0 mbn,       -- 10: (1 - beta) * batch_d [b, n]
      .bin .add 9 10 mbn,      -- 11: ema_out [b, n]
      .bin .max 11 6 mbn,      -- 12: pos = max(ema_out, 0) [b, n]
      .redRow .sum 12 db dn,   -- 13: sum = row-sum(pos) [b]
      .dimVal dn vb,           -- 14: n [b]
      .bin .div 13 14 vb,      -- 15: mean = sum / n [b]
      .bcastScl 4 vb,          -- 16: floor [b]
      .bin .max 15 16 vb,      -- 17: safe_mean = max(mean, floor) [b]
      .bcastRow 17 db dn,      -- 18: safe_mean [b, n]
      .bin .div 12 18 mbn,     -- 19: norm = pos / safe_mean [b, n]
      .bcastScl 3 mbn,         -- 20: ridge [b, n]
      .bin .add 19 20 mbn,     -- 21: norm + ridge [b, n]
      .bcastScl 4 mbn,         -- 22: floor [b, n]
      .bin .max 21 22 mbn,     -- 23: denom = max(norm + ridge, floor) [b, n]
      .bin .div 5 23 mbn       -- 24: inv_out = 1 / denom [b, n]
    ]
    outputs := [("ema_out", 11), ("inv_out", 24)] }

/-- BO-EP Pólya-Gamma natural-precision belief update kernel (`boep_polya_apply`) on `[m, n]`
weights with column precision `prec_ema[n]`: computes `g = scale * grad`,
`msg_out = beta * msg_in + (1 - beta) * g`, `s0 = msg_out / (ridge + prec_ema[col])`,
smooth Bayesian trust-region cap `s = s0 / √(s0² / 16 + 1)`, and
`master_out = master_in * (1 - rate * decay) - rate * s`. -/
def polyaKernel (m n : Nat) : Kernel :=
  let dm := Dim.sym "m" m
  let dn := Dim.sym "n" n
  let mmn := Shape.mat dm dn
  let vn := Shape.vec dn
  { name := "polya"
    dims := [("m", m), ("n", n)]
    inputs := [
      ("master_in", mmn),
      ("msg_in", mmn),
      ("grad", mmn),
      ("prec_ema", vn),
      ("scale", .scl),
      ("beta", .scl),
      ("ridge", .scl),
      ("rate", .scl),
      ("decay", .scl)
    ]
    nodes := [
      .arg 0 mmn,              -- 0: master_in [m, n]
      .arg 1 mmn,              -- 1: msg_in [m, n]
      .arg 2 mmn,              -- 2: grad [m, n]
      .arg 3 vn,               -- 3: prec_ema [n]
      .arg 4 .scl,             -- 4: scale []
      .arg 5 .scl,             -- 5: beta []
      .arg 6 .scl,             -- 6: ridge []
      .arg 7 .scl,             -- 7: rate []
      .arg 8 .scl,             -- 8: decay []
      .lit 1 1 mmn,            -- 9: 1 [m, n]
      .lit 1 16 mmn,           -- 10: 1/16 [m, n]
      .bcastScl 4 mmn,         -- 11: scale [m, n]
      .bin .mul 11 2 mmn,      -- 12: g = scale * grad [m, n]
      .bcastScl 5 mmn,         -- 13: beta [m, n]
      .bin .sub 9 13 mmn,      -- 14: 1 - beta [m, n]
      .bin .mul 13 1 mmn,      -- 15: beta * msg_in [m, n]
      .bin .mul 14 12 mmn,     -- 16: (1 - beta) * g [m, n]
      .bin .add 15 16 mmn,     -- 17: msg_out [m, n]
      .bcastCol 3 dm dn,       -- 18: prec_ema[col] [m, n]
      .bcastScl 6 mmn,         -- 19: ridge [m, n]
      .bin .add 19 18 mmn,     -- 20: ridge + prec_ema[col] [m, n]
      .bin .div 17 20 mmn,     -- 21: s0 = msg_out / (ridge + prec_ema[col]) [m, n]
      .bin .mul 21 10 mmn,     -- 22: s0 * (1/16) [m, n]
      .bin .mul 21 22 mmn,     -- 23: s0 * (s0 * (1/16)) [m, n]
      .bin .add 23 9 mmn,      -- 24: s0 * (s0 * (1/16)) + 1 [m, n]
      .un .sqrt 24 mmn,        -- 25: sqrt(s0^2 / 16 + 1) [m, n]
      .bin .div 21 25 mmn,     -- 26: s = s0 / sqrt(s0^2 / 16 + 1) [m, n]
      .bcastScl 7 mmn,         -- 27: rate [m, n]
      .bcastScl 8 mmn,         -- 28: decay [m, n]
      .bin .mul 27 28 mmn,     -- 29: rate * decay [m, n]
      .bin .sub 9 29 mmn,      -- 30: keep = 1 - rate * decay [m, n]
      .bin .mul 0 30 mmn,      -- 31: master_in * keep [m, n]
      .bin .mul 27 26 mmn,     -- 32: rate * s [m, n]
      .bin .sub 31 32 mmn      -- 33: master_out [m, n]
    ]
    outputs := [("msg_out", 17), ("master_out", 33)] }

/-- Affine matrix combination with diagonal identity shift (`axpby`) on `[m, n]`:
computes `dst[r, c] = alpha * x[r, c] + beta * y[r, c] + diag * (if r = c then 1 else 0)`. -/
def axpbyKernel (m n : Nat) : Kernel :=
  let dm := Dim.sym "m" m
  let dn := Dim.sym "n" n
  let mmn := Shape.mat dm dn
  { name := "axpby"
    dims := [("m", m), ("n", n)]
    inputs := [
      ("x", mmn),
      ("y", mmn),
      ("alpha", .scl),
      ("beta", .scl),
      ("diag", .scl)
    ]
    nodes := [
      .arg 0 mmn,              -- 0: x [m, n]
      .arg 1 mmn,              -- 1: y [m, n]
      .arg 2 .scl,             -- 2: alpha []
      .arg 3 .scl,             -- 3: beta []
      .arg 4 .scl,             -- 4: diag []
      .bcastScl 2 mmn,         -- 5: alpha [m, n]
      .bcastScl 3 mmn,         -- 6: beta [m, n]
      .bcastScl 4 mmn,         -- 7: diag [m, n]
      .isDiag dm dn,           -- 8: I [m, n]
      .bin .mul 5 0 mmn,       -- 9: alpha * x [m, n]
      .bin .mul 6 1 mmn,       -- 10: beta * y [m, n]
      .bin .mul 7 8 mmn,       -- 11: diag * I [m, n]
      .bin .add 9 10 mmn,      -- 12: alpha * x + beta * y [m, n]
      .bin .add 12 11 mmn      -- 13: dst [m, n]
    ]
    outputs := [("dst", 13)] }

/-- Stable row-wise log-sum-exp kernel (`lse_max` + `lse_row`) on `[m, n]`:
computes `rowmax[r] = max_c x[r, c]` and
`lse[r] = rowmax[r] + log(∑_c exp(x[r, c] - rowmax[r]))`. -/
def lseKernel (m n : Nat) : Kernel :=
  let dm := Dim.sym "m" m
  let dn := Dim.sym "n" n
  let mmn := Shape.mat dm dn
  let vm := Shape.vec dm
  { name := "lse"
    dims := [("m", m), ("n", n)]
    inputs := [("x", mmn)]
    nodes := [
      .arg 0 mmn,              -- 0: x [m, n]
      .redRow .max 0 dm dn,    -- 1: rowmax [m]
      .bcastRow 1 dm dn,       -- 2: rowmax [m, n]
      .bin .sub 0 2 mmn,       -- 3: x - rowmax [m, n]
      .un .exp 3 mmn,          -- 4: exp(x - rowmax) [m, n]
      .redRow .sum 4 dm dn,    -- 5: sum_c exp(x - rowmax) [m]
      .un .log 5 vm,           -- 6: log(sum_c exp(x - rowmax)) [m]
      .bin .add 1 6 vm         -- 7: lse = rowmax + log(sum) [m]
    ]
    outputs := [("rowmax", 1), ("lse", 7)] }

/-! ### 3. Exact Mathematical Denotation over `ℝ` & AST Soundness Proofs -/

section RealSemantics

noncomputable section

def evalUn : UnOp → ℝ → ℝ
  | .neg, x => -x
  | .abs, x => |x|
  | .sqrt, x => Real.sqrt x
  | .exp, x => Real.exp x
  | .log, x => Real.log x
  | .tanh, x => Real.tanh x
  | .rsqrt, x => (Real.sqrt x)⁻¹

def evalBin : BinOp → ℝ → ℝ → ℝ
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .div, x, y => x / y
  | .max, x, y => max x y
  | .min, x, y => min x y

def rowMax (f : Nat → ℝ) (base : Nat) : Nat → ℝ
  | 0 => 0
  | 1 => f base
  | k + 2 => max (rowMax f base (k + 1)) (f (base + k + 1))

def rowMin (f : Nat → ℝ) (base : Nat) : Nat → ℝ
  | 0 => 0
  | 1 => f base
  | k + 2 => min (rowMin f base (k + 1)) (f (base + k + 1))

lemma rmax_ge (f : Nat → ℝ) (base : Nat) :
    ∀ n : Nat, ∀ j : Nat, j < n → f (base + j) ≤ rowMax f base n := by
  intro n
  induction n with
  | zero => intro j hj; omega
  | succ m ih =>
    cases m with
    | zero =>
      intro j hj
      have hj0 : j = 0 := by omega
      subst hj0
      simp [rowMax]
    | succ r =>
      intro j hj
      simp only [rowMax]
      by_cases hLast : j = r + 1
      · subst hLast; exact le_max_right _ _
      · exact (ih j (by omega)).trans (le_max_left _ _)

lemma rmin_le (f : Nat → ℝ) (base : Nat) :
    ∀ n : Nat, ∀ j : Nat, j < n → rowMin f base n ≤ f (base + j) := by
  intro n
  induction n with
  | zero => intro j hj; omega
  | succ m ih =>
    cases m with
    | zero =>
      intro j hj
      have hj0 : j = 0 := by omega
      subst hj0
      simp [rowMin]
    | succ r =>
      intro j hj
      simp only [rowMin]
      by_cases hLast : j = r + 1
      · subst hLast; exact min_le_right _ _
      · exact (min_le_left _ _).trans (ih j (by omega))

lemma rmax_le (f : Nat → ℝ) (base : Nat) (b : ℝ) :
    ∀ n : Nat, 0 < n → (∀ j : Nat, j < n → f (base + j) ≤ b) → rowMax f base n ≤ b := by
  intro n
  induction n with
  | zero => intro hn; omega
  | succ m ih =>
    cases m with
    | zero =>
      intro _ hAll
      simpa [rowMax] using hAll 0 (by omega)
    | succ r =>
      intro _ hAll
      simp only [rowMax]
      exact max_le (ih (by omega) fun j hj ↦ hAll j (by omega)) (hAll (r + 1) (by omega))

lemma le_rmin (f : Nat → ℝ) (base : Nat) (b : ℝ) :
    ∀ n : Nat, 0 < n → (∀ j : Nat, j < n → b ≤ f (base + j)) → b ≤ rowMin f base n := by
  intro n
  induction n with
  | zero => intro hn; omega
  | succ m ih =>
    cases m with
    | zero =>
      intro _ hAll
      simpa [rowMin] using hAll 0 (by omega)
    | succ r =>
      intro _ hAll
      simp only [rowMin]
      exact le_min (ih (by omega) fun j hj ↦ hAll j (by omega)) (hAll (r + 1) (by omega))

def evalNode (args : Nat → Nat → ℝ) (prev : Nat → Nat → ℝ) : Node → (Nat → ℝ)
  | .arg idx _ => args idx
  | .lit num den _ => fun _ ↦ (num : ℝ) / (den : ℝ)
  | .dimVal d _ => fun _ ↦ (d.val : ℝ)
  | .isDiag _ n => fun idx ↦ if idx / n.val = idx % n.val then 1 else 0
  | .un op x _ => fun i ↦ evalUn op (prev x i)
  | .bin op x y _ => fun i ↦ evalBin op (prev x i) (prev y i)
  | .select c t f _ => fun i ↦ if 0 < prev c i then prev t i else prev f i
  | .bcastRow x _ n => fun idx ↦ prev x (idx / n.val)
  | .bcastCol x _ n => fun idx ↦ prev x (idx % n.val)
  | .bcastScl x _ => fun _ ↦ prev x 0
  | .matmul x y _ k n => fun idx ↦
      ∑ r : Fin k.val, prev x ((idx / n.val) * k.val + r.1) * prev y (r.1 * n.val + idx % n.val)
  | .matmulT x y _ n k => fun idx ↦
      ∑ r : Fin k.val, prev x ((idx / n.val) * k.val + r.1) * prev y ((idx % n.val) * k.val + r.1)
  | .matmulTN x y m n k => fun idx ↦
      ∑ r : Fin k.val, prev x (r.1 * m.val + idx / n.val) * prev y (r.1 * n.val + idx % n.val)
  | .redRow .sum x _ n => fun row ↦ ∑ c : Fin n.val, prev x (row * n.val + c.1)
  | .redRow .max x _ n => fun row ↦ rowMax (prev x) (row * n.val) n.val
  | .redRow .min x _ n => fun row ↦ rowMin (prev x) (row * n.val) n.val

def evalNodes (args : Nat → Nat → ℝ) : List Node → Nat → Nat → ℝ
  | [], _ => fun _ ↦ 0
  | nd :: rest, id =>
      let rec go (env : List (Nat → ℝ)) : List Node → List (Nat → ℝ)
        | [] => env
        | cur :: tl =>
            let lookup : Nat → Nat → ℝ := fun idx ↦ (env[idx]?).getD (fun _ ↦ 0)
            go (env ++ [evalNode args lookup cur]) tl
      (go [] (nd :: rest))[id]?.getD (fun _ ↦ 0)

def evalReal (kern : Kernel) (args : Nat → Nat → ℝ) (outIdx : Nat) : Nat → ℝ :=
  match kern.outputs[outIdx]? with
  | some (_, id) => evalNodes args kern.nodes id
  | none => fun _ ↦ 0

/-- Branchless soft-thresholding identity: for any `eta ≥ 0`,
`max(e - eta, 0) - max(-e - eta, 0) = SecantOnline.deadZone e eta`. -/
lemma branch_dead (e eta : ℝ) (hEta : 0 ≤ eta) :
    max (e - eta) 0 - max (-e - eta) 0 =
      BauxResearch.Optimization.SecantOnline.deadZone e eta := by
  unfold BauxResearch.Optimization.SecantOnline.deadZone
  split_ifs with h1 h2
  · rw [max_eq_left (by linarith), max_eq_right (by linarith)]; ring
  · rw [max_eq_right (by linarith), max_eq_left (by linarith)]; ring
  · rw [max_eq_right (by linarith), max_eq_right (by linarith)]; ring

/-- Exact AST soundness of `kaczKernel` for any `n : Nat`. -/
theorem kacz_sound (n : Nat) (args : Nat → Nat → ℝ) (i : Nat)
    (hEta : 0 ≤ args 2 i) :
    let e := args 0 i - args 1 i
    let s := BauxResearch.Optimization.SecantOnline.deadZone e (args 2 i)
    evalReal (kaczKernel n) args 0 i = s / args 3 i ∧
    evalReal (kaczKernel n) args 1 i = max (args 4 i - s ^ 2 / args 3 i) 0 := by
  intro e s
  have hDead := branch_dead e (args 2 i) hEta
  constructor
  · simp [evalReal, kaczKernel, evalNodes, evalNodes.go, evalNode, evalBin, evalUn, e, s, ← hDead]
  · simp [evalReal, kaczKernel, evalNodes, evalNodes.go, evalNode, evalBin, evalUn, e, s,
      ← hDead, sq]

/-- Exact AST soundness of `coneKernel` for any `q : Nat` and `k > 0`. -/
theorem cone_sound (q k : Nat) (hk : 0 < k) (args : Nat → Nat → ℝ) (f : Nat → ℝ) (row : Nat)
    (hCert : ∀ j : Nat, j < k →
      |f row - (args 0 (row * k + j) + args 1 row - args 2 (row * k + j))| ≤
        args 4 (row * k + j) * args 3 (row * k + j) + args 5 (row * k + j)) :
    evalReal (coneKernel q k) args 0 row ≤ f row ∧
    f row ≤ evalReal (coneKernel q k) args 1 row := by
  have hDiv : ∀ j : Nat, j < k → (row * k + j) / k = row := fun j hj ↦ by
    rw [Nat.mul_comm, Nat.mul_add_div hk, Nat.div_eq_of_lt hj, add_zero]
  constructor
  · simp only [evalReal, coneKernel, evalNodes, evalNodes.go, evalNode, evalBin, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append]
    refine rmax_le _ (row * k) (f row) k hk fun j hj ↦ ?_
    have hB := (abs_le.mp (hCert j hj)).1
    rw [hDiv j hj]
    linarith
  · simp only [evalReal, coneKernel, evalNodes, evalNodes.go, evalNode, evalBin, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append]
    refine le_rmin _ (row * k) (f row) k hk fun j hj ↦ ?_
    have hB := (abs_le.mp (hCert j hj)).2
    rw [hDiv j hj]
    linarith

/-- Exact AST soundness of `kronKernel` for any `d o t : Nat`. -/
theorem kron_sound (d o t : Nat) (args : Nat → Nat → ℝ) (idx : Nat) :
    evalReal (kronKernel d o t) args 0 idx =
      args 4 0 * args 0 idx +
        (∑ r : Fin t, args 1 ((idx / d) * t + r.1) * args 1 ((idx % d) * t + r.1)) +
        args 5 0 * args 3 idx ∧
    evalReal (kronKernel d o t) args 1 idx =
      ∑ r : Fin t, args 2 ((idx / d) * t + r.1) * args 1 ((idx % d) * t + r.1) := by
  constructor <;>
    (simp [evalReal, kronKernel, evalNodes, evalNodes.go, evalNode, evalBin, Dim.val]; rfl)

/-- Exact AST soundness of `precemaKernel` (`boep_prec_ema`, `boep_msg_ema`) for any `n : Nat`. -/
theorem precema_sound (n : Nat) (args : Nat → Nat → ℝ) (i : Nat) :
    evalReal (precemaKernel n) args 0 i =
      args 2 0 * args 1 i + (1 - args 2 0) * args 0 i := by
  simp [evalReal, precemaKernel, evalNodes, evalNodes.go, evalNode, evalBin]

/-- Convex non-negativity preservation of `precemaKernel` for `0 ≤ beta ≤ 1`. -/
lemma precema_nonneg (n : Nat) (args : Nat → Nat → ℝ) (i : Nat)
    (hB0 : 0 ≤ args 2 0) (hB1 : args 2 0 ≤ 1)
    (hBatch : 0 ≤ args 0 i) (hPrev : 0 ≤ args 1 i) :
    0 ≤ evalReal (precemaKernel n) args 0 i := by
  rw [precema_sound]
  nlinarith

/-- Exact AST soundness of `diaginvKernel` (`boep_diag_inv`) for any `b n : Nat`. -/
theorem diaginv_sound (b n : Nat) (args : Nat → Nat → ℝ) (idx : Nat) :
    let ema := fun j ↦ args 2 0 * args 1 j + (1 - args 2 0) * args 0 j
    let pos := fun j ↦ max (ema j) 0
    let mean := (∑ c : Fin n, pos ((idx / n) * n + c.1)) / (n : ℝ)
    let norm := pos idx / max mean (args 4 0)
    evalReal (diaginvKernel b n) args 0 idx = ema idx ∧
    evalReal (diaginvKernel b n) args 1 idx = 1 / max (norm + args 3 0) (args 4 0) := by
  intro ema pos mean norm
  constructor
  · simp only [evalReal, diaginvKernel, evalNodes, evalNodes.go, evalNode, evalBin, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append, Int.cast_one, Nat.cast_one, div_one, ema]
  · simp only [evalReal, diaginvKernel, evalNodes, evalNodes.go, evalNode, evalBin, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append, Int.cast_one, Int.cast_zero, Nat.cast_one, div_one,
      ema, pos, mean, norm]
    rfl

/-- Positivity and ridge/floor upper bounds of `diaginvKernel` whenever `0 < floor`. -/
theorem diaginv_bounds (b n : Nat) (args : Nat → Nat → ℝ) (idx : Nat)
    (hFloor : 0 < args 4 0) :
    0 < evalReal (diaginvKernel b n) args 1 idx ∧
    evalReal (diaginvKernel b n) args 1 idx ≤ 1 / args 4 0 ∧
    (0 < args 3 0 → evalReal (diaginvKernel b n) args 1 idx ≤ 1 / args 3 0) := by
  have hS := (diaginv_sound b n args idx).2
  rw [hS]
  have hDenPos : 0 < max (max (args 2 0 * args 1 idx + (1 - args 2 0) * args 0 idx) 0 /
      max ((∑ c : Fin n, max (args 2 0 * args 1 ((idx / n) * n + c.1) +
        (1 - args 2 0) * args 0 ((idx / n) * n + c.1)) 0) / (n : ℝ)) (args 4 0) +
      args 3 0) (args 4 0) := lt_of_lt_of_le hFloor (le_max_right _ _)
  refine ⟨div_pos one_pos hDenPos,
    one_div_le_one_div_of_le hFloor (le_max_right _ _), fun hRidge ↦ ?_⟩
  have hNorm : 0 ≤ max (args 2 0 * args 1 idx + (1 - args 2 0) * args 0 idx) 0 /
      max ((∑ c : Fin n, max (args 2 0 * args 1 ((idx / n) * n + c.1) +
        (1 - args 2 0) * args 0 ((idx / n) * n + c.1)) 0) / (n : ℝ)) (args 4 0) :=
    div_nonneg (le_max_right _ _) (le_trans hFloor.le (le_max_right _ _))
  exact one_div_le_one_div_of_le hRidge (le_trans (by linarith) (le_max_left _ _))

/-- Trace-normalization identity of `diaginvKernel`: each active slice (`mean ≥ floor > 0`)
has exact unit mean normalized diagonal precision. -/
theorem diaginv_trace (n : Nat) (hn : 0 < n) (args : Nat → Nat → ℝ) (r : Nat)
    (hFloor : 0 < args 4 0)
    (hActive : args 4 0 ≤ (∑ c : Fin n,
      max (args 2 0 * args 1 (r * n + c.1) + (1 - args 2 0) * args 0 (r * n + c.1)) 0) /
        (n : ℝ)) :
    let ema := fun j ↦ args 2 0 * args 1 j + (1 - args 2 0) * args 0 j
    let pos := fun j ↦ max (ema j) 0
    let mean := (∑ c : Fin n, pos (r * n + c.1)) / (n : ℝ)
    (∑ c : Fin n, pos (r * n + c.1) / max mean (args 4 0)) / (n : ℝ) = 1 := by
  intro ema pos mean
  have hMeanPos : 0 < mean := lt_of_lt_of_le hFloor hActive
  have hMax : max mean (args 4 0) = mean := max_eq_left hActive
  have hN : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  rw [hMax, ← Finset.sum_div, div_right_comm, show (∑ c : Fin n, pos (r * n + c.1)) / (n : ℝ) =
    mean from rfl, div_self (ne_of_gt hMeanPos)]

/-- Exact AST soundness of `polyaKernel` (`boep_polya_apply`) for any `m n : Nat`. -/
theorem polya_sound (m n : Nat) (args : Nat → Nat → ℝ) (idx : Nat) :
    let g := args 4 0 * args 2 idx
    let msg := args 5 0 * args 1 idx + (1 - args 5 0) * g
    let s0 := msg / (args 6 0 + args 3 (idx % n))
    let s := s0 / Real.sqrt (s0 * (s0 * (1 / 16)) + 1)
    evalReal (polyaKernel m n) args 0 idx = msg ∧
    evalReal (polyaKernel m n) args 1 idx =
      args 0 idx * (1 - args 7 0 * args 8 0) - args 7 0 * s := by
  intro g msg s0 s
  constructor
  · simp only [evalReal, polyaKernel, evalNodes, evalNodes.go, evalNode, evalBin, evalUn, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append, Int.cast_one, Nat.cast_one, div_one, g, msg]
  · simp only [evalReal, polyaKernel, evalNodes, evalNodes.go, evalNode, evalBin, evalUn, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append, Int.cast_one, Nat.cast_one, div_one, g, msg, s0, s]
    norm_num

/-- Smooth Bayesian trust-region cap of `polyaKernel`: for every `rate > 0` and unbounded
gradient, the weight step stays strictly within `4 * rate` of decayed `master_in`. -/
theorem polya_cap (m n : Nat) (args : Nat → Nat → ℝ) (idx : Nat)
    (hRate : 0 < args 7 0) :
    |evalReal (polyaKernel m n) args 1 idx -
        args 0 idx * (1 - args 7 0 * args 8 0)| < 4 * args 7 0 := by
  rw [(polya_sound m n args idx).2]
  set g := args 4 0 * args 2 idx
  set msg := args 5 0 * args 1 idx + (1 - args 5 0) * g
  set s0 := msg / (args 6 0 + args 3 (idx % n))
  set u := s0 * (s0 * (1 / 16)) + 1
  have hu : 0 < u := by
    have hsq : 0 ≤ s0 * s0 := mul_self_nonneg s0
    dsimp only [u]; linarith
  have hrt : 0 < Real.sqrt u := Real.sqrt_pos.mpr hu
  have hcap : |s0 / Real.sqrt u| < 4 := by
    rw [abs_div, abs_of_pos hrt, div_lt_iff₀ hrt]
    have hsqLt : |s0| ^ 2 < (4 * Real.sqrt u) ^ 2 := by
      rw [sq_abs, mul_pow, Real.sq_sqrt hu.le]
      dsimp only [u]; linarith
    nlinarith [abs_nonneg s0, hrt]
  have hDiff : args 0 idx * (1 - args 7 0 * args 8 0) - args 7 0 * (s0 / Real.sqrt u) -
      args 0 idx * (1 - args 7 0 * args 8 0) = -(args 7 0 * (s0 / Real.sqrt u)) := by ring
  rw [hDiff, abs_neg, abs_mul, abs_of_pos hRate]
  nlinarith

/-- Exact AST soundness of `axpbyKernel` for any `m n : Nat`. -/
theorem axpby_sound (m n : Nat) (args : Nat → Nat → ℝ) (idx : Nat) :
    evalReal (axpbyKernel m n) args 0 idx =
      args 2 0 * args 0 idx + args 3 0 * args 1 idx +
        args 4 0 * (if idx / n = idx % n then 1 else 0) := by
  simp only [evalReal, axpbyKernel, evalNodes, evalNodes.go, evalNode, evalBin, Dim.val,
    List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
    List.cons_append]
  split_ifs with h <;> simp [h]

/-- Exact AST soundness of `lseKernel` for any `m : Nat` and `n > 0`, including
shift-invariance: `lse[row] = log(∑_c exp(x[row, c]))`. -/
theorem lse_sound (m n : Nat) (hn : 0 < n) (args : Nat → Nat → ℝ) (row : Nat) :
    let hi := rowMax (args 0) (row * n) n
    evalReal (lseKernel m n) args 0 row = hi ∧
    evalReal (lseKernel m n) args 1 row =
      hi + Real.log (∑ c : Fin n, Real.exp (args 0 (row * n + c.1) - hi)) ∧
    evalReal (lseKernel m n) args 1 row =
      Real.log (∑ c : Fin n, Real.exp (args 0 (row * n + c.1))) := by
  intro hi
  have hDiv : ∀ c : Fin n, (row * n + c.1) / n = row := fun c ↦ by
    rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt c.2, add_zero]
  have hOut0 : evalReal (lseKernel m n) args 0 row = hi := by
    simp [evalReal, lseKernel, evalNodes, evalNodes.go, evalNode, Dim.val, hi]
  have hOut1 : evalReal (lseKernel m n) args 1 row =
      hi + Real.log (∑ c : Fin n, Real.exp (args 0 (row * n + c.1) - hi)) := by
    simp only [evalReal, lseKernel, evalNodes, evalNodes.go, evalNode, evalBin, evalUn, Dim.val,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, List.nil_append,
      List.cons_append, hi]
    congr 2
    refine Finset.sum_congr rfl fun c _ ↦ ?_
    rw [hDiv c]
  refine ⟨hOut0, hOut1, ?_⟩
  rw [hOut1]
  have hSumPos : 0 < ∑ c : Fin n, Real.exp (args 0 (row * n + c.1) - hi) := by
    have h0 : (⟨0, hn⟩ : Fin n) ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ _
    exact lt_of_lt_of_le (Real.exp_pos _)
      (Finset.single_le_sum (fun c _ ↦ (Real.exp_pos _).le) h0)
  calc
    hi + Real.log (∑ c : Fin n, Real.exp (args 0 (row * n + c.1) - hi))
      = Real.log (Real.exp hi) +
          Real.log (∑ c : Fin n, Real.exp (args 0 (row * n + c.1) - hi)) := by
            rw [Real.log_exp]
    _ = Real.log (Real.exp hi * ∑ c : Fin n, Real.exp (args 0 (row * n + c.1) - hi)) :=
          (Real.log_mul (ne_of_gt (Real.exp_pos hi)) (ne_of_gt hSumPos)).symm
    _ = Real.log (∑ c : Fin n, Real.exp (args 0 (row * n + c.1))) := by
          rw [Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun c _ ↦ ?_
          rw [← Real.exp_add, add_sub_cancel]

/-- Static shape/DAG well-typedness of all concrete optimization and BO-EP belief kernels. -/
theorem kernels_valid :
    (kaczKernel 4).wellTyped = true ∧
    (coneKernel 3 4).wellTyped = true ∧
    (kronKernel 4 3 5).wellTyped = true ∧
    (precemaKernel 4).wellTyped = true ∧
    (diaginvKernel 2 4).wellTyped = true ∧
    (polyaKernel 3 4).wellTyped = true ∧
    (axpbyKernel 3 4).wellTyped = true ∧
    (lseKernel 3 4).wellTyped = true := by
  decide

end

end RealSemantics

/-! ### 4. Computable IEEE-754 Float Evaluator Inside Lean 4 -/

def floatUn : UnOp → Float → Float
  | .neg, x => -x
  | .abs, x => Float.abs x
  | .sqrt, x => Float.sqrt x
  | .exp, x => Float.exp x
  | .log, x => Float.log x
  | .tanh, x => Float.tanh x
  | .rsqrt, x => 1.0 / Float.sqrt x

def floatBin : BinOp → Float → Float → Float
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .div, x, y => x / y
  | .max, x, y => if x > y then x else y
  | .min, x, y => if x < y then x else y

def evalFnode (args : Array (Array Float)) (env : Array (Array Float)) : Node → Array Float
  | .arg idx _ => args.getD idx #[]
  | .lit num den sh =>
      let v : Float := Float.ofInt num / Float.ofNat den
      Array.replicate sh.elems v
  | .dimVal d sh =>
      Array.replicate sh.elems (Float.ofNat d.val)
  | .isDiag m n =>
      let nv := n.val
      Array.ofFn fun (idx : Fin (m.val * nv)) ↦
        if idx.1 / nv == idx.1 % nv then 1.0 else 0.0
  | .un op x sh =>
      let a := env.getD x #[]
      Array.ofFn fun (i : Fin sh.elems) ↦ floatUn op (a.getD i.1 0.0)
  | .bin op x y sh =>
      let a := env.getD x #[]
      let b := env.getD y #[]
      Array.ofFn fun (i : Fin sh.elems) ↦ floatBin op (a.getD i.1 0.0) (b.getD i.1 0.0)
  | .select c t f sh =>
      let cond := env.getD c #[]
      let tv := env.getD t #[]
      let fv := env.getD f #[]
      Array.ofFn fun (i : Fin sh.elems) ↦
        if cond.getD i.1 0.0 > 0.0 then tv.getD i.1 0.0 else fv.getD i.1 0.0
  | .bcastRow x m n =>
      let a := env.getD x #[]
      Array.ofFn fun (i : Fin (m.val * n.val)) ↦ a.getD (i.1 / n.val) 0.0
  | .bcastCol x m n =>
      let a := env.getD x #[]
      Array.ofFn fun (i : Fin (m.val * n.val)) ↦ a.getD (i.1 % n.val) 0.0
  | .bcastScl x sh =>
      let v := (env.getD x #[]).getD 0 0.0
      Array.replicate sh.elems v
  | .matmul x y m k n =>
      let a := env.getD x #[]
      let b := env.getD y #[]
      let kv := k.val
      let nv := n.val
      Array.ofFn fun (idx : Fin (m.val * nv)) ↦
        let r := idx.1 / nv
        let c := idx.1 % nv
        (List.range kv).foldl
          (fun acc j ↦ acc + a.getD (r * kv + j) 0.0 * b.getD (j * nv + c) 0.0) 0.0
  | .matmulT x y m n k =>
      let a := env.getD x #[]
      let b := env.getD y #[]
      let kv := k.val
      let nv := n.val
      Array.ofFn fun (idx : Fin (m.val * nv)) ↦
        let r := idx.1 / nv
        let c := idx.1 % nv
        (List.range kv).foldl
          (fun acc j ↦ acc + a.getD (r * kv + j) 0.0 * b.getD (c * kv + j) 0.0) 0.0
  | .matmulTN x y m n k =>
      let a := env.getD x #[]
      let b := env.getD y #[]
      let mv := m.val
      let kv := k.val
      let nv := n.val
      Array.ofFn fun (idx : Fin (mv * nv)) ↦
        let r := idx.1 / nv
        let c := idx.1 % nv
        (List.range kv).foldl
          (fun acc j ↦ acc + a.getD (j * mv + r) 0.0 * b.getD (j * nv + c) 0.0) 0.0
  | .redRow op x m n =>
      let a := env.getD x #[]
      let nv := n.val
      Array.ofFn fun (r : Fin m.val) ↦
        match op with
        | .sum =>
            (List.range nv).foldl (fun acc c ↦ acc + a.getD (r.1 * nv + c) 0.0) 0.0
        | .max =>
            let init := a.getD (r.1 * nv) (-3.40282347e+38)
            (List.range nv).foldl (fun acc c ↦
              let v := a.getD (r.1 * nv + c) init
              if v > acc then v else acc) init
        | .min =>
            let init := a.getD (r.1 * nv) 3.40282347e+38
            (List.range nv).foldl (fun acc c ↦
              let v := a.getD (r.1 * nv + c) init
              if v < acc then v else acc) init

def evalFloat (kern : Kernel) (args : Array (Array Float)) : Array (Array Float) :=
  let env := kern.nodes.foldl (fun acc nd ↦ acc.push (evalFnode args acc nd)) #[]
  (kern.outputs.map fun (_, id) ↦ env.getD id #[]).toArray

/-! ### 5. StableHLO MLIR Emitter (IREE CPU/Metal & BAUX TVM GPU) -/

def fmtRat (num : Int) (den : Nat) : String :=
  if den == 1 then s!"{num}.0"
  else toString (Float.ofInt num / Float.ofNat den)

def hloUn : UnOp → String
  | .neg => "stablehlo.negate"
  | .abs => "stablehlo.abs"
  | .sqrt => "stablehlo.sqrt"
  | .exp => "stablehlo.exponential"
  | .log => "stablehlo.log"
  | .tanh => "stablehlo.tanh"
  | .rsqrt => "stablehlo.rsqrt"

def hloBin : BinOp → String
  | .add => "stablehlo.add"
  | .sub => "stablehlo.subtract"
  | .mul => "stablehlo.multiply"
  | .div => "stablehlo.divide"
  | .max => "stablehlo.maximum"
  | .min => "stablehlo.minimum"

def hloRed : RedOp → String
  | .sum => "stablehlo.add"
  | .max => "stablehlo.maximum"
  | .min => "stablehlo.minimum"

def hloInit : RedOp → String
  | .sum => "0.0"
  | .max => "0xFF800000"
  | .min => "0x7F800000"

def hloRef (nodes : List Node) (id : Nat) : String :=
  match nodes[id]? with
  | some (.arg idx _) => s!"%arg{idx}"
  | _ => s!"%v{id}"

def hloNode (nodes : List Node) (pos : Nat) : Node → List String
  | .arg _ _ => []
  | .lit num den sh =>
      [s!"    %v{pos} = stablehlo.constant dense<{fmtRat num den}> : {sh.hloType}"]
  | .dimVal d sh =>
      [s!"    %v{pos} = stablehlo.constant dense<{d.val}.0> : {sh.hloType}"]
  | .isDiag m n =>
      let i32Ty := s!"tensor<{m.val}x{n.val}xi32>"
      let i1Ty := s!"tensor<{m.val}x{n.val}xi1>"
      let f32Ty := s!"tensor<{m.val}x{n.val}xf32>"
      [s!"    %r{pos} = stablehlo.iota dim = 0 : {i32Ty}",
       s!"    %c{pos} = stablehlo.iota dim = 1 : {i32Ty}",
       s!"    %eq{pos} = stablehlo.compare EQ, %r{pos}, %c{pos} : ({i32Ty}, {i32Ty}) -> {i1Ty}",
       s!"    %v{pos} = stablehlo.convert %eq{pos} : ({i1Ty}) -> {f32Ty}"]
  | .un op x sh =>
      [s!"    %v{pos} = {hloUn op} {hloRef nodes x} : {sh.hloType}"]
  | .bin op x y sh =>
      [s!"    %v{pos} = {hloBin op} {hloRef nodes x}, {hloRef nodes y} : {sh.hloType}"]
  | .select c t f sh =>
      let i1Ty := match sh with
        | .scl => "tensor<i1>"
        | .vec n => s!"tensor<{n.val}xi1>"
        | .mat m n => s!"tensor<{m.val}x{n.val}xi1>"
      [s!"    %z{pos} = stablehlo.constant dense<0.0> : {sh.hloType}",
       s!"    %p{pos} = stablehlo.compare GT, {hloRef nodes c}, %z{pos} : ({sh.hloType}, {sh.hloType}) -> {i1Ty}",
       s!"    %v{pos} = stablehlo.select %p{pos}, {hloRef nodes t}, {hloRef nodes f} : {i1Ty}, {sh.hloType}"]
  | .bcastRow x m n =>
      [s!"    %v{pos} = stablehlo.broadcast_in_dim {hloRef nodes x}, dims = [0] " ++
        s!": (tensor<{m.val}xf32>) -> tensor<{m.val}x{n.val}xf32>"]
  | .bcastCol x m n =>
      [s!"    %v{pos} = stablehlo.broadcast_in_dim {hloRef nodes x}, dims = [1] " ++
        s!": (tensor<{n.val}xf32>) -> tensor<{m.val}x{n.val}xf32>"]
  | .bcastScl x sh =>
      [s!"    %v{pos} = stablehlo.broadcast_in_dim {hloRef nodes x}, dims = [] " ++
        s!": (tensor<f32>) -> {sh.hloType}"]
  | .matmul x y m k n =>
      [s!"    %v{pos} = stablehlo.dot_general {hloRef nodes x}, {hloRef nodes y}, " ++
        s!"contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : " ++
        s!"(tensor<{m.val}x{k.val}xf32>, tensor<{k.val}x{n.val}xf32>) -> " ++
        s!"tensor<{m.val}x{n.val}xf32>"]
  | .matmulT x y m n k =>
      [s!"    %v{pos} = stablehlo.dot_general {hloRef nodes x}, {hloRef nodes y}, " ++
        s!"contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : " ++
        s!"(tensor<{m.val}x{k.val}xf32>, tensor<{n.val}x{k.val}xf32>) -> " ++
        s!"tensor<{m.val}x{n.val}xf32>"]
  | .matmulTN x y m n k =>
      [s!"    %v{pos} = stablehlo.dot_general {hloRef nodes x}, {hloRef nodes y}, " ++
        s!"contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : " ++
        s!"(tensor<{k.val}x{m.val}xf32>, tensor<{k.val}x{n.val}xf32>) -> " ++
        s!"tensor<{m.val}x{n.val}xf32>"]
  | .redRow op x m n =>
      [s!"    %init{pos} = stablehlo.constant dense<{hloInit op}> : tensor<f32>",
       s!"    %v{pos} = stablehlo.reduce({hloRef nodes x} init: %init{pos}) " ++
        s!"applies {hloRed op} across dimensions = [1] : " ++
        s!"(tensor<{m.val}x{n.val}xf32>, tensor<f32>) -> tensor<{m.val}xf32>"]

def emitHlo (kern : Kernel) : String :=
  let argSig := String.intercalate ", "
    ((List.range kern.inputs.length).map fun i ↦
      match kern.inputs[i]? with
      | some (_, sh) => s!"%arg{i}: {sh.hloType}"
      | none => "")
  let outTypes := kern.outputs.map fun (_, id) ↦
    match kern.nodes[id]? with
    | some nd => nd.shape.hloType
    | none => "tensor<f32>"
  let retSig :=
    if outTypes.length == 1 then outTypes.headD "tensor<f32>"
    else s!"({String.intercalate ", " outTypes})"
  let body := (List.range kern.nodes.length).flatMap fun pos ↦
    match kern.nodes[pos]? with
    | some nd => hloNode kern.nodes pos nd
    | none => []
  let retVals := String.intercalate ", " (kern.outputs.map fun (_, id) ↦ hloRef kern.nodes id)
  let retLine := s!"    return {retVals} : {String.intercalate ", " outTypes}"
  let lines :=
    [s!"module @{kern.name} \{",
     s!"  func.func public @main({argSig}) -> {retSig} \{"] ++
    body ++ [retLine, "  }", "}"]
  String.intercalate "\n" lines

/-! ### 6. Runtime-Shaped Zero-Alloc `#![no_std]` Rust Slice Emitter -/

def rustRef (kern : Kernel) (id : Nat) : String :=
  match kern.nodes[id]? with
  | some (.arg idx _) =>
      match kern.inputs[idx]? with
      | some (nm, _) => nm
      | none => s!"arg{idx}"
  | _ => s!"v{id}"

def rustUn (op : UnOp) (arg : String) : String :=
  match op with
  | .neg => s!"-{arg}"
  | .abs => s!"<f32 as Real>::abs({arg})"
  | .sqrt => s!"<f32 as Real>::sqrt({arg})"
  | .exp => s!"<f32 as Real>::exp({arg})"
  | .log => s!"<f32 as Real>::ln({arg})"
  | .tanh =>
      s!"\{ let x = {arg}; let t = <f32 as Real>::exp(-2.0_f32 * <f32 as Real>::abs(x)); " ++
        "let y = (1.0_f32 - t) / (1.0_f32 + t); if x < 0.0_f32 { -y } else { y } }"
  | .rsqrt => s!"(1.0_f32 / <f32 as Real>::sqrt({arg}))"

def rustBin (op : BinOp) (lhs rhs : String) : String :=
  match op with
  | .add => s!"{lhs} + {rhs}"
  | .sub => s!"{lhs} - {rhs}"
  | .mul => s!"{lhs} * {rhs}"
  | .div => s!"{lhs} / {rhs}"
  | .max => s!"if {lhs} > {rhs} \{ {lhs} } else \{ {rhs} }"
  | .min => s!"if {lhs} < {rhs} \{ {lhs} } else \{ {rhs} }"

def rustNode (kern : Kernel) (pos : Nat) : Node → List String
  | .arg _ _ => []
  | .lit num den sh =>
      let len := sh.rustLen
      [s!"    let v{pos} = split_buf(&mut rem, {len});",
       s!"    for slot in v{pos}.iter_mut() \{ *slot = {fmtRat num den}_f32; }"]
  | .dimVal d sh =>
      let len := sh.rustLen
      [s!"    let v{pos} = split_buf(&mut rem, {len});",
       s!"    for slot in v{pos}.iter_mut() \{ *slot = <f32 as Real>::from_idx({d.rust}); }"]
  | .isDiag m n =>
      let ms := m.rust
      let ns := n.rust
      [s!"    let v{pos} = split_buf(&mut rem, ({ms} * {ns}));",
       s!"    for r in 0..{ms} \{ for c in 0..{ns} \{ v{pos}[r * {ns} + c] = if r == c \{ 1.0_f32 } else \{ 0.0_f32 }; } }"]
  | .un op x sh =>
      let rx := rustRef kern x
      let len := sh.rustLen
      [s!"    let v{pos} = split_buf(&mut rem, {len});",
       s!"    for i in 0..{len} \{ v{pos}[i] = {rustUn op s!"{rx}[i]"}; }"]
  | .bin op x y sh =>
      let rx := rustRef kern x
      let ry := rustRef kern y
      let len := sh.rustLen
      [s!"    let v{pos} = split_buf(&mut rem, {len});",
       s!"    for i in 0..{len} \{ v{pos}[i] = {rustBin op s!"{rx}[i]" s!"{ry}[i]"}; }"]
  | .select c t f sh =>
      let rc := rustRef kern c
      let rt := rustRef kern t
      let rf := rustRef kern f
      let len := sh.rustLen
      [s!"    let v{pos} = split_buf(&mut rem, {len});",
       s!"    for i in 0..{len} \{ v{pos}[i] = if {rc}[i] > 0.0_f32 \{ {rt}[i] } else \{ {rf}[i] }; }"]
  | .bcastRow x m n =>
      let rx := rustRef kern x
      let ms := m.rust
      let ns := n.rust
      [s!"    let v{pos} = split_buf(&mut rem, ({ms} * {ns}));",
       s!"    for r in 0..{ms} \{ for c in 0..{ns} \{ v{pos}[r * {ns} + c] = {rx}[r]; } }"]
  | .bcastCol x m n =>
      let rx := rustRef kern x
      let ms := m.rust
      let ns := n.rust
      [s!"    let v{pos} = split_buf(&mut rem, ({ms} * {ns}));",
       s!"    for r in 0..{ms} \{ for c in 0..{ns} \{ v{pos}[r * {ns} + c] = {rx}[c]; } }"]
  | .bcastScl x sh =>
      let rx := rustRef kern x
      let len := sh.rustLen
      [s!"    let v{pos} = split_buf(&mut rem, {len});",
       s!"    for slot in v{pos}.iter_mut() \{ *slot = {rx}[0]; }"]
  | .matmul x y m k n =>
      let rx := rustRef kern x
      let ry := rustRef kern y
      let ms := m.rust
      let ks := k.rust
      let ns := n.rust
      [s!"    let v{pos} = split_buf(&mut rem, ({ms} * {ns}));",
       s!"    for r in 0..{ms} \{",
       s!"        for c in 0..{ns} \{",
       s!"            let mut acc = 0.0_f32;",
       s!"            for j in 0..{ks} \{ acc += {rx}[r * {ks} + j] * {ry}[j * {ns} + c]; }",
       s!"            v{pos}[r * {ns} + c] = acc;",
       s!"        }",
       s!"    }"]
  | .matmulT x y m n k =>
      let rx := rustRef kern x
      let ry := rustRef kern y
      let ms := m.rust
      let ns := n.rust
      let ks := k.rust
      [s!"    let v{pos} = split_buf(&mut rem, ({ms} * {ns}));",
       s!"    for r in 0..{ms} \{",
       s!"        for c in 0..{ns} \{",
       s!"            let mut acc = 0.0_f32;",
       s!"            for j in 0..{ks} \{ acc += {rx}[r * {ks} + j] * {ry}[c * {ks} + j]; }",
       s!"            v{pos}[r * {ns} + c] = acc;",
       s!"        }",
       s!"    }"]
  | .matmulTN x y m n k =>
      let rx := rustRef kern x
      let ry := rustRef kern y
      let ms := m.rust
      let ns := n.rust
      let ks := k.rust
      [s!"    let v{pos} = split_buf(&mut rem, ({ms} * {ns}));",
       s!"    for r in 0..{ms} \{",
       s!"        for c in 0..{ns} \{",
       s!"            let mut acc = 0.0_f32;",
       s!"            for j in 0..{ks} \{ acc += {rx}[j * {ms} + r] * {ry}[j * {ns} + c]; }",
       s!"            v{pos}[r * {ns} + c] = acc;",
       s!"        }",
       s!"    }"]
  | .redRow op x m n =>
      let rx := rustRef kern x
      let ms := m.rust
      let ns := n.rust
      let loopLine := match op with
        | .sum =>
            s!"        let mut acc = 0.0_f32; for c in 0..{ns} \{ acc += {rx}[r * {ns} + c]; }"
        | .max =>
            s!"        let mut acc = {rx}[r * {ns}];\n" ++
            s!"        for c in 1..{ns} \{ let v = {rx}[r * {ns} + c]; if v > acc \{ acc = v; } }"
        | .min =>
            s!"        let mut acc = {rx}[r * {ns}];\n" ++
            s!"        for c in 1..{ns} \{ let v = {rx}[r * {ns} + c]; if v < acc \{ acc = v; } }"
      [s!"    let v{pos} = split_buf(&mut rem, {ms});",
       s!"    for r in 0..{ms} \{",
       loopLine,
       s!"        v{pos}[r] = acc;",
       s!"    }"]

def emitRust (kern : Kernel) : String :=
  let upName := kern.name.toUpper
  let dimParams := kern.dims.map fun (nm, _) ↦ s!"{nm}: usize"
  let dimArgs := String.intercalate ", " (kern.dims.map fun (nm, _) ↦ nm)
  let inParams := kern.inputs.map fun (nm, _) ↦ s!"{nm}: &[f32]"
  let outParams := kern.outputs.map fun (nm, _) ↦ s!"{nm}: &mut [f32]"
  let allParams := String.intercalate ", "
    (dimParams ++ inParams ++ outParams ++ ["scratch: &mut [f32]"])
  let inChecks := kern.inputs.map fun (nm, sh) ↦
    s!"{nm}.len() >= {sh.rustLen}"
  let outChecks := kern.outputs.map fun (nm, id) ↦
    let sz := ((kern.nodes[id]?).map Node.shape).map Shape.rustLen |>.getD "1"
    s!"{nm}.len() >= {sz}"
  let scratchCheck := s!"scratch.len() >= {kern.name}_scratch({dimArgs})"
  let allCheck := s!"    assert!({String.intercalate " && " (inChecks ++ outChecks ++ [scratchCheck])});"
  let body := (List.range kern.nodes.length).flatMap fun pos ↦
    match kern.nodes[pos]? with
    | some nd => rustNode kern pos nd
    | none => []
  let copies := kern.outputs.map fun (nm, id) ↦
    let sz := ((kern.nodes[id]?).map Node.shape).map Shape.rustLen |>.getD "1"
    s!"    {nm}[..{sz}].copy_from_slice(&{rustRef kern id}[..{sz}]);"
  let lines :=
    [s!"pub const {upName}_SCRATCH: usize = {kern.scratchLen};",
     s!"pub const {upName}_HLO: &str = r#\"{emitHlo kern}\"#;",
     "",
     s!"#[allow(unused_variables)]",
     s!"pub fn {kern.name}_scratch({String.intercalate ", " dimParams}) -> usize \{",
     s!"    {kern.scratchExpr}",
     "}",
     "",
     s!"#[allow(unused_variables)]",
     s!"pub fn {kern.name}({allParams}) \{",
     allCheck,
     "    let mut rem = scratch;"] ++
    body ++ copies ++ ["}"]
  String.intercalate "\n" lines

/-! ### 7. Bridge-2: UOp-Tier `Expr` / `Pattern::Map` Denotation over `ℝ`

Mirrors Rust `ir::uop::Expr` (lines 434-475) and the `Pattern::Map` arm of
`ir::cpu::eval_kernel`: stores to `[rows, cols]` buffers land at flat index
`row * cols + col`; all store RHSs are evaluated on the pre-state buffers
(snapshot form of the per-element `pend` simultaneous stores, with
`red = acc = 0` as in the CPU `Map` arm), then applied. Duplicate store
destinations are rejected by Rust `validate()`; here the first matching
store wins denotationally. Buffers are flat (`Nat → Nat → ℝ`, buffer then
flat index), matching the `args` convention of `evalReal` above. -/

/-- Unary ops of Rust `ir::uop::UnOp`, including the `ToF32`/`ToF16` casts. -/
inductive UopUn where
  | neg | abs | sqrt | rsqrt | exp | log | tanh | toF32 | toF16
  deriving DecidableEq, Repr

/-- Real denotation of `UopUn`; casts are identity over `ℝ` (as in `cpu.rs`). -/
noncomputable def evalUun : UopUn → ℝ → ℝ
  | .neg, x => evalUn .neg x
  | .abs, x => evalUn .abs x
  | .sqrt, x => evalUn .sqrt x
  | .rsqrt, x => evalUn .rsqrt x
  | .exp, x => evalUn .exp x
  | .log, x => evalUn .log x
  | .tanh, x => evalUn .tanh x
  | .toF32, x => x
  | .toF16, x => x

/-- Symbolic/literal dimension resolution, mirroring Rust `Dim::resolve`;
the value carried by Lean `Dim.sym` is the fallback when unbound. -/
def dimResolve (dims : List (String × Nat)) : Dim → Nat
  | .lit n => n
  | .sym nm v => (dims.lookup nm).getD v

/-- Lean mirror of Rust `ir::uop::Expr` (constructors one-to-one, camelCase).
`constF32` stores the exact real widening of the `f32` literal; `constU32`
stores the `u32` value as a `Nat`. -/
inductive UopExpr where
  | bufElem (i : Nat)
  | bufRowCol (i : Nat)
  | load (i : Nat) (idx : UopExpr)
  | param (i : Nat)
  | dim (d : Dim)
  | redVal
  | acc
  | constF32 (v : ℝ)
  | constU32 (v : Nat)
  | idx
  | row
  | col
  | isDiag
  | un (op : UopUn) (x : UopExpr)
  | bin (op : BinOp) (a b : UopExpr)
  | fma (a b c : UopExpr)
  | select (c t f : UopExpr)
  | letIn (id : Nat) (rhs body : UopExpr)
  | var (id : Nat)

/-- Evaluation context for `UopExpr`: flat buffers, scalar parameters,
dimension environment, `redVal`/`acc` slots, and current position. -/
structure UopEnv where
  bufs : Nat → Nat → ℝ
  scalars : List ℝ
  dims : List (String × Nat)
  red : ℝ
  acc : ℝ
  idx : Nat
  row : Nat
  col : Nat
  cols : Nat

/-- Denotation of a UOp scalar expression over `ℝ`. `lets` is the scoped
`Let`/`Var` environment (innermost binding first); `load` truncates its
index like Rust `raw as u32`; `select` matches `cond > 0 ? t : f`. -/
noncomputable def evalexprReal (env : UopEnv) : UopExpr → List (Nat × ℝ) → ℝ
  | .bufElem i, _ => env.bufs i env.idx
  | .bufRowCol i, _ => env.bufs i (env.row * env.cols + env.col)
  | .load i e, lets => env.bufs i (Nat.floor (evalexprReal env e lets))
  | .param i, _ => env.scalars[i]?.getD 0
  | .dim d, _ => (dimResolve env.dims d : ℝ)
  | .redVal, _ => env.red
  | .acc, _ => env.acc
  | .constF32 v, _ => v
  | .constU32 v, _ => (v : ℝ)
  | .idx, _ => (env.idx : ℝ)
  | .row, _ => (env.row : ℝ)
  | .col, _ => (env.col : ℝ)
  | .isDiag, _ => if env.row = env.col then 1 else 0
  | .un op x, lets => evalUun op (evalexprReal env x lets)
  | .bin op a b, lets =>
      evalBin op (evalexprReal env a lets) (evalexprReal env b lets)
  | .fma a b c, lets =>
      evalexprReal env a lets * evalexprReal env b lets + evalexprReal env c lets
  | .select c t f, lets =>
      if 0 < evalexprReal env c lets then evalexprReal env t lets
      else evalexprReal env f lets
  | .letIn id rhs body, lets =>
      evalexprReal env body ((id, evalexprReal env rhs lets) :: lets)
  | .var id, lets => (lets.lookup id).getD 0

/-- `Pattern::Map` denotation with simultaneous stores: every store RHS is
evaluated on the pre-state `bufs` (never on a partially stored state), and
the result overwrites flat indices `< rows * cols` of the stored buffers. -/
noncomputable def mapDenote (rows cols : Nat) (stores : List (Nat × UopExpr))
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ) :
    Nat → Nat → ℝ :=
  fun b i =>
    match stores.find? (fun s ↦ decide (s.1 = b)) with
    | some (_, e) =>
        if i < rows * cols then
          evalexprReal
            { bufs := bufs, scalars, dims, red := 0, acc := 0,
              idx := i, row := i / cols, col := i % cols, cols } e []
        else bufs b i
    | none => bufs b i

/-- Buffers untouched by any store keep their pre-state values. -/
theorem mapdenote_notmem (rows cols : Nat) (stores : List (Nat × UopExpr))
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b i : Nat) (hb : ∀ s ∈ stores, s.1 ≠ b) :
    mapDenote rows cols stores scalars dims bufs b i = bufs b i := by
  have hfind : stores.find? (fun s ↦ decide (s.1 = b)) = none := by
    induction stores with
    | nil => rfl
    | cons a t ih =>
        have ha : a.1 ≠ b := hb a (by simp)
        have ht : ∀ s ∈ t, s.1 ≠ b := fun s hs ↦ hb s (List.mem_cons_of_mem a hs)
        simp [ha, ih ht]
  simp [mapDenote, hfind]

/-- Rust `ops::axpby` body (`dst = alpha * x + beta * y + diag * I`) as a
`UopExpr`: bufs `0 = x`, `1 = y`; scalars `0 = alpha`, `1 = beta`, `2 = diag`. -/
def axpbyExpr : UopExpr :=
  .fma (.param 0) (.bufRowCol 0)
    (.fma (.param 1) (.bufRowCol 1) (.bin .mul (.param 2) .isDiag))

/-- Bridge-2 soundness for the `axpby`-shaped `Map`: the UOp denotation of
the single store `(2, axpbyExpr)` equals the closed form of
`axpby_sound`, hence equals `evalReal` of `axpbyKernel`. Here the UOp
buffers are `x = args 0`, `y = args 1` and the scalar list is
`[args 2 0, args 3 0, args 4 0]` (TensorIr scalar args `alpha/beta/diag`). -/
theorem axpbymap_sound (m n : Nat) (args : Nat → Nat → ℝ) (idx : Nat)
    (hidx : idx < m * n) :
    mapDenote m n [(2, axpbyExpr)] [args 2 0, args 3 0, args 4 0] []
        (fun b i ↦ if b = 0 then args 0 i else if b = 1 then args 1 i else 0) 2 idx =
      args 2 0 * args 0 idx + args 3 0 * args 1 idx +
        args 4 0 * (if idx / n = idx % n then 1 else 0) ∧
    mapDenote m n [(2, axpbyExpr)] [args 2 0, args 3 0, args 4 0] []
        (fun b i ↦ if b = 0 then args 0 i else if b = 1 then args 1 i else 0) 2 idx =
      evalReal (axpbyKernel m n) args 0 idx := by
  have hdecomp : idx / n * n + idx % n = idx := by
    rw [Nat.mul_comm (idx / n) n]; exact Nat.div_add_mod idx n
  have h1 : mapDenote m n [(2, axpbyExpr)] [args 2 0, args 3 0, args 4 0] []
        (fun b i ↦ if b = 0 then args 0 i else if b = 1 then args 1 i else 0) 2 idx =
      args 2 0 * args 0 idx + args 3 0 * args 1 idx +
        args 4 0 * (if idx / n = idx % n then 1 else 0) := by
    simp only [mapDenote, axpbyExpr, evalexprReal, evalBin, List.find?_cons,
      decide_true, hidx, hdecomp, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some]
    split_ifs <;> simp_all; ring
  exact ⟨h1, by rw [h1, axpby_sound]⟩

/-! ### 8. Bridge-2: `Pattern::RowReduce` and `Pattern::Gemm` Denotations over `ℝ`

Mirrors Rust `Pattern::RowReduce` / `Pattern::Gemm` (`ir::uop::Pattern`) and
their `ir::cpu::eval_kernel` arms. Scope limits versus the Rust CPU evaluator:

- `rows`/`cols`/`m`/`n`/`k`/`batch` are already-resolved `Nat`s (Rust `Dim`s
  are resolved against the dimension environment by the caller, cf.
  `dimResolve`); buffers are flat (`Nat → Nat → ℝ`), so there are no shapes
  or dtypes. `out_buf` is taken to be a `Vec(rows)` buffer (Rust stores a
  `Scalar` `out_buf` at index `0` every row; that case is not modelled), and
  post-store destinations are taken to be `Vec`/`Mat` shaped.
- Rust dispatches each `post` store to its per-row or per-column form by
  destination shape (`is_col` in `cpu.rs`); with flat buffers that dispatch
  is made explicit here as separate `rowPosts`/`colPosts` lists. Likewise a
  Rust `BufRowCol` load of a `Vec(rows)` buffer resolves through `slot()` to
  the row index, expressed here under the flat section-7 environment via
  `Load(i, Row)` (per-element context) or `BufElem(i)` (row-post context,
  whose flat index is the row).
- Staging is snapshot-per-stage, unlike Rust's fully sequential per-row,
  per-column stores: `map_in` and the reduction read the pre-state buffers
  for every row (Rust later rows would see earlier rows' stores when
  `map_in` loads `out_buf` or a post destination), the reduced value is
  then visible to that row's post stores, row posts are visible to column
  posts, and column posts are simultaneous across columns (Rust stores
  each column before evaluating the next). Row posts among themselves are
  snapshot within the row, matching Rust's `row_pend`. Duplicate stores to
  one destination (rejected by Rust `validate()`) resolve first-match here.
- Empty reductions: Rust `Max`/`Min` start at `-inf`/`+inf`; over `ℝ` there
  is no such element, so `redFold` totalises the empty fold to `0` (as do
  TensorIr `rowMax`/`rowMin` at `0`). The `lse` bridge below assumes
  `0 < n`. Float rounding/`inf`/`NaN` behaviour is absent over `ℝ`, as
  throughout this file. -/

/-- One left-to-right reduction step, mirroring the `cpu.rs` fold updates
(`Sum`: init `0`; `Max`/`Min`: init `-inf`/`+inf` in `f32`, see `redFold`). -/
def redStep (op : RedOp) (acc x : ℝ) : ℝ :=
  match op with
  | .sum => acc + x
  | .max => max acc x
  | .min => min acc x

/-- Left-to-right fold of `v 0, …, v (n - 1)` under `op`, mirroring the
`cpu.rs` `RowReduce` accumulation loop. For `n = 0` the `Max`/`Min` fold is
totalised to `0` (Rust: `-inf`/`+inf`; nonexistent over `ℝ`). -/
def redFold (op : RedOp) (v : Nat → ℝ) : Nat → ℝ
  | 0 => 0
  | 1 => v 0
  | k + 2 => redStep op (redFold op v (k + 1)) (v (k + 1))

/-- The `Sum` fold is the finite sum over `Fin n` (the `evalNode` form). -/
lemma redfold_sum (v : Nat → ℝ) (n : Nat) :
    redFold .sum v n = ∑ c : Fin n, v c.1 := by
  induction n with
  | zero => simp [redFold]
  | succ m ih =>
    cases m with
    | zero => simp [redFold]
    | succ r =>
      have hsum : (∑ c : Fin (r + 2), v c.1) =
          (∑ c : Fin (r + 1), v c.1) + v (r + 1) := by
        rw [Fin.sum_univ_castSucc]
        simp
      rw [hsum, ← ih]
      simp [redFold, redStep]

/-- The `Max` fold over a row window is TensorIr `rowMax`. -/
lemma redfold_max (f : Nat → ℝ) (base n : Nat) :
    redFold .max (fun c ↦ f (base + c)) n = rowMax f base n := by
  induction n with
  | zero => rfl
  | succ m ih =>
    cases m with
    | zero => rfl
    | succ r =>
      have hEq : base + (r + 1) = base + r + 1 := by ring
      simp only [redFold, rowMax, redStep, hEq, ih]

/-- The `Min` fold over a row window is TensorIr `rowMin`. -/
lemma redfold_min (f : Nat → ℝ) (base n : Nat) :
    redFold .min (fun c ↦ f (base + c)) n = rowMin f base n := by
  induction n with
  | zero => rfl
  | succ m ih =>
    cases m with
    | zero => rfl
    | succ r =>
      have hEq : base + (r + 1) = base + r + 1 := by ring
      simp only [redFold, rowMin, redStep, hEq, ih]

/-- Fold characterisation: `redFold` of a node's flat row window equals the
`evalNode` denotation of the corresponding `redRow` node at that row. -/
theorem redfold_redrow (op : RedOp) (prev : Nat → Nat → ℝ) (x : Nat) (m n : Dim) (row : Nat) :
    evalNode (fun _ _ ↦ 0) prev (.redRow op x m n) row =
      redFold op (fun c ↦ prev x (row * n.val + c)) n.val := by
  cases op <;> simp [evalNode, redfold_sum, redfold_max, redfold_min]

/-- Reduced value of row `r`: `mapIn` is evaluated per element with
`Row`/`Col`/`Idx` context (`red = acc = 0`, as in the `cpu.rs` fold loop)
and folded left-to-right by `redFold`. -/
noncomputable def redOfrow (op : RedOp) (mapIn : UopExpr) (cols : Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ) (r : Nat) : ℝ :=
  redFold op (fun c ↦ evalexprReal
    { bufs := bufs, scalars, dims, red := 0, acc := 0,
      idx := r * cols + c, row := r, col := c, cols } mapIn []) cols

/-- `Pattern::RowReduce` denotation, staged snapshot form (see section
header): the reduced value is stored to `outBuf` at the row index, row-post
stores then run once per row with the Rust `row_pos` context
(`idx = row = col = r`, `RedVal` bound to the raw reduced value), and
column-post stores run per element (`idx = r * cols + c`). Within each
stage all reads see that stage's input buffers. -/
noncomputable def reduceDenote (rows cols : Nat) (op : RedOp) (mapIn : UopExpr)
    (outBuf : Nat) (rowPosts colPosts : List (Nat × UopExpr))
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ) :
    Nat → Nat → ℝ :=
  let redOf := redOfrow op mapIn cols scalars dims bufs
  let afterOut : Nat → Nat → ℝ := fun b i ↦
    if b = outBuf ∧ i < rows then redOf i else bufs b i
  let afterRow : Nat → Nat → ℝ := fun b i ↦
    match rowPosts.find? (fun s ↦ decide (s.1 = b)) with
    | some (_, e) =>
        if i < rows then
          evalexprReal
            { bufs := afterOut, scalars, dims, red := redOf i, acc := 0,
              idx := i, row := i, col := i, cols } e []
        else afterOut b i
    | none => afterOut b i
  fun b i ↦
    match colPosts.find? (fun s ↦ decide (s.1 = b)) with
    | some (_, e) =>
        if i < rows * cols then
          evalexprReal
            { bufs := afterRow, scalars, dims, red := redOf (i / cols), acc := 0,
              idx := i, row := i / cols, col := i % cols, cols } e []
        else afterRow b i
    | none => afterRow b i

/-- No store in the list targets `b`, so the `find?` lookup misses. -/
lemma findnone_forallne (stores : List (Nat × UopExpr)) (b : Nat)
    (hb : ∀ s ∈ stores, s.1 ≠ b) :
    stores.find? (fun s ↦ decide (s.1 = b)) = none := by
  induction stores with
  | nil => rfl
  | cons a t ih =>
      have ha : a.1 ≠ b := hb a (by simp)
      have ht : ∀ s ∈ t, s.1 ≠ b := fun s hs ↦ hb s (List.mem_cons_of_mem a hs)
      simp [ha, ih ht]

/-- Buffers untouched by `outBuf` and every post store keep pre-state values. -/
theorem reducedenote_notmem (rows cols : Nat) (op : RedOp) (mapIn : UopExpr)
    (outBuf : Nat) (rowPosts colPosts : List (Nat × UopExpr))
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b i : Nat) (hbOut : b ≠ outBuf)
    (hbRow : ∀ s ∈ rowPosts, s.1 ≠ b) (hbCol : ∀ s ∈ colPosts, s.1 ≠ b) :
    reduceDenote rows cols op mapIn outBuf rowPosts colPosts scalars dims bufs b i =
      bufs b i := by
  have hRow := findnone_forallne rowPosts b hbRow
  have hCol := findnone_forallne colPosts b hbCol
  simp [reduceDenote, hRow, hCol, hbOut]

/-- The raw reduced value stored to `outBuf` at row `i < rows`, when no post
store targets `outBuf` (later stages would otherwise overwrite it). -/
theorem reducedenote_out (rows cols : Nat) (op : RedOp) (mapIn : UopExpr)
    (outBuf : Nat) (rowPosts colPosts : List (Nat × UopExpr))
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (i : Nat) (hi : i < rows)
    (hbRow : ∀ s ∈ rowPosts, s.1 ≠ outBuf) (hbCol : ∀ s ∈ colPosts, s.1 ≠ outBuf) :
    reduceDenote rows cols op mapIn outBuf rowPosts colPosts scalars dims bufs outBuf i =
      redOfrow op mapIn cols scalars dims bufs i := by
  have hRow := findnone_forallne rowPosts outBuf hbRow
  have hCol := findnone_forallne colPosts outBuf hbCol
  simp [reduceDenote, hRow, hCol, hi]

/-- A row-post store: evaluated once per row on the post-`outBuf` buffers
with `RedVal` bound to that row's raw reduced value and the Rust `row_pos`
context `idx = row = col = i`, when no column post targets the buffer. -/
theorem reducedenote_rowpost (rows cols : Nat) (op : RedOp) (mapIn : UopExpr)
    (outBuf : Nat) (rowPosts colPosts : List (Nat × UopExpr))
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b i : Nat) (e : UopExpr) (hi : i < rows)
    (hfind : rowPosts.find? (fun s ↦ decide (s.1 = b)) = some (b, e))
    (hbCol : ∀ s ∈ colPosts, s.1 ≠ b) :
    reduceDenote rows cols op mapIn outBuf rowPosts colPosts scalars dims bufs b i =
      evalexprReal
        { bufs := fun b' i' ↦
            if b' = outBuf ∧ i' < rows then redOfrow op mapIn cols scalars dims bufs i'
            else bufs b' i',
          scalars, dims, red := redOfrow op mapIn cols scalars dims bufs i, acc := 0,
          idx := i, row := i, col := i, cols } e [] := by
  have hCol := findnone_forallne colPosts b hbCol
  simp [reduceDenote, hfind, hCol, hi]

/-- `lse_row` `map_in`: `exp(x[r, c] - rowmax[r])`. The `rowmax` buffer is a
`Vec(rows)`, so its Rust shape-directed `BufRowCol` load (slot `pos.r`) is
the flat indexed load `Load(1, Row)`. -/
def lsemapExpr : UopExpr :=
  .un .exp (.bin .sub (.bufRowCol 0) (.load 1 .row))

/-- `lse_row` post store: `rowmax[r] + log(RedVal)`, `RedVal` being the raw
sum of shifted exponentials. -/
def lsepostExpr : UopExpr :=
  .bin .add (.load 1 .row) (.un .log .redVal)

/-- Bridge-2 soundness for the two-stage `lse_max`/`lse_row` RowReduce
pair: stage 1 is the `Max` fold of `x` (`map_in = BufRowCol 0`, no posts)
into buffer `1`; stage 2 is the `Sum` fold of `exp(x - rowmax)` into
buffer `2` with the `lse` post store into buffer `3` (`RedVal` = raw sum).
Together they equal both `evalReal` outputs of `lseKernel` (`lse_sound`),
which needs `0 < n` (the empty `Max` fold has no `ℝ` value; see header). -/
theorem lsereduce_sound (m n : Nat) (hn : 0 < n) (args : Nat → Nat → ℝ) (r : Nat)
    (hr : r < m) :
    reduceDenote m n .max (.bufRowCol 0) 1 [] [] [] []
        (fun b i ↦ if b = 0 then args 0 i else 0) 1 r =
      evalReal (lseKernel m n) args 0 r ∧
    reduceDenote m n .sum lsemapExpr 2 [(3, lsepostExpr)] [] [] []
        (reduceDenote m n .max (.bufRowCol 0) 1 [] [] [] []
          (fun b i ↦ if b = 0 then args 0 i else 0)) 3 r =
      evalReal (lseKernel m n) args 1 r := by
  have hLse0 : evalReal (lseKernel m n) args 0 r = rowMax (args 0) (r * n) n :=
    (lse_sound m n hn args r).1
  have hLse1 : evalReal (lseKernel m n) args 1 r =
      rowMax (args 0) (r * n) n +
        Real.log (∑ c : Fin n, Real.exp (args 0 (r * n + c.1) - rowMax (args 0) (r * n) n)) :=
    (lse_sound m n hn args r).2.1
  set bufs0 : Nat → Nat → ℝ := fun b i ↦ if b = 0 then args 0 i else 0 with hbufs0
  set bufs1 : Nat → Nat → ℝ :=
    reduceDenote m n .max (.bufRowCol 0) 1 [] [] [] [] bufs0 with hbufs1
  have hStage1 : ∀ s : Nat, s < m → bufs1 1 s = rowMax (args 0) (s * n) n := by
    intro s hs
    rw [hbufs1, reducedenote_out m n .max (.bufRowCol 0) 1 [] [] [] [] bufs0 s hs
      (by simp) (by simp)]
    simp only [redOfrow, evalexprReal, hbufs0]
    exact redfold_max (args 0) (s * n) n
  have hBufs10 : ∀ i : Nat, bufs1 0 i = args 0 i := by
    intro i
    rw [hbufs1, reducedenote_notmem m n .max (.bufRowCol 0) 1 [] [] [] [] bufs0 0 i
      (by norm_num) (by simp) (by simp)]
    simp [hbufs0]
  have hRed2 : redOfrow .sum lsemapExpr n [] [] bufs1 r =
      ∑ c : Fin n, Real.exp (args 0 (r * n + c.1) - rowMax (args 0) (r * n) n) := by
    simp only [redOfrow, lsemapExpr, evalexprReal, evalBin, evalUun, evalUn,
      Nat.floor_natCast]
    rw [redfold_sum]
    refine Finset.sum_congr rfl fun c _ ↦ ?_
    rw [hBufs10, hStage1 r hr]
  have hPost : reduceDenote m n .sum lsemapExpr 2 [(3, lsepostExpr)] [] [] [] bufs1 3 r =
      rowMax (args 0) (r * n) n +
        Real.log (redOfrow .sum lsemapExpr n [] [] bufs1 r) := by
    rw [reducedenote_rowpost m n .sum lsemapExpr 2 [(3, lsepostExpr)] [] [] [] bufs1
      3 r lsepostExpr hr (by rfl) (by simp)]
    simp [lsepostExpr, evalexprReal, evalBin, evalUun, evalUn, hStage1 r hr]
  exact ⟨(hStage1 r hr).trans hLse0.symm, by rw [hPost, hRed2, hLse1]⟩

/-- Flat `A` index in the `cpu.rs` Gemm loop (`abi` is the batch index). -/
def gemmAidx (transA : Bool) (bi m k r l : Nat) : Nat :=
  if transA then bi * k * m + l * m + r else bi * m * k + r * k + l

/-- Flat `B` index in the `cpu.rs` Gemm loop. -/
def gemmBidx (transB : Bool) (bi k n c l : Nat) : Nat :=
  if transB then bi * n * k + c * k + l else bi * k * n + l * n + c

/-- `Pattern::Gemm` denotation over `ℝ`: for flat index
`i = bi * (m * n) + r * n + c` in `cBuf`,
`C[bi, r, c] = epilogue((accum ? C[bi, r, c] : 0) + alpha * Σ_l A · B)`,
with the epilogue (when present) evaluated on the pre-state buffers with
`Acc` bound to the accumulated value and `RedVal = 0` (as in `cpu.rs`).
`alpha` is the already-resolved `alpha_param` (`None ↦ 1` in `cpu.rs`).
Scope limits: `A`/`B` are assumed batched (Rust broadcasts a non-batched
operand at batch `0`; not modelled), and the name-keyed `bgemm_sk_` partial
`k`-split special case in `cpu.rs` is excluded. The epilogue position has
no batch component (`UopEnv` carries `idx`/`row`/`col`/`cols = n` only),
matching `Expr`, which has no batch-indexing constructor. -/
noncomputable def gemmDenote (m n k batch : Nat) (transA transB accum : Bool)
    (aBuf bBuf cBuf : Nat) (alpha : ℝ) (epilogue : Option UopExpr)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ) :
    Nat → Nat → ℝ :=
  fun b i ↦
    if b = cBuf ∧ i < batch * m * n then
      let bi := i / (m * n)
      let r := (i % (m * n)) / n
      let c := i % n
      let accV := (if accum then bufs cBuf i else 0) + alpha *
        ∑ l : Fin k, bufs aBuf (gemmAidx transA bi m k r l.1) *
          bufs bBuf (gemmBidx transB bi k n c l.1)
      match epilogue with
      | none => accV
      | some e => evalexprReal
          { bufs := bufs, scalars, dims, red := 0, acc := accV,
            idx := i, row := r, col := c, cols := n } e []
    else bufs b i

/-- Buffers other than `cBuf` keep their pre-state values under a Gemm. -/
theorem gemmdenote_notmem (m n k batch : Nat) (transA transB accum : Bool)
    (aBuf bBuf cBuf : Nat) (alpha : ℝ) (epilogue : Option UopExpr)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b i : Nat) (hb : b ≠ cBuf) :
    gemmDenote m n k batch transA transB accum aBuf bBuf cBuf alpha epilogue
        scalars dims bufs b i =
      bufs b i := by
  simp [gemmDenote, hb]

/-- Plain GEMM kernel shape (`bgemm_nn` specialised to batch `1` in
TensorIr's unbatched `matmul`): `c = a @ b` on `[m, k] × [k, n]`. -/
def bgemmKernel (m n k : Nat) : Kernel :=
  let dm := Dim.sym "m" m
  let dk := Dim.sym "k" k
  let dn := Dim.sym "n" n
  { name := "bgemm"
    dims := [("m", m), ("n", n), ("k", k)]
    inputs := [("a", .mat dm dk), ("b", .mat dk dn)]
    nodes := [
      .arg 0 (.mat dm dk),      -- 0: a [m, k]
      .arg 1 (.mat dk dn),      -- 1: b [k, n]
      .matmul 0 1 dm dk dn      -- 2: c = a @ b [m, n]
    ]
    outputs := [("c", 2)] }

/-- Bridge-2 soundness for the plain Gemm case (no transposes, no accum,
`alpha = 1`, no epilogue, batch `1`): the UOp denotation equals the closed
`matmul` sum, hence equals `evalReal` of `bgemmKernel`. Here the UOp
buffers are `a = args 0`, `b = args 1`, `c = args 2`. -/
theorem gemmmap_sound (m n k : Nat) (args : Nat → Nat → ℝ) (idx : Nat)
    (hidx : idx < m * n) :
    gemmDenote m n k 1 false false false 0 1 2 1 none [] []
        (fun b i ↦ if b = 0 then args 0 i else if b = 1 then args 1 i else
          if b = 2 then args 2 i else 0) 2 idx =
      ∑ l : Fin k, args 0 ((idx / n) * k + l.1) * args 1 (l.1 * n + idx % n) ∧
    gemmDenote m n k 1 false false false 0 1 2 1 none [] []
        (fun b i ↦ if b = 0 then args 0 i else if b = 1 then args 1 i else
          if b = 2 then args 2 i else 0) 2 idx =
      evalReal (bgemmKernel m n k) args 0 idx := by
  have hdiv : idx / (m * n) = 0 := Nat.div_eq_of_lt hidx
  have hmod : idx % (m * n) = idx := Nat.mod_eq_of_lt hidx
  have h1 : gemmDenote m n k 1 false false false 0 1 2 1 none [] []
        (fun b i ↦ if b = 0 then args 0 i else if b = 1 then args 1 i else
          if b = 2 then args 2 i else 0) 2 idx =
      ∑ l : Fin k, args 0 ((idx / n) * k + l.1) * args 1 (l.1 * n + idx % n) := by
    simp [gemmDenote, gemmAidx, gemmBidx, hidx, hdiv, hmod]
  refine ⟨h1, ?_⟩
  rw [h1]
  simp [evalReal, bgemmKernel, evalNodes, evalNodes.go, evalNode, Dim.val]
  rfl

/-! ### 9. Bridge-2: `Pattern::AxisReduce` and `Pattern::TopK` Denotations over `ℝ`

Mirrors Rust `Pattern::AxisReduce` / `Pattern::TopK` and their `cpu.rs` arms.
Scope limits: resolved `Nat` dimensions; flat buffers (`Nat → Nat → ℝ`), so
shape-directed cases (`Scalar` store at `0`, `Vec`/`Mat(outer, inner)` loads)
are unmodelled — `BufElem` reads flat `idx` (as in Rust), flat `BufRowCol`
reads `row * cols + col` under the bindings below; use `Load` for shaped
loads. Stores are simultaneous over the pre-state (Rust is sequential),
matching sections 7–8; duplicates resolve first-match and `axisTriples`
truncates length mismatches (Rust `validate()` forbids them). Empty
`Max`/`Min` folds totalise to `0` over `ℝ` (section 8). TopK requires
`k ≤ cols`, `val_buf ≠ idx_buf` where both outputs are read, and snapshot
inputs (output aliasing unmodelled). No `NaN` over `ℝ`: selection is the
finite stable order — repeatedly pick the best remaining column, ties to
the smaller index (`lax.top_k is_stable=True`). -/

/-- Aligned `(op, map_in, out_buf)` triples, truncated to the shortest list. -/
def axisTriples : List RedOp → List UopExpr → List Nat → List (RedOp × UopExpr × Nat)
  | [], _, _ => []
  | _, [], _ => []
  | _, _, [] => []
  | op :: ops, e :: es, b :: bs => (op, e, b) :: axisTriples ops es bs

/-- Reduced value at `(o, j)`: `e` per reduce element `r` with the `cpu.rs`
bindings `idx = (o * reduce + r) * inner + j`, `row = o * inner + j`,
`col = r`, `cols = reduce`, `red = acc = 0`, folded by `redFold`. -/
noncomputable def axisRedof (reduce inner : Nat) (op : RedOp) (e : UopExpr)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (o j : Nat) : ℝ :=
  redFold op (fun r ↦ evalexprReal
    { bufs := bufs, scalars, dims, red := 0, acc := 0,
      idx := (o * reduce + r) * inner + j, row := o * inner + j, col := r,
      cols := reduce } e []) reduce

/-- `Pattern::AxisReduce` denotation: each triple folds its `map_in` along
`reduce` (`axisRedof` context) to its output buffer at `o * inner + j`. -/
noncomputable def axisDenote (outer reduce inner : Nat) (ops : List RedOp)
    (mapIn : List UopExpr) (outBufs : List Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ) :
    Nat → Nat → ℝ :=
  fun b i ↦
    match (axisTriples ops mapIn outBufs).find? (fun t ↦ decide (t.2.2 = b)) with
    | some (op, e, _) =>
        if i < outer * inner then
          axisRedof reduce inner op e scalars dims bufs (i / inner) (i % inner)
        else bufs b i
    | none => bufs b i

lemma axisFindnone (triples : List (RedOp × UopExpr × Nat)) (b : Nat)
    (hb : ∀ t ∈ triples, t.2.2 ≠ b) :
    triples.find? (fun t ↦ decide (t.2.2 = b)) = none := by
  induction triples with
  | nil => rfl
  | cons a t ih =>
      have ha : a.2.2 ≠ b := hb a (by simp)
      have ht : ∀ s ∈ t, s.2.2 ≠ b := fun s hs ↦ hb s (List.mem_cons_of_mem a hs)
      simp [ha, ih ht]

/-- Buffers targeted by no AxisReduce triple keep their pre-state values. -/
theorem axisdenote_notmem (outer reduce inner : Nat) (ops : List RedOp)
    (mapIn : List UopExpr) (outBufs : List Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b i : Nat) (hb : ∀ t ∈ axisTriples ops mapIn outBufs, t.2.2 ≠ b) :
    axisDenote outer reduce inner ops mapIn outBufs scalars dims bufs b i =
      bufs b i := by
  have hfind := axisFindnone _ b hb
  simp [axisDenote, hfind]

/-- AxisReduce output at `(o, j)` is the selected triple's `axisRedof` fold. -/
theorem axisdenote_apply (outer reduce inner : Nat) (ops : List RedOp)
    (mapIn : List UopExpr) (outBufs : List Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b o j : Nat) (op : RedOp) (e : UopExpr)
    (hfind : (axisTriples ops mapIn outBufs).find? (fun t ↦ decide (t.2.2 = b)) =
      some (op, e, b))
    (ho : o < outer) (hj : j < inner) :
    axisDenote outer reduce inner ops mapIn outBufs scalars dims bufs b
        (o * inner + j) =
      axisRedof reduce inner op e scalars dims bufs o j := by
  have hinner : 0 < inner := by omega
  have hi : o * inner + j < outer * inner := by
    calc o * inner + j < o * inner + inner := Nat.add_lt_add_left hj _
      _ = (o + 1) * inner := by ring
      _ ≤ outer * inner := by gcongr; omega
  have hdiv : (o * inner + j) / inner = o := by
    rw [Nat.mul_comm o inner, Nat.mul_add_div hinner, Nat.div_eq_of_lt hj, add_zero]
  have hmod : (o * inner + j) % inner = j := by
    have hEq : o * inner + j = j + inner * o := by ring
    rw [hEq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj]
  simp [axisDenote, hfind, hi, hdiv, hmod]

/-- Strict preference for the next TopK pick (the `cpu.rs` scan order,
non-`NaN` case): larger (resp. smaller) value wins if `largest` (resp. not),
ties go to the smaller column index. -/
noncomputable def topkBetter (v : Nat → ℝ) (largest : Bool) (a b : Nat) : Bool :=
  if largest then decide (v b < v a ∨ (v a = v b ∧ a < b))
  else decide (v a < v b ∨ (v a = v b ∧ a < b))

/-- Preference is transitive (it is the lexicographic order on
`(value, index)` with the value direction set by `largest`). -/
lemma topkbetter_trans {v : Nat → ℝ} {largest : Bool} {a b c : Nat}
    (hab : topkBetter v largest a b = true) (hbc : topkBetter v largest b c = true) :
    topkBetter v largest a c = true := by
  cases largest with
  | false =>
      simp [topkBetter] at hab hbc ⊢
      rcases hab with h | ⟨h1, h2⟩ <;> rcases hbc with h' | ⟨h1', h2'⟩
      · left; linarith
      · left; linarith
      · left; linarith
      · exact Or.inr ⟨h1.trans h1', by omega⟩
  | true =>
      simp [topkBetter] at hab hbc ⊢
      rcases hab with h | ⟨h1, h2⟩ <;> rcases hbc with h' | ⟨h1', h2'⟩
      · left; linarith
      · left; linarith
      · left; linarith
      · exact Or.inr ⟨h1.trans h1', by omega⟩

/-- Preference is asymmetric: `a` preferred to `b` excludes the reverse. -/
lemma topkbetter_asymm {v : Nat → ℝ} {largest : Bool} {a b : Nat}
    (h : topkBetter v largest a b = true) : topkBetter v largest b a = false := by
  cases largest <;> simp [topkBetter] at h ⊢ <;>
    rcases h with h | ⟨h1, h2⟩
  · exact ⟨by linarith, fun hh ↦ by exfalso; linarith⟩
  · exact ⟨by linarith, fun _ ↦ by omega⟩
  · exact ⟨by linarith, fun hh ↦ by exfalso; linarith⟩
  · exact ⟨by linarith, fun _ ↦ by omega⟩

/-- Best remaining column of a nonempty list: the `cpu.rs` scan, keeping the
first (smallest-index) maximiser/minimiser under ties. -/
noncomputable def pickBest (v : Nat → ℝ) (largest : Bool) : List Nat → Option Nat
  | [] => none
  | a :: t =>
      match pickBest v largest t with
      | none => some a
      | some b => if topkBetter v largest a b then some a else some b

/-- A nonempty candidate list always has a best pick. -/
lemma pickbest_somenonempty {v : Nat → ℝ} {largest : Bool} {l : List Nat}
    (hl : l ≠ []) : ∃ b, pickBest v largest l = some b := by
  induction l with
  | nil => exact absurd rfl hl
  | cons x t ih =>
      by_cases ht0 : t = []
      · subst ht0; exact ⟨x, by simp [pickBest]⟩
      · obtain ⟨z, hz⟩ := ih ht0
        cases htop : topkBetter v largest x z with
        | false => exact ⟨z, by simp [pickBest, hz, htop]⟩
        | true => exact ⟨x, by simp [pickBest, hz, htop]⟩

lemma pickbest_eqnone {v : Nat → ℝ} {largest : Bool} {l : List Nat}
    (h : pickBest v largest l = none) : l = [] := by
  by_contra hl
  obtain ⟨b, hb⟩ := pickbest_somenonempty hl
  rw [hb] at h
  simp at h

/-- The pick lies in the list and no other listed column is preferred to it. -/
lemma pickbest_spec {v : Nat → ℝ} {largest : Bool} {l : List Nat} {b : Nat}
    (h : pickBest v largest l = some b) :
    b ∈ l ∧ ∀ a ∈ l, topkBetter v largest a b = true → a = b := by
  induction l generalizing b with
  | nil => simp [pickBest] at h
  | cons x t ih =>
      cases ht : pickBest v largest t with
      | none =>
          have ht0 : t = [] := pickbest_eqnone ht
          subst ht0
          have hx : pickBest v largest [x] = some x := by simp [pickBest]
          simp [hx] at h
          subst h
          refine ⟨by simp, fun a ha _ ↦ ?_⟩
          simp at ha
          exact ha
      | some y =>
          have ihy := ih ht
          cases hxy : topkBetter v largest x y with
          | true =>
            have hx : pickBest v largest (x :: t) = some x := by
              simp [pickBest, ht, hxy]
            simp [hx] at h
            subst h
            refine ⟨by simp, fun a ha hay ↦ ?_⟩
            rcases List.mem_cons.mp ha with rfl | hat
            · rfl
            · have hay' : topkBetter v largest a y = true := topkbetter_trans hay hxy
              have hay2 : a = y := ihy.2 a hat hay'
              subst hay2
              have hfalse := topkbetter_asymm hxy
              rw [hay] at hfalse
              simp at hfalse
          | false =>
            have hy : pickBest v largest (x :: t) = some y := by
              simp [pickBest, ht, hxy]
            simp [hy] at h
            subst h
            refine ⟨List.mem_cons_of_mem x ihy.1, fun a ha hay ↦ ?_⟩
            rcases List.mem_cons.mp ha with rfl | hat
            · simp [hxy] at hay
            · exact ihy.2 a hat hay

/-- Repeated best-pick selection (`fuel` picks, removing each pick); with
`fuel = k`, `rem = range cols` this is the `cpu.rs` TopK order. -/
noncomputable def topkPicks (v : Nat → ℝ) (largest : Bool) : Nat → List Nat → List Nat
  | 0, _ => []
  | t + 1, rem =>
      match pickBest v largest rem with
      | none => []
      | some b => b :: topkPicks v largest t (rem.erase b)

/-- Picks lie in `rem`, are distinct (`Nodup rem` needed), and the picked
prefix is downward closed under preference. -/
theorem topkpicks_spec {v : Nat → ℝ} {largest : Bool} (fuel : Nat) (rem : List Nat)
    (hrem : rem.Nodup) :
    (∀ x ∈ topkPicks v largest fuel rem, x ∈ rem) ∧
    (topkPicks v largest fuel rem).Nodup ∧
    ∀ x ∈ topkPicks v largest fuel rem, ∀ a ∈ rem,
      topkBetter v largest a x = true → a ∈ topkPicks v largest fuel rem := by
  induction fuel generalizing rem with
  | zero => simp [topkPicks]
  | succ t ih =>
      cases hbest : pickBest v largest rem with
      | none => simp [topkPicks, hbest]
      | some b =>
          have hb := pickbest_spec hbest
          obtain ⟨hsub, hnod, hdown⟩ := ih (rem.erase b) (List.Nodup.erase b hrem)
          have hEq : topkPicks v largest (t + 1) rem =
              b :: topkPicks v largest t (rem.erase b) := by
            simp [topkPicks, hbest]
          rw [hEq]
          refine ⟨fun x hx ↦ ?_, ?_, fun x hx a ha hbetter ↦ ?_⟩
          · rcases List.mem_cons.mp hx with rfl | hxrest
            · exact hb.1
            · exact (hrem.mem_erase_iff.mp (hsub x hxrest)).2
          · rw [List.nodup_cons]
            refine ⟨fun hbmem ↦ ?_, hnod⟩
            exact (hrem.mem_erase_iff.mp (hsub b hbmem)).1 rfl
          · rcases List.mem_cons.mp hx with rfl | hxrest
            · have hab : a = x := hb.2 a ha hbetter; subst hab; exact List.mem_cons_self
            · by_cases hab : a = b
              · subst hab; exact List.mem_cons_self
              · have haerase : a ∈ rem.erase b := hrem.mem_erase_iff.mpr ⟨hab, ha⟩
                exact List.mem_cons_of_mem b (hdown x hxrest a haerase hbetter)

/-- With at least `fuel` candidates, exactly `fuel` picks are made. -/
lemma topkpicks_length {v : Nat → ℝ} {largest : Bool} {fuel : Nat} {rem : List Nat}
    (h : fuel ≤ rem.length) : (topkPicks v largest fuel rem).length = fuel := by
  induction fuel generalizing rem with
  | zero => simp [topkPicks]
  | succ t ih =>
      have hne : rem ≠ [] := fun hh ↦ by subst hh; simp at h
      cases hbest : pickBest v largest rem with
      | none => exact absurd (pickbest_eqnone hbest) hne
      | some b =>
          have hbmem : b ∈ rem := (pickbest_spec hbest).1
          have herase := List.length_erase_add_one hbmem
          have hle : t ≤ (rem.erase b).length := by omega
          have hEq : topkPicks v largest (t + 1) rem =
              b :: topkPicks v largest t (rem.erase b) := by
            simp [topkPicks, hbest]
          rw [hEq]
          simp [ih hle]

/-- The picked columns of one TopK row `r`: repeated best-pick over
`List.range cols` of the row values `bufs inBuf (r * cols + c)`. -/
noncomputable def topkRowpicks (bufs : Nat → Nat → ℝ) (inBuf cols k : Nat)
    (largest : Bool) (r : Nat) : List Nat :=
  topkPicks (fun c ↦ bufs inBuf (r * cols + c)) largest k (List.range cols)

/-- Row picks are `< cols`, distinct, downward closed under preference. -/
theorem topkrowpicks_spec (bufs : Nat → Nat → ℝ) (inBuf cols k : Nat)
    (largest : Bool) (r : Nat) :
    (∀ x ∈ topkRowpicks bufs inBuf cols k largest r, x < cols) ∧
    (topkRowpicks bufs inBuf cols k largest r).Nodup ∧
    ∀ x ∈ topkRowpicks bufs inBuf cols k largest r, ∀ a : Nat, a < cols →
      topkBetter (fun c ↦ bufs inBuf (r * cols + c)) largest a x = true →
      a ∈ topkRowpicks bufs inBuf cols k largest r := by
  have h := topkpicks_spec (v := fun c ↦ bufs inBuf (r * cols + c))
    (largest := largest) k (List.range cols) List.nodup_range
  refine ⟨fun x hx ↦ List.mem_range.mp (h.1 x hx), h.2.1,
    fun x hx a ha hb ↦ h.2.2 x hx a (List.mem_range.mpr ha) hb⟩

/-- With `k ≤ cols`, a TopK row produces exactly `k` picks. -/
lemma topkrowpicks_length (bufs : Nat → Nat → ℝ) (inBuf cols k : Nat)
    (largest : Bool) (r : Nat) (hk : k ≤ cols) :
    (topkRowpicks bufs inBuf cols k largest r).length = k := by
  have h := topkpicks_length (v := fun c ↦ bufs inBuf (r * cols + c))
    (largest := largest) (show k ≤ (List.range cols).length by simp [hk])
  simpa [topkRowpicks] using h

/-- Distinct positions in a `Nodup` list hold distinct values (via `get?`). -/
lemma nodupget?_ne {l : List Nat} (hl : l.Nodup) {a b x y : Nat}
    (ha : l[a]? = some x) (hb : l[b]? = some y) (h : a ≠ b) : x ≠ y := by
  intro hxy
  obtain ⟨halen, haeq⟩ := List.getElem?_eq_some_iff.mp ha
  obtain ⟨hblen, hbeq⟩ := List.getElem?_eq_some_iff.mp hb
  apply h
  exact hl.getElem_inj_iff.mp (by rw [haeq, hbeq]; exact hxy)

/-- `Pattern::TopK` denotation: at `i = r * k + rank` in `valBuf`/`idxBuf`,
write the `rank`-th picked column's value / index (`0` if missing, which
cannot occur for `i < rows * k` when `k ≤ cols`). -/
noncomputable def topkDenote (rows cols k : Nat) (largest : Bool)
    (inBuf valBuf idxBuf : Nat) (bufs : Nat → Nat → ℝ) : Nat → Nat → ℝ :=
  fun b i ↦
    if b = valBuf ∧ i < rows * k then
      match (topkRowpicks bufs inBuf cols k largest (i / k))[i % k]? with
      | some c => bufs inBuf ((i / k) * cols + c)
      | none => 0
    else if b = idxBuf ∧ i < rows * k then
      match (topkRowpicks bufs inBuf cols k largest (i / k))[i % k]? with
      | some c => (c : ℝ)
      | none => 0
    else bufs b i

/-- Value output: at rank `i % k` of row `i / k`, `valBuf` holds exactly the
picked column's input value. -/
theorem topkdenote_val (rows cols k : Nat) (largest : Bool)
    (inBuf valBuf idxBuf : Nat) (bufs : Nat → Nat → ℝ) (i c : Nat)
    (hi : i < rows * k)
    (hc : (topkRowpicks bufs inBuf cols k largest (i / k))[i % k]? = some c) :
    topkDenote rows cols k largest inBuf valBuf idxBuf bufs valBuf i =
      bufs inBuf ((i / k) * cols + c) := by
  simp [topkDenote, hi, hc]

/-- Index output-is-a-column: at a valid position `idxBuf` holds the picked
column index (as a real cast, `idxBuf ≠ valBuf`), and that column is `< cols`. -/
theorem topkdenote_idxlt (rows cols k : Nat) (largest : Bool)
    (inBuf valBuf idxBuf : Nat) (bufs : Nat → Nat → ℝ) (i c : Nat)
    (hi : i < rows * k) (hval : idxBuf ≠ valBuf)
    (hc : (topkRowpicks bufs inBuf cols k largest (i / k))[i % k]? = some c) :
    topkDenote rows cols k largest inBuf valBuf idxBuf bufs idxBuf i = (c : ℝ) ∧
      c < cols := by
  obtain ⟨hlen, heq⟩ := List.getElem?_eq_some_iff.mp hc
  have hcmem : c ∈ topkRowpicks bufs inBuf cols k largest (i / k) := by
    rw [← heq]
    exact List.getElem_mem ..
  exact ⟨by simp [topkDenote, hi, hc, hval],
    (topkrowpicks_spec bufs inBuf cols k largest (i / k)).1 c hcmem⟩

/-- Emitted TopK indices within one row at different ranks are distinct. -/
theorem topkdenote_idxne (rows cols k : Nat) (largest : Bool)
    (inBuf valBuf idxBuf : Nat) (bufs : Nat → Nat → ℝ) (i₁ i₂ c₁ c₂ : Nat)
    (hi₁ : i₁ < rows * k) (hi₂ : i₂ < rows * k) (hval : idxBuf ≠ valBuf)
    (hrow : i₁ / k = i₂ / k) (hrank : i₁ % k ≠ i₂ % k)
    (hc₁ : (topkRowpicks bufs inBuf cols k largest (i₁ / k))[i₁ % k]? = some c₁)
    (hc₂ : (topkRowpicks bufs inBuf cols k largest (i₂ / k))[i₂ % k]? = some c₂) :
    topkDenote rows cols k largest inBuf valBuf idxBuf bufs idxBuf i₁ ≠
      topkDenote rows cols k largest inBuf valBuf idxBuf bufs idxBuf i₂ := by
  have hc₂' : (topkRowpicks bufs inBuf cols k largest (i₁ / k))[i₂ % k]? = some c₂ := by
    rwa [hrow]
  have hcne : c₁ ≠ c₂ :=
    nodupget?_ne (topkrowpicks_spec bufs inBuf cols k largest (i₁ / k)).2.1 hc₁ hc₂' hrank
  rw [(topkdenote_idxlt rows cols k largest inBuf valBuf idxBuf bufs i₁ c₁ hi₁ hval hc₁).1,
    (topkdenote_idxlt rows cols k largest inBuf valBuf idxBuf bufs i₂ c₂ hi₂ hval hc₂).1]
  exact fun hh ↦ hcne (Nat.cast_inj.mp hh)

/-! ### 10. Bridge-2: `Pattern::SegmentReduce` Denotation over `ℝ`

Mirrors Rust `Pattern::SegmentReduce { segments, lane, op, map_in, off_buf,
out_buf }` (`ir::uop::Pattern`) and its `ir::cpu::eval_kernel` arm. Scope
limits versus the Rust CPU evaluator:

- `segments`/`lane` are already-resolved `Nat`s (cf. section 8). `lane` is
  only the declared maximum segment length: here it enters solely as the
  `cols` context field (Rust `Cx { cols: lane, nc: lane }`); actual segment
  lengths come from the offsets, and no `k < lane` bound is enforced.
- Rust `off_buf` is a U32 buffer of length `segments + 1`; here it is modeled
  directly as `offs : Nat → Nat`, avoiding `ℝ → Nat` casts throughout.
  Reversed bounds (`offs (s + 1) < offs s`, a Rust evaluation error) are not
  modeled as errors: `Nat` subtraction totalises them to the empty fold.
- Snapshot semantics: every segment folds `map_in` evaluated on the pre-state
  `bufs`, and all results are formed before `out_buf` is written (Rust folds
  all segments into `results`, then stores them). Aliasing of `out_buf` with
  an input buffer therefore cannot affect the reads.
- Empty segments: `Sum` folds to its identity `0`; `Max`/`Min` would start at
  `-inf`/`+inf` in `f32`, nonexistent over `ℝ`, so per section 8 `redFold`
  totalises the empty fold to `0` for every `op` (see `segdenote_empty`).
  Float rounding/`inf`/`NaN` behaviour is absent over `ℝ`, as throughout
  this file. -/

/-- Reduced value of segment `s`: `mapIn` is evaluated per element `k` with
the `cpu.rs` bindings `idx = offs s + k`, `row = s`, `col = k`,
`cols = lane`, `red = acc = 0`, and folded left-to-right by `redFold` over
the `offs (s + 1) - offs s` elements of the segment. -/
noncomputable def segRedof (lane : Nat) (op : RedOp) (mapIn : UopExpr)
    (offs : Nat → Nat) (scalars : List ℝ) (dims : List (String × Nat))
    (bufs : Nat → Nat → ℝ) (s : Nat) : ℝ :=
  redFold op (fun k ↦ evalexprReal
    { bufs := bufs, scalars, dims, red := 0, acc := 0,
      idx := offs s + k, row := s, col := k, cols := lane } mapIn [])
    (offs (s + 1) - offs s)

/-- `Pattern::SegmentReduce` denotation, snapshot form (see section header):
segment `s < segments` folds to `segRedof s`, stored at flat index `s` of
`outBuf`; every other buffer and index keeps its pre-state value. All reads
inside `segRedof` see the pre-state `bufs`. -/
noncomputable def segDenote (segments lane : Nat) (op : RedOp) (mapIn : UopExpr)
    (offs : Nat → Nat) (outBuf : Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ) :
    Nat → Nat → ℝ :=
  fun b i ↦
    if b = outBuf ∧ i < segments then
      segRedof lane op mapIn offs scalars dims bufs i
    else bufs b i

/-- Segment output characterization: at `outBuf s` with `s < segments`, the
denotation is the `redFold` of `mapIn` over the segment's elements
`k < offs (s + 1) - offs s`, evaluated on the pre-state buffers. -/
theorem segdenote_apply (segments lane : Nat) (op : RedOp) (mapIn : UopExpr)
    (offs : Nat → Nat) (outBuf : Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (s : Nat) (hs : s < segments) :
    segDenote segments lane op mapIn offs outBuf scalars dims bufs outBuf s =
      redFold op (fun k ↦ evalexprReal
        { bufs := bufs, scalars, dims, red := 0, acc := 0,
          idx := offs s + k, row := s, col := k, cols := lane } mapIn [])
        (offs (s + 1) - offs s) := by
  simp [segDenote, segRedof, hs]

/-- Buffers other than `outBuf` keep their pre-state values everywhere. -/
theorem segdenote_notmem (segments lane : Nat) (op : RedOp) (mapIn : UopExpr)
    (offs : Nat → Nat) (outBuf : Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (b i : Nat) (hb : b ≠ outBuf) :
    segDenote segments lane op mapIn offs outBuf scalars dims bufs b i =
      bufs b i := by
  simp [segDenote, hb]

/-- Empty segment (`offs (s + 1) = offs s`): the fold has length `0`, so the
stored value is the fold identity `0` — the `Sum` identity, and the section-8
totalisation of the empty `Max`/`Min` fold over `ℝ` (Rust: `-inf`/`+inf`). -/
theorem segdenote_empty (segments lane : Nat) (op : RedOp) (mapIn : UopExpr)
    (offs : Nat → Nat) (outBuf : Nat)
    (scalars : List ℝ) (dims : List (String × Nat)) (bufs : Nat → Nat → ℝ)
    (s : Nat) (hs : s < segments) (h : offs (s + 1) = offs s) :
    segDenote segments lane op mapIn offs outBuf scalars dims bufs outBuf s = 0 := by
  rw [segdenote_apply segments lane op mapIn offs outBuf scalars dims bufs s hs]
  have hlen : offs (s + 1) - offs s = 0 := by rw [h, Nat.sub_self]
  simp [hlen, redFold]

/-! ### 11. Bridge-2: `Pattern::Scan` Denotation over `ℝ`

Mirrors Rust `Pattern::Scan { rows, steps, lane, a_buf, b_buf, h_buf,
out_buf }` (`ir::uop::Pattern`, doc comment there) and its
`ir::cpu::eval_kernel` arm: per row `r` and lane `l`,
`h_t[l] = a_t[l] * h_{t-1}[l] + b_t[l]` with `h_{-1}[l] = h_buf[r, l]`,
storing every step to `out_buf[r, t, l]`. `a_buf`/`b_buf`/`out_buf` are
flat `[rows, steps, lane]` at `(r * steps + t) * lane + l`; `h_buf` is
flat `[rows, lane]` at `r * lane + l`.

Scope limits versus the Rust CPU evaluator:

- `rows`/`steps`/`lane` are already-resolved `Nat`s (cf. section 8).
  Buffers are flat (`Nat → Nat → ℝ`), so there are no shapes or dtypes.
  Rust `Scan` carries no `Expr` (`map_in`): `a`/`b`/`h` are materialised
  buffers read directly, modelled here as `bufs aBuf`/`bBuf`/`hBuf`.
- Snapshot semantics: every `a`/`b`/`h` read sees the pre-state `bufs`;
  `scanH` folds each `(r, l)` sequence over the pre-state and all results
  are formed before `out_buf` is written (Rust folds into a scratch copy
  of `out_buf`, then copies it back). Rust `validate()` rejects
  `out_buf` aliasing `a_buf`/`b_buf`/`h_buf`; here aliasing is totalised
  denotationally (reads still see the pre-state), but such kernels are
  Rust-invalid and the theorems below speak of pre-state values.
- `scanH` is total for every `t`, but `scanDenote` only stores steps
  `t < steps` (flat indices `< rows * steps * lane`); when `steps` or
  `lane` is `0` that bound is `0`, so every index keeps its pre-state
  value. Float rounding is absent over `ℝ`, as throughout this file. -/

/-- State sequence of one `(r, l)` scan lane over the pre-state buffers:
`scanH 0` is the initial state `h_{-1} = h_buf[r, l]`, and `scanH (t + 1)`
is `h_t`, the state after step `t`, i.e.
`a_t[l] * scanH t + b_t[l]` with `a`/`b` read at flat index
`(r * steps + t) * lane + l`. -/
noncomputable def scanH (steps lane aBuf bBuf hBuf : Nat)
    (bufs : Nat → Nat → ℝ) : Nat → Nat → Nat → ℝ
  | 0, r, l => bufs hBuf (r * lane + l)
  | t + 1, r, l =>
      bufs aBuf ((r * steps + t) * lane + l) *
          scanH steps lane aBuf bBuf hBuf bufs t r l +
        bufs bBuf ((r * steps + t) * lane + l)

/-- `Pattern::Scan` denotation, snapshot form (see section header): at
flat index `i = (r * steps + t) * lane + l < rows * steps * lane` of
`outBuf`, store `scanH (t + 1) r l` (every step stored); every other
buffer and index keeps its pre-state value. All reads inside `scanH`
see the pre-state `bufs`. -/
noncomputable def scanDenote (rows steps lane aBuf bBuf hBuf outBuf : Nat)
    (bufs : Nat → Nat → ℝ) : Nat → Nat → ℝ :=
  fun b i ↦
    if b = outBuf ∧ i < rows * steps * lane then
      scanH steps lane aBuf bBuf hBuf bufs
        ((i % (steps * lane)) / lane + 1) (i / (steps * lane)) (i % lane)
    else bufs b i

/-- Prefix sum `∑_{s ≤ t} v s`, defined by recursion on `t` (matching the
`scanH` recursion, so the cumsum proof needs no `Finset` reindexing). -/
noncomputable def scanPrefsum (v : Nat → ℝ) : Nat → ℝ
  | 0 => v 0
  | t + 1 => scanPrefsum v t + v (t + 1)

/-- Scan output characterization: at `(r, t, l)` with `r < rows`,
`t < steps`, `l < lane`, the denotation is `scanH (t + 1) r l`. -/
theorem scandenote_apply (rows steps lane aBuf bBuf hBuf outBuf : Nat)
    (bufs : Nat → Nat → ℝ) (r t l : Nat)
    (hr : r < rows) (ht : t < steps) (hl : l < lane) :
    scanDenote rows steps lane aBuf bBuf hBuf outBuf bufs outBuf
        ((r * steps + t) * lane + l) =
      scanH steps lane aBuf bBuf hBuf bufs (t + 1) r l := by
  have hlane : 0 < lane := by omega
  have hpos : 0 < steps * lane := Nat.mul_pos (by omega) hlane
  have hmid : t * lane + l < steps * lane := by
    calc t * lane + l < t * lane + lane := Nat.add_lt_add_left hl _
      _ = (t + 1) * lane := by ring
      _ ≤ steps * lane := by gcongr; omega
  have hi : (r * steps + t) * lane + l < rows * steps * lane := by
    calc (r * steps + t) * lane + l < (r * steps + t) * lane + lane :=
          Nat.add_lt_add_left hl _
      _ = (r * steps + t + 1) * lane := by ring
      _ ≤ rows * steps * lane := by
          have h1 : r * steps + t + 1 ≤ rows * steps := by
            calc r * steps + t + 1 ≤ r * steps + steps := by omega
              _ = (r + 1) * steps := by ring
              _ ≤ rows * steps := by gcongr; omega
          calc (r * steps + t + 1) * lane ≤ (rows * steps) * lane := by gcongr
            _ = rows * steps * lane := by ring
  have hdiv : ((r * steps + t) * lane + l) / (steps * lane) = r := by
    have hEq : (r * steps + t) * lane + l =
        r * (steps * lane) + (t * lane + l) := by ring
    rw [hEq, Nat.mul_comm r (steps * lane), Nat.mul_add_div hpos,
      Nat.div_eq_of_lt hmid, add_zero]
  have hmod : ((r * steps + t) * lane + l) % (steps * lane) = t * lane + l := by
    have hEq : (r * steps + t) * lane + l =
        (t * lane + l) + (steps * lane) * r := by ring
    rw [hEq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hmid]
  have htdecomp : (((r * steps + t) * lane + l) % (steps * lane)) / lane = t := by
    rw [hmod, Nat.mul_comm t lane, Nat.mul_add_div hlane,
      Nat.div_eq_of_lt hl, add_zero]
  have hldecomp : ((r * steps + t) * lane + l) % lane = l := by
    have hEq : (r * steps + t) * lane + l = l + lane * (r * steps + t) := by ring
    rw [hEq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hl]
  simp [scanDenote, hi, hdiv, htdecomp, hldecomp]

/-- Recurrence unfold: at `(r, t, l)` with `r < rows`, `t < steps`,
`l < lane`, the stored value is `a_t[l] * prev + b_t[l]`, where `prev`
is the initial state `h_buf[r, l]` at `t = 0` and the value stored at
`(r, t - 1, l)` otherwise. Stated via `scanH` (through
`scandenote_apply`), so each case is the definitional `scanH` unfolding. -/
theorem scandenote_step (rows steps lane aBuf bBuf hBuf outBuf : Nat)
    (bufs : Nat → Nat → ℝ) (r t l : Nat)
    (hr : r < rows) (ht : t < steps) (hl : l < lane) :
    scanDenote rows steps lane aBuf bBuf hBuf outBuf bufs outBuf
        ((r * steps + t) * lane + l) =
      bufs aBuf ((r * steps + t) * lane + l) *
        (if t = 0 then bufs hBuf (r * lane + l)
         else scanDenote rows steps lane aBuf bBuf hBuf outBuf bufs outBuf
           ((r * steps + (t - 1)) * lane + l)) +
      bufs bBuf ((r * steps + t) * lane + l) := by
  cases t with
  | zero =>
      rw [scandenote_apply rows steps lane aBuf bBuf hBuf outBuf bufs r 0 l hr ht hl]
      simp [scanH]
  | succ t =>
      have ht' : t < steps := by omega
      rw [scandenote_apply rows steps lane aBuf bBuf hBuf outBuf bufs r (t + 1) l
          hr ht hl,
        show t + 1 - 1 = t by omega,
        scandenote_apply rows steps lane aBuf bBuf hBuf outBuf bufs r t l hr ht' hl]
      simp [scanH]

/-- Buffers other than `outBuf` keep their pre-state values everywhere. -/
theorem scandenote_notmem (rows steps lane aBuf bBuf hBuf outBuf : Nat)
    (bufs : Nat → Nat → ℝ) (b i : Nat) (hb : b ≠ outBuf) :
    scanDenote rows steps lane aBuf bBuf hBuf outBuf bufs b i =
      bufs b i := by
  simp [scanDenote, hb]

/-- Indices at or beyond `rows * steps * lane` of `outBuf` keep their
pre-state values (in particular, all of `outBuf` when `steps` or `lane`
is `0`). -/
theorem scandenote_ge (rows steps lane aBuf bBuf hBuf outBuf : Nat)
    (bufs : Nat → Nat → ℝ) (i : Nat) (hi : rows * steps * lane ≤ i) :
    scanDenote rows steps lane aBuf bBuf hBuf outBuf bufs outBuf i =
      bufs outBuf i := by
  have hge : ¬ i < rows * steps * lane := by omega
  simp [scanDenote, hge]

/-- Cumulative-sum specialization: when `a` is identically `1` on the
`[rows, steps, lane]` window, the scan stores the initial state plus
the prefix sum of `b`: at `(r, t, l)` with `r < rows`, `t < steps`,
`l < lane`, `out[r, t, l] = h_buf[r, l] + ∑_{s ≤ t} b_s[l]`, with the sum
spelled `scanPrefsum`. Proved by induction on `t` via `scandenote_step`. -/
theorem scandenote_cumsum (rows steps lane aBuf bBuf hBuf outBuf : Nat)
    (bufs : Nat → Nat → ℝ) (r t l : Nat)
    (hr : r < rows) (ht : t < steps) (hl : l < lane)
    (ha : ∀ r' t' l' : Nat, bufs aBuf ((r' * steps + t') * lane + l') = 1) :
    scanDenote rows steps lane aBuf bBuf hBuf outBuf bufs outBuf
        ((r * steps + t) * lane + l) =
      bufs hBuf (r * lane + l) +
        scanPrefsum (fun s ↦ bufs bBuf ((r * steps + s) * lane + l)) t := by
  induction t with
  | zero =>
      rw [scandenote_step rows steps lane aBuf bBuf hBuf outBuf bufs r 0 l hr ht hl,
        ha r 0 l]
      simp [scanPrefsum]
  | succ t ih =>
      have ht' : t < steps := by omega
      have ih' := ih ht'
      rw [scandenote_step rows steps lane aBuf bBuf hBuf outBuf bufs r (t + 1) l
          hr ht hl, ha r (t + 1) l, show t + 1 - 1 = t by omega, ih']
      simp [scanPrefsum, add_assoc]

#print axioms kacz_sound
#print axioms cone_sound
#print axioms kron_sound
#print axioms precema_sound
#print axioms precema_nonneg
#print axioms diaginv_sound
#print axioms diaginv_bounds
#print axioms diaginv_trace
#print axioms polya_sound
#print axioms polya_cap
#print axioms axpby_sound
#print axioms lse_sound
#print axioms kernels_valid
#print axioms mapdenote_notmem
#print axioms axpbymap_sound
#print axioms redfold_redrow
#print axioms reducedenote_notmem
#print axioms reducedenote_out
#print axioms reducedenote_rowpost
#print axioms lsereduce_sound
#print axioms gemmdenote_notmem
#print axioms gemmmap_sound
#print axioms axisdenote_notmem
#print axioms axisdenote_apply
#print axioms topkbetter_trans
#print axioms topkbetter_asymm
#print axioms pickbest_spec
#print axioms topkpicks_spec
#print axioms topkpicks_length
#print axioms topkrowpicks_spec
#print axioms topkrowpicks_length
#print axioms topkdenote_val
#print axioms topkdenote_idxlt
#print axioms topkdenote_idxne
#print axioms segdenote_apply
#print axioms segdenote_notmem
#print axioms segdenote_empty
#print axioms scandenote_apply
#print axioms scandenote_step
#print axioms scandenote_notmem
#print axioms scandenote_ge
#print axioms scandenote_cumsum

end

end BauxResearch.Codegen.TensorIr
