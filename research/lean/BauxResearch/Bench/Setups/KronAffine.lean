import BauxResearch.Bench.Template
import BauxResearch.Optimization.KronScreen
import BauxResearch.Optimization.LogCov

/-!
# Sealed Setups for Two-Sided Kronecker Conditioning and Polar Impossibility

Defines the quantifier-isolated benchmark specifications for `KronScreen` and `LogCov`:

* `kronSpec`: Given only the public dyadic log-dimension `k` (`n = 2^k`), an algorithm queries
  a hidden `GL(n) × GL(n)`-transformed Kronecker frame, a streaming Bayesian precision matrix,
  and a target spike direction, and must recover the exact invariant logit, a strictly SPD
  precision matrix, and an orthogonal `k`-stage dyadic butterfly aligning the spike to `e₀`.
* `polarSpec`: Given only the public factor dimension `m` (`n = m²`), an algorithm queries
  entries of a hidden target vector and outputs a rank-1 separable Kronecker factor `(a, b)`;
  succeeds if either the `O(2) × O(2)` polar map preserves anisotropic logits or `(a ⊗ b)` breaks
  the `1 / m` Bell-state alignment ceiling.
-/

namespace BauxResearch.Bench.KronAffine

noncomputable section

open Matrix BauxResearch.Bench BauxResearch.Optimization
open scoped MatrixOrder

/-- Hidden parameter tuple for `kronSpec`: dyadic log-dimension `k`, decay `rho`, damping `lam`. -/
structure KronParam where
  k : ℕ
  rho : ℝ
  lam : ℝ

/-- Hidden instance for `kronSpec` at ambient dimension `2 ^ k`. -/
structure KronInst (k : ℕ) where
  A : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  Ai : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  B : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  Bi : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  G : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  Sui : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  Mvi : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  S0 : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  Mv : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  u : Fin (2 ^ k) → ℝ
  v : Fin (2 ^ k) → ℝ

/-- Typed oracle replies for `kronSpec`: transformed Kronecker frame, precision, and spike. -/
inductive KronReply (k : ℕ) where
  | frame (G' Sui' Mvi' : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ) (u' v' : Fin (2 ^ k) → ℝ)
  | prec (S : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ)
  | dir (w : Fin (2 ^ k) → ℝ)

/-- Output bundle returned by a `kronSpec` algorithm. -/
structure KronOut (k : ℕ) where
  logit : ℝ
  prec : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ
  rot : Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℝ

/-- Sealed setup for `GL(2^k) × GL(2^k)` Kronecker conditioning, streaming SPD precision,
and `k`-stage orthogonal dyadic butterfly rotation. -/
def kronSpec : Setup.{0, 0, 0} where
  Public := ℕ
  Params := KronParam
  pub p := p.k
  Seed _ := Unit
  Inst p := KronInst p.k
  Query _ := Fin 3
  Reply k := KronReply k
  Output k := KronOut k
  valid p := 0 ≤ p.rho ∧ 0 < p.lam
  admissible p inst o :=
    inst.Ai * inst.A = 1 ∧
    inst.Bi * inst.B = 1 ∧
    inst.S0.PosSemidef ∧
    inst.Mv.PosSemidef ∧
    (∀ t s, o.answer t s 0 = KronReply.frame
      (inst.A * inst.G * inst.Bᵀ)
      (inst.Aiᵀ * inst.Sui * inst.Ai)
      (inst.Biᵀ * inst.Mvi * inst.Bi)
      (inst.A *ᵥ inst.u)
      (inst.B *ᵥ inst.v)) ∧
    (∀ t s, o.answer t s 1 =
      KronReply.prec (p.rho • inst.S0 + inst.Mv + p.lam • (1 : Matrix _ _ ℝ))) ∧
    (∀ t s, o.answer t s 2 = KronReply.dir inst.v)
  succeeds p inst out :=
    let res := out ()
    res.logit = inst.u ⬝ᵥ ((inst.Sui * inst.G * inst.Mvi) *ᵥ inst.v) ∧
    res.prec.PosDef ∧
    (res.rotᵀ * res.rot = 1 ∧ res.rot * res.rotᵀ = 1) ∧
    res.rot *ᵥ inst.v = Real.sqrt (inst.v ⬝ᵥ inst.v) • Pi.single (0 : Fin (2 ^ p.k)) 1

/-- Exact query budget for `kronSpec`: 3 oracle calls (frame, precision, spike direction). -/
def kronBudget (_ : KronParam) : ℕ := 3

/-- Parameter tuple for `polarSpec`: factor dimension `m` (`n = m²`) and query horizon `cap`. -/
structure PolarParam where
  m : ℕ
  cap : ℕ

/-- Hidden instance for `polarSpec`: anisotropic scaling test and entangled Bell spike. -/
structure PolarInst (m : ℕ) where
  A : Matrix (Fin 2) (Fin 2) ℝ
  polG : Matrix (Fin 2) (Fin 2) ℝ
  probe : Fin 2 → ℝ
  target : Fin m × Fin m → ℝ

/-- Rank-1 separable Kronecker factor output `(a, b)` for `polarSpec`. -/
structure PolarOut (m : ℕ) where
  a : Fin m → ℝ
  b : Fin m → ℝ

/-- Sealed setup for anisotropic polar non-invariance and separable Kronecker Bell-state
blindness: no finite query horizon suffices for polar or rank-1 Kronecker surrogates. -/
def polarSpec : Setup.{0, 0, 0} where
  Public := ℕ
  Params := PolarParam
  pub p := p.m
  Seed _ := Unit
  Inst p := PolarInst p.m
  Query m := Fin m × Fin m
  Reply _ := ℝ
  Output m := PolarOut m
  valid p := 0 < p.m
  admissible p inst o :=
    inst.A = Matrix.diagonal ![1, 2] ∧
    inst.polG = 1 ∧
    inst.probe = ![0, 1] ∧
    inst.target = LogCov.bellVec p.m ∧
    (∀ t s q, o.answer t s q = inst.target q)
  succeeds p inst out :=
    let res := out ()
    ((inst.A *ᵥ inst.probe) ⬝ᵥ (inst.polG *ᵥ (inst.A *ᵥ inst.probe)) =
      inst.probe ⬝ᵥ (inst.polG *ᵥ inst.probe)) ∨
    (res.a ⬝ᵥ res.a = 1 ∧
      res.b ⬝ᵥ res.b = 1 ∧
      1 / (p.m : ℝ) <
        ((fun idx : Fin p.m × Fin p.m ↦ res.a idx.1 * res.b idx.2) ⬝ᵥ inst.target) ^ 2)

/-- Unconditional query-horizon floor for `polarSpec` (impossible for every `T < p.cap`). -/
def polarFloor (p : PolarParam) : ℕ := p.cap

end
end BauxResearch.Bench.KronAffine
