module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Data.Nat.Basic

/-!
# Sealed Optimization Benchmark Kernel (`Setup`, `Oracle`, `Algorithm`, `UpperBound`, `LowerBound`)

Provides a uniform, quantifier-isolated Lean 4 specification interface for every optimization and
nonparametric-surrogate problem class in `BauxResearch`:

1. **Strict Information-Flow Isolation (`Setup`):**
   `Public` carries ONLY the inputs an algorithm is permitted to observe (ambient space, public
   hyperparameters, or empty for parameter-free setups). `Query`, `Reply`, and `Output` depend
   strictly on `Public`, never on hidden `Params`, `Inst`, or `Oracle`.
2. **Causal Interaction (`Algorithm`, `trace`, `run`):**
   At step `t < T`, `Algorithm.query t hist` inspects only the prefix `hist : Fin t → Reply` of
   prior oracle replies. `Oracle.answer t s q` allows step-indexed, stateful, or seed-indexed
   stochastic/adversarial oracles.
3. **Dual Completeness (`UpperBound`, `LowerBound`, `TightBound`):**
   - `UpperBound S budget`: there exists a single causal constructor `make : (u : S.Public) → ...`
     that succeeds on every valid parameter tuple, admissible instance, and admissible oracle within
     `budget p` oracle calls.
   - `LowerBound S floor`: for every causal constructor `make` and every valid `p`, any horizon
     `T < floor p` fails on some admissible `(inst, oracle)` pair.
   - `TightBound S lo hi`: certifies both `LowerBound S lo` and `UpperBound S hi` on the identical
     sealed `Setup`.
-/

namespace BauxResearch.Bench

@[expose] public section

universe u v w

/-- Step- and seed-indexed oracle mapping `(step, seed, query)` to a reply. -/
structure Oracle (Seed : Type v) (Query : Type w) (Reply : Type w) where
  answer : ℕ → Seed → Query → Reply

/-- Strictly causal, anytime query policy paired with a stopping-time output rule. -/
structure Algorithm (Query : Type w) (Reply : Type w) (Output : Type w) where
  query : (t : ℕ) → (Fin t → Reply) → Query
  output : (T : ℕ) → (Fin T → Reply) → Output

/-- Execute `a` against `o` at seed `s` for `T` oracle queries, returning the reply trace. -/
def trace {Seed : Type v} {Query Reply Output : Type w}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    (T : ℕ) → Fin T → Reply
  | 0, i => Fin.elim0 i
  | T + 1, i =>
      let prev := trace o s a T
      if h : i.val < T then
        prev ⟨i.val, h⟩
      else
        o.answer T s (a.query T prev)

/-- Output produced by `a` after `T` causal queries to `o` at seed `s`. -/
def run {Seed : Type v} {Query Reply Output : Type w}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) (T : ℕ) : Output :=
  a.output T (trace o s a T)

/-- Queries actually issued by `a` during `T` steps against `o` at seed `s`. -/
def queryAt {Seed : Type v} {Query Reply Output : Type w}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output)
    (t : ℕ) : Query :=
  a.query t (trace o s a t)

/-- Last reply received at step `T` in a trace of length `T + 1`. -/
theorem trace_last {Seed : Type v} {Query Reply Output : Type w}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) (T : ℕ) :
    trace o s a (T + 1) ⟨T, Nat.lt_succ_self T⟩ = o.answer T s (queryAt o s a T) := by
  simp [trace, queryAt]

/-- Prefix preservation: extending a trace by one step does not alter earlier replies. -/
theorem trace_prefix {Seed : Type v} {Query Reply Output : Type w}
    (o : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output)
    (T : ℕ) (i : Fin T) :
    trace o s a (T + 1) ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = trace o s a T i := by
  simp [trace, i.isLt]

/-- Indistinguishability lemma: two oracles that agree on every query issued by `a` up to `T`
produce identical traces and identical outputs. -/
theorem trace_congr {Seed : Type v} {Query Reply Output : Type w}
    (o₁ o₂ : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) :
    ∀ T : ℕ,
      (∀ t : ℕ, t < T → o₁.answer t s (queryAt o₁ s a t) = o₂.answer t s (queryAt o₁ s a t)) →
      trace o₁ s a T = trace o₂ s a T
  | 0, _ => by
      funext i
      exact Fin.elim0 i
  | T + 1, hEq => by
      have hPrev : trace o₁ s a T = trace o₂ s a T :=
        trace_congr o₁ o₂ s a T (fun t ht ↦ hEq t (Nat.lt_succ_of_lt ht))
      funext i
      by_cases hi : i.val < T
      · simp only [trace, hi, ↓reduceDIte]
        exact congrFun hPrev ⟨i.val, hi⟩
      · simp only [trace, hi, ↓reduceDIte]
        have hStep := hEq T (Nat.lt_succ_self T)
        simpa [queryAt, hPrev] using hStep

/-- Indistinguishability for final outputs after `T` queries. -/
theorem run_congr {Seed : Type v} {Query Reply Output : Type w}
    (o₁ o₂ : Oracle Seed Query Reply) (s : Seed) (a : Algorithm Query Reply Output) (T : ℕ)
    (hEq : ∀ t : ℕ, t < T →
      o₁.answer t s (queryAt o₁ s a t) = o₂.answer t s (queryAt o₁ s a t)) :
    run o₁ s a T = run o₂ s a T := by
  simp only [run, trace_congr o₁ o₂ s a T hEq]

/-- Sealed problem specification separating public algorithm inputs from hidden parameters,
instances, and oracles. -/
structure Setup where
  Public : Type u
  Params : Type u
  pub : Params → Public
  Seed : Params → Type v
  Inst : Params → Type w
  Query : Public → Type w
  Reply : Public → Type w
  Output : Public → Type w
  valid : Params → Prop
  admissible : (p : Params) → Inst p → Oracle (Seed p) (Query (pub p)) (Reply (pub p)) → Prop
  succeeds : (p : Params) → Inst p → (Seed p → Output (pub p)) → Prop

/-- Attainability (upper bound): a single causal algorithm constructor using ONLY `S.Public`
succeeds on every valid parameter tuple and every admissible `(inst, oracle)` within `budget p`
queries. -/
def UpperBound (S : Setup.{u, v, w}) (budget : S.Params → ℕ) : Prop :=
  ∃ make : (pub : S.Public) → Algorithm (S.Query pub) (S.Reply pub) (S.Output pub),
    ∀ p, S.valid p →
      ∀ inst o, S.admissible p inst o →
        S.succeeds p inst (fun s ↦ run o s (make (S.pub p)) (budget p))

/-- Impossibility (lower bound): no causal algorithm constructor using ONLY `S.Public` can succeed
on all admissible `(inst, oracle)` pairs in strictly fewer than `floor p` queries. -/
def LowerBound (S : Setup.{u, v, w}) (floor : S.Params → ℕ) : Prop :=
  ∀ make : (pub : S.Public) → Algorithm (S.Query pub) (S.Reply pub) (S.Output pub),
    ∀ p, S.valid p →
      ∀ T, T < floor p →
        ∃ inst o, S.admissible p inst o ∧
          ¬ S.succeeds p inst (fun s ↦ run o s (make (S.pub p)) T)

/-- Certified minimax tightness: matching lower and upper oracle-complexity bounds on the exact
same sealed `Setup`. -/
def TightBound (S : Setup.{u, v, w}) (lo hi : S.Params → ℕ) : Prop :=
  LowerBound S lo ∧ UpperBound S hi

/-- Link from a formal benchmark theorem to an executable BAUX IR kernel and silicon frontier. -/
structure SiliconLink where
  setupName : String
  theoremName : String
  irTarget : String
  h100Baseline : String
  deriving Repr, DecidableEq

end

end BauxResearch.Bench
