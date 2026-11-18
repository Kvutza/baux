module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Verified equality saturation, asynchronous references, and boundary-cut composition

This module formalizes three compiler soundness pillars backing `baux::ir` and `plan.rs`:
1. Algebraic equality saturation soundness over pure functional `Rexpr` expressions
   (`EquiForge`, arXiv:2609.12330): every identity, commutativity, associativity, fused
   multiply-add, reciprocal square-root, and `let`-sharing rewrite preserves denotational
   semantics over `Real`.
2. Operational safety of asynchronous producer-consumer references (`Tawa`, arXiv:2510.14719)
   and ring-buffered epoch reuse (`Obaleth`, arXiv:2611.18145): mutual exclusion `¬(full ∧ empty)`,
   overwrite freedom before `consumed`, and multi-slot ring separation.
3. Megakernel boundary-cut composition (`One Megakernel is Not Enough`, arXiv:2610.35336):
   exact contiguous cover count `2 * 3^(n - 1)`, fusion break-even `S > F`, bandwidth-shared
   rate conservation `Q_tot * min(1, B / Q_tot) ≤ B`, and serial admission deadlock freedom.
-/

@[expose] public section

namespace BauxResearch.Semantics.Flow

/-! ## 1. Pure functional expression rewrites (`ir/egraph.rs`) -/

/-- Pure functional scalar expression mirroring `baux::ir::Expr`. -/
inductive Rexpr where
  | const (v : ℝ)
  | var (id : ℕ)
  | neg (x : Rexpr)
  | add (a b : Rexpr)
  | sub (a b : Rexpr)
  | mul (a b : Rexpr)
  | div (a b : Rexpr)
  | fma (a b c : Rexpr)
  | sqrt (x : Rexpr)
  | rsqrt (x : Rexpr)
  | letIn (id : ℕ) (rhs body : Rexpr)

/-- Denotational real-valued semantics of `Rexpr` under environment `env`. -/
noncomputable def eval (env : ℕ → ℝ) : Rexpr → ℝ
  | .const v => v
  | .var id => env id
  | .neg x => -(eval env x)
  | .add a b => eval env a + eval env b
  | .sub a b => eval env a - eval env b
  | .mul a b => eval env a * eval env b
  | .div a b => eval env a / eval env b
  | .fma a b c => eval env a * eval env b + eval env c
  | .sqrt x => Real.sqrt (eval env x)
  | .rsqrt x => (Real.sqrt (eval env x))⁻¹
  | .letIn id rhs body =>
      let v := eval env rhs
      eval (fun k ↦ if k = id then v else env k) body

/-- Two expressions are semantically equivalent iff they agree on all environments. -/
def Equiv (a b : Rexpr) : Prop :=
  ∀ env, eval env a = eval env b

theorem equiv_refl (a : Rexpr) : Equiv a a := fun _ ↦ rfl

theorem equiv_symm {a b : Rexpr} (h : Equiv a b) : Equiv b a := fun env ↦ (h env).symm

theorem equiv_trans {a b c : Rexpr} (h1 : Equiv a b) (h2 : Equiv b c) : Equiv a c :=
  fun env ↦ (h1 env).trans (h2 env)

theorem add_sound (a : Rexpr) : Equiv (.add a (.const 0)) a := by
  intro env; simp [eval]

theorem zero_sound (a : Rexpr) : Equiv (.add (.const 0) a) a := by
  intro env; simp [eval]

theorem mul_sound (a : Rexpr) : Equiv (.mul a (.const 1)) a := by
  intro env; simp [eval]

theorem one_sound (a : Rexpr) : Equiv (.mul (.const 1) a) a := by
  intro env; simp [eval]

theorem mul_zero (a : Rexpr) : Equiv (.mul a (.const 0)) (.const 0) := by
  intro env; simp [eval]

theorem zero_mul (a : Rexpr) : Equiv (.mul (.const 0) a) (.const 0) := by
  intro env; simp [eval]

theorem sub_sound (a : Rexpr) : Equiv (.sub a (.const 0)) a := by
  intro env; simp [eval]

theorem sub_self (a : Rexpr) : Equiv (.sub a a) (.const 0) := by
  intro env; simp [eval]

theorem div_sound (a : Rexpr) : Equiv (.div a (.const 1)) a := by
  intro env; simp [eval]

theorem neg_sound (a : Rexpr) : Equiv (.neg (.neg a)) a := by
  intro env; simp [eval]

theorem comm_add (a b : Rexpr) : Equiv (.add a b) (.add b a) := by
  intro env; simp [eval, add_comm]

theorem comm_mul (a b : Rexpr) : Equiv (.mul a b) (.mul b a) := by
  intro env; simp [eval, mul_comm]

theorem assoc_add (a b c : Rexpr) :
    Equiv (.add (.add a b) c) (.add a (.add b c)) := by
  intro env; simp [eval, add_assoc]

theorem assoc_mul (a b c : Rexpr) :
    Equiv (.mul (.mul a b) c) (.mul a (.mul b c)) := by
  intro env; simp [eval, mul_assoc]

theorem fma_sound (a b c : Rexpr) :
    Equiv (.add (.mul a b) c) (.fma a b c) := by
  intro env; simp [eval]

theorem fma_comm (a b c : Rexpr) :
    Equiv (.add c (.mul a b)) (.fma a b c) := by
  intro env; simp [eval, add_comm]

theorem div_sqrt (a x : Rexpr) :
    Equiv (.div a (.sqrt x)) (.mul a (.rsqrt x)) := by
  intro env; simp [eval, div_eq_mul_inv]

theorem one_div (x : Rexpr) :
    Equiv (.div (.const 1) (.sqrt x)) (.rsqrt x) := by
  intro env; simp [eval, one_div]

/-- Hoisting a pure subexpression into `letIn` preserves denotational semantics when `id` is
    bound to `rhs` and substituted for `var id`. -/
def subst (id : ℕ) (rhs : Rexpr) : Rexpr → Rexpr
  | .const v => .const v
  | .var k => if k = id then rhs else .var k
  | .neg x => .neg (subst id rhs x)
  | .add a b => .add (subst id rhs a) (subst id rhs b)
  | .sub a b => .sub (subst id rhs a) (subst id rhs b)
  | .mul a b => .mul (subst id rhs a) (subst id rhs b)
  | .div a b => .div (subst id rhs a) (subst id rhs b)
  | .fma a b c => .fma (subst id rhs a) (subst id rhs b) (subst id rhs c)
  | .sqrt x => .sqrt (subst id rhs x)
  | .rsqrt x => .rsqrt (subst id rhs x)
  | .letIn k r b =>
      if k = id then .letIn k (subst id rhs r) b
      else .letIn k (subst id rhs r) (subst id rhs b)

/-- Freshness predicate: variable `id` does not appear free in `e`. -/
def freeIn (id : ℕ) : Rexpr → Prop
  | .const _ => False
  | .var k => k = id
  | .neg x => freeIn id x
  | .add a b => freeIn id a ∨ freeIn id b
  | .sub a b => freeIn id a ∨ freeIn id b
  | .mul a b => freeIn id a ∨ freeIn id b
  | .div a b => freeIn id a ∨ freeIn id b
  | .fma a b c => freeIn id a ∨ freeIn id b ∨ freeIn id c
  | .sqrt x => freeIn id x
  | .rsqrt x => freeIn id x
  | .letIn k r b => freeIn id r ∨ (k ≠ id ∧ freeIn id b)

theorem eval_eq {e : Rexpr} {env₁ env₂ : ℕ → ℝ}
    (h : ∀ k, freeIn k e → env₁ k = env₂ k) : eval env₁ e = eval env₂ e := by
  induction e generalizing env₁ env₂ with
  | const v => rfl
  | var k => exact h k rfl
  | neg x ih => simp [eval, ih (fun k hk ↦ h k hk)]
  | add a b iha ihb =>
      simp [eval, iha (fun k hk ↦ h k (Or.inl hk)), ihb (fun k hk ↦ h k (Or.inr hk))]
  | sub a b iha ihb =>
      simp [eval, iha (fun k hk ↦ h k (Or.inl hk)), ihb (fun k hk ↦ h k (Or.inr hk))]
  | mul a b iha ihb =>
      simp [eval, iha (fun k hk ↦ h k (Or.inl hk)), ihb (fun k hk ↦ h k (Or.inr hk))]
  | div a b iha ihb =>
      simp [eval, iha (fun k hk ↦ h k (Or.inl hk)), ihb (fun k hk ↦ h k (Or.inr hk))]
  | fma a b c iha ihb ihc =>
      simp [eval,
        iha (fun k hk ↦ h k (Or.inl hk)),
        ihb (fun k hk ↦ h k (Or.inr (Or.inl hk))),
        ihc (fun k hk ↦ h k (Or.inr (Or.inr hk)))]
  | sqrt x ih => simp [eval, ih (fun k hk ↦ h k hk)]
  | rsqrt x ih => simp [eval, ih (fun k hk ↦ h k hk)]
  | letIn k r b ihr ihb =>
      have hr : eval env₁ r = eval env₂ r := ihr (fun j hj ↦ h j (Or.inl hj))
      simp only [eval, hr]
      apply ihb
      intro j hj
      by_cases hjk : j = k
      · simp [hjk]
      · simp [hjk, h j (Or.inr ⟨Ne.symm hjk, hj⟩)]

/-- Soundness of common-subexpression hoisting into `Expr::Let` when `rhs` is closed w.r.t.
    inner binders shadowed by `body`. -/
theorem let_sound (id : ℕ) (rhs body : Rexpr) (hclosed : ∀ k, ¬ freeIn k rhs) :
    Equiv (.letIn id rhs body) (subst id rhs body) := by
  intro env
  induction body generalizing env with
  | const v => rfl
  | var k =>
      by_cases hk : k = id
      · subst hk; simp [eval, subst]
      · simp [eval, subst, hk]
  | neg x ih => simp [eval, subst, ← ih env]
  | add a b iha ihb => simp [eval, subst, ← iha env, ← ihb env]
  | sub a b iha ihb => simp [eval, subst, ← iha env, ← ihb env]
  | mul a b iha ihb => simp [eval, subst, ← iha env, ← ihb env]
  | div a b iha ihb => simp [eval, subst, ← iha env, ← ihb env]
  | fma a b c iha ihb ihc => simp [eval, subst, ← iha env, ← ihb env, ← ihc env]
  | sqrt x ih => simp [eval, subst, ← ih env]
  | rsqrt x ih => simp [eval, subst, ← ih env]
  | letIn k r b ihr ihb =>
      have hr : eval (fun j ↦ if j = id then eval env rhs else env j) r =
          eval env (subst id rhs r) := ihr env
      by_cases hkid : k = id
      · subst hkid
        simp only [eval, subst, ↓reduceIte, hr]
        apply eval_eq
        intro j _
        by_cases hjk : j = k <;> simp [hjk]
      · simp only [eval, subst, hkid, ↓reduceIte, hr]
        have hrhs :
            eval (fun j ↦ if j = k then eval env (subst id rhs r) else env j) rhs =
              eval env rhs := eval_eq (fun j hj ↦ False.elim (hclosed j hj))
        have hswap :
            eval (fun j ↦ if j = k then eval env (subst id rhs r)
              else if j = id then eval env rhs else env j) b =
            eval (fun j ↦ if j = id then eval (fun m ↦ if m = k then
              eval env (subst id rhs r) else env m) rhs
              else if j = k then eval env (subst id rhs r) else env j) b := by
          apply eval_eq
          intro j _
          by_cases hjk : j = k
          · simp [hjk, hkid]
          · by_cases hjid : j = id
            · simp [hjid, Ne.symm hkid, hrhs]
            · simp [hjk, hjid]
        rw [hswap]
        exact ihb (fun j ↦ if j = k then eval env (subst id rhs r) else env j)

/-! ## 2. Asynchronous references (`Tawa`, arXiv:2510.14719; `Obaleth`, arXiv:2611.18145) -/

/-- Asynchronous reference barrier state `(full, empty)` from Tawa Fig. 4. -/
structure ArefState where
  full : Bool
  empty : Bool
  deriving DecidableEq, Repr

/-- Initial state: empty buffer ready for producer `put` (`F = 0, E = 1`). -/
def ArefState.init : ArefState := ⟨false, true⟩

/-- Operational transitions mirroring `code/aref_semantics.tex`. -/
inductive ArefOp where
  | put
  | get
  | consumed
  deriving DecidableEq, Repr

/-- Single-step guarded operational transition (returns `none` if blocked). -/
def ArefState.step (s : ArefState) : ArefOp → Option ArefState
  | .put => if s.empty then some ⟨true, false⟩ else none
  | .get => if s.full then some ⟨false, false⟩ else none
  | .consumed => if !s.full && !s.empty then some ⟨false, true⟩ else none

/-- Mutual exclusion invariant: a buffer is never simultaneously full and empty. -/
def ArefState.mutex (s : ArefState) : Prop :=
  ¬ (s.full = true ∧ s.empty = true)

theorem aref_mutex : ArefState.init.mutex := by
  simp [ArefState.init, ArefState.mutex]

theorem aref_step {s s' : ArefState} {op : ArefOp}
    (h : s.step op = some s') : s'.mutex := by
  cases op <;> simp [ArefState.step] at h
  · rcases h with ⟨_, rfl⟩; simp [ArefState.mutex]
  · rcases h with ⟨_, rfl⟩; simp [ArefState.mutex]
  · rcases h with ⟨_, rfl⟩; simp [ArefState.mutex]

/-- Producer cannot overwrite after `put` until `get` and `consumed` release the slot. -/
theorem aref_put {s s1 : ArefState} (h1 : s.step .put = some s1) :
    s1.step .put = none := by
  simp [ArefState.step] at h1
  rcases h1 with ⟨_, rfl⟩
  simp [ArefState.step]

/-- Producer cannot overwrite while consumer holds the buffer (between `get` and `consumed`). -/
theorem aref_consume {s s1 : ArefState} (h1 : s.step .get = some s1) :
    s1.step .put = none := by
  simp [ArefState.step] at h1
  rcases h1 with ⟨_, rfl⟩
  simp [ArefState.step]

/-- Consumer cannot read an empty slot before `put`. -/
theorem aref_no : ArefState.init.step .get = none := rfl

/-- Multi-slot ring reuse separation (`Obaleth`, arXiv:2611.18145 `wait(t, iteration=i, reuse=P)`):
    two epochs `i < j` with `j - i < P` never map to the same ring slot `mod P`. -/
theorem ring_disjoint {i j P : ℕ} (hlt : i < j) (hsep : j - i < P) :
    i % P ≠ j % P := by
  intro heq
  have hdvd : P ∣ j - i := by
    have h1 := Nat.div_add_mod i P
    have h2 := Nat.div_add_mod j P
    have hq : i / P ≤ j / P := Nat.div_le_div_right (Nat.le_of_lt hlt)
    refine ⟨j / P - i / P, ?_⟩
    rw [Nat.mul_sub_left_distrib]
    omega
  have hpos : 0 < j - i := Nat.sub_pos_of_lt hlt
  have hle : P ≤ j - i := Nat.le_of_dvd hpos hdvd
  omega

/-! ## 3. Megakernel boundary-cut composition (`arXiv:2610.35336`) -/

/-- Exact count of contiguous backend-assigned covers over `n ≥ 1` ordered region groups:
    the first group chooses 2 backends, each subsequent group either joins the previous
    region (1 choice) or starts a new region with 2 backend choices (3 choices total). -/
def coverCount : ℕ → ℕ
  | 0 => 0
  | 1 => 2
  | n + 2 => 3 * coverCount (n + 1)

theorem cover_formula (n : ℕ) (hn : 1 ≤ n) : coverCount n = 2 * 3 ^ (n - 1) := by
  induction n with
  | zero => omega
  | succ k ih =>
      cases k with
      | zero => simp [coverCount]
      | succ m =>
          have hm : 1 ≤ m + 1 := by omega
          simp only [coverCount, Nat.add_sub_cancel]
          rw [ih hm]
          have hsub : m + 1 - 1 = m := by omega
          rw [hsub]
          ring

/-- Exact fusion break-even inequality (`arXiv:2610.35336` Section 6):
    making a region persistent with fixed cost `F` and batch savings `S` strictly beats
    conventional execution `T_conv` iff `F < S`. -/
theorem cut_iff (T_conv S F : ℝ) :
    T_conv - S + F < T_conv ↔ F < S := by
  constructor <;> intro h <;> linarith

/-- Shared memory-bandwidth pacing rate from Algorithm 1 (`Simulate`):
    `rate = min(1, B / Q_tot)`. Total delivered bandwidth never exceeds device cap `B`. -/
noncomputable def sharedRate (B Q_tot : ℝ) : ℝ :=
  min 1 (B / Q_tot)

theorem shared_pos {B Q_tot : ℝ} (hB : 0 < B) (hQ : 0 < Q_tot) :
    0 < sharedRate B Q_tot := by
  unfold sharedRate
  exact lt_min zero_lt_one (div_pos hB hQ)

theorem shared_one (B Q_tot : ℝ) : sharedRate B Q_tot ≤ 1 :=
  min_le_left _ _

theorem bw_sound {B Q_tot : ℝ} (hQ : 0 < Q_tot) :
    Q_tot * sharedRate B Q_tot ≤ B := by
  unfold sharedRate
  have hle : min 1 (B / Q_tot) ≤ B / Q_tot := min_le_right _ _
  have hmul : Q_tot * min 1 (B / Q_tot) ≤ Q_tot * (B / Q_tot) :=
    mul_le_mul_of_nonneg_left hle (le_of_lt hQ)
  have hcancel : Q_tot * (B / Q_tot) = B := mul_div_cancel₀ B (ne_of_gt hQ)
  linarith

/-- Serial admission safety: if every region in a serial cover fits within `totalCta`,
    executing regions sequentially admits every region and restores `freeCta = totalCta`. -/
def serialAdmit (totalCta : ℕ) (reqs : List ℕ) : Option ℕ :=
  reqs.foldlM
    (fun free req ↦
      if req ≤ free then
        let afterAdmit := free - req
        some (afterAdmit + req)
      else none)
    totalCta

theorem serial_safe (totalCta : ℕ) (reqs : List ℕ)
    (hfit : ∀ r ∈ reqs, r ≤ totalCta) :
    serialAdmit totalCta reqs = some totalCta := by
  unfold serialAdmit
  induction reqs with
  | nil => rfl
  | cons r rs ih =>
      have hr : r ≤ totalCta := hfit r (by simp)
      have hrs : ∀ x ∈ rs, x ≤ totalCta := fun x hx ↦ hfit x (by simp [hx])
      simp only [List.foldlM_cons, hr, ↓reduceIte, bind, Option.bind]
      have hrest : totalCta - r + r = totalCta := Nat.sub_add_cancel hr
      rw [hrest]
      exact ih hrs

#print axioms let_sound
#print axioms aref_step
#print axioms ring_disjoint
#print axioms cover_formula
#print axioms bw_sound
#print axioms serial_safe

end BauxResearch.Semantics.Flow
