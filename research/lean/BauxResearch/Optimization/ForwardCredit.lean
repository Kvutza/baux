module

public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-!
# Forward Credit, Depth Composition, Causal Decomposition, and Nonnormal Stability

Formalizes forward-only credit assignment across opaque operator graphs (no reverse-mode
backward tape):

1. **Local Gauss–Newton / DTP Pullback Alignment & Descent (`dtp_id`, `dtp_align`, `dtp_descent`):**
   For any local Jacobian `J` and approximate local right-inverse `G`, proves that
   `‖(J G - I) r‖ ≤ ε ‖r‖` (`ε < 1`) guarantees strict chain-rule alignment and descent
   `(Jᵀ r) ⬝ᵥ (G r) ≥ (1 - ε) ‖r‖² > 0`.
2. **Depth Composition & Residual Conditioning Stability (`dtp_chain`, `dtp_depth`):**
   Proves `(J₂ J₁)(G₁ G₂) - I = (J₂ G₂ - I) + J₂ (J₁ G₁ - I) G₂` and `(1 + c / L)^L ≤ exp(c)`.
3. **Same-Token vs. Cross-Token Causal Split & Dyadic Prefix Bound (`causal_split`, `causal_gap`,
   `tree_credit`):**
   Decomposes any causal sequence operator's credit into same-token plus cross-token terms,
   gives a pure cross-token separation witness with zero same-token alignment, and bounds any
   causal prefix `t < 2^k` by `k` dyadic summary blocks.
4. **Nonnormal Numerical-Range Stability & Similarity Depth Bound (`crouz_descent`, `zero_range`,
   `resid_range`, `nonnorm_gap`, `sim_depth`):**
   Connects Crouzeix's bound (`#325`) to `dtp_descent`, proves the `0 ∈ W(A)` polynomial
   obstruction, proves numerical-radius accretivity `w(R) < 1 ⇒ 0 ∉ W(I + R)` with a strict
   `2 × 2` nilpotent witness (`‖R‖ = 3/2 > 1`, `w(R) = 3/4 < 1`), and proves single-factor
   depth stability `‖T^L x‖² ≤ (c₁ c₂ ρ^L)² ‖x‖²` under similarity.
5. **Tree Credit Survival vs. Extinction Threshold (`ks_survive`, `ks_decay`):**
   Proves uniform depth-independent second-moment boundedness `treeVar b lam ℓ ≤ 1 + (1 - λ²) / (b λ² - 1)`
   above the Kesten–Stigum threshold `b λ² > 1` (`#229`) and geometric SNR decay below it.
6. **mHC Doubly-Stochastic Conservation, EM Posterior Routing, and Residual Contraction
   (`mhc_conserve`, `em_credit`, `em_ascent`, `mup_contract`):**
   Proves exact depth-independent telescoping of column-stochastic (hence Sinkhorn doubly-stochastic)
   multi-stream hyper-connections, exact first-order equivalence and global monotone ascent of
   exponentially tilted EM posterior responsibilities for softmax attention and routed MoE, and
   exact `1 - ρ²` descent alignment for one-step forward residual inversion `G = I - R`.
-/

namespace BauxResearch.Optimization.ForwardCredit

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. Representation-Agnostic Local Inverse Pullback Alignment & Descent -/

/-- Exact residual-space pullback identity for any local Jacobian `J` and approximate inverse `G`:
`(J (G r)) ⬝ᵥ r = r ⬝ᵥ r + ((J G - I) r) ⬝ᵥ r`. -/
theorem dtp_id {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (J : Matrix m n ℝ) (G : Matrix n m ℝ) (r : m → ℝ) :
    (J *ᵥ (G *ᵥ r)) ⬝ᵥ r = r ⬝ᵥ r + ((J * G - 1) *ᵥ r) ⬝ᵥ r := by
  have hSub : (J * G - 1) *ᵥ r = J *ᵥ (G *ᵥ r) - r := by
    rw [Matrix.sub_mulVec, Matrix.mulVec_mulVec, Matrix.one_mulVec]
  rw [hSub, sub_dotProduct]
  ring

/-- Exact equivalence between true chain-rule alignment `(Jᵀ r) ⬝ᵥ (G r)` and forward residual
alignment `(J (G r)) ⬝ᵥ r`. -/
theorem dtp_align {m n : Type*} [Fintype m] [Fintype n]
    (J : Matrix m n ℝ) (G : Matrix n m ℝ) (r : m → ℝ) :
    (Jᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r) = (J *ᵥ (G *ᵥ r)) ⬝ᵥ r := by
  calc
    (Jᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r) = (r ᵥ* J) ⬝ᵥ (G *ᵥ r) := by rw [Matrix.mulVec_transpose]
    _ = r ⬝ᵥ (J *ᵥ (G *ᵥ r)) := (Matrix.dotProduct_mulVec r J (G *ᵥ r)).symm
    _ = (J *ᵥ (G *ᵥ r)) ⬝ᵥ r := dotProduct_comm _ _

/-- Guaranteed strict descent for any opaque block under `ε`-accurate local right-inverse `G`:
if `‖(J G - I) r‖² ≤ ε² ‖r‖²` with `0 ≤ ε`, then `(Jᵀ r) ⬝ᵥ (G r) ≥ (1 - ε) ‖r‖²`. -/
theorem dtp_descent {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (J : Matrix m n ℝ) (G : Matrix n m ℝ) (r : m → ℝ) {ε : ℝ} (hε : 0 ≤ ε)
    (hErr : ((J * G - 1) *ᵥ r) ⬝ᵥ ((J * G - 1) *ᵥ r) ≤ ε ^ 2 * (r ⬝ᵥ r)) :
    (1 - ε) * (r ⬝ᵥ r) ≤ (Jᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r) := by
  rw [dtp_align, dtp_id]
  set e : m → ℝ := (J * G - 1) *ᵥ r
  have hCS : (e ⬝ᵥ r) ^ 2 ≤ (e ⬝ᵥ e) * (r ⬝ᵥ r) := by
    simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ e r
  have hr0 : 0 ≤ r ⬝ᵥ r := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (r i)
  have hSq : (e ⬝ᵥ r) ^ 2 ≤ (ε * (r ⬝ᵥ r)) ^ 2 := by
    calc (e ⬝ᵥ r) ^ 2 ≤ (e ⬝ᵥ e) * (r ⬝ᵥ r) := hCS
      _ ≤ (ε ^ 2 * (r ⬝ᵥ r)) * (r ⬝ᵥ r) := mul_le_mul_of_nonneg_right hErr hr0
      _ = (ε * (r ⬝ᵥ r)) ^ 2 := by ring
  have hBound : -(ε * (r ⬝ᵥ r)) ≤ e ⬝ᵥ r := by
    have hAbs : |e ⬝ᵥ r| ≤ |ε * (r ⬝ᵥ r)| := sq_le_sq.mp hSq
    rw [abs_of_nonneg (mul_nonneg hε hr0)] at hAbs
    exact (abs_le.mp hAbs).1
  linarith

/-! ### 2. Depth Composition and Residual Conditioning Stability -/

/-- Exact two-block inverse error composition identity:
`(J₂ J₁) (G₁ G₂) - I = (J₂ G₂ - I) + J₂ (J₁ G₁ - I) G₂`. -/
theorem dtp_chain {m k n : Type*} [Fintype m] [Fintype k] [Fintype n]
    [DecidableEq m] [DecidableEq k]
    (J2 : Matrix m k ℝ) (J1 : Matrix k n ℝ) (G1 : Matrix n k ℝ) (G2 : Matrix k m ℝ) :
    (J2 * J1) * (G1 * G2) - 1 = (J2 * G2 - 1) + J2 * (J1 * G1 - 1) * G2 := by
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one]
  simp only [Matrix.mul_assoc]
  abel

/-- Residual `1/L` conditioning depth stability: for any `c ≥ 0` and `L ≥ 1`, compounding per-layer
condition factor `1 + c / L` across `L` layers remains uniformly bounded by `exp(c)`. -/
theorem dtp_depth {c : ℝ} (hc : 0 ≤ c) {L : ℕ} (hL : 0 < L) :
    (1 + c / (L : ℝ)) ^ L ≤ Real.exp c := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have h1 : 1 + c / (L : ℝ) ≤ Real.exp (c / (L : ℝ)) := by
    linarith [Real.add_one_le_exp (c / (L : ℝ))]
  have hNonneg : 0 ≤ 1 + c / (L : ℝ) := by positivity
  calc
    (1 + c / (L : ℝ)) ^ L ≤ (Real.exp (c / (L : ℝ))) ^ L := pow_le_pow_left₀ hNonneg h1 L
    _ = Real.exp ((L : ℝ) * (c / (L : ℝ))) := (Real.exp_nat_mul _ L).symm
    _ = Real.exp c := by field_simp [hLpos.ne']

/-! ### 3. Exact Same-Token vs. Cross-Token Causal Decomposition and Dyadic Prefix Bound -/

/-- Exact same-token vs. cross-token decomposition for any causal sequence operator
(`J t s = 0` whenever `t < s`): total credit at position `s` splits identically into
same-token credit `(J s s)ᵀ r_s` plus strict future cross-token credit `∑_{t > s} (J t s)ᵀ r_t`. -/
theorem causal_split {T : ℕ} {d : Type*} [Fintype d]
    (J : Fin T → Fin T → Matrix d d ℝ)
    (hCaus : ∀ t s : Fin T, t < s → J t s = 0)
    (r : Fin T → d → ℝ) (s : Fin T) :
    ∑ t : Fin T, (J t s)ᵀ *ᵥ r t =
      (J s s)ᵀ *ᵥ r s +
        ∑ t ∈ Finset.univ.filter (fun t : Fin T ↦ s < t), (J t s)ᵀ *ᵥ r t := by
  classical
  have hPart : (Finset.univ : Finset (Fin T)) =
      Finset.univ.filter (fun t : Fin T ↦ t ≤ s) ∪
      Finset.univ.filter (fun t : Fin T ↦ s < t) := by
    ext t
    simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff]
    exact le_or_gt t s
  have hDisj : Disjoint (Finset.univ.filter (fun t : Fin T ↦ t ≤ s))
      (Finset.univ.filter (fun t : Fin T ↦ s < t)) := by
    rw [Finset.disjoint_filter]
    intro t _ hle hgt
    exact not_lt.mpr hle hgt
  conv_lhs => rw [hPart]
  rw [Finset.sum_union hDisj]
  congr 1
  exact Finset.sum_eq_single s
    (fun t ht hts ↦ by
      have hlt : t < s := lt_of_le_of_ne (Finset.mem_filter.mp ht).2 hts
      rw [hCaus t s hlt, Matrix.transpose_zero, Matrix.zero_mulVec])
    (fun hs ↦ (hs (Finset.mem_filter.mpr ⟨Finset.mem_univ s, le_rfl⟩)).elim)

/-- Pure cross-token separation witness (`T = 2`): when token `1` copies token `0`
(`J 1 0 = I`, `J 0 0 = 0`, `J 1 1 = 0`) with nonzero residual `r 1 = v`, every purely
token-local credit rule gets zero alignment while the true causal credit has energy `‖v‖² > 0`. -/
theorem causal_gap {d : Type*} [Fintype d] [DecidableEq d] (v : d → ℝ) (hv : 0 < v ⬝ᵥ v) :
    let J : Fin 2 → Fin 2 → Matrix d d ℝ :=
      fun t s ↦ if t = 1 ∧ s = 0 then 1 else 0
    let r : Fin 2 → d → ℝ := fun t ↦ if t = 1 then v else 0
    let gTot : d → ℝ := ∑ t : Fin 2, (J t 0)ᵀ *ᵥ r t
    let gLoc : d → ℝ := (J 0 0)ᵀ *ᵥ r 0
    gLoc = 0 ∧ gTot = v ∧ gTot ⬝ᵥ gLoc = 0 ∧ 0 < gTot ⬝ᵥ gTot := by
  intro J r gTot gLoc
  have hLoc : gLoc = 0 := by
    simp [gLoc, J]
  have hTot : gTot = v := by
    simp [gTot, J, r, Fin.sum_univ_two]
  refine ⟨hLoc, hTot, ?_, ?_⟩
  · rw [hLoc, dotProduct_zero]
  · rw [hTot]; exact hv

/-- Minimal dyadic-block count covering the strict prefix `{0, ..., t - 1}` (equals the popcount
of `t`, bounded above by `k = log₂ T` for all `t < 2^k`). -/
def prefixBlocks : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, t => (t % 2) + prefixBlocks k (t / 2)

/-- Exact `O(log T)` dyadic prefix decomposition bound: every causal prefix `t < 2^k`
partitions into at most `k = log₂ T` aligned dyadic summary blocks (zero `O(T)` tape). -/
theorem tree_credit (k t : ℕ) : prefixBlocks k t ≤ k := by
  induction k generalizing t with
  | zero => simp [prefixBlocks]
  | succ k ih =>
      unfold prefixBlocks
      have hMod : t % 2 ≤ 1 := Nat.le_of_lt_succ (Nat.mod_lt t (by decide))
      have hRec : prefixBlocks k (t / 2) ≤ k := ih (t / 2)
      omega

/-! ### 4. Nonnormal Numerical-Range Stability and Similarity Depth Bound (Crouzeix `#325`) -/

/-- Horner evaluation of a real polynomial represented by its coefficient list `[c₀, c₁, ...]`. -/
def polyEval : List ℝ → ℝ → ℝ
  | [], _ => 0
  | c :: cs, z => c + z * polyEval cs z

/-- Crouzeix-certified descent (`#325` + `dtp_descent`): if a polynomial or rational approximate
inverse `G` of a nonnormal square operator `A` satisfies the numerical-range bound
`‖(A G - I) r‖² ≤ (2 ρ)² ‖r‖²` with `0 ≤ ρ` (from `‖I - A G‖ ≤ 2 sup_{W(A)} |1 - z p(z)| ≤ 2 ρ`),
then `(Aᵀ r) ⬝ᵥ (G r) ≥ (1 - 2 ρ) ‖r‖²` — strictly positive whenever `ρ < 1/2`. -/
theorem crouz_descent {d : Type*} [Fintype d] [DecidableEq d]
    (A G : Matrix d d ℝ) (r : d → ℝ) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hCrouz : ((A * G - 1) *ᵥ r) ⬝ᵥ ((A * G - 1) *ᵥ r) ≤ (2 * ρ) ^ 2 * (r ⬝ᵥ r)) :
    (1 - 2 * ρ) * (r ⬝ᵥ r) ≤ (Aᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r) :=
  dtp_descent A G r (by linarith) hCrouz

/-- Exact `0 ∈ W(A)` obstruction for polynomial local inverses: for EVERY polynomial `p`,
the residual polynomial `1 - z p(z)` evaluates to `1` at `z = 0`, so `0 ∈ W(A)` forces
`sup_{W(A)} |1 - z p(z)| ≥ 1` and prevents any polynomial in `A` from certifying contraction. -/
theorem zero_range (p : List ℝ) : 1 - (0 : ℝ) * polyEval p 0 = 1 := by
  ring

/-- Numerical-radius accretivity enclosure for residual operators `A = I + R`:
if `|u ⬝ᵥ (R u)| ≤ w (u ⬝ᵥ u)` (real numerical radius at most `w`), then
`u ⬝ᵥ ((I + R) u) ≥ (1 - w) (u ⬝ᵥ u)`, strictly excluding `0` from `W(I + R)` whenever `w < 1`. -/
theorem resid_range {d : Type*} [Fintype d] [DecidableEq d]
    (R : Matrix d d ℝ) {w : ℝ}
    (hRad : ∀ u : d → ℝ, |u ⬝ᵥ (R *ᵥ u)| ≤ w * (u ⬝ᵥ u)) (u : d → ℝ) :
    (1 - w) * (u ⬝ᵥ u) ≤ u ⬝ᵥ (((1 : Matrix d d ℝ) + R) *ᵥ u) := by
  have hSplit : u ⬝ᵥ (((1 : Matrix d d ℝ) + R) *ᵥ u) = u ⬝ᵥ u + u ⬝ᵥ (R *ᵥ u) := by
    rw [Matrix.add_mulVec, Matrix.one_mulVec, dotProduct_add]
  have hLo : -(w * (u ⬝ᵥ u)) ≤ u ⬝ᵥ (R *ᵥ u) := (abs_le.mp (hRad u)).1
  linarith

/-- Strict nonnormal separation witness (`‖R‖ = 3/2 > 1`, yet `w(R) = 3/4 < 1`):
for the nilpotent `2 × 2` shift `R = !![0, 3/2; 0, 0]`, `‖R e₁‖² = 9/4 > 1` (naive norm-contraction
fails), yet `|u ⬝ᵥ (R u)| ≤ (3/4) ‖u‖²` and `u ⬝ᵥ ((I + R) u) ≥ (1/4) ‖u‖²` for every `u ∈ ℝ²`. -/
theorem nonnorm_gap :
    let R : Matrix (Fin 2) (Fin 2) ℝ := !![0, (3 / 2 : ℝ); 0, 0]
    let e1 : Fin 2 → ℝ := ![0, 1]
    (1 : ℝ) < (R *ᵥ e1) ⬝ᵥ (R *ᵥ e1) ∧
      (∀ u : Fin 2 → ℝ, |u ⬝ᵥ (R *ᵥ u)| ≤ (3 / 4 : ℝ) * (u ⬝ᵥ u)) ∧
      (∀ u : Fin 2 → ℝ, (1 / 4 : ℝ) * (u ⬝ᵥ u) ≤ u ⬝ᵥ (((1 : Matrix (Fin 2) (Fin 2) ℝ) + R) *ᵥ u)) := by
  intro R e1
  have hNorm : (1 : ℝ) < (R *ᵥ e1) ⬝ᵥ (R *ᵥ e1) := by
    norm_num [R, e1, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hRad : ∀ u : Fin 2 → ℝ, |u ⬝ᵥ (R *ᵥ u)| ≤ (3 / 4 : ℝ) * (u ⬝ᵥ u) := by
    intro u
    have hForm : u ⬝ᵥ (R *ᵥ u) = (3 / 2 : ℝ) * (u 0 * u 1) := by
      simp [R, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      ring
    have hSq : u ⬝ᵥ u = u 0 ^ 2 + u 1 ^ 2 := by
      simp [dotProduct, Fin.sum_univ_two, sq]
    rw [hForm, hSq, abs_le]
    constructor <;> nlinarith [sq_nonneg (u 0 - u 1), sq_nonneg (u 0 + u 1)]
  refine ⟨hNorm, hRad, fun u ↦ ?_⟩
  have hAcc := resid_range R hRad u
  linarith

/-- Single-factor depth stability under optimal similarity (`#325` `StructuralCrouzeix`):
if `Si * S = 1` with `‖S x‖² ≤ c₁² ‖x‖²`, `‖Si y‖² ≤ c₂² ‖y‖²`, and `D = S T Si` satisfies
`‖D y‖² ≤ ρ² ‖y‖²`, then for EVERY depth `L : ℕ`,
`‖T^L x‖² ≤ (c₁ c₂ ρ^L)² ‖x‖²` — paying ONE condition factor `κ = c₁ c₂` instead of `κ^L`. -/
theorem sim_depth {d : Type*} [Fintype d] [DecidableEq d]
    (T S Si : Matrix d d ℝ) (hSiS : Si * S = 1)
    {c1 c2 ρ : ℝ}
    (hS : ∀ x : d → ℝ, (S *ᵥ x) ⬝ᵥ (S *ᵥ x) ≤ c1 ^ 2 * (x ⬝ᵥ x))
    (hSi : ∀ y : d → ℝ, (Si *ᵥ y) ⬝ᵥ (Si *ᵥ y) ≤ c2 ^ 2 * (y ⬝ᵥ y))
    (hD : ∀ y : d → ℝ, ((S * T * Si) *ᵥ y) ⬝ᵥ ((S * T * Si) *ᵥ y) ≤ ρ ^ 2 * (y ⬝ᵥ y))
    (L : ℕ) (x : d → ℝ) :
    ((T ^ L) *ᵥ x) ⬝ᵥ ((T ^ L) *ᵥ x) ≤ (c1 * c2 * ρ ^ L) ^ 2 * (x ⬝ᵥ x) := by
  set D : Matrix d d ℝ := S * T * Si
  have hConj : ∀ k : ℕ, T ^ k = Si * D ^ k * S := by
    intro k
    induction k with
    | zero =>
        simp [pow_zero, hSiS]
    | succ k ih =>
        calc
          T ^ (k + 1) = T ^ k * T := pow_succ T k
          _ = (Si * D ^ k * S) * T := by rw [ih]
          _ = Si * D ^ k * (S * T) * (Si * S) := by rw [hSiS, Matrix.mul_one]; simp only [Matrix.mul_assoc]
          _ = Si * (D ^ k * (S * T * Si)) * S := by simp only [Matrix.mul_assoc]
          _ = Si * D ^ (k + 1) * S := by rw [← pow_succ D k]
  have hPow : ∀ k : ℕ, ∀ y : d → ℝ, ((D ^ k) *ᵥ y) ⬝ᵥ ((D ^ k) *ᵥ y) ≤ (ρ ^ k) ^ 2 * (y ⬝ᵥ y) := by
    intro k
    induction k with
    | zero =>
        intro y
        simp [pow_zero]
    | succ k ih =>
        intro y
        have hStep : D ^ (k + 1) *ᵥ y = D *ᵥ (D ^ k *ᵥ y) := by
          rw [pow_succ', Matrix.mulVec_mulVec]
        rw [hStep]
        calc
          (D *ᵥ (D ^ k *ᵥ y)) ⬝ᵥ (D *ᵥ (D ^ k *ᵥ y))
              ≤ ρ ^ 2 * ((D ^ k *ᵥ y) ⬝ᵥ (D ^ k *ᵥ y)) := hD _
          _ ≤ ρ ^ 2 * ((ρ ^ k) ^ 2 * (y ⬝ᵥ y)) :=
                mul_le_mul_of_nonneg_left (ih y) (sq_nonneg ρ)
          _ = (ρ ^ (k + 1)) ^ 2 * (y ⬝ᵥ y) := by rw [pow_succ]; ring
  rw [hConj L, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  calc
    (Si *ᵥ (D ^ L *ᵥ (S *ᵥ x))) ⬝ᵥ (Si *ᵥ (D ^ L *ᵥ (S *ᵥ x)))
        ≤ c2 ^ 2 * ((D ^ L *ᵥ (S *ᵥ x)) ⬝ᵥ (D ^ L *ᵥ (S *ᵥ x))) := hSi _
    _ ≤ c2 ^ 2 * ((ρ ^ L) ^ 2 * ((S *ᵥ x) ⬝ᵥ (S *ᵥ x))) :=
          mul_le_mul_of_nonneg_left (hPow L (S *ᵥ x)) (sq_nonneg c2)
    _ ≤ c2 ^ 2 * ((ρ ^ L) ^ 2 * (c1 ^ 2 * (x ⬝ᵥ x))) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (hS x) (sq_nonneg (ρ ^ L))) (sq_nonneg c2)
    _ = (c1 * c2 * ρ ^ L) ^ 2 * (x ⬝ᵥ x) := by ring

/-! ### 5. Hierarchical Tree Credit Survival vs. Extinction Threshold (`#229` Kesten–Stigum) -/

/-- Exact second-moment recurrence of the `O(1)`-state recursive linear tree credit estimator
`L_{ℓ+1} = (1 / (b λ)) ∑_{j=1}^b L_ℓ^{(j)}` on a `b`-ary tree with per-edge retention `λ`. -/
def treeVar (b lam : ℝ) : ℕ → ℝ
  | 0 => 1
  | ℓ + 1 => (b * treeVar b lam ℓ + (b ^ 2 - b) * lam ^ 2) / (b * lam) ^ 2

/-- Supercritical tree credit survival (`#229` `b λ² > 1`, `λ² ≤ 1`): for every depth `ℓ : ℕ`,
the `O(1)`-state linear tree estimator keeps second moment uniformly bounded by the exact
fixed point `1 + (1 - λ²) / (b λ² - 1)` (zero depth blowup even at `depth = 20` / `1M` leaves). -/
theorem ks_survive {b lam : ℝ} (hLam : lam ^ 2 ≤ 1) (hKS : 1 < b * lam ^ 2) (ℓ : ℕ) :
    treeVar b lam ℓ ≤ 1 + (1 - lam ^ 2) / (b * lam ^ 2 - 1) := by
  have hLamSq : 0 < lam ^ 2 := by
    by_contra hLe
    have hEq : lam ^ 2 = 0 := le_antisymm (not_lt.mp hLe) (sq_nonneg lam)
    rw [hEq, mul_zero] at hKS
    linarith
  have hbPos : 0 < b := by nlinarith
  have hDen : 0 < (b * lam) ^ 2 := by
    have : (b * lam) ^ 2 = b ^ 2 * lam ^ 2 := by ring
    rw [this]; positivity
  have hGap : 0 < b * lam ^ 2 - 1 := by linarith
  set C : ℝ := 1 + (1 - lam ^ 2) / (b * lam ^ 2 - 1)
  have hC1 : 1 ≤ C := by
    have : 0 ≤ (1 - lam ^ 2) / (b * lam ^ 2 - 1) := div_nonneg (by linarith) hGap.le
    linarith
  have hCeq : b * C + (b ^ 2 - b) * lam ^ 2 = C * (b * lam) ^ 2 := by
    have hGapNe : b * lam ^ 2 - 1 ≠ 0 := hGap.ne'
    dsimp [C]
    field_simp [hGapNe]
    ring
  induction ℓ with
  | zero =>
      simpa [treeVar] using hC1
  | succ ℓ ih =>
      unfold treeVar
      rw [div_le_iff₀ hDen]
      have hMul : b * treeVar b lam ℓ ≤ b * C := mul_le_mul_of_nonneg_left ih hbPos.le
      linarith

/-- Subcritical exponential credit extinction (`#229` `b λ² < 1`): when per-level branching
amplification satisfies `0 ≤ b λ² ≤ r < 1`, the linear tree SNR `(b λ²)^ℓ` decays geometrically
as `r^ℓ` across depth `ℓ`. -/
theorem ks_decay {b lam r : ℝ} (hb : 0 ≤ b) (hSub : b * lam ^ 2 ≤ r) (ℓ : ℕ) :
    (b * lam ^ 2) ^ ℓ ≤ r ^ ℓ :=
  pow_le_pow_left₀ (mul_nonneg hb (sq_nonneg lam)) hSub ℓ

/-! ### 6. mHC Doubly-Stochastic Conservation, EM Posterior Routing, and Residual Contraction -/

/-- Multi-stream mHC state recurrence `S_{k+1}[i, j] = ∑_s H_k[i, s] S_k[s, j] + a_k[i] b_k[j]`
matching `fbt_mhc_update_rows` (`H_res = (1 - λ) I + λ P_Sinkhorn`). -/
def mhcState {m d : Type*} [Fintype m]
    (H : ℕ → Matrix m m ℝ) (a : ℕ → m → ℝ) (b : ℕ → d → ℝ)
    (S0 : m → d → ℝ) : ℕ → m → d → ℝ
  | 0 => S0
  | k + 1 => fun i j ↦ (∑ s : m, H k i s * mhcState H a b S0 k s j) + a k i * b k j

/-- Exact depth-independent conservation of the stream sum under column-stochastic (in particular,
Sinkhorn doubly-stochastic) mixing matrices `H_k`: every sublayer branch `b_k` enters the final
stream sum additively with weight `∑_i a_k[i]` and zero exponential depth attenuation. -/
theorem mhc_conserve {m d : Type*} [Fintype m]
    (H : ℕ → Matrix m m ℝ) (a : ℕ → m → ℝ) (b : ℕ → d → ℝ) (S0 : m → d → ℝ)
    (hCol : ∀ k s, ∑ i : m, H k i s = 1) (K : ℕ) (j : d) :
    ∑ i : m, mhcState H a b S0 K i j =
      (∑ i : m, S0 i j) + ∑ k ∈ Finset.range K, (∑ i : m, a k i) * b k j := by
  induction K with
  | zero =>
      simp [mhcState]
  | succ k ih =>
      unfold mhcState
      rw [Finset.sum_add_distrib, Finset.sum_comm]
      have hMix :
          ∑ s : m, ∑ i : m, H k i s * mhcState H a b S0 k s j =
            ∑ s : m, mhcState H a b S0 k s j := by
        refine Finset.sum_congr rfl fun s _ ↦ ?_
        rw [← Finset.sum_mul, hCol k s, one_mul]
      rw [hMix, ← Finset.sum_mul, ih, Finset.sum_range_succ]
      ring

/-- Partition function `Z(β) = ∑_k a_k exp(β r_k)` of an exponentially tilted mixture
(Jordan–Jacobs EM posterior / KL predictive-coding responsibility). -/
def emPart {ι : Type*} [Fintype ι] (a r : ι → ℝ) (β : ℝ) : ℝ :=
  ∑ k : ι, a k * Real.exp (β * r k)

/-- Tilted EM posterior responsibility `h_j(β) = a_j exp(β r_j) / ∑_k a_k exp(β r_k)`. -/
def emTilt {ι : Type*} [Fintype ι] (a r : ι → ℝ) (β : ℝ) (j : ι) : ℝ :=
  a j * Real.exp (β * r j) / emPart a r β

/-- Exact first-order equivalence between EM posterior responsibility tilting and centered
softmax/mixture score credit: for any simplex prior `∑_k a_k = 1`,
`d/dβ|_{β=0} h_j(β) = a_j (r_j - ∑_k a_k r_k)`. -/
theorem em_credit {ι : Type*} [Fintype ι] (a r : ι → ℝ) (hSum : ∑ k : ι, a k = 1) (j : ι) :
    HasDerivAt (fun β ↦ emTilt a r β j) (a j * (r j - ∑ k : ι, a k * r k)) 0 := by
  have hTerm : ∀ k : ι, HasDerivAt (fun β ↦ a k * Real.exp (β * r k)) (a k * r k) 0 := by
    intro k
    have hLin : HasDerivAt (fun β ↦ β * r k) (1 * r k) 0 := (hasDerivAt_id (0 : ℝ)).mul_const (r k)
    have hExp := hLin.exp
    simpa [mul_assoc] using hExp.const_mul (a k)
  have hDen : HasDerivAt (fun β ↦ emPart a r β) (∑ k : ι, a k * r k) 0 := by
    simpa [emPart] using HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) ↦ hTerm k
  have hDen0 : emPart a r 0 = 1 := by
    simp [emPart, hSum]
  have hQuot := HasDerivAt.fun_div (hTerm j) hDen (by rw [hDen0]; exact one_ne_zero)
  have hVal :
      ((a j * r j) * emPart a r 0 - a j * Real.exp (0 * r j) * ∑ k : ι, a k * r k) /
          emPart a r 0 ^ 2 =
        a j * (r j - ∑ k : ι, a k * r k) := by
    rw [hDen0]
    simp only [zero_mul, Real.exp_zero, mul_one, one_pow, div_one]
    ring
  rw [hVal] at hQuot
  simpa [emTilt] using hQuot

/-- Global monotone agreement ascent of EM posterior tilting for every finite inverse temperature
`β ≥ 0`: `∑_j a_j r_j ≤ ∑_j h_j(β) r_j` for every simplex mixture (both softmax attention and
top-k routed MoE). -/
theorem em_ascent {ι : Type*} [Fintype ι] (a r : ι → ℝ)
    (ha : ∀ j : ι, 0 ≤ a j) (hSum : ∑ k : ι, a k = 1) {β : ℝ} (hβ : 0 ≤ β) :
    ∑ j : ι, a j * r j ≤ ∑ j : ι, emTilt a r β j * r j := by
  have hZnonneg : 0 ≤ emPart a r β :=
    Finset.sum_nonneg fun k _ ↦ mul_nonneg (ha k) (Real.exp_pos _).le
  have hZpos : 0 < emPart a r β := by
    by_contra hLe
    have hZ0 : emPart a r β = 0 := le_antisymm (not_lt.mp hLe) hZnonneg
    have hZero : ∀ k ∈ (Finset.univ : Finset ι), a k * Real.exp (β * r k) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun k _ ↦ mul_nonneg (ha k) (Real.exp_pos _).le).mp hZ0
    have haZero : ∀ k : ι, a k = 0 := fun k ↦ by
      rcases mul_eq_zero.mp (hZero k (Finset.mem_univ k)) with hk | hexp
      · exact hk
      · exact ((Real.exp_pos _).ne' hexp).elim
    have hSum0 : ∑ k : ι, a k = 0 := Finset.sum_eq_zero fun k _ ↦ haZero k
    linarith
  have hRhs :
      ∑ j : ι, emTilt a r β j * r j =
        (∑ j : ι, a j * Real.exp (β * r j) * r j) / emPart a r β := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    simp [emTilt, div_mul_eq_mul_div]
  rw [hRhs, le_div_iff₀ hZpos]
  have hPair :
      0 ≤ ∑ j : ι, ∑ k : ι,
        a j * a k * (r j - r k) * (Real.exp (β * r j) - Real.exp (β * r k)) := by
    refine Finset.sum_nonneg fun j _ ↦ Finset.sum_nonneg fun k _ ↦ ?_
    have hab : 0 ≤ a j * a k := mul_nonneg (ha j) (ha k)
    have hMono : 0 ≤ (r j - r k) * (Real.exp (β * r j) - Real.exp (β * r k)) := by
      rcases le_total (r k) (r j) with hle | hle
      · exact mul_nonneg (sub_nonneg.mpr hle)
          (sub_nonneg.mpr (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hle hβ)))
      · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hle)
          (sub_nonpos.mpr (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hle hβ)))
    simpa [mul_assoc] using mul_nonneg hab hMono
  have hExpand :
      ∑ j : ι, ∑ k : ι,
        a j * a k * (r j - r k) * (Real.exp (β * r j) - Real.exp (β * r k)) =
      2 * ((∑ k : ι, a k) * (∑ j : ι, a j * Real.exp (β * r j) * r j) -
        (∑ j : ι, a j * r j) * (∑ k : ι, a k * Real.exp (β * r k))) := by
    have hInner : ∀ j k : ι,
        a j * a k * (r j - r k) * (Real.exp (β * r j) - Real.exp (β * r k)) =
          a k * (a j * Real.exp (β * r j) * r j)
          - (a j * r j) * (a k * Real.exp (β * r k))
          - (a k * r k) * (a j * Real.exp (β * r j))
          + a j * (a k * Real.exp (β * r k) * r k) := by
      intro j k; ring
    simp_rw [hInner, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have h1 :
        ∑ j : ι, ∑ k : ι, a k * (a j * Real.exp (β * r j) * r j) =
          (∑ k : ι, a k) * ∑ j : ι, a j * Real.exp (β * r j) * r j := by
      rw [Finset.sum_comm]
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    have h2 :
        ∑ j : ι, ∑ k : ι, (a j * r j) * (a k * Real.exp (β * r k)) =
          (∑ j : ι, a j * r j) * ∑ k : ι, a k * Real.exp (β * r k) := by
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    have h3 :
        ∑ j : ι, ∑ k : ι, (a k * r k) * (a j * Real.exp (β * r j)) =
          (∑ j : ι, a j * r j) * ∑ k : ι, a k * Real.exp (β * r k) := by
      rw [Finset.sum_comm]
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    have h4 :
        ∑ j : ι, ∑ k : ι, a j * (a k * Real.exp (β * r k) * r k) =
          (∑ k : ι, a k) * ∑ j : ι, a j * Real.exp (β * r j) * r j := by
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    rw [h1, h2, h3, h4]
    ring
  rw [hExpand, hSum, one_mul] at hPair
  simpa [emPart] using (by linarith : (∑ j : ι, a j * r j) * ∑ k : ι, a k * Real.exp (β * r k) ≤
    ∑ j : ι, a j * Real.exp (β * r j) * r j)

/-- One-step forward Neumann/Crouzeix residual inversion (`G = I - R`) under Depth-`µP` / `mHC4`
branch contraction `‖R u‖² ≤ ρ² ‖u‖²`: `(I + R)(I - R) - I = -R²`, certifying strict chain-rule
descent `(1 - ρ²) ‖r‖² ≤ ((I + R)ᵀ r) ⬝ᵥ ((I - R) r)` for every `|ρ| < 1`. -/
theorem mup_contract {d : Type*} [Fintype d] [DecidableEq d]
    (R : Matrix d d ℝ) {ρ : ℝ}
    (hBound : ∀ u : d → ℝ, (R *ᵥ u) ⬝ᵥ (R *ᵥ u) ≤ ρ ^ 2 * (u ⬝ᵥ u))
    (r : d → ℝ) :
    (1 - ρ ^ 2) * (r ⬝ᵥ r) ≤ (((1 : Matrix d d ℝ) + R)ᵀ *ᵥ r) ⬝ᵥ (((1 : Matrix d d ℝ) - R) *ᵥ r) := by
  have hId : ((1 : Matrix d d ℝ) + R) * ((1 : Matrix d d ℝ) - R) - 1 = -(R * R) := by
    simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
    abel
  have hErr :
      ((((1 : Matrix d d ℝ) + R) * ((1 : Matrix d d ℝ) - R) - 1) *ᵥ r) ⬝ᵥ
        ((((1 : Matrix d d ℝ) + R) * ((1 : Matrix d d ℝ) - R) - 1) *ᵥ r) ≤
      (ρ ^ 2) ^ 2 * (r ⬝ᵥ r) := by
    rw [hId, Matrix.neg_mulVec, dotProduct_neg, neg_dotProduct, neg_neg, ← Matrix.mulVec_mulVec]
    calc
      (R *ᵥ (R *ᵥ r)) ⬝ᵥ (R *ᵥ (R *ᵥ r))
          ≤ ρ ^ 2 * ((R *ᵥ r) ⬝ᵥ (R *ᵥ r)) := hBound (R *ᵥ r)
      _ ≤ ρ ^ 2 * (ρ ^ 2 * (r ⬝ᵥ r)) := mul_le_mul_of_nonneg_left (hBound r) (sq_nonneg ρ)
      _ = (ρ ^ 2) ^ 2 * (r ⬝ᵥ r) := by ring
  exact dtp_descent (1 + R) (1 - R) r (sq_nonneg ρ) hErr

end

end

end BauxResearch.Optimization.ForwardCredit
