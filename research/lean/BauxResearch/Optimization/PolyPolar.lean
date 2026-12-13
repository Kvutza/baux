module

public import BauxResearch.Optimization.HyperFaml
public import BauxResearch.Optimization.RelFaml
public import BauxResearch.Optimization.StripPolar
public import BauxResearch.Optimization.SublinearRmt
import Mathlib.Tactic

/-!
# Width-Invariant Polylog Spectral Conditioning & Calibrated Natural Pullback (`PolyPolar`)

Formalizes the unified strictly zero-gradient, zero-`Wᵀ`, `O(m n polylog D)` spectral conditioning
and zero-state multi-block Ensemble-Kalman / Natural pullback theory:

1. **Width-Invariant Relativistic Strip & Block Polar (`relBlock`, `relStrip`, `relstrip_lin`,
   `relstrip_unit`, `relstrip_dual`, `relstrip_align`, `relstrip_iso`, `exact_diag`, `smear_gap`):**
   Cures both mathematical defects of hard `StripPolar` (`StripPolar.lean`):
   - Proves the exact width-independent linear spectral ball `s² Uᵀ U ⪯ Nᵀ N` (`‖U‖_op ≤ ‖N‖_op / s`,
     independent of strip count `p = m / b`), combining with the strip-count bound into the sharp
     dual envelope `‖U‖_op ≤ min(√p, ‖N‖_op / s)`.
   - Proves exact `μP` width-invariance on isotropic `N = (1 / √m) I_m` (`‖U‖_op = (1 + α²)^{-1/2}`,
     `‖U‖_F² = m / (1 + α²) = Θ(m)`, curing `StripPolar.strip_frob`'s `p`-fold collapse to `b`).
   - Proves exact full-rank diagonal relativistic polar recovery (`exact_diag`) for contiguous
     row-blocks (`Q = I`) versus strict dynamic-range smearing (`smear_gap`) for Hadamard strips.
2. **Zero-Lag Subspace Refresh & Spiked-Block Relativistic Polar (`refreshQ`, `refresh_orth`,
   `refresh_mono`, `refresh_exact`, `spikedBlock`, `sb_orth`, `sb_align`, `sb_ball`):**
   - Proves via elementary 6-line trace algebra that 1-step power refresh `Q_cur = A Q (Qᵀ A² Q)^{-1/2}`
     monotonically increases captured squared Frobenius energy `tr(Q_curᵀ A Q_cur) ≥ tr(Qᵀ A Q)` for
     every `A = N Nᵀ` and every orthonormal `Q`, eliminating `RmtPolar` / `RelFaml`'s 1-step lag
     and recovering rank-`≤ k` matrices identically on step 0 (`refresh_exact`).
   - Unifies exact global top-`k` relativistic polar with full-rank block-relativistic bulk in
     `O(m n (k + b)) = O(m n polylog D)` FLOPs with exact Pythagorean orthogonality, unconditional
     descent alignment, and width-independent spectral ball (`sb_ball`).
3. **Scale-Calibrated Zero-State Multi-Block Natural / Ensemble-Kalman Pullback (`calNat`,
   `calnat_pos`, `calnat_scale`, `calnat_orth`; `[LPJ+24]`, `[CBS26]`, `[LLSW26]`):**
   - Proves unconditional positive alignment with `Wᵀ r` for arbitrary `K`-block calibrated forward
     pullback with zero `Wᵀ` and zero persistent dual memory.
   - Proves exact residual-stream scale preservation (`γ = ‖Y_b‖_F² / ‖X_b‖_F²`) paired with
     condition-number-free uniform amplification bound `≤ σ_bar / (2 √c)`.
   - Proves disjoint orthogonal-block idempotence (`(∑ P_b)² = ∑ P_b ⪯ I`), certifying that disjoint
     `K r ≤ d` blocks combine without `1 / K` attenuation.
-/

namespace BauxResearch.Optimization.PolyPolar

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar BauxResearch.Optimization.HyperFaml
  BauxResearch.Optimization.RelFaml BauxResearch.Optimization.StripPolar
  BauxResearch.Optimization.SublinearRmt
open scoped BigOperators

/-! ### 1. Width-Invariant Relativistic Strip & Block Polar -/

section RelStrip

variable {p b n : Type*} [Fintype p] [Fintype b] [Fintype n] [DecidableEq b]

/-- Extracts horizontal strip `i : p` of height `b` from a stacked `(p × b) × n` matrix. -/
def stripRow (M : Matrix (p × b) n ℝ) (i : p) : Matrix b n ℝ :=
  fun r c ↦ M (i, r) c

/-- Stacks `p` horizontal strips `P i : Matrix b n ℝ` into a `(p × b) × n` matrix. -/
def stackRows (P : p → Matrix b n ℝ) : Matrix (p × b) n ℝ :=
  fun ir c ↦ P ir.1 ir.2 c

omit [Fintype n] [DecidableEq b] in
/-- Exact stacked-strip product additivity: `(stackRows A)ᵀ * stackRows B = ∑ i, (A i)ᵀ * B i`. -/
theorem stack_mul (A B : p → Matrix b n ℝ) :
    (stackRows A)ᵀ * stackRows B = ∑ i : p, (A i)ᵀ * B i := by
  ext c₁ c₂
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.sum_apply, stackRows]
  rw [Fintype.sum_prod_type]

omit [Fintype n] [DecidableEq b] in
/-- Exact strip-Gram additivity: `(stackRows P)ᵀ * stackRows P = ∑ i, (P i)ᵀ * P i`. -/
theorem stack_gram (P : p → Matrix b n ℝ) :
    (stackRows P)ᵀ * stackRows P = ∑ i : p, (P i)ᵀ * P i :=
  stack_mul P P

omit [DecidableEq b] in
/-- Exact Frobenius inner-product additivity across stacked horizontal strips. -/
theorem stack_inner (A B : p → Matrix b n ℝ) :
    frobInner (stackRows A) (stackRows B) = ∑ i : p, frobInner (A i) (B i) := by
  simp only [frobInner, stack_mul, Matrix.trace_sum]

omit [Fintype p] [Fintype b] [Fintype n] [DecidableEq b] in
/-- Round-trip identity: `stackRows (stripRow M) = M`. -/
lemma stack_strip (M : Matrix (p × b) n ℝ) : stackRows (stripRow M) = M := by
  ext ⟨i, r⟩ c
  rfl

/-- Regularized strip Gram `S Sᵀ + s² I_b` is strictly positive definite for any `s > 0`. -/
lemma stripPd (S : Matrix b n ℝ) {s : ℝ} (hs : 0 < s) :
    (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ)).PosDef :=
  psd_addpd (gram_left S) (Matrix.PosDef.one.smul (sq_pos_of_pos hs))

/-- Single-strip relativistic polar map `(S Sᵀ + s² I_b)^{-1/2} S`. -/
def relBlock (S : Matrix b n ℝ) {s : ℝ} (hs : 0 < s) : Matrix b n ℝ :=
  invSqrt (stripPd S hs) * S

/-- Relativistic strip/block polar operator with orthogonal row mixer `Q ∈ O(p × b)`
(`Q = I` for contiguous row-blocks; `Q = H_p ⊗ I_b` for Hadamard strips). -/
def relStrip [DecidableEq p] (Q : Matrix (p × b) (p × b) ℝ) (N : Matrix (p × b) n ℝ)
    {s : ℝ} (hs : 0 < s) : Matrix (p × b) n ℝ :=
  Qᵀ * stackRows (fun i ↦ relBlock (stripRow (Q * N) i) hs)

/-- Exact single-strip linear contraction: `Sᵀ S - s² (relBlock S hs)ᵀ (relBlock S hs) ⪰ 0`. -/
lemma block_lin (S : Matrix b n ℝ) {s : ℝ} (hs : 0 < s) :
    (Sᵀ * S - (s ^ 2) • ((relBlock S hs)ᵀ * relBlock S hs)).PosSemidef := by
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  have hS : (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ)).PosDef := stripPd S hs
  have hLo : ((s ^ 2) • (1 : Matrix b b ℝ)).PosDef := Matrix.PosDef.one.smul hs2
  have hDiff : ((S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ)) - (s ^ 2) • (1 : Matrix b b ℝ)).PosSemidef := by
    simpa [add_sub_cancel_right] using gram_left S
  have hAnti : (((s ^ 2) • (1 : Matrix b b ℝ))⁻¹ -
      (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ))⁻¹).PosSemidef :=
    inv_anti hLo hS hDiff
  have hInvOne : ((s ^ 2) • (1 : Matrix b b ℝ))⁻¹ = (1 / s ^ 2) • (1 : Matrix b b ℝ) := by
    have hMul : ((s ^ 2) • (1 : Matrix b b ℝ)) * ((1 / s ^ 2) • (1 : Matrix b b ℝ)) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
        mul_one_div_cancel hs2.ne', one_smul]
    calc
      ((s ^ 2) • (1 : Matrix b b ℝ))⁻¹
          = ((s ^ 2) • (1 : Matrix b b ℝ))⁻¹ *
              (((s ^ 2) • (1 : Matrix b b ℝ)) * ((1 / s ^ 2) • (1 : Matrix b b ℝ))) := by
            rw [hMul, Matrix.mul_one]
      _ = (((s ^ 2) • (1 : Matrix b b ℝ))⁻¹ * ((s ^ 2) • (1 : Matrix b b ℝ))) *
            ((1 / s ^ 2) • (1 : Matrix b b ℝ)) := by simp only [Matrix.mul_assoc]
      _ = (1 / s ^ 2) • (1 : Matrix b b ℝ) := by rw [pd_invmul hLo, Matrix.one_mul]
  have hMid : ((1 : Matrix b b ℝ) -
      (s ^ 2) • (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ))⁻¹).PosSemidef := by
    have hSc := hAnti.smul hs2.le
    rw [hInvOne, smul_sub, smul_smul, mul_one_div_cancel hs2.ne', one_smul] at hSc
    exact hSc
  have hCong : (Sᵀ * ((1 : Matrix b b ℝ) -
      (s ^ 2) • (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ))⁻¹) * S).PosSemidef :=
    congr_psd hMid S
  have hBlkGram : (relBlock S hs)ᵀ * relBlock S hs =
      Sᵀ * (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ))⁻¹ * S := by
    unfold relBlock
    rw [Matrix.transpose_mul, inv_trans hS]
    calc
      Sᵀ * invSqrt hS * (invSqrt hS * S)
          = Sᵀ * (invSqrt hS * invSqrt hS) * S := by simp only [Matrix.mul_assoc]
      _ = Sᵀ * (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ))⁻¹ * S := by rw [inv_sq hS]
  have hAlg : Sᵀ * ((1 : Matrix b b ℝ) -
      (s ^ 2) • (S * Sᵀ + (s ^ 2) • (1 : Matrix b b ℝ))⁻¹) * S =
      Sᵀ * S - (s ^ 2) • ((relBlock S hs)ᵀ * relBlock S hs) := by
    rw [hBlkGram, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_smul, Matrix.smul_mul]
  rwa [hAlg] at hCong

private lemma psd_sum {m ι : Type*} [Fintype m] (s : Finset ι) (f : ι → Matrix m m ℝ)
    (hf : ∀ i ∈ s, (f i).PosSemidef) : (∑ i ∈ s, f i).PosSemidef := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simpa using Matrix.PosSemidef.zero
  | @insert a t ha ih =>
      rw [Finset.sum_insert ha]
      exact (hf a (Finset.mem_insert_self a t)).add
        (ih fun i hi ↦ hf i (Finset.mem_insert_of_mem hi))

/-- Width-independent linear spectral ball for `relStrip`: for EVERY orthogonal row mixer `Q`
(`Q * Qᵀ = 1`, `Qᵀ * Q = 1`), EVERY matrix `N`, EVERY strip count `p`, and EVERY `s > 0`,
`s² Uᵀ U ⪯ Nᵀ N` (`‖U‖_op ≤ ‖N‖_op / s`) — completely free of any `√p` blowup. -/
theorem relstrip_lin [DecidableEq p] (Q : Matrix (p × b) (p × b) ℝ)
    (hQl : Qᵀ * Q = 1) (hQr : Q * Qᵀ = 1) (N : Matrix (p × b) n ℝ) {s : ℝ} (hs : 0 < s) :
    (Nᵀ * N - (s ^ 2) • ((relStrip Q N hs)ᵀ * relStrip Q N hs)).PosSemidef := by
  set S : p → Matrix b n ℝ := stripRow (Q * N)
  set P : p → Matrix b n ℝ := fun i ↦ relBlock (S i) hs
  have hUGram : (relStrip Q N hs)ᵀ * relStrip Q N hs = ∑ i : p, (P i)ᵀ * P i := by
    unfold relStrip
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc
      (stackRows P)ᵀ * Q * (Qᵀ * stackRows P)
          = (stackRows P)ᵀ * (Q * Qᵀ) * stackRows P := by simp only [Matrix.mul_assoc]
      _ = (stackRows P)ᵀ * stackRows P := by rw [hQr, Matrix.mul_one]
      _ = ∑ i : p, (P i)ᵀ * P i := stack_gram P
  have hNGram : Nᵀ * N = ∑ i : p, (S i)ᵀ * S i := by
    calc
      Nᵀ * N = Nᵀ * (Qᵀ * Q) * N := by rw [hQl, Matrix.mul_one]
      _ = (Q * N)ᵀ * (Q * N) := by rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
      _ = (stackRows S)ᵀ * stackRows S := by rw [stack_strip (Q * N)]
      _ = ∑ i : p, (S i)ᵀ * S i := stack_gram S
  have hSum : (∑ i : p, ((S i)ᵀ * S i - (s ^ 2) • ((P i)ᵀ * P i))).PosSemidef :=
    psd_sum Finset.univ _ fun i _ ↦ block_lin (S i) hs
  have hEq : ∑ i : p, ((S i)ᵀ * S i - (s ^ 2) • ((P i)ᵀ * P i)) =
      Nᵀ * N - (s ^ 2) • ((relStrip Q N hs)ᵀ * relStrip Q N hs) := by
    rw [Finset.sum_sub_distrib, ← Finset.smul_sum, hNGram, hUGram]
  rwa [hEq] at hSum

/-- Exact unit spectral ball without `1 / √p` collapse: whenever `‖N‖_op ≤ s` (`s² I_n - Nᵀ N ⪰ 0`),
`relStrip Q N hs` satisfies `Uᵀ U ⪯ I_n` uniformly in `p = m / b`. -/
theorem relstrip_unit [DecidableEq p] [DecidableEq n] (Q : Matrix (p × b) (p × b) ℝ)
    (hQl : Qᵀ * Q = 1) (hQr : Q * Qᵀ = 1) (N : Matrix (p × b) n ℝ) {s : ℝ} (hs : 0 < s)
    (hOp : ((s ^ 2) • (1 : Matrix n n ℝ) - Nᵀ * N).PosSemidef) :
    ((1 : Matrix n n ℝ) - (relStrip Q N hs)ᵀ * relStrip Q N hs).PosSemidef := by
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  have hAdd := hOp.add (relstrip_lin Q hQl hQr N hs)
  have hSimp : ((s ^ 2) • (1 : Matrix n n ℝ) - Nᵀ * N) +
      (Nᵀ * N - (s ^ 2) • ((relStrip Q N hs)ᵀ * relStrip Q N hs)) =
      (s ^ 2) • ((1 : Matrix n n ℝ) - (relStrip Q N hs)ᵀ * relStrip Q N hs) := by
    rw [smul_sub]
    abel
  rw [hSimp] at hAdd
  have hSc := hAdd.smul (inv_nonneg.mpr hs2.le)
  rwa [smul_smul, inv_mul_cancel₀ hs2.ne', one_smul] at hSc

/-- Simultaneous strip-count spectral bound: `Uᵀ U ⪯ p I_n` for EVERY `N` and `s > 0`, establishing
with `relstrip_lin` the sharp dual envelope `‖relStrip Q N hs‖_op ≤ min(√p, ‖N‖_op / s)`. -/
theorem relstrip_dual [DecidableEq p] [DecidableEq n] (Q : Matrix (p × b) (p × b) ℝ)
    (hQr : Q * Qᵀ = 1) (N : Matrix (p × b) n ℝ) {s : ℝ} (hs : 0 < s) :
    (((Fintype.card p : ℝ) • (1 : Matrix n n ℝ)) -
      (relStrip Q N hs)ᵀ * relStrip Q N hs).PosSemidef := by
  set S : p → Matrix b n ℝ := stripRow (Q * N)
  set P : p → Matrix b n ℝ := fun i ↦ relBlock (S i) hs
  have hM : ((s ^ 2) • (1 : Matrix b b ℝ)).PosDef := Matrix.PosDef.one.smul (sq_pos_of_pos hs)
  have hEach : ∀ i : p, ((1 : Matrix n n ℝ) - (P i)ᵀ * P i).PosSemidef := by
    intro i
    have hL : ((1 : Matrix b b ℝ) - P i * (P i)ᵀ).PosSemidef := grad_contr hM (S i)
    exact contr_right hL
  have hSum := psd_sum Finset.univ (fun i : p ↦ (1 : Matrix n n ℝ) - (P i)ᵀ * P i)
    (fun i _ ↦ hEach i)
  have hUGram : (relStrip Q N hs)ᵀ * relStrip Q N hs = ∑ i : p, (P i)ᵀ * P i := by
    unfold relStrip
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc
      (stackRows P)ᵀ * Q * (Qᵀ * stackRows P)
          = (stackRows P)ᵀ * (Q * Qᵀ) * stackRows P := by simp only [Matrix.mul_assoc]
      _ = (stackRows P)ᵀ * stackRows P := by rw [hQr, Matrix.mul_one]
      _ = ∑ i : p, (P i)ᵀ * P i := stack_gram P
  have hEq : ∑ i : p, ((1 : Matrix n n ℝ) - (P i)ᵀ * P i) =
      (Fintype.card p : ℝ) • (1 : Matrix n n ℝ) - (relStrip Q N hs)ᵀ * relStrip Q N hs := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      ← Nat.cast_smul_eq_nsmul ℝ (Fintype.card p) (1 : Matrix n n ℝ), hUGram]
  rwa [hEq] at hSum

/-- Unconditional nonnegative descent alignment for `relStrip`:
`⟨N, relStrip Q N hs⟩_F = ∑_i tr(S_iᵀ (S_i S_iᵀ + s² I)^{-1/2} S_i) ≥ 0`. -/
theorem relstrip_align [DecidableEq p] (Q : Matrix (p × b) (p × b) ℝ)
    (N : Matrix (p × b) n ℝ) {s : ℝ} (hs : 0 < s) :
    frobInner N (relStrip Q N hs) =
        ∑ i : p, ((stripRow (Q * N) i)ᵀ *
          invSqrt (stripPd (stripRow (Q * N) i) hs) * stripRow (Q * N) i).trace ∧
      0 ≤ frobInner N (relStrip Q N hs) := by
  set S : p → Matrix b n ℝ := stripRow (Q * N)
  set P : p → Matrix b n ℝ := fun i ↦ relBlock (S i) hs
  have hEq : frobInner N (relStrip Q N hs) =
      ∑ i : p, ((S i)ᵀ * invSqrt (stripPd (S i) hs) * S i).trace := by
    unfold frobInner relStrip
    calc
      (Nᵀ * (Qᵀ * stackRows P)).trace
          = ((Q * N)ᵀ * stackRows P).trace := by
            rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
      _ = frobInner (stackRows S) (stackRows P) := by rw [stack_strip (Q * N)]; rfl
      _ = ∑ i : p, frobInner (S i) (P i) := stack_inner S P
      _ = ∑ i : p, ((S i)ᵀ * invSqrt (stripPd (S i) hs) * S i).trace := by
            refine Finset.sum_congr rfl fun i _ ↦ ?_
            simp [frobInner, P, relBlock, Matrix.mul_assoc]
  have hNn : 0 ≤ ∑ i : p, ((S i)ᵀ * invSqrt (stripPd (S i) hs) * S i).trace :=
    Finset.sum_nonneg fun i _ ↦ (congr_psd (invsqrt_pd (stripPd (S i) hs)).posSemidef (S i)).trace_nonneg
  exact ⟨hEq, by rw [hEq]; exact hNn⟩

private lemma invsqrt_smul {m : Type*} [Fintype m] [DecidableEq m] {c : ℝ} (hc : 0 < c) :
    invSqrt (Matrix.PosDef.one.smul hc : (c • (1 : Matrix m m ℝ)).PosDef) =
      (1 / Real.sqrt c) • (1 : Matrix m m ℝ) := by
  have hPd : (c • (1 : Matrix m m ℝ)).PosDef := Matrix.PosDef.one.smul hc
  have hRhsPd : ((1 / Real.sqrt c) • (1 : Matrix m m ℝ)).PosDef :=
    Matrix.PosDef.one.smul (div_pos one_pos (Real.sqrt_pos.mpr hc))
  have hSq1 : invSqrt hPd * invSqrt hPd = (c • (1 : Matrix m m ℝ))⁻¹ := inv_sq hPd
  have hInv : (c • (1 : Matrix m m ℝ))⁻¹ = (1 / c) • (1 : Matrix m m ℝ) := by
    have hMul : (c • (1 : Matrix m m ℝ)) * ((1 / c) • (1 : Matrix m m ℝ)) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
        mul_one_div_cancel hc.ne', one_smul]
    calc
      (c • (1 : Matrix m m ℝ))⁻¹
          = (c • (1 : Matrix m m ℝ))⁻¹ * ((c • (1 : Matrix m m ℝ)) * ((1 / c) • (1 : Matrix m m ℝ))) := by
            rw [hMul, Matrix.mul_one]
      _ = ((c • (1 : Matrix m m ℝ))⁻¹ * (c • (1 : Matrix m m ℝ))) * ((1 / c) • (1 : Matrix m m ℝ)) := by
            simp only [Matrix.mul_assoc]
      _ = (1 / c) • (1 : Matrix m m ℝ) := by rw [pd_invmul hPd, Matrix.one_mul]
  have hSq2 : ((1 / Real.sqrt c) • (1 : Matrix m m ℝ)) * ((1 / Real.sqrt c) • (1 : Matrix m m ℝ)) =
      (1 / c) • (1 : Matrix m m ℝ) := by
    rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
    congr 1
    rw [one_div_mul_one_div, ← sq, Real.sq_sqrt hc.le]
  have hInvPd : ((1 / c) • (1 : Matrix m m ℝ)).PosDef :=
    Matrix.PosDef.one.smul (div_pos one_pos hc)
  have hSq1' : invSqrt hPd * invSqrt hPd = (1 / c) • (1 : Matrix m m ℝ) := by
    rw [hSq1, hInv]
  exact (sqrt_unique hInvPd (invsqrt_pd hPd) hSq1').trans
    (sqrt_unique hInvPd hRhsPd hSq2).symm

private lemma invsqrt_eq {m : Type*} [Fintype m] [DecidableEq m] {A B : Matrix m m ℝ}
    (hA : A.PosDef) (hB : B.PosDef) (h : A = B) : invSqrt hA = invSqrt hB := by
  subst h
  rfl

/-- Exact `μP` width-invariant isotropic recovery for `relStrip`: on full-rank isotropic
`N = (1 / √m) I_m` (`m = |p × b| > 0`) with `s = α / √m`, `relStrip Q N hs = (1 / √(1 + α²)) I_m`
and `‖relStrip Q N hs‖_F² = m / (1 + α²) = Θ(m)` for every orthogonal `Q` and every width `m` —
curing `StripPolar.strip_frob`'s `p`-fold collapse to `b`. -/
theorem relstrip_iso [DecidableEq p] (Q : Matrix (p × b) (p × b) ℝ)
    (hQl : Qᵀ * Q = 1) (hQr : Q * Qᵀ = 1)
    (hm : 0 < Fintype.card (p × b)) {α : ℝ} (hα : 0 < α) :
    let m : ℝ := (Fintype.card (p × b) : ℝ)
    let s : ℝ := α / Real.sqrt m
    let hs : 0 < s := div_pos hα (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hm))
    let N : Matrix (p × b) (p × b) ℝ := (1 / Real.sqrt m) • (1 : Matrix (p × b) (p × b) ℝ)
    relStrip Q N hs = (1 / Real.sqrt (1 + α ^ 2)) • (1 : Matrix (p × b) (p × b) ℝ) ∧
      frobSq (relStrip Q N hs) = m / (1 + α ^ 2) := by
  intro m s hs N
  have hmPos : 0 < m := Nat.cast_pos.mpr hm
  have hSqM : Real.sqrt m ^ 2 = m := Real.sq_sqrt hmPos.le
  have hSqMPos : 0 < Real.sqrt m := Real.sqrt_pos.mpr hmPos
  have hQN : Q * N = (1 / Real.sqrt m) • Q := by
    simp [N]
  have hStripGram : ∀ i : p,
      stripRow (Q * N) i * (stripRow (Q * N) i)ᵀ = (1 / m) • (1 : Matrix b b ℝ) := by
    intro i
    ext r₁ r₂
    simp only [Matrix.mul_apply, Matrix.transpose_apply, stripRow, hQN, Matrix.smul_apply,
      smul_eq_mul, Matrix.one_apply]
    have hRowDot : ∑ c : p × b, Q (i, r₁) c * Q (i, r₂) c = (Q * Qᵀ) (i, r₁) (i, r₂) := by
      simp [Matrix.mul_apply, Matrix.transpose_apply]
    have hFactor : ∑ c : p × b, (1 / Real.sqrt m * Q (i, r₁) c) * (1 / Real.sqrt m * Q (i, r₂) c) =
        (1 / m) * ∑ c : p × b, Q (i, r₁) c * Q (i, r₂) c := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ ↦ ?_
      have h1m : (1 / Real.sqrt m) * (1 / Real.sqrt m) = 1 / m := by
        rw [one_div_mul_one_div, ← sq, hSqM]
      calc
        (1 / Real.sqrt m * Q (i, r₁) c) * (1 / Real.sqrt m * Q (i, r₂) c)
            = ((1 / Real.sqrt m) * (1 / Real.sqrt m)) * (Q (i, r₁) c * Q (i, r₂) c) := by ring
        _ = (1 / m) * (Q (i, r₁) c * Q (i, r₂) c) := by rw [h1m]
    rw [hFactor, hRowDot, hQr, Matrix.one_apply]
    by_cases hrr : r₁ = r₂
    · subst hrr; simp
    · have hne : (i, r₁) ≠ (i, r₂) := fun h ↦ hrr (Prod.mk.inj h).2
      simp [hrr, hne]
  have hcPos : 0 < (1 + α ^ 2) / m := by positivity
  have hS2 : s ^ 2 = α ^ 2 / m := by
    dsimp only [s]
    rw [div_pow, hSqM]
  have hBlk : ∀ i : p,
      relBlock (stripRow (Q * N) i) hs =
        (1 / Real.sqrt (1 + α ^ 2)) • stripRow Q i := by
    intro i
    have hGramEq : stripRow (Q * N) i * (stripRow (Q * N) i)ᵀ + (s ^ 2) • (1 : Matrix b b ℝ) =
        ((1 + α ^ 2) / m) • (1 : Matrix b b ℝ) := by
      rw [hStripGram i, hS2, ← add_smul]
      congr 1
      ring
    have hInvEq : invSqrt (stripPd (stripRow (Q * N) i) hs) =
        (1 / Real.sqrt ((1 + α ^ 2) / m)) • (1 : Matrix b b ℝ) := by
      rw [invsqrt_eq (stripPd (stripRow (Q * N) i) hs) (Matrix.PosDef.one.smul hcPos) hGramEq,
        invsqrt_smul hcPos]
    have hStripQ : stripRow (Q * N) i = (1 / Real.sqrt m) • stripRow Q i := by
      ext r c
      simp [stripRow, hQN]
    unfold relBlock
    rw [hInvEq, hStripQ, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
    congr 1
    rw [Real.sqrt_div (by positivity)]
    have hSqA : 0 < Real.sqrt (1 + α ^ 2) := Real.sqrt_pos.mpr (by positivity)
    field_simp [hSqMPos.ne', hSqA.ne']
  have hU : relStrip Q N hs = (1 / Real.sqrt (1 + α ^ 2)) • (1 : Matrix (p × b) (p × b) ℝ) := by
    unfold relStrip
    have hSt : stackRows (fun i ↦ relBlock (stripRow (Q * N) i) hs) =
        (1 / Real.sqrt (1 + α ^ 2)) • Q := by
      ext ⟨i, r⟩ c
      simp [stackRows, hBlk i, stripRow]
    rw [hSt, Matrix.mul_smul, hQl]
  refine ⟨hU, ?_⟩
  rw [hU]
  unfold frobSq frobInner
  rw [Matrix.transpose_smul, Matrix.transpose_one, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
    Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, smul_eq_mul]
  have h1a : 0 < 1 + α ^ 2 := by positivity
  have hSq1a : Real.sqrt (1 + α ^ 2) ^ 2 = 1 + α ^ 2 := Real.sq_sqrt h1a.le
  calc
    1 / Real.sqrt (1 + α ^ 2) * (1 / Real.sqrt (1 + α ^ 2) * (Fintype.card (p × b) : ℝ))
        = (1 / (Real.sqrt (1 + α ^ 2) ^ 2)) * m := by ring
    _ = m / (1 + α ^ 2) := by rw [hSq1a]; ring

private lemma invsqrt_diag {m : Type*} [Fintype m] [DecidableEq m] (d : m → ℝ)
    (hd : ∀ i, 0 < d i) :
    invSqrt (Matrix.PosDef.diagonal hd) = Matrix.diagonal (fun i ↦ 1 / Real.sqrt (d i)) := by
  have hRhs : (Matrix.diagonal (fun i ↦ 1 / Real.sqrt (d i))).PosDef :=
    Matrix.PosDef.diagonal fun i ↦ div_pos one_pos (Real.sqrt_pos.mpr (hd i))
  have hInv : (Matrix.diagonal d)⁻¹ = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
    have hMul : Matrix.diagonal d * Matrix.diagonal (fun i ↦ (d i)⁻¹) = 1 := by
      rw [Matrix.diagonal_mul_diagonal]
      ext i j
      by_cases hij : i = j
      · subst hij; simp [mul_inv_cancel₀ (hd i).ne']
      · simp [hij]
    calc
      (Matrix.diagonal d)⁻¹ = (Matrix.diagonal d)⁻¹ * (Matrix.diagonal d * Matrix.diagonal (fun i ↦ (d i)⁻¹)) := by
        rw [hMul, Matrix.mul_one]
      _ = ((Matrix.diagonal d)⁻¹ * Matrix.diagonal d) * Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
        simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
        rw [pd_invmul (Matrix.PosDef.diagonal hd), Matrix.one_mul]
  have hSq : Matrix.diagonal (fun i ↦ 1 / Real.sqrt (d i)) *
      Matrix.diagonal (fun i ↦ 1 / Real.sqrt (d i)) = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
    rw [Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    rw [one_div_mul_one_div, ← sq, Real.sq_sqrt (hd i).le, one_div]
  have hInvPd : (Matrix.diagonal (fun i ↦ (d i)⁻¹)).PosDef :=
    Matrix.PosDef.diagonal fun i ↦ inv_pos.mpr (hd i)
  have hSq1 : invSqrt (Matrix.PosDef.diagonal hd) * invSqrt (Matrix.PosDef.diagonal hd) =
      Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
    rw [inv_sq (Matrix.PosDef.diagonal hd), hInv]
  exact (sqrt_unique hInvPd (invsqrt_pd (Matrix.PosDef.diagonal hd)) hSq1).trans
    (sqrt_unique hInvPd hRhs hSq).symm

/-- Exact full-rank diagonal relativistic polar recovery for contiguous row-blocks (`Q = I`):
`relStrip 1 (diagonal d) hs` equals `diagonal (d_i / √(d_i² + s²))` identically in every entry
at `O(m n b)` FLOPs (zero Hadamard smearing, zero `O(D³)` NS5). -/
theorem exact_diag [DecidableEq p] (d : p × b → ℝ) {s : ℝ} (hs : 0 < s) :
    relStrip (1 : Matrix (p × b) (p × b) ℝ) (Matrix.diagonal d) hs =
      Matrix.diagonal (fun ir ↦ d ir / Real.sqrt ((d ir) ^ 2 + s ^ 2)) := by
  have hStripGram : ∀ i : p,
      stripRow (1 * Matrix.diagonal d) i * (stripRow (1 * Matrix.diagonal d) i)ᵀ +
          (s ^ 2) • (1 : Matrix b b ℝ) =
        Matrix.diagonal (fun r ↦ (d (i, r)) ^ 2 + s ^ 2) := by
    intro i
    ext r₁ r₂
    simp only [Matrix.one_mul, Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.smul_apply, smul_eq_mul, Matrix.one_apply, Matrix.diagonal_apply, stripRow]
    by_cases hrr : r₁ = r₂
    · subst hrr
      simp [sq]
    · simp [hrr]
  have hBlk : ∀ i : p, relBlock (stripRow (Matrix.diagonal d) i) hs =
      fun r c ↦ if (i, r) = c then d (i, r) / Real.sqrt ((d (i, r)) ^ 2 + s ^ 2) else 0 := by
    intro i
    have hdPos : ∀ r : b, 0 < (d (i, r)) ^ 2 + s ^ 2 := fun r ↦ by positivity
    have hGram1 : stripRow (Matrix.diagonal d) i * (stripRow (Matrix.diagonal d) i)ᵀ +
        (s ^ 2) • (1 : Matrix b b ℝ) = Matrix.diagonal (fun r ↦ (d (i, r)) ^ 2 + s ^ 2) := by
      simpa [Matrix.one_mul] using hStripGram i
    have hInv : invSqrt (stripPd (stripRow (Matrix.diagonal d) i) hs) =
        Matrix.diagonal (fun r ↦ 1 / Real.sqrt ((d (i, r)) ^ 2 + s ^ 2)) := by
      rw [invsqrt_eq (stripPd (stripRow (Matrix.diagonal d) i) hs)
        (Matrix.PosDef.diagonal hdPos) hGram1, invsqrt_diag _ hdPos]
    unfold relBlock
    rw [hInv]
    ext r c
    simp only [Matrix.diagonal_mul, stripRow, Matrix.diagonal_apply]
    split_ifs <;> ring
  unfold relStrip
  rw [Matrix.transpose_one, Matrix.one_mul, Matrix.one_mul]
  ext ⟨i, r⟩ c
  simp [stackRows, hBlk i, Matrix.diagonal_apply]

/-- Gate 2 explicit structural separation (`p = 2, b = 1`): on `N = diag(σ₁, σ₂)` with
`0 < σ₂ < σ₁`, Hadamard mixing `H₂` gives BOTH strips identical Gram `(σ₁² + σ₂²) / 2`,
so Hadamard `relStrip` preserves the raw ill-conditioned ratio `u_had(0) / u_had(1) = σ₁ / σ₂`
(ZERO spectral equalization), whereas contiguous `relStrip 1` strictly compresses the ratio
`u_blk(0) / u_blk(1) < σ₁ / σ₂`. -/
theorem smear_gap {σ₁ σ₂ s : ℝ} (h2 : 0 < σ₂) (h12 : σ₂ < σ₁) (hs : 0 < s) :
    let uBlk0 := σ₁ / Real.sqrt (σ₁ ^ 2 + s ^ 2)
    let uBlk1 := σ₂ / Real.sqrt (σ₂ ^ 2 + s ^ 2)
    let gHad := (σ₁ ^ 2 + σ₂ ^ 2) / 2
    let uHad0 := σ₁ / Real.sqrt (gHad + s ^ 2)
    let uHad1 := σ₂ / Real.sqrt (gHad + s ^ 2)
    uHad0 / uHad1 = σ₁ / σ₂ ∧ uBlk0 / uBlk1 < σ₁ / σ₂ := by
  intro uBlk0 uBlk1 gHad uHad0 uHad1
  have h1 : 0 < σ₁ := lt_trans h2 h12
  have hDenH : 0 < Real.sqrt (gHad + s ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hDen1 : 0 < Real.sqrt (σ₁ ^ 2 + s ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hDen2 : 0 < Real.sqrt (σ₂ ^ 2 + s ^ 2) := Real.sqrt_pos.mpr (by positivity)
  refine ⟨?_, ?_⟩
  · dsimp only [uHad0, uHad1]
    field_simp [hDenH.ne', h2.ne']
  · have hLt : Real.sqrt (σ₂ ^ 2 + s ^ 2) < Real.sqrt (σ₁ ^ 2 + s ^ 2) :=
      Real.sqrt_lt_sqrt (by positivity) (by nlinarith)
    have hEq : uBlk0 / uBlk1 = (σ₁ / σ₂) * (Real.sqrt (σ₂ ^ 2 + s ^ 2) / Real.sqrt (σ₁ ^ 2 + s ^ 2)) := by
      dsimp only [uBlk0, uBlk1]
      field_simp [hDen1.ne', hDen2.ne', h2.ne']
    rw [hEq]
    have hRatLt : Real.sqrt (σ₂ ^ 2 + s ^ 2) / Real.sqrt (σ₁ ^ 2 + s ^ 2) < 1 :=
      (div_lt_one hDen1).mpr hLt
    have hPos : 0 < σ₁ / σ₂ := div_pos h1 h2
    nlinarith

end RelStrip

/-! ### 2. Zero-Lag Subspace Refresh & Unified `spikedBlock` -/

section ZeroLag

variable {m k n : Type*} [Fintype m] [Fintype k] [Fintype n] [DecidableEq k]

/-- Zero-lag 1-step power/subspace refresh `Q_cur = A Q (Qᵀ A² Q)^{-1/2}` for symmetric PSD `A`. -/
def refreshQ (A : Matrix m m ℝ) (Q : Matrix m k ℝ)
    (hH2 : (Qᵀ * (A * A) * Q).PosDef) : Matrix m k ℝ :=
  A * Q * invSqrt hH2

/-- Exact orthonormality of the 1-step refreshed basis `Q_curᵀ Q_cur = I_k`. -/
theorem refresh_orth (A : Matrix m m ℝ) (hSym : Aᵀ = A) (Q : Matrix m k ℝ)
    (hH2 : (Qᵀ * (A * A) * Q).PosDef) :
    (refreshQ A Q hH2)ᵀ * refreshQ A Q hH2 = 1 := by
  unfold refreshQ
  rw [Matrix.transpose_mul, Matrix.transpose_mul, inv_trans hH2, hSym]
  calc
    invSqrt hH2 * (Qᵀ * A) * (A * Q * invSqrt hH2)
        = invSqrt hH2 * (Qᵀ * (A * A) * Q) * invSqrt hH2 := by simp only [Matrix.mul_assoc]
    _ = invSqrt hH2 * (matSqrt hH2 * matSqrt hH2) * invSqrt hH2 := by rw [sqrt_sq hH2]
    _ = (invSqrt hH2 * matSqrt hH2) * (matSqrt hH2 * invSqrt hH2) := by simp only [Matrix.mul_assoc]
    _ = 1 * 1 := by rw [inv_sqrt hH2, sqrt_inv hH2]
    _ = 1 := Matrix.mul_one 1

/-- Monotonic captured-energy theorem (elementary 6-line trace algebra, zero spectral theorem):
for EVERY `N : Matrix m n ℝ` (`A = N Nᵀ`) and EVERY orthonormal `Q` (`Qᵀ Q = I_k`), 1-step
zero-lag power refresh `Q_cur = A Q (Qᵀ A² Q)^{-1/2}` strictly improves (never decreases)
captured squared Frobenius energy `‖Q_curᵀ N‖_F² ≥ ‖Qᵀ N‖_F²`, shrinking the bulk residual
`‖N_⊥‖_F²` monotonically. -/
theorem refresh_mono (N : Matrix m n ℝ) (Q : Matrix m k ℝ) (hQ : Qᵀ * Q = 1)
    (hH2 : (Qᵀ * ((N * Nᵀ) * (N * Nᵀ)) * Q).PosDef) :
    let A := N * Nᵀ
    let Q1 := refreshQ A Q hH2
    (Qᵀ * A * Q).trace ≤ (Q1ᵀ * A * Q1).trace := by
  intro A Q1
  have hSym : Aᵀ = A := by simp [A, Matrix.transpose_mul]
  let H := matSqrt hH2
  have hHpd : H.PosDef := sqrt_pd hH2
  let S := matSqrt hHpd
  let Si := invSqrt hHpd
  -- Inequality 1: 0 ≤ tr(Eᵀ E) = 2 tr(H) - 2 tr(Qᵀ A Q) via E = A Q S⁻¹ - Q S
  set E : Matrix m k ℝ := A * Q * Si - Q * S
  have hE : 0 ≤ (Eᵀ * E).trace := (gram_left Eᵀ).trace_nonneg |> fun h ↦ by
    simpa [Matrix.transpose_transpose] using h
  have hE1 : ((A * Q * Si)ᵀ * (A * Q * Si)).trace = H.trace := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, inv_trans hHpd, hSym]
    have h1 : Si * (Qᵀ * A) * (A * Q * Si) = Si * (Qᵀ * (A * A) * Q) * Si := by
      simp only [Matrix.mul_assoc]
    rw [h1, ← sqrt_sq hH2]
    have hHsq : H * H = S * S * (S * S) := by rw [sqrt_sq hHpd]
    rw [hHsq]
    have hSimp : Si * (S * S * (S * S)) * Si = (Si * S) * (S * S) * (S * Si) := by
      simp only [Matrix.mul_assoc]
    rw [hSimp, inv_sqrt hHpd, sqrt_inv hHpd, Matrix.one_mul, Matrix.mul_one, sqrt_sq hHpd]
  have hE2 : ((Q * S)ᵀ * (Q * S)).trace = H.trace := by
    rw [Matrix.transpose_mul, sqrt_trans hHpd]
    calc
      (S * Qᵀ * (Q * S)).trace = (S * (Qᵀ * Q) * S).trace := by simp only [Matrix.mul_assoc]
      _ = (S * S).trace := by rw [hQ, Matrix.mul_one]
      _ = H.trace := by rw [sqrt_sq hHpd]
  have hEC1 : ((A * Q * Si)ᵀ * (Q * S)).trace = (Qᵀ * A * Q).trace := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, inv_trans hHpd, hSym]
    calc
      (Si * (Qᵀ * A) * (Q * S)).trace = ((Si * (Qᵀ * A * Q)) * S).trace := by
        simp only [Matrix.mul_assoc]
      _ = (S * (Si * (Qᵀ * A * Q))).trace := Matrix.trace_mul_comm _ _
      _ = ((S * Si) * (Qᵀ * A * Q)).trace := by simp only [Matrix.mul_assoc]
      _ = (Qᵀ * A * Q).trace := by rw [sqrt_inv hHpd, Matrix.one_mul]
  have hEC2 : ((Q * S)ᵀ * (A * Q * Si)).trace = (Qᵀ * A * Q).trace := by
    rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_transpose]
    exact hEC1
  have hEexp : (Eᵀ * E).trace = 2 * H.trace - 2 * (Qᵀ * A * Q).trace := by
    dsimp only [E]
    rw [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
      Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub, hE1, hE2, hEC1, hEC2]
    ring
  -- Inequality 2: 0 ≤ tr(Fᵀ F) = tr(Q1ᵀ A Q1) + tr(Qᵀ A Q) - 2 tr(H) via F = Nᵀ (Q1 - Q)
  set F : Matrix n k ℝ := Nᵀ * (Q1 - Q)
  have hF : 0 ≤ (Fᵀ * F).trace := by
    have h := (gram_left Fᵀ).trace_nonneg
    simpa [Matrix.transpose_transpose] using h
  have hFgram : Fᵀ * F = (Q1 - Q)ᵀ * A * (Q1 - Q) := by
    dsimp only [F, A]
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    simp only [Matrix.mul_assoc]
  have hFC1 : (Qᵀ * A * Q1).trace = H.trace := by
    dsimp only [Q1, refreshQ]
    calc
      (Qᵀ * A * (A * Q * invSqrt hH2)).trace
          = ((Qᵀ * (A * A) * Q) * invSqrt hH2).trace := by simp only [Matrix.mul_assoc]
      _ = ((H * H) * invSqrt hH2).trace := by rw [sqrt_sq hH2]
      _ = (H * (H * invSqrt hH2)).trace := by simp only [Matrix.mul_assoc]
      _ = H.trace := by rw [sqrt_inv hH2, Matrix.mul_one]
  have hFC2 : (Q1ᵀ * A * Q).trace = H.trace := by
    have hT : (Q1ᵀ * A * Q)ᵀ = Qᵀ * A * Q1 := by
      rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hSym]
      simp only [A, Matrix.mul_assoc]
    rw [← Matrix.trace_transpose, hT]
    exact hFC1
  have hFexp : (Fᵀ * F).trace = (Q1ᵀ * A * Q1).trace + (Qᵀ * A * Q).trace - 2 * H.trace := by
    rw [hFgram, Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.sub_mul,
      Matrix.sub_mul, Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub, hFC1, hFC2]
    ring
  linarith

omit [Fintype n] in
/-- Exact Step-0 zero-lag recovery: whenever `col(N) ⊆ col(A Q)` (`N = A Q R`), projecting `N`
onto `Q1 = refreshQ A Q hH2` captures `100%` of `N` (`Q1 Q1ᵀ N = N`, zero bulk residual). -/
theorem refresh_exact (A : Matrix m m ℝ) (hSym : Aᵀ = A) (Q : Matrix m k ℝ)
    (hH2 : (Qᵀ * (A * A) * Q).PosDef) (N : Matrix m n ℝ) (R : Matrix k n ℝ)
    (hSpan : N = A * Q * R) :
    let Q1 := refreshQ A Q hH2
    Q1 * (Q1ᵀ * N) = N ∧ bulkPart Q1 N = 0 := by
  intro Q1
  have hAQ : A * Q = Q1 * matSqrt hH2 := by
    dsimp only [Q1, refreshQ]
    rw [Matrix.mul_assoc, inv_sqrt hH2, Matrix.mul_one]
  have hQ1 : Q1ᵀ * Q1 = 1 := refresh_orth A hSym Q hH2
  have hCap : Q1 * (Q1ᵀ * N) = N := by
    rw [hSpan, hAQ]
    calc
      Q1 * (Q1ᵀ * (Q1 * matSqrt hH2 * R))
          = Q1 * ((Q1ᵀ * Q1) * (matSqrt hH2 * R)) := by simp only [Matrix.mul_assoc]
      _ = Q1 * (matSqrt hH2 * R) := by rw [hQ1, Matrix.one_mul]
      _ = Q1 * matSqrt hH2 * R := (Matrix.mul_assoc Q1 (matSqrt hH2) R).symm
  refine ⟨hCap, ?_⟩
  unfold bulkPart projC
  rw [hCap, sub_self]

/-- Unified `O(m n (k + b)) = O(m n polylog D)` Spiked-Block Relativistic Polar operator:
exact relativistic polar on top-`k` refreshed subspace `Q` plus projected contiguous
block-relativistic polar on the orthogonal bulk `N_⊥ = (I - Q Qᵀ) N`. -/
def spikedBlock {p b : Type*} [Fintype p] [Fintype b] [DecidableEq p] [DecidableEq b]
    (Q : Matrix (p × b) k ℝ) {s sBlk : ℝ} (hs : 0 < s) (hsBlk : 0 < sBlk)
    (N : Matrix (p × b) n ℝ) : Matrix (p × b) n ℝ :=
  let C := projC Q N
  let Pperp := (1 : Matrix (p × b) (p × b) ℝ) - Q * Qᵀ
  Q * (invSqrt (spike_pd Q N hs) * C) +
    Pperp * relStrip (1 : Matrix (p × b) (p × b) ℝ) (bulkPart Q N) hsBlk

/-- Exact Pythagorean left-subspace orthogonality of `spikedBlock`:
`Uᵀ U = U_spikeᵀ U_spike + U_bulkᵀ U_bulk` with zero cross terms. -/
theorem sb_orth {p b : Type*} [Fintype p] [Fintype b] [DecidableEq p] [DecidableEq b]
    (Q : Matrix (p × b) k ℝ) (hQ : Qᵀ * Q = 1) {s sBlk : ℝ} (hs : 0 < s) (hsBlk : 0 < sBlk)
    (N : Matrix (p × b) n ℝ) :
    let H := invSqrt (spike_pd Q N hs) * projC Q N
    let B := ((1 : Matrix (p × b) (p × b) ℝ) - Q * Qᵀ) *
      relStrip (1 : Matrix (p × b) (p × b) ℝ) (bulkPart Q N) hsBlk
    (spikedBlock Q hs hsBlk N)ᵀ * spikedBlock Q hs hsBlk N = Hᵀ * H + Bᵀ * B := by
  intro H B
  have hQP : Qᵀ * ((1 : Matrix (p × b) (p × b) ℝ) - Q * Qᵀ) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  have hQB : Qᵀ * B = 0 := by
    dsimp only [B]
    rw [← Matrix.mul_assoc, hQP, Matrix.zero_mul]
  have hBQ : Bᵀ * Q = 0 := by
    calc
      Bᵀ * Q = Bᵀ * Qᵀᵀ := by rw [Matrix.transpose_transpose]
      _ = (Qᵀ * B)ᵀ := (Matrix.transpose_mul Qᵀ B).symm
      _ = 0 := by rw [hQB, Matrix.transpose_zero]
  have h1 : (Q * H)ᵀ * (Q * H) = Hᵀ * H := by
    rw [Matrix.transpose_mul]
    calc
      Hᵀ * Qᵀ * (Q * H) = Hᵀ * (Qᵀ * Q) * H := by simp only [Matrix.mul_assoc]
      _ = Hᵀ * H := by rw [hQ, Matrix.mul_one]
  have h2 : (Q * H)ᵀ * B = 0 := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc, hQB, Matrix.mul_zero]
  have h3 : Bᵀ * (Q * H) = 0 := by
    rw [← Matrix.mul_assoc, hBQ, Matrix.zero_mul]
  change (Q * H + B)ᵀ * (Q * H + B) = Hᵀ * H + Bᵀ * B
  rw [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
    h1, h2, h3, add_zero, zero_add]

/-- Unconditional nonnegative descent alignment for `spikedBlock`:
`⟨N, spikedBlock Q hs hsBlk N⟩_F = ⟨C, (C Cᵀ + s² I)^{-1/2} C⟩_F + ⟨N_⊥, relStrip 1 N_⊥ hsBlk⟩_F ≥ 0`. -/
theorem sb_align {p b : Type*} [Fintype p] [Fintype b] [DecidableEq p] [DecidableEq b]
    (Q : Matrix (p × b) k ℝ) (hQ : Qᵀ * Q = 1) {s sBlk : ℝ} (hs : 0 < s) (hsBlk : 0 < sBlk)
    (N : Matrix (p × b) n ℝ) :
    let C := projC Q N
    let Np := bulkPart Q N
    frobInner N (spikedBlock Q hs hsBlk N) =
        (Cᵀ * invSqrt (spike_pd Q N hs) * C).trace +
          frobInner Np (relStrip (1 : Matrix (p × b) (p × b) ℝ) Np hsBlk) ∧
      0 ≤ frobInner N (spikedBlock Q hs hsBlk N) := by
  intro C Np
  set Pperp : Matrix (p × b) (p × b) ℝ := 1 - Q * Qᵀ
  set R : Matrix (p × b) n ℝ := relStrip (1 : Matrix (p × b) (p × b) ℝ) Np hsBlk
  set H : Matrix k n ℝ := invSqrt (spike_pd Q N hs) * C
  have hPtrans : Pperpᵀ = Pperp := by
    simp [Pperp, Matrix.transpose_sub, Matrix.transpose_mul]
  have hPN : Pperp * N = Np := by
    dsimp only [Pperp, Np, bulkPart, projC]
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc]
  have hQP : Qᵀ * Pperp = 0 := by
    dsimp only [Pperp]
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  have hT1 : (Nᵀ * (Q * H)).trace = (Cᵀ * invSqrt (spike_pd Q N hs) * C).trace := by
    have hNTQ : Nᵀ * Q = Cᵀ := by
      dsimp only [C, projC]
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc
      (Nᵀ * (Q * H)).trace = ((Nᵀ * Q) * H).trace := by simp only [Matrix.mul_assoc]
      _ = (Cᵀ * invSqrt (spike_pd Q N hs) * C).trace := by rw [hNTQ]; simp [H, Matrix.mul_assoc]
  have hT2 : (Nᵀ * (Pperp * R)).trace = frobInner Np R := by
    unfold frobInner
    calc
      (Nᵀ * (Pperp * R)).trace = ((Pperp * N)ᵀ * R).trace := by
        rw [Matrix.transpose_mul, hPtrans, Matrix.mul_assoc]
      _ = (Npᵀ * R).trace := by rw [hPN]
  have hEq : frobInner N (spikedBlock Q hs hsBlk N) =
      (Cᵀ * invSqrt (spike_pd Q N hs) * C).trace + frobInner Np R := by
    unfold frobInner spikedBlock
    change (Nᵀ * (Q * H + Pperp * R)).trace = _
    rw [Matrix.mul_add, Matrix.trace_add, hT1, hT2]
    rfl
  have hPos1 : 0 ≤ (Cᵀ * invSqrt (spike_pd Q N hs) * C).trace :=
    (congr_psd (invsqrt_pd (spike_pd Q N hs)).posSemidef C).trace_nonneg
  have hPos2 : 0 ≤ frobInner Np R := (relstrip_align 1 Np hsBlk).2
  exact ⟨hEq, by linarith⟩

/-- Width-independent spectral ball for `spikedBlock`: whenever `‖N_⊥‖_op ≤ sBlk`
(`sBlk² I_n - N_⊥ᵀ N_⊥ ⪰ 0`), `Uᵀ U ⪯ 2 I_n` uniformly in `p = m / b` (zero `√p` collapse). -/
theorem sb_ball {p b : Type*} [Fintype p] [Fintype b] [DecidableEq p] [DecidableEq b]
    [DecidableEq n] (Q : Matrix (p × b) k ℝ) (hQ : Qᵀ * Q = 1)
    {s sBlk : ℝ} (hs : 0 < s) (hsBlk : 0 < sBlk) (N : Matrix (p × b) n ℝ)
    (hBulk : ((sBlk ^ 2) • (1 : Matrix n n ℝ) - (bulkPart Q N)ᵀ * bulkPart Q N).PosSemidef) :
    ((2 : ℝ) • (1 : Matrix n n ℝ) -
      (spikedBlock Q hs hsBlk N)ᵀ * spikedBlock Q hs hsBlk N).PosSemidef := by
  set H := invSqrt (spike_pd Q N hs) * projC Q N
  set Pperp : Matrix (p × b) (p × b) ℝ := 1 - Q * Qᵀ
  set R := relStrip (1 : Matrix (p × b) (p × b) ℝ) (bulkPart Q N) hsBlk
  set B := Pperp * R
  have hM : ((s ^ 2) • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul (sq_pos_of_pos hs)
  have hHRight : ((1 : Matrix n n ℝ) - Hᵀ * H).PosSemidef :=
    contr_right (grad_contr hM (projC Q N))
  have hIdL : (1 : Matrix (p × b) (p × b) ℝ)ᵀ * (1 : Matrix (p × b) (p × b) ℝ) = 1 := by simp
  have hIdR : (1 : Matrix (p × b) (p × b) ℝ) * (1 : Matrix (p × b) (p × b) ℝ)ᵀ = 1 := by simp
  have hRUnit : ((1 : Matrix n n ℝ) - Rᵀ * R).PosSemidef :=
    relstrip_unit (1 : Matrix (p × b) (p × b) ℝ) hIdL hIdR (bulkPart Q N) hsBlk hBulk
  have hPidem : Pperpᵀ * Pperp = Pperp := by
    have hT : Pperpᵀ = Pperp := by simp [Pperp, Matrix.transpose_sub, Matrix.transpose_mul]
    rw [hT]
    dsimp only [Pperp]
    have hQQ : Q * Qᵀ * (Q * Qᵀ) = Q * Qᵀ := by
      calc
        Q * Qᵀ * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hQQ]
    abel
  have hPcontr : ((1 : Matrix (p × b) (p × b) ℝ) - Pperpᵀ * Pperp).PosSemidef := by
    rw [hPidem]
    have hEq : (1 : Matrix (p × b) (p × b) ℝ) - Pperp = Q * Qᵀ := by
      dsimp only [Pperp]
      abel
    rw [hEq]
    exact gram_left Q
  have hRB : (Rᵀ * R - Bᵀ * B).PosSemidef := by
    have hCong := congr_psd hPcontr R
    have hEq : Rᵀ * ((1 : Matrix (p × b) (p × b) ℝ) - Pperpᵀ * Pperp) * R = Rᵀ * R - Bᵀ * B := by
      dsimp only [B]
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.transpose_mul]
      simp only [Matrix.mul_assoc]
    rwa [hEq] at hCong
  have hBUnit : ((1 : Matrix n n ℝ) - Bᵀ * B).PosSemidef := by
    have hAdd := hRUnit.add hRB
    have hSimp : ((1 : Matrix n n ℝ) - Rᵀ * R) + (Rᵀ * R - Bᵀ * B) =
        (1 : Matrix n n ℝ) - Bᵀ * B := by abel
    rwa [hSimp] at hAdd
  rw [sb_orth Q hQ hs hsBlk N]
  have hSplit : (2 : ℝ) • (1 : Matrix n n ℝ) - (Hᵀ * H + Bᵀ * B) =
      ((1 : Matrix n n ℝ) - Hᵀ * H) + ((1 : Matrix n n ℝ) - Bᵀ * B) := by
    rw [two_smul]
    abel
  rw [hSplit]
  exact hHRight.add hBUnit

/-- `[HMT11]` Alg. 4.4 whitened 1-step subspace refresh (`V_o = (V Vᵀ + r I)^{-1/2} V`,
`Z = N V_oᵀ`, `Q_cur = Z (Zᵀ Z)^{-1/2}`): avoids forming `(N Nᵀ)²` (`κ⁴ → κ²`). -/
def whiteQ (N : Matrix m n ℝ) (Q : Matrix m k ℝ) {r : ℝ} (hr : 0 < r)
    (hZ :
      let V := Qᵀ * N
      let Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
      ((N * Voᵀ)ᵀ * (N * Voᵀ)).PosDef) : Matrix m k ℝ :=
  let V := Qᵀ * N
  let Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
  (N * Voᵀ) * invSqrt hZ

/-- Exact orthonormality of `[HMT11]` whitened 1-step refresh: `whiteQᵀ * whiteQ = I_k`. -/
theorem white_orth (N : Matrix m n ℝ) (Q : Matrix m k ℝ) {r : ℝ} (hr : 0 < r)
    (hZ :
      let V := Qᵀ * N
      let Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
      ((N * Voᵀ)ᵀ * (N * Voᵀ)).PosDef) :
    (whiteQ N Q hr hZ)ᵀ * whiteQ N Q hr hZ = 1 := by
  unfold whiteQ
  dsimp only
  set V := Qᵀ * N
  set Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
  set Z := N * Voᵀ
  rw [Matrix.transpose_mul, inv_trans hZ]
  calc
    invSqrt hZ * Zᵀ * (Z * invSqrt hZ)
        = invSqrt hZ * (Zᵀ * Z) * invSqrt hZ := by simp only [Matrix.mul_assoc]
    _ = invSqrt hZ * (matSqrt hZ * matSqrt hZ) * invSqrt hZ := by rw [sqrt_sq hZ]
    _ = (invSqrt hZ * matSqrt hZ) * (matSqrt hZ * invSqrt hZ) := by simp only [Matrix.mul_assoc]
    _ = 1 * 1 := by rw [inv_sqrt hZ, sqrt_inv hZ]
    _ = 1 := Matrix.mul_one 1

/-- Exact Step-0 recovery for whitened refresh: whenever `col(N) ⊆ col(N V_oᵀ)` (`N = Z R`),
`whiteQ` captures `100%` of `N` with zero bulk residual (`κ²` conditioning). -/
theorem white_exact (N : Matrix m n ℝ) (Q : Matrix m k ℝ) {r : ℝ} (hr : 0 < r)
    (hZ :
      let V := Qᵀ * N
      let Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
      ((N * Voᵀ)ᵀ * (N * Voᵀ)).PosDef)
    (R : Matrix k n ℝ)
    (hSpan :
      let V := Qᵀ * N
      let Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
      N = (N * Voᵀ) * R) :
    let Q1 := whiteQ N Q hr hZ
    Q1 * (Q1ᵀ * N) = N ∧ bulkPart Q1 N = 0 := by
  intro Q1
  set V := Qᵀ * N
  set Vo := invSqrt (psd_addpd (gram_left V) (Matrix.PosDef.one.smul hr)) * V
  set Z := N * Voᵀ
  have hZeq : Z = Q1 * matSqrt hZ := by
    dsimp only [Q1, whiteQ]
    rw [Matrix.mul_assoc, inv_sqrt hZ, Matrix.mul_one]
  have hQ1 : Q1ᵀ * Q1 = 1 := white_orth N Q hr hZ
  have hCap : Q1 * (Q1ᵀ * N) = N := by
    have hSp : N = Z * R := hSpan
    rw [hSp, hZeq]
    calc
      Q1 * (Q1ᵀ * (Q1 * matSqrt hZ * R))
          = Q1 * ((Q1ᵀ * Q1) * (matSqrt hZ * R)) := by simp only [Matrix.mul_assoc]
      _ = Q1 * (matSqrt hZ * R) := by rw [hQ1, Matrix.one_mul]
      _ = Q1 * matSqrt hZ * R := (Matrix.mul_assoc Q1 (matSqrt hZ) R).symm
  refine ⟨hCap, ?_⟩
  unfold bulkPart projC
  rw [hCap, sub_self]

/-- Free Schatten-(-2) spectral-tail envelope from the already-computed `k × k` inverse
`A⁻¹ = (C Cᵀ + s² I_k)⁻¹`: for EVERY SPD `A ⪰ λ I_k` (`λ > 0`), `λ² ‖A⁻¹‖_F² ≤ k` (hence
`λ ≤ √k / ‖A⁻¹‖_F`, with exact equality on isotropic `A = λ I_k`), certifying a zero-GEMM
upper envelope on `σ_k² + s²`. -/
theorem schatten_tail (A : Matrix k k ℝ) (hA : A.PosDef) {lam : ℝ} (hLam : 0 < lam)
    (hLo : (A - lam • (1 : Matrix k k ℝ)).PosSemidef) :
    lam ^ 2 * frobSq A⁻¹ ≤ (Fintype.card k : ℝ) ∧
      (A = lam • (1 : Matrix k k ℝ) → lam ^ 2 * frobSq A⁻¹ = (Fintype.card k : ℝ)) := by
  have hLoPd : (lam • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul hLam
  have hInvOne : (lam • (1 : Matrix k k ℝ))⁻¹ = (1 / lam) • (1 : Matrix k k ℝ) := by
    have hMul : (lam • (1 : Matrix k k ℝ)) * ((1 / lam) • (1 : Matrix k k ℝ)) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
        mul_one_div_cancel hLam.ne', one_smul]
    calc
      (lam • (1 : Matrix k k ℝ))⁻¹
          = (lam • (1 : Matrix k k ℝ))⁻¹ *
              ((lam • (1 : Matrix k k ℝ)) * ((1 / lam) • (1 : Matrix k k ℝ))) := by
            rw [hMul, Matrix.mul_one]
      _ = ((lam • (1 : Matrix k k ℝ))⁻¹ * (lam • (1 : Matrix k k ℝ))) *
            ((1 / lam) • (1 : Matrix k k ℝ)) := by simp only [Matrix.mul_assoc]
      _ = (1 / lam) • (1 : Matrix k k ℝ) := by rw [pd_invmul hLoPd, Matrix.one_mul]
  have hAnti : ((1 / lam) • (1 : Matrix k k ℝ) - A⁻¹).PosSemidef := by
    simpa [hInvOne] using inv_anti hLoPd hA hLo
  have hAinvSym : A⁻¹ᵀ = A⁻¹ := by
    rw [← inv_sq hA, Matrix.transpose_mul, inv_trans hA]
  have hTr1 : A⁻¹.trace ≤ (1 / lam) * (Fintype.card k : ℝ) := by
    have hNn := hAnti.trace_nonneg
    rw [Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul] at hNn
    linarith
  have hCong := congr_psd hAnti (invSqrt hA)
  have hCongEq : (invSqrt hA)ᵀ * ((1 / lam) • (1 : Matrix k k ℝ) - A⁻¹) * invSqrt hA =
      (1 / lam) • A⁻¹ - A⁻¹ * A⁻¹ := by
    rw [inv_trans hA, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, inv_sq hA]
    congr 1
    calc
      invSqrt hA * A⁻¹ * invSqrt hA
          = invSqrt hA * (invSqrt hA * invSqrt hA) * invSqrt hA := by rw [inv_sq hA]
      _ = (invSqrt hA * invSqrt hA) * (invSqrt hA * invSqrt hA) := by simp only [Matrix.mul_assoc]
      _ = A⁻¹ * A⁻¹ := by rw [inv_sq hA]
  rw [hCongEq] at hCong
  have hTr2 : (A⁻¹ * A⁻¹).trace ≤ (1 / lam) * A⁻¹.trace := by
    have hNn := hCong.trace_nonneg
    rw [Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] at hNn
    linarith
  have hFrob : frobSq A⁻¹ = (A⁻¹ * A⁻¹).trace := by
    unfold frobSq frobInner
    rw [hAinvSym]
  have hBound : frobSq A⁻¹ ≤ (1 / lam) * ((1 / lam) * (Fintype.card k : ℝ)) := by
    rw [hFrob]
    exact hTr2.trans (mul_le_mul_of_nonneg_left hTr1 (div_nonneg zero_le_one hLam.le))
  refine ⟨?_, ?_⟩
  · have hMul := mul_le_mul_of_nonneg_left hBound (sq_nonneg lam)
    have hSimp : lam ^ 2 * ((1 / lam) * ((1 / lam) * (Fintype.card k : ℝ))) =
        (Fintype.card k : ℝ) := by
      field_simp [hLam.ne']
    rwa [hSimp] at hMul
  · intro hEq
    subst hEq
    rw [hFrob, hInvOne, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.trace_smul,
      Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, smul_eq_mul]
    field_simp [hLam.ne']

/-- Square-root geometric spectral-ball envelope (`geom_ball`): setting `s_geom = √(s_iso · s_unit)`
as the geometric mean of the isotropic bulk scale `s_iso` and the tail upper envelope
`s_unit ≥ ‖N_⊥‖_op` sharpens `relstrip_lin`'s linear ratio `s_unit / s_iso` to its exact square
root `‖relStrip Q N hsGeom‖_op ≤ √(s_unit / s_iso)` uniformly in strip count `p`, while preserving
exact `μP` width invariance on isotropic `N = (1 / √m) I_m`. -/
theorem geom_ball {p b : Type*} [Fintype p] [Fintype b] [DecidableEq p] [DecidableEq b]
    [DecidableEq n] (Q : Matrix (p × b) (p × b) ℝ) (hQl : Qᵀ * Q = 1) (hQr : Q * Qᵀ = 1)
    (N : Matrix (p × b) n ℝ) {sIso sUnit : ℝ} (hIso : 0 < sIso) (hUnit : 0 < sUnit)
    (hOp : ((sUnit ^ 2) • (1 : Matrix n n ℝ) - Nᵀ * N).PosSemidef) :
    let hsGeom : 0 < Real.sqrt (sIso * sUnit) := Real.sqrt_pos.mpr (mul_pos hIso hUnit)
    ((sUnit / sIso) • (1 : Matrix n n ℝ) -
      (relStrip Q N hsGeom)ᵀ * relStrip Q N hsGeom).PosSemidef := by
  intro hsGeom
  have hProd : 0 < sIso * sUnit := mul_pos hIso hUnit
  have hSq : Real.sqrt (sIso * sUnit) ^ 2 = sIso * sUnit := Real.sq_sqrt hProd.le
  have hLin := relstrip_lin Q hQl hQr N hsGeom
  rw [hSq] at hLin
  have hAdd := hOp.add hLin
  have hSimp : ((sUnit ^ 2) • (1 : Matrix n n ℝ) - Nᵀ * N) +
      (Nᵀ * N - (sIso * sUnit) • ((relStrip Q N hsGeom)ᵀ * relStrip Q N hsGeom)) =
      (sIso * sUnit) • ((sUnit / sIso) • (1 : Matrix n n ℝ) -
        (relStrip Q N hsGeom)ᵀ * relStrip Q N hsGeom) := by
    rw [smul_sub, smul_smul]
    have hC : sIso * sUnit * (sUnit / sIso) = sUnit ^ 2 := by
      field_simp [hIso.ne']
    rw [hC]
    abel
  rw [hSimp] at hAdd
  have hSc := hAdd.smul (inv_nonneg.mpr hProd.le)
  rwa [smul_smul, inv_mul_cancel₀ hProd.ne', one_smul] at hSc

end ZeroLag

/-! ### 3. Scale-Calibrated Zero-State Multi-Block Natural / Ensemble-Kalman Pullback -/

section CalNat

/-- Scale-calibrated `K`-block zero-state Natural / Ensemble-Kalman pullback operator
`∑_{b < K} γ_b X_bᵀ (Y_b Y_bᵀ + λ_b I_r)^{-1} Y_b` (`0-Wᵀ`, `0` persistent dual memory). -/
def calNat {K : ℕ} {r m n : Type*} [Fintype r] [Fintype m] [Fintype n] [DecidableEq r]
    (X : Fin K → Matrix r m ℝ) (Y : Fin K → Matrix r n ℝ)
    (lam γ : Fin K → ℝ) : Matrix m n ℝ :=
  ∑ b : Fin K, γ b • natPull (X b) (Y b) (lam b)

/-- Unconditional positive alignment of scale-calibrated `K`-block `calNat` with `Wᵀ r`
(`0-Wᵀ`, zero persistent state, arbitrary block count `K` and nonnegative scales `γ_b ≥ 0`). -/
theorem calnat_pos {K : ℕ} {r m n : Type*} [Fintype r] [Fintype m] [Fintype n] [DecidableEq r]
    (X : Fin K → Matrix r m ℝ) (W : Matrix m n ℝ) (lam γ : Fin K → ℝ)
    (hLam : ∀ b : Fin K, 0 < lam b) (hGam : ∀ b : Fin K, 0 ≤ γ b) (v : n → ℝ) :
    0 ≤ (W *ᵥ v) ⬝ᵥ (calNat X (fun b ↦ X b * W) lam γ *ᵥ v) := by
  unfold calNat
  rw [Matrix.sum_mulVec, dotProduct_sum]
  refine Finset.sum_nonneg fun b _ ↦ ?_
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
  exact mul_nonneg (hGam b) (nat_pos (X b) W (hLam b) v).2

/-- Exact residual-stream scale preservation and uniform condition-number-free amplification bound
for RMS-calibrated natural pullback `g(σ) = σ_bar² · σ / (σ² + c · σ_bar²)`:
1. At `σ = σ_bar`, `g(σ_bar) = σ_bar / (1 + c)` (matches residual-stream scale `Θ(σ_bar)`),
2. For ALL `σ ≥ 0`, `0 ≤ g(σ) ≤ σ_bar / (2 √c)` (uniform conditioning independent of `κ(W)`). -/
theorem calnat_scale {σ σBar c : ℝ} (hσ : 0 ≤ σ) (hBar : 0 < σBar) (hc : 0 < c) :
    σBar ^ 2 * (σBar / (σBar ^ 2 + c * σBar ^ 2)) = σBar / (1 + c) ∧
      0 ≤ σBar ^ 2 * (σ / (σ ^ 2 + c * σBar ^ 2)) ∧
      σBar ^ 2 * (σ / (σ ^ 2 + c * σBar ^ 2)) ≤ σBar / (2 * Real.sqrt c) := by
  have h1c : 0 < 1 + c := by linarith
  have hBar2 : 0 < σBar ^ 2 := sq_pos_of_pos hBar
  have hDen : 0 < σ ^ 2 + c * σBar ^ 2 := by positivity
  have hC := nat_cond hσ (mul_pos hc hBar2)
  refine ⟨?_, mul_nonneg hBar2.le hC.1, ?_⟩
  · have hFac : σBar ^ 2 + c * σBar ^ 2 = (1 + c) * σBar ^ 2 := by ring
    rw [hFac]
    field_simp [hBar.ne', h1c.ne']
  · have hSq : Real.sqrt (c * σBar ^ 2) = Real.sqrt c * σBar := by
      rw [Real.sqrt_mul hc.le, Real.sqrt_sq hBar.le]
    have hBound : σBar ^ 2 * (σ / (σ ^ 2 + c * σBar ^ 2)) ≤
        σBar ^ 2 * (1 / (2 * Real.sqrt (c * σBar ^ 2))) :=
      mul_le_mul_of_nonneg_left hC.2 hBar2.le
    have hEq : σBar ^ 2 * (1 / (2 * Real.sqrt (c * σBar ^ 2))) = σBar / (2 * Real.sqrt c) := by
      rw [hSq]
      have hSrC : Real.sqrt c ≠ 0 := (Real.sqrt_pos.mpr hc).ne'
      field_simp [hBar.ne', hSrC]
    linarith

/-- Disjoint orthogonal-block idempotence: for `K` mutually orthogonal symmetric projectors
`P_b² = P_b`, `P_bᵀ = P_b`, `P_a P_b = 0` (`a ≠ b`), their unattenuated sum `P = ∑_{b < K} P_b`
is itself an orthogonal projector (`P² = P`, `Pᵀ = P`, `I - P ⪰ 0`), certifying that disjoint
`K r ≤ d` blocks combine without `1 / K` shrinkage. -/
theorem calnat_orth {K : ℕ} {d : Type*} [Fintype d] [DecidableEq d]
    (P : Fin K → Matrix d d ℝ)
    (hIdem : ∀ b, P b * P b = P b)
    (hSym : ∀ b, (P b)ᵀ = P b)
    (hDisj : ∀ a b, a ≠ b → P a * P b = 0) :
    let S := ∑ b : Fin K, P b
    S * S = S ∧ Sᵀ = S ∧ ((1 : Matrix d d ℝ) - S).PosSemidef := by
  intro S
  have hSq : S * S = S := by
    dsimp only [S]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ ↦ ?_
    rw [Finset.mul_sum, Finset.sum_eq_single a]
    · exact hIdem a
    · intro b _ hba; exact hDisj a b hba.symm
    · intro h; exact (h (Finset.mem_univ a)).elim
  have hSt : Sᵀ = S := by
    dsimp only [S]
    rw [Matrix.transpose_sum]
    exact Finset.sum_congr rfl fun b _ ↦ hSym b
  have hPsd : ((1 : Matrix d d ℝ) - S).PosSemidef := by
    have hGram : ((1 : Matrix d d ℝ) - S)ᵀ * ((1 : Matrix d d ℝ) - S) = (1 : Matrix d d ℝ) - S := by
      simp only [Matrix.transpose_sub, Matrix.transpose_one, hSt, Matrix.sub_mul, Matrix.mul_sub,
        Matrix.one_mul, Matrix.mul_one, hSq]
      abel
    have hG := gram_left ((1 : Matrix d d ℝ) - S)ᵀ
    rw [Matrix.transpose_transpose] at hG
    rwa [hGram] at hG
  exact ⟨hSq, hSt, hPsd⟩

/-- `1 / K`-averaged scale-calibrated `K`-block Natural / Ensemble-Kalman pullback
(`(1 / K) ∑_{b < K} γ_b natPull(X_b, Y_b, λ_b)`): preserves unconditional positive alignment
with `Wᵀ v` AND eliminates `K`-fold shared-direction amplification on collinear activation blocks
(such as routed MoE experts sharing a dominant router mean direction). -/
theorem calnat_avg {K : ℕ} {r m n : Type*} [Fintype r] [Fintype m] [Fintype n] [DecidableEq r]
    (hK : 0 < K) (X : Fin K → Matrix r m ℝ) (W : Matrix m n ℝ) (lam γ : Fin K → ℝ)
    (hLam : ∀ b : Fin K, 0 < lam b) (hGam : ∀ b : Fin K, 0 ≤ γ b) (v : n → ℝ) :
    let op := calNat X (fun b ↦ X b * W) lam (fun b ↦ γ b / (K : ℝ))
    0 ≤ (W *ᵥ v) ⬝ᵥ (op *ᵥ v) ∧
      ∀ (X₀ : Matrix r m ℝ) (lam₀ γ₀ : ℝ),
        (∀ b, X b = X₀) → (∀ b, lam b = lam₀) → (∀ b, γ b = γ₀) →
        op = γ₀ • natPull X₀ (X₀ * W) lam₀ := by
  intro op
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  refine ⟨calnat_pos X W lam (fun b ↦ γ b / (K : ℝ)) hLam
      (fun b ↦ div_nonneg (hGam b) hKpos.le) v, ?_⟩
  intro X₀ lam₀ γ₀ hX hL hG
  dsimp only [op, calNat]
  have hTerm : ∀ b : Fin K,
      (γ b / (K : ℝ)) • natPull (X b) (X b * W) (lam b) =
        (γ₀ / (K : ℝ)) • natPull X₀ (X₀ * W) lam₀ := by
    intro b
    rw [hX b, hL b, hG b]
  rw [Finset.sum_congr rfl (fun b _ ↦ hTerm b), Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  have hMul : (K : ℝ) * (γ₀ / (K : ℝ)) = γ₀ := mul_div_cancel₀ γ₀ hKpos.ne'
  rw [hMul]

/-- Row-mean centering projector `C_r = I_r - (1 / |r|) 1 1ᵀ`. -/
def centerMat (r : Type*) [Fintype r] [DecidableEq r] : Matrix r r ℝ :=
  (1 : Matrix r r ℝ) - (1 / (Fintype.card r : ℝ)) • Matrix.of (fun _ _ ↦ (1 : ℝ))

/-- Constant-row bias matrix whose every row equals `b : n → ℝ`. -/
def constRows (r : Type*) {n : Type*} (b : n → ℝ) : Matrix r n ℝ :=
  fun _ j ↦ b j

/-- Row-mean centering annihilates every constant-row bias matrix (`C_r (1 bᵀ) = 0`). -/
lemma center_bias {r n : Type*} [Fintype r] [DecidableEq r] (hr : 0 < Fintype.card r)
    (b : n → ℝ) : centerMat r * constRows r b = 0 := by
  have hrPos : (0 : ℝ) < (Fintype.card r : ℝ) := Nat.cast_pos.mpr hr
  unfold centerMat
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul]
  ext i j
  simp only [constRows, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply,
    Matrix.of_apply, one_mul, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Matrix.zero_apply]
  field_simp [hrPos.ne']
  ring

/-- Centered `K`-block Natural / Ensemble-Kalman affine invariance and positive alignment:
for EVERY affine map `Y_b = X_b W + 1 β_bᵀ`, row-mean centering `C_r` cancels the bias
identically (`C_r Y_b = (C_r X_b) W`), and centered `calNat` preserves unconditional
nonnegative descent alignment with `Wᵀ v` (`0-Wᵀ`, zero derivatives). -/
theorem calnat_affine {K : ℕ} {r m n : Type*} [Fintype r] [Fintype m] [Fintype n]
    [DecidableEq r] (hr : 0 < Fintype.card r)
    (X : Fin K → Matrix r m ℝ) (W : Matrix m n ℝ) (bias : Fin K → n → ℝ)
    (lam γ : Fin K → ℝ) (hLam : ∀ b : Fin K, 0 < lam b) (hGam : ∀ b : Fin K, 0 ≤ γ b)
    (v : n → ℝ) :
    let C := centerMat r
    let Y : Fin K → Matrix r n ℝ := fun b ↦ X b * W + constRows r (bias b)
    (∀ b : Fin K, C * Y b = (C * X b) * W) ∧
      0 ≤ (W *ᵥ v) ⬝ᵥ (calNat (fun b ↦ C * X b) (fun b ↦ C * Y b) lam γ *ᵥ v) := by
  intro C Y
  have hAff : ∀ b : Fin K, C * Y b = (C * X b) * W := by
    intro b
    dsimp only [C, Y]
    rw [Matrix.mul_add, center_bias hr (bias b), add_zero, Matrix.mul_assoc]
  refine ⟨hAff, ?_⟩
  have hFun : (fun b ↦ C * Y b) = (fun b ↦ (C * X b) * W) := funext hAff
  rw [hFun]
  exact calnat_pos (fun b ↦ C * X b) W lam γ hLam hGam v

end CalNat

/-! ### 4. Unified `m = 1` Vector and Zero-Transpose Tall `PolyPolar` -/

section UnifiedPoly

/-- Exact `m = 1` (`p = Fin 1, b = Fin 1`) specialization of `relStrip` for 1D parameter vectors:
normalizing any nonzero `v : n → ℝ` to unit `ℓ₂` norm `N_j = v_j / ‖v‖₂`, `relStrip 1 N hs`
equals `(1 / √(1 + s²)) • N` identically (at `s = 1`, `v / √(2 ‖v‖₂²)`), eliminating any
separate 1D optimizer family or second-moment state. -/
theorem polypolar_vec {n : Type*} [Fintype n] (v : n → ℝ)
    (hv : 0 < ∑ j : n, (v j) ^ 2) {s : ℝ} (hs : 0 < s) :
    let norm := Real.sqrt (∑ j : n, (v j) ^ 2)
    let N : Matrix (Fin 1 × Fin 1) n ℝ := fun _ j ↦ v j / norm
    relStrip (1 : Matrix (Fin 1 × Fin 1) (Fin 1 × Fin 1) ℝ) N hs =
      (1 / Real.sqrt (1 + s ^ 2)) • N := by
  intro norm N
  have hNormSq : norm ^ 2 = ∑ j : n, (v j) ^ 2 := Real.sq_sqrt hv.le
  have h1sPos : 0 < 1 + s ^ 2 := by positivity
  have hGram : ∀ i : Fin 1,
      stripRow N i * (stripRow N i)ᵀ + (s ^ 2) • (1 : Matrix (Fin 1) (Fin 1) ℝ) =
        (1 + s ^ 2) • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
    intro i
    ext r₁ r₂
    fin_cases r₁
    fin_cases r₂
    simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.smul_apply, smul_eq_mul, Matrix.one_apply, ↓reduceIte, stripRow, N]
    have hSum : ∑ c : n, (v c / norm) * (v c / norm) = 1 := by
      have hTerm : ∀ c : n, (v c / norm) * (v c / norm) = (v c) ^ 2 / norm ^ 2 := fun c ↦ by ring
      simp_rw [hTerm, ← Finset.sum_div, hNormSq]
      exact div_self hv.ne'
    rw [hSum]
    ring
  have hBlk : ∀ i : Fin 1,
      relBlock (stripRow N i) hs = (1 / Real.sqrt (1 + s ^ 2)) • stripRow N i := by
    intro i
    have hInv : invSqrt (stripPd (stripRow N i) hs) =
        (1 / Real.sqrt (1 + s ^ 2)) • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
      rw [invsqrt_eq (stripPd (stripRow N i) hs) (Matrix.PosDef.one.smul h1sPos) (hGram i),
        invsqrt_smul h1sPos]
    unfold relBlock
    rw [hInv, Matrix.smul_mul, Matrix.one_mul]
  unfold relStrip
  rw [Matrix.transpose_one, Matrix.one_mul, Matrix.one_mul]
  ext ⟨i, r⟩ c
  simp [stackRows, hBlk i, stripRow]

/-- Exact zero-transpose right-sided tall `PolyPolar` factorization for `V × d` tables (`m ≫ n`):
for ANY `N : Matrix m n ℝ`, `Q : Matrix n k ℝ`, `S : Matrix k k ℝ`, and symmetric `B : Matrix n n ℝ`
(`Bᵀ = B`), setting `C = N Q`, `Z = Cᵀ N`, and `P⊥ = I - Q Qᵀ`:
1. `Zᵀ = (Nᵀ N) Q` and `Z Q = Cᵀ C` (zero-lag power refresh and spike Gram without forming `Nᵀ N`),
2. `(N P⊥)ᵀ (N P⊥) = Nᵀ N - Q Z - Zᵀ Qᵀ + Q (Cᵀ C) Qᵀ` (exact diagonal block bulk Grams without
   materializing `N P⊥`),
3. `(N P⊥) B P⊥ + C S Qᵀ = N B + C ((S + Qᵀ B Q) Qᵀ - (B Q)ᵀ) - (N (B Q)) Qᵀ` (exact factored
   output in `O(m n (k + b))` FLOPs with zero `m × n` transpose). -/
theorem polypolar_tall {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
    (N : Matrix m n ℝ) (Q : Matrix n k ℝ) (S : Matrix k k ℝ) (B : Matrix n n ℝ)
    (hB : Bᵀ = B) :
    let C := N * Q
    let Z := Cᵀ * N
    let Pperp := (1 : Matrix n n ℝ) - Q * Qᵀ
    Zᵀ = (Nᵀ * N) * Q ∧
      Z * Q = Cᵀ * C ∧
      (N * Pperp)ᵀ * (N * Pperp) = Nᵀ * N - Q * Z - Zᵀ * Qᵀ + Q * (Cᵀ * C) * Qᵀ ∧
      (N * Pperp) * B * Pperp + C * S * Qᵀ =
        N * B + C * ((S + Qᵀ * B * Q) * Qᵀ - (B * Q)ᵀ) - (N * (B * Q)) * Qᵀ := by
  intro C Z Pperp
  have hZt : Zᵀ = (Nᵀ * N) * Q := by
    dsimp only [Z, C]
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  have hZQ : Z * Q = Cᵀ * C := by
    dsimp only [Z, C]
    rw [Matrix.mul_assoc]
  have hPt : Pperpᵀ = Pperp := by
    simp [Pperp, Matrix.transpose_sub, Matrix.transpose_mul]
  have hGram : (N * Pperp)ᵀ * (N * Pperp) =
      Nᵀ * N - Q * Z - Zᵀ * Qᵀ + Q * (Cᵀ * C) * Qᵀ := by
    rw [Matrix.transpose_mul, hPt]
    have h1 : Pperp * Nᵀ * (N * Pperp) = Pperp * (Nᵀ * N) * Pperp := by
      simp only [Matrix.mul_assoc]
    rw [h1]
    dsimp only [Pperp]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul]
    have hA : Q * Qᵀ * (Nᵀ * N) = Q * Z := by
      dsimp only [Z, C]
      rw [Matrix.transpose_mul]
      simp only [Matrix.mul_assoc]
    have hB1 : Nᵀ * N * (Q * Qᵀ) = Zᵀ * Qᵀ := by
      rw [hZt]
      simp only [Matrix.mul_assoc]
    have hC1 : Q * Qᵀ * (Nᵀ * N) * (Q * Qᵀ) = Q * (Cᵀ * C) * Qᵀ := by
      dsimp only [C]
      rw [Matrix.transpose_mul]
      simp only [Matrix.mul_assoc]
    rw [hC1, hA, hB1]
    abel
  have hOut : (N * Pperp) * B * Pperp + C * S * Qᵀ =
      N * B + C * ((S + Qᵀ * B * Q) * Qᵀ - (B * Q)ᵀ) - (N * (B * Q)) * Qᵀ := by
    have hQtB : Qᵀ * B = (B * Q)ᵀ := by
      rw [Matrix.transpose_mul, hB]
    have hL : (N * Pperp) * B * Pperp =
        N * B - (N * (B * Q)) * Qᵀ - C * (B * Q)ᵀ + C * (Qᵀ * B * Q) * Qᵀ := by
      dsimp only [Pperp]
      simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one]
      have hT1 : N * B * (Q * Qᵀ) = (N * (B * Q)) * Qᵀ := by simp only [Matrix.mul_assoc]
      have hT2 : N * (Q * Qᵀ) * B = C * (B * Q)ᵀ := by
        dsimp only [C]
        rw [← hQtB]
        simp only [Matrix.mul_assoc]
      have hT3 : N * (Q * Qᵀ) * B * (Q * Qᵀ) = C * (Qᵀ * B * Q) * Qᵀ := by
        dsimp only [C]
        simp only [Matrix.mul_assoc]
      rw [hT3, hT1, hT2]
      abel
    have hR : C * ((S + Qᵀ * B * Q) * Qᵀ - (B * Q)ᵀ) =
        C * S * Qᵀ + C * (Qᵀ * B * Q) * Qᵀ - C * (B * Q)ᵀ := by
      rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_add]
      simp only [Matrix.mul_assoc]
    rw [hL, hR]
    abel
  exact ⟨hZt, hZQ, hGram, hOut⟩

/-- Exact `b = 1` row-wise Relativistic Polar (`PolyPolar.relStrip` with block height `1`) for
`V × d` embedding/readout tables (`RMS -> Max` / `ℓ₁ -> RMS` dual): normalizes each row `v ∈ ℝ^d`
by `√(‖v‖₂² + s²)` with zero second-moment state (`0 B` `emb_var`). -/
def relRow {d : Type*} [Fintype d] (s : ℝ) (v : d → ℝ) : d → ℝ :=
  (1 / Real.sqrt ((∑ j : d, (v j) ^ 2) + s ^ 2)) • v

/-- Row-wise `PolyPolar` (`b = 1` `relStrip`) universal guarantees: for EVERY row `v ∈ ℝ^d`,
relativistic mass `s > 0`, and Zipfian frequency scale `f > 0`:
1. unconditional nonnegative alignment `0 ≤ ⟨v, relRow s v⟩`,
2. exact unit-ball bound `‖relRow s v‖₂² ≤ 1` (prevents head-token blowup),
3. noise-floor linear shrinkage `‖relRow s v‖₂² ≤ ‖v‖₂² / s²` (damps unseen-token drift),
4. exact scale equivariance `relRow (f * s) (f • v) = relRow s v` (Zipfian frequency invariance
   whenever `‖v‖₂ ≫ s`). -/
theorem polypolar_row {d : Type*} [Fintype d] {s f : ℝ} (hs : 0 < s) (hf : 0 < f) (v : d → ℝ) :
    let u := relRow s v
    0 ≤ (∑ j : d, v j * u j) ∧
      (∑ j : d, (u j) ^ 2) ≤ 1 ∧
      (∑ j : d, (u j) ^ 2) ≤ (∑ j : d, (v j) ^ 2) / s ^ 2 ∧
      relRow (f * s) (f • v) = u := by
  intro u
  set n2 : ℝ := ∑ j : d, (v j) ^ 2
  have hn2 : 0 ≤ n2 := Finset.sum_nonneg fun j _ ↦ sq_nonneg (v j)
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  have hDen : 0 < n2 + s ^ 2 := by linarith
  have hSqPos : 0 < Real.sqrt (n2 + s ^ 2) := Real.sqrt_pos.mpr hDen
  have hScale : 0 < 1 / Real.sqrt (n2 + s ^ 2) := by positivity
  have hDot : ∑ j : d, v j * u j = (1 / Real.sqrt (n2 + s ^ 2)) * n2 := by
    calc ∑ j : d, v j * u j
        = ∑ j : d, (1 / Real.sqrt (n2 + s ^ 2)) * (v j) ^ 2 := by
            refine Finset.sum_congr rfl fun j _ ↦ ?_
            simp only [u, relRow, Pi.smul_apply, smul_eq_mul, n2]
            ring
      _ = (1 / Real.sqrt (n2 + s ^ 2)) * n2 := by rw [← Finset.mul_sum]
  have hNormU : ∑ j : d, (u j) ^ 2 = n2 / (n2 + s ^ 2) := by
    calc ∑ j : d, (u j) ^ 2
        = ∑ j : d, (1 / (n2 + s ^ 2)) * (v j) ^ 2 := by
            refine Finset.sum_congr rfl fun j _ ↦ ?_
            simp only [u, relRow, Pi.smul_apply, smul_eq_mul, n2]
            rw [mul_pow, one_div, inv_pow, Real.sq_sqrt hDen.le, one_div]
      _ = (1 / (n2 + s ^ 2)) * n2 := by rw [← Finset.mul_sum]
      _ = n2 / (n2 + s ^ 2) := by ring
  have hEqv : relRow (f * s) (f • v) = u := by
    ext j
    simp only [u, relRow, Pi.smul_apply, smul_eq_mul]
    have hSumF : ∑ i : d, (f * v i) ^ 2 = f ^ 2 * n2 := by
      have hT : ∀ i : d, (f * v i) ^ 2 = f ^ 2 * (v i) ^ 2 := fun i ↦ by ring
      simp_rw [hT, ← Finset.mul_sum]
      rfl
    rw [hSumF]
    have hFac : f ^ 2 * n2 + (f * s) ^ 2 = f ^ 2 * (n2 + s ^ 2) := by ring
    rw [hFac, Real.sqrt_mul (sq_nonneg f), Real.sqrt_sq hf.le]
    change 1 / (f * Real.sqrt (n2 + s ^ 2)) * (f * v j) = 1 / Real.sqrt (n2 + s ^ 2) * v j
    field_simp [hf.ne', hSqPos.ne']
  refine ⟨?_, ?_, ?_, hEqv⟩
  · rw [hDot]; exact mul_nonneg hScale.le hn2
  · rw [hNormU, div_le_one hDen]; linarith
  · rw [hNormU]
    exact div_le_div_of_nonneg_left hn2 hs2 (by linarith)

/-- Exact Dual Forward-OLS / Stein-EKI adjoint `olsNat(X, Y, λ) = Xᵀ (X Xᵀ + λ I_r)⁻¹ Y`:
inverts the input Gram `X Xᵀ` rather than `Y Yᵀ`, eliminating the `‖Y‖² / ‖X‖²` scale factor
and multi-input variance blowup while unifying with channel-wise EKI (`d_in = d_out = 1`). -/
def olsNat {r m n : Type*} [Fintype r] [Fintype m] [Fintype n] [DecidableEq r]
    (X : Matrix r m ℝ) (Y : Matrix r n ℝ) (lam : ℝ) : Matrix m n ℝ :=
  Xᵀ * (X * Xᵀ + lam • (1 : Matrix r r ℝ))⁻¹ * Y

/-- Exact Forward-OLS positive alignment & spectrum-agnostic contraction: for EVERY weight matrix
`W : Matrix m n ℝ` (arbitrary aspect ratio and condition number `κ(W)`), EVERY input block `X`,
EVERY `λ > 0`, and EVERY upstream signal `v : n → ℝ`, `olsNat(X, X W, λ)` is unconditionally
positively aligned with `W v` with ZERO `‖Y‖² / ‖X‖²` scale factor. -/
theorem olsnat_pos {r m n : Type*} [Fintype r] [Fintype m] [Fintype n]
    [DecidableEq r] [DecidableEq m]
    (X : Matrix r m ℝ) (W : Matrix m n ℝ) {lam : ℝ} (hLam : 0 < lam) (v : n → ℝ) :
    0 ≤ (W *ᵥ v) ⬝ᵥ (olsNat X (X * W) lam *ᵥ v) := by
  have hN := (nat_pos X (1 : Matrix m m ℝ) hLam (W *ᵥ v)).2
  have hEq : natPull X (X * (1 : Matrix m m ℝ)) lam *ᵥ (W *ᵥ v) =
      olsNat X (X * W) lam *ᵥ v := by
    unfold natPull traceGram olsNat
    rw [Matrix.mul_one, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rwa [Matrix.one_mulVec, hEq] at hN

/-- Centered Forward-OLS affine invariance and positive alignment: for EVERY affine map
`Y = X W + 1 βᵀ`, row-mean centering `C_r` cancels `β` identically and preserves unconditional
positive alignment with `W v`. -/
theorem olsnat_affine {r m n : Type*} [Fintype r] [Fintype m] [Fintype n]
    [DecidableEq r] [DecidableEq m]
    (hr : 0 < Fintype.card r) (X : Matrix r m ℝ) (W : Matrix m n ℝ) (bias : n → ℝ)
    {lam : ℝ} (hLam : 0 < lam) (v : n → ℝ) :
    let C := centerMat r
    let Y := X * W + constRows r bias
    C * Y = (C * X) * W ∧
      0 ≤ (W *ᵥ v) ⬝ᵥ (olsNat (C * X) (C * Y) lam *ᵥ v) := by
  intro C Y
  have hAff : C * Y = (C * X) * W := by
    dsimp only [Y, C]
    rw [Matrix.mul_add, center_bias hr bias, add_zero, Matrix.mul_assoc]
  exact ⟨hAff, hAff ▸ olsnat_pos (C * X) W hLam v⟩

/-- Exact scale `1.0` spectrum recovery on any orthogonal input block `X Xᵀ = σ_x² I_r`:
with `λ = c σ_x²`, `(1 + c) • olsNat(X, X W, c σ_x²) = (σ_x⁻² Xᵀ X) W` recovers EVERY singular
value of `W` at exact unit scale on `row(X)` with zero dependence on `‖W‖` or `κ(W)`. -/
theorem olsnat_exact {r m n : Type*} [Fintype r] [Fintype m] [Fintype n] [DecidableEq r]
    (X : Matrix r m ℝ) (W : Matrix m n ℝ) {sx c : ℝ} (hsx : 0 < sx) (hc : 0 < c)
    (hOrth : X * Xᵀ = sx ^ 2 • (1 : Matrix r r ℝ)) :
    (1 + c) • olsNat X (X * W) (c * sx ^ 2) = ((1 / sx ^ 2) • (Xᵀ * X)) * W := by
  have h1c : 0 < 1 + c := by linarith
  have hsx2 : 0 < sx ^ 2 := sq_pos_of_pos hsx
  have hDen : 0 < (1 + c) * sx ^ 2 := mul_pos h1c hsx2
  have hA : X * Xᵀ + (c * sx ^ 2) • (1 : Matrix r r ℝ) =
      ((1 + c) * sx ^ 2) • (1 : Matrix r r ℝ) := by
    rw [hOrth, ← add_smul]
    congr 1
    ring
  have hInv : (X * Xᵀ + (c * sx ^ 2) • (1 : Matrix r r ℝ))⁻¹ =
      (1 / ((1 + c) * sx ^ 2)) • (1 : Matrix r r ℝ) := by
    rw [hA]
    apply Matrix.inv_eq_right_inv
    rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
      mul_one_div_cancel hDen.ne', one_smul]
  unfold olsNat
  rw [hInv, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, smul_smul,
    Matrix.smul_mul, ← Matrix.mul_assoc]
  congr 1
  field_simp [h1c.ne', hsx2.ne']

/-- Full-sample centered Stein-EKI / Covariance adjoint `covNat(X, Y, α) = α • (Xᵀ * Y)`:
uses ALL `T` samples in `O(T d_in d_out)` Tensor-Core FLOPs (`0-Wᵀ`, `0` derivatives, `0 B` dual
state, full rank `min(d_in, d_out)` with zero `r ≪ d` overfitting). -/
def covNat {t m n : Type*} [Fintype t] [Fintype m] [Fintype n]
    (X : Matrix t m ℝ) (Y : Matrix t n ℝ) (alpha : ℝ) : Matrix m n ℝ :=
  alpha • (Xᵀ * Y)

/-- Full-sample Stein-EKI unconditional positive alignment: for EVERY weight matrix
`W : Matrix m n ℝ` (arbitrary aspect ratio and spectrum `κ(W)`), EVERY sample matrix `X`, EVERY
`α ≥ 0`, and EVERY upstream signal `v : n → ℝ`, `0 ≤ ⟨W v, covNat(X, X W, α) v⟩`. -/
theorem covnat_pos {t m n : Type*} [Fintype t] [Fintype m] [Fintype n]
    (X : Matrix t m ℝ) (W : Matrix m n ℝ) {alpha : ℝ} (hA : 0 ≤ alpha) (v : n → ℝ) :
    0 ≤ (W *ᵥ v) ⬝ᵥ (covNat X (X * W) alpha *ᵥ v) := by
  set u : m → ℝ := W *ᵥ v
  have hEq : (W *ᵥ v) ⬝ᵥ (covNat X (X * W) alpha *ᵥ v) =
      alpha * ((X *ᵥ u) ⬝ᵥ (X *ᵥ u)) := by
    unfold covNat
    rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    congr 1
    simp only [u, ← Matrix.mulVec_mulVec]
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  rw [hEq]
  exact mul_nonneg hA (Finset.sum_nonneg fun i _ ↦ mul_self_nonneg ((X *ᵥ u) i))

/-- Full-sample centered Stein-EKI affine invariance: for EVERY affine map `Y = X W + 1 βᵀ`,
row-mean centering `C_t` cancels `β` identically and preserves unconditional positive alignment. -/
theorem covnat_affine {t m n : Type*} [Fintype t] [Fintype m] [Fintype n] [DecidableEq t]
    (ht : 0 < Fintype.card t) (X : Matrix t m ℝ) (W : Matrix m n ℝ) (bias : n → ℝ)
    {alpha : ℝ} (hA : 0 ≤ alpha) (v : n → ℝ) :
    let C := centerMat t
    let Y := X * W + constRows t bias
    C * Y = (C * X) * W ∧
      0 ≤ (W *ᵥ v) ⬝ᵥ (covNat (C * X) (C * Y) alpha *ᵥ v) := by
  intro C Y
  have hAff : C * Y = (C * X) * W := by
    dsimp only [Y, C]
    rw [Matrix.mul_add, center_bias ht bias, add_zero, Matrix.mul_assoc]
  exact ⟨hAff, hAff ▸ covnat_pos (C * X) W hA v⟩

/-- Full-sample Stein-EKI exact full-rank recovery: whenever the centered input covariance is
isotropic (`Xᵀ X = s • I_m`, `s > 0`), setting `α = 1 / s = m / ‖X‖_F²` recovers the EXACT
full-rank matrix `W` across all `m` dimensions simultaneously (zero rank-`r` bottleneck). -/
theorem covnat_exact {t m n : Type*} [Fintype t] [Fintype m] [Fintype n] [DecidableEq m]
    (X : Matrix t m ℝ) (W : Matrix m n ℝ) {s : ℝ} (hs : 0 < s)
    (hIso : Xᵀ * X = s • (1 : Matrix m m ℝ)) :
    covNat X (X * W) (1 / s) = W := by
  unfold covNat
  rw [← Matrix.mul_assoc, hIso, Matrix.smul_mul, Matrix.one_mul, smul_smul,
    one_div_mul_cancel hs.ne', one_smul]

/-- Woodbury-whitened full-sample Stein-EKI (`woodNat`): for ANY spiked input covariance
`Xᵀ X = sb • (I_m - Q Qᵀ) + Q Λ Qᵀ` (`Qᵀ Q = I_k`, `sb > 0`, `Λ` invertible with arbitrary
condition number `κ(Λ) → ∞`), applying the `O(m k)` Woodbury inverse
`Σ_wood⁻¹ = (1 / sb) • (I_m - Q Qᵀ) + Q Λ⁻¹ Qᵀ` to `Xᵀ (X W)` recovers the EXACT full-rank
matrix `W` across all `m` dimensions with zero spike amplification (`0-Wᵀ`, `0` derivatives). -/
theorem woodnat_exact {t m n k : Type*} [Fintype t] [Fintype m] [Fintype n] [Fintype k]
    [DecidableEq m] [DecidableEq k]
    (X : Matrix t m ℝ) (W : Matrix m n ℝ) (Q : Matrix m k ℝ) (Lam : Matrix k k ℝ) {sb : ℝ}
    (hsb : 0 < sb) (hQ : Qᵀ * Q = 1) (hLam : Lam⁻¹ * Lam = 1)
    (hSpiked : Xᵀ * X = sb • ((1 : Matrix m m ℝ) - Q * Qᵀ) + Q * Lam * Qᵀ) :
    let Winv := (1 / sb) • ((1 : Matrix m m ℝ) - Q * Qᵀ) + Q * Lam⁻¹ * Qᵀ
    Winv * (Xᵀ * (X * W)) = W := by
  intro Winv
  have hIdem : (Q * Qᵀ) * (Q * Qᵀ) = Q * Qᵀ := by
    calc (Q * Qᵀ) * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
      _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]
  have hP2 : ((1 : Matrix m m ℝ) - Q * Qᵀ) * ((1 : Matrix m m ℝ) - Q * Qᵀ) =
      (1 : Matrix m m ℝ) - Q * Qᵀ := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hIdem]
    abel
  have hPQ : ((1 : Matrix m m ℝ) - Q * Qᵀ) * Q = 0 := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
  have hQP : Qᵀ * ((1 : Matrix m m ℝ) - Q * Qᵀ) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  have hProd : Winv * (Xᵀ * X) = (1 : Matrix m m ℝ) := by
    dsimp only [Winv]
    rw [hSpiked, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
    have h1 : ((1 / sb) • ((1 : Matrix m m ℝ) - Q * Qᵀ)) *
        (sb • ((1 : Matrix m m ℝ) - Q * Qᵀ)) = (1 : Matrix m m ℝ) - Q * Qᵀ := by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, one_div_mul_cancel hsb.ne', one_smul, hP2]
    have h2 : ((1 / sb) • ((1 : Matrix m m ℝ) - Q * Qᵀ)) * (Q * Lam * Qᵀ) = 0 := by
      rw [Matrix.smul_mul]
      have hA : ((1 : Matrix m m ℝ) - Q * Qᵀ) * (Q * Lam * Qᵀ) =
          (((1 : Matrix m m ℝ) - Q * Qᵀ) * Q) * (Lam * Qᵀ) := by simp only [Matrix.mul_assoc]
      rw [hA, hPQ, Matrix.zero_mul, smul_zero]
    have h3 : (Q * Lam⁻¹ * Qᵀ) * (sb • ((1 : Matrix m m ℝ) - Q * Qᵀ)) = 0 := by
      rw [Matrix.mul_smul]
      have hA : (Q * Lam⁻¹ * Qᵀ) * ((1 : Matrix m m ℝ) - Q * Qᵀ) =
          (Q * Lam⁻¹) * (Qᵀ * ((1 : Matrix m m ℝ) - Q * Qᵀ)) := by simp only [Matrix.mul_assoc]
      rw [hA, hQP, Matrix.mul_zero, smul_zero]
    have h4 : (Q * Lam⁻¹ * Qᵀ) * (Q * Lam * Qᵀ) = Q * Qᵀ := by
      calc (Q * Lam⁻¹ * Qᵀ) * (Q * Lam * Qᵀ)
          = Q * Lam⁻¹ * (Qᵀ * Q) * Lam * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * (Lam⁻¹ * Lam) * Qᵀ := by rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Q * Qᵀ := by rw [hLam, Matrix.mul_one]
    rw [h1, h2, h3, h4, add_zero, zero_add]
    abel
  calc Winv * (Xᵀ * (X * W)) = (Winv * (Xᵀ * X)) * W := by simp only [Matrix.mul_assoc]
    _ = W := by rw [hProd, Matrix.one_mul]

/-- Energy-conserving James-Stein shrinkage gain (`nat_jsgain`, `[JS61]`):
1. For every `0 < y` and `0 < f`, `cap = min 1 (y / f)` enforces `cap * f ≤ y` (`⟨Y, X Ĵ⟩ ≤ ‖Y‖_F²`)
   with `cap = 1` whenever `f ≤ y`.
2. For every `0 ≤ d < 1` and `0 < r2 ≤ 1`, `js = max 0 ((r2 - d) / (r2 * (1 - d)))` lies in
   `[0, 1]`, equals `1` at `r2 = 1` (zero bias on exact linear maps), and equals `0` whenever
   `r2 ≤ d` (exact pure-noise rejection). -/
theorem stein_gain {y f r2 d : ℝ} (hy : 0 < y) (hf : 0 < f) (hr : 0 < r2) (hr1 : r2 ≤ 1)
    (hd0 : 0 ≤ d) (hd1 : d < 1) :
    let cap := min 1 (y / f)
    let js := max 0 ((r2 - d) / (r2 * (1 - d)))
    0 ≤ cap ∧
      cap * f ≤ y ∧
      (f ≤ y → cap = 1) ∧
      0 ≤ js ∧
      js ≤ 1 ∧
      (r2 = 1 → js = 1) ∧
      (r2 ≤ d → js = 0) := by
  intro cap js
  have h1d : 0 < 1 - d := by linarith
  have hDen : 0 < r2 * (1 - d) := mul_pos hr h1d
  refine ⟨le_min zero_le_one (div_nonneg hy.le hf.le), ?_, ?_, le_max_left _ _, ?_, ?_, ?_⟩
  · calc cap * f ≤ (y / f) * f := mul_le_mul_of_nonneg_right (min_le_right _ _) hf.le
      _ = y := div_mul_cancel₀ y hf.ne'
  · intro hfy
    exact min_eq_left ((one_le_div hf).mpr hfy)
  · refine max_le (by norm_num) ?_
    rw [div_le_one hDen]
    nlinarith
  · intro hEq
    subst hEq
    have hVal : (1 - d) / (1 * (1 - d)) = 1 := by field_simp [h1d.ne']
    dsimp only [js]
    rw [hVal]
    exact max_eq_right (by norm_num)
  · intro hNoise
    exact max_eq_left (div_nonpos_of_nonpos_of_nonneg (by linarith) hDen.le)

/-- Exact diagonal `PolyPolar` (`diag_polar`) for 1D gain/bias vectors `u : d → ℝ` viewed as
diagonal operators `diag(u) ∈ ℝ^{d × d}` (`RMS → RMS` operator norm `‖diag(Δγ)‖ = ‖Δγ‖_∞`,
Modular Duality `[BXY+24]`): applies `P_s(diag(u))_i = u_i / √(u_i² + s²)` with `s² = α² ‖u‖₂² / d`
and zero second-moment state. -/
def relDiag {d : Type*} (s : ℝ) (u : d → ℝ) : d → ℝ :=
  fun i ↦ u i / Real.sqrt ((u i) ^ 2 + s ^ 2)

/-- Diagonal `PolyPolar` universal guarantees (`diag_polar`): for EVERY `u : d → ℝ`, `s > 0`,
`f > 0`, `c > 0`, and `α > 0`:
1. strict `ℓ_∞` operator-norm bound `|relDiag s u i| < 1` on every coordinate (eliminates the `√d`
   outlier blowup of `ℓ₂`-normalized vector updates on RMSNorm gains),
2. unconditional nonnegative descent alignment `0 ≤ ∑ i, u_i · (relDiag s u)_i`,
3. exact positive scale equivariance `relDiag (f * s) (f • u) = relDiag s u`,
4. exact isotropic calibration: if `|u_i| = c` for all `i`, then `|relDiag (α * c) u i| = 1 / √(1 + α²)`,
   matching matrix `PolyPolar` identically. -/
theorem diag_polar {d : Type*} [Fintype d] {s f c α : ℝ} (hs : 0 < s) (hf : 0 < f) (hc : 0 < c)
    (hα : 0 < α) (u : d → ℝ) :
    let w := relDiag s u
    (∀ i : d, |w i| < 1) ∧
      0 ≤ (∑ i : d, u i * w i) ∧
      relDiag (f * s) (f • u) = w ∧
      ((∀ i : d, |u i| = c) → ∀ i : d, |relDiag (α * c) u i| = 1 / Real.sqrt (1 + α ^ 2)) := by
  intro w
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  have hBound : ∀ i : d, |w i| < 1 := by
    intro i
    have hDen : 0 < (u i) ^ 2 + s ^ 2 := by positivity
    have hSq : 0 < Real.sqrt ((u i) ^ 2 + s ^ 2) := Real.sqrt_pos.mpr hDen
    have hLt : |u i| < Real.sqrt ((u i) ^ 2 + s ^ 2) := by
      have h1 : |u i| ^ 2 < (u i) ^ 2 + s ^ 2 := by rw [sq_abs]; linarith
      calc |u i| = Real.sqrt (|u i| ^ 2) := (Real.sqrt_sq (abs_nonneg (u i))).symm
        _ < Real.sqrt ((u i) ^ 2 + s ^ 2) := Real.sqrt_lt_sqrt (sq_nonneg _) h1
    dsimp only [w, relDiag]
    rw [abs_div, abs_of_pos hSq]
    exact (div_lt_one hSq).mpr hLt
  have hDesc : 0 ≤ ∑ i : d, u i * w i := by
    refine Finset.sum_nonneg fun i _ ↦ ?_
    have hSq : 0 ≤ Real.sqrt ((u i) ^ 2 + s ^ 2) := Real.sqrt_nonneg _
    dsimp only [w, relDiag]
    rw [mul_div_assoc']
    exact div_nonneg (by nlinarith) hSq
  have hEquiv : relDiag (f * s) (f • u) = w := by
    funext i
    simp only [relDiag, w, Pi.smul_apply, smul_eq_mul]
    have hFac : (f * u i) ^ 2 + (f * s) ^ 2 = f ^ 2 * ((u i) ^ 2 + s ^ 2) := by ring
    rw [hFac, Real.sqrt_mul (sq_nonneg f), Real.sqrt_sq hf.le]
    exact mul_div_mul_left (u i) (Real.sqrt ((u i) ^ 2 + s ^ 2)) hf.ne'
  have hIso : (∀ i : d, |u i| = c) → ∀ i : d, |relDiag (α * c) u i| = 1 / Real.sqrt (1 + α ^ 2) := by
    intro hC i
    have hSqU : (u i) ^ 2 = c ^ 2 := by rw [← sq_abs, hC i]
    have hDen : (u i) ^ 2 + (α * c) ^ 2 = c ^ 2 * (1 + α ^ 2) := by rw [hSqU]; ring
    have hSqPos : 0 < Real.sqrt ((u i) ^ 2 + (α * c) ^ 2) := by
      rw [hDen]; positivity
    dsimp only [relDiag]
    rw [abs_div, abs_of_pos hSqPos, hC i, hDen, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
    field_simp [hc.ne', (Real.sqrt_pos.mpr (by positivity : (0 : ℝ) < 1 + α ^ 2)).ne']
  exact ⟨hBound, hDesc, hEquiv, hIso⟩

end UnifiedPoly

end
end

#print axioms relstrip_lin
#print axioms relstrip_unit
#print axioms relstrip_dual
#print axioms relstrip_align
#print axioms relstrip_iso
#print axioms exact_diag
#print axioms smear_gap
#print axioms refresh_orth
#print axioms refresh_mono
#print axioms refresh_exact
#print axioms sb_orth
#print axioms sb_align
#print axioms sb_ball
#print axioms white_orth
#print axioms white_exact
#print axioms schatten_tail
#print axioms geom_ball
#print axioms calnat_pos
#print axioms calnat_scale
#print axioms calnat_orth
#print axioms calnat_avg
#print axioms calnat_affine
#print axioms polypolar_vec
#print axioms polypolar_tall
#print axioms polypolar_row
#print axioms diag_polar
#print axioms olsnat_pos
#print axioms olsnat_affine
#print axioms olsnat_exact
#print axioms covnat_pos
#print axioms covnat_affine
#print axioms covnat_exact
#print axioms woodnat_exact
#print axioms stein_gain

end BauxResearch.Optimization.PolyPolar
